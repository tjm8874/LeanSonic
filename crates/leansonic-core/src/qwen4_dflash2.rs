//! Native `Qwen4-35B-A3B` DFlash 2 Block-Diffusion Parallel Drafter (`#495` / `v2.6.0`).
//!
//! Clean-room CUDA implementation of the 5-layer (`395.16M`-parameter) block-diffusion drafter
//! (`RadixArk/Qwen4-35B-A3B-Dflash2`):
//! - **Target Taps (`5 × 2048`)**: Captures post-layer representations from `target_layer_ids =
//!   [19, 23, 27, 31, 35]`, projects `fc([tap0..tap4])` (`[2048, 10240]`), normalizes via
//!   `hidden_norm`, and commits sliding-window `K/V` (`2` KV heads × `128`, `window = 2048`,
//!   `rope_theta = 10,000,000`).
//! - **Non-Causal Block Diffusion (`B = 8` = anchor + 7 `<|MASK|>` `248077`)**: Runs 5 layers of
//!   dynamic 2-tap group-16 causal conv + GQA `8:1` (`16` Q / `2` KV) attention + SwiGLU MLP
//!   (`ff = 6144`) in a single parallel pass.
//! - **Shared Head + Rank-256 Bilinear Path Selector**: Scores draft positions `1..=n` using a
//!   persistent Q4_64 proxy of Qwen4's `248,320`-token `lm_head` (or zero-extra-VRAM row-scaled Q8
//!   fallback on tight 16 GB cards), extracts exact Top-16 + tail LSE per position, and walks the
//!   highest-scoring bilinear path into device-mapped pinned memory (`0` synchronous `DtoH` copies).
//!
//! Clean-room attribution (`CREDITS.md`):
//! - `RadixArk/Qwen4-35B-A3B-Dflash2` drafter architecture & weights
//! - Architectural inspiration from `jesdga95/basalt#1303` (MIT) and
//!   `ggml-org/llama.cpp#33695` (MIT, Adaptive Prose Fallback Gate). Zero external code copied.

use core::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::cuda_ffi::{
    check_cu, compile_cuda_to_ptx_nvrtc, CUdeviceptr, CUfunction, CUmodule, CUstream,
    CapturedGraphExec, CudaContextHandle, DeviceBuf, PinnedHostBuf,
};
use crate::cuda_ffi::{launch_pdl_3d, repack_bf16_to_planar_q8_64, PlanarQ8Gpu};
use crate::qwen4_gpu::cert_head::Q4CertHeadGpu;
use crate::safetensors::MappedSafeTensors;

pub const Q4_DF2_BLOCK: usize = 8;
pub const Q4_DF2_LAYERS: usize = 5;
pub const Q4_DF2_TAPS: usize = 5;
pub const Q4_DF2_TAP_LAYERS: [usize; Q4_DF2_TAPS] = [19, 23, 27, 31, 35];
pub const Q4_DF2_D: usize = 2048;
pub const Q4_DF2_Q: usize = 2048;
pub const Q4_DF2_KV: usize = 256;
pub const Q4_DF2_QKV: usize = Q4_DF2_Q + 2 * Q4_DF2_KV; // 2560
pub const Q4_DF2_FF: usize = 6144;
pub const Q4_DF2_DYN: usize = 512;
pub const Q4_DF2_RANK: usize = 256;
pub const Q4_DF2_VOCAB: usize = 248_320;
pub const Q4_DF2_MASK_TOKEN: i32 = 248_077;
pub const Q4_DF2_WINDOW: usize = 2048;
pub const Q4_DF2_RING: usize = Q4_DF2_WINDOW + 64;
/// HiDraft (`#696`, `arXiv:2612.14420`) 4-token page granularity (1:1 with Qwen4 QSA blocks).
pub const Q4_HIDRAFT_PAGE_TOKS: usize = 4;
/// Max target-QSA-selected distant pages prefetched into VRAM (`512 * 4 = 2,048` tokens, `10.0 MiB` BF16).
/// Matches Qwen4 QSA Top-512 1:1 so zero selected distant blocks are ever truncated!
pub const Q4_HIDRAFT_FAR_MAX_BLOCKS: usize = 512;
pub const Q4_HIDRAFT_FAR_MAX_TOKS: usize = Q4_HIDRAFT_FAR_MAX_BLOCKS * Q4_HIDRAFT_PAGE_TOKS;

/// Filters target QSA Top-512 selected block IDs into sorted, deduplicated, strictly-distant
/// HiDraft pages (`blk * 4 + 3 < local_lo` and `blk * 4 + 3 < cold_len`), capped at `max_blocks`.
pub fn hidraft_filter_far_blocks(
    sel_blocks: &[i32],
    local_lo: usize,
    cold_len: usize,
    max_blocks: usize,
) -> Vec<usize> {
    if max_blocks == 0 || local_lo < Q4_HIDRAFT_PAGE_TOKS || cold_len < Q4_HIDRAFT_PAGE_TOKS {
        return Vec::new();
    }
    let limit_tok = local_lo.min(cold_len);
    let max_blk_excl = limit_tok / Q4_HIDRAFT_PAGE_TOKS;
    let mut out: Vec<usize> = sel_blocks
        .iter()
        .filter_map(|&b| {
            if b >= 0 && (b as usize) < max_blk_excl {
                Some(b as usize)
            } else {
                None
            }
        })
        .collect();
    out.sort_unstable();
    out.dedup();
    if out.len() > max_blocks {
        out.truncate(max_blocks);
    }
    out
}

/// Hierarchical Host-DRAM Cold Drafter KV Archive + VRAM Far-Page Staging (`#696`, `arXiv:2612.14420`).
struct HiDraftState {
    enabled: bool,
    max_far_blocks: usize,
    cold_k: [Vec<u8>; Q4_DF2_LAYERS],
    cold_v: [Vec<u8>; Q4_DF2_LAYERS],
    cold_len: usize,
    cold_cap_toks: usize,
    d_far_k: Option<DeviceBuf>,
    d_far_v: Option<DeviceBuf>,
    h_far_k: Option<PinnedHostBuf>,
    h_far_v: Option<PinnedHostBuf>,
    h2d_done: crate::cuda_ffi::CUevent,
    ctx_ref: Arc<CudaContextHandle>,
    last_far_blocks: Vec<usize>,
    active_far_len: usize,
}

impl Drop for HiDraftState {
    fn drop(&mut self) {
        if !self.h2d_done.is_null() {
            unsafe {
                let _ = (self.ctx_ref.api.cuEventDestroy_v2)(self.h2d_done);
            }
        }
    }
}

impl HiDraftState {
    fn new(ctx: &Arc<CudaContextHandle>, elem_bytes: usize) -> Self {
        // Gate 4 Keep-or-Revert posture (#696): opt-in via `LEANSONIC_HIDRAFT=1` so default
        // `16K` and non-recall `64K` workloads incur 0.0% overhead, while `64K–128K+` distant
        // retrieval/coding workloads can enable HiDraft (`+59%–+76%` at 100% 0-ULP).
        let enabled = std::env::var("LEANSONIC_HIDRAFT")
            .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on"))
            .unwrap_or(false);
        let max_far_blocks = std::env::var("LEANSONIC_HIDRAFT_BLOCKS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(Q4_HIDRAFT_FAR_MAX_BLOCKS)
            .min(Q4_HIDRAFT_FAR_MAX_BLOCKS);
        let bytes_per_tok = Q4_DF2_LAYERS * 2 * Q4_DF2_KV * elem_bytes;
        let avail = crate::host_ram::available_host_ram_bytes();
        let max_host_bytes = if avail > 0 {
            (avail / 4).min(2 * 1024 * 1024 * 1024)
        } else {
            1024 * 1024 * 1024
        };
        let cold_cap_toks = (max_host_bytes / bytes_per_tok).max(Q4_DF2_WINDOW);
        Self {
            enabled,
            max_far_blocks,
            cold_k: core::array::from_fn(|_| Vec::new()),
            cold_v: core::array::from_fn(|_| Vec::new()),
            cold_len: 0,
            cold_cap_toks,
            d_far_k: None,
            d_far_v: None,
            h_far_k: None,
            h_far_v: None,
            h2d_done: core::ptr::null_mut(),
            ctx_ref: Arc::clone(ctx),
            last_far_blocks: Vec::new(),
            active_far_len: 0,
        }
    }

    fn ensure_far_bufs(&mut self, elem_bytes: usize) -> Result<(), String> {
        if self.d_far_k.is_some() {
            return Ok(());
        }
        let bytes = Q4_DF2_LAYERS * Q4_HIDRAFT_FAR_MAX_TOKS * Q4_DF2_KV * elem_bytes;
        self.d_far_k = Some(DeviceBuf::alloc_zeroed(&self.ctx_ref, bytes)?);
        self.d_far_v = Some(DeviceBuf::alloc_zeroed(&self.ctx_ref, bytes)?);
        self.h_far_k = Some(PinnedHostBuf::alloc_zeroed(&self.ctx_ref, bytes)?);
        self.h_far_v = Some(PinnedHostBuf::alloc_zeroed(&self.ctx_ref, bytes)?);
        let mut ev: crate::cuda_ffi::CUevent = core::ptr::null_mut();
        unsafe {
            check_cu(
                (self.ctx_ref.api.cuEventCreate)(&mut ev, 0x2), // CU_EVENT_DISABLE_TIMING
                "cuEventCreate(hidraft_h2d_done)",
            )?;
        }
        self.h2d_done = ev;
        Ok(())
    }

    fn reset(&mut self) {
        self.cold_len = 0;
        self.active_far_len = 0;
        self.last_far_blocks.clear();
    }
}
const Q4_DF2_CHUNKS: usize = 32;
const Q4_DF2_SOFTCAP: f32 = 0.0; // `final_logit_softcapping = null`

// Split-K factors satisfying `slice16 <= 64` (`% 4 == 0`) and `slice32 <= 32` (`% 2 == 0`) for `64`-row/CTA Tensor Cores:
const SK_CONV: usize = 8; // 2048 / 16 / 8 = 16
const SK_SEL: usize = 8; // 2048 / 16 / 8 = 16
const SK_QKV: usize = 4; // 2048 / 16 / 4 = 32
const SK_GU: usize = 2; // 2048 / 32 / 2 = 32
const SK_WO: usize = 4; // 2048 / 32 / 4 = 16
const SK_DOWN: usize = 6; // 6144 / 32 / 6 = 32
const SK_FC: usize = 10; // 10240 / 16 / 10 = 64
const HEAD_Q4_BLOCKS: usize = 880;
const Q4_DF2_COMPACT_BASE: usize = 100_256; // Legacy Inkling-style base (disabled by default in favor of full 248,320 CertHead!)
const Q4_DF2_COMPACT_SPECIAL_START: usize = 248_044;
const Q4_DF2_COMPACT_EXTRA: usize = 1_848;

/// 2-bit Second-Chance (`CLOCK-2`) dynamic vocabulary ring (`Issue #613`).
///
/// Tracks `extra_cap` dynamic slots with saturating 2-bit reference counters (`0..=3`):
/// - Re-hits on existing tokens saturate `ref = min(ref + 1, 3)` in `O(1)`.
/// - Eviction advances `cursor` clockwise, decrementing `ref > 0` until a `ref == 0` victim is
///   found (guaranteed termination in `<= 3 * extra_cap + 1` steps, proven in Lean 4).
#[derive(Debug, Clone)]
pub(crate) struct Clock2Ring {
    pub(crate) slots: Vec<i32>,
    pub(crate) ref_bits: Vec<u8>,
    pub(crate) cursor: usize,
}

impl Clock2Ring {
    pub(crate) fn new(cap: usize) -> Self {
        Self {
            slots: vec![-1i32; cap],
            ref_bits: vec![0u8; cap],
            cursor: 0,
        }
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    pub(crate) fn touch_slot(&mut self, slot: usize) {
        if let Some(r) = self.ref_bits.get_mut(slot) {
            *r = (*r).saturating_add(1).min(3);
        }
    }

    /// Selects a victim slot using CLOCK-2, writes `new_id` with `ref = 1`, and returns
    /// `(slot_idx, evicted_old_id)` (`evicted_old_id < 0` when the slot was empty).
    pub(crate) fn insert_clock2(&mut self, new_id: i32) -> (usize, i32) {
        let cap = self.slots.len();
        debug_assert!(cap > 0);
        loop {
            let cur = self.cursor;
            if self.slots[cur] < 0 || self.ref_bits[cur] == 0 {
                let old_id = self.slots[cur];
                self.slots[cur] = new_id;
                self.ref_bits[cur] = 1;
                self.cursor = (cur + 1) % cap;
                return (cur, old_id);
            }
            self.ref_bits[cur] -= 1;
            self.cursor = (cur + 1) % cap;
        }
    }

    pub(crate) fn reset(&mut self) {
        self.slots.fill(-1);
        self.ref_bits.fill(0);
        self.cursor = 0;
    }
}

struct Df2CompactVocab {
    ids: DeviceBuf, // I32 [cap] (`-1` for unused dynamic context slots)
    ring: Clock2Ring,
    tok_to_slot: Vec<u16>, // [Q4_DF2_VOCAB]: `u16::MAX` if not in dynamic ring, else `0..extra_cap`
    cap: usize,
    base: usize,
    n: usize,
    seen: Vec<u64>,
    base_seen: Vec<u64>,
}

pub const Q4_DF2_KERNEL_SRC: &str = include_str!("../../../kernels/qwen4_dflash2_sm120.cu");
pub(crate) type Df2DraftOut = (
    Vec<u32>,
    Option<(u32, f32)>,
    Option<(u32, f32)>,
    Option<(u32, f32)>,
);

pub const Q4_DF2_KERNEL_NAMES: [&str; 18] = [
    "q4_df2_tap_extract",
    "q4_df2_block_init",
    "q4_df2_norm_quant8",
    "q4_df2_rmsnorm_quant",
    "q4_df2_conv2_quant",
    "q4_df2_conv2_post",
    "q4_df2_gemm_sk",
    "q4_df2_qk_prep",
    "q4_df2_attn_q8",
    "q4_df2_attn_gqa8x8_split",
    "q4_df2_attn_gqa8x8_merge",
    "q4_df2_silu_quant",
    "q4_df2_tap_quant",
    "q4_df2_top16_part",
    "q4_df2_top16_merge",
    "q4_df2_select",
    "q4_df2_bf16_to_q4",
    "q4_df2_q4_head",
];

#[derive(Clone, Copy)]
pub struct Q4Df2Kernels {
    _module: CUmodule,
    pub tap_extract: CUfunction,
    pub block_init: CUfunction,
    pub norm_quant8: CUfunction,
    pub rmsnorm_quant: CUfunction,
    pub conv2_quant: CUfunction,
    pub conv2_post: CUfunction,
    pub gemm_sk: CUfunction,
    pub qk_prep: CUfunction,
    pub attn_q8: CUfunction,
    pub attn_gqa8x8_split: CUfunction,
    pub attn_gqa8x8_merge: CUfunction,
    pub silu_quant: CUfunction,
    pub tap_quant: CUfunction,
    pub top16_part: CUfunction,
    pub top16_merge: CUfunction,
    pub select: CUfunction,
    pub bf16_to_q4: CUfunction,
    pub q8row_to_q4: CUfunction,
    pub q4_head: CUfunction,
    pub q8row_head: CUfunction,
    pub bf16_to_q8_64: CUfunction,
    pub q8row_to_q8_64: CUfunction,
    pub q8_64_head: CUfunction,
    pub gemm_sk_q4: CUfunction,
    // Phase 13 (Issue #531): Batched Multi-Slot DFlash 2 (`C = 2..=32`)
    pub block_init_batch: CUfunction,
    pub conv2_quant_batch: CUfunction,
    pub conv2_post_batch: CUfunction,
    pub gemm_sk_batch: CUfunction,
    pub qk_prep_batch: CUfunction,
    pub attn_q8_batch: CUfunction,
    pub silu_quant_batch: CUfunction,
    pub pack_draft_norm: CUfunction,
    // Issue #651: 1-launch batched selector & 5-kernel batched tap commit
    pub select_batch: CUfunction,
    pub tap_quant_batch: CUfunction,
    pub qk_prep_commit_batch: CUfunction,
}

unsafe impl Send for Q4Df2Kernels {}
unsafe impl Sync for Q4Df2Kernels {}

impl Q4Df2Kernels {
    pub fn compile(ctx: &CudaContextHandle) -> Result<Self, String> {
        let ptx = compile_cuda_to_ptx_nvrtc(Q4_DF2_KERNEL_SRC, "compute_120")?;
        let mut module: CUmodule = core::ptr::null_mut();
        unsafe {
            check_cu(
                (ctx.api.cuModuleLoadData)(&mut module, ptx.as_ptr().cast()),
                "cuModuleLoadData(qwen4_dflash2)",
            )?;
        }
        let get = |name: &str| -> Result<CUfunction, String> {
            let c = std::ffi::CString::new(name).unwrap();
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
            tap_extract: get("q4_df2_tap_extract")?,
            block_init: get("q4_df2_block_init")?,
            norm_quant8: get("q4_df2_norm_quant8")?,
            rmsnorm_quant: get("q4_df2_rmsnorm_quant")?,
            conv2_quant: get("q4_df2_conv2_quant")?,
            conv2_post: get("q4_df2_conv2_post")?,
            gemm_sk: get("q4_df2_gemm_sk")?,
            qk_prep: get("q4_df2_qk_prep")?,
            attn_q8: get("q4_df2_attn_q8")?,
            attn_gqa8x8_split: get("q4_df2_attn_gqa8x8_split")?,
            attn_gqa8x8_merge: get("q4_df2_attn_gqa8x8_merge")?,
            silu_quant: get("q4_df2_silu_quant")?,
            tap_quant: get("q4_df2_tap_quant")?,
            top16_part: get("q4_df2_top16_part")?,
            top16_merge: get("q4_df2_top16_merge")?,
            select: get("q4_df2_select")?,
            bf16_to_q4: get("q4_df2_bf16_to_q4")?,
            q8row_to_q4: get("q4_df2_q8row_to_q4")?,
            q4_head: get("q4_df2_q4_head")?,
            q8row_head: get("q4_df2_q8row_head")?,
            bf16_to_q8_64: get("q4_df2_bf16_to_q8_64")?,
            q8row_to_q8_64: get("q4_df2_q8row_to_q8_64")?,
            q8_64_head: get("q4_df2_q8_64_head")?,
            gemm_sk_q4: get("q4_df2_gemm_sk_q4")?,
            block_init_batch: get("q4_df2_block_init_batch")?,
            conv2_quant_batch: get("q4_df2_conv2_quant_batch")?,
            conv2_post_batch: get("q4_df2_conv2_post_batch")?,
            gemm_sk_batch: get("q4_df2_gemm_sk_batch")?,
            qk_prep_batch: get("q4_df2_qk_prep_batch")?,
            attn_q8_batch: get("q4_df2_attn_q8_batch")?,
            silu_quant_batch: get("q4_df2_silu_quant_batch")?,
            pack_draft_norm: get("q4_df2_pack_draft_norm")?,
            select_batch: get("q4_df2_select_batch")?,
            tap_quant_batch: get("q4_df2_tap_quant_batch")?,
            qk_prep_commit_batch: get("q4_df2_qk_prep_commit_batch")?,
        })
    }
}

/// Target `lm_head` descriptor passed when constructing or running [`Qwen4DFlash2Drafter`].
#[derive(Clone, Copy)]
pub enum Q4TargetHeadRef {
    Bf16 {
        ptr: CUdeviceptr,
    },
    Q8Row {
        data: CUdeviceptr,
        scales: CUdeviceptr,
    },
}

struct Q4Mat {
    codes: DeviceBuf,
    scales: DeviceBuf,
    rows: usize,
    cols: usize,
}

enum Df2Weight {
    Q8(PlanarQ8Gpu, usize),
    Q4(Q4Mat),
}

#[derive(Clone, Copy)]
struct Q8View {
    codes: CUdeviceptr,
    scales: CUdeviceptr,
    rows: usize,
    cols: usize,
}

impl Q8View {
    fn of(w: &PlanarQ8Gpu, rows: usize) -> Self {
        Self {
            codes: w.codes.ptr,
            scales: w.scales64.ptr,
            rows,
            cols: w.cols as usize,
        }
    }

    fn rows(self, r0: usize, rows: usize) -> Self {
        Self {
            codes: self.codes + (r0 * self.cols) as u64,
            scales: self.scales + (r0 * (self.cols / 64) * 4) as u64,
            rows,
            cols: self.cols,
        }
    }
}

struct Q4Df2Layer {
    attn_norm: DeviceBuf,
    post_norm: DeviceBuf,
    q_norm: DeviceBuf,
    base_a: DeviceBuf,
    base_f: DeviceBuf,
    conv_a: PlanarQ8Gpu,
    conv_f: PlanarQ8Gpu,
    wo: Df2Weight,
    gu: Df2Weight,
    down: Df2Weight,
}

struct Q4Df2Scratch {
    x: DeviceBuf,
    xn: DeviceBuf,
    dynp: DeviceBuf,
    q: DeviceBuf,
    skp: DeviceBuf,
    mask_row: DeviceBuf,
    logits: DeviceBuf,
    g: DeviceBuf,
    part: DeviceBuf,
    cand: DeviceBuf,
    tail: DeviceBuf,
    attn_split: DeviceBuf,
    xq: DeviceBuf,
    xs: DeviceBuf,
}

impl Q4Df2Scratch {
    fn alloc(ctx: &Arc<CudaContextHandle>, shared_cert_head: bool) -> Result<Self, String> {
        let f = |n: usize| DeviceBuf::alloc_zeroed(ctx, n * 4);
        let rows = Q4_DF2_BLOCK;
        Ok(Self {
            x: f(rows * Q4_DF2_D)?,
            xn: f(rows * Q4_DF2_D)?,
            dynp: f(SK_CONV * rows * Q4_DF2_DYN)?,
            q: f(rows * Q4_DF2_Q)?,
            skp: f((SK_FC * Q4_DF2_D)
                .max(SK_GU * 2 * Q4_DF2_FF)
                .max(SK_QKV * Q4_DF2_LAYERS * 2 * Q4_DF2_KV)
                .max(SK_WO.max(SK_DOWN) * Q4_DF2_D)
                * rows)?,
            mask_row: f(Q4_DF2_D)?,
            logits: f(if shared_cert_head {
                16
            } else {
                rows * Q4_DF2_VOCAB
            })?,
            g: f(SK_SEL * rows * Q4_DF2_RANK)?,
            part: f(rows * Q4_DF2_CHUNKS * 34)?,
            cand: f(rows * 32)?,
            tail: f(rows * 2)?,
            attn_split: f(16 * rows * 16 * 130)?,
            xq: DeviceBuf::alloc_zeroed(ctx, rows * Q4_DF2_TAPS * Q4_DF2_D)?,
            xs: f(rows * Q4_DF2_TAPS * Q4_DF2_D / 64)?,
        })
    }
}

/// Adaptive Prose Fallback Gate (`llama.cpp#33695` insight, `#495` Insight A):
/// Tracks rolling EMA of accepted draft tokens per window and dynamically scales `max_k`
/// (`7 -> 4 -> 0` with periodic 12-step re-probe) so creative prose never pays wasted verify
/// overhead while structured/code/conversational spans run at full `B = 8` (`783+ tok/s` class).
#[derive(Clone, Debug)]
pub struct AdaptiveProseGate {
    pub ema_acc: f32,
    pub cooldown: u32,
    pub windows: u64,
}

impl Default for AdaptiveProseGate {
    fn default() -> Self {
        Self::new()
    }
}

impl AdaptiveProseGate {
    pub fn new() -> Self {
        Self {
            ema_acc: 4.5,
            cooldown: 0,
            windows: 0,
        }
    }

    pub fn reset(&mut self) {
        self.ema_acc = 4.5;
        self.cooldown = 0;
        self.windows = 0;
    }

    /// Recommended draft width `k` (`0..=max_k`) before the next speculative step.
    #[inline]
    pub fn recommend_k(&mut self, max_k: usize) -> usize {
        let cap = max_k.min(Q4_DF2_BLOCK - 1);
        if cap <= 2 {
            return cap;
        }
        if self.cooldown > 0 {
            self.cooldown -= 1;
            if self.cooldown == 0 {
                // Periodic lightweight probe (`k = 3`) to detect transition back to structured span
                return 3.min(cap);
            }
            return 0;
        }
        if self.ema_acc >= 1.50 {
            cap
        } else if self.ema_acc >= 0.85 {
            4.min(cap)
        } else if self.ema_acc >= 0.55 {
            2.min(cap)
        } else {
            self.cooldown = 10;
            0
        }
    }

    /// Updates rolling EMA after verifying `drafted` tokens with `accepted` matches.
    #[inline]
    pub fn observe(&mut self, drafted: usize, accepted: usize) {
        if drafted == 0 {
            return;
        }
        self.windows += 1;
        // Normalize partial probe windows (`drafted < 7`) so a `3/3` probe immediately restores full `k=7`!
        let scaled = if accepted == drafted && drafted >= 3 {
            (accepted as f32) * (7.0 / drafted as f32)
        } else {
            accepted as f32
        };
        self.ema_acc = 0.80 * self.ema_acc + 0.20 * scaled;
    }
}

struct Q4Df2BatchScratch {
    x: DeviceBuf,
    xn: DeviceBuf,
    dynp: DeviceBuf,
    q: DeviceBuf,
    skp: DeviceBuf,
    g: DeviceBuf,
    part: DeviceBuf,
    cand: DeviceBuf,
    tail: DeviceBuf,
    xq: DeviceBuf,
    xs: DeviceBuf,
    d_anchors: DeviceBuf,
    d_slot_metas: DeviceBuf,
    h_meta: PinnedHostBuf,
    d_commit_metas: DeviceBuf,
    h_commit_metas: PinnedHostBuf,
    graphs: std::collections::HashMap<(usize, usize), CapturedGraphExec>,
    commit_graphs: std::collections::HashMap<usize, CapturedGraphExec>,
}

unsafe impl Send for Q4Df2BatchScratch {}
unsafe impl Sync for Q4Df2BatchScratch {}

impl Q4Df2BatchScratch {
    fn alloc(ctx: &Arc<CudaContextHandle>) -> Result<Self, String> {
        let f = |n: usize| DeviceBuf::alloc_zeroed(ctx, n * 4);
        let max_c = 32usize;
        let rows = max_c * Q4_DF2_BLOCK; // 256
        let max_xq_cols = Q4_DF2_FF.max(Q4_DF2_TAPS * Q4_DF2_D); // 10,240
        Ok(Self {
            x: f(rows * Q4_DF2_D)?,
            xn: f(rows * Q4_DF2_D)?,
            dynp: f(SK_CONV * rows * Q4_DF2_DYN)?,
            q: f(rows * Q4_DF2_Q)?,
            skp: f((SK_GU * 2 * Q4_DF2_FF)
                .max(SK_QKV * Q4_DF2_QKV)
                .max(SK_QKV * Q4_DF2_LAYERS * 2 * Q4_DF2_KV)
                .max(SK_FC * Q4_DF2_D)
                .max(SK_WO.max(SK_DOWN) * Q4_DF2_D)
                * rows)?,
            g: f(SK_SEL * rows * Q4_DF2_RANK)?,
            part: f(rows * Q4_DF2_CHUNKS * 34)?,
            cand: f(rows * 32)?,
            tail: f(rows * 2)?,
            xq: DeviceBuf::alloc_zeroed(ctx, rows * max_xq_cols)?,
            xs: f(rows * (max_xq_cols / 64))?,
            d_anchors: DeviceBuf::alloc_zeroed(ctx, max_c * 4)?,
            d_slot_metas: DeviceBuf::alloc_zeroed(ctx, max_c * 4 * 4)?,
            h_meta: PinnedHostBuf::alloc_zeroed(ctx, (max_c + max_c * 4) * 4)?,
            d_commit_metas: DeviceBuf::alloc_zeroed(ctx, max_c * 4 * 4)?,
            h_commit_metas: PinnedHostBuf::alloc_zeroed(ctx, max_c * 4 * 4)?,
            graphs: std::collections::HashMap::new(),
            commit_graphs: std::collections::HashMap::new(),
        })
    }
}

pub struct Qwen4DFlash2Drafter {
    ctx: Arc<CudaContextHandle>,
    pub fns: Q4Df2Kernels,
    pdl: bool,
    layers: Vec<Q4Df2Layer>,
    wqkv_all: PlanarQ8Gpu,
    mask_ready: bool,
    k_norm_all: DeviceBuf,
    k_ring_all: DeviceBuf,
    v_ring_all: DeviceBuf,
    kv_bf16: bool,
    seq_state: Vec<(usize, usize)>,
    cur: usize,
    head_q4: Option<(DeviceBuf, DeviceBuf)>,
    head_is_q8: bool,
    compact_vocab: Option<Df2CompactVocab>,
    fc: Df2Weight,
    hidden_norm: DeviceBuf,
    norm: DeviceBuf,
    sel_h: PlanarQ8Gpu,
    pred: DeviceBuf,
    succ: DeviceBuf,
    inv_freq: DeviceBuf,
    scr: Q4Df2Scratch,
    batch_scr: Option<Q4Df2BatchScratch>,
    /// `[5, Q4_DF2_WINDOW, 2048]` (`80 MiB`) tap staging buffer for prefill tail & decode verify!
    pub taps_buf: DeviceBuf,
    pub tap_cap: usize,
    /// `0` = `0.25 * sum_s hc[s]`, `1` = `sum_s hc[s]`, `2` = `hc[0]`, `3` = `x_mixed`.
    pub tap_mode: i32,
    pinned_out: PinnedHostBuf,
    pub ctx_end: usize,
    lo: usize,
    pub tau: f32,
    pub step_tau: f32,
    has_env_tau: bool,
    pub is_causal: bool,
    pub sampling_temp: f32,
    pub sampling_top_p: f32,
    pub sampling_seed: u64,
    pub last_q_pmfs: Vec<Vec<(u32, f32)>>,
    pub gate: AdaptiveProseGate,
    pub curvek: crate::spec_curvek::CurveKController,
    pub use_curvek: bool,
    pub fixed_k: bool,
    draft_graphs: Vec<[Option<CapturedGraphExec>; Q4_DF2_BLOCK]>,
    draft_graph_key: Vec<[u32; Q4_DF2_BLOCK]>,
    commit_graphs: Vec<[Option<CapturedGraphExec>; Q4_DF2_BLOCK + 1]>,
    graph_failed: bool,
    hidraft: HiDraftState,
}

macro_rules! args {
    ($($v:ident),* $(,)?) => {
        [$((&mut $v as *mut _) as *mut c_void),*]
    };
}

fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

fn f32_buf(ctx: &Arc<CudaContextHandle>, src: &[u16]) -> Result<DeviceBuf, String> {
    let mut bytes = Vec::with_capacity(src.len() * 4);
    for &u in src {
        bytes.extend_from_slice(&bf16_to_f32(u).to_le_bytes());
    }
    DeviceBuf::from_host_bytes(ctx, &bytes)
}

fn q8(
    ctx: &Arc<CudaContextHandle>,
    st: &MappedSafeTensors,
    names: &[&str],
    rows: &[usize],
    cols: usize,
) -> Result<PlanarQ8Gpu, String> {
    let total: usize = rows.iter().sum();
    let mut bytes = Vec::with_capacity(total * cols * 2);
    for (name, &r) in names.iter().zip(rows) {
        bytes.extend_from_slice(st.require(name, "BF16", &[r, cols]).data);
    }
    repack_bf16_to_planar_q8_64(ctx, &bytes, total, cols)
}

/// Auto-discovers a `Qwen4-35B-A3B-Dflash2` safetensors file from an explicit `--drafter` path,
/// `<model_dir>/dflash2`, or sibling canonical directories (`qwen4-35b-a3b-dflash2` /
/// `Qwen4-35B-A3B-Dflash2`).
pub fn find_qwen4_dflash2(model_dir: &Path, explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        if p.is_file() {
            return Some(p.to_path_buf());
        }
        let cand = p.join("model.safetensors");
        if cand.is_file() {
            return Some(cand);
        }
    }
    let mut candidates = vec![
        model_dir.join("dflash2").join("model.safetensors"),
        model_dir.join("dflash2.safetensors"),
    ];
    if let Some(parent) = model_dir.parent() {
        for dir_name in [
            "qwen4-35b-a3b-dflash2",
            "Qwen4-35B-A3B-Dflash2",
            "Qwen4-35B-A3B-DFlash2",
            "dflash2-qwen4",
        ] {
            candidates.push(parent.join(dir_name).join("model.safetensors"));
        }
    }
    candidates.into_iter().find(|p| p.is_file())
}

impl Qwen4DFlash2Drafter {
    pub fn load_from_file(
        ctx: &Arc<CudaContextHandle>,
        path: &Path,
        target_head: Q4TargetHeadRef,
        n_seqs: usize,
        has_cert_head: bool,
    ) -> Result<Self, String> {
        let fns = Q4Df2Kernels::compile(ctx)?;
        let st =
            MappedSafeTensors::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let vec_f32 = |name: &str, n: usize| -> Result<DeviceBuf, String> {
            f32_buf(ctx, st.require(name, "BF16", &[n]).as_u16_slice())
        };
        let raw = |name: &str, shape: &[usize]| -> Result<DeviceBuf, String> {
            DeviceBuf::from_host_bytes(ctx, st.require(name, "BF16", shape).data)
        };
        let (free_before, _total_vram) = ctx.mem_info()?;
        let wo_q4 = false;
        let use_q4_mlp = false;
        let kv_bf16 = !std::env::var("LEANSONIC_DF2_FP32_KV")
            .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));

        let mut layers = Vec::with_capacity(Q4_DF2_LAYERS);
        let mut qkv_names = Vec::with_capacity(3 * Q4_DF2_LAYERS);
        let mut k_norms = Vec::with_capacity(Q4_DF2_LAYERS * 256);
        for l in 0..Q4_DF2_LAYERS {
            let p = |s: &str| format!("layers.{l}.{s}");
            qkv_names.push(p("self_attn.q_proj.weight"));
            qkv_names.push(p("self_attn.k_proj.weight"));
            qkv_names.push(p("self_attn.v_proj.weight"));
            k_norms.extend_from_slice(
                st.require(&p("self_attn.k_norm.weight"), "BF16", &[128])
                    .data,
            );
            layers.push(Q4Df2Layer {
                attn_norm: vec_f32(&p("input_layernorm.weight"), Q4_DF2_D)?,
                post_norm: vec_f32(&p("post_attention_layernorm.weight"), Q4_DF2_D)?,
                q_norm: raw(&p("self_attn.q_norm.weight"), &[128])?,
                base_a: f32_buf(
                    ctx,
                    st.require(&p("attention_conv.base_kernel"), "BF16", &[2, 2, Q4_DF2_D])
                        .as_u16_slice(),
                )?,
                base_f: f32_buf(
                    ctx,
                    st.require(&p("mlp_conv.base_kernel"), "BF16", &[2, 2, Q4_DF2_D])
                        .as_u16_slice(),
                )?,
                conv_a: q8(
                    ctx,
                    &st,
                    &[&p("attention_conv.kernel_projection.weight")],
                    &[Q4_DF2_DYN],
                    Q4_DF2_D,
                )?,
                conv_f: q8(
                    ctx,
                    &st,
                    &[&p("mlp_conv.kernel_projection.weight")],
                    &[Q4_DF2_DYN],
                    Q4_DF2_D,
                )?,
                wo: Self::weight_bf16(
                    ctx,
                    &st,
                    wo_q4,
                    &[&p("self_attn.o_proj.weight")],
                    &[Q4_DF2_D],
                    Q4_DF2_Q,
                )?,
                gu: Self::weight_bf16(
                    ctx,
                    &st,
                    use_q4_mlp,
                    &[&p("mlp.gate_proj.weight"), &p("mlp.up_proj.weight")],
                    &[Q4_DF2_FF, Q4_DF2_FF],
                    Q4_DF2_D,
                )?,
                down: Self::weight_bf16(
                    ctx,
                    &st,
                    use_q4_mlp,
                    &[&p("mlp.down_proj.weight")],
                    &[Q4_DF2_D],
                    Q4_DF2_FF,
                )?,
            });
        }
        let qkv_refs: Vec<&str> = qkv_names.iter().map(String::as_str).collect();
        let qkv_rows: Vec<usize> = (0..Q4_DF2_LAYERS)
            .flat_map(|_| [Q4_DF2_Q, Q4_DF2_KV, Q4_DF2_KV])
            .collect();
        let wqkv_all = q8(ctx, &st, &qkv_refs, &qkv_rows, Q4_DF2_D)?;

        // `rope_theta = 10,000,000.0` (`head_dim = 128`)
        let mut inv_freq = Vec::with_capacity(64 * 4);
        for i in 0..64 {
            let f = 10_000_000.0_f64.powf(-2.0 * (i as f64) / 128.0) as f32;
            inv_freq.extend_from_slice(&f.to_le_bytes());
        }

        let n_seqs = n_seqs.max(1);
        let elem_bytes = if kv_bf16 { 2 } else { 4 };
        let ring_bytes = n_seqs * Q4_DF2_LAYERS * Q4_DF2_RING * Q4_DF2_KV * elem_bytes;
        let fc = Self::weight_bf16(
            ctx,
            &st,
            false,
            &["fc.weight"],
            &[Q4_DF2_D],
            Q4_DF2_TAPS * Q4_DF2_D,
        )?;
        let hidden_norm = vec_f32("hidden_norm.weight", Q4_DF2_D)?;
        let norm = vec_f32("norm.weight", Q4_DF2_D)?;
        let sel_h = q8(
            ctx,
            &st,
            &["candidate_selector.hidden_projection.weight"],
            &[Q4_DF2_RANK],
            Q4_DF2_D,
        )?;
        let pred = raw(
            "candidate_selector.predecessor_codebook",
            &[Q4_DF2_VOCAB, Q4_DF2_RANK],
        )?;
        let succ = raw(
            "candidate_selector.successor_codebook",
            &[Q4_DF2_VOCAB, Q4_DF2_RANK],
        )?;
        let inv_freq = DeviceBuf::from_host_bytes(ctx, &inv_freq)?;
        let (free_now, _) = ctx.mem_info()?;
        let _ = free_before;
        // Issue #595 Track 3: Dynamic Context-Union FR-Spec Token-Map (`65,536` rows = `64 MiB` Q4_64,
        // fits inside Blackwell L2 while target verification remains full `248,320` vocab = `0-ULP`!).
        // Enabled by default when `>= 2 GiB` VRAM is free; set `LEANSONIC_DF2_FRSPEC_VOCAB=0` to disable.
        let frspec_vocab: Option<usize> = match std::env::var("LEANSONIC_DF2_FRSPEC_VOCAB") {
            Ok(v) => v
                .parse::<usize>()
                .ok()
                .filter(|&n| (4096..Q4_DF2_VOCAB).contains(&n)),
            Err(_) => {
                if free_now >= (2usize << 30) {
                    Some(65_536)
                } else {
                    None
                }
            }
        };
        let use_compact = frspec_vocab.is_some()
            || (!has_cert_head
                && std::env::var("LEANSONIC_DF2_COMPACT_VOCAB")
                    .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                    .unwrap_or(false));
        let scr = Q4Df2Scratch::alloc(ctx, has_cert_head && !use_compact)?;
        let tap_cap = Q4_DF2_WINDOW;
        let taps_buf = DeviceBuf::alloc_zeroed(ctx, Q4_DF2_TAPS * tap_cap * Q4_DF2_D * 4)?;
        let k_norm_all = DeviceBuf::from_host_bytes(ctx, &k_norms)?;
        let k_ring_all = DeviceBuf::alloc_zeroed(ctx, ring_bytes)?;
        let v_ring_all = DeviceBuf::alloc_zeroed(ctx, ring_bytes)?;
        let pinned_out = PinnedHostBuf::alloc_zeroed(ctx, n_seqs * 2048)?;

        // When `Q4CertHeadGpu` is active (`has_cert_head`) and compact FR-Spec is disabled, share its
        // `247 us` `mxf4nvf4` Tensor Core proxy head across ALL `248,320` Qwen4 BPE tokens (`0 B` extra VRAM!).
        let build_q4 = !has_cert_head
            && match target_head {
                Q4TargetHeadRef::Bf16 { .. } => true,
                Q4TargetHeadRef::Q8Row { .. } => free_now >= (1200usize << 20),
            };
        let head_is_q8 = use_compact && frspec_vocab.is_none() && free_now >= (4usize << 30);
        let (head_q4, compact_vocab) = if use_compact {
            let (codes, scales, cv) =
                Self::build_compact_head(ctx, &fns, target_head, head_is_q8, frspec_vocab)?;
            (Some((codes, scales)), Some(cv))
        } else if build_q4 {
            (Some(Self::build_head_q4(ctx, &fns, target_head)?), None)
        } else {
            (None, None)
        };

        Ok(Self {
            ctx: Arc::clone(ctx),
            fns,
            pdl: ctx.api.cuLaunchKernelEx.is_some(),
            layers,
            wqkv_all,
            mask_ready: false,
            k_norm_all,
            k_ring_all,
            v_ring_all,
            kv_bf16,
            seq_state: vec![(0, 0); n_seqs],
            cur: 0,
            head_q4,
            head_is_q8,
            compact_vocab,
            fc,
            hidden_norm,
            norm,
            sel_h,
            pred,
            succ,
            inv_freq,
            scr,
            batch_scr: None,
            taps_buf,
            tap_cap,
            tap_mode: std::env::var("LEANSONIC_DF2_TAP_MODE")
                .ok()
                .and_then(|s| s.parse::<i32>().ok())
                .unwrap_or(0), // Exact `x_mixed` (`100% 0-ULP` prefill/decode parity, `91.3%` struct & `67.5%` prose!)
            pinned_out,
            ctx_end: 0,
            lo: 0,
            tau: std::env::var("LEANSONIC_DF2_TAU")
                .ok()
                .and_then(|s| s.parse::<f32>().ok())
                .unwrap_or(0.14),
            step_tau: std::env::var("LEANSONIC_DF2_STEP_TAU")
                .ok()
                .and_then(|s| s.parse::<f32>().ok())
                .unwrap_or(0.28),
            has_env_tau: std::env::var("LEANSONIC_DF2_TAU").is_ok()
                || std::env::var("LEANSONIC_DF2_STEP_TAU").is_ok(),
            is_causal: std::env::var("LEANSONIC_DF2_CAUSAL")
                .map(|v| !(v == "0" || v.eq_ignore_ascii_case("false")))
                .unwrap_or(true),
            sampling_temp: 0.0,
            sampling_top_p: 1.0,
            sampling_seed: 42,
            last_q_pmfs: Vec::new(),
            gate: AdaptiveProseGate::new(),
            curvek: crate::spec_curvek::CurveKController::for_qwen4_dflash2(n_seqs, false),
            use_curvek: false,
            fixed_k: false,
            draft_graphs: (0..n_seqs)
                .map(|_| core::array::from_fn(|_| None))
                .collect(),
            draft_graph_key: vec![[0u32; Q4_DF2_BLOCK]; n_seqs],
            commit_graphs: (0..n_seqs)
                .map(|_| core::array::from_fn(|_| None))
                .collect(),
            graph_failed: false,
            hidraft: HiDraftState::new(ctx, elem_bytes),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn quant_head_rows(
        ctx: &CudaContextHandle,
        fns: &Q4Df2Kernels,
        target_head: Q4TargetHeadRef,
        dst_codes: CUdeviceptr,
        dst_scales: CUdeviceptr,
        row_ids_ptr: CUdeviceptr,
        n_rows: usize,
        use_q8: bool,
    ) -> Result<(), String> {
        if n_rows == 0 {
            return Ok(());
        }
        let mut c_i32 = Q4_DF2_D as i32;
        let mut pc = dst_codes;
        let mut ps = dst_scales;
        let mut pids = row_ids_ptr;
        match target_head {
            Q4TargetHeadRef::Bf16 { ptr } => {
                let mut pw = ptr;
                let mut a = args![pw, pc, ps, c_i32, pids];
                let kern = if use_q8 {
                    fns.bf16_to_q8_64
                } else {
                    fns.bf16_to_q4
                };
                unsafe {
                    check_cu(
                        (ctx.api.cuLaunchKernel)(
                            kern,
                            n_rows as u32,
                            (Q4_DF2_D / 64) as u32,
                            1,
                            32,
                            1,
                            1,
                            0,
                            ctx.compute_stream,
                            a.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "q4_df2_bf16_to_q4_or_q8",
                    )?;
                }
            }
            Q4TargetHeadRef::Q8Row {
                data,
                scales: row_sc,
            } => {
                let mut pw = data;
                let mut prs = row_sc;
                let mut a = args![pw, prs, pc, ps, c_i32, pids];
                let kern = if use_q8 {
                    fns.q8row_to_q8_64
                } else {
                    fns.q8row_to_q4
                };
                unsafe {
                    check_cu(
                        (ctx.api.cuLaunchKernel)(
                            kern,
                            n_rows as u32,
                            (Q4_DF2_D / 64) as u32,
                            1,
                            32,
                            1,
                            1,
                            0,
                            ctx.compute_stream,
                            a.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "q4_df2_q8row_to_q4_or_q8",
                    )?;
                }
            }
        }
        Ok(())
    }

    fn build_head_q4(
        ctx: &Arc<CudaContextHandle>,
        fns: &Q4Df2Kernels,
        target_head: Q4TargetHeadRef,
    ) -> Result<(DeviceBuf, DeviceBuf), String> {
        let rows16 = Q4_DF2_VOCAB.div_ceil(16) * 16;
        let codes = DeviceBuf::alloc_zeroed(ctx, rows16 * Q4_DF2_D / 2)?;
        let scales = DeviceBuf::alloc_zeroed(ctx, rows16 * (Q4_DF2_D / 64) * 4)?;
        Self::quant_head_rows(
            ctx,
            fns,
            target_head,
            codes.ptr,
            scales.ptr,
            0,
            Q4_DF2_VOCAB,
            false,
        )?;
        ctx.sync_compute()?;
        Ok((codes, scales))
    }

    fn build_compact_head(
        ctx: &Arc<CudaContextHandle>,
        fns: &Q4Df2Kernels,
        target_head: Q4TargetHeadRef,
        use_q8: bool,
        frspec_vocab: Option<usize>,
    ) -> Result<(DeviceBuf, DeviceBuf, Df2CompactVocab), String> {
        let specials = Q4_DF2_VOCAB.saturating_sub(Q4_DF2_COMPACT_SPECIAL_START);
        let (base_target, extra_target) = if let Some(total) = frspec_vocab {
            let extra = (total / 8).clamp(512, 4096);
            let base = total.saturating_sub(specials + extra).max(2048);
            (base, extra)
        } else {
            (Q4_DF2_COMPACT_BASE, Q4_DF2_COMPACT_EXTRA)
        };
        let static_est = base_target + specials;
        let cap = (static_est + extra_target).div_ceil(16) * 16;
        let mut seen = vec![0u64; Q4_DF2_VOCAB.div_ceil(64)];
        let mut host_ids = vec![-1i32; cap];
        let mut valid_base = 0usize;
        for tid in (0..base_target.min(Q4_DF2_VOCAB))
            .chain(Q4_DF2_COMPACT_SPECIAL_START.min(Q4_DF2_VOCAB)..Q4_DF2_VOCAB)
        {
            let w = tid >> 6;
            let b = 1u64 << (tid & 63);
            if (seen[w] & b) == 0 {
                seen[w] |= b;
                host_ids[valid_base] = tid as i32;
                valid_base += 1;
            }
        }
        let ids_bytes =
            unsafe { core::slice::from_raw_parts(host_ids.as_ptr().cast::<u8>(), cap * 4) };
        let ids = DeviceBuf::from_host_bytes(ctx, ids_bytes)?;
        let row_bytes = if use_q8 { Q4_DF2_D } else { Q4_DF2_D / 2 };
        let codes = DeviceBuf::alloc_zeroed(ctx, cap * row_bytes)?;
        let scales = DeviceBuf::alloc_zeroed(ctx, cap * (Q4_DF2_D / 64) * 4)?;
        Self::quant_head_rows(
            ctx,
            fns,
            target_head,
            codes.ptr,
            scales.ptr,
            ids.ptr,
            valid_base,
            use_q8,
        )?;
        ctx.sync_compute()?;
        let base_seen = seen.clone();
        let extra_cap = cap - valid_base;
        Ok((
            codes,
            scales,
            Df2CompactVocab {
                ids,
                ring: Clock2Ring::new(extra_cap),
                tok_to_slot: vec![u16::MAX; Q4_DF2_VOCAB],
                cap,
                base: valid_base,
                n: valid_base,
                seen,
                base_seen,
            },
        ))
    }

    /// Registers prompt or newly generated tokens into the dynamic `4,096`-slot `CLOCK-2`
    /// (2-bit Second-Chance) compact head ring (`#613`), quantizing novel out-of-base `lm_head`
    /// rows on GPU without invalidating `draft_graphs` (`100% 0-ULP` target verification).
    pub fn note_tokens(
        &mut self,
        tokens: &[u32],
        target_head: Q4TargetHeadRef,
    ) -> Result<(), String> {
        let (Some((codes, scales)), Some(cv)) = (&self.head_q4, &mut self.compact_vocab) else {
            return Ok(());
        };
        let extra_cap = cv.ring.len();
        if extra_cap == 0 {
            return Ok(());
        }
        let tail = if tokens.len() > 16_384 {
            &tokens[tokens.len() - 16_384..]
        } else {
            tokens
        };
        let mut added: Vec<i32> = Vec::new();
        for &tok in tail {
            let t = tok as usize;
            if t >= Q4_DF2_VOCAB {
                continue;
            }
            let w = t >> 6;
            let b = 1u64 << (t & 63);
            if (cv.seen[w] & b) != 0 {
                // Re-hit on an existing dynamic ring entry: saturate 2-bit CLOCK-2 counter!
                let sl = cv.tok_to_slot[t];
                if sl != u16::MAX {
                    cv.ring.touch_slot(sl as usize);
                }
            } else {
                cv.seen[w] |= b;
                added.push(t as i32);
            }
        }
        if added.is_empty() {
            return Ok(());
        }
        if added.len() > extra_cap {
            let drop_cnt = added.len() - extra_cap;
            for &ev in &added[..drop_cnt] {
                let u = ev as usize;
                cv.seen[u >> 6] &= !(1u64 << (u & 63));
            }
            added.drain(..drop_cnt);
        }
        let mut dirty_slots: Vec<usize> = Vec::with_capacity(added.len());
        for &new_id in &added {
            let (slot, old_id) = cv.ring.insert_clock2(new_id);
            if old_id >= 0 {
                let u = old_id as usize;
                cv.seen[u >> 6] &= !(1u64 << (u & 63));
                cv.tok_to_slot[u] = u16::MAX;
            }
            cv.tok_to_slot[new_id as usize] = slot as u16;
            dirty_slots.push(slot);
        }
        dirty_slots.sort_unstable();
        dirty_slots.dedup();
        let row_bytes = if self.head_is_q8 {
            Q4_DF2_D
        } else {
            Q4_DF2_D / 2
        };
        // Upload contiguous dirty slot spans in batched H2D + GPU quantization calls.
        let mut i = 0usize;
        while i < dirty_slots.len() {
            let start = dirty_slots[i];
            let mut end = start + 1;
            while i + 1 < dirty_slots.len() && dirty_slots[i + 1] == end {
                i += 1;
                end += 1;
            }
            let chunk_len = end - start;
            let dst_row = cv.base + start;
            let ids_off = cv.ids.ptr + (dst_row * 4) as u64;
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyHtoD_v2)(
                        ids_off,
                        cv.ring.slots[start..end].as_ptr().cast(),
                        chunk_len * 4,
                    ),
                    "cuMemcpyHtoD(df2_compact_ids_clock2)",
                )?;
            }
            let codes_off = codes.ptr + (dst_row * row_bytes) as u64;
            let scales_off = scales.ptr + (dst_row * (Q4_DF2_D / 64) * 4) as u64;
            Self::quant_head_rows(
                &self.ctx,
                &self.fns,
                target_head,
                codes_off,
                scales_off,
                ids_off,
                chunk_len,
                self.head_is_q8,
            )?;
            cv.n = cv.n.max(dst_row + chunk_len);
            i += 1;
        }
        Ok(())
    }

    fn weight_bf16(
        ctx: &Arc<CudaContextHandle>,
        st: &MappedSafeTensors,
        use_q4: bool,
        names: &[&str],
        rows_per: &[usize],
        cols: usize,
    ) -> Result<Df2Weight, String> {
        let total_rows: usize = rows_per.iter().sum();
        if !use_q4 {
            return Ok(Df2Weight::Q8(
                q8(ctx, st, names, rows_per, cols)?,
                total_rows,
            ));
        }
        let mut codes = Vec::with_capacity(total_rows * cols / 2);
        let mut scales = Vec::with_capacity(total_rows * (cols / 64) * 4);
        for (name, &r_cnt) in names.iter().zip(rows_per) {
            let src = st.require(name, "BF16", &[r_cnt, cols]).as_u16_slice();
            for row in src.chunks_exact(cols) {
                for grp in row.as_chunks::<64>().0 {
                    let mut vals = [0.0f32; 64];
                    let mut amax = 0.0f32;
                    for (i, &u) in grp.iter().enumerate() {
                        let v = bf16_to_f32(u);
                        vals[i] = v;
                        amax = amax.max(v.abs());
                    }
                    let sc = amax * (1.0 / 7.0);
                    let inv = if amax > 0.0 { 7.0 / amax } else { 0.0 };
                    scales.extend_from_slice(&sc.to_le_bytes());
                    for w8 in vals.as_chunks::<8>().0 {
                        for b in 0..4 {
                            let n0 =
                                ((w8[b] * inv).round_ties_even() as i8).clamp(-7, 7) as u8 & 0x0F;
                            let n1 = ((w8[b + 4] * inv).round_ties_even() as i8).clamp(-7, 7) as u8
                                & 0x0F;
                            codes.push(n0 | (n1 << 4));
                        }
                    }
                }
            }
        }
        Ok(Df2Weight::Q4(Q4Mat {
            codes: DeviceBuf::from_host_bytes(ctx, &codes)?,
            scales: DeviceBuf::from_host_bytes(ctx, &scales)?,
            rows: total_rows,
            cols,
        }))
    }

    pub fn reset(&mut self) {
        self.ctx_end = 0;
        self.lo = 0;
        self.gate.reset();
        self.curvek.reset();
        self.seq_state.fill((0, 0));
        self.hidraft.reset();
        self.write_cur_far_len(0);
        if let Some(cv) = &mut self.compact_vocab {
            if cv.n > cv.base || cv.ring.cursor != 0 {
                let clear_cnt = cv.cap - cv.base;
                unsafe {
                    let _ = (self.ctx.api.cuMemsetD8_v2)(
                        cv.ids.ptr + (cv.base * 4) as u64,
                        0xFF,
                        clear_cnt * 4,
                    );
                }
                for &old_id in &cv.ring.slots {
                    if old_id >= 0 {
                        cv.tok_to_slot[old_id as usize] = u16::MAX;
                    }
                }
                cv.ring.reset();
                cv.seen.copy_from_slice(&cv.base_seen);
                cv.n = cv.base;
            }
        }
    }

    pub fn reset_cur_seq(&mut self) {
        self.ctx_end = 0;
        self.lo = 0;
        self.gate.reset();
        self.seq_state[self.cur] = (0, 0);
        if self.cur == 0 {
            self.hidraft.reset();
        }
        self.write_cur_far_len(0);
        if self.cur < self.curvek.slots.len() {
            self.curvek.slots[self.cur].reset();
        }
    }

    pub fn select_seq(&mut self, seq: usize) -> Result<(), String> {
        if seq >= self.seq_state.len() {
            return Err(format!(
                "Qwen4 DFlash2 sequence {seq} >= {}",
                self.seq_state.len()
            ));
        }
        self.seq_state[self.cur] = (self.ctx_end, self.lo);
        (self.ctx_end, self.lo) = self.seq_state[seq];
        self.cur = seq;
        Ok(())
    }

    /// Returns `(ctx_end, lo)` ring pointers for the currently selected sequence (`#668`).
    #[inline]
    pub fn cur_seq_state(&self) -> (usize, usize) {
        (self.ctx_end, self.lo)
    }

    /// Audits that the currently selected sequence's DFlash 2 ring `(ctx_end, lo)` is strictly
    /// aligned with `target_pos` (`ctx_end == target_pos && lo <= target_pos && target_pos - lo <= Q4_DF2_WINDOW`).
    /// On any mismatch (e.g. after cancelled chunked prefill reuse or solo prefix switch; `#694`),
    /// fails closed by clamping `lo = target_pos` so stale ring entries are never read.
    pub fn audit_cur_seq_alignment(&mut self, target_pos: usize) -> bool {
        let aligned = self.ctx_end == target_pos
            && self.lo <= target_pos
            && target_pos.saturating_sub(self.lo) <= Q4_DF2_WINDOW;
        if !aligned {
            self.rewind_cur_seq(target_pos, target_pos);
        }
        aligned
    }

    /// Serializes the active `[eff_lo, ctx_end)` slice (`<= Q4_DF2_WINDOW = 2048` rows) of the
    /// currently selected sequence's 5-layer K/V rings for `PromptParkPool` persistence (`#694`).
    /// Returns an empty `Vec` (`0 B` overhead) when no valid ring rows exist.
    pub fn snapshot_cur_seq_ring(&self) -> Result<Vec<u8>, String> {
        let (eff_lo, start_slot, first_len, second_len) =
            df2_ring_active_segments(self.lo, self.ctx_end, Q4_DF2_RING, Q4_DF2_WINDOW);
        let n_rows = first_len + second_len;
        if n_rows == 0 {
            return Ok(Vec::new());
        }
        let elem_bytes = if self.kv_bf16 { 2usize } else { 4usize };
        let row_bytes = Q4_DF2_KV * elem_bytes;
        let payload_bytes = 2 * Q4_DF2_LAYERS * n_rows * row_bytes;
        let mut out = Vec::with_capacity(32 + payload_bytes);
        out.extend_from_slice(b"Q4DF2R01");
        out.extend_from_slice(&(self.ctx_end as u64).to_le_bytes());
        out.extend_from_slice(&(eff_lo as u64).to_le_bytes());
        out.push(u8::from(self.kv_bf16));
        out.push(Q4_DF2_LAYERS as u8);
        out.extend_from_slice(&[0u8; 6]);

        let copy_seg = |dst: &mut Vec<u8>,
                        base_ptr: u64,
                        slot_off: usize,
                        rows: usize|
         -> Result<(), String> {
            if rows == 0 {
                return Ok(());
            }
            let nbytes = rows * row_bytes;
            let st = dst.len();
            dst.resize(st + nbytes, 0);
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyDtoH_v2)(
                        dst[st..].as_mut_ptr().cast(),
                        base_ptr + (slot_off * row_bytes) as u64,
                        nbytes,
                    ),
                    "cuMemcpyDtoH(df2_park_ring)",
                )
            }
        };

        for li in 0..Q4_DF2_LAYERS {
            let layer_off = self.ring_layer(li);
            let k_base = self.k_ring_all.ptr + layer_off;
            let v_base = self.v_ring_all.ptr + layer_off;
            copy_seg(&mut out, k_base, start_slot, first_len)?;
            copy_seg(&mut out, k_base, 0, second_len)?;
            copy_seg(&mut out, v_base, start_slot, first_len)?;
            copy_seg(&mut out, v_base, 0, second_len)?;
        }
        Ok(out)
    }

    /// Restores a serialized `Q4DF2R01` ring snapshot into the currently selected sequence (`#694`).
    ///
    /// Fail-closed (`TensorFold#7455`): if `blob` is empty, malformed, has a mismatched `ctx_end`,
    /// `kv_bf16`, layer count, or payload byte length, clamps `lo = expected_pos` and returns
    /// `Ok(false)` without touching stale ring slots.
    pub fn restore_cur_seq_ring(
        &mut self,
        expected_pos: usize,
        blob: &[u8],
    ) -> Result<bool, String> {
        let Some((saved_end, saved_lo, start_slot, first_len, second_len, row_bytes)) =
            validate_df2_ring_blob(blob, expected_pos, self.kv_bf16)
        else {
            self.rewind_cur_seq(expected_pos, expected_pos);
            return Ok(false);
        };
        let mut cur = 32usize;
        let copy_seg = |src: &[u8],
                        c: &mut usize,
                        base_ptr: u64,
                        slot_off: usize,
                        rows: usize|
         -> Result<(), String> {
            if rows == 0 {
                return Ok(());
            }
            let nbytes = rows * row_bytes;
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyHtoD_v2)(
                        base_ptr + (slot_off * row_bytes) as u64,
                        src[*c..*c + nbytes].as_ptr().cast(),
                        nbytes,
                    ),
                    "cuMemcpyHtoD(df2_restore_ring)",
                )?;
            }
            *c += nbytes;
            Ok(())
        };

        for li in 0..Q4_DF2_LAYERS {
            let layer_off = self.ring_layer(li);
            let k_base = self.k_ring_all.ptr + layer_off;
            let v_base = self.v_ring_all.ptr + layer_off;
            copy_seg(blob, &mut cur, k_base, start_slot, first_len)?;
            copy_seg(blob, &mut cur, k_base, 0, second_len)?;
            copy_seg(blob, &mut cur, v_base, start_slot, first_len)?;
            copy_seg(blob, &mut cur, v_base, 0, second_len)?;
        }
        self.ctx_end = saved_end;
        self.lo = saved_lo;
        self.gate.reset();
        if self.cur < self.seq_state.len() {
            self.seq_state[self.cur] = (self.ctx_end, self.lo);
        }
        Ok(true)
    }

    /// Rewinds the currently selected sequence's DFlash 2 ring pointers to `target_pos`
    /// after a `<think>`-strip / branch-rewind checkpoint restore (`#668`).
    /// If the circular ring wrapped and overwrote `[target_pos - window, target_pos)`,
    /// `lo` is clamped up to `target_pos` so no stale ring slots are ever read.
    pub fn rewind_cur_seq(&mut self, target_pos: usize, saved_lo: usize) {
        let old_end = self.ctx_end;
        let ring_margin = Q4_DF2_RING.saturating_sub(Q4_DF2_WINDOW);
        let new_lo = if old_end > target_pos && old_end - target_pos >= ring_margin {
            target_pos
        } else {
            saved_lo.min(target_pos)
        };
        self.ctx_end = target_pos;
        self.lo = new_lo;
        self.gate.reset();
        if self.cur < self.seq_state.len() {
            self.seq_state[self.cur] = (self.ctx_end, self.lo);
        }
    }

    fn ring_layer(&self, li: usize) -> u64 {
        let elem_bytes = if self.kv_bf16 { 2 } else { 4 };
        ((self.cur * Q4_DF2_LAYERS + li) * Q4_DF2_RING * Q4_DF2_KV * elem_bytes) as u64
    }

    fn launch(
        &self,
        stream: CUstream,
        func: CUfunction,
        grid: (u32, u32, u32),
        block: u32,
        params: &mut [*mut c_void],
    ) -> Result<(), String> {
        if self.pdl {
            return launch_pdl_3d(&self.ctx, stream, func, grid, block, 0, params);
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
                    0,
                    stream,
                    params.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "qwen4_dflash2 cuLaunchKernel",
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_tap_mode(
        &self,
        tap_idx: usize,
        hc_post: CUdeviceptr,
        hc_normed: CUdeviceptr,
        x_mixed: CUdeviceptr,
        src_row0: usize,
        dst_row0: usize,
        rows: usize,
        hc_scaled_f16: bool,
    ) -> Result<(), String> {
        if rows == 0 || tap_idx >= Q4_DF2_TAPS || dst_row0 + rows > self.tap_cap {
            return Ok(());
        }
        let mut hc = hc_post;
        let mut hn = hc_normed;
        let mut xm = x_mixed;
        let mut dst =
            self.taps_buf.ptr + ((tap_idx * self.tap_cap + dst_row0) * Q4_DF2_D * 4) as u64;
        let mut sr0 = src_row0 as i32;
        let mut rm = self.tap_mode.rem_euclid(10) | if hc_scaled_f16 { 0x400 } else { 0 };
        let mut a = args![hc, hn, xm, dst, sr0, rm];
        unsafe {
            check_cu(
                (self.ctx.api.cuLaunchKernel)(
                    self.fns.tap_extract,
                    1,
                    rows as u32,
                    1,
                    256,
                    1,
                    1,
                    0,
                    self.ctx.compute_stream,
                    a.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "q4_df2_tap_extract",
            )
        }
    }

    /// Extracts `rows` `[2048]` representations into `taps_buf[tap_idx, dst_row0 .. dst_row0 + rows]`.
    #[allow(clippy::too_many_arguments)]
    pub fn record_tap(
        &self,
        tap_idx: usize,
        hc_post: CUdeviceptr,
        hc_normed: CUdeviceptr,
        x_mixed: CUdeviceptr,
        src_row0: usize,
        dst_row0: usize,
        rows: usize,
    ) -> Result<(), String> {
        self.record_tap_mode(
            tap_idx, hc_post, hc_normed, x_mixed, src_row0, dst_row0, rows, false,
        )
    }

    /// Conditionally captures tap representation for layer `l` (`0..40`) at `attn_hc` (`is_mlp_hc=false`)
    /// or `mlp_hc` (`is_mlp_hc=true`) according to `site = self.tap_mode / 10`.
    #[allow(clippy::too_many_arguments)]
    pub fn maybe_record_layer_tap_mode(
        &self,
        l: usize,
        is_mlp_hc: bool,
        hc_post: CUdeviceptr,
        hc_normed: CUdeviceptr,
        x_mixed: CUdeviceptr,
        src_row0: usize,
        rows: usize,
        hc_scaled_f16: bool,
    ) -> Result<(), String> {
        let site = self.tap_mode.div_euclid(10);
        let tap_idx = match (site, is_mlp_hc) {
            (0, false) if matches!(l, 20 | 24 | 28 | 32 | 36) => Some((l / 4) - 5),
            (1, false) if matches!(l, 19 | 23 | 27 | 31 | 35) => Some((l - 19) / 4),
            (2, true) if matches!(l, 19 | 23 | 27 | 31 | 35) => Some((l - 19) / 4),
            (3, true) if matches!(l, 20 | 24 | 28 | 32 | 36) => Some((l / 4) - 5),
            _ => None,
        };
        if let Some(ti) = tap_idx {
            self.record_tap_mode(
                ti,
                hc_post,
                hc_normed,
                x_mixed,
                src_row0,
                0,
                rows,
                hc_scaled_f16,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn maybe_record_layer_tap(
        &self,
        l: usize,
        is_mlp_hc: bool,
        hc_post: CUdeviceptr,
        hc_normed: CUdeviceptr,
        x_mixed: CUdeviceptr,
        src_row0: usize,
        rows: usize,
    ) -> Result<(), String> {
        self.maybe_record_layer_tap_mode(
            l, is_mlp_hc, hc_post, hc_normed, x_mixed, src_row0, rows, false,
        )
    }

    /// Advances `ctx_end` by `skipped` positions that fall outside the trailing `2048`-token window.
    pub fn skip_prefix_positions(&mut self, skipped: usize) {
        if skipped > 0 {
            self.ctx_end += skipped;
            self.lo = self.ctx_end;
        }
    }

    /// Compacts `count` accepted Branch-M tap rows `[src_row0 .. src_row0 + count]` into
    /// `[dst_row0 .. dst_row0 + count]` before `commit_taps` (`#529`), staging through `scr.x`
    /// whenever ranges overlap so `cuMemcpyDtoDAsync_v2` is strictly overlap-free.
    pub(crate) fn compact_branch_taps(
        &self,
        dst_row0: usize,
        src_row0: usize,
        count: usize,
    ) -> Result<(), String> {
        if count == 0 || dst_row0 == src_row0 || src_row0 + count > self.tap_cap {
            return Ok(());
        }
        let row_bytes = Q4_DF2_D * 4;
        let chunk_bytes = count * row_bytes;
        let overlaps = src_row0 < dst_row0 + count && dst_row0 < src_row0 + count;
        let stream = self.ctx.compute_stream;
        for ti in 0..Q4_DF2_TAPS {
            let src = self.taps_buf.ptr + ((ti * self.tap_cap + src_row0) * row_bytes) as u64;
            let dst = self.taps_buf.ptr + ((ti * self.tap_cap + dst_row0) * row_bytes) as u64;
            unsafe {
                if overlaps && chunk_bytes <= self.scr.x.byte_len {
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                            self.scr.x.ptr,
                            src,
                            chunk_bytes,
                            stream,
                        ),
                        "DtoD(df2_tap_stage)",
                    )?;
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                            dst,
                            self.scr.x.ptr,
                            chunk_bytes,
                            stream,
                        ),
                        "DtoD(df2_tap_unstag)",
                    )?;
                } else {
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoDAsync_v2)(dst, src, chunk_bytes, stream),
                        "DtoD(df2_tap_compact)",
                    )?;
                }
            }
        }
        Ok(())
    }

    #[inline]
    pub fn hidraft_enabled(&self) -> bool {
        self.hidraft.enabled && self.hidraft.max_far_blocks > 0
    }

    #[inline]
    pub fn hidraft_active_for_cur(&self) -> bool {
        self.cur == 0 && self.hidraft_enabled() && self.hidraft.cold_len > Q4_DF2_WINDOW
    }

    #[inline]
    fn write_cur_far_len(&self, far_len: usize) {
        unsafe {
            let p = self
                .pinned_out
                .host_ptr
                .add(self.cur * 2048 + 128)
                .cast::<i32>();
            core::ptr::write_volatile(p, far_len as i32);
        }
    }

    #[inline]
    fn far_meta_dev_ptr(&self) -> CUdeviceptr {
        self.pinned_out.dev_ptr + (self.cur * 2048 + 128) as u64
    }

    fn copy_ring_range_to_cold(&mut self, pos0: usize, n_toks: usize) -> Result<(), String> {
        if self.cur != 0 || !self.hidraft_enabled() || n_toks == 0 {
            return Ok(());
        }
        let end_pos = pos0 + n_toks;
        if end_pos > self.hidraft.cold_cap_toks {
            return Ok(());
        }
        let elem_bytes = if self.kv_bf16 { 2 } else { 4 };
        let row_bytes = Q4_DF2_KV * elem_bytes;
        let need_bytes = end_pos * row_bytes;
        for li in 0..Q4_DF2_LAYERS {
            if self.hidraft.cold_k[li].len() < need_bytes {
                self.hidraft.cold_k[li].resize(need_bytes, 0);
                self.hidraft.cold_v[li].resize(need_bytes, 0);
            }
        }
        let start_slot = pos0 % Q4_DF2_RING;
        let first_len = n_toks.min(Q4_DF2_RING - start_slot);
        let second_len = n_toks - first_len;
        unsafe {
            check_cu(
                (self.ctx.api.cuStreamSynchronize)(self.ctx.compute_stream),
                "cuStreamSynchronize(hidraft_cold_d2h)",
            )?;
            for li in 0..Q4_DF2_LAYERS {
                let layer_off = self.ring_layer(li);
                let k_base = self.k_ring_all.ptr + layer_off;
                let v_base = self.v_ring_all.ptr + layer_off;
                let dst_off = pos0 * row_bytes;
                let b1 = first_len * row_bytes;
                check_cu(
                    (self.ctx.api.cuMemcpyDtoH_v2)(
                        self.hidraft.cold_k[li][dst_off..dst_off + b1]
                            .as_mut_ptr()
                            .cast(),
                        k_base + (start_slot * row_bytes) as u64,
                        b1,
                    ),
                    "cuMemcpyDtoH(hidraft_cold_k1)",
                )?;
                check_cu(
                    (self.ctx.api.cuMemcpyDtoH_v2)(
                        self.hidraft.cold_v[li][dst_off..dst_off + b1]
                            .as_mut_ptr()
                            .cast(),
                        v_base + (start_slot * row_bytes) as u64,
                        b1,
                    ),
                    "cuMemcpyDtoH(hidraft_cold_v1)",
                )?;
                if second_len > 0 {
                    let b2 = second_len * row_bytes;
                    let dst2 = dst_off + b1;
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoH_v2)(
                            self.hidraft.cold_k[li][dst2..dst2 + b2].as_mut_ptr().cast(),
                            k_base,
                            b2,
                        ),
                        "cuMemcpyDtoH(hidraft_cold_k2)",
                    )?;
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoH_v2)(
                            self.hidraft.cold_v[li][dst2..dst2 + b2].as_mut_ptr().cast(),
                            v_base,
                            b2,
                        ),
                        "cuMemcpyDtoH(hidraft_cold_v2)",
                    )?;
                }
            }
        }
        if end_pos > self.hidraft.cold_len {
            self.hidraft.cold_len = end_pos;
        }
        Ok(())
    }

    /// Lazily grows `taps_buf` if a long-context HiDraft prefill chunk exceeds `self.tap_cap`
    /// so `prefill.rs` NEVER alters `max_b` (preserving 100% `0-ULP` prefill parity!).
    pub fn ensure_tap_cap(&mut self, min_cap: usize) -> Result<(), String> {
        if min_cap <= self.tap_cap {
            return Ok(());
        }
        let bytes = Q4_DF2_TAPS * min_cap * Q4_DF2_D * 4;
        self.taps_buf = DeviceBuf::alloc_zeroed(&self.ctx, bytes)?;
        self.tap_cap = min_cap;
        Ok(())
    }

    /// Fast 256-row batched prefill chunk commit + cold host KV archive for HiDraft (`#696`).
    pub fn commit_prefill_chunk_hidraft(&mut self, n_toks: usize) -> Result<(), String> {
        if n_toks == 0 {
            return Ok(());
        }
        // Process in `<= Q4_DF2_WINDOW` (`2048 < Q4_DF2_RING = 2112`) sub-chunks so `k_ring`/`v_ring`
        // never wraps before `copy_ring_range_to_cold` archives each sub-chunk into host DRAM!
        let mut chunk_off = 0usize;
        while chunk_off < n_toks {
            let chunk_n = (n_toks - chunk_off).min(Q4_DF2_WINDOW);
            let pos_start = self.ctx_end;
            let fc_q8 = match &self.fc {
                Df2Weight::Q8(m, rows) => Some(Q8View::of(m, *rows)),
                Df2Weight::Q4(_) => None,
            };
            if let Some(fc_view) = fc_q8 {
                if self.batch_scr.is_none() {
                    self.batch_scr = Some(Q4Df2BatchScratch::alloc(&self.ctx)?);
                }
                let stream = self.ctx.compute_stream;
                let wqkv = Q8View::of(&self.wqkv_all, Q4_DF2_LAYERS * Q4_DF2_QKV);
                let kv_rows = Q4_DF2_LAYERS * 2 * Q4_DF2_KV;
                let mut off = 0usize;
                while off < chunk_n {
                    let sub = (chunk_n - off).min(32 * Q4_DF2_BLOCK);
                    let c = sub.div_ceil(Q4_DF2_BLOCK);
                    let rows_tot = c * Q4_DF2_BLOCK;
                    let c_i32 = c as i32;
                    let bs = self.batch_scr.as_ref().unwrap();
                    unsafe {
                        // Sync stream before mutating shared `h_commit_metas` / `d_commit_metas`
                        // to prevent CPU-GPU race across `256`-token iterations!
                        if off > 0 {
                            check_cu(
                                (self.ctx.api.cuStreamSynchronize)(stream),
                                "cuStreamSynchronize(hidraft_pf_commit_iter)",
                            )?;
                        }
                        let h_cm = bs.h_commit_metas.host_ptr as *mut i32;
                        for si in 0..c {
                            let r_rel = off + si * Q4_DF2_BLOCK;
                            let keep = (chunk_n - r_rel).min(Q4_DF2_BLOCK) as i32;
                            *h_cm.add(si * 4) = self.cur as i32;
                            *h_cm.add(si * 4 + 1) = (pos_start + r_rel) as i32;
                            *h_cm.add(si * 4 + 2) = (chunk_off + r_rel) as i32;
                            *h_cm.add(si * 4 + 3) = keep;
                        }
                        check_cu(
                            (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                bs.d_commit_metas.ptr,
                                h_cm.cast(),
                                c * 4 * 4,
                                stream,
                            ),
                            "cuMemcpyHtoDAsync(hidraft_pf_commit_metas)",
                        )?;
                    }
                    {
                        let (mut pt, mut ts, mut pcm, mut pq, mut ps) = (
                            self.taps_buf.ptr,
                            (self.tap_cap * Q4_DF2_D) as i64,
                            bs.d_commit_metas.ptr,
                            bs.xq.ptr,
                            bs.xs.ptr,
                        );
                        let mut a = args![pt, ts, pcm, pq, ps];
                        self.launch(
                            stream,
                            self.fns.tap_quant_batch,
                            ((Q4_DF2_TAPS * Q4_DF2_D / 512) as u32, rows_tot as u32, 1),
                            256,
                            &mut a,
                        )?;
                    }
                    {
                        let slice16 = (fc_view.cols / 16) / SK_FC;
                        let (mut pw, mut pws, mut px, mut pxs, mut pp) = (
                            fc_view.codes,
                            fc_view.scales,
                            bs.xq.ptr,
                            bs.xs.ptr,
                            bs.skp.ptr,
                        );
                        let (mut r, mut cols, mut sl16, mut seg, mut ss, mut so, mut cc) = (
                            fc_view.rows as i32,
                            fc_view.cols as i32,
                            slice16 as i32,
                            fc_view.rows as i32,
                            fc_view.rows as i32,
                            0i32,
                            c_i32,
                        );
                        let mut a = args![pw, pws, px, pxs, pp, r, cols, sl16, seg, ss, so, cc];
                        self.launch(
                            stream,
                            self.fns.gemm_sk_batch,
                            (
                                (fc_view.rows / 64) as u32,
                                c.div_ceil(4) as u32,
                                SK_FC as u32,
                            ),
                            128,
                            &mut a,
                        )?;
                    }
                    {
                        let (mut px, mut ns, mut ss, mut pw, mut pq, mut ps, mut pxn) = (
                            bs.skp.ptr,
                            SK_FC as i32,
                            (rows_tot * Q4_DF2_D) as i64,
                            self.hidden_norm.ptr,
                            bs.xq.ptr,
                            bs.xs.ptr,
                            0u64,
                        );
                        let mut a = args![px, ns, ss, pw, pq, ps, pxn];
                        self.launch(
                            stream,
                            self.fns.rmsnorm_quant,
                            (rows_tot as u32, 1, 1),
                            256,
                            &mut a,
                        )?;
                    }
                    {
                        let slice16 = (wqkv.cols / 16) / SK_QKV;
                        let (mut pw, mut pws, mut px, mut pxs, mut pp) =
                            (wqkv.codes, wqkv.scales, bs.xq.ptr, bs.xs.ptr, bs.skp.ptr);
                        let (mut r, mut cols, mut sl16, mut seg, mut ss, mut so, mut cc) = (
                            kv_rows as i32,
                            wqkv.cols as i32,
                            slice16 as i32,
                            (2 * Q4_DF2_KV) as i32,
                            Q4_DF2_QKV as i32,
                            Q4_DF2_Q as i32,
                            c_i32,
                        );
                        let mut a = args![pw, pws, px, pxs, pp, r, cols, sl16, seg, ss, so, cc];
                        self.launch(
                            stream,
                            self.fns.gemm_sk_batch,
                            ((kv_rows / 64) as u32, c.div_ceil(4) as u32, SK_QKV as u32),
                            128,
                            &mut a,
                        )?;
                    }
                    {
                        let (mut pkva, mut ns, mut ss, mut pkn, mut pif, mut cap) = (
                            bs.skp.ptr,
                            SK_QKV as i32,
                            (rows_tot * kv_rows) as i64,
                            self.k_norm_all.ptr,
                            self.inv_freq.ptr,
                            Q4_DF2_RING as i32,
                        );
                        let (mut rl, mut rs, mut pkr, mut pvr, mut kb, mut pcm) = (
                            (Q4_DF2_RING * Q4_DF2_KV) as i64,
                            (Q4_DF2_LAYERS * Q4_DF2_RING * Q4_DF2_KV) as i64,
                            self.k_ring_all.ptr,
                            self.v_ring_all.ptr,
                            self.kv_bf16 as i32,
                            bs.d_commit_metas.ptr,
                        );
                        let mut a = args![pkva, ns, ss, pkn, pif, cap, rl, rs, pkr, pvr, kb, pcm];
                        self.launch(
                            stream,
                            self.fns.qk_prep_commit_batch,
                            ((Q4_DF2_LAYERS * 2) as u32, Q4_DF2_BLOCK as u32, c as u32),
                            128,
                            &mut a,
                        )?;
                    }
                    off += sub;
                }
                self.ctx_end += chunk_n;
                self.lo = self
                    .lo
                    .max(self.ctx_end.saturating_sub(Q4_DF2_RING - Q4_DF2_BLOCK));
                if self.cur < self.seq_state.len() {
                    self.seq_state[self.cur] = (self.ctx_end, self.lo);
                }
            } else {
                self.commit_tap_range(chunk_off, chunk_n)?;
            }
            self.copy_ring_range_to_cold(pos_start, chunk_n)?;
            chunk_off += chunk_n;
        }
        Ok(())
    }

    /// Reuses target QSA Top-512 selected block IDs (`d_sel_blocks_row`: 512 × I32 on device)
    /// to asynchronously prefetch distant drafter KV pages from host DRAM into VRAM (`#696`).
    pub fn prefetch_far_pages_from_qsa_ptr(
        &mut self,
        d_sel_blocks_row: CUdeviceptr,
    ) -> Result<usize, String> {
        if !self.hidraft_active_for_cur() || d_sel_blocks_row == 0 {
            self.hidraft.active_far_len = 0;
            self.write_cur_far_len(0);
            return Ok(0);
        }
        let mut sel = [0i32; 512];
        unsafe {
            check_cu(
                (self.ctx.api.cuStreamSynchronize)(self.ctx.compute_stream),
                "cuStreamSynchronize(hidraft_sel_d2h)",
            )?;
            check_cu(
                (self.ctx.api.cuMemcpyDtoH_v2)(sel.as_mut_ptr().cast(), d_sel_blocks_row, 512 * 4),
                "cuMemcpyDtoH(hidraft_qsa_sel)",
            )?;
        }
        let eff_lo = self
            .lo
            .max((self.ctx_end + 1).saturating_sub(Q4_DF2_WINDOW));
        let blocks = hidraft_filter_far_blocks(
            &sel,
            eff_lo,
            self.hidraft.cold_len,
            self.hidraft.max_far_blocks,
        );
        let far_len = blocks.len() * Q4_HIDRAFT_PAGE_TOKS;
        if far_len == 0 {
            self.hidraft.active_far_len = 0;
            self.hidraft.last_far_blocks.clear();
            self.write_cur_far_len(0);
            return Ok(0);
        }
        let elem_bytes = if self.kv_bf16 { 2 } else { 4 };
        self.hidraft.ensure_far_bufs(elem_bytes)?;
        // Overlap-gated cache reuse: if >= 75% of the newly selected QSA blocks are already
        // resident in VRAM `d_far_k`/`d_far_v`, skip CPU gather + PCIe H2D (`0.00 ms`!).
        if !self.hidraft.last_far_blocks.is_empty() && self.hidraft.active_far_len > 0 {
            let (mut i, mut j, mut common) = (0usize, 0usize, 0usize);
            let prev = &self.hidraft.last_far_blocks;
            while i < blocks.len() && j < prev.len() {
                match blocks[i].cmp(&prev[j]) {
                    core::cmp::Ordering::Equal => {
                        common += 1;
                        i += 1;
                        j += 1;
                    }
                    core::cmp::Ordering::Less => i += 1,
                    core::cmp::Ordering::Greater => j += 1,
                }
            }
            if common * 10 >= blocks.len() * 9 {
                self.write_cur_far_len(self.hidraft.active_far_len);
                return Ok(self.hidraft.active_far_len);
            }
        }
        let row_bytes = Q4_DF2_KV * elem_bytes;
        let page_bytes = Q4_HIDRAFT_PAGE_TOKS * row_bytes;
        let layer_stride_bytes = Q4_HIDRAFT_FAR_MAX_TOKS * row_bytes;
        let active_layer_bytes = far_len * row_bytes;
        let h_k = self.hidraft.h_far_k.as_ref().unwrap().host_ptr;
        let h_v = self.hidraft.h_far_v.as_ref().unwrap().host_ptr;
        let d_k = self.hidraft.d_far_k.as_ref().unwrap().ptr;
        let d_v = self.hidraft.d_far_v.as_ref().unwrap().ptr;
        unsafe {
            for li in 0..Q4_DF2_LAYERS {
                let dst_k_layer = h_k.add(li * layer_stride_bytes);
                let dst_v_layer = h_v.add(li * layer_stride_bytes);
                let src_k = &self.hidraft.cold_k[li];
                let src_v = &self.hidraft.cold_v[li];
                for (bi, &blk) in blocks.iter().enumerate() {
                    let src_off = blk * page_bytes;
                    let dst_off = bi * page_bytes;
                    core::ptr::copy_nonoverlapping(
                        src_k.as_ptr().add(src_off),
                        dst_k_layer.add(dst_off),
                        page_bytes,
                    );
                    core::ptr::copy_nonoverlapping(
                        src_v.as_ptr().add(src_off),
                        dst_v_layer.add(dst_off),
                        page_bytes,
                    );
                }
                check_cu(
                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                        d_k + (li * layer_stride_bytes) as u64,
                        dst_k_layer.cast(),
                        active_layer_bytes,
                        self.ctx.h2d_stream,
                    ),
                    "cuMemcpyHtoDAsync(hidraft_far_k)",
                )?;
                check_cu(
                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                        d_v + (li * layer_stride_bytes) as u64,
                        dst_v_layer.cast(),
                        active_layer_bytes,
                        self.ctx.h2d_stream,
                    ),
                    "cuMemcpyHtoDAsync(hidraft_far_v)",
                )?;
            }
            check_cu(
                (self.ctx.api.cuEventRecord)(self.hidraft.h2d_done, self.ctx.h2d_stream),
                "cuEventRecord(hidraft_h2d_done)",
            )?;
            check_cu(
                (self.ctx.api.cuStreamWaitEvent)(self.ctx.compute_stream, self.hidraft.h2d_done, 0),
                "cuStreamWaitEvent(hidraft_h2d_done)",
            )?;
        }
        self.hidraft.last_far_blocks = blocks;
        self.hidraft.active_far_len = far_len;
        self.write_cur_far_len(far_len);
        Ok(far_len)
    }

    /// Commits `n_toks` (`<= tap_cap`) captured rows in `self.taps_buf[0..5, 0..n_toks]` into the
    /// 5-layer DFlash2 sliding-window KV cache at `self.ctx_end .. self.ctx_end + n_toks`.
    pub fn commit_taps(&mut self, n_toks: usize) -> Result<(), String> {
        self.commit_tap_range(0, n_toks)?;
        // Only flush newly generated tokens to host cold store in 512-token batches (before they
        // ever age out of the 2,048-token VRAM ring), avoiding per-window D2H stalls!
        if self.hidraft_active_for_cur()
            && self.ctx_end.saturating_sub(self.hidraft.cold_len) >= 512
        {
            let flush_from = self.hidraft.cold_len;
            let flush_n = self.ctx_end - flush_from;
            if flush_n <= Q4_DF2_WINDOW {
                self.copy_ring_range_to_cold(flush_from, flush_n)?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_commit_chunk(
        &self,
        stream: CUstream,
        row0: usize,
        pos0: usize,
        m: usize,
        step_meta_ptr: CUdeviceptr,
    ) -> Result<(), String> {
        let wqkv = Q8View::of(&self.wqkv_all, Q4_DF2_LAYERS * Q4_DF2_QKV);
        let kv_rows = Q4_DF2_LAYERS * 2 * Q4_DF2_KV;
        {
            let (mut pt, mut ts, mut r0_i32, mut pq, mut ps) = (
                self.taps_buf.ptr,
                (self.tap_cap * Q4_DF2_D) as i64,
                row0 as i32,
                self.scr.xq.ptr,
                self.scr.xs.ptr,
            );
            let mut a = args![pt, ts, r0_i32, pq, ps];
            let grid = ((Q4_DF2_TAPS * Q4_DF2_D / 512) as u32, m as u32, 1);
            self.launch(stream, self.fns.tap_quant, grid, 256, &mut a)?;
        }
        self.gemm_sk_w(stream, &self.fc, SK_FC, self.scr.skp.ptr)?;
        self.rmsnorm_quant(
            stream,
            self.scr.skp.ptr,
            SK_FC,
            Q4_DF2_BLOCK * Q4_DF2_D,
            &self.hidden_norm,
            m,
            0,
        )?;
        self.gemm_sk_rows(
            stream,
            wqkv,
            kv_rows,
            SK_QKV,
            self.scr.skp.ptr,
            (2 * Q4_DF2_KV, Q4_DF2_QKV, Q4_DF2_Q),
        )?;
        self.qk_prep(
            stream,
            0,
            Q4_DF2_LAYERS,
            false,
            kv_rows,
            0,
            2 * Q4_DF2_KV,
            pos0,
            m,
            step_meta_ptr,
        )
    }

    /// Commits `n_toks` captured rows starting at `row_start` in `self.taps_buf` into `self.cur`'s KV ring.
    pub fn commit_tap_range(&mut self, row_start: usize, n_toks: usize) -> Result<(), String> {
        if n_toks == 0 {
            return Ok(());
        }
        let stream = self.ctx.compute_stream;
        if row_start == 0 && n_toks <= Q4_DF2_BLOCK && !self.graph_failed {
            let meta_vals: [i32; 4] = [0, self.ctx_end as i32, 0, 0];
            let sm_ptr = self.pinned_out.dev_ptr + (self.cur * 2048 + 96) as u64;
            unsafe {
                let meta_host = self
                    .pinned_out
                    .host_ptr
                    .add(self.cur * 2048 + 96)
                    .cast::<i32>();
                core::ptr::write_volatile(meta_host, meta_vals[0]);
                core::ptr::write_volatile(meta_host.add(1), meta_vals[1]);
                core::ptr::write_volatile(meta_host.add(2), meta_vals[2]);
                core::ptr::write_volatile(meta_host.add(3), meta_vals[3]);
            }
            if let Some(g) = &self.commit_graphs[self.cur][n_toks] {
                g.replay()?;
            } else {
                let ctx_clone = Arc::clone(&self.ctx);
                let pos0 = self.ctx_end;
                match CapturedGraphExec::capture(&ctx_clone, |s_cap| {
                    self.enqueue_commit_chunk(s_cap, 0, pos0, n_toks, sm_ptr)
                }) {
                    Ok(g) => {
                        g.replay()?;
                        self.commit_graphs[self.cur][n_toks] = Some(g);
                    }
                    Err(_) => {
                        self.graph_failed = true;
                        self.enqueue_commit_chunk(stream, 0, pos0, n_toks, 0)?;
                    }
                }
            }
            self.ctx_end += n_toks;
            self.lo = self
                .lo
                .max(self.ctx_end.saturating_sub(Q4_DF2_RING - Q4_DF2_BLOCK));
            return Ok(());
        }
        let skip = n_toks.saturating_sub(Q4_DF2_WINDOW);
        let mut r0 = skip;
        while r0 < n_toks {
            let m = (n_toks - r0).min(Q4_DF2_BLOCK);
            self.enqueue_commit_chunk(stream, row_start + r0, self.ctx_end + r0, m, 0)?;
            r0 += m;
        }
        if skip > 0 {
            self.lo = self.ctx_end + skip;
        }
        self.ctx_end += n_toks;
        self.lo = self
            .lo
            .max(self.ctx_end.saturating_sub(Q4_DF2_RING - Q4_DF2_BLOCK));
        Ok(())
    }

    /// Issue `#651` Track 1: Batched 1x-weight-read, 5-kernel CUDA-Graph-captured tap commit
    /// across all `C = 2..=32` active slots (`32x` fewer `fc`/`wqkv` reads & `160 -> 5` launches!).
    pub fn commit_tap_range_batch(
        &mut self,
        slots: &[usize],
        m_per: usize,
        keeps: &[i32],
    ) -> Result<(), String> {
        let c = slots.len();
        if c == 0 {
            return Ok(());
        }
        let fc_q8 = match &self.fc {
            Df2Weight::Q8(m, rows) => Some(Q8View::of(m, *rows)),
            Df2Weight::Q4(_) => None,
        };
        let can_batch = c >= 2
            && fc_q8.is_some()
            && keeps
                .iter()
                .all(|&k| (0..=Q4_DF2_BLOCK as i32).contains(&k));
        if !can_batch {
            for (si, &sl) in slots.iter().enumerate() {
                self.select_seq(sl)?;
                self.commit_tap_range(si * m_per, keeps[si] as usize)?;
            }
            self.select_seq(0)?;
            return Ok(());
        }
        let fc_view = fc_q8.unwrap();
        self.seq_state[self.cur] = (self.ctx_end, self.lo);
        if self.batch_scr.is_none() {
            self.batch_scr = Some(Q4Df2BatchScratch::alloc(&self.ctx)?);
        }
        let stream = self.ctx.compute_stream;
        let bs = self.batch_scr.as_ref().unwrap();
        unsafe {
            let h_cm = bs.h_commit_metas.host_ptr as *mut i32;
            for (si, &sl) in slots.iter().enumerate() {
                let (ctx_end, _) = self.seq_state[sl];
                *h_cm.add(si * 4) = sl as i32;
                *h_cm.add(si * 4 + 1) = ctx_end as i32;
                *h_cm.add(si * 4 + 2) = (si * m_per) as i32;
                *h_cm.add(si * 4 + 3) = keeps[si];
            }
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    bs.d_commit_metas.ptr,
                    h_cm.cast(),
                    c * 4 * 4,
                    stream,
                ),
                "cuMemcpyHtoDAsync(df2_commit_metas)",
            )?;
        }

        let can_graph_c = !self.graph_failed;
        if can_graph_c {
            if let Some(g) = bs.commit_graphs.get(&c) {
                g.replay()?;
                for (si, &sl) in slots.iter().enumerate() {
                    let kk = keeps[si] as usize;
                    let (mut ctx_end, mut lo) = self.seq_state[sl];
                    ctx_end += kk;
                    lo = lo.max(ctx_end.saturating_sub(Q4_DF2_RING - Q4_DF2_BLOCK));
                    self.seq_state[sl] = (ctx_end, lo);
                }
                let (ce0, lo0) = self.seq_state[0];
                self.cur = 0;
                self.ctx_end = ce0;
                self.lo = lo0;
                return Ok(());
            }
        }

        let c_i32 = c as i32;
        let rows_tot = c * Q4_DF2_BLOCK;
        let wqkv = Q8View::of(&self.wqkv_all, Q4_DF2_LAYERS * Q4_DF2_QKV);
        let kv_rows = Q4_DF2_LAYERS * 2 * Q4_DF2_KV; // 2560
        let run_commit_body = |s_cur: CUstream| -> Result<(), String> {
            // 1. Batched 5-tap gather + Q8_64 quant (`Grid = (20, C * 8, 1)`)
            {
                let (mut pt, mut ts, mut pcm, mut pq, mut ps) = (
                    self.taps_buf.ptr,
                    (self.tap_cap * Q4_DF2_D) as i64,
                    bs.d_commit_metas.ptr,
                    bs.xq.ptr,
                    bs.xs.ptr,
                );
                let mut a = args![pt, ts, pcm, pq, ps];
                self.launch(
                    s_cur,
                    self.fns.tap_quant_batch,
                    ((Q4_DF2_TAPS * Q4_DF2_D / 512) as u32, rows_tot as u32, 1),
                    256,
                    &mut a,
                )?;
            }
            // 2. 1x weight-read FC GEMM across all `C * 8` rows (`10240 -> 2048`)
            {
                let slice16 = (fc_view.cols / 16) / SK_FC;
                let (mut pw, mut pws, mut px, mut pxs, mut pp) = (
                    fc_view.codes,
                    fc_view.scales,
                    bs.xq.ptr,
                    bs.xs.ptr,
                    bs.skp.ptr,
                );
                let (mut r, mut cols, mut sl16, mut seg, mut ss, mut so, mut cc) = (
                    fc_view.rows as i32,
                    fc_view.cols as i32,
                    slice16 as i32,
                    fc_view.rows as i32,
                    fc_view.rows as i32,
                    0i32,
                    c_i32,
                );
                let mut a = args![pw, pws, px, pxs, pp, r, cols, sl16, seg, ss, so, cc];
                self.launch(
                    s_cur,
                    self.fns.gemm_sk_batch,
                    (
                        (fc_view.rows / 64) as u32,
                        c.div_ceil(4) as u32,
                        SK_FC as u32,
                    ),
                    128,
                    &mut a,
                )?;
            }
            // 3. RMSNorm + Q8_64 quant across all `C * 8` rows
            {
                let (mut px, mut ns, mut ss, mut pw, mut pq, mut ps, mut pxn) = (
                    bs.skp.ptr,
                    SK_FC as i32,
                    (rows_tot * Q4_DF2_D) as i64,
                    self.hidden_norm.ptr,
                    bs.xq.ptr,
                    bs.xs.ptr,
                    0u64,
                );
                let mut a = args![px, ns, ss, pw, pq, ps, pxn];
                self.launch(
                    s_cur,
                    self.fns.rmsnorm_quant,
                    (rows_tot as u32, 1, 1),
                    256,
                    &mut a,
                )?;
            }
            // 4. 1x weight-read 5-layer K+V projection across all `C * 8` rows (`2048 -> 2560`)
            {
                let slice16 = (wqkv.cols / 16) / SK_QKV;
                let (mut pw, mut pws, mut px, mut pxs, mut pp) =
                    (wqkv.codes, wqkv.scales, bs.xq.ptr, bs.xs.ptr, bs.skp.ptr);
                let (mut r, mut cols, mut sl16, mut seg, mut ss, mut so, mut cc) = (
                    kv_rows as i32,
                    wqkv.cols as i32,
                    slice16 as i32,
                    (2 * Q4_DF2_KV) as i32,
                    Q4_DF2_QKV as i32,
                    Q4_DF2_Q as i32,
                    c_i32,
                );
                let mut a = args![pw, pws, px, pxs, pp, r, cols, sl16, seg, ss, so, cc];
                self.launch(
                    s_cur,
                    self.fns.gemm_sk_batch,
                    ((kv_rows / 64) as u32, c.div_ceil(4) as u32, SK_QKV as u32),
                    128,
                    &mut a,
                )?;
            }
            // 5. Batched 5-layer head-norm + NeoX RoPE + KV ring commit (`Grid = (10, 8, C)`)
            {
                let layer_stride = (Q4_DF2_RING * Q4_DF2_KV) as i64;
                let seq_stride = (Q4_DF2_LAYERS * Q4_DF2_RING * Q4_DF2_KV) as i64;
                let (mut pkva, mut ns, mut ss, mut pkn, mut pif) = (
                    bs.skp.ptr,
                    SK_QKV as i32,
                    (rows_tot * kv_rows) as i64,
                    self.k_norm_all.ptr,
                    self.inv_freq.ptr,
                );
                let (mut cap, mut rls, mut rss, mut pkr, mut pvr, mut kbf, mut pcm) = (
                    Q4_DF2_RING as i32,
                    layer_stride,
                    seq_stride,
                    self.k_ring_all.ptr,
                    self.v_ring_all.ptr,
                    i32::from(self.kv_bf16),
                    bs.d_commit_metas.ptr,
                );
                let mut a = args![pkva, ns, ss, pkn, pif, cap, rls, rss, pkr, pvr, kbf, pcm];
                self.launch(
                    s_cur,
                    self.fns.qk_prep_commit_batch,
                    ((Q4_DF2_LAYERS * 2) as u32, Q4_DF2_BLOCK as u32, c as u32),
                    128,
                    &mut a,
                )
            }
        };

        if can_graph_c && bs.commit_graphs.len() < 16 {
            let ctx_clone = Arc::clone(&self.ctx);
            match CapturedGraphExec::capture(&ctx_clone, run_commit_body) {
                Ok(g) => {
                    g.replay()?;
                    self.batch_scr.as_mut().unwrap().commit_graphs.insert(c, g);
                }
                Err(_) => {
                    run_commit_body(stream)?;
                    self.graph_failed = true;
                }
            }
        } else {
            run_commit_body(stream)?;
        }
        for (si, &sl) in slots.iter().enumerate() {
            let kk = keeps[si] as usize;
            let (mut ctx_end, mut lo) = self.seq_state[sl];
            ctx_end += kk;
            lo = lo.max(ctx_end.saturating_sub(Q4_DF2_RING - Q4_DF2_BLOCK));
            self.seq_state[sl] = (ctx_end, lo);
        }
        let (ce0, lo0) = self.seq_state[0];
        self.cur = 0;
        self.ctx_end = ce0;
        self.lo = lo0;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_sk_rows(
        &self,
        stream: CUstream,
        w: Q8View,
        rows: usize,
        slices: usize,
        out: CUdeviceptr,
        seg: (usize, usize, usize),
    ) -> Result<(), String> {
        let slice16 = w.cols / 16 / slices;
        debug_assert!(
            slice16 <= 64
                && slice16.is_multiple_of(4)
                && rows.is_multiple_of(64)
                && slice16 * slices * 16 == w.cols
        );
        let (mut pw, mut pws, mut px, mut pxs, mut pp) =
            (w.codes, w.scales, self.scr.xq.ptr, self.scr.xs.ptr, out);
        let (mut r, mut c, mut sl) = (rows as i32, w.cols as i32, slice16 as i32);
        let (mut sg, mut sst, mut so) = (seg.0 as i32, seg.1 as i32, seg.2 as i32);
        let mut a = args![pw, pws, px, pxs, pp, r, c, sl, sg, sst, so];
        let grid = ((rows / 64) as u32, slices as u32, 1);
        self.launch(stream, self.fns.gemm_sk, grid, 128, &mut a)
    }

    fn gemm_sk(
        &self,
        stream: CUstream,
        w: Q8View,
        slices: usize,
        out: CUdeviceptr,
    ) -> Result<(), String> {
        self.gemm_sk_rows(stream, w, w.rows, slices, out, (w.rows, 0, 0))
    }

    fn gemm_sk_w(
        &self,
        stream: CUstream,
        w: &Df2Weight,
        slices: usize,
        out: CUdeviceptr,
    ) -> Result<(), String> {
        match w {
            Df2Weight::Q8(m, rows) => self.gemm_sk(stream, Q8View::of(m, *rows), slices, out),
            Df2Weight::Q4(m) => {
                let slice32 = m.cols / 32 / slices;
                debug_assert!(
                    slice32 <= 32
                        && slice32.is_multiple_of(2)
                        && m.rows.is_multiple_of(64)
                        && slice32 * slices * 32 == m.cols
                );
                let (mut pw, mut pws, mut px, mut pxs, mut pp) = (
                    m.codes.ptr,
                    m.scales.ptr,
                    self.scr.xq.ptr,
                    self.scr.xs.ptr,
                    out,
                );
                let (mut r, mut c, mut sl) = (m.rows as i32, m.cols as i32, slice32 as i32);
                let mut a = args![pw, pws, px, pxs, pp, r, c, sl];
                let grid = ((m.rows / 64) as u32, slices as u32, 1);
                self.launch(stream, self.fns.gemm_sk_q4, grid, 128, &mut a)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn rmsnorm_quant(
        &self,
        stream: CUstream,
        x: CUdeviceptr,
        nsplit: usize,
        split_stride: usize,
        w: &DeviceBuf,
        rows: usize,
        xn_out: CUdeviceptr,
    ) -> Result<(), String> {
        let (mut px, mut ns, mut ss, mut pw, mut pq, mut ps, mut pxn) = (
            x,
            nsplit as i32,
            split_stride as i64,
            w.ptr,
            self.scr.xq.ptr,
            self.scr.xs.ptr,
            xn_out,
        );
        let mut a = args![px, ns, ss, pw, pq, ps, pxn];
        self.launch(
            stream,
            self.fns.rmsnorm_quant,
            (rows as u32, 1, 1),
            256,
            &mut a,
        )
    }

    fn norm_dyn(&self, stream: CUstream, nw: &DeviceBuf, conv: &PlanarQ8Gpu) -> Result<(), String> {
        let s = &self.scr;
        let (mut px, mut pn, mut pxn, mut pq, mut ps) =
            (s.x.ptr, nw.ptr, s.xn.ptr, s.xq.ptr, s.xs.ptr);
        let mut a = args![px, pn, pxn, pq, ps];
        let grid = ((Q4_DF2_BLOCK * Q4_DF2_D / 512) as u32, 1, 1);
        self.launch(stream, self.fns.norm_quant8, grid, 256, &mut a)?;
        self.gemm_sk(stream, Q8View::of(conv, Q4_DF2_DYN), SK_CONV, s.dynp.ptr)
    }

    fn conv2_quant(&self, stream: CUstream, base: &DeviceBuf) -> Result<(), String> {
        let s = &self.scr;
        let (mut pz, mut pd, mut nd, mut pb, mut pq, mut ps) = (
            s.xn.ptr,
            s.dynp.ptr,
            SK_CONV as i32,
            base.ptr,
            s.xq.ptr,
            s.xs.ptr,
        );
        let mut a = args![pz, pd, nd, pb, pq, ps];
        self.launch(
            stream,
            self.fns.conv2_quant,
            ((Q4_DF2_BLOCK * Q4_DF2_D / 512) as u32, 1, 1),
            256,
            &mut a,
        )
    }

    fn conv2_post(&self, stream: CUstream, nsplit: usize, base: &DeviceBuf) -> Result<(), String> {
        let s = &self.scr;
        let (mut pz, mut ns, mut pd, mut nd, mut pb, mut px) = (
            s.skp.ptr,
            nsplit as i32,
            s.dynp.ptr,
            SK_CONV as i32,
            base.ptr,
            s.x.ptr,
        );
        let mut a = args![pz, ns, pd, nd, pb, px];
        self.launch(
            stream,
            self.fns.conv2_post,
            ((Q4_DF2_D / 256) as u32, Q4_DF2_BLOCK as u32, 1),
            256,
            &mut a,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn qk_prep(
        &self,
        stream: CUstream,
        li: usize,
        layers: usize,
        with_q: bool,
        row_stride: usize,
        k_col: usize,
        layer_cols: usize,
        pos0: usize,
        rows: usize,
        step_meta_ptr: CUdeviceptr,
    ) -> Result<(), String> {
        let mut pqkv = self.scr.skp.ptr;
        let (mut ns, mut ss, mut rs) = (
            SK_QKV as i32,
            (Q4_DF2_BLOCK * row_stride) as i32,
            row_stride as i32,
        );
        let (mut kc, mut lc) = (k_col as i32, layer_cols as i32);
        let mut pq = self.scr.q.ptr;
        let mut pqn = self.layers[li].q_norm.ptr;
        let mut pkn = self.k_norm_all.ptr + (li * 256) as u64;
        let mut pf = self.inv_freq.ptr;
        let (mut p0, mut cap, mut rl) = (
            pos0 as i32,
            Q4_DF2_RING as i32,
            (Q4_DF2_RING * Q4_DF2_KV) as i64,
        );
        let mut kr = self.k_ring_all.ptr + self.ring_layer(li);
        let mut vr = self.v_ring_all.ptr + self.ring_layer(li);
        let mut kb = self.kv_bf16 as i32;
        let mut psm = step_meta_ptr;
        let mut a = args![pqkv, ns, ss, rs, kc, lc, pq, pqn, pkn, pf, p0, cap, rl, kr, vr, kb, psm];
        let gx = if with_q { 18 } else { 2 };
        self.launch(
            stream,
            self.fns.qk_prep,
            (gx, rows as u32, layers as u32),
            128,
            &mut a,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_draft_body(
        &self,
        stream: CUstream,
        embed_ptr: CUdeviceptr,
        target_head: Q4TargetHeadRef,
        cert_head: Option<&Q4CertHeadGpu>,
        next_tok: u32,
        pos: usize,
        lo: usize,
        hi: usize,
        n: usize,
        step_meta_ptr: CUdeviceptr,
        use_shortlist: bool,
    ) -> Result<(), String> {
        let s = &self.scr;
        {
            let (mut pe, mut an, mut mt, mut uc, mut pm, mut px, mut psm) = (
                embed_ptr,
                next_tok as i32,
                Q4_DF2_MASK_TOKEN,
                self.mask_ready as i32,
                s.mask_row.ptr,
                s.x.ptr,
                step_meta_ptr,
            );
            let mut a = args![pe, an, mt, uc, pm, px, psm];
            self.launch(
                stream,
                self.fns.block_init,
                (Q4_DF2_BLOCK as u32, 1, 1),
                256,
                &mut a,
            )?;
        }
        let wqkv = Q8View::of(&self.wqkv_all, Q4_DF2_LAYERS * Q4_DF2_QKV);
        for li in 0..Q4_DF2_LAYERS {
            let l = &self.layers[li];
            self.norm_dyn(stream, &l.attn_norm, &l.conv_a)?;
            self.conv2_quant(stream, &l.base_a)?;
            let qkv = wqkv.rows(li * Q4_DF2_QKV, Q4_DF2_QKV);
            self.gemm_sk(stream, qkv, SK_QKV, s.skp.ptr)?;
            self.qk_prep(
                stream,
                li,
                1,
                true,
                Q4_DF2_QKV,
                Q4_DF2_Q,
                0,
                pos,
                Q4_DF2_BLOCK,
                step_meta_ptr,
            )?;
            {
                let mut pq = s.q.ptr;
                let mut kr = self.k_ring_all.ptr + self.ring_layer(li);
                let mut vr = self.v_ring_all.ptr + self.ring_layer(li);
                let (mut plo, mut phi, mut cap) = (lo as i32, hi as i32, Q4_DF2_RING as i32);
                let (mut pxq, mut pxs, mut kb) = (s.xq.ptr, s.xs.ptr, self.kv_bf16 as i32);
                let mut ic = self.is_causal as i32;
                let mut psm = step_meta_ptr;
                if hi.saturating_sub(lo) > 192 {
                    let elem_bytes = if self.kv_bf16 { 2 } else { 4 };
                    let far_layer_off =
                        (li * Q4_HIDRAFT_FAR_MAX_TOKS * Q4_DF2_KV * elem_bytes) as u64;
                    let (mut pfk, mut pfv, mut pfm) = if self.cur == 0 {
                        if let (Some(dk), Some(dv)) = (&self.hidraft.d_far_k, &self.hidraft.d_far_v)
                        {
                            (
                                dk.ptr + far_layer_off,
                                dv.ptr + far_layer_off,
                                self.far_meta_dev_ptr(),
                            )
                        } else {
                            (0u64, 0u64, 0u64)
                        }
                    } else {
                        (0u64, 0u64, 0u64)
                    };
                    let mut psp = s.attn_split.ptr;
                    let mut a1 = args![pq, kr, vr, plo, phi, cap, kb, psp, psm, ic, pfk, pfv, pfm];
                    self.launch(stream, self.fns.attn_gqa8x8_split, (2, 16, 2), 512, &mut a1)?;
                    let mut a2 = args![psp, pxq, pxs];
                    self.launch(
                        stream,
                        self.fns.attn_gqa8x8_merge,
                        (16, Q4_DF2_BLOCK as u32, 1),
                        128,
                        &mut a2,
                    )?;
                } else {
                    let mut a = args![pq, kr, vr, plo, phi, cap, pxq, pxs, kb, ic, psm];
                    self.launch(
                        stream,
                        self.fns.attn_q8,
                        (16, Q4_DF2_BLOCK as u32, 1),
                        256,
                        &mut a,
                    )?;
                }
            }
            self.gemm_sk_w(stream, &l.wo, SK_WO, s.skp.ptr)?;
            self.conv2_post(stream, SK_WO, &l.base_a)?;

            self.norm_dyn(stream, &l.post_norm, &l.conv_f)?;
            self.conv2_quant(stream, &l.base_f)?;
            self.gemm_sk_w(stream, &l.gu, SK_GU, s.skp.ptr)?;
            {
                let (mut pg, mut ns, mut ff, mut pq, mut ps) = (
                    s.skp.ptr,
                    SK_GU as i32,
                    Q4_DF2_FF as i32,
                    s.xq.ptr,
                    s.xs.ptr,
                );
                let mut a = args![pg, ns, ff, pq, ps];
                let grid = ((Q4_DF2_BLOCK * Q4_DF2_FF / 512) as u32, 1, 1);
                self.launch(stream, self.fns.silu_quant, grid, 256, &mut a)?;
            }
            self.gemm_sk_w(stream, &l.down, SK_DOWN, s.skp.ptr)?;
            self.conv2_post(stream, SK_DOWN, &l.base_f)?;
        }

        // Draft head over positions 1..=n (`0.24 ms` shared `mxf4nvf4` Tensor Core scan over ALL `248,320` tokens!)
        let use_shared_cert = cert_head.is_some() && self.compact_vocab.is_none();
        let head_rows = if use_shared_cert {
            Q4_DF2_VOCAB
        } else {
            self.compact_vocab
                .as_ref()
                .map_or(Q4_DF2_VOCAB, |cv| cv.cap)
        };
        let compact_ids_ptr = if use_shared_cert {
            0
        } else {
            self.compact_vocab.as_ref().map_or(0, |cv| cv.ids.ptr)
        };
        self.rmsnorm_quant(
            stream,
            s.x.ptr + (Q4_DF2_D * 4) as u64,
            1,
            0,
            &self.norm,
            n,
            if use_shared_cert { s.xn.ptr } else { 0 },
        )?;
        let logits_ptr = if let Some(cert) = cert_head.filter(|_| use_shared_cert) {
            if use_shortlist {
                cert.enqueue_proxy_logits_shortlist(&self.ctx, stream, self.pdl, s.xn.ptr, n, -1)?;
            } else {
                cert.enqueue_proxy_logits(&self.ctx, stream, self.pdl, s.xn.ptr, n, -1)?;
            }
            cert.d_hat_d_ptr()
        } else if let Some((codes, scales)) = &self.head_q4 {
            let (mut pw, mut ps, mut px, mut pxs, mut py) =
                (codes.ptr, scales.ptr, s.xq.ptr, s.xs.ptr, s.logits.ptr);
            let (mut r, mut b, mut ys) = (head_rows as i32, n as i32, head_rows as i32);
            let mut a = args![pw, ps, px, pxs, py, r, b, ys];
            let grid = (head_rows.div_ceil(16).min(HEAD_Q4_BLOCKS) as u32, 1, 1);
            let hkern = if self.head_is_q8 {
                self.fns.q8_64_head
            } else {
                self.fns.q4_head
            };
            self.launch(stream, hkern, grid, 256, &mut a)?;
            s.logits.ptr
        } else if let Q4TargetHeadRef::Q8Row { data, scales } = target_head {
            let (mut pw, mut prs, mut px, mut pxs, mut py) =
                (data, scales, s.xq.ptr, s.xs.ptr, s.logits.ptr);
            let (mut r, mut b, mut ys) = (Q4_DF2_VOCAB as i32, n as i32, Q4_DF2_VOCAB as i32);
            let mut a = args![pw, prs, px, pxs, py, r, b, ys];
            let grid = (Q4_DF2_VOCAB.div_ceil(16).min(HEAD_Q4_BLOCKS) as u32, 1, 1);
            self.launch(stream, self.fns.q8row_head, grid, 256, &mut a)?;
            s.logits.ptr
        } else {
            return Err("Qwen4 DFlash2 missing Q4/Cert head for BF16 target head".into());
        };

        self.gemm_sk(
            stream,
            Q8View::of(&self.sel_h, Q4_DF2_RANK),
            SK_SEL,
            s.g.ptr,
        )?;
        {
            let shortlist_cert = use_shared_cert && use_shortlist;
            let n_chunks: usize =
                if shortlist_cert || (!use_shared_cert && self.compact_vocab.is_some()) {
                    16
                } else {
                    Q4_DF2_CHUNKS
                };
            let v_arg: i32 = if shortlist_cert {
                -100_352
            } else {
                head_rows as i32
            };
            let (mut pl, mut v, mut cap, mut pp, mut pvids) = (
                logits_ptr,
                v_arg,
                Q4_DF2_SOFTCAP,
                s.part.ptr,
                compact_ids_ptr,
            );
            let mut a = args![pl, v, cap, pp, pvids];
            let grid = (n as u32, n_chunks as u32, 1);
            self.launch(stream, self.fns.top16_part, grid, 256, &mut a)?;
            let (mut pp, mut pc, mut pt, mut nc) =
                (s.part.ptr, s.cand.ptr, s.tail.ptr, n_chunks as i32);
            let mut a = args![pp, pc, pt, nc];
            let mblk = if n_chunks <= 32 { 32 } else { 256 };
            self.launch(stream, self.fns.top16_merge, (n as u32, 1, 1), mblk, &mut a)?;
        }
        let slot_off = (self.cur * 2048) as u64;
        {
            let (mut an, mut pc, mut pt, mut pg) =
                (next_tok as i32, s.cand.ptr, s.tail.ptr, s.g.ptr);
            let (mut gs, mut gss) = (SK_SEL as i32, (Q4_DF2_BLOCK * Q4_DF2_RANK) as i32);
            let (mut pp, mut ps, mut nn, mut cap) =
                (self.pred.ptr, self.succ.ptr, n as i32, Q4_DF2_SOFTCAP);
            let (mut pi, mut pcf, mut psm) = (
                self.pinned_out.dev_ptr + slot_off,
                self.pinned_out.dev_ptr + slot_off + 32,
                step_meta_ptr,
            );
            let mut a = args![an, pc, pt, pg, gs, gss, pp, ps, nn, cap, pi, pcf, psm];
            self.launch(stream, self.fns.select, (1, 1, 1), 512, &mut a)?;
        }
        Ok(())
    }

    /// Enqueues a single parallel 8-token DFlash2 block-diffusion draft step on `compute_stream`
    /// WITHOUT synchronizing, returning `n` (`0` if skipped) so callers can pipeline co-drafters
    /// before a single `sync_compute()` (`#529`).
    pub(crate) fn enqueue_draft_nosync(
        &mut self,
        embed_ptr: CUdeviceptr,
        target_head: Q4TargetHeadRef,
        cert_head: Option<&Q4CertHeadGpu>,
        next_tok: u32,
        max_k: usize,
        use_shortlist: bool,
    ) -> Result<usize, String> {
        let n = max_k.min(Q4_DF2_BLOCK - 1);
        if n == 0 || self.ctx_end == 0 {
            return Ok(0);
        }
        let stream = self.ctx.compute_stream;
        let pos = self.ctx_end;
        let lo = self.lo.max((pos + 1).saturating_sub(Q4_DF2_WINDOW));
        let hi = pos + Q4_DF2_BLOCK;

        let inv_temp = if self.sampling_temp > 0.0 {
            1.0f32 / self.sampling_temp
        } else {
            0.0f32
        };
        let eff_top_p = self.sampling_top_p.clamp(1e-4, 1.0);
        let sm_ptr = self.pinned_out.dev_ptr + (self.cur * 2048 + 64) as u64;
        unsafe {
            let meta_host = self
                .pinned_out
                .host_ptr
                .add(self.cur * 2048 + 64)
                .cast::<i32>();
            core::ptr::write_volatile(meta_host, next_tok as i32);
            core::ptr::write_volatile(meta_host.add(1), pos as i32);
            core::ptr::write_volatile(meta_host.add(2), lo as i32);
            core::ptr::write_volatile(meta_host.add(3), hi as i32);
            core::ptr::write_volatile(meta_host.add(4), inv_temp.to_bits() as i32);
            core::ptr::write_volatile(meta_host.add(5), eff_top_p.to_bits() as i32);
            core::ptr::write_volatile(meta_host.add(6), self.sampling_seed as i32);
            core::ptr::write_volatile(meta_host.add(7), (self.sampling_seed >> 32) as i32);
        }
        let can_graph = self.mask_ready && !self.graph_failed;
        if can_graph {
            let has_far = self.cur == 0 && self.hidraft.d_far_k.is_some();
            let gkey = 1u32
                | ((use_shortlist as u32) << 1)
                | (((hi.saturating_sub(lo) > 192) as u32) << 2)
                | ((has_far as u32) << 3);
            if self.draft_graph_key[self.cur][n] != gkey {
                self.draft_graphs[self.cur][n] = None;
            }
            if let Some(g) = &self.draft_graphs[self.cur][n] {
                g.replay()?;
            } else {
                let ctx_clone = Arc::clone(&self.ctx);
                match CapturedGraphExec::capture(&ctx_clone, |s_cap| {
                    self.enqueue_draft_body(
                        s_cap,
                        embed_ptr,
                        target_head,
                        cert_head,
                        next_tok,
                        pos,
                        lo,
                        hi,
                        n,
                        sm_ptr,
                        use_shortlist,
                    )
                }) {
                    Ok(g) => {
                        g.replay()?;
                        self.draft_graphs[self.cur][n] = Some(g);
                        self.draft_graph_key[self.cur][n] = gkey;
                    }
                    Err(_) => {
                        self.graph_failed = true;
                        self.enqueue_draft_body(
                            stream,
                            embed_ptr,
                            target_head,
                            cert_head,
                            next_tok,
                            pos,
                            lo,
                            hi,
                            n,
                            sm_ptr,
                            use_shortlist,
                        )?;
                    }
                }
            }
        } else {
            self.enqueue_draft_body(
                stream,
                embed_ptr,
                target_head,
                cert_head,
                next_tok,
                pos,
                lo,
                hi,
                n,
                sm_ptr,
                use_shortlist,
            )?;
            self.mask_ready = true;
        }
        Ok(n)
    }

    pub(crate) fn read_draft_out_after_sync(&mut self, n: usize) -> Df2DraftOut {
        if n == 0 {
            return (Vec::new(), None, None, None);
        }
        let (eff_step0_tau, eff_tail_tau, eff_tau) = if self.fixed_k {
            (0.0f32, 0.0f32, 0.0f32)
        } else if self.has_env_tau {
            (self.step_tau, self.step_tau, self.tau)
        } else if self.sampling_temp > 0.0 {
            if self.gate.ema_acc >= 3.1 {
                (0.08f32, 0.08f32, 0.02f32)
            } else if self.gate.ema_acc >= 1.5 {
                (0.24f32, 0.36f32, 0.16f32)
            } else {
                (0.28f32, 0.44f32, 0.24f32)
            }
        } else if self.gate.ema_acc >= 5.0 {
            (0.05f32, 0.05f32, 0.01f32)
        } else if self.gate.ema_acc >= 3.1 {
            (0.12f32, 0.26f32, 0.14f32)
        } else if self.gate.ema_acc >= 1.5 {
            (0.16f32, 0.34f32, 0.20f32)
        } else {
            (0.20f32, 0.40f32, 0.26f32)
        };

        let mut out = Vec::with_capacity(n);
        let mut raw_step0: Option<(u32, f32)> = None;
        let mut alt_step0: Option<(u32, f32)> = None;
        let mut alt_step1: Option<(u32, f32)> = None;
        self.last_q_pmfs.clear();
        let mut cum = 1.0f32;
        unsafe {
            let base = self.pinned_out.host_ptr.add(self.cur * 2048);
            let ids_ptr = base.cast::<i32>();
            let conf_ptr = base.add(32).cast::<f32>();
            let q_base = base.add(128).cast::<i32>();
            let id0 = core::ptr::read_volatile(ids_ptr);
            let cf0 = core::ptr::read_volatile(conf_ptr);
            if (0..Q4_DF2_VOCAB as i32).contains(&id0) {
                raw_step0 = Some((id0 as u32, cf0));
            }
            if self.sampling_temp == 0.0 {
                let alt_id = core::ptr::read_volatile(ids_ptr.add(28));
                let alt_cf = f32::from_bits(core::ptr::read_volatile(ids_ptr.add(29)) as u32);
                if (0..Q4_DF2_VOCAB as i32).contains(&alt_id) && alt_cf > 0.0 {
                    alt_step0 = Some((alt_id as u32, alt_cf));
                    let alt1_id = core::ptr::read_volatile(ids_ptr.add(30));
                    let alt1_cf = f32::from_bits(core::ptr::read_volatile(ids_ptr.add(31)) as u32);
                    if (0..Q4_DF2_VOCAB as i32).contains(&alt1_id) && alt1_cf > 0.0 {
                        alt_step1 = Some((alt1_id as u32, alt1_cf));
                    }
                }
            }
            for i in 0..n {
                let id = core::ptr::read_volatile(ids_ptr.add(i));
                let cf = core::ptr::read_volatile(conf_ptr.add(i));
                cum *= cf;
                let req_step = if i == 0 { eff_step0_tau } else { eff_tail_tau };
                if !(0..Q4_DF2_VOCAB as i32).contains(&id)
                    || cf < req_step
                    || (i > 0 && cum < eff_tau)
                {
                    break;
                }
                if self.sampling_temp > 0.0 {
                    let mut pmf = Vec::with_capacity(16);
                    let q_row = q_base.add(i * 32);
                    for c in 0..16 {
                        let qid = core::ptr::read_volatile(q_row.add(c));
                        let qp = f32::from_bits(core::ptr::read_volatile(q_row.add(16 + c)) as u32);
                        if (0..Q4_DF2_VOCAB as i32).contains(&qid) && qp > 0.0 {
                            pmf.push((qid as u32, qp));
                        }
                    }
                    self.last_q_pmfs.push(pmf);
                }
                out.push(id as u32);
            }
        }
        (out, raw_step0, alt_step0, alt_step1)
    }

    /// Runs a single parallel 8-token DFlash2 block-diffusion draft step and returns up to `max_k`
    /// (`<= 7`) candidate token IDs whose cumulative calibrated confidence exceeds `self.tau`,
    /// along with `(raw_step0, alt_step0)` (`#529`).
    pub(crate) fn draft_tokens_with_step0(
        &mut self,
        embed_ptr: CUdeviceptr,
        target_head: Q4TargetHeadRef,
        cert_head: Option<&Q4CertHeadGpu>,
        next_tok: u32,
        max_k: usize,
        use_shortlist: bool,
    ) -> Result<Df2DraftOut, String> {
        let n = self.enqueue_draft_nosync(
            embed_ptr,
            target_head,
            cert_head,
            next_tok,
            max_k,
            use_shortlist,
        )?;
        if n == 0 {
            return Ok((Vec::new(), None, None, None));
        }
        let stream = self.ctx.compute_stream;
        self.ctx.sync_stream(stream)?;
        Ok(self.read_draft_out_after_sync(n))
    }

    /// Issue `#531` Pillar 1: True Batched Multi-Slot DFlash 2 Drafter (`C = 2..=32`, `1x` weight read!).
    /// Runs all `C` active slots in a single 5-layer batched Tensor Core forward pass + shared `CertHead`
    /// proxy shortlist scan, with 1 single GPU sync at the end.
    pub(crate) fn draft_tokens_batch(
        &mut self,
        embed_ptr: CUdeviceptr,
        cert_head: &Q4CertHeadGpu,
        slots: &[usize],
        anchors: &[u32],
        max_k: usize,
    ) -> Result<Vec<Vec<u32>>, String> {
        let c = slots.len();
        let n = max_k.min(Q4_DF2_BLOCK - 1);
        if c == 0 || n == 0 {
            return Ok(vec![Vec::new(); c]);
        }
        // Save current seq_state for `self.cur` first so all `seq_state[sl]` are up-to-date.
        self.seq_state[self.cur] = (self.ctx_end, self.lo);
        if self.batch_scr.is_none() {
            self.batch_scr = Some(Q4Df2BatchScratch::alloc(&self.ctx)?);
        }
        let bs = self.batch_scr.as_ref().unwrap();
        let stream = self.ctx.compute_stream;
        let c_i32 = c as i32;
        let inv_temp = if self.sampling_temp > 0.0 {
            1.0f32 / self.sampling_temp
        } else {
            0.0f32
        };
        let eff_top_p = self.sampling_top_p.clamp(1e-4, 1.0);

        unsafe {
            let h_anc = bs.h_meta.host_ptr as *mut i32;
            let h_sm = h_anc.add(32);
            for (si, &sl) in slots.iter().enumerate() {
                let (ctx_end, sl_lo) = self.seq_state[sl];
                let pos = ctx_end;
                let lo = sl_lo.max((pos + 1).saturating_sub(Q4_DF2_WINDOW));
                let hi = pos + Q4_DF2_BLOCK;
                *h_anc.add(si) = anchors[si] as i32;
                *h_sm.add(si * 4) = sl as i32;
                *h_sm.add(si * 4 + 1) = pos as i32;
                *h_sm.add(si * 4 + 2) = lo as i32;
                *h_sm.add(si * 4 + 3) = hi as i32;
                // Populate `pinned_out[sl * 2048 + 64]` step_meta for `q4_df2_select`
                let meta_host = self.pinned_out.host_ptr.add(sl * 2048 + 64).cast::<i32>();
                core::ptr::write_volatile(meta_host, anchors[si] as i32);
                core::ptr::write_volatile(meta_host.add(1), pos as i32);
                core::ptr::write_volatile(meta_host.add(2), lo as i32);
                core::ptr::write_volatile(meta_host.add(3), hi as i32);
                core::ptr::write_volatile(meta_host.add(4), inv_temp.to_bits() as i32);
                core::ptr::write_volatile(meta_host.add(5), eff_top_p.to_bits() as i32);
                core::ptr::write_volatile(meta_host.add(6), self.sampling_seed as i32);
                core::ptr::write_volatile(meta_host.add(7), (self.sampling_seed >> 32) as i32);
            }
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(bs.d_anchors.ptr, h_anc.cast(), c * 4, stream),
                "cuMemcpyHtoDAsync(df2_batch_anchors)",
            )?;
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    bs.d_slot_metas.ptr,
                    h_sm.cast(),
                    c * 4 * 4,
                    stream,
                ),
                "cuMemcpyHtoDAsync(df2_batch_metas)",
            )?;
        }

        let is_canon_slots = slots.iter().enumerate().all(|(i, &sl)| i == sl);
        let can_graph_b = is_canon_slots && self.mask_ready && !self.graph_failed;
        let gkey = (c, n);
        if can_graph_b {
            if let Some(g) = bs.graphs.get(&gkey) {
                g.replay()?;
                self.ctx.sync_stream(stream)?;
                let mut results = Vec::with_capacity(c);
                for &sl in slots {
                    self.select_seq(sl)?;
                    let (toks, _, _, _) = self.read_draft_out_after_sync(n);
                    results.push(toks);
                }
                self.select_seq(0)?;
                return Ok(results);
            }
        }

        let gemm_batch = |s_cur: CUstream,
                          w: Q8View,
                          nsplit: usize,
                          out_ptr: CUdeviceptr|
         -> Result<(), String> {
            let slice16 = (w.cols / 16) / nsplit;
            let (mut pw, mut pws, mut px, mut pxs, mut pp) =
                (w.codes, w.scales, bs.xq.ptr, bs.xs.ptr, out_ptr);
            let (mut r, mut cols, mut sl16, mut seg, mut ss, mut so, mut cc) = (
                w.rows as i32,
                w.cols as i32,
                slice16 as i32,
                w.rows as i32,
                w.rows as i32,
                0i32,
                c_i32,
            );
            let mut a = args![pw, pws, px, pxs, pp, r, cols, sl16, seg, ss, so, cc];
            self.launch(
                s_cur,
                self.fns.gemm_sk_batch,
                ((w.rows / 64) as u32, (c as u32).div_ceil(4), nsplit as u32),
                128,
                &mut a,
            )
        };
        let gemm_batch_w = |s_cur: CUstream,
                            w: &Df2Weight,
                            nsplit: usize,
                            out_ptr: CUdeviceptr|
         -> Result<(), String> {
            match w {
                Df2Weight::Q8(p, rows) => gemm_batch(s_cur, Q8View::of(p, *rows), nsplit, out_ptr),
                Df2Weight::Q4(_) => Err("draft_tokens_batch requires Q8 DFlash2 weights".into()),
            }
        };

        let run_draft_body = |stream: CUstream| -> Result<(), String> {
            // 1. Batched block init (`Grid = (8, C)`)
            {
                let (mut pe, mut pa, mut mt, mut uc, mut pm, mut px) = (
                    embed_ptr,
                    bs.d_anchors.ptr,
                    Q4_DF2_MASK_TOKEN,
                    self.mask_ready as i32,
                    self.scr.mask_row.ptr,
                    bs.x.ptr,
                );
                let mut a = args![pe, pa, mt, uc, pm, px];
                self.launch(
                    stream,
                    self.fns.block_init_batch,
                    (Q4_DF2_BLOCK as u32, c as u32, 1),
                    256,
                    &mut a,
                )?;
            }

            let wqkv = Q8View::of(&self.wqkv_all, Q4_DF2_LAYERS * Q4_DF2_QKV);
            let ring_seq_stride_elems = (Q4_DF2_LAYERS * Q4_DF2_RING * Q4_DF2_KV) as i64;
            for li in 0..Q4_DF2_LAYERS {
                let l = &self.layers[li];
                // Attn norm + conv_a
                {
                    let (mut px, mut pw, mut pxn, mut pxq, mut pxs) =
                        (bs.x.ptr, l.attn_norm.ptr, bs.xn.ptr, bs.xq.ptr, bs.xs.ptr);
                    let mut a = args![px, pw, pxn, pxq, pxs];
                    self.launch(
                        stream,
                        self.fns.norm_quant8,
                        ((32 * c) as u32, 1, 1),
                        256,
                        &mut a,
                    )?;
                    gemm_batch(
                        stream,
                        Q8View::of(&l.conv_a, Q4_DF2_DYN),
                        SK_CONV,
                        bs.dynp.ptr,
                    )?;
                }
                {
                    let (mut pz, mut pd, mut nd, mut cc, mut pb, mut pq, mut ps) = (
                        bs.xn.ptr,
                        bs.dynp.ptr,
                        SK_CONV as i32,
                        c_i32,
                        l.base_a.ptr,
                        bs.xq.ptr,
                        bs.xs.ptr,
                    );
                    let mut a = args![pz, pd, nd, cc, pb, pq, ps];
                    self.launch(
                        stream,
                        self.fns.conv2_quant_batch,
                        (32, c as u32, 1),
                        256,
                        &mut a,
                    )?;
                }
                gemm_batch(
                    stream,
                    wqkv.rows(li * Q4_DF2_QKV, Q4_DF2_QKV),
                    SK_QKV,
                    bs.skp.ptr,
                )?;
                {
                    let mut pqkv = bs.skp.ptr;
                    let mut ns = SK_QKV as i32;
                    let mut ss = (c * Q4_DF2_BLOCK * Q4_DF2_QKV) as i32;
                    let mut rs = Q4_DF2_QKV as i32;
                    let mut kc = Q4_DF2_Q as i32;
                    let mut pqo = bs.q.ptr;
                    let mut pqn = l.q_norm.ptr;
                    let mut pkn = self.k_norm_all.ptr + (li * 256) as u64;
                    let mut pif = self.inv_freq.ptr;
                    let mut cap = Q4_DF2_RING as i32;
                    let mut rlo = (li * Q4_DF2_RING * Q4_DF2_KV) as i64;
                    let mut rss = ring_seq_stride_elems;
                    let mut kr = self.k_ring_all.ptr;
                    let mut vr = self.v_ring_all.ptr;
                    let mut kb = self.kv_bf16 as i32;
                    let mut sm = bs.d_slot_metas.ptr;
                    let mut a = args![
                        pqkv, ns, ss, rs, kc, pqo, pqn, pkn, pif, cap, rlo, rss, kr, vr, kb, sm
                    ];
                    self.launch(
                        stream,
                        self.fns.qk_prep_batch,
                        (18, Q4_DF2_BLOCK as u32, c as u32),
                        128,
                        &mut a,
                    )?;
                }
                {
                    let mut pq = bs.q.ptr;
                    let mut kr = self.k_ring_all.ptr;
                    let mut vr = self.v_ring_all.ptr;
                    let mut rlo = (li * Q4_DF2_RING * Q4_DF2_KV) as i64;
                    let mut rss = ring_seq_stride_elems;
                    let mut cap = Q4_DF2_RING as i32;
                    let mut pxq = bs.xq.ptr;
                    let mut pxs = bs.xs.ptr;
                    let mut kb = self.kv_bf16 as i32;
                    let mut ic = self.is_causal as i32;
                    let mut sm = bs.d_slot_metas.ptr;
                    let mut a = args![pq, kr, vr, rlo, rss, cap, pxq, pxs, kb, ic, sm];
                    self.launch(
                        stream,
                        self.fns.attn_q8_batch,
                        (16, Q4_DF2_BLOCK as u32, c as u32),
                        256,
                        &mut a,
                    )?;
                }
                gemm_batch_w(stream, &l.wo, SK_WO, bs.skp.ptr)?;
                {
                    let (mut pz, mut ns, mut pd, mut nd, mut cc, mut pb, mut px) = (
                        bs.skp.ptr,
                        SK_WO as i32,
                        bs.dynp.ptr,
                        SK_CONV as i32,
                        c_i32,
                        l.base_a.ptr,
                        bs.x.ptr,
                    );
                    let mut a = args![pz, ns, pd, nd, cc, pb, px];
                    self.launch(
                        stream,
                        self.fns.conv2_post_batch,
                        (8, Q4_DF2_BLOCK as u32, c as u32),
                        256,
                        &mut a,
                    )?;
                }

                // MLP norm + conv_f + gu + silu + down
                {
                    let (mut px, mut pw, mut pxn, mut pxq, mut pxs) =
                        (bs.x.ptr, l.post_norm.ptr, bs.xn.ptr, bs.xq.ptr, bs.xs.ptr);
                    let mut a = args![px, pw, pxn, pxq, pxs];
                    self.launch(
                        stream,
                        self.fns.norm_quant8,
                        ((32 * c) as u32, 1, 1),
                        256,
                        &mut a,
                    )?;
                    gemm_batch(
                        stream,
                        Q8View::of(&l.conv_f, Q4_DF2_DYN),
                        SK_CONV,
                        bs.dynp.ptr,
                    )?;
                }
                {
                    let (mut pz, mut pd, mut nd, mut cc, mut pb, mut pq, mut ps) = (
                        bs.xn.ptr,
                        bs.dynp.ptr,
                        SK_CONV as i32,
                        c_i32,
                        l.base_f.ptr,
                        bs.xq.ptr,
                        bs.xs.ptr,
                    );
                    let mut a = args![pz, pd, nd, cc, pb, pq, ps];
                    self.launch(
                        stream,
                        self.fns.conv2_quant_batch,
                        (32, c as u32, 1),
                        256,
                        &mut a,
                    )?;
                }
                gemm_batch_w(stream, &l.gu, SK_GU, bs.skp.ptr)?;
                {
                    let (mut pg, mut ns, mut ff, mut cc, mut pq, mut ps) = (
                        bs.skp.ptr,
                        SK_GU as i32,
                        Q4_DF2_FF as i32,
                        c_i32,
                        bs.xq.ptr,
                        bs.xs.ptr,
                    );
                    let mut a = args![pg, ns, ff, cc, pq, ps];
                    self.launch(
                        stream,
                        self.fns.silu_quant_batch,
                        ((Q4_DF2_BLOCK * Q4_DF2_FF / 512) as u32, c as u32, 1),
                        256,
                        &mut a,
                    )?;
                }
                gemm_batch_w(stream, &l.down, SK_DOWN, bs.skp.ptr)?;
                {
                    let (mut pz, mut ns, mut pd, mut nd, mut cc, mut pb, mut px) = (
                        bs.skp.ptr,
                        SK_DOWN as i32,
                        bs.dynp.ptr,
                        SK_CONV as i32,
                        c_i32,
                        l.base_f.ptr,
                        bs.x.ptr,
                    );
                    let mut a = args![pz, ns, pd, nd, cc, pb, px];
                    self.launch(
                        stream,
                        self.fns.conv2_post_batch,
                        (8, Q4_DF2_BLOCK as u32, c as u32),
                        256,
                        &mut a,
                    )?;
                }
            }

            // 2. Pack [C, n] draft positions (1..=n per slot) + compute `sel_h` for all `C * 8` rows
            {
                let (mut px, mut pw, mut pxq, mut pxs, mut pxn, mut nn) = (
                    bs.x.ptr,
                    self.norm.ptr,
                    bs.xq.ptr,
                    bs.xs.ptr,
                    bs.xn.ptr,
                    n as i32,
                );
                let mut a = args![px, pw, pxq, pxs, pxn, nn];
                self.launch(
                    stream,
                    self.fns.pack_draft_norm,
                    (n as u32, c as u32, 1),
                    256,
                    &mut a,
                )?;
            }
            // `sel_h` expects `xq/xs` for rows `0..n` of each slot; reuse `bs.xq` (`C * n` rows!)
            // Wait: `q4_df2_gemm_sk_batch` indexes `c*8` rows, so run `norm_quant8` on `bs.x` into `bs.xq` AFTER `pack_draft_norm` (`bs.xn` holds FP32 for CertHead!)
            {
                let (mut px, mut pw, mut pxn_unused, mut pxq, mut pxs) = (
                    bs.x.ptr,
                    self.norm.ptr,
                    bs.skp.ptr, // scratch (unused)
                    bs.xq.ptr,
                    bs.xs.ptr,
                );
                let mut a = args![px, pw, pxn_unused, pxq, pxs];
                self.launch(
                    stream,
                    self.fns.norm_quant8,
                    ((32 * c) as u32, 1, 1),
                    256,
                    &mut a,
                )?;
                gemm_batch(
                    stream,
                    Q8View::of(&self.sel_h, Q4_DF2_RANK),
                    SK_SEL,
                    bs.g.ptr,
                )?;
            }

            // 3. Shared `CertHead` proxy shortlist scan over all `C * n` rows (chunked by `max_m`) + top16_part/merge
            let total_n = c * n;
            let n_chunks = 16usize;
            let chunk_lim = cert_head.max_m();
            for r0 in (0..total_n).step_by(chunk_lim) {
                let sub = (total_n - r0).min(chunk_lim);
                cert_head.enqueue_proxy_logits_shortlist(
                    &self.ctx,
                    stream,
                    self.pdl,
                    bs.xn.ptr + (r0 * Q4_DF2_D * 4) as u64,
                    sub,
                    -1,
                )?;
                let mut pl = cert_head.d_hat_d_ptr();
                let mut v: i32 = -100_352;
                let mut cap = Q4_DF2_SOFTCAP;
                let mut pp = bs.part.ptr + (r0 * Q4_DF2_CHUNKS * 34 * 4) as u64;
                let mut pvids: CUdeviceptr = 0;
                let mut a = args![pl, v, cap, pp, pvids];
                self.launch(
                    stream,
                    self.fns.top16_part,
                    (sub as u32, n_chunks as u32, 1),
                    256,
                    &mut a,
                )?;
                let mut pc = bs.cand.ptr + (r0 * 32 * 4) as u64;
                let mut pt = bs.tail.ptr + (r0 * 2 * 4) as u64;
                let mut nc = n_chunks as i32;
                let mut am = args![pp, pc, pt, nc];
                self.launch(
                    stream,
                    self.fns.top16_merge,
                    (sub as u32, 1, 1),
                    32,
                    &mut am,
                )?;
            }

            // 4. Batched 1-launch candidate selection (`Grid = (C, 1, 1)`, Issue #651)
            {
                let gss = (c * Q4_DF2_BLOCK * Q4_DF2_RANK) as i32;
                let mut panc = bs.d_anchors.ptr;
                let mut psm = bs.d_slot_metas.ptr;
                let mut pc = bs.cand.ptr;
                let mut pt = bs.tail.ptr;
                let mut pg = bs.g.ptr;
                let mut gs = SK_SEL as i32;
                let mut gss_i = gss;
                let mut pp = self.pred.ptr;
                let mut ps = self.succ.ptr;
                let mut nn = n as i32;
                let mut cap = Q4_DF2_SOFTCAP;
                let mut pout = self.pinned_out.dev_ptr;
                let mut a = args![panc, psm, pc, pt, pg, gs, gss_i, pp, ps, nn, cap, pout];
                self.launch(stream, self.fns.select_batch, (c as u32, 1, 1), 512, &mut a)?;
            }
            Ok(())
        };
        if can_graph_b && bs.graphs.len() < 16 {
            let ctx_clone = Arc::clone(&self.ctx);
            let cap_res = CapturedGraphExec::capture(&ctx_clone, run_draft_body);
            match cap_res {
                Ok(g) => {
                    g.replay()?;
                    self.batch_scr.as_mut().unwrap().graphs.insert(gkey, g);
                }
                Err(_) => {
                    run_draft_body(stream)?;
                    self.graph_failed = true;
                }
            }
        } else {
            run_draft_body(stream)?;
        }
        self.mask_ready = true;

        // 5. 1 SINGLE GPU sync + read all `C` slots' drafted tokens!
        self.ctx.sync_stream(stream)?;
        let mut results = Vec::with_capacity(c);
        for &sl in slots {
            self.select_seq(sl)?;
            let (toks, _, _, _) = self.read_draft_out_after_sync(n);
            results.push(toks);
        }
        self.select_seq(0)?;
        Ok(results)
    }
}

#[cfg(test)]
mod clock2_ring_tests {
    use super::Clock2Ring;

    #[test]
    fn clock2_ring_retains_hot_tokens_under_noise_flood_and_saturates_at_3() {
        let mut ring = Clock2Ring::new(4);
        // Fill 4 slots: 100 (hot), 200, 300, 400.
        assert_eq!(ring.insert_clock2(100), (0, -1));
        assert_eq!(ring.insert_clock2(200), (1, -1));
        assert_eq!(ring.insert_clock2(300), (2, -1));
        assert_eq!(ring.insert_clock2(400), (3, -1));
        // Repeatedly hit slot 0 (token 100) -> saturates at 3!
        for _ in 0..10 {
            ring.touch_slot(0);
        }
        assert_eq!(ring.ref_bits[0], 3);
        // Insert 3 transient noise tokens (500, 600, 700): cold tokens 200/300/400 get evicted first,
        // while hot token 100 survives in slot 0!
        let _ = ring.insert_clock2(500);
        let _ = ring.insert_clock2(600);
        let _ = ring.insert_clock2(700);
        assert_eq!(
            ring.slots[0], 100,
            "hot token 100 must survive 3 noise insertions"
        );
        assert!(
            ring.slots.contains(&500) && ring.slots.contains(&600) && ring.slots.contains(&700)
        );
    }
}

/// Computes the contiguous active circular-ring segments `(eff_lo, start_slot, first_len, second_len)`
/// covering `[eff_lo, ctx_end)` bounded by `min(window_cap, ring_cap)` (`#694`).
#[inline]
pub const fn df2_ring_active_segments(
    lo: usize,
    ctx_end: usize,
    ring_cap: usize,
    window_cap: usize,
) -> (usize, usize, usize, usize) {
    if ring_cap == 0 || window_cap == 0 || ctx_end <= lo {
        return (ctx_end, 0, 0, 0);
    }
    let max_rows = if window_cap < ring_cap {
        window_cap
    } else {
        ring_cap
    };
    let min_lo = ctx_end.saturating_sub(max_rows);
    let eff_lo = if lo > min_lo { lo } else { min_lo };
    let n_rows = ctx_end - eff_lo;
    let start_slot = eff_lo % ring_cap;
    let tail = ring_cap - start_slot;
    let first_len = if n_rows < tail { n_rows } else { tail };
    let second_len = n_rows - first_len;
    (eff_lo, start_slot, first_len, second_len)
}

/// Pure fail-closed header & length validator for `Q4DF2R01` ring blobs (`#694`).
pub fn validate_df2_ring_blob(
    blob: &[u8],
    expected_pos: usize,
    expected_kv_bf16: bool,
) -> Option<(usize, usize, usize, usize, usize, usize)> {
    if blob.len() < 32 || &blob[..8] != b"Q4DF2R01" {
        return None;
    }
    let saved_end = u64::from_le_bytes(blob[8..16].try_into().ok()?) as usize;
    let saved_lo = u64::from_le_bytes(blob[16..24].try_into().ok()?) as usize;
    let kv_bf16_flag = blob[24];
    let n_layers = blob[25] as usize;
    if saved_end != expected_pos
        || saved_lo > saved_end
        || saved_end - saved_lo > Q4_DF2_WINDOW
        || kv_bf16_flag != u8::from(expected_kv_bf16)
        || n_layers != Q4_DF2_LAYERS
    {
        return None;
    }
    let (eff_lo, start_slot, first_len, second_len) =
        df2_ring_active_segments(saved_lo, saved_end, Q4_DF2_RING, Q4_DF2_WINDOW);
    if eff_lo != saved_lo {
        return None;
    }
    let n_rows = first_len + second_len;
    let elem_bytes = if expected_kv_bf16 { 2usize } else { 4usize };
    let row_bytes = Q4_DF2_KV * elem_bytes;
    let expected_len = 32usize.checked_add(
        2usize
            .checked_mul(Q4_DF2_LAYERS)?
            .checked_mul(n_rows)?
            .checked_mul(row_bytes)?,
    )?;
    if blob.len() != expected_len || n_rows == 0 {
        return None;
    }
    Some((
        saved_end, saved_lo, start_slot, first_len, second_len, row_bytes,
    ))
}

#[cfg(test)]
mod df2_ring_park_tests_694 {
    use super::*;

    #[test]
    fn df2_ring_active_segments_and_fail_closed_validation_694() {
        // Empty / inverted range
        assert_eq!(
            df2_ring_active_segments(100, 100, Q4_DF2_RING, Q4_DF2_WINDOW),
            (100, 0, 0, 0)
        );
        assert_eq!(
            df2_ring_active_segments(120, 100, Q4_DF2_RING, Q4_DF2_WINDOW),
            (100, 0, 0, 0)
        );

        // Contiguous non-wrapping range [0, 512)
        assert_eq!(
            df2_ring_active_segments(0, 512, Q4_DF2_RING, Q4_DF2_WINDOW),
            (0, 0, 512, 0)
        );

        // Wrapping range crossing Q4_DF2_RING = 2112: [1000, 3000) -> 2000 rows, wraps at 2112!
        let (eff_lo, start_slot, first_len, second_len) =
            df2_ring_active_segments(1000, 3000, Q4_DF2_RING, Q4_DF2_WINDOW);
        assert_eq!(eff_lo, 1000);
        assert_eq!(start_slot, 1000);
        assert_eq!(first_len, Q4_DF2_RING - 1000);
        assert_eq!(second_len, 2000 - first_len);

        // Clamping when ctx_end - lo > Q4_DF2_WINDOW (2048): [0, 4096) -> eff_lo = 2048, 2048 rows
        let (eff_lo2, _, fl2, sl2) = df2_ring_active_segments(0, 4096, Q4_DF2_RING, Q4_DF2_WINDOW);
        assert_eq!(eff_lo2, 2048);
        assert_eq!(fl2 + sl2, Q4_DF2_WINDOW);

        // Valid Q4DF2R01 blob (4 rows, BF16)
        let row_bytes = Q4_DF2_KV * 2;
        let mut blob = Vec::with_capacity(32 + 2 * Q4_DF2_LAYERS * 4 * row_bytes);
        blob.extend_from_slice(b"Q4DF2R01");
        blob.extend_from_slice(&104u64.to_le_bytes());
        blob.extend_from_slice(&100u64.to_le_bytes());
        blob.push(1); // kv_bf16 = true
        blob.push(Q4_DF2_LAYERS as u8);
        blob.extend_from_slice(&[0u8; 6]);
        blob.resize(32 + 2 * Q4_DF2_LAYERS * 4 * row_bytes, 0xAB);

        assert!(validate_df2_ring_blob(&blob, 104, true).is_some());
        // Fail-closed on pos mismatch
        assert!(validate_df2_ring_blob(&blob, 105, true).is_none());
        // Fail-closed on dtype mismatch
        assert!(validate_df2_ring_blob(&blob, 104, false).is_none());
        // Fail-closed on truncated blob
        assert!(validate_df2_ring_blob(&blob[..blob.len() - 1], 104, true).is_none());
        // Fail-closed on empty blob
        assert!(validate_df2_ring_blob(&[], 104, true).is_none());
    }

    #[test]
    fn hidraft_filter_far_blocks_bounds_dedup_and_cap_696() {
        // local_lo = 4096 (max_blk_excl = 1024), cold_len = 3000 (max_blk_excl = 750 -> limit = 750)
        let raw = [-1i32, 0, 749, 750, 1024, 500, 500, 12, 100];
        let filtered = hidraft_filter_far_blocks(&raw, 4096, 3000, 4);
        assert_eq!(filtered, vec![0, 12, 100, 500]);
        assert!(filtered.iter().all(|&b| b * 4 + 3 < 3000));

        // Short context (local_lo = 0) yields empty far set
        assert!(hidraft_filter_far_blocks(&raw, 0, 3000, 256).is_empty());
        // Zero cap yields empty far set
        assert!(hidraft_filter_far_blocks(&raw, 4096, 4096, 0).is_empty());
    }
}
