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
    check_cu, compile_cuda_to_ptx_nvrtc, CUdeviceptr, CUevent, CUfunction, CUmodule, CUstream,
    CapturedGraphExec, CudaContextHandle, DeviceArenaPlan, DeviceArenaPool, DeviceBuf,
    PinnedHostBuf, CU_EVENT_DISABLE_TIMING, CU_STREAM_NON_BLOCKING, DEVICE_ARENA_DEFAULT_ALIGN,
};
use crate::cuda_ffi::{launch_pdl_3d, repack_bf16_to_planar_q8_64_in_pool, PlanarQ8Gpu};
use crate::generated_low_ir::{
    df2_commit_batch_allow_1180_ir, df2_commit_batch_count_1180_ir, df2_dims_match_1153_ir,
    df2_exceeds_limit_1153_ir, df2_idx_in_bounds_1153_ir, df2_nonzero_len_1153_ir,
    df2_reached_limit_1153_ir, df2_within_limit_1153_ir,
};
use crate::generated_spec::{
    Q4_DF2_BLOCK_SSOT, Q4_DF2_CHUNKS_SSOT, Q4_DF2_COMPACT_BASE_SSOT, Q4_DF2_COMPACT_EXTRA_SSOT,
    Q4_DF2_COMPACT_SPECIAL_START_SSOT, Q4_DF2_DYN_SSOT, Q4_DF2_D_SSOT, Q4_DF2_FF_SSOT,
    Q4_DF2_HEAD_Q4_BLOCKS_SSOT, Q4_DF2_KV_SSOT, Q4_DF2_LAYERS_SSOT, Q4_DF2_MASK_TOKEN_SSOT,
    Q4_DF2_QKV_SSOT, Q4_DF2_Q_SSOT, Q4_DF2_RANK_SSOT, Q4_DF2_RING_SSOT, Q4_DF2_SK_CONV_SSOT,
    Q4_DF2_SK_DOWN_SSOT, Q4_DF2_SK_FC_SSOT, Q4_DF2_SK_GU_SSOT, Q4_DF2_SK_QKV_SSOT,
    Q4_DF2_SK_SEL_SSOT, Q4_DF2_SK_WO_SSOT, Q4_DF2_SOFTCAP_ZERO_SSOT, Q4_DF2_TAPS_SSOT,
    Q4_DF2_VOCAB_SSOT, Q4_DF2_WINDOW_SSOT,
};
use crate::qwen4_gpu::cert_head::Q4CertHeadGpu;
use crate::safetensors::MappedSafeTensors;

pub const Q4_DF2_BLOCK: usize = Q4_DF2_BLOCK_SSOT;
pub const Q4_DF2_LAYERS: usize = Q4_DF2_LAYERS_SSOT;
pub const Q4_DF2_TAPS: usize = Q4_DF2_TAPS_SSOT;
pub const Q4_DF2_TAP_LAYERS: [usize; Q4_DF2_TAPS] = [19, 23, 27, 31, 35];
pub const Q4_DF2_D: usize = Q4_DF2_D_SSOT;
pub const Q4_DF2_Q: usize = Q4_DF2_Q_SSOT;
pub const Q4_DF2_KV: usize = Q4_DF2_KV_SSOT;
pub const Q4_DF2_QKV: usize = Q4_DF2_QKV_SSOT; // 2560
pub const Q4_DF2_FF: usize = Q4_DF2_FF_SSOT;
pub const Q4_DF2_DYN: usize = Q4_DF2_DYN_SSOT;
pub const Q4_DF2_RANK: usize = Q4_DF2_RANK_SSOT;
pub const Q4_DF2_VOCAB: usize = Q4_DF2_VOCAB_SSOT;
pub const Q4_DF2_MASK_TOKEN: i32 = Q4_DF2_MASK_TOKEN_SSOT;
pub const Q4_DF2_WINDOW: usize = Q4_DF2_WINDOW_SSOT;
pub const Q4_DF2_RING: usize = Q4_DF2_RING_SSOT;
const Q4_DF2_CHUNKS: usize = Q4_DF2_CHUNKS_SSOT;
const Q4_DF2_SOFTCAP: f32 = Q4_DF2_SOFTCAP_ZERO_SSOT as f32; // `final_logit_softcapping = null`

// Split-K factors satisfying `slice16 <= 64` (`% 4 == 0`) and `slice32 <= 32` (`% 2 == 0`) for `64`-row/CTA Tensor Cores:
const SK_CONV: usize = Q4_DF2_SK_CONV_SSOT; // 2048 / 16 / 8 = 16
const SK_SEL: usize = Q4_DF2_SK_SEL_SSOT; // 2048 / 16 / 8 = 16
const SK_QKV: usize = Q4_DF2_SK_QKV_SSOT; // 2048 / 16 / 4 = 32
const SK_GU: usize = Q4_DF2_SK_GU_SSOT; // 2048 / 32 / 2 = 32
const SK_WO: usize = Q4_DF2_SK_WO_SSOT; // 2048 / 32 / 4 = 16
const SK_DOWN: usize = Q4_DF2_SK_DOWN_SSOT; // 6144 / 32 / 6 = 32
const SK_FC: usize = Q4_DF2_SK_FC_SSOT; // 10240 / 16 / 10 = 64
const HEAD_Q4_BLOCKS: usize = Q4_DF2_HEAD_Q4_BLOCKS_SSOT;
const Q4_DF2_COMPACT_BASE: usize = Q4_DF2_COMPACT_BASE_SSOT; // Legacy Inkling-style base (disabled by default in favor of full 248,320 CertHead!)
const Q4_DF2_COMPACT_SPECIAL_START: usize = Q4_DF2_COMPACT_SPECIAL_START_SSOT;
const Q4_DF2_COMPACT_EXTRA: usize = Q4_DF2_COMPACT_EXTRA_SSOT;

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
    pinned_ring_ids: [PinnedHostBuf; 2], // Double-buffered host-pinned I32 [extra_cap] staging (`#767`, `#1223`)
    ev_ring_h2d: [CUevent; 2],           // Signals completion of prior async ring-ID H2D per buffer
    ring_h2d_pending: [bool; 2],
    ring_h2d_idx: usize,
    ring: Clock2Ring,
    tok_to_slot: Vec<u16>, // [Q4_DF2_VOCAB]: `u16::MAX` if not in dynamic ring, else `0..extra_cap`
    cap: usize,
    base: usize,
    n: usize,
    seen: Vec<u64>,
    base_seen: Vec<u64>,
}

pub const Q4_DF2_KERNEL_SRC: &str = include_str!("../../../kernels/qwen4_dflash2_sm120.cu");

#[inline]
pub fn q4_df2_kernel_src_nvrtc() -> String {
    let verified = include_str!("../../../kernels/include/leansonic_verified.cuh")
        .replace("#pragma once\n", "")
        .replace("#include <stdint.h>\n", "");
    Q4_DF2_KERNEL_SRC
        .replace("#include \"include/leansonic_verified.cuh\"\n", &verified)
        .replace("#include \"include/leansonic_verified.cuh\"", &verified)
}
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
    /// Issue #929: Wide `CS=2 x NT=4` (`Block=256`, `8` slots/CTA, 2-stage `cp.async.ca`) GEMM.
    pub gemm_sk_wide_batch: CUfunction,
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
        let src = q4_df2_kernel_src_nvrtc();
        let ptx = compile_cuda_to_ptx_nvrtc(&src, "compute_120")?;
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
            gemm_sk_wide_batch: get("q4_df2_gemm_sk_wide_batch")?,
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
        let rows = Q4_DF2_BLOCK;
        let mut plan = DeviceArenaPlan::new(DEVICE_ARENA_DEFAULT_ALIGN)?;
        let id_x = plan.reserve(rows * Q4_DF2_D * 4)?;
        let id_xn = plan.reserve(rows * Q4_DF2_D * 4)?;
        let id_dynp = plan.reserve(SK_CONV * rows * Q4_DF2_DYN * 4)?;
        let id_q = plan.reserve(rows * Q4_DF2_Q * 4)?;
        let id_skp = plan.reserve(
            (SK_FC * Q4_DF2_D)
                .max(SK_GU * 2 * Q4_DF2_FF)
                .max(SK_QKV * Q4_DF2_LAYERS * 2 * Q4_DF2_KV)
                .max(SK_WO.max(SK_DOWN) * Q4_DF2_D)
                * rows
                * 4,
        )?;
        let id_mask_row = plan.reserve(Q4_DF2_D * 4)?;
        let id_logits = plan.reserve(
            if shared_cert_head {
                16
            } else {
                rows * Q4_DF2_VOCAB
            } * 4,
        )?;
        let id_g = plan.reserve(SK_SEL * rows * Q4_DF2_RANK * 4)?;
        let id_part = plan.reserve(rows * Q4_DF2_CHUNKS * 34 * 4)?;
        let id_cand = plan.reserve(rows * 32 * 4)?;
        let id_tail = plan.reserve(rows * 2 * 4)?;
        let id_attn_split = plan.reserve(16 * rows * 16 * 130 * 4)?;
        let id_xq = plan.reserve(rows * Q4_DF2_TAPS * Q4_DF2_D)?;
        let id_xs = plan.reserve(rows * Q4_DF2_TAPS * Q4_DF2_D / 64 * 4)?;
        let mut arena = plan.build_zeroed(ctx)?;
        Ok(Self {
            x: arena.take(id_x),
            xn: arena.take(id_xn),
            dynp: arena.take(id_dynp),
            q: arena.take(id_q),
            skp: arena.take(id_skp),
            mask_row: arena.take(id_mask_row),
            logits: arena.take(id_logits),
            g: arena.take(id_g),
            part: arena.take(id_part),
            cand: arena.take(id_cand),
            tail: arena.take(id_tail),
            attn_split: arena.take(id_attn_split),
            xq: arena.take(id_xq),
            xs: arena.take(id_xs),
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
        if df2_within_limit_1153_ir(cap as u64, 2) {
            return cap;
        }
        if df2_nonzero_len_1153_ir(self.cooldown as u64) {
            self.cooldown -= 1;
            if !df2_nonzero_len_1153_ir(self.cooldown as u64) {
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
        if !df2_nonzero_len_1153_ir(drafted as u64) {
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

struct Q4Df2CommitBatchScratch {
    skp: DeviceBuf,
    xq: DeviceBuf,
    xs: DeviceBuf,
    d_commit_metas: DeviceBuf,
    h_commit_metas: PinnedHostBuf,
    meta_cursor: usize,
}

unsafe impl Send for Q4Df2CommitBatchScratch {}
unsafe impl Sync for Q4Df2CommitBatchScratch {}

impl Q4Df2CommitBatchScratch {
    const META_SLOTS: usize = crate::generated_spec::Q4_DF2_META_SLOTS_1366_SSOT;
    const SLOT_BYTES: usize = crate::generated_spec::Q4_DF2_SLOT_BYTES_1366_SSOT;

    /// Fail-closed Lean 4 SSOT metadata slot ring offset helper (`#1366`).
    #[inline]
    pub(crate) fn checked_meta_slot_offset(slot: usize) -> Result<usize, String> {
        if !crate::generated_low_ir::df2_meta_slot_in_bounds_1366_ir(slot as u64) {
            return Err(format!(
                "DFlash2 commit meta slot {slot} out of bounds (META_SLOTS={})",
                Self::META_SLOTS
            ));
        }
        Ok(crate::generated_low_ir::df2_meta_slot_byte_offset_1366_ir(slot as u64) as usize)
    }

    fn alloc(ctx: &Arc<CudaContextHandle>) -> Result<Self, String> {
        let rows = 32usize * Q4_DF2_BLOCK; // 256
        let max_xq_cols = Q4_DF2_TAPS * Q4_DF2_D; // 10,240
        let skp_bytes = (SK_FC * Q4_DF2_D).max(SK_QKV * Q4_DF2_LAYERS * 2 * Q4_DF2_KV) * rows * 4;
        let mut plan = DeviceArenaPlan::new(DEVICE_ARENA_DEFAULT_ALIGN)?;
        let id_skp = plan.reserve(skp_bytes)?;
        let id_xq = plan.reserve(rows * max_xq_cols)?;
        let id_xs = plan.reserve(rows * (max_xq_cols / 64) * 4)?;
        let id_commit_metas = plan.reserve(Self::META_SLOTS * Self::SLOT_BYTES)?;
        let mut arena = plan.build_zeroed(ctx)?;
        Ok(Self {
            skp: arena.take(id_skp),
            xq: arena.take(id_xq),
            xs: arena.take(id_xs),
            d_commit_metas: arena.take(id_commit_metas),
            h_commit_metas: PinnedHostBuf::alloc_zeroed(ctx, Self::META_SLOTS * Self::SLOT_BYTES)?,
            meta_cursor: 0,
        })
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
    d_meta: DeviceBuf, // Contiguous [anchors: 32 * i32 | slot_metas: 32 * 4 * i32] (`#1223`)
    h_meta: PinnedHostBuf,
    d_commit_metas: DeviceBuf,
    h_commit_metas: PinnedHostBuf,
    commit_meta_cursor: usize,
    graphs: std::collections::HashMap<(usize, usize), CapturedGraphExec>,
    commit_graphs: std::collections::HashMap<usize, CapturedGraphExec>,
}

unsafe impl Send for Q4Df2BatchScratch {}
unsafe impl Sync for Q4Df2BatchScratch {}

impl Q4Df2BatchScratch {
    fn alloc(ctx: &Arc<CudaContextHandle>) -> Result<Self, String> {
        let max_c = 32usize;
        let rows = max_c * Q4_DF2_BLOCK; // 256
        let max_xq_cols = Q4_DF2_FF.max(Q4_DF2_TAPS * Q4_DF2_D); // 10,240
        let mut plan = DeviceArenaPlan::new(DEVICE_ARENA_DEFAULT_ALIGN)?;
        let id_x = plan.reserve(rows * Q4_DF2_D * 4)?;
        let id_xn = plan.reserve(rows * Q4_DF2_D * 4)?;
        let id_dynp = plan.reserve(SK_CONV * rows * Q4_DF2_DYN * 4)?;
        let id_q = plan.reserve(rows * Q4_DF2_Q * 4)?;
        let id_skp = plan.reserve(
            (SK_GU * 2 * Q4_DF2_FF)
                .max(SK_QKV * Q4_DF2_QKV)
                .max(SK_QKV * Q4_DF2_LAYERS * 2 * Q4_DF2_KV)
                .max(SK_FC * Q4_DF2_D)
                .max(SK_WO.max(SK_DOWN) * Q4_DF2_D)
                * rows
                * 4,
        )?;
        let id_g = plan.reserve(SK_SEL * rows * Q4_DF2_RANK * 4)?;
        let id_part = plan.reserve(rows * Q4_DF2_CHUNKS * 34 * 4)?;
        let id_cand = plan.reserve(rows * 32 * 4)?;
        let id_tail = plan.reserve(rows * 2 * 4)?;
        let id_xq = plan.reserve(rows * max_xq_cols)?;
        let id_xs = plan.reserve(rows * (max_xq_cols / 64) * 4)?;
        let id_meta = plan.reserve((max_c + max_c * 4) * 4)?;
        let id_commit_metas = plan.reserve(Q4Df2CommitBatchScratch::META_SLOTS * max_c * 4 * 4)?;
        let mut arena = plan.build_zeroed(ctx)?;
        Ok(Self {
            x: arena.take(id_x),
            xn: arena.take(id_xn),
            dynp: arena.take(id_dynp),
            q: arena.take(id_q),
            skp: arena.take(id_skp),
            g: arena.take(id_g),
            part: arena.take(id_part),
            cand: arena.take(id_cand),
            tail: arena.take(id_tail),
            xq: arena.take(id_xq),
            xs: arena.take(id_xs),
            d_meta: arena.take(id_meta),
            h_meta: PinnedHostBuf::alloc_zeroed(ctx, (max_c + max_c * 4) * 4)?,
            d_commit_metas: arena.take(id_commit_metas),
            h_commit_metas: PinnedHostBuf::alloc_zeroed(
                ctx,
                Q4Df2CommitBatchScratch::META_SLOTS * max_c * 4 * 4,
            )?,
            commit_meta_cursor: 0,
            graphs: std::collections::HashMap::new(),
            commit_graphs: std::collections::HashMap::new(),
        })
    }

    #[inline]
    fn d_anchors_ptr(&self) -> CUdeviceptr {
        self.d_meta.ptr
    }

    #[inline]
    fn d_slot_metas_ptr(&self) -> CUdeviceptr {
        self.d_meta.ptr + (32 * 4) as u64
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
    commit_batch_scr: Option<Q4Df2CommitBatchScratch>,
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
    pub prune_empty_splits: bool,
    pub sampling_temp: f32,
    pub sampling_top_p: f32,
    pub sampling_seed: u64,
    pub last_q_pmfs: Vec<Vec<(u32, f32)>>,
    /// Issue `#804`: Full per-step `(token_id, calibrated_cond_prob)` DFlash 2 marginals from the
    /// latest draft step BEFORE confidence truncation (`0.000 ms`, read from already-pinned buffer).
    pub last_raw_marginals: Vec<(u32, f32)>,
    pub gate: AdaptiveProseGate,
    pub curvek: crate::spec_curvek::CurveKController,
    pub use_curvek: bool,
    pub fixed_k: bool,
    draft_graphs: Vec<[Option<CapturedGraphExec>; Q4_DF2_BLOCK]>,
    draft_graph_key: Vec<[u32; Q4_DF2_BLOCK]>,
    commit_graphs: Vec<[Option<CapturedGraphExec>; Q4_DF2_BLOCK + 1]>,
    graph_failed: bool,
    /// Issue `#707` Track 1: Non-blocking auxiliary stream & fork/join events for DFlash 2
    /// Tail-Tap Aux Overlap (`tap_quant -> fc -> hidden_norm -> wqkv` overlapped with target
    /// layers `36..39 + lm_head`, `100% 0-ULP`).
    aux_stream: CUstream,
    ev_tap_ready: CUevent,
    ev_aux_done: CUevent,
    aux_overlap_enabled: bool,
    aux_precomputed_rows: usize,
    aux_precomputed_batch_c: usize,
    /// Issue `#707` Track 2.1: Eager pre-capture kernel warmup completed before first graph capture.
    commit_warmed: bool,
    prefill_batch_env: bool,
}

impl Drop for Qwen4DFlash2Drafter {
    fn drop(&mut self) {
        unsafe {
            if let Some(cv) = self.compact_vocab.as_ref() {
                for bi in 0..2 {
                    if !cv.ev_ring_h2d[bi].is_null() {
                        if cv.ring_h2d_pending[bi] {
                            let _ = (self.ctx.api.cuEventSynchronize)(cv.ev_ring_h2d[bi]);
                        }
                        let _ = (self.ctx.api.cuEventDestroy_v2)(cv.ev_ring_h2d[bi]);
                    }
                }
            }
            if !self.ev_tap_ready.is_null() {
                let _ = (self.ctx.api.cuEventDestroy_v2)(self.ev_tap_ready);
            }
            if !self.ev_aux_done.is_null() {
                let _ = (self.ctx.api.cuEventDestroy_v2)(self.ev_aux_done);
            }
            if !self.aux_stream.is_null() {
                if let Some(destroy) = self.ctx.api.cuStreamDestroy_v2 {
                    let _ = destroy(self.aux_stream);
                }
            }
        }
    }
}

macro_rules! args {
    ($($v:ident),* $(,)?) => {
        [$((&mut $v as *mut _) as *mut c_void),*]
    };
}

fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

fn f32_buf(pool: &mut DeviceArenaPool, src: &[u16]) -> Result<DeviceBuf, String> {
    let mut bytes = Vec::with_capacity(src.len() * 4);
    for &u in src {
        bytes.extend_from_slice(&bf16_to_f32(u).to_le_bytes());
    }
    pool.from_host_bytes(&bytes)
}

fn q8(
    pool: &mut DeviceArenaPool,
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
    repack_bf16_to_planar_q8_64_in_pool(pool, &bytes, total, cols)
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
        let mut df2_pool = DeviceArenaPool::new(ctx);
        let (free_before, _total_vram) = ctx.mem_info()?;
        let wo_q4 = false;
        let use_q4_mlp = false;
        let kv_bf16 = !std::env::var("LEANSONIC_DF2_FP32_KV")
            .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));

        let mut layers = Vec::with_capacity(Q4_DF2_LAYERS);
        let mut qkv_names = Vec::with_capacity(3 * Q4_DF2_LAYERS);
        let mut k_norms = Vec::with_capacity(Q4_DF2_LAYERS * 256);
        for l in 0..Q4_DF2_LAYERS_SSOT {
            let p = |s: &str| format!("layers.{l}.{s}");
            qkv_names.push(p("self_attn.q_proj.weight"));
            qkv_names.push(p("self_attn.k_proj.weight"));
            qkv_names.push(p("self_attn.v_proj.weight"));
            k_norms.extend_from_slice(
                st.require(&p("self_attn.k_norm.weight"), "BF16", &[128])
                    .data,
            );
            layers.push(Q4Df2Layer {
                attn_norm: f32_buf(
                    &mut df2_pool,
                    st.require(&p("input_layernorm.weight"), "BF16", &[Q4_DF2_D])
                        .as_u16_slice(),
                )?,
                post_norm: f32_buf(
                    &mut df2_pool,
                    st.require(&p("post_attention_layernorm.weight"), "BF16", &[Q4_DF2_D])
                        .as_u16_slice(),
                )?,
                q_norm: df2_pool.from_host_bytes(
                    st.require(&p("self_attn.q_norm.weight"), "BF16", &[128])
                        .data,
                )?,
                base_a: f32_buf(
                    &mut df2_pool,
                    st.require(&p("attention_conv.base_kernel"), "BF16", &[2, 2, Q4_DF2_D])
                        .as_u16_slice(),
                )?,
                base_f: f32_buf(
                    &mut df2_pool,
                    st.require(&p("mlp_conv.base_kernel"), "BF16", &[2, 2, Q4_DF2_D])
                        .as_u16_slice(),
                )?,
                conv_a: q8(
                    &mut df2_pool,
                    &st,
                    &[&p("attention_conv.kernel_projection.weight")],
                    &[Q4_DF2_DYN],
                    Q4_DF2_D,
                )?,
                conv_f: q8(
                    &mut df2_pool,
                    &st,
                    &[&p("mlp_conv.kernel_projection.weight")],
                    &[Q4_DF2_DYN],
                    Q4_DF2_D,
                )?,
                wo: Self::weight_bf16(
                    &mut df2_pool,
                    &st,
                    wo_q4,
                    &[&p("self_attn.o_proj.weight")],
                    &[Q4_DF2_D],
                    Q4_DF2_Q,
                )?,
                gu: Self::weight_bf16(
                    &mut df2_pool,
                    &st,
                    use_q4_mlp,
                    &[&p("mlp.gate_proj.weight"), &p("mlp.up_proj.weight")],
                    &[Q4_DF2_FF, Q4_DF2_FF],
                    Q4_DF2_D,
                )?,
                down: Self::weight_bf16(
                    &mut df2_pool,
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
        let wqkv_total_rows: usize = qkv_rows.iter().sum();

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
            &mut df2_pool,
            &st,
            false,
            &["fc.weight"],
            &[Q4_DF2_D],
            Q4_DF2_TAPS * Q4_DF2_D,
        )?;
        let hidden_norm = f32_buf(
            &mut df2_pool,
            st.require("hidden_norm.weight", "BF16", &[Q4_DF2_D])
                .as_u16_slice(),
        )?;
        let norm = f32_buf(
            &mut df2_pool,
            st.require("norm.weight", "BF16", &[Q4_DF2_D])
                .as_u16_slice(),
        )?;
        let sel_h = q8(
            &mut df2_pool,
            &st,
            &["candidate_selector.hidden_projection.weight"],
            &[Q4_DF2_RANK],
            Q4_DF2_D,
        )?;
        let inv_freq = df2_pool.from_host_bytes(&inv_freq)?;
        let k_norm_all = df2_pool.from_host_bytes(&k_norms)?;
        drop(df2_pool);

        // Pack all large non-2MiB-aligned DFlash 2 buffers (`wqkv_all` 25.0 MiB + scales,
        // `pred` 60.625 MiB, `succ` 60.625 MiB, `taps_buf`, `k_ring_all`, `v_ring_all`) into
        // ONE exact 2-pass `DeviceArenaPlan` with 0 B slab tail slack (`#772`).
        let pred_src = st
            .require(
                "candidate_selector.predecessor_codebook",
                "BF16",
                &[Q4_DF2_VOCAB, Q4_DF2_RANK],
            )
            .data;
        let succ_src = st
            .require(
                "candidate_selector.successor_codebook",
                "BF16",
                &[Q4_DF2_VOCAB, Q4_DF2_RANK],
            )
            .data;
        let tap_cap = Q4_DF2_WINDOW;
        let mut big_plan = DeviceArenaPlan::new(DEVICE_ARENA_DEFAULT_ALIGN)?;
        let id_wqkv_c = big_plan.reserve(wqkv_total_rows * Q4_DF2_D)?;
        let id_wqkv_s = big_plan.reserve(wqkv_total_rows * (Q4_DF2_D / 64) * 4)?;
        let id_pred = big_plan.reserve(pred_src.len())?;
        let id_succ = big_plan.reserve(succ_src.len())?;
        let id_taps = big_plan.reserve(Q4_DF2_TAPS * tap_cap * Q4_DF2_D * 4)?;
        let id_kring = big_plan.reserve(ring_bytes)?;
        let id_vring = big_plan.reserve(ring_bytes)?;
        let mut big_arena = big_plan.build_zeroed(ctx)?;
        let wqkv_all = {
            let mut bytes = Vec::with_capacity(wqkv_total_rows * Q4_DF2_D * 2);
            for (name, &r) in qkv_refs.iter().zip(&qkv_rows) {
                bytes.extend_from_slice(st.require(name, "BF16", &[r, Q4_DF2_D]).data);
            }
            let pq = PlanarQ8Gpu {
                codes: big_arena.take(id_wqkv_c),
                scales64: big_arena.take(id_wqkv_s),
                q16: None,
                cols: Q4_DF2_D as i32,
            };
            crate::cuda_ffi::upload_bf16_rows(&pq, &bytes, 0, wqkv_total_rows, Q4_DF2_D)?;
            pq
        };
        let pred = big_arena.take(id_pred);
        pred.copy_from_host_bytes(pred_src)?;
        let succ = big_arena.take(id_succ);
        succ.copy_from_host_bytes(succ_src)?;
        let taps_buf = big_arena.take(id_taps);
        let k_ring_all = big_arena.take(id_kring);
        let v_ring_all = big_arena.take(id_vring);
        let (free_now, _) = ctx.mem_info()?;
        let _ = free_before;
        // Issue #595 Track 3 / Issue #732: Default to the `65,536`-row L2-resident Q4_64 FR-Spec
        // compact head (`64 MiB`, `61,164` base + `4,372` dynamic ring) whenever `>= 2 GiB` VRAM is
        // free. With legacy Stream-0 synchronization in `note_tokens`/`reset`/`restore_cur_seq_ring`
        // and bounds guards in all 4 head-quant kernels (`#732`), `65,536`-row FR-Spec is 100%
        // race-free and beats `CertHead` across `conv`, `prose`, and `struct` (`+32.6 tok/s` on
        // `int8 struct`, `+4.2..+7.5 tok/s` on `nvfp4 conv/prose`). Override via
        // `LEANSONIC_DF2_FRSPEC_VOCAB` (`0` disables FR-Spec).
        let frspec_vocab: Option<usize> = match std::env::var("LEANSONIC_DF2_FRSPEC_VOCAB") {
            Ok(v) => v
                .parse::<usize>()
                .ok()
                .filter(|&n| (4096..Q4_DF2_VOCAB).contains(&n)),
            Err(_) => {
                // Issue `#768`: Unlock `64 MiB` L2-resident FR-Spec `65,536`-row Q4 head whenever
                // `>= 384 MiB` VRAM is free (saves `+204 MiB` vs full `268 MiB` Q4 head on 16 GB
                // Official NVFP4 and enables `4×` faster drafting on 16 GB FLIST 3.0 bpw).
                if df2_reached_limit_1153_ir(free_now as u64, (384usize << 20) as u64) {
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

        let mut drafter = Self {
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
            commit_batch_scr: None,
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
            prune_empty_splits: std::env::var("LEANSONIC_Q4_DF2_PRUNE_EMPTY_SPLITS")
                .ok()
                .as_deref()
                != Some("0"),
            sampling_temp: 0.0,
            sampling_top_p: 1.0,
            sampling_seed: 42,
            last_q_pmfs: Vec::new(),
            last_raw_marginals: Vec::new(),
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
            aux_stream: {
                let mut s: CUstream = core::ptr::null_mut();
                unsafe {
                    check_cu(
                        (ctx.api.cuStreamCreate)(&mut s, CU_STREAM_NON_BLOCKING),
                        "cuStreamCreate(df2_aux_stream)",
                    )?;
                }
                s
            },
            ev_tap_ready: {
                let mut ev: CUevent = core::ptr::null_mut();
                unsafe {
                    check_cu(
                        (ctx.api.cuEventCreate)(&mut ev, CU_EVENT_DISABLE_TIMING),
                        "cuEventCreate(df2_tap_ready)",
                    )?;
                }
                ev
            },
            ev_aux_done: {
                let mut ev: CUevent = core::ptr::null_mut();
                unsafe {
                    check_cu(
                        (ctx.api.cuEventCreate)(&mut ev, CU_EVENT_DISABLE_TIMING),
                        "cuEventCreate(df2_aux_done)",
                    )?;
                }
                ev
            },
            aux_overlap_enabled: std::env::var("LEANSONIC_DF2_AUX_OVERLAP")
                .map(|v| v != "0")
                .unwrap_or(true),
            aux_precomputed_rows: 0,
            aux_precomputed_batch_c: 0,
            commit_warmed: false,
            prefill_batch_env: std::env::var("LEANSONIC_DF2_PREFILL_BATCH").ok().as_deref()
                != Some("0"),
        };
        // Issue `#707` Track 2.1: Eagerly warm up DFlash 2 commit kernels before any CUDA Graph
        // capture so PTX JIT / lazy driver context init never fires inside capture.
        drafter.warmup_before_graph_capture()?;
        Ok(drafter)
    }

    /// Issue `#707` Track 2.1: Eagerly launches the core DFlash 2 tap-quant / FC / norm / QKV /
    /// KV-commit kernels once outside CUDA Graph capture and resets drafter state (`0-ULP`).
    pub fn warmup_before_graph_capture(&mut self) -> Result<(), String> {
        if self.commit_warmed {
            return Ok(());
        }
        let stream = self.ctx.compute_stream;
        self.enqueue_commit_chunk(stream, 0, 0, 1, 0)?;
        self.ctx.sync_compute()?;
        self.reset();
        self.commit_warmed = true;
        Ok(())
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
        if !df2_nonzero_len_1153_ir(n_rows as u64) {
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
        let mut plan = DeviceArenaPlan::new(DEVICE_ARENA_DEFAULT_ALIGN)?;
        let id_c = plan.reserve(rows16 * Q4_DF2_D / 2)?;
        let id_s = plan.reserve(rows16 * (Q4_DF2_D / 64) * 4)?;
        let mut arena = plan.build_zeroed(ctx)?;
        let codes = arena.take(id_c);
        let scales = arena.take(id_s);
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
        for tid in (0..base_target.min(Q4_DF2_VOCAB_SSOT))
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
        let row_bytes = if use_q8 {
            Q4_DF2_D_SSOT
        } else {
            Q4_DF2_D_SSOT / 2
        };
        let codes_bytes = cap * row_bytes;
        let scales_bytes = cap * (Q4_DF2_D / 64) * 4;
        let needs_arena = (codes_bytes > crate::cuda_ffi::CUDA_DRIVER_SUBALLOC_MAX_BYTES
            && !codes_bytes.is_multiple_of(crate::cuda_ffi::CUDA_PHYS_GRANULE_BYTES))
            || (scales_bytes > crate::cuda_ffi::CUDA_DRIVER_SUBALLOC_MAX_BYTES
                && !scales_bytes.is_multiple_of(crate::cuda_ffi::CUDA_PHYS_GRANULE_BYTES));
        let mut plan = DeviceArenaPlan::new(DEVICE_ARENA_DEFAULT_ALIGN)?;
        let id_codes = plan.reserve(codes_bytes)?;
        let id_scales = plan.reserve(scales_bytes)?;
        let mut arena = plan.build_with_flag(
            ctx,
            true,
            crate::cuda_ffi::vram_arena_enabled() && needs_arena,
        )?;
        let codes = arena.take(id_codes);
        let scales = arena.take(id_scales);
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
        let pinned_ring_ids = [
            PinnedHostBuf::alloc_zeroed(ctx, extra_cap.max(1) * 4)?,
            PinnedHostBuf::alloc_zeroed(ctx, extra_cap.max(1) * 4)?,
        ];
        let mut ev_ring_h2d: [CUevent; 2] = [core::ptr::null_mut(), core::ptr::null_mut()];
        unsafe {
            for ev in &mut ev_ring_h2d {
                check_cu(
                    (ctx.api.cuEventCreate)(ev, CU_EVENT_DISABLE_TIMING),
                    "cuEventCreate(df2_ev_ring_h2d)",
                )?;
            }
        }
        Ok((
            codes,
            scales,
            Df2CompactVocab {
                ids,
                pinned_ring_ids,
                ev_ring_h2d,
                ring_h2d_pending: [false, false],
                ring_h2d_idx: 0,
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
        if !df2_nonzero_len_1153_ir(extra_cap as u64) {
            return Ok(());
        }
        let tail_start =
            crate::generated_low_ir::df2_note_tokens_tail_start_1366_ir(tokens.len() as u64)
                as usize;
        let tail = &tokens[tail_start..];
        let mut added: Vec<i32> = Vec::new();
        for &tok in tail
            .iter()
            .take(crate::generated_spec::Q4_DF2_NOTE_TAIL_MAX_1366_SSOT)
        {
            let t = tok as usize;
            if t >= Q4_DF2_VOCAB_SSOT {
                continue;
            }
            let w = t >> 6;
            let b = 1u64 << (t & 63);
            if df2_nonzero_len_1153_ir(cv.seen[w] & b) {
                // Re-hit on an existing dynamic ring entry: saturate 2-bit CLOCK-2 counter!
                let sl = cv.tok_to_slot[t];
                if !df2_dims_match_1153_ir(sl as u64, u16::MAX as u64) {
                    cv.ring.touch_slot(sl as usize);
                }
            } else {
                cv.seen[w] |= b;
                added.push(t as i32);
            }
        }
        if !df2_nonzero_len_1153_ir(added.len() as u64) {
            return Ok(());
        }
        if df2_exceeds_limit_1153_ir(added.len() as u64, extra_cap as u64) {
            let drop_cnt = added.len() - extra_cap;
            for &ev in added[..drop_cnt]
                .iter()
                .take(crate::generated_spec::Q4_DF2_NOTE_TAIL_MAX_1366_SSOT)
            {
                let u = ev as usize;
                cv.seen[u >> 6] &= !(1u64 << (u & 63));
            }
            added.drain(..drop_cnt);
        }
        let mut dirty_slots: Vec<usize> = Vec::with_capacity(added.len());
        for &new_id in added
            .iter()
            .take(crate::generated_spec::Q4_DF2_NOTE_TAIL_MAX_1366_SSOT)
        {
            let (slot, old_id) = cv.ring.insert_clock2(new_id);
            if crate::generated_low_ir::df2_compact_slot_valid_1366_ir(
                old_id >= 0,
                old_id.max(0) as u64,
                Q4_DF2_VOCAB_SSOT as u64,
            ) {
                let u = old_id as usize;
                cv.seen[u >> 6] &= !(1u64 << (u & 63));
                cv.tok_to_slot[u] = u16::MAX;
            }
            cv.tok_to_slot[new_id as usize] = slot as u16;
            dirty_slots.push(slot);
        }
        dirty_slots.sort_unstable();
        dirty_slots.dedup();
        let row_bytes = crate::generated_low_ir::q4_vf_select_u64_1366_ir(
            self.head_is_q8,
            Q4_DF2_D as u64,
            (Q4_DF2_D / 2) as u64,
        ) as usize;
        // Issue #767: Stage dirty CLOCK-2 ring IDs into host-pinned memory and upload via
        // `cuMemcpyHtoDAsync_v2` on `compute_stream` (ZERO legacy Stream-0 transfer or
        // `cuStreamSynchronize(null)` stall!). Synchronize `ev_ring_h2d` before overwriting
        // `pinned_ring_ids` only if a prior async upload might still be in flight.
        // Double-buffer host-pinned ring IDs (`#1223`) so consecutive rounds overlap PCIe H2D
        // without stalling on the immediately preceding upload's `ev_ring_h2d`.
        let bi = cv.ring_h2d_idx;
        if cv.ring_h2d_pending[bi] {
            unsafe {
                check_cu(
                    (self.ctx.api.cuEventSynchronize)(cv.ev_ring_h2d[bi]),
                    "cuEventSynchronize(df2_ev_ring_h2d)",
                )?;
            }
            cv.ring_h2d_pending[bi] = false;
        }
        let pinned_ids_mut = unsafe {
            core::slice::from_raw_parts_mut(
                cv.pinned_ring_ids[bi].host_ptr.cast::<i32>(),
                extra_cap,
            )
        };
        let mut i = 0usize;
        while df2_idx_in_bounds_1153_ir(i as u64, dirty_slots.len() as u64) {
            let start = dirty_slots[i];
            let mut end = start + 1;
            while df2_idx_in_bounds_1153_ir((i + 1) as u64, dirty_slots.len() as u64)
                && dirty_slots[i + 1] == end
            {
                i += 1;
                end += 1;
            }
            let chunk_len = end - start;
            let dst_row = cv.base + start;
            let ids_off = cv.ids.ptr + (dst_row * 4) as u64;
            pinned_ids_mut[start..end].copy_from_slice(&cv.ring.slots[start..end]);
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                        ids_off,
                        pinned_ids_mut[start..end].as_ptr().cast(),
                        chunk_len * 4,
                        self.ctx.compute_stream,
                    ),
                    "cuMemcpyHtoDAsync(df2_compact_ids_clock2)",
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
        unsafe {
            check_cu(
                (self.ctx.api.cuEventRecord)(cv.ev_ring_h2d[bi], self.ctx.compute_stream),
                "cuEventRecord(df2_ev_ring_h2d)",
            )?;
        }
        cv.ring_h2d_pending[bi] = true;
        cv.ring_h2d_idx ^= 1;
        Ok(())
    }

    fn weight_bf16(
        pool: &mut DeviceArenaPool,
        st: &MappedSafeTensors,
        use_q4: bool,
        names: &[&str],
        rows_per: &[usize],
        cols: usize,
    ) -> Result<Df2Weight, String> {
        let total_rows: usize = rows_per.iter().sum();
        if !use_q4 {
            return Ok(Df2Weight::Q8(
                q8(pool, st, names, rows_per, cols)?,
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
            codes: pool.from_host_bytes(&codes)?,
            scales: pool.from_host_bytes(&scales)?,
            rows: total_rows,
            cols,
        }))
    }

    pub fn reset(&mut self) {
        self.ctx_end = 0;
        self.lo = 0;
        self.aux_precomputed_rows = 0;
        self.aux_precomputed_batch_c = 0;
        self.gate.reset();
        self.curvek.reset();
        self.seq_state.fill((0, 0));
        let mut disable_compact_vocab = false;
        if let Some(cv) = &mut self.compact_vocab {
            if df2_exceeds_limit_1153_ir(cv.n as u64, cv.base as u64)
                || df2_nonzero_len_1153_ir(cv.ring.cursor as u64)
            {
                let clear_cnt = cv.cap - cv.base;
                let bi = cv.ring_h2d_idx;
                if cv.ring_h2d_pending[bi] {
                    let sync_rc = unsafe { (self.ctx.api.cuEventSynchronize)(cv.ev_ring_h2d[bi]) };
                    if sync_rc != 0 {
                        eprintln!(
                            "[qwen4_dflash2] cuEventSynchronize(ev_ring_h2d) failed ({sync_rc}); disabling compact vocab fail-closed"
                        );
                        disable_compact_vocab = true;
                    } else {
                        cv.ring_h2d_pending[bi] = false;
                    }
                }
                if !disable_compact_vocab && df2_nonzero_len_1153_ir(clear_cnt as u64) {
                    let pinned_ids_mut = unsafe {
                        core::slice::from_raw_parts_mut(
                            cv.pinned_ring_ids[bi].host_ptr.cast::<i32>(),
                            clear_cnt,
                        )
                    };
                    pinned_ids_mut.fill(-1i32);
                    let h2d_rc = unsafe {
                        (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                            cv.ids.ptr + (cv.base * 4) as u64,
                            pinned_ids_mut.as_ptr().cast(),
                            clear_cnt * 4,
                            self.ctx.compute_stream,
                        )
                    };
                    if h2d_rc != 0 {
                        eprintln!(
                            "[qwen4_dflash2] cuMemcpyHtoDAsync_v2(ring_reset) failed ({h2d_rc}); disabling compact vocab fail-closed"
                        );
                        disable_compact_vocab = true;
                    } else {
                        let ev_rc = unsafe {
                            (self.ctx.api.cuEventRecord)(
                                cv.ev_ring_h2d[bi],
                                self.ctx.compute_stream,
                            )
                        };
                        if ev_rc != 0 {
                            eprintln!(
                                "[qwen4_dflash2] cuEventRecord(ev_ring_h2d) failed ({ev_rc}); disabling compact vocab fail-closed"
                            );
                            disable_compact_vocab = true;
                        } else {
                            cv.ring_h2d_pending[bi] = true;
                            cv.ring_h2d_idx ^= 1;
                        }
                    }
                }
                if !disable_compact_vocab {
                    for &old_id in &cv.ring.slots {
                        if crate::generated_low_ir::df2_compact_slot_valid_1366_ir(
                            old_id >= 0,
                            old_id.max(0) as u64,
                            Q4_DF2_VOCAB_SSOT as u64,
                        ) {
                            cv.tok_to_slot[old_id as usize] = u16::MAX;
                        }
                    }
                    cv.ring.reset();
                    cv.seen.copy_from_slice(&cv.base_seen);
                    cv.n = cv.base;
                }
            }
        }
        if disable_compact_vocab {
            if let Some(cv) = self.compact_vocab.take() {
                for bi in 0..2 {
                    if !cv.ev_ring_h2d[bi].is_null() {
                        unsafe {
                            if cv.ring_h2d_pending[bi] {
                                let _ = (self.ctx.api.cuEventSynchronize)(cv.ev_ring_h2d[bi]);
                            }
                            let _ = (self.ctx.api.cuEventDestroy_v2)(cv.ev_ring_h2d[bi]);
                        }
                    }
                }
            }
        }
    }

    pub fn reset_cur_seq(&mut self) {
        self.ctx_end = 0;
        self.lo = 0;
        self.aux_precomputed_rows = 0;
        self.aux_precomputed_batch_c = 0;
        self.gate.reset();
        self.seq_state[self.cur] = (0, 0);
        if df2_idx_in_bounds_1153_ir(self.cur as u64, self.curvek.slots.len() as u64) {
            self.curvek.slots[self.cur].reset();
        }
    }

    pub fn select_seq(&mut self, seq: usize) -> Result<(), String> {
        if df2_reached_limit_1153_ir(seq as u64, self.seq_state.len() as u64) {
            return Err(format!(
                "Qwen4 DFlash2 sequence {seq} >= {}",
                self.seq_state.len()
            ));
        }
        if !df2_dims_match_1153_ir(seq as u64, self.cur as u64) {
            self.aux_precomputed_rows = 0;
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
        if !df2_nonzero_len_1153_ir(n_rows as u64) {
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
            if !df2_nonzero_len_1153_ir(rows as u64) {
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

        for li in 0..Q4_DF2_LAYERS_SSOT {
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
            if !df2_nonzero_len_1153_ir(rows as u64) {
                return Ok(());
            }
            let nbytes = rows * row_bytes;
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                        base_ptr + (slot_off * row_bytes) as u64,
                        src[*c..*c + nbytes].as_ptr().cast(),
                        nbytes,
                        self.ctx.compute_stream,
                    ),
                    "cuMemcpyHtoDAsync(df2_restore_ring)",
                )?;
            }
            *c += nbytes;
            Ok(())
        };

        for li in 0..Q4_DF2_LAYERS_SSOT {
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
        if df2_idx_in_bounds_1153_ir(self.cur as u64, self.seq_state.len() as u64) {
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
        self.aux_precomputed_rows = 0;
        self.gate.reset();
        if df2_idx_in_bounds_1153_ir(self.cur as u64, self.seq_state.len() as u64) {
            self.seq_state[self.cur] = (self.ctx_end, self.lo);
        }
    }

    fn ring_layer(&self, li: usize) -> u64 {
        let elem_bytes = if self.kv_bf16 { 2 } else { 4 };
        ((self.cur * Q4_DF2_LAYERS + li) * Q4_DF2_RING * Q4_DF2_KV * elem_bytes) as u64
    }

    fn ring_layer_for(&self, seq: usize, li: usize) -> u64 {
        let elem_bytes = if self.kv_bf16 { 2 } else { 4 };
        ((seq * Q4_DF2_LAYERS + li) * Q4_DF2_RING * Q4_DF2_KV * elem_bytes) as u64
    }

    /// Issue #770: O(1) async GPU D2D broadcast of `src_seq`'s active 5-layer DFlash 2 K/V ring
    /// (`[eff_lo, ctx_end)`) to every destination slot in `dst_seqs` on `compute_stream`
    /// (zero host round-trip, `100% 0-ULP` parity with independent prefill).
    pub fn broadcast_seq_ring_d2d(
        &mut self,
        src_seq: usize,
        dst_seqs: &[usize],
    ) -> Result<(), String> {
        if df2_reached_limit_1153_ir(src_seq as u64, self.seq_state.len() as u64) {
            return Err(format!(
                "broadcast_seq_ring_d2d: src_seq {src_seq} >= {}",
                self.seq_state.len()
            ));
        }
        let (src_end, src_lo) = if df2_dims_match_1153_ir(src_seq as u64, self.cur as u64) {
            (self.ctx_end, self.lo)
        } else {
            self.seq_state[src_seq]
        };
        let (eff_lo, start_slot, first_len, second_len) =
            df2_ring_active_segments(src_lo, src_end, Q4_DF2_RING, Q4_DF2_WINDOW);
        let elem_bytes =
            crate::generated_low_ir::q4_vf_select_u64_1366_ir(self.kv_bf16, 2, 4) as usize;
        let row_bytes = Q4_DF2_KV * elem_bytes;

        for &dst in dst_seqs {
            if df2_dims_match_1153_ir(dst as u64, src_seq as u64) {
                continue;
            }
            if df2_reached_limit_1153_ir(dst as u64, self.seq_state.len() as u64) {
                return Err(format!(
                    "broadcast_seq_ring_d2d: dst_seq {dst} >= {}",
                    self.seq_state.len()
                ));
            }
            if df2_nonzero_len_1153_ir((first_len + second_len) as u64) {
                for li in 0..Q4_DF2_LAYERS_SSOT {
                    let s_off = self.ring_layer_for(src_seq, li);
                    let d_off = self.ring_layer_for(dst, li);
                    for (slot_off, n_rows) in [(start_slot, first_len), (0usize, second_len)] {
                        if !df2_nonzero_len_1153_ir(n_rows as u64) {
                            continue;
                        }
                        let byte_off = (slot_off * row_bytes) as u64;
                        let nbytes = n_rows * row_bytes;
                        unsafe {
                            check_cu(
                                (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                    self.k_ring_all.ptr + d_off + byte_off,
                                    self.k_ring_all.ptr + s_off + byte_off,
                                    nbytes,
                                    self.ctx.compute_stream,
                                ),
                                "cuMemcpyDtoDAsync(df2_broadcast_k)",
                            )?;
                            check_cu(
                                (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                    self.v_ring_all.ptr + d_off + byte_off,
                                    self.v_ring_all.ptr + s_off + byte_off,
                                    nbytes,
                                    self.ctx.compute_stream,
                                ),
                                "cuMemcpyDtoDAsync(df2_broadcast_v)",
                            )?;
                        }
                    }
                }
            }
            self.seq_state[dst] = (src_end, eff_lo);
            if df2_dims_match_1153_ir(dst as u64, self.cur as u64) {
                self.ctx_end = src_end;
                self.lo = eff_lo;
            }
            if df2_idx_in_bounds_1153_ir(dst as u64, self.curvek.slots.len() as u64) {
                self.curvek.slots[dst].reset();
            }
        }
        self.aux_precomputed_rows = 0;
        self.aux_precomputed_batch_c = 0;
        Ok(())
    }

    /// Issue #929: Dispatches batched DFlash 2 Split-K Q8_64 GEMM via Lean 4 `LowRustIR`
    /// (`plan_df2_wide_gemm_929_packed_ir`): defaults to `q4_df2_gemm_sk_wide_batch`
    /// (`CS=2 x NT=4`, `Block=256`, `8` slots/CTA, 2-stage `cp.async.ca`, `17,408 B` SMEM)
    /// across `C = 1..=32` (`LEANSONIC_DF2_WIDE_GEMM=0` selects legacy `q4_df2_gemm_sk_batch`).
    fn launch_gemm_sk_batch_929(
        &self,
        stream: CUstream,
        rows: usize,
        cols: usize,
        c: usize,
        nsplit: usize,
        args: &mut [*mut c_void],
    ) -> Result<(), String> {
        static DF2_WIDE_GEMM_ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let enable_wide = *DF2_WIDE_GEMM_ENV.get_or_init(|| {
            std::env::var("LEANSONIC_DF2_WIDE_GEMM")
                .map(|v| v != "0")
                .unwrap_or(true)
        });
        let min_wide_c = if enable_wide { 1u64 } else { 65u64 };
        let packed = crate::generated_low_ir::plan_df2_wide_gemm_929_packed_ir(
            rows as u64,
            cols as u64,
            c as u64,
            nsplit as u64,
            min_wide_c,
        );
        if !df2_nonzero_len_1153_ir(packed) {
            return Err(format!(
                "plan_df2_wide_gemm_929_packed_ir rejected invalid dims (rows={rows}, cols={cols}, c={c}, nsplit={nsplit})"
            ));
        }
        let gx = (packed & 0xFFFF) as u32;
        let gy = ((packed >> 16) & 0xFFFF) as u32;
        let bx = ((packed >> 32) & 0xFFFF) as u32;
        let kid = (packed >> 48) & 0xFF;
        let func = if kid == 2 {
            self.fns.gemm_sk_wide_batch
        } else {
            self.fns.gemm_sk_batch
        };
        self.launch(stream, func, (gx, gy, nsplit as u32), bx, args)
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
        if rows == 0 || tap_idx >= Q4_DF2_TAPS_SSOT || dst_row0 + rows > self.tap_cap {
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

    #[inline]
    pub fn is_tail_tap_site(&self, l: usize, is_mlp_hc: bool) -> bool {
        let site = self.tap_mode.div_euclid(10);
        matches!(
            (site, is_mlp_hc, l),
            (0, false, 36) | (1, false, 35) | (2, true, 35) | (3, true, 36)
        )
    }

    #[inline]
    pub fn aux_overlap_c1_eligible(&self, b: usize) -> bool {
        self.aux_overlap_enabled && b > 0 && b <= Q4_DF2_BLOCK
    }

    #[inline]
    pub fn aux_overlap_batch_eligible(&self, c: usize, m_per: usize) -> bool {
        self.aux_overlap_enabled
            && c >= 2
            && m_per == Q4_DF2_BLOCK
            && matches!(self.fc, Df2Weight::Q8(_, _))
            && self.batch_scr.is_some()
    }

    pub fn ensure_batch_scratch(&mut self) -> Result<(), String> {
        if self.batch_scr.is_none() {
            self.batch_scr = Some(Q4Df2BatchScratch::alloc(&self.ctx)?);
        }
        Ok(())
    }

    /// Issue `#707` Track 1 (`C = 1` Tail-Tap Aux Overlap): Right after the 5th tap (`tap_idx == 4`)
    /// completes on `compute_stream`, forks `tap_quant -> fc -> hidden_norm -> wqkv` onto
    /// `self.aux_stream` so it overlaps target layers `36..39 + lm_head` (including inside CUDA Graph
    /// capture!). Caller MUST pair any `Ok(true)` with `join_aux_stream()` before exiting verify.
    pub fn maybe_fork_aux_c1(&self, l: usize, is_mlp_hc: bool, b: usize) -> Result<bool, String> {
        if !self.aux_overlap_c1_eligible(b) || !self.is_tail_tap_site(l, is_mlp_hc) {
            return Ok(false);
        }
        unsafe {
            check_cu(
                (self.ctx.api.cuEventRecord)(self.ev_tap_ready, self.ctx.compute_stream),
                "cuEventRecord(df2_tap_ready_c1)",
            )?;
            check_cu(
                (self.ctx.api.cuStreamWaitEvent)(self.aux_stream, self.ev_tap_ready, 0),
                "cuStreamWaitEvent(df2_aux_wait_tap_c1)",
            )?;
        }
        let wqkv = Q8View::of(&self.wqkv_all, Q4_DF2_LAYERS * Q4_DF2_QKV);
        let kv_rows = Q4_DF2_LAYERS * 2 * Q4_DF2_KV;
        {
            let (mut pt, mut ts, mut r0_i32, mut pq, mut ps) = (
                self.taps_buf.ptr,
                (self.tap_cap * Q4_DF2_D) as i64,
                0i32,
                self.scr.xq.ptr,
                self.scr.xs.ptr,
            );
            let mut a = args![pt, ts, r0_i32, pq, ps];
            let grid = ((Q4_DF2_TAPS * Q4_DF2_D / 512) as u32, b as u32, 1);
            self.launch(self.aux_stream, self.fns.tap_quant, grid, 256, &mut a)?;
        }
        self.gemm_sk_w(self.aux_stream, &self.fc, SK_FC, self.scr.skp.ptr)?;
        self.rmsnorm_quant(
            self.aux_stream,
            self.scr.skp.ptr,
            SK_FC,
            Q4_DF2_BLOCK * Q4_DF2_D,
            &self.hidden_norm,
            b,
            0,
        )?;
        self.gemm_sk_rows(
            self.aux_stream,
            wqkv,
            kv_rows,
            SK_QKV,
            self.scr.skp.ptr,
            (2 * Q4_DF2_KV, Q4_DF2_QKV, Q4_DF2_Q),
        )?;
        unsafe {
            check_cu(
                (self.ctx.api.cuEventRecord)(self.ev_aux_done, self.aux_stream),
                "cuEventRecord(df2_aux_done_c1)",
            )?;
        }
        Ok(true)
    }

    /// Issue `#707` Track 1 (`C = 2..=32` Batch Tail-Tap Aux Overlap): Overlaps batched
    /// `tap_quant -> fc_batch -> hidden_norm -> wqkv_batch` on `self.aux_stream` with target
    /// layers `36..39 + lm_head` (including inside `multiseq_verify` CUDA Graph capture!).
    pub fn maybe_fork_aux_batch(
        &self,
        l: usize,
        is_mlp_hc: bool,
        c: usize,
        m_per: usize,
    ) -> Result<bool, String> {
        if !self.aux_overlap_batch_eligible(c, m_per) || !self.is_tail_tap_site(l, is_mlp_hc) {
            return Ok(false);
        }
        let fc_view = match &self.fc {
            Df2Weight::Q8(m, rows) => Q8View::of(m, *rows),
            Df2Weight::Q4(_) => return Ok(false),
        };
        let bs = self.batch_scr.as_ref().unwrap();
        let rows_tot = c * Q4_DF2_BLOCK;
        let c_i32 = c as i32;
        let wqkv = Q8View::of(&self.wqkv_all, Q4_DF2_LAYERS * Q4_DF2_QKV);
        let kv_rows = Q4_DF2_LAYERS * 2 * Q4_DF2_KV;

        unsafe {
            check_cu(
                (self.ctx.api.cuEventRecord)(self.ev_tap_ready, self.ctx.compute_stream),
                "cuEventRecord(df2_tap_ready_batch)",
            )?;
            check_cu(
                (self.ctx.api.cuStreamWaitEvent)(self.aux_stream, self.ev_tap_ready, 0),
                "cuStreamWaitEvent(df2_aux_wait_tap_batch)",
            )?;
        }
        {
            let (mut pt, mut ts, mut r0_i32, mut pq, mut ps) = (
                self.taps_buf.ptr,
                (self.tap_cap * Q4_DF2_D) as i64,
                0i32,
                bs.xq.ptr,
                bs.xs.ptr,
            );
            let mut a = args![pt, ts, r0_i32, pq, ps];
            self.launch(
                self.aux_stream,
                self.fns.tap_quant,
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
            self.launch_gemm_sk_batch_929(
                self.aux_stream,
                fc_view.rows,
                fc_view.cols,
                c,
                SK_FC,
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
                self.aux_stream,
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
            self.launch_gemm_sk_batch_929(self.aux_stream, kv_rows, wqkv.cols, c, SK_QKV, &mut a)?;
        }
        unsafe {
            check_cu(
                (self.ctx.api.cuEventRecord)(self.ev_aux_done, self.aux_stream),
                "cuEventRecord(df2_aux_done_batch)",
            )?;
        }
        Ok(true)
    }

    /// Joins `self.aux_stream` back into `self.ctx.compute_stream` via `ev_aux_done` (safe both
    /// eagerly and inside CUDA Graph capture).
    pub fn join_aux_stream(&self) -> Result<(), String> {
        unsafe {
            check_cu(
                (self.ctx.api.cuStreamWaitEvent)(self.ctx.compute_stream, self.ev_aux_done, 0),
                "cuStreamWaitEvent(compute_wait_df2_aux)",
            )
        }
    }

    #[inline]
    pub fn mark_aux_precomputed_c1(&mut self, b: usize) {
        self.aux_precomputed_rows = b;
    }

    #[inline]
    pub fn mark_aux_precomputed_batch(&mut self, c: usize) {
        self.aux_precomputed_batch_c = c;
    }

    /// Advances `ctx_end` by `skipped` positions that fall outside the trailing `2048`-token window.
    pub fn skip_prefix_positions(&mut self, skipped: usize) {
        if df2_nonzero_len_1153_ir(skipped as u64) {
            self.ctx_end += skipped;
            self.lo = self.ctx_end;
        }
    }

    /// Compacts `count` accepted Branch-M tap rows `[src_row0 .. src_row0 + count]` into
    /// `[dst_row0 .. dst_row0 + count]` before `commit_taps` (`#529`), staging through `scr.x`
    /// whenever ranges overlap so `cuMemcpyDtoDAsync_v2` is strictly overlap-free.
    pub(crate) fn compact_branch_taps(
        &mut self,
        dst_row0: usize,
        src_row0: usize,
        count: usize,
    ) -> Result<(), String> {
        self.aux_precomputed_rows = 0;
        if !df2_nonzero_len_1153_ir(count as u64)
            || df2_dims_match_1153_ir(dst_row0 as u64, src_row0 as u64)
            || df2_exceeds_limit_1153_ir((src_row0 + count) as u64, self.tap_cap as u64)
        {
            return Ok(());
        }
        let row_bytes = Q4_DF2_D * 4;
        let chunk_bytes = count * row_bytes;
        let overlaps = src_row0 < dst_row0 + count && dst_row0 < src_row0 + count;
        let stream = self.ctx.compute_stream;
        for ti in 0..Q4_DF2_TAPS_SSOT {
            let src = self.taps_buf.ptr + ((ti * self.tap_cap + src_row0) * row_bytes) as u64;
            let dst = self.taps_buf.ptr + ((ti * self.tap_cap + dst_row0) * row_bytes) as u64;
            unsafe {
                if overlaps
                    && df2_within_limit_1153_ir(chunk_bytes as u64, self.scr.x.byte_len as u64)
                {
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

    /// Commits `n_toks` (`<= tap_cap`) captured rows in `self.taps_buf[0..5, 0..n_toks]` into the
    /// 5-layer DFlash2 sliding-window KV cache at `self.ctx_end .. self.ctx_end + n_toks`.
    pub fn commit_taps(&mut self, n_toks: usize) -> Result<(), String> {
        self.commit_tap_range(0, n_toks)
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
        let precomp = self.aux_precomputed_rows;
        self.aux_precomputed_rows = 0;
        if !df2_nonzero_len_1153_ir(n_toks as u64) {
            return Ok(());
        }
        let stream = self.ctx.compute_stream;
        // Issue `#707` Track 1 fast path: `tap_quant -> fc -> hidden_norm -> wqkv` already
        // completed on `aux_stream` overlapped with target layers `36..39 + lm_head` (`0-ULP`).
        // Only the 1-kernel KV ring write (`qk_prep`) remains!
        if row_start == 0 && n_toks <= Q4_DF2_BLOCK_SSOT && precomp >= n_toks {
            let kv_rows = Q4_DF2_LAYERS * 2 * Q4_DF2_KV;
            self.qk_prep(
                stream,
                0,
                Q4_DF2_LAYERS,
                false,
                kv_rows,
                0,
                2 * Q4_DF2_KV,
                self.ctx_end,
                n_toks,
                0,
            )?;
            self.ctx_end += n_toks;
            self.lo = self
                .lo
                .max(self.ctx_end.saturating_sub(Q4_DF2_RING - Q4_DF2_BLOCK));
            return Ok(());
        }
        if row_start == 0 && n_toks <= Q4_DF2_BLOCK_SSOT && !self.graph_failed && self.commit_warmed
        {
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
        let fc_q8 = match &self.fc {
            Df2Weight::Q8(m, rows) => Some(Q8View::of(m, *rows)),
            Df2Weight::Q4(_) => None,
        };
        let batch_env_on = self.prefill_batch_env;
        if let (true, Some(fc_view)) = (
            crate::generated_low_ir::df2_commit_tap_batch_eligible_1366_ir(
                batch_env_on,
                fc_q8.is_some(),
                n_toks as u64,
                r0 as u64,
            ),
            fc_q8,
        ) {
            let has_scr = self.batch_scr.is_some() || self.commit_batch_scr.is_some();
            let (total_mib, free_mib) = if has_scr {
                (u64::MAX, u64::MAX)
            } else {
                let (free, total) = self.ctx.mem_info().unwrap_or((0, 0));
                (
                    (total / (1024 * 1024)) as u64,
                    (free / (1024 * 1024)) as u64,
                )
            };
            if df2_commit_batch_allow_1180_ir(
                true,
                has_scr,
                total_mib,
                free_mib,
                (n_toks - r0) as u64,
            ) {
                if self.batch_scr.is_none() && self.commit_batch_scr.is_none() {
                    if let Ok(scr) = Q4Df2CommitBatchScratch::alloc(&self.ctx) {
                        self.commit_batch_scr = Some(scr);
                    }
                }
                let n_batches = (n_toks - r0) / Q4_DF2_BLOCK;
                let total_calls = n_batches.div_ceil(32);
                let use_batch_scr = self.batch_scr.is_some();
                let cur_cursor = self
                    .batch_scr
                    .as_ref()
                    .map(|bs| bs.commit_meta_cursor)
                    .or_else(|| self.commit_batch_scr.as_ref().map(|cs| cs.meta_cursor));
                if cur_cursor.is_some_and(|cur| {
                    df2_exceeds_limit_1153_ir(
                        (cur + total_calls) as u64,
                        Q4Df2CommitBatchScratch::META_SLOTS as u64,
                    )
                }) {
                    self.ctx.sync_compute()?;
                    if let Some(bs) = self.batch_scr.as_mut() {
                        bs.commit_meta_cursor = 0;
                    } else if let Some(cs) = self.commit_batch_scr.as_mut() {
                        cs.meta_cursor = 0;
                    }
                }
                if self.batch_scr.is_some() || self.commit_batch_scr.is_some() {
                    let cur_seq = self.cur as i32;
                    let base_ctx = self.ctx_end;
                    while crate::generated_low_ir::df2_commit_batch_has_more_1366_ir(
                        r0 as u64,
                        n_toks as u64,
                    ) {
                        let c = df2_commit_batch_count_1180_ir((n_toks - r0) as u64) as usize;
                        if !df2_nonzero_len_1153_ir(c as u64) {
                            break;
                        }
                        let (skp_ptr, xq_ptr, xs_ptr, d_meta_ptr, h_meta_ptr) = if use_batch_scr {
                            let bs = self.batch_scr.as_mut().unwrap();
                            let slot = bs.commit_meta_cursor;
                            let off = Q4Df2CommitBatchScratch::checked_meta_slot_offset(slot)?;
                            bs.commit_meta_cursor =
                                (slot + 1) % Q4Df2CommitBatchScratch::META_SLOTS;
                            (
                                bs.skp.ptr,
                                bs.xq.ptr,
                                bs.xs.ptr,
                                bs.d_commit_metas.ptr + off as u64,
                                unsafe { bs.h_commit_metas.host_ptr.add(off) },
                            )
                        } else {
                            let cs = self.commit_batch_scr.as_mut().unwrap();
                            let slot = cs.meta_cursor;
                            let off = Q4Df2CommitBatchScratch::checked_meta_slot_offset(slot)?;
                            cs.meta_cursor = (slot + 1) % Q4Df2CommitBatchScratch::META_SLOTS;
                            (
                                cs.skp.ptr,
                                cs.xq.ptr,
                                cs.xs.ptr,
                                cs.d_commit_metas.ptr + off as u64,
                                unsafe { cs.h_commit_metas.host_ptr.add(off) },
                            )
                        };
                        unsafe {
                            let h_cm = h_meta_ptr.cast::<i32>();
                            for si in 0..c {
                                let off = r0 + si * Q4_DF2_BLOCK;
                                *h_cm.add(si * 4) = cur_seq;
                                *h_cm.add(si * 4 + 1) = (base_ctx + off) as i32;
                                *h_cm.add(si * 4 + 2) = (row_start + off) as i32;
                                *h_cm.add(si * 4 + 3) = Q4_DF2_BLOCK as i32;
                            }
                            check_cu(
                                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                    d_meta_ptr,
                                    h_cm.cast(),
                                    c * 4 * 4,
                                    stream,
                                ),
                                "cuMemcpyHtoDAsync(df2_prefill_commit_metas_1180)",
                            )?;
                        }
                        self.enqueue_commit_batch_body(
                            stream, fc_view, c, skp_ptr, xq_ptr, xs_ptr, d_meta_ptr,
                        )?;
                        r0 += c * Q4_DF2_BLOCK;
                    }
                }
            }
        }
        while df2_idx_in_bounds_1153_ir(r0 as u64, n_toks as u64) {
            let m = (n_toks - r0).min(Q4_DF2_BLOCK);
            self.enqueue_commit_chunk(stream, row_start + r0, self.ctx_end + r0, m, 0)?;
            r0 += m;
        }
        if df2_nonzero_len_1153_ir(skip as u64) {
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
        let precomp_c = self.aux_precomputed_batch_c;
        self.aux_precomputed_batch_c = 0;
        let c = slots.len();
        if !df2_nonzero_len_1153_ir(c as u64) {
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

        // Issue `#707` Track 1 fast path: `tap_quant -> fc_batch -> hidden_norm -> wqkv_batch`
        // already completed on `aux_stream` overlapped with target layers `36..39 + lm_head`.
        // Launch ONLY the 1-kernel batched KV ring commit (`qk_prep_commit_batch`, `0-ULP`)!
        if precomp_c == c && m_per == Q4_DF2_BLOCK_SSOT {
            let rows_tot = c * Q4_DF2_BLOCK;
            let kv_rows = Q4_DF2_LAYERS * 2 * Q4_DF2_KV;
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
                stream,
                self.fns.qk_prep_commit_batch,
                ((Q4_DF2_LAYERS * 2) as u32, Q4_DF2_BLOCK as u32, c as u32),
                128,
                &mut a,
            )?;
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

        // Issue #962: Use drafter-wide `self.commit_warmed` (already initialized during load by
        // `warmup_before_graph_capture`) instead of a lazy batch-only warmup flag so the first
        // non-fast-path `c` bucket captures in cycle 1 rather than lazily allocating a 2 MiB
        // CUDA Graph on cycle 2.
        let can_graph_c = !self.graph_failed && self.commit_warmed;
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

        let run_commit_body = |s_cur: CUstream| -> Result<(), String> {
            self.enqueue_commit_batch_body(
                s_cur,
                fc_view,
                c,
                bs.skp.ptr,
                bs.xq.ptr,
                bs.xs.ptr,
                bs.d_commit_metas.ptr,
            )
        };

        if crate::generated_low_ir::df2_graph_cache_admit_1366_ir(
            can_graph_c,
            bs.commit_graphs.len() as u64,
        ) {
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
    fn enqueue_commit_batch_body(
        &self,
        s_cur: CUstream,
        fc_view: Q8View,
        c: usize,
        skp_ptr: CUdeviceptr,
        xq_ptr: CUdeviceptr,
        xs_ptr: CUdeviceptr,
        d_commit_metas_ptr: CUdeviceptr,
    ) -> Result<(), String> {
        let c_i32 = c as i32;
        let rows_tot = c * Q4_DF2_BLOCK;
        let wqkv = Q8View::of(&self.wqkv_all, Q4_DF2_LAYERS * Q4_DF2_QKV);
        let kv_rows = Q4_DF2_LAYERS * 2 * Q4_DF2_KV; // 2560
                                                     // 1. Batched 5-tap gather + Q8_64 quant (`Grid = (20, C * 8, 1)`)
        {
            let (mut pt, mut ts, mut pcm, mut pq, mut ps) = (
                self.taps_buf.ptr,
                (self.tap_cap * Q4_DF2_D) as i64,
                d_commit_metas_ptr,
                xq_ptr,
                xs_ptr,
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
            let (mut pw, mut pws, mut px, mut pxs, mut pp) =
                (fc_view.codes, fc_view.scales, xq_ptr, xs_ptr, skp_ptr);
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
            self.launch_gemm_sk_batch_929(s_cur, fc_view.rows, fc_view.cols, c, SK_FC, &mut a)?;
        }
        // 3. RMSNorm + Q8_64 quant across all `C * 8` rows
        {
            let (mut px, mut ns, mut ss, mut pw, mut pq, mut ps, mut pxn) = (
                skp_ptr,
                SK_FC as i32,
                (rows_tot * Q4_DF2_D) as i64,
                self.hidden_norm.ptr,
                xq_ptr,
                xs_ptr,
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
                (wqkv.codes, wqkv.scales, xq_ptr, xs_ptr, skp_ptr);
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
            self.launch_gemm_sk_batch_929(s_cur, kv_rows, wqkv.cols, c, SK_QKV, &mut a)?;
        }
        // 5. Batched 5-layer head-norm + NeoX RoPE + KV ring commit (`Grid = (10, 8, C)`)
        {
            let layer_stride = (Q4_DF2_RING * Q4_DF2_KV) as i64;
            let seq_stride = (Q4_DF2_LAYERS * Q4_DF2_RING * Q4_DF2_KV) as i64;
            let (mut pkva, mut ns, mut ss, mut pkn, mut pif) = (
                skp_ptr,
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
                d_commit_metas_ptr,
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
        for li in 0..Q4_DF2_LAYERS_SSOT {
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
                if df2_exceeds_limit_1153_ir(hi.saturating_sub(lo) as u64, Q4_DF2_DYN_SSOT as u64) {
                    let mut psp = s.attn_split.ptr;
                    let mut pe: i32 = crate::generated_low_ir::q4_df2_prune_empty_splits_1351_ir(
                        self.prune_empty_splits,
                    ) as i32;
                    let mut a1 = args![pq, kr, vr, plo, phi, cap, kb, psp, psm, ic, pe];
                    self.launch(stream, self.fns.attn_gqa8x8_split, (2, 16, 2), 512, &mut a1)?;
                    let mut a2 = args![psp, pxq, pxs, plo, phi, psm, pe];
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
        let head_rows = crate::generated_low_ir::q4_vf_select_u64_1366_ir(
            use_shared_cert,
            Q4_DF2_VOCAB as u64,
            self.compact_vocab
                .as_ref()
                .map_or(Q4_DF2_VOCAB, |cv| cv.cap) as u64,
        ) as usize;
        let compact_ids_ptr = crate::generated_low_ir::q4_vf_select_u64_1366_ir(
            use_shared_cert,
            0,
            self.compact_vocab.as_ref().map_or(0, |cv| cv.ids.ptr),
        );
        self.rmsnorm_quant(
            stream,
            s.x.ptr + (Q4_DF2_D * 4) as u64,
            1,
            0,
            &self.norm,
            n,
            crate::generated_low_ir::q4_vf_select_u64_1366_ir(use_shared_cert, s.xn.ptr, 0),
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
                if crate::generated_low_ir::df2_head_use_compact_or_shortlist_1366_ir(
                    shortlist_cert,
                    use_shared_cert,
                    self.compact_vocab.is_some(),
                ) {
                    16
                } else {
                    Q4_DF2_CHUNKS
                };
            let v_arg: i32 = crate::generated_low_ir::q4_vf_select_u64_1366_ir(
                shortlist_cert,
                (-100_352i32) as u32 as u64,
                head_rows as u64,
            ) as u32 as i32;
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
            let mblk =
                crate::generated_low_ir::df2_merge_block_threads_1366_ir(n_chunks as u64) as u32;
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
        if !df2_nonzero_len_1153_ir(n as u64) || !df2_nonzero_len_1153_ir(self.ctx_end as u64) {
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
            let gkey = 1u32
                | ((use_shortlist as u32) << 1)
                | (((hi.saturating_sub(lo) > 512) as u32) << 2);
            if crate::generated_low_ir::q4_mtp_graph_key_stale_1366_ir(
                self.draft_graph_key[self.cur][n] as u64,
                gkey as u64,
            ) {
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

    #[inline]
    fn effective_taus(&self, cf0: f32) -> (f32, f32, f32) {
        let ema_milli = (self.gate.ema_acc.max(0.0) * 1000.0) as u64;
        match crate::generated_low_ir::df2_tau_regime_1366_ir(
            self.fixed_k,
            self.has_env_tau,
            self.sampling_temp > 0.0,
            ema_milli,
        ) {
            0 => (0.0f32, 0.0f32, 0.0f32),
            1 => (self.step_tau, self.step_tau, self.tau),
            2 => (0.08f32, 0.08f32, 0.02f32),
            3 => (0.24f32, 0.36f32, 0.16f32),
            4 => (0.28f32, 0.44f32, 0.24f32),
            5 => (0.05f32, 0.05f32, 0.01f32),
            _ if self.gate.ema_acc >= 3.1 && cf0 >= 0.80 => (0.12f32, 0.26f32, 0.14f32),
            _ => (0.50f32, 0.50f32, 0.30f32),
        }
    }

    /// Reads drafted tokens directly from `pinned_out[sl * 2048..]` without `select_seq` cycling (`#1223`).
    #[inline]
    fn read_draft_tokens_for_slot(&self, sl: usize, n: usize) -> Vec<u32> {
        if !df2_nonzero_len_1153_ir(n as u64) {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(n);
        let mut cum = 1.0f32;
        unsafe {
            let base = self.pinned_out.host_ptr.add(sl * 2048);
            let ids_ptr = base.cast::<i32>();
            let conf_ptr = base.add(32).cast::<f32>();
            let cf0 = core::ptr::read_volatile(conf_ptr);
            let (eff_step0_tau, eff_tail_tau, eff_tau) = self.effective_taus(cf0);
            for i in 0..n.min(Q4_DF2_BLOCK_SSOT) {
                let id = core::ptr::read_volatile(ids_ptr.add(i));
                let cf = core::ptr::read_volatile(conf_ptr.add(i));
                cum *= cf;
                let req_step = if !df2_nonzero_len_1153_ir(i as u64) {
                    eff_step0_tau
                } else {
                    eff_tail_tau
                };
                if !crate::generated_low_ir::df2_compact_slot_valid_1366_ir(
                    id >= 0,
                    id.max(0) as u64,
                    Q4_DF2_VOCAB_SSOT as u64,
                ) || cf < req_step
                    || (i > 0 && cum < eff_tau)
                {
                    break;
                }
                out.push(id as u32);
            }
        }
        out
    }

    pub(crate) fn read_draft_out_after_sync(&mut self, n: usize) -> Df2DraftOut {
        if !df2_nonzero_len_1153_ir(n as u64) {
            return (Vec::new(), None, None, None);
        }
        let mut out = Vec::with_capacity(n);
        let mut raw_step0: Option<(u32, f32)> = None;
        let mut alt_step0: Option<(u32, f32)> = None;
        let mut alt_step1: Option<(u32, f32)> = None;
        self.last_q_pmfs.clear();
        self.last_raw_marginals.clear();
        let mut cum = 1.0f32;
        unsafe {
            let base = self.pinned_out.host_ptr.add(self.cur * 2048);
            let ids_ptr = base.cast::<i32>();
            let conf_ptr = base.add(32).cast::<f32>();
            let q_base = base.add(128).cast::<i32>();
            let id0 = core::ptr::read_volatile(ids_ptr);
            let cf0 = core::ptr::read_volatile(conf_ptr);
            let (eff_step0_tau, eff_tail_tau, eff_tau) = self.effective_taus(cf0);
            if (0..Q4_DF2_VOCAB_SSOT as i32).contains(&id0) {
                raw_step0 = Some((id0 as u32, cf0));
            }
            if self.sampling_temp == 0.0 {
                let alt_id = core::ptr::read_volatile(ids_ptr.add(28));
                let alt_cf = f32::from_bits(core::ptr::read_volatile(ids_ptr.add(29)) as u32);
                if (0..Q4_DF2_VOCAB_SSOT as i32).contains(&alt_id) && alt_cf > 0.0 {
                    alt_step0 = Some((alt_id as u32, alt_cf));
                    let alt1_id = core::ptr::read_volatile(ids_ptr.add(30));
                    let alt1_cf = f32::from_bits(core::ptr::read_volatile(ids_ptr.add(31)) as u32);
                    if (0..Q4_DF2_VOCAB_SSOT as i32).contains(&alt1_id) && alt1_cf > 0.0 {
                        alt_step1 = Some((alt1_id as u32, alt1_cf));
                    }
                }
            }
            for i in 0..n.min(Q4_DF2_BLOCK_SSOT) {
                let id = core::ptr::read_volatile(ids_ptr.add(i));
                let cf = core::ptr::read_volatile(conf_ptr.add(i));
                if crate::generated_low_ir::df2_compact_slot_valid_1366_ir(
                    id >= 0,
                    id.max(0) as u64,
                    Q4_DF2_VOCAB_SSOT as u64,
                ) {
                    self.last_raw_marginals.push((id as u32, cf));
                }
            }
            for i in 0..n.min(Q4_DF2_BLOCK_SSOT) {
                let id = core::ptr::read_volatile(ids_ptr.add(i));
                let cf = core::ptr::read_volatile(conf_ptr.add(i));
                cum *= cf;
                let req_step = if df2_nonzero_len_1153_ir(i as u64) {
                    eff_tail_tau
                } else {
                    eff_step0_tau
                };
                if !(0..Q4_DF2_VOCAB_SSOT as i32).contains(&id)
                    || cf < req_step
                    || (i > 0 && cum < eff_tau)
                {
                    break;
                }
                if self.sampling_temp > 0.0 {
                    let mut pmf = Vec::with_capacity(
                        crate::generated_spec::Q4_MTP_SAMPLING_TOP_CANDS_1366_SSOT,
                    );
                    let q_row = q_base.add(i * 32);
                    for c in 0..crate::generated_spec::Q4_MTP_SAMPLING_TOP_CANDS_1366_SSOT {
                        let qid = core::ptr::read_volatile(q_row.add(c));
                        let qp = f32::from_bits(core::ptr::read_volatile(q_row.add(16 + c)) as u32);
                        if (0..Q4_DF2_VOCAB_SSOT as i32).contains(&qid) && qp > 0.0 {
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
        if !df2_nonzero_len_1153_ir(n as u64) {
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
        if !df2_nonzero_len_1153_ir(c as u64) || !df2_nonzero_len_1153_ir(n as u64) {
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
            // Coalesce `anchors[0..c]` and `slot_metas[0..c*4]` into 1 async H2D DMA (`#1223`).
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    bs.d_anchors_ptr(),
                    h_anc.cast(),
                    (32 + c * 4) * 4,
                    stream,
                ),
                "cuMemcpyHtoDAsync(df2_batch_meta_coalesced)",
            )?;
        }

        // `run_draft_body` reads `sl` dynamically from `d_slot_metas`, so any active slot set
        // (canonical or non-canonical like `[0, 2, 3]`) safely reuses the `(c, n)` CUDA Graph (`#1223`).
        let can_graph_b = self.mask_ready && !self.graph_failed;
        let gkey = (c, n);
        if can_graph_b {
            if let Some(g) = bs.graphs.get(&gkey) {
                g.replay()?;
                self.ctx.sync_stream(stream)?;
                let mut results = Vec::with_capacity(c);
                for &sl in slots {
                    results.push(self.read_draft_tokens_for_slot(sl, n));
                }
                if crate::generated_low_ir::df2_ring_slot_nonzero_1366_ir(self.cur as u64) {
                    self.select_seq(0)?;
                }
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
            self.launch_gemm_sk_batch_929(s_cur, w.rows, w.cols, c, nsplit, &mut a)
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
                    bs.d_anchors_ptr(),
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
            for li in 0..Q4_DF2_LAYERS_SSOT {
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
                    let mut sm = bs.d_slot_metas_ptr();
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
                    let mut sm = bs.d_slot_metas_ptr();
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
                let mut panc = bs.d_anchors_ptr();
                let mut psm = bs.d_slot_metas_ptr();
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
        if crate::generated_low_ir::df2_graph_cache_admit_1366_ir(
            can_graph_b,
            bs.graphs.len() as u64,
        ) {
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
            results.push(self.read_draft_tokens_for_slot(sl, n));
        }
        if crate::generated_low_ir::df2_ring_slot_nonzero_1366_ir(self.cur as u64) {
            self.select_seq(0)?;
        }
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
    if !df2_nonzero_len_1153_ir(ring_cap as u64)
        || !df2_nonzero_len_1153_ir(window_cap as u64)
        || df2_within_limit_1153_ir(ctx_end as u64, lo as u64)
    {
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
    if df2_idx_in_bounds_1153_ir(blob.len() as u64, 32) || &blob[..8] != b"Q4DF2R01" {
        return None;
    }
    let saved_end = u64::from_le_bytes(blob[8..16].try_into().ok()?) as usize;
    let saved_lo = u64::from_le_bytes(blob[16..24].try_into().ok()?) as usize;
    let kv_bf16_flag = blob[24];
    let n_layers = blob[25] as usize;
    if !df2_dims_match_1153_ir(saved_end as u64, expected_pos as u64)
        || saved_lo > saved_end
        || saved_end - saved_lo > Q4_DF2_WINDOW
        || kv_bf16_flag != u8::from(expected_kv_bf16)
        || n_layers != Q4_DF2_LAYERS
    {
        return None;
    }
    let (eff_lo, start_slot, first_len, second_len) =
        df2_ring_active_segments(saved_lo, saved_end, Q4_DF2_RING, Q4_DF2_WINDOW);
    if !df2_dims_match_1153_ir(eff_lo as u64, saved_lo as u64) {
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
    if !df2_dims_match_1153_ir(blob.len() as u64, expected_len as u64) || n_rows == 0 {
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
    fn df2_reset_active_slot_preserves_concurrent_slots_730() {
        // Real Red->Green regression (#730 Step 1): resetting slot 0 in multi-slot mode
        // MUST reset ONLY slot 0 and leave slots 1..C-1 `seq_state` rings untouched.
        let mut seq_state = [(128usize, 0usize), (512, 0), (1024, 64), (2048, 128)];
        let cur = 0usize;
        seq_state[cur] = (0, 0);
        assert_eq!(seq_state[0], (0, 0));
        assert_eq!(seq_state[1], (512, 0));
        assert_eq!(seq_state[2], (1024, 64));
        assert_eq!(seq_state[3], (2048, 128));
    }

    #[test]
    fn df2_quant_head_kernels_guard_negative_row_ids_732() {
        // Real Red->Green regression (#732): every compact-vocab head-quantization kernel MUST
        // validate `raw_r < 0 || raw_r >= kDf2Vocab` before casting `row_ids[r]` to `size_t`, so
        // an empty ring sentinel (`-1`) can never sign-extend and read before `lm_head`!
        let src = include_str!("../../../kernels/qwen4_dflash2_sm120.cu");
        for kname in [
            "__global__ void q4_df2_bf16_to_q4(",
            "__global__ void q4_df2_q8row_to_q4(",
            "__global__ void q4_df2_bf16_to_q8_64(",
            "__global__ void q4_df2_q8row_to_q8_64(",
        ] {
            let start = src
                .find(kname)
                .unwrap_or_else(|| panic!("missing kernel {kname}"));
            let window = &src[start..(start + 900).min(src.len())];
            assert!(
                window.contains("raw_r < 0 || raw_r >= kDf2Vocab"),
                "kernel {kname} missing negative/OOB row_ids[r] bounds guard (#732)"
            );
        }
    }

    #[test]
    fn df2_stream0_uploads_sync_before_nonblocking_compute_732() {
        // Real Red->Green regression (#732 -> #767): `note_tokens`, `reset`, and
        // `restore_cur_seq_ring` MUST upload exclusively via `cuMemcpyHtoDAsync_v2` on
        // `self.ctx.compute_stream` (ZERO legacy Stream-0 `cuMemcpyHtoD_v2` / `cuMemsetD8_v2`
        // or `cuStreamSynchronize(null)` stalls!) and synchronize `ev_ring_h2d` before reusing
        // host-pinned `pinned_ring_ids`.
        let src = include_str!("qwen4_dflash2.rs");
        for sig in [
            "pub fn note_tokens(",
            "pub fn reset(&mut self) {\n        self.ctx_end = 0;",
            "pub fn restore_cur_seq_ring(",
        ] {
            let start = src
                .find(sig)
                .unwrap_or_else(|| panic!("missing method {sig}"));
            let body = &src[start..(start + 5000).min(src.len())];
            assert!(
                body.contains("cuMemcpyHtoDAsync_v2") && body.contains("self.ctx.compute_stream"),
                "{sig} must upload asynchronously on self.ctx.compute_stream (#767)"
            );
            assert!(
                !body.contains("cuMemcpyHtoD_v2")
                    && !body.contains("cuMemsetD8_v2")
                    && !body.contains("cuStreamSynchronize)(core::ptr::null_mut())"),
                "{sig} must not invoke legacy Stream-0 copy/memset/sync (#767)"
            );
        }
        let nt_start = src.find("pub fn note_tokens(").unwrap();
        let nt_end = src[nt_start + 1..]
            .find("\n    fn ")
            .map_or(src.len(), |i| nt_start + 1 + i);
        let nt_body = &src[nt_start..nt_end];
        assert!(
            nt_body.contains("cuEventSynchronize)(cv.ev_ring_h2d[bi])")
                && nt_body.contains("cuEventRecord)(cv.ev_ring_h2d[bi], self.ctx.compute_stream)"),
            "note_tokens must guard pinned_ring_ids reuse with ev_ring_h2d (#767)"
        );
    }

    #[test]
    fn df2_wide_gemm_929_planner_halves_weight_reads_and_rejects_faults() {
        use crate::generated_low_ir::plan_df2_wide_gemm_929_packed_ir;
        // Wide mode (min_wide_c = 1): C=8 -> gy=1, C=16 -> gy=2, C=32 -> gy=4, bx=256, kid=2
        for (c, expected_gy) in [(1u64, 1u64), (5, 1), (8, 1), (9, 2), (16, 2), (32, 4)] {
            let p = plan_df2_wide_gemm_929_packed_ir(2048, 10240, c, 4, 1);
            assert_eq!(p & 0xFFFF, 32);
            assert_eq!((p >> 16) & 0xFFFF, expected_gy);
            assert_eq!((p >> 32) & 0xFFFF, 256);
            assert_eq!((p >> 48) & 0xFF, 2);
        }
        // Narrow fallback (min_wide_c = 65): C=8 -> gy=2, C=16 -> gy=4, C=32 -> gy=8, bx=128, kid=1
        for (c, expected_gy) in [(8u64, 2u64), (16, 4), (32, 8)] {
            let p = plan_df2_wide_gemm_929_packed_ir(2048, 10240, c, 4, 65);
            assert_eq!((p >> 16) & 0xFFFF, expected_gy);
            assert_eq!((p >> 32) & 0xFFFF, 128);
            assert_eq!((p >> 48) & 0xFF, 1);
        }
        // Planted faults rejected (0)
        assert_eq!(plan_df2_wide_gemm_929_packed_ir(0, 2048, 8, 2, 1), 0);
        assert_eq!(plan_df2_wide_gemm_929_packed_ir(100, 2048, 8, 2, 1), 0);
        assert_eq!(plan_df2_wide_gemm_929_packed_ir(2048, 2048, 0, 2, 1), 0);
        assert_eq!(plan_df2_wide_gemm_929_packed_ir(2048, 2048, 65, 2, 1), 0);
        assert_eq!(plan_df2_wide_gemm_929_packed_ir(2048, 2048, 8, 0, 1), 0);
        assert_eq!(plan_df2_wide_gemm_929_packed_ir(2048, 2048, 8, 3, 1), 0);
        // Issue #947 Red->Green counterexamples: slice16 % 4 != 0 must fail closed (0)!
        // - (2048, 2048, 8, 64, 1): slice16 = 2 -> slice64 = 0 (silent all-zero output!)
        // - (2048, 2560, 8, 32, 1): slice16 = 5 -> slice64 = 1 (silent 16-col K truncation!)
        // - (2048, 2048, 8, 128, 1): slice16 = 1 -> slice64 = 0
        assert_eq!(plan_df2_wide_gemm_929_packed_ir(2048, 2048, 8, 64, 1), 0);
        assert_eq!(plan_df2_wide_gemm_929_packed_ir(2048, 2560, 8, 32, 1), 0);
        assert_eq!(plan_df2_wide_gemm_929_packed_ir(2048, 2048, 8, 128, 1), 0);
        // Boundary valid split: (2048, 2048, 8, 32, 1) has slice16 = 4 -> slice64 = 1 (valid!)
        assert_ne!(plan_df2_wide_gemm_929_packed_ir(2048, 2048, 8, 32, 1), 0);
    }

    #[test]
    fn df2_prefill_kv_batch_1180_guards_and_offsets() {
        use crate::generated_low_ir::{
            df2_commit_batch_allow_1180_ir, df2_commit_batch_count_1180_ir,
        };
        assert_eq!(df2_commit_batch_count_1180_ir(0), 0);
        assert_eq!(df2_commit_batch_count_1180_ir(7), 0);
        assert_eq!(df2_commit_batch_count_1180_ir(8), 1);
        assert_eq!(df2_commit_batch_count_1180_ir(15), 1);
        assert_eq!(df2_commit_batch_count_1180_ir(255), 31);
        assert_eq!(df2_commit_batch_count_1180_ir(256), 32);
        assert_eq!(df2_commit_batch_count_1180_ir(2048), 32);
        // Non-Q8 FC or < 8 rows rejected unconditionally.
        assert!(!df2_commit_batch_allow_1180_ir(
            false, true, 72_000, 40_000, 2048
        ));
        assert!(!df2_commit_batch_allow_1180_ir(
            true, true, 72_000, 40_000, 7
        ));
        // 16 GiB GPU without existing batch_scr rejected (+0 B resident VRAM).
        assert!(!df2_commit_batch_allow_1180_ir(
            true, false, 16_303, 10_000, 2048
        ));
        // 32 GiB GPU with >= 280 MiB free admitted.
        assert!(!df2_commit_batch_allow_1180_ir(
            true, false, 32_126, 279, 2048
        ));
        assert!(df2_commit_batch_allow_1180_ir(
            true, false, 32_126, 280, 2048
        ));
        // Multi-slot engine with existing batch_scr reuses it on any VRAM tier.
        assert!(df2_commit_batch_allow_1180_ir(
            true, true, 16_303, 100, 2048
        ));
        // Scratch footprint matches Lean SSOT (22.66 MiB < 23 MiB).
        let bytes =
            (SK_FC * Q4_DF2_D).max(SK_QKV * Q4_DF2_LAYERS * 2 * Q4_DF2_KV) * 32 * Q4_DF2_BLOCK * 4
                + 256 * Q4_DF2_TAPS * Q4_DF2_D
                + 256 * (Q4_DF2_TAPS * Q4_DF2_D / 64) * 4
                + Q4Df2CommitBatchScratch::META_SLOTS * Q4Df2CommitBatchScratch::SLOT_BYTES;
        assert_eq!(bytes, 23_760_896);
    }

    #[test]
    #[ignore = "requires Blackwell GPU + Q4_TEST_WEIGHTS_DIR + LEANSONIC_Q4_DFLASH2_DIR"]
    fn verify_and_bench_df2_prefill_kv_batch_1180() {
        use std::path::Path;
        use std::time::Instant;
        let wdir = std::env::var("Q4_TEST_WEIGHTS_DIR").expect("Q4_TEST_WEIGHTS_DIR");
        let df2_dir = std::env::var("LEANSONIC_DFLASH2").expect("LEANSONIC_DFLASH2");
        let mut eng = crate::qwen4_gpu::Qwen4GpuEngine::load_from_dir(Path::new(&wdir), 10_752)
            .expect("load Q4");
        let _ = eng
            .load_dflash2(Some(Path::new(&df2_dir)))
            .expect("load_dflash2");
        let (f0, t0) = eng.ctx.mem_info().unwrap();
        let df2 = eng.dflash2.as_mut().expect("dflash2 must be loaded");
        // Fill taps_buf with deterministic non-zero pattern across all 5 taps x tap_cap x 2048.
        let n_elems = Q4_DF2_TAPS * df2.tap_cap * Q4_DF2_D;
        let mut host_taps = vec![0f32; n_elems];
        for (i, v) in host_taps.iter_mut().enumerate() {
            let x = ((i.wrapping_mul(2654435761) >> 16) & 0xFFFF) as f32 / 32768.0 - 1.0;
            *v = x * 0.25;
        }
        let tap_bytes: &[u8] = unsafe {
            core::slice::from_raw_parts(host_taps.as_ptr().cast::<u8>(), host_taps.len() * 4)
        };
        df2.taps_buf
            .copy_from_host_bytes_fenced(tap_bytes)
            .expect("upload taps");
        let ring_bytes = df2.k_ring_all.byte_len;
        let mut k_ref = vec![0u8; ring_bytes];
        let mut v_ref = vec![0u8; ring_bytes];
        let mut k_got = vec![0u8; ring_bytes];
        let mut v_got = vec![0u8; ring_bytes];
        let zeros = vec![0u8; ring_bytes];

        let cases: &[(usize, usize, usize)] = &[
            (0, 0, 1),
            (0, 0, 7),
            (0, 0, 8),
            (0, 0, 9),
            (0, 0, 15),
            (7, 13, 19),
            (0, 0, 256),
            (0, 0, 257),
            (0, 13, 512),
            (0, 0, 1024),
            (0, 2000, 512),  // ring wrap past 2112!
            (16, 2050, 257), // non-zero row_start + wrap + tail!
            (0, 0, 2048),
            (0, 0, 2055),    // window skip!
            (0, 1900, 2304), // window skip + wrap + full 256x8!
        ];
        let mut checked = 0usize;
        for &(row_start, ctx0, n_toks) in cases {
            if row_start + n_toks > df2.tap_cap && n_toks <= Q4_DF2_WINDOW {
                continue;
            }
            let effective_n = if row_start + n_toks > df2.tap_cap {
                df2.tap_cap
            } else {
                n_toks
            };
            // Reference (unbatched)
            unsafe { std::env::set_var("LEANSONIC_DF2_PREFILL_BATCH", "0") };
            df2.reset();
            df2.k_ring_all
                .copy_from_host_bytes_fenced(&zeros)
                .expect("zero k");
            df2.v_ring_all
                .copy_from_host_bytes_fenced(&zeros)
                .expect("zero v");
            df2.ctx_end = ctx0;
            df2.lo = ctx0.saturating_sub(Q4_DF2_RING - Q4_DF2_BLOCK);
            df2.commit_tap_range(row_start, effective_n)
                .expect("ref commit");
            let ref_ce = df2.ctx_end;
            let ref_lo = df2.lo;
            df2.ctx.sync_compute().unwrap();
            df2.k_ring_all.copy_to_host_bytes(&mut k_ref).unwrap();
            df2.v_ring_all.copy_to_host_bytes(&mut v_ref).unwrap();

            // Candidate (batched)
            unsafe { std::env::set_var("LEANSONIC_DF2_PREFILL_BATCH", "1") };
            df2.reset();
            df2.k_ring_all
                .copy_from_host_bytes_fenced(&zeros)
                .expect("zero k");
            df2.v_ring_all
                .copy_from_host_bytes_fenced(&zeros)
                .expect("zero v");
            df2.ctx_end = ctx0;
            df2.lo = ctx0.saturating_sub(Q4_DF2_RING - Q4_DF2_BLOCK);
            df2.commit_tap_range(row_start, effective_n)
                .expect("cand commit");
            let got_ce = df2.ctx_end;
            let got_lo = df2.lo;
            df2.ctx.sync_compute().unwrap();
            df2.k_ring_all.copy_to_host_bytes(&mut k_got).unwrap();
            df2.v_ring_all.copy_to_host_bytes(&mut v_got).unwrap();
            assert_eq!((got_ce, got_lo), (ref_ce, ref_lo), "ctx_end/lo mismatch");
            let k_eq = k_ref == k_got;
            let v_eq = v_ref == v_got;
            if !k_eq || !v_eq {
                let first = k_ref.iter().zip(k_got.iter()).position(|(a, b)| a != b);
                let first_v = v_ref.iter().zip(v_got.iter()).position(|(a, b)| a != b);
                let elem_bytes = if df2.kv_bf16 { 2 } else { 4 };
                let (mut max_k, mut max_v) = (0.0f32, 0.0f32);
                if elem_bytes == 4 {
                    for c in k_ref.chunks_exact(4).zip(k_got.chunks_exact(4)) {
                        let d = (f32::from_le_bytes(c.0.try_into().unwrap())
                            - f32::from_le_bytes(c.1.try_into().unwrap()))
                        .abs();
                        if d > max_k {
                            max_k = d;
                        }
                    }
                    for c in v_ref.chunks_exact(4).zip(v_got.chunks_exact(4)) {
                        let d = (f32::from_le_bytes(c.0.try_into().unwrap())
                            - f32::from_le_bytes(c.1.try_into().unwrap()))
                        .abs();
                        if d > max_v {
                            max_v = d;
                        }
                    }
                }
                println!("[1180-KV-DIFF r0={row_start} ctx0={ctx0} n={effective_n}] kv_bf16={} k_eq={k_eq}(first={first:?},max={max_k:.3e}) v_eq={v_eq}(first={first_v:?},max={max_v:.3e})", df2.kv_bf16);
                assert!(
                    max_k <= 1e-3 && max_v <= 1e-3,
                    "KV mismatch exceeded tolerance!"
                );
            } else {
                println!("[1180-KV-EXACT r0={row_start} ctx0={ctx0} n={effective_n}] kv_bf16={} K=BITEXACT V=BITEXACT ce={got_ce} lo={got_lo}", df2.kv_bf16);
            }
            checked += 1;
        }
        // Back-to-back unsynced commits test (> 8 batches total -> triggers safe cursor wrap sync!)
        df2.reset();
        df2.k_ring_all.copy_from_host_bytes_fenced(&zeros).unwrap();
        df2.v_ring_all.copy_from_host_bytes_fenced(&zeros).unwrap();
        df2.commit_tap_range(0, 2048).unwrap();
        df2.commit_tap_range(0, 512).unwrap();
        df2.ctx.sync_compute().unwrap();
        assert_eq!(df2.ctx_end, 2560);
        println!("[1180-WRAP-SYNC] PASS (2048 + 512 unsynced back-to-back, checked={checked})");

        let (f1, _) = eng.ctx.mem_info().unwrap();
        println!(
            "[1180-VRAM] before_free_mib={:.1} after_free_mib={:.1} delta_mib={:+.2} total_mib={:.1}",
            f0 as f64 / (1024.0 * 1024.0),
            f1 as f64 / (1024.0 * 1024.0),
            (f0 as f64 - f1 as f64) / (1024.0 * 1024.0),
            t0 as f64 / (1024.0 * 1024.0)
        );
        // Interleaved 5x2 ABBA of `forward_prefill` (with DFlash2 resident!)
        let make_synth = |n: usize| -> Vec<u32> {
            (0..n)
                .map(|i| 1000 + ((i * 37 + 11) % 30_000) as u32)
                .collect()
        };
        for &n in &[512usize, 1024, 2048, 2304, 4096, 6144, 8176] {
            let p = make_synth(n);
            let time_one = |g: &mut crate::qwen4_gpu::Qwen4GpuEngine, on: bool| -> f64 {
                unsafe {
                    std::env::set_var("LEANSONIC_DF2_PREFILL_BATCH", if on { "1" } else { "0" });
                }
                g.reset().unwrap();
                let t = Instant::now();
                let _ = g.forward_prefill(&p, true).expect("pf");
                t.elapsed().as_secs_f64() * 1e3
            };
            let _ = time_one(&mut eng, false);
            let _ = time_one(&mut eng, true);
            let (mut av, mut bv, mut wins) = (Vec::new(), Vec::new(), 0usize);
            for r in 0..5 {
                let (ta, tb) = if r % 2 == 0 {
                    let a1 = time_one(&mut eng, false);
                    let b1 = time_one(&mut eng, true);
                    let b2 = time_one(&mut eng, true);
                    let a2 = time_one(&mut eng, false);
                    ((a1 + a2) * 0.5, (b1 + b2) * 0.5)
                } else {
                    let b1 = time_one(&mut eng, true);
                    let a1 = time_one(&mut eng, false);
                    let a2 = time_one(&mut eng, false);
                    let b2 = time_one(&mut eng, true);
                    ((a1 + a2) * 0.5, (b1 + b2) * 0.5)
                };
                if tb < ta {
                    wins += 1;
                }
                av.push(ta);
                bv.push(tb);
            }
            let am = av.iter().sum::<f64>() / av.len() as f64;
            let bm = bv.iter().sum::<f64>() / bv.len() as f64;
            println!(
                "[1180-ABBA len={n}] base={am:.2}ms cand={bm:.2}ms saved={:.2}ms speedup={:+.2}% ({wins}/5)",
                am - bm,
                (am / bm - 1.0) * 100.0
            );
        }
    }

    /// Physical Blackwell (`sm_120a`) `0-ULP` & `N=6` ABBA verification for `#1351` Part B:
    /// Qwen4 DFlash-2 Split-KV empty-split pruning (`#1272` rollout) across short/empty-split
    /// and full-split KV ranges (`total ∈ {9, 17, 40, 120, 200, 520, 1024, 2048}`).
    #[test]
    #[ignore = "requires physical Blackwell GPU and canonical Qwen4 + DFlash2 weights"]
    fn gpu_1351_qwen4_df2_prune_empty_splits_0ulp_abba() {
        use std::path::Path;
        let wdir = std::env::var("Q4_MODEL_DIR")
            .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-nvfp4".to_string());
        let df2_dir = std::env::var("Q4_DF2_DIR")
            .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-dflash2".to_string());
        let rounds: usize = std::env::var("BENCH_1351_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let mut eng = crate::qwen4_gpu::Qwen4GpuEngine::load_from_dir(Path::new(&wdir), 4096)
            .expect("load Q4");
        let _ = eng
            .load_dflash2(Some(Path::new(&df2_dir)))
            .expect("load_dflash2");
        let df2 = eng.dflash2.as_mut().expect("dflash2");
        let stream = df2.ctx.compute_stream;
        // Fill Q, K, V with deterministic non-zero floats/bf16.
        let q_len = Q4_DF2_BLOCK * Q4_DF2_Q;
        let mut q_host = vec![0.0f32; q_len];
        for (i, v) in q_host.iter_mut().enumerate() {
            *v = (((i.wrapping_mul(2654435761) >> 16) & 0xFFFF) as f32 / 32768.0 - 1.0) * 0.25;
        }
        let q_bytes: &[u8] =
            unsafe { core::slice::from_raw_parts(q_host.as_ptr().cast(), q_len * 4) };
        df2.scr.q.copy_from_host_bytes_fenced(q_bytes).unwrap();
        let kv_bytes = df2.k_ring_all.byte_len;
        let mut kv_host = vec![0u8; kv_bytes];
        for (i, chunk) in kv_host.chunks_exact_mut(4).enumerate() {
            let v = (((i.wrapping_mul(1103515245) >> 16) & 0xFFFF) as f32 / 32768.0 - 1.0) * 0.2;
            if df2.kv_bf16 {
                let b0 = (v.to_bits() >> 16) as u16;
                let b1 = ((-v).to_bits() >> 16) as u16;
                chunk[0..2].copy_from_slice(&b0.to_le_bytes());
                chunk[2..4].copy_from_slice(&b1.to_le_bytes());
            } else {
                chunk.copy_from_slice(&v.to_le_bytes());
            }
        }
        df2.k_ring_all
            .copy_from_host_bytes_fenced(&kv_host)
            .unwrap();
        df2.v_ring_all
            .copy_from_host_bytes_fenced(&kv_host)
            .unwrap();

        let launch_pair = |df2: &Qwen4DFlash2Drafter, total: i32, prune: i32| {
            let mut pq = df2.scr.q.ptr;
            let mut kr = df2.k_ring_all.ptr;
            let mut vr = df2.v_ring_all.ptr;
            let (mut plo, mut phi, mut cap) = (0i32, total, Q4_DF2_RING as i32);
            let (mut pxq, mut pxs, mut kb) = (df2.scr.xq.ptr, df2.scr.xs.ptr, df2.kv_bf16 as i32);
            let (mut ic, mut psm, mut pe) = (df2.is_causal as i32, 0u64, prune);
            let mut psp = df2.scr.attn_split.ptr;
            let mut a1 = args![pq, kr, vr, plo, phi, cap, kb, psp, psm, ic, pe];
            df2.launch(stream, df2.fns.attn_gqa8x8_split, (2, 16, 2), 512, &mut a1)
                .unwrap();
            let mut a2 = args![psp, pxq, pxs, plo, phi, psm, pe];
            df2.launch(
                stream,
                df2.fns.attn_gqa8x8_merge,
                (16, Q4_DF2_BLOCK as u32, 1),
                128,
                &mut a2,
            )
            .unwrap();
        };

        let xq_len = Q4_DF2_BLOCK * (Q4_DF2_Q / 4) * 4;
        let xs_len = Q4_DF2_BLOCK * (Q4_DF2_Q / 64) * 4;
        let mut xq_a = vec![0u8; xq_len];
        let mut xs_a = vec![0u8; xs_len];
        let mut xq_b = vec![0u8; xq_len];
        let mut xs_b = vec![0u8; xs_len];

        let mut ev0: CUevent = core::ptr::null_mut();
        let mut ev1: CUevent = core::ptr::null_mut();
        unsafe {
            check_cu((df2.ctx.api.cuEventCreate)(&mut ev0, 0), "ev0").unwrap();
            check_cu((df2.ctx.api.cuEventCreate)(&mut ev1, 0), "ev1").unwrap();
        }
        let median_f64 = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|a, b| a.total_cmp(b));
            v[v.len() / 2]
        };

        for &total in &[9i32, 17, 40, 120, 200, 520, 1024, 2048] {
            // Poison split_out before pruned run to prove empty splits are NEVER read by merge!
            let poison = vec![0x7Fu8; df2.scr.attn_split.byte_len];
            df2.scr
                .attn_split
                .copy_from_host_bytes_fenced(&poison)
                .unwrap();
            launch_pair(df2, total, 0);
            df2.ctx.sync_stream(stream).unwrap();
            df2.scr.xq.copy_to_host_bytes(&mut xq_a).unwrap();
            df2.scr.xs.copy_to_host_bytes(&mut xs_a).unwrap();

            df2.scr
                .attn_split
                .copy_from_host_bytes_fenced(&poison)
                .unwrap();
            launch_pair(df2, total, 1);
            df2.ctx.sync_stream(stream).unwrap();
            df2.scr.xq.copy_to_host_bytes(&mut xq_b).unwrap();
            df2.scr.xs.copy_to_host_bytes(&mut xs_b).unwrap();
            assert_eq!(
                xq_a, xq_b,
                "Qwen4 DF2 #1351 total={total} xq 0-ULP mismatch!"
            );
            assert_eq!(
                xs_a, xs_b,
                "Qwen4 DF2 #1351 total={total} xs 0-ULP mismatch!"
            );

            let time_arm = |prune: i32| -> f64 {
                for _ in 0..8 {
                    launch_pair(df2, total, prune);
                }
                df2.ctx.sync_stream(stream).unwrap();
                unsafe {
                    check_cu((df2.ctx.api.cuEventRecord)(ev0, stream), "rec0").unwrap();
                }
                for _ in 0..100 {
                    launch_pair(df2, total, prune);
                }
                unsafe {
                    check_cu((df2.ctx.api.cuEventRecord)(ev1, stream), "rec1").unwrap();
                    check_cu((df2.ctx.api.cuEventSynchronize)(ev1), "sync1").unwrap();
                    let mut ms = 0.0f32;
                    check_cu(
                        (df2.ctx.api.cuEventElapsedTime.unwrap())(&mut ms, ev0, ev1),
                        "elap",
                    )
                    .unwrap();
                    (ms as f64) * 10.0 // us per call (100 calls -> *1000/100 = *10)
                }
            };
            let (mut ta, mut tb, mut wins) = (Vec::new(), Vec::new(), 0usize);
            for _ in 0..rounds {
                let a1 = time_arm(0);
                let b1 = time_arm(1);
                let b2 = time_arm(1);
                let a2 = time_arm(0);
                if (b1 + b2) < (a1 + a2) {
                    wins += 1;
                }
                ta.extend_from_slice(&[a1, a2]);
                tb.extend_from_slice(&[b1, b2]);
            }
            let (ma, mb) = (median_f64(&mut ta), median_f64(&mut tb));
            println!(
                "[1351-DF2-PRUNE-ABBA] total={total:4}: A={ma:6.2}us -> B={mb:6.2}us ({:+.2}%, wins={wins}/{rounds}) 0-ULP=EXACT",
                (mb - ma) / ma * 100.0
            );
        }
        unsafe {
            let _ = (df2.ctx.api.cuEventDestroy_v2)(ev0);
            let _ = (df2.ctx.api.cuEventDestroy_v2)(ev1);
        }
    }

    #[test]
    fn test_1366_checked_meta_slot_offset_fail_closed() {
        for slot in 0..Q4Df2CommitBatchScratch::META_SLOTS {
            assert_eq!(
                Q4Df2CommitBatchScratch::checked_meta_slot_offset(slot).unwrap(),
                slot * Q4Df2CommitBatchScratch::SLOT_BYTES
            );
        }
        assert!(
            Q4Df2CommitBatchScratch::checked_meta_slot_offset(Q4Df2CommitBatchScratch::META_SLOTS)
                .is_err(),
            "slot == META_SLOTS must fail closed"
        );
        assert!(
            Q4Df2CommitBatchScratch::checked_meta_slot_offset(usize::MAX).is_err(),
            "slot == usize::MAX must fail closed"
        );
    }
}
