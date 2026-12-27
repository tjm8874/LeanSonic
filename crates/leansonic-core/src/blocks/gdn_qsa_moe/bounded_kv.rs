//! Opt-In `Qwen4-35B-A3B` Fixed-Frame (`S + M + W + H`) Multiplicity-Weighted Cosine KV
//! Merging (`log(w_j)` Attention Logit Bias + Rotary-Only ReAttention, Issue `#871`).
//!
//! Strictly opt-in (`--bounded-kv merge`): when disabled (`None`), zero GPU buffers are
//! allocated and zero branches execute on default `0-ULP` paths.

use core::ffi::c_void;
use std::sync::Arc;

use crate::bounded_kv_merge::{BoundedKvMode, BoundedMergeFrame};
use crate::cuda_ffi::{
    check_cu, CUdeviceptr, CUfunction, CudaContextHandle, DeviceBuf, VerifiedCuFunction,
};

use super::{launch_registry, AttnLayerGpu, Qwen4GpuEngine};

/// Optional CUDA kernel handles for `#871` bounded-KV merging on Qwen4.
pub(crate) struct Q4BoundedKvFns {
    pub(crate) prep_summary_fp32: VerifiedCuFunction,
    pub(crate) assign_cosine: VerifiedCuFunction,
    pub(crate) apply_merge: VerifiedCuFunction,
    pub(crate) shift_stage: VerifiedCuFunction,
    pub(crate) shift_commit: VerifiedCuFunction,
    pub(crate) qsa_attn_decode_bias: VerifiedCuFunction,
    pub(crate) pf_qsa_flash_attn_bias: VerifiedCuFunction,
}

impl Q4BoundedKvFns {
    pub(crate) fn try_load(
        ctx: &CudaContextHandle,
        module: crate::cuda_ffi::CUmodule,
    ) -> Option<Self> {
        let load = |name: &'static str| -> Option<VerifiedCuFunction> {
            let decl = launch_registry::lookup_qwen4_kernel_decl(name)?;
            let c = std::ffi::CString::new(name).ok()?;
            let mut f: CUfunction = core::ptr::null_mut();
            let rc = unsafe { (ctx.api.cuModuleGetFunction)(&mut f, module, c.as_ptr()) };
            if rc == 0 && !f.is_null() {
                Some(VerifiedCuFunction { func: f, decl })
            } else {
                None
            }
        };
        Some(Self {
            prep_summary_fp32: load("q4_bkv_prep_summary_fp32")?,
            assign_cosine: load("q4_bkv_assign_cosine")?,
            apply_merge: load("q4_bkv_apply_merge")?,
            shift_stage: load("q4_bkv_shift_stage")?,
            shift_commit: load("q4_bkv_shift_commit")?,
            qsa_attn_decode_bias: load("q4_qsa_attn_decode_bias")?,
            pf_qsa_flash_attn_bias: load("q4_pf_qsa_flash_attn_bias")?,
        })
    }
}

/// GPU-resident state for opt-in `S + M + W + H` Cosine KV Merging across Qwen4's 10 QSA layers.
pub(crate) struct Q4BoundedKvRuntime {
    pub(crate) frame: BoundedMergeFrame,
    /// Physical KV row capacity allocated (`frame.capacity() + 16` for alignment/spec headroom).
    pub(crate) phys_cap: usize,
    /// Current physical occupancy in `[0 .. frame.capacity()]`.
    pub(crate) eff_pos: usize,
    /// Number of compaction cycles completed.
    pub(crate) compactions: usize,
    /// Map from layer index `0..40` -> QSA index `0..10`.
    pub(crate) layer_to_qsa: [Option<usize>; super::Q4_LAYERS],
    /// Per-QSA-layer multiplicity `w_j` (`[phys_cap, 2]` FP32, initialized to `1.0`).
    pub(crate) slot_weight: Vec<DeviceBuf>,
    /// Per-QSA-layer attention logit bias `ln(w_j)` (`[phys_cap, 2]` FP32, initialized to `0.0`).
    pub(crate) slot_bias: Vec<DeviceBuf>,
    /// Shared scratch for cosine matching: `[2, M, 256]` FP32 (`2 MiB` @ `M = 1024`).
    pub(crate) d_sum_k_unit: DeviceBuf,
    /// Shared scratch for evicted token assignments: `[2, H]` I32 (`4 KiB`).
    pub(crate) d_best_j: DeviceBuf,
    /// Shared overlap-safe shift staging buffers: `[2, W, 256]` FP32 (`1 MiB` each @ `W = 512`).
    pub(crate) d_stage_k: DeviceBuf,
    pub(crate) d_stage_v: DeviceBuf,
    /// Device `[tok_id, eff_pos]` metadata for QSA decode kernels (keeps GDN `d_step_meta` logical).
    pub(crate) d_qsa_step_meta: DeviceBuf,
}

impl Q4BoundedKvRuntime {
    pub(crate) fn alloc(
        ctx: &Arc<CudaContextHandle>,
        frame: BoundedMergeFrame,
        phys_cap: usize,
        layers: &[super::Q4LayerGpu],
    ) -> Result<Self, String> {
        frame.validate()?;
        let min_phys = frame
            .checked_phys_cap()
            .ok_or_else(|| format!("Q4BoundedKvRuntime: frame {frame:?} phys_cap overflow"))?;
        if !crate::generated_low_ir::q4_bounded_kv_phys_cap_valid_1336_ir(
            phys_cap as u64,
            min_phys as u64,
            i32::MAX as u64,
        ) {
            return Err(format!(
                "Q4BoundedKvRuntime: invalid phys_cap={phys_cap} (expected [{min_phys} ..= {}])",
                i32::MAX
            ));
        }
        let mut layer_to_qsa = [None; super::Q4_LAYERS];
        let mut qsa_idx = 0usize;
        for (l, ly) in layers.iter().enumerate() {
            if matches!(ly.attn, AttnLayerGpu::Qsa { .. }) {
                layer_to_qsa[l] = Some(qsa_idx);
                qsa_idx += 1;
            }
        }
        debug_assert_eq!(qsa_idx, crate::generated_spec::Q4_QSA_LAYERS_1336_SSOT);

        let meta_elems = phys_cap
            .checked_mul(2)
            .ok_or("Q4BoundedKvRuntime: meta_elems overflow")?;
        let meta_bytes = BoundedMergeFrame::checked_alloc_bytes(phys_cap, 2, 1, 4)
            .ok_or("Q4BoundedKvRuntime: meta_bytes overflow")?;
        let sum_bytes = BoundedMergeFrame::checked_alloc_bytes(frame.summary_slots, 2, 256, 4)
            .ok_or("Q4BoundedKvRuntime: d_sum_k_unit overflow")?;
        let best_j_bytes = BoundedMergeFrame::checked_alloc_bytes(frame.headroom, 2, 1, 4)
            .ok_or("Q4BoundedKvRuntime: d_best_j overflow")?;
        let stage_bytes = BoundedMergeFrame::checked_alloc_bytes(frame.recent_window, 2, 256, 4)
            .ok_or("Q4BoundedKvRuntime: d_stage overflow")?;

        let ones = vec![1.0f32; meta_elems];
        let ones_bytes =
            unsafe { core::slice::from_raw_parts(ones.as_ptr().cast::<u8>(), meta_bytes) };
        let mut slot_weight = Vec::with_capacity(qsa_idx);
        let mut slot_bias = Vec::with_capacity(qsa_idx);
        for _ in 0..qsa_idx {
            slot_weight.push(DeviceBuf::from_host_bytes(ctx, ones_bytes)?);
            slot_bias.push(DeviceBuf::alloc_zeroed(ctx, meta_bytes)?);
        }

        let d_sum_k_unit = DeviceBuf::alloc_zeroed(ctx, sum_bytes)?;
        let d_best_j = DeviceBuf::alloc_zeroed(ctx, best_j_bytes)?;
        let d_stage_k = DeviceBuf::alloc_zeroed(ctx, stage_bytes)?;
        let d_stage_v = DeviceBuf::alloc_zeroed(ctx, stage_bytes)?;
        let d_qsa_step_meta = DeviceBuf::alloc_zeroed(ctx, 2 * 4)?;

        Ok(Self {
            frame,
            phys_cap,
            eff_pos: 0,
            compactions: 0,
            layer_to_qsa,
            slot_weight,
            slot_bias,
            d_sum_k_unit,
            d_best_j,
            d_stage_k,
            d_stage_v,
            d_qsa_step_meta,
        })
    }

    pub(crate) fn reset(&mut self, ctx: &CudaContextHandle) -> Result<(), String> {
        let ones = vec![1.0f32; self.phys_cap * 2];
        let ones_bytes =
            unsafe { core::slice::from_raw_parts(ones.as_ptr().cast::<u8>(), ones.len() * 4) };
        for w in &self.slot_weight {
            w.copy_from_host_bytes(ones_bytes)?;
        }
        for b in &self.slot_bias {
            unsafe {
                check_cu(
                    (ctx.api.cuMemsetD8Async)(b.ptr, 0, b.byte_len, ctx.compute_stream),
                    "zero q4 bkv slot_bias",
                )?;
            }
        }
        self.eff_pos = 0;
        self.compactions = 0;
        Ok(())
    }

    pub(crate) fn total_vram_bytes(&self) -> usize {
        let meta: usize = self
            .slot_weight
            .iter()
            .chain(self.slot_bias.iter())
            .map(|b| b.byte_len)
            .sum();
        meta + self.d_sum_k_unit.byte_len
            + self.d_best_j.byte_len
            + self.d_stage_k.byte_len
            + self.d_stage_v.byte_len
            + self.d_qsa_step_meta.byte_len
    }
}

/// Resolve opt-in `--bounded-kv` configuration for Qwen4-35B-A3B (`Off` by default).
pub(crate) fn resolve_qwen4_bounded_kv(
    max_ctx: usize,
) -> Result<Option<(BoundedMergeFrame, usize)>, String> {
    let mode = BoundedKvMode::from_env()?;
    if !mode.is_merge() {
        return Ok(None);
    }
    let frame = BoundedMergeFrame::from_env()?;
    let cap = frame
        .checked_capacity()
        .ok_or_else(|| format!("invalid BoundedMergeFrame {frame:?}: capacity overflow"))?;
    if !crate::generated_low_ir::q4_bounded_kv_should_enable_1336_ir(
        mode.is_merge(),
        max_ctx as u64,
        cap as u64,
    ) {
        return Ok(None);
    }
    let phys_cap = frame
        .checked_phys_cap()
        .ok_or_else(|| format!("invalid BoundedMergeFrame {frame:?}: phys_cap overflow"))?;
    Ok(Some((frame, phys_cap)))
}

impl Qwen4GpuEngine {
    /// Returns true when opt-in `--bounded-kv merge` is active on this Qwen4 engine.
    #[inline]
    pub fn bounded_kv_active(&self) -> bool {
        self.bounded_kv.is_some()
    }

    /// Physical QSA KV capacity in rows (`frame.capacity() + 16` when `--bounded-kv merge` is active,
    /// else `self.max_ctx`).
    #[inline]
    pub fn qsa_physical_kv_cap(&self) -> usize {
        self.bounded_kv
            .as_ref()
            .map_or(self.max_ctx, |b| b.phys_cap)
    }

    /// Returns `(eff_pos, compactions, kv_vram_bytes)` diagnostics when `--bounded-kv merge` is active.
    pub fn bounded_kv_stats(&self) -> Option<(usize, usize, usize)> {
        let bkv = self.bounded_kv.as_ref()?;
        let mut kv_bytes = bkv.total_vram_bytes();
        for ly in &self.layers {
            if let AttnLayerGpu::Qsa {
                k_cache,
                v_cache,
                k_scales,
                v_scales,
                ..
            } = &ly.attn
            {
                kv_bytes += k_cache.byte_len + v_cache.byte_len;
                if let Some(ks) = k_scales {
                    kv_bytes += ks.byte_len;
                }
                if let Some(vs) = v_scales {
                    kv_bytes += vs.byte_len;
                }
            }
        }
        Some((bkv.eff_pos, bkv.compactions, kv_bytes))
    }

    /// Upload `[tok_id, bkv.eff_pos]` into `bkv.d_qsa_step_meta` before QSA decode.
    pub(crate) fn sync_bkv_qsa_step_meta(&self, tok_id: u32) -> Result<(), String> {
        let Some(ref bkv) = self.bounded_kv else {
            return Ok(());
        };
        let pair = [tok_id as i32, bkv.eff_pos as i32];
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    bkv.d_qsa_step_meta.ptr,
                    pair.as_ptr().cast(),
                    8,
                    self.ctx.compute_stream,
                ),
                "HtoD(q4_bkv_qsa_step_meta)",
            )
        }
    }

    /// Compact all 10 QSA layers on GPU when `bkv.eff_pos >= bkv.frame.capacity()`:
    /// Cosine Merge `[S+M .. S+M+H)` -> `[S .. S+M)` + Rotary-Only ReAttention shift
    /// `[S+M+H .. S+M+W+H)` -> `[S+M .. S+M+W)` (`eff_pos` becomes `S + M + W`).
    pub(crate) fn compact_bounded_kv_if_full(&mut self) -> Result<(), String> {
        let need = self
            .bounded_kv
            .as_ref()
            .is_some_and(|b| b.eff_pos >= b.frame.capacity());
        if !need {
            return Ok(());
        }
        let fns = self
            .bkv_fns
            .as_ref()
            .ok_or("cubin lacks q4_bkv_* kernels required for --bounded-kv merge")?;
        let bkv = self.bounded_kv.as_ref().unwrap();
        let frame = bkv.frame;
        let mut s_i32 = i32::try_from(frame.sinks).map_err(|_| "bounded_kv sinks > i32::MAX")?;
        let mut m_i32 = i32::try_from(frame.summary_slots)
            .map_err(|_| "bounded_kv summary_slots > i32::MAX")?;
        let mut w_i32 = i32::try_from(frame.recent_window)
            .map_err(|_| "bounded_kv recent_window > i32::MAX")?;
        let mut h_i32 =
            i32::try_from(frame.headroom).map_err(|_| "bounded_kv headroom > i32::MAX")?;
        let m_u32 = u32::try_from(frame.summary_slots)
            .map_err(|_| "bounded_kv summary_slots > u32::MAX")?;
        let w_u32 = u32::try_from(frame.recent_window)
            .map_err(|_| "bounded_kv recent_window > u32::MAX")?;
        let h_u32 = u32::try_from(frame.headroom).map_err(|_| "bounded_kv headroom > u32::MAX")?;
        let mut kv_mode = self.kv_mode;
        let mut sum_u = bkv.d_sum_k_unit.ptr;
        let mut best_j = bkv.d_best_j.ptr;
        let mut stage_k = bkv.d_stage_k.ptr;
        let mut stage_v = bkv.d_stage_v.ptr;
        let mut ifr = self.inv_freq32.ptr;

        for (l, ly) in self.layers.iter().enumerate() {
            let AttnLayerGpu::Qsa {
                k_cache,
                v_cache,
                k_scales,
                v_scales,
                ..
            } = &ly.attn
            else {
                continue;
            };
            let qsa_idx = bkv.layer_to_qsa[l].expect("QSA layer index");
            let mut kc = k_cache.ptr;
            let mut vc = v_cache.ptr;
            let mut ks = k_scales.as_ref().map_or(0, |b| b.ptr);
            let mut vs = v_scales.as_ref().map_or(0, |b| b.ptr);
            let mut sw = bkv.slot_weight[qsa_idx].ptr;
            let mut sb = bkv.slot_bias[qsa_idx].ptr;

            // 1. Pre-normalize M summary keys to FP32 unit vectors
            {
                let mut a1: [*mut c_void; 6] = [
                    (&mut kc as *mut CUdeviceptr).cast(),
                    (&mut ks as *mut CUdeviceptr).cast(),
                    (&mut sum_u as *mut CUdeviceptr).cast(),
                    (&mut s_i32 as *mut i32).cast(),
                    (&mut m_i32 as *mut i32).cast(),
                    (&mut kv_mode as *mut i32).cast(),
                ];
                self.launch_pdl(fns.prep_summary_fp32, 2, m_u32, 256, &mut a1)?;
            }
            // 2. Cosine argmax assignment for H evicted tokens
            {
                let mut a2: [*mut c_void; 8] = [
                    (&mut kc as *mut CUdeviceptr).cast(),
                    (&mut ks as *mut CUdeviceptr).cast(),
                    (&mut sum_u as *mut CUdeviceptr).cast(),
                    (&mut best_j as *mut CUdeviceptr).cast(),
                    (&mut s_i32 as *mut i32).cast(),
                    (&mut m_i32 as *mut i32).cast(),
                    (&mut h_i32 as *mut i32).cast(),
                    (&mut kv_mode as *mut i32).cast(),
                ];
                self.launch_pdl(fns.assign_cosine, 2, h_u32.div_ceil(8), 256, &mut a2)?;
            }
            // 3. Deterministic multiplicity-weighted merge + slot_bias = ln(w_j)
            {
                let mut a3: [*mut c_void; 11] = [
                    (&mut kc as *mut CUdeviceptr).cast(),
                    (&mut vc as *mut CUdeviceptr).cast(),
                    (&mut ks as *mut CUdeviceptr).cast(),
                    (&mut vs as *mut CUdeviceptr).cast(),
                    (&mut sw as *mut CUdeviceptr).cast(),
                    (&mut sb as *mut CUdeviceptr).cast(),
                    (&mut best_j as *mut CUdeviceptr).cast(),
                    (&mut s_i32 as *mut i32).cast(),
                    (&mut m_i32 as *mut i32).cast(),
                    (&mut h_i32 as *mut i32).cast(),
                    (&mut kv_mode as *mut i32).cast(),
                ];
                self.launch_pdl(fns.apply_merge, 2, m_u32, 256, &mut a3)?;
            }
            // 4A. Stage shifted recent window with Rotary-Only ReAttention (-H on d < 64)
            {
                let mut a4: [*mut c_void; 12] = [
                    (&mut kc as *mut CUdeviceptr).cast(),
                    (&mut vc as *mut CUdeviceptr).cast(),
                    (&mut ks as *mut CUdeviceptr).cast(),
                    (&mut vs as *mut CUdeviceptr).cast(),
                    (&mut ifr as *mut CUdeviceptr).cast(),
                    (&mut stage_k as *mut CUdeviceptr).cast(),
                    (&mut stage_v as *mut CUdeviceptr).cast(),
                    (&mut s_i32 as *mut i32).cast(),
                    (&mut m_i32 as *mut i32).cast(),
                    (&mut w_i32 as *mut i32).cast(),
                    (&mut h_i32 as *mut i32).cast(),
                    (&mut kv_mode as *mut i32).cast(),
                ];
                self.launch_pdl(fns.shift_stage, 2, w_u32, 256, &mut a4)?;
            }
            // 4B. Commit staged shifted window into [S+M .. S+M+W)
            {
                let mut a5: [*mut c_void; 12] = [
                    (&mut kc as *mut CUdeviceptr).cast(),
                    (&mut vc as *mut CUdeviceptr).cast(),
                    (&mut ks as *mut CUdeviceptr).cast(),
                    (&mut vs as *mut CUdeviceptr).cast(),
                    (&mut sw as *mut CUdeviceptr).cast(),
                    (&mut sb as *mut CUdeviceptr).cast(),
                    (&mut stage_k as *mut CUdeviceptr).cast(),
                    (&mut stage_v as *mut CUdeviceptr).cast(),
                    (&mut s_i32 as *mut i32).cast(),
                    (&mut m_i32 as *mut i32).cast(),
                    (&mut w_i32 as *mut i32).cast(),
                    (&mut kv_mode as *mut i32).cast(),
                ];
                self.launch_pdl(fns.shift_commit, 2, w_u32, 256, &mut a5)?;
            }
        }
        if let Some(ref mut bkv_mut) = self.bounded_kv {
            bkv_mut.eff_pos = frame.post_compact_occ();
            bkv_mut.compactions += 1;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_launch_bkv_qsa_decode_bias(
        &self,
        l: usize,
        mut qo: CUdeviceptr,
        mut kc: CUdeviceptr,
        mut vc: CUdeviceptr,
        mut ks: CUdeviceptr,
        mut vs: CUdeviceptr,
        mut so: CUdeviceptr,
        mut sml: CUdeviceptr,
        mut sm: CUdeviceptr,
        mut ki8_attn: i32,
    ) -> Result<bool, String> {
        let (Some(ref bkv), Some(ref bfns)) = (&self.bounded_kv, &self.bkv_fns) else {
            return Ok(false);
        };
        let qsa_idx = bkv.layer_to_qsa[l].expect("QSA layer index");
        let mut sb_ptr = bkv.slot_bias[qsa_idx].ptr;
        let mut a2b: [*mut c_void; 10] = [
            (&mut qo as *mut CUdeviceptr).cast(),
            (&mut kc as *mut CUdeviceptr).cast(),
            (&mut vc as *mut CUdeviceptr).cast(),
            (&mut ks as *mut CUdeviceptr).cast(),
            (&mut vs as *mut CUdeviceptr).cast(),
            (&mut so as *mut CUdeviceptr).cast(),
            (&mut sml as *mut CUdeviceptr).cast(),
            (&mut sm as *mut CUdeviceptr).cast(),
            (&mut ki8_attn as *mut i32).cast(),
            (&mut sb_ptr as *mut CUdeviceptr).cast(),
        ];
        self.launch(bfns.qsa_attn_decode_bias, 2, 32, 256, &mut a2b)?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_launch_bkv_qsa_prefill_bias(
        &self,
        l: usize,
        mut qo: CUdeviceptr,
        mut qg: CUdeviceptr,
        mut kc: CUdeviceptr,
        mut vc: CUdeviceptr,
        mut ks: CUdeviceptr,
        mut vs: CUdeviceptr,
        mut ao: CUdeviceptr,
        mut sp: i32,
        mut bb: i32,
        mut ki8: i32,
        b: usize,
    ) -> Result<bool, String> {
        let (Some(ref bkv), Some(ref bfns)) = (&self.bounded_kv, &self.bkv_fns) else {
            return Ok(false);
        };
        let qsa_idx = bkv.layer_to_qsa[l].expect("QSA layer index");
        let mut sb_ptr = bkv.slot_bias[qsa_idx].ptr;
        let mut ab: [*mut c_void; 11] = [
            (&mut qo as *mut CUdeviceptr).cast(),
            (&mut qg as *mut CUdeviceptr).cast(),
            (&mut kc as *mut CUdeviceptr).cast(),
            (&mut vc as *mut CUdeviceptr).cast(),
            (&mut ks as *mut CUdeviceptr).cast(),
            (&mut vs as *mut CUdeviceptr).cast(),
            (&mut sb_ptr as *mut CUdeviceptr).cast(),
            (&mut ao as *mut CUdeviceptr).cast(),
            (&mut sp as *mut i32).cast(),
            (&mut bb as *mut i32).cast(),
            (&mut ki8 as *mut i32).cast(),
        ];
        self.launch_pdl(bfns.pf_qsa_flash_attn_bias, 2, b as u32, 256, &mut ab)?;
        Ok(true)
    }
}
