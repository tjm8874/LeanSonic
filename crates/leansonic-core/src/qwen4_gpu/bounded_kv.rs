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
pub(super) struct Q4BoundedKvFns {
    pub(super) prep_summary_fp32: VerifiedCuFunction,
    pub(super) assign_cosine: VerifiedCuFunction,
    pub(super) apply_merge: VerifiedCuFunction,
    pub(super) shift_stage: VerifiedCuFunction,
    pub(super) shift_commit: VerifiedCuFunction,
    pub(super) qsa_attn_decode_bias: VerifiedCuFunction,
    pub(super) pf_qsa_flash_attn_bias: VerifiedCuFunction,
}

impl Q4BoundedKvFns {
    pub(super) fn try_load(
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
pub(super) struct Q4BoundedKvRuntime {
    pub(super) frame: BoundedMergeFrame,
    /// Physical KV row capacity allocated (`frame.capacity() + 16` for alignment/spec headroom).
    pub(super) phys_cap: usize,
    /// Current physical occupancy in `[0 .. frame.capacity()]`.
    pub(super) eff_pos: usize,
    /// Number of compaction cycles completed.
    pub(super) compactions: usize,
    /// Map from layer index `0..40` -> QSA index `0..10`.
    pub(super) layer_to_qsa: [Option<usize>; super::Q4_LAYERS],
    /// Per-QSA-layer multiplicity `w_j` (`[phys_cap, 2]` FP32, initialized to `1.0`).
    pub(super) slot_weight: Vec<DeviceBuf>,
    /// Per-QSA-layer attention logit bias `ln(w_j)` (`[phys_cap, 2]` FP32, initialized to `0.0`).
    pub(super) slot_bias: Vec<DeviceBuf>,
    /// Shared scratch for cosine matching: `[2, M, 256]` FP32 (`2 MiB` @ `M = 1024`).
    pub(super) d_sum_k_unit: DeviceBuf,
    /// Shared scratch for evicted token assignments: `[2, H]` I32 (`4 KiB`).
    pub(super) d_best_j: DeviceBuf,
    /// Shared overlap-safe shift staging buffers: `[2, W, 256]` FP32 (`1 MiB` each @ `W = 512`).
    pub(super) d_stage_k: DeviceBuf,
    pub(super) d_stage_v: DeviceBuf,
    /// Device `[tok_id, eff_pos]` metadata for QSA decode kernels (keeps GDN `d_step_meta` logical).
    pub(super) d_qsa_step_meta: DeviceBuf,
}

impl Q4BoundedKvRuntime {
    pub(super) fn alloc(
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

    pub(super) fn reset(&mut self, ctx: &CudaContextHandle) -> Result<(), String> {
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

    pub(super) fn total_vram_bytes(&self) -> usize {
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
pub(super) fn resolve_qwen4_bounded_kv(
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
    pub(super) fn sync_bkv_qsa_step_meta(&self, tok_id: u32) -> Result<(), String> {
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
    pub(super) fn compact_bounded_kv_if_full(&mut self) -> Result<(), String> {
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
    pub(super) fn try_launch_bkv_qsa_decode_bias(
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
    pub(super) fn try_launch_bkv_qsa_prefill_bias(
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

#[cfg(test)]
mod gpu_tests {
    use super::*;
    use crate::bounded_kv_merge::{attention_with_slot_bias_f64_ref, BoundedMergeCpuRef};
    use crate::cuda_ffi::{compile_cuda_to_ptx_nvrtc, CUmodule};
    use crate::qwen4_gpu::{inline_qwen4_cuda, CUDA_QWEN4_SRC};

    fn load_q4_module(ctx: &Arc<CudaContextHandle>) -> Result<CUmodule, String> {
        let src = inline_qwen4_cuda(CUDA_QWEN4_SRC);
        let arch = match ctx.compute_capability() {
            Some((12, 1)) => "sm_121a",
            _ => "sm_120a",
        };
        let ptx = compile_cuda_to_ptx_nvrtc(&src, arch)?;
        let mut module: CUmodule = core::ptr::null_mut();
        unsafe {
            check_cu(
                (ctx.api.cuModuleLoadData)(&mut module, ptx.as_ptr().cast()),
                "cuModuleLoadData(qwen4_bkv_test)",
            )?;
        }
        Ok(module)
    }

    fn f32_to_f16_bits(x: f32) -> u16 {
        let bits = x.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32;
        let frac = bits & 0x7F_FFFF;
        if exp == 255 {
            return sign | 0x7C00 | if frac != 0 { 0x0200 } else { 0 };
        }
        let new_exp = exp - 127 + 15;
        if new_exp >= 31 {
            return sign | 0x7C00;
        }
        if new_exp <= 0 {
            return sign;
        }
        let round = (frac + 0x1000) >> 13;
        if round >= 0x400 {
            sign | (((new_exp + 1) as u16) << 10)
        } else {
            sign | ((new_exp as u16) << 10) | (round as u16)
        }
    }

    fn f16_bits_to_f32(h: u16) -> f32 {
        let sign = ((h & 0x8000) as u32) << 16;
        let exp = ((h >> 10) & 0x1F) as i32;
        let frac = (h & 0x03FF) as u32;
        if exp == 0 {
            if frac == 0 {
                return f32::from_bits(sign);
            }
            let val = (frac as f32) * 2.0f32.powi(-24);
            return if sign != 0 { -val } else { val };
        }
        if exp == 31 {
            return f32::from_bits(sign | 0x7F80_0000 | (frac << 13));
        }
        let f_exp = ((exp - 15 + 127) as u32) << 23;
        f32::from_bits(sign | f_exp | (frac << 13))
    }

    /// Gate 3 + Gate 5 Blackwell GPU Differential Parity & `compute-sanitizer` test (`#871`):
    /// 1. Verifies `q4_qsa_attn_decode_bias` + `q4_qsa_attn_reduce` AND `q4_pf_qsa_flash_attn_bias`
    ///    with non-uniform `slot_bias = ln(w_j)` against `f64` oracle (`max_abs < 2e-3` FP16).
    /// 2. Verifies full GPU compaction (`prep -> assign -> apply_merge -> shift_stage -> shift_commit`)
    ///    against `BoundedMergeCpuRef` (multiplicity conservation, `log(w_j)` bias, bit-exact NoPE
    ///    `[64..256)` invariance across Rotary-Only ReAttention).
    /// 3. When `LEANSONIC_TEST_PLANTED_FAULT_871=1`, triggers an intentional OOB `slot_bias` read so
    ///    `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77` proves red-control
    ///    fault detection (exit 77).
    #[test]
    #[ignore]
    fn q4_bounded_kv_slot_bias_diff_and_memcheck_871() {
        let ctx = CudaContextHandle::init(0).expect("CUDA context");
        let module = load_q4_module(&ctx).expect("load qwen4 module");
        let fns = Q4BoundedKvFns::try_load(&ctx, module).expect("load q4_bkv_* fns");
        let reduce_fn = {
            let decl = launch_registry::lookup_qwen4_kernel_decl("q4_qsa_attn_reduce")
                .expect("q4_qsa_attn_reduce decl");
            let c = std::ffi::CString::new("q4_qsa_attn_reduce").unwrap();
            let mut f: CUfunction = core::ptr::null_mut();
            unsafe {
                check_cu(
                    (ctx.api.cuModuleGetFunction)(&mut f, module, c.as_ptr()),
                    "get q4_qsa_attn_reduce",
                )
                .unwrap();
            }
            VerifiedCuFunction { func: f, decl }
        };

        let frame = BoundedMergeFrame {
            sinks: 8,
            summary_slots: 32,
            recent_window: 16,
            headroom: 16,
        };
        let cap = frame.capacity(); // 72
        let inv_freq: Vec<f32> = (0..32)
            .map(|i| 1.0f32 / 1_000_000.0f32.powf((2 * i) as f32 / 64.0))
            .collect();

        // Populate 72 FP16 tokens identically on CPU ref and GPU
        let mut cpu = BoundedMergeCpuRef::new(frame, 2, 256, 64);
        let mut k_f16 = vec![0u16; cap * 2 * 256];
        let mut v_f16 = vec![0u16; cap * 2 * 256];
        for t in 0..cap {
            let mut k_row = vec![0.0f32; 2 * 256];
            let mut v_row = vec![0.0f32; 2 * 256];
            for h in 0..2 {
                for d in 0..256 {
                    let kv = (((t * 17 + h * 31 + d * 7) % 113) as f32 - 56.0) * 0.015;
                    let vv = (((t * 13 + h * 19 + d * 11) % 97) as f32 - 48.0) * 0.015;
                    let kh = f32_to_f16_bits(kv);
                    let vh = f32_to_f16_bits(vv);
                    k_f16[(t * 2 + h) * 256 + d] = kh;
                    v_f16[(t * 2 + h) * 256 + d] = vh;
                    k_row[h * 256 + d] = f16_bits_to_f32(kh);
                    v_row[h * 256 + d] = f16_bits_to_f32(vh);
                }
            }
            cpu.append_token(&k_row, &v_row, &inv_freq);
        }

        // Upload to GPU & execute 1 full compaction cycle
        let d_k = DeviceBuf::from_host_bytes(&ctx, unsafe {
            core::slice::from_raw_parts(k_f16.as_ptr().cast::<u8>(), k_f16.len() * 2)
        })
        .unwrap();
        let d_v = DeviceBuf::from_host_bytes(&ctx, unsafe {
            core::slice::from_raw_parts(v_f16.as_ptr().cast::<u8>(), v_f16.len() * 2)
        })
        .unwrap();
        let ones = vec![1.0f32; cap * 2];
        let d_sw = DeviceBuf::from_host_bytes(&ctx, unsafe {
            core::slice::from_raw_parts(ones.as_ptr().cast::<u8>(), ones.len() * 4)
        })
        .unwrap();
        let d_sb = DeviceBuf::alloc_zeroed(&ctx, cap * 2 * 4).unwrap();
        let d_ifr = DeviceBuf::from_host_bytes(&ctx, unsafe {
            core::slice::from_raw_parts(inv_freq.as_ptr().cast::<u8>(), inv_freq.len() * 4)
        })
        .unwrap();
        let d_sum_u = DeviceBuf::alloc_zeroed(&ctx, 2 * frame.summary_slots * 256 * 4).unwrap();
        let d_best_j = DeviceBuf::alloc_zeroed(&ctx, 2 * frame.headroom * 4).unwrap();
        let d_stg_k = DeviceBuf::alloc_zeroed(&ctx, 2 * frame.recent_window * 256 * 4).unwrap();
        let d_stg_v = DeviceBuf::alloc_zeroed(&ctx, 2 * frame.recent_window * 256 * 4).unwrap();

        let launch =
            |f: VerifiedCuFunction, gx: u32, gy: u32, bx: u32, args: &mut [*mut c_void]| {
                let _contract = f.build_contract((gx, gy, 1), bx, 0, false).unwrap();
                unsafe {
                    check_cu(
                        (ctx.api.cuLaunchKernel)(
                            f.func,
                            gx,
                            gy,
                            1,
                            bx,
                            1,
                            1,
                            0,
                            ctx.compute_stream,
                            args.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "launch q4 bkv test",
                    )
                    .unwrap();
                }
            };

        let mut kc = d_k.ptr;
        let mut vc = d_v.ptr;
        let mut ks = 0u64;
        let mut vs = 0u64;
        let mut sw = d_sw.ptr;
        let mut sb = d_sb.ptr;
        let mut sum_u = d_sum_u.ptr;
        let mut bj = d_best_j.ptr;
        let mut sk = d_stg_k.ptr;
        let mut sv = d_stg_v.ptr;
        let mut ifr = d_ifr.ptr;
        let mut s_i = frame.sinks as i32;
        let mut m_i = frame.summary_slots as i32;
        let mut w_i = frame.recent_window as i32;
        let mut h_i = frame.headroom as i32;
        let mut kv_mode = 0i32;

        let mut a1: [*mut c_void; 6] = [
            (&mut kc as *mut _) as *mut c_void,
            (&mut ks as *mut _) as *mut c_void,
            (&mut sum_u as *mut _) as *mut c_void,
            (&mut s_i as *mut _) as *mut c_void,
            (&mut m_i as *mut _) as *mut c_void,
            (&mut kv_mode as *mut _) as *mut c_void,
        ];
        launch(
            fns.prep_summary_fp32,
            2,
            frame.summary_slots as u32,
            256,
            &mut a1,
        );

        let mut a2: [*mut c_void; 8] = [
            (&mut kc as *mut _) as *mut c_void,
            (&mut ks as *mut _) as *mut c_void,
            (&mut sum_u as *mut _) as *mut c_void,
            (&mut bj as *mut _) as *mut c_void,
            (&mut s_i as *mut _) as *mut c_void,
            (&mut m_i as *mut _) as *mut c_void,
            (&mut h_i as *mut _) as *mut c_void,
            (&mut kv_mode as *mut _) as *mut c_void,
        ];
        launch(
            fns.assign_cosine,
            2,
            (frame.headroom as u32).div_ceil(8),
            256,
            &mut a2,
        );

        let mut a3: [*mut c_void; 11] = [
            (&mut kc as *mut _) as *mut c_void,
            (&mut vc as *mut _) as *mut c_void,
            (&mut ks as *mut _) as *mut c_void,
            (&mut vs as *mut _) as *mut c_void,
            (&mut sw as *mut _) as *mut c_void,
            (&mut sb as *mut _) as *mut c_void,
            (&mut bj as *mut _) as *mut c_void,
            (&mut s_i as *mut _) as *mut c_void,
            (&mut m_i as *mut _) as *mut c_void,
            (&mut h_i as *mut _) as *mut c_void,
            (&mut kv_mode as *mut _) as *mut c_void,
        ];
        launch(fns.apply_merge, 2, frame.summary_slots as u32, 256, &mut a3);

        let mut a4: [*mut c_void; 12] = [
            (&mut kc as *mut _) as *mut c_void,
            (&mut vc as *mut _) as *mut c_void,
            (&mut ks as *mut _) as *mut c_void,
            (&mut vs as *mut _) as *mut c_void,
            (&mut ifr as *mut _) as *mut c_void,
            (&mut sk as *mut _) as *mut c_void,
            (&mut sv as *mut _) as *mut c_void,
            (&mut s_i as *mut _) as *mut c_void,
            (&mut m_i as *mut _) as *mut c_void,
            (&mut w_i as *mut _) as *mut c_void,
            (&mut h_i as *mut _) as *mut c_void,
            (&mut kv_mode as *mut _) as *mut c_void,
        ];
        launch(fns.shift_stage, 2, frame.recent_window as u32, 256, &mut a4);

        let mut a5: [*mut c_void; 12] = [
            (&mut kc as *mut _) as *mut c_void,
            (&mut vc as *mut _) as *mut c_void,
            (&mut ks as *mut _) as *mut c_void,
            (&mut vs as *mut _) as *mut c_void,
            (&mut sw as *mut _) as *mut c_void,
            (&mut sb as *mut _) as *mut c_void,
            (&mut sk as *mut _) as *mut c_void,
            (&mut sv as *mut _) as *mut c_void,
            (&mut s_i as *mut _) as *mut c_void,
            (&mut m_i as *mut _) as *mut c_void,
            (&mut w_i as *mut _) as *mut c_void,
            (&mut kv_mode as *mut _) as *mut c_void,
        ];
        launch(
            fns.shift_commit,
            2,
            frame.recent_window as u32,
            256,
            &mut a5,
        );
        ctx.sync_compute().unwrap();

        // CPU reference already auto-compacted on token `cap` (#887); verify exact multiplicity + NoPE!
        assert_eq!(cpu.compactions, 1);
        assert_eq!(cpu.eff_pos, frame.post_compact_occ());
        let mut gpu_sw = vec![0.0f32; cap * 2];
        let mut gpu_sb = vec![0.0f32; cap * 2];
        d_sw.copy_to_host_f32(&mut gpu_sw).unwrap();
        d_sb.copy_to_host_f32(&mut gpu_sb).unwrap();

        let expected_sum = (frame.summary_slots + frame.headroom) as f64;
        for hkv in 0..2 {
            let sum_w: f64 = (0..frame.summary_slots)
                .map(|j| gpu_sw[(frame.sinks + j) * 2 + hkv] as f64)
                .sum();
            assert!(
                (sum_w - expected_sum).abs() < 1e-5,
                "GPU head {hkv} multiplicity sum {sum_w} != {expected_sum}"
            );
            for j in 0..frame.summary_slots {
                let idx = (frame.sinks + j) * 2 + hkv;
                assert!((gpu_sb[idx] - gpu_sw[idx].ln()).abs() < 1e-5);
            }
        }

        // Verify bit-exact NoPE `[64..256)` preservation after Rotary-Only ReAttention shift!
        let mut gpu_k_after = vec![0u16; cap * 2 * 256];
        let mut gpu_v_after = vec![0u16; cap * 2 * 256];
        unsafe {
            check_cu(
                (ctx.api.cuMemcpyDtoH_v2)(
                    gpu_k_after.as_mut_ptr().cast(),
                    d_k.ptr,
                    gpu_k_after.len() * 2,
                ),
                "DtoH(k_after)",
            )
            .unwrap();
            check_cu(
                (ctx.api.cuMemcpyDtoH_v2)(
                    gpu_v_after.as_mut_ptr().cast(),
                    d_v.ptr,
                    gpu_v_after.len() * 2,
                ),
                "DtoH(v_after)",
            )
            .unwrap();
        }
        for i in 0..frame.recent_window {
            let src = frame.sinks + frame.summary_slots + frame.headroom + i;
            let dst = frame.sinks + frame.summary_slots + i;
            for hkv in 0..2 {
                for d in 64..256 {
                    assert_eq!(
                        gpu_k_after[(dst * 2 + hkv) * 256 + d],
                        k_f16[(src * 2 + hkv) * 256 + d],
                        "NoPE dim {d} modified by Rotary-Only ReAttention!"
                    );
                }
            }
        }

        // Gate 3: Differential parity of `q4_qsa_attn_decode_bias` & `q4_pf_qsa_flash_attn_bias` vs f64 oracle!
        let eff_len = frame.post_compact_occ(); // 56
        let q_vec: Vec<f32> = (0..16 * 256)
            .map(|i| (((i * 29 + 7) % 83) as f32 - 41.0) * 0.02)
            .collect();
        let q_gate: Vec<f32> = vec![1.0f32; 16 * 256];
        let d_q = DeviceBuf::from_host_bytes(&ctx, unsafe {
            core::slice::from_raw_parts(q_vec.as_ptr().cast::<u8>(), q_vec.len() * 4)
        })
        .unwrap();
        let d_qg = DeviceBuf::from_host_bytes(&ctx, unsafe {
            core::slice::from_raw_parts(q_gate.as_ptr().cast::<u8>(), q_gate.len() * 4)
        })
        .unwrap();
        let d_so = DeviceBuf::alloc_zeroed(&ctx, 32 * 16 * 256 * 4).unwrap();
        let d_sml = DeviceBuf::alloc_zeroed(&ctx, 32 * 16 * 2 * 4).unwrap();
        let d_out = DeviceBuf::alloc_zeroed(&ctx, 16 * 256 * 4).unwrap();

        let planted_fault = std::env::var("LEANSONIC_TEST_PLANTED_FAULT_871")
            .ok()
            .as_deref()
            == Some("1");
        let meta_pos = if planted_fault {
            (cap + 512) as i32
        } else {
            (eff_len - 1) as i32
        };
        let meta = [0i32, meta_pos];
        let d_sm = DeviceBuf::from_host_bytes(&ctx, unsafe {
            core::slice::from_raw_parts(meta.as_ptr().cast::<u8>(), 8)
        })
        .unwrap();

        let mut qo = d_q.ptr;
        let mut qg = d_qg.ptr;
        let mut so = d_so.ptr;
        let mut sml = d_sml.ptr;
        let mut sm = d_sm.ptr;
        let mut out_p = d_out.ptr;
        let mut ki8_attn = 0i32;
        let mut ab: [*mut c_void; 10] = [
            (&mut qo as *mut _) as *mut c_void,
            (&mut kc as *mut _) as *mut c_void,
            (&mut vc as *mut _) as *mut c_void,
            (&mut ks as *mut _) as *mut c_void,
            (&mut vs as *mut _) as *mut c_void,
            (&mut so as *mut _) as *mut c_void,
            (&mut sml as *mut _) as *mut c_void,
            (&mut sm as *mut _) as *mut c_void,
            (&mut ki8_attn as *mut _) as *mut c_void,
            (&mut sb as *mut _) as *mut c_void,
        ];
        launch(fns.qsa_attn_decode_bias, 2, 32, 256, &mut ab);

        let mut oq_null = 0u64;
        let mut osc_null = 0u64;
        let mut r_flags = 32i32;
        let mut ar: [*mut c_void; 7] = [
            (&mut so as *mut _) as *mut c_void,
            (&mut sml as *mut _) as *mut c_void,
            (&mut qg as *mut _) as *mut c_void,
            (&mut out_p as *mut _) as *mut c_void,
            (&mut oq_null as *mut _) as *mut c_void,
            (&mut osc_null as *mut _) as *mut c_void,
            (&mut r_flags as *mut _) as *mut c_void,
        ];
        launch(reduce_fn, 16, 1, 256, &mut ar);
        ctx.sync_compute().unwrap();

        if planted_fault {
            return;
        }

        let mut gpu_dec_out = vec![0.0f32; 16 * 256];
        d_out.copy_to_host_f32(&mut gpu_dec_out).unwrap();

        // Also test `q4_pf_qsa_flash_attn_bias` on the same single query at `start_pos = eff_len - 1`
        let d_pf_out = DeviceBuf::alloc_zeroed(&ctx, 16 * 256 * 4).unwrap();
        let mut pf_out_p = d_pf_out.ptr;
        let mut sp_i = (eff_len - 1) as i32;
        let mut bb_i = 1i32;
        let mut apf: [*mut c_void; 11] = [
            (&mut qo as *mut _) as *mut c_void,
            (&mut qg as *mut _) as *mut c_void,
            (&mut kc as *mut _) as *mut c_void,
            (&mut vc as *mut _) as *mut c_void,
            (&mut ks as *mut _) as *mut c_void,
            (&mut vs as *mut _) as *mut c_void,
            (&mut sb as *mut _) as *mut c_void,
            (&mut pf_out_p as *mut _) as *mut c_void,
            (&mut sp_i as *mut _) as *mut c_void,
            (&mut bb_i as *mut _) as *mut c_void,
            (&mut kv_mode as *mut _) as *mut c_void,
        ];
        launch(fns.pf_qsa_flash_attn_bias, 2, 1, 256, &mut apf);
        ctx.sync_compute().unwrap();
        let mut gpu_pf_out = vec![0.0f32; 16 * 256];
        d_pf_out.copy_to_host_f32(&mut gpu_pf_out).unwrap();

        // Build exact f64 reference over the exact GPU FP16 cache + GPU slot_bias
        let k_f32: Vec<f32> = gpu_k_after.iter().map(|&h| f16_bits_to_f32(h)).collect();
        let v_f32: Vec<f32> = gpu_v_after.iter().map(|&h| f16_bits_to_f32(h)).collect();
        let ref_out = attention_with_slot_bias_f64_ref(
            &q_vec,
            &k_f32,
            &v_f32,
            Some(&gpu_sb),
            eff_len,
            16,
            2,
            256,
            0.0625,
        );

        let dec_err = gpu_dec_out
            .iter()
            .zip(ref_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let pf_err = gpu_pf_out
            .iter()
            .zip(ref_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!(
            "[#871 Gate 3 Qwen4] eff_len={eff_len} decode_bias_max_err={dec_err:.3e} prefill_bias_max_err={pf_err:.3e}"
        );
        assert!(dec_err < 1e-4, "decode_bias diff too large: {dec_err}");
        assert!(pf_err < 1e-4, "prefill_bias diff too large: {pf_err}");

        // Gate 3 (#888): Qwen4 INT8 (`kv_mode = 1`) shared-scale requantization counterexample!
        // Vector `K[0]=127, K[32]=127, K[64]=100`, `scale=1.0`, `delta_pos=-512`:
        // 1. After `q4_bkv_shift_stage`, FP32 staged NoPE `stage_k[64]` is BIT-EXACT `100.0`.
        // 2. After `q4_bkv_shift_commit` (`kv_mode = 1`), shared FP16 scale increases from `1.0`
        //    to `~1.076171875` (`|k'[32]|/127`), so `K[64]` requantizes (`100 -> 93`) with
        //    reconstructed error `|93 * new_scale - 100.0| <= 0.5 * new_scale` (half-LSB bound).
        // 3. On head 1 (`K[0]=10, K[32]=10, K[64]=127`, `scale=1.0`), `kmax` is unchanged (`127.0`),
        //    so `K[64]` remains bit-exact `127` with `new_scale == 1.0`.
        {
            let i8_frame = BoundedMergeFrame {
                sinks: 2,
                summary_slots: 2,
                recent_window: 1,
                headroom: 512,
            };
            let i8_cap = i8_frame.capacity(); // 517
            let src_slot = i8_frame.sinks + i8_frame.summary_slots + i8_frame.headroom; // 516
            let dst_slot = i8_frame.sinks + i8_frame.summary_slots; // 4

            let mut k_i8 = vec![0i8; i8_cap * 2 * 256];
            let v_i8 = vec![0i8; i8_cap * 2 * 256];
            let mut k_sc = vec![f32_to_f16_bits(1.0); i8_cap * 2];
            let v_sc = vec![f32_to_f16_bits(1.0); i8_cap * 2];

            // Head 0: `#888`/`#893` counterexample (`K[0]=127, K[32]=127, K[64]=100, K[65]=120`, `scale=1.0`)
            let h0_base = (src_slot * 2) * 256;
            k_i8[h0_base] = 127;
            k_i8[h0_base + 32] = 127;
            k_i8[h0_base + 64] = 100;
            k_i8[h0_base + 65] = 120;
            // Head 1: unchanged-scale control (`K[0]=10, K[32]=10, K[64]=127`, `scale=1.0`)
            let h1_base = (src_slot * 2 + 1) * 256;
            k_i8[h1_base] = 10;
            k_i8[h1_base + 32] = 10;
            k_i8[h1_base + 64] = 127;
            k_sc[src_slot * 2] = f32_to_f16_bits(1.0);
            k_sc[src_slot * 2 + 1] = f32_to_f16_bits(1.0);

            let d_ki8 = DeviceBuf::from_host_bytes(&ctx, unsafe {
                core::slice::from_raw_parts(k_i8.as_ptr().cast::<u8>(), k_i8.len())
            })
            .unwrap();
            let d_vi8 = DeviceBuf::from_host_bytes(&ctx, unsafe {
                core::slice::from_raw_parts(v_i8.as_ptr().cast::<u8>(), v_i8.len())
            })
            .unwrap();
            let d_ksc = DeviceBuf::from_host_bytes(&ctx, unsafe {
                core::slice::from_raw_parts(k_sc.as_ptr().cast::<u8>(), k_sc.len() * 2)
            })
            .unwrap();
            let d_vsc = DeviceBuf::from_host_bytes(&ctx, unsafe {
                core::slice::from_raw_parts(v_sc.as_ptr().cast::<u8>(), v_sc.len() * 2)
            })
            .unwrap();
            let d_sw8 = DeviceBuf::alloc_zeroed(&ctx, i8_cap * 2 * 4).unwrap();
            let d_sb8 = DeviceBuf::alloc_zeroed(&ctx, i8_cap * 2 * 4).unwrap();
            let d_sk8 = DeviceBuf::alloc_zeroed(&ctx, 2 * 256 * 4).unwrap();
            let d_sv8 = DeviceBuf::alloc_zeroed(&ctx, 2 * 256 * 4).unwrap();

            let mut kc8 = d_ki8.ptr;
            let mut vc8 = d_vi8.ptr;
            let mut ks8 = d_ksc.ptr;
            let mut vs8 = d_vsc.ptr;
            let mut sw8 = d_sw8.ptr;
            let mut sb8 = d_sb8.ptr;
            let mut sk8 = d_sk8.ptr;
            let mut sv8 = d_sv8.ptr;
            let mut s8 = i8_frame.sinks as i32;
            let mut m8 = i8_frame.summary_slots as i32;
            let mut w8 = i8_frame.recent_window as i32;
            let mut h8 = i8_frame.headroom as i32;
            let mut km8 = 1i32;

            let mut stg_args: [*mut c_void; 12] = [
                (&mut kc8 as *mut _) as *mut c_void,
                (&mut vc8 as *mut _) as *mut c_void,
                (&mut ks8 as *mut _) as *mut c_void,
                (&mut vs8 as *mut _) as *mut c_void,
                (&mut ifr as *mut _) as *mut c_void,
                (&mut sk8 as *mut _) as *mut c_void,
                (&mut sv8 as *mut _) as *mut c_void,
                (&mut s8 as *mut _) as *mut c_void,
                (&mut m8 as *mut _) as *mut c_void,
                (&mut w8 as *mut _) as *mut c_void,
                (&mut h8 as *mut _) as *mut c_void,
                (&mut km8 as *mut _) as *mut c_void,
            ];
            launch(fns.shift_stage, 2, 1, 256, &mut stg_args);

            let mut cmt_args: [*mut c_void; 12] = [
                (&mut kc8 as *mut _) as *mut c_void,
                (&mut vc8 as *mut _) as *mut c_void,
                (&mut ks8 as *mut _) as *mut c_void,
                (&mut vs8 as *mut _) as *mut c_void,
                (&mut sw8 as *mut _) as *mut c_void,
                (&mut sb8 as *mut _) as *mut c_void,
                (&mut sk8 as *mut _) as *mut c_void,
                (&mut sv8 as *mut _) as *mut c_void,
                (&mut s8 as *mut _) as *mut c_void,
                (&mut m8 as *mut _) as *mut c_void,
                (&mut w8 as *mut _) as *mut c_void,
                (&mut km8 as *mut _) as *mut c_void,
            ];
            launch(fns.shift_commit, 2, 1, 256, &mut cmt_args);
            ctx.sync_compute().unwrap();

            let mut stage_k_host = vec![0.0f32; 2 * 256];
            d_sk8.copy_to_host_f32(&mut stage_k_host).unwrap();
            // FP32 staged NoPE coords [64], [65] are BIT-EXACT after rotary-only shift!
            assert_eq!(stage_k_host[64].to_bits(), 100.0f32.to_bits());
            assert_eq!(stage_k_host[65].to_bits(), 120.0f32.to_bits());
            assert!(
                stage_k_host[32].abs() > 136.0,
                "expected rotated K[32] magnitude > 136, got {}",
                stage_k_host[32]
            );

            let mut k_i8_after = vec![0i8; i8_cap * 2 * 256];
            let mut k_sc_after = vec![0u16; i8_cap * 2];
            unsafe {
                check_cu(
                    (ctx.api.cuMemcpyDtoH_v2)(
                        k_i8_after.as_mut_ptr().cast(),
                        d_ki8.ptr,
                        k_i8_after.len(),
                    ),
                    "DtoH(k_i8_after_888)",
                )
                .unwrap();
                check_cu(
                    (ctx.api.cuMemcpyDtoH_v2)(
                        k_sc_after.as_mut_ptr().cast(),
                        d_ksc.ptr,
                        k_sc_after.len() * 2,
                    ),
                    "DtoH(k_sc_after_888)",
                )
                .unwrap();
            }

            // Head 0: shared FP16 scale increased; verify BOTH K[64]=100 and K[65]=120 against
            // exact `#893` triangle bound `0.5 * s_ideal + |q| * |s_saved - s_ideal| + arith_eps`!
            let dst_h0 = (dst_slot * 2) * 256;
            let kmax_h0 = stage_k_host[..256]
                .iter()
                .map(|v| v.abs())
                .fold(1e-6f32, f32::max);
            let s_ideal_h0 = kmax_h0 / 127.0;
            let new_scale_h0 = f16_bits_to_f32(k_sc_after[dst_slot * 2]);
            let delta_s_h0 = (new_scale_h0 - s_ideal_h0).abs();

            let q_nope_64 = k_i8_after[dst_h0 + 64];
            let recon_64 = (q_nope_64 as f32) * new_scale_h0;
            let abs_err_64 = (recon_64 - 100.0).abs();
            let bound_64 = 0.5 * s_ideal_h0 + (q_nope_64.unsigned_abs() as f32) * delta_s_h0 + 1e-4;

            let q_nope_65 = k_i8_after[dst_h0 + 65];
            let recon_65 = (q_nope_65 as f32) * new_scale_h0;
            let abs_err_65 = (recon_65 - 120.0).abs();
            let bound_65 = 0.5 * s_ideal_h0 + (q_nope_65.unsigned_abs() as f32) * delta_s_h0 + 1e-4;

            println!(
                "[#888/#893 Gate 3 INT8] h0: s_ideal={s_ideal_h0:.9} s_saved={new_scale_h0:.9} | K[64]: q={q_nope_64} recon={recon_64:.9} err={abs_err_64:.6} <= {bound_64:.6} | K[65]: q={q_nope_65} recon={recon_65:.9} err={abs_err_65:.6} > half_lsb={:.6}, <= {bound_65:.6}",
                0.5 * new_scale_h0
            );
            assert!(new_scale_h0 > 1.07 && new_scale_h0 < 1.08);
            assert_eq!(q_nope_64, 93);
            assert_eq!(q_nope_65, 111);
            assert!(abs_err_64 <= 0.5 * new_scale_h0);
            assert!(abs_err_65 > 0.5 * new_scale_h0);
            assert!(
                abs_err_64 <= bound_64 && abs_err_65 <= bound_65,
                "INT8 FP16-scale NoPE requant error exceeded #893 bound"
            );

            // Head 1: kmax unchanged (127.0) -> exact bit-for-bit code + scale preservation!
            let dst_h1 = (dst_slot * 2 + 1) * 256;
            assert_eq!(k_sc_after[dst_slot * 2 + 1], f32_to_f16_bits(1.0));
            assert_eq!(k_i8_after[dst_h1 + 64], 127);
        }
    }
}
