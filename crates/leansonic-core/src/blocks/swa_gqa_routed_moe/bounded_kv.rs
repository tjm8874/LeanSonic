//! Opt-In `Inkling-2-Mini` Fixed-Frame (`S + M + W + H`) Multiplicity-Weighted Cosine KV
//! Merging (`log(w_j)` Attention Logit Bias, Pure-NoPE Global Layers, Issue `#871`).
//!
//! Strictly opt-in (`--bounded-kv merge`): when disabled (`None`), zero GPU buffers are
//! allocated and zero branches execute on default `0-ULP` paths.

use core::ffi::c_void;
use std::sync::Arc;

use crate::bounded_kv_merge::{BoundedKvMode, BoundedMergeFrame};
use crate::cuda_ffi::{check_cu, CUdeviceptr, CUfunction, CUstream, CudaContextHandle, DeviceBuf};

use super::{Inkling2GpuEngine, SlotStateGpu, N_KV, N_SLOT};

/// Optional CUDA kernel handles for `#871` bounded-KV merging on Inkling-2-Mini.
pub(crate) struct Ink2BoundedKvFns {
    pub(crate) prep_summary_fp32: CUfunction,
    pub(crate) assign_cosine: CUfunction,
    pub(crate) apply_merge: CUfunction,
    pub(crate) shift_stage: CUfunction,
    pub(crate) shift_commit: CUfunction,
    pub(crate) gqa_rel_sink_attn_bias_b: CUfunction,
    pub(crate) gqa_attn_split_fused_q8_dec_bias: Option<CUfunction>,
    pub(crate) gqa_attn_split_fused_q8_16_2t_dec_bias: Option<CUfunction>,
    pub(crate) gqa_attn_split_fused_q8_dec_i8_bias: Option<CUfunction>,
}

impl Ink2BoundedKvFns {
    pub(crate) fn try_load(
        ctx: &CudaContextHandle,
        module: crate::cuda_ffi::CUmodule,
    ) -> Option<Self> {
        let load = |name: &str| -> Option<CUfunction> {
            let c = std::ffi::CString::new(name).ok()?;
            let mut f: CUfunction = core::ptr::null_mut();
            let rc = unsafe { (ctx.api.cuModuleGetFunction)(&mut f, module, c.as_ptr()) };
            if rc == 0 && !f.is_null() {
                Some(f)
            } else {
                None
            }
        };
        Some(Self {
            prep_summary_fp32: load("ink2_bkv_prep_summary_fp32")?,
            assign_cosine: load("ink2_bkv_assign_cosine")?,
            apply_merge: load("ink2_bkv_apply_merge")?,
            shift_stage: load("ink2_bkv_shift_stage")?,
            shift_commit: load("ink2_bkv_shift_commit")?,
            gqa_rel_sink_attn_bias_b: load("ink2_gqa_rel_sink_attn_bias_b")?,
            gqa_attn_split_fused_q8_dec_bias: load("ink2_gqa_attn_split_fused_q8_dec_bias"),
            gqa_attn_split_fused_q8_16_2t_dec_bias: load(
                "ink2_gqa_attn_split_fused_q8_16_2t_dec_bias",
            ),
            gqa_attn_split_fused_q8_dec_i8_bias: load("ink2_gqa_attn_split_fused_q8_dec_i8_bias"),
        })
    }
}

/// GPU-resident state for opt-in `S + M + W + H` Cosine KV Merging across Inkling-2's 8 Global slots.
pub(crate) struct Ink2BoundedKvRuntime {
    pub(crate) frame: BoundedMergeFrame,
    pub(crate) phys_cap: usize,
    pub(crate) eff_pos: usize,
    pub(crate) compactions: usize,
    pub(crate) slot_to_global: [Option<usize>; N_SLOT],
    pub(crate) slot_weight: Vec<DeviceBuf>, // 8 x [phys_cap, 8] FP32
    pub(crate) slot_bias: Vec<DeviceBuf>,   // 8 x [phys_cap, 8] FP32
    pub(crate) d_sum_k_unit: DeviceBuf,     // [8, M, 128] FP32
    pub(crate) d_best_j: DeviceBuf,         // [8, H] I32
    pub(crate) d_stage_k: DeviceBuf,        // [8, W, 128] FP32
    pub(crate) d_stage_v: DeviceBuf,        // [8, W, 128] FP32
}

impl Ink2BoundedKvRuntime {
    pub(crate) fn alloc(
        ctx: &Arc<CudaContextHandle>,
        frame: BoundedMergeFrame,
        phys_cap: usize,
        slots: &[SlotStateGpu],
    ) -> Result<Self, String> {
        frame.validate()?;
        let min_phys = frame
            .checked_phys_cap()
            .ok_or_else(|| format!("Ink2BoundedKvRuntime: frame {frame:?} phys_cap overflow"))?;
        if phys_cap < min_phys || phys_cap > i32::MAX as usize {
            return Err(format!(
                "Ink2BoundedKvRuntime: invalid phys_cap={phys_cap} (expected [{min_phys} ..= {}])",
                i32::MAX
            ));
        }
        let mut slot_to_global = [None; N_SLOT];
        let mut g_idx = 0usize;
        for (s_idx, st) in slots.iter().enumerate() {
            if st.is_global {
                slot_to_global[s_idx] = Some(g_idx);
                g_idx += 1;
            }
        }
        let meta_elems = phys_cap
            .checked_mul(N_KV)
            .ok_or("Ink2BoundedKvRuntime: meta_elems overflow")?;
        let meta_bytes = BoundedMergeFrame::checked_alloc_bytes(phys_cap, N_KV, 1, 4)
            .ok_or("Ink2BoundedKvRuntime: meta_bytes overflow")?;
        let sum_bytes = BoundedMergeFrame::checked_alloc_bytes(frame.summary_slots, N_KV, 128, 4)
            .ok_or("Ink2BoundedKvRuntime: d_sum_k_unit overflow")?;
        let best_j_bytes = BoundedMergeFrame::checked_alloc_bytes(frame.headroom, N_KV, 1, 4)
            .ok_or("Ink2BoundedKvRuntime: d_best_j overflow")?;
        let stage_bytes = BoundedMergeFrame::checked_alloc_bytes(frame.recent_window, N_KV, 128, 4)
            .ok_or("Ink2BoundedKvRuntime: d_stage overflow")?;

        let ones = vec![1.0f32; meta_elems];
        let ones_bytes =
            unsafe { core::slice::from_raw_parts(ones.as_ptr().cast::<u8>(), meta_bytes) };
        let mut slot_weight = Vec::with_capacity(g_idx);
        let mut slot_bias = Vec::with_capacity(g_idx);
        for _ in 0..g_idx {
            slot_weight.push(DeviceBuf::from_host_bytes(ctx, ones_bytes)?);
            slot_bias.push(DeviceBuf::alloc_zeroed(ctx, meta_bytes)?);
        }
        let d_sum_k_unit = DeviceBuf::alloc_zeroed(ctx, sum_bytes)?;
        let d_best_j = DeviceBuf::alloc_zeroed(ctx, best_j_bytes)?;
        let d_stage_k = DeviceBuf::alloc_zeroed(ctx, stage_bytes)?;
        let d_stage_v = DeviceBuf::alloc_zeroed(ctx, stage_bytes)?;

        Ok(Self {
            frame,
            phys_cap,
            eff_pos: 0,
            compactions: 0,
            slot_to_global,
            slot_weight,
            slot_bias,
            d_sum_k_unit,
            d_best_j,
            d_stage_k,
            d_stage_v,
        })
    }

    pub(crate) fn reset(&mut self, ctx: &CudaContextHandle) -> Result<(), String> {
        let ones = vec![1.0f32; self.phys_cap * N_KV];
        let ones_bytes =
            unsafe { core::slice::from_raw_parts(ones.as_ptr().cast::<u8>(), ones.len() * 4) };
        for w in &self.slot_weight {
            w.copy_from_host_bytes(ones_bytes)?;
        }
        for b in &self.slot_bias {
            unsafe {
                check_cu(
                    (ctx.api.cuMemsetD8Async)(b.ptr, 0, b.byte_len, ctx.compute_stream),
                    "zero ink2 bkv slot_bias",
                )?;
            }
        }
        self.eff_pos = 0;
        self.compactions = 0;
        Ok(())
    }

    pub(crate) fn total_meta_vram_bytes(&self) -> usize {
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
    }
}

/// Resolve opt-in `--bounded-kv` configuration for Inkling-2-Mini (`Off` by default).
pub(crate) fn resolve_ink2_bounded_kv(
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
    if max_ctx <= cap {
        return Ok(None);
    }
    let phys_cap = frame
        .checked_phys_cap()
        .ok_or_else(|| format!("invalid BoundedMergeFrame {frame:?}: phys_cap overflow"))?;
    Ok(Some((frame, phys_cap)))
}

impl Inkling2GpuEngine {
    /// Returns true when opt-in `--bounded-kv merge` is active on this Inkling-2 engine.
    #[inline]
    pub fn bounded_kv_active(&self) -> bool {
        self.bounded_kv.is_some()
    }

    /// Returns `(eff_pos, compactions, global_kv_vram_bytes)` diagnostics when `--bounded-kv merge` is active.
    pub fn bounded_kv_stats(&self) -> Option<(usize, usize, usize)> {
        let bkv = self.bounded_kv.as_ref()?.borrow();
        let mut kv_bytes = bkv.total_meta_vram_bytes();
        for st in &self.slots {
            if st.is_global {
                kv_bytes += st.k_cache.byte_len + st.v_cache.byte_len;
                if let Some(ref ks) = st.k_scale {
                    kv_bytes += ks.byte_len;
                }
                if let Some(ref vs) = st.v_scale {
                    kv_bytes += vs.byte_len;
                }
            }
        }
        Some((bkv.eff_pos, bkv.compactions, kv_bytes))
    }

    /// Compact all 8 Global KV slots on GPU (`rope_dim = 0` pure NoPE) when `eff_pos >= frame.capacity()`.
    pub(crate) fn compact_bounded_kv_global_if_full(&self, stream: CUstream) -> Result<(), String> {
        let Some(ref bkv_cell) = self.bounded_kv else {
            return Ok(());
        };
        let need = {
            let b = bkv_cell.borrow();
            b.eff_pos >= b.frame.capacity()
        };
        if !need {
            return Ok(());
        }
        let fns = self
            .bkv_fns
            .as_ref()
            .ok_or("cubin lacks ink2_bkv_* kernels required for --bounded-kv merge")?;
        let (frame, sum_u_ptr, best_j_ptr, stage_k_ptr, stage_v_ptr, s2g) = {
            let b = bkv_cell.borrow();
            (
                b.frame,
                b.d_sum_k_unit.ptr,
                b.d_best_j.ptr,
                b.d_stage_k.ptr,
                b.d_stage_v.ptr,
                b.slot_to_global,
            )
        };
        let mut s_i32 = i32::try_from(frame.sinks).map_err(|_| "bounded_kv sinks > i32::MAX")?;
        let mut m_i32 = i32::try_from(frame.summary_slots)
            .map_err(|_| "bounded_kv summary_slots > i32::MAX")?;
        let mut w_i32 = i32::try_from(frame.recent_window)
            .map_err(|_| "bounded_kv recent_window > i32::MAX")?;
        let mut h_i32 =
            i32::try_from(frame.headroom).map_err(|_| "bounded_kv headroom > i32::MAX")?;
        let mut sum_u = sum_u_ptr;
        let mut best_j = best_j_ptr;
        let mut stage_k = stage_k_ptr;
        let mut stage_v = stage_v_ptr;

        for (s_idx, st) in self.slots.iter().enumerate() {
            let Some(g_idx) = s2g[s_idx] else {
                continue;
            };
            let (mut sw, mut sb) = {
                let b = bkv_cell.borrow();
                (b.slot_weight[g_idx].ptr, b.slot_bias[g_idx].ptr)
            };
            let mut kc = st.k_at(self.cur_seq);
            let mut vc = st.v_at(self.cur_seq);
            let (mut ks, mut vs) = st.kv_scale_ptrs_at(self.cur_seq);

            // 1. Pre-normalize M summary keys
            {
                let mut a1: [*mut c_void; 5] = [
                    (&mut kc as *mut CUdeviceptr).cast(),
                    (&mut ks as *mut CUdeviceptr).cast(),
                    (&mut sum_u as *mut CUdeviceptr).cast(),
                    (&mut s_i32 as *mut i32).cast(),
                    (&mut m_i32 as *mut i32).cast(),
                ];
                self.launch(
                    stream,
                    fns.prep_summary_fp32,
                    (N_KV as u32, frame.summary_slots as u32),
                    128,
                    &mut a1,
                )?;
            }
            // 2. Cosine argmax assignment
            {
                let mut a2: [*mut c_void; 7] = [
                    (&mut kc as *mut CUdeviceptr).cast(),
                    (&mut ks as *mut CUdeviceptr).cast(),
                    (&mut sum_u as *mut CUdeviceptr).cast(),
                    (&mut best_j as *mut CUdeviceptr).cast(),
                    (&mut s_i32 as *mut i32).cast(),
                    (&mut m_i32 as *mut i32).cast(),
                    (&mut h_i32 as *mut i32).cast(),
                ];
                self.launch(
                    stream,
                    fns.assign_cosine,
                    (N_KV as u32, (frame.headroom as u32).div_ceil(8)),
                    256,
                    &mut a2,
                )?;
            }
            // 3. Deterministic multiplicity-weighted merge + slot_bias = ln(w_j)
            {
                let mut a3: [*mut c_void; 10] = [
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
                ];
                self.launch(
                    stream,
                    fns.apply_merge,
                    (N_KV as u32, frame.summary_slots as u32),
                    128,
                    &mut a3,
                )?;
            }
            // 4A. Pure-NoPE shift stage
            {
                let mut a4: [*mut c_void; 10] = [
                    (&mut kc as *mut CUdeviceptr).cast(),
                    (&mut vc as *mut CUdeviceptr).cast(),
                    (&mut ks as *mut CUdeviceptr).cast(),
                    (&mut vs as *mut CUdeviceptr).cast(),
                    (&mut stage_k as *mut CUdeviceptr).cast(),
                    (&mut stage_v as *mut CUdeviceptr).cast(),
                    (&mut s_i32 as *mut i32).cast(),
                    (&mut m_i32 as *mut i32).cast(),
                    (&mut w_i32 as *mut i32).cast(),
                    (&mut h_i32 as *mut i32).cast(),
                ];
                self.launch(
                    stream,
                    fns.shift_stage,
                    (N_KV as u32, frame.recent_window as u32),
                    128,
                    &mut a4,
                )?;
            }
            // 4B. Pure-NoPE shift commit
            {
                let mut a5: [*mut c_void; 11] = [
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
                ];
                self.launch(
                    stream,
                    fns.shift_commit,
                    (N_KV as u32, frame.recent_window as u32),
                    128,
                    &mut a5,
                )?;
            }
        }

        let new_eff = frame.post_compact_occ();
        {
            let mut b = bkv_cell.borrow_mut();
            b.eff_pos = new_eff;
            b.compactions += 1;
        }
        self.set_global_pos_gpu(stream, new_eff)
    }
}
