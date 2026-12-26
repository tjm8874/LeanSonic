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
pub(super) struct Ink2BoundedKvFns {
    pub(super) prep_summary_fp32: CUfunction,
    pub(super) assign_cosine: CUfunction,
    pub(super) apply_merge: CUfunction,
    pub(super) shift_stage: CUfunction,
    pub(super) shift_commit: CUfunction,
    pub(super) gqa_rel_sink_attn_bias_b: CUfunction,
    pub(super) gqa_attn_split_fused_q8_dec_bias: Option<CUfunction>,
    pub(super) gqa_attn_split_fused_q8_16_2t_dec_bias: Option<CUfunction>,
    pub(super) gqa_attn_split_fused_q8_dec_i8_bias: Option<CUfunction>,
}

impl Ink2BoundedKvFns {
    pub(super) fn try_load(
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
pub(super) struct Ink2BoundedKvRuntime {
    pub(super) frame: BoundedMergeFrame,
    pub(super) phys_cap: usize,
    pub(super) eff_pos: usize,
    pub(super) compactions: usize,
    pub(super) slot_to_global: [Option<usize>; N_SLOT],
    pub(super) slot_weight: Vec<DeviceBuf>, // 8 x [phys_cap, 8] FP32
    pub(super) slot_bias: Vec<DeviceBuf>,   // 8 x [phys_cap, 8] FP32
    pub(super) d_sum_k_unit: DeviceBuf,     // [8, M, 128] FP32
    pub(super) d_best_j: DeviceBuf,         // [8, H] I32
    pub(super) d_stage_k: DeviceBuf,        // [8, W, 128] FP32
    pub(super) d_stage_v: DeviceBuf,        // [8, W, 128] FP32
}

impl Ink2BoundedKvRuntime {
    pub(super) fn alloc(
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

    pub(super) fn reset(&mut self, ctx: &CudaContextHandle) -> Result<(), String> {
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

    pub(super) fn total_meta_vram_bytes(&self) -> usize {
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
pub(super) fn resolve_ink2_bounded_kv(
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
    pub(super) fn compact_bounded_kv_global_if_full(&self, stream: CUstream) -> Result<(), String> {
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

#[cfg(test)]
mod gpu_tests {
    use super::*;
    use crate::bounded_kv_merge::{attention_with_slot_bias_f64_ref, BoundedMergeCpuRef};
    use crate::cuda_ffi::{compile_cuda_to_ptx_nvrtc, CUmodule};
    use crate::inkling2_gpu::{inline_inkling2_cuda, CUDA_KERNEL_SRC};

    fn load_ink2_module(ctx: &Arc<CudaContextHandle>) -> Result<CUmodule, String> {
        let src = inline_inkling2_cuda(CUDA_KERNEL_SRC);
        let arch = match ctx.compute_capability() {
            Some((12, 1)) => "sm_121a",
            _ => "sm_120a",
        };
        let ptx = compile_cuda_to_ptx_nvrtc(&src, arch)?;
        let mut module: CUmodule = core::ptr::null_mut();
        unsafe {
            check_cu(
                (ctx.api.cuModuleLoadData)(&mut module, ptx.as_ptr().cast()),
                "cuModuleLoadData(ink2_bkv_test)",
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

    /// Gate 3 + Gate 5 Blackwell GPU Differential Parity & Pure-NoPE Invariance for Inkling-2-Mini (`#871`).
    #[test]
    #[ignore]
    fn ink2_bounded_kv_slot_bias_diff_and_memcheck_871() {
        let ctx = CudaContextHandle::init(0).expect("CUDA context");
        let module = load_ink2_module(&ctx).expect("load ink2 module");
        let fns = Ink2BoundedKvFns::try_load(&ctx, module).expect("load ink2_bkv_* fns");

        let frame = BoundedMergeFrame {
            sinks: 8,
            summary_slots: 32,
            recent_window: 16,
            headroom: 16,
        };
        let cap = frame.capacity();
        let mut cpu = BoundedMergeCpuRef::new(frame, 8, 128, 0);
        let mut k_f16 = vec![0u16; cap * 8 * 128];
        let mut v_f16 = vec![0u16; cap * 8 * 128];
        for t in 0..cap {
            let mut k_row = vec![0.0f32; 8 * 128];
            let mut v_row = vec![0.0f32; 8 * 128];
            for h in 0..8 {
                for d in 0..128 {
                    let kv = (((t * 11 + h * 23 + d * 5) % 89) as f32 - 44.0) * 0.02;
                    let vv = (((t * 17 + h * 13 + d * 9) % 79) as f32 - 39.0) * 0.02;
                    let kh = f32_to_f16_bits(kv);
                    let vh = f32_to_f16_bits(vv);
                    k_f16[(t * 8 + h) * 128 + d] = kh;
                    v_f16[(t * 8 + h) * 128 + d] = vh;
                    k_row[h * 128 + d] = f16_bits_to_f32(kh);
                    v_row[h * 128 + d] = f16_bits_to_f32(vh);
                }
            }
            cpu.append_token(&k_row, &v_row, &[]);
        }

        let d_k = DeviceBuf::from_host_bytes(&ctx, unsafe {
            core::slice::from_raw_parts(k_f16.as_ptr().cast::<u8>(), k_f16.len() * 2)
        })
        .unwrap();
        let d_v = DeviceBuf::from_host_bytes(&ctx, unsafe {
            core::slice::from_raw_parts(v_f16.as_ptr().cast::<u8>(), v_f16.len() * 2)
        })
        .unwrap();
        let ones = vec![1.0f32; cap * 8];
        let d_sw = DeviceBuf::from_host_bytes(&ctx, unsafe {
            core::slice::from_raw_parts(ones.as_ptr().cast::<u8>(), ones.len() * 4)
        })
        .unwrap();
        let d_sb = DeviceBuf::alloc_zeroed(&ctx, cap * 8 * 4).unwrap();
        let d_sum_u = DeviceBuf::alloc_zeroed(&ctx, 8 * frame.summary_slots * 128 * 4).unwrap();
        let d_best_j = DeviceBuf::alloc_zeroed(&ctx, 8 * frame.headroom * 4).unwrap();
        let d_stg_k = DeviceBuf::alloc_zeroed(&ctx, 8 * frame.recent_window * 128 * 4).unwrap();
        let d_stg_v = DeviceBuf::alloc_zeroed(&ctx, 8 * frame.recent_window * 128 * 4).unwrap();

        let launch = |f: CUfunction, gx: u32, gy: u32, bx: u32, args: &mut [*mut c_void]| unsafe {
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    f,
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
                "launch ink2 bkv test",
            )
            .unwrap();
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
        let mut s_i = frame.sinks as i32;
        let mut m_i = frame.summary_slots as i32;
        let mut w_i = frame.recent_window as i32;
        let mut h_i = frame.headroom as i32;

        let mut a1: [*mut c_void; 5] = [
            (&mut kc as *mut _) as *mut c_void,
            (&mut ks as *mut _) as *mut c_void,
            (&mut sum_u as *mut _) as *mut c_void,
            (&mut s_i as *mut _) as *mut c_void,
            (&mut m_i as *mut _) as *mut c_void,
        ];
        launch(
            fns.prep_summary_fp32,
            8,
            frame.summary_slots as u32,
            128,
            &mut a1,
        );

        let mut a2: [*mut c_void; 7] = [
            (&mut kc as *mut _) as *mut c_void,
            (&mut ks as *mut _) as *mut c_void,
            (&mut sum_u as *mut _) as *mut c_void,
            (&mut bj as *mut _) as *mut c_void,
            (&mut s_i as *mut _) as *mut c_void,
            (&mut m_i as *mut _) as *mut c_void,
            (&mut h_i as *mut _) as *mut c_void,
        ];
        launch(
            fns.assign_cosine,
            8,
            (frame.headroom as u32).div_ceil(8),
            256,
            &mut a2,
        );

        let mut a3: [*mut c_void; 10] = [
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
        ];
        launch(fns.apply_merge, 8, frame.summary_slots as u32, 128, &mut a3);

        let mut a4: [*mut c_void; 10] = [
            (&mut kc as *mut _) as *mut c_void,
            (&mut vc as *mut _) as *mut c_void,
            (&mut ks as *mut _) as *mut c_void,
            (&mut vs as *mut _) as *mut c_void,
            (&mut sk as *mut _) as *mut c_void,
            (&mut sv as *mut _) as *mut c_void,
            (&mut s_i as *mut _) as *mut c_void,
            (&mut m_i as *mut _) as *mut c_void,
            (&mut w_i as *mut _) as *mut c_void,
            (&mut h_i as *mut _) as *mut c_void,
        ];
        launch(fns.shift_stage, 8, frame.recent_window as u32, 128, &mut a4);

        let mut a5: [*mut c_void; 11] = [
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
        ];
        launch(
            fns.shift_commit,
            8,
            frame.recent_window as u32,
            128,
            &mut a5,
        );
        ctx.sync_compute().unwrap();

        assert_eq!(cpu.compactions, 1);
        assert_eq!(cpu.eff_pos, frame.post_compact_occ());
        let mut gpu_sw = vec![0.0f32; cap * 8];
        let mut gpu_sb = vec![0.0f32; cap * 8];
        d_sw.copy_to_host_f32(&mut gpu_sw).unwrap();
        d_sb.copy_to_host_f32(&mut gpu_sb).unwrap();

        let expected_sum = (frame.summary_slots + frame.headroom) as f64;
        for hkv in 0..8 {
            let sum_w: f64 = (0..frame.summary_slots)
                .map(|j| gpu_sw[(frame.sinks + j) * 8 + hkv] as f64)
                .sum();
            assert!((sum_w - expected_sum).abs() < 1e-5);
        }

        // Verify ALL 128 dims (100% pure NoPE!) are bit-exact preserved on window shift!
        let mut gpu_k_after = vec![0u16; cap * 8 * 128];
        let mut gpu_v_after = vec![0u16; cap * 8 * 128];
        unsafe {
            check_cu(
                (ctx.api.cuMemcpyDtoH_v2)(
                    gpu_k_after.as_mut_ptr().cast(),
                    d_k.ptr,
                    gpu_k_after.len() * 2,
                ),
                "DtoH(ink2_k_after)",
            )
            .unwrap();
            check_cu(
                (ctx.api.cuMemcpyDtoH_v2)(
                    gpu_v_after.as_mut_ptr().cast(),
                    d_v.ptr,
                    gpu_v_after.len() * 2,
                ),
                "DtoH(ink2_v_after)",
            )
            .unwrap();
        }
        for i in 0..frame.recent_window {
            let src = frame.sinks + frame.summary_slots + frame.headroom + i;
            let dst = frame.sinks + frame.summary_slots + i;
            for hkv in 0..8 {
                for d in 0..128 {
                    assert_eq!(
                        gpu_k_after[(dst * 8 + hkv) * 128 + d],
                        k_f16[(src * 8 + hkv) * 128 + d],
                        "Inkling-2 pure NoPE dim {d} modified!"
                    );
                }
            }
        }

        // Gate 3: Differential parity of `ink2_gqa_rel_sink_attn_bias_b` (with zero rel_proj & -1e20 sink) vs f64 oracle!
        let eff_len = frame.post_compact_occ();
        let stride = 24 * 128 + 24 * 16 + 24 * 128 + 24;
        let mut qrgs = vec![0.0f32; stride];
        let mut q_only = vec![0.0f32; 24 * 128];
        for i in 0..24 * 128 {
            let v = (((i * 19 + 3) % 71) as f32 - 35.0) * 0.025;
            qrgs[i] = v;
            q_only[i] = v;
        }
        // Gate = 0.0 -> sigmoid(0.0) = 0.5; Sinks = -1e20 -> zero sink mass
        for h in 0..24 {
            qrgs[24 * 128 + 24 * 16 + 24 * 128 + h] = -1e20f32;
        }
        let d_qrgs = DeviceBuf::from_host_bytes(&ctx, unsafe {
            core::slice::from_raw_parts(qrgs.as_ptr().cast::<u8>(), qrgs.len() * 4)
        })
        .unwrap();
        let d_rel = DeviceBuf::alloc_zeroed(&ctx, 16 * 512 * 4).unwrap();
        let pos_v = (eff_len - 1) as i32;
        let d_pos = DeviceBuf::from_host_bytes(&ctx, &pos_v.to_le_bytes()).unwrap();
        let d_out = DeviceBuf::alloc_zeroed(&ctx, 24 * 128 * 4).unwrap();

        let mut pqrgs = d_qrgs.ptr;
        let mut qstride = stride as i32;
        let mut prp = d_rel.ptr;
        let mut ppos = d_pos.ptr;
        let mut bi = 1i32;
        let mut pout = d_out.ptr;
        let mut a_attn: [*mut c_void; 11] = [
            (&mut pqrgs as *mut _) as *mut c_void,
            (&mut qstride as *mut _) as *mut c_void,
            (&mut prp as *mut _) as *mut c_void,
            (&mut kc as *mut _) as *mut c_void,
            (&mut vc as *mut _) as *mut c_void,
            (&mut ks as *mut _) as *mut c_void,
            (&mut vs as *mut _) as *mut c_void,
            (&mut sb as *mut _) as *mut c_void,
            (&mut ppos as *mut _) as *mut c_void,
            (&mut bi as *mut _) as *mut c_void,
            (&mut pout as *mut _) as *mut c_void,
        ];
        launch(fns.gqa_rel_sink_attn_bias_b, 24, 1, 256, &mut a_attn);
        ctx.sync_compute().unwrap();

        let mut gpu_out = vec![0.0f32; 24 * 128];
        d_out.copy_to_host_f32(&mut gpu_out).unwrap();
        let k_f32: Vec<f32> = gpu_k_after.iter().map(|&h| f16_bits_to_f32(h)).collect();
        let v_f32: Vec<f32> = gpu_v_after.iter().map(|&h| f16_bits_to_f32(h)).collect();
        let ref_out = attention_with_slot_bias_f64_ref(
            &q_only,
            &k_f32,
            &v_f32,
            Some(&gpu_sb),
            eff_len,
            24,
            8,
            128,
            0.088_388_35,
        );
        // Remember gate=0 -> sigmoid(0)=0.5
        let max_err = gpu_out
            .iter()
            .zip(ref_out.iter())
            .map(|(a, b)| (a - 0.5 * b).abs())
            .fold(0.0f32, f32::max);
        println!("[#871 Gate 3 Inkling-2] eff_len={eff_len} attn_bias_max_err={max_err:.3e}");
        assert!(max_err < 1e-4, "ink2 attn_bias diff too large: {max_err}");
    }
}
