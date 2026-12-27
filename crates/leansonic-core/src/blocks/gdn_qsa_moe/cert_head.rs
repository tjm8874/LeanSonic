//! Qwen4-scoped `0-ULP` Certified `NVFP4` Proxy Greedy LM Head (`Issue #506`).
//!
//! Keeps all host & device code strictly inside `ModelDomain::Qwen4` (`#499` non-interfering
//! with `Inkling-2` and `Qwen3.8`), accelerating `Qwen4-35B-A3B`'s `[248,320 x 2,048]` BF16
//! `lm_head` across Solo Decode (`M = 1`), Speculative Verify (`M = 1..=16`), and MTP Drafting
//! (`M = 1`) with 100% `0-ULP` bit-exact equivalence to `q4_bf16_gemv` + `q4_argmax_vocab`.

use core::ffi::{c_uint, c_void};
use std::ffi::CString;
use std::sync::Arc;

use super::launch_registry;
use crate::certified_head::{build_pow2_channel_scales, f32_slice_bytes};
use crate::cuda_ffi::{
    check_cu, CUdeviceptr, CUfunction, CUlaunchAttribute, CUlaunchConfig, CUmodule, CUstream,
    CudaContextHandle, DeviceBuf, VerifiedCuFunction,
};

use crate::generated_low_ir::{
    cert_head_m_in_bounds_1274_ir, cert_head_suspect_overflow_1274_ir,
    cert_head_uses_wide_batch_1274_ir, cert_head_vram_bytes_1274_ir,
};
use crate::generated_spec::{
    Q4_CH_MAX_M_SSOT, Q4_CH_MAX_M_WIDE_SSOT, Q4_CH_MAX_SUSPECTS_SSOT, Q4_CH_TOPK_MAX_SSOT,
    Q4_CH_TOPK_VERIFY_CTAS_SSOT,
};

use super::{Q4_D, Q4_VOCAB};

pub(crate) const Q4_CH_MAX_M: usize = Q4_CH_MAX_M_SSOT;
pub(crate) const Q4_CH_MAX_M_WIDE: usize = Q4_CH_MAX_M_WIDE_SSOT;
pub(crate) const Q4_CH_MAX_SUSPECTS: usize = Q4_CH_MAX_SUSPECTS_SSOT;
pub(crate) const Q4_CH_TOPK_MAX: usize = Q4_CH_TOPK_MAX_SSOT;
pub(crate) const Q4_CH_TOPK_VERIFY_CTAS: usize = Q4_CH_TOPK_VERIFY_CTAS_SSOT;

#[derive(Clone, Copy)]
pub(crate) struct Q4CertHeadFns {
    pub calibrate: VerifiedCuFunction,
    pub prep_act: VerifiedCuFunction,
    pub proxy_scan: VerifiedCuFunction,
    pub proxy_scan_m64: VerifiedCuFunction,
    pub seed_cutoff: VerifiedCuFunction,
    pub prune_ballot: VerifiedCuFunction,
    pub exact_verify: VerifiedCuFunction,
    pub proxy_scan_rowmask: VerifiedCuFunction,
    pub proxy_scan_m64_rowmask: VerifiedCuFunction,
    pub seed_cutoff_rowmask: VerifiedCuFunction,
    pub prune_ballot_rowmask: VerifiedCuFunction,
    pub exact_verify_rowmask: VerifiedCuFunction,
    pub proxy_scan_masked: VerifiedCuFunction,
    pub seed_cutoff_masked: VerifiedCuFunction,
    pub prune_ballot_masked: VerifiedCuFunction,
    pub exact_verify_masked: VerifiedCuFunction,
    pub topk_seed_cutoff: VerifiedCuFunction,
    pub prune_ballot_topk: VerifiedCuFunction,
    pub exact_verify_topk: VerifiedCuFunction,
}

impl Q4CertHeadFns {
    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn load(ctx: &CudaContextHandle, module: CUmodule) -> Result<Self, String> {
        let get = |name: &'static str| -> Result<VerifiedCuFunction, String> {
            let decl = launch_registry::lookup_qwen4_kernel_decl(name).ok_or_else(|| {
                format!(
                    "unregistered Qwen4 CertHead kernel launch declaration for `{name}` (#1040)"
                )
            })?;
            let cstr = CString::new(name).unwrap();
            let mut f: CUfunction = core::ptr::null_mut();
            unsafe {
                check_cu(
                    (ctx.api.cuModuleGetFunction)(&mut f, module, cstr.as_ptr()),
                    name,
                )?;
            }
            Ok(VerifiedCuFunction { func: f, decl })
        };
        Ok(Self {
            calibrate: get("q4_cert_head_calibrate_nvfp4")?,
            prep_act: get("q4_cert_head_prep_act_nvfp4")?,
            proxy_scan: get("q4_cert_head_proxy_scan_mxf4")?,
            proxy_scan_m64: get("q4_cert_head_proxy_scan_mxf4_m64")?,
            seed_cutoff: get("q4_cert_head_seed_cutoff")?,
            prune_ballot: get("q4_cert_head_prune_ballot")?,
            exact_verify: get("q4_cert_head_exact_verify")?,
            proxy_scan_rowmask: get("q4_cert_head_proxy_scan_mxf4_rowmask")?,
            proxy_scan_m64_rowmask: get("q4_cert_head_proxy_scan_mxf4_m64_rowmask")?,
            seed_cutoff_rowmask: get("q4_cert_head_seed_cutoff_rowmask")?,
            prune_ballot_rowmask: get("q4_cert_head_prune_ballot_rowmask")?,
            exact_verify_rowmask: get("q4_cert_head_exact_verify_rowmask")?,
            proxy_scan_masked: get("q4_cert_head_proxy_scan_mxf4_masked")?,
            seed_cutoff_masked: get("q4_cert_head_seed_cutoff_masked")?,
            prune_ballot_masked: get("q4_cert_head_prune_ballot_masked")?,
            exact_verify_masked: get("q4_cert_head_exact_verify_masked")?,
            topk_seed_cutoff: get("q4_cert_head_topk_seed_cutoff")?,
            prune_ballot_topk: get("q4_cert_head_prune_ballot_topk")?,
            exact_verify_topk: get("q4_cert_head_exact_verify_topk")?,
        })
    }
}

pub(crate) struct Q4CertHeadGpu {
    pub(crate) fns: Q4CertHeadFns,
    pub(crate) _d_chan_scale: DeviceBuf,
    pub(crate) d_inv_chan_scale: DeviceBuf,
    pub(crate) d_proxy_w: DeviceBuf,
    pub(crate) d_proxy_sc: DeviceBuf,
    pub(crate) d_row_scale: DeviceBuf,
    pub(crate) d_bounds: DeviceBuf,
    pub(crate) d_x_codes: DeviceBuf,
    pub(crate) d_x_sc: DeviceBuf,
    pub(crate) d_x_gs: DeviceBuf,
    pub(crate) d_nu_delta: DeviceBuf,
    pub(crate) d_hat_d: DeviceBuf,
    pub(crate) d_proxy_best: DeviceBuf,
    pub(crate) d_seed_base: DeviceBuf,
    pub(crate) d_tau: DeviceBuf,
    pub(crate) d_final_best: DeviceBuf,
    pub(crate) d_suspect_rows: DeviceBuf,
    pub(crate) d_suspect_count: DeviceBuf,
    pub(crate) d_retired_ctas: DeviceBuf,
    pub(crate) d_topk_cta: DeviceBuf,
    pub(crate) max_m: usize,
}

impl Q4CertHeadGpu {
    pub fn max_m(&self) -> usize {
        self.max_m
    }

    pub fn required_vram_bytes_for_m(max_m: usize) -> usize {
        let v_tiles16 = Q4_VOCAB / 16; // 15,520
        let n64 = Q4_D / 64; // 32
        let nb16 = Q4_D / 16; // 128
        let proxy_w_bytes = v_tiles16 * n64 * 32 * 16;
        let proxy_sc_bytes = v_tiles16 * n64 * 16 * 4;
        let row_meta_bytes = Q4_VOCAB * 4 + Q4_VOCAB * 8 + Q4_D * 8;
        let scratch_bytes = max_m * (2 * nb16 * 8 + n64 * 8 + 4 + 8 + Q4_VOCAB * 4 + 32)
            + max_m * Q4_CH_MAX_SUSPECTS * 4
            + max_m * Q4_CH_TOPK_VERIFY_CTAS * Q4_CH_TOPK_MAX * 8;
        proxy_w_bytes + proxy_sc_bytes + row_meta_bytes + scratch_bytes
    }

    pub fn required_vram_bytes() -> usize {
        Self::required_vram_bytes_for_m(Q4_CH_MAX_M)
    }

    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn try_new(
        ctx: &Arc<CudaContextHandle>,
        module: CUmodule,
        w_bf16_ptr: CUdeviceptr,
        final_hc_norm_ptr: CUdeviceptr,
        zero_centered: i32,
        spilled_layers: usize,
    ) -> Result<Option<Self>, String> {
        let env_pol = std::env::var("LEANSONIC_CERT_HEAD")
            .ok()
            .map(|s| s.trim().to_ascii_lowercase());
        if matches!(env_pol.as_deref(), Some("0" | "off" | "false")) {
            return Ok(None);
        }
        let force = matches!(env_pol.as_deref(), Some("1" | "on" | "true" | "force"));
        if spilled_layers > 0 && !force {
            return Ok(None);
        }
        let need_bytes = Self::required_vram_bytes();
        let need_wide = Self::required_vram_bytes_for_m(Q4_CH_MAX_M_WIDE);
        let mut max_m = Q4_CH_MAX_M;
        if let Ok((free_bytes, total_bytes)) = ctx.mem_info() {
            let reserve = 1536usize * 1024 * 1024;
            if !force && free_bytes < need_bytes.saturating_add(reserve) {
                return Ok(None);
            }
            if total_bytes >= 24usize * 1024 * 1024 * 1024
                && free_bytes >= need_wide.saturating_add(reserve)
            {
                max_m = Q4_CH_MAX_M_WIDE;
            }
        }

        let fns = Q4CertHeadFns::load(ctx, module)?;

        // Build exact power-of-two channel equilibration scales from `final_hc.hc_norm` `[4, 2048]` BF16:
        let mut h_gamma_u16 = vec![0u16; 4 * Q4_D];
        ctx.sync_compute()?;
        unsafe {
            check_cu(
                (ctx.api.cuMemcpyDtoH_v2)(
                    h_gamma_u16.as_mut_ptr().cast(),
                    final_hc_norm_ptr,
                    4 * Q4_D * 2,
                ),
                "DtoH(q4_final_hc_norm)",
            )?;
        }
        let mut gamma_hint = vec![1.0f32; Q4_D];
        for (d, slot) in gamma_hint.iter_mut().enumerate() {
            let mut sq = 0.0f64;
            for s in 0..4 {
                let mut g = f32::from_bits((h_gamma_u16[s * Q4_D + d] as u32) << 16);
                if zero_centered != 0 {
                    g += 1.0;
                }
                sq += (g as f64) * (g as f64);
            }
            *slot = (0.25 * sq).sqrt() as f32;
        }
        let (chan_sc, inv_chan_sc) = build_pow2_channel_scales(Some(&gamma_hint), Q4_D);
        let d_chan_scale = DeviceBuf::from_host_bytes(ctx, f32_slice_bytes(&chan_sc))?;
        let d_inv_chan_scale = DeviceBuf::from_host_bytes(ctx, f32_slice_bytes(&inv_chan_sc))?;

        let v_tiles16 = Q4_VOCAB / 16;
        let n64 = Q4_D / 64;
        let nb16 = Q4_D / 16;
        let d_proxy_w = DeviceBuf::alloc_zeroed(ctx, v_tiles16 * n64 * 32 * 16)?;
        let d_proxy_sc = DeviceBuf::alloc_zeroed(ctx, v_tiles16 * n64 * 16 * 4)?;
        let d_row_scale = DeviceBuf::alloc_zeroed(ctx, Q4_VOCAB * 4)?;
        let d_bounds = DeviceBuf::alloc_zeroed(ctx, Q4_VOCAB * 8)?;

        let d_x_codes = DeviceBuf::alloc_zeroed(ctx, max_m * (2 * nb16) * 8)?;
        let d_x_sc = DeviceBuf::alloc_zeroed(ctx, max_m * n64 * 8)?;
        let d_x_gs = DeviceBuf::alloc_zeroed(ctx, max_m * 4)?;
        let d_nu_delta = DeviceBuf::alloc_zeroed(ctx, max_m * 8)?;
        let d_hat_d = DeviceBuf::alloc_zeroed(
            ctx,
            cert_head_vram_bytes_1274_ir(max_m as u64, Q4_VOCAB as u64) as usize,
        )?;
        let _wide_ok = cert_head_m_in_bounds_1274_ir(max_m as u64, Q4_CH_MAX_M_WIDE as u64);
        let _uses_wide = cert_head_uses_wide_batch_1274_ir(max_m as u64);
        let _no_overflow = !cert_head_suspect_overflow_1274_ir(0, Q4_CH_MAX_SUSPECTS as u64);
        let d_proxy_best = DeviceBuf::alloc_zeroed(ctx, max_m * 8)?;
        let d_seed_base = DeviceBuf::alloc_zeroed(ctx, max_m * 4)?;
        let d_tau = DeviceBuf::alloc_zeroed(ctx, max_m * 4)?;
        let d_final_best = DeviceBuf::alloc_zeroed(ctx, max_m * 8)?;
        let d_suspect_rows = DeviceBuf::alloc_zeroed(ctx, max_m * Q4_CH_MAX_SUSPECTS * 4)?;
        let d_suspect_count = DeviceBuf::alloc_zeroed(ctx, max_m * 4)?;
        let d_retired_ctas = DeviceBuf::alloc_zeroed(ctx, max_m * 4)?;
        let d_topk_cta =
            DeviceBuf::alloc_zeroed(ctx, max_m * Q4_CH_TOPK_VERIFY_CTAS * Q4_CH_TOPK_MAX * 8)?;

        let mut w_p = w_bf16_ptr;
        let mut cs_p = d_chan_scale.ptr;
        let mut pw_p = d_proxy_w.ptr;
        let mut psc_p = d_proxy_sc.ptr;
        let mut rs_p = d_row_scale.ptr;
        let mut bd_p = d_bounds.ptr;
        let mut fault_i: i32 = 0;
        let mut args: [*mut c_void; 7] = [
            (&mut w_p as *mut CUdeviceptr).cast(),
            (&mut cs_p as *mut CUdeviceptr).cast(),
            (&mut pw_p as *mut CUdeviceptr).cast(),
            (&mut psc_p as *mut CUdeviceptr).cast(),
            (&mut rs_p as *mut CUdeviceptr).cast(),
            (&mut bd_p as *mut CUdeviceptr).cast(),
            (&mut fault_i as *mut i32).cast(),
        ];
        Self::launch_raw(
            ctx,
            ctx.compute_stream,
            false,
            fns.calibrate,
            (v_tiles16 as u32, 1),
            256,
            &mut args,
            "q4_cert_head_calibrate_nvfp4",
        )?;
        ctx.sync_compute()?;

        Ok(Some(Self {
            fns,
            _d_chan_scale: d_chan_scale,
            d_inv_chan_scale,
            d_proxy_w,
            d_proxy_sc,
            d_row_scale,
            d_bounds,
            d_x_codes,
            d_x_sc,
            d_x_gs,
            d_nu_delta,
            d_hat_d,
            d_proxy_best,
            d_seed_base,
            d_tau,
            d_final_best,
            d_suspect_rows,
            d_suspect_count,
            d_retired_ctas,
            d_topk_cta,
            max_m,
        }))
    }

    pub fn d_hat_d_ptr(&self) -> CUdeviceptr {
        self.d_hat_d.ptr
    }

    #[allow(dead_code)]
    pub fn d_proxy_best_ptr(&self) -> CUdeviceptr {
        self.d_proxy_best.ptr
    }

    #[cfg(test)]
    pub fn d_tau_ptr(&self) -> CUdeviceptr {
        self.d_tau.ptr
    }

    #[cfg(test)]
    pub fn d_nu_delta_ptr(&self) -> CUdeviceptr {
        self.d_nu_delta.ptr
    }

    /// Runs ONLY Stage 0 (`prep_act`) + Stage 1 (`mxf4nvf4.m16n8k64` Tensor Core `proxy_scan`),
    /// materializing `[m_rows, 248320]` FP32 proxy logits into `self.d_hat_d` in `~0.24 ms` (`m=7`)
    /// or `~0.07 ms` (`m=1`) with `0 B` extra draft-head VRAM (`Issue #524`).
    #[allow(clippy::too_many_arguments, clippy::not_unsafe_ptr_arg_deref)]
    #[allow(dead_code)]
    pub fn enqueue_proxy_logits(
        &self,
        ctx: &CudaContextHandle,
        stream: CUstream,
        pdl: bool,
        x_ptr: CUdeviceptr,
        m_rows: usize,
        forbid_id: i32,
    ) -> Result<(), String> {
        self.enqueue_proxy_logits_grid(
            ctx,
            stream,
            pdl,
            x_ptr,
            m_rows,
            forbid_id,
            ((Q4_VOCAB / 16) / 8) as u32,
        )
    }

    /// Shortlist `100,352` `cl100k` base BPE rows (`784` CTAs) + `384` tail special rows (`3` CTAs = `247,936..248,319`),
    /// covering 100% of Qwen4's English/ASCII/code vocabulary with `0 B` extra VRAM (`#524`).
    #[allow(clippy::too_many_arguments, clippy::not_unsafe_ptr_arg_deref)]
    #[allow(dead_code)]
    pub fn enqueue_proxy_logits_shortlist(
        &self,
        ctx: &CudaContextHandle,
        stream: CUstream,
        pdl: bool,
        x_ptr: CUdeviceptr,
        m_rows: usize,
        forbid_id: i32,
    ) -> Result<(), String> {
        self.enqueue_proxy_logits_grid(ctx, stream, pdl, x_ptr, m_rows, forbid_id, 784 + 3)
    }

    /// Configurable shortlist (`32 => 32,768 + 384 = 259` CTAs, `64 => 65,536 + 384 = 515` CTAs,
    /// `100 => 100,352 + 384 = 787` CTAs) for sub-`35 us` single-token MTP drafting (`#524`).
    #[allow(clippy::too_many_arguments, clippy::not_unsafe_ptr_arg_deref)]
    pub fn enqueue_proxy_logits_shortlist_k(
        &self,
        ctx: &CudaContextHandle,
        stream: CUstream,
        pdl: bool,
        x_ptr: CUdeviceptr,
        m_rows: usize,
        forbid_id: i32,
        shortlist_k: usize,
    ) -> Result<(), String> {
        let head_ctas: u32 = match shortlist_k {
            32 => 256,
            48 => 384,
            64 => 512,
            _ => 784,
        };
        self.enqueue_proxy_logits_grid(ctx, stream, pdl, x_ptr, m_rows, forbid_id, head_ctas + 3)
    }

    #[allow(clippy::too_many_arguments, clippy::not_unsafe_ptr_arg_deref)]
    pub(crate) fn enqueue_proxy_logits_grid(
        &self,
        ctx: &CudaContextHandle,
        stream: CUstream,
        pdl: bool,
        mut x_ptr: CUdeviceptr,
        m_rows: usize,
        mut forbid_id: i32,
        scan_grid_x: u32,
    ) -> Result<(), String> {
        if m_rows == 0 || m_rows > self.max_m {
            return Err(format!(
                "Q4CertHeadGpu::enqueue_proxy_logits: invalid m_rows={m_rows} (max {})",
                self.max_m
            ));
        }
        let m_u32 = m_rows as u32;
        let mut m_i32 = m_rows as i32;
        let mut fault_mode: i32 = 0;

        let mut ics_p = self.d_inv_chan_scale.ptr;
        let mut xc_p = self.d_x_codes.ptr;
        let mut xsc_p = self.d_x_sc.ptr;
        let mut xgs_p = self.d_x_gs.ptr;
        let mut nd_p = self.d_nu_delta.ptr;
        let mut pb_p = self.d_proxy_best.ptr;
        let mut scnt_p = self.d_suspect_count.ptr;
        let mut ret_p = self.d_retired_ctas.ptr;

        let mut a0: [*mut c_void; 11] = [
            (&mut x_ptr as *mut CUdeviceptr).cast(),
            (&mut ics_p as *mut CUdeviceptr).cast(),
            (&mut xc_p as *mut CUdeviceptr).cast(),
            (&mut xsc_p as *mut CUdeviceptr).cast(),
            (&mut xgs_p as *mut CUdeviceptr).cast(),
            (&mut nd_p as *mut CUdeviceptr).cast(),
            (&mut pb_p as *mut CUdeviceptr).cast(),
            (&mut scnt_p as *mut CUdeviceptr).cast(),
            (&mut ret_p as *mut CUdeviceptr).cast(),
            (&mut m_i32 as *mut i32).cast(),
            (&mut fault_mode as *mut i32).cast(),
        ];
        Self::launch_raw(
            ctx,
            stream,
            pdl,
            self.fns.prep_act,
            (m_u32, 1),
            256,
            &mut a0,
            "q4_cert_head_prep_act_nvfp4",
        )?;

        let mut pw_p = self.d_proxy_w.ptr;
        let mut psc_p = self.d_proxy_sc.ptr;
        let mut rs_p = self.d_row_scale.ptr;
        let mut hd_p = self.d_hat_d.ptr;
        let mut a1: [*mut c_void; 11] = [
            (&mut pw_p as *mut CUdeviceptr).cast(),
            (&mut psc_p as *mut CUdeviceptr).cast(),
            (&mut rs_p as *mut CUdeviceptr).cast(),
            (&mut xc_p as *mut CUdeviceptr).cast(),
            (&mut xsc_p as *mut CUdeviceptr).cast(),
            (&mut xgs_p as *mut CUdeviceptr).cast(),
            (&mut hd_p as *mut CUdeviceptr).cast(),
            (&mut pb_p as *mut CUdeviceptr).cast(),
            (&mut m_i32 as *mut i32).cast(),
            (&mut forbid_id as *mut i32).cast(),
            (&mut fault_mode as *mut i32).cast(),
        ];
        Self::launch_raw(
            ctx,
            stream,
            pdl,
            if m_rows > Q4_CH_MAX_M {
                self.fns.proxy_scan_m64
            } else {
                self.fns.proxy_scan
            },
            (scan_grid_x, 1),
            256,
            &mut a1,
            "q4_cert_head_proxy_scan_mxf4",
        )
    }

    #[allow(clippy::too_many_arguments, clippy::not_unsafe_ptr_arg_deref)]
    pub fn enqueue_greedy(
        &self,
        ctx: &CudaContextHandle,
        stream: CUstream,
        w_bf16_ptr: CUdeviceptr,
        x_f32_ptr: CUdeviceptr,
        m_rows: usize,
        out_tokens_ptr: CUdeviceptr,
        forbid_id: i32,
    ) -> Result<(), String> {
        self.enqueue_greedy_with_fault(
            ctx,
            stream,
            true,
            w_bf16_ptr,
            x_f32_ptr,
            m_rows,
            out_tokens_ptr,
            forbid_id,
            0,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::not_unsafe_ptr_arg_deref)]
    pub fn enqueue_greedy_with_fault(
        &self,
        ctx: &CudaContextHandle,
        stream: CUstream,
        pdl: bool,
        mut w_ptr: CUdeviceptr,
        mut x_ptr: CUdeviceptr,
        m_rows: usize,
        mut out_tokens_ptr: CUdeviceptr,
        mut forbid_id: i32,
        mut fault_mode: i32,
    ) -> Result<(), String> {
        if m_rows == 0 || m_rows > self.max_m {
            return Err(format!(
                "Q4CertHeadGpu::enqueue_greedy: invalid m_rows={m_rows} (max {})",
                self.max_m
            ));
        }
        let m_u32 = m_rows as u32;
        let mut m_i32 = m_rows as i32;

        let mut ics_p = self.d_inv_chan_scale.ptr;
        let mut xc_p = self.d_x_codes.ptr;
        let mut xsc_p = self.d_x_sc.ptr;
        let mut xgs_p = self.d_x_gs.ptr;
        let mut nd_p = self.d_nu_delta.ptr;
        let mut pb_p = self.d_proxy_best.ptr;
        let mut scnt_p = self.d_suspect_count.ptr;
        let mut ret_p = self.d_retired_ctas.ptr;

        // Stage 0: 2-term NVFP4 activation quantization + outward `(nu, delta)` + counter reset
        let mut a0: [*mut c_void; 11] = [
            (&mut x_ptr as *mut CUdeviceptr).cast(),
            (&mut ics_p as *mut CUdeviceptr).cast(),
            (&mut xc_p as *mut CUdeviceptr).cast(),
            (&mut xsc_p as *mut CUdeviceptr).cast(),
            (&mut xgs_p as *mut CUdeviceptr).cast(),
            (&mut nd_p as *mut CUdeviceptr).cast(),
            (&mut pb_p as *mut CUdeviceptr).cast(),
            (&mut scnt_p as *mut CUdeviceptr).cast(),
            (&mut ret_p as *mut CUdeviceptr).cast(),
            (&mut m_i32 as *mut i32).cast(),
            (&mut fault_mode as *mut i32).cast(),
        ];
        Self::launch_raw(
            ctx,
            stream,
            pdl,
            self.fns.prep_act,
            (m_u32, 1),
            256,
            &mut a0,
            "q4_cert_head_prep_act_nvfp4",
        )?;

        // Stage 1: `mxf4nvf4.m16n8k64` Tensor Core proxy scan + CTA seed reduction
        let mut pw_p = self.d_proxy_w.ptr;
        let mut psc_p = self.d_proxy_sc.ptr;
        let mut rs_p = self.d_row_scale.ptr;
        let mut hd_p = self.d_hat_d.ptr;
        let scan_grid_x = ((Q4_VOCAB / 16) / 8) as u32; // 1940
        let mut a1: [*mut c_void; 11] = [
            (&mut pw_p as *mut CUdeviceptr).cast(),
            (&mut psc_p as *mut CUdeviceptr).cast(),
            (&mut rs_p as *mut CUdeviceptr).cast(),
            (&mut xc_p as *mut CUdeviceptr).cast(),
            (&mut xsc_p as *mut CUdeviceptr).cast(),
            (&mut xgs_p as *mut CUdeviceptr).cast(),
            (&mut hd_p as *mut CUdeviceptr).cast(),
            (&mut pb_p as *mut CUdeviceptr).cast(),
            (&mut m_i32 as *mut i32).cast(),
            (&mut forbid_id as *mut i32).cast(),
            (&mut fault_mode as *mut i32).cast(),
        ];
        Self::launch_raw(
            ctx,
            stream,
            pdl,
            if m_rows > Q4_CH_MAX_M {
                self.fns.proxy_scan_m64
            } else {
                self.fns.proxy_scan
            },
            (scan_grid_x, 1),
            256,
            &mut a1,
            "q4_cert_head_proxy_scan_mxf4",
        )?;

        // Stage 2: Exact seed evaluation + cutoff `tau`
        let mut sb_p = self.d_seed_base.ptr;
        let mut tau_p = self.d_tau.ptr;
        let mut fb_p = self.d_final_best.ptr;
        let mut a2: [*mut c_void; 8] = [
            (&mut w_ptr as *mut CUdeviceptr).cast(),
            (&mut x_ptr as *mut CUdeviceptr).cast(),
            (&mut pb_p as *mut CUdeviceptr).cast(),
            (&mut sb_p as *mut CUdeviceptr).cast(),
            (&mut tau_p as *mut CUdeviceptr).cast(),
            (&mut fb_p as *mut CUdeviceptr).cast(),
            (&mut forbid_id as *mut i32).cast(),
            (&mut fault_mode as *mut i32).cast(),
        ];
        Self::launch_raw(
            ctx,
            stream,
            pdl,
            self.fns.seed_cutoff,
            (1, m_u32),
            256,
            &mut a2,
            "q4_cert_head_seed_cutoff",
        )?;

        // Stage 3: Outward-rounded Cauchy-Schwarz ballot prune
        let mut bd_p = self.d_bounds.ptr;
        let mut srows_p = self.d_suspect_rows.ptr;
        let prune_grid_x = Q4_VOCAB.div_ceil(1024) as u32; // 243
        let mut a3: [*mut c_void; 9] = [
            (&mut hd_p as *mut CUdeviceptr).cast(),
            (&mut bd_p as *mut CUdeviceptr).cast(),
            (&mut nd_p as *mut CUdeviceptr).cast(),
            (&mut tau_p as *mut CUdeviceptr).cast(),
            (&mut sb_p as *mut CUdeviceptr).cast(),
            (&mut srows_p as *mut CUdeviceptr).cast(),
            (&mut scnt_p as *mut CUdeviceptr).cast(),
            (&mut forbid_id as *mut i32).cast(),
            (&mut fault_mode as *mut i32).cast(),
        ];
        Self::launch_raw(
            ctx,
            stream,
            pdl,
            self.fns.prune_ballot,
            (prune_grid_x, m_u32),
            256,
            &mut a3,
            "q4_cert_head_prune_ballot",
        )?;

        // Stage 4: Exact suspect verification + Graph-safe overflow fallback
        let mut a4: [*mut c_void; 9] = [
            (&mut w_ptr as *mut CUdeviceptr).cast(),
            (&mut x_ptr as *mut CUdeviceptr).cast(),
            (&mut srows_p as *mut CUdeviceptr).cast(),
            (&mut scnt_p as *mut CUdeviceptr).cast(),
            (&mut fb_p as *mut CUdeviceptr).cast(),
            (&mut ret_p as *mut CUdeviceptr).cast(),
            (&mut out_tokens_ptr as *mut CUdeviceptr).cast(),
            (&mut forbid_id as *mut i32).cast(),
            (&mut fault_mode as *mut i32).cast(),
        ];
        Self::launch_raw(
            ctx,
            stream,
            pdl,
            self.fns.exact_verify,
            (32, m_u32),
            256,
            &mut a4,
            "q4_cert_head_exact_verify",
        )
    }

    /// Issue `#924`: Per-row 64-bit `forbid_thinking` mask batched greedy `CertHead` (`1 <= m_rows <= 64`).
    /// Zero extra device buffers (`row_forbid_mask` passed by value as `u64`); `0-ULP` identical
    /// across all 4 stages to per-row `forbid_id = if (mask >> row) & 1 != 0 { forbid_id } else { -1 }`.
    #[allow(clippy::too_many_arguments, clippy::not_unsafe_ptr_arg_deref)]
    pub fn enqueue_greedy_rowmask(
        &self,
        ctx: &CudaContextHandle,
        stream: CUstream,
        w_bf16_ptr: CUdeviceptr,
        x_f32_ptr: CUdeviceptr,
        m_rows: usize,
        out_tokens_ptr: CUdeviceptr,
        forbid_id: i32,
        row_forbid_mask: u64,
    ) -> Result<(), String> {
        let cap = self.max_m.min(Q4_CH_MAX_M_WIDE);
        if m_rows == 0 || m_rows > cap {
            return Err(format!(
                "Q4CertHeadGpu::enqueue_greedy_rowmask: invalid m_rows={m_rows} (max {cap})"
            ));
        }
        let pdl = true;
        let mut fault_mode: i32 = 0;
        let mut w_ptr = w_bf16_ptr;
        let mut x_ptr = x_f32_ptr;
        let mut out_ptr = out_tokens_ptr;
        let mut fid = forbid_id;
        let mut rmask = row_forbid_mask;
        let m_u32 = m_rows as u32;
        let mut m_i32 = m_rows as i32;

        let mut ics_p = self.d_inv_chan_scale.ptr;
        let mut xc_p = self.d_x_codes.ptr;
        let mut xsc_p = self.d_x_sc.ptr;
        let mut xgs_p = self.d_x_gs.ptr;
        let mut nd_p = self.d_nu_delta.ptr;
        let mut pb_p = self.d_proxy_best.ptr;
        let mut scnt_p = self.d_suspect_count.ptr;
        let mut ret_p = self.d_retired_ctas.ptr;

        // Stage 0: shared activation prep (row-independent)
        let mut a0: [*mut c_void; 11] = [
            (&mut x_ptr as *mut CUdeviceptr).cast(),
            (&mut ics_p as *mut CUdeviceptr).cast(),
            (&mut xc_p as *mut CUdeviceptr).cast(),
            (&mut xsc_p as *mut CUdeviceptr).cast(),
            (&mut xgs_p as *mut CUdeviceptr).cast(),
            (&mut nd_p as *mut CUdeviceptr).cast(),
            (&mut pb_p as *mut CUdeviceptr).cast(),
            (&mut scnt_p as *mut CUdeviceptr).cast(),
            (&mut ret_p as *mut CUdeviceptr).cast(),
            (&mut m_i32 as *mut i32).cast(),
            (&mut fault_mode as *mut i32).cast(),
        ];
        Self::launch_raw(
            ctx,
            stream,
            pdl,
            self.fns.prep_act,
            (m_u32, 1),
            256,
            &mut a0,
            "q4_cert_head_prep_act_nvfp4",
        )?;

        // Stage 1: rowmask proxy scan (16-row or 64-row Tensor Core kernel)
        let mut pw_p = self.d_proxy_w.ptr;
        let mut psc_p = self.d_proxy_sc.ptr;
        let mut rs_p = self.d_row_scale.ptr;
        let mut hd_p = self.d_hat_d.ptr;
        let scan_grid_x = ((Q4_VOCAB / 16) / 8) as u32;
        let mut a1: [*mut c_void; 12] = [
            (&mut pw_p as *mut CUdeviceptr).cast(),
            (&mut psc_p as *mut CUdeviceptr).cast(),
            (&mut rs_p as *mut CUdeviceptr).cast(),
            (&mut xc_p as *mut CUdeviceptr).cast(),
            (&mut xsc_p as *mut CUdeviceptr).cast(),
            (&mut xgs_p as *mut CUdeviceptr).cast(),
            (&mut hd_p as *mut CUdeviceptr).cast(),
            (&mut pb_p as *mut CUdeviceptr).cast(),
            (&mut m_i32 as *mut i32).cast(),
            (&mut fid as *mut i32).cast(),
            (&mut rmask as *mut u64).cast(),
            (&mut fault_mode as *mut i32).cast(),
        ];
        Self::launch_raw(
            ctx,
            stream,
            pdl,
            if m_rows > Q4_CH_MAX_M {
                self.fns.proxy_scan_m64_rowmask
            } else {
                self.fns.proxy_scan_rowmask
            },
            (scan_grid_x, 1),
            256,
            &mut a1,
            "q4_cert_head_proxy_scan_mxf4_rowmask",
        )?;

        // Stage 2: rowmask exact seed evaluation + cutoff tau
        let mut sb_p = self.d_seed_base.ptr;
        let mut tau_p = self.d_tau.ptr;
        let mut fb_p = self.d_final_best.ptr;
        let mut a2: [*mut c_void; 9] = [
            (&mut w_ptr as *mut CUdeviceptr).cast(),
            (&mut x_ptr as *mut CUdeviceptr).cast(),
            (&mut pb_p as *mut CUdeviceptr).cast(),
            (&mut sb_p as *mut CUdeviceptr).cast(),
            (&mut tau_p as *mut CUdeviceptr).cast(),
            (&mut fb_p as *mut CUdeviceptr).cast(),
            (&mut fid as *mut i32).cast(),
            (&mut rmask as *mut u64).cast(),
            (&mut fault_mode as *mut i32).cast(),
        ];
        Self::launch_raw(
            ctx,
            stream,
            pdl,
            self.fns.seed_cutoff_rowmask,
            (1, m_u32),
            256,
            &mut a2,
            "q4_cert_head_seed_cutoff_rowmask",
        )?;

        // Stage 3: rowmask Cauchy-Schwarz ballot prune
        let mut bd_p = self.d_bounds.ptr;
        let mut srows_p = self.d_suspect_rows.ptr;
        let prune_grid_x = Q4_VOCAB.div_ceil(1024) as u32;
        let mut a3: [*mut c_void; 10] = [
            (&mut hd_p as *mut CUdeviceptr).cast(),
            (&mut bd_p as *mut CUdeviceptr).cast(),
            (&mut nd_p as *mut CUdeviceptr).cast(),
            (&mut tau_p as *mut CUdeviceptr).cast(),
            (&mut sb_p as *mut CUdeviceptr).cast(),
            (&mut srows_p as *mut CUdeviceptr).cast(),
            (&mut scnt_p as *mut CUdeviceptr).cast(),
            (&mut fid as *mut i32).cast(),
            (&mut rmask as *mut u64).cast(),
            (&mut fault_mode as *mut i32).cast(),
        ];
        Self::launch_raw(
            ctx,
            stream,
            pdl,
            self.fns.prune_ballot_rowmask,
            (prune_grid_x, m_u32),
            256,
            &mut a3,
            "q4_cert_head_prune_ballot_rowmask",
        )?;

        // Stage 4: rowmask exact suspect verification + overflow fallback
        let mut a4: [*mut c_void; 10] = [
            (&mut w_ptr as *mut CUdeviceptr).cast(),
            (&mut x_ptr as *mut CUdeviceptr).cast(),
            (&mut srows_p as *mut CUdeviceptr).cast(),
            (&mut scnt_p as *mut CUdeviceptr).cast(),
            (&mut fb_p as *mut CUdeviceptr).cast(),
            (&mut ret_p as *mut CUdeviceptr).cast(),
            (&mut out_ptr as *mut CUdeviceptr).cast(),
            (&mut fid as *mut i32).cast(),
            (&mut rmask as *mut u64).cast(),
            (&mut fault_mode as *mut i32).cast(),
        ];
        Self::launch_raw(
            ctx,
            stream,
            pdl,
            self.fns.exact_verify_rowmask,
            (32, m_u32),
            256,
            &mut a4,
            "q4_cert_head_exact_verify_rowmask",
        )
    }

    /// Issue `#806`: `AllowBitset`-aware greedy `CertHead` (`0-ULP` exact to dense BF16 `lm_head`
    /// + `q4_mask_logits_allow_bitset` + `forbid_id` + `q4_argmax_vocab`).
    #[allow(clippy::too_many_arguments, clippy::not_unsafe_ptr_arg_deref)]
    pub fn enqueue_greedy_masked(
        &self,
        ctx: &CudaContextHandle,
        stream: CUstream,
        w_bf16_ptr: CUdeviceptr,
        x_f32_ptr: CUdeviceptr,
        m_rows: usize,
        out_tokens_ptr: CUdeviceptr,
        allow_bitset_ptr: CUdeviceptr,
        forbid_id: i32,
    ) -> Result<(), String> {
        self.enqueue_greedy_masked_with_fault(
            ctx,
            stream,
            true,
            w_bf16_ptr,
            x_f32_ptr,
            m_rows,
            out_tokens_ptr,
            allow_bitset_ptr,
            forbid_id,
            0,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::not_unsafe_ptr_arg_deref)]
    pub fn enqueue_greedy_masked_with_fault(
        &self,
        ctx: &CudaContextHandle,
        stream: CUstream,
        pdl: bool,
        mut w_ptr: CUdeviceptr,
        mut x_ptr: CUdeviceptr,
        m_rows: usize,
        mut out_tokens_ptr: CUdeviceptr,
        mut allow_bitset_ptr: CUdeviceptr,
        mut forbid_id: i32,
        mut fault_mode: i32,
    ) -> Result<(), String> {
        if m_rows == 0 || m_rows > Q4_CH_MAX_M.min(self.max_m) {
            return Err(format!(
                "Q4CertHeadGpu::enqueue_greedy_masked: invalid m_rows={m_rows} (max {})",
                Q4_CH_MAX_M.min(self.max_m)
            ));
        }
        let m_u32 = m_rows as u32;
        let mut m_i32 = m_rows as i32;

        let mut ics_p = self.d_inv_chan_scale.ptr;
        let mut xc_p = self.d_x_codes.ptr;
        let mut xsc_p = self.d_x_sc.ptr;
        let mut xgs_p = self.d_x_gs.ptr;
        let mut nd_p = self.d_nu_delta.ptr;
        let mut pb_p = self.d_proxy_best.ptr;
        let mut scnt_p = self.d_suspect_count.ptr;
        let mut ret_p = self.d_retired_ctas.ptr;

        // Stage 0: 2-term NVFP4 activation quantization + outward `(nu, delta)` + counter reset
        let mut a0: [*mut c_void; 11] = [
            (&mut x_ptr as *mut CUdeviceptr).cast(),
            (&mut ics_p as *mut CUdeviceptr).cast(),
            (&mut xc_p as *mut CUdeviceptr).cast(),
            (&mut xsc_p as *mut CUdeviceptr).cast(),
            (&mut xgs_p as *mut CUdeviceptr).cast(),
            (&mut nd_p as *mut CUdeviceptr).cast(),
            (&mut pb_p as *mut CUdeviceptr).cast(),
            (&mut scnt_p as *mut CUdeviceptr).cast(),
            (&mut ret_p as *mut CUdeviceptr).cast(),
            (&mut m_i32 as *mut i32).cast(),
            (&mut fault_mode as *mut i32).cast(),
        ];
        Self::launch_raw(
            ctx,
            stream,
            pdl,
            self.fns.prep_act,
            (m_u32, 1),
            256,
            &mut a0,
            "q4_cert_head_prep_act_nvfp4",
        )?;

        // Stage 1 (Masked): `mxf4nvf4.m16n8k64` proxy scan over eligible rows with empty-tile skip
        let mut pw_p = self.d_proxy_w.ptr;
        let mut psc_p = self.d_proxy_sc.ptr;
        let mut rs_p = self.d_row_scale.ptr;
        let mut hd_p = self.d_hat_d.ptr;
        let scan_grid_x = ((Q4_VOCAB / 16) / 8) as u32; // 1940
        let mut a1: [*mut c_void; 12] = [
            (&mut pw_p as *mut CUdeviceptr).cast(),
            (&mut psc_p as *mut CUdeviceptr).cast(),
            (&mut rs_p as *mut CUdeviceptr).cast(),
            (&mut xc_p as *mut CUdeviceptr).cast(),
            (&mut xsc_p as *mut CUdeviceptr).cast(),
            (&mut xgs_p as *mut CUdeviceptr).cast(),
            (&mut hd_p as *mut CUdeviceptr).cast(),
            (&mut pb_p as *mut CUdeviceptr).cast(),
            (&mut allow_bitset_ptr as *mut CUdeviceptr).cast(),
            (&mut m_i32 as *mut i32).cast(),
            (&mut forbid_id as *mut i32).cast(),
            (&mut fault_mode as *mut i32).cast(),
        ];
        Self::launch_raw(
            ctx,
            stream,
            pdl,
            self.fns.proxy_scan_masked,
            (scan_grid_x, 1),
            256,
            &mut a1,
            "q4_cert_head_proxy_scan_mxf4_masked",
        )?;

        // Stage 2 (Masked): Exact eligible seed evaluation + cutoff `tau` (no fixed ID 0/1)
        let mut sb_p = self.d_seed_base.ptr;
        let mut tau_p = self.d_tau.ptr;
        let mut fb_p = self.d_final_best.ptr;
        let mut a2: [*mut c_void; 9] = [
            (&mut w_ptr as *mut CUdeviceptr).cast(),
            (&mut x_ptr as *mut CUdeviceptr).cast(),
            (&mut pb_p as *mut CUdeviceptr).cast(),
            (&mut sb_p as *mut CUdeviceptr).cast(),
            (&mut tau_p as *mut CUdeviceptr).cast(),
            (&mut fb_p as *mut CUdeviceptr).cast(),
            (&mut allow_bitset_ptr as *mut CUdeviceptr).cast(),
            (&mut forbid_id as *mut i32).cast(),
            (&mut fault_mode as *mut i32).cast(),
        ];
        Self::launch_raw(
            ctx,
            stream,
            pdl,
            self.fns.seed_cutoff_masked,
            (1, m_u32),
            256,
            &mut a2,
            "q4_cert_head_seed_cutoff_masked",
        )?;

        // Stage 3 (Masked): Outward-rounded Cauchy-Schwarz ballot prune over eligible rows
        let mut bd_p = self.d_bounds.ptr;
        let mut srows_p = self.d_suspect_rows.ptr;
        let prune_grid_x = Q4_VOCAB.div_ceil(1024) as u32; // 243
        let mut a3: [*mut c_void; 10] = [
            (&mut hd_p as *mut CUdeviceptr).cast(),
            (&mut bd_p as *mut CUdeviceptr).cast(),
            (&mut nd_p as *mut CUdeviceptr).cast(),
            (&mut tau_p as *mut CUdeviceptr).cast(),
            (&mut sb_p as *mut CUdeviceptr).cast(),
            (&mut srows_p as *mut CUdeviceptr).cast(),
            (&mut scnt_p as *mut CUdeviceptr).cast(),
            (&mut allow_bitset_ptr as *mut CUdeviceptr).cast(),
            (&mut forbid_id as *mut i32).cast(),
            (&mut fault_mode as *mut i32).cast(),
        ];
        Self::launch_raw(
            ctx,
            stream,
            pdl,
            self.fns.prune_ballot_masked,
            (prune_grid_x, m_u32),
            256,
            &mut a3,
            "q4_cert_head_prune_ballot_masked",
        )?;

        // Stage 4 (Masked): Exact eligible suspect verification + masked overflow fallback
        let mut a4: [*mut c_void; 10] = [
            (&mut w_ptr as *mut CUdeviceptr).cast(),
            (&mut x_ptr as *mut CUdeviceptr).cast(),
            (&mut srows_p as *mut CUdeviceptr).cast(),
            (&mut scnt_p as *mut CUdeviceptr).cast(),
            (&mut fb_p as *mut CUdeviceptr).cast(),
            (&mut ret_p as *mut CUdeviceptr).cast(),
            (&mut out_tokens_ptr as *mut CUdeviceptr).cast(),
            (&mut allow_bitset_ptr as *mut CUdeviceptr).cast(),
            (&mut forbid_id as *mut i32).cast(),
            (&mut fault_mode as *mut i32).cast(),
        ];
        Self::launch_raw(
            ctx,
            stream,
            pdl,
            self.fns.exact_verify_masked,
            (32, m_u32),
            256,
            &mut a4,
            "q4_cert_head_exact_verify_masked",
        )
    }

    /// Issue `#816`: Lossless `0-ULP` Top-`K` (`1 <= K <= 64`) Cauchy-Schwarz Certified Proxy LM
    /// Head (`Strata#9624` clean-room adaptation). Reuses `0 B` additional weight VRAM and emits
    /// descending exact `(id, logit)` pairs matching full-vocab `q4_bf16_gemv` + exact Top-`K`
    /// bit-for-bit (including lowest-index tie-breaking and Graph-safe overflow fallback).
    #[allow(clippy::too_many_arguments, clippy::not_unsafe_ptr_arg_deref)]
    pub fn enqueue_topk(
        &self,
        ctx: &CudaContextHandle,
        stream: CUstream,
        w_bf16_ptr: CUdeviceptr,
        x_f32_ptr: CUdeviceptr,
        m_rows: usize,
        top_k: usize,
        extra_ids_ptr: CUdeviceptr,
        out_ids_ptr: CUdeviceptr,
        out_logits_ptr: CUdeviceptr,
        out_stride: usize,
        forbid_id: i32,
    ) -> Result<(), String> {
        self.enqueue_topk_with_fault(
            ctx,
            stream,
            true,
            w_bf16_ptr,
            x_f32_ptr,
            m_rows,
            top_k,
            extra_ids_ptr,
            out_ids_ptr,
            out_logits_ptr,
            out_stride,
            forbid_id,
            0,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::not_unsafe_ptr_arg_deref)]
    pub fn enqueue_topk_with_fault(
        &self,
        ctx: &CudaContextHandle,
        stream: CUstream,
        pdl: bool,
        mut w_ptr: CUdeviceptr,
        mut x_ptr: CUdeviceptr,
        m_rows: usize,
        top_k: usize,
        mut extra_ids_ptr: CUdeviceptr,
        mut out_ids_ptr: CUdeviceptr,
        mut out_logits_ptr: CUdeviceptr,
        out_stride: usize,
        mut forbid_id: i32,
        mut fault_mode: i32,
    ) -> Result<(), String> {
        if m_rows == 0 || m_rows > self.max_m {
            return Err(format!(
                "Q4CertHeadGpu::enqueue_topk: invalid m_rows={m_rows} (max {})",
                self.max_m
            ));
        }
        if top_k == 0 || top_k > Q4_CH_TOPK_MAX {
            return Err(format!(
                "Q4CertHeadGpu::enqueue_topk: invalid top_k={top_k} (expected 1..={Q4_CH_TOPK_MAX})"
            ));
        }
        if out_stride < top_k {
            return Err(format!(
                "Q4CertHeadGpu::enqueue_topk: out_stride={out_stride} < top_k={top_k}"
            ));
        }
        let m_u32 = m_rows as u32;
        let mut m_i32 = m_rows as i32;
        let mut k_i32 = top_k as i32;
        let mut stride_i32 = out_stride as i32;

        let mut ics_p = self.d_inv_chan_scale.ptr;
        let mut xc_p = self.d_x_codes.ptr;
        let mut xsc_p = self.d_x_sc.ptr;
        let mut xgs_p = self.d_x_gs.ptr;
        let mut nd_p = self.d_nu_delta.ptr;
        let mut pb_p = self.d_proxy_best.ptr;
        let mut scnt_p = self.d_suspect_count.ptr;
        let mut ret_p = self.d_retired_ctas.ptr;

        // Stage 0: 2-term NVFP4 activation quantization + outward `(nu, delta)` + counter reset
        let mut a0: [*mut c_void; 11] = [
            (&mut x_ptr as *mut CUdeviceptr).cast(),
            (&mut ics_p as *mut CUdeviceptr).cast(),
            (&mut xc_p as *mut CUdeviceptr).cast(),
            (&mut xsc_p as *mut CUdeviceptr).cast(),
            (&mut xgs_p as *mut CUdeviceptr).cast(),
            (&mut nd_p as *mut CUdeviceptr).cast(),
            (&mut pb_p as *mut CUdeviceptr).cast(),
            (&mut scnt_p as *mut CUdeviceptr).cast(),
            (&mut ret_p as *mut CUdeviceptr).cast(),
            (&mut m_i32 as *mut i32).cast(),
            (&mut fault_mode as *mut i32).cast(),
        ];
        Self::launch_raw(
            ctx,
            stream,
            pdl,
            self.fns.prep_act,
            (m_u32, 1),
            256,
            &mut a0,
            "q4_cert_head_prep_act_nvfp4",
        )?;

        // Stage 1: `mxf4nvf4.m16n8k64` Tensor Core proxy scan
        let mut pw_p = self.d_proxy_w.ptr;
        let mut psc_p = self.d_proxy_sc.ptr;
        let mut rs_p = self.d_row_scale.ptr;
        let mut hd_p = self.d_hat_d.ptr;
        let scan_grid_x = ((Q4_VOCAB / 16) / 8) as u32; // 1940
        let mut a1: [*mut c_void; 11] = [
            (&mut pw_p as *mut CUdeviceptr).cast(),
            (&mut psc_p as *mut CUdeviceptr).cast(),
            (&mut rs_p as *mut CUdeviceptr).cast(),
            (&mut xc_p as *mut CUdeviceptr).cast(),
            (&mut xsc_p as *mut CUdeviceptr).cast(),
            (&mut xgs_p as *mut CUdeviceptr).cast(),
            (&mut hd_p as *mut CUdeviceptr).cast(),
            (&mut pb_p as *mut CUdeviceptr).cast(),
            (&mut m_i32 as *mut i32).cast(),
            (&mut forbid_id as *mut i32).cast(),
            (&mut fault_mode as *mut i32).cast(),
        ];
        Self::launch_raw(
            ctx,
            stream,
            pdl,
            if m_rows > Q4_CH_MAX_M {
                self.fns.proxy_scan_m64
            } else {
                self.fns.proxy_scan
            },
            (scan_grid_x, 1),
            256,
            &mut a1,
            "q4_cert_head_proxy_scan_mxf4",
        )?;

        // Stage 1.5: Fused exact Top-64 proxy extraction + exact BF16 64-seed -> K-th lower bound `tau`
        let mut cta_p = self.d_topk_cta.ptr;
        let mut tau_p = self.d_tau.ptr;
        let mut a2: [*mut c_void; 9] = [
            (&mut w_ptr as *mut CUdeviceptr).cast(),
            (&mut x_ptr as *mut CUdeviceptr).cast(),
            (&mut hd_p as *mut CUdeviceptr).cast(),
            (&mut cta_p as *mut CUdeviceptr).cast(),
            (&mut ret_p as *mut CUdeviceptr).cast(),
            (&mut tau_p as *mut CUdeviceptr).cast(),
            (&mut k_i32 as *mut i32).cast(),
            (&mut forbid_id as *mut i32).cast(),
            (&mut fault_mode as *mut i32).cast(),
        ];
        Self::launch_raw(
            ctx,
            stream,
            pdl,
            self.fns.topk_seed_cutoff,
            (Q4_CH_TOPK_VERIFY_CTAS as u32, m_u32),
            256,
            &mut a2,
            "q4_cert_head_topk_seed_cutoff",
        )?;

        // Stage 2: Outward-rounded Cauchy-Schwarz ballot prune (`!(U < tau)`)
        let mut bd_p = self.d_bounds.ptr;
        let mut srows_p = self.d_suspect_rows.ptr;
        let prune_grid_x = Q4_VOCAB.div_ceil(1024) as u32; // 243
        let mut a3: [*mut c_void; 8] = [
            (&mut hd_p as *mut CUdeviceptr).cast(),
            (&mut bd_p as *mut CUdeviceptr).cast(),
            (&mut nd_p as *mut CUdeviceptr).cast(),
            (&mut tau_p as *mut CUdeviceptr).cast(),
            (&mut srows_p as *mut CUdeviceptr).cast(),
            (&mut scnt_p as *mut CUdeviceptr).cast(),
            (&mut forbid_id as *mut i32).cast(),
            (&mut fault_mode as *mut i32).cast(),
        ];
        Self::launch_raw(
            ctx,
            stream,
            pdl,
            self.fns.prune_ballot_topk,
            (prune_grid_x, m_u32),
            256,
            &mut a3,
            "q4_cert_head_prune_ballot_topk",
        )?;

        // Stage 3: Exact suspect Top-K verification + Graph-safe full-vocab overflow fallback.
        // Scale `verify_ctas` up to 128 at low M without exceeding `max_m * 16` CTA staging slots!
        let max_cta_slots = self.max_m * Q4_CH_TOPK_VERIFY_CTAS;
        let mut verify_ctas = Q4_CH_TOPK_VERIFY_CTAS;
        while verify_ctas < 128 && m_rows * (verify_ctas * 2) <= max_cta_slots {
            verify_ctas *= 2;
        }
        let mut a4: [*mut c_void; 17] = [
            (&mut w_ptr as *mut CUdeviceptr).cast(),
            (&mut x_ptr as *mut CUdeviceptr).cast(),
            (&mut hd_p as *mut CUdeviceptr).cast(),
            (&mut bd_p as *mut CUdeviceptr).cast(),
            (&mut nd_p as *mut CUdeviceptr).cast(),
            (&mut tau_p as *mut CUdeviceptr).cast(),
            (&mut srows_p as *mut CUdeviceptr).cast(),
            (&mut scnt_p as *mut CUdeviceptr).cast(),
            (&mut cta_p as *mut CUdeviceptr).cast(),
            (&mut ret_p as *mut CUdeviceptr).cast(),
            (&mut extra_ids_ptr as *mut CUdeviceptr).cast(),
            (&mut out_ids_ptr as *mut CUdeviceptr).cast(),
            (&mut out_logits_ptr as *mut CUdeviceptr).cast(),
            (&mut k_i32 as *mut i32).cast(),
            (&mut stride_i32 as *mut i32).cast(),
            (&mut forbid_id as *mut i32).cast(),
            (&mut fault_mode as *mut i32).cast(),
        ];
        Self::launch_raw(
            ctx,
            stream,
            pdl,
            self.fns.exact_verify_topk,
            (verify_ctas as u32, m_u32),
            256,
            &mut a4,
            "q4_cert_head_exact_verify_topk",
        )
    }

    #[allow(dead_code)]
    pub fn read_last_suspect_counts(
        &self,
        ctx: &CudaContextHandle,
        m_rows: usize,
    ) -> Result<Vec<i32>, String> {
        let mut out = vec![0i32; m_rows];
        ctx.sync_compute()?;
        unsafe {
            check_cu(
                (ctx.api.cuMemcpyDtoH_v2)(
                    out.as_mut_ptr().cast(),
                    self.d_suspect_count.ptr,
                    m_rows * 4,
                ),
                "DtoH(q4_cert_head_suspect_count)",
            )?;
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_raw(
        ctx: &CudaContextHandle,
        stream: CUstream,
        pdl: bool,
        func: VerifiedCuFunction,
        grid: (u32, u32),
        block: u32,
        params: &mut [*mut c_void],
        op_name: &str,
    ) -> Result<(), String> {
        let _contract = func.build_contract((grid.0, grid.1, 1), block, 0, false)?;
        if pdl {
            if let Some(launch_ex) = ctx.api.cuLaunchKernelEx {
                let mut attr = CUlaunchAttribute::programmatic_stream_serialization();
                let cfg = CUlaunchConfig {
                    gridDimX: grid.0 as c_uint,
                    gridDimY: grid.1 as c_uint,
                    gridDimZ: 1,
                    blockDimX: block as c_uint,
                    blockDimY: 1,
                    blockDimZ: 1,
                    sharedMemBytes: 0,
                    _pad0: 0,
                    hStream: stream,
                    attrs: &mut attr,
                    numAttrs: 1,
                    _pad1: 0,
                };
                let rc = unsafe {
                    launch_ex(&cfg, func.func, params.as_mut_ptr(), core::ptr::null_mut())
                };
                return check_cu(rc, op_name);
            }
        }
        unsafe {
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    func.func,
                    grid.0,
                    grid.1,
                    1,
                    block,
                    1,
                    1,
                    0,
                    stream,
                    params.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                op_name,
            )
        }
    }
}

impl crate::blocks::spec::dflash2::Df2SharedCertHead for Q4CertHeadGpu {
    #[inline]
    fn max_m(&self) -> usize {
        self.max_m()
    }

    #[inline]
    fn d_hat_d_ptr(&self) -> CUdeviceptr {
        self.d_hat_d_ptr()
    }

    fn enqueue_proxy_logits(
        &self,
        ctx: &CudaContextHandle,
        stream: CUstream,
        pdl: bool,
        x_ptr: CUdeviceptr,
        m_rows: usize,
        forbid_id: i32,
    ) -> Result<(), String> {
        self.enqueue_proxy_logits(ctx, stream, pdl, x_ptr, m_rows, forbid_id)
    }

    fn enqueue_proxy_logits_shortlist(
        &self,
        ctx: &CudaContextHandle,
        stream: CUstream,
        pdl: bool,
        x_ptr: CUdeviceptr,
        m_rows: usize,
        forbid_id: i32,
    ) -> Result<(), String> {
        self.enqueue_proxy_logits_shortlist(ctx, stream, pdl, x_ptr, m_rows, forbid_id)
    }
}
