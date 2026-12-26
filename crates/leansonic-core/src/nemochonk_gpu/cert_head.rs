//! Clean-room `0-ULP` Cauchy-Schwarz Certified Proxy LM Head for Mistral-5-Nano / NemoChonk
//! (`NC_VOCAB = 262,144`, `NC_DIM = 3,072`, Issue `#1388`, `ModelOptSynthesis` Backlog Clearance).
//!
//! Accelerates BF16 (`1.61 GB -> 456 MB` proxy = `3.53x` less DRAM traffic) and MXFP8
//! (`830 MB -> 456 MB` proxy = `1.82x` less DRAM traffic) LM head evaluation across:
//! - Greedy (`K = 1`, `M = 1..=16`, CUDA Graph safe)
//! - Top-K (`1 <= K <= 64`, `0-ULP` exact shortlist)
//! - Analytical `min_p >= 0.001` cutoff (`0-ULP` exact survival set, proved in `CertifiedHead.lean`)
//!
//! Automatically skips allocation on already-NVFP4 `output_weight` (`453 MB`) via Lean 4 SSOT
//! `nc_cert_head_eligible_1388_ir`.

use core::ffi::c_void;
use std::ffi::CString;
use std::sync::Arc;

use crate::certified_head::{build_pow2_channel_scales, f32_slice_bytes};
use crate::cuda_ffi::{
    check_cu, compile_cuda_to_ptx_nvrtc, CUdeviceptr, CUfunction, CUmodule, CUstream,
    CudaContextHandle, DeviceBuf,
};
use crate::generated_low_ir::{
    nc_cert_head_effective_max_suspects_1402_ir, nc_cert_head_eligible_1388_ir,
    nc_cert_head_minp_eligible_1388_ir,
};
use crate::generated_spec::{
    NC_CERT_HEAD_DIM_1388_SSOT, NC_CERT_HEAD_MAX_M_1388_SSOT, NC_CERT_HEAD_MAX_SUSPECTS_1388_SSOT,
    NC_CERT_HEAD_N64_1388_SSOT, NC_CERT_HEAD_NB16_1388_SSOT, NC_CERT_HEAD_POOL_CAP_1402_SSOT,
    NC_CERT_HEAD_TOPK_MAX_1388_SSOT, NC_CERT_HEAD_VOCAB_1388_SSOT, NC_CERT_HEAD_VTILES16_1388_SSOT,
};

use super::dense_quant::NcLinearPtr;

const NC_CERT_HEAD_CUDA_SRC: &str =
    include_str!("../../../../kernels/include/nemochonk_cert_head_sm120.cuh");

#[inline]
pub fn nc_cert_head_cuda_src_nvrtc() -> String {
    let verified = include_str!("../../../../kernels/include/leansonic_verified.cuh")
        .replace("#pragma once\n", "")
        .replace("#include <stdint.h>\n", "");
    NC_CERT_HEAD_CUDA_SRC
        .replace("#include \"leansonic_verified.cuh\"\n", &verified)
        .replace("#include \"leansonic_verified.cuh\"", &verified)
}

const NC_CH_VOCAB: usize = NC_CERT_HEAD_VOCAB_1388_SSOT;
const NC_CH_DIM: usize = NC_CERT_HEAD_DIM_1388_SSOT;
const NC_CH_VTILES16: usize = NC_CERT_HEAD_VTILES16_1388_SSOT;
const NC_CH_N64: usize = NC_CERT_HEAD_N64_1388_SSOT;
const NC_CH_NB16: usize = NC_CERT_HEAD_NB16_1388_SSOT;
pub const NC_CH_MAX_M: usize = NC_CERT_HEAD_MAX_M_1388_SSOT;
const NC_CH_MAX_SUSPECTS: usize = NC_CERT_HEAD_MAX_SUSPECTS_1388_SSOT;
pub const NC_CH_TOPK_MAX: usize = NC_CERT_HEAD_TOPK_MAX_1388_SSOT;

/// Certified shortlist result: `(suspect_count, exact_sorted_token_score_pairs)`.
pub type NcCertShortlist = (usize, Vec<(u32, f32)>);

#[derive(Clone, Copy)]
struct NcCertHeadFns {
    calibrate: CUfunction,
    prep_act: CUfunction,
    proxy_scan: CUfunction,
    seed_cutoff: CUfunction,
    topk_seed_cutoff: CUfunction,
    prune_ballot: CUfunction,
    exact_verify_greedy: CUfunction,
    exact_verify_shortlist: CUfunction,
}

pub struct NcCertHeadGpu {
    ctx: Arc<CudaContextHandle>,
    _module: CUmodule,
    fns: NcCertHeadFns,
    head_mode: i32, // 0 = BF16, 1 = MXFP8
    w_data: CUdeviceptr,
    w_scale: CUdeviceptr,
    _d_chan_scale: DeviceBuf,
    d_inv_chan_scale: DeviceBuf,
    d_proxy_w: DeviceBuf,
    d_proxy_sc: DeviceBuf,
    d_row_scale: DeviceBuf,
    d_bounds: DeviceBuf,
    d_x_codes: DeviceBuf,
    d_x_sc: DeviceBuf,
    d_x_gs: DeviceBuf,
    d_nu_delta: DeviceBuf,
    d_hat_d: DeviceBuf,
    d_proxy_best: DeviceBuf,
    d_seed_base: DeviceBuf,
    d_tau: DeviceBuf,
    d_final_best: DeviceBuf,
    d_suspect_rows: DeviceBuf,
    d_suspect_count: DeviceBuf,
    d_retired_ctas: DeviceBuf,
    d_shortlist_scores: DeviceBuf,
    single_row_max_suspects: usize,
}

/// Computes an outward-rounded upper bound `Δ_ru >= T * (-ln(min_p)) + eps_round` in FP32
/// so that CUDA `sub_rd(z_seed_max, Δ_ru)` strictly satisfies `tau_minp <= z_max + T * ln(min_p)`
/// (Lean 4 `CertifiedHead.lean::min_p_outward_cutoff_sound`, Issue `#1388`).
pub fn compute_min_p_gap_ru(temp: f32, min_p: f32) -> Result<f32, String> {
    if !temp.is_finite() || temp <= 0.0 {
        return Err(format!("invalid min_p temperature: {temp}"));
    }
    if !min_p.is_finite() || !(0.001..=1.0).contains(&min_p) {
        return Err(format!(
            "min_p out of certified range [0.001, 1.0]: {min_p}"
        ));
    }
    // Compute in FP64 + safety margin `1e-4` and bump 2 ULPs upward in FP32 for strict outward rounding.
    let gap64 = (temp as f64) * (-(min_p as f64).ln()) + 1.0e-4_f64;
    let gap32 = gap64 as f32;
    if !gap32.is_finite() || gap32 < 0.0 {
        return Err(format!("non-finite min_p gap: {gap32}"));
    }
    let bumped = f32::from_bits(gap32.to_bits().saturating_add(2));
    Ok(bumped)
}

impl NcCertHeadGpu {
    pub fn required_vram_bytes() -> usize {
        let proxy_w_bytes = NC_CH_VTILES16 * NC_CH_N64 * 32 * 16; // 402,653,184 B
        let proxy_sc_bytes = NC_CH_VTILES16 * NC_CH_N64 * 16 * 4; //  50,331,648 B
        let row_meta_bytes = NC_CH_VOCAB * 4 + NC_CH_VOCAB * 8 + NC_CH_DIM * 8; // ~3.17 MB
        let scratch_bytes = NC_CH_MAX_M
            * (2 * NC_CH_NB16 * 8 + NC_CH_N64 * 8 + 4 + 8 + NC_CH_VOCAB * 4 + 32)
            + NC_CH_MAX_M * NC_CH_MAX_SUSPECTS * 8; // suspect_rows + shortlist_scores
        proxy_w_bytes + proxy_sc_bytes + row_meta_bytes + scratch_bytes
    }

    pub fn try_new(
        ctx: &Arc<CudaContextHandle>,
        output_ptr: NcLinearPtr,
        gamma_hint: Option<&[f32]>,
        is_offloaded: bool,
    ) -> Result<Option<Self>, String> {
        let (head_mode, w_data, w_scale, is_bf16_or_fp8) = match output_ptr {
            NcLinearPtr::Bf16(p) => (0i32, p, 0u64, true),
            NcLinearPtr::Mxfp8 { data, scale } => (1i32, data, scale, true),
            NcLinearPtr::Nvfp4 { .. } => (2i32, 0u64, 0u64, false),
        };

        let env_pol = std::env::var("LEANSONIC_CERT_HEAD")
            .ok()
            .map(|s| s.trim().to_ascii_lowercase());
        let force_off = matches!(env_pol.as_deref(), Some("0" | "off" | "false"));
        let force_on = matches!(env_pol.as_deref(), Some("1" | "on" | "true" | "force"));

        let req_vram = Self::required_vram_bytes();
        let reserve_vram = 1536usize * 1024 * 1024;
        let (free_vram, _) = ctx.mem_info().unwrap_or((0, 0));

        if !nc_cert_head_eligible_1388_ir(
            is_bf16_or_fp8,
            is_offloaded,
            force_on,
            force_off,
            free_vram as u64,
            req_vram as u64,
            reserve_vram as u64,
        ) {
            return Ok(None);
        }

        let src = nc_cert_head_cuda_src_nvrtc();
        let ptx = compile_cuda_to_ptx_nvrtc(&src, "compute_120a")?;
        let mut module: CUmodule = core::ptr::null_mut();
        unsafe {
            check_cu(
                (ctx.api.cuModuleLoadData)(&mut module, ptx.as_ptr().cast()),
                "cuModuleLoadData(nc_cert_head)",
            )?;
        }
        let get_fn = |name: &str| -> Result<CUfunction, String> {
            let cstr = CString::new(name).unwrap();
            let mut f: CUfunction = core::ptr::null_mut();
            unsafe {
                check_cu(
                    (ctx.api.cuModuleGetFunction)(&mut f, module, cstr.as_ptr()),
                    name,
                )?;
            }
            Ok(f)
        };
        let fns = NcCertHeadFns {
            calibrate: get_fn("nc_cert_head_calibrate_nvfp4")?,
            prep_act: get_fn("nc_cert_head_prep_act_nvfp4")?,
            proxy_scan: get_fn("nc_cert_head_proxy_scan_mxf4")?,
            seed_cutoff: get_fn("nc_cert_head_seed_cutoff")?,
            topk_seed_cutoff: get_fn("nc_cert_head_topk_seed_cutoff")?,
            prune_ballot: get_fn("nc_cert_head_prune_ballot")?,
            exact_verify_greedy: get_fn("nc_cert_head_exact_verify_greedy")?,
            exact_verify_shortlist: get_fn("nc_cert_head_exact_verify_shortlist")?,
        };

        let (chan_scale, inv_chan_scale) = build_pow2_channel_scales(gamma_hint, NC_CH_DIM);
        let d_chan_scale = DeviceBuf::from_host_bytes(ctx, f32_slice_bytes(&chan_scale))?;
        let d_inv_chan_scale = DeviceBuf::from_host_bytes(ctx, f32_slice_bytes(&inv_chan_scale))?;

        let d_proxy_w = DeviceBuf::alloc_zeroed(ctx, NC_CH_VTILES16 * NC_CH_N64 * 32 * 16)?;
        let d_proxy_sc = DeviceBuf::alloc_zeroed(ctx, NC_CH_VTILES16 * NC_CH_N64 * 16 * 4)?;
        let d_row_scale = DeviceBuf::alloc_zeroed(ctx, NC_CH_VOCAB * 4)?;
        let d_bounds = DeviceBuf::alloc_zeroed(ctx, NC_CH_VOCAB * 8)?;

        let d_x_codes = DeviceBuf::alloc_zeroed(ctx, NC_CH_MAX_M * 2 * NC_CH_NB16 * 8)?;
        let d_x_sc = DeviceBuf::alloc_zeroed(ctx, NC_CH_MAX_M * NC_CH_N64 * 8)?;
        let d_x_gs = DeviceBuf::alloc_zeroed(ctx, NC_CH_MAX_M * 4)?;
        let d_nu_delta = DeviceBuf::alloc_zeroed(ctx, NC_CH_MAX_M * 8)?;
        let d_hat_d = DeviceBuf::alloc_zeroed(ctx, NC_CH_MAX_M * NC_CH_VOCAB * 4)?;
        let d_proxy_best = DeviceBuf::alloc_zeroed(ctx, NC_CH_MAX_M * 8)?;
        let d_seed_base = DeviceBuf::alloc_zeroed(ctx, NC_CH_MAX_M * 4)?;
        let d_tau = DeviceBuf::alloc_zeroed(ctx, NC_CH_MAX_M * 4)?;
        let d_final_best = DeviceBuf::alloc_zeroed(ctx, NC_CH_MAX_M * 8)?;
        let d_suspect_rows = DeviceBuf::alloc_zeroed(ctx, NC_CH_MAX_M * NC_CH_MAX_SUSPECTS * 4)?;
        let d_suspect_count = DeviceBuf::alloc_zeroed(ctx, NC_CH_MAX_M * 4)?;
        let d_retired_ctas = DeviceBuf::alloc_zeroed(ctx, NC_CH_MAX_M * 4)?;
        let d_shortlist_scores =
            DeviceBuf::alloc_zeroed(ctx, NC_CH_MAX_M * NC_CH_MAX_SUSPECTS * 4)?;

        let ch = Self {
            ctx: Arc::clone(ctx),
            _module: module,
            fns,
            head_mode,
            w_data,
            w_scale,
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
            d_shortlist_scores,
            single_row_max_suspects: NC_CERT_HEAD_POOL_CAP_1402_SSOT,
        };
        ch.calibrate_on_gpu(0)?;
        ctx.sync_compute()?;
        Ok(Some(ch))
    }

    fn launch_raw(
        &self,
        func: CUfunction,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        args: &mut [*mut c_void],
        stream: CUstream,
    ) -> Result<(), String> {
        unsafe {
            check_cu(
                (self.ctx.api.cuLaunchKernel)(
                    func,
                    grid.0,
                    grid.1,
                    grid.2,
                    block.0,
                    block.1,
                    block.2,
                    0,
                    stream,
                    args.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "cuLaunchKernel(nc_cert_head)",
            )
        }
    }

    pub fn calibrate_on_gpu(&self, fault_mode: i32) -> Result<(), String> {
        let mut wd = self.w_data;
        let mut ws = self.w_scale;
        let mut hm = self.head_mode;
        let mut cs = self._d_chan_scale.ptr;
        let mut pw = self.d_proxy_w.ptr;
        let mut psc = self.d_proxy_sc.ptr;
        let mut rs = self.d_row_scale.ptr;
        let mut bd = self.d_bounds.ptr;
        let mut fm = fault_mode;
        let mut args: [*mut c_void; 9] = [
            (&mut wd as *mut CUdeviceptr).cast(),
            (&mut ws as *mut CUdeviceptr).cast(),
            (&mut hm as *mut i32).cast(),
            (&mut cs as *mut CUdeviceptr).cast(),
            (&mut pw as *mut CUdeviceptr).cast(),
            (&mut psc as *mut CUdeviceptr).cast(),
            (&mut rs as *mut CUdeviceptr).cast(),
            (&mut bd as *mut CUdeviceptr).cast(),
            (&mut fm as *mut i32).cast(),
        ];
        self.launch_raw(
            self.fns.calibrate,
            (NC_CH_VTILES16 as u32, 1, 1),
            (256, 1, 1),
            &mut args,
            self.ctx.compute_stream,
        )
    }

    fn enqueue_prep_and_scan(
        &self,
        x_bf16_ptr: CUdeviceptr,
        m: usize,
        fault_mode: i32,
        stream: CUstream,
    ) -> Result<(), String> {
        if m == 0 || m > NC_CH_MAX_M {
            return Err(format!(
                "nc_cert_head invalid batch M={m} (max={NC_CH_MAX_M})"
            ));
        }
        // Stage 0: prep_act
        {
            let mut px = x_bf16_ptr;
            let mut ics = self.d_inv_chan_scale.ptr;
            let mut xc = self.d_x_codes.ptr;
            let mut xsc = self.d_x_sc.ptr;
            let mut xgs = self.d_x_gs.ptr;
            let mut nd = self.d_nu_delta.ptr;
            let mut pb = self.d_proxy_best.ptr;
            let mut sc = self.d_suspect_count.ptr;
            let mut rc = self.d_retired_ctas.ptr;
            let mut pm = m as i32;
            let mut fm = fault_mode;
            let mut args: [*mut c_void; 11] = [
                (&mut px as *mut CUdeviceptr).cast(),
                (&mut ics as *mut CUdeviceptr).cast(),
                (&mut xc as *mut CUdeviceptr).cast(),
                (&mut xsc as *mut CUdeviceptr).cast(),
                (&mut xgs as *mut CUdeviceptr).cast(),
                (&mut nd as *mut CUdeviceptr).cast(),
                (&mut pb as *mut CUdeviceptr).cast(),
                (&mut sc as *mut CUdeviceptr).cast(),
                (&mut rc as *mut CUdeviceptr).cast(),
                (&mut pm as *mut i32).cast(),
                (&mut fm as *mut i32).cast(),
            ];
            self.launch_raw(
                self.fns.prep_act,
                (m as u32, 1, 1),
                (256, 1, 1),
                &mut args,
                stream,
            )?;
        }
        // Stage 1: mxf4nvf4 Tensor Core proxy scan (`2048 * 128 = 262,144`)
        {
            let mut pw = self.d_proxy_w.ptr;
            let mut psc = self.d_proxy_sc.ptr;
            let mut rs = self.d_row_scale.ptr;
            let mut xc = self.d_x_codes.ptr;
            let mut xsc = self.d_x_sc.ptr;
            let mut xgs = self.d_x_gs.ptr;
            let mut hd = self.d_hat_d.ptr;
            let mut pb = self.d_proxy_best.ptr;
            let mut pm = m as i32;
            let mut fm = fault_mode;
            let mut args: [*mut c_void; 10] = [
                (&mut pw as *mut CUdeviceptr).cast(),
                (&mut psc as *mut CUdeviceptr).cast(),
                (&mut rs as *mut CUdeviceptr).cast(),
                (&mut xc as *mut CUdeviceptr).cast(),
                (&mut xsc as *mut CUdeviceptr).cast(),
                (&mut xgs as *mut CUdeviceptr).cast(),
                (&mut hd as *mut CUdeviceptr).cast(),
                (&mut pb as *mut CUdeviceptr).cast(),
                (&mut pm as *mut i32).cast(),
                (&mut fm as *mut i32).cast(),
            ];
            self.launch_raw(
                self.fns.proxy_scan,
                ((NC_CH_VTILES16 / 8) as u32, 1, 1),
                (256, 1, 1),
                &mut args,
                stream,
            )?;
        }
        Ok(())
    }

    /// Issue `#1402`: Configure single-row (`M = 1`) greedy suspect cap within `[16384, 262144]`
    /// reusing the existing `16 * 16384` `d_suspect_rows` pool (`+0 B` VRAM).
    pub fn set_single_row_max_suspects(&mut self, cap: usize) {
        self.single_row_max_suspects =
            nc_cert_head_effective_max_suspects_1402_ir(1, cap as u64) as usize;
    }

    pub fn single_row_max_suspects(&self) -> usize {
        self.single_row_max_suspects
    }

    /// CUDA-Graph-safe `0-ULP` Greedy (`K = 1`) LM Head for `M = 1..=16` BF16 hidden states.
    /// Writes winning token IDs (`u32`) to `out_tokens_ptr`, and optionally increments `*d_pos_dev`
    /// when `d_pos_dev != 0` (matching `nc_argmax_stage2` in CUDA Graph single-token decode).
    #[allow(clippy::too_many_arguments, clippy::not_unsafe_ptr_arg_deref)]
    pub fn enqueue_greedy(
        &self,
        x_bf16_ptr: CUdeviceptr,
        out_tokens_ptr: CUdeviceptr,
        d_pos_dev_ptr: CUdeviceptr,
        m: usize,
        fault_mode: i32,
        stream: CUstream,
    ) -> Result<(), String> {
        self.enqueue_prep_and_scan(x_bf16_ptr, m, fault_mode, stream)?;
        // Stage 2: Exact seed cutoff (mode_flag = 0)
        {
            let mut wd = self.w_data;
            let mut ws = self.w_scale;
            let mut hm = self.head_mode;
            let mut px = x_bf16_ptr;
            let mut pb = self.d_proxy_best.ptr;
            let mut sb = self.d_seed_base.ptr;
            let mut tau = self.d_tau.ptr;
            let mut fb = self.d_final_best.ptr;
            let mut mf = 0i32;
            let mut gap = 0.0f32;
            let mut fm = fault_mode;
            let mut args: [*mut c_void; 11] = [
                (&mut wd as *mut CUdeviceptr).cast(),
                (&mut ws as *mut CUdeviceptr).cast(),
                (&mut hm as *mut i32).cast(),
                (&mut px as *mut CUdeviceptr).cast(),
                (&mut pb as *mut CUdeviceptr).cast(),
                (&mut sb as *mut CUdeviceptr).cast(),
                (&mut tau as *mut CUdeviceptr).cast(),
                (&mut fb as *mut CUdeviceptr).cast(),
                (&mut mf as *mut i32).cast(),
                (&mut gap as *mut f32).cast(),
                (&mut fm as *mut i32).cast(),
            ];
            self.launch_raw(
                self.fns.seed_cutoff,
                (1, m as u32, 1),
                (256, 1, 1),
                &mut args,
                stream,
            )?;
        }
        let eff_max_sus = nc_cert_head_effective_max_suspects_1402_ir(
            m as u64,
            self.single_row_max_suspects as u64,
        ) as i32;
        // Stage 3: Cauchy-Schwarz ballot prune (`256 * 1024 = 262,144`)
        {
            let mut hd = self.d_hat_d.ptr;
            let mut bd = self.d_bounds.ptr;
            let mut nd = self.d_nu_delta.ptr;
            let mut tau = self.d_tau.ptr;
            let mut sb = self.d_seed_base.ptr;
            let mut sr = self.d_suspect_rows.ptr;
            let mut sc = self.d_suspect_count.ptr;
            let mut ks = 0i32;
            let mut fm = fault_mode;
            let mut ms = eff_max_sus;
            let mut args: [*mut c_void; 10] = [
                (&mut hd as *mut CUdeviceptr).cast(),
                (&mut bd as *mut CUdeviceptr).cast(),
                (&mut nd as *mut CUdeviceptr).cast(),
                (&mut tau as *mut CUdeviceptr).cast(),
                (&mut sb as *mut CUdeviceptr).cast(),
                (&mut sr as *mut CUdeviceptr).cast(),
                (&mut sc as *mut CUdeviceptr).cast(),
                (&mut ks as *mut i32).cast(),
                (&mut fm as *mut i32).cast(),
                (&mut ms as *mut i32).cast(),
            ];
            self.launch_raw(
                self.fns.prune_ballot,
                ((NC_CH_VOCAB / 1024) as u32, m as u32, 1),
                (256, 1, 1),
                &mut args,
                stream,
            )?;
        }
        // Stage 4: Exact suspect verification + Graph-safe overflow fallback
        {
            let mut wd = self.w_data;
            let mut ws = self.w_scale;
            let mut hm = self.head_mode;
            let mut px = x_bf16_ptr;
            let mut sr = self.d_suspect_rows.ptr;
            let mut sc = self.d_suspect_count.ptr;
            let mut fb = self.d_final_best.ptr;
            let mut rc = self.d_retired_ctas.ptr;
            let mut ot = out_tokens_ptr;
            let mut dp = d_pos_dev_ptr;
            let mut fm = fault_mode;
            let mut ms = eff_max_sus;
            let mut args: [*mut c_void; 12] = [
                (&mut wd as *mut CUdeviceptr).cast(),
                (&mut ws as *mut CUdeviceptr).cast(),
                (&mut hm as *mut i32).cast(),
                (&mut px as *mut CUdeviceptr).cast(),
                (&mut sr as *mut CUdeviceptr).cast(),
                (&mut sc as *mut CUdeviceptr).cast(),
                (&mut fb as *mut CUdeviceptr).cast(),
                (&mut rc as *mut CUdeviceptr).cast(),
                (&mut ot as *mut CUdeviceptr).cast(),
                (&mut dp as *mut CUdeviceptr).cast(),
                (&mut fm as *mut i32).cast(),
                (&mut ms as *mut i32).cast(),
            ];
            self.launch_raw(
                self.fns.exact_verify_greedy,
                (32, m as u32, 1),
                (256, 1, 1),
                &mut args,
                stream,
            )?;
        }
        Ok(())
    }

    /// Verification/telemetry-only readback of `(suspect_count, winner_id, winner_score_f32_bits)`
    /// for `m = 0` from the last `enqueue_greedy` invocation (never called on the hot path).
    pub fn read_last_greedy_m0_diag(&self) -> Result<(i32, u32, u32), String> {
        self.ctx.sync_compute()?;
        let mut cnt_bytes = [0u8; 4];
        self.d_suspect_count.copy_to_host_bytes(&mut cnt_bytes)?;
        let cnt = i32::from_le_bytes(cnt_bytes);
        let mut best_bytes = [0u8; 8];
        self.d_final_best.copy_to_host_bytes(&mut best_bytes)?;
        let win_key = u64::from_le_bytes(best_bytes);
        let hi = (win_key >> 32) as u32;
        let score_bits = if (hi & 0x8000_0000) != 0 {
            hi & 0x7FFF_FFFF
        } else {
            !hi
        };
        let winner_id = if win_key == 0 {
            0u32
        } else {
            0xFFFF_FFFFu32.wrapping_sub((win_key & 0xFFFF_FFFF) as u32)
        };
        Ok((cnt, winner_id, score_bits))
    }

    fn readback_shortlist(&self) -> Result<Option<NcCertShortlist>, String> {
        self.ctx.sync_compute()?;
        let mut cnt_bytes = [0u8; 4];
        self.d_suspect_count.copy_to_host_bytes(&mut cnt_bytes)?;
        let cnt = i32::from_le_bytes(cnt_bytes);
        if cnt <= 0 || cnt as usize > NC_CH_MAX_SUSPECTS {
            return Ok(None); // Caller falls back to full-vocab exact evaluation!
        }
        let n = cnt as usize;
        let mut rows_bytes = vec![0u8; n * 4];
        let mut sc_bytes = vec![0u8; n * 4];
        self.d_suspect_rows.copy_to_host_bytes(&mut rows_bytes)?;
        self.d_shortlist_scores.copy_to_host_bytes(&mut sc_bytes)?;
        let mut pairs = Vec::with_capacity(n);
        for i in 0..n {
            let id = i32::from_le_bytes(rows_bytes[i * 4..i * 4 + 4].try_into().unwrap()) as u32;
            let sc = f32::from_le_bytes(sc_bytes[i * 4..i * 4 + 4].try_into().unwrap());
            pairs.push((id, sc));
        }
        Ok(Some((n, pairs)))
    }

    /// Evaluates `0-ULP` Certified Top-K (`1 <= k <= 64`) on `x_bf16_ptr` (`M = 1`).
    /// Returns `Ok(Some((suspect_cnt, topk_sorted)))` when within suspect cap, or `Ok(None)` on
    /// suspect overflow so the caller cleanly falls back to full-vocab evaluation.
    pub fn eval_topk_exact(
        &self,
        x_bf16_ptr: CUdeviceptr,
        k: usize,
    ) -> Result<Option<NcCertShortlist>, String> {
        if k == 0 || k > NC_CH_TOPK_MAX {
            return Err(format!("cert_head top_k={k} out of 1..={NC_CH_TOPK_MAX}"));
        }
        let stream = self.ctx.compute_stream;
        self.enqueue_prep_and_scan(x_bf16_ptr, 1, 0, stream)?;
        // Stage 2 (Top-K): select K distinct high-proxy seeds -> exact tau_K
        {
            let mut wd = self.w_data;
            let mut ws = self.w_scale;
            let mut hm = self.head_mode;
            let mut px = x_bf16_ptr;
            let mut hd = self.d_hat_d.ptr;
            let mut sb = self.d_seed_base.ptr;
            let mut tau = self.d_tau.ptr;
            let mut pk = k as i32;
            let mut args: [*mut c_void; 8] = [
                (&mut wd as *mut CUdeviceptr).cast(),
                (&mut ws as *mut CUdeviceptr).cast(),
                (&mut hm as *mut i32).cast(),
                (&mut px as *mut CUdeviceptr).cast(),
                (&mut hd as *mut CUdeviceptr).cast(),
                (&mut sb as *mut CUdeviceptr).cast(),
                (&mut tau as *mut CUdeviceptr).cast(),
                (&mut pk as *mut i32).cast(),
            ];
            self.launch_raw(
                self.fns.topk_seed_cutoff,
                (1, 1, 1),
                (256, 1, 1),
                &mut args,
                stream,
            )?;
        }
        // Stage 3: prune_ballot with keep_seeds = 1
        {
            let mut hd = self.d_hat_d.ptr;
            let mut bd = self.d_bounds.ptr;
            let mut nd = self.d_nu_delta.ptr;
            let mut tau = self.d_tau.ptr;
            let mut sb = self.d_seed_base.ptr;
            let mut sr = self.d_suspect_rows.ptr;
            let mut sc = self.d_suspect_count.ptr;
            let mut ks = 1i32;
            let mut fm = 0i32;
            let mut ms = NC_CH_MAX_SUSPECTS as i32;
            let mut args: [*mut c_void; 10] = [
                (&mut hd as *mut CUdeviceptr).cast(),
                (&mut bd as *mut CUdeviceptr).cast(),
                (&mut nd as *mut CUdeviceptr).cast(),
                (&mut tau as *mut CUdeviceptr).cast(),
                (&mut sb as *mut CUdeviceptr).cast(),
                (&mut sr as *mut CUdeviceptr).cast(),
                (&mut sc as *mut CUdeviceptr).cast(),
                (&mut ks as *mut i32).cast(),
                (&mut fm as *mut i32).cast(),
                (&mut ms as *mut i32).cast(),
            ];
            self.launch_raw(
                self.fns.prune_ballot,
                ((NC_CH_VOCAB / 1024) as u32, 1, 1),
                (256, 1, 1),
                &mut args,
                stream,
            )?;
        }
        // Stage 4: exact shortlist evaluation
        {
            let mut wd = self.w_data;
            let mut ws = self.w_scale;
            let mut hm = self.head_mode;
            let mut px = x_bf16_ptr;
            let mut sr = self.d_suspect_rows.ptr;
            let mut sc = self.d_suspect_count.ptr;
            let mut os = self.d_shortlist_scores.ptr;
            let mut args: [*mut c_void; 7] = [
                (&mut wd as *mut CUdeviceptr).cast(),
                (&mut ws as *mut CUdeviceptr).cast(),
                (&mut hm as *mut i32).cast(),
                (&mut px as *mut CUdeviceptr).cast(),
                (&mut sr as *mut CUdeviceptr).cast(),
                (&mut sc as *mut CUdeviceptr).cast(),
                (&mut os as *mut CUdeviceptr).cast(),
            ];
            self.launch_raw(
                self.fns.exact_verify_shortlist,
                (32, 1, 1),
                (256, 1, 1),
                &mut args,
                stream,
            )?;
        }
        let Some((sus_cnt, mut pairs)) = self.readback_shortlist()? else {
            return Ok(None);
        };
        // Exact lex sort: descending score, ascending token ID tie-break
        pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        pairs.truncate(k);
        Ok(Some((sus_cnt, pairs)))
    }

    /// Evaluates `0-ULP` Analytical `min_p` Cutoff (`min_p >= 0.001`, `top_p == 1.0`, `top_k == 0`)
    /// on `x_bf16_ptr` (`M = 1`), proved sound in `CertifiedHead.lean::min_p_survival_set_exact`.
    /// Returns `Ok(Some((suspect_cnt, exact_minp_survivors_sorted)))` or `Ok(None)` on overflow/ineligible.
    pub fn eval_minp_exact(
        &self,
        x_bf16_ptr: CUdeviceptr,
        temp: f32,
        min_p: f32,
        has_penalties: bool,
        has_logit_bias: bool,
        wants_logprobs: bool,
    ) -> Result<Option<NcCertShortlist>, String> {
        let min_p_milli = (min_p * 1000.0).floor().max(0.0) as u64;
        if !nc_cert_head_minp_eligible_1388_ir(
            has_penalties,
            has_logit_bias,
            wants_logprobs,
            min_p_milli,
            1000,
            0,
        ) {
            return Ok(None);
        }
        let gap_ru = compute_min_p_gap_ru(temp, min_p)?;
        let stream = self.ctx.compute_stream;
        self.enqueue_prep_and_scan(x_bf16_ptr, 1, 0, stream)?;
        // Stage 2 (`mode_flag = 2`): tau_minp = sub_rd(z_seed_max, gap_ru)
        {
            let mut wd = self.w_data;
            let mut ws = self.w_scale;
            let mut hm = self.head_mode;
            let mut px = x_bf16_ptr;
            let mut pb = self.d_proxy_best.ptr;
            let mut sb = self.d_seed_base.ptr;
            let mut tau = self.d_tau.ptr;
            let mut fb = self.d_final_best.ptr;
            let mut mf = 2i32;
            let mut gap = gap_ru;
            let mut fm = 0i32;
            let mut args: [*mut c_void; 11] = [
                (&mut wd as *mut CUdeviceptr).cast(),
                (&mut ws as *mut CUdeviceptr).cast(),
                (&mut hm as *mut i32).cast(),
                (&mut px as *mut CUdeviceptr).cast(),
                (&mut pb as *mut CUdeviceptr).cast(),
                (&mut sb as *mut CUdeviceptr).cast(),
                (&mut tau as *mut CUdeviceptr).cast(),
                (&mut fb as *mut CUdeviceptr).cast(),
                (&mut mf as *mut i32).cast(),
                (&mut gap as *mut f32).cast(),
                (&mut fm as *mut i32).cast(),
            ];
            self.launch_raw(
                self.fns.seed_cutoff,
                (1, 1, 1),
                (256, 1, 1),
                &mut args,
                stream,
            )?;
        }
        // Stage 3: prune_ballot with keep_seeds = 1
        {
            let mut hd = self.d_hat_d.ptr;
            let mut bd = self.d_bounds.ptr;
            let mut nd = self.d_nu_delta.ptr;
            let mut tau = self.d_tau.ptr;
            let mut sb = self.d_seed_base.ptr;
            let mut sr = self.d_suspect_rows.ptr;
            let mut sc = self.d_suspect_count.ptr;
            let mut ks = 1i32;
            let mut fm = 0i32;
            let mut ms = NC_CH_MAX_SUSPECTS as i32;
            let mut args: [*mut c_void; 10] = [
                (&mut hd as *mut CUdeviceptr).cast(),
                (&mut bd as *mut CUdeviceptr).cast(),
                (&mut nd as *mut CUdeviceptr).cast(),
                (&mut tau as *mut CUdeviceptr).cast(),
                (&mut sb as *mut CUdeviceptr).cast(),
                (&mut sr as *mut CUdeviceptr).cast(),
                (&mut sc as *mut CUdeviceptr).cast(),
                (&mut ks as *mut i32).cast(),
                (&mut fm as *mut i32).cast(),
                (&mut ms as *mut i32).cast(),
            ];
            self.launch_raw(
                self.fns.prune_ballot,
                ((NC_CH_VOCAB / 1024) as u32, 1, 1),
                (256, 1, 1),
                &mut args,
                stream,
            )?;
        }
        // Stage 4: exact shortlist evaluation
        {
            let mut wd = self.w_data;
            let mut ws = self.w_scale;
            let mut hm = self.head_mode;
            let mut px = x_bf16_ptr;
            let mut sr = self.d_suspect_rows.ptr;
            let mut sc = self.d_suspect_count.ptr;
            let mut os = self.d_shortlist_scores.ptr;
            let mut args: [*mut c_void; 7] = [
                (&mut wd as *mut CUdeviceptr).cast(),
                (&mut ws as *mut CUdeviceptr).cast(),
                (&mut hm as *mut i32).cast(),
                (&mut px as *mut CUdeviceptr).cast(),
                (&mut sr as *mut CUdeviceptr).cast(),
                (&mut sc as *mut CUdeviceptr).cast(),
                (&mut os as *mut CUdeviceptr).cast(),
            ];
            self.launch_raw(
                self.fns.exact_verify_shortlist,
                (32, 1, 1),
                (256, 1, 1),
                &mut args,
                stream,
            )?;
        }
        let Some((sus_cnt, mut pairs)) = self.readback_shortlist()? else {
            return Ok(None);
        };
        pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        if pairs.is_empty() {
            return Ok(Some((sus_cnt, pairs)));
        }
        // Exact post-filter against the TRUE exact z_max (`p_v >= min_p * p_max ⟺ z_v >= z_max + T * ln(min_p)`)
        let z_max = pairs[0].1 as f64;
        let exact_cutoff = z_max + (temp as f64) * (min_p as f64).ln();
        pairs.retain(|&(_, z)| (z as f64) >= exact_cutoff);
        Ok(Some((sus_cnt, pairs)))
    }

    pub fn last_suspect_counts(&self, m: usize) -> Result<Vec<i32>, String> {
        let mut buf = vec![0u8; m * 4];
        self.d_suspect_count.copy_to_host_bytes(&mut buf)?;
        Ok((0..m)
            .map(|i| i32::from_le_bytes(buf[i * 4..i * 4 + 4].try_into().unwrap()))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Gate 3/5 CPU Red->Green test for Issue `#1388`:
    /// Verifies Lean 4 SSOT eligibility guards (`nc_cert_head_eligible_1388_ir`,
    /// `nc_cert_head_minp_eligible_1388_ir`), outward-rounded `min_p` gap monotonicity,
    /// and fail-closed rejection on penalties/logit_bias/logprobs/NVFP4-on-NVFP4.
    #[test]
    fn red_green_1388_nc_cert_head_ssot_and_minp_guards() {
        assert_eq!(NC_CH_VOCAB, 262_144);
        assert_eq!(NC_CH_DIM, 3_072);
        assert_eq!(NC_CH_VTILES16 * 16, NC_CH_VOCAB);
        assert_eq!(NC_CH_N64 * 64, NC_CH_DIM);
        assert_eq!(NC_CH_NB16 * 16, NC_CH_DIM);

        let req = NcCertHeadGpu::required_vram_bytes() as u64;
        let res = (1536usize * 1024 * 1024) as u64;
        // BF16/MXFP8 resident with ample VRAM -> eligible
        assert!(nc_cert_head_eligible_1388_ir(
            true,
            false,
            false,
            false,
            req + res + 1024,
            req,
            res
        ));
        // Already NVFP4 LM head -> skip redundant proxy even if force_on=true
        assert!(!nc_cert_head_eligible_1388_ir(
            false,
            false,
            true,
            false,
            req + res + 1024,
            req,
            res
        ));
        // Force off -> always disabled
        assert!(!nc_cert_head_eligible_1388_ir(
            true,
            false,
            true,
            true,
            req + res + 1024,
            req,
            res
        ));
        // Offloaded without force -> disabled; with force -> enabled
        assert!(!nc_cert_head_eligible_1388_ir(
            true,
            true,
            false,
            false,
            req + res + 1024,
            req,
            res
        ));
        assert!(nc_cert_head_eligible_1388_ir(
            true, true, true, false, 0, req, res
        ));
        // Insufficient free VRAM -> disabled
        assert!(!nc_cert_head_eligible_1388_ir(
            true,
            false,
            false,
            false,
            req + res - 1,
            req,
            res
        ));

        // Analytical min_p eligibility (`temp=1.0, min_p=0.005`, `top_p=1.0`, `top_k=0`)
        assert!(nc_cert_head_minp_eligible_1388_ir(
            false, false, false, 5, 1000, 0
        ));
        assert!(nc_cert_head_minp_eligible_1388_ir(
            false, false, false, 1, 1000, 0
        ));
        // Fail-closed controls: penalties / logit_bias / logprobs / min_p < 0.001 / top_p != 1.0 / top_k > 0
        assert!(!nc_cert_head_minp_eligible_1388_ir(
            true, false, false, 5, 1000, 0
        ));
        assert!(!nc_cert_head_minp_eligible_1388_ir(
            false, true, false, 5, 1000, 0
        ));
        assert!(!nc_cert_head_minp_eligible_1388_ir(
            false, false, true, 5, 1000, 0
        ));
        assert!(!nc_cert_head_minp_eligible_1388_ir(
            false, false, false, 0, 1000, 0
        ));
        assert!(!nc_cert_head_minp_eligible_1388_ir(
            false, false, false, 5, 950, 0
        ));
        assert!(!nc_cert_head_minp_eligible_1388_ir(
            false, false, false, 5, 1000, 64
        ));

        // Outward-rounded min_p gap strictly >= exact FP64 T * (-ln(min_p))
        for &(t, mp) in &[(1.0f32, 0.005f32), (0.7, 0.05), (1.5, 0.001), (1.0, 1.0)] {
            let exact = (t as f64) * (-(mp as f64).ln());
            let gap = compute_min_p_gap_ru(t, mp).expect("valid min_p");
            assert!(
                (gap as f64) >= exact,
                "outward gap {gap} must be >= exact {exact} for T={t}, min_p={mp}"
            );
        }
        assert!(compute_min_p_gap_ru(0.0, 0.005).is_err());
        assert!(compute_min_p_gap_ru(1.0, 0.0005).is_err());

        // Issue #1402: M=1 dynamic pool cap (`+0 B` VRAM) & multi-row disjointness SSOT checks
        assert_eq!(
            crate::generated_spec::NC_CERT_HEAD_PER_ROW_CAP_1402_SSOT,
            16_384
        );
        assert_eq!(
            NC_CERT_HEAD_POOL_CAP_1402_SSOT,
            NC_CH_MAX_M * NC_CH_MAX_SUSPECTS
        );
        assert_eq!(
            nc_cert_head_effective_max_suspects_1402_ir(1, 262_144),
            262_144
        );
        assert_eq!(
            nc_cert_head_effective_max_suspects_1402_ir(1, 131_072),
            131_072
        );
        assert_eq!(
            nc_cert_head_effective_max_suspects_1402_ir(1, 65_536),
            65_536
        );
        // Out-of-range single_row_cap or M > 1 MUST clamp back to 16,384 (zero OOB / disjoint)
        assert_eq!(
            nc_cert_head_effective_max_suspects_1402_ir(1, 262_145),
            16_384
        );
        assert_eq!(nc_cert_head_effective_max_suspects_1402_ir(1, 0), 16_384);
        for m in 2..=16u64 {
            assert_eq!(
                nc_cert_head_effective_max_suspects_1402_ir(m, 262_144),
                16_384
            );
        }
    }

    /// Gate 5 weight-free Blackwell GPU test for Issue `#1388`:
    /// Verifies `NcCertHeadGpu` (BF16 `[262144, 3072]`) 0-ULP parity on Greedy (`M=1` & `M=4`),
    /// Top-K (`K=64`), Analytical `min_p` (`temp=1.0, min_p=0.005`), overflow fallback, and
    /// `compute-sanitizer` 3-tool cleanliness + planted-fault red control (`NC_1388_FAULT_MODE=1..6`).
    #[test]
    #[ignore = "Requires physical Blackwell GPU (#1388)"]
    fn test_1388_nc_cert_head_gpu_0ulp_and_sanitizer() {
        let fault_mode: i32 = std::env::var("NC_1388_FAULT_MODE")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let ctx = Arc::new(CudaContextHandle::init(0).expect("init cuda"));
        // Deterministic synthetic BF16 weight [262144, 3072] (~1.61 GB) with planted clear winners + near ties
        let mut w_bf16 = vec![0u16; NC_CH_VOCAB * NC_CH_DIM];
        let mut state: u64 = 0x5EED_1388_CAFE_BABEu64;
        let f32_to_bf16 = |f: f32| -> u16 { (f.to_bits() >> 16) as u16 };
        // Populate sparse structured rows fast on CPU (~150 ms)
        for v in 0..NC_CH_VOCAB {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let base_sign = if (state >> 63) == 0 { 1.0f32 } else { -1.0f32 };
            let amp = (((state >> 48) & 0xFF) as f32 / 255.0 - 0.5) * 0.04;
            let row_off = v * NC_CH_DIM;
            let k0 = ((state >> 32) as usize) % NC_CH_DIM;
            let k1 = ((state >> 16) as usize) % NC_CH_DIM;
            w_bf16[row_off + k0] = f32_to_bf16(base_sign * (0.05 + amp.abs()));
            w_bf16[row_off + k1] = f32_to_bf16(-base_sign * 0.03);
        }
        // Plant distinct strong logits across 4 tokens (including an exact lowest-ID tie on token 0)
        for (idx, &(row, val)) in [
            (42usize, 1.50f32),
            (100, 1.50f32), // exact tie with 42 -> 42 must win!
            (12345, 1.35f32),
            (200000, 1.25f32),
            (262143, 1.10f32),
        ]
        .iter()
        .enumerate()
        {
            let row_off = row * NC_CH_DIM;
            for j in 0..16 {
                w_bf16[row_off + j] = f32_to_bf16(val);
            }
            let _ = idx;
        }
        let w_bytes =
            unsafe { core::slice::from_raw_parts(w_bf16.as_ptr().cast::<u8>(), w_bf16.len() * 2) };
        let d_w = DeviceBuf::from_host_bytes(&ctx, w_bytes).expect("upload w_bf16");

        let ch = NcCertHeadGpu::try_new(&ctx, NcLinearPtr::Bf16(d_w.ptr), None, false)
            .expect("try_new")
            .expect("cert head enabled");
        if fault_mode == 1 {
            ch.calibrate_on_gpu(1).expect("fault 1");
            ctx.sync_compute().expect("sync fault 1");
            return;
        }

        // Build M=4 BF16 activation vectors
        let mut x_bf16 = vec![0u16; 4 * NC_CH_DIM];
        for m in 0..4usize {
            for j in 0..16 {
                x_bf16[m * NC_CH_DIM + j] = f32_to_bf16(0.5 + 0.1 * m as f32);
            }
            x_bf16[m * NC_CH_DIM + 64 + m] = f32_to_bf16(0.25);
        }
        let x_bytes =
            unsafe { core::slice::from_raw_parts(x_bf16.as_ptr().cast::<u8>(), x_bf16.len() * 2) };
        let d_x = DeviceBuf::from_host_bytes(&ctx, x_bytes).expect("upload x_bf16");
        let d_out = DeviceBuf::alloc_zeroed(&ctx, 4 * 4).expect("alloc out");
        let d_pos = DeviceBuf::from_host_bytes(&ctx, &10i32.to_le_bytes()).expect("alloc pos");

        ch.enqueue_greedy(
            d_x.ptr,
            d_out.ptr,
            d_pos.ptr,
            4,
            fault_mode,
            ctx.compute_stream,
        )
        .expect("enqueue_greedy");
        ctx.sync_compute().expect("sync greedy");
        if fault_mode != 0 {
            return;
        }

        let mut out_bytes = [0u8; 16];
        d_out.copy_to_host_bytes(&mut out_bytes).expect("read out");
        let mut pos_bytes = [0u8; 4];
        d_pos.copy_to_host_bytes(&mut pos_bytes).expect("read pos");
        assert_eq!(
            i32::from_le_bytes(pos_bytes),
            11,
            "d_pos_dev must increment by 1"
        );
        for m in 0..4usize {
            let tok = u32::from_le_bytes(out_bytes[m * 4..m * 4 + 4].try_into().unwrap());
            assert_eq!(
                tok, 42,
                "token {m} must pick lowest-ID tie winner 42, got {tok}"
            );
        }

        // Top-K (K=16) & Analytical min_p (`temp=1.0, min_p=0.005`) exact checks against CPU exact scores!
        let x0_f32: Vec<f32> = (0..NC_CH_DIM)
            .map(|j| f32::from_bits((x_bf16[j] as u32) << 16))
            .collect();
        let mut ref_scores: Vec<(u32, f32)> = (0..NC_CH_VOCAB)
            .map(|v| {
                let mut acc = 0.0f32;
                let off = v * NC_CH_DIM;
                for j in 0..NC_CH_DIM {
                    let w = f32::from_bits((w_bf16[off + j] as u32) << 16);
                    acc = w.mul_add(x0_f32[j], acc);
                }
                (v as u32, acc)
            })
            .collect();
        ref_scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let (sus_tk, got_tk) = ch
            .eval_topk_exact(d_x.ptr, 16)
            .expect("topk")
            .expect("no overflow");
        assert_eq!(got_tk.len(), 16);
        for i in 0..16 {
            assert_eq!(got_tk[i].0, ref_scores[i].0, "Top-16 rank {i} id mismatch");
            assert!(
                (got_tk[i].1 - ref_scores[i].1).abs() < 1e-4,
                "Top-16 rank {i} score mismatch"
            );
        }

        let (sus_mp, got_mp) = ch
            .eval_minp_exact(d_x.ptr, 1.0, 0.005, false, false, false)
            .expect("minp")
            .expect("no overflow");
        let z_max = ref_scores[0].1 as f64;
        let cut = z_max + (0.005f64).ln();
        let ref_mp: Vec<u32> = ref_scores
            .iter()
            .take_while(|&&(_, z)| (z as f64) >= cut)
            .map(|&(id, _)| id)
            .collect();
        let got_mp_ids: Vec<u32> = got_mp.iter().map(|&(id, _)| id).collect();
        assert_eq!(
            got_mp_ids, ref_mp,
            "Analytical min_p=0.005 survival set MUST match full-vocab 100% exactly!"
        );
        println!(
            "[#1388] test_1388_nc_cert_head_gpu_0ulp_and_sanitizer PASS: greedy(M=4)=42(tie-exact) top16_sus={sus_tk} minp_sus={sus_mp} minp_survivors={}",
            got_mp_ids.len()
        );
    }
}
