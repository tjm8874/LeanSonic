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

use crate::dense_quant_nvfp4::NcLinearPtr;

// CUDA source injected by thin Blueprint adapter (`#1555`).

pub(crate) const NC_CH_VOCAB: usize = NC_CERT_HEAD_VOCAB_1388_SSOT;
pub(crate) const NC_CH_DIM: usize = NC_CERT_HEAD_DIM_1388_SSOT;
pub(crate) const NC_CH_VTILES16: usize = NC_CERT_HEAD_VTILES16_1388_SSOT;
pub(crate) const NC_CH_N64: usize = NC_CERT_HEAD_N64_1388_SSOT;
pub(crate) const NC_CH_NB16: usize = NC_CERT_HEAD_NB16_1388_SSOT;
pub const NC_CH_MAX_M: usize = NC_CERT_HEAD_MAX_M_1388_SSOT;
pub(crate) const NC_CH_MAX_SUSPECTS: usize = NC_CERT_HEAD_MAX_SUSPECTS_1388_SSOT;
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

    pub fn try_new_with_cuda(
        ctx: &Arc<CudaContextHandle>,
        output_ptr: NcLinearPtr,
        gamma_hint: Option<&[f32]>,
        is_offloaded: bool,
        cuda_src: &str,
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

        let src = cuda_src;
        let ptx = compile_cuda_to_ptx_nvrtc(src, "compute_120a")?;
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
