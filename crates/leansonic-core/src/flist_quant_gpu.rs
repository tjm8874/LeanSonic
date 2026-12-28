//! Issue #381: CUDA GPU Accelerator for `leansonic quantize-flist` (`--device auto|cuda|cpu`).
//!
//! Executes `FWHT-128` + Open-Start Weyl 16-bit Trellis Beam Viterbi (`beam = 4..=32`) +
//! 2-Step Coordinate Descent (CD) scale polish on NVIDIA CUDA GPUs with **bit-exact**
//! `CPU == GPU` output (`row_scales`, `shifts`, `codes`, and identical `SHA-256`).
//!
//! Zero external crates; uses `crate::cuda_ffi` + `kernels/flist_quant_sm120.cu`.

use std::cell::RefCell;
use std::ffi::c_void;
use std::sync::Arc;

use crate::cuda_ffi::{
    check_cu, compile_cuda_to_ptx_nvrtc, CUfunction, CUmodule, CudaContextHandle, DeviceBuf,
};
use crate::flist_quant::{
    flist_group128_bytes, pack_shifts_2bit, FlistGroupHessian, FLIST_BLOCK, FLIST_MAX_HALF_BPW,
    FLIST_MIN_HALF_BPW,
};

const FLIST_QUANT_KERNEL_SRC: &str = include_str!("../../../kernels/flist_quant_sm120.cu");

/// Dynamic shared memory bytes for `flist_quant_trellis_group128_wide`:
/// - `beam <= 64` (`max_next <= 1024`): `42,752 B` (`2 CTAs/SM` inside Blackwell `99 KiB`!)
/// - `beam <= 128` (`max_next <= 2048`): `82,688 B` (`1 CTA/SM` inside Blackwell `99 KiB`).
const WIDE_TRELLIS_SMEM_64_BYTES: u32 = crate::generated_spec::WIDE_TRELLIS_SMEM_64_BYTES_1615_SSOT;
const WIDE_TRELLIS_SMEM_128_BYTES: u32 =
    crate::generated_spec::WIDE_TRELLIS_SMEM_128_BYTES_1615_SSOT;

/// Quantized matrix output produced identically by CPU or CUDA GPU.
pub struct FlistMatrixQuantOut {
    pub row_scales: Vec<f32>,
    pub shifts_packed: Vec<u8>,
    pub codes: Vec<u8>,
    pub mse: f64,
    pub energy: f64,
}

struct GpuScratch {
    cap_rows: usize,
    cap_groups: usize,
    cap_code_words: usize,
    cap_n_groups: usize,
    d_bf16: DeviceBuf,
    d_fwht: DeviceBuf,
    d_gmax: DeviceBuf,
    d_energy: DeviceBuf,
    d_eff_scales: DeviceBuf,
    d_inv_effs: DeviceBuf,
    d_shifts: DeviceBuf,
    d_codes: DeviceBuf,
    d_g_num: DeviceBuf,
    d_g_den: DeviceBuf,
    d_g_mse: DeviceBuf,
    d_r_num: DeviceBuf,
    d_r_den: DeviceBuf,
    d_r_mse: DeviceBuf,
    d_h_diag: Option<DeviceBuf>,
    d_ldlq_f: Option<DeviceBuf>,
}

impl GpuScratch {
    fn alloc(
        ctx: &Arc<CudaContextHandle>,
        rows: usize,
        total_groups: usize,
        code_words: usize,
    ) -> Result<Self, String> {
        Ok(Self {
            cap_rows: rows,
            cap_groups: total_groups,
            cap_code_words: code_words,
            cap_n_groups: 0,
            d_bf16: DeviceBuf::alloc_uninit(ctx, total_groups * FLIST_BLOCK * 2)?,
            d_fwht: DeviceBuf::alloc_uninit(ctx, total_groups * FLIST_BLOCK * 4)?,
            d_gmax: DeviceBuf::alloc_uninit(ctx, total_groups * 4)?,
            d_energy: DeviceBuf::alloc_uninit(ctx, rows * 8)?,
            d_eff_scales: DeviceBuf::alloc_uninit(ctx, total_groups * 4)?,
            d_inv_effs: DeviceBuf::alloc_uninit(ctx, total_groups * 4)?,
            d_shifts: DeviceBuf::alloc_uninit(ctx, total_groups * 4)?,
            d_codes: DeviceBuf::alloc_uninit(ctx, code_words * 4)?,
            d_g_num: DeviceBuf::alloc_uninit(ctx, total_groups * 8)?,
            d_g_den: DeviceBuf::alloc_uninit(ctx, total_groups * 8)?,
            d_g_mse: DeviceBuf::alloc_uninit(ctx, total_groups * 8)?,
            d_r_num: DeviceBuf::alloc_uninit(ctx, rows * 8)?,
            d_r_den: DeviceBuf::alloc_uninit(ctx, rows * 8)?,
            d_r_mse: DeviceBuf::alloc_uninit(ctx, rows * 8)?,
            d_h_diag: None,
            d_ldlq_f: None,
        })
    }

    fn ensure_hessian(
        &mut self,
        ctx: &Arc<CudaContextHandle>,
        n_groups: usize,
    ) -> Result<(&DeviceBuf, &DeviceBuf), String> {
        if self.cap_n_groups < n_groups || self.d_h_diag.is_none() || self.d_ldlq_f.is_none() {
            self.d_h_diag = Some(DeviceBuf::alloc_uninit(ctx, n_groups * FLIST_BLOCK * 4)?);
            self.d_ldlq_f = Some(DeviceBuf::alloc_uninit(
                ctx,
                n_groups * FLIST_BLOCK * FLIST_BLOCK * 4,
            )?);
            self.cap_n_groups = n_groups;
        }
        Ok((
            self.d_h_diag.as_ref().unwrap(),
            self.d_ldlq_f.as_ref().unwrap(),
        ))
    }
}

/// Reusable CUDA GPU FLIST matrix quantizer (`0` per-expert allocations after warm-up).
pub struct FlistGpuQuantizer {
    ctx: Arc<CudaContextHandle>,
    _module: CUmodule,
    fn_fwht: CUfunction,
    fn_trellis: CUfunction,
    fn_trellis_wide: CUfunction,
    fn_cd_reduce: CUfunction,
    d_lut: DeviceBuf,
    scratch: RefCell<Option<GpuScratch>>,
}

impl FlistGpuQuantizer {
    /// Initializes a CUDA context on device 0 (honoring `CUDA_VISIBLE_DEVICES`), compiles/loads
    /// `flist_quant_sm120.cu`, and uploads the canonical 256-byte Gaussian INT8 LUT.
    pub fn try_new(lut: &[i8; 256]) -> Result<Self, String> {
        let ctx = CudaContextHandle::init(0)?;
        ctx.bind_current()?;

        // Prefer a precompiled cubin if present next to the binary or in `LEANSONIC_FLIST_QUANT_CUBIN`.
        let image: Vec<u8> = if let Ok(p) = std::env::var("LEANSONIC_FLIST_QUANT_CUBIN") {
            std::fs::read(&p).map_err(|e| format!("read {p}: {e}"))?
        } else {
            let expanded = crate::common_cuda::inline_common_cuda(FLIST_QUANT_KERNEL_SRC);
            compile_cuda_to_ptx_nvrtc(&expanded, "compute_120")
                .or_else(|_| compile_cuda_to_ptx_nvrtc(&expanded, "compute_86"))?
        };

        let mut module: CUmodule = core::ptr::null_mut();
        unsafe {
            check_cu(
                (ctx.api.cuModuleLoadData)(&mut module, image.as_ptr().cast()),
                "cuModuleLoadData(flist_quant)",
            )?;
        }
        let get_fn = |name: &str| -> Result<CUfunction, String> {
            let c = std::ffi::CString::new(name).unwrap();
            let mut h: CUfunction = core::ptr::null_mut();
            unsafe {
                check_cu(
                    (ctx.api.cuModuleGetFunction)(&mut h, module, c.as_ptr()),
                    name,
                )?;
            }
            Ok(h)
        };
        let fn_fwht = get_fn("flist_quant_fwht128_prep")?;
        let fn_trellis = get_fn("flist_quant_trellis_group128")?;
        let fn_trellis_wide = get_fn("flist_quant_trellis_group128_wide")?;
        let fn_cd_reduce = get_fn("flist_quant_cd_reduce_rows")?;

        // Configure >48 KiB dynamic shared memory carveout for wide-beam / Hessian-LDLQ-H kernel.
        unsafe {
            check_cu(
                (ctx.api.cuFuncSetAttribute)(
                    fn_trellis_wide,
                    8,
                    WIDE_TRELLIS_SMEM_128_BYTES as i32,
                ),
                "cuFuncSetAttribute(flist_quant_trellis_group128_wide, MAX_DYNAMIC_SHARED_SIZE)",
            )?;
            let _ = (ctx.api.cuFuncSetAttribute)(fn_trellis_wide, 9, 100);
        }

        let lut_bytes: &[u8] = unsafe { core::slice::from_raw_parts(lut.as_ptr().cast(), 256) };
        let d_lut = DeviceBuf::alloc_uninit(&ctx, 256)?;
        d_lut.copy_from_host_bytes_fenced(lut_bytes)?;

        Ok(Self {
            ctx,
            _module: module,
            fn_fwht,
            fn_trellis,
            fn_trellis_wide,
            fn_cd_reduce,
            d_lut,
            scratch: RefCell::new(None),
        })
    }

    pub fn device_name(&self) -> &str {
        &self.ctx.device_name
    }

    /// Quantizes an entire `[rows, cols]` BF16 matrix (`cols % 128 == 0`, `beam_width <= 32`)
    /// on the GPU with bit-exact `CPU == GPU` parity.
    pub fn quantize_bf16_matrix(
        &self,
        bf16_mat: &[u16],
        rows: usize,
        cols: usize,
        half_bpw: u8,
        beam_width: usize,
    ) -> Result<FlistMatrixQuantOut, String> {
        self.quantize_bf16_matrix_with_scale_mode(bf16_mat, rows, cols, half_bpw, beam_width, false)
    }

    pub fn quantize_bf16_matrix_with_scale_mode(
        &self,
        bf16_mat: &[u16],
        rows: usize,
        cols: usize,
        half_bpw: u8,
        beam_width: usize,
        u8_group_scales: bool,
    ) -> Result<FlistMatrixQuantOut, String> {
        self.quantize_bf16_matrix_ext(
            bf16_mat,
            rows,
            cols,
            half_bpw,
            beam_width,
            u8_group_scales,
            2,
            None,
        )
    }

    /// Extended GPU FLIST quantizer (#436) supporting wide beam (`beam_width <= 128`),
    /// configurable CD scale polish iterations (`cd_iters`), and optional per-expert
    /// Hessian-LDLQ-H (`hessian`). Bit-exact `CPU == GPU` across all modes.
    #[allow(clippy::too_many_arguments)]
    pub fn quantize_bf16_matrix_ext(
        &self,
        bf16_mat: &[u16],
        rows: usize,
        cols: usize,
        half_bpw: u8,
        beam_width: usize,
        u8_group_scales: bool,
        cd_iters: usize,
        hessian: Option<&FlistGroupHessian>,
    ) -> Result<FlistMatrixQuantOut, String> {
        if rows == 0 || cols == 0 || !cols.is_multiple_of(FLIST_BLOCK) {
            return Err(format!("invalid FLIST matrix shape [{rows}, {cols}]"));
        }
        if bf16_mat.len() != rows * cols {
            return Err(format!(
                "bf16_mat len {} != rows*cols {}",
                bf16_mat.len(),
                rows * cols
            ));
        }
        if !(FLIST_MIN_HALF_BPW..=FLIST_MAX_HALF_BPW).contains(&half_bpw) {
            return Err(format!(
                "half_bpw {half_bpw} out of range {FLIST_MIN_HALF_BPW}..={FLIST_MAX_HALF_BPW}"
            ));
        }
        let n_groups = cols / FLIST_BLOCK;
        if let Some(h) = hessian {
            if h.n_groups != n_groups {
                return Err(format!(
                    "hessian n_groups {} != matrix n_groups {n_groups}",
                    h.n_groups
                ));
            }
        }
        let total_groups = rows * n_groups;
        let grp_bytes = flist_group128_bytes(half_bpw);
        let grp_words = grp_bytes / 4;
        let code_words = total_groups * grp_words;
        let k_max = (half_bpw - half_bpw / 2) as usize;
        let use_wide = beam_width > 32 || hessian.is_some();
        let max_w = if use_wide {
            2048usize >> k_max
        } else {
            512usize >> k_max
        };
        let w = beam_width
            .clamp(4, if use_wide { 128 } else { 32 })
            .min(max_w);

        self.ctx.bind_current()?;
        let mut guard = self.scratch.borrow_mut();
        let need_alloc = match guard.as_ref() {
            Some(s) => {
                s.cap_rows < rows || s.cap_groups < total_groups || s.cap_code_words < code_words
            }
            None => true,
        };
        if need_alloc {
            *guard = Some(GpuScratch::alloc(
                &self.ctx,
                rows,
                total_groups,
                code_words,
            )?);
        }
        let sc = guard.as_mut().unwrap();
        let (p_h_diag_val, p_ldlq_f_val): (u64, u64) = if let Some(h) = hessian {
            let (d_hd, d_lf) = sc.ensure_hessian(&self.ctx, n_groups)?;
            let hd_bytes: &[u8] = unsafe {
                core::slice::from_raw_parts(h.h_diag.as_ptr().cast(), h.h_diag.len() * 4)
            };
            let lf_bytes: &[u8] = unsafe {
                core::slice::from_raw_parts(h.ldlq_f.as_ptr().cast(), h.ldlq_f.len() * 4)
            };
            d_hd.copy_from_host_bytes_fenced(hd_bytes)?;
            d_lf.copy_from_host_bytes_fenced(lf_bytes)?;
            (d_hd.ptr, d_lf.ptr)
        } else {
            (0u64, 0u64)
        };
        let sc = &*sc;
        let stream = self.ctx.compute_stream;

        // 1. Upload BF16 matrix -> Kernel 1 (FWHT-128 + per-group amax + row energy)
        let bf16_bytes: &[u8] =
            unsafe { core::slice::from_raw_parts(bf16_mat.as_ptr().cast(), bf16_mat.len() * 2) };
        sc.d_bf16.copy_from_host_bytes_fenced(bf16_bytes)?;

        let mut p_bf16 = sc.d_bf16.ptr;
        let mut p_rows = rows as i32;
        let mut p_ng = if u8_group_scales {
            -(n_groups as i32)
        } else {
            n_groups as i32
        };
        let mut p_fwht = sc.d_fwht.ptr;
        let mut p_gmax = sc.d_gmax.ptr;
        let mut p_energy = sc.d_energy.ptr;
        let mut args1: [*mut c_void; 6] = [
            (&mut p_bf16 as *mut u64).cast(),
            (&mut p_rows as *mut i32).cast(),
            (&mut p_ng as *mut i32).cast(),
            (&mut p_fwht as *mut u64).cast(),
            (&mut p_gmax as *mut u64).cast(),
            (&mut p_energy as *mut u64).cast(),
        ];
        unsafe {
            check_cu(
                (self.ctx.api.cuLaunchKernel)(
                    self.fn_fwht,
                    rows as u32,
                    1,
                    1,
                    32,
                    1,
                    1,
                    0,
                    stream,
                    args1.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "launch flist_quant_fwht128_prep",
            )?;
        }
        self.ctx.sync_compute()?;

        // Read per-group amax & row energy -> compute exact IEEE-754 initial row_scale & shifts
        let mut h_gmax = vec![0.0f32; total_groups];
        let mut h_energy = vec![0.0f64; rows];
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoH_v2)(
                    h_gmax.as_mut_ptr().cast(),
                    sc.d_gmax.ptr,
                    total_groups * 4,
                ),
                "DtoH(gmax)",
            )?;
            check_cu(
                (self.ctx.api.cuMemcpyDtoH_v2)(
                    h_energy.as_mut_ptr().cast(),
                    sc.d_energy.ptr,
                    rows * 8,
                ),
                "DtoH(energy)",
            )?;
        }
        let total_energy: f64 = h_energy.iter().sum();

        let mut row_scales = vec![0.0f32; rows];
        let mut h_shifts_u32 = vec![0u32; total_groups];
        let mut h_eff_scales = vec![0.0f32; total_groups];
        let mut h_inv_effs = vec![0.0f32; total_groups];
        let shift_bytes_per_row = if u8_group_scales {
            n_groups
        } else {
            n_groups.div_ceil(4)
        };
        let mut shifts_packed = Vec::with_capacity(rows * shift_bytes_per_row);
        let mut row_shifts_u8 = vec![0u8; n_groups];

        let lut = crate::flist_quant::build_flist_gauss_i8_lut();
        let lut_rms =
            (lut.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / 256.0).sqrt() as f32;

        for r in 0..rows {
            let g_slice = &h_gmax[r * n_groups..(r + 1) * n_groups];
            if u8_group_scales {
                let mut g_rms = vec![0.0f32; n_groups];
                let mut row_max_rms = 0.0f32;
                for g in 0..n_groups {
                    let rms = (g_slice[g].max(0.0) as f64).sqrt() as f32;
                    g_rms[g] = rms;
                    if rms > row_max_rms {
                        row_max_rms = rms;
                    }
                }
                let rsc = if row_max_rms > 1e-12 {
                    row_max_rms / (lut_rms * 255.0)
                } else {
                    1e-10
                };
                row_scales[r] = rsc;
                for g in 0..n_groups {
                    let ratio = if row_max_rms > 1e-20 {
                        255.0 * (g_rms[g] / row_max_rms)
                    } else {
                        1.0
                    };
                    let q_g = (ratio.round() as i32).clamp(1, 255) as u8;
                    row_shifts_u8[g] = q_g;
                    let gid = r * n_groups + g;
                    h_shifts_u32[gid] = q_g as u32;
                    let eff = rsc * (q_g as f32);
                    h_eff_scales[gid] = eff;
                    h_inv_effs[gid] = if eff > 1e-20 { 1.0f32 / eff } else { 0.0f32 };
                }
            } else {
                let row_amax = g_slice.iter().copied().fold(0.0f32, f32::max);
                let rsc = if row_amax > 1e-12 {
                    row_amax / (127.0 * 8.0)
                } else {
                    1e-8
                };
                row_scales[r] = rsc;
                for g in 0..n_groups {
                    let ratio = if rsc > 1e-20 {
                        g_slice[g] / (127.0 * rsc)
                    } else {
                        0.0
                    };
                    let sh: u8 = if ratio <= 1.0 {
                        0
                    } else if ratio <= 2.0 {
                        1
                    } else if ratio <= 4.0 {
                        2
                    } else {
                        3
                    };
                    row_shifts_u8[g] = sh;
                    let gid = r * n_groups + g;
                    h_shifts_u32[gid] = 1u32 << sh;
                    let eff = rsc * ((1u32 << sh) as f32);
                    h_eff_scales[gid] = eff;
                    h_inv_effs[gid] = if eff > 1e-20 { 1.0f32 / eff } else { 0.0f32 };
                }
                shifts_packed.extend_from_slice(&pack_shifts_2bit(&row_shifts_u8));
            }
        }

        let shifts_bytes: &[u8] =
            unsafe { core::slice::from_raw_parts(h_shifts_u32.as_ptr().cast(), total_groups * 4) };
        sc.d_shifts.copy_from_host_bytes_fenced(shifts_bytes)?;

        // Helper to launch Trellis + CD Row Reduction
        type CdRowStats = (Vec<f64>, Vec<f64>, Vec<f64>);
        let launch_pass = |eff: &[f32], inv: &[f32]| -> Result<CdRowStats, String> {
            let eff_b: &[u8] =
                unsafe { core::slice::from_raw_parts(eff.as_ptr().cast(), total_groups * 4) };
            let inv_b: &[u8] =
                unsafe { core::slice::from_raw_parts(inv.as_ptr().cast(), total_groups * 4) };
            sc.d_eff_scales.copy_from_host_bytes_fenced(eff_b)?;
            sc.d_inv_effs.copy_from_host_bytes_fenced(inv_b)?;

            let mut p_fw = sc.d_fwht.ptr;
            let mut p_eff = sc.d_eff_scales.ptr;
            let mut p_inv = sc.d_inv_effs.ptr;
            let mut p_sh = sc.d_shifts.ptr;
            let mut p_lut = self.d_lut.ptr;
            let mut p_tg = total_groups as i32;
            let mut p_hb = half_bpw as i32;
            let mut p_bw = w as i32;
            let mut p_codes = sc.d_codes.ptr;
            let mut p_gn = sc.d_g_num.ptr;
            let mut p_gd = sc.d_g_den.ptr;
            let mut p_gm = sc.d_g_mse.ptr;
            if use_wide {
                let mut p_hd = p_h_diag_val;
                let mut p_lf = p_ldlq_f_val;
                let mut p_ng_w = n_groups as i32;
                let mut args2_w: [*mut c_void; 15] = [
                    (&mut p_fw as *mut u64).cast(),
                    (&mut p_eff as *mut u64).cast(),
                    (&mut p_inv as *mut u64).cast(),
                    (&mut p_sh as *mut u64).cast(),
                    (&mut p_lut as *mut u64).cast(),
                    (&mut p_hd as *mut u64).cast(),
                    (&mut p_lf as *mut u64).cast(),
                    (&mut p_tg as *mut i32).cast(),
                    (&mut p_ng_w as *mut i32).cast(),
                    (&mut p_hb as *mut i32).cast(),
                    (&mut p_bw as *mut i32).cast(),
                    (&mut p_codes as *mut u64).cast(),
                    (&mut p_gn as *mut u64).cast(),
                    (&mut p_gd as *mut u64).cast(),
                    (&mut p_gm as *mut u64).cast(),
                ];
                let wide_smem = if w <= 64 && (w << k_max) <= 1024 {
                    WIDE_TRELLIS_SMEM_64_BYTES
                } else {
                    WIDE_TRELLIS_SMEM_128_BYTES
                };
                unsafe {
                    check_cu(
                        (self.ctx.api.cuLaunchKernel)(
                            self.fn_trellis_wide,
                            total_groups as u32,
                            1,
                            1,
                            256,
                            1,
                            1,
                            wide_smem,
                            stream,
                            args2_w.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "launch flist_quant_trellis_group128_wide",
                    )?;
                }
            } else {
                let mut args2: [*mut c_void; 12] = [
                    (&mut p_fw as *mut u64).cast(),
                    (&mut p_eff as *mut u64).cast(),
                    (&mut p_inv as *mut u64).cast(),
                    (&mut p_sh as *mut u64).cast(),
                    (&mut p_lut as *mut u64).cast(),
                    (&mut p_tg as *mut i32).cast(),
                    (&mut p_hb as *mut i32).cast(),
                    (&mut p_bw as *mut i32).cast(),
                    (&mut p_codes as *mut u64).cast(),
                    (&mut p_gn as *mut u64).cast(),
                    (&mut p_gd as *mut u64).cast(),
                    (&mut p_gm as *mut u64).cast(),
                ];
                unsafe {
                    check_cu(
                        (self.ctx.api.cuLaunchKernel)(
                            self.fn_trellis,
                            total_groups as u32,
                            1,
                            1,
                            128,
                            1,
                            1,
                            0,
                            stream,
                            args2.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "launch flist_quant_trellis_group128",
                    )?;
                }
            }

            let mut p_r = rows as i32;
            let mut p_ng2 = n_groups as i32;
            let mut p_rn = sc.d_r_num.ptr;
            let mut p_rd = sc.d_r_den.ptr;
            let mut p_rm = sc.d_r_mse.ptr;
            let mut args3: [*mut c_void; 8] = [
                (&mut p_gn as *mut u64).cast(),
                (&mut p_gd as *mut u64).cast(),
                (&mut p_gm as *mut u64).cast(),
                (&mut p_r as *mut i32).cast(),
                (&mut p_ng2 as *mut i32).cast(),
                (&mut p_rn as *mut u64).cast(),
                (&mut p_rd as *mut u64).cast(),
                (&mut p_rm as *mut u64).cast(),
            ];
            unsafe {
                check_cu(
                    (self.ctx.api.cuLaunchKernel)(
                        self.fn_cd_reduce,
                        (rows as u32).div_ceil(256),
                        1,
                        1,
                        256,
                        1,
                        1,
                        0,
                        stream,
                        args3.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "launch flist_quant_cd_reduce_rows",
                )?;
            }
            self.ctx.sync_compute()?;

            let mut h_rn = vec![0.0f64; rows];
            let mut h_rd = vec![0.0f64; rows];
            let mut h_rm = vec![0.0f64; rows];
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyDtoH_v2)(
                        h_rn.as_mut_ptr().cast(),
                        sc.d_r_num.ptr,
                        rows * 8,
                    ),
                    "DtoH(r_num)",
                )?;
                check_cu(
                    (self.ctx.api.cuMemcpyDtoH_v2)(
                        h_rd.as_mut_ptr().cast(),
                        sc.d_r_den.ptr,
                        rows * 8,
                    ),
                    "DtoH(r_den)",
                )?;
                check_cu(
                    (self.ctx.api.cuMemcpyDtoH_v2)(
                        h_rm.as_mut_ptr().cast(),
                        sc.d_r_mse.ptr,
                        rows * 8,
                    ),
                    "DtoH(r_mse)",
                )?;
            }
            Ok((h_rn, h_rd, h_rm))
        };

        // Pass 0: initial trellis encode, followed by `cd_iters` Coordinate Descent scale updates.
        // For `cd_iters == 2` this matches the original 2-step CD bit-for-bit.
        let (mut cur_rn, mut cur_rd, mut cur_rm) = launch_pass(&h_eff_scales, &h_inv_effs)?;
        if cd_iters == 0 && u8_group_scales {
            for r in 0..rows {
                for (g, sh_slot) in row_shifts_u8.iter_mut().enumerate().take(n_groups) {
                    *sh_slot = h_shifts_u32[r * n_groups + g] as u8;
                }
                shifts_packed.extend_from_slice(&row_shifts_u8);
            }
        }
        for cd_step in 0..cd_iters {
            let is_last = cd_step + 1 == cd_iters;
            if u8_group_scales {
                let mut h_gn = vec![0.0f64; total_groups];
                let mut h_gd = vec![0.0f64; total_groups];
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoH_v2)(
                            h_gn.as_mut_ptr().cast(),
                            sc.d_g_num.ptr,
                            total_groups * 8,
                        ),
                        "DtoH(g_num)",
                    )?;
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoH_v2)(
                            h_gd.as_mut_ptr().cast(),
                            sc.d_g_den.ptr,
                            total_groups * 8,
                        ),
                        "DtoH(g_den)",
                    )?;
                }
                let mut eff_opt = vec![0.0f64; n_groups];
                for (r, rsc_slot) in row_scales.iter_mut().enumerate().take(rows) {
                    let mut max_eff = 0.0f64;
                    for (g, eff_slot) in eff_opt.iter_mut().enumerate().take(n_groups) {
                        let gid = r * n_groups + g;
                        let mult = h_shifts_u32[gid] as f64;
                        let e_g = if h_gd[gid] > 1e-20 && h_gn[gid] > 0.0 {
                            (h_gn[gid] / h_gd[gid]) * mult
                        } else {
                            (*rsc_slot as f64) * mult
                        };
                        *eff_slot = e_g;
                        if e_g > max_eff {
                            max_eff = e_g;
                        }
                    }
                    if max_eff > 1e-20 {
                        let rsc = (max_eff / 255.0) as f32;
                        *rsc_slot = rsc;
                        let rsc_d = rsc as f64;
                        for (g, &e_g) in eff_opt.iter().enumerate().take(n_groups) {
                            let gid = r * n_groups + g;
                            let q_g = ((e_g / rsc_d).round() as i32).clamp(1, 255) as u32;
                            h_shifts_u32[gid] = q_g;
                            row_shifts_u8[g] = q_g as u8;
                            let eff = rsc * (q_g as f32);
                            h_eff_scales[gid] = eff;
                            h_inv_effs[gid] = if eff > 1e-20 { 1.0f32 / eff } else { 0.0f32 };
                        }
                    } else {
                        for (g, sh_slot) in row_shifts_u8.iter_mut().enumerate().take(n_groups) {
                            *sh_slot = h_shifts_u32[r * n_groups + g] as u8;
                        }
                    }
                    if is_last {
                        shifts_packed.extend_from_slice(&row_shifts_u8);
                    }
                }
                if !is_last {
                    let shifts_bytes2: &[u8] = unsafe {
                        core::slice::from_raw_parts(h_shifts_u32.as_ptr().cast(), total_groups * 4)
                    };
                    sc.d_shifts.copy_from_host_bytes_fenced(shifts_bytes2)?;
                }
            } else {
                for r in 0..rows {
                    if cur_rd[r] > 1e-20 && cur_rn[r] > 0.0 {
                        row_scales[r] = (cur_rn[r] / cur_rd[r]) as f32;
                    }
                    if !is_last {
                        let rsc = row_scales[r];
                        for g in 0..n_groups {
                            let gid = r * n_groups + g;
                            let eff = rsc * (h_shifts_u32[gid] as f32);
                            h_eff_scales[gid] = eff;
                            h_inv_effs[gid] = if eff > 1e-20 { 1.0f32 / eff } else { 0.0f32 };
                        }
                    }
                }
            }
            if !is_last {
                let (rn, rd, rm) = launch_pass(&h_eff_scales, &h_inv_effs)?;
                cur_rn = rn;
                cur_rd = rd;
                cur_rm = rm;
            }
        }
        let total_mse: f64 = cur_rm.iter().sum();

        let mut codes = vec![0u8; code_words * 4];
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoH_v2)(
                    codes.as_mut_ptr().cast(),
                    sc.d_codes.ptr,
                    code_words * 4,
                ),
                "DtoH(codes)",
            )?;
        }

        Ok(FlistMatrixQuantOut {
            row_scales,
            shifts_packed,
            codes,
            mse: total_mse,
            energy: total_energy,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flist_quant::{build_flist_gauss_i8_lut, quantize_bf16_row_flist, Sha256};

    #[test]
    #[ignore = "requires a CUDA GPU; run under compute-sanitizer --tool memcheck --padding 65536"]
    fn flist_quant_gpu_matches_cpu_bit_exact_sha256() {
        let lut = build_flist_gauss_i8_lut();
        let gpu = FlistGpuQuantizer::try_new(&lut).expect("init GPU FLIST quantizer");

        // Deterministic synthetic BF16 weights (`32` rows × `640` cols = `5` groups/row)
        let rows = 32usize;
        let cols = 640usize;
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut bf16 = Vec::with_capacity(rows * cols);
        for _ in 0..(rows * cols) {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u = ((state >> 32) as f32) / (u32::MAX as f32) - 0.5f32;
            let v = u * 0.25f32;
            bf16.push((v.to_bits() >> 16) as u16);
        }

        for half_bpw in [4u8, 5, 6, 7, 8] {
            for beam in [4usize, 8, 16] {
                let gpu_out = gpu
                    .quantize_bf16_matrix(&bf16, rows, cols, half_bpw, beam)
                    .expect("GPU quantize");

                let mut cpu_scales = Vec::with_capacity(rows);
                let mut cpu_shifts = Vec::new();
                let mut cpu_codes = Vec::new();
                for r in 0..rows {
                    let row = &bf16[r * cols..(r + 1) * cols];
                    let (rsc, sh, pk, _, _) = quantize_bf16_row_flist(row, half_bpw, beam, &lut);
                    cpu_scales.push(rsc);
                    cpu_shifts.extend_from_slice(&pack_shifts_2bit(&sh));
                    cpu_codes.extend_from_slice(&pk);
                }

                assert_eq!(
                    gpu_out.shifts_packed, cpu_shifts,
                    "shifts mismatch at half_bpw={half_bpw}, beam={beam}"
                );
                assert_eq!(
                    gpu_out.codes, cpu_codes,
                    "codes mismatch at half_bpw={half_bpw}, beam={beam}"
                );
                for (r, (&gs, &cs)) in gpu_out.row_scales.iter().zip(cpu_scales.iter()).enumerate()
                {
                    assert_eq!(
                        gs.to_bits(),
                        cs.to_bits(),
                        "row_scale bit mismatch at row={r}, half_bpw={half_bpw}, beam={beam}"
                    );
                }

                let mut h_cpu = Sha256::new();
                h_cpu.update(&cpu_codes);
                h_cpu.update(&cpu_shifts);
                let mut h_gpu = Sha256::new();
                h_gpu.update(&gpu_out.codes);
                h_gpu.update(&gpu_out.shifts_packed);
                assert_eq!(
                    h_cpu.finalize_hex(),
                    h_gpu.finalize_hex(),
                    "SHA-256 mismatch at half_bpw={half_bpw}, beam={beam}"
                );
            }
        }
    }

    #[test]
    #[ignore = "requires a CUDA GPU; run under compute-sanitizer --tool memcheck --padding 65536"]
    fn flist_quant_gpu_wide_beam_cd4_and_hessian_matches_cpu_bit_exact() {
        use crate::flist_quant::quantize_bf16_row_flist_u8_ext;

        let lut = build_flist_gauss_i8_lut();
        let gpu = FlistGpuQuantizer::try_new(&lut).expect("init GPU FLIST quantizer");

        let rows = 8usize;
        let cols = 256usize;
        let mut state = 0x517C_C1B7_2722_0A95u64;
        let mut bf16 = Vec::with_capacity(rows * cols);
        for _ in 0..(rows * cols) {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u = ((state >> 32) as f32) / (u32::MAX as f32) - 0.5f32;
            bf16.push(((u * 0.25f32).to_bits() >> 16) as u16);
        }

        // Build a synthetic Per-Expert Hessian from 32 calibration samples
        let n_samples = 32usize;
        let mut x = Vec::with_capacity(n_samples * cols);
        for s in 0..n_samples {
            for c in 0..cols {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                let u = ((state >> 32) as f32) / (u32::MAX as f32) - 0.5f32;
                let amp = if c < 32 { 3.5 } else { 0.6 };
                x.push(u * amp + 0.1 * ((s + c) as f32 * 0.13).sin());
            }
        }
        let hess = FlistGroupHessian::from_activations_f32(&x, n_samples, cols, 0.01, 16)
            .expect("synthetic Hessian");

        for (beam, cd_iters, use_h) in [(64usize, 4usize, false), (64usize, 4usize, true)] {
            let h_opt = if use_h { Some(&hess) } else { None };
            let gpu_out = gpu
                .quantize_bf16_matrix_ext(&bf16, rows, cols, 7, beam, true, cd_iters, h_opt)
                .expect("GPU wide/hessian quantize");

            let mut cpu_scales = Vec::with_capacity(rows);
            let mut cpu_shifts = Vec::new();
            let mut cpu_codes = Vec::new();
            for r in 0..rows {
                let row = &bf16[r * cols..(r + 1) * cols];
                let (rsc, sh, pk, _, _) =
                    quantize_bf16_row_flist_u8_ext(row, 7, beam, cd_iters, h_opt, &lut);
                cpu_scales.push(rsc);
                cpu_shifts.extend_from_slice(&sh);
                cpu_codes.extend_from_slice(&pk);
            }

            assert_eq!(
                gpu_out.shifts_packed, cpu_shifts,
                "u8 shifts mismatch (beam={beam}, cd={cd_iters}, hess={use_h})"
            );
            assert_eq!(
                gpu_out.codes, cpu_codes,
                "codes mismatch (beam={beam}, cd={cd_iters}, hess={use_h})"
            );
            for (r, (&gs, &cs)) in gpu_out.row_scales.iter().zip(cpu_scales.iter()).enumerate() {
                assert_eq!(
                    gs.to_bits(),
                    cs.to_bits(),
                    "row_scale bit mismatch at row={r} (beam={beam}, cd={cd_iters}, hess={use_h})"
                );
            }
        }
    }
}
