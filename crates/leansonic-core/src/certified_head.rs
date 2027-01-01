//! Clean-Room Certified Proxy Greedy LM Head (`Issue #315`).
//!
//! Implements a 4-stage `NVFP4` (`mxf4nvf4` Tensor Core) + outward-rounded Cauchy-Schwarz
//! certified greedy LM head for both `Inkling-2-Mini` (`Planar Q8_64`, `softcap = 30.0`)
//! and `Qwen3.8-Flash-Next` (`Q4_32` and `Q8_32`, direct logit cutoff).
//!
//! Attribution: Inspired by the mathematical `CERT_HEAD` concept in Frankengine
//! (`Alexintosh/Frankengine`, Apache-2.0 License). All formal proofs
//! (`spec/LeanSonic/Proofs/CertifiedHead.lean`), CUDA/PTX kernels
//! (`kernels/include/certified_head_sm120.cuh`), and Rust runtime logic are
//! clean-room originals. See `CREDITS.md`.

use core::ffi::{c_uint, c_void};
use std::ffi::CString;
use std::sync::Arc;

#[inline]
pub(crate) fn f32_slice_bytes(xs: &[f32]) -> &[u8] {
    unsafe { core::slice::from_raw_parts(xs.as_ptr().cast::<u8>(), core::mem::size_of_val(xs)) }
}

use crate::cuda_ffi::{
    check_cu, CUdeviceptr, CUfunction, CUlaunchAttribute, CUlaunchConfig, CUmodule, CUstream,
    CudaContextHandle, DeviceBuf,
};
use crate::generated_spec::{CERT_HEAD_MAX_SUSPECT_ROWS, CERT_HEAD_TILE_M};

const CERT_HEAD_CUDA_SRC: &str = include_str!("../../../kernels/include/certified_head_sm120.cuh");

/// Maximum token batch `M` supported by the static Graph-safe Certified Head workspace.
pub const CERT_HEAD_MAX_M: usize = CERT_HEAD_TILE_M;

/// Maximum lossless `0-ULP` certified Top-`K` shortlist cutoff matching Lean 4
/// `ConfigSchema.lean` (`speculative.sampling_top_k`, `domain := .natRange 1 64`, `#837`).
pub const SAMPLING_TOP_K_MIN: usize = crate::generated_spec::SAMPLING_TOP_K_MIN_1615_SSOT;
pub const SAMPLING_TOP_K_MAX: usize = crate::generated_spec::SAMPLING_TOP_K_MAX_1615_SSOT;
pub const SAMPLING_TOP_K_DEFAULT: usize = crate::generated_spec::SAMPLING_TOP_K_DEFAULT_1615_SSOT;

/// Fail-closed parser for `--top-k` / `LEANSONIC_TOP_K` matching Lean 4 `ConfigSchema.lean`
/// (`speculative.sampling_top_k`: integer in `1..=64`, `#837`).
pub fn parse_sampling_top_k(raw: &str) -> Result<usize, String> {
    let trimmed = raw.trim();
    let k = trimmed.parse::<usize>().map_err(|_| {
        format!(
            "invalid --top-k / LEANSONIC_TOP_K `{raw}` (expected integer in {SAMPLING_TOP_K_MIN}..={SAMPLING_TOP_K_MAX})"
        )
    })?;
    if !(SAMPLING_TOP_K_MIN..=SAMPLING_TOP_K_MAX).contains(&k) {
        return Err(format!(
            "out-of-range --top-k / LEANSONIC_TOP_K `{k}` (expected integer in {SAMPLING_TOP_K_MIN}..={SAMPLING_TOP_K_MAX})"
        ));
    }
    Ok(k)
}

/// Resolves `LEANSONIC_TOP_K` with fail-closed validation (`None`/empty -> `Ok(64)`,
/// out-of-range or non-integer -> `Err`, `#837`).
pub fn resolve_sampling_top_k_value(raw: Option<&str>) -> Result<usize, String> {
    match raw {
        None => Ok(SAMPLING_TOP_K_DEFAULT),
        Some(v) if v.trim().is_empty() => Ok(SAMPLING_TOP_K_DEFAULT),
        Some(v) => parse_sampling_top_k(v),
    }
}

/// Resolves `LEANSONIC_TOP_K` from the process environment (`#837`).
pub fn resolve_sampling_top_k_from_env() -> Result<usize, String> {
    let env_val = std::env::var("LEANSONIC_TOP_K").ok();
    resolve_sampling_top_k_value(env_val.as_deref())
}

/// Weight & activation layout selector matching `kernels/include/certified_head_sm120.cuh`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum CertHeadMode {
    /// `Inkling-2-Mini` Planar `Q8_64` weights + `(x_q8_64, x_sc64)` activations (`softcap = 30.0`).
    Ink2PlanarQ8 = 0,
    /// `Qwen3.8` Group-32 `Q4` affine weights + `FP32` activations.
    Qwen38Q4 = 1,
    /// `Qwen3.8` Group-32 symmetric `Q8` weights + `FP32` activations.
    Qwen38Q8 = 2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CertHeadPolicy {
    Off,
    Auto,
    Tiered,
    ForceAllM,
}

impl CertHeadPolicy {
    pub fn from_env() -> Self {
        match std::env::var("LEANSONIC_CERT_HEAD")
            .ok()
            .as_deref()
            .map(str::trim)
        {
            Some("0" | "off" | "OFF" | "false" | "FALSE") => Self::Off,
            Some("tiered" | "TIERED") => Self::Tiered,
            Some("1" | "on" | "ON" | "true" | "TRUE" | "force" | "force_m1") => Self::ForceAllM,
            _ => Self::Auto,
        }
    }
}

/// Inlines `include/certified_head_sm120.cuh` and `kernels/include/common/*` for runtime NVRTC (`#499`, `#1527`).
pub fn inline_cuda(source: &str) -> String {
    let body = CERT_HEAD_CUDA_SRC.replace("#pragma once", "");
    let replaced = source.replace("#include \"include/certified_head_sm120.cuh\"", &body);
    crate::common_cuda::inline_common_cuda(&replaced)
}

/// Computes exact IEEE-754 power-of-two channel equilibration factors `(d_j, d_j^{-1})`
/// (`d_j = 2^{e_j}`, `e_j in [-6, 6]`, `d_j * d_j^{-1} == 1.0` bit-for-bit) from an optional
/// RMSNorm/HyperConn channel magnitude hint so outlier channels never inflate `||x||_2`.
pub fn build_pow2_channel_scales(gamma_hint: Option<&[f32]>, cols: usize) -> (Vec<f32>, Vec<f32>) {
    let Some(g) = gamma_hint.filter(|s| s.len() == cols) else {
        return (vec![1.0f32; cols], vec![1.0f32; cols]);
    };
    let mut sq_sum = 0.0f64;
    let mut valid = 0usize;
    for &v in g {
        if v.is_finite() && v != 0.0 {
            let a = (v as f64).abs();
            sq_sum += a * a;
            valid += 1;
        }
    }
    if valid == 0 || sq_sum <= 0.0 {
        return (vec![1.0f32; cols], vec![1.0f32; cols]);
    }
    let rms = (sq_sum / (valid as f64)).sqrt();
    let mut d = Vec::with_capacity(cols);
    let mut inv_d = Vec::with_capacity(cols);
    for &v in g {
        let exp = if v.is_finite() && v != 0.0 {
            let ratio = ((v as f64).abs() / rms).clamp(1.0 / 64.0, 64.0);
            (ratio.log2().round() as i32).clamp(-6, 6)
        } else {
            0
        };
        let scale = f32::from_bits(((127 + exp) as u32) << 23);
        let inv_scale = f32::from_bits(((127 - exp) as u32) << 23);
        debug_assert_eq!((scale * inv_scale).to_bits(), 1.0f32.to_bits());
        d.push(scale);
        inv_d.push(inv_scale);
    }
    (d, inv_d)
}

#[derive(Clone, Copy)]
pub struct CertifiedHeadFns {
    pub calibrate: CUfunction,
    pub prep_act: CUfunction,
    pub proxy_scan: CUfunction,
    pub seed_cutoff: CUfunction,
    pub prune_ballot: CUfunction,
    pub exact_verify: CUfunction,
}

impl CertifiedHeadFns {
    /// Resolves the 6 `cert_head_*` entry points; returns `None` if an older external cubin
    /// does not export them so legacy cubins degrade gracefully to the exact dense LM head.
    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn try_load(ctx: &CudaContextHandle, module: CUmodule) -> Option<Self> {
        let get = |name: &str| -> Option<CUfunction> {
            let cstr = CString::new(name).ok()?;
            let mut func: CUfunction = core::ptr::null_mut();
            let rc = unsafe { (ctx.api.cuModuleGetFunction)(&mut func, module, cstr.as_ptr()) };
            (rc == 0 && !func.is_null()).then_some(func)
        };
        Some(Self {
            calibrate: get("cert_head_calibrate_nvfp4")?,
            prep_act: get("cert_head_prep_act_nvfp4")?,
            proxy_scan: get("cert_head_proxy_scan_mxf4")?,
            seed_cutoff: get("cert_head_seed_cutoff")?,
            prune_ballot: get("cert_head_prune_ballot")?,
            exact_verify: get("cert_head_exact_verify")?,
        })
    }
}

pub struct CertifiedHeadGpu {
    fns: CertifiedHeadFns,
    mode: CertHeadMode,
    pub(crate) policy: CertHeadPolicy,
    vocab: usize,
    vocab_stride: usize,
    cols: usize,
    max_m: usize,
    softcap: f32,
    pub d_chan_scale: DeviceBuf,
    pub d_inv_chan_scale: DeviceBuf,
    pub d_proxy_w: DeviceBuf,
    pub d_proxy_sc: DeviceBuf,
    pub d_row_scale: DeviceBuf,
    pub d_bounds: DeviceBuf,
    pub d_x_codes: DeviceBuf,
    pub d_x_sc: DeviceBuf,
    pub d_x_gs: DeviceBuf,
    pub d_nu_delta: DeviceBuf,
    pub d_hat_d: DeviceBuf,
    pub d_proxy_best: DeviceBuf,
    pub d_seed_base: DeviceBuf,
    pub d_tau: DeviceBuf,
    pub d_final_best: DeviceBuf,
    pub d_suspect_rows: DeviceBuf,
    pub d_suspect_count: DeviceBuf,
    pub d_retired_ctas: DeviceBuf,
}

impl CertifiedHeadGpu {
    /// Estimates total VRAM required by the calibrated `NVFP4` proxy + `M = 16` scratch buffers.
    pub fn required_vram_bytes(vocab: usize, cols: usize, max_m: usize) -> usize {
        let v_tiles16 = vocab.div_ceil(16);
        let vocab_stride = v_tiles16 * 16;
        let n64 = cols / 64;
        let nb16 = cols / 16;
        let proxy_w_bytes = v_tiles16 * n64 * 32 * 16;
        let proxy_sc_bytes = v_tiles16 * n64 * 16 * 4;
        let row_meta_bytes = vocab * 4 + vocab * 8 + cols * 8;
        let scratch_bytes = max_m * (2 * nb16 * 8 + n64 * 8 + 4 + 8 + vocab_stride * 4 + 32)
            + max_m * CERT_HEAD_MAX_SUSPECT_ROWS * 4;
        proxy_w_bytes + proxy_sc_bytes + row_meta_bytes + scratch_bytes
    }

    #[allow(clippy::too_many_arguments, clippy::not_unsafe_ptr_arg_deref)]
    pub fn try_new(
        ctx: &Arc<CudaContextHandle>,
        module: CUmodule,
        mode: CertHeadMode,
        w_ptr: CUdeviceptr,
        w_sc_ptr: CUdeviceptr,
        w_bi_ptr: CUdeviceptr,
        gamma_hint: Option<&[f32]>,
        vocab: usize,
        cols: usize,
        max_m: usize,
        softcap: f32,
        spilled_expert_layers: usize,
        extra_vram_reserve_bytes: usize,
    ) -> Result<Option<Self>, String> {
        let policy = CertHeadPolicy::from_env();
        if policy == CertHeadPolicy::Off {
            return Ok(None);
        }
        if cols == 0
            || !cols.is_multiple_of(64)
            || cols > 2560
            || vocab == 0
            || max_m == 0
            || max_m > CERT_HEAD_MAX_M
        {
            return Ok(None);
        }
        // Constrained-VRAM Protection Policy (`Issue #315` & `#329`): never allocate extra proxy
        // weights when target MoE layers are spilled to PCIe (unless `ForceAllM` or `Tiered`, where
        // `Tiered` replaces the `467 MiB` GDDR7 exact table with a `257 MiB` proxy, saving `-210 MiB`!).
        if spilled_expert_layers > 0
            && !matches!(policy, CertHeadPolicy::ForceAllM | CertHeadPolicy::Tiered)
        {
            if std::env::var("LEANSONIC_CERT_HEAD_DEBUG").as_deref() == Ok("1") {
                eprintln!(
                    "[CertHead] Skipped NVFP4 proxy (spilled_expert_layers = {spilled_expert_layers} > 0)"
                );
            }
            return Ok(None);
        }
        let Some(fns) = CertifiedHeadFns::try_load(ctx, module) else {
            return Ok(None);
        };

        let needed = Self::required_vram_bytes(vocab, cols, max_m);
        let safety_margin = match policy {
            CertHeadPolicy::Tiered => 32 << 20,
            CertHeadPolicy::ForceAllM => 96 << 20,
            CertHeadPolicy::Auto | CertHeadPolicy::Off => extra_vram_reserve_bytes,
        };
        if let Ok((free_vram, _)) = ctx.mem_info() {
            if free_vram < needed.saturating_add(safety_margin) {
                if std::env::var("LEANSONIC_CERT_HEAD_DEBUG").as_deref() == Ok("1") {
                    eprintln!(
                        "[CertHead] Skipped NVFP4 proxy ({:.1} MiB needed + {:.1} MiB reserve > {:.1} MiB free VRAM)",
                        (needed as f64) / (1024.0 * 1024.0),
                        (safety_margin as f64) / (1024.0 * 1024.0),
                        (free_vram as f64) / (1024.0 * 1024.0),
                    );
                }
                return Ok(None);
            }
        }

        let (chan_sc, inv_chan_sc) = build_pow2_channel_scales(gamma_hint, cols);
        let d_chan_scale = DeviceBuf::from_host_bytes(ctx, f32_slice_bytes(&chan_sc))?;
        let d_inv_chan_scale = DeviceBuf::from_host_bytes(ctx, f32_slice_bytes(&inv_chan_sc))?;

        let v_tiles16 = vocab.div_ceil(16);
        let vocab_stride = v_tiles16 * 16;
        let n64 = cols / 64;
        let nb16 = cols / 16;

        let d_proxy_w = DeviceBuf::alloc_zeroed(ctx, v_tiles16 * n64 * 32 * 16)?;
        let d_proxy_sc = DeviceBuf::alloc_zeroed(ctx, v_tiles16 * n64 * 16 * 4)?;
        let d_row_scale = DeviceBuf::alloc_zeroed(ctx, vocab * 4)?;
        let d_bounds = DeviceBuf::alloc_zeroed(ctx, vocab * 8)?;

        let d_x_codes = DeviceBuf::alloc_zeroed(ctx, max_m * 2 * nb16 * 8)?;
        let d_x_sc = DeviceBuf::alloc_zeroed(ctx, max_m * n64 * 8)?;
        let d_x_gs = DeviceBuf::alloc_zeroed(ctx, max_m * 4)?;
        let d_nu_delta = DeviceBuf::alloc_zeroed(ctx, max_m * 8)?;
        let d_hat_d = DeviceBuf::alloc_zeroed(ctx, max_m * vocab_stride * 4)?;
        let d_proxy_best = DeviceBuf::alloc_zeroed(ctx, max_m * 8)?;
        let d_seed_base = DeviceBuf::alloc_zeroed(ctx, max_m * 4)?;
        let d_tau = DeviceBuf::alloc_zeroed(ctx, max_m * 4)?;
        let d_final_best = DeviceBuf::alloc_zeroed(ctx, max_m * 8)?;
        let d_suspect_rows = DeviceBuf::alloc_zeroed(ctx, max_m * CERT_HEAD_MAX_SUSPECT_ROWS * 4)?;
        let d_suspect_count = DeviceBuf::alloc_zeroed(ctx, max_m * 4)?;
        let d_retired_ctas = DeviceBuf::alloc_zeroed(ctx, max_m * 4)?;

        let out = Self {
            fns,
            mode,
            policy,
            vocab,
            vocab_stride,
            cols,
            max_m,
            softcap,
            d_chan_scale,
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
        };
        out.calibrate(ctx, w_ptr, w_sc_ptr, w_bi_ptr, 0)?;
        if std::env::var("LEANSONIC_CERT_HEAD_DEBUG").as_deref() == Ok("1") {
            eprintln!(
                "[CertHead] Calibrated NVFP4 proxy ({mode:?}, V={vocab}, D={cols}, {:.1} MiB)",
                (needed as f64) / (1024.0 * 1024.0),
            );
        }
        Ok(Some(out))
    }

    pub fn calibrate(
        &self,
        ctx: &CudaContextHandle,
        mut w_ptr: CUdeviceptr,
        mut w_sc_ptr: CUdeviceptr,
        mut w_bi_ptr: CUdeviceptr,
        mut fault_mode: i32,
    ) -> Result<(), String> {
        let mut mode_i = self.mode as i32;
        let mut cs_p = self.d_chan_scale.ptr;
        let mut pw_p = self.d_proxy_w.ptr;
        let mut psc_p = self.d_proxy_sc.ptr;
        let mut rs_p = self.d_row_scale.ptr;
        let mut bd_p = self.d_bounds.ptr;
        let mut voc_i = self.vocab as i32;
        let mut col_i = self.cols as i32;
        let mut args: [*mut c_void; 12] = [
            (&mut mode_i as *mut _) as *mut c_void,
            (&mut w_ptr as *mut _) as *mut c_void,
            (&mut w_sc_ptr as *mut _) as *mut c_void,
            (&mut w_bi_ptr as *mut _) as *mut c_void,
            (&mut cs_p as *mut _) as *mut c_void,
            (&mut pw_p as *mut _) as *mut c_void,
            (&mut psc_p as *mut _) as *mut c_void,
            (&mut rs_p as *mut _) as *mut c_void,
            (&mut bd_p as *mut _) as *mut c_void,
            (&mut voc_i as *mut _) as *mut c_void,
            (&mut col_i as *mut _) as *mut c_void,
            (&mut fault_mode as *mut _) as *mut c_void,
        ];
        let v_tiles16 = self.vocab.div_ceil(16) as u32;
        Self::launch_raw(
            ctx,
            ctx.compute_stream,
            false,
            self.fns.calibrate,
            (v_tiles16, 1),
            256,
            &mut args,
            "cert_head_calibrate_nvfp4",
        )?;
        ctx.sync_compute()
    }

    #[inline]
    pub fn policy(&self) -> CertHeadPolicy {
        self.policy
    }

    #[inline]
    pub fn set_policy(&mut self, policy: CertHeadPolicy) {
        self.policy = policy;
    }

    #[inline]
    pub fn max_m(&self) -> usize {
        self.max_m
    }

    #[inline]
    pub fn vocab_stride(&self) -> usize {
        self.vocab_stride
    }

    #[inline]
    pub fn hat_d_ptr(&self) -> CUdeviceptr {
        self.d_hat_d.ptr
    }

    #[inline]
    pub fn should_dispatch(&self, m: usize) -> bool {
        if m == 0 || m > self.max_m {
            return false;
        }
        match self.policy {
            CertHeadPolicy::Off => false,
            CertHeadPolicy::ForceAllM | CertHeadPolicy::Tiered => true,
            CertHeadPolicy::Auto => match self.mode {
                // `Q8` heads (`454–636 MiB`) cut DRAM bytes by `~1.85x` even at `M = 1` Solo,
                // and `3.5x–6.5x` at `M = 2..16` Verify!
                CertHeadMode::Ink2PlanarQ8 | CertHeadMode::Qwen38Q8 => true,
                // `Qwen3.8 Q4` (`397 MiB`) already runs `q38_q4_gemv_2560_r2` at `~1.14 TB/s`
                // for `M = 1`, while `M >= 2` Speculative Verify accelerates by `1.6x–6.1x`!
                CertHeadMode::Qwen38Q4 => m >= 2,
            },
        }
    }

    #[inline]
    pub fn should_dispatch_chunked_1709(&self, m: usize) -> bool {
        m > 0 && self.should_dispatch(m.min(self.max_m))
    }

    /// Issue `#1711`: Runs Stage 0 (`prep_act`) + Stage 1 (`proxy_scan_mxf4`) ONLY over `1..=max_m`
    /// Planar `Q8_64` rows, writing pre-softcap `NVFP4` (`mxf4nvf4`) proxy logits directly into
    /// `self.d_hat_d` (`[m_rows, self.vocab_stride]`). Allows `DFlash-2` on `16 GB` GPUs to share
    /// `CertHead`'s proxy weights + output buffer with `-253.4 MiB` GDDR7 saved.
    #[allow(clippy::too_many_arguments, clippy::not_unsafe_ptr_arg_deref)]
    pub fn enqueue_proxy_logits_q8_64(
        &self,
        ctx: &CudaContextHandle,
        stream: CUstream,
        pdl: bool,
        mut x_ptr: CUdeviceptr,
        mut x_sc_ptr: CUdeviceptr,
        m_rows: usize,
    ) -> Result<CUdeviceptr, String> {
        if m_rows == 0 || m_rows > self.max_m {
            return Err(format!(
                "CertifiedHeadGpu::enqueue_proxy_logits_q8_64: invalid m_rows={m_rows} (max {})",
                self.max_m
            ));
        }
        let m_u32 = m_rows as u32;
        let mut m_i32 = m_rows as i32;
        let mut act_mode_i: i32 = if self.mode == CertHeadMode::Ink2PlanarQ8 {
            0
        } else {
            1
        };
        let mut voc_i = self.vocab as i32;
        let mut vstride_i = self.vocab_stride as i32;
        let mut col_i = self.cols as i32;
        let mut fault_mode: i32 = 0;

        let mut ics_p = self.d_inv_chan_scale.ptr;
        let mut xc_p = self.d_x_codes.ptr;
        let mut xsc_p = self.d_x_sc.ptr;
        let mut xgs_p = self.d_x_gs.ptr;
        let mut nd_p = self.d_nu_delta.ptr;
        let mut pb_p = self.d_proxy_best.ptr;
        let mut scnt_p = self.d_suspect_count.ptr;
        let mut ret_p = self.d_retired_ctas.ptr;

        let mut a0: [*mut c_void; 14] = [
            (&mut act_mode_i as *mut _) as *mut c_void,
            (&mut x_ptr as *mut _) as *mut c_void,
            (&mut x_sc_ptr as *mut _) as *mut c_void,
            (&mut ics_p as *mut _) as *mut c_void,
            (&mut xc_p as *mut _) as *mut c_void,
            (&mut xsc_p as *mut _) as *mut c_void,
            (&mut xgs_p as *mut _) as *mut c_void,
            (&mut nd_p as *mut _) as *mut c_void,
            (&mut pb_p as *mut _) as *mut c_void,
            (&mut scnt_p as *mut _) as *mut c_void,
            (&mut ret_p as *mut _) as *mut c_void,
            (&mut m_i32 as *mut _) as *mut c_void,
            (&mut col_i as *mut _) as *mut c_void,
            (&mut fault_mode as *mut _) as *mut c_void,
        ];
        Self::launch_raw(
            ctx,
            stream,
            pdl,
            self.fns.prep_act,
            (m_u32, 1),
            256,
            &mut a0,
            "cert_head_prep_act_nvfp4",
        )?;

        let mut pw_p = self.d_proxy_w.ptr;
        let mut psc_p = self.d_proxy_sc.ptr;
        let mut rs_p = self.d_row_scale.ptr;
        let mut hd_p = self.d_hat_d.ptr;
        let v_tiles16 = self.vocab.div_ceil(16);
        let scan_grid_x = v_tiles16.div_ceil(8) as u32;
        let mut a1: [*mut c_void; 13] = [
            (&mut pw_p as *mut _) as *mut c_void,
            (&mut psc_p as *mut _) as *mut c_void,
            (&mut rs_p as *mut _) as *mut c_void,
            (&mut xc_p as *mut _) as *mut c_void,
            (&mut xsc_p as *mut _) as *mut c_void,
            (&mut xgs_p as *mut _) as *mut c_void,
            (&mut hd_p as *mut _) as *mut c_void,
            (&mut pb_p as *mut _) as *mut c_void,
            (&mut voc_i as *mut _) as *mut c_void,
            (&mut vstride_i as *mut _) as *mut c_void,
            (&mut col_i as *mut _) as *mut c_void,
            (&mut m_i32 as *mut _) as *mut c_void,
            (&mut fault_mode as *mut _) as *mut c_void,
        ];
        Self::launch_raw(
            ctx,
            stream,
            pdl,
            self.fns.proxy_scan,
            (scan_grid_x, 1),
            256,
            &mut a1,
            "cert_head_proxy_scan_mxf4",
        )?;
        Ok(self.d_hat_d.ptr)
    }

    #[allow(clippy::too_many_arguments, clippy::not_unsafe_ptr_arg_deref)]
    pub fn enqueue_greedy(
        &self,
        ctx: &CudaContextHandle,
        stream: CUstream,
        pdl: bool,
        w_ptr: CUdeviceptr,
        w_sc_ptr: CUdeviceptr,
        w_bi_ptr: CUdeviceptr,
        x_ptr: CUdeviceptr,
        x_sc_ptr: CUdeviceptr,
        m_rows: usize,
        out_tokens_ptr: CUdeviceptr,
        pos_ptr: CUdeviceptr,
        pos_delta: i32,
    ) -> Result<(), String> {
        self.enqueue_greedy_with_fault(
            ctx,
            stream,
            pdl,
            w_ptr,
            w_sc_ptr,
            w_bi_ptr,
            x_ptr,
            x_sc_ptr,
            m_rows,
            out_tokens_ptr,
            pos_ptr,
            pos_delta,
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
        mut w_sc_ptr: CUdeviceptr,
        mut w_bi_ptr: CUdeviceptr,
        mut x_ptr: CUdeviceptr,
        mut x_sc_ptr: CUdeviceptr,
        m_rows: usize,
        mut out_tokens_ptr: CUdeviceptr,
        mut pos_ptr: CUdeviceptr,
        mut pos_delta: i32,
        mut fault_mode: i32,
    ) -> Result<(), String> {
        if m_rows == 0 || m_rows > self.max_m {
            return Err(format!(
                "CertifiedHeadGpu::enqueue_greedy: invalid m_rows={m_rows} (max {})",
                self.max_m
            ));
        }
        let m_u32 = m_rows as u32;
        let mut m_i32 = m_rows as i32;
        let mut mode_i = self.mode as i32;
        let mut act_mode_i: i32 = if self.mode == CertHeadMode::Ink2PlanarQ8 {
            0
        } else {
            1
        };
        let mut voc_i = self.vocab as i32;
        let mut vstride_i = self.vocab_stride as i32;
        let mut col_i = self.cols as i32;
        let mut sc_f = self.softcap;

        let mut ics_p = self.d_inv_chan_scale.ptr;
        let mut xc_p = self.d_x_codes.ptr;
        let mut xsc_p = self.d_x_sc.ptr;
        let mut xgs_p = self.d_x_gs.ptr;
        let mut nd_p = self.d_nu_delta.ptr;
        let mut pb_p = self.d_proxy_best.ptr;
        let mut scnt_p = self.d_suspect_count.ptr;
        let mut ret_p = self.d_retired_ctas.ptr;

        // Stage 0: 2-term NVFP4 activation quantization + outward `(nu, delta)` + counter reset
        let mut a0: [*mut c_void; 14] = [
            (&mut act_mode_i as *mut _) as *mut c_void,
            (&mut x_ptr as *mut _) as *mut c_void,
            (&mut x_sc_ptr as *mut _) as *mut c_void,
            (&mut ics_p as *mut _) as *mut c_void,
            (&mut xc_p as *mut _) as *mut c_void,
            (&mut xsc_p as *mut _) as *mut c_void,
            (&mut xgs_p as *mut _) as *mut c_void,
            (&mut nd_p as *mut _) as *mut c_void,
            (&mut pb_p as *mut _) as *mut c_void,
            (&mut scnt_p as *mut _) as *mut c_void,
            (&mut ret_p as *mut _) as *mut c_void,
            (&mut m_i32 as *mut _) as *mut c_void,
            (&mut col_i as *mut _) as *mut c_void,
            (&mut fault_mode as *mut _) as *mut c_void,
        ];
        Self::launch_raw(
            ctx,
            stream,
            pdl,
            self.fns.prep_act,
            (m_u32, 1),
            256,
            &mut a0,
            "cert_head_prep_act_nvfp4",
        )?;

        // Stage 1: `mxf4nvf4.m16n8k64` Tensor Core proxy scan + CTA seed reduction
        let mut pw_p = self.d_proxy_w.ptr;
        let mut psc_p = self.d_proxy_sc.ptr;
        let mut rs_p = self.d_row_scale.ptr;
        let mut hd_p = self.d_hat_d.ptr;
        let v_tiles16 = self.vocab.div_ceil(16);
        let scan_grid_x = v_tiles16.div_ceil(8) as u32;
        let mut a1: [*mut c_void; 13] = [
            (&mut pw_p as *mut _) as *mut c_void,
            (&mut psc_p as *mut _) as *mut c_void,
            (&mut rs_p as *mut _) as *mut c_void,
            (&mut xc_p as *mut _) as *mut c_void,
            (&mut xsc_p as *mut _) as *mut c_void,
            (&mut xgs_p as *mut _) as *mut c_void,
            (&mut hd_p as *mut _) as *mut c_void,
            (&mut pb_p as *mut _) as *mut c_void,
            (&mut voc_i as *mut _) as *mut c_void,
            (&mut vstride_i as *mut _) as *mut c_void,
            (&mut col_i as *mut _) as *mut c_void,
            (&mut m_i32 as *mut _) as *mut c_void,
            (&mut fault_mode as *mut _) as *mut c_void,
        ];
        Self::launch_raw(
            ctx,
            stream,
            pdl,
            self.fns.proxy_scan,
            (scan_grid_x, 1),
            256,
            &mut a1,
            "cert_head_proxy_scan_mxf4",
        )?;

        // Stage 2: Exact seed evaluation + certified softcap cutoff `tau`
        let mut sb_p = self.d_seed_base.ptr;
        let mut tau_p = self.d_tau.ptr;
        let mut fb_p = self.d_final_best.ptr;
        let mut a2: [*mut c_void; 14] = [
            (&mut mode_i as *mut _) as *mut c_void,
            (&mut w_ptr as *mut _) as *mut c_void,
            (&mut w_sc_ptr as *mut _) as *mut c_void,
            (&mut w_bi_ptr as *mut _) as *mut c_void,
            (&mut x_ptr as *mut _) as *mut c_void,
            (&mut x_sc_ptr as *mut _) as *mut c_void,
            (&mut pb_p as *mut _) as *mut c_void,
            (&mut sb_p as *mut _) as *mut c_void,
            (&mut tau_p as *mut _) as *mut c_void,
            (&mut fb_p as *mut _) as *mut c_void,
            (&mut voc_i as *mut _) as *mut c_void,
            (&mut col_i as *mut _) as *mut c_void,
            (&mut sc_f as *mut _) as *mut c_void,
            (&mut fault_mode as *mut _) as *mut c_void,
        ];
        Self::launch_raw(
            ctx,
            stream,
            pdl,
            self.fns.seed_cutoff,
            (1, m_u32),
            256,
            &mut a2,
            "cert_head_seed_cutoff",
        )?;

        // Stage 3: Outward-rounded Cauchy-Schwarz ballot prune
        let mut bd_p = self.d_bounds.ptr;
        let mut srows_p = self.d_suspect_rows.ptr;
        let prune_grid_x = self.vocab.div_ceil(1024) as u32;
        let mut a3: [*mut c_void; 10] = [
            (&mut hd_p as *mut _) as *mut c_void,
            (&mut bd_p as *mut _) as *mut c_void,
            (&mut nd_p as *mut _) as *mut c_void,
            (&mut tau_p as *mut _) as *mut c_void,
            (&mut sb_p as *mut _) as *mut c_void,
            (&mut srows_p as *mut _) as *mut c_void,
            (&mut scnt_p as *mut _) as *mut c_void,
            (&mut voc_i as *mut _) as *mut c_void,
            (&mut vstride_i as *mut _) as *mut c_void,
            (&mut fault_mode as *mut _) as *mut c_void,
        ];
        Self::launch_raw(
            ctx,
            stream,
            pdl,
            self.fns.prune_ballot,
            (prune_grid_x, m_u32),
            256,
            &mut a3,
            "cert_head_prune_ballot",
        )?;

        // Stage 4: Exact suspect verification + Graph-safe overflow fallback
        let mut a4: [*mut c_void; 17] = [
            (&mut mode_i as *mut _) as *mut c_void,
            (&mut w_ptr as *mut _) as *mut c_void,
            (&mut w_sc_ptr as *mut _) as *mut c_void,
            (&mut w_bi_ptr as *mut _) as *mut c_void,
            (&mut x_ptr as *mut _) as *mut c_void,
            (&mut x_sc_ptr as *mut _) as *mut c_void,
            (&mut srows_p as *mut _) as *mut c_void,
            (&mut scnt_p as *mut _) as *mut c_void,
            (&mut fb_p as *mut _) as *mut c_void,
            (&mut ret_p as *mut _) as *mut c_void,
            (&mut out_tokens_ptr as *mut _) as *mut c_void,
            (&mut pos_ptr as *mut _) as *mut c_void,
            (&mut pos_delta as *mut _) as *mut c_void,
            (&mut voc_i as *mut _) as *mut c_void,
            (&mut col_i as *mut _) as *mut c_void,
            (&mut sc_f as *mut _) as *mut c_void,
            (&mut fault_mode as *mut _) as *mut c_void,
        ];
        Self::launch_raw(
            ctx,
            stream,
            pdl,
            self.fns.exact_verify,
            (64, m_u32),
            256,
            &mut a4,
            "cert_head_exact_verify",
        )
    }

    pub fn read_last_suspect_counts(
        &self,
        ctx: &CudaContextHandle,
        m_rows: usize,
    ) -> Result<Vec<i32>, String> {
        ctx.sync_compute()?;
        let mut out = vec![0i32; m_rows];
        unsafe {
            check_cu(
                (ctx.api.cuMemcpyDtoH_v2)(
                    out.as_mut_ptr().cast(),
                    self.d_suspect_count.ptr,
                    m_rows * 4,
                ),
                "DtoH(cert_head suspect_count)",
            )?;
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_raw(
        ctx: &CudaContextHandle,
        stream: CUstream,
        pdl: bool,
        func: CUfunction,
        grid: (u32, u32),
        block: u32,
        params: &mut [*mut c_void],
        op_name: &str,
    ) -> Result<(), String> {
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
                return unsafe {
                    check_cu(
                        launch_ex(&cfg, func, params.as_mut_ptr(), core::ptr::null_mut()),
                        op_name,
                    )
                };
            }
        }
        unsafe {
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    func,
                    grid.0 as c_uint,
                    grid.1 as c_uint,
                    1,
                    block as c_uint,
                    1,
                    1,
                    0,
                    stream as _,
                    params.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                op_name,
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn host_ord_u32(f: f32) -> u32 {
        let mut u = f.to_bits();
        if (u & 0x7FFF_FFFF) == 0 {
            u = 0;
        }
        if (u & 0x8000_0000) != 0 {
            !u
        } else {
            u ^ 0x8000_0000
        }
    }

    fn host_pack_lex(score: f32, id: usize) -> u64 {
        if score.is_nan() {
            return 0;
        }
        ((host_ord_u32(score) as u64) << 32) | ((u32::MAX - (id as u32)) as u64)
    }

    #[test]
    fn pow2_channel_scales_are_exact_reciprocals() {
        let mut gamma = vec![1.0f32; 128];
        gamma[0] = 37.5; // outlier channel
        gamma[1] = 0.03; // tiny channel
        gamma[2] = -12.0;
        let (d, inv) = build_pow2_channel_scales(Some(&gamma), 128);
        for j in 0..128 {
            assert!(d[j] > 0.0 && inv[j] > 0.0);
            assert_eq!((d[j] * inv[j]).to_bits(), 1.0f32.to_bits());
            assert_eq!(d[j].to_bits() & 0x007F_FFFF, 0, "mantissa must be zero");
            assert_eq!(inv[j].to_bits() & 0x007F_FFFF, 0, "mantissa must be zero");
        }
        assert!(d[0] > d[1]);
    }

    #[test]
    fn lex_key_preserves_signed_zero_and_lowest_id_ties() {
        let vals = [
            f32::NEG_INFINITY,
            -1.0e30,
            -30.0,
            -1.0e-6,
            -0.0,
            0.0,
            1.0e-6,
            30.0,
            1.0e30,
            f32::INFINITY,
        ];
        for i in 0..vals.len() {
            for j in 0..vals.len() {
                for id_a in [0usize, 7, 17, 248_319] {
                    for id_b in [0usize, 7, 17, 248_319] {
                        if id_a == id_b {
                            continue;
                        }
                        let a = vals[i];
                        let b = vals[j];
                        let want = (a > b) || (a == b && id_a < id_b);
                        let got = host_pack_lex(a, id_a) > host_pack_lex(b, id_b);
                        assert_eq!(got, want, "mismatch on ({a}, {id_a}) vs ({b}, {id_b})");
                    }
                }
            }
        }
        assert_eq!(host_pack_lex(-0.0, 5), host_pack_lex(0.0, 5));
        assert!(host_pack_lex(-0.0, 5) > host_pack_lex(0.0, 6));
    }

    const STANDALONE_TEST_CU: &str = r#"
typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;");
#endif
}

#include "include/certified_head_sm120.cuh"

extern "C" __global__ __launch_bounds__(256, 2) void cert_head_calibrate_nvfp4(
    int32_t mode, const void* w_ptr, const void* w_sc_ptr, const void* w_bi_ptr,
    const float* chan_scale, uint4* out_proxy_w_u128, uint32_t* out_proxy_sc_u32,
    float* out_row_scale, float2* out_bounds, int32_t vocab, int32_t cols, int32_t fault_mode) {
    pdl_wait();
    leansonic::cert_head::cert_head_calibrate_nvfp4_impl(
        mode, w_ptr, w_sc_ptr, w_bi_ptr, chan_scale,
        out_proxy_w_u128, out_proxy_sc_u32, out_row_scale, out_bounds, vocab, cols, fault_mode);
    pdl_trigger();
}
extern "C" __global__ __launch_bounds__(256, 2) void cert_head_prep_act_nvfp4(
    int32_t act_mode, const void* x_ptr, const void* x_sc_ptr, const float* inv_chan_scale,
    uint2* out_x_codes_u64, uint2* out_x_sc_u64, float* out_x_gs, float2* out_nu_delta,
    uint64_t* proxy_best_u64, int32_t* suspect_count, int32_t* retired_ctas,
    int32_t M, int32_t cols, int32_t fault_mode) {
    pdl_wait();
    leansonic::cert_head::cert_head_prep_act_nvfp4_impl(
        act_mode, x_ptr, x_sc_ptr, inv_chan_scale,
        out_x_codes_u64, out_x_sc_u64, out_x_gs, out_nu_delta,
        proxy_best_u64, suspect_count, retired_ctas, M, cols, fault_mode);
    pdl_trigger();
}
extern "C" __global__ __launch_bounds__(256, 5) void cert_head_proxy_scan_mxf4(
    const uint4* proxy_w_u128, const uint32_t* proxy_sc_u32, const float* row_scale,
    const uint2* x_codes_u64, const uint2* x_sc_u64, const float* x_gs,
    float* out_hat_d, uint64_t* proxy_best_u64,
    int32_t vocab, int32_t vocab_stride, int32_t cols, int32_t M, int32_t fault_mode) {
    pdl_wait();
    leansonic::cert_head::cert_head_proxy_scan_mxf4_impl(
        proxy_w_u128, proxy_sc_u32, row_scale,
        x_codes_u64, x_sc_u64, x_gs, out_hat_d, proxy_best_u64,
        vocab, vocab_stride, cols, M, fault_mode);
    pdl_trigger();
}
extern "C" __global__ __launch_bounds__(256, 2) void cert_head_seed_cutoff(
    int32_t mode, const void* w_ptr, const void* w_sc_ptr, const void* w_bi_ptr,
    const void* x_ptr, const void* x_sc_ptr, const uint64_t* proxy_best_u64,
    int32_t* out_seed_base, float* out_tau, uint64_t* out_final_best_u64,
    int32_t vocab, int32_t cols, float softcap, int32_t fault_mode) {
    pdl_wait();
    leansonic::cert_head::cert_head_seed_cutoff_impl(
        mode, w_ptr, w_sc_ptr, w_bi_ptr, x_ptr, x_sc_ptr,
        proxy_best_u64, out_seed_base, out_tau, out_final_best_u64, vocab, cols, softcap, fault_mode);
    pdl_trigger();
}
extern "C" __global__ __launch_bounds__(256, 6) void cert_head_prune_ballot(
    const float* hat_d_buf, const float2* bounds, const float2* nu_delta,
    const float* tau_buf, const int32_t* seed_base,
    int32_t* suspect_rows, int32_t* suspect_count,
    int32_t vocab, int32_t vocab_stride, int32_t fault_mode) {
    pdl_wait();
    leansonic::cert_head::cert_head_prune_ballot_impl(
        hat_d_buf, bounds, nu_delta, tau_buf, seed_base,
        suspect_rows, suspect_count, vocab, vocab_stride, fault_mode);
    pdl_trigger();
}
extern "C" __global__ __launch_bounds__(256, 2) void cert_head_exact_verify(
    int32_t mode, const void* w_ptr, const void* w_sc_ptr, const void* w_bi_ptr,
    const void* x_ptr, const void* x_sc_ptr, const int32_t* suspect_rows,
    const int32_t* suspect_count, uint64_t* final_best_u64, int32_t* retired_ctas,
    int32_t* out_tokens, int32_t* pos_ptr, int32_t pos_delta,
    int32_t vocab, int32_t cols, float softcap, int32_t fault_mode) {
    pdl_wait();
    leansonic::cert_head::cert_head_exact_verify_impl(
        mode, w_ptr, w_sc_ptr, w_bi_ptr, x_ptr, x_sc_ptr,
        suspect_rows, suspect_count, final_best_u64, retired_ctas,
        out_tokens, pos_ptr, pos_delta, vocab, cols, softcap, fault_mode);
    pdl_trigger();
}

extern "C" __global__ void ref_exact_argmax_only(
    int32_t mode, const void* w_ptr, const void* w_sc_ptr, const void* w_bi_ptr,
    const void* x_ptr, const void* x_sc_ptr, int32_t* out_tokens,
    int32_t vocab, int32_t cols, float softcap) {
    __shared__ leansonic::cert_head::ChExactActSmem sm_act;
    __shared__ uint64_t sm_best[8];
    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    leansonic::cert_head::ch_stage_exact_act(mode, x_ptr, x_sc_ptr, m, cols, sm_act, tid);
    __syncthreads();
    uint64_t wb = 0ULL;
    for (int32_t v = warp_id; v < vocab; v += 8) {
        float sc = leansonic::cert_head::ch_eval_exact_row_warp(
            mode, w_ptr, w_sc_ptr, w_bi_ptr, v, cols, softcap, sm_act, lane);
        uint64_t key = leansonic::cert_head::ch_pack_lex_key(sc, v);
        if (key > wb) wb = key;
    }
    if (lane == 0) sm_best[warp_id] = wb;
    __syncthreads();
    if (tid == 0) {
        uint64_t best = 0ULL;
        for (int w = 0; w < 8; ++w) {
            if (sm_best[w] > best) best = sm_best[w];
        }
        out_tokens[m] = leansonic::cert_head::ch_unpack_lex_id(best);
    }
}
"#;

    fn f32_to_bf16_bits(v: f32) -> u16 {
        let u = v.to_bits();
        let round_bias = 0x0000_7FFFu32 + ((u >> 16) & 1);
        (u.wrapping_add(round_bias) >> 16) as u16
    }

    fn lcg_next(state: &mut u64) -> u32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*state >> 32) as u32
    }

    fn compile_test_module(ctx: &Arc<CudaContextHandle>) -> Result<CUmodule, String> {
        let inlined = inline_cuda(STANDALONE_TEST_CU);
        let img = crate::cuda_ffi::compile_cuda_to_ptx_nvrtc(&inlined, "compute_120a")?;
        let mut m: CUmodule = core::ptr::null_mut();
        unsafe {
            check_cu(
                (ctx.api.cuModuleLoadData)(&mut m, img.as_ptr().cast()),
                "cuModuleLoadData(cert_head_test)",
            )?;
        }
        Ok(m)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_gpu_exact_ref(
        ctx: &Arc<CudaContextHandle>,
        module: CUmodule,
        mode: CertHeadMode,
        mut w_p: CUdeviceptr,
        mut sc_p: CUdeviceptr,
        mut bi_p: CUdeviceptr,
        mut x_p: CUdeviceptr,
        mut xsc_p: CUdeviceptr,
        vocab: usize,
        cols: usize,
        m_rows: usize,
        mut softcap: f32,
    ) -> Result<Vec<i32>, String> {
        let cstr = CString::new("ref_exact_argmax_only").unwrap();
        let mut f_ref: CUfunction = core::ptr::null_mut();
        unsafe {
            check_cu(
                (ctx.api.cuModuleGetFunction)(&mut f_ref, module, cstr.as_ptr()),
                "get ref_exact_argmax_only",
            )?;
        }
        let d_out = DeviceBuf::alloc_zeroed(ctx, m_rows * 4)?;
        let mut out_p = d_out.ptr;
        let mut mode_i = mode as i32;
        let mut voc_i = vocab as i32;
        let mut col_i = cols as i32;
        let mut args: [*mut c_void; 10] = [
            (&mut mode_i as *mut _) as *mut c_void,
            (&mut w_p as *mut _) as *mut c_void,
            (&mut sc_p as *mut _) as *mut c_void,
            (&mut bi_p as *mut _) as *mut c_void,
            (&mut x_p as *mut _) as *mut c_void,
            (&mut xsc_p as *mut _) as *mut c_void,
            (&mut out_p as *mut _) as *mut c_void,
            (&mut voc_i as *mut _) as *mut c_void,
            (&mut col_i as *mut _) as *mut c_void,
            (&mut softcap as *mut _) as *mut c_void,
        ];
        CertifiedHeadGpu::launch_raw(
            ctx,
            ctx.compute_stream,
            false,
            f_ref,
            (1, m_rows as u32),
            256,
            &mut args,
            "ref_exact_argmax_only",
        )?;
        ctx.sync_compute()?;
        let mut out = vec![0i32; m_rows];
        unsafe {
            check_cu(
                (ctx.api.cuMemcpyDtoH_v2)(out.as_mut_ptr().cast(), d_out.ptr, m_rows * 4),
                "DtoH(ref_out)",
            )?;
        }
        Ok(out)
    }

    #[test]
    fn gpu_cert_head_exact_0ulp_all_modes_ties_and_overflow() {
        let Ok(ctx) = CudaContextHandle::init(0) else {
            return;
        };
        let ctx = Arc::new(ctx);
        let module = compile_test_module(&ctx).expect("compile cert_head test module");
        let mut rng = 0x3150_BEEF_CAFE_0001u64;

        // 1. Mode 0: Inkling-2 Planar Q8_64 + softcap = 30.0 (odd vocab = 259, cols = 2304, M = 1, 5, 9, 16)
        {
            let vocab = 259usize;
            let cols = 2304usize;
            let n64 = cols / 64;
            let max_m = 16usize;
            let mut w_codes = vec![0u8; vocab * cols];
            let mut w_sc = vec![0.0f32; vocab * n64];
            for v in 0..vocab {
                for c in 0..cols {
                    w_codes[v * cols + c] = ((lcg_next(&mut rng) % 255) as i32 - 127) as i8 as u8;
                }
                for g in 0..n64 {
                    w_sc[v * n64 + g] = ((lcg_next(&mut rng) % 1000) as f32 + 20.0) * 1.0e-4;
                }
            }
            // Planted exact tie between row 13 and row 211 (boosted so they win token 0!):
            for c in 0..cols {
                w_codes[13 * cols + c] = 100i8 as u8;
                w_codes[211 * cols + c] = 100i8 as u8;
            }
            for g in 0..n64 {
                w_sc[13 * n64 + g] = 0.025;
                w_sc[211 * n64 + g] = 0.025;
            }
            // Planted 1-step winner on row 240 for token 1 (identical to 13 except +1 on c=0):
            w_codes.copy_within(13 * cols..14 * cols, 240 * cols);
            w_sc.copy_within(13 * n64..14 * n64, 240 * n64);
            w_codes[240 * cols] = 101i8 as u8;

            let mut x_codes = vec![0u8; max_m * cols];
            let mut x_sc = vec![0.0f32; max_m * n64];
            for m in 0..max_m {
                for c in 0..cols {
                    x_codes[m * cols + c] = if m == 0 {
                        // Moderate scale so softcap(dot) stays strictly unsaturated (~12.0), testing exact tie!
                        ((c % 7) as i8 - 2) as u8
                    } else if m == 1 {
                        if c == 0 {
                            50u8
                        } else {
                            ((c % 7) as i8 - 2) as u8
                        }
                    } else {
                        ((lcg_next(&mut rng) % 255) as i32 - 127) as i8 as u8
                    };
                }
                for g in 0..n64 {
                    x_sc[m * n64 + g] = if m <= 1 {
                        0.002
                    } else if m == 2 {
                        0.08 // tests extreme softcap saturation (`raw_dot > +40`)!
                    } else {
                        ((lcg_next(&mut rng) % 800) as f32 + 10.0) * 1.0e-4
                    };
                }
            }

            let mut gamma = vec![1.0f32; cols];
            gamma[0] = 28.0;
            gamma[1] = 0.04;

            let d_w = DeviceBuf::from_host_bytes(&ctx, &w_codes).unwrap();
            let d_wsc = DeviceBuf::from_host_bytes(&ctx, f32_slice_bytes(&w_sc)).unwrap();
            let d_x = DeviceBuf::from_host_bytes(&ctx, &x_codes).unwrap();
            let d_xsc = DeviceBuf::from_host_bytes(&ctx, f32_slice_bytes(&x_sc)).unwrap();

            let mut ch = CertifiedHeadGpu::try_new(
                &ctx,
                module,
                CertHeadMode::Ink2PlanarQ8,
                d_w.ptr,
                d_wsc.ptr,
                0,
                Some(&gamma),
                vocab,
                cols,
                max_m,
                30.0,
                0,
                0,
            )
            .unwrap()
            .expect("CertifiedHeadGpu allocated");
            ch.policy = CertHeadPolicy::ForceAllM;

            for &m in &[1usize, 5, 9, 16] {
                let want = run_gpu_exact_ref(
                    &ctx,
                    module,
                    CertHeadMode::Ink2PlanarQ8,
                    d_w.ptr,
                    d_wsc.ptr,
                    0,
                    d_x.ptr,
                    d_xsc.ptr,
                    vocab,
                    cols,
                    m,
                    30.0,
                )
                .unwrap();
                let d_out = DeviceBuf::alloc_zeroed(&ctx, m * 4).unwrap();
                let d_pos = DeviceBuf::alloc_zeroed(&ctx, 4).unwrap();
                ch.enqueue_greedy(
                    &ctx,
                    ctx.compute_stream,
                    true,
                    d_w.ptr,
                    d_wsc.ptr,
                    0,
                    d_x.ptr,
                    d_xsc.ptr,
                    m,
                    d_out.ptr,
                    d_pos.ptr,
                    m as i32,
                )
                .unwrap();
                ctx.sync_compute().unwrap();
                let mut got = vec![0i32; m];
                let mut got_pos = 0i32;
                unsafe {
                    check_cu(
                        (ctx.api.cuMemcpyDtoH_v2)(got.as_mut_ptr().cast(), d_out.ptr, m * 4),
                        "DtoH(got)",
                    )
                    .unwrap();
                    check_cu(
                        (ctx.api.cuMemcpyDtoH_v2)((&mut got_pos as *mut i32).cast(), d_pos.ptr, 4),
                        "DtoH(pos)",
                    )
                    .unwrap();
                }
                assert_eq!(got, want, "Ink2 Q8 mismatch at M={m}");
                assert_eq!(got_pos, m as i32);
                if m >= 2 {
                    assert_eq!(
                        got[0], 13,
                        "lowest-index tie-break must pick row 13 over 211"
                    );
                    assert_eq!(got[1], 240, "1-step near-tie must pick row 240 over 13");
                }

                // 3-Way Tiered `DEVICEMAP` (`#329`) `0-ULP` bitwise parity check:
                let h_w =
                    crate::cuda_ffi::PinnedHostBuf::alloc_uninit(&ctx, w_codes.len()).unwrap();
                let h_wsc =
                    crate::cuda_ffi::PinnedHostBuf::alloc_uninit(&ctx, w_sc.len() * 4).unwrap();
                unsafe {
                    core::ptr::copy_nonoverlapping(w_codes.as_ptr(), h_w.host_ptr, w_codes.len());
                    core::ptr::copy_nonoverlapping(
                        f32_slice_bytes(&w_sc).as_ptr(),
                        h_wsc.host_ptr,
                        w_sc.len() * 4,
                    );
                }
                let d_out_tiered = DeviceBuf::alloc_zeroed(&ctx, m * 4).unwrap();
                let d_pos_tiered = DeviceBuf::alloc_zeroed(&ctx, 4).unwrap();
                ch.enqueue_greedy(
                    &ctx,
                    ctx.compute_stream,
                    true,
                    h_w.dev_ptr,
                    h_wsc.dev_ptr,
                    0,
                    d_x.ptr,
                    d_xsc.ptr,
                    m,
                    d_out_tiered.ptr,
                    d_pos_tiered.ptr,
                    m as i32,
                )
                .unwrap();
                ctx.sync_compute().unwrap();
                let mut got_tiered = vec![0i32; m];
                unsafe {
                    check_cu(
                        (ctx.api.cuMemcpyDtoH_v2)(
                            got_tiered.as_mut_ptr().cast(),
                            d_out_tiered.ptr,
                            m * 4,
                        ),
                        "DtoH(got_tiered)",
                    )
                    .unwrap();
                }
                assert_eq!(
                    got_tiered, want,
                    "Ink2 Tiered DEVICEMAP mismatch vs Exact VRAM at M={m}"
                );
            }
        }

        // 2. Mode 1: Qwen3.8 Group-32 Q4 (affine cancellation + planted tie + near-tie, cols = 2560)
        {
            let vocab = 333usize;
            let cols = 2560usize;
            let n_groups = cols / 32;
            let max_m = 16usize;
            let mut w_bytes = vec![0u8; vocab * n_groups * 16];
            let mut sc_u16 = vec![0u16; vocab * n_groups];
            let mut bi_u16 = vec![0u16; vocab * n_groups];
            for b in &mut w_bytes {
                *b = (lcg_next(&mut rng) & 0xFF) as u8;
            }
            for v in 0..vocab {
                for g in 0..n_groups {
                    let sc = ((lcg_next(&mut rng) % 400) as f32 + 10.0) * 1.0e-4;
                    // Affine cancellation: bias opposes `7.5 * sc`!
                    let bi = -7.5 * sc + (((lcg_next(&mut rng) % 40) as f32 - 20.0) * 1.0e-4);
                    sc_u16[v * n_groups + g] = f32_to_bf16_bits(sc);
                    bi_u16[v * n_groups + g] = f32_to_bf16_bits(bi);
                }
            }
            // Planted exact tie between row 7 and row 280:
            let r7_w = w_bytes[7 * n_groups * 16..8 * n_groups * 16].to_vec();
            w_bytes[280 * n_groups * 16..281 * n_groups * 16].copy_from_slice(&r7_w);
            for g in 0..n_groups {
                sc_u16[7 * n_groups + g] = f32_to_bf16_bits(0.05);
                bi_u16[7 * n_groups + g] = f32_to_bf16_bits(0.10);
                sc_u16[280 * n_groups + g] = sc_u16[7 * n_groups + g];
                bi_u16[280 * n_groups + g] = bi_u16[7 * n_groups + g];
            }

            let mut x_f32 = vec![0.0f32; max_m * cols];
            for m in 0..max_m {
                for c in 0..cols {
                    let base = if m == 0 {
                        0.25 // makes rows 7 & 280 cleanly beat random zero-mean rows in exact tie!
                    } else {
                        ((lcg_next(&mut rng) % 2000) as f32 - 1000.0) * 1.0e-3
                    };
                    x_f32[m * cols + c] = if c % 64 == 0 { base * 16.0 } else { base };
                }
            }

            let sc_bytes: Vec<u8> = sc_u16.iter().flat_map(|u| u.to_le_bytes()).collect();
            let bi_bytes: Vec<u8> = bi_u16.iter().flat_map(|u| u.to_le_bytes()).collect();
            let d_w = DeviceBuf::from_host_bytes(&ctx, &w_bytes).unwrap();
            let d_sc = DeviceBuf::from_host_bytes(&ctx, &sc_bytes).unwrap();
            let d_bi = DeviceBuf::from_host_bytes(&ctx, &bi_bytes).unwrap();
            let d_x = DeviceBuf::from_host_bytes(&ctx, f32_slice_bytes(&x_f32)).unwrap();
            let mut gamma = vec![1.0f32; cols];
            for c in (0..cols).step_by(64) {
                gamma[c] = 16.0;
            }

            let mut ch = CertifiedHeadGpu::try_new(
                &ctx,
                module,
                CertHeadMode::Qwen38Q4,
                d_w.ptr,
                d_sc.ptr,
                d_bi.ptr,
                Some(&gamma),
                vocab,
                cols,
                max_m,
                0.0,
                0,
                0,
            )
            .unwrap()
            .expect("Qwen38Q4 CertifiedHeadGpu");
            ch.policy = CertHeadPolicy::ForceAllM;

            for &m in &[1usize, 2, 4, 8, 16] {
                let want = run_gpu_exact_ref(
                    &ctx,
                    module,
                    CertHeadMode::Qwen38Q4,
                    d_w.ptr,
                    d_sc.ptr,
                    d_bi.ptr,
                    d_x.ptr,
                    0,
                    vocab,
                    cols,
                    m,
                    0.0,
                )
                .unwrap();
                let d_out = DeviceBuf::alloc_zeroed(&ctx, m * 4).unwrap();
                ch.enqueue_greedy(
                    &ctx,
                    ctx.compute_stream,
                    true,
                    d_w.ptr,
                    d_sc.ptr,
                    d_bi.ptr,
                    d_x.ptr,
                    0,
                    m,
                    d_out.ptr,
                    0,
                    0,
                )
                .unwrap();
                ctx.sync_compute().unwrap();
                let mut got = vec![0i32; m];
                unsafe {
                    check_cu(
                        (ctx.api.cuMemcpyDtoH_v2)(got.as_mut_ptr().cast(), d_out.ptr, m * 4),
                        "DtoH(q4 got)",
                    )
                    .unwrap();
                }
                assert_eq!(got, want, "Qwen38 Q4 mismatch at M={m}");
                assert_eq!(got[0], 7, "Qwen38 Q4 tie-break must pick row 7 over 280");
            }
        }

        // 3. Mode 2: Qwen3.8 Q8_32 + Forced `> 16,384` Overflow Fallback inside a CUDA Graph!
        {
            let vocab = 18_003usize; // > CERT_HEAD_MAX_SUSPECT_ROWS (16,384) and non-multiple of 16!
            let cols = 64usize;
            let n_groups = cols / 32;
            let m = 3usize;
            let mut w_bytes = vec![0u8; vocab * cols];
            let mut sc_u16 = vec![0u16; vocab * n_groups];
            for b in &mut w_bytes {
                *b = ((lcg_next(&mut rng) % 255) as i32 - 127) as i8 as u8;
            }
            for s in &mut sc_u16 {
                *s = f32_to_bf16_bits(((lcg_next(&mut rng) % 500) as f32 + 5.0) * 1.0e-4);
            }
            let mut x_f32 = vec![0.0f32; m * cols];
            for v in &mut x_f32 {
                *v = ((lcg_next(&mut rng) % 2000) as f32 - 1000.0) * 1.0e-3;
            }
            let sc_bytes: Vec<u8> = sc_u16.iter().flat_map(|u| u.to_le_bytes()).collect();
            let d_w = DeviceBuf::from_host_bytes(&ctx, &w_bytes).unwrap();
            let d_sc = DeviceBuf::from_host_bytes(&ctx, &sc_bytes).unwrap();
            let d_x = DeviceBuf::from_host_bytes(&ctx, f32_slice_bytes(&x_f32)).unwrap();

            let mut ch = CertifiedHeadGpu::try_new(
                &ctx,
                module,
                CertHeadMode::Qwen38Q8,
                d_w.ptr,
                d_sc.ptr,
                0,
                None,
                vocab,
                cols,
                m,
                0.0,
                0,
                0,
            )
            .unwrap()
            .unwrap();
            ch.policy = CertHeadPolicy::ForceAllM;

            let want = run_gpu_exact_ref(
                &ctx,
                module,
                CertHeadMode::Qwen38Q8,
                d_w.ptr,
                d_sc.ptr,
                0,
                d_x.ptr,
                0,
                vocab,
                cols,
                m,
                0.0,
            )
            .unwrap();

            // First verify normal fast path (`suspect_count << 16384`):
            let d_out = DeviceBuf::alloc_zeroed(&ctx, m * 4).unwrap();
            ch.enqueue_greedy(
                &ctx,
                ctx.compute_stream,
                true,
                d_w.ptr,
                d_sc.ptr,
                0,
                d_x.ptr,
                0,
                m,
                d_out.ptr,
                0,
                0,
            )
            .unwrap();
            let normal_cnts = ch.read_last_suspect_counts(&ctx, m).unwrap();
            let mut got_normal = vec![0i32; m];
            unsafe {
                check_cu(
                    (ctx.api.cuMemcpyDtoH_v2)(got_normal.as_mut_ptr().cast(), d_out.ptr, m * 4),
                    "DtoH(q8 normal)",
                )
                .unwrap();
            }
            assert_eq!(got_normal, want, "Qwen38 Q8 normal fast-path mismatch");
            for &c in &normal_cnts {
                assert!(
                    (c as usize) < CERT_HEAD_MAX_SUSPECT_ROWS,
                    "expected fast path, got {c}"
                );
            }

            // Now force `bounds = (+INFINITY, +INFINITY)` on all 18,003 rows and capture in a CUDA Graph!
            let inf_bounds = vec![f32::INFINITY; vocab * 2];
            ch.d_bounds = DeviceBuf::from_host_bytes(&ctx, f32_slice_bytes(&inf_bounds)).unwrap();
            let graph = crate::cuda_ffi::CapturedGraphExec::capture(&ctx, |s| {
                ch.enqueue_greedy(
                    &ctx, s, true, d_w.ptr, d_sc.ptr, 0, d_x.ptr, 0, m, d_out.ptr, 0, 0,
                )
            })
            .unwrap();
            // Replay twice to prove `Stage 0` counter reset works across multiple CUDA Graph replays!
            graph.replay().unwrap();
            graph.replay().unwrap();
            let overflow_cnts = ch.read_last_suspect_counts(&ctx, m).unwrap();
            for &c in &overflow_cnts {
                assert!(
                    (c as usize) > CERT_HEAD_MAX_SUSPECT_ROWS,
                    "expected forced overflow > {CERT_HEAD_MAX_SUSPECT_ROWS}, got {c}"
                );
            }
            let mut got_overflow = vec![0i32; m];
            unsafe {
                check_cu(
                    (ctx.api.cuMemcpyDtoH_v2)(got_overflow.as_mut_ptr().cast(), d_out.ptr, m * 4),
                    "DtoH(q8 overflow)",
                )
                .unwrap();
            }
            assert_eq!(
                got_overflow, want,
                "Stage 4 CUDA-Graph overflow fallback must stay 0-ULP exact!"
            );
        }
    }

    /// Gate 3 Exact-Size Unpadded `memcheck --padding 65536` + Planted-Fault Red-Control (`LEANSONIC_CERT_HEAD_FAULT=1..6`).
    #[test]
    #[ignore = "invoked under compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77"]
    fn sanitizer_cert_head_exact_bounds_and_planted_fault() {
        let ctx = Arc::new(CudaContextHandle::init(0).expect("CUDA init"));
        let module = compile_test_module(&ctx).expect("compile cert_head test module");
        let fault: i32 = std::env::var("LEANSONIC_CERT_HEAD_FAULT")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);

        let vocab = 259usize; // odd row tail!
        let cols = 128usize;
        let n64 = cols / 64;
        let m = 3usize;
        let w_codes = vec![3u8; vocab * cols];
        let w_sc = vec![0.01f32; vocab * n64];
        let x_codes = vec![2u8; m * cols];
        let x_sc = vec![0.02f32; m * n64];

        let d_w = DeviceBuf::from_host_bytes(&ctx, &w_codes).unwrap();
        let d_wsc = DeviceBuf::from_host_bytes(&ctx, f32_slice_bytes(&w_sc)).unwrap();
        let d_x = DeviceBuf::from_host_bytes(&ctx, &x_codes).unwrap();
        let d_xsc = DeviceBuf::from_host_bytes(&ctx, f32_slice_bytes(&x_sc)).unwrap();
        let d_out = DeviceBuf::alloc_zeroed(&ctx, m * 4).unwrap(); // exact `m * 4` bytes (`0` tail pad!)

        let mut ch = CertifiedHeadGpu::try_new(
            &ctx,
            module,
            CertHeadMode::Ink2PlanarQ8,
            d_w.ptr,
            d_wsc.ptr,
            0,
            None,
            vocab,
            cols,
            m,
            30.0,
            0,
            0,
        )
        .unwrap()
        .unwrap();
        ch.policy = CertHeadPolicy::ForceAllM;

        if fault == 1 {
            let _ = ch.calibrate(&ctx, d_w.ptr, d_wsc.ptr, 0, 1);
            return;
        }
        ch.enqueue_greedy_with_fault(
            &ctx,
            ctx.compute_stream,
            true,
            d_w.ptr,
            d_wsc.ptr,
            0,
            d_x.ptr,
            d_xsc.ptr,
            m,
            d_out.ptr,
            0,
            0,
            fault,
        )
        .unwrap();
        let _ = ctx.sync_compute();
    }
}
