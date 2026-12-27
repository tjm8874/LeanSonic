//! Blackwell `sm_120a` FLIST Quantization Runtime Module (`kernels/inkling2_flist_sm120.cu`, #342 Phase 2).
//!
//! Loads and dispatches the 3 FLIST kernels:
//! - `flist_fwht128_quant_i8`: fused in-register Warp `FWHT-128` + symmetric `INT8` quantizer (`0 B` SMEM)
//! - `flist_gemv_i8_dp4a`: single-matrix FLIST `INT8` Shifter-Trellis GEMV (`0-ULP` vs CPU)
//! - `flist_moe_top8_gemv_i8_dp4a`: active Top-8 mixed-bit (`2.0..4.0 bpw`) MoE Decode GEMV

use core::ffi::c_void;
use std::sync::Arc;

use crate::cuda_ffi::{
    check_cu, compile_cuda_to_ptx_nvrtc, CUfunction, CUmodule, CUstream, CudaContextHandle,
    DeviceBuf, PinnedHostBuf,
};
use crate::flist_quant::{build_flist_gauss_i8_lut, FLIST_BLOCK};
use crate::safetensors::{MappedSafeTensors, ShardedSafeTensors};

pub const FLIST_KERNEL_SRC: &str = include_str!("../../../kernels/inkling2_flist_sm120.cu");

pub const FLIST_KERNEL_NAMES: [&str; 21] = [
    "flist_fwht128_quant_i8",
    "flist_gemv_i8_dp4a",
    "flist_moe_top8_gemv_i8_dp4a",
    "flist_situ_fwht128_quant_i8",
    "flist_moe_weighted_sum",
    "flist_moe_grouped_i8_dp4a",
    "flist_moe_verify_tc_i8",
    "flist_q38_moe_gemv_i8_dp4a",
    "flist_q38_swiglu_fwht128_quant_i8",
    "flist_q38_moe_weighted_add",
    "flist_q38_moe_verify_tc_i8",
    "flist_q38_moe_grouped_tc_i8",
    "flist_q38_sh_swiglu_f32",
    "flist_q38_moe_verify_dp4a_csr",
    "flist_ink2_moe_verify_dp4a",
    "flist_q38_unpack_active_i8",
    "flist_q38_predecoded_grouped_tc_i8",
    "flist_q38_gather_sorted_x_i8",
    "flist_ink2_moe_grouped_tc_i8",
    "flist_ink2_unpack_active_i8",
    "flist_ink2_predecoded_grouped_tc_i8",
];

#[derive(Clone, Copy)]
pub struct FlistModuleFns {
    pub fwht128_quant_i8: CUfunction,
    pub gemv_i8_dp4a: CUfunction,
    pub moe_top8_gemv_i8_dp4a: CUfunction,
    pub situ_fwht128_quant_i8: CUfunction,
    pub moe_weighted_sum: CUfunction,
    pub moe_grouped_i8_dp4a: CUfunction,
    pub moe_verify_tc_i8: CUfunction,
    pub q38_moe_gemv_i8_dp4a: CUfunction,
    pub q38_swiglu_fwht128_quant_i8: CUfunction,
    pub q38_moe_weighted_add: CUfunction,
    pub q38_moe_verify_tc_i8: CUfunction,
    pub q38_moe_grouped_tc_i8: CUfunction,
    pub q38_sh_swiglu_f32: CUfunction,
    pub q38_moe_verify_dp4a_csr: CUfunction,
    pub ink2_moe_verify_dp4a: CUfunction,
    pub q38_unpack_active_i8: CUfunction,
    pub q38_predecoded_grouped_tc_i8: CUfunction,
    pub q38_gather_sorted_x_i8: CUfunction,
    pub ink2_moe_grouped_tc_i8: CUfunction,
    pub ink2_unpack_active_i8: CUfunction,
    pub ink2_predecoded_grouped_tc_i8: CUfunction,
}

unsafe impl Send for FlistModuleFns {}
unsafe impl Sync for FlistModuleFns {}

/// Loads `kernels/inkling2_flist_sm120.cu` from `LEANSONIC_FLIST_CUBIN_PATH` or NVRTC JIT.
pub fn load_flist_kernels(ctx: &CudaContextHandle) -> Result<FlistModuleFns, String> {
    let image = match std::env::var("LEANSONIC_FLIST_CUBIN_PATH") {
        Ok(path) => std::fs::read(&path).map_err(|e| format!("read {path}: {e}"))?,
        Err(_) => {
            let expanded = crate::common_cuda::inline_common_cuda(FLIST_KERNEL_SRC);
            compile_cuda_to_ptx_nvrtc(&expanded, "compute_120")?
        }
    };
    let mut module: CUmodule = core::ptr::null_mut();
    unsafe {
        check_cu(
            (ctx.api.cuModuleLoadData)(&mut module, image.as_ptr().cast()),
            "cuModuleLoadData(flist)",
        )?;
    }
    let mut f: [CUfunction; 21] = [core::ptr::null_mut(); 21];
    for (h, name) in f.iter_mut().zip(FLIST_KERNEL_NAMES) {
        let c = std::ffi::CString::new(name).unwrap();
        unsafe {
            check_cu((ctx.api.cuModuleGetFunction)(h, module, c.as_ptr()), name)?;
        }
    }
    // Request Blackwell's 100 KiB SMEM carveout (`CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT = 9`)
    // and dynamic SMEM (`76,288 B`) for 2-stage `cp.async.cg` `M128xN128` Tensor Core kernels (#418 / #431).
    unsafe {
        let _ = (ctx.api.cuFuncSetAttribute)(f[11], 9, 100);
        let _ = (ctx.api.cuFuncSetAttribute)(f[14], 9, 100);
        let _ = (ctx.api.cuFuncSetAttribute)(f[16], 9, 100);
        let _ = (ctx.api.cuFuncSetAttribute)(f[18], 9, 100);
        let _ = (ctx.api.cuFuncSetAttribute)(f[20], 9, 100);
        check_cu(
            (ctx.api.cuFuncSetAttribute)(f[16], 8, 76_288),
            "cuFuncSetAttribute(flist_q38_predecoded_grouped_tc_i8, 76288)",
        )?;
        check_cu(
            (ctx.api.cuFuncSetAttribute)(f[20], 8, 76_288),
            "cuFuncSetAttribute(flist_ink2_predecoded_grouped_tc_i8, 76288)",
        )?;
    }

    Ok(FlistModuleFns {
        fwht128_quant_i8: f[0],
        gemv_i8_dp4a: f[1],
        moe_top8_gemv_i8_dp4a: f[2],
        situ_fwht128_quant_i8: f[3],
        moe_weighted_sum: f[4],
        moe_grouped_i8_dp4a: f[5],
        moe_verify_tc_i8: f[6],
        q38_moe_gemv_i8_dp4a: f[7],
        q38_swiglu_fwht128_quant_i8: f[8],
        q38_moe_weighted_add: f[9],
        q38_moe_verify_tc_i8: f[10],
        q38_moe_grouped_tc_i8: f[11],
        q38_sh_swiglu_f32: f[12],
        q38_moe_verify_dp4a_csr: f[13],
        ink2_moe_verify_dp4a: f[14],
        q38_unpack_active_i8: f[15],
        q38_predecoded_grouped_tc_i8: f[16],
        q38_gather_sorted_x_i8: f[17],
        ink2_moe_grouped_tc_i8: f[18],
        ink2_unpack_active_i8: f[19],
        ink2_predecoded_grouped_tc_i8: f[20],
    })
}

enum FlistBufBacking {
    Vram(DeviceBuf),
    #[allow(dead_code)]
    HostPinned(PinnedHostBuf),
}

/// GPU-addressable buffer for FLIST expert tensors (either GDDR7 VRAM or zero-copy `DEVICEMAP`
/// pinned host RAM for automatic spill on 24–32 GB GPUs, #453).
pub struct FlistBuf {
    pub ptr: u64,
    _backing: FlistBufBacking,
}

impl FlistBuf {
    pub fn from_host_vram(ctx: &Arc<CudaContextHandle>, data: &[u8]) -> Result<Self, String> {
        let buf = DeviceBuf::from_host_bytes(ctx, data)?;
        Ok(Self {
            ptr: buf.ptr,
            _backing: FlistBufBacking::Vram(buf),
        })
    }

    pub fn from_host_pinned(ctx: &Arc<CudaContextHandle>, data: &[u8]) -> Result<Self, String> {
        let buf = PinnedHostBuf::alloc_uninit(ctx, data.len())?;
        if !data.is_empty() {
            unsafe {
                core::ptr::copy_nonoverlapping(data.as_ptr(), buf.host_ptr, data.len());
            }
        }
        Ok(Self {
            ptr: buf.dev_ptr,
            _backing: FlistBufBacking::HostPinned(buf),
        })
    }

    pub fn from_host_with_tier(
        ctx: &Arc<CudaContextHandle>,
        data: &[u8],
        host_pinned: bool,
    ) -> Result<Self, String> {
        if host_pinned {
            Self::from_host_pinned(ctx, data)
        } else {
            Self::from_host_vram(ctx, data)
        }
    }

    pub fn vram_bytes(&self) -> usize {
        match &self._backing {
            FlistBufBacking::Vram(b) => b.byte_len,
            FlistBufBacking::HostPinned(_) => 0,
        }
    }

    /// Elastically demotes a VRAM-backed FLIST buffer to zero-copy `DEVICEMAP` pinned host RAM,
    /// returning the freed GDDR7 bytes (0 if already `HostPinned`, #464).
    pub fn demote_to_host_pinned(&mut self, ctx: &Arc<CudaContextHandle>) -> Result<usize, String> {
        let bytes = match &self._backing {
            FlistBufBacking::Vram(b) => b.byte_len,
            FlistBufBacking::HostPinned(_) => return Ok(0),
        };
        let pinned = PinnedHostBuf::alloc_uninit(ctx, bytes)?;
        if bytes > 0 {
            unsafe {
                check_cu(
                    (ctx.api.cuMemcpyDtoH_v2)(pinned.host_ptr.cast(), self.ptr, bytes),
                    "cuMemcpyDtoH_v2(flist_demote)",
                )?;
            }
        }
        self.ptr = pinned.dev_ptr;
        self._backing = FlistBufBacking::HostPinned(pinned);
        Ok(bytes)
    }
}

/// GPU-addressable FLIST MoE expert matrix (`w13` or `w2`) for one layer (`128`/`512` experts).
pub struct FlistExpertMatrixGpu {
    pub codes: FlistBuf,
    pub shifts: FlistBuf,
    pub scales: FlistBuf,
    pub half_bpw: FlistBuf,
    pub offsets: FlistBuf,
    pub rows: usize,
    pub cols: usize,
    pub n_exp: usize,
    /// `true` for FLIST v2 continuous 8-bit per-128-group scales (`shifts` shape `[n_exp, rows, n_groups]`);
    /// `false` for legacy FLIST v1 2-bit power-of-2 shifts (`shifts` shape `[n_exp, rows, ceil(n_groups / 4)]`).
    pub u8_group_scales: bool,
}

impl FlistExpertMatrixGpu {
    /// Returns true if `st` contains FLIST v1 tensors for `full_name`.
    pub fn exists_in(st: &MappedSafeTensors, full_name: &str) -> bool {
        st.get(&format!("{full_name}.flist_v1.codes")).is_some()
    }

    /// Returns true if sharded `st` contains FLIST v1 tensors for `full_name`.
    pub fn exists_in_sharded(st: &ShardedSafeTensors, full_name: &str) -> bool {
        st.get(&format!("{full_name}.flist_v1.codes")).is_some()
    }

    /// Returns the total byte footprint of `full_name.flist_v1.{codes,shifts,scales,half_bpw,offsets}`.
    pub fn sharded_byte_len(st: &ShardedSafeTensors, full_name: &str) -> Result<usize, String> {
        let mut total = 0usize;
        for suffix in ["codes", "shifts", "scales", "half_bpw", "offsets"] {
            let tv = st
                .get(&format!("{full_name}.flist_v1.{suffix}"))
                .ok_or_else(|| format!("missing {full_name}.flist_v1.{suffix}"))?;
            total = total.saturating_add((tv.data.len() + 3) & !3);
        }
        Ok(total)
    }

    /// Loads `full_name.flist_v1.{codes,shifts,scales,half_bpw,offsets}` from sharded safetensors to VRAM.
    pub fn load_sharded(
        ctx: &Arc<CudaContextHandle>,
        st: &ShardedSafeTensors,
        full_name: &str,
        n_exp: usize,
        rows: usize,
        cols: usize,
    ) -> Result<Self, String> {
        Self::load_sharded_with_tier(ctx, st, full_name, n_exp, rows, cols, false)
    }

    /// Loads `full_name.flist_v1.{codes,shifts,scales,half_bpw,offsets}` from sharded safetensors
    /// into GDDR7 VRAM (`host_pinned = false`) or zero-copy `DEVICEMAP` pinned host RAM (`host_pinned = true`).
    pub fn load_sharded_with_tier(
        ctx: &Arc<CudaContextHandle>,
        st: &ShardedSafeTensors,
        full_name: &str,
        n_exp: usize,
        rows: usize,
        cols: usize,
        host_pinned: bool,
    ) -> Result<Self, String> {
        let codes_tv = st
            .get(&format!("{full_name}.flist_v1.codes"))
            .ok_or_else(|| format!("missing {full_name}.flist_v1.codes"))?;
        let shifts_tv = st
            .get(&format!("{full_name}.flist_v1.shifts"))
            .ok_or_else(|| format!("missing {full_name}.flist_v1.shifts"))?;
        let scales_tv = st
            .get(&format!("{full_name}.flist_v1.scales"))
            .ok_or_else(|| format!("missing {full_name}.flist_v1.scales"))?;
        let hbpw_tv = st
            .get(&format!("{full_name}.flist_v1.half_bpw"))
            .ok_or_else(|| format!("missing {full_name}.flist_v1.half_bpw"))?;
        let off_tv = st
            .get(&format!("{full_name}.flist_v1.offsets"))
            .ok_or_else(|| format!("missing {full_name}.flist_v1.offsets"))?;

        let mut shifts_pad = shifts_tv.data.to_vec();
        while shifts_pad.len() % 4 != 0 {
            shifts_pad.push(0);
        }
        let mut hbpw_pad = hbpw_tv.data.to_vec();
        while hbpw_pad.len() % 4 != 0 {
            hbpw_pad.push(0);
        }

        let n_groups = cols / FLIST_BLOCK;
        let u8_group_scales = shifts_tv.shape.last().copied().unwrap_or(0) == n_groups;
        Ok(Self {
            codes: FlistBuf::from_host_with_tier(ctx, codes_tv.data, host_pinned)?,
            shifts: FlistBuf::from_host_with_tier(ctx, &shifts_pad, host_pinned)?,
            scales: FlistBuf::from_host_with_tier(ctx, scales_tv.data, host_pinned)?,
            half_bpw: FlistBuf::from_host_with_tier(ctx, &hbpw_pad, host_pinned)?,
            offsets: FlistBuf::from_host_with_tier(ctx, off_tv.data, host_pinned)?,
            rows,
            cols,
            n_exp,
            u8_group_scales,
        })
    }

    /// Returns the total byte footprint of `full_name.flist_v1.{codes,shifts,scales,half_bpw,offsets}` in a single-file safetensors map.
    pub fn byte_len(st: &MappedSafeTensors, full_name: &str) -> Result<usize, String> {
        let mut total = 0usize;
        for suffix in ["codes", "shifts", "scales", "half_bpw", "offsets"] {
            let tv = st
                .get(&format!("{full_name}.flist_v1.{suffix}"))
                .ok_or_else(|| format!("missing {full_name}.flist_v1.{suffix}"))?;
            total = total.saturating_add((tv.data.len() + 3) & !3);
        }
        Ok(total)
    }

    /// Loads `full_name.flist_v1.{codes,shifts,scales,half_bpw,offsets}` directly to VRAM.
    pub fn load(
        ctx: &Arc<CudaContextHandle>,
        st: &MappedSafeTensors,
        full_name: &str,
        n_exp: usize,
        rows: usize,
        cols: usize,
    ) -> Result<Self, String> {
        Self::load_with_tier(ctx, st, full_name, n_exp, rows, cols, false)
    }

    /// Loads `full_name.flist_v1.{codes,shifts,scales,half_bpw,offsets}` into GDDR7 VRAM
    /// (`host_pinned = false`) or zero-copy `DEVICEMAP` pinned host RAM (`host_pinned = true`).
    pub fn load_with_tier(
        ctx: &Arc<CudaContextHandle>,
        st: &MappedSafeTensors,
        full_name: &str,
        n_exp: usize,
        rows: usize,
        cols: usize,
        host_pinned: bool,
    ) -> Result<Self, String> {
        let codes_tv = st
            .get(&format!("{full_name}.flist_v1.codes"))
            .ok_or_else(|| format!("missing {full_name}.flist_v1.codes"))?;
        let shifts_tv = st
            .get(&format!("{full_name}.flist_v1.shifts"))
            .ok_or_else(|| format!("missing {full_name}.flist_v1.shifts"))?;
        let scales_tv = st
            .get(&format!("{full_name}.flist_v1.scales"))
            .ok_or_else(|| format!("missing {full_name}.flist_v1.scales"))?;
        let hbpw_tv = st
            .get(&format!("{full_name}.flist_v1.half_bpw"))
            .ok_or_else(|| format!("missing {full_name}.flist_v1.half_bpw"))?;
        let off_tv = st
            .get(&format!("{full_name}.flist_v1.offsets"))
            .ok_or_else(|| format!("missing {full_name}.flist_v1.offsets"))?;

        // Pad shifts and half_bpw to 4-byte multiples so device `uint32_t` loads never cross EOF.
        let mut shifts_pad = shifts_tv.data.to_vec();
        while shifts_pad.len() % 4 != 0 {
            shifts_pad.push(0);
        }
        let mut hbpw_pad = hbpw_tv.data.to_vec();
        while hbpw_pad.len() % 4 != 0 {
            hbpw_pad.push(0);
        }

        let n_groups = cols / FLIST_BLOCK;
        let u8_group_scales = shifts_tv.shape.last().copied().unwrap_or(0) == n_groups;
        Ok(Self {
            codes: FlistBuf::from_host_with_tier(ctx, codes_tv.data, host_pinned)?,
            shifts: FlistBuf::from_host_with_tier(ctx, &shifts_pad, host_pinned)?,
            scales: FlistBuf::from_host_with_tier(ctx, scales_tv.data, host_pinned)?,
            half_bpw: FlistBuf::from_host_with_tier(ctx, &hbpw_pad, host_pinned)?,
            offsets: FlistBuf::from_host_with_tier(ctx, off_tv.data, host_pinned)?,
            rows,
            cols,
            n_exp,
            u8_group_scales,
        })
    }

    /// Elastically demotes all VRAM buffers of this FLIST expert matrix to `HostPinned`,
    /// returning total freed GDDR7 bytes (#464).
    pub fn demote_to_host_pinned(&mut self, ctx: &Arc<CudaContextHandle>) -> Result<usize, String> {
        let mut freed = 0usize;
        freed += self.codes.demote_to_host_pinned(ctx)?;
        freed += self.shifts.demote_to_host_pinned(ctx)?;
        freed += self.scales.demote_to_host_pinned(ctx)?;
        freed += self.half_bpw.demote_to_host_pinned(ctx)?;
        freed += self.offsets.demote_to_host_pinned(ctx)?;
        Ok(freed)
    }

    /// Total VRAM footprint of this FLIST expert matrix in bytes.
    pub fn vram_bytes(&self) -> usize {
        self.codes.vram_bytes()
            + self.shifts.vram_bytes()
            + self.scales.vram_bytes()
            + self.half_bpw.vram_bytes()
            + self.offsets.vram_bytes()
    }
}

/// Uploads the canonical 256-entry symmetric Gaussian `INT8` LUT (`256 B`) to VRAM.
pub fn upload_flist_lut(ctx: &Arc<CudaContextHandle>) -> Result<DeviceBuf, String> {
    let lut = build_flist_gauss_i8_lut();
    let bytes: [u8; 256] = core::array::from_fn(|i| lut[i] as u8);
    DeviceBuf::from_host_bytes(ctx, &bytes)
}

/// Launches `flist_fwht128_quant_i8` on `stream`.
#[allow(clippy::too_many_arguments, clippy::not_unsafe_ptr_arg_deref)]
pub fn launch_flist_fwht128_quant_i8(
    ctx: &CudaContextHandle,
    fns: &FlistModuleFns,
    stream: CUstream,
    x_in: u64,
    n_groups: usize,
    batch: usize,
    x_q: u64,
    x_scale: u64,
) -> Result<(), String> {
    let (mut px, mut ng, mut pq, mut ps) = (x_in, n_groups as i32, x_q, x_scale);
    let mut args = [
        (&mut px as *mut _) as *mut c_void,
        (&mut ng as *mut _) as *mut c_void,
        (&mut pq as *mut _) as *mut c_void,
        (&mut ps as *mut _) as *mut c_void,
    ];
    unsafe {
        check_cu(
            (ctx.api.cuLaunchKernel)(
                fns.fwht128_quant_i8,
                n_groups as u32,
                batch as u32,
                1,
                32,
                1,
                1,
                0,
                stream,
                args.as_mut_ptr(),
                core::ptr::null_mut(),
            ),
            "flist_fwht128_quant_i8",
        )
    }
}

/// Launches `flist_moe_top8_gemv_i8_dp4a` on `stream`.
#[allow(clippy::too_many_arguments, clippy::not_unsafe_ptr_arg_deref)]
pub fn launch_flist_moe_top8_gemv(
    ctx: &CudaContextHandle,
    fns: &FlistModuleFns,
    stream: CUstream,
    mat: &FlistExpertMatrixGpu,
    lut_ptr: u64,
    topk_ids_ptr: u64,
    x_q_ptr: u64,
    x_scale_ptr: u64,
    top_k: usize,
    batch: usize,
    per_slot_x: bool,
    y_out_ptr: u64,
) -> Result<(), String> {
    let n_groups = mat.cols / FLIST_BLOCK;
    let (mut pc, mut po, mut ph, mut psh, mut psc, mut plut) = (
        mat.codes.ptr,
        mat.offsets.ptr,
        mat.half_bpw.ptr,
        mat.shifts.ptr,
        mat.scales.ptr,
        lut_ptr,
    );
    let (mut pids, mut pxq, mut pxs) = (topk_ids_ptr, x_q_ptr, x_scale_ptr);
    let (mut r, mut ng, mut tk, mut psx, mut py) = (
        mat.rows as i32,
        if mat.u8_group_scales {
            -(n_groups as i32)
        } else {
            n_groups as i32
        },
        top_k as i32,
        i32::from(per_slot_x),
        y_out_ptr,
    );
    let mut args = [
        (&mut pc as *mut _) as *mut c_void,
        (&mut po as *mut _) as *mut c_void,
        (&mut ph as *mut _) as *mut c_void,
        (&mut psh as *mut _) as *mut c_void,
        (&mut psc as *mut _) as *mut c_void,
        (&mut plut as *mut _) as *mut c_void,
        (&mut pids as *mut _) as *mut c_void,
        (&mut pxq as *mut _) as *mut c_void,
        (&mut pxs as *mut _) as *mut c_void,
        (&mut r as *mut _) as *mut c_void,
        (&mut ng as *mut _) as *mut c_void,
        (&mut tk as *mut _) as *mut c_void,
        (&mut psx as *mut _) as *mut c_void,
        (&mut py as *mut _) as *mut c_void,
    ];
    let rows_per_cta = (288 / n_groups).max(1);
    unsafe {
        check_cu(
            (ctx.api.cuLaunchKernel)(
                fns.moe_top8_gemv_i8_dp4a,
                (mat.rows as u32).div_ceil(rows_per_cta as u32),
                top_k as u32,
                batch as u32,
                288,
                1,
                1,
                0,
                stream,
                args.as_mut_ptr(),
                core::ptr::null_mut(),
            ),
            "flist_moe_top8_gemv_i8_dp4a",
        )
    }
}

/// Launches `flist_moe_grouped_i8_dp4a` on `stream` (`T_TILE = 8` expert-grouped, `0-ULP`).
#[allow(clippy::too_many_arguments, clippy::not_unsafe_ptr_arg_deref)]
pub fn launch_flist_moe_grouped(
    ctx: &CudaContextHandle,
    fns: &FlistModuleFns,
    stream: CUstream,
    mat: &FlistExpertMatrixGpu,
    lut_ptr: u64,
    x_q_ptr: u64,
    x_scale_ptr: u64,
    exp_cnt_ptr: u64,
    exp_pairs_ptr: u64,
    top_k: usize,
    batch: usize,
    per_slot_x: bool,
    y_out_ptr: u64,
) -> Result<(), String> {
    let n_groups = mat.cols / FLIST_BLOCK;
    let (mut pc, mut po, mut ph, mut psh, mut psc, mut plut) = (
        mat.codes.ptr,
        mat.offsets.ptr,
        mat.half_bpw.ptr,
        mat.shifts.ptr,
        mat.scales.ptr,
        lut_ptr,
    );
    let (mut pxq, mut pxs, mut pec, mut pep) = (x_q_ptr, x_scale_ptr, exp_cnt_ptr, exp_pairs_ptr);
    let (mut tk, mut psx, mut r, mut ng, mut py) = (
        top_k as i32,
        i32::from(per_slot_x),
        mat.rows as i32,
        if mat.u8_group_scales {
            -(n_groups as i32)
        } else {
            n_groups as i32
        },
        y_out_ptr,
    );
    let mut args = [
        (&mut pc as *mut _) as *mut c_void,
        (&mut po as *mut _) as *mut c_void,
        (&mut ph as *mut _) as *mut c_void,
        (&mut psh as *mut _) as *mut c_void,
        (&mut psc as *mut _) as *mut c_void,
        (&mut plut as *mut _) as *mut c_void,
        (&mut pxq as *mut _) as *mut c_void,
        (&mut pxs as *mut _) as *mut c_void,
        (&mut pec as *mut _) as *mut c_void,
        (&mut pep as *mut _) as *mut c_void,
        (&mut tk as *mut _) as *mut c_void,
        (&mut psx as *mut _) as *mut c_void,
        (&mut r as *mut _) as *mut c_void,
        (&mut ng as *mut _) as *mut c_void,
        (&mut py as *mut _) as *mut c_void,
    ];
    if batch <= 16 {
        // #431 Phase 2: `flist_ink2_moe_verify_dp4a` loops `t0 += 8` directly in registers
        // with zero SMEM weight staging, avoiding wasted M16 Tensor Core tiles at C=8..16!
        let n_groups_abs = mat.cols / FLIST_BLOCK;
        let rows_per_cta = if n_groups_abs == 18 {
            16u32
        } else {
            (288 / n_groups_abs) as u32
        };
        unsafe {
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    fns.ink2_moe_verify_dp4a,
                    (mat.rows as u32).div_ceil(rows_per_cta),
                    mat.n_exp as u32,
                    1,
                    288,
                    1,
                    1,
                    0,
                    stream,
                    args.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "flist_ink2_moe_verify_dp4a",
            )
        }
    } else {
        // #431: 64x128 INT8 Tensor Core grouped MoE (`256` threads, `2 CTAs/SM`, 0-ULP).
        let m_splits = (batch.div_ceil(256) as u32).clamp(1, 4);
        unsafe {
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    fns.ink2_moe_grouped_tc_i8,
                    (mat.rows as u32).div_ceil(64),
                    mat.n_exp as u32,
                    m_splits,
                    256,
                    1,
                    1,
                    0,
                    stream,
                    args.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "flist_ink2_moe_grouped_tc_i8",
            )
        }
    }
}

/// Launches the 2-pass Pre-decoded `M128xN128` 2-stage `cp.async.cg` INT8 Tensor Core MoE
/// (`flist_ink2_unpack_active_i8` + `flist_ink2_predecoded_grouped_tc_i8`, `0-ULP`, `#431` Phase 2).
/// Uses a `334 MiB` scratch buffer (`64` experts/pass for `w13`, all `128` experts in 1 pass for `w2`).
#[allow(clippy::too_many_arguments, clippy::not_unsafe_ptr_arg_deref)]
pub fn launch_flist_moe_predecoded(
    ctx: &CudaContextHandle,
    fns: &FlistModuleFns,
    stream: CUstream,
    mat: &FlistExpertMatrixGpu,
    lut_ptr: u64,
    x_q_ptr: u64,
    x_scale_ptr: u64,
    exp_cnt_ptr: u64,
    exp_pairs_ptr: u64,
    w_i8_ptr: u64,
    sh_i32_ptr: u64,
    top_k: usize,
    batch: usize,
    per_slot_x: bool,
    y_out_ptr: u64,
) -> Result<(), String> {
    let n_groups = mat.cols / FLIST_BLOCK;
    let total_groups = mat.rows * n_groups;
    let chunk_exps = if mat.cols > 1152 { 64usize } else { mat.n_exp };
    let m_splits = (batch.div_ceil(256) as u32).clamp(1, 4);
    let ng_arg = if mat.u8_group_scales {
        -(n_groups as i32)
    } else {
        n_groups as i32
    };

    let mut exp_base = 0usize;
    while exp_base < mat.n_exp {
        let cur_chunk = (mat.n_exp - exp_base).min(chunk_exps);
        // Pass 1: Active-expert coalesced FLIST -> planar INT8 unpack
        {
            let (mut pc, mut po, mut ph, mut psh, mut plut, mut pec) = (
                mat.codes.ptr,
                mat.offsets.ptr,
                mat.half_bpw.ptr,
                mat.shifts.ptr,
                lut_ptr,
                exp_cnt_ptr,
            );
            let (mut eb, mut r, mut ng, mut pw, mut psho) = (
                exp_base as i32,
                mat.rows as i32,
                ng_arg,
                w_i8_ptr,
                sh_i32_ptr,
            );
            let mut u_args = [
                (&mut pc as *mut _) as *mut c_void,
                (&mut po as *mut _) as *mut c_void,
                (&mut ph as *mut _) as *mut c_void,
                (&mut psh as *mut _) as *mut c_void,
                (&mut plut as *mut _) as *mut c_void,
                (&mut pec as *mut _) as *mut c_void,
                (&mut eb as *mut _) as *mut c_void,
                (&mut r as *mut _) as *mut c_void,
                (&mut ng as *mut _) as *mut c_void,
                (&mut pw as *mut _) as *mut c_void,
                (&mut psho as *mut _) as *mut c_void,
            ];
            unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        fns.ink2_unpack_active_i8,
                        (total_groups as u32).div_ceil(128),
                        cur_chunk as u32,
                        1,
                        128,
                        1,
                        1,
                        0,
                        stream,
                        u_args.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "flist_ink2_unpack_active_i8",
                )?;
            }
        }
        // Pass 2: 2-stage cp.async.cg + ldmatrix.x4 M128xN128 INT8 Tensor Core GEMM
        {
            let (mut pw, mut psh, mut psc, mut pxq, mut pxs, mut pec, mut pep) = (
                w_i8_ptr,
                sh_i32_ptr,
                mat.scales.ptr,
                x_q_ptr,
                x_scale_ptr,
                exp_cnt_ptr,
                exp_pairs_ptr,
            );
            let (mut eb, mut tk, mut psx, mut r, mut ng, mut py) = (
                exp_base as i32,
                top_k as i32,
                i32::from(per_slot_x),
                mat.rows as i32,
                ng_arg,
                y_out_ptr,
            );
            let mut g_args = [
                (&mut pw as *mut _) as *mut c_void,
                (&mut psh as *mut _) as *mut c_void,
                (&mut psc as *mut _) as *mut c_void,
                (&mut pxq as *mut _) as *mut c_void,
                (&mut pxs as *mut _) as *mut c_void,
                (&mut pec as *mut _) as *mut c_void,
                (&mut pep as *mut _) as *mut c_void,
                (&mut eb as *mut _) as *mut c_void,
                (&mut tk as *mut _) as *mut c_void,
                (&mut psx as *mut _) as *mut c_void,
                (&mut r as *mut _) as *mut c_void,
                (&mut ng as *mut _) as *mut c_void,
                (&mut py as *mut _) as *mut c_void,
            ];
            unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        fns.ink2_predecoded_grouped_tc_i8,
                        (mat.rows as u32).div_ceil(128),
                        cur_chunk as u32,
                        m_splits,
                        512,
                        1,
                        1,
                        76_288,
                        stream,
                        g_args.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "flist_ink2_predecoded_grouped_tc_i8",
                )?;
            }
        }
        exp_base += cur_chunk;
    }
    Ok(())
}

/// Self-contained FLIST MoE execution state (`fns` + `256 B` LUT + reusable scratch).
pub struct FlistRuntime {
    pub ctx: Arc<CudaContextHandle>,
    pub fns: FlistModuleFns,
    pub lut: DeviceBuf,
    pub max_batch: usize,
    pub x_q: DeviceBuf,
    pub x_scale: DeviceBuf,
    pub gu_out: DeviceBuf,
    pub act_q: DeviceBuf,
    pub act_scale: DeviceBuf,
    pub down_out: DeviceBuf,
    /// Lazily allocated `334 MiB` pre-decode scratch (`w_i8: 324 MiB`, `sh_i32: 10.1 MiB`)
    /// for 2-pass `M128xN128` 2-stage `cp.async.cg` INT8 Tensor Core prefill (`#431` Phase 2).
    predecode_bufs: std::cell::RefCell<Option<Option<(DeviceBuf, DeviceBuf)>>>,
}

impl FlistRuntime {
    pub fn new(ctx: &Arc<CudaContextHandle>, max_batch: usize) -> Result<Self, String> {
        let fns = load_flist_kernels(ctx)?;
        let lut = upload_flist_lut(ctx)?;
        let mb = max_batch.max(1);
        let d = 2304usize;
        let ff = 1152usize;
        let top_k = 8usize;
        Ok(Self {
            ctx: Arc::clone(ctx),
            fns,
            lut,
            max_batch: mb,
            x_q: DeviceBuf::alloc_zeroed(ctx, mb * d)?,
            x_scale: DeviceBuf::alloc_zeroed(ctx, mb * (d / FLIST_BLOCK) * 4)?,
            gu_out: DeviceBuf::alloc_zeroed(ctx, mb * top_k * (2 * ff) * 4)?,
            act_q: DeviceBuf::alloc_zeroed(ctx, mb * top_k * ff)?,
            act_scale: DeviceBuf::alloc_zeroed(ctx, mb * top_k * (ff / FLIST_BLOCK) * 4)?,
            down_out: DeviceBuf::alloc_zeroed(ctx, mb * top_k * d * 4)?,
            predecode_bufs: std::cell::RefCell::new(None),
        })
    }

    fn ensure_predecode_ptrs(&self) -> Option<(u64, u64)> {
        let mut slot = self.predecode_bufs.borrow_mut();
        if slot.is_none() {
            let disabled = std::env::var("LEANSONIC_FLIST_NO_PREDECODE").is_ok_and(|v| v == "1");
            // `64` experts x `2304` rows x `2304` cols = `324 MiB` (`w_i8`) + `10.1 MiB` (`sh_i32`).
            let w_bytes = 64usize * 2304 * 2304;
            let sh_bytes = 64usize * 2304 * (2304 / FLIST_BLOCK) * 4;
            let need_free = w_bytes + sh_bytes + (256usize << 20);
            let alloc = if !disabled && self.ctx.mem_info().is_ok_and(|(free, _)| free >= need_free)
            {
                match (
                    DeviceBuf::alloc_zeroed(&self.ctx, w_bytes),
                    DeviceBuf::alloc_zeroed(&self.ctx, sh_bytes),
                ) {
                    (Ok(w), Ok(sh)) => Some((w, sh)),
                    _ => None,
                }
            } else {
                None
            };
            *slot = Some(alloc);
        }
        slot.as_ref()
            .and_then(|opt| opt.as_ref().map(|(w, sh)| (w.ptr, sh.ptr)))
    }

    /// Runs one complete FLIST MoE layer (`FWHT-128 + w13 + SITU + FWHT-128 + w2 + weighted_sum`)
    /// for `batch` tokens (`1 <= batch <= max_batch`, chunked automatically if `batch > max_batch`),
    /// producing `0-ULP` batch-invariant (`B = 1 == B = K`) output in `moe_out_ptr`.
    #[allow(clippy::too_many_arguments, clippy::not_unsafe_ptr_arg_deref)]
    pub fn enqueue_moe_layer(
        &self,
        ctx: &CudaContextHandle,
        stream: CUstream,
        w13: &FlistExpertMatrixGpu,
        w2: &FlistExpertMatrixGpu,
        x_in_ptr: u64,
        topk_ids_ptr: u64,
        topk_wts_ptr: u64,
        batch: usize,
        moe_out_ptr: u64,
    ) -> Result<(), String> {
        let d = 2304usize;
        let ff = 1152usize;
        let top_k = 8usize;
        let mut off = 0usize;
        while off < batch {
            let cur = (batch - off).min(self.max_batch);
            let x_p = x_in_ptr + (off * d * 4) as u64;
            let ids_p = topk_ids_ptr + (off * top_k * 4) as u64;
            let wts_p = topk_wts_ptr + (off * top_k * 4) as u64;
            let out_p = moe_out_ptr + (off * d * 4) as u64;

            // 1. In-register FWHT-128 + INT8 quant
            launch_flist_fwht128_quant_i8(
                ctx,
                &self.fns,
                stream,
                x_p,
                d / FLIST_BLOCK,
                cur,
                self.x_q.ptr,
                self.x_scale.ptr,
            )?;
            // 2. w13 Top-8 FLIST GEMV
            launch_flist_moe_top8_gemv(
                ctx,
                &self.fns,
                stream,
                w13,
                self.lut.ptr,
                ids_p,
                self.x_q.ptr,
                self.x_scale.ptr,
                top_k,
                cur,
                false,
                self.gu_out.ptr,
            )?;
            // 3. Fused SITU + FWHT-128 + INT8 quant
            {
                let (mut pgu, mut ng, mut tk, mut pxq, mut pxs) = (
                    self.gu_out.ptr,
                    (ff / FLIST_BLOCK) as i32,
                    top_k as i32,
                    self.act_q.ptr,
                    self.act_scale.ptr,
                );
                let mut args = [
                    (&mut pgu as *mut _) as *mut c_void,
                    (&mut ng as *mut _) as *mut c_void,
                    (&mut tk as *mut _) as *mut c_void,
                    (&mut pxq as *mut _) as *mut c_void,
                    (&mut pxs as *mut _) as *mut c_void,
                ];
                unsafe {
                    check_cu(
                        (ctx.api.cuLaunchKernel)(
                            self.fns.situ_fwht128_quant_i8,
                            (ff / FLIST_BLOCK) as u32,
                            top_k as u32,
                            cur as u32,
                            32,
                            1,
                            1,
                            0,
                            stream,
                            args.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "flist_situ_fwht128_quant_i8",
                    )?;
                }
            }
            // 4. w2 Top-8 FLIST GEMV
            launch_flist_moe_top8_gemv(
                ctx,
                &self.fns,
                stream,
                w2,
                self.lut.ptr,
                ids_p,
                self.act_q.ptr,
                self.act_scale.ptr,
                top_k,
                cur,
                true,
                self.down_out.ptr,
            )?;
            // 5. Weighted sum combine
            {
                let (mut pdn, mut pwts, mut dd, mut tk, mut pout) =
                    (self.down_out.ptr, wts_p, d as i32, top_k as i32, out_p);
                let mut args = [
                    (&mut pdn as *mut _) as *mut c_void,
                    (&mut pwts as *mut _) as *mut c_void,
                    (&mut dd as *mut _) as *mut c_void,
                    (&mut tk as *mut _) as *mut c_void,
                    (&mut pout as *mut _) as *mut c_void,
                ];
                unsafe {
                    check_cu(
                        (ctx.api.cuLaunchKernel)(
                            self.fns.moe_weighted_sum,
                            (d as u32).div_ceil(256),
                            cur as u32,
                            1,
                            256,
                            1,
                            1,
                            0,
                            stream,
                            args.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "flist_moe_weighted_sum",
                    )?;
                }
            }
            off += cur;
        }
        Ok(())
    }

    /// Expert-grouped `0-ULP` FLIST MoE layer for batched prefill / speculative verify (`B >= 4`).
    /// Uses the precomputed `(exp_cnt, exp_pairs)` from `ink2_build_expert_groups_b` to amortize
    /// FLIST weight loads & Weyl decodes across up to `8` tokens per expert. Falls back seamlessly
    /// to `enqueue_moe_layer` when `batch < 4` or `batch > self.max_batch`.
    #[allow(clippy::too_many_arguments, clippy::not_unsafe_ptr_arg_deref)]
    pub fn enqueue_moe_layer_grouped(
        &self,
        ctx: &CudaContextHandle,
        stream: CUstream,
        w13: &FlistExpertMatrixGpu,
        w2: &FlistExpertMatrixGpu,
        x_in_ptr: u64,
        topk_ids_ptr: u64,
        topk_wts_ptr: u64,
        exp_cnt_ptr: u64,
        exp_pairs_ptr: u64,
        batch: usize,
        moe_out_ptr: u64,
    ) -> Result<(), String> {
        if batch < 4 || batch > self.max_batch {
            return self.enqueue_moe_layer(
                ctx,
                stream,
                w13,
                w2,
                x_in_ptr,
                topk_ids_ptr,
                topk_wts_ptr,
                batch,
                moe_out_ptr,
            );
        }
        let d = 2304usize;
        let ff = 1152usize;
        let top_k = 8usize;

        // 1. In-register FWHT-128 + INT8 quant
        launch_flist_fwht128_quant_i8(
            ctx,
            &self.fns,
            stream,
            x_in_ptr,
            d / FLIST_BLOCK,
            batch,
            self.x_q.ptr,
            self.x_scale.ptr,
        )?;
        let predecode = if batch >= 64 {
            self.ensure_predecode_ptrs()
        } else {
            None
        };
        // 2. w13 Expert-Grouped FLIST (`0-ULP`)
        if let Some((pw, psh)) = predecode {
            launch_flist_moe_predecoded(
                ctx,
                &self.fns,
                stream,
                w13,
                self.lut.ptr,
                self.x_q.ptr,
                self.x_scale.ptr,
                exp_cnt_ptr,
                exp_pairs_ptr,
                pw,
                psh,
                top_k,
                batch,
                false,
                self.gu_out.ptr,
            )?;
        } else {
            launch_flist_moe_grouped(
                ctx,
                &self.fns,
                stream,
                w13,
                self.lut.ptr,
                self.x_q.ptr,
                self.x_scale.ptr,
                exp_cnt_ptr,
                exp_pairs_ptr,
                top_k,
                batch,
                false,
                self.gu_out.ptr,
            )?;
        }
        // 3. Fused SITU + FWHT-128 + INT8 quant
        {
            let (mut pgu, mut ng, mut tk, mut pxq, mut pxs) = (
                self.gu_out.ptr,
                (ff / FLIST_BLOCK) as i32,
                top_k as i32,
                self.act_q.ptr,
                self.act_scale.ptr,
            );
            let mut args = [
                (&mut pgu as *mut _) as *mut c_void,
                (&mut ng as *mut _) as *mut c_void,
                (&mut tk as *mut _) as *mut c_void,
                (&mut pxq as *mut _) as *mut c_void,
                (&mut pxs as *mut _) as *mut c_void,
            ];
            unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        self.fns.situ_fwht128_quant_i8,
                        (ff / FLIST_BLOCK) as u32,
                        top_k as u32,
                        batch as u32,
                        32,
                        1,
                        1,
                        0,
                        stream,
                        args.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "flist_situ_fwht128_quant_i8",
                )?;
            }
        }
        // 4. w2 Expert-Grouped FLIST (`0-ULP`)
        if let Some((pw, psh)) = predecode {
            launch_flist_moe_predecoded(
                ctx,
                &self.fns,
                stream,
                w2,
                self.lut.ptr,
                self.act_q.ptr,
                self.act_scale.ptr,
                exp_cnt_ptr,
                exp_pairs_ptr,
                pw,
                psh,
                top_k,
                batch,
                true,
                self.down_out.ptr,
            )?;
        } else {
            launch_flist_moe_grouped(
                ctx,
                &self.fns,
                stream,
                w2,
                self.lut.ptr,
                self.act_q.ptr,
                self.act_scale.ptr,
                exp_cnt_ptr,
                exp_pairs_ptr,
                top_k,
                batch,
                true,
                self.down_out.ptr,
            )?;
        }
        // 5. Weighted sum combine
        {
            let (mut pdn, mut pwts, mut dd, mut tk, mut pout) = (
                self.down_out.ptr,
                topk_wts_ptr,
                d as i32,
                top_k as i32,
                moe_out_ptr,
            );
            let mut args = [
                (&mut pdn as *mut _) as *mut c_void,
                (&mut pwts as *mut _) as *mut c_void,
                (&mut dd as *mut _) as *mut c_void,
                (&mut tk as *mut _) as *mut c_void,
                (&mut pout as *mut _) as *mut c_void,
            ];
            unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        self.fns.moe_weighted_sum,
                        (d as u32).div_ceil(256),
                        batch as u32,
                        1,
                        256,
                        1,
                        1,
                        0,
                        stream,
                        args.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "flist_moe_weighted_sum",
                )?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flist_quant::{
        decode_flist_group128_i8, flist_group128_bytes, fwht_128_inplace, quantize_bf16_row_flist,
    };

    #[test]
    fn flist_kernels_honour_pdl_contract() {
        for name in FLIST_KERNEL_NAMES {
            assert!(FLIST_KERNEL_SRC.contains(name), "missing kernel {name}");
            assert!(
                FLIST_KERNEL_SRC.contains("void __launch_bounds__"),
                "missing launch_bounds in {name}"
            );
        }
        assert!(FLIST_KERNEL_SRC.contains("pdl_wait();"));
        assert!(FLIST_KERNEL_SRC.contains("pdl_trigger();"));
    }

    #[test]
    #[ignore = "requires an SM120 GPU; run under compute-sanitizer --tool memcheck --padding 65536"]
    fn exact_size_flist_kernels_match_cpu() -> Result<(), String> {
        let ctx = CudaContextHandle::init(0)?;
        let fns = load_flist_kernels(&ctx)?;
        let lut = build_flist_gauss_i8_lut();
        let d_lut = upload_flist_lut(&ctx)?;

        // 1. Verify `flist_fwht128_quant_i8` vs CPU `fwht_128_inplace` + symmetric INT8 quant
        let batch = 2usize;
        let n_groups = 18usize; // D = 2304
        let cols = n_groups * FLIST_BLOCK;
        let mut h_x = vec![0.0f32; batch * cols];
        let mut rng = 0xCAFE_BABE_1234_5678u64;
        for slot in h_x.iter_mut() {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            *slot = (((rng >> 32) as u32 as f32) * (1.0 / 4294967296.0) - 0.5) * 3.0;
        }
        let d_x = DeviceBuf::from_host_bytes(
            &ctx,
            &h_x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
        )?;
        let d_xq = DeviceBuf::alloc_zeroed(&ctx, batch * cols)?;
        let d_xs = DeviceBuf::alloc_zeroed(&ctx, batch * n_groups * 4)?;
        launch_flist_fwht128_quant_i8(
            &ctx,
            &fns,
            ctx.compute_stream,
            d_x.ptr,
            n_groups,
            batch,
            d_xq.ptr,
            d_xs.ptr,
        )?;
        ctx.sync_stream(ctx.compute_stream)?;

        let mut got_xq_f = vec![0.0f32; batch * cols / 4];
        let mut got_xs = vec![0.0f32; batch * n_groups];
        d_xq.copy_to_host_f32(&mut got_xq_f)?;
        d_xs.copy_to_host_f32(&mut got_xs)?;

        // CPU reference FWHT-128 + INT8 quant
        let mut cpu_xq = vec![0i8; batch * cols];
        let mut cpu_xs = vec![0.0f32; batch * n_groups];
        for b in 0..batch {
            for g in 0..n_groups {
                let mut blk = [0.0f32; FLIST_BLOCK];
                blk.copy_from_slice(
                    &h_x[b * cols + g * FLIST_BLOCK..b * cols + (g + 1) * FLIST_BLOCK],
                );
                fwht_128_inplace(&mut blk);
                let amax = blk.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let sc = if amax > 1e-12 { amax / 127.0 } else { 1e-12 };
                let inv_sc = if amax > 1e-12 { 127.0 / amax } else { 0.0 };
                cpu_xs[b * n_groups + g] = sc;
                assert!(
                    (got_xs[b * n_groups + g] - sc).abs() < 1e-5,
                    "x_scale mismatch b={b} g={g}: got {} vs want {sc}",
                    got_xs[b * n_groups + g]
                );
                for j in 0..FLIST_BLOCK {
                    let q = (blk[j] * inv_sc).round().clamp(-127.0, 127.0) as i8;
                    cpu_xq[b * cols + g * FLIST_BLOCK + j] = q;
                    let word = got_xq_f[b * (cols / 4) + g * 32 + (j >> 2)].to_bits();
                    let gq = ((word >> ((j & 3) * 8)) & 0xFF) as u8 as i8;
                    assert!(
                        (gq as i32 - q as i32).abs() <= 1,
                        "fwht quant mismatch b={b} g={g} j={j}: got {gq} vs {q}"
                    );
                }
            }
        }

        // Extract exact GPU `x_q` bytes so GEMV parity checks exact GPU integer dot product
        let mut gpu_xq_i8 = vec![0i8; batch * cols];
        for (wi, &f) in got_xq_f.iter().enumerate() {
            let w = f.to_bits();
            for p in 0..4 {
                gpu_xq_i8[wi * 4 + p] = ((w >> (p * 8)) & 0xFF) as u8 as i8;
            }
        }

        // 2. Verify `flist_gemv_i8_dp4a` across ALL 5 ladder rungs (`half_bpw = 4, 5, 6, 7, 8`)
        let rows = 16usize;
        let shift_bytes_per_row = n_groups.div_ceil(4);
        let mut bf16_mat = vec![0u16; rows * cols];
        for slot in bf16_mat.iter_mut() {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let f = (((rng >> 32) as u32 as f32) * (1.0 / 4294967296.0) - 0.5) * 0.25;
            *slot = (f.to_bits() >> 16) as u16;
        }

        for half_bpw in [4u8, 5, 6, 7, 8] {
            let grp_bytes = flist_group128_bytes(half_bpw);
            let mut codes = Vec::with_capacity(rows * n_groups * grp_bytes);
            let mut shifts_packed = vec![0u8; rows * shift_bytes_per_row];
            let mut scales = Vec::with_capacity(rows);
            for r in 0..rows {
                let (sc, sh, pk, _, _) =
                    quantize_bf16_row_flist(&bf16_mat[r * cols..(r + 1) * cols], half_bpw, 4, &lut);
                scales.push(sc);
                codes.extend_from_slice(&pk);
                for (g, &sv) in sh.iter().enumerate() {
                    shifts_packed[r * shift_bytes_per_row + (g >> 2)] |= (sv & 3) << ((g & 3) * 2);
                }
            }
            while !shifts_packed.len().is_multiple_of(4) {
                shifts_packed.push(0);
            }
            let d_codes = DeviceBuf::from_host_bytes(&ctx, &codes)?;
            let d_shifts = DeviceBuf::from_host_bytes(&ctx, &shifts_packed)?;
            let d_scales = DeviceBuf::from_host_bytes(
                &ctx,
                &scales
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )?;
            let d_y = DeviceBuf::alloc_zeroed(&ctx, batch * rows * 4)?;

            let (mut pc, mut psh, mut psc, mut plut, mut pxq, mut pxs) = (
                d_codes.ptr,
                d_shifts.ptr,
                d_scales.ptr,
                d_lut.ptr,
                d_xq.ptr,
                d_xs.ptr,
            );
            let (mut rr, mut ng, mut hb, mut py) =
                (rows as i32, n_groups as i32, half_bpw as i32, d_y.ptr);
            let mut args = [
                (&mut pc as *mut _) as *mut c_void,
                (&mut psh as *mut _) as *mut c_void,
                (&mut psc as *mut _) as *mut c_void,
                (&mut plut as *mut _) as *mut c_void,
                (&mut pxq as *mut _) as *mut c_void,
                (&mut pxs as *mut _) as *mut c_void,
                (&mut rr as *mut _) as *mut c_void,
                (&mut ng as *mut _) as *mut c_void,
                (&mut hb as *mut _) as *mut c_void,
                (&mut py as *mut _) as *mut c_void,
            ];
            unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        fns.gemv_i8_dp4a,
                        (rows as u32).div_ceil(8),
                        batch as u32,
                        1,
                        256,
                        1,
                        1,
                        0,
                        ctx.compute_stream,
                        args.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "flist_gemv_i8_dp4a",
                )?;
            }
            ctx.sync_stream(ctx.compute_stream)?;
            let mut got_y = vec![0.0f32; batch * rows];
            d_y.copy_to_host_f32(&mut got_y)?;

            // Compare against exact CPU reference decode + s32 dot product
            for b in 0..batch {
                for r in 0..rows {
                    let mut sum = 0.0f32;
                    for g in 0..n_groups {
                        let c_off = (r * n_groups + g) * grp_bytes;
                        let w_i8 = decode_flist_group128_i8(
                            &codes[c_off..c_off + grp_bytes],
                            half_bpw,
                            &lut,
                        );
                        let mut dot = 0i32;
                        for j in 0..FLIST_BLOCK {
                            dot += (w_i8[j] as i32)
                                * (gpu_xq_i8[b * cols + g * FLIST_BLOCK + j] as i32);
                        }
                        let sh = (shifts_packed[r * shift_bytes_per_row + (g >> 2)]
                            >> ((g & 3) * 2))
                            & 3;
                        dot <<= sh;
                        sum += (dot as f32) * got_xs[b * n_groups + g];
                    }
                    let want = sum * scales[r];
                    let got = got_y[b * rows + r];
                    let diff = (got - want).abs();
                    if diff > 1e-4 * want.abs().max(1.0) {
                        return Err(format!(
                            "flist_gemv_i8_dp4a half_bpw={half_bpw} b={b} r={r}: got {got} != want {want}"
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an SM120 GPU; run under compute-sanitizer --tool memcheck --padding 65536"]
    fn exact_size_q38_flist_kernels_match_cpu() -> Result<(), String> {
        let ctx = CudaContextHandle::init(0)?;
        let fns = load_flist_kernels(&ctx)?;
        let lut = build_flist_gauss_i8_lut();
        let lut_u8: &[u8] =
            unsafe { core::slice::from_raw_parts(lut.as_ptr().cast::<u8>(), lut.len()) };
        let d_lut = DeviceBuf::from_host_bytes(&ctx, lut_u8)?;

        // Qwen3.8 dimensions: `n_exp = 16`, `top_k = 10`, `B = 9` (Spec = 8!), `w13` `[1280, 2560]` (`n_groups = 20`)
        let n_exp = 16usize;
        let rows = 1280usize;
        let cols = 2560usize;
        let n_groups = cols / FLIST_BLOCK; // 20
        let shift_bytes_per_row = n_groups.div_ceil(4); // 5
        let batch = 9usize;
        let top_k = 10usize;

        let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next_f32 = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            (((rng >> 32) as u32 as f32) * (1.0 / 4294967296.0) - 0.5) * 0.5
        };

        let x_host: Vec<f32> = (0..batch * cols).map(|_| next_f32()).collect();
        let d_x = DeviceBuf::from_host_bytes(
            &ctx,
            &x_host
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )?;
        let d_xq = DeviceBuf::alloc_zeroed(&ctx, batch * n_groups * 32 * 4)?;
        let d_xs = DeviceBuf::alloc_zeroed(&ctx, batch * n_groups * 4)?;
        let (mut px, mut ng, mut pxq, mut pxs) = (d_x.ptr, n_groups as i32, d_xq.ptr, d_xs.ptr);
        let mut args_fw = [
            (&mut px as *mut _) as *mut c_void,
            (&mut ng as *mut _) as *mut c_void,
            (&mut pxq as *mut _) as *mut c_void,
            (&mut pxs as *mut _) as *mut c_void,
        ];
        unsafe {
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    fns.fwht128_quant_i8,
                    n_groups as u32,
                    batch as u32,
                    1,
                    32,
                    1,
                    1,
                    0,
                    ctx.compute_stream,
                    args_fw.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "flist_fwht128_quant_i8",
            )?;
        }
        ctx.sync_stream(ctx.compute_stream)?;

        let mut flat_codes = Vec::new();
        let mut flat_shifts = Vec::new();
        let mut flat_scales = Vec::new();
        let mut half_bpws = Vec::new();
        let mut offsets = Vec::new();
        for e in 0..n_exp {
            let hbpw = [5u8, 6, 7][e % 3];
            while flat_codes.len() % 128 != 0 {
                flat_codes.push(0);
            }
            offsets.push(flat_codes.len() as u64);
            half_bpws.push(hbpw);
            for _r in 0..rows {
                let row_bf16: Vec<u16> = (0..cols)
                    .map(|_| (next_f32().to_bits() >> 16) as u16)
                    .collect();
                let (sc, sh, pk, _, _) = quantize_bf16_row_flist(&row_bf16, hbpw, 4, &lut);
                flat_scales.extend_from_slice(&sc.to_le_bytes());
                flat_codes.extend_from_slice(&pk);
                let mut sh_row = vec![0u8; shift_bytes_per_row];
                for (g, &sv) in sh.iter().enumerate() {
                    sh_row[g >> 2] |= (sv & 3) << ((g & 3) * 2);
                }
                flat_shifts.extend_from_slice(&sh_row);
            }
        }
        while flat_codes.len() % 128 != 0 {
            flat_codes.push(0);
        }
        offsets.push(flat_codes.len() as u64);
        while flat_shifts.len() % 4 != 0 {
            flat_shifts.push(0);
        }
        while half_bpws.len() % 4 != 0 {
            half_bpws.push(0);
        }
        let offsets_bytes: Vec<u8> = offsets.iter().flat_map(|v| v.to_le_bytes()).collect();

        let d_codes = DeviceBuf::from_host_bytes(&ctx, &flat_codes)?;
        let d_shifts = DeviceBuf::from_host_bytes(&ctx, &flat_shifts)?;
        let d_scales = DeviceBuf::from_host_bytes(&ctx, &flat_scales)?;
        let d_hbpw = DeviceBuf::from_host_bytes(&ctx, &half_bpws)?;
        let d_off = DeviceBuf::from_host_bytes(&ctx, &offsets_bytes)?;

        let mut topk_ids = vec![0i32; batch * top_k];
        for b in 0..batch {
            for k in 0..top_k {
                topk_ids[b * top_k + k] = ((b * 3 + k) % n_exp) as i32;
            }
        }
        let d_ids = DeviceBuf::from_host_bytes(
            &ctx,
            &topk_ids
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )?;

        let mut exp_off = vec![0i32; 513];
        let mut buckets: Vec<Vec<i32>> = vec![Vec::new(); 512];
        for (p, &eid) in topk_ids.iter().enumerate() {
            let b = p / top_k;
            let k = p % top_k;
            buckets[eid as usize].push(((b as i32) << 8) | (k as i32));
        }
        let mut exp_pairs = Vec::with_capacity(batch * top_k);
        let mut active = Vec::new();
        for (e, bkt) in buckets.iter().enumerate() {
            exp_off[e] = exp_pairs.len() as i32;
            if !bkt.is_empty() {
                active.push(e as i32);
                exp_pairs.extend_from_slice(bkt);
            }
        }
        exp_off[512] = exp_pairs.len() as i32;
        while active.len() < batch * top_k + 1 {
            active.push(-1);
        }
        let d_eoff = DeviceBuf::from_host_bytes(
            &ctx,
            &exp_off
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )?;
        let d_epairs = DeviceBuf::from_host_bytes(
            &ctx,
            &exp_pairs
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )?;
        let d_eact = DeviceBuf::from_host_bytes(
            &ctx,
            &active
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )?;

        let d_y_gemv = DeviceBuf::alloc_zeroed(&ctx, batch * top_k * rows * 4)?;
        let d_y_ver = DeviceBuf::alloc_zeroed(&ctx, batch * top_k * rows * 4)?;
        let d_y_csr = DeviceBuf::alloc_zeroed(&ctx, batch * top_k * rows * 4)?;
        let d_y_grp = DeviceBuf::alloc_zeroed(&ctx, batch * top_k * rows * 4)?;

        let (mut pc, mut po, mut ph, mut psh, mut psc, mut plut) = (
            d_codes.ptr,
            d_off.ptr,
            d_hbpw.ptr,
            d_shifts.ptr,
            d_scales.ptr,
            d_lut.ptr,
        );
        let (mut pids, mut peo, mut pep, mut pea) =
            (d_ids.ptr, d_eoff.ptr, d_epairs.ptr, d_eact.ptr);
        let (mut rr, mut tk, mut zero_i) = (rows as i32, top_k as i32, 0i32);
        let (mut py_g, mut py_v, mut py_c, mut py_p) =
            (d_y_gemv.ptr, d_y_ver.ptr, d_y_csr.ptr, d_y_grp.ptr);

        let mut a1 = [
            (&mut pc as *mut _) as *mut c_void,
            (&mut po as *mut _) as *mut c_void,
            (&mut ph as *mut _) as *mut c_void,
            (&mut psh as *mut _) as *mut c_void,
            (&mut psc as *mut _) as *mut c_void,
            (&mut plut as *mut _) as *mut c_void,
            (&mut pids as *mut _) as *mut c_void,
            (&mut pxq as *mut _) as *mut c_void,
            (&mut pxs as *mut _) as *mut c_void,
            (&mut rr as *mut _) as *mut c_void,
            (&mut ng as *mut _) as *mut c_void,
            (&mut tk as *mut _) as *mut c_void,
            (&mut zero_i as *mut _) as *mut c_void,
            (&mut py_g as *mut _) as *mut c_void,
        ];
        unsafe {
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    fns.q38_moe_gemv_i8_dp4a,
                    80,
                    top_k as u32,
                    batch as u32,
                    320,
                    1,
                    1,
                    0,
                    ctx.compute_stream,
                    a1.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "flist_q38_moe_gemv_i8_dp4a",
            )?;
        }

        let mut a2 = [
            (&mut pc as *mut _) as *mut c_void,
            (&mut po as *mut _) as *mut c_void,
            (&mut ph as *mut _) as *mut c_void,
            (&mut psh as *mut _) as *mut c_void,
            (&mut psc as *mut _) as *mut c_void,
            (&mut plut as *mut _) as *mut c_void,
            (&mut pxq as *mut _) as *mut c_void,
            (&mut pxs as *mut _) as *mut c_void,
            (&mut peo as *mut _) as *mut c_void,
            (&mut pep as *mut _) as *mut c_void,
            (&mut pea as *mut _) as *mut c_void,
            (&mut zero_i as *mut _) as *mut c_void,
            (&mut rr as *mut _) as *mut c_void,
            (&mut ng as *mut _) as *mut c_void,
            (&mut py_v as *mut _) as *mut c_void,
        ];
        unsafe {
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    fns.q38_moe_verify_tc_i8,
                    10,
                    (batch * top_k + 1) as u32,
                    1,
                    128,
                    1,
                    1,
                    0,
                    ctx.compute_stream,
                    a2.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "flist_q38_moe_verify_tc_i8",
            )?;
        }

        let mut a2_csr = [
            (&mut pc as *mut _) as *mut c_void,
            (&mut po as *mut _) as *mut c_void,
            (&mut ph as *mut _) as *mut c_void,
            (&mut psh as *mut _) as *mut c_void,
            (&mut psc as *mut _) as *mut c_void,
            (&mut plut as *mut _) as *mut c_void,
            (&mut pxq as *mut _) as *mut c_void,
            (&mut pxs as *mut _) as *mut c_void,
            (&mut peo as *mut _) as *mut c_void,
            (&mut pep as *mut _) as *mut c_void,
            (&mut pea as *mut _) as *mut c_void,
            (&mut zero_i as *mut _) as *mut c_void,
            (&mut rr as *mut _) as *mut c_void,
            (&mut ng as *mut _) as *mut c_void,
            (&mut py_c as *mut _) as *mut c_void,
        ];
        unsafe {
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    fns.q38_moe_verify_dp4a_csr,
                    80,
                    (batch * top_k + 1) as u32,
                    1,
                    320,
                    1,
                    1,
                    0,
                    ctx.compute_stream,
                    a2_csr.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "flist_q38_moe_verify_dp4a_csr",
            )?;
        }

        let mut a3 = [
            (&mut pc as *mut _) as *mut c_void,
            (&mut po as *mut _) as *mut c_void,
            (&mut ph as *mut _) as *mut c_void,
            (&mut psh as *mut _) as *mut c_void,
            (&mut psc as *mut _) as *mut c_void,
            (&mut plut as *mut _) as *mut c_void,
            (&mut pxq as *mut _) as *mut c_void,
            (&mut pxs as *mut _) as *mut c_void,
            (&mut peo as *mut _) as *mut c_void,
            (&mut pep as *mut _) as *mut c_void,
            (&mut zero_i as *mut _) as *mut c_void,
            (&mut rr as *mut _) as *mut c_void,
            (&mut ng as *mut _) as *mut c_void,
            (&mut py_p as *mut _) as *mut c_void,
        ];
        unsafe {
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    fns.q38_moe_grouped_tc_i8,
                    20,
                    512,
                    1,
                    256,
                    1,
                    1,
                    0,
                    ctx.compute_stream,
                    a3.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "flist_q38_moe_grouped_tc_i8",
            )?;
        }

        let n_grp_abs = n_groups;
        let n_pairs = batch * top_k;
        let d_w_i8 = DeviceBuf::alloc_zeroed(&ctx, 512 * rows * n_grp_abs * 128)?;
        let d_sh_i32 = DeviceBuf::alloc_zeroed(&ctx, 512 * rows * n_grp_abs * 4)?;
        let d_sx_q = DeviceBuf::alloc_zeroed(&ctx, n_pairs * n_grp_abs * 128)?;
        let d_sx_sc = DeviceBuf::alloc_zeroed(&ctx, n_pairs * n_grp_abs * 4)?;
        let d_y_pre = DeviceBuf::alloc_zeroed(&ctx, batch * top_k * rows * 4)?;
        let mut pw_i8 = d_w_i8.ptr;
        let mut psh_i32 = d_sh_i32.ptr;
        let mut psx_q = d_sx_q.ptr;
        let mut psx_sc = d_sx_sc.ptr;
        let mut np_i32 = n_pairs as i32;
        let mut py_pre = d_y_pre.ptr;
        let mut a_gath = [
            (&mut pxq as *mut _) as *mut c_void,
            (&mut pxs as *mut _) as *mut c_void,
            (&mut pep as *mut _) as *mut c_void,
            (&mut np_i32 as *mut _) as *mut c_void,
            (&mut zero_i as *mut _) as *mut c_void,
            (&mut ng as *mut _) as *mut c_void,
            (&mut psx_q as *mut _) as *mut c_void,
            (&mut psx_sc as *mut _) as *mut c_void,
        ];
        let mut a_unp = [
            (&mut pc as *mut _) as *mut c_void,
            (&mut po as *mut _) as *mut c_void,
            (&mut ph as *mut _) as *mut c_void,
            (&mut psh as *mut _) as *mut c_void,
            (&mut plut as *mut _) as *mut c_void,
            (&mut peo as *mut _) as *mut c_void,
            (&mut rr as *mut _) as *mut c_void,
            (&mut ng as *mut _) as *mut c_void,
            (&mut pw_i8 as *mut _) as *mut c_void,
            (&mut psh_i32 as *mut _) as *mut c_void,
        ];
        let mut a_pre = [
            (&mut pw_i8 as *mut _) as *mut c_void,
            (&mut psh_i32 as *mut _) as *mut c_void,
            (&mut psc as *mut _) as *mut c_void,
            (&mut psx_q as *mut _) as *mut c_void,
            (&mut psx_sc as *mut _) as *mut c_void,
            (&mut peo as *mut _) as *mut c_void,
            (&mut pep as *mut _) as *mut c_void,
            (&mut rr as *mut _) as *mut c_void,
            (&mut ng as *mut _) as *mut c_void,
            (&mut py_pre as *mut _) as *mut c_void,
        ];
        unsafe {
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    fns.q38_gather_sorted_x_i8,
                    n_pairs.div_ceil(4) as u32,
                    1,
                    1,
                    128,
                    1,
                    1,
                    0,
                    ctx.compute_stream,
                    a_gath.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "flist_q38_gather_sorted_x_i8",
            )?;
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    fns.q38_unpack_active_i8,
                    ((rows * n_grp_abs).div_ceil(128)) as u32,
                    512,
                    1,
                    128,
                    1,
                    1,
                    0,
                    ctx.compute_stream,
                    a_unp.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "flist_q38_unpack_active_i8",
            )?;
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    fns.q38_predecoded_grouped_tc_i8,
                    (rows / 128) as u32,
                    512,
                    2,
                    512,
                    1,
                    1,
                    76_288,
                    ctx.compute_stream,
                    a_pre.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "flist_q38_predecoded_grouped_tc_i8",
            )?;
        }
        ctx.sync_stream(ctx.compute_stream)?;

        let mut h_g = vec![0.0f32; batch * top_k * rows];
        let mut h_v = vec![0.0f32; batch * top_k * rows];
        let mut h_c = vec![0.0f32; batch * top_k * rows];
        let mut h_p = vec![0.0f32; batch * top_k * rows];
        let mut h_pre = vec![0.0f32; batch * top_k * rows];
        d_y_gemv.copy_to_host_f32(&mut h_g)?;
        d_y_ver.copy_to_host_f32(&mut h_v)?;
        d_y_csr.copy_to_host_f32(&mut h_c)?;
        d_y_grp.copy_to_host_f32(&mut h_p)?;
        d_y_pre.copy_to_host_f32(&mut h_pre)?;
        for i in 0..h_g.len() {
            assert_eq!(
                h_g[i].to_bits(),
                h_v[i].to_bits(),
                "0-ULP mismatch GEMV vs VerifyTC at idx={i}: gemv={} ver={}",
                h_g[i],
                h_v[i]
            );
            assert_eq!(
                h_g[i].to_bits(),
                h_c[i].to_bits(),
                "0-ULP mismatch GEMV vs VerifyCSR at idx={i}: gemv={} csr={}",
                h_g[i],
                h_c[i]
            );
            assert_eq!(
                h_g[i].to_bits(),
                h_p[i].to_bits(),
                "0-ULP mismatch GEMV vs GroupedTC at idx={i}: gemv={} grp={}",
                h_g[i],
                h_p[i]
            );
            assert_eq!(
                h_g[i].to_bits(),
                h_pre[i].to_bits(),
                "0-ULP mismatch GEMV vs PredecodedTC at idx={i}: gemv={} pre={}",
                h_g[i],
                h_pre[i]
            );
        }
        Ok(())
    }
}
