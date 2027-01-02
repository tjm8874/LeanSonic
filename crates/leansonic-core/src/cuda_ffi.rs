//! Zero-Dependency Dynamic CUDA Driver (`libcuda.so.1`) & NVRTC (`libnvrtc.so`) FFI.
//!
//! Binds NVIDIA Driver API symbols at runtime via POSIX `dlopen`/`dlsym` so `LeanSonic`
//! compiles with zero third-party crates on macOS/CPU CI and drives `sm_120` Blackwell GPUs
//! natively on Linux Blackwell GPUs (e.g. RTX PRO 5000 / PRO 4500 / RTX 5070 Ti), including CUDA Graphs
//! and Pinned Device-Mapped Host RAM (`cuMemHostAlloc`) for Spilled Mode.

#![allow(non_camel_case_types, non_snake_case)]

use core::ffi::{c_char, c_int, c_uint, c_void};
use std::ffi::CString;
use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering};
use std::sync::Arc;

use crate::generated_low_ir::{
    cuda_align_is_pow2_1170_ir, cuda_idx_in_bounds_1170_ir, cuda_range_non_empty_1170_ir,
    cuda_stack_clamp_1170_ir, cuda_suballoc_eligible_1170_ir, cuda_u64_eq_1170_ir,
    cuda_u64_le_1170_ir, cuda_vmm_needs_tail_zero_1170_ir, cuda_vmm_sole_owner_promote_1170_ir,
};
use crate::generated_sku_portability::BlackwellArch;
use crate::generated_spec::{
    CUDA_DRIVER_SUBALLOC_MAX_BYTES_SSOT, CUDA_SUCCESS_SSOT, CUDA_UPLOAD_STAGING_BYTES_SSOT,
    CU_DEV_ATTR_CC_MAJOR_SSOT, CU_DEV_ATTR_CC_MINOR_SSOT, CU_DEV_ATTR_GENERIC_COMP_SUPPORTED_SSOT,
    CU_DEV_ATTR_INTEGRATED_SSOT, CU_DEV_ATTR_L2_CACHE_SIZE_SSOT, CU_DEV_ATTR_MAX_REGS_PER_SM_SSOT,
    CU_DEV_ATTR_MAX_SMEM_OPTIN_SSOT, CU_DEV_ATTR_MAX_SMEM_PER_SM_SSOT, CU_DEV_ATTR_SM_COUNT_SSOT,
    CU_DEV_ATTR_VMM_SUPPORTED_SSOT, CU_EVENT_DISABLE_TIMING_SSOT, CU_LAUNCH_ATTR_PDL_SSOT,
    CU_LIMIT_STACK_SIZE_SSOT, CU_MEMHOSTALLOC_DEVICEMAP_SSOT, CU_MEMHOSTALLOC_PORTABLE_SSOT,
    CU_MEM_ACCESS_PROT_NONE_SSOT, CU_MEM_ACCESS_PROT_READWRITE_SSOT, CU_MEM_ACCESS_PROT_READ_SSOT,
    CU_MEM_ALLOC_COMP_GENERIC_SSOT, CU_MEM_ALLOC_COMP_NONE_SSOT, CU_MEM_ALLOC_GRAN_MIN_SSOT,
    CU_MEM_ALLOC_TYPE_PINNED_SSOT, CU_MEM_LOC_TYPE_DEVICE_SSOT, CU_STREAM_CAPTURE_MODE_GLOBAL_SSOT,
    CU_STREAM_NON_BLOCKING_SSOT, DEFAULT_CUDA_STACK_BYTES_SSOT, DEVICE_ARENA_DEFAULT_ALIGN_SSOT,
    DEVICE_ARENA_DEFAULT_SLAB_BYTES_SSOT, DEVICE_ARENA_PAGE_ALIGN_SSOT,
    MIN_SAFE_CUDA_STACK_BYTES_SSOT,
};

pub type CUresult = c_int;
pub type CUdevice = c_int;
pub type CUdeviceptr = u64;
pub type CUcontext = *mut c_void;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;
pub type CUstream = *mut c_void;
pub type CUevent = *mut c_void;
pub type CUgraph = *mut c_void;
pub type CUgraphExec = *mut c_void;
/// CUDA Virtual Memory Management (VMM) physical allocation handle (`#808`).
pub type CUmemGenericAllocationHandle = u64;

pub const CUDA_SUCCESS: CUresult = CUDA_SUCCESS_SSOT;
pub const CU_MEMHOSTALLOC_PORTABLE: c_uint = CU_MEMHOSTALLOC_PORTABLE_SSOT;
pub const CU_MEMHOSTALLOC_DEVICEMAP: c_uint = CU_MEMHOSTALLOC_DEVICEMAP_SSOT;
pub const CU_STREAM_NON_BLOCKING: c_uint = CU_STREAM_NON_BLOCKING_SSOT;
pub const CU_EVENT_DISABLE_TIMING: c_uint = CU_EVENT_DISABLE_TIMING_SSOT;
pub const CU_STREAM_CAPTURE_MODE_GLOBAL: c_int = CU_STREAM_CAPTURE_MODE_GLOBAL_SSOT;
pub const CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION: c_int = CU_LAUNCH_ATTR_PDL_SSOT;
/// CUDA Driver API `CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION` (`4`, verified in CUDA 13.0 `<cuda.h>`, `#1209`, `#1565`).
pub const CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION: c_int =
    crate::generated_spec::CU_LAUNCH_ATTR_CLUSTER_DIM_1565_SSOT;
/// CUDA Driver API `CU_DEVICE_ATTRIBUTE_CLUSTER_LAUNCH` (`120`, verified in CUDA 13.0 `<cuda.h>`, `#1209`, `#1565`).
pub const CU_DEVICE_ATTRIBUTE_CLUSTER_LAUNCH: c_int =
    crate::generated_spec::CU_DEV_ATTR_CLUSTER_LAUNCH_1565_SSOT;
/// CUDA Driver API `CU_STREAM_CAPTURE_STATUS_NONE` (`0`, verified in CUDA 13.0 `<cuda.h>`, `#1209`, `#1565`).
pub const CU_STREAM_CAPTURE_STATUS_NONE: c_int =
    crate::generated_spec::CU_STREAM_CAPTURE_STATUS_NONE_1565_SSOT;
pub const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = CU_DEV_ATTR_SM_COUNT_SSOT;
pub const CU_DEVICE_ATTRIBUTE_INTEGRATED: c_int = CU_DEV_ATTR_INTEGRATED_SSOT;
pub const CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE: c_int = CU_DEV_ATTR_L2_CACHE_SIZE_SSOT;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = CU_DEV_ATTR_CC_MAJOR_SSOT;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = CU_DEV_ATTR_CC_MINOR_SSOT;
pub const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR: c_int =
    CU_DEV_ATTR_MAX_SMEM_PER_SM_SSOT;
pub const CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR: c_int =
    CU_DEV_ATTR_MAX_REGS_PER_SM_SSOT;
pub const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN: c_int =
    CU_DEV_ATTR_MAX_SMEM_OPTIN_SSOT;
/// CUDA Driver API `CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED` (`102`, `#808`).
pub const CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED: c_int =
    CU_DEV_ATTR_VMM_SUPPORTED_SSOT;
/// CUDA Driver API `CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED` (`107`, verified in CUDA 13.0 `<cuda.h>`, `#967`).
pub const CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED: c_int =
    CU_DEV_ATTR_GENERIC_COMP_SUPPORTED_SSOT;
/// CUDA Driver API `CU_MEM_ALLOCATION_COMP_NONE` (`0`, `#967`).
pub const CU_MEM_ALLOCATION_COMP_NONE: u8 = CU_MEM_ALLOC_COMP_NONE_SSOT;
/// CUDA Driver API `CU_MEM_ALLOCATION_COMP_GENERIC` (`1`, hardware lossless L2-ROP compression, `#967`).
pub const CU_MEM_ALLOCATION_COMP_GENERIC: u8 = CU_MEM_ALLOC_COMP_GENERIC_SSOT;
pub const CU_MEM_ALLOCATION_TYPE_PINNED: c_int = CU_MEM_ALLOC_TYPE_PINNED_SSOT;
pub const CU_MEM_LOCATION_TYPE_NONE: c_int = crate::generated_spec::CU_MEM_LOC_TYPE_NONE_1565_SSOT;
pub const CU_MEM_LOCATION_TYPE_DEVICE: c_int = CU_MEM_LOC_TYPE_DEVICE_SSOT;
pub const CU_MEM_LOCATION_TYPE_HOST: c_int = crate::generated_spec::CU_MEM_LOC_TYPE_HOST_1565_SSOT;
pub const CU_MEMCPY_SRC_ACCESS_ORDER_STREAM: c_int =
    crate::generated_spec::CU_MEMCPY_SRC_ORDER_STREAM_1565_SSOT;
pub const CU_MEMCPY_FLAG_DEFAULT: c_uint = crate::generated_spec::CU_MEMCPY_FLAG_DEFAULT_1565_SSOT;

/// CUDA 12.8+ / 13.0+ Driver API `CUmemcpyAttributes` (`#1385`, `size=24, align=4`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CUmemcpyAttributes {
    pub src_access_order: c_int,
    pub src_loc_hint: CUmemLocation,
    pub dst_loc_hint: CUmemLocation,
    pub flags: c_uint,
}

impl CUmemcpyAttributes {
    /// Stream-ordered batch copy attributes for CUDA-allocated device/pinned-host pointers (`#1385`).
    #[inline]
    pub const fn stream_ordered() -> Self {
        Self {
            src_access_order: CU_MEMCPY_SRC_ACCESS_ORDER_STREAM,
            src_loc_hint: CUmemLocation {
                loc_type: CU_MEM_LOCATION_TYPE_NONE,
                id: 0,
            },
            dst_loc_hint: CUmemLocation {
                loc_type: CU_MEM_LOCATION_TYPE_NONE,
                id: 0,
            },
            flags: CU_MEMCPY_FLAG_DEFAULT,
        }
    }
}
pub const CU_MEM_ALLOC_GRANULARITY_MINIMUM: c_int = CU_MEM_ALLOC_GRAN_MIN_SSOT;
pub const CU_MEM_ACCESS_FLAGS_PROT_NONE: c_int = CU_MEM_ACCESS_PROT_NONE_SSOT;
pub const CU_MEM_ACCESS_FLAGS_PROT_READ: c_int = CU_MEM_ACCESS_PROT_READ_SSOT;
pub const CU_MEM_ACCESS_FLAGS_PROT_READWRITE: c_int = CU_MEM_ACCESS_PROT_READWRITE_SSOT;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CUmemLocation {
    pub loc_type: c_int,
    pub id: c_int,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CUmemAllocFlags {
    pub compression_type: u8,
    pub gpu_direct_rdma_capable: u8,
    pub usage: u16,
    pub reserved: [u8; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CUmemAllocationProp {
    pub alloc_type: c_int,
    pub requested_handle_types: c_int,
    pub location: CUmemLocation,
    pub win32_handle_meta_data: *mut c_void,
    pub alloc_flags: CUmemAllocFlags,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CUmemAccessDesc {
    pub location: CUmemLocation,
    pub flags: c_int,
}
/// CUDA Driver API `CUlimit::CU_LIMIT_STACK_SIZE` (`0x00`, per-thread ABI call stack size).
pub const CU_LIMIT_STACK_SIZE: c_int = CU_LIMIT_STACK_SIZE_SSOT;
/// Default per-thread CUDA ABI stack limit (`256 B`, safe because all LeanSonic kernels enforce
/// `LOCAL: 0` / `STACK: 0` and zero dynamic recursion; #655).
pub const DEFAULT_CUDA_STACK_BYTES: usize = DEFAULT_CUDA_STACK_BYTES_SSOT;
/// Hard safety floor for `CU_LIMIT_STACK_SIZE` (`128 B`; non-zero values `< 128` clamp up).
pub const MIN_SAFE_CUDA_STACK_BYTES: usize = MIN_SAFE_CUDA_STACK_BYTES_SSOT;

/// Parse `LEANSONIC_CUDA_STACK_BYTES` (`None`/empty -> `Some(256)`, `"0"`/`"off"`/`"false"` ->
/// `None` [keep driver default 1024 B], `1..128` -> clamped to `Some(128)`, `>= 128` -> `Some(n)`).
pub fn parse_cuda_stack_limit_bytes(raw: Option<&str>) -> Option<usize> {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Some(DEFAULT_CUDA_STACK_BYTES);
    };
    if s.eq_ignore_ascii_case("0")
        || s.eq_ignore_ascii_case("off")
        || s.eq_ignore_ascii_case("false")
    {
        return None;
    }
    match s.parse::<usize>() {
        Ok(n) => {
            let clamped = cuda_stack_clamp_1170_ir(n as u64) as usize;
            if cuda_range_non_empty_1170_ir(clamped as u64) {
                Some(clamped)
            } else {
                None
            }
        }
        Err(_) => Some(DEFAULT_CUDA_STACK_BYTES),
    }
}

/// Minor compute capability of the active Blackwell device (`0` for `sm_120a`, `1` for `sm_121a`).
static ACTIVE_BLACKWELL_MINOR: AtomicI32 =
    AtomicI32::new(crate::generated_spec::DEFAULT_BLACKWELL_MINOR_1694_SSOT);

/// Returns the active Blackwell sub-architecture (`Sm120a` or `Sm121a`), defaulting to `Sm120a`.
pub fn active_blackwell_arch() -> BlackwellArch {
    BlackwellArch::from_compute_capability(12, ACTIVE_BLACKWELL_MINOR.load(Ordering::Relaxed))
        .unwrap_or(BlackwellArch::Sm120a)
}

/// Resolve the NVRTC `(cubin_arch, ptx_arch)` pair for a requested `arch` string and active GPU.
/// Prevents `sm_120a` CUBINs from being mis-dispatched onto `sm_121a` (GB10) hardware (#479).
pub fn resolve_nvrtc_blackwell_targets(
    arch: &str,
    active: BlackwellArch,
) -> Option<(&'static str, &'static str)> {
    match arch {
        "sm_120a" => Some((
            BlackwellArch::Sm120a.cubin_arch(),
            BlackwellArch::Sm120a.ptx_arch(),
        )),
        "sm_121a" => Some((
            BlackwellArch::Sm121a.cubin_arch(),
            BlackwellArch::Sm121a.ptx_arch(),
        )),
        "compute_120" | "compute_120a" | "compute_121" | "compute_121a" => {
            Some((active.cubin_arch(), active.ptx_arch()))
        }
        _ => None,
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CUlaunchAttributeClusterDim {
    pub x: c_uint,
    pub y: c_uint,
    pub z: c_uint,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union CUlaunchAttributeValue {
    pub programmatic_stream_serialization_allowed: c_int,
    pub cluster_dim: CUlaunchAttributeClusterDim,
    pub raw: [u64; 8],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CUlaunchAttribute {
    pub id: c_int,
    pub pad: [u8; 4],
    pub value: CUlaunchAttributeValue,
}

impl CUlaunchAttribute {
    #[inline]
    pub fn programmatic_stream_serialization() -> Self {
        let mut val = CUlaunchAttributeValue { raw: [0; 8] };
        val.programmatic_stream_serialization_allowed = 1;
        Self {
            id: CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION,
            pad: [0; 4],
            value: val,
        }
    }

    #[inline]
    pub fn cluster_dimension(x: u32, y: u32, z: u32) -> Self {
        let mut val = CUlaunchAttributeValue { raw: [0; 8] };
        val.cluster_dim = CUlaunchAttributeClusterDim { x, y, z };
        Self {
            id: CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION,
            pad: [0; 4],
            value: val,
        }
    }
}

#[repr(C)]
pub struct CUlaunchConfig {
    pub gridDimX: c_uint,
    pub gridDimY: c_uint,
    pub gridDimZ: c_uint,
    pub blockDimX: c_uint,
    pub blockDimY: c_uint,
    pub blockDimZ: c_uint,
    pub sharedMemBytes: c_uint,
    pub _pad0: c_uint,
    pub hStream: CUstream,
    pub attrs: *mut CUlaunchAttribute,
    pub numAttrs: c_uint,
    pub _pad1: c_uint,
}

#[cfg(unix)]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

const RTLD_NOW: c_int = crate::generated_spec::POSIX_RTLD_NOW_1565_SSOT;
#[cfg(target_os = "linux")]
const RTLD_GLOBAL: c_int = crate::generated_spec::POSIX_RTLD_GLOBAL_LINUX_1565_SSOT;
#[cfg(all(unix, not(target_os = "linux")))]
const RTLD_GLOBAL: c_int = crate::generated_spec::POSIX_RTLD_GLOBAL_MACOS_1565_SSOT;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CUuuid {
    pub bytes: [u8; 16],
}

fn format_cuda_uuid(u: &CUuuid) -> String {
    let b = &u.bytes;
    format!(
        "GPU-{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]
    )
}

#[cfg(unix)]
unsafe fn open_first_lib_with_path<'a>(
    candidates: &[&'a str],
) -> Result<(*mut c_void, &'a str), String> {
    for &path in candidates {
        let Ok(cstr) = CString::new(path) else {
            continue;
        };
        let h = unsafe { dlopen(cstr.as_ptr(), RTLD_NOW) };
        if !h.is_null() {
            return Ok((h, path));
        }
    }
    Err(format!("unable to dlopen any of {candidates:?}"))
}

#[cfg(not(unix))]
unsafe fn open_first_lib_with_path<'a>(
    _candidates: &[&'a str],
) -> Result<(*mut c_void, &'a str), String> {
    Err("dynamic CUDA FFI is only supported on Unix/Linux hosts".into())
}

unsafe fn open_first_lib(candidates: &[&str]) -> Result<*mut c_void, String> {
    unsafe { open_first_lib_with_path(candidates).map(|(h, _)| h) }
}

#[cfg(unix)]
unsafe fn load_sym<T: Copy>(handle: *mut c_void, name: &str) -> Result<T, String> {
    let cstr = CString::new(name).unwrap();
    let ptr = unsafe { dlsym(handle, cstr.as_ptr()) };
    if ptr.is_null() {
        return Err(format!("missing symbol `{name}`"));
    }
    Ok(unsafe { core::mem::transmute_copy(&ptr) })
}

#[cfg(not(unix))]
unsafe fn load_sym<T: Copy>(_handle: *mut c_void, name: &str) -> Result<T, String> {
    Err(format!("missing symbol `{name}` on non-Unix"))
}

pub struct CudaApi {
    pub cuInit: unsafe extern "C" fn(c_uint) -> CUresult,
    pub cuDeviceGet: unsafe extern "C" fn(*mut CUdevice, c_int) -> CUresult,
    pub cuDeviceGetName: unsafe extern "C" fn(*mut c_char, c_int, CUdevice) -> CUresult,
    pub cuDeviceGetAttribute: Option<unsafe extern "C" fn(*mut c_int, c_int, CUdevice) -> CUresult>,
    pub cuDeviceGetUuid: Option<unsafe extern "C" fn(*mut CUuuid, CUdevice) -> CUresult>,
    pub cuCtxCreate_v2: unsafe extern "C" fn(*mut CUcontext, c_uint, CUdevice) -> CUresult,
    pub cuCtxDestroy_v2: unsafe extern "C" fn(CUcontext) -> CUresult,
    pub cuCtxSetCurrent: unsafe extern "C" fn(CUcontext) -> CUresult,
    pub cuMemGetInfo_v2: unsafe extern "C" fn(*mut usize, *mut usize) -> CUresult,
    pub cuMemAlloc_v2: unsafe extern "C" fn(*mut CUdeviceptr, usize) -> CUresult,
    pub cuMemFree_v2: unsafe extern "C" fn(CUdeviceptr) -> CUresult,
    pub cuMemsetD8_v2: unsafe extern "C" fn(CUdeviceptr, u8, usize) -> CUresult,
    pub cuMemsetD8Async: unsafe extern "C" fn(CUdeviceptr, u8, usize, CUstream) -> CUresult,
    pub cuMemsetD32Async: unsafe extern "C" fn(CUdeviceptr, u32, usize, CUstream) -> CUresult,
    pub cuMemHostAlloc: unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> CUresult,
    pub cuMemFreeHost: unsafe extern "C" fn(*mut c_void) -> CUresult,
    pub cuMemHostRegister_v2: Option<unsafe extern "C" fn(*mut c_void, usize, c_uint) -> CUresult>,
    pub cuMemHostUnregister: Option<unsafe extern "C" fn(*mut c_void) -> CUresult>,
    pub cuMemHostGetDevicePointer_v2:
        unsafe extern "C" fn(*mut CUdeviceptr, *mut c_void, c_uint) -> CUresult,
    pub cuMemcpyHtoD_v2: unsafe extern "C" fn(CUdeviceptr, *const c_void, usize) -> CUresult,
    pub cuMemcpyDtoH_v2: unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize) -> CUresult,
    pub cuMemcpyHtoDAsync_v2:
        unsafe extern "C" fn(CUdeviceptr, *const c_void, usize, CUstream) -> CUresult,
    pub cuMemcpyDtoHAsync_v2:
        unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize, CUstream) -> CUresult,
    pub cuMemcpyDtoDAsync_v2:
        unsafe extern "C" fn(CUdeviceptr, CUdeviceptr, usize, CUstream) -> CUresult,
    /// CUDA 13.0+ Driver API `cuMemcpyBatchAsync_v2` (8 args, no `failIdx`, `#1385`).
    pub cuMemcpyBatchAsync_v2: Option<
        unsafe extern "C" fn(
            *mut CUdeviceptr,
            *mut CUdeviceptr,
            *mut usize,
            usize,
            *mut CUmemcpyAttributes,
            *mut usize,
            usize,
            CUstream,
        ) -> CUresult,
    >,
    /// CUDA 12.8..12.9 Driver API `cuMemcpyBatchAsync` (9 args, with `failIdx`, `#1385`).
    pub cuMemcpyBatchAsync: Option<
        unsafe extern "C" fn(
            *mut CUdeviceptr,
            *mut CUdeviceptr,
            *mut usize,
            usize,
            *mut CUmemcpyAttributes,
            *mut usize,
            usize,
            *mut usize,
            CUstream,
        ) -> CUresult,
    >,
    pub cuModuleLoadData: unsafe extern "C" fn(*mut CUmodule, *const c_void) -> CUresult,
    pub cuModuleGetFunction:
        unsafe extern "C" fn(*mut CUfunction, CUmodule, *const c_char) -> CUresult,
    pub cuFuncSetAttribute: unsafe extern "C" fn(CUfunction, c_int, c_int) -> CUresult,
    pub cuLaunchKernel: unsafe extern "C" fn(
        CUfunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        CUstream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CUresult,
    pub cuLaunchKernelEx: Option<
        unsafe extern "C" fn(
            *const CUlaunchConfig,
            CUfunction,
            *mut *mut c_void,
            *mut *mut c_void,
        ) -> CUresult,
    >,
    pub cuOccupancyMaxActiveClusters:
        Option<unsafe extern "C" fn(*mut c_int, CUfunction, *const CUlaunchConfig) -> CUresult>,
    pub cuStreamIsCapturing: Option<unsafe extern "C" fn(CUstream, *mut c_int) -> CUresult>,
    pub cuStreamCreate: unsafe extern "C" fn(*mut CUstream, c_uint) -> CUresult,
    pub cuStreamDestroy_v2: Option<unsafe extern "C" fn(CUstream) -> CUresult>,
    pub cuStreamSynchronize: unsafe extern "C" fn(CUstream) -> CUresult,
    pub cuEventCreate: unsafe extern "C" fn(*mut CUevent, c_uint) -> CUresult,
    pub cuEventRecord: unsafe extern "C" fn(CUevent, CUstream) -> CUresult,
    pub cuEventQuery: unsafe extern "C" fn(CUevent) -> CUresult,
    pub cuEventElapsedTime: Option<unsafe extern "C" fn(*mut f32, CUevent, CUevent) -> CUresult>,
    pub cuEventSynchronize: unsafe extern "C" fn(CUevent) -> CUresult,
    pub cuEventDestroy_v2: unsafe extern "C" fn(CUevent) -> CUresult,
    pub cuStreamWaitEvent: unsafe extern "C" fn(CUstream, CUevent, c_uint) -> CUresult,
    pub cuStreamBeginCapture_v2: unsafe extern "C" fn(CUstream, c_int) -> CUresult,
    pub cuStreamEndCapture: unsafe extern "C" fn(CUstream, *mut CUgraph) -> CUresult,
    pub cuGraphInstantiateWithFlags:
        unsafe extern "C" fn(*mut CUgraphExec, CUgraph, u64) -> CUresult,
    pub cuGraphLaunch: unsafe extern "C" fn(CUgraphExec, CUstream) -> CUresult,
    pub cuGraphExecDestroy: unsafe extern "C" fn(CUgraphExec) -> CUresult,
    pub cuGraphDestroy: unsafe extern "C" fn(CUgraph) -> CUresult,
    pub cuCtxSetLimit: Option<unsafe extern "C" fn(c_int, usize) -> CUresult>,
    pub cuCtxGetLimit: Option<unsafe extern "C" fn(*mut usize, c_int) -> CUresult>,
    // CUDA VMM API (`#808`, optional for CPU/macOS builds; present on Blackwell CUDA 13.x).
    pub cuMemGetAllocationGranularity:
        Option<unsafe extern "C" fn(*mut usize, *const CUmemAllocationProp, c_int) -> CUresult>,
    pub cuMemGetAllocationPropertiesFromHandle: Option<
        unsafe extern "C" fn(*mut CUmemAllocationProp, CUmemGenericAllocationHandle) -> CUresult,
    >,
    pub cuMemAddressReserve:
        Option<unsafe extern "C" fn(*mut CUdeviceptr, usize, usize, CUdeviceptr, u64) -> CUresult>,
    pub cuMemAddressFree: Option<unsafe extern "C" fn(CUdeviceptr, usize) -> CUresult>,
    pub cuMemCreate: Option<
        unsafe extern "C" fn(
            *mut CUmemGenericAllocationHandle,
            usize,
            *const CUmemAllocationProp,
            u64,
        ) -> CUresult,
    >,
    pub cuMemRelease: Option<unsafe extern "C" fn(CUmemGenericAllocationHandle) -> CUresult>,
    pub cuMemMap: Option<
        unsafe extern "C" fn(
            CUdeviceptr,
            usize,
            usize,
            CUmemGenericAllocationHandle,
            u64,
        ) -> CUresult,
    >,
    pub cuMemUnmap: Option<unsafe extern "C" fn(CUdeviceptr, usize) -> CUresult>,
    pub cuMemSetAccess:
        Option<unsafe extern "C" fn(CUdeviceptr, usize, *const CUmemAccessDesc, usize) -> CUresult>,
}

unsafe impl Send for CudaApi {}
unsafe impl Sync for CudaApi {}

pub fn check_cu(code: CUresult, op: &str) -> Result<(), String> {
    if code == CUDA_SUCCESS {
        Ok(())
    } else {
        Err(format!("CUDA error {code} in `{op}`"))
    }
}

pub struct CudaContextHandle {
    pub api: Arc<CudaApi>,
    pub device: CUdevice,
    pub ctx: CUcontext,
    pub device_name: String,
    pub device_uuid: String,
    pub l2_cache_bytes: usize,
    pub vmm_generic_compression_supported: bool,
    pub cluster_launch_supported: bool,
    pub vmm_comp_requested_granules: AtomicUsize,
    pub vmm_comp_granted_granules: AtomicUsize,
    pub compute_stream: CUstream,
    pub h2d_stream: CUstream,
}

/// Parse opt-in `LEANSONIC_VMM_COMP_GENERIC` (`1`/`true`/`on` -> `true`, default `false`, `#967`).
#[inline]
pub fn parse_vmm_comp_generic_env_967(raw: Option<&str>) -> bool {
    matches!(
        raw.map(str::trim),
        Some(s) if s == "1" || s.eq_ignore_ascii_case("true") || s.eq_ignore_ascii_case("on")
    )
}

unsafe impl Send for CudaContextHandle {}
unsafe impl Sync for CudaContextHandle {}

impl CudaContextHandle {
    pub fn init(device_ordinal: i32) -> Result<Arc<Self>, String> {
        let lib = unsafe {
            open_first_lib(&[
                "libcuda.so.1",
                "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
                "/usr/lib/wsl/lib/libcuda.so.1",
            ])?
        };
        let api = unsafe {
            let get_uuid = load_sym(lib, "cuDeviceGetUuid_v2")
                .or_else(|_| load_sym(lib, "cuDeviceGetUuid"))
                .ok();
            Arc::new(CudaApi {
                cuInit: load_sym(lib, "cuInit")?,
                cuDeviceGet: load_sym(lib, "cuDeviceGet")?,
                cuDeviceGetName: load_sym(lib, "cuDeviceGetName")?,
                cuDeviceGetAttribute: load_sym(lib, "cuDeviceGetAttribute").ok(),
                cuDeviceGetUuid: get_uuid,
                cuCtxCreate_v2: load_sym(lib, "cuCtxCreate_v2")?,
                cuCtxDestroy_v2: load_sym(lib, "cuCtxDestroy_v2")?,
                cuCtxSetCurrent: load_sym(lib, "cuCtxSetCurrent")?,
                cuMemGetInfo_v2: load_sym(lib, "cuMemGetInfo_v2")?,
                cuMemAlloc_v2: load_sym(lib, "cuMemAlloc_v2")?,
                cuMemFree_v2: load_sym(lib, "cuMemFree_v2")?,
                cuMemsetD8_v2: load_sym(lib, "cuMemsetD8_v2")?,
                cuMemsetD8Async: load_sym(lib, "cuMemsetD8Async")?,
                cuMemsetD32Async: load_sym(lib, "cuMemsetD32Async")?,
                cuMemHostAlloc: load_sym(lib, "cuMemHostAlloc")?,
                cuMemFreeHost: load_sym(lib, "cuMemFreeHost")?,
                cuMemHostRegister_v2: load_sym(lib, "cuMemHostRegister_v2").ok(),
                cuMemHostUnregister: load_sym(lib, "cuMemHostUnregister").ok(),
                cuMemHostGetDevicePointer_v2: load_sym(lib, "cuMemHostGetDevicePointer_v2")?,
                cuMemcpyHtoD_v2: load_sym(lib, "cuMemcpyHtoD_v2")?,
                cuMemcpyDtoH_v2: load_sym(lib, "cuMemcpyDtoH_v2")?,
                cuMemcpyHtoDAsync_v2: load_sym(lib, "cuMemcpyHtoDAsync_v2")?,
                cuMemcpyDtoHAsync_v2: load_sym(lib, "cuMemcpyDtoHAsync_v2")?,
                cuMemcpyDtoDAsync_v2: load_sym(lib, "cuMemcpyDtoDAsync_v2")?,
                cuMemcpyBatchAsync_v2: load_sym(lib, "cuMemcpyBatchAsync_v2").ok(),
                cuMemcpyBatchAsync: load_sym(lib, "cuMemcpyBatchAsync").ok(),
                cuModuleLoadData: load_sym(lib, "cuModuleLoadData")?,
                cuModuleGetFunction: load_sym(lib, "cuModuleGetFunction")?,
                cuFuncSetAttribute: load_sym(lib, "cuFuncSetAttribute")?,
                cuLaunchKernel: load_sym(lib, "cuLaunchKernel")?,
                cuLaunchKernelEx: load_sym(lib, "cuLaunchKernelEx").ok(),
                cuOccupancyMaxActiveClusters: load_sym(lib, "cuOccupancyMaxActiveClusters").ok(),
                cuStreamIsCapturing: load_sym(lib, "cuStreamIsCapturing").ok(),
                cuStreamCreate: load_sym(lib, "cuStreamCreate")?,
                cuStreamDestroy_v2: load_sym(lib, "cuStreamDestroy_v2").ok(),
                cuStreamSynchronize: load_sym(lib, "cuStreamSynchronize")?,
                cuEventCreate: load_sym(lib, "cuEventCreate")?,
                cuEventRecord: load_sym(lib, "cuEventRecord")?,
                cuEventQuery: load_sym(lib, "cuEventQuery")?,
                cuEventElapsedTime: load_sym(lib, "cuEventElapsedTime").ok(),
                cuEventSynchronize: load_sym(lib, "cuEventSynchronize")?,
                cuEventDestroy_v2: load_sym(lib, "cuEventDestroy_v2")?,
                cuStreamWaitEvent: load_sym(lib, "cuStreamWaitEvent")?,
                cuStreamBeginCapture_v2: load_sym(lib, "cuStreamBeginCapture_v2")?,
                cuStreamEndCapture: load_sym(lib, "cuStreamEndCapture")?,
                cuGraphInstantiateWithFlags: load_sym(lib, "cuGraphInstantiateWithFlags")?,
                cuGraphLaunch: load_sym(lib, "cuGraphLaunch")?,
                cuGraphExecDestroy: load_sym(lib, "cuGraphExecDestroy")?,
                cuGraphDestroy: load_sym(lib, "cuGraphDestroy")?,
                cuCtxSetLimit: load_sym(lib, "cuCtxSetLimit").ok(),
                cuCtxGetLimit: load_sym(lib, "cuCtxGetLimit").ok(),
                cuMemGetAllocationGranularity: load_sym(lib, "cuMemGetAllocationGranularity").ok(),
                cuMemGetAllocationPropertiesFromHandle: load_sym(
                    lib,
                    "cuMemGetAllocationPropertiesFromHandle",
                )
                .ok(),
                cuMemAddressReserve: load_sym(lib, "cuMemAddressReserve").ok(),
                cuMemAddressFree: load_sym(lib, "cuMemAddressFree").ok(),
                cuMemCreate: load_sym(lib, "cuMemCreate").ok(),
                cuMemRelease: load_sym(lib, "cuMemRelease").ok(),
                cuMemMap: load_sym(lib, "cuMemMap").ok(),
                cuMemUnmap: load_sym(lib, "cuMemUnmap").ok(),
                cuMemSetAccess: load_sym(lib, "cuMemSetAccess").ok(),
            })
        };

        unsafe {
            check_cu((api.cuInit)(0), "cuInit")?;
            let mut dev: CUdevice = 0;
            check_cu((api.cuDeviceGet)(&mut dev, device_ordinal), "cuDeviceGet")?;
            let mut name_buf = [0u8; 128];
            check_cu(
                (api.cuDeviceGetName)(name_buf.as_mut_ptr().cast(), 128, dev),
                "cuDeviceGetName",
            )?;
            let nul = name_buf.iter().position(|&b| b == 0).unwrap_or(128);
            let device_name = String::from_utf8_lossy(&name_buf[..nul]).into_owned();
            let device_uuid = if let Some(uuid_fn) = api.cuDeviceGetUuid {
                let mut raw_uuid = CUuuid::default();
                if uuid_fn(&mut raw_uuid, dev) == CUDA_SUCCESS {
                    format_cuda_uuid(&raw_uuid)
                } else {
                    String::new()
                }
            } else {
                String::new()
            };

            let l2_cache_bytes = if let Some(attr_fn) = api.cuDeviceGetAttribute {
                let mut l2_raw: c_int = 0;
                if attr_fn(&mut l2_raw, CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, dev) == CUDA_SUCCESS
                    && l2_raw > 0
                {
                    l2_raw as usize
                } else {
                    48 << 20
                }
            } else {
                48 << 20
            };

            if let Some(attr_fn) = api.cuDeviceGetAttribute {
                let mut cc_maj: c_int = 0;
                let mut cc_min: c_int = 0;
                if attr_fn(
                    &mut cc_maj,
                    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                    dev,
                ) == CUDA_SUCCESS
                    && attr_fn(
                        &mut cc_min,
                        CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                        dev,
                    ) == CUDA_SUCCESS
                    && cc_maj == 12
                {
                    ACTIVE_BLACKWELL_MINOR.store(cc_min, Ordering::Relaxed);
                }
            }

            let mut ctx: CUcontext = core::ptr::null_mut();
            check_cu((api.cuCtxCreate_v2)(&mut ctx, 0, dev), "cuCtxCreate_v2")?;
            // Issue #655 Track 1: Reclaim +100–220 MiB of driver-reserved per-thread ABI stack
            // VRAM BEFORE stream creation, KV sizing, or CUDA Graph capture. All LeanSonic
            // kernels enforce `LOCAL: 0` / `STACK: 0` (0-ULP invariant).
            let stack_env = std::env::var("LEANSONIC_CUDA_STACK_BYTES").ok();
            if let (Some(target_bytes), Some(set_limit)) = (
                parse_cuda_stack_limit_bytes(stack_env.as_deref()),
                api.cuCtxSetLimit,
            ) {
                let mut free_before = 0usize;
                let mut total_before = 0usize;
                let _ = (api.cuMemGetInfo_v2)(&mut free_before, &mut total_before);
                let mut prev_limit = 0usize;
                if let Some(get_limit) = api.cuCtxGetLimit {
                    let _ = get_limit(&mut prev_limit, CU_LIMIT_STACK_SIZE);
                }
                if set_limit(CU_LIMIT_STACK_SIZE, target_bytes) == CUDA_SUCCESS {
                    let mut free_after = 0usize;
                    let mut total_after = 0usize;
                    let _ = (api.cuMemGetInfo_v2)(&mut free_after, &mut total_after);
                    let mut actual_limit = target_bytes;
                    if let Some(get_limit) = api.cuCtxGetLimit {
                        let _ = get_limit(&mut actual_limit, CU_LIMIT_STACK_SIZE);
                    }
                    let delta_mib =
                        free_after.saturating_sub(free_before) as f64 / (1024.0 * 1024.0);
                    eprintln!(
                        "[leansonic] CU_LIMIT_STACK_SIZE: {}B -> {}B (free VRAM +{:.1} MiB)",
                        prev_limit, actual_limit, delta_mib
                    );
                }
            }
            let vmm_generic_compression_supported = if let Some(attr_fn) = api.cuDeviceGetAttribute
            {
                let mut comp_raw: c_int = 0;
                attr_fn(
                    &mut comp_raw,
                    CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED,
                    dev,
                ) == CUDA_SUCCESS
                    && comp_raw != 0
            } else {
                false
            };

            let cluster_launch_supported = if let Some(attr_fn) = api.cuDeviceGetAttribute {
                let mut cl_raw: c_int = 0;
                attr_fn(&mut cl_raw, CU_DEVICE_ATTRIBUTE_CLUSTER_LAUNCH, dev) == CUDA_SUCCESS
                    && cl_raw != 0
            } else {
                false
            };

            let mut handle = Self {
                api,
                device: dev,
                ctx,
                device_name,
                device_uuid,
                l2_cache_bytes,
                vmm_generic_compression_supported,
                cluster_launch_supported,
                vmm_comp_requested_granules: AtomicUsize::new(0),
                vmm_comp_granted_granules: AtomicUsize::new(0),
                compute_stream: core::ptr::null_mut(),
                h2d_stream: core::ptr::null_mut(),
            };
            check_cu(
                (handle.api.cuStreamCreate)(&mut handle.compute_stream, CU_STREAM_NON_BLOCKING),
                "cuStreamCreate(compute)",
            )?;
            check_cu(
                (handle.api.cuStreamCreate)(&mut handle.h2d_stream, CU_STREAM_NON_BLOCKING),
                "cuStreamCreate(h2d)",
            )?;
            Ok(Arc::new(handle))
        }
    }

    pub fn bind_current(&self) -> Result<(), String> {
        unsafe { check_cu((self.api.cuCtxSetCurrent)(self.ctx), "cuCtxSetCurrent") }
    }

    /// Queries the maximum concurrent active clusters of size `(cluster_x, 1, 1)` on this GPU (`#1209`).
    /// Returns `0` when cluster launch or `cuOccupancyMaxActiveClusters` is unavailable.
    pub(crate) fn max_active_clusters(
        &self,
        func: CUfunction,
        cluster_x: u32,
        block_x: u32,
        dynamic_smem_bytes: u32,
    ) -> u32 {
        if !self.cluster_launch_supported || cluster_x < 2 {
            return 0;
        }
        let Some(occ_fn) = self.api.cuOccupancyMaxActiveClusters else {
            return 0;
        };
        let mut attr = CUlaunchAttribute::cluster_dimension(cluster_x, 1, 1);
        let cfg = CUlaunchConfig {
            gridDimX: cluster_x,
            gridDimY: 1,
            gridDimZ: 1,
            blockDimX: block_x,
            blockDimY: 1,
            blockDimZ: 1,
            sharedMemBytes: dynamic_smem_bytes,
            _pad0: 0,
            hStream: core::ptr::null_mut(),
            attrs: &mut attr,
            numAttrs: 1,
            _pad1: 0,
        };
        let mut num_clusters: c_int = 0;
        let rc = unsafe { occ_fn(&mut num_clusters, func, &cfg) };
        if rc == CUDA_SUCCESS && num_clusters > 0 {
            num_clusters as u32
        } else {
            0
        }
    }

    /// Returns `true` when `stream` is currently capturing a CUDA Graph (`#1209`).
    #[inline]
    #[allow(dead_code)]
    pub(crate) fn is_stream_capturing(&self, stream: CUstream) -> bool {
        let Some(cap_fn) = self.api.cuStreamIsCapturing else {
            return false;
        };
        let mut status: c_int = CU_STREAM_CAPTURE_STATUS_NONE;
        let rc = unsafe { cap_fn(stream, &mut status) };
        rc == CUDA_SUCCESS && status != CU_STREAM_CAPTURE_STATUS_NONE
    }

    pub fn device_attr(&self, attr: c_int) -> Option<i32> {
        let attr_fn = self.api.cuDeviceGetAttribute?;
        let mut raw: c_int = 0;
        let rc = unsafe { attr_fn(&mut raw, attr, self.device) };
        (rc == CUDA_SUCCESS).then_some(raw)
    }

    pub fn compute_capability(&self) -> Option<(i32, i32)> {
        let major = self.device_attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?;
        let minor = self.device_attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?;
        Some((major, minor))
    }

    pub fn mem_info(&self) -> Result<(usize, usize), String> {
        let mut free = 0usize;
        let mut total = 0usize;
        unsafe {
            check_cu(
                (self.api.cuMemGetInfo_v2)(&mut free, &mut total),
                "cuMemGetInfo_v2",
            )?;
        }
        Ok((free, total))
    }

    /// Query the active `CU_LIMIT_STACK_SIZE` (bytes/thread) for this CUDA context (#655).
    pub fn stack_limit_bytes(&self) -> Option<usize> {
        let get_limit = self.api.cuCtxGetLimit?;
        let mut val = 0usize;
        let rc = unsafe { get_limit(&mut val, CU_LIMIT_STACK_SIZE) };
        (rc == CUDA_SUCCESS).then_some(val)
    }

    pub fn sync_compute(&self) -> Result<(), String> {
        unsafe {
            check_cu(
                (self.api.cuStreamSynchronize)(self.compute_stream),
                "cuStreamSynchronize(compute)",
            )
        }
    }

    pub(crate) fn sync_stream(&self, stream: CUstream) -> Result<(), String> {
        unsafe {
            check_cu(
                (self.api.cuStreamSynchronize)(stream),
                "cuStreamSynchronize",
            )
        }
    }

    pub fn sync_h2d(&self) -> Result<(), String> {
        unsafe {
            check_cu(
                (self.api.cuStreamSynchronize)(self.h2d_stream),
                "cuStreamSynchronize(h2d)",
            )
        }
    }

    /// Returns the minimum CUDA VMM physical allocation granule size in bytes (typically `2 MiB`
    /// on Blackwell / CUDA 13.x), or `None` when VMM is unsupported on this device/driver (`#808`).
    pub fn vmm_granule_bytes(&self) -> Option<usize> {
        let attr_fn = self.api.cuDeviceGetAttribute?;
        let gran_fn = self.api.cuMemGetAllocationGranularity?;
        self.api.cuMemAddressReserve?;
        self.api.cuMemAddressFree?;
        self.api.cuMemCreate?;
        self.api.cuMemRelease?;
        self.api.cuMemMap?;
        self.api.cuMemUnmap?;
        self.api.cuMemSetAccess?;
        let mut supported: c_int = 0;
        let rc = unsafe {
            attr_fn(
                &mut supported,
                CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
                self.device,
            )
        };
        if rc != CUDA_SUCCESS || supported == 0 {
            return None;
        }
        let base_prop = self.vmm_alloc_prop_with_compression(CU_MEM_ALLOCATION_COMP_NONE);
        let mut base_gran: usize = 0;
        let grc = unsafe { gran_fn(&mut base_gran, &base_prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) };
        if grc != CUDA_SUCCESS || base_gran == 0 || !base_gran.is_power_of_two() {
            return None;
        }
        let comp_type = self.selected_vmm_compression_type();
        if comp_type == CU_MEM_ALLOCATION_COMP_NONE {
            return Some(base_gran);
        }
        let comp_prop = self.vmm_alloc_prop_with_compression(comp_type);
        let mut comp_gran: usize = 0;
        let cgrc = unsafe { gran_fn(&mut comp_gran, &comp_prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) };
        if cgrc == CUDA_SUCCESS && comp_gran > 0 && comp_gran.is_power_of_two() {
            Some(base_gran.max(comp_gran))
        } else {
            Some(base_gran)
        }
    }

    /// Select `CUmemAllocFlags.compression_type` via Lean 4 SSOT `select_vmm_compression_type_967_ir`
    /// (`#967`): fail-closed to `0` (`NONE`) unless single-GPU, `requested_handle_types == 0`,
    /// device attribute `107` (`GENERIC_COMPRESSION_SUPPORTED`) is non-zero, and opt-in
    /// `LEANSONIC_VMM_COMP_GENERIC=1` is set.
    #[inline]
    pub fn selected_vmm_compression_type(&self) -> u8 {
        let env_opt = parse_vmm_comp_generic_env_967(
            std::env::var("LEANSONIC_VMM_COMP_GENERIC").ok().as_deref(),
        );
        crate::generated_low_ir::select_vmm_compression_type_967_ir(
            true,
            0,
            self.vmm_generic_compression_supported,
            env_opt,
        ) as u8
    }

    /// Telemetry snapshot `(requested_granules, granted_granules)` for `#967` VMM generic compression.
    #[inline]
    pub fn vmm_compression_telemetry(&self) -> (usize, usize) {
        (
            self.vmm_comp_requested_granules.load(Ordering::Relaxed),
            self.vmm_comp_granted_granules.load(Ordering::Relaxed),
        )
    }

    #[inline]
    pub(crate) fn vmm_alloc_prop(&self) -> CUmemAllocationProp {
        self.vmm_alloc_prop_with_compression(self.selected_vmm_compression_type())
    }

    #[inline]
    pub(crate) fn vmm_alloc_prop_with_compression(
        &self,
        compression_type: u8,
    ) -> CUmemAllocationProp {
        CUmemAllocationProp {
            alloc_type: CU_MEM_ALLOCATION_TYPE_PINNED,
            requested_handle_types: 0,
            location: CUmemLocation {
                loc_type: CU_MEM_LOCATION_TYPE_DEVICE,
                id: self.device,
            },
            win32_handle_meta_data: core::ptr::null_mut(),
            alloc_flags: CUmemAllocFlags {
                compression_type,
                gpu_direct_rdma_capable: 0,
                usage: 0,
                reserved: [0; 4],
            },
        }
    }
}

/// Reference-counted CUDA VMM physical allocation granule (`#808`, `#967`).
/// Releases the underlying `CUmemGenericAllocationHandle` via `cuMemRelease` when the final
/// `Arc<VmmGranule>` across all sharing slots is dropped.
pub struct VmmGranule {
    ctx: Arc<CudaContextHandle>,
    handle: CUmemGenericAllocationHandle,
    size: usize,
    granted_compression_type: u8,
}

impl VmmGranule {
    pub fn alloc(ctx: &Arc<CudaContextHandle>, size: usize) -> Result<Arc<Self>, String> {
        let create_fn = ctx
            .api
            .cuMemCreate
            .ok_or_else(|| "CUDA VMM cuMemCreate unavailable".to_string())?;
        let prop = ctx.vmm_alloc_prop();
        let requested_comp = prop.alloc_flags.compression_type;
        if requested_comp != CU_MEM_ALLOCATION_COMP_NONE {
            ctx.vmm_comp_requested_granules
                .fetch_add(1, Ordering::Relaxed);
        }
        let mut handle: CUmemGenericAllocationHandle = 0;
        unsafe {
            check_cu(create_fn(&mut handle, size, &prop, 0), "cuMemCreate")?;
        }
        let mut granted_compression_type = CU_MEM_ALLOCATION_COMP_NONE;
        if let Some(get_props) = ctx.api.cuMemGetAllocationPropertiesFromHandle {
            let mut out_prop = ctx.vmm_alloc_prop_with_compression(CU_MEM_ALLOCATION_COMP_NONE);
            let rc = unsafe { get_props(&mut out_prop, handle) };
            if rc == CUDA_SUCCESS {
                granted_compression_type = out_prop.alloc_flags.compression_type;
            }
        }
        if granted_compression_type != CU_MEM_ALLOCATION_COMP_NONE {
            ctx.vmm_comp_granted_granules
                .fetch_add(1, Ordering::Relaxed);
        }
        Ok(Arc::new(Self {
            ctx: Arc::clone(ctx),
            handle,
            size,
            granted_compression_type,
        }))
    }

    #[inline]
    pub fn handle(&self) -> CUmemGenericAllocationHandle {
        self.handle
    }

    #[inline]
    pub fn size(&self) -> usize {
        self.size
    }

    /// Actual `compression_type` granted by the CUDA driver (`cuMemGetAllocationPropertiesFromHandle`, `#967`).
    #[inline]
    pub fn granted_compression_type(&self) -> u8 {
        self.granted_compression_type
    }
}

impl Drop for VmmGranule {
    fn drop(&mut self) {
        if let Some(rel_fn) = self.ctx.api.cuMemRelease {
            unsafe {
                let _ = rel_fn(self.handle);
            }
        }
    }
}

struct VmmMappedGranule {
    granule: Arc<VmmGranule>,
    read_only: bool,
}

/// Virtual-address-stable CUDA VMM Copy-on-Write buffer (`#808`).
///
/// Reserves a fixed contiguous device virtual address range `[ptr, ptr + reserved_bytes)` once via
/// `cuMemAddressReserve` and lazily backs individual `granule_size` (`2 MiB`) slots with
/// reference-counted [`VmmGranule`] physical handles. Leading immutable prefix granules are
/// multi-mapped `PROT_READ` across concurrent slots with `0 B` physical VRAM duplication.
pub struct VmmBuffer {
    ctx: Arc<CudaContextHandle>,
    pub ptr: CUdeviceptr,
    pub byte_len: usize,
    pub reserved_bytes: usize,
    pub granule_size: usize,
    slots: Vec<Option<VmmMappedGranule>>,
}

impl VmmBuffer {
    /// Reserves a contiguous VMM virtual address range for `byte_len` bytes with `0 B` initial
    /// physical VRAM committed (`demand-backed` granules).
    pub fn reserve(ctx: &Arc<CudaContextHandle>, byte_len: usize) -> Result<Self, String> {
        let granule_size = ctx
            .vmm_granule_bytes()
            .ok_or_else(|| "CUDA VMM unsupported on active device".to_string())?;
        let reserve_fn = ctx
            .api
            .cuMemAddressReserve
            .ok_or_else(|| "cuMemAddressReserve unavailable".to_string())?;
        let n_granules = byte_len.max(1).div_ceil(granule_size);
        let reserved_bytes = n_granules
            .checked_mul(granule_size)
            .ok_or_else(|| "VmmBuffer reserved_bytes overflow".to_string())?;
        let (res_sz, res_al) = crate::ffi_borrow::checked_vmm_reserve_ffi_args(
            reserved_bytes,
            granule_size,
            "cuMemAddressReserve",
        )?;
        let mut ptr: CUdeviceptr = 0;
        unsafe {
            check_cu(
                reserve_fn(&mut ptr, res_sz, res_al, 0, 0),
                "cuMemAddressReserve",
            )?;
        }
        let mut slots = Vec::with_capacity(n_granules);
        slots.resize_with(n_granules, || None);
        Ok(Self {
            ctx: Arc::clone(ctx),
            ptr,
            byte_len,
            reserved_bytes,
            granule_size,
            slots,
        })
    }

    fn set_access_range(
        &self,
        start_granule: usize,
        count: usize,
        flags: c_int,
    ) -> Result<(), String> {
        if count == 0 {
            return Ok(());
        }
        let set_fn = self
            .ctx
            .api
            .cuMemSetAccess
            .ok_or_else(|| "cuMemSetAccess unavailable".to_string())?;
        let desc = CUmemAccessDesc {
            location: CUmemLocation {
                loc_type: CU_MEM_LOCATION_TYPE_DEVICE,
                id: self.ctx.device,
            },
            flags,
        };
        let va = self.ptr + (start_granule * self.granule_size) as u64;
        let len = count * self.granule_size;
        unsafe { check_cu(set_fn(va, len, &desc, 1), "cuMemSetAccess") }
    }

    fn unmap_granule(&mut self, g: usize) -> Result<(), String> {
        if self.slots[g].is_none() {
            return Ok(());
        }
        let unmap_fn = self
            .ctx
            .api
            .cuMemUnmap
            .ok_or_else(|| "cuMemUnmap unavailable".to_string())?;
        let va = self.ptr + (g * self.granule_size) as u64;
        unsafe {
            check_cu(unmap_fn(va, self.granule_size), "cuMemUnmap")?;
        }
        self.slots[g] = None;
        Ok(())
    }

    fn map_new_rw_zeroed(&mut self, g: usize) -> Result<(), String> {
        let map_fn = self
            .ctx
            .api
            .cuMemMap
            .ok_or_else(|| "cuMemMap unavailable".to_string())?;
        let granule = VmmGranule::alloc(&self.ctx, self.granule_size)?;
        let va = self.ptr + (g * self.granule_size) as u64;
        let (map_va, map_sz, map_h) = crate::ffi_borrow::checked_vmm_map_ffi_args(
            va,
            self.granule_size,
            self.granule_size,
            granule.handle(),
            "cuMemMap(rw)",
        )?;
        unsafe {
            check_cu(map_fn(map_va, map_sz, 0, map_h, 0), "cuMemMap(rw)")?;
        }
        self.set_access_range(g, 1, CU_MEM_ACCESS_FLAGS_PROT_READWRITE)?;
        let (z_va, z_sz) = crate::ffi_borrow::checked_memset_d8_ffi_args(
            va,
            self.granule_size,
            "cuMemsetD8_v2(vmm_new)",
        )?;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemsetD8_v2)(z_va, 0, z_sz),
                "cuMemsetD8_v2(vmm_new)",
            )?;
            check_cu(
                (self.ctx.api.cuStreamSynchronize)(core::ptr::null_mut()),
                "cuStreamSynchronize(vmm_new)",
            )?;
        }
        self.slots[g] = Some(VmmMappedGranule {
            granule,
            read_only: false,
        });
        Ok(())
    }

    fn privatize_single_granule(
        &mut self,
        g: usize,
        preserve_prefix_bytes: usize,
    ) -> Result<bool, String> {
        let stream = self.ctx.compute_stream;
        let Some(ref mut entry) = self.slots[g] else {
            return Ok(false);
        };
        if !entry.read_only {
            return Ok(false);
        }
        // Zero-copy fast path (`#808` Theorem 25): sole remaining owner promotes RO -> RW in place!
        if cuda_vmm_sole_owner_promote_1170_ir(
            entry.read_only,
            Arc::strong_count(&entry.granule) as u64,
        ) {
            self.set_access_range(g, 1, CU_MEM_ACCESS_FLAGS_PROT_READWRITE)?;
            if let Some(ref mut e) = self.slots[g] {
                e.read_only = false;
            }
            return Ok(true);
        }
        // Shared granule CoW: allocate fresh physical granule, copy `[0, preserve_prefix_bytes)`
        // via temporary 1-granule scratch VA, then atomically re-map `self.ptr + g * G` as RW.
        let reserve_fn = self
            .ctx
            .api
            .cuMemAddressReserve
            .ok_or_else(|| "cuMemAddressReserve unavailable".to_string())?;
        let free_fn = self
            .ctx
            .api
            .cuMemAddressFree
            .ok_or_else(|| "cuMemAddressFree unavailable".to_string())?;
        let map_fn = self
            .ctx
            .api
            .cuMemMap
            .ok_or_else(|| "cuMemMap unavailable".to_string())?;
        let unmap_fn = self
            .ctx
            .api
            .cuMemUnmap
            .ok_or_else(|| "cuMemUnmap unavailable".to_string())?;
        let set_fn = self
            .ctx
            .api
            .cuMemSetAccess
            .ok_or_else(|| "cuMemSetAccess unavailable".to_string())?;

        let new_granule = VmmGranule::alloc(&self.ctx, self.granule_size)?;
        let va = self.ptr + (g * self.granule_size) as u64;
        let copy_len = preserve_prefix_bytes.min(self.granule_size);

        let mut scratch_va: CUdeviceptr = 0;
        let (sc_sz, sc_al) = crate::ffi_borrow::checked_vmm_reserve_ffi_args(
            self.granule_size,
            self.granule_size,
            "cuMemAddressReserve(cow_scratch)",
        )?;
        unsafe {
            check_cu(
                reserve_fn(&mut scratch_va, sc_sz, sc_al, 0, 0),
                "cuMemAddressReserve(cow_scratch)",
            )?;
        }
        let copy_res = (|| -> Result<(), String> {
            let desc_rw = CUmemAccessDesc {
                location: CUmemLocation {
                    loc_type: CU_MEM_LOCATION_TYPE_DEVICE,
                    id: self.ctx.device,
                },
                flags: CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
            };
            let (s_va, s_sz, s_h) = crate::ffi_borrow::checked_vmm_map_ffi_args(
                scratch_va,
                self.granule_size,
                self.granule_size,
                new_granule.handle(),
                "cuMemMap(cow_scratch)",
            )?;
            unsafe {
                check_cu(map_fn(s_va, s_sz, 0, s_h, 0), "cuMemMap(cow_scratch)")?;
                check_cu(
                    set_fn(scratch_va, self.granule_size, &desc_rw, 1),
                    "cuMemSetAccess(cow_scratch)",
                )?;
                if cuda_vmm_needs_tail_zero_1170_ir(copy_len as u64, self.granule_size as u64) {
                    let (tz_va, tz_len) = crate::ffi_borrow::checked_memset_d8_ffi_args(
                        scratch_va + copy_len as u64,
                        self.granule_size - copy_len,
                        "cuMemsetD8_v2(cow_tail)",
                    )?;
                    check_cu(
                        (self.ctx.api.cuMemsetD8_v2)(tz_va, 0, tz_len),
                        "cuMemsetD8_v2(cow_tail)",
                    )?;
                    check_cu(
                        (self.ctx.api.cuStreamSynchronize)(core::ptr::null_mut()),
                        "cuStreamSynchronize(cow_tail)",
                    )?;
                }
                if cuda_range_non_empty_1170_ir(copy_len as u64) {
                    let (cp_dst, cp_src, cp_len) = crate::ffi_borrow::checked_dtod_ffi_args(
                        scratch_va,
                        va,
                        copy_len,
                        "cuMemcpyDtoDAsync(cow_preserve)",
                    )?;
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoDAsync_v2)(cp_dst, cp_src, cp_len, stream),
                        "cuMemcpyDtoDAsync(cow_preserve)",
                    )?;
                    check_cu(
                        (self.ctx.api.cuStreamSynchronize)(stream),
                        "cuStreamSynchronize(cow_preserve)",
                    )?;
                }
                check_cu(
                    unmap_fn(scratch_va, self.granule_size),
                    "cuMemUnmap(cow_scratch)",
                )?;
            }
            Ok(())
        })();
        unsafe {
            let _ = free_fn(scratch_va, self.granule_size);
        }
        copy_res?;

        self.unmap_granule(g)?;
        let (n_va, n_sz, n_h) = crate::ffi_borrow::checked_vmm_map_ffi_args(
            va,
            self.granule_size,
            self.granule_size,
            new_granule.handle(),
            "cuMemMap(cow_new)",
        )?;
        unsafe {
            check_cu(map_fn(n_va, n_sz, 0, n_h, 0), "cuMemMap(cow_new)")?;
        }
        self.set_access_range(g, 1, CU_MEM_ACCESS_FLAGS_PROT_READWRITE)?;
        self.slots[g] = Some(VmmMappedGranule {
            granule: new_granule,
            read_only: false,
        });
        Ok(true)
    }

    /// Ensures every granule overlapping `[start_byte, end_byte)` is mapped private RW.
    /// O(1) zero-CUDA-call fast path when the range is already backed RW.
    pub fn ensure_rw_range(&mut self, start_byte: usize, end_byte: usize) -> Result<(), String> {
        let clamped_end = end_byte.min(self.byte_len);
        if !cuda_idx_in_bounds_1170_ir(start_byte as u64, clamped_end as u64) {
            return Ok(());
        }
        let g0 = start_byte / self.granule_size;
        let g1 = (clamped_end - 1) / self.granule_size;
        // Fast path: check if all granules in `[g0..=g1]` are already RW without touching CUDA.
        let mut all_rw = true;
        let mut g_chk = g0;
        while cuda_u64_le_1170_ir(g_chk as u64, g1 as u64) {
            if self.slots[g_chk].as_ref().is_none_or(|m| m.read_only) {
                all_rw = false;
                break;
            }
            g_chk += 1;
        }
        if all_rw {
            return Ok(());
        }
        let mut g = g0;
        while cuda_u64_le_1170_ir(g as u64, g1 as u64) {
            match &self.slots[g] {
                Some(m) if !m.read_only => {}
                Some(_) => {
                    let preserve = if cuda_u64_eq_1170_ir(g as u64, g0 as u64) {
                        start_byte % self.granule_size
                    } else {
                        0
                    };
                    self.privatize_single_granule(g, preserve)?;
                }
                None => {
                    self.map_new_rw_zeroed(g)?;
                }
            }
            g += 1;
        }
        Ok(())
    }

    /// Multi-maps leading completely-immutable granules `0..floor(prefix_bytes / G)` from `src`
    /// onto `self` with `CU_MEM_ACCESS_FLAGS_PROT_READ` (`0 B` duplicated VRAM, `0 B` D2D copy),
    /// copies only the partial boundary granule tail `prefix_bytes % G` into a private RW granule,
    /// and unmaps unused tail granules beyond the prefix (`#808`).
    pub fn share_prefix_from(
        &mut self,
        src: &mut VmmBuffer,
        prefix_bytes: usize,
    ) -> Result<usize, String> {
        let stream = self.ctx.compute_stream;
        if !cuda_u64_eq_1170_ir(self.granule_size as u64, src.granule_size as u64) {
            return Err("VmmBuffer::share_prefix_from granule_size mismatch".into());
        }
        let clamped = prefix_bytes.min(self.byte_len).min(src.byte_len);
        let n_ro = clamped / self.granule_size;
        let rem = clamped % self.granule_size;
        let map_fn = self
            .ctx
            .api
            .cuMemMap
            .ok_or_else(|| "cuMemMap unavailable".to_string())?;

        // 1. Ensure `src` has granules `0..n_ro` backed and mark them `PROT_READ` in one batch.
        let mut need_src_ro = false;
        let mut g = 0usize;
        while cuda_idx_in_bounds_1170_ir(g as u64, n_ro as u64) {
            if src.slots[g].is_none() {
                src.map_new_rw_zeroed(g)?;
            }
            if src.slots[g].as_ref().is_some_and(|m| !m.read_only) {
                need_src_ro = true;
            }
            g += 1;
        }
        if need_src_ro {
            src.set_access_range(0, n_ro, CU_MEM_ACCESS_FLAGS_PROT_READ)?;
            let mut g_ro = 0usize;
            while cuda_idx_in_bounds_1170_ir(g_ro as u64, n_ro as u64) {
                if let Some(ref mut m) = src.slots[g_ro] {
                    m.read_only = true;
                }
                g_ro += 1;
            }
        }

        // 2. Unmap any existing granules on `self` in `0..n_ro` and multi-map `src`'s handles.
        let mut g_map = 0usize;
        while cuda_idx_in_bounds_1170_ir(g_map as u64, n_ro as u64) {
            self.unmap_granule(g_map)?;
            let shared_gran = Arc::clone(&src.slots[g_map].as_ref().unwrap().granule);
            let va = self.ptr + (g_map * self.granule_size) as u64;
            let (sh_va, sh_sz, sh_h) = crate::ffi_borrow::checked_vmm_map_ffi_args(
                va,
                self.granule_size,
                self.granule_size,
                shared_gran.handle(),
                "cuMemMap(share_ro)",
            )?;
            unsafe {
                check_cu(map_fn(sh_va, sh_sz, 0, sh_h, 0), "cuMemMap(share_ro)")?;
            }
            self.slots[g_map] = Some(VmmMappedGranule {
                granule: shared_gran,
                read_only: true,
            });
            g_map += 1;
        }
        if cuda_range_non_empty_1170_ir(n_ro as u64) {
            self.set_access_range(0, n_ro, CU_MEM_ACCESS_FLAGS_PROT_READ)?;
        }

        // 3. Copy partial boundary granule `[n_ro * G .. n_ro * G + rem)` into private RW.
        let tail_start = if cuda_range_non_empty_1170_ir(rem as u64) {
            let g_b = n_ro;
            if src.slots[g_b].is_none() {
                src.map_new_rw_zeroed(g_b)?;
            }
            match &self.slots[g_b] {
                Some(m) if !m.read_only => {}
                Some(_) => {
                    self.unmap_granule(g_b)?;
                    self.map_new_rw_zeroed(g_b)?;
                }
                None => {
                    self.map_new_rw_zeroed(g_b)?;
                }
            }
            let off = (g_b * self.granule_size) as u64;
            let (bd_dst, bd_src, bd_len) = crate::ffi_borrow::checked_dtod_ffi_args(
                self.ptr + off,
                src.ptr + off,
                rem,
                "cuMemcpyDtoDAsync(vmm_boundary)",
            )?;
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyDtoDAsync_v2)(bd_dst, bd_src, bd_len, stream),
                    "cuMemcpyDtoDAsync(vmm_boundary)",
                )?;
            }
            n_ro + 1
        } else {
            n_ro
        };

        // 4. Unmap any stale granules beyond `tail_start` to keep physical VRAM strictly minimal.
        let mut g_tail = tail_start;
        while cuda_idx_in_bounds_1170_ir(g_tail as u64, self.slots.len() as u64) {
            self.unmap_granule(g_tail)?;
            g_tail += 1;
        }
        Ok(n_ro)
    }

    /// Copy-on-Write privatization for writes starting at `offset_bytes` (e.g. rewind/edit):
    /// preserves `[0, offset_bytes)` bit-identically and promotes sole-owner (`strong_count == 1`)
    /// granules with zero copies (`#808`).
    pub fn privatize_from(&mut self, offset_bytes: usize) -> Result<usize, String> {
        if offset_bytes >= self.byte_len {
            return Ok(0);
        }
        let g_start = offset_bytes / self.granule_size;
        let mut count = 0usize;
        for g in g_start..self.slots.len() {
            let preserve = if g == g_start {
                offset_bytes % self.granule_size
            } else {
                0
            };
            if self.privatize_single_granule(g, preserve)? {
                count += 1;
            }
        }
        Ok(count)
    }

    /// Allocates and maps one fresh RW physical granule without zero-initializing (`#1303` elastic
    /// expert cache — every slot is written via H2D before any kernel reads it).
    fn map_new_rw_uninit(&mut self, g: usize) -> Result<(), String> {
        let map_fn = self
            .ctx
            .api
            .cuMemMap
            .ok_or_else(|| "cuMemMap unavailable".to_string())?;
        let granule = VmmGranule::alloc(&self.ctx, self.granule_size)?;
        let va = self.ptr + (g * self.granule_size) as u64;
        let (u_va, u_sz, u_h) = crate::ffi_borrow::checked_vmm_map_ffi_args(
            va,
            self.granule_size,
            self.granule_size,
            granule.handle(),
            "cuMemMap(rw_uninit)",
        )?;
        unsafe {
            check_cu(map_fn(u_va, u_sz, 0, u_h, 0), "cuMemMap(rw_uninit)")?;
        }
        if let Err(e) = self.set_access_range(g, 1, CU_MEM_ACCESS_FLAGS_PROT_READWRITE) {
            if let Some(unmap_fn) = self.ctx.api.cuMemUnmap {
                unsafe {
                    let _ = unmap_fn(va, self.granule_size);
                }
            }
            return Err(e);
        }
        self.slots[g] = Some(VmmMappedGranule {
            granule,
            read_only: false,
        });
        Ok(())
    }

    /// Ensures `[0, end_bytes)` is physically mapped RW (uninitialized for newly mapped granules),
    /// rolling back any granules mapped in this call if `cuMemCreate`/`cuMemMap` fails (`#1303`).
    /// Returns the number of newly allocated physical bytes.
    pub fn ensure_mapped_rw_bytes_uninit(&mut self, end_bytes: usize) -> Result<usize, String> {
        let clamped = end_bytes.min(self.reserved_bytes);
        let target_g = if clamped == 0 {
            0
        } else {
            clamped.div_ceil(self.granule_size).min(self.slots.len())
        };
        let mut newly_mapped: Vec<usize> = Vec::new();
        for g in 0..target_g {
            if self.slots[g].is_none() {
                if let Err(e) = self.map_new_rw_uninit(g) {
                    for &rg in newly_mapped.iter().rev() {
                        let _ = self.unmap_granule(rg);
                    }
                    return Err(e);
                }
                newly_mapped.push(g);
            }
        }
        Ok(newly_mapped.len() * self.granule_size)
    }

    /// Unmaps and physically releases every granule at or beyond `ceil(keep_bytes / granule_size)`,
    /// immediately returning physical VRAM to the CUDA driver / OS (`#1303`).
    /// Returns the number of physical bytes released.
    pub fn trim_to_bytes(&mut self, keep_bytes: usize) -> Result<usize, String> {
        let keep_g = if keep_bytes == 0 {
            0
        } else {
            keep_bytes.div_ceil(self.granule_size).min(self.slots.len())
        };
        let mut freed_g = 0usize;
        for g in keep_g..self.slots.len() {
            if self.slots[g].is_some() {
                self.unmap_granule(g)?;
                freed_g += 1;
            }
        }
        Ok(freed_g * self.granule_size)
    }

    /// Total physical VRAM bytes currently mapped into this `VmmBuffer`.
    pub fn mapped_bytes(&self) -> usize {
        self.slots.iter().filter(|s| s.is_some()).count() * self.granule_size
    }

    /// Releases all shared read-only mappings on `pos = 0` reset without triggering CoW copies (`#808`).
    pub fn drop_shared(&mut self) -> Result<usize, String> {
        let mut dropped = 0usize;
        for g in 0..self.slots.len() {
            if self.slots[g].as_ref().is_some_and(|m| m.read_only) {
                self.unmap_granule(g)?;
                dropped += 1;
            }
        }
        Ok(dropped)
    }

    /// Unmaps and releases all physical granules (shared RO and private RW) while keeping the VA
    /// reservation intact (`#808`: returns idle extra-slot physical VRAM to the GPU immediately).
    pub fn release_all(&mut self) -> Result<usize, String> {
        let mut dropped = 0usize;
        for g in 0..self.slots.len() {
            if self.slots[g].is_some() {
                self.unmap_granule(g)?;
                dropped += 1;
            }
        }
        Ok(dropped)
    }

    /// Zeroes only the currently mapped RW sub-ranges intersecting `[start_byte, end_byte)`
    /// asynchronously on `stream` (never faults on unmapped or `PROT_READ` granules, and
    /// strictly FIFO-ordered on `CU_STREAM_NON_BLOCKING` without legacy Stream-0 races, `#1521`).
    ///
    /// # Safety
    /// `stream` must be a valid CUDA stream handle belonging to `self.ctx`.
    pub unsafe fn zero_mapped_rw_range_async(
        &self,
        start_byte: usize,
        end_byte: usize,
        stream: CUstream,
    ) -> Result<(), String> {
        let clamped_end = end_byte.min(self.byte_len);
        if !cuda_idx_in_bounds_1170_ir(start_byte as u64, clamped_end as u64) {
            return Ok(());
        }
        let g0 = start_byte / self.granule_size;
        let g1 = (clamped_end - 1) / self.granule_size;
        let mut g = g0;
        while cuda_u64_le_1170_ir(g as u64, g1 as u64) {
            if self.slots[g].as_ref().is_some_and(|m| !m.read_only) {
                let g_lo = g * self.granule_size;
                let g_hi = g_lo + self.granule_size;
                let lo = start_byte.max(g_lo);
                let hi = clamped_end.min(g_hi);
                if cuda_idx_in_bounds_1170_ir(lo as u64, hi as u64) {
                    let (z_ptr, z_len) = crate::ffi_borrow::checked_memset_d8_ffi_args(
                        self.ptr + lo as u64,
                        hi - lo,
                        "cuMemsetD8Async(vmm_rw_zero)",
                    )?;
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuMemsetD8Async)(z_ptr, 0, z_len, stream),
                            "cuMemsetD8Async(vmm_rw_zero)",
                        )?;
                    }
                }
            }
            g += 1;
        }
        Ok(())
    }

    /// Zeroes only the currently mapped RW sub-ranges intersecting `[start_byte, end_byte)`
    /// on `self.ctx.compute_stream` (`#1521`).
    pub fn zero_mapped_rw_range(&self, start_byte: usize, end_byte: usize) -> Result<(), String> {
        unsafe { self.zero_mapped_rw_range_async(start_byte, end_byte, self.ctx.compute_stream) }
    }

    /// Appends `(CUmemGenericAllocationHandle, granule_size)` for every mapped granule in `self`.
    pub fn collect_handles(&self, out: &mut Vec<(u64, usize)>) {
        for m in self.slots.iter().flatten() {
            out.push((m.granule.handle(), m.granule.size()));
        }
    }

    /// Returns `(mapped_granules, ro_granules)`.
    pub fn stats(&self) -> (usize, usize) {
        let mut mapped = 0usize;
        let mut ro = 0usize;
        for m in self.slots.iter().flatten() {
            mapped += 1;
            if m.read_only {
                ro += 1;
            }
        }
        (mapped, ro)
    }
}

impl Drop for VmmBuffer {
    fn drop(&mut self) {
        if let Some(unmap_fn) = self.ctx.api.cuMemUnmap {
            for g in 0..self.slots.len() {
                if self.slots[g].is_some() {
                    let va = self.ptr + (g * self.granule_size) as u64;
                    unsafe {
                        let _ = unmap_fn(va, self.granule_size);
                    }
                    self.slots[g] = None;
                }
            }
        }
        if let Some(free_fn) = self.ctx.api.cuMemAddressFree {
            if self.ptr != 0 {
                unsafe {
                    let _ = free_fn(self.ptr, self.reserved_bytes);
                }
            }
        }
    }
}

impl Drop for CudaContextHandle {
    fn drop(&mut self) {
        // The driver also releases the streams, modules and events owned by this context.
        unsafe { (self.api.cuCtxDestroy_v2)(self.ctx) };
    }
}

enum DeviceBufBacking {
    ArenaSlice(Arc<DeviceBuf>),
    VmmCow(Box<VmmBuffer>),
    /// Issue `#1567`: Zero-Copy `CU_MEMHOSTALLOC_DEVICEMAP` pinned host RAM mapped into GPU VA.
    PinnedHostMapped(#[allow(dead_code)] PinnedHostBuf),
}

pub struct DeviceBuf {
    ctx: Arc<CudaContextHandle>,
    pub ptr: CUdeviceptr,
    pub byte_len: usize,
    /// Optional arena slab or CUDA VMM CoW backing (`#772`, `#808`). Boxed behind `Option`
    /// so `sizeof(DeviceBuf)` remains `32 B` (`0 B` growth for non-VMM buffers).
    backing: Option<Box<DeviceBufBacking>>,
}

impl DeviceBuf {
    /// Allocate device memory without zero-filling (`cuMemAlloc_v2` only).
    /// Callers MUST overwrite the entire `[0..byte_len)` range before reading it on GPU.
    pub fn alloc_uninit(ctx: &Arc<CudaContextHandle>, byte_len: usize) -> Result<Self, String> {
        let alloc_len = byte_len.max(16);
        let mut ptr: CUdeviceptr = 0;
        unsafe {
            check_cu(
                (ctx.api.cuMemAlloc_v2)(&mut ptr, alloc_len),
                "cuMemAlloc_v2",
            )?;
        }
        Ok(Self {
            ctx: Arc::clone(ctx),
            ptr,
            byte_len,
            backing: None,
        })
    }

    /// Allocates a demand-backed CUDA VMM Copy-on-Write buffer (`#808`) when VMM is supported
    /// and `byte_len >= granule_size` (`2 MiB` on Blackwell), reserving fixed VA with `0 B`
    /// upfront physical VRAM. Falls back cleanly to [`Self::alloc_zeroed`] for sub-granule buffers
    /// or non-VMM drivers.
    pub fn alloc_vmm_cow_reserved(
        ctx: &Arc<CudaContextHandle>,
        byte_len: usize,
    ) -> Result<Self, String> {
        if let Some(gran) = ctx.vmm_granule_bytes() {
            if byte_len >= gran {
                let vmm = VmmBuffer::reserve(ctx, byte_len)?;
                let ptr = vmm.ptr;
                return Ok(Self {
                    ctx: Arc::clone(ctx),
                    ptr,
                    byte_len,
                    backing: Some(Box::new(DeviceBufBacking::VmmCow(Box::new(vmm)))),
                });
            }
        }
        Self::alloc_zeroed(ctx, byte_len)
    }

    /// Issue `#1567`: Allocate a Zero-Copy `CU_MEMHOSTALLOC_DEVICEMAP` pinned host buffer wrapped
    /// as a `DeviceBuf` (`0 B` GPU VRAM; device pointer accessible directly from GPU kernels).
    pub fn alloc_host_mapped_zeroed(
        ctx: &Arc<CudaContextHandle>,
        byte_len: usize,
    ) -> Result<Self, String> {
        let pinned = PinnedHostBuf::alloc_zeroed(ctx, byte_len)?;
        let ptr = pinned.dev_ptr;
        Ok(Self {
            ctx: Arc::clone(ctx),
            ptr,
            byte_len,
            backing: Some(Box::new(DeviceBufBacking::PinnedHostMapped(pinned))),
        })
    }

    #[inline]
    pub fn is_host_mapped(&self) -> bool {
        matches!(
            self.backing.as_deref(),
            Some(DeviceBufBacking::PinnedHostMapped(_))
        )
    }

    #[inline]
    fn vmm_ref(&self) -> Option<&VmmBuffer> {
        match self.backing.as_deref() {
            Some(DeviceBufBacking::VmmCow(v)) => Some(v),
            _ => None,
        }
    }

    #[inline]
    fn vmm_mut(&mut self) -> Option<&mut VmmBuffer> {
        match self.backing.as_deref_mut() {
            Some(DeviceBufBacking::VmmCow(v)) => Some(v),
            _ => None,
        }
    }

    #[inline]
    pub fn is_vmm_cow(&self) -> bool {
        self.vmm_ref().is_some()
    }

    /// Ensures `[start_byte, end_byte)` is backed RW on a VMM CoW buffer (no-op for regular `DeviceBuf`).
    #[inline]
    pub fn vmm_ensure_rw_range(
        &mut self,
        start_byte: usize,
        end_byte: usize,
    ) -> Result<(), String> {
        if let Some(vmm) = self.vmm_mut() {
            vmm.ensure_rw_range(start_byte, end_byte)?;
        }
        Ok(())
    }

    /// Shares immutable prefix `[0, prefix_bytes)` from `src` into `self` via read-only VMM
    /// multi-mapping (`#808`). Returns `Ok(Some(n_ro_granules))` when both are VMM-backed, or
    /// `Ok(None)` if either buffer is non-VMM (caller falls back to `cuMemcpyDtoDAsync_v2`).
    pub fn vmm_share_prefix_from(
        &mut self,
        src: &mut DeviceBuf,
        prefix_bytes: usize,
    ) -> Result<Option<usize>, String> {
        match (self.vmm_mut(), src.vmm_mut()) {
            (Some(dst_vmm), Some(src_vmm)) => {
                Ok(Some(dst_vmm.share_prefix_from(src_vmm, prefix_bytes)?))
            }
            _ => Ok(None),
        }
    }

    /// Copy-on-Write privatization from `offset_bytes` onward (`#808`, no-op for non-VMM).
    pub fn vmm_privatize_from(&mut self, offset_bytes: usize) -> Result<usize, String> {
        if let Some(vmm) = self.vmm_mut() {
            return vmm.privatize_from(offset_bytes);
        }
        Ok(0)
    }

    /// Promotes a standalone read-only GPU buffer in-place to an `Arc`-backed shared owner
    /// and returns a zero-copy alias pointing to the exact same `CUdeviceptr` (`#1773`).
    /// Safe under `Drop`: `cuMemFree_v2` executes exactly once when the final alias drops.
    /// Fails closed on mutable `VmmCow` buffers.
    pub fn alias_readonly_shared(&mut self) -> Result<Self, String> {
        if matches!(self.backing.as_deref(), Some(DeviceBufBacking::VmmCow(_))) {
            return Err("cannot alias mutable VmmCow DeviceBuf as read-only weight".to_string());
        }
        if !matches!(
            self.backing.as_deref(),
            Some(DeviceBufBacking::ArenaSlice(_))
        ) {
            let owned = Self {
                ctx: Arc::clone(&self.ctx),
                ptr: self.ptr,
                byte_len: self.byte_len,
                backing: self.backing.take(),
            };
            self.backing = Some(Box::new(DeviceBufBacking::ArenaSlice(Arc::new(owned))));
        }
        let Some(DeviceBufBacking::ArenaSlice(owner)) = self.backing.as_deref() else {
            unreachable!();
        };
        Ok(Self {
            ctx: Arc::clone(&self.ctx),
            ptr: self.ptr,
            byte_len: self.byte_len,
            backing: Some(Box::new(DeviceBufBacking::ArenaSlice(Arc::clone(owner)))),
        })
    }

    /// Unmaps shared read-only granules on `pos = 0` reset (`#808`, zero CoW copies).
    pub fn vmm_drop_shared(&mut self) -> Result<usize, String> {
        if let Some(vmm) = self.vmm_mut() {
            return vmm.drop_shared();
        }
        Ok(0)
    }

    /// Unmaps all physical granules on idle extra-slot `pos = 0` reset (`#808`).
    pub fn vmm_release_all(&mut self) -> Result<usize, String> {
        if let Some(vmm) = self.vmm_mut() {
            return vmm.release_all();
        }
        Ok(0)
    }

    /// Ensures `[0, end_bytes)` is physically mapped RW on an elastic VMM buffer (`#1303`).
    /// Returns newly allocated physical bytes (0 for non-VMM buffers).
    pub fn vmm_ensure_mapped_rw_bytes_uninit(&mut self, end_bytes: usize) -> Result<usize, String> {
        if let Some(vmm) = self.vmm_mut() {
            return vmm.ensure_mapped_rw_bytes_uninit(end_bytes);
        }
        Ok(0)
    }

    /// Physically unmaps and releases tail VMM granules beyond `keep_bytes` back to the OS (`#1303`).
    /// Returns released physical bytes (0 for non-VMM buffers).
    pub fn vmm_trim_to_bytes(&mut self, keep_bytes: usize) -> Result<usize, String> {
        if let Some(vmm) = self.vmm_mut() {
            return vmm.trim_to_bytes(keep_bytes);
        }
        Ok(0)
    }

    /// Returns physical VRAM bytes currently backing this buffer (mapped VMM bytes or `byte_len`).
    pub fn physical_vram_bytes(&self) -> usize {
        if let Some(vmm) = self.vmm_ref() {
            vmm.mapped_bytes()
        } else {
            self.byte_len
        }
    }

    /// Zeroes mapped RW sub-ranges within `[start_byte, end_byte)` asynchronously on `stream`
    /// (`#1521`: strictly ordered on `CU_STREAM_NON_BLOCKING`, zero legacy Stream-0 race).
    ///
    /// # Safety
    /// `stream` must be a valid CUDA stream handle belonging to `self.ctx`.
    pub unsafe fn zero_rw_range_async(
        &self,
        start_byte: usize,
        end_byte: usize,
        stream: CUstream,
    ) -> Result<(), String> {
        if let Some(vmm) = self.vmm_ref() {
            return unsafe { vmm.zero_mapped_rw_range_async(start_byte, end_byte, stream) };
        }
        let clamped_end = end_byte.min(self.byte_len);
        if start_byte >= clamped_end {
            return Ok(());
        }
        let (z_ptr, z_len) = crate::ffi_borrow::checked_memset_d8_ffi_args(
            self.ptr + start_byte as u64,
            clamped_end - start_byte,
            "cuMemsetD8Async(zero_rw_range)",
        )?;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemsetD8Async)(z_ptr, 0, z_len, stream),
                "cuMemsetD8Async(zero_rw_range)",
            )
        }
    }

    /// Bounds- and 4-byte-alignment-checked 32-bit pattern fill on `stream` (`#1686`).
    ///
    /// # Safety
    /// `stream` must be a valid CUDA stream handle belonging to `self.ctx`.
    pub unsafe fn memset_d32_async(
        &self,
        offset_bytes: usize,
        pattern: u32,
        elem_count: usize,
        stream: CUstream,
    ) -> Result<(), String> {
        let byte_len = elem_count
            .checked_mul(4)
            .ok_or_else(|| "DeviceBuf::memset_d32_async byte_len overflow".to_string())?;
        let dst_base =
            self.checked_dma_ptr(offset_bytes, byte_len, "DeviceBuf::memset_d32_async")?;
        if elem_count == 0 {
            return Ok(());
        }
        let (d_ptr, n_elems) = crate::ffi_borrow::checked_memset_d32_ffi_args(
            dst_base,
            elem_count,
            "cuMemsetD32Async",
        )?;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemsetD32Async)(d_ptr, pattern, n_elems, stream),
                "cuMemsetD32Async",
            )
        }
    }

    /// Zeroes mapped RW sub-ranges within `[start_byte, end_byte)` on `self.ctx.compute_stream`
    /// (`#1521`: eliminates legacy Stream-0 vs `CU_STREAM_NON_BLOCKING` race).
    pub fn zero_rw_range(&self, start_byte: usize, end_byte: usize) -> Result<(), String> {
        unsafe { self.zero_rw_range_async(start_byte, end_byte, self.ctx.compute_stream) }
    }

    /// Appends `(handle, granule_size)` for all physically mapped VMM granules (`#808`).
    pub fn vmm_collect_handles(&self, out: &mut Vec<(u64, usize)>) {
        if let Some(vmm) = self.vmm_ref() {
            vmm.collect_handles(out);
        }
    }

    /// Carve a bounds-checked, lifetime-safe sub-slice `[offset..offset + byte_len)` out of an
    /// arena backing allocation (`#772`).
    pub fn subslice(
        owner: &Arc<DeviceBuf>,
        offset: usize,
        byte_len: usize,
    ) -> Result<Self, String> {
        let end = offset
            .checked_add(byte_len)
            .ok_or_else(|| format!("DeviceBuf::subslice overflow: {offset} + {byte_len}"))?;
        if end > owner.byte_len {
            return Err(format!(
                "DeviceBuf::subslice out of bounds: {offset} + {byte_len} > {}",
                owner.byte_len
            ));
        }
        let ptr = owner
            .ptr
            .checked_add(offset as u64)
            .ok_or_else(|| format!("DeviceBuf::subslice ptr overflow: {} + {offset}", owner.ptr))?;
        Ok(Self {
            ctx: Arc::clone(&owner.ctx),
            ptr,
            byte_len,
            backing: Some(Box::new(DeviceBufBacking::ArenaSlice(Arc::clone(owner)))),
        })
    }

    /// Returns `true` when this buffer is backed by a contiguous [`DeviceArena`] slab.
    #[inline]
    pub fn is_arena_backed(&self) -> bool {
        matches!(
            self.backing.as_deref(),
            Some(DeviceBufBacking::ArenaSlice(_))
        )
    }

    /// Returns the base device address of the backing arena slab, if arena-backed.
    #[inline]
    pub fn arena_owner_ptr(&self) -> Option<CUdeviceptr> {
        match self.backing.as_deref() {
            Some(DeviceBufBacking::ArenaSlice(o)) => Some(o.ptr),
            _ => None,
        }
    }

    pub fn alloc_zeroed(ctx: &Arc<CudaContextHandle>, byte_len: usize) -> Result<Self, String> {
        let alloc_len = byte_len.max(16);
        let buf = Self::alloc_uninit(ctx, byte_len)?;
        // `cuMemsetD8` on device memory is asynchronous and runs on the legacy stream, which the
        // engine's non-blocking streams do not wait for: a kernel launched right after the
        // allocation could otherwise run before the clear and have its output zeroed.
        let (az_ptr, az_len) =
            crate::ffi_borrow::checked_memset_d8_ffi_args(buf.ptr, alloc_len, "cuMemsetD8_v2")?;
        unsafe {
            check_cu((ctx.api.cuMemsetD8_v2)(az_ptr, 0, az_len), "cuMemsetD8_v2")?;
            check_cu(
                (ctx.api.cuStreamSynchronize)(core::ptr::null_mut()),
                "cuStreamSynchronize(legacy)",
            )?;
        }
        Ok(buf)
    }

    pub fn from_host_bytes(ctx: &Arc<CudaContextHandle>, src: &[u8]) -> Result<Self, String> {
        if src.is_empty() {
            return Self::alloc_zeroed(ctx, 0);
        }
        let buf = Self::alloc_uninit(ctx, src.len())?;
        buf.copy_from_host_bytes(src)?;
        Ok(buf)
    }

    pub fn copy_from_host_bytes(&self, src: &[u8]) -> Result<(), String> {
        self.copy_from_host_at(0, src)
    }

    /// Issue `#1092`: Panic-free, overflow-free Host⇄Device DMA address and bounds check backed
    /// by Lean 4 SSOT `generated_low_ir::validate_device_copy_range`.
    #[inline]
    pub fn checked_dma_ptr(
        &self,
        offset: usize,
        copy_bytes: usize,
        op: &str,
    ) -> Result<CUdeviceptr, String> {
        validate_device_copy_range_checked(self.ptr, self.byte_len, offset, copy_bytes, op)
    }

    pub fn copy_from_host_at(&self, offset: usize, src: &[u8]) -> Result<(), String> {
        let dst_ptr = self.checked_dma_ptr(offset, src.len(), "DeviceBuf::copy_from_host_at")?;
        if src.is_empty() {
            return Ok(());
        }
        let (src_ptr, byte_len) =
            crate::ffi_borrow::checked_host_ro_ffi_ptr(src, "DeviceBuf::copy_from_host_at")?;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyHtoD_v2)(dst_ptr, src_ptr, byte_len),
                "cuMemcpyHtoD_v2",
            )
        }
    }

    /// [`Self::copy_from_host_bytes`] that also waits for the DMA to land.
    ///
    /// `cuMemcpyHtoD` from pageable memory may return once the bytes are staged, before the
    /// device write completes, and kernels on the engines' non-blocking streams do not wait for
    /// the legacy stream that carries it. Use this when a kernel reads the buffer next.
    pub fn copy_from_host_bytes_fenced(&self, src: &[u8]) -> Result<(), String> {
        self.copy_from_host_at(0, src)?;
        unsafe {
            check_cu(
                (self.ctx.api.cuStreamSynchronize)(core::ptr::null_mut()),
                "cuStreamSynchronize(legacy) after HtoD",
            )
        }
    }

    pub fn copy_to_host_f32(&self, dst: &mut [f32]) -> Result<(), String> {
        let bytes = core::mem::size_of_val(dst);
        let src_ptr = self.checked_dma_ptr(0, bytes, "DeviceBuf::copy_to_host_f32")?;
        if bytes == 0 {
            return Ok(());
        }
        let (dst_ptr, byte_len) =
            crate::ffi_borrow::checked_host_rw_ffi_ptr(dst, "DeviceBuf::copy_to_host_f32")?;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoH_v2)(dst_ptr, src_ptr, byte_len),
                "cuMemcpyDtoH_v2",
            )
        }
    }

    pub fn copy_to_host_bytes(&self, dst: &mut [u8]) -> Result<(), String> {
        self.copy_to_host_bytes_at(0, dst)
    }

    /// Bounds-checked device-offset D2H byte copy (`#1472`).
    pub fn copy_to_host_bytes_at(&self, offset: usize, dst: &mut [u8]) -> Result<(), String> {
        let src_ptr =
            self.checked_dma_ptr(offset, dst.len(), "DeviceBuf::copy_to_host_bytes_at")?;
        if dst.is_empty() {
            return Ok(());
        }
        let (dst_ptr, byte_len) =
            crate::ffi_borrow::checked_host_rw_ffi_ptr(dst, "DeviceBuf::copy_to_host_bytes_at")?;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoH_v2)(dst_ptr, src_ptr, byte_len),
                "cuMemcpyDtoH_v2(at)",
            )
        }
    }

    /// Bounds-checked device-offset D2H `f32` row copy (`#1473`).
    pub fn copy_to_host_f32_at(&self, offset_bytes: usize, dst: &mut [f32]) -> Result<(), String> {
        let bytes = core::mem::size_of_val(dst);
        let src_ptr =
            self.checked_dma_ptr(offset_bytes, bytes, "DeviceBuf::copy_to_host_f32_at")?;
        if bytes == 0 {
            return Ok(());
        }
        let (dst_ptr, byte_len) =
            crate::ffi_borrow::checked_host_rw_ffi_ptr(dst, "DeviceBuf::copy_to_host_f32_at")?;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoH_v2)(dst_ptr, src_ptr, byte_len),
                "cuMemcpyDtoH_v2(f32_at)",
            )
        }
    }

    /// Bounds-checked device-offset async H2D byte copy on `compute_stream` (`#1472`).
    /// Caller MUST call `ctx.sync_compute()` before dropping/mutating `src`.
    pub fn copy_from_host_at_compute_async(&self, offset: usize, src: &[u8]) -> Result<(), String> {
        let dst_ptr = self.checked_dma_ptr(
            offset,
            src.len(),
            "DeviceBuf::copy_from_host_at_compute_async",
        )?;
        if src.is_empty() {
            return Ok(());
        }
        let (src_ptr, byte_len) = crate::ffi_borrow::checked_host_ro_ffi_ptr(
            src,
            "DeviceBuf::copy_from_host_at_compute_async",
        )?;
        let stream = self.ctx.compute_stream;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(dst_ptr, src_ptr, byte_len, stream),
                "cuMemcpyHtoDAsync_v2(at)",
            )
        }
    }

    /// Bounds-checked device-offset async D2H byte copy on `compute_stream` (`#1472`).
    /// Caller MUST call `ctx.sync_compute()` before reading/dropping `dst`.
    pub fn copy_to_host_bytes_at_compute_async(
        &self,
        offset: usize,
        dst: &mut [u8],
    ) -> Result<(), String> {
        let src_ptr = self.checked_dma_ptr(
            offset,
            dst.len(),
            "DeviceBuf::copy_to_host_bytes_at_compute_async",
        )?;
        if dst.is_empty() {
            return Ok(());
        }
        let (dst_ptr, byte_len) = crate::ffi_borrow::checked_host_rw_ffi_ptr(
            dst,
            "DeviceBuf::copy_to_host_bytes_at_compute_async",
        )?;
        let stream = self.ctx.compute_stream;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoHAsync_v2)(dst_ptr, src_ptr, byte_len, stream),
                "cuMemcpyDtoHAsync_v2(at)",
            )
        }
    }

    /// Issue `#1385`: Async HtoD from a sub-range `[pinned_offset..pinned_offset+byte_len]` of a
    /// `PinnedHostBuf` into this `DeviceBuf` on `compute_stream` (no host sync; caller syncs).
    pub fn copy_from_pinned_compute_async(
        &self,
        pinned: &PinnedHostBuf,
        pinned_offset: usize,
        byte_len: usize,
    ) -> Result<(), String> {
        let dst_ptr =
            self.checked_dma_ptr(0, byte_len, "DeviceBuf::copy_from_pinned_compute_async")?;
        if byte_len == 0 {
            return Ok(());
        }
        let end = pinned_offset
            .checked_add(byte_len)
            .ok_or_else(|| "copy_from_pinned_compute_async pinned offset overflow".to_string())?;
        if pinned.host_ptr.is_null() || end > pinned.byte_len {
            return Err(format!(
                "copy_from_pinned_compute_async pinned OOB: offset={pinned_offset} len={byte_len} cap={}",
                pinned.byte_len
            ));
        }
        let src_slice: &[u8] =
            unsafe { core::slice::from_raw_parts(pinned.host_ptr.add(pinned_offset), byte_len) };
        let (src_ptr, checked_len) = crate::ffi_borrow::checked_host_ro_ffi_ptr(
            src_slice,
            "DeviceBuf::copy_from_pinned_compute_async",
        )?;
        let stream = self.ctx.compute_stream;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(dst_ptr, src_ptr, checked_len, stream),
                "cuMemcpyHtoDAsync_v2",
            )
        }
    }

    /// Issue `#1385`: Async DtoH from this `DeviceBuf` into `[pinned_offset..pinned_offset+byte_len]`
    /// of a `PinnedHostBuf` on `compute_stream` (no host sync; caller syncs).
    pub fn copy_to_pinned_compute_async(
        &self,
        pinned: &mut PinnedHostBuf,
        pinned_offset: usize,
        byte_len: usize,
    ) -> Result<(), String> {
        let src_ptr =
            self.checked_dma_ptr(0, byte_len, "DeviceBuf::copy_to_pinned_compute_async")?;
        if byte_len == 0 {
            return Ok(());
        }
        let end = pinned_offset
            .checked_add(byte_len)
            .ok_or_else(|| "copy_to_pinned_compute_async pinned offset overflow".to_string())?;
        if pinned.host_ptr.is_null() || end > pinned.byte_len {
            return Err(format!(
                "copy_to_pinned_compute_async pinned OOB: offset={pinned_offset} len={byte_len} cap={}",
                pinned.byte_len
            ));
        }
        let dst_slice: &mut [u8] = unsafe {
            core::slice::from_raw_parts_mut(pinned.host_ptr.add(pinned_offset), byte_len)
        };
        let (dst_ptr, checked_len) = crate::ffi_borrow::checked_host_rw_ffi_ptr(
            dst_slice,
            "DeviceBuf::copy_to_pinned_compute_async",
        )?;
        let stream = self.ctx.compute_stream;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoHAsync_v2)(dst_ptr, src_ptr, checked_len, stream),
                "cuMemcpyDtoHAsync_v2",
            )
        }
    }
}

impl CudaContextHandle {
    /// Returns `true` iff the loaded CUDA Driver exposes `cuMemcpyBatchAsync_v2` (CUDA 13.0+)
    /// or `cuMemcpyBatchAsync` (CUDA 12.8+, `#1385`).
    #[inline]
    pub fn has_memcpy_batch_async(&self) -> bool {
        self.api.cuMemcpyBatchAsync_v2.is_some() || self.api.cuMemcpyBatchAsync.is_some()
    }

    /// Issue `#1385`: Submit a single-attribute stream-ordered batch copy (`numAttrs = 1`,
    /// `attrsIdxs = [0]`) on `compute_stream` via `cuMemcpyBatchAsync_v2` (CUDA 13.0+) or
    /// `cuMemcpyBatchAsync` (CUDA 12.8+).
    ///
    /// All destination and source pointers MUST be non-overlapping and valid for `sizes[i]` bytes
    /// on the active CUDA context until `compute_stream` completes.
    pub fn memcpy_batch_async_compute(
        &self,
        dsts: &mut [CUdeviceptr],
        srcs: &mut [CUdeviceptr],
        sizes: &mut [usize],
        attrs: &mut CUmemcpyAttributes,
    ) -> Result<(), String> {
        let count = crate::ffi_borrow::checked_batch_memcpy_ffi_args(
            dsts,
            srcs,
            sizes,
            1,
            "memcpy_batch_async_compute",
        )?;
        let mut attr_idxs: [usize; 1] = [0];
        if let Some(f_v2) = self.api.cuMemcpyBatchAsync_v2 {
            return unsafe {
                check_cu(
                    f_v2(
                        dsts.as_mut_ptr(),
                        srcs.as_mut_ptr(),
                        sizes.as_mut_ptr(),
                        count,
                        attrs as *mut CUmemcpyAttributes,
                        attr_idxs.as_mut_ptr(),
                        1,
                        self.compute_stream,
                    ),
                    "cuMemcpyBatchAsync_v2",
                )
            };
        }
        if let Some(f_v1) = self.api.cuMemcpyBatchAsync {
            let mut fail_idx: usize = usize::MAX;
            return unsafe {
                check_cu(
                    f_v1(
                        dsts.as_mut_ptr(),
                        srcs.as_mut_ptr(),
                        sizes.as_mut_ptr(),
                        count,
                        attrs as *mut CUmemcpyAttributes,
                        attr_idxs.as_mut_ptr(),
                        1,
                        &mut fail_idx as *mut usize,
                        self.compute_stream,
                    ),
                    "cuMemcpyBatchAsync",
                )
            };
        }
        Err("cuMemcpyBatchAsync(_v2) unavailable on this CUDA driver".to_string())
    }

    /// Lean-SSOT boundary-checked wrapper around `cuMemHostRegister_v2` (`#1686`).
    ///
    /// # Safety
    /// Caller must unregister `slice` via `cuMemHostUnregister` before freeing or moving its backing allocation.
    pub unsafe fn host_register_checked<T>(
        &self,
        slice: &mut [T],
        flags: c_uint,
    ) -> Result<(), String> {
        let (host_ptr, byte_len) =
            crate::ffi_borrow::checked_host_register_ffi_ptr(slice, "cuMemHostRegister_v2")?;
        let reg_fn = self
            .api
            .cuMemHostRegister_v2
            .ok_or_else(|| "cuMemHostRegister_v2 unavailable".to_string())?;
        unsafe { check_cu(reg_fn(host_ptr, byte_len, flags), "cuMemHostRegister_v2") }
    }
}

/// Issue `#1092`: Pure, panic-free Host⇄Device DMA range validator backed by Lean 4 SSOT
/// `PtxOutputTileDma1092.lean::validateDeviceCopyRange` ->
/// `generated_low_ir::validate_device_copy_range`. Returns `Ok(base_ptr + offset_bytes)` iff
/// `offset + copy <= buf_byte_len` and `base_ptr + offset + copy <= u64::MAX`.
#[inline]
pub fn validate_device_copy_range_checked(
    base_ptr: CUdeviceptr,
    buf_byte_len: usize,
    offset_bytes: usize,
    copy_bytes: usize,
    op: &str,
) -> Result<CUdeviceptr, String> {
    let ok = crate::generated_low_ir::validate_device_copy_range(
        base_ptr,
        buf_byte_len as u64,
        offset_bytes as u64,
        copy_bytes as u64,
    );
    if !ok {
        return Err(format!(
            "{op} DMA range rejected (base_ptr=0x{base_ptr:x}, buf_byte_len={buf_byte_len}, offset_bytes={offset_bytes}, copy_bytes={copy_bytes})"
        ));
    }
    base_ptr.checked_add(offset_bytes as u64).ok_or_else(|| {
        format!("{op} DMA pointer overflow (base_ptr=0x{base_ptr:x}, offset_bytes={offset_bytes})")
    })
}

impl Drop for DeviceBuf {
    fn drop(&mut self) {
        if self.backing.is_none() && self.ptr != 0 {
            unsafe {
                let _ = (self.ctx.api.cuMemFree_v2)(self.ptr);
            }
        }
    }
}

/// Physical VRAM granule size on NVIDIA CUDA 13.x / Blackwell (`sm_120+`): `2 MiB`.
/// Empirically verified via `cuMemGetInfo_v2` on Driver `595.99.02` (`RTX PRO 5000` & `RTX 5070 Ti`):
/// - `bytes <= 1 MiB` (`1,048,576 B`): sub-allocated internally by the CUDA driver (`0 B` rounding waste).
/// - `bytes > 1 MiB`: rounded up to multiples of `2 MiB` (`⌈bytes / 2 MiB⌉ × 2 MiB`).
pub const CUDA_PHYS_GRANULE_BYTES: usize = crate::generated_spec::VRAM_ADMISSION_VMM_GRANULE_BYTES;
/// Empirical CUDA 13.x driver internal sub-allocator threshold (`1 MiB = 1,048,576 B`).
/// Allocations `<= 1 MiB` already pack with `0 B` rounding waste in the driver; pooling only
/// `> 1 MiB` non-2MiB-multiple allocations avoids introducing fixed-slab tail slack.
pub const CUDA_DRIVER_SUBALLOC_MAX_BYTES: usize = CUDA_DRIVER_SUBALLOC_MAX_BYTES_SSOT;
/// Default sub-slice alignment inside [`DeviceArena`] / [`DeviceArenaPool`] (`256 B`):
/// satisfies CUDA `cuMemAlloc_v2` alignment, Blackwell TMA `16 B` alignment, and FP8/NVFP4
/// `128 B` alignment simultaneously.
pub const DEVICE_ARENA_DEFAULT_ALIGN: usize = DEVICE_ARENA_DEFAULT_ALIGN_SSOT;
/// Optional 4 KiB page alignment for sub-slices requiring page-granule boundaries.
pub const DEVICE_ARENA_PAGE_ALIGN: usize = DEVICE_ARENA_PAGE_ALIGN_SSOT;
/// Default slab size for dynamic [`DeviceArenaPool`] (`4 MiB = 2 × 2 MiB` exact granules).
pub const DEVICE_ARENA_DEFAULT_SLAB_BYTES: usize = DEVICE_ARENA_DEFAULT_SLAB_BYTES_SSOT;

/// Runtime toggle for contiguous `DeviceArena` VRAM sub-allocation (`#772`).
/// Enabled by default; set `LEANSONIC_VRAM_ARENA=0` (or `false`) for pure A/B comparison.
pub fn vram_arena_enabled() -> bool {
    std::env::var("LEANSONIC_VRAM_ARENA")
        .ok()
        .is_none_or(|v| !(v.trim() == "0" || v.trim().eq_ignore_ascii_case("false")))
}

/// Checked alignment rounding `⌈n / align⌉ * align` for any non-zero power-of-two `align`.
#[inline]
pub const fn align_up(n: usize, align: usize) -> Option<usize> {
    if !cuda_align_is_pow2_1170_ir(align as u64) {
        return None;
    }
    let mask = align - 1;
    match n.checked_add(mask) {
        Some(v) => Some(v & !mask),
        None => None,
    }
}

/// Physical VRAM footprint of a single `cuMemAlloc_v2(bytes)` call under `2 MiB` CUDA granules.
#[inline]
pub const fn cuda_granule_bytes(bytes: usize) -> usize {
    if !cuda_range_non_empty_1170_ir(bytes as u64) {
        return 0;
    }
    bytes.div_ceil(CUDA_PHYS_GRANULE_BYTES) * CUDA_PHYS_GRANULE_BYTES
}

/// Empirical physical VRAM footprint on NVIDIA CUDA 13.x / Blackwell Driver `595.99.02`:
/// - `bytes <= 1 MiB`: packed inside the driver's internal small-block allocator (`0 B` granule waste).
/// - `bytes > 1 MiB`: rounded up to `2 MiB` physical granules (`cuda_granule_bytes(bytes)`).
#[inline]
pub const fn cuda_driver_phys_bytes(bytes: usize) -> usize {
    if !cuda_range_non_empty_1170_ir(bytes as u64) {
        0
    } else if cuda_suballoc_eligible_1170_ir(bytes as u64) {
        bytes
    } else {
        cuda_granule_bytes(bytes)
    }
}

/// Exact granule-model VRAM savings for packing `sizes` into one `align`-aligned contiguous arena:
/// returns `(individual_granule_sum, arena_granule_bytes, saved_bytes)`.
pub fn exact_arena_granule_savings(sizes: &[usize], align: usize) -> (usize, usize, usize) {
    let align = align.max(DEVICE_ARENA_DEFAULT_ALIGN);
    let mut individual_sum = 0usize;
    let mut packed_cursor = 0usize;
    for &sz in sizes {
        individual_sum = individual_sum.saturating_add(cuda_granule_bytes(sz));
        let aligned_start = align_up(packed_cursor, align).unwrap_or(usize::MAX);
        packed_cursor = aligned_start.saturating_add(sz);
    }
    let arena_bytes = cuda_granule_bytes(packed_cursor);
    let saved = individual_sum.saturating_sub(arena_bytes);
    (individual_sum, arena_bytes, saved)
}

/// Handle returned by [`DeviceArenaPlan::reserve`] to claim a sub-slice from [`DeviceArena`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArenaSliceId(usize);

#[derive(Clone, Copy, Debug)]
struct PlannedSlice {
    offset: usize,
    byte_len: usize,
    align: usize,
}

/// Two-pass contiguous VRAM arena planner (`#772`).
///
/// Pass 1 calls [`reserve`](Self::reserve) / [`reserve_aligned`](Self::reserve_aligned) to lay out
/// strictly disjoint, `>= 256 B`-aligned sub-slices with checked arithmetic.
/// Pass 2 calls [`build_zeroed`](Self::build_zeroed) or [`build_uninit`](Self::build_uninit) to
/// issue ONE `cuMemAlloc_v2` (or individual allocations when `LEANSONIC_VRAM_ARENA=0`).
pub struct DeviceArenaPlan {
    default_align: usize,
    max_align: usize,
    cursor: usize,
    slices: Vec<PlannedSlice>,
}

impl DeviceArenaPlan {
    pub fn new(align: usize) -> Result<Self, String> {
        let default_align = align.max(DEVICE_ARENA_DEFAULT_ALIGN);
        if !cuda_align_is_pow2_1170_ir(default_align as u64) {
            return Err(format!(
                "DeviceArenaPlan alignment must be a power of two, got {default_align}"
            ));
        }
        Ok(Self {
            default_align,
            max_align: default_align,
            cursor: 0,
            slices: Vec::new(),
        })
    }

    pub fn reserve(&mut self, byte_len: usize) -> Result<ArenaSliceId, String> {
        self.reserve_aligned(byte_len, self.default_align)
    }

    pub fn reserve_aligned(
        &mut self,
        byte_len: usize,
        align: usize,
    ) -> Result<ArenaSliceId, String> {
        let eff_align = align.max(self.default_align);
        if !cuda_align_is_pow2_1170_ir(eff_align as u64) {
            return Err(format!(
                "DeviceArenaPlan slice alignment must be a power of two, got {eff_align}"
            ));
        }
        let offset = align_up(self.cursor, eff_align).ok_or_else(|| {
            format!(
                "DeviceArenaPlan cursor overflow aligning {} to {eff_align}",
                self.cursor
            )
        })?;
        // Reserve at least 16 bytes for empty slices so distinct handles never alias the same byte.
        let span = byte_len.max(16);
        let next_cursor = offset
            .checked_add(span)
            .ok_or_else(|| format!("DeviceArenaPlan cursor overflow: {offset} + {span}"))?;
        let id = ArenaSliceId(self.slices.len());
        self.slices.push(PlannedSlice {
            offset,
            byte_len,
            align: eff_align,
        });
        self.cursor = next_cursor;
        if cuda_idx_in_bounds_1170_ir(self.max_align as u64, eff_align as u64) {
            self.max_align = eff_align;
        }
        Ok(id)
    }

    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.cursor
    }

    /// Returns `(offset, byte_len)` for a reserved slice (useful for tests/audits).
    #[inline]
    pub fn slice_layout(&self, id: ArenaSliceId) -> (usize, usize) {
        let s = self.slices[id.0];
        (s.offset, s.byte_len)
    }

    /// Predicted real CUDA 13.x driver physical VRAM savings (`> 0` only when merging avoids
    /// `> 1 MiB` `2 MiB`-granule rounding without pushing `<= 1 MiB` driver-suballocated slices
    /// across a `2 MiB` boundary).
    pub fn driver_savings_bytes(&self) -> usize {
        if cuda_u64_le_1170_ir(self.slices.len() as u64, 1) {
            return 0;
        }
        let indiv: usize = self
            .slices
            .iter()
            .map(|s| cuda_driver_phys_bytes(s.byte_len))
            .fold(0usize, usize::saturating_add);
        let extra_pad =
            if cuda_idx_in_bounds_1170_ir(DEVICE_ARENA_DEFAULT_ALIGN as u64, self.max_align as u64)
            {
                self.max_align
            } else {
                0
            };
        let merged = cuda_driver_phys_bytes(self.cursor.saturating_add(extra_pad));
        indiv.saturating_sub(merged)
    }

    pub fn build_zeroed(self, ctx: &Arc<CudaContextHandle>) -> Result<DeviceArena, String> {
        let beneficial = self.driver_savings_bytes() > 0;
        self.build_impl(ctx, true, vram_arena_enabled() && beneficial)
    }

    pub fn build_uninit(self, ctx: &Arc<CudaContextHandle>) -> Result<DeviceArena, String> {
        let beneficial = self.driver_savings_bytes() > 0;
        self.build_impl(ctx, false, vram_arena_enabled() && beneficial)
    }

    /// Explicit enabled/disabled builder for deterministic A/B and unit tests.
    pub fn build_with_flag(
        self,
        ctx: &Arc<CudaContextHandle>,
        zeroed: bool,
        use_arena: bool,
    ) -> Result<DeviceArena, String> {
        self.build_impl(ctx, zeroed, use_arena)
    }

    fn build_impl(
        self,
        ctx: &Arc<CudaContextHandle>,
        zeroed: bool,
        use_arena: bool,
    ) -> Result<DeviceArena, String> {
        if !use_arena || cuda_u64_le_1170_ir(self.slices.len() as u64, 1) {
            let mut bufs = Vec::with_capacity(self.slices.len());
            let mut si = 0usize;
            while cuda_idx_in_bounds_1170_ir(si as u64, self.slices.len() as u64) {
                let s = &self.slices[si];
                let b = if zeroed {
                    DeviceBuf::alloc_zeroed(ctx, s.byte_len)?
                } else {
                    DeviceBuf::alloc_uninit(ctx, s.byte_len)?
                };
                bufs.push(Some(b));
                si += 1;
            }
            return Ok(DeviceArena {
                bufs,
                backing_bytes: self.cursor,
                used_contiguous_arena: false,
            });
        }

        // Pad backing allocation by `max_align` when `max_align > 256` so we can guarantee
        // `base_align_pad + offset` is strictly aligned even if `cuMemAlloc_v2` only guarantees
        // `256 B` alignment on a given driver.
        let extra_pad =
            if cuda_idx_in_bounds_1170_ir(DEVICE_ARENA_DEFAULT_ALIGN as u64, self.max_align as u64)
            {
                self.max_align
            } else {
                0
            };
        let total_alloc = self.cursor.checked_add(extra_pad).ok_or_else(|| {
            format!(
                "DeviceArena total_alloc overflow: {} + {extra_pad}",
                self.cursor
            )
        })?;
        let backing = Arc::new(if zeroed {
            DeviceBuf::alloc_zeroed(ctx, total_alloc)?
        } else {
            DeviceBuf::alloc_uninit(ctx, total_alloc)?
        });
        let base_rem = (backing.ptr as usize) & (self.max_align - 1);
        let base_shift = if cuda_u64_eq_1170_ir(base_rem as u64, 0) {
            0
        } else {
            self.max_align - base_rem
        };
        if !cuda_u64_le_1170_ir(base_shift as u64, extra_pad as u64) {
            return Err(format!(
                "DeviceArena base pointer {:#x} could not be aligned to {}",
                backing.ptr, self.max_align
            ));
        }

        let mut bufs = Vec::with_capacity(self.slices.len());
        let mut si = 0usize;
        while cuda_idx_in_bounds_1170_ir(si as u64, self.slices.len() as u64) {
            let s = &self.slices[si];
            let off = base_shift
                .checked_add(s.offset)
                .ok_or_else(|| "DeviceArena shifted offset overflow".to_string())?;
            let sub = DeviceBuf::subslice(&backing, off, s.byte_len)?;
            if !cuda_u64_eq_1170_ir(((sub.ptr as usize) & (s.align - 1)) as u64, 0) {
                return Err(format!(
                    "DeviceArena alignment invariant violated: ptr={:#x} align={}",
                    sub.ptr, s.align
                ));
            }
            bufs.push(Some(sub));
            si += 1;
        }
        Ok(DeviceArena {
            bufs,
            backing_bytes: backing.byte_len,
            used_contiguous_arena: true,
        })
    }
}

/// Realized contiguous VRAM arena produced by [`DeviceArenaPlan`].
pub struct DeviceArena {
    bufs: Vec<Option<DeviceBuf>>,
    backing_bytes: usize,
    used_contiguous_arena: bool,
}

impl DeviceArena {
    /// Claim a planned sub-slice (each [`ArenaSliceId`] can be taken once).
    pub fn take(&mut self, id: ArenaSliceId) -> DeviceBuf {
        self.bufs[id.0]
            .take()
            .expect("DeviceArena::take called twice for the same ArenaSliceId")
    }

    #[inline]
    pub fn backing_bytes(&self) -> usize {
        self.backing_bytes
    }

    #[inline]
    pub fn used_contiguous_arena(&self) -> bool {
        self.used_contiguous_arena
    }
}

struct ArenaPoolSlab {
    backing: Arc<DeviceBuf>,
    cursor: usize,
}

/// Dynamic slab-based VRAM bump sub-allocator (`#772`) for long-lived, same-lifetime weight
/// tensors whose sizes are discovered incrementally during model load (e.g., 40-layer Qwen4
/// routers, shared experts, QSA `k_proj`/`v_proj`/`index_qk_proj`, block scales, and FP8/NVFP4
/// prefill planes).
///
/// Allocations that are already exact multiples of `CUDA_PHYS_GRANULE_BYTES` (`2 MiB`) or exceed
/// `slab_bytes` bypass the pool cleanly with zero granule waste; all other allocations are packed
/// first-fit into zero-initialized `slab_bytes`-sized slabs (`>= 256 B` aligned).
pub struct DeviceArenaPool {
    ctx: Arc<CudaContextHandle>,
    enabled: bool,
    align: usize,
    slab_bytes: usize,
    slabs: Vec<ArenaPoolSlab>,
    pooled_allocs: usize,
    pooled_payload_bytes: usize,
    bypassed_allocs: usize,
}

impl DeviceArenaPool {
    pub fn new(ctx: &Arc<CudaContextHandle>) -> Self {
        Self::with_config(
            ctx,
            DEVICE_ARENA_DEFAULT_SLAB_BYTES,
            DEVICE_ARENA_DEFAULT_ALIGN,
            vram_arena_enabled(),
        )
    }

    pub fn with_config(
        ctx: &Arc<CudaContextHandle>,
        slab_bytes: usize,
        align: usize,
        enabled: bool,
    ) -> Self {
        let align = align.max(DEVICE_ARENA_DEFAULT_ALIGN).next_power_of_two();
        let slab_bytes = cuda_granule_bytes(slab_bytes.max(CUDA_PHYS_GRANULE_BYTES));
        Self {
            ctx: Arc::clone(ctx),
            enabled,
            align,
            slab_bytes,
            slabs: Vec::new(),
            pooled_allocs: 0,
            pooled_payload_bytes: 0,
            bypassed_allocs: 0,
        }
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    #[inline]
    pub fn slab_count(&self) -> usize {
        self.slabs.len()
    }

    #[inline]
    pub fn pooled_allocs(&self) -> usize {
        self.pooled_allocs
    }

    #[inline]
    pub fn bypassed_allocs(&self) -> usize {
        self.bypassed_allocs
    }

    #[inline]
    pub fn pooled_payload_bytes(&self) -> usize {
        self.pooled_payload_bytes
    }

    #[inline]
    fn should_bypass(&self, byte_len: usize) -> bool {
        if !self.enabled {
            return true;
        }
        let span = byte_len.max(16);
        if span > self.slab_bytes {
            return true;
        }
        // Empirically verified on CUDA 13.x / Blackwell Driver 595.99.02:
        // 1) `byte_len <= 1 MiB` is sub-allocated internally by the CUDA driver with 0 B waste.
        // 2) Exact multiples of `2 MiB` already have 0 B granule rounding waste.
        // Bypassing both prevents fixed-slab tail slack from canceling real >1 MiB granule savings!
        byte_len <= CUDA_DRIVER_SUBALLOC_MAX_BYTES
            || byte_len.is_multiple_of(CUDA_PHYS_GRANULE_BYTES)
    }

    pub fn alloc_zeroed(&mut self, byte_len: usize) -> Result<DeviceBuf, String> {
        self.alloc_aligned_zeroed(byte_len, self.align)
    }

    pub fn alloc_aligned_zeroed(
        &mut self,
        byte_len: usize,
        align: usize,
    ) -> Result<DeviceBuf, String> {
        let eff_align = align.max(self.align);
        if !cuda_align_is_pow2_1170_ir(eff_align as u64) {
            return Err(format!(
                "DeviceArenaPool alignment must be power-of-two, got {eff_align}"
            ));
        }
        if self.should_bypass(byte_len)
            || !cuda_u64_le_1170_ir(eff_align as u64, self.slab_bytes as u64)
        {
            self.bypassed_allocs += 1;
            return DeviceBuf::alloc_zeroed(&self.ctx, byte_len);
        }
        let span = byte_len.max(16);
        // First-fit across existing slabs so small tensors (< 256 KiB scales/norms) backfill any
        // gaps left behind after larger 1.0–2.5 MiB tensors!
        let mut slab_i = 0usize;
        while cuda_idx_in_bounds_1170_ir(slab_i as u64, self.slabs.len() as u64) {
            let slab = &mut self.slabs[slab_i];
            let base = slab.backing.ptr as usize;
            let abs_cur = base.checked_add(slab.cursor);
            let Some(abs_aligned) = abs_cur.and_then(|v| align_up(v, eff_align)) else {
                slab_i += 1;
                continue;
            };
            let off = abs_aligned - base;
            if let Some(end) = off.checked_add(span) {
                if cuda_u64_le_1170_ir(end as u64, slab.backing.byte_len as u64) {
                    let sub = DeviceBuf::subslice(&slab.backing, off, byte_len)?;
                    slab.cursor = end;
                    self.pooled_allocs += 1;
                    self.pooled_payload_bytes = self.pooled_payload_bytes.saturating_add(byte_len);
                    return Ok(sub);
                }
            }
            slab_i += 1;
        }
        // Allocate a fresh zero-initialized slab (1 `cuMemAlloc_v2` + 1 `cuMemsetD8_v2`).
        let backing = Arc::new(DeviceBuf::alloc_zeroed(&self.ctx, self.slab_bytes)?);
        let base = backing.ptr as usize;
        let abs_aligned = align_up(base, eff_align)
            .ok_or_else(|| format!("DeviceArenaPool base ptr overflow for {base:#x}"))?;
        let off = abs_aligned - base;
        let end = off
            .checked_add(span)
            .ok_or_else(|| "DeviceArenaPool slab offset overflow".to_string())?;
        if !cuda_u64_le_1170_ir(end as u64, backing.byte_len as u64) {
            // Alignment shift pushed a near-slab-size allocation over the slab edge; fallback.
            self.bypassed_allocs += 1;
            return DeviceBuf::alloc_zeroed(&self.ctx, byte_len);
        }
        let sub = DeviceBuf::subslice(&backing, off, byte_len)?;
        self.slabs.push(ArenaPoolSlab {
            backing,
            cursor: end,
        });
        self.pooled_allocs += 1;
        self.pooled_payload_bytes = self.pooled_payload_bytes.saturating_add(byte_len);
        Ok(sub)
    }

    pub fn from_host_bytes(&mut self, src: &[u8]) -> Result<DeviceBuf, String> {
        if src.is_empty() {
            return self.alloc_zeroed(0);
        }
        if self.should_bypass(src.len()) {
            self.bypassed_allocs += 1;
            return DeviceBuf::from_host_bytes(&self.ctx, src);
        }
        let buf = self.alloc_zeroed(src.len())?;
        buf.copy_from_host_bytes(src)?;
        Ok(buf)
    }
}

/// Pinned Host DDR buffer mapped into GPU address space (`CU_MEMHOSTALLOC_DEVICEMAP`).
pub struct PinnedHostBuf {
    ctx: Arc<CudaContextHandle>,
    pub host_ptr: *mut u8,
    pub dev_ptr: CUdeviceptr,
    pub byte_len: usize,
}

unsafe impl Send for PinnedHostBuf {}
unsafe impl Sync for PinnedHostBuf {}

impl PinnedHostBuf {
    pub fn alloc_uninit(ctx: &Arc<CudaContextHandle>, byte_len: usize) -> Result<Self, String> {
        let alloc_len = byte_len.max(16);
        let mut raw: *mut c_void = core::ptr::null_mut();
        let mut dptr: CUdeviceptr = 0;
        unsafe {
            check_cu(
                (ctx.api.cuMemHostAlloc)(
                    &mut raw,
                    alloc_len,
                    CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP,
                ),
                "cuMemHostAlloc",
            )?;
        }
        let mut buf = Self {
            ctx: Arc::clone(ctx),
            host_ptr: raw.cast::<u8>(),
            dev_ptr: 0,
            byte_len,
        };
        unsafe {
            check_cu(
                (ctx.api.cuMemHostGetDevicePointer_v2)(&mut dptr, raw, 0),
                "cuMemHostGetDevicePointer_v2",
            )?;
        }
        buf.dev_ptr = dptr;
        Ok(buf)
    }

    pub fn alloc_zeroed(ctx: &Arc<CudaContextHandle>, byte_len: usize) -> Result<Self, String> {
        let buf = Self::alloc_uninit(ctx, byte_len)?;
        unsafe {
            core::ptr::write_bytes(buf.host_ptr, 0, byte_len.max(16));
        }
        Ok(buf)
    }

    pub fn from_bytes(ctx: &Arc<CudaContextHandle>, src: &[u8]) -> Result<Self, String> {
        let buf = Self::alloc_uninit(ctx, src.len())?;
        unsafe {
            core::ptr::copy_nonoverlapping(src.as_ptr(), buf.host_ptr, src.len());
        }
        Ok(buf)
    }
}

impl Drop for PinnedHostBuf {
    fn drop(&mut self) {
        if !self.host_ptr.is_null() {
            unsafe {
                let _ = (self.ctx.api.cuMemFreeHost)(self.host_ptr.cast());
            }
        }
    }
}

fn collect_python_nvidia_lib_dirs() -> Vec<std::path::PathBuf> {
    let mut dirs = Vec::new();
    for env_key in ["VIRTUAL_ENV", "CONDA_PREFIX"] {
        if let Ok(prefix) = std::env::var(env_key) {
            let lib_root = std::path::Path::new(&prefix).join("lib");
            if let Ok(entries) = std::fs::read_dir(&lib_root) {
                for entry in entries.flatten() {
                    let name = entry.file_name();
                    if name.to_string_lossy().starts_with("python") {
                        let sp = entry.path().join("site-packages").join("nvidia");
                        for sub in ["cu13", "cuda_nvrtc"] {
                            let d = sp.join(sub).join("lib");
                            if d.is_dir() {
                                dirs.push(d);
                            }
                        }
                    }
                }
            }
        }
    }
    dirs
}

#[cfg(unix)]
unsafe fn preload_nvrtc_builtins_from_dir(dir: &std::path::Path) {
    // Preload `libnvrtc-builtins.so*` with `RTLD_NOW | RTLD_GLOBAL` so `libnvrtc.so.13`'s
    // internal `dlopen("libnvrtc-builtins.so.13.0", ...)` resolves from the process link map
    // even on hosts without a system CUDA Toolkit or `LD_LIBRARY_PATH` (Issue #15).
    for exact in [
        "libnvrtc-builtins.so.13.0",
        "libnvrtc-builtins.so.13",
        "libnvrtc-builtins.so",
    ] {
        let p = dir.join(exact);
        if p.exists() {
            if let Ok(cstr) = CString::new(p.to_string_lossy().as_bytes()) {
                let _ = unsafe { dlopen(cstr.as_ptr(), RTLD_NOW | RTLD_GLOBAL) };
            }
        }
    }
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let fname = entry.file_name();
            if fname.to_string_lossy().starts_with("libnvrtc-builtins.so") {
                if let Ok(cstr) = CString::new(entry.path().to_string_lossy().as_bytes()) {
                    let _ = unsafe { dlopen(cstr.as_ptr(), RTLD_NOW | RTLD_GLOBAL) };
                }
            }
        }
    }
}

#[cfg(not(unix))]
unsafe fn preload_nvrtc_builtins_from_dir(_dir: &std::path::Path) {}

fn fnv1a64_pair(a: &[u8], b: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &byte in a.iter().chain(b.iter()) {
        h ^= u64::from(byte);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Pure-Rust symbol table precheck on ELF `.cubin` (`.strtab` `\0name\0`) or PTX (`.entry name(`)
/// module images (`Issue #498`): prevents speculative optional `cuModuleGetFunction` probes from
/// triggering `CUDA_ERROR_NOT_FOUND` API errors under `compute-sanitizer --tool memcheck`.
pub fn image_contains_symbol(image: &[u8], name: &str) -> bool {
    let needle = name.as_bytes();
    if needle.is_empty() || needle.len() > image.len() {
        return false;
    }
    let is_ident = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut pos = 0usize;
    while pos + needle.len() <= image.len() {
        let Some(rel) = image[pos..].windows(needle.len()).position(|w| w == needle) else {
            return false;
        };
        let idx = pos + rel;
        let before_ok = idx == 0 || !is_ident(image[idx - 1]);
        let end = idx + needle.len();
        let after_ok = end == image.len() || !is_ident(image[end]);
        if before_ok && after_ok {
            return true;
        }
        pos = idx + 1;
    }
    false
}

type ModuleSymbolTable = Vec<(usize, std::collections::HashSet<String>)>;

static MODULE_SYMBOL_CACHE: std::sync::OnceLock<std::sync::Mutex<ModuleSymbolTable>> =
    std::sync::OnceLock::new();

/// Extract and register all identifier-like `ink2_*` / `q38_*` / `q4_*` symbols from `image`
/// for `O(1)` lookup in `optional_module_function` without `CUDA_ERROR_NOT_FOUND` driver calls.
pub fn register_module_symbols(module: CUmodule, image: &[u8]) {
    let is_ident = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut set = std::collections::HashSet::new();
    let mut i = 0usize;
    while i < image.len() {
        if image[i].is_ascii_alphabetic() || image[i] == b'_' {
            let start = i;
            i += 1;
            while i < image.len() && is_ident(image[i]) {
                i += 1;
            }
            let slice = &image[start..i];
            if (4..=96).contains(&slice.len()) && slice.contains(&b'_') {
                if let Ok(s) = core::str::from_utf8(slice) {
                    set.insert(s.to_string());
                }
            }
        } else {
            i += 1;
        }
    }
    let mtx = MODULE_SYMBOL_CACHE.get_or_init(|| std::sync::Mutex::new(Vec::new()));
    if let Ok(mut guard) = mtx.lock() {
        let key = module as usize;
        if let Some(slot) = guard.iter_mut().find(|(k, _)| *k == key) {
            slot.1 = set;
        } else {
            guard.push((key, set));
        }
    }
}

pub fn registered_module_has_symbol(module: CUmodule, name: &str) -> Option<bool> {
    let mtx = MODULE_SYMBOL_CACHE.get()?;
    let guard = mtx.lock().ok()?;
    let key = module as usize;
    guard
        .iter()
        .find(|(k, _)| *k == key)
        .map(|(_, set)| set.contains(name))
}

/// Compile CUDA C++ source via `libnvrtc.so` at runtime, preferring native Blackwell CUBIN
/// (`sm_120a` on `cc 12.0` or `sm_121a` on `cc 12.1`, with `/tmp` content-addressed cache)
/// when `arch` targets Blackwell, with seamless fallback to `compute_120` / `compute_121` PTX.
pub fn compile_cuda_to_ptx_nvrtc(cuda_src: &str, arch: &str) -> Result<Vec<u8>, String> {
    let expanded_common = crate::common_cuda::inline_common_cuda(cuda_src);
    let cuda_src = expanded_common.as_str();
    let resolved_bw = resolve_nvrtc_blackwell_targets(arch, active_blackwell_arch());
    let want_bw_cubin = resolved_bw.is_some()
        && std::env::var("LEANSONIC_FORCE_PTX_JIT")
            .map(|v| v != "1")
            .unwrap_or(true);
    let cubin_arch = resolved_bw.map(|(c, _)| c).unwrap_or("sm_120a");
    let salt = format!("::{cubin_arch}::v2");
    let cubin_hash = fnv1a64_pair(cuda_src.as_bytes(), salt.as_bytes());
    let cache_path =
        std::env::temp_dir().join(format!("leansonic_{cubin_arch}_{cubin_hash:016x}.cubin"));
    if want_bw_cubin {
        if let Ok(bytes) = std::fs::read(&cache_path) {
            // ELF magic `\x7fELF` sanity check
            if bytes.len() > 1024 && bytes.starts_with(b"\x7fELF") {
                return Ok(bytes);
            }
        }
    }

    type NvrtcCreateProgram = unsafe extern "C" fn(
        *mut *mut c_void,
        *const c_char,
        *const c_char,
        c_int,
        *const *const c_char,
        *const *const c_char,
    ) -> c_int;
    type NvrtcCompileProgram =
        unsafe extern "C" fn(*mut c_void, c_int, *const *const c_char) -> c_int;
    type NvrtcGetSize = unsafe extern "C" fn(*mut c_void, *mut usize) -> c_int;
    type NvrtcGetStr = unsafe extern "C" fn(*mut c_void, *mut c_char) -> c_int;
    type NvrtcDestroy = unsafe extern "C" fn(*mut *mut c_void) -> c_int;

    const HINT: &str = crate::generated_spec::CUDA_NVRTC_MISSING_HINT_1694_SSOT;

    let py_dirs = collect_python_nvidia_lib_dirs();
    let mut candidates: Vec<String> = Vec::new();
    if let Ok(p) = std::env::var("LEANSONIC_NVRTC_PATH") {
        candidates.push(p);
    }
    candidates.extend([
        "libnvrtc.so.13".to_string(),
        "libnvrtc.so".to_string(),
        "/usr/local/cuda/lib64/libnvrtc.so.13".to_string(),
        "/usr/local/cuda-13.0/lib64/libnvrtc.so.13".to_string(),
    ]);
    for d in &py_dirs {
        candidates.push(d.join("libnvrtc.so.13").to_string_lossy().into_owned());
        candidates.push(d.join("libnvrtc.so").to_string_lossy().into_owned());
    }
    candidates.push("/models/mtp-off-three-engines-5070ti-20261105/libs13/libnvrtc.so.13".into());

    let refs: Vec<&str> = candidates.iter().map(String::as_str).collect();
    let (lib, matched_path) =
        unsafe { open_first_lib_with_path(&refs).map_err(|e| format!("{e}\n{HINT}"))? };

    unsafe {
        if let Some(parent) = std::path::Path::new(matched_path).parent() {
            if !parent.as_os_str().is_empty() {
                preload_nvrtc_builtins_from_dir(parent);
            }
        }
        for d in &py_dirs {
            preload_nvrtc_builtins_from_dir(d);
        }

        let create_prog: NvrtcCreateProgram = load_sym(lib, "nvrtcCreateProgram")?;
        let compile_prog: NvrtcCompileProgram = load_sym(lib, "nvrtcCompileProgram")?;
        let get_ptx_size: NvrtcGetSize = load_sym(lib, "nvrtcGetPTXSize")?;
        let get_ptx: NvrtcGetStr = load_sym(lib, "nvrtcGetPTX")?;
        let get_cubin_size: Option<NvrtcGetSize> = load_sym(lib, "nvrtcGetCUBINSize").ok();
        let get_cubin: Option<NvrtcGetStr> = load_sym(lib, "nvrtcGetCUBIN").ok();
        let get_log_size: NvrtcGetSize = load_sym(lib, "nvrtcGetProgramLogSize")?;
        let get_log: NvrtcGetStr = load_sym(lib, "nvrtcGetProgramLog")?;
        let destroy_prog: NvrtcDestroy = load_sym(lib, "nvrtcDestroyProgram")?;

        let c_src = CString::new(cuda_src).map_err(|e| e.to_string())?;
        let c_name = CString::new("inkling2_sm120.cu").unwrap();

        // Try native Blackwell (`sm_120a` / `sm_121a`) CUBIN compilation first when supported.
        if want_bw_cubin {
            if let (Some(fn_csz), Some(fn_cb)) = (get_cubin_size, get_cubin) {
                let mut prog: *mut c_void = core::ptr::null_mut();
                if create_prog(
                    &mut prog,
                    c_src.as_ptr(),
                    c_name.as_ptr(),
                    0,
                    core::ptr::null(),
                    core::ptr::null(),
                ) == 0
                {
                    let opt_arch =
                        CString::new(format!("--gpu-architecture={cubin_arch}")).unwrap();
                    let opt_std = CString::new("--std=c++17").unwrap();
                    let opt_dev = CString::new("-default-device").unwrap();
                    let opt_fm = CString::new("--use_fast_math").unwrap();
                    let opts = [
                        opt_arch.as_ptr(),
                        opt_std.as_ptr(),
                        opt_dev.as_ptr(),
                        opt_fm.as_ptr(),
                    ];
                    if compile_prog(prog, opts.len() as c_int, opts.as_ptr()) == 0 {
                        let mut csz = 0usize;
                        if fn_csz(prog, &mut csz) == 0 && csz > 1024 {
                            let mut cbuf = vec![0u8; csz];
                            if fn_cb(prog, cbuf.as_mut_ptr().cast()) == 0
                                && cbuf.starts_with(b"\x7fELF")
                            {
                                let _ = destroy_prog(&mut prog);
                                let tmp_path = std::env::temp_dir().join(format!(
                                    "leansonic_{cubin_arch}_{cubin_hash:016x}.{}.tmp",
                                    std::process::id()
                                ));
                                if std::fs::write(&tmp_path, &cbuf).is_ok() {
                                    let _ = std::fs::rename(&tmp_path, &cache_path);
                                }
                                return Ok(cbuf);
                            }
                        }
                    }
                    let _ = destroy_prog(&mut prog);
                }
            }
        }

        let mut prog: *mut c_void = core::ptr::null_mut();
        let rc = create_prog(
            &mut prog,
            c_src.as_ptr(),
            c_name.as_ptr(),
            0,
            core::ptr::null(),
            core::ptr::null(),
        );
        if rc != 0 {
            return Err(format!("nvrtcCreateProgram failed ({rc})\n{HINT}"));
        }

        let fallback_arch = resolved_bw.map(|(_, p)| p).unwrap_or(arch);
        let opt_arch = CString::new(format!("--gpu-architecture={fallback_arch}")).unwrap();
        let opt_std = CString::new("--std=c++17").unwrap();
        let opt_dev = CString::new("-default-device").unwrap();
        let opt_fm = CString::new("--use_fast_math").unwrap();
        let opts = [
            opt_arch.as_ptr(),
            opt_std.as_ptr(),
            opt_dev.as_ptr(),
            opt_fm.as_ptr(),
        ];
        let comp_rc = compile_prog(prog, opts.len() as c_int, opts.as_ptr());
        if comp_rc != 0 {
            let mut log_sz = 0usize;
            let _ = get_log_size(prog, &mut log_sz);
            let mut log_buf = vec![0u8; log_sz.max(1)];
            let _ = get_log(prog, log_buf.as_mut_ptr().cast());
            let _ = destroy_prog(&mut prog);
            return Err(format!(
                "NVRTC compile failed ({comp_rc}):\n{}\n{HINT}",
                String::from_utf8_lossy(&log_buf).trim_end_matches('\0')
            ));
        }

        let mut ptx_sz = 0usize;
        let _ = get_ptx_size(prog, &mut ptx_sz);
        let mut ptx_buf = vec![0u8; ptx_sz];
        let _ = get_ptx(prog, ptx_buf.as_mut_ptr().cast());
        let _ = destroy_prog(&mut prog);
        Ok(ptx_buf)
    }
}

pub struct CapturedGraphExec {
    ctx: Arc<CudaContextHandle>,
    graph: CUgraph,
    exec: CUgraphExec,
}

unsafe impl Send for CapturedGraphExec {}
unsafe impl Sync for CapturedGraphExec {}

impl CapturedGraphExec {
    pub fn capture<F>(ctx: &Arc<CudaContextHandle>, record_fn: F) -> Result<Self, String>
    where
        F: FnOnce(CUstream) -> Result<(), String>,
    {
        unsafe {
            check_cu(
                (ctx.api.cuStreamBeginCapture_v2)(
                    ctx.compute_stream,
                    CU_STREAM_CAPTURE_MODE_GLOBAL,
                ),
                "cuStreamBeginCapture_v2",
            )?;
        }
        let recorded = record_fn(ctx.compute_stream);
        let mut graph: CUgraph = core::ptr::null_mut();
        let ended = unsafe {
            check_cu(
                (ctx.api.cuStreamEndCapture)(ctx.compute_stream, &mut graph),
                "cuStreamEndCapture",
            )
        };
        if let Err(error) = ended {
            recorded?;
            return Err(error);
        }
        let mut captured = Self {
            ctx: Arc::clone(ctx),
            graph,
            exec: core::ptr::null_mut(),
        };
        recorded?;
        let mut exec: CUgraphExec = core::ptr::null_mut();
        unsafe {
            check_cu(
                (ctx.api.cuGraphInstantiateWithFlags)(&mut exec, graph, 0),
                "cuGraphInstantiateWithFlags",
            )?;
        }
        captured.exec = exec;
        Ok(captured)
    }

    pub fn replay(&self) -> Result<(), String> {
        unsafe {
            check_cu(
                (self.ctx.api.cuGraphLaunch)(self.exec, self.ctx.compute_stream),
                "cuGraphLaunch",
            )
        }
    }
}

/// Host-side per-kernel PTX resource declaration (`#1040`), cross-audited by Gate 2
/// (`tools/audit_ptx_lean.py`) against compiled PTX `.entry` metadata so runtime
/// [`CudaLaunchContract`] checks never default to `(0, 0)` for unregistered entries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KernelLaunchDecl {
    pub entry: &'static str,
    pub static_smem_bytes: u32,
    pub min_bar_threads: u32,
}

impl KernelLaunchDecl {
    #[inline]
    pub const fn new(entry: &'static str, static_smem_bytes: u32, min_bar_threads: u32) -> Self {
        Self {
            entry,
            static_smem_bytes,
            min_bar_threads,
        }
    }
}

/// Verified CUDA kernel handle binding a loaded [`CUfunction`] to its PTX-audited
/// [`KernelLaunchDecl`] (`#1040`, zero extra lookup on the hot launch path).
#[derive(Debug, Clone, Copy)]
pub struct VerifiedCuFunction {
    pub func: CUfunction,
    pub decl: KernelLaunchDecl,
}

impl VerifiedCuFunction {
    /// Build and verify the Lean 4 SSOT [`CudaLaunchContract`] for this kernel handle
    /// using the shared [`CudaLaunchContract::build_for_entry`] constructor (`#1040`).
    #[inline]
    pub fn build_contract(
        self,
        grid: (u32, u32, u32),
        block_x: u32,
        dynamic_smem_bytes: u32,
        opt_in_max_smem: bool,
    ) -> Result<CudaLaunchContract, String> {
        CudaLaunchContract::build_for_entry(
            self.decl.entry,
            Some(self.decl),
            grid,
            block_x,
            dynamic_smem_bytes,
            opt_in_max_smem,
        )
    }
}

/// Host-to-PTX CUDA kernel launch contract (`#1029`, Lean 4 SSOT:
/// `PtxKernelSafety.lean::validateCudaLaunchContract` -> `generated_low_ir::validate_cuda_launch_contract`).
///
/// Verified via a few `#[inline] const fn` integer checks (zero heap allocation, zero GPU sync)
/// strictly before any `unsafe` CUDA Driver `cuLaunchKernel*` FFI call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CudaLaunchContract {
    pub grid_x: u32,
    pub grid_y: u32,
    pub grid_z: u32,
    pub block_x: u32,
    pub static_smem_bytes: u32,
    pub dynamic_smem_bytes: u32,
    pub opt_in_max_smem: bool,
    pub min_bar_threads: u32,
}

impl CudaLaunchContract {
    #[inline]
    pub const fn new(
        grid: (u32, u32, u32),
        block_x: u32,
        static_smem_bytes: u32,
        dynamic_smem_bytes: u32,
        opt_in_max_smem: bool,
        min_bar_threads: u32,
    ) -> Self {
        Self {
            grid_x: grid.0,
            grid_y: grid.1,
            grid_z: grid.2,
            block_x,
            static_smem_bytes,
            dynamic_smem_bytes,
            opt_in_max_smem,
            min_bar_threads,
        }
    }

    /// Shared host-to-PTX launch contract builder (`#1040`).
    ///
    /// Explicitly distinguishes an **unregistered** kernel (`decl = None`, fail-closed `Err`)
    /// from a kernel with **verified zero** PTX resource requirements
    /// (`Some(KernelLaunchDecl { static_smem_bytes: 0, min_bar_threads: 0, .. })`).
    #[inline]
    pub fn build_for_entry(
        entry: &str,
        decl: Option<KernelLaunchDecl>,
        grid: (u32, u32, u32),
        block_x: u32,
        dynamic_smem_bytes: u32,
        opt_in_max_smem: bool,
    ) -> Result<Self, String> {
        let d = decl.ok_or_else(|| {
            format!(
                "CUDA LaunchContract rejected ({entry}): unregistered kernel entry (missing PTX static_smem_bytes/min_bar_threads declaration)"
            )
        })?;
        let contract = Self::new(
            grid,
            block_x,
            d.static_smem_bytes,
            dynamic_smem_bytes,
            opt_in_max_smem,
            d.min_bar_threads,
        );
        contract.verify(entry)?;
        Ok(contract)
    }

    /// Evaluates the Lean 4 SSOT overflow-free, panic-free launch contract predicate (`#1029`).
    #[inline]
    pub const fn is_valid(&self) -> bool {
        crate::generated_low_ir::validate_cuda_launch_contract(
            self.grid_x as u64,
            self.grid_y as u64,
            self.grid_z as u64,
            self.block_x as u64,
            self.static_smem_bytes as u64,
            self.dynamic_smem_bytes as u64,
            self.opt_in_max_smem,
            self.min_bar_threads as u64,
        )
    }

    /// Fail-closed pre-FFI check returning a diagnostic error on any contract violation (`#1029`).
    #[inline]
    pub fn verify(&self, tag: &str) -> Result<(), String> {
        if self.is_valid() {
            Ok(())
        } else {
            Err(format!(
                "CUDA LaunchContract rejected ({tag}): grid=({},{},{}), block_x={}, static_smem={}, dyn_smem={}, opt_in_max_smem={}, min_bar_threads={}",
                self.grid_x,
                self.grid_y,
                self.grid_z,
                self.block_x,
                self.static_smem_bytes,
                self.dynamic_smem_bytes,
                self.opt_in_max_smem,
                self.min_bar_threads
            ))
        }
    }

    /// Issue `#1092`: Fail-closed inter-CTA output-tile disjointness & bounds verification
    /// backed by Lean 4 SSOT `generated_low_ir::validate_output_tile_partition`.
    /// Verifies both the base launch contract and that `grid_x` output tiles of size `tile_elems`
    /// with step `stride_elems` never revisit/overlap any output block or wrap `u64`.
    #[inline]
    pub fn verify_output_tile_partition(
        &self,
        tag: &str,
        tile_elems: u64,
        total_elems: u64,
        stride_elems: u64,
        allow_guarded_tail: bool,
    ) -> Result<(), String> {
        self.verify(tag)?;
        if crate::generated_low_ir::validate_output_tile_partition(
            self.grid_x as u64,
            tile_elems,
            total_elems,
            stride_elems,
            allow_guarded_tail,
        ) {
            Ok(())
        } else {
            Err(format!(
                "CUDA OutputTilePartition rejected ({tag}): grid_tiles={}, tile_elems={tile_elems}, total_elems={total_elems}, stride_elems={stride_elems}, allow_guarded_tail={allow_guarded_tail}",
                self.grid_x
            ))
        }
    }
}

/// Programmatic dependent launch (`PDL`) gated by Lean 4 [`CudaLaunchContract`] (`#1029`).
pub(crate) fn launch_pdl_3d_with_contract(
    ctx: &CudaContextHandle,
    stream: CUstream,
    func: CUfunction,
    contract: CudaLaunchContract,
    params: &mut [*mut c_void],
) -> Result<(), String> {
    contract.verify("launch_pdl_3d")?;
    crate::ffi_borrow::checked_launch_kernel_ffi_args(
        func as usize,
        (contract.grid_x, contract.grid_y, contract.grid_z),
        (contract.block_x, 1, 1),
        contract.dynamic_smem_bytes,
        "launch_pdl_3d",
    )?;
    let launch_ex = ctx
        .api
        .cuLaunchKernelEx
        .ok_or_else(|| "cuLaunchKernelEx unavailable".to_string())?;
    let mut attr = CUlaunchAttribute::programmatic_stream_serialization();
    let cfg = CUlaunchConfig {
        gridDimX: contract.grid_x,
        gridDimY: contract.grid_y,
        gridDimZ: contract.grid_z,
        blockDimX: contract.block_x,
        blockDimY: 1,
        blockDimZ: 1,
        sharedMemBytes: contract.dynamic_smem_bytes,
        _pad0: 0,
        hStream: stream,
        attrs: &mut attr,
        numAttrs: 1,
        _pad1: 0,
    };
    unsafe {
        check_cu(
            launch_ex(&cfg, func, params.as_mut_ptr(), core::ptr::null_mut()),
            &format!(
                "cuLaunchKernelEx(grid=({},{},{}), block={}, smem={})",
                contract.grid_x,
                contract.grid_y,
                contract.grid_z,
                contract.block_x,
                contract.dynamic_smem_bytes
            ),
        )
    }
}

/// Programmatic dependent launch (`PDL`): kernel may be scheduled while its stream predecessor drains.
/// Always validates `grid`, warp-aligned `block`, and `shared_mem_bytes <= 64 KiB` via Lean 4 SSOT (`#1029`).
pub(crate) fn launch_pdl_3d(
    ctx: &CudaContextHandle,
    stream: CUstream,
    func: CUfunction,
    grid: (u32, u32, u32),
    block: u32,
    shared_mem_bytes: u32,
    params: &mut [*mut c_void],
) -> Result<(), String> {
    let contract = CudaLaunchContract::new(grid, block, 0, shared_mem_bytes, false, 0);
    launch_pdl_3d_with_contract(ctx, stream, func, contract, params)
}

/// Programmatic dependent launch + thread-block cluster (`numAttrs = 2`, `#1209`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_pdl_cluster_3d(
    ctx: &CudaContextHandle,
    stream: CUstream,
    func: CUfunction,
    grid: (u32, u32, u32),
    cluster_x: u32,
    block: u32,
    shared_mem_bytes: u32,
    params: &mut [*mut c_void],
) -> Result<(), String> {
    let contract = CudaLaunchContract::new(grid, block, 0, shared_mem_bytes, false, 0);
    contract.verify("launch_pdl_cluster_3d")?;
    crate::ffi_borrow::checked_launch_kernel_ffi_args(
        func as usize,
        (contract.grid_x, contract.grid_y, contract.grid_z),
        (contract.block_x, 1, 1),
        contract.dynamic_smem_bytes,
        "launch_pdl_cluster_3d",
    )?;
    if cluster_x < 2 || !grid.0.is_multiple_of(cluster_x) {
        return Err(format!(
            "invalid cluster_x={cluster_x} for grid_x={}",
            grid.0
        ));
    }
    let launch_ex = ctx
        .api
        .cuLaunchKernelEx
        .ok_or_else(|| "cuLaunchKernelEx unavailable".to_string())?;
    let mut attrs = [
        CUlaunchAttribute::programmatic_stream_serialization(),
        CUlaunchAttribute::cluster_dimension(cluster_x, 1, 1),
    ];
    let cfg = CUlaunchConfig {
        gridDimX: contract.grid_x,
        gridDimY: contract.grid_y,
        gridDimZ: contract.grid_z,
        blockDimX: contract.block_x,
        blockDimY: 1,
        blockDimZ: 1,
        sharedMemBytes: contract.dynamic_smem_bytes,
        _pad0: 0,
        hStream: stream,
        attrs: attrs.as_mut_ptr(),
        numAttrs: 2,
        _pad1: 0,
    };
    unsafe {
        check_cu(
            launch_ex(&cfg, func, params.as_mut_ptr(), core::ptr::null_mut()),
            &format!(
                "cuLaunchKernelEx(cluster={cluster_x}, grid=({},{},{}), block={}, smem={})",
                contract.grid_x,
                contract.grid_y,
                contract.grid_z,
                contract.block_x,
                contract.dynamic_smem_bytes
            ),
        )
    }
}

/// Lean-SSOT boundary-checked wrapper around `cuLaunchKernel` (`#1686`).
#[inline]
/// Launches `func` on `stream` after validating non-null handle, positive grid/block
/// dimensions, `gridDim.{y,z} <= 65,535`, `block <= 1,024`, and `shared_mem_bytes <= 101,376`
/// via `checked_launch_kernel_ffi_args` (`#1686`).
///
/// # Safety
/// `func` must be a valid `CUfunction` loaded in `ctx`, `stream` must be null or a valid
/// `CUstream` in `ctx`, and `params` must point to an array of argument pointers matching the
/// exact parameter ABI of `func` whose referenced device buffers remain valid until completion.
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_kernel_checked(
    ctx: &CudaContextHandle,
    stream: CUstream,
    func: CUfunction,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
    shared_mem_bytes: u32,
    params: &mut [*mut c_void],
    op: &str,
) -> Result<(), String> {
    crate::ffi_borrow::checked_launch_kernel_ffi_args(
        func as usize,
        grid,
        block,
        shared_mem_bytes,
        op,
    )?;
    unsafe {
        check_cu(
            (ctx.api.cuLaunchKernel)(
                func,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                shared_mem_bytes,
                stream,
                params.as_mut_ptr(),
                core::ptr::null_mut(),
            ),
            op,
        )
    }
}

/// Shared Planar `Q8_64` GPU weight buffer (`codes [rows, cols] i8` + `scales [rows, cols / 64] f32`,
/// plus optional block-16 `q16`). Lives in `common` (`cuda_ffi`) so model families remain disjoint (`#499`).
pub struct PlanarQ8Gpu {
    pub codes: DeviceBuf,
    pub scales64: DeviceBuf,
    pub q16: Option<(DeviceBuf, DeviceBuf)>,
    pub cols: i32,
}

#[inline]
pub(crate) fn bf16_to_f32_scalar(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[inline]
pub(crate) fn f32_to_bf16_rn_scalar(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7FFF + lsb) >> 16) as u16
}

/// Multi-threaded load-time repack of row-major `BF16 [rows, cols]` (`cols % 64 == 0`)
/// into Planar `Q8_64` (`codes [rows, cols] i8` + `scales [rows, cols / 64] f32`).
pub fn repack_bf16_to_planar_q8_64(
    ctx: &Arc<CudaContextHandle>,
    bf16_bytes: &[u8],
    rows: usize,
    cols: usize,
) -> Result<PlanarQ8Gpu, String> {
    assert_eq!(cols % 64, 0);
    assert_eq!(bf16_bytes.len(), rows * cols * 2);
    let result = allocate_planar_q8(ctx, rows, cols)?;
    upload_bf16_rows(&result, bf16_bytes, 0, rows, cols)?;
    Ok(result)
}

/// Same as [`repack_bf16_to_planar_q8_64`], packing `codes` and `scales64` through a shared
/// [`DeviceArenaPool`] to eliminate CUDA `2 MiB` granule rounding waste (`#772`).
pub fn repack_bf16_to_planar_q8_64_in_pool(
    pool: &mut DeviceArenaPool,
    bf16_bytes: &[u8],
    rows: usize,
    cols: usize,
) -> Result<PlanarQ8Gpu, String> {
    assert_eq!(cols % 64, 0);
    assert_eq!(bf16_bytes.len(), rows * cols * 2);
    let result = PlanarQ8Gpu {
        codes: pool.alloc_zeroed(rows * cols)?,
        scales64: pool.alloc_zeroed(rows * (cols / 64) * 4)?,
        q16: None,
        cols: cols as i32,
    };
    upload_bf16_rows(&result, bf16_bytes, 0, rows, cols)?;
    Ok(result)
}

pub(crate) fn allocate_planar_q8(
    ctx: &Arc<CudaContextHandle>,
    rows: usize,
    cols: usize,
) -> Result<PlanarQ8Gpu, String> {
    allocate_planar_q8_with_q16(ctx, rows, cols, false)
}

pub(crate) fn allocate_planar_q8_with_q16(
    ctx: &Arc<CudaContextHandle>,
    rows: usize,
    cols: usize,
    with_q16: bool,
) -> Result<PlanarQ8Gpu, String> {
    let codes_len = rows * cols;
    let sc64_len = rows * (cols / 64) * 4;
    // Only coalesce into one contiguous `DeviceArenaPlan` when at least one buffer actually
    // crosses the CUDA 13.x 1 MiB driver sub-allocator cliff with non-2MiB-aligned size;
    // otherwise appending a `<= 1 MiB` scale buffer onto an exact `2 MiB`-multiple code buffer
    // would round `2k MiB` up to `(2k + 2) MiB`!
    let needs_arena = (codes_len > CUDA_DRIVER_SUBALLOC_MAX_BYTES
        && !codes_len.is_multiple_of(CUDA_PHYS_GRANULE_BYTES))
        || (sc64_len > CUDA_DRIVER_SUBALLOC_MAX_BYTES
            && !sc64_len.is_multiple_of(CUDA_PHYS_GRANULE_BYTES));
    let mut plan = DeviceArenaPlan::new(DEVICE_ARENA_DEFAULT_ALIGN)?;
    let id_codes = plan.reserve(codes_len)?;
    let id_sc64 = plan.reserve(sc64_len)?;
    let id_q16 = if with_q16 {
        Some((
            plan.reserve(codes_len)?,
            plan.reserve(rows * (cols / 16) * 2)?,
        ))
    } else {
        None
    };
    let mut arena = plan.build_with_flag(ctx, true, vram_arena_enabled() && needs_arena)?;
    Ok(PlanarQ8Gpu {
        codes: arena.take(id_codes),
        scales64: arena.take(id_sc64),
        q16: id_q16.map(|(c, s)| (arena.take(c), arena.take(s))),
        cols: cols as i32,
    })
}

pub(crate) fn upload_bf16_rows(
    result: &PlanarQ8Gpu,
    bf16_bytes: &[u8],
    row_offset: usize,
    rows: usize,
    cols: usize,
) -> Result<(), String> {
    if !cuda_range_non_empty_1170_ir(rows as u64) || !cuda_range_non_empty_1170_ir(cols as u64) {
        return Ok(());
    }
    let scale_stride = (cols / 64) * 4;
    let q16_scale_stride = (cols / 16) * 2;
    let bytes_per_row = if result.q16.is_some() {
        cols + scale_stride + cols + q16_scale_stride
    } else {
        cols + scale_stride
    };
    const STAGING_BYTES: usize = CUDA_UPLOAD_STAGING_BYTES_SSOT;
    let tile_rows = (STAGING_BYTES / bytes_per_row).clamp(1, rows);
    let mut codes = vec![0u8; tile_rows * cols];
    let mut scales = vec![0u8; tile_rows * scale_stride];
    let mut codes16 = if result.q16.is_some() {
        vec![0u8; tile_rows * cols]
    } else {
        Vec::new()
    };
    let mut scales16 = if result.q16.is_some() {
        vec![0u8; tile_rows * q16_scale_stride]
    } else {
        Vec::new()
    };
    let mut first = 0usize;
    while cuda_idx_in_bounds_1170_ir(first as u64, rows as u64) {
        let count = tile_rows.min(rows - first);
        let src_slice = &bf16_bytes[first * cols * 2..(first + count) * cols * 2];
        let tile_codes = &mut codes[..count * cols];
        let tile_scales = &mut scales[..count * scale_stride];
        pack_q8_rows(src_slice, cols, tile_codes, tile_scales);
        result
            .codes
            .copy_from_host_at((row_offset + first) * cols, tile_codes)?;
        result
            .scales64
            .copy_from_host_at((row_offset + first) * scale_stride, tile_scales)?;
        if let Some((ref dst_c16, ref dst_s16)) = result.q16 {
            let tile_c16 = &mut codes16[..count * cols];
            let tile_s16 = &mut scales16[..count * q16_scale_stride];
            pack_q8_16_bf16_rows(src_slice, cols, tile_c16, tile_s16);
            dst_c16.copy_from_host_at((row_offset + first) * cols, tile_c16)?;
            dst_s16.copy_from_host_at((row_offset + first) * q16_scale_stride, tile_s16)?;
        }
        first += tile_rows;
    }
    Ok(())
}

/// Pack complete BF16 rows into signed block-16 `Q8_16` codes and little-endian BF16 scales.
pub fn pack_q8_16_bf16_rows(
    bf16_bytes: &[u8],
    cols: usize,
    codes: &mut [u8],
    scales_bf16_bytes: &mut [u8],
) {
    assert!(cols > 0 && cols.is_multiple_of(16));
    assert!(codes.len().is_multiple_of(cols));
    assert_eq!(bf16_bytes.len(), codes.len() * 2);
    assert_eq!(scales_bf16_bytes.len(), (codes.len() / 16) * 2);
    let rows = codes.len() / cols;
    let cols16 = cols / 16;
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get().min(16))
        .unwrap_or(8);
    let rows_per_thread = rows.div_ceil(n_threads).max(1);

    std::thread::scope(|s| {
        let mut code_rest = codes;
        let mut scale_rest = scales_bf16_bytes;
        let mut row_start = 0usize;
        while cuda_idx_in_bounds_1170_ir(row_start as u64, rows as u64) {
            let chunk_rows = rows_per_thread.min(rows - row_start);
            let (c_chunk, c_tail) = code_rest.split_at_mut(chunk_rows * cols);
            let (s_chunk, s_tail) = scale_rest.split_at_mut(chunk_rows * cols16 * 2);
            let src_chunk = &bf16_bytes[row_start * cols * 2..(row_start + chunk_rows) * cols * 2];
            code_rest = c_tail;
            scale_rest = s_tail;
            row_start += chunk_rows;

            s.spawn(move || {
                let mut r = 0usize;
                while cuda_idx_in_bounds_1170_ir(r as u64, chunk_rows as u64) {
                    let w_row = &src_chunk[r * cols * 2..(r + 1) * cols * 2];
                    let dst_c = &mut c_chunk[r * cols..(r + 1) * cols];
                    let dst_s = &mut s_chunk[r * cols16 * 2..(r + 1) * cols16 * 2];
                    let mut b = 0usize;
                    while cuda_idx_in_bounds_1170_ir(b as u64, cols16 as u64) {
                        let sub = &w_row[b * 32..(b + 1) * 32];
                        let mut amax = 0.0f32;
                        let mut fvals = [0.0f32; 16];
                        for (i, &bytes) in sub.as_chunks::<2>().0.iter().enumerate() {
                            let fv = bf16_to_f32_scalar(u16::from_le_bytes(bytes));
                            fvals[i] = fv;
                            let av = fv.abs();
                            if av > amax {
                                amax = av;
                            }
                        }
                        let sc_bf16 = f32_to_bf16_rn_scalar(amax * (1.0 / 127.0));
                        let sc_actual = bf16_to_f32_scalar(sc_bf16);
                        let inv = if sc_actual > 0.0 {
                            1.0 / sc_actual
                        } else {
                            0.0
                        };
                        dst_s[b * 2..(b + 1) * 2].copy_from_slice(&sc_bf16.to_le_bytes());
                        for (i, &fv) in fvals.iter().enumerate() {
                            let q = (fv * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
                            dst_c[b * 16 + i] = q as u8;
                        }
                        b += 1;
                    }
                    r += 1;
                }
            });
        }
    });
}

/// Pack complete BF16 rows into signed Q8 codes and little-endian FP32 scales.
pub fn pack_q8_rows(bf16_bytes: &[u8], cols: usize, codes: &mut [u8], scales_bytes: &mut [u8]) {
    assert!(cols > 0 && cols.is_multiple_of(64));
    assert!(codes.len().is_multiple_of(cols));
    assert_eq!(bf16_bytes.len(), codes.len() * 2);
    assert_eq!(scales_bytes.len(), codes.len() / 64 * 4);
    let rows = codes.len() / cols;
    let cols64 = cols / 64;
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get().min(16))
        .unwrap_or(8);
    let rows_per_thread = rows.div_ceil(n_threads).max(1);

    std::thread::scope(|s| {
        let mut code_rest = codes;
        let mut scale_rest = scales_bytes;
        let mut row_start = 0usize;
        while cuda_idx_in_bounds_1170_ir(row_start as u64, rows as u64) {
            let chunk_rows = rows_per_thread.min(rows - row_start);
            let (c_chunk, c_tail) = code_rest.split_at_mut(chunk_rows * cols);
            let (s_chunk, s_tail) = scale_rest.split_at_mut(chunk_rows * cols64 * 4);
            let src_chunk = &bf16_bytes[row_start * cols * 2..(row_start + chunk_rows) * cols * 2];
            code_rest = c_tail;
            scale_rest = s_tail;
            row_start += chunk_rows;

            s.spawn(move || {
                let mut r = 0usize;
                while cuda_idx_in_bounds_1170_ir(r as u64, chunk_rows as u64) {
                    let w_row = &src_chunk[r * cols * 2..(r + 1) * cols * 2];
                    let dst_c = &mut c_chunk[r * cols..(r + 1) * cols];
                    let dst_s = &mut s_chunk[r * cols64 * 4..(r + 1) * cols64 * 4];
                    let mut b = 0usize;
                    while cuda_idx_in_bounds_1170_ir(b as u64, cols64 as u64) {
                        let sub = &w_row[b * 128..(b + 1) * 128];
                        let mut amax = 0.0f32;
                        let mut fvals = [0.0f32; 64];
                        for (i, &bytes) in sub.as_chunks::<2>().0.iter().enumerate() {
                            let fv = bf16_to_f32_scalar(u16::from_le_bytes(bytes));
                            fvals[i] = fv;
                            let av = fv.abs();
                            if av > amax {
                                amax = av;
                            }
                        }
                        let sc = amax * (1.0 / 127.0);
                        let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
                        dst_s[b * 4..(b + 1) * 4].copy_from_slice(&sc.to_le_bytes());
                        for (i, &fv) in fvals.iter().enumerate() {
                            let q = (fv * inv).round().clamp(-127.0, 127.0) as i8;
                            dst_c[b * 64 + i] = q as u8;
                        }
                        b += 1;
                    }
                    r += 1;
                }
            });
        }
    });
}

impl Drop for CapturedGraphExec {
    fn drop(&mut self) {
        unsafe {
            if !self.exec.is_null() {
                // Issue #913 (TensorFold #8071 audit): drain `compute_stream` before
                // `cuGraphExecDestroy` so an in-flight async `cuGraphLaunch` never races
                // with destruction (0% overhead on hot-path `replay()`).
                let _ = (self.ctx.api.cuStreamSynchronize)(self.ctx.compute_stream);
                let _ = (self.ctx.api.cuGraphExecDestroy)(self.exec);
            }
            if !self.graph.is_null() {
                let _ = (self.ctx.api.cuGraphDestroy)(self.graph);
            }
        }
    }
}

#[cfg(all(test, unix))]
mod context_tests {
    use super::*;

    #[test]
    #[ignore = "requires a CUDA device"]
    fn last_buffer_releases_its_context_and_restores_the_previous_one() -> Result<(), String> {
        let outer = CudaContextHandle::init(0)?;
        let get_current: unsafe extern "C" fn(*mut CUcontext) -> CUresult =
            unsafe { load_sym(open_first_lib(&["libcuda.so.1"])?, "cuCtxGetCurrent")? };
        let current = || -> Result<CUcontext, String> {
            let mut ctx = core::ptr::null_mut();
            unsafe { check_cu(get_current(&mut ctx), "cuCtxGetCurrent")? };
            Ok(ctx)
        };

        let inner = CudaContextHandle::init(0)?;
        let inner_ctx = inner.ctx;
        let buffer = DeviceBuf::alloc_zeroed(&inner, 16)?;
        drop(inner);
        assert_eq!(current()?, inner_ctx);
        drop(buffer);
        assert_eq!(current()?, outer.ctx);
        Ok(())
    }

    /// Gate 3 + Sanitizer stress test for Issue `#913` (`TensorFold #8071` audit):
    /// Repeatedly captures a graph, issues async `replay()` WITHOUT any manual
    /// `cuStreamSynchronize`, and immediately drops/replaces the `CapturedGraphExec`.
    /// Must pass with `0 errors` under `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77`.
    #[test]
    #[ignore = "requires a CUDA device"]
    fn captured_graph_exec_async_replay_then_drop_race_913() -> Result<(), String> {
        let ctx = CudaContextHandle::init(0)?;
        let src = DeviceBuf::alloc_zeroed(&ctx, 1024 * 1024)?;
        let dst = DeviceBuf::alloc_zeroed(&ctx, 1024 * 1024)?;
        let mut graph_slot: Option<CapturedGraphExec> = None;
        for iter in 0u32..64 {
            let byte_val = (iter.wrapping_add(1) & 0xff) as u8;
            let (s_ptr, s_len) = crate::ffi_borrow::checked_memset_d8_ffi_args(
                src.ptr,
                1024 * 1024,
                "cuMemsetD8Async(graph_capture_913)",
            )?;
            unsafe {
                check_cu(
                    (ctx.api.cuMemsetD8Async)(s_ptr, byte_val, s_len, ctx.compute_stream),
                    "cuMemsetD8Async(graph_capture_913)",
                )?;
            }
            let captured = CapturedGraphExec::capture(&ctx, |stream| {
                let (d_dst, d_src, d_len) = crate::ffi_borrow::checked_dtod_ffi_args(
                    dst.ptr,
                    src.ptr,
                    1024 * 1024,
                    "cuMemcpyDtoDAsync_v2(graph_capture_913)",
                )?;
                unsafe {
                    check_cu(
                        (ctx.api.cuMemcpyDtoDAsync_v2)(d_dst, d_src, d_len, stream),
                        "cuMemcpyDtoDAsync_v2(graph_capture_913)",
                    )
                }
            })?;
            // Replace previous graph while its async replay may still be in flight!
            graph_slot = Some(captured);
            graph_slot.as_ref().unwrap().replay()?;
        }
        // Drop immediately after async replay without manual sync.
        drop(graph_slot);
        let mut head = [0u8; 4];
        let (head_ptr, head_len) =
            crate::ffi_borrow::checked_host_rw_ffi_ptr(&mut head, "graph_capture_913")?;
        unsafe {
            check_cu(
                (ctx.api.cuMemcpyDtoH_v2)(head_ptr, dst.ptr, head_len),
                "cuMemcpyDtoH_v2(graph_capture_913)",
            )?;
        }
        assert_eq!(head, [64u8, 64, 64, 64]);
        Ok(())
    }

    /// Issue `#1521` Real Red->Green GPU regression test:
    /// Exercises non-VMM `DeviceBuf::zero_rw_range` immediately followed by non-blocking
    /// `compute_stream` D2D write + `cuMemsetD8Async` pattern fill across 64 iterations on a
    /// 16 MiB buffer. Under legacy unsynchronized Stream-0 `cuMemsetD8_v2`, the background clear
    /// races with `compute_stream` and zeroes out `0x55` bytes; post-fix (`cuMemsetD8Async` on
    /// `ctx.compute_stream`), ordering is strictly FIFO and `compute-sanitizer` (`memcheck`,
    /// `synccheck`, `racecheck`) passes with 0 errors.
    #[test]
    #[ignore = "requires a CUDA device"]
    fn gpu_1521_zero_rw_range_nonblocking_stream_ordering() -> Result<(), String> {
        let ctx = CudaContextHandle::init(0)?;
        let n_bytes = 16 * 1024 * 1024usize;
        let dst = DeviceBuf::alloc_zeroed(&ctx, n_bytes)?;
        let pat = DeviceBuf::alloc_zeroed(&ctx, n_bytes)?;
        let (p_ptr, p_len) = crate::ffi_borrow::checked_memset_d8_ffi_args(
            pat.ptr,
            n_bytes,
            "cuMemsetD8Async(pat_0x55)",
        )?;
        unsafe {
            check_cu(
                (ctx.api.cuMemsetD8Async)(p_ptr, 0x55, p_len, ctx.compute_stream),
                "cuMemsetD8Async(pat_0x55)",
            )?;
        }
        ctx.sync_compute()?;
        for iter in 0u32..64 {
            // Seed dst with non-zero bytes, then clear via `zero_rw_range`, then IMMEDIATELY
            // copy `0x55` on `compute_stream` without any host sync in between.
            let seed = ((iter % 200) + 1) as u8;
            let (sd_ptr, sd_len) = crate::ffi_borrow::checked_memset_d8_ffi_args(
                dst.ptr,
                n_bytes,
                "cuMemsetD8Async(seed)",
            )?;
            unsafe {
                check_cu(
                    (ctx.api.cuMemsetD8Async)(sd_ptr, seed, sd_len, ctx.compute_stream),
                    "cuMemsetD8Async(seed)",
                )?;
            }
            dst.zero_rw_range(0, n_bytes)?;
            // Write only the second half with `0x55`; first half must remain 0x00 and second half
            // must be 100% 0x55 (any late Stream-0 clear clobbers the second half back to 0x00!).
            let half = n_bytes / 2;
            let (h_dst, h_src, h_len) = crate::ffi_borrow::checked_dtod_ffi_args(
                dst.ptr + half as u64,
                pat.ptr + half as u64,
                half,
                "cuMemcpyDtoDAsync_v2(half_0x55)",
            )?;
            unsafe {
                check_cu(
                    (ctx.api.cuMemcpyDtoDAsync_v2)(h_dst, h_src, h_len, ctx.compute_stream),
                    "cuMemcpyDtoDAsync_v2(half_0x55)",
                )?;
            }
        }
        ctx.sync_compute()?;
        let mut host = vec![0u8; n_bytes];
        let (h_ptr, h_len) =
            crate::ffi_borrow::checked_host_rw_ffi_ptr(&mut host, "readback_1521")?;
        unsafe {
            check_cu(
                (ctx.api.cuMemcpyDtoH_v2)(h_ptr, dst.ptr, h_len),
                "cuMemcpyDtoH_v2(readback_1521)",
            )?;
        }
        let half = n_bytes / 2;
        assert!(
            host[..half].iter().all(|&b| b == 0x00),
            "first half of zero_rw_range buffer must be strictly 0x00"
        );
        assert!(
            host[half..].iter().all(|&b| b == 0x55),
            "second half written on compute_stream after zero_rw_range was clobbered by Stream-0 race!"
        );
        Ok(())
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn pdl_launch_abi_matches_cuda_header_layout() {
        assert_eq!(core::mem::size_of::<CUlaunchAttribute>(), 72);
        assert_eq!(core::mem::align_of::<CUlaunchAttribute>(), 8);
        assert_eq!(core::mem::offset_of!(CUlaunchAttribute, id), 0);
        assert_eq!(core::mem::offset_of!(CUlaunchAttribute, value), 8);
        assert_eq!(core::mem::size_of::<CUlaunchConfig>(), 56);
        assert_eq!(core::mem::align_of::<CUlaunchConfig>(), 8);
        assert_eq!(core::mem::offset_of!(CUlaunchConfig, gridDimX), 0);
        assert_eq!(core::mem::offset_of!(CUlaunchConfig, blockDimX), 12);
        assert_eq!(core::mem::offset_of!(CUlaunchConfig, sharedMemBytes), 24);
        assert_eq!(core::mem::offset_of!(CUlaunchConfig, hStream), 32);
        assert_eq!(core::mem::offset_of!(CUlaunchConfig, attrs), 40);
        assert_eq!(core::mem::offset_of!(CUlaunchConfig, numAttrs), 48);
    }

    #[test]
    fn cuda_stack_limit_parser_enforces_guard_floor_and_skip_values() {
        assert_eq!(parse_cuda_stack_limit_bytes(None), Some(256));
        assert_eq!(parse_cuda_stack_limit_bytes(Some("")), Some(256));
        assert_eq!(parse_cuda_stack_limit_bytes(Some("0")), None);
        assert_eq!(parse_cuda_stack_limit_bytes(Some("off")), None);
        assert_eq!(parse_cuda_stack_limit_bytes(Some("false")), None);
        assert_eq!(parse_cuda_stack_limit_bytes(Some("64")), Some(128));
        assert_eq!(parse_cuda_stack_limit_bytes(Some("128")), Some(128));
        assert_eq!(parse_cuda_stack_limit_bytes(Some("256")), Some(256));
        assert_eq!(parse_cuda_stack_limit_bytes(Some("1024")), Some(1024));
        assert_eq!(
            parse_cuda_stack_limit_bytes(Some("not-a-number")),
            Some(256)
        );
    }

    #[test]
    fn device_arena_plan_alignment_disjointness_and_exact_granule_savings_772() {
        // 1) Alignment (256 B & 4096 B) and strict pairwise non-overlap.
        let mut plan = DeviceArenaPlan::new(DEVICE_ARENA_DEFAULT_ALIGN).unwrap();
        let a = plan.reserve(17).unwrap();
        let b = plan.reserve(1024 * 1024).unwrap();
        let c = plan.reserve_aligned(513, DEVICE_ARENA_PAGE_ALIGN).unwrap();
        let d = plan.reserve(0).unwrap();
        let e = plan.reserve(4096).unwrap();

        let layouts = [
            (plan.slice_layout(a), DEVICE_ARENA_DEFAULT_ALIGN),
            (plan.slice_layout(b), DEVICE_ARENA_DEFAULT_ALIGN),
            (plan.slice_layout(c), DEVICE_ARENA_PAGE_ALIGN),
            (plan.slice_layout(d), DEVICE_ARENA_DEFAULT_ALIGN),
            (plan.slice_layout(e), DEVICE_ARENA_DEFAULT_ALIGN),
        ];
        for (i, ((off, len), al)) in layouts.iter().enumerate() {
            assert_eq!(off % al, 0, "slice {i} offset {off} not aligned to {al}");
            if i + 1 < layouts.len() {
                let next_off = layouts[i + 1].0 .0;
                assert!(
                    off + (*len).max(16) <= next_off,
                    "slice {i} overlaps slice {}: {off} + {} > {next_off}",
                    i + 1,
                    (*len).max(16)
                );
            }
        }
        assert!(plan.total_bytes() >= layouts.last().unwrap().0 .0 + layouts.last().unwrap().0 .1);

        // 2) Checked overflow guards.
        assert_eq!(align_up(usize::MAX, 256), None);
        assert_eq!(align_up(128, 0), None);
        assert_eq!(align_up(128, 300), None);
        assert!(DeviceArenaPlan::new(300).is_err());

        // 3) Dual witnesses for exact granule savings (Astra_Help review on #772):
        //    (a) 160 × exact 1 MiB buffers (40 routers + 120 shared weights):
        //        320 MiB individual -> 160 MiB packed => EXACT 160 MiB saved!
        let mib = 1024 * 1024;
        let qwen4_1mib = vec![mib; 160];
        let (indiv_a, arena_a, saved_a) =
            exact_arena_granule_savings(&qwen4_1mib, DEVICE_ARENA_DEFAULT_ALIGN);
        assert_eq!(indiv_a, 320 * mib);
        assert_eq!(arena_a, 160 * mib);
        assert_eq!(saved_a, 160 * mib);

        //    (b) Astra_Help counterexample to naive `(n - 1) - 2 MiB` lower bound:
        //        4 × (2 MiB - 256 B) => 8 MiB individual, 8 MiB packed => EXACT 0 B saved!
        let near_2mib = vec![2 * mib - 256; 4];
        let (indiv_b, arena_b, saved_b) =
            exact_arena_granule_savings(&near_2mib, DEVICE_ARENA_DEFAULT_ALIGN);
        assert_eq!(indiv_b, 8 * mib);
        assert_eq!(arena_b, 8 * mib);
        assert_eq!(saved_b, 0);
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn device_arena_gpu_alignment_canary_and_lifetime_772() -> Result<(), String> {
        let ctx = CudaContextHandle::init(0)?;

        // 1) Exact 2-pass arena with 256 B + 4096 B slices interleaved with canary guard slices.
        let mut plan = DeviceArenaPlan::new(DEVICE_ARENA_DEFAULT_ALIGN)?;
        let id_c0 = plan.reserve(256)?;
        let id_s0 = plan.reserve(1024 * 1024)?;
        let id_c1 = plan.reserve(256)?;
        let id_s1 = plan.reserve_aligned(1024 * 1024 + 512, DEVICE_ARENA_PAGE_ALIGN)?;
        let id_c2 = plan.reserve(256)?;
        let mut arena = plan.build_with_flag(&ctx, true, true)?;
        assert!(arena.used_contiguous_arena());

        let c0 = arena.take(id_c0);
        let s0 = arena.take(id_s0);
        let c1 = arena.take(id_c1);
        let s1 = arena.take(id_s1);
        let c2 = arena.take(id_c2);
        // Drop the `DeviceArena` container immediately to verify owner lifetime safety.
        drop(arena);

        // Real GPU pointer alignment & shared owner checks.
        assert!(c0.is_arena_backed() && s0.is_arena_backed() && s1.is_arena_backed());
        assert_eq!(c0.arena_owner_ptr(), s0.arena_owner_ptr());
        assert_eq!(s0.arena_owner_ptr(), s1.arena_owner_ptr());
        assert_eq!(s0.ptr % (DEVICE_ARENA_DEFAULT_ALIGN as u64), 0);
        assert_eq!(s1.ptr % (DEVICE_ARENA_PAGE_ALIGN as u64), 0);
        assert!(c0.ptr + (c0.byte_len as u64) <= s0.ptr);
        assert!(s0.ptr + (s0.byte_len as u64) <= c1.ptr);
        assert!(c1.ptr + (c1.byte_len as u64) <= s1.ptr);
        assert!(s1.ptr + (s1.byte_len as u64) <= c2.ptr);

        // Fill canary guards with `0xDEAD_BEEF`, then overwrite full adjacent payload slices.
        let canary_pat: Vec<u8> = [0xEFu8, 0xBE, 0xAD, 0xDE].repeat(64);
        c0.copy_from_host_bytes_fenced(&canary_pat)?;
        c1.copy_from_host_bytes_fenced(&canary_pat)?;
        c2.copy_from_host_bytes_fenced(&canary_pat)?;

        let pay0 = vec![0x5Au8; s0.byte_len];
        let pay1 = vec![0xA5u8; s1.byte_len];
        s0.copy_from_host_bytes_fenced(&pay0)?;
        s1.copy_from_host_bytes_fenced(&pay1)?;

        // Verify zero boundary corruption across adjacent slices and canaries.
        let mut chk = vec![0u8; 256];
        for (name, cbuf) in [("c0", &c0), ("c1", &c1), ("c2", &c2)] {
            cbuf.copy_to_host_bytes(&mut chk)?;
            assert_eq!(chk, canary_pat, "canary {name} corrupted by adjacent slice");
        }
        let mut r0 = vec![0u8; s0.byte_len];
        let mut r1 = vec![0u8; s1.byte_len];
        s0.copy_to_host_bytes(&mut r0)?;
        s1.copy_to_host_bytes(&mut r1)?;
        assert_eq!(r0, pay0);
        assert_eq!(r1, pay1);

        // Drop all slices except `s1`, verify `s1` still reads intact (Arc owner alive), then drop.
        drop((c0, s0, c1, c2));
        r1.fill(0);
        s1.copy_to_host_bytes(&mut r1)?;
        assert_eq!(r1, pay1);
        drop(s1);

        // 2) Exact 2-pass `DeviceArenaPlan` real `cuMemGetInfo_v2` VRAM savings check on
        //    64 × 1.25 MiB (just above the 1 MiB CUDA 13.x driver sub-allocator cliff:
        //    64 × 2 MiB = 128 MiB individual vs 80 MiB packed => +48 MiB real VRAM saved!).
        let chunk_sz = 1280 * 1024; // 1.25 MiB (> 1 MiB cliff!)
        let (free_base, _) = ctx.mem_info()?;
        let mut indiv_bufs = Vec::with_capacity(64);
        for _ in 0..64 {
            indiv_bufs.push(DeviceBuf::alloc_zeroed(&ctx, chunk_sz)?);
        }
        let (free_indiv, _) = ctx.mem_info()?;
        let used_indiv = free_base.saturating_sub(free_indiv);
        drop(indiv_bufs);

        let (free_base2, _) = ctx.mem_info()?;
        let mut plan64 = DeviceArenaPlan::new(DEVICE_ARENA_DEFAULT_ALIGN)?;
        let mut ids64 = Vec::with_capacity(64);
        for _ in 0..64 {
            ids64.push(plan64.reserve(chunk_sz)?);
        }
        let mut arena64 = plan64.build_with_flag(&ctx, true, true)?;
        assert!(arena64.used_contiguous_arena());
        let pooled_bufs: Vec<DeviceBuf> = ids64.into_iter().map(|id| arena64.take(id)).collect();
        drop(arena64);
        let (free_pooled, _) = ctx.mem_info()?;
        let used_pooled = free_base2.saturating_sub(free_pooled);
        for b in &pooled_bufs {
            assert_eq!(b.ptr % (DEVICE_ARENA_DEFAULT_ALIGN as u64), 0);
        }
        drop(pooled_bufs);
        let (free_after_drop, _) = ctx.mem_info()?;
        eprintln!(
            "[#772 GPU Arena Test] 64x1.25MiB: indiv_used={:.1} MiB, arena_used={:.1} MiB, saved={:.1} MiB, leaked_after_drop={:.1} MiB",
            used_indiv as f64 / 1048576.0,
            used_pooled as f64 / 1048576.0,
            used_indiv.saturating_sub(used_pooled) as f64 / 1048576.0,
            free_base2.saturating_sub(free_after_drop) as f64 / 1048576.0,
        );
        // On Blackwell / CUDA 13.x: 64 × 1.25 MiB uses 128 MiB individual vs 80 MiB packed (+48 MiB)!
        assert!(
            used_pooled < used_indiv,
            "arena VRAM ({used_pooled}) must strictly beat individual ({used_indiv}) for 64x1.25MiB"
        );
        Ok(())
    }

    #[test]
    fn vmm_cow_abi_and_granule_math_808() {
        use crate::generated_spec::{
            VMM_MEM_ACCESS_DESC_ALIGN_899, VMM_MEM_ACCESS_DESC_FLAGS_OFFSET_899,
            VMM_MEM_ACCESS_DESC_LOCATION_ID_OFFSET_899,
            VMM_MEM_ACCESS_DESC_LOCATION_LOC_TYPE_OFFSET_899,
            VMM_MEM_ACCESS_DESC_LOCATION_OFFSET_899, VMM_MEM_ACCESS_DESC_SIZE_899,
            VMM_MEM_ALLOC_FLAGS_ALIGN_899, VMM_MEM_ALLOC_FLAGS_SIZE_899,
            VMM_MEM_ALLOC_PROP_ALIGN_899, VMM_MEM_ALLOC_PROP_ALLOC_FLAGS_OFFSET_899,
            VMM_MEM_ALLOC_PROP_ALLOC_TYPE_OFFSET_899, VMM_MEM_ALLOC_PROP_HANDLE_TYPES_OFFSET_899,
            VMM_MEM_ALLOC_PROP_LOCATION_ID_OFFSET_899,
            VMM_MEM_ALLOC_PROP_LOCATION_LOC_TYPE_OFFSET_899,
            VMM_MEM_ALLOC_PROP_LOCATION_OFFSET_899, VMM_MEM_ALLOC_PROP_SIZE_899,
            VMM_MEM_ALLOC_PROP_WIN32_META_OFFSET_899, VMM_MEM_LOCATION_ALIGN_899,
            VMM_MEM_LOCATION_ID_OFFSET_899, VMM_MEM_LOCATION_LOC_TYPE_OFFSET_899,
            VMM_MEM_LOCATION_SIZE_899,
        };
        use core::mem::{align_of, offset_of, size_of};

        assert_eq!(size_of::<CUmemGenericAllocationHandle>(), 8);
        assert_eq!(size_of::<CUmemLocation>(), VMM_MEM_LOCATION_SIZE_899);
        assert_eq!(align_of::<CUmemLocation>(), VMM_MEM_LOCATION_ALIGN_899);
        assert_eq!(
            offset_of!(CUmemLocation, loc_type),
            VMM_MEM_LOCATION_LOC_TYPE_OFFSET_899
        );
        assert_eq!(
            offset_of!(CUmemLocation, id),
            VMM_MEM_LOCATION_ID_OFFSET_899
        );

        assert_eq!(size_of::<CUmemAllocFlags>(), VMM_MEM_ALLOC_FLAGS_SIZE_899);
        assert_eq!(align_of::<CUmemAllocFlags>(), VMM_MEM_ALLOC_FLAGS_ALIGN_899);

        assert_eq!(
            size_of::<CUmemAllocationProp>(),
            VMM_MEM_ALLOC_PROP_SIZE_899
        );
        assert_eq!(
            align_of::<CUmemAllocationProp>(),
            VMM_MEM_ALLOC_PROP_ALIGN_899
        );
        assert_eq!(
            offset_of!(CUmemAllocationProp, alloc_type),
            VMM_MEM_ALLOC_PROP_ALLOC_TYPE_OFFSET_899
        );
        assert_eq!(
            offset_of!(CUmemAllocationProp, requested_handle_types),
            VMM_MEM_ALLOC_PROP_HANDLE_TYPES_OFFSET_899
        );
        assert_eq!(
            offset_of!(CUmemAllocationProp, location),
            VMM_MEM_ALLOC_PROP_LOCATION_OFFSET_899
        );
        assert_eq!(
            offset_of!(CUmemAllocationProp, location.loc_type),
            VMM_MEM_ALLOC_PROP_LOCATION_LOC_TYPE_OFFSET_899
        );
        assert_eq!(
            offset_of!(CUmemAllocationProp, location.id),
            VMM_MEM_ALLOC_PROP_LOCATION_ID_OFFSET_899
        );
        assert_eq!(
            offset_of!(CUmemAllocationProp, win32_handle_meta_data),
            VMM_MEM_ALLOC_PROP_WIN32_META_OFFSET_899
        );
        assert_eq!(
            offset_of!(CUmemAllocationProp, alloc_flags),
            VMM_MEM_ALLOC_PROP_ALLOC_FLAGS_OFFSET_899
        );

        assert_eq!(size_of::<CUmemAccessDesc>(), VMM_MEM_ACCESS_DESC_SIZE_899);
        assert_eq!(align_of::<CUmemAccessDesc>(), VMM_MEM_ACCESS_DESC_ALIGN_899);
        assert_eq!(
            offset_of!(CUmemAccessDesc, location),
            VMM_MEM_ACCESS_DESC_LOCATION_OFFSET_899
        );
        assert_eq!(
            offset_of!(CUmemAccessDesc, location.loc_type),
            VMM_MEM_ACCESS_DESC_LOCATION_LOC_TYPE_OFFSET_899
        );
        assert_eq!(
            offset_of!(CUmemAccessDesc, location.id),
            VMM_MEM_ACCESS_DESC_LOCATION_ID_OFFSET_899
        );
        assert_eq!(
            offset_of!(CUmemAccessDesc, flags),
            VMM_MEM_ACCESS_DESC_FLAGS_OFFSET_899
        );

        // `#899` negative control: swapping two equal-width fields (`loc_type` <-> `id`) preserves
        // total size (8 B) and alignment (4 B) yet MUST be caught by offset comparison.
        #[repr(C)]
        struct CUmemLocationSwapped899 {
            id: c_int,
            loc_type: c_int,
        }
        assert_eq!(
            size_of::<CUmemLocationSwapped899>(),
            VMM_MEM_LOCATION_SIZE_899
        );
        assert_eq!(
            align_of::<CUmemLocationSwapped899>(),
            VMM_MEM_LOCATION_ALIGN_899
        );
        assert_ne!(
            offset_of!(CUmemLocationSwapped899, loc_type),
            VMM_MEM_LOCATION_LOC_TYPE_OFFSET_899
        );
        assert_ne!(
            offset_of!(CUmemLocationSwapped899, id),
            VMM_MEM_LOCATION_ID_OFFSET_899
        );
    }

    #[test]
    #[ignore = "requires Blackwell Linux GPU with CUDA VMM support"]
    fn vmm_cow_gpu_share_privatize_drop_and_vram_savings_808() -> Result<(), String> {
        let ctx = CudaContextHandle::init(0)?;
        let gran = ctx
            .vmm_granule_bytes()
            .ok_or("active GPU does not support CUDA VMM")?;
        assert!(gran >= 2 * 1024 * 1024);
        let buf_bytes = 5 * gran; // 10 MiB (5 granules)
        let prefix_bytes = 3 * gran + 4096; // 3 full RO granules + 4 KiB boundary tail

        let (free_0, _) = ctx.mem_info()?;
        let mut src = DeviceBuf::alloc_vmm_cow_reserved(&ctx, buf_bytes)?;
        let mut dst = DeviceBuf::alloc_vmm_cow_reserved(&ctx, buf_bytes)?;
        // Demand-backed reserve commits 0 physical VRAM upfront!
        let (free_reserved, _) = ctx.mem_info()?;
        assert_eq!(
            free_0.saturating_sub(free_reserved),
            0,
            "VMM reserve must commit 0 physical bytes upfront"
        );

        // Populate `src` `[0, prefix_bytes)` with deterministic pattern.
        src.vmm_ensure_rw_range(0, prefix_bytes)?;
        let pattern: Vec<u8> = (0..prefix_bytes)
            .map(|i| ((i.wrapping_mul(37) ^ (i >> 8) ^ 0xA5) & 0xFF) as u8)
            .collect();
        src.copy_from_host_bytes_fenced(&pattern)?;

        // Share prefix from `src` -> `dst`: 3 full granules RO + 4 KiB copied into private granule 3.
        let n_ro = dst.vmm_share_prefix_from(&mut src, prefix_bytes)?.unwrap();
        assert_eq!(n_ro, 3);
        ctx.sync_compute()?;

        // Verify bit-exact parity of `[0, prefix_bytes)` in `dst`.
        let mut readback = vec![0u8; prefix_bytes];
        dst.copy_to_host_bytes(&mut readback)?;
        assert_eq!(
            readback, pattern,
            "dst shared prefix + boundary must be bit-exact"
        );

        // Verify deduplicated physical handle accounting: 3 shared + 2 private boundary = 5 granules (not 8!).
        let mut handles = Vec::new();
        src.vmm_collect_handles(&mut handles);
        dst.vmm_collect_handles(&mut handles);
        let mut uniq = std::collections::HashSet::new();
        for &(h, _) in &handles {
            uniq.insert(h);
        }
        assert_eq!(
            uniq.len(),
            5,
            "3 shared + 2 private boundary = 5 unique granules"
        );
        assert_eq!(
            handles.len(),
            8,
            "4 mapped on src + 4 mapped on dst = 8 logical"
        );

        // Boundary CoW rewind on `dst` at `1 * gran + 1234`: preserves `[0, 1*gran + 1234)` on `dst`
        // AND leaves `src` completely untouched!
        let rewind_off = gran + 1234;
        let priv_cnt = dst.vmm_privatize_from(rewind_off)?;
        assert_eq!(priv_cnt, 2, "granules 1 and 2 privatized on dst");
        let overwrite = vec![0x5Au8; 256];
        dst.copy_from_host_at(rewind_off, &overwrite)?;
        ctx.sync_compute()?;

        // Check `dst` preserved `[0, rewind_off)` and wrote `[rewind_off, rewind_off+256)`.
        let mut dst_check = vec![0u8; rewind_off + 256];
        dst.copy_to_host_bytes(&mut dst_check)?;
        assert_eq!(&dst_check[..rewind_off], &pattern[..rewind_off]);
        assert_eq!(&dst_check[rewind_off..], &overwrite[..]);

        // Check `src` remained 100% bit-exact untouched!
        let mut src_check = vec![0u8; prefix_bytes];
        src.copy_to_host_bytes(&mut src_check)?;
        assert_eq!(src_check, pattern, "src must be untouched after dst CoW");

        // `drop_shared` on `dst` releases granule 0 -> `src` granule 0 now has `strong_count == 1`
        // -> `src.vmm_privatize_from(0)` promotes ALL granules with ZERO physical VRAM growth!
        assert_eq!(dst.vmm_drop_shared()?, 1);
        let (free_before_promo, _) = ctx.mem_info()?;
        let promoted = src.vmm_privatize_from(0)?;
        assert!(promoted >= 1);
        let (free_after_promo, _) = ctx.mem_info()?;
        assert_eq!(
            free_before_promo.saturating_sub(free_after_promo),
            0,
            "strong_count==1 promotion must allocate 0 extra physical VRAM"
        );

        drop(dst);
        drop(src);
        let (free_end, _) = ctx.mem_info()?;
        assert_eq!(
            free_0.saturating_sub(free_end),
            0,
            "all VMM physical VRAM must be released cleanly with 0 leak"
        );
        Ok(())
    }

    #[test]
    fn vmm_generic_compression_ssot_fail_closed_and_abi_offset_967() {
        // 1. Verify CUDA 13.0 `<cuda.h>` constants and nested byte offset (`VramAdmission.lean` #967).
        assert_eq!(CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED, 107);
        assert_eq!(CU_MEM_ALLOCATION_COMP_NONE, 0);
        assert_eq!(CU_MEM_ALLOCATION_COMP_GENERIC, 1);
        assert_eq!(
            core::mem::offset_of!(CUmemAllocationProp, alloc_flags)
                + core::mem::offset_of!(CUmemAllocFlags, compression_type),
            24,
            "CUmemAllocationProp.alloc_flags.compression_type nested offset must equal Lean SSOT 24"
        );

        // 2. Exhaustive truth table over Lean-emitted `select_vmm_compression_type_967_ir`:
        //    returns `1` (COMP_GENERIC) iff ALL four guards hold simultaneously.
        for single_gpu in [false, true] {
            for handle_types in [0u64, 1, 2, 4] {
                for dev_supported in [false, true] {
                    for env_opt in [false, true] {
                        let expected =
                            u64::from(single_gpu && handle_types == 0 && dev_supported && env_opt);
                        let got = crate::generated_low_ir::select_vmm_compression_type_967_ir(
                            single_gpu,
                            handle_types,
                            dev_supported,
                            env_opt,
                        );
                        assert_eq!(
                            got, expected,
                            "mismatch for ({single_gpu}, {handle_types}, {dev_supported}, {env_opt})"
                        );
                    }
                }
            }
        }

        // 3. Env parser defaults to opt-in (`false`) and parses explicit opt-in tokens cleanly.
        assert!(!parse_vmm_comp_generic_env_967(None));
        assert!(!parse_vmm_comp_generic_env_967(Some("")));
        assert!(!parse_vmm_comp_generic_env_967(Some("0")));
        assert!(!parse_vmm_comp_generic_env_967(Some("false")));
        assert!(parse_vmm_comp_generic_env_967(Some("1")));
        assert!(parse_vmm_comp_generic_env_967(Some("true")));
        assert!(parse_vmm_comp_generic_env_967(Some("ON")));
    }

    #[test]
    #[ignore = "requires Blackwell Linux GPU with LEANSONIC_VMM_COMP_GENERIC=1 (#967)"]
    fn vmm_generic_compression_gpu_grant_telemetry_and_0ulp_967() -> Result<(), String> {
        let ctx = CudaContextHandle::init(0)?;
        assert!(
            ctx.vmm_generic_compression_supported,
            "Blackwell GPU must report CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED (107) == 1"
        );
        let gran = ctx
            .vmm_granule_bytes()
            .ok_or_else(|| "CUDA VMM unsupported".to_string())?;
        assert!(gran > 0 && gran.is_power_of_two());
        let (free_0, _) = ctx.mem_info()?;
        let (req_0, grant_0) = ctx.vmm_compression_telemetry();
        let mut buf = DeviceBuf::alloc_vmm_cow_reserved(&ctx, gran * 2)?;
        buf.vmm_ensure_rw_range(0, gran * 2)?;
        let mut pattern = vec![0u8; gran * 2];
        for (i, b) in pattern.iter_mut().enumerate() {
            *b = ((i & 0xFF) ^ ((i >> 8) & 0x0F)) as u8;
        }
        buf.copy_from_host_at(0, &pattern)?;
        ctx.sync_compute()?;
        let mut out = vec![0u8; gran * 2];
        buf.copy_to_host_bytes(&mut out)?;
        assert_eq!(
            out, pattern,
            "VMM generic compression round-trip must be 0-ULP"
        );
        let (req_1, grant_1) = ctx.vmm_compression_telemetry();
        if ctx.selected_vmm_compression_type() == CU_MEM_ALLOCATION_COMP_GENERIC {
            assert_eq!(req_1 - req_0, 2, "expected 2 requested compressed granules");
            assert_eq!(
                grant_1 - grant_0,
                2,
                "expected 2 hardware-granted compressed granules"
            );
        }
        drop(buf);
        let (free_end, _) = ctx.mem_info()?;
        assert_eq!(free_0.saturating_sub(free_end), 0, "0 B VRAM leak");
        Ok(())
    }

    #[test]
    fn cuda_launch_contract_lean_ssot_boundaries_and_red_green_1029() {
        use crate::generated_low_ir::validate_cuda_launch_contract;

        // Independent exact u128 oracle matching Lean `validateCudaLaunchContract`
        let oracle = |c: CudaLaunchContract| -> bool {
            let cap: u128 = if c.opt_in_max_smem { 101_376 } else { 65_536 };
            c.grid_x > 0
                && c.grid_y > 0
                && c.grid_y <= 65_535
                && c.grid_z > 0
                && c.grid_z <= 65_535
                && c.block_x > 0
                && c.block_x <= 1024
                && c.block_x.is_multiple_of(32)
                && c.min_bar_threads <= c.block_x
                && (c.static_smem_bytes as u128) + (c.dynamic_smem_bytes as u128) <= cap
        };

        // 1. Differential parity across all critical boundaries (0, 31, 32, 1024, 1025, 65536, 65537,
        //    101376, 101377, u32::MAX wrap-inducing pairs)
        let boundary_cases: [CudaLaunchContract; 16] = [
            CudaLaunchContract::new((1, 1, 1), 32, 0, 0, false, 0),
            CudaLaunchContract::new((1, 65_535, 65_535), 1024, 0, 65_536, false, 1024),
            CudaLaunchContract::new((1, 1, 1), 128, 32_768, 32_768, false, 128),
            CudaLaunchContract::new((1, 1, 1), 128, 0, 101_376, true, 128),
            // Rejections:
            CudaLaunchContract::new((0, 1, 1), 128, 0, 0, false, 0),
            CudaLaunchContract::new((1, 0, 1), 128, 0, 0, false, 0),
            CudaLaunchContract::new((1, 65_536, 1), 128, 0, 0, false, 0),
            CudaLaunchContract::new((1, 1, 0), 128, 0, 0, false, 0),
            CudaLaunchContract::new((1, 1, 65_536), 128, 0, 0, false, 0),
            CudaLaunchContract::new((1, 1, 1), 0, 0, 0, false, 0),
            CudaLaunchContract::new((1, 1, 1), 31, 0, 0, false, 0),
            CudaLaunchContract::new((1, 1, 1), 1025, 0, 0, false, 0),
            // Gate 5 Red->Green targets:
            // (a) > 64 KiB dyn SMEM without opt-in (`65536 + 16`)
            CudaLaunchContract::new((1, 1, 1), 128, 0, 65_536 + 16, false, 0),
            // (b) > 99 KiB dyn SMEM even with opt-in (`101376 + 1`)
            CudaLaunchContract::new((1, 1, 1), 128, 0, 101_377, true, 0),
            // (c) `blockX < ptx_min_bar_sync_threads` (deadlock hazard)
            CudaLaunchContract::new((1, 1, 1), 128, 0, 0, false, 256),
            // (d) `u32` wrap-inducing SMEM pair (`static=16, dyn=u32::MAX` -> wrapping_add == 15 <= 65536!)
            CudaLaunchContract::new((1, 1, 1), 128, 16, u32::MAX, true, 0),
        ];

        for (idx, c) in boundary_cases.iter().enumerate() {
            let want = oracle(*c);
            assert_eq!(
                c.is_valid(),
                want,
                "case {idx}: CudaLaunchContract mismatch"
            );
            assert_eq!(
                validate_cuda_launch_contract(
                    c.grid_x as u64,
                    c.grid_y as u64,
                    c.grid_z as u64,
                    c.block_x as u64,
                    c.static_smem_bytes as u64,
                    c.dynamic_smem_bytes as u64,
                    c.opt_in_max_smem,
                    c.min_bar_threads as u64,
                ),
                want,
                "case {idx}: LowRustIR mismatch"
            );
            assert_eq!(c.verify("unit_test_1029").is_ok(), want);
        }

        // Verify naive wrapping_add would have been fooled by case 15 while Lean SSOT catches it
        assert!(16u32.wrapping_add(u32::MAX) <= 65_536);
        assert!(boundary_cases[15].verify("wrap_test").is_err());
        assert!(boundary_cases[12].verify("no_optin_smem").is_err());
        assert!(boundary_cases[14].verify("bar_sync_deadlock").is_err());
    }

    #[test]
    fn red_green_1092_output_tile_partition_and_panic_free_dma_range_contracts() {
        use crate::generated_low_ir::{validate_device_copy_range, validate_output_tile_partition};

        // 1. Exact u128 oracle parity for `validate_output_tile_partition` (no output-block revisit).
        let tile_oracle = |grid: u64, tile: u64, total: u64, stride: u64, tail: bool| -> bool {
            if grid == 0 || tile == 0 || stride < tile || total == 0 {
                return false;
            }
            let last_start = (grid as u128 - 1) * (stride as u128);
            let last_end = last_start + (tile as u128);
            if last_end > u64::MAX as u128 {
                return false;
            }
            if tail {
                last_start < (total as u128)
            } else {
                last_end <= (total as u128)
            }
        };

        let tile_cases: [(u64, u64, u64, u64, bool); 12] = [
            // Clean tight & strided & guarded-tail partitions:
            (4, 64, 256, 64, false),
            (4, 64, 512, 128, false),
            (4, 64, 255, 64, true),
            (1, 1, 1, 1, false),
            // Rejections:
            (4, 64, 512, 63, false), // 1-elem adjacent tile overlap!
            (4, 64, 512, 63, true),  // 1-elem overlap even with tail guard
            (4, 64, 255, 64, false), // strict-mode tail OOB by 1 elem
            (5, 64, 256, 64, true),  // empty 5th tile starts at total=256
            (0, 64, 256, 64, false), // zero grid
            (4, 0, 256, 64, false),  // zero tile
            ((1u64 << 32) + 1, 64, u64::MAX, 1u64 << 32, true), // u64::MAX mul wrap!
            (2, u64::MAX, u64::MAX, u64::MAX, true), // u64::MAX end wrap!
        ];
        for (idx, &(g, t, tot, s, tail)) in tile_cases.iter().enumerate() {
            let want = tile_oracle(g, t, tot, s, tail);
            assert_eq!(
                validate_output_tile_partition(g, t, tot, s, tail),
                want,
                "tile case {idx}: ({g}, {t}, {tot}, {s}, {tail})"
            );
        }

        // CudaLaunchContract::verify_output_tile_partition wiring:
        let base = CudaLaunchContract::new((4, 1, 1), 128, 0, 0, false, 0);
        assert!(base
            .verify_output_tile_partition("clean_tight", 64, 256, 64, false)
            .is_ok());
        assert!(base
            .verify_output_tile_partition("overlap_1elem", 64, 512, 63, false)
            .is_err());
        assert!(base
            .verify_output_tile_partition("tail_oob_strict", 64, 255, 64, false)
            .is_err());
        assert!(base
            .verify_output_tile_partition("tail_ok_guarded", 64, 255, 64, true)
            .is_ok());

        // 2. Exact u128 oracle parity & panic-freedom for `validate_device_copy_range_checked`.
        let dma_oracle = |base: u64, buf: u64, off: u64, copy: u64| -> bool {
            let off_u = off as u128;
            let copy_u = copy as u128;
            let base_u = base as u128;
            off_u + copy_u <= (buf as u128) && base_u + off_u + copy_u <= (u64::MAX as u128)
        };
        let dma_cases: [(u64, usize, usize, usize); 10] = [
            (0x1000, 1024, 0, 1024),
            (0x1000, 1024, 512, 512),
            (0x1000, 1024, 1024, 0),
            (0x1000, 0, 0, 0),
            // Rejections (MUST return Err without panicking!):
            (0x1000, 1024, 0, 1025),             // 1-byte DMA overflow
            (0x1000, 1024, 1024, 1),             // offset == len, copy == 1
            (0x1000, 1024, usize::MAX, 1),       // offset + copy usize/u64 wrap
            (0x1000, usize::MAX, usize::MAX, 1), // buf == usize::MAX wrap
            (u64::MAX - 8, 1024, 16, 1),         // base_ptr + offset u64 wrap
            (u64::MAX - 8, 1024, 4, 8),          // base_ptr + offset + copy u64 wrap
        ];
        for (idx, &(ptr, buf_len, off, copy)) in dma_cases.iter().enumerate() {
            let want = dma_oracle(ptr, buf_len as u64, off as u64, copy as u64);
            assert_eq!(
                validate_device_copy_range(ptr, buf_len as u64, off as u64, copy as u64),
                want,
                "dma IR case {idx}"
            );
            let res = validate_device_copy_range_checked(ptr, buf_len, off, copy, "unit_1092");
            assert_eq!(res.is_ok(), want, "dma checked case {idx}: {res:?}");
            if want {
                assert_eq!(res.unwrap(), ptr + off as u64);
            }
        }
    }

    #[test]
    fn red_green_1170_cuda_ffi_ssot_boundaries_and_arena_overflow() {
        assert_eq!(parse_cuda_stack_limit_bytes(Some("0")), None);
        assert_eq!(
            parse_cuda_stack_limit_bytes(Some("1")),
            Some(MIN_SAFE_CUDA_STACK_BYTES)
        );
        assert_eq!(
            parse_cuda_stack_limit_bytes(Some("127")),
            Some(MIN_SAFE_CUDA_STACK_BYTES)
        );
        assert_eq!(parse_cuda_stack_limit_bytes(Some("512")), Some(512));
        assert_eq!(align_up(1, 0), None);
        assert_eq!(align_up(1, 300), None);
        assert_eq!(align_up(usize::MAX, 256), None);
        assert_eq!(align_up(257, 256), Some(512));
        assert_eq!(cuda_driver_phys_bytes(0), 0);
        assert_eq!(
            cuda_driver_phys_bytes(CUDA_DRIVER_SUBALLOC_MAX_BYTES),
            CUDA_DRIVER_SUBALLOC_MAX_BYTES
        );
        assert_eq!(
            cuda_driver_phys_bytes(CUDA_DRIVER_SUBALLOC_MAX_BYTES + 1),
            CUDA_PHYS_GRANULE_BYTES
        );
        assert!(DeviceArenaPlan::new(300).is_err());
        let mut plan = DeviceArenaPlan::new(256).unwrap();
        assert!(plan.reserve_aligned(64, 300).is_err());
    }
}
