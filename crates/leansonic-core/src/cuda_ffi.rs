//! Zero-Dependency Dynamic CUDA Driver (`libcuda.so.1`) & NVRTC (`libnvrtc.so`) FFI.
//!
//! Binds NVIDIA Driver API symbols at runtime via POSIX `dlopen`/`dlsym` so `LeanSonic`
//! compiles with zero third-party crates on macOS/CPU CI and drives `sm_120` Blackwell GPUs
//! natively on Linux Blackwell GPUs (e.g. RTX PRO 5000 / PRO 4500 / RTX 5070 Ti), including CUDA Graphs
//! and Pinned Device-Mapped Host RAM (`cuMemHostAlloc`) for Spilled Mode.

#![allow(non_camel_case_types, non_snake_case)]

use core::ffi::{c_char, c_int, c_uint, c_void};
use std::ffi::CString;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::Arc;

use crate::generated_sku_portability::BlackwellArch;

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

pub const CUDA_SUCCESS: CUresult = 0;
pub const CU_MEMHOSTALLOC_PORTABLE: c_uint = 0x01;
pub const CU_MEMHOSTALLOC_DEVICEMAP: c_uint = 0x02;
pub const CU_STREAM_NON_BLOCKING: c_uint = 0x01;
pub const CU_EVENT_DISABLE_TIMING: c_uint = 0x02;
pub const CU_STREAM_CAPTURE_MODE_GLOBAL: c_int = 0;
pub const CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION: c_int = 6;
pub const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
pub const CU_DEVICE_ATTRIBUTE_INTEGRATED: c_int = 18;
pub const CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE: c_int = 38;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
pub const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR: c_int = 81;
pub const CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR: c_int = 82;
pub const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN: c_int = 97;
/// CUDA Driver API `CUlimit::CU_LIMIT_STACK_SIZE` (`0x00`, per-thread ABI call stack size).
pub const CU_LIMIT_STACK_SIZE: c_int = 0x00;
/// Default per-thread CUDA ABI stack limit (`256 B`, safe because all LeanSonic kernels enforce
/// `LOCAL: 0` / `STACK: 0` and zero dynamic recursion; #655).
pub const DEFAULT_CUDA_STACK_BYTES: usize = 256;
/// Hard safety floor for `CU_LIMIT_STACK_SIZE` (`128 B`; non-zero values `< 128` clamp up).
pub const MIN_SAFE_CUDA_STACK_BYTES: usize = 128;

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
        Ok(0) => None,
        Ok(n) => Some(n.max(MIN_SAFE_CUDA_STACK_BYTES)),
        Err(_) => Some(DEFAULT_CUDA_STACK_BYTES),
    }
}

/// Minor compute capability of the active Blackwell device (`0` for `sm_120a`, `1` for `sm_121a`).
static ACTIVE_BLACKWELL_MINOR: AtomicI32 = AtomicI32::new(0);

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
pub union CUlaunchAttributeValue {
    pub programmatic_stream_serialization_allowed: c_int,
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

const RTLD_NOW: c_int = 2;
#[cfg(target_os = "linux")]
const RTLD_GLOBAL: c_int = 0x100;
#[cfg(all(unix, not(target_os = "linux")))]
const RTLD_GLOBAL: c_int = 0x8;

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
    pub cuStreamCreate: unsafe extern "C" fn(*mut CUstream, c_uint) -> CUresult,
    pub cuStreamSynchronize: unsafe extern "C" fn(CUstream) -> CUresult,
    pub cuEventCreate: unsafe extern "C" fn(*mut CUevent, c_uint) -> CUresult,
    pub cuEventRecord: unsafe extern "C" fn(CUevent, CUstream) -> CUresult,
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
    pub compute_stream: CUstream,
    pub h2d_stream: CUstream,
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
                cuModuleLoadData: load_sym(lib, "cuModuleLoadData")?,
                cuModuleGetFunction: load_sym(lib, "cuModuleGetFunction")?,
                cuFuncSetAttribute: load_sym(lib, "cuFuncSetAttribute")?,
                cuLaunchKernel: load_sym(lib, "cuLaunchKernel")?,
                cuLaunchKernelEx: load_sym(lib, "cuLaunchKernelEx").ok(),
                cuStreamCreate: load_sym(lib, "cuStreamCreate")?,
                cuStreamSynchronize: load_sym(lib, "cuStreamSynchronize")?,
                cuEventCreate: load_sym(lib, "cuEventCreate")?,
                cuEventRecord: load_sym(lib, "cuEventRecord")?,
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
            let mut handle = Self {
                api,
                device: dev,
                ctx,
                device_name,
                device_uuid,
                l2_cache_bytes,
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
}

impl Drop for CudaContextHandle {
    fn drop(&mut self) {
        // The driver also releases the streams, modules and events owned by this context.
        unsafe { (self.api.cuCtxDestroy_v2)(self.ctx) };
    }
}

pub struct DeviceBuf {
    ctx: Arc<CudaContextHandle>,
    pub ptr: CUdeviceptr,
    pub byte_len: usize,
    /// Optional backing slab when this `DeviceBuf` is a sub-slice carved from a contiguous
    /// [`DeviceArena`] or [`DeviceArenaPool`] (`#772`). `Drop` only calls `cuMemFree_v2` on
    /// root allocations (`arena_owner.is_none()`), so the backing slab lives strictly as long
    /// as at least one sub-slice references it.
    arena_owner: Option<Arc<DeviceBuf>>,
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
            arena_owner: None,
        })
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
            arena_owner: Some(Arc::clone(owner)),
        })
    }

    /// Returns `true` when this buffer is backed by a contiguous [`DeviceArena`] slab.
    #[inline]
    pub fn is_arena_backed(&self) -> bool {
        self.arena_owner.is_some()
    }

    /// Returns the base device address of the backing arena slab, if arena-backed.
    #[inline]
    pub fn arena_owner_ptr(&self) -> Option<CUdeviceptr> {
        self.arena_owner.as_ref().map(|o| o.ptr)
    }

    pub fn alloc_zeroed(ctx: &Arc<CudaContextHandle>, byte_len: usize) -> Result<Self, String> {
        let alloc_len = byte_len.max(16);
        let buf = Self::alloc_uninit(ctx, byte_len)?;
        // `cuMemsetD8` on device memory is asynchronous and runs on the legacy stream, which the
        // engine's non-blocking streams do not wait for: a kernel launched right after the
        // allocation could otherwise run before the clear and have its output zeroed.
        unsafe {
            check_cu(
                (ctx.api.cuMemsetD8_v2)(buf.ptr, 0, alloc_len),
                "cuMemsetD8_v2",
            )?;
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

    pub fn copy_from_host_at(&self, offset: usize, src: &[u8]) -> Result<(), String> {
        assert!(offset.saturating_add(src.len()) <= self.byte_len);
        if src.is_empty() {
            return Ok(());
        }
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyHtoD_v2)(
                    self.ptr + (offset as u64),
                    src.as_ptr().cast(),
                    src.len(),
                ),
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
        assert!(bytes <= self.byte_len);
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoH_v2)(dst.as_mut_ptr().cast(), self.ptr, bytes),
                "cuMemcpyDtoH_v2",
            )
        }
    }

    pub fn copy_to_host_bytes(&self, dst: &mut [u8]) -> Result<(), String> {
        assert!(dst.len() <= self.byte_len);
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoH_v2)(dst.as_mut_ptr().cast(), self.ptr, dst.len()),
                "cuMemcpyDtoH_v2",
            )
        }
    }
}

impl Drop for DeviceBuf {
    fn drop(&mut self) {
        if self.arena_owner.is_none() && self.ptr != 0 {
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
pub const CUDA_PHYS_GRANULE_BYTES: usize = 2 * 1024 * 1024;
/// Empirical CUDA 13.x driver internal sub-allocator threshold (`1 MiB = 1,048,576 B`).
/// Allocations `<= 1 MiB` already pack with `0 B` rounding waste in the driver; pooling only
/// `> 1 MiB` non-2MiB-multiple allocations avoids introducing fixed-slab tail slack.
pub const CUDA_DRIVER_SUBALLOC_MAX_BYTES: usize = 1024 * 1024;
/// Default sub-slice alignment inside [`DeviceArena`] / [`DeviceArenaPool`] (`256 B`):
/// satisfies CUDA `cuMemAlloc_v2` alignment, Blackwell TMA `16 B` alignment, and FP8/NVFP4
/// `128 B` alignment simultaneously.
pub const DEVICE_ARENA_DEFAULT_ALIGN: usize = 256;
/// Optional 4 KiB page alignment for sub-slices requiring page-granule boundaries.
pub const DEVICE_ARENA_PAGE_ALIGN: usize = 4096;
/// Default slab size for dynamic [`DeviceArenaPool`] (`4 MiB = 2 × 2 MiB` exact granules).
pub const DEVICE_ARENA_DEFAULT_SLAB_BYTES: usize = 4 * 1024 * 1024;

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
    if align == 0 || !align.is_power_of_two() {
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
    if bytes == 0 {
        return 0;
    }
    bytes.div_ceil(CUDA_PHYS_GRANULE_BYTES) * CUDA_PHYS_GRANULE_BYTES
}

/// Empirical physical VRAM footprint on NVIDIA CUDA 13.x / Blackwell Driver `595.99.02`:
/// - `bytes <= 1 MiB`: packed inside the driver's internal small-block allocator (`0 B` granule waste).
/// - `bytes > 1 MiB`: rounded up to `2 MiB` physical granules (`cuda_granule_bytes(bytes)`).
#[inline]
pub const fn cuda_driver_phys_bytes(bytes: usize) -> usize {
    if bytes == 0 {
        0
    } else if bytes <= CUDA_DRIVER_SUBALLOC_MAX_BYTES {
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
        if !default_align.is_power_of_two() {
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
        if !eff_align.is_power_of_two() {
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
        if eff_align > self.max_align {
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
        if self.slices.len() <= 1 {
            return 0;
        }
        let indiv: usize = self
            .slices
            .iter()
            .map(|s| cuda_driver_phys_bytes(s.byte_len))
            .fold(0usize, usize::saturating_add);
        let extra_pad = if self.max_align > DEVICE_ARENA_DEFAULT_ALIGN {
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
        if !use_arena || self.slices.len() <= 1 {
            let mut bufs = Vec::with_capacity(self.slices.len());
            for s in &self.slices {
                let b = if zeroed {
                    DeviceBuf::alloc_zeroed(ctx, s.byte_len)?
                } else {
                    DeviceBuf::alloc_uninit(ctx, s.byte_len)?
                };
                bufs.push(Some(b));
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
        let extra_pad = if self.max_align > DEVICE_ARENA_DEFAULT_ALIGN {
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
        let base_shift = if base_rem == 0 {
            0
        } else {
            self.max_align - base_rem
        };
        if base_shift > extra_pad {
            return Err(format!(
                "DeviceArena base pointer {:#x} could not be aligned to {}",
                backing.ptr, self.max_align
            ));
        }

        let mut bufs = Vec::with_capacity(self.slices.len());
        for s in &self.slices {
            let off = base_shift
                .checked_add(s.offset)
                .ok_or_else(|| "DeviceArena shifted offset overflow".to_string())?;
            let sub = DeviceBuf::subslice(&backing, off, s.byte_len)?;
            if (sub.ptr as usize) & (s.align - 1) != 0 {
                return Err(format!(
                    "DeviceArena alignment invariant violated: ptr={:#x} align={}",
                    sub.ptr, s.align
                ));
            }
            bufs.push(Some(sub));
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
        if !eff_align.is_power_of_two() {
            return Err(format!(
                "DeviceArenaPool alignment must be power-of-two, got {eff_align}"
            ));
        }
        if self.should_bypass(byte_len) || eff_align > self.slab_bytes {
            self.bypassed_allocs += 1;
            return DeviceBuf::alloc_zeroed(&self.ctx, byte_len);
        }
        let span = byte_len.max(16);
        // First-fit across existing slabs so small tensors (< 256 KiB scales/norms) backfill any
        // gaps left behind after larger 1.0–2.5 MiB tensors!
        for slab in &mut self.slabs {
            let base = slab.backing.ptr as usize;
            let abs_cur = base.checked_add(slab.cursor);
            let Some(abs_aligned) = abs_cur.and_then(|v| align_up(v, eff_align)) else {
                continue;
            };
            let off = abs_aligned - base;
            if let Some(end) = off.checked_add(span) {
                if end <= slab.backing.byte_len {
                    let sub = DeviceBuf::subslice(&slab.backing, off, byte_len)?;
                    slab.cursor = end;
                    self.pooled_allocs += 1;
                    self.pooled_payload_bytes = self.pooled_payload_bytes.saturating_add(byte_len);
                    return Ok(sub);
                }
            }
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
        if end > backing.byte_len {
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

    const HINT: &str = "Hint: set LEANSONIC_CUBIN_PATH=/path/to/sm120a.cubin to skip runtime JIT, \
        or set LEANSONIC_NVRTC_PATH=/path/to/libnvrtc.so.13 (with libnvrtc-builtins.so.13.0 alongside it).";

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

/// Programmatic dependent launch (`PDL`): kernel may be scheduled while its stream predecessor drains.
pub(crate) fn launch_pdl_3d(
    ctx: &CudaContextHandle,
    stream: CUstream,
    func: CUfunction,
    grid: (u32, u32, u32),
    block: u32,
    shared_mem_bytes: u32,
    params: &mut [*mut c_void],
) -> Result<(), String> {
    let launch_ex = ctx
        .api
        .cuLaunchKernelEx
        .ok_or_else(|| "cuLaunchKernelEx unavailable".to_string())?;
    let mut attr = CUlaunchAttribute::programmatic_stream_serialization();
    let cfg = CUlaunchConfig {
        gridDimX: grid.0,
        gridDimY: grid.1,
        gridDimZ: grid.2,
        blockDimX: block,
        blockDimY: 1,
        blockDimZ: 1,
        sharedMemBytes: shared_mem_bytes,
        _pad0: 0,
        hStream: stream,
        attrs: &mut attr,
        numAttrs: 1,
        _pad1: 0,
    };
    unsafe {
        check_cu(
            launch_ex(&cfg, func, params.as_mut_ptr(), core::ptr::null_mut()),
            &format!("cuLaunchKernelEx(grid={grid:?}, block={block}, smem={shared_mem_bytes})"),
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
    if rows == 0 || cols == 0 {
        return Ok(());
    }
    let scale_stride = (cols / 64) * 4;
    let q16_scale_stride = (cols / 16) * 2;
    let bytes_per_row = if result.q16.is_some() {
        cols + scale_stride + cols + q16_scale_stride
    } else {
        cols + scale_stride
    };
    const STAGING_BYTES: usize = 32 * 1024 * 1024;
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
    for first in (0..rows).step_by(tile_rows) {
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
        while row_start < rows {
            let chunk_rows = rows_per_thread.min(rows - row_start);
            let (c_chunk, c_tail) = code_rest.split_at_mut(chunk_rows * cols);
            let (s_chunk, s_tail) = scale_rest.split_at_mut(chunk_rows * cols16 * 2);
            let src_chunk = &bf16_bytes[row_start * cols * 2..(row_start + chunk_rows) * cols * 2];
            code_rest = c_tail;
            scale_rest = s_tail;
            row_start += chunk_rows;

            s.spawn(move || {
                for r in 0..chunk_rows {
                    let w_row = &src_chunk[r * cols * 2..(r + 1) * cols * 2];
                    let dst_c = &mut c_chunk[r * cols..(r + 1) * cols];
                    let dst_s = &mut s_chunk[r * cols16 * 2..(r + 1) * cols16 * 2];
                    for b in 0..cols16 {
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
                    }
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
        while row_start < rows {
            let chunk_rows = rows_per_thread.min(rows - row_start);
            let (c_chunk, c_tail) = code_rest.split_at_mut(chunk_rows * cols);
            let (s_chunk, s_tail) = scale_rest.split_at_mut(chunk_rows * cols64 * 4);
            let src_chunk = &bf16_bytes[row_start * cols * 2..(row_start + chunk_rows) * cols * 2];
            code_rest = c_tail;
            scale_rest = s_tail;
            row_start += chunk_rows;

            s.spawn(move || {
                for r in 0..chunk_rows {
                    let w_row = &src_chunk[r * cols * 2..(r + 1) * cols * 2];
                    let dst_c = &mut c_chunk[r * cols..(r + 1) * cols];
                    let dst_s = &mut s_chunk[r * cols64 * 4..(r + 1) * cols64 * 4];
                    for b in 0..cols64 {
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
                    }
                }
            });
        }
    });
}

impl Drop for CapturedGraphExec {
    fn drop(&mut self) {
        unsafe {
            if !self.exec.is_null() {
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
}
