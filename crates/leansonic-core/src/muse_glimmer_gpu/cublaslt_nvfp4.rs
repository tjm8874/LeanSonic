//! Runtime-loaded `libcublasLt` NVFP4 (`CUDA_R_4F_E2M1` + `VEC16_UE4M3`) GEMM backend
//! for Blackwell (`sm_120+`) Prefill acceleration.
//!
//! Uses POSIX `dlopen`/`dlsym` (matching `cuda_ffi.rs`) so `leansonic-core` compiles on
//! macOS / CPU-only hosts and gracefully falls back to custom PTX kernels if `libcublasLt`
//! is unavailable or does not support NVFP4 block scaling.

use core::ffi::{c_char, c_int, c_void};
use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::CString;

use crate::cuda_ffi::{CUdeviceptr, CUstream};

const CUBLAS_STATUS_SUCCESS: i32 = 0;
const CUBLAS_OP_N: i32 = 0;
const CUBLAS_OP_T: i32 = 1;
const CUBLAS_COMPUTE_32F: i32 = 68;

const CUDA_R_32F: i32 = 0;
const CUDA_R_4F_E2M1: i32 = 33;

const CUBLASLT_MATMUL_DESC_TRANSA: i32 = 3;
const CUBLASLT_MATMUL_DESC_TRANSB: i32 = 4;
const CUBLASLT_MATMUL_DESC_A_SCALE_POINTER: i32 = 17;
const CUBLASLT_MATMUL_DESC_B_SCALE_POINTER: i32 = 18;
const CUBLASLT_MATMUL_DESC_A_SCALE_MODE: i32 = 31;
const CUBLASLT_MATMUL_DESC_B_SCALE_MODE: i32 = 32;
const CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES: i32 = 1;
const CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3: i32 = 1;

type CublasLtHandle = *mut c_void;
type CublasLtMatmulDesc = *mut c_void;
type CublasLtMatrixLayout = *mut c_void;
type CublasLtMatmulPreference = *mut c_void;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CublasLtMatmulAlgo {
    data: [u64; 8],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CublasLtMatmulHeuristicResult {
    algo: CublasLtMatmulAlgo,
    workspace_size: usize,
    state: i32,
    waves_count: f32,
    reserved: [i32; 4],
}

type FnLtCreate = unsafe extern "C" fn(*mut CublasLtHandle) -> i32;
type FnLtDestroy = unsafe extern "C" fn(CublasLtHandle) -> i32;
type FnDescCreate = unsafe extern "C" fn(*mut CublasLtMatmulDesc, i32, i32) -> i32;
type FnDescDestroy = unsafe extern "C" fn(CublasLtMatmulDesc) -> i32;
type FnDescSetAttr = unsafe extern "C" fn(CublasLtMatmulDesc, i32, *const c_void, usize) -> i32;
type FnLayoutCreate = unsafe extern "C" fn(*mut CublasLtMatrixLayout, i32, u64, u64, i64) -> i32;
type FnLayoutDestroy = unsafe extern "C" fn(CublasLtMatrixLayout) -> i32;
type FnPrefCreate = unsafe extern "C" fn(*mut CublasLtMatmulPreference) -> i32;
type FnPrefDestroy = unsafe extern "C" fn(CublasLtMatmulPreference) -> i32;
type FnPrefSetAttr =
    unsafe extern "C" fn(CublasLtMatmulPreference, i32, *const c_void, usize) -> i32;
type FnAlgoHeuristic = unsafe extern "C" fn(
    CublasLtHandle,
    CublasLtMatmulDesc,
    CublasLtMatrixLayout,
    CublasLtMatrixLayout,
    CublasLtMatrixLayout,
    CublasLtMatrixLayout,
    CublasLtMatmulPreference,
    i32,
    *mut CublasLtMatmulHeuristicResult,
    *mut i32,
) -> i32;
type FnMatmul = unsafe extern "C" fn(
    CublasLtHandle,
    CublasLtMatmulDesc,
    *const c_void,
    *const c_void,
    CublasLtMatrixLayout,
    *const c_void,
    CublasLtMatrixLayout,
    *const c_void,
    *const c_void,
    CublasLtMatrixLayout,
    *mut c_void,
    CublasLtMatrixLayout,
    *const CublasLtMatmulAlgo,
    *mut c_void,
    usize,
    CUstream,
) -> i32;

#[cfg(unix)]
extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

#[cfg(unix)]
const RTLD_NOW: c_int = 2;

#[cfg(unix)]
unsafe fn load_sym<T>(lib: *mut c_void, name: &str) -> Result<T, String> {
    let c = CString::new(name).map_err(|e| format!("bad symbol {name}: {e}"))?;
    let p = dlsym(lib, c.as_ptr());
    if p.is_null() {
        return Err(format!("cublasLt symbol `{name}` not found"));
    }
    Ok(core::mem::transmute_copy(&p))
}

struct CachedShapePlan {
    a_desc: CublasLtMatrixLayout,
    b_desc: CublasLtMatrixLayout,
    cd_desc: CublasLtMatrixLayout,
    algo: CublasLtMatmulAlgo,
}

pub struct CublasLtNvfp4 {
    handle: CublasLtHandle,
    op_desc: CublasLtMatmulDesc,
    pref: CublasLtMatmulPreference,
    ws_bytes: usize,
    lt_destroy: FnLtDestroy,
    desc_destroy: FnDescDestroy,
    desc_set_attr: FnDescSetAttr,
    layout_create: FnLayoutCreate,
    layout_destroy: FnLayoutDestroy,
    pref_destroy: FnPrefDestroy,
    algo_heuristic: FnAlgoHeuristic,
    matmul: FnMatmul,
    plans: RefCell<HashMap<(i32, i32, i32), CachedShapePlan>>,
}

// `MuseGlimmerGpuEngine` is synchronized via `Mutex` in serving / single-threaded in CLI.
unsafe impl Send for CublasLtNvfp4 {}

impl CublasLtNvfp4 {
    #[cfg(not(unix))]
    pub fn try_load(_ws_bytes: usize) -> Option<Self> {
        None
    }

    #[cfg(unix)]
    pub fn try_load(ws_bytes: usize) -> Option<Self> {
        if std::env::var("LEANSONIC_DISABLE_CUBLASLT_NVFP4")
            .ok()
            .as_deref()
            == Some("1")
        {
            return None;
        }
        let candidates = [
            "libcublasLt.so.13",
            "/usr/local/cuda/lib64/libcublasLt.so.13",
            "libcublasLt.so",
            "/usr/local/cuda/lib64/libcublasLt.so",
            "libcublasLt.so.12",
        ];
        let mut lib: *mut c_void = core::ptr::null_mut();
        for cand in candidates {
            if let Ok(c) = CString::new(cand) {
                let h = unsafe { dlopen(c.as_ptr(), RTLD_NOW) };
                if !h.is_null() {
                    lib = h;
                    break;
                }
            }
        }
        if lib.is_null() {
            return None;
        }

        unsafe {
            let lt_create: FnLtCreate = load_sym(lib, "cublasLtCreate").ok()?;
            let lt_destroy: FnLtDestroy = load_sym(lib, "cublasLtDestroy").ok()?;
            let desc_create: FnDescCreate = load_sym(lib, "cublasLtMatmulDescCreate").ok()?;
            let desc_destroy: FnDescDestroy = load_sym(lib, "cublasLtMatmulDescDestroy").ok()?;
            let desc_set_attr: FnDescSetAttr =
                load_sym(lib, "cublasLtMatmulDescSetAttribute").ok()?;
            let layout_create: FnLayoutCreate = load_sym(lib, "cublasLtMatrixLayoutCreate").ok()?;
            let layout_destroy: FnLayoutDestroy =
                load_sym(lib, "cublasLtMatrixLayoutDestroy").ok()?;
            let pref_create: FnPrefCreate = load_sym(lib, "cublasLtMatmulPreferenceCreate").ok()?;
            let pref_destroy: FnPrefDestroy =
                load_sym(lib, "cublasLtMatmulPreferenceDestroy").ok()?;
            let pref_set_attr: FnPrefSetAttr =
                load_sym(lib, "cublasLtMatmulPreferenceSetAttribute").ok()?;
            let algo_heuristic: FnAlgoHeuristic =
                load_sym(lib, "cublasLtMatmulAlgoGetHeuristic").ok()?;
            let matmul: FnMatmul = load_sym(lib, "cublasLtMatmul").ok()?;

            let mut handle: CublasLtHandle = core::ptr::null_mut();
            if lt_create(&mut handle) != CUBLAS_STATUS_SUCCESS {
                return None;
            }

            let mut op_desc: CublasLtMatmulDesc = core::ptr::null_mut();
            if desc_create(&mut op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS {
                let _ = lt_destroy(handle);
                return None;
            }
            let op_t = CUBLAS_OP_T;
            let op_n = CUBLAS_OP_N;
            let sc_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
            let ok = desc_set_attr(
                op_desc,
                CUBLASLT_MATMUL_DESC_TRANSA,
                (&op_t as *const i32).cast(),
                core::mem::size_of::<i32>(),
            ) == CUBLAS_STATUS_SUCCESS
                && desc_set_attr(
                    op_desc,
                    CUBLASLT_MATMUL_DESC_TRANSB,
                    (&op_n as *const i32).cast(),
                    core::mem::size_of::<i32>(),
                ) == CUBLAS_STATUS_SUCCESS
                && desc_set_attr(
                    op_desc,
                    CUBLASLT_MATMUL_DESC_A_SCALE_MODE,
                    (&sc_mode as *const i32).cast(),
                    core::mem::size_of::<i32>(),
                ) == CUBLAS_STATUS_SUCCESS
                && desc_set_attr(
                    op_desc,
                    CUBLASLT_MATMUL_DESC_B_SCALE_MODE,
                    (&sc_mode as *const i32).cast(),
                    core::mem::size_of::<i32>(),
                ) == CUBLAS_STATUS_SUCCESS;
            if !ok {
                let _ = desc_destroy(op_desc);
                let _ = lt_destroy(handle);
                return None;
            }

            let mut pref: CublasLtMatmulPreference = core::ptr::null_mut();
            if pref_create(&mut pref) != CUBLAS_STATUS_SUCCESS {
                let _ = desc_destroy(op_desc);
                let _ = lt_destroy(handle);
                return None;
            }
            if pref_set_attr(
                pref,
                CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                (&ws_bytes as *const usize).cast(),
                core::mem::size_of::<usize>(),
            ) != CUBLAS_STATUS_SUCCESS
            {
                let _ = pref_destroy(pref);
                let _ = desc_destroy(op_desc);
                let _ = lt_destroy(handle);
                return None;
            }

            Some(Self {
                handle,
                op_desc,
                pref,
                ws_bytes,
                lt_destroy,
                desc_destroy,
                desc_set_attr,
                layout_create,
                layout_destroy,
                pref_destroy,
                algo_heuristic,
                matmul,
                plans: RefCell::new(HashMap::new()),
            })
        }
    }

    /// Computes row-major `Y[N, M] = alpha * (X[N, K] @ W[M, K]^T)` in FP32
    /// using Blackwell `CUDA_R_4F_E2M1` + `VEC16_UE4M3` swizzled block scales.
    #[allow(clippy::too_many_arguments, clippy::not_unsafe_ptr_arg_deref)]
    pub(crate) fn gemm_nvfp4_f32(
        &self,
        stream: CUstream,
        w_u8: CUdeviceptr,
        w_sc_swiz: CUdeviceptr,
        alpha: f32,
        x_u8: CUdeviceptr,
        x_sc_swiz: CUdeviceptr,
        y_f32: CUdeviceptr,
        ws_ptr: CUdeviceptr,
        m: i32,
        n: i32,
        k: i32,
    ) -> Result<(), String> {
        let mut plans = self.plans.borrow_mut();
        if let std::collections::hash_map::Entry::Vacant(e) = plans.entry((m, n, k)) {
            unsafe {
                let mut a_desc: CublasLtMatrixLayout = core::ptr::null_mut();
                let mut b_desc: CublasLtMatrixLayout = core::ptr::null_mut();
                let mut cd_desc: CublasLtMatrixLayout = core::ptr::null_mut();
                let st_a =
                    (self.layout_create)(&mut a_desc, CUDA_R_4F_E2M1, k as u64, m as u64, k as i64);
                let st_b =
                    (self.layout_create)(&mut b_desc, CUDA_R_4F_E2M1, k as u64, n as u64, k as i64);
                let st_c =
                    (self.layout_create)(&mut cd_desc, CUDA_R_32F, m as u64, n as u64, m as i64);
                if st_a != CUBLAS_STATUS_SUCCESS
                    || st_b != CUBLAS_STATUS_SUCCESS
                    || st_c != CUBLAS_STATUS_SUCCESS
                {
                    if !a_desc.is_null() {
                        let _ = (self.layout_destroy)(a_desc);
                    }
                    if !b_desc.is_null() {
                        let _ = (self.layout_destroy)(b_desc);
                    }
                    if !cd_desc.is_null() {
                        let _ = (self.layout_destroy)(cd_desc);
                    }
                    return Err(format!(
                        "cublasLtMatrixLayoutCreate failed ({st_a}, {st_b}, {st_c}) for M={m} N={n} K={k}"
                    ));
                }

                // Set dummy valid scale pointers during heuristic query.
                let sa_ptr = w_sc_swiz as *const c_void;
                let sb_ptr = x_sc_swiz as *const c_void;
                let _ = (self.desc_set_attr)(
                    self.op_desc,
                    CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                    (&sa_ptr as *const *const c_void).cast(),
                    core::mem::size_of::<*const c_void>(),
                );
                let _ = (self.desc_set_attr)(
                    self.op_desc,
                    CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                    (&sb_ptr as *const *const c_void).cast(),
                    core::mem::size_of::<*const c_void>(),
                );

                let mut res = [CublasLtMatmulHeuristicResult::default(); 4];
                let mut returned: i32 = 0;
                let st = (self.algo_heuristic)(
                    self.handle,
                    self.op_desc,
                    a_desc,
                    b_desc,
                    cd_desc,
                    cd_desc,
                    self.pref,
                    4,
                    res.as_mut_ptr(),
                    &mut returned,
                );
                if st != CUBLAS_STATUS_SUCCESS || returned == 0 {
                    let _ = (self.layout_destroy)(a_desc);
                    let _ = (self.layout_destroy)(b_desc);
                    let _ = (self.layout_destroy)(cd_desc);
                    return Err(format!(
                        "cublasLtMatmulAlgoGetHeuristic failed (st={st}, ret={returned}) for M={m} N={n} K={k}"
                    ));
                }
                let chosen = res[..returned as usize]
                    .iter()
                    .find(|r| r.state == CUBLAS_STATUS_SUCCESS && r.workspace_size <= self.ws_bytes)
                    .ok_or_else(|| format!("no valid cublasLt NVFP4 algo for M={m} N={n} K={k}"))?;
                e.insert(CachedShapePlan {
                    a_desc,
                    b_desc,
                    cd_desc,
                    algo: chosen.algo,
                });
            }
        }

        let plan = plans.get(&(m, n, k)).expect("plan just inserted");
        unsafe {
            let sa_ptr = w_sc_swiz as *const c_void;
            let sb_ptr = x_sc_swiz as *const c_void;
            let st1 = (self.desc_set_attr)(
                self.op_desc,
                CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                (&sa_ptr as *const *const c_void).cast(),
                core::mem::size_of::<*const c_void>(),
            );
            let st2 = (self.desc_set_attr)(
                self.op_desc,
                CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                (&sb_ptr as *const *const c_void).cast(),
                core::mem::size_of::<*const c_void>(),
            );
            if st1 != CUBLAS_STATUS_SUCCESS || st2 != CUBLAS_STATUS_SUCCESS {
                return Err(format!("cublasLt scale pointer set failed ({st1}, {st2})"));
            }
            let beta = 0.0f32;
            let st = (self.matmul)(
                self.handle,
                self.op_desc,
                (&alpha as *const f32).cast(),
                w_u8 as *const c_void,
                plan.a_desc,
                x_u8 as *const c_void,
                plan.b_desc,
                (&beta as *const f32).cast(),
                y_f32 as *const c_void,
                plan.cd_desc,
                y_f32 as *mut c_void,
                plan.cd_desc,
                &plan.algo,
                ws_ptr as *mut c_void,
                self.ws_bytes,
                stream,
            );
            if st != CUBLAS_STATUS_SUCCESS {
                return Err(format!(
                    "cublasLtMatmul failed (st={st}) for M={m} N={n} K={k}"
                ));
            }
        }
        Ok(())
    }
}

impl Drop for CublasLtNvfp4 {
    fn drop(&mut self) {
        unsafe {
            for plan in self.plans.borrow().values() {
                let _ = (self.layout_destroy)(plan.a_desc);
                let _ = (self.layout_destroy)(plan.b_desc);
                let _ = (self.layout_destroy)(plan.cd_desc);
            }
            let _ = (self.pref_destroy)(self.pref);
            let _ = (self.desc_destroy)(self.op_desc);
            let _ = (self.lt_destroy)(self.handle);
        }
    }
}

/// Swizzles a row-major `[rows, k_blocks]` UE4M3 NVFP4 scale matrix into the
/// Blackwell `cuBLASLt` `VEC16_UE4M3` 128x4 tiled layout.
pub fn swizzle_nvfp4_scales_host(src: &[u8], rows: usize, k_blocks: usize) -> Vec<u8> {
    let rows_pad = rows.div_ceil(128) * 128;
    let num_k4 = k_blocks.div_ceil(4);
    let mut dst = vec![0u8; rows_pad * num_k4 * 4];
    for r in 0..rows {
        let rt = r / 128;
        let r_in = r % 128;
        let r32 = r_in % 32;
        let r4 = r_in / 32;
        let row_src = &src[r * k_blocks..(r + 1) * k_blocks];
        let tile_row_base = rt * num_k4;
        for (kb, &val) in row_src.iter().enumerate() {
            let ct = kb / 4;
            let c4 = kb % 4;
            let off = (tile_row_base + ct) * 512 + r32 * 16 + r4 * 4 + c4;
            dst[off] = val;
        }
    }
    dst
}
