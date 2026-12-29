//! Runtime-loaded `libcublasLt` BF16 Tensor Core (`CUDA_R_16BF` x `CUDA_R_16BF` -> `F32`/`BF16`)
//! GEMM backend for `NemoChonk-Nano-95B` batched prefill (`#1270`).
//!
//! Dynamically binds `libcublasLt.so.13` via POSIX `dlopen`/`dlsym` so `LeanSonic` keeps zero
//! third-party Rust dependencies and compiles cleanly on macOS / CPU-only hosts.

use core::ffi::{c_char, c_int, c_void};
use std::collections::HashMap;
use std::ffi::CString;
use std::sync::Mutex;

use crate::cuda_ffi::{CUdeviceptr, CUstream};
use crate::generated_low_ir::nc_cublaslt_bf16_status_ok_1285_ir;
use crate::generated_spec::{
    NC_CUBLASLT_MATMUL_DESC_TRANSA_SSOT, NC_CUBLASLT_MATMUL_DESC_TRANSB_SSOT,
    NC_CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES_SSOT, NC_CUBLAS_COMPUTE_32F_SSOT,
    NC_CUBLAS_OP_N_SSOT, NC_CUBLAS_OP_T_SSOT, NC_CUBLAS_STATUS_SUCCESS_SSOT, NC_CUDA_R_16BF_SSOT,
    NC_CUDA_R_32F_SSOT,
};

type CublasStatus = c_int;
type CublasLtHandle = *mut c_void;
type CublasLtMatmulDesc = *mut c_void;
type CublasLtMatrixLayout = *mut c_void;
type CublasLtMatmulPreference = *mut c_void;

const CUBLAS_STATUS_SUCCESS: CublasStatus = NC_CUBLAS_STATUS_SUCCESS_SSOT;
const CUBLAS_OP_N: i32 = NC_CUBLAS_OP_N_SSOT;
const CUBLAS_OP_T: i32 = NC_CUBLAS_OP_T_SSOT;
const CUBLAS_COMPUTE_32F: i32 = NC_CUBLAS_COMPUTE_32F_SSOT;
const CUDA_R_32F: i32 = NC_CUDA_R_32F_SSOT;
const CUDA_R_16BF: i32 = NC_CUDA_R_16BF_SSOT;
const CUBLASLT_MATMUL_DESC_TRANSA: i32 = NC_CUBLASLT_MATMUL_DESC_TRANSA_SSOT;
const CUBLASLT_MATMUL_DESC_TRANSB: i32 = NC_CUBLASLT_MATMUL_DESC_TRANSB_SSOT;
const CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES: i32 =
    NC_CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES_SSOT;

#[inline]
fn cublas_status_ok(st: CublasStatus) -> bool {
    nc_cublaslt_bf16_status_ok_1285_ir(st as u64)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CublasLtMatmulAlgo {
    data: [u64; 8],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CublasLtMatmulHeuristicResult {
    algo: CublasLtMatmulAlgo,
    workspace_size: usize,
    state: CublasStatus,
    waves_count: f32,
    reserved: [c_int; 4],
}

impl Default for CublasLtMatmulHeuristicResult {
    fn default() -> Self {
        Self {
            algo: CublasLtMatmulAlgo { data: [0u64; 8] },
            workspace_size: 0,
            state: 1,
            waves_count: 0.0,
            reserved: [0; 4],
        }
    }
}

type FnLtCreate = unsafe extern "C" fn(*mut CublasLtHandle) -> CublasStatus;
type FnLtDestroy = unsafe extern "C" fn(CublasLtHandle) -> CublasStatus;
type FnDescCreate = unsafe extern "C" fn(*mut CublasLtMatmulDesc, i32, i32) -> CublasStatus;
type FnDescDestroy = unsafe extern "C" fn(CublasLtMatmulDesc) -> CublasStatus;
type FnDescSetAttr =
    unsafe extern "C" fn(CublasLtMatmulDesc, i32, *const c_void, usize) -> CublasStatus;
type FnLayoutCreate =
    unsafe extern "C" fn(*mut CublasLtMatrixLayout, i32, u64, u64, i64) -> CublasStatus;
type FnLayoutDestroy = unsafe extern "C" fn(CublasLtMatrixLayout) -> CublasStatus;
type FnPrefCreate = unsafe extern "C" fn(*mut CublasLtMatmulPreference) -> CublasStatus;
type FnPrefDestroy = unsafe extern "C" fn(CublasLtMatmulPreference) -> CublasStatus;
type FnPrefSetAttr =
    unsafe extern "C" fn(CublasLtMatmulPreference, i32, *const c_void, usize) -> CublasStatus;
type FnAlgoHeuristic = unsafe extern "C" fn(
    CublasLtHandle,
    CublasLtMatmulDesc,
    CublasLtMatrixLayout,
    CublasLtMatrixLayout,
    CublasLtMatrixLayout,
    CublasLtMatrixLayout,
    CublasLtMatmulPreference,
    c_int,
    *mut CublasLtMatmulHeuristicResult,
    *mut c_int,
) -> CublasStatus;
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
) -> CublasStatus;

extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}
const RTLD_NOW: c_int = crate::generated_spec::POSIX_RTLD_NOW_1650_SSOT;

unsafe fn load_sym<T: Copy>(lib: *mut c_void, name: &str) -> Result<T, String> {
    let cname = CString::new(name).unwrap();
    let ptr = dlsym(lib, cname.as_ptr());
    if ptr.is_null() {
        return Err(format!("cublasLt symbol `{name}` not found"));
    }
    Ok(core::mem::transmute_copy(&ptr))
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct AlgoKey {
    m: i32,
    n: i32,
    k: i32,
    out_dtype: i32,
}

pub struct CublasLtBf16 {
    handle: CublasLtHandle,
    op_desc: CublasLtMatmulDesc,
    pref: CublasLtMatmulPreference,
    ws_bytes: usize,
    lt_destroy: FnLtDestroy,
    desc_destroy: FnDescDestroy,
    layout_create: FnLayoutCreate,
    layout_destroy: FnLayoutDestroy,
    pref_destroy: FnPrefDestroy,
    algo_heuristic: FnAlgoHeuristic,
    matmul: FnMatmul,
    algo_cache: Mutex<HashMap<AlgoKey, CublasLtMatmulAlgo>>,
}

unsafe impl Send for CublasLtBf16 {}
unsafe impl Sync for CublasLtBf16 {}

impl Drop for CublasLtBf16 {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.pref_destroy)(self.pref);
            let _ = (self.desc_destroy)(self.op_desc);
            let _ = (self.lt_destroy)(self.handle);
        }
    }
}

impl CublasLtBf16 {
    pub fn try_load(ws_bytes: usize) -> Option<Self> {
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
                layout_create,
                layout_destroy,
                pref_destroy,
                algo_heuristic,
                matmul,
                algo_cache: Mutex::new(HashMap::new()),
            })
        }
    }

    /// Compute row-major `Y[B, M] = beta * Y[B, M] + X[B, K] @ W[M, K]^T` on Blackwell BF16 Tensor Cores.
    /// `W` and `X` are `BF16`; `Y` is `F32` (when `out_f32 == true`) or `BF16` (`out_f32 == false`).
    ///
    /// # Safety
    /// Caller must ensure `w_ptr`, `x_ptr`, `y_ptr`, and `ws_ptr` are valid CUDA device pointers
    /// on the active context with capacities matching `(m, n_batch, k)` and `self.ws_bytes`, and
    /// that `stream` is a valid CUDA stream for that context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_bf16(
        &self,
        w_ptr: CUdeviceptr,
        x_ptr: CUdeviceptr,
        y_ptr: CUdeviceptr,
        m: i32,
        n_batch: i32,
        k: i32,
        out_f32: bool,
        beta: f32,
        ws_ptr: CUdeviceptr,
        stream: CUstream,
    ) -> Result<(), String> {
        let out_dtype = if out_f32 { CUDA_R_32F } else { CUDA_R_16BF };
        let mut a_desc: CublasLtMatrixLayout = core::ptr::null_mut();
        let mut b_desc: CublasLtMatrixLayout = core::ptr::null_mut();
        let mut c_desc: CublasLtMatrixLayout = core::ptr::null_mut();
        // Column-major view: A = W_rowmajor^T [K, M] (transA=T -> [M, K]), B = X_rowmajor^T [K, B], C = Y_rowmajor^T [M, B].
        if (self.layout_create)(&mut a_desc, CUDA_R_16BF, k as u64, m as u64, k as i64)
            != CUBLAS_STATUS_SUCCESS
            || (self.layout_create)(&mut b_desc, CUDA_R_16BF, k as u64, n_batch as u64, k as i64)
                != CUBLAS_STATUS_SUCCESS
            || (self.layout_create)(&mut c_desc, out_dtype, m as u64, n_batch as u64, m as i64)
                != CUBLAS_STATUS_SUCCESS
        {
            if !a_desc.is_null() {
                let _ = (self.layout_destroy)(a_desc);
            }
            if !b_desc.is_null() {
                let _ = (self.layout_destroy)(b_desc);
            }
            if !c_desc.is_null() {
                let _ = (self.layout_destroy)(c_desc);
            }
            return Err(format!(
                "cublasLtMatrixLayoutCreate failed for M={m} B={n_batch} K={k}"
            ));
        }

        let key = AlgoKey {
            m,
            n: n_batch,
            k,
            out_dtype,
        };
        let cached_algo = self.algo_cache.lock().unwrap().get(&key).copied();
        let algo_opt = match cached_algo {
            Some(a) => Some(a),
            None => {
                let mut res = CublasLtMatmulHeuristicResult::default();
                let mut found: c_int = 0;
                let st = (self.algo_heuristic)(
                    self.handle,
                    self.op_desc,
                    a_desc,
                    b_desc,
                    c_desc,
                    c_desc,
                    self.pref,
                    1,
                    &mut res,
                    &mut found,
                );
                if st == CUBLAS_STATUS_SUCCESS && found > 0 && res.state == CUBLAS_STATUS_SUCCESS {
                    self.algo_cache.lock().unwrap().insert(key, res.algo);
                    Some(res.algo)
                } else {
                    None
                }
            }
        };

        let alpha: f32 = 1.0;
        let algo_ptr = match &algo_opt {
            Some(a) => a as *const CublasLtMatmulAlgo,
            None => core::ptr::null(),
        };
        let st = (self.matmul)(
            self.handle,
            self.op_desc,
            (&alpha as *const f32).cast(),
            w_ptr as *const c_void,
            a_desc,
            x_ptr as *const c_void,
            b_desc,
            (&beta as *const f32).cast(),
            y_ptr as *const c_void,
            c_desc,
            y_ptr as *mut c_void,
            c_desc,
            algo_ptr,
            ws_ptr as *mut c_void,
            self.ws_bytes,
            stream,
        );
        let _ = (self.layout_destroy)(a_desc);
        let _ = (self.layout_destroy)(b_desc);
        let _ = (self.layout_destroy)(c_desc);
        if !cublas_status_ok(st) {
            return Err(format!(
                "cublasLtMatmul BF16 failed (st={st}) M={m} B={n_batch} K={k}"
            ));
        }
        Ok(())
    }
}
