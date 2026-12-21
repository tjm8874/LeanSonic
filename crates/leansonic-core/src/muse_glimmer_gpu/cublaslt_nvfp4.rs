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
use crate::generated_low_ir::{
    mg_cublas_algo_valid_1236_ir, mg_cublas_ok_1236_ir, mg_cublas_tune_iters_v370_ir,
    mg_non_empty_1236_ir, mg_swizzle_buf_bytes_1236_ir, mg_swizzle_offset_1236_ir,
};
use crate::generated_spec::{
    CUBLASLT_MATMUL_DESC_A_SCALE_MODE_SSOT, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER_SSOT,
    CUBLASLT_MATMUL_DESC_B_SCALE_MODE_SSOT, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER_SSOT,
    CUBLASLT_MATMUL_DESC_TRANSA_SSOT, CUBLASLT_MATMUL_DESC_TRANSB_SSOT,
    CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3_SSOT, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES_SSOT,
    CUBLAS_COMPUTE_32F_SSOT, CUBLAS_OP_N_SSOT, CUBLAS_OP_T_SSOT, CUDA_R_16BF_SSOT, CUDA_R_32F_SSOT,
    CUDA_R_4F_E2M1_SSOT, MG_CUBLAS_RTLD_NOW_SSOT, MG_CUBLAS_TUNE_MAX_ALGOS_SSOT,
    MG_CUBLAS_TUNE_WARMUP_ITERS_SSOT,
};

const CUBLAS_OP_N: i32 = CUBLAS_OP_N_SSOT;
const CUBLAS_OP_T: i32 = CUBLAS_OP_T_SSOT;
const CUBLAS_COMPUTE_32F: i32 = CUBLAS_COMPUTE_32F_SSOT;

const CUDA_R_32F: i32 = CUDA_R_32F_SSOT;
const CUDA_R_16BF: i32 = CUDA_R_16BF_SSOT;
const CUDA_R_4F_E2M1: i32 = CUDA_R_4F_E2M1_SSOT;

const CUBLASLT_MATMUL_DESC_TRANSA: i32 = CUBLASLT_MATMUL_DESC_TRANSA_SSOT;
const CUBLASLT_MATMUL_DESC_TRANSB: i32 = CUBLASLT_MATMUL_DESC_TRANSB_SSOT;
const CUBLASLT_MATMUL_DESC_A_SCALE_POINTER: i32 = CUBLASLT_MATMUL_DESC_A_SCALE_POINTER_SSOT;
const CUBLASLT_MATMUL_DESC_B_SCALE_POINTER: i32 = CUBLASLT_MATMUL_DESC_B_SCALE_POINTER_SSOT;
const CUBLASLT_MATMUL_DESC_A_SCALE_MODE: i32 = CUBLASLT_MATMUL_DESC_A_SCALE_MODE_SSOT;
const CUBLASLT_MATMUL_DESC_B_SCALE_MODE: i32 = CUBLASLT_MATMUL_DESC_B_SCALE_MODE_SSOT;
const CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES: i32 = CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES_SSOT;
const CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3: i32 = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3_SSOT;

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
const RTLD_NOW: c_int = MG_CUBLAS_RTLD_NOW_SSOT;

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
    plans: RefCell<HashMap<(i32, i32, i32, i32), CachedShapePlan>>,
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
            if !mg_cublas_ok_1236_ir(lt_create(&mut handle) as u64) {
                return None;
            }

            let mut op_desc: CublasLtMatmulDesc = core::ptr::null_mut();
            if !mg_cublas_ok_1236_ir(
                desc_create(&mut op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) as u64
            ) {
                let _ = lt_destroy(handle);
                return None;
            }
            let op_t = CUBLAS_OP_T;
            let op_n = CUBLAS_OP_N;
            let sc_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
            let ok = mg_cublas_ok_1236_ir(desc_set_attr(
                op_desc,
                CUBLASLT_MATMUL_DESC_TRANSA,
                (&op_t as *const i32).cast(),
                core::mem::size_of::<i32>(),
            ) as u64)
                && mg_cublas_ok_1236_ir(desc_set_attr(
                    op_desc,
                    CUBLASLT_MATMUL_DESC_TRANSB,
                    (&op_n as *const i32).cast(),
                    core::mem::size_of::<i32>(),
                ) as u64)
                && mg_cublas_ok_1236_ir(desc_set_attr(
                    op_desc,
                    CUBLASLT_MATMUL_DESC_A_SCALE_MODE,
                    (&sc_mode as *const i32).cast(),
                    core::mem::size_of::<i32>(),
                ) as u64)
                && mg_cublas_ok_1236_ir(desc_set_attr(
                    op_desc,
                    CUBLASLT_MATMUL_DESC_B_SCALE_MODE,
                    (&sc_mode as *const i32).cast(),
                    core::mem::size_of::<i32>(),
                ) as u64);
            if !ok {
                let _ = desc_destroy(op_desc);
                let _ = lt_destroy(handle);
                return None;
            }

            let mut pref: CublasLtMatmulPreference = core::ptr::null_mut();
            if !mg_cublas_ok_1236_ir(pref_create(&mut pref) as u64) {
                let _ = desc_destroy(op_desc);
                let _ = lt_destroy(handle);
                return None;
            }
            if !mg_cublas_ok_1236_ir(pref_set_attr(
                pref,
                CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                (&ws_bytes as *const usize).cast(),
                core::mem::size_of::<usize>(),
            ) as u64)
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
        self.gemm_nvfp4_typed(
            stream, w_u8, w_sc_swiz, alpha, x_u8, x_sc_swiz, y_f32, ws_ptr, m, n, k, CUDA_R_32F,
        )
    }

    /// Computes row-major `Y[N, M] = alpha * (X[N, K] @ W[M, K]^T)` in BF16 (half epilogue traffic).
    #[allow(clippy::too_many_arguments, clippy::not_unsafe_ptr_arg_deref)]
    pub(crate) fn gemm_nvfp4_bf16(
        &self,
        stream: CUstream,
        w_u8: CUdeviceptr,
        w_sc_swiz: CUdeviceptr,
        alpha: f32,
        x_u8: CUdeviceptr,
        x_sc_swiz: CUdeviceptr,
        y_bf16: CUdeviceptr,
        ws_ptr: CUdeviceptr,
        m: i32,
        n: i32,
        k: i32,
    ) -> Result<(), String> {
        self.gemm_nvfp4_typed(
            stream,
            w_u8,
            w_sc_swiz,
            alpha,
            x_u8,
            x_sc_swiz,
            y_bf16,
            ws_ptr,
            m,
            n,
            k,
            CUDA_R_16BF,
        )
    }

    /// Pre-caches and empirically selects the fastest cuBLASLt NVFP4 heuristic algorithm
    /// for `(m, n, k, out_dtype)` on **cold DRAM** (rotating across `w_slices` to bust L2 cache).
    #[allow(clippy::too_many_arguments, clippy::not_unsafe_ptr_arg_deref)]
    pub(crate) fn warmup_and_tune(
        &self,
        stream: CUstream,
        sync_stream: impl Fn() -> Result<(), String>,
        w_slices: &[(CUdeviceptr, CUdeviceptr)],
        x_u8: CUdeviceptr,
        x_sc_swiz: CUdeviceptr,
        y_out: CUdeviceptr,
        ws_ptr: CUdeviceptr,
        m: i32,
        n: i32,
        k: i32,
        bf16_out: bool,
    ) -> Result<(), String> {
        if !mg_non_empty_1236_ir(w_slices.len() as u64) {
            return Ok(());
        }
        let out_dtype = if bf16_out { CUDA_R_16BF } else { CUDA_R_32F };
        let mut plans = self.plans.borrow_mut();
        if plans.contains_key(&(m, n, k, out_dtype)) {
            return Ok(());
        }
        let (_w0, wsc0) = w_slices[0];
        unsafe {
            let mut a_desc: CublasLtMatrixLayout = core::ptr::null_mut();
            let mut b_desc: CublasLtMatrixLayout = core::ptr::null_mut();
            let mut cd_desc: CublasLtMatrixLayout = core::ptr::null_mut();
            let st_a =
                (self.layout_create)(&mut a_desc, CUDA_R_4F_E2M1, k as u64, m as u64, k as i64);
            let st_b =
                (self.layout_create)(&mut b_desc, CUDA_R_4F_E2M1, k as u64, n as u64, k as i64);
            let st_c = (self.layout_create)(&mut cd_desc, out_dtype, m as u64, n as u64, m as i64);
            if !mg_cublas_ok_1236_ir(st_a as u64)
                || !mg_cublas_ok_1236_ir(st_b as u64)
                || !mg_cublas_ok_1236_ir(st_c as u64)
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
                return Ok(());
            }
            let sa_ptr = wsc0 as *const c_void;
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
            let mut res = [CublasLtMatmulHeuristicResult::default(); MG_CUBLAS_TUNE_MAX_ALGOS_SSOT];
            let mut returned: i32 = 0;
            let st = (self.algo_heuristic)(
                self.handle,
                self.op_desc,
                a_desc,
                b_desc,
                cd_desc,
                cd_desc,
                self.pref,
                MG_CUBLAS_TUNE_MAX_ALGOS_SSOT as i32,
                res.as_mut_ptr(),
                &mut returned,
            );
            if !mg_cublas_ok_1236_ir(st as u64) || !mg_non_empty_1236_ir(returned as u64) {
                let _ = (self.layout_destroy)(a_desc);
                let _ = (self.layout_destroy)(b_desc);
                let _ = (self.layout_destroy)(cd_desc);
                return Ok(());
            }
            let alpha = 1.0f32;
            let beta = 0.0f32;
            let mut best_algo: Option<CublasLtMatmulAlgo> = None;
            let mut best_ns = u128::MAX;
            let nw = w_slices.len();
            let iters = mg_cublas_tune_iters_v370_ir(m as u64, nw as u64) as usize;
            for cand in &res[..returned as usize] {
                if !mg_cublas_algo_valid_1236_ir(
                    cand.state as u64,
                    cand.workspace_size as u64,
                    self.ws_bytes as u64,
                ) {
                    continue;
                }
                let mut ok = true;
                for i in 0..MG_CUBLAS_TUNE_WARMUP_ITERS_SSOT {
                    let (wu, ws) = w_slices[i % nw];
                    let sa = ws as *const c_void;
                    let _ = (self.desc_set_attr)(
                        self.op_desc,
                        CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                        (&sa as *const *const c_void).cast(),
                        core::mem::size_of::<*const c_void>(),
                    );
                    let rc = (self.matmul)(
                        self.handle,
                        self.op_desc,
                        (&alpha as *const f32).cast(),
                        wu as *const c_void,
                        a_desc,
                        x_u8 as *const c_void,
                        b_desc,
                        (&beta as *const f32).cast(),
                        y_out as *const c_void,
                        cd_desc,
                        y_out as *mut c_void,
                        cd_desc,
                        &cand.algo,
                        ws_ptr as *mut c_void,
                        self.ws_bytes,
                        stream,
                    );
                    if !mg_cublas_ok_1236_ir(rc as u64) {
                        ok = false;
                        break;
                    }
                }
                if !ok || sync_stream().is_err() {
                    continue;
                }
                let t0 = std::time::Instant::now();
                for i in 0..iters {
                    let (wu, ws) = w_slices[i % nw];
                    let sa = ws as *const c_void;
                    let _ = (self.desc_set_attr)(
                        self.op_desc,
                        CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                        (&sa as *const *const c_void).cast(),
                        core::mem::size_of::<*const c_void>(),
                    );
                    let _ = (self.matmul)(
                        self.handle,
                        self.op_desc,
                        (&alpha as *const f32).cast(),
                        wu as *const c_void,
                        a_desc,
                        x_u8 as *const c_void,
                        b_desc,
                        (&beta as *const f32).cast(),
                        y_out as *const c_void,
                        cd_desc,
                        y_out as *mut c_void,
                        cd_desc,
                        &cand.algo,
                        ws_ptr as *mut c_void,
                        self.ws_bytes,
                        stream,
                    );
                }
                if sync_stream().is_err() {
                    continue;
                }
                let dt = t0.elapsed().as_nanos();
                if dt < best_ns {
                    best_ns = dt;
                    best_algo = Some(cand.algo);
                }
            }
            if let Some(algo) = best_algo {
                plans.insert(
                    (m, n, k, out_dtype),
                    CachedShapePlan {
                        a_desc,
                        b_desc,
                        cd_desc,
                        algo,
                    },
                );
            } else {
                let _ = (self.layout_destroy)(a_desc);
                let _ = (self.layout_destroy)(b_desc);
                let _ = (self.layout_destroy)(cd_desc);
            }
        }
        Ok(())
    }

    /// Clones the tuned `CublasLtMatmulAlgo` from `(m, n_ref, k, out_dtype)` onto
    /// `(m, n_target, k, out_dtype)` when `cublasLtMatmul` accepts it, guaranteeing identical
    /// MMA K-reduction order (`0-ULP` exact parity across verify widths, `#1328`).
    /// Returns `Ok(true)` if the pinned plan was validated and cached, `Ok(false)` otherwise.
    #[allow(clippy::too_many_arguments, clippy::not_unsafe_ptr_arg_deref)]
    pub fn pin_algo_from_ref_n<F: FnMut() -> Result<(), String>>(
        &self,
        stream: CUstream,
        mut sync_stream: F,
        w_u8: CUdeviceptr,
        w_sc_swiz: CUdeviceptr,
        x_u8: CUdeviceptr,
        x_sc_swiz: CUdeviceptr,
        y_out: CUdeviceptr,
        ws_ptr: CUdeviceptr,
        m: i32,
        n_ref: i32,
        n_target: i32,
        k: i32,
        out_bf16: bool,
    ) -> Result<bool, String> {
        let out_dtype = if out_bf16 { CUDA_R_16BF } else { CUDA_R_32F };
        let mut plans = self.plans.borrow_mut();
        let ref_algo = match plans.get(&(m, n_ref, k, out_dtype)) {
            Some(p) => p.algo,
            None => return Ok(false),
        };
        if plans.contains_key(&(m, n_target, k, out_dtype)) {
            return Ok(true);
        }
        unsafe {
            let mut a_desc: CublasLtMatrixLayout = core::ptr::null_mut();
            let mut b_desc: CublasLtMatrixLayout = core::ptr::null_mut();
            let mut cd_desc: CublasLtMatrixLayout = core::ptr::null_mut();
            let st_a =
                (self.layout_create)(&mut a_desc, CUDA_R_4F_E2M1, k as u64, m as u64, k as i64);
            let st_b = (self.layout_create)(
                &mut b_desc,
                CUDA_R_4F_E2M1,
                k as u64,
                n_target as u64,
                k as i64,
            );
            let st_c =
                (self.layout_create)(&mut cd_desc, out_dtype, m as u64, n_target as u64, m as i64);
            if !mg_cublas_ok_1236_ir(st_a as u64)
                || !mg_cublas_ok_1236_ir(st_b as u64)
                || !mg_cublas_ok_1236_ir(st_c as u64)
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
                return Ok(false);
            }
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
            let alpha = 1.0f32;
            let beta = 0.0f32;
            let rc = (self.matmul)(
                self.handle,
                self.op_desc,
                (&alpha as *const f32).cast(),
                w_u8 as *const c_void,
                a_desc,
                x_u8 as *const c_void,
                b_desc,
                (&beta as *const f32).cast(),
                y_out as *const c_void,
                cd_desc,
                y_out as *mut c_void,
                cd_desc,
                &ref_algo,
                ws_ptr as *mut c_void,
                self.ws_bytes,
                stream,
            );
            if !mg_cublas_ok_1236_ir(rc as u64) || sync_stream().is_err() {
                let _ = (self.layout_destroy)(a_desc);
                let _ = (self.layout_destroy)(b_desc);
                let _ = (self.layout_destroy)(cd_desc);
                return Ok(false);
            }
            plans.insert(
                (m, n_target, k, out_dtype),
                CachedShapePlan {
                    a_desc,
                    b_desc,
                    cd_desc,
                    algo: ref_algo,
                },
            );
        }
        Ok(true)
    }

    #[allow(clippy::too_many_arguments, clippy::not_unsafe_ptr_arg_deref)]
    fn gemm_nvfp4_typed(
        &self,
        stream: CUstream,
        w_u8: CUdeviceptr,
        w_sc_swiz: CUdeviceptr,
        alpha: f32,
        x_u8: CUdeviceptr,
        x_sc_swiz: CUdeviceptr,
        y_out: CUdeviceptr,
        ws_ptr: CUdeviceptr,
        m: i32,
        n: i32,
        k: i32,
        out_dtype: i32,
    ) -> Result<(), String> {
        let mut plans = self.plans.borrow_mut();
        if let std::collections::hash_map::Entry::Vacant(e) = plans.entry((m, n, k, out_dtype)) {
            unsafe {
                let mut a_desc: CublasLtMatrixLayout = core::ptr::null_mut();
                let mut b_desc: CublasLtMatrixLayout = core::ptr::null_mut();
                let mut cd_desc: CublasLtMatrixLayout = core::ptr::null_mut();
                let st_a =
                    (self.layout_create)(&mut a_desc, CUDA_R_4F_E2M1, k as u64, m as u64, k as i64);
                let st_b =
                    (self.layout_create)(&mut b_desc, CUDA_R_4F_E2M1, k as u64, n as u64, k as i64);
                let st_c =
                    (self.layout_create)(&mut cd_desc, out_dtype, m as u64, n as u64, m as i64);
                if !mg_cublas_ok_1236_ir(st_a as u64)
                    || !mg_cublas_ok_1236_ir(st_b as u64)
                    || !mg_cublas_ok_1236_ir(st_c as u64)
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
                        "cublasLtMatrixLayoutCreate failed ({st_a}, {st_b}, {st_c}) for M={m} N={n} K={k} dt={out_dtype}"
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
                if !mg_cublas_ok_1236_ir(st as u64) || returned == 0 {
                    let _ = (self.layout_destroy)(a_desc);
                    let _ = (self.layout_destroy)(b_desc);
                    let _ = (self.layout_destroy)(cd_desc);
                    return Err(format!(
                        "cublasLtMatmulAlgoGetHeuristic failed (st={st}, ret={returned}) for M={m} N={n} K={k} dt={out_dtype}"
                    ));
                }
                let chosen = res[..returned as usize]
                    .iter()
                    .find(|r| {
                        mg_cublas_algo_valid_1236_ir(
                            r.state as u64,
                            r.workspace_size as u64,
                            self.ws_bytes as u64,
                        )
                    })
                    .ok_or_else(|| {
                        format!("no valid cublasLt NVFP4 algo for M={m} N={n} K={k} dt={out_dtype}")
                    })?;
                e.insert(CachedShapePlan {
                    a_desc,
                    b_desc,
                    cd_desc,
                    algo: chosen.algo,
                });
            }
        }

        let plan = plans
            .get(&(m, n, k, out_dtype))
            .expect("plan just inserted");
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
            if !mg_cublas_ok_1236_ir(st1 as u64) || !mg_cublas_ok_1236_ir(st2 as u64) {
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
                y_out as *const c_void,
                plan.cd_desc,
                y_out as *mut c_void,
                plan.cd_desc,
                &plan.algo,
                ws_ptr as *mut c_void,
                self.ws_bytes,
                stream,
            );
            if !mg_cublas_ok_1236_ir(st as u64) {
                return Err(format!(
                    "cublasLtMatmul failed (st={st}) for M={m} N={n} K={k} dt={out_dtype}"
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
    let num_k4 = k_blocks.div_ceil(4);
    let buf_bytes = mg_swizzle_buf_bytes_1236_ir(rows as u64, k_blocks as u64) as usize;
    let mut dst = vec![0u8; buf_bytes];
    for r in 0..rows {
        let row_src = &src[r * k_blocks..(r + 1) * k_blocks];
        for (kb, &val) in row_src.iter().enumerate() {
            let off = mg_swizzle_offset_1236_ir(r as u64, kb as u64, num_k4 as u64) as usize;
            dst[off] = val;
        }
    }
    dst
}
