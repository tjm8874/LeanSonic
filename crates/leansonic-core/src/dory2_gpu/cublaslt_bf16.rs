//! Runtime-loaded `libcublasLt` BF16 Tensor Core GEMM backend (`#1452`) for `Dory2.0-4B`
//! Prefill acceleration (`B >= 128`) on Blackwell (`sm_120+`).
//!
//! Computes row-major `Y_f32[B, N] = X_bf16[B, K] @ W_bf16[N, K]^T + beta * Y_f32[B, N]`
//! via column-major `cuBLASLt` (`A = W_bf16^T [N, K]`, `B = X_bf16 [K, B]`, `C = D = Y_f32 [N, B]`,
//! `CUBLAS_COMPUTE_32F`). Uses POSIX `dlopen`/`dlsym` so macOS / CPU-only builds compile cleanly
//! and gracefully fall back to custom W8A8/BF16 PTX kernels if `libcublasLt` is unavailable.

use core::ffi::{c_char, c_int, c_void};
use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::CString;

use crate::cuda_ffi::{CUdeviceptr, CUstream};
use crate::generated_low_ir::{mg_cublas_algo_valid_1236_ir, mg_cublas_ok_1236_ir};
use crate::generated_spec::{
    CUBLASLT_MATMUL_DESC_A_SCALE_POINTER_SSOT, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER_SSOT,
    CUBLASLT_MATMUL_DESC_TRANSA_SSOT, CUBLASLT_MATMUL_DESC_TRANSB_SSOT,
    CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES_SSOT, CUBLAS_COMPUTE_32F_SSOT, CUBLAS_OP_N_SSOT,
    CUBLAS_OP_T_SSOT, CUDA_R_16BF_SSOT, CUDA_R_32F_SSOT, DORY2_CUBLASLT_DESC_FAST_ACCUM_1452_SSOT,
    DORY2_CUDA_R_8F_E4M3_1452_SSOT, DORY2_FP8_MIN_DIM_1452_SSOT, MG_CUBLAS_RTLD_NOW_SSOT,
};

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
unsafe fn load_sym<T>(lib: *mut c_void, name: &str) -> Result<T, String> {
    let c = CString::new(name).map_err(|e| format!("bad symbol {name}: {e}"))?;
    let p = dlsym(lib, c.as_ptr());
    if p.is_null() {
        return Err(format!("cublasLt symbol `{name}` not found"));
    }
    Ok(core::mem::transmute_copy(&p))
}

struct CachedBf16Plan {
    a_desc: CublasLtMatrixLayout,
    b_desc: CublasLtMatrixLayout,
    cd_desc: CublasLtMatrixLayout,
    algo: CublasLtMatmulAlgo,
}

pub struct CublasLtBf16 {
    handle: CublasLtHandle,
    op_desc: CublasLtMatmulDesc,
    fp8_op_desc: Option<CublasLtMatmulDesc>,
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
    plans: RefCell<HashMap<(usize, usize, usize), CachedBf16Plan>>,
    fp8_plans: RefCell<HashMap<(usize, usize, usize), Option<CachedBf16Plan>>>,
}

// SAFETY: `Dory2GpuEngine` serializes all CUDA calls under a single context/stream owner.
unsafe impl Send for CublasLtBf16 {}

impl CublasLtBf16 {
    #[cfg(not(unix))]
    pub fn try_load(_ws_bytes: usize) -> Option<Self> {
        None
    }

    #[cfg(unix)]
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
                let h = unsafe { dlopen(c.as_ptr(), MG_CUBLAS_RTLD_NOW_SSOT) };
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
            if !mg_cublas_ok_1236_ir(desc_create(
                &mut op_desc,
                CUBLAS_COMPUTE_32F_SSOT,
                CUDA_R_32F_SSOT,
            ) as u64)
            {
                lt_destroy(handle);
                return None;
            }
            let op_a = CUBLAS_OP_T_SSOT;
            let op_b = CUBLAS_OP_N_SSOT;
            if !mg_cublas_ok_1236_ir(desc_set_attr(
                op_desc,
                CUBLASLT_MATMUL_DESC_TRANSA_SSOT,
                (&op_a as *const i32).cast(),
                core::mem::size_of::<i32>(),
            ) as u64)
                || !mg_cublas_ok_1236_ir(desc_set_attr(
                    op_desc,
                    CUBLASLT_MATMUL_DESC_TRANSB_SSOT,
                    (&op_b as *const i32).cast(),
                    core::mem::size_of::<i32>(),
                ) as u64)
            {
                desc_destroy(op_desc);
                lt_destroy(handle);
                return None;
            }

            let mut pref: CublasLtMatmulPreference = core::ptr::null_mut();
            if !mg_cublas_ok_1236_ir(pref_create(&mut pref) as u64) {
                desc_destroy(op_desc);
                lt_destroy(handle);
                return None;
            }
            if !mg_cublas_ok_1236_ir(pref_set_attr(
                pref,
                CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES_SSOT,
                (&ws_bytes as *const usize).cast(),
                core::mem::size_of::<usize>(),
            ) as u64)
            {
                pref_destroy(pref);
                desc_destroy(op_desc);
                lt_destroy(handle);
                return None;
            }

            let mut fp8_op_desc: CublasLtMatmulDesc = core::ptr::null_mut();
            let fp8_ok = mg_cublas_ok_1236_ir(desc_create(
                &mut fp8_op_desc,
                CUBLAS_COMPUTE_32F_SSOT,
                CUDA_R_32F_SSOT,
            ) as u64)
                && mg_cublas_ok_1236_ir(desc_set_attr(
                    fp8_op_desc,
                    CUBLASLT_MATMUL_DESC_TRANSA_SSOT,
                    (&op_a as *const i32).cast(),
                    core::mem::size_of::<i32>(),
                ) as u64)
                && mg_cublas_ok_1236_ir(desc_set_attr(
                    fp8_op_desc,
                    CUBLASLT_MATMUL_DESC_TRANSB_SSOT,
                    (&op_b as *const i32).cast(),
                    core::mem::size_of::<i32>(),
                ) as u64);
            let fp8_op = if fp8_ok {
                let fast_accum: i8 = 1;
                let _ = desc_set_attr(
                    fp8_op_desc,
                    DORY2_CUBLASLT_DESC_FAST_ACCUM_1452_SSOT,
                    (&fast_accum as *const i8).cast(),
                    core::mem::size_of::<i8>(),
                );
                Some(fp8_op_desc)
            } else {
                if !fp8_op_desc.is_null() {
                    desc_destroy(fp8_op_desc);
                }
                None
            };

            Some(Self {
                handle,
                op_desc,
                fp8_op_desc: fp8_op,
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
                fp8_plans: RefCell::new(HashMap::new()),
            })
        }
    }

    /// Computes row-major `Y_f32[B, N] = X_bf16[B, K] @ W_bf16[N, K]^T + beta * Y_f32[B, N]`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gemm_bf16_f32(
        &self,
        w_bf16: CUdeviceptr,
        x_bf16: CUdeviceptr,
        y_f32: CUdeviceptr,
        b: usize,
        n_out: usize,
        k_in: usize,
        beta: f32,
        ws_ptr: CUdeviceptr,
        stream: CUstream,
    ) -> Result<(), String> {
        let key = (n_out, b, k_in);
        let mut plans = self.plans.borrow_mut();
        if let std::collections::hash_map::Entry::Vacant(e) = plans.entry(key) {
            unsafe {
                let mut a_desc: CublasLtMatrixLayout = core::ptr::null_mut();
                let mut b_desc: CublasLtMatrixLayout = core::ptr::null_mut();
                let mut cd_desc: CublasLtMatrixLayout = core::ptr::null_mut();
                // Col-major A = W [K, N], B = X [K, B], C/D = Y [N, B]
                let s1 = (self.layout_create)(
                    &mut a_desc,
                    CUDA_R_16BF_SSOT,
                    k_in as u64,
                    n_out as u64,
                    k_in as i64,
                );
                let s2 = (self.layout_create)(
                    &mut b_desc,
                    CUDA_R_16BF_SSOT,
                    k_in as u64,
                    b as u64,
                    k_in as i64,
                );
                let s3 = (self.layout_create)(
                    &mut cd_desc,
                    CUDA_R_32F_SSOT,
                    n_out as u64,
                    b as u64,
                    n_out as i64,
                );
                if !mg_cublas_ok_1236_ir(s1 as u64)
                    || !mg_cublas_ok_1236_ir(s2 as u64)
                    || !mg_cublas_ok_1236_ir(s3 as u64)
                {
                    if !a_desc.is_null() {
                        (self.layout_destroy)(a_desc);
                    }
                    if !b_desc.is_null() {
                        (self.layout_destroy)(b_desc);
                    }
                    if !cd_desc.is_null() {
                        (self.layout_destroy)(cd_desc);
                    }
                    return Err(format!(
                        "cublasLt layout create failed ({s1},{s2},{s3}) for N={n_out} B={b} K={k_in}"
                    ));
                }
                let mut heur = CublasLtMatmulHeuristicResult::default();
                let mut returned: i32 = 0;
                let st = (self.algo_heuristic)(
                    self.handle,
                    self.op_desc,
                    a_desc,
                    b_desc,
                    cd_desc,
                    cd_desc,
                    self.pref,
                    1,
                    &mut heur,
                    &mut returned,
                );
                if !mg_cublas_ok_1236_ir(st as u64)
                    || returned <= 0
                    || !mg_cublas_algo_valid_1236_ir(
                        heur.state as u64,
                        heur.workspace_size as u64,
                        self.ws_bytes as u64,
                    )
                {
                    (self.layout_destroy)(a_desc);
                    (self.layout_destroy)(b_desc);
                    (self.layout_destroy)(cd_desc);
                    return Err(format!(
                        "cublasLt heuristic failed st={st} ret={returned} for N={n_out} B={b} K={k_in}"
                    ));
                }
                e.insert(CachedBf16Plan {
                    a_desc,
                    b_desc,
                    cd_desc,
                    algo: heur.algo,
                });
            }
        }
        let plan = plans.get(&key).expect("plan inserted");
        let alpha = 1.0_f32;
        let st = unsafe {
            (self.matmul)(
                self.handle,
                self.op_desc,
                (&alpha as *const f32).cast(),
                w_bf16 as *const c_void,
                plan.a_desc,
                x_bf16 as *const c_void,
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
            )
        };
        if !mg_cublas_ok_1236_ir(st as u64) {
            return Err(format!(
                "cublasLtMatmul failed st={st} for N={n_out} B={b} K={k_in}"
            ));
        }
        Ok(())
    }

    /// Computes row-major `Y_f32[B, N] = (X_fp8 * s_x) @ (W_fp8 * s_w)^T + beta * Y_f32`
    /// at full 2x Blackwell `sm_120` FP8 E4M3 Tensor Core rate (~420+ TFLOPS!).
    /// Returns `Ok(false)` if FP8 heuristic is unavailable for this shape (caller falls back to BF16).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_gemm_fp8_f32(
        &self,
        w_fp8: CUdeviceptr,
        x_fp8: CUdeviceptr,
        d_w_scale: CUdeviceptr,
        d_x_scale: CUdeviceptr,
        y_f32: CUdeviceptr,
        b: usize,
        n_out: usize,
        k_in: usize,
        beta: f32,
        ws_ptr: CUdeviceptr,
        stream: CUstream,
    ) -> Result<bool, String> {
        let Some(fp8_desc) = self.fp8_op_desc else {
            return Ok(false);
        };
        if (b & 15) != 0 || (n_out & 15) != 0 || (k_in & 15) != 0 {
            return Ok(false);
        }
        let key = (n_out, b, k_in);
        let mut plans = self.fp8_plans.borrow_mut();
        if !plans.contains_key(&key) {
            unsafe {
                let mut a_desc: CublasLtMatrixLayout = core::ptr::null_mut();
                let mut b_desc: CublasLtMatrixLayout = core::ptr::null_mut();
                let mut cd_desc: CublasLtMatrixLayout = core::ptr::null_mut();
                let s1 = (self.layout_create)(
                    &mut a_desc,
                    DORY2_CUDA_R_8F_E4M3_1452_SSOT,
                    k_in as u64,
                    n_out as u64,
                    k_in as i64,
                );
                let s2 = (self.layout_create)(
                    &mut b_desc,
                    DORY2_CUDA_R_8F_E4M3_1452_SSOT,
                    k_in as u64,
                    b as u64,
                    k_in as i64,
                );
                let s3 = (self.layout_create)(
                    &mut cd_desc,
                    CUDA_R_32F_SSOT,
                    n_out as u64,
                    b as u64,
                    n_out as i64,
                );
                if !mg_cublas_ok_1236_ir(s1 as u64)
                    || !mg_cublas_ok_1236_ir(s2 as u64)
                    || !mg_cublas_ok_1236_ir(s3 as u64)
                {
                    if !a_desc.is_null() {
                        (self.layout_destroy)(a_desc);
                    }
                    if !b_desc.is_null() {
                        (self.layout_destroy)(b_desc);
                    }
                    if !cd_desc.is_null() {
                        (self.layout_destroy)(cd_desc);
                    }
                    plans.insert(key, None);
                    return Ok(false);
                }
                let mut heur = CublasLtMatmulHeuristicResult::default();
                let mut returned: i32 = 0;
                let st = (self.algo_heuristic)(
                    self.handle,
                    fp8_desc,
                    a_desc,
                    b_desc,
                    cd_desc,
                    cd_desc,
                    self.pref,
                    1,
                    &mut heur,
                    &mut returned,
                );
                if !mg_cublas_ok_1236_ir(st as u64)
                    || returned <= 0
                    || !mg_cublas_algo_valid_1236_ir(
                        heur.state as u64,
                        heur.workspace_size as u64,
                        self.ws_bytes as u64,
                    )
                {
                    (self.layout_destroy)(a_desc);
                    (self.layout_destroy)(b_desc);
                    (self.layout_destroy)(cd_desc);
                    plans.insert(key, None);
                    return Ok(false);
                }
                plans.insert(
                    key,
                    Some(CachedBf16Plan {
                        a_desc,
                        b_desc,
                        cd_desc,
                        algo: heur.algo,
                    }),
                );
            }
        }
        let Some(plan) = plans.get(&key).and_then(|p| p.as_ref()) else {
            return Ok(false);
        };
        unsafe {
            let a_sc_ptr = d_w_scale as *const c_void;
            let b_sc_ptr = d_x_scale as *const c_void;
            let _ = (self.desc_set_attr)(
                fp8_desc,
                CUBLASLT_MATMUL_DESC_A_SCALE_POINTER_SSOT,
                (&a_sc_ptr as *const *const c_void).cast(),
                core::mem::size_of::<*const c_void>(),
            );
            let _ = (self.desc_set_attr)(
                fp8_desc,
                CUBLASLT_MATMUL_DESC_B_SCALE_POINTER_SSOT,
                (&b_sc_ptr as *const *const c_void).cast(),
                core::mem::size_of::<*const c_void>(),
            );
            let alpha = 1.0_f32;
            let st = (self.matmul)(
                self.handle,
                fp8_desc,
                (&alpha as *const f32).cast(),
                w_fp8 as *const c_void,
                plan.a_desc,
                x_fp8 as *const c_void,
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
            if !mg_cublas_ok_1236_ir(st as u64) {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

impl Drop for CublasLtBf16 {
    fn drop(&mut self) {
        unsafe {
            for (_, plan) in self.plans.borrow_mut().drain() {
                (self.layout_destroy)(plan.a_desc);
                (self.layout_destroy)(plan.b_desc);
                (self.layout_destroy)(plan.cd_desc);
            }
            for (_, plan) in self.fp8_plans.borrow_mut().drain() {
                if let Some(p) = plan {
                    (self.layout_destroy)(p.a_desc);
                    (self.layout_destroy)(p.b_desc);
                    (self.layout_destroy)(p.cd_desc);
                }
            }
            if let Some(fd) = self.fp8_op_desc {
                (self.desc_destroy)(fd);
            }
            (self.pref_destroy)(self.pref);
            (self.desc_destroy)(self.op_desc);
            (self.lt_destroy)(self.handle);
        }
    }
}

impl super::Dory2GpuEngine {
    /// `#1452` Track 1D: Blackwell `cuBLASLt` BF16 Prefill GEMM (`B >= 128`, ~350–450+ TFLOPS).
    /// Returns `Ok(true)` if handled by `cuBLASLt`, or `Ok(false)` to fall back to custom PTX.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_run_linear_cublaslt_bf16(
        &self,
        lin: &super::Dory2Linear,
        x_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        out_gate_ptr: CUdeviceptr,
        b: usize,
        accum_mode: i32,
        prequantized: bool,
    ) -> Result<bool, String> {
        if b < 128 {
            return Ok(false);
        }
        let Some(ref lt) = self.cublaslt else {
            return Ok(false);
        };
        let stream = self.ctx.compute_stream;
        let max_w_elems = super::DORY2_FFN * super::DORY2_D;

        // Try 2x-rate Blackwell FP8 E4M3 Tensor Core path first for Q8Split weights when enabled!
        if self.use_fp8_prefill && (b & 15) == 0 {
            if let super::Dory2Linear::Q8Split {
                w_i8,
                w_scale_f16,
                n_out,
                k_in,
                amax,
            } = lin
            {
                if (prequantized
                    || (*n_out >= DORY2_FP8_MIN_DIM_1452_SSOT
                        && *k_in >= DORY2_FP8_MIN_DIM_1452_SSOT))
                    && (*n_out * *k_in) <= max_w_elems
                    && ((*n_out * *k_in) & 7) == 0
                    && (*n_out & 15) == 0
                    && (*k_in & 15) == 0
                {
                    let d_x_scale = self.fp8_scales.ptr + 4;
                    let d_w_scale = self.fp8_scales.ptr + 8;
                    if !prequantized {
                        self.convert_f32_to_fp8_scratch(x_ptr, b * *k_in, false)?;
                    }
                    let octets = (*n_out * *k_in) >> 3;
                    let ws = (*amax / 448.0_f32).max(1e-12_f32);
                    let inv_ws = 1.0_f32 / ws;
                    let mut pwi = w_i8.ptr;
                    let mut pws = w_scale_f16.ptr;
                    let mut pwf = self.w_bf16_scratch.ptr;
                    let mut pdws = d_w_scale;
                    let mut pinv = inv_ws;
                    let mut psc = ws;
                    let mut poct = octets as i32;
                    let mut args: [*mut c_void; 7] = [
                        (&mut pwi as *mut CUdeviceptr).cast(),
                        (&mut pws as *mut CUdeviceptr).cast(),
                        (&mut pwf as *mut CUdeviceptr).cast(),
                        (&mut pdws as *mut CUdeviceptr).cast(),
                        (&mut pinv as *mut f32).cast(),
                        (&mut psc as *mut f32).cast(),
                        (&mut poct as *mut i32).cast(),
                    ];
                    unsafe {
                        self.launch(
                            self.fns.dequant_q8_to_fp8,
                            ((octets as u32).div_ceil(256), 1, 1),
                            (256, 1, 1),
                            &mut args,
                            stream,
                        )?;
                    }
                    let (dst_ptr, beta) = match accum_mode {
                        0 => (out_ptr, 0.0_f32),
                        1 => (out_ptr, 1.0_f32),
                        2 => (self.u_buf.ptr, 0.0_f32),
                        _ => (out_ptr, 0.0_f32),
                    };
                    if lt.try_gemm_fp8_f32(
                        self.w_bf16_scratch.ptr,
                        self.x_bf16_scratch.ptr,
                        d_w_scale,
                        d_x_scale,
                        dst_ptr,
                        b,
                        *n_out,
                        *k_in,
                        beta,
                        self.cublaslt_ws.ptr,
                        stream,
                    )? {
                        if accum_mode == 2 || accum_mode == 3 {
                            let mut pd = out_ptr;
                            let mut ps = dst_ptr;
                            let mut pg = out_gate_ptr;
                            let mut pb = b as i32;
                            let mut pn = *n_out as i32;
                            let mut padd = if accum_mode == 2 { 1i32 } else { 0i32 };
                            let mut args: [*mut c_void; 6] = [
                                (&mut pd as *mut CUdeviceptr).cast(),
                                (&mut ps as *mut CUdeviceptr).cast(),
                                (&mut pg as *mut CUdeviceptr).cast(),
                                (&mut pb as *mut i32).cast(),
                                (&mut pn as *mut i32).cast(),
                                (&mut padd as *mut i32).cast(),
                            ];
                            unsafe {
                                self.launch(
                                    self.fns.gated_accum_f32,
                                    (((*n_out >> 2) as u32).div_ceil(256), b as u32, 1),
                                    (256, 1, 1),
                                    &mut args,
                                    stream,
                                )?;
                            }
                        }
                        return Ok(true);
                    }
                }
            }
        }

        let (w_bf16_ptr, n_out, k_in) = match lin {
            super::Dory2Linear::Q8Split {
                w_i8,
                w_scale_f16,
                n_out,
                k_in,
                ..
            } if (*n_out * *k_in) <= max_w_elems && ((*n_out * *k_in) & 7) == 0 => {
                let octets = (*n_out * *k_in) >> 3;
                let mut pwi = w_i8.ptr;
                let mut pws = w_scale_f16.ptr;
                let mut pwb = self.w_bf16_scratch.ptr;
                let mut poct = octets as i32;
                let mut args: [*mut c_void; 4] = [
                    (&mut pwi as *mut CUdeviceptr).cast(),
                    (&mut pws as *mut CUdeviceptr).cast(),
                    (&mut pwb as *mut CUdeviceptr).cast(),
                    (&mut poct as *mut i32).cast(),
                ];
                unsafe {
                    self.launch(
                        self.fns.dequant_q8_to_bf16,
                        ((octets as u32).div_ceil(256), 1, 1),
                        (256, 1, 1),
                        &mut args,
                        stream,
                    )?;
                }
                (self.w_bf16_scratch.ptr, *n_out, *k_in)
            }
            super::Dory2Linear::Bf16 {
                w_bf16,
                n_out,
                k_in,
            } if (*n_out * *k_in) <= max_w_elems => (w_bf16.ptr, *n_out, *k_in),
            _ => return Ok(false),
        };
        if !prequantized {
            self.convert_f32_to_bf16_scratch(x_ptr, b * k_in)?;
        }
        let (dst_ptr, beta) = match accum_mode {
            0 => (out_ptr, 0.0_f32),
            1 => (out_ptr, 1.0_f32),
            2 => (self.u_buf.ptr, 0.0_f32),
            _ => (out_ptr, 0.0_f32),
        };
        lt.gemm_bf16_f32(
            w_bf16_ptr,
            self.x_bf16_scratch.ptr,
            dst_ptr,
            b,
            n_out,
            k_in,
            beta,
            self.cublaslt_ws.ptr,
            stream,
        )?;
        if accum_mode == 2 || accum_mode == 3 {
            let mut pd = out_ptr;
            let mut ps = dst_ptr;
            let mut pg = out_gate_ptr;
            let mut pb = b as i32;
            let mut pn = n_out as i32;
            let mut padd = if accum_mode == 2 { 1i32 } else { 0i32 };
            let mut args: [*mut c_void; 6] = [
                (&mut pd as *mut CUdeviceptr).cast(),
                (&mut ps as *mut CUdeviceptr).cast(),
                (&mut pg as *mut CUdeviceptr).cast(),
                (&mut pb as *mut i32).cast(),
                (&mut pn as *mut i32).cast(),
                (&mut padd as *mut i32).cast(),
            ];
            unsafe {
                self.launch(
                    self.fns.gated_accum_f32,
                    (((n_out >> 2) as u32).div_ceil(256), b as u32, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )?;
            }
        }
        Ok(true)
    }

    pub(super) fn convert_f32_to_fp8_scratch(
        &self,
        src_ptr: CUdeviceptr,
        elems: usize,
        relu2_mode: bool,
    ) -> Result<(), String> {
        let stream = self.ctx.compute_stream;
        let d_amax = self.fp8_scales.ptr;
        let d_x_scale = self.fp8_scales.ptr + 4;
        unsafe {
            crate::cuda_ffi::check_cu(
                (self.ctx.api.cuMemsetD32Async)(d_amax, 0, 1, stream),
                "fp8 amax zero",
            )?;
        }
        let quads = elems >> 2;
        let mut px = src_ptr;
        let mut pa = d_amax;
        let mut pq = quads as i32;
        let mut pr = if relu2_mode { 1i32 } else { 0i32 };
        let mut args1: [*mut c_void; 4] = [
            (&mut px as *mut CUdeviceptr).cast(),
            (&mut pa as *mut CUdeviceptr).cast(),
            (&mut pq as *mut i32).cast(),
            (&mut pr as *mut i32).cast(),
        ];
        unsafe {
            self.launch(
                self.fns.f32_amax_f32,
                (((quads as u32).div_ceil(256)).min(256), 1, 1),
                (256, 1, 1),
                &mut args1,
                stream,
            )?;
        }
        let mut px2 = src_ptr;
        let mut pdst = self.x_bf16_scratch.ptr;
        let mut pa2 = d_amax;
        let mut pxs = d_x_scale;
        let mut pq2 = quads as i32;
        let mut pr2 = if relu2_mode { 1i32 } else { 0i32 };
        let mut args2: [*mut c_void; 6] = [
            (&mut px2 as *mut CUdeviceptr).cast(),
            (&mut pdst as *mut CUdeviceptr).cast(),
            (&mut pa2 as *mut CUdeviceptr).cast(),
            (&mut pxs as *mut CUdeviceptr).cast(),
            (&mut pq2 as *mut i32).cast(),
            (&mut pr2 as *mut i32).cast(),
        ];
        unsafe {
            self.launch(
                self.fns.f32_to_fp8_vec,
                ((quads as u32).div_ceil(256), 1, 1),
                (256, 1, 1),
                &mut args2,
                stream,
            )
        }
    }

    pub(super) fn convert_f32_to_bf16_scratch(
        &self,
        src_ptr: CUdeviceptr,
        elems: usize,
    ) -> Result<(), String> {
        let quads = elems >> 2;
        let mut px = src_ptr;
        let mut pdst = self.x_bf16_scratch.ptr;
        let mut pq = quads as i32;
        let mut args: [*mut c_void; 3] = [
            (&mut px as *mut CUdeviceptr).cast(),
            (&mut pdst as *mut CUdeviceptr).cast(),
            (&mut pq as *mut i32).cast(),
        ];
        unsafe {
            self.launch(
                self.fns.f32_to_bf16_vec,
                ((quads as u32).div_ceil(256), 1, 1),
                (256, 1, 1),
                &mut args,
                self.ctx.compute_stream,
            )
        }
    }

    pub(super) fn convert_relu2_to_bf16_scratch(
        &self,
        src_ptr: CUdeviceptr,
        elems: usize,
    ) -> Result<(), String> {
        let quads = elems >> 2;
        let mut px = src_ptr;
        let mut pdst = self.x_bf16_scratch.ptr;
        let mut pq = quads as i32;
        let mut args: [*mut c_void; 3] = [
            (&mut px as *mut CUdeviceptr).cast(),
            (&mut pdst as *mut CUdeviceptr).cast(),
            (&mut pq as *mut i32).cast(),
        ];
        unsafe {
            self.launch(
                self.fns.relu2_to_bf16_vec,
                ((quads as u32).div_ceil(256), 1, 1),
                (256, 1, 1),
                &mut args,
                self.ctx.compute_stream,
            )
        }
    }

    /// Prefill only `tail_tokens` starting at `start_offset` (used by `Dory2PrefixCache` partial hits).
    pub fn prefill_tail_tokens(
        &mut self,
        tail_tokens: &[u32],
        start_offset: usize,
        sync_draft_bank: bool,
    ) -> Result<u32, String> {
        if tail_tokens.is_empty() {
            return Err("Dory2 prefill_tail_tokens: empty tail".into());
        }
        if start_offset + tail_tokens.len() >= self.max_ctx {
            return Err(format!(
                "prompt len {} exceeds max_ctx {}",
                start_offset + tail_tokens.len(),
                self.max_ctx
            ));
        }
        self.live_kv.on_kv_write_at(start_offset);
        let mut offset = 0usize;
        while offset < tail_tokens.len() {
            let chunk = (tail_tokens.len() - offset).min(self.effective_prefill_chunk);
            let is_last = offset + chunk == tail_tokens.len();
            let abs_pos = start_offset + offset;
            let tier = if chunk >= 16 {
                0
            } else {
                Self::gqa_tier_for_pos(abs_pos)
            };
            self.run_input_block(
                &tail_tokens[offset..offset + chunk],
                self.h_in_buf.ptr,
                abs_pos,
                tier,
                None,
            )?;
            self.run_recurrent_and_output_dev(
                self.h_in_buf.ptr,
                chunk,
                0,
                abs_pos as i32,
                tier,
                false,
                self.num_loops,
                None,
                false,
                is_last,
            )?;
            if sync_draft_bank
                && crate::generated_low_ir::dory2_loop_draft_enabled_1423_ir(
                    self.num_loops as u64,
                    self.draft_loops as u64,
                    true,
                )
            {
                self.run_recurrent_and_output_dev(
                    self.h_in_buf.ptr,
                    chunk,
                    0,
                    abs_pos as i32,
                    tier,
                    true,
                    self.draft_loops,
                    None,
                    false,
                    false,
                )?;
            }
            offset += chunk;
        }
        self.pos = start_offset + tail_tokens.len();
        self.logits_valid = true;
        Ok(self.argmax_logits_rows(1)?[0])
    }

    /// Prefill prompt tokens into Target (and Draft 1-loop bank if `sync_draft_bank` is true)
    /// and return the greedy first generated token.
    pub fn prefill_tokens(&mut self, tokens: &[u32], sync_draft_bank: bool) -> Result<u32, String> {
        if tokens.is_empty() {
            return Err("Dory2 prefill_tokens: empty prompt".into());
        }
        if tokens.len() >= self.max_ctx {
            return Err(format!(
                "prompt len {} exceeds max_ctx {}",
                tokens.len(),
                self.max_ctx
            ));
        }
        self.reset()?;
        self.last_prompt_tokens = tokens.to_vec();
        self.prefill_tail_tokens(tokens, 0, sync_draft_bank)
    }
}
