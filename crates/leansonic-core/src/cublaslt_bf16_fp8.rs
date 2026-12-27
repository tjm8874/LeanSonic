#![allow(unused_imports)]
//! Runtime-loaded `libcublasLt` BF16 Tensor Core GEMM backend (`#1452`) for `Dory2.0-4B`
//! Prefill acceleration (`B >= 128`) on Blackwell (`sm_120+`).
//!
//! Computes row-major `Y_f32[B, N] = X_bf16[B, K] @ W_bf16[N, K]^T + beta * Y_f32[B, N]`
//! via column-major `cuBLASLt` (`A = W_bf16^T [N, K]`, `B = X_bf16 [K, B]`, `C = D = Y_f32 [N, B]`,
//! `CUBLAS_COMPUTE_32F`). Uses POSIX `dlopen`/`dlsym` so macOS / CPU-only builds compile cleanly
//! and gracefully fall back to custom W8A8/BF16 PTX kernels if `libcublasLt` is unavailable.

use core::ffi::{c_char, c_int, c_void};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ffi::CString;

use crate::cuda_ffi::{CUdeviceptr, CUstream, DeviceBuf};
use crate::generated_low_ir::{
    dory2_fp8_plan_permanent_fail_1457_ir, dory2_fp8_shape_eligible_1457_ir,
    dory2_rec_mlp_fp8_cache_admit_1458_ir, dory2_shared_input_cache_hit_1457_ir,
    mg_cublas_algo_valid_1236_ir, mg_cublas_ok_1236_ir,
};
use crate::generated_spec::{
    CUBLASLT_MATMUL_DESC_A_SCALE_POINTER_SSOT, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER_SSOT,
    CUBLASLT_MATMUL_DESC_TRANSA_SSOT, CUBLASLT_MATMUL_DESC_TRANSB_SSOT,
    CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES_SSOT, CUBLAS_COMPUTE_32F_SSOT, CUBLAS_OP_N_SSOT,
    CUBLAS_OP_T_SSOT, CUDA_R_16BF_SSOT, CUDA_R_32F_SSOT, DORY2_CUBLASLT_DESC_FAST_ACCUM_1452_SSOT,
    DORY2_CUDA_R_8F_E4M3_1452_SSOT, DORY2_FP8_MIN_DIM_1452_SSOT,
    DORY2_REC_MLP_MATRIX_BYTES_1458_SSOT, DORY2_REC_MLP_MATRIX_COUNT_1458_SSOT,
    DORY2_REC_MLP_SCALE_POOL_BYTES_1458_SSOT, DORY2_REC_MLP_TOTAL_E4M3_BYTES_1458_SSOT,
    DORY2_SCRATCH_FMT_BF16_1457_SSOT, DORY2_SCRATCH_FMT_FP8_1457_SSOT,
    DORY2_SCRATCH_FMT_NONE_1457_SSOT, MG_CUBLAS_RTLD_NOW_SSOT,
};

pub type CublasLtHandle = *mut c_void;
pub type CublasLtMatmulDesc = *mut c_void;
pub type CublasLtMatrixLayout = *mut c_void;
pub type CublasLtMatmulPreference = *mut c_void;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CublasLtMatmulAlgo {
    data: [u64; 8],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CublasLtMatmulHeuristicResult {
    algo: CublasLtMatmulAlgo,
    workspace_size: usize,
    state: i32,
    waves_count: f32,
    reserved: [i32; 4],
}

pub type FnLtCreate = unsafe extern "C" fn(*mut CublasLtHandle) -> i32;
pub type FnLtDestroy = unsafe extern "C" fn(CublasLtHandle) -> i32;
pub type FnDescCreate = unsafe extern "C" fn(*mut CublasLtMatmulDesc, i32, i32) -> i32;
pub type FnDescDestroy = unsafe extern "C" fn(CublasLtMatmulDesc) -> i32;
pub type FnDescSetAttr = unsafe extern "C" fn(CublasLtMatmulDesc, i32, *const c_void, usize) -> i32;
pub type FnLayoutCreate =
    unsafe extern "C" fn(*mut CublasLtMatrixLayout, i32, u64, u64, i64) -> i32;
pub type FnLayoutDestroy = unsafe extern "C" fn(CublasLtMatrixLayout) -> i32;
pub type FnPrefCreate = unsafe extern "C" fn(*mut CublasLtMatmulPreference) -> i32;
pub type FnPrefDestroy = unsafe extern "C" fn(CublasLtMatmulPreference) -> i32;
pub type FnPrefSetAttr =
    unsafe extern "C" fn(CublasLtMatmulPreference, i32, *const c_void, usize) -> i32;
pub type FnAlgoHeuristic = unsafe extern "C" fn(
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
pub type FnMatmul = unsafe extern "C" fn(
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
    pub fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    pub fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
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

/// Fault-injection modes for `#1457` pre-plan fallback & error-handling tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fp8FaultMode {
    None,
    NoDesc,
    AllPlanNone,
    PartialShapeNone { n_out: usize, k_in: usize },
    ScaleSetErr,
    MatmulErr,
}

/// Telemetry counters for `#1457` / `#1458` prefill conversion & cache audits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Dory2PrefillStats {
    pub fp8_w_convs: u64,
    pub bf16_w_convs: u64,
    pub fp8_x_convs: u64,
    pub bf16_x_convs: u64,
    pub fp8_w_cache_hits: u64,
    pub fp8_plan_fallbacks: u64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SharedInputScratchState {
    pub fmt: u64,
    pub src_ptr: CUdeviceptr,
    pub elems: usize,
    pub relu2: bool,
    pub gen: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RecMlpWeightKey {
    pub w_i8_ptr: CUdeviceptr,
    pub w_scale_ptr: CUdeviceptr,
    pub n_out: usize,
    pub k_in: usize,
}

pub struct RecMlpFp8Pool {
    pub e4m3_pool: DeviceBuf,
    pub scale_pool: DeviceBuf,
    pub slots: HashMap<RecMlpWeightKey, (CUdeviceptr, CUdeviceptr)>,
}

/// Per-engine mutable state for `#1457` typed shared-input scratch & `#1458` recurrent MLP E4M3 cache.
pub struct Dory2PrefillState {
    pub x_scratch: Cell<SharedInputScratchState>,
    pub x_gen: Cell<u64>,
    pub cur_prefill_total_tokens: Cell<usize>,
    pub use_fp8_mlp_cache: Cell<bool>,
    pub vram_budget_override: Cell<Option<usize>>,
    pub fp8_fault_mode: Cell<Fp8FaultMode>,
    pub stats: Cell<Dory2PrefillStats>,
    pub rec_mlp_pool: RefCell<Option<RecMlpFp8Pool>>,
}

impl Dory2PrefillState {
    pub fn new(use_fp8_mlp_cache: bool) -> Self {
        Self {
            x_scratch: Cell::new(SharedInputScratchState::default()),
            x_gen: Cell::new(1),
            cur_prefill_total_tokens: Cell::new(0),
            use_fp8_mlp_cache: Cell::new(use_fp8_mlp_cache),
            vram_budget_override: Cell::new(None),
            fp8_fault_mode: Cell::new(Fp8FaultMode::None),
            stats: Cell::new(Dory2PrefillStats::default()),
            rec_mlp_pool: RefCell::new(None),
        }
    }

    #[inline]
    pub fn invalidate_x_scratch(&self) {
        let next_gen = self.x_gen.get().wrapping_add(1).max(1);
        self.x_gen.set(next_gen);
        self.x_scratch.set(SharedInputScratchState {
            fmt: DORY2_SCRATCH_FMT_NONE_1457_SSOT,
            src_ptr: 0,
            elems: 0,
            relu2: false,
            gen: next_gen,
        });
    }

    #[inline]
    pub fn set_total_tokens(&self, n: usize) {
        self.cur_prefill_total_tokens.set(n);
    }

    pub fn clear_mlp_cache(&self) {
        *self.rec_mlp_pool.borrow_mut() = None;
    }

    pub fn mlp_cache_bytes(&self) -> usize {
        self.rec_mlp_pool
            .borrow()
            .as_ref()
            .map_or(0, |p| p.e4m3_pool.byte_len + p.scale_pool.byte_len)
    }

    pub fn mlp_cache_entries(&self) -> usize {
        self.rec_mlp_pool
            .borrow()
            .as_ref()
            .map_or(0, |p| p.slots.len())
    }
}

pub struct CachedBf16Plan {
    a_desc: CublasLtMatrixLayout,
    b_desc: CublasLtMatrixLayout,
    cd_desc: CublasLtMatrixLayout,
    algo: CublasLtMatmulAlgo,
}

pub struct CublasLtBf16 {
    pub handle: CublasLtHandle,
    pub op_desc: CublasLtMatmulDesc,
    pub fp8_op_desc: Option<CublasLtMatmulDesc>,
    pub pref: CublasLtMatmulPreference,
    pub ws_bytes: usize,
    pub lt_destroy: FnLtDestroy,
    pub desc_destroy: FnDescDestroy,
    pub desc_set_attr: FnDescSetAttr,
    pub layout_create: FnLayoutCreate,
    pub layout_destroy: FnLayoutDestroy,
    pub pref_destroy: FnPrefDestroy,
    pub algo_heuristic: FnAlgoHeuristic,
    pub matmul: FnMatmul,
    pub plans: RefCell<HashMap<(usize, usize, usize), CachedBf16Plan>>,
    pub fp8_plans: RefCell<HashMap<(usize, usize, usize), Option<CachedBf16Plan>>>,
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
    pub(crate) fn gemm_bf16_f32(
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

    /// Pre-checks whether a valid cuBLASLt FP8 E4M3 heuristic plan exists for `(n_out, b, k_in)`
    /// BEFORE any `X` or `W` conversion (`#1457`). Caches `None` ONLY for permanent unsupported
    /// statuses (`INVALID_VALUE` / `NOT_SUPPORTED` / zero returned algos / workspace exceeded);
    /// transient runtime errors return `Err(...)` without poisoning the cache.
    pub fn has_fp8_plan(
        &self,
        n_out: usize,
        b: usize,
        k_in: usize,
        fault: Fp8FaultMode,
    ) -> Result<bool, String> {
        match fault {
            Fp8FaultMode::NoDesc | Fp8FaultMode::AllPlanNone => return Ok(false),
            Fp8FaultMode::PartialShapeNone {
                n_out: fn_out,
                k_in: fk_in,
            } if fn_out == n_out && fk_in == k_in => return Ok(false),
            _ => {}
        }
        let Some(fp8_desc) = self.fp8_op_desc else {
            return Ok(false);
        };
        if (b & 15) != 0 || (n_out & 15) != 0 || (k_in & 15) != 0 {
            return Ok(false);
        }
        let key = (n_out, b, k_in);
        let mut plans = self.fp8_plans.borrow_mut();
        if let Some(cached) = plans.get(&key) {
            return Ok(cached.is_some());
        }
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
                let bad = if !mg_cublas_ok_1236_ir(s1 as u64) {
                    s1
                } else if !mg_cublas_ok_1236_ir(s2 as u64) {
                    s2
                } else {
                    s3
                };
                if dory2_fp8_plan_permanent_fail_1457_ir(bad as u64) {
                    plans.insert(key, None);
                    return Ok(false);
                }
                return Err(format!(
                    "cublasLtMatrixLayoutCreate(FP8) transient failure st={bad} for N={n_out} B={b} K={k_in}"
                ));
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
            if !mg_cublas_ok_1236_ir(st as u64) {
                (self.layout_destroy)(a_desc);
                (self.layout_destroy)(b_desc);
                (self.layout_destroy)(cd_desc);
                if dory2_fp8_plan_permanent_fail_1457_ir(st as u64) {
                    plans.insert(key, None);
                    return Ok(false);
                }
                return Err(format!(
                    "cublasLtMatmulAlgoGetHeuristic(FP8) transient failure st={st} for N={n_out} B={b} K={k_in}"
                ));
            }
            if returned <= 0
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
        Ok(true)
    }

    pub fn clear_fp8_plans(&self) {
        unsafe {
            for (_, plan) in self.fp8_plans.borrow_mut().drain() {
                if let Some(p) = plan {
                    (self.layout_destroy)(p.a_desc);
                    (self.layout_destroy)(p.b_desc);
                    (self.layout_destroy)(p.cd_desc);
                }
            }
        }
    }

    /// Executes a pre-planned FP8 E4M3 GEMM with strict scale-attribute & matmul error checking
    /// (`#1457`). Never silently falls back on execution error (prevents `beta=1` double accumulation).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gemm_fp8_f32_checked(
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
        fault: Fp8FaultMode,
    ) -> Result<(), String> {
        let Some(fp8_desc) = self.fp8_op_desc else {
            return Err("gemm_fp8_f32_checked called without FP8 descriptor".into());
        };
        let key = (n_out, b, k_in);
        let plans = self.fp8_plans.borrow();
        let Some(plan) = plans.get(&key).and_then(|p| p.as_ref()) else {
            return Err(format!(
                "gemm_fp8_f32_checked missing pre-resolved plan for N={n_out} B={b} K={k_in}"
            ));
        };
        if fault == Fp8FaultMode::ScaleSetErr {
            return Err(format!(
                "cublasLtMatmulDescSetAttribute(FP8 scale) injected failure for N={n_out} B={b} K={k_in}"
            ));
        }
        unsafe {
            let a_sc_ptr = d_w_scale as *const c_void;
            let b_sc_ptr = d_x_scale as *const c_void;
            let st_a = (self.desc_set_attr)(
                fp8_desc,
                CUBLASLT_MATMUL_DESC_A_SCALE_POINTER_SSOT,
                (&a_sc_ptr as *const *const c_void).cast(),
                core::mem::size_of::<*const c_void>(),
            );
            if !mg_cublas_ok_1236_ir(st_a as u64) {
                return Err(format!(
                    "cublasLtMatmulDescSetAttribute(A_SCALE_POINTER) failed st={st_a} for N={n_out} B={b} K={k_in}"
                ));
            }
            let st_b = (self.desc_set_attr)(
                fp8_desc,
                CUBLASLT_MATMUL_DESC_B_SCALE_POINTER_SSOT,
                (&b_sc_ptr as *const *const c_void).cast(),
                core::mem::size_of::<*const c_void>(),
            );
            if !mg_cublas_ok_1236_ir(st_b as u64) {
                return Err(format!(
                    "cublasLtMatmulDescSetAttribute(B_SCALE_POINTER) failed st={st_b} for N={n_out} B={b} K={k_in}"
                ));
            }
            if fault == Fp8FaultMode::MatmulErr {
                return Err(format!(
                    "cublasLtMatmul(FP8) injected failure for N={n_out} B={b} K={k_in} beta={beta}"
                ));
            }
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
                return Err(format!(
                    "cublasLtMatmul(FP8) failed st={st} for N={n_out} B={b} K={k_in} beta={beta}"
                ));
            }
        }
        Ok(())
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
