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
struct SharedInputScratchState {
    fmt: u64,
    src_ptr: CUdeviceptr,
    elems: usize,
    relu2: bool,
    gen: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct RecMlpWeightKey {
    w_i8_ptr: CUdeviceptr,
    w_scale_ptr: CUdeviceptr,
    n_out: usize,
    k_in: usize,
}

struct RecMlpFp8Pool {
    e4m3_pool: DeviceBuf,
    scale_pool: DeviceBuf,
    slots: HashMap<RecMlpWeightKey, (CUdeviceptr, CUdeviceptr)>,
}

/// Per-engine mutable state for `#1457` typed shared-input scratch & `#1458` recurrent MLP E4M3 cache.
pub(super) struct Dory2PrefillState {
    x_scratch: Cell<SharedInputScratchState>,
    x_gen: Cell<u64>,
    cur_prefill_total_tokens: Cell<usize>,
    use_fp8_mlp_cache: Cell<bool>,
    vram_budget_override: Cell<Option<usize>>,
    fp8_fault_mode: Cell<Fp8FaultMode>,
    stats: Cell<Dory2PrefillStats>,
    rec_mlp_pool: RefCell<Option<RecMlpFp8Pool>>,
}

impl Dory2PrefillState {
    pub(super) fn new(use_fp8_mlp_cache: bool) -> Self {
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
    pub(super) fn invalidate_x_scratch(&self) {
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
    pub(super) fn set_total_tokens(&self, n: usize) {
        self.cur_prefill_total_tokens.set(n);
    }

    pub(super) fn clear_mlp_cache(&self) {
        *self.rec_mlp_pool.borrow_mut() = None;
    }

    pub(super) fn mlp_cache_bytes(&self) -> usize {
        self.rec_mlp_pool
            .borrow()
            .as_ref()
            .map_or(0, |p| p.e4m3_pool.byte_len + p.scale_pool.byte_len)
    }

    pub(super) fn mlp_cache_entries(&self) -> usize {
        self.rec_mlp_pool
            .borrow()
            .as_ref()
            .map_or(0, |p| p.slots.len())
    }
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

    /// Pre-checks whether a valid cuBLASLt FP8 E4M3 heuristic plan exists for `(n_out, b, k_in)`
    /// BEFORE any `X` or `W` conversion (`#1457`). Caches `None` ONLY for permanent unsupported
    /// statuses (`INVALID_VALUE` / `NOT_SUPPORTED` / zero returned algos / workspace exceeded);
    /// transient runtime errors return `Err(...)` without poisoning the cache.
    pub(super) fn has_fp8_plan(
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

    pub(super) fn clear_fp8_plans(&self) {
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
    pub(super) fn gemm_fp8_f32_checked(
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

impl super::Dory2GpuEngine {
    pub fn use_fp8_prefill(&self) -> bool {
        self.use_fp8_prefill
    }

    pub fn set_use_fp8_mlp_cache(&mut self, enable: bool) {
        self.prefill_state.use_fp8_mlp_cache.set(enable);
        if !enable {
            self.prefill_state.clear_mlp_cache();
        }
    }

    pub fn clear_fp8_mlp_cache(&self) {
        self.prefill_state.clear_mlp_cache();
    }

    pub fn rec_mlp_fp8_cache_bytes(&self) -> usize {
        self.prefill_state.mlp_cache_bytes()
    }

    pub fn rec_mlp_fp8_cache_entries(&self) -> usize {
        self.prefill_state.mlp_cache_entries()
    }

    pub fn set_fp8_mlp_vram_budget_override(&self, budget: Option<usize>) {
        self.prefill_state.vram_budget_override.set(budget);
    }

    pub fn set_fp8_fault_mode(&self, mode: Fp8FaultMode) {
        self.prefill_state.fp8_fault_mode.set(mode);
        if let Some(ref lt) = self.cublaslt {
            lt.clear_fp8_plans();
        }
    }

    pub fn reset_prefill_stats(&self) {
        self.prefill_state.stats.set(Dory2PrefillStats::default());
    }

    pub fn prefill_stats(&self) -> Dory2PrefillStats {
        self.prefill_state.stats.get()
    }

    pub fn poison_x_scratch_bytes(&self, byte_val: u8) -> Result<(), String> {
        let word = u32::from_ne_bytes([byte_val; 4]);
        let words = self.x_bf16_scratch.byte_len / 4;
        unsafe {
            crate::cuda_ffi::check_cu(
                (self.ctx.api.cuMemsetD32Async)(
                    self.x_bf16_scratch.ptr,
                    word,
                    words,
                    self.ctx.compute_stream,
                ),
                "poison_x_scratch_bytes",
            )
        }
    }

    fn ensure_x_scratch_format(
        &self,
        src_ptr: CUdeviceptr,
        elems: usize,
        relu2_mode: bool,
        req_fmt: u64,
    ) -> Result<(), String> {
        let cur = self.prefill_state.x_scratch.get();
        let cur_gen = self.prefill_state.x_gen.get();
        if dory2_shared_input_cache_hit_1457_ir(
            cur.fmt,
            req_fmt,
            cur.src_ptr,
            src_ptr,
            cur.elems as u64,
            elems as u64,
            cur.relu2,
            relu2_mode,
            cur.gen,
            cur_gen,
        ) {
            return Ok(());
        }
        let mut st = self.prefill_state.stats.get();
        if req_fmt == DORY2_SCRATCH_FMT_FP8_1457_SSOT {
            self.convert_f32_to_fp8_scratch(src_ptr, elems, relu2_mode)?;
            st.fp8_x_convs += 1;
        } else if relu2_mode {
            self.convert_relu2_to_bf16_scratch(src_ptr, elems)?;
            st.bf16_x_convs += 1;
        } else {
            self.convert_f32_to_bf16_scratch(src_ptr, elems)?;
            st.bf16_x_convs += 1;
        }
        self.prefill_state.stats.set(st);
        self.prefill_state.x_scratch.set(SharedInputScratchState {
            fmt: req_fmt,
            src_ptr,
            elems,
            relu2: relu2_mode,
            gen: cur_gen,
        });
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_dequant_q8_to_fp8(
        &self,
        w_i8_ptr: CUdeviceptr,
        w_scale_f16_ptr: CUdeviceptr,
        dst_fp8_ptr: CUdeviceptr,
        dst_scale_ptr: CUdeviceptr,
        n_out: usize,
        k_in: usize,
        amax: f32,
    ) -> Result<(), String> {
        let octets = (n_out * k_in) >> 3;
        let ws = (amax / 448.0_f32).max(1e-12_f32);
        let inv_ws = 1.0_f32 / ws;
        let mut pwi = w_i8_ptr;
        let mut pws = w_scale_f16_ptr;
        let mut pwf = dst_fp8_ptr;
        let mut pdws = dst_scale_ptr;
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
                self.ctx.compute_stream,
            )?;
        }
        let mut st = self.prefill_state.stats.get();
        st.fp8_w_convs += 1;
        self.prefill_state.stats.set(st);
        Ok(())
    }

    fn resolve_fp8_weight_ptrs(
        &self,
        w_i8_ptr: CUdeviceptr,
        w_scale_f16_ptr: CUdeviceptr,
        n_out: usize,
        k_in: usize,
        amax: f32,
        allow_rec_mlp_cache: bool,
    ) -> Result<(CUdeviceptr, CUdeviceptr), String> {
        let mat_bytes = n_out * k_in;
        if allow_rec_mlp_cache && mat_bytes == DORY2_REC_MLP_MATRIX_BYTES_1458_SSOT {
            let key = RecMlpWeightKey {
                w_i8_ptr,
                w_scale_ptr: w_scale_f16_ptr,
                n_out,
                k_in,
            };
            {
                let pool_ref = self.prefill_state.rec_mlp_pool.borrow();
                if let Some(pool) = pool_ref.as_ref() {
                    if let Some(&(wp, sp)) = pool.slots.get(&key) {
                        let mut st = self.prefill_state.stats.get();
                        st.fp8_w_cache_hits += 1;
                        self.prefill_state.stats.set(st);
                        return Ok((wp, sp));
                    }
                }
            }
            let free_vram = self
                .prefill_state
                .vram_budget_override
                .get()
                .unwrap_or_else(|| self.ctx.mem_info().map_or(0, |(free, _)| free));
            let needed = if self.prefill_state.rec_mlp_pool.borrow().is_some() {
                0
            } else {
                DORY2_REC_MLP_TOTAL_E4M3_BYTES_1458_SSOT + DORY2_REC_MLP_SCALE_POOL_BYTES_1458_SSOT
            };
            let total_toks = self.prefill_state.cur_prefill_total_tokens.get();
            if dory2_rec_mlp_fp8_cache_admit_1458_ir(
                self.prefill_state.use_fp8_mlp_cache.get(),
                self.use_fp8_prefill,
                !self.is_bf16_weights,
                self.num_loops as u64,
                total_toks as u64,
                self.effective_prefill_chunk as u64,
                free_vram as u64,
                needed as u64,
            ) {
                let mut pool_opt = self.prefill_state.rec_mlp_pool.borrow_mut();
                if pool_opt.is_none() {
                    let e4m3_pool = DeviceBuf::alloc_zeroed(
                        &self.ctx,
                        DORY2_REC_MLP_TOTAL_E4M3_BYTES_1458_SSOT,
                    )?;
                    let scale_pool = DeviceBuf::alloc_zeroed(
                        &self.ctx,
                        DORY2_REC_MLP_SCALE_POOL_BYTES_1458_SSOT,
                    )?;
                    *pool_opt = Some(RecMlpFp8Pool {
                        e4m3_pool,
                        scale_pool,
                        slots: HashMap::with_capacity(DORY2_REC_MLP_MATRIX_COUNT_1458_SSOT),
                    });
                }
                if let Some(pool) = pool_opt.as_mut() {
                    let idx = pool.slots.len();
                    if idx < DORY2_REC_MLP_MATRIX_COUNT_1458_SSOT {
                        let wp = pool.e4m3_pool.ptr
                            + (idx * DORY2_REC_MLP_MATRIX_BYTES_1458_SSOT) as u64;
                        let sp = pool.scale_pool.ptr + (idx * 4) as u64;
                        self.launch_dequant_q8_to_fp8(
                            w_i8_ptr,
                            w_scale_f16_ptr,
                            wp,
                            sp,
                            n_out,
                            k_in,
                            amax,
                        )?;
                        pool.slots.insert(key, (wp, sp));
                        return Ok((wp, sp));
                    }
                }
            }
        }
        let d_w_scale = self.fp8_scales.ptr + 8;
        self.launch_dequant_q8_to_fp8(
            w_i8_ptr,
            w_scale_f16_ptr,
            self.w_bf16_scratch.ptr,
            d_w_scale,
            n_out,
            k_in,
            amax,
        )?;
        Ok((self.w_bf16_scratch.ptr, d_w_scale))
    }

    /// `#1452` / `#1457` / `#1458` / `#1459`: Blackwell `cuBLASLt` BF16 (default) & opt-in FP8
    /// Prefill GEMM (`B >= 128`). Pre-resolves FP8 plan BEFORE any X or W conversion, guarantees
    /// typed shared-input scratch coherence, and checks all scale/matmul statuses fail-closed.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_run_linear_cublaslt_bf16(
        &self,
        lin: &super::Dory2Linear,
        x_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        out_gate_ptr: CUdeviceptr,
        b: usize,
        accum_mode: i32,
        shared_input: bool,
        relu2_input: bool,
        allow_rec_mlp_cache: bool,
    ) -> Result<bool, String> {
        if b < 128 {
            return Ok(false);
        }
        let Some(ref lt) = self.cublaslt else {
            return Ok(false);
        };
        let stream = self.ctx.compute_stream;
        let max_w_elems = super::DORY2_FFN * super::DORY2_D;
        let fault = self.prefill_state.fp8_fault_mode.get();

        // 1. Pre-plan FP8 E4M3 path (`#1457`) BEFORE converting X or W!
        if let super::Dory2Linear::Q8Split {
            w_i8,
            w_scale_f16,
            n_out,
            k_in,
            amax,
        } = lin
        {
            if dory2_fp8_shape_eligible_1457_ir(
                self.use_fp8_prefill,
                b as u64,
                *n_out as u64,
                *k_in as u64,
                max_w_elems as u64,
                DORY2_FP8_MIN_DIM_1452_SSOT as u64,
                shared_input,
            ) {
                if lt.has_fp8_plan(*n_out, b, *k_in, fault)? {
                    let d_x_scale = self.fp8_scales.ptr + 4;
                    if shared_input || relu2_input {
                        self.ensure_x_scratch_format(
                            x_ptr,
                            b * *k_in,
                            relu2_input,
                            DORY2_SCRATCH_FMT_FP8_1457_SSOT,
                        )?;
                    } else {
                        self.prefill_state.invalidate_x_scratch();
                        self.ensure_x_scratch_format(
                            x_ptr,
                            b * *k_in,
                            false,
                            DORY2_SCRATCH_FMT_FP8_1457_SSOT,
                        )?;
                    }
                    let (w_fp8_ptr, d_w_scale) = self.resolve_fp8_weight_ptrs(
                        w_i8.ptr,
                        w_scale_f16.ptr,
                        *n_out,
                        *k_in,
                        *amax,
                        allow_rec_mlp_cache,
                    )?;
                    let (dst_ptr, beta) = match accum_mode {
                        0 => (out_ptr, 0.0_f32),
                        1 => (out_ptr, 1.0_f32),
                        2 => (self.u_buf.ptr, 0.0_f32),
                        _ => (out_ptr, 0.0_f32),
                    };
                    lt.gemm_fp8_f32_checked(
                        w_fp8_ptr,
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
                        fault,
                    )?;
                    if accum_mode == 2 || accum_mode == 3 {
                        self.launch_gated_accum(
                            out_ptr,
                            dst_ptr,
                            out_gate_ptr,
                            b,
                            *n_out,
                            accum_mode,
                        )?;
                    }
                    return Ok(true);
                } else {
                    let mut st = self.prefill_state.stats.get();
                    st.fp8_plan_fallbacks += 1;
                    self.prefill_state.stats.set(st);
                }
            }
        }

        // 2. Default BF16 Tensor Core path (also exact fallback when FP8 plan is absent).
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
                let mut st = self.prefill_state.stats.get();
                st.bf16_w_convs += 1;
                self.prefill_state.stats.set(st);
                (self.w_bf16_scratch.ptr, *n_out, *k_in)
            }
            super::Dory2Linear::Bf16 {
                w_bf16,
                n_out,
                k_in,
            } if (*n_out * *k_in) <= max_w_elems => (w_bf16.ptr, *n_out, *k_in),
            _ => return Ok(false),
        };
        if shared_input || relu2_input {
            self.ensure_x_scratch_format(
                x_ptr,
                b * k_in,
                relu2_input,
                DORY2_SCRATCH_FMT_BF16_1457_SSOT,
            )?;
        } else {
            self.prefill_state.invalidate_x_scratch();
            self.ensure_x_scratch_format(x_ptr, b * k_in, false, DORY2_SCRATCH_FMT_BF16_1457_SSOT)?;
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
            self.launch_gated_accum(out_ptr, dst_ptr, out_gate_ptr, b, n_out, accum_mode)?;
        }
        Ok(true)
    }

    fn launch_gated_accum(
        &self,
        out_ptr: CUdeviceptr,
        dst_ptr: CUdeviceptr,
        out_gate_ptr: CUdeviceptr,
        b: usize,
        n_out: usize,
        accum_mode: i32,
    ) -> Result<(), String> {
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
                self.ctx.compute_stream,
            )
        }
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
        let (tok, _) = self.prefill_tail_tokens_with_row6_save_1496(
            tail_tokens,
            start_offset,
            sync_draft_bank,
            None,
        )?;
        Ok(tok)
    }

    /// Issue `#1496` + `#1497`: Tail prefill with optional same-stream GPU Row-6 checkpoint save
    /// at chunk boundary `row6_save_at_abs_pos` (`+0 B` VRAM) and state-only early-stop at Layer 50
    /// GDP for non-final target chunks & all draft chunks.
    pub(super) fn prefill_tail_tokens_with_row6_save_1496(
        &mut self,
        tail_tokens: &[u32],
        start_offset: usize,
        sync_draft_bank: bool,
        row6_save_at_abs_pos: Option<usize>,
    ) -> Result<(u32, bool), String> {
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
        self.prefill_state.set_total_tokens(tail_tokens.len());
        let mut row6_saved_ok = false;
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
            self.run_recurrent_and_output_dev_ex(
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
                !is_last,
            )?;
            self.batch_c.prefill_target_layer_calls += (14 + self.num_loops * 24 + 14) as u64;
            if sync_draft_bank
                && crate::generated_low_ir::dory2_loop_draft_enabled_1423_ir(
                    self.num_loops as u64,
                    self.draft_loops as u64,
                    true,
                )
            {
                self.run_recurrent_and_output_dev_ex(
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
                    true,
                )?;
                self.batch_c.prefill_draft_layer_calls += (self.draft_loops * 24 + 14) as u64;
            }
            if row6_save_at_abs_pos == Some(abs_pos + chunk) {
                if self.live_kv.take_inject_row6_save_error_1496() {
                    row6_saved_ok = false;
                } else {
                    self.save_all_active_slots(
                        self.num_loops,
                        crate::generated_spec::DORY2_LONG_FORK_ROW_IDX_1496_SSOT,
                    )?;
                    row6_saved_ok = true;
                }
            }
            offset += chunk;
        }
        self.prefill_state.set_total_tokens(0);
        self.pos = start_offset + tail_tokens.len();
        self.logits_valid = true;
        Ok((self.argmax_logits_rows(1)?[0], row6_saved_ok))
    }

    /// Prefill prompt tokens into Target (and Draft 1-loop bank if `sync_draft_bank` is true)
    /// and return the greedy first generated token.
    pub fn prefill_tokens(&mut self, tokens: &[u32], sync_draft_bank: bool) -> Result<u32, String> {
        let (tok, _) = self.prefill_tokens_with_row6_save_1496(tokens, sync_draft_bank, None)?;
        Ok(tok)
    }

    /// Issue `#1496`: Full cold prefill with optional same-stream Row-6 chunk-boundary save.
    pub(super) fn prefill_tokens_with_row6_save_1496(
        &mut self,
        tokens: &[u32],
        sync_draft_bank: bool,
        row6_save_at_abs_pos: Option<usize>,
    ) -> Result<(u32, bool), String> {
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
        self.prefill_tail_tokens_with_row6_save_1496(
            tokens,
            0,
            sync_draft_bank,
            row6_save_at_abs_pos,
        )
    }
}
