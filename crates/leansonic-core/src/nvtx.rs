//! Zero-Overhead Opt-In NVTX v3 Instrumentation (`Issue #505` Pillar 1).
//!
//! - **Default (`#[cfg(not(feature = "nvtx"))]`)**: 100% compile-time erased (`0`-byte ZST
//!   `NvtxRangeGuard` with `needs_drop == false`, zero formatting, `0 ns` overhead, `0-ULP`).
//! - **Opt-In (`--features nvtx`, controlled at runtime via `LEANSONIC_NVTX=0|1`, default `1`)**:
//!   Implements the pure-Rust NVTX v3 dynamic injection protocol (`NVTX_INJECTION64_PATH` ->
//!   `InitializeInjectionNvtx2` used by `nsys profile --trace=cuda,nvtx` on CUDA 12/13 without
//!   requiring `libnvToolsExt.so` at link time) plus fallback `dlopen("libnvToolsExt.so.1")`,
//!   using zero-heap-allocation stack buffers (`[u8; 128]`) for per-layer & per-stage labels.

#[cfg(not(feature = "nvtx"))]
mod imp {
    /// Zero-sized, drop-free token when `nvtx` feature is disabled (`0 ns`).
    #[derive(Clone, Copy)]
    pub struct NvtxRangeGuard;

    #[inline(always)]
    pub const fn is_compiled_in() -> bool {
        false
    }

    #[inline(always)]
    pub const fn is_active() -> bool {
        false
    }

    #[inline(always)]
    pub const fn push_static(_label: &'static str) -> NvtxRangeGuard {
        NvtxRangeGuard
    }

    #[inline(always)]
    pub const fn recorded_push_count() -> u64 {
        0
    }
}

#[cfg(feature = "nvtx")]
mod imp {
    use core::ffi::{c_char, c_int, c_uint, c_void};
    use core::fmt::{self, Write};
    use core::sync::atomic::{AtomicPtr, AtomicU64, AtomicU8, Ordering};
    use std::ffi::CString;

    type RangePushAFn = unsafe extern "C" fn(*const c_char) -> c_int;
    type RangePopFn = unsafe extern "C" fn() -> c_int;
    type GetExportTableFn = unsafe extern "C" fn(u32) -> *const c_void;
    type InitInjectionFn = unsafe extern "C" fn(GetExportTableFn) -> c_int;

    const NVTX_ETID_CALLBACKS: u32 = crate::generated_spec::NVTX_ETID_CALLBACKS_1615_SSOT;
    const NVTX_ETID_VERSIONINFO: u32 = crate::generated_spec::NVTX_ETID_VERSIONINFO_1615_SSOT;
    const NVTX_CB_MODULE_CORE: c_int = crate::generated_spec::NVTX_CB_MODULE_CORE_1615_SSOT;
    const NVTX_CBID_CORE_RANGE_PUSH_A: usize =
        crate::generated_spec::NVTX_CBID_CORE_RANGE_PUSH_A_1615_SSOT;
    const NVTX_CBID_CORE_RANGE_POP: usize =
        crate::generated_spec::NVTX_CBID_CORE_RANGE_POP_1615_SSOT;
    const TABLE_SLOTS: usize = crate::generated_spec::NVTX_TABLE_SLOTS_1615_SSOT;

    #[cfg(unix)]
    extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    #[cfg(target_os = "linux")]
    const RTLD_LAZY_LOCAL: c_int = crate::generated_spec::NVTX_RTLD_LAZY_LOCAL_1615_SSOT;
    #[cfg(target_os = "macos")]
    const RTLD_LAZY_LOCAL: c_int = crate::generated_spec::NVTX_RTLD_LAZY_LOCAL_1615_SSOT;

    // Static function-pointer slots populated by `InitializeInjectionNvtx2` (`nsys`) or `libnvToolsExt`.
    static mut CORE_FNS: [*mut c_void; TABLE_SLOTS] = [core::ptr::null_mut(); TABLE_SLOTS];
    static mut DUMMY_FNS_2: [*mut c_void; TABLE_SLOTS] = [core::ptr::null_mut(); TABLE_SLOTS];
    static mut DUMMY_FNS_3: [*mut c_void; TABLE_SLOTS] = [core::ptr::null_mut(); TABLE_SLOTS];
    static mut DUMMY_FNS_4: [*mut c_void; TABLE_SLOTS] = [core::ptr::null_mut(); TABLE_SLOTS];
    static mut DUMMY_FNS_5: [*mut c_void; TABLE_SLOTS] = [core::ptr::null_mut(); TABLE_SLOTS];
    static mut DUMMY_FNS_6: [*mut c_void; TABLE_SLOTS] = [core::ptr::null_mut(); TABLE_SLOTS];

    static mut CORE_SLOTS: [*mut *mut c_void; TABLE_SLOTS] = [core::ptr::null_mut(); TABLE_SLOTS];
    static mut DUMMY_SLOTS_2: [*mut *mut c_void; TABLE_SLOTS] =
        [core::ptr::null_mut(); TABLE_SLOTS];
    static mut DUMMY_SLOTS_3: [*mut *mut c_void; TABLE_SLOTS] =
        [core::ptr::null_mut(); TABLE_SLOTS];
    static mut DUMMY_SLOTS_4: [*mut *mut c_void; TABLE_SLOTS] =
        [core::ptr::null_mut(); TABLE_SLOTS];
    static mut DUMMY_SLOTS_5: [*mut *mut c_void; TABLE_SLOTS] =
        [core::ptr::null_mut(); TABLE_SLOTS];
    static mut DUMMY_SLOTS_6: [*mut *mut c_void; TABLE_SLOTS] =
        [core::ptr::null_mut(); TABLE_SLOTS];

    #[repr(C)]
    struct NvtxExportTableCallbacks {
        struct_size: usize,
        get_module_function_table:
            unsafe extern "C" fn(c_int, *mut *mut *mut *mut c_void, *mut c_uint) -> c_int,
    }

    #[repr(C)]
    struct NvtxExportTableVersionInfo {
        struct_size: usize,
        version: u32,
        reserved0: u32,
        set_injection_nvtx_version: unsafe extern "C" fn(u32),
    }

    unsafe extern "C" fn noop_set_version(_ver: u32) {}

    unsafe extern "C" fn get_module_fn_table(
        module: c_int,
        out_table: *mut *mut *mut *mut c_void,
        out_size: *mut c_uint,
    ) -> c_int {
        let (ptr, len): (*mut *mut *mut c_void, c_uint) = match module {
            NVTX_CB_MODULE_CORE => ((&raw mut CORE_SLOTS).cast(), 16),
            2 => ((&raw mut DUMMY_SLOTS_2).cast(), 9),
            3 => ((&raw mut DUMMY_SLOTS_3).cast(), 13),
            4 => ((&raw mut DUMMY_SLOTS_4).cast(), 7),
            5 => ((&raw mut DUMMY_SLOTS_5).cast(), 16),
            6 => ((&raw mut DUMMY_SLOTS_6).cast(), 9),
            _ => return 0,
        };
        if !out_table.is_null() {
            *out_table = ptr;
        }
        if !out_size.is_null() {
            *out_size = len;
        }
        1
    }

    static CALLBACKS_ET: NvtxExportTableCallbacks = NvtxExportTableCallbacks {
        struct_size: core::mem::size_of::<NvtxExportTableCallbacks>(),
        get_module_function_table: get_module_fn_table,
    };

    static VERSION_ET: NvtxExportTableVersionInfo = NvtxExportTableVersionInfo {
        struct_size: core::mem::size_of::<NvtxExportTableVersionInfo>(),
        version: 3,
        reserved0: 0,
        set_injection_nvtx_version: noop_set_version,
    };

    unsafe extern "C" fn get_export_table(etid: u32) -> *const c_void {
        match etid {
            NVTX_ETID_CALLBACKS => (&raw const CALLBACKS_ET).cast(),
            NVTX_ETID_VERSIONINFO => (&raw const VERSION_ET).cast(),
            _ => core::ptr::null(),
        }
    }

    // 0 = uninit, 1 = initializing, 2 = disabled, 3 = enabled (local counter or profiler attached)
    static STATE: AtomicU8 = AtomicU8::new(0);
    static PUSH_FN: AtomicPtr<c_void> = AtomicPtr::new(core::ptr::null_mut());
    static POP_FN: AtomicPtr<c_void> = AtomicPtr::new(core::ptr::null_mut());
    static PUSH_COUNT: AtomicU64 = AtomicU64::new(0);

    unsafe fn wire_slot_tables() {
        for i in 0..TABLE_SLOTS {
            CORE_SLOTS[i] = &raw mut CORE_FNS[i];
            DUMMY_SLOTS_2[i] = &raw mut DUMMY_FNS_2[i];
            DUMMY_SLOTS_3[i] = &raw mut DUMMY_FNS_3[i];
            DUMMY_SLOTS_4[i] = &raw mut DUMMY_FNS_4[i];
            DUMMY_SLOTS_5[i] = &raw mut DUMMY_FNS_5[i];
            DUMMY_SLOTS_6[i] = &raw mut DUMMY_FNS_6[i];
        }
    }

    #[cold]
    fn init_slow() -> u8 {
        if STATE
            .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            while STATE.load(Ordering::Acquire) == 1 {
                core::hint::spin_loop();
            }
            return STATE.load(Ordering::Acquire);
        }

        let enabled_by_env = std::env::var("LEANSONIC_NVTX")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false") && !v.eq_ignore_ascii_case("off"))
            .unwrap_or(true);

        if !enabled_by_env {
            STATE.store(2, Ordering::Release);
            return 2;
        }

        #[cfg(unix)]
        unsafe {
            wire_slot_tables();

            // 1. Primary CUDA 12/13 NVTX v3 injection (`nsys profile --trace=cuda,nvtx`)
            if let Ok(inj_path) = std::env::var("NVTX_INJECTION64_PATH") {
                if let Ok(c_path) = CString::new(inj_path) {
                    let handle = dlopen(c_path.as_ptr(), RTLD_LAZY_LOCAL);
                    if !handle.is_null() {
                        let init_ptr = dlsym(handle, c"InitializeInjectionNvtx2".as_ptr());
                        if !init_ptr.is_null() {
                            let init_fn: InitInjectionFn = core::mem::transmute(init_ptr);
                            if init_fn(get_export_table) != 0 {
                                let push = CORE_FNS[NVTX_CBID_CORE_RANGE_PUSH_A];
                                let pop = CORE_FNS[NVTX_CBID_CORE_RANGE_POP];
                                if !push.is_null() && !pop.is_null() {
                                    PUSH_FN.store(push, Ordering::Release);
                                    POP_FN.store(pop, Ordering::Release);
                                }
                            }
                        }
                    }
                }
            }

            // 2. Fallback to legacy `libnvToolsExt.so` if no NVTX3 injection library attached
            if PUSH_FN.load(Ordering::Acquire).is_null() {
                for cand in [
                    c"libnvToolsExt.so.1",
                    c"libnvToolsExt.so",
                    c"/usr/local/cuda/lib64/libnvToolsExt.so.1",
                ] {
                    let h = dlopen(cand.as_ptr(), RTLD_LAZY_LOCAL);
                    if !h.is_null() {
                        let push = dlsym(h, c"nvtxRangePushA".as_ptr());
                        let pop = dlsym(h, c"nvtxRangePop".as_ptr());
                        if !push.is_null() && !pop.is_null() {
                            PUSH_FN.store(push, Ordering::Release);
                            POP_FN.store(pop, Ordering::Release);
                            break;
                        }
                    }
                }
            }
        }

        STATE.store(3, Ordering::Release);
        3
    }

    #[inline(always)]
    pub const fn is_compiled_in() -> bool {
        true
    }

    #[inline(always)]
    pub fn is_active() -> bool {
        let s = STATE.load(Ordering::Relaxed);
        if s == 3 {
            true
        } else if s == 2 {
            false
        } else {
            init_slow() == 3
        }
    }

    struct StackBuf {
        buf: [u8; 128],
        len: usize,
    }

    impl StackBuf {
        #[inline(always)]
        const fn new() -> Self {
            Self {
                buf: [0u8; 128],
                len: 0,
            }
        }

        #[inline(always)]
        fn as_c_ptr(&mut self) -> *const c_char {
            let term = self.len.min(127);
            self.buf[term] = 0;
            self.buf.as_ptr().cast()
        }
    }

    impl Write for StackBuf {
        #[inline]
        fn write_str(&mut self, s: &str) -> fmt::Result {
            for &b in s.as_bytes() {
                if self.len >= 127 {
                    break;
                }
                self.buf[self.len] = if b == 0 { b'_' } else { b };
                self.len += 1;
            }
            Ok(())
        }
    }

    pub struct NvtxRangeGuard {
        popped: bool,
    }

    impl Drop for NvtxRangeGuard {
        #[inline]
        fn drop(&mut self) {
            if !self.popped {
                pop_raw();
            }
        }
    }

    #[inline]
    fn push_c_ptr(c_ptr: *const c_char) -> NvtxRangeGuard {
        PUSH_COUNT.fetch_add(1, Ordering::Relaxed);
        let p = PUSH_FN.load(Ordering::Relaxed);
        if !p.is_null() {
            unsafe {
                let f: RangePushAFn = core::mem::transmute(p);
                let _ = f(c_ptr);
            }
        }
        NvtxRangeGuard { popped: false }
    }

    #[inline]
    fn pop_raw() {
        let p = POP_FN.load(Ordering::Relaxed);
        if !p.is_null() {
            unsafe {
                let f: RangePopFn = core::mem::transmute(p);
                let _ = f();
            }
        }
    }

    #[inline]
    pub fn push_static(label: &'static str) -> NvtxRangeGuard {
        if !is_active() {
            return NvtxRangeGuard { popped: true };
        }
        let mut sb = StackBuf::new();
        let _ = sb.write_str(label);
        push_c_ptr(sb.as_c_ptr())
    }

    #[inline]
    pub fn push_fmt(args: fmt::Arguments<'_>) -> NvtxRangeGuard {
        if !is_active() {
            return NvtxRangeGuard { popped: true };
        }
        let mut sb = StackBuf::new();
        let _ = sb.write_fmt(args);
        push_c_ptr(sb.as_c_ptr())
    }

    #[inline]
    pub fn recorded_push_count() -> u64 {
        PUSH_COUNT.load(Ordering::Relaxed)
    }
}

pub use imp::*;

/// Zero-overhead scoped NVTX range macro.
///
/// - When compiled **without** `--features nvtx`, expands to a `0`-byte ZST (`NvtxRangeGuard`)
///   without evaluating format arguments (`0 ns`, `0` heap allocations, `0-ULP`).
/// - When compiled **with** `--features nvtx` (and `LEANSONIC_NVTX != 0`), formats onto a
///   `128`-byte stack buffer and pushes/pops an NVTX v3 range visible in `nsys profile`.
#[macro_export]
macro_rules! nvtx_range {
    ($lit:literal) => {{
        #[cfg(feature = "nvtx")]
        {
            $crate::nvtx::push_static($lit)
        }
        #[cfg(not(feature = "nvtx"))]
        {
            $crate::nvtx::NvtxRangeGuard
        }
    }};
    ($($arg:tt)+) => {{
        #[cfg(feature = "nvtx")]
        {
            $crate::nvtx::push_fmt(core::format_args!($($arg)+))
        }
        #[cfg(not(feature = "nvtx"))]
        {
            if false {
                let _ = core::format_args!($($arg)+);
            }
            $crate::nvtx::NvtxRangeGuard
        }
    }};
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nvtx_guard_zero_overhead_invariants() {
        #[cfg(not(feature = "nvtx"))]
        {
            assert!(!is_compiled_in());
            assert!(!is_active());
            assert_eq!(core::mem::size_of::<NvtxRangeGuard>(), 0);
            assert!(!core::mem::needs_drop::<NvtxRangeGuard>());
            let _g1 = crate::nvtx_range!("GlueStage::SpecVerify");
            let layer_idx = 17usize;
            let _g2 = crate::nvtx_range!("Qwen4::Decode::L{:02}::GDN", layer_idx);
            assert_eq!(recorded_push_count(), 0);
        }
        #[cfg(feature = "nvtx")]
        {
            assert!(is_compiled_in());
            let before = recorded_push_count();
            {
                let _g1 = crate::nvtx_range!("GlueStage::SpecVerify");
                let _g2 = crate::nvtx_range!("Qwen4::Decode::L{:02}::GDN", 3usize);
            }
            if is_active() {
                assert!(recorded_push_count() >= before + 2);
            }
        }
    }
}
