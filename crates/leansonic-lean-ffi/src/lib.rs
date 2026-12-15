//! LeanSonic v3.0.0 Layer 1 — Static C-FFI Bridge to Lean 4.36.0 Verified Planners.
//!
//! - Default build (no features): delegates to Layer 2 (`leansonic_core::generated_low_ir`)
//!   with zero Lean toolchain requirement.
//! - `--features lean-ffi`: statically links `LeanSonic.Export.PlanFfi` and Lean 4.36.0's
//!   runtime archives (`libInit.a`, `libleanrt.a`, `libcadical.a`, `libgmp.a`, `libuv.a`,
//!   plus bundled `libc++.a` + `libc++abi.a` on Linux x86_64) with zero shared Lean libraries.

#[cfg(feature = "lean-ffi")]
use std::sync::OnceLock;

#[cfg(feature = "lean-ffi")]
extern "C" {
    fn leansonic_v3_ffi_init() -> i32;
    fn leansonic_v3_memory_plan_fits(
        free_vram: u64,
        free_ram: u64,
        vram_needed: u64,
        host_needed: u64,
        vram_reserve: u64,
        host_reserve: u64,
        is_unified: u8,
    ) -> u8;
    fn leansonic_v3_sm120_carveout_kib(total_smem_bytes: u64) -> u64;
    fn leansonic_v3_check_rtx_pro_5000_kernel(
        threads_per_cta: u64,
        raw_regs: u64,
        user_smem: u64,
        align_pad: u64,
        ctas_per_sm: u64,
        cluster_ctas: u64,
        min_l1_kib: u64,
    ) -> u8;
    fn leansonic_v3_plan_q4_gemv_2560_packed(rows: u64, has_r2: u8) -> u64;
}

/// Initialize the statically-linked Lean 4.36.0 runtime once (no-op when `lean-ffi` is disabled).
pub fn init_lean_runtime() -> Result<(), &'static str> {
    #[cfg(feature = "lean-ffi")]
    {
        static INIT: OnceLock<i32> = OnceLock::new();
        let rc = *INIT.get_or_init(|| unsafe { leansonic_v3_ffi_init() });
        if rc == 0 {
            Ok(())
        } else {
            Err("leansonic_v3_ffi_init failed")
        }
    }
    #[cfg(not(feature = "lean-ffi"))]
    {
        Ok(())
    }
}

pub fn memory_plan_fits_layer1(
    free_vram: u64,
    free_ram: u64,
    vram_needed: u64,
    host_needed: u64,
    vram_reserve: u64,
    host_reserve: u64,
    is_unified: bool,
) -> bool {
    #[cfg(feature = "lean-ffi")]
    {
        init_lean_runtime().expect("Lean 4 runtime init");
        unsafe {
            leansonic_v3_memory_plan_fits(
                free_vram,
                free_ram,
                vram_needed,
                host_needed,
                vram_reserve,
                host_reserve,
                is_unified as u8,
            ) != 0
        }
    }
    #[cfg(not(feature = "lean-ffi"))]
    {
        leansonic_core::generated_low_ir::memory_plan_fits_ir(
            free_vram,
            free_ram,
            vram_needed,
            host_needed,
            vram_reserve,
            host_reserve,
            is_unified,
        )
    }
}

pub fn sm120_carveout_kib_layer1(total_smem_bytes: u64) -> u64 {
    #[cfg(feature = "lean-ffi")]
    {
        init_lean_runtime().expect("Lean 4 runtime init");
        unsafe { leansonic_v3_sm120_carveout_kib(total_smem_bytes) }
    }
    #[cfg(not(feature = "lean-ffi"))]
    {
        leansonic_core::generated_low_ir::sm120_carveout_kib_ir(total_smem_bytes)
    }
}

pub fn check_rtx_pro_5000_kernel_layer1(
    threads_per_cta: u64,
    raw_regs: u64,
    user_smem: u64,
    align_pad: u64,
    ctas_per_sm: u64,
    cluster_ctas: u64,
    min_l1_kib: u64,
) -> bool {
    #[cfg(feature = "lean-ffi")]
    {
        init_lean_runtime().expect("Lean 4 runtime init");
        unsafe {
            leansonic_v3_check_rtx_pro_5000_kernel(
                threads_per_cta,
                raw_regs,
                user_smem,
                align_pad,
                ctas_per_sm,
                cluster_ctas,
                min_l1_kib,
            ) != 0
        }
    }
    #[cfg(not(feature = "lean-ffi"))]
    {
        leansonic_core::generated_low_ir::check_rtx_pro_5000_kernel_ir(
            threads_per_cta,
            raw_regs,
            user_smem,
            align_pad,
            ctas_per_sm,
            cluster_ctas,
            min_l1_kib,
        )
    }
}

pub fn plan_q4_gemv_2560_packed_layer1(rows: u64, has_r2: bool) -> u64 {
    #[cfg(feature = "lean-ffi")]
    {
        init_lean_runtime().expect("Lean 4 runtime init");
        unsafe { leansonic_v3_plan_q4_gemv_2560_packed(rows, has_r2 as u8) }
    }
    #[cfg(not(feature = "lean-ffi"))]
    {
        leansonic_core::generated_low_ir::plan_q4_gemv_2560_packed_ir(rows, has_r2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use leansonic_core::generated_low_ir::{
        check_rtx_pro_5000_kernel_ir, memory_plan_fits_ir, plan_q4_gemv_2560_packed_ir,
        sm120_carveout_kib_ir,
    };

    #[test]
    fn layer1_matches_layer2_across_all_4_v3_functions() {
        init_lean_runtime().expect("init ok");

        // 1. memory_plan_fits (overflow & boundary sweep)
        let vals = [0u64, 1, 2, 1 << 32, 1 << 63, u64::MAX - 1, u64::MAX];
        for &fv in &vals {
            for &fr in &vals {
                for &vn in &[0u64, 1, u64::MAX - 1, u64::MAX] {
                    for &hn in &[0u64, 1, u64::MAX] {
                        for &uni in &[false, true] {
                            let l1 = memory_plan_fits_layer1(fv, fr, vn, hn, 512, 512, uni);
                            let l2 = memory_plan_fits_ir(fv, fr, vn, hn, 512, 512, uni);
                            assert_eq!(l1, l2);
                        }
                    }
                }
            }
        }

        // 2. sm120_carveout_kib
        for &b in &[
            0u64,
            1,
            8192,
            8193,
            16384,
            32768,
            65536,
            65537,
            102400,
            102401,
            u64::MAX,
        ] {
            assert_eq!(sm120_carveout_kib_layer1(b), sm120_carveout_kib_ir(b));
        }

        // 3. check_rtx_pro_5000_kernel (24 allowed, 25/32 rejected, r2 vs r1 carveout cliff)
        for &c in &[0u64, 1, 5, 6, 24, 25, 32, 33] {
            for &t in &[0u64, 32, 256, 1024, 1056] {
                for &l1_req in &[0u64, 28, 64] {
                    let a = check_rtx_pro_5000_kernel_layer1(t, 48, 11520, 0, c, 1, l1_req);
                    let b = check_rtx_pro_5000_kernel_ir(t, 48, 11520, 0, c, 1, l1_req);
                    assert_eq!(a, b);
                }
            }
        }
        assert!(check_rtx_pro_5000_kernel_layer1(32, 8, 0, 0, 24, 1, 0));
        assert!(!check_rtx_pro_5000_kernel_layer1(32, 8, 0, 0, 25, 1, 0));
        assert!(check_rtx_pro_5000_kernel_layer1(
            256, 48, 11520, 0, 5, 1, 64
        ));
        assert!(!check_rtx_pro_5000_kernel_layer1(
            256, 38, 11520, 0, 6, 1, 64
        ));

        // 4. plan_q4_gemv_2560_packed
        for &rows in &[
            0u64,
            1,
            8,
            16,
            53,
            16480,
            524280,
            524281,
            1048560,
            1048561,
            u64::MAX,
        ] {
            for &r2 in &[false, true] {
                assert_eq!(
                    plan_q4_gemv_2560_packed_layer1(rows, r2),
                    plan_q4_gemv_2560_packed_ir(rows, r2)
                );
            }
        }
    }
}
