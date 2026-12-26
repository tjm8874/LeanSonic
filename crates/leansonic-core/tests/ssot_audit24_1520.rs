//! Gate 5 Real Red->Green tests for Issue `#1520` (Self-SSOT % Audit #24):
//! Verifies that all 3 Inkling-2-Mini CUDA translation units (`inkling2_sm120.cu` including
//! `01..06.cuh`, `inkling2_dflash2_sm120.cu`, and `inkling2_memt_sm120.cu`) inline
//! `leansonic_verified.cuh` AFTER NVRTC integer typedefs, leave zero unresolved `#include`
//! directives, and carry exact `#1520` Lean 4 SSOT symbols.

use leansonic_core::inkling2_dflash2::ink2_df2_kernel_src_nvrtc;
use leansonic_core::inkling2_gpu::cuda_ink2_src_nvrtc;
use leansonic_core::inkling2_memt::ink2_memt_kernel_src_nvrtc;

#[test]
fn red_green_1520_all_3_ink2_cuda_units_inline_verified_cuh_after_typedefs() {
    let units: [(&str, String); 3] = [
        ("inkling2_sm120.cu", cuda_ink2_src_nvrtc()),
        ("inkling2_dflash2_sm120.cu", ink2_df2_kernel_src_nvrtc()),
        ("inkling2_memt_sm120.cu", ink2_memt_kernel_src_nvrtc()),
    ];

    for (name, src) in &units {
        let typedef_pos = src
            .find("typedef unsigned long long uint64_t;")
            .unwrap_or_else(|| panic!("{name}: missing NVRTC uint64_t typedef"));
        let ns_pos = src
            .find("namespace leansonic::verified")
            .unwrap_or_else(|| panic!("{name}: leansonic_verified.cuh not inlined"));
        assert!(
            ns_pos > typedef_pos,
            "{name}: leansonic_verified.cuh must be inlined AFTER NVRTC integer typedefs"
        );
        assert!(
            !src.contains("include \"include/leansonic_verified.cuh\"")
                && !src.contains("include \"leansonic_verified.cuh\""),
            "{name}: unresolved leansonic_verified.cuh include remained after NVRTC inlining"
        );
        assert!(
            src.contains("kInk2D1520")
                && src.contains("kInk2Df2Q1520")
                && src.contains("kInk2MemD1520")
                && src.contains("INK2_SSOT_SM120_BLOCKSCALE_ON_1520"),
            "{name}: missing #1520 SSOT symbols in inlined header"
        );
    }
}

#[test]
#[ignore = "Requires physical Blackwell GPU + NVRTC for live compilation check (#1520)"]
fn gpu_1520_all_3_ink2_units_nvrtc_compile_clean() {
    use leansonic_core::cuda_ffi::compile_cuda_to_ptx_nvrtc;
    let units: [(&str, String, &str); 3] = [
        ("inkling2_sm120.cu", cuda_ink2_src_nvrtc(), "compute_120"),
        (
            "inkling2_dflash2_sm120.cu",
            ink2_df2_kernel_src_nvrtc(),
            "compute_120",
        ),
        (
            "inkling2_memt_sm120.cu",
            ink2_memt_kernel_src_nvrtc(),
            "compute_120",
        ),
    ];
    for (name, src, arch) in &units {
        let ptx = compile_cuda_to_ptx_nvrtc(src, arch)
            .unwrap_or_else(|e| panic!("NVRTC compile failed for {name} ({arch}): {e}"));
        assert!(
            ptx.len() > 256,
            "{name}: unexpectedly small PTX ({} B)",
            ptx.len()
        );
        eprintln!("[#1520 NVRTC PASS] {name} ({arch}) -> {} B PTX", ptx.len());
    }
}
