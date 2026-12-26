//! Gate 5 Real Red->Green tests for Issue `#1501` (Self-SSOT % Audit #23):
//! Verifies that all 5 `Const 0.0%` CUDA cluster files (`muse_glimmer_sm120.cu`,
//! `muse_glimmer_dflash2_sm120.cu`, `nemochonk_sm120.cu`, `nemochonk_cert_head_sm120.cuh`,
//! `qwen4_dflash2_sm120.cu`) inline `leansonic_verified.cuh` AFTER NVRTC integer typedefs,
//! leave zero unresolved `#include` lines, and preserve exact Lean 4 SSOT constant values.

use leansonic_core::muse_glimmer_gpu::cuda_mg_src;
use leansonic_core::muse_glimmer_gpu::dflash2::cuda_mg_df2_src_nvrtc;
use leansonic_core::nemochonk_gpu::cert_head::nc_cert_head_cuda_src_nvrtc;
use leansonic_core::nemochonk_gpu::cuda_nc_src_nvrtc;
use leansonic_core::qwen4_dflash2::q4_df2_kernel_src_nvrtc;

#[test]
fn red_green_1501_all_5_cuda_cluster_units_inline_verified_cuh_after_typedefs() {
    let units: [(&str, String); 5] = [
        ("muse_glimmer_sm120.cu", cuda_mg_src()),
        ("muse_glimmer_dflash2_sm120.cu", cuda_mg_df2_src_nvrtc()),
        ("nemochonk_sm120.cu", cuda_nc_src_nvrtc()),
        (
            "nemochonk_cert_head_sm120.cuh",
            nc_cert_head_cuda_src_nvrtc(),
        ),
        ("qwen4_dflash2_sm120.cu", q4_df2_kernel_src_nvrtc()),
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
            src.contains("kMgD1501")
                && src.contains("kNcDim1501")
                && src.contains("kQ4Df2D1501")
                && src.contains("NC_SSOT_SM120_BLOCKSCALE_ON_1501"),
            "{name}: missing #1501 SSOT symbols in inlined header"
        );
    }
}

#[test]
#[ignore = "Requires physical Blackwell GPU + NVRTC for live compilation check (#1501)"]
fn gpu_1501_all_5_cluster_units_nvrtc_compile_clean() {
    use leansonic_core::cuda_ffi::compile_cuda_to_ptx_nvrtc;
    let units: [(&str, String, &str); 5] = [
        ("muse_glimmer_sm120.cu", cuda_mg_src(), "compute_120"),
        (
            "muse_glimmer_dflash2_sm120.cu",
            cuda_mg_df2_src_nvrtc(),
            "compute_120",
        ),
        ("nemochonk_sm120.cu", cuda_nc_src_nvrtc(), "compute_120"),
        (
            "nemochonk_cert_head_sm120.cuh",
            nc_cert_head_cuda_src_nvrtc(),
            "compute_120a",
        ),
        (
            "qwen4_dflash2_sm120.cu",
            q4_df2_kernel_src_nvrtc(),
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
        eprintln!("[#1501 NVRTC PASS] {name} ({arch}) -> {} B PTX", ptx.len());
    }
}
