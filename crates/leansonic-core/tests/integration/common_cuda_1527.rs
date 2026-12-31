//! Issue `#1527` Phase 1: Cross-model NVRTC shared-header expansion & feature-gate isolation tests.

#[test]
fn red_green_1527_all_6_model_nvrtc_sources_have_zero_unresolved_common_includes() {
    let units = [
        ("dory2", leansonic_core::dory2_gpu::inline_dory2_cuda()),
        (
            "muse_glimmer",
            leansonic_core::muse_glimmer_gpu::cuda_mg_src(),
        ),
        (
            "muse_glimmer_df2",
            leansonic_core::muse_glimmer_gpu::dflash2::cuda_mg_df2_src_nvrtc(),
        ),
        (
            "nemochonk",
            leansonic_core::nemochonk_gpu::cuda_nc_src_nvrtc(),
        ),
        (
            "nemochonk_cert_head",
            leansonic_core::nemochonk_gpu::cert_head::nc_cert_head_cuda_src_nvrtc(),
        ),
        (
            "qwen4_df2",
            leansonic_core::qwen4_dflash2::q4_df2_kernel_src_nvrtc(),
        ),
        (
            "ink2_df2",
            leansonic_core::inkling2_dflash2::ink2_df2_kernel_src_nvrtc(),
        ),
    ];
    for (name, src) in &units {
        assert!(
            !src.contains("#include \"include/common/")
                && !src.contains("#include \"common/")
                && !src.contains("#include \"include/leansonic_verified.cuh\"")
                && !src.contains("#include \"leansonic_verified.cuh\""),
            "{name}: unresolved shared header include remained"
        );
    }
}
