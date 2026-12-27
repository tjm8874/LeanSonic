//! Thin `Inkling-2-Mini` DFlash-2 model adapter delegating host orchestration to
//! [`crate::blocks::spec::dflash2_compact_host`] (`#1554` Wave 2A).

pub use crate::blocks::spec::dflash2_compact_host::*;
use crate::cuda_ffi::CudaContextHandle;

/// The drafter's own kernel module (`kernels/inkling2_dflash2_sm120.cu`).
pub const DF2_KERNEL_SRC: &str = include_str!("../../../kernels/inkling2_dflash2_sm120.cu");

/// Returns `inkling2_dflash2_sm120.cu` with `leansonic_verified.cuh` inlined after NVRTC typedefs (`#1520`).
#[inline]
pub fn ink2_df2_kernel_src_nvrtc() -> String {
    crate::common_cuda::inline_common_cuda(DF2_KERNEL_SRC)
}

/// Loads the drafter module from `LEANSONIC_DF2_CUBIN_PATH`, or compiles [`DF2_KERNEL_SRC`] with NVRTC.
pub fn load_dflash2_kernels(ctx: &CudaContextHandle) -> Result<Df2ModuleFns, String> {
    load_dflash2_kernels_from_src(ctx, &ink2_df2_kernel_src_nvrtc())
}
