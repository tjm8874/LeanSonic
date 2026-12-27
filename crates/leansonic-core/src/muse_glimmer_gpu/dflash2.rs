//! Thin `Muse-Glimmer-1.5` DFlash-2 CUDA source + block adapter (`#1529` Milestone C).
//! Delegates all execution & CUDA Graph lifecycle to `crate::blocks::swa_gqa_dense_nvfp4::dflash2_nvfp4`.

const CUDA_DF2_SRC: &str = include_str!("../../../../kernels/muse_glimmer_dflash2_sm120.cu");

#[inline]
pub fn cuda_mg_df2_src_nvrtc() -> String {
    crate::common_cuda::inline_common_cuda(CUDA_DF2_SRC)
}

pub use crate::blocks::swa_gqa_dense_nvfp4::dflash2_nvfp4::*;
