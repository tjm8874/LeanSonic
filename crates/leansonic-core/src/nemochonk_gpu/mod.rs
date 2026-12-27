//! Thin `Mistral-5-Nano (NemoChonk-95B-A7B)` Composable `ModelBlueprint` Adapter (`#1555` Wave 2B).
//!
//! Model-specific production code is `~50 LOC` (`<< 1,500 LOC`):
//! - Validates `nemochonk_blueprint_descriptor()` via Lean 4 `ModelBlueprint.lean` (`BlueprintEngine`).
//! - Injects `kernels/nemochonk_sm120.cu` and `kernels/include/nemochonk_cert_head_sm120.cuh`.
//! - Binds `NemoChonkGpuEngine` directly to `crate::blocks::gdp_dsa_moe::NemoChonkGpuEngine`
//!   (`+0 ns`, `+0 B` VRAM, `100% 0-ULP`).

use std::path::Path;

use crate::blueprint_engine::{nemochonk_blueprint_descriptor, BlueprintEngine};

pub mod cert_head;
pub mod cpu_moe;
pub mod cublaslt_bf16;
pub mod dense_quant;
#[cfg(test)]
mod mod_tests;
pub mod mtp;
pub mod offload;
pub mod prefill_macro;
pub mod tekken;

pub use crate::blocks::gdp_dsa_moe::*;

const CUDA_NC_SRC: &str = include_str!("../../../../kernels/nemochonk_sm120.cu");

#[inline]
pub fn cuda_nc_src_nvrtc() -> String {
    crate::common_cuda::inline_common_cuda(CUDA_NC_SRC)
}

impl NcKernelFns {
    #[cfg(test)]
    pub(crate) fn compile(
        ctx: &std::sync::Arc<crate::cuda_ffi::CudaContextHandle>,
    ) -> Result<Self, String> {
        Self::compile_from_src(ctx, &cuda_nc_src_nvrtc())
    }
}

impl NemoChonkGpuEngine {
    /// Validates the declarative `Mistral-5-Nano (NemoChonk)` `ModelBlueprint` via Lean 4 IR and
    /// loads the composable `blocks::gdp_dsa_moe` engine with `kernels/nemochonk_sm120.cu`.
    pub fn load_from_dir(dir: &Path, max_ctx: usize) -> Result<Self, String> {
        let bp_desc = nemochonk_blueprint_descriptor(1, max_ctx.max(1))?;
        let _bp_validated = BlueprintEngine::<usize>::new(bp_desc, usize::MAX, 16)?;
        let nc_src = cuda_nc_src_nvrtc();
        let cert_src = cert_head::nc_cert_head_cuda_src_nvrtc();
        Self::load_from_dir_with_cuda(dir, max_ctx, &nc_src, &cert_src)
    }
}
