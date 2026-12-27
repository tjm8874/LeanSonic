//! Thin `Muse-Glimmer-1.5-30B-NVFP4` Composable `ModelBlueprint` Adapter (`#1529` Milestone C, Plan A).
//!
//! Model-specific production code is `~55 LOC` (`<< 1,500 LOC`):
//! - Validates `muse_glimmer_blueprint_descriptor()` via Lean 4 `ModelBlueprint.lean` (`BlueprintEngine`).
//! - Injects `kernels/muse_glimmer_sm120.cu` and `kernels/muse_glimmer_dflash2_sm120.cu`.
//! - Binds `MuseGlimmerGpuEngine` directly to `crate::blocks::swa_gqa_dense_nvfp4::SwaGqaDenseNvfp4Engine`
//!   via zero-cost type alias (`+0 ns`, `+0 B` VRAM, `100% 0-ULP`).

use std::path::Path;

use crate::blueprint_engine::{muse_glimmer_blueprint_descriptor, BlueprintEngine};

pub mod cublaslt_nvfp4;
pub mod dflash2;
#[cfg(test)]
mod mod_tests;
pub mod swa_checkpoints;

pub use crate::blocks::swa_gqa_dense_nvfp4::*;

/// Zero-cost alias to the verified composable `SwaGqaDenseNvfp4Engine` block runtime (`+0 ns`, `+0 B`).
pub type MuseGlimmerGpuEngine = crate::blocks::swa_gqa_dense_nvfp4::SwaGqaDenseNvfp4Engine;

/// Returns `kernels/muse_glimmer_sm120.cu` preprocessed through `common_cuda::inline_common_cuda`.
#[inline]
pub fn cuda_mg_src() -> String {
    crate::common_cuda::inline_common_cuda(include_str!(
        "../../../../kernels/muse_glimmer_sm120.cu"
    ))
}

impl MuseGlimmerGpuEngine {
    /// Validates the declarative `Muse-Glimmer-1.5` `ModelBlueprint` via Lean 4 IR and loads
    /// the composable `SwaGqaDenseNvfp4Engine` with `kernels/muse_glimmer_sm120.cu`.
    pub fn load_from_dir(dir: &Path, max_ctx: usize) -> Result<Self, String> {
        let bp_desc = muse_glimmer_blueprint_descriptor(1, max_ctx.max(1), true)?;
        let _bp_validated = BlueprintEngine::<usize>::new(bp_desc, usize::MAX, 16)?;
        let src = cuda_mg_src();
        Self::load_from_dir_with_cuda(dir, max_ctx, &src)
    }

    /// Loads the sibling `Muse-Glimmer-1.5-30B-NVFP4-assistant` DFlash-2 block with CUDA Graph capture.
    pub fn load_dflash2_from_dir(&mut self, target_dir: &Path) -> Result<bool, String> {
        let df2_src = dflash2::cuda_mg_df2_src_nvrtc();
        self.load_dflash2_from_dir_with_cuda(target_dir, &df2_src)
    }
}
