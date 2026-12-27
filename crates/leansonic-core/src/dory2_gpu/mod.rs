//! Thin `Dory2.0-4B` Composable `ModelBlueprint` Adapter (`#1529` Milestone C, Plan B).
//!
//! Model-specific production code is `~55 LOC` (`<< 1,500 LOC`):
//! - Validates `dory2_blueprint_descriptor()` via Lean 4 `ModelBlueprint.lean` (`BlueprintEngine`).
//! - Injects `kernels/dory2_sm120.cu`.
//! - Binds `Dory2GpuEngine` directly to `crate::blocks::loop_gdp_gqa::LoopGdpGqaEngine`
//!   via zero-cost type alias (`+0 ns`, `+0 B` VRAM, `100% 0-ULP`).

use std::path::Path;

use crate::blueprint_engine::{dory2_blueprint_descriptor, BlueprintEngine};

pub mod batch_c_opt {
    pub use crate::blocks::loop_gdp_gqa::batch_c::*;
}
pub mod cublaslt_bf16 {
    pub use crate::blocks::loop_gdp_gqa::cublaslt_bf16::*;
}
pub mod gguf;
pub mod prefix_cache {
    pub use crate::blocks::loop_gdp_gqa::prefix_cache::*;
}
#[cfg(test)]
pub mod sol_bench;
pub mod suffix_spec;
pub mod tokenizer;

pub use crate::blocks::loop_gdp_gqa::*;

/// Zero-cost alias to the verified composable `LoopGdpGqaEngine` block runtime (`+0 ns`, `+0 B`).
pub type Dory2GpuEngine = crate::blocks::loop_gdp_gqa::LoopGdpGqaEngine;

/// Returns `kernels/dory2_sm120.cu` preprocessed through `common_cuda::inline_common_cuda`.
#[inline]
pub fn inline_dory2_cuda() -> String {
    crate::common_cuda::inline_common_cuda(include_str!("../../../../kernels/dory2_sm120.cu"))
}

impl Dory2GpuEngine {
    /// Validates the declarative `Dory2.0-4B` `ModelBlueprint` via Lean 4 IR and loads
    /// the composable `LoopGdpGqaEngine` with `kernels/dory2_sm120.cu`.
    pub fn load_from_path(path: &Path, max_ctx: usize) -> Result<Self, String> {
        let bp_desc = dory2_blueprint_descriptor(1, max_ctx.max(1))?;
        let _bp_validated = BlueprintEngine::<usize>::new(bp_desc, usize::MAX, 16)?;
        let src = inline_dory2_cuda();
        Self::load_from_path_with_cuda(path, max_ctx, &src)
    }
}
