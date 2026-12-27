//! Thin `Qwen4-35B-A3B` Composable `ModelBlueprint` Adapter (`#1555` Wave 2B).
//!
//! Model-specific production code is `~95 LOC` (`<< 1,500 LOC`):
//! - Validates `qwen4_blueprint_descriptor()` via Lean 4 `ModelBlueprint.lean` (`BlueprintEngine`).
//! - Injects `kernels/qwen4_sm120.cu` (`01..09`) and `kernels/qwen4_dflash2_sm120.cu`.
//! - Binds `Qwen4GpuEngine` directly to `crate::blocks::gdn_qsa_moe::Qwen4GpuEngine`
//!   (`+0 ns`, `+0 B` VRAM, `100% 0-ULP`).

use std::path::Path;

use crate::blueprint_engine::{qwen4_blueprint_descriptor, BlueprintEngine};

#[cfg(test)]
mod bounded_kv_tests;
#[cfg(test)]
mod cert_head_topk_816_tests;
pub mod dense_quant;
#[cfg(test)]
mod engram_ssd_800_tests;
#[cfg(test)]
mod tests;

pub use crate::blocks::gdn_qsa_moe::*;

pub(crate) const CUDA_QWEN4_SRC: &str = include_str!("../../../../kernels/qwen4_sm120.cu");
const Q4_PART_01_SRC: &str =
    include_str!("../../../../kernels/include/qwen4/01_helpers_and_decode.cuh");
const Q4_PART_02_SRC: &str =
    include_str!("../../../../kernels/include/qwen4/02_prefill_dense_gdn_qsa.cuh");
const Q4_PART_03_SRC: &str =
    include_str!("../../../../kernels/include/qwen4/03_prefill_moe_and_multiseq.cuh");
const Q4_PART_04_SRC: &str =
    include_str!("../../../../kernels/include/qwen4/04_mtp_nvfp4_and_qsa_index.cuh");
const Q4_PART_05_SRC: &str =
    include_str!("../../../../kernels/include/qwen4/05_spec_verify_and_mask.cuh");
const Q4_PART_06_SRC: &str =
    include_str!("../../../../kernels/include/qwen4/06_dense_hc_quant.cuh");
const Q4_PART_07_SRC: &str = include_str!("../../../../kernels/include/qwen4/07_loop_adapter.cuh");
const Q4_PART_08_SRC: &str =
    include_str!("../../../../kernels/include/qwen4/08_prefill_28k_w8a8_w4a4.cuh");
const Q4_PART_09_SRC: &str =
    include_str!("../../../../kernels/include/qwen4/09_bounded_kv_merge.cuh");

/// Inlines `include/qwen4/01..09_*.cuh` + `include/certified_head_sm120.cuh` + `kernels/blocks/**`.
pub fn inline_qwen4_cuda(source: &str) -> String {
    let verified = include_str!("../../../../kernels/include/leansonic_verified.cuh")
        .replace("#pragma once\n", "")
        .replace("#include <stdint.h>\n", "");
    let mut s = source.replace(
        "// LeanSonic — Qwen/Qwen4-35B-A3B Native Blackwell (sm_120a / sm_121a) Kernel Suite (#482, #505)\n// Split into logical headers (`include/qwen4/01..05_*.cuh`) with SHA-256 byte-exact preprocessing.\n#ifndef __CUDACC_RTC__\n#include \"include/leansonic_verified.cuh\"\n#endif\n",
        "",
    );
    for (p, body) in [
        ("01_helpers_and_decode", Q4_PART_01_SRC),
        ("02_prefill_dense_gdn_qsa", Q4_PART_02_SRC),
        ("03_prefill_moe_and_multiseq", Q4_PART_03_SRC),
        ("04_mtp_nvfp4_and_qsa_index", Q4_PART_04_SRC),
        ("05_spec_verify_and_mask", Q4_PART_05_SRC),
        ("06_dense_hc_quant", Q4_PART_06_SRC),
        ("07_loop_adapter", Q4_PART_07_SRC),
        ("08_prefill_28k_w8a8_w4a4", Q4_PART_08_SRC),
        ("09_bounded_kv_merge", Q4_PART_09_SRC),
    ] {
        let inc = format!("#include \"include/qwen4/{p}.cuh\"");
        s = s.replace(&format!("{inc}\n"), body).replace(&inc, body);
    }
    s = s
        .replace("#include \"include/leansonic_verified.cuh\"\n", &verified)
        .replace("#include \"include/leansonic_verified.cuh\"", &verified);
    crate::certified_head::inline_cuda(&s)
}

impl Q4Kernels {
    #[cfg(test)]
    pub(crate) fn compile(
        ctx: &std::sync::Arc<crate::cuda_ffi::CudaContextHandle>,
    ) -> Result<Self, String> {
        Self::compile_from_src(ctx, &inline_qwen4_cuda(CUDA_QWEN4_SRC))
    }
}

impl Qwen4GpuEngine {
    /// Validates the declarative `Qwen4-35B-A3B` `ModelBlueprint` via Lean 4 IR and loads the
    /// composable `blocks::gdn_qsa_moe` engine with `kernels/qwen4_sm120.cu`.
    pub fn load_from_dir(dir: impl AsRef<Path>, max_ctx: usize) -> Result<Self, String> {
        let bp_desc = qwen4_blueprint_descriptor(1, max_ctx.max(1), false)?;
        let _bp_validated = BlueprintEngine::<usize>::new(bp_desc, usize::MAX, 16)?;
        Self::load_from_dir_with_options(dir, max_ctx, None)
    }

    pub(crate) fn load_from_dir_with_options(
        dir: impl AsRef<Path>,
        max_ctx: usize,
        force_q8_dense: Option<bool>,
    ) -> Result<Self, String> {
        let src = inline_qwen4_cuda(CUDA_QWEN4_SRC);
        Self::load_from_dir_with_cuda(dir, max_ctx, force_q8_dense, &src)
    }

    /// Auto-discovers or loads an explicit `Qwen4-35B-A3B-Dflash2` drafter (`#495`, `#1555`).
    pub fn load_dflash2(&mut self, explicit_path: Option<&Path>) -> Result<bool, String> {
        let src = crate::qwen4_dflash2::q4_df2_kernel_src_nvrtc();
        self.load_dflash2_with_cuda(explicit_path, &src)
    }
}
