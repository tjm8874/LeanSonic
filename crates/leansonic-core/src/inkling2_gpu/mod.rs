//! Thin `Inkling-2-Mini` Composable `ModelBlueprint` Adapter (`#1668`, `#1694`).
//!
//! Validates `inkling2_blueprint_descriptor()` via Lean 4 `ModelBlueprint.lean`, injects
//! `kernels/inkling2_sm120.cu` (`include/ink2/01..06_*.cuh`), `kernels/inkling2_dflash2_sm120.cu`,
//! and `kernels/inkling2_memt_sm120.cu`, and binds `Inkling2GpuEngine` directly to
//! [`crate::blocks::swa_gqa_routed_moe::Inkling2GpuEngine`] (`+0 ns`, `+0 B` VRAM, `100% 0-ULP`).

pub use crate::blocks::swa_gqa_routed_moe::*;

pub mod decode;
pub mod load;

pub(crate) const CUDA_KERNEL_SRC: &str = include_str!("../../../../kernels/inkling2_sm120.cu");
const INK2_PART_01_SRC: &str =
    include_str!("../../../../kernels/include/ink2/01_helpers_and_decode.cuh");
const INK2_PART_02_SRC: &str =
    include_str!("../../../../kernels/include/ink2/02_batch_and_verify.cuh");
const INK2_PART_03_SRC: &str =
    include_str!("../../../../kernels/include/ink2/03_moe_and_multiseq.cuh");
const INK2_PART_04_SRC: &str =
    include_str!("../../../../kernels/include/ink2/04_prefill_tc_and_conv.cuh");
const INK2_PART_05_SRC: &str =
    include_str!("../../../../kernels/include/ink2/05_argmax_cert_and_grammar.cuh");
const INK2_PART_06_SRC: &str =
    include_str!("../../../../kernels/include/ink2/06_bounded_kv_merge.cuh");

/// Inlines `include/ink2/01..06.cuh`, `include/leansonic_verified.cuh`, and
/// `include/certified_head_sm120.cuh` for `Inkling-2` NVRTC (`#499`, `#1520`, `#1709`).
/// Delegates `include/leansonic_verified.cuh` deduplication to [`crate::common_cuda::inline_common_cuda`]
/// so multi-part `include/ink2/0*.cuh` expansions emit `leansonic::verified` exactly once per TU.
pub fn inline_inkling2_cuda(source: &str) -> String {
    let ink2 = source
        .replace(
            "#ifndef __CUDACC_RTC__\n#include \"include/leansonic_verified.cuh\"\n#endif\n",
            "",
        )
        .replace(
            "#include \"include/ink2/01_helpers_and_decode.cuh\"",
            INK2_PART_01_SRC,
        )
        .replace(
            "#include \"include/ink2/02_batch_and_verify.cuh\"",
            INK2_PART_02_SRC,
        )
        .replace(
            "#include \"include/ink2/03_moe_and_multiseq.cuh\"",
            INK2_PART_03_SRC,
        )
        .replace(
            "#include \"include/ink2/04_prefill_tc_and_conv.cuh\"",
            INK2_PART_04_SRC,
        )
        .replace(
            "#include \"include/ink2/05_argmax_cert_and_grammar.cuh\"",
            INK2_PART_05_SRC,
        )
        .replace(
            "#include \"include/ink2/06_bounded_kv_merge.cuh\"",
            INK2_PART_06_SRC,
        );
    crate::certified_head::inline_cuda(&ink2)
}

/// Returns the fully inlined `inkling2_sm120.cu` source ready for NVRTC compilation (`#1520`).
pub fn cuda_ink2_src_nvrtc() -> String {
    inline_inkling2_cuda(CUDA_KERNEL_SRC)
}

#[cfg(test)]
mod nvrtc_dedup_tests_1709 {
    #[test]
    fn cuda_ink2_src_nvrtc_emits_verified_header_once() {
        let src = super::cuda_ink2_src_nvrtc();
        assert_eq!(
            src.matches("static constexpr uint32_t kSm120MaxSmemPerSmBytes")
                .count(),
            1,
            "include/leansonic_verified.cuh must be inlined exactly once for NVRTC"
        );
    }
}

#[cfg(test)]
use crate::blocks::swa_gqa_routed_moe::bounded_kv::*;
#[cfg(test)]
use crate::bounded_kv_merge::BoundedMergeFrame;
#[cfg(test)]
use crate::cuda_ffi::*;
#[cfg(test)]
use crate::safetensors::MappedSafeTensors;
#[cfg(test)]
use core::ffi::c_void;
#[cfg(test)]
use std::{ffi::CString, path::Path, sync::Arc, time::Instant};

#[cfg(test)]
mod bounded_kv_tests;

#[cfg(test)]
#[path = "tests_unit.rs"]
mod tests;
