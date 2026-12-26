//! Issue `#1527` Phase 1: Unified NVRTC Shared CUDA Header Preprocessor (`inline_common_cuda`).
//!
//! Resolves `#include "leansonic_verified.cuh"`, `#include "include/leansonic_verified.cuh"`,
//! `#include "certified_head_sm120.cuh"`, and ALL `#include "[include/][common/]<hdr>.cuh"`
//! recursively with strict `#pragma once` once-per-translation-unit semantics so live NVRTC
//! compilation and offline `nvcc -Ikernels -Ikernels/include` compile the exact same shared
//! CUDA headers with zero filesystem dependency at runtime.

use std::collections::HashSet;

const VERIFIED_CUH: &str = include_str!("../../../kernels/include/leansonic_verified.cuh");
const CERTIFIED_HEAD_CUH: &str = include_str!("../../../kernels/include/certified_head_sm120.cuh");
const COMMON_WARP_PDL_CUH: &str = include_str!("../../../kernels/include/common/warp_pdl.cuh");
const COMMON_ROPE_DEKKER_CUH: &str =
    include_str!("../../../kernels/include/common/rope_dekker.cuh");
const COMMON_ARGMAX_RANK_KEY_CUH: &str =
    include_str!("../../../kernels/include/common/argmax_rank_key.cuh");
const COMMON_RMSNORM_CUH: &str = include_str!("../../../kernels/include/common/rmsnorm_common.cuh");
const COMMON_CERT_HEAD_CUH: &str =
    include_str!("../../../kernels/include/common/cert_head_common.cuh");
const COMMON_DFLASH2_CUH: &str = include_str!("../../../kernels/include/common/dflash2_common.cuh");
const COMMON_BOUNDED_KV_CUH: &str =
    include_str!("../../../kernels/include/common/bounded_kv_merge.cuh");

fn strip_rtc_boilerplate(header: &str) -> String {
    let mut out = String::with_capacity(header.len());
    for line in header.lines() {
        let trimmed = line.trim();
        if trimmed == "#pragma once"
            || trimmed == "#include <stdint.h>"
            || trimmed == "#include <cuda_fp16.h>"
        {
            continue;
        }
        out.push_str(line);
        out.push('\n');
    }
    out
}

fn lookup_header(raw_path: &str) -> Option<(&'static str, &'static str)> {
    match raw_path {
        "leansonic_verified.cuh" | "include/leansonic_verified.cuh" => {
            Some(("leansonic_verified.cuh", VERIFIED_CUH))
        }
        "certified_head_sm120.cuh" | "include/certified_head_sm120.cuh" => {
            Some(("certified_head_sm120.cuh", CERTIFIED_HEAD_CUH))
        }
        "warp_pdl.cuh" | "common/warp_pdl.cuh" | "include/common/warp_pdl.cuh" => {
            Some(("common/warp_pdl.cuh", COMMON_WARP_PDL_CUH))
        }
        "rope_dekker.cuh" | "common/rope_dekker.cuh" | "include/common/rope_dekker.cuh" => {
            Some(("common/rope_dekker.cuh", COMMON_ROPE_DEKKER_CUH))
        }
        "argmax_rank_key.cuh"
        | "common/argmax_rank_key.cuh"
        | "include/common/argmax_rank_key.cuh" => {
            Some(("common/argmax_rank_key.cuh", COMMON_ARGMAX_RANK_KEY_CUH))
        }
        "rmsnorm_common.cuh"
        | "common/rmsnorm_common.cuh"
        | "include/common/rmsnorm_common.cuh" => {
            Some(("common/rmsnorm_common.cuh", COMMON_RMSNORM_CUH))
        }
        "cert_head_common.cuh"
        | "common/cert_head_common.cuh"
        | "include/common/cert_head_common.cuh" => {
            Some(("common/cert_head_common.cuh", COMMON_CERT_HEAD_CUH))
        }
        "dflash2_common.cuh"
        | "common/dflash2_common.cuh"
        | "include/common/dflash2_common.cuh" => {
            Some(("common/dflash2_common.cuh", COMMON_DFLASH2_CUH))
        }
        "bounded_kv_merge.cuh"
        | "common/bounded_kv_merge.cuh"
        | "include/common/bounded_kv_merge.cuh" => {
            Some(("common/bounded_kv_merge.cuh", COMMON_BOUNDED_KV_CUH))
        }
        _ => None,
    }
}

fn expand_recursive(src: &str, seen: &mut HashSet<&'static str>, out: &mut String) {
    for line in src.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("#include \"") {
            if let Some(path) = rest.strip_suffix('"') {
                if let Some((canon_key, content)) = lookup_header(path) {
                    if seen.insert(canon_key) {
                        let cleaned = strip_rtc_boilerplate(content);
                        expand_recursive(&cleaned, seen, out);
                    }
                    continue;
                }
            }
        }
        out.push_str(line);
        out.push('\n');
    }
}

/// Recursively expands all LeanSonic shared headers (`leansonic_verified.cuh` and
/// `kernels/include/common/*.cuh`) with strict once-per-TU deduplication for NVRTC.
pub fn inline_common_cuda(src: &str) -> String {
    let mut seen: HashSet<&'static str> = HashSet::new();
    // Respect already-inlined `leansonic_verified.cuh` from legacy pre-concatenated sources.
    if src.contains("namespace leansonic::verified") {
        seen.insert("leansonic_verified.cuh");
    }
    let mut out = String::with_capacity(src.len() + 32_768);
    expand_recursive(src, &mut seen, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inline_common_cuda_deduplicates_pragma_once_and_preserves_order() {
        let sample = r#"
typedef unsigned long long uint64_t;
#include "include/leansonic_verified.cuh"
#include "include/common/rope_dekker.cuh"
#include "include/common/argmax_rank_key.cuh"
#include "include/common/rmsnorm_common.cuh"
#include "include/common/warp_pdl.cuh"
"#;
        let expanded = inline_common_cuda(sample);
        assert!(!expanded.contains("#include \""));
        assert!(!expanded.contains("#pragma once"));
        assert_eq!(
            expanded.matches("namespace leansonic::verified {").count(),
            1,
            "leansonic_verified.cuh must be emitted exactly once"
        );
        assert_eq!(
            expanded.matches("void ptx_sincos_rope(").count(),
            1,
            "ptx_sincos_rope must be emitted exactly once"
        );
        assert_eq!(
            expanded.matches("uint32_t float_to_ord_u32(").count(),
            1,
            "float_to_ord_u32 must be emitted exactly once"
        );
        assert_eq!(
            expanded.matches("float warp_sum(").count(),
            1,
            "warp_sum must be emitted exactly once"
        );
    }

    #[test]
    fn red_green_1527_all_6_model_nvrtc_sources_have_zero_unresolved_common_includes() {
        let units = [
            ("dory2", crate::dory2_gpu::inline_dory2_cuda()),
            ("muse_glimmer", crate::muse_glimmer_gpu::cuda_mg_src()),
            (
                "muse_glimmer_df2",
                crate::muse_glimmer_gpu::dflash2::cuda_mg_df2_src_nvrtc(),
            ),
            ("nemochonk", crate::nemochonk_gpu::cuda_nc_src_nvrtc()),
            (
                "nemochonk_cert_head",
                crate::nemochonk_gpu::cert_head::nc_cert_head_cuda_src_nvrtc(),
            ),
            ("qwen4_df2", crate::qwen4_dflash2::q4_df2_kernel_src_nvrtc()),
            (
                "ink2_df2",
                crate::inkling2_dflash2::ink2_df2_kernel_src_nvrtc(),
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
}
