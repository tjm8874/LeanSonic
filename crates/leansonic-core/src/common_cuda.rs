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
const COMMON_CERT_HEAD_BF16TC_CUH: &str =
    include_str!("../../../kernels/include/common/cert_head_bf16tc_sm80.cuh");
const COMMON_DFLASH2_CUH: &str = include_str!("../../../kernels/include/common/dflash2_common.cuh");
const COMMON_BOUNDED_KV_CUH: &str =
    include_str!("../../../kernels/include/common/bounded_kv_merge.cuh");
const BLOCK_GDN_SM120_CUH: &str = include_str!("../../../kernels/blocks/mixer/gdn_sm120.cuh");
const BLOCK_GDN_WY_KERNELS_SM120_CUH: &str =
    include_str!("../../../kernels/blocks/mixer/gdn_wy_kernels_sm120.cuh");
const BLOCK_GDN_QSA_PREFILL_SM120_CUH: &str =
    include_str!("../../../kernels/blocks/mixer/gdn_qsa_prefill_sm120.cuh");
const BLOCK_GDP_SM120_CUH: &str = include_str!("../../../kernels/blocks/mixer/gdp_sm120.cuh");
const BLOCK_QSA_SM120_CUH: &str = include_str!("../../../kernels/blocks/mixer/qsa_sm120.cuh");
const BLOCK_QSA_KERNELS_SM120_CUH: &str =
    include_str!("../../../kernels/blocks/mixer/qsa_kernels_sm120.cuh");
const BLOCK_QSA_INDEX_NVFP4_SM120_CUH: &str =
    include_str!("../../../kernels/blocks/mixer/qsa_index_nvfp4_sm120.cuh");
const BLOCK_DSA_SM120_CUH: &str = include_str!("../../../kernels/blocks/mixer/dsa_sm120.cuh");
const BLOCK_SWA_SM120_CUH: &str = include_str!("../../../kernels/blocks/mixer/swa_sm120.cuh");
const BLOCK_GQA_FULL_SM120_CUH: &str =
    include_str!("../../../kernels/blocks/mixer/gqa_full_sm120.cuh");
const BLOCK_ROUTED_MOE_SM120_CUH: &str =
    include_str!("../../../kernels/blocks/ffn/routed_moe_sm120.cuh");
const BLOCK_ROUTED_MOE_NVFP4_SM120_CUH: &str =
    include_str!("../../../kernels/blocks/ffn/routed_moe_nvfp4_sm120.cuh");
const BLOCK_ROUTED_MOE_W8A8_SM120_CUH: &str =
    include_str!("../../../kernels/blocks/ffn/routed_moe_w8a8_sm120.cuh");
const BLOCK_MXFP8_Z24_PREFILL_SM120_CUH: &str =
    include_str!("../../../kernels/blocks/ffn/mxfp8_z24_prefill_sm120.cuh");
const BLOCK_DENSE_SWIGLU_SM120_CUH: &str =
    include_str!("../../../kernels/blocks/ffn/dense_swiglu_sm120.cuh");
const BLOCK_HC_SM120_CUH: &str = include_str!("../../../kernels/blocks/residual/hc_sm120.cuh");
const BLOCK_WIDE_RES_SM120_CUH: &str =
    include_str!("../../../kernels/blocks/residual/wide_res_sm120.cuh");
const BLOCK_LOOP_SM120_CUH: &str = include_str!("../../../kernels/blocks/residual/loop_sm120.cuh");
const BLOCK_LOOP_LORA_SM120_CUH: &str =
    include_str!("../../../kernels/blocks/residual/loop_lora_sm120.cuh");
const BLOCK_DFLASH2_SM120_CUH: &str =
    include_str!("../../../kernels/blocks/spec/dflash2_sm120.cuh");
const BLOCK_MTP_SM120_CUH: &str = include_str!("../../../kernels/blocks/spec/mtp_sm120.cuh");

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
        "cert_head_bf16tc_sm80.cuh"
        | "common/cert_head_bf16tc_sm80.cuh"
        | "include/common/cert_head_bf16tc_sm80.cuh" => Some((
            "common/cert_head_bf16tc_sm80.cuh",
            COMMON_CERT_HEAD_BF16TC_CUH,
        )),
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
        "blocks/mixer/gdn_sm120.cuh" | "../blocks/mixer/gdn_sm120.cuh" => {
            Some(("blocks/mixer/gdn_sm120.cuh", BLOCK_GDN_SM120_CUH))
        }
        "blocks/mixer/gdn_wy_kernels_sm120.cuh" | "../blocks/mixer/gdn_wy_kernels_sm120.cuh" => {
            Some((
                "blocks/mixer/gdn_wy_kernels_sm120.cuh",
                BLOCK_GDN_WY_KERNELS_SM120_CUH,
            ))
        }
        "blocks/mixer/gdn_qsa_prefill_sm120.cuh" | "../blocks/mixer/gdn_qsa_prefill_sm120.cuh" => {
            Some((
                "blocks/mixer/gdn_qsa_prefill_sm120.cuh",
                BLOCK_GDN_QSA_PREFILL_SM120_CUH,
            ))
        }
        "blocks/mixer/gdp_sm120.cuh" | "../blocks/mixer/gdp_sm120.cuh" => {
            Some(("blocks/mixer/gdp_sm120.cuh", BLOCK_GDP_SM120_CUH))
        }
        "blocks/mixer/qsa_sm120.cuh" | "../blocks/mixer/qsa_sm120.cuh" => {
            Some(("blocks/mixer/qsa_sm120.cuh", BLOCK_QSA_SM120_CUH))
        }
        "blocks/mixer/qsa_kernels_sm120.cuh" | "../blocks/mixer/qsa_kernels_sm120.cuh" => Some((
            "blocks/mixer/qsa_kernels_sm120.cuh",
            BLOCK_QSA_KERNELS_SM120_CUH,
        )),
        "blocks/mixer/qsa_index_nvfp4_sm120.cuh" | "../blocks/mixer/qsa_index_nvfp4_sm120.cuh" => {
            Some((
                "blocks/mixer/qsa_index_nvfp4_sm120.cuh",
                BLOCK_QSA_INDEX_NVFP4_SM120_CUH,
            ))
        }
        "blocks/mixer/dsa_sm120.cuh" | "../blocks/mixer/dsa_sm120.cuh" => {
            Some(("blocks/mixer/dsa_sm120.cuh", BLOCK_DSA_SM120_CUH))
        }
        "blocks/mixer/swa_sm120.cuh" | "../blocks/mixer/swa_sm120.cuh" => {
            Some(("blocks/mixer/swa_sm120.cuh", BLOCK_SWA_SM120_CUH))
        }
        "blocks/mixer/gqa_full_sm120.cuh" | "../blocks/mixer/gqa_full_sm120.cuh" => {
            Some(("blocks/mixer/gqa_full_sm120.cuh", BLOCK_GQA_FULL_SM120_CUH))
        }
        "blocks/ffn/routed_moe_sm120.cuh" | "../blocks/ffn/routed_moe_sm120.cuh" => Some((
            "blocks/ffn/routed_moe_sm120.cuh",
            BLOCK_ROUTED_MOE_SM120_CUH,
        )),
        "blocks/ffn/routed_moe_nvfp4_sm120.cuh" | "../blocks/ffn/routed_moe_nvfp4_sm120.cuh" => {
            Some((
                "blocks/ffn/routed_moe_nvfp4_sm120.cuh",
                BLOCK_ROUTED_MOE_NVFP4_SM120_CUH,
            ))
        }
        "blocks/ffn/routed_moe_w8a8_sm120.cuh" | "../blocks/ffn/routed_moe_w8a8_sm120.cuh" => {
            Some((
                "blocks/ffn/routed_moe_w8a8_sm120.cuh",
                BLOCK_ROUTED_MOE_W8A8_SM120_CUH,
            ))
        }
        "blocks/ffn/mxfp8_z24_prefill_sm120.cuh" | "../blocks/ffn/mxfp8_z24_prefill_sm120.cuh" => {
            Some((
                "blocks/ffn/mxfp8_z24_prefill_sm120.cuh",
                BLOCK_MXFP8_Z24_PREFILL_SM120_CUH,
            ))
        }
        "blocks/ffn/dense_swiglu_sm120.cuh" | "../blocks/ffn/dense_swiglu_sm120.cuh" => Some((
            "blocks/ffn/dense_swiglu_sm120.cuh",
            BLOCK_DENSE_SWIGLU_SM120_CUH,
        )),
        "blocks/residual/hc_sm120.cuh" | "../blocks/residual/hc_sm120.cuh" => {
            Some(("blocks/residual/hc_sm120.cuh", BLOCK_HC_SM120_CUH))
        }
        "blocks/residual/wide_res_sm120.cuh" | "../blocks/residual/wide_res_sm120.cuh" => Some((
            "blocks/residual/wide_res_sm120.cuh",
            BLOCK_WIDE_RES_SM120_CUH,
        )),
        "blocks/residual/loop_sm120.cuh" | "../blocks/residual/loop_sm120.cuh" => {
            Some(("blocks/residual/loop_sm120.cuh", BLOCK_LOOP_SM120_CUH))
        }
        "blocks/residual/loop_lora_sm120.cuh" | "../blocks/residual/loop_lora_sm120.cuh" => Some((
            "blocks/residual/loop_lora_sm120.cuh",
            BLOCK_LOOP_LORA_SM120_CUH,
        )),
        "blocks/spec/dflash2_sm120.cuh" | "../blocks/spec/dflash2_sm120.cuh" => {
            Some(("blocks/spec/dflash2_sm120.cuh", BLOCK_DFLASH2_SM120_CUH))
        }
        "blocks/spec/mtp_sm120.cuh" | "../blocks/spec/mtp_sm120.cuh" => {
            Some(("blocks/spec/mtp_sm120.cuh", BLOCK_MTP_SM120_CUH))
        }
        _ => None,
    }
}

fn parse_ls_enable_define(trimmed: &str) -> Option<&str> {
    let rest = trimmed.strip_prefix("#define ")?;
    let ident = rest.split_whitespace().next()?;
    if ident.starts_with("LS_") && ident.contains("_ENABLE_") {
        Some(ident)
    } else {
        None
    }
}

fn eval_ls_gate_directive(trimmed: &str, defined: &HashSet<String>) -> Option<bool> {
    if let Some(rest) = trimmed.strip_prefix("#ifdef ") {
        let ident = rest.split_whitespace().next()?;
        if ident.starts_with("LS_") && ident.contains("_ENABLE_") {
            return Some(defined.contains(ident));
        }
    } else if let Some(rest) = trimmed.strip_prefix("#ifndef ") {
        let ident = rest.split_whitespace().next()?;
        if ident.starts_with("LS_") && ident.contains("_ENABLE_") {
            return Some(!defined.contains(ident));
        }
    } else if let Some(rest) = trimmed.strip_prefix("#if ") {
        if rest.contains("LS_") && rest.contains("_ENABLE_") {
            // Evaluate conjunctions of `!defined(LS_*_ENABLE_*)` / `defined(LS_*_ENABLE_*)`
            let mut all_ok = true;
            let mut saw_term = false;
            for part in rest.split("&&") {
                let p = part.trim();
                if let Some(inner) = p
                    .strip_prefix("!defined(")
                    .and_then(|s| s.strip_suffix(')'))
                {
                    saw_term = true;
                    if defined.contains(inner.trim()) {
                        all_ok = false;
                    }
                } else if let Some(inner) =
                    p.strip_prefix("defined(").and_then(|s| s.strip_suffix(')'))
                {
                    saw_term = true;
                    if !defined.contains(inner.trim()) {
                        all_ok = false;
                    }
                } else {
                    return None;
                }
            }
            if saw_term {
                return Some(all_ok);
            }
        }
    }
    None
}

fn expand_recursive(
    src: &str,
    seen: &mut HashSet<&'static str>,
    defined: &mut HashSet<String>,
    out: &mut String,
) {
    // Stack of conditional frames: `Some(active)` for pruned `LS_*_ENABLE_*` gates,
    // `None` for normal C/CUDA preprocessor `#if`/`#ifdef`/`#ifndef` passed through verbatim.
    let mut cond_stack: Vec<Option<bool>> = Vec::new();
    let is_skipping = |stack: &[Option<bool>]| stack.contains(&Some(false));

    for line in src.lines() {
        let trimmed = line.trim();
        let skipping = is_skipping(&cond_stack);

        if trimmed.starts_with("#if ")
            || trimmed.starts_with("#ifdef ")
            || trimmed.starts_with("#ifndef ")
        {
            if !skipping {
                if let Some(gate_active) = eval_ls_gate_directive(trimmed, defined) {
                    cond_stack.push(Some(gate_active));
                    continue;
                }
            }
            cond_stack.push(None);
            if !skipping {
                out.push_str(line);
                out.push('\n');
            }
            continue;
        }

        if trimmed == "#else" || trimmed.starts_with("#else ") || trimmed.starts_with("#else/") {
            if let Some(Some(prev_active)) = cond_stack.last_mut() {
                *prev_active = !*prev_active;
                continue;
            }
            if !skipping {
                out.push_str(line);
                out.push('\n');
            }
            continue;
        }

        if trimmed == "#endif" || trimmed.starts_with("#endif ") || trimmed.starts_with("#endif/") {
            let popped = cond_stack.pop();
            if matches!(popped, Some(Some(_))) {
                continue;
            }
            if !is_skipping(&cond_stack) {
                out.push_str(line);
                out.push('\n');
            }
            continue;
        }

        if skipping {
            continue;
        }

        if let Some(gate_ident) = parse_ls_enable_define(trimmed) {
            defined.insert(gate_ident.to_string());
        }

        if let Some(rest) = trimmed.strip_prefix("#include \"") {
            if let Some(path) = rest.strip_suffix('"') {
                if let Some((canon_key, content)) = lookup_header(path) {
                    if seen.insert(canon_key) {
                        let cleaned = strip_rtc_boilerplate(content);
                        expand_recursive(&cleaned, seen, defined, out);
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
/// `kernels/include/common/*.cuh`) with strict once-per-TU deduplication and inactive
/// `LS_*_ENABLE_*` branch pruning for NVRTC.
pub fn inline_common_cuda(src: &str) -> String {
    let mut seen: HashSet<&'static str> = HashSet::new();
    let mut defined: HashSet<String> = HashSet::new();
    // Respect already-inlined `leansonic_verified.cuh` from legacy pre-concatenated sources.
    if src.contains("namespace leansonic::verified") {
        seen.insert("leansonic_verified.cuh");
    }
    let mut out = String::with_capacity(src.len() + 32_768);
    expand_recursive(src, &mut seen, &mut defined, &mut out);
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
    fn red_green_1527_feature_gate_pruning_keeps_only_active_branch() {
        let generic_cert = inline_common_cuda(
            "#define LS_CERT_HEAD_ENABLE_GENERIC 1\n#include \"include/common/cert_head_common.cuh\"\n",
        );
        assert!(generic_cert.contains("ch_add_ru("));
        assert!(!generic_cert.contains("nc_cert_head_calibrate_nvfp4("));

        let nc_cert = inline_common_cuda(
            "#define LS_CERT_HEAD_ENABLE_NEMOCHONK 1\n#include \"include/common/cert_head_common.cuh\"\n",
        );
        assert!(nc_cert.contains("nc_cert_head_calibrate_nvfp4("));
        assert!(!nc_cert.contains("ch_add_ru("));

        let ink2_df2 = inline_common_cuda(
            "#define LS_DF2_ENABLE_INKLING2 1\n#include \"include/common/dflash2_common.cuh\"\n",
        );
        assert!(ink2_df2.contains(" void df2_block_init("));
        assert!(!ink2_df2.contains(" void q4_df2_bf16_to_q4("));
        assert!(!ink2_df2.contains(" mg_df2_bidir_attn_tc("));

        let q4_df2 = inline_common_cuda(
            "#define LS_DF2_ENABLE_QWEN4 1\n#include \"include/common/dflash2_common.cuh\"\n",
        );
        assert!(q4_df2.contains(" void q4_df2_bf16_to_q4("));
        assert!(!q4_df2.contains(" void df2_block_init("));
        assert!(!q4_df2.contains(" mg_df2_bidir_attn_tc("));
    }
}
