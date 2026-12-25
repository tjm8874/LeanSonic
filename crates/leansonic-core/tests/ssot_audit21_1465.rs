//! Gate 3 & Gate 5 verification tests for Self-SSOT % Audit #21 (`#1465`):
//! `Dory2.0-4B` GPU / Serving / Prefix-Cache / Tokenizer / GGUF & `kernels/dory2_sm120.cu` cluster.

use leansonic_core::dory2_gpu::gguf::{
    GgufTensorInfo, GGML_TYPE_BF16, GGML_TYPE_F32, GGML_TYPE_Q8_0,
};
use leansonic_core::dory2_gpu::{
    inline_dory2_cuda, DORY2_TOK_BOS, DORY2_TOK_IM_END, DORY2_TOK_IM_START, DORY2_TOK_THINK,
    DORY2_TOK_THINK_END, DORY2_TOK_TOOL_CALL, DORY2_TOK_TOOL_CALL_END,
};
use leansonic_core::generated_low_ir::{
    dory2_ctx_pos_in_bounds_1465_ir, dory2_gamma_clamp_1465_ir, dory2_gguf_quick_kv_cap_1465_ir,
    dory2_gguf_scalar_bytes_1465_ir, dory2_gguf_tensor_bytes_1465_ir,
    dory2_gguf_tensor_valid_1465_ir, dory2_gguf_version_ok_1465_ir, dory2_grid_y_in_bounds_1465_ir,
    dory2_live_kv_lineage_evict_1465_ir, dory2_prefix_cache_lru_evict_1465_ir,
    dory2_prefix_salt_match_1447_ir, dory2_serve_max_new_clamp_1465_ir,
    dory2_serve_need_first_logits_1465_ir, dory2_serve_prefill_chunks_1465_ir,
    dory2_serve_prompt_fits_ctx_1465_ir, dory2_suffix_can_index_1465_ir,
    dory2_suffix_can_propose_1465_ir, dory2_suffix_cand_valid_1465_ir,
    dory2_suffix_match_continue_1465_ir, dory2_suffix_match_early_stop_1465_ir,
    dory2_suffix_ring_evict_1465_ir, dory2_suffix_want_admit_1465_ir,
    dory2_tok_is_special_id_1465_ir, dory2_tok_is_stop_1465_ir,
};
use leansonic_core::generated_spec::{
    DORY2_CONV_STATE_FLOATS_1465_SSOT, DORY2_GGML_TYPE_BF16_1465_SSOT,
    DORY2_GGML_TYPE_F32_1465_SSOT, DORY2_GGML_TYPE_Q8_0_1465_SSOT, DORY2_ID_COUNTER_INIT_1465_SSOT,
    DORY2_MAX_VERIFY_B_1465_SSOT, DORY2_TOK_BOS_1465_SSOT, DORY2_TOK_EOS_LEGACY_1465_SSOT,
    DORY2_TOK_IM_END_1465_SSOT, DORY2_TOK_IM_START_1465_SSOT, DORY2_TOK_THINK_1465_SSOT,
    DORY2_TOK_THINK_END_1465_SSOT, DORY2_TOK_TOOL_CALL_1465_SSOT,
    DORY2_TOK_TOOL_CALL_END_1465_SSOT, DORY2_TOK_TOOL_RESP_1465_SSOT,
    DORY2_TOK_TOOL_RESP_END_1465_SSOT,
};

#[test]
fn gate3_1465_dory2_ssot_constants_and_nvrtc_verified_cuh_inlining() {
    const {
        assert!(DORY2_TOK_BOS == DORY2_TOK_BOS_1465_SSOT);
        assert!(DORY2_TOK_IM_START == DORY2_TOK_IM_START_1465_SSOT);
        assert!(DORY2_TOK_IM_END == DORY2_TOK_IM_END_1465_SSOT);
        assert!(DORY2_TOK_THINK == DORY2_TOK_THINK_1465_SSOT);
        assert!(DORY2_TOK_THINK_END == DORY2_TOK_THINK_END_1465_SSOT);
        assert!(DORY2_TOK_TOOL_CALL == DORY2_TOK_TOOL_CALL_1465_SSOT);
        assert!(DORY2_TOK_TOOL_CALL_END == DORY2_TOK_TOOL_CALL_END_1465_SSOT);
        assert!(DORY2_TOK_EOS_LEGACY_1465_SSOT == 2);
        assert!(DORY2_TOK_TOOL_RESP_1465_SSOT == 16);
        assert!(DORY2_TOK_TOOL_RESP_END_1465_SSOT == 17);
        assert!(GGML_TYPE_F32 == DORY2_GGML_TYPE_F32_1465_SSOT);
        assert!(GGML_TYPE_Q8_0 == DORY2_GGML_TYPE_Q8_0_1465_SSOT);
        assert!(GGML_TYPE_BF16 == DORY2_GGML_TYPE_BF16_1465_SSOT);
        assert!(DORY2_ID_COUNTER_INIT_1465_SSOT == 1);
        assert!(DORY2_CONV_STATE_FLOATS_1465_SSOT == 33_792);
        assert!(DORY2_MAX_VERIFY_B_1465_SSOT == 8);
    }

    // Verify NVRTC inline_dory2_cuda() injects `leansonic::verified::*` AFTER NVRTC typedefs
    // and strips `#pragma once` / `#include <stdint.h>`.
    let src = inline_dory2_cuda();
    let typedef_pos = src
        .find("typedef unsigned long long uint64_t;")
        .expect("NVRTC uint64_t typedef missing");
    let ns_pos = src
        .find("namespace leansonic::verified {")
        .expect("leansonic_verified.cuh namespace missing");
    assert!(
        ns_pos > typedef_pos,
        "leansonic_verified.cuh must be inlined AFTER NVRTC integer typedefs"
    );
    assert!(src.contains("kDory2GdpTotalCh1465"));
    assert!(src.contains("kDory2AttnScale1465"));
    assert!(!src.contains("#include \"include/leansonic_verified.cuh\""));
}

#[test]
fn gate5_1465_prefix_cache_cross_salt_isolation_negative() {
    // Same salt `(K=4, PerLoop)` matches; cross-loop `(K=4 vs K=2)` and cross-kv_mode
    // (`PerLoop vs LastLoop`) MUST fail closed!
    assert!(dory2_prefix_salt_match_1447_ir(4, 4, false, false));
    assert!(dory2_prefix_salt_match_1447_ir(2, 2, true, true));
    assert!(!dory2_prefix_salt_match_1447_ir(4, 2, false, false));
    assert!(!dory2_prefix_salt_match_1447_ir(4, 4, false, true));
    assert!(!dory2_prefix_salt_match_1447_ir(4, 4, true, false));

    // LRU and lineage eviction guards.
    assert!(dory2_live_kv_lineage_evict_1465_ir(32));
    assert!(!dory2_live_kv_lineage_evict_1465_ir(31));
    assert!(dory2_prefix_cache_lru_evict_1465_ir(4, 4));
    assert!(!dory2_prefix_cache_lru_evict_1465_ir(3, 4));
    assert!(!dory2_prefix_cache_lru_evict_1465_ir(0, 0));
}

#[test]
fn gate5_1465_gguf_invalid_tensor_type_and_unaligned_q8_rejected() {
    let valid_f32 = GgufTensorInfo {
        name: "blk.0.norm.weight".into(),
        dims: vec![3072],
        ggml_type: GGML_TYPE_F32,
        offset: 0,
    };
    assert_eq!(valid_f32.byte_len().unwrap(), 3072 * 4);

    let valid_bf16 = GgufTensorInfo {
        name: "blk.0.bf16.weight".into(),
        dims: vec![3072],
        ggml_type: GGML_TYPE_BF16,
        offset: 0,
    };
    assert_eq!(valid_bf16.byte_len().unwrap(), 3072 * 2);

    let valid_q8 = GgufTensorInfo {
        name: "blk.0.q8.weight".into(),
        dims: vec![64],
        ggml_type: GGML_TYPE_Q8_0,
        offset: 0,
    };
    assert_eq!(valid_q8.byte_len().unwrap(), 2 * 34);

    // Negative 1: unsupported GGML tensor type `99` MUST be rejected fail-closed!
    let bad_type = GgufTensorInfo {
        name: "blk.0.corrupt.weight".into(),
        dims: vec![64],
        ggml_type: 99,
        offset: 0,
    };
    assert!(bad_type.byte_len().is_err());
    assert!(!dory2_gguf_tensor_valid_1465_ir(99, 64));
    assert_eq!(dory2_gguf_tensor_bytes_1465_ir(99, 64), 0);

    // Negative 2: Q8_0 tensor whose element count is not a multiple of 32 MUST be rejected!
    let bad_q8 = GgufTensorInfo {
        name: "blk.0.unaligned_q8.weight".into(),
        dims: vec![33],
        ggml_type: GGML_TYPE_Q8_0,
        offset: 0,
    };
    assert!(bad_q8.byte_len().is_err());
    assert!(!dory2_gguf_tensor_valid_1465_ir(GGML_TYPE_Q8_0 as u64, 33));
    assert_eq!(
        dory2_gguf_tensor_bytes_1465_ir(GGML_TYPE_Q8_0 as u64, 33),
        0
    );

    // Version, scalar width, and quick KV cap boundary checks.
    assert!(!dory2_gguf_version_ok_1465_ir(1));
    assert!(dory2_gguf_version_ok_1465_ir(2));
    assert!(dory2_gguf_version_ok_1465_ir(3));
    assert_eq!(dory2_gguf_scalar_bytes_1465_ir(0), 1);
    assert_eq!(dory2_gguf_scalar_bytes_1465_ir(2), 2);
    assert_eq!(dory2_gguf_scalar_bytes_1465_ir(6), 4);
    assert_eq!(dory2_gguf_scalar_bytes_1465_ir(12), 8);
    assert_eq!(dory2_gguf_scalar_bytes_1465_ir(99), 0);
    assert_eq!(dory2_gguf_quick_kv_cap_1465_ir(128), 64);
    assert_eq!(dory2_gguf_quick_kv_cap_1465_ir(12), 12);
}

#[test]
fn gate5_1465_grid_y_max_ctx_and_serve_bounds_overflow_rejected() {
    // Negative: `grid.y == 0` and `grid.y == 65536` MUST fail closed!
    assert!(!dory2_grid_y_in_bounds_1465_ir(0));
    assert!(dory2_grid_y_in_bounds_1465_ir(1));
    assert!(dory2_grid_y_in_bounds_1465_ir(65_535));
    assert!(!dory2_grid_y_in_bounds_1465_ir(65_536));

    // Negative: `pos + add_tokens > max_ctx` MUST fail closed!
    assert!(dory2_ctx_pos_in_bounds_1465_ir(4090, 6, 4096));
    assert!(!dory2_ctx_pos_in_bounds_1465_ir(4090, 7, 4096));
    assert!(!dory2_serve_prompt_fits_ctx_1465_ir(4096, 4096));
    assert!(dory2_serve_prompt_fits_ctx_1465_ir(4095, 4096));

    // Gamma clamp, max_new clamp, prefill chunks, tokenizer & suffix bounds.
    assert_eq!(dory2_gamma_clamp_1465_ir(0), 1);
    assert_eq!(dory2_gamma_clamp_1465_ir(4), 4);
    assert_eq!(dory2_gamma_clamp_1465_ir(99), 7);
    assert_eq!(dory2_serve_max_new_clamp_1465_ir(0, 100, 4096), 1);
    assert_eq!(dory2_serve_max_new_clamp_1465_ir(9999, 100, 4096), 3996);
    assert_eq!(dory2_serve_prefill_chunks_1465_ir(1024, 1024), 0);
    assert_eq!(dory2_serve_prefill_chunks_1465_ir(1025, 0), 3);
    assert!(dory2_serve_need_first_logits_1465_ir(true, false, false));
    assert!(!dory2_serve_need_first_logits_1465_ir(true, true, false));
    assert!(dory2_serve_need_first_logits_1465_ir(false, true, true));
    assert!(dory2_tok_is_special_id_1465_ir(17));
    assert!(!dory2_tok_is_special_id_1465_ir(100));
    assert!(dory2_tok_is_stop_1465_ir(11));
    assert!(dory2_tok_is_stop_1465_ir(2));
    assert!(!dory2_tok_is_stop_1465_ir(12));
    assert!(!dory2_suffix_can_index_1465_ir(2));
    assert!(dory2_suffix_can_index_1465_ir(3));
    assert!(dory2_suffix_ring_evict_1465_ir(16));
    assert!(!dory2_suffix_can_propose_1465_ir(4, 4, 10));
    assert!(dory2_suffix_can_propose_1465_ir(5, 4, 10));
    assert!(dory2_suffix_cand_valid_1465_ir(10, 12));
    assert!(!dory2_suffix_cand_valid_1465_ir(11, 12));
    assert!(dory2_suffix_match_continue_1465_ir(4, 10, 20));
    assert!(!dory2_suffix_match_continue_1465_ir(32, 40, 50));
    assert!(dory2_suffix_match_early_stop_1465_ir(16));
    assert!(dory2_suffix_want_admit_1465_ir(2));
    assert!(!dory2_suffix_want_admit_1465_ir(1));
}
