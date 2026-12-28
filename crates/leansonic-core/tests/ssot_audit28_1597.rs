//! Gate 5 Red->Green verification for Issue `#1597` (Self-SSOT % Audit #28).
//!
//! Verifies:
//! 1. All lifted SSOT constants across `tiktoken`, `channel_dialects`, `nvfp4_kv`,
//!    `safetensors`, and `mxfp8_rans` match their Lean 4 definitions identically.
//! 2. Negative controls (Red->Green) catch:
//!    - `FLUSH_STEP_BYTES >= HOLD_TAIL_BYTES` (ATEM live streamer flush window overflow)
//!    - `TOTAL != 1 << PRECISION` or `PRECISION > 14` (rANS frequency/renorm overflow)
//!    - Duplicate / out-of-order Inkling-2 special control token IDs.

use leansonic_core::generated_low_ir::{
    ink2_control_tokens_strict_order_1597_ir, mg_atem_flush_window_ok_1597_ir,
    mg_atem_should_flush_streaming_1597_ir, rans_params_ok_1597_ir,
};
use leansonic_core::generated_spec::{
    EVICT_PAGE_SIZE_1597_SSOT, INK2_TOK_CONTENT_TEXT_1597_SSOT,
    INK2_TOK_CONTENT_THINKING_1597_SSOT, INK2_TOK_ENDOFTEXT_1597_SSOT,
    INK2_TOK_END_MESSAGE_1597_SSOT, INK2_TOK_END_SAMPLING_1597_SSOT, INK2_TOK_MSG_MODEL_1597_SSOT,
    INK2_TOK_MSG_SYSTEM_1597_SSOT, INK2_TOK_MSG_TOOL_1597_SSOT, INK2_TOK_MSG_USER_1597_SSOT,
    INT8_KV_BYTES_PER_TOK_LAYER_1597_SSOT, MG_ATEM_CLOSE_TAG_1442_SSOT,
    MG_ATEM_FLUSH_STEP_BYTES_1597_SSOT, MG_ATEM_HOLD_TAIL_BYTES_1597_SSOT,
    MG_ATEM_PARAM_CLOSE_TAG_1597_SSOT, MG_ATEM_PARAM_OPEN_TAG_1597_SSOT, NVFP4_BLOCK_1597_SSOT,
    NVFP4_DATA_BYTES_1597_SSOT, NVFP4_HEAD_BYTES_1597_SSOT, NVFP4_KV_BYTES_PER_TOK_LAYER_1597_SSOT,
    NVFP4_QSA_HEAD_DIM_1597_SSOT, NVFP4_SCALE_BYTES_1597_SSOT, RANS_BLOCK_BYTES_1597_SSOT,
    RANS_NVFP4_CONTEXTS_1597_SSOT, RANS_PRECISION_BITS_1597_SSOT, RANS_RENORM_LOWER_1597_SSOT,
    RANS_TILE_BYTES_1597_SSOT, RANS_TOTAL_FREQ_1597_SSOT, TOK_CONTENT_TOOL_JSON_SSOT,
};
use leansonic_core::mxfp8_rans;
use leansonic_core::quant_planes::nvfp4_kv;
use leansonic_core::safetensors;
use leansonic_core::serving::channel_dialects;
use leansonic_core::tiktoken;

#[test]
fn ssot_audit28_canonical_constants_and_guards_pass_1597() {
    // 1. Inkling-2 special tokens (`tiktoken.rs`)
    assert_eq!(tiktoken::TOK_ENDOFTEXT, INK2_TOK_ENDOFTEXT_1597_SSOT);
    assert_eq!(tiktoken::TOK_MSG_USER, INK2_TOK_MSG_USER_1597_SSOT);
    assert_eq!(tiktoken::TOK_MSG_MODEL, INK2_TOK_MSG_MODEL_1597_SSOT);
    assert_eq!(tiktoken::TOK_MSG_SYSTEM, INK2_TOK_MSG_SYSTEM_1597_SSOT);
    assert_eq!(tiktoken::TOK_MSG_TOOL, INK2_TOK_MSG_TOOL_1597_SSOT);
    assert_eq!(tiktoken::TOK_CONTENT_TEXT, INK2_TOK_CONTENT_TEXT_1597_SSOT);
    assert_eq!(tiktoken::TOK_CONTENT_TOOL_JSON, TOK_CONTENT_TOOL_JSON_SSOT);
    assert_eq!(tiktoken::TOK_END_SAMPLING, INK2_TOK_END_SAMPLING_1597_SSOT);
    assert_eq!(
        tiktoken::TOK_CONTENT_THINKING,
        INK2_TOK_CONTENT_THINKING_1597_SSOT
    );
    assert_eq!(tiktoken::TOK_END_MESSAGE, INK2_TOK_END_MESSAGE_1597_SSOT);
    assert!(ink2_control_tokens_strict_order_1597_ir(
        tiktoken::TOK_ENDOFTEXT as u64,
        tiktoken::TOK_MSG_USER as u64,
        tiktoken::TOK_MSG_MODEL as u64,
        tiktoken::TOK_MSG_SYSTEM as u64,
        tiktoken::TOK_MSG_TOOL as u64,
        tiktoken::TOK_CONTENT_TEXT as u64,
        tiktoken::TOK_CONTENT_TOOL_JSON as u64,
        tiktoken::TOK_END_SAMPLING as u64,
        tiktoken::TOK_CONTENT_THINKING as u64,
        tiktoken::TOK_END_MESSAGE as u64,
    ));

    // 2. Channel dialects ATEM constants (`channel_dialects.rs`)
    assert_eq!(
        MG_ATEM_HOLD_TAIL_BYTES_1597_SSOT,
        MG_ATEM_CLOSE_TAG_1442_SSOT.len()
    );
    assert_eq!(
        channel_dialects::ATEM_PARAM_OPEN_TAG,
        MG_ATEM_PARAM_OPEN_TAG_1597_SSOT
    );
    assert_eq!(
        channel_dialects::ATEM_PARAM_CLOSE_TAG,
        MG_ATEM_PARAM_CLOSE_TAG_1597_SSOT
    );
    assert!(mg_atem_flush_window_ok_1597_ir(
        MG_ATEM_FLUSH_STEP_BYTES_1597_SSOT as u64,
        MG_ATEM_HOLD_TAIL_BYTES_1597_SSOT as u64,
    ));
    assert!(!mg_atem_should_flush_streaming_1597_ir(37, 22, 16));
    assert!(mg_atem_should_flush_streaming_1597_ir(38, 22, 16));

    // 3. NVFP4 KV plane byte conservation (`nvfp4_kv.rs`)
    assert_eq!(nvfp4_kv::QSA_HEAD_DIM, NVFP4_QSA_HEAD_DIM_1597_SSOT);
    assert_eq!(nvfp4_kv::NVFP4_BLOCK, NVFP4_BLOCK_1597_SSOT);
    assert_eq!(nvfp4_kv::NVFP4_DATA_BYTES, NVFP4_DATA_BYTES_1597_SSOT);
    assert_eq!(nvfp4_kv::NVFP4_SCALE_BYTES, NVFP4_SCALE_BYTES_1597_SSOT);
    assert_eq!(nvfp4_kv::NVFP4_HEAD_BYTES, NVFP4_HEAD_BYTES_1597_SSOT);
    assert_eq!(
        nvfp4_kv::NVFP4_KV_BYTES_PER_TOK_LAYER,
        NVFP4_KV_BYTES_PER_TOK_LAYER_1597_SSOT
    );
    assert_eq!(
        nvfp4_kv::INT8_KV_BYTES_PER_TOK_LAYER,
        INT8_KV_BYTES_PER_TOK_LAYER_1597_SSOT
    );

    // 4. SafeTensors eviction page size & rANS params
    assert_eq!(safetensors::EVICT_PAGE_SIZE, EVICT_PAGE_SIZE_1597_SSOT);
    assert_eq!(mxfp8_rans::TILE, RANS_TILE_BYTES_1597_SSOT);
    assert_eq!(RANS_BLOCK_BYTES_1597_SSOT, 4 * mxfp8_rans::TILE);
    assert_eq!(RANS_NVFP4_CONTEXTS_1597_SSOT, 64);
    assert!(rans_params_ok_1597_ir(
        RANS_PRECISION_BITS_1597_SSOT as u64,
        RANS_TOTAL_FREQ_1597_SSOT as u64,
        RANS_RENORM_LOWER_1597_SSOT as u64,
    ));
}

#[test]
fn ssot_audit28_planted_fault_negative_controls_1597() {
    // Planted fault 1: FLUSH_STEP_BYTES >= HOLD_TAIL_BYTES must be rejected
    assert!(!mg_atem_flush_window_ok_1597_ir(22, 22));
    assert!(!mg_atem_flush_window_ok_1597_ir(24, 22));
    assert!(!mg_atem_flush_window_ok_1597_ir(0, 22));

    // Planted fault 2: rANS TOTAL != 2^PRECISION or PRECISION > 14 must be rejected
    assert!(!rans_params_ok_1597_ir(12, 4095, 1 << 23));
    assert!(!rans_params_ok_1597_ir(15, 1 << 15, 1 << 23));
    assert!(!rans_params_ok_1597_ir(12, 4096, 1 << 24)); // lower * total = 2^36 > 2^35

    // Planted fault 3: Duplicate Inkling-2 control token ID must be rejected
    assert!(!ink2_control_tokens_strict_order_1597_ir(
        199_999, 200_000, 200_001, 200_002, 200_003, 200_004, 200_004, 200_006, 200_008, 200_010,
    ));
}
