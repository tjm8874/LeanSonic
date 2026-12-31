//! Issue `#1424`: Self-SSOT % Audit #19 Differential Parity & Gate 5 Planted-Fault Boundary Tests
//! (`bounded_kv_merge.rs`, `serve_batch.rs`, `qwen_bpe.rs`, `main.rs`).

use leansonic_core::bounded_kv_merge::{
    BoundedMergeFrame, BOUNDED_MERGE_PHYS_HEADROOM, DEFAULT_MERGE_FRAME_CAP,
    DEFAULT_MERGE_HEADROOM, DEFAULT_MERGE_RECENT, DEFAULT_MERGE_SINKS, DEFAULT_MERGE_SUMMARY,
};
use leansonic_core::generated_low_ir::{
    bm_frame_dims_valid_1424_ir, bm_needs_compact_1424_ir, bm_phys_cap_fits_i32_1424_ir,
    bm_rotary_active_1424_ir, bpe_piece_cache_should_disable_1424_ir,
    bpe_piece_cache_span_valid_1424_ir, bpe_use_piece_cache_1424_ir,
    cli_single_slot_prefix_usable_1424_ir, cli_utf8_expected_seq_len_1424_ir,
    cli_utf8_prefix_end_1424_ir, sb_choose_k_degenerate_1424_ir, sb_choose_k_single_1424_ir,
    sb_spec_extra_rows_1424_ir,
};
use leansonic_core::generated_spec::{
    BM_DEFAULT_FRAME_CAP_1424_SSOT, BM_DEFAULT_HEADROOM_1424_SSOT, BM_DEFAULT_RECENT_1424_SSOT,
    BM_DEFAULT_SINKS_1424_SSOT, BM_DEFAULT_SUMMARY_1424_SSOT, BM_PHYS_HEADROOM_1424_SSOT,
    BPE_NODE_DEAD_1424_SSOT, BPE_NODE_NONE_1424_SSOT, BPE_PIECE_HASH_K_1424_SSOT, CUDA_MAX_GRID_YZ,
    SB_BUSY_COPY_MIN_ROWS_1424_SSOT, SB_MOE_EXPERTS_1424_SSOT, SB_MOE_TOPK_1424_SSOT,
};

#[test]
fn gate3_1424_ssot_constants_match_lean_single_source_of_truth() {
    assert_eq!(DEFAULT_MERGE_SINKS, BM_DEFAULT_SINKS_1424_SSOT);
    assert_eq!(DEFAULT_MERGE_SUMMARY, BM_DEFAULT_SUMMARY_1424_SSOT);
    assert_eq!(DEFAULT_MERGE_RECENT, BM_DEFAULT_RECENT_1424_SSOT);
    assert_eq!(DEFAULT_MERGE_HEADROOM, BM_DEFAULT_HEADROOM_1424_SSOT);
    assert_eq!(BOUNDED_MERGE_PHYS_HEADROOM, BM_PHYS_HEADROOM_1424_SSOT);
    assert_eq!(
        DEFAULT_MERGE_SINKS + DEFAULT_MERGE_SUMMARY + DEFAULT_MERGE_RECENT + DEFAULT_MERGE_HEADROOM,
        BM_DEFAULT_FRAME_CAP_1424_SSOT
    );
    assert_eq!(DEFAULT_MERGE_FRAME_CAP, 2112);
    assert_eq!(SB_MOE_EXPERTS_1424_SSOT, 128.0);
    assert_eq!(SB_MOE_TOPK_1424_SSOT, 8.0);
    assert_eq!(SB_BUSY_COPY_MIN_ROWS_1424_SSOT, 2);
    assert_eq!(BPE_PIECE_HASH_K_1424_SSOT, 0x9E37_79B9_7F4A_7C15);
    assert_eq!(BPE_NODE_NONE_1424_SSOT, u32::MAX);
    assert_eq!(BPE_NODE_DEAD_1424_SSOT, u32::MAX - 1);
}

#[test]
fn gate5_1424_bounded_kv_frame_overflow_and_zero_dim_mutants_rejected() {
    let ok = BoundedMergeFrame::default().validate().expect("default ok");
    assert_eq!(ok.capacity(), DEFAULT_MERGE_FRAME_CAP);
    assert!(bm_frame_dims_valid_1424_ir(
        1024,
        512,
        512,
        CUDA_MAX_GRID_YZ as u64
    ));

    // Planted fault 1: zero M / W / H must fail closed
    assert!(!bm_frame_dims_valid_1424_ir(
        0,
        512,
        512,
        CUDA_MAX_GRID_YZ as u64
    ));
    assert!(!bm_frame_dims_valid_1424_ir(
        1024,
        0,
        512,
        CUDA_MAX_GRID_YZ as u64
    ));
    assert!(!bm_frame_dims_valid_1424_ir(
        1024,
        512,
        0,
        CUDA_MAX_GRID_YZ as u64
    ));

    // Planted fault 2: exceeding CUDA_MAX_GRID_YZ must fail closed
    let over_grid = BoundedMergeFrame {
        sinks: 64,
        summary_slots: (CUDA_MAX_GRID_YZ as usize) + 1,
        recent_window: 512,
        headroom: 512,
    };
    assert!(over_grid.validate().is_err());

    // Planted fault 3: phys_cap > i32::MAX must fail closed
    assert!(!bm_phys_cap_fits_i32_1424_ir(
        (i32::MAX as u64) + 1,
        i32::MAX as u64
    ));
    assert!(bm_needs_compact_1424_ir(2112, 2112));
    assert!(!bm_needs_compact_1424_ir(2111, 2112));
    assert!(!bm_rotary_active_1424_ir(0));
    assert!(bm_rotary_active_1424_ir(64));
}

#[test]
fn gate5_1424_serve_batch_spec_rows_and_utf8_tail_boundaries() {
    // serve_batch extra rows never exceed spec_k and n * (1 + extra) <= max_rows
    for n in 0u64..=40 {
        let extra = sb_spec_extra_rows_1424_ir(n, 32, 7, 4, 2);
        assert!(extra <= 7);
        if n > 0 && n <= 32 {
            assert!(n * (1 + extra) <= 32);
        } else {
            assert_eq!(extra, 0);
        }
    }
    // Busy round (> spec_max=4) with only 1 spare row per sequence (n=16, max=32 -> raw=1 < 2) must return 0!
    assert_eq!(sb_spec_extra_rows_1424_ir(16, 32, 7, 4, 2), 0);
    // Busy round with >= 2 spare rows (n=8, max=32 -> raw=3 >= 2) allows context copy verify!
    assert_eq!(sb_spec_extra_rows_1424_ir(8, 32, 7, 4, 2), 3);

    assert!(sb_choose_k_degenerate_1424_ir(0, 7, 32));
    assert!(sb_choose_k_degenerate_1424_ir(1, 0, 32));
    assert!(sb_choose_k_degenerate_1424_ir(33, 7, 32));
    assert_eq!(sb_choose_k_single_1424_ir(3, 7, 32), 3);
    assert_eq!(sb_choose_k_single_1424_ir(100, 7, 32), 7);

    // BpePieceCache slice span & auto-disable boundaries
    assert!(bpe_piece_cache_span_valid_1424_ir(4, 10, 10));
    assert!(!bpe_piece_cache_span_valid_1424_ir(11, 10, 10));
    assert!(!bpe_piece_cache_span_valid_1424_ir(4, 11, 10));
    assert!(bpe_piece_cache_should_disable_1424_ir(256, 3));
    assert!(!bpe_piece_cache_should_disable_1424_ir(256, 4));
    assert!(bpe_use_piece_cache_1424_ir(16, 4, 128));
    assert!(!bpe_use_piece_cache_1424_ir(3, 4, 128));

    // UTF-8 incomplete trailing multi-byte sequence holds back at `start` (never emits partial char)
    assert_eq!(cli_utf8_expected_seq_len_1424_ir(0x41), 1); // ASCII 'A'
    assert_eq!(cli_utf8_expected_seq_len_1424_ir(0xC3), 2); // 2-byte UTF-8
    assert_eq!(cli_utf8_expected_seq_len_1424_ir(0xE3), 3); // 3-byte Japanese 'あ'
    assert_eq!(cli_utf8_expected_seq_len_1424_ir(0xF0), 4); // 4-byte emoji
    assert_eq!(cli_utf8_prefix_end_1424_ir(5, 3, 3), 3); // 2 of 3 bytes present -> hold at 3
    assert_eq!(cli_utf8_prefix_end_1424_ir(6, 3, 3), 6); // complete 3-byte char -> emit all 6
    assert!(cli_single_slot_prefix_usable_1424_ir(10, 10, 15));
    assert!(!cli_single_slot_prefix_usable_1424_ir(15, 15, 15)); // exact len not strict prefix
}
