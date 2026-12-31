//! Issue `#1633`: Differential & Invariant Parity Tests for Self-SSOT % Audit #30.
//!
//! Verifies bit-exact equivalence between Lean-generated SSOT constants / `LowRustIR` guards
//! (`SelfSsotAudit30_1633.lean`) and legacy Rust runtime constants / predicates across
//! `basin_kv_nvme.rs`, `serving/mod.rs`, `blocks/gdn_qsa_moe/`, `inkling2_gpu/`,
//! `blocks/swa_gqa_dense_nvfp4/dflash2_nvfp4.rs`, `mxfp8_rans/`, `episodic_recall.rs`,
//! `qwen38_qsa.rs`, and `cli/{bench_matrix,hive_phase2,serve_qwen4}.rs`.

use leansonic_core::basin_kv_nvme::{
    DEFAULT_COLD_IO_THREADS, DEFAULT_COLD_LOOKAHEAD, DEFAULT_COLD_RAM_CACHE_MIB,
};
use leansonic_core::generated_low_ir::{
    basin_cold_block_evictable_1633_ir, basin_cold_buf_too_small_1633_ir,
    basin_cold_clamp_io_threads_1633_ir, basin_cold_eq_u64_1633_ir, basin_cold_needs_pad_1633_ir,
    basin_cold_nonzero_1633_ir, basin_cold_ram_cache_enabled_1633_ir,
    basin_cold_ram_cache_full_1633_ir, basin_cold_ram_cache_has_room_1633_ir,
    basin_cold_should_wait_1633_ir, basin_cold_target_in_bounds_1633_ir,
    bevy_unified_cap_ok_1633_ir, gdn_qsa_vram_headroom_ok_1633_ir, weaver_bigram_len_ok_1633_ir,
};
use leansonic_core::generated_spec::{
    BASIN_COLD_DEFAULT_IO_THREADS_1633_SSOT, BASIN_COLD_DEFAULT_LOOKAHEAD_1633_SSOT,
    BASIN_COLD_DEFAULT_RAM_CACHE_MIB_1633_SSOT, BASIN_COLD_MAX_IO_THREADS_1633_SSOT,
    CACHE_SALT_MAX_BYTES_1633_SSOT, DORY2_TOK_IM_END_1633_SSOT, EPISODIC_RECALL_MAGIC_1633_SSOT,
    FNV1A_64_PRIME_1633_SSOT, HIVE_MAX_HTTP_BODY_BYTES_1633_SSOT, INK2_D_SSOT,
    INK2_EXPERT_BYTES_1633_SSOT, INK2_EXP_W13_BYTES_1633_SSOT, INK2_FF_SSOT,
    INK2_LAYER_EXPERT_BYTES_1633_SSOT, INK2_N_EXP_SSOT, MG_DF2_SWA_BLOCK_ROWS_1633_SSOT,
    MG_DF2_SWA_NUM_BLOCKS_1633_SSOT, MG_DF2_SWA_RING_SSOT, MXFP8_MEAN_SCALE_MAX_1633_SSOT,
    MXFP8_SCALE_BLOCK_1633_SSOT, MXFP8_SCALE_MAX_BANKS_1633_SSOT, POSIX_FLOCK_LOCK_EX_1633_SSOT,
    POSIX_FLOCK_LOCK_NB_1633_SSOT, Q38_QSA_ATTN_SPLITS_1633_SSOT,
    Q4_BATCH_THINK_HEADROOM_1601_SSOT, Q4_PROMPT_END_MIN_TOKENS_1633_SSOT,
};
use leansonic_core::serving::MAX_CACHE_SALT_BYTES;

#[test]
fn ssot_audit30_batch_a_constants_exact_parity_1633() {
    assert_eq!(DEFAULT_COLD_RAM_CACHE_MIB, 8);
    assert_eq!(
        DEFAULT_COLD_RAM_CACHE_MIB,
        BASIN_COLD_DEFAULT_RAM_CACHE_MIB_1633_SSOT
    );
    assert_eq!(DEFAULT_COLD_LOOKAHEAD, 2);
    assert_eq!(
        DEFAULT_COLD_LOOKAHEAD,
        BASIN_COLD_DEFAULT_LOOKAHEAD_1633_SSOT
    );
    assert_eq!(DEFAULT_COLD_IO_THREADS, 4);
    assert_eq!(
        DEFAULT_COLD_IO_THREADS,
        BASIN_COLD_DEFAULT_IO_THREADS_1633_SSOT
    );
    assert_eq!(BASIN_COLD_MAX_IO_THREADS_1633_SSOT, 8);

    assert_eq!(MAX_CACHE_SALT_BYTES, 256);
    assert_eq!(MAX_CACHE_SALT_BYTES, CACHE_SALT_MAX_BYTES_1633_SSOT);
    assert_eq!(Q4_BATCH_THINK_HEADROOM_1601_SSOT, 512 * 1024 * 1024);
    assert_eq!(Q4_PROMPT_END_MIN_TOKENS_1633_SSOT, 512);

    assert_eq!(POSIX_FLOCK_LOCK_EX_1633_SSOT, 2);
    assert_eq!(POSIX_FLOCK_LOCK_NB_1633_SSOT, 4);
    assert_eq!(
        POSIX_FLOCK_LOCK_EX_1633_SSOT & POSIX_FLOCK_LOCK_NB_1633_SSOT,
        0
    );
    assert_eq!(HIVE_MAX_HTTP_BODY_BYTES_1633_SSOT, 4 * 1024 * 1024);

    assert_eq!(MG_DF2_SWA_BLOCK_ROWS_1633_SSOT, 64);
    assert_eq!(MG_DF2_SWA_NUM_BLOCKS_1633_SSOT, 33);
    assert_eq!(
        MG_DF2_SWA_BLOCK_ROWS_1633_SSOT * MG_DF2_SWA_NUM_BLOCKS_1633_SSOT,
        MG_DF2_SWA_RING_SSOT
    );

    assert_eq!(
        INK2_EXP_W13_BYTES_1633_SSOT,
        2 * INK2_FF_SSOT * (INK2_D_SSOT / 2)
    );
    assert_eq!(INK2_EXPERT_BYTES_1633_SSOT, INK2_D_SSOT * INK2_FF_SSOT);
    assert_eq!(
        INK2_LAYER_EXPERT_BYTES_1633_SSOT,
        INK2_N_EXP_SSOT * INK2_FF_SSOT * INK2_D_SSOT
    );

    assert_eq!(MXFP8_SCALE_BLOCK_1633_SSOT, 32);
    assert_eq!(MXFP8_SCALE_MAX_BANKS_1633_SSOT, 8);
    assert_eq!(MXFP8_MEAN_SCALE_MAX_1633_SSOT, 8 * 255);
    assert_eq!(EPISODIC_RECALL_MAGIC_1633_SSOT, 0x5245_4331);
    assert_eq!(DORY2_TOK_IM_END_1633_SSOT, 2);
    assert_eq!(Q38_QSA_ATTN_SPLITS_1633_SSOT, 66);
    assert_eq!(FNV1A_64_PRIME_1633_SSOT, 0x0000_0100_0000_01b3);
}

#[test]
fn ssot_audit30_batch_b_low_ir_guards_exhaustive_parity_1633() {
    for n in 0u64..=32 {
        assert_eq!(basin_cold_clamp_io_threads_1633_ir(n), n.clamp(1, 8));
        assert_eq!(basin_cold_ram_cache_enabled_1633_ir(n), n > 0);
        assert_eq!(basin_cold_nonzero_1633_ir(n), n > 0);
        assert_eq!(weaver_bigram_len_ok_1633_ir(n), n >= 3);
    }
    for a in 0u64..=16 {
        for b in 0u64..=16 {
            assert_eq!(basin_cold_ram_cache_full_1633_ir(a, b), a >= b);
            assert_eq!(basin_cold_ram_cache_has_room_1633_ir(a, b), a < b);
            assert_eq!(basin_cold_block_evictable_1633_ir(a, b), a >= b);
            assert_eq!(basin_cold_needs_pad_1633_ir(a, b), a < b);
            assert_eq!(basin_cold_target_in_bounds_1633_ir(a, b), a < b);
            assert_eq!(basin_cold_eq_u64_1633_ir(a, b), a == b);
            assert_eq!(basin_cold_buf_too_small_1633_ir(a, b), a < b);
            assert_eq!(basin_cold_should_wait_1633_ir(a, b), a > 0 && b > 0);
            assert_eq!(gdn_qsa_vram_headroom_ok_1633_ir(a, b), a >= b);
            assert_eq!(bevy_unified_cap_ok_1633_ir(a, b), a >= b);
        }
    }
}

#[test]
fn nc_macro_layer_tiles_overflow_matches_ssot_8192_v3141() {
    use leansonic_core::generated_low_ir::nc_macro_layer_tiles_overflow_1387_ir;
    use leansonic_core::generated_spec::NC_LAYER_MAX_TILES_SSOT;

    assert_eq!(NC_LAYER_MAX_TILES_SSOT, 8192);
    // Regression guard: 16K macro-prefill generates ~2,810 tiles/layer, which must fit inside 8192.
    assert!(!nc_macro_layer_tiles_overflow_1387_ir(0));
    assert!(!nc_macro_layer_tiles_overflow_1387_ir(1024));
    assert!(!nc_macro_layer_tiles_overflow_1387_ir(2815));
    assert!(!nc_macro_layer_tiles_overflow_1387_ir(
        NC_LAYER_MAX_TILES_SSOT as u64
    ));
    assert!(nc_macro_layer_tiles_overflow_1387_ir(
        (NC_LAYER_MAX_TILES_SSOT + 1) as u64
    ));
}
