//! Issue `#1117`: Exhaustive Lean 4 `LowRustIR` + `generated_spec` == Rust parity & mutant-kill test
//! for `crates/leansonic-core/src/qwen38_gpu/mod.rs` and `crates/leansonic-core/src/qwen38_mtp.rs`.

use leansonic_core::generated_low_ir::*;
use leansonic_core::generated_spec::*;

#[test]
fn red_green_1117_qwen38_ssot_geometry_and_mtp_budget_parity() {
    // 1. Qwen3.8 architecture & slab layout consistency (0-drift from Lean 4 SSOT).
    assert_eq!(Q38_HC_D_SSOT, Q38_HC_SSOT * Q38_D_SSOT);
    assert!((Q38_PLE_EOS_ID_SSOT as usize) < Q38_VOCAB_SSOT);
    assert_eq!(Q38_SW_W_BYTES_SSOT, Q38_EX_W_BYTES_SSOT * Q38_EXP_SSOT);
    assert_eq!(Q38_SW_SB_BYTES_SSOT, Q38_EX_SB_BYTES_SSOT * Q38_EXP_SSOT);
    assert_eq!(
        Q38_SW_Z24_PROJ_BYTES_SSOT,
        Q38_MTP_EXPERT_RECORD_SSOT * Q38_EXP_SSOT
    );
    assert_eq!(
        Q38_OFF_DOWN_BI_SSOT + Q38_SW_SB_BYTES_SSOT,
        Q38_SW_LAYER_BYTES_SSOT
    );
    assert_eq!(
        Q38_ZOFF_DOWN_HI_SSOT + Q38_SW_Z24_HI_BYTES_SSOT,
        Q38_SW_Z24_LAYER_BYTES_SSOT
    );
    assert_eq!(
        Q38_COFF_DOWN_BI_SSOT + Q38_COMPACT_SB_BYTES_SSOT,
        Q38_COMPACT_TOTAL_BYTES_SSOT
    );
    assert_eq!(
        q38_mtp_compact_bitset_words_1117_ir() as usize * 64,
        Q38_VOCAB_SSOT
    );

    // 2. Expert cache VRAM budget & 640 MiB verify headroom conservation.
    let triplet = 3u64 * Q38_MTP_EXPERT_RECORD_SSOT as u64;
    let reserve = Q38_MTP_SPEC_VERIFY_RESERVE_BYTES_SSOT as u64;
    for bytes in [0u64, 1 << 20, 128 << 20, 512 << 20, 4 << 30] {
        for free in [0u64, reserve, reserve + (10 << 20), 2 << 30, 32 << 30] {
            let slots = q38_mtp_expert_cache_slots_1117_ir(bytes, free);
            assert!(slots <= Q38_EXP_SSOT as u64);
            assert!(slots * triplet <= bytes);
            assert!(slots * triplet <= free.saturating_sub(reserve));
        }
    }
    // Mutant kill: free <= 640 MiB reserve must yield 0 slots even for huge requested budget.
    assert_eq!(q38_mtp_expert_cache_slots_1117_ir(4 << 30, reserve), 0);

    // 3. Repeat-visitor admission & admit_after clamp [1, 255].
    for raw in [0u64, 1, 2, 255, 256, 1000] {
        let c = q38_mtp_admit_after_clamp_1117_ir(raw);
        assert!((1..=255).contains(&c));
    }
    assert!(!q38_mtp_expert_can_admit_1117_ir(0, 10, 1, 0, 2));
    assert!(!q38_mtp_expert_can_admit_1117_ir(16, 1, 2, 0, 2));
    assert!(!q38_mtp_expert_can_admit_1117_ir(16, 2, 2, 2, 2));
    assert!(q38_mtp_expert_can_admit_1117_ir(16, 2, 2, 1, 2));

    // 4. Compact vocabulary insertion bounds & full-vocab fallback gate.
    assert!(q38_mtp_compact_can_note_1117_ir(0, 0, 0, 32_768));
    assert!(!q38_mtp_compact_can_note_1117_ir(
        Q38_VOCAB_SSOT as u64,
        0,
        0,
        32_768
    ));
    assert!(!q38_mtp_compact_can_note_1117_ir(42, 32_000, 768, 32_768));
    assert!(q38_mtp_compact_accept_draft_1117_ir(true, false));
    assert!(q38_mtp_compact_accept_draft_1117_ir(false, true));
    assert!(!q38_mtp_compact_accept_draft_1117_ir(false, false));

    // 5. Spec step bounds (1..=31 from Lean SSOT #1712), verify bucket (< 32), KV capacity growth (<= max_ctx).
    let max_k = Q38_SPEC_AUTO_MAX_K_1712_SSOT as u64;
    let max_b = Q38_MAX_VERIFY_BATCH_SSOT as u64;
    assert_eq!(max_k + 1, max_b);
    for k in 0..=40u64 {
        assert_eq!(q38_mtp_spec_k_valid_1117_ir(k), (1..=max_k).contains(&k));
        let ck = q38_mtp_spec_clamp_k_1117_ir(k);
        assert!((1..=max_k).contains(&ck));
        assert!(q38_mtp_spec_window_1117_ir(k, 8) <= max_k);
    }
    for b in 0..=40u64 {
        assert!(q38_mtp_verify_bucket_idx_1117_ir(b) < max_b);
    }
    assert_eq!(q38_mtp_kv_cap_status_1117_ir(100, 64, 99), 0);
    assert_eq!(q38_mtp_kv_cap_status_1117_ir(64, 64, 1024), 1);
    assert_eq!(q38_mtp_kv_cap_status_1117_ir(65, 64, 1024), 2);
    assert!(q38_mtp_kv_new_cap_1117_ir(5000, 6000) <= 6000);
    assert_eq!(q38_mtp_kv_new_cap_1117_ir(1000, 16384), 4096);
}

#[test]
fn red_green_1309_qwen38_cpu_hybrid_prefill_flist_ssot_contracts() {
    use leansonic_core::qwen38_cpu_moe::{
        CpuIsaTier, MAX_POOL_WARM, Q38_D, Q38_GROUPS32_DN, Q38_GROUPS32_UP, Q38_MOE_FF, Q38_TOP_K,
        Z24_LO16_BYTES, Z24_NIBBLE_BYTES, Z24_RECORD_BYTES,
    };

    // 1. CPU Z24 & model constants match Lean 4 SSOT
    assert_eq!(Z24_RECORD_BYTES, Q38_Z24_RECORD_BYTES_SSOT);
    assert_eq!(Z24_NIBBLE_BYTES, Q38_Z24_NIBBLE_BYTES_SSOT);
    assert_eq!(Z24_LO16_BYTES, Q38_Z24_LO16_BYTES_SSOT);
    assert_eq!(Q38_D, Q38_D_SSOT);
    assert_eq!(Q38_MOE_FF, Q38_MOE_FF_SSOT);
    assert_eq!(Q38_TOP_K, Q38_TOP_K_SSOT);
    assert_eq!(Q38_GROUPS32_UP, Q38_GROUPS32_UP_SSOT);
    assert_eq!(Q38_GROUPS32_DN, Q38_GROUPS32_DN_SSOT);
    assert_eq!(MAX_POOL_WARM, Q38_CPU_MAX_POOL_WARM_SSOT);
    assert_eq!(Q38_EXPERT_TOTAL_BYTES_SSOT, 3 * Z24_RECORD_BYTES);

    // 2. Exhaustive 256-case ISA tier lattice (`0 SIGILL` — never picks unsupported tier)
    for mask in 0u16..256 {
        let a5f = (mask & 1) != 0;
        let a5b = (mask & 2) != 0;
        let a5v = (mask & 4) != 0;
        let a5n = (mask & 8) != 0;
        let a2 = (mask & 16) != 0;
        let fm = (mask & 32) != 0;
        let f16 = (mask & 64) != 0;
        let avn = (mask & 128) != 0;
        let tier = CpuIsaTier::select_from_caps(a5f, a5b, a5v, a5n, a2, fm, f16, avn);
        match tier {
            CpuIsaTier::Avx512Vnni => assert!(a5f && a5b && a5v && a5n && fm && f16),
            CpuIsaTier::Avx2Vnni => assert!(a2 && avn && fm && f16),
            CpuIsaTier::Avx2Fma => assert!(a2 && fm && f16),
            CpuIsaTier::Scalar => {}
        }
    }

    // 3. Z24 group-32 offset bounds (51,200 groups max, saturating overflow rejected)
    assert!(q38_z24_block_offsets_ir(0, 51_200));
    assert!(!q38_z24_block_offsets_ir(1, 51_200));
    assert!(!q38_z24_block_offsets_ir(u64::MAX, 1));

    // 4. Hybrid CPU/GPU expert split & 2-stage DMA ring slot disjointness
    assert_eq!(q38_hybrid_cpu_expert_split_ir(10, 4500, false), 0);
    assert_eq!(q38_hybrid_cpu_expert_split_ir(10, 4500, true), 5);
    assert_eq!(q38_hybrid_cpu_expert_split_ir(10, 20_000, true), 10);
    for step in 0..16u64 {
        let s0 = q38_hybrid_ring_slot_ir(step);
        let s1 = q38_hybrid_ring_slot_ir(step + 1);
        assert!(s0 < 2 && s1 < 2 && s0 != s1);
    }

    // 5. Prefill GEMM variant, FLIST MoE dispatch, Blackwell grid.yz & decode pos bounds
    assert_eq!(
        q38_prefill_gemm_variant_ir(
            16,
            Q38_I8_TILE_MIN_ROWS_SSOT as u64,
            Q38_WEIGHT_TILE_MIN_ROWS_SSOT as u64
        ),
        0
    );
    assert_eq!(
        q38_prefill_gemm_variant_ir(
            32,
            Q38_I8_TILE_MIN_ROWS_SSOT as u64,
            Q38_WEIGHT_TILE_MIN_ROWS_SSOT as u64
        ),
        1
    );
    assert_eq!(
        q38_prefill_gemm_variant_ir(
            256,
            Q38_I8_TILE_MIN_ROWS_SSOT as u64,
            Q38_WEIGHT_TILE_MIN_ROWS_SSOT as u64
        ),
        2
    );
    assert_eq!(
        q38_prefill_gemm_variant_ir(
            Q38_MAX_PROMPT_ROWS_SSOT as u64 + 1,
            Q38_I8_TILE_MIN_ROWS_SSOT as u64,
            Q38_WEIGHT_TILE_MIN_ROWS_SSOT as u64,
        ),
        0
    );
    assert_eq!(
        q38_flist_moe_dispatch_mode_ir(1, Q38_FLIST_PREDECODE_MIN_B_SSOT as u64, false),
        0
    );
    assert_eq!(
        q38_flist_moe_dispatch_mode_ir(768, Q38_FLIST_PREDECODE_MIN_B_SSOT as u64, false),
        1
    );
    assert_eq!(
        q38_flist_moe_dispatch_mode_ir(768, Q38_FLIST_PREDECODE_MIN_B_SSOT as u64, true),
        2
    );
    assert_eq!(
        q38_flist_moe_dispatch_mode_ir(64, Q38_FLIST_PREDECODE_MIN_B_SSOT as u64, false),
        2
    );
    assert!(!q38_grid_yz_checked_ir(0));
    assert!(q38_grid_yz_checked_ir(1));
    assert!(q38_grid_yz_checked_ir(Q38_GRID_YZ_MAX_SSOT as u64));
    assert!(!q38_grid_yz_checked_ir(Q38_GRID_YZ_MAX_SSOT as u64 + 1));
    assert!(q38_decode_pos_fits_ir(1000, 256, 2048));
    assert!(!q38_decode_pos_fits_ir(2000, 256, 2048));
    assert!(!q38_decode_pos_fits_ir(u64::MAX, 1, 2048));
}
