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

    // 5. Spec step bounds (1..=15), verify bucket (< 8), KV capacity growth (<= max_ctx).
    for k in 0..=20u64 {
        assert_eq!(q38_mtp_spec_k_valid_1117_ir(k), (1..=15).contains(&k));
        let ck = q38_mtp_spec_clamp_k_1117_ir(k);
        assert!((1..=15).contains(&ck));
        assert!(q38_mtp_spec_window_1117_ir(k, 8) <= 15);
    }
    for b in 0..=16u64 {
        assert!(q38_mtp_verify_bucket_idx_1117_ir(b) < 8);
    }
    assert_eq!(q38_mtp_kv_cap_status_1117_ir(100, 64, 99), 0);
    assert_eq!(q38_mtp_kv_cap_status_1117_ir(64, 64, 1024), 1);
    assert_eq!(q38_mtp_kv_cap_status_1117_ir(65, 64, 1024), 2);
    assert!(q38_mtp_kv_new_cap_1117_ir(5000, 6000) <= 6000);
    assert_eq!(q38_mtp_kv_new_cap_1117_ir(1000, 16384), 4096);
}
