//! Issue `#1115`: Exhaustive Lean 4 `LowRustIR` == Rust parity & mutant-kill test for
//! `crates/leansonic-core/src/qwen4_gpu/{multiseq,multiseq_verify}.rs`.

use leansonic_core::generated_low_ir::*;

#[test]
fn red_green_1115_multiseq_ssot_parity_and_mutants() {
    // 1. Slot bounds, total slots, and active-slot swap involution.
    for extra in 0..=31u64 {
        assert_eq!(ms_total_slots_1115_ir(extra), 1 + extra);
        assert!(ms_slot_in_bounds_1115_ir(extra, 1 + extra));
        assert!(!ms_slot_in_bounds_1115_ir(1 + extra, 1 + extra));
        assert_eq!(ms_slot_is_extra_1115_ir(extra), extra > 0);
        let s1 = ms_next_active_slot_1115_ir(0, extra);
        assert_eq!(ms_next_active_slot_1115_ir(s1, extra), 0);
    }

    // 2. KV geometry & reusable host buffer mutual exclusion.
    assert_eq!(ms_kv_row_bytes_1115_ir(2), 256);
    assert_eq!(ms_kv_row_bytes_1115_ir(1), 512);
    assert_eq!(ms_kv_row_bytes_1115_ir(0), 1024);
    assert_eq!(ms_kv_scale_row_bytes_1115_ir(2), 32);
    assert_eq!(ms_kv_scale_row_bytes_1115_ir(1), 4);
    assert_eq!(ms_kv_scale_row_bytes_1115_ir(0), 0);
    assert!(ms_kv_is_nvfp4_1115_ir(2));
    assert!(!ms_kv_is_nvfp4_1115_ir(1));
    assert!(!ms_kv_is_nvfp4_1115_ir(0));
    assert_eq!(ms_kv_idx_blocks_1115_ir(65_536), 16_400);
    let slack = ms_kv_min_slack_bytes_1115_ir();
    assert_eq!(slack, 16 * 1024 * 1024);
    for cap in [0u64, 1, slack, 2 * slack, 4 * slack, 100 * slack] {
        for exact in [0u64, 1, slack, 2 * slack, 4 * slack, 100 * slack] {
            let d = ms_reusable_kv_buf_direct_ok_1115_ir(cap, exact, slack);
            let g = ms_reusable_kv_buf_grow_ok_1115_ir(cap, exact, slack);
            assert!(
                !(d && g),
                "direct reuse and grow must be mutually exclusive"
            );
        }
    }

    // 3. Shared prefix shift-safety (slot=64 fail-closed), full-replace, and 4-way detach.
    assert!(!ms_shared_prefix_slot_valid_1115_ir(64));
    assert!(!ms_shared_prefix_is_attached_1115_ir(64, u64::MAX));
    assert!(ms_shared_prefix_is_attached_1115_ir(63, 1u64 << 63));
    assert!(ms_shared_prefix_full_replace_ok_1115_ir(0b111, 0b1111, 0));
    assert!(!ms_shared_prefix_full_replace_ok_1115_ir(0b111, 0b011, 0));
    assert_eq!(ms_shared_prefix_detach_action_1115_ir(false, 2, true), 0);
    assert_eq!(ms_shared_prefix_detach_action_1115_ir(true, 0, true), 1);
    assert_eq!(ms_shared_prefix_detach_action_1115_ir(true, 1, true), 2);
    assert_eq!(ms_shared_prefix_detach_action_1115_ir(true, 1, false), 3);

    // 4. Verify batch shape bounds (2 <= c <= 32, 2 <= m_per <= 8, c * m_per <= 256) & k_draft clamp.
    for c in 0..=34u64 {
        for m in 0..=10u64 {
            let ok = ms_verify_batch_shape_valid_1115_ir(c, c, m);
            let expected = (2..=32).contains(&c) && (2..=8).contains(&m) && c * m <= 256;
            assert_eq!(ok, expected, "verify shape mismatch at c={c} m={m}");
        }
    }
    // Mutant kills: mismatched slot_tokens_len or B=33*8=264 rejected.
    assert!(!ms_verify_batch_shape_valid_1115_ir(4, 3, 4));
    assert!(!ms_verify_batch_shape_valid_1115_ir(33, 33, 2));
    for k in 0..=12u64 {
        let kc = ms_spec_clamp_k_draft_1115_ir(k);
        assert!((1..=7).contains(&kc));
        assert!((2..=8).contains(&(1 + kc)));
    }
    assert!(ms_verify_slot_ctx_fits_1115_ir(100, 8, 109));
    assert!(!ms_verify_slot_ctx_fits_1115_ir(101, 8, 109));
    assert_eq!(ms_gdn_commit_default_ctas_1115_ir(), 220);
    assert!(ms_solo_spec_decode_eligible_1115_ir(
        true, false, false, false
    ));
    assert!(!ms_solo_spec_decode_eligible_1115_ir(
        true, false, true, false
    ));
    assert!(!ms_solo_spec_decode_eligible_1115_ir(
        true, false, false, true
    ));
}
