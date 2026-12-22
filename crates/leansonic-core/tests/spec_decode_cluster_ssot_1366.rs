//! Issue `#1366`: Exhaustive Lean 4 `LowRustIR` == Rust differential parity & fail-closed
//! boundary assertion suite for the Speculative Decoding & DFlash-2 / MTP Control Cluster
//! (`qwen4_mtp.rs`, `qwen4_dflash2.rs`, `qwen38_mtp.rs`).

use leansonic_core::generated_low_ir::*;
use leansonic_core::generated_spec::*;

#[test]
fn red_green_1366_ssot_constants_and_fail_closed_boundaries() {
    // 1. Exported SSOT constants match Lean 4 theorem anchors.
    assert_eq!(Q4_DF2_META_SLOTS_1366_SSOT, 8);
    assert_eq!(Q4_DF2_SLOT_BYTES_1366_SSOT, 512);
    assert_eq!(Q4_DF2_GRAPH_CACHE_CAP_1366_SSOT, 16);
    assert_eq!(Q4_DF2_NOTE_TAIL_MAX_1366_SSOT, 16_384);
    assert_eq!(Q4_MTP_SAMPLING_TOP_CANDS_1366_SSOT, 16);

    // 2. Fail-closed META_SLOTS boundary (`slot < 8`, byte offset `< 4096`).
    for slot in 0..Q4_DF2_META_SLOTS_1366_SSOT as u64 {
        assert!(df2_meta_slot_in_bounds_1366_ir(slot));
        let off = df2_meta_slot_byte_offset_1366_ir(slot);
        assert_eq!(off, slot * Q4_DF2_SLOT_BYTES_1366_SSOT as u64);
        assert!(off + Q4_DF2_SLOT_BYTES_1366_SSOT as u64 <= 4096);
    }
    for bad_slot in [8u64, 9, 16, 1024, u64::MAX] {
        assert!(
            !df2_meta_slot_in_bounds_1366_ir(bad_slot),
            "slot {bad_slot} must fail closed"
        );
    }

    // 3. Fail-closed `k_keep <= draft_len && pos + k_keep <= max_ctx` verify commit boundary.
    assert!(q4_verify_k_keep_valid_1366_ir(0, 8, 0, 4096));
    assert!(q4_verify_k_keep_valid_1366_ir(1, 1, 0, 4096));
    assert!(q4_verify_k_keep_valid_1366_ir(8, 8, 4088, 4096));
    assert!(!q4_verify_k_keep_valid_1366_ir(9, 8, 0, 4096)); // k_keep > draft_len rejected
    assert!(!q4_verify_k_keep_valid_1366_ir(8, 8, 4089, 4096)); // pos + k_keep > max_ctx rejected
    assert!(!q4_verify_k_keep_valid_1366_ir(1, 8, 4096, 4096)); // pos == max_ctx rejected
    assert!(!q4_verify_k_keep_valid_1366_ir(1, 8, u64::MAX, 4096)); // saturating overflow rejected

    // 4. Fail-closed MTP context admission (`k_mtp > 0 && base_pos + k_mtp < max_ctx`).
    assert!(q4_mtp_ctx_admit_1366_ir(0, 1, 4096));
    assert!(q4_mtp_ctx_admit_1366_ir(4094, 1, 4096));
    assert!(!q4_mtp_ctx_admit_1366_ir(4095, 1, 4096)); // base_pos + k_mtp == max_ctx rejected
    assert!(!q4_mtp_ctx_admit_1366_ir(0, 0, 4096)); // k_mtp == 0 rejected
    assert!(!q4_mtp_ctx_admit_1366_ir(4090, 7, 4096)); // exceeds max_ctx rejected

    // 5. DFlash-2 graph cache cap (`cache_len < 16`).
    for len in 0..16u64 {
        assert!(df2_graph_cache_admit_1366_ir(true, len));
        assert!(!df2_graph_cache_admit_1366_ir(false, len));
    }
    assert!(!df2_graph_cache_admit_1366_ir(true, 16));
    assert!(!df2_graph_cache_admit_1366_ir(true, 100));

    // 6. DFlash-2 merge block threads power-of-two warp-multiple invariant (`[32, 256]`).
    for n_chunks in 0..=64u64 {
        let th = df2_merge_block_threads_1366_ir(n_chunks);
        assert!(th == 32 || th == 64 || th == 128 || th == 256);
        assert!(th >= n_chunks.clamp(32, 256));
    }
}

#[test]
fn red_green_1366_tree_rope_and_row_mapping_parity() {
    // Exhaustive differential check for `q4_verify_rope_pos_1366_ir` and `q4_verify_tree_row_of_1366_ir`.
    for base_pos in [0u64, 17, 1024, 32768] {
        for eff_parent in 0..=4u64 {
            for eff_split_m in (eff_parent + 1)..=8u64 {
                for t in 0..16u64 {
                    let expected_rope = if t < eff_split_m {
                        base_pos + t
                    } else {
                        base_pos + eff_parent + 1 + (t - eff_split_m)
                    };
                    assert_eq!(
                        q4_verify_rope_pos_1366_ir(base_pos, t, eff_parent, eff_split_m),
                        expected_rope
                    );
                }
                for win_m in [false, true] {
                    for j in 0..=12u64 {
                        let expected_row = if win_m && j > eff_parent {
                            eff_split_m + (j - (eff_parent + 1))
                        } else {
                            j
                        };
                        assert_eq!(
                            q4_verify_tree_row_of_1366_ir(win_m, j, eff_parent, eff_split_m),
                            expected_row
                        );
                    }
                }
            }
        }
    }

    // Tree validity requires: !is_guided && !is_sampling && !allow_bitset && active_slot == 0
    // && split_parent + 1 < split_m && split_m < b.
    assert!(q4_verify_tree_valid_1366_ir(
        false, false, false, 0, 0, 2, 4
    ));
    assert!(!q4_verify_tree_valid_1366_ir(
        false, false, false, 0, 0, 1, 4
    )); // split_parent + 1 == split_m
    assert!(!q4_verify_tree_valid_1366_ir(
        true, false, false, 0, 0, 2, 4
    ));
    assert!(!q4_verify_tree_valid_1366_ir(
        false, true, false, 0, 0, 2, 4
    ));
    assert!(!q4_verify_tree_valid_1366_ir(
        false, false, true, 0, 0, 2, 4
    ));
    assert!(!q4_verify_tree_valid_1366_ir(
        false, false, false, 1, 0, 2, 4
    ));
    assert!(!q4_verify_tree_valid_1366_ir(
        false, false, false, 0, 1, 2, 4
    ));
    assert!(!q4_verify_tree_valid_1366_ir(
        false, false, false, 0, 0, 4, 4
    ));
    assert!(!q4_verify_tree_valid_1366_ir(
        false, false, false, 0, 0, 0, 4
    ));
}

#[test]
fn red_green_1366_df2_mtp_q38_dispatch_parity() {
    // 1. DFlash-2 tau regime classifier (0=fixed_k, 1=env, 2..=4=sampling, 5..=7=greedy).
    assert_eq!(df2_tau_regime_1366_ir(true, false, false, 3000), 0);
    assert_eq!(df2_tau_regime_1366_ir(false, true, false, 3000), 1);
    assert_eq!(df2_tau_regime_1366_ir(false, false, true, 3100), 2);
    assert_eq!(df2_tau_regime_1366_ir(false, false, true, 3000), 3);
    assert_eq!(df2_tau_regime_1366_ir(false, false, true, 1499), 4);
    assert_eq!(df2_tau_regime_1366_ir(false, false, false, 5000), 5);
    assert_eq!(df2_tau_regime_1366_ir(false, false, false, 2500), 6);
    assert_eq!(df2_tau_regime_1366_ir(false, false, false, 2499), 7);

    // 2. Qwen4 spec DFlash-2 k_mode selector (0=full, 1=spilled low-ema, 2=low-ema/sampling, 3=mid-ema).
    assert_eq!(q4_spec_df2_k_mode_1366_ir(true, 2, 100, false, 500), 0);
    assert_eq!(q4_spec_df2_k_mode_1366_ir(false, 2, 6, false, 849), 1);
    assert_eq!(q4_spec_df2_k_mode_1366_ir(false, 2, 6, false, 850), 2);
    assert_eq!(q4_spec_df2_k_mode_1366_ir(false, 0, 3, false, 1299), 2);
    assert_eq!(q4_spec_df2_k_mode_1366_ir(false, 0, 3, true, 2649), 2);
    assert_eq!(q4_spec_df2_k_mode_1366_ir(false, 0, 3, false, 2549), 3);
    assert_eq!(q4_spec_df2_k_mode_1366_ir(false, 0, 3, false, 2550), 0);
    assert_eq!(q4_spec_df2_k_mode_1366_ir(false, 0, 2, false, 500), 0);

    // 3. Suffix disambiguation take count (`n_hits == 1 || best_m >= second_m + 2 -> target_k`;
    //    near-tie -> `min(max_agree_tied, target_k)` when `>= 4`, else `0`).
    assert_eq!(q4_suffix_disambig_take_1366_ir(1, 10, 0, 0, 7), 7);
    assert_eq!(q4_suffix_disambig_take_1366_ir(3, 10, 8, 2, 7), 7); // best_m >= second_m + 2
    assert_eq!(q4_suffix_disambig_take_1366_ir(3, 10, 9, 4, 7), 4); // near-tie, agree >= 4
    assert_eq!(q4_suffix_disambig_take_1366_ir(3, 10, 9, 3, 7), 0); // near-tie, agree < 4 -> reject
    assert_eq!(q4_suffix_disambig_take_1366_ir(3, 10, 9, 10, 7), 7); // clamped to target_k

    // 4. Qwen4 MTP depth & n_init selectors.
    assert_eq!(q4_mtp_draft_n_init_1366_ir(true, 2500, 7), 1);
    assert_eq!(q4_mtp_draft_n_init_1366_ir(false, 1950, 7), 3);
    assert_eq!(q4_mtp_draft_n_init_1366_ir(false, 1400, 7), 2);
    assert_eq!(q4_mtp_draft_n_init_1366_ir(false, 1399, 7), 1);
    assert_eq!(q4_mtp_draft_n_init_1366_ir(false, 2500, 2), 2); // clamped by k
    assert_eq!(q4_mtp_draft_depth_from_prob_1366_ir(399), 1);
    assert_eq!(q4_mtp_draft_depth_from_prob_1366_ir(400), 2);

    // 5. Qwen4 cert_head eligibility, shared prefix split (0=none, 1=extend, 2=branch), and tree rescue.
    assert!(q4_vf_cert_head_eligible_1366_ir(false, true, 64));
    assert!(!q4_vf_cert_head_eligible_1366_ir(true, true, 64));
    assert!(!q4_vf_cert_head_eligible_1366_ir(false, false, 64));
    assert!(!q4_vf_cert_head_eligible_1366_ir(false, true, 0));
    assert_eq!(q4_spec_shared_prefix_split_1366_ir(3, 5, 3), 1); // extend MTP beyond df2
    assert_eq!(q4_spec_shared_prefix_split_1366_ir(2, 3, 5), 2); // fork branch
    assert_eq!(q4_spec_shared_prefix_split_1366_ir(3, 3, 5), 0); // shared_p == mtp_len -> no branch
    assert!(q4_spec_tree_rescue_counted_1366_ir(4, 7, true, 0));
    assert!(!q4_spec_tree_rescue_counted_1366_ir(4, 7, false, 3));
    assert!(q4_spec_tree_rescue_counted_1366_ir(7, 7, false, 1));
    assert!(!q4_spec_tree_rescue_counted_1366_ir(7, 7, true, 0));

    // 6. Qwen3.8 MTP sparse QSA threshold (`(pos + 1) / 4 > 512`, i.e. `pos >= 2051`) & accept loop bounds.
    assert!(!q38_mtp_qsa_use_sparse_1366_ir(0));
    assert!(!q38_mtp_qsa_use_sparse_1366_ir(2050));
    assert!(q38_mtp_qsa_use_sparse_1366_ir(2051));
    assert!(q38_spec_accept_continues_1366_ir(0, 4, true));
    assert!(!q38_spec_accept_continues_1366_ir(0, 4, false));
    assert!(!q38_spec_accept_continues_1366_ir(3, 4, true));
    assert!(!q38_spec_accept_continues_1366_ir(4, 4, true));
    assert!(!q38_spec_can_run_1366_ir(10, 10, false));
    assert!(!q38_spec_can_run_1366_ir(10, 3, true));
    assert!(q38_spec_can_run_1366_ir(10, 3, false));
}
