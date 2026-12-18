//! Issue `#1116`: Exhaustive Lean 4 `LowRustIR` == Rust parity & mutant-kill test for
//! `crates/leansonic-core/src/qwen4_mtp.rs`.

use std::collections::HashSet;

use leansonic_core::generated_low_ir::*;
use leansonic_core::generated_spec::*;

#[test]
fn red_green_1116_qwen4_mtp_ssot_parity_and_mutants() {
    // 1. SSOT constants parity with architectural invariants.
    assert_eq!(Q4_VERIFY_MAX_B_SSOT, 16);
    assert_eq!(Q4_VERIFY_FORWARD_WORDS_SSOT, 128 + Q4_VERIFY_MAX_B_SSOT + 4);
    assert_eq!(Q4_VERIFY_COMMIT_WORDS_SSOT, 1 + Q4_VERIFY_MAX_B_SSOT);
    assert_eq!(Q4_MTP_COMMIT_CHUNK_SSOT, 64);
    assert_eq!(Q4_MTP_COMMIT_BUF_CAP_SSOT, 4096);
    assert_eq!(Q4_MTP_GRAPH_KEY_TOKEN_MASK_SSOT, (1 << 20) - 1);
    assert_eq!(Q4_GUIDED_FEW_ALLOWED_MAX_T_969_SSOT, 64);
    assert_eq!(Q4_JSON_TOK_ARRAY_SSOT, 58);
    assert_eq!(Q4_JSON_TOK_NEWLINE_SSOT, 198);
    assert_eq!(Q4_JSON_TOK_SPACE_SSOT, 220);
    assert_eq!(Q4_JSON_TOK_QUOTE_AFTER_SPACE_SSOT, 328);
    assert_eq!(Q4_JSON_TOK_KEY_AFTER_SPACE_SSOT, 5046);
    assert_eq!(Q4_JSON_TOK_KEY_OPEN_SSOT, 4754);
    assert_eq!(Q4_JSON_TOK_KEY_END_SSOT, 763);

    // 2. Graph key injectivity, bit-exactness with legacy bit-or, and != i32::MIN.
    let mut keys = HashSet::new();
    let mask = Q4_MTP_GRAPH_KEY_TOKEN_MASK_SSOT;
    for forbid_id in [-1i32, 0, 42, 248_319] {
        for sk in [0usize, 32, 48, 64, 100, 127] {
            for sparse in [false, true] {
                for sampling in [false, true] {
                    let k_ir = mtp_graph_key_1116_ir(
                        (forbid_id & mask) as u64,
                        sk as u64,
                        sparse,
                        sampling,
                    ) as i32;
                    let k_legacy = (forbid_id & mask)
                        | ((sk as i32) << 20)
                        | (i32::from(sampling) << 27)
                        | (i32::from(sparse) << 30);
                    assert_eq!(k_ir, k_legacy, "graph key bit mismatch");
                    assert_ne!(k_ir, i32::MIN);
                    assert!(k_ir >= 0);
                    assert!(keys.insert(k_ir), "duplicate graph key {k_ir:#x}");
                }
            }
        }
    }

    // 3. Paired dispatch & q4_reuse_plan live <= 64 invariant across all b in 0..=16.
    for sh_ov in [false, true] {
        for use_sh in [false, true] {
            for wc in [false, true] {
                for aq6 in [false, true] {
                    for b in 0..=16u64 {
                        let fb8 = mtp_fast_b8_1116_ir(use_sh, wc, b);
                        let paired = mtp_paired_1116_ir(sh_ov, fb8, aq6, b);
                        if paired {
                            assert!(b <= 8, "paired must bound b <= 8 (got b={b})");
                            assert!(
                                mtp_reuse_plan_live_1116_ir(b, 8) <= 64,
                                "q4_reuse_plan live must be <= 64"
                            );
                        }
                    }
                }
            }
        }
    }

    // 4. Shortlist_k always < 128 and mode flag exact hex encoding.
    for aq6 in [false, true] {
        for tz in [false, true] {
            for ml in [false, true] {
                for pos in [0u64, 511, 512, 2048] {
                    let sk = mtp_shortlist_k_1116_ir(aq6, tz, ml, pos);
                    assert!(sk < 128);
                }
            }
        }
    }
    assert_eq!(mtp_shortlist_mode_flag_1116_ir(32), 0x1000_0000);
    assert_eq!(mtp_shortlist_mode_flag_1116_ir(48), 0x5000_0000);
    assert_eq!(mtp_shortlist_mode_flag_1116_ir(64), 0x3000_0000);
    assert_eq!(mtp_shortlist_mode_flag_1116_ir(100), 0x2000_0000);
    assert_eq!(mtp_shortlist_mode_flag_1116_ir(0), 0);

    // 5. Tree width clamp <= Q4_VERIFY_MAX_B (16) and Feedback backoff retry at idle >= 7.
    for w in 0..=32u64 {
        let cw = mtp_select_tree_clamp_width_1116_ir(w);
        assert!((1..=16).contains(&cw));
        assert!(mtp_select_tree_can_add_node_1116_ir(cw - 1, cw));
        assert!(!mtp_select_tree_can_add_node_1116_ir(cw, cw));
    }
    assert!(mtp_feedback_backoff_active_1116_ir(true, 0));
    assert!(mtp_feedback_backoff_active_1116_ir(true, 6));
    assert!(!mtp_feedback_backoff_active_1116_ir(true, 7));
    assert!(!mtp_feedback_backoff_active_1116_ir(false, 0));
    assert_eq!(mtp_feedback_next_idle_1116_ir(true, 6), 0);
    assert_eq!(mtp_feedback_next_idle_1116_ir(false, 6), 7);
    assert_eq!(mtp_feedback_width_1116_ir(true, true, true), 4);
    assert_eq!(mtp_feedback_width_1116_ir(true, false, true), 7);
    assert_eq!(mtp_feedback_width_1116_ir(true, false, false), 8);
    assert_eq!(mtp_feedback_width_1116_ir(false, false, true), 8);

    // 6. Few-allowed header & overflow guards (b * max_per_row <= 512).
    assert!(mtp_few_allowed_header_ok_1116_ir(8, 64));
    assert!(!mtp_few_allowed_header_ok_1116_ir(9, 64));
    assert!(!mtp_few_allowed_header_ok_1116_ir(8, 65));
    assert!(!mtp_few_allowed_header_ok_1116_ir(8, 1));
    assert!(mtp_few_allowed_overflow_1116_ir(65, 64, 100));
    assert!(mtp_few_allowed_overflow_1116_ir(10, 64, 512));
    assert!(!mtp_few_allowed_overflow_1116_ir(64, 64, 511));
}
