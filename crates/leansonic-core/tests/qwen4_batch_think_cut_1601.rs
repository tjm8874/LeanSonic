//! Unit & Exhaustive Differential Tests for `#1601`:
//! Qwen4 Continuous-Batch (`C=2..=4`) Pre-JSON Thinking DFlash-2 with Verified `</think>` Commit Cut.

use leansonic_core::blocks::gdn_qsa_moe::scan_batch_verify_prefix_1601;
use leansonic_core::generated_low_ir::{
    q4_batch_think_cut_is_boundary_1601_ir, q4_batch_think_cut_keep_1601_ir,
    q4_batch_think_spec_eligible_1601_ir,
};
use leansonic_core::qwen_bpe::{
    QWEN_TOK_ENDOFTEXT, QWEN_TOK_IM_END, QWEN_TOK_THINK_CLOSE, QWEN_TOK_THINK_OPEN,
};

#[test]
fn q4_batch_think_cut_1601_exhaustive_m2_to_m6_and_boundaries() {
    // 1. Exact boundary token classification
    assert!(q4_batch_think_cut_is_boundary_1601_ir(
        QWEN_TOK_THINK_CLOSE as u64
    ));
    assert!(q4_batch_think_cut_is_boundary_1601_ir(
        QWEN_TOK_IM_END as u64
    ));
    assert!(!q4_batch_think_cut_is_boundary_1601_ir(
        QWEN_TOK_ENDOFTEXT as u64
    ));
    assert!(!q4_batch_think_cut_is_boundary_1601_ir(
        QWEN_TOK_THINK_OPEN as u64
    ));
    assert!(!q4_batch_think_cut_is_boundary_1601_ir(42));

    // 2. Exhaustive enumeration across M = 2..=6 with 5 token classes x all 2^(M-1) draft matches
    //    (5^2*2 + 5^3*4 + 5^4*8 + 5^5*16 + 5^6*32 = 555,550 exact cases + M=7,8 targeted stress)
    let classes: [u32; 5] = [
        42,                   // normal thinking token
        QWEN_TOK_THINK_OPEN,  // <think>
        QWEN_TOK_THINK_CLOSE, // </think> -> boundary
        QWEN_TOK_IM_END,      // <|im_end|> -> boundary
        QWEN_TOK_ENDOFTEXT,   // <|endoftext|> -> continues in thinking!
    ];
    let mut total_cases = 0usize;
    let mut prevented_leaks = 0usize;
    for m in 2usize..=6 {
        let mut pred_total = 1usize;
        for _ in 0..m {
            pred_total *= classes.len();
        }
        let match_total = 1usize << (m - 1);
        let mut preds = vec![0i32; m];
        let mut toks = vec![0u32; m];
        for pi in 0..pred_total {
            let mut x = pi;
            let mut first_boundary: Option<usize> = None;
            for (j, slot_p) in preds.iter_mut().enumerate().take(m) {
                let tok = classes[x % classes.len()];
                x /= classes.len();
                *slot_p = tok as i32;
                if first_boundary.is_none() && q4_batch_think_cut_is_boundary_1601_ir(tok as u64) {
                    first_boundary = Some(j);
                }
            }
            for mask in 0..match_total {
                toks[0] = 999;
                for j in 0..(m - 1) {
                    let matched = ((mask >> j) & 1) != 0;
                    toks[j + 1] = if matched {
                        preds[j] as u32
                    } else {
                        // Distinct non-matching draft token (even if draft is </think>, it must be ignored!)
                        if (preds[j] as u32) == QWEN_TOK_THINK_CLOSE {
                            12345
                        } else {
                            QWEN_TOK_THINK_CLOSE
                        }
                    };
                }
                let (em_orig, k_orig) = scan_batch_verify_prefix_1601(&preds, &toks, false);
                let (em_cut, k_cut) = scan_batch_verify_prefix_1601(&preds, &toks, true);
                let expected_k = q4_batch_think_cut_keep_1601_ir(
                    k_orig as u64,
                    first_boundary.unwrap_or(0) as u64,
                    first_boundary.is_some(),
                ) as usize;
                assert_eq!(k_cut, expected_k, "m={m} pi={pi} mask={mask}");
                assert_eq!(em_cut.len(), k_cut);
                assert_eq!(&em_cut[..], &em_orig[..k_cut]);
                assert!((1..=m).contains(&k_cut));
                // Zero post-boundary leakage invariant: no token strictly before last in em_cut is a boundary
                for &t in &em_cut[..k_cut - 1] {
                    assert!(
                        !q4_batch_think_cut_is_boundary_1601_ir(t as u64),
                        "leaked post-boundary token in {em_cut:?}"
                    );
                }
                if k_cut < k_orig {
                    prevented_leaks += 1;
                }
                total_cases += 1;
            }
        }
    }
    assert_eq!(total_cases, 555_550);
    assert!(
        prevented_leaks > 50_000,
        "expected substantial prevented post-boundary leaks, got {prevented_leaks}"
    );

    // 3. Explicit M=8 example from #1601: [x, </think>, ...] with draft matching x and </think>
    let preds8 = [
        100i32,
        QWEN_TOK_THINK_CLOSE as i32,
        200,
        201,
        202,
        203,
        204,
        205,
    ];
    let toks8 = [77u32, 100, QWEN_TOK_THINK_CLOSE, 200, 201, 202, 203, 204];
    let (em_orig, k_orig) = scan_batch_verify_prefix_1601(&preds8, &toks8, false);
    let (em_cut, k_cut) = scan_batch_verify_prefix_1601(&preds8, &toks8, true);
    assert_eq!(k_orig, 8);
    assert_eq!(em_orig.len(), 8);
    assert_eq!(k_cut, 2);
    assert_eq!(em_cut, vec![100, QWEN_TOK_THINK_CLOSE]);

    // 4. Bonus row (j=7) hits </think>: commits all 8 rows and stops cleanly at </think>
    let preds_bonus = [
        100i32,
        101,
        102,
        103,
        104,
        105,
        106,
        QWEN_TOK_THINK_CLOSE as i32,
    ];
    let toks_bonus = [77u32, 100, 101, 102, 103, 104, 105, 106];
    let (em_b, k_b) = scan_batch_verify_prefix_1601(&preds_bonus, &toks_bonus, true);
    assert_eq!(k_b, 8);
    assert_eq!(*em_b.last().unwrap(), QWEN_TOK_THINK_CLOSE);

    // 5. Rejected draft containing </think> MUST NOT trigger cut when target predicts normal token
    let preds_rej = [100i32, 101, 102, 103];
    let toks_rej = [77u32, QWEN_TOK_THINK_CLOSE, 101, 102];
    let (em_r, k_r) = scan_batch_verify_prefix_1601(&preds_rej, &toks_rej, true);
    assert_eq!(k_r, 1);
    assert_eq!(em_r, vec![100]);
}

#[test]
fn q4_batch_think_spec_1601_eligibility_guards() {
    // Valid baseline: opt-in ON, guided, all thinking, greedy, DF2, no tool/static/slot masks, headroom, C=2..4, k=1..7
    for c in 2u64..=4 {
        for k in 1u64..=7 {
            assert!(q4_batch_think_spec_eligible_1601_ir(
                true, true, true, true, true, true, true, true, true, c, k
            ));
        }
    }
    // Every single guard must fail closed!
    assert!(!q4_batch_think_spec_eligible_1601_ir(
        false, true, true, true, true, true, true, true, true, 2, 7
    )); // default OFF
    assert!(!q4_batch_think_spec_eligible_1601_ir(
        true, false, true, true, true, true, true, true, true, 2, 7
    )); // unguided uses existing path
    assert!(!q4_batch_think_spec_eligible_1601_ir(
        true, true, false, true, true, true, true, true, true, 2, 7
    )); // any slot answering
    assert!(!q4_batch_think_spec_eligible_1601_ir(
        true, true, true, false, true, true, true, true, true, 2, 7
    )); // sampled (non-greedy)
    assert!(!q4_batch_think_spec_eligible_1601_ir(
        true, true, true, true, false, true, true, true, true, 2, 7
    )); // no DFlash-2
    assert!(!q4_batch_think_spec_eligible_1601_ir(
        true, true, true, true, true, false, true, true, true, 2, 7
    )); // tool enforcer active
    assert!(!q4_batch_think_spec_eligible_1601_ir(
        true, true, true, true, true, true, false, true, true, 2, 7
    )); // static bitset active
    assert!(!q4_batch_think_spec_eligible_1601_ir(
        true, true, true, true, true, true, true, false, true, 2, 7
    )); // slot forbid/allow mask active
    assert!(!q4_batch_think_spec_eligible_1601_ir(
        true, true, true, true, true, true, true, true, false, 2, 7
    )); // insufficient VRAM headroom
    assert!(!q4_batch_think_spec_eligible_1601_ir(
        true, true, true, true, true, true, true, true, true, 1, 7
    )); // C=1 solo untouched
    assert!(!q4_batch_think_spec_eligible_1601_ir(
        true, true, true, true, true, true, true, true, true, 5, 7
    )); // C=5 > 4
    assert!(!q4_batch_think_spec_eligible_1601_ir(
        true, true, true, true, true, true, true, true, true, 2, 0
    )); // k=0
    assert!(!q4_batch_think_spec_eligible_1601_ir(
        true, true, true, true, true, true, true, true, true, 2, 8
    )); // k=8 > 7
}
