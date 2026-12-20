//! Exhaustive differential & boundary parity tests for `MuseGlimmerSsotV370.lean`
//! (`generated_spec.rs` + `generated_low_ir.rs`).

use leansonic_core::generated_low_ir::{
    mg_cublas_tune_iters_v370_ir, mg_df2_adaptive_verify_k_v370_ir, mg_df2_bf16_splitk_v370_ir,
    mg_df2_bf16_use_splitk_v370_ir, mg_df2_bidir_alloc_rows_v370_ir, mg_df2_bidir_splits_v370_ir,
    mg_df2_ctx_ring_len_v370_ir, mg_df2_max_draft_rows_v370_ir, mg_df2_splitkv_align4_1272_ir,
    mg_df2_splitkv_base_splits_1272_ir, mg_df2_splitkv_block_tiles_1272_ir,
    mg_df2_splitkv_prune_eligible_1272_ir, mg_df2_splitkv_used_splits_1272_ir,
    mg_df2_tap_gather_rows_v370_ir, mg_df2_valid_slot_count_v370_ir,
    mg_df2_verify_y_blocks_v370_ir, mg_interleave_burst_steps_v370_ir, mg_is_long_prompt_v370_ir,
    mg_lt_pad16_v370_ir, mg_prefill_stop_after_last_kv_1262_ir,
    mg_should_defer_long_prompt_v370_ir, mg_solo_adaptive_select_bucket_1260_ir,
    mg_solo_verify_bucket_idx_1260_ir, mg_solo_verify_bucket_width_1260_ir,
    mg_use_b16_splitk2_v370_ir, mg_use_lt_forward_v370_ir, mg_use_lt_gemv_v370_ir,
    mg_use_lt_lm_head_1260_ir, mg_use_lt_swiglu_v370_ir, mg_use_solo_splitkv_verify_1260_ir,
    mg_use_solo_w4a4_fused_1260_ir,
};
use leansonic_core::generated_spec::{
    CUDA_R_16BF_SSOT, MG_CUBLAS_RTLD_NOW_SSOT, MG_CUBLAS_TUNE_MAX_ALGOS_SSOT,
    MG_CUBLAS_TUNE_WARMUP_ITERS_SSOT, MG_DF2_BATCH_LOGITS_CAP_SSOT, MG_DF2_BF16_PART_CAP_SSOT,
    MG_DF2_BIDIR_MIN_SLOTS_SSOT, MG_DF2_BLOCK_SSOT, MG_DF2_DYN_DIM_SSOT, MG_DF2_KV_DIM_SSOT,
    MG_DF2_N_DRAFT_SSOT, MG_DF2_Q_DIM_SSOT, MG_D_SSOT, MG_FUSED_GATE_UP_DIM_SSOT,
    MG_FUSED_QKVG_DIM_SSOT, MG_INTER_SSOT, MG_KV_DIM_SSOT,
    MG_LONG_PROMPT_INTERLEAVE_THRESHOLD_SSOT, MG_MAX_CHUNK_SSOT, MG_MLP_MID_LT_ROWS_SSOT,
    MG_NORM_BUF_ROWS_SSOT, MG_Q_DIM_SSOT, MG_SOLO_ADAPTIVE_MIN_POS_SSOT,
    MG_SOLO_VERIFY_BUCKETS_SSOT, MG_SWA_RING_CAP_SSOT, MG_VOCAB_SSOT, MG_X1_SCRATCH_ROWS_SSOT,
};
use leansonic_core::muse_glimmer_gpu::{
    plan_batched_df2_splitkv_splits, BatchedDf2SplitKvMode, SoloAdaptiveVerifyController,
};

#[test]
fn v370_fused_geometry_and_slim_scratch_ssot() {
    assert_eq!(MG_Q_DIM_SSOT, 4096);
    assert_eq!(MG_KV_DIM_SSOT, 256);
    assert_eq!(MG_Q_DIM_SSOT % 128, 0);
    assert_eq!(MG_KV_DIM_SSOT % 128, 0);
    assert_eq!(MG_INTER_SSOT % 128, 0);
    assert_eq!(
        MG_FUSED_QKVG_DIM_SSOT,
        MG_Q_DIM_SSOT + 2 * MG_KV_DIM_SSOT + MG_Q_DIM_SSOT
    );
    assert_eq!(MG_FUSED_QKVG_DIM_SSOT, 8704);
    assert_eq!(MG_FUSED_GATE_UP_DIM_SSOT, 2 * MG_INTER_SSOT);
    assert_eq!(MG_FUSED_GATE_UP_DIM_SSOT, 39_936);

    assert_eq!(MG_DF2_Q_DIM_SSOT, 4096);
    assert_eq!(MG_DF2_KV_DIM_SSOT, 1024);
    assert_eq!(MG_DF2_BATCH_LOGITS_CAP_SSOT, 64);
    assert_eq!(
        MG_DF2_BF16_PART_CAP_SSOT,
        13 * MG_DF2_BLOCK_SSOT * MG_DF2_DYN_DIM_SSOT
    );
    assert_eq!(MG_DF2_BF16_PART_CAP_SSOT, 346_112);
    assert_eq!(MG_DF2_BIDIR_MIN_SLOTS_SSOT, 8);

    assert_eq!(MG_X1_SCRATCH_ROWS_SSOT, 32);
    assert_eq!(MG_NORM_BUF_ROWS_SSOT, 64);
    assert_eq!(MG_MLP_MID_LT_ROWS_SSOT, 64);
    assert_eq!(CUDA_R_16BF_SSOT, 14);
    assert_eq!(MG_CUBLAS_RTLD_NOW_SSOT, 2);
    assert_eq!(MG_CUBLAS_TUNE_MAX_ALGOS_SSOT, 8);
    assert_eq!(MG_CUBLAS_TUNE_WARMUP_ITERS_SSOT, 2);
    assert_eq!(MG_LONG_PROMPT_INTERLEAVE_THRESHOLD_SSOT, 512);
}

#[test]
fn v370_batched_df2_adaptive_verify_k_and_scratch_safety() {
    for c in 1u64..=16 {
        let k = mg_df2_adaptive_verify_k_v370_ir(c);
        assert!(k >= 4 && k <= MG_DF2_BLOCK_SSOT as u64 && k.is_multiple_of(4));
        assert!(
            c * k <= MG_DF2_BATCH_LOGITS_CAP_SSOT as u64,
            "C={c} * verify_k={k} exceeds 64-row logits cap"
        );
        let max_draft = mg_df2_max_draft_rows_v370_ir(c);
        assert!(
            c * (k - 1) <= max_draft,
            "C={c} draft rows exceed max_draft={max_draft}"
        );
        let y_blocks = mg_df2_verify_y_blocks_v370_ir(c, k);
        assert!(y_blocks >= 1 && y_blocks <= 2 * c);
        let sp = mg_df2_bidir_splits_v370_ir(c);
        let alloc_rows = mg_df2_bidir_alloc_rows_v370_ir(c);
        assert!((1..=8).contains(&sp));
        assert!(
            sp * c * (MG_DF2_BLOCK_SSOT as u64) <= alloc_rows,
            "C={c} splits={sp} exceeds bidir alloc_rows={alloc_rows}"
        );
        assert!(mg_df2_valid_slot_count_v370_ir(c, 16));
        assert!(!mg_df2_valid_slot_count_v370_ir(0, 16));
        assert!(!mg_df2_valid_slot_count_v370_ir(17, 16));
    }
    assert_eq!(mg_df2_adaptive_verify_k_v370_ir(1), 16);
    assert_eq!(mg_df2_adaptive_verify_k_v370_ir(4), 16);
    assert_eq!(mg_df2_adaptive_verify_k_v370_ir(5), 8);
    assert_eq!(mg_df2_adaptive_verify_k_v370_ir(8), 8);
    assert_eq!(mg_df2_adaptive_verify_k_v370_ir(9), 4);
    assert_eq!(mg_df2_adaptive_verify_k_v370_ir(16), 4);
    assert_eq!(mg_df2_max_draft_rows_v370_ir(1), MG_DF2_N_DRAFT_SSOT as u64);
    assert_eq!(mg_df2_max_draft_rows_v370_ir(2), 64);
    assert_eq!(mg_df2_tap_gather_rows_v370_ir(1), 1);
    assert_eq!(mg_df2_tap_gather_rows_v370_ir(2), 64);
}

#[test]
fn v370_hybrid_blackwell_cublaslt_dispatch_and_splitk_bounds() {
    let cap = MG_MAX_CHUNK_SSOT as u64;
    let prefill_cap = 1024u64;
    // C=1 verify16 (B=16, batched_slots=false) MUST preserve 2-term b16 in transformer layers,
    // while enabling cuBLASLt NVFP4 for lm_head (M=202048) and skipping tiny M<=1024 K/V.
    assert!(!mg_use_lt_forward_v370_ir(false, 0, 16, cap));
    assert!(mg_use_lt_forward_v370_ir(false, 0, 64, cap));
    assert!(!mg_use_lt_forward_v370_ir(false, 0, 1024, cap));
    assert!(mg_use_lt_forward_v370_ir(false, 0, 1024, prefill_cap));
    // Multi-slot batched DFlash-2 (batched_block > 1, B >= 32) enables fused cuBLASLt QKVG + GateUp.
    assert!(mg_use_lt_forward_v370_ir(true, 16, 32, cap));
    assert!(mg_use_lt_forward_v370_ir(true, 16, 64, cap));
    assert!(mg_use_lt_forward_v370_ir(true, 4, 64, cap));
    assert!(!mg_use_lt_forward_v370_ir(true, 1, 16, cap));

    assert!(mg_use_lt_gemv_v370_ir(
        15,
        MG_VOCAB_SSOT as u64,
        MG_D_SSOT as u64,
        cap
    ));
    assert!(mg_use_lt_gemv_v370_ir(
        16,
        MG_VOCAB_SSOT as u64,
        MG_D_SSOT as u64,
        cap
    ));
    assert!(!mg_use_lt_gemv_v370_ir(16, 4096, MG_D_SSOT as u64, cap));
    assert!(mg_use_lt_gemv_v370_ir(32, 4096, MG_D_SSOT as u64, cap));
    assert!(!mg_use_lt_gemv_v370_ir(64, 1024, MG_D_SSOT as u64, cap));

    assert!(!mg_use_lt_swiglu_v370_ir(
        16,
        MG_INTER_SSOT as u64,
        MG_D_SSOT as u64,
        cap
    ));
    assert!(mg_use_lt_swiglu_v370_ir(
        32,
        MG_INTER_SSOT as u64,
        MG_D_SSOT as u64,
        cap
    ));

    // b16 split-K=2 is strictly disjoint from cuBLASLt and requires B < 32 & 2*B <= chunk_cap.
    assert!(mg_use_b16_splitk2_v370_ir(true, false, 16, cap));
    assert!(!mg_use_b16_splitk2_v370_ir(true, true, 16, cap));
    assert!(!mg_use_b16_splitk2_v370_ir(true, false, 32, cap));

    for b in 0u64..=1024 {
        let p = mg_lt_pad16_v370_ir(b);
        assert!(p >= b && p.is_multiple_of(16) && p < b + 16);
    }

    // DFlash-2 BF16 Split-K partial buffer capacity bound across all shapes.
    assert!(mg_df2_bf16_use_splitk_v370_ir(MG_D_SSOT as u64));
    assert!(!mg_df2_bf16_use_splitk_v370_ir(65));
    for m in [256u64, 512, 1024, 1664, 4096] {
        for b in [1u64, 15, 16, 32, 60, 64, 128, 256] {
            let sk = mg_df2_bf16_splitk_v370_ir(m, MG_D_SSOT as u64, b);
            assert!((1..=13).contains(&sk));
            if sk > 1 {
                assert!(sk * b * m <= MG_DF2_BF16_PART_CAP_SSOT as u64);
            }
        }
    }

    assert_eq!(mg_df2_ctx_ring_len_v370_ir(0), 0);
    assert_eq!(mg_df2_ctx_ring_len_v370_ir(1024), 1024);
    assert_eq!(
        mg_df2_ctx_ring_len_v370_ir(131_072),
        MG_SWA_RING_CAP_SSOT as u64
    );

    assert_eq!(mg_cublas_tune_iters_v370_ir(MG_VOCAB_SSOT as u64, 1), 4);
    assert_eq!(mg_cublas_tune_iters_v370_ir(8704, 10), 20);
    assert_eq!(mg_cublas_tune_iters_v370_ir(39_936, 2), 8);
}

#[test]
fn v370_interleaved_long_prompt_scheduler_guarantees() {
    assert!(!mg_is_long_prompt_v370_ir(512));
    assert!(mg_is_long_prompt_v370_ir(513));
    assert!(mg_is_long_prompt_v370_ir(16_384));

    // Short prompts (<= 512 tok) are NEVER deferred even after a long prompt is admitted.
    for len in [0u64, 1, 165, 512] {
        assert!(!mg_should_defer_long_prompt_v370_ir(false, len));
        assert!(!mg_should_defer_long_prompt_v370_ir(true, len));
    }
    // Second queued long prompt (> 512 tok) is deferred until after the next decode tick.
    assert!(!mg_should_defer_long_prompt_v370_ir(false, 513));
    assert!(mg_should_defer_long_prompt_v370_ir(true, 513));
    assert!(mg_should_defer_long_prompt_v370_ir(true, 65_536));

    // Non-spec header flush burst is 6 iff all three conditions hold, else 1.
    assert_eq!(mg_interleave_burst_steps_v370_ir(true, true, true), 6);
    assert_eq!(mg_interleave_burst_steps_v370_ir(false, true, true), 1);
    assert_eq!(mg_interleave_burst_steps_v370_ir(true, false, true), 1);
    assert_eq!(mg_interleave_burst_steps_v370_ir(true, true, false), 1);
}

#[test]
fn issue_1262_prefill_stop_after_last_kv_safety_guards() {
    // Only fires at exact Layer 51 when explicitly opted in by non-final single-slot prefill.
    assert!(mg_prefill_stop_after_last_kv_1262_ir(
        true, false, false, false, 51
    ));
    // Never fires on any earlier layer 0..51 (including all DFlash-2 tap layers 1,13,25,37,49) or out-of-range.
    for l in 0u64..=60 {
        let stop = mg_prefill_stop_after_last_kv_1262_ir(true, false, false, false, l);
        assert_eq!(stop, l == 51, "unexpected early stop at layer {l}");
    }
    for tap in [1u64, 13, 25, 37, 49] {
        assert!(!mg_prefill_stop_after_last_kv_1262_ir(
            true, false, false, false, tap
        ));
    }
    // Never inferred from `!run_lm_head` alone (solo verify / batched verify / final chunk / BasinKV).
    assert!(!mg_prefill_stop_after_last_kv_1262_ir(
        false, false, false, false, 51
    ));
    assert!(!mg_prefill_stop_after_last_kv_1262_ir(
        true, true, false, false, 51
    ));
    assert!(!mg_prefill_stop_after_last_kv_1262_ir(
        true, false, true, false, 51
    ));
    assert!(!mg_prefill_stop_after_last_kv_1262_ir(
        true, false, false, true, 51
    ));
}

#[test]
fn issue_1260_solo_adaptive_verify_buckets_and_controller() {
    assert_eq!(MG_SOLO_ADAPTIVE_MIN_POS_SSOT, 8192);
    assert_eq!(MG_SOLO_VERIFY_BUCKETS_SSOT, 4);
    let expected = [2u64, 4, 8, 16];
    for (i, &w) in expected.iter().enumerate() {
        assert_eq!(mg_solo_verify_bucket_width_1260_ir(i as u64), w);
        assert_eq!(mg_solo_verify_bucket_idx_1260_ir(w), i as u64);
        assert!(mg_use_solo_splitkv_verify_1260_ir(w, true));
        assert!(mg_use_solo_splitkv_verify_1260_ir(w, false));
        assert!(mg_use_solo_w4a4_fused_1260_ir(w));
        assert!(mg_use_lt_lm_head_1260_ir(
            w,
            MG_VOCAB_SSOT as u64,
            MG_D_SSOT as u64,
            MG_MAX_CHUNK_SSOT as u64
        ));
    }
    // Single-row b==1 preserves global Split-KV and non-fused GEMV.
    assert!(mg_use_solo_splitkv_verify_1260_ir(1, true));
    assert!(!mg_use_solo_splitkv_verify_1260_ir(1, false));
    assert!(!mg_use_solo_w4a4_fused_1260_ir(1));

    // Short-context guard (`pos < 8192`) ALWAYS forces bucket 3 (k = 16) regardless of rates.
    for pos in [0u64, 165, 2048, 8191] {
        assert_eq!(
            mg_solo_adaptive_select_bucket_1260_ir(pos, 9_999_999, 1, 1, 1),
            3
        );
    }
    // Long-context (`pos >= 8192`) picks exact argmax (ties favor wider bucket).
    assert_eq!(
        mg_solo_adaptive_select_bucket_1260_ir(8192, 500, 400, 300, 200),
        0
    );
    assert_eq!(
        mg_solo_adaptive_select_bucket_1260_ir(65_536, 400, 500, 300, 200),
        1
    );
    assert_eq!(
        mg_solo_adaptive_select_bucket_1260_ir(131_072, 200, 300, 500, 400),
        2
    );
    assert_eq!(
        mg_solo_adaptive_select_bucket_1260_ir(131_072, 500, 500, 500, 500),
        3
    );

    // Controller Red->Green behavior:
    let mut ctrl = SoloAdaptiveVerifyController::new_for_test(110, true, None);
    let low_probs = [0.08f32; 15];
    let high_probs = [0.95f32; 15];
    // Short context never reads probs and always selects bucket 3 (k=16).
    assert!(!ctrl.should_read_probs(4096));
    assert_eq!(ctrl.select_bucket(4096, &low_probs), 3);
    // Long context reads probs, picks narrow bucket (k=2) for low probs and wide (k=16) for high probs.
    assert!(ctrl.should_read_probs(65_536));
    assert_eq!(ctrl.select_bucket(65_536, &low_probs), 0);
    assert_eq!(ctrl.select_bucket(131_072, &high_probs), 3);
    // Graph capture latency MUST be excluded from timing model!
    let before = ctrl.estimate_step_ms(0, 65_536);
    ctrl.observe(0, 65_536, &low_probs, 0, 250.0, true);
    assert_eq!(ctrl.skipped_capture_obs, 1);
    assert!((ctrl.estimate_step_ms(0, 65_536) - before).abs() < 1e-9);
    // Non-capture observation updates timing model cleanly.
    ctrl.observe(0, 65_536, &low_probs, 0, 18.7, false);
    assert!(ctrl.estimate_step_ms(0, 65_536) < 25.0);
}

#[test]
fn issue_1272_batched_df2_splitkv_pruning_invariance_and_counterexample() {
    // 1. Static table verification from Issue #1272
    assert_eq!(
        plan_batched_df2_splitkv_splits(
            110,
            16,
            false,
            &[155, 155, 155, 155],
            BatchedDf2SplitKvMode::FullBase
        ),
        (14, 14)
    );
    assert_eq!(
        plan_batched_df2_splitkv_splits(
            110,
            16,
            false,
            &[155, 155, 155, 155],
            BatchedDf2SplitKvMode::SimpleCap
        ),
        (3, 3)
    );
    assert_eq!(
        plan_batched_df2_splitkv_splits(
            110,
            16,
            false,
            &[155, 155, 155, 155],
            BatchedDf2SplitKvMode::PrunedExact
        ),
        (3, 3)
    );
    assert_eq!(
        plan_batched_df2_splitkv_splits(
            82,
            16,
            false,
            &[155, 155, 155, 155],
            BatchedDf2SplitKvMode::FullBase
        ),
        (11, 11)
    );
    assert_eq!(
        plan_batched_df2_splitkv_splits(
            82,
            16,
            false,
            &[155, 155, 155, 155],
            BatchedDf2SplitKvMode::PrunedExact
        ),
        (3, 3)
    );
    assert_eq!(
        plan_batched_df2_splitkv_splits(110, 4, false, &[153; 16], BatchedDf2SplitKvMode::FullBase),
        (7, 7)
    );
    assert_eq!(
        plan_batched_df2_splitkv_splits(
            110,
            4,
            false,
            &[153; 16],
            BatchedDf2SplitKvMode::PrunedExact
        ),
        (3, 3)
    );
    // T > S case where PrunedExact strictly improves over SimpleCap (B = 16/28, D = 11/22)!
    assert_eq!(
        plan_batched_df2_splitkv_splits(
            110,
            16,
            false,
            &[4096, 4096],
            BatchedDf2SplitKvMode::FullBase
        ),
        (28, 16)
    );
    assert_eq!(
        plan_batched_df2_splitkv_splits(
            110,
            16,
            false,
            &[4096, 4096],
            BatchedDf2SplitKvMode::SimpleCap
        ),
        (28, 16)
    );
    assert_eq!(
        plan_batched_df2_splitkv_splits(
            110,
            16,
            false,
            &[4096, 4096],
            BatchedDf2SplitKvMode::PrunedExact
        ),
        (22, 11)
    );
    // 4-aligned D4 rounds `U` up to a multiple of 4 clamped to `S` (`U <= S'' <= S`):
    assert_eq!(
        plan_batched_df2_splitkv_splits(
            110,
            16,
            false,
            &[155, 155, 155, 155],
            BatchedDf2SplitKvMode::PrunedAlign4
        ),
        (4, 4)
    );
    assert_eq!(
        plan_batched_df2_splitkv_splits(
            110,
            16,
            false,
            &[4096, 4096],
            BatchedDf2SplitKvMode::PrunedAlign4
        ),
        (24, 12)
    );
    assert_eq!(
        plan_batched_df2_splitkv_splits(
            110,
            16,
            false,
            &[1000, 4096],
            BatchedDf2SplitKvMode::PrunedAlign4
        ),
        (24, 16)
    );

    // 2. Mixed-length counterexample from Issue #1272 (`C=2, k=16, SWA, S=16, spos=[1000, 4096]`):
    //    slot 0 has T=16, P=1, U=16; slot 1 has T=33, P=3, U=11. Common S' MUST stay 16 (not 11)!
    let (s_full, s_swa) = plan_batched_df2_splitkv_splits(
        110,
        16,
        false,
        &[1000, 4096],
        BatchedDf2SplitKvMode::PrunedExact,
    );
    assert_eq!(s_swa, 16);
    assert_eq!(s_full, 22);

    // 3. Eligibility guards: C=1, BasinKV=true, unknown verify_k, negative pos -> exact base S
    assert!(!mg_df2_splitkv_prune_eligible_1272_ir(1, 16, false));
    assert!(!mg_df2_splitkv_prune_eligible_1272_ir(4, 16, true));
    assert!(!mg_df2_splitkv_prune_eligible_1272_ir(4, 12, false));
    assert!(!mg_df2_splitkv_prune_eligible_1272_ir(17, 4, false));
    assert_eq!(
        plan_batched_df2_splitkv_splits(110, 16, false, &[155], BatchedDf2SplitKvMode::PrunedExact),
        plan_batched_df2_splitkv_splits(110, 16, false, &[155], BatchedDf2SplitKvMode::FullBase)
    );
    assert_eq!(
        plan_batched_df2_splitkv_splits(
            110,
            16,
            true,
            &[155, 155, 155, 155],
            BatchedDf2SplitKvMode::PrunedExact
        ),
        plan_batched_df2_splitkv_splits(
            110,
            16,
            true,
            &[155, 155, 155, 155],
            BatchedDf2SplitKvMode::FullBase
        )
    );
    assert_eq!(
        plan_batched_df2_splitkv_splits(
            110,
            16,
            false,
            &[-1, 155],
            BatchedDf2SplitKvMode::PrunedExact
        ),
        plan_batched_df2_splitkv_splits(
            110,
            16,
            false,
            &[-1, 155],
            BatchedDf2SplitKvMode::FullBase
        )
    );

    // 4. Exhaustive arithmetic invariance: T=1..=2048, S=1..=64 (131,072 pairs):
    //    For every S' in [U..=S], ceil_div(T, S') == ceil_div(T, S) == P, and every s >= S' has s*P >= T.
    let mut strictly_smaller_than_simple = 0usize;
    for t in 1u64..=2048 {
        for s in 1u64..=64 {
            let p = t.div_ceil(s);
            let u = mg_df2_splitkv_used_splits_1272_ir(t, s);
            let u4 = mg_df2_splitkv_align4_1272_ir(u, s);
            assert!(1 <= u && u <= s && u <= t);
            assert!(u <= u4 && u4 <= s);
            assert_eq!(t.div_ceil(u4), p, "D4 changed P for T={t} S={s} S''={u4}");
            assert!(
                u4 * p >= t,
                "D4 pruned non-empty split for T={t} S={s} S''={u4}"
            );
            if u < s.min(t) {
                strictly_smaller_than_simple += 1;
            }
            for sp in u..=s {
                assert_eq!(t.div_ceil(sp), p, "P changed for T={t} S={s} S'={sp}");
                assert!(
                    sp * p >= t,
                    "non-empty split pruned for T={t} S={s} S'={sp}"
                );
            }
        }
    }
    assert_eq!(strictly_smaller_than_simple, 38_235);

    // 5. Verify exact block tile match with CUDA kernel formula across SWA & Global boundaries.
    for is_full in [false, true] {
        for &w in &[4u64, 8] {
            for q in [
                0u64, 55, 56, 63, 64, 155, 2040, 2046, 2047, 2048, 2049, 4096, 16384,
            ] {
                let q_last = q + w - 1;
                let t_start_all = if !is_full && q + 1 > 2048 {
                    q + 1 - 2048
                } else {
                    0
                };
                let total_kv = (q_last + 1) - t_start_all;
                let cuda_tiles = (total_kv + 63) >> 6;
                assert_eq!(
                    mg_df2_splitkv_block_tiles_1272_ir(q, w, is_full),
                    cuda_tiles,
                    "tile mismatch is_full={is_full} w={w} q={q}"
                );
            }
        }
    }

    // 6. Verify `mg_df2_splitkv_base_splits_1272_ir` matches legacy formula identically.
    for sm in [82u64, 110, 170] {
        for c in 1u64..=16 {
            let k = mg_df2_adaptive_verify_k_v370_ir(c);
            let b = c * k;
            let y = mg_df2_verify_y_blocks_v370_ir(c, k);
            for is_full in [false, true] {
                let cap = ((64 * 16) / b).min(if is_full { 64 } else { 16 });
                let legacy = (sm * 2).div_ceil(2 * y).clamp(1, cap);
                assert_eq!(
                    mg_df2_splitkv_base_splits_1272_ir(sm, y, b, is_full),
                    legacy
                );
            }
        }
    }
}
