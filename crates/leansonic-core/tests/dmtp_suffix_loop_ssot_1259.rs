//! Differential parity & boundary tests for Self-SSOT Audit #10 (`#1259`):
//! Verifies that `qwen38_loop_adapter`, `qwen4_loop`, `qwen38_dmtp`, and `qwen38_suffix_drafter`
//! match the Lean 4 `DmtpSuffixLoopSsot1259.lean` single-location constants and `LowRustIR`
//! runtime guards with zero drift.

use leansonic_core::generated_low_ir::{
    q38_dmtp_clamp_max_k_1259_ir, q38_dmtp_reached_limit_1259_ir, q38_dmtp_ring_eff_lo_1259_ir,
    q38_dmtp_tail_first_1259_ir, q38_dmtp_tail_tap_cap_1259_ir, q38_dmtp_verify_k_cap_1259_ir,
    q38_loop_mirror_slot_valid_1259_ir, q38_loop_mirror_src_slot_1259_ir,
    q38_loop_physical_layer_1259_ir, q38_loop_state_slot_1259_ir, q38_loop_step_count_1259_ir,
    q4_loop_clamp_passes_1259_ir, q4_loop_kv_bytes_1259_ir, q4_loop_kv_scale_bytes_1259_ir,
    q4_loop_mixer_slot_1259_ir, q4_loop_pass_idx_1259_ir, q4_loop_physical_layer_1259_ir,
    q4_loop_state_slot_1259_ir, q4_loop_step_count_1259_ir, suffix_dirac_cap_1259_ir,
    suffix_dirac_clamp_max_cap_1259_ir, suffix_dirac_warmup_upper_1259_ir,
    suffix_streak_gated_cap_1259_ir, suffix_tier_1259_ir,
};
use leansonic_core::generated_spec::{
    Q38_DMTP_BLOCK_SSOT, Q38_DMTP_D_SSOT, Q38_DMTP_FF_SSOT, Q38_DMTP_KV_SSOT, Q38_DMTP_LAYERS_SSOT,
    Q38_DMTP_MASK_TOKEN_SSOT, Q38_DMTP_MAX_DF_PROPOSALS_SSOT, Q38_DMTP_QKV_SSOT, Q38_DMTP_Q_SSOT,
    Q38_DMTP_RANK_SSOT, Q38_DMTP_RING_SSOT, Q38_DMTP_TAPS_SSOT, Q38_DMTP_VOCAB_SSOT,
    Q38_DMTP_WINDOW_SSOT, Q38_LOOP_CODA_END_SSOT, Q38_LOOP_CODA_LEN_SSOT, Q38_LOOP_CODA_START_SSOT,
    Q38_LOOP_CORE_END_SSOT, Q38_LOOP_CORE_LEN_SSOT, Q38_LOOP_CORE_START_SSOT, Q38_LOOP_HC_D_SSOT,
    Q38_LOOP_TOTAL_LAYERS_SSOT, Q4_LOOP_CORE_END_SSOT, Q4_LOOP_CORE_LEN_SSOT,
    Q4_LOOP_CORE_START_SSOT, Q4_LOOP_D_SSOT, Q4_LOOP_HC_COUNT_SSOT, Q4_LOOP_HC_D_SSOT,
    Q4_LOOP_PF_CHUNK_CAP_SSOT, Q4_LOOP_RANK_SSOT, Q4_LOOP_TOTAL_LAYERS_SSOT,
    SUFFIX_COLD_PROBE_MAX_SSOT, SUFFIX_HIGH_M_MAX_SSOT, SUFFIX_HIGH_M_MIN_SSOT,
    SUFFIX_MAX_DRAFT_SSOT, SUFFIX_MAX_MATCH_SSOT,
};
use leansonic_core::qwen38_dmtp::{
    dmtp_ring_active_window, dmtp_tail_tap_cap, dmtp_tail_tap_window, DmtpAdaptivePolicy,
    Q38_DMTP_BLOCK, Q38_DMTP_D, Q38_DMTP_FF, Q38_DMTP_KV, Q38_DMTP_LAYERS, Q38_DMTP_MASK_TOKEN,
    Q38_DMTP_MAX_DF_PROPOSALS, Q38_DMTP_Q, Q38_DMTP_QKV, Q38_DMTP_RANK, Q38_DMTP_RING,
    Q38_DMTP_TAPS, Q38_DMTP_VOCAB, Q38_DMTP_WINDOW,
};
use leansonic_core::qwen38_loop_adapter::{
    build_loop_schedule, mirror_slot_for_pass1, AdaptiveHaltConfig, LoopPassesMode,
    Q38_LOOP_CODA_END, Q38_LOOP_CODA_LEN, Q38_LOOP_CODA_START, Q38_LOOP_CORE_END,
    Q38_LOOP_CORE_LEN, Q38_LOOP_CORE_START, Q38_LOOP_HC_D, Q38_LOOP_TOTAL_LAYERS,
};
use leansonic_core::qwen38_suffix_drafter::{
    suffix_tier, ContextMode, DiracSuffixScaler, DraftPolicy, SuffixDrafter, COLD_PROBE_MAX_SUFFIX,
    HIGH_M_SUFFIX_MAX, HIGH_M_SUFFIX_MIN, MAX_MATCH, MAX_SUFFIX_DRAFT,
};
use leansonic_core::qwen4_loop::{
    build_q4_loop_schedule, q4_mixer_slot_index, Qwen4LoopPassesMode, Q4_LOOP_CORE_END,
    Q4_LOOP_CORE_LEN, Q4_LOOP_CORE_START, Q4_LOOP_D, Q4_LOOP_HC_COUNT, Q4_LOOP_HC_D,
    Q4_LOOP_PF_CHUNK_CAP, Q4_LOOP_RANK, Q4_LOOP_TOTAL_LAYERS,
};

#[test]
fn ssot_1259_constants_match_lean_single_source_of_truth() {
    assert_eq!(Q38_LOOP_CORE_START, Q38_LOOP_CORE_START_SSOT);
    assert_eq!(Q38_LOOP_CORE_END, Q38_LOOP_CORE_END_SSOT);
    assert_eq!(Q38_LOOP_CORE_LEN, Q38_LOOP_CORE_LEN_SSOT);
    assert_eq!(Q38_LOOP_CODA_START, Q38_LOOP_CODA_START_SSOT);
    assert_eq!(Q38_LOOP_CODA_END, Q38_LOOP_CODA_END_SSOT);
    assert_eq!(Q38_LOOP_CODA_LEN, Q38_LOOP_CODA_LEN_SSOT);
    assert_eq!(Q38_LOOP_TOTAL_LAYERS, Q38_LOOP_TOTAL_LAYERS_SSOT);
    assert_eq!(Q38_LOOP_HC_D, Q38_LOOP_HC_D_SSOT);

    assert_eq!(Q4_LOOP_TOTAL_LAYERS, Q4_LOOP_TOTAL_LAYERS_SSOT);
    assert_eq!(Q4_LOOP_CORE_START, Q4_LOOP_CORE_START_SSOT);
    assert_eq!(Q4_LOOP_CORE_END, Q4_LOOP_CORE_END_SSOT);
    assert_eq!(Q4_LOOP_CORE_LEN, Q4_LOOP_CORE_LEN_SSOT);
    assert_eq!(Q4_LOOP_HC_COUNT, Q4_LOOP_HC_COUNT_SSOT);
    assert_eq!(Q4_LOOP_D, Q4_LOOP_D_SSOT);
    assert_eq!(Q4_LOOP_HC_D, Q4_LOOP_HC_D_SSOT);
    assert_eq!(Q4_LOOP_RANK, Q4_LOOP_RANK_SSOT);
    assert_eq!(Q4_LOOP_PF_CHUNK_CAP, Q4_LOOP_PF_CHUNK_CAP_SSOT);

    assert_eq!(Q38_DMTP_BLOCK, Q38_DMTP_BLOCK_SSOT);
    assert_eq!(Q38_DMTP_LAYERS, Q38_DMTP_LAYERS_SSOT);
    assert_eq!(Q38_DMTP_TAPS, Q38_DMTP_TAPS_SSOT);
    assert_eq!(Q38_DMTP_D, Q38_DMTP_D_SSOT);
    assert_eq!(Q38_DMTP_Q, Q38_DMTP_Q_SSOT);
    assert_eq!(Q38_DMTP_KV, Q38_DMTP_KV_SSOT);
    assert_eq!(Q38_DMTP_QKV, Q38_DMTP_QKV_SSOT);
    assert_eq!(Q38_DMTP_FF, Q38_DMTP_FF_SSOT);
    assert_eq!(Q38_DMTP_RANK, Q38_DMTP_RANK_SSOT);
    assert_eq!(Q38_DMTP_VOCAB, Q38_DMTP_VOCAB_SSOT);
    assert_eq!(Q38_DMTP_MASK_TOKEN, Q38_DMTP_MASK_TOKEN_SSOT);
    assert_eq!(Q38_DMTP_WINDOW, Q38_DMTP_WINDOW_SSOT);
    assert_eq!(Q38_DMTP_RING, Q38_DMTP_RING_SSOT);
    assert_eq!(Q38_DMTP_MAX_DF_PROPOSALS, Q38_DMTP_MAX_DF_PROPOSALS_SSOT);

    assert_eq!(MAX_SUFFIX_DRAFT, SUFFIX_MAX_DRAFT_SSOT);
    assert_eq!(MAX_MATCH, SUFFIX_MAX_MATCH_SSOT);
    assert_eq!(HIGH_M_SUFFIX_MIN, SUFFIX_HIGH_M_MIN_SSOT);
    assert_eq!(HIGH_M_SUFFIX_MAX, SUFFIX_HIGH_M_MAX_SSOT);
    assert_eq!(COLD_PROBE_MAX_SUFFIX, SUFFIX_COLD_PROBE_MAX_SSOT);
}

#[test]
fn ssot_1259_q38_and_q4_loop_schedules_match_lean_ir() {
    for passes in [1u32, 2] {
        let sched = build_loop_schedule(passes);
        assert_eq!(
            sched.len() as u64,
            q38_loop_step_count_1259_ir(passes as u64)
        );
        for (i, st) in sched.iter().enumerate() {
            assert_eq!(
                st.physical_layer as u64,
                q38_loop_physical_layer_1259_ir(passes as u64, i as u64)
            );
            assert_eq!(
                st.state_slot as u64,
                q38_loop_state_slot_1259_ir(passes as u64, i as u64)
            );
        }
    }
    for slot in 0..80usize {
        let expected = if q38_loop_mirror_slot_valid_1259_ir(slot as u64) {
            Some(q38_loop_mirror_src_slot_1259_ir(slot as u64) as usize)
        } else {
            None
        };
        assert_eq!(mirror_slot_for_pass1(slot), expected);
    }
    assert_eq!(LoopPassesMode::Auto.resolve(true), 2);
    assert_eq!(LoopPassesMode::Auto.resolve(false), 1);
    let cfg = AdaptiveHaltConfig {
        threshold: 0.0,
        ..Default::default()
    };
    assert_eq!(cfg.decide_token_passes(0.01), 2);

    for passes in [1u32, 2, 3] {
        let sched = build_q4_loop_schedule(passes);
        assert_eq!(
            sched.len() as u64,
            q4_loop_step_count_1259_ir(passes as u64)
        );
        for (i, st) in sched.iter().enumerate() {
            assert_eq!(
                st.physical_layer as u64,
                q4_loop_physical_layer_1259_ir(passes as u64, i as u64)
            );
            assert_eq!(
                st.state_slot as u64,
                q4_loop_state_slot_1259_ir(passes as u64, i as u64)
            );
            assert_eq!(
                st.pass_idx as u64,
                q4_loop_pass_idx_1259_ir(passes as u64, i as u64)
            );
        }
    }
    for l in 0..40usize {
        let ir = q4_loop_mixer_slot_1259_ir(l as u64) as usize;
        assert_eq!(q4_mixer_slot_index(l), (ir < 4).then_some(ir));
    }
    assert_eq!(q4_loop_clamp_passes_1259_ir(1), 2);
    assert_eq!(q4_loop_clamp_passes_1259_ir(9), 3);
    assert_eq!(q4_loop_kv_bytes_1259_ir(2, 1024), 1024 * 256);
    assert_eq!(q4_loop_kv_scale_bytes_1259_ir(0, 1024), 0);
    assert_eq!(Qwen4LoopPassesMode::Auto.resolve(true, 3).unwrap(), 3);
}

#[test]
fn ssot_1259_dmtp_and_suffix_bounds_match_lean_ir() {
    for w in [0usize, 1, 16, 512, 2048, 8192] {
        let cap = dmtp_tail_tap_cap(w);
        assert_eq!(cap as u64, q38_dmtp_tail_tap_cap_1259_ir(w as u64));
        assert!((16..=2048).contains(&cap));
    }
    for (cs, ce, te) in [(0usize, 1024, 4096), (2000, 3000, 4096), (3000, 4096, 4096)] {
        let (first, skip, take) = dmtp_tail_tap_window(cs, ce, te);
        assert_eq!(
            first as u64,
            q38_dmtp_tail_first_1259_ir(cs as u64, ce as u64, te as u64)
        );
        assert_eq!(skip, first - cs);
        assert_eq!(take, ce - first);
    }
    assert_eq!(
        dmtp_ring_active_window(10, 4096).0 as u64,
        q38_dmtp_ring_eff_lo_1259_ir(10, 4096)
    );
    assert_eq!(
        DmtpAdaptivePolicy::new(99, None).max_k_df as u64,
        q38_dmtp_clamp_max_k_1259_ir(99)
    );
    assert_eq!(q38_dmtp_verify_k_cap_1259_ir(7, 7, 1), 0);
    assert!(q38_dmtp_reached_limit_1259_ir(100, 100) <= Q38_DMTP_BLOCK_SSOT as u64);

    for m in 0..40usize {
        assert_eq!(suffix_tier(m) as u64, suffix_tier_1259_ir(m as u64));
        assert!(suffix_tier(m) < 4);
    }
    let mut pol = DraftPolicy::new(8);
    assert_eq!(
        pol.streak_gated_suffix_cap(10) as u64,
        suffix_streak_gated_cap_1259_ir(0, 2, 10)
    );
    pol.observe_context_hint(true);
    assert_eq!(pol.mode(), ContextMode::Prose);
    pol.observe_context_hint(true);
    assert_eq!(pol.mode(), ContextMode::Structured);

    let mut scaler = DiracSuffixScaler::new(999);
    assert_eq!(
        scaler.effective_cap(20, |_| 1.0) as u64,
        suffix_dirac_cap_1259_ir(0, 15, suffix_dirac_clamp_max_cap_1259_ir(999), 20)
    );
    scaler.observe(15, 15);
    assert_eq!(scaler.streak(), 1);
    assert_eq!(
        DiracSuffixScaler::warmup_buckets(160, 256, 4096)
            .last()
            .copied(),
        Some(161)
    );
    assert_eq!(suffix_dirac_warmup_upper_1259_ir(160, 256, 4096), 161);

    let mut d = SuffixDrafter::with_history(&[1, 2, 3, 4, 5, 1, 2, 3]);
    let (prop, anchor) = d.propose_with_anchor(&[], 5).unwrap();
    assert_eq!(prop.tokens, vec![4, 5, 1, 2, 3]);
    d.arm_cursor(anchor, prop.match_len);
    assert!(d.cursor().is_some());
}
