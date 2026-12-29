//! Gate 3 / Gate 5 tests for Issue `#1635`:
//! Unstick Shallow-Depth (`k = 1..2`) Lock-In in `CurveKController` &
//! Zero-Extra-Row Bonus-Token Depth-2 Shadow Calibration (`TensorFold PR #12472`).

use leansonic_core::copy_drafter::suffix_policy::{CycleDrafts, DraftPolicy};
use leansonic_core::generated_low_ir::{
    curvek_depth_probe_interval_1635_ir, curvek_is_shallow_locked_1635_ir,
    curvek_next_probe_bucket_guard_1635_ir, curvek_shadow_depth_valid_1635_ir,
    curvek_should_depth_probe_1635_ir, mtp_shadow_depth2_eligible_1635_ir,
};
use leansonic_core::spec_curvek::{CurveKController, CurveKCostModel, CurveKSlotCurve};

#[test]
fn ssot_ir_curvek_shallow_probe_and_mtp_shadow_gate_1635() {
    assert_eq!(curvek_depth_probe_interval_1635_ir(), 12);
    assert!(!curvek_is_shallow_locked_1635_ir(0, 7));
    assert!(curvek_is_shallow_locked_1635_ir(1, 7));
    assert!(curvek_is_shallow_locked_1635_ir(2, 7));
    assert!(!curvek_is_shallow_locked_1635_ir(7, 7));
    assert!(!curvek_should_depth_probe_1635_ir(12, 11));
    assert!(curvek_should_depth_probe_1635_ir(12, 12));
    assert!(!curvek_should_depth_probe_1635_ir(0, 100));
    assert!(curvek_next_probe_bucket_guard_1635_ir(2, 1, 7));
    assert!(curvek_next_probe_bucket_guard_1635_ir(4, 2, 7));
    assert!(!curvek_next_probe_bucket_guard_1635_ir(8, 2, 7));
    assert!(!curvek_next_probe_bucket_guard_1635_ir(2, 2, 7));
    assert!(curvek_shadow_depth_valid_1635_ir(2, 8));
    assert!(!curvek_shadow_depth_valid_1635_ir(0, 8));
    assert!(!curvek_shadow_depth_valid_1635_ir(9, 8));

    assert!(mtp_shadow_depth2_eligible_1635_ir(1, 1, false, false, 3));
    assert!(!mtp_shadow_depth2_eligible_1635_ir(0, 1, false, false, 3));
    assert!(!mtp_shadow_depth2_eligible_1635_ir(2, 1, false, false, 3));
    assert!(!mtp_shadow_depth2_eligible_1635_ir(1, 0, false, false, 3));
    assert!(!mtp_shadow_depth2_eligible_1635_ir(1, 1, true, false, 3));
    assert!(!mtp_shadow_depth2_eligible_1635_ir(1, 1, false, true, 3));
    assert!(!mtp_shadow_depth2_eligible_1635_ir(1, 1, false, false, 1));
}

#[test]
fn red_green_curvek_escapes_shallow_k1_k2_lockin_on_prose_to_json_transition_1635() {
    // Use buckets `[0, 1, 2, 4, 7]` with MTP-like step costs so low deeper survival locks best_k = 1 or 2.
    let cost = CurveKCostModel::autoregressive_mtp(128, 5.5, false);
    let mut ctrl = CurveKController::new(1, &[0, 1, 2, 4, 7], cost);
    ctrl.depth_probe_interval = 6;

    // Phase 1 (prose dip): position 0 stays moderately acceptable (~0.60), while positions >= 1
    // collapse to near-zero (0.01) so argmax selects shallow `k = 1` or `k = 2`.
    for _ in 0..24 {
        ctrl.observe_slot(0, 7, 1);
    }
    let k_after_dip = ctrl.recommend_slot_k(0, 7);
    assert!(
        (1..=2).contains(&k_after_dip),
        "expected shallow lock-in k in 1..=2 after prose dip, got {k_after_dip}"
    );

    // Phase 2 (transition to high-acceptance JSON/code): every drafted token is accepted (`acc == k`).
    // Without #1635, a controller stuck with low deeper survival (`<= 0.25`) or conservative
    // continuation can remain trapped at `k = 1..2`. With #1635, periodic shallow probing MUST
    // climb to deeper buckets (`>= 4` and ultimately `7`) while staying strictly `<= cap = 7`!
    let mut max_k_seen = k_after_dip;
    let mut probed_above = false;
    for _ in 0..64 {
        let k = ctrl.recommend_slot_k(0, 7);
        assert!(k <= 7, "probe bucket must stay within CUDA Graph cap");
        if k > k_after_dip {
            probed_above = true;
        }
        max_k_seen = max_k_seen.max(k);
        // Simulate 100% structured-JSON acceptance for whichever `k` was drafted.
        ctrl.observe_slot(0, k, k);
    }
    assert!(
        probed_above,
        "CurveKController must probe above shallow lock-in {k_after_dip}"
    );
    assert!(
        max_k_seen >= 4,
        "CurveKController failed to recover from shallow lock-in (max_k_seen={max_k_seen})"
    );
}

#[test]
fn shadow_depth_curve_and_draft_policy_depth2_calibration_1635() {
    // 1. CurveKSlotCurve::observe_shadow_depth updates depth-2 cleanly while preserving monotonicity.
    let mut curve = CurveKSlotCurve::new();
    curve.survival[0] = 0.80;
    curve.survival[1] = 0.05;
    for _ in 0..20 {
        curve.observe_shadow_depth(2, true, 0.25);
    }
    assert!(
        curve.survival[1] > 0.70 && curve.survival[1] <= curve.survival[0],
        "shadow depth-2 must climb monotonically <= survival[0]: {:?}",
        &curve.survival[..3]
    );
    // Out-of-range depths are safe no-ops.
    let before = curve.survival;
    curve.observe_shadow_depth(0, false, 0.25);
    curve.observe_shadow_depth(99, false, 0.25);
    assert_eq!(curve.survival, before);

    // 2. DraftPolicy::observe_depth2_shadow lifts depth-2 probability from a depressed floor!
    let mut policy = DraftPolicy::new(3);
    // Force depth-2 down by observing misses at k=2 (conf = NAN -> mtp_depth[1] bucket).
    let mut d = CycleDrafts::default();
    d.mtp_confs.push(f32::NAN);
    d.mtp_confs.push(f32::NAN);
    for _ in 0..30 {
        policy.observe(&d, 1, 8.0);
    }
    let p_depressed = policy.mtp_p(1, f32::NAN);
    assert!(
        p_depressed < 0.20,
        "expected depressed depth-2 acceptance after misses, got {p_depressed}"
    );
    // Now calibrate depth-2 via zero-extra-row shadow hits (as if k=1 accepted & d2 == ver[1]).
    for _ in 0..30 {
        policy.observe_depth2_shadow(f32::NAN, true);
    }
    let p_recovered = policy.mtp_p(1, f32::NAN);
    assert!(
        p_recovered > 0.75,
        "expected depth-2 shadow calibration recovery > 0.75, got {p_recovered}"
    );
}
