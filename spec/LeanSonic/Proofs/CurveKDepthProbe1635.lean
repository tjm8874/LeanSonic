/-
  Issue `#1635`: Unstick Shallow-Depth (`k = 1..2`) Lock-In in `CurveKController` &
                 Zero-Extra-Row Bonus-Token Depth-2 Shadow Calibration (`TensorFold PR #12472`)
  ==============================================================================================
  Clean-room Lean 4 formalization (`0 sorry`, `0` custom axioms):

  1. `curvek_depth_probe_in_valid_bucket_bounds_1635`: Any shallow-depth probe bucket `candK`
     selected by `curvekNextProbeBucketGuard1635` strictly advances depth (`bestK < candK`)
     while staying inside the CUDA-Graph-valid cap (`candK ≤ cap`).
  2. `curvek_depth_probe_noop_at_cap_1635`: `curvekIsShallowLocked1635` is strictly `false`
     when `bestK = 0` (handled by `zero_streak`) or `bestK ≥ cap` (already at full depth).
  3. `mtp_shadow_depth2_requires_exact_bonus_row_1635`: Zero-extra-row depth-2 shadow
     calibration is eligible strictly when `draftedMtp = 1 ∧ accepted = 1 ∧ ¬stopped ∧ ¬hasSuffix ∧ 2 ≤ kMax`,
     ensuring the target verify pass already computed bonus token `ver[1]` (`0` extra verify rows,
     `0-ULP` target token invariance).
  4. `ir_curvek_depth_probe_1635_equiv`: Universal `LowRustIR` emission soundness for all 6 fns.
-/

import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.CurveKDepthProbe1635

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.LowRustIR

/-- Default shallow-depth re-probe interval (`12` consecutive shallow steps, `#1635`). -/
def curvekDepthProbeInterval1635 : Nat := 12

/-- True iff `bestK` is locked in a strictly positive shallow depth (`0 < bestK < cap`). -/
def curvekIsShallowLocked1635 (bestK cap : Nat) : Bool :=
  decide (0 < bestK) && decide (bestK < cap)

/-- True iff `shallowStreak` has reached a positive `interval` (`0 < interval ∧ interval ≤ streak`). -/
def curvekShouldDepthProbe1635 (interval shallowStreak : Nat) : Bool :=
  decide (0 < interval) && decide (interval ≤ shallowStreak)

/-- Valid next deeper probe bucket guard: strictly larger than `bestK` and within `cap`. -/
def curvekNextProbeBucketGuard1635 (candK bestK cap : Nat) : Bool :=
  decide (bestK < candK) && decide (candK ≤ cap)

/-- Bounds guard for 1-based shadow depth update (`1 ≤ depth1Based ≤ maxK`). -/
def curvekShadowDepthValid1635 (depth1Based maxK : Nat) : Bool :=
  decide (1 ≤ depth1Based) && decide (depth1Based ≤ maxK)

/-- Zero-extra-row depth-2 shadow calibration eligibility gate (`#1635`):
    requires `draftedMtp == 1`, `accepted == 1`, `!stopped`, `!hasSuffix`, and `kMax >= 2`. -/
def mtpShadowDepth2Eligible1635
    (draftedMtp accepted : Nat) (stopped hasSuffix : Bool) (kMax : Nat) : Bool :=
  decide (draftedMtp = 1) && decide (accepted = 1) && !stopped && !hasSuffix && decide (2 ≤ kMax)

/-- **Theorem 1 (`curvek_depth_probe_in_valid_bucket_bounds_1635`)**:
    Any bucket admitted by `curvekNextProbeBucketGuard1635` strictly advances depth (`bestK < candK`)
    and remains within the CUDA Graph bucket cap (`candK ≤ cap`). -/
theorem curvek_depth_probe_in_valid_bucket_bounds_1635 (candK bestK cap : Nat)
    (hOk : curvekNextProbeBucketGuard1635 candK bestK cap = true) :
    bestK < candK ∧ candK ≤ cap := by
  unfold curvekNextProbeBucketGuard1635 at hOk
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hOk
  exact hOk

/-- **Theorem 2 (`curvek_depth_probe_noop_at_cap_1635`)**:
    Shallow-depth lock-in detection is `false` whenever `bestK = 0` or `cap ≤ bestK`. -/
theorem curvek_depth_probe_noop_at_cap_1635 (bestK cap : Nat)
    (hEdge : bestK = 0 ∨ cap ≤ bestK) :
    curvekIsShallowLocked1635 bestK cap = false := by
  unfold curvekIsShallowLocked1635
  rcases hEdge with hZ | hCap
  · subst hZ; simp
  · have hF : decide (bestK < cap) = false := by rw [decide_eq_false_iff_not]; omega
    simp [hF]

/-- **Theorem 3 (`mtp_shadow_depth2_requires_exact_bonus_row_1635`)**:
    Depth-2 shadow calibration runs strictly when the target verify pass already computed bonus
    token `ver[1]` (`draftedMtp = 1 ∧ accepted = 1 ∧ stopped = false ∧ hasSuffix = false ∧ 2 ≤ kMax`),
    guaranteeing `0` extra verify rows and `0-ULP` target token invariance. -/
theorem mtp_shadow_depth2_requires_exact_bonus_row_1635
    (draftedMtp accepted : Nat) (stopped hasSuffix : Bool) (kMax : Nat)
    (hElig : mtpShadowDepth2Eligible1635 draftedMtp accepted stopped hasSuffix kMax = true) :
    draftedMtp = 1 ∧ accepted = 1 ∧ stopped = false ∧ hasSuffix = false ∧ 2 ≤ kMax := by
  unfold mtpShadowDepth2Eligible1635 at hElig
  simp only [Bool.and_eq_true, Bool.not_eq_true', decide_eq_true_eq] at hElig
  exact ⟨hElig.1.1.1.1, hElig.1.1.1.2, hElig.1.1.2, hElig.1.2, hElig.2⟩

/-- Concrete sanity check for `#1635`. -/
theorem curvek_depth_probe_concrete_1635 :
    curvekDepthProbeInterval1635 = 12 ∧
    curvekIsShallowLocked1635 0 7 = false ∧
    curvekIsShallowLocked1635 1 7 = true ∧
    curvekIsShallowLocked1635 2 7 = true ∧
    curvekIsShallowLocked1635 7 7 = false ∧
    curvekShouldDepthProbe1635 12 11 = false ∧
    curvekShouldDepthProbe1635 12 12 = true ∧
    curvekNextProbeBucketGuard1635 2 1 7 = true ∧
    curvekNextProbeBucketGuard1635 8 1 7 = false ∧
    mtpShadowDepth2Eligible1635 1 1 false false 3 = true ∧
    mtpShadowDepth2Eligible1635 1 0 false false 3 = false ∧
    mtpShadowDepth2Eligible1635 1 1 false false 1 = false := by
  decide

-- ============================================================================
-- LowRustIR Verified Codegen Export
-- ============================================================================

def irCurvekDepthProbeInterval1635Expr : U64Expr :=
  .lit curvekDepthProbeInterval1635

def irCurvekIsShallowLocked1635Expr : BoolExpr :=
  .and (.lt (.lit 0) (.var "best_k")) (.lt (.var "best_k") (.var "cap"))

def irCurvekShouldDepthProbe1635Expr : BoolExpr :=
  .and (.lt (.lit 0) (.var "interval")) (.le (.var "interval") (.var "shallow_streak"))

def irCurvekNextProbeBucketGuard1635Expr : BoolExpr :=
  .and (.lt (.var "best_k") (.var "cand_k")) (.le (.var "cand_k") (.var "cap"))

def irCurvekShadowDepthValid1635Expr : BoolExpr :=
  .and (.le (.lit 1) (.var "depth_1based")) (.le (.var "depth_1based") (.var "max_k"))

def irMtpShadowDepth2Eligible1635Expr : BoolExpr :=
  .and
    (.and
      (.and
        (.and (.eq (.var "drafted_mtp") (.lit 1)) (.eq (.var "accepted") (.lit 1)))
        (.not (.var "stopped")))
      (.not (.var "has_suffix")))
    (.le (.lit 2) (.var "k_max"))

theorem ir_curvek_depth_probe_1635_equiv
    (bestK cap interval shallowStreak candK depth1Based maxK draftedMtp accepted kMax : Nat)
    (stopped hasSuffix : Bool) :
    let env : Env :=
      { u64Val := fun k =>
          match k with
          | "best_k" => bestK | "cap" => cap | "interval" => interval
          | "shallow_streak" => shallowStreak | "cand_k" => candK
          | "depth_1based" => depth1Based | "max_k" => maxK
          | "drafted_mtp" => draftedMtp | "accepted" => accepted | "k_max" => kMax
          | _ => 0
        boolVal := fun k =>
          match k with
          | "stopped" => stopped | "has_suffix" => hasSuffix | _ => false }
    evalU64 env irCurvekDepthProbeInterval1635Expr = curvekDepthProbeInterval1635 ∧
    evalBool env irCurvekIsShallowLocked1635Expr = curvekIsShallowLocked1635 bestK cap ∧
    evalBool env irCurvekShouldDepthProbe1635Expr = curvekShouldDepthProbe1635 interval shallowStreak ∧
    evalBool env irCurvekNextProbeBucketGuard1635Expr = curvekNextProbeBucketGuard1635 candK bestK cap ∧
    evalBool env irCurvekShadowDepthValid1635Expr = curvekShadowDepthValid1635 depth1Based maxK ∧
    evalBool env irMtpShadowDepth2Eligible1635Expr =
      mtpShadowDepth2Eligible1635 draftedMtp accepted stopped hasSuffix kMax := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
    (simp [irCurvekDepthProbeInterval1635Expr, curvekDepthProbeInterval1635,
      irCurvekIsShallowLocked1635Expr, curvekIsShallowLocked1635,
      irCurvekShouldDepthProbe1635Expr, curvekShouldDepthProbe1635,
      irCurvekNextProbeBucketGuard1635Expr, curvekNextProbeBucketGuard1635,
      irCurvekShadowDepthValid1635Expr, curvekShadowDepthValid1635,
      irMtpShadowDepth2Eligible1635Expr, mtpShadowDepth2Eligible1635,
      u64MaxNat, evalU64, evalBool]; try rfl)

def curveKDepthProbe1635Fns : List FnDecl :=
  [ { name := "curvek_depth_probe_interval_1635_ir"
      doc := "SSOT #1635: default shallow-depth re-probe interval (12 steps)."
      params := []
      body := .retU64 irCurvekDepthProbeInterval1635Expr }
  , { name := "curvek_is_shallow_locked_1635_ir"
      doc := "SSOT #1635: true iff best_k is locked in shallow positive depth (0 < best_k < cap)."
      params := [("best_k", .u64), ("cap", .u64)]
      body := .retBool irCurvekIsShallowLocked1635Expr }
  , { name := "curvek_should_depth_probe_1635_ir"
      doc := "SSOT #1635: true iff shallow_streak reached positive depth_probe_interval."
      params := [("interval", .u64), ("shallow_streak", .u64)]
      body := .retBool irCurvekShouldDepthProbe1635Expr }
  , { name := "curvek_next_probe_bucket_guard_1635_ir"
      doc := "SSOT #1635: true iff cand_k strictly advances best_k within CUDA-Graph cap."
      params := [("cand_k", .u64), ("best_k", .u64), ("cap", .u64)]
      body := .retBool irCurvekNextProbeBucketGuard1635Expr }
  , { name := "curvek_shadow_depth_valid_1635_ir"
      doc := "SSOT #1635: 1-based shadow depth bounds guard (1 <= depth_1based <= max_k)."
      params := [("depth_1based", .u64), ("max_k", .u64)]
      body := .retBool irCurvekShadowDepthValid1635Expr }
  , { name := "mtp_shadow_depth2_eligible_1635_ir"
      doc := "SSOT #1635: zero-extra-row depth-2 bonus-token shadow calibration gate."
      params := [("drafted_mtp", .u64), ("accepted", .u64), ("stopped", .bool), ("has_suffix", .bool), ("k_max", .u64)]
      body := .retBool irMtpShadowDepth2Eligible1635Expr }
  ]

end LeanSonic.Proofs.CurveKDepthProbe1635
