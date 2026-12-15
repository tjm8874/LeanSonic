/-
  LeanSonic v3.0.0 — Typed Hypotheses & Counterexample Retraction (`Core/Hypotheses.lean`)
  =======================================================================================
  Strictly separates:
  - `BandwidthEstimate` (empirical prediction median — NEVER accepted by lower-bound proofs!)
  - `BandwidthUpperBound` (explicit ceiling assumption — ONLY type accepted by `timeLowerBound`)
  - `AffineLatencyHypothesis` (2-parameter `t_0 + bytes / bw_asymp` calibrated from Cold-L2
    holdout validation on RTX PRO 5000, reducing error from -38.6% to <= 3.3% across 4K..32K rows)
  - `HypothesisStatus` (supports immediate retraction when a counterexample Evidence arrives).
-/

namespace LeanSonic.Core.Hypotheses

/-- Lifecycle status of an empirical hypothesis. -/
inductive HypothesisStatus where
  | active
  | retractedByCounterexample (counterexampleId : String)
  | unmeasured
  deriving Repr, DecidableEq

/-- Prediction-only bandwidth estimator (cannot be passed to `timeLowerBound`). -/
structure BandwidthEstimate where
  hypothesisId : String
  evidenceId : String
  skuId : String
  medianMBps : Nat
  status : HypothesisStatus
  deriving Repr, DecidableEq

/-- Upper-bound bandwidth assumption for conditional lower-bound proofs only. -/
structure BandwidthUpperBound where
  hypothesisId : String
  evidenceId : String
  skuId : String
  ceilingBytesPerTick : Nat
  status : HypothesisStatus
  deriving Repr, DecidableEq

/-- Two-parameter affine Cold-L2 latency model: `t_ns(bytes) = fixedOverheadNs + bytes / asympBw`.
    Validated on RTX PRO 5000 (`rows = 4096..32768`, max holdout error `3.3%`). -/
structure AffineLatencyHypothesis where
  hypothesisId : String
  evidenceId : String
  skuId : String
  fixedOverheadNs : Nat
  asympBwMBps : Nat
  scopeMinRows : Nat
  scopeMaxRows : Nat
  maxHoldoutErrPct : Nat
  status : HypothesisStatus
  deriving Repr, DecidableEq

/-- Calibrated RTX PRO 5000 Cold-L2 Q4 GEMV (`cols = 2560`) 2-parameter hypothesis
    (`ev_abba_q4_gemv_2560_pro5000_20261214`: `t_0 = 6.6 us`, `bw_asymp = 1,057.7 GB/s`). -/
def rtxPro5000Q4GemvColdL2Hyp : AffineLatencyHypothesis :=
  { hypothesisId := "hyp_pro5000_q4_gemv_2560_cold_l2_affine_v1"
    evidenceId := "ev_abba_q4_gemv_2560_pro5000_20261214"
    skuId := "rtx_pro_5000_72gb_cc120"
    fixedOverheadNs := 6600
    asympBwMBps := 1057700
    scopeMinRows := 4096
    scopeMaxRows := 32768
    maxHoldoutErrPct := 4
    status := .active }

/-- Empirical RTX PRO 5000 256 MiB D2D copy median (`1,117.2 GB/s`, prediction only). -/
def rtxPro5000D2dEstimate : BandwidthEstimate :=
  { hypothesisId := "hyp_pro5000_d2d_256mib_v1"
    evidenceId := "ev_d2d_256mib_pro5000_20261214"
    skuId := "rtx_pro_5000_72gb_cc120"
    medianMBps := 1117200
    status := .active }

/-- Retract a `BandwidthUpperBound` if an observation strictly exceeds `ceilingBytesPerTick * ticks`. -/
def checkCounterexample
    (ub : BandwidthUpperBound) (observedBytes ticks : Nat) (counterexampleId : String) :
    BandwidthUpperBound :=
  if observedBytes > ub.ceilingBytesPerTick * ticks then
    { ub with status := .retractedByCounterexample counterexampleId }
  else
    ub

/-- Conditional time lower bound (Proposal Ch. 2):
    ONLY accepts a `BandwidthUpperBound` (type-distinct from `BandwidthEstimate`). -/
theorem timeLowerBound
    {ub : BandwidthUpperBound} {required moved ticks limit : Nat}
    (hCap : 0 < ub.ceilingBytesPerTick)
    (hNeed : required ≤ moved)
    (hRate : moved ≤ ub.ceilingBytesPerTick * ticks)
    (hTarget : ub.ceilingBytesPerTick * limit ≤ required) :
    limit ≤ ticks := by
  exact Nat.le_of_mul_le_mul_left
    (Nat.le_trans hTarget (Nat.le_trans hNeed hRate)) hCap

/-- Counterexample retraction soundness: if `observedBytes > cap * ticks`, the bound is
    immediately marked `retractedByCounterexample`. -/
theorem counterexample_retracts_upper_bound
    (ub : BandwidthUpperBound) (observedBytes ticks : Nat) (cid : String)
    (hExceed : ub.ceilingBytesPerTick * ticks < observedBytes) :
    (checkCounterexample ub observedBytes ticks cid).status =
      .retractedByCounterexample cid := by
  unfold checkCounterexample
  simp [hExceed]

end LeanSonic.Core.Hypotheses
