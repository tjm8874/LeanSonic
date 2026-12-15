/-
  LeanSonic v3.0.0 — Model, Serving & Offload Policies (`Policy/ModelAndServingPolicy.lean`)
  ==========================================================================================
  Explicitly separates product, model-architecture, OpenAI SSE protocol, and offload
  policy specifications from GPU hardware physics (`Core/HardwareAxioms.lean`) and
  pure mathematics (`Core/MathAndIsa.lean`).

  Covers Stage 0 Audit Ledger declarations L253–375, L394–501, L562–582 of `Axioms.lean`,
  with machine-checked equivalence to legacy predicates for zero-drift migration.
-/

import LeanSonic.Axioms

namespace LeanSonic.Policy.ModelAndServing

-- ============================================================================
-- 1. Model Visit Schedule Policy (`Axioms.lean` L253–295)
-- ============================================================================

abbrev SequenceMixKind := LeanSonic.SequenceMixKind
abbrev ResidualTopology := LeanSonic.ResidualTopology
abbrev VisitOp := LeanSonic.VisitOp
abbrev ModelScheduleSpec := LeanSonic.ModelScheduleSpec

/-- Per-visit validity predicate suitable for direct Layer 2 `LowRustIR` lowering. -/
def checkSingleVisitValid
    (visitIndex expectedIndex physicalLayerId physicalLayers topKExperts numExperts : Nat) : Bool :=
  decide (visitIndex = expectedIndex) &&
  decide (physicalLayerId < physicalLayers) &&
  decide (0 < topKExperts) &&
  decide (topKExperts ≤ numExperts)

def checkScheduleValid (m : ModelScheduleSpec) : Bool :=
  (!m.visits.isEmpty) &&
  (m.visits.zipIdx).all fun (op, idx) =>
    checkSingleVisitValid op.visitIndex idx op.physicalLayerId m.physicalLayers
      op.topKExperts op.numExperts

abbrev ValidModelSchedule (m : ModelScheduleSpec) : Prop :=
  checkScheduleValid m = true

theorem checkScheduleValid_eq_legacy (m : ModelScheduleSpec) :
    checkScheduleValid m = LeanSonic.checkScheduleValid m := by
  unfold checkScheduleValid LeanSonic.checkScheduleValid checkSingleVisitValid
  rfl

-- ============================================================================
-- 2. Hybrid State Pool Policy (`Axioms.lean` L297–331)
-- ============================================================================

abbrev HybridStatePoolSpec := LeanSonic.HybridStatePoolSpec

/-- Policy-level state pool check (design choices: `W >= 16`, `kvBlockAlign == 64`,
    asymmetric suffix margin guard — explicitly NOT GPU hardware limits). -/
def checkHybridStatePoolPolicy
    (maxConcurrentSlots specVerifyWindow maxBatchRows kvBlockAlignTokens
     swaWindowTokens swaRingCapacityTokens recurrentStateSlots suffixMarginPercent : Nat) : Bool :=
  decide (1 ≤ maxConcurrentSlots) &&
  decide (16 ≤ specVerifyWindow) &&
  decide (maxConcurrentSlots ≤ maxBatchRows) &&
  decide (kvBlockAlignTokens = 64) &&
  decide (swaRingCapacityTokens % kvBlockAlignTokens = 0) &&
  decide (swaWindowTokens + maxBatchRows ≤ swaRingCapacityTokens) &&
  decide (maxConcurrentSlots * (1 + specVerifyWindow) ≤ recurrentStateSlots) &&
  decide (8 * (100 + suffixMarginPercent) < specVerifyWindow * 100)

theorem checkHybridStatePoolPolicy_eq_legacy (p : HybridStatePoolSpec) :
    checkHybridStatePoolPolicy
      p.maxConcurrentSlots p.specVerifyWindow p.maxBatchRows p.kvBlockAlignTokens
      p.swaWindowTokens p.swaRingCapacityTokens p.recurrentStateSlots p.suffixMarginPercent =
    LeanSonic.checkHybridStatePool p := by
  unfold checkHybridStatePoolPolicy LeanSonic.checkHybridStatePool
  rfl

-- ============================================================================
-- 3. Serving Scheduler, OpenAI SSE & Spilled/Engram Policies (`L339–582`)
-- ============================================================================

abbrev ServingSchedulerSpec := LeanSonic.ServingSchedulerSpec
abbrev FinishReason := LeanSonic.FinishReason
abbrev SseFrameKind := LeanSonic.SseFrameKind
abbrev SseAutomatonState := LeanSonic.SseAutomatonState
abbrev OpenAiUsage := LeanSonic.OpenAiUsage
abbrev SpilledOffloadSpec := LeanSonic.SpilledOffloadSpec
abbrev EngramOffloadSpec := LeanSonic.EngramOffloadSpec

def checkServingSchedulerPolicy (s : ServingSchedulerSpec) : Bool :=
  LeanSonic.checkServingScheduler s

def stepSseAutomaton (st : SseAutomatonState) (frame : SseFrameKind) : Option SseAutomatonState :=
  LeanSonic.stepSseAutomaton st frame

def checkSpilledOffloadPolicy (s : SpilledOffloadSpec) : Bool :=
  LeanSonic.checkSpilledOffload s

def checkEngramOffloadPolicy (e : EngramOffloadSpec) : Bool :=
  LeanSonic.checkEngramOffload e

-- ============================================================================
-- 4. MoE Dual-Regime Dispatch Policy (SIMT Low-Batch vs Grouped MMA)
-- ============================================================================

/-- MoE dual-regime kernel dispatch:
    - `tokenPairs == 0` -> `0` (no-op / rejected)
    - `0 < tokenPairs < minMmaPairs` -> `regime = 1` (SIMT low-batch: `256` threads, `4` CTAs/SM)
    - `minMmaPairs <= tokenPairs` -> `regime = 2` (Grouped MMA INT8/NVFP4: `256` threads, `2` CTAs/SM).
    Packed 64-bit ABI: bits `[0..7] = regime`, `[8..23] = block_x`, `[24..31] = min_ctas_per_sm`. -/
def selectMoeRegimePacked (tokenPairs minMmaPairs : Nat) : Nat :=
  if tokenPairs == 0 then
    0
  else if tokenPairs < minMmaPairs then
    Nat.lor (Nat.lor 1 (256 * 2 ^ 8)) (4 * 2 ^ 24)
  else
    Nat.lor (Nat.lor 2 (256 * 2 ^ 8)) (2 * 2 ^ 24)

theorem moe_regime_threshold_128_exact :
    selectMoeRegimePacked 0 128 = 0 ∧
    selectMoeRegimePacked 1 128 % 256 = 1 ∧
    selectMoeRegimePacked 127 128 % 256 = 1 ∧
    selectMoeRegimePacked 128 128 % 256 = 2 ∧
    selectMoeRegimePacked 2048 128 % 256 = 2 := by
  decide

end LeanSonic.Policy.ModelAndServing
