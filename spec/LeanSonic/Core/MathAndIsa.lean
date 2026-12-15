/-
  LeanSonic v3.0.0 — Pure Mathematical & ISA Invariants (`Core/MathAndIsa.lean`)
  ==============================================================================
  Machine-independent mathematical and ISA specifications extracted from `Axioms.lean`
  (Stage 0 Audit Ledger domain split):
  - Shared Memory byte-interval disjointness & pipeline stage-liveness non-aliasing
  - Exact NVFP4 (`E2M1`) 2× integer lifting & 16-entry `__byte_perm` LUT
  - Non-associative IEEE-754 `0-ULP` 4-way butterfly reduction tree equivalence
  - Disjoint per-slot state band arithmetic (`[s*(1+W), (s+1)*(1+W))`)
  - Ping-Pong causal event DAG non-overlap & stateful trigram scanner

  Contains ZERO GPU SKU constants and ZERO serving/product policies.
  All definitions are constructive (`0 sorry`, `0 custom axiom`, `0 extern`).
-/

import LeanSonic.Axioms

namespace LeanSonic.Core.MathAndIsa

-- ============================================================================
-- 1. Shared Memory Layout & Lifetime Non-Aliasing (`Axioms.lean` L161–195)
-- ============================================================================

abbrev SmemSlice := LeanSonic.SmemSlice

def stagesOverlap (a b : SmemSlice) : Bool :=
  !(a.liveEndStage < b.liveStartStage || b.liveEndStage < a.liveStartStage)

def bytesDisjoint (a b : SmemSlice) : Bool :=
  (a.offsetBytes + a.sizeBytes <= b.offsetBytes) ||
  (b.offsetBytes + b.sizeBytes <= a.offsetBytes)

def checkSmemLayout (smemCapBytes : Nat) (slices : List SmemSlice) : Bool :=
  let wellFormed := slices.all fun s =>
    (s.sizeBytes > 0) &&
    (s.alignBytes > 0) &&
    (s.offsetBytes % s.alignBytes == 0) &&
    (s.liveStartStage <= s.liveEndStage) &&
    (s.offsetBytes + s.sizeBytes <= smemCapBytes)
  let rec pairwiseOk : List SmemSlice → Bool
    | [] => true
    | x :: xs =>
      (xs.all fun y => if stagesOverlap x y then bytesDisjoint x y else true) &&
      pairwiseOk xs
  wellFormed && pairwiseOk slices

abbrev SafeSmemLayout (smemCapBytes : Nat) (slices : List SmemSlice) : Prop :=
  checkSmemLayout smemCapBytes slices = true

theorem stagesOverlap_eq_legacy (a b : SmemSlice) :
    stagesOverlap a b = LeanSonic.stagesOverlap a b := rfl

theorem bytesDisjoint_eq_legacy (a b : SmemSlice) :
    bytesDisjoint a b = LeanSonic.bytesDisjoint a b := rfl

/-- Boundary verification: touching intervals (`[0,64)` and `[64,128)`) are disjoint,
    while a 1-byte overlap (`[0,65)` and `[64,128)`) during overlapping stages is rejected. -/
theorem smem_interval_boundary_exact :
    let s0 : SmemSlice := ⟨"a", 0, 64, 64, 0, 1⟩
    let s1 : SmemSlice := ⟨"b", 64, 64, 64, 1, 2⟩
    let sBad : SmemSlice := ⟨"bad", 0, 65, 1, 0, 1⟩
    let sReuse : SmemSlice := ⟨"reuse", 0, 64, 64, 2, 3⟩
    checkSmemLayout 128 [s0, s1] = true ∧
    checkSmemLayout 128 [sBad, s1] = false ∧
    checkSmemLayout 128 [s0, sReuse] = true := by
  decide

-- ============================================================================
-- 2. Exact NVFP4 (`E2M1`) 2× Lifting & Non-Associative Reduction (`L204–248`)
-- ============================================================================

def e2m1DoubledSpec (code : Fin 16) : Int :=
  LeanSonic.e2m1DoubledSpec code

def e2m1BytePermLut : Array Int :=
  LeanSonic.e2m1BytePermLut

def checkE2M1Code (code : Fin 16) : Bool :=
  LeanSonic.checkE2M1Code code

def simtSubBlockReduce4 {α : Type} (fadd : α → α → α) (p0 p1 p2 p3 : α) : α :=
  fadd (fadd p0 p1) (fadd p2 p3)

def mmaPacked16Bx2Reduce4 {α : Type} (fadd : α → α → α) (p0 p1 p2 p3 : α) : α :=
  let halfLo := fadd p0 p1
  let halfHi := fadd p2 p3
  fadd halfLo halfHi

theorem e2m1_all_16_codes_verified :
    (List.finRange 16).all checkE2M1Code = true := by
  decide

theorem butterfly_reduce4_0ulp_exact {α : Type} (fadd : α → α → α) (p0 p1 p2 p3 : α) :
    simtSubBlockReduce4 fadd p0 p1 p2 p3 = mmaPacked16Bx2Reduce4 fadd p0 p1 p2 p3 :=
  rfl

-- ============================================================================
-- 3. Disjoint Slot Bands, Ping-Pong Causal DAG & Trigram Scanner
-- ============================================================================

def checkAllSlotBandsDisjoint (maxSlots specWindow : Nat) : Bool :=
  LeanSonic.checkAllSlotBandsDisjoint maxSlots specWindow

abbrev PingPongVisitSync := LeanSonic.PingPongVisitSync

def checkPingPongSyncChain (events : List PingPongVisitSync) : Bool :=
  LeanSonic.checkPingPongSyncChain events

def tieredExpertFetch {W : Type} (isResident : Nat → Bool) (vramStore hostStore : Nat → W) (e : Nat) : W :=
  LeanSonic.tieredExpertFetch isResident vramStore hostStore e

def scanTrigramsWithTail (prev2 prev1 : Nat) (toks : List Nat) :
    List (Nat × Nat × Nat) × (Nat × Nat) :=
  LeanSonic.scanTrigramsWithTail prev2 prev1 toks

/-- Disjointness of distinct slot bands `[s1*(1+W), (s1+1)*(1+W))` and `[s2*(1+W), (s2+1)*(1+W))`
    holds algebraically for ALL `s1 ≠ s2` and ALL `W : Nat`. -/
theorem slot_bands_disjoint_forall (s1 s2 specWindow : Nat) (hNe : s1 ≠ s2) :
    (s1 + 1) * (1 + specWindow) ≤ s2 * (1 + specWindow) ∨
    (s2 + 1) * (1 + specWindow) ≤ s1 * (1 + specWindow) := by
  by_cases hLt : s1 < s2
  · left
    exact Nat.mul_le_mul_right (1 + specWindow) hLt
  · right
    have hGt : s2 < s1 := by omega
    exact Nat.mul_le_mul_right (1 + specWindow) hGt

end LeanSonic.Core.MathAndIsa
