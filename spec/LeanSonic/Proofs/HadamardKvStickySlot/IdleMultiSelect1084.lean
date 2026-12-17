/-
  LeanSonic — Qwen4 Multi-IdleCached Eligibility-Before-Longest Selection (Issue `#1084`)
  =======================================================================================
  Constructive Lean 4 proofs (`0 sorry`, `0 native_decide`, `0` custom axioms) proving that
  filtering `IdleCached` strict-prefix candidates by `#1032` + GPU position + decode history
  BEFORE choosing the longest match guarantees:
    1. Eligibility safety: an ineligible longer candidate (e.g., `B = 16,448` with suffix `< 64`
       or post-decode contamination) can NEVER be selected or hide a shorter eligible candidate
       (`A = 16,384`), and if no eligible candidate exists, selection returns `none`,
    2. Maximality: among all eligible candidates in the table, selection returns the maximum
       reusable prefix length,
    3. Deterministic first-slot tie-breaking stability: equal-length eligible ties keep the
       earliest slot deterministically, and ineligible candidates of any length are ignored,
    4. Universal `LowRustIR` equivalence for `idle_candidate_better_1084_ir`.
-/

import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.IdleMultiSelect1084

open LeanSonic.Core.LowRustIR

-- ============================================================================
-- 1. Pure Mathematical Specifications (`Nat` / `List`)
-- ============================================================================

structure IdleCand1084 where
  slotId : Nat
  eligible : Bool
  len : Nat
  deriving DecidableEq, Repr

def idleCandidateBetter1084Spec
    (candEligible : Bool) (candLen : Nat) (hasBest : Bool) (bestLen : Nat) : Bool :=
  candEligible && (!hasBest || decide (bestLen < candLen))

def stepSelectIdle1084 (acc : Option (Nat × Nat)) (c : IdleCand1084) : Option (Nat × Nat) :=
  match acc with
  | none =>
    if idleCandidateBetter1084Spec c.eligible c.len false 0 then some (c.slotId, c.len) else none
  | some (bId, bLen) =>
    if idleCandidateBetter1084Spec c.eligible c.len true bLen then some (c.slotId, c.len)
    else some (bId, bLen)

def selectIdle1084 (cands : List IdleCand1084) : Option (Nat × Nat) :=
  cands.foldl stepSelectIdle1084 none

-- ============================================================================
-- 2. Constructive Mathematical Theorems
-- ============================================================================

/-- Issue `#1084` helper: `foldl stepSelectIdle1084` preserves that any `some (id, len)` came
    from an eligible entry (either already in `acc` or in `cands`). -/
theorem foldl_stepSelectIdle1084_eligible_inv
    (cands : List IdleCand1084) (acc : Option (Nat × Nat))
    (P : Nat × Nat → Prop)
    (hAcc : ∀ p, acc = some p → P p)
    (hCands : ∀ c ∈ cands, c.eligible = true → P (c.slotId, c.len)) :
    ∀ p, cands.foldl stepSelectIdle1084 acc = some p → P p := by
  induction cands generalizing acc with
  | nil =>
    intro p hp
    exact hAcc p hp
  | cons c cs ih =>
    apply ih (stepSelectIdle1084 acc c)
    · intro p hp
      unfold stepSelectIdle1084 at hp
      cases acc with
      | none =>
        unfold idleCandidateBetter1084Spec at hp
        cases hEl : c.eligible
        · simp [hEl] at hp
        · simp only [hEl, Bool.not_false, Bool.true_or, Bool.and_self, ↓reduceIte,
            Option.some.injEq] at hp
          subst hp
          exact hCands c (List.Mem.head cs) hEl
      | some b =>
        rcases b with ⟨bId, bLen⟩
        unfold idleCandidateBetter1084Spec at hp
        by_cases hBeat : (c.eligible && (!true || decide (bLen < c.len))) = true
        · simp only [hBeat, ↓reduceIte, Option.some.injEq] at hp
          subst hp
          have hEl : c.eligible = true := by
            cases hE : c.eligible <;> simp [hE] at hBeat ⊢
          exact hCands c (List.Mem.head cs) hEl
        · simp only [hBeat, Bool.false_eq_true, ↓reduceIte, Option.some.injEq] at hp
          subst hp
          exact hAcc (bId, bLen) rfl
    · intro x hx hEl
      exact hCands x (List.Mem.tail c hx) hEl

/-- Issue `#1084` Eligibility Safety: any selected `(id, len)` MUST be an eligible member of
    `cands`, and if all candidates are ineligible, selection returns `none`. -/
theorem idle_multi_select_1084_only_eligible (cands : List IdleCand1084) :
    (∀ id len, selectIdle1084 cands = some (id, len) → ⟨id, true, len⟩ ∈ cands) ∧
    ((∀ c ∈ cands, c.eligible = false) → selectIdle1084 cands = none) := by
  have hMem : ∀ p, selectIdle1084 cands = some p → ⟨p.1, true, p.2⟩ ∈ cands := by
    apply foldl_stepSelectIdle1084_eligible_inv cands none (fun p => ⟨p.1, true, p.2⟩ ∈ cands)
    · intro p hp; cases hp
    · intro c hc hEl
      cases c with
      | mk s e l =>
        dsimp only at hEl ⊢
        subst hEl
        exact hc
  refine ⟨fun id len h => hMem (id, len) h, ?_⟩
  intro hAllFalse
  cases hRes : selectIdle1084 cands with
  | none => rfl
  | some p =>
    have hIn := hMem p hRes
    have hF := hAllFalse ⟨p.1, true, p.2⟩ hIn
    cases hF

/-- Issue `#1084` helper: once an eligible candidate of length `bLen` is held in `acc`,
    the final result is always `some (_, rLen)` with `bLen ≤ rLen`. -/
theorem foldl_stepSelectIdle1084_monotone
    (cands : List IdleCand1084) (bId bLen : Nat) :
    ∃ rId rLen, cands.foldl stepSelectIdle1084 (some (bId, bLen)) = some (rId, rLen) ∧
      bLen ≤ rLen := by
  induction cands generalizing bId bLen with
  | nil => exact ⟨bId, bLen, rfl, Nat.le_refl _⟩
  | cons c cs ih =>
    simp only [List.foldl_cons, stepSelectIdle1084, idleCandidateBetter1084Spec]
    by_cases hBeat : (c.eligible && (!true || decide (bLen < c.len))) = true
    · simp only [hBeat, ↓reduceIte]
      have hLt : bLen < c.len := by
        cases hE : c.eligible <;> simp [hE] at hBeat
        exact hBeat
      rcases ih c.slotId c.len with ⟨rId, rLen, hEq, hGe⟩
      exact ⟨rId, rLen, hEq, Nat.le_trans (Nat.le_of_lt hLt) hGe⟩
    · simp only [hBeat, Bool.false_eq_true, ↓reduceIte]
      exact ih bId bLen

/-- Issue `#1084` Maximality: for every eligible candidate `c ∈ cands`, `selectIdle1084 cands`
    returns `some (_, bestLen)` with `c.len ≤ bestLen`. -/
theorem idle_multi_select_1084_maximal (cands : List IdleCand1084) :
    ∀ c ∈ cands, c.eligible = true →
      ∃ bestId bestLen, selectIdle1084 cands = some (bestId, bestLen) ∧ c.len ≤ bestLen := by
  have hGen : ∀ (cs : List IdleCand1084) (acc : Option (Nat × Nat)),
      ∀ c ∈ cs, c.eligible = true →
        ∃ bestId bestLen, cs.foldl stepSelectIdle1084 acc = some (bestId, bestLen) ∧
          c.len ≤ bestLen := by
    intro cs
    induction cs with
    | nil => intro _ _ hc; cases hc
    | cons x xs ih =>
      intro acc c hc hEl
      cases hc with
      | head =>
        simp only [List.foldl_cons, stepSelectIdle1084, idleCandidateBetter1084Spec]
        cases acc with
        | none =>
          simp only [hEl, Bool.not_false, Bool.true_or, Bool.and_self, ↓reduceIte]
          exact foldl_stepSelectIdle1084_monotone xs x.slotId x.len
        | some b =>
          rcases b with ⟨bId, bLen⟩
          by_cases hLt : bLen < x.len
          · simp only [hEl, Bool.not_true, Bool.false_or, hLt, decide_true, Bool.and_self, ↓reduceIte]
            exact foldl_stepSelectIdle1084_monotone xs x.slotId x.len
          · simp only [hEl, Bool.not_true, Bool.false_or, hLt, decide_false, Bool.and_false,
              Bool.false_eq_true, ↓reduceIte]
            rcases foldl_stepSelectIdle1084_monotone xs bId bLen with ⟨rId, rLen, hEq, hGe⟩
            exact ⟨rId, rLen, hEq, by omega⟩
      | tail _ hTail =>
        exact ih (stepSelectIdle1084 acc x) c hTail hEl
  exact hGen cands none

/-- Issue `#1084` Tie-Breaking Stability: once `acc = some (bId, bLen)` reaches the maximum
    eligible length, no equal-length eligible or any-length ineligible trailing candidate
    can displace `bId` (strict first-slot determinism). -/
theorem idle_multi_select_1084_tie_stable
    (rest : List IdleCand1084) (bId bLen : Nat)
    (hMax : ∀ c ∈ rest, c.eligible = true → c.len ≤ bLen) :
    rest.foldl stepSelectIdle1084 (some (bId, bLen)) = some (bId, bLen) := by
  induction rest with
  | nil => rfl
  | cons c cs ih =>
    simp only [List.foldl_cons, stepSelectIdle1084, idleCandidateBetter1084Spec]
    have hNotBeat : (c.eligible && (!true || decide (bLen < c.len))) = false := by
      cases hE : c.eligible
      · rfl
      · have hLe := hMax c (List.Mem.head cs) hE
        have hNotLt : ¬ bLen < c.len := by omega
        simp [hNotLt]
    simp only [hNotBeat, Bool.false_eq_true, ↓reduceIte]
    exact ih (fun x hx hEl => hMax x (List.Mem.tail c hx) hEl)

/-- Concrete `#1084` regression proof: ineligible `B = 16,448` never hides eligible `A = 16,384`
    regardless of slot ordering, and equal-length ties pick the first eligible slot. -/
theorem idle_multi_select_1084_concrete_cases :
    selectIdle1084 [⟨0, true, 16384⟩, ⟨1, false, 16448⟩] = some (0, 16384) ∧
    selectIdle1084 [⟨0, false, 16448⟩, ⟨1, true, 16384⟩] = some (1, 16384) ∧
    selectIdle1084 [⟨0, true, 16384⟩, ⟨1, true, 16448⟩] = some (1, 16448) ∧
    selectIdle1084 [⟨0, false, 16384⟩, ⟨1, true, 16384⟩] = some (1, 16384) ∧
    selectIdle1084 [⟨0, true, 16384⟩, ⟨1, true, 16384⟩] = some (0, 16384) ∧
    selectIdle1084 [⟨0, false, 16384⟩, ⟨1, false, 16448⟩] = none := by
  decide

-- ============================================================================
-- 3. LowRustIR Expression, Function Declaration & Universal Equivalence
-- ============================================================================

def irIdleCandidateBetter1084Expr : BoolExpr :=
  .and (.var "cand_eligible")
    (.or (.not (.var "has_best"))
      (.lt (.var "best_len") (.var "cand_len")))

def idleMultiSelect1084Fns : List FnDecl :=
  [ { name := "idle_candidate_better_1084_ir"
      doc := "SSOT #1084 eligibility-before-longest IdleCached candidate comparator (strict first-slot tie-break)."
      params :=
        [ ("cand_eligible", .bool), ("cand_len", .u64)
        , ("has_best", .bool), ("best_len", .u64) ]
      body := .retBool irIdleCandidateBetter1084Expr } ]

/-- Universal LowRustIR equivalence for `idle_candidate_better_1084_ir` (`#1084`). -/
theorem ir_idle_candidate_better_1084_exact
    (candEligible hasBest : Bool) (candLen bestLen : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          match s with
          | "cand_len" => candLen
          | "best_len" => bestLen
          | _ => 0
        boolVal := fun s =>
          match s with
          | "cand_eligible" => candEligible
          | "has_best" => hasBest
          | _ => false }
    evalBool env irIdleCandidateBetter1084Expr =
      idleCandidateBetter1084Spec candEligible candLen hasBest bestLen := by
  unfold irIdleCandidateBetter1084Expr idleCandidateBetter1084Spec
  simp [evalBool, evalU64]

end LeanSonic.Proofs.IdleMultiSelect1084
