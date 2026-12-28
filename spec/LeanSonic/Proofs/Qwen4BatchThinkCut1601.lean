/-
  LeanSonic — Qwen4 Continuous-Batch Pre-JSON Thinking DFlash-2 with `</think>` Commit Cut (`#1601`)
  ==================================================================================================
  Clean-room Lean 4 formal proofs (`0 sorry`, `0 custom axioms`, `0` faithfulness violations)
  for opt-in continuous-batch (`C in 2..=4`) DFlash-2 speculative decoding while all active
  requests are still in unconstrained `<think>` before JSON grammar activation, cutting each
  slot's verified commit prefix `k_keep` at the first verified `</think>` or thinking-phase
  stop token (`IM_END`) BEFORE GDN / PLE / position / HC / DFlash-2 tap commits.
-/

import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.Qwen4BatchThinkCut1601

open LeanSonic.Core.LowRustIR

-- ============================================================================
-- 1. Verified Constants & Pure Reference Specifications
-- ============================================================================

def q4ThinkCloseTok1601 : Nat := 248069
def q4ImEndTok1601 : Nat := 248046
def q4EndOfTextTok1601 : Nat := 248044
def q4ThinkOpenTok1601 : Nat := 248068
def q4BatchThinkMinC1601 : Nat := 2
def q4BatchThinkMaxC1601 : Nat := 4
def q4BatchThinkMaxK1601 : Nat := 7
def q4BatchThinkVramHeadroomBytes1601 : Nat := 512 * 1024 * 1024

/-- True iff verified target token `tok` ends the unconstrained thinking phase
    (`</think>` = 248069 or thinking-phase stop `<|im_end|>` = 248046).
    `<|endoftext|>` (248044) continues inside `<think>` per `qwen4_should_stop_chat_token_1170_ir`. -/
def isThinkCutBoundary1601 (tok : Nat) : Bool :=
  (tok == q4ThinkCloseTok1601) || (tok == q4ImEndTok1601)

/-- Reference closed-form commit length `min(orig_keep, first_boundary_idx + 1)` when a
    verified boundary occurs at 0-based row `first_boundary_idx`, else `orig_keep`. -/
def cutKeepClosedForm1601 (origKeep firstBoundaryIdx : Nat) (hasBoundary : Bool) : Nat :=
  if hasBoundary then
    Nat.min origKeep (firstBoundaryIdx + 1)
  else
    origKeep

/-- Sequential target-prediction scan matching `multiseq_verify.rs` step 4:
    `pairs` holds `(pred_j, draft_next_matches_j)` for `j = 0..M-1`. -/
def scanVerifyKeep1601 (cutOnBoundary : Bool) : List (Nat × Bool) → Nat
  | [] => 0
  | (p, nextMatches) :: rest =>
    if cutOnBoundary && isThinkCutBoundary1601 p then
      1
    else if nextMatches then
      1 + scanVerifyKeep1601 cutOnBoundary rest
    else
      1

/-- First 0-based index of a boundary token in `pairs`, or `pairs.length` if absent. -/
def firstBoundaryPos1601 : List (Nat × Bool) → Nat
  | [] => 0
  | (p, _) :: rest =>
    if isThinkCutBoundary1601 p then 0 else 1 + firstBoundaryPos1601 rest

-- ============================================================================
-- 2. Formal Soundness Theorems (`0 sorry`, `0` custom axioms)
-- ============================================================================

/-- Theorem 1: Exact Qwen4 thinking-boundary token classification. -/
theorem think_cut_boundary_classification_1601 :
    isThinkCutBoundary1601 q4ThinkCloseTok1601 = true ∧
    isThinkCutBoundary1601 q4ImEndTok1601 = true ∧
    isThinkCutBoundary1601 q4EndOfTextTok1601 = false ∧
    isThinkCutBoundary1601 q4ThinkOpenTok1601 = false := by
  decide

/-- Theorem 2: Exact equivalence between sequential `break`-on-boundary scan and
    closed-form `min(scanVerifyKeep1601 false pairs, firstBoundaryPos1601 pairs + 1)`
    for ALL non-empty prediction/match traces of arbitrary length `M >= 1`! -/
theorem scan_think_cut_eq_min_1601 :
    ∀ (pairs : List (Nat × Bool)),
      pairs ≠ [] →
      scanVerifyKeep1601 true pairs =
        Nat.min (scanVerifyKeep1601 false pairs) (firstBoundaryPos1601 pairs + 1)
  | [], h => absurd rfl h
  | [(p, _)], _ => by
    simp only [scanVerifyKeep1601, firstBoundaryPos1601]
    cases isThinkCutBoundary1601 p <;> simp <;> omega
  | (p, nextMatches) :: q :: rest, _ => by
    unfold scanVerifyKeep1601 firstBoundaryPos1601
    cases hb : isThinkCutBoundary1601 p
    · cases nextMatches
      · simp
      · have ih := scan_think_cut_eq_min_1601 (q :: rest) (by simp)
        simp only [Bool.and_false, Bool.false_eq_true, ↓reduceIte]
        rw [ih]
        simp only [Nat.min_def]
        split <;> split <;> omega
    · cases nextMatches <;> simp <;> omega

/-- Theorem 3: Range and post-boundary zero-leakage invariant (`1 <= k_keep <= orig_keep <= M`,
    and whenever a boundary appears at `idx`, `k_keep <= idx + 1` so zero post-`</think>`
    unconstrained answer tokens can ever be committed to GDN/PLE/KV/HC/DFlash-2). -/
theorem cut_keep_bounds_and_zero_leak_1601
    (origKeep firstBoundaryIdx m : Nat) (hasBoundary : Bool)
    (hOrigPos : 1 ≤ origKeep) (hOrigLe : origKeep ≤ m) :
    1 ≤ cutKeepClosedForm1601 origKeep firstBoundaryIdx hasBoundary ∧
    cutKeepClosedForm1601 origKeep firstBoundaryIdx hasBoundary ≤ origKeep ∧
    cutKeepClosedForm1601 origKeep firstBoundaryIdx hasBoundary ≤ m ∧
    (hasBoundary = true →
      cutKeepClosedForm1601 origKeep firstBoundaryIdx hasBoundary ≤ firstBoundaryIdx + 1) := by
  unfold cutKeepClosedForm1601
  cases hasBoundary
  · simp [hOrigPos, hOrigLe]
  · simp only [↓reduceIte, Nat.min_def]
    split <;> omega

-- ============================================================================
-- 3. One-Way `LowRustIR` Emission to `generated_low_ir.rs`
-- ============================================================================

def irQ4BatchThinkCutIsBoundary1601Expr : BoolExpr :=
  .or
    (.eq (.var "tok") (.lit q4ThinkCloseTok1601))
    (.eq (.var "tok") (.lit q4ImEndTok1601))

def irQ4BatchThinkCutKeep1601Expr : U64Expr :=
  .ite (.var "has_boundary")
    (.min (.var "orig_keep") (.satAdd (.var "first_boundary_idx") (.lit 1)))
    (.var "orig_keep")

def irQ4BatchThinkSpecEligible1601Expr : BoolExpr :=
  .and (.var "opt_in_enabled")
    (.and (.var "any_guided")
      (.and (.var "all_in_thinking")
        (.and (.var "is_greedy")
          (.and (.var "has_dflash2")
            (.and (.var "no_tool_enforcer")
              (.and (.var "no_static_constraint")
                (.and (.var "no_slot_masks")
                  (.and (.var "has_vram_headroom")
                    (.and
                      (.and
                        (.le (.lit q4BatchThinkMinC1601) (.var "c"))
                        (.le (.var "c") (.lit q4BatchThinkMaxC1601)))
                      (.and
                        (.le (.lit 1) (.var "batch_k"))
                        (.le (.var "batch_k") (.lit q4BatchThinkMaxK1601))))))))))))

/-- Theorem 4: IR boundary evaluator matches `isThinkCutBoundary1601` for every `tok`. -/
theorem ir_boundary_matches_spec_1601 (tok : Nat) :
    evalBool { u64Val := fun _ => tok, boolVal := fun _ => false }
      irQ4BatchThinkCutIsBoundary1601Expr = isThinkCutBoundary1601 tok := by
  unfold irQ4BatchThinkCutIsBoundary1601Expr isThinkCutBoundary1601
  simp only [q4ThinkCloseTok1601, q4ImEndTok1601, evalBool, evalU64,
        LeanSonic.Core.HardwareAxioms.u64MaxNat]
  by_cases h1 : tok = 248069 <;> by_cases h2 : tok = 248046 <;> simp [h1, h2]

/-- Theorem 5: IR closed-form keep matches `cutKeepClosedForm1601` for bounded `firstBoundaryIdx`. -/
theorem ir_cut_keep_matches_spec_1601
    (origKeep firstBoundaryIdx : Nat) (hasBoundary : Bool)
    (hBnd : firstBoundaryIdx + 1 ≤ LeanSonic.Core.HardwareAxioms.u64MaxNat) :
    evalU64
      { u64Val := fun k => if k == "orig_keep" then origKeep else firstBoundaryIdx
        boolVal := fun _ => hasBoundary }
      irQ4BatchThinkCutKeep1601Expr =
    cutKeepClosedForm1601 origKeep firstBoundaryIdx hasBoundary := by
  unfold irQ4BatchThinkCutKeep1601Expr cutKeepClosedForm1601
  cases hasBoundary
  · simp [evalU64, evalBool]
  · simp only [evalU64, evalBool, ↓reduceIte,
      LeanSonic.Core.HardwareAxioms.satAdd64, LeanSonic.Core.HardwareAxioms.u64MaxNat] at hBnd ⊢
    have h1 : ("orig_keep" == "orig_keep") = true := rfl
    have h2 : ("first_boundary_idx" == "orig_keep") = false := rfl
    have h1min : Nat.min 18446744073709551615 1 = 1 := rfl
    have hsat : Nat.min 18446744073709551615 (firstBoundaryIdx + 1) = firstBoundaryIdx + 1 :=
      Nat.min_eq_right hBnd
    simp only [h1, h2, h1min, hsat, ↓reduceIte, Bool.false_eq_true]

/-- Theorem 6: Default-OFF and single-slot / C > 4 / post-thinking non-interference. -/
theorem ir_default_off_and_guards_1601 :
    evalBool { u64Val := fun k => if k == "c" then 2 else 7
               boolVal := fun k => k != "opt_in_enabled" }
      irQ4BatchThinkSpecEligible1601Expr = false ∧
    evalBool { u64Val := fun k => if k == "c" then 1 else 7
               boolVal := fun _ => true }
      irQ4BatchThinkSpecEligible1601Expr = false ∧
    evalBool { u64Val := fun k => if k == "c" then 5 else 7
               boolVal := fun _ => true }
      irQ4BatchThinkSpecEligible1601Expr = false ∧
    evalBool { u64Val := fun k => if k == "c" then 2 else 7
               boolVal := fun k => k != "all_in_thinking" }
      irQ4BatchThinkSpecEligible1601Expr = false ∧
    evalBool { u64Val := fun k => if k == "c" then 4 else 7
               boolVal := fun _ => true }
      irQ4BatchThinkSpecEligible1601Expr = true := by
  decide

def qwen4BatchThinkCut1601Fns : List FnDecl :=
  [ { name := "q4_batch_think_cut_is_boundary_1601_ir"
      doc := "Lean 4 SSOT (#1601): true iff verified target token ends unconstrained thinking (`</think>` = 248069 or `<|im_end|>` = 248046; `<|endoftext|>` = 248044 continues)."
      params := [("tok", .u64)]
      body := .retBool irQ4BatchThinkCutIsBoundary1601Expr }
  , { name := "q4_batch_think_cut_keep_1601_ir"
      doc := "Lean 4 SSOT (#1601): closed-form commit prefix `min(orig_keep, first_boundary_idx + 1)` when a verified thinking boundary is present."
      params := [("orig_keep", .u64), ("first_boundary_idx", .u64), ("has_boundary", .bool)]
      body := .retU64 irQ4BatchThinkCutKeep1601Expr }
  , { name := "q4_batch_think_spec_eligible_1601_ir"
      doc := "Lean 4 SSOT (#1601): opt-in continuous-batch pre-JSON thinking DFlash-2 gate (default OFF, C in 2..=4, all thinking, greedy, DFlash-2, no tool/static/slot masks, VRAM headroom, batch_k in 1..=7)."
      params :=
        [ ("opt_in_enabled", .bool)
        , ("any_guided", .bool)
        , ("all_in_thinking", .bool)
        , ("is_greedy", .bool)
        , ("has_dflash2", .bool)
        , ("no_tool_enforcer", .bool)
        , ("no_static_constraint", .bool)
        , ("no_slot_masks", .bool)
        , ("has_vram_headroom", .bool)
        , ("c", .u64)
        , ("batch_k", .u64) ]
      body := .retBool irQ4BatchThinkSpecEligible1601Expr } ]

end LeanSonic.Proofs.Qwen4BatchThinkCut1601
