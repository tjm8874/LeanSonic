import LeanSonic.Core.LowRustIR
import LeanSonic.Proofs.Rfc8259Number1426

/-!
# Issue `#1584` — Qwen4 JSON 13-State Direct Numeric Mask Equivalence & Delegation Soundness

Clean-room Lean 4 formalization reusing `LeanSonic.Proofs.Rfc8259Number1426.rfc8259NumStep1426`
as the single source of truth (zero duplicated numeric syntax tables):

1. **Direct 13-State Walk == Stack-Popping Reference (`num_direct_equiv_stack_ref_1584`)**:
   Stepping `st : Nat` (`0..12`) directly with `rfc8259NumStep1426` and delegating `&bytes[i..]`
   (inclusive of the delegating byte `b`) to the normalized parent frame on `13` (`DELEGATE_PARENT`)
   is bit-for-bit equivalent to `GrammarState::advance_bytes` for all byte sequences and parents.
2. **Inclusive Delegation Offset (`num_direct_delegate_includes_trigger_byte_1584`) &
   Wrong-Skip Counterexample (`num_direct_wrong_skip_counterexample_1584`)**:
   Proves `&bytes[i..]` must include the triggering byte `b` and exhibits the constructive
   counterexample (`IntDigits` + `",\""`) where skipping `b` (`&bytes[i+1..]`) fails.
3. **First-Byte Completeness Across All `13 × 256` Pairs**:
   - The 7 non-accepting states (`{0,1,4,5,8,10,11}`) never return `DELEGATE_PARENT` (`13`) for
     any byte `0..255` (`rfc8259_non_accepting_never_delegates_1584`).
   - All 13 states' local numeric first-byte mask matches `rfc8259NumStep1426 st b < 13` exactly
     for every `(st, b) ∈ [0..12] × [0..255]` (`rfc8259_local_first_byte_exact_1584`).
   - All 6 accepting states (`{2,3,6,7,9,12}`) return `DELEGATE_PARENT` (`13`) for every byte
     outside their local numeric set (`rfc8259_accepting_nonlocal_delegates_1584`), proving the
     exact first-byte mask is `local_bytes(st) ∪ parent_allowed_bytes` with 0 `advance_byte` clones.
4. **Parent-Type Eligibility (`Empty` / `Literal`)**:
   - Empty parent rejects every non-empty delegated suffix (`num_direct_empty_parent_rejects_nonempty_1584`).
   - Non-empty `Literal` parent rejects any delegated suffix whose first byte differs from `rem[0]`
     (`num_direct_literal_parent_first_byte_filter_1584`).
-/

namespace LeanSonic.Proofs.GrammarNumericDirect1584

open LeanSonic.Core.LowRustIR
open LeanSonic.Proofs.Rfc8259Number1426

-- ============================================================================
-- 1. Direct 13-State Numeric Walker vs Stack-Popping Reference
-- ============================================================================

/-- Direct 13-state numeric prefix acceptance with zero `Vec<Frame>` cloning.
    Delegates `b :: bs` (inclusive of `b`) to `parentAccept` when `rfc8259NumStep1426 st b = 13`. -/
def runNumDirect1584 (st : Nat) (parentAccept : List Nat → Bool) : List Nat → Bool
  | [] => true
  | b :: bs =>
      let nxt := rfc8259NumStep1426 st b
      if nxt < 13 then runNumDirect1584 nxt parentAccept bs
      else if nxt == rfc8259DelegateParent1426 then parentAccept (b :: bs)
      else false

/-- Stack-based single-byte step model mirroring `GrammarState::advance_byte` (`grammar.rs:1480`). -/
inductive NumStackState1584 where
  | numTop (st : Nat)
  | parentPending (rem : List Nat)
  deriving Repr, DecidableEq

/-- Reference stack execution matching `GrammarState::advance_bytes` over `[Frame::Num*]`. -/
def runNumStackRef1584 (st : Nat) (parentAccept : List Nat → Bool) : List Nat → Bool
  | [] => true
  | b :: bs =>
      match rfc8259NumStep1426 st b with
      | 0 => runNumStackRef1584 0 parentAccept bs
      | 1 => runNumStackRef1584 1 parentAccept bs
      | 2 => runNumStackRef1584 2 parentAccept bs
      | 3 => runNumStackRef1584 3 parentAccept bs
      | 4 => runNumStackRef1584 4 parentAccept bs
      | 5 => runNumStackRef1584 5 parentAccept bs
      | 6 => runNumStackRef1584 6 parentAccept bs
      | 7 => runNumStackRef1584 7 parentAccept bs
      | 8 => runNumStackRef1584 8 parentAccept bs
      | 9 => runNumStackRef1584 9 parentAccept bs
      | 10 => runNumStackRef1584 10 parentAccept bs
      | 11 => runNumStackRef1584 11 parentAccept bs
      | 12 => runNumStackRef1584 12 parentAccept bs
      | 13 => parentAccept (b :: bs)
      | _ => false

/-- **Theorem 1 (`num_direct_equiv_stack_ref_1584`)**:
    For every initial state `st`, every parent predicate `parentAccept`, and every byte list `xs`,
    direct 13-state stepping is identically equal to the stack-based reference. -/
theorem num_direct_equiv_stack_ref_1584
    (parentAccept : List Nat → Bool) :
    ∀ (xs : List Nat) (st : Nat),
      runNumDirect1584 st parentAccept xs = runNumStackRef1584 st parentAccept xs
  | [], _ => rfl
  | b :: bs, st => by
      simp only [runNumDirect1584, runNumStackRef1584, rfc8259DelegateParent1426]
      generalize h : rfc8259NumStep1426 st b = n
      match n with
      | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 =>
          simp only [show (0 < 13) from by decide, show (1 < 13) from by decide,
            show (2 < 13) from by decide, show (3 < 13) from by decide,
            show (4 < 13) from by decide, show (5 < 13) from by decide,
            show (6 < 13) from by decide, show (7 < 13) from by decide,
            show (8 < 13) from by decide, show (9 < 13) from by decide,
            show (10 < 13) from by decide, show (11 < 13) from by decide,
            show (12 < 13) from by decide, ite_true]
          exact num_direct_equiv_stack_ref_1584 parentAccept bs _
      | 13 => rfl
      | n + 14 =>
          have hNotLt : ¬ (n + 14 < 13) := by omega
          have hNe13 : (n + 14 == 13) = false := by
            simp only [beq_eq_false_iff_ne]
            omega
          simp [hNotLt, hNe13]

/-- **Theorem 2 (`num_direct_delegate_includes_trigger_byte_1584`)**:
    On `DELEGATE_PARENT`, the delegating byte `b` MUST be passed as the head of `b :: bs`. -/
theorem num_direct_delegate_includes_trigger_byte_1584
    (st b : Nat) (bs : List Nat) (parentAccept : List Nat → Bool)
    (hDel : rfc8259NumStep1426 st b = rfc8259DelegateParent1426) :
    runNumDirect1584 st parentAccept (b :: bs) = parentAccept (b :: bs) := by
  simp [runNumDirect1584, hDel, rfc8259DelegateParent1426]

/-- Erroneous delegate-skip variant that drops `b` (passing `bs` instead of `b :: bs`). -/
def runNumDirectWrongSkip1584 (st : Nat) (parentAccept : List Nat → Bool) : List Nat → Bool
  | [] => true
  | b :: bs =>
      let nxt := rfc8259NumStep1426 st b
      if nxt < 13 then runNumDirectWrongSkip1584 nxt parentAccept bs
      else if nxt == rfc8259DelegateParent1426 then parentAccept bs
      else false

/-- **Theorem 3 (`num_direct_wrong_skip_counterexample_1584`)**:
    Constructive negative example: on `IntDigits` (`3`) with token `",\""` (`[44, 34]`) and
    parent expecting `",\""`, inclusive delegation accepts (`true`) while skipping byte `b`
    erroneously rejects (`false`). -/
theorem num_direct_wrong_skip_counterexample_1584 :
    let parent := fun ys => decide (ys = [44, 34])
    runNumDirect1584 rfc8259IntDigits1426 parent [44, 34] = true ∧
    runNumDirectWrongSkip1584 rfc8259IntDigits1426 parent [44, 34] = false := by
  decide

-- ============================================================================
-- 2. Exhaustive 13 × 256 First-Byte Partition Theorems
-- ============================================================================

/-- Closed-form local numeric byte set for each of the 13 states (zero `advance_byte` cloning). -/
def numLocalFirstByte1584 (st b : Nat) : Bool :=
  if st == 0 || st == 4 then b == 45 || isAsciiDigit1426 b
  else if st == 1 || st == 5 || st == 8 || st == 11 then isAsciiDigit1426 b
  else if st == 2 then false
  else if st == 3 || st == 12 then isAsciiDigit1426 b
  else if st == 6 then b == 46 || isExpMarker1426 b
  else if st == 7 then isAsciiDigit1426 b || b == 46 || isExpMarker1426 b
  else if st == 9 then isAsciiDigit1426 b || isExpMarker1426 b
  else if st == 10 then isExpSign1426 b || isAsciiDigit1426 b
  else false

/-- **Theorem 4 (`rfc8259_local_first_byte_exact_1584`)**:
    For ALL `st < 13` and ALL bytes `b : Nat`, `numLocalFirstByte1584 st b` holds iff
    `rfc8259NumStep1426 st b < 13`. -/
theorem rfc8259_local_first_byte_exact_1584 (st b : Nat) (hSt : st < 13) :
    numLocalFirstByte1584 st b = decide (rfc8259NumStep1426 st b < 13) := by
  have hCases :
      st = 0 ∨ st = 1 ∨ st = 2 ∨ st = 3 ∨ st = 4 ∨ st = 5 ∨ st = 6 ∨
      st = 7 ∨ st = 8 ∨ st = 9 ∨ st = 10 ∨ st = 11 ∨ st = 12 := by omega
  rcases hCases with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
    (simp [numLocalFirstByte1584, rfc8259NumStep1426, isAsciiDigit1426, isAsciiDigit1To9_1426,
      isExpMarker1426, isExpSign1426];
     all_goals (try split); all_goals (try split); all_goals (try split);
     all_goals (try simp_all); all_goals (try omega); all_goals (try (intro _; exact Nat.le_or_gt _ _)))

/-- **Theorem 5 (`rfc8259_non_accepting_never_delegates_1584`)**:
    The 7 non-accepting states `{0, 1, 4, 5, 8, 10, 11}` NEVER return `DELEGATE_PARENT` (`13`)
    for any byte `b : Nat`. -/
theorem rfc8259_non_accepting_never_delegates_1584 (st b : Nat)
    (hNonAcc : st = 0 ∨ st = 1 ∨ st = 4 ∨ st = 5 ∨ st = 8 ∨ st = 10 ∨ st = 11) :
    rfc8259NumStep1426 st b ≠ rfc8259DelegateParent1426 := by
  rcases hNonAcc with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
    (simp [rfc8259NumStep1426, rfc8259DelegateParent1426];
     all_goals (try split); all_goals (try split); all_goals (try split);
     all_goals (try simp_all); all_goals (try omega); all_goals (try (intro _; exact Nat.le_or_gt _ _)))

/-- **Theorem 6 (`rfc8259_accepting_nonlocal_delegates_1584`)**:
    The 6 accepting states `{2, 3, 6, 7, 9, 12}` return `DELEGATE_PARENT` (`13`) for EVERY byte
    not in `numLocalFirstByte1584 st`, justifying `allowed_first = local(st) ∪ parent_allowed`. -/
theorem rfc8259_accepting_nonlocal_delegates_1584 (st b : Nat)
    (hAcc : st = 2 ∨ st = 3 ∨ st = 6 ∨ st = 7 ∨ st = 9 ∨ st = 12) :
    numLocalFirstByte1584 st b = true ∨ rfc8259NumStep1426 st b = rfc8259DelegateParent1426 := by
  rcases hAcc with rfl | rfl | rfl | rfl | rfl | rfl <;>
    (simp [numLocalFirstByte1584, rfc8259NumStep1426, rfc8259DelegateParent1426,
      isAsciiDigit1426, isExpMarker1426];
     all_goals (try split); all_goals (try split); all_goals (try split);
     all_goals (try simp_all); all_goals (try omega); all_goals (try (intro _; exact Nat.le_or_gt _ _)))

/-- **Theorem 7 (`num_direct_empty_parent_rejects_nonempty_1584`)**:
    An empty normalized parent rejects every non-empty delegated byte slice. -/
theorem num_direct_empty_parent_rejects_nonempty_1584
    (st b : Nat) (bs : List Nat)
    (hDel : rfc8259NumStep1426 st b = rfc8259DelegateParent1426) :
    runNumDirect1584 st (fun ys => ys.isEmpty) (b :: bs) = false := by
  simp [runNumDirect1584, hDel, rfc8259DelegateParent1426]

/-- **Theorem 8 (`num_direct_literal_parent_first_byte_filter_1584`)**:
    If a `Literal` parent expects remaining prefix starting with `r0`, any delegated slice
    `b :: bs` with `b ≠ r0` is immediately rejected without inspecting `bs`. -/
theorem num_direct_literal_parent_first_byte_filter_1584
    (st b r0 : Nat) (bs : List Nat) (litTailAccept : List Nat → Bool)
    (hDel : rfc8259NumStep1426 st b = rfc8259DelegateParent1426)
    (hNe : b ≠ r0) :
    let parentAccept := fun ys =>
      match ys with
      | [] => true
      | c :: cs => decide (c = r0) && litTailAccept cs
    runNumDirect1584 st parentAccept (b :: bs) = false := by
  simp [runNumDirect1584, hDel, rfc8259DelegateParent1426, hNe]

-- ============================================================================
-- 3. Layer 2 LowRustIR Verified Codegen Exports
-- ============================================================================

def grammarNumDirectEligible1584 (enabled awaitingCtrl parentOk : Bool) (stId : Nat) : Bool :=
  enabled && !awaitingCtrl && parentOk && decide (stId < 13)

def grammarNumStepIsLocal1584 (nxt : Nat) : Bool :=
  decide (nxt < 13)

def grammarNumStepIsDelegate1584 (nxt : Nat) : Bool :=
  decide (nxt == rfc8259DelegateParent1426)

def irGrammarNumDirectEligible1584Expr : BoolExpr :=
  .and (.var "enabled")
    (.and (.not (.var "awaiting_ctrl"))
      (.and (.var "parent_ok") (.lt (.var "st_id") (.lit 13))))

def irGrammarNumStepIsLocal1584Expr : BoolExpr :=
  .lt (.var "nxt") (.lit 13)

def irGrammarNumStepIsDelegate1584Expr : BoolExpr :=
  .eq (.var "nxt") (.lit 13)

theorem ir_grammar_num_direct_eligible_1584_equiv
    (enabled awaitingCtrl parentOk : Bool) (stId : Nat) :
    evalBool
      { u64Val := fun k => match k with | "st_id" => stId | _ => 0
        boolVal := fun k => match k with
          | "enabled" => enabled
          | "awaiting_ctrl" => awaitingCtrl
          | "parent_ok" => parentOk
          | _ => false }
      irGrammarNumDirectEligible1584Expr =
    grammarNumDirectEligible1584 enabled awaitingCtrl parentOk stId := by
  cases enabled <;> cases awaitingCtrl <;> cases parentOk <;>
    simp [evalBool, evalU64, irGrammarNumDirectEligible1584Expr, grammarNumDirectEligible1584,
      LeanSonic.Core.HardwareAxioms.u64MaxNat]

theorem ir_grammar_num_step_is_local_1584_equiv (nxt : Nat) :
    evalBool
      { u64Val := fun k => match k with | "nxt" => nxt | _ => 0
        boolVal := fun _ => false }
      irGrammarNumStepIsLocal1584Expr =
    grammarNumStepIsLocal1584 nxt := by
  rfl

theorem ir_grammar_num_step_is_delegate_1584_equiv (nxt : Nat) :
    evalBool
      { u64Val := fun k => match k with | "nxt" => nxt | _ => 0
        boolVal := fun _ => false }
      irGrammarNumStepIsDelegate1584Expr =
    grammarNumStepIsDelegate1584 nxt := by
  rfl

def grammarNumericDirect1584Fns : List FnDecl :=
  [ { name := "grammar_num_direct_eligible_1584_ir"
      doc := "SSOT #1584: enable direct 13-state numeric mask/uniqueness fast path iff enabled, not awaiting control opener, normalized parent is Empty or non-empty Literal, and st_id < 13."
      params := [("enabled", .bool), ("awaiting_ctrl", .bool), ("parent_ok", .bool), ("st_id", .u64)]
      body := .retBool irGrammarNumDirectEligible1584Expr }
  , { name := "grammar_num_step_is_local_1584_ir"
      doc := "SSOT #1584: true iff rfc8259_num_step_1426_ir stays inside the 13 numeric DFA states (0..12)."
      params := [("nxt", .u64)]
      body := .retBool irGrammarNumStepIsLocal1584Expr }
  , { name := "grammar_num_step_is_delegate_1584_ir"
      doc := "SSOT #1584: true iff rfc8259_num_step_1426_ir delegates inclusive &bytes[i..] to normalized parent (13)."
      params := [("nxt", .u64)]
      body := .retBool irGrammarNumStepIsDelegate1584Expr }
  ]

end LeanSonic.Proofs.GrammarNumericDirect1584
