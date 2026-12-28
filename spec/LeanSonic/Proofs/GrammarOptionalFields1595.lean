import LeanSonic.Core.LowRustIR

/-!
# Issue #1595 — Qwen4 JSON Optional `ObjectFields` Direct First-Byte & Single-Step Bucket Scan

Formally proves:
1. **Direct `allowed_bytes()` equivalence (`opt_fields_allowed_first_byte_equiv_1595`)**:
   For a normalized top-of-stack `Frame::ObjectFields` with `idx < len`, current property optional
   (`!is_required`), and `additional_properties == false`, the exact set of first bytes accepted
   by the 256-way `advance_byte` reference loop is `{ keyFirstByte(emitted_any) } ∪ (if !anyLaterReq then { '}' } else ∅)`
   where `keyFirstByte(false) = 34 ('"')` and `keyFirstByte(true) = 44 (',')`.
2. **Early-close soundness & counterexample (`opt_fields_early_close_blocked_when_later_required_1595`)**:
   When a later required property exists (`anyLaterReq = true`), `'}'` (125) is strictly rejected,
   whereas omitting the `!anyLaterReq` guard erroneously accepts `'}'`.
3. **Single-`advance_byte` suffix-check equivalence (`opt_fields_single_step_suffix_equiv_1595`)**:
   For any non-empty token `b0 :: rest`, checking `advance_bytes(s, b0 :: rest)` is identically
   equal to computing `s1 = advance_byte(s, b0)` once per first-byte bucket and checking
   `advance_bytes(s1, rest)` (with 1-byte tokens accepted immediately and empty-stack root close
   rejecting any non-empty suffix).
-/

namespace LeanSonic.Proofs.GrammarOptionalFields1595

open LeanSonic.Core.LowRustIR

def optFieldsByteQuote1595 : Nat := 34       -- '"'
def optFieldsByteComma1595 : Nat := 44       -- ','
def optFieldsByteCloseBrace1595 : Nat := 125 -- '}'

/-- Eligibility predicate for direct `ObjectFields` first-byte / single-step scan. -/
def optFieldsDirectEligible1595 (idx len : Nat) (isRequired additionalProps : Bool) : Bool :=
  decide (idx < len) && !isRequired && !additionalProps

/-- First byte of the emitted optional property literal: `','` if `emitted_any`, else `'"'`. -/
def optFieldsKeyFirstByte1595 (emittedAny : Bool) : Nat :=
  if emittedAny then optFieldsByteComma1595 else optFieldsByteQuote1595

/-- Reference 256-way `ObjectFields::advance_byte` acceptance predicate when `additional_properties == false`. -/
def optFieldsRefAcceptFirstByte1595 (emittedAny anyLaterReq : Bool) (b : Nat) : Bool :=
  if b == optFieldsByteCloseBrace1595 && !anyLaterReq then
    true
  else
    b == optFieldsKeyFirstByte1595 emittedAny

/-- Arm B direct closed-form first-byte membership predicate (zero stack cloning). -/
def optFieldsDirectFirstByte1595 (emittedAny anyLaterReq : Bool) (b : Nat) : Bool :=
  (b == optFieldsKeyFirstByte1595 emittedAny) ||
    (!anyLaterReq && b == optFieldsByteCloseBrace1595)

/-- **Theorem 1 (`opt_fields_allowed_first_byte_equiv_1595`)**:
    For all `emittedAny`, `anyLaterReq`, and every byte `b : Nat`, direct first-byte computation
    matches the reference `advance_byte` loop identically. -/
theorem opt_fields_allowed_first_byte_equiv_1595
    (emittedAny anyLaterReq : Bool) (b : Nat) :
    optFieldsDirectFirstByte1595 emittedAny anyLaterReq b =
      optFieldsRefAcceptFirstByte1595 emittedAny anyLaterReq b := by
  unfold optFieldsDirectFirstByte1595 optFieldsRefAcceptFirstByte1595
  cases anyLaterReq <;> cases h : (b == optFieldsByteCloseBrace1595) <;> simp

/-- **Theorem 2 (`opt_fields_distinct_key_and_close_1595`)**:
    The property opener byte (`'"'` or `','`) is strictly distinct from `'}'` (`125`), so at most
    two distinct first bytes can ever be enabled. -/
theorem opt_fields_distinct_key_and_close_1595 (emittedAny : Bool) :
    optFieldsKeyFirstByte1595 emittedAny ≠ optFieldsByteCloseBrace1595 := by
  cases emittedAny <;> decide

/-- Buggy first-byte predicate that forgets to check `!anyLaterReq` before allowing `'}'`. -/
def optFieldsBuggyAllowClose1595 (emittedAny : Bool) (b : Nat) : Bool :=
  (b == optFieldsKeyFirstByte1595 emittedAny) || (b == optFieldsByteCloseBrace1595)

/-- **Theorem 3 (`opt_fields_early_close_blocked_when_later_required_1595`)**:
    Constructive negative control: when a later required property exists (`anyLaterReq = true`),
    the verified predicate rejects `'}'` (`false`) while the unguarded variant erroneously accepts it. -/
theorem opt_fields_early_close_blocked_when_later_required_1595 (emittedAny : Bool) :
    optFieldsDirectFirstByte1595 emittedAny true optFieldsByteCloseBrace1595 = false ∧
    optFieldsBuggyAllowClose1595 emittedAny optFieldsByteCloseBrace1595 = true := by
  cases emittedAny <;> decide

/-- Abstract deterministic byte stepper model matching `GrammarState::advance_bytes`. -/
def advanceBytesModel1595 {S : Type} (step : S → Nat → Option S) : S → List Nat → Option S
  | s, [] => some s
  | s, b :: bs =>
      match step s b with
      | none => none
      | some s1 => advanceBytesModel1595 step s1 bs

/-- **Theorem 4 (`opt_fields_single_step_suffix_equiv_1595`)**:
    Hoisting `step s b0` once per first-byte bucket and checking `rest` against `s1`
    is identically equivalent to calling `advanceBytesModel1595 step s (b0 :: rest)` per candidate. -/
theorem opt_fields_single_step_suffix_equiv_1595
    {S : Type} (step : S → Nat → Option S) (s : S) (b0 : Nat) (rest : List Nat) :
    (advanceBytesModel1595 step s (b0 :: rest)).isSome =
      match step s b0 with
      | none => false
      | some s1 => (advanceBytesModel1595 step s1 rest).isSome := by
  cases h : step s b0 <;> simp [advanceBytesModel1595, h]

/-- **Theorem 5 (`opt_fields_single_byte_token_immediate_1595`)**:
    For a 1-byte token `[b0]`, once `step s b0 = some s1`, acceptance is unconditionally `true`. -/
theorem opt_fields_single_byte_token_immediate_1595
    {S : Type} (step : S → Nat → Option S) (s s1 : S) (b0 : Nat)
    (h : step s b0 = some s1) :
    (advanceBytesModel1595 step s [b0]).isSome = true := by
  simp [advanceBytesModel1595, h]

/-- **Theorem 6 (`opt_fields_root_close_rejects_nonempty_suffix_1595`)**:
    When `step s b0 = some s1` leaves an empty stack (`∀ b, step s1 b = none`), a token `b0 :: rest`
    is accepted if and only if `rest = []` (e.g., `"}}"` is rejected at root). -/
theorem opt_fields_root_close_rejects_nonempty_suffix_1595
    {S : Type} (step : S → Nat → Option S) (s s1 : S) (b0 : Nat) (rest : List Nat)
    (hStep : step s b0 = some s1)
    (hEmpty : ∀ b, step s1 b = none) :
    (advanceBytesModel1595 step s (b0 :: rest)).isSome = rest.isEmpty := by
  cases rest with
  | nil => simp [advanceBytesModel1595, hStep]
  | cons b1 bs => simp [advanceBytesModel1595, hStep, hEmpty b1]

-- ============================================================================
-- Layer 2 LowRustIR Codegen Functions
-- ============================================================================

def irOptFieldsDirectEligible1595Expr : BoolExpr :=
  .and (.and (.lt (.var "idx") (.var "len")) (.not (.var "is_required")))
    (.not (.var "additional_props"))

def irOptFieldsKeyFirstByte1595Expr : U64Expr :=
  .ite (.var "emitted_any") (.lit optFieldsByteComma1595) (.lit optFieldsByteQuote1595)

def irOptFieldsCloseAllowed1595Expr : BoolExpr :=
  .not (.var "any_later_required")

def grammarOptionalFields1595Fns : List FnDecl :=
  [ { name := "grammar_opt_fields_direct_eligible_1595_ir"
      doc := "Lean #1595 LowRustIR: true iff top ObjectFields frame is eligible for direct optional-field first-byte & single-step scan (`idx < len && !is_required && !additional_props`)."
      params := [("idx", .u64), ("len", .u64), ("is_required", .bool), ("additional_props", .bool)]
      body := .retBool irOptFieldsDirectEligible1595Expr }
  , { name := "grammar_opt_fields_key_first_byte_1595_ir"
      doc := "Lean #1595 LowRustIR: first byte of optional ObjectFields property opener (`','` if emitted_any else `'\"'`)."
      params := [("emitted_any", .bool)]
      body := .retU64 irOptFieldsKeyFirstByte1595Expr }
  , { name := "grammar_opt_fields_close_allowed_1595_ir"
      doc := "Lean #1595 LowRustIR: true iff `'}'` is allowed at an optional ObjectFields position (`!any_later_required`)."
      params := [("any_later_required", .bool)]
      body := .retBool irOptFieldsCloseAllowed1595Expr } ]

end LeanSonic.Proofs.GrammarOptionalFields1595
