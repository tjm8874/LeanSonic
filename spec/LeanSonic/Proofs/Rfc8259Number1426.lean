import LeanSonic.Core.LowRustIR

/-!
  LeanSonic — Issue `#1426`: RFC 8259 Section 6 JSON Number / Integer Strict DFA SSOT
  ====================================================================================
  Single-Location Lean 4 SSOT for `crates/leansonic-core/src/grammar.rs` numeric grammar
  states and transitions (`basalt#4274` self-audit):

  1. Forbids leading zeros in integer & number significands (`"01"`, `"-00"`, `"-00.5"` rejected;
     `"0"`, `"-0"`, `"0.05"`, `"0e0"` accepted).
  2. Accepts full RFC 8259 Section 6 scientific-notation exponents (`e`/`E`, optional `+`/`-`,
     `1*DIGIT` allowing exponent leading zeros such as `"1e-05"`, `"1E+007"`, `"0e0"`),
     while rejecting incomplete exponents (`"1e"`, `"1e-"`, `"1E+"`).
  3. Zero external crates, zero runtime allocations, `const fn` inlined via `LowRustIR`.
-/

namespace LeanSonic.Proofs.Rfc8259Number1426

open LeanSonic.Core.LowRustIR

-- ============================================================================
-- 1. Closed Numeric DFA State & Outcome Constants (SSOT)
-- ============================================================================

def rfc8259IntStart1426 : Nat := 0
def rfc8259IntAfterMinus1426 : Nat := 1
def rfc8259IntZero1426 : Nat := 2
def rfc8259IntDigits1426 : Nat := 3
def rfc8259NumStart1426 : Nat := 4
def rfc8259NumAfterMinus1426 : Nat := 5
def rfc8259NumZero1426 : Nat := 6
def rfc8259NumIntDigits1426 : Nat := 7
def rfc8259NumFracFirst1426 : Nat := 8
def rfc8259NumFracDigits1426 : Nat := 9
def rfc8259NumExpStart1426 : Nat := 10
def rfc8259NumExpFirst1426 : Nat := 11
def rfc8259NumExpDigits1426 : Nat := 12

/-- Sentinel returned by `rfc8259_num_step_1426_ir` when the current accepting numeric frame
    has terminated and byte `b` must be delegated to the parent grammar frame. -/
def rfc8259DelegateParent1426 : Nat := 13
/-- Sentinel returned by `rfc8259_num_step_1426_ir` when byte `b` is syntactically rejected. -/
def rfc8259Reject1426 : Nat := 14

-- ============================================================================
-- 2. Pure Mathematical Transition & Acceptance Specifications
-- ============================================================================

def isAsciiDigit1426 (b : Nat) : Bool :=
  decide (48 ≤ b) && decide (b ≤ 57)

def isAsciiDigit1To9_1426 (b : Nat) : Bool :=
  decide (49 ≤ b) && decide (b ≤ 57)

def isExpMarker1426 (b : Nat) : Bool :=
  b == 101 || b == 69 -- 'e' (101) | 'E' (69)

def isExpSign1426 (b : Nat) : Bool :=
  b == 43 || b == 45 -- '+' (43) | '-' (45)

def rfc8259NumIsAccepting1426 (st : Nat) : Bool :=
  st == 2 || st == 3 || st == 6 || st == 7 || st == 9 || st == 12

def rfc8259NumStep1426 (st b : Nat) : Nat :=
  if st == 0 then -- IntStart
    if b == 45 then 1
    else if b == 48 then 2
    else if isAsciiDigit1To9_1426 b then 3
    else 14
  else if st == 1 then -- IntAfterMinus
    if b == 48 then 2
    else if isAsciiDigit1To9_1426 b then 3
    else 14
  else if st == 2 then -- IntZero (accepting; no trailing digits)
    13
  else if st == 3 then -- IntDigits (accepting)
    if isAsciiDigit1426 b then 3 else 13
  else if st == 4 then -- NumStart
    if b == 45 then 5
    else if b == 48 then 6
    else if isAsciiDigit1To9_1426 b then 7
    else 14
  else if st == 5 then -- NumAfterMinus
    if b == 48 then 6
    else if isAsciiDigit1To9_1426 b then 7
    else 14
  else if st == 6 then -- NumZero (accepting; '.' or 'e'/'E' or delegate; NO digits!)
    if b == 46 then 8
    else if isExpMarker1426 b then 10
    else 13
  else if st == 7 then -- NumIntDigits (accepting)
    if isAsciiDigit1426 b then 7
    else if b == 46 then 8
    else if isExpMarker1426 b then 10
    else 13
  else if st == 8 then -- NumFracFirst
    if isAsciiDigit1426 b then 9 else 14
  else if st == 9 then -- NumFracDigits (accepting)
    if isAsciiDigit1426 b then 9
    else if isExpMarker1426 b then 10
    else 13
  else if st == 10 then -- NumExpStart
    if isExpSign1426 b then 11
    else if isAsciiDigit1426 b then 12
    else 14
  else if st == 11 then -- NumExpFirst
    if isAsciiDigit1426 b then 12 else 14
  else if st == 12 then -- NumExpDigits (accepting)
    if isAsciiDigit1426 b then 12 else 13
  else
    14

/-- Run the standalone RFC 8259 numeric DFA over a byte list (no parent frame: delegation = reject). -/
def runRfc8259Standalone1426 (initSt : Nat) : List Nat → Bool
  | [] => rfc8259NumIsAccepting1426 initSt
  | b :: bs =>
    let nxt := rfc8259NumStep1426 initSt b
    if nxt < 13 then runRfc8259Standalone1426 nxt bs else false

-- ============================================================================
-- 3. Constructive RFC 8259 Conformance Theorems
-- ============================================================================

/-- Leading zeros are strictly rejected in both integer (`"01"`, `"-00"`) and number (`"01"`, `"-00.5"`). -/
theorem rfc8259_rejects_leading_zeros_1426 :
    runRfc8259Standalone1426 rfc8259IntStart1426 [48, 49] = false ∧
    runRfc8259Standalone1426 rfc8259IntStart1426 [45, 48, 48] = false ∧
    runRfc8259Standalone1426 rfc8259NumStart1426 [48, 49] = false ∧
    runRfc8259Standalone1426 rfc8259NumStart1426 [45, 48, 48, 46, 53] = false := by
  decide

/-- Single zero, negative zero, and fractional zero are strictly accepted. -/
theorem rfc8259_accepts_valid_zeros_1426 :
    runRfc8259Standalone1426 rfc8259IntStart1426 [48] = true ∧
    runRfc8259Standalone1426 rfc8259IntStart1426 [45, 48] = true ∧
    runRfc8259Standalone1426 rfc8259NumStart1426 [48] = true ∧
    runRfc8259Standalone1426 rfc8259NumStart1426 [45, 48] = true ∧
    runRfc8259Standalone1426 rfc8259NumStart1426 [48, 46, 48, 53] = true := by
  decide

/-- Scientific notation exponents (`"1e-05"`, `"1E+007"`, `"0e0"`, `"2.5e-10"`) are accepted,
    while incomplete exponents (`"1e"`, `"1e-"`, `"1E+"`) and double exponents (`"1e2e3"`) are rejected. -/
theorem rfc8259_scientific_exponent_sound_1426 :
    runRfc8259Standalone1426 rfc8259NumStart1426 [49, 101, 45, 48, 53] = true ∧
    runRfc8259Standalone1426 rfc8259NumStart1426 [49, 69, 43, 48, 48, 55] = true ∧
    runRfc8259Standalone1426 rfc8259NumStart1426 [48, 101, 48] = true ∧
    runRfc8259Standalone1426 rfc8259NumStart1426 [50, 46, 53, 101, 45, 49, 48] = true ∧
    runRfc8259Standalone1426 rfc8259NumStart1426 [49, 101] = false ∧
    runRfc8259Standalone1426 rfc8259NumStart1426 [49, 101, 45] = false ∧
    runRfc8259Standalone1426 rfc8259NumStart1426 [49, 69, 43] = false ∧
    runRfc8259Standalone1426 rfc8259NumStart1426 [49, 101, 50, 101, 51] = false := by
  decide

/-- Only accepting states can ever return `rfc8259DelegateParent1426` (13). -/
theorem rfc8259_only_accepting_delegates_1426 (st b : Nat)
    (hDel : rfc8259NumStep1426 st b = rfc8259DelegateParent1426) :
    rfc8259NumIsAccepting1426 st = true := by
  unfold rfc8259NumStep1426 rfc8259DelegateParent1426 at hDel
  unfold rfc8259NumIsAccepting1426
  by_cases h0 : st = 0
  · subst h0; simp at hDel; split at hDel <;> try omega
    split at hDel <;> try omega
    split at hDel <;> omega
  · by_cases h1 : st = 1
    · subst h1; simp at hDel; split at hDel <;> try omega
      split at hDel <;> omega
    · by_cases h2 : st = 2
      · subst h2; rfl
      · by_cases h3 : st = 3
        · subst h3; rfl
        · by_cases h4 : st = 4
          · subst h4; simp at hDel; split at hDel <;> try omega
            split at hDel <;> try omega
            split at hDel <;> omega
          · by_cases h5 : st = 5
            · subst h5; simp at hDel; split at hDel <;> try omega
              split at hDel <;> omega
            · by_cases h6 : st = 6
              · subst h6; rfl
              · by_cases h7 : st = 7
                · subst h7; rfl
                · by_cases h8 : st = 8
                  · subst h8; simp at hDel; split at hDel <;> omega
                  · by_cases h9 : st = 9
                    · subst h9; rfl
                    · by_cases h10 : st = 10
                      · subst h10; simp at hDel; split at hDel <;> try omega
                        split at hDel <;> omega
                      · by_cases h11 : st = 11
                        · subst h11; simp at hDel; split at hDel <;> omega
                        · by_cases h12 : st = 12
                          · subst h12; rfl
                          · simp [h0, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12] at hDel

/-- `IntZero` (2) and `NumZero` (6) NEVER consume an ASCII digit (`'0'..'9'`). -/
theorem rfc8259_zero_never_consumes_digit_1426 (b : Nat) (hDig : isAsciiDigit1426 b = true) :
    rfc8259NumStep1426 rfc8259IntZero1426 b = rfc8259DelegateParent1426 ∧
    rfc8259NumStep1426 rfc8259NumZero1426 b = rfc8259DelegateParent1426 := by
  unfold isAsciiDigit1426 at hDig
  have hb : 48 ≤ b ∧ b ≤ 57 := by simpa using hDig
  constructor
  · rfl
  · unfold rfc8259NumStep1426 rfc8259NumZero1426 rfc8259DelegateParent1426 isExpMarker1426
    have h46 : (b == 46) = false := beq_false_of_ne (by omega)
    have h101 : (b == 101) = false := beq_false_of_ne (by omega)
    have h69 : (b == 69) = false := beq_false_of_ne (by omega)
    simp [h46, h101, h69]

-- ============================================================================
-- 4. Layer 2 `LowRustIR` One-Way Codegen
-- ============================================================================

private def irIsDigit (b : U64Expr) : BoolExpr :=
  .and (.le (.lit 48) b) (.le b (.lit 57))

private def irIsDigit1To9 (b : U64Expr) : BoolExpr :=
  .and (.le (.lit 49) b) (.le b (.lit 57))

private def irIsExpMarker (b : U64Expr) : BoolExpr :=
  .or (.eq b (.lit 101)) (.eq b (.lit 69))

private def irIsExpSign (b : U64Expr) : BoolExpr :=
  .or (.eq b (.lit 43)) (.eq b (.lit 45))

def irRfc8259NumIsAccepting1426Expr : BoolExpr :=
  let st := U64Expr.var "st"
  .or (.eq st (.lit 2))
    (.or (.eq st (.lit 3))
      (.or (.eq st (.lit 6))
        (.or (.eq st (.lit 7))
          (.or (.eq st (.lit 9))
            (.eq st (.lit 12))))))

def irRfc8259NumStep1426Expr : U64Expr :=
  let st := U64Expr.var "st"
  let b := U64Expr.var "b"
  .ite (.eq st (.lit 0))
    (.ite (.eq b (.lit 45)) (.lit 1)
      (.ite (.eq b (.lit 48)) (.lit 2)
        (.ite (irIsDigit1To9 b) (.lit 3) (.lit 14))))
  (.ite (.eq st (.lit 1))
    (.ite (.eq b (.lit 48)) (.lit 2)
      (.ite (irIsDigit1To9 b) (.lit 3) (.lit 14)))
  (.ite (.eq st (.lit 2)) (.lit 13)
  (.ite (.eq st (.lit 3))
    (.ite (irIsDigit b) (.lit 3) (.lit 13))
  (.ite (.eq st (.lit 4))
    (.ite (.eq b (.lit 45)) (.lit 5)
      (.ite (.eq b (.lit 48)) (.lit 6)
        (.ite (irIsDigit1To9 b) (.lit 7) (.lit 14))))
  (.ite (.eq st (.lit 5))
    (.ite (.eq b (.lit 48)) (.lit 6)
      (.ite (irIsDigit1To9 b) (.lit 7) (.lit 14)))
  (.ite (.eq st (.lit 6))
    (.ite (.eq b (.lit 46)) (.lit 8)
      (.ite (irIsExpMarker b) (.lit 10) (.lit 13)))
  (.ite (.eq st (.lit 7))
    (.ite (irIsDigit b) (.lit 7)
      (.ite (.eq b (.lit 46)) (.lit 8)
        (.ite (irIsExpMarker b) (.lit 10) (.lit 13))))
  (.ite (.eq st (.lit 8))
    (.ite (irIsDigit b) (.lit 9) (.lit 14))
  (.ite (.eq st (.lit 9))
    (.ite (irIsDigit b) (.lit 9)
      (.ite (irIsExpMarker b) (.lit 10) (.lit 13)))
  (.ite (.eq st (.lit 10))
    (.ite (irIsExpSign b) (.lit 11)
      (.ite (irIsDigit b) (.lit 12) (.lit 14)))
  (.ite (.eq st (.lit 11))
    (.ite (irIsDigit b) (.lit 12) (.lit 14))
  (.ite (.eq st (.lit 12))
    (.ite (irIsDigit b) (.lit 12) (.lit 13))
    (.lit 14)))))))))))))

def irRfc8259NumIsAccepting1426Fn : FnDecl :=
  { name := "rfc8259_num_is_accepting_1426_ir"
    doc := "Lean #1426 LowRustIR: true iff RFC 8259 numeric DFA state `st` is an accepting state."
    params := [("st", .u64)]
    body := .retBool irRfc8259NumIsAccepting1426Expr }

def irRfc8259NumStep1426Fn : FnDecl :=
  { name := "rfc8259_num_step_1426_ir"
    doc := "Lean #1426 LowRustIR: strict RFC 8259 Section 6 integer/number DFA transition (0..12 = next state, 13 = delegate to parent, 14 = reject)."
    params := [("st", .u64), ("b", .u64)]
    body := .retU64 irRfc8259NumStep1426Expr }

def rfc8259Number1426Fns : List FnDecl :=
  [ irRfc8259NumIsAccepting1426Fn
  , irRfc8259NumStep1426Fn ]

theorem ir_rfc8259_num_is_accepting_1426_exact (st : Nat) :
    let env : Env := { u64Val := fun s => if s == "st" then st else 0, boolVal := fun _ => false }
    evalBool env irRfc8259NumIsAccepting1426Expr = rfc8259NumIsAccepting1426 st := by
  simp only [irRfc8259NumIsAccepting1426Expr, rfc8259NumIsAccepting1426,
    evalBool, evalU64, LeanSonic.Core.HardwareAxioms.u64MaxNat]
  have h2 : Nat.min (2 ^ 64 - 1) 2 = 2 := by decide
  have h3 : Nat.min (2 ^ 64 - 1) 3 = 3 := by decide
  have h6 : Nat.min (2 ^ 64 - 1) 6 = 6 := by decide
  have h7 : Nat.min (2 ^ 64 - 1) 7 = 7 := by decide
  have h9 : Nat.min (2 ^ 64 - 1) 9 = 9 := by decide
  have h12 : Nat.min (2 ^ 64 - 1) 12 = 12 := by decide
  simp only [h2, h3, h6, h7, h9, h12, beq_self_eq_true, ↓reduceIte, Bool.or_assoc]
  rfl

theorem ir_rfc8259_num_step_1426_exact (st b : Nat) :
    let env : Env :=
      { u64Val := fun s => if s == "st" then st else if s == "b" then b else 0
        boolVal := fun _ => false }
    evalU64 env irRfc8259NumStep1426Expr = rfc8259NumStep1426 st b := by
  simp only [irRfc8259NumStep1426Expr, rfc8259NumStep1426,
    irIsDigit, irIsDigit1To9, irIsExpMarker, irIsExpSign,
    isAsciiDigit1426, isAsciiDigit1To9_1426, isExpMarker1426, isExpSign1426,
    evalBool, evalU64, LeanSonic.Core.HardwareAxioms.u64MaxNat]
  have h0 : Nat.min (2 ^ 64 - 1) 0 = 0 := by decide
  have h1 : Nat.min (2 ^ 64 - 1) 1 = 1 := by decide
  have h2 : Nat.min (2 ^ 64 - 1) 2 = 2 := by decide
  have h3 : Nat.min (2 ^ 64 - 1) 3 = 3 := by decide
  have h4 : Nat.min (2 ^ 64 - 1) 4 = 4 := by decide
  have h5 : Nat.min (2 ^ 64 - 1) 5 = 5 := by decide
  have h6 : Nat.min (2 ^ 64 - 1) 6 = 6 := by decide
  have h7 : Nat.min (2 ^ 64 - 1) 7 = 7 := by decide
  have h8 : Nat.min (2 ^ 64 - 1) 8 = 8 := by decide
  have h9 : Nat.min (2 ^ 64 - 1) 9 = 9 := by decide
  have h10 : Nat.min (2 ^ 64 - 1) 10 = 10 := by decide
  have h11 : Nat.min (2 ^ 64 - 1) 11 = 11 := by decide
  have h12 : Nat.min (2 ^ 64 - 1) 12 = 12 := by decide
  have h13 : Nat.min (2 ^ 64 - 1) 13 = 13 := by decide
  have h14 : Nat.min (2 ^ 64 - 1) 14 = 14 := by decide
  have h43 : Nat.min (2 ^ 64 - 1) 43 = 43 := by decide
  have h45 : Nat.min (2 ^ 64 - 1) 45 = 45 := by decide
  have h46 : Nat.min (2 ^ 64 - 1) 46 = 46 := by decide
  have h48 : Nat.min (2 ^ 64 - 1) 48 = 48 := by decide
  have h49 : Nat.min (2 ^ 64 - 1) 49 = 49 := by decide
  have h57 : Nat.min (2 ^ 64 - 1) 57 = 57 := by decide
  have h69 : Nat.min (2 ^ 64 - 1) 69 = 69 := by decide
  have h101 : Nat.min (2 ^ 64 - 1) 101 = 101 := by decide
  simp only [h0, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14,
    h43, h45, h46, h48, h49, h57, h69, h101, beq_self_eq_true, ↓reduceIte]
  rfl

end LeanSonic.Proofs.Rfc8259Number1426
