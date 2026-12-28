/-
  LeanSonic — Issue `#1609`: Grammar-Constrained Decoding EOS Soundness,
  Safe Pruning, and Dead-End Freedom
  ========================================================================
  Clean-room Lean 4 formalization (`0 sorry`, standard axioms only),
  reusing existing SSOT specifications without duplicating tables:
  - `LeanSonic.Proofs.Rfc8259Number1426` (`rfc8259NumIsAccepting1426`, `rfc8259NumStep1426`)
  - `LeanSonic.Proofs.GrammarBitset.StringAndJsonObj` (`isValidJsonEscapeByte968`,
    `stringBodyRefAccept968`, `stringBodyGroupedAccept968`)

  Attribution (clean-room mathematical formulation only; zero external code):
  - `GreatGramma` (`arXiv:2611.38514`, `arXiv:2502.05111`) — EOS lexer-flush soundness
    and strict disjointness between EOS IDs and ordinary character/control tokens.
  - `Aufbau` (`arXiv:2609.35425`) — Safe Pruning, Dead-End Freedom, and Tokenizer-Lifting.
  - `AGDecode` (`arXiv:2610.36105`, CC BY 4.0) — Prefix realizability framing.
-/

import LeanSonic.Core.LowRustIR
import LeanSonic.Proofs.Rfc8259Number1426
import LeanSonic.Proofs.GrammarBitset.StringAndJsonObj

namespace LeanSonic.Proofs.GrammarEosAndDeadEndFreedom

open LeanSonic.Core.LowRustIR
open LeanSonic.Proofs.Rfc8259Number1426
open LeanSonic.Proofs.GrammarBitset

-- ============================================================================
-- 1. EOS-Priority Token Mask & Transition Policy (LowRustIR SSOT)
-- ============================================================================

/-- Canonical token-admission decision enforcing strict EOS priority and
    disjointness from both normal byte-matching paths and control-opener IDs:
    - When `awaitingOpener = true`: ONLY non-EOS control openers are admitted.
    - Otherwise, when `isEos = true`: admitted iff `isAccepting = true`
      (never via `normalByteMatch`, even if `vocab_bytes[eos]` is non-empty ASCII!).
    - Otherwise (`!awaitingOpener && !isEos`): admitted iff `normalByteMatch = true`. -/
def grammarTokenAllowedEosPriority1609
    (isAccepting awaitingOpener isEos isControlOpener normalByteMatch : Bool) : Bool :=
  if awaitingOpener then
    isControlOpener && (!isEos)
  else if isEos then
    isAccepting
  else
    normalByteMatch

def irGrammarTokenAllowedEosPriority1609Expr : BoolExpr :=
  .or
    (.and (.var "awaiting_opener") (.and (.var "is_control_opener") (.not (.var "is_eos"))))
    (.and (.not (.var "awaiting_opener"))
      (.or
        (.and (.var "is_eos") (.var "is_accepting"))
        (.and (.not (.var "is_eos")) (.var "normal_byte_match"))))

def grammarTokenAllowedEosPriority1609Fn : FnDecl := {
  name := "grammar_token_allowed_eos_priority_1609_ir"
  doc := "Issue #1609: EOS-priority token mask & advance_token admission (blocks non-empty EOS tokens in unclosed grammar frames)."
  params := [
    ("is_accepting", .bool),
    ("awaiting_opener", .bool),
    ("is_eos", .bool),
    ("is_control_opener", .bool),
    ("normal_byte_match", .bool)
  ]
  body := .retBool irGrammarTokenAllowedEosPriority1609Expr
}

theorem grammar_token_allowed_eos_priority_1609_equiv
    (isAcc awaitOp isEos isCtrl normMatch : Bool) :
    evalBool
      { u64Val := fun _ => 0
        boolVal := fun k => match k with
          | "is_accepting" => isAcc
          | "awaiting_opener" => awaitOp
          | "is_eos" => isEos
          | "is_control_opener" => isCtrl
          | "normal_byte_match" => normMatch
          | _ => false }
      irGrammarTokenAllowedEosPriority1609Expr =
      grammarTokenAllowedEosPriority1609 isAcc awaitOp isEos isCtrl normMatch := by
  unfold irGrammarTokenAllowedEosPriority1609Expr grammarTokenAllowedEosPriority1609
  cases isAcc <;> cases awaitOp <;> cases isEos <;> cases isCtrl <;> cases normMatch <;> rfl

-- ============================================================================
-- 2. Abstract Grammar Frame Model Reusing Existing Lean SSOTs
-- ============================================================================

/-- Abstract single-frame grammar states mirroring `crates/leansonic-core/src/grammar.rs`
    across all 5 core frame families without duplicating numeric/escape tables. -/
inductive AbstractGrammarState1609 where
  /-- Closed/accepting root state (empty frame stack). -/
  | closed
  /-- Inside `Frame::StringBody { escaped }` (reuses `isValidJsonEscapeByte968`). -/
  | stringBody (escaped : Bool)
  /-- Inside RFC 8259 13-state numeric DFA (`0..12`, reuses `Rfc8259Number1426`). -/
  | number13 (st : Nat) (hLt : st < 13)
  /-- Inside `Frame::ObjectFields` with `reqRem` required fields still pending (`}` closes iff `reqRem = 0`). -/
  | objectFields (reqRem : Nat)
  /-- Inside `Frame::LiteralUnion` with remaining bytes `rem` (`[]` means already closed). -/
  | literalRem (rem : List UInt8)
  /-- Pre-grammar control-token opener gate (`awaiting_control_opener = true`). -/
  | controlOpener
  deriving DecidableEq

/-- Whether every open grammar structure in `s` is closed and the empty suffix `[]` is accepted. -/
def frameClosed1609 : AbstractGrammarState1609 → Bool
  | .closed => true
  | .stringBody _ => false
  | .number13 st _ => rfc8259NumIsAccepting1426 st
  | .objectFields _ => false
  | .literalRem [] => true
  | .literalRem (_ :: _) => false
  | .controlOpener => false

/-- Whether `s` is currently gated on an initial control-token opener. -/
def awaitingOpener1609 : AbstractGrammarState1609 → Bool
  | .controlOpener => true
  | _ => false

/-- Reference single-byte transition for `AbstractGrammarState1609` reusing
    `isValidJsonEscapeByte968` and `rfc8259NumStep1426`. -/
def stepByte1609 (s : AbstractGrammarState1609) (b : UInt8) : Option AbstractGrammarState1609 :=
  match s with
  | .closed => none
  | .stringBody true =>
    if isValidJsonEscapeByte968 b then some (.stringBody false) else none
  | .stringBody false =>
    if b == 34 then some .closed
    else if b == 92 then some (.stringBody true)
    else if 32 ≤ b.toNat then some (.stringBody false)
    else none
  | .number13 st _ =>
    let nxt := rfc8259NumStep1426 st b.toNat
    if h : nxt < 13 then some (.number13 nxt h) else none
  | .objectFields 0 =>
    if b == 125 then some .closed else none
  | .objectFields (k + 1) =>
    -- Abstract required-field completion step (modeled by field-closing byte `b = 44` / `"`).
    if b == 34 then some (.objectFields k) else none
  | .literalRem [] => none
  | .literalRem (c :: rest) =>
    if b == c then some (if rest.isEmpty then .closed else .literalRem rest) else none
  | .controlOpener => none

/-- Multi-byte reference advance (`GrammarState::advance_bytes`). -/
def advanceBytes1609 : AbstractGrammarState1609 → List UInt8 → Option AbstractGrammarState1609
  | s, [] => some s
  | s, b :: rest =>
    match stepByte1609 s b with
    | some s' => advanceBytes1609 s' rest
    | none => none

/-- Reference byte-string completion acceptance (`advanceBytes1609 s w` reaches a closed state). -/
def refAcceptsCompletion1609 (s : AbstractGrammarState1609) (w : List UInt8) : Bool :=
  match advanceBytes1609 s w with
  | some s' => frameClosed1609 s'
  | none => false

-- ============================================================================
-- 3. Theorem 1: EOS Soundness & Disjointness (`GreatGramma` arXiv:2611.38514)
-- ============================================================================

/-- **Theorem 1 (`eos_accepts_iff_frame_closed`)**:
    For ANY grammar state `s` and ANY EOS token (regardless of whether `vocab_bytes[eos]`
    is empty, `"<|im_end|>"`, or an ordinary printable ASCII byte), `grammarTokenAllowedEosPriority1609`
    admits the EOS token if and only if `!awaitingOpener1609 s ∧ frameClosed1609 s = true`
    (equivalently, the reference acceptor accepts the empty suffix `[]`). -/
theorem eos_accepts_iff_frame_closed
    (s : AbstractGrammarState1609) (isCtrl normMatch : Bool) :
    grammarTokenAllowedEosPriority1609
      (frameClosed1609 s) (awaitingOpener1609 s) true isCtrl normMatch = true ↔
      (awaitingOpener1609 s = false ∧ refAcceptsCompletion1609 s [] = true) := by
  cases s with
  | closed =>
    simp [grammarTokenAllowedEosPriority1609, frameClosed1609, awaitingOpener1609,
          refAcceptsCompletion1609, advanceBytes1609]
  | stringBody esc =>
    simp [grammarTokenAllowedEosPriority1609, frameClosed1609, awaitingOpener1609,
          refAcceptsCompletion1609, advanceBytes1609]
  | number13 st hLt =>
    simp [grammarTokenAllowedEosPriority1609, frameClosed1609, awaitingOpener1609,
          refAcceptsCompletion1609, advanceBytes1609]
  | objectFields k =>
    simp [grammarTokenAllowedEosPriority1609, frameClosed1609, awaitingOpener1609,
          refAcceptsCompletion1609, advanceBytes1609]
  | literalRem rem =>
    cases rem <;>
      simp [grammarTokenAllowedEosPriority1609, frameClosed1609, awaitingOpener1609,
            refAcceptsCompletion1609, advanceBytes1609]
  | controlOpener =>
    simp [grammarTokenAllowedEosPriority1609, frameClosed1609, awaitingOpener1609,
          refAcceptsCompletion1609, advanceBytes1609]

/-- **Theorem 1b (`eos_rejected_in_all_incomplete_witness_states`)**:
    Concrete mid-frame rejection witnesses (including non-empty printable EOS bytes
    `normMatch = true` from the `#1609` counterexample):
    - Open `StringBody { escaped := false }`
    - Backslash-pending `StringBody { escaped := true }` (`\`, valid 8-escape state)
    - Incomplete RFC 8259 numeric states: `IntAfterMinus` (`-`), `NumAfterMinus` (`-`),
      `NumFracFirst` (`0.`), `NumExpStart` (`1e`), `NumExpFirst` (`1e+`)
    - Unclosed `ObjectFields` and pending `ControlOpener`. -/
theorem eos_rejected_in_all_incomplete_witness_states (isCtrl normMatch : Bool) :
    grammarTokenAllowedEosPriority1609 (frameClosed1609 (.stringBody false)) false true isCtrl normMatch = false ∧
    grammarTokenAllowedEosPriority1609 (frameClosed1609 (.stringBody true)) false true isCtrl normMatch = false ∧
    grammarTokenAllowedEosPriority1609 (frameClosed1609 (.number13 1 (by omega))) false true isCtrl normMatch = false ∧
    grammarTokenAllowedEosPriority1609 (frameClosed1609 (.number13 5 (by omega))) false true isCtrl normMatch = false ∧
    grammarTokenAllowedEosPriority1609 (frameClosed1609 (.number13 8 (by omega))) false true isCtrl normMatch = false ∧
    grammarTokenAllowedEosPriority1609 (frameClosed1609 (.number13 10 (by omega))) false true isCtrl normMatch = false ∧
    grammarTokenAllowedEosPriority1609 (frameClosed1609 (.number13 11 (by omega))) false true isCtrl normMatch = false ∧
    grammarTokenAllowedEosPriority1609 (frameClosed1609 (.objectFields 0)) false true isCtrl normMatch = false ∧
    grammarTokenAllowedEosPriority1609 (frameClosed1609 .controlOpener) true true isCtrl normMatch = false := by
  cases isCtrl <;> cases normMatch <;> decide

-- ============================================================================
-- 4. Theorem 2: Safe Pruning & Tokenizer-Lifting (`Aufbau` arXiv:2609.35425)
-- ============================================================================

/-- Concatenation law for multi-byte grammar transitions (`Tokenizer-Lifting` base lemma). -/
theorem advance_bytes_append_1609 (s : AbstractGrammarState1609) (u v : List UInt8) :
    advanceBytes1609 s (u ++ v) =
      match advanceBytes1609 s u with
      | some s' => advanceBytes1609 s' v
      | none => none := by
  induction u generalizing s with
  | nil => rfl
  | cons b rest ih =>
    simp only [List.cons_append, advanceBytes1609]
    cases hStep : stepByte1609 s b with
    | none => rfl
    | some s' => exact ih s'

/-- **Theorem 2 (`safe_pruning_preserves_witness`)**:
    Suppose a fast mask `fastAllows s tokBytes` is complete with respect to reference
    prefix advancement (`(advanceBytes1609 s tokBytes).isSome = true → fastAllows s tokBytes = true`).
    Then whenever the fast mask prunes (rejects) token `tokBytes` (`fastAllows s tokBytes = false`),
    NO continuation byte suffix `suffix` can ever complete `tokBytes ++ suffix` into an accepting
    (EOS-admitting) grammar state! -/
theorem safe_pruning_preserves_witness
    (fastAllows : AbstractGrammarState1609 → List UInt8 → Bool)
    (hComplete : ∀ s bs, (advanceBytes1609 s bs).isSome = true → fastAllows s bs = true)
    (s : AbstractGrammarState1609) (tokBytes suffix : List UInt8)
    (hPruned : fastAllows s tokBytes = false) :
    refAcceptsCompletion1609 s (tokBytes ++ suffix) = false := by
  unfold refAcceptsCompletion1609
  rw [advance_bytes_append_1609]
  cases hAdv : advanceBytes1609 s tokBytes with
  | none => rfl
  | some s' =>
    have hSome : (advanceBytes1609 s tokBytes).isSome = true := by simp [hAdv]
    have hAllow := hComplete s tokBytes hSome
    rw [hPruned] at hAllow
    cases hAllow

/-- Corollary connecting `GrammarBitset`'s `#968` grouped string-body fast mask directly to
    `safe_pruning_preserves_witness`: any token pruned by `stringBodyGroupedAccept968` cannot
    be accepted by `stringBodyRefAccept968`. -/
theorem string_body_968_safe_pruning
    (parentAllowed : UInt8 → Bool) (accParent : List UInt8 → Bool)
    (hSound : ∀ b0 tail, accParent (b0 :: tail) = true → parentAllowed b0 = true)
    (bytes : List UInt8)
    (hPruned : stringBodyGroupedAccept968 parentAllowed accParent bytes = false) :
    stringBodyRefAccept968 accParent bytes = false := by
  rw [← string_body_grouped_accept_equiv_968 parentAllowed accParent hSound bytes]
  exact hPruned

-- ============================================================================
-- 5. Theorem 3: Dead-End Freedom (`Aufbau` / `AGDecode`)
-- ============================================================================

/-- Explicit constructive shortest completion witness `completionWitness1609 s` under single-byte
    ASCII vocabulary coverage (quotes `"`, escape `n`, digit `0`, `}`, literal bytes). -/
def completionWitness1609 : AbstractGrammarState1609 → List UInt8
  | .closed => []
  | .stringBody false => [34]             -- `"`
  | .stringBody true => [110, 34]         -- `n"`
  | .number13 st _ =>
    if rfc8259NumIsAccepting1426 st then [] else [48] -- `'0'` completes every incomplete RFC 8259 state!
  | .objectFields 0 => [125]              -- `}`
  | .objectFields (k + 1) => List.replicate (k + 1) 34 ++ [125]
  | .literalRem rem => rem
  | .controlOpener => []

private theorem replicate_34_object_fields_1609 (k : Nat) :
    advanceBytes1609 (.objectFields k) (List.replicate k 34 ++ [125]) = some .closed := by
  induction k with
  | zero => rfl
  | succ m ih =>
    simp only [List.replicate_succ, List.cons_append, advanceBytes1609, stepByte1609, beq_self_eq_true, ↓reduceIte]
    exact ih

private theorem literal_rem_completes_1609 (rem : List UInt8) :
    refAcceptsCompletion1609 (.literalRem rem) rem = true := by
  induction rem with
  | nil => rfl
  | cons c rest ih =>
    cases rest with
    | nil =>
      simp [refAcceptsCompletion1609, advanceBytes1609, stepByte1609, frameClosed1609]
    | cons c2 rest2 =>
      unfold refAcceptsCompletion1609
      rw [advanceBytes1609, stepByte1609]
      simp only [beq_self_eq_true, ↓reduceIte, List.isEmpty_cons, Bool.false_eq_true]
      exact ih

private theorem number13_completes_with_zero_1609 (st : Nat) (hLt : st < 13) :
    refAcceptsCompletion1609 (.number13 st hLt)
      (if rfc8259NumIsAccepting1426 st then [] else [48]) = true := by
  match st with
  | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 => rfl

/-- **Theorem 3 (`reachable_state_dead_end_free`)**:
    Every non-control-opener grammar state `s` either already admits EOS (`frameClosed1609 s = true`)
    OR admits an explicit non-empty byte completion `w = completionWitness1609 s` that drives
    `advanceBytes1609 s w` to a closed EOS-accepting state (zero dead-ends under single-byte
    vocabulary coverage!). And `.controlOpener` transitions in 1 step via any non-EOS control opener. -/
theorem reachable_state_dead_end_free (s : AbstractGrammarState1609)
    (hNotCtrl : awaitingOpener1609 s = false) :
    frameClosed1609 s = true ∨
      (0 < (completionWitness1609 s).length ∧
       refAcceptsCompletion1609 s (completionWitness1609 s) = true) := by
  cases s with
  | closed =>
    exact Or.inl rfl
  | stringBody esc =>
    cases esc
    · exact Or.inr ⟨by decide, by decide⟩
    · exact Or.inr ⟨by decide, by decide⟩
  | number13 st hLt =>
    by_cases hAcc : rfc8259NumIsAccepting1426 st = true
    · exact Or.inl hAcc
    · have hFalse : rfc8259NumIsAccepting1426 st = false := Bool.eq_false_iff.mpr hAcc
      refine Or.inr ⟨?_, ?_⟩
      · simp [completionWitness1609, hFalse]
      · simpa [completionWitness1609] using number13_completes_with_zero_1609 st hLt
  | objectFields k =>
    cases k with
    | zero => exact Or.inr ⟨by decide, by decide⟩
    | succ m =>
      refine Or.inr ⟨?_, ?_⟩
      · simp [completionWitness1609]
      · unfold refAcceptsCompletion1609 completionWitness1609
        rw [replicate_34_object_fields_1609 (m + 1)]
        rfl
  | literalRem rem =>
    cases rem with
    | nil => exact Or.inl rfl
    | cons c rest =>
      exact Or.inr ⟨by simp [completionWitness1609], literal_rem_completes_1609 (c :: rest)⟩
  | controlOpener =>
    simp [awaitingOpener1609] at hNotCtrl

def grammarEosAndDeadEndFreedom1609Fns : List FnDecl := [
  grammarTokenAllowedEosPriority1609Fn
]

end LeanSonic.Proofs.GrammarEosAndDeadEndFreedom
