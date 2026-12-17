/-
  LeanSonic — SALT Ephemeral Reservation Lifecycle & Release Guard SSOT (`#1093`)
  ==============================================================================
  Constructive Lean 4 proofs (`0 sorry`, `0 native_decide`, `0` custom axioms) for:
    1. Closed ephemeral reservation lifecycle states (`Acquired = 0`, `Success = 1`,
       `Failure = 2`, `Cancel = 3`, `Released = 4`),
    2. Single-release budget conservation across every terminal outcome (`Success`,
       `Failure`, `Cancel`): returning ONLY the request's own ephemeral reservation
       once while preserving named-session and concurrent other-request budgets,
    3. Double-release idempotence (`Released -> Released` is a strict no-op) and
       named-session non-interference (`isNamed = true => shouldRelease = false`),
    4. Separation of budget release from Life Table completion learning (`Failure`
       and `Cancel` release budget without polluting completed-session statistics),
    5. Universal `LowRustIR` equivalence theorems for all 4 emitted Rust SSOT guards.
-/

import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.SaltReleaseGuard1093

open LeanSonic.Core.LowRustIR
open LeanSonic.Core.HardwareAxioms

-- ============================================================================
-- 1. Closed Lifecycle Codes (`salt_admission.rs` / `http_server.rs`, `#1093`)
-- ============================================================================

def saltPhaseAcquired1093 : Nat := 0
def saltOutcomeSuccess1093 : Nat := 1
def saltOutcomeFailure1093 : Nat := 2
def saltOutcomeCancel1093 : Nat := 3
def saltPhaseReleased1093 : Nat := 4

inductive SaltReservationState1093 where
  | acquired
  | success
  | failure
  | cancel
  | released
  deriving Repr, DecidableEq

def saltStateToCode1093 : SaltReservationState1093 → Nat
  | .acquired => saltPhaseAcquired1093
  | .success => saltOutcomeSuccess1093
  | .failure => saltOutcomeFailure1093
  | .cancel => saltOutcomeCancel1093
  | .released => saltPhaseReleased1093

-- ============================================================================
-- 2. Pure Mathematical Specifications (`Nat`)
-- ============================================================================

/-- Issue `#1093`: Whether an ephemeral reservation must release its budget now.
    True iff request is unnamed (`!isNamed`), holds nonzero reserved budget, and has not
    already transitioned to `Released (4)`. -/
def saltEphemeralShouldRelease1093Spec
    (isNamed : Bool) (phase reservedTokens : Nat) : Bool :=
  !isNamed && decide (0 < reservedTokens) && decide (phase ≠ saltPhaseReleased1093)

/-- Issue `#1093`: Whether a terminal outcome should be observed by the SALT Life Table
    as a successful session completion (true ONLY for `Success = 1`; `Failure = 2` and
    `Cancel = 3` release budget without polluting completion statistics). -/
def saltEphemeralShouldObserveLifeTable1093Spec (outcome : Nat) : Bool :=
  decide (outcome = saltOutcomeSuccess1093)

/-- Issue `#1093`: State transition on terminal outcome (`Success`/`Failure`/`Cancel`) —
    transitions any unreleased phase directly to `Released (4)` so repeated calls are
    strictly idempotent. -/
def saltEphemeralNextPhase1093Spec (phase outcome : Nat) : Nat :=
  if phase == saltPhaseReleased1093 then
    saltPhaseReleased1093
  else if outcome == saltOutcomeSuccess1093 ||
      outcome == saltOutcomeFailure1093 ||
      outcome == saltOutcomeCancel1093 then
    saltPhaseReleased1093
  else
    phase

/-- Issue `#1093`: Post-release `used_budget_tokens` update (saturating subtraction only
    when `shouldRelease = true`, identity otherwise). -/
def saltEphemeralPostReleaseUsed1093Spec
    (usedBudget reservedTokens : Nat) (shouldRelease : Bool) : Nat :=
  if shouldRelease then usedBudget - reservedTokens else usedBudget

/-- Accounting snapshot of SALT controller + one request's ephemeral reservation guard. -/
structure SaltReleaseTracker1093 where
  usedBudget : Nat
  isNamed : Bool
  myReserved : Nat
  phase : Nat
  lifeTableObs : Nat
  deriving Repr, DecidableEq

/-- Apply a terminal outcome (`Success=1`, `Failure=2`, `Cancel=3`) to a reservation guard. -/
def applyTerminalRelease1093 (st : SaltReleaseTracker1093) (outcome : Nat) :
    SaltReleaseTracker1093 :=
  let doRel := saltEphemeralShouldRelease1093Spec st.isNamed st.phase st.myReserved
  let nextPhase :=
    if doRel then saltEphemeralNextPhase1093Spec st.phase outcome else st.phase
  let nextUsed :=
    saltEphemeralPostReleaseUsed1093Spec st.usedBudget st.myReserved doRel
  let nextObs :=
    if doRel && saltEphemeralShouldObserveLifeTable1093Spec outcome then
      st.lifeTableObs + 1
    else
      st.lifeTableObs
  { st with usedBudget := nextUsed, phase := nextPhase, lifeTableObs := nextObs }

-- ============================================================================
-- 3. Constructive Mathematical Theorems
-- ============================================================================

/-- Issue `#1093`: Single-release conservation & double-release idempotence —
    for ANY unnamed request (`myReserved > 0`) running alongside arbitrary `namedUsed` and
    `otherEphemeralUsed` reservations, every terminal outcome (`Success`, `Failure`, `Cancel`)
    returns EXACTLY `myReserved` once (leaving `namedUsed + otherEphemeralUsed` intact),
    transitions to `Released`, and any subsequent release attempt is a strict identity. -/
theorem salt_ephemeral_single_release_conservation_1093
    (namedUsed otherEphemeralUsed myReserved obs0 outcome1 outcome2 : Nat)
    (hPos : 0 < myReserved)
    (hTerm1 : outcome1 = saltOutcomeSuccess1093 ∨
      outcome1 = saltOutcomeFailure1093 ∨
      outcome1 = saltOutcomeCancel1093) :
    let st0 : SaltReleaseTracker1093 :=
      { usedBudget := namedUsed + otherEphemeralUsed + myReserved
        isNamed := false
        myReserved := myReserved
        phase := saltPhaseAcquired1093
        lifeTableObs := obs0 }
    let st1 := applyTerminalRelease1093 st0 outcome1
    let st2 := applyTerminalRelease1093 st1 outcome2
    st1.usedBudget = namedUsed + otherEphemeralUsed ∧
    st1.phase = saltPhaseReleased1093 ∧
    st2 = st1 := by
  dsimp only [applyTerminalRelease1093, saltEphemeralShouldRelease1093Spec,
    saltEphemeralNextPhase1093Spec, saltEphemeralPostReleaseUsed1093Spec,
    saltPhaseAcquired1093, saltPhaseReleased1093, saltOutcomeSuccess1093,
    saltOutcomeFailure1093, saltOutcomeCancel1093] at *
  have hTermBool : (outcome1 == 1 || outcome1 == 2 || outcome1 == 3) = true := by
    rcases hTerm1 with rfl | rfl | rfl <;> decide
  have hSub : namedUsed + otherEphemeralUsed + myReserved - myReserved =
      namedUsed + otherEphemeralUsed := by omega
  simp [hPos, hTermBool, hSub]

/-- Issue `#1093`: Named-session non-interference — when `isNamed = true`, the ephemeral
    release guard NEVER fires for any `phase`, `reservedTokens`, or `outcome`, leaving
    named-session budget and Life Table counts strictly untouched. -/
theorem salt_named_session_non_interference_1093
    (usedBudget myReserved phase obs0 outcome : Nat) :
    let st0 : SaltReleaseTracker1093 :=
      { usedBudget := usedBudget
        isNamed := true
        myReserved := myReserved
        phase := phase
        lifeTableObs := obs0 }
    saltEphemeralShouldRelease1093Spec true phase myReserved = false ∧
    applyTerminalRelease1093 st0 outcome = st0 := by
  refine ⟨?_, ?_⟩
  · unfold saltEphemeralShouldRelease1093Spec; simp
  · unfold applyTerminalRelease1093 saltEphemeralShouldRelease1093Spec
      saltEphemeralPostReleaseUsed1093Spec
    simp

/-- Issue `#1093`: Failure and cancellation release budget WITHOUT polluting Life Table
    successful-completion learning, whereas `Success` both releases budget and records
    one completion observation. -/
theorem salt_outcome_life_table_separation_1093
    (namedUsed otherEphemeralUsed myReserved obs0 : Nat) (hPos : 0 < myReserved) :
    let st0 : SaltReleaseTracker1093 :=
      { usedBudget := namedUsed + otherEphemeralUsed + myReserved
        isNamed := false
        myReserved := myReserved
        phase := saltPhaseAcquired1093
        lifeTableObs := obs0 }
    saltEphemeralShouldObserveLifeTable1093Spec saltOutcomeSuccess1093 = true ∧
    saltEphemeralShouldObserveLifeTable1093Spec saltOutcomeFailure1093 = false ∧
    saltEphemeralShouldObserveLifeTable1093Spec saltOutcomeCancel1093 = false ∧
    (applyTerminalRelease1093 st0 saltOutcomeSuccess1093).lifeTableObs = obs0 + 1 ∧
    (applyTerminalRelease1093 st0 saltOutcomeFailure1093).lifeTableObs = obs0 ∧
    (applyTerminalRelease1093 st0 saltOutcomeCancel1093).lifeTableObs = obs0 := by
  refine ⟨by decide, by decide, by decide, ?_, ?_, ?_⟩ <;>
  · simp [applyTerminalRelease1093, saltEphemeralShouldRelease1093Spec,
      saltEphemeralShouldObserveLifeTable1093Spec, saltPhaseAcquired1093,
      saltPhaseReleased1093, saltOutcomeSuccess1093, saltOutcomeFailure1093,
      saltOutcomeCancel1093, hPos]

-- ============================================================================
-- 4. LowRustIR Expressions & Function Declarations
-- ============================================================================

def irSaltEphemeralShouldRelease1093Expr : BoolExpr :=
  .and (.not (.var "is_named"))
    (.and (.lt (.lit 0) (.var "reserved_tokens"))
      (.not (.eq (.var "phase") (.lit saltPhaseReleased1093))))

def irSaltEphemeralShouldObserveLifeTable1093Expr : BoolExpr :=
  .eq (.var "outcome") (.lit saltOutcomeSuccess1093)

def irSaltEphemeralNextPhase1093Expr : U64Expr :=
  .ite (.eq (.var "phase") (.lit saltPhaseReleased1093))
    (.lit saltPhaseReleased1093)
    (.ite
      (.or (.eq (.var "outcome") (.lit saltOutcomeSuccess1093))
        (.or (.eq (.var "outcome") (.lit saltOutcomeFailure1093))
          (.eq (.var "outcome") (.lit saltOutcomeCancel1093))))
      (.lit saltPhaseReleased1093)
      (.var "phase"))

def irSaltEphemeralPostReleaseUsed1093Expr : U64Expr :=
  .ite (.var "should_release")
    (.satSub (.var "used_budget") (.var "reserved_tokens"))
    (.var "used_budget")

def saltReleaseGuard1093Fns : List FnDecl :=
  [ { name := "salt_ephemeral_should_release_1093_ir"
      doc := "SSOT #1093 guard deciding whether an ephemeral SALT reservation must release its budget now."
      params := [ ("is_named", .bool), ("phase", .u64), ("reserved_tokens", .u64) ]
      body := .retBool irSaltEphemeralShouldRelease1093Expr }
  , { name := "salt_ephemeral_should_observe_life_table_1093_ir"
      doc := "SSOT #1093 guard separating Life Table completion learning (Success=1 only) from Failure/Cancel budget release."
      params := [ ("outcome", .u64) ]
      body := .retBool irSaltEphemeralShouldObserveLifeTable1093Expr }
  , { name := "salt_ephemeral_next_phase_1093_ir"
      doc := "SSOT #1093 idempotent reservation phase transition to Released (4) on Success/Failure/Cancel."
      params := [ ("phase", .u64), ("outcome", .u64) ]
      body := .retU64 irSaltEphemeralNextPhase1093Expr }
  , { name := "salt_ephemeral_post_release_used_1093_ir"
      doc := "SSOT #1093 overflow-free used_budget decrement gated by should_release."
      params := [ ("used_budget", .u64), ("reserved_tokens", .u64), ("should_release", .bool) ]
      body := .retU64 irSaltEphemeralPostReleaseUsed1093Expr } ]

-- ============================================================================
-- 5. Universal LowRustIR Equivalence Theorem
-- ============================================================================

/-- Universal LowRustIR equivalence for SALT ephemeral reservation release guards (`#1093`). -/
theorem ir_salt_release_guard_1093_exact
    (isNamed shouldRelease : Bool) (phase reservedTokens outcome usedBudget : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          match s with
          | "phase" => phase
          | "reserved_tokens" => reservedTokens
          | "outcome" => outcome
          | "used_budget" => usedBudget
          | _ => 0
        boolVal := fun s =>
          match s with
          | "is_named" => isNamed
          | "should_release" => shouldRelease
          | _ => false }
    evalBool env irSaltEphemeralShouldRelease1093Expr =
      saltEphemeralShouldRelease1093Spec isNamed phase reservedTokens ∧
    evalBool env irSaltEphemeralShouldObserveLifeTable1093Expr =
      saltEphemeralShouldObserveLifeTable1093Spec outcome ∧
    evalU64 env irSaltEphemeralNextPhase1093Expr =
      saltEphemeralNextPhase1093Spec phase outcome ∧
    evalU64 env irSaltEphemeralPostReleaseUsed1093Expr =
      saltEphemeralPostReleaseUsed1093Spec usedBudget reservedTokens shouldRelease := by
  have hL0 : Nat.min u64MaxNat 0 = 0 := by decide
  have hL1 : Nat.min u64MaxNat saltOutcomeSuccess1093 = saltOutcomeSuccess1093 := by decide
  have hL2 : Nat.min u64MaxNat saltOutcomeFailure1093 = saltOutcomeFailure1093 := by decide
  have hL3 : Nat.min u64MaxNat saltOutcomeCancel1093 = saltOutcomeCancel1093 := by decide
  have hL4 : Nat.min u64MaxNat saltPhaseReleased1093 = saltPhaseReleased1093 := by decide
  refine ⟨?_, ?_, ?_, ?_⟩
  · unfold irSaltEphemeralShouldRelease1093Expr saltEphemeralShouldRelease1093Spec
    simp [evalBool, evalU64, hL0, hL4, Bool.and_assoc]
  · unfold irSaltEphemeralShouldObserveLifeTable1093Expr saltEphemeralShouldObserveLifeTable1093Spec
    simp [evalBool, evalU64, hL1]
  · unfold irSaltEphemeralNextPhase1093Expr saltEphemeralNextPhase1093Spec
    simp only [evalU64, evalBool, hL1, hL2, hL3, hL4]
    by_cases hp : phase = saltPhaseReleased1093 <;>
      by_cases h1 : outcome = saltOutcomeSuccess1093 <;>
      by_cases h2 : outcome = saltOutcomeFailure1093 <;>
      by_cases h3 : outcome = saltOutcomeCancel1093 <;>
      simp [hp, h1, h2, h3]
  · unfold irSaltEphemeralPostReleaseUsed1093Expr saltEphemeralPostReleaseUsed1093Spec
    cases shouldRelease <;> simp [evalU64, evalBool]

end LeanSonic.Proofs.SaltReleaseGuard1093
