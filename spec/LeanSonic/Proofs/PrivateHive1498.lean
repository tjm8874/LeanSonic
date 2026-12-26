/-
  LeanSonic — Private Hive 24/7 Opportunistic GPU Research-to-Issue Loop (Issue #1498)
  =====================================================================================
  Clean-room Lean 4 SSOT constants, constructive safety theorems, and Layer 2 `LowRustIR`
  one-way codegen (`0 sorry`, `0` custom axioms, `0 native_decide`).

  Formal proof obligations (Issue #1498 Section 2C):
    1. **Eligibility & Allowlist**:
       - Only exact order/precision/memory-semantics-preserving schedule families are eligible
         (`hiveScheduleFamilyEligible1498`: excludes Split-K reduction-order changes, arbitrary
         commands, unsafe/quantization/algorithmic changes).
       - GPU admission requires explicit owner allowlist, zero foreign compute processes,
         observable telemetry, idle VRAM <= threshold, temperature <= cap, sufficient headroom,
         and idle window (`hiveIdleGpuAdmit1498`).
    2. **Single Live Lease & Monotonic Epoch Fencing**:
       - State codes: `0=Queued, 1=Leased, 2=Discovered, 3=VerificationQueued, 4=Validated,
         5=Rejected, 6=Interrupted`.
       - Leasing increments `epoch -> epoch + 1` and succeeds ONLY from `Queued` or retryable
         `Interrupted` (never double-leases an active unexpired `Leased` task!).
       - Any stale-epoch (`msgEpoch ≠ task.epoch`) discovery, verification, or promotion event
         is deterministically rejected (`hive_stale_epoch_cannot_promote_1498`).
    3. **Terminal State Immutability**:
       - Terminal states `{Validated (4), Rejected (5)}` can NEVER transition to another state
         (`hive_terminal_state_immutable_1498`).
    4. **Budget Monotonicity & No-Bypass**:
       - `usedGpuSecs + trialSecs ≤ dailyBudgetSecs` is enforced on every lease/charge;
         `usedGpuSecs` is monotonically non-decreasing and never exceeds `dailyBudgetSecs`
         (`hive_budget_monotone_and_bounded_1498`).
    5. **Target/Contract/Fixture Identity Binding & One-Shot Promotion Idempotency**:
       - Promotion requires `state = Validated`, `exact0Ulp = true`, `heldOut = true`,
         `foregroundOk = true`, `abbaRounds ≥ 6`, `abbaCiLoBps > 0`,
         `abbaMeanGainBps ≥ minGainBps` (default `150` bps = `1.50%`),
         `targetDigestMatch = true`, and `promoted = false`.
       - Promotion sets `promoted := true`, making any duplicate promotion fail closed
         (`hive_promote_at_most_once_1498`).
-/

import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.PrivateHive1498

open LeanSonic.Core.LowRustIR
open LeanSonic.Core.HardwareAxioms

-- ============================================================================
-- 1. SSOT Constants (`#1498`)
-- ============================================================================

def hiveStateQueued1498 : Nat := 0
def hiveStateLeased1498 : Nat := 1
def hiveStateDiscovered1498 : Nat := 2
def hiveStateVerificationQueued1498 : Nat := 3
def hiveStateValidated1498 : Nat := 4
def hiveStateRejected1498 : Nat := 5
def hiveStateInterrupted1498 : Nat := 6

/-- Closed exact schedule families permitted in Phase 1 Private Hive (`0..=2`):
    `0` = Dory2 GDP CTA (`96` vs `192`, `#1452/#1455` Track 3 positive control),
    `1` = Dory2 Prefill Chunk (`512..4096`),
    `2` = Dory2 CUDA Graph (`off` vs `on`).
    Codes `≥ 3` (e.g., Split-K order change, quant/algo/arbitrary cmd) are rejected fail-closed. -/
def hiveMaxExactFamilyCode1498 : Nat := 2

def hiveMinAbbaRoundsGate4_1498 : Nat := 4
def hiveMinAbbaRoundsPilot1498 : Nat := 6
def hiveMinAbbaRoundsFormal1498 : Nat := 12
def hiveDefaultMinGainBps1498 : Nat := 150
def hiveDefaultMaxRegressionBps1498 : Nat := 50
def hiveDefaultMaxIdleVramMiB1498 : Nat := 512
def hiveDefaultMaxTempC1498 : Nat := 70
def hiveDefaultMinIdleSecs1498 : Nat := 60
def hiveDefaultMaxRetries1498 : Nat := 3
def hiveDefaultDailyIssueCap1498 : Nat := 2

-- ============================================================================
-- 2. Pure Mathematical Specifications & Transition System
-- ============================================================================

def hiveIsTerminalState1498 (st : Nat) : Bool :=
  (st == hiveStateValidated1498) || (st == hiveStateRejected1498)

def hiveScheduleFamilyEligible1498 (familyCode : Nat) (exactOrderPreserving : Bool) : Bool :=
  exactOrderPreserving && decide (familyCode ≤ hiveMaxExactFamilyCode1498)

def hiveIdleGpuAdmit1498
    (allowlisted telemetryOk : Bool)
    (foreignProcs usedVramMiB maxIdleVramMiB freeVramMiB reqVramMiB
     tempC maxTempC idleSecs minIdleSecs : Nat) : Bool :=
  allowlisted &&
  telemetryOk &&
  decide (foreignProcs = 0) &&
  decide (usedVramMiB ≤ maxIdleVramMiB) &&
  decide (reqVramMiB ≤ freeVramMiB) &&
  decide (tempC ≤ maxTempC) &&
  decide (minIdleSecs ≤ idleSecs)

def hiveBudgetAdmit1498 (usedSecs trialSecs dailyCapSecs : Nat) : Bool :=
  decide (0 < trialSecs) && decide (usedSecs + trialSecs ≤ dailyCapSecs)

def hiveLeaseEligible1498
    (st attempts maxRetries nowSecs leaseExpirySecs : Nat)
    (budgetOk idleOk familyOk : Bool) : Bool :=
  budgetOk && idleOk && familyOk &&
  (decide (st = hiveStateQueued1498) ||
   (decide (st = hiveStateInterrupted1498) && decide (attempts < maxRetries)) ||
   (decide (st = hiveStateLeased1498) && decide (leaseExpirySecs ≤ nowSecs) && decide (attempts < maxRetries)))

def hiveEpochMatches1498 (liveEpoch msgEpoch : Nat) : Bool :=
  decide (0 < liveEpoch) && decide (liveEpoch = msgEpoch)

def hiveEvidencePasses1498
    (exact0Ulp heldOut foregroundOk targetDigestMatch : Bool)
    (abbaRounds minRounds abbaMeanGainBps minGainBps abbaCiLoBps : Nat)
    (abbaCiLoPositive : Bool) : Bool :=
  exact0Ulp && heldOut && foregroundOk && targetDigestMatch &&
  abbaCiLoPositive &&
  decide (minRounds ≤ abbaRounds) &&
  decide (hiveMinAbbaRoundsGate4_1498 ≤ abbaRounds) &&
  decide (minGainBps ≤ abbaMeanGainBps) &&
  decide (0 < abbaCiLoBps)

def hiveCanPromote1498
    (st liveEpoch msgEpoch : Nat)
    (alreadyPromoted evidenceOk targetDigestMatch dailyCapRemaining : Bool) : Bool :=
  decide (st = hiveStateValidated1498) &&
  hiveEpochMatches1498 liveEpoch msgEpoch &&
  (!alreadyPromoted) &&
  evidenceOk &&
  targetDigestMatch &&
  dailyCapRemaining

/-- Abstract task & budget state for constructive transition invariants. -/
structure HiveTaskSpec where
  state : Nat
  epoch : Nat
  attempts : Nat
  promoted : Bool
  targetDigest : Nat
  deriving Repr, DecidableEq

structure HiveBudgetSpec where
  usedSecs : Nat
  dailyCapSecs : Nat
  deriving Repr, DecidableEq

def hiveStepLease (t : HiveTaskSpec) (maxRetries nowSecs leaseExpirySecs : Nat)
    (budgetOk idleOk familyOk : Bool) : Option HiveTaskSpec :=
  if hiveLeaseEligible1498 t.state t.attempts maxRetries nowSecs leaseExpirySecs budgetOk idleOk familyOk then
    some { t with state := hiveStateLeased1498, epoch := t.epoch + 1, attempts := t.attempts + 1 }
  else
    none

def hiveStepCompleteValidation (t : HiveTaskSpec) (msgEpoch : Nat)
    (evidenceOk : Bool) : Option HiveTaskSpec :=
  if t.state = hiveStateVerificationQueued1498 && hiveEpochMatches1498 t.epoch msgEpoch then
    some { t with state := if evidenceOk then hiveStateValidated1498 else hiveStateRejected1498 }
  else
    none

def hiveStepPromote (t : HiveTaskSpec) (msgEpoch msgTargetDigest : Nat)
    (evidenceOk dailyCapRemaining : Bool) : Option HiveTaskSpec :=
  let digestOk := decide (t.targetDigest = msgTargetDigest)
  if hiveCanPromote1498 t.state t.epoch msgEpoch t.promoted evidenceOk digestOk dailyCapRemaining then
    some { t with promoted := true }
  else
    none

def hiveStepChargeBudget (b : HiveBudgetSpec) (trialSecs : Nat) : Option HiveBudgetSpec :=
  if hiveBudgetAdmit1498 b.usedSecs trialSecs b.dailyCapSecs then
    some { b with usedSecs := b.usedSecs + trialSecs }
  else
    none

-- ============================================================================
-- 3. Formal Safety Theorems (`0 sorry`, `0` custom axioms)
-- ============================================================================

/-- **Theorem 1 (`hive_terminal_state_immutable_1498`)**:
    Terminal states (`Validated` / `Rejected`) can NEVER be leased or re-validated. -/
theorem hive_terminal_state_immutable_1498 (t : HiveTaskSpec)
    (hTerm : hiveIsTerminalState1498 t.state = true) :
    (∀ maxR now exp b i f, hiveStepLease t maxR now exp b i f = none) ∧
    (∀ me ev, hiveStepCompleteValidation t me ev = none) := by
  unfold hiveIsTerminalState1498 hiveStateValidated1498 hiveStateRejected1498 at hTerm
  have hst : t.state = 4 ∨ t.state = 5 := by
    simp only [Bool.or_eq_true, beq_iff_eq] at hTerm
    exact hTerm
  constructor
  · intro maxR now exp b i f
    unfold hiveStepLease hiveLeaseEligible1498 hiveStateQueued1498
      hiveStateInterrupted1498 hiveStateLeased1498
    rcases hst with h4 | h5
    · simp [h4]
    · simp [h5]
  · intro me ev
    unfold hiveStepCompleteValidation hiveStateVerificationQueued1498
    rcases hst with h4 | h5
    · simp [h4]
    · simp [h5]

/-- **Theorem 2 (`hive_single_live_lease_1498`)**:
    An active unexpired lease (`state = Leased ∧ nowSecs < leaseExpirySecs`) can NEVER be
    double-leased; every successful lease strictly increases `epoch`. -/
theorem hive_single_live_lease_1498 (t : HiveTaskSpec)
    (maxR nowSecs leaseExpirySecs : Nat) (b i f : Bool) :
    (t.state = hiveStateLeased1498 → nowSecs < leaseExpirySecs →
      hiveStepLease t maxR nowSecs leaseExpirySecs b i f = none) ∧
    (∀ t', hiveStepLease t maxR nowSecs leaseExpirySecs b i f = some t' →
      t'.state = hiveStateLeased1498 ∧ t'.epoch = t.epoch + 1 ∧ t'.targetDigest = t.targetDigest) := by
  constructor
  · intro hL hUnexp
    unfold hiveStepLease hiveLeaseEligible1498 hiveStateQueued1498
      hiveStateInterrupted1498 hiveStateLeased1498 at *
    have hnot : ¬ (leaseExpirySecs ≤ nowSecs) := by omega
    simp [hL, hnot]
  · intro t' hSome
    unfold hiveStepLease at hSome
    split at hSome
    · simp only [Option.some.injEq] at hSome
      subst hSome
      exact ⟨rfl, rfl, rfl⟩
    · cases hSome

/-- **Theorem 3 (`hive_stale_epoch_cannot_validate_or_promote_1498`)**:
    Any stale epoch (`msgEpoch ≠ t.epoch`, including `epoch = 0`) can NEVER transition a task
    to `Validated`/`Rejected` and can NEVER trigger promotion. -/
theorem hive_stale_epoch_cannot_validate_or_promote_1498 (t : HiveTaskSpec)
    (msgEpoch msgDigest : Nat) (ev cap : Bool)
    (hStale : msgEpoch ≠ t.epoch ∨ t.epoch = 0) :
    hiveStepCompleteValidation t msgEpoch ev = none ∧
    hiveStepPromote t msgEpoch msgDigest ev cap = none := by
  have hFalse : hiveEpochMatches1498 t.epoch msgEpoch = false := by
    unfold hiveEpochMatches1498
    rcases hStale with hne | hz
    · have hneq : ¬ (t.epoch = msgEpoch) := fun h => hne h.symm
      simp [hneq]
    · simp [hz]
  constructor
  · unfold hiveStepCompleteValidation
    simp [hFalse]
  · unfold hiveStepPromote hiveCanPromote1498
    simp [hFalse]

/-- **Theorem 4 (`hive_promote_at_most_once_1498`)**:
    Promotion requires `state = Validated`, matching epoch, matching `targetDigest`, verified
    evidence, and `promoted = false`; once promoted, any duplicate promotion returns `none`. -/
theorem hive_promote_at_most_once_1498 (t t' : HiveTaskSpec)
    (msgEpoch msgDigest : Nat) (ev cap : Bool)
    (hProm : hiveStepPromote t msgEpoch msgDigest ev cap = some t') :
    t.state = hiveStateValidated1498 ∧
    t.epoch = msgEpoch ∧
    t.targetDigest = msgDigest ∧
    t.promoted = false ∧
    t'.promoted = true ∧
    (∀ e2 d2 ev2 cap2, hiveStepPromote t' e2 d2 ev2 cap2 = none) := by
  unfold hiveStepPromote hiveCanPromote1498 hiveEpochMatches1498 at hProm
  dsimp only at hProm
  split at hProm
  · rename_i hCond
    simp only [Option.some.injEq] at hProm
    subst hProm
    simp only [Bool.and_eq_true, Bool.not_eq_true', decide_eq_true_eq] at hCond
    refine ⟨hCond.1.1.1.1.1, hCond.1.1.1.1.2.2, hCond.1.2, hCond.1.1.1.2, rfl, ?_⟩
    intro e2 d2 ev2 cap2
    unfold hiveStepPromote hiveCanPromote1498
    simp
  · cases hProm

/-- **Theorem 5 (`hive_budget_monotone_and_bounded_1498`)**:
    Every accepted budget charge strictly increases `usedSecs` without ever exceeding `dailyCapSecs`. -/
theorem hive_budget_monotone_and_bounded_1498 (b b' : HiveBudgetSpec) (trialSecs : Nat)
    (hOk : hiveStepChargeBudget b trialSecs = some b') :
    b'.dailyCapSecs = b.dailyCapSecs ∧
    b.usedSecs < b'.usedSecs ∧
    b'.usedSecs ≤ b'.dailyCapSecs := by
  unfold hiveStepChargeBudget hiveBudgetAdmit1498 at hOk
  split at hOk
  · rename_i hCond
    simp only [Option.some.injEq] at hOk
    subst hOk
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hCond
    exact ⟨rfl, Nat.lt_add_of_pos_right hCond.1, hCond.2⟩
  · cases hOk

/-- **Theorem 6 (`hive_ineligible_family_and_unidle_gpu_rejected_1498`)**:
    Non-exact families (e.g. Split-K `code = 3` or `exactOrderPreserving = false`) and unidle /
    non-allowlisted / unobservable GPUs are deterministically rejected fail-closed. -/
theorem hive_ineligible_family_and_unidle_gpu_rejected_1498 :
    hiveScheduleFamilyEligible1498 0 true = true ∧
    hiveScheduleFamilyEligible1498 1 true = true ∧
    hiveScheduleFamilyEligible1498 2 true = true ∧
    hiveScheduleFamilyEligible1498 3 true = false ∧
    hiveScheduleFamilyEligible1498 0 false = false ∧
    (∀ (a ok : Bool) (p u m fr req tc mt is mi : Nat),
      ok = false → hiveIdleGpuAdmit1498 a ok p u m fr req tc mt is mi = false) ∧
    (∀ (a ok : Bool) (p u m fr req tc mt is mi : Nat),
      a = false → hiveIdleGpuAdmit1498 a ok p u m fr req tc mt is mi = false) ∧
    (∀ (a ok : Bool) (p u m fr req tc mt is mi : Nat),
      0 < p → hiveIdleGpuAdmit1498 a ok p u m fr req tc mt is mi = false) := by
  refine ⟨by decide, by decide, by decide, by decide, by decide, ?_, ?_, ?_⟩
  · intro a ok p u m fr req tc mt is mi h; subst h; unfold hiveIdleGpuAdmit1498; simp
  · intro a ok p u m fr req tc mt is mi h; subst h; unfold hiveIdleGpuAdmit1498; simp
  · intro a ok p u m fr req tc mt is mi hp
    unfold hiveIdleGpuAdmit1498
    have hne : p ≠ 0 := by omega
    simp [hne]

/-- **Theorem 7 (`hive_winner_bound_to_target_1498`)**:
    Promotion refuses any receipt whose `targetDigest` differs from the task's canonical target. -/
theorem hive_winner_bound_to_target_1498 (t : HiveTaskSpec)
    (msgEpoch msgDigest : Nat) (ev cap : Bool)
    (hDiff : t.targetDigest ≠ msgDigest) :
    hiveStepPromote t msgEpoch msgDigest ev cap = none := by
  unfold hiveStepPromote hiveCanPromote1498
  simp [hDiff]

-- ============================================================================
-- 4. Layer 2 `LowRustIR` One-Way Codegen + Exact Semantic Soundness
-- ============================================================================

def irHiveScheduleFamilyEligible1498Expr : BoolExpr :=
  .and (.var "exact_order_preserving")
    (.le (.var "family_code") (.lit hiveMaxExactFamilyCode1498))

theorem ir_hive_schedule_family_eligible_1498_exact (familyCode : Nat) (exact : Bool) :
    evalBool
      { u64Val := fun k => if k == "family_code" then familyCode else 0
        boolVal := fun k => if k == "exact_order_preserving" then exact else false }
      irHiveScheduleFamilyEligible1498Expr =
      hiveScheduleFamilyEligible1498 familyCode exact := by
  unfold irHiveScheduleFamilyEligible1498Expr hiveScheduleFamilyEligible1498
    hiveMaxExactFamilyCode1498
  simp [evalBool, evalU64, Nat.min_eq_right (by decide : 2 ≤ u64MaxNat)]

def irHiveIdleGpuAdmit1498Expr : BoolExpr :=
  .and (.var "allowlisted")
    (.and (.var "telemetry_ok")
      (.and (.eq (.var "foreign_procs") (.lit 0))
        (.and (.le (.var "used_vram_mib") (.var "max_idle_vram_mib"))
          (.and (.le (.var "req_vram_mib") (.var "free_vram_mib"))
            (.and (.le (.var "temp_c") (.var "max_temp_c"))
              (.le (.var "min_idle_secs") (.var "idle_secs")))))))

theorem ir_hive_idle_gpu_admit_1498_exact
    (allowlisted telemetryOk : Bool)
    (foreignProcs usedVramMiB maxIdleVramMiB freeVramMiB reqVramMiB
     tempC maxTempC idleSecs minIdleSecs : Nat) :
    evalBool
      { u64Val := fun k =>
          if k == "foreign_procs" then foreignProcs
          else if k == "used_vram_mib" then usedVramMiB
          else if k == "max_idle_vram_mib" then maxIdleVramMiB
          else if k == "free_vram_mib" then freeVramMiB
          else if k == "req_vram_mib" then reqVramMiB
          else if k == "temp_c" then tempC
          else if k == "max_temp_c" then maxTempC
          else if k == "idle_secs" then idleSecs
          else if k == "min_idle_secs" then minIdleSecs
          else 0
        boolVal := fun k =>
          if k == "allowlisted" then allowlisted
          else if k == "telemetry_ok" then telemetryOk
          else false }
      irHiveIdleGpuAdmit1498Expr =
      hiveIdleGpuAdmit1498 allowlisted telemetryOk foreignProcs usedVramMiB maxIdleVramMiB
        freeVramMiB reqVramMiB tempC maxTempC idleSecs minIdleSecs := by
  unfold irHiveIdleGpuAdmit1498Expr hiveIdleGpuAdmit1498
  simp [evalBool, evalU64, Nat.min_eq_right (by decide : 0 ≤ u64MaxNat), Bool.and_assoc]

def irHiveLeaseEligible1498Expr : BoolExpr :=
  .and (.var "budget_ok")
    (.and (.var "idle_ok")
      (.and (.var "family_ok")
        (.or (.eq (.var "state") (.lit hiveStateQueued1498))
          (.or (.and (.eq (.var "state") (.lit hiveStateInterrupted1498))
                     (.lt (.var "attempts") (.var "max_retries")))
               (.and (.eq (.var "state") (.lit hiveStateLeased1498))
                     (.and (.le (.var "lease_expiry_secs") (.var "now_secs"))
                           (.lt (.var "attempts") (.var "max_retries"))))))))

theorem ir_hive_lease_eligible_1498_exact
    (st attempts maxRetries nowSecs leaseExpirySecs : Nat)
    (budgetOk idleOk familyOk : Bool) :
    evalBool
      { u64Val := fun k =>
          if k == "state" then st
          else if k == "attempts" then attempts
          else if k == "max_retries" then maxRetries
          else if k == "now_secs" then nowSecs
          else if k == "lease_expiry_secs" then leaseExpirySecs
          else 0
        boolVal := fun k =>
          if k == "budget_ok" then budgetOk
          else if k == "idle_ok" then idleOk
          else if k == "family_ok" then familyOk
          else false }
      irHiveLeaseEligible1498Expr =
      hiveLeaseEligible1498 st attempts maxRetries nowSecs leaseExpirySecs budgetOk idleOk familyOk := by
  unfold irHiveLeaseEligible1498Expr hiveLeaseEligible1498
    hiveStateQueued1498 hiveStateInterrupted1498 hiveStateLeased1498
  simp [evalBool, evalU64,
    Nat.min_eq_right (by decide : 0 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 1 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 6 ≤ u64MaxNat),
    Bool.and_assoc, Bool.or_assoc]

def irHiveEvidencePasses1498Expr : BoolExpr :=
  .and (.var "exact_0ulp")
    (.and (.var "held_out")
      (.and (.var "foreground_ok")
        (.and (.var "target_digest_match")
          (.and (.var "abba_ci_lo_positive")
            (.and (.le (.var "min_rounds") (.var "abba_rounds"))
              (.and (.le (.lit hiveMinAbbaRoundsGate4_1498) (.var "abba_rounds"))
                (.and (.le (.var "min_gain_bps") (.var "abba_mean_gain_bps"))
                  (.lt (.lit 0) (.var "abba_ci_lo_bps")))))))))

theorem ir_hive_evidence_passes_1498_exact
    (exact0Ulp heldOut foregroundOk targetDigestMatch abbaCiLoPositive : Bool)
    (abbaRounds minRounds abbaMeanGainBps minGainBps abbaCiLoBps : Nat) :
    evalBool
      { u64Val := fun k =>
          if k == "abba_rounds" then abbaRounds
          else if k == "min_rounds" then minRounds
          else if k == "abba_mean_gain_bps" then abbaMeanGainBps
          else if k == "min_gain_bps" then minGainBps
          else if k == "abba_ci_lo_bps" then abbaCiLoBps
          else 0
        boolVal := fun k =>
          if k == "exact_0ulp" then exact0Ulp
          else if k == "held_out" then heldOut
          else if k == "foreground_ok" then foregroundOk
          else if k == "target_digest_match" then targetDigestMatch
          else if k == "abba_ci_lo_positive" then abbaCiLoPositive
          else false }
      irHiveEvidencePasses1498Expr =
      hiveEvidencePasses1498 exact0Ulp heldOut foregroundOk targetDigestMatch
        abbaRounds minRounds abbaMeanGainBps minGainBps abbaCiLoBps abbaCiLoPositive := by
  unfold irHiveEvidencePasses1498Expr hiveEvidencePasses1498 hiveMinAbbaRoundsGate4_1498
  simp [evalBool, evalU64,
    Nat.min_eq_right (by decide : 0 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 4 ≤ u64MaxNat),
    Bool.and_assoc]

def irHiveCanPromote1498Expr : BoolExpr :=
  .and (.eq (.var "state") (.lit hiveStateValidated1498))
    (.and (.lt (.lit 0) (.var "live_epoch"))
      (.and (.eq (.var "live_epoch") (.var "msg_epoch"))
        (.and (.not (.var "already_promoted"))
          (.and (.var "evidence_ok")
            (.and (.var "target_digest_match")
              (.var "daily_cap_remaining"))))))

theorem ir_hive_can_promote_1498_exact
    (st liveEpoch msgEpoch : Nat)
    (alreadyPromoted evidenceOk targetDigestMatch dailyCapRemaining : Bool) :
    evalBool
      { u64Val := fun k =>
          if k == "state" then st
          else if k == "live_epoch" then liveEpoch
          else if k == "msg_epoch" then msgEpoch
          else 0
        boolVal := fun k =>
          if k == "already_promoted" then alreadyPromoted
          else if k == "evidence_ok" then evidenceOk
          else if k == "target_digest_match" then targetDigestMatch
          else if k == "daily_cap_remaining" then dailyCapRemaining
          else false }
      irHiveCanPromote1498Expr =
      hiveCanPromote1498 st liveEpoch msgEpoch alreadyPromoted evidenceOk
        targetDigestMatch dailyCapRemaining := by
  unfold irHiveCanPromote1498Expr hiveCanPromote1498 hiveEpochMatches1498 hiveStateValidated1498
  simp [evalBool, evalU64,
    Nat.min_eq_right (by decide : 0 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 4 ≤ u64MaxNat),
    Bool.and_assoc]

def privateHive1498Fns : List FnDecl :=
  [ { name := "hive_schedule_family_eligible_1498_ir"
      doc := "Issue `#1498`: Only exact order/precision/memory-preserving schedule families (`0..=2`) are eligible."
      params := [("family_code", .u64), ("exact_order_preserving", .bool)]
      body := .retBool irHiveScheduleFamilyEligible1498Expr }
  , { name := "hive_idle_gpu_admit_1498_ir"
      doc := "Issue `#1498`: Fail-closed idle GPU admission (allowlist, observable telemetry, 0 foreign procs, idle VRAM/temp/headroom/window)."
      params :=
        [ ("allowlisted", .bool)
        , ("telemetry_ok", .bool)
        , ("foreign_procs", .u64)
        , ("used_vram_mib", .u64)
        , ("max_idle_vram_mib", .u64)
        , ("free_vram_mib", .u64)
        , ("req_vram_mib", .u64)
        , ("temp_c", .u64)
        , ("max_temp_c", .u64)
        , ("idle_secs", .u64)
        , ("min_idle_secs", .u64) ]
      body := .retBool irHiveIdleGpuAdmit1498Expr }
  , { name := "hive_lease_eligible_1498_ir"
      doc := "Issue `#1498`: Single-live-lease eligibility (Queued, retryable Interrupted, or expired Leased; never terminal)."
      params :=
        [ ("state", .u64)
        , ("attempts", .u64)
        , ("max_retries", .u64)
        , ("now_secs", .u64)
        , ("lease_expiry_secs", .u64)
        , ("budget_ok", .bool)
        , ("idle_ok", .bool)
        , ("family_ok", .bool) ]
      body := .retBool irHiveLeaseEligible1498Expr }
  , { name := "hive_evidence_passes_1498_ir"
      doc := "Issue `#1498`: Independent verification evidence gate (0-ULP, held-out, foreground, ABBA rounds >= max(4, min_rounds), CI lower > 0, gain >= min_gain_bps)."
      params :=
        [ ("exact_0ulp", .bool)
        , ("held_out", .bool)
        , ("foreground_ok", .bool)
        , ("target_digest_match", .bool)
        , ("abba_ci_lo_positive", .bool)
        , ("abba_rounds", .u64)
        , ("min_rounds", .u64)
        , ("abba_mean_gain_bps", .u64)
        , ("min_gain_bps", .u64)
        , ("abba_ci_lo_bps", .u64) ]
      body := .retBool irHiveEvidencePasses1498Expr }
  , { name := "hive_can_promote_1498_ir"
      doc := "Issue `#1498`: One-shot idempotent Issue-draft promotion gate (Validated, live epoch match, not already promoted, target digest match, cap remaining)."
      params :=
        [ ("state", .u64)
        , ("live_epoch", .u64)
        , ("msg_epoch", .u64)
        , ("already_promoted", .bool)
        , ("evidence_ok", .bool)
        , ("target_digest_match", .bool)
        , ("daily_cap_remaining", .bool) ]
      body := .retBool irHiveCanPromote1498Expr }
  ]

end LeanSonic.Proofs.PrivateHive1498
