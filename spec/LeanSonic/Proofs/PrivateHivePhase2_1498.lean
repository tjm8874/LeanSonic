/-
  Issue `#1498` (Phase 2): LeanSonic Private Hive — Multi-Host Coordination,
  Reboot-Safe Lease Recovery, 24/7 Watchdog Admission & Isolated Opt-In Publisher SSOT.

  This module extends `PrivateHive1498` with constructive Lean 4 proofs and `LowRustIR`
  exports governing Phase 2 multi-worker coordination and isolated Issue publishing:
  1. Reboot-safe & expiry-only lease reclamation (active same-boot lease is never stolen).
  2. Idempotent, monotonic coordinator ledger merge (cross-target rejected fail-closed,
     terminal states `Validated`/`Rejected` never regress or flip, `promoted` bit never reverts).
  3. Strict worker/publisher role isolation (`Worker` can never invoke `Publisher` writes,
     enforcing zero GitHub write tokens on GPU workers).
  4. Isolated opt-in Issue publisher deduplication & daily-cap guard (retries/duplicates
     never double-file; hygiene & existing-Issue digest check mandatory).
  5. 24/7 opportunistic watchdog fail-closed admission (`STOP` sentinel, foreground demand,
     disk quota, daily GPU budget, thermal cooldown).

  Zero `sorry`, zero custom axioms, zero Gate 0 touches, zero external crate dependencies.
-/
import LeanSonic.Core.LowRustIR
import LeanSonic.Proofs.PrivateHive1498

namespace LeanSonic.Proofs.PrivateHivePhase2_1498

open LeanSonic.Core.LowRustIR
open LeanSonic.Core.HardwareAxioms
open LeanSonic.Proofs.PrivateHive1498

-- ============================================================================
-- 1. Phase 2 SSOT Constants (exported to Rust `generated_spec.rs`)
-- ============================================================================

/-- Caller role codes (strictly separating GPU workers from isolated Issue publisher). -/
def hiveRoleWorker1498 : Nat := 0
def hiveRolePublisher1498 : Nat := 1
def hiveRoleCoordinator1498 : Nat := 2

/-- Watchdog & coordinator operational defaults. -/
def hiveDefaultMinDiskFreeMiB1498 : Nat := 2048
def hiveDefaultLeaseTtlSecs1498 : Nat := 360
def hiveDefaultHeartbeatSecs1498 : Nat := 60
def hiveDefaultIdleTriggerSecs1498 : Nat := 900
def hiveMaxMultiModelFamilyCode1498 : Nat := 5

-- ============================================================================
-- 2. Phase 2 Pure Predicates
-- ============================================================================

/-- A `Leased` task (`state = 1`) is reclaimable iff its lease deadline expired OR
    the **same** physical host rebooted (`sameHost = true ∧ boot_id` mismatch).
    Active unexpired leases on the same boot OR held by a different host (`sameHost = false`)
    are NEVER reclaimable (multi-host mutual exclusion preserved). -/
def hiveLeaseReclaimable1498
    (state nowSecs leaseExpirySecs : Nat)
    (sameHost : Bool)
    (leaseBootHi leaseBootLo hostBootHi hostBootLo : Nat) : Bool :=
  decide (state = hiveStateLeased1498) &&
  (decide (leaseExpirySecs ≤ nowSecs) ||
   (sameHost && (!decide (leaseBootHi = hostBootHi) || !decide (leaseBootLo = hostBootLo))))

/-- Monotonic idempotent coordinator ledger merge predicate (`#1498`, hardened by `#1526`):
    returns `true` iff the incoming task record strictly supersedes the local record for the
    same canonical target.
    - Cross-target merge (`targetMatch = false`) is always rejected (`false`).
    - Terminal states (`Validated = 4`, `Rejected = 5`) NEVER regress to non-terminal states,
      NEVER flip between `Validated` and `Rejected`, and NEVER overwrite their verified `epoch`
      or `verify_receipt`: only `promoted: false -> true` on the **exact same** terminal state
      AND **exact same** epoch (`incEpoch = locEpoch`) is absorbed via record merge (matching
      `hiveCanPromote1498`). Cross-epoch published status is handled separately via
      `hiveMergeAbsorbPublishedDedup1498` for duplicate prevention without touching `epoch`
      or verification receipts.
    - Non-terminal -> terminal is accepted iff `incEpoch > 0 ∧ locEpoch ≤ incEpoch`.
    - Active -> active accepts strictly higher epoch, or equal epoch with higher state code. -/
def hiveMergeTakeIncoming1498
    (targetMatch : Bool)
    (locState locEpoch : Nat) (locPromoted : Bool)
    (incState incEpoch : Nat) (incPromoted : Bool) : Bool :=
  if !targetMatch then
    false
  else if decide (locState = hiveStateValidated1498) || decide (locState = hiveStateRejected1498) then
    decide (incState = locState) && decide (incEpoch = locEpoch) && (!locPromoted) && incPromoted
  else if decide (incState = hiveStateValidated1498) || decide (incState = hiveStateRejected1498) then
    decide (0 < incEpoch) && decide (locEpoch ≤ incEpoch)
  else
    decide (locEpoch < incEpoch) ||
    (decide (locEpoch = incEpoch) && decide (locState < incState))

/-- Separate cross-epoch published-dedup predicate (`#1526`):
    When both local and incoming records refer to the same canonical target in the same
    terminal state (`Validated`/`Rejected`) with a **different** epoch (`incEpoch ≠ locEpoch`),
    returns `true` iff incoming carries published status (`incPublished = true`) that has not
    yet been recorded locally (`locPublishedDedup = false`). This records duplicate-prevention
    status WITHOUT mutating `locEpoch`, `locPromoted`, or `verify_receipt`. -/
def hiveMergeAbsorbPublishedDedup1498
    (targetMatch : Bool)
    (locState : Nat) (locPublishedDedup : Bool)
    (incState : Nat) (incPublished : Bool) : Bool :=
  targetMatch &&
  (decide (locState = hiveStateValidated1498) || decide (locState = hiveStateRejected1498)) &&
  decide (incState = locState) &&
  (!locPublishedDedup) &&
  incPublished

/-- Abstract terminal merge record modeling local `state`, `epoch`, `verifyReceiptEpoch`,
    same-epoch `promoted`, and cross-epoch `publishedDedup` across coordinator sync (`#1526`). -/
structure HiveTerminalMergeRecord1498 where
  state : Nat
  epoch : Nat
  verifyReceiptEpoch : Nat
  promoted : Bool
  publishedDedup : Bool
  deriving Repr, DecidableEq

/-- Pure model of a coordinator merge step applied to a local task record (`#1526`).
    On a terminal local record, `epoch` and `verifyReceiptEpoch` are NEVER overwritten;
    same-epoch promotion sets `promoted := true` and `publishedDedup := true`, while
    cross-epoch published status sets ONLY `publishedDedup := true`. -/
def hiveMergeStep1498
    (targetMatch : Bool)
    (loc inc : HiveTerminalMergeRecord1498) : HiveTerminalMergeRecord1498 :=
  if hiveMergeTakeIncoming1498 targetMatch
      loc.state loc.epoch loc.promoted inc.state inc.epoch inc.promoted then
    if hiveIsTerminalState1498 loc.state then
      { loc with promoted := true, publishedDedup := true }
    else
      { inc with publishedDedup := loc.publishedDedup || inc.publishedDedup || inc.promoted }
  else if hiveMergeAbsorbPublishedDedup1498 targetMatch
      loc.state loc.publishedDedup
      inc.state (inc.promoted || inc.publishedDedup) then
    { loc with publishedDedup := true }
  else
    loc

/-- Constant-time bearer-token & role isolation check: GPU workers (`role = 0`) can NEVER
    authorize `Publisher` (`role = 1`) write operations. -/
def hiveAuthRoleAdmit1498 (tokenMatch : Bool) (callerRole requiredRole : Nat) : Bool :=
  tokenMatch && decide (callerRole = requiredRole)

/-- Isolated opt-in Issue publisher admission guard: requires explicit owner opt-in,
    `Publisher` role (`1`), `Validated` state (`4`), not already promoted, digest absent from
    existing open/closed Issues, hygiene clean, and `dailyPublished < dailyCap`. -/
def hivePublishAdmit1498
    (optInEnabled : Bool) (callerRole state : Nat)
    (alreadyPromoted existingIssueFound hygieneClean : Bool)
    (dailyPublished dailyCap : Nat) : Bool :=
  optInEnabled &&
  decide (callerRole = hiveRolePublisher1498) &&
  decide (state = hiveStateValidated1498) &&
  (!alreadyPromoted) &&
  (!existingIssueFound) &&
  hygieneClean &&
  decide (dailyPublished < dailyCap)

/-- 24/7 opportunistic watchdog cycle admission: halts fail-closed on `STOP` sentinel,
    active foreground serving, unobservable telemetry, low disk, exhausted budget, or
    unexpired thermal cooldown. -/
def hiveWatchdogAdmit1498
    (stopSentinel foregroundActive telemetryOk cooldownElapsed : Bool)
    (diskFreeMiB minDiskMiB trialBudgetSecs remainingBudgetSecs : Nat) : Bool :=
  (!stopSentinel) &&
  (!foregroundActive) &&
  telemetryOk &&
  cooldownElapsed &&
  decide (minDiskMiB ≤ diskFreeMiB) &&
  decide (0 < trialBudgetSecs) &&
  decide (trialBudgetSecs ≤ remainingBudgetSecs)

/-- Phase 3 continuous idle-streak transition (`#1498`, hardened by `#1525`):
    - On the FIRST observation or immediately after ANY reset (`hasPrevIdleSample = false`),
      credits `0s` and returns `0` (preventing 0-second bypass of `idle_trigger_secs`).
    - On subsequent consecutive idle observations (`hasPrevIdleSample = true ∧ gpuIdleOk ∧
      !fgActive ∧ !stopSentinel`), advances by `min(requestedStepSecs, monotonicElapsedSecs)`
      (saturating at `u64::MAX`), strictly upper-bounded by the monotonic clock delta.
    - Any GPU activity, foreground serving demand, or `STOP` sentinel resets the streak to `0`. -/
def hiveIdleStreakNext1498
    (prevStreakSecs requestedStepSecs monotonicElapsedSecs : Nat)
    (hasPrevIdleSample gpuIdleOk fgActive stopSentinel : Bool) : Nat :=
  if hasPrevIdleSample && gpuIdleOk && (!fgActive) && (!stopSentinel) then
    satAdd64 prevStreakSecs (Nat.min requestedStepSecs monotonicElapsedSecs)
  else
    0

/-- Phase 3 continuous idle-trigger readiness (`#1498`):
    Returns `true` iff `streakSecs >= triggerSecs` (for `triggerSecs = 900`, requires 15
    uninterrupted idle minutes before releasing the next probe). -/
def hiveIdleTriggerReady1498 (streakSecs triggerSecs : Nat) : Bool :=
  decide (triggerSecs ≤ streakSecs)

-- ============================================================================
-- 3. Constructive Safety Theorems
-- ============================================================================

/-- **Theorem 8 (`hive_active_same_boot_lease_never_reclaimed_1498`)**:
    An active unexpired lease (`nowSecs < leaseExpirySecs`) on the same boot (`bootHi/Lo`
    matching) is NEVER reclaimable, and terminal tasks (`Validated`/`Rejected`) are NEVER
    reclaimable. -/
theorem hive_active_same_boot_lease_never_reclaimed_1498
    (nowSecs leaseExpirySecs bHi bLo : Nat) (hUnexp : nowSecs < leaseExpirySecs) :
    hiveLeaseReclaimable1498 hiveStateLeased1498 nowSecs leaseExpirySecs true bHi bLo bHi bLo = false ∧
    (∀ s sh, hiveIsTerminalState1498 s = true →
      ∀ hHi hLo, hiveLeaseReclaimable1498 s nowSecs leaseExpirySecs sh bHi bLo hHi hLo = false) := by
  constructor
  · unfold hiveLeaseReclaimable1498
    have hnot : ¬ (leaseExpirySecs ≤ nowSecs) := by omega
    simp [hnot]
  · intro s sh hTerm hHi hLo
    unfold hiveIsTerminalState1498 hiveStateValidated1498 hiveStateRejected1498 at hTerm
    unfold hiveLeaseReclaimable1498 hiveStateLeased1498
    simp only [Bool.or_eq_true, beq_iff_eq] at hTerm
    rcases hTerm with rfl | rfl <;> simp

/-- **Theorem 8b (`hive_cross_host_unexpired_lease_never_reclaimed_1498`)**:
    In a multi-host Private Hive, an active unexpired lease held by Host A (`sameHost = false`)
    is NEVER reclaimed by Host B regardless of Host B's distinct `boot_id`. -/
theorem hive_cross_host_unexpired_lease_never_reclaimed_1498
    (nowSecs leaseExpirySecs lHi lLo hHi hLo : Nat) (hUnexp : nowSecs < leaseExpirySecs) :
    hiveLeaseReclaimable1498 hiveStateLeased1498 nowSecs leaseExpirySecs false lHi lLo hHi hLo = false := by
  unfold hiveLeaseReclaimable1498
  have hnot : ¬ (leaseExpirySecs ≤ nowSecs) := by omega
  simp [hnot]

/-- **Theorem 9 (`hive_reboot_or_expiry_reclaims_lease_1498`)**:
    A `Leased` task is deterministically reclaimable once expired OR after the same host reboots. -/
theorem hive_reboot_or_expiry_reclaims_lease_1498
    (nowSecs leaseExpirySecs lHi lLo hHi hLo : Nat)
    (sameHost : Bool)
    (hTrig : leaseExpirySecs ≤ nowSecs ∨ (sameHost = true ∧ (lHi ≠ hHi ∨ lLo ≠ hLo))) :
    hiveLeaseReclaimable1498 hiveStateLeased1498 nowSecs leaseExpirySecs sameHost lHi lLo hHi hLo = true := by
  unfold hiveLeaseReclaimable1498
  rcases hTrig with hexp | ⟨hsh, hboot⟩
  · simp [hexp]
  · subst hsh
    rcases hboot with hhi | hlo
    · simp [hhi]
    · simp [hlo]

/-- **Theorem 10 (`hive_merge_cross_target_rejected_1498`)**:
    Merging records from distinct canonical targets (`targetMatch = false`) is always rejected. -/
theorem hive_merge_cross_target_rejected_1498
    (ls le is ie : Nat) (lp ip : Bool) :
    hiveMergeTakeIncoming1498 false ls le lp is ie ip = false := by
  unfold hiveMergeTakeIncoming1498
  simp

/-- **Theorem 11 (`hive_merge_idempotent_1498`)**:
    Merging a task record with an identical copy is strictly idempotent (`false`, no mutation). -/
theorem hive_merge_idempotent_1498 (tm : Bool) (s e : Nat) (p : Bool) :
    hiveMergeTakeIncoming1498 tm s e p s e p = false := by
  unfold hiveMergeTakeIncoming1498
  by_cases htm : tm = false
  · subst htm; simp
  · have htmT : tm = true := by cases tm <;> simp_all
    subst htmT
    by_cases ht : (decide (s = hiveStateValidated1498) || decide (s = hiveStateRejected1498)) = true
    · simp [ht]
    · have htF : (decide (s = hiveStateValidated1498) || decide (s = hiveStateRejected1498)) = false := by
        cases h : (decide (s = hiveStateValidated1498) || decide (s = hiveStateRejected1498)) <;> simp_all
      simp [htF]

/-- **Theorem 12 (`hive_merge_terminal_never_regresses_or_flips_1498`)**:
    Once a task reaches a terminal state (`Validated` or `Rejected`), coordinator sync can
    NEVER regress it to a non-terminal state, NEVER flip `Validated <-> Rejected`, NEVER
    replace it with a different epoch (`ie ≠ le`), and NEVER revert `promoted = true` to `false`. -/
theorem hive_merge_terminal_never_regresses_or_flips_1498
    (ls le is ie : Nat) (lp ip : Bool)
    (hTerm : hiveIsTerminalState1498 ls = true) :
    (is ≠ ls → hiveMergeTakeIncoming1498 true ls le lp is ie ip = false) ∧
    (ie ≠ le → hiveMergeTakeIncoming1498 true ls le lp is ie ip = false) ∧
    (lp = true → hiveMergeTakeIncoming1498 true ls le lp is ie ip = false) := by
  unfold hiveIsTerminalState1498 at hTerm
  simp only [Bool.or_eq_true, beq_iff_eq] at hTerm
  have hDec : (decide (ls = hiveStateValidated1498) || decide (ls = hiveStateRejected1498)) = true := by
    rcases hTerm with rfl | rfl <;> simp
  refine ⟨?_, ?_, ?_⟩
  · intro hne
    unfold hiveMergeTakeIncoming1498
    simp [hDec, hne]
  · intro hne
    unfold hiveMergeTakeIncoming1498
    simp [hDec, hne]
  · intro hlp
    subst hlp
    unfold hiveMergeTakeIncoming1498
    simp [hDec]

/-- **Theorem 12b (`hive_merge_terminal_preserves_epoch_and_verify_receipt_1498`, `#1526`)**:
    For any terminal local record (`Validated` or `Rejected`) and ANY incoming record
    (older epoch `ie < le`, equal epoch `ie = le`, or newer epoch `ie > le`), `hiveMergeStep1498`:
    1. Strictly preserves `state`, `epoch`, and `verifyReceiptEpoch`.
    2. Never reverts `promoted = true` or `publishedDedup = true`.
    3. Records cross-epoch published status in `publishedDedup = true` for duplicate prevention
       (blocking `hivePublishAdmit1498` when `alreadyPromoted = out.promoted || out.publishedDedup`)
       without altering `epoch` or `verifyReceiptEpoch`. -/
theorem hive_merge_terminal_preserves_epoch_and_verify_receipt_1498
    (tm : Bool) (loc inc : HiveTerminalMergeRecord1498)
    (hTerm : hiveIsTerminalState1498 loc.state = true) :
    let out := hiveMergeStep1498 tm loc inc
    out.state = loc.state ∧
    out.epoch = loc.epoch ∧
    out.verifyReceiptEpoch = loc.verifyReceiptEpoch ∧
    (loc.promoted = true → out.promoted = true) ∧
    (loc.publishedDedup = true → out.publishedDedup = true) ∧
    (tm = true → inc.state = loc.state → (inc.promoted = true ∨ inc.publishedDedup = true) →
      out.publishedDedup = true) := by
  dsimp only
  unfold hiveMergeStep1498
  split
  · simp
  · split
    · simp
    · rename_i hTake hDedup
      refine ⟨rfl, rfl, rfl, fun h => h, fun h => h, ?_⟩
      intro htm hst hpub
      have hDec : (decide (loc.state = hiveStateValidated1498) || decide (loc.state = hiveStateRejected1498)) = true := by
        unfold hiveIsTerminalState1498 at hTerm
        simp only [Bool.or_eq_true, beq_iff_eq] at hTerm
        rcases hTerm with h | h <;> simp [h]
      have hPubOr : (inc.promoted || inc.publishedDedup) = true := by
        rcases hpub with h | h <;> simp [h]
      by_cases hpd : loc.publishedDedup = true
      · exact hpd
      · have hpdF : loc.publishedDedup = false := by cases h : loc.publishedDedup <;> simp_all
        exfalso
        apply hDedup
        unfold hiveMergeAbsorbPublishedDedup1498
        simp [htm, hDec, hst, hpdF, hPubOr]

/-- **Theorem 13 (`hive_worker_cannot_authorize_publisher_1498`)**:
    Even with a valid token, a GPU worker (`role = 0`) can NEVER pass `Publisher` (`role = 1`)
    authorization or publisher admission (enforcing zero GitHub write power on GPU workers). -/
theorem hive_worker_cannot_authorize_publisher_1498
    (tok optIn prom dup hyg : Bool) (st pub cap : Nat) :
    hiveAuthRoleAdmit1498 tok hiveRoleWorker1498 hiveRolePublisher1498 = false ∧
    hivePublishAdmit1498 optIn hiveRoleWorker1498 st prom dup hyg pub cap = false := by
  constructor
  · unfold hiveAuthRoleAdmit1498 hiveRoleWorker1498 hiveRolePublisher1498
    simp
  · unfold hivePublishAdmit1498 hiveRoleWorker1498 hiveRolePublisher1498
    simp

/-- **Theorem 14 (`hive_publish_dedup_and_opt_in_enforced_1498`)**:
    Issue publishing is strictly blocked if opt-in is disabled, already promoted, an existing
    open/closed Issue already carries the digest, hygiene failed, state ≠ Validated, or daily
    cap is exhausted. -/
theorem hive_publish_dedup_and_opt_in_enforced_1498
    (optIn prom dup hyg : Bool) (role st pub cap : Nat)
    (hAdmit : hivePublishAdmit1498 optIn role st prom dup hyg pub cap = true) :
    optIn = true ∧
    role = hiveRolePublisher1498 ∧
    st = hiveStateValidated1498 ∧
    prom = false ∧
    dup = false ∧
    hyg = true ∧
    pub < cap := by
  unfold hivePublishAdmit1498 at hAdmit
  simp only [Bool.and_eq_true, Bool.not_eq_true', decide_eq_true_eq] at hAdmit
  exact ⟨hAdmit.1.1.1.1.1.1, hAdmit.1.1.1.1.1.2, hAdmit.1.1.1.1.2,
    hAdmit.1.1.1.2, hAdmit.1.1.2, hAdmit.1.2, hAdmit.2⟩

/-- **Theorem 15 (`hive_watchdog_fail_closed_1498`)**:
    The 24/7 opportunistic watchdog NEVER admits a trial when `STOP` is active, foreground
    demand is detected, telemetry is unobservable, disk space is below quota, cooldown is
    active, or remaining budget is insufficient. -/
theorem hive_watchdog_fail_closed_1498
    (stop fg tel cool : Bool) (df md tb rb : Nat)
    (hAdmit : hiveWatchdogAdmit1498 stop fg tel cool df md tb rb = true) :
    stop = false ∧ fg = false ∧ tel = true ∧ cool = true ∧
    md ≤ df ∧ 0 < tb ∧ tb ≤ rb := by
  unfold hiveWatchdogAdmit1498 at hAdmit
  simp only [Bool.and_eq_true, Bool.not_eq_true', decide_eq_true_eq] at hAdmit
  exact ⟨hAdmit.1.1.1.1.1.1, hAdmit.1.1.1.1.1.2, hAdmit.1.1.1.1.2,
    hAdmit.1.1.1.2, hAdmit.1.1.2, hAdmit.1.2, hAdmit.2⟩

/-- **Theorem 16 (`hive_idle_streak_resets_on_activity_1498`)**:
    Any busy GPU (`gpuIdleOk = false`), active foreground serving (`fgActive = true`), or
    `STOP` sentinel (`stopSentinel = true`) IMMEDIATELY resets the continuous idle streak to `0`. -/
theorem hive_idle_streak_resets_on_activity_1498
    (prev req elapsed : Nat) (hasPrev gpuIdle fg stop : Bool)
    (hBusy : gpuIdle = false ∨ fg = true ∨ stop = true) :
    hiveIdleStreakNext1498 prev req elapsed hasPrev gpuIdle fg stop = 0 := by
  unfold hiveIdleStreakNext1498
  rcases hBusy with h | h | h <;> simp [h]

/-- **Theorem 16b (`hive_idle_streak_first_or_post_reset_zero_1498`, `#1525`)**:
    On the first observation OR the first observation immediately after any reset
    (`hasPrevIdleSample = false`), `hiveIdleStreakNext1498` ALWAYS returns `0` regardless of
    `requestedStepSecs` or `monotonicElapsedSecs`, and for any `trigger > 0`,
    `hiveIdleTriggerReady1498` is strictly `false` (proving 0-second bypass is impossible). -/
theorem hive_idle_streak_first_or_post_reset_zero_1498
    (prev req elapsed trigger : Nat) (gpuIdle fg stop : Bool) (hPos : 0 < trigger) :
    hiveIdleStreakNext1498 prev req elapsed false gpuIdle fg stop = 0 ∧
    hiveIdleTriggerReady1498 (hiveIdleStreakNext1498 prev req elapsed false gpuIdle fg stop) trigger = false := by
  have hZero : hiveIdleStreakNext1498 prev req elapsed false gpuIdle fg stop = 0 := by
    unfold hiveIdleStreakNext1498
    simp
  refine ⟨hZero, ?_⟩
  rw [hZero]
  unfold hiveIdleTriggerReady1498
  have hnot : ¬ (trigger ≤ 0) := by omega
  simp [hnot]

/-- **Theorem 16c (`hive_idle_streak_bounded_by_monotonic_elapsed_1498`, `#1525`)**:
    The continuous idle streak increment is strictly upper-bounded by the monotonic clock
    elapsed time `monotonicElapsedSecs`: `next ≤ prev + monotonicElapsedSecs`. -/
theorem hive_idle_streak_bounded_by_monotonic_elapsed_1498
    (prev req elapsed : Nat) (hasPrev gpuIdle fg stop : Bool) :
    hiveIdleStreakNext1498 prev req elapsed hasPrev gpuIdle fg stop ≤ prev + elapsed := by
  unfold hiveIdleStreakNext1498 satAdd64
  split
  · have h1 : Nat.min u64MaxNat (prev + Nat.min req elapsed) ≤ prev + Nat.min req elapsed :=
      Nat.min_le_right _ _
    have h2 : Nat.min req elapsed ≤ elapsed := Nat.min_le_right _ _
    omega
  · omega

/-- **Theorem 17 (`hive_idle_trigger_never_fires_early_1498`)**:
    For any `streakSecs < triggerSecs`, `hiveIdleTriggerReady1498` is strictly `false`
    (in particular, after any busy reset to `0` with `triggerSecs = 900`, it cannot fire early). -/
theorem hive_idle_trigger_never_fires_early_1498
    (streak trigger : Nat) (hLt : streak < trigger) :
    hiveIdleTriggerReady1498 streak trigger = false := by
  unfold hiveIdleTriggerReady1498
  have hnot : ¬ (trigger ≤ streak) := by omega
  simp [hnot]

/-- **Theorem 18 (`hive_idle_streak_advances_when_idle_1498`)**:
    When idle after a prior idle anchor (`hasPrev = true ∧ gpuIdleOk = true ∧ fgActive = false ∧
    stopSentinel = false`) and below `u64::MAX`, the continuous idle streak advances strictly by
    `min(requestedStepSecs, monotonicElapsedSecs)`. -/
theorem hive_idle_streak_advances_when_idle_1498
    (prev req elapsed : Nat) (hBound : prev + Nat.min req elapsed ≤ u64MaxNat) :
    hiveIdleStreakNext1498 prev req elapsed true true false false = prev + Nat.min req elapsed := by
  unfold hiveIdleStreakNext1498 satAdd64
  simp [Nat.min_eq_right hBound]

-- ============================================================================
-- 4. LowRustIR Verified Codegen Exports (`generated_low_ir.rs`)
-- ============================================================================

def irHiveLeaseReclaimable1498Expr : BoolExpr :=
  .and (.eq (.var "state") (.lit hiveStateLeased1498))
    (.or (.le (.var "lease_expiry_secs") (.var "now_secs"))
         (.and (.var "same_host")
               (.or (.not (.eq (.var "lease_boot_hi") (.var "host_boot_hi")))
                    (.not (.eq (.var "lease_boot_lo") (.var "host_boot_lo"))))))

theorem irHiveLeaseReclaimable1498_sound
    (state nowSecs expSecs : Nat) (sameHost : Bool) (lHi lLo hHi hLo : Nat) :
    evalBool
      { u64Val := fun k =>
          if k == "state" then state
          else if k == "now_secs" then nowSecs
          else if k == "lease_expiry_secs" then expSecs
          else if k == "lease_boot_hi" then lHi
          else if k == "lease_boot_lo" then lLo
          else if k == "host_boot_hi" then hHi
          else if k == "host_boot_lo" then hLo
          else 0
        boolVal := fun k =>
          if k == "same_host" then sameHost else false }
      irHiveLeaseReclaimable1498Expr =
    hiveLeaseReclaimable1498 state nowSecs expSecs sameHost lHi lLo hHi hLo := by
  unfold irHiveLeaseReclaimable1498Expr hiveLeaseReclaimable1498 hiveStateLeased1498
  simp [evalBool, evalU64, Nat.min_eq_right (by decide : 1 ≤ u64MaxNat)]

def irHiveMergeTakeIncoming1498Expr : BoolExpr :=
  .and (.var "target_match")
    (.or
      (.and
        (.or (.eq (.var "loc_state") (.lit hiveStateValidated1498))
             (.eq (.var "loc_state") (.lit hiveStateRejected1498)))
        (.and (.and (.and (.eq (.var "inc_state") (.var "loc_state"))
                          (.eq (.var "inc_epoch") (.var "loc_epoch")))
                    (.not (.var "loc_promoted")))
              (.var "inc_promoted")))
      (.and
        (.not (.or (.eq (.var "loc_state") (.lit hiveStateValidated1498))
                   (.eq (.var "loc_state") (.lit hiveStateRejected1498))))
        (.or
          (.and
            (.or (.eq (.var "inc_state") (.lit hiveStateValidated1498))
                 (.eq (.var "inc_state") (.lit hiveStateRejected1498)))
            (.and (.lt (.lit 0) (.var "inc_epoch"))
                  (.le (.var "loc_epoch") (.var "inc_epoch"))))
          (.and
            (.not (.or (.eq (.var "inc_state") (.lit hiveStateValidated1498))
                       (.eq (.var "inc_state") (.lit hiveStateRejected1498))))
            (.or (.lt (.var "loc_epoch") (.var "inc_epoch"))
                 (.and (.eq (.var "loc_epoch") (.var "inc_epoch"))
                       (.lt (.var "loc_state") (.var "inc_state"))))))))

theorem irHiveMergeTakeIncoming1498_sound
    (tm : Bool) (ls le : Nat) (lp : Bool) (is ie : Nat) (ip : Bool) :
    evalBool
      { u64Val := fun k =>
          if k == "loc_state" then ls
          else if k == "loc_epoch" then le
          else if k == "inc_state" then is
          else if k == "inc_epoch" then ie
          else 0
        boolVal := fun k =>
          if k == "target_match" then tm
          else if k == "loc_promoted" then lp
          else if k == "inc_promoted" then ip
          else false }
      irHiveMergeTakeIncoming1498Expr =
    hiveMergeTakeIncoming1498 tm ls le lp is ie ip := by
  unfold irHiveMergeTakeIncoming1498Expr hiveMergeTakeIncoming1498
    hiveStateValidated1498 hiveStateRejected1498
  simp only [evalBool, evalU64,
    Nat.min_eq_right (by decide : 0 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 4 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 5 ≤ u64MaxNat)]
  cases tm
  · simp
  · by_cases hloc : (decide (ls = 4) || decide (ls = 5)) = true
    · simp [hloc]
    · have hlocF : (decide (ls = 4) || decide (ls = 5)) = false := by
        cases h : (decide (ls = 4) || decide (ls = 5)) <;> simp_all
      by_cases hinc : (decide (is = 4) || decide (is = 5)) = true
      · simp [hlocF, hinc]
      · have hincF : (decide (is = 4) || decide (is = 5)) = false := by
          cases h : (decide (is = 4) || decide (is = 5)) <;> simp_all
        simp [hlocF, hincF]

def irHiveMergeAbsorbPublishedDedup1498Expr : BoolExpr :=
  .and (.and (.and (.and
    (.var "target_match")
    (.or (.eq (.var "loc_state") (.lit hiveStateValidated1498))
         (.eq (.var "loc_state") (.lit hiveStateRejected1498))))
    (.eq (.var "inc_state") (.var "loc_state")))
    (.not (.var "loc_published_dedup")))
    (.var "inc_published")

theorem irHiveMergeAbsorbPublishedDedup1498_sound
    (tm : Bool) (ls : Nat) (lpd : Bool) (is : Nat) (ipub : Bool) :
    evalBool
      { u64Val := fun k =>
          if k == "loc_state" then ls
          else if k == "inc_state" then is
          else 0
        boolVal := fun k =>
          if k == "target_match" then tm
          else if k == "loc_published_dedup" then lpd
          else if k == "inc_published" then ipub
          else false }
      irHiveMergeAbsorbPublishedDedup1498Expr =
    hiveMergeAbsorbPublishedDedup1498 tm ls lpd is ipub := by
  unfold irHiveMergeAbsorbPublishedDedup1498Expr hiveMergeAbsorbPublishedDedup1498
    hiveStateValidated1498 hiveStateRejected1498
  simp [evalBool, evalU64,
    Nat.min_eq_right (by decide : 4 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 5 ≤ u64MaxNat),
    Bool.and_assoc]

def irHiveAuthRoleAdmit1498Expr : BoolExpr :=
  .and (.var "token_match") (.eq (.var "caller_role") (.var "required_role"))

theorem irHiveAuthRoleAdmit1498_sound (tok : Bool) (cr rr : Nat) :
    evalBool
      { u64Val := fun k =>
          if k == "caller_role" then cr
          else if k == "required_role" then rr
          else 0
        boolVal := fun k =>
          if k == "token_match" then tok else false }
      irHiveAuthRoleAdmit1498Expr =
    hiveAuthRoleAdmit1498 tok cr rr := by
  unfold irHiveAuthRoleAdmit1498Expr hiveAuthRoleAdmit1498
  simp [evalBool, evalU64]

def irHivePublishAdmit1498Expr : BoolExpr :=
  .and (.and (.and (.and (.and (.and
    (.var "opt_in_enabled")
    (.eq (.var "caller_role") (.lit hiveRolePublisher1498)))
    (.eq (.var "state") (.lit hiveStateValidated1498)))
    (.not (.var "already_promoted")))
    (.not (.var "existing_issue_found")))
    (.var "hygiene_clean"))
    (.lt (.var "daily_published") (.var "daily_cap"))

theorem irHivePublishAdmit1498_sound
    (optIn : Bool) (role st : Nat) (prom dup hyg : Bool) (pub cap : Nat) :
    evalBool
      { u64Val := fun k =>
          if k == "caller_role" then role
          else if k == "state" then st
          else if k == "daily_published" then pub
          else if k == "daily_cap" then cap
          else 0
        boolVal := fun k =>
          if k == "opt_in_enabled" then optIn
          else if k == "already_promoted" then prom
          else if k == "existing_issue_found" then dup
          else if k == "hygiene_clean" then hyg
          else false }
      irHivePublishAdmit1498Expr =
    hivePublishAdmit1498 optIn role st prom dup hyg pub cap := by
  unfold irHivePublishAdmit1498Expr hivePublishAdmit1498
    hiveRolePublisher1498 hiveStateValidated1498
  simp [evalBool, evalU64,
    Nat.min_eq_right (by decide : 1 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 4 ≤ u64MaxNat),
    Bool.and_assoc]

def irHiveWatchdogAdmit1498Expr : BoolExpr :=
  .and (.and (.and (.and (.and (.and
    (.not (.var "stop_sentinel"))
    (.not (.var "foreground_active")))
    (.var "telemetry_ok"))
    (.var "cooldown_elapsed"))
    (.le (.var "min_disk_mib") (.var "disk_free_mib")))
    (.lt (.lit 0) (.var "trial_budget_secs")))
    (.le (.var "trial_budget_secs") (.var "remaining_budget_secs"))

theorem irHiveWatchdogAdmit1498_sound
    (stop fg tel cool : Bool) (df md tb rb : Nat) :
    evalBool
      { u64Val := fun k =>
          if k == "disk_free_mib" then df
          else if k == "min_disk_mib" then md
          else if k == "trial_budget_secs" then tb
          else if k == "remaining_budget_secs" then rb
          else 0
        boolVal := fun k =>
          if k == "stop_sentinel" then stop
          else if k == "foreground_active" then fg
          else if k == "telemetry_ok" then tel
          else if k == "cooldown_elapsed" then cool
          else false }
      irHiveWatchdogAdmit1498Expr =
    hiveWatchdogAdmit1498 stop fg tel cool df md tb rb := by
  unfold irHiveWatchdogAdmit1498Expr hiveWatchdogAdmit1498
  simp [evalBool, evalU64,
    Nat.min_eq_right (by decide : 0 ≤ u64MaxNat),
    Bool.and_assoc]

def irHiveIdleStreakNext1498Expr : U64Expr :=
  .ite
    (.and (.and (.and (.var "has_prev_idle_sample") (.var "gpu_idle_ok"))
                (.not (.var "fg_active")))
          (.not (.var "stop_sentinel")))
    (.satAdd (.var "prev_streak_secs")
             (.min (.var "requested_step_secs") (.var "monotonic_elapsed_secs")))
    (.lit 0)

theorem irHiveIdleStreakNext1498_sound
    (prev req elapsed : Nat) (hasPrev gpuIdle fg stop : Bool) :
    evalU64
      { u64Val := fun k =>
          if k == "prev_streak_secs" then prev
          else if k == "requested_step_secs" then req
          else if k == "monotonic_elapsed_secs" then elapsed
          else 0
        boolVal := fun k =>
          if k == "has_prev_idle_sample" then hasPrev
          else if k == "gpu_idle_ok" then gpuIdle
          else if k == "fg_active" then fg
          else if k == "stop_sentinel" then stop
          else false }
      irHiveIdleStreakNext1498Expr =
    hiveIdleStreakNext1498 prev req elapsed hasPrev gpuIdle fg stop := by
  unfold irHiveIdleStreakNext1498Expr hiveIdleStreakNext1498
  simp [evalU64, evalBool, Nat.min_eq_right (by decide : 0 ≤ u64MaxNat)]

def irHiveIdleTriggerReady1498Expr : BoolExpr :=
  .le (.var "trigger_secs") (.var "streak_secs")

theorem irHiveIdleTriggerReady1498_sound (streak trigger : Nat) :
    evalBool
      { u64Val := fun k =>
          if k == "streak_secs" then streak
          else if k == "trigger_secs" then trigger
          else 0
        boolVal := fun _ => false }
      irHiveIdleTriggerReady1498Expr =
    hiveIdleTriggerReady1498 streak trigger := by
  unfold irHiveIdleTriggerReady1498Expr hiveIdleTriggerReady1498
  simp [evalBool, evalU64]

/-- Phase 2 LowRustIR functions emitted into `crates/leansonic-core/src/generated_low_ir.rs`. -/
def privateHivePhase2_1498Fns : List FnDecl :=
  [ { name := "hive_lease_reclaimable_1498_ir"
      doc := "Issue `#1498` Phase 2: Reclaim a `Leased` task iff expired or the same host rebooted (`same_host && boot_id` changed)."
      params :=
        [ ("state", .u64)
        , ("now_secs", .u64)
        , ("lease_expiry_secs", .u64)
        , ("same_host", .bool)
        , ("lease_boot_hi", .u64)
        , ("lease_boot_lo", .u64)
        , ("host_boot_hi", .u64)
        , ("host_boot_lo", .u64) ]
      body := .retBool irHiveLeaseReclaimable1498Expr }
  , { name := "hive_merge_take_incoming_1498_ir"
      doc := "Issue `#1498`/`#1526`: Idempotent monotonic coordinator ledger merge predicate (never regresses terminal states, never replaces terminal epoch/verify_receipt on mismatched epochs)."
      params :=
        [ ("target_match", .bool)
        , ("loc_state", .u64)
        , ("loc_epoch", .u64)
        , ("loc_promoted", .bool)
        , ("inc_state", .u64)
        , ("inc_epoch", .u64)
        , ("inc_promoted", .bool) ]
      body := .retBool irHiveMergeTakeIncoming1498Expr }
  , { name := "hive_merge_absorb_published_dedup_1498_ir"
      doc := "Issue `#1526`: Separate terminal-state published-dedup absorption predicate (prevents duplicate Issue publishing across epochs without mutating local epoch or verify_receipt)."
      params :=
        [ ("target_match", .bool)
        , ("loc_state", .u64)
        , ("loc_published_dedup", .bool)
        , ("inc_state", .u64)
        , ("inc_published", .bool) ]
      body := .retBool irHiveMergeAbsorbPublishedDedup1498Expr }
  , { name := "hive_auth_role_admit_1498_ir"
      doc := "Issue `#1498` Phase 2: Bearer-token & caller-role isolation gate (GPU worker cannot authorize publisher writes)."
      params :=
        [ ("token_match", .bool)
        , ("caller_role", .u64)
        , ("required_role", .u64) ]
      body := .retBool irHiveAuthRoleAdmit1498Expr }
  , { name := "hive_publish_admit_1498_ir"
      doc := "Issue `#1498` Phase 2: Isolated opt-in Issue publisher dedup & daily-cap gate."
      params :=
        [ ("opt_in_enabled", .bool)
        , ("caller_role", .u64)
        , ("state", .u64)
        , ("already_promoted", .bool)
        , ("existing_issue_found", .bool)
        , ("hygiene_clean", .bool)
        , ("daily_published", .u64)
        , ("daily_cap", .u64) ]
      body := .retBool irHivePublishAdmit1498Expr }
  , { name := "hive_watchdog_admit_1498_ir"
      doc := "Issue `#1498` Phase 2: 24/7 opportunistic watchdog fail-closed cycle admission guard."
      params :=
        [ ("stop_sentinel", .bool)
        , ("foreground_active", .bool)
        , ("telemetry_ok", .bool)
        , ("cooldown_elapsed", .bool)
        , ("disk_free_mib", .u64)
        , ("min_disk_mib", .u64)
        , ("trial_budget_secs", .u64)
        , ("remaining_budget_secs", .u64) ]
      body := .retBool irHiveWatchdogAdmit1498Expr }
  , { name := "hive_idle_streak_next_1498_ir"
      doc := "Issue `#1498`/`#1525`: Continuous idle-streak transition (first/post-reset sample strictly 0s; subsequent idle samples bounded by monotonic_elapsed_secs; immediate reset to 0 on activity/STOP)."
      params :=
        [ ("prev_streak_secs", .u64)
        , ("requested_step_secs", .u64)
        , ("monotonic_elapsed_secs", .u64)
        , ("has_prev_idle_sample", .bool)
        , ("gpu_idle_ok", .bool)
        , ("fg_active", .bool)
        , ("stop_sentinel", .bool) ]
      body := .retU64 irHiveIdleStreakNext1498Expr }
  , { name := "hive_idle_trigger_ready_1498_ir"
      doc := "Issue `#1498` Phase 3: Continuous idle-trigger readiness (`streak_secs >= trigger_secs`, default `900s` = 15 min)."
      params :=
        [ ("streak_secs", .u64)
        , ("trigger_secs", .u64) ]
      body := .retBool irHiveIdleTriggerReady1498Expr }
  ]

end LeanSonic.Proofs.PrivateHivePhase2_1498
