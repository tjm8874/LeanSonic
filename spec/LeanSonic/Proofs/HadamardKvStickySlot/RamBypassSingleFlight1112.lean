/-
  LeanSonic — RAM Prefix Bypass of Shorter Cold Single-Flight Wait (`#1112`)
  ==========================================================================
  Constructive Lean 4 proofs (`0 sorry`, `0 native_decide`, `0` custom axioms) for:
    1. Pure RAM-bypass decision spec `shouldBypassSingleFlightForRam1112Spec`:
       when there is no other existing non-RAM hit (`existingReuse = 0`), a genuine
       `Free` slot is available (`hasFreeSlot = true`), `minAdvantageDelta > 0`, and
       read-only `#1098`+`#1032`-qualified RAM match `ramReuseLen` beats the best cold
       single-flight shared boundary `singleFlightPos` by at least `minAdvantageDelta`
       (`ramReuseLen ≥ singleFlightPos + minAdvantageDelta`), bypass the shorter
       single-flight wait instead of stalling on a short checkpoint clone.
    2. Optional 1-tick deferral guard `shouldKeepDeferringRamBypass1112Spec`: keeps a
       bypassing follower queued strictly while the head leader is still `cursor = 0`
       and uncancelled, releasing immediately once the head completes its first prefill
       slice / emits its first token or is cancelled (protecting head TTFT from H2D
       serialization without arming an unused interior checkpoint).
    3. Read-only RAM candidate peek `ramPeekSelected1112` and state-invariance proof
       (`ram_peek_preserves_pool_state_1112`): zero `swap_remove`, zero `usedBytes`,
       LRU, `tick`, `restores`, `preTakeRejects`, or `evictions` mutation.
    4. Exact peek-to-take equivalence when pool state is unchanged
       (`ram_peek_eq_take_when_unchanged_1112`): read-only peek returns `some r` iff
       `#1098` `ramPreTakeStep1098` returns `some e` with `e.tokenLen = r`.
    5. Short RAM preservation (`ram_bypass_preserves_long_single_flight_1112`): short
       RAM hits (`R < K + Δ`, including `R < K`) NEVER break longer single-flight merges.
    6. Concurrent-consumer no-double-take (`ram_bypass_concurrent_consumer_no_double_take_1112`):
       after `F1` pops `P`, `F2`'s acquire-time re-check sees empty pool (`none`, `restores = 1`).
    7. Primary `64K` RAM vs `4K` single-flight scenario + negative edge-case proofs
       (`ram_bypass_primary_64k_vs_4k_and_negatives_1112`).
    8. Universal `LowRustIR` equivalences for `should_bypass_single_flight_for_ram_1112_ir`
       and `should_keep_deferring_ram_bypass_1112_ir`.
-/

import LeanSonic.Core.LowRustIR
import LeanSonic.Proofs.HadamardKvStickySlot.RamPreTakeGuard1098

namespace LeanSonic.Proofs.RamBypassSingleFlight1112

open LeanSonic.Core.LowRustIR
open LeanSonic.Proofs
open LeanSonic.Proofs.RamPreTakeGuard1098

-- ============================================================================
-- 1. Pure Specifications
-- ============================================================================

/-- Issue `#1112`: Pure decision predicate for bypassing a cold single-flight wait
    in favor of a strictly longer `#1098`+`#1032`-qualified `PromptParkPool` RAM restore.
    Written as `ramReuseLen ≥ singleFlightPos && ramReuseLen - singleFlightPos ≥ minAdvantageDelta`
    so both `Nat` and `u64` evaluations are completely overflow-free. -/
def shouldBypassSingleFlightForRam1112Spec
    (existingReuse : Nat) (hasFreeSlot vmmPolicyOk : Bool)
    (ramReuseLen singleFlightPos minAdvantageDelta : Nat) : Bool :=
  decide (existingReuse = 0) &&
  hasFreeSlot &&
  vmmPolicyOk &&
  decide (minAdvantageDelta > 0) &&
  decide (ramReuseLen > 0) &&
  decide (ramReuseLen ≥ singleFlightPos) &&
  decide (ramReuseLen - singleFlightPos ≥ minAdvantageDelta)

/-- Issue `#1112`: 1-tick leader-TTFT protection predicate — keeps a RAM-bypass follower
    deferred strictly while the same-round head leader is still at `cursor = 0` and live.
    Once the leader finishes monolithic prefill / advances `cursor > 0` or is cancelled,
    returns `false` so the follower immediately acquires its Free slot and restores RAM. -/
def shouldKeepDeferringRamBypass1112Spec
    (leaderStillAtCursorZero leaderCancelled : Bool) : Bool :=
  leaderStillAtCursorZero && !leaderCancelled

-- ============================================================================
-- 2. Read-Only Non-Destructive RAM Candidate Peek (`#1112` == `#1098`)
-- ============================================================================

/-- Models `PromptParkPool::peek_longest_prefix_respelled_matching_if` on the selected
    candidate index `selectedIdx`: validates `loopPasses` and `#1098`+`#1032` eligibility
    WITHOUT mutating `entries`, `usedBytes`, `spareBytes`, `tick`, `restores`,
    `preTakeRejects`, or `evictions`. -/
def ramPeekSelected1112
    (s : RamParkPoolState1098) (selectedIdx effPromptLen maxB expectedLoopPasses : Nat)
    (currentGdnExactFp32 : Bool) : RamParkPoolState1098 × Option Nat :=
  match s.entries[selectedIdx]? with
  | none => (s, none)
  | some e =>
      let loopMatches := decide (e.loopPasses = expectedLoopPasses)
      if shouldTakeParkedRamFull1098Spec
          effPromptLen e.tokenLen maxB
          e.purePrefillVerified e.gdnExactFp32 currentGdnExactFp32 loopMatches then
        (s, some e.tokenLen)
      else
        (s, none)

-- ============================================================================
-- 3. Constructive Mathematical Theorems
-- ============================================================================

/-- Theorem 1 (`#1112` Read-Only Peek Non-Destructiveness): `ramPeekSelected1112`
    never mutates `PromptParkPool` state (`entries`, LRU `lastUsed`, `usedBytes`,
    `spareBytes`, `tick`, `restores`, `preTakeRejects`, `evictions` all remain identical). -/
theorem ram_peek_preserves_pool_state_1112
    (s : RamParkPoolState1098) (selectedIdx effPromptLen maxB expectedLoopPasses : Nat)
    (currentGdnExactFp32 : Bool) :
    (ramPeekSelected1112 s selectedIdx effPromptLen maxB expectedLoopPasses currentGdnExactFp32).1 =
      s := by
  unfold ramPeekSelected1112
  cases s.entries[selectedIdx]? with
  | none => rfl
  | some e =>
      by_cases h :
          shouldTakeParkedRamFull1098Spec effPromptLen e.tokenLen maxB
            e.purePrefillVerified e.gdnExactFp32 currentGdnExactFp32
            (decide (e.loopPasses = expectedLoopPasses)) = true
      · simp [h]
      · simp [h]

/-- Theorem 2 (`#1112` State-Unchanged Peek == Take Equivalence): When pool state `s`
    is unchanged between read-only peek and acquire-time `#1098` `ramPreTakeStep1098`,
    peek returns `some len` if and only if take returns `some entry` with `entry.tokenLen = len`. -/
theorem ram_peek_eq_take_when_unchanged_1112
    (s : RamParkPoolState1098) (selectedIdx effPromptLen maxB expectedLoopPasses : Nat)
    (currentGdnExactFp32 : Bool) :
    (ramPeekSelected1112 s selectedIdx effPromptLen maxB expectedLoopPasses currentGdnExactFp32).2 =
      (ramPreTakeStep1098 s selectedIdx effPromptLen maxB expectedLoopPasses currentGdnExactFp32).2.map
        (·.tokenLen) := by
  unfold ramPeekSelected1112 ramPreTakeStep1098
  cases s.entries[selectedIdx]? with
  | none => rfl
  | some e =>
      by_cases h :
          shouldTakeParkedRamFull1098Spec effPromptLen e.tokenLen maxB
            e.purePrefillVerified e.gdnExactFp32 currentGdnExactFp32
            (decide (e.loopPasses = expectedLoopPasses)) = true
      · simp [h]
      · simp [h]

/-- Theorem 3 (`#1112` Short RAM Never Breaks Longer Single-Flight Merge): Whenever
    `ramReuseLen < singleFlightPos + minAdvantageDelta` (including every short RAM hit
    `ramReuseLen ≤ singleFlightPos`), `shouldBypassSingleFlightForRam1112Spec` returns `false`. -/
theorem ram_bypass_preserves_long_single_flight_1112
    (existingReuse : Nat) (hasFreeSlot vmmPolicyOk : Bool)
    (ramReuseLen singleFlightPos minAdvantageDelta : Nat)
    (hShort : ramReuseLen < singleFlightPos + minAdvantageDelta) :
    shouldBypassSingleFlightForRam1112Spec
      existingReuse hasFreeSlot vmmPolicyOk ramReuseLen singleFlightPos minAdvantageDelta = false := by
  unfold shouldBypassSingleFlightForRam1112Spec
  by_cases hGe : ramReuseLen ≥ singleFlightPos
  · have hSub : ¬ (ramReuseLen - singleFlightPos ≥ minAdvantageDelta) := by omega
    simp [hGe, hSub]
  · simp [hGe]

/-- Theorem 4 (`#1112` Guard Preconditions): Without a genuine `Free` slot, or when VMM policy
    holds off default-on (`vmmPolicyOk = false`), or when another non-RAM hit already exists
    (`existingReuse > 0`), or when disabled (`Δ = 0`), or when RAM hit is `0`,
    `shouldBypassSingleFlightForRam1112Spec` returns `false`. -/
theorem ram_bypass_requires_free_slot_and_zero_existing_1112
    (existingReuse : Nat) (hasFreeSlot vmmPolicyOk : Bool)
    (ramReuseLen singleFlightPos minAdvantageDelta : Nat)
    (hFail :
      existingReuse > 0 ∨ hasFreeSlot = false ∨ vmmPolicyOk = false ∨
      minAdvantageDelta = 0 ∨ ramReuseLen = 0) :
    shouldBypassSingleFlightForRam1112Spec
      existingReuse hasFreeSlot vmmPolicyOk ramReuseLen singleFlightPos minAdvantageDelta = false := by
  unfold shouldBypassSingleFlightForRam1112Spec
  rcases hFail with hEx | hFree | hVmm | hDelta | hRam
  · have hNe : existingReuse ≠ 0 := by omega
    simp [hNe]
  · simp [hFree]
  · simp [hVmm]
  · simp [hDelta]
  · simp [hRam]

/-- Theorem 5 (`#1112` Concurrent-Consumer No-Double-Take): When `F1` and `F2` both
    peek the same parked `65,536`-token pure-prefill `ExactFp32` entry `P`, `F1`'s
    acquire-time pop consumes `P` (`restores = 1`, `entries = []`), and `F2`'s subsequent
    acquire-time re-check observes `none` with `restores` unchanged (`1`, zero double-take). -/
theorem ram_bypass_concurrent_consumer_no_double_take_1112 :
    let p : RamParkedEntry1098 :=
      { entryId := 1
        tokenLen := 65536
        residentBytes := 1451151576
        lastUsed := 1
        purePrefillVerified := true
        gdnExactFp32 := true
        loopPasses := 1 }
    let s0 : RamParkPoolState1098 :=
      { entries := [p]
        budgetBytes := 4294967296
        usedBytes := 1451151576
        spareBytes := 0
        tick := 1
        restores := 0
        preTakeRejects := 0
        evictions := 0 }
    let peek1 := ramPeekSelected1112 s0 0 65664 18432 1 true
    let take1 := ramPreTakeStep1098 peek1.1 0 65664 18432 1 true
    let take2 := ramPreTakeStep1098 take1.1 0 65664 18432 1 true
    peek1.2 = some 65536 ∧
    take1.2 = some p ∧
    take1.1.entries = [] ∧
    take1.1.restores = 1 ∧
    take2.2 = none ∧
    take2.1.restores = 1 := by
  decide

/-- Theorem 6 (`#1112` Primary `64K` RAM vs `4K` Single-Flight & Negative Edge Cases):
    - `F = P(65,536) + 128` passes `#1098` peek (`some 65536`) and bypasses `K = 4,096`
      under both `Δ = 4,096` and `Δ = 8,192` (`remaining rows: 4,224 + 128 = 4,352 < 65,792`).
    - Short suffixes `P + 16` / `P + 31`, decoded `P`, `RestingInt8`, and loop mismatch
      all return `none` (`R = 0`) and never bypass.
    - `shouldKeepDeferringRamBypass1112Spec` releases immediately when the leader advances
      or is cancelled. -/
theorem ram_bypass_primary_64k_vs_4k_and_negatives_1112 :
    let pPure : RamParkedEntry1098 :=
      { entryId := 1, tokenLen := 65536, residentBytes := 1451151576, lastUsed := 1,
        purePrefillVerified := true, gdnExactFp32 := true, loopPasses := 1 }
    let pDec : RamParkedEntry1098 := { pPure with purePrefillVerified := false }
    let mkPool (e : RamParkedEntry1098) : RamParkPoolState1098 :=
      { entries := [e], budgetBytes := 4294967296, usedBytes := e.residentBytes,
        spareBytes := 0, tick := 1, restores := 0, preTakeRejects := 0, evictions := 0 }
    (ramPeekSelected1112 (mkPool pPure) 0 65664 18432 1 true).2 = some 65536 ∧
    shouldBypassSingleFlightForRam1112Spec 0 true true 65536 4096 4096 = true ∧
    shouldBypassSingleFlightForRam1112Spec 0 true true 65536 4096 8192 = true ∧
    shouldBypassSingleFlightForRam1112Spec 0 true false 65536 4096 4096 = false ∧
    (ramPeekSelected1112 (mkPool pPure) 0 65552 18432 1 true).2 = none ∧
    (ramPeekSelected1112 (mkPool pPure) 0 65567 18432 1 true).2 = none ∧
    (ramPeekSelected1112 (mkPool pDec) 0 65664 18432 1 true).2 = none ∧
    (ramPeekSelected1112 (mkPool pPure) 0 65664 18432 1 false).2 = none ∧
    (ramPeekSelected1112 (mkPool pPure) 0 65664 18432 2 true).2 = none ∧
    shouldKeepDeferringRamBypass1112Spec true false = true ∧
    shouldKeepDeferringRamBypass1112Spec false false = false ∧
    shouldKeepDeferringRamBypass1112Spec true true = false := by
  decide

-- ============================================================================
-- 4. LowRustIR Emission & Universal Equivalence Proofs
-- ============================================================================

def irShouldBypassSingleFlightForRam1112Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .and (.eq (.var "existing_reuse") (.lit 0))
    (.and (.var "has_free_slot")
      (.and (.var "vmm_policy_ok")
        (.and (.lt (.lit 0) (.var "min_advantage_delta"))
          (.and (.lt (.lit 0) (.var "ram_reuse_len"))
            (.and (.le (.var "single_flight_pos") (.var "ram_reuse_len"))
              (.le (.var "min_advantage_delta")
                (.satSub (.var "ram_reuse_len") (.var "single_flight_pos"))))))))

def irShouldBypassSingleFlightForRam1112Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "should_bypass_single_flight_for_ram_1112_ir"
    doc := "SSOT #1112 (RamBypassSingleFlight1112.lean): bypass shorter cold single-flight wait when no non-RAM hit exists, a genuine Free slot is available, vmm_policy_ok holds (default-ON on VMM=OFF; opt-in on VMM=ON), min_advantage_delta > 0, and #1098+#1032-qualified RAM reuse_len >= single_flight_pos + min_advantage_delta (overflow-free)."
    params :=
      [ ("existing_reuse", .u64)
      , ("has_free_slot", .bool)
      , ("vmm_policy_ok", .bool)
      , ("ram_reuse_len", .u64)
      , ("single_flight_pos", .u64)
      , ("min_advantage_delta", .u64) ]
    body := .retBool irShouldBypassSingleFlightForRam1112Expr }

def irShouldKeepDeferringRamBypass1112Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .and (.var "leader_still_at_cursor_zero") (.not (.var "leader_cancelled"))

def irShouldKeepDeferringRamBypass1112Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "should_keep_deferring_ram_bypass_1112_ir"
    doc := "SSOT #1112 (RamBypassSingleFlight1112.lean): keep a RAM-bypass follower deferred strictly while the same-round head leader is still at cursor == 0 and uncancelled, releasing immediately once the head finishes monolithic prefill / advances cursor > 0 or cancels."
    params :=
      [ ("leader_still_at_cursor_zero", .bool)
      , ("leader_cancelled", .bool) ]
    body := .retBool irShouldKeepDeferringRamBypass1112Expr }

/-- Theorem 7 (`#1112` Universal `LowRustIR` Equivalence): `irShouldBypassSingleFlightForRam1112Expr`
    agrees identically with `shouldBypassSingleFlightForRam1112Spec` for ALL `Nat` inputs. -/
theorem ir_should_bypass_single_flight_for_ram_1112_exact
    (existingReuse : Nat) (hasFreeSlot vmmPolicyOk : Bool)
    (ramReuseLen singleFlightPos minAdvantageDelta : Nat) :
    let env : LeanSonic.Core.LowRustIR.Env :=
      { u64Val := fun s =>
          match s with
          | "existing_reuse" => existingReuse
          | "ram_reuse_len" => ramReuseLen
          | "single_flight_pos" => singleFlightPos
          | "min_advantage_delta" => minAdvantageDelta
          | _ => 0
        boolVal := fun s =>
          match s with
          | "has_free_slot" => hasFreeSlot
          | "vmm_policy_ok" => vmmPolicyOk
          | _ => false }
    LeanSonic.Core.LowRustIR.evalBool env irShouldBypassSingleFlightForRam1112Expr =
      shouldBypassSingleFlightForRam1112Spec
        existingReuse hasFreeSlot vmmPolicyOk ramReuseLen singleFlightPos minAdvantageDelta := by
  have h0 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 0 = 0 := by decide
  unfold irShouldBypassSingleFlightForRam1112Expr shouldBypassSingleFlightForRam1112Spec
  simp only [LeanSonic.Core.LowRustIR.evalBool, LeanSonic.Core.LowRustIR.evalU64, h0,
    Bool.and_assoc, gt_iff_lt, ge_iff_le]

/-- Theorem 8 (`#1112` Universal `LowRustIR` Equivalence for Deferral Guard). -/
theorem ir_should_keep_deferring_ram_bypass_1112_exact
    (leaderStillAtCursorZero leaderCancelled : Bool) :
    let env : LeanSonic.Core.LowRustIR.Env :=
      { u64Val := fun _ => 0
        boolVal := fun s =>
          match s with
          | "leader_still_at_cursor_zero" => leaderStillAtCursorZero
          | "leader_cancelled" => leaderCancelled
          | _ => false }
    LeanSonic.Core.LowRustIR.evalBool env irShouldKeepDeferringRamBypass1112Expr =
      shouldKeepDeferringRamBypass1112Spec leaderStillAtCursorZero leaderCancelled := by
  unfold irShouldKeepDeferringRamBypass1112Expr shouldKeepDeferringRamBypass1112Spec
  cases leaderStillAtCursorZero <;> cases leaderCancelled <;> rfl

def ramBypassSingleFlight1112Fns : List LeanSonic.Core.LowRustIR.FnDecl :=
  [ irShouldBypassSingleFlightForRam1112Fn
  , irShouldKeepDeferringRamBypass1112Fn ]

end LeanSonic.Proofs.RamBypassSingleFlight1112
