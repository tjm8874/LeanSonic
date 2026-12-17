/-
  LeanSonic — PromptParkPool Pre-Take `#1032` Guard & Non-Destructive Rejection (`#1098`)
  =======================================================================================
  Constructive Lean 4 proofs (`0 sorry`, `0 native_decide`, `0` custom axioms) for:
    1. Pure pre-take eligibility gate `shouldTakeParkedRamEntry1098Spec` & full composed spec
       `shouldTakeParkedRamFull1098Spec` combining provenance (`entryPurePrefill`), snapshot mode
       (`entryGdnExactFp32`), active mode (`currentGdnExactFp32`), loop match, and `#1032`
       `canReuseQwen4PrefixZeroUlp1032`.
    2. Rejection state invariance (`ram_pre_take_reject_preserves_state_1098`): when the selected
       RAM candidate is rejected for the current prompt (e.g. `K = 65,536`, `max_b = 18,432`,
       short suffix `16 < 32`), `entries` (exact order & elements), every entry's `lastUsed` LRU,
       `usedBytes`, `spareBytes`, `tick`, and `restores` remain IDENTICAL while `preTakeRejects`
       increments by `1`.
    3. End-to-end reject-then-revisit recovery (`ram_pre_take_reject_then_eligible_revisit_1098`):
       a parked `65,536`-token pure-prefill `ExactFp32` snapshot `P` survives a `P + 16` (`P + 31`)
       rejection intact and is subsequently popped & restored on `P + 128` (`P + 32`).
    4. Acceptance `#728` Pop-Before-Park capacity conservation (`ram_pre_take_accept_preserves_728_1098`):
       when accepted, popping `X` BEFORE parking `Y` under `max(x, y) ≤ B < x + y` frees `x`
       first so `Y` fits within `B` with `0` evictions.
    5. Fail-closed provenance & mode discipline (`ram_pre_take_rejects_unverified_provenance_1098`):
       decode-mixed, unknown-provenance, `RestingInt8`, or loop-mismatched entries are never
       salvaged.
    6. Universal `LowRustIR` equivalence for `should_take_parked_ram_entry_1098_ir`.
-/

import LeanSonic.Core.LowRustIR
import LeanSonic.Proofs.HadamardKvStickySlot.DiskEvictAndPrefixReuse

namespace LeanSonic.Proofs.RamPreTakeGuard1098

open LeanSonic.Core.LowRustIR
open LeanSonic.Proofs

-- ============================================================================
-- 1. Pure Specifications
-- ============================================================================

/-- Issue `#1098`: Pre-take gate evaluated BEFORE `PromptParkPool::swap_remove` — requires
    verified pure-prefill provenance, `ExactFp32` snapshot & runtime mode, matching loop passes,
    and `#1032` `0-ULP` boundary eligibility. -/
def shouldTakeParkedRamEntry1098Spec
    (entryPurePrefill entryGdnExactFp32 currentGdnExactFp32 loopMatches zeroUlp1032Ok : Bool) :
    Bool :=
  entryPurePrefill &&
  entryGdnExactFp32 &&
  currentGdnExactFp32 &&
  loopMatches &&
  zeroUlp1032Ok

/-- Issue `#1098`: Full composed pre-take eligibility combining provenance/mode/loop checks
    with `#1032` `canReuseQwen4PrefixZeroUlp1032`. -/
def shouldTakeParkedRamFull1098Spec
    (effPromptLen heldLen maxB : Nat)
    (entryPurePrefill entryGdnExactFp32 currentGdnExactFp32 loopMatches : Bool) : Bool :=
  shouldTakeParkedRamEntry1098Spec
    entryPurePrefill
    entryGdnExactFp32
    currentGdnExactFp32
    loopMatches
    (canReuseQwen4PrefixZeroUlp1032 effPromptLen heldLen maxB currentGdnExactFp32 (!entryPurePrefill))

-- ============================================================================
-- 2. PromptParkPool State Machine (`#1098` + `#728`)
-- ============================================================================

structure RamParkedEntry1098 where
  entryId : Nat
  tokenLen : Nat
  residentBytes : Nat
  lastUsed : Nat
  purePrefillVerified : Bool
  gdnExactFp32 : Bool
  loopPasses : Nat
  deriving Repr, DecidableEq

structure RamParkPoolState1098 where
  entries : List RamParkedEntry1098
  budgetBytes : Nat
  usedBytes : Nat
  spareBytes : Nat
  tick : Nat
  restores : Nat
  preTakeRejects : Nat
  evictions : Nat
  deriving Repr, DecidableEq

/-- Models `Vec::swap_remove` cleanly on a list index `idx < xs.length`. -/
def listSwapRemove1098 {α : Type} (xs : List α) (idx : Nat) : List α :=
  if idx < xs.length then
    let lastIdx := xs.length - 1
    if idx = lastIdx then
      xs.take lastIdx
    else
      match xs[lastIdx]? with
      | some lastElem => (xs.set idx lastElem).take lastIdx
      | none => xs
  else
    xs

/-- Single-candidate pre-take evaluation on `PromptParkPool` (`#1098`).
    - Accepted: pops entry (`swap_remove`), subtracts `residentBytes`, increments `restores`.
    - Rejected: leaves `entries`, `usedBytes`, `spareBytes`, `tick`, `restores` IDENTICAL
      and increments only `preTakeRejects`. -/
def ramPreTakeStep1098
    (s : RamParkPoolState1098) (selectedIdx effPromptLen maxB expectedLoopPasses : Nat)
    (currentGdnExactFp32 : Bool) : RamParkPoolState1098 × Option RamParkedEntry1098 :=
  match s.entries[selectedIdx]? with
  | none => (s, none)
  | some e =>
      let loopMatches := decide (e.loopPasses = expectedLoopPasses)
      if shouldTakeParkedRamFull1098Spec
          effPromptLen e.tokenLen maxB
          e.purePrefillVerified e.gdnExactFp32 currentGdnExactFp32 loopMatches then
        ( { s with
            entries := listSwapRemove1098 s.entries selectedIdx
            usedBytes := s.usedBytes - e.residentBytes
            restores := s.restores + 1 }
        , some e )
      else
        ( { s with preTakeRejects := s.preTakeRejects + 1 }
        , none )

/-- Parks an incoming evicted entry `y` into a `1`-entry-or-empty pool under `#728` budget check. -/
def ramParkAfterPop1098 (s : RamParkPoolState1098) (y : RamParkedEntry1098) :
    RamParkPoolState1098 × Bool :=
  if y.residentBytes = 0 || y.residentBytes > s.budgetBytes then
    (s, false)
  else if s.usedBytes + y.residentBytes ≤ s.budgetBytes then
    ( { s with
        entries := s.entries ++ [{ y with lastUsed := s.tick + 1 }]
        usedBytes := s.usedBytes + y.residentBytes
        tick := s.tick + 1 }
    , true )
  else
    ( { s with
        entries := [{ y with lastUsed := s.tick + 1 }]
        usedBytes := y.residentBytes
        tick := s.tick + 1
        evictions := s.evictions + s.entries.length }
    , true )

-- ============================================================================
-- 3. Constructive Mathematical Theorems
-- ============================================================================

/-- Theorem 1 (`#1098` Rejection State Invariance): Whenever the selected entry `e` fails the
    pre-take eligibility guard, `ramPreTakeStep1098` returns `none`, leaves `entries` (exact order
    and every entry's `lastUsed`), `usedBytes`, `spareBytes`, `tick`, `restores`, and `evictions`
    completely unchanged, and increments only `preTakeRejects`. -/
theorem ram_pre_take_reject_preserves_state_1098
    (s : RamParkPoolState1098) (selectedIdx effPromptLen maxB expectedLoopPasses : Nat)
    (currentGdnExactFp32 : Bool) (e : RamParkedEntry1098)
    (hLookup : s.entries[selectedIdx]? = some e)
    (hReject :
      shouldTakeParkedRamFull1098Spec
        effPromptLen e.tokenLen maxB
        e.purePrefillVerified e.gdnExactFp32 currentGdnExactFp32
        (decide (e.loopPasses = expectedLoopPasses)) = false) :
    let r := ramPreTakeStep1098 s selectedIdx effPromptLen maxB expectedLoopPasses currentGdnExactFp32
    r.2 = none ∧
    r.1.entries = s.entries ∧
    r.1.usedBytes = s.usedBytes ∧
    r.1.spareBytes = s.spareBytes ∧
    r.1.tick = s.tick ∧
    r.1.restores = s.restores ∧
    r.1.evictions = s.evictions ∧
    r.1.preTakeRejects = s.preTakeRejects + 1 := by
  simp [ramPreTakeStep1098, hLookup, hReject]

/-- Theorem 2 (`#1098` End-to-End Reject-Then-Revisit Recovery): On the exact `#1098` scenario
    (`K = 65,536`, `max_b = 18,432`, pure-prefill `ExactFp32` snapshot `P`), a short-suffix
    probe (`P + 16` or boundary `P + 31`) is rejected without mutating the pool, and a subsequent
    eligible branch (`P + 32` or `P + 128`) pops & restores `P` with `usedBytes = 0`, `restores = 1`,
    and `preTakeRejects = 1`. -/
theorem ram_pre_take_reject_then_eligible_revisit_1098
    (entryId xBytes budget spare tick : Nat)
    (hRes : xBytes ≤ budget) :
    let p : RamParkedEntry1098 :=
      { entryId := entryId, tokenLen := 65536, residentBytes := xBytes, lastUsed := tick
      , purePrefillVerified := true, gdnExactFp32 := true, loopPasses := 1 }
    let s0 : RamParkPoolState1098 :=
      { entries := [p], budgetBytes := budget, usedBytes := xBytes, spareBytes := spare
      , tick := tick, restores := 0, preTakeRejects := 0, evictions := 0 }
    let r16 := ramPreTakeStep1098 s0 0 (65536 + 16) 18432 1 true
    let r31 := ramPreTakeStep1098 s0 0 (65536 + 31) 18432 1 true
    let r128 := ramPreTakeStep1098 r16.1 0 (65536 + 128) 18432 1 true
    let r32 := ramPreTakeStep1098 r31.1 0 (65536 + 32) 18432 1 true
    r16.2 = none ∧ r16.1.entries = [p] ∧ r16.1.usedBytes = xBytes ∧ r16.1.usedBytes ≤ budget ∧
    r16.1.restores = 0 ∧ r16.1.preTakeRejects = 1 ∧
    r31.2 = none ∧ r31.1.entries = [p] ∧ r31.1.restores = 0 ∧
    r128.2 = some p ∧ r128.1.entries = [] ∧ r128.1.usedBytes = 0 ∧ r128.1.restores = 1 ∧
    r128.1.preTakeRejects = 1 ∧
    r32.2 = some p ∧ r32.1.entries = [] ∧ r32.1.restores = 1 := by
  have h16 : shouldTakeParkedRamFull1098Spec (65536 + 16) 65536 18432 true true true true = false := by
    decide
  have h31 : shouldTakeParkedRamFull1098Spec (65536 + 31) 65536 18432 true true true true = false := by
    decide
  have h128 : shouldTakeParkedRamFull1098Spec (65536 + 128) 65536 18432 true true true true = true := by
    decide
  have h32 : shouldTakeParkedRamFull1098Spec (65536 + 32) 65536 18432 true true true true = true := by
    decide
  simp [ramPreTakeStep1098, listSwapRemove1098, h16, h31, h128, h32, hRes]

/-- Theorem 3 (`#1098` + `#728` Acceptance Capacity Conservation): When an eligible candidate `x`
    is accepted under tight budget `max(xBytes, yBytes) ≤ budgetBytes < xBytes + yBytes`, popping
    `x` BEFORE parking `y` releases `xBytes` to `0`, allowing `y` to park with `usedBytes = yBytes ≤ budgetBytes`
    and `0` evictions. -/
theorem ram_pre_take_accept_preserves_728_1098
    (x y : RamParkedEntry1098) (budget spare tick effPromptLen maxB : Nat)
    (hYPos : 0 < y.residentBytes)
    (hYLe : y.residentBytes ≤ budget)
    (hOk :
      shouldTakeParkedRamFull1098Spec
        effPromptLen x.tokenLen maxB
        x.purePrefillVerified x.gdnExactFp32 true true = true) :
    let s0 : RamParkPoolState1098 :=
      { entries := [x], budgetBytes := budget, usedBytes := x.residentBytes, spareBytes := spare
      , tick := tick, restores := 0, preTakeRejects := 0, evictions := 0 }
    let rPop := ramPreTakeStep1098 s0 0 effPromptLen maxB x.loopPasses true
    let rPark := ramParkAfterPop1098 rPop.1 y
    rPop.2 = some x ∧
    rPop.1.entries = [] ∧
    rPop.1.usedBytes = 0 ∧
    rPop.1.restores = 1 ∧
    rPark.2 = true ∧
    rPark.1.usedBytes = y.residentBytes ∧
    rPark.1.usedBytes ≤ budget ∧
    rPark.1.evictions = 0 := by
  have hYNe : y.residentBytes ≠ 0 := by omega
  have hYNotGt : ¬ y.residentBytes > budget := by omega
  simp [ramPreTakeStep1098, ramParkAfterPop1098, listSwapRemove1098, hOk, hYNe, hYNotGt, hYLe]

/-- Theorem 4 (`#1098` Fail-Closed Provenance & Mode Discipline): Decode-mixed or unknown-provenance
    entries (`entryPurePrefill = false`), non-ExactFp32 snapshots (`entryGdnExactFp32 = false`),
    non-ExactFp32 runtime mode (`currentGdnExactFp32 = false`), or loop mismatches (`loopMatches = false`)
    are unconditionally rejected (`false`). -/
theorem ram_pre_take_rejects_unverified_provenance_1098
    (effPromptLen heldLen maxB : Nat)
    (entryPurePrefill entryGdnExactFp32 currentGdnExactFp32 loopMatches : Bool)
    (hBad :
      entryPurePrefill = false ∨
      entryGdnExactFp32 = false ∨
      currentGdnExactFp32 = false ∨
      loopMatches = false) :
    shouldTakeParkedRamFull1098Spec
      effPromptLen heldLen maxB
      entryPurePrefill entryGdnExactFp32 currentGdnExactFp32 loopMatches = false := by
  unfold shouldTakeParkedRamFull1098Spec shouldTakeParkedRamEntry1098Spec
  rcases hBad with h | h | h | h <;> simp [h]

-- ============================================================================
-- 4. LowRustIR Codegen + Universal Equivalence
-- ============================================================================

def irShouldTakeParkedRamEntry1098Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .and (.var "entry_pure_prefill")
    (.and (.var "entry_gdn_exact_fp32")
      (.and (.var "current_gdn_exact_fp32")
        (.and (.var "loop_matches") (.var "zero_ulp_1032_ok"))))

def irShouldTakeParkedRamEntry1098Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "should_take_parked_ram_entry_1098_ir"
    doc := "SSOT #1098 pre-take guard evaluated before PromptParkPool swap_remove (provenance + ExactFp32 + loop + #1032)."
    params :=
      [ ("entry_pure_prefill", .bool)
      , ("entry_gdn_exact_fp32", .bool)
      , ("current_gdn_exact_fp32", .bool)
      , ("loop_matches", .bool)
      , ("zero_ulp_1032_ok", .bool) ]
    body := .retBool irShouldTakeParkedRamEntry1098Expr }

def ramPreTakeGuard1098Fns : List LeanSonic.Core.LowRustIR.FnDecl :=
  [ irShouldTakeParkedRamEntry1098Fn ]

/-- Theorem 5 (`#1098` Universal LowRustIR Equivalence): Emitted Rust guard
    `should_take_parked_ram_entry_1098_ir` equals `shouldTakeParkedRamEntry1098Spec` identically
    for all boolean inputs. -/
theorem ir_should_take_parked_ram_entry_1098_exact
    (entryPurePrefill entryGdnExactFp32 currentGdnExactFp32 loopMatches zeroUlp1032Ok : Bool) :
    let env : LeanSonic.Core.LowRustIR.Env :=
      { u64Val := fun _ => 0
        boolVal := fun s =>
          match s with
          | "entry_pure_prefill" => entryPurePrefill
          | "entry_gdn_exact_fp32" => entryGdnExactFp32
          | "current_gdn_exact_fp32" => currentGdnExactFp32
          | "loop_matches" => loopMatches
          | "zero_ulp_1032_ok" => zeroUlp1032Ok
          | _ => false }
    LeanSonic.Core.LowRustIR.evalBool env irShouldTakeParkedRamEntry1098Expr =
      shouldTakeParkedRamEntry1098Spec
        entryPurePrefill entryGdnExactFp32 currentGdnExactFp32 loopMatches zeroUlp1032Ok := by
  unfold irShouldTakeParkedRamEntry1098Expr shouldTakeParkedRamEntry1098Spec
  cases entryPurePrefill <;> cases entryGdnExactFp32 <;>
    cases currentGdnExactFp32 <;> cases loopMatches <;> cases zeroUlp1032Ok <;> rfl

end LeanSonic.Proofs.RamPreTakeGuard1098
