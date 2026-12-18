/-
  LeanSonic — PromptParkPool Exact-ID Shorter-History Fallback (`#1132`)
  ======================================================================
  Constructive Lean 4 proofs (`0 sorry`, `0 native_decide`, `0` custom axioms) for:
    1. Pure fallback trigger predicate `shouldFallbackShorterRamExact1132Spec`:
       authorizes scanning shorter exact-ID parked snapshots ONLY when the longest exact-ID
       candidate is verified pure-prefill, `ExactFp32` (both snapshot and active runtime),
       matches `loop_passes`, and was rejected SOLELY by `#1032` tail-length eligibility.
    2. Shared pure selector `selectRamExactFallback1132` used 1-to-1 by BOTH `peek` and `take`:
       - Fast path: returns longest exact match immediately with `0` secondary scan.
       - Fallback path: independently evaluates `#1032` + `#1098` on shorter exact-ID candidates
         and picks the longest eligible one (first-seen tie-breaking).
       - All-rejected / non-tail-rejected path: returns `none` with zero pool mutation.
    3. Theorems:
       - `ram_exact_fallback_exclusive_with_take_1132`: take and fallback predicates are mutually
         exclusive and fallback strictly requires pure `ExactFp32` + matching loop + `!zeroUlp1032`.
       - `ram_exact_fallback_peek_eq_take_1132`: 1-to-1 `peek == take` equivalence.
       - `ram_exact_fallback_primary_scenario_1132`: on `P = 65,536`, `S = 45,056`, `max_b = 18,432`,
         `T = P + 16`, pops ONLY `S` (`restores = 1`, `fallbackRescues = 1`, `candidateRejects = 1`,
         `preTakeRejects = 0`), leaves `P` intact with exact `lastUsed` LRU, and `P + 128` then
         pops `P` directly (`restores = 2`, `entries = []`, `usedBytes = 0`).
       - `ram_exact_fallback_all_rejected_preserves_pool_1132`: when all exact candidates are
         rejected (including `P = 65,536`, `S = 47,104`, `T = P + 16`), pool `entries`, `lastUsed`,
         `usedBytes`, `spareBytes`, `tick`, `restores`, `evictions`, `fallbackRescues` are
         completely unchanged while `preTakeRejects` and `candidateRejects` advance.
       - `ram_exact_fallback_no_salvage_non_tail_reject_1132`: decode-mixed or non-ExactFp32
         longest candidate NEVER triggers shorter-history fallback.
       - `ram_exact_fallback_preserves_728_1132`: popping `S` releases `s.residentBytes` BEFORE
         parking an evicted slot `y`, preserving `#728` capacity conservation and keeping `P` alive.
       - `ir_should_fallback_shorter_ram_exact_1132_exact`: universal `LowRustIR` equivalence for
         `should_fallback_shorter_ram_exact_1132_ir`.
-/

import LeanSonic.Core.LowRustIR
import LeanSonic.Proofs.HadamardKvStickySlot.DiskEvictAndPrefixReuse
import LeanSonic.Proofs.HadamardKvStickySlot.RamPreTakeGuard1098

namespace LeanSonic.Proofs.RamExactFallback1132

open LeanSonic.Core.LowRustIR
open LeanSonic.Proofs
open LeanSonic.Proofs.RamPreTakeGuard1098

-- ============================================================================
-- 1. Pure Trigger Predicate
-- ============================================================================

/-- Issue `#1132`: Authorizes exact-ID shorter-history fallback ONLY when the longest exact-ID
    candidate is verified pure-prefill, `ExactFp32` (both entry and active runtime), matches
    `loop_passes`, and failed SOLELY because `#1032` tail length was ineligible. -/
def shouldFallbackShorterRamExact1132Spec
    (entryPurePrefill entryGdnExactFp32 currentGdnExactFp32 loopMatches zeroUlp1032Ok : Bool) :
    Bool :=
  entryPurePrefill &&
  entryGdnExactFp32 &&
  currentGdnExactFp32 &&
  loopMatches &&
  !zeroUlp1032Ok

-- ============================================================================
-- 2. Shared Pure Selector & Pool State Machine (`peek == take`, `#1132` + `#728`)
-- ============================================================================

structure RamExactCand1132 where
  entryId : Nat
  tokenLen : Nat
  residentBytes : Nat
  lastUsed : Nat
  exactPrefixMatch : Bool
  purePrefillVerified : Bool
  gdnExactFp32 : Bool
  loopPasses : Nat
  deriving Repr, DecidableEq

structure RamPoolState1132 where
  entries : List RamExactCand1132
  budgetBytes : Nat
  usedBytes : Nat
  spareBytes : Nat
  tick : Nat
  restores : Nat
  preTakeRejects : Nat
  candidateRejects : Nat
  fallbackRescues : Nat
  evictions : Nat
  deriving Repr, DecidableEq

structure RamSelectOutcome1132 where
  selectedIdx : Option Nat
  usedShorterFallback : Bool
  candidateRejects : Nat
  requestMiss : Bool
  deriving Repr, DecidableEq

/-- Finds the longest exact-ID strict-prefix candidate index (first-seen tie-breaking),
    matching `PromptParkPool::select_longest_prefix_respelled_matching` exact pass. -/
def findLongestExactAux1132
    (promptLen expectedLoopPasses : Nat) :
    Nat → List RamExactCand1132 → Option (Nat × Nat) → Option (Nat × Nat)
  | _, [], best => best
  | idx, e :: rest, best =>
      let matches_ :=
        e.exactPrefixMatch &&
        decide (e.loopPasses = expectedLoopPasses) &&
        decide (0 < e.tokenLen) &&
        decide (e.tokenLen < promptLen)
      let nextBest :=
        if matches_ then
          match best with
          | none => some (idx, e.tokenLen)
          | some (_, bestLen) => if e.tokenLen > bestLen then some (idx, e.tokenLen) else best
        else
          best
      findLongestExactAux1132 promptLen expectedLoopPasses (idx + 1) rest nextBest

def findLongestExactIdx1132
    (entries : List RamExactCand1132) (promptLen expectedLoopPasses : Nat) : Option Nat :=
  (findLongestExactAux1132 promptLen expectedLoopPasses 0 entries none).map Prod.fst

/-- Secondary scan over shorter exact-ID candidates (`idx ≠ skipIdx`), evaluating `#1032` + `#1098`
    independently on each candidate and counting rejected shorter exact candidates. -/
def findLongestEligibleFallbackAux1132
    (skipIdx promptLen maxB expectedLoopPasses : Nat) (currentGdnExactFp32 : Bool) :
    Nat → List RamExactCand1132 → Option (Nat × Nat) → Nat → (Option (Nat × Nat) × Nat)
  | _, [], best, rej => (best, rej)
  | idx, e :: rest, best, rej =>
      let matches_ :=
        decide (idx ≠ skipIdx) &&
        e.exactPrefixMatch &&
        decide (e.loopPasses = expectedLoopPasses) &&
        decide (0 < e.tokenLen) &&
        decide (e.tokenLen < promptLen)
      if matches_ then
        let ok :=
          shouldTakeParkedRamFull1098Spec
            promptLen e.tokenLen maxB
            e.purePrefillVerified e.gdnExactFp32 currentGdnExactFp32 true
        if ok then
          let nextBest :=
            match best with
            | none => some (idx, e.tokenLen)
            | some (_, bestLen) => if e.tokenLen > bestLen then some (idx, e.tokenLen) else best
          findLongestEligibleFallbackAux1132
            skipIdx promptLen maxB expectedLoopPasses currentGdnExactFp32
            (idx + 1) rest nextBest rej
        else
          findLongestEligibleFallbackAux1132
            skipIdx promptLen maxB expectedLoopPasses currentGdnExactFp32
            (idx + 1) rest best (rej + 1)
      else
        findLongestEligibleFallbackAux1132
          skipIdx promptLen maxB expectedLoopPasses currentGdnExactFp32
          (idx + 1) rest best rej

/-- Pure selector shared 1-to-1 by BOTH `peek` and `take` (`#1132`). -/
def selectRamExactFallback1132
    (entries : List RamExactCand1132)
    (promptLen maxB expectedLoopPasses : Nat)
    (currentGdnExactFp32 : Bool) : RamSelectOutcome1132 :=
  match findLongestExactIdx1132 entries promptLen expectedLoopPasses with
  | none =>
      { selectedIdx := none, usedShorterFallback := false, candidateRejects := 0, requestMiss := false }
  | some longestIdx =>
      match entries[longestIdx]? with
      | none =>
          { selectedIdx := none, usedShorterFallback := false, candidateRejects := 0, requestMiss := false }
      | some e =>
          let loopMatches := decide (e.loopPasses = expectedLoopPasses)
          let zeroUlp :=
            canReuseQwen4PrefixZeroUlp1032
              promptLen e.tokenLen maxB currentGdnExactFp32 (!e.purePrefillVerified)
          if shouldTakeParkedRamEntry1098Spec
              e.purePrefillVerified e.gdnExactFp32 currentGdnExactFp32 loopMatches zeroUlp then
            { selectedIdx := some longestIdx
            , usedShorterFallback := false
            , candidateRejects := 0
            , requestMiss := false }
          else if shouldFallbackShorterRamExact1132Spec
              e.purePrefillVerified e.gdnExactFp32 currentGdnExactFp32 loopMatches zeroUlp then
            let (fbBest, fbRej) :=
              findLongestEligibleFallbackAux1132
                longestIdx promptLen maxB expectedLoopPasses currentGdnExactFp32
                0 entries none 0
            match fbBest with
            | some (fbIdx, _) =>
                { selectedIdx := some fbIdx
                , usedShorterFallback := true
                , candidateRejects := 1 + fbRej
                , requestMiss := false }
            | none =>
                { selectedIdx := none
                , usedShorterFallback := false
                , candidateRejects := 1 + fbRej
                , requestMiss := true }
          else
            { selectedIdx := none
            , usedShorterFallback := false
            , candidateRejects := 1
            , requestMiss := true }

/-- Read-only peek (`#1112` + `#1132`) backed by `selectRamExactFallback1132`. -/
def peekRamExactFallback1132
    (s : RamPoolState1132) (promptLen maxB expectedLoopPasses : Nat)
    (currentGdnExactFp32 : Bool) : Option Nat :=
  let out := selectRamExactFallback1132 s.entries promptLen maxB expectedLoopPasses currentGdnExactFp32
  match out.selectedIdx with
  | none => none
  | some idx => (s.entries[idx]?).map (·.tokenLen)

/-- Destructive ownership take (`#728` + `#1098` + `#1132`) backed by `selectRamExactFallback1132`. -/
def takeRamExactFallback1132
    (s : RamPoolState1132) (promptLen maxB expectedLoopPasses : Nat)
    (currentGdnExactFp32 : Bool) : RamPoolState1132 × Option RamExactCand1132 :=
  let out := selectRamExactFallback1132 s.entries promptLen maxB expectedLoopPasses currentGdnExactFp32
  match out.selectedIdx with
  | none =>
      ( { s with
          preTakeRejects := s.preTakeRejects + (if out.requestMiss then 1 else 0)
          candidateRejects := s.candidateRejects + out.candidateRejects }
      , none )
  | some idx =>
      match s.entries[idx]? with
      | none => (s, none)
      | some e =>
          ( { s with
              entries := listSwapRemove1098 s.entries idx
              usedBytes := s.usedBytes - e.residentBytes
              restores := s.restores + 1
              candidateRejects := s.candidateRejects + out.candidateRejects
              fallbackRescues := s.fallbackRescues + (if out.usedShorterFallback then 1 else 0) }
          , some e )

/-- Parks an incoming evicted entry `y` after pop (`#728`). -/
def ramParkAfterPop1132 (s : RamPoolState1132) (y : RamExactCand1132) : RamPoolState1132 × Bool :=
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

/-- Theorem 1 (`#1132` Mutual Exclusion & Strict Scope):
    `shouldTakeParkedRamEntry1098Spec` and `shouldFallbackShorterRamExact1132Spec` can never
    both be `true`, and `shouldFallbackShorterRamExact1132Spec = true` forces pure prefill,
    `ExactFp32` entry & runtime, matching loop, and `!zeroUlp1032Ok`. -/
theorem ram_exact_fallback_exclusive_with_take_1132
    (entryPure entryFp32 curFp32 loopOk zeroUlp : Bool) :
    ¬ (shouldTakeParkedRamEntry1098Spec entryPure entryFp32 curFp32 loopOk zeroUlp = true ∧
       shouldFallbackShorterRamExact1132Spec entryPure entryFp32 curFp32 loopOk zeroUlp = true) ∧
    (shouldFallbackShorterRamExact1132Spec entryPure entryFp32 curFp32 loopOk zeroUlp = true ↔
       entryPure = true ∧ entryFp32 = true ∧ curFp32 = true ∧ loopOk = true ∧ zeroUlp = false) := by
  unfold shouldTakeParkedRamEntry1098Spec shouldFallbackShorterRamExact1132Spec
  cases entryPure <;> cases entryFp32 <;> cases curFp32 <;> cases loopOk <;> cases zeroUlp <;> decide

/-- Theorem 2 (`#1132` 1-to-1 `peek == take` Equivalence):
    Under identical pool state, `peekRamExactFallback1132` returns the exact token length
    of the entry popped by `takeRamExactFallback1132` (and `none` iff `take` returns `none`). -/
theorem ram_exact_fallback_peek_eq_take_1132
    (s : RamPoolState1132) (promptLen maxB expectedLoopPasses : Nat)
    (currentGdnExactFp32 : Bool) :
    peekRamExactFallback1132 s promptLen maxB expectedLoopPasses currentGdnExactFp32 =
      ((takeRamExactFallback1132 s promptLen maxB expectedLoopPasses currentGdnExactFp32).2).map
        (·.tokenLen) := by
  unfold peekRamExactFallback1132 takeRamExactFallback1132
  cases h : selectRamExactFallback1132 s.entries promptLen maxB expectedLoopPasses currentGdnExactFp32 with
  | mk sel fb rej miss =>
      cases sel with
      | none => rfl
      | some idx =>
          cases hs : s.entries[idx]? with
          | none => simp [hs]
          | some e => simp [hs]

/-- Theorem 3 (`#1132` Primary 2-Entry Scenario: `P = 65,536`, `S = 45,056`, `T = P + 16`, then `P + 128`):
    - On `T = P + 16` (`max_b = 18,432`), `P` is rejected solely by `#1032` (`tail = 16 < 32`),
      while `S = 45,056` is eligible (`65,552 % 18,432 = 10,256 ≥ 32`, `20,496 % 18,432 = 2,064 ≥ 32`).
    - `takeRamExactFallback1132` pops ONLY `S` (`restores = 1`, `fallbackRescues = 1`,
      `candidateRejects = 1`, `preTakeRejects = 0`), leaving `[P]` intact with `P`'s exact
      `lastUsed` LRU and `usedBytes = pBytes`.
    - Subsequent `P + 128` hits `P` directly (`restores = 2`, `fallbackRescues = 1`,
      `entries = []`, `usedBytes = 0`). -/
theorem ram_exact_fallback_primary_scenario_1132
    (pBytes sBytes budget spare tick : Nat)
    (hBudget : pBytes + sBytes ≤ budget) :
    let p : RamExactCand1132 :=
      { entryId := 1, tokenLen := 65536, residentBytes := pBytes, lastUsed := tick
      , exactPrefixMatch := true, purePrefillVerified := true, gdnExactFp32 := true, loopPasses := 1 }
    let sEnt : RamExactCand1132 :=
      { entryId := 2, tokenLen := 45056, residentBytes := sBytes, lastUsed := tick + 1
      , exactPrefixMatch := true, purePrefillVerified := true, gdnExactFp32 := true, loopPasses := 1 }
    let st0 : RamPoolState1132 :=
      { entries := [p, sEnt], budgetBytes := budget, usedBytes := pBytes + sBytes, spareBytes := spare
      , tick := tick + 1, restores := 0, preTakeRejects := 0, candidateRejects := 0
      , fallbackRescues := 0, evictions := 0 }
    let peekT := peekRamExactFallback1132 st0 (65536 + 16) 18432 1 true
    let rT := takeRamExactFallback1132 st0 (65536 + 16) 18432 1 true
    let rP128 := takeRamExactFallback1132 rT.1 (65536 + 128) 18432 1 true
    peekT = some 45056 ∧
    rT.2 = some sEnt ∧
    rT.1.entries = [p] ∧
    rT.1.usedBytes = pBytes ∧
    rT.1.usedBytes ≤ budget ∧
    rT.1.tick = tick + 1 ∧
    rT.1.restores = 1 ∧
    rT.1.preTakeRejects = 0 ∧
    rT.1.candidateRejects = 1 ∧
    rT.1.fallbackRescues = 1 ∧
    rP128.2 = some p ∧
    rP128.1.entries = [] ∧
    rP128.1.usedBytes = 0 ∧
    rP128.1.restores = 2 ∧
    rP128.1.fallbackRescues = 1 := by
  have hP16 : canReuseQwen4PrefixZeroUlp1032 (65536 + 16) 65536 18432 true false = false := by decide
  have hS16 : canReuseQwen4PrefixZeroUlp1032 (65536 + 16) 45056 18432 true false = true := by decide
  have hP128 : canReuseQwen4PrefixZeroUlp1032 (65536 + 128) 65536 18432 true false = true := by decide
  have hPSub : pBytes + sBytes - sBytes = pBytes := by omega
  have hPLe : pBytes ≤ budget := by omega
  simp [peekRamExactFallback1132, takeRamExactFallback1132, selectRamExactFallback1132,
    findLongestExactIdx1132, findLongestExactAux1132, findLongestEligibleFallbackAux1132,
    shouldTakeParkedRamFull1098Spec, shouldTakeParkedRamEntry1098Spec,
    shouldFallbackShorterRamExact1132Spec, listSwapRemove1098,
    hP16, hS16, hP128, hPSub, hPLe]

/-- Theorem 4 (`#1132` All-Rejected Control: `P = 65,536`, `S = 47,104`, `T = P + 16`):
    Both `P` (`tail = 16 < 32`) and `S = 47,104` (`(65,552 - 47,104) % 18,432 = 16 < 32`) fail `#1032`.
    Returns `none`, leaves `[p, sEnt]` (exact order and every `lastUsed`), `usedBytes`, `spareBytes`,
    `tick`, `restores`, `evictions`, `fallbackRescues` IDENTICAL, and records `candidateRejects = 2`,
    `preTakeRejects = 1`. -/
theorem ram_exact_fallback_all_rejected_preserves_pool_1132
    (pBytes sBytes budget spare tick : Nat) :
    let p : RamExactCand1132 :=
      { entryId := 1, tokenLen := 65536, residentBytes := pBytes, lastUsed := tick
      , exactPrefixMatch := true, purePrefillVerified := true, gdnExactFp32 := true, loopPasses := 1 }
    let sBad : RamExactCand1132 :=
      { entryId := 2, tokenLen := 47104, residentBytes := sBytes, lastUsed := tick + 1
      , exactPrefixMatch := true, purePrefillVerified := true, gdnExactFp32 := true, loopPasses := 1 }
    let st0 : RamPoolState1132 :=
      { entries := [p, sBad], budgetBytes := budget, usedBytes := pBytes + sBytes, spareBytes := spare
      , tick := tick + 1, restores := 0, preTakeRejects := 0, candidateRejects := 0
      , fallbackRescues := 0, evictions := 0 }
    let r := takeRamExactFallback1132 st0 (65536 + 16) 18432 1 true
    r.2 = none ∧
    r.1.entries = [p, sBad] ∧
    r.1.usedBytes = pBytes + sBytes ∧
    r.1.spareBytes = spare ∧
    r.1.tick = tick + 1 ∧
    r.1.restores = 0 ∧
    r.1.evictions = 0 ∧
    r.1.fallbackRescues = 0 ∧
    r.1.candidateRejects = 2 ∧
    r.1.preTakeRejects = 1 := by
  have hP16 : canReuseQwen4PrefixZeroUlp1032 (65536 + 16) 65536 18432 true false = false := by decide
  have hSBad16 : canReuseQwen4PrefixZeroUlp1032 (65536 + 16) 47104 18432 true false = false := by decide
  simp [takeRamExactFallback1132, selectRamExactFallback1132,
    findLongestExactIdx1132, findLongestExactAux1132, findLongestEligibleFallbackAux1132,
    shouldTakeParkedRamFull1098Spec, shouldTakeParkedRamEntry1098Spec,
    shouldFallbackShorterRamExact1132Spec, hP16, hSBad16]

/-- Theorem 5 (`#1132` Fail-Closed Non-Tail Rejection):
    If the longest exact match `P` is rejected due to decode-mixed provenance
    (`purePrefillVerified = false`) or non-ExactFp32 (`gdnExactFp32 = false`), shorter-history
    fallback is NOT triggered even if a shorter eligible `S = 45,056` is present. -/
theorem ram_exact_fallback_no_salvage_non_tail_reject_1132
    (pBytes sBytes budget spare tick : Nat) (pPure pFp32 : Bool)
    (hBad : pPure = false ∨ pFp32 = false) :
    let pBad : RamExactCand1132 :=
      { entryId := 1, tokenLen := 65536, residentBytes := pBytes, lastUsed := tick
      , exactPrefixMatch := true, purePrefillVerified := pPure, gdnExactFp32 := pFp32, loopPasses := 1 }
    let sOk : RamExactCand1132 :=
      { entryId := 2, tokenLen := 45056, residentBytes := sBytes, lastUsed := tick + 1
      , exactPrefixMatch := true, purePrefillVerified := true, gdnExactFp32 := true, loopPasses := 1 }
    let st0 : RamPoolState1132 :=
      { entries := [pBad, sOk], budgetBytes := budget, usedBytes := pBytes + sBytes, spareBytes := spare
      , tick := tick + 1, restores := 0, preTakeRejects := 0, candidateRejects := 0
      , fallbackRescues := 0, evictions := 0 }
    let r := takeRamExactFallback1132 st0 (65536 + 16) 18432 1 true
    r.2 = none ∧
    r.1.entries = [pBad, sOk] ∧
    r.1.fallbackRescues = 0 ∧
    r.1.preTakeRejects = 1 ∧
    r.1.candidateRejects = 1 := by
  rcases hBad with h | h <;>
    simp [h, takeRamExactFallback1132, selectRamExactFallback1132,
      findLongestExactIdx1132, findLongestExactAux1132,
      shouldTakeParkedRamEntry1098Spec, shouldFallbackShorterRamExact1132Spec]

/-- Theorem 6 (`#1132` + `#728` Pop-Before-Park Budget Conservation):
    When fallback pops `S` (keeping `P` intact), `usedBytes` drops from `pBytes + sBytes` to
    `pBytes` BEFORE parking evicted slot `y`. Under `pBytes + yBytes ≤ budget`, `y` parks with
    `0` evictions and `P` remains intact in the pool. -/
theorem ram_exact_fallback_preserves_728_1132
    (pBytes sBytes yBytes budget spare tick : Nat)
    (hYPos : 0 < yBytes)
    (hFit : pBytes + yBytes ≤ budget) :
    let p : RamExactCand1132 :=
      { entryId := 1, tokenLen := 65536, residentBytes := pBytes, lastUsed := tick
      , exactPrefixMatch := true, purePrefillVerified := true, gdnExactFp32 := true, loopPasses := 1 }
    let sEnt : RamExactCand1132 :=
      { entryId := 2, tokenLen := 45056, residentBytes := sBytes, lastUsed := tick + 1
      , exactPrefixMatch := true, purePrefillVerified := true, gdnExactFp32 := true, loopPasses := 1 }
    let y : RamExactCand1132 :=
      { entryId := 3, tokenLen := 512, residentBytes := yBytes, lastUsed := 0
      , exactPrefixMatch := false, purePrefillVerified := true, gdnExactFp32 := true, loopPasses := 1 }
    let st0 : RamPoolState1132 :=
      { entries := [p, sEnt], budgetBytes := budget, usedBytes := pBytes + sBytes, spareBytes := spare
      , tick := tick + 1, restores := 0, preTakeRejects := 0, candidateRejects := 0
      , fallbackRescues := 0, evictions := 0 }
    let rPop := takeRamExactFallback1132 st0 (65536 + 16) 18432 1 true
    let rPark := ramParkAfterPop1132 rPop.1 y
    rPop.2 = some sEnt ∧
    rPop.1.usedBytes = pBytes ∧
    rPark.2 = true ∧
    rPark.1.usedBytes = pBytes + yBytes ∧
    rPark.1.usedBytes ≤ budget ∧
    rPark.1.evictions = 0 ∧
    rPark.1.entries = [p, { y with lastUsed := tick + 2 }] := by
  have hP16 : canReuseQwen4PrefixZeroUlp1032 (65536 + 16) 65536 18432 true false = false := by decide
  have hS16 : canReuseQwen4PrefixZeroUlp1032 (65536 + 16) 45056 18432 true false = true := by decide
  have hPSub : pBytes + sBytes - sBytes = pBytes := by omega
  have hYNe : yBytes ≠ 0 := by omega
  have hYNotGt : ¬ yBytes > budget := by omega
  simp [takeRamExactFallback1132, selectRamExactFallback1132,
    findLongestExactIdx1132, findLongestExactAux1132, findLongestEligibleFallbackAux1132,
    shouldTakeParkedRamFull1098Spec, shouldTakeParkedRamEntry1098Spec,
    shouldFallbackShorterRamExact1132Spec, listSwapRemove1098, ramParkAfterPop1132,
    hP16, hS16, hPSub, hYNe, hYNotGt, hFit]

-- ============================================================================
-- 4. LowRustIR Codegen + Universal Equivalence
-- ============================================================================

def irShouldFallbackShorterRamExact1132Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .and (.var "entry_pure_prefill")
    (.and (.var "entry_gdn_exact_fp32")
      (.and (.var "current_gdn_exact_fp32")
        (.and (.var "loop_matches") (.not (.var "zero_ulp_1032_ok")))))

def irShouldFallbackShorterRamExact1132Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "should_fallback_shorter_ram_exact_1132_ir"
    doc := "SSOT #1132 exact-ID shorter-history fallback trigger: true iff longest exact RAM entry is pure ExactFp32 with matching loop and rejected solely by #1032 tail length."
    params :=
      [ ("entry_pure_prefill", .bool)
      , ("entry_gdn_exact_fp32", .bool)
      , ("current_gdn_exact_fp32", .bool)
      , ("loop_matches", .bool)
      , ("zero_ulp_1032_ok", .bool) ]
    body := .retBool irShouldFallbackShorterRamExact1132Expr }

def ramExactFallback1132Fns : List LeanSonic.Core.LowRustIR.FnDecl :=
  [ irShouldFallbackShorterRamExact1132Fn ]

/-- Theorem 7 (`#1132` Universal LowRustIR Equivalence): Emitted Rust guard
    `should_fallback_shorter_ram_exact_1132_ir` equals `shouldFallbackShorterRamExact1132Spec`
    identically for all boolean inputs. -/
theorem ir_should_fallback_shorter_ram_exact_1132_exact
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
    LeanSonic.Core.LowRustIR.evalBool env irShouldFallbackShorterRamExact1132Expr =
      shouldFallbackShorterRamExact1132Spec
        entryPurePrefill entryGdnExactFp32 currentGdnExactFp32 loopMatches zeroUlp1032Ok := by
  unfold irShouldFallbackShorterRamExact1132Expr shouldFallbackShorterRamExact1132Spec
  cases entryPurePrefill <;> cases entryGdnExactFp32 <;>
    cases currentGdnExactFp32 <;> cases loopMatches <;> cases zeroUlp1032Ok <;> rfl

end LeanSonic.Proofs.RamExactFallback1132
