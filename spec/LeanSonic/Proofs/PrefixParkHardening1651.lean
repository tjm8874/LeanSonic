/-
  Issue `#1651`: Muse-Glimmer & NemoChonk Host-RAM Park Hardening (`Strata#12277`, `#12260`)
  ===========================================================================================
  Clean-room Lean 4 SSOT & LowRustIR formalization (`0 sorry`, `0` custom axioms):

  1. Opening-Only Divergence Predicate (`park_on_opening_divergence_1651_ir`):
     Detects when an incoming request shares only an opening prefix (e.g., system prompt)
     with a much longer live conversation so the live GPU session is parked to Host RAM
     before GPU slot-0 mutation instead of being silently overwritten.
  2. Combined Pop+Park Host-RAM Budget Gate (`park_with_pinned_budget_fits_1651_ir` &
     `park_pinned_headroom_1651_ir`):
     Prevents `2x-3x` Host-RAM spikes when a popped restore snapshot, outgoing GPU snapshot,
     and remaining parked pool entries coexist in memory. Enforces overflow-free:
       `pool_used_bytes + pinned_restore_bytes + incoming_snap_bytes <= budget_bytes`
     strictly BEFORE allocating the outgoing snapshot.
-/

import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.PrefixParkHardening1651

open LeanSonic.Core.LowRustIR

/-- SSOT divergence cap (tokens): tail divergence exceeding `min(reused, 4096)` triggers parking. -/
abbrev parkOpeningDivergenceCap1651 : Nat := 4096

/-- Pure specification of opening-only divergence detection (`Strata#12277`). -/
def parkOnOpeningDivergence1651 (liveLen reused minParkTokens divergenceCap : Nat) : Bool :=
  decide (minParkTokens ≤ liveLen) &&
  decide (reused < liveLen) &&
  decide (min reused divergenceCap < liveLen - reused)

/-- Pure specification of combined pop+park Host-RAM budget feasibility (`Strata#12260`).
    Written as `0 < incoming ∧ pinned ≤ budget ∧ incoming ≤ budget - pinned` so `u64`
    evaluation is strictly overflow-free across the entire `u64` range. -/
def parkWithPinnedBudgetFits1651 (budgetBytes pinnedRestoreBytes incomingSnapBytes : Nat) : Bool :=
  decide (0 < incomingSnapBytes) &&
  decide (pinnedRestoreBytes ≤ budgetBytes) &&
  decide (incomingSnapBytes ≤ budgetBytes - pinnedRestoreBytes)

/-- Pure specification of maximum retained pool bytes during a pop+park swap. -/
def parkPinnedHeadroom1651 (budgetBytes pinnedRestoreBytes incomingSnapBytes : Nat) : Nat :=
  (budgetBytes - pinnedRestoreBytes) - incomingSnapBytes

def irParkOnOpeningDivergence1651Expr : BoolExpr :=
  .and (.le (.var "min_park_tokens") (.var "live_len"))
    (.and (.lt (.var "reused") (.var "live_len"))
      (.lt (.min (.var "reused") (.var "divergence_cap"))
        (.satSub (.var "live_len") (.var "reused"))))

def irParkOnOpeningDivergence1651Fn : FnDecl :=
  { name := "park_on_opening_divergence_1651_ir"
    doc := "SSOT #1651: true iff live conversation diverges beyond an opening-only shared prefix and should be parked before slot-0 mutation."
    params :=
      [ ("live_len", .u64)
      , ("reused", .u64)
      , ("min_park_tokens", .u64)
      , ("divergence_cap", .u64) ]
    body := .retBool irParkOnOpeningDivergence1651Expr }

def irParkWithPinnedBudgetFits1651Expr : BoolExpr :=
  .and (.lt (.lit 0) (.var "incoming_snap_bytes"))
    (.and (.le (.var "pinned_restore_bytes") (.var "budget_bytes"))
      (.le (.var "incoming_snap_bytes")
        (.satSub (.var "budget_bytes") (.var "pinned_restore_bytes"))))

def irParkWithPinnedBudgetFits1651Fn : FnDecl :=
  { name := "park_with_pinned_budget_fits_1651_ir"
    doc := "SSOT #1651: overflow-free check that incoming_snap_bytes > 0 and pinned_restore_bytes + incoming_snap_bytes <= budget_bytes."
    params :=
      [ ("budget_bytes", .u64)
      , ("pinned_restore_bytes", .u64)
      , ("incoming_snap_bytes", .u64) ]
    body := .retBool irParkWithPinnedBudgetFits1651Expr }

def irParkPinnedHeadroom1651Expr : U64Expr :=
  .satSub (.satSub (.var "budget_bytes") (.var "pinned_restore_bytes")) (.var "incoming_snap_bytes")

def irParkPinnedHeadroom1651Fn : FnDecl :=
  { name := "park_pinned_headroom_1651_ir"
    doc := "SSOT #1651: maximum retained pool_used_bytes so pool_used_bytes + pinned_restore_bytes + incoming_snap_bytes <= budget_bytes."
    params :=
      [ ("budget_bytes", .u64)
      , ("pinned_restore_bytes", .u64)
      , ("incoming_snap_bytes", .u64) ]
    body := .retU64 irParkPinnedHeadroom1651Expr }

def prefixParkHardening1651Fns : List FnDecl :=
  [ irParkOnOpeningDivergence1651Fn
  , irParkWithPinnedBudgetFits1651Fn
  , irParkPinnedHeadroom1651Fn ]

-- ============================================================================
-- Formal Theorems (`0 sorry`, `0` custom axioms)
-- ============================================================================

/-- Normal same-session turn continuation (`reused = liveLen`) never triggers redundant parking. -/
theorem opening_divergence_false_on_normal_continuation
    (liveLen minParkTokens divergenceCap : Nat) :
    parkOnOpeningDivergence1651 liveLen liveLen minParkTokens divergenceCap = false := by
  unfold parkOnOpeningDivergence1651
  simp

/-- Minor tail edits (`liveLen <= reused + min(reused, divergenceCap)`) do not trigger parking. -/
theorem opening_divergence_false_on_minor_edit_tail
    (liveLen reused minParkTokens divergenceCap : Nat)
    (hMinor : liveLen ≤ reused + min reused divergenceCap) :
    parkOnOpeningDivergence1651 liveLen reused minParkTokens divergenceCap = false := by
  unfold parkOnOpeningDivergence1651
  have hNotLt : ¬ (min reused divergenceCap < liveLen - reused) := by omega
  simp [hNotLt]

/-- Complete miss (`reused = 0`) with `liveLen >= minParkTokens` and `liveLen > 0` triggers parking. -/
theorem opening_divergence_true_on_complete_miss
    (liveLen minParkTokens divergenceCap : Nat)
    (hMin : minParkTokens ≤ liveLen) (hPos : 0 < liveLen) :
    parkOnOpeningDivergence1651 liveLen 0 minParkTokens divergenceCap = true := by
  unfold parkOnOpeningDivergence1651
  simp [hMin, hPos]

/-- Concrete shared-system-prompt side request (`33574` live vs `3175` shared opening) parks,
    while a minor edit (`10000` live vs `8000` shared) does not. -/
theorem opening_divergence_concrete_cases_1651 :
    parkOnOpeningDivergence1651 33574 3175 256 parkOpeningDivergenceCap1651 = true ∧
    parkOnOpeningDivergence1651 10000 8000 256 parkOpeningDivergenceCap1651 = false ∧
    parkOnOpeningDivergence1651 8192 3072 256 parkOpeningDivergenceCap1651 = true := by
  decide

/-- Combined budget feasibility is algebraically equivalent to `0 < incoming ∧ pinned + incoming ≤ budget`. -/
theorem pinned_budget_fits_iff_sum_le
    (budgetBytes pinnedRestoreBytes incomingSnapBytes : Nat) :
    parkWithPinnedBudgetFits1651 budgetBytes pinnedRestoreBytes incomingSnapBytes = true ↔
      (0 < incomingSnapBytes ∧ pinnedRestoreBytes + incomingSnapBytes ≤ budgetBytes) := by
  unfold parkWithPinnedBudgetFits1651
  simp only [Bool.and_eq_true, decide_eq_true_eq]
  omega

/-- Strict instantaneous Host-RAM conservation: once LRU eviction reduces `poolUsed` to at most
    `parkPinnedHeadroom1651`, total live Host RAM never exceeds `budgetBytes`. -/
theorem pinned_budget_conservation_after_evict
    (budgetBytes pinnedRestoreBytes incomingSnapBytes poolUsed : Nat)
    (hFits : parkWithPinnedBudgetFits1651 budgetBytes pinnedRestoreBytes incomingSnapBytes = true)
    (hEvict : poolUsed ≤ parkPinnedHeadroom1651 budgetBytes pinnedRestoreBytes incomingSnapBytes) :
    poolUsed + pinnedRestoreBytes + incomingSnapBytes ≤ budgetBytes := by
  have hSum := (pinned_budget_fits_iff_sum_le budgetBytes pinnedRestoreBytes incomingSnapBytes).mp hFits
  unfold parkPinnedHeadroom1651 at hEvict
  omega

/-- Any pair whose combined size exceeds `budgetBytes` is rejected BEFORE snapshot allocation. -/
theorem pinned_budget_rejects_oversized
    (budgetBytes pinnedRestoreBytes incomingSnapBytes : Nat)
    (hOver : budgetBytes < pinnedRestoreBytes + incomingSnapBytes) :
    parkWithPinnedBudgetFits1651 budgetBytes pinnedRestoreBytes incomingSnapBytes = false := by
  cases h : parkWithPinnedBudgetFits1651 budgetBytes pinnedRestoreBytes incomingSnapBytes
  · rfl
  · have hSum := (pinned_budget_fits_iff_sum_le budgetBytes pinnedRestoreBytes incomingSnapBytes).mp h
    omega

/-- Monotonicity: shrinking `pinnedRestoreBytes` or `incomingSnapBytes` (while keeping `> 0`)
    preserves feasibility. -/
theorem pinned_budget_fits_monotone
    (budgetBytes p1 p2 s1 s2 : Nat)
    (hFits : parkWithPinnedBudgetFits1651 budgetBytes p2 s2 = true)
    (hp : p1 ≤ p2) (hsPos : 0 < s1) (hs : s1 ≤ s2) :
    parkWithPinnedBudgetFits1651 budgetBytes p1 s1 = true := by
  rw [pinned_budget_fits_iff_sum_le] at hFits ⊢
  omega

/-- LowRustIR equivalence for `park_on_opening_divergence_1651_ir`. -/
theorem ir_park_on_opening_divergence_1651_equiv
    (liveLen reused minParkTokens divergenceCap : Nat) :
    evalBool
      { u64Val := fun k =>
          if k == "live_len" then liveLen
          else if k == "reused" then reused
          else if k == "min_park_tokens" then minParkTokens
          else if k == "divergence_cap" then divergenceCap
          else 0
        boolVal := fun _ => false }
      irParkOnOpeningDivergence1651Expr =
      parkOnOpeningDivergence1651 liveLen reused minParkTokens divergenceCap := by
  simp [evalBool, evalU64, irParkOnOpeningDivergence1651Expr,
    parkOnOpeningDivergence1651, Bool.and_assoc]

/-- LowRustIR equivalence for `park_with_pinned_budget_fits_1651_ir`. -/
theorem ir_park_with_pinned_budget_fits_1651_equiv
    (budgetBytes pinnedRestoreBytes incomingSnapBytes : Nat) :
    evalBool
      { u64Val := fun k =>
          if k == "budget_bytes" then budgetBytes
          else if k == "pinned_restore_bytes" then pinnedRestoreBytes
          else if k == "incoming_snap_bytes" then incomingSnapBytes
          else 0
        boolVal := fun _ => false }
      irParkWithPinnedBudgetFits1651Expr =
      parkWithPinnedBudgetFits1651 budgetBytes pinnedRestoreBytes incomingSnapBytes := by
  simp [evalBool, evalU64, irParkWithPinnedBudgetFits1651Expr,
    parkWithPinnedBudgetFits1651, Bool.and_assoc]

/-- LowRustIR equivalence for `park_pinned_headroom_1651_ir`. -/
theorem ir_park_pinned_headroom_1651_equiv
    (budgetBytes pinnedRestoreBytes incomingSnapBytes : Nat) :
    evalU64
      { u64Val := fun k =>
          if k == "budget_bytes" then budgetBytes
          else if k == "pinned_restore_bytes" then pinnedRestoreBytes
          else if k == "incoming_snap_bytes" then incomingSnapBytes
          else 0
        boolVal := fun _ => false }
      irParkPinnedHeadroom1651Expr =
      parkPinnedHeadroom1651 budgetBytes pinnedRestoreBytes incomingSnapBytes := by
  simp [evalU64, irParkPinnedHeadroom1651Expr, parkPinnedHeadroom1651]

end LeanSonic.Proofs.PrefixParkHardening1651
