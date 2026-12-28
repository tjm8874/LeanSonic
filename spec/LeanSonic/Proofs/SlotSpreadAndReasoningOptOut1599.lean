import LeanSonic.Core.LowRustIR

/-!
# Issue `#1599` — Serial Short-Shared-Prefix Slot Spreading (`basalt#5145/#5153`)
# & Client-Replayed `reasoning_content` Opt-Out Honoring (`basalt#5130/#5155`)

Clean-room Lean 4 formalization & `LowRustIR` codegen (`0 sorry`, `0` custom axioms):

1. **Short-Shared-Prefix Yield Guard (`stickyShouldYieldShortSharedHit1599`)**:
   Prevents serial independent sessions sharing only a short system prompt (`2 * reuseLen < promptLen`
   and `2 * reuseLen < matchedSlotLen`) from thrashing a single live `IdleCached` slot when a `Free`
   slot or an older comparable `IdleCached` slot (`olderSlotLen ≤ matchedSlotLen + reuseLen`) is
   available, while proving strict non-interference for single-slot servers, full continuations
   (`reuseLen = matchedSlotLen`), majority prefix hits (`2 * reuseLen ≥ promptLen`), and
   long-context older slots (`olderSlotLen > matchedSlotLen + reuseLen`).
2. **Historical Reasoning Opt-Out Strip Guard (`servingShouldStripHistoricalReasoning1599`)**:
   Guarantees that explicit request opt-out (`preserve_thinking: false` / `clear_thinking: true` /
   `drop_thinking: true`) strips client-replayed `reasoning_content` from all completed historical
   assistant turns (any assistant turn followed by a later `user` or `tool` turn) across all 6
   models while leaving non-opt-out requests and trailing assistant continuations 100% untouched.
-/

namespace LeanSonic.Proofs.SlotSpreadAndReasoningOptOut1599

open LeanSonic.Core.LowRustIR

-- ============================================================================
-- 1. Pure Mathematical Specifications
-- ============================================================================

def stickyShouldYieldShortSharedHit1599
    (reuseLen promptLen matchedSlotLen olderSlotLen : Nat)
    (hasOlderComparableIdle : Bool) : Bool :=
  hasOlderComparableIdle &&
  decide (reuseLen + reuseLen < promptLen) &&
  decide (reuseLen + reuseLen < matchedSlotLen) &&
  decide (olderSlotLen ≤ matchedSlotLen + reuseLen)

def servingShouldStripHistoricalReasoning1599
    (optOutDiscard isAssistant hasLaterUserOrTool : Bool) : Bool :=
  optOutDiscard && isAssistant && hasLaterUserOrTool

-- ============================================================================
-- 2. Formal Soundness & Non-Interference Theorems (Gate 1)
-- ============================================================================

/-- Theorem 1: With no free or older comparable idle slot (e.g. `C = 1` single-slot), never yield. -/
theorem sticky_yield_false_single_slot_1599
    (reuseLen promptLen matchedSlotLen olderSlotLen : Nat) :
    stickyShouldYieldShortSharedHit1599 reuseLen promptLen matchedSlotLen olderSlotLen false = false := by
  rfl

/-- Theorem 2: Full-slot continuations (`reuseLen = matchedSlotLen`) NEVER yield. -/
theorem sticky_yield_false_full_continuation_1599
    (reuseLen promptLen olderSlotLen : Nat) (hasOlder : Bool) :
    stickyShouldYieldShortSharedHit1599 reuseLen promptLen reuseLen olderSlotLen hasOlder = false := by
  unfold stickyShouldYieldShortSharedHit1599
  have h : ¬ (reuseLen + reuseLen < reuseLen) := by omega
  simp [h]

/-- Theorem 3: Majority prefix continuations (`2 * reuseLen ≥ promptLen`) NEVER yield. -/
theorem sticky_yield_false_majority_prefix_1599
    (reuseLen promptLen matchedSlotLen olderSlotLen : Nat) (hasOlder : Bool)
    (hMaj : promptLen ≤ reuseLen + reuseLen) :
    stickyShouldYieldShortSharedHit1599 reuseLen promptLen matchedSlotLen olderSlotLen hasOlder = false := by
  unfold stickyShouldYieldShortSharedHit1599
  have h : ¬ (reuseLen + reuseLen < promptLen) := by omega
  simp [h]

/-- Theorem 4: Expensive long-context older slots (`olderSlotLen > matchedSlotLen + reuseLen`) are protected. -/
theorem sticky_yield_protects_huge_older_slot_1599
    (reuseLen promptLen matchedSlotLen olderSlotLen : Nat) (hasOlder : Bool)
    (hHuge : matchedSlotLen + reuseLen < olderSlotLen) :
    stickyShouldYieldShortSharedHit1599 reuseLen promptLen matchedSlotLen olderSlotLen hasOlder = false := by
  unfold stickyShouldYieldShortSharedHit1599
  have h : ¬ (olderSlotLen ≤ matchedSlotLen + reuseLen) := by omega
  simp [h]

/-- Theorem 5: Short shared prefix with a free (`olderSlotLen = 0`) or comparable older idle slot yields. -/
theorem sticky_yield_true_short_shared_1599
    (reuseLen promptLen matchedSlotLen olderSlotLen : Nat)
    (hShortP : reuseLen + reuseLen < promptLen)
    (hShortS : reuseLen + reuseLen < matchedSlotLen)
    (hComp : olderSlotLen ≤ matchedSlotLen + reuseLen) :
    stickyShouldYieldShortSharedHit1599 reuseLen promptLen matchedSlotLen olderSlotLen true = true := by
  unfold stickyShouldYieldShortSharedHit1599
  simp [hShortP, hShortS, hComp]

/-- Theorem 6: Without explicit opt-out, historical reasoning is NEVER stripped (`0-ULP` non-interference). -/
theorem strip_reasoning_noop_without_opt_out_1599
    (isAssistant hasLaterUserOrTool : Bool) :
    servingShouldStripHistoricalReasoning1599 false isAssistant hasLaterUserOrTool = false := by
  rfl

/-- Theorem 7: Trailing assistant continuations (`hasLaterUserOrTool = false`) are NEVER stripped. -/
theorem strip_reasoning_preserves_trailing_assistant_1599
    (optOutDiscard isAssistant : Bool) :
    servingShouldStripHistoricalReasoning1599 optOutDiscard isAssistant false = false := by
  cases optOutDiscard <;> cases isAssistant <;> rfl

/-- Theorem 8: Explicit opt-out strips every completed historical assistant turn. -/
theorem strip_reasoning_clears_completed_assistant_1599 :
    servingShouldStripHistoricalReasoning1599 true true true = true := by
  rfl

-- ============================================================================
-- 3. Layer 2 LowRustIR Verified Codegen Exports
-- ============================================================================

def irStickyShouldYieldShortSharedHit1599Expr : BoolExpr :=
  .and (.var "has_older_comparable_idle")
    (.and (.lt (.satAdd (.var "reuse_len") (.var "reuse_len")) (.var "prompt_len"))
      (.and (.lt (.satAdd (.var "reuse_len") (.var "reuse_len")) (.var "matched_slot_len"))
        (.le (.var "older_slot_len") (.satAdd (.var "matched_slot_len") (.var "reuse_len")))))

def irServingShouldStripHistoricalReasoning1599Expr : BoolExpr :=
  .and (.var "opt_out_discard")
    (.and (.var "is_assistant") (.var "has_later_user_or_tool"))

theorem ir_sticky_should_yield_short_shared_hit_1599_equiv
    (reuseLen promptLen matchedSlotLen olderSlotLen : Nat)
    (hasOlder : Bool)
    (hR : reuseLen + reuseLen ≤ LeanSonic.Core.HardwareAxioms.u64MaxNat)
    (hP : promptLen ≤ LeanSonic.Core.HardwareAxioms.u64MaxNat)
    (hM : matchedSlotLen + reuseLen ≤ LeanSonic.Core.HardwareAxioms.u64MaxNat)
    (hO : olderSlotLen ≤ LeanSonic.Core.HardwareAxioms.u64MaxNat) :
    evalBool
      { u64Val := fun k => match k with
          | "reuse_len" => reuseLen
          | "prompt_len" => promptLen
          | "matched_slot_len" => matchedSlotLen
          | "older_slot_len" => olderSlotLen
          | _ => 0
        boolVal := fun k => match k with
          | "has_older_comparable_idle" => hasOlder
          | _ => false }
      irStickyShouldYieldShortSharedHit1599Expr =
    stickyShouldYieldShortSharedHit1599 reuseLen promptLen matchedSlotLen olderSlotLen hasOlder := by
  cases hasOlder <;>
    simp [evalBool, evalU64, irStickyShouldYieldShortSharedHit1599Expr,
      stickyShouldYieldShortSharedHit1599, LeanSonic.Core.HardwareAxioms.satAdd64,
      Nat.min_eq_right hR, Nat.min_eq_right hM, Bool.and_assoc]

theorem ir_serving_should_strip_historical_reasoning_1599_equiv
    (optOutDiscard isAssistant hasLaterUserOrTool : Bool) :
    evalBool
      { u64Val := fun _ => 0
        boolVal := fun k => match k with
          | "opt_out_discard" => optOutDiscard
          | "is_assistant" => isAssistant
          | "has_later_user_or_tool" => hasLaterUserOrTool
          | _ => false }
      irServingShouldStripHistoricalReasoning1599Expr =
    servingShouldStripHistoricalReasoning1599 optOutDiscard isAssistant hasLaterUserOrTool := by
  cases optOutDiscard <;> cases isAssistant <;> cases hasLaterUserOrTool <;> rfl

def slotSpreadAndReasoningOptOut1599Fns : List FnDecl :=
  [ { name := "sticky_should_yield_short_shared_hit_1599_ir"
      doc := "SSOT #1599 (basalt#5145/#5153): yield a short shared-prefix checkpoint hit when a Free or older comparable IdleCached slot is available so serial sessions spread instead of thrashing one slot."
      params := [("reuse_len", .u64), ("prompt_len", .u64), ("matched_slot_len", .u64), ("older_slot_len", .u64), ("has_older_comparable_idle", .bool)]
      body := .retBool irStickyShouldYieldShortSharedHit1599Expr }
  , { name := "serving_should_strip_historical_reasoning_1599_ir"
      doc := "SSOT #1599 (basalt#5130/#5155): strip client-replayed historical assistant reasoning_content when explicit opt-out is set and a later user/tool turn exists."
      params := [("opt_out_discard", .bool), ("is_assistant", .bool), ("has_later_user_or_tool", .bool)]
      body := .retBool irServingShouldStripHistoricalReasoning1599Expr }
  ]

end LeanSonic.Proofs.SlotSpreadAndReasoningOptOut1599
