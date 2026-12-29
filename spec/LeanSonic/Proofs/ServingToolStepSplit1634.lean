/-
  Issue `#1634`: Split Client-Merged Multi-Step Assistant `tool_calls` Back Into Stepwise Order
  =============================================================================================
  Clean-room Lean 4 formalization (`0 sorry`, `0` custom axioms):

  Models restoring client-compacted multi-step assistant tool turns
  `[assistant(step1_calls ++ step2_calls ++ ...), tool(res...)]` back into native stepwise
  model order `[assistant(step1), tools(step1), assistant(step2), tools(step2), ...]` for
  `0-ULP` prefix cache reuse (`StickySlotTable`, `PromptParkPool`, `WrittenToolCallCache`,
  `ReasoningHistoryCache`), inspired by `jesdga95/basalt` `PR #5291` (MIT License):
  1. `split_single_step_parallel_noop_1634`: Single-step parallel calls (`distinctGroups ≤ 1`)
     are NEVER split (`shouldSplitMergedToolTurn1634 = false`).
  2. `split_unmarked_or_interleaved_fail_closed_1634`: Any unmarked/foreign ID, interleaved
     prefix run (`A, B, A`), or unmatched trailing tool message fails closed (`false`).
  3. `split_merged_turn_conserves_calls_1634`: Expanding contiguous groups `groups` into
     stepwise assistant turns conserves the exact multiset and total count of tool calls.
  4. `split_text_and_reasoning_no_duplication_1634`: Placing non-empty `content`/`reasoning`
     strictly on the final group (`idx + 1 = groupCount`) emits it exactly once across `G ≥ 1` steps.
  5. `ir_serving_tool_step_split_1634_equiv`: Universal `LowRustIR` emission soundness.
-/

import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.ServingToolStepSplit1634

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.LowRustIR

/-- Canonical LeanSonic tool-call ID tag check (`<resp_prefix>-tc<digits>`):
    both `resp_prefix` and ASCII digit suffix must be non-empty. -/
def servingTcTagPartsValid1634 (prefixLen suffixDigitsLen : Nat) : Bool :=
  decide (0 < prefixLen) && decide (0 < suffixDigitsLen)

/-- Strict fail-closed eligibility predicate for splitting a merged `(assistant, trailing_tools)` block:
    split iff every call has a canonical tag, `distinctGroups ≥ 2`, same-prefix calls are contiguous,
    and every trailing `role: "tool"` message matches one of the declared calls. -/
def shouldSplitMergedToolTurn1634
    (allTagged : Bool) (distinctGroups : Nat) (contiguousRuns allToolsMatched : Bool) : Bool :=
  allTagged && decide (2 ≤ distinctGroups) && contiguousRuns && allToolsMatched

/-- Final-group placement predicate (`idx + 1 == groupCount`) for non-empty `content`/`reasoning`. -/
def servingSplitGroupIsFinal1634 (groupIdx groupCount : Nat) : Bool :=
  decide (satAdd64 groupIdx 1 = groupCount)

/-- **Theorem 1 (`split_single_step_parallel_noop_1634`)**:
    Genuine single-step parallel calls (`distinctGroups ≤ 1`) are never split. -/
theorem split_single_step_parallel_noop_1634
    (allTagged contiguousRuns allToolsMatched : Bool) (distinctGroups : Nat)
    (hSingle : distinctGroups ≤ 1) :
    shouldSplitMergedToolTurn1634 allTagged distinctGroups contiguousRuns allToolsMatched = false := by
  unfold shouldSplitMergedToolTurn1634
  have hFalse : decide (2 ≤ distinctGroups) = false := by
    rw [decide_eq_false_iff_not]; omega
  simp [hFalse]

/-- **Theorem 2 (`split_unmarked_or_interleaved_fail_closed_1634`)**:
    Any unmarked/foreign ID (`allTagged = false`), interleaved run (`contiguousRuns = false`),
    or unmatched/missing tool result (`allToolsMatched = false`) fails closed. -/
theorem split_unmarked_or_interleaved_fail_closed_1634
    (allTagged contiguousRuns allToolsMatched : Bool) (distinctGroups : Nat)
    (hBad : allTagged = false ∨ contiguousRuns = false ∨ allToolsMatched = false) :
    shouldSplitMergedToolTurn1634 allTagged distinctGroups contiguousRuns allToolsMatched = false := by
  unfold shouldSplitMergedToolTurn1634
  rcases hBad with h | h | h <;> simp [h]

/-- **Theorem 3 (`split_merged_turn_conserves_calls_1634`)**:
    Splitting a contiguous-group partition `groups : List (List α)` into stepwise assistant turns
    conserves exact total call count and exact call sequence (`0` dropped or duplicated calls). -/
theorem split_merged_turn_conserves_calls_1634 {α : Type} (groups : List (List α)) :
    (groups.map List.length).sum = groups.flatten.length ∧
    groups.flatten = groups.foldr (· ++ ·) [] := by
  induction groups with
  | nil => exact ⟨rfl, rfl⟩
  | cons g gs ih =>
    rcases ih with ⟨hLen, hFlat⟩
    refine ⟨?_, ?_⟩
    · simp only [List.map_cons, List.sum_cons, List.flatten_cons, List.length_append, hLen]
    · simp only [List.flatten_cons, List.foldr_cons, hFlat]

/-- Count how many step indices in `0..n-1` satisfy `idx + 1 = target`. -/
def countFinalHits1634 (target : Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => countFinalHits1634 target n + (if n + 1 = target then 1 else 0)

theorem count_final_hits_lt_1634 (target n : Nat) (hLt : n < target) :
    countFinalHits1634 target n = 0 := by
  induction n with
  | zero => rfl
  | succ k ih =>
    unfold countFinalHits1634
    have hNe : k + 1 ≠ target := by omega
    simp [hNe, ih (by omega)]

/-- **Theorem 4 (`split_text_and_reasoning_no_duplication_1634`)**:
    Across `G ≥ 1` split groups (`0 .. G-1`), attaching `content`/`reasoning` strictly when
    `groupIdx + 1 = G` places the payload **exactly once** (`0` duplication across split turns). -/
theorem split_text_and_reasoning_no_duplication_1634 (groupCount : Nat) (hPos : 1 ≤ groupCount) :
    countFinalHits1634 groupCount groupCount = 1 := by
  cases groupCount with
  | zero => omega
  | succ k =>
    unfold countFinalHits1634
    rw [count_final_hits_lt_1634 (k + 1) k (by omega)]
    simp

-- ============================================================================
-- LowRustIR Verified Codegen Export
-- ============================================================================

def irServingTcTagPartsValid1634Expr : BoolExpr :=
  .and (.lt (.lit 0) (.var "prefix_len")) (.lt (.lit 0) (.var "suffix_digits_len"))

def irShouldSplitMergedToolTurn1634Expr : BoolExpr :=
  .and
    (.and
      (.and (.var "all_tagged") (.le (.lit 2) (.var "distinct_groups")))
      (.var "contiguous_runs"))
    (.var "all_tools_matched")

def irServingSplitGroupIsFinal1634Expr : BoolExpr :=
  .eq (.satAdd (.var "group_idx") (.lit 1)) (.var "group_count")

theorem ir_serving_tool_step_split_1634_equiv
    (prefixLen suffixDigitsLen distinctGroups groupIdx groupCount : Nat)
    (allTagged contiguousRuns allToolsMatched : Bool) :
    let env : Env :=
      { u64Val := fun k =>
          match k with
          | "prefix_len" => prefixLen
          | "suffix_digits_len" => suffixDigitsLen
          | "distinct_groups" => distinctGroups
          | "group_idx" => groupIdx
          | "group_count" => groupCount
          | _ => 0
        boolVal := fun k =>
          match k with
          | "all_tagged" => allTagged
          | "contiguous_runs" => contiguousRuns
          | "all_tools_matched" => allToolsMatched
          | _ => false }
    evalBool env irServingTcTagPartsValid1634Expr =
      servingTcTagPartsValid1634 prefixLen suffixDigitsLen ∧
    evalBool env irShouldSplitMergedToolTurn1634Expr =
      shouldSplitMergedToolTurn1634 allTagged distinctGroups contiguousRuns allToolsMatched ∧
    evalBool env irServingSplitGroupIsFinal1634Expr =
      servingSplitGroupIsFinal1634 groupIdx groupCount := by
  refine ⟨?_, ?_, ?_⟩ <;>
    (simp [irServingTcTagPartsValid1634Expr, servingTcTagPartsValid1634,
      irShouldSplitMergedToolTurn1634Expr, shouldSplitMergedToolTurn1634,
      irServingSplitGroupIsFinal1634Expr, servingSplitGroupIsFinal1634,
      u64MaxNat, evalBool, evalU64]; try rfl)

theorem serving_tool_step_split_concrete_1634 :
    servingTcTagPartsValid1634 12 1 = true ∧
    servingTcTagPartsValid1634 0 1 = false ∧
    servingTcTagPartsValid1634 12 0 = false ∧
    shouldSplitMergedToolTurn1634 true 3 true true = true ∧
    shouldSplitMergedToolTurn1634 true 1 true true = false ∧
    shouldSplitMergedToolTurn1634 false 3 true true = false ∧
    shouldSplitMergedToolTurn1634 true 3 false true = false ∧
    shouldSplitMergedToolTurn1634 true 3 true false = false ∧
    servingSplitGroupIsFinal1634 2 3 = true ∧
    servingSplitGroupIsFinal1634 1 3 = false := by
  decide

def servingToolStepSplit1634Fns : List FnDecl :=
  [ { name := "serving_tc_tag_parts_valid_1634_ir"
      doc := "SSOT #1634: canonical LeanSonic <resp_prefix>-tc<digits> non-empty part guard."
      params := [("prefix_len", .u64), ("suffix_digits_len", .u64)]
      body := .retBool irServingTcTagPartsValid1634Expr }
  , { name := "serving_should_split_merged_tool_turn_1634_ir"
      doc := "SSOT #1634: fail-closed eligibility guard for splitting client-merged multi-step assistant tool_calls."
      params := [("all_tagged", .bool), ("distinct_groups", .u64), ("contiguous_runs", .bool), ("all_tools_matched", .bool)]
      body := .retBool irShouldSplitMergedToolTurn1634Expr }
  , { name := "serving_split_group_is_final_1634_ir"
      doc := "SSOT #1634: final split step placement guard (group_idx + 1 == group_count) preventing text/reasoning duplication."
      params := [("group_idx", .u64), ("group_count", .u64)]
      body := .retBool irServingSplitGroupIsFinal1634Expr }
  ]

end LeanSonic.Proofs.ServingToolStepSplit1634
