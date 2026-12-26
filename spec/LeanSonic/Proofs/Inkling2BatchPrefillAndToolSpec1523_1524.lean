/-
  Issues `#1523` & `#1524`: Inkling-2-Mini Multi-Slot Serve Formal Proofs & LowRustIR SSOT.

  - `#1524`: Multi-slot chunked prefill passes `outer_remaining = prompt.len() - end` into
    `Inkling2GpuEngine::prefill_tokens_with_outer_remaining_1524`:
      - Arm `B1`: Skip intermediate LM-head (`BatchHeadMode::None`), D2H readback, and
        forbid-thinking resample whenever `outer_remaining > 0`.
      - Arm `B2`: Skip out-of-window DFlash-2 tap/FC/KV projections (`df2_keep_tail = 0`)
        whenever `outer_remaining >= DF2_WINDOW (2048)`, while advancing `(ctx_end, lo)` and
        forbidding unsafe short-suffix reuse on incomplete DFlash-2 rings after disconnect.
  - `#1523`: Multi-slot `serve_batch` resumes speculative decoding (ContextCopy + DFlash-2)
    during unconstrained thinking (`in_thinking && !forbid_thinking && step_mode() == 0 &&
    remaining_thinking().is_none()`) while `ToolChoiceEnforcer` is active, truncating all
    drafts strictly before `TOK_CONTENT_TEXT (200_004)` and halting slot consumption on
    natural thinking close so the next 1-row step runs mode 2/4 forcing identically to `spec=0`.
-/

import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.Inkling2BatchPrefillAndToolSpec1523_1524

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.LowRustIR

-- ============================================================================
-- SSOT Constants
-- ============================================================================

def ink2Df2Window1524 : Nat := 2048
def ink2TokContentThinking1523 : Nat := 200008
def ink2TokContentText1523 : Nat := 200004

-- ============================================================================
-- Pure Specifications (#1524 Chunked Prefill B1/B2 & Incomplete-Ring Reuse)
-- ============================================================================

def ink2PrefillEmitHeadSpec (isLastInner : Bool) (outerRem : Nat) (b1Enabled : Bool) : Bool :=
  isLastInner && ((!b1Enabled) || decide (outerRem = 0))

def ink2PrefillDf2KeepTailSpec
    (chunkLen innerRemAfter outerRem : Nat) (b2Enabled : Bool) : Nat :=
  if b2Enabled && decide (ink2Df2Window1524 ≤ outerRem) then
    0
  else
    min chunkLen (ink2Df2Window1524 - innerRemAfter)

def ink2Df2RingCompleteSpec (ctxEnd lo : Nat) : Bool :=
  decide (lo ≤ ctxEnd) && decide (lo ≤ ctxEnd - ink2Df2Window1524)

def ink2Df2IncompleteReuseOkSpec
    (ringComplete : Bool) (gpuPos df2CtxEnd reuseLen promptLen : Nat) : Bool :=
  decide (0 < reuseLen) &&
  decide (reuseLen < promptLen) &&
  decide (gpuPos = reuseLen) &&
  decide (df2CtxEnd = reuseLen) &&
  (ringComplete || decide (ink2Df2Window1524 ≤ promptLen - reuseLen))

-- ============================================================================
-- Pure Specifications (#1523 Tool-Forced Unconstrained Thinking Speculation)
-- ============================================================================

def ink2ToolForceAllowThinkingSpec
    (specEnabled forcingActive inThinking forbidThinking : Bool)
    (stepMode : Nat) (hasThinkingBudget : Bool) : Bool :=
  (!forcingActive) ||
  (specEnabled && inThinking && (!forbidThinking) && decide (stepMode = 0) && (!hasThinkingBudget))

def ink2ToolForceNeedThinkTruncSpec
    (forcingActive inThinking forbidThinking : Bool)
    (stepMode : Nat) (hasThinkingBudget : Bool) : Bool :=
  forcingActive && inThinking && (!forbidThinking) && decide (stepMode = 0) && (!hasThinkingBudget)

def ink2ToolForceStopOnNaturalCloseSpec
    (forcingActive wasInThinking nowInThinking : Bool) : Bool :=
  forcingActive && wasInThinking && (!nowInThinking)

/-- Pure list specification for truncating drafts strictly before `closeTok`. -/
def truncateBeforeClose (xs : List Nat) (closeTok : Nat) : List Nat :=
  match xs with
  | [] => []
  | h :: t => if h == closeTok then [] else h :: truncateBeforeClose t closeTok

-- ============================================================================
-- LowRustIR Expressions (One-Way Codegen)
-- ============================================================================

def irInk2PrefillEmitHead1524Expr : BoolExpr :=
  .and
    (.var "is_last_inner")
    (.or (.not (.var "b1_enabled")) (.eq (.var "outer_rem") (.lit 0)))

def irInk2PrefillDf2KeepTail1524Expr : U64Expr :=
  .ite
    (.and (.var "b2_enabled") (.le (.lit ink2Df2Window1524) (.var "outer_rem")))
    (.lit 0)
    (.min (.var "chunk_len") (.satSub (.lit ink2Df2Window1524) (.var "inner_rem_after")))

def irInk2Df2RingComplete1524Expr : BoolExpr :=
  .and
    (.le (.var "lo") (.var "ctx_end"))
    (.le (.var "lo") (.satSub (.var "ctx_end") (.lit ink2Df2Window1524)))

def irInk2Df2IncompleteReuseOk1524Expr : BoolExpr :=
  .and
    (.and
      (.and
        (.and (.lt (.lit 0) (.var "reuse_len")) (.lt (.var "reuse_len") (.var "prompt_len")))
        (.eq (.var "gpu_pos") (.var "reuse_len")))
      (.eq (.var "df2_ctx_end") (.var "reuse_len")))
    (.or
      (.var "ring_complete")
      (.le (.lit ink2Df2Window1524) (.satSub (.var "prompt_len") (.var "reuse_len"))))

def irInk2ToolForceAllowThinkingSpec1523Expr : BoolExpr :=
  .or
    (.not (.var "forcing_active"))
    (.and
      (.and
        (.and
          (.and (.var "spec_enabled") (.var "in_thinking"))
          (.not (.var "forbid_thinking")))
        (.eq (.var "step_mode") (.lit 0)))
      (.not (.var "has_thinking_budget")))

def irInk2ToolForceNeedThinkTrunc1523Expr : BoolExpr :=
  .and
    (.and
      (.and
        (.and (.var "forcing_active") (.var "in_thinking"))
        (.not (.var "forbid_thinking")))
      (.eq (.var "step_mode") (.lit 0)))
    (.not (.var "has_thinking_budget"))

def irInk2ToolForceStopOnNaturalClose1523Expr : BoolExpr :=
  .and
    (.and (.var "forcing_active") (.var "was_in_thinking"))
    (.not (.var "now_in_thinking"))

-- ============================================================================
-- LowRustIR Soundness Theorems
-- ============================================================================

theorem irInk2PrefillEmitHead1524_sound
    (isLastInner : Bool) (outerRem : Nat) (b1Enabled : Bool) :
    evalBool
      { u64Val := fun k => if k == "outer_rem" then outerRem else 0
        boolVal := fun k =>
          if k == "is_last_inner" then isLastInner
          else if k == "b1_enabled" then b1Enabled
          else false }
      irInk2PrefillEmitHead1524Expr =
    ink2PrefillEmitHeadSpec isLastInner outerRem b1Enabled := by
  dsimp only [irInk2PrefillEmitHead1524Expr, ink2PrefillEmitHeadSpec]
  simp [evalBool, evalU64, Nat.min_eq_right (by decide : 0 ≤ u64MaxNat)]

theorem irInk2PrefillDf2KeepTail1524_sound
    (chunkLen innerRemAfter outerRem : Nat) (b2Enabled : Bool) :
    evalU64
      { u64Val := fun k =>
          if k == "chunk_len" then chunkLen
          else if k == "inner_rem_after" then innerRemAfter
          else if k == "outer_rem" then outerRem
          else 0
        boolVal := fun k => if k == "b2_enabled" then b2Enabled else false }
      irInk2PrefillDf2KeepTail1524Expr =
    ink2PrefillDf2KeepTailSpec chunkLen innerRemAfter outerRem b2Enabled := by
  dsimp only [irInk2PrefillDf2KeepTail1524Expr, ink2PrefillDf2KeepTailSpec, ink2Df2Window1524]
  simp only [evalBool, evalU64,
    Nat.min_eq_right (by decide : 0 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 2048 ≤ u64MaxNat)]
  cases b2Enabled <;> by_cases h : 2048 ≤ outerRem <;> simp [h]

theorem irInk2Df2RingComplete1524_sound (ctxEnd lo : Nat) :
    evalBool
      { u64Val := fun k =>
          if k == "ctx_end" then ctxEnd
          else if k == "lo" then lo
          else 0
        boolVal := fun _ => false }
      irInk2Df2RingComplete1524Expr =
    ink2Df2RingCompleteSpec ctxEnd lo := by
  dsimp only [irInk2Df2RingComplete1524Expr, ink2Df2RingCompleteSpec, ink2Df2Window1524]
  simp only [evalBool, evalU64, Nat.min_eq_right (by decide : 2048 ≤ u64MaxNat)]
  rfl

theorem irInk2Df2IncompleteReuseOk1524_sound
    (ringComplete : Bool) (gpuPos df2CtxEnd reuseLen promptLen : Nat) :
    evalBool
      { u64Val := fun k =>
          if k == "gpu_pos" then gpuPos
          else if k == "df2_ctx_end" then df2CtxEnd
          else if k == "reuse_len" then reuseLen
          else if k == "prompt_len" then promptLen
          else 0
        boolVal := fun k => if k == "ring_complete" then ringComplete else false }
      irInk2Df2IncompleteReuseOk1524Expr =
    ink2Df2IncompleteReuseOkSpec ringComplete gpuPos df2CtxEnd reuseLen promptLen := by
  dsimp only [irInk2Df2IncompleteReuseOk1524Expr, ink2Df2IncompleteReuseOkSpec, ink2Df2Window1524]
  simp [evalBool, evalU64,
    Nat.min_eq_right (by decide : 0 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 2048 ≤ u64MaxNat)]
  rfl

theorem irInk2ToolForceAllowThinkingSpec1523_sound
    (specEnabled forcingActive inThinking forbidThinking : Bool)
    (stepMode : Nat) (hasBudget : Bool) :
    evalBool
      { u64Val := fun k => if k == "step_mode" then stepMode else 0
        boolVal := fun k =>
          if k == "spec_enabled" then specEnabled
          else if k == "forcing_active" then forcingActive
          else if k == "in_thinking" then inThinking
          else if k == "forbid_thinking" then forbidThinking
          else if k == "has_thinking_budget" then hasBudget
          else false }
      irInk2ToolForceAllowThinkingSpec1523Expr =
    ink2ToolForceAllowThinkingSpec specEnabled forcingActive inThinking forbidThinking stepMode hasBudget := by
  dsimp only [irInk2ToolForceAllowThinkingSpec1523Expr, ink2ToolForceAllowThinkingSpec]
  simp [evalBool, evalU64, Nat.min_eq_right (by decide : 0 ≤ u64MaxNat)]

theorem irInk2ToolForceNeedThinkTrunc1523_sound
    (forcingActive inThinking forbidThinking : Bool)
    (stepMode : Nat) (hasBudget : Bool) :
    evalBool
      { u64Val := fun k => if k == "step_mode" then stepMode else 0
        boolVal := fun k =>
          if k == "forcing_active" then forcingActive
          else if k == "in_thinking" then inThinking
          else if k == "forbid_thinking" then forbidThinking
          else if k == "has_thinking_budget" then hasBudget
          else false }
      irInk2ToolForceNeedThinkTrunc1523Expr =
    ink2ToolForceNeedThinkTruncSpec forcingActive inThinking forbidThinking stepMode hasBudget := by
  dsimp only [irInk2ToolForceNeedThinkTrunc1523Expr, ink2ToolForceNeedThinkTruncSpec]
  simp [evalBool, evalU64, Nat.min_eq_right (by decide : 0 ≤ u64MaxNat)]

theorem irInk2ToolForceStopOnNaturalClose1523_sound
    (forcingActive wasInThinking nowInThinking : Bool) :
    evalBool
      { u64Val := fun _ => 0
        boolVal := fun k =>
          if k == "forcing_active" then forcingActive
          else if k == "was_in_thinking" then wasInThinking
          else if k == "now_in_thinking" then nowInThinking
          else false }
      irInk2ToolForceStopOnNaturalClose1523Expr =
    ink2ToolForceStopOnNaturalCloseSpec forcingActive wasInThinking nowInThinking := by
  dsimp only [irInk2ToolForceStopOnNaturalClose1523Expr, ink2ToolForceStopOnNaturalCloseSpec]
  simp [evalBool]

def inkling2BatchPrefillAndToolSpec1523_1524Fns : List FnDecl :=
  [ { name := "ink2_prefill_emit_head_1524_ir"
      doc := "Issue #1524 Arm B1: Emit LM head + D2H only on the final inner chunk when outer_remaining == 0."
      params := [("is_last_inner", .bool), ("outer_rem", .u64), ("b1_enabled", .bool)]
      body := .retBool irInk2PrefillEmitHead1524Expr }
  , { name := "ink2_prefill_df2_keep_tail_1524_ir"
      doc := "Issue #1524 Arm B2: Return 0 DFlash-2 projection rows when outer_remaining >= DF2_WINDOW (2048); otherwise preserve exact window tail."
      params :=
        [ ("chunk_len", .u64)
        , ("inner_rem_after", .u64)
        , ("outer_rem", .u64)
        , ("b2_enabled", .bool)
        ]
      body := .retU64 irInk2PrefillDf2KeepTail1524Expr }
  , { name := "ink2_df2_ring_complete_1524_ir"
      doc := "Issue #1524: Returns true iff a sequence DFlash-2 ring covers the full [max(0, ctx_end - 2048), ctx_end) window."
      params := [("ctx_end", .u64), ("lo", .u64)]
      body := .retBool irInk2Df2RingComplete1524Expr }
  , { name := "ink2_df2_incomplete_reuse_ok_1524_ir"
      doc := "Issue #1524: Fail-closed prefix reuse guard allowing incomplete DFlash-2 ring continuation only when pos == df2_ctx_end == reuse_len and suffix >= 2048."
      params :=
        [ ("ring_complete", .bool)
        , ("gpu_pos", .u64)
        , ("df2_ctx_end", .u64)
        , ("reuse_len", .u64)
        , ("prompt_len", .u64)
        ]
      body := .retBool irInk2Df2IncompleteReuseOk1524Expr }
  , { name := "ink2_tool_force_allow_thinking_spec_1523_ir"
      doc := "Issue #1523: Allow Inkling-2 multi-slot speculative drafting while tool_enforcer is active ONLY during unconstrained thinking (in_thinking && !forbid_thinking && step_mode == 0 && no budget)."
      params :=
        [ ("spec_enabled", .bool)
        , ("forcing_active", .bool)
        , ("in_thinking", .bool)
        , ("forbid_thinking", .bool)
        , ("step_mode", .u64)
        , ("has_thinking_budget", .bool)
        ]
      body := .retBool irInk2ToolForceAllowThinkingSpec1523Expr }
  , { name := "ink2_tool_force_need_think_trunc_1523_ir"
      doc := "Issue #1523: Returns true iff candidate drafts must be truncated strictly before TOK_CONTENT_TEXT (200004)."
      params :=
        [ ("forcing_active", .bool)
        , ("in_thinking", .bool)
        , ("forbid_thinking", .bool)
        , ("step_mode", .u64)
        , ("has_thinking_budget", .bool)
        ]
      body := .retBool irInk2ToolForceNeedThinkTrunc1523Expr }
  , { name := "ink2_tool_force_stop_on_natural_close_1523_ir"
      doc := "Issue #1523: Halt verify-slot consumption immediately when natural TOK_CONTENT_TEXT closes thinking under active tool forcing."
      params :=
        [ ("forcing_active", .bool)
        , ("was_in_thinking", .bool)
        , ("now_in_thinking", .bool)
        ]
      body := .retBool irInk2ToolForceStopOnNaturalClose1523Expr }
  ]

-- ============================================================================
-- Formal Safety & Correctness Theorems (#1524)
-- ============================================================================

theorem ink2_b1_head_skipped_when_outer_rem_pos_1524
    (isLastInner : Bool) (outerRem : Nat) (hRem : outerRem > 0) :
    ink2PrefillEmitHeadSpec isLastInner outerRem true = false := by
  unfold ink2PrefillEmitHeadSpec
  have hne : outerRem ≠ 0 := by omega
  simp [hne]

theorem ink2_b1_head_emitted_iff_final_1524
    (isLastInner : Bool) (outerRem : Nat) :
    ink2PrefillEmitHeadSpec isLastInner outerRem true = true ↔
      (isLastInner = true ∧ outerRem = 0) := by
  unfold ink2PrefillEmitHeadSpec
  simp

theorem ink2_b2_skipped_rows_before_final_window_1524
    (endPos outerRem r : Nat)
    (hOuter : outerRem ≥ ink2Df2Window1524)
    (hRow : r < endPos) :
    r + ink2Df2Window1524 < endPos + outerRem := by
  unfold ink2Df2Window1524 at hOuter ⊢
  omega

theorem ink2_b2_zero_keep_tail_when_outer_ge_window_1524
    (chunkLen innerRemAfter outerRem : Nat)
    (hOuter : ink2Df2Window1524 ≤ outerRem) :
    ink2PrefillDf2KeepTailSpec chunkLen innerRemAfter outerRem true = 0 := by
  unfold ink2PrefillDf2KeepTailSpec
  simp [hOuter]

theorem ink2_b2_preserves_keep_tail_when_outer_lt_window_1524
    (chunkLen innerRemAfter outerRem : Nat)
    (hOuter : outerRem < ink2Df2Window1524) :
    ink2PrefillDf2KeepTailSpec chunkLen innerRemAfter outerRem true =
      ink2PrefillDf2KeepTailSpec chunkLen innerRemAfter outerRem false := by
  unfold ink2PrefillDf2KeepTailSpec
  have hnot : ¬ (ink2Df2Window1524 ≤ outerRem) := by omega
  simp [hnot]

theorem ink2_df2_ring_complete_empty_1524 :
    ink2Df2RingCompleteSpec 0 0 = true := by
  decide

theorem ink2_df2_ring_incomplete_after_full_skip_1524
    (ctxEnd : Nat) (hPos : ctxEnd > 0) :
    ink2Df2RingCompleteSpec ctxEnd ctxEnd = false := by
  unfold ink2Df2RingCompleteSpec ink2Df2Window1524
  have h2 : decide (ctxEnd ≤ ctxEnd - 2048) = false := decide_eq_false (by omega)
  simp [h2]

theorem ink2_df2_ring_complete_after_full_window_refill_1524
    (startPos suffixLen : Nat) (hRefill : suffixLen ≥ ink2Df2Window1524) :
    ink2Df2RingCompleteSpec (startPos + suffixLen) (startPos + suffixLen - ink2Df2Window1524) = true := by
  unfold ink2Df2Window1524 at hRefill
  unfold ink2Df2RingCompleteSpec ink2Df2Window1524
  simp only [Bool.and_eq_true, decide_eq_true_eq]
  omega

theorem ink2_incomplete_reuse_blocks_short_suffix_1524
    (gpuPos df2CtxEnd reuseLen promptLen : Nat)
    (hShort : promptLen < reuseLen + ink2Df2Window1524) :
    ink2Df2IncompleteReuseOkSpec false gpuPos df2CtxEnd reuseLen promptLen = false := by
  unfold ink2Df2Window1524 at hShort
  unfold ink2Df2IncompleteReuseOkSpec ink2Df2Window1524
  have hSub : ¬ (2048 ≤ promptLen - reuseLen) := by omega
  simp [hSub]

theorem ink2_incomplete_reuse_requires_exact_pos_match_1524
    (ringComplete : Bool) (gpuPos df2CtxEnd reuseLen promptLen : Nat)
    (hOk : ink2Df2IncompleteReuseOkSpec ringComplete gpuPos df2CtxEnd reuseLen promptLen = true) :
    reuseLen > 0 ∧ reuseLen < promptLen ∧ gpuPos = reuseLen ∧ df2CtxEnd = reuseLen := by
  unfold ink2Df2IncompleteReuseOkSpec at hOk
  simp only [Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq] at hOk
  exact ⟨hOk.1.1.1.1, hOk.1.1.1.2, hOk.1.1.2, hOk.1.2⟩

-- ============================================================================
-- Formal Safety & Correctness Theorems (#1523)
-- ============================================================================

theorem ink2_1523_blocks_before_thinking_start
    (specEnabled forbidThinking : Bool) (stepMode : Nat) (hasBudget : Bool) :
    ink2ToolForceAllowThinkingSpec specEnabled true false forbidThinking stepMode hasBudget = false := by
  unfold ink2ToolForceAllowThinkingSpec
  simp

theorem ink2_1523_blocks_when_budget_set
    (specEnabled inThinking forbidThinking : Bool) (stepMode : Nat) :
    ink2ToolForceAllowThinkingSpec specEnabled true inThinking forbidThinking stepMode true = false := by
  unfold ink2ToolForceAllowThinkingSpec
  simp

theorem ink2_1523_blocks_when_forbid_thinking
    (specEnabled inThinking : Bool) (stepMode : Nat) (hasBudget : Bool) :
    ink2ToolForceAllowThinkingSpec specEnabled true inThinking true stepMode hasBudget = false := by
  unfold ink2ToolForceAllowThinkingSpec
  simp

theorem ink2_1523_blocks_when_mode_nonzero
    (specEnabled inThinking forbidThinking : Bool) (stepMode : Nat) (hasBudget : Bool)
    (hNe : stepMode ≠ 0) :
    ink2ToolForceAllowThinkingSpec specEnabled true inThinking forbidThinking stepMode hasBudget = false := by
  unfold ink2ToolForceAllowThinkingSpec
  simp [hNe]

theorem ink2_1523_allows_unconstrained_thinking_and_requires_trunc :
    ink2ToolForceAllowThinkingSpec true true true false 0 false = true ∧
    ink2ToolForceNeedThinkTruncSpec true true false 0 false = true := by
  decide

theorem ink2_1523_truncate_len_le (xs : List Nat) (closeTok : Nat) :
    (truncateBeforeClose xs closeTok).length ≤ xs.length := by
  induction xs with
  | nil => simp [truncateBeforeClose]
  | cons h t ih =>
    unfold truncateBeforeClose
    split
    · simp
    · simp only [List.length_cons]
      omega

theorem ink2_1523_truncate_excludes_close_tok (xs : List Nat) (closeTok : Nat) :
    closeTok ∉ truncateBeforeClose xs closeTok := by
  induction xs with
  | nil => simp [truncateBeforeClose]
  | cons h t ih =>
    unfold truncateBeforeClose
    by_cases hHeq : h = closeTok
    · subst hHeq
      simp
    · have hbeq : (h == closeTok) = false := beq_eq_false_iff_ne.mpr hHeq
      simp only [hbeq, Bool.false_eq_true, ↓reduceIte, List.mem_cons, not_or]
      exact ⟨Ne.symm hHeq, ih⟩

theorem ink2_1523_truncate_head_close_yields_nil (t : List Nat) (closeTok : Nat) :
    truncateBeforeClose (closeTok :: t) closeTok = [] := by
  unfold truncateBeforeClose
  simp

theorem ink2_1523_natural_close_halts_verify_slot :
    ink2ToolForceStopOnNaturalCloseSpec true true false = true ∧
    ink2ToolForceStopOnNaturalCloseSpec true true true = false ∧
    ink2ToolForceStopOnNaturalCloseSpec false true false = false := by
  decide

end LeanSonic.Proofs.Inkling2BatchPrefillAndToolSpec1523_1524
