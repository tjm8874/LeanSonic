/-
  Issues `#1540` & `#1541`: Inkling-2-Mini Forced-Prefix Batched Verify & Fractional Prefill DF2 Skip
  ===================================================================================================
  Clean-room Lean 4 SSOT & LowRustIR formalization (`0 sorry`, `0` custom axioms):

  - `#1540` (NamedFunction Post-Thinking Forced JSON Prefix Batched Verify):
    - Restricts batching strictly to `NamedFunction` (`step_mode == 4`), `!in_thinking`,
      `!has_budget`, borrowing leading control-ID-free prefix `F` and sharing only spare
      rows left after normal sequences' row budgets.
    - `w = min(7, |F|, rem_out, rem_ctx, 1 + extra_rows)`; if `w < 3`, keeps `1` row.
    - Consumes each row strictly in order via `advance(raw_pred) -> emit(a)` without
      pre-overwriting raw target predictions, halting on EOS/cancel/max_new/thinking-ID/
      post-replacement mismatch/leaving mode 4, and committing exact `keep = consumed` rows.
  - `#1541` (Fractional Prefill DFlash-2 8-Row Block Skip & Remaining-Window Resume Check):
    - When `use_b2 && enable_frac && 0 < o < 2048`, computes out-of-window prefix
      `u = min(m, (m + i + o) - 2048)` and advances `s = m` if `u = m`, else
      `s = s0 + 8 * floor((u - s0) / 8)`, keeping exact 8-row block alignment and never
      skipping any row inside the final `2048`-token DFlash-2 context window.
    - Updates disconnect retry check to require `gpu_pos = df2_ctx_end = reuse_len`,
      `df2_lo ≤ df2_ctx_end`, and `ring_complete || df2_lo ≤ new_prompt_len - 2048`.
-/

import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.Inkling2ForcedPrefixAndFracPrefill1540_1541

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.LowRustIR

-- ============================================================================
-- SSOT Constants
-- ============================================================================

abbrev ink2ForcedBatchMaxW1540 : Nat := 7
abbrev ink2ForcedBatchMinW1540 : Nat := 3
abbrev ink2Df2Window1541 : Nat := 2048
abbrev ink2Df2Block1541 : Nat := 8

-- ============================================================================
-- 1. `#1540` Pure Specs & LowRustIR Functions
-- ============================================================================

def ink2ForcedPrefixBatchEligible1540
    (enabled forcingActive inThinking hasBudget noNormalContender : Bool) (stepMode : Nat) : Bool :=
  enabled && forcingActive && !inThinking && !hasBudget && noNormalContender && decide (stepMode = 4)

def ink2ForcedPrefixBatchWidth1540
    (fLen remOut remCtx extraRows : Nat) : Nat :=
  let raw := min ink2ForcedBatchMaxW1540
    (min fLen (min remOut (min remCtx (1 + extraRows))))
  if ink2ForcedBatchMinW1540 ≤ raw then raw else 1

def ink2ForcedPrefixContinueNextRow1540
    (stillLive nextRowExists rawIsCtrl curMatchesNext stillMode4 sameForbid inThinking : Bool) : Bool :=
  stillLive && nextRowExists && !rawIsCtrl && curMatchesNext && stillMode4 && sameForbid && !inThinking

def ink2ForcedPrefixKeepRows1540 (consumed width : Nat) : Nat :=
  min (max 1 consumed) width

def irInk2ForcedPrefixBatchEligible1540Expr : BoolExpr :=
  .and (.var "enabled")
    (.and (.var "forcing_active")
      (.and (.not (.var "in_thinking"))
        (.and (.not (.var "has_budget"))
          (.and (.var "no_normal_contender") (.eq (.var "step_mode") (.lit 4))))))

def irInk2ForcedPrefixBatchEligible1540Fn : FnDecl :=
  { name := "ink2_forced_prefix_batch_eligible_1540_ir"
    doc := "SSOT #1540: eligible for forced-prefix spare-row batching iff enabled && NamedFunction mode 4 && post-thinking && no thinking budget && no normal chat slot contending in round."
    params :=
      [ ("enabled", .bool)
      , ("forcing_active", .bool)
      , ("in_thinking", .bool)
      , ("has_budget", .bool)
      , ("no_normal_contender", .bool)
      , ("step_mode", .u64) ]
    body := .retBool irInk2ForcedPrefixBatchEligible1540Expr }

def irInk2ForcedPrefixBatchWidth1540Expr : U64Expr :=
  .letU64 "raw"
    (.min (.lit ink2ForcedBatchMaxW1540)
      (.min (.var "f_len")
        (.min (.var "rem_out")
          (.min (.var "rem_ctx") (.satAdd (.lit 1) (.var "extra_rows"))))))
    (.ite (.le (.lit ink2ForcedBatchMinW1540) (.var "raw")) (.var "raw") (.lit 1))

def irInk2ForcedPrefixBatchWidth1540Fn : FnDecl :=
  { name := "ink2_forced_prefix_batch_width_1540_ir"
    doc := "SSOT #1540: compute bounded forced-prefix verify width w in {1, 3..7}."
    params :=
      [ ("f_len", .u64)
      , ("rem_out", .u64)
      , ("rem_ctx", .u64)
      , ("extra_rows", .u64) ]
    body := .retU64 irInk2ForcedPrefixBatchWidth1540Expr }

def irInk2ForcedPrefixContinueNextRow1540Expr : BoolExpr :=
  .and (.var "still_live")
    (.and (.var "next_row_exists")
      (.and (.not (.var "raw_is_ctrl"))
        (.and (.var "cur_matches_next")
          (.and (.var "still_mode4")
            (.and (.var "same_forbid") (.not (.var "in_thinking")))))))

def irInk2ForcedPrefixContinueNextRow1540Fn : FnDecl :=
  { name := "ink2_forced_prefix_continue_next_row_1540_ir"
    doc := "SSOT #1540: continue forced-prefix verify consumption to row r+1 iff live, non-control pred, post-replace cur == run[r+1], still mode 4."
    params :=
      [ ("still_live", .bool)
      , ("next_row_exists", .bool)
      , ("raw_is_ctrl", .bool)
      , ("cur_matches_next", .bool)
      , ("still_mode4", .bool)
      , ("same_forbid", .bool)
      , ("in_thinking", .bool) ]
    body := .retBool irInk2ForcedPrefixContinueNextRow1540Expr }

def irInk2ForcedPrefixKeepRows1540Expr : U64Expr :=
  .min (.max (.lit 1) (.var "consumed")) (.var "width")

def irInk2ForcedPrefixKeepRows1540Fn : FnDecl :=
  { name := "ink2_forced_prefix_keep_rows_1540_ir"
    doc := "SSOT #1540: exact committed row count clamped to [1, width] for commit_verify_round."
    params := [("consumed", .u64), ("width", .u64)]
    body := .retU64 irInk2ForcedPrefixKeepRows1540Expr }

theorem ink2_forced_width_bounds_1540 (fLen remOut remCtx extraRows : Nat) :
    let w := ink2ForcedPrefixBatchWidth1540 fLen remOut remCtx extraRows
    w = 1 ∨
      (3 ≤ w ∧ w ≤ 7 ∧ w ≤ fLen ∧ w ≤ remOut ∧ w ≤ remCtx ∧ w ≤ 1 + extraRows) := by
  dsimp only [ink2ForcedPrefixBatchWidth1540, ink2ForcedBatchMaxW1540, ink2ForcedBatchMinW1540]
  by_cases h : 3 ≤ min 7 (min fLen (min remOut (min remCtx (1 + extraRows))))
  · simp only [h, ite_true]
    right
    exact ⟨trivial, by omega, by omega, by omega, by omega, by omega⟩
  · simp only [h, ite_false]
    left
    trivial

theorem ink2_forced_keep_exact_1540 (consumed width : Nat)
    (hLo : 1 ≤ consumed) (hHi : consumed ≤ width) :
    ink2ForcedPrefixKeepRows1540 consumed width = consumed := by
  dsimp only [ink2ForcedPrefixKeepRows1540]
  omega

theorem ink2_forced_eligible_excludes_non_mode4_1540
    (enabled forcingActive inThinking hasBudget noNormalContender : Bool) :
    ink2ForcedPrefixBatchEligible1540 enabled forcingActive inThinking hasBudget noNormalContender 0 = false ∧
    ink2ForcedPrefixBatchEligible1540 enabled forcingActive inThinking hasBudget noNormalContender 2 = false ∧
    ink2ForcedPrefixBatchEligible1540 enabled forcingActive true hasBudget noNormalContender 4 = false ∧
    ink2ForcedPrefixBatchEligible1540 enabled forcingActive inThinking true noNormalContender 4 = false ∧
    ink2ForcedPrefixBatchEligible1540 enabled forcingActive inThinking hasBudget false 4 = false := by
  cases enabled <;> cases forcingActive <;> cases inThinking <;> cases hasBudget <;> cases noNormalContender <;> decide

theorem ir_ink2_forced_eligible_equiv_1540 (env : Env) :
    evalBool env irInk2ForcedPrefixBatchEligible1540Expr =
      ink2ForcedPrefixBatchEligible1540
        (env.boolVal "enabled") (env.boolVal "forcing_active")
        (env.boolVal "in_thinking") (env.boolVal "has_budget")
        (env.boolVal "no_normal_contender") (env.u64Val "step_mode") := by
  simp [evalBool, evalU64, u64MaxNat, irInk2ForcedPrefixBatchEligible1540Expr,
    ink2ForcedPrefixBatchEligible1540, Bool.and_assoc]

theorem ir_ink2_forced_continue_equiv_1540 (env : Env) :
    evalBool env irInk2ForcedPrefixContinueNextRow1540Expr =
      ink2ForcedPrefixContinueNextRow1540
        (env.boolVal "still_live") (env.boolVal "next_row_exists")
        (env.boolVal "raw_is_ctrl") (env.boolVal "cur_matches_next")
        (env.boolVal "still_mode4") (env.boolVal "same_forbid") (env.boolVal "in_thinking") := by
  simp [evalBool, irInk2ForcedPrefixContinueNextRow1540Expr,
    ink2ForcedPrefixContinueNextRow1540, Bool.and_assoc]

-- ============================================================================
-- 2. `#1541` Fractional Prefill DFlash-2 Skip & Remaining-Window Resume Check
-- ============================================================================

/-- Baseline `#1524` keep formula (`0` when `use_b2 && o >= 2048`, else `min(m, 2048 - i)`). -/
def ink2Df2KeepBaseline1541 (m i o : Nat) (useB2 : Bool) : Nat :=
  if useB2 && decide (ink2Df2Window1541 ≤ o) then 0
  else min m (ink2Df2Window1541 - i)

/-- `#1541` 8-row-aligned skip count `s` (`s0 <= s <= u <= m`). -/
def ink2Df2Skip1541 (m i o : Nat) (useB2 enableFrac : Bool) : Nat :=
  let keep0 := ink2Df2KeepBaseline1541 m i o useB2
  let s0 := m - keep0
  let total := m + i + o
  let u := min m (total - ink2Df2Window1541)
  if useB2 && enableFrac && decide (0 < o) && decide (o < ink2Df2Window1541) then
    if u = m then m
    else if s0 < u then s0 + ink2Df2Block1541 * ((u - s0) / ink2Df2Block1541)
    else s0
  else
    s0

def ink2PrefillDf2KeepTail1541 (m i o : Nat) (useB2 enableFrac : Bool) : Nat :=
  m - ink2Df2Skip1541 m i o useB2 enableFrac

def ink2Df2IncompleteReuseOk1541
    (ringComplete : Bool) (gpuPos df2CtxEnd df2Lo reuseLen newPromptLen : Nat) : Bool :=
  decide (0 < reuseLen) &&
  decide (reuseLen < newPromptLen) &&
  decide (gpuPos = reuseLen) &&
  decide (df2CtxEnd = reuseLen) &&
  decide (df2Lo ≤ df2CtxEnd) &&
  (ringComplete || decide (df2Lo ≤ newPromptLen - ink2Df2Window1541))

def irInk2PrefillDf2KeepTail1541Expr : U64Expr :=
  .letU64 "keep0"
    (.ite (.and (.var "use_b2") (.le (.lit ink2Df2Window1541) (.var "o")))
      (.lit 0)
      (.min (.var "m") (.satSub (.lit ink2Df2Window1541) (.var "i"))))
    (.letU64 "s0" (.satSub (.var "m") (.var "keep0"))
      (.letU64 "u"
        (.min (.var "m")
          (.satSub (.satAdd (.satAdd (.var "m") (.var "i")) (.var "o")) (.lit ink2Df2Window1541)))
        (.ite
          (.and (.var "use_b2")
            (.and (.var "enable_frac")
              (.and (.lt (.lit 0) (.var "o")) (.lt (.var "o") (.lit ink2Df2Window1541)))))
          (.ite (.eq (.var "u") (.var "m"))
            (.lit 0)
            (.ite (.lt (.var "s0") (.var "u"))
              (.satSub (.var "m")
                (.satAdd (.var "s0")
                  (.satMul (.lit ink2Df2Block1541)
                    (.div (.satSub (.var "u") (.var "s0")) (.lit ink2Df2Block1541)))))
              (.var "keep0")))
          (.var "keep0"))))

def irInk2PrefillDf2KeepTail1541Fn : FnDecl :=
  { name := "ink2_prefill_df2_keep_tail_1541_ir"
    doc := "SSOT #1541: 8-row block-aligned fractional DFlash-2 prefill keep_tail skipping strictly out-of-window rows."
    params :=
      [ ("m", .u64)
      , ("i", .u64)
      , ("o", .u64)
      , ("use_b2", .bool)
      , ("enable_frac", .bool) ]
    body := .retU64 irInk2PrefillDf2KeepTail1541Expr }

def irInk2Df2IncompleteReuseOk1541Expr : BoolExpr :=
  .and (.lt (.lit 0) (.var "reuse_len"))
    (.and (.lt (.var "reuse_len") (.var "new_prompt_len"))
      (.and (.eq (.var "gpu_pos") (.var "reuse_len"))
        (.and (.eq (.var "df2_ctx_end") (.var "reuse_len"))
          (.and (.le (.var "df2_lo") (.var "df2_ctx_end"))
            (.or (.var "ring_complete")
              (.le (.var "df2_lo") (.satSub (.var "new_prompt_len") (.lit ink2Df2Window1541))))))))

def irInk2Df2IncompleteReuseOk1541Fn : FnDecl :=
  { name := "ink2_df2_incomplete_reuse_ok_1541_ir"
    doc := "SSOT #1541: authorize partial-ring sticky-slot resume iff gpu_pos==ctx_end==reuse_len, lo<=ctx_end, and lo<=new_prompt_len-2048."
    params :=
      [ ("ring_complete", .bool)
      , ("gpu_pos", .u64)
      , ("df2_ctx_end", .u64)
      , ("df2_lo", .u64)
      , ("reuse_len", .u64)
      , ("new_prompt_len", .u64) ]
    body := .retBool irInk2Df2IncompleteReuseOk1541Expr }

theorem ink2_frac_skip_never_clobbers_window_1541
    (m i o : Nat) (useB2 enableFrac : Bool) :
    ink2Df2Skip1541 m i o useB2 enableFrac ≤ m ∧
    ink2PrefillDf2KeepTail1541 m i o useB2 enableFrac ≤ ink2Df2KeepBaseline1541 m i o useB2 := by
  dsimp only [ink2PrefillDf2KeepTail1541, ink2Df2Skip1541, ink2Df2KeepBaseline1541,
    ink2Df2Window1541, ink2Df2Block1541]
  split
  · split
    · omega
    · split <;> split <;> omega
  · omega

theorem ink2_frac_skip_never_exceeds_out_of_window_1541
    (m i o : Nat) (hOut : 0 < o) (hLt : o < ink2Df2Window1541)
    (hWin : ink2Df2Window1541 ≤ m + i + o) :
    ink2Df2Skip1541 m i o true true ≤ min m ((m + i + o) - ink2Df2Window1541) := by
  have hKeep0 : ink2Df2KeepBaseline1541 m i o true = min m (2048 - i) := by
    dsimp only [ink2Df2KeepBaseline1541, ink2Df2Window1541] at hLt ⊢
    have hNotGe : ¬ (2048 ≤ o) := by omega
    simp [hNotGe]
  dsimp only [ink2Df2Skip1541, ink2Df2Window1541, ink2Df2Block1541] at *
  rw [hKeep0]
  simp only [hOut, hLt, decide_true, Bool.and_true, ite_true]
  split
  · omega
  · split <;> omega

theorem ink2_frac_concrete_table_1541 :
    ink2PrefillDf2KeepTail1541 2048 0 1024 true true = 1024 ∧
    ink2PrefillDf2KeepTail1541 2048 0 2047 true true = 8 ∧
    ink2PrefillDf2KeepTail1541 2048 0 2048 true true = 0 ∧
    ink2Df2Skip1541 2048 0 2047 true true = 2040 ∧
    ink2Df2IncompleteReuseOk1541 false 2048 2048 2040 2048 4095 = true ∧
    ink2Df2IncompleteReuseOk1541 false 2048 2048 2040 2048 4088 = true ∧
    ink2Df2IncompleteReuseOk1541 false 2048 2048 2040 2048 4087 = false ∧
    ink2Df2IncompleteReuseOk1541 false 2048 2048 2048 2048 4096 = true ∧
    ink2Df2IncompleteReuseOk1541 false 2048 2048 2048 2048 4095 = false := by
  decide

theorem ir_ink2_df2_incomplete_reuse_ok_equiv_1541
    (ringComplete : Bool) (gpuPos df2CtxEnd df2Lo reuseLen newPromptLen : Nat) :
    evalBool
      { u64Val := fun k =>
          if k == "gpu_pos" then gpuPos
          else if k == "df2_ctx_end" then df2CtxEnd
          else if k == "df2_lo" then df2Lo
          else if k == "reuse_len" then reuseLen
          else if k == "new_prompt_len" then newPromptLen
          else 0
        boolVal := fun k =>
          if k == "ring_complete" then ringComplete else false }
      irInk2Df2IncompleteReuseOk1541Expr =
      ink2Df2IncompleteReuseOk1541 ringComplete gpuPos df2CtxEnd df2Lo reuseLen newPromptLen := by
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have h2048 : Nat.min u64MaxNat 2048 = 2048 := by decide
  cases ringComplete <;>
    simp [evalBool, evalU64, h0, h2048, irInk2Df2IncompleteReuseOk1541Expr,
      ink2Df2IncompleteReuseOk1541, Bool.and_assoc]

def inkling2ForcedPrefixAndFracPrefill1540_1541Fns : List FnDecl :=
  [ irInk2ForcedPrefixBatchEligible1540Fn
  , irInk2ForcedPrefixBatchWidth1540Fn
  , irInk2ForcedPrefixContinueNextRow1540Fn
  , irInk2ForcedPrefixKeepRows1540Fn
  , irInk2PrefillDf2KeepTail1541Fn
  , irInk2Df2IncompleteReuseOk1541Fn ]

end LeanSonic.Proofs.Inkling2ForcedPrefixAndFracPrefill1540_1541
