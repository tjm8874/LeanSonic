/-
  LeanSonic — Serving Channel Hardening SSOT (`#1275`, `#1276`)
  ============================================================================
  Clean-room Lean 4 LowRustIR formalization for:
    1. Issue `#1276` (`ThinkTagStreamParser` / `QwenChannelDecoder`):
       - Token-ID authoritative mode blocks text-scanned `</think>` closes from
         normal BPE tokens (only explicit `QWEN_TOK_THINK_CLOSE` closes).
       - Fallback text mode blocks `</think>` closes inside markdown fenced code
         blocks (`` ``` `` / `~~~`) and non-adjacent open inline code spans
         (`` `<think> and </think>` ``) while preserving `#585`/`#714` sticky
         boundaries (`` `code`</think>`answer` ``).
    2. Issue `#1275` (`Muse-Glimmer-1.5` `ReasoningBudgetGuard` & `to=self` lock):
       - Once `budget_closed = true`, `MgChannelDecoder` can never re-enter
         `MgChannelState::Reasoning` (`1`), even on `to=self<|message|>`.
       - When `budget_closed = false`, the transition is bit-identical (`0-ULP`)
         to `mg_channel_next_state_with_bare_1261_ir`.
       - Speculative draft acceptance cap under active reasoning budget.
-/

import LeanSonic.Core.LowRustIR
import LeanSonic.Proofs.MuseGlimmerSsot1236

namespace LeanSonic.Proofs.ServingHardening1275_1276

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.LowRustIR
open LeanSonic.Proofs.MuseGlimmerSsot1236

-- ============================================================================
-- 1. `#1276` ThinkTagStreamParser / QwenChannelDecoder LowRustIR
-- ============================================================================

def irThinkTextCloseAllowed1276Expr : BoolExpr :=
  .and (.not (.var "token_id_authoritative"))
    (.and (.not (.var "in_fenced_code")) (.not (.var "in_inline_code")))

def irThinkTextCloseAllowed1276Fn : FnDecl :=
  { name := "think_text_close_allowed_1276_ir"
    doc := "SSOT #1276: allow text-scanned `</think>` close only when not in token-ID authoritative mode and outside fenced/inline code."
    params :=
      [ ("token_id_authoritative", .bool)
      , ("in_fenced_code", .bool)
      , ("in_inline_code", .bool) ]
    body := .retBool irThinkTextCloseAllowed1276Expr }

def irThinkFenceToggle1276Expr : BoolExpr :=
  .ite
    (.and (.le (.lit 3) (.var "run_len"))
      (.or (.eq (.var "run_ch") (.lit 96)) (.eq (.var "run_ch") (.lit 126))))
    (.ite (.not (.var "in_fenced"))
      (.lit true)
      (.not (.eq (.var "run_ch") (.var "fence_ch"))))
    (.var "in_fenced")

def irThinkFenceToggle1276Fn : FnDecl :=
  { name := "think_fence_toggle_1276_ir"
    doc := "SSOT #1276: markdown fenced code block (``` or ~~~) transition on committed fence run."
    params :=
      [ ("in_fenced", .bool)
      , ("fence_ch", .u64)
      , ("run_ch", .u64)
      , ("run_len", .u64) ]
    body := .retBool irThinkFenceToggle1276Expr }

def irThinkInlineCodeToggle1276Expr : BoolExpr :=
  .ite (.var "in_fenced")
    (.lit false)
    (.ite (.and (.eq (.var "run_ch") (.lit 96)) (.eq (.var "run_len") (.lit 1)))
      (.not (.var "in_inline"))
      (.var "in_inline"))

def irThinkInlineCodeToggle1276Fn : FnDecl :=
  { name := "think_inline_code_toggle_1276_ir"
    doc := "SSOT #1276: inline backtick code span parity transition outside fenced code blocks."
    params :=
      [ ("in_inline", .bool)
      , ("in_fenced", .bool)
      , ("run_ch", .u64)
      , ("run_len", .u64) ]
    body := .retBool irThinkInlineCodeToggle1276Expr }

-- ============================================================================
-- 2. `#1275` Muse-Glimmer ReasoningBudgetGuard & Non-Reentry LowRustIR
-- ============================================================================

def irMgChannelNextStateWithBudget1275Expr : U64Expr :=
  .ite
    (.or (.eq (.var "tok") (.lit mgTokStart1236)) (.eq (.var "tok") (.lit mgTokEom1236)))
    (.lit mgChHeader1236)
    (.ite (.var "budget_closed")
      (.ite (.eq (.var "tok") (.lit mgTokMessage1236))
        (.ite (.or (.eq (.var "cur_state") (.lit mgChHeader1236)) (.var "bare_matched"))
          (.lit mgChVisible1236)
          (.ite (.eq (.var "cur_state") (.lit mgChReasoning1236))
            (.lit mgChVisible1236)
            (.var "cur_state")))
        (.ite (.eq (.var "cur_state") (.lit mgChReasoning1236))
          (.lit mgChVisible1236)
          (.var "cur_state")))
      (.ite (.eq (.var "tok") (.lit mgTokMessage1236))
        (.ite (.eq (.var "cur_state") (.lit mgChHeader1236))
          (.ite (.var "header_is_self") (.lit mgChReasoning1236) (.lit mgChVisible1236))
          (.ite (.var "bare_matched")
            (.ite (.var "bare_is_self") (.lit mgChReasoning1236) (.lit mgChVisible1236))
            (.var "cur_state")))
        (.var "cur_state")))

def irMgChannelNextStateWithBudget1275Fn : FnDecl :=
  { name := "mg_channel_next_state_with_budget_1275_ir"
    doc := "SSOT #1275: MgChannelDecoder transition locking out `to=self` Reasoning re-entry once `budget_closed` is true."
    params :=
      [ ("cur_state", .u64)
      , ("tok", .u64)
      , ("header_is_self", .bool)
      , ("bare_matched", .bool)
      , ("bare_is_self", .bool)
      , ("budget_closed", .bool) ]
    body := .retU64 irMgChannelNextStateWithBudget1275Expr }

def irMgBudgetAcceptCap1275Expr : U64Expr :=
  .ite (.and (.var "has_budget") (.var "in_reasoning"))
    (.min (.var "batch_len") (.var "rem_thinking"))
    (.var "batch_len")

def irMgBudgetAcceptCap1275Fn : FnDecl :=
  { name := "mg_budget_accept_cap_1275_ir"
    doc := "SSOT #1275: clamp speculative acceptance count to remaining reasoning budget while in Reasoning state."
    params :=
      [ ("batch_len", .u64)
      , ("has_budget", .bool)
      , ("rem_thinking", .u64)
      , ("in_reasoning", .bool) ]
    body := .retU64 irMgBudgetAcceptCap1275Expr }

def servingHardening1275_1276Fns : List FnDecl :=
  [ irThinkTextCloseAllowed1276Fn
  , irThinkFenceToggle1276Fn
  , irThinkInlineCodeToggle1276Fn
  , irMgChannelNextStateWithBudget1275Fn
  , irMgBudgetAcceptCap1275Fn ]

-- ============================================================================
-- 3. Formal Safety & Equivalence Theorems (`0 sorry`, `0` custom axioms)
-- ============================================================================

theorem ir_think_text_close_blocked_when_token_id_auth_1276 (env : Env)
    (hAuth : env.boolVal "token_id_authoritative" = true) :
    evalBool env irThinkTextCloseAllowed1276Expr = false := by
  simp [irThinkTextCloseAllowed1276Expr, evalBool, hAuth]

theorem ir_think_text_close_blocked_in_fenced_code_1276 (env : Env)
    (hFence : env.boolVal "in_fenced_code" = true) :
    evalBool env irThinkTextCloseAllowed1276Expr = false := by
  simp [irThinkTextCloseAllowed1276Expr, evalBool, hFence]

theorem ir_think_text_close_blocked_in_inline_code_1276 (env : Env)
    (hInline : env.boolVal "in_inline_code" = true) :
    evalBool env irThinkTextCloseAllowed1276Expr = false := by
  simp [irThinkTextCloseAllowed1276Expr, evalBool, hInline]

theorem ir_think_text_close_allowed_outside_code_1276 (env : Env)
    (hAuth : env.boolVal "token_id_authoritative" = false)
    (hFence : env.boolVal "in_fenced_code" = false)
    (hInline : env.boolVal "in_inline_code" = false) :
    evalBool env irThinkTextCloseAllowed1276Expr = true := by
  simp [irThinkTextCloseAllowed1276Expr, evalBool, hAuth, hFence, hInline]

theorem ir_think_fence_opens_and_closes_1276 (env : Env)
    (hLen : 3 ≤ env.u64Val "run_len")
    (hBacktick : env.u64Val "run_ch" = 96) :
    evalBool env irThinkFenceToggle1276Expr =
      (if !env.boolVal "in_fenced" then true else !decide (96 = env.u64Val "fence_ch")) := by
  simp only [irThinkFenceToggle1276Expr, evalBool, evalU64, hBacktick, u64MaxNat]
  have h1 : decide (3 ≤ env.u64Val "run_len") = true := decide_eq_true hLen
  cases hf : env.boolVal "in_fenced" <;> simp [h1]

theorem ir_mg_channel_budget_closed_never_reasoning_1275 (env : Env)
    (hClosed : env.boolVal "budget_closed" = true) :
    evalU64 env irMgChannelNextStateWithBudget1275Expr ≠ mgChReasoning1236 := by
  simp [irMgChannelNextStateWithBudget1275Expr, evalU64, evalBool, hClosed,
    mgChHeader1236, mgChReasoning1236, mgChVisible1236,
    mgTokStart1236, mgTokEom1236, mgTokMessage1236, u64MaxNat]
  repeat (split <;> try omega)

theorem ir_mg_channel_budget_open_equiv_1261 (env : Env)
    (hOpen : env.boolVal "budget_closed" = false) :
    evalU64 env irMgChannelNextStateWithBudget1275Expr =
      evalU64 env (match irMgChannelNextStateWithBare1261Fn.body with
        | .retU64 e => e | .retBool _ => .lit 0) := by
  simp [irMgChannelNextStateWithBudget1275Expr, irMgChannelNextStateWithBare1261Fn,
    evalU64, evalBool, hOpen]

theorem ir_mg_channel_budget_state_valid_1275 (env : Env)
    (hCur : env.u64Val "cur_state" ≤ mgChVisible1236) :
    evalU64 env irMgChannelNextStateWithBudget1275Expr ≤ mgChVisible1236 := by
  simp [irMgChannelNextStateWithBudget1275Expr, evalU64, evalBool,
    mgChHeader1236, mgChReasoning1236, mgChVisible1236,
    mgTokStart1236, mgTokEom1236, mgTokMessage1236, u64MaxNat] at hCur ⊢
  repeat (split <;> try omega)

theorem ir_mg_budget_accept_cap_bounded_1275 (env : Env)
    (hHas : env.boolVal "has_budget" = true)
    (hRea : env.boolVal "in_reasoning" = true) :
    evalU64 env irMgBudgetAcceptCap1275Expr ≤ env.u64Val "rem_thinking" ∧
    evalU64 env irMgBudgetAcceptCap1275Expr ≤ env.u64Val "batch_len" := by
  simp only [irMgBudgetAcceptCap1275Expr, evalU64, evalBool, hHas, hRea, Nat.min_def]
  by_cases h : env.u64Val "batch_len" ≤ env.u64Val "rem_thinking" <;> simp [h] <;> omega

theorem ir_mg_budget_accept_cap_unbounded_1275 (env : Env)
    (hNo : env.boolVal "has_budget" = false) :
    evalU64 env irMgBudgetAcceptCap1275Expr = env.u64Val "batch_len" := by
  simp [irMgBudgetAcceptCap1275Expr, evalU64, evalBool, hNo]

end LeanSonic.Proofs.ServingHardening1275_1276
