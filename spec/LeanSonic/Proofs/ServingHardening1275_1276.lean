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

def irServingResponseFormatAdmit1352Expr : BoolExpr :=
  .or (.not (.var "has_response_format")) (.var "backend_supports_grammar")

def irServingResponseFormatAdmit1352Fn : FnDecl :=
  { name := "serving_response_format_admit_1352_ir"
    doc := "SSOT #1352: fail-closed admission gate — reject response_format with HTTP 400 unless backend enforces CompiledGrammar."
    params :=
      [ ("has_response_format", .bool)
      , ("backend_supports_grammar", .bool) ]
    body := .retBool irServingResponseFormatAdmit1352Expr }

def irServingToolsInjectActive1352Expr : BoolExpr :=
  .and (.var "has_tools") (.not (.var "tool_choice_none"))

def irServingToolsInjectActive1352Fn : FnDecl :=
  { name := "serving_tools_inject_active_1352_ir"
    doc := "SSOT #1352: inject OpenAI req.tools declarations into system prompt iff tools are non-empty and tool_choice != none."
    params :=
      [ ("has_tools", .bool)
      , ("tool_choice_none", .bool) ]
    body := .retBool irServingToolsInjectActive1352Expr }

-- ============================================================================
-- 2b. `#1367` Mistral-5 / NemoChonk Tekken v15 Tool-Call Channel & Prefix-Safe System SSOT
-- ============================================================================

def ncTekkenTokAvailableTools1367 : Nat := 5
def ncTekkenTokAvailableToolsEnd1367 : Nat := 6
def ncTekkenTokToolResults1367 : Nat := 7
def ncTekkenTokToolResultsEnd1367 : Nat := 8
def ncTekkenTokToolCalls1367 : Nat := 9
def ncTekkenTokArgs1367 : Nat := 32
def ncTekkenTokCallId1367 : Nat := 33
def ncTekkenTokThink1367 : Nat := 34
def ncTekkenTokThinkEnd1367 : Nat := 35
def ncTekkenNumSpecial1367 : Nat := 1000

def ncChVisible1367 : Nat := 0
def ncChReasoning1367 : Nat := 1
def ncChToolName1367 : Nat := 2
def ncChToolArgs1367 : Nat := 3

def irNcInlineSystemRole1367Expr : BoolExpr :=
  .and (.var "is_system_role") (.var "seen_non_system")

def irNcInlineSystemRole1367Fn : FnDecl :=
  { name := "nc_inline_system_role_1367_ir"
    doc := "SSOT #1367: keep mid-conversation system/developer turns inline as [INST] once any non-system turn has appeared, preserving leading TOK_SYS Prefix Reuse."
    params :=
      [ ("is_system_role", .bool)
      , ("seen_non_system", .bool) ]
    body := .retBool irNcInlineSystemRole1367Expr }

def irNcChannelNextState1367Expr : U64Expr :=
  .ite (.eq (.var "tok") (.lit ncTekkenTokThink1367))
    (.lit ncChReasoning1367)
    (.ite (.eq (.var "tok") (.lit ncTekkenTokThinkEnd1367))
      (.lit ncChVisible1367)
      (.ite
        (.and (.var "tools_active")
          (.and (.lt (.lit 0) (.var "tok_tool_calls"))
            (.eq (.var "tok") (.var "tok_tool_calls"))))
        (.lit ncChToolName1367)
        (.ite
          (.and (.eq (.var "cur_state") (.lit ncChToolName1367))
            (.and (.lt (.lit 0) (.var "tok_args"))
              (.eq (.var "tok") (.var "tok_args"))))
          (.lit ncChToolArgs1367)
          (.var "cur_state"))))

def irNcChannelNextState1367Fn : FnDecl :=
  { name := "nc_channel_next_state_1367_ir"
    doc := "SSOT #1367: token-ID-only Tekken v15 channel state transition (0=Visible, 1=Reasoning, 2=ToolName, 3=ToolArgs), immune to ordinary BPE literal strings."
    params :=
      [ ("cur_state", .u64)
      , ("tok", .u64)
      , ("tok_tool_calls", .u64)
      , ("tok_args", .u64)
      , ("tools_active", .bool) ]
    body := .retU64 irNcChannelNextState1367Expr }

def irNcFinishReasonToolCalls1367Expr : BoolExpr :=
  .lt (.lit 0) (.var "tool_calls_count")

def irNcFinishReasonToolCalls1367Fn : FnDecl :=
  { name := "nc_finish_reason_tool_calls_1367_ir"
    doc := "SSOT #1367: select FinishReason::ToolCalls iff extracted tool_calls_json count > 0."
    params := [("tool_calls_count", .u64)]
    body := .retBool irNcFinishReasonToolCalls1367Expr }

-- ============================================================================
-- 2c. `#1368` NemoChonk Grammar Constrained GPU Argmax Short-Circuit (1 MiB -> 1 KiB)
-- ============================================================================

def ncArgmaxVocab1368 : Nat := 262144
def ncArgmaxBlockElems1368 : Nat := 1024
def ncArgmaxBlocks1368 : Nat := 256
def ncF32ExpDiv1368 : Nat := 8388608   -- 2^23
def ncF32ExpMod1368 : Nat := 256       -- 2^8

def irNcGrammarArgmaxBlockIdx1368Expr : U64Expr :=
  .div (.var "cand_id") (.lit ncArgmaxBlockElems1368)

def irNcGrammarArgmaxBlockIdx1368Fn : FnDecl :=
  { name := "nc_grammar_argmax_block_idx_1368_ir"
    doc := "SSOT #1368: map candidate token ID `cand_id` to its 1024-token `argmax_vals` block index (`cand_id >> 10`)."
    params := [("cand_id", .u64)]
    body := .retU64 irNcGrammarArgmaxBlockIdx1368Expr }

def irNcGrammarFastArgmaxOk1368Expr : BoolExpr :=
  let expExpr : U64Expr := .mod (.div (.var "val_f32_bits") (.lit ncF32ExpDiv1368)) (.lit ncF32ExpMod1368)
  .and (.lt (.var "cand_id") (.var "vocab_size"))
    (.and (.var "is_allowed")
      (.and (.le (.lit 1) expExpr) (.le expExpr (.lit 254))))

def irNcGrammarFastArgmaxOk1368Fn : FnDecl :=
  { name := "nc_grammar_fast_argmax_ok_1368_ir"
    doc := "SSOT #1368: permit 1 KiB GPU argmax short-circuit iff cand_id < vocab_size, grammar allows cand_id, and block max FP32 exponent is finite normal (1..=254, FTZ-safe)."
    params :=
      [ ("cand_id", .u64)
      , ("vocab_size", .u64)
      , ("is_allowed", .bool)
      , ("val_f32_bits", .u64) ]
    body := .retBool irNcGrammarFastArgmaxOk1368Expr }

def servingHardening1275_1276Fns : List FnDecl :=
  [ irThinkTextCloseAllowed1276Fn
  , irThinkFenceToggle1276Fn
  , irThinkInlineCodeToggle1276Fn
  , irMgChannelNextStateWithBudget1275Fn
  , irMgBudgetAcceptCap1275Fn
  , irServingResponseFormatAdmit1352Fn
  , irServingToolsInjectActive1352Fn
  , irNcInlineSystemRole1367Fn
  , irNcChannelNextState1367Fn
  , irNcFinishReasonToolCalls1367Fn
  , irNcGrammarArgmaxBlockIdx1368Fn
  , irNcGrammarFastArgmaxOk1368Fn ]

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

-- ============================================================================
-- 4. `#1352` 5-Model Serving Parity Theorems (`response_format` Fail-Closed & `req.tools`)
-- ============================================================================

theorem ir_serving_response_format_fail_closed_1352 (env : Env)
    (hRf : env.boolVal "has_response_format" = true)
    (hNoGram : env.boolVal "backend_supports_grammar" = false) :
    evalBool env irServingResponseFormatAdmit1352Expr = false := by
  simp [irServingResponseFormatAdmit1352Expr, evalBool, hRf, hNoGram]

theorem ir_serving_response_format_supported_admitted_1352 (env : Env)
    (hGram : env.boolVal "backend_supports_grammar" = true) :
    evalBool env irServingResponseFormatAdmit1352Expr = true := by
  simp [irServingResponseFormatAdmit1352Expr, evalBool, hGram]

theorem ir_serving_response_format_none_always_admitted_1352 (env : Env)
    (hNoRf : env.boolVal "has_response_format" = false) :
    evalBool env irServingResponseFormatAdmit1352Expr = true := by
  simp [irServingResponseFormatAdmit1352Expr, evalBool, hNoRf]

theorem ir_serving_tools_none_blocks_injection_1352 (env : Env)
    (hNone : env.boolVal "tool_choice_none" = true) :
    evalBool env irServingToolsInjectActive1352Expr = false := by
  simp [irServingToolsInjectActive1352Expr, evalBool, hNone]

theorem ir_serving_tools_active_when_present_and_allowed_1352 (env : Env)
    (hTools : env.boolVal "has_tools" = true)
    (hAllow : env.boolVal "tool_choice_none" = false) :
    evalBool env irServingToolsInjectActive1352Expr = true := by
  simp [irServingToolsInjectActive1352Expr, evalBool, hTools, hAllow]

-- ============================================================================
-- 5. `#1367` Mistral-5 / NemoChonk Prefix-Reuse & Tool-Call Channel Theorems
-- ============================================================================

/-- Pure leading-system partition model mirroring `TekkenTokenizer::encode_chat_turns*`:
    each turn is tagged `true` iff it is a `system`/`developer` role. Only the maximal leading
    prefix of `true` entries enters `TOK_SYS ... TOK_SYS_END`; all remaining turns stay in-place. -/
def ncLeadingSystemPrefix1367 : List Bool → List Bool
  | [] => []
  | true :: rest => true :: ncLeadingSystemPrefix1367 rest
  | false :: _ => []

/-- Prefix-Reuse Stability (`#1367` / `basalt#3995`): once any non-system turn (`false`) has
    appeared in `prior`, appending ANY suffix `extra` (including mid-conversation `system` turns
    after `role: "tool"`) leaves `ncLeadingSystemPrefix1367` strictly identical. -/
theorem nc_turn_normalization_prefix_stable_1367 (prior extra : List Bool)
    (hHasNonSys : false ∈ prior) :
    ncLeadingSystemPrefix1367 (prior ++ extra) = ncLeadingSystemPrefix1367 prior := by
  induction prior with
  | nil => simp at hHasNonSys
  | cons b rest ih =>
    cases b with
    | false =>
      simp [ncLeadingSystemPrefix1367]
    | true =>
      have hRest : false ∈ rest := by
        simpa using hHasNonSys
      simp [ncLeadingSystemPrefix1367, ih hRest]

theorem ir_nc_inline_system_role_exact_1367 (env : Env) :
    evalBool env irNcInlineSystemRole1367Expr =
      (env.boolVal "is_system_role" && env.boolVal "seen_non_system") := by
  simp [irNcInlineSystemRole1367Expr, evalBool]

/-- Token-ID Non-Interference (`#1367` / `tessera#4222`): any ordinary BPE token (`tok >= 1000`)
    never triggers a spurious channel transition when special token IDs lie in `< 1000`. -/
theorem ir_nc_channel_ordinary_bpe_no_spurious_transition_1367 (env : Env)
    (hOrd : ncTekkenNumSpecial1367 ≤ env.u64Val "tok")
    (hTc : env.u64Val "tok_tool_calls" < ncTekkenNumSpecial1367)
    (hArgs : env.u64Val "tok_args" < ncTekkenNumSpecial1367) :
    evalU64 env irNcChannelNextState1367Expr = env.u64Val "cur_state" := by
  simp only [ncTekkenNumSpecial1367] at hOrd hTc hArgs
  have h1 : env.u64Val "tok" ≠ 34 := by omega
  have h2 : env.u64Val "tok" ≠ 35 := by omega
  have h3 : env.u64Val "tok" ≠ env.u64Val "tok_tool_calls" := by omega
  have h4 : env.u64Val "tok" ≠ env.u64Val "tok_args" := by omega
  simp [irNcChannelNextState1367Expr, evalU64, evalBool, u64MaxNat,
    ncTekkenTokThink1367, ncTekkenTokThinkEnd1367, h1, h2, h3, h4]

/-- Tool-Call Entry (`#1367` / `TensorFold#11272`, `#11343`): when `tools_active = true` and
    `tok = tok_tool_calls` (distinct from `TOK_THINK`/`TOK_THINK_END`), `nc_channel_next_state_1367_ir`
    transitions deterministically to `ToolName` (`2`) from BOTH `Visible` (omitted `[THINK]`) and
    unclosed `Reasoning`. -/
theorem ir_nc_channel_tool_calls_from_visible_and_unclosed_think_1367 (env : Env)
    (hTools : env.boolVal "tools_active" = true)
    (hPos : 0 < env.u64Val "tok_tool_calls")
    (hNeThink : env.u64Val "tok_tool_calls" ≠ ncTekkenTokThink1367)
    (hNeThinkEnd : env.u64Val "tok_tool_calls" ≠ ncTekkenTokThinkEnd1367)
    (hTok : env.u64Val "tok" = env.u64Val "tok_tool_calls") :
    evalU64 env irNcChannelNextState1367Expr = ncChToolName1367 := by
  simp only [irNcChannelNextState1367Expr, evalU64, evalBool, hTools, hTok, u64MaxNat,
    ncTekkenTokThink1367, ncTekkenTokThinkEnd1367, ncChToolName1367] at hNeThink hNeThinkEnd ⊢
  have h1 : decide (env.u64Val "tok_tool_calls" = 34) = false := decide_eq_false hNeThink
  have h2 : decide (env.u64Val "tok_tool_calls" = 35) = false := decide_eq_false hNeThinkEnd
  have h3 : decide (0 < env.u64Val "tok_tool_calls") = true := decide_eq_true hPos
  simp [h1, h2, h3]

theorem ir_nc_channel_state_bounded_1367 (env : Env)
    (hCur : env.u64Val "cur_state" ≤ ncChToolArgs1367) :
    evalU64 env irNcChannelNextState1367Expr ≤ ncChToolArgs1367 := by
  simp [irNcChannelNextState1367Expr, evalU64, evalBool, u64MaxNat,
    ncChVisible1367, ncChReasoning1367, ncChToolName1367, ncChToolArgs1367] at hCur ⊢
  repeat (split <;> try omega)

theorem ir_nc_finish_reason_tool_calls_iff_nonempty_1367 (env : Env) :
    evalBool env irNcFinishReasonToolCalls1367Expr = true ↔
      0 < env.u64Val "tool_calls_count" := by
  simp [irNcFinishReasonToolCalls1367Expr, evalBool, evalU64]

-- ============================================================================
-- 6. `#1368` NemoChonk Grammar Argmax Short-Circuit Correctness & FTZ Guard Proofs
-- ============================================================================

/-- Tie-broken argmax dominance: candidate `a` beats-or-equals `b` under `(score, smallest-id)`. -/
def ncArgmaxGe1368 (score : Nat → Int) (a b : Nat) : Prop :=
  score b < score a ∨ (score a = score b ∧ a ≤ b)

/-- Subset Argmax Preservation (`#1368`): if `best < V` is the unique global tie-broken maximum
    over `[0..V)` and `allow best = true`, then `best` is also the exact tie-broken maximum over
    every allowed candidate `{i < V | allow i = true}` (independent of subset cardinality). -/
theorem nc_grammar_subset_argmax_exact_1368
    (score : Nat → Int) (allow : Nat → Bool) (V best : Nat)
    (hGlobal : ∀ i, i < V → ncArgmaxGe1368 score best i)
    (hAllowBest : allow best = true) :
    allow best = true ∧ ∀ i, i < V → allow i = true → ncArgmaxGe1368 score best i := by
  exact ⟨hAllowBest, fun i hi _ => hGlobal i hi⟩

theorem ir_nc_grammar_argmax_block_in_bounds_1368 (env : Env)
    (hCand : env.u64Val "cand_id" < ncArgmaxVocab1368) :
    evalU64 env irNcGrammarArgmaxBlockIdx1368Expr < ncArgmaxBlocks1368 := by
  simp [irNcGrammarArgmaxBlockIdx1368Expr, evalU64, u64MaxNat,
    ncArgmaxVocab1368, ncArgmaxBlockElems1368, ncArgmaxBlocks1368] at hCand ⊢
  omega

theorem ir_nc_grammar_fast_argmax_rejects_non_normal_1368 (env : Env)
    (hBadExp :
      (env.u64Val "val_f32_bits" / ncF32ExpDiv1368) % ncF32ExpMod1368 = 0 ∨
      (env.u64Val "val_f32_bits" / ncF32ExpDiv1368) % ncF32ExpMod1368 = 255) :
    evalBool env irNcGrammarFastArgmaxOk1368Expr = false := by
  simp [irNcGrammarFastArgmaxOk1368Expr, evalBool, evalU64, u64MaxNat,
    ncF32ExpDiv1368, ncF32ExpMod1368] at hBadExp ⊢
  rcases hBadExp with h0 | h255 <;> intro _ _ _ <;> omega

theorem ir_nc_grammar_fast_argmax_rejects_disallowed_or_oob_1368 (env : Env)
    (hFail : env.boolVal "is_allowed" = false ∨ env.u64Val "vocab_size" ≤ env.u64Val "cand_id") :
    evalBool env irNcGrammarFastArgmaxOk1368Expr = false := by
  simp [irNcGrammarFastArgmaxOk1368Expr, evalBool, evalU64]
  rcases hFail with hNo | hOob
  · simp [hNo]
  · intro hlt
    exact absurd (of_decide_eq_true hlt) (by omega)

end LeanSonic.Proofs.ServingHardening1275_1276
