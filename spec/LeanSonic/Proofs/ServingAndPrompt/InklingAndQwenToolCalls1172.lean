/-
  LeanSonic — Inkling-2-Mini Omitted-Boundary & Tool-Call Channel State Machine
  + Qwen4 Unclosed-<think> Tool-Call Fail-Closed Recovery (#1172)
  ==============================================================================
  Clean-room formalization of two agentic tool-call boundary fixes:
  1. `InklingChannelState1172` (`Idle | Thinking | VisibleText | ToolCall`):
     - Registers `TOK_CONTENT_TOOL_JSON = 200_005` (`<|content_invoke_tool_json|>`) in
       `inkling2ControlTokenIds` and routes tool-call payloads to a dedicated `.toolCall`
       channel instead of falling into `_ => Idle` and silently dropping the call.
     - Recovers cleanly when the model omits `<|message_model|>` (`200_001`) or
       `<|end_message|>` (`200_010`) before `<|content_text|>`, `<|content_thinking|>`,
       or `<|content_invoke_tool_json|>`, while preserving `#333`/`#809` invariants
       (`forbid_thinking` non-leakage, `answer_complete` anti-double-concatenation,
       zero control-token leakage).
  2. `qwenShouldRecoverReasoningToolCalls1172Spec`:
     - Fail-closed predicate governing OpenAI `tool_calls` recovery from `out.reasoning_content`
       only when `out.text` has no `<tool_call>` and is blank, `out.reasoning_content` ends
       with a closed `</tool_call>` block, and `parse_qwen4_xml_tool_calls` extracts `≥ 1`
       valid `<function=...>` call.
-/

import LeanSonic.Core.LowRustIR
import LeanSonic.Proofs.ServingAndPrompt.SchedulerAndSse

namespace LeanSonic.Proofs.InklingAndQwenToolCalls1172

open LeanSonic.Core.LowRustIR
open LeanSonic.Proofs

/-- Maximum ordinary BPE token ID in `Inkling-2-Mini` (`0..=199_997`). -/
def inklingOrdinaryVocabMax1172 : Nat := 199997

def inklingTokEndoftext1172 : Nat := 199999
def inklingTokMsgModel1172 : Nat := 200001
def inklingTokContentText1172 : Nat := 200004
def inklingTokContentToolJson1172 : Nat := 200005
def inklingTokEndSampling1172 : Nat := 200006
def inklingTokContentThinking1172 : Nat := 200008
def inklingTokEndMessage1172 : Nat := 200010

/-- Extended SSOT `Inkling-2-Mini` control token IDs including `<|content_invoke_tool_json|>`
    (`200_005`), strictly extending the Gate-0-locked `inkling2ControlTokenIds` (`#1172`). -/
def inkling2ControlTokenIdsWithTool1172 : List Nat :=
  [199999, 200000, 200001, 200002, 200003, 200004, 200005, 200006, 200008, 200010]

def isInkling2ControlTokenWithTool1172 (id : Nat) : Bool :=
  decide (id ∈ inkling2ControlTokenIdsWithTool1172)

/-- Active output channel for `Inkling-2-Mini` decoding (`#1172`). -/
inductive InklingChannel1172 where
  | idle
  | thinking
  | visibleText
  | toolCall
  deriving Repr, DecidableEq

def InklingChannel1172.toNat : InklingChannel1172 → Nat
  | .idle => 0
  | .thinking => 1
  | .visibleText => 2
  | .toolCall => 3

/-- Decoder state for `InklingChannelDecoder` (`#1172`). -/
structure InklingChannelState1172 where
  inModelMsg : Bool
  channel : InklingChannel1172
  answerComplete : Bool
  forbidThinking : Bool
  thinkingViolated : Bool
  deriving Repr, DecidableEq

/-- Pure single-token transition returning `(nextState, emittedChannel)` (`#1172`).
    Control tokens (`tokId > 199_997`) ALWAYS return emitted channel `.idle` (zero leakage).
    Omitted `<|message_model|>` / `<|end_message|>` boundaries before channel openers
    (`200_004`, `200_005`, `200_008`) implicitly open the model message and transition
    cleanly while strictly upholding `forbidThinking` and `answerComplete`. -/
def stepInklingChannel1172
    (s : InklingChannelState1172) (tokId : Nat) :
    InklingChannelState1172 × InklingChannel1172 :=
  if tokId == inklingTokEndoftext1172 || tokId == inklingTokEndSampling1172 then
    ({ s with inModelMsg := false, channel := .idle }, .idle)
  else if tokId == inklingTokMsgModel1172 then
    ({ s with inModelMsg := true, channel := .idle }, .idle)
  else if tokId == inklingTokContentThinking1172 then
    if s.answerComplete then
      ({ s with channel := .idle }, .idle)
    else if s.forbidThinking then
      ({ s with thinkingViolated := true, channel := .idle }, .idle)
    else
      ({ s with inModelMsg := true, channel := .thinking }, .idle)
  else if tokId == inklingTokContentText1172 then
    if s.answerComplete then
      ({ s with channel := .idle }, .idle)
    else
      ({ s with inModelMsg := true, channel := .visibleText }, .idle)
  else if tokId == inklingTokContentToolJson1172 then
    ({ s with
        inModelMsg := true,
        channel := .toolCall,
        answerComplete := s.answerComplete || (s.channel == .visibleText) }, .idle)
  else if tokId == inklingTokEndMessage1172 then
    ({ s with
        inModelMsg := false,
        channel := .idle,
        answerComplete := s.answerComplete || (s.channel == .visibleText) }, .idle)
  else if decide (tokId ≤ inklingOrdinaryVocabMax1172) then
    (s, s.channel)
  else
    ({ s with inModelMsg := false, channel := .idle }, .idle)

/-- Multi-token trace execution collecting emitted channels. -/
def runInklingChannelTrace1172
    (s : InklingChannelState1172) : List Nat → InklingChannelState1172 × List InklingChannel1172
  | [] => (s, [])
  | t :: ts =>
      let (s1, em) := stepInklingChannel1172 s t
      let (sf, rest) := runInklingChannelTrace1172 s1 ts
      (sf, em :: rest)

/-- Fail-closed predicate for Qwen4 `<think>`-internal `<tool_call>` recovery (`#1172`). -/
def qwenShouldRecoverReasoningToolCalls1172Spec
    (textHasToolCall textIsBlank reasoningEndsWithCloseTag : Bool)
    (parsedReasoningCount : Nat) : Bool :=
  !textHasToolCall && textIsBlank && reasoningEndsWithCloseTag && decide (0 < parsedReasoningCount)

/-! ## Gate 1 Formal Safety & Omitted-Boundary Recovery Theorems -/

/-- **Theorem 1 (`inkling2_tool_json_is_control_1172`, Issue #1172)**:
    `TOK_CONTENT_TOOL_JSON = 200_005` is an SSOT member of `inkling2ControlTokenIdsWithTool1172`,
    which strictly extends the locked base `inkling2ControlTokenIds` while remaining disjoint from
    the ordinary BPE vocabulary (`< 199_999`). -/
theorem inkling2_tool_json_is_control_1172 :
    isInkling2ControlTokenWithTool1172 inklingTokContentToolJson1172 = true ∧
    (∀ id ∈ inkling2ControlTokenIds, isInkling2ControlTokenWithTool1172 id = true) := by
  decide

theorem inkling2_extended_plain_vocab_disjoint_control_1172 (t : Nat) (h : t < 199999) :
    isInkling2ControlTokenWithTool1172 t = false := by
  unfold isInkling2ControlTokenWithTool1172 inkling2ControlTokenIdsWithTool1172
  simp
  omega

/-- **Theorem 2 (`inkling_forbid_thinking_step_non_leakage_1172`, Issue #1172)**:
    When `forbidThinking = true` and the decoder is not already in `.thinking`, no single token
    can enter `.thinking` or emit to `.thinking`. -/
theorem inkling_forbid_thinking_step_non_leakage_1172
    (s : InklingChannelState1172) (tokId : Nat)
    (hForbid : s.forbidThinking = true)
    (hNotThink : s.channel ≠ .thinking) :
    let res := stepInklingChannel1172 s tokId
    res.1.forbidThinking = true ∧ res.1.channel ≠ .thinking ∧ res.2 ≠ .thinking := by
  unfold stepInklingChannel1172
  repeat (first | split | simp_all)

/-- **Theorem 3 (`inkling_forbid_thinking_trace_non_leakage_1172`, Issue #1172)**:
    Over ANY token sequence `toks`, if `forbidThinking = true` initially (with `channel ≠ .thinking`),
    `.thinking` is NEVER entered and NEVER emitted. -/
theorem inkling_forbid_thinking_trace_non_leakage_1172
    (toks : List Nat) (s : InklingChannelState1172)
    (hForbid : s.forbidThinking = true)
    (hNotThink : s.channel ≠ .thinking) :
    let res := runInklingChannelTrace1172 s toks
    res.1.forbidThinking = true ∧ res.1.channel ≠ .thinking ∧
      (∀ em ∈ res.2, em ≠ .thinking) := by
  induction toks generalizing s with
  | nil =>
      simp [runInklingChannelTrace1172, hForbid, hNotThink]
  | cons t ts ih =>
      have hStep := inkling_forbid_thinking_step_non_leakage_1172 s t hForbid hNotThink
      have hRest := ih (stepInklingChannel1172 s t).1 hStep.1 hStep.2.1
      simp only [runInklingChannelTrace1172]
      refine ⟨hRest.1, hRest.2.1, ?_⟩
      intro em hMem
      rcases List.mem_cons.mp hMem with rfl | hTail
      · exact hStep.2.2
      · exact hRest.2.2 em hTail

/-- **Theorem 4 (`inkling_answer_complete_step_no_double_concat_1172`, Issue #1172)**:
    Once `answerComplete = true` (and `channel ≠ .visibleText`), no token can ever reopen
    `.visibleText` or emit additional visible text bytes (`#333` preserved). -/
theorem inkling_answer_complete_step_no_double_concat_1172
    (s : InklingChannelState1172) (tokId : Nat)
    (hDone : s.answerComplete = true)
    (hNotVis : s.channel ≠ .visibleText) :
    let res := stepInklingChannel1172 s tokId
    res.1.answerComplete = true ∧ res.1.channel ≠ .visibleText ∧ res.2 ≠ .visibleText := by
  unfold stepInklingChannel1172
  repeat (first | split | simp_all)

/-- **Theorem 5 (`inkling_answer_complete_trace_no_double_concat_1172`, Issue #1172)**:
    Inductive trace version of Theorem 4: after `answerComplete = true`, NO subsequent token
    sequence can ever emit `.visibleText`. -/
theorem inkling_answer_complete_trace_no_double_concat_1172
    (toks : List Nat) (s : InklingChannelState1172)
    (hDone : s.answerComplete = true)
    (hNotVis : s.channel ≠ .visibleText) :
    let res := runInklingChannelTrace1172 s toks
    res.1.answerComplete = true ∧ res.1.channel ≠ .visibleText ∧
      (∀ em ∈ res.2, em ≠ .visibleText) := by
  induction toks generalizing s with
  | nil =>
      simp [runInklingChannelTrace1172, hDone, hNotVis]
  | cons t ts ih =>
      have hStep := inkling_answer_complete_step_no_double_concat_1172 s t hDone hNotVis
      have hRest := ih (stepInklingChannel1172 s t).1 hStep.1 hStep.2.1
      simp only [runInklingChannelTrace1172]
      refine ⟨hRest.1, hRest.2.1, ?_⟩
      intro em hMem
      rcases List.mem_cons.mp hMem with rfl | hTail
      · exact hStep.2.2
      · exact hRest.2.2 em hTail

/-- **Theorem 6 (`inkling_special_tokens_never_leak_1172`, Issue #1172)**:
    Every non-ordinary token (`tokId > 199_997`, including all `inkling2ControlTokenIds` and
    `200_005`) strictly emits `.idle` so control tags never leak into text, reasoning, or tool JSON. -/
theorem inkling_special_tokens_never_leak_1172
    (s : InklingChannelState1172) (tokId : Nat)
    (hCtrl : inklingOrdinaryVocabMax1172 < tokId) :
    (stepInklingChannel1172 s tokId).2 = .idle := by
  unfold stepInklingChannel1172
  repeat (first | split | simp_all | omega)

/-- **Theorem 7 (`inkling_omitted_model_header_recovers_1172`, Issue #1172)**:
    When `<|message_model|>` (`200_001`) is omitted from the initial idle state,
    `TOK_CONTENT_TEXT` enters `.visibleText` and `TOK_CONTENT_TOOL_JSON` enters `.toolCall`. -/
theorem inkling_omitted_model_header_recovers_1172
    (forbidThinking : Bool) :
    let init : InklingChannelState1172 :=
      { inModelMsg := false, channel := .idle, answerComplete := false,
        forbidThinking := forbidThinking, thinkingViolated := false }
    (stepInklingChannel1172 init inklingTokContentText1172).1.channel = .visibleText ∧
    (stepInklingChannel1172 init inklingTokContentToolJson1172).1.channel = .toolCall := by
  cases forbidThinking <;> decide

/-- **Theorem 8 (`inkling_omitted_end_message_recovers_tool_call_1172`, Issue #1172)**:
    From ANY state (including `.thinking`, `.visibleText`, or a previous `.toolCall` when
    `<|end_message|>` was omitted), `TOK_CONTENT_TOOL_JSON` enters `.toolCall` with `inModelMsg = true`. -/
theorem inkling_omitted_end_message_recovers_tool_call_1172
    (s : InklingChannelState1172) :
    let res := stepInklingChannel1172 s inklingTokContentToolJson1172
    res.1.channel = .toolCall ∧ res.1.inModelMsg = true ∧ res.2 = .idle := by
  unfold stepInklingChannel1172
  simp [inklingTokContentToolJson1172, inklingTokEndoftext1172, inklingTokEndSampling1172,
    inklingTokMsgModel1172, inklingTokContentThinking1172, inklingTokContentText1172]

/-- **Theorem 9 (`qwen_reasoning_tool_recovery_fail_closed_1172`, Issue #1172)**:
    Reasoning-channel `<tool_call>` recovery is strictly disabled whenever `out.text` already
    contains `<tool_call>` or non-whitespace text, or `out.reasoning` does not end with
    `</tool_call>`, or `parse_qwen4_xml_tool_calls` returns `0` calls. -/
theorem qwen_reasoning_tool_recovery_fail_closed_1172
    (textHasToolCall textIsBlank reasoningEndsWithCloseTag : Bool)
    (parsedReasoningCount : Nat) :
    qwenShouldRecoverReasoningToolCalls1172Spec
      textHasToolCall textIsBlank reasoningEndsWithCloseTag parsedReasoningCount = true ↔
      (textHasToolCall = false ∧ textIsBlank = true ∧
        reasoningEndsWithCloseTag = true ∧ 0 < parsedReasoningCount) := by
  unfold qwenShouldRecoverReasoningToolCalls1172Spec
  cases textHasToolCall <;> cases textIsBlank <;> cases reasoningEndsWithCloseTag <;> simp

/-! ## Layer 2 `LowRustIR` 1-to-1 Codegen & Exact Equivalence Proofs -/

private def tokEq (v : Nat) : BoolExpr := .eq (.var "tok_id") (.lit v)

/-- `LowRustIR` next channel (`0=Idle, 1=Thinking, 2=VisibleText, 3=ToolCall`) for `InklingChannelDecoder`. -/
def irInklingChannelNextChannel1172Fn : FnDecl :=
  { name := "inkling_channel_step_next_channel_1172_ir"
    doc := "Lean-verified Inkling-2-Mini channel state transition (0=Idle,1=Thinking,2=VisibleText,3=ToolCall) with omitted-boundary & 200_005 recovery (#1172)."
    params :=
      [ ("channel", .u64)
      , ("answer_complete", .bool)
      , ("forbid_thinking", .bool)
      , ("tok_id", .u64)
      ]
    body := .retU64 (
      .ite (.or (tokEq inklingTokEndoftext1172) (tokEq inklingTokEndSampling1172)) (.lit 0)
      (.ite (tokEq inklingTokMsgModel1172) (.lit 0)
      (.ite (tokEq inklingTokContentThinking1172)
        (.ite (.or (.var "answer_complete") (.var "forbid_thinking")) (.lit 0) (.lit 1))
      (.ite (tokEq inklingTokContentText1172)
        (.ite (.var "answer_complete") (.lit 0) (.lit 2))
      (.ite (tokEq inklingTokContentToolJson1172) (.lit 3)
      (.ite (tokEq inklingTokEndMessage1172) (.lit 0)
      (.ite (.le (.var "tok_id") (.lit inklingOrdinaryVocabMax1172)) (.var "channel")
      (.lit 0)))))))) }

/-- `LowRustIR` next `in_model_msg` flag for `InklingChannelDecoder`. -/
def irInklingChannelNextInModel1172Fn : FnDecl :=
  { name := "inkling_channel_step_next_in_model_1172_ir"
    doc := "Lean-verified Inkling-2-Mini `in_model_msg` transition supporting omitted `<|message_model|>` (#1172)."
    params :=
      [ ("in_model_msg", .bool)
      , ("answer_complete", .bool)
      , ("forbid_thinking", .bool)
      , ("tok_id", .u64)
      ]
    body := .retBool (
      .ite (.or (tokEq inklingTokEndoftext1172) (tokEq inklingTokEndSampling1172)) (.lit false)
      (.ite (tokEq inklingTokMsgModel1172) (.lit true)
      (.ite (tokEq inklingTokContentThinking1172)
        (.ite (.or (.var "answer_complete") (.var "forbid_thinking")) (.var "in_model_msg") (.lit true))
      (.ite (tokEq inklingTokContentText1172)
        (.ite (.var "answer_complete") (.var "in_model_msg") (.lit true))
      (.ite (tokEq inklingTokContentToolJson1172) (.lit true)
      (.ite (tokEq inklingTokEndMessage1172) (.lit false)
      (.ite (.le (.var "tok_id") (.lit inklingOrdinaryVocabMax1172)) (.var "in_model_msg")
      (.lit false)))))))) }

/-- `LowRustIR` next `answer_complete` flag for `InklingChannelDecoder`. -/
def irInklingChannelNextAnswerComplete1172Fn : FnDecl :=
  { name := "inkling_channel_step_next_answer_complete_1172_ir"
    doc := "Lean-verified Inkling-2-Mini `answer_complete` transition closing VisibleText on `<|end_message|>` or `<|content_invoke_tool_json|>` (#1172)."
    params :=
      [ ("channel", .u64)
      , ("answer_complete", .bool)
      , ("tok_id", .u64)
      ]
    body := .retBool (
      .ite (.or (tokEq inklingTokContentToolJson1172) (tokEq inklingTokEndMessage1172))
        (.or (.var "answer_complete") (.eq (.var "channel") (.lit 2)))
        (.var "answer_complete")) }

/-- `LowRustIR` next `thinking_violated` flag for `InklingChannelDecoder`. -/
def irInklingChannelNextThinkingViolated1172Fn : FnDecl :=
  { name := "inkling_channel_step_next_thinking_violated_1172_ir"
    doc := "Lean-verified Inkling-2-Mini `thinking_violated` flag when `<|content_thinking|>` arrives under `forbid_thinking` (#1172)."
    params :=
      [ ("answer_complete", .bool)
      , ("forbid_thinking", .bool)
      , ("thinking_violated", .bool)
      , ("tok_id", .u64)
      ]
    body := .retBool (
      .or (.var "thinking_violated")
        (.and (tokEq inklingTokContentThinking1172)
          (.and (.not (.var "answer_complete")) (.var "forbid_thinking")))) }

/-- `LowRustIR` emit target channel (`0=None, 1=Thinking, 2=VisibleText, 3=ToolCall`) for `InklingChannelDecoder`. -/
def irInklingChannelEmitTarget1172Fn : FnDecl :=
  { name := "inkling_channel_emit_target_1172_ir"
    doc := "Lean-verified Inkling-2-Mini emitted byte target; strictly 0 (None) for all tokens > 199_997 (#1172)."
    params :=
      [ ("channel", .u64)
      , ("tok_id", .u64)
      ]
    body := .retU64 (
      .ite (.le (.var "tok_id") (.lit inklingOrdinaryVocabMax1172))
        (.var "channel")
        (.lit 0)) }

/-- `LowRustIR` fail-closed predicate for Qwen4 `<think>`-internal `<tool_call>` recovery. -/
def irQwenShouldRecoverReasoningToolCalls1172Fn : FnDecl :=
  { name := "qwen_should_recover_reasoning_tool_calls_1172_ir"
    doc := "Lean-verified fail-closed guard for recovering complete trailing `<tool_call>` blocks from Qwen4 `reasoning_content` when `text` is blank (#1172)."
    params :=
      [ ("text_has_tool_call", .bool)
      , ("text_is_blank", .bool)
      , ("reasoning_ends_with_close_tag", .bool)
      , ("parsed_reasoning_count", .u64)
      ]
    body := .retBool (
      .and (.not (.var "text_has_tool_call"))
        (.and (.var "text_is_blank")
          (.and (.var "reasoning_ends_with_close_tag")
            (.lt (.lit 0) (.var "parsed_reasoning_count"))))) }

/-- **Theorem 10 (`ir_inkling_channel_step_exact_1172`, Issue #1172)**:
    All 5 `LowRustIR` Inkling channel transition functions match `stepInklingChannel1172` bit-for-bit. -/
theorem ir_inkling_channel_step_exact_1172
    (s : InklingChannelState1172) (tokId : Nat) :
    let env : Env :=
      { u64Val := fun name =>
          if name == "channel" then s.channel.toNat
          else if name == "tok_id" then tokId
          else 0
        boolVal := fun name =>
          if name == "in_model_msg" then s.inModelMsg
          else if name == "answer_complete" then s.answerComplete
          else if name == "forbid_thinking" then s.forbidThinking
          else if name == "thinking_violated" then s.thinkingViolated
          else false }
    let res := stepInklingChannel1172 s tokId
    (match irInklingChannelNextChannel1172Fn.body with
      | .retU64 e => evalU64 env e = res.1.channel.toNat
      | _ => False) ∧
    (match irInklingChannelNextInModel1172Fn.body with
      | .retBool e => evalBool env e = res.1.inModelMsg
      | _ => False) ∧
    (match irInklingChannelNextAnswerComplete1172Fn.body with
      | .retBool e => evalBool env e = res.1.answerComplete
      | _ => False) ∧
    (match irInklingChannelNextThinkingViolated1172Fn.body with
      | .retBool e => evalBool env e = res.1.thinkingViolated
      | _ => False) ∧
    (match irInklingChannelEmitTarget1172Fn.body with
      | .retU64 e => evalU64 env e = res.2.toNat
      | _ => False) := by
  dsimp only [irInklingChannelNextChannel1172Fn, irInklingChannelNextInModel1172Fn,
    irInklingChannelNextAnswerComplete1172Fn, irInklingChannelNextThinkingViolated1172Fn,
    irInklingChannelEmitTarget1172Fn, tokEq, stepInklingChannel1172]
  by_cases hEot : tokId = inklingTokEndoftext1172
  · subst hEot
    simp [evalU64, evalBool, InklingChannel1172.toNat,
      inklingTokEndoftext1172, inklingTokContentToolJson1172, inklingTokEndSampling1172,
      inklingTokContentThinking1172, inklingTokEndMessage1172,
      inklingOrdinaryVocabMax1172, LeanSonic.Core.HardwareAxioms.u64MaxNat]
  by_cases hEs : tokId = inklingTokEndSampling1172
  · subst hEs
    simp [evalU64, evalBool, InklingChannel1172.toNat,
      inklingTokEndoftext1172, inklingTokContentToolJson1172, inklingTokEndSampling1172,
      inklingTokContentThinking1172, inklingTokEndMessage1172,
      inklingOrdinaryVocabMax1172, LeanSonic.Core.HardwareAxioms.u64MaxNat]
  by_cases hMm : tokId = inklingTokMsgModel1172
  · subst hMm
    simp [evalU64, evalBool, InklingChannel1172.toNat,
      inklingTokEndoftext1172, inklingTokMsgModel1172,
      inklingTokContentToolJson1172, inklingTokEndSampling1172,
      inklingTokContentThinking1172, inklingTokEndMessage1172,
      inklingOrdinaryVocabMax1172, LeanSonic.Core.HardwareAxioms.u64MaxNat]
  by_cases hTh : tokId = inklingTokContentThinking1172
  · subst hTh
    cases s with
    | mk inModel ch ansComp forbid viol =>
      cases ansComp <;> cases forbid <;> cases viol <;>
        simp [evalU64, evalBool, InklingChannel1172.toNat,
          inklingTokEndoftext1172, inklingTokMsgModel1172,
          inklingTokContentToolJson1172, inklingTokEndSampling1172,
          inklingTokContentThinking1172, inklingTokEndMessage1172,
          inklingOrdinaryVocabMax1172, LeanSonic.Core.HardwareAxioms.u64MaxNat]
  by_cases hTx : tokId = inklingTokContentText1172
  · subst hTx
    cases s with
    | mk inModel ch ansComp forbid viol =>
      cases ansComp <;>
        simp [evalU64, evalBool, InklingChannel1172.toNat,
          inklingTokEndoftext1172, inklingTokMsgModel1172, inklingTokContentText1172,
          inklingTokContentToolJson1172, inklingTokEndSampling1172,
          inklingTokContentThinking1172, inklingTokEndMessage1172,
          inklingOrdinaryVocabMax1172, LeanSonic.Core.HardwareAxioms.u64MaxNat]
  by_cases hTl : tokId = inklingTokContentToolJson1172
  · subst hTl
    cases s with
    | mk inModel ch ansComp forbid viol =>
      cases ch <;> cases ansComp <;>
        simp [evalU64, evalBool, InklingChannel1172.toNat,
          inklingTokEndoftext1172, inklingTokMsgModel1172, inklingTokContentText1172,
          inklingTokContentToolJson1172, inklingTokEndSampling1172,
          inklingTokContentThinking1172, inklingTokEndMessage1172,
          inklingOrdinaryVocabMax1172, LeanSonic.Core.HardwareAxioms.u64MaxNat]
  by_cases hEm : tokId = inklingTokEndMessage1172
  · subst hEm
    cases s with
    | mk inModel ch ansComp forbid viol =>
      cases ch <;> cases ansComp <;>
        simp [evalU64, evalBool, InklingChannel1172.toNat,
          inklingTokEndoftext1172, inklingTokMsgModel1172, inklingTokContentText1172,
          inklingTokContentToolJson1172, inklingTokEndSampling1172,
          inklingTokContentThinking1172, inklingTokEndMessage1172,
          inklingOrdinaryVocabMax1172, LeanSonic.Core.HardwareAxioms.u64MaxNat]
  by_cases hOrd : tokId ≤ inklingOrdinaryVocabMax1172
  · simp only [inklingTokEndoftext1172, inklingTokMsgModel1172, inklingTokContentText1172,
      inklingTokContentToolJson1172, inklingTokEndSampling1172,
      inklingTokContentThinking1172, inklingTokEndMessage1172,
      inklingOrdinaryVocabMax1172] at *
    simp [evalU64, evalBool, hEot, hEs, hMm, hTh, hTx, hTl, hEm, hOrd,
      LeanSonic.Core.HardwareAxioms.u64MaxNat]
  · simp only [inklingTokEndoftext1172, inklingTokMsgModel1172, inklingTokContentText1172,
      inklingTokContentToolJson1172, inklingTokEndSampling1172,
      inklingTokContentThinking1172, inklingTokEndMessage1172,
      inklingOrdinaryVocabMax1172] at *
    simp [evalU64, evalBool, hEot, hEs, hMm, hTh, hTx, hTl, hEm, hOrd,
      InklingChannel1172.toNat, LeanSonic.Core.HardwareAxioms.u64MaxNat]

/-- **Theorem 11 (`ir_qwen_reasoning_tool_recovery_exact_1172`, Issue #1172)**:
    `qwen_should_recover_reasoning_tool_calls_1172_ir` matches `qwenShouldRecoverReasoningToolCalls1172Spec` bit-for-bit. -/
theorem ir_qwen_reasoning_tool_recovery_exact_1172
    (textHasToolCall textIsBlank reasoningEndsWithCloseTag : Bool)
    (parsedReasoningCount : Nat) :
    let env : Env :=
      { u64Val := fun name => if name == "parsed_reasoning_count" then parsedReasoningCount else 0
        boolVal := fun name =>
          if name == "text_has_tool_call" then textHasToolCall
          else if name == "text_is_blank" then textIsBlank
          else if name == "reasoning_ends_with_close_tag" then reasoningEndsWithCloseTag
          else false }
    match irQwenShouldRecoverReasoningToolCalls1172Fn.body with
    | .retBool e =>
        evalBool env e =
          qwenShouldRecoverReasoningToolCalls1172Spec
            textHasToolCall textIsBlank reasoningEndsWithCloseTag parsedReasoningCount
    | _ => False := by
  dsimp only [irQwenShouldRecoverReasoningToolCalls1172Fn, qwenShouldRecoverReasoningToolCalls1172Spec]
  cases textHasToolCall <;> cases textIsBlank <;> cases reasoningEndsWithCloseTag <;>
    simp [evalBool, evalU64, LeanSonic.Core.HardwareAxioms.u64MaxNat]

def inklingAndQwenToolCalls1172Fns : List FnDecl :=
  [ irInklingChannelNextChannel1172Fn
  , irInklingChannelNextInModel1172Fn
  , irInklingChannelNextAnswerComplete1172Fn
  , irInklingChannelNextThinkingViolated1172Fn
  , irInklingChannelEmitTarget1172Fn
  , irQwenShouldRecoverReasoningToolCalls1172Fn
  ]

end LeanSonic.Proofs.InklingAndQwenToolCalls1172
