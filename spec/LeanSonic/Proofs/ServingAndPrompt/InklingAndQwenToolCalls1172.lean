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

def inklingAndQwenToolCalls1172Fns_base : List FnDecl :=
  [ irInklingChannelNextChannel1172Fn
  , irInklingChannelNextInModel1172Fn
  , irInklingChannelNextAnswerComplete1172Fn
  , irInklingChannelNextThinkingViolated1172Fn
  , irInklingChannelEmitTarget1172Fn
  , irQwenShouldRecoverReasoningToolCalls1172Fn
  ]

-- ============================================================================
-- Issue #1669 (`Tessera#5088`): Shared Schema-Aware XML/ATEM Tool-Parameter
-- Coercion & Bounded Iterative `$ref` / `allOf` / `anyOf` / `oneOf` Resolver
-- ============================================================================

def toolSchemaTypeUntyped1669   : Nat := 0
def toolSchemaTypeString1669    : Nat := 1
def toolSchemaTypeInteger1669   : Nat := 2
def toolSchemaTypeNumber1669    : Nat := 3
def toolSchemaTypeBoolean1669   : Nat := 4
def toolSchemaTypeArray1669     : Nat := 5
def toolSchemaTypeObject1669    : Nat := 6
def toolSchemaTypeNull1669      : Nat := 7
def toolSchemaUnionConflict1669 : Nat := 8
def toolSchemaUnionInit1669     : Nat := 9

/-- Maximum bounded `$ref` / combinator expansion steps (`#1669`). -/
def maxToolSchemaResolveSteps1669 : Nat := 64

/-- Schema-aware primitive coercion policy (`#1669`):
    - `String` (`1`) NEVER coerces raw text into a JSON primitive (preserves `"3.10"`, `"00123"`, `"200"`, `"true"`).
    - `Untyped` (`0`) preserves legacy JSON-primitive formatting (`rawIsAnyPrimitive`).
    - Declared primitive/container types (`2..=6`) coerce iff `rawMatchesDeclared` holds. -/
def toolSchemaShouldCoercePrimitive1669
    (schemaType : Nat) (rawMatchesDeclared rawIsAnyPrimitive : Bool) : Bool :=
  if schemaType == toolSchemaTypeString1669 then
    false
  else if schemaType == toolSchemaTypeUntyped1669 then
    rawIsAnyPrimitive
  else if decide (toolSchemaTypeInteger1669 ≤ schemaType) &&
          decide (schemaType ≤ toolSchemaTypeObject1669) then
    rawMatchesDeclared
  else
    false

/-- `allOf` combinator fold rule (`#1669`): deterministically keeps the first
    resolved concrete non-null type (`1..=6`). -/
def toolSchemaCombineAllOf1669 (accType branchType : Nat) : Nat :=
  if decide (toolSchemaTypeString1669 ≤ accType) &&
     decide (accType ≤ toolSchemaTypeObject1669) then
    accType
  else if decide (toolSchemaTypeString1669 ≤ branchType) &&
          decide (branchType ≤ toolSchemaTypeObject1669) then
    branchType
  else
    toolSchemaTypeUntyped1669

/-- `anyOf` / `oneOf` / `"type": [...]` union fold step (`#1669`):
    ignores `"null"` (`7`), records the first concrete type (`1..=6`) from `Init` (`9`),
    and transitions to `Conflict` (`8`) on heterogeneous types or untyped wildcards. -/
def toolSchemaFoldUnionBranch1669 (acc branchType : Nat) : Nat :=
  if branchType == toolSchemaTypeNull1669 then
    acc
  else if acc == toolSchemaUnionConflict1669 then
    toolSchemaUnionConflict1669
  else if !(decide (toolSchemaTypeString1669 ≤ branchType) &&
            decide (branchType ≤ toolSchemaTypeObject1669)) then
    toolSchemaUnionConflict1669
  else if acc == toolSchemaUnionInit1669 || acc == branchType then
    branchType
  else
    toolSchemaUnionConflict1669

/-- Finalizes union fold state to a concrete type (`1..=6`) or `Untyped` (`0`). -/
def toolSchemaFinalizeUnion1669 (acc : Nat) : Nat :=
  if decide (toolSchemaTypeString1669 ≤ acc) &&
     decide (acc ≤ toolSchemaTypeObject1669) then
    acc
  else
    toolSchemaTypeUntyped1669

/-- Bounded cycle-safe `$ref` / combinator step guard (`#1669`). -/
def toolSchemaStepBudgetAllows1669 (stepsUsed : Nat) (alreadyVisited : Bool) : Bool :=
  !alreadyVisited && decide (stepsUsed < maxToolSchemaResolveSteps1669)

/-- **Theorem 12 (`tool_schema_string_never_coerced_to_primitive_1669`, Issue #1669)**:
    Whenever a tool parameter resolves to `String` (`1` — directly or via `$ref`/`allOf`/`anyOf`),
    it is NEVER coerced into an unquoted JSON number/boolean/null/object/array. -/
theorem tool_schema_string_never_coerced_to_primitive_1669
    (rawMatchesDeclared rawIsAnyPrimitive : Bool) :
    toolSchemaShouldCoercePrimitive1669
      toolSchemaTypeString1669 rawMatchesDeclared rawIsAnyPrimitive = false := by
  rfl

/-- **Theorem 13 (`tool_schema_untyped_and_declared_coercion_1669`, Issue #1669)**:
    Untyped parameters (`0`) preserve legacy primitive coercion while declared non-string types
    (`2..=6`) coerce strictly when `rawMatchesDeclared` holds. -/
theorem tool_schema_untyped_and_declared_coercion_1669
    (ty : Nat) (rawMatchesDeclared rawIsAnyPrimitive : Bool)
    (hLo : toolSchemaTypeInteger1669 ≤ ty) (hHi : ty ≤ toolSchemaTypeObject1669) :
    toolSchemaShouldCoercePrimitive1669
      toolSchemaTypeUntyped1669 rawMatchesDeclared rawIsAnyPrimitive = rawIsAnyPrimitive ∧
    toolSchemaShouldCoercePrimitive1669 ty rawMatchesDeclared rawIsAnyPrimitive =
      rawMatchesDeclared := by
  constructor
  · rfl
  · unfold toolSchemaShouldCoercePrimitive1669 toolSchemaTypeString1669
      toolSchemaTypeUntyped1669 toolSchemaTypeInteger1669 toolSchemaTypeObject1669 at *
    have hNe1 : (ty == 1) = false := beq_false_of_ne (by omega)
    have hNe0 : (ty == 0) = false := beq_false_of_ne (by omega)
    have hGe2 : decide (2 ≤ ty) = true := decide_eq_true hLo
    have hLe6 : decide (ty ≤ 6) = true := decide_eq_true hHi
    simp [hNe1, hNe0, hGe2, hLe6]

/-- **Theorem 14 (`tool_schema_allof_first_typed_deterministic_1669`, Issue #1669)**:
    `allOf` deterministically preserves the first resolved concrete non-null type and skips
    leading `Null` / `Untyped` branches. -/
theorem tool_schema_allof_first_typed_deterministic_1669
    (first second : Nat)
    (hLo : toolSchemaTypeString1669 ≤ first) (hHi : first ≤ toolSchemaTypeObject1669) :
    toolSchemaCombineAllOf1669 first second = first ∧
    toolSchemaCombineAllOf1669 toolSchemaTypeNull1669 first = first ∧
    toolSchemaCombineAllOf1669 toolSchemaTypeUntyped1669 first = first := by
  unfold toolSchemaCombineAllOf1669 toolSchemaTypeString1669 toolSchemaTypeObject1669
    toolSchemaTypeNull1669 toolSchemaTypeUntyped1669 at *
  have h1 : decide (1 ≤ first) = true := decide_eq_true hLo
  have h6 : decide (first ≤ 6) = true := decide_eq_true hHi
  simp [h1, h6]

/-- **Theorem 15 (`tool_schema_union_nullable_and_conflict_1669`, Issue #1669)**:
    `anyOf`/`oneOf`/`type:[T,"null"]` resolves `[T, null]` (or `[null, T]`) to `T`, while
    heterogeneous `[T1, T2]` (`T1 ≠ T2`) resolves to `Untyped` (`0`). -/
theorem tool_schema_union_nullable_and_conflict_1669
    (t1 t2 : Nat)
    (h1Lo : toolSchemaTypeString1669 ≤ t1) (h1Hi : t1 ≤ toolSchemaTypeObject1669)
    (h2Lo : toolSchemaTypeString1669 ≤ t2) (h2Hi : t2 ≤ toolSchemaTypeObject1669)
    (hNe : t1 ≠ t2) :
    toolSchemaFinalizeUnion1669
      (toolSchemaFoldUnionBranch1669
        (toolSchemaFoldUnionBranch1669 toolSchemaUnionInit1669 t1)
        toolSchemaTypeNull1669) = t1 ∧
    toolSchemaFinalizeUnion1669
      (toolSchemaFoldUnionBranch1669
        (toolSchemaFoldUnionBranch1669 toolSchemaUnionInit1669 t1)
        t2) = toolSchemaTypeUntyped1669 := by
  unfold toolSchemaFinalizeUnion1669 toolSchemaFoldUnionBranch1669
    toolSchemaTypeString1669 toolSchemaTypeObject1669 toolSchemaTypeNull1669
    toolSchemaTypeUntyped1669 toolSchemaUnionInit1669 toolSchemaUnionConflict1669 at *
  have h1Not7 : (t1 == 7) = false := beq_false_of_ne (by omega)
  have h2Not7 : (t2 == 7) = false := beq_false_of_ne (by omega)
  have h1Not8 : (t1 == 8) = false := beq_false_of_ne (by omega)
  have h1Not9 : (t1 == 9) = false := beq_false_of_ne (by omega)
  have h1Ge : decide (1 ≤ t1) = true := decide_eq_true h1Lo
  have h1Le : decide (t1 ≤ 6) = true := decide_eq_true h1Hi
  have h2Ge : decide (1 ≤ t2) = true := decide_eq_true h2Lo
  have h2Le : decide (t2 ≤ 6) = true := decide_eq_true h2Hi
  have hNeBeq : (t1 == t2) = false := beq_false_of_ne hNe
  simp [h1Not7, h2Not7, h1Not8, h1Not9, h1Ge, h1Le, h2Ge, h2Le, hNeBeq]

/-- **Theorem 16 (`tool_schema_ref_cycle_terminates_1669`, Issue #1669)**:
    Re-visiting any `$ref` pointer or reaching `maxToolSchemaResolveSteps1669` immediately
    halts expansion (`false`). -/
theorem tool_schema_ref_cycle_terminates_1669 (steps : Nat) :
    toolSchemaStepBudgetAllows1669 steps true = false ∧
    (maxToolSchemaResolveSteps1669 ≤ steps →
      toolSchemaStepBudgetAllows1669 steps false = false) := by
  constructor
  · simp [toolSchemaStepBudgetAllows1669]
  · intro hGe
    unfold toolSchemaStepBudgetAllows1669
    have hNotLt : decide (steps < maxToolSchemaResolveSteps1669) = false :=
      decide_eq_false (by omega)
    simp [hNotLt]

def irToolSchemaShouldCoercePrimitive1669Fn : FnDecl :=
  { name := "tool_schema_should_coerce_primitive_1669_ir"
    doc := "Lean #1669 LowRustIR: schema-aware XML/ATEM primitive coercion guard (`String` never coerced to number/bool)."
    params :=
      [ ("schema_type", .u64)
      , ("raw_matches_declared", .bool)
      , ("raw_is_any_primitive", .bool)
      ]
    body := .retBool (
      .ite (.eq (.var "schema_type") (.lit toolSchemaTypeString1669)) (.lit false)
      (.ite (.eq (.var "schema_type") (.lit toolSchemaTypeUntyped1669)) (.var "raw_is_any_primitive")
      (.ite (.and (.le (.lit toolSchemaTypeInteger1669) (.var "schema_type"))
                  (.le (.var "schema_type") (.lit toolSchemaTypeObject1669)))
        (.var "raw_matches_declared")
        (.lit false)))) }

def irToolSchemaCombineAllOf1669Fn : FnDecl :=
  { name := "tool_schema_combine_allof_1669_ir"
    doc := "Lean #1669 LowRustIR: deterministic first-concrete-type combiner for JSON Schema `allOf`."
    params := [ ("acc_type", .u64), ("branch_type", .u64) ]
    body := .retU64 (
      .ite (.and (.le (.lit toolSchemaTypeString1669) (.var "acc_type"))
                 (.le (.var "acc_type") (.lit toolSchemaTypeObject1669)))
        (.var "acc_type")
      (.ite (.and (.le (.lit toolSchemaTypeString1669) (.var "branch_type"))
                  (.le (.var "branch_type") (.lit toolSchemaTypeObject1669)))
        (.var "branch_type")
        (.lit toolSchemaTypeUntyped1669))) }

def irToolSchemaFoldUnionBranch1669Fn : FnDecl :=
  { name := "tool_schema_fold_union_branch_1669_ir"
    doc := "Lean #1669 LowRustIR: `anyOf`/`oneOf`/`type:[...]` union branch fold ignoring `null` and flagging multi-type ambiguity."
    params := [ ("acc", .u64), ("branch_type", .u64) ]
    body := .retU64 (
      .ite (.eq (.var "branch_type") (.lit toolSchemaTypeNull1669)) (.var "acc")
      (.ite (.eq (.var "acc") (.lit toolSchemaUnionConflict1669)) (.lit toolSchemaUnionConflict1669)
      (.ite (.not (.and (.le (.lit toolSchemaTypeString1669) (.var "branch_type"))
                        (.le (.var "branch_type") (.lit toolSchemaTypeObject1669))))
        (.lit toolSchemaUnionConflict1669)
      (.ite (.or (.eq (.var "acc") (.lit toolSchemaUnionInit1669))
                 (.eq (.var "acc") (.var "branch_type")))
        (.var "branch_type")
        (.lit toolSchemaUnionConflict1669))))) }

def irToolSchemaFinalizeUnion1669Fn : FnDecl :=
  { name := "tool_schema_finalize_union_1669_ir"
    doc := "Lean #1669 LowRustIR: finalizes `anyOf`/`oneOf`/`type:[...]` union fold to concrete type `1..=6` or `0` (`Untyped`)."
    params := [ ("acc", .u64) ]
    body := .retU64 (
      .ite (.and (.le (.lit toolSchemaTypeString1669) (.var "acc"))
                 (.le (.var "acc") (.lit toolSchemaTypeObject1669)))
        (.var "acc")
        (.lit toolSchemaTypeUntyped1669)) }

def irToolSchemaStepBudgetAllows1669Fn : FnDecl :=
  { name := "tool_schema_step_budget_allows_1669_ir"
    doc := "Lean #1669 LowRustIR: cycle-safe visited + bounded step budget guard for iterative `$ref` schema resolution."
    params := [ ("steps_used", .u64), ("already_visited", .bool) ]
    body := .retBool (
      .and (.not (.var "already_visited"))
           (.lt (.var "steps_used") (.lit maxToolSchemaResolveSteps1669))) }

/-- **Theorem 17a (`ir_tool_schema_coerce_and_budget_1669_exact`, Issue #1669)**:
    `tool_schema_should_coerce_primitive_1669_ir`, `tool_schema_combine_allof_1669_ir`,
    `tool_schema_finalize_union_1669_ir`, and `tool_schema_step_budget_allows_1669_ir`
    match their Lean 4 specifications bit-for-bit. -/
theorem ir_tool_schema_coerce_and_budget_1669_exact
    (schemaType acc branch steps : Nat) (m a visited : Bool) :
    let env : Env :=
      { u64Val := fun name =>
          if name == "schema_type" then schemaType
          else if name == "acc_type" then acc
          else if name == "acc" then acc
          else if name == "branch_type" then branch
          else if name == "steps_used" then steps
          else 0
        boolVal := fun name =>
          if name == "raw_matches_declared" then m
          else if name == "raw_is_any_primitive" then a
          else if name == "already_visited" then visited
          else false }
    (match irToolSchemaShouldCoercePrimitive1669Fn.body with
      | .retBool e => evalBool env e = toolSchemaShouldCoercePrimitive1669 schemaType m a
      | _ => False) ∧
    (match irToolSchemaCombineAllOf1669Fn.body with
      | .retU64 e => evalU64 env e = toolSchemaCombineAllOf1669 acc branch
      | _ => False) ∧
    (match irToolSchemaFinalizeUnion1669Fn.body with
      | .retU64 e => evalU64 env e = toolSchemaFinalizeUnion1669 acc
      | _ => False) ∧
    (match irToolSchemaStepBudgetAllows1669Fn.body with
      | .retBool e => evalBool env e = toolSchemaStepBudgetAllows1669 steps visited
      | _ => False) := by
  intro env
  dsimp only [irToolSchemaShouldCoercePrimitive1669Fn, irToolSchemaCombineAllOf1669Fn,
    irToolSchemaFinalizeUnion1669Fn, irToolSchemaStepBudgetAllows1669Fn,
    toolSchemaShouldCoercePrimitive1669, toolSchemaCombineAllOf1669,
    toolSchemaFinalizeUnion1669, toolSchemaStepBudgetAllows1669,
    toolSchemaTypeUntyped1669, toolSchemaTypeString1669,
    toolSchemaTypeInteger1669, toolSchemaTypeObject1669, maxToolSchemaResolveSteps1669]
  have hMin0 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 0 = 0 := by decide
  have hMin1 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 1 = 1 := by decide
  have hMin2 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 2 = 2 := by decide
  have hMin6 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 6 = 6 := by decide
  have hMin64 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 64 = 64 := by decide
  refine ⟨?_, ?_, ?_, ?_⟩
  · by_cases h1 : schemaType = 1
    · subst h1; simp [env, evalBool, evalU64, hMin1]
    · have h1b : (schemaType == 1) = false := beq_false_of_ne h1
      by_cases h0 : schemaType = 0
      · subst h0; simp [env, evalBool, evalU64, hMin0, hMin1]
      · have h0b : (schemaType == 0) = false := beq_false_of_ne h0
        by_cases h2 : 2 ≤ schemaType <;> by_cases h6 : schemaType ≤ 6 <;>
          simp [env, evalBool, evalU64, hMin0, hMin1, hMin2, hMin6, h1, h1b, h0, h0b, h2, h6]
  · by_cases hA1 : 1 ≤ acc <;> by_cases hA6 : acc ≤ 6 <;>
      by_cases hB1 : 1 ≤ branch <;> by_cases hB6 : branch ≤ 6 <;>
      simp [env, evalBool, evalU64, hMin0, hMin1, hMin6, hA1, hA6, hB1, hB6]
  · by_cases hA1 : 1 ≤ acc <;> by_cases hA6 : acc ≤ 6 <;>
      simp [env, evalBool, evalU64, hMin0, hMin1, hMin6, hA1, hA6]
  · cases visited <;> by_cases hLt : steps < 64 <;>
      simp [env, evalBool, evalU64, hMin64, hLt]

/-- **Theorem 17b (`ir_tool_schema_fold_union_1669_exact`, Issue #1669)**:
    `tool_schema_fold_union_branch_1669_ir` matches `toolSchemaFoldUnionBranch1669` bit-for-bit. -/
theorem ir_tool_schema_fold_union_1669_exact (acc branch : Nat) :
    let env : Env :=
      { u64Val := fun name =>
          if name == "acc" then acc else if name == "branch_type" then branch else 0
        boolVal := fun _ => false }
    match irToolSchemaFoldUnionBranch1669Fn.body with
    | .retU64 e => evalU64 env e = toolSchemaFoldUnionBranch1669 acc branch
    | _ => False := by
  intro env
  dsimp only [irToolSchemaFoldUnionBranch1669Fn, toolSchemaFoldUnionBranch1669,
    toolSchemaTypeString1669, toolSchemaTypeObject1669, toolSchemaTypeNull1669,
    toolSchemaUnionConflict1669, toolSchemaUnionInit1669]
  have hMin1 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 1 = 1 := by decide
  have hMin6 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 6 = 6 := by decide
  have hMin7 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 7 = 7 := by decide
  have hMin8 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 8 = 8 := by decide
  have hMin9 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 9 = 9 := by decide
  by_cases h7 : branch = 7
  · subst h7; simp [env, evalBool, evalU64, hMin7]
  · have h7b : (branch == 7) = false := beq_false_of_ne h7
    by_cases h8 : acc = 8
    · subst h8; simp [env, evalBool, evalU64, hMin7, hMin8, h7, h7b]
    · have h8b : (acc == 8) = false := beq_false_of_ne h8
      by_cases hB : 1 ≤ branch ∧ branch ≤ 6
      · rcases hB with ⟨hB1, hB6⟩
        by_cases h9 : acc = 9
        · subst h9; simp [env, evalBool, evalU64, hMin1, hMin6, hMin7, hMin8, hMin9, h7, h7b, hB1, hB6]
        · have h9b : (acc == 9) = false := beq_false_of_ne h9
          by_cases hEq : acc = branch
          · subst hEq
            simp [env, evalBool, evalU64, hMin1, hMin6, hMin7, hMin8, hMin9,
              h7, h7b, h8, h8b, hB1, hB6, h9, h9b]
          · have hEqb : (acc == branch) = false := beq_false_of_ne hEq
            simp [env, evalBool, evalU64, hMin1, hMin6, hMin7, hMin8, hMin9,
              h7, h7b, h8, h8b, hB1, hB6, h9, h9b, hEq, hEqb]
      · by_cases hB1 : 1 ≤ branch <;> by_cases hB6 : branch ≤ 6
        · exact False.elim (hB ⟨hB1, hB6⟩)
        · simp [env, evalBool, evalU64, hMin1, hMin6, hMin7, hMin8, h7, h7b, h8, h8b, hB1, hB6]
        · simp [env, evalBool, evalU64, hMin1, hMin6, hMin7, hMin8, h7, h7b, h8, h8b, hB1]
        · simp [env, evalBool, evalU64, hMin1, hMin6, hMin7, hMin8, h7, h7b, h8, h8b, hB1]

def inklingAndQwenToolCalls1172Fns : List FnDecl :=
  inklingAndQwenToolCalls1172Fns_base ++
  [ irToolSchemaShouldCoercePrimitive1669Fn
  , irToolSchemaCombineAllOf1669Fn
  , irToolSchemaFoldUnionBranch1669Fn
  , irToolSchemaFinalizeUnion1669Fn
  , irToolSchemaStepBudgetAllows1669Fn
  ]

end LeanSonic.Proofs.InklingAndQwenToolCalls1172
