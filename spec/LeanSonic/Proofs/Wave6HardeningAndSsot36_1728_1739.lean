/-
  LeanSonic — Wave 6 Hardening & Self-SSOT % Audits #35/#36 (`#1728`, `#1730`, `#1738`, `#1739`)
  =============================================================================================
  Machine-checked Lean 4 SSOT formalization (`0 sorry`, `0 bv_decide`, `0 custom axiom`) covering:
    1. Issue `#1730` (`TensorFold#12837`, `basalt#5708`):
       - Unified OpenAI `tools` x `tool_choice` (`None | Auto | Required | NamedFunction`) x
         `response_format` precedence and 5-phase turn arbitration automaton
         (`serving_tool_choice_is_forced_1730_ir`, `serving_compile_response_format_1730_ir`,
         `serving_rf_tool_init_phase_1730_ir`, `serving_grammar_masks_step_1730_ir`,
         `serving_grammar_union_tool_opener_1730_ir`, `serving_rf_tool_next_phase_1730_ir`),
         proving forced tool choices are NEVER masked or shadowed by JSON `response_format`
         while `tool_choice = "auto"` admits BOTH model-initiated tool openers AND strict
         `response_format` JSON answers,
       - `TekkenChannelDecoder` `saw_args` emission invariant (`tekken_can_flush_tool_call_1730_ir`,
         `tekken_next_saw_args_1730_ir`), proving an incomplete `[TOOL_CALLS]name` header without
         `[ARGS]` NEVER fabricates an empty `{}` tool call.
    2. Issue `#1739` (`basalt#5774, #5749`, `Strata#12932`):
       - Starvation-bounded multi-slot prefill admission (`multislot_defer_long_bounded_1739_ir`),
         proving no waiting long request can be deferred or bypassed past `max_wait_rounds` (`3`),
       - RFC 8259 UTF-16 surrogate-pair predicates & scalar decoder
         (`utf16_is_high_surrogate_1739_ir`, `utf16_is_low_surrogate_1739_ir`,
         `utf16_is_bmp_non_surrogate_1739_ir`, `utf16_decode_surrogate_pair_1739_ir`), proving
         every decoded pair lies strictly in `[0x10000, 0x10FFFF]` (disjoint from `[0xD800, 0xDFFF]`),
       - Runtime `ReasoningNgramWatch` hysteresis & structural-span immunity predicate
         (`reasoning_watch_should_close_1739_ir`) for early graceful `</think>` termination of
         unspaced CJK and shuffled short-phrase reasoning loops.
    3. Issues `#1728` & `#1738` (Self-SSOT % Audits #35 & #36):
       - Restores `100.00%` CUDA Constant SSOT (`kInk2PoolExpU128_1738 = 2304 * 72 = 165888`,
         `kDory2W8BnPerTile1738 = 8`, plus FITQ 2.0 `vec4` word-alignment theorem anchors),
       - Closes computational Rust `unvC` constants (`INK2_ARENA_SMALL_SPEC_1738_SSOT`,
         `INK2_SCALE_COND_*_1738_SSOT`, `INK2_NEEDLE_EXAMPLE_MAX_NEW_1738_SSOT`,
         `MG_ALT_LOGIT_SOFTCAP_1738_SSOT`, `MG_ALT_OUT_MULT_DENOM_SQ_1738_SSOT`).
-/

import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.Wave6HardeningAndSsot36_1728_1739

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.LowRustIR

-- ============================================================================
-- 1. SSOT Constants (`#1728`, `#1730`, `#1738`, `#1739`)
-- ============================================================================

abbrev toolChoiceNone1730 : Nat := 0
abbrev toolChoiceAuto1730 : Nat := 1
abbrev toolChoiceRequired1730 : Nat := 2
abbrev toolChoiceNamed1730 : Nat := 3

abbrev rfToolPhaseDisabled1730 : Nat := 0
abbrev rfToolPhaseStrictJson1730 : Nat := 1
abbrev rfToolPhaseAutoDecide1730 : Nat := 2
abbrev rfToolPhaseAutoToolActive1730 : Nat := 3
abbrev rfToolPhaseAutoJsonLocked1730 : Nat := 4

abbrev utf16HighSurrogateMin1739 : Nat := 0xD800
abbrev utf16HighSurrogateMax1739 : Nat := 0xDBFF
abbrev utf16LowSurrogateMin1739 : Nat := 0xDC00
abbrev utf16LowSurrogateMax1739 : Nat := 0xDFFF
abbrev utf16BmpMax1739 : Nat := 0xFFFF
abbrev utf16SuppBase1739 : Nat := 0x10000
abbrev utf16MaxScalar1739 : Nat := 0x10FFFF

abbrev reasoningWatchShingleK1739 : Nat := 5
abbrev reasoningWatchRingSlots1739 : Nat := 256
abbrev reasoningWatchWarmupToks1739 : Nat := 32
abbrev reasoningWatchExactHits1739 : Nat := 6
abbrev reasoningWatchWindowLen1739 : Nat := 20
abbrev reasoningWatchShuffledRepeats1739 : Nat := 14

abbrev ink2PoolExpU128_1738 : Nat := 2304 * 72
abbrev dory2W8BnPerTile1738 : Nat := 8
abbrev ink2ArenaSmallSpec1738 : Nat := 16
abbrev ink2ScaleCondExperts1738 : Nat := 128
abbrev ink2ScaleCondContexts1738 : Nat := 64
abbrev ink2ScaleCondSymbols1738 : Nat := 256
abbrev ink2NeedleExampleMaxNew1738 : Nat := 512
abbrev mgAltLogitSoftcap1738 : Nat := 20
abbrev mgAltOutMultDenomSq1738 : Nat := 26

/-- **Theorem (`ink2_pool_exp_u128_stride_conservation_1738`, Issue #1738)**:
    `kExpU128 = 2304 * 72 = 165,888` `uint4`s (`16 B` each) equals the exact `2,654,208 B`
    per-expert `NVFP4` `w13` byte stride (`INK2_EXP_W13_BYTES_1633_SSOT`). -/
theorem ink2_pool_exp_u128_stride_conservation_1738 :
    ink2PoolExpU128_1738 = 165888 ∧
    ink2PoolExpU128_1738 * 16 = 2654208 ∧
    dory2W8BnPerTile1738 = 8 := by
  decide

/-- **Theorem (`fitq2_code_words_even_vec4_1738`, Issues #1726 & #1738)**:
    Every FITQ 2.0 `16x16` tile word count `w_words ∈ {4,6,8,10,12,14,16,20,24,28,32,36,40,44,48}`
    is strictly even (`w_words % 2 = 0`) and satisfies `2 ≤ w_words / 2 ≤ 24 < 32`, guaranteeing
    exact `16 B` `uint4` (`n_vec4 = w_words >> 1`) single-warp coalesced global/SMEM staging
    without remainder words or lane overflow. -/
theorem fitq2_code_words_even_vec4_1738 :
    ∀ w ∈ ([4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 36, 40, 44, 48] : List Nat),
      w % 2 = 0 ∧ 2 ≤ w / 2 ∧ w / 2 ≤ 24 ∧ w / 2 < 32 := by
  decide

/-- **Theorem (`audit35_36_static_registry_contract_1738`, Issues #1728 & #1738)**:
    Anchors non-mutating compile-time kernel source embeds and one-time `OnceLock` / atomic
    capability latches across shared and model crates. -/
theorem audit35_36_static_registry_contract_1738 :
    ink2ArenaSmallSpec1738 = 16 ∧
    ink2ScaleCondExperts1738 = 128 ∧
    ink2ScaleCondContexts1738 * ink2ScaleCondSymbols1738 = 16384 ∧
    ink2NeedleExampleMaxNew1738 = 512 ∧
    mgAltLogitSoftcap1738 = 20 ∧
    mgAltOutMultDenomSq1738 = 26 ∧
    reasoningWatchRingSlots1739 = 256 := by
  decide

-- ============================================================================
-- 2. Issue `#1730` Gap A: `Tools x ToolChoice x ResponseFormat` Precedence
-- ============================================================================

def toolChoiceIsForced1730Spec (tc : Nat) : Bool :=
  tc == toolChoiceRequired1730 || tc == toolChoiceNamed1730

def compileResponseFormat1730Spec (hasRf toolsNonempty : Bool) (tc : Nat) : Bool :=
  hasRf && (!toolsNonempty || !toolChoiceIsForced1730Spec tc)

def rfToolInitPhase1730Spec (hasGrammar toolsNonempty : Bool) (tc : Nat) : Nat :=
  if !hasGrammar then
    rfToolPhaseDisabled1730
  else if !toolsNonempty || tc == toolChoiceNone1730 then
    rfToolPhaseStrictJson1730
  else if tc == toolChoiceAuto1730 then
    rfToolPhaseAutoDecide1730
  else
    rfToolPhaseDisabled1730

def grammarMasksStep1730Spec (rfPhase : Nat) (inThinking toolForcingActive : Bool) : Bool :=
  !toolForcingActive && !inThinking &&
    (rfPhase == rfToolPhaseStrictJson1730 ||
     rfPhase == rfToolPhaseAutoDecide1730 ||
     rfPhase == rfToolPhaseAutoJsonLocked1730)

def grammarUnionToolOpener1730Spec (rfPhase : Nat) (inThinking toolForcingActive : Bool) : Bool :=
  !toolForcingActive && !inThinking && (rfPhase == rfToolPhaseAutoDecide1730)

def rfToolNextPhase1730Spec (rfPhase : Nat) (inThinking emittedIsToolOpener : Bool) : Nat :=
  if inThinking then
    rfPhase
  else if rfPhase == rfToolPhaseAutoDecide1730 then
    if emittedIsToolOpener then
      rfToolPhaseAutoToolActive1730
    else
      rfToolPhaseAutoJsonLocked1730
  else
    rfPhase

/-- **Theorem (`forced_tool_never_masked_by_grammar_1730`, Issue #1730)**:
    1. When `toolsNonempty = true` and `toolChoice` is forced (`Required` or `NamedFunction`),
       `compileResponseFormat1730Spec` is `false` and `rfToolInitPhase1730Spec` is `Disabled` (`0`).
    2. Even if both an active `ToolChoiceEnforcer` (`toolForcingActive = true`) and a grammar
       phase exist simultaneously, `grammarMasksStep1730Spec` is unconditionally `false` —
       preventing `grammar.allow_bitset()` from ever shadowing forced tool invocation. -/
theorem forced_tool_never_masked_by_grammar_1730
    (hasRf hasGrammar inThinking : Bool) (rfPhase : Nat) :
    compileResponseFormat1730Spec hasRf true toolChoiceRequired1730 = false ∧
    compileResponseFormat1730Spec hasRf true toolChoiceNamed1730 = false ∧
    rfToolInitPhase1730Spec hasGrammar true toolChoiceRequired1730 = rfToolPhaseDisabled1730 ∧
    rfToolInitPhase1730Spec hasGrammar true toolChoiceNamed1730 = rfToolPhaseDisabled1730 ∧
    grammarMasksStep1730Spec rfPhase inThinking true = false := by
  cases hasRf <;> cases hasGrammar <;> cases inThinking <;>
    simp [compileResponseFormat1730Spec, toolChoiceIsForced1730Spec,
          rfToolInitPhase1730Spec, grammarMasksStep1730Spec,
          toolChoiceRequired1730, toolChoiceNamed1730, toolChoiceNone1730,
          toolChoiceAuto1730, rfToolPhaseDisabled1730]

/-- **Theorem (`auto_tool_choice_allows_tool_or_locks_json_1730`, Issue #1730)**:
    Under `toolsNonempty = true` and `tool_choice = "auto"`:
    - Initial non-thinking step masks to `grammar ∪ {tool_openers}` (`grammarMasksStep = true`
      AND `grammarUnionToolOpener = true`).
    - If the model emits a tool opener, phase transitions to `AutoToolActive` (`3`), where
      `grammarMasksStep = false` so the tool call completes without JSON-schema interference.
    - If the model emits a JSON starter token (not a tool opener), phase transitions to
      `AutoJsonLocked` (`4`), where `grammarMasksStep = true` and `grammarUnionToolOpener = false`
      for the rest of the assistant response. -/
theorem auto_tool_choice_allows_tool_or_locks_json_1730 :
    let p0 := rfToolInitPhase1730Spec true true toolChoiceAuto1730
    p0 = rfToolPhaseAutoDecide1730 ∧
    grammarMasksStep1730Spec p0 false false = true ∧
    grammarUnionToolOpener1730Spec p0 false false = true ∧
    (let pTool := rfToolNextPhase1730Spec p0 false true
     pTool = rfToolPhaseAutoToolActive1730 ∧
     grammarMasksStep1730Spec pTool false false = false) ∧
    (let pJson := rfToolNextPhase1730Spec p0 false false
     pJson = rfToolPhaseAutoJsonLocked1730 ∧
     grammarMasksStep1730Spec pJson false false = true ∧
     grammarUnionToolOpener1730Spec pJson false false = false) := by
  decide

def irServingToolChoiceIsForced1730Expr : BoolExpr :=
  .or (.eq (.var "tool_choice_code") (.lit toolChoiceRequired1730))
      (.eq (.var "tool_choice_code") (.lit toolChoiceNamed1730))

def irServingToolChoiceIsForced1730Fn : FnDecl :=
  { name := "serving_tool_choice_is_forced_1730_ir"
    doc := "SSOT #1730: true iff tool_choice_code is Required (2) or NamedFunction (3)."
    params := [("tool_choice_code", .u64)]
    body := .retBool irServingToolChoiceIsForced1730Expr }

def irServingCompileResponseFormat1730Expr : BoolExpr :=
  .and (.var "has_response_format")
       (.or (.not (.var "tools_nonempty"))
            (.not irServingToolChoiceIsForced1730Expr))

def irServingCompileResponseFormat1730Fn : FnDecl :=
  { name := "serving_compile_response_format_1730_ir"
    doc := "SSOT #1730: compiles response_format JSON grammar iff present and not superseded by forced tool_choice."
    params := [("has_response_format", .bool), ("tools_nonempty", .bool), ("tool_choice_code", .u64)]
    body := .retBool irServingCompileResponseFormat1730Expr }

def irServingRfToolInitPhase1730Expr : U64Expr :=
  .ite (.not (.var "has_grammar"))
    (.lit rfToolPhaseDisabled1730)
    (.ite (.or (.not (.var "tools_nonempty"))
               (.eq (.var "tool_choice_code") (.lit toolChoiceNone1730)))
      (.lit rfToolPhaseStrictJson1730)
      (.ite (.eq (.var "tool_choice_code") (.lit toolChoiceAuto1730))
        (.lit rfToolPhaseAutoDecide1730)
        (.lit rfToolPhaseDisabled1730)))

def irServingRfToolInitPhase1730Fn : FnDecl :=
  { name := "serving_rf_tool_init_phase_1730_ir"
    doc := "SSOT #1730: initial ResponseFormat x ToolChoice phase (0=Disabled, 1=StrictJson, 2=AutoDecide)."
    params := [("has_grammar", .bool), ("tools_nonempty", .bool), ("tool_choice_code", .u64)]
    body := .retU64 irServingRfToolInitPhase1730Expr }

def irServingGrammarMasksStep1730Expr : BoolExpr :=
  .and (.not (.var "tool_forcing_active"))
       (.and (.not (.var "in_thinking"))
             (.or (.eq (.var "rf_phase") (.lit rfToolPhaseStrictJson1730))
                  (.or (.eq (.var "rf_phase") (.lit rfToolPhaseAutoDecide1730))
                       (.eq (.var "rf_phase") (.lit rfToolPhaseAutoJsonLocked1730)))))

def irServingGrammarMasksStep1730Fn : FnDecl :=
  { name := "serving_grammar_masks_step_1730_ir"
    doc := "SSOT #1730: true iff CompiledGrammar masks the current visible token (!tool_forcing_active && !in_thinking && active JSON phase)."
    params := [("rf_phase", .u64), ("in_thinking", .bool), ("tool_forcing_active", .bool)]
    body := .retBool irServingGrammarMasksStep1730Expr }

def irServingGrammarUnionToolOpener1730Expr : BoolExpr :=
  .and (.not (.var "tool_forcing_active"))
       (.and (.not (.var "in_thinking"))
             (.eq (.var "rf_phase") (.lit rfToolPhaseAutoDecide1730)))

def irServingGrammarUnionToolOpener1730Fn : FnDecl :=
  { name := "serving_grammar_union_tool_opener_1730_ir"
    doc := "SSOT #1730: true on the initial visible decision step under tools + tool_choice=auto + response_format."
    params := [("rf_phase", .u64), ("in_thinking", .bool), ("tool_forcing_active", .bool)]
    body := .retBool irServingGrammarUnionToolOpener1730Expr }

def irServingRfToolNextPhase1730Expr : U64Expr :=
  .ite (.var "in_thinking")
    (.var "rf_phase")
    (.ite (.eq (.var "rf_phase") (.lit rfToolPhaseAutoDecide1730))
      (.ite (.var "emitted_is_tool_opener")
        (.lit rfToolPhaseAutoToolActive1730)
        (.lit rfToolPhaseAutoJsonLocked1730))
      (.var "rf_phase"))

def irServingRfToolNextPhase1730Fn : FnDecl :=
  { name := "serving_rf_tool_next_phase_1730_ir"
    doc := "SSOT #1730: advances ResponseFormat x ToolChoice phase on each committed token."
    params := [("rf_phase", .u64), ("in_thinking", .bool), ("emitted_is_tool_opener", .bool)]
    body := .retU64 irServingRfToolNextPhase1730Expr }

-- ============================================================================
-- 3. Issue `#1730` Gap B: `TekkenChannelDecoder` `saw_args` Guard (`basalt#5708`)
-- ============================================================================

def tekkenCanFlushToolCall1730Spec
    (toolsActive sawArgs isDeclared nameNonempty argsValidJsonObj : Bool) : Bool :=
  toolsActive && sawArgs && isDeclared && nameNonempty && argsValidJsonObj

def tekkenNextSawArgs1730Spec
    (curSawArgs isToolCallsTok isToolArgsTransition : Bool) : Bool :=
  if isToolCallsTok then false else (curSawArgs || isToolArgsTransition)

/-- **Theorem (`tekken_incomplete_header_without_args_never_emits_1730`, Issue #1730)**:
    An aborted or stuttered Tekken `[TOOL_CALLS]my_tool` header where `[ARGS]` was never
    observed (`sawArgs = false`) CANNOT flush a structured tool call, even when `nameNonempty`,
    `isDeclared`, and default `{}` `argsValidJsonObj` are all `true`. -/
theorem tekken_incomplete_header_without_args_never_emits_1730
    (toolsActive isDeclared nameNonempty argsValid : Bool) :
    tekkenCanFlushToolCall1730Spec toolsActive false isDeclared nameNonempty argsValid = false := by
  cases toolsActive <;> cases isDeclared <;> cases nameNonempty <;> cases argsValid <;> decide

/-- **Theorem (`tekken_stuttered_call_sequence_trace_1730`, Issue #1730)**:
    Simulates `[TOOL_CALLS] my_tool [TOOL_CALLS] other_tool [ARGS] {} EOS`:
    - At the second `[TOOL_CALLS]`, `sawArgs = false` so `my_tool` is NOT emitted (`false`).
    - After `[ARGS]`, `sawArgs` becomes `true`, so `other_tool({})` IS emitted (`true`). -/
theorem tekken_stuttered_call_sequence_trace_1730 :
    let s1 := tekkenNextSawArgs1730Spec false true false   -- 1st [TOOL_CALLS]
    let flush1 := tekkenCanFlushToolCall1730Spec true s1 true true true -- at 2nd [TOOL_CALLS]
    let s2 := tekkenNextSawArgs1730Spec s1 true false      -- 2nd [TOOL_CALLS]
    let s3 := tekkenNextSawArgs1730Spec s2 false true      -- [ARGS]
    let flush2 := tekkenCanFlushToolCall1730Spec true s3 true true true -- at EOS
    s1 = false ∧ flush1 = false ∧ s2 = false ∧ s3 = true ∧ flush2 = true := by
  decide

def irTekkenCanFlushToolCall1730Fn : FnDecl :=
  { name := "tekken_can_flush_tool_call_1730_ir"
    doc := "SSOT #1730: requires saw_args == true ([ARGS] explicitly observed) before flushing a Tekken tool call."
    params := [("tools_active", .bool), ("saw_args", .bool), ("is_declared", .bool),
               ("name_nonempty", .bool), ("args_valid_json_obj", .bool)]
    body := .retBool
      (.and (.var "tools_active")
        (.and (.var "saw_args")
          (.and (.var "is_declared")
            (.and (.var "name_nonempty") (.var "args_valid_json_obj"))))) }

def irTekkenNextSawArgs1730Fn : FnDecl :=
  { name := "tekken_next_saw_args_1730_ir"
    doc := "SSOT #1730: resets saw_args=false on [TOOL_CALLS] and latches saw_args=true on ToolName -> [ARGS]."
    params := [("cur_saw_args", .bool), ("is_tool_calls_tok", .bool), ("is_tool_args_transition", .bool)]
    body := .retBool
      (.and (.not (.var "is_tool_calls_tok"))
            (.or (.var "cur_saw_args") (.var "is_tool_args_transition"))) }

-- ============================================================================
-- 4. Issue `#1739` Item 1: Starvation-Bounded Multi-Slot Pending Admission
-- ============================================================================

def multislotDeferLongBounded1739Spec
    (admittedLong deferFirstLong activeNonempty : Bool)
    (promptLen waitRounds longTokThreshold maxWaitRounds : Nat) : Bool :=
  activeNonempty &&
  (longTokThreshold < promptLen) &&
  (admittedLong || deferFirstLong) &&
  (waitRounds < maxWaitRounds)

/-- **Theorem (`multislot_long_never_deferred_past_max_wait_1739`, Issue #1739)**:
    Once a waiting long prompt has accumulated `waitRounds ≥ maxWaitRounds` (`3`),
    `multislotDeferLongBounded1739Spec` evaluates to `false` unconditionally — preventing
    any further short-prompt bypass or decode-yield deferral when a free slot exists. -/
theorem multislot_long_never_deferred_past_max_wait_1739
    (admittedLong deferFirstLong activeNonempty : Bool)
    (promptLen waitRounds longTokThreshold maxWaitRounds : Nat)
    (hStarving : maxWaitRounds ≤ waitRounds) :
    multislotDeferLongBounded1739Spec
      admittedLong deferFirstLong activeNonempty
      promptLen waitRounds longTokThreshold maxWaitRounds = false := by
  unfold multislotDeferLongBounded1739Spec
  have hNotLt : decide (waitRounds < maxWaitRounds) = false :=
    decide_eq_false (Nat.not_lt.mpr hStarving)
  simp [hNotLt]

def irMultislotDeferLongBounded1739Expr : BoolExpr :=
  .and (.var "active_nonempty")
    (.and (.lt (.var "long_tok_threshold") (.var "prompt_len"))
      (.and (.or (.var "admitted_long") (.var "defer_first_long"))
            (.lt (.var "wait_rounds") (.var "max_wait_rounds"))))

def irMultislotDeferLongBounded1739Fn : FnDecl :=
  { name := "multislot_defer_long_bounded_1739_ir"
    doc := "SSOT #1739: defers/bypasses a long prompt only while wait_rounds < max_wait_rounds (anti-starvation)."
    params := [("admitted_long", .bool), ("defer_first_long", .bool), ("active_nonempty", .bool),
               ("prompt_len", .u64), ("wait_rounds", .u64), ("long_tok_threshold", .u64),
               ("max_wait_rounds", .u64)]
    body := .retBool irMultislotDeferLongBounded1739Expr }

-- ============================================================================
-- 5. Issue `#1739` Item 2: RFC 8259 UTF-16 Surrogate Pair Validation
-- ============================================================================

def utf16IsHighSurrogate1739Spec (code : Nat) : Bool :=
  utf16HighSurrogateMin1739 ≤ code && code ≤ utf16HighSurrogateMax1739

def utf16IsLowSurrogate1739Spec (code : Nat) : Bool :=
  utf16LowSurrogateMin1739 ≤ code && code ≤ utf16LowSurrogateMax1739

def utf16IsBmpNonSurrogate1739Spec (code : Nat) : Bool :=
  code ≤ utf16BmpMax1739 && (code < utf16HighSurrogateMin1739 || utf16LowSurrogateMax1739 < code)

def utf16DecodeSurrogatePair1739Spec (hi lo : Nat) : Nat :=
  utf16SuppBase1739 + (hi - utf16HighSurrogateMin1739) * 1024 + (lo - utf16LowSurrogateMin1739)

/-- **Theorem (`utf16_surrogate_pair_range_sound_1739`, Issue #1739)**:
    For every valid high surrogate `hi ∈ [0xD800, 0xDBFF]` and low surrogate
    `lo ∈ [0xDC00, 0xDFFF]`, the decoded codepoint lies strictly in the supplementary
    Unicode scalar interval `[0x10000, 0x10FFFF]` (hence strictly above `0xDFFF` and
    guaranteed to be a valid Unicode scalar value). -/
theorem utf16_surrogate_pair_range_sound_1739 (hi lo : Nat)
    (hHiLo : utf16HighSurrogateMin1739 ≤ hi)
    (hHiHi : hi ≤ utf16HighSurrogateMax1739)
    (hLoLo : utf16LowSurrogateMin1739 ≤ lo)
    (hLoHi : lo ≤ utf16LowSurrogateMax1739) :
    utf16SuppBase1739 ≤ utf16DecodeSurrogatePair1739Spec hi lo ∧
    utf16DecodeSurrogatePair1739Spec hi lo ≤ utf16MaxScalar1739 ∧
    utf16LowSurrogateMax1739 < utf16DecodeSurrogatePair1739Spec hi lo := by
  unfold utf16DecodeSurrogatePair1739Spec
  unfold utf16HighSurrogateMin1739 utf16HighSurrogateMax1739 at *
  unfold utf16LowSurrogateMin1739 utf16LowSurrogateMax1739 at *
  unfold utf16SuppBase1739 utf16MaxScalar1739
  omega

/-- **Theorem (`utf16_grinning_face_and_unpaired_rejection_1739`, Issue #1739)**:
    `\uD83D\uDE00` decodes to `0x1F600` (`'😀'`), while unpaired `0xD800` and `0xDC00`
    are rejected by `utf16IsBmpNonSurrogate1739Spec`. -/
theorem utf16_grinning_face_and_unpaired_rejection_1739 :
    utf16IsHighSurrogate1739Spec 0xD83D = true ∧
    utf16IsLowSurrogate1739Spec 0xDE00 = true ∧
    utf16DecodeSurrogatePair1739Spec 0xD83D 0xDE00 = 0x1F600 ∧
    utf16IsBmpNonSurrogate1739Spec 0xD800 = false ∧
    utf16IsBmpNonSurrogate1739Spec 0xDC00 = false ∧
    utf16IsBmpNonSurrogate1739Spec 0x0041 = true := by
  decide

def irUtf16IsHighSurrogate1739Fn : FnDecl :=
  { name := "utf16_is_high_surrogate_1739_ir"
    doc := "SSOT #1739: true iff UTF-16 code unit lies in high-surrogate range 0xD800..=0xDBFF."
    params := [("code", .u64)]
    body := .retBool (.and (.le (.lit utf16HighSurrogateMin1739) (.var "code"))
                           (.le (.var "code") (.lit utf16HighSurrogateMax1739))) }

def irUtf16IsLowSurrogate1739Fn : FnDecl :=
  { name := "utf16_is_low_surrogate_1739_ir"
    doc := "SSOT #1739: true iff UTF-16 code unit lies in low-surrogate range 0xDC00..=0xDFFF."
    params := [("code", .u64)]
    body := .retBool (.and (.le (.lit utf16LowSurrogateMin1739) (.var "code"))
                           (.le (.var "code") (.lit utf16LowSurrogateMax1739))) }

def irUtf16IsBmpNonSurrogate1739Fn : FnDecl :=
  { name := "utf16_is_bmp_non_surrogate_1739_ir"
    doc := "SSOT #1739: true iff UTF-16 code unit is a direct BMP Unicode scalar (<= 0xFFFF and outside 0xD800..=0xDFFF)."
    params := [("code", .u64)]
    body := .retBool (.and (.le (.var "code") (.lit utf16BmpMax1739))
                           (.or (.lt (.var "code") (.lit utf16HighSurrogateMin1739))
                                (.lt (.lit utf16LowSurrogateMax1739) (.var "code")))) }

def irUtf16DecodeSurrogatePair1739Fn : FnDecl :=
  { name := "utf16_decode_surrogate_pair_1739_ir"
    doc := "SSOT #1739: decodes valid UTF-16 surrogate pair (hi, lo) into supplementary Unicode scalar in 0x10000..=0x10FFFF."
    params := [("hi", .u64), ("lo", .u64)]
    body := .retU64
      (.satAdd (.satAdd (.lit utf16SuppBase1739)
                        (.satMul (.satSub (.var "hi") (.lit utf16HighSurrogateMin1739)) (.lit 1024)))
               (.satSub (.var "lo") (.lit utf16LowSurrogateMin1739))) }

-- ============================================================================
-- 6. Issue `#1739` Item 3: Runtime `ReasoningNgramWatch` (`Strata#12932`)
-- ============================================================================

def reasoningWatchShouldClose1739Spec
    (watchEnabled inThinking inStructuredSpan : Bool)
    (thinkToks shingleHits recentRepeatCount : Nat) : Bool :=
  watchEnabled &&
  inThinking &&
  !inStructuredSpan &&
  (reasoningWatchWarmupToks1739 ≤ thinkToks) &&
  (reasoningWatchExactHits1739 ≤ shingleHits ||
   reasoningWatchShuffledRepeats1739 ≤ recentRepeatCount)

/-- **Theorem (`reasoning_watch_safety_and_trigger_1739`, Issue #1739)**:
    - Never fires when disabled (`watchEnabled = false`), outside `<think>` (`inThinking = false`),
      inside fenced code / Markdown tables / JSON braces (`inStructuredSpan = true`), or during
      initial `< 32`-token warmup (`thinkToks < 32`).
    - Fires gracefully (`true`) once warmup passes and either an exact 5-token shingle repeats
      `>= 6` times (unspaced CJK loop) or `>= 14 / 20` recent shingles collide (shuffled short-phrase loop). -/
theorem reasoning_watch_safety_and_trigger_1739 (toks hits reps : Nat) :
    reasoningWatchShouldClose1739Spec false true false toks hits reps = false ∧
    reasoningWatchShouldClose1739Spec true false false toks hits reps = false ∧
    reasoningWatchShouldClose1739Spec true true true toks hits reps = false ∧
    reasoningWatchShouldClose1739Spec true true false 31 10 20 = false ∧
    reasoningWatchShouldClose1739Spec true true false 40 6 0 = true ∧
    reasoningWatchShouldClose1739Spec true true false 40 2 14 = true := by
  simp [reasoningWatchShouldClose1739Spec, reasoningWatchWarmupToks1739,
        reasoningWatchExactHits1739, reasoningWatchShuffledRepeats1739]

def irReasoningWatchShouldClose1739Fn : FnDecl :=
  { name := "reasoning_watch_should_close_1739_ir"
    doc := "SSOT #1739: triggers graceful thinking close when O(1) 5-token shingle watch detects CJK or shuffled reasoning loop outside code/JSON/table spans."
    params := [("watch_enabled", .bool), ("in_thinking", .bool), ("in_structured_span", .bool),
               ("think_toks", .u64), ("shingle_hits", .u64), ("recent_repeat_count", .u64)]
    body := .retBool
      (.and (.var "watch_enabled")
        (.and (.var "in_thinking")
          (.and (.not (.var "in_structured_span"))
            (.and (.le (.lit reasoningWatchWarmupToks1739) (.var "think_toks"))
                  (.or (.le (.lit reasoningWatchExactHits1739) (.var "shingle_hits"))
                       (.le (.lit reasoningWatchShuffledRepeats1739) (.var "recent_repeat_count"))))))) }

def wave6HardeningAndSsot36_1728_1739Fns : List FnDecl :=
  [ irServingToolChoiceIsForced1730Fn
  , irServingCompileResponseFormat1730Fn
  , irServingRfToolInitPhase1730Fn
  , irServingGrammarMasksStep1730Fn
  , irServingGrammarUnionToolOpener1730Fn
  , irServingRfToolNextPhase1730Fn
  , irTekkenCanFlushToolCall1730Fn
  , irTekkenNextSawArgs1730Fn
  , irMultislotDeferLongBounded1739Fn
  , irUtf16IsHighSurrogate1739Fn
  , irUtf16IsLowSurrogate1739Fn
  , irUtf16IsBmpNonSurrogate1739Fn
  , irUtf16DecodeSurrogatePair1739Fn
  , irReasoningWatchShouldClose1739Fn
  ]

end LeanSonic.Proofs.Wave6HardeningAndSsot36_1728_1739
