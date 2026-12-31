/-
  LeanSonic — Serving, Qwen BPE & Glue Pipeline Lean 4 SSOT (`Issue #1129`)
  =========================================================================
  Single-source-of-truth constants, constructive proofs (`0 sorry`, `0` custom axioms),
  and verified `LowRustIR` guards for:
    1. `crates/leansonic-core/src/qwen_bpe.rs`:
       - Qwen4 special/control token IDs (`248_044..=248_069`), BPE piece-cache / long-piece
         bounds, `DEFAULT_PREFIX_CACHE_MAX_KEY_BYTES` (`16 MiB`).
       - Control-token / untrusted-text isolation guard (`qwen4_is_control_token_1129_ir`,
         `qwen_untrusted_token_allowed_1129_ir`) and `PrefixTokenCache` budget/LRU eviction
         guards (`prefix_cache_entry_oversized_1129_ir`, `prefix_cache_needs_evict_1129_ir`,
         `prefix_cache_clamp_max_entries_1129_ir`, `prefix_cache_clamp_budget_1129_ir`,
         `bpe_piece_cache_slots_1129_ir`).
    2. `crates/leansonic-core/src/serving/pipeline.rs`:
       - `GlueStage` monotonic progression (`0..=5`, `glue_stage_can_enter_1129_ir`).
       - `ThinkTagStreamParser` (`</think>` length `8`, pending prefix bound `0..=7`,
         quote-delimiter & code-fence parity tracking, quoted-literal lookahead, finish flush).
       - `ScriptGuardState` (`SCRIPT_GUARD_UNLOCK_WINDOW_TOKENS = 16`, `SCRIPT_KIND_COUNT = 12`,
         mask activation, adaptive unlock window, fence/inline-code transitions, Unicode script
         range classifier `0..=11`).
    3. `crates/leansonic-core/src/serving/mod.rs`:
       - `WRITTEN_TOOL_CALL_CACHE_MAX_ENTRIES = 4096`, `EOS_TOKEN_ID = 31`, `ENGINE_HIDDEN_DIM = 64`.
       - `GenerationRequest` pre-stream context budget guard (`prompt_tokens + max_tokens > max_ctx`),
         `enable_thinking` / `reasoning_effort` normalization priority, `stream_options` usage flag,
         `ToolChoiceEnforcer` & logit-mask guards (`None | Auto | Required | NamedFunction`),
         parallel `tool_call_id` bijection alignment guards (`#930`), `WrittenToolCallCache` &
         `ReasoningBudgetGuard` bounds, and SSE keepalive interval bounds.
-/

import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.ServingBpePipelineSsot1129

open LeanSonic.Core.LowRustIR

-- ============================================================================
-- 1. Single-Source-of-Truth Constants (`qwen_bpe.rs`, `pipeline.rs`, `serving/mod.rs`)
-- ============================================================================

def qwenTokEndOfText1129 : Nat := 248044
def qwenTokImStart1129 : Nat := 248045
def qwenTokImEnd1129 : Nat := 248046
def qwenTokToolCallOpen1129 : Nat := 248058
def qwenTokToolCallClose1129 : Nat := 248059
def qwenTokToolRespOpen1129 : Nat := 248066
def qwenTokToolRespClose1129 : Nat := 248067
def qwenTokThinkOpen1129 : Nat := 248068
def qwenTokThinkClose1129 : Nat := 248069

def bpeLongPieceThresholdBytes1129 : Nat := 65
def bpeLongPieceMaxBytes1129 : Nat := 524288
def bpePieceCacheMinTextBytes1129 : Nat := 4096
def bpePieceCacheMinPieceBytes1129 : Nat := 4
def bpePieceCacheMaxPieceBytes1129 : Nat := 128
def bpePieceCacheSlots1129 : Nat := 1024
def bpePieceCacheSlotsLarge1129 : Nat := 4096
def bpePieceCacheLargeTextBytes1129 : Nat := 32768
def defaultPrefixCacheMaxKeyBytes1129 : Nat := 16777216

def glueStageCount1129 : Nat := 6
def thinkCloseTagLen1129 : Nat := 8
def thinkCloseMaxPendingLen1129 : Nat := 7
def scriptGuardUnlockWindowTokens1129 : Nat := 16
def scriptKindCount1129 : Nat := 12

def writtenToolCallCacheMaxEntries1129 : Nat := 4096
def syntheticEosTokenId1129 : Nat := 31
def syntheticEngineHiddenDim1129 : Nat := 64

-- Issue #1685: Symmetric 3-Variant CJK ScriptGuard (`JA` / `ZH-Hans` / `ZH-Hant`) SSOT
def cjkBmpBitmapWords1685 : Nat := 328
def scriptFilterModeOff1685 : Nat := 0
def scriptFilterModeAuto1685 : Nat := 1
def scriptFilterModeJa1685 : Nat := 2
def scriptFilterModeJaStrict1685 : Nat := 3
def scriptFilterModeZhHans1685 : Nat := 4
def scriptFilterModeZhHansStrict1685 : Nat := 5
def scriptFilterModeZhHant1685 : Nat := 6
def scriptFilterModeZhHantStrict1685 : Nat := 7
def scriptFilterModeCount1685 : Nat := 8

def cjkVariantNone1685 : Nat := 0
def cjkVariantJa1685 : Nat := 1
def cjkVariantZhHans1685 : Nat := 2
def cjkVariantZhHant1685 : Nat := 3
def cjkVariantCount1685 : Nat := 4

-- ============================================================================
-- 2. Pure Mathematical Specifications
-- ============================================================================

-- 2a. Qwen BPE & PrefixTokenCache
def qwen4IsControlToken1129 (tid : Nat) : Bool :=
  decide (qwenTokEndOfText1129 ≤ tid)

def qwenUntrustedTokenAllowed1129 (tid : Nat) : Bool :=
  decide (tid < qwenTokEndOfText1129)

def prefixCacheEntryOversized1129 (tokensLen maxCachedTokens keyBytes maxKeyBytes : Nat) : Bool :=
  decide (maxCachedTokens < tokensLen) || decide (maxKeyBytes < keyBytes)

def prefixCacheNeedsEvict1129
    (entriesLen maxEntries totalTokens addTokens maxCachedTokens totalKeyBytes addKeyBytes maxKeyBytes : Nat) :
    Bool :=
  decide (0 < entriesLen) &&
    (decide (maxEntries ≤ entriesLen) ||
      decide (maxCachedTokens < LeanSonic.Core.HardwareAxioms.satAdd64 totalTokens addTokens) ||
      decide (maxKeyBytes < LeanSonic.Core.HardwareAxioms.satAdd64 totalKeyBytes addKeyBytes))

def bpePieceCacheSlotsForText1129 (textBytes : Nat) : Nat :=
  if bpePieceCacheLargeTextBytes1129 ≤ textBytes then
    bpePieceCacheSlotsLarge1129
  else
    bpePieceCacheSlots1129

def prefixCacheClampMaxEntries1129 (maxEntries : Nat) : Nat :=
  Nat.max maxEntries 1

def prefixCacheClampBudget1129 (budget : Nat) : Nat :=
  Nat.max budget 1024

-- 2b. GlueStage & ThinkTagStreamParser & ScriptGuard
def glueStageCanEnter1129 (curIdx targetIdx : Nat) : Bool :=
  decide (curIdx ≤ targetIdx) && decide (targetIdx < glueStageCount1129)

def thinkIsQuoteDelim1129 (b : Nat) : Bool :=
  decide (b = 34) || decide (b = 39) || decide (b = 96)

def thinkPrefixKeepBound1129 (bufLen : Nat) : Nat :=
  Nat.min bufLen thinkCloseMaxPendingLen1129

def thinkHasFullCloseLen1129 (bufLen : Nat) : Bool :=
  decide (thinkCloseTagLen1129 ≤ bufLen)

def thinkSingleQuoteOpens1129 (hasBefore beforeIsAlnumOrCloser : Bool) : Bool :=
  !hasBefore || !beforeIsAlnumOrCloser

def thinkQuoteParityNext1129 (openNow byteMatchesDelim : Bool) : Bool :=
  if byteMatchesDelim then !openNow else openNow

def thinkCloseNeedsLookahead1129 (insideOpenQuote afterEqPendingLen : Bool) : Bool :=
  insideOpenQuote && afterEqPendingLen

def thinkCloseIsQuotedLiteral1129 (insideOpenQuote afterLtPendingLen afterByteEqQ : Bool) : Bool :=
  insideOpenQuote && afterLtPendingLen && afterByteEqQ

def thinkFinishClosesTag1129 (inThinking pendingEqCloseTag : Bool) : Bool :=
  inThinking && pendingEqCloseTag

def scriptGuardMaskActive1129
    (activeForPrompt permanentlyUnlocked inFencedCode inInlineCode : Bool) : Bool :=
  activeForPrompt && !permanentlyUnlocked && !inFencedCode && !inInlineCode

def scriptGuardWithinUnlockWindow1129 (pos prevPos : Nat) : Bool :=
  decide (pos - prevPos ≤ scriptGuardUnlockWindowTokens1129)

def scriptGuardIsFenceChar1129 (b : Nat) : Bool :=
  decide (b = 96) || decide (b = 126)

def scriptGuardIsFenceRun1129 (runLen ch : Nat) : Bool :=
  decide (3 ≤ runLen) && (decide (ch = 96) || decide (ch = 126))

def scriptGuardIsInlineToggle1129 (ch : Nat) (inFencedCode : Bool) (runLen : Nat) : Bool :=
  decide (ch = 96) && !inFencedCode && decide (runLen % 2 = 1)

def scriptGuardInlineResetNewline1129 (b : Nat) (inInlineCode : Bool) : Bool :=
  decide (b = 10) && inInlineCode

def scriptGuardShouldCommitRun1129 (runLen runChar : Nat) (inFencedCode : Bool) : Bool :=
  decide (3 ≤ runLen) || (decide (runLen = 1) && decide (runChar = 96) && !inFencedCode)

/-- Exact Unicode scalar script classifier matching `ScriptKind` (`0..=11`). -/
def scriptClassifyCodepoint1129 (cp : Nat) : Nat :=
  if (65 ≤ cp && cp ≤ 90) || (97 ≤ cp && cp ≤ 122) ||
     (0x00C0 ≤ cp && cp ≤ 0x024F) || (0x1E00 ≤ cp && cp ≤ 0x1EFF) then 1
  else if (0x3040 ≤ cp && cp ≤ 0x309F) || (0x30A0 ≤ cp && cp ≤ 0x30FF) ||
          (0xFF66 ≤ cp && cp ≤ 0xFF9F) then 2
  else if (0x4E00 ≤ cp && cp ≤ 0x9FFF) || (0x3400 ≤ cp && cp ≤ 0x4DBF) ||
          (0xF900 ≤ cp && cp ≤ 0xFAFF) || (0x20000 ≤ cp && cp ≤ 0x2CEAF) then 3
  else if (0x1100 ≤ cp && cp ≤ 0x11FF) || (0x3130 ≤ cp && cp ≤ 0x318F) ||
          (0xAC00 ≤ cp && cp ≤ 0xD7AF) then 4
  else if 0x0400 ≤ cp && cp ≤ 0x052F then 5
  else if (0x0600 ≤ cp && cp ≤ 0x06FF) || (0x0750 ≤ cp && cp ≤ 0x077F) then 6
  else if 0x0590 ≤ cp && cp ≤ 0x05FF then 7
  else if 0x0370 ≤ cp && cp ≤ 0x03FF then 8
  else if 0x0900 ≤ cp && cp ≤ 0x097F then 9
  else if 0x0E00 ≤ cp && cp ≤ 0x0E7F then 10
  else if cp ≤ 0x007F || (0x2000 ≤ cp && cp ≤ 0x27BF) ||
          (0x3000 ≤ cp && cp ≤ 0x303F) || (0xFF00 ≤ cp && cp ≤ 0xFF65) ||
          (0x1F000 ≤ cp && cp ≤ 0x1FAFF) then 0
  else 11

-- 2c. Serving Request Validation, ToolChoice, Parallel Tool Alignment & Caches
def requestExceedsContextBudget1129 (promptTokens maxTokens maxCtx : Nat) : Bool :=
  decide (maxCtx < LeanSonic.Core.HardwareAxioms.satAdd64 promptTokens maxTokens)

def enableThinkingForcesNone1129 (hasEnableThinking enableThinkingVal : Bool) : Bool :=
  hasEnableThinking && !enableThinkingVal

def streamIncludeUsageEffective1129 (includeUsage continuousUsageStats : Bool) : Bool :=
  includeUsage || continuousUsageStats

def msgHasUsablePayload1129 (hasContent hasToolCalls hasReasoning : Bool) : Bool :=
  hasContent || hasToolCalls || hasReasoning

def shouldRunParallelToolAlign1129 (anyToolCalls anyToolCallIds : Bool) : Bool :=
  anyToolCalls && anyToolCallIds

def parallelToolVecsAligned1129 (n tcsLen idsLen : Nat) (hasParts : Bool) (partsLen : Nat) : Bool :=
  decide (tcsLen = n) && decide (idsLen = n) && (!hasParts || decide (partsLen = n))

def parallelToolIsCandidateAssistant1129 (isAssistant : Bool) (declaredLen : Nat) : Bool :=
  isAssistant && decide (2 ≤ declaredLen)

def parallelToolRunMatchesDeclared1129 (runLen declaredLen : Nat) : Bool :=
  decide (runLen = declaredLen)

def parallelToolGroupBijective1129 (allPresent declaredDistinct respDistinct bijective : Bool) : Bool :=
  allPresent && declaredDistinct && respDistinct && bijective

def toolChoiceShouldForceRequired1129 (thinkingActive requiredTriggered : Bool) : Bool :=
  !thinkingActive && !requiredTriggered

def toolChoiceShouldForceNamed1129 (thinkingActive : Bool) (prefixCursor prefixLen : Nat) : Bool :=
  !thinkingActive && decide (prefixCursor < prefixLen)

def toolChoiceCloseEndsThinking1129 (thinkingActive hasCloseId emittedEqClose : Bool) : Bool :=
  thinkingActive && hasCloseId && emittedEqClose

def toolChoiceIsSatisfied1129
    (choiceKind : Nat) (requiredTriggered : Bool) (prefixCursor prefixLen : Nat) : Bool :=
  if choiceKind = 2 then requiredTriggered
  else if choiceKind = 3 then decide (prefixLen ≤ prefixCursor)
  else true

def logitMaskTidInBounds1129 (tid logitsLen : Nat) : Bool :=
  decide (tid < logitsLen)

def logitMaskShouldSuppressNonForced1129 (vid forcedTid : Nat) : Bool :=
  !(decide (vid = forcedTid))

def slotLogitMaskActive1129 (hasToolEnforcer hasGrammar : Bool) : Bool :=
  hasToolEnforcer || hasGrammar

def slotDecodeIsEos1129 (tokId eosId : Nat) : Bool :=
  decide (tokId = eosId)

def slotDecodeHasNextStep1129 (stepIdx maxNew : Nat) : Bool :=
  decide (LeanSonic.Core.HardwareAxioms.satAdd64 stepIdx 1 < maxNew)

def writtenCacheShouldEvict1129 (entriesLen cap : Nat) : Bool :=
  decide (0 < entriesLen) && decide (cap ≤ entriesLen)

def reasoningBudgetCanKeepThinking1129 (used budget : Nat) : Bool :=
  decide (used < budget)

def sseKeepaliveValid1129 (intervalMs minMs maxMs : Nat) : Bool :=
  decide (minMs ≤ intervalMs) && decide (intervalMs ≤ maxMs)

-- 2d. Extended Pipeline & Serving Canonical Predicates (`#1129`)
def scriptIsBmpHan1129 (cp : Nat) : Bool :=
  decide (0x4E00 ≤ cp) && decide (cp ≤ 0x9FFF)

def scriptIsExtHan1129 (cp : Nat) : Bool :=
  (decide (0x3400 ≤ cp) && decide (cp ≤ 0x4DBF)) ||
  (decide (0xF900 ≤ cp) && decide (cp ≤ 0xFAFF)) ||
  (decide (0x20000 ≤ cp) && decide (cp ≤ 0x2CEAF))

def scriptIsJoyoExtHan1129 (cp : Nat) : Bool :=
  decide (cp = 0x20B9F) || decide (cp = 0x2123D)

def scriptIsForeignBlockedJa1129 (cp : Nat) : Bool :=
  (decide (0x0400 ≤ cp) && decide (cp ≤ 0x052F)) ||
  (decide (0x0590 ≤ cp) && decide (cp ≤ 0x06FF)) ||
  (decide (0x0900 ≤ cp) && decide (cp ≤ 0x0E7F)) ||
  (decide (0x1100 ≤ cp) && decide (cp ≤ 0x11FF)) ||
  (decide (0x3130 ≤ cp) && decide (cp ≤ 0x318F)) ||
  (decide (0xAC00 ≤ cp) && decide (cp ≤ 0xD7AF))

def thinkHasPendingBytes1129 (len : Nat) : Bool :=
  decide (0 < len)

def thinkRouteToReasoning1129 (inThinking : Bool) : Bool :=
  inThinking

def thinkHasTrailingVisible1129 (after pendingLen : Nat) : Bool :=
  decide (after < pendingLen)

def scriptGuardFenceCloses1129 (inFencedCode : Bool) (fenceChar ch : Nat) : Bool :=
  inFencedCode && decide (fenceChar = ch)

def scriptGuardCanObserveHit1129 (active unlocked : Bool) : Bool :=
  active && !unlocked

def jsonIsDigit1129 (b : Nat) : Bool :=
  decide (48 ≤ b) && decide (b ≤ 57)

def jsonIsExp1129 (b : Nat) : Bool :=
  decide (b = 101) || decide (b = 69)

def jsonIsSign1129 (b : Nat) : Bool :=
  decide (b = 43) || decide (b = 45)

def jsonByteEq1129 (b target : Nat) : Bool :=
  decide (b = target)

def servingLenNonEmpty1129 (len : Nat) : Bool :=
  decide (0 < len)

def servingIdxInBounds1129 (idx len : Nat) : Bool :=
  decide (idx < len)

def writtenCacheTripleValid1129 (aLen bLen cLen : Nat) : Bool :=
  decide (0 < aLen) && decide (0 < bLen) && decide (0 < cLen)

def writtenCacheTcEligible1129 (recoveredMalformed : Bool) (idLen paramsLen : Nat) : Bool :=
  !recoveredMalformed && decide (0 < idLen) && decide (0 < paramsLen)

def reasoningCacheApplyEligible1129 (entriesLen msgsLen : Nat) : Bool :=
  decide (0 < entriesLen) && decide (0 < msgsLen)

def renderShouldEmitNoThink1129 (enableThinking : Bool) : Bool :=
  !enableThinking

-- 2e. Symmetric 3-Variant CJK ScriptGuard & Strict Long-Form Non-Unlocking Policy (`#1685`)
def scriptFilterIsStrict1685 (mode : Nat) : Bool :=
  decide (mode = scriptFilterModeJaStrict1685) ||
  decide (mode = scriptFilterModeZhHansStrict1685) ||
  decide (mode = scriptFilterModeZhHantStrict1685)

def scriptAutoDetectVariant1685 (hasKana : Bool) (hansExclCount hantExclCount : Nat) : Nat :=
  if hasKana then cjkVariantJa1685
  else if decide (0 < hansExclCount) && decide (hantExclCount = 0) then cjkVariantZhHans1685
  else if decide (0 < hantExclCount) && decide (hansExclCount = 0) then cjkVariantZhHant1685
  else cjkVariantNone1685

def scriptResolveTargetVariant1685
    (mode : Nat) (hasKana : Bool) (hansExclCount hantExclCount : Nat) : Nat :=
  if decide (mode = scriptFilterModeAuto1685) then
    scriptAutoDetectVariant1685 hasKana hansExclCount hantExclCount
  else if decide (mode = scriptFilterModeJa1685) || decide (mode = scriptFilterModeJaStrict1685) then
    cjkVariantJa1685
  else if decide (mode = scriptFilterModeZhHans1685) || decide (mode = scriptFilterModeZhHansStrict1685) then
    cjkVariantZhHans1685
  else if decide (mode = scriptFilterModeZhHant1685) || decide (mode = scriptFilterModeZhHantStrict1685) then
    cjkVariantZhHant1685
  else
    cjkVariantNone1685

def scriptGuardEffectiveMaskActive1685
    (mode targetVariant : Nat)
    (permanentlyUnlocked inFencedCode inInlineCode : Bool) : Bool :=
  decide (0 < mode) &&
  decide (mode < scriptFilterModeCount1685) &&
  decide (0 < targetVariant) &&
  decide (targetVariant < cjkVariantCount1685) &&
  !permanentlyUnlocked && !inFencedCode && !inInlineCode

def scriptGuardIsCrossScriptUnlockable1685 (scriptKind : Nat) : Bool :=
  decide (4 ≤ scriptKind) && decide (scriptKind ≤ 10)

def scriptGuardAllowsUnlock1685
    (mode targetVariant scriptKind pos prevPos : Nat) : Bool :=
  decide (0 < mode) &&
  decide (mode < scriptFilterModeCount1685) &&
  decide (0 < targetVariant) &&
  decide (targetVariant < cjkVariantCount1685) &&
  !(scriptFilterIsStrict1685 mode) &&
  scriptGuardIsCrossScriptUnlockable1685 scriptKind &&
  scriptGuardWithinUnlockWindow1129 pos prevPos

def scriptIsZhBlockedKana1685 (cp : Nat) : Bool :=
  (decide (0x3040 ≤ cp) && decide (cp ≤ 0x309F)) ||
  (decide (0x30A0 ≤ cp) && decide (cp ≤ 0x30FA)) ||
  (decide (0x30FC ≤ cp) && decide (cp ≤ 0x30FF)) ||
  (decide (0xFF66 ≤ cp) && decide (cp ≤ 0xFF9F))

def scriptIsZhHantCompatAllowed1685 (cp : Nat) : Bool :=
  decide (cp = 0xFA0C) || decide (cp = 0xFA0D)

-- ============================================================================
-- 3. Constructive Mathematical Theorems
-- ============================================================================

/-- Theorem 1 (`#1129` Special/Control Token Partition):
    Every canonical Qwen4 control token (`248,044..=248,069`) is rejected by
    `qwenUntrustedTokenAllowed1129`, and `qwen4IsControlToken1129` is the exact
    boolean complement of `qwenUntrustedTokenAllowed1129` for all token IDs. -/
theorem qwen4_control_token_partition_1129 (tid : Nat) :
    qwen4IsControlToken1129 tid = !(qwenUntrustedTokenAllowed1129 tid) ∧
    qwenUntrustedTokenAllowed1129 qwenTokEndOfText1129 = false ∧
    qwenUntrustedTokenAllowed1129 qwenTokImStart1129 = false ∧
    qwenUntrustedTokenAllowed1129 qwenTokImEnd1129 = false ∧
    qwenUntrustedTokenAllowed1129 qwenTokToolCallOpen1129 = false ∧
    qwenUntrustedTokenAllowed1129 qwenTokToolCallClose1129 = false ∧
    qwenUntrustedTokenAllowed1129 qwenTokToolRespOpen1129 = false ∧
    qwenUntrustedTokenAllowed1129 qwenTokToolRespClose1129 = false ∧
    qwenUntrustedTokenAllowed1129 qwenTokThinkOpen1129 = false ∧
    qwenUntrustedTokenAllowed1129 qwenTokThinkClose1129 = false := by
  refine ⟨?_, by decide, by decide, by decide, by decide, by decide, by decide, by decide, by decide, by decide⟩
  unfold qwen4IsControlToken1129 qwenUntrustedTokenAllowed1129
  by_cases h : qwenTokEndOfText1129 ≤ tid
  · have hlt : ¬ (tid < qwenTokEndOfText1129) := by omega
    simp [h, hlt]
  · have hlt : tid < qwenTokEndOfText1129 := by omega
    simp [h, hlt]

/-- Theorem 2 (`#1129` `GlueStage` Monotonicity & Total Bound):
    `glueStageCanEnter1129` forbids every backward transition (`targetIdx < curIdx`) and every
    out-of-range stage (`targetIdx ≥ 6`), and is reflexive + transitive on valid stages `< 6`. -/
theorem glue_stage_monotonic_1129 (a b c : Nat) :
    (b < a → glueStageCanEnter1129 a b = false) ∧
    (glueStageCount1129 ≤ b → glueStageCanEnter1129 a b = false) ∧
    (a < glueStageCount1129 → glueStageCanEnter1129 a a = true) ∧
    (glueStageCanEnter1129 a b = true → glueStageCanEnter1129 b c = true →
      glueStageCanEnter1129 a c = true) := by
  unfold glueStageCanEnter1129 glueStageCount1129
  refine ⟨fun h => by simp; omega, fun h => by simp; omega, fun h => by simp; omega, ?_⟩
  intro hab hbc
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hab hbc ⊢
  omega

/-- Theorem 3 (`#1129` `ThinkTagStreamParser` Pending Bound & Quote Parity Involution):
    1. Pending suffix hold length is always bounded in `0..=7` (`< 8 = |</think>|`).
    2. Toggling quote parity twice restores the exact original state (symmetric backticks
       `` `code`</think>`answer` `` have even parity before `</think>` -> genuine close).
    3. Needs-lookahead and quoted-literal-match are mutually exclusive whenever `after = len`
       vs `after < len`. -/
theorem think_parser_bounds_and_parity_1129 (bufLen : Nat) (openNow : Bool) :
    thinkPrefixKeepBound1129 bufLen ≤ thinkCloseMaxPendingLen1129 ∧
    thinkPrefixKeepBound1129 bufLen < thinkCloseTagLen1129 ∧
    thinkQuoteParityNext1129 (thinkQuoteParityNext1129 openNow true) true = openNow ∧
    thinkQuoteParityNext1129 openNow false = openNow ∧
    (thinkHasFullCloseLen1129 bufLen = true ↔ 8 ≤ bufLen) := by
  unfold thinkPrefixKeepBound1129 thinkCloseMaxPendingLen1129 thinkCloseTagLen1129
    thinkQuoteParityNext1129 thinkHasFullCloseLen1129
  refine ⟨Nat.min_le_right bufLen 7, Nat.lt_succ_of_le (Nat.min_le_right bufLen 7), ?_, rfl, ?_⟩
  · cases openNow <;> rfl
  · exact decide_eq_true_iff

/-- Theorem 4 (`#1129` `ScriptGuard` Classifier Range & Unlock-Window Safety):
    Every Unicode codepoint maps strictly inside `0..11` (`< scriptKindCount1129 = 12`),
    and `scriptGuardMaskActive1129` is `false` whenever permanently unlocked or inside fenced/inline code. -/
theorem script_guard_classifier_and_mask_1129
    (cp : Nat) (active unlocked fenced inlineCode : Bool) :
    scriptClassifyCodepoint1129 cp < scriptKindCount1129 ∧
    (unlocked = true ∨ fenced = true ∨ inlineCode = true →
      scriptGuardMaskActive1129 active unlocked fenced inlineCode = false) := by
  refine ⟨?_, ?_⟩
  · unfold scriptClassifyCodepoint1129 scriptKindCount1129
    have hIte : ∀ (b : Bool) (x y : Nat), x < 12 → y < 12 → (if b = true then x else y) < 12 := by
      intro b x y hx hy; cases b <;> simp [hx, hy]
    repeat (apply hIte; · decide)
    decide
  · intro h
    unfold scriptGuardMaskActive1129
    rcases h with h | h | h <;> simp [h]

/-- Theorem 5 (`#1129` Pre-Stream Context Length Rejection & Overflow Safety):
    Whenever `promptTokens + maxTokens > maxCtx` (including saturation at `u64::MAX`),
    `requestExceedsContextBudget1129` returns `true` (forcing `PreStreamError::context_length_exceeded`
    BEFORE SSE headers); whenever `promptTokens + maxTokens ≤ maxCtx ≤ u64MaxNat`, it returns `false`. -/
theorem request_context_budget_exact_1129
    (promptTokens maxTokens maxCtx : Nat) :
    (maxCtx < promptTokens + maxTokens ∧ maxCtx < LeanSonic.Core.HardwareAxioms.u64MaxNat →
      requestExceedsContextBudget1129 promptTokens maxTokens maxCtx = true) ∧
    (promptTokens + maxTokens ≤ maxCtx →
      requestExceedsContextBudget1129 promptTokens maxTokens maxCtx = false) := by
  unfold requestExceedsContextBudget1129 LeanSonic.Core.HardwareAxioms.satAdd64
  refine ⟨?_, ?_⟩
  · rintro ⟨hGt, hCtxLt⟩
    simp only [decide_eq_true_eq]
    have hMin : maxCtx < Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat (promptTokens + maxTokens) :=
      Nat.lt_min.mpr ⟨hCtxLt, hGt⟩
    exact hMin
  · intro hLe
    simp only [decide_eq_false_iff_not]
    have hMinLe : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat (promptTokens + maxTokens) ≤ maxCtx :=
      Nat.le_trans (Nat.min_le_right _ _) hLe
    omega

/-- Theorem 6 (`#1129` `PrefixTokenCache` Oversized Rejection & Non-Empty Eviction Guard):
    Entries exceeding `maxCachedTokens` or `maxKeyBytes` are always flagged oversized, and
    `prefixCacheNeedsEvict1129` is always `false` on an empty cache (`entriesLen = 0`). -/
theorem prefix_cache_bounds_1129
    (entriesLen maxEntries totalTokens addTokens maxCachedTokens totalKeyBytes addKeyBytes maxKeyBytes : Nat) :
    (maxCachedTokens < addTokens ∨ maxKeyBytes < addKeyBytes →
      prefixCacheEntryOversized1129 addTokens maxCachedTokens addKeyBytes maxKeyBytes = true) ∧
    (entriesLen = 0 →
      prefixCacheNeedsEvict1129
        entriesLen maxEntries totalTokens addTokens maxCachedTokens totalKeyBytes addKeyBytes maxKeyBytes = false) := by
  refine ⟨?_, ?_⟩
  · intro h
    unfold prefixCacheEntryOversized1129
    rcases h with h | h <;> simp [h]
  · intro h0
    subst h0
    unfold prefixCacheNeedsEvict1129
    simp

/-- Theorem 6b (`#1685` `off` Mode Non-Interference):
    `scriptFilterModeOff1685` always resolves to `cjkVariantNone1685` and never activates
    logit masking (`0-ULP` identity), and `cjkVariantNone1685` under `Auto` never masks. -/
theorem off_mode_never_masks_1685
    (hasKana unlocked fenced inlineCode : Bool)
    (hansExcl hantExcl targetVariant : Nat) :
    scriptResolveTargetVariant1685 scriptFilterModeOff1685 hasKana hansExcl hantExcl =
      cjkVariantNone1685 ∧
    scriptGuardEffectiveMaskActive1685
      scriptFilterModeOff1685 targetVariant unlocked fenced inlineCode = false ∧
    scriptGuardEffectiveMaskActive1685
      scriptFilterModeAuto1685 cjkVariantNone1685 unlocked fenced inlineCode = false := by
  refine ⟨?_, ?_, ?_⟩
  · unfold scriptResolveTargetVariant1685 scriptFilterModeOff1685 scriptFilterModeAuto1685
      scriptFilterModeJa1685 scriptFilterModeJaStrict1685 scriptFilterModeZhHans1685
      scriptFilterModeZhHansStrict1685 scriptFilterModeZhHant1685 scriptFilterModeZhHantStrict1685
      cjkVariantNone1685
    rfl
  · unfold scriptGuardEffectiveMaskActive1685 scriptFilterModeOff1685
    simp
  · unfold scriptGuardEffectiveMaskActive1685 cjkVariantNone1685
    simp

/-- Theorem 6c (`#1685` Strict Mode & Intra-CJK Long-Form Non-Unlocking):
    Neither `*-strict` modes (`ja-strict`, `zh-hans-strict`, `zh-hant-strict`) nor same-family
    CJK Hanzi (`scriptKind = 3`) / Kana (`scriptKind = 2`) hits can EVER trigger permanent
    unlock across any window position (`0%` long-form double-hit unlock bypass). -/
theorem strict_mode_never_unlocks_cjk_1685
    (mode targetVariant scriptKind pos prevPos : Nat)
    (h : scriptFilterIsStrict1685 mode = true ∨ scriptKind = 3 ∨ scriptKind = 2) :
    scriptGuardAllowsUnlock1685 mode targetVariant scriptKind pos prevPos = false := by
  unfold scriptGuardAllowsUnlock1685 scriptGuardIsCrossScriptUnlockable1685
  rcases h with hStrict | hHan | hKana
  · simp [hStrict]
  · subst hHan; simp
  · subst hKana; simp

/-- Theorem 6d (`#1685` Fenced & Inline Code Span Exemption):
    Active fenced code blocks (` ``` ` / `~~~`) and inline code spans (`` `...` ``) always
    exempt token logits from script masking, even under `*-strict` modes. -/
theorem code_span_always_exempt_1685
    (mode targetVariant : Nat)
    (unlocked fenced inlineCode : Bool)
    (hCode : fenced = true ∨ inlineCode = true) :
    scriptGuardEffectiveMaskActive1685 mode targetVariant unlocked fenced inlineCode = false := by
  unfold scriptGuardEffectiveMaskActive1685
  rcases hCode with hF | hI
  · simp [hF]
  · simp [hI]

/-- Theorem 6e (`#1685` Disjoint `Auto` CJK Variant Detection & Ambiguous Safe Fallback):
    1. Every resolved target variant lies strictly within `0..3` (`< cjkVariantCount1685 = 4`).
    2. Presence of Kana selects `cjkVariantJa1685`.
    3. Absence of Kana with Simplified-exclusive Hanzi (`hansExcl > 0, hantExcl = 0`) selects `ZhHans`.
    4. Absence of Kana with Traditional-exclusive Hanzi (`hantExcl > 0, hansExcl = 0`) selects `ZhHant`.
    5. Shared-only Hanzi (`0, 0`) or mixed-exclusive Hanzi (`> 0, > 0`) without Kana falls back
       safely to `cjkVariantNone1685` (`0` false positives). -/
theorem auto_detection_disjoint_fallback_1685
    (mode hansExcl hantExcl : Nat) (hasKana : Bool) :
    scriptResolveTargetVariant1685 mode hasKana hansExcl hantExcl < cjkVariantCount1685 ∧
    (hasKana = true →
      scriptAutoDetectVariant1685 hasKana hansExcl hantExcl = cjkVariantJa1685) ∧
    (hasKana = false → 0 < hansExcl → hantExcl = 0 →
      scriptAutoDetectVariant1685 hasKana hansExcl hantExcl = cjkVariantZhHans1685) ∧
    (hasKana = false → 0 < hantExcl → hansExcl = 0 →
      scriptAutoDetectVariant1685 hasKana hansExcl hantExcl = cjkVariantZhHant1685) ∧
    (hasKana = false → ((hansExcl = 0 ∧ hantExcl = 0) ∨ (0 < hansExcl ∧ 0 < hantExcl)) →
      scriptAutoDetectVariant1685 hasKana hansExcl hantExcl = cjkVariantNone1685) := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · unfold scriptResolveTargetVariant1685 scriptAutoDetectVariant1685 cjkVariantCount1685
      cjkVariantNone1685 cjkVariantJa1685 cjkVariantZhHans1685 cjkVariantZhHant1685
    have hIte : ∀ (b : Bool) (x y : Nat), x < 4 → y < 4 → (if b = true then x else y) < 4 := by
      intro b x y hx hy; cases b <;> simp [hx, hy]
    apply hIte
    · cases hasKana <;> simp
      by_cases h1 : 0 < hansExcl ∧ hantExcl = 0 <;> simp [h1]
      by_cases h2 : 0 < hantExcl ∧ hansExcl = 0 <;> simp [h2]
    · repeat (apply hIte; · decide)
      decide
  · intro hK
    unfold scriptAutoDetectVariant1685
    simp [hK]
  · intro hK hS hT
    unfold scriptAutoDetectVariant1685
    simp [hK, hS, hT]
  · intro hK hT hS
    unfold scriptAutoDetectVariant1685
    simp [hK, hT, hS]
  · intro hK hAmb
    unfold scriptAutoDetectVariant1685
    rcases hAmb with ⟨hS0, hT0⟩ | ⟨hSp, hTp⟩
    · simp [hK, hS0, hT0]
    · have hSn : ¬ (hansExcl = 0) := by omega
      have hTn : ¬ (hantExcl = 0) := by omega
      simp [hK, hSp, hTp, hSn, hTn]

/-- Theorem 6f (`#1685` Subset-Argmax Fast-Accept `0-ULP` Identity):
    If `bestId` is the deterministic lowest-ID-tie-break argmax over the full vocabulary `V`
    and `allow bestId = true`, then `bestId` dominates every allowed token `j` (`L j ≤ L bestId`,
    with strict `<` for all `j < bestId`), justifying `O(1)` `allow.is_allowed(cand_tok)` fast-accept
    without reading or scanning full-vocabulary logits on unhit greedy steps. -/
theorem masked_argmax_subset_fast_accept_1685
    (L : Nat → Int) (allow : Nat → Bool) (vocabSize bestId j : Nat)
    (_hBestLt : bestId < vocabSize)
    (hMax : ∀ i, i < vocabSize → L i ≤ L bestId)
    (hTie : ∀ i, i < bestId → L i < L bestId)
    (_hBestAllow : allow bestId = true)
    (hJLt : j < vocabSize)
    (_hJAllow : allow j = true) :
    L j ≤ L bestId ∧ (j < bestId → L j < L bestId) := by
  exact ⟨hMax j hJLt, fun hLt => hTie j hLt⟩

-- ============================================================================
-- 4. LowRustIR Declarations & Universal Equivalence
-- ============================================================================

def irQwen4IsControlToken1129Expr : BoolExpr :=
  .le (.lit qwenTokEndOfText1129) (.var "tid")

def irQwenUntrustedTokenAllowed1129Expr : BoolExpr :=
  .lt (.var "tid") (.lit qwenTokEndOfText1129)

def irPrefixCacheEntryOversized1129Expr : BoolExpr :=
  .or (.lt (.var "max_cached_tokens") (.var "tokens_len"))
      (.lt (.var "max_key_bytes") (.var "key_bytes"))

def irPrefixCacheNeedsEvict1129Expr : BoolExpr :=
  .and (.lt (.lit 0) (.var "entries_len"))
    (.or (.le (.var "max_entries") (.var "entries_len"))
      (.or (.lt (.var "max_cached_tokens") (.satAdd (.var "total_tokens") (.var "add_tokens")))
           (.lt (.var "max_key_bytes") (.satAdd (.var "total_key_bytes") (.var "add_key_bytes")))))

def irBpePieceCacheSlots1129Expr : U64Expr :=
  .ite (.le (.lit bpePieceCacheLargeTextBytes1129) (.var "text_bytes"))
    (.lit bpePieceCacheSlotsLarge1129)
    (.lit bpePieceCacheSlots1129)

def irPrefixCacheClampMaxEntries1129Expr : U64Expr :=
  .max (.var "max_entries") (.lit 1)

def irPrefixCacheClampBudget1129Expr : U64Expr :=
  .max (.var "budget") (.lit 1024)

def irGlueStageCanEnter1129Expr : BoolExpr :=
  .and (.le (.var "cur_idx") (.var "target_idx"))
       (.lt (.var "target_idx") (.lit glueStageCount1129))

def irThinkIsQuoteDelim1129Expr : BoolExpr :=
  .or (.eq (.var "b") (.lit 34))
    (.or (.eq (.var "b") (.lit 39)) (.eq (.var "b") (.lit 96)))

def irThinkPrefixKeepBound1129Expr : U64Expr :=
  .min (.var "buf_len") (.lit thinkCloseMaxPendingLen1129)

def irThinkHasFullCloseLen1129Expr : BoolExpr :=
  .le (.lit thinkCloseTagLen1129) (.var "buf_len")

def irThinkSingleQuoteOpens1129Expr : BoolExpr :=
  .or (.not (.var "has_before")) (.not (.var "before_is_alnum_or_closer"))

def irThinkQuoteParityNext1129Expr : BoolExpr :=
  .ite (.var "byte_matches_delim") (.not (.var "open_now")) (.var "open_now")

def irThinkCloseNeedsLookahead1129Expr : BoolExpr :=
  .and (.var "inside_open_quote") (.var "after_eq_pending_len")

def irThinkCloseIsQuotedLiteral1129Expr : BoolExpr :=
  .and (.var "inside_open_quote")
    (.and (.var "after_lt_pending_len") (.var "after_byte_eq_q"))

def irThinkFinishClosesTag1129Expr : BoolExpr :=
  .and (.var "in_thinking") (.var "pending_eq_close_tag")

def irScriptGuardMaskActive1129Expr : BoolExpr :=
  .and (.var "active_for_prompt")
    (.and (.not (.var "permanently_unlocked"))
      (.and (.not (.var "in_fenced_code")) (.not (.var "in_inline_code"))))

def irScriptGuardWithinUnlockWindow1129Expr : BoolExpr :=
  .le (.satSub (.var "pos") (.var "prev_pos")) (.lit scriptGuardUnlockWindowTokens1129)

def irScriptGuardIsFenceChar1129Expr : BoolExpr :=
  .or (.eq (.var "b") (.lit 96)) (.eq (.var "b") (.lit 126))

def irScriptGuardIsFenceRun1129Expr : BoolExpr :=
  .and (.le (.lit 3) (.var "run_len"))
    (.or (.eq (.var "ch") (.lit 96)) (.eq (.var "ch") (.lit 126)))

def irScriptGuardIsInlineToggle1129Expr : BoolExpr :=
  .and (.eq (.var "ch") (.lit 96))
    (.and (.not (.var "in_fenced_code"))
      (.eq (.mod (.var "run_len") (.lit 2)) (.lit 1)))

def irScriptGuardInlineResetNewline1129Expr : BoolExpr :=
  .and (.eq (.var "b") (.lit 10)) (.var "in_inline_code")

def irScriptGuardShouldCommitRun1129Expr : BoolExpr :=
  .or (.le (.lit 3) (.var "run_len"))
    (.and (.eq (.var "run_len") (.lit 1))
      (.and (.eq (.var "run_char") (.lit 96)) (.not (.var "in_fenced_code"))))

private def inRange (lo hi : Nat) : BoolExpr :=
  .and (.le (.lit lo) (.var "cp")) (.le (.var "cp") (.lit hi))

def irScriptClassifyCodepoint1129Expr : U64Expr :=
  .ite (.or (inRange 65 90) (.or (inRange 97 122) (.or (inRange 0x00C0 0x024F) (inRange 0x1E00 0x1EFF)))) (.lit 1) <|
  .ite (.or (inRange 0x3040 0x309F) (.or (inRange 0x30A0 0x30FF) (inRange 0xFF66 0xFF9F))) (.lit 2) <|
  .ite (.or (inRange 0x4E00 0x9FFF) (.or (inRange 0x3400 0x4DBF) (.or (inRange 0xF900 0xFAFF) (inRange 0x20000 0x2CEAF)))) (.lit 3) <|
  .ite (.or (inRange 0x1100 0x11FF) (.or (inRange 0x3130 0x318F) (inRange 0xAC00 0xD7AF))) (.lit 4) <|
  .ite (inRange 0x0400 0x052F) (.lit 5) <|
  .ite (.or (inRange 0x0600 0x06FF) (inRange 0x0750 0x077F)) (.lit 6) <|
  .ite (inRange 0x0590 0x05FF) (.lit 7) <|
  .ite (inRange 0x0370 0x03FF) (.lit 8) <|
  .ite (inRange 0x0900 0x097F) (.lit 9) <|
  .ite (inRange 0x0E00 0x0E7F) (.lit 10) <|
  .ite (.or (.le (.var "cp") (.lit 0x007F))
        (.or (inRange 0x2000 0x27BF)
          (.or (inRange 0x3000 0x303F)
            (.or (inRange 0xFF00 0xFF65) (inRange 0x1F000 0x1FAFF))))) (.lit 0) (.lit 11)

def irRequestExceedsContextBudget1129Expr : BoolExpr :=
  .lt (.var "max_ctx") (.satAdd (.var "prompt_tokens") (.var "max_tokens"))

def irEnableThinkingForcesNone1129Expr : BoolExpr :=
  .and (.var "has_enable_thinking") (.not (.var "enable_thinking_val"))

def irStreamIncludeUsageEffective1129Expr : BoolExpr :=
  .or (.var "include_usage") (.var "continuous_usage_stats")

def irMsgHasUsablePayload1129Expr : BoolExpr :=
  .or (.var "has_content") (.or (.var "has_tool_calls") (.var "has_reasoning"))

def irShouldRunParallelToolAlign1129Expr : BoolExpr :=
  .and (.var "any_tool_calls") (.var "any_tool_call_ids")

def irParallelToolVecsAligned1129Expr : BoolExpr :=
  .and (.eq (.var "tcs_len") (.var "n"))
    (.and (.eq (.var "ids_len") (.var "n"))
      (.or (.not (.var "has_parts")) (.eq (.var "parts_len") (.var "n"))))

def irParallelToolIsCandidateAssistant1129Expr : BoolExpr :=
  .and (.var "is_assistant") (.le (.lit 2) (.var "declared_len"))

def irParallelToolRunMatchesDeclared1129Expr : BoolExpr :=
  .eq (.var "run_len") (.var "declared_len")

def irParallelToolGroupBijective1129Expr : BoolExpr :=
  .and (.var "all_present")
    (.and (.var "declared_distinct") (.and (.var "resp_distinct") (.var "bijective")))

def irToolChoiceShouldForceRequired1129Expr : BoolExpr :=
  .and (.not (.var "thinking_active")) (.not (.var "required_triggered"))

def irToolChoiceShouldForceNamed1129Expr : BoolExpr :=
  .and (.not (.var "thinking_active")) (.lt (.var "prefix_cursor") (.var "prefix_len"))

def irToolChoiceCloseEndsThinking1129Expr : BoolExpr :=
  .and (.var "thinking_active") (.and (.var "has_close_id") (.var "emitted_eq_close"))

def irToolChoiceIsSatisfied1129Expr : BoolExpr :=
  .ite (.eq (.var "choice_kind") (.lit 2)) (.var "required_triggered")
    (.ite (.eq (.var "choice_kind") (.lit 3)) (.le (.var "prefix_len") (.var "prefix_cursor"))
      (.lit true))

def irLogitMaskTidInBounds1129Expr : BoolExpr :=
  .lt (.var "tid") (.var "logits_len")

def irLogitMaskShouldSuppressNonForced1129Expr : BoolExpr :=
  .not (.eq (.var "vid") (.var "forced_tid"))

def irSlotLogitMaskActive1129Expr : BoolExpr :=
  .or (.var "has_tool_enforcer") (.var "has_grammar")

def irSlotDecodeIsEos1129Expr : BoolExpr :=
  .eq (.var "tok_id") (.var "eos_id")

def irSlotDecodeHasNextStep1129Expr : BoolExpr :=
  .lt (.satAdd (.var "step_idx") (.lit 1)) (.var "max_new")

def irWrittenCacheShouldEvict1129Expr : BoolExpr :=
  .and (.lt (.lit 0) (.var "entries_len")) (.le (.var "cap") (.var "entries_len"))

def irReasoningBudgetCanKeepThinking1129Expr : BoolExpr :=
  .lt (.var "used") (.var "budget")

def irSseKeepaliveValid1129Expr : BoolExpr :=
  .and (.le (.var "min_ms") (.var "interval_ms")) (.le (.var "interval_ms") (.var "max_ms"))

def irScriptIsBmpHan1129Expr : BoolExpr :=
  inRange 0x4E00 0x9FFF

def irScriptIsExtHan1129Expr : BoolExpr :=
  .or (inRange 0x3400 0x4DBF) (.or (inRange 0xF900 0xFAFF) (inRange 0x20000 0x2CEAF))

def irScriptIsJoyoExtHan1129Expr : BoolExpr :=
  .or (.eq (.var "cp") (.lit 0x20B9F)) (.eq (.var "cp") (.lit 0x2123D))

def irScriptIsForeignBlockedJa1129Expr : BoolExpr :=
  .or (inRange 0x0400 0x052F)
    (.or (inRange 0x0590 0x06FF)
      (.or (inRange 0x0900 0x0E7F)
        (.or (inRange 0x1100 0x11FF)
          (.or (inRange 0x3130 0x318F) (inRange 0xAC00 0xD7AF)))))

def irThinkHasPendingBytes1129Expr : BoolExpr :=
  .lt (.lit 0) (.var "len")

def irThinkRouteToReasoning1129Expr : BoolExpr :=
  .var "in_thinking"

def irThinkHasTrailingVisible1129Expr : BoolExpr :=
  .lt (.var "after") (.var "pending_len")

def irScriptGuardFenceCloses1129Expr : BoolExpr :=
  .and (.var "in_fenced_code") (.eq (.var "fence_char") (.var "ch"))

def irScriptGuardCanObserveHit1129Expr : BoolExpr :=
  .and (.var "active_for_prompt") (.not (.var "permanently_unlocked"))

def irJsonIsDigit1129Expr : BoolExpr :=
  .and (.le (.lit 48) (.var "b")) (.le (.var "b") (.lit 57))

def irJsonIsExp1129Expr : BoolExpr :=
  .or (.eq (.var "b") (.lit 101)) (.eq (.var "b") (.lit 69))

def irJsonIsSign1129Expr : BoolExpr :=
  .or (.eq (.var "b") (.lit 43)) (.eq (.var "b") (.lit 45))

def irJsonByteEq1129Expr : BoolExpr :=
  .eq (.var "b") (.var "target")

def irServingLenNonEmpty1129Expr : BoolExpr :=
  .lt (.lit 0) (.var "len")

def irServingIdxInBounds1129Expr : BoolExpr :=
  .lt (.var "idx") (.var "len")

def irWrittenCacheTripleValid1129Expr : BoolExpr :=
  .and (.lt (.lit 0) (.var "a_len"))
    (.and (.lt (.lit 0) (.var "b_len")) (.lt (.lit 0) (.var "c_len")))

def irWrittenCacheTcEligible1129Expr : BoolExpr :=
  .and (.not (.var "recovered_malformed"))
    (.and (.lt (.lit 0) (.var "id_len")) (.lt (.lit 0) (.var "params_len")))

def irReasoningCacheApplyEligible1129Expr : BoolExpr :=
  .and (.lt (.lit 0) (.var "entries_len")) (.lt (.lit 0) (.var "msgs_len"))

def irRenderShouldEmitNoThink1129Expr : BoolExpr :=
  .not (.var "enable_thinking")

-- Issue #1685 LowRustIR expressions
def irScriptFilterIsStrict1685Expr : BoolExpr :=
  .or (.eq (.var "mode") (.lit scriptFilterModeJaStrict1685))
    (.or (.eq (.var "mode") (.lit scriptFilterModeZhHansStrict1685))
         (.eq (.var "mode") (.lit scriptFilterModeZhHantStrict1685)))

def irScriptAutoDetectVariant1685Expr : U64Expr :=
  .ite (.var "has_kana") (.lit cjkVariantJa1685) <|
  .ite (.and (.lt (.lit 0) (.var "hans_excl_count")) (.eq (.var "hant_excl_count") (.lit 0)))
    (.lit cjkVariantZhHans1685) <|
  .ite (.and (.lt (.lit 0) (.var "hant_excl_count")) (.eq (.var "hans_excl_count") (.lit 0)))
    (.lit cjkVariantZhHant1685)
    (.lit cjkVariantNone1685)

def irScriptResolveTargetVariant1685Expr : U64Expr :=
  .ite (.eq (.var "mode") (.lit scriptFilterModeAuto1685))
    irScriptAutoDetectVariant1685Expr <|
  .ite (.or (.eq (.var "mode") (.lit scriptFilterModeJa1685))
            (.eq (.var "mode") (.lit scriptFilterModeJaStrict1685)))
    (.lit cjkVariantJa1685) <|
  .ite (.or (.eq (.var "mode") (.lit scriptFilterModeZhHans1685))
            (.eq (.var "mode") (.lit scriptFilterModeZhHansStrict1685)))
    (.lit cjkVariantZhHans1685) <|
  .ite (.or (.eq (.var "mode") (.lit scriptFilterModeZhHant1685))
            (.eq (.var "mode") (.lit scriptFilterModeZhHantStrict1685)))
    (.lit cjkVariantZhHant1685)
    (.lit cjkVariantNone1685)

def irScriptGuardEffectiveMaskActive1685Expr : BoolExpr :=
  .and (.lt (.lit 0) (.var "mode"))
    (.and (.lt (.var "mode") (.lit scriptFilterModeCount1685))
      (.and (.lt (.lit 0) (.var "target_variant"))
        (.and (.lt (.var "target_variant") (.lit cjkVariantCount1685))
          (.and (.not (.var "permanently_unlocked"))
            (.and (.not (.var "in_fenced_code")) (.not (.var "in_inline_code")))))))

def irScriptGuardAllowsUnlock1685Expr : BoolExpr :=
  .and (.lt (.lit 0) (.var "mode"))
    (.and (.lt (.var "mode") (.lit scriptFilterModeCount1685))
      (.and (.lt (.lit 0) (.var "target_variant"))
        (.and (.lt (.var "target_variant") (.lit cjkVariantCount1685))
          (.and (.not irScriptFilterIsStrict1685Expr)
            (.and (.and (.le (.lit 4) (.var "script_kind")) (.le (.var "script_kind") (.lit 10)))
              irScriptGuardWithinUnlockWindow1129Expr)))))

def irScriptIsZhBlockedKana1685Expr : BoolExpr :=
  .or (inRange 0x3040 0x309F)
    (.or (inRange 0x30A0 0x30FA)
      (.or (inRange 0x30FC 0x30FF) (inRange 0xFF66 0xFF9F)))

def irScriptIsZhHantCompatAllowed1685Expr : BoolExpr :=
  .or (.eq (.var "cp") (.lit 0xFA0C)) (.eq (.var "cp") (.lit 0xFA0D))

def servingBpePipelineSsot1129Fns : List FnDecl :=
  [ { name := "qwen4_is_control_token_1129_ir"
      doc := "SSOT #1129 Qwen4 special/control token membership (`tid >= 248_044`)."
      params := [("tid", .u64)]
      body := .retBool irQwen4IsControlToken1129Expr }
  , { name := "qwen_untrusted_token_allowed_1129_ir"
      doc := "SSOT #1129 untrusted-text injection guard (`tid < 248_044`)."
      params := [("tid", .u64)]
      body := .retBool irQwenUntrustedTokenAllowed1129Expr }
  , { name := "prefix_cache_entry_oversized_1129_ir"
      doc := "SSOT #1129 PrefixTokenCache oversized-entry guard."
      params := [("tokens_len", .u64), ("max_cached_tokens", .u64), ("key_bytes", .u64), ("max_key_bytes", .u64)]
      body := .retBool irPrefixCacheEntryOversized1129Expr }
  , { name := "prefix_cache_needs_evict_1129_ir"
      doc := "SSOT #1129 PrefixTokenCache bounded LRU eviction loop guard."
      params :=
        [ ("entries_len", .u64), ("max_entries", .u64)
        , ("total_tokens", .u64), ("add_tokens", .u64), ("max_cached_tokens", .u64)
        , ("total_key_bytes", .u64), ("add_key_bytes", .u64), ("max_key_bytes", .u64) ]
      body := .retBool irPrefixCacheNeedsEvict1129Expr }
  , { name := "bpe_piece_cache_slots_1129_ir"
      doc := "SSOT #1129 per-call BPE piece-cache slot selector (`4096` if >= 32 KiB else `1024`)."
      params := [("text_bytes", .u64)]
      body := .retU64 irBpePieceCacheSlots1129Expr }
  , { name := "prefix_cache_clamp_max_entries_1129_ir"
      doc := "SSOT #1129 PrefixTokenCache minimum max_entries floor (`>= 1`)."
      params := [("max_entries", .u64)]
      body := .retU64 irPrefixCacheClampMaxEntries1129Expr }
  , { name := "prefix_cache_clamp_budget_1129_ir"
      doc := "SSOT #1129 PrefixTokenCache minimum token/key-byte budget floor (`>= 1024`)."
      params := [("budget", .u64)]
      body := .retU64 irPrefixCacheClampBudget1129Expr }
  , { name := "glue_stage_can_enter_1129_ir"
      doc := "SSOT #1129 GlueStage monotonic progression guard (`cur_idx <= target_idx < 6`)."
      params := [("cur_idx", .u64), ("target_idx", .u64)]
      body := .retBool irGlueStageCanEnter1129Expr }
  , { name := "think_is_quote_delim_1129_ir"
      doc := "SSOT #1129 ThinkTagStreamParser quote-delimiter predicate (`\"`, `'`, `` ` ``)."
      params := [("b", .u64)]
      body := .retBool irThinkIsQuoteDelim1129Expr }
  , { name := "think_prefix_keep_bound_1129_ir"
      doc := "SSOT #1129 ThinkTagStreamParser max pending `</think>` prefix length (`min(buf_len, 7)`)."
      params := [("buf_len", .u64)]
      body := .retU64 irThinkPrefixKeepBound1129Expr }
  , { name := "think_has_full_close_len_1129_ir"
      doc := "SSOT #1129 ThinkTagStreamParser full `</think>` length guard (`buf_len >= 8`)."
      params := [("buf_len", .u64)]
      body := .retBool irThinkHasFullCloseLen1129Expr }
  , { name := "think_single_quote_opens_1129_ir"
      doc := "SSOT #1129 ThinkTagStreamParser apostrophe vs opening single-quote guard."
      params := [("has_before", .bool), ("before_is_alnum_or_closer", .bool)]
      body := .retBool irThinkSingleQuoteOpens1129Expr }
  , { name := "think_quote_parity_next_1129_ir"
      doc := "SSOT #1129 ThinkTagStreamParser backtick/quote parity transition."
      params := [("open_now", .bool), ("byte_matches_delim", .bool)]
      body := .retBool irThinkQuoteParityNext1129Expr }
  , { name := "think_close_needs_lookahead_1129_ir"
      doc := "SSOT #1129 ThinkTagStreamParser 1-byte lookahead guard when `</think>` ends pending inside open quote."
      params := [("inside_open_quote", .bool), ("after_eq_pending_len", .bool)]
      body := .retBool irThinkCloseNeedsLookahead1129Expr }
  , { name := "think_close_is_quoted_literal_1129_ir"
      doc := "SSOT #1129 ThinkTagStreamParser quoted literal `q</think>q` guard inside reasoning."
      params := [("inside_open_quote", .bool), ("after_lt_pending_len", .bool), ("after_byte_eq_q", .bool)]
      body := .retBool irThinkCloseIsQuotedLiteral1129Expr }
  , { name := "think_finish_closes_tag_1129_ir"
      doc := "SSOT #1129 ThinkTagStreamParser end-of-stream bare `</think>` close guard."
      params := [("in_thinking", .bool), ("pending_eq_close_tag", .bool)]
      body := .retBool irThinkFinishClosesTag1129Expr }
  , { name := "script_guard_mask_active_1129_ir"
      doc := "SSOT #1129 ScriptGuardState logit-mask activation predicate."
      params :=
        [ ("active_for_prompt", .bool), ("permanently_unlocked", .bool)
        , ("in_fenced_code", .bool), ("in_inline_code", .bool) ]
      body := .retBool irScriptGuardMaskActive1129Expr }
  , { name := "script_guard_within_unlock_window_1129_ir"
      doc := "SSOT #1129 ScriptGuardState 16-token adaptive unlock window predicate."
      params := [("pos", .u64), ("prev_pos", .u64)]
      body := .retBool irScriptGuardWithinUnlockWindow1129Expr }
  , { name := "script_guard_is_fence_char_1129_ir"
      doc := "SSOT #1129 ScriptGuardState markdown fence delimiter check (`` ` `` or `~`)."
      params := [("b", .u64)]
      body := .retBool irScriptGuardIsFenceChar1129Expr }
  , { name := "script_guard_is_fence_run_1129_ir"
      doc := "SSOT #1129 ScriptGuardState fenced code block toggle guard (`len >= 3` fence run)."
      params := [("run_len", .u64), ("ch", .u64)]
      body := .retBool irScriptGuardIsFenceRun1129Expr }
  , { name := "script_guard_is_inline_toggle_1129_ir"
      doc := "SSOT #1129 ScriptGuardState inline backtick parity toggle guard."
      params := [("ch", .u64), ("in_fenced_code", .bool), ("run_len", .u64)]
      body := .retBool irScriptGuardIsInlineToggle1129Expr }
  , { name := "script_guard_inline_reset_newline_1129_ir"
      doc := "SSOT #1129 ScriptGuardState newline inline-code reset guard."
      params := [("b", .u64), ("in_inline_code", .bool)]
      body := .retBool irScriptGuardInlineResetNewline1129Expr }
  , { name := "script_guard_should_commit_run_1129_ir"
      doc := "SSOT #1129 ScriptGuardState end-of-token fence/inline run commit guard."
      params := [("run_len", .u64), ("run_char", .u64), ("in_fenced_code", .bool)]
      body := .retBool irScriptGuardShouldCommitRun1129Expr }
  , { name := "script_classify_codepoint_1129_ir"
      doc := "SSOT #1129 Unicode scalar `ScriptKind` classifier (`0..=11`)."
      params := [("cp", .u64)]
      body := .retU64 irScriptClassifyCodepoint1129Expr }
  , { name := "request_exceeds_context_budget_1129_ir"
      doc := "SSOT #1129 PreStreamError `prompt_tokens + max_tokens > max_ctx` overflow-safe guard."
      params := [("prompt_tokens", .u64), ("max_tokens", .u64), ("max_ctx", .u64)]
      body := .retBool irRequestExceedsContextBudget1129Expr }
  , { name := "enable_thinking_forces_none_1129_ir"
      doc := "SSOT #1129 `enable_thinking: false` overrides `reasoning_effort` to `\"none\"`."
      params := [("has_enable_thinking", .bool), ("enable_thinking_val", .bool)]
      body := .retBool irEnableThinkingForcesNone1129Expr }
  , { name := "stream_include_usage_effective_1129_ir"
      doc := "SSOT #1129 OpenAI `stream_options` effective `include_usage` guard."
      params := [("include_usage", .bool), ("continuous_usage_stats", .bool)]
      body := .retBool irStreamIncludeUsageEffective1129Expr }
  , { name := "msg_has_usable_payload_1129_ir"
      doc := "SSOT #1129 OpenAI message inclusion guard (content / tool_calls / reasoning)."
      params := [("has_content", .bool), ("has_tool_calls", .bool), ("has_reasoning", .bool)]
      body := .retBool irMsgHasUsablePayload1129Expr }
  , { name := "should_run_parallel_tool_align_1129_ir"
      doc := "SSOT #1129 parallel `tool_call_id` alignment activation guard."
      params := [("any_tool_calls", .bool), ("any_tool_call_ids", .bool)]
      body := .retBool irShouldRunParallelToolAlign1129Expr }
  , { name := "parallel_tool_vecs_aligned_1129_ir"
      doc := "SSOT #1129 parallel tool alignment slice length congruence guard."
      params := [("n", .u64), ("tcs_len", .u64), ("ids_len", .u64), ("has_parts", .bool), ("parts_len", .u64)]
      body := .retBool irParallelToolVecsAligned1129Expr }
  , { name := "parallel_tool_is_candidate_assistant_1129_ir"
      doc := "SSOT #1129 parallel tool assistant turn eligibility (`is_assistant && declared_len >= 2`)."
      params := [("is_assistant", .bool), ("declared_len", .u64)]
      body := .retBool irParallelToolIsCandidateAssistant1129Expr }
  , { name := "parallel_tool_run_matches_declared_1129_ir"
      doc := "SSOT #1129 contiguous tool response run length match guard."
      params := [("run_len", .u64), ("declared_len", .u64)]
      body := .retBool irParallelToolRunMatchesDeclared1129Expr }
  , { name := "parallel_tool_group_bijective_1129_ir"
      doc := "SSOT #1129 fail-closed parallel tool bijection guard."
      params := [("all_present", .bool), ("declared_distinct", .bool), ("resp_distinct", .bool), ("bijective", .bool)]
      body := .retBool irParallelToolGroupBijective1129Expr }
  , { name := "tool_choice_should_force_required_1129_ir"
      doc := "SSOT #1129 ToolChoice::Required logit-forcing trigger guard."
      params := [("thinking_active", .bool), ("required_triggered", .bool)]
      body := .retBool irToolChoiceShouldForceRequired1129Expr }
  , { name := "tool_choice_should_force_named_1129_ir"
      doc := "SSOT #1129 ToolChoice::NamedFunction forced-prefix trigger guard."
      params := [("thinking_active", .bool), ("prefix_cursor", .u64), ("prefix_len", .u64)]
      body := .retBool irToolChoiceShouldForceNamed1129Expr }
  , { name := "tool_choice_close_ends_thinking_1129_ir"
      doc := "SSOT #1129 ToolChoiceEnforcer `</think>` completion transition guard."
      params := [("thinking_active", .bool), ("has_close_id", .bool), ("emitted_eq_close", .bool)]
      body := .retBool irToolChoiceCloseEndsThinking1129Expr }
  , { name := "tool_choice_is_satisfied_1129_ir"
      doc := "SSOT #1129 ToolChoiceEnforcer satisfaction predicate (`kind: 0=None/Auto, 2=Required, 3=Named`)."
      params := [("choice_kind", .u64), ("required_triggered", .bool), ("prefix_cursor", .u64), ("prefix_len", .u64)]
      body := .retBool irToolChoiceIsSatisfied1129Expr }
  , { name := "logit_mask_tid_in_bounds_1129_ir"
      doc := "SSOT #1129 logit mask token-ID bounds check (`tid < logits.len()`)."
      params := [("tid", .u64), ("logits_len", .u64)]
      body := .retBool irLogitMaskTidInBounds1129Expr }
  , { name := "logit_mask_should_suppress_non_forced_1129_ir"
      doc := "SSOT #1129 forced-token mask predicate (`vid != forced_tid`)."
      params := [("vid", .u64), ("forced_tid", .u64)]
      body := .retBool irLogitMaskShouldSuppressNonForced1129Expr }
  , { name := "slot_logit_mask_active_1129_ir"
      doc := "SSOT #1129 slot decode logit-mask pipeline activation guard (`tool_enforcer || grammar`)."
      params := [("has_tool_enforcer", .bool), ("has_grammar", .bool)]
      body := .retBool irSlotLogitMaskActive1129Expr }
  , { name := "slot_decode_is_eos_1129_ir"
      doc := "SSOT #1129 slot decode EOS stop guard."
      params := [("tok_id", .u64), ("eos_id", .u64)]
      body := .retBool irSlotDecodeIsEos1129Expr }
  , { name := "slot_decode_has_next_step_1129_ir"
      doc := "SSOT #1129 slot decode next-step continuation guard (`step_idx + 1 < max_new`)."
      params := [("step_idx", .u64), ("max_new", .u64)]
      body := .retBool irSlotDecodeHasNextStep1129Expr }
  , { name := "written_cache_should_evict_1129_ir"
      doc := "SSOT #1129 WrittenToolCallCache bounded eviction guard."
      params := [("entries_len", .u64), ("cap", .u64)]
      body := .retBool irWrittenCacheShouldEvict1129Expr }
  , { name := "reasoning_budget_can_keep_thinking_1129_ir"
      doc := "SSOT #1129 ReasoningBudgetGuard continuation predicate (`used < budget`)."
      params := [("used", .u64), ("budget", .u64)]
      body := .retBool irReasoningBudgetCanKeepThinking1129Expr }
  , { name := "sse_keepalive_valid_1129_ir"
      doc := "SSOT #1129 SSE keepalive interval bounds predicate (`min_ms <= interval_ms <= max_ms`)."
      params := [("interval_ms", .u64), ("min_ms", .u64), ("max_ms", .u64)]
      body := .retBool irSseKeepaliveValid1129Expr }
  , { name := "script_is_bmp_han_1129_ir"
      doc := "SSOT #1129 BMP CJK Unified Ideographs range predicate (`U+4E00..=U+9FFF`)."
      params := [("cp", .u64)]
      body := .retBool irScriptIsBmpHan1129Expr }
  , { name := "script_is_ext_han_1129_ir"
      doc := "SSOT #1129 CJK Ext-A/Compat/Ext-B range predicate."
      params := [("cp", .u64)]
      body := .retBool irScriptIsExtHan1129Expr }
  , { name := "script_is_joyo_ext_han_1129_ir"
      doc := "SSOT #1129 2010 Joyo Ext-B exception codepoints (`U+20B9F`, `U+2123D`)."
      params := [("cp", .u64)]
      body := .retBool irScriptIsJoyoExtHan1129Expr }
  , { name := "script_is_foreign_blocked_ja_1129_ir"
      doc := "SSOT #1129 foreign script block range for `--script-filter ja`."
      params := [("cp", .u64)]
      body := .retBool irScriptIsForeignBlockedJa1129Expr }
  , { name := "think_has_pending_bytes_1129_ir"
      doc := "SSOT #1129 ThinkTagStreamParser non-empty pending/emit buffer guard."
      params := [("len", .u64)]
      body := .retBool irThinkHasPendingBytes1129Expr }
  , { name := "think_route_to_reasoning_1129_ir"
      doc := "SSOT #1129 ThinkTagStreamParser channel routing guard."
      params := [("in_thinking", .bool)]
      body := .retBool irThinkRouteToReasoning1129Expr }
  , { name := "think_has_trailing_visible_1129_ir"
      doc := "SSOT #1129 ThinkTagStreamParser sticky visible suffix guard (`after < pending_len`)."
      params := [("after", .u64), ("pending_len", .u64)]
      body := .retBool irThinkHasTrailingVisible1129Expr }
  , { name := "script_guard_fence_closes_1129_ir"
      doc := "SSOT #1129 ScriptGuardState matching closing fence delimiter guard."
      params := [("in_fenced_code", .bool), ("fence_char", .u64), ("ch", .u64)]
      body := .retBool irScriptGuardFenceCloses1129Expr }
  , { name := "script_guard_can_observe_hit_1129_ir"
      doc := "SSOT #1129 ScriptGuardState candidate hit observation guard."
      params := [("active_for_prompt", .bool), ("permanently_unlocked", .bool)]
      body := .retBool irScriptGuardCanObserveHit1129Expr }
  , { name := "json_is_digit_1129_ir"
      doc := "SSOT #1129 RFC 8259 ASCII digit predicate (`0..=9`)."
      params := [("b", .u64)]
      body := .retBool irJsonIsDigit1129Expr }
  , { name := "json_is_exp_1129_ir"
      doc := "SSOT #1129 RFC 8259 exponent marker predicate (`e` | `E`)."
      params := [("b", .u64)]
      body := .retBool irJsonIsExp1129Expr }
  , { name := "json_is_sign_1129_ir"
      doc := "SSOT #1129 RFC 8259 exponent sign predicate (`+` | `-`)."
      params := [("b", .u64)]
      body := .retBool irJsonIsSign1129Expr }
  , { name := "json_byte_eq_1129_ir"
      doc := "SSOT #1129 canonical JSON structural byte equality predicate."
      params := [("b", .u64), ("target", .u64)]
      body := .retBool irJsonByteEq1129Expr }
  , { name := "serving_len_non_empty_1129_ir"
      doc := "SSOT #1129 serving non-empty slice/string/list guard (`0 < len`)."
      params := [("len", .u64)]
      body := .retBool irServingLenNonEmpty1129Expr }
  , { name := "serving_idx_in_bounds_1129_ir"
      doc := "SSOT #1129 serving index bounds guard (`idx < len`)."
      params := [("idx", .u64), ("len", .u64)]
      body := .retBool irServingIdxInBounds1129Expr }
  , { name := "written_cache_triple_valid_1129_ir"
      doc := "SSOT #1129 WrittenToolCallCache 3-field non-empty admission guard."
      params := [("a_len", .u64), ("b_len", .u64), ("c_len", .u64)]
      body := .retBool irWrittenCacheTripleValid1129Expr }
  , { name := "written_cache_tc_eligible_1129_ir"
      doc := "SSOT #1129 WrittenToolCallCache tool-call override eligibility guard."
      params := [("recovered_malformed", .bool), ("id_len", .u64), ("params_len", .u64)]
      body := .retBool irWrittenCacheTcEligible1129Expr }
  , { name := "reasoning_cache_apply_eligible_1129_ir"
      doc := "SSOT #1129 ReasoningHistoryCache non-empty request & cache guard."
      params := [("entries_len", .u64), ("msgs_len", .u64)]
      body := .retBool irReasoningCacheApplyEligible1129Expr }
  , { name := "render_should_emit_no_think_1129_ir"
      doc := "SSOT #1129 Qwen3.8 ChatML `/no_think` emission guard."
      params := [("enable_thinking", .bool)]
      body := .retBool irRenderShouldEmitNoThink1129Expr }
  , { name := "script_filter_is_strict_1685_ir"
      doc := "SSOT #1685 strict non-unlocking CJK filter mode predicate (`ja-strict | zh-hans-strict | zh-hant-strict`)."
      params := [("mode", .u64)]
      body := .retBool irScriptFilterIsStrict1685Expr }
  , { name := "script_auto_detect_variant_1685_ir"
      doc := "SSOT #1685 disjoint prompt-driven CJK variant detector (`0=None, 1=Ja, 2=ZhHans, 3=ZhHant`)."
      params := [("has_kana", .bool), ("hans_excl_count", .u64), ("hant_excl_count", .u64)]
      body := .retU64 irScriptAutoDetectVariant1685Expr }
  , { name := "script_resolve_target_variant_1685_ir"
      doc := "SSOT #1685 effective CJK variant resolver for `ScriptFilterMode` (`0..=7`)."
      params := [("mode", .u64), ("has_kana", .bool), ("hans_excl_count", .u64), ("hant_excl_count", .u64)]
      body := .retU64 irScriptResolveTargetVariant1685Expr }
  , { name := "script_guard_effective_mask_active_1685_ir"
      doc := "SSOT #1685 symmetric 3-variant CJK ScriptGuard mask activation predicate."
      params :=
        [ ("mode", .u64), ("target_variant", .u64)
        , ("permanently_unlocked", .bool), ("in_fenced_code", .bool), ("in_inline_code", .bool) ]
      body := .retBool irScriptGuardEffectiveMaskActive1685Expr }
  , { name := "script_guard_allows_unlock_1685_ir"
      doc := "SSOT #1685 cross-script adaptive unlock guard (forbids `*-strict` and intra-CJK `Han`/`Kana` unlock)."
      params :=
        [ ("mode", .u64), ("target_variant", .u64), ("script_kind", .u64)
        , ("pos", .u64), ("prev_pos", .u64) ]
      body := .retBool irScriptGuardAllowsUnlock1685Expr }
  , { name := "script_is_zh_blocked_kana_1685_ir"
      doc := "SSOT #1685 Hiragana/Katakana blocker for `ZH-Hans` & `ZH-Hant` (exempting `U+30FB` middle dot)."
      params := [("cp", .u64)]
      body := .retBool irScriptIsZhBlockedKana1685Expr }
  , { name := "script_is_zh_hant_compat_allowed_1685_ir"
      doc := "SSOT #1685 Big5 CJK Compatibility Ideograph exception predicate (`U+FA0C`, `U+FA0D`)."
      params := [("cp", .u64)]
      body := .retBool irScriptIsZhHantCompatAllowed1685Expr } ]

/-- Theorem 7 (`#1129` Universal LowRustIR Equivalence — Qwen BPE & PrefixCache):
    All 7 Qwen BPE & `PrefixTokenCache` `LowRustIR` guards equal their Lean 4 specs identically. -/
theorem ir_qwen_bpe_guards_1129_exact
    (tid tokensLen maxCachedTokens keyBytes maxKeyBytes entriesLen maxEntries
     totalTokens addTokens totalKeyBytes addKeyBytes textBytes budget : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          match s with
          | "tid" => tid | "tokens_len" => tokensLen | "max_cached_tokens" => maxCachedTokens
          | "key_bytes" => keyBytes | "max_key_bytes" => maxKeyBytes
          | "entries_len" => entriesLen | "max_entries" => maxEntries
          | "total_tokens" => totalTokens | "add_tokens" => addTokens
          | "total_key_bytes" => totalKeyBytes | "add_key_bytes" => addKeyBytes
          | "text_bytes" => textBytes | "budget" => budget | _ => 0
        boolVal := fun _ => false }
    evalBool env irQwen4IsControlToken1129Expr = qwen4IsControlToken1129 tid ∧
    evalBool env irQwenUntrustedTokenAllowed1129Expr = qwenUntrustedTokenAllowed1129 tid ∧
    evalBool env irPrefixCacheEntryOversized1129Expr =
      prefixCacheEntryOversized1129 tokensLen maxCachedTokens keyBytes maxKeyBytes ∧
    evalBool env irPrefixCacheNeedsEvict1129Expr =
      prefixCacheNeedsEvict1129 entriesLen maxEntries totalTokens addTokens maxCachedTokens
        totalKeyBytes addKeyBytes maxKeyBytes ∧
    evalU64 env irBpePieceCacheSlots1129Expr = bpePieceCacheSlotsForText1129 textBytes ∧
    evalU64 env irPrefixCacheClampMaxEntries1129Expr = prefixCacheClampMaxEntries1129 maxEntries ∧
    evalU64 env irPrefixCacheClampBudget1129Expr = prefixCacheClampBudget1129 budget := by
  have h0 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 0 = 0 := by decide
  have h1 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 1 = 1 := by decide
  have h1024 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 1024 = 1024 := by decide
  have h4096 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 4096 = 4096 := by decide
  have h32k : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 32768 = 32768 := by decide
  have hEot : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 248044 = 248044 := by decide
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · simp [irQwen4IsControlToken1129Expr, qwen4IsControlToken1129, qwenTokEndOfText1129, evalBool, evalU64, hEot]
    rfl
  · simp [irQwenUntrustedTokenAllowed1129Expr, qwenUntrustedTokenAllowed1129, qwenTokEndOfText1129, evalBool, evalU64, hEot]
    rfl
  · simp [irPrefixCacheEntryOversized1129Expr, prefixCacheEntryOversized1129, evalBool, evalU64]
  · simp [irPrefixCacheNeedsEvict1129Expr, prefixCacheNeedsEvict1129, evalBool, evalU64, h0, Bool.or_assoc]
  · simp [irBpePieceCacheSlots1129Expr, bpePieceCacheSlotsForText1129,
      bpePieceCacheLargeTextBytes1129, bpePieceCacheSlotsLarge1129, bpePieceCacheSlots1129,
      evalBool, evalU64, h32k, h4096, h1024]
    by_cases h : 32768 ≤ textBytes <;> simp [h]
  · simp [irPrefixCacheClampMaxEntries1129Expr, prefixCacheClampMaxEntries1129, evalU64, h1]
  · simp [irPrefixCacheClampBudget1129Expr, prefixCacheClampBudget1129, evalU64, h1024]

/-- Theorem 8 (`#1129` Universal LowRustIR Equivalence — GlueStage, ThinkParser & ScriptGuard):
    All `serving/pipeline.rs` `LowRustIR` guards equal their Lean 4 specs identically. -/
theorem ir_pipeline_guards_1129_exact
    (curIdx targetIdx b bufLen pos prevPos runLen ch runChar : Nat)
    (hasBefore beforeAlnum openNow byteMatches insideOpen afterEq afterLt afterEqQ
     inThinking pendingEq active unlocked fenced inlineCode : Bool) :
    let env : Env :=
      { u64Val := fun s =>
          match s with
          | "cur_idx" => curIdx | "target_idx" => targetIdx | "b" => b | "buf_len" => bufLen
          | "pos" => pos | "prev_pos" => prevPos | "run_len" => runLen | "ch" => ch
          | "run_char" => runChar | _ => 0
        boolVal := fun s =>
          match s with
          | "has_before" => hasBefore | "before_is_alnum_or_closer" => beforeAlnum
          | "open_now" => openNow | "byte_matches_delim" => byteMatches
          | "inside_open_quote" => insideOpen | "after_eq_pending_len" => afterEq
          | "after_lt_pending_len" => afterLt | "after_byte_eq_q" => afterEqQ
          | "in_thinking" => inThinking | "pending_eq_close_tag" => pendingEq
          | "active_for_prompt" => active | "permanently_unlocked" => unlocked
          | "in_fenced_code" => fenced | "in_inline_code" => inlineCode | _ => false }
    evalBool env irGlueStageCanEnter1129Expr = glueStageCanEnter1129 curIdx targetIdx ∧
    evalBool env irThinkIsQuoteDelim1129Expr = thinkIsQuoteDelim1129 b ∧
    evalU64 env irThinkPrefixKeepBound1129Expr = thinkPrefixKeepBound1129 bufLen ∧
    evalBool env irThinkHasFullCloseLen1129Expr = thinkHasFullCloseLen1129 bufLen ∧
    evalBool env irThinkSingleQuoteOpens1129Expr = thinkSingleQuoteOpens1129 hasBefore beforeAlnum ∧
    evalBool env irThinkQuoteParityNext1129Expr = thinkQuoteParityNext1129 openNow byteMatches ∧
    evalBool env irThinkCloseNeedsLookahead1129Expr = thinkCloseNeedsLookahead1129 insideOpen afterEq ∧
    evalBool env irThinkCloseIsQuotedLiteral1129Expr = thinkCloseIsQuotedLiteral1129 insideOpen afterLt afterEqQ ∧
    evalBool env irThinkFinishClosesTag1129Expr = thinkFinishClosesTag1129 inThinking pendingEq ∧
    evalBool env irScriptGuardMaskActive1129Expr = scriptGuardMaskActive1129 active unlocked fenced inlineCode ∧
    evalBool env irScriptGuardWithinUnlockWindow1129Expr = scriptGuardWithinUnlockWindow1129 pos prevPos ∧
    evalBool env irScriptGuardIsFenceChar1129Expr = scriptGuardIsFenceChar1129 b ∧
    evalBool env irScriptGuardIsFenceRun1129Expr = scriptGuardIsFenceRun1129 runLen ch ∧
    evalBool env irScriptGuardIsInlineToggle1129Expr = scriptGuardIsInlineToggle1129 ch fenced runLen ∧
    evalBool env irScriptGuardInlineResetNewline1129Expr = scriptGuardInlineResetNewline1129 b inlineCode ∧
    evalBool env irScriptGuardShouldCommitRun1129Expr = scriptGuardShouldCommitRun1129 runLen runChar fenced := by
  have h1 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 1 = 1 := by decide
  have h2 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 2 = 2 := by decide
  have h3 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 3 = 3 := by decide
  have h6 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 6 = 6 := by decide
  have h7 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 7 = 7 := by decide
  have h8 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 8 = 8 := by decide
  have h10 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 10 = 10 := by decide
  have h16 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 16 = 16 := by decide
  have h34 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 34 = 34 := by decide
  have h39 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 39 = 39 := by decide
  have h96 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 96 = 96 := by decide
  have h126 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 126 = 126 := by decide
  simp [irGlueStageCanEnter1129Expr, glueStageCanEnter1129, glueStageCount1129,
    irThinkIsQuoteDelim1129Expr, thinkIsQuoteDelim1129,
    irThinkPrefixKeepBound1129Expr, thinkPrefixKeepBound1129, thinkCloseMaxPendingLen1129,
    irThinkHasFullCloseLen1129Expr, thinkHasFullCloseLen1129, thinkCloseTagLen1129,
    irThinkSingleQuoteOpens1129Expr, thinkSingleQuoteOpens1129,
    irThinkQuoteParityNext1129Expr, thinkQuoteParityNext1129,
    irThinkCloseNeedsLookahead1129Expr, thinkCloseNeedsLookahead1129,
    irThinkCloseIsQuotedLiteral1129Expr, thinkCloseIsQuotedLiteral1129,
    irThinkFinishClosesTag1129Expr, thinkFinishClosesTag1129,
    irScriptGuardMaskActive1129Expr, scriptGuardMaskActive1129,
    irScriptGuardWithinUnlockWindow1129Expr, scriptGuardWithinUnlockWindow1129, scriptGuardUnlockWindowTokens1129,
    irScriptGuardIsFenceChar1129Expr, scriptGuardIsFenceChar1129,
    irScriptGuardIsFenceRun1129Expr, scriptGuardIsFenceRun1129,
    irScriptGuardIsInlineToggle1129Expr, scriptGuardIsInlineToggle1129,
    irScriptGuardInlineResetNewline1129Expr, scriptGuardInlineResetNewline1129,
    irScriptGuardShouldCommitRun1129Expr, scriptGuardShouldCommitRun1129,
    evalBool, evalU64, h1, h2, h3, h6, h7, h8, h10, h16, h34, h39, h96, h126,
    Bool.and_assoc, Bool.or_assoc]
  exact ⟨rfl, rfl⟩

/-- Theorem 9a (`#1129` Universal LowRustIR Equivalence — Serving Request & Parallel-Tool Guards):
    Request validation, effort normalization, stream usage, and parallel-tool bijection `LowRustIR`
    guards equal their Lean 4 specs identically. -/
theorem ir_serving_request_tool_guards_1129_exact
    (promptTokens maxTokens maxCtx n tcsLen idsLen partsLen declaredLen runLen : Nat)
    (hasEnable enableVal incUsage contUsage hasContent hasTcs hasReas anyTcs anyIds
     hasParts isAsst allPres declDist respDist bij : Bool) :
    let env : Env :=
      { u64Val := fun s =>
          match s with
          | "prompt_tokens" => promptTokens | "max_tokens" => maxTokens | "max_ctx" => maxCtx
          | "n" => n | "tcs_len" => tcsLen | "ids_len" => idsLen | "parts_len" => partsLen
          | "declared_len" => declaredLen | "run_len" => runLen | _ => 0
        boolVal := fun s =>
          match s with
          | "has_enable_thinking" => hasEnable | "enable_thinking_val" => enableVal
          | "include_usage" => incUsage | "continuous_usage_stats" => contUsage
          | "has_content" => hasContent | "has_tool_calls" => hasTcs | "has_reasoning" => hasReas
          | "any_tool_calls" => anyTcs | "any_tool_call_ids" => anyIds
          | "has_parts" => hasParts | "is_assistant" => isAsst
          | "all_present" => allPres | "declared_distinct" => declDist
          | "resp_distinct" => respDist | "bijective" => bij | _ => false }
    evalBool env irRequestExceedsContextBudget1129Expr =
      requestExceedsContextBudget1129 promptTokens maxTokens maxCtx ∧
    evalBool env irEnableThinkingForcesNone1129Expr =
      enableThinkingForcesNone1129 hasEnable enableVal ∧
    evalBool env irStreamIncludeUsageEffective1129Expr =
      streamIncludeUsageEffective1129 incUsage contUsage ∧
    evalBool env irMsgHasUsablePayload1129Expr =
      msgHasUsablePayload1129 hasContent hasTcs hasReas ∧
    evalBool env irShouldRunParallelToolAlign1129Expr =
      shouldRunParallelToolAlign1129 anyTcs anyIds ∧
    evalBool env irParallelToolVecsAligned1129Expr =
      parallelToolVecsAligned1129 n tcsLen idsLen hasParts partsLen ∧
    evalBool env irParallelToolIsCandidateAssistant1129Expr =
      parallelToolIsCandidateAssistant1129 isAsst declaredLen ∧
    evalBool env irParallelToolRunMatchesDeclared1129Expr =
      parallelToolRunMatchesDeclared1129 runLen declaredLen ∧
    evalBool env irParallelToolGroupBijective1129Expr =
      parallelToolGroupBijective1129 allPres declDist respDist bij := by
  have h2 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 2 = 2 := by decide
  simp [irRequestExceedsContextBudget1129Expr, requestExceedsContextBudget1129,
    irEnableThinkingForcesNone1129Expr, enableThinkingForcesNone1129,
    irStreamIncludeUsageEffective1129Expr, streamIncludeUsageEffective1129,
    irMsgHasUsablePayload1129Expr, msgHasUsablePayload1129,
    irShouldRunParallelToolAlign1129Expr, shouldRunParallelToolAlign1129,
    irParallelToolVecsAligned1129Expr, parallelToolVecsAligned1129,
    irParallelToolIsCandidateAssistant1129Expr, parallelToolIsCandidateAssistant1129,
    irParallelToolRunMatchesDeclared1129Expr, parallelToolRunMatchesDeclared1129,
    irParallelToolGroupBijective1129Expr, parallelToolGroupBijective1129,
    evalBool, evalU64, h2, Bool.and_assoc, Bool.or_assoc]

/-- Theorem 9b (`#1129` Universal LowRustIR Equivalence — ToolChoice, Slot, Cache & SSE Guards):
    `ToolChoiceEnforcer`, logit-mask, slot-decode, cache, and SSE keepalive `LowRustIR` guards
    equal their Lean 4 specs identically. -/
theorem ir_serving_slot_cache_guards_1129_exact
    (prefixCursor prefixLen choiceKind tid logitsLen vid forcedTid tokId eosId
     stepIdx maxNew entriesLen cap used budget intervalMs minMs maxMs : Nat)
    (thinkAct reqTrig hasClose emEqClose hasToolEnf hasGram : Bool) :
    let env : Env :=
      { u64Val := fun s =>
          match s with
          | "prefix_cursor" => prefixCursor | "prefix_len" => prefixLen | "choice_kind" => choiceKind
          | "tid" => tid | "logits_len" => logitsLen | "vid" => vid | "forced_tid" => forcedTid
          | "tok_id" => tokId | "eos_id" => eosId | "step_idx" => stepIdx | "max_new" => maxNew
          | "entries_len" => entriesLen | "cap" => cap | "used" => used | "budget" => budget
          | "interval_ms" => intervalMs | "min_ms" => minMs | "max_ms" => maxMs | _ => 0
        boolVal := fun s =>
          match s with
          | "thinking_active" => thinkAct | "required_triggered" => reqTrig
          | "has_close_id" => hasClose | "emitted_eq_close" => emEqClose
          | "has_tool_enforcer" => hasToolEnf | "has_grammar" => hasGram | _ => false }
    evalBool env irToolChoiceShouldForceRequired1129Expr =
      toolChoiceShouldForceRequired1129 thinkAct reqTrig ∧
    evalBool env irToolChoiceShouldForceNamed1129Expr =
      toolChoiceShouldForceNamed1129 thinkAct prefixCursor prefixLen ∧
    evalBool env irToolChoiceCloseEndsThinking1129Expr =
      toolChoiceCloseEndsThinking1129 thinkAct hasClose emEqClose ∧
    evalBool env irToolChoiceIsSatisfied1129Expr =
      toolChoiceIsSatisfied1129 choiceKind reqTrig prefixCursor prefixLen ∧
    evalBool env irLogitMaskTidInBounds1129Expr =
      logitMaskTidInBounds1129 tid logitsLen ∧
    evalBool env irLogitMaskShouldSuppressNonForced1129Expr =
      logitMaskShouldSuppressNonForced1129 vid forcedTid ∧
    evalBool env irSlotLogitMaskActive1129Expr =
      slotLogitMaskActive1129 hasToolEnf hasGram ∧
    evalBool env irSlotDecodeIsEos1129Expr =
      slotDecodeIsEos1129 tokId eosId ∧
    evalBool env irSlotDecodeHasNextStep1129Expr =
      slotDecodeHasNextStep1129 stepIdx maxNew ∧
    evalBool env irWrittenCacheShouldEvict1129Expr =
      writtenCacheShouldEvict1129 entriesLen cap ∧
    evalBool env irReasoningBudgetCanKeepThinking1129Expr =
      reasoningBudgetCanKeepThinking1129 used budget ∧
    evalBool env irSseKeepaliveValid1129Expr =
      sseKeepaliveValid1129 intervalMs minMs maxMs := by
  have h0 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 0 = 0 := by decide
  have h1 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 1 = 1 := by decide
  have h2 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 2 = 2 := by decide
  have h3 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 3 = 3 := by decide
  simp [irToolChoiceShouldForceRequired1129Expr, toolChoiceShouldForceRequired1129,
    irToolChoiceShouldForceNamed1129Expr, toolChoiceShouldForceNamed1129,
    irToolChoiceCloseEndsThinking1129Expr, toolChoiceCloseEndsThinking1129,
    irToolChoiceIsSatisfied1129Expr, toolChoiceIsSatisfied1129,
    irLogitMaskTidInBounds1129Expr, logitMaskTidInBounds1129,
    irLogitMaskShouldSuppressNonForced1129Expr, logitMaskShouldSuppressNonForced1129,
    irSlotLogitMaskActive1129Expr, slotLogitMaskActive1129,
    irSlotDecodeIsEos1129Expr, slotDecodeIsEos1129,
    irSlotDecodeHasNextStep1129Expr, slotDecodeHasNextStep1129,
    irWrittenCacheShouldEvict1129Expr, writtenCacheShouldEvict1129,
    irReasoningBudgetCanKeepThinking1129Expr, reasoningBudgetCanKeepThinking1129,
    irSseKeepaliveValid1129Expr, sseKeepaliveValid1129,
    evalBool, evalU64, h0, h1, h2, h3, Bool.and_assoc]

/-- Theorem 10 (`#1685` Universal LowRustIR Equivalence — Symmetric 3-Variant CJK ScriptGuard):
    All 7 `#1685` `LowRustIR` expressions evaluate identically to their pure Lean 4 specifications. -/
theorem ir_cjk_script_guard_1685_exact
    (mode targetVariant scriptKind pos prevPos hansExcl hantExcl cp : Nat)
    (hasKana unlocked fenced inlineCode : Bool) :
    let env : Env :=
      { u64Val := fun s =>
          match s with
          | "mode" => mode | "target_variant" => targetVariant | "script_kind" => scriptKind
          | "pos" => pos | "prev_pos" => prevPos | "hans_excl_count" => hansExcl
          | "hant_excl_count" => hantExcl | "cp" => cp | _ => 0
        boolVal := fun s =>
          match s with
          | "has_kana" => hasKana | "permanently_unlocked" => unlocked
          | "in_fenced_code" => fenced | "in_inline_code" => inlineCode | _ => false }
    evalBool env irScriptFilterIsStrict1685Expr = scriptFilterIsStrict1685 mode ∧
    evalU64 env irScriptAutoDetectVariant1685Expr =
      scriptAutoDetectVariant1685 hasKana hansExcl hantExcl ∧
    evalU64 env irScriptResolveTargetVariant1685Expr =
      scriptResolveTargetVariant1685 mode hasKana hansExcl hantExcl ∧
    evalBool env irScriptGuardEffectiveMaskActive1685Expr =
      scriptGuardEffectiveMaskActive1685 mode targetVariant unlocked fenced inlineCode ∧
    evalBool env irScriptGuardAllowsUnlock1685Expr =
      scriptGuardAllowsUnlock1685 mode targetVariant scriptKind pos prevPos ∧
    evalBool env irScriptIsZhBlockedKana1685Expr = scriptIsZhBlockedKana1685 cp ∧
    evalBool env irScriptIsZhHantCompatAllowed1685Expr = scriptIsZhHantCompatAllowed1685 cp := by
  have h0 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 0 = 0 := by decide
  have h1 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 1 = 1 := by decide
  have h2 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 2 = 2 := by decide
  have h3 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 3 = 3 := by decide
  have h4 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 4 = 4 := by decide
  have h5 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 5 = 5 := by decide
  have h6 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 6 = 6 := by decide
  have h7 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 7 = 7 := by decide
  have h8 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 8 = 8 := by decide
  have h10 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 10 = 10 := by decide
  have h16 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 16 = 16 := by decide
  have h3040 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 0x3040 = 0x3040 := by decide
  have h309F : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 0x309F = 0x309F := by decide
  have h30A0 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 0x30A0 = 0x30A0 := by decide
  have h30FA : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 0x30FA = 0x30FA := by decide
  have h30FC : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 0x30FC = 0x30FC := by decide
  have h30FF : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 0x30FF = 0x30FF := by decide
  have hFF66 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 0xFF66 = 0xFF66 := by decide
  have hFF9F : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 0xFF9F = 0xFF9F := by decide
  have hFA0C : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 0xFA0C = 0xFA0C := by decide
  have hFA0D : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 0xFA0D = 0xFA0D := by decide
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · simp [irScriptFilterIsStrict1685Expr, scriptFilterIsStrict1685,
      scriptFilterModeJaStrict1685, scriptFilterModeZhHansStrict1685, scriptFilterModeZhHantStrict1685,
      evalBool, evalU64, h3, h5, h7, Bool.or_assoc]
    rfl
  · unfold irScriptAutoDetectVariant1685Expr scriptAutoDetectVariant1685
      cjkVariantJa1685 cjkVariantZhHans1685 cjkVariantZhHant1685 cjkVariantNone1685
    simp [evalBool, evalU64, h0, h1, h2, h3]
  · unfold irScriptResolveTargetVariant1685Expr scriptResolveTargetVariant1685
      irScriptAutoDetectVariant1685Expr scriptAutoDetectVariant1685
      scriptFilterModeAuto1685 scriptFilterModeJa1685 scriptFilterModeJaStrict1685
      scriptFilterModeZhHans1685 scriptFilterModeZhHansStrict1685
      scriptFilterModeZhHant1685 scriptFilterModeZhHantStrict1685
      cjkVariantJa1685 cjkVariantZhHans1685 cjkVariantZhHant1685 cjkVariantNone1685
    simp [evalBool, evalU64, h0, h1, h2, h3, h4, h5, h6, h7]
  · simp [irScriptGuardEffectiveMaskActive1685Expr, scriptGuardEffectiveMaskActive1685,
      scriptFilterModeCount1685, cjkVariantCount1685,
      evalBool, evalU64, h0, h4, h8, Bool.and_assoc]
    rfl
  · simp [irScriptGuardAllowsUnlock1685Expr, scriptGuardAllowsUnlock1685,
      irScriptFilterIsStrict1685Expr, scriptFilterIsStrict1685,
      scriptGuardIsCrossScriptUnlockable1685, irScriptGuardWithinUnlockWindow1129Expr,
      scriptGuardWithinUnlockWindow1129, scriptGuardUnlockWindowTokens1129,
      scriptFilterModeCount1685, cjkVariantCount1685,
      scriptFilterModeJaStrict1685, scriptFilterModeZhHansStrict1685, scriptFilterModeZhHantStrict1685,
      evalBool, evalU64, h0, h3, h4, h5, h7, h8, h10, h16, Bool.and_assoc, Bool.or_assoc]
    rfl
  · simp [irScriptIsZhBlockedKana1685Expr, scriptIsZhBlockedKana1685, inRange,
      evalBool, evalU64, h3040, h309F, h30A0, h30FA, h30FC, h30FF, hFF66, hFF9F, Bool.or_assoc]
  · simp [irScriptIsZhHantCompatAllowed1685Expr, scriptIsZhHantCompatAllowed1685,
      evalBool, evalU64, hFA0C, hFA0D]

end LeanSonic.Proofs.ServingBpePipelineSsot1129
