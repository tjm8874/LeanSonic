/-
  LeanSonic — Clean-Room Repeat / Periodic-Cycle / Constant-Step Pattern
  Extrapolation Lookup & Wide Greedy Verification (`#1297`, basalt#3741)
  ========================================================================
  Constructive Lean 4 proofs (`0 sorry`, `0 native_decide`, `0` custom axioms).
  Zero external code copied; conceptual attribution in `CREDITS.md` (MIT License).
-/

import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.SpecVerify.PatternExtrap1297

open LeanSonic.Core.LowRustIR

-- ============================================================================
-- 1. SSOT Constants
-- ============================================================================

def patternRepeatMinRun1297 : Nat := 3
def patternCycleMaxPeriod1297 : Nat := 16
def patternCycleMinExtra1297 : Nat := 2
def patternStepMinRun1297 : Nat := 3
def patternStepMaxDelta1297 : Nat := 16
def patternPeriodicStepMaxPeriod1297 : Nat := 32
def patternExtrapMaxLen1297 : Nat := 31
def ncPatternVerifyMaxBResident1297 : Nat := 32
def ncPatternVerifyMaxBOffload1297 : Nat := 16

-- ============================================================================
-- 2. Pure Mathematical Specifications
-- ============================================================================

def patternExtrapEnabledSpec1297
    (isGreedy hasGrammarConflict : Bool) (remCtx : Nat) : Bool :=
  isGreedy && (!hasGrammarConflict) && decide (2 ≤ remCtx)

def patternNextStepValidSpec1297
    (prevTok deltaAbs : Nat) (isNeg : Bool) (vocabSize : Nat) : Bool :=
  decide (1 ≤ deltaAbs) &&
  decide (deltaAbs ≤ 16) &&
  if isNeg then
    decide (deltaAbs ≤ prevTok) && decide (prevTok - deltaAbs < vocabSize)
  else
    decide (prevTok < vocabSize) &&
    decide (LeanSonic.Core.HardwareAxioms.satAdd64 prevTok deltaAbs < vocabSize)

def patternNextStepTokenSpec1297
    (prevTok deltaAbs : Nat) (isNeg : Bool) (vocabSize : Nat) : Nat :=
  if patternNextStepValidSpec1297 prevTok deltaAbs isNeg vocabSize then
    if isNeg then prevTok - deltaAbs
    else LeanSonic.Core.HardwareAxioms.satAdd64 prevTok deltaAbs
  else
    vocabSize

def patternVerifyWindowLenSpec1297
    (draftLen remNew remCtx maxVerifyW : Nat) : Nat :=
  let clampedDraft := Nat.min draftLen 31
  let want := LeanSonic.Core.HardwareAxioms.satAdd64 1 clampedDraft
  Nat.min want (Nat.min remNew (Nat.min remCtx maxVerifyW))

def patternCycleMinMatchSpec1297 (period : Nat) : Nat :=
  Nat.max (LeanSonic.Core.HardwareAxioms.satMul64 2 period)
          (LeanSonic.Core.HardwareAxioms.satAdd64 period 2)

-- ============================================================================
-- 3. LowRustIR Expressions & Function Declarations
-- ============================================================================

def irPatternExtrapEnabled1297 : BoolExpr :=
  .and (.and (.var "is_greedy") (.not (.var "has_grammar_conflict")))
       (.le (.lit 2) (.var "rem_ctx"))

def irPatternNextStepValid1297 : BoolExpr :=
  .and (.and (.le (.lit 1) (.var "delta_abs")) (.le (.var "delta_abs") (.lit 16)))
    (.or
      (.and (.var "is_neg")
        (.and (.le (.var "delta_abs") (.var "prev_tok"))
              (.lt (.satSub (.var "prev_tok") (.var "delta_abs")) (.var "vocab_size"))))
      (.and (.not (.var "is_neg"))
        (.and (.lt (.var "prev_tok") (.var "vocab_size"))
              (.lt (.satAdd (.var "prev_tok") (.var "delta_abs")) (.var "vocab_size")))))

def irPatternNextStepToken1297 : U64Expr :=
  .ite irPatternNextStepValid1297
    (.ite (.var "is_neg")
      (.satSub (.var "prev_tok") (.var "delta_abs"))
      (.satAdd (.var "prev_tok") (.var "delta_abs")))
    (.var "vocab_size")

def irPatternVerifyWindowLen1297 : U64Expr :=
  .letU64 "want" (.satAdd (.lit 1) (.min (.var "draft_len") (.lit 31)))
    (.min (.var "want") (.min (.var "rem_new") (.min (.var "rem_ctx") (.var "max_verify_w"))))

def irPatternCycleMinMatch1297 : U64Expr :=
  .max (.satMul (.lit 2) (.var "period")) (.satAdd (.var "period") (.lit 2))

-- ============================================================================
-- 3b. Issue #1349: Inkling-2 Pattern Cap & NemoChonk Deferred MTP KV Sync
-- ============================================================================

def ink2PatternMaxDraftSpec1349
    (maxSpecTokens spilledCap remSteps remCtx shortCap : Nat)
    (isGreedy hasGrammarConflict isSpilled : Bool) : Nat :=
  if isGreedy && (!hasGrammarConflict) && decide (2 ≤ maxSpecTokens) &&
     decide (2 ≤ remSteps) && decide (2 ≤ remCtx) then
    let baseCap := maxSpecTokens - 1
    let tierCap := if isSpilled then Nat.min spilledCap baseCap else baseCap
    Nat.min tierCap (Nat.min (remSteps - 1) (Nat.min (remCtx - 1) shortCap))
  else
    0

def ncMtpShouldDeferSyncSpec1349
    (usedPattern hasMacroScratch : Bool) (pendingLen maxBatch : Nat) : Bool :=
  usedPattern && hasMacroScratch && decide (pendingLen < maxBatch)

def ncMtpNeedsFlushSpec1349
    (usedPattern : Bool) (pendingLen maxBatch : Nat) : Bool :=
  decide (0 < pendingLen) && ((!usedPattern) || decide (maxBatch ≤ pendingLen))

def irInk2PatternMaxDraft1349 : U64Expr :=
  .ite
    (.and
      (.and (.and (.var "is_greedy") (.not (.var "has_grammar_conflict")))
            (.le (.lit 2) (.var "max_spec_tokens")))
      (.and (.le (.lit 2) (.var "rem_steps"))
            (.le (.lit 2) (.var "rem_ctx"))))
    (.letU64 "base_cap" (.satSub (.var "max_spec_tokens") (.lit 1))
      (.letU64 "tier_cap"
        (.ite (.var "is_spilled") (.min (.var "spilled_cap") (.var "base_cap")) (.var "base_cap"))
        (.min (.var "tier_cap")
          (.min (.satSub (.var "rem_steps") (.lit 1))
            (.min (.satSub (.var "rem_ctx") (.lit 1)) (.var "short_cap"))))))
    (.lit 0)

def irNcMtpShouldDeferSync1349 : BoolExpr :=
  .and (.and (.var "used_pattern") (.var "has_macro_scratch"))
       (.lt (.var "pending_len") (.var "max_batch"))

def irNcMtpNeedsFlush1349 : BoolExpr :=
  .and (.lt (.lit 0) (.var "pending_len"))
       (.or (.not (.var "used_pattern")) (.le (.var "max_batch") (.var "pending_len")))

def patternExtrap1297Fns : List FnDecl :=
  [ { name := "pattern_extrap_enabled_1297_ir"
      doc := "SSOT #1297: fail-closed greedy/grammar/ctx guard for pattern extrapolation (`!is_greedy => false`)."
      params := [("is_greedy", .bool), ("has_grammar_conflict", .bool), ("rem_ctx", .u64)]
      body := .retBool irPatternExtrapEnabled1297 }
  , { name := "pattern_next_step_valid_1297_ir"
      doc := "SSOT #1297: overflow/underflow/vocab-safe constant-step validity check."
      params := [("prev_tok", .u64), ("delta_abs", .u64), ("is_neg", .bool), ("vocab_size", .u64)]
      body := .retBool irPatternNextStepValid1297 }
  , { name := "pattern_next_step_token_1297_ir"
      doc := "SSOT #1297: vocab-closed constant-step next token (returns `vocab_size` sentinel on rejection)."
      params := [("prev_tok", .u64), ("delta_abs", .u64), ("is_neg", .bool), ("vocab_size", .u64)]
      body := .retU64 irPatternNextStepToken1297 }
  , { name := "pattern_verify_window_len_1297_ir"
      doc := "SSOT #1297: bounded greedy verify window `min(1 + min(draft_len, 31), rem_new, rem_ctx, max_verify_w)`."
      params := [("draft_len", .u64), ("rem_new", .u64), ("rem_ctx", .u64), ("max_verify_w", .u64)]
      body := .retU64 irPatternVerifyWindowLen1297 }
  , { name := "pattern_cycle_min_match_1297_ir"
      doc := "SSOT #1297: minimum confirmed suffix length `max(2 * period, period + 2)` for periodic cycle."
      params := [("period", .u64)]
      body := .retU64 irPatternCycleMinMatch1297 }
  , { name := "ink2_pattern_max_draft_1349_ir"
      doc := "SSOT #1349: bounded Inkling-2 greedy pattern draft cap (`0` if non-greedy, grammar-conflict, or <2 rem)."
      params :=
        [ ("max_spec_tokens", .u64)
        , ("spilled_cap", .u64)
        , ("rem_steps", .u64)
        , ("rem_ctx", .u64)
        , ("short_cap", .u64)
        , ("is_greedy", .bool)
        , ("has_grammar_conflict", .bool)
        , ("is_spilled", .bool)
        ]
      body := .retU64 irInk2PatternMaxDraft1349 }
  , { name := "nc_mtp_should_defer_sync_1349_ir"
      doc := "SSOT #1349: defer serial B=1 MTP KV sync during NemoChonk pattern steps when macro scratch is present."
      params := [("used_pattern", .bool), ("has_macro_scratch", .bool), ("pending_len", .u64), ("max_batch", .u64)]
      body := .retBool irNcMtpShouldDeferSync1349 }
  , { name := "nc_mtp_needs_flush_1349_ir"
      doc := "SSOT #1349: force batched MTP KV catch-up flush before native MTP resumes or when pending queue is full."
      params := [("used_pattern", .bool), ("pending_len", .u64), ("max_batch", .u64)]
      body := .retBool irNcMtpNeedsFlush1349 }
  ]

-- ============================================================================
-- 4. Constructive Formal Proofs (`0 sorry`, `0` custom axioms)
-- ============================================================================

/-- **Non-Greedy & Grammar Non-Interference Theorem (`#1297`)**:
    Whenever `isGreedy = false` (`temperature > 0`), `hasGrammarConflict = true`, or `remCtx < 2`,
    pattern extrapolation is unconditionally disabled (`false`). -/
theorem pattern_extrap_non_greedy_disabled_1297
    (isGreedy hasGrammarConflict : Bool) (remCtx : Nat) :
    (isGreedy = false → patternExtrapEnabledSpec1297 isGreedy hasGrammarConflict remCtx = false) ∧
    (hasGrammarConflict = true → patternExtrapEnabledSpec1297 isGreedy hasGrammarConflict remCtx = false) ∧
    (remCtx < 2 → patternExtrapEnabledSpec1297 isGreedy hasGrammarConflict remCtx = false) := by
  unfold patternExtrapEnabledSpec1297
  refine ⟨?_, ?_, ?_⟩
  · intro h; simp [h]
  · intro h; simp [h]
  · intro h
    have hNot : ¬ 2 ≤ remCtx := Nat.not_le_of_lt h
    simp [hNot]

/-- **Vocabulary Closure & Underflow/Overflow Safety Theorem (`#1297`)**:
    Every accepted constant-step token lies strictly inside `[0, vocabSize)` with no wraparound. -/
theorem pattern_next_step_token_vocab_closure_1297
    (prevTok deltaAbs vocabSize : Nat) (isNeg : Bool)
    (hValid : patternNextStepValidSpec1297 prevTok deltaAbs isNeg vocabSize = true) :
    patternNextStepTokenSpec1297 prevTok deltaAbs isNeg vocabSize < vocabSize ∧
    1 ≤ deltaAbs ∧ deltaAbs ≤ 16 ∧
    (isNeg = true → deltaAbs ≤ prevTok) := by
  unfold patternNextStepTokenSpec1297
  simp only [hValid, ↓reduceIte]
  unfold patternNextStepValidSpec1297 at hValid
  cases isNeg
  · simp only [Bool.false_eq_true, ↓reduceIte, Bool.and_eq_true, decide_eq_true_eq] at hValid ⊢
    exact ⟨hValid.2.2, hValid.1.1, hValid.1.2, by intro h; cases h⟩
  · simp only [↓reduceIte, Bool.and_eq_true, decide_eq_true_eq] at hValid ⊢
    exact ⟨hValid.2.2, hValid.1.1, hValid.1.2, fun _ => hValid.2.1⟩

/-- **Wide Greedy Verify Window Upper Bound Theorem (`#1297`)**:
    The computed verify window never exceeds `maxVerifyW`, `remNew`, `remCtx`, or `32`. -/
theorem pattern_verify_window_bounds_1297
    (draftLen remNew remCtx maxVerifyW : Nat) :
    let w := patternVerifyWindowLenSpec1297 draftLen remNew remCtx maxVerifyW
    w ≤ maxVerifyW ∧ w ≤ remNew ∧ w ≤ remCtx ∧ w ≤ 32 := by
  unfold patternVerifyWindowLenSpec1297
    LeanSonic.Core.HardwareAxioms.satAdd64
    LeanSonic.Core.HardwareAxioms.u64MaxNat
  dsimp only
  have hWantLe32 : Nat.min 18446744073709551615 (1 + Nat.min draftLen 31) ≤ 32 := by
    have hD : Nat.min draftLen 31 ≤ 31 := Nat.min_le_right _ _
    have hSum : 1 + Nat.min draftLen 31 ≤ 32 := Nat.add_le_add_left hD 1
    exact Nat.le_trans (Nat.min_le_right _ _) hSum
  refine ⟨?_, ?_, ?_, ?_⟩
  · exact Nat.le_trans (Nat.min_le_right _ _) (Nat.le_trans (Nat.min_le_right _ _) (Nat.min_le_right _ _))
  · exact Nat.le_trans (Nat.min_le_right _ _) (Nat.min_le_left _ _)
  · exact Nat.le_trans (Nat.min_le_right _ _) (Nat.le_trans (Nat.min_le_right _ _) (Nat.min_le_left _ _))
  · exact Nat.le_trans (Nat.min_le_left _ _) hWantLe32

/-- **Periodic Cycle Minimum Match Coverage Theorem (`#1297`)**:
    For every period `2 ≤ p ≤ 16`, `patternCycleMinMatchSpec1297 p` covers at least `2 * p` and `p + 2` tokens. -/
theorem pattern_cycle_min_match_covers_two_periods_1297
    (p : Nat) (hp2 : 2 ≤ p) (hp16 : p ≤ 16) :
    2 * p ≤ patternCycleMinMatchSpec1297 p ∧ p + 2 ≤ patternCycleMinMatchSpec1297 p := by
  unfold patternCycleMinMatchSpec1297
    LeanSonic.Core.HardwareAxioms.satMul64
    LeanSonic.Core.HardwareAxioms.satAdd64
    LeanSonic.Core.HardwareAxioms.u64MaxNat
  have h1 : Nat.min 18446744073709551615 (2 * p) = 2 * p := Nat.min_eq_right (by omega)
  have h2 : Nat.min 18446744073709551615 (p + 2) = p + 2 := Nat.min_eq_right (by omega)
  rw [h1, h2]
  exact ⟨Nat.le_max_left _ _, Nat.le_max_right _ _⟩

/-- **LowRustIR Evaluation Soundness for all 5 `#1297` Functions**: -/
theorem ir_pattern_extrap_1297_exact
    (prevTok deltaAbs vocabSize draftLen remNew remCtx maxVerifyW period : Nat)
    (isGreedy hasGrammarConflict isNeg : Bool) :
    let env : Env :=
      { u64Val := fun s =>
          match s with
          | "prev_tok" => prevTok | "delta_abs" => deltaAbs | "vocab_size" => vocabSize
          | "draft_len" => draftLen | "rem_new" => remNew | "rem_ctx" => remCtx
          | "max_verify_w" => maxVerifyW | "period" => period | _ => 0
        boolVal := fun s =>
          match s with
          | "is_greedy" => isGreedy | "has_grammar_conflict" => hasGrammarConflict
          | "is_neg" => isNeg | _ => false }
    evalBool env irPatternExtrapEnabled1297 = patternExtrapEnabledSpec1297 isGreedy hasGrammarConflict remCtx ∧
    evalBool env irPatternNextStepValid1297 = patternNextStepValidSpec1297 prevTok deltaAbs isNeg vocabSize ∧
    evalU64 env irPatternNextStepToken1297 = patternNextStepTokenSpec1297 prevTok deltaAbs isNeg vocabSize ∧
    evalU64 env irPatternVerifyWindowLen1297 = patternVerifyWindowLenSpec1297 draftLen remNew remCtx maxVerifyW ∧
    evalU64 env irPatternCycleMinMatch1297 = patternCycleMinMatchSpec1297 period := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · simp [irPatternExtrapEnabled1297, patternExtrapEnabledSpec1297,
      LeanSonic.Core.HardwareAxioms.u64MaxNat, evalBool, evalU64]
  · cases isNeg <;>
      simp [irPatternNextStepValid1297, patternNextStepValidSpec1297,
        LeanSonic.Core.HardwareAxioms.u64MaxNat, evalBool, evalU64]
  · cases isNeg <;>
      simp [irPatternNextStepToken1297, patternNextStepTokenSpec1297,
        irPatternNextStepValid1297, patternNextStepValidSpec1297,
        LeanSonic.Core.HardwareAxioms.u64MaxNat, evalBool, evalU64]
  · simp [irPatternVerifyWindowLen1297, patternVerifyWindowLenSpec1297,
      LeanSonic.Core.HardwareAxioms.u64MaxNat, Env.bindU64, evalU64]
  · simp [irPatternCycleMinMatch1297, patternCycleMinMatchSpec1297,
      LeanSonic.Core.HardwareAxioms.u64MaxNat, evalU64]

-- ============================================================================
-- 5. Issue #1349 Formal Proofs: Inkling-2 Pattern Cap & NemoChonk Deferred MTP
-- ============================================================================

/-- **Inkling-2 Non-Greedy / Grammar Conflict / Context-Exhausted Fail-Closed Theorem (`#1349`)**. -/
theorem ink2_pattern_max_draft_non_greedy_zero_1349
    (maxSpecTokens spilledCap remSteps remCtx shortCap : Nat)
    (isGreedy hasGrammarConflict isSpilled : Bool) :
    (isGreedy = false →
      ink2PatternMaxDraftSpec1349 maxSpecTokens spilledCap remSteps remCtx shortCap
        isGreedy hasGrammarConflict isSpilled = 0) ∧
    (hasGrammarConflict = true →
      ink2PatternMaxDraftSpec1349 maxSpecTokens spilledCap remSteps remCtx shortCap
        isGreedy hasGrammarConflict isSpilled = 0) ∧
    (remCtx < 2 →
      ink2PatternMaxDraftSpec1349 maxSpecTokens spilledCap remSteps remCtx shortCap
        isGreedy hasGrammarConflict isSpilled = 0) := by
  unfold ink2PatternMaxDraftSpec1349
  refine ⟨?_, ?_, ?_⟩
  · intro h; simp [h]
  · intro h; simp [h]
  · intro h
    have hNot : ¬ 2 ≤ remCtx := Nat.not_le_of_lt h
    simp [hNot]

/-- **Inkling-2 Pattern Draft Window Bound Theorem (`#1349`)**:
    When `maxSpecTokens ≥ 2`, `remSteps ≥ 2`, `remCtx ≥ 2`, the resulting draft length `d`
    satisfies `1 + d ≤ maxSpecTokens`, `1 + d ≤ remSteps`, `1 + d ≤ remCtx`, and `d ≤ shortCap`. -/
theorem ink2_pattern_max_draft_bounds_1349
    (maxSpecTokens spilledCap remSteps remCtx shortCap : Nat)
    (isGreedy hasGrammarConflict isSpilled : Bool)
    (hMs : 2 ≤ maxSpecTokens) (hRs : 2 ≤ remSteps) (hRc : 2 ≤ remCtx) :
    let d := ink2PatternMaxDraftSpec1349 maxSpecTokens spilledCap remSteps remCtx shortCap
               isGreedy hasGrammarConflict isSpilled
    1 + d ≤ maxSpecTokens ∧ 1 + d ≤ remSteps ∧ 1 + d ≤ remCtx ∧ d ≤ shortCap := by
  unfold ink2PatternMaxDraftSpec1349
  dsimp only
  by_cases hEn : isGreedy && (!hasGrammarConflict) && decide (2 ≤ maxSpecTokens) &&
                 decide (2 ≤ remSteps) && decide (2 ≤ remCtx)
  · simp only [hEn, ↓reduceIte]
    have hTierLe : (if isSpilled then Nat.min spilledCap (maxSpecTokens - 1) else maxSpecTokens - 1) ≤ maxSpecTokens - 1 := by
      cases isSpilled <;> simp [Nat.min_le_right]
    have hD1 : Nat.min (if isSpilled then Nat.min spilledCap (maxSpecTokens - 1) else maxSpecTokens - 1)
                 (Nat.min (remSteps - 1) (Nat.min (remCtx - 1) shortCap)) ≤ maxSpecTokens - 1 :=
      Nat.le_trans (Nat.min_le_left _ _) hTierLe
    have hD2 : Nat.min (if isSpilled then Nat.min spilledCap (maxSpecTokens - 1) else maxSpecTokens - 1)
                 (Nat.min (remSteps - 1) (Nat.min (remCtx - 1) shortCap)) ≤ remSteps - 1 :=
      Nat.le_trans (Nat.min_le_right _ _) (Nat.min_le_left _ _)
    have hD3 : Nat.min (if isSpilled then Nat.min spilledCap (maxSpecTokens - 1) else maxSpecTokens - 1)
                 (Nat.min (remSteps - 1) (Nat.min (remCtx - 1) shortCap)) ≤ remCtx - 1 :=
      Nat.le_trans (Nat.min_le_right _ _) (Nat.le_trans (Nat.min_le_right _ _) (Nat.min_le_left _ _))
    have hD4 : Nat.min (if isSpilled then Nat.min spilledCap (maxSpecTokens - 1) else maxSpecTokens - 1)
                 (Nat.min (remSteps - 1) (Nat.min (remCtx - 1) shortCap)) ≤ shortCap :=
      Nat.le_trans (Nat.min_le_right _ _) (Nat.le_trans (Nat.min_le_right _ _) (Nat.min_le_right _ _))
    omega
  · simp [hEn]
    omega

/-- **NemoChonk Deferred MTP KV Cursor Conservation Theorem (`#1349`)**:
    Deferring `k` committed tokens keeps `kvPos + (pendingLen + k) = (kvPos + pendingLen) + k ≤ targetPos + k`
    and `kvPos ≤ targetPos + k`. -/
theorem nc_mtp_defer_preserves_cursor_1349
    (kvPos pendingLen targetPos k : Nat)
    (hInv : kvPos + pendingLen ≤ targetPos) :
    kvPos + (pendingLen + k) ≤ targetPos + k ∧ kvPos ≤ targetPos + k := by
  omega

/-- **NemoChonk Batched MTP KV Catch-Up Exactness Theorem (`#1349`)**:
    Flushing all `pendingLen` deferred tokens yields `kvPos' = kvPos + pendingLen = committedPos`
    with `pendingLen' = 0` before native MTP drafting resumes. -/
theorem nc_mtp_flush_catches_up_exact_1349
    (kvPos pendingLen committedPos : Nat)
    (hExact : kvPos + pendingLen = committedPos) :
    let kvPos' := kvPos + pendingLen
    let pendingLen' := 0
    kvPos' = committedPos ∧ kvPos' + pendingLen' = committedPos := by
  dsimp only
  omega

/-- **NemoChonk Native MTP Resume Forces Catch-Up Flush Theorem (`#1349`)**:
    Whenever `usedPattern = false` (returning to native MTP) and `pendingLen > 0`,
    `ncMtpNeedsFlushSpec1349` is unconditionally `true`. -/
theorem nc_mtp_non_pattern_forces_flush_1349
    (pendingLen maxBatch : Nat) (hPos : 0 < pendingLen) :
    ncMtpNeedsFlushSpec1349 false pendingLen maxBatch = true := by
  unfold ncMtpNeedsFlushSpec1349
  simp [hPos]

/-- **LowRustIR Evaluation Soundness for all 3 `#1349` Functions**: -/
theorem ir_pattern_extrap_1349_exact
    (maxSpecTokens spilledCap remSteps remCtx shortCap pendingLen maxBatch : Nat)
    (isGreedy hasGrammarConflict isSpilled usedPattern hasMacroScratch : Bool) :
    let env : Env :=
      { u64Val := fun s =>
          match s with
          | "max_spec_tokens" => maxSpecTokens | "spilled_cap" => spilledCap
          | "rem_steps" => remSteps | "rem_ctx" => remCtx | "short_cap" => shortCap
          | "pending_len" => pendingLen | "max_batch" => maxBatch | _ => 0
        boolVal := fun s =>
          match s with
          | "is_greedy" => isGreedy | "has_grammar_conflict" => hasGrammarConflict
          | "is_spilled" => isSpilled | "used_pattern" => usedPattern
          | "has_macro_scratch" => hasMacroScratch | _ => false }
    evalU64 env irInk2PatternMaxDraft1349 =
      ink2PatternMaxDraftSpec1349 maxSpecTokens spilledCap remSteps remCtx shortCap
        isGreedy hasGrammarConflict isSpilled ∧
    evalBool env irNcMtpShouldDeferSync1349 =
      ncMtpShouldDeferSyncSpec1349 usedPattern hasMacroScratch pendingLen maxBatch ∧
    evalBool env irNcMtpNeedsFlush1349 =
      ncMtpNeedsFlushSpec1349 usedPattern pendingLen maxBatch := by
  refine ⟨?_, ?_, ?_⟩
  · cases isGreedy <;> cases hasGrammarConflict <;> cases isSpilled <;>
      simp [irInk2PatternMaxDraft1349, ink2PatternMaxDraftSpec1349,
        LeanSonic.Core.HardwareAxioms.u64MaxNat, Env.bindU64, evalU64, evalBool, and_assoc]
  · simp [irNcMtpShouldDeferSync1349, ncMtpShouldDeferSyncSpec1349, evalBool, evalU64]
  · simp [irNcMtpNeedsFlush1349, ncMtpNeedsFlushSpec1349, evalBool, evalU64]

end LeanSonic.Proofs.SpecVerify.PatternExtrap1297
