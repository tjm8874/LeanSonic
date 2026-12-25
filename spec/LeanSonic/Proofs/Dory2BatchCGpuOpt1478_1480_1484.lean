/-
  LeanSonic — Dory2.0-4B Deep Blackwell GPU Optimizations (`#1478`, `#1480`, `#1484`)
  ===================================================================================
  Clean-room Lean 4 SSOT constants, formal safety proofs, and Layer 2 `LowRustIR`
  executable guards (`0 sorry`, `0` custom axioms, `0 native_decide`):
    1. Issue `#1478`: Full-accept `B=2` fused draft catchup + next round's step-0 draft
       (reads 38 draft layers once instead of twice; split rollback row `emit_count` for
       draft vs `emit_count - 1` for Input-14/Target; preserves `#1479` Row 7).
    2. Issue `#1484`: Direct sparse Q8_0 DP4A LM head + `1,024`-CTA even/odd bitmask argmax
       (`+0 B` VRAM reusing existing `8 × 128 = 1,024` `argmax_vals`/`argmax_ids`).
    3. Issue `#1480`: Grammar-proposed multi-token batch (`g = 2..6`, `B = g + 1 ≤ 7`) +
       per-row masked Target verify storing `<= 7 × 16 KiB` masks in unused Row 7 of
       `logits_buf` (`+0 B` VRAM, disjoint from `B ≤ 7` logit rows).
-/

import LeanSonic.Core.LowRustIR
import LeanSonic.Core.HardwareAxioms
import LeanSonic.Proofs.Dory2LoopSpec1423
import LeanSonic.Proofs.Dory2LiveKvAndGrammar1453_1454
import LeanSonic.Proofs.Dory2CacheAndLongResend1477_1479_1485

namespace LeanSonic.Proofs.Dory2BatchCGpuOpt1478_1480_1484

open LeanSonic.Core.LowRustIR
open LeanSonic.Core.HardwareAxioms
open LeanSonic.Proofs.Dory2LoopSpec1423
open LeanSonic.Proofs.Dory2LiveKvAndGrammar1453_1454
open LeanSonic.Proofs.Dory2CacheAndLongResend1477_1479_1485

-- ============================================================================
-- 1. SSOT Constants (`#1478`, `#1480`, `#1484`)
-- ============================================================================

def dory2SparseLmHeadCtas1484 : Nat := 1024
def dory2SparseLmHeadWarps1484 : Nat := 8
def dory2SparseLmHeadMaxAllowed1484 : Nat := 4096

def dory2GrammarBatchMinDraft1480 : Nat := 2
def dory2GrammarBatchMaxDraft1480 : Nat := 6
def dory2GrammarBatchMaxB1480 : Nat := 7
def dory2GrammarBatchMaskRow7Offset1480 : Nat := 7 * 131072 * 4  -- 3,670,016 B (Row 7 of logits_buf)
def dory2GrammarBatchMaskStride1480 : Nat := 16384               -- 4,096 × 4 B per row

-- ============================================================================
-- 2. Issue `#1478`: `B=2` Fused Full-Accept Draft Catchup + Next Step-0 Draft
-- ============================================================================

def dory2FusedCatchupEligible1478
    (hasPending enabled usedSuffix : Bool)
    (gThis tierPrev tierNext posNext catchupPos rem : Nat) : Bool :=
  hasPending && enabled && !usedSuffix &&
    decide (gThis = 4) &&
    decide (tierPrev = tierNext) &&
    decide (posNext = catchupPos + 1) &&
    decide (2 ≤ rem)

def dory2FusedDraftRollbackRow1478 (emitCount : Nat) (isFused : Bool) : Nat :=
  if isFused then emitCount else emitCount - 1

/-- Theorem (`#1478` × `#1479`): In a fused `g = 4` round, draft history writes cover
    `(0, 2)` for step-0 `B=2`, then `(2, 1)`, `(3, 1)`, `(4, 1)` for steps `1..3` -> max
    end row is `5 ≤ 7`, strictly preserving `#1479` Row 7 and `8`-row buffer bounds. -/
theorem dory2_1478_fused_history_preserves_row7 (step : Nat) (hStep : step < 4) :
    let baseRow := if step = 0 then 0 else step + 1
    let rows := if step = 0 then 2 else 1
    dory2HistWritePreservesRow7_1479 baseRow rows true = true ∧
    baseRow + rows ≤ 5 := by
  unfold dory2HistWritePreservesRow7_1479 dory2LongResendRowIdx1479
  by_cases h0 : step = 0
  · subst h0; simp
  · simp only [h0, ite_false, ite_true, decide_eq_true_eq]
    omega

/-- Theorem (`#1478`): On rejection (`1 ≤ emitCount < 5`), fused draft rollback row is
    strictly `1` ahead of Input-14/Target rollback row (`emitCount - 1`) and stays `< 5`. -/
theorem dory2_1478_split_rollback_exact (emitCount : Nat)
    (hLo : 1 ≤ emitCount) (hHi : emitCount < 5) :
    dory2FusedDraftRollbackRow1478 emitCount true = emitCount ∧
    dory2FusedDraftRollbackRow1478 emitCount false = emitCount - 1 ∧
    dory2FusedDraftRollbackRow1478 emitCount true =
      dory2FusedDraftRollbackRow1478 emitCount false + 1 ∧
    dory2FusedDraftRollbackRow1478 emitCount true < dory2LongResendRowIdx1479 := by
  unfold dory2FusedDraftRollbackRow1478 dory2LongResendRowIdx1479
  simp only [ite_true, Bool.false_eq_true, ite_false]
  refine ⟨trivial, trivial, by omega, by omega⟩

-- ============================================================================
-- 3. Issue `#1484`: Direct Masked Q8_0 LM Head + 1,024-CTA Argmax (`+0 B` VRAM)
-- ============================================================================

def dory2SparseLmHeadEligible1484
    (countAllowed vocabLen maskWords : Nat)
    (isQ8Split enabled : Bool) : Bool :=
  enabled && isQ8Split &&
    decide (vocabLen = dory2Vocab1423) &&
    decide (maskWords = dory2AllowMaskWords1454) &&
    decide (countAllowed ≤ dory2SparseLmHeadMaxAllowed1484)

/-- Bijection (`#1484`): Mapping `(cta < 1024, warp < 8, halfBit < 16)` to
    `vocabId = 32 * (cta + 1024 * (warp / 2)) + 2 * halfBit + (warp % 2)` is injective,
    in-bounds `< 131,072`, and surjective onto every `vocabId < 131,072`. -/
def dory2SparseVocabId1484 (cta warp halfBit : Nat) : Nat :=
  32 * (cta + 1024 * (warp / 2)) + 2 * halfBit + (warp % 2)

theorem dory2_1484_vocab_partition_bounds_and_surjective (vid : Nat) (hVid : vid < 131072) :
    let word := vid / 32
    let bit := vid % 32
    let cta := word % 1024
    let warp := 2 * (word / 1024) + (bit % 2)
    let halfBit := bit / 2
    cta < dory2SparseLmHeadCtas1484 ∧
    warp < dory2SparseLmHeadWarps1484 ∧
    halfBit < 16 ∧
    dory2SparseVocabId1484 cta warp halfBit = vid := by
  unfold dory2SparseVocabId1484 dory2SparseLmHeadCtas1484 dory2SparseLmHeadWarps1484
  omega

theorem dory2_1484_vocab_partition_injective
    (c1 w1 b1 c2 w2 b2 : Nat)
    (hc1 : c1 < 1024) (hw1 : w1 < 8) (hb1 : b1 < 16)
    (hc2 : c2 < 1024) (hw2 : w2 < 8) (hb2 : b2 < 16)
    (hEq : dory2SparseVocabId1484 c1 w1 b1 = dory2SparseVocabId1484 c2 w2 b2) :
    c1 = c2 ∧ w1 = w2 ∧ b1 = b2 := by
  unfold dory2SparseVocabId1484 at hEq
  omega

/-- Theorem (`#1484`): `1,024` stage-1 CTA outputs fit exactly in the pre-allocated
    `8 × 128 = 1,024`-element `argmax_vals`/`argmax_ids` buffers (`+0 B` extra VRAM). -/
theorem dory2_1484_stage1_fits_existing_argmax_buf :
    dory2SparseLmHeadCtas1484 = dory2MaxVerifyB1454 * dory2ArgmaxStage1Blocks1454 := by
  decide

-- ============================================================================
-- 4. Issue `#1480`: Grammar-Proposed Batch (`g = 2..6`, `B ≤ 7`) Masked Verify
-- ============================================================================

def dory2GrammarBatchEligible1480
    (numProposed rem pos maxCtx tierStart tierEnd : Nat)
    (isQ8Split enabled : Bool) : Bool :=
  enabled && isQ8Split &&
    decide (dory2GrammarBatchMinDraft1480 ≤ numProposed) &&
    decide (numProposed ≤ dory2GrammarBatchMaxDraft1480) &&
    decide (numProposed + 1 ≤ rem) &&
    decide (pos + numProposed + 1 < maxCtx) &&
    decide (tierStart = tierEnd)

/-- Theorem (`#1480`): For any `B = numProposed + 1 ≤ 7`, target logits occupy `[0, B * 512 KiB)`
    while `B` per-row masks occupy `[Row7, Row7 + B * 16 KiB)` inside Row 7 (`512 KiB`) of
    `logits_buf` — strictly byte-disjoint and `+0 B` extra GPU VRAM! -/
theorem dory2_1480_row7_masks_disjoint_and_in_bounds (b : Nat) (hB : b ≤ dory2GrammarBatchMaxB1480) :
    b * dory2FirstLogitsBytes1454 ≤ dory2GrammarBatchMaskRow7Offset1480 ∧
    dory2GrammarBatchMaskRow7Offset1480 + b * dory2GrammarBatchMaskStride1480 ≤
      dory2MaxVerifyB1454 * dory2FirstLogitsBytes1454 := by
  unfold dory2GrammarBatchMaxB1480 at hB
  unfold dory2FirstLogitsBytes1454 dory2Vocab1454 dory2GrammarBatchMaskRow7Offset1480
    dory2GrammarBatchMaskStride1480 dory2MaxVerifyB1454
  omega

/-- Theorem (`#1480` × `#1479`): Grammar batch verify (`g ≤ 6`) writes at most `6` history
    rows (`0..5`), preserving `#1479` Row 7 (`6 ≤ 7`). -/
theorem dory2_1480_verify_hist_preserves_row7 (g : Nat) (hG : g ≤ dory2GrammarBatchMaxDraft1480) :
    dory2HistWritePreservesRow7_1479 0 g true = true := by
  unfold dory2HistWritePreservesRow7_1479 dory2LongResendRowIdx1479 dory2GrammarBatchMaxDraft1480 at *
  simp only [ite_true, decide_eq_true_eq]
  omega

-- ============================================================================
-- 5. Layer 2 `LowRustIR` Expressions, Exactness Proofs & Export List
-- ============================================================================

def irDory2FusedCatchupEligible1478Expr : BoolExpr :=
  .and (.var "has_pending")
    (.and (.var "enabled")
      (.and (.not (.var "used_suffix"))
        (.and (.eq (.var "g_this") (.lit 4))
          (.and (.eq (.var "tier_prev") (.var "tier_next"))
            (.and (.eq (.var "pos_next") (.satAdd (.var "catchup_pos") (.lit 1)))
              (.le (.lit 2) (.var "rem")))))))

theorem ir_dory2_fused_catchup_eligible_1478_exact
    (hasPending enabled usedSuffix : Bool)
    (gThis tierPrev tierNext posNext catchupPos rem : Nat)
    (hPosBound : catchupPos + 1 ≤ u64MaxNat) :
    evalBool
      { u64Val := fun k =>
          if k == "g_this" then gThis
          else if k == "tier_prev" then tierPrev
          else if k == "tier_next" then tierNext
          else if k == "pos_next" then posNext
          else if k == "catchup_pos" then catchupPos
          else if k == "rem" then rem
          else 0
        boolVal := fun k =>
          if k == "has_pending" then hasPending
          else if k == "enabled" then enabled
          else if k == "used_suffix" then usedSuffix
          else false }
      irDory2FusedCatchupEligible1478Expr =
      dory2FusedCatchupEligible1478 hasPending enabled usedSuffix gThis tierPrev tierNext posNext
        catchupPos rem := by
  unfold irDory2FusedCatchupEligible1478Expr dory2FusedCatchupEligible1478
  simp only [evalBool, evalU64, satAdd64, beq_self_eq_true, ite_true,
    Nat.min_eq_right (by decide : 4 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 1 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 2 ≤ u64MaxNat), Bool.and_assoc]
  cases hasPending <;> cases enabled <;> cases usedSuffix <;> simp [Nat.min_eq_right hPosBound]

def irDory2FusedDraftRollbackRow1478Expr : U64Expr :=
  .ite (.var "is_fused") (.var "emit_count") (.satSub (.var "emit_count") (.lit 1))

theorem ir_dory2_fused_draft_rollback_row_1478_exact (emitCount : Nat) (isFused : Bool) :
    evalU64
      { u64Val := fun k => if k == "emit_count" then emitCount else 0
        boolVal := fun k => if k == "is_fused" then isFused else false }
      irDory2FusedDraftRollbackRow1478Expr =
      dory2FusedDraftRollbackRow1478 emitCount isFused := by
  unfold irDory2FusedDraftRollbackRow1478Expr dory2FusedDraftRollbackRow1478
  simp only [evalU64, evalBool, beq_self_eq_true, ite_true,
    Nat.min_eq_right (by decide : 1 ≤ u64MaxNat)]

def irDory2SparseLmHeadEligible1484Expr : BoolExpr :=
  .and (.var "enabled")
    (.and (.var "is_q8_split")
      (.and (.eq (.var "vocab_len") (.lit dory2Vocab1423))
        (.and (.eq (.var "mask_words") (.lit dory2AllowMaskWords1454))
          (.le (.var "count_allowed") (.lit dory2SparseLmHeadMaxAllowed1484)))))

theorem ir_dory2_sparse_lmhead_eligible_1484_exact
    (countAllowed vocabLen maskWords : Nat) (isQ8Split enabled : Bool) :
    evalBool
      { u64Val := fun k =>
          if k == "count_allowed" then countAllowed
          else if k == "vocab_len" then vocabLen
          else if k == "mask_words" then maskWords
          else 0
        boolVal := fun k =>
          if k == "enabled" then enabled
          else if k == "is_q8_split" then isQ8Split
          else false }
      irDory2SparseLmHeadEligible1484Expr =
      dory2SparseLmHeadEligible1484 countAllowed vocabLen maskWords isQ8Split enabled := by
  unfold irDory2SparseLmHeadEligible1484Expr dory2SparseLmHeadEligible1484
  simp only [evalBool, evalU64, beq_self_eq_true, ite_true,
    Nat.min_eq_right (by decide : dory2Vocab1423 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : dory2AllowMaskWords1454 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : dory2SparseLmHeadMaxAllowed1484 ≤ u64MaxNat),
    Bool.and_assoc]
  cases enabled <;> cases isQ8Split <;> simp

def irDory2GrammarBatchEligible1480Expr : BoolExpr :=
  .and (.var "enabled")
    (.and (.var "is_q8_split")
      (.and (.le (.lit dory2GrammarBatchMinDraft1480) (.var "num_proposed"))
        (.and (.le (.var "num_proposed") (.lit dory2GrammarBatchMaxDraft1480))
          (.and (.le (.satAdd (.var "num_proposed") (.lit 1)) (.var "rem"))
            (.and (.lt (.satAdd (.satAdd (.var "pos") (.var "num_proposed")) (.lit 1)) (.var "max_ctx"))
              (.eq (.var "tier_start") (.var "tier_end")))))))

theorem ir_dory2_grammar_batch_eligible_1480_exact
    (numProposed rem pos maxCtx tierStart tierEnd : Nat)
    (hBound1 : numProposed + 1 ≤ u64MaxNat)
    (hBound2 : pos + numProposed + 1 ≤ u64MaxNat)
    (isQ8Split enabled : Bool) :
    evalBool
      { u64Val := fun k =>
          if k == "num_proposed" then numProposed
          else if k == "rem" then rem
          else if k == "pos" then pos
          else if k == "max_ctx" then maxCtx
          else if k == "tier_start" then tierStart
          else if k == "tier_end" then tierEnd
          else 0
        boolVal := fun k =>
          if k == "enabled" then enabled
          else if k == "is_q8_split" then isQ8Split
          else false }
      irDory2GrammarBatchEligible1480Expr =
      dory2GrammarBatchEligible1480 numProposed rem pos maxCtx tierStart tierEnd isQ8Split enabled := by
  have hBoundMid : pos + numProposed ≤ u64MaxNat := Nat.le_trans (Nat.le_succ _) hBound2
  unfold irDory2GrammarBatchEligible1480Expr dory2GrammarBatchEligible1480
  simp only [evalBool, evalU64, satAdd64, beq_self_eq_true, ite_true,
    Nat.min_eq_right (by decide : dory2GrammarBatchMinDraft1480 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : dory2GrammarBatchMaxDraft1480 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 1 ≤ u64MaxNat), Bool.and_assoc]
  cases enabled <;> cases isQ8Split <;>
    simp [Nat.min_eq_right hBound1, Nat.min_eq_right hBoundMid, Nat.min_eq_right hBound2]

def dory2BatchCGpuOpt1478_1480_1484Fns : List FnDecl :=
  [ { name := "dory2_fused_catchup_eligible_1478_ir"
      doc := "SSOT #1478: fuse full-accept draft catchup with next round step-0 draft (B=2) iff non-Suffix, g=4, same tier, pos contiguous, rem>=2."
      params :=
        [ ("has_pending", .bool)
        , ("enabled", .bool)
        , ("used_suffix", .bool)
        , ("g_this", .u64)
        , ("tier_prev", .u64)
        , ("tier_next", .u64)
        , ("pos_next", .u64)
        , ("catchup_pos", .u64)
        , ("rem", .u64) ]
      body := .retBool irDory2FusedCatchupEligible1478Expr }
  , { name := "dory2_fused_draft_rollback_row_1478_ir"
      doc := "SSOT #1478: draft rollback history row is emit_count when fused B=2 catchup ran, else emit_count - 1."
      params := [("emit_count", .u64), ("is_fused", .bool)]
      body := .retU64 irDory2FusedDraftRollbackRow1478Expr }
  , { name := "dory2_sparse_lmhead_eligible_1484_ir"
      doc := "SSOT #1484: enable direct 1,024-CTA sparse Q8_0 LM head + argmax when count_allowed <= 4,096 on Q8Split vocab=131,072."
      params :=
        [ ("count_allowed", .u64)
        , ("vocab_len", .u64)
        , ("mask_words", .u64)
        , ("is_q8_split", .bool)
        , ("enabled", .bool) ]
      body := .retBool irDory2SparseLmHeadEligible1484Expr }
  , { name := "dory2_grammar_batch_eligible_1480_ir"
      doc := "SSOT #1480: enable grammar-proposed batch verify (g=2..6, B<=7) when Q8Split, within rem & max_ctx, and same GQA tier."
      params :=
        [ ("num_proposed", .u64)
        , ("rem", .u64)
        , ("pos", .u64)
        , ("max_ctx", .u64)
        , ("tier_start", .u64)
        , ("tier_end", .u64)
        , ("is_q8_split", .bool)
        , ("enabled", .bool) ]
      body := .retBool irDory2GrammarBatchEligible1480Expr }
  ]

end LeanSonic.Proofs.Dory2BatchCGpuOpt1478_1480_1484
