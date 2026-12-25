/-
  LeanSonic — Dory2 Prefix Cache Exact-Hit Selection (`#1477`),
              `max_tokens=1` Zero-Restore Host Answer (`#1485`), &
              `>16,384`-Token GPU Row-7 Prompt-End Resend (`#1479`)
  =====================================================================
  Clean-room Lean 4 SSOT constants, formal safety proofs, and Layer 2 `LowRustIR`
  executable guards (`0 sorry`, `0` custom axioms, `0 native_decide`).
-/

import LeanSonic.Core.LowRustIR
import LeanSonic.Proofs.Dory2LoopSpec1423
import LeanSonic.Proofs.Dory2LiveKvAndGrammar1453_1454

namespace LeanSonic.Proofs.Dory2CacheAndLongResend1477_1479_1485

open LeanSonic.Core.LowRustIR
open LeanSonic.Core.HardwareAxioms
open LeanSonic.Proofs.Dory2LoopSpec1423
open LeanSonic.Proofs.Dory2LiveKvAndGrammar1453_1454

-- ============================================================================
-- 1. SSOT Constants (`#1479`)
-- ============================================================================

/-- Prompts strictly longer than `16,384` tokens skip host `FullState` snapshots
    and qualify for `+0 B` VRAM GPU Row-7 prompt-end resend (`#1479`). -/
def dory2LongResendPromptMin1479 : Nat := 16384

/-- Reserved final row (`7`) of the 8-row `verify_gdp_hist` / `verify_conv_hist` buffers. -/
def dory2LongResendRowIdx1479 : Nat := 7

/-- Active GDP/Conv slots for `K=4, d=1` (`6` Input + `44` Rec + `6` Out + `17` Draft = `73`). -/
def dory2LongResendActiveGdpSlots1479 : Nat := 73

-- ============================================================================
-- 2. Issue `#1477`: Candidate Eligibility BEFORE Best-Match Selection
-- ============================================================================

/-- Candidate eligibility predicate evaluated BEFORE comparing `candLen > bestLen` (`#1477`):
    - Exact hits (`candLen == promptLen`) require `hasFirstLogits` whenever `needFirstLogits` is set.
    - Partial prefix hits (`candLen < promptLen`) do NOT require `hasFirstLogits` because tail
      prefill computes fresh logits. -/
def dory2PrefixCandidateEligible1477
    (candLen promptLen : Nat)
    (saltOk needDraft hasDraft needFirstLogits hasFirstLogits : Bool) : Bool :=
  saltOk &&
    decide (0 < candLen) &&
    decide (candLen ≤ promptLen) &&
    (!needDraft || hasDraft) &&
    (decide (candLen < promptLen) || !needFirstLogits || hasFirstLogits)

/-- An exact-length entry missing `first_logits` is rejected BEFORE selection when
    `needFirstLogits = true`, so it can never shadow a later exact entry that has `first_logits`. -/
theorem dory2_1477_exact_without_logits_rejected
    (promptLen : Nat) (saltOk needDraft hasDraft : Bool) :
    dory2PrefixCandidateEligible1477 promptLen promptLen saltOk needDraft hasDraft true false = false := by
  unfold dory2PrefixCandidateEligible1477
  have hlt : ¬ (promptLen < promptLen) := Nat.lt_irrefl promptLen
  simp [hlt]

/-- A partial prefix (`0 < candLen < promptLen`) remains eligible even without `first_logits`
    (assuming salt and draft match) because tail prefill produces fresh logits. -/
theorem dory2_1477_partial_ignores_first_logits
    (candLen promptLen : Nat) (hPos : 0 < candLen) (hLt : candLen < promptLen)
    (needDraft hasDraft : Bool) (hDraft : (!needDraft || hasDraft) = true) :
    dory2PrefixCandidateEligible1477 candLen promptLen true needDraft hasDraft true false = true := by
  unfold dory2PrefixCandidateEligible1477
  have hLe : candLen ≤ promptLen := Nat.le_of_lt hLt
  simp [hPos, hLe, hLt, hDraft]

/-- Abstract best-candidate length fold mirroring `find_best_idx_for_grammar`:
    strictly-greater (`>`) update over pre-filtered eligible candidates. -/
def selectBestEligibleLen1477 (cands : List (Nat × Bool)) : Nat :=
  cands.foldl (fun best (len, elig) => if elig && best < len then len else best) 0

/-- Monotonicity helper: `foldl` max-update is always `≥` its accumulator. -/
private theorem selectBestEligibleLen1477_ge_acc (cands : List (Nat × Bool)) (acc : Nat) :
    acc ≤ cands.foldl (fun best (len, elig) => if elig && best < len then len else best) acc := by
  induction cands generalizing acc with
  | nil => exact Nat.le_refl acc
  | cons hd tl ih =>
      rcases hd with ⟨len, elig⟩
      simp only [List.foldl]
      by_cases h : elig && acc < len
      · simp only [h, ite_true]
        have hlt : acc < len := (Bool.and_eq_true .. |>.mp h).2 |> of_decide_eq_true
        exact Nat.le_trans (Nat.le_of_lt hlt) (ih len)
      · simp only [h, Bool.false_eq_true, ite_false]
        exact ih acc

/-- Non-shadowing theorem (`#1477`): if an eligible candidate `(L, true)` appears anywhere in
    `cands`, `selectBestEligibleLen1477 cands ≥ L` — an earlier ineligible exact entry `(L, false)`
    can NEVER shadow `(L, true)`. -/
theorem dory2_1477_eligible_never_shadowed (cands : List (Nat × Bool)) (L : Nat)
    (hMem : (L, true) ∈ cands) :
    L ≤ selectBestEligibleLen1477 cands := by
  unfold selectBestEligibleLen1477
  suffices ∀ acc, L ≤ cands.foldl (fun best (len, elig) => if elig && best < len then len else best) acc from
    this 0
  induction cands with
  | nil => cases hMem
  | cons hd tl ih =>
      intro acc
      rcases hd with ⟨len, elig⟩
      simp only [List.foldl]
      cases hMem with
      | head =>
          by_cases hlt : acc < L
          · have hcond : (true && decide (acc < L)) = true := by simp [hlt]
            simp only [hcond, ite_true]
            exact selectBestEligibleLen1477_ge_acc tl L
          · have hle : L ≤ acc := Nat.le_of_not_lt hlt
            have hcond : (true && decide (acc < L)) = false := by simp [hlt]
            simp only [hcond, Bool.false_eq_true, ite_false]
            exact Nat.le_trans hle (selectBestEligibleLen1477_ge_acc tl acc)
      | tail _ htl =>
          exact ih htl _

-- ============================================================================
-- 3. Issue `#1485`: `max_tokens == 1` Zero-Restore Host Answer
-- ============================================================================

/-- Eligibility gate for answering `max_tokens == 1` directly from an exact `FullState`
    host snapshot (`first_tok` / `first_logits`) with `0` GPU transfers and `0` state mutations. -/
def dory2Max1HostAnswerEligible1485
    (maxNew : Nat)
    (hasExactSnap sameEngine needFirstLogits hasFirstLogits saltChanged : Bool) : Bool :=
  decide (maxNew = 1) &&
    hasExactSnap &&
    sameEngine &&
    (!needFirstLogits || hasFirstLogits) &&
    !saltChanged

/-- When `maxNew = 1`, consuming the 1st token (`emitted = 1`) requires `0` subsequent GPU
    forward steps (`maxNew - 1 = 0`), proving GPU GDP/Conv/KV restoration is dead work. -/
theorem dory2_1485_max1_zero_gpu_forward_steps (maxNew : Nat)
    (_hPos : 1 ≤ maxNew) (hMax : maxNew = 1) :
    maxNew - 1 = 0 ∧ 1 ≥ maxNew := by
  omega

/-- Missing `first_logits` when `needFirstLogits = true` fails closed (`false`). -/
theorem dory2_1485_missing_logits_fails_closed
    (maxNew : Nat) (hasExactSnap sameEngine saltChanged : Bool) :
    dory2Max1HostAnswerEligible1485 maxNew hasExactSnap sameEngine true false saltChanged = false := by
  unfold dory2Max1HostAnswerEligible1485
  cases hasExactSnap <;> cases sameEngine <;> cases saltChanged <;> simp

/-- Salt change or cross-engine snapshot fails closed (`false`). -/
theorem dory2_1485_salt_or_engine_mismatch_fails_closed
    (maxNew : Nat) (hasExactSnap needFirstLogits hasFirstLogits : Bool) :
    dory2Max1HostAnswerEligible1485 maxNew hasExactSnap false needFirstLogits hasFirstLogits false = false ∧
    dory2Max1HostAnswerEligible1485 maxNew hasExactSnap true needFirstLogits hasFirstLogits true = false := by
  unfold dory2Max1HostAnswerEligible1485
  cases hasExactSnap <;> cases needFirstLogits <;> cases hasFirstLogits <;> simp

-- ============================================================================
-- 4. Issue `#1479`: `> 16,384`-Token GPU Row-7 Prompt-End Resend (`+0 B` VRAM)
-- ============================================================================

/-- History write bounds checker when Row 7 of `verify_gdp_hist`/`verify_conv_hist` may be reserved:
    when `row7Reserved = true`, every history writer MUST satisfy `baseRow + rows ≤ 7` so Row 7
    is provably never overwritten. -/
def dory2HistWritePreservesRow7_1479 (baseRow rows : Nat) (row7Reserved : Bool) : Bool :=
  if row7Reserved then
    decide (baseRow + rows ≤ dory2LongResendRowIdx1479)
  else
    decide (baseRow + rows ≤ dory2MaxVerifyB1454)

/-- Save eligibility for GPU Row-7 long-prompt resend (`#1479`). -/
def dory2Row7ResendSaveEligible1479
    (promptLen numLoops : Nat)
    (isPerLoop syncDraft needFirstLogits useFp8Prefill enabled : Bool) : Bool :=
  enabled &&
    decide (dory2LongResendPromptMin1479 < promptLen) &&
    decide (numLoops = 4) &&
    isPerLoop &&
    syncDraft &&
    !needFirstLogits &&
    !useFp8Prefill

/-- Hit eligibility for GPU Row-7 long-prompt resend (`#1479`). -/
def dory2Row7ResendHitEligible1479
    (hasEntry enabled sameEngine sameBufGen sameLoops sameKvMode sameDraft sameTokens
     kvUnmodified attnCovered needFirstLogits : Bool) : Bool :=
  hasEntry && enabled && sameEngine && sameBufGen && sameLoops && sameKvMode &&
    sameDraft && sameTokens && kvUnmodified && attnCovered && !needFirstLogits

/-- Theorem (`#1479`): Every normal verify history write (`baseRow = 0`, `rows ≤ 7`, covering
    `g ≤ 4` loop_draft and `g ≤ 7` Suffix) satisfies `dory2HistWritePreservesRow7_1479` and
    every written row index `t < rows` is strictly disjoint from Row `7` (`t ≠ 7`). -/
theorem dory2_1479_row7_disjoint_from_normal_verify (rows t : Nat)
    (hRows : rows ≤ 7) (ht : t < rows) :
    dory2HistWritePreservesRow7_1479 0 rows true = true ∧
    t ≠ dory2LongResendRowIdx1479 ∧
    dory2LongResendRowIdx1479 < dory2MaxVerifyB1454 := by
  unfold dory2HistWritePreservesRow7_1479 dory2LongResendRowIdx1479 dory2MaxVerifyB1454
  refine ⟨by simp; omega, by omega, by omega⟩

/-- Theorem (`#1479`): Any history write reaching Row 7 (`baseRow + rows > 7`) fails
    `dory2HistWritePreservesRow7_1479` when reserved, forcing fail-closed invalidation. -/
theorem dory2_1479_row7_conflict_rejected (baseRow rows : Nat) (hExceed : 7 < baseRow + rows) :
    dory2HistWritePreservesRow7_1479 baseRow rows true = false := by
  unfold dory2HistWritePreservesRow7_1479 dory2LongResendRowIdx1479
  simp only [ite_true, decide_eq_false_iff_not]
  omega

/-- Theorem (`#1479`): Prompts `≤ 16,384` tokens never trigger Row-7 long resend save,
    leaving existing host `FullState` behavior untouched. -/
theorem dory2_1479_short_prompt_untouched (promptLen numLoops : Nat)
    (hShort : promptLen ≤ dory2LongResendPromptMin1479)
    (isPerLoop syncDraft needFirstLogits useFp8Prefill enabled : Bool) :
    dory2Row7ResendSaveEligible1479 promptLen numLoops isPerLoop syncDraft needFirstLogits
      useFp8Prefill enabled = false := by
  unfold dory2Row7ResendSaveEligible1479
  have hNotGt : ¬ (dory2LongResendPromptMin1479 < promptLen) := Nat.not_lt.mpr hShort
  simp [hNotGt]

/-- Theorem (`#1479`): Any KV overwrite (`kvUnmodified = false`) or grammar logits requirement
    (`needFirstLogits = true`) fails closed (`false`). -/
theorem dory2_1479_kv_overwrite_or_logits_blocks_hit
    (hasEntry enabled sameEngine sameBufGen sameLoops sameKvMode sameDraft sameTokens attnCovered : Bool) :
    dory2Row7ResendHitEligible1479 hasEntry enabled sameEngine sameBufGen sameLoops sameKvMode
      sameDraft sameTokens false attnCovered false = false ∧
    dory2Row7ResendHitEligible1479 hasEntry enabled sameEngine sameBufGen sameLoops sameKvMode
      sameDraft sameTokens true attnCovered true = false := by
  unfold dory2Row7ResendHitEligible1479
  simp

-- ============================================================================
-- 5. Layer 2 `LowRustIR` Expressions, Exactness Proofs & Export List
-- ============================================================================

def irDory2PrefixCandidateEligible1477Expr : BoolExpr :=
  .and (.var "salt_ok")
    (.and (.lt (.lit 0) (.var "cand_len"))
      (.and (.le (.var "cand_len") (.var "prompt_len"))
        (.and (.or (.not (.var "need_draft")) (.var "has_draft"))
          (.or (.lt (.var "cand_len") (.var "prompt_len"))
            (.or (.not (.var "need_first_logits")) (.var "has_first_logits"))))))

theorem ir_dory2_prefix_candidate_eligible_1477_exact
    (candLen promptLen : Nat)
    (saltOk needDraft hasDraft needFirstLogits hasFirstLogits : Bool) :
    evalBool
      { u64Val := fun k =>
          if k == "cand_len" then candLen
          else if k == "prompt_len" then promptLen
          else 0
        boolVal := fun k =>
          if k == "salt_ok" then saltOk
          else if k == "need_draft" then needDraft
          else if k == "has_draft" then hasDraft
          else if k == "need_first_logits" then needFirstLogits
          else if k == "has_first_logits" then hasFirstLogits
          else false }
      irDory2PrefixCandidateEligible1477Expr =
      dory2PrefixCandidateEligible1477 candLen promptLen saltOk needDraft hasDraft
        needFirstLogits hasFirstLogits := by
  unfold irDory2PrefixCandidateEligible1477Expr dory2PrefixCandidateEligible1477
  simp only [evalBool, evalU64, beq_self_eq_true, ite_true,
    Nat.min_eq_right (by decide : 0 ≤ u64MaxNat), Bool.and_assoc]
  cases saltOk <;> cases needDraft <;> cases hasDraft <;>
    cases needFirstLogits <;> cases hasFirstLogits <;> simp

def irDory2Max1HostAnswerEligible1485Expr : BoolExpr :=
  .and (.eq (.var "max_new") (.lit 1))
    (.and (.var "has_exact_snap")
      (.and (.var "same_engine")
        (.and (.or (.not (.var "need_first_logits")) (.var "has_first_logits"))
          (.not (.var "salt_changed")))))

theorem ir_dory2_max1_host_answer_eligible_1485_exact
    (maxNew : Nat)
    (hasExactSnap sameEngine needFirstLogits hasFirstLogits saltChanged : Bool) :
    evalBool
      { u64Val := fun k => if k == "max_new" then maxNew else 0
        boolVal := fun k =>
          if k == "has_exact_snap" then hasExactSnap
          else if k == "same_engine" then sameEngine
          else if k == "need_first_logits" then needFirstLogits
          else if k == "has_first_logits" then hasFirstLogits
          else if k == "salt_changed" then saltChanged
          else false }
      irDory2Max1HostAnswerEligible1485Expr =
      dory2Max1HostAnswerEligible1485 maxNew hasExactSnap sameEngine needFirstLogits
        hasFirstLogits saltChanged := by
  unfold irDory2Max1HostAnswerEligible1485Expr dory2Max1HostAnswerEligible1485
  simp only [evalBool, evalU64, beq_self_eq_true, ite_true,
    Nat.min_eq_right (by decide : 1 ≤ u64MaxNat), Bool.and_assoc]
  cases hasExactSnap <;> cases sameEngine <;> cases needFirstLogits <;>
    cases hasFirstLogits <;> cases saltChanged <;> simp

def irDory2HistWritePreservesRow7_1479Expr : BoolExpr :=
  .or (.and (.var "row7_reserved")
        (.le (.satAdd (.var "base_row") (.var "rows")) (.lit dory2LongResendRowIdx1479)))
      (.and (.not (.var "row7_reserved"))
        (.le (.satAdd (.var "base_row") (.var "rows")) (.lit dory2MaxVerifyB1454)))

theorem ir_dory2_hist_write_preserves_row7_1479_exact
    (baseRow rows : Nat) (hSum : baseRow + rows ≤ u64MaxNat) (row7Reserved : Bool) :
    evalBool
      { u64Val := fun k =>
          if k == "base_row" then baseRow
          else if k == "rows" then rows
          else 0
        boolVal := fun k => if k == "row7_reserved" then row7Reserved else false }
      irDory2HistWritePreservesRow7_1479Expr =
      dory2HistWritePreservesRow7_1479 baseRow rows row7Reserved := by
  unfold irDory2HistWritePreservesRow7_1479Expr dory2HistWritePreservesRow7_1479
  simp only [evalBool, evalU64, satAdd64, beq_self_eq_true, ite_true,
    Nat.min_eq_right (by decide : dory2LongResendRowIdx1479 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : dory2MaxVerifyB1454 ≤ u64MaxNat)]
  cases row7Reserved <;> simp [Nat.min_eq_right hSum]

def irDory2Row7ResendSaveEligible1479Expr : BoolExpr :=
  .and (.var "enabled")
    (.and (.lt (.lit dory2LongResendPromptMin1479) (.var "prompt_len"))
      (.and (.eq (.var "num_loops") (.lit 4))
        (.and (.var "is_per_loop")
          (.and (.var "sync_draft")
            (.and (.not (.var "need_first_logits"))
              (.not (.var "use_fp8_prefill")))))))

theorem ir_dory2_row7_resend_save_eligible_1479_exact
    (promptLen numLoops : Nat)
    (isPerLoop syncDraft needFirstLogits useFp8Prefill enabled : Bool) :
    evalBool
      { u64Val := fun k =>
          if k == "prompt_len" then promptLen
          else if k == "num_loops" then numLoops
          else 0
        boolVal := fun k =>
          if k == "enabled" then enabled
          else if k == "is_per_loop" then isPerLoop
          else if k == "sync_draft" then syncDraft
          else if k == "need_first_logits" then needFirstLogits
          else if k == "use_fp8_prefill" then useFp8Prefill
          else false }
      irDory2Row7ResendSaveEligible1479Expr =
      dory2Row7ResendSaveEligible1479 promptLen numLoops isPerLoop syncDraft needFirstLogits
        useFp8Prefill enabled := by
  unfold irDory2Row7ResendSaveEligible1479Expr dory2Row7ResendSaveEligible1479
  simp only [evalBool, evalU64, beq_self_eq_true, ite_true,
    Nat.min_eq_right (by decide : dory2LongResendPromptMin1479 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 4 ≤ u64MaxNat), Bool.and_assoc]
  cases enabled <;> cases isPerLoop <;> cases syncDraft <;>
    cases needFirstLogits <;> cases useFp8Prefill <;> simp

def irDory2Row7ResendHitEligible1479Expr : BoolExpr :=
  .and (.var "has_entry")
    (.and (.var "enabled")
      (.and (.var "same_engine")
        (.and (.var "same_buf_gen")
          (.and (.var "same_loops")
            (.and (.var "same_kv_mode")
              (.and (.var "same_draft")
                (.and (.var "same_tokens")
                  (.and (.var "kv_unmodified")
                    (.and (.var "attn_covered")
                      (.not (.var "need_first_logits")))))))))))

theorem ir_dory2_row7_resend_hit_eligible_1479_exact
    (hasEntry enabled sameEngine sameBufGen sameLoops sameKvMode sameDraft sameTokens
     kvUnmodified attnCovered needFirstLogits : Bool) :
    evalBool
      { u64Val := fun _ => 0
        boolVal := fun k =>
          if k == "has_entry" then hasEntry
          else if k == "enabled" then enabled
          else if k == "same_engine" then sameEngine
          else if k == "same_buf_gen" then sameBufGen
          else if k == "same_loops" then sameLoops
          else if k == "same_kv_mode" then sameKvMode
          else if k == "same_draft" then sameDraft
          else if k == "same_tokens" then sameTokens
          else if k == "kv_unmodified" then kvUnmodified
          else if k == "attn_covered" then attnCovered
          else if k == "need_first_logits" then needFirstLogits
          else false }
      irDory2Row7ResendHitEligible1479Expr =
      dory2Row7ResendHitEligible1479 hasEntry enabled sameEngine sameBufGen sameLoops sameKvMode
        sameDraft sameTokens kvUnmodified attnCovered needFirstLogits := by
  unfold irDory2Row7ResendHitEligible1479Expr dory2Row7ResendHitEligible1479
  simp [evalBool, Bool.and_assoc]

def dory2CacheAndLongResend1477_1479_1485Fns : List FnDecl :=
  [ { name := "dory2_prefix_candidate_eligible_1477_ir"
      doc := "SSOT #1477: check FullState candidate eligibility (including first_logits on exact hits) BEFORE comparing cand_len > best_len."
      params :=
        [ ("cand_len", .u64)
        , ("prompt_len", .u64)
        , ("salt_ok", .bool)
        , ("need_draft", .bool)
        , ("has_draft", .bool)
        , ("need_first_logits", .bool)
        , ("has_first_logits", .bool) ]
      body := .retBool irDory2PrefixCandidateEligible1477Expr }
  , { name := "dory2_max1_host_answer_eligible_1485_ir"
      doc := "SSOT #1485: allow zero-restore host answer on exact FullState hit iff max_new == 1, same engine, no salt change, and first_logits present when needed."
      params :=
        [ ("max_new", .u64)
        , ("has_exact_snap", .bool)
        , ("same_engine", .bool)
        , ("need_first_logits", .bool)
        , ("has_first_logits", .bool)
        , ("salt_changed", .bool) ]
      body := .retBool irDory2Max1HostAnswerEligible1485Expr }
  , { name := "dory2_hist_write_preserves_row7_1479_ir"
      doc := "SSOT #1479: enforce verify history writes satisfy base_row + rows <= 7 while Row 7 holds a reserved long-prompt snapshot."
      params := [("base_row", .u64), ("rows", .u64), ("row7_reserved", .bool)]
      body := .retBool irDory2HistWritePreservesRow7_1479Expr }
  , { name := "dory2_row7_resend_save_eligible_1479_ir"
      doc := "SSOT #1479: save >16,384-token cold prompt-end GDP/Conv into reserved Row 7 (+0 B VRAM) for K=4 PerLoop draft BF16 greedy."
      params :=
        [ ("prompt_len", .u64)
        , ("num_loops", .u64)
        , ("is_per_loop", .bool)
        , ("sync_draft", .bool)
        , ("need_first_logits", .bool)
        , ("use_fp8_prefill", .bool)
        , ("enabled", .bool) ]
      body := .retBool irDory2Row7ResendSaveEligible1479Expr }
  , { name := "dory2_row7_resend_hit_eligible_1479_ir"
      doc := "SSOT #1479: restore >16,384-token prompt-end from GPU Row 7 + live KV iff engine/gen/config/tokens/KV/attn all match."
      params :=
        [ ("has_entry", .bool)
        , ("enabled", .bool)
        , ("same_engine", .bool)
        , ("same_buf_gen", .bool)
        , ("same_loops", .bool)
        , ("same_kv_mode", .bool)
        , ("same_draft", .bool)
        , ("same_tokens", .bool)
        , ("kv_unmodified", .bool)
        , ("attn_covered", .bool)
        , ("need_first_logits", .bool) ]
      body := .retBool irDory2Row7ResendHitEligible1479Expr }
  ]

end LeanSonic.Proofs.Dory2CacheAndLongResend1477_1479_1485
