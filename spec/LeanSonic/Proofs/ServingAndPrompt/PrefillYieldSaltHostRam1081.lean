/-
  LeanSonic — Self-SSOT % Audit (v3.4.0) & Lean 4 LowRustIR Proofs for
  `serving/prefill_yield.rs`, `serving/salt_admission.rs`, and `host_ram.rs` (Issue #1081)
  =========================================================================================
  Constructive Lean 4 proofs (`0 sorry`, `0 native_decide`, `0` custom axioms) elevating the
  pure control-plane scheduling, SALT budget admission, and host/cgroup RAM arithmetic from
  `0.0%` SSOT to single-source Lean 4 `LowRustIR` with unconditional overflow-free guarantees.
-/

import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.ServingAndPrompt1081

open LeanSonic.Core.LowRustIR
open LeanSonic.Core.HardwareAxioms

-- ============================================================================
-- 1. SSOT Constants (`prefill_yield.rs`, `salt_admission.rs`, `host_ram.rs`)
-- ============================================================================

def defaultPrefillYieldChunk1081 : Nat := 8192
def defaultPrefillYieldMinChunks1081 : Nat := 2
def defaultPrefillAloneChunkRows1081 : Nat := 65536
def defaultPrefillAloneMinTail1081 : Nat := 16384
def shortPromptFoldMaxToks1081 : Nat := 512
def defaultShortFoldMixedBudgetToks1081 : Nat := 2048
def shortFoldMaxLongWaitRounds1081 : Nat := 3

def saltIdleTtlSecs1081 : Nat := 300
def saltMinRetryAfterSecs1081 : Nat := 1
def saltMaxRetryAfterSecs1081 : Nat := 30
def saltMinLifeTableSamples1081 : Nat := 4

def cgroupV1UnlimitedThreshold1081 : Nat := 1152921504606846976  -- 1 << 60 (1 EiB)
def heapTrimMinDestroyedBytes1081 : Nat := 8388608               -- 8 MiB

/-- Closed enum SSOT for `--admission-policy` (`salt_admission.rs`, Issue `#1081`). -/
inductive AdmissionPolicy1081 where
  | off
  | salt
  deriving DecidableEq, Repr

-- ============================================================================
-- 2. Pure Mathematical Specifications (`Nat`)
-- ============================================================================

def shouldYieldPrefillSpec (activeDecodeSlots promptLen chunkRows minPromptChunks : Nat) : Bool :=
  decide (0 < chunkRows) &&
    decide (0 < activeDecodeSlots) &&
    decide (satMul64 chunkRows minPromptChunks < promptLen)

def alonePrefillSliceLenSpec (rem aloneChunkRows minTail : Nat) : Nat :=
  if rem == 0 then 0
  else if 0 < aloneChunkRows && aloneChunkRows < rem && minTail < rem - aloneChunkRows then
    aloneChunkRows
  else
    rem

def nextPrefillSliceLenSpec
    (activeDecodeSlots promptLen cursor chunkRows minPromptChunks aloneChunkRows aloneMinTail : Nat) : Nat :=
  if promptLen ≤ cursor then 0
  else
    let rem := promptLen - cursor
    if shouldYieldPrefillSpec activeDecodeSlots promptLen chunkRows minPromptChunks then
      Nat.min chunkRows rem
    else if 0 < chunkRows && activeDecodeSlots == 0 && 0 < aloneChunkRows then
      alonePrefillSliceLenSpec rem aloneChunkRows aloneMinTail
    else
      rem

def canPassYieldedLongSpec (candOrigLen yieldedOrigLen : Nat) : Bool :=
  decide (0 < candOrigLen) &&
    decide (candOrigLen < yieldedOrigLen) &&
    decide (candOrigLen < yieldedOrigLen - candOrigLen)

def shouldFoldShortPromptSpec (promptLen cursor : Nat) : Bool :=
  decide (cursor = 0) &&
    decide (0 < promptLen) &&
    decide (promptLen ≤ shortPromptFoldMaxToks1081)

def canFoldPrefillDeltaSpec
    (promptLen cursor : Nat) (hasYielded hasInteriorCkpt : Bool) (interiorCkptPos : Nat) : Bool :=
  (!hasYielded) &&
    decide (cursor < promptLen) &&
    decide (promptLen - cursor ≤ shortPromptFoldMaxToks1081) &&
    ((!hasInteriorCkpt) || decide (interiorCkptPos ≤ cursor) || decide (promptLen ≤ interiorCkptPos))

def shouldPrioritizeLongPrefillSpec
    (hasLongPending : Bool) (longWaitRounds maxLongWaitRounds : Nat) : Bool :=
  hasLongPending && decide (maxLongWaitRounds ≤ longWaitRounds)

def shortFoldRoundBudgetSpec
    (activeDecodeSlots : Nat) (hasLongPending : Bool) (mixedBudgetToks : Nat) : Nat :=
  if activeDecodeSlots == 0 && !hasLongPending then u64MaxNat else mixedBudgetToks

def canFoldShortWithinBudgetSpec (foldedTokens remTokens roundBudget : Nat) : Bool :=
  decide (0 < roundBudget) &&
    decide (0 < remTokens) &&
    (decide (foldedTokens = 0) ||
      (decide (remTokens ≤ roundBudget) && decide (foldedTokens ≤ roundBudget - remTokens)))

def saltOverloadWindowBoostSpec (capacityTokens activeDecodeSlots usedBudgetTokens : Nat) : Bool :=
  decide (0 < capacityTokens) &&
    decide (0 < activeDecodeSlots) &&
    decide (capacityTokens - capacityTokens / 5 ≤ usedBudgetTokens)

def saltClampNewBudgetSpec (ltBudget promptTokens capacityTokens : Nat) : Nat :=
  Nat.min (Nat.max ltBudget (Nat.max promptTokens 1)) capacityTokens

def saltCanAdmitNewSpec (usedBudget newBudget capacityTokens : Nat) : Bool :=
  decide (newBudget ≤ capacityTokens) &&
    decide (usedBudget ≤ capacityTokens - newBudget)

def saltShouldUsePriorSpec (sampleCount : Nat) : Bool :=
  decide (sampleCount < saltMinLifeTableSamples1081)

def effectiveHostRamBytesSpec (memAvail : Nat) (hasCgroup : Bool) (cgroupAvail : Nat) : Nat :=
  if hasCgroup then
    if 0 < memAvail then Nat.min memAvail cgroupAvail else cgroupAvail
  else
    memAvail

def cgroupV1LimitIsBoundedSpec (limit : Nat) : Bool :=
  decide (limit < cgroupV1UnlimitedThreshold1081)

def cgroupAvailBytesSpec (limit usage : Nat) : Nat :=
  limit - usage

def shouldTrimHeapSpec (destroyedBytes : Nat) : Bool :=
  decide (heapTrimMinDestroyedBytes1081 ≤ destroyedBytes)

-- ============================================================================
-- 3. Constructive Mathematical Theorems
-- ============================================================================

/-- Issue `#1081`: `alonePrefillSliceLenSpec` makes strict progress (`1 ≤ step ≤ rem`) and,
    whenever it splits a lone prompt, strictly preserves tail `rem - step > minTail`. -/
theorem alone_prefill_slice_progress_and_tail_1081
    (rem aloneChunkRows minTail : Nat) (hPos : 0 < rem) :
    let step := alonePrefillSliceLenSpec rem aloneChunkRows minTail
    1 ≤ step ∧ step ≤ rem ∧ (step < rem → minTail + step < rem) := by
  unfold alonePrefillSliceLenSpec
  have hNe : (rem == 0) = false := beq_false_of_ne (by omega)
  simp only [hNe, Bool.false_eq_true, ↓reduceIte]
  by_cases hSplit : 0 < aloneChunkRows ∧ aloneChunkRows < rem ∧ minTail < rem - aloneChunkRows
  · rcases hSplit with ⟨h1, h2, h3⟩
    have hCond : (decide (0 < aloneChunkRows) && decide (aloneChunkRows < rem) &&
        decide (minTail < rem - aloneChunkRows)) = true := by simp [h1, h2, h3]
    simp only [hCond, ↓reduceIte]
    exact ⟨by omega, by omega, fun _ => by omega⟩
  · have hCond : (decide (0 < aloneChunkRows) && decide (aloneChunkRows < rem) &&
        decide (minTail < rem - aloneChunkRows)) = false := by
      simp only [Bool.and_eq_false_iff, decide_eq_false_iff_not]
      by_cases h1 : 0 < aloneChunkRows
      · by_cases h2 : aloneChunkRows < rem
        · right; intro h3; exact hSplit ⟨h1, h2, h3⟩
        · left; right; exact h2
      · left; left; exact h1
    simp only [hCond, Bool.false_eq_true, ↓reduceIte]
    exact ⟨by omega, Nat.le_refl _, fun hLt => absurd hLt (Nat.lt_irrefl _)⟩

/-- Issue `#1081`: `canPassYieldedLongSpec` is irreflexive, asymmetric, and strictly equivalent
    to `0 < cand ∧ 2 * cand < yielded` with zero `2 * cand` overflow. -/
theorem can_pass_yielded_long_dag_1081 (cand yielded : Nat) :
    (canPassYieldedLongSpec cand yielded = true ↔ (0 < cand ∧ 2 * cand < yielded)) ∧
    canPassYieldedLongSpec cand cand = false ∧
    (canPassYieldedLongSpec cand yielded = true → canPassYieldedLongSpec yielded cand = false) := by
  unfold canPassYieldedLongSpec
  refine ⟨?_, ?_, ?_⟩
  · simp only [Bool.and_eq_true, decide_eq_true_eq]
    constructor <;> intro h <;> omega
  · simp
  · intro h
    simp only [Bool.and_eq_true, decide_eq_true_eq] at h
    have hNot : ¬ yielded < cand := by omega
    simp [hNot]

/-- Issue `#1081`: Exact universal overflow-free equivalence for `saltOverloadWindowBoostSpec`:
    `saltOverloadWindowBoostSpec cap active used = true ↔ (0 < cap ∧ 0 < active ∧ 8 * cap ≤ 10 * used)`
    for ALL `Nat` (eliminating `u64::MAX` saturation hazards in `used * 10 >= cap * 8`). -/
theorem salt_overload_window_boost_equiv_80pct_1081 (cap active used : Nat) :
    saltOverloadWindowBoostSpec cap active used = true ↔
      (0 < cap ∧ 0 < active ∧ 8 * cap ≤ 10 * used) := by
  unfold saltOverloadWindowBoostSpec
  simp only [Bool.and_eq_true, decide_eq_true_eq]
  constructor <;> intro h <;> omega

/-- Issue `#1081`: Exact universal overflow-free SALT budget admission equivalence
    `(newBudget ≤ cap ∧ used ≤ cap - newBudget) ↔ used + newBudget ≤ cap`, plus `u64::MAX` boundary. -/
theorem salt_can_admit_new_overflow_free_1081 (used newBudget cap : Nat) :
    (saltCanAdmitNewSpec used newBudget cap = true ↔ used + newBudget ≤ cap) ∧
    saltCanAdmitNewSpec u64MaxNat 1 u64MaxNat = false ∧
    saltCanAdmitNewSpec 0 u64MaxNat u64MaxNat = true := by
  refine ⟨?_, by decide, by decide⟩
  unfold saltCanAdmitNewSpec
  simp only [Bool.and_eq_true, decide_eq_true_eq]
  constructor <;> intro h <;> omega

/-- Issue `#1081`: Overflow-free short-fold budget check equivalence and `u64::MAX` guard. -/
theorem can_fold_short_within_budget_overflow_free_1081 (folded rem budget : Nat) :
    (canFoldShortWithinBudgetSpec folded rem budget = true ↔
      (0 < budget ∧ 0 < rem ∧ (folded = 0 ∨ folded + rem ≤ budget))) ∧
    canFoldShortWithinBudgetSpec u64MaxNat 1 u64MaxNat = false := by
  refine ⟨?_, by decide⟩
  unfold canFoldShortWithinBudgetSpec
  simp only [Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq]
  constructor <;> intro h <;> omega

/-- Issue `#1081`: Host RAM capping, cgroup v1 1 EiB boundary, and zero-overhead heap-trim laws. -/
theorem host_ram_cgroup_and_trim_laws_1081 (memAvail cgroupAvail : Nat) :
    (0 < memAvail → effectiveHostRamBytesSpec memAvail true cgroupAvail ≤ memAvail) ∧
    (0 < memAvail → effectiveHostRamBytesSpec memAvail true cgroupAvail ≤ cgroupAvail) ∧
    effectiveHostRamBytesSpec memAvail false cgroupAvail = memAvail ∧
    shouldTrimHeapSpec 0 = false ∧
    shouldTrimHeapSpec heapTrimMinDestroyedBytes1081 = true ∧
    cgroupV1LimitIsBoundedSpec 1152921504606846975 = true ∧
    cgroupV1LimitIsBoundedSpec cgroupV1UnlimitedThreshold1081 = false := by
  refine ⟨?_, ?_, rfl, by decide, by decide, by decide, by decide⟩
  · intro hPos
    unfold effectiveHostRamBytesSpec
    simp [hPos, Nat.min_le_left]
  · intro hPos
    unfold effectiveHostRamBytesSpec
    simp [hPos, Nat.min_le_right]

-- ============================================================================
-- 4. LowRustIR Expressions & Function Declarations
-- ============================================================================

def irShouldYieldPrefillExpr : BoolExpr :=
  .and (.lt (.lit 0) (.var "chunk_rows"))
    (.and (.lt (.lit 0) (.var "active_decode_slots"))
      (.lt (.satMul (.var "chunk_rows") (.var "min_prompt_chunks")) (.var "prompt_len")))

def irAlonePrefillSliceLenExpr : U64Expr :=
  .ite (.eq (.var "rem") (.lit 0))
    (.lit 0)
    (.ite
      (.and (.lt (.lit 0) (.var "alone_chunk_rows"))
        (.and (.lt (.var "alone_chunk_rows") (.var "rem"))
          (.lt (.var "min_tail") (.satSub (.var "rem") (.var "alone_chunk_rows")))))
      (.var "alone_chunk_rows")
      (.var "rem"))

def irNextPrefillSliceLenExpr : U64Expr :=
  .ite (.le (.var "prompt_len") (.var "cursor"))
    (.lit 0)
    (.letU64 "rem" (.satSub (.var "prompt_len") (.var "cursor"))
      (.ite irShouldYieldPrefillExpr
        (.min (.var "chunk_rows") (.var "rem"))
        (.ite
          (.and (.lt (.lit 0) (.var "chunk_rows"))
            (.and (.eq (.var "active_decode_slots") (.lit 0))
              (.lt (.lit 0) (.var "alone_chunk_rows"))))
          (.ite
            (.and (.lt (.var "alone_chunk_rows") (.var "rem"))
              (.lt (.var "alone_min_tail") (.satSub (.var "rem") (.var "alone_chunk_rows"))))
            (.var "alone_chunk_rows")
            (.var "rem"))
          (.var "rem"))))

def irCanPassYieldedLongExpr : BoolExpr :=
  .and (.lt (.lit 0) (.var "cand_orig_len"))
    (.and (.lt (.var "cand_orig_len") (.var "yielded_orig_len"))
      (.lt (.var "cand_orig_len") (.satSub (.var "yielded_orig_len") (.var "cand_orig_len"))))

def irShouldFoldShortPromptExpr : BoolExpr :=
  .and (.eq (.var "cursor") (.lit 0))
    (.and (.lt (.lit 0) (.var "prompt_len"))
      (.le (.var "prompt_len") (.lit shortPromptFoldMaxToks1081)))

def irCanFoldPrefillDeltaExpr : BoolExpr :=
  .and (.not (.var "has_yielded"))
    (.and (.lt (.var "cursor") (.var "prompt_len"))
      (.and (.le (.satSub (.var "prompt_len") (.var "cursor")) (.lit shortPromptFoldMaxToks1081))
        (.or (.not (.var "has_interior_ckpt"))
          (.or (.le (.var "interior_ckpt_pos") (.var "cursor"))
            (.le (.var "prompt_len") (.var "interior_ckpt_pos"))))))

def irShouldPrioritizeLongPrefillExpr : BoolExpr :=
  .and (.var "has_long_pending")
    (.le (.var "max_long_wait_rounds") (.var "long_wait_rounds"))

def irShortFoldRoundBudgetExpr : U64Expr :=
  .ite (.and (.eq (.var "active_decode_slots") (.lit 0)) (.not (.var "has_long_pending")))
    (.lit u64MaxNat)
    (.var "mixed_budget_toks")

def irCanFoldShortWithinBudgetExpr : BoolExpr :=
  .and (.lt (.lit 0) (.var "round_budget"))
    (.and (.lt (.lit 0) (.var "rem_tokens"))
      (.or (.eq (.var "folded_tokens") (.lit 0))
        (.and (.le (.var "rem_tokens") (.var "round_budget"))
          (.le (.var "folded_tokens") (.satSub (.var "round_budget") (.var "rem_tokens"))))))

def irSaltOverloadWindowBoostExpr : BoolExpr :=
  .and (.lt (.lit 0) (.var "capacity_tokens"))
    (.and (.lt (.lit 0) (.var "active_decode_slots"))
      (.le (.satSub (.var "capacity_tokens") (.div (.var "capacity_tokens") (.lit 5)))
        (.var "used_budget_tokens")))

def irSaltClampNewBudgetExpr : U64Expr :=
  .min (.max (.var "lt_budget") (.max (.var "prompt_tokens") (.lit 1))) (.var "capacity_tokens")

def irSaltCanAdmitNewExpr : BoolExpr :=
  .and (.le (.var "new_budget") (.var "capacity_tokens"))
    (.le (.var "used_budget") (.satSub (.var "capacity_tokens") (.var "new_budget")))

def irSaltShouldUsePriorExpr : BoolExpr :=
  .lt (.var "sample_count") (.lit saltMinLifeTableSamples1081)

def irEffectiveHostRamBytesExpr : U64Expr :=
  .ite (.var "has_cgroup")
    (.ite (.lt (.lit 0) (.var "mem_avail"))
      (.min (.var "mem_avail") (.var "cgroup_avail"))
      (.var "cgroup_avail"))
    (.var "mem_avail")

def irCgroupV1LimitIsBoundedExpr : BoolExpr :=
  .lt (.var "limit") (.lit cgroupV1UnlimitedThreshold1081)

def irCgroupAvailBytesExpr : U64Expr :=
  .satSub (.var "limit") (.var "usage")

def irShouldTrimHeapExpr : BoolExpr :=
  .le (.lit heapTrimMinDestroyedBytes1081) (.var "destroyed_bytes")

-- ============================================================================
-- 4b. Issue #1338 (`basalt#3961`): `eff_rem` Acyclic Pass & Unsplit Delta IR
-- ============================================================================

def effRemAtAdmission1338Spec (origLen initialCursor : Nat) : Nat :=
  origLen - initialCursor

def canPassYieldedByEffRem1338Spec
    (candEffRem headEffRem candRem headRem chunkRows : Nat) (candHasYielded : Bool) : Bool :=
  canPassYieldedLongSpec candEffRem headEffRem ||
    ((!candHasYielded) &&
      decide (candRem ≤ chunkRows) &&
      canPassYieldedLongSpec candRem headRem)

def nextPrefillSliceLenEffRem1338Spec
    (activeDecodeSlots promptLen initialCursor cursor chunkRows minPromptChunks aloneChunkRows aloneMinTail : Nat) : Nat :=
  if promptLen ≤ cursor then 0
  else
    let rem := promptLen - cursor
    let effRem := promptLen - initialCursor
    if shouldYieldPrefillSpec activeDecodeSlots effRem chunkRows minPromptChunks then
      Nat.min chunkRows rem
    else if 0 < chunkRows && activeDecodeSlots == 0 && 0 < aloneChunkRows then
      alonePrefillSliceLenSpec rem aloneChunkRows aloneMinTail
    else
      rem

def irCanPassYieldedByEffRem1338Expr : BoolExpr :=
  .or
    (.and (.lt (.lit 0) (.var "cand_eff_rem"))
      (.and (.lt (.var "cand_eff_rem") (.var "head_eff_rem"))
        (.lt (.var "cand_eff_rem") (.satSub (.var "head_eff_rem") (.var "cand_eff_rem")))))
    (.and (.not (.var "cand_has_yielded"))
      (.and (.le (.var "cand_rem") (.var "chunk_rows"))
        (.and (.lt (.lit 0) (.var "cand_rem"))
          (.and (.lt (.var "cand_rem") (.var "head_rem"))
            (.lt (.var "cand_rem") (.satSub (.var "head_rem") (.var "cand_rem")))))))

def irNextPrefillSliceLenEffRem1338Expr : U64Expr :=
  .ite (.le (.var "prompt_len") (.var "cursor"))
    (.lit 0)
    (.letU64 "rem" (.satSub (.var "prompt_len") (.var "cursor"))
      (.letU64 "eff_rem" (.satSub (.var "prompt_len") (.var "initial_cursor"))
        (.ite
          (.and (.lt (.lit 0) (.var "chunk_rows"))
            (.and (.lt (.lit 0) (.var "active_decode_slots"))
              (.lt (.satMul (.var "chunk_rows") (.var "min_prompt_chunks")) (.var "eff_rem"))))
          (.min (.var "chunk_rows") (.var "rem"))
          (.ite
            (.and (.lt (.lit 0) (.var "chunk_rows"))
              (.and (.eq (.var "active_decode_slots") (.lit 0))
                (.lt (.lit 0) (.var "alone_chunk_rows"))))
            (.ite
              (.and (.lt (.var "alone_chunk_rows") (.var "rem"))
                (.lt (.var "alone_min_tail") (.satSub (.var "rem") (.var "alone_chunk_rows"))))
              (.var "alone_chunk_rows")
              (.var "rem"))
            (.var "rem")))))

def prefillYieldSaltHostRam1081Fns : List FnDecl :=
  [ { name := "should_yield_prefill_ir"
      doc := "SSOT #1081 conditional chunked prefill yield gate (serving/prefill_yield.rs)."
      params :=
        [ ("active_decode_slots", .u64), ("prompt_len", .u64)
        , ("chunk_rows", .u64), ("min_prompt_chunks", .u64) ]
      body := .retBool irShouldYieldPrefillExpr }
  , { name := "alone_prefill_slice_len_ir"
      doc := "SSOT #1081 overflow-free lone-prompt chunked slice length preserving alone_min_tail."
      params := [ ("rem", .u64), ("alone_chunk_rows", .u64), ("min_tail", .u64) ]
      body := .retU64 irAlonePrefillSliceLenExpr }
  , { name := "next_prefill_slice_len_ir"
      doc := "SSOT #1081 next prefill slice length with strict progress and lone-tail preservation."
      params :=
        [ ("active_decode_slots", .u64), ("prompt_len", .u64), ("cursor", .u64)
        , ("chunk_rows", .u64), ("min_prompt_chunks", .u64)
        , ("alone_chunk_rows", .u64), ("alone_min_tail", .u64) ]
      body := .retU64 irNextPrefillSliceLenExpr }
  , { name := "can_pass_yielded_long_ir"
      doc := "SSOT #1081 overflow-free half-length pass DAG predicate (2 * cand < yielded)."
      params := [ ("cand_orig_len", .u64), ("yielded_orig_len", .u64) ]
      body := .retBool irCanPassYieldedLongExpr }
  , { name := "should_fold_short_prompt_ir"
      doc := "SSOT #1081 fresh short-prompt folding eligibility (cursor==0 && 1..=512)."
      params := [ ("prompt_len", .u64), ("cursor", .u64) ]
      body := .retBool irShouldFoldShortPromptExpr }
  , { name := "can_fold_prefill_delta_ir"
      doc := "SSOT #1081 ragged delta folding guard (unyielded, 1..=512 rem, no interior ckpt strictly inside)."
      params :=
        [ ("prompt_len", .u64), ("cursor", .u64), ("has_yielded", .bool)
        , ("has_interior_ckpt", .bool), ("interior_ckpt_pos", .u64) ]
      body := .retBool irCanFoldPrefillDeltaExpr }
  , { name := "should_prioritize_long_prefill_ir"
      doc := "SSOT #1081 starvation ceiling guard prioritizing waited long prompt."
      params :=
        [ ("has_long_pending", .bool), ("long_wait_rounds", .u64), ("max_long_wait_rounds", .u64) ]
      body := .retBool irShouldPrioritizeLongPrefillExpr }
  , { name := "short_fold_round_budget_ir"
      doc := "SSOT #1081 per-round short-prompt folding token budget (u64::MAX for short-only burst)."
      params :=
        [ ("active_decode_slots", .u64), ("has_long_pending", .bool), ("mixed_budget_toks", .u64) ]
      body := .retU64 irShortFoldRoundBudgetExpr }
  , { name := "can_fold_short_within_budget_ir"
      doc := "SSOT #1081 overflow-free short-prompt round budget check."
      params := [ ("folded_tokens", .u64), ("rem_tokens", .u64), ("round_budget", .u64) ]
      body := .retBool irCanFoldShortWithinBudgetExpr }
  , { name := "salt_overload_window_boost_ir"
      doc := "SSOT #1081 overflow-free 80% SALT utilization boost check (used >= cap - cap/5)."
      params :=
        [ ("capacity_tokens", .u64), ("active_decode_slots", .u64), ("used_budget_tokens", .u64) ]
      body := .retBool irSaltOverloadWindowBoostExpr }
  , { name := "salt_clamp_new_budget_ir"
      doc := "SSOT #1081 SALT new session budget clamp min(max(lt, max(prompt, 1)), cap)."
      params := [ ("lt_budget", .u64), ("prompt_tokens", .u64), ("capacity_tokens", .u64) ]
      body := .retU64 irSaltClampNewBudgetExpr }
  , { name := "salt_can_admit_new_ir"
      doc := "SSOT #1081 unconditional overflow-free SALT budget admission guard (new <= cap && used <= cap - new)."
      params := [ ("used_budget", .u64), ("new_budget", .u64), ("capacity_tokens", .u64) ]
      body := .retBool irSaltCanAdmitNewExpr }
  , { name := "salt_should_use_prior_ir"
      doc := "SSOT #1081 OnlineLifeTable prior fallback gate (sample_count < 4)."
      params := [ ("sample_count", .u64) ]
      body := .retBool irSaltShouldUsePriorExpr }
  , { name := "effective_host_ram_bytes_ir"
      doc := "SSOT #1081 host MemAvailable + cgroup min-cap combiner (host_ram.rs)."
      params := [ ("mem_avail", .u64), ("has_cgroup", .bool), ("cgroup_avail", .u64) ]
      body := .retU64 irEffectiveHostRamBytesExpr }
  , { name := "cgroup_v1_limit_is_bounded_ir"
      doc := "SSOT #1081 Linux cgroup v1 < 1 EiB sentinel check."
      params := [ ("limit", .u64) ]
      body := .retBool irCgroupV1LimitIsBoundedExpr }
  , { name := "cgroup_avail_bytes_ir"
      doc := "SSOT #1081 cgroup remaining bytes limit.saturating_sub(usage)."
      params := [ ("limit", .u64), ("usage", .u64) ]
      body := .retU64 irCgroupAvailBytesExpr }
  , { name := "should_trim_heap_ir"
      doc := "SSOT #1081 glibc malloc_trim(0) 8 MiB threshold predicate."
      params := [ ("destroyed_bytes", .u64) ]
      body := .retBool irShouldTrimHeapExpr }
  , { name := "eff_rem_at_admission_1338_ir"
      doc := "SSOT #1338 fixed admission-time unprefilled remaining tokens orig_len.saturating_sub(initial_cursor)."
      params := [ ("orig_len", .u64), ("initial_cursor", .u64) ]
      body := .retU64 (.satSub (.var "orig_len") (.var "initial_cursor")) }
  , { name := "can_pass_yielded_by_eff_rem_1338_ir"
      doc := "SSOT #1338 2-tier acyclic yielded-pass guard: fixed eff_rem half-length DAG OR 1-chunk unyielded delta pass."
      params :=
        [ ("cand_eff_rem", .u64), ("head_eff_rem", .u64)
        , ("cand_rem", .u64), ("head_rem", .u64)
        , ("chunk_rows", .u64), ("cand_has_yielded", .bool) ]
      body := .retBool irCanPassYieldedByEffRem1338Expr }
  , { name := "next_prefill_slice_len_eff_rem_1338_ir"
      doc := "SSOT #1338 next prefill slice length using admission eff_rem = prompt_len - initial_cursor for yield threshold."
      params :=
        [ ("active_decode_slots", .u64), ("prompt_len", .u64)
        , ("initial_cursor", .u64), ("cursor", .u64)
        , ("chunk_rows", .u64), ("min_prompt_chunks", .u64)
        , ("alone_chunk_rows", .u64), ("alone_min_tail", .u64) ]
      body := .retU64 irNextPrefillSliceLenEffRem1338Expr } ]

-- ============================================================================
-- 5. Universal LowRustIR Equivalence Theorems
-- ============================================================================

/-- Universal LowRustIR equivalence for `prefill_yield.rs` core slicing & DAG predicates (`#1081`). -/
theorem ir_prefill_yield_slice_and_dag_exact_1081
    (activeDecodeSlots promptLen cursor chunkRows minPromptChunks aloneChunkRows aloneMinTail : Nat)
    (candOrigLen yieldedOrigLen : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          match s with
          | "active_decode_slots" => activeDecodeSlots
          | "prompt_len" => promptLen
          | "cursor" => cursor
          | "chunk_rows" => chunkRows
          | "min_prompt_chunks" => minPromptChunks
          | "alone_chunk_rows" => aloneChunkRows
          | "alone_min_tail" => aloneMinTail
          | "min_tail" => aloneMinTail
          | "rem" => promptLen - cursor
          | "cand_orig_len" => candOrigLen
          | "yielded_orig_len" => yieldedOrigLen
          | _ => 0
        boolVal := fun _ => false }
    evalBool env irShouldYieldPrefillExpr =
      shouldYieldPrefillSpec activeDecodeSlots promptLen chunkRows minPromptChunks ∧
    evalU64 env irAlonePrefillSliceLenExpr =
      alonePrefillSliceLenSpec (promptLen - cursor) aloneChunkRows aloneMinTail ∧
    evalBool env irCanPassYieldedLongExpr =
      canPassYieldedLongSpec candOrigLen yieldedOrigLen := by
  have hMin0 : Nat.min u64MaxNat 0 = 0 := by decide
  refine ⟨?_, ?_, ?_⟩
  · unfold irShouldYieldPrefillExpr shouldYieldPrefillSpec
    simp [evalBool, evalU64, hMin0, Bool.and_assoc]
  · unfold irAlonePrefillSliceLenExpr alonePrefillSliceLenSpec
    simp only [evalU64, evalBool, hMin0]
    by_cases h0 : promptLen - cursor = 0
    · simp [h0]
    · have hb : (promptLen - cursor == 0) = false := beq_false_of_ne h0
      simp [h0, hb, Bool.and_assoc]
  · unfold irCanPassYieldedLongExpr canPassYieldedLongSpec
    simp [evalBool, evalU64, hMin0, Bool.and_assoc]

/-- Universal LowRustIR equivalence for `prefill_yield.rs` folding, starvation & SALT boost (`#1081`). -/
theorem ir_prefill_yield_fold_and_boost_exact_1081
    (promptLen cursor interiorCkptPos longWaitRounds maxLongWaitRounds : Nat)
    (activeDecodeSlots mixedBudgetToks foldedTokens remTokens roundBudget : Nat)
    (capacityTokens usedBudgetTokens : Nat)
    (hasYielded hasInteriorCkpt hasLongPending : Bool) :
    let env : Env :=
      { u64Val := fun s =>
          match s with
          | "prompt_len" => promptLen
          | "cursor" => cursor
          | "interior_ckpt_pos" => interiorCkptPos
          | "long_wait_rounds" => longWaitRounds
          | "max_long_wait_rounds" => maxLongWaitRounds
          | "active_decode_slots" => activeDecodeSlots
          | "mixed_budget_toks" => mixedBudgetToks
          | "folded_tokens" => foldedTokens
          | "rem_tokens" => remTokens
          | "round_budget" => roundBudget
          | "capacity_tokens" => capacityTokens
          | "used_budget_tokens" => usedBudgetTokens
          | _ => 0
        boolVal := fun s =>
          match s with
          | "has_yielded" => hasYielded
          | "has_interior_ckpt" => hasInteriorCkpt
          | "has_long_pending" => hasLongPending
          | _ => false }
    evalBool env irShouldFoldShortPromptExpr = shouldFoldShortPromptSpec promptLen cursor ∧
    evalBool env irCanFoldPrefillDeltaExpr =
      canFoldPrefillDeltaSpec promptLen cursor hasYielded hasInteriorCkpt interiorCkptPos ∧
    evalBool env irShouldPrioritizeLongPrefillExpr =
      shouldPrioritizeLongPrefillSpec hasLongPending longWaitRounds maxLongWaitRounds ∧
    evalU64 env irShortFoldRoundBudgetExpr =
      shortFoldRoundBudgetSpec activeDecodeSlots hasLongPending mixedBudgetToks ∧
    evalBool env irCanFoldShortWithinBudgetExpr =
      canFoldShortWithinBudgetSpec foldedTokens remTokens roundBudget ∧
    evalBool env irSaltOverloadWindowBoostExpr =
      saltOverloadWindowBoostSpec capacityTokens activeDecodeSlots usedBudgetTokens := by
  have hL0 : Nat.min u64MaxNat 0 = 0 := by decide
  have hL5 : Nat.min u64MaxNat 5 = 5 := by decide
  have hL512 : Nat.min u64MaxNat shortPromptFoldMaxToks1081 = shortPromptFoldMaxToks1081 := by decide
  have hLMax : Nat.min u64MaxNat u64MaxNat = u64MaxNat := by decide
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · unfold irShouldFoldShortPromptExpr shouldFoldShortPromptSpec
    simp [evalBool, evalU64, hL0, hL512, Bool.and_assoc]
  · unfold irCanFoldPrefillDeltaExpr canFoldPrefillDeltaSpec
    simp [evalBool, evalU64, hL512, Bool.and_assoc, Bool.or_assoc]
  · unfold irShouldPrioritizeLongPrefillExpr shouldPrioritizeLongPrefillSpec
    simp [evalBool, evalU64]
  · unfold irShortFoldRoundBudgetExpr shortFoldRoundBudgetSpec
    simp only [evalU64, evalBool, hL0, hLMax]
    by_cases h0 : activeDecodeSlots = 0 <;> cases hasLongPending <;> simp [h0]
  · unfold irCanFoldShortWithinBudgetExpr canFoldShortWithinBudgetSpec
    simp [evalBool, evalU64, hL0, Bool.and_assoc]
  · unfold irSaltOverloadWindowBoostExpr saltOverloadWindowBoostSpec
    simp [evalBool, evalU64, hL0, hL5, Bool.and_assoc]

/-- Universal LowRustIR equivalence for `salt_admission.rs` & `host_ram.rs` (`#1081`). -/
theorem ir_salt_and_host_ram_exact_1081
    (ltBudget promptTokens capacityTokens usedBudget newBudget sampleCount : Nat)
    (memAvail cgroupAvail limit usage destroyedBytes : Nat)
    (hasCgroup : Bool) :
    let env : Env :=
      { u64Val := fun s =>
          match s with
          | "lt_budget" => ltBudget
          | "prompt_tokens" => promptTokens
          | "capacity_tokens" => capacityTokens
          | "used_budget" => usedBudget
          | "new_budget" => newBudget
          | "sample_count" => sampleCount
          | "mem_avail" => memAvail
          | "cgroup_avail" => cgroupAvail
          | "limit" => limit
          | "usage" => usage
          | "destroyed_bytes" => destroyedBytes
          | _ => 0
        boolVal := fun s =>
          match s with
          | "has_cgroup" => hasCgroup
          | _ => false }
    evalU64 env irSaltClampNewBudgetExpr = saltClampNewBudgetSpec ltBudget promptTokens capacityTokens ∧
    evalBool env irSaltCanAdmitNewExpr = saltCanAdmitNewSpec usedBudget newBudget capacityTokens ∧
    evalBool env irSaltShouldUsePriorExpr = saltShouldUsePriorSpec sampleCount ∧
    evalU64 env irEffectiveHostRamBytesExpr = effectiveHostRamBytesSpec memAvail hasCgroup cgroupAvail ∧
    evalBool env irCgroupV1LimitIsBoundedExpr = cgroupV1LimitIsBoundedSpec limit ∧
    evalU64 env irCgroupAvailBytesExpr = cgroupAvailBytesSpec limit usage ∧
    evalBool env irShouldTrimHeapExpr = shouldTrimHeapSpec destroyedBytes := by
  have hL0 : Nat.min u64MaxNat 0 = 0 := by decide
  have hL1 : Nat.min u64MaxNat 1 = 1 := by decide
  have hL4 : Nat.min u64MaxNat saltMinLifeTableSamples1081 = saltMinLifeTableSamples1081 := by decide
  have hLCg : Nat.min u64MaxNat cgroupV1UnlimitedThreshold1081 = cgroupV1UnlimitedThreshold1081 := by decide
  have hLTr : Nat.min u64MaxNat heapTrimMinDestroyedBytes1081 = heapTrimMinDestroyedBytes1081 := by decide
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · unfold irSaltClampNewBudgetExpr saltClampNewBudgetSpec
    simp [evalU64, hL1]
  · unfold irSaltCanAdmitNewExpr saltCanAdmitNewSpec
    simp [evalBool, evalU64]
  · unfold irSaltShouldUsePriorExpr saltShouldUsePriorSpec
    simp [evalBool, evalU64, hL4]
  · unfold irEffectiveHostRamBytesExpr effectiveHostRamBytesSpec
    cases hasCgroup <;> simp [evalU64, evalBool, hL0]
  · unfold irCgroupV1LimitIsBoundedExpr cgroupV1LimitIsBoundedSpec
    simp [evalBool, evalU64, hLCg]
  · unfold irCgroupAvailBytesExpr cgroupAvailBytesSpec
    simp [evalU64]
  · unfold irShouldTrimHeapExpr shouldTrimHeapSpec
    simp [evalBool, evalU64, hLTr]

-- ============================================================================
-- 6. Issue #1338 (`basalt#3961`) Formal Proofs: `eff_rem` Acyclic DAG & Unsplit Delta
-- ============================================================================

/-- Issue `#1338`: Strict acyclic DAG laws (irreflexivity, asymmetry, transitivity) on fixed
    admission-time `eff_rem = orig_len - initial_cursor`, preventing ping-pong between yielded
    multi-chunk prompts even as live cursors advance. -/
theorem eff_rem_half_length_dag_1338 (a b c : Nat) :
    canPassYieldedLongSpec a a = false ∧
    (canPassYieldedLongSpec a b = true → canPassYieldedLongSpec b a = false) ∧
    (canPassYieldedLongSpec a b = true → canPassYieldedLongSpec b c = true →
      canPassYieldedLongSpec a c = true) := by
  refine ⟨?_, ?_, ?_⟩
  · unfold canPassYieldedLongSpec
    simp only [Bool.and_eq_false_iff, decide_eq_false_iff_not]
    omega
  · intro hab
    unfold canPassYieldedLongSpec at hab ⊢
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hab
    simp only [Bool.and_eq_false_iff, decide_eq_false_iff_not]
    omega
  · intro hab hbc
    unfold canPassYieldedLongSpec at hab hbc ⊢
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hab hbc ⊢
    omega

/-- Issue `#1338`: An unyielded 1-chunk-completing delta (`0 < rem ≤ chunk_rows`) finishes in a
    single slice (`cursor + slice = promptLen`, `0` tokens remaining) and therefore NEVER
    re-enters `pending` as yielded, preserving acyclicity without ping-pong. -/
theorem one_chunk_delta_completes_without_reyield_1338
    (activeDecodeSlots promptLen initialCursor cursor chunkRows minPromptChunks aloneChunkRows aloneMinTail : Nat)
    (hLt : cursor < promptLen)
    (hOneChunk : promptLen - cursor ≤ chunkRows)
    (hAlone : aloneChunkRows = 0 ∨ promptLen - cursor ≤ aloneChunkRows) :
    let slice := nextPrefillSliceLenEffRem1338Spec
      activeDecodeSlots promptLen initialCursor cursor chunkRows minPromptChunks aloneChunkRows aloneMinTail
    slice = promptLen - cursor ∧ cursor + slice = promptLen := by
  dsimp only
  unfold nextPrefillSliceLenEffRem1338Spec
  have hNotLe : ¬ promptLen ≤ cursor := by omega
  simp only [hNotLe, ↓reduceIte]
  split
  · constructor
    · exact Nat.min_eq_right hOneChunk
    · have hEq : Nat.min chunkRows (promptLen - cursor) = promptLen - cursor :=
        Nat.min_eq_right hOneChunk
      omega
  · split
    · unfold alonePrefillSliceLenSpec
      have hNe0 : (promptLen - cursor == 0) = false := by
        simp only [beq_eq_false_iff_ne]; omega
      have hCond : (decide (0 < aloneChunkRows) && decide (aloneChunkRows < promptLen - cursor) &&
          decide (aloneMinTail < promptLen - cursor - aloneChunkRows)) = false := by
        simp only [Bool.and_eq_false_iff, decide_eq_false_iff_not]
        rcases hAlone with h0 | hle
        · left; left; omega
        · left; right; omega
      simp only [hNe0, hCond, Bool.false_eq_true, ↓reduceIte]
      exact ⟨trivial, by omega⟩
    · exact ⟨rfl, by omega⟩

/-- Issue `#1338`: Strict progress & bounds for `nextPrefillSliceLenEffRem1338Spec` whenever
    `cursor < promptLen` and `0 < chunkRows`. -/
theorem next_prefill_slice_len_eff_rem_progress_1338
    (activeDecodeSlots promptLen initialCursor cursor chunkRows minPromptChunks aloneChunkRows aloneMinTail : Nat)
    (hLt : cursor < promptLen) (hChunk : 0 < chunkRows) :
    let slice := nextPrefillSliceLenEffRem1338Spec
      activeDecodeSlots promptLen initialCursor cursor chunkRows minPromptChunks aloneChunkRows aloneMinTail
    0 < slice ∧ cursor + slice ≤ promptLen := by
  dsimp only
  unfold nextPrefillSliceLenEffRem1338Spec
  have hNotLe : ¬ promptLen ≤ cursor := by omega
  simp only [hNotLe, ↓reduceIte]
  split
  · constructor
    · exact Nat.lt_min.mpr ⟨hChunk, by omega⟩
    · have hle : Nat.min chunkRows (promptLen - cursor) ≤ promptLen - cursor := Nat.min_le_right _ _
      omega
  · split
    · unfold alonePrefillSliceLenSpec
      have hNe0 : (promptLen - cursor == 0) = false := by
        simp only [beq_eq_false_iff_ne]; omega
      simp only [hNe0, Bool.false_eq_true, ↓reduceIte]
      split <;> rename_i hCond
      · simp only [Bool.and_eq_true, decide_eq_true_eq] at hCond
        omega
      · omega
    · omega

/-- Issue `#1338` (`basalt#3961`) concrete witness:
    1. Cached `121K` turn (`119K` cached -> `eff_rem = 2,000`) passes yielded `185K` cold prefill.
    2. Cached `121K` turn (`111K` cached -> `eff_rem = 10,000 <= 2 * 8,192`) is NOT split into `8192 + 1808`. -/
theorem eff_rem_cached_delta_1338_witness :
    effRemAtAdmission1338Spec 121000 119000 = 2000 ∧
    canPassYieldedByEffRem1338Spec 2000 185000 2000 119464 8192 false = true ∧
    nextPrefillSliceLenEffRem1338Spec 4 121000 111000 111000 8192 2 65536 16384 = 10000 ∧
    nextPrefillSliceLenEffRem1338Spec 4 121000 0 0 8192 2 65536 16384 = 8192 := by
  decide

/-- Universal LowRustIR equivalence for `#1338` `eff_rem` pass & slice-length planners. -/
theorem ir_prefill_yield_eff_rem_1338_exact
    (origLen initialCursor candEffRem headEffRem candRem headRem chunkRows : Nat)
    (candHasYielded : Bool) :
    let env : Env :=
      { u64Val := fun s =>
          match s with
          | "orig_len" => origLen
          | "initial_cursor" => initialCursor
          | "cand_eff_rem" => candEffRem
          | "head_eff_rem" => headEffRem
          | "cand_rem" => candRem
          | "head_rem" => headRem
          | "chunk_rows" => chunkRows
          | _ => 0
        boolVal := fun s =>
          match s with
          | "cand_has_yielded" => candHasYielded
          | _ => false }
    evalU64 env (.satSub (.var "orig_len") (.var "initial_cursor")) =
      effRemAtAdmission1338Spec origLen initialCursor ∧
    evalBool env irCanPassYieldedByEffRem1338Expr =
      canPassYieldedByEffRem1338Spec candEffRem headEffRem candRem headRem chunkRows candHasYielded := by
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  refine ⟨?_, ?_⟩
  · unfold effRemAtAdmission1338Spec
    simp [evalU64]
  · unfold irCanPassYieldedByEffRem1338Expr canPassYieldedByEffRem1338Spec canPassYieldedLongSpec
    cases candHasYielded <;> simp [evalBool, evalU64, h0, Bool.and_assoc]

end LeanSonic.Proofs.ServingAndPrompt1081
