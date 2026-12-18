/-
  LeanSonic — Qwen4 MTP & Adaptive Speculative Verification SSOT (`#1116`)
  ========================================================================
  Constructive Lean 4 proofs (`0 sorry`, `0 native_decide`, `0` custom axioms) for
  `crates/leansonic-core/src/qwen4_mtp.rs`:
    1. Single-source constants: verify forward/commit word counts, MTP commit chunk/cap,
       graph key token mask (`>= Q4_VOCAB`), guided few-allowed limit (`64`), and
       Qwen4 JSON punctuation draft token IDs.
    2. Graph key injectivity (zero collision) & `< 2^31` (never `i32::MIN`) across
       `(forbid_masked, shortlist_k, sparse, sampling)`.
    3. Verify dispatch (`wide_cache`, `fast_b8`, `early_shared`, `paired`, `direct_moe_max_b`)
       and `q4_reuse_plan` `live = b * Q4_TOP_K <= 64` bound whenever `paired = true`.
    4. Adaptive Q6 tree selection (`select_tree`, `route_unique`, `Feedback`) proving
       clamped width `<= Q4_VERIFY_MAX_B (16)`, node admission `nodes_len < width`,
       MTP backoff retry bound (`idle >= 7 => backoff = false`), and suffix/guided/JSON guards.
    5. Universal `LowRustIR` equivalences for key emitted `*_1116_ir` guards.
-/

import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.Qwen4MtpSsot1116

open LeanSonic.Core.LowRustIR
open LeanSonic.Core.HardwareAxioms

-- ============================================================================
-- 1. Single-Source Constants (exported to `generated_spec.rs`)
-- ============================================================================

def q4VerifyMaxB1116 : Nat := 16
def q4TopK1116 : Nat := 8
def q4Vocab1116 : Nat := 248320
def q4VerifyForwardWords1116 : Nat := 128 + q4VerifyMaxB1116 + 4
def q4VerifyCommitWords1116 : Nat := 1 + q4VerifyMaxB1116
def q4MtpCommitChunk1116 : Nat := 64
def q4MtpCommitBufCap1116 : Nat := 4096
def q4MtpGraphKeyTokenMask1116 : Nat := 1048575
def q4GuidedFewAllowedMaxT969 : Nat := 64

def q4JsonTokArray1116 : Nat := 58
def q4JsonTokNewline1116 : Nat := 198
def q4JsonTokSpace1116 : Nat := 220
def q4JsonTokQuoteAfterSpace1116 : Nat := 328
def q4JsonTokKeyAfterSpace1116 : Nat := 5046
def q4JsonTokKeyOpen1116 : Nat := 4754
def q4JsonTokKeyEnd1116 : Nat := 763

-- ============================================================================
-- 2. Pure Specifications (Graph Key, Shortlist, Verify Dispatch, Reuse Plan)
-- ============================================================================

/-- Bit-packed MTP CUDA-graph cache key:
    bits `0..=19` = `forbid_masked & 0xFFFFF`, bits `20..=26` = `shortlist_k & 0x7F`,
    bit `27` = `sampling`, bit `30` = `sparse`. Because bit fields are disjoint,
    disjoint addition equals bitwise OR and stays strictly `< 2^31` (never `i32::MIN`). -/
def mtpGraphKey1116Spec (forbidMasked shortlistK : Nat) (sparse sampling : Bool) : Nat :=
  satAdd64
    (satAdd64
      (satAdd64 (forbidMasked % 1048576) (satMul64 1048576 (shortlistK % 128)))
      (if sampling then 134217728 else 0))
    (if sparse then 1073741824 else 0)

def mtpShortlistK1116Spec (adaptiveQ6 tempZero hasMultilingual : Bool) (basePos : Nat) : Nat :=
  if adaptiveQ6 && tempZero && decide (basePos < 512) then 32
  else if hasMultilingual then 0
  else if decide (512 ≤ basePos) then 64
  else 32

def mtpWantSparse1116Spec (basePos : Nat) : Bool :=
  decide (2048 ≤ satAdd64 basePos 8)

def mtpShortlistModeFlag1116Spec (shortlistK : Nat) : Nat :=
  if shortlistK = 32 then 268435456
  else if shortlistK = 48 then 1342177280
  else if shortlistK = 64 then 805306368
  else if shortlistK = 100 then 536870912
  else 0

def mtpEmitFlag1116Spec (isSampling : Bool) : Nat :=
  if isSampling then 134217728 else 0

def mtpWideCache1116Spec (l2CacheBytes : Nat) (adaptiveQ6 : Bool) : Bool :=
  decide (83886080 ≤ l2CacheBytes) || adaptiveQ6

def mtpFastB81116Spec (useShOverlap wideCache : Bool) (b : Nat) : Bool :=
  useShOverlap && decide (b = 8) && wideCache

def mtpEarlyShared1116Spec (shOverlapB8 wideCache : Bool) (b : Nat) : Bool :=
  shOverlapB8 && decide (b ≤ 8) && wideCache

def mtpPaired1116Spec (shOverlapB8 fastB8 adaptiveQ6 : Bool) (b : Nat) : Bool :=
  shOverlapB8 && (fastB8 || (adaptiveQ6 && decide (2 ≤ b) && decide (b ≤ 7)))

def mtpDirectMoeMaxB1116Spec (wideCache : Bool) : Nat :=
  if wideCache then 8 else 6

def mtpReusePlanLive1116Spec (b topK : Nat) : Nat :=
  satMul64 b topK

def mtpVerifyClampDlen1116Spec (draftsLen : Nat) : Nat :=
  Nat.min draftsLen 15

def mtpWarmupEligible1116Spec (spilledLayers freeVramBytes : Nat) : Bool :=
  decide (spilledLayers = 0) && decide (2147483648 ≤ freeVramBytes)

def mtpWarmupUpper1116Spec (suffixMax totalVramBytes maxCtx : Nat) : Nat :=
  let chunkCap := if decide (totalVramBytes ≤ 19327352832) then 128 else 256
  Nat.min (Nat.min (Nat.min (satAdd64 suffixMax 1) chunkCap) maxCtx) 256

def mtpPendingNeedsFlush1116Spec (pendingLen toksLen : Nat) : Bool :=
  decide (64 < satAdd64 pendingLen toksLen)

-- ============================================================================
-- 3. Pure Specifications (Adaptive Q6 Tree, Feedback, Suffix, Guided, JSON)
-- ============================================================================

def mtpFeedbackWidth1116Spec (cold hitLt35 hitLe56 : Bool) : Nat :=
  if hitLt35 then 4 else if cold && hitLe56 then 7 else 8

def mtpFeedbackBackoffActive1116Spec (cold : Bool) (idle : Nat) : Bool :=
  cold && decide (idle < 7)

def mtpFeedbackNextIdle1116Spec (call : Bool) (idle : Nat) : Nat :=
  if call then 0 else satAdd64 idle 1

def mtpFeedbackExtraAcc1116Spec (hj h1 h2 : Nat) : Nat :=
  hj - Nat.max h1 h2

def mtpFeedbackCostSampleOk1116Spec (n : Nat) : Bool :=
  decide (2 ≤ n)

def mtpRouteUniqueLen1116Spec (len common : Nat) : Nat :=
  len - common

def mtpSelectTreeClampWidth1116Spec (width : Nat) : Nat :=
  Nat.min (Nat.max width 1) 16

def mtpSelectTreeSkipAlt1116Spec (h : Nat) (hasBoth sameFirst : Bool) : Bool :=
  decide (h = 1) && hasBoth && sameFirst

def mtpSelectTreeCanAddNode1116Spec (nodesLen width : Nat) : Bool :=
  decide (nodesLen < width)

def mtpSelectTreeUseMinCutoff1116Spec (h j : Nat) : Bool :=
  decide (h = 0) && decide (j = 0)

def mtpSuffixFillThreshold1116Spec (cap : Nat) : Nat :=
  if decide (cap < 8) then cap else 8

def mtpPosGeDf2Window1116Spec (pos : Nat) : Bool :=
  decide (2048 ≤ pos)

def mtpBatchSuffixArgsValid1116Spec (k hLen curLen posLen : Nat) : Bool :=
  decide (0 < k) && decide (0 < hLen) && decide (hLen = curLen) && decide (hLen = posLen)

def mtpBatchSuffixLongThresh1116Spec (k : Nat) : Nat :=
  Nat.min 4 k

def mtpAdaptiveBurstArgsValid1116Spec (minMatch maxBurstK n : Nat) : Bool :=
  decide (2 ≤ minMatch) && decide (0 < maxBurstK) && decide (minMatch < n)

def mtpAdaptiveBurstAllowFull1116Spec (enabled : Bool) (histLen : Nat) : Bool :=
  enabled && decide (32768 ≤ histLen)

def mtpBatchOverlayArgsValid1116Spec (k c maxC curLen slotsLen : Nat) : Bool :=
  decide (0 < k) && decide (0 < c) && decide (c ≤ maxC) &&
  decide (c = curLen) && decide (c = slotsLen)

/-- `0 = forced_draft`, `1 = bonus`, `2 = unforced_draft`. -/
def mtpGuidedRowKind1116Spec (j dLen : Nat) (isForced : Bool) : Nat :=
  if decide (j < dLen) && isForced then 0
  else if decide (j = dLen) then 1
  else 2

def mtpCanOverlapGuidedVerify1116Spec
    (useGraph useBodyGraph hadPrefix overlapEnabled : Bool) : Bool :=
  useGraph && useBodyGraph && hadPrefix && overlapEnabled

def mtpGuidedUsesCertHead1116Spec
    (nonForced : Nat) (certRound hasCert isBf16 : Bool) : Bool :=
  decide (nonForced = 0) || (decide (nonForced ≤ 3) && !certRound && hasCert && isBf16)

def mtpFewAllowedHeaderOk1116Spec (b maxPerRow : Nat) : Bool :=
  decide (0 < b) && decide (b ≤ 8) && decide (2 ≤ maxPerRow) && decide (maxPerRow ≤ 64)

def mtpFewAllowedOverflow1116Spec (count maxPerRow cursor : Nat) : Bool :=
  decide (maxPerRow < count) || decide (512 ≤ cursor)

def mtpIdenticalWindowWidthOk1116Spec (mode b : Nat) : Bool :=
  if mode = 1 then decide (2 ≤ b) && decide (b ≤ 3)
  else if mode = 2 then decide (4 ≤ b) && decide (b ≤ 8)
  else if mode = 3 then decide (2 ≤ b) && decide (b ≤ 8)
  else false

def mtpJsonCompactEligible1116Spec (draftLen rawLen : Nat) : Bool :=
  decide (5 ≤ draftLen) && decide (draftLen ≤ rawLen)

-- ============================================================================
-- 4. Constructive Safety & Non-Collision Theorems
-- ============================================================================

private theorem mtpGraphKey1116Spec_unpacked (fm sk : Nat) (sp sa : Bool)
    (hFm : fm < 1048576) (hSk : sk < 128) :
    mtpGraphKey1116Spec fm sk sp sa =
      fm + 1048576 * (sk + 128 * ((if sa then 1 else 0) + 8 * (if sp then 1 else 0))) := by
  have hModFm : fm % 1048576 = fm := Nat.mod_eq_of_lt hFm
  have hModSk : sk % 128 = sk := Nat.mod_eq_of_lt hSk
  have hMulBound : 1048576 * sk ≤ u64MaxNat :=
    Nat.le_trans (Nat.mul_le_mul_left 1048576 (Nat.le_of_lt hSk)) (by decide)
  have hMul : satMul64 1048576 sk = 1048576 * sk := Nat.min_eq_right hMulBound
  have hAdd1Bound : fm + 1048576 * sk ≤ u64MaxNat :=
    Nat.le_trans (Nat.add_le_add (Nat.le_of_lt hFm) (Nat.mul_le_mul_left 1048576 (Nat.le_of_lt hSk))) (by decide)
  have hAdd1 : satAdd64 fm (1048576 * sk) = fm + 1048576 * sk := Nat.min_eq_right hAdd1Bound
  have hSaBound : (if sa then 134217728 else 0) ≤ 134217728 := by cases sa <;> decide
  have hAdd2Bound : fm + 1048576 * sk + (if sa then 134217728 else 0) ≤ u64MaxNat :=
    Nat.le_trans (Nat.add_le_add
      (Nat.add_le_add (Nat.le_of_lt hFm) (Nat.mul_le_mul_left 1048576 (Nat.le_of_lt hSk)))
      hSaBound) (by decide)
  have hAdd2 : satAdd64 (fm + 1048576 * sk) (if sa then 134217728 else 0) =
      fm + 1048576 * sk + (if sa then 134217728 else 0) := Nat.min_eq_right hAdd2Bound
  have hSpBound : (if sp then 1073741824 else 0) ≤ 1073741824 := by cases sp <;> decide
  have hAdd3Bound : fm + 1048576 * sk + (if sa then 134217728 else 0) + (if sp then 1073741824 else 0) ≤ u64MaxNat :=
    Nat.le_trans (Nat.add_le_add
      (Nat.add_le_add
        (Nat.add_le_add (Nat.le_of_lt hFm) (Nat.mul_le_mul_left 1048576 (Nat.le_of_lt hSk)))
        hSaBound)
      hSpBound) (by decide)
  have hAdd3 : satAdd64 (fm + 1048576 * sk + (if sa then 134217728 else 0))
      (if sp then 1073741824 else 0) =
      fm + 1048576 * sk + (if sa then 134217728 else 0) + (if sp then 1073741824 else 0) :=
    Nat.min_eq_right hAdd3Bound
  unfold mtpGraphKey1116Spec
  rw [hModFm, hModSk, hMul, hAdd1, hAdd2, hAdd3]
  have h1 : (134217728 : Nat) = 1048576 * 128 := by decide
  have h2 : (1073741824 : Nat) = 1048576 * 1024 := by decide
  have h3 : (134217728 + 1073741824 : Nat) = 1048576 * 1152 := by decide
  cases sp <;> cases sa
  · simp only [Bool.false_eq_true, ↓reduceIte, Nat.mul_zero, Nat.add_zero]
  · simp only [Bool.false_eq_true, ↓reduceIte, Nat.add_zero, Nat.mul_zero]
    rw [Nat.add_assoc, h1, ← Nat.mul_add]
  · simp only [Bool.false_eq_true, ↓reduceIte, Nat.add_zero, Nat.zero_add, Nat.mul_one]
    rw [Nat.add_assoc, h2, ← Nat.mul_add]
  · simp only [↓reduceIte, Nat.mul_one]
    rw [Nat.add_assoc, Nat.add_assoc, h3, ← Nat.mul_add]

/-- Theorem 1 (`#1116` Graph Key Injectivity & `i32::MIN` Safety):
    For any valid masked token IDs (`< 2^20`), shortlist sizes (`< 128`), and
    `(sparse, sampling)` booleans, `mtpGraphKey1116Spec` is strictly injective
    (zero CUDA-graph cache collision) and strictly `< 2^31` (never `i32::MIN`). -/
theorem mtp_graph_key_injective_and_nonneg_1116
    (fm1 fm2 sk1 sk2 : Nat) (sp1 sp2 sa1 sa2 : Bool)
    (hFm1 : fm1 < 1048576) (hFm2 : fm2 < 1048576)
    (hSk1 : sk1 < 128) (hSk2 : sk2 < 128) :
    mtpGraphKey1116Spec fm1 sk1 sp1 sa1 < 2147483648 ∧
    (mtpGraphKey1116Spec fm1 sk1 sp1 sa1 = mtpGraphKey1116Spec fm2 sk2 sp2 sa2 →
      fm1 = fm2 ∧ sk1 = sk2 ∧ sp1 = sp2 ∧ sa1 = sa2) := by
  rw [mtpGraphKey1116Spec_unpacked fm1 sk1 sp1 sa1 hFm1 hSk1,
      mtpGraphKey1116Spec_unpacked fm2 sk2 sp2 sa2 hFm2 hSk2]
  constructor
  · have hHi : sk1 + 128 * ((if sa1 then 1 else 0) + 8 * (if sp1 then 1 else 0)) ≤ 1279 := by
      cases sp1 <;> cases sa1 <;> simp <;> omega
    have hProd : 1048576 * (sk1 + 128 * ((if sa1 then 1 else 0) + 8 * (if sp1 then 1 else 0))) ≤ 1048576 * 1279 :=
      Nat.mul_le_mul_left 1048576 hHi
    have hSum : fm1 + 1048576 * (sk1 + 128 * ((if sa1 then 1 else 0) + 8 * (if sp1 then 1 else 0))) <
        1048576 + 1048576 * 1279 := Nat.add_lt_add_of_lt_of_le hFm1 hProd
    exact Nat.lt_of_lt_of_le hSum (by decide)
  · intro hEq
    have hFmEq : fm1 = fm2 := by
      have hMod := congrArg (· % 1048576) hEq
      simp [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hFm1, Nat.mod_eq_of_lt hFm2] at hMod
      exact hMod
    subst hFmEq
    have hRest1 : sk1 + 128 * ((if sa1 then 1 else 0) + 8 * (if sp1 then 1 else 0)) =
        sk2 + 128 * ((if sa2 then 1 else 0) + 8 * (if sp2 then 1 else 0)) :=
      Nat.eq_of_mul_eq_mul_left (by decide) (Nat.add_left_cancel hEq)
    have hSkEq : sk1 = sk2 := by
      have hMod := congrArg (· % 128) hRest1
      simp [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hSk1, Nat.mod_eq_of_lt hSk2] at hMod
      exact hMod
    subst hSkEq
    have hFlags : (if sa1 then 1 else 0) + 8 * (if sp1 then 1 else 0) =
        (if sa2 then 1 else 0) + 8 * (if sp2 then 1 else 0) :=
      Nat.eq_of_mul_eq_mul_left (by decide) (Nat.add_left_cancel hRest1)
    cases sp1 <;> cases sp2 <;> cases sa1 <;> cases sa2 <;> simp at hFlags ⊢

/-- Theorem 2 (`#1116` `q4_reuse_plan` `live <= 64` & Shortlist `< 128` Safety):
    - Whenever `paired` is enabled (via `fast_b8` where `b = 8` or `adaptive_q6` where `b ∈ [2, 7]`),
      `live = b * Q4_TOP_K ≤ 64`, fitting inside the 64-entry expert-offset table with zero OOB.
    - `mtpShortlistK1116Spec` always returns `< 128` (guaranteed valid for `mtpGraphKey1116Spec`). -/
theorem mtp_reuse_plan_live_le_64_and_shortlist_valid_1116
    (shOverlapB8 useShOverlap wideCache adaptiveQ6 tempZero hasMultilingual : Bool)
    (b basePos : Nat) :
    (mtpPaired1116Spec shOverlapB8 (mtpFastB81116Spec useShOverlap wideCache b) adaptiveQ6 b = true →
      b ≤ 8 ∧ mtpReusePlanLive1116Spec b q4TopK1116 ≤ 64) ∧
    mtpShortlistK1116Spec adaptiveQ6 tempZero hasMultilingual basePos < 128 := by
  constructor
  · intro hP
    have hb : b ≤ 8 := by
      unfold mtpPaired1116Spec mtpFastB81116Spec at hP
      cases shOverlapB8 <;> cases useShOverlap <;> cases wideCache <;> cases adaptiveQ6 <;>
        simp_all <;> omega
    refine ⟨hb, ?_⟩
    unfold mtpReusePlanLive1116Spec q4TopK1116 satMul64
    have hLe : Nat.min u64MaxNat (b * 8) ≤ b * 8 := Nat.min_le_right _ _
    omega
  · unfold mtpShortlistK1116Spec
    cases adaptiveQ6 <;> cases tempZero <;> cases hasMultilingual <;>
      by_cases h : basePos < 512 <;> by_cases h512 : 512 ≤ basePos <;> simp [h, h512]

/-- Theorem 3 (`#1116` Tree Width `<= Q4_VERIFY_MAX_B`, Feedback Width & Backoff Retry):
    - `select_tree` clamped width always lies in `[1, Q4_VERIFY_MAX_B]` (`1..=16`), and
      adding a node only when `nodesLen < width` preserves `nodesLen + 1 ≤ width ≤ 16`.
    - `Feedback::choose` width lies in `{4, 7, 8} ⊆ [4, 8]`, and after `idle ≥ 7` skipped steps
      `mtpFeedbackBackoffActive1116Spec` is guaranteed `false` (unconditional retry). -/
theorem mtp_tree_width_and_feedback_backoff_safe_1116
    (width nodesLen idle : Nat) (cold hitLt35 hitLe56 : Bool) :
    (1 ≤ mtpSelectTreeClampWidth1116Spec width ∧
      mtpSelectTreeClampWidth1116Spec width ≤ q4VerifyMaxB1116) ∧
    (mtpSelectTreeCanAddNode1116Spec nodesLen (mtpSelectTreeClampWidth1116Spec width) = true →
      nodesLen + 1 ≤ q4VerifyMaxB1116) ∧
    (4 ≤ mtpFeedbackWidth1116Spec cold hitLt35 hitLe56 ∧
      mtpFeedbackWidth1116Spec cold hitLt35 hitLe56 ≤ 8) ∧
    (7 ≤ idle → mtpFeedbackBackoffActive1116Spec cold idle = false) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · unfold mtpSelectTreeClampWidth1116Spec q4VerifyMaxB1116
    constructor
    · exact Nat.le_min.mpr ⟨Nat.le_max_right width 1, by decide⟩
    · exact Nat.min_le_right _ 16
  · intro hAdd
    unfold mtpSelectTreeCanAddNode1116Spec mtpSelectTreeClampWidth1116Spec at hAdd
    unfold q4VerifyMaxB1116
    simp only [decide_eq_true_eq] at hAdd
    have hLe : Nat.min (Nat.max width 1) 16 ≤ 16 := Nat.min_le_right _ 16
    omega
  · unfold mtpFeedbackWidth1116Spec
    cases cold <;> cases hitLt35 <;> cases hitLe56 <;> decide
  · intro hIdle
    unfold mtpFeedbackBackoffActive1116Spec
    have hNotLt : ¬ (idle < 7) := by omega
    cases cold <;> simp [hNotLt]

/-- Theorem 4 (`#1116` Constants & Guided/Verify Window Bounds):
    - `Q4_VOCAB ≤ TOKEN_MASK` (`248320 ≤ 1048575`), `VERIFY_COMMIT_WORDS ≥ 4`.
    - `mtpVerifyClampDlen1116Spec d + 1 ≤ Q4_VERIFY_MAX_B (16)`.
    - `mtpFewAllowedHeaderOk1116Spec` guarantees `b * maxPerRow ≤ 512` (fits `Q4FewAllowedPlan969.ids`). -/
theorem mtp_constants_and_guided_bounds_1116 (dLen b maxPerRow : Nat) :
    q4Vocab1116 ≤ q4MtpGraphKeyTokenMask1116 ∧
    4 ≤ q4VerifyCommitWords1116 ∧
    1 + mtpVerifyClampDlen1116Spec dLen ≤ q4VerifyMaxB1116 ∧
    (mtpFewAllowedHeaderOk1116Spec b maxPerRow = true → b * maxPerRow ≤ 512) := by
  refine ⟨by decide, by decide, ?_, ?_⟩
  · unfold mtpVerifyClampDlen1116Spec q4VerifyMaxB1116
    have hLe : Nat.min dLen 15 ≤ 15 := Nat.min_le_right dLen 15
    omega
  · intro hOk
    unfold mtpFewAllowedHeaderOk1116Spec at hOk
    simp at hOk
    rcases hOk with ⟨⟨⟨_, hb⟩, _⟩, hm⟩
    exact Nat.mul_le_mul hb hm

-- ============================================================================
-- 5. Layer-2 LowRustIR Definitions (emitted into `generated_low_ir.rs`)
-- ============================================================================

def irMtpGraphKey1116Expr : U64Expr :=
  .satAdd
    (.satAdd
      (.satAdd
        (.mod (.var "forbid_masked") (.lit 1048576))
        (.satMul (.lit 1048576) (.mod (.var "shortlist_k") (.lit 128))))
      (.ite (.var "sampling") (.lit 134217728) (.lit 0)))
    (.ite (.var "sparse") (.lit 1073741824) (.lit 0))

def irMtpShortlistK1116Expr : U64Expr :=
  .ite
    (.and (.and (.var "adaptive_q6") (.var "temp_zero")) (.lt (.var "base_pos") (.lit 512)))
    (.lit 32)
    (.ite (.var "has_multilingual") (.lit 0)
      (.ite (.le (.lit 512) (.var "base_pos")) (.lit 64) (.lit 32)))

def irMtpPaired1116Expr : BoolExpr :=
  .and (.var "sh_overlap_b8")
    (.or (.var "fast_b8")
      (.and (.and (.var "adaptive_q6") (.le (.lit 2) (.var "b"))) (.le (.var "b") (.lit 7))))

def irMtpFeedbackWidth1116Expr : U64Expr :=
  .ite (.var "hit_lt_35") (.lit 4)
    (.ite (.and (.var "cold") (.var "hit_le_56")) (.lit 7) (.lit 8))

def irMtpSelectTreeClampWidth1116Expr : U64Expr :=
  .min (.max (.var "width") (.lit 1)) (.lit 16)

def irMtpGuidedRowKind1116Expr : U64Expr :=
  .ite (.and (.lt (.var "j") (.var "d_len")) (.var "is_forced")) (.lit 0)
    (.ite (.eq (.var "j") (.var "d_len")) (.lit 1) (.lit 2))

def irMtpGraphKey1116Fn : FnDecl :=
  { name := "mtp_graph_key_1116_ir"
    doc := "SSOT #1116: collision-free non-negative MTP CUDA-graph cache key."
    params := [("forbid_masked", .u64), ("shortlist_k", .u64), ("sparse", .bool), ("sampling", .bool)]
    body := .retU64 irMtpGraphKey1116Expr }

def irMtpShortlistK1116Fn : FnDecl :=
  { name := "mtp_shortlist_k_1116_ir"
    doc := "SSOT #1116: MTP draft head shortlist_k selector (< 128)."
    params := [("adaptive_q6", .bool), ("temp_zero", .bool), ("has_multilingual", .bool), ("base_pos", .u64)]
    body := .retU64 irMtpShortlistK1116Expr }

def irMtpWantSparse1116Fn : FnDecl :=
  { name := "mtp_want_sparse_1116_ir"
    doc := "SSOT #1116: MTP sparse-indexer activation threshold (base_pos + 8 >= 2048)."
    params := [("base_pos", .u64)]
    body := .retBool (.le (.lit 2048) (.satAdd (.var "base_pos") (.lit 8))) }

def irMtpShortlistModeFlag1116Fn : FnDecl :=
  { name := "mtp_shortlist_mode_flag_1116_ir"
    doc := "SSOT #1116: CertHead proxy-logits shortlist mode flag encoding."
    params := [("shortlist_k", .u64)]
    body := .retU64 (.ite (.eq (.var "shortlist_k") (.lit 32)) (.lit 268435456)
      (.ite (.eq (.var "shortlist_k") (.lit 48)) (.lit 1342177280)
        (.ite (.eq (.var "shortlist_k") (.lit 64)) (.lit 805306368)
          (.ite (.eq (.var "shortlist_k") (.lit 100)) (.lit 536870912) (.lit 0))))) }

def irMtpEmitFlag1116Fn : FnDecl :=
  { name := "mtp_emit_flag_1116_ir"
    doc := "SSOT #1116: CertHead sampling emit flag encoding."
    params := [("is_sampling", .bool)]
    body := .retU64 (.ite (.var "is_sampling") (.lit 134217728) (.lit 0)) }

def irMtpWideCache1116Fn : FnDecl :=
  { name := "mtp_wide_cache_1116_ir"
    doc := "SSOT #1116: wide L2 cache (>= 80 MiB) or adaptive_q6 verify dispatch gate."
    params := [("l2_cache_bytes", .u64), ("adaptive_q6", .bool)]
    body := .retBool (.or (.le (.lit 83886080) (.var "l2_cache_bytes")) (.var "adaptive_q6")) }

def irMtpFastB81116Fn : FnDecl :=
  { name := "mtp_fast_b8_1116_ir"
    doc := "SSOT #1116: fast B=8 shared-overlap verify path gate."
    params := [("use_sh_overlap", .bool), ("wide_cache", .bool), ("b", .u64)]
    body := .retBool (.and (.and (.var "use_sh_overlap") (.eq (.var "b") (.lit 8))) (.var "wide_cache")) }

def irMtpEarlyShared1116Fn : FnDecl :=
  { name := "mtp_early_shared_1116_ir"
    doc := "SSOT #1116: early shared-expert overlap gate for b <= 8."
    params := [("sh_overlap_b8", .bool), ("wide_cache", .bool), ("b", .u64)]
    body := .retBool (.and (.and (.var "sh_overlap_b8") (.le (.var "b") (.lit 8))) (.var "wide_cache")) }

def irMtpPaired1116Fn : FnDecl :=
  { name := "mtp_paired_1116_ir"
    doc := "SSOT #1116: paired weight-reuse dispatch gate (guarantees b <= 8, live <= 64)."
    params := [("sh_overlap_b8", .bool), ("fast_b8", .bool), ("adaptive_q6", .bool), ("b", .u64)]
    body := .retBool irMtpPaired1116Expr }

def irMtpDirectMoeMaxB1116Fn : FnDecl :=
  { name := "mtp_direct_moe_max_b_1116_ir"
    doc := "SSOT #1116: direct MoE verify path upper width (8 on wide_cache, else 6)."
    params := [("wide_cache", .bool)]
    body := .retU64 (.ite (.var "wide_cache") (.lit 8) (.lit 6)) }

def irMtpReusePlanLive1116Fn : FnDecl :=
  { name := "mtp_reuse_plan_live_1116_ir"
    doc := "SSOT #1116: q4_reuse_plan live entry count b * top_k (<= 64 when paired)."
    params := [("b", .u64), ("top_k", .u64)]
    body := .retU64 (.satMul (.var "b") (.var "top_k")) }

def irMtpVerifyClampDlen1116Fn : FnDecl :=
  { name := "mtp_verify_clamp_dlen_1116_ir"
    doc := "SSOT #1116: clamp draft count to Q4_VERIFY_MAX_B - 1 (15)."
    params := [("drafts_len", .u64)]
    body := .retU64 (.min (.var "drafts_len") (.lit 15)) }

def irMtpWarmupEligible1116Fn : FnDecl :=
  { name := "mtp_warmup_eligible_1116_ir"
    doc := "SSOT #1116: high-M suffix bucket warmup eligibility (0 spilled, >= 2 GiB free)."
    params := [("spilled_layers", .u64), ("free_vram_bytes", .u64)]
    body := .retBool (.and (.eq (.var "spilled_layers") (.lit 0)) (.le (.lit 2147483648) (.var "free_vram_bytes"))) }

def irMtpWarmupUpper1116Fn : FnDecl :=
  { name := "mtp_warmup_upper_1116_ir"
    doc := "SSOT #1116: high-M suffix warmup upper bucket bound."
    params := [("suffix_max", .u64), ("total_vram_bytes", .u64), ("max_ctx", .u64)]
    body := .retU64 (.letU64 "chunk_cap"
      (.ite (.le (.var "total_vram_bytes") (.lit 19327352832)) (.lit 128) (.lit 256))
      (.min (.min (.min (.satAdd (.var "suffix_max") (.lit 1)) (.var "chunk_cap")) (.var "max_ctx")) (.lit 256))) }

def irMtpPendingNeedsFlush1116Fn : FnDecl :=
  { name := "mtp_pending_needs_flush_1116_ir"
    doc := "SSOT #1116: MTP lazy commit buffer flush trigger (> MTP_COMMIT_CHUNK = 64)."
    params := [("pending_len", .u64), ("toks_len", .u64)]
    body := .retBool (.lt (.lit 64) (.satAdd (.var "pending_len") (.var "toks_len"))) }

def irMtpFeedbackWidth1116Fn : FnDecl :=
  { name := "mtp_feedback_width_1116_ir"
    doc := "SSOT #1116: adaptive Q6 Feedback verify width selection ({4, 7, 8})."
    params := [("cold", .bool), ("hit_lt_35", .bool), ("hit_le_56", .bool)]
    body := .retU64 irMtpFeedbackWidth1116Expr }

def irMtpFeedbackBackoffActive1116Fn : FnDecl :=
  { name := "mtp_feedback_backoff_active_1116_ir"
    doc := "SSOT #1116: adaptive Q6 MTP backoff guard (cold && idle < 7)."
    params := [("cold", .bool), ("idle", .u64)]
    body := .retBool (.and (.var "cold") (.lt (.var "idle") (.lit 7))) }

def irMtpFeedbackNextIdle1116Fn : FnDecl :=
  { name := "mtp_feedback_next_idle_1116_ir"
    doc := "SSOT #1116: adaptive Q6 Feedback idle counter step (0 on call, else idle + 1)."
    params := [("call", .bool), ("idle", .u64)]
    body := .retU64 (.ite (.var "call") (.lit 0) (.satAdd (.var "idle") (.lit 1))) }

def irMtpFeedbackExtraAcc1116Fn : FnDecl :=
  { name := "mtp_feedback_extra_acc_1116_ir"
    doc := "SSOT #1116: extra accepted prefix credit saturating sub max(h1, h2)."
    params := [("hj", .u64), ("h1", .u64), ("h2", .u64)]
    body := .retU64 (.satSub (.var "hj") (.max (.var "h1") (.var "h2"))) }

def irMtpFeedbackCostSampleOk1116Fn : FnDecl :=
  { name := "mtp_feedback_cost_sample_ok_1116_ir"
    doc := "SSOT #1116: Feedback per-row cost update guard (n >= 2)."
    params := [("n", .u64)]
    body := .retBool (.le (.lit 2) (.var "n")) }

def irMtpRouteUniqueLen1116Fn : FnDecl :=
  { name := "mtp_route_unique_len_1116_ir"
    doc := "SSOT #1116: route_unique non-shared token count saturating sub."
    params := [("len", .u64), ("common", .u64)]
    body := .retU64 (.satSub (.var "len") (.var "common")) }

def irMtpSelectTreeClampWidth1116Fn : FnDecl :=
  { name := "mtp_select_tree_clamp_width_1116_ir"
    doc := "SSOT #1116: select_tree width clamp to [1, Q4_VERIFY_MAX_B = 16]."
    params := [("width", .u64)]
    body := .retU64 irMtpSelectTreeClampWidth1116Expr }

def irMtpSelectTreeSkipAlt1116Fn : FnDecl :=
  { name := "mtp_select_tree_skip_alt_1116_ir"
    doc := "SSOT #1116: select_tree route-1 deduplication skip when MTP agrees with primary."
    params := [("h", .u64), ("has_both", .bool), ("same_first", .bool)]
    body := .retBool (.and (.and (.eq (.var "h") (.lit 1)) (.var "has_both")) (.var "same_first")) }

def irMtpSelectTreeCanAddNode1116Fn : FnDecl :=
  { name := "mtp_select_tree_can_add_node_1116_ir"
    doc := "SSOT #1116: select_tree node budget admission guard (nodes_len < width)."
    params := [("nodes_len", .u64), ("width", .u64)]
    body := .retBool (.lt (.var "nodes_len") (.var "width")) }

def irMtpSelectTreeUseMinCutoff1116Fn : FnDecl :=
  { name := "mtp_select_tree_use_min_cutoff_1116_ir"
    doc := "SSOT #1116: select_tree root-primary cutoff cap selector (h == 0 && j == 0)."
    params := [("h", .u64), ("j", .u64)]
    body := .retBool (.and (.eq (.var "h") (.lit 0)) (.eq (.var "j") (.lit 0))) }

def irMtpSuffixFillThreshold1116Fn : FnDecl :=
  { name := "mtp_suffix_fill_threshold_1116_ir"
    doc := "SSOT #1116: SuffixDrafter bypass threshold min(cap, 8)."
    params := [("cap", .u64)]
    body := .retU64 (.ite (.lt (.var "cap") (.lit 8)) (.var "cap") (.lit 8)) }

def irMtpPosGeDf2Window1116Fn : FnDecl :=
  { name := "mtp_pos_ge_df2_window_1116_ir"
    doc := "SSOT #1116: DFlash2 window boundary check (pos >= 2048)."
    params := [("pos", .u64)]
    body := .retBool (.le (.lit 2048) (.var "pos")) }

def irMtpBatchSuffixArgsValid1116Fn : FnDecl :=
  { name := "mtp_batch_suffix_args_valid_1116_ir"
    doc := "SSOT #1116: try_batch_suffix_drafts argument shape validation."
    params := [("k", .u64), ("h_len", .u64), ("cur_len", .u64), ("pos_len", .u64)]
    body := .retBool (.and (.and (.and (.lt (.lit 0) (.var "k")) (.lt (.lit 0) (.var "h_len")))
      (.eq (.var "h_len") (.var "cur_len"))) (.eq (.var "h_len") (.var "pos_len"))) }

def irMtpBatchSuffixLongThresh1116Fn : FnDecl :=
  { name := "mtp_batch_suffix_long_thresh_1116_ir"
    doc := "SSOT #1116: long-context suffix consensus threshold min(4, k)."
    params := [("k", .u64)]
    body := .retU64 (.min (.lit 4) (.var "k")) }

def irMtpAdaptiveBurstArgsValid1116Fn : FnDecl :=
  { name := "mtp_adaptive_burst_args_valid_1116_ir"
    doc := "SSOT #1116: copy_adaptive_burst_841_with_anchor preconditions."
    params := [("min_match", .u64), ("max_burst_k", .u64), ("n", .u64)]
    body := .retBool (.and (.and (.le (.lit 2) (.var "min_match")) (.lt (.lit 0) (.var "max_burst_k")))
      (.lt (.var "min_match") (.var "n"))) }

def irMtpAdaptiveBurstAllowFull1116Fn : FnDecl :=
  { name := "mtp_adaptive_burst_allow_full_1116_ir"
    doc := "SSOT #1116: >32K full-history suffix anchor scan eligibility."
    params := [("enabled", .bool), ("hist_len", .u64)]
    body := .retBool (.and (.var "enabled") (.le (.lit 32768) (.var "hist_len"))) }

def irMtpBatchOverlayArgsValid1116Fn : FnDecl :=
  { name := "mtp_batch_overlay_args_valid_1116_ir"
    doc := "SSOT #1116: try_batch_suffix_overlay_912 argument shape validation."
    params := [("k", .u64), ("c", .u64), ("max_c", .u64), ("cur_len", .u64), ("slots_len", .u64)]
    body := .retBool (.and (.and (.and (.and (.lt (.lit 0) (.var "k")) (.lt (.lit 0) (.var "c")))
      (.le (.var "c") (.var "max_c"))) (.eq (.var "c") (.var "cur_len")))
      (.eq (.var "c") (.var "slots_len"))) }

def irMtpGuidedRowKind1116Fn : FnDecl :=
  { name := "mtp_guided_row_kind_1116_ir"
    doc := "SSOT #1116: build_guided_row_masks_958 3-way row classifier (0=forced, 1=bonus, 2=unforced)."
    params := [("j", .u64), ("d_len", .u64), ("is_forced", .bool)]
    body := .retU64 irMtpGuidedRowKind1116Expr }

def irMtpCanOverlapGuidedVerify1116Fn : FnDecl :=
  { name := "mtp_can_overlap_guided_verify_1116_ir"
    doc := "SSOT #1116: can_overlap_guided_verify_958 4-conjunction gate."
    params := [("use_graph", .bool), ("use_body_graph", .bool), ("had_prefix", .bool), ("overlap_enabled", .bool)]
    body := .retBool (.and (.and (.and (.var "use_graph") (.var "use_body_graph")) (.var "had_prefix")) (.var "overlap_enabled")) }

def irMtpGuidedUsesCertHead1116Fn : FnDecl :=
  { name := "mtp_guided_uses_cert_head_1116_ir"
    doc := "SSOT #1116: guided_verify_uses_cert_head_953 SSOT decision."
    params := [("non_forced", .u64), ("cert_round", .bool), ("has_cert", .bool), ("is_bf16", .bool)]
    body := .retBool (.or (.eq (.var "non_forced") (.lit 0))
      (.and (.and (.and (.le (.var "non_forced") (.lit 3)) (.not (.var "cert_round"))) (.var "has_cert")) (.var "is_bf16"))) }

def irMtpFewAllowedHeaderOk1116Fn : FnDecl :=
  { name := "mtp_few_allowed_header_ok_1116_ir"
    doc := "SSOT #1116: build_guided_few_allowed_plan_969 header validation (b <= 8, 2 <= max_per_row <= 64)."
    params := [("b", .u64), ("max_per_row", .u64)]
    body := .retBool (.and (.and (.and (.lt (.lit 0) (.var "b")) (.le (.var "b") (.lit 8)))
      (.le (.lit 2) (.var "max_per_row"))) (.le (.var "max_per_row") (.lit 64))) }

def irMtpFewAllowedOverflow1116Fn : FnDecl :=
  { name := "mtp_few_allowed_overflow_1116_ir"
    doc := "SSOT #1116: Q4FewAllowedPlan969 per-row/512-slot overflow guard."
    params := [("count", .u64), ("max_per_row", .u64), ("cursor", .u64)]
    body := .retBool (.or (.lt (.var "max_per_row") (.var "count")) (.le (.lit 512) (.var "cursor"))) }

def irMtpIdenticalWindowWidthOk1116Fn : FnDecl :=
  { name := "mtp_identical_window_width_ok_1116_ir"
    doc := "SSOT #1116: match_guided_identical_window_mask_1019 mode-width classifier."
    params := [("mode", .u64), ("b", .u64)]
    body := .retBool (.ite (.eq (.var "mode") (.lit 1))
      (.and (.le (.lit 2) (.var "b")) (.le (.var "b") (.lit 3)))
      (.ite (.eq (.var "mode") (.lit 2))
        (.and (.le (.lit 4) (.var "b")) (.le (.var "b") (.lit 8)))
        (.ite (.eq (.var "mode") (.lit 3))
          (.and (.le (.lit 2) (.var "b")) (.le (.var "b") (.lit 8)))
          (.lit false)))) }

def irMtpJsonCompactEligible1116Fn : FnDecl :=
  { name := "mtp_json_compact_eligible_1116_ir"
    doc := "SSOT #1116: adjust_json_draft compact-boundary minimum length guard."
    params := [("draft_len", .u64), ("raw_len", .u64)]
    body := .retBool (.and (.le (.lit 5) (.var "draft_len")) (.le (.var "draft_len") (.var "raw_len"))) }

-- ============================================================================
-- 6. Theorem 5: Universal LowRustIR Equivalence
-- ============================================================================

/-- Theorem 5 (`#1116` Universal `LowRustIR` Equivalence): All core emitted `LowRustIR`
    expressions match their pure Lean 4 specifications identically across all `Nat`/`Bool` inputs. -/
theorem ir_qwen4_mtp_ssot_1116_exact
    (forbidMasked shortlistK basePos b width j dLen : Nat)
    (sparse sampling adaptiveQ6 tempZero hasMultilingual shOverlapB8 fastB8 cold hitLt35 hitLe56 isForced : Bool) :
    let env : Env :=
      { u64Val := fun s =>
          match s with
          | "forbid_masked" => forbidMasked | "shortlist_k" => shortlistK
          | "base_pos" => basePos | "b" => b | "width" => width
          | "j" => j | "d_len" => dLen | _ => 0
        boolVal := fun s =>
          match s with
          | "sparse" => sparse | "sampling" => sampling
          | "adaptive_q6" => adaptiveQ6 | "temp_zero" => tempZero
          | "has_multilingual" => hasMultilingual
          | "sh_overlap_b8" => shOverlapB8 | "fast_b8" => fastB8
          | "cold" => cold | "hit_lt_35" => hitLt35 | "hit_le_56" => hitLe56
          | "is_forced" => isForced | _ => false }
    evalU64 env irMtpGraphKey1116Expr = mtpGraphKey1116Spec forbidMasked shortlistK sparse sampling ∧
    evalU64 env irMtpShortlistK1116Expr = mtpShortlistK1116Spec adaptiveQ6 tempZero hasMultilingual basePos ∧
    evalBool env irMtpPaired1116Expr = mtpPaired1116Spec shOverlapB8 fastB8 adaptiveQ6 b ∧
    evalU64 env irMtpFeedbackWidth1116Expr = mtpFeedbackWidth1116Spec cold hitLt35 hitLe56 ∧
    evalU64 env irMtpSelectTreeClampWidth1116Expr = mtpSelectTreeClampWidth1116Spec width ∧
    evalU64 env irMtpGuidedRowKind1116Expr = mtpGuidedRowKind1116Spec j dLen isForced := by
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have h1 : Nat.min u64MaxNat 1 = 1 := by decide
  have h2 : Nat.min u64MaxNat 2 = 2 := by decide
  have h4 : Nat.min u64MaxNat 4 = 4 := by decide
  have h7 : Nat.min u64MaxNat 7 = 7 := by decide
  have h8 : Nat.min u64MaxNat 8 = 8 := by decide
  have h16 : Nat.min u64MaxNat 16 = 16 := by decide
  have h32 : Nat.min u64MaxNat 32 = 32 := by decide
  have h64 : Nat.min u64MaxNat 64 = 64 := by decide
  have h128 : Nat.min u64MaxNat 128 = 128 := by decide
  have h512 : Nat.min u64MaxNat 512 = 512 := by decide
  have hShift : Nat.min u64MaxNat 1048576 = 1048576 := by decide
  have hSamp : Nat.min u64MaxNat 134217728 = 134217728 := by decide
  have hSparse : Nat.min u64MaxNat 1073741824 = 1073741824 := by decide
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · unfold irMtpGraphKey1116Expr mtpGraphKey1116Spec
    cases sparse <;> cases sampling <;>
      simp only [evalU64, evalBool, h0, h128, hShift, hSamp, hSparse, Bool.false_eq_true, ↓reduceIte, beq_iff_eq] <;>
      simp
  · unfold irMtpShortlistK1116Expr mtpShortlistK1116Spec
    simp only [evalU64, evalBool, h0, h32, h64, h512]
  · unfold irMtpPaired1116Expr mtpPaired1116Spec
    simp only [evalBool, evalU64, h2, h7]
  · unfold irMtpFeedbackWidth1116Expr mtpFeedbackWidth1116Spec
    simp only [evalU64, evalBool, h4, h7, h8]
  · unfold irMtpSelectTreeClampWidth1116Expr mtpSelectTreeClampWidth1116Spec
    simp only [evalU64, h1, h16]
  · unfold irMtpGuidedRowKind1116Expr mtpGuidedRowKind1116Spec
    simp only [evalU64, evalBool, h0, h1, h2]

def qwen4MtpSsot1116Fns : List FnDecl :=
  [ irMtpGraphKey1116Fn
  , irMtpShortlistK1116Fn
  , irMtpWantSparse1116Fn
  , irMtpShortlistModeFlag1116Fn
  , irMtpEmitFlag1116Fn
  , irMtpWideCache1116Fn
  , irMtpFastB81116Fn
  , irMtpEarlyShared1116Fn
  , irMtpPaired1116Fn
  , irMtpDirectMoeMaxB1116Fn
  , irMtpReusePlanLive1116Fn
  , irMtpVerifyClampDlen1116Fn
  , irMtpWarmupEligible1116Fn
  , irMtpWarmupUpper1116Fn
  , irMtpPendingNeedsFlush1116Fn
  , irMtpFeedbackWidth1116Fn
  , irMtpFeedbackBackoffActive1116Fn
  , irMtpFeedbackNextIdle1116Fn
  , irMtpFeedbackExtraAcc1116Fn
  , irMtpFeedbackCostSampleOk1116Fn
  , irMtpRouteUniqueLen1116Fn
  , irMtpSelectTreeClampWidth1116Fn
  , irMtpSelectTreeSkipAlt1116Fn
  , irMtpSelectTreeCanAddNode1116Fn
  , irMtpSelectTreeUseMinCutoff1116Fn
  , irMtpSuffixFillThreshold1116Fn
  , irMtpPosGeDf2Window1116Fn
  , irMtpBatchSuffixArgsValid1116Fn
  , irMtpBatchSuffixLongThresh1116Fn
  , irMtpAdaptiveBurstArgsValid1116Fn
  , irMtpAdaptiveBurstAllowFull1116Fn
  , irMtpBatchOverlayArgsValid1116Fn
  , irMtpGuidedRowKind1116Fn
  , irMtpCanOverlapGuidedVerify1116Fn
  , irMtpGuidedUsesCertHead1116Fn
  , irMtpFewAllowedHeaderOk1116Fn
  , irMtpFewAllowedOverflow1116Fn
  , irMtpIdenticalWindowWidthOk1116Fn
  , irMtpJsonCompactEligible1116Fn
  ]

end LeanSonic.Proofs.Qwen4MtpSsot1116
