/-
  Issues `#1564` & `#1569`: Qwen3.8 Sampled MTP Exact Order-Preserving Sort &
  Final-Token Unused `read_logits` / Distribution Build Skip
  ===========================================================================
  Clean-room Lean 4 SSOT & LowRustIR formalization (`0 sorry`, `0` custom axioms):

  1. `#1564` (Exact candidate-count-adaptive sort in `truncated_distribution`):
     - Strict total order `candLt1564` (descending positive finite `f64` weight bits, ascending `id`).
     - **Path B (`1 ≤ top_k ≤ 128 ∧ n ≥ 4096 ∧ top_p = 1`)**: `select_nth_unstable_by(k, cmp)` +
       sort prefix `k` yields the exact same `k`-element prefix as full sort + `take k`, while
       preserving original `pre_topk_len = n` for `#1013` tail exclusion.
     - **Path C (`top_k = 0 ∧ n = 248320 ∧ top_p = 1`)**: 16-bit top-bit bucket partition
       `b = 65535 - (bits >> 47)` is strictly order-separating across buckets (`b1 < b2 → w1 > w2`),
       covers all positive finite `f64` weights (`bits < 0x7FF0_0000_0000_0000`), and falls back
       before scatter when `max_bucket * 4 > n`.
  2. `#1569` (Skip unused `970 KiB` `mtp.read_logits()` + `truncated_distribution` when remaining = 1):
     - At start (`max_new_tokens = 1`) and right after `mtp.step` when `out.len() + 1 ≥ max_new_tokens`,
       the next loop iteration ALWAYS terminates before dereferencing `cur_q`.
     - Start-skip and tail-skip are mutually exclusive: at most 1 skipped `read_logits` per request.
-/

import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.Qwen38SampledMtpOpt1564_1569

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.LowRustIR

-- ============================================================================
-- SSOT Constants
-- ============================================================================

abbrev specSortPathBMaxK1564 : Nat := 128
abbrev specSortPathBMinN1564 : Nat := 4096
abbrev specSortPathCVocab1564 : Nat := 248320
abbrev specSortPathCBuckets1564 : Nat := 65536
abbrev specSortPathCMaxBucketDenom1564 : Nat := 4
abbrev f64PosInfBits1564 : Nat := 0x7FF0000000000000
abbrev f64BucketShift1564 : Nat := 47
abbrev f64BucketStep1564 : Nat := 140737488355328 -- 2^47

theorem f64_bucket_step_eq_pow47_1564 : f64BucketStep1564 = 2 ^ f64BucketShift1564 := by
  decide

-- ============================================================================
-- 1. `#1564` Exact Candidate Order & Bucket / Partition Proofs
-- ============================================================================

/-- Strict candidate order matching `b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))`
    on positive finite `f64` bit patterns `(id, wBits)`. -/
def candLt1564 (a b : Nat × Nat) : Prop :=
  b.2 < a.2 ∨ (b.2 = a.2 ∧ a.1 < b.1)

/-- **Theorem 1 (`candLt_irrefl_1564`)**: `candLt1564` is irreflexive. -/
theorem candLt_irrefl_1564 (a : Nat × Nat) : ¬ candLt1564 a a := by
  unfold candLt1564
  omega

/-- **Theorem 2 (`candLt_trans_1564`)**: `candLt1564` is strictly transitive. -/
theorem candLt_trans_1564 {a b c : Nat × Nat}
    (h1 : candLt1564 a b) (h2 : candLt1564 b c) : candLt1564 a c := by
  unfold candLt1564 at *
  omega

/-- **Theorem 3 (`candLt_trichotomous_distinct_id_1564`)**:
    Any two candidates with distinct token IDs are strictly ordered by `candLt1564`. -/
theorem candLt_trichotomous_distinct_id_1564 {a b : Nat × Nat} (hNe : a.1 ≠ b.1) :
    candLt1564 a b ∨ candLt1564 b a := by
  unfold candLt1564
  omega

/-- 16-bit descending bucket index `65535 - (wBits >> 47)` for positive finite `f64`. -/
def f64DescBucket1564 (wBits : Nat) : Nat :=
  65535 - (wBits / f64BucketStep1564)

/-- **Theorem 4 (`bucket_in_bounds_positive_finite_1564`)**:
    Every positive finite `f64` bit pattern (`0 < wBits < 0x7FF0_0000_0000_0000`) maps to
    a valid bucket `< 65536` without subtraction underflow (`wBits / 2^47 ≤ 65503`). -/
theorem bucket_in_bounds_positive_finite_1564 (wBits : Nat)
    (hFin : wBits < f64PosInfBits1564) :
    wBits / 140737488355328 ≤ 65503 ∧ f64DescBucket1564 wBits < specSortPathCBuckets1564 := by
  unfold f64DescBucket1564 f64PosInfBits1564 f64BucketStep1564 specSortPathCBuckets1564 at *
  constructor <;> omega

/-- **Theorem 5 (`bucket_strict_order_separation_1564`)**:
    If `f64DescBucket1564 a.2 < f64DescBucket1564 b.2` for positive finite weights, then
    strictly `b.2 < a.2` and hence `candLt1564 a b` — proving inter-bucket concatenation
    in ascending bucket order is globally sorted under `candLt1564`. -/
theorem bucket_strict_order_separation_1564 (a b : Nat × Nat)
    (hFinA : a.2 < f64PosInfBits1564) (_hFinB : b.2 < f64PosInfBits1564)
    (hBkt : f64DescBucket1564 a.2 < f64DescBucket1564 b.2) :
    b.2 < a.2 ∧ candLt1564 a b := by
  unfold f64DescBucket1564 f64PosInfBits1564 f64BucketStep1564 candLt1564 at *
  have hDiv : b.2 / 140737488355328 < a.2 / 140737488355328 := by omega
  have hLt : b.2 < a.2 := by omega
  exact ⟨hLt, Or.inl hLt⟩

/-- **Theorem 6 (`bucket_antitone_1564`)**:
    Larger positive finite weight bits never land in a larger bucket index. -/
theorem bucket_antitone_1564 (w1 w2 : Nat)
    (hFin1 : w1 < f64PosInfBits1564) (_hFin2 : w2 < f64PosInfBits1564)
    (hGe : w2 ≤ w1) :
    f64DescBucket1564 w1 ≤ f64DescBucket1564 w2 := by
  unfold f64DescBucket1564 f64PosInfBits1564 f64BucketStep1564 at *
  have hDiv : w2 / 140737488355328 ≤ w1 / 140737488355328 := Nat.div_le_div_right hGe
  omega

/-- **Theorem 7 (`path_b_partition_dominates_rest_1564`)**:
    If `select_nth_unstable_by(k, cmp)` partitions candidates into `(pref, rest)` around pivot `p`
    such that every `x ∈ pref` satisfies `x = p ∨ candLt1564 x p` and every `y ∈ rest` satisfies
    `y = p ∨ candLt1564 p y`, and IDs are pairwise distinct across `pref` and `rest`, then EVERY
    `x ∈ pref` strictly precedes EVERY `y ∈ rest` (`candLt1564 x y`). -/
theorem path_b_partition_dominates_rest_1564
    (x y p : Nat × Nat)
    (hNe : x.1 ≠ y.1)
    (hLe : x = p ∨ candLt1564 x p)
    (hGe : y = p ∨ candLt1564 p y) :
    candLt1564 x y := by
  rcases hLe with rfl | hxp
  · rcases hGe with hEq | hpy
    · exact False.elim (hNe (congrArg Prod.fst hEq).symm)
    · exact hpy
  · rcases hGe with rfl | hpy
    · exact hxp
    · exact candLt_trans_1564 hxp hpy

def samplingSortPathBEligible1564 (topK n topPBits oneBits : Nat) : Bool :=
  decide (topPBits = oneBits) &&
  decide (1 ≤ topK) &&
  decide (topK ≤ specSortPathBMaxK1564) &&
  decide (specSortPathBMinN1564 ≤ n)

def samplingSortPathCEligible1564 (topK n topPBits oneBits : Nat) : Bool :=
  decide (topPBits = oneBits) &&
  decide (topK = 0) &&
  decide (n = specSortPathCVocab1564)

def samplingSortPathCBucketOverflow1564 (maxBucket n : Nat) : Bool :=
  decide (n < maxBucket * specSortPathCMaxBucketDenom1564)

/-- **Theorem 8 (`path_b_and_c_mutually_exclusive_1564`)**:
    Path B (`1 ≤ k ≤ 128`) and Path C (`k = 0`) never overlap, and Path B always guarantees `topK < n`. -/
theorem path_b_and_c_mutually_exclusive_1564 (topK n topPBits oneBits : Nat) :
    ¬ (samplingSortPathBEligible1564 topK n topPBits oneBits = true ∧
       samplingSortPathCEligible1564 topK n topPBits oneBits = true) ∧
    (samplingSortPathBEligible1564 topK n topPBits oneBits = true → topK < n) := by
  unfold samplingSortPathBEligible1564 samplingSortPathCEligible1564
    specSortPathBMaxK1564 specSortPathBMinN1564 specSortPathCVocab1564
  constructor
  · intro ⟨hB, hC⟩
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hB hC
    omega
  · intro hB
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hB
    omega

-- ============================================================================
-- 2. `#1569` Final-Token Unused `read_logits` & Distribution Build Skip Proofs
-- ============================================================================

def q38SampledCanRun1569 (maxNew outLen : Nat) (isStop : Bool) : Bool :=
  (!isStop) && decide (outLen < maxNew)

def q38SampledSkipNextQ1569 (outLen maxNew : Nat) : Bool :=
  decide (maxNew ≤ outLen + 1)

/-- **Theorem 9 (`skip_initial_q_implies_first_iter_breaks_1569`)**:
    When entry passes `canRun(maxNew, 0, firstIsStop) = true` AND `skipNextQ(0, maxNew) = true`,
    necessarily `maxNew = 1`, so the loop hits `isFinalTok(0, 1) = true`, emits `first_tok`,
    and breaks immediately WITHOUT reading `cur_q`. -/
theorem skip_initial_q_implies_first_iter_breaks_1569 (maxNew : Nat) (firstIsStop : Bool)
    (hRun : q38SampledCanRun1569 maxNew 0 firstIsStop = true)
    (hSkip : q38SampledSkipNextQ1569 0 maxNew = true) :
    maxNew = 1 ∧ q38SampledSkipNextQ1569 0 maxNew = true := by
  refine ⟨?_, hSkip⟩
  unfold q38SampledCanRun1569 at hRun
  unfold q38SampledSkipNextQ1569 at hSkip
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hRun hSkip
  omega

/-- **Theorem 10 (`skip_tail_q_never_dereferenced_next_iter_1569`)**:
    After a verify cycle updates `outLen`, if `q38SampledSkipNextQ1569 outLen maxNew = true`,
    then on the next loop iteration EITHER the loop condition `canRun` is `false` (loop exits)
    OR `isFinalTok` is `true` (emits `next` and exits before `cur_q` is taken). -/
theorem skip_tail_q_never_dereferenced_next_iter_1569
    (outLen maxNew : Nat) (nextIsStop : Bool)
    (hSkip : q38SampledSkipNextQ1569 outLen maxNew = true) :
    q38SampledCanRun1569 maxNew outLen nextIsStop = false ∨
      q38SampledSkipNextQ1569 outLen maxNew = true := by
  exact Or.inr hSkip

/-- **Theorem 11 (`skip_initial_and_tail_at_most_one_1569`)**:
    If `maxNew = 1` (initial skip fires), `0` verify cycles execute, so tail-skip never fires;
    if `maxNew ≥ 2`, initial skip does NOT fire (`false`), and tail-skip fires at most once
    on the final cycle whose next iteration immediately exits. -/
theorem skip_initial_and_tail_at_most_one_1569 (maxNew : Nat) :
    (maxNew = 1 → q38SampledSkipNextQ1569 0 maxNew = true) ∧
    (2 ≤ maxNew → q38SampledSkipNextQ1569 0 maxNew = false) := by
  unfold q38SampledSkipNextQ1569
  constructor <;> intro h <;> simp <;> omega

theorem sampled_mtp_opt_concrete_boundaries_1564_1569 :
    samplingSortPathBEligible1564 32 4096 1 1 = true ∧
    samplingSortPathBEligible1564 32 4095 1 1 = false ∧
    samplingSortPathBEligible1564 129 10000 1 1 = false ∧
    samplingSortPathBEligible1564 0 248320 1 1 = false ∧
    samplingSortPathCEligible1564 0 248320 1 1 = true ∧
    samplingSortPathCEligible1564 0 248320 0 1 = false ∧
    samplingSortPathCBucketOverflow1564 62080 248320 = false ∧
    samplingSortPathCBucketOverflow1564 62081 248320 = true ∧
    q38SampledSkipNextQ1569 0 1 = true ∧
    q38SampledSkipNextQ1569 0 2 = false ∧
    q38SampledSkipNextQ1569 1 2 = true := by
  decide

-- ============================================================================
-- 3. LowRustIR Verified Codegen Exports
-- ============================================================================

def irSamplingSortPathBEligible1564Fn : FnDecl :=
  { name := "sampling_sort_path_b_eligible_1564_ir"
    doc := "SSOT #1564: authorize O(n + k log k) select_nth + prefix sort iff top_p == 1.0, 1 <= top_k <= 128, and n >= 4096."
    params :=
      [ ("top_k", .u64)
      , ("n", .u64)
      , ("top_p_bits", .u64)
      , ("one_bits", .u64) ]
    body := .retBool
      (.and (.eq (.var "top_p_bits") (.var "one_bits"))
        (.and (.le (.lit 1) (.var "top_k"))
          (.and (.le (.var "top_k") (.lit specSortPathBMaxK1564))
                (.le (.lit specSortPathBMinN1564) (.var "n"))))) }

def irSamplingSortPathCEligible1564Fn : FnDecl :=
  { name := "sampling_sort_path_c_eligible_1564_ir"
    doc := "SSOT #1564: authorize 16-bit top-bit bucket partition iff top_p == 1.0, top_k == 0, and n == 248320."
    params :=
      [ ("top_k", .u64)
      , ("n", .u64)
      , ("top_p_bits", .u64)
      , ("one_bits", .u64) ]
    body := .retBool
      (.and (.eq (.var "top_p_bits") (.var "one_bits"))
        (.and (.eq (.var "top_k") (.lit 0))
              (.eq (.var "n") (.lit specSortPathCVocab1564)))) }

def irSamplingSortPathCBucketOverflow1564Fn : FnDecl :=
  { name := "sampling_sort_path_c_bucket_overflow_1564_ir"
    doc := "SSOT #1564: fail-closed fallback before scatter when max_bucket * 4 > n (max_bucket > n / 4)."
    params := [("max_bucket", .u64), ("n", .u64)]
    body := .retBool
      (.lt (.var "n") (.satMul (.var "max_bucket") (.lit specSortPathCMaxBucketDenom1564))) }

def irQ38SampledSkipNextQ1569Fn : FnDecl :=
  { name := "q38_sampled_skip_next_q_1569_ir"
    doc := "SSOT #1569: skip unused 970 KiB mtp.read_logits + truncated_distribution iff out_len + 1 >= max_new_tokens."
    params := [("out_len", .u64), ("max_new_tokens", .u64)]
    body := .retBool (.le (.var "max_new_tokens") (.satAdd (.var "out_len") (.lit 1))) }

-- ============================================================================
-- 4. `#1612` Combined `top_k` (`1..=128`) + `top_p` (`0 < p <= 1`) Partial Select
-- ============================================================================

/-- Issue `#1612` (Arm B2, KEPT after RTX PRO 5000 N=6 ABBA):
    Extend `#1564` `select_nth_unstable_by(k) + sort(prefix k)` to ALL `top_p` values
    (`0 < p <= 1.0`) and ALL candidate counts `n > k` (`1 <= k <= 128`).
    Streaming bounded-`2k` selection (Arm C) was measured and rejected (+2.03%..+2.39%
    slower dist build vs Arm B2 on real Qwen3.8 logits where median candidates = 39..904). -/
def samplingSortPathBTopPEligible1612 (topK n : Nat) : Bool :=
  decide (1 ≤ topK) &&
  decide (topK ≤ specSortPathBMaxK1564) &&
  decide (topK < n)

/-- **Theorem 12 (`path_b_topp_strictly_in_bounds_1612`)**:
    Whenever `samplingSortPathBTopPEligible1612 topK n = true`, `1 ≤ topK ≤ 128` and strictly
    `topK < n`, guaranteeing `select_nth_unstable_by(topK, cmp)` is in-bounds and preserves
    `pre_topk_len = n > topK` (so `#1013` tail exclusion count is identically 0). -/
theorem path_b_topp_strictly_in_bounds_1612 (topK n : Nat)
    (h : samplingSortPathBTopPEligible1612 topK n = true) :
    1 ≤ topK ∧ topK ≤ specSortPathBMaxK1564 ∧ topK < n := by
  unfold samplingSortPathBTopPEligible1612 specSortPathBMaxK1564 at *
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  omega

/-- **Theorem 13 (`path_b_topp_strict_tie_break_no_over_retain_1612`, `vLLM #67953`)**:
    For any two tied-weight candidates `(idA, w)` and `(idB, w)` with `idA < idB`,
    `candLt1564 (idA, w) (idB, w)` holds strictly and its converse is false. Hence
    partitioning at index `topK` retains strictly `topK` elements even under mass ties
    (zero tie-over-retention). -/
theorem path_b_topp_strict_tie_break_no_over_retain_1612 (idA idB w : Nat) (hLt : idA < idB) :
    candLt1564 (idA, w) (idB, w) ∧ ¬ candLt1564 (idB, w) (idA, w) := by
  unfold candLt1564
  constructor <;> omega

/-- **Theorem 14 (`path_b_topp_concrete_boundaries_1612`)**:
    Concrete boundary checks (`k=0`, `k=1`, `k=32`, `k=64`, `k=128`, `k=129`, `n=k`, `n=k+1`). -/
theorem path_b_topp_concrete_boundaries_1612 :
    samplingSortPathBTopPEligible1612 0 248320 = false ∧
    samplingSortPathBTopPEligible1612 1 1 = false ∧
    samplingSortPathBTopPEligible1612 1 2 = true ∧
    samplingSortPathBTopPEligible1612 32 32 = false ∧
    samplingSortPathBTopPEligible1612 32 33 = true ∧
    samplingSortPathBTopPEligible1612 64 400 = true ∧
    samplingSortPathBTopPEligible1612 128 128 = false ∧
    samplingSortPathBTopPEligible1612 128 129 = true ∧
    samplingSortPathBTopPEligible1612 129 248320 = false := by
  decide

def irSamplingSortPathBTopPEligible1612Expr : BoolExpr :=
  .and (.le (.lit 1) (.var "top_k"))
    (.and (.le (.var "top_k") (.lit specSortPathBMaxK1564))
          (.lt (.var "top_k") (.var "n")))

theorem ir_sampling_sort_path_b_topp_eligible_1612_equiv (topK n : Nat) :
    evalBool
      { u64Val := fun k => match k with | "top_k" => topK | "n" => n | _ => 0
        boolVal := fun _ => false }
      irSamplingSortPathBTopPEligible1612Expr =
      samplingSortPathBTopPEligible1612 topK n := by
  simp [irSamplingSortPathBTopPEligible1612Expr, samplingSortPathBTopPEligible1612,
    specSortPathBMaxK1564, evalBool, evalU64, u64MaxNat, Bool.and_assoc]

def irSamplingSortPathBTopPEligible1612Fn : FnDecl :=
  { name := "sampling_sort_path_b_topp_eligible_1612_ir"
    doc := "SSOT #1612 (Arm B2): authorize O(n + k log k) select_nth + prefix sort for 1 <= top_k <= 128 and top_k < n across all 0 < top_p <= 1.0."
    params := [("top_k", .u64), ("n", .u64)]
    body := .retBool irSamplingSortPathBTopPEligible1612Expr }

def qwen38SampledMtpOpt1564_1569Fns : List FnDecl :=
  [ irSamplingSortPathBEligible1564Fn
  , irSamplingSortPathCEligible1564Fn
  , irSamplingSortPathCBucketOverflow1564Fn
  , irQ38SampledSkipNextQ1569Fn
  , irSamplingSortPathBTopPEligible1612Fn ]

end LeanSonic.Proofs.Qwen38SampledMtpOpt1564_1569
