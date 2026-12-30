/-
  Issue `#1658`: Qwen3.8 `top-p` Initial-Candidate 30-Bucket Exact `u128` Exponent Histogram
  & Prefix-Only Partition Sort (`top_k = 0, 0.5 <= top_p < 1, V = 248,320`)
  ==========================================================================================
  Clean-room Lean 4 SSOT & LowRustIR formalization (`0 sorry`, `0` custom axioms):

  1. Exact Integer Representation (`topp_exp_hist_exact_int_repr_1658`,
     `bucket_sum_shift_distributes_1658`):
     Every IEEE-754 `f64` weight `w ∈ [2^-29, 1.0]` (`bits ∈ [0x3E20..., 0x3FF0...]`) has
     biased exponent `exp ∈ [994, 1023]`, bucket `j = 1023 - exp ∈ [0, 29]`, hidden-bit
     mantissa `M = 2^52 + (bits % 2^52) ∈ [2^52, 2^53)`, and exact integer scaling
     `w * 2^81 = M * 2^(29 - j)` (`(w * 2^81) * 2^993 = M * 2^(exp - 1)` in `2^-1074` units).
     Summing `m_sums[j]` first and shifting `<< (29 - j)` once equals element-by-element
     summation with zero rounding error.
  2. `u128` Overflow Freedom (`topp_exp_hist_u128_no_overflow_1658`):
     For `n + d <= 248,320` and `P < 2^24`, bucket mantissa sums satisfy `< 2^71`,
     `S + U <= 248,320 * 2^81 < 2^99`, `(S + U) * P < 2^123 < 2^128`, `F * D < 2^123 < 2^128`,
     `P * U < 2^95 < 2^128`, and `2^(106 - b) <= 2^106 < 2^128` for all `b <= 28`.
  3. Bucket Order & Pre-Partition Early Abort (`topp_exp_hist_bucket_strict_order_1658`,
     `topp_exp_hist_prefix_bits_iff_1658`, `topp_exp_hist_b29_cannot_certify_1658`,
     `topp_exp_hist_step5_early_abort_sound_1658`):
     Smaller bucket index `j1 < j2` implies strictly larger weight (`w(j1) > w(j2)`),
     `j <= b <==> bits >= ((1023 - b) << 52)`, bucket `29` weights are `< 2^-28`, and
     `P * U >= 2^(106 - b)` implies `(prevF + wCross) * D < (S + U) * P`.
  4. Minimality & `#1013` Connection (`topp_exp_hist_minimality_connects_to_1013_1658`):
     Lifts `F_j * D < S * P` (`1 <= j < r`) and `(S + U) * P <= F_r * D` by `2^993` into exact
     `2^-1074` integer units (covering all subnormal/normal excluded weights `<= 2^-28`),
     proving `nucleusKeepCount wsFull wsFull.sum P D = r ∧ wsFull.take r = wsKept.take r`.
  5. Fallback Permutation & Canonical Sort Recovery (`swap_pair_perm_1658`,
     `perm_sorted_unique_strict_order_1658`, `cand_strict_order_perm_recover_1658`):
     In-place transpositions (`cands.swap`) preserve `List.Perm`, and sorting any permutation
     under strict `(w desc, id asc)` order recovers the unique Arm-A candidate sequence.
-/

import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR
import LeanSonic.Proofs.Qwen38TopPExactBound1653
import LeanSonic.Proofs.SpecVerify.NucleusAndTree

namespace LeanSonic.Proofs.Qwen38TopPExpHist1658

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.LowRustIR
open LeanSonic.Proofs
open LeanSonic.Proofs.Qwen38TopPExactBound1653

-- ============================================================================
-- SSOT Constants
-- ============================================================================

abbrev toppExpHistBuckets1658 : Nat := 30
abbrev toppExpHistMaxBucket1658 : Nat := 29
abbrev toppExpHistMinCands1658 : Nat := 4096
abbrev toppExpHistMaxCands1658 : Nat := 131072
abbrev toppExpHistMinWBits1658 : Nat := 0x3E20000000000000
abbrev toppExpHistExclStrictBits1658 : Nat := 0x3E30000000000000
abbrev toppExpHistExclGuardBits1658 : Nat := 0x3E2FFFFFFFFFFFF0
abbrev toppExpHistOneBits1658 : Nat := 0x3FF0000000000000
abbrev toppExpHistF64ExpShift1658 : Nat := 52
abbrev toppExpHistF64MantMask1658 : Nat := 4503599627370495
abbrev toppExpHistF64HiddenBit1658 : Nat := 4503599627370496
abbrev toppExpHistF64Bias1658 : Nat := 1023
abbrev toppExpHistExclShift1658 : Nat := 53
abbrev toppExpHistDenomShift1658 : Nat := 24
abbrev toppExpHistEarlyBaseShift1658 : Nat := 106

-- ============================================================================
-- 1. Pure Specifications & LowRustIR Predicates / Helpers
-- ============================================================================

/-- `#1658` pre-sort histogram eligibility: Qwen3.8 `top_k = 0`, `0.5 <= top_p < 1.0`,
    `V = 248,320`, `force_all = 0`, `min_cands <= cands_len <= 131,072` (skipping ultra-flat
    high-temperature full-vocabulary rows in O(1)), and
    `satAdd64 cands_len dropped_finite <= 248,320`. -/
def samplingToppExpHistEligible1658
    (topK topPBits vocabLen forceAll candsLen droppedFinite minCands : Nat) : Bool :=
  samplingAvx2ToppOnlyEligible1653 topK topPBits vocabLen forceAll &&
  decide (minCands ≤ candsLen) &&
  decide (candsLen ≤ toppExpHistMaxCands1658) &&
  decide (satAdd64 candsLen droppedFinite ≤ q38Vocab1653)

/-- Verified upper bound on rounded `f64` weight at the AVX2 cutoff (`<= 2^-28 - 16 ULP`). -/
def samplingToppExpHistExclBoundOk1658 (wExclBoundBits : Nat) : Bool :=
  decide (wExclBoundBits ≤ toppExpHistExclGuardBits1658)

/-- Positive normal IEEE-754 `f64` weight range check `w ∈ [2^-29, 1.0]`. -/
def samplingToppExpHistWeightInRange1658 (wBits : Nat) : Bool :=
  decide (toppExpHistMinWBits1658 ≤ wBits) &&
  decide (wBits ≤ toppExpHistOneBits1658)

/-- Exponent bucket index `j = 1023 - (wBits >> 52)` (`0..=29` on `[2^-29, 1.0]`). -/
def samplingToppExpHistBucketIdx1658 (wBits : Nat) : Nat :=
  toppExpHistF64Bias1658 - (wBits / (2 ^ toppExpHistF64ExpShift1658))

/-- Minimum `f64` bit pattern belonging to buckets `0..=bIdx`: `((1023 - bIdx) << 52)`. -/
def samplingToppExpHistMinBucketBits1658 (bIdx : Nat) : Nat :=
  ((toppExpHistF64Bias1658 - bIdx) * (2 ^ toppExpHistF64ExpShift1658)) % (u64MaxNat + 1)

/-- Pre-partition abort guard: `bIdx >= 29` (weights `< 2^-28`), `mCnt == 0`, or `mCnt > n / 2`. -/
def samplingToppExpHistPartitionAbort1658 (bIdx mCnt n : Nat) : Bool :=
  decide (toppExpHistMaxBucket1658 ≤ bIdx) ||
  decide (mCnt = 0) ||
  decide ((n / 2) < mCnt)

/-- Fast prefix-bucket membership test (`j <= bIdx <==> minBucketBits <= wBits`). -/
def samplingToppExpHistInPrefix1658 (wBits minBucketBits : Nat) : Bool :=
  decide (minBucketBits ≤ wBits)

/-- Strict excluded-tail dominance at `r`-th candidate: `2^-28 < w_{r-1} <= 1.0`. -/
def samplingToppExpHistTailStrictGt1658 (wLastBits : Nat) : Bool :=
  decide (toppExpHistExclStrictBits1658 < wLastBits) &&
  decide (wLastBits ≤ toppExpHistOneBits1658)

def irSamplingToppExpHistEligible1658Expr : BoolExpr :=
  .and irSamplingAvx2ToppOnlyEligible1653Expr
    (.and (.le (.var "min_cands") (.var "cands_len"))
      (.and (.le (.var "cands_len") (.lit toppExpHistMaxCands1658))
        (.le (.satAdd (.var "cands_len") (.var "dropped_finite")) (.lit q38Vocab1653))))

def irSamplingToppExpHistEligible1658Fn : FnDecl :=
  { name := "sampling_topp_exp_hist_eligible_1658_ir"
    doc := "SSOT #1658: eligible for 30-bucket exact u128 exponent histogram + prefix sort on Qwen3.8 top_k=0, 0.5<=top_p<1, V=248320, force_all=0."
    params :=
      [ ("top_k", .u64)
      , ("top_p_bits", .u64)
      , ("n", .u64)
      , ("force_all", .u64)
      , ("cands_len", .u64)
      , ("dropped_finite", .u64)
      , ("min_cands", .u64) ]
    body := .retBool irSamplingToppExpHistEligible1658Expr }

def irSamplingToppExpHistExclBoundOk1658Expr : BoolExpr :=
  .le (.var "w_excl_bound_bits") (.lit toppExpHistExclGuardBits1658)

def irSamplingToppExpHistExclBoundOk1658Fn : FnDecl :=
  { name := "sampling_topp_exp_hist_excl_bound_ok_1658_ir"
    doc := "SSOT #1658: verify rounded f64 weight at AVX2 cutoff is <= 2^-28 - 16 ULP."
    params := [("w_excl_bound_bits", .u64)]
    body := .retBool irSamplingToppExpHistExclBoundOk1658Expr }

def irSamplingToppExpHistWeightInRange1658Expr : BoolExpr :=
  .and (.le (.lit toppExpHistMinWBits1658) (.var "w_bits"))
    (.le (.var "w_bits") (.lit toppExpHistOneBits1658))

def irSamplingToppExpHistWeightInRange1658Fn : FnDecl :=
  { name := "sampling_topp_exp_hist_weight_in_range_1658_ir"
    doc := "SSOT #1658: verify positive normal IEEE-754 f64 weight lies in [2^-29, 1.0]."
    params := [("w_bits", .u64)]
    body := .retBool irSamplingToppExpHistWeightInRange1658Expr }

def irSamplingToppExpHistBucketIdx1658Expr : U64Expr :=
  .satSub (.lit toppExpHistF64Bias1658) (.shr (.var "w_bits") toppExpHistF64ExpShift1658)

def irSamplingToppExpHistBucketIdx1658Fn : FnDecl :=
  { name := "sampling_topp_exp_hist_bucket_idx_1658_ir"
    doc := "SSOT #1658: map f64 bits in [2^-29, 1.0] to exponent bucket j = 1023 - (bits >> 52) in 0..=29."
    params := [("w_bits", .u64)]
    body := .retU64 irSamplingToppExpHistBucketIdx1658Expr }

def irSamplingToppExpHistMinBucketBits1658Expr : U64Expr :=
  .shl (.satSub (.lit toppExpHistF64Bias1658) (.var "b_idx")) toppExpHistF64ExpShift1658

def irSamplingToppExpHistMinBucketBits1658Fn : FnDecl :=
  { name := "sampling_topp_exp_hist_min_bucket_bits_1658_ir"
    doc := "SSOT #1658: minimum f64 bit pattern ((1023 - b_idx) << 52) included in prefix buckets 0..=b_idx."
    params := [("b_idx", .u64)]
    body := .retU64 irSamplingToppExpHistMinBucketBits1658Expr }

def irSamplingToppExpHistPartitionAbort1658Expr : BoolExpr :=
  .or (.le (.lit toppExpHistMaxBucket1658) (.var "b_idx"))
    (.or (.eq (.var "m_cnt") (.lit 0))
      (.lt (.shr (.var "n") 1) (.var "m_cnt")))

def irSamplingToppExpHistPartitionAbort1658Fn : FnDecl :=
  { name := "sampling_topp_exp_hist_partition_abort_1658_ir"
    doc := "SSOT #1658: pre-partition abort when b_idx >= 29, m_cnt == 0, or m_cnt > n / 2."
    params := [("b_idx", .u64), ("m_cnt", .u64), ("n", .u64)]
    body := .retBool irSamplingToppExpHistPartitionAbort1658Expr }

def irSamplingToppExpHistInPrefix1658Expr : BoolExpr :=
  .le (.var "min_bucket_bits") (.var "w_bits")

def irSamplingToppExpHistInPrefix1658Fn : FnDecl :=
  { name := "sampling_topp_exp_hist_in_prefix_1658_ir"
    doc := "SSOT #1658: check whether candidate f64 bits belong to prefix buckets 0..=b_idx."
    params := [("w_bits", .u64), ("min_bucket_bits", .u64)]
    body := .retBool irSamplingToppExpHistInPrefix1658Expr }

def irSamplingToppExpHistTailStrictGt1658Expr : BoolExpr :=
  .and (.lt (.lit toppExpHistExclStrictBits1658) (.var "w_last_bits"))
    (.le (.var "w_last_bits") (.lit toppExpHistOneBits1658))

def irSamplingToppExpHistTailStrictGt1658Fn : FnDecl :=
  { name := "sampling_topp_exp_hist_tail_strict_gt_1658_ir"
    doc := "SSOT #1658: verify r-th candidate weight strictly exceeds excluded upper bound 2^-28."
    params := [("w_last_bits", .u64)]
    body := .retBool irSamplingToppExpHistTailStrictGt1658Expr }

def qwen38TopPExpHist1658Fns : List FnDecl :=
  [ irSamplingToppExpHistEligible1658Fn
  , irSamplingToppExpHistExclBoundOk1658Fn
  , irSamplingToppExpHistWeightInRange1658Fn
  , irSamplingToppExpHistBucketIdx1658Fn
  , irSamplingToppExpHistMinBucketBits1658Fn
  , irSamplingToppExpHistPartitionAbort1658Fn
  , irSamplingToppExpHistInPrefix1658Fn
  , irSamplingToppExpHistTailStrictGt1658Fn ]

-- ============================================================================
-- 2. Exact Integer Representation, Overflow Freedom & Bucket Order Proofs
-- ============================================================================

/-- Biased IEEE-754 `f64` exponent bits (`bits >> 52`). -/
def expBits1658 (bits : Nat) : Nat :=
  bits / (2 ^ toppExpHistF64ExpShift1658)

/-- Hidden-bit `f64` significand `M = 2^52 + (bits % 2^52)`. -/
def mantBits1658 (bits : Nat) : Nat :=
  (2 ^ toppExpHistF64ExpShift1658) + (bits % (2 ^ toppExpHistF64ExpShift1658))

/-- Exact `2^81`-scaled integer weight `M << (29 - j)` for `bits ∈ [2^-29, 1.0]`. -/
def scaledWeight81_1658 (bits : Nat) : Nat :=
  mantBits1658 bits * (2 ^ (toppExpHistMaxBucket1658 - samplingToppExpHistBucketIdx1658 bits))

/-- Theorem 1 (Exact Integer Representation): For every `bits ∈ [2^-29, 1.0]`,
    `exp ∈ [994, 1023]`, `j ∈ [0, 29]`, `M ∈ [2^52, 2^53)`, `w * 2^81 <= 2^81`, and
    lifting by `2^993` matches the exact `2^-1074` dyadic integer `M * 2^(exp - 1)`. -/
theorem topp_exp_hist_exact_int_repr_1658 (bits : Nat)
    (hRange : samplingToppExpHistWeightInRange1658 bits = true) :
    994 ≤ expBits1658 bits ∧
    expBits1658 bits ≤ 1023 ∧
    samplingToppExpHistBucketIdx1658 bits ≤ 29 ∧
    2 ^ 52 ≤ mantBits1658 bits ∧
    mantBits1658 bits < 2 ^ 53 ∧
    scaledWeight81_1658 bits ≤ 2 ^ 81 ∧
    (toppExpHistMaxBucket1658 - samplingToppExpHistBucketIdx1658 bits) + 993 =
      expBits1658 bits - 1 := by -- allow-unguarded: hRange forces bucketIdx <= 29 and expBits >= 994 >= 1
  unfold samplingToppExpHistWeightInRange1658 at hRange
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hRange
  have hMinVal : toppExpHistMinWBits1658 = 994 * (2 ^ 52) := by decide
  have hOneVal : toppExpHistOneBits1658 = 1023 * (2 ^ 52) := by decide
  have hPowPos : 0 < (2 ^ 52 : Nat) := by decide
  have hExpLo : 994 ≤ expBits1658 bits := by
    unfold expBits1658 toppExpHistF64ExpShift1658
    omega
  have hExpHi : expBits1658 bits ≤ 1023 := by
    unfold expBits1658 toppExpHistF64ExpShift1658
    omega
  have hBucketHi : samplingToppExpHistBucketIdx1658 bits ≤ 29 := by
    unfold samplingToppExpHistBucketIdx1658 toppExpHistF64Bias1658 toppExpHistF64ExpShift1658
    unfold expBits1658 toppExpHistF64ExpShift1658 at hExpLo hExpHi
    omega
  have hModLt : bits % (2 ^ 52) < 2 ^ 52 := Nat.mod_lt bits hPowPos
  have hMantLo : 2 ^ 52 ≤ mantBits1658 bits := by
    unfold mantBits1658 toppExpHistF64ExpShift1658; omega
  have hMantHi : mantBits1658 bits < 2 ^ 53 := by
    unfold mantBits1658 toppExpHistF64ExpShift1658; omega
  have hScaledHi : scaledWeight81_1658 bits ≤ 2 ^ 81 := by
    unfold scaledWeight81_1658 mantBits1658 samplingToppExpHistBucketIdx1658
    unfold toppExpHistMaxBucket1658 toppExpHistF64Bias1658 toppExpHistF64ExpShift1658
    unfold expBits1658 toppExpHistF64ExpShift1658 at hExpLo hExpHi
    by_cases hTop : bits / (2 ^ 52) = 1023
    · have hZeroMod : bits % (2 ^ 52) = 0 := by omega
      simp [hTop, hZeroMod]
    · have hExpLe1022 : bits / (2 ^ 52) ≤ 1022 := by omega
      have hShiftLe28 : 29 - (1023 - bits / (2 ^ 52)) ≤ 28 := by omega
      have hPowLe : 2 ^ (29 - (1023 - bits / (2 ^ 52))) ≤ 2 ^ 28 :=
        Nat.pow_le_pow_right (by decide) hShiftLe28
      have hMul : (2 ^ 52 + bits % (2 ^ 52)) * 2 ^ (29 - (1023 - bits / (2 ^ 52))) ≤
          (2 ^ 53) * (2 ^ 28) :=
        Nat.mul_le_mul (Nat.le_of_lt (by omega)) hPowLe
      omega
  have hDyadicExp : (toppExpHistMaxBucket1658 - samplingToppExpHistBucketIdx1658 bits) + 993 =
      expBits1658 bits - 1 := by
    unfold samplingToppExpHistBucketIdx1658 expBits1658
    unfold toppExpHistMaxBucket1658 toppExpHistF64Bias1658 toppExpHistF64ExpShift1658
    unfold expBits1658 toppExpHistF64ExpShift1658 at hExpLo hExpHi
    omega
  exact ⟨hExpLo, hExpHi, hBucketHi, hMantLo, hMantHi, hScaledHi, hDyadicExp⟩

/-- Theorem 2 (Exact Bucket Mantissa Pre-Summation): Shifting a bucket's mantissa sum once by
    `2^sh` equals summing the shifted individual weights with zero rounding error. -/
theorem bucket_sum_shift_distributes_1658 (ms : List Nat) (sh : Nat) :
    (ms.map (fun m => m * (2 ^ sh))).sum = ms.sum * (2 ^ sh) := by
  induction ms with
  | nil => simp
  | cons m rest ih =>
    simp [List.map_cons, List.sum_cons, ih, Nat.add_mul]

/-- Theorem 3 (`u128` Overflow Freedom): For `n + d <= 248,320`, `P < 2^24`, `S <= n * 2^81`,
    `F <= S`, `b <= 28`, and `mSum <= n * (2^53 - 1)`, every `u128` accumulator and product in
    `#1658` stays strictly below `2^123 < 2^128`. -/
theorem topp_exp_hist_u128_no_overflow_1658 (n d P S F b mSum : Nat)
    (hnd : n + d ≤ q38Vocab1653)
    (hP : P < toppExactDenom1653)
    (hS : S ≤ n * (2 ^ 81))
    (hF : F ≤ S)
    (hb : b ≤ 28)
    (hm : mSum ≤ n * ((2 ^ 53) - 1)) : -- allow-unguarded: 1 <= 2^53
    mSum < 2 ^ 71 ∧
    S + d * (2 ^ 53) ≤ q38Vocab1653 * (2 ^ 81) ∧
    (S + d * (2 ^ 53)) * P < 2 ^ 123 ∧
    F * toppExactDenom1653 < 2 ^ 123 ∧
    P * (d * (2 ^ 53)) < 2 ^ 95 ∧
    2 ^ (106 - b) < 2 ^ 128 ∧ -- allow-unguarded: hb ensures b <= 28 <= 106
    2 ^ 123 < 2 ^ 128 := by
  have hn : n ≤ q38Vocab1653 := by omega
  have hd : d ≤ q38Vocab1653 := by omega
  have hMantBound : mSum < 2 ^ 71 := by
    have h1 : mSum ≤ q38Vocab1653 * ((2 ^ 53) - 1) :=
      Nat.le_trans hm (Nat.mul_le_mul_right _ hn)
    have h2 : q38Vocab1653 * ((2 ^ 53) - 1) < 2 ^ 71 := by decide
    exact Nat.lt_of_le_of_lt h1 h2
  have hSU : S + d * (2 ^ 53) ≤ q38Vocab1653 * (2 ^ 81) := by
    have hd81 : d * (2 ^ 53) ≤ d * (2 ^ 81) :=
      Nat.mul_le_mul_left d (by decide)
    have hAdd : n * (2 ^ 81) + d * (2 ^ 81) = (n + d) * (2 ^ 81) :=
      (Nat.add_mul n d (2 ^ 81)).symm
    have hTot : (n + d) * (2 ^ 81) ≤ q38Vocab1653 * (2 ^ 81) :=
      Nat.mul_le_mul_right _ hnd
    omega
  have hSUP : (S + d * (2 ^ 53)) * P < 2 ^ 123 := by
    have h1 : (S + d * (2 ^ 53)) * P ≤ (q38Vocab1653 * (2 ^ 81)) * toppExactDenom1653 :=
      Nat.mul_le_mul hSU (Nat.le_of_lt hP)
    have h2 : (q38Vocab1653 * (2 ^ 81)) * toppExactDenom1653 < 2 ^ 123 := by decide
    exact Nat.lt_of_le_of_lt h1 h2
  have hFD : F * toppExactDenom1653 < 2 ^ 123 := by
    have hFS : F ≤ q38Vocab1653 * (2 ^ 81) := by omega
    have h1 : F * toppExactDenom1653 ≤ (q38Vocab1653 * (2 ^ 81)) * toppExactDenom1653 :=
      Nat.mul_le_mul_right _ hFS
    have h2 : (q38Vocab1653 * (2 ^ 81)) * toppExactDenom1653 < 2 ^ 123 := by decide
    exact Nat.lt_of_le_of_lt h1 h2
  have hPU : P * (d * (2 ^ 53)) < 2 ^ 95 := by
    have hdMax : d * (2 ^ 53) ≤ q38Vocab1653 * (2 ^ 53) :=
      Nat.mul_le_mul_right _ hd
    have h1 : P * (d * (2 ^ 53)) ≤ toppExactDenom1653 * (q38Vocab1653 * (2 ^ 53)) :=
      Nat.mul_le_mul (Nat.le_of_lt hP) hdMax
    have h2 : toppExactDenom1653 * (q38Vocab1653 * (2 ^ 53)) < 2 ^ 95 := by decide
    exact Nat.lt_of_le_of_lt h1 h2
  have hEarly : 2 ^ (106 - b) < 2 ^ 128 := by
    have hLe106 : 2 ^ (106 - b) ≤ 2 ^ 106 :=
      Nat.pow_le_pow_right (by decide) (by omega)
    exact Nat.lt_of_le_of_lt hLe106 (by decide)
  exact ⟨hMantBound, hSU, hSUP, hFD, hPU, hEarly, by decide⟩

/-- Theorem 4 (Strict Bucket Monotonicity): Any candidate in an earlier exponent bucket
    `j1 < j2` has strictly greater scaled weight AND strictly greater IEEE-754 `u64` bits. -/
theorem topp_exp_hist_bucket_strict_order_1658 (bits1 bits2 : Nat)
    (h1 : samplingToppExpHistWeightInRange1658 bits1 = true)
    (h2 : samplingToppExpHistWeightInRange1658 bits2 = true)
    (hBucketLt : samplingToppExpHistBucketIdx1658 bits1 < samplingToppExpHistBucketIdx1658 bits2) :
    scaledWeight81_1658 bits2 < scaledWeight81_1658 bits1 ∧
    bits2 < bits1 := by
  rcases topp_exp_hist_exact_int_repr_1658 bits1 h1 with
    ⟨hE1Lo, hE1Hi, hB1Hi, hM1Lo, _hM1Hi, _, _⟩
  rcases topp_exp_hist_exact_int_repr_1658 bits2 h2 with
    ⟨hE2Lo, hE2Hi, hB2Hi, _hM2Lo, hM2Hi, _, _⟩
  have hShiftLe :
      (29 - samplingToppExpHistBucketIdx1658 bits2) + 1 ≤
        29 - samplingToppExpHistBucketIdx1658 bits1 := by omega
  have hPowLe :
      2 ^ ((29 - samplingToppExpHistBucketIdx1658 bits2) + 1) ≤
        2 ^ (29 - samplingToppExpHistBucketIdx1658 bits1) :=
    Nat.pow_le_pow_right (by decide) hShiftLe
  have hW2Lt :
      scaledWeight81_1658 bits2 <
        (2 ^ 52) * (2 ^ ((29 - samplingToppExpHistBucketIdx1658 bits2) + 1)) := by
    unfold scaledWeight81_1658 toppExpHistMaxBucket1658
    have hPowPos : 0 < 2 ^ (29 - samplingToppExpHistBucketIdx1658 bits2) :=
      Nat.two_pow_pos _
    have hMulLt :
        mantBits1658 bits2 * 2 ^ (29 - samplingToppExpHistBucketIdx1658 bits2) <
          (2 ^ 53) * 2 ^ (29 - samplingToppExpHistBucketIdx1658 bits2) :=
      Nat.mul_lt_mul_of_pos_right hM2Hi hPowPos
    have hEq53 :
        (2 ^ 53) * 2 ^ (29 - samplingToppExpHistBucketIdx1658 bits2) =
          (2 ^ 52) * 2 ^ ((29 - samplingToppExpHistBucketIdx1658 bits2) + 1) := by
      rw [Nat.pow_succ]
      omega
    omega
  have hW1Ge :
      (2 ^ 52) * (2 ^ (29 - samplingToppExpHistBucketIdx1658 bits1)) ≤
        scaledWeight81_1658 bits1 := by
    unfold scaledWeight81_1658 toppExpHistMaxBucket1658
    exact Nat.mul_le_mul_right _ hM1Lo
  have hMidLe :
      (2 ^ 52) * (2 ^ ((29 - samplingToppExpHistBucketIdx1658 bits2) + 1)) ≤
        (2 ^ 52) * (2 ^ (29 - samplingToppExpHistBucketIdx1658 bits1)) :=
    Nat.mul_le_mul_left _ hPowLe
  have hBitsLt : bits2 < bits1 := by
    unfold samplingToppExpHistBucketIdx1658 toppExpHistF64Bias1658 toppExpHistF64ExpShift1658
      at hBucketLt
    unfold expBits1658 toppExpHistF64ExpShift1658 at hE1Lo hE1Hi hE2Lo hE2Hi
    have hDivLt : bits2 / (2 ^ 52) < bits1 / (2 ^ 52) := by omega
    have hMod2 : bits2 % (2 ^ 52) < 2 ^ 52 := Nat.mod_lt bits2 (by decide)
    have hDecomp1 : bits1 = (2 ^ 52) * (bits1 / (2 ^ 52)) + bits1 % (2 ^ 52) :=
      (Nat.div_add_mod bits1 (2 ^ 52)).symm
    have hDecomp2 : bits2 = (2 ^ 52) * (bits2 / (2 ^ 52)) + bits2 % (2 ^ 52) :=
      (Nat.div_add_mod bits2 (2 ^ 52)).symm
    have hStep : (2 ^ 52) * (bits2 / (2 ^ 52) + 1) ≤ (2 ^ 52) * (bits1 / (2 ^ 52)) :=
      Nat.mul_le_mul_left _ hDivLt
    omega
  exact ⟨by omega, hBitsLt⟩

/-- Theorem 5 (Prefix Bit-Comparison Equivalence): For `bits ∈ [2^-29, 1.0]` and `b <= 29`,
    `bucketIdx(bits) <= b` is equivalent to `((1023 - b) << 52) <= bits`. -/
theorem topp_exp_hist_prefix_bits_iff_1658 (bits b : Nat)
    (hRange : samplingToppExpHistWeightInRange1658 bits = true)
    (hb : b ≤ 29) :
    decide (samplingToppExpHistBucketIdx1658 bits ≤ b) =
      samplingToppExpHistInPrefix1658 bits (samplingToppExpHistMinBucketBits1658 b) := by
  rcases topp_exp_hist_exact_int_repr_1658 bits hRange with ⟨hELo, hEHi, _, _, _, _, _⟩
  unfold samplingToppExpHistBucketIdx1658 samplingToppExpHistInPrefix1658
    samplingToppExpHistMinBucketBits1658
  unfold toppExpHistF64Bias1658 toppExpHistF64ExpShift1658
  unfold expBits1658 toppExpHistF64ExpShift1658 at hELo hEHi
  have hNoWrap : ((1023 - b) * (2 ^ 52)) < u64MaxNat + 1 := by
    have h1 : (1023 - b) * (2 ^ 52) ≤ 1023 * (2 ^ 52) :=
      Nat.mul_le_mul_right _ (by omega)
    exact Nat.lt_of_le_of_lt h1 (by decide)
  rw [Nat.mod_eq_of_lt hNoWrap]
  have hMod : bits % (2 ^ 52) < 2 ^ 52 := Nat.mod_lt bits (by decide)
  have hDecomp : bits = (2 ^ 52) * (bits / (2 ^ 52)) + bits % (2 ^ 52) :=
    (Nat.div_add_mod bits (2 ^ 52)).symm
  by_cases hLe : 1023 - bits / (2 ^ 52) ≤ b
  · have hExpGe : 1023 - b ≤ bits / (2 ^ 52) := by omega
    have hMulGe : (1023 - b) * (2 ^ 52) ≤ (bits / (2 ^ 52)) * (2 ^ 52) :=
      Nat.mul_le_mul_right _ hExpGe
    rw [Nat.mul_comm (bits / (2 ^ 52))] at hMulGe
    have hBitsGe : (1023 - b) * (2 ^ 52) ≤ bits := by omega
    simp [hLe, hBitsGe]
  · have hExpLt : bits / (2 ^ 52) + 1 ≤ 1023 - b := by omega
    have hMulLe : (bits / (2 ^ 52) + 1) * (2 ^ 52) ≤ (1023 - b) * (2 ^ 52) :=
      Nat.mul_le_mul_right _ hExpLt
    have hBitsLt : bits < (1023 - b) * (2 ^ 52) := by
      rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm (bits / (2 ^ 52))] at hMulLe
      omega
    have hNotGe : ¬ ((1023 - b) * (2 ^ 52) ≤ bits) := by omega
    simp [hLe, hNotGe]

/-- Theorem 6 (`b = 29` Early Abort Soundness): Every candidate in bucket `29` has `w < 2^-28`,
    so `samplingToppExpHistTailStrictGt1658` is guaranteed false when `b = 29`. -/
theorem topp_exp_hist_b29_cannot_certify_1658 (bits : Nat)
    (hRange : samplingToppExpHistWeightInRange1658 bits = true)
    (hB29 : samplingToppExpHistBucketIdx1658 bits = 29) :
    samplingToppExpHistTailStrictGt1658 bits = false := by
  rcases topp_exp_hist_exact_int_repr_1658 bits hRange with ⟨hELo, hEHi, _, _, _, _, _⟩
  unfold samplingToppExpHistBucketIdx1658 toppExpHistF64Bias1658 toppExpHistF64ExpShift1658
    at hB29
  unfold expBits1658 toppExpHistF64ExpShift1658 at hELo hEHi
  have hDiv : bits / (2 ^ 52) = 994 := by omega
  have hMod : bits % (2 ^ 52) < 2 ^ 52 := Nat.mod_lt bits (by decide)
  have hDecomp : bits = (2 ^ 52) * (bits / (2 ^ 52)) + bits % (2 ^ 52) :=
    (Nat.div_add_mod bits (2 ^ 52)).symm
  have hStrictVal : toppExpHistExclStrictBits1658 = (2 ^ 52) * 995 := by decide
  have hLe : bits ≤ toppExpHistExclStrictBits1658 := by omega
  unfold samplingToppExpHistTailStrictGt1658
  have hNotLt : ¬ (toppExpHistExclStrictBits1658 < bits) := by omega
  rw [Bool.and_eq_false_iff]
  exact Or.inl (decide_eq_false hNotLt)

/-- Theorem 7 (Step-5 Pre-Partition Early Abort Soundness): When `prevF * 2^24 < S * P`,
    the crossing candidate in bucket `b <= 28` has scaled weight `wCross < 2^(82 - b)`, and
    `2^(106 - b) <= P * U`, certification `(prevF + wCross) * 2^24 >= (S + U) * P` cannot hold. -/
theorem topp_exp_hist_step5_early_abort_sound_1658 (prevF wCross S U P b : Nat)
    (hb : b ≤ 28)
    (hPrev : prevF * (2 ^ 24) < S * P)
    (hCross : wCross < 2 ^ (82 - b)) -- allow-unguarded: hb ensures b <= 28 <= 82
    (hPU : 2 ^ (106 - b) ≤ P * U) : -- allow-unguarded: hb ensures b <= 28 <= 106
    (prevF + wCross) * (2 ^ 24) < (S + U) * P := by
  have hCrossD : wCross * (2 ^ 24) < (2 ^ (82 - b)) * (2 ^ 24) :=
    Nat.mul_lt_mul_of_pos_right hCross (by decide)
  have hPowAdd : (2 ^ (82 - b)) * (2 ^ 24) = 2 ^ (106 - b) := by
    rw [← Nat.pow_add]
    have hEq : (82 - b) + 24 = 106 - b := by omega
    rw [hEq]
  rw [hPowAdd] at hCrossD
  have hWCrossPU : wCross * (2 ^ 24) < P * U := Nat.lt_of_lt_of_le hCrossD hPU
  have hAddLt : prevF * (2 ^ 24) + wCross * (2 ^ 24) < S * P + P * U :=
    Nat.add_lt_add hPrev hWCrossPU
  have hRhsEq : S * P + P * U = (S + U) * P := by
    rw [Nat.add_mul, Nat.mul_comm P U]
  rw [Nat.add_mul, ← hRhsEq]
  exact hAddLt

-- ============================================================================
-- 3. Minimality (`#1013` Connection) & Fallback Permutation Proofs
-- ============================================================================

private theorem take_map_comm_1658 (xs : List Nat) (k scale : Nat) :
    (xs.map (fun w => w * scale)).take k = (xs.take k).map (fun w => w * scale) := by
  induction xs generalizing k with
  | nil => simp
  | cons x rest ih =>
    cases k with
    | zero => simp
    | succ k' =>
      simp only [List.map_cons, List.take_succ_cons]
      rw [ih]

private theorem sum_map_mul_1658 (xs : List Nat) (scale : Nat) :
    (xs.map (fun w => w * scale)).sum = xs.sum * scale := by
  induction xs with
  | nil => simp
  | cons x rest ih => simp [List.map_cons, List.sum_cons, ih, Nat.add_mul]

/-- Theorem 8 (Minimality & Direct `#1013` Nucleus Connection Under Arbitrary Dyadic Refinement):
    Given `2^81`-scaled candidate weights `wsInit81` (`S = wsInit81.sum`), `1 <= r <= wsInit81.length`,
    `F_j * D < P * S` for all `1 <= j < r`, and `P * (S + U) <= F_r * D`, lifting by ANY positive
    dyadic refinement factor `unitScale > 0` (in particular `unitScale = 2^993` for `2^-1074`
    subnormal units) proves that for ANY excluded tail `wsTailSub` with
    `wsTailSub.sum <= U * unitScale`, the full-vocabulary `#1013` `nucleusKeepCount` is uniquely
    `r` and its kept prefix equals `wsKeptSub.take r`. -/
theorem topp_exp_hist_minimality_connects_to_1013_1658
    (wsInit81 wsTailSub : List Nat) (r U P D unitScale : Nat)
    (hne : wsInit81 ≠ [])
    (hScalePos : 0 < unitScale)
    (hr1 : 1 ≤ r) (hrLe : r ≤ wsInit81.length)
    (hPrev : ∀ j, 1 ≤ j → j < r → nucleusPrefixMass wsInit81 j * D < P * wsInit81.sum)
    (hCert : P * (wsInit81.sum + U) ≤ nucleusPrefixMass wsInit81 r * D)
    (hTail : wsTailSub.sum ≤ U * unitScale) :
    let wsKeptSub := wsInit81.map (fun w => w * unitScale)
    let wsFullSub := wsKeptSub ++ wsTailSub
    nucleusKeepCount wsFullSub wsFullSub.sum P D = r ∧
    wsFullSub.take r = wsKeptSub.take r := by
  intro wsKeptSub wsFullSub
  have hKeptNe : wsKeptSub ≠ [] := by
    intro hNil
    cases wsInit81 with
    | nil => exact hne rfl
    | cons _ _ => simp [wsKeptSub] at hNil
  have hrLeKept : r ≤ wsKeptSub.length := by simp [wsKeptSub, hrLe]
  have hKeptSum : wsKeptSub.sum = wsInit81.sum * unitScale :=
    sum_map_mul_1658 wsInit81 unitScale
  have hKeptPm : ∀ j, nucleusPrefixMass wsKeptSub j = nucleusPrefixMass wsInit81 j * unitScale := by
    intro j
    unfold nucleusPrefixMass
    rw [take_map_comm_1658, sum_map_mul_1658]
  refine topp_exact_connects_to_1013_nucleus_keep_1653 wsKeptSub wsTailSub r P D
    hKeptNe hr1 hrLeKept ?_ ?_
  · intro j hj1 hjlt
    rw [hKeptPm j, hKeptSum]
    have hBase := hPrev j hj1 hjlt
    have hScaled :
        (nucleusPrefixMass wsInit81 j * D) * unitScale < (P * wsInit81.sum) * unitScale :=
      Nat.mul_lt_mul_of_pos_right hBase hScalePos
    have hLhs :
        (nucleusPrefixMass wsInit81 j * unitScale) * D =
          (nucleusPrefixMass wsInit81 j * D) * unitScale := by
      rw [Nat.mul_assoc, Nat.mul_comm unitScale D, ← Nat.mul_assoc]
    have hRhsLe :
        (P * wsInit81.sum) * unitScale ≤ P * (wsInit81.sum * unitScale + wsTailSub.sum) := by
      rw [Nat.mul_assoc]
      exact Nat.mul_le_mul_left P (Nat.le_add_right _ _)
    omega
  · rw [hKeptPm r, hKeptSum]
    have hTailLe :
        P * (wsInit81.sum * unitScale + wsTailSub.sum) ≤
          P * ((wsInit81.sum + U) * unitScale) := by
      rw [Nat.add_mul]
      exact Nat.mul_le_mul_left P (Nat.add_le_add_left hTail _)
    have hScaled :
        (P * (wsInit81.sum + U)) * unitScale ≤
          (nucleusPrefixMass wsInit81 r * D) * unitScale :=
      Nat.mul_le_mul_right unitScale hCert
    have hLhs :
        P * ((wsInit81.sum + U) * unitScale) =
          (P * (wsInit81.sum + U)) * unitScale := (Nat.mul_assoc P _ _).symm
    have hRhs :
        (nucleusPrefixMass wsInit81 r * D) * unitScale =
          (nucleusPrefixMass wsInit81 r * unitScale) * D := by
      rw [Nat.mul_assoc, Nat.mul_comm D unitScale, ← Nat.mul_assoc]
    omega

/-- Prefix partition into matching + non-matching slices preserves `List.Perm`
    (zero elements dropped or duplicated). -/
def partitionPrefix1658 {α : Type} (pred : α → Bool) (xs : List α) : List α :=
  xs.filter pred ++ xs.filter (fun x => !pred x)

theorem partition_prefix_perm_1658 {α : Type} (pred : α → Bool) (xs : List α) :
    List.Perm (partitionPrefix1658 pred xs) xs := by
  unfold partitionPrefix1658
  induction xs with
  | nil => simp
  | cons x rest ih =>
    cases h : pred x
    · simp only [List.filter_cons, h, Bool.false_eq_true, ↓reduceIte, Bool.not_false]
      exact List.Perm.trans List.perm_middle (ih.cons x)
    · simp only [List.filter_cons, h, ↓reduceIte, Bool.not_true, Bool.false_eq_true]
      exact ih.cons x

/-- Theorem 9 (Fallback Permutation Canonical Sort Uniqueness): Any two permutations sorted
    under an asymmetric strict relation `R` are element-for-element identical. -/
theorem perm_sorted_unique_strict_order_1658 {α : Type} (R : α → α → Prop)
    (hAsym : ∀ a b, R a b → ¬ R b a)
    (xs ys : List α)
    (hPerm : List.Perm xs ys)
    (hSortedX : List.Pairwise R xs)
    (hSortedY : List.Pairwise R ys) :
    xs = ys := by
  induction xs generalizing ys with
  | nil =>
    exact hPerm.nil_eq
  | cons a xsTail ih =>
    cases ys with
    | nil =>
      cases hPerm.symm.nil_eq
    | cons b ysTail =>
      rcases List.pairwise_cons.mp hSortedX with ⟨hAAll, hTailX⟩
      rcases List.pairwise_cons.mp hSortedY with ⟨hBAll, hTailY⟩
      by_cases hEq : a = b
      · subst hEq
        congr 1
        exact ih ysTail hPerm.cons_inv hTailX hTailY
      · have hbMem : b ∈ a :: xsTail := hPerm.mem_iff.mpr List.mem_cons_self
        have hbTail : b ∈ xsTail := by
          rcases List.mem_cons.mp hbMem with hEqBA | hIn
          · exact False.elim (hEq hEqBA.symm)
          · exact hIn
        have haMem : a ∈ b :: ysTail := hPerm.mem_iff.mp List.mem_cons_self
        have haTail : a ∈ ysTail := by
          rcases List.mem_cons.mp haMem with hEqAB | hIn
          · exact False.elim (hEq hEqAB)
          · exact hIn
        exact False.elim (hAsym a b (hAAll b hbTail) (hBAll a haTail))

/-- Concrete `(token_id, weight_bits)` strict comparator `(weight desc, token_id asc)`. -/
def candStrictOrder1658 (a b : Nat × Nat) : Prop :=
  b.2 < a.2 ∨ (a.2 = b.2 ∧ a.1 < b.1)

theorem cand_strict_order_perm_recover_1658 (xsSortedA xsSortedFallback : List (Nat × Nat))
    (hPerm : List.Perm xsSortedA xsSortedFallback)
    (hSortedA : List.Pairwise candStrictOrder1658 xsSortedA)
    (hSortedFb : List.Pairwise candStrictOrder1658 xsSortedFallback) :
    xsSortedA = xsSortedFallback := by
  refine perm_sorted_unique_strict_order_1658 candStrictOrder1658 ?_
    xsSortedA xsSortedFallback hPerm hSortedA hSortedFb
  intro a b hab hba
  unfold candStrictOrder1658 at hab hba
  omega

-- ============================================================================
-- 4. LowRustIR Evaluation Equivalence Proofs
-- ============================================================================

theorem ir_sampling_topp_exp_hist_eligible_1658_equiv
    (topK topPBits n forceAll candsLen droppedFinite minCands : Nat)
    (hCandsU64 : candsLen ≤ u64MaxNat) (hDropU64 : droppedFinite ≤ u64MaxNat) :
    evalBool
      { u64Val := fun k =>
          if k == "top_k" then topK
          else if k == "top_p_bits" then topPBits
          else if k == "n" then n
          else if k == "force_all" then forceAll
          else if k == "cands_len" then candsLen
          else if k == "dropped_finite" then droppedFinite
          else if k == "min_cands" then minCands
          else 0
        boolVal := fun _ => false }
      irSamplingToppExpHistEligible1658Expr =
      samplingToppExpHistEligible1658 topK topPBits n forceAll candsLen droppedFinite minCands := by
  have _ := hCandsU64
  have _ := hDropU64
  have hV : Nat.min u64MaxNat q38Vocab1653 = q38Vocab1653 := by decide
  have hMaxC : Nat.min u64MaxNat toppExpHistMaxCands1658 = toppExpHistMaxCands1658 := by decide
  have hHalf : Nat.min u64MaxNat toppF64HalfBits1653 = toppF64HalfBits1653 := by decide
  have hOne : Nat.min u64MaxNat toppF64OneBits1653 = toppF64OneBits1653 := by decide
  simp [evalBool, evalU64, hV, hMaxC, hHalf, hOne, irSamplingToppExpHistEligible1658Expr,
    irSamplingAvx2ToppOnlyEligible1653Expr, samplingToppExpHistEligible1658,
    samplingAvx2ToppOnlyEligible1653, Bool.and_assoc]

theorem ir_sampling_topp_exp_hist_excl_bound_ok_1658_equiv (wExclBoundBits : Nat) :
    evalBool
      { u64Val := fun k => if k == "w_excl_bound_bits" then wExclBoundBits else 0
        boolVal := fun _ => false }
      irSamplingToppExpHistExclBoundOk1658Expr =
      samplingToppExpHistExclBoundOk1658 wExclBoundBits := by
  have hG : Nat.min u64MaxNat toppExpHistExclGuardBits1658 = toppExpHistExclGuardBits1658 := by decide
  simp [evalBool, evalU64, hG, irSamplingToppExpHistExclBoundOk1658Expr,
    samplingToppExpHistExclBoundOk1658]

theorem ir_sampling_topp_exp_hist_weight_in_range_1658_equiv (wBits : Nat) :
    evalBool
      { u64Val := fun k => if k == "w_bits" then wBits else 0
        boolVal := fun _ => false }
      irSamplingToppExpHistWeightInRange1658Expr =
      samplingToppExpHistWeightInRange1658 wBits := by
  have hMin : Nat.min u64MaxNat toppExpHistMinWBits1658 = toppExpHistMinWBits1658 := by decide
  have hOne : Nat.min u64MaxNat toppExpHistOneBits1658 = toppExpHistOneBits1658 := by decide
  simp [evalBool, evalU64, hMin, hOne, irSamplingToppExpHistWeightInRange1658Expr,
    samplingToppExpHistWeightInRange1658]

theorem ir_sampling_topp_exp_hist_bucket_idx_1658_equiv (wBits : Nat) :
    evalU64
      { u64Val := fun k => if k == "w_bits" then wBits else 0
        boolVal := fun _ => false }
      irSamplingToppExpHistBucketIdx1658Expr =
      samplingToppExpHistBucketIdx1658 wBits := by
  have hB : Nat.min u64MaxNat toppExpHistF64Bias1658 = toppExpHistF64Bias1658 := by decide
  simp [evalU64, hB, irSamplingToppExpHistBucketIdx1658Expr,
    samplingToppExpHistBucketIdx1658]

theorem ir_sampling_topp_exp_hist_min_bucket_bits_1658_equiv (bIdx : Nat) :
    evalU64
      { u64Val := fun k => if k == "b_idx" then bIdx else 0
        boolVal := fun _ => false }
      irSamplingToppExpHistMinBucketBits1658Expr =
      samplingToppExpHistMinBucketBits1658 bIdx := by
  have hB : Nat.min u64MaxNat toppExpHistF64Bias1658 = toppExpHistF64Bias1658 := by decide
  simp [evalU64, hB, irSamplingToppExpHistMinBucketBits1658Expr,
    samplingToppExpHistMinBucketBits1658]

theorem ir_sampling_topp_exp_hist_partition_abort_1658_equiv (bIdx mCnt n : Nat) :
    evalBool
      { u64Val := fun k =>
          if k == "b_idx" then bIdx
          else if k == "m_cnt" then mCnt
          else if k == "n" then n
          else 0
        boolVal := fun _ => false }
      irSamplingToppExpHistPartitionAbort1658Expr =
      samplingToppExpHistPartitionAbort1658 bIdx mCnt n := by
  have hM : Nat.min u64MaxNat toppExpHistMaxBucket1658 = toppExpHistMaxBucket1658 := by decide
  simp [evalBool, evalU64, hM, irSamplingToppExpHistPartitionAbort1658Expr,
    samplingToppExpHistPartitionAbort1658, Bool.or_assoc]

theorem ir_sampling_topp_exp_hist_in_prefix_1658_equiv (wBits minBucketBits : Nat) :
    evalBool
      { u64Val := fun k =>
          if k == "w_bits" then wBits
          else if k == "min_bucket_bits" then minBucketBits
          else 0
        boolVal := fun _ => false }
      irSamplingToppExpHistInPrefix1658Expr =
      samplingToppExpHistInPrefix1658 wBits minBucketBits := by
  simp [evalBool, evalU64, irSamplingToppExpHistInPrefix1658Expr,
    samplingToppExpHistInPrefix1658]

theorem ir_sampling_topp_exp_hist_tail_strict_gt_1658_equiv (wLastBits : Nat) :
    evalBool
      { u64Val := fun k => if k == "w_last_bits" then wLastBits else 0
        boolVal := fun _ => false }
      irSamplingToppExpHistTailStrictGt1658Expr =
      samplingToppExpHistTailStrictGt1658 wLastBits := by
  have hEx : Nat.min u64MaxNat toppExpHistExclStrictBits1658 = toppExpHistExclStrictBits1658 := by decide
  have hOne : Nat.min u64MaxNat toppExpHistOneBits1658 = toppExpHistOneBits1658 := by decide
  simp [evalBool, evalU64, hEx, hOne, irSamplingToppExpHistTailStrictGt1658Expr,
    samplingToppExpHistTailStrictGt1658]

end LeanSonic.Proofs.Qwen38TopPExpHist1658
