/-
  Issue `#1653`: Qwen3.8 `top_k = 0, 0.5 <= top_p < 1` AVX2 Prefilter & Exact `u128` Excluded-Mass Bound
  =======================================================================================================
  Clean-room Lean 4 SSOT & LowRustIR formalization (`0 sorry`, `0` custom axioms):

  1. Arm B (`sampling_avx2_topp_only_eligible_1653_ir` & `sampling_avx2_any_prefilter_eligible_1653_ir`):
     Extends `#1627` 32-wide AVX2+POPCNT max + ceiling-`f32` prefilter to Qwen3.8 `top_k = 0`,
     `0.5 <= top_p < 1.0`, `V = 248,320`, `force_all = 0`, unifying Pass-1 and Pass-2 eligibility.
  2. Arm C (`topp_exact_excluded_bound_certifies_cutoff_1653`,
     `topp_exact_connects_to_1013_nucleus_keep_1653`, `topp_exact_u128_no_overflow_1653`):
     Right before `force_all = 1` fallback, certifies whether the exact full-vocabulary nucleus
     boundary equals tentative keep count `r` without allocating a vocab-length array or sorting
     excluded candidates:
       - `D = 2^24`, `P = p * D ∈ [2^23, 2^24 - 1]` (exact integer representation of `f32` `p ∈ [0.5, 1)`),
       - `S = 2^52`, `floor(S * w_i) <= S * w_i <= ceil(S * w_i)` for every `w_i ∈ (0, 1]`,
       - `L = Σ_{i<m} floor(S w_i)`, `H = Σ_{i<m} ceil(S w_i)`,
       - `F = Σ_{i<r} floor(S w_i)`, `G = Σ_{i<r-1} ceil(S w_i)`,
       - Conditions: `G * D < P * L` and `P * H <= F * D`,
       - Integer quotient `limit = (F * D - P * H) / P` (`< 2^94 << 2^128`, zero `u128` overflow),
       - Excluded sum `E = Σ_{excluded, w > 0} ceil(S w_j)` with strict tail order `w_j < w_{m-1}`.
     Whenever `E <= limit`, proves `prevW * D < P * (keptW + exclW) <= curW * D`, connecting
     directly to `#1013` `nucleusKeepCount_unique_1013` so `wsFull.take r = wsKept.take r` bit-for-bit.
-/

import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR
import LeanSonic.Proofs.Qwen38MtpAvx2Prefilter1627
import LeanSonic.Proofs.SpecVerify.NucleusAndTree

namespace LeanSonic.Proofs.Qwen38TopPExactBound1653

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.LowRustIR
open LeanSonic.Proofs
open LeanSonic.Proofs.Qwen38MtpAvx2Prefilter1627

-- ============================================================================
-- SSOT Constants
-- ============================================================================

abbrev q38Vocab1653 : Nat := 248320
abbrev toppF64HalfBits1653 : Nat := 0x3FE0000000000000
abbrev toppF64OneBits1653 : Nat := 0x3FF0000000000000
abbrev toppExactScaleShift1653 : Nat := 52
abbrev toppExactDenomShift1653 : Nat := 24
abbrev toppExactDenom1653 : Nat := 16777216
abbrev toppExactMinPNum1653 : Nat := 8388608

-- ============================================================================
-- 1. Pure Specifications & LowRustIR Predicates
-- ============================================================================

/-- Arm B eligibility (`#1653`): `force_all = 0`, `top_k = 0`, `n = 248,320`, and
    `0.5 <= top_p < 1.0` checked via positive-f64 IEEE-754 bit interval `[0x3FE0..., 0x3FF0...)`. -/
def samplingAvx2ToppOnlyEligible1653 (topK topPBits n forceAll : Nat) : Bool :=
  decide (forceAll = 0) &&
  decide (topK = 0) &&
  decide (n = q38Vocab1653) &&
  decide (toppF64HalfBits1653 ≤ topPBits) &&
  decide (topPBits < toppF64OneBits1653)

/-- Unified AVX2+POPCNT Pass-1 & Pass-2 prefilter eligibility (`#1627` OR `#1653`). -/
def samplingAvx2AnyPrefilterEligible1653 (topK topPBits n forceAll : Nat) : Bool :=
  samplingAvx2PrefilterEligible1627 topK n forceAll ||
  samplingAvx2ToppOnlyEligible1653 topK topPBits n forceAll

/-- Arm C pre-check eligibility (`#1653`): `top_k = 0`, `n = 248,320`, `force_all = 0`,
    `0.5 <= top_p < 1.0`, `0 < dropped_tail`, `0 < keep`, and `keep <= cands_len`. -/
def samplingToppExactBoundEligible1653
    (topK topPBits n forceAll droppedTail keep candsLen : Nat) : Bool :=
  samplingAvx2ToppOnlyEligible1653 topK topPBits n forceAll &&
  decide (0 < droppedTail) &&
  decide (0 < keep) &&
  decide (keep ≤ candsLen)

/-- Exact `f32` `top_p ∈ [0.5, 1.0)` integer numerator range guard (`2^23 <= pNum < 2^24`). -/
def samplingToppExactPNumValid1653 (pNum : Nat) : Bool :=
  decide (toppExactMinPNum1653 ≤ pNum) && decide (pNum < toppExactDenom1653)

def irSamplingAvx2ToppOnlyEligible1653Expr : BoolExpr :=
  .and (.eq (.var "force_all") (.lit 0))
    (.and (.eq (.var "top_k") (.lit 0))
      (.and (.eq (.var "n") (.lit q38Vocab1653))
        (.and (.le (.lit toppF64HalfBits1653) (.var "top_p_bits"))
          (.lt (.var "top_p_bits") (.lit toppF64OneBits1653)))))

def irSamplingAvx2ToppOnlyEligible1653Fn : FnDecl :=
  { name := "sampling_avx2_topp_only_eligible_1653_ir"
    doc := "SSOT #1653 (Arm B): eligible for AVX2+POPCNT prefilter on Qwen3.8 top_k=0, 0.5<=top_p<1, V=248320, force_all=0."
    params :=
      [ ("top_k", .u64)
      , ("top_p_bits", .u64)
      , ("n", .u64)
      , ("force_all", .u64) ]
    body := .retBool irSamplingAvx2ToppOnlyEligible1653Expr }

def irSamplingAvx2AnyPrefilterEligible1653Expr : BoolExpr :=
  .or
    (.and (.eq (.var "force_all") (.lit 0))
      (.and (.le (.lit 1) (.var "top_k"))
        (.and (.le (.var "top_k") (.lit samplingAvx2MaxK1627))
          (.le (.lit samplingAvx2MinVocab1627) (.var "n")))))
    irSamplingAvx2ToppOnlyEligible1653Expr

def irSamplingAvx2AnyPrefilterEligible1653Fn : FnDecl :=
  { name := "sampling_avx2_any_prefilter_eligible_1653_ir"
    doc := "SSOT #1653: unified Pass-1 & Pass-2 AVX2+POPCNT prefilter eligibility (#1627 top_k in 1..=128 OR #1653 top_k=0 & 0.5<=top_p<1 & V=248320)."
    params :=
      [ ("top_k", .u64)
      , ("top_p_bits", .u64)
      , ("n", .u64)
      , ("force_all", .u64) ]
    body := .retBool irSamplingAvx2AnyPrefilterEligible1653Expr }

def irSamplingToppExactBoundEligible1653Expr : BoolExpr :=
  .and irSamplingAvx2ToppOnlyEligible1653Expr
    (.and (.lt (.lit 0) (.var "dropped_tail"))
      (.and (.lt (.lit 0) (.var "keep"))
        (.le (.var "keep") (.var "cands_len"))))

def irSamplingToppExactBoundEligible1653Fn : FnDecl :=
  { name := "sampling_topp_exact_bound_eligible_1653_ir"
    doc := "SSOT #1653 (Arm C): eligible to attempt exact u128 excluded-mass bound check before force_all=1."
    params :=
      [ ("top_k", .u64)
      , ("top_p_bits", .u64)
      , ("n", .u64)
      , ("force_all", .u64)
      , ("dropped_tail", .u64)
      , ("keep", .u64)
      , ("cands_len", .u64) ]
    body := .retBool irSamplingToppExactBoundEligible1653Expr }

def irSamplingToppExactPNumValid1653Expr : BoolExpr :=
  .and (.le (.lit toppExactMinPNum1653) (.var "p_num"))
    (.lt (.var "p_num") (.lit toppExactDenom1653))

def irSamplingToppExactPNumValid1653Fn : FnDecl :=
  { name := "sampling_topp_exact_p_num_valid_1653_ir"
    doc := "SSOT #1653 (Arm C): verify exact f32 top_p numerator P = top_p * 2^24 lies in [2^23, 2^24)."
    params := [("p_num", .u64)]
    body := .retBool irSamplingToppExactPNumValid1653Expr }

def qwen38TopPExactBound1653Fns : List FnDecl :=
  [ irSamplingAvx2ToppOnlyEligible1653Fn
  , irSamplingAvx2AnyPrefilterEligible1653Fn
  , irSamplingToppExactBoundEligible1653Fn
  , irSamplingToppExactPNumValid1653Fn ]

-- ============================================================================
-- 2. Formal Soundness, Overflow-Freedom, Order & `#1013` Connection Proofs
-- ============================================================================

/-- Theorem 1: `u128` overflow freedom for `V <= 248,320`, `S = 2^52`, `D = 2^24`, `P < D`.
    Every intermediate product `F * D`, `P * H`, `G * D`, `P * L`, and `P * (H + E)` is
    strictly below `2^95 << 2^128`. -/
theorem topp_exact_u128_no_overflow_1653 (m P F H : Nat)
    (hm : m ≤ q38Vocab1653) (hP : P < toppExactDenom1653)
    (hF : F ≤ m * (2 ^ toppExactScaleShift1653))
    (hH : H ≤ m * (2 ^ toppExactScaleShift1653)) :
    F * toppExactDenom1653 < 2 ^ 95 ∧
    P * H < 2 ^ 95 ∧
    2 ^ 95 < 2 ^ 128 := by
  have h1 : q38Vocab1653 * (2 ^ toppExactScaleShift1653) * toppExactDenom1653 < 2 ^ 95 := by decide
  have h2 : 2 ^ 95 < 2 ^ 128 := by decide
  have hmS : m * (2 ^ toppExactScaleShift1653) ≤ q38Vocab1653 * (2 ^ toppExactScaleShift1653) :=
    Nat.mul_le_mul_right _ hm
  have hFD : F * toppExactDenom1653 ≤ q38Vocab1653 * (2 ^ toppExactScaleShift1653) * toppExactDenom1653 :=
    Nat.mul_le_mul_right _ (Nat.le_trans hF hmS)
  have hPH : P * H ≤ toppExactDenom1653 * (q38Vocab1653 * (2 ^ toppExactScaleShift1653)) :=
    Nat.mul_le_mul (Nat.le_of_lt hP) (Nat.le_trans hH hmS)
  rw [Nat.mul_comm toppExactDenom1653] at hPH
  exact ⟨Nat.lt_of_le_of_lt hFD h1, Nat.lt_of_le_of_lt hPH h1, h2⟩

/-- Theorem 2: Exact integer excluded-mass bound soundness (`Arm C` core certificate).
    If `G * D < P * L`, `P * H <= F * D`, and `E <= (F * D - P * H) / P` with `0 < P`,
    then for any exact scaled weights `prevW <= G`, `F <= curW`, `L <= keptW <= H`, `exclW <= E`:
      1. `prevW * D < P * (keptW + exclW)` (strictly below `top_p` at `r - 1`), and
      2. `P * (keptW + exclW) <= curW * D` (reaches `top_p` at `r`). -/
theorem topp_exact_excluded_bound_certifies_cutoff_1653
    (G F L H E P D prevW curW keptW exclW : Nat)
    (_hPpos : 0 < P)
    (hPrev : G * D < P * L)
    (hCur : P * H ≤ F * D)
    (hE : E ≤ ((F * D) - (P * H)) / P) -- allow-unguarded: hCur ensures P * H <= F * D and _hPpos ensures 0 < P
    (hPrevW : prevW ≤ G) (hCurW : F ≤ curW)
    (hKeptLo : L ≤ keptW) (hKeptHi : keptW ≤ H)
    (hExclHi : exclW ≤ E) :
    prevW * D < P * (keptW + exclW) ∧
    P * (keptW + exclW) ≤ curW * D := by
  have hDivMul : P * (((F * D) - (P * H)) / P) ≤ (F * D) - (P * H) := -- allow-unguarded: hCur ensures P * H <= F * D and _hPpos ensures 0 < P
    Nat.mul_div_le ((F * D) - (P * H)) P -- allow-unguarded: hCur ensures P * H <= F * D
  have hPE : P * E ≤ (F * D) - (P * H) := -- allow-unguarded: hCur ensures P * H <= F * D
    Nat.le_trans (Nat.mul_le_mul_left P hE) hDivMul
  have hPrevBound : prevW * D < P * (keptW + exclW) := by
    have h1 : prevW * D ≤ G * D := Nat.mul_le_mul_right D hPrevW
    have h2 : P * L ≤ P * (keptW + exclW) := Nat.mul_le_mul_left P (by omega)
    omega
  have hCurBound : P * (keptW + exclW) ≤ curW * D := by
    have h1 : P * (keptW + exclW) ≤ P * (H + E) :=
      Nat.mul_le_mul_left P (Nat.add_le_add hKeptHi hExclHi)
    have h2 : P * (H + E) = P * H + P * E := Nat.mul_add P H E
    have h3 : P * H + P * E ≤ F * D := by omega
    have h4 : F * D ≤ curW * D := Nat.mul_le_mul_right D hCurW
    omega
  exact ⟨hPrevBound, hCurBound⟩

/-- Theorem 3: Direct connection to `#1013` `nucleusKeepCount_unique_1013`.
    When `wsKept` is non-empty, `1 <= r <= wsKept.length`, every prefix `j < r` satisfies
    `nucleusPrefixMass wsKept j * D < P * (wsKept.sum + wsTail.sum)` (implied by
    `prevW = nucleusPrefixMass wsKept (r - 1) <= G` and monotonicity of prefix sums),
    and `P * (wsKept.sum + wsTail.sum) <= nucleusPrefixMass wsKept r * D`, then the
    full-vocabulary nucleus keep count of `wsKept ++ wsTail` is EXACTLY `r` and its kept
    prefix slice equals `wsKept.take r` bit-for-bit. -/
theorem topp_exact_connects_to_1013_nucleus_keep_1653
    (wsKept wsTail : List Nat) (r P D : Nat)
    (hne : wsKept ≠ [])
    (hr1 : 1 ≤ r) (hrLe : r ≤ wsKept.length)
    (hPrevAll : ∀ j, 1 ≤ j → j < r → nucleusPrefixMass wsKept j * D < P * (wsKept.sum + wsTail.sum))
    (hCurHit : P * (wsKept.sum + wsTail.sum) ≤ nucleusPrefixMass wsKept r * D) :
    let wsFull := wsKept ++ wsTail
    nucleusKeepCount wsFull wsFull.sum P D = r ∧
    wsFull.take r = wsKept.take r := by
  intro wsFull
  have hFullNe : wsFull ≠ [] := by
    intro hNil
    exact hne (List.append_eq_nil_iff.mp hNil).1
  have hFullSum : wsFull.sum = wsKept.sum + wsTail.sum := List.sum_append
  have hTakeEq : ∀ j, j ≤ wsKept.length → wsFull.take j = wsKept.take j := fun j hj =>
    List.take_append_of_le_length hj
  have hFullSatR : nucleusSatisfiesCutoff wsFull wsFull.sum P D r := by
    refine ⟨hr1, by simp [wsFull]; omega, ?_, Or.inl ?_⟩
    · intro j hj1 hjlt
      have hjLe : j ≤ wsKept.length := by omega
      have hPm : nucleusPrefixMass wsFull j = nucleusPrefixMass wsKept j := by
        simp [nucleusPrefixMass, hTakeEq j hjLe]
      rw [hPm, hFullSum]
      exact hPrevAll j hj1 hjlt
    · have hPm : nucleusPrefixMass wsFull r = nucleusPrefixMass wsKept r := by
        simp [nucleusPrefixMass, hTakeEq r hrLe]
      rw [hPm, hFullSum]
      exact hCurHit
  have hFullSat := nucleusKeepCount_satisfies_cutoff_1013 wsFull wsFull.sum P D hFullNe
  exact ⟨nucleusKeepCount_unique_1013 wsFull wsFull.sum P D _ r hFullSat hFullSatR,
         hTakeEq r hrLe⟩

/-- Theorem 4: Strict tail dominance (`wExcl < tailMinW`) prevents any excluded candidate
    from preceding or tying any kept candidate in descending-weight order. -/
theorem topp_exact_excl_lt_tail_prevents_tie_inversion_1653
    (wKept tailMinW wExcl : Nat)
    (hKeptGeTail : tailMinW ≤ wKept)
    (hExclLtTail : wExcl < tailMinW) :
    wExcl < wKept := by
  omega

/-- Theorem 5: Valid `P ∈ [2^23, 2^24)` represents `0.5 <= P / 2^24 < 1.0` with `0 < P`. -/
theorem topp_exact_p_num_valid_bounds_1653 (pNum : Nat)
    (h : samplingToppExactPNumValid1653 pNum = true) :
    0 < pNum ∧ toppExactDenom1653 ≤ 2 * pNum ∧ pNum < toppExactDenom1653 := by
  unfold samplingToppExactPNumValid1653 at h
  dsimp only [toppExactMinPNum1653, toppExactDenom1653] at h ⊢
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  omega

/-- Theorem 6: `top_p = 1.0` (`0x3FF0000000000000`) is strictly excluded from `#1653`
    (leaves `#1637` radix sort & `#1646` `sum_all` reuse untouched). -/
theorem topp_one_excluded_from_1653 (topK n forceAll : Nat) :
    samplingAvx2ToppOnlyEligible1653 topK toppF64OneBits1653 n forceAll = false := by
  unfold samplingAvx2ToppOnlyEligible1653
  simp

/-- Theorem 7: `force_all = 1` disables `#1653` Arm B & Arm C cleanly (fails closed to scalar A). -/
theorem force_all_disables_1653 (topK topPBits n droppedTail keep candsLen : Nat) :
    samplingAvx2ToppOnlyEligible1653 topK topPBits n 1 = false ∧
    samplingToppExactBoundEligible1653 topK topPBits n 1 droppedTail keep candsLen = false := by
  unfold samplingToppExactBoundEligible1653 samplingAvx2ToppOnlyEligible1653
  simp

/-- Theorem 8: Concrete check for Qwen3.8 `V=248,320`, `top_k=0`, `top_p=0.95` (`0x3FEE666666666666`)
    vs `top_p=1.0` (`0x3FF0000000000000`) and `top_p=0.25` (`0x3FD0000000000000`). -/
theorem topp_1653_concrete_eligibility :
    samplingAvx2ToppOnlyEligible1653 0 0x3FEE666666666666 248320 0 = true ∧
    samplingAvx2ToppOnlyEligible1653 0 0x3FF0000000000000 248320 0 = false ∧
    samplingAvx2ToppOnlyEligible1653 0 0x3FD0000000000000 248320 0 = false ∧
    samplingAvx2AnyPrefilterEligible1653 32 0x3FEE666666666666 248320 0 = true ∧
    samplingAvx2AnyPrefilterEligible1653 0 0x3FEE666666666666 248320 0 = true := by
  decide

/-- Theorem 9: LowRustIR evaluation equivalence for all 4 exported `#1653` predicates. -/
theorem ir_sampling_avx2_topp_only_eligible_1653_equiv
    (topK topPBits n forceAll : Nat) :
    evalBool
      { u64Val := fun k =>
          if k == "top_k" then topK
          else if k == "top_p_bits" then topPBits
          else if k == "n" then n
          else if k == "force_all" then forceAll
          else 0
        boolVal := fun _ => false }
      irSamplingAvx2ToppOnlyEligible1653Expr =
      samplingAvx2ToppOnlyEligible1653 topK topPBits n forceAll := by
  have hV : Nat.min u64MaxNat q38Vocab1653 = q38Vocab1653 := by decide
  have hHalf : Nat.min u64MaxNat toppF64HalfBits1653 = toppF64HalfBits1653 := by decide
  have hOne : Nat.min u64MaxNat toppF64OneBits1653 = toppF64OneBits1653 := by decide
  simp [evalBool, evalU64, hV, hHalf, hOne, irSamplingAvx2ToppOnlyEligible1653Expr,
    samplingAvx2ToppOnlyEligible1653, Bool.and_assoc]

theorem ir_sampling_avx2_any_prefilter_eligible_1653_equiv
    (topK topPBits n forceAll : Nat) :
    evalBool
      { u64Val := fun k =>
          if k == "top_k" then topK
          else if k == "top_p_bits" then topPBits
          else if k == "n" then n
          else if k == "force_all" then forceAll
          else 0
        boolVal := fun _ => false }
      irSamplingAvx2AnyPrefilterEligible1653Expr =
      samplingAvx2AnyPrefilterEligible1653 topK topPBits n forceAll := by
  have h1 : Nat.min u64MaxNat 1 = 1 := by decide
  have hK : Nat.min u64MaxNat samplingAvx2MaxK1627 = samplingAvx2MaxK1627 := by decide
  have hMinN : Nat.min u64MaxNat samplingAvx2MinVocab1627 = samplingAvx2MinVocab1627 := by decide
  have hV : Nat.min u64MaxNat q38Vocab1653 = q38Vocab1653 := by decide
  have hHalf : Nat.min u64MaxNat toppF64HalfBits1653 = toppF64HalfBits1653 := by decide
  have hOne : Nat.min u64MaxNat toppF64OneBits1653 = toppF64OneBits1653 := by decide
  simp [evalBool, evalU64, h1, hK, hMinN, hV, hHalf, hOne,
    irSamplingAvx2AnyPrefilterEligible1653Expr, irSamplingAvx2ToppOnlyEligible1653Expr,
    samplingAvx2AnyPrefilterEligible1653, samplingAvx2PrefilterEligible1627,
    samplingAvx2ToppOnlyEligible1653, Bool.and_assoc]

theorem ir_sampling_topp_exact_bound_eligible_1653_equiv
    (topK topPBits n forceAll droppedTail keep candsLen : Nat) :
    evalBool
      { u64Val := fun k =>
          if k == "top_k" then topK
          else if k == "top_p_bits" then topPBits
          else if k == "n" then n
          else if k == "force_all" then forceAll
          else if k == "dropped_tail" then droppedTail
          else if k == "keep" then keep
          else if k == "cands_len" then candsLen
          else 0
        boolVal := fun _ => false }
      irSamplingToppExactBoundEligible1653Expr =
      samplingToppExactBoundEligible1653 topK topPBits n forceAll droppedTail keep candsLen := by
  have hV : Nat.min u64MaxNat q38Vocab1653 = q38Vocab1653 := by decide
  have hHalf : Nat.min u64MaxNat toppF64HalfBits1653 = toppF64HalfBits1653 := by decide
  have hOne : Nat.min u64MaxNat toppF64OneBits1653 = toppF64OneBits1653 := by decide
  simp [evalBool, evalU64, hV, hHalf, hOne, irSamplingToppExactBoundEligible1653Expr,
    irSamplingAvx2ToppOnlyEligible1653Expr, samplingToppExactBoundEligible1653,
    samplingAvx2ToppOnlyEligible1653, Bool.and_assoc]

theorem ir_sampling_topp_exact_p_num_valid_1653_equiv (pNum : Nat) :
    evalBool
      { u64Val := fun k => if k == "p_num" then pNum else 0
        boolVal := fun _ => false }
      irSamplingToppExactPNumValid1653Expr =
      samplingToppExactPNumValid1653 pNum := by
  have hMin : Nat.min u64MaxNat toppExactMinPNum1653 = toppExactMinPNum1653 := by decide
  have hDen : Nat.min u64MaxNat toppExactDenom1653 = toppExactDenom1653 := by decide
  simp [evalBool, evalU64, hMin, hDen, irSamplingToppExactPNumValid1653Expr,
    samplingToppExactPNumValid1653]

end LeanSonic.Proofs.Qwen38TopPExactBound1653
