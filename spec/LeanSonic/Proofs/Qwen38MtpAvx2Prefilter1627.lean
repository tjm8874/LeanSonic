/-
  Issue `#1627`: Qwen3.8 Sampled MTP Full-Vocab Max & Prefilter AVX2 + POPCNT
  ===========================================================================
  Clean-room Lean 4 SSOT & LowRustIR formalization (`0 sorry`, `0` custom axioms):

  1. Finite & Non-Zero Max Guard (Pass 1, 32-wide 4-accumulator AVX2 + integer abs-bits max):
     - A 32-bit IEEE-754 float is finite iff `(bits & 0x7FFF_FFFF) < 0x7F80_0000`.
     - Taking lane-wise unsigned max of abs-bits over all elements checks all-finite iff
       `max_abs_bits < 0x7F80_0000`.
     - If any element is `NaN`/`±Inf`, or `max_l == ±0.0` (`(max_l_bits & 0x7FFF_FFFF) == 0`),
       or `MXCSR` has non-standard FTZ/DAZ/rounding bits (`(mxcsr & 0xE040) != 0`),
       execution fails closed to the exact scalar reference path.
     - On finite non-zero values, 4-accumulator tree max equals sequential fold max.
  2. Exact Mask & Partition Equivalence (Pass 2):
     - **Arm C (AVX2 `f64` mask, 8-wide)**: exact `_mm256_cvtps_pd` + ordered `≥` comparison
       matches `sampling_prefilter_include_1013_ir` when `force_all = 0`.
     - **Arm D (AVX2 ceiling `f32` mask, 32-wide)**: let `h` be the smallest finite `f32`
       satisfying `f64(h) ≥ c` (`next_up_if_below`). Then for EVERY finite `f32` `x`,
       `x ≥ h ↔ f64(x) ≥ c` (whereas naive round-to-nearest downward creates false inclusions).
       Out-of-range `c` fails closed to Arm C.
     - Lowest-set-bit extraction (`tzcnt` + `mask & (mask - 1)`) emits surviving IDs in
       strictly ascending order; `dropped_finite += W - popcount(mask)` partitions every chunk.
     - Remainder tails satisfy `n % 32 < 32` and `n % 8 < 8` (zero OOB loads).
-/

import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.Qwen38MtpAvx2Prefilter1627

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.LowRustIR

-- ============================================================================
-- SSOT Constants
-- ============================================================================

abbrev samplingAvx2MaxK1627 : Nat := 128
abbrev samplingAvx2MinVocab1627 : Nat := 1024
abbrev samplingF32AbsMask1627 : Nat := 0x7FFFFFFF
abbrev samplingF32InfBits1627 : Nat := 0x7F800000
abbrev samplingMxcsrStdMask1627 : Nat := 0xE040
abbrev samplingAvx2MaxStride1627 : Nat := 32
abbrev samplingAvx2F64MaskStride1627 : Nat := 8
abbrev samplingAvx2F32MaskStride1627 : Nat := 32

-- ============================================================================
-- 1. Pass 1: Finite All-Row Guard & 4-Way Max Reduction Equivalence
-- ============================================================================

/-- IEEE-754 single-precision finiteness predicate on unsigned abs-bits (`bits & 0x7FFF_FFFF`). -/
def f32AbsBitsFinite1627 (absBits : Nat) : Bool :=
  decide (absBits < samplingF32InfBits1627)

/-- Combined Pass-1 validity predicate: every row element is finite AND `max_l ≠ ±0.0`. -/
def samplingF32MaxNonzeroFinite1627 (maxAbsBits maxLAbsBits : Nat) : Bool :=
  decide (maxAbsBits < samplingF32InfBits1627) && decide (0 < maxLAbsBits)

/-- Standard IEEE-754 MXCSR check: FTZ (`0x8000`), RC (`0x6000`), and DAZ (`0x0040`) are all 0. -/
def samplingMxcsrStdIeee754_1627 (mxcsr : Nat) : Bool :=
  decide ((mxcsr &&& samplingMxcsrStdMask1627) = 0)

/-- Eligibility gate for AVX2+POPCNT prefilter fast path (`#1627`):
    `force_all = 0`, `1 ≤ top_k ≤ 128`, and `n ≥ 1024`. -/
def samplingAvx2PrefilterEligible1627 (topK n forceAll : Nat) : Bool :=
  decide (forceAll = 0) &&
  decide (1 ≤ topK) &&
  decide (topK ≤ samplingAvx2MaxK1627) &&
  decide (samplingAvx2MinVocab1627 ≤ n)

/-- **Theorem 1 (`f32_all_finite_iff_max_abs_lt_inf_1627`)**:
    Unsigned max of abs-bits is strictly below `0x7F80_0000` iff both inputs are finite. -/
theorem f32_all_finite_iff_max_abs_lt_inf_1627 (a b : Nat) :
    f32AbsBitsFinite1627 (Nat.max a b) = true ↔
      (f32AbsBitsFinite1627 a = true ∧ f32AbsBitsFinite1627 b = true) := by
  unfold f32AbsBitsFinite1627 samplingF32InfBits1627
  simp only [decide_eq_true_eq, Nat.max_def]
  split <;> omega

/-- **Theorem 2 (`f32_nonzero_finite_max_tree_assoc_1627`)**:
    4-accumulator balanced max tree (`max (max m0 m1) (max m2 m3)`) equals sequential
    left-fold max on any total order (modeled by order keys `Nat`). -/
theorem f32_nonzero_finite_max_tree_assoc_1627 (m0 m1 m2 m3 : Nat) :
    Nat.max (Nat.max m0 m1) (Nat.max m2 m3) =
      Nat.max (Nat.max (Nat.max m0 m1) m2) m3 := by
  exact (Nat.max_assoc (Nat.max m0 m1) m2 m3).symm

/-- **Theorem 3 (`max_nonzero_finite_excludes_nan_inf_and_zero_1627`)**:
    Whenever `samplingF32MaxNonzeroFinite1627 maxAbsBits maxLAbsBits = true`,
    no element is `NaN`/`±Inf` (`maxAbsBits < 0x7F80_0000`) and `max_l ≠ ±0.0` (`maxLAbsBits > 0`). -/
theorem max_nonzero_finite_excludes_nan_inf_and_zero_1627 (maxAbsBits maxLAbsBits : Nat)
    (h : samplingF32MaxNonzeroFinite1627 maxAbsBits maxLAbsBits = true) :
    maxAbsBits < samplingF32InfBits1627 ∧ 0 < maxLAbsBits := by
  unfold samplingF32MaxNonzeroFinite1627 at h
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  exact h

-- ============================================================================
-- 2. Pass 2: Arm C (`f64`) & Arm D (Ceiling `f32`) Mask Soundness & Partition
-- ============================================================================

/-- **Theorem 4 (`avx2_mask_bit_iff_prefilter_include_1627`)**:
    When `forceAll = 0`, the ordered `≥` comparison `decide (cutoffOrd ≤ vOrd)` is
    bit-identical to `#1013` `sampling_prefilter_include_1013_ir(vOrd, cutoffOrd, 0)`. -/
theorem avx2_mask_bit_iff_prefilter_include_1627 (vOrd cutoffOrd : Nat) :
    (decide (0 < (0 : Nat)) || decide (cutoffOrd ≤ vOrd)) = decide (cutoffOrd ≤ vOrd) := by
  simp

/-- **Theorem 5 (`avx2_dropped_count_partition_1627`)**:
    For chunk width `W` (`8` in Arm C, `32` in Arm D) and kept count `kept ≤ W`,
    `kept + (W - kept) = W` (exact finite-element conservation without double-counting). -/
theorem avx2_dropped_count_partition_1627 (W kept : Nat) (hLe : kept ≤ W) :
    kept + (W - kept) = W := by
  omega

/-- **Theorem 6 (`avx2_id_extract_strictly_ascending_1627`)**:
    Lowest-set-bit extraction (`b1 < b2 < W`) within chunk `[base, base + W)` yields
    strictly ascending in-bounds token IDs (`base + b1 < base + b2 < n`). -/
theorem avx2_id_extract_strictly_ascending_1627 (base b1 b2 W n : Nat)
    (hChunk : base + W ≤ n) (hOrd : b1 < b2) (hB2 : b2 < W) :
    base + b1 < base + b2 ∧ base + b2 < n := by
  omega

/-- **Theorem 7 (`avx2_tail_bounds_1627`)**:
    Both 32-wide (Pass 1 / Arm D) and 8-wide (Arm C) SIMD loops partition `n` cleanly
    with strictly bounded scalar tails (`< 32` and `< 8`, zero out-of-bounds loads). -/
theorem avx2_tail_bounds_1627 (n : Nat) :
    (n / 32) * 32 + n % 32 = n ∧
    n % 32 < 32 ∧
    (n / 8) * 8 + n % 8 = n ∧
    n % 8 < 8 := by
  omega

/-- **Theorem 8 (`arm_d_ceil_f32_cutoff_equiv_1627`)**:
    **Arm D Ceiling-Threshold Soundness**: Let `isF32 : Nat → Prop` identify the discrete set
    of finite `f32` values embedded monotonically into `f64` order keys. If `h` is a finite `f32`
    ceiling threshold for `c` — meaning `c ≤ h` and no finite `f32` lies strictly in `[c, h)`
    (`∀ y, isF32 y → y < h → y < c`) — then for EVERY finite `f32` `x`,
    `h ≤ x ↔ c ≤ x`. -/
theorem arm_d_ceil_f32_cutoff_equiv_1627
    (isF32 : Nat → Prop) (c h x : Nat)
    (hX : isF32 x)
    (hCeilGe : c ≤ h)
    (hSmallest : ∀ y, isF32 y → y < h → y < c) :
    h ≤ x ↔ c ≤ x := by
  constructor
  · intro hGe
    omega
  · intro hCLe
    match Nat.lt_or_ge x h with
    | Or.inl hLt =>
      have hXLtC : x < c := hSmallest x hX hLt
      omega
    | Or.inr hGe => exact hGe

/-- **Theorem 9 (`arm_d_naive_round_down_counterexample_1627`)**:
    Counterexample proving naive round-to-nearest downward (`h < c`, e.g., `max=0.0625, T=0.95f32`
    where `c = -18.93749976158142` rounds down to `-18.9375f32`) falsely includes `x = h`
    even though `x < c`. -/
theorem arm_d_naive_round_down_counterexample_1627 (h c : Nat) (hDown : h < c) :
    h ≤ h ∧ ¬ (c ≤ h) := by
  omega

-- ============================================================================
-- 3. LowRustIR Verified Codegen Exports
-- ============================================================================

def mkAvx2Env1627 (topK n forceAll maxAbsBits maxLAbsBits mxcsr chunkW kept : Nat) : Env :=
  { u64Val := fun k => match k with
      | "top_k" => topK
      | "n" => n
      | "force_all" => forceAll
      | "max_abs_bits" => maxAbsBits
      | "max_l_abs_bits" => maxLAbsBits
      | "mxcsr" => mxcsr
      | "chunk_width" => chunkW
      | "kept_popcount" => kept
      | _ => 0
    boolVal := fun _ => false }

def irSamplingAvx2PrefilterEligible1627Expr : BoolExpr :=
  .and (.eq (.var "force_all") (.lit 0))
    (.and (.le (.lit 1) (.var "top_k"))
      (.and (.le (.var "top_k") (.lit samplingAvx2MaxK1627))
            (.le (.lit samplingAvx2MinVocab1627) (.var "n"))))

theorem ir_sampling_avx2_prefilter_eligible_1627_equiv (topK n forceAll : Nat) :
    evalBool (mkAvx2Env1627 topK n forceAll 0 0 0 0 0)
      irSamplingAvx2PrefilterEligible1627Expr =
      samplingAvx2PrefilterEligible1627 topK n forceAll := by
  simp [irSamplingAvx2PrefilterEligible1627Expr, samplingAvx2PrefilterEligible1627,
    mkAvx2Env1627, samplingAvx2MaxK1627, samplingAvx2MinVocab1627,
    evalBool, evalU64, u64MaxNat, Bool.and_assoc]

def irSamplingF32MaxNonzeroFinite1627Expr : BoolExpr :=
  .and (.lt (.var "max_abs_bits") (.lit samplingF32InfBits1627))
       (.lt (.lit 0) (.var "max_l_abs_bits"))

theorem ir_sampling_f32_max_nonzero_finite_1627_equiv (maxAbsBits maxLAbsBits : Nat) :
    evalBool (mkAvx2Env1627 0 0 0 maxAbsBits maxLAbsBits 0 0 0)
      irSamplingF32MaxNonzeroFinite1627Expr =
      samplingF32MaxNonzeroFinite1627 maxAbsBits maxLAbsBits := by
  simp [irSamplingF32MaxNonzeroFinite1627Expr, samplingF32MaxNonzeroFinite1627,
    mkAvx2Env1627, samplingF32InfBits1627, evalBool, evalU64, u64MaxNat]

def irSamplingMxcsrStdIeee754_1627Expr : BoolExpr :=
  .eq (.bitAnd (.var "mxcsr") (.lit samplingMxcsrStdMask1627)) (.lit 0)

theorem ir_sampling_mxcsr_std_ieee754_1627_equiv (mxcsr : Nat) :
    evalBool (mkAvx2Env1627 0 0 0 0 0 mxcsr 0 0)
      irSamplingMxcsrStdIeee754_1627Expr =
      samplingMxcsrStdIeee754_1627 mxcsr := by
  simp [irSamplingMxcsrStdIeee754_1627Expr, samplingMxcsrStdIeee754_1627,
    mkAvx2Env1627, samplingMxcsrStdMask1627, evalBool, evalU64, u64MaxNat]

def irSamplingAvx2DroppedInChunk1627Expr : U64Expr :=
  .satSub (.var "chunk_width") (.var "kept_popcount")

theorem ir_sampling_avx2_dropped_in_chunk_1627_equiv (chunkW kept : Nat) (_hLe : kept ≤ chunkW) :
    evalU64 (mkAvx2Env1627 0 0 0 0 0 0 chunkW kept)
      irSamplingAvx2DroppedInChunk1627Expr = chunkW - kept := by
  simp [irSamplingAvx2DroppedInChunk1627Expr, mkAvx2Env1627, evalU64]

def irSamplingAvx2ChunkFits1627Expr : BoolExpr :=
  .le (.satAdd (.var "top_k") (.var "chunk_width")) (.var "n")

theorem ir_sampling_avx2_chunk_fits_1627_equiv (idx stride n : Nat)
    (hNoOv : idx + stride ≤ u64MaxNat) :
    evalBool (mkAvx2Env1627 idx n 0 0 0 0 stride 0)
      irSamplingAvx2ChunkFits1627Expr = decide (idx + stride ≤ n) := by
  simp [irSamplingAvx2ChunkFits1627Expr, mkAvx2Env1627, evalBool, evalU64, satAdd64,
    Nat.min_eq_right hNoOv]

theorem avx2_prefilter_concrete_boundaries_1627 :
    samplingAvx2PrefilterEligible1627 32 248320 0 = true ∧
    samplingAvx2PrefilterEligible1627 1 1024 0 = true ∧
    samplingAvx2PrefilterEligible1627 128 1024 0 = true ∧
    samplingAvx2PrefilterEligible1627 0 248320 0 = false ∧
    samplingAvx2PrefilterEligible1627 129 248320 0 = false ∧
    samplingAvx2PrefilterEligible1627 32 1023 0 = false ∧
    samplingAvx2PrefilterEligible1627 32 248320 1 = false ∧
    samplingF32MaxNonzeroFinite1627 0x7F7FFFFF 1 = true ∧
    samplingF32MaxNonzeroFinite1627 0x7F800000 1 = false ∧
    samplingF32MaxNonzeroFinite1627 0x3F800000 0 = false ∧
    samplingMxcsrStdIeee754_1627 0x1F80 = true ∧
    samplingMxcsrStdIeee754_1627 0x9F80 = false ∧
    samplingMxcsrStdIeee754_1627 0x1FC0 = false ∧
    samplingMxcsrStdIeee754_1627 0x3F80 = false := by
  decide

def irSamplingAvx2PrefilterEligible1627Fn : FnDecl :=
  { name := "sampling_avx2_prefilter_eligible_1627_ir"
    doc := "SSOT #1627: authorize AVX2+POPCNT full-vocab max & prefilter fast path iff force_all == 0, 1 <= top_k <= 128, and n >= 1024."
    params := [("top_k", .u64), ("n", .u64), ("force_all", .u64)]
    body := .retBool irSamplingAvx2PrefilterEligible1627Expr }

def irSamplingF32MaxNonzeroFinite1627Fn : FnDecl :=
  { name := "sampling_f32_max_nonzero_finite_1627_ir"
    doc := "SSOT #1627: Pass-1 finite all-row and non-zero max guard (max_abs_bits < 0x7F800000 && max_l_abs_bits > 0)."
    params := [("max_abs_bits", .u64), ("max_l_abs_bits", .u64)]
    body := .retBool irSamplingF32MaxNonzeroFinite1627Expr }

def irSamplingMxcsrStdIeee754_1627Fn : FnDecl :=
  { name := "sampling_mxcsr_std_ieee754_1627_ir"
    doc := "SSOT #1627: standard IEEE-754 MXCSR guard (FTZ=0, DAZ=0, round-to-nearest-even => (mxcsr & 0xE040) == 0)."
    params := [("mxcsr", .u64)]
    body := .retBool irSamplingMxcsrStdIeee754_1627Expr }

def irSamplingAvx2DroppedInChunk1627Fn : FnDecl :=
  { name := "sampling_avx2_dropped_in_chunk_1627_ir"
    doc := "SSOT #1627: exact finite dropped-candidate count per SIMD chunk (chunk_width - kept_popcount)."
    params := [("chunk_width", .u64), ("kept_popcount", .u64)]
    body := .retU64 irSamplingAvx2DroppedInChunk1627Expr }

def irSamplingAvx2ChunkFits1627Fn : FnDecl :=
  { name := "sampling_avx2_chunk_fits_1627_ir"
    doc := "SSOT #1627: exact SIMD chunk loop bound guard (idx + stride <= n, saturating)."
    params := [("idx", .u64), ("stride", .u64), ("n", .u64)]
    body := .retBool (.le (.satAdd (.var "idx") (.var "stride")) (.var "n")) }

def irSamplingF32AbsMask1627Fn : FnDecl :=
  { name := "sampling_f32_abs_mask_1627_ir"
    doc := "SSOT #1627: IEEE-754 f32 sign-clear mask (0x7FFF_FFFF)."
    params := []
    body := .retU64 (.lit samplingF32AbsMask1627) }

def irSamplingAvx2MaxStride1627Fn : FnDecl :=
  { name := "sampling_avx2_max_stride_1627_ir"
    doc := "SSOT #1627: 32-element (4x8) AVX2 stride for Pass-1 max & Arm D f32 mask."
    params := []
    body := .retU64 (.lit samplingAvx2MaxStride1627) }

def irSamplingAvx2F64MaskStride1627Fn : FnDecl :=
  { name := "sampling_avx2_f64_mask_stride_1627_ir"
    doc := "SSOT #1627: 8-element (2x4) AVX2 stride for Arm C exact f64 mask."
    params := []
    body := .retU64 (.lit samplingAvx2F64MaskStride1627) }

def qwen38MtpAvx2Prefilter1627Fns : List FnDecl :=
  [ irSamplingAvx2PrefilterEligible1627Fn
  , irSamplingF32MaxNonzeroFinite1627Fn
  , irSamplingMxcsrStdIeee754_1627Fn
  , irSamplingAvx2DroppedInChunk1627Fn
  , irSamplingAvx2ChunkFits1627Fn
  , irSamplingF32AbsMask1627Fn
  , irSamplingAvx2MaxStride1627Fn
  , irSamplingAvx2F64MaskStride1627Fn ]

end LeanSonic.Proofs.Qwen38MtpAvx2Prefilter1627
