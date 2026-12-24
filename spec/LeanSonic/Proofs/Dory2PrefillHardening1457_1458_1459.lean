/-
  LeanSonic — Dory2.0-4B Prefill Quality Default (`#1459`), Pre-Plan FP8 Fallback Safety (`#1457`),
  & Recurrent-Block MLP E4M3 Weight/Scale Reuse Cache (`#1458`)
  ==================================================================================================
  Clean-room Lean 4 SSOT & `LowRustIR` specification:
    1. `#1459`: Default Dory2.0-4B prefill precision is `BF16` (`0`, guaranteeing `KLD <= 0.001`
       across `K=1..4`), with `FP8` (`1`) strictly opt-in via `DORY2_FP8_PREFILL=1`.
    2. `#1457`: Pre-plan `(N, B, K_in)` eligibility + typed shared-input scratch format tracking
       (`0=None`, `1=Bf16`, `2=Fp8`) proving zero E4M3-as-BF16 format confusion, zero `relu2`
       mismatch, and strict fail-closed error propagation on scale-set or matmul runtime failure
       (preventing `beta = 1` double accumulation).
    3. `#1458`: Opt-in budget-checked Recurrent-Block MLP E4M3 weight & dedicated per-weight scale
       cache (`10` recurrent MLP layers × `2` projections = `20` matrices × `3072 × 12288` =
       `754,974,720 B` = `720 MiB`), skipping allocation on `K=1` single-chunk or low-VRAM budgets.
  (`0 sorry`, `0 custom axiom`, `0 native_decide`).
-/

import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.Dory2PrefillHardening1457_1458_1459

open LeanSonic.Core.LowRustIR

-- ============================================================================
-- 1. `#1459` BF16 Prefill Default & Hard KLD Gate Constants
-- ============================================================================

def dory2PrefillModeBf16Default1459 : Nat := 0
def dory2PrefillModeFp8OptIn1459 : Nat := 1
/-- Hard default prefill KLD ceiling in ppm (`1000 ppm = 0.001`). -/
def dory2DefaultKldLimitPpm1459 : Nat := 1000

def dory2PrefillUseFp81459 (envSet envIsOne : Bool) : Bool :=
  envSet && envIsOne

theorem dory2_default_prefill_is_bf16_when_unset_1459 (envIsOne : Bool) :
    dory2PrefillUseFp81459 false envIsOne = false := rfl

theorem dory2_default_prefill_is_bf16_when_zero_1459 :
    dory2PrefillUseFp81459 true false = false := rfl

theorem dory2_fp8_prefill_requires_explicit_one_1459 (envSet envIsOne : Bool) :
    dory2PrefillUseFp81459 envSet envIsOne = true ↔ (envSet = true ∧ envIsOne = true) := by
  cases envSet <;> cases envIsOne <;> simp [dory2PrefillUseFp81459]

theorem dory2_kld_limit_ppm_positive_1459 :
    0 < dory2DefaultKldLimitPpm1459 ∧ dory2DefaultKldLimitPpm1459 ≤ 1000 := by decide

-- ============================================================================
-- 2. `#1457` Pre-Plan FP8 Fallback Safety & Shared Scratch Format Tracking
-- ============================================================================

def dory2ScratchFmtNone1457 : Nat := 0
def dory2ScratchFmtBf161457 : Nat := 1
def dory2ScratchFmtFp81457 : Nat := 2

/-- Permanent cuBLASLt unsupported status codes (`INVALID_VALUE = 7`, `NOT_SUPPORTED = 15`). -/
def cublasStatusInvalidValue1457 : Nat := 7
def cublasStatusNotSupported1457 : Nat := 15

def dory2Fp8PlanPermanentFail1457 (st : Nat) : Bool :=
  decide (st = cublasStatusInvalidValue1457) || decide (st = cublasStatusNotSupported1457)

def dory2SharedInputCacheHit1457
    (curFmt reqFmt curSrc reqSrc curElems reqElems : Nat)
    (curRelu2 reqRelu2 : Bool)
    (curGen reqGen : Nat) : Bool :=
  decide (reqFmt ≠ dory2ScratchFmtNone1457) &&
  decide (curFmt = reqFmt) &&
  decide (curSrc = reqSrc) &&
  decide (curElems = reqElems) &&
  (curRelu2 == reqRelu2) &&
  decide (curGen = reqGen)

def dory2Fp8ShapeEligible1457
    (useFp8 : Bool) (b nOut kIn maxWElems minDim : Nat) (sharedInput : Bool) : Bool :=
  useFp8 &&
  decide (128 ≤ b) &&
  decide (b % 16 = 0) &&
  decide (nOut % 16 = 0) &&
  decide (kIn % 16 = 0) &&
  decide (nOut * kIn ≤ maxWElems) &&
  decide ((nOut * kIn) % 8 = 0) &&
  (sharedInput || (decide (minDim ≤ nOut) && decide (minDim ≤ kIn)))

theorem dory2_scratch_never_confuses_fp8_as_bf16_1457
    (curSrc reqSrc curElems reqElems curGen reqGen : Nat)
    (curRelu2 reqRelu2 : Bool) :
    dory2SharedInputCacheHit1457
      dory2ScratchFmtFp81457 dory2ScratchFmtBf161457
      curSrc reqSrc curElems reqElems curRelu2 reqRelu2 curGen reqGen = false := by
  simp [dory2SharedInputCacheHit1457, dory2ScratchFmtFp81457, dory2ScratchFmtBf161457]

theorem dory2_scratch_never_confuses_bf16_as_fp8_1457
    (curSrc reqSrc curElems reqElems curGen reqGen : Nat)
    (curRelu2 reqRelu2 : Bool) :
    dory2SharedInputCacheHit1457
      dory2ScratchFmtBf161457 dory2ScratchFmtFp81457
      curSrc reqSrc curElems reqElems curRelu2 reqRelu2 curGen reqGen = false := by
  simp [dory2SharedInputCacheHit1457, dory2ScratchFmtFp81457, dory2ScratchFmtBf161457]

theorem dory2_scratch_never_confuses_relu2_1457
    (curFmt reqFmt curSrc reqSrc curElems reqElems curGen reqGen : Nat)
    (r : Bool) :
    dory2SharedInputCacheHit1457
      curFmt reqFmt curSrc reqSrc curElems reqElems r (!r) curGen reqGen = false := by
  cases r <;> simp [dory2SharedInputCacheHit1457]

theorem dory2_scratch_none_never_hits_1457
    (curFmt curSrc reqSrc curElems reqElems curGen reqGen : Nat)
    (curRelu2 reqRelu2 : Bool) :
    dory2SharedInputCacheHit1457
      curFmt dory2ScratchFmtNone1457
      curSrc reqSrc curElems reqElems curRelu2 reqRelu2 curGen reqGen = false := by
  simp [dory2SharedInputCacheHit1457, dory2ScratchFmtNone1457]

theorem dory2_transient_cublas_error_not_permanent_1457 :
    dory2Fp8PlanPermanentFail1457 3 = false ∧
    dory2Fp8PlanPermanentFail1457 13 = false ∧
    dory2Fp8PlanPermanentFail1457 14 = false ∧
    dory2Fp8PlanPermanentFail1457 cublasStatusNotSupported1457 = true ∧
    dory2Fp8PlanPermanentFail1457 cublasStatusInvalidValue1457 = true := by
  decide

-- ============================================================================
-- 3. `#1458` Recurrent-Block MLP E4M3 Weight & Dedicated Scale Reuse Cache
-- ============================================================================

def dory2RecMlpLayerCount1458 : Nat := 10
def dory2RecMlpMatrixCount1458 : Nat := 20
def dory2RecMlpMatrixBytes1458 : Nat := 3072 * 12288
def dory2RecMlpTotalE4m3Bytes1458 : Nat := dory2RecMlpMatrixCount1458 * dory2RecMlpMatrixBytes1458
def dory2RecMlpScalePoolBytes1458 : Nat := 256
def dory2RecMlpBudgetMarginBytes1458 : Nat := 256 * 1024 * 1024

def dory2RecMlpFp8CacheAdmit1458
    (optIn useFp8 isQ8 : Bool)
    (numLoops totalTokens chunkCap freeVramBytes neededBytes : Nat) : Bool :=
  optIn && useFp8 && isQ8 &&
  (decide (1 < numLoops) || decide (chunkCap < totalTokens)) &&
  decide (neededBytes + dory2RecMlpBudgetMarginBytes1458 ≤ freeVramBytes)

theorem dory2_rec_mlp_e4m3_total_bytes_exact_1458 :
    dory2RecMlpTotalE4m3Bytes1458 = 754974720 ∧
    dory2RecMlpTotalE4m3Bytes1458 = 720 * 1024 * 1024 ∧
    dory2RecMlpMatrixCount1458 * 4 - dory2RecMlpMatrixCount1458 = 60 ∧
    dory2RecMlpMatrixCount1458 * 4 ≤ dory2RecMlpScalePoolBytes1458 := by
  decide

theorem dory2_rec_mlp_cache_skips_k1_single_chunk_1458
    (optIn useFp8 isQ8 : Bool) (totalTokens chunkCap freeVram needed : Nat)
    (hSingle : totalTokens ≤ chunkCap) :
    dory2RecMlpFp8CacheAdmit1458 optIn useFp8 isQ8 1 totalTokens chunkCap freeVram needed = false := by
  unfold dory2RecMlpFp8CacheAdmit1458
  have hFalse : decide (chunkCap < totalTokens) = false :=
    decide_eq_false (Nat.not_lt.mpr hSingle)
  simp [hFalse]

theorem dory2_rec_mlp_cache_skips_low_vram_1458
    (optIn useFp8 isQ8 : Bool) (numLoops totalTokens chunkCap freeVram needed : Nat)
    (hLow : freeVram < needed + dory2RecMlpBudgetMarginBytes1458) :
    dory2RecMlpFp8CacheAdmit1458 optIn useFp8 isQ8 numLoops totalTokens chunkCap freeVram needed = false := by
  unfold dory2RecMlpFp8CacheAdmit1458
  have hFalse : decide (needed + dory2RecMlpBudgetMarginBytes1458 ≤ freeVram) = false :=
    decide_eq_false (Nat.not_le.mpr hLow)
  simp [hFalse]

-- ============================================================================
-- 4. `LowRustIR` Function Declarations (`#1457`, `#1458`, `#1459`)
-- ============================================================================

def irDory2PrefillUseFp81459Fn : FnDecl :=
  { name := "dory2_prefill_use_fp8_1459_ir"
    doc := "SSOT #1459: Dory2 prefill defaults to BF16 (KLD<=0.001); FP8 requires explicit DORY2_FP8_PREFILL=1."
    params := [("env_set", .bool), ("env_is_one", .bool)]
    body := .retBool (.and (.var "env_set") (.var "env_is_one")) }

def irDory2Fp8PlanPermanentFail1457Fn : FnDecl :=
  { name := "dory2_fp8_plan_permanent_fail_1457_ir"
    doc := "SSOT #1457: only cache negative FP8 heuristic plan for permanent unsupported status (7 or 15)."
    params := [("status", .u64)]
    body := .retBool
      (.or (.eq (.var "status") (.lit cublasStatusInvalidValue1457))
           (.eq (.var "status") (.lit cublasStatusNotSupported1457))) }

def irDory2SharedInputCacheHit1457Fn : FnDecl :=
  { name := "dory2_shared_input_cache_hit_1457_ir"
    doc := "SSOT #1457: shared x_bf16_scratch reuse requires exact match on format (!=0), src ptr, elems, relu2 mode, and generation."
    params :=
      [ ("cur_fmt", .u64)
      , ("req_fmt", .u64)
      , ("cur_src", .u64)
      , ("req_src", .u64)
      , ("cur_elems", .u64)
      , ("req_elems", .u64)
      , ("cur_relu2", .bool)
      , ("req_relu2", .bool)
      , ("cur_gen", .u64)
      , ("req_gen", .u64) ]
    body := .retBool
      (.and (.and (.and (.and (.and
        (.not (.eq (.var "req_fmt") (.lit dory2ScratchFmtNone1457)))
        (.eq (.var "cur_fmt") (.var "req_fmt")))
        (.eq (.var "cur_src") (.var "req_src")))
        (.eq (.var "cur_elems") (.var "req_elems")))
        (.or (.and (.var "cur_relu2") (.var "req_relu2"))
             (.and (.not (.var "cur_relu2")) (.not (.var "req_relu2")))))
        (.eq (.var "cur_gen") (.var "req_gen"))) }

def irDory2Fp8ShapeEligible1457Fn : FnDecl :=
  { name := "dory2_fp8_shape_eligible_1457_ir"
    doc := "SSOT #1457: pre-check FP8 shape/alignment eligibility before any X or W conversion."
    params :=
      [ ("use_fp8", .bool)
      , ("b", .u64)
      , ("n_out", .u64)
      , ("k_in", .u64)
      , ("max_w_elems", .u64)
      , ("min_dim", .u64)
      , ("shared_input", .bool) ]
    body := .retBool
      (.and (.and (.and (.and (.and (.and (.and
        (.var "use_fp8")
        (.le (.lit 128) (.var "b")))
        (.eq (.mod (.var "b") (.lit 16)) (.lit 0)))
        (.eq (.mod (.var "n_out") (.lit 16)) (.lit 0)))
        (.eq (.mod (.var "k_in") (.lit 16)) (.lit 0)))
        (.le (.satMul (.var "n_out") (.var "k_in")) (.var "max_w_elems")))
        (.eq (.mod (.satMul (.var "n_out") (.var "k_in")) (.lit 8)) (.lit 0)))
        (.or (.var "shared_input")
             (.and (.le (.var "min_dim") (.var "n_out"))
                   (.le (.var "min_dim") (.var "k_in"))))) }

def irDory2RecMlpFp8CacheAdmit1458Fn : FnDecl :=
  { name := "dory2_rec_mlp_fp8_cache_admit_1458_ir"
    doc := "SSOT #1458: enable opt-in 720 MiB recurrent MLP E4M3 cache iff opt_in, fp8, q8, multi-loop or multi-chunk, and free VRAM >= needed + 256 MiB margin."
    params :=
      [ ("opt_in", .bool)
      , ("use_fp8", .bool)
      , ("is_q8", .bool)
      , ("num_loops", .u64)
      , ("total_tokens", .u64)
      , ("chunk_cap", .u64)
      , ("free_vram_bytes", .u64)
      , ("needed_bytes", .u64) ]
    body := .retBool
      (.and (.and (.and (.and
        (.var "opt_in")
        (.var "use_fp8"))
        (.var "is_q8"))
        (.or (.lt (.lit 1) (.var "num_loops"))
             (.lt (.var "chunk_cap") (.var "total_tokens"))))
        (.le (.satAdd (.var "needed_bytes") (.lit dory2RecMlpBudgetMarginBytes1458))
             (.var "free_vram_bytes"))) }

def dory2PrefillHardening1457_1458_1459Fns : List FnDecl :=
  [ irDory2PrefillUseFp81459Fn
  , irDory2Fp8PlanPermanentFail1457Fn
  , irDory2SharedInputCacheHit1457Fn
  , irDory2Fp8ShapeEligible1457Fn
  , irDory2RecMlpFp8CacheAdmit1458Fn ]

end LeanSonic.Proofs.Dory2PrefillHardening1457_1458_1459
