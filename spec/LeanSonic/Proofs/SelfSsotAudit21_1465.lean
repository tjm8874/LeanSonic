/-
  LeanSonic — Self-SSOT % Audit #21 (`#1465`): Dory2.0-4B Rust & CUDA Cluster
  ===========================================================================
  Clean-room Lean 4 SSOT constants, structural invariants, and `LowRustIR` guards
  (`0 sorry`, `0` custom axioms) covering the entire `Dory2.0-4B` production cluster:
    - Rust constants (`18` unverified -> `0` unverified, `29/29 = 100.0%`):
      * `dory2_gpu/tokenizer.rs` (10 special tokens `DORY2_TOK_BOS`..`DORY2_TOK_TOOL_RESP_END`)
      * `dory2_gpu/gguf.rs` (3 GGML types `F32`/`Q8_0`/`BF16` + header/block constants)
      * `dory2_gpu/mod.rs` (`DORY2_CONV_STATE_FLOATS`, `DORY2_MAX_VERIFY_B`)
      * `dory2_gpu/prefix_cache.rs` (`DORY2_ID_COUNTER_INIT`)
      * `dory2_gpu/kernels.rs` (NVRTC `inline_dory2_cuda` inlining `leansonic_verified.cuh`)
    - CUDA constants (`kernels/dory2_sm120.cu`, `23/23 = 100.0%` via `leansonic_verified.cuh`):
      * `kDory2GroupM1465 = 8`, `kDory2GdpVCh1465 = 9216`, `kDory2GdpKCh1465 = 1536`,
        `kDory2GdpQCh1465 = 512`, `kDory2GdpTotalCh1465 = 11264`, `kDory2GroupSz1465 = 384`,
        `kDory2L2Eps1465 = 1e-6f`, `kDory2QScale1465 = 0.125f`,
        `kDory2AttnScale1465 = 0.08838834764831845f`, `kDory2SmemMaxBytes1465 = 31744`.
    - `LowRustIR` guards across `gguf.rs`, `tokenizer.rs`, `suffix_spec.rs`, `prefix_cache.rs`,
      `cublaslt_bf16.rs`, `mod.rs`, and `serve_dory2.rs`.
-/

import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.SelfSsotAudit21_1465

open LeanSonic.Core.LowRustIR

-- ============================================================================
-- 1. Single Source of Truth Constants (Rust `generated_spec.rs` & CUDA `.cuh`)
-- ============================================================================

-- Special token IDs (`dory2_gpu/tokenizer.rs`, verified against Dory2.0-4B GGUF vocab)
def dory2TokBos1465 : Nat := 1
def dory2TokEosLegacy1465 : Nat := 2
def dory2TokImStart1465 : Nat := 10
def dory2TokImEnd1465 : Nat := 11
def dory2TokThink1465 : Nat := 12
def dory2TokThinkEnd1465 : Nat := 13
def dory2TokToolCall1465 : Nat := 14
def dory2TokToolCallEnd1465 : Nat := 15
def dory2TokToolResp1465 : Nat := 16
def dory2TokToolRespEnd1465 : Nat := 17
def dory2TokSpecialUpper1465 : Nat := 100

-- GGUF v3 tensor types & block geometry (`dory2_gpu/gguf.rs`)
def dory2GgmlTypeF32_1465 : Nat := 0
def dory2GgmlTypeQ8_0_1465 : Nat := 8
def dory2GgmlTypeBf16_1465 : Nat := 30
def dory2GgufMinVersion1465 : Nat := 2
def dory2GgufQ8BlockElems1465 : Nat := 32
def dory2GgufQ8BlockBytes1465 : Nat := 34
def dory2GgufQuickKvCap1465 : Nat := 64
def dory2GgufDefaultAlign1465 : Nat := 32

-- Engine & prefix-cache constants (`dory2_gpu/mod.rs`, `prefix_cache.rs`, `suffix_spec.rs`)
def dory2IdCounterInit1465 : Nat := 1
def dory2ConvKernelWidthMinus1_1465 : Nat := 3
def dory2GdpVCh1465 : Nat := 9216
def dory2GdpKCh1465 : Nat := 1536
def dory2GdpQCh1465 : Nat := 512
def dory2GdpTotalCh1465 : Nat := 11264
def dory2ConvStateFloats1465 : Nat := dory2ConvKernelWidthMinus1_1465 * dory2GdpTotalCh1465
def dory2MaxVerifyB1465 : Nat := 8
def dory2GroupM1465 : Nat := 8
def dory2GroupSz1465 : Nat := 384
def dory2Hidden1465 : Nat := 3072
def dory2SmemMaxBytes1465 : Nat := 31744
def dory2Sm120Carveout64KiB1465 : Nat := 65536
def dory2CudaMaxGridY1465 : Nat := 65535
def dory2ServePrefillChunk1465 : Nat := 512
def dory2SuffixIndexRingCap1465 : Nat := 16
def dory2SuffixMaxBackMatch1465 : Nat := 32
def dory2SuffixEarlyStopMatch1465 : Nat := 16
def dory2SuffixMinWant1465 : Nat := 2
def dory2LiveKvLineageCap1465 : Nat := 32

-- Exact IEEE-754 float literals emitted into `leansonic_verified.cuh`
def dory2L2EpsLiteral1465 : String := "1e-6f"
def dory2QScaleLiteral1465 : String := "0.125f"
def dory2AttnScaleLiteral1465 : String := "0.08838834764831845f"

-- ============================================================================
-- 2. Structural & Blackwell Cliff Theorems
-- ============================================================================

theorem dory2_gdp_channel_sum_1465 :
    dory2GdpVCh1465 + dory2GdpKCh1465 + dory2GdpQCh1465 = dory2GdpTotalCh1465 := by
  decide

theorem dory2_conv_state_floats_exact_1465 :
    dory2ConvStateFloats1465 = 33792 := by
  decide

theorem dory2_group_sz_partitions_hidden_1465 :
    dory2GroupSz1465 * 8 = dory2Hidden1465 := by
  decide

theorem dory2_smem_within_64kib_carveout_1465 :
    dory2SmemMaxBytes1465 ≤ dory2Sm120Carveout64KiB1465 := by
  decide

theorem dory2_special_tokens_in_range_and_distinct_1465 :
    dory2TokBos1465 < dory2TokEosLegacy1465 ∧
    dory2TokEosLegacy1465 < dory2TokImStart1465 ∧
    dory2TokImStart1465 < dory2TokImEnd1465 ∧
    dory2TokImEnd1465 < dory2TokThink1465 ∧
    dory2TokThink1465 < dory2TokThinkEnd1465 ∧
    dory2TokThinkEnd1465 < dory2TokToolCall1465 ∧
    dory2TokToolCall1465 < dory2TokToolCallEnd1465 ∧
    dory2TokToolCallEnd1465 < dory2TokToolResp1465 ∧
    dory2TokToolResp1465 < dory2TokToolRespEnd1465 ∧
    dory2TokToolRespEnd1465 < dory2TokSpecialUpper1465 := by
  decide

theorem dory2_ggml_types_distinct_1465 :
    dory2GgmlTypeF32_1465 ≠ dory2GgmlTypeQ8_0_1465 ∧
    dory2GgmlTypeF32_1465 ≠ dory2GgmlTypeBf16_1465 ∧
    dory2GgmlTypeQ8_0_1465 ≠ dory2GgmlTypeBf16_1465 := by
  decide

-- ============================================================================
-- 3. Pure Specifications & `LowRustIR` Functions
-- ============================================================================

-- 3.1 GGUF header / tensor validation (`dory2_gpu/gguf.rs`)
def dory2GgufVersionOk1465 (ver : Nat) : Bool :=
  decide (dory2GgufMinVersion1465 ≤ ver)

def dory2GgufTensorValid1465 (ggmlType nElems : Nat) : Bool :=
  decide (ggmlType = dory2GgmlTypeF32_1465) ||
  decide (ggmlType = dory2GgmlTypeBf16_1465) ||
  (decide (ggmlType = dory2GgmlTypeQ8_0_1465) && decide (nElems % dory2GgufQ8BlockElems1465 = 0))

def dory2GgufTensorBytes1465 (ggmlType nElems : Nat) : Nat :=
  if ggmlType = dory2GgmlTypeF32_1465 then nElems * 4
  else if ggmlType = dory2GgmlTypeBf16_1465 then nElems * 2
  else if ggmlType = dory2GgmlTypeQ8_0_1465 && nElems % dory2GgufQ8BlockElems1465 = 0 then
    (nElems / dory2GgufQ8BlockElems1465) * dory2GgufQ8BlockBytes1465
  else 0

def dory2GgufScalarBytes1465 (valType : Nat) : Nat :=
  if valType = 0 || valType = 1 || valType = 7 then 1
  else if valType = 2 || valType = 3 then 2
  else if valType = 4 || valType = 5 || valType = 6 then 4
  else if valType = 10 || valType = 11 || valType = 12 then 8
  else 0

def dory2GgufQuickKvClamp1465 (nKv : Nat) : Nat :=
  min nKv dory2GgufQuickKvCap1465

-- 3.2 Tokenizer predicates (`dory2_gpu/tokenizer.rs`)
def dory2TokIsSpecialId1465 (id : Nat) : Bool :=
  decide (id < dory2TokSpecialUpper1465)

def dory2TokIsStop1465 (id : Nat) : Bool :=
  decide (id = dory2TokImEnd1465) || decide (id = dory2TokEosLegacy1465)

-- 3.3 Suffix drafter & gamma bounds (`dory2_gpu/suffix_spec.rs`, `serve_dory2.rs`)
def dory2SuffixCanIndex1465 (idx : Nat) : Bool :=
  decide (3 ≤ idx)

def dory2SuffixRingEvict1465 (listLen : Nat) : Bool :=
  decide (dory2SuffixIndexRingCap1465 ≤ listLen)

def dory2SuffixCanPropose1465 (histLen minMatch remTokens : Nat) : Bool :=
  decide (minMatch + 1 ≤ histLen) && decide (0 < remTokens)

def dory2SuffixCandValid1465 (candEnd last : Nat) : Bool :=
  decide (candEnd + 1 < last)

def dory2SuffixMatchContinue1465 (m candEnd last : Nat) : Bool :=
  decide (m < dory2SuffixMaxBackMatch1465) && decide (m ≤ candEnd) && decide (m ≤ last)

def dory2SuffixMatchEarlyStop1465 (m : Nat) : Bool :=
  decide (dory2SuffixEarlyStopMatch1465 ≤ m)

def dory2SuffixWantAdmit1465 (want : Nat) : Bool :=
  decide (dory2SuffixMinWant1465 ≤ want)

def dory2GammaClamp1465 (rawGamma : Nat) : Nat :=
  if rawGamma < 1 then 1
  else if rawGamma > 7 then 7
  else rawGamma

-- 3.4 Prefix cache & live KV bounds (`dory2_gpu/prefix_cache.rs`)
def dory2LiveKvLineageEvict1465 (len : Nat) : Bool :=
  decide (dory2LiveKvLineageCap1465 ≤ len)

def dory2PrefixCacheLruEvict1465 (len cap : Nat) : Bool :=
  decide (0 < cap) && decide (cap ≤ len)

-- 3.5 Serving & launch bounds (`serve_dory2.rs`, `dory2_gpu/mod.rs`, `cublaslt_bf16.rs`)
def dory2GridYInBounds1465 (gridY : Nat) : Bool :=
  decide (0 < gridY) && decide (gridY ≤ dory2CudaMaxGridY1465)

def dory2CtxPosInBounds1465 (pos addTokens maxCtx : Nat) : Bool :=
  decide (pos + addTokens ≤ maxCtx)

def dory2ServePromptFitsCtx1465 (promptLen maxCtx : Nat) : Bool :=
  decide (promptLen < maxCtx)

def dory2ServeMaxNewClamp1465 (reqMax promptLen maxCtx : Nat) : Nat :=
  let rem := maxCtx - promptLen
  if reqMax < 1 then 1
  else if reqMax > rem then rem
  else reqMax

def dory2ServePrefillChunks1465 (promptLen cachedTokens : Nat) : Nat :=
  let uncached := promptLen - cachedTokens
  if uncached = 0 then 0 else (uncached + dory2ServePrefillChunk1465 - 1) / dory2ServePrefillChunk1465

def dory2ServeNeedFirstLogits1465 (hasGrammar inThink suppressToolCall : Bool) : Bool :=
  (hasGrammar && !inThink) || suppressToolCall

-- ============================================================================
-- 4. Correctness & Fail-Closed Theorems
-- ============================================================================

theorem dory2_gguf_invalid_type_rejected_1465 (t n : Nat)
    (h1 : t ≠ dory2GgmlTypeF32_1465)
    (h2 : t ≠ dory2GgmlTypeBf16_1465)
    (h3 : t ≠ dory2GgmlTypeQ8_0_1465) :
    dory2GgufTensorValid1465 t n = false ∧ dory2GgufTensorBytes1465 t n = 0 := by
  simp [dory2GgufTensorValid1465, dory2GgufTensorBytes1465, h1, h2, h3]

theorem dory2_gguf_q8_unaligned_rejected_1465 (n : Nat)
    (hMod : n % dory2GgufQ8BlockElems1465 ≠ 0) :
    dory2GgufTensorValid1465 dory2GgmlTypeQ8_0_1465 n = false ∧
    dory2GgufTensorBytes1465 dory2GgmlTypeQ8_0_1465 n = 0 := by
  simp [dory2GgufTensorValid1465, dory2GgufTensorBytes1465,
        dory2GgmlTypeQ8_0_1465, dory2GgmlTypeF32_1465, dory2GgmlTypeBf16_1465,
        dory2GgufQ8BlockElems1465] at hMod ⊢
  simp [hMod]

theorem dory2_grid_y_overflow_rejected_1465 (g : Nat) (h : g > 65535) :
    dory2GridYInBounds1465 g = false := by
  have hNotLe : ¬ (g ≤ 65535) := by omega
  simp [dory2GridYInBounds1465, dory2CudaMaxGridY1465, hNotLe]

theorem dory2_grid_y_zero_rejected_1465 :
    dory2GridYInBounds1465 0 = false := by
  decide

theorem dory2_ctx_pos_overflow_rejected_1465 (pos addTokens maxCtx : Nat)
    (h : pos + addTokens > maxCtx) :
    dory2CtxPosInBounds1465 pos addTokens maxCtx = false := by
  simp [dory2CtxPosInBounds1465]
  omega

theorem dory2_gamma_clamp_bounds_1465 (raw : Nat) :
    1 ≤ dory2GammaClamp1465 raw ∧ dory2GammaClamp1465 raw ≤ 7 := by
  unfold dory2GammaClamp1465
  split <;> try omega
  split <;> omega

theorem dory2_serve_max_new_le_rem_1465 (reqMax promptLen maxCtx : Nat)
    (hFits : promptLen < maxCtx) :
    1 ≤ dory2ServeMaxNewClamp1465 reqMax promptLen maxCtx ∧
    dory2ServeMaxNewClamp1465 reqMax promptLen maxCtx ≤ maxCtx - promptLen := by
  unfold dory2ServeMaxNewClamp1465
  dsimp only
  split
  · omega
  · split <;> omega

-- ============================================================================
-- 5. `LowRustIR` Expressions, Equivalence Proofs & Export List
-- ============================================================================

def irDory2GgufVersionOk1465Expr : BoolExpr :=
  .le (.lit dory2GgufMinVersion1465) (.var "ver")

def irDory2GgufTensorValid1465Expr : BoolExpr :=
  .or (.eq (.var "ggml_type") (.lit dory2GgmlTypeF32_1465))
    (.or (.eq (.var "ggml_type") (.lit dory2GgmlTypeBf16_1465))
      (.and (.eq (.var "ggml_type") (.lit dory2GgmlTypeQ8_0_1465))
        (.eq (.mod (.var "n_elems") (.lit dory2GgufQ8BlockElems1465)) (.lit 0))))

def irDory2GgufTensorBytes1465Expr : U64Expr :=
  .ite (.eq (.var "ggml_type") (.lit dory2GgmlTypeF32_1465))
    (.satMul (.var "n_elems") (.lit 4))
    (.ite (.eq (.var "ggml_type") (.lit dory2GgmlTypeBf16_1465))
      (.satMul (.var "n_elems") (.lit 2))
      (.ite (.and (.eq (.var "ggml_type") (.lit dory2GgmlTypeQ8_0_1465))
                  (.eq (.mod (.var "n_elems") (.lit dory2GgufQ8BlockElems1465)) (.lit 0)))
        (.satMul (.div (.var "n_elems") (.lit dory2GgufQ8BlockElems1465)) (.lit dory2GgufQ8BlockBytes1465))
        (.lit 0)))

def irDory2GgufScalarBytes1465Expr : U64Expr :=
  .ite (.or (.eq (.var "val_type") (.lit 0)) (.or (.eq (.var "val_type") (.lit 1)) (.eq (.var "val_type") (.lit 7))))
    (.lit 1)
    (.ite (.or (.eq (.var "val_type") (.lit 2)) (.eq (.var "val_type") (.lit 3)))
      (.lit 2)
      (.ite (.or (.eq (.var "val_type") (.lit 4)) (.or (.eq (.var "val_type") (.lit 5)) (.eq (.var "val_type") (.lit 6))))
        (.lit 4)
        (.ite (.or (.eq (.var "val_type") (.lit 10)) (.or (.eq (.var "val_type") (.lit 11)) (.eq (.var "val_type") (.lit 12))))
          (.lit 8)
          (.lit 0))))

def irDory2GgufQuickKvCap1465Expr : U64Expr :=
  .min (.var "n_kv") (.lit dory2GgufQuickKvCap1465)

def irDory2TokIsSpecialId1465Expr : BoolExpr :=
  .lt (.var "id") (.lit dory2TokSpecialUpper1465)

def irDory2TokIsStop1465Expr : BoolExpr :=
  .or (.eq (.var "id") (.lit dory2TokImEnd1465)) (.eq (.var "id") (.lit dory2TokEosLegacy1465))

def irDory2SuffixCanIndex1465Expr : BoolExpr :=
  .le (.lit 3) (.var "idx")

def irDory2SuffixRingEvict1465Expr : BoolExpr :=
  .le (.lit dory2SuffixIndexRingCap1465) (.var "list_len")

def irDory2SuffixCanPropose1465Expr : BoolExpr :=
  .and (.le (.satAdd (.var "min_match") (.lit 1)) (.var "hist_len")) (.lt (.lit 0) (.var "rem_tokens"))

def irDory2SuffixCandValid1465Expr : BoolExpr :=
  .lt (.satAdd (.var "cand_end") (.lit 1)) (.var "last")

def irDory2SuffixMatchContinue1465Expr : BoolExpr :=
  .and (.lt (.var "m") (.lit dory2SuffixMaxBackMatch1465))
    (.and (.le (.var "m") (.var "cand_end")) (.le (.var "m") (.var "last")))

def irDory2SuffixMatchEarlyStop1465Expr : BoolExpr :=
  .le (.lit dory2SuffixEarlyStopMatch1465) (.var "m")

def irDory2SuffixWantAdmit1465Expr : BoolExpr :=
  .le (.lit dory2SuffixMinWant1465) (.var "want")

def irDory2GammaClamp1465Expr : U64Expr :=
  .ite (.lt (.var "raw_gamma") (.lit 1)) (.lit 1)
    (.ite (.lt (.lit 7) (.var "raw_gamma")) (.lit 7) (.var "raw_gamma"))

def irDory2LiveKvLineageEvict1465Expr : BoolExpr :=
  .le (.lit dory2LiveKvLineageCap1465) (.var "len")

def irDory2PrefixCacheLruEvict1465Expr : BoolExpr :=
  .and (.lt (.lit 0) (.var "cap")) (.le (.var "cap") (.var "len"))

def irDory2GridYInBounds1465Expr : BoolExpr :=
  .and (.lt (.lit 0) (.var "grid_y")) (.le (.var "grid_y") (.lit dory2CudaMaxGridY1465))

def irDory2CtxPosInBounds1465Expr : BoolExpr :=
  .le (.satAdd (.var "pos") (.var "add_tokens")) (.var "max_ctx")

def irDory2ServePromptFitsCtx1465Expr : BoolExpr :=
  .lt (.var "prompt_len") (.var "max_ctx")

def irDory2ServeMaxNewClamp1465Expr : U64Expr :=
  .ite (.lt (.var "req_max") (.lit 1)) (.lit 1)
    (.ite (.lt (.satSub (.var "max_ctx") (.var "prompt_len")) (.var "req_max"))
      (.satSub (.var "max_ctx") (.var "prompt_len"))
      (.var "req_max"))

def irDory2ServePrefillChunks1465Expr : U64Expr :=
  .ceilDiv (.satSub (.var "prompt_len") (.var "cached_tokens")) (.lit dory2ServePrefillChunk1465)

def irDory2ServeNeedFirstLogits1465Expr : BoolExpr :=
  .or (.and (.var "has_grammar") (.not (.var "in_think"))) (.var "suppress_tool_call")

theorem ir_dory2_gguf_version_ok_1465_exact (ver : Nat) :
    evalBool { u64Val := fun k => if k == "ver" then ver else 0, boolVal := fun _ => false }
      irDory2GgufVersionOk1465Expr = dory2GgufVersionOk1465 ver := rfl

theorem ir_dory2_gguf_tensor_valid_1465_exact (t n : Nat) :
    evalBool
      { u64Val := fun k => if k == "ggml_type" then t else if k == "n_elems" then n else 0
        boolVal := fun _ => false }
      irDory2GgufTensorValid1465Expr = dory2GgufTensorValid1465 t n := by
  simp [evalBool, evalU64, irDory2GgufTensorValid1465Expr, dory2GgufTensorValid1465,
        dory2GgmlTypeF32_1465, dory2GgmlTypeBf16_1465, dory2GgmlTypeQ8_0_1465,
        dory2GgufQ8BlockElems1465, LeanSonic.Core.HardwareAxioms.u64MaxNat, Bool.or_assoc]
  rfl

theorem ir_dory2_gguf_tensor_bytes_1465_exact (t n : Nat)
    (hNoOv : n * 4 ≤ LeanSonic.Core.HardwareAxioms.u64MaxNat) :
    evalU64
      { u64Val := fun k => if k == "ggml_type" then t else if k == "n_elems" then n else 0
        boolVal := fun _ => false }
      irDory2GgufTensorBytes1465Expr = dory2GgufTensorBytes1465 t n := by
  have h2 : n * 2 ≤ LeanSonic.Core.HardwareAxioms.u64MaxNat := by omega
  have hQ8 : (n / 32) * 34 ≤ LeanSonic.Core.HardwareAxioms.u64MaxNat := by omega
  simp [evalU64, evalBool, LeanSonic.Core.HardwareAxioms.satMul64,
        irDory2GgufTensorBytes1465Expr, dory2GgufTensorBytes1465,
        dory2GgmlTypeF32_1465, dory2GgmlTypeBf16_1465, dory2GgmlTypeQ8_0_1465,
        dory2GgufQ8BlockElems1465, dory2GgufQ8BlockBytes1465,
        LeanSonic.Core.HardwareAxioms.u64MaxNat] at hNoOv h2 hQ8 ⊢
  split
  · exact Nat.min_eq_right hNoOv
  · split
    · exact Nat.min_eq_right h2
    · split
      · rename_i hCond
        simp [hCond.1, hCond.2, Nat.min_eq_right hQ8]
      · rename_i hNotCond
        by_cases ht8 : t = 8
        · have hne : n % 32 ≠ 0 := by intro hm; exact hNotCond ⟨ht8, hm⟩
          simp [ht8, hne]
        · simp [ht8]

theorem ir_dory2_grid_y_in_bounds_1465_exact (g : Nat) :
    evalBool { u64Val := fun k => if k == "grid_y" then g else 0, boolVal := fun _ => false }
      irDory2GridYInBounds1465Expr = dory2GridYInBounds1465 g := rfl

theorem ir_dory2_ctx_pos_in_bounds_1465_exact (pos addTokens maxCtx : Nat)
    (hNoOv : pos + addTokens ≤ LeanSonic.Core.HardwareAxioms.u64MaxNat) :
    evalBool
      { u64Val := fun k =>
          if k == "pos" then pos
          else if k == "add_tokens" then addTokens
          else if k == "max_ctx" then maxCtx
          else 0
        boolVal := fun _ => false }
      irDory2CtxPosInBounds1465Expr = dory2CtxPosInBounds1465 pos addTokens maxCtx := by
  simp [evalBool, evalU64, LeanSonic.Core.HardwareAxioms.satAdd64,
        irDory2CtxPosInBounds1465Expr, dory2CtxPosInBounds1465,
        Nat.min_eq_right hNoOv]

theorem ir_dory2_gamma_clamp_1465_exact (raw : Nat) :
    evalU64 { u64Val := fun k => if k == "raw_gamma" then raw else 0, boolVal := fun _ => false }
      irDory2GammaClamp1465Expr = dory2GammaClamp1465 raw := by
  simp [evalU64, evalBool, irDory2GammaClamp1465Expr, dory2GammaClamp1465,
        LeanSonic.Core.HardwareAxioms.u64MaxNat]

theorem ir_dory2_serve_need_first_logits_1465_exact (g t s : Bool) :
    evalBool
      { u64Val := fun _ => 0
        boolVal := fun k =>
          if k == "has_grammar" then g
          else if k == "in_think" then t
          else if k == "suppress_tool_call" then s
          else false }
      irDory2ServeNeedFirstLogits1465Expr = dory2ServeNeedFirstLogits1465 g t s := by
  cases g <;> cases t <;> cases s <;> rfl

def selfSsotAudit21_1465Fns : List FnDecl :=
  [ { name := "dory2_gguf_version_ok_1465_ir"
      doc := "SSOT #1465: GGUF version >= 2 check."
      params := [("ver", .u64)]
      body := .retBool irDory2GgufVersionOk1465Expr }
  , { name := "dory2_gguf_tensor_valid_1465_ir"
      doc := "SSOT #1465: fail-closed GGUF tensor type (F32/BF16/aligned Q8_0) check."
      params := [("ggml_type", .u64), ("n_elems", .u64)]
      body := .retBool irDory2GgufTensorValid1465Expr }
  , { name := "dory2_gguf_tensor_bytes_1465_ir"
      doc := "SSOT #1465: exact GGUF tensor payload bytes (0 for invalid/unaligned)."
      params := [("ggml_type", .u64), ("n_elems", .u64)]
      body := .retU64 irDory2GgufTensorBytes1465Expr }
  , { name := "dory2_gguf_scalar_bytes_1465_ir"
      doc := "SSOT #1465: GGUF scalar metadata byte width (0 for invalid)."
      params := [("val_type", .u64)]
      body := .retU64 irDory2GgufScalarBytes1465Expr }
  , { name := "dory2_gguf_quick_kv_cap_1465_ir"
      doc := "SSOT #1465: cap quick GGUF architecture probe to 64 KV entries."
      params := [("n_kv", .u64)]
      body := .retU64 irDory2GgufQuickKvCap1465Expr }
  , { name := "dory2_tok_is_special_id_1465_ir"
      doc := "SSOT #1465: Dory2 special token ID upper bound (< 100)."
      params := [("id", .u64)]
      body := .retBool irDory2TokIsSpecialId1465Expr }
  , { name := "dory2_tok_is_stop_1465_ir"
      doc := "SSOT #1465: Dory2 stop token check (<|im_end|> or legacy EOS)."
      params := [("id", .u64)]
      body := .retBool irDory2TokIsStop1465Expr }
  , { name := "dory2_suffix_can_index_1465_ir"
      doc := "SSOT #1465: 4-gram suffix index entry gate (idx >= 3)."
      params := [("idx", .u64)]
      body := .retBool irDory2SuffixCanIndex1465Expr }
  , { name := "dory2_suffix_ring_evict_1465_ir"
      doc := "SSOT #1465: suffix bucket ring eviction gate (len >= 16)."
      params := [("list_len", .u64)]
      body := .retBool irDory2SuffixRingEvict1465Expr }
  , { name := "dory2_suffix_can_propose_1465_ir"
      doc := "SSOT #1465: suffix proposal eligibility gate."
      params := [("hist_len", .u64), ("min_match", .u64), ("rem_tokens", .u64)]
      body := .retBool irDory2SuffixCanPropose1465Expr }
  , { name := "dory2_suffix_cand_valid_1465_ir"
      doc := "SSOT #1465: suffix candidate strict predecessor check (cand_end + 1 < last)."
      params := [("cand_end", .u64), ("last", .u64)]
      body := .retBool irDory2SuffixCandValid1465Expr }
  , { name := "dory2_suffix_match_continue_1465_ir"
      doc := "SSOT #1465: backward suffix match loop bound (m < 32 && m <= cand_end && m <= last)."
      params := [("m", .u64), ("cand_end", .u64), ("last", .u64)]
      body := .retBool irDory2SuffixMatchContinue1465Expr }
  , { name := "dory2_suffix_match_early_stop_1465_ir"
      doc := "SSOT #1465: suffix match early-stop gate (m >= 16)."
      params := [("m", .u64)]
      body := .retBool irDory2SuffixMatchEarlyStop1465Expr }
  , { name := "dory2_suffix_want_admit_1465_ir"
      doc := "SSOT #1465: minimum suffix draft proposal length gate (want >= 2)."
      params := [("want", .u64)]
      body := .retBool irDory2SuffixWantAdmit1465Expr }
  , { name := "dory2_gamma_clamp_1465_ir"
      doc := "SSOT #1465: clamp Dory2 speculative gamma into [1, 7]."
      params := [("raw_gamma", .u64)]
      body := .retU64 irDory2GammaClamp1465Expr }
  , { name := "dory2_live_kv_lineage_evict_1465_ir"
      doc := "SSOT #1465: live KV lineage ring cap eviction gate (len >= 32)."
      params := [("len", .u64)]
      body := .retBool irDory2LiveKvLineageEvict1465Expr }
  , { name := "dory2_prefix_cache_lru_evict_1465_ir"
      doc := "SSOT #1465: prefix cache LRU eviction gate (cap > 0 && len >= cap)."
      params := [("len", .u64), ("cap", .u64)]
      body := .retBool irDory2PrefixCacheLruEvict1465Expr }
  , { name := "dory2_grid_y_in_bounds_1465_ir"
      doc := "SSOT #1465: CUDA grid.y launch bound check (1 <= grid_y <= 65535)."
      params := [("grid_y", .u64)]
      body := .retBool irDory2GridYInBounds1465Expr }
  , { name := "dory2_ctx_pos_in_bounds_1465_ir"
      doc := "SSOT #1465: Dory2 context position capacity check (pos + add_tokens <= max_ctx)."
      params := [("pos", .u64), ("add_tokens", .u64), ("max_ctx", .u64)]
      body := .retBool irDory2CtxPosInBounds1465Expr }
  , { name := "dory2_serve_prompt_fits_ctx_1465_ir"
      doc := "SSOT #1465: serving prompt length strictly below max_ctx."
      params := [("prompt_len", .u64), ("max_ctx", .u64)]
      body := .retBool irDory2ServePromptFitsCtx1465Expr }
  , { name := "dory2_serve_max_new_clamp_1465_ir"
      doc := "SSOT #1465: clamp max_new into [1, max_ctx - prompt_len]."
      params := [("req_max", .u64), ("prompt_len", .u64), ("max_ctx", .u64)]
      body := .retU64 irDory2ServeMaxNewClamp1465Expr }
  , { name := "dory2_serve_prefill_chunks_1465_ir"
      doc := "SSOT #1465: div_ceil(prompt_len - cached_tokens, 512) prefill chunk count."
      params := [("prompt_len", .u64), ("cached_tokens", .u64)]
      body := .retU64 irDory2ServePrefillChunks1465Expr }
  , { name := "dory2_serve_need_first_logits_1465_ir"
      doc := "SSOT #1465: need host first-step logits iff (has_grammar && !in_think) || suppress_tool_call."
      params := [("has_grammar", .bool), ("in_think", .bool), ("suppress_tool_call", .bool)]
      body := .retBool irDory2ServeNeedFirstLogits1465Expr }
  ]

end LeanSonic.Proofs.SelfSsotAudit21_1465
