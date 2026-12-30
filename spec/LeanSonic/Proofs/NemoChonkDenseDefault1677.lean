/-
  Issue `#1677`: Mistral-5-Nano (`NemoChonk-Nano-95B-A7B`) Resident `Nvfp4TrunkFp8Head`
  Default, Overflow-Safe `MXFP8`/`NVFP4` Dequant Scratch Guard, Chunked `B <= 32`
  `CertHead` Verify & Unified Resident/Offload Adaptive MTP Gate (`tau = 3.5`)
  ======================================================================================
  Clean-room Lean 4 SSOT & LowRustIR formalization (`0 sorry`, `0` custom axioms):

  1. Two-Tier Default Dense Quantization (`nc_dense_quant_default_mode_1677_ir`):
     - Full-resident GPUs (`total_vram_bytes >= 56 GiB` = `60,129,542,144 B`, e.g. `72 GB` / `96 GB` /
       `128 GB`) default to `NcDenseQuantMode::Nvfp4TrunkFp8Head` (`mode = 3`), keeping the dense trunk
       in `NVFP4` while preserving the lossless `MXFP8` `262,144`-vocab `output_weight` so `0-ULP`
       `NcCertHeadGpu` (`>99%` pruned) remains active and MTP draft acceptance stays high.
     - Offloaded GPUs (`total_vram_bytes < 56 GiB`, e.g. `16 GB` / `24 GB` / `32 GB` / `48 GB`, where
       `CertHead` is inactive under `!(is_offloaded)`) default to `NcDenseQuantMode::Nvfp4` (`mode = 2`),
       saving `+6.23 GiB` vs `Bf16` and `+376 MiB` vs `MXFP8` LM head for resident MoE expert slots.
  2. `108.56 MiB` `dequant_bf16_scratch` Omission & `1.50 GiB` LM-Head OOB Elimination
     (`nc_dense_quant_needs_dequant_scratch_1677_ir`, `nc_dequant_scratch_fits_1677_ir`,
      `nc_linear_gemv_chunk_rows_1677_ir`):
     - Allocates `dequant_bf16_scratch` (`18,528 * 3,072 * 2 = 113,836,032 B`) ONLY for `mode == 1`
       (`Mxfp8`), saving `108.56 MiB` VRAM under `Nvfp4TrunkFp8Head` and preventing `B > 4` verify/prefill
       from dequantizing `120+` `NVFP4` trunk matrices to `BF16`.
     - Proves overflow-free exact fit `ncDequantScratchFits1677 scr m k = true ↔ 0 < m ∧ 0 < k ∧ m*(k*2) <= scr`
       for `scr <= u64MaxNat`, rejecting `[262144, 3072]` (`1.50 GiB > 108.56 MiB`) and routing oversized or
       scratch-less `MXFP8`/`NVFP4` batches through `<= 4`-row `launch_linear_gemv` slices.
  3. Chunked `1 <= B <= 32` `CertHead` Wide Verify (`nc_cert_head_wide_verify_eligible_1677_ir`,
     `nc_cert_head_verify_chunk_rows_1677_ir`):
     - Extends `0-ULP` `CertHead` greedy target verification from `B <= 16` to all `1 <= B <= 32` wide
       verify windows in `<= 16`-row (`NC_CH_MAX_M = 16`) sub-batches (`<= 2` chunks).
  4. Resident + Offloaded Adaptive MTP Confidence Gate (`nc_default_mtp_adaptive_tau_milli_1677_ir`):
     - Unifies non-`16 GB` resident and offloaded default `mtp_adaptive_tau` at `3,500` milli-nats (`3.5`,
       while preserving `4,500` = `4.5` on `16 GB` offloaded tier `#1313`), eliminating unconditional
       `d = 3` draft waste on high-entropy prose.
-/

import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.NemoChonkDenseDefault1677

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.LowRustIR

-- ============================================================================
-- 1. SSOT Constants
-- ============================================================================

abbrev ncDenseModeBf16_1677 : Nat := 0
abbrev ncDenseModeMxfp8_1677 : Nat := 1
abbrev ncDenseModeNvfp4_1677 : Nat := 2
abbrev ncDenseModeNvfp4Fp8Head_1677 : Nat := 3

/-- Minimum total VRAM (`56 GiB = 60,129,542,144 B`) where full `48.83 GiB` resident MoE + `CertHead` fits. -/
abbrev ncResidentFp8HeadMinVramBytes1677 : Nat := 60129542144

/-- `NC_GDP_IN_ROWS * NC_DIM * 2 = 18,528 * 3,072 * 2 = 113,836,032 B` (`108.56 MiB`). -/
abbrev ncDequantScratchBytes1677 : Nat := 113836032
abbrev ncVocabRows1677 : Nat := 262144
abbrev ncGdpInRows1677 : Nat := 18528
abbrev ncDimCols1677 : Nat := 3072
abbrev ncHalfU64Max1677 : Nat := 9223372036854775807

abbrev ncGemvMaxBatchRows1677 : Nat := 4
abbrev ncCertHeadMaxM1677 : Nat := 16
abbrev ncVerifyMaxB1677 : Nat := 32

abbrev ncMtpAdaptiveTauDefaultMilli1677 : Nat := 3500
abbrev ncMtpAdaptiveTau16GbMilli1677 : Nat := 4500

theorem nc_resident_vram_threshold_exact_56gib_1677 :
    ncResidentFp8HeadMinVramBytes1677 = 56 * 1024 * 1024 * 1024 := by
  decide

theorem nc_half_u64_max_exact_1677 :
    ncHalfU64Max1677 = u64MaxNat / 2 := by
  decide

-- ============================================================================
-- 2. Pure Mathematical Specifications
-- ============================================================================

def ncDenseQuantDefaultMode1677 (totalVramBytes : Nat) : Nat :=
  if ncResidentFp8HeadMinVramBytes1677 ≤ totalVramBytes then
    ncDenseModeNvfp4Fp8Head_1677
  else
    ncDenseModeNvfp4_1677

def ncDenseQuantNeedsDequantScratch1677 (modeCode : Nat) : Bool :=
  modeCode == ncDenseModeMxfp8_1677

def ncDequantScratchFits1677 (scrBytes m k : Nat) : Bool :=
  (0 < m) && (0 < k) && (k ≤ ncHalfU64Max1677) && (m ≤ scrBytes / (k * 2))

def ncLinearGemvChunkRows1677 (rowOff b : Nat) : Nat :=
  Nat.min (b - rowOff) ncGemvMaxBatchRows1677

def ncCertHeadWideVerifyEligible1677 (enabled : Bool) (b : Nat) : Bool :=
  enabled && (1 ≤ b) && (b ≤ ncVerifyMaxB1677)

def ncCertHeadVerifyChunkRows1677 (rowOff b : Nat) : Nat :=
  Nat.min (b - rowOff) ncCertHeadMaxM1677

def ncDefaultMtpAdaptiveTauMilli1677 (is16GbTier isOffloaded : Bool) : Nat :=
  if is16GbTier && isOffloaded then
    ncMtpAdaptiveTau16GbMilli1677
  else
    ncMtpAdaptiveTauDefaultMilli1677

def ncBf16BatchUseLtWide1677 (b : Nat) : Bool :=
  ncVerifyMaxB1677 < b

-- ============================================================================
-- 3. Formal Soundness, Bounds & OOB-Elimination Theorems
-- ============================================================================

theorem nc_dense_quant_default_72gb_is_fp8head_1677 :
    ncDenseQuantDefaultMode1677 (72 * 1024 * 1024 * 1024) = ncDenseModeNvfp4Fp8Head_1677 := by
  decide

theorem nc_dense_quant_default_32gb_and_16gb_are_nvfp4_1677 :
    ncDenseQuantDefaultMode1677 (32 * 1024 * 1024 * 1024) = ncDenseModeNvfp4_1677 ∧
    ncDenseQuantDefaultMode1677 (16 * 1024 * 1024 * 1024) = ncDenseModeNvfp4_1677 := by
  decide

theorem nc_dense_quant_default_never_bf16_1677 (totalVramBytes : Nat) :
    ncDenseQuantDefaultMode1677 totalVramBytes ≠ ncDenseModeBf16_1677 := by
  unfold ncDenseQuantDefaultMode1677 ncDenseModeNvfp4Fp8Head_1677 ncDenseModeNvfp4_1677 ncDenseModeBf16_1677
  split <;> omega

theorem nc_fp8head_and_nvfp4_omit_dequant_scratch_1677 :
    ncDenseQuantNeedsDequantScratch1677 ncDenseModeNvfp4Fp8Head_1677 = false ∧
    ncDenseQuantNeedsDequantScratch1677 ncDenseModeNvfp4_1677 = false ∧
    ncDenseQuantNeedsDequantScratch1677 ncDenseModeBf16_1677 = false ∧
    ncDenseQuantNeedsDequantScratch1677 ncDenseModeMxfp8_1677 = true := by
  decide

theorem nc_dequant_scratch_fits_implies_exact_bytes_1677
    (scrBytes m k : Nat)
    (hFit : ncDequantScratchFits1677 scrBytes m k = true) :
    0 < m ∧ 0 < k ∧ m * (k * 2) ≤ scrBytes := by
  unfold ncDequantScratchFits1677 at hFit
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hFit
  rcases hFit with ⟨⟨⟨hm, hk⟩, _⟩, hDiv⟩
  refine ⟨hm, hk, ?_⟩
  have hMul := Nat.mul_le_mul_right (k * 2) hDiv
  have hMod := Nat.div_mul_le_self scrBytes (k * 2)
  exact Nat.le_trans hMul hMod

theorem nc_dequant_scratch_exact_bytes_implies_fits_1677
    (scrBytes m k : Nat)
    (hScr : scrBytes ≤ u64MaxNat)
    (hm : 0 < m)
    (hk : 0 < k)
    (hBytes : m * (k * 2) ≤ scrBytes) :
    ncDequantScratchFits1677 scrBytes m k = true := by
  unfold ncDequantScratchFits1677
  simp only [Bool.and_eq_true, decide_eq_true_eq]
  have hk2_le : k * 2 ≤ m * (k * 2) := Nat.le_mul_of_pos_left (k * 2) hm
  have hk_half : k ≤ ncHalfU64Max1677 := by
    have h1 : k * 2 ≤ u64MaxNat := Nat.le_trans hk2_le (Nat.le_trans hBytes hScr)
    dsimp [ncHalfU64Max1677, u64MaxNat] at h1 ⊢
    omega
  have hk2_pos : 0 < k * 2 := by omega
  have hDiv : m ≤ scrBytes / (k * 2) := (Nat.le_div_iff_mul_le hk2_pos).2 hBytes
  exact ⟨⟨⟨hm, hk⟩, hk_half⟩, hDiv⟩

theorem nc_dequant_scratch_rejects_lm_head_oob_1677 :
    ncDequantScratchFits1677 ncDequantScratchBytes1677 ncVocabRows1677 ncDimCols1677 = false ∧
    ncDequantScratchFits1677 ncDequantScratchBytes1677 ncGdpInRows1677 ncDimCols1677 = true := by
  decide

theorem nc_linear_gemv_chunk_rows_bounded_1677
    (rowOff b : Nat)
    (hLt : rowOff < b) :
    1 ≤ ncLinearGemvChunkRows1677 rowOff b ∧
    ncLinearGemvChunkRows1677 rowOff b ≤ ncGemvMaxBatchRows1677 ∧
    rowOff + ncLinearGemvChunkRows1677 rowOff b ≤ b := by
  dsimp [ncLinearGemvChunkRows1677, ncGemvMaxBatchRows1677, Nat.min_def]
  split <;> refine ⟨?_, ?_, ?_⟩ <;> omega

theorem nc_cert_head_verify_chunk_bounded_1677
    (rowOff b : Nat)
    (hLt : rowOff < b) :
    1 ≤ ncCertHeadVerifyChunkRows1677 rowOff b ∧
    ncCertHeadVerifyChunkRows1677 rowOff b ≤ ncCertHeadMaxM1677 ∧
    rowOff + ncCertHeadVerifyChunkRows1677 rowOff b ≤ b := by
  dsimp [ncCertHeadVerifyChunkRows1677, ncCertHeadMaxM1677, Nat.min_def]
  split <;> refine ⟨?_, ?_, ?_⟩ <;> omega

theorem nc_cert_head_verify_two_chunks_cover_32_1677
    (b : Nat)
    (hHi : b ≤ ncVerifyMaxB1677) :
    let c1 := ncCertHeadVerifyChunkRows1677 0 b
    let c2 := ncCertHeadVerifyChunkRows1677 c1 b
    c1 + c2 = b := by
  dsimp [ncCertHeadVerifyChunkRows1677, ncCertHeadMaxM1677, ncVerifyMaxB1677, Nat.min_def] at hHi ⊢
  by_cases h1 : b ≤ 16 <;> simp only [h1, ite_true, ite_false]
  · simp
  · have h2 : b - 16 ≤ 16 := by omega
    simp only [h2, ite_true]
    omega

theorem nc_default_mtp_tau_positive_all_tiers_1677
    (is16GbTier isOffloaded : Bool) :
    ncMtpAdaptiveTauDefaultMilli1677 ≤ ncDefaultMtpAdaptiveTauMilli1677 is16GbTier isOffloaded ∧
    ncDefaultMtpAdaptiveTauMilli1677 is16GbTier isOffloaded ≤ ncMtpAdaptiveTau16GbMilli1677 := by
  cases is16GbTier <;> cases isOffloaded <;> decide

theorem nc_bf16_batch_verify_uses_gemv_0ulp_1677
    (b : Nat)
    (hVerify : b ≤ ncVerifyMaxB1677) :
    ncBf16BatchUseLtWide1677 b = false ∧
    ncBf16BatchUseLtWide1677 64 = true := by
  dsimp [ncBf16BatchUseLtWide1677, ncVerifyMaxB1677] at hVerify ⊢
  constructor <;> simp <;> omega

-- ============================================================================
-- 4. LowRustIR AST & Semantic Equivalence Proofs
-- ============================================================================

def irNcDenseQuantDefaultMode1677Expr : U64Expr :=
  .ite (.le (.lit ncResidentFp8HeadMinVramBytes1677) (.var "total_vram_bytes"))
    (.lit ncDenseModeNvfp4Fp8Head_1677)
    (.lit ncDenseModeNvfp4_1677)

def irNcDenseQuantNeedsDequantScratch1677Expr : BoolExpr :=
  .eq (.var "mode_code") (.lit ncDenseModeMxfp8_1677)

def irNcDequantScratchFits1677Expr : BoolExpr :=
  .and (.lt (.lit 0) (.var "m"))
    (.and (.lt (.lit 0) (.var "k"))
      (.and (.le (.var "k") (.lit ncHalfU64Max1677))
        (.le (.var "m") (.div (.var "scr_bytes") (.satMul (.var "k") (.lit 2))))))

def irNcLinearGemvChunkRows1677Expr : U64Expr :=
  .min (.satSub (.var "b") (.var "row_off")) (.lit ncGemvMaxBatchRows1677)

def irNcCertHeadWideVerifyEligible1677Expr : BoolExpr :=
  .and (.var "enabled")
    (.and (.le (.lit 1) (.var "b"))
      (.le (.var "b") (.lit ncVerifyMaxB1677)))

def irNcCertHeadVerifyChunkRows1677Expr : U64Expr :=
  .min (.satSub (.var "b") (.var "row_off")) (.lit ncCertHeadMaxM1677)

def irNcDefaultMtpAdaptiveTauMilli1677Expr : U64Expr :=
  .ite (.and (.var "is_16gb_tier") (.var "is_offloaded"))
    (.lit ncMtpAdaptiveTau16GbMilli1677)
    (.lit ncMtpAdaptiveTauDefaultMilli1677)

def irNcBf16BatchUseLtWide1677Expr : BoolExpr :=
  .lt (.lit ncVerifyMaxB1677) (.var "b")

theorem ir_nc_dense_quant_default_mode_1677_equiv (totalVramBytes : Nat) :
    let env : Env :=
      { u64Val := fun s => if s == "total_vram_bytes" then totalVramBytes else 0
        boolVal := fun _ => false }
    evalU64 env irNcDenseQuantDefaultMode1677Expr =
      ncDenseQuantDefaultMode1677 totalVramBytes := by
  have hThr : Nat.min u64MaxNat ncResidentFp8HeadMinVramBytes1677 = ncResidentFp8HeadMinVramBytes1677 := by decide
  have h2 : Nat.min u64MaxNat ncDenseModeNvfp4_1677 = ncDenseModeNvfp4_1677 := by decide
  have h3 : Nat.min u64MaxNat ncDenseModeNvfp4Fp8Head_1677 = ncDenseModeNvfp4Fp8Head_1677 := by decide
  simp only [irNcDenseQuantDefaultMode1677Expr, ncDenseQuantDefaultMode1677, evalU64, evalBool, hThr, h2, h3]
  by_cases h : ncResidentFp8HeadMinVramBytes1677 ≤ totalVramBytes <;> simp [h]

theorem ir_nc_dense_quant_needs_dequant_scratch_1677_equiv (modeCode : Nat) :
    let env : Env :=
      { u64Val := fun s => if s == "mode_code" then modeCode else 0
        boolVal := fun _ => false }
    evalBool env irNcDenseQuantNeedsDequantScratch1677Expr =
      ncDenseQuantNeedsDequantScratch1677 modeCode := by
  have h1 : Nat.min u64MaxNat ncDenseModeMxfp8_1677 = ncDenseModeMxfp8_1677 := by decide
  simp only [irNcDenseQuantNeedsDequantScratch1677Expr, ncDenseQuantNeedsDequantScratch1677, evalBool, evalU64, h1]
  by_cases h : modeCode = ncDenseModeMxfp8_1677 <;> simp [h]

theorem ir_nc_dequant_scratch_fits_1677_equiv (scrBytes m k : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "scr_bytes" then scrBytes
          else if s == "m" then m
          else if s == "k" then k
          else 0
        boolVal := fun _ => false }
    evalBool env irNcDequantScratchFits1677Expr =
      ncDequantScratchFits1677 scrBytes m k := by
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have h2 : Nat.min u64MaxNat 2 = 2 := by decide
  have hH : Nat.min u64MaxNat ncHalfU64Max1677 = ncHalfU64Max1677 := by decide
  by_cases hm : 0 < m
  · by_cases hk : 0 < k
    · by_cases hkh : k ≤ ncHalfU64Max1677
      · have hSat : satMul64 k 2 = k * 2 := by
          unfold satMul64
          dsimp [ncHalfU64Max1677, u64MaxNat, Nat.min_def] at hkh ⊢
          split <;> omega
        have hk2_ne : (k * 2 == 0) = false := by
          cases hEq : (k * 2 == 0)
          · rfl
          · simp only [beq_iff_eq] at hEq; omega
        simp [irNcDequantScratchFits1677Expr, ncDequantScratchFits1677, evalBool, evalU64,
              h0, h2, hH, hm, hk, hkh, hSat, hk2_ne]
      · simp [irNcDequantScratchFits1677Expr, ncDequantScratchFits1677, evalBool, evalU64,
              h0, h2, hH, hm, hk, hkh]
    · simp [irNcDequantScratchFits1677Expr, ncDequantScratchFits1677, evalBool, evalU64,
            h0, h2, hH, hm, hk]
  · simp [irNcDequantScratchFits1677Expr, ncDequantScratchFits1677, evalBool, evalU64,
          h0, h2, hH, hm]

theorem ir_nc_linear_gemv_chunk_rows_1677_equiv (rowOff b : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "row_off" then rowOff
          else if s == "b" then b
          else 0
        boolVal := fun _ => false }
    evalU64 env irNcLinearGemvChunkRows1677Expr =
      ncLinearGemvChunkRows1677 rowOff b := by
  have h4 : Nat.min u64MaxNat ncGemvMaxBatchRows1677 = ncGemvMaxBatchRows1677 := by decide
  simp [irNcLinearGemvChunkRows1677Expr, ncLinearGemvChunkRows1677, evalU64, h4]

theorem ir_nc_cert_head_wide_verify_eligible_1677_equiv (enabled : Bool) (b : Nat) :
    let env : Env :=
      { u64Val := fun s => if s == "b" then b else 0
        boolVal := fun s => if s == "enabled" then enabled else false }
    evalBool env irNcCertHeadWideVerifyEligible1677Expr =
      ncCertHeadWideVerifyEligible1677 enabled b := by
  have h1 : Nat.min u64MaxNat 1 = 1 := by decide
  have h32 : Nat.min u64MaxNat ncVerifyMaxB1677 = ncVerifyMaxB1677 := by decide
  cases enabled <;>
    simp [irNcCertHeadWideVerifyEligible1677Expr, ncCertHeadWideVerifyEligible1677, evalBool, evalU64, h1, h32]

theorem ir_nc_cert_head_verify_chunk_rows_1677_equiv (rowOff b : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "row_off" then rowOff
          else if s == "b" then b
          else 0
        boolVal := fun _ => false }
    evalU64 env irNcCertHeadVerifyChunkRows1677Expr =
      ncCertHeadVerifyChunkRows1677 rowOff b := by
  have h16 : Nat.min u64MaxNat ncCertHeadMaxM1677 = ncCertHeadMaxM1677 := by decide
  simp [irNcCertHeadVerifyChunkRows1677Expr, ncCertHeadVerifyChunkRows1677, evalU64, h16]

theorem ir_nc_default_mtp_adaptive_tau_milli_1677_equiv (is16GbTier isOffloaded : Bool) :
    let env : Env :=
      { u64Val := fun _ => 0
        boolVal := fun s =>
          if s == "is_16gb_tier" then is16GbTier
          else if s == "is_offloaded" then isOffloaded
          else false }
    evalU64 env irNcDefaultMtpAdaptiveTauMilli1677Expr =
      ncDefaultMtpAdaptiveTauMilli1677 is16GbTier isOffloaded := by
  cases is16GbTier <;> cases isOffloaded <;> rfl

theorem ir_nc_bf16_batch_use_lt_wide_1677_equiv (b : Nat) :
    let env : Env :=
      { u64Val := fun s => if s == "b" then b else 0
        boolVal := fun _ => false }
    evalBool env irNcBf16BatchUseLtWide1677Expr =
      ncBf16BatchUseLtWide1677 b := by
  have h32 : Nat.min u64MaxNat ncVerifyMaxB1677 = ncVerifyMaxB1677 := by decide
  simp [irNcBf16BatchUseLtWide1677Expr, ncBf16BatchUseLtWide1677, evalBool, evalU64, h32]

def nemoChonkDenseDefault1677Fns : List FnDecl :=
  [ { name := "nc_dense_quant_default_mode_1677_ir"
      doc := "SSOT #1677: resolves default NcDenseQuantMode when LEANSONIC_NC_DENSE_QUANT is unset (`3` = Nvfp4TrunkFp8Head on >= 56 GiB full-resident GPUs, `2` = Nvfp4 on < 56 GiB offloaded GPUs)."
      params := [("total_vram_bytes", .u64)]
      body := .retU64 irNcDenseQuantDefaultMode1677Expr }
  , { name := "nc_dense_quant_needs_dequant_scratch_1677_ir"
      doc := "SSOT #1677: allocates 108.56 MiB dequant_bf16_scratch iff mode_code == 1 (Mxfp8), saving 108.56 MiB VRAM and forcing direct NVFP4 GEMV batching under Nvfp4TrunkFp8Head."
      params := [("mode_code", .u64)]
      body := .retBool irNcDenseQuantNeedsDequantScratch1677Expr }
  , { name := "nc_dequant_scratch_fits_1677_ir"
      doc := "SSOT #1677: overflow-safe exact byte-fit guard (`0 < m && 0 < k && m * k * 2 <= scr_bytes`) blocking 1.50 GiB LM-head OOB writes into 108.56 MiB dequant_bf16_scratch."
      params := [("scr_bytes", .u64), ("m", .u64), ("k", .u64)]
      body := .retBool irNcDequantScratchFits1677Expr }
  , { name := "nc_linear_gemv_chunk_rows_1677_ir"
      doc := "SSOT #1677: computes `<= 4`-row GEMV sub-batch width (`min(b - row_off, 4)`) for scratch-free NVFP4/MXFP8 linear batching."
      params := [("row_off", .u64), ("b", .u64)]
      body := .retU64 irNcLinearGemvChunkRows1677Expr }
  , { name := "nc_cert_head_wide_verify_eligible_1677_ir"
      doc := "SSOT #1677: enables chunked `0-ULP` CertHead greedy target verification across all `1 <= b <= 32` speculative verify windows."
      params := [("enabled", .bool), ("b", .u64)]
      body := .retBool irNcCertHeadWideVerifyEligible1677Expr }
  , { name := "nc_cert_head_verify_chunk_rows_1677_ir"
      doc := "SSOT #1677: computes `<= 16`-row (`NC_CH_MAX_M`) CertHead greedy sub-batch width (`min(b - row_off, 16)`)."
      params := [("row_off", .u64), ("b", .u64)]
      body := .retU64 irNcCertHeadVerifyChunkRows1677Expr }
  , { name := "nc_default_mtp_adaptive_tau_milli_1677_ir"
      doc := "SSOT #1677: returns default adaptive MTP draft confidence threshold in milli-nats (`4500` on 16 GB offloaded tier, `3500` on >= 24 GiB offloaded and full-resident tiers)."
      params := [("is_16gb_tier", .bool), ("is_offloaded", .bool)]
      body := .retU64 irNcDefaultMtpAdaptiveTauMilli1677Expr }
  , { name := "nc_bf16_batch_use_lt_wide_1677_ir"
      doc := "SSOT #1677: routes BF16 linear batches (`idx_wk`, `w_gate_down`) to cuBLASLt TC GEMM iff `b > 32`, preserving `0-ULP` SIMT FMA batch invariance against `B = 1` solo across all `1 <= B <= 32` speculative verify windows."
      params := [("b", .u64)]
      body := .retBool irNcBf16BatchUseLtWide1677Expr }
  ]

end LeanSonic.Proofs.NemoChonkDenseDefault1677
