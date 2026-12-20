/-
  LeanSonic — Self-SSOT % Audit #12: Mistral-5-Nano (`nemochonk_gpu/`) SSOT (`#1285`, `#1282`)
  ============================================================================
  Single Source of Truth (SSOT) constants and LowRustIR guards covering all 8
  files in `crates/leansonic-core/src/nemochonk_gpu/`:
    `mod.rs`, `prefill_macro.rs`, `dense_quant.rs`, `cublaslt_bf16.rs`,
    `tekken.rs`, `cpu_moe.rs`, `mtp.rs`, `offload.rs`.
-/

import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR
import LeanSonic.Proofs.NemoChonk

namespace LeanSonic.Proofs.NemoChonkV381Ssot1285

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.LowRustIR
open LeanSonic.Proofs.NemoChonk

-- ============================================================================
-- 1. Core Architecture, Macro-Prefill, cuBLASLt BF16, Offload & Tekken Constants
-- ============================================================================

def ncMoeLayers1285 : Nat := 28
def ncGdpConvCh1285 : Nat :=
  ncGdpQkHeads * (ncGdpQkHeadDim + ncGdpHouseholder * (ncGdpQkHeadDim + ncGdpVHeadDim))
def ncGdpVTotal1285 : Nat := ncGdpQkHeads * ncGdpVHeadDim
def ncGdpInRows1285 : Nat :=
  ncGdpConvCh1285 + ncGdpVTotal1285 + ncGdpQkHeads * ncGdpHouseholder + ncGdpQkHeads
def ncPrefillChunk1285 : Nat := 128
def ncDsaSplitKv1285 : Nat := 8
def ncEpsRmsStr1285 : String := "1.0e-5"
def ncEpsIdxLnStr1285 : String := "1.0e-6"
def ncWideMaxForgetStr1285 : String := "0.1"

def ncMacroSubB1285 : Nat := 512
def ncMacroIdxSubB1285 : Nat := 128
def ncWaveMaxPairs1285 : Nat := 4096
def ncWaveMaxTiles1285 : Nat := 512
def ncLayerMaxTiles1285 : Nat := 8192
def ncColdWaveExps1285 : Nat := 8

def ncCublasStatusSuccess1285 : Nat := 0
def ncCublasOpN1285 : Nat := 0
def ncCublasOpT1285 : Nat := 1
def ncCublasCompute32F1285 : Nat := 68
def ncCudaR32F1285 : Nat := 0
def ncCudaR16BF1285 : Nat := 14
def ncCublasLtDescTransA1285 : Nat := 3
def ncCublasLtDescTransB1285 : Nat := 4
def ncCublasLtPrefMaxWs1285 : Nat := 1

def ncCpuMoeMaxB1285 : Nat := 4
def ncCpuMoeMaxExperts1285 : Nat := 12
def ncCpuAccumRingSlots1285 : Nat := 32
def ncCpuAccumSlotFloats1285 : Nat := ncCpuMoeMaxB1285 * ncExpertLatentDim
def ncCpuAccumSlotBytes1285 : Nat := ncCpuAccumSlotFloats1285 * 4

def ncTekkenTokUnk1285 : Nat := 0
def ncTekkenTokBos1285 : Nat := 1
def ncTekkenTokEos1285 : Nat := 2
def ncTekkenTokInst1285 : Nat := 3
def ncTekkenTokInstEnd1285 : Nat := 4
def ncTekkenTokSys1285 : Nat := 17
def ncTekkenTokSysEnd1285 : Nat := 18
def ncTekkenTokThink1285 : Nat := 34
def ncTekkenTokThinkEnd1285 : Nat := 35
def ncTekkenTokModelSettings1285 : Nat := 36
def ncTekkenTokModelSettingsEnd1285 : Nat := 37

def ncTekkenClassUpper1285 : Nat := 1
def ncTekkenClassLower1285 : Nat := 2
def ncTekkenClassUncased1285 : Nat := 3
def ncTekkenClassMark1285 : Nat := 4
def ncTekkenClassNumber1285 : Nat := 5
def ncTekkenClassSpace1285 : Nat := 6

-- ============================================================================
-- 2. LowRustIR Pure Guards (`nemochonk_gpu/*.rs` + `#1282` MTP Speculation Guard)
-- ============================================================================

def irNcMacroSubBatchLen1285Expr : U64Expr :=
  .min (.var "rem") (.var "cap")

def irNcMacroSubBatchLen1285Fn : FnDecl :=
  { name := "nc_macro_sub_batch_len_1285_ir"
    doc := "SSOT #1285: NemoChonk macro-prefill sub-batch length `min(rem, cap)`."
    params := [("rem", .u64), ("cap", .u64)]
    body := .retU64 irNcMacroSubBatchLen1285Expr }

def irNcMacroWavePairFits1285Expr : BoolExpr :=
  .le (.satAdd (.var "cur_pairs") (.var "add_pairs")) (.lit ncWaveMaxPairs1285)

def irNcMacroWavePairFits1285Fn : FnDecl :=
  { name := "nc_macro_wave_pair_fits_1285_ir"
    doc := "SSOT #1285: true iff adding `add_pairs` fits within `NC_WAVE_MAX_PAIRS` (4096)."
    params := [("cur_pairs", .u64), ("add_pairs", .u64)]
    body := .retBool irNcMacroWavePairFits1285Expr }

def irNcMacroTileFits1285Expr : BoolExpr :=
  .lt (.var "cur_tiles") (.var "max_tiles")

def irNcMacroTileFits1285Fn : FnDecl :=
  { name := "nc_macro_tile_fits_1285_ir"
    doc := "SSOT #1285: true iff wave/layer tile cursor is strictly below capacity."
    params := [("cur_tiles", .u64), ("max_tiles", .u64)]
    body := .retBool irNcMacroTileFits1285Expr }

def irNcMacroColdWaveExpFits1285Expr : BoolExpr :=
  .lt (.var "cur_exps") (.lit ncColdWaveExps1285)

def irNcMacroColdWaveExpFits1285Fn : FnDecl :=
  { name := "nc_macro_cold_wave_exp_fits_1285_ir"
    doc := "SSOT #1285: true iff cold-expert wave has room below `NC_COLD_WAVE_EXPS` (8)."
    params := [("cur_exps", .u64)]
    body := .retBool irNcMacroColdWaveExpFits1285Expr }

def irNcCublasLtBf16StatusOk1285Expr : BoolExpr :=
  .eq (.var "status") (.lit ncCublasStatusSuccess1285)

def irNcCublasLtBf16StatusOk1285Fn : FnDecl :=
  { name := "nc_cublaslt_bf16_status_ok_1285_ir"
    doc := "SSOT #1285: true iff cuBLASLt BF16 status equals `CUBLAS_STATUS_SUCCESS` (0)."
    params := [("status", .u64)]
    body := .retBool irNcCublasLtBf16StatusOk1285Expr }

def irNcDenseQuantDimsValid1285Expr : BoolExpr :=
  .and (.lt (.lit 0) (.var "rows"))
    (.and (.lt (.lit 0) (.var "cols"))
      (.and (.lt (.lit 0) (.var "blk"))
        (.eq (.mod (.var "cols") (.var "blk")) (.lit 0))))

def irNcDenseQuantDimsValid1285Fn : FnDecl :=
  { name := "nc_dense_quant_dims_valid_1285_ir"
    doc := "SSOT #1285: true iff dense quantization matrix dims are non-zero and `cols % blk == 0`."
    params := [("rows", .u64), ("cols", .u64), ("blk", .u64)]
    body := .retBool irNcDenseQuantDimsValid1285Expr }

/-- Overflow-safe `#1282` / `#1285` MTP speculation eligibility guard:
    - When `kv_int8 = true`: speculative verify works up to `max_ctx` (`pos + 4 <= max_ctx`).
    - When `kv_int8 = false` (BF16 KV): DSA verify cap is `min(2048, max_ctx)` (`pos + 4 <= min(2048, max_ctx)`). -/
def irNcMtpCanSpeculate1285Expr : BoolExpr :=
  .letU64 "limit"
    (.ite (.var "kv_int8") (.var "max_ctx") (.min (.lit ncDsaTopK) (.var "max_ctx")))
    (.and (.le (.lit ncMtpVerifyMaxB) (.var "limit"))
      (.le (.var "pos") (.satSub (.var "limit") (.lit ncMtpVerifyMaxB))))

def irNcMtpCanSpeculate1285Fn : FnDecl :=
  { name := "nc_mtp_can_speculate_1285_ir"
    doc := "SSOT #1282/#1285: overflow-safe check that NemoChonk MTP can run a speculative verify cycle from `pos`."
    params := [("pos", .u64), ("max_ctx", .u64), ("kv_int8", .bool)]
    body := .retBool irNcMtpCanSpeculate1285Expr }

def irNcCpuMoeBatchValid1285Expr : BoolExpr :=
  .and (.le (.lit 1) (.var "b"))
    (.and (.le (.var "b") (.lit ncCpuMoeMaxB1285))
      (.le (.var "n_exps") (.lit ncCpuMoeMaxExperts1285)))

def irNcCpuMoeBatchValid1285Fn : FnDecl :=
  { name := "nc_cpu_moe_batch_valid_1285_ir"
    doc := "SSOT #1285: true iff CPU MoE batch size (`1..=4`) and cold expert count (`<= 12`) are in bounds."
    params := [("b", .u64), ("n_exps", .u64)]
    body := .retBool irNcCpuMoeBatchValid1285Expr }

def irNcTekkenIsStopTok1285Expr : BoolExpr :=
  .eq (.var "tok") (.lit ncTekkenTokEos1285)

def irNcTekkenIsStopTok1285Fn : FnDecl :=
  { name := "nc_tekken_is_stop_tok_1285_ir"
    doc := "SSOT #1285: true iff Tekken token ID equals `TOK_EOS` (2)."
    params := [("tok", .u64)]
    body := .retBool irNcTekkenIsStopTok1285Expr }

def irNcOffloadRingSlot1285Expr : U64Expr :=
  .mod (.var "seq") (.lit ncCpuAccumRingSlots1285)

def irNcOffloadRingSlot1285Fn : FnDecl :=
  { name := "nc_offload_ring_slot_1285_ir"
    doc := "SSOT #1285: CPU MoE accumulation ring slot index (`seq % 32`)."
    params := [("seq", .u64)]
    body := .retU64 irNcOffloadRingSlot1285Expr }

def nemoChonkV381Ssot1285Fns : List FnDecl :=
  [ irNcMacroSubBatchLen1285Fn
  , irNcMacroWavePairFits1285Fn
  , irNcMacroTileFits1285Fn
  , irNcMacroColdWaveExpFits1285Fn
  , irNcCublasLtBf16StatusOk1285Fn
  , irNcDenseQuantDimsValid1285Fn
  , irNcMtpCanSpeculate1285Fn
  , irNcCpuMoeBatchValid1285Fn
  , irNcTekkenIsStopTok1285Fn
  , irNcOffloadRingSlot1285Fn ]

-- ============================================================================
-- 3. Formal Safety, Geometry & `#1282` Monotonicity Proofs (`0 sorry`, `0` axioms)
-- ============================================================================

theorem nc_v381_geometry_identities_1285 :
    ncGdpConvCh1285 = 16896 ∧
    ncGdpVTotal1285 = 1536 ∧
    ncGdpInRows1285 = 18528 ∧
    ncCpuAccumSlotFloats1285 = 3072 ∧
    ncCpuAccumSlotBytes1285 = 12288 := by
  decide

theorem ir_nc_offload_ring_slot_bounded_1285 (env : Env) :
    evalU64 env irNcOffloadRingSlot1285Expr < ncCpuAccumRingSlots1285 := by
  simp [irNcOffloadRingSlot1285Expr, evalU64, ncCpuAccumRingSlots1285, u64MaxNat]
  exact Nat.mod_lt _ (by omega)

theorem ir_nc_macro_sub_batch_len_bounded_1285 (env : Env) :
    evalU64 env irNcMacroSubBatchLen1285Expr ≤ env.u64Val "rem" ∧
    evalU64 env irNcMacroSubBatchLen1285Expr ≤ env.u64Val "cap" := by
  simp only [irNcMacroSubBatchLen1285Expr, evalU64, Nat.min_def]
  by_cases h : env.u64Val "rem" ≤ env.u64Val "cap" <;> simp [h] <;> omega

/-- **Theorem (`ir_nc_mtp_bf16_past_2044_never_speculates_1282`, Issue `#1282`)**:
    In BF16 KV mode (`kv_int8 = false`), for any prompt/context position `pos ≥ 2045`,
    `nc_mtp_can_speculate_1285_ir` is strictly `false` — and because decoding only increases
    `pos`, no subsequent step can ever enter speculative verify, justifying skipping MTP
    prefill history synchronization completely for `pos ≥ 2045` when `kv_int8 = false`. -/
theorem ir_nc_mtp_bf16_past_2044_never_speculates_1282 (env : Env)
    (hBf16 : env.boolVal "kv_int8" = false)
    (hPos : 2045 ≤ env.u64Val "pos") :
    evalBool env irNcMtpCanSpeculate1285Expr = false := by
  simp [irNcMtpCanSpeculate1285Expr, evalBool, evalU64, Env.bindU64,
    hBf16, ncDsaTopK, ncMtpVerifyMaxB, ncMtpDepth, u64MaxNat, Nat.min_def]
  split <;> omega

/-- **Theorem (`ir_nc_mtp_can_speculate_monotone_1282`)**:
    Once `nc_mtp_can_speculate_1285_ir` is `false` at `pos0`, it remains `false` for every
    `pos1 ≥ pos0` under the same `(max_ctx, kv_int8)`. -/
theorem ir_nc_mtp_can_speculate_monotone_1282
    (pos0 pos1 maxCtx : Nat) (kvInt8 : Bool)
    (hLe : pos0 ≤ pos1)
    (hFalse : evalBool
      { u64Val := fun s => match s with | "pos" => pos0 | "max_ctx" => maxCtx | _ => 0
        boolVal := fun s => match s with | "kv_int8" => kvInt8 | _ => false }
      irNcMtpCanSpeculate1285Expr = false) :
    evalBool
      { u64Val := fun s => match s with | "pos" => pos1 | "max_ctx" => maxCtx | _ => 0
        boolVal := fun s => match s with | "kv_int8" => kvInt8 | _ => false }
      irNcMtpCanSpeculate1285Expr = false := by
  cases kvInt8 <;>
    simp [irNcMtpCanSpeculate1285Expr, evalBool, evalU64, Env.bindU64,
      ncDsaTopK, ncMtpVerifyMaxB, ncMtpDepth, u64MaxNat, Nat.min_def] at hFalse ⊢
  · by_cases hM : 2048 ≤ maxCtx <;> simp [hM] at hFalse ⊢ <;> omega
  · omega

end LeanSonic.Proofs.NemoChonkV381Ssot1285
