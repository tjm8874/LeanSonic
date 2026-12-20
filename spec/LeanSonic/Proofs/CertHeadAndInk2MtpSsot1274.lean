/-
  LeanSonic — Self-SSOT % Audit #11 (`#1274`)
  ============================================================================
  Single Source of Truth (SSOT) constants and LowRustIR guards for:
    1. `crates/leansonic-core/src/qwen4_gpu/cert_rounding.rs`
    2. `crates/leansonic-core/src/qwen4_gpu/cert_head.rs`
    3. `crates/leansonic-core/src/inkling2_mtp.rs`
    4. `crates/leansonic-core/src/inkling2_memt.rs`
-/

import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.CertHeadAndInk2MtpSsot1274

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.LowRustIR

-- ============================================================================
-- 1. Certunda & Certified LM Head Constants (`cert_rounding.rs`, `cert_head.rs`)
-- ============================================================================

def q4KvFlagIntBase2Max1274 : Nat := 256
def q4CertGammaMarginStr1274 : String := "1.25e-4"
def q4CertUnderflowFloorStr1274 : String := "1e-35"
def q4CertBaseExpStr1274 : String := "-1074"
def q4CertF32ExpMask1274 : Nat := 0x7F800000
def q4CertF32FracMask1274 : Nat := 0x007FFFFF

def q4ChMaxM1274 : Nat := 16
def q4ChMaxMWide1274 : Nat := 64
def q4ChMaxSuspects1274 : Nat := 16384
def q4ChTopkMax1274 : Nat := 64
def q4ChTopkVerifyCtas1274 : Nat := 16

-- ============================================================================
-- 2. Inkling-2-Mini MTP & MemT Constants (`inkling2_mtp.rs`, `inkling2_memt.rs`)
-- ============================================================================

def ink2MtpBDraft1274 : Nat := 8
def ink2MtpRMarkov1274 : Nat := 256
def ink2MtpHd1274 : Nat := 128
def ink2MtpDff1274 : Nat := 9216
def ink2MtpLocalRing1274 : Nat := 2048
def ink2MtpLocalWin1274 : Nat := 1025
def ink2MtpAttnMaxSplits1274 : Nat := 128
def ink2MtpRnnRows1274 : Nat := 768
def ink2MtpRnnJ01Cols1274 : Nat := 512
def ink2MtpRnnJctxCols1274 : Nat := 4608
def ink2MtpVStep1274 : Nat := 16384
def ink2MtpSpecCopyMatch1274 : Nat := 32
def ink2MtpSplitMinDefault1274 : Nat := 2048

def ink2MemtNumSlots1274 : Nat := 8
def ink2MemtD1274 : Nat := 2304
def ink2MemtQh1274 : Nat := 24
def ink2MemtHd1274 : Nat := 128
def ink2MemtQw1274 : Nat := ink2MemtQh1274 * ink2MemtHd1274
def ink2MemtWriteSmemBytes1274 : Nat := (128 * 129 + 128 * 3 + 4) * 4

-- ============================================================================
-- 3. LowRustIR Pure Guards
-- ============================================================================

def irCertHeadMInBounds1274Expr : BoolExpr :=
  .and (.le (.lit 1) (.var "m")) (.le (.var "m") (.var "max_m"))

def irCertHeadMInBounds1274Fn : FnDecl :=
  { name := "cert_head_m_in_bounds_1274_ir"
    doc := "SSOT #1274: CertifiedHead batch size bounds (`1 <= m <= max_m`)."
    params := [("m", .u64), ("max_m", .u64)]
    body := .retBool irCertHeadMInBounds1274Expr }

def irCertHeadUsesWideBatch1274Expr : BoolExpr :=
  .and (.lt (.lit q4ChMaxM1274) (.var "m")) (.le (.var "m") (.lit q4ChMaxMWide1274))

def irCertHeadUsesWideBatch1274Fn : FnDecl :=
  { name := "cert_head_uses_wide_batch_1274_ir"
    doc := "SSOT #1274: true iff CertifiedHead uses wide batch path (`16 < m <= 64`)."
    params := [("m", .u64)]
    body := .retBool irCertHeadUsesWideBatch1274Expr }

def irCertHeadSuspectOverflow1274Expr : BoolExpr :=
  .lt (.var "cap") (.var "suspect_count")

def irCertHeadSuspectOverflow1274Fn : FnDecl :=
  { name := "cert_head_suspect_overflow_1274_ir"
    doc := "SSOT #1274: true iff CertifiedHead suspect list overflows capacity (triggers full-vocab fallback)."
    params := [("suspect_count", .u64), ("cap", .u64)]
    body := .retBool irCertHeadSuspectOverflow1274Expr }

def irCertHeadVramBytes1274Expr : U64Expr :=
  .satMul (.satMul (.var "max_m") (.var "vocab_size")) (.lit 4)

def irCertHeadVramBytes1274Fn : FnDecl :=
  { name := "cert_head_vram_bytes_1274_ir"
    doc := "SSOT #1274: CertifiedHead FP32 proxy logit buffer bytes (`max_m * vocab_size * 4`)."
    params := [("max_m", .u64), ("vocab_size", .u64)]
    body := .retU64 irCertHeadVramBytes1274Expr }

def irCertRoundIsSpecialExp1274Expr : BoolExpr :=
  .eq (.var "exp_bits") (.lit q4CertF32ExpMask1274)

def irCertRoundIsSpecialExp1274Fn : FnDecl :=
  { name := "cert_round_is_special_exp_1274_ir"
    doc := "SSOT #1274: true iff IEEE-754 binary32 exponent field is all-ones (`Inf`/`NaN`)."
    params := [("exp_bits", .u64)]
    body := .retBool irCertRoundIsSpecialExp1274Expr }

def irCertRoundHasTotal1274Expr : BoolExpr :=
  .lt (.lit 0) (.var "total")

def irCertRoundHasTotal1274Fn : FnDecl :=
  { name := "cert_round_has_total_1274_ir"
    doc := "SSOT #1274: true iff `Q4CertRoundingStats::total > 0` (avoids division by zero)."
    params := [("total", .u64)]
    body := .retBool irCertRoundHasTotal1274Expr }

def irInk2MtpSplitCount1274Expr : U64Expr :=
  .ite (.or (.eq (.var "min_split") (.lit 0)) (.lt (.var "ring_len") (.var "min_split")))
    (.lit 1)
    (.min (.max (.div (.var "ring_len") (.lit 256)) (.lit 1))
      (.max (.var "max_splits") (.lit 1)))

def irInk2MtpSplitCount1274Fn : FnDecl :=
  { name := "ink2_mtp_split_count_1274_ir"
    doc := "SSOT #1274: Inkling-2 MTP split-KV count bounded in `[1, max(max_splits, 1)]`."
    params := [("ring_len", .u64), ("min_split", .u64), ("max_splits", .u64)]
    body := .retU64 irInk2MtpSplitCount1274Expr }

def irInk2MtpRingSlot1274Expr : U64Expr :=
  .mod (.var "pos") (.lit ink2MtpLocalRing1274)

def irInk2MtpRingSlot1274Fn : FnDecl :=
  { name := "ink2_mtp_ring_slot_1274_ir"
    doc := "SSOT #1274: Inkling-2 MTP local ring buffer index (`pos % 2048`)."
    params := [("pos", .u64)]
    body := .retU64 irInk2MtpRingSlot1274Expr }

def irInk2MemtSmemWithinOptin1274Expr : BoolExpr :=
  .le (.var "bytes") (.var "max_optin_smem")

def irInk2MemtSmemWithinOptin1274Fn : FnDecl :=
  { name := "ink2_memt_smem_within_optin_1274_ir"
    doc := "SSOT #1274: true iff MemT dynamic SMEM fits within GPU opt-in limit."
    params := [("bytes", .u64), ("max_optin_smem", .u64)]
    body := .retBool irInk2MemtSmemWithinOptin1274Expr }

def irInk2MemtTensorBytes1274Expr : U64Expr :=
  .satMul (.satMul (.satMul (.var "heads") (.lit ink2MemtHd1274)) (.lit ink2MemtHd1274)) (.var "elem_bytes")

def irInk2MemtTensorBytes1274Fn : FnDecl :=
  { name := "ink2_memt_tensor_bytes_1274_ir"
    doc := "SSOT #1274: MemT per-slot tensor byte size (`heads * 128 * 128 * elem_bytes`)."
    params := [("heads", .u64), ("elem_bytes", .u64)]
    body := .retU64 irInk2MemtTensorBytes1274Expr }

def irInk2MemtSlotForEngine1274Expr : U64Expr :=
  .ite (.eq (.var "engine_slot") (.lit 5)) (.lit 0)
    (.ite (.eq (.var "engine_slot") (.lit 11)) (.lit 1)
      (.ite (.eq (.var "engine_slot") (.lit 17)) (.lit 2)
        (.ite (.eq (.var "engine_slot") (.lit 29)) (.lit 3)
          (.ite (.eq (.var "engine_slot") (.lit 35)) (.lit 4)
            (.ite (.eq (.var "engine_slot") (.lit 41)) (.lit 5)
              (.ite (.eq (.var "engine_slot") (.lit 47)) (.lit 6)
                (.ite (.eq (.var "engine_slot") (.lit 23)) (.lit 7)
                  (.lit ink2MemtNumSlots1274))))))))

def irInk2MemtSlotForEngine1274Fn : FnDecl :=
  { name := "ink2_memt_slot_for_engine_1274_ir"
    doc := "SSOT #1274: map Inkling-2 engine visit index to MemT slot `0..7` (`8` = non-global)."
    params := [("engine_slot", .u64)]
    body := .retU64 irInk2MemtSlotForEngine1274Expr }

def certHeadAndInk2MtpSsot1274Fns : List FnDecl :=
  [ irCertHeadMInBounds1274Fn
  , irCertHeadUsesWideBatch1274Fn
  , irCertHeadSuspectOverflow1274Fn
  , irCertHeadVramBytes1274Fn
  , irCertRoundIsSpecialExp1274Fn
  , irCertRoundHasTotal1274Fn
  , irInk2MtpSplitCount1274Fn
  , irInk2MtpRingSlot1274Fn
  , irInk2MemtSmemWithinOptin1274Fn
  , irInk2MemtTensorBytes1274Fn
  , irInk2MemtSlotForEngine1274Fn ]

-- ============================================================================
-- 4. Formal Safety & Geometry Proofs (`0 sorry`, `0` custom axioms)
-- ============================================================================

theorem ink2_memt_geometry_and_smem_verified_1274 :
    ink2MemtQw1274 = 3072 ∧
    ink2MemtWriteSmemBytes1274 = 67600 ∧
    ink2MemtWriteSmemBytes1274 ≤ 101376 := by
  decide

theorem ink2_mtp_rnn_split_exact_1274 :
    ink2MtpRnnJ01Cols1274 + ink2MtpRnnJctxCols1274 = 5120 ∧
    ink2MtpLocalWin1274 < ink2MtpLocalRing1274 := by
  decide

theorem ir_cert_head_wide_batch_implies_in_wide_bounds_1274 (env : Env)
    (hWide : evalBool env irCertHeadUsesWideBatch1274Expr = true) :
    q4ChMaxM1274 < env.u64Val "m" ∧ env.u64Val "m" ≤ q4ChMaxMWide1274 := by
  simp [irCertHeadUsesWideBatch1274Expr, evalBool, evalU64,
    q4ChMaxM1274, q4ChMaxMWide1274, u64MaxNat] at hWide ⊢
  omega

theorem ir_ink2_mtp_ring_slot_lt_ring_1274 (env : Env) :
    evalU64 env irInk2MtpRingSlot1274Expr < ink2MtpLocalRing1274 := by
  simp [irInk2MtpRingSlot1274Expr, evalU64, ink2MtpLocalRing1274, u64MaxNat]
  exact Nat.mod_lt _ (by omega)

theorem ir_ink2_mtp_split_count_bounded_1274 (env : Env) :
    let s := evalU64 env irInk2MtpSplitCount1274Expr
    1 ≤ s ∧ s ≤ Nat.max (env.u64Val "max_splits") 1 := by
  simp [irInk2MtpSplitCount1274Expr, evalU64, evalBool, u64MaxNat, Nat.min_def, Nat.max_def]
  repeat (split <;> try omega)

theorem ir_ink2_memt_slot_bounded_1274 (env : Env) :
    evalU64 env irInk2MemtSlotForEngine1274Expr ≤ ink2MemtNumSlots1274 := by
  simp [irInk2MemtSlotForEngine1274Expr, evalU64, evalBool, ink2MemtNumSlots1274, u64MaxNat]
  repeat (split <;> try omega)

end LeanSonic.Proofs.CertHeadAndInk2MtpSsot1274
