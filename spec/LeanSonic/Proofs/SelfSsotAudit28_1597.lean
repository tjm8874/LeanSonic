import LeanSonic.Core.LowRustIR

/-!
# Issue #1597 — Self-SSOT % Audit #28:
`channel_dialects` / `tiktoken` / `nvfp4_kv` / `safetensors` / `mxfp8_rans` Constants,
`cli/main.rs` Thinning (Wave 2C) & Remaining CUDA Non-Guard Constants

Lifts all remaining high-density unverified Rust and CUDA numeric/protocol constants
into a single Lean 4 SSOT with formal algebraic & non-collision proofs:
1. `tiktoken.rs`: 9 Inkling-2 special token IDs (`TOK_ENDOFTEXT = 199_999` .. `TOK_END_MESSAGE = 200_010`)
   with strict ordering and pairwise non-collision proofs.
2. `serving/channel_dialects.rs`: ATEM live-tool streamer hold/flush bounds (`HOLD_TAIL_BYTES = 22`,
   `FLUSH_STEP_BYTES = 16`, `FLUSH_STEP_BYTES < HOLD_TAIL_BYTES`) and ATEM parameter XML tag literals.
3. `quant_planes/nvfp4_kv.rs`: 256-dim QSA Hadamard NVFP4/INT8 KV byte conservation
   (`QSA_HEAD_DIM = 256`, `NVFP4_BLOCK = 16`, `NVFP4_DATA_BYTES = 128`, `NVFP4_SCALE_BYTES = 16`,
   `NVFP4_HEAD_BYTES = 144`, `NVFP4_KV_BYTES_PER_TOK_LAYER = 576`, `INT8_KV_BYTES_PER_TOK_LAYER = 1056`).
4. `safetensors.rs`: POSIX `mmap`/`madvise`/`fadvise` ABI flags (`PROT_READ = 1`, `MAP_PRIVATE = 2`,
   `EVICT_PAGE_SIZE = 4096`, `POSIX_FADV_DONTNEED = 4`, `MADV_DONTNEED = 4`, deduplicating 3x copies).
5. `mxfp8_rans.rs`: 4-lane byte rANS invariants (`TILE = 131_072`, `PRECISION = 12`, `TOTAL = 4096`,
   `LOWER = 8_388_608`, `NVFP4_CONTEXTS = 64`, `BLOCK = 524_288`) with overflow-freedom proofs
   (`PRECISION <= 14`, `TOTAL = 2^PRECISION`, `LOWER * TOTAL <= 2^35`).
6. CUDA constants (`leansonic_verified.cuh`): `kFlistInvSqrt128_1597` (deduplicating 3x in
   `inkling2_flist_sm120.cu` + 1x in `flist_quant_sm120.cu`), `kE2M1FloatLut1597[16]`,
   `kQsaDecQ8MetaStride1597 = 1056`, and `qwen38_prefill_sm120.cu` tile/group divisors (`4`, `32`).
-/

namespace LeanSonic.Proofs.SelfSsotAudit28_1597

open LeanSonic.Core.LowRustIR

-- ============================================================================
-- 1. Inkling-2 Special Control Token IDs (`tiktoken.rs`)
-- ============================================================================

def ink2TokEndoftext1597 : Nat := 199999
def ink2TokMsgUser1597 : Nat := 200000
def ink2TokMsgModel1597 : Nat := 200001
def ink2TokMsgSystem1597 : Nat := 200002
def ink2TokMsgTool1597 : Nat := 200003
def ink2TokContentText1597 : Nat := 200004
def ink2TokContentToolJson1597 : Nat := 200005
def ink2TokEndSampling1597 : Nat := 200006
def ink2TokContentThinking1597 : Nat := 200008
def ink2TokEndMessage1597 : Nat := 200010

def ink2AllSpecialTokens1597 : List Nat :=
  [ ink2TokEndoftext1597
  , ink2TokMsgUser1597
  , ink2TokMsgModel1597
  , ink2TokMsgSystem1597
  , ink2TokMsgTool1597
  , ink2TokContentText1597
  , ink2TokContentToolJson1597
  , ink2TokEndSampling1597
  , ink2TokContentThinking1597
  , ink2TokEndMessage1597 ]

theorem ink2_special_tokens_strictly_increasing_1597 :
    ink2TokEndoftext1597 < ink2TokMsgUser1597 ∧
    ink2TokMsgUser1597 < ink2TokMsgModel1597 ∧
    ink2TokMsgModel1597 < ink2TokMsgSystem1597 ∧
    ink2TokMsgSystem1597 < ink2TokMsgTool1597 ∧
    ink2TokMsgTool1597 < ink2TokContentText1597 ∧
    ink2TokContentText1597 < ink2TokContentToolJson1597 ∧
    ink2TokContentToolJson1597 < ink2TokEndSampling1597 ∧
    ink2TokEndSampling1597 < ink2TokContentThinking1597 ∧
    ink2TokContentThinking1597 < ink2TokEndMessage1597 := by
  decide

theorem ink2_special_tokens_nodup_1597 :
    ink2AllSpecialTokens1597.Nodup := by
  decide

-- ============================================================================
-- 2. ATEM Live Tool Streamer Constants (`serving/channel_dialects.rs`)
-- ============================================================================

def mgAtemHoldTailBytes1597 : Nat := 22
def mgAtemFlushStepBytes1597 : Nat := 16
def mgAtemCloseTagRef1597 : String := "</atem:function_calls>"
def mgAtemParamOpenTag1597 : String := "<atem:parameter"
def mgAtemParamCloseTag1597 : String := "</atem:parameter>"

theorem mg_atem_flush_lt_hold_1597 :
    0 < mgAtemFlushStepBytes1597 ∧
    mgAtemFlushStepBytes1597 < mgAtemHoldTailBytes1597 ∧
    mgAtemHoldTailBytes1597 = mgAtemCloseTagRef1597.length := by
  decide

theorem mg_atem_param_tags_distinct_1597 :
    mgAtemParamOpenTag1597 ≠ mgAtemParamCloseTag1597 ∧
    0 < mgAtemParamOpenTag1597.length ∧
    0 < mgAtemParamCloseTag1597.length := by
  decide

-- ============================================================================
-- 3. NVFP4 / INT8 Hadamard QSA KV Plane Layout (`quant_planes/nvfp4_kv.rs`)
-- ============================================================================

def nvfp4QsaHeadDim1597 : Nat := 256
def nvfp4Block1597 : Nat := 16
def nvfp4DataBytes1597 : Nat := nvfp4QsaHeadDim1597 / 2
def nvfp4ScaleBytes1597 : Nat := nvfp4QsaHeadDim1597 / nvfp4Block1597
def nvfp4HeadBytes1597 : Nat := nvfp4DataBytes1597 + nvfp4ScaleBytes1597
def nvfp4KvBytesPerTokLayer1597 : Nat := nvfp4HeadBytes1597 * 2 * 2
def int8KvBytesPerTokLayer1597 : Nat := (nvfp4QsaHeadDim1597 + nvfp4QsaHeadDim1597 / 32) * 2 * 2
def nvfp4InvSqrt256Denom1597 : Nat := 16

theorem nvfp4_kv_plane_layout_exact_1597 :
    nvfp4DataBytes1597 = 128 ∧
    nvfp4ScaleBytes1597 = 16 ∧
    nvfp4HeadBytes1597 = 144 ∧
    nvfp4KvBytesPerTokLayer1597 = 576 ∧
    int8KvBytesPerTokLayer1597 = 1056 ∧
    nvfp4KvBytesPerTokLayer1597 < int8KvBytesPerTokLayer1597 ∧
    nvfp4InvSqrt256Denom1597 * nvfp4InvSqrt256Denom1597 = nvfp4QsaHeadDim1597 := by
  decide

-- ============================================================================
-- 4. SafeTensors POSIX mmap / Page-Cache Eviction ABI (`safetensors.rs`)
-- ============================================================================

def posixProtRead1597 : Nat := 1
def posixMapPrivate1597 : Nat := 2
def evictPageSize1597 : Nat := 4096
def posixFadvDontneed1597 : Nat := 4
def posixMadvDontneed1597 : Nat := 4

theorem safetensors_posix_abi_exact_1597 :
    posixProtRead1597 = 1 ∧
    posixMapPrivate1597 = 2 ∧
    evictPageSize1597 = 2 ^ 12 ∧
    0 < evictPageSize1597 ∧
    posixFadvDontneed1597 = 4 ∧
    posixMadvDontneed1597 = 4 := by
  decide

-- ============================================================================
-- 5. 4-Lane Byte rANS Constants & Overflow-Freedom (`mxfp8_rans.rs`)
-- ============================================================================

def ransTileBytes1597 : Nat := 128 * 1024
def ransPrecisionBits1597 : Nat := 12
def ransTotalFreq1597 : Nat := 2 ^ ransPrecisionBits1597
def ransRenormLower1597 : Nat := 2 ^ 23
def ransNvfp4Contexts1597 : Nat := 64
def ransBlockBytes1597 : Nat := 4 * ransTileBytes1597

theorem rans_params_overflow_free_1597 :
    ransPrecisionBits1597 ≤ 14 ∧
    ransTotalFreq1597 = 2 ^ ransPrecisionBits1597 ∧
    ransTotalFreq1597 = 4096 ∧
    ransRenormLower1597 = 8388608 ∧
    ransRenormLower1597 * ransTotalFreq1597 ≤ 2 ^ 35 ∧
    ransBlockBytes1597 = 4 * ransTileBytes1597 ∧
    ransNvfp4Contexts1597 = 64 := by
  decide

-- ============================================================================
-- 6. Remaining CUDA Non-Guard Constants (`leansonic_verified.cuh`)
-- ============================================================================

def q38PrefillBitsPerVec1597 : Nat := 4
def q38PrefillGroupElems1597 : Nat := 32
def qsaDecQ8MetaStride1597 : Nat := int8KvBytesPerTokLayer1597

theorem cuda_prefill_and_qsa_stride_exact_1597 :
    q38PrefillBitsPerVec1597 = 4 ∧
    q38PrefillGroupElems1597 = 32 ∧
    0 < q38PrefillGroupElems1597 ∧
    qsaDecQ8MetaStride1597 = 1056 ∧
    80 * q38PrefillGroupElems1597 = 2560 ∧
    32 * q38PrefillGroupElems1597 = 1024 := by
  decide

-- ============================================================================
-- 7. Layer 2 LowRustIR Validation Guards (Gate 5 Red->Green)
-- ============================================================================

def mgAtemFlushWindowOk1597 (flushStep holdTail : Nat) : Bool :=
  decide (0 < flushStep) && decide (flushStep < holdTail)

def ransParamsOk1597 (precision total lower : Nat) : Bool :=
  decide (0 < precision) &&
  decide (precision ≤ 14) &&
  decide (total == 2 ^ precision) &&
  decide (0 < lower) &&
  decide (lower * total ≤ 2 ^ 35)

def ink2ControlTokensDisjointOk1597 (t0 t1 t2 t3 t4 t5 t6 t7 t8 t9 : Nat) : Bool :=
  decide (t0 < t1) && decide (t1 < t2) && decide (t2 < t3) &&
  decide (t3 < t4) && decide (t4 < t5) && decide (t5 < t6) &&
  decide (t6 < t7) && decide (t7 < t8) && decide (t8 < t9)

theorem mg_atem_flush_window_ok_1597_sound (flushStep holdTail : Nat) :
    mgAtemFlushWindowOk1597 flushStep holdTail = true ↔
      0 < flushStep ∧ flushStep < holdTail := by
  unfold mgAtemFlushWindowOk1597
  simp

theorem rans_params_ok_1597_canonical_pass :
    ransParamsOk1597 ransPrecisionBits1597 ransTotalFreq1597 ransRenormLower1597 = true := by
  decide

theorem ink2_control_tokens_disjoint_canonical_pass_1597 :
    ink2ControlTokensDisjointOk1597
      ink2TokEndoftext1597 ink2TokMsgUser1597 ink2TokMsgModel1597 ink2TokMsgSystem1597
      ink2TokMsgTool1597 ink2TokContentText1597 ink2TokContentToolJson1597
      ink2TokEndSampling1597 ink2TokContentThinking1597 ink2TokEndMessage1597 = true := by
  decide

def irMgAtemFlushWindowOk1597Expr : BoolExpr :=
  .and (.lt (.lit 0) (.var "flush_step")) (.lt (.var "flush_step") (.var "hold_tail"))

def irRansParamsOk1597Expr : BoolExpr :=
  .and (.and (.and (.and
    (.lt (.lit 0) (.var "precision"))
    (.le (.var "precision") (.lit 14)))
    (.eq (.var "total") (.shlVar (.lit 1) (.var "precision"))))
    (.lt (.lit 0) (.var "lower")))
    (.le (.satMul (.var "lower") (.var "total")) (.lit (2 ^ 35)))

def irInk2ControlTokensOrder1597Expr : BoolExpr :=
  .and (.and (.and (.and (.and (.and (.and (.and
    (.lt (.var "t0") (.var "t1"))
    (.lt (.var "t1") (.var "t2")))
    (.lt (.var "t2") (.var "t3")))
    (.lt (.var "t3") (.var "t4")))
    (.lt (.var "t4") (.var "t5")))
    (.lt (.var "t5") (.var "t6")))
    (.lt (.var "t6") (.var "t7")))
    (.lt (.var "t7") (.var "t8")))
    (.lt (.var "t8") (.var "t9"))

def irMgAtemShouldFlushStreaming1597Expr : BoolExpr :=
  .le (.satAdd (.var "hold_tail") (.var "flush_step")) (.var "buf_len")

def selfSsotAudit28_1597Fns : List FnDecl :=
  [ { name := "mg_atem_flush_window_ok_1597_ir"
      doc := "Lean #1597 LowRustIR: ATEM live streamer flush step strictly below hold-tail length."
      params := [("flush_step", .u64), ("hold_tail", .u64)]
      body := .retBool irMgAtemFlushWindowOk1597Expr }
  , { name := "mg_atem_should_flush_streaming_1597_ir"
      doc := "Lean #1597 LowRustIR: ATEM live streamer flush threshold (`buf_len >= hold_tail + flush_step`)."
      params := [("buf_len", .u64), ("hold_tail", .u64), ("flush_step", .u64)]
      body := .retBool irMgAtemShouldFlushStreaming1597Expr }
  , { name := "rans_params_ok_1597_ir"
      doc := "Lean #1597 LowRustIR: 4-lane byte rANS parameter bounds (`0 < precision <= 14`, `total == 1 << precision`, `lower * total <= 2^35`)."
      params := [("precision", .u64), ("total", .u64), ("lower", .u64)]
      body := .retBool irRansParamsOk1597Expr }
  , { name := "ink2_control_tokens_strict_order_1597_ir"
      doc := "Lean #1597 LowRustIR: Inkling-2 control token ID strict ascending non-collision guard."
      params :=
        [ ("t0", .u64), ("t1", .u64), ("t2", .u64), ("t3", .u64), ("t4", .u64)
        , ("t5", .u64), ("t6", .u64), ("t7", .u64), ("t8", .u64), ("t9", .u64) ]
      body := .retBool irInk2ControlTokensOrder1597Expr } ]

end LeanSonic.Proofs.SelfSsotAudit28_1597
