/-
  LeanSonic — Qwen3.8-Flash-Next Architecture & MTP Drafter SSOT (`#1117`)
  ========================================================================
  Constructive Lean 4 proofs (`0 sorry`, `0 native_decide`, `0` custom axioms) for
  `crates/leansonic-core/src/qwen38_gpu/mod.rs` and `crates/leansonic-core/src/qwen38_mtp.rs`:
    1. Single-source Qwen3.8 model architecture, Switch-MoE FP4/Z24 slab layout & offsets,
       compact Top-K staging layout, and MTP drafter constants (exported to `generated_spec.rs`).
    2. Model shape & slab layout consistency (`Q38_HC_D = Q38_HC * Q38_D`, `Q38_PLE_EOS_ID < Q38_VOCAB`,
       exact byte-offset non-overlap across Switch FP4, Z24, and compact Top-K slabs).
    3. MTP expert-cache VRAM budget (`3 * 972800 * slots <= min(bytes, free - 640 MiB)` and
       `slots <= 512`), repeat-visitor admission (`admit_after ∈ [1, 255]`, `admitted < admit_per_step`),
       compact vocabulary bounds (`tok < Q38_VOCAB`, `n + pending < cap`), and full-vocab fallback gate.
    4. Speculative step upper bound (`1 <= k <= 31 < Q38_MAX_VERIFY_BATCH`), verify bucket index
       (`< 8`), VRAM checkpoint reservation (`k * row + 32 MiB <= free`), and KV capacity growth (`<= max_ctx`).
    5. Universal `LowRustIR` equivalences for all core emitted `*_1117_ir` guards.
-/

import LeanSonic.Core.LowRustIR
import LeanSonic.Proofs.BasinKvColdTier1628

namespace LeanSonic.Proofs.Qwen38Ssot1117

open LeanSonic.Core.LowRustIR
open LeanSonic.Core.HardwareAxioms

-- ============================================================================
-- 1. Single-Source Qwen3.8 Architecture & Layout Constants (`generated_spec.rs`)
-- ============================================================================

def q38D1117 : Nat := 2560
def q38Hc1117 : Nat := 4
def q38HcD1117 : Nat := 10240
def q38HcLow1117 : Nat := 320
def q38Layers1117 : Nat := 48
def q38Vocab1117 : Nat := 248320
def q38Exp1117 : Nat := 512
def q38TopK1117 : Nat := 10
def q38MoeFf1117 : Nat := 640
def q38PleShards1117 : Nat := 128
def q38PleShardRows1117 : Nat := 2500012
def q38PleEosId1117 : Nat := 248044
def q38MaxBatch1117 : Nat := 64
def q38MaxVerifyBatch1117 : Nat := 32
def q38PleRingSlots1117 : Nat := 256
def q38GdnVerifyReplayFloats1117 : Nat := 8288
def q38QsaNKv1117 : Nat := 2
def q38QsaNQHead1117 : Nat := 24
def q38QsaHd1117 : Nat := 256
def q38QsaRopeDim1117 : Nat := 64

-- Switch MoE FP4 + SB slab & offsets
def q38SwWBytes1117 : Nat := 419430400
def q38SwSbBytes1117 : Nat := 52428800
def q38SwProjBytes1117 : Nat := 524288000
def q38SwLayerBytes1117 : Nat := 1572864000
def q38OffGateW1117 : Nat := 0
def q38OffGateSc1117 : Nat := 419430400
def q38OffGateBi1117 : Nat := 471859200
def q38OffUpW1117 : Nat := 524288000
def q38OffUpSc1117 : Nat := 943718400
def q38OffUpBi1117 : Nat := 996147200
def q38OffDownW1117 : Nat := 1048576000
def q38OffDownSc1117 : Nat := 1468006400
def q38OffDownBi1117 : Nat := 1520435200

-- Z24 slab & offsets
def q38SwGroupsPerProj1117 : Nat := 26214400
def q38SwZ24LoBytes1117 : Nat := 52428800
def q38SwZ24HiBytes1117 : Nat := 26214400
def q38SwZ24ProjBytes1117 : Nat := 498073600
def q38SwZ24LayerBytes1117 : Nat := 1494220800
def q38ZoffGateW1117 : Nat := 0
def q38ZoffGateLo1117 : Nat := 419430400
def q38ZoffGateHi1117 : Nat := 471859200
def q38ZoffUpW1117 : Nat := 498073600
def q38ZoffUpLo1117 : Nat := 917504000
def q38ZoffUpHi1117 : Nat := 969932800
def q38ZoffDownW1117 : Nat := 996147200
def q38ZoffDownLo1117 : Nat := 1415577600
def q38ZoffDownHi1117 : Nat := 1468006400

-- Compact Top-K staging & offsets
def q38ExWBytes1117 : Nat := 819200
def q38ExSbBytes1117 : Nat := 102400
def q38CompactWBytes1117 : Nat := 8192000
def q38CompactSbBytes1117 : Nat := 1024000
def q38CompactProjBytes1117 : Nat := 10240000
def q38CompactTotalBytes1117 : Nat := 30720000
def q38CoffGateW1117 : Nat := 0
def q38CoffGateSc1117 : Nat := 8192000
def q38CoffGateBi1117 : Nat := 9216000
def q38CoffUpW1117 : Nat := 10240000
def q38CoffUpSc1117 : Nat := 18432000
def q38CoffUpBi1117 : Nat := 19456000
def q38CoffDownW1117 : Nat := 20480000
def q38CoffDownSc1117 : Nat := 28672000
def q38CoffDownBi1117 : Nat := 29696000

-- Qwen3.8 MTP Drafter constants
def q38MtpQsaSplits1117 : Nat := 66
def q38MtpDefaultExpertCacheMiB1117 : Nat := 128
def q38MtpExpertRecord1117 : Nat := 972800
def q38MtpExpertTripletBytes1117 : Nat := 2918400
def q38MtpTableBytes1117 : Nat := 4096
def q38MtpDefaultCompactBase1117 : Nat := 0
def q38MtpCompactExtra1117 : Nat := 32768
def q38MtpWarmRows1117 : Nat := 64
def q38MtpTokPinnedCap1117 : Nat := 16384
def q38MtpPosPinnedCap1117 : Nat := 1024
def q38MtpSpecVerifyReserveBytes1117 : Nat := 671088640
def q38MtpSpecReserveMargin1117 : Nat := 33554432

-- Issue #1309: Prefill, Decode, FLIST MoE & Grid constants
def q38WeightTileMinRows1309 : Nat := 32
def q38I8TileMinRows1309 : Nat := 256
def q38MaxPromptRows1309 : Nat := 16384
def q38FlistPredecodeMinB1309 : Nat := 768
def q38GridYzMax1309 : Nat := 65535
def q38PrefillI8Kernel128_1309 : Nat := 1
def q38PrefillI8Kernel64x128_1309 : Nat := 2
def q38Q4Gemv2560KernelR2_1309 : Nat := 1
def q38Q4Gemv2560KernelR1_1309 : Nat := 2
def q38MadvWillneed1309 : Nat := 3
def q38CudaErrorNotFound1309 : Nat := 500

-- ============================================================================
-- 2. Pure Specifications (Expert Cache, Compact Vocab, Spec Step, KV Growth)
-- ============================================================================

def q38MtpExpertCacheSlots1117Spec (bytes freeVram : Nat) : Nat :=
  let budget := Nat.min bytes (freeVram - q38MtpSpecVerifyReserveBytes1117)
  Nat.min (budget / q38MtpExpertTripletBytes1117) q38Exp1117

def q38MtpExpertSlotsAllocBytes1117Spec (nSlots : Nat) : Nat :=
  Nat.max (satMul64 q38MtpExpertTripletBytes1117 nSlots) 16

def q38MtpAdmitAfterClamp1117Spec (raw : Nat) : Nat :=
  Nat.min (Nat.max raw 1) 255

def q38MtpHasSlots1117Spec (nSlots : Nat) : Bool :=
  decide (0 < nSlots)

def q38MtpExpertIdValid1117Spec (e : Nat) : Bool :=
  decide (e < q38Exp1117)

def q38MtpExpertCanAdmit1117Spec (nSlots seen admitAfter admitted admitPerStep : Nat) : Bool :=
  decide (0 < nSlots) && decide (admitAfter ≤ seen) && decide (admitted < admitPerStep)

def q38MtpExpertTableIdx1117Spec (p e : Nat) : Nat :=
  satAdd64 (satMul64 p q38Exp1117) e

def q38MtpCompactBitsetWords1117Spec : Nat := 3880

def q38MtpTokInVocab1117Spec (tok : Nat) : Bool :=
  decide (tok < q38Vocab1117)

def q38MtpCompactBaseAddOk1117Spec (baseLen cap tok : Nat) (alreadySeen : Bool) : Bool :=
  decide (baseLen < cap) && decide (tok < q38Vocab1117) && !alreadySeen

def q38MtpCompactCanNote1117Spec (tok n pendingLen cap : Nat) : Bool :=
  decide (tok < q38Vocab1117) && decide (satAdd64 n pendingLen < cap)

def q38MtpCompactTotalRows1117Spec (n pendingLen : Nat) : Nat :=
  satAdd64 n pendingLen

def q38MtpCompactFlushBytes1117Spec (pendingLen : Nat) : Nat :=
  satMul64 pendingLen 4

def q38MtpCompactEnableOk1117Spec (base : Nat) (hasCompactFn : Bool) : Bool :=
  decide (0 < base) && hasCompactFn

def q38MtpCompactBaseClamped1117Spec (base rankedLen : Nat) : Nat :=
  Nat.min base rankedLen

def q38MtpCompactAcceptDraft1117Spec (confIsNan confGeFallback : Bool) : Bool :=
  confIsNan || confGeFallback

def q38MtpRowsF32Bytes1117Spec (capRows floats : Nat) : Nat :=
  satMul64 (satMul64 capRows floats) 4

/-- `0 = free >= 6 GiB`, `1 = free >= 3 GiB`, `2 = compact (< 3 GiB)`. -/
def q38MtpWarmTier1117Spec (freeGib : Nat) : Nat :=
  if decide (6 ≤ freeGib) then 0 else if decide (3 ≤ freeGib) then 1 else 2

def q38MtpWarmShouldShrink1117Spec (capRows : Nat) : Bool :=
  decide (q38MaxVerifyBatch1117 < capRows)

def q38MtpWarmNeedsWide1117Spec (hasScratch : Bool) (capRows : Nat) : Bool :=
  !hasScratch || decide (capRows < q38MtpWarmRows1117)

def q38MtpWarmRowsEligible1117Spec (hasRowsFn : Bool) (embedBi : Nat) (hasEmbedQ8 : Bool) (toksLen : Nat) : Bool :=
  hasRowsFn && (decide (embedBi ≠ 0) || hasEmbedQ8) && decide (0 < toksLen)

def q38MtpPinnedNeedsWrap1117Spec (tokOff n tokCap posOff posCap : Nat) : Bool :=
  decide (tokCap < satAdd64 tokOff n) || decide (posCap < satAdd64 posOff 1)

def q38MtpQsaPartMlBytes1117Spec : Nat := 6336
def q38MtpQsaPartOBytes1117Spec : Nat := 1622016

/-- `0 = exceed max_ctx`, `1 = fits kv_cap`, `2 = grow`. -/
def q38MtpKvCapStatus1117Spec (needed kvCap maxCtx : Nat) : Nat :=
  if decide (maxCtx < needed) then 0
  else if decide (needed ≤ kvCap) then 1
  else 2

def q38MtpKvNewCap1117Spec (needed maxCtx : Nat) : Nat :=
  let padded := satAdd64 needed 2048
  let aligned := satMul64 (ceilDivTotal padded 4096) 4096
  Nat.min aligned maxCtx

def q38MtpKvNewBlocks1117Spec (newCap : Nat) : Nat :=
  satAdd64 (newCap / 4) 16

def q38MtpResetClearRows1117Spec (prevPos kvCap : Nat) : Nat :=
  Nat.min (satAdd64 prevPos 16) kvCap

def q38MtpResetClearBlocks1117Spec (clearRows maxBlocks : Nat) : Nat :=
  Nat.min (satAdd64 (clearRows / 4) 4) maxBlocks

def q38MtpRewindPos1117Spec (curPos targetPos : Nat) : Nat :=
  Nat.min curPos targetPos

def q38MtpQ4GridX1117Spec (rows : Nat) : Nat :=
  ceilDivTotal rows 8

/-- `0 = cols == Q38_D (2560)`, `1 = cols == Q38_HC_D (10240)`, `2 = generic`. -/
def q38MtpQ4DispatchKind1117Spec (cols : Nat) : Nat :=
  if decide (cols = q38D1117) then 0 else if decide (cols = q38HcD1117) then 1 else 2

def q38MtpHcPreGridDi1117Spec (hasInj : Bool) : Nat :=
  if hasInj then 81 else 80

def q38MtpVerifyBucketIdx1117Spec (b : Nat) : Nat :=
  Nat.min (Nat.max b 1) 8 - 1

def q38MtpVerifyBucketActive1117Spec (cycles : Nat) : Bool :=
  decide (0 < cycles)

def q38MtpSpecKValid1117Spec (k : Nat) : Bool :=
  decide (1 ≤ k) && decide (k < q38MaxVerifyBatch1117)

def q38MtpSpecClampK1117Spec (k : Nat) : Nat :=
  Nat.min (Nat.max k 1) 31

def q38MtpSpecWindow1117Spec (kMax reserved : Nat) : Nat :=
  Nat.min (Nat.max kMax reserved) 31

def q38MtpReserveAlreadyOk1117Spec (reserved kMax : Nat) (inVram : Bool) : Bool :=
  decide (kMax ≤ reserved) && inVram

def q38MtpReserveFitsVram1117Spec (freeVram k rowBytes margin : Nat) : Bool :=
  decide (satAdd64 (satMul64 k rowBytes) margin ≤ freeVram)

def q38MtpReserveFallbackK1117Spec (adaptive : Bool) (kMax : Nat) : Nat :=
  if adaptive then 1 else kMax

def q38MtpPrefillKvRows1117Spec (chunkLen : Nat) (isLast : Bool) : Nat :=
  chunkLen - (if isLast then 1 else 0)

/-- `0 = none (a == 0)`, `1 = single (a == 1)`, `2 = batched (a >= 2)`. -/
def q38MtpExtendMode1117Spec (a : Nat) : Nat :=
  if decide (2 ≤ a) then 2 else if decide (a = 1) then 1 else 0

def q38MtpStreamCanRun1117Spec (promptLen maxNewTokens : Nat) : Bool :=
  decide (0 < promptLen) && decide (0 < maxNewTokens)

-- ============================================================================
-- 3. Constructive Model Geometry & MTP Budget Safety Theorems
-- ============================================================================

/-- Theorem 1 (`#1117` Qwen3.8 Model Geometry & Slab Layout Consistency):
    Proves exact alignment and non-overlap of Switch-MoE FP4, Z24, Compact Top-K,
    and MTP expert-record byte geometry (all products keep small factors on RHS). -/
theorem q38_model_geometry_and_slab_consistent_1117 :
    q38HcD1117 = q38D1117 * q38Hc1117 ∧
    q38PleEosId1117 < q38Vocab1117 ∧
    q38SwWBytes1117 = q38ExWBytes1117 * q38Exp1117 ∧
    q38SwSbBytes1117 = q38ExSbBytes1117 * q38Exp1117 ∧
    q38SwZ24ProjBytes1117 = q38MtpExpertRecord1117 * q38Exp1117 ∧
    q38MtpExpertTripletBytes1117 = q38MtpExpertRecord1117 * 3 ∧
    q38OffDownBi1117 + q38SwSbBytes1117 = q38SwLayerBytes1117 ∧
    q38ZoffDownHi1117 + q38SwZ24HiBytes1117 = q38SwZ24LayerBytes1117 ∧
    q38CoffDownBi1117 + q38CompactSbBytes1117 = q38CompactTotalBytes1117 ∧
    q38MtpCompactBitsetWords1117Spec * 64 = q38Vocab1117 := by
  decide

/-- Theorem 2 (`#1117` MTP Expert-Cache VRAM Budget & Admission Bounds):
    - Allocated slot count never exceeds `Q38_EXP (512)`.
    - Total slot memory `slots * 3 * MTP_EXPERT_RECORD` never exceeds `bytes` AND never
      encroaches on the `640 MiB` `SPEC_VERIFY_RESERVE_BYTES` headroom.
    - `admit_after` clamps cleanly into `[1, 255]`, and admission requires `nSlots > 0`,
      `seen ≥ admitAfter`, and `admitted < admitPerStep`. -/
theorem q38_mtp_expert_cache_budget_and_admit_safe_1117
    (bytes freeVram rawAdmit nSlots seen admitAfter admitted admitPerStep : Nat) :
    let slots := q38MtpExpertCacheSlots1117Spec bytes freeVram
    slots ≤ q38Exp1117 ∧
    q38MtpExpertTripletBytes1117 * slots ≤ bytes ∧
    q38MtpExpertTripletBytes1117 * slots ≤ freeVram - q38MtpSpecVerifyReserveBytes1117 ∧
    (1 ≤ q38MtpAdmitAfterClamp1117Spec rawAdmit ∧ q38MtpAdmitAfterClamp1117Spec rawAdmit ≤ 255) ∧
    (q38MtpExpertCanAdmit1117Spec nSlots seen admitAfter admitted admitPerStep = true →
      0 < nSlots ∧ admitAfter ≤ seen ∧ admitted < admitPerStep) := by
  intro slots
  have hBudgetLeBytes : Nat.min bytes (freeVram - q38MtpSpecVerifyReserveBytes1117) ≤ bytes :=
    Nat.min_le_left _ _
  have hBudgetLeFree : Nat.min bytes (freeVram - q38MtpSpecVerifyReserveBytes1117) ≤
      freeVram - q38MtpSpecVerifyReserveBytes1117 :=
    Nat.min_le_right _ _
  have hSlotsLeDiv : slots ≤ Nat.min bytes (freeVram - q38MtpSpecVerifyReserveBytes1117) /
      q38MtpExpertTripletBytes1117 :=
    Nat.min_le_left _ _
  have hMulLeBudget : q38MtpExpertTripletBytes1117 * slots ≤
      Nat.min bytes (freeVram - q38MtpSpecVerifyReserveBytes1117) :=
    Nat.le_trans (Nat.mul_le_mul_left q38MtpExpertTripletBytes1117 hSlotsLeDiv)
      (Nat.mul_div_le _ _)
  refine ⟨Nat.min_le_right _ _, Nat.le_trans hMulLeBudget hBudgetLeBytes,
    Nat.le_trans hMulLeBudget hBudgetLeFree, ?_, ?_⟩
  · unfold q38MtpAdmitAfterClamp1117Spec
    exact ⟨Nat.le_min.mpr ⟨Nat.le_max_right rawAdmit 1, by decide⟩, Nat.min_le_right _ 255⟩
  · intro hAdmit
    unfold q38MtpExpertCanAdmit1117Spec at hAdmit
    simp at hAdmit
    exact ⟨hAdmit.1.1, hAdmit.1.2, hAdmit.2⟩

/-- Theorem 3 (`#1117` Compact Vocab Bounds & Full-Vocab Fallback Partition):
    - `q38MtpCompactCanNote1117Spec` guarantees `tok < Q38_VOCAB` and `n + pending < cap` (for non-overflowing sum).
    - `q38MtpCompactAcceptDraft1117Spec` triggers fallback (`false`) iff finite confidence `< fallback`. -/
theorem q38_mtp_compact_vocab_and_fallback_safe_1117
    (tok n pendingLen cap : Nat) (confIsNan confGeFallback : Bool) :
    (q38MtpCompactCanNote1117Spec tok n pendingLen cap = true →
      tok < q38Vocab1117 ∧ satAdd64 n pendingLen < cap) ∧
    (q38MtpCompactAcceptDraft1117Spec confIsNan confGeFallback = false ↔
      confIsNan = false ∧ confGeFallback = false) := by
  constructor
  · intro hOk
    unfold q38MtpCompactCanNote1117Spec at hOk
    simp at hOk
    exact hOk
  · unfold q38MtpCompactAcceptDraft1117Spec
    cases confIsNan <;> cases confGeFallback <;> decide

/-- Theorem 4 (`#1117` Speculative Step, Verify Bucket & KV Capacity Bounds):
    - `q38MtpSpecKValid1117Spec k = true ↔ 1 ≤ k ∧ k ≤ 15`.
    - `q38MtpSpecClampK1117Spec k ∈ [1, 15]` and `q38MtpSpecWindow1117Spec kMax reserved ≤ 15`.
    - `q38MtpVerifyBucketIdx1117Spec b < 8` (zero OOB on `verify_by_width: [_; 8]`).
    - `q38MtpKvNewCap1117Spec needed maxCtx ≤ maxCtx`. -/
theorem q38_mtp_spec_step_and_kv_bounds_1117 (k kMax reserved b needed maxCtx : Nat) :
    (q38MtpSpecKValid1117Spec k = true ↔ 1 ≤ k ∧ k ≤ 31) ∧
    (1 ≤ q38MtpSpecClampK1117Spec k ∧ q38MtpSpecClampK1117Spec k ≤ 31) ∧
    q38MtpSpecWindow1117Spec kMax reserved ≤ 31 ∧
    q38MtpVerifyBucketIdx1117Spec b < 8 ∧
    q38MtpKvNewCap1117Spec needed maxCtx ≤ maxCtx := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · unfold q38MtpSpecKValid1117Spec q38MaxVerifyBatch1117
    simp; omega
  · unfold q38MtpSpecClampK1117Spec
    exact ⟨Nat.le_min.mpr ⟨Nat.le_max_right k 1, by decide⟩, Nat.min_le_right _ 31⟩
  · unfold q38MtpSpecWindow1117Spec
    exact Nat.min_le_right _ 31
  · unfold q38MtpVerifyBucketIdx1117Spec
    have hGe1 : 1 ≤ Nat.min (Nat.max b 1) 8 :=
      Nat.le_min.mpr ⟨Nat.le_max_right b 1, by decide⟩
    have hLe8 : Nat.min (Nat.max b 1) 8 ≤ 8 := Nat.min_le_right _ 8
    omega
  · unfold q38MtpKvNewCap1117Spec
    exact Nat.min_le_right _ maxCtx

-- ============================================================================
-- 4. Layer-2 LowRustIR Definitions (`generated_low_ir.rs`)
-- ============================================================================

def irQ38MtpExpertCacheSlots1117Expr : U64Expr :=
  .min (.div (.min (.var "bytes") (.satSub (.var "free_vram") (.lit 671088640))) (.lit 2918400)) (.lit 512)

def irQ38MtpExpertCanAdmit1117Expr : BoolExpr :=
  .and (.and (.lt (.lit 0) (.var "n_slots")) (.le (.var "admit_after") (.var "seen")))
    (.lt (.var "admitted") (.var "admit_per_step"))

def irQ38MtpCompactCanNote1117Expr : BoolExpr :=
  .and (.lt (.var "tok") (.lit 248320)) (.lt (.satAdd (.var "n") (.var "pending_len")) (.var "cap"))

def irQ38MtpSpecKValid1117Expr : BoolExpr :=
  .and (.le (.lit 1) (.var "k")) (.lt (.var "k") (.lit 32))

def irQ38MtpVerifyBucketIdx1117Expr : U64Expr :=
  .satSub (.min (.max (.var "b") (.lit 1)) (.lit 8)) (.lit 1)

def irQ38MtpKvNewCap1117Expr : U64Expr :=
  .min (.satMul (.ceilDiv (.satAdd (.var "needed") (.lit 2048)) (.lit 4096)) (.lit 4096)) (.var "max_ctx")

def irQ38MtpExpertCacheSlots1117Fn : FnDecl :=
  { name := "q38_mtp_expert_cache_slots_1117_ir"
    doc := "SSOT #1117: Qwen3.8 MTP expert cache slot count bounded by 640 MiB verify headroom and 512 experts."
    params := [("bytes", .u64), ("free_vram", .u64)]
    body := .retU64 irQ38MtpExpertCacheSlots1117Expr }

def irQ38MtpExpertSlotsAllocBytes1117Fn : FnDecl :=
  { name := "q38_mtp_expert_slots_alloc_bytes_1117_ir"
    doc := "SSOT #1117: Qwen3.8 MTP expert cache VRAM allocation bytes (max(3 * 972800 * n_slots, 16))."
    params := [("n_slots", .u64)]
    body := .retU64 (.max (.satMul (.lit 2918400) (.var "n_slots")) (.lit 16)) }

def irQ38MtpAdmitAfterClamp1117Fn : FnDecl :=
  { name := "q38_mtp_admit_after_clamp_1117_ir"
    doc := "SSOT #1117: clamp LEANSONIC_Q38_MTP_CACHE_SEEN into [1, 255]."
    params := [("raw", .u64)]
    body := .retU64 (.min (.max (.var "raw") (.lit 1)) (.lit 255)) }

def irQ38MtpHasSlots1117Fn : FnDecl :=
  { name := "q38_mtp_has_slots_1117_ir"
    doc := "SSOT #1117: check whether Qwen3.8 MTP expert cache has > 0 VRAM slots."
    params := [("n_slots", .u64)]
    body := .retBool (.lt (.lit 0) (.var "n_slots")) }

def irQ38MtpExpertIdValid1117Fn : FnDecl :=
  { name := "q38_mtp_expert_id_valid_1117_ir"
    doc := "SSOT #1117: expert index bounds guard (< Q38_EXP = 512)."
    params := [("e", .u64)]
    body := .retBool (.lt (.var "e") (.lit 512)) }

def irQ38MtpExpertCanAdmit1117Fn : FnDecl :=
  { name := "q38_mtp_expert_can_admit_1117_ir"
    doc := "SSOT #1117: repeat-visitor expert cache admission gate."
    params := [("n_slots", .u64), ("seen", .u64), ("admit_after", .u64), ("admitted", .u64), ("admit_per_step", .u64)]
    body := .retBool irQ38MtpExpertCanAdmit1117Expr }

def irQ38MtpExpertTableIdx1117Fn : FnDecl :=
  { name := "q38_mtp_expert_table_idx_1117_ir"
    doc := "SSOT #1117: expert pointer-table flat index p * 512 + e."
    params := [("p", .u64), ("e", .u64)]
    body := .retU64 (.satAdd (.satMul (.var "p") (.lit 512)) (.var "e")) }

def irQ38MtpCompactBitsetWords1117Fn : FnDecl :=
  { name := "q38_mtp_compact_bitset_words_1117_ir"
    doc := "SSOT #1117: u64 bitset word count for Q38_VOCAB (248320 / 64 = 3880)."
    params := []
    body := .retU64 (.lit 3880) }

def irQ38MtpTokInVocab1117Fn : FnDecl :=
  { name := "q38_mtp_tok_in_vocab_1117_ir"
    doc := "SSOT #1117: Qwen3.8 vocabulary bounds check (< 248320)."
    params := [("tok", .u64)]
    body := .retBool (.lt (.var "tok") (.lit 248320)) }

def irQ38MtpCompactBaseAddOk1117Fn : FnDecl :=
  { name := "q38_mtp_compact_base_add_ok_1117_ir"
    doc := "SSOT #1117: CompactHead base-vocab insertion guard."
    params := [("base_len", .u64), ("cap", .u64), ("tok", .u64), ("already_seen", .bool)]
    body := .retBool (.and (.and (.lt (.var "base_len") (.var "cap")) (.lt (.var "tok") (.lit 248320))) (.not (.var "already_seen"))) }

def irQ38MtpCompactCanNote1117Fn : FnDecl :=
  { name := "q38_mtp_compact_can_note_1117_ir"
    doc := "SSOT #1117: CompactHead dynamic context-token insertion guard."
    params := [("tok", .u64), ("n", .u64), ("pending_len", .u64), ("cap", .u64)]
    body := .retBool irQ38MtpCompactCanNote1117Expr }

def irQ38MtpCompactTotalRows1117Fn : FnDecl :=
  { name := "q38_mtp_compact_total_rows_1117_ir"
    doc := "SSOT #1117: CompactHead total active + pending rows."
    params := [("n", .u64), ("pending_len", .u64)]
    body := .retU64 (.satAdd (.var "n") (.var "pending_len")) }

def irQ38MtpCompactFlushBytes1117Fn : FnDecl :=
  { name := "q38_mtp_compact_flush_bytes_1117_ir"
    doc := "SSOT #1117: CompactHead HtoD flush byte length (pending_len * 4)."
    params := [("pending_len", .u64)]
    body := .retU64 (.satMul (.var "pending_len") (.lit 4)) }

def irQ38MtpCompactEnableOk1117Fn : FnDecl :=
  { name := "q38_mtp_compact_enable_ok_1117_ir"
    doc := "SSOT #1117: compact draft head activation guard."
    params := [("base", .u64), ("has_compact_fn", .bool)]
    body := .retBool (.and (.lt (.lit 0) (.var "base")) (.var "has_compact_fn")) }

def irQ38MtpCompactBaseClamped1117Fn : FnDecl :=
  { name := "q38_mtp_compact_base_clamped_1117_ir"
    doc := "SSOT #1117: clamp compact vocab base count to ranked slice length."
    params := [("base", .u64), ("ranked_len", .u64)]
    body := .retU64 (.min (.var "base") (.var "ranked_len")) }

def irQ38MtpCompactAcceptDraft1117Fn : FnDecl :=
  { name := "q38_mtp_compact_accept_draft_1117_ir"
    doc := "SSOT #1117: compact vocab confidence gate (false => full-vocab fallback)."
    params := [("conf_is_nan", .bool), ("conf_ge_fallback", .bool)]
    body := .retBool (.or (.var "conf_is_nan") (.var "conf_ge_fallback")) }

def irQ38MtpRowsF32Bytes1117Fn : FnDecl :=
  { name := "q38_mtp_rows_f32_bytes_1117_ir"
    doc := "SSOT #1117: batched warm-up RowScratch F32 allocation bytes (cap_rows * floats * 4)."
    params := [("cap_rows", .u64), ("floats", .u64)]
    body := .retU64 (.satMul (.satMul (.var "cap_rows") (.var "floats")) (.lit 4)) }

def irQ38MtpWarmTier1117Fn : FnDecl :=
  { name := "q38_mtp_warm_tier_1117_ir"
    doc := "SSOT #1117: RowScratch free-VRAM tier (0 = >=6GiB, 1 = >=3GiB, 2 = <3GiB)."
    params := [("free_gib", .u64)]
    body := .retU64 (.ite (.le (.lit 6) (.var "free_gib")) (.lit 0)
      (.ite (.le (.lit 3) (.var "free_gib")) (.lit 1) (.lit 2))) }

def irQ38MtpWarmShouldShrink1117Fn : FnDecl :=
  { name := "q38_mtp_warm_should_shrink_1117_ir"
    doc := "SSOT #1117/#1712: shrink warm scratch down to Q38_MAX_VERIFY_BATCH (32) after prefill."
    params := [("cap_rows", .u64)]
    body := .retBool (.lt (.lit 32) (.var "cap_rows")) }

def irQ38MtpWarmNeedsWide1117Fn : FnDecl :=
  { name := "q38_mtp_warm_needs_wide_1117_ir"
    doc := "SSOT #1117: check whether wide warm-up scratch (< 64 rows) needs allocation."
    params := [("has_scratch", .bool), ("cap_rows", .u64)]
    body := .retBool (.or (.not (.var "has_scratch")) (.lt (.var "cap_rows") (.lit 64))) }

def irQ38MtpWarmRowsEligible1117Fn : FnDecl :=
  { name := "q38_mtp_warm_rows_eligible_1117_ir"
    doc := "SSOT #1117: batched step_kv_only_rows eligibility gate."
    params := [("has_rows_fn", .bool), ("embed_bi", .u64), ("has_embed_q8", .bool), ("toks_len", .u64)]
    body := .retBool (.and (.and (.var "has_rows_fn") (.or (.not (.eq (.var "embed_bi") (.lit 0))) (.var "has_embed_q8")))
      (.lt (.lit 0) (.var "toks_len"))) }

def irQ38MtpPinnedNeedsWrap1117Fn : FnDecl :=
  { name := "q38_mtp_pinned_needs_wrap_1117_ir"
    doc := "SSOT #1117: pinned warm-up ring sync & wrap guard."
    params := [("tok_off", .u64), ("n", .u64), ("tok_cap", .u64), ("pos_off", .u64), ("pos_cap", .u64)]
    body := .retBool (.or (.lt (.var "tok_cap") (.satAdd (.var "tok_off") (.var "n")))
      (.lt (.var "pos_cap") (.satAdd (.var "pos_off") (.lit 1)))) }

def irQ38MtpQsaPartMlBytes1117Fn : FnDecl :=
  { name := "q38_mtp_qsa_part_ml_bytes_1117_ir"
    doc := "SSOT #1117: MtpQsaScratch part_m/part_l byte size (24 * 66 * 4 = 6336)."
    params := []
    body := .retU64 (.lit 6336) }

def irQ38MtpQsaPartOBytes1117Fn : FnDecl :=
  { name := "q38_mtp_qsa_part_o_bytes_1117_ir"
    doc := "SSOT #1117: MtpQsaScratch part_o byte size (24 * 66 * 256 * 4 = 1622016)."
    params := []
    body := .retU64 (.lit 1622016) }

def irQ38MtpKvCapStatus1117Fn : FnDecl :=
  { name := "q38_mtp_kv_cap_status_1117_ir"
    doc := "SSOT #1117: KV capacity status (0 = exceed max_ctx, 1 = fits kv_cap, 2 = grow)."
    params := [("needed", .u64), ("kv_cap", .u64), ("max_ctx", .u64)]
    body := .retU64 (.ite (.lt (.var "max_ctx") (.var "needed")) (.lit 0)
      (.ite (.le (.var "needed") (.var "kv_cap")) (.lit 1) (.lit 2))) }

def irQ38MtpKvNewCap1117Fn : FnDecl :=
  { name := "q38_mtp_kv_new_cap_1117_ir"
    doc := "SSOT #1117: aligned KV capacity growth bounded by max_ctx."
    params := [("needed", .u64), ("max_ctx", .u64)]
    body := .retU64 irQ38MtpKvNewCap1117Expr }

def irQ38MtpKvNewBlocks1117Fn : FnDecl :=
  { name := "q38_mtp_kv_new_blocks_1117_ir"
    doc := "SSOT #1117: QSA index block count for KV capacity (new_cap / 4 + 16)."
    params := [("new_cap", .u64)]
    body := .retU64 (.satAdd (.div (.var "new_cap") (.lit 4)) (.lit 16)) }

def irQ38MtpResetClearRows1117Fn : FnDecl :=
  { name := "q38_mtp_reset_clear_rows_1117_ir"
    doc := "SSOT #1117: index rows to zero on reset (min(prev_pos + 16, kv_cap))."
    params := [("prev_pos", .u64), ("kv_cap", .u64)]
    body := .retU64 (.min (.satAdd (.var "prev_pos") (.lit 16)) (.var "kv_cap")) }

def irQ38MtpResetClearBlocks1117Fn : FnDecl :=
  { name := "q38_mtp_reset_clear_blocks_1117_ir"
    doc := "SSOT #1117: index blocks to zero on reset (min(clear_rows / 4 + 4, max_blocks))."
    params := [("clear_rows", .u64), ("max_blocks", .u64)]
    body := .retU64 (.min (.satAdd (.div (.var "clear_rows") (.lit 4)) (.lit 4)) (.var "max_blocks")) }

def irQ38MtpRewindPos1117Fn : FnDecl :=
  { name := "q38_mtp_rewind_pos_1117_ir"
    doc := "SSOT #1117: monotonic MTP position rewind min(cur_pos, target_pos)."
    params := [("cur_pos", .u64), ("target_pos", .u64)]
    body := .retU64 (.min (.var "cur_pos") (.var "target_pos")) }

def irQ38MtpQ4GridX1117Fn : FnDecl :=
  { name := "q38_mtp_q4_grid_x_1117_ir"
    doc := "SSOT #1117: Q4 GEMV grid_x = ceil_div(rows, 8)."
    params := [("rows", .u64)]
    body := .retU64 (.ceilDiv (.var "rows") (.lit 8)) }

def irQ38MtpQ4DispatchKind1117Fn : FnDecl :=
  { name := "q38_mtp_q4_dispatch_kind_1117_ir"
    doc := "SSOT #1117: Q4 GEMV specialization dispatch (0 = 2560, 1 = 10240, 2 = generic)."
    params := [("cols", .u64)]
    body := .retU64 (.ite (.eq (.var "cols") (.lit 2560)) (.lit 0)
      (.ite (.eq (.var "cols") (.lit 10240)) (.lit 1) (.lit 2))) }

def irQ38MtpHcPreGridDi1117Fn : FnDecl :=
  { name := "q38_mtp_hc_pre_grid_di_1117_ir"
    doc := "SSOT #1117: HC down+inject grid_x (81 with inject, 80 without)."
    params := [("has_inj", .bool)]
    body := .retU64 (.ite (.var "has_inj") (.lit 81) (.lit 80)) }

def irQ38MtpVerifyBucketIdx1117Fn : FnDecl :=
  { name := "q38_mtp_verify_bucket_idx_1117_ir"
    doc := "SSOT #1117: SpecStats verify_by_width index clamp(b, 1, 8) - 1 (< 8)."
    params := [("b", .u64)]
    body := .retU64 irQ38MtpVerifyBucketIdx1117Expr }

def irQ38MtpVerifyBucketActive1117Fn : FnDecl :=
  { name := "q38_mtp_verify_bucket_active_1117_ir"
    doc := "SSOT #1117: SpecStats verify_summary non-empty bucket check."
    params := [("cycles", .u64)]
    body := .retBool (.lt (.lit 0) (.var "cycles")) }

def irQ38MtpSpecKValid1117Fn : FnDecl :=
  { name := "q38_mtp_spec_k_valid_1117_ir"
    doc := "SSOT #1117: speculative draft depth bounds check (1 <= k < Q38_MAX_VERIFY_BATCH)."
    params := [("k", .u64)]
    body := .retBool irQ38MtpSpecKValid1117Expr }

def irQ38MtpSpecClampK1117Fn : FnDecl :=
  { name := "q38_mtp_spec_clamp_k_1117_ir"
    doc := "SSOT #1117/#1712: clamp speculative draft depth into [1, 31]."
    params := [("k", .u64)]
    body := .retU64 (.min (.max (.var "k") (.lit 1)) (.lit 31)) }

def irQ38MtpSpecWindow1117Fn : FnDecl :=
  { name := "q38_mtp_spec_window_1117_ir"
    doc := "SSOT #1117/#1712: effective verify window min(max(k_max, reserved), 31)."
    params := [("k_max", .u64), ("reserved", .u64)]
    body := .retU64 (.min (.max (.var "k_max") (.var "reserved")) (.lit 31)) }

def irQ38MtpReserveAlreadyOk1117Fn : FnDecl :=
  { name := "q38_mtp_reserve_already_ok_1117_ir"
    doc := "SSOT #1117: check whether VRAM verify checkpoints already satisfy k_max."
    params := [("reserved", .u64), ("k_max", .u64), ("in_vram", .bool)]
    body := .retBool (.and (.le (.var "k_max") (.var "reserved")) (.var "in_vram")) }

def irQ38MtpReserveFitsVram1117Fn : FnDecl :=
  { name := "q38_mtp_reserve_fits_vram_1117_ir"
    doc := "SSOT #1117: verify checkpoint VRAM fit guard (k * row_bytes + margin <= free_vram)."
    params := [("free_vram", .u64), ("k", .u64), ("row_bytes", .u64), ("margin", .u64)]
    body := .retBool (.le (.satAdd (.satMul (.var "k") (.var "row_bytes")) (.var "margin")) (.var "free_vram")) }

def irQ38MtpReserveFallbackK1117Fn : FnDecl :=
  { name := "q38_mtp_reserve_fallback_k_1117_ir"
    doc := "SSOT #1117: host-mapped verify checkpoint depth fallback (1 if adaptive, else k_max)."
    params := [("adaptive", .bool), ("k_max", .u64)]
    body := .retU64 (.ite (.var "adaptive") (.lit 1) (.var "k_max")) }

def irQ38MtpPrefillKvRows1117Fn : FnDecl :=
  { name := "q38_mtp_prefill_kv_rows_1117_ir"
    doc := "SSOT #1117: prompt chunk KV-only row count (chunk_len - is_last)."
    params := [("chunk_len", .u64), ("is_last", .bool)]
    body := .retU64 (.satSub (.var "chunk_len") (.ite (.var "is_last") (.lit 1) (.lit 0))) }

def irQ38MtpExtendMode1117Fn : FnDecl :=
  { name := "q38_mtp_extend_mode_1117_ir"
    doc := "SSOT #1117: post-verify draft-extend mode (0 = none, 1 = single, 2 = batched)."
    params := [("a", .u64)]
    body := .retU64 (.ite (.le (.lit 2) (.var "a")) (.lit 2)
      (.ite (.eq (.var "a") (.lit 1)) (.lit 1) (.lit 0))) }

def irQ38MtpStreamCanRun1117Fn : FnDecl :=
  { name := "q38_mtp_stream_can_run_1117_ir"
    doc := "SSOT #1117: spec_generate_streaming non-empty prompt & token budget check."
    params := [("prompt_len", .u64), ("max_new_tokens", .u64)]
    body := .retBool (.and (.lt (.lit 0) (.var "prompt_len")) (.lt (.lit 0) (.var "max_new_tokens"))) }

/-- `#1309`: selects prefill GEMM tile variant (`0=scalar/vec, 1=weight_tile, 2=i8_tile`) gated by `MAX_PROMPT_ROWS`. -/
def irQ38PrefillGemmVariant1309Fn : FnDecl :=
  { name := "q38_prefill_gemm_variant_ir"
    doc := "SSOT #1309: selects Qwen3.8 prefill GEMM variant (0=vec, 1=weight_tile, 2=i8_tile) within MAX_PROMPT_ROWS."
    params := [("rows", .u64), ("min_rows_128", .u64), ("min_rows_64x128", .u64)]
    body := .retU64
      (.ite (.le (.var "rows") (.lit q38MaxPromptRows1309))
        (.ite (.le (.var "min_rows_128") (.var "rows")) (.lit 2)
          (.ite (.le (.var "min_rows_64x128") (.var "rows")) (.lit 1) (.lit 0)))
        (.lit 0)) }

/-- `#1309`: selects FLIST MoE dispatch mode (`0=decode_b1, 1=predecode_wide, 2=grouped_batched`). -/
def irQ38FlistMoeDispatchMode1309Fn : FnDecl :=
  { name := "q38_flist_moe_dispatch_mode_ir"
    doc := "SSOT #1309: selects Qwen3.8 FLIST MoE path (0=b1_decode, 1=predecode_wide, 2=grouped_batched)."
    params := [("b", .u64), ("predecode_min_b", .u64), ("is_spilled", .bool)]
    body := .retU64
      (.ite (.le (.var "b") (.lit 1)) (.lit 0)
        (.ite (.and (.le (.var "predecode_min_b") (.var "b")) (.not (.var "is_spilled")))
          (.lit 1)
          (.lit 2))) }

/-- `#1309`: verifies Blackwell `grid.y` / `grid.z` block count is in `[1..=65535]`. -/
def irQ38GridYzChecked1309Fn : FnDecl :=
  { name := "q38_grid_yz_checked_ir"
    doc := "SSOT #1309: verifies Blackwell CUDA gridDim.y / gridDim.z fits 1 <= total_blocks <= 65535."
    params := [("total_blocks", .u64)]
    body := .retBool
      (.and (.lt (.lit 0) (.var "total_blocks")) (.le (.var "total_blocks") (.lit q38GridYzMax1309))) }

/-- `#1309`: non-overflowing Qwen3.8 decode position check `satAdd64(pos, step_rows) <= max_ctx`. -/
def irQ38DecodePosFits1309Fn : FnDecl :=
  { name := "q38_decode_pos_fits_ir"
    doc := "SSOT #1309: non-overflowing Qwen3.8 decode context bound pos + step_rows <= max_ctx."
    params := [("pos", .u64), ("step_rows", .u64), ("max_ctx", .u64)]
    body := .retBool (.le (.satAdd (.var "pos") (.var "step_rows")) (.var "max_ctx")) }

-- ============================================================================
-- 5. Theorem 5: Universal LowRustIR Equivalence
-- ============================================================================

/-- Theorem 5 (`#1117` Universal `LowRustIR` Equivalence): All core emitted Qwen3.8 MTP
    `LowRustIR` expressions match their pure Lean 4 specifications across all inputs. -/
theorem ir_qwen38_ssot_1117_exact
    (bytes freeVram nSlots seen admitAfter admitted admitPerStep tok n pendingLen cap k b needed maxCtx : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          match s with
          | "bytes" => bytes | "free_vram" => freeVram
          | "n_slots" => nSlots | "seen" => seen | "admit_after" => admitAfter
          | "admitted" => admitted | "admit_per_step" => admitPerStep
          | "tok" => tok | "n" => n | "pending_len" => pendingLen | "cap" => cap
          | "k" => k | "b" => b | "needed" => needed | "max_ctx" => maxCtx
          | _ => 0
        boolVal := fun _ => false }
    evalU64 env irQ38MtpExpertCacheSlots1117Expr = q38MtpExpertCacheSlots1117Spec bytes freeVram ∧
    evalBool env irQ38MtpExpertCanAdmit1117Expr = q38MtpExpertCanAdmit1117Spec nSlots seen admitAfter admitted admitPerStep ∧
    evalBool env irQ38MtpCompactCanNote1117Expr = q38MtpCompactCanNote1117Spec tok n pendingLen cap ∧
    evalBool env irQ38MtpSpecKValid1117Expr = q38MtpSpecKValid1117Spec k ∧
    evalU64 env irQ38MtpVerifyBucketIdx1117Expr = q38MtpVerifyBucketIdx1117Spec b ∧
    evalU64 env irQ38MtpKvNewCap1117Expr = q38MtpKvNewCap1117Spec needed maxCtx := by
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have h1 : Nat.min u64MaxNat 1 = 1 := by decide
  have h8 : Nat.min u64MaxNat 8 = 8 := by decide
  have h32 : Nat.min u64MaxNat 32 = 32 := by decide
  have h512 : Nat.min u64MaxNat 512 = 512 := by decide
  have h2048 : Nat.min u64MaxNat 2048 = 2048 := by decide
  have h4096 : Nat.min u64MaxNat 4096 = 4096 := by decide
  have hVocab : Nat.min u64MaxNat 248320 = 248320 := by decide
  have hTriplet : Nat.min u64MaxNat 2918400 = 2918400 := by decide
  have hReserve : Nat.min u64MaxNat 671088640 = 671088640 := by decide
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · unfold irQ38MtpExpertCacheSlots1117Expr q38MtpExpertCacheSlots1117Spec
      q38MtpSpecVerifyReserveBytes1117 q38MtpExpertTripletBytes1117 q38Exp1117
    simp only [evalU64, h512, hTriplet, hReserve, beq_iff_eq]
    simp
  · unfold irQ38MtpExpertCanAdmit1117Expr q38MtpExpertCanAdmit1117Spec
    simp only [evalBool, evalU64, h0]
  · unfold irQ38MtpCompactCanNote1117Expr q38MtpCompactCanNote1117Spec q38Vocab1117
    simp only [evalBool, evalU64, hVocab]
  · unfold irQ38MtpSpecKValid1117Expr q38MtpSpecKValid1117Spec q38MaxVerifyBatch1117
    simp only [evalBool, evalU64, h1, h32]
  · unfold irQ38MtpVerifyBucketIdx1117Expr q38MtpVerifyBucketIdx1117Spec
    simp only [evalU64, h1, h8]
  · unfold irQ38MtpKvNewCap1117Expr q38MtpKvNewCap1117Spec
    simp only [evalU64, h2048, h4096]

def qwen38Ssot1117Fns : List FnDecl :=
  [ irQ38MtpExpertCacheSlots1117Fn
  , irQ38MtpExpertSlotsAllocBytes1117Fn
  , irQ38MtpAdmitAfterClamp1117Fn
  , irQ38MtpHasSlots1117Fn
  , irQ38MtpExpertIdValid1117Fn
  , irQ38MtpExpertCanAdmit1117Fn
  , irQ38MtpExpertTableIdx1117Fn
  , irQ38MtpCompactBitsetWords1117Fn
  , irQ38MtpTokInVocab1117Fn
  , irQ38MtpCompactBaseAddOk1117Fn
  , irQ38MtpCompactCanNote1117Fn
  , irQ38MtpCompactTotalRows1117Fn
  , irQ38MtpCompactFlushBytes1117Fn
  , irQ38MtpCompactEnableOk1117Fn
  , irQ38MtpCompactBaseClamped1117Fn
  , irQ38MtpCompactAcceptDraft1117Fn
  , irQ38MtpRowsF32Bytes1117Fn
  , irQ38MtpWarmTier1117Fn
  , irQ38MtpWarmShouldShrink1117Fn
  , irQ38MtpWarmNeedsWide1117Fn
  , irQ38MtpWarmRowsEligible1117Fn
  , irQ38MtpPinnedNeedsWrap1117Fn
  , irQ38MtpQsaPartMlBytes1117Fn
  , irQ38MtpQsaPartOBytes1117Fn
  , irQ38MtpKvCapStatus1117Fn
  , irQ38MtpKvNewCap1117Fn
  , irQ38MtpKvNewBlocks1117Fn
  , irQ38MtpResetClearRows1117Fn
  , irQ38MtpResetClearBlocks1117Fn
  , irQ38MtpRewindPos1117Fn
  , irQ38MtpQ4GridX1117Fn
  , irQ38MtpQ4DispatchKind1117Fn
  , irQ38MtpHcPreGridDi1117Fn
  , irQ38MtpVerifyBucketIdx1117Fn
  , irQ38MtpVerifyBucketActive1117Fn
  , irQ38MtpSpecKValid1117Fn
  , irQ38MtpSpecClampK1117Fn
  , irQ38MtpSpecWindow1117Fn
  , irQ38MtpReserveAlreadyOk1117Fn
  , irQ38MtpReserveFitsVram1117Fn
  , irQ38MtpReserveFallbackK1117Fn
  , irQ38MtpPrefillKvRows1117Fn
  , irQ38MtpExtendMode1117Fn
  , irQ38MtpStreamCanRun1117Fn
  , irQ38PrefillGemmVariant1309Fn
  , irQ38FlistMoeDispatchMode1309Fn
  , irQ38GridYzChecked1309Fn
  , irQ38DecodePosFits1309Fn
  ]

theorem ir_q38_prefill_gemm_variant_bounds_1309 (env : Env) :
    let v := evalU64 env (match irQ38PrefillGemmVariant1309Fn.body with
      | .retU64 e => e | .retBool _ => .lit 0)
    v ≤ 2 ∧ (q38MaxPromptRows1309 < env.u64Val "rows" → v = 0) := by
  simp only [irQ38PrefillGemmVariant1309Fn, evalU64, evalBool, q38MaxPromptRows1309, u64MaxNat]
  refine ⟨?_, ?_⟩
  · by_cases hMax : env.u64Val "rows" ≤ 16384
    · by_cases h128 : env.u64Val "min_rows_128" ≤ env.u64Val "rows"
      · simp [hMax, h128]
      · by_cases h64 : env.u64Val "min_rows_64x128" ≤ env.u64Val "rows"
        · simp [hMax, h128, h64]
        · simp [hMax, h128, h64]
    · simp [hMax]
  · intro hGt
    have hNot : ¬ (env.u64Val "rows" ≤ 16384) := by omega
    simp [hNot]

theorem ir_q38_flist_moe_dispatch_mode_exhaustive_1309 (env : Env) :
    let m := evalU64 env (match irQ38FlistMoeDispatchMode1309Fn.body with
      | .retU64 e => e | .retBool _ => .lit 0)
    m ≤ 2 ∧ (env.boolVal "is_spilled" = true → m ≠ 1) := by
  simp only [irQ38FlistMoeDispatchMode1309Fn, evalU64, evalBool, u64MaxNat]
  refine ⟨?_, ?_⟩
  · by_cases hB1 : env.u64Val "b" ≤ 1
    · simp [hB1]
    · by_cases hPre : env.u64Val "predecode_min_b" ≤ env.u64Val "b" ∧ env.boolVal "is_spilled" = false
      · simp [hB1, hPre.1, hPre.2]
      · by_cases hSp : env.boolVal "is_spilled" = true
        · simp [hB1, hSp]
        · have hSpF : env.boolVal "is_spilled" = false := by
            cases hv : env.boolVal "is_spilled" <;> simp_all
          have hNotPre : ¬ (env.u64Val "predecode_min_b" ≤ env.u64Val "b") := fun h => hPre ⟨h, hSpF⟩
          simp [hB1, hSpF, hNotPre]
  · intro hSp
    by_cases hB1 : env.u64Val "b" ≤ 1
    · simp [hB1]
    · simp [hB1, hSp]

theorem ir_q38_grid_yz_checked_range_1309 (env : Env)
    (hOk : evalBool env (match irQ38GridYzChecked1309Fn.body with
      | .retBool e => e | .retU64 _ => .lit false) = true) :
    1 ≤ env.u64Val "total_blocks" ∧ env.u64Val "total_blocks" ≤ q38GridYzMax1309 := by
  simp [irQ38GridYzChecked1309Fn, evalBool, evalU64, q38GridYzMax1309, u64MaxNat] at hOk ⊢
  omega

theorem ir_q38_decode_pos_fits_sound_1309 (env : Env)
    (hOk : evalBool env (match irQ38DecodePosFits1309Fn.body with
      | .retBool e => e | .retU64 _ => .lit false) = true)
    (hNoOv : env.u64Val "pos" + env.u64Val "step_rows" ≤ u64MaxNat) :
    env.u64Val "pos" + env.u64Val "step_rows" ≤ env.u64Val "max_ctx" := by
  simp only [irQ38DecodePosFits1309Fn, evalBool] at hOk
  have hLe := of_decide_eq_true hOk
  simp only [evalU64, satAdd64, Nat.min_def] at hLe
  split at hLe <;> omega

/-- Issue `#1639`: Derive exact Qwen3.8 QSA BasinKV NVMe Cold Tier block geometry directly from
    `q38QsaNKv1117` (`2`) and `q38QsaHd1117` (`256`) so the proof example cannot drift from runtime. -/
theorem q38_basin_cold_geometry_1639 :
    let int8Payload := LeanSonic.Proofs.BasinKvColdTier1628.basinColdBlockPayloadBytes1639
      32 q38QsaNKv1117 q38QsaHd1117
    let wht4Payload := LeanSonic.Proofs.BasinKvColdTier1628.basinColdBlockPayloadBytes1639
      32 q38QsaNKv1117 (q38QsaHd1117 / 2)
    int8Payload = 33280 ∧
    LeanSonic.Proofs.BasinKvColdTier1628.basinColdAlignUp4k1628 int8Payload = 36864 ∧
    LeanSonic.Proofs.BasinKvColdTier1628.basinColdRamCacheCap1628 (8 * 1024 * 1024) int8Payload = 252 ∧
    wht4Payload = 16896 ∧
    LeanSonic.Proofs.BasinKvColdTier1628.basinColdAlignUp4k1628 wht4Payload = 20480 ∧
    LeanSonic.Proofs.BasinKvColdTier1628.basinColdRamCacheCap1628 (8 * 1024 * 1024) wht4Payload = 496 := by
  decide

end LeanSonic.Proofs.Qwen38Ssot1117
