/-
  LeanSonic v3.0.0 — Layer 1 C-FFI Export Boundary (`Export/PlanFfi.lean`)
  ========================================================================
  Statically linked into `crates/leansonic-lean-ffi` (`--features lean-ffi`).
  - Zero `extern`, zero `unsafe`, zero `sorry`, zero custom `axiom`.
  - Fixed-width integer C ABI (`UInt64`, `UInt8`) only; never exposes Lean objects or GPU pointers.
-/

import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.MathAndIsa
import LeanSonic.Core.PerfBound
import LeanSonic.Core.PlanIR
import LeanSonic.Policy.ModelAndServingPolicy
import LeanSonic.Proofs.V3Foundation

namespace LeanSonic.Export.PlanFfi

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.MathAndIsa
open LeanSonic.Core.PerfBound
open LeanSonic.Core.PlanIR
open LeanSonic.Policy.ModelAndServing
open LeanSonic.Proofs.V3Foundation

@[export leansonic_v3_memory_plan_fits]
def ffiMemoryPlanFits
    (freeVram freeRam vramNeed hostNeed vramRes ramRes : UInt64)
    (isUnified : UInt8) : UInt8 :=
  if memoryPlanFitsNatSpec
      freeVram.toNat freeRam.toNat vramNeed.toNat hostNeed.toNat
      vramRes.toNat ramRes.toNat (isUnified != 0)
  then 1 else 0

@[export leansonic_v3_sm120_carveout_kib]
def ffiSm120CarveoutKiB (totalSmemBytes : UInt64) : UInt64 :=
  UInt64.ofNat (sm120CarveoutKiBTotal totalSmemBytes.toNat)

@[export leansonic_v3_check_rtx_pro_5000_kernel]
def ffiCheckRtxPro5000Kernel
    (threadsPerCta rawRegs userSmem alignPad ctasPerSm clusterCtas minL1KiB : UInt64) : UInt8 :=
  if checkKernelOnProfile rtxPro5000Cc120Drv13020
      threadsPerCta.toNat rawRegs.toNat userSmem.toNat alignPad.toNat
      ctasPerSm.toNat clusterCtas.toNat minL1KiB.toNat
  then 1 else 0

@[export leansonic_v3_check_rtx_pro_4500_kernel]
def ffiCheckRtxPro4500Kernel
    (threadsPerCta rawRegs userSmem alignPad ctasPerSm clusterCtas minL1KiB : UInt64) : UInt8 :=
  if checkKernelOnProfile rtxPro4500Cc120Drv13020
      threadsPerCta.toNat rawRegs.toNat userSmem.toNat alignPad.toNat
      ctasPerSm.toNat clusterCtas.toNat minL1KiB.toNat
  then 1 else 0

@[export leansonic_v3_plan_q4_gemv_2560_packed]
def ffiPlanQ4Gemv2560Packed (rows : UInt64) (hasR2 : UInt8) : UInt64 :=
  UInt64.ofNat (packQ4Gemv2560Plan rows.toNat (hasR2 != 0))

@[export leansonic_v3_plan_prefill_i8_gemm_packed]
def ffiPlanPrefillI8GemmPacked (rows tokens minTokens128 : UInt64) : UInt64 :=
  UInt64.ofNat (packPrefillI8GemmPlan rows.toNat tokens.toNat minTokens128.toNat)

@[export leansonic_v3_select_moe_regime_packed]
def ffiSelectMoeRegimePacked (tokenPairs minMmaPairs : UInt64) : UInt64 :=
  UInt64.ofNat (selectMoeRegimePacked tokenPairs.toNat minMmaPairs.toNat)

@[export leansonic_v3_check_visit_op]
def ffiCheckVisitOp
    (vIdx expIdx physId physCnt topK numExp : UInt64) : UInt8 :=
  if checkSingleVisitValid
      vIdx.toNat expIdx.toNat physId.toNat physCnt.toNat topK.toNat numExp.toNat
  then 1 else 0

@[export leansonic_v3_check_hybrid_state_pool]
def ffiCheckHybridStatePool
    (maxSlots specWin maxBatch kvAlign swaWin swaRing recSlots margin : UInt64) : UInt8 :=
  if checkHybridStatePoolPolicy
      maxSlots.toNat specWin.toNat maxBatch.toNat kvAlign.toNat
      swaWin.toNat swaRing.toNat recSlots.toNat margin.toNat
  then 1 else 0

@[export leansonic_v3_vram_ledger_can_reserve]
def ffiVramLedgerCanReserve (currentUsed delta budget : UInt64) : UInt8 :=
  if vramLedgerCanReserveNat currentUsed.toNat delta.toNat budget.toNat
  then 1 else 0

@[export leansonic_v3_plan_q4_nvfp4_streamk_packed]
def ffiPlanQ4Nvfp4StreamKPacked (m nTot smCount : UInt64) : UInt64 :=
  UInt64.ofNat (packQ4Nvfp4StreamKPlan m.toNat nTot.toNat smCount.toNat)

@[export leansonic_v3_plan_q4_bf16_tc_packed]
def ffiPlanQ4Bf16TcPacked (m n minTiles128x128 : UInt64) : UInt64 :=
  UInt64.ofNat (packQ4Bf16TcPlan m.toNat n.toNat minTiles128x128.toNat)

@[export leansonic_v3_rng_domain_key_scalar]
def ffiRngDomainKeyScalar (subkey : UInt64) : UInt64 :=
  UInt64.ofNat (v3RngDomainKeyScalar subkey.toNat)

@[export leansonic_v3_rng_domain_key_gumbel]
def ffiRngDomainKeyGumbel (row vocabId : UInt64) : UInt64 :=
  UInt64.ofNat (v3RngDomainKeyGumbel row.toNat vocabId.toNat)

@[export leansonic_v3_splitmix64_from_lane_key]
def ffiSplitMix64FromLaneKey (seed step laneKey : UInt64) : UInt64 :=
  UInt64.ofNat (v3SplitMix64FromLaneKey seed.toNat step.toNat laneKey.toNat)

@[export leansonic_v3_compile_plan_op_packed]
def ffiCompilePlanOpPacked (modelId smCount opIdx : UInt64) : UInt64 :=
  UInt64.ofNat (compileModelPlanOpPacked modelId.toNat smCount.toNat opIdx.toNat)

@[export leansonic_v3_verify_model_plan]
def ffiVerifyModelPlan (modelId smCount : UInt64) : UInt8 :=
  if verifyModelPlan modelId.toNat smCount.toNat then 1 else 0

@[export leansonic_v3_verify_fault_injected_plan]
def ffiVerifyFaultInjectedPlan (faultKind : UInt64) : UInt8 :=
  if verifyFaultInjectedPlan faultKind.toNat then 1 else 0

@[export leansonic_v3_plan_q4_w8a8_fp8_streamk_packed]
def ffiPlanQ4W8A8Fp8StreamKPacked (m nTot splitK smCount : UInt64) (isFp8 : UInt8) : UInt64 :=
  UInt64.ofNat (packQ4W8A8Fp8StreamKPlan m.toNat nTot.toNat splitK.toNat smCount.toNat (isFp8 != 0))

@[export leansonic_v3_plan_q4_qsa_flash_attn_packed]
def ffiPlanQ4QsaFlashAttnPacked (bTokens : UInt64) : UInt64 :=
  UInt64.ofNat (packQ4QsaFlashAttnPlan bTokens.toNat)

@[export leansonic_v3_shortlist_bound_k_sup]
def ffiShortlistBoundKSup (kSup supportLen : UInt64) : UInt64 :=
  UInt64.ofNat (shortlistBoundKSupNat kSup.toNat supportLen.toNat)

@[export leansonic_v3_classify_batch_slot_masks_924]
def ffiClassifyBatchSlotMasks924 (anyBitset : UInt8) (forbidCount activeCount : UInt64) : UInt64 :=
  UInt64.ofNat (classifyBatchSlotMasks924Nat (anyBitset != 0) forbidCount.toNat activeCount.toNat)

@[export leansonic_v3_forbid_chunk_row_slot_idx_924]
def ffiForbidChunkRowSlotIdx924 (chunkOff localRow mPer : UInt64) : UInt64 :=
  UInt64.ofNat (forbidChunkRowSlotIdx924Nat chunkOff.toNat localRow.toNat mPer.toNat)

@[export leansonic_v3_cert_head_chunk_full_mask_924]
def ffiCertHeadChunkFullMask924 (subRows : UInt64) : UInt64 :=
  UInt64.ofNat (certHeadChunkFullMask924Nat subRows.toNat)

@[export leansonic_v3_cert_head_mixed_chunk_dispatch_924]
def ffiCertHeadMixedChunkDispatch924 (rowMask subRows : UInt64) : UInt64 :=
  UInt64.ofNat (certHeadMixedChunkDispatch924Nat rowMask.toNat subRows.toNat)

@[export leansonic_v3_forbid_mask_row_active_924]
def ffiForbidMaskRowActive924 (rowMask localRow subRows : UInt64) : UInt8 :=
  if forbidMaskRowActive924Nat rowMask.toNat localRow.toNat subRows.toNat then 1 else 0

@[export leansonic_v3_dflash2_partial_suffix_dispatch_923]
def ffiDflash2PartialSuffixDispatch923 (cActive uMiss maxUCompact : UInt64) : UInt64 :=
  UInt64.ofNat (dflash2PartialSuffixDispatch923Nat cActive.toNat uMiss.toNat maxUCompact.toNat)

@[export leansonic_v3_adaptive_suffix_burst_k_928]
def ffiAdaptiveSuffixBurstK928
    (matchLen minMatch maxBurstK cSlots maxC : UInt64) : UInt64 :=
  UInt64.ofNat (adaptiveSuffixBurstK928Nat matchLen.toNat minMatch.toNat maxBurstK.toNat cSlots.toNat maxC.toNat)

@[export leansonic_v3_q4_suffix_arm_valid_928]
def ffiQ4SuffixArmValid928 (enabled : UInt8) (slot srcPos anchoredN : UInt64) : UInt8 :=
  if q4SuffixArmValid928Nat (enabled != 0) slot.toNat srcPos.toNat anchoredN.toNat then 1 else 0

@[export leansonic_v3_q4_suffix_peek_bounds_928]
def ffiQ4SuffixPeekBounds928
    (enabled : UInt8) (slot srcPos matchLen anchoredN historyLen maxK : UInt64) : UInt64 :=
  UInt64.ofNat
    (q4SuffixPeekBounds928Nat (enabled != 0) slot.toNat srcPos.toNat matchLen.toNat
      anchoredN.toNat historyLen.toNat maxK.toNat)

@[export leansonic_v3_plan_q4_bf16_dense_qsa_931]
def ffiPlanQ4Bf16DenseQsa931
    (kvMode selPtr startPos bTokens smMaj : UInt64) : UInt64 :=
  UInt64.ofNat
    (packQ4Bf16DenseQsa931Plan kvMode.toNat selPtr.toNat startPos.toNat bTokens.toNat smMaj.toNat)

@[export leansonic_v3_plan_df2_wide_gemm_929]
def ffiPlanDf2WideGemm929
    (rows cols c slices minWideC : UInt64) : UInt64 :=
  UInt64.ofNat
    (packDf2WideGemm929Plan rows.toNat cols.toNat c.toNat slices.toNat minWideC.toNat)

@[export leansonic_v3_plan_q4_gdn_wy_scan_v310]
def ffiPlanQ4GdnWyScanV310 (smCount : UInt64) : UInt64 :=
  UInt64.ofNat (packQ4GdnWyScanV310Plan smCount.toNat)

@[export leansonic_v3_kernel_lower_bound_ns_v320]
def ffiKernelLowerBoundNsV320
    (bytesMoved flops bwMBps tcGflops fixedLaunchNs : UInt64) : UInt64 :=
  UInt64.ofNat
    (kernelLowerBoundNsV320 bytesMoved.toNat flops.toNat bwMBps.toNat tcGflops.toNat
      fixedLaunchNs.toNat)

@[export leansonic_v3_eval_perf_verdict_v320]
def ffiEvalPerfVerdictV320
    (measuredNs lbNs e2eTotalNs solThreshBps amdahlFloorBps
     gridCtas ctasPerSm smCount flags : UInt64) : UInt64 :=
  UInt64.ofNat
    (evalPerfVerdictV320Packed measuredNs.toNat lbNs.toNat e2eTotalNs.toNat
      solThreshBps.toNat amdahlFloorBps.toNat gridCtas.toNat ctasPerSm.toNat
      smCount.toNat flags.toNat)

@[export leansonic_v3_plan_q4_bq_multi4_v320]
def ffiPlanQ4BqMulti4V320
    (totRows cols b xqNonNull fmt rowsAligned8 smCount : UInt64) : UInt64 :=
  UInt64.ofNat
    (packQ4BqMulti4V320Plan totRows.toNat cols.toNat b.toNat xqNonNull.toNat
      fmt.toNat rowsAligned8.toNat smCount.toNat)

end LeanSonic.Export.PlanFfi
