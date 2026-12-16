/-
  LeanSonic — `Proofs/V3Foundation.lean` (Issue #1010): Locked LowRustIR exactness theorems & re-exports.
-/

import LeanSonic.Proofs.V3Foundation.PlanDefs

namespace LeanSonic.Proofs.V3Foundation
open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.MathAndIsa
open LeanSonic.Core.Hypotheses
open LeanSonic.Core.LowRustIR
open LeanSonic.Core.PerfBound
open LeanSonic.Policy.ModelAndServing

private theorem v3_rng_lit_min_eq :
    Nat.min u64MaxNat (v3RngDomainGumbelBit - 1) = v3RngDomainGumbelBit - 1 ∧
    Nat.min u64MaxNat v3RngDomainGumbelBit = v3RngDomainGumbelBit ∧
    Nat.min u64MaxNat (v3RngMaxRows - 1) = v3RngMaxRows - 1 ∧
    Nat.min u64MaxNat (v3RngMaxVocab - 1) = v3RngMaxVocab - 1 ∧
    Nat.min u64MaxNat v3RngStepMul = v3RngStepMul ∧
    Nat.min u64MaxNat v3RngLaneMul = v3RngLaneMul ∧
    Nat.min u64MaxNat v3RngMix2Mul = v3RngMix2Mul ∧
    u64MaxNat + 1 = v3RngWordMod ∧
    (2 : Nat) ^ 32 = v3RngMaxVocab := by
  unfold u64MaxNat v3RngDomainGumbelBit v3RngMaxRows v3RngMaxVocab v3RngStepMul v3RngLaneMul v3RngMix2Mul v3RngWordMod
  refine ⟨Nat.min_eq_right (by omega), Nat.min_eq_right (by omega), Nat.min_eq_right (by omega),
          Nat.min_eq_right (by omega), Nat.min_eq_right (by omega), Nat.min_eq_right (by omega),
          Nat.min_eq_right (by omega), by omega, by decide⟩

-- ============================================================================
-- 8. Qwen4 W8A8/FP8 Stream-K (`#773`), QSA FlashAttn & Shortlist Bound LowRustIR
-- ============================================================================

/-- Dual-Blackwell Cold-L2 NCU empirical theorem (`evidence/qwen4_fp8_qsa_dual_blackwell_v3.v1.json`):
    - NVFP4 Stream-K (`55,296 B + 1,024 B -> 64 KiB` carveout, `64 KiB` L1) runs `> 2.4x` faster
      than FP8 Stream-K (`67,584 B + 1,024 B -> 100 KiB` carveout, `28 KiB` L1) on Pro 5000 and
      `> 2.6x` faster on Pro 4500.
    - Both FP8/W8A8 Stream-K (`67,584 B`) remain valid at `1 CTA/SM` with `minL1 = 28 KiB` on both SKUs. -/

private theorem eval_irSm120CarveoutKiB_any (env : Env) (e : U64Expr) :
    evalU64 env (irSm120CarveoutKiB e) = sm120CarveoutKiBTotal (evalU64 env e) := by
  unfold irSm120CarveoutKiB sm120CarveoutKiBTotal
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have h8 : Nat.min u64MaxNat 8 = 8 := by decide
  have h16 : Nat.min u64MaxNat 16 = 16 := by decide
  have h32 : Nat.min u64MaxNat 32 = 32 := by decide
  have h64 : Nat.min u64MaxNat 64 = 64 := by decide
  have h100 : Nat.min u64MaxNat 100 = 100 := by decide
  have h129 : Nat.min u64MaxNat 129 = 129 := by decide
  have h8k : Nat.min u64MaxNat (8 * 1024) = 8 * 1024 := by decide
  have h16k : Nat.min u64MaxNat (16 * 1024) = 16 * 1024 := by decide
  have h32k : Nat.min u64MaxNat (32 * 1024) = 32 * 1024 := by decide
  have h64k : Nat.min u64MaxNat (64 * 1024) = 64 * 1024 := by decide
  have h100k : Nat.min u64MaxNat (100 * 1024) = 100 * 1024 := by decide
  simp only [evalU64, evalBool, h0, h8, h16, h32, h64, h100, h129, h8k, h16k, h32k, h64k, h100k]
  by_cases c0 : evalU64 env e = 0
  · simp [c0]
  · by_cases c8 : evalU64 env e ≤ 8 * 1024
    · simp [c0, c8]
    · by_cases c16 : evalU64 env e ≤ 16 * 1024
      · simp [c0, c8, c16]
      · by_cases c32 : evalU64 env e ≤ 32 * 1024
        · simp [c0, c8, c16, c32]
        · by_cases c64 : evalU64 env e ≤ 64 * 1024
          · simp [c0, c8, c16, c32, c64]
          · by_cases c100 : evalU64 env e ≤ 100 * 1024 <;> simp [c0, c8, c16, c32, c64, c100]


private theorem nat_min_eq_zero_iff (a b : Nat) (ha : a ≠ 0) :
    Nat.min a b = 0 ↔ b = 0 := by
  by_cases h : a ≤ b
  · simp [h, ha]; omega
  · simp [Nat.min_def, h]

/-- 7 (#935): Universal exactness for `plan_q4_w8a8_fp8_streamk_packed_ir`. -/


theorem ir_sm120_carveout_kib_exact (totalSmem : Nat) :
    let env : Env :=
      { u64Val := fun s => if s == "total_smem_bytes" then totalSmem else 0
        boolVal := fun _ => false }
    evalU64 env (irSm120CarveoutKiB (.var "total_smem_bytes")) =
      sm120CarveoutKiBTotal totalSmem := by
  dsimp only [irSm120CarveoutKiB, sm120CarveoutKiBTotal, evalU64, evalBool, u64MaxNat]
  by_cases h0 : totalSmem = 0
  · subst h0; decide
  · by_cases h8 : totalSmem ≤ 8 * 1024
    · simp [h0, h8]
    · by_cases h16 : totalSmem ≤ 16 * 1024
      · simp [h0, h8, h16]
      · by_cases h32 : totalSmem ≤ 32 * 1024
        · simp [h0, h8, h16, h32]
        · by_cases h64 : totalSmem ≤ 64 * 1024
          · simp [h0, h8, h16, h32, h64]
          · by_cases h100 : totalSmem ≤ 100 * 1024
            · simp [h0, h8, h16, h32, h64, h100]
            · simp [h0, h8, h16, h32, h64, h100]

theorem ir_check_rtx_pro_5000_boundary_matches_spec :
    let eval (t r u p c cl l1 : Nat) :=
      evalBool
        { u64Val := fun s =>
            if s == "threads_per_cta" then t
            else if s == "raw_regs" then r
            else if s == "user_smem" then u
            else if s == "align_pad" then p
            else if s == "ctas_per_sm" then c
            else if s == "cluster_ctas" then cl
            else if s == "min_l1_kib" then l1
            else 0
          boolVal := fun _ => false }
        (irCheckKernelOnProfileExpr rtxPro5000Cc120Drv13020)
    eval 32 8 0 0 24 1 0 = true ∧
    eval 32 8 0 0 25 1 0 = false ∧
    eval 32 8 0 0 32 1 0 = false ∧
    eval 256 48 11520 0 5 1 64 = true ∧
    eval 256 38 11520 0 6 1 64 = false ∧
    eval 256 38 11520 0 6 1 28 = true := by
  decide

theorem ir_select_moe_regime_exact (tokenPairs minMmaPairs : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "token_pairs" then tokenPairs
          else if s == "min_mma_pairs" then minMmaPairs
          else 0
        boolVal := fun _ => false }
    evalU64 env irSelectMoeRegimeExpr = selectMoeRegimePacked tokenPairs minMmaPairs := by
  dsimp only [irSelectMoeRegimeExpr, selectMoeRegimePacked, evalU64, evalBool, u64MaxNat]
  by_cases h0 : tokenPairs = 0
  · subst h0; simp
  · by_cases hLt : tokenPairs < minMmaPairs
    · simp [h0, hLt]
    · simp [h0, hLt]

theorem ir_check_visit_op_exact
    (vIdx expIdx physId physCnt topK numExp : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "visit_index" then vIdx
          else if s == "expected_index" then expIdx
          else if s == "physical_layer_id" then physId
          else if s == "physical_layers" then physCnt
          else if s == "top_k_experts" then topK
          else if s == "num_experts" then numExp
          else 0
        boolVal := fun _ => false }
    evalBool env irCheckVisitOpExpr =
      checkSingleVisitValid vIdx expIdx physId physCnt topK numExp := by
  simp [irCheckVisitOpExpr, checkSingleVisitValid, evalBool, evalU64, Bool.and_assoc]

theorem ir_check_hybrid_state_pool_phase1_ok :
    let env : Env :=
      { u64Val := fun s =>
          if s == "max_concurrent_slots" then 64
          else if s == "spec_verify_window" then 16
          else if s == "max_batch_rows" then 64
          else if s == "kv_block_align_tokens" then 64
          else if s == "swa_window_tokens" then 1024
          else if s == "swa_ring_capacity_tokens" then 1088
          else if s == "recurrent_state_slots" then 1088
          else if s == "suffix_margin_percent" then 5
          else 0
        boolVal := fun _ => false }
    evalBool env irCheckHybridStatePoolExpr = true := by
  decide

theorem ir_vram_ledger_can_reserve_exact (currentUsed delta budget : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "current_used" then currentUsed
          else if s == "delta" then delta
          else if s == "budget" then budget
          else 0
        boolVal := fun _ => false }
    evalBool env irVramLedgerCanReserveExpr = vramLedgerCanReserveNat currentUsed delta budget := by
  dsimp only [irVramLedgerCanReserveExpr, vramLedgerCanReserveNat, evalBool, evalU64]
  by_cases h1 : currentUsed ≤ budget
  · by_cases h2 : delta ≤ budget - currentUsed
    · have hSum : currentUsed + delta ≤ budget := by omega
      simp [h1, h2, hSum]
    · have hNot : ¬ (currentUsed + delta ≤ budget) := by omega
      simp [h1, h2, hNot]
  · have hNot : ¬ (currentUsed + delta ≤ budget) := by omega
    simp [h1, hNot]

theorem ir_rng_domain_key_scalar_exact (subkey : Nat) :
    let env : Env :=
      { u64Val := fun s => if s == "subkey" then subkey else 0
        boolVal := fun _ => false }
    evalU64 env irRngDomainKeyScalarExpr = v3RngDomainKeyScalar subkey := by
  have h := v3_rng_lit_min_eq
  simp only [irRngDomainKeyScalarExpr, v3RngDomainKeyScalar, evalU64, beq_self_eq_true, ↓reduceIte, h.1]

theorem ir_rng_domain_key_gumbel_exact (row vocabId : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "row" then row
          else if s == "vocab_id" then vocabId
          else 0
        boolVal := fun _ => false }
    evalU64 env irRngDomainKeyGumbelExpr = v3RngDomainKeyGumbel row vocabId := by
  have h := v3_rng_lit_min_eq
  have hNe : ("vocab_id" == "row") = false := by decide
  simp only [irRngDomainKeyGumbelExpr, v3RngDomainKeyGumbel, evalU64,
    beq_self_eq_true, hNe, ↓reduceIte, Bool.false_eq_true,
    h.2.1, h.2.2.1, h.2.2.2.1, h.2.2.2.2.2.2.2.1, h.2.2.2.2.2.2.2.2]

theorem ir_splitmix64_from_lane_key_exact (seed step laneKey : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "seed" then seed
          else if s == "step" then step
          else if s == "lane_key" then laneKey
          else 0
        boolVal := fun _ => false }
    evalU64 env irSplitMix64FromLaneKeyExpr = v3SplitMix64FromLaneKey seed step laneKey := by
  have h := v3_rng_lit_min_eq
  have hStep : ("step" == "seed") = false := by decide
  have hLane1 : ("lane_key" == "seed") = false := by decide
  have hLane2 : ("lane_key" == "step") = false := by decide
  dsimp only [irSplitMix64FromLaneKeyExpr, v3SplitMix64FromLaneKey]
  simp only [evalU64, Env.bindU64, beq_self_eq_true, hStep, hLane1, hLane2,
    ↓reduceIte, Bool.false_eq_true,
    h.2.2.2.2.1, h.2.2.2.2.2.1, h.2.2.2.2.2.2.1, h.2.2.2.2.2.2.2.1]

theorem ir_shortlist_bound_k_sup_exact (kSup supportLen : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "k_sup" then kSup
          else if s == "support_len" then supportLen
          else 0
        boolVal := fun _ => false }
    evalU64 env irShortlistBoundKSupExpr = shortlistBoundKSupNat kSup supportLen ∧
    shortlistBoundKSupNat kSup supportLen ≤ kSup ∧
    shortlistBoundKSupNat kSup supportLen ≤ supportLen ∧
    shortlistBoundKSupNat kSup supportLen ≤ 16 := by
  have hNe : ("support_len" == "k_sup") = false := by decide
  have hMin16 : Nat.min u64MaxNat 16 = 16 := by decide
  refine ⟨?_, ?_, ?_, ?_⟩
  · simp only [irShortlistBoundKSupExpr, shortlistBoundKSupNat, evalU64,
      beq_self_eq_true, hNe, ↓reduceIte, Bool.false_eq_true, hMin16]
  · unfold shortlistBoundKSupNat
    exact Nat.le_trans (Nat.min_le_left _ _) (Nat.min_le_left _ _)
  · unfold shortlistBoundKSupNat
    exact Nat.le_trans (Nat.min_le_left _ _) (Nat.min_le_right _ _)
  · unfold shortlistBoundKSupNat
    exact Nat.min_le_right _ _

theorem ir_forbid_chunk_row_slot_idx_924_exact
    (chunkOff localRow mPer : Nat) (hNoOv : chunkOff + localRow ≤ u64MaxNat) (hM : 0 < mPer) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "chunk_off" then chunkOff
          else if s == "local_row" then localRow
          else if s == "m_per" then mPer
          else 0
        boolVal := fun _ => false }
    evalU64 env irForbidChunkRowSlotIdx924Expr = (chunkOff + localRow) / mPer := by
  have h1 : ("local_row" == "chunk_off") = false := by decide
  have h2 : ("m_per" == "chunk_off") = false := by decide
  have h3 : ("m_per" == "local_row") = false := by decide
  have hNe0 : (mPer == 0) = false := by
    simp only [beq_eq_false_iff_ne]; omega
  simp only [irForbidChunkRowSlotIdx924Expr, evalU64, beq_self_eq_true, h1, h2, h3,
    ↓reduceIte, Bool.false_eq_true, hNe0, satAdd64, Nat.min_eq_right hNoOv]

theorem ir_cert_head_chunk_full_mask_924_exact (subRows : Nat) :
    let env : Env :=
      { u64Val := fun s => if s == "sub_rows" then subRows else 0
        boolVal := fun _ => false }
    evalU64 env irCertHeadChunkFullMask924Expr = certHeadChunkFullMask924Nat subRows := by
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have h1 : Nat.min u64MaxNat 1 = 1 := by decide
  have h64 : Nat.min u64MaxNat 64 = 64 := by decide
  have hMax : Nat.min u64MaxNat u64MaxNat = u64MaxNat := Nat.min_self _
  simp only [irCertHeadChunkFullMask924Expr, certHeadChunkFullMask924Nat, evalU64, evalBool,
    beq_self_eq_true, ↓reduceIte, h0, h1, h64, hMax]
  by_cases hz : subRows = 0
  · simp [hz]
  · simp only [hz, beq_iff_eq, ↓reduceIte, decide_eq_true_eq]
    by_cases hlt : subRows < 64 <;> simp [hlt]

theorem ir_dflash2_partial_suffix_dispatch_923_exact
    (cActive uMiss maxUCompact : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "c_active" then cActive
          else if s == "u_miss" then uMiss
          else if s == "max_u_compact" then maxUCompact
          else 0
        boolVal := fun _ => false }
    evalU64 env irDflash2PartialSuffixDispatch923Expr =
      dflash2PartialSuffixDispatch923Nat cActive uMiss maxUCompact := by
  have h1 : ("u_miss" == "c_active") = false := by decide
  have h2 : ("max_u_compact" == "c_active") = false := by decide
  have h3 : ("max_u_compact" == "u_miss") = false := by decide
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have h1m : Nat.min u64MaxNat 1 = 1 := by decide
  have h2m : Nat.min u64MaxNat 2 = 2 := by decide
  simp only [irDflash2PartialSuffixDispatch923Expr, dflash2PartialSuffixDispatch923Nat,
    evalU64, evalBool, beq_self_eq_true, h1, h2, h3, ↓reduceIte, Bool.false_eq_true,
    h0, h1m, h2m]
  by_cases hc0 : cActive = 0
  · simp [hc0]
  · by_cases hu0 : uMiss = 0
    · simp [hc0, hu0]
    · by_cases h2u : 2 ≤ uMiss <;> by_cases huc : uMiss < cActive <;> by_cases hum : uMiss ≤ maxUCompact
        <;> simp [hc0, hu0, h2u, huc, hum]

/-- 1 & 2 (#935): Universal exactness for `check_rtx_pro_5000_kernel_ir` and `check_rtx_pro_4500_kernel_ir`. -/
theorem ir_check_kernel_on_profile_exact
    (prof : GpuHardwareProfile)
    (hWarpPos : prof.warpSize > 0)
    (hRegGranPos : prof.regAllocGranularity > 0)
    (hWarpLe : prof.warpSize ≤ u64MaxNat)
    (hRegGranLe : prof.regAllocGranularity ≤ u64MaxNat)
    (hSysLe : prof.sysReservedSmemPerCtaBytes ≤ u64MaxNat)
    (hCombLe : prof.combinedL1SmemKiB ≤ u64MaxNat)
    (hMaxThLe : prof.maxThreadsPerCta ≤ u64MaxNat)
    (hMaxCtaLe : prof.maxCtasPerSm ≤ u64MaxNat)
    (hMaxRegLe : prof.maxRegsPerThread ≤ u64MaxNat)
    (hMaxOptLe : prof.maxOptInSmemPerCtaBytes ≤ u64MaxNat)
    (hMaxWLe : prof.maxWarpsPerSm ≤ u64MaxNat)
    (hRegsSmLe : prof.regsPerSm ≤ u64MaxNat)
    (threads rawRegs userSmem alignPad ctas cluster minL1 : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "threads_per_cta" then threads
          else if s == "raw_regs" then rawRegs
          else if s == "user_smem" then userSmem
          else if s == "align_pad" then alignPad
          else if s == "ctas_per_sm" then ctas
          else if s == "cluster_ctas" then cluster
          else if s == "min_l1_kib" then minL1
          else 0
        boolVal := fun _ => false }
    evalBool env (irCheckKernelOnProfileExpr prof) =
      checkKernelOnProfile prof threads rawRegs userSmem alignPad ctas cluster minL1 := by
  have hWNe0 : (prof.warpSize == 0) = false := by
    simp only [beq_eq_false_iff_ne]; omega
  have hRGNe0 : (prof.regAllocGranularity == 0) = false := by
    simp only [beq_eq_false_iff_ne]; omega
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have h1 : Nat.min u64MaxNat 1 = 1 := by decide
  have h2 : Nat.min u64MaxNat 2 = 2 := by decide
  simp only [irCheckKernelOnProfileExpr, checkKernelOnProfile, roundUp64, hRGNe0,
    evalBool, evalU64, Env.bindU64, eval_irSm120CarveoutKiB_any,
    Nat.min_eq_right hWarpLe, Nat.min_eq_right hRegGranLe, Nat.min_eq_right hSysLe,
    Nat.min_eq_right hCombLe, Nat.min_eq_right hMaxThLe, Nat.min_eq_right hMaxCtaLe,
    Nat.min_eq_right hMaxRegLe, Nat.min_eq_right hMaxOptLe, Nat.min_eq_right hMaxWLe,
    Nat.min_eq_right hRegsSmLe, h0, h1, h2, hWNe0, Bool.false_eq_true, ↓reduceIte,
    Bool.and_assoc]
  rfl

theorem ir_check_rtx_pro_5000_kernel_exact
    (threads rawRegs userSmem alignPad ctas cluster minL1 : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "threads_per_cta" then threads
          else if s == "raw_regs" then rawRegs
          else if s == "user_smem" then userSmem
          else if s == "align_pad" then alignPad
          else if s == "ctas_per_sm" then ctas
          else if s == "cluster_ctas" then cluster
          else if s == "min_l1_kib" then minL1
          else 0
        boolVal := fun _ => false }
    evalBool env (irCheckKernelOnProfileExpr rtxPro5000Cc120Drv13020) =
      checkKernelOnProfile rtxPro5000Cc120Drv13020 threads rawRegs userSmem alignPad ctas cluster minL1 :=
  ir_check_kernel_on_profile_exact rtxPro5000Cc120Drv13020
    (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
    (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
    threads rawRegs userSmem alignPad ctas cluster minL1

theorem ir_check_rtx_pro_4500_kernel_exact
    (threads rawRegs userSmem alignPad ctas cluster minL1 : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "threads_per_cta" then threads
          else if s == "raw_regs" then rawRegs
          else if s == "user_smem" then userSmem
          else if s == "align_pad" then alignPad
          else if s == "ctas_per_sm" then ctas
          else if s == "cluster_ctas" then cluster
          else if s == "min_l1_kib" then minL1
          else 0
        boolVal := fun _ => false }
    evalBool env (irCheckKernelOnProfileExpr rtxPro4500Cc120Drv13020) =
      checkKernelOnProfile rtxPro4500Cc120Drv13020 threads rawRegs userSmem alignPad ctas cluster minL1 :=
  ir_check_kernel_on_profile_exact rtxPro4500Cc120Drv13020
    (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
    (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
    threads rawRegs userSmem alignPad ctas cluster minL1

/-- 3 (#935): Universal exactness for `plan_prefill_i8_gemm_packed_ir`. -/
theorem ir_plan_prefill_i8_gemm_exact (rows tokens minTokens128 : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "rows" then rows
          else if s == "tokens" then tokens
          else if s == "min_tokens_128" then minTokens128
          else 0
        boolVal := fun _ => false }
    evalU64 env irPlanPrefillI8GemmExpr = packPrefillI8GemmPlan rows tokens minTokens128 := by
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have h1 : Nat.min u64MaxNat 1 = 1 := by decide
  have h2 : Nat.min u64MaxNat 2 = 2 := by decide
  have h64 : Nat.min u64MaxNat 64 = 64 := by decide
  have h128 : Nat.min u64MaxNat 128 = 128 := by decide
  have h256 : Nat.min u64MaxNat 256 = 256 := by decide
  have h512 : Nat.min u64MaxNat 512 = 512 := by decide
  have h65535 : Nat.min u64MaxNat 65535 = 65535 := by decide
  simp [irPlanPrefillI8GemmExpr, packPrefillI8GemmPlan, evalU64, evalBool, Env.bindU64,
    h0, h1, h2, h64, h128, h256, h512, h65535]
  by_cases hu : minTokens128 ≤ tokens
  · simp [hu]
    by_cases hr : rows = 0
    · simp [hr]
    · by_cases ht : tokens = 0
      · simp [hr, ht]
      · by_cases hgx : ceilDivTotal rows 128 ≤ 65535
        · by_cases hgy : ceilDivTotal tokens 128 ≤ 65535
          · have hgyM : ceilDivTotal tokens 128 * 2 ^ 16 % (u64MaxNat + 1) = ceilDivTotal tokens 128 * 2 ^ 16 :=
              Nat.mod_eq_of_lt (by unfold u64MaxNat; omega)
            have h512M : 512 * 2 ^ 32 % (u64MaxNat + 1) = 512 * 2 ^ 32 := by decide
            have h1M : 1 * 2 ^ 48 % (u64MaxNat + 1) = 1 * 2 ^ 48 := by decide
            have h1M56 : 1 * 2 ^ 56 % (u64MaxNat + 1) = 1 * 2 ^ 56 := by decide
            have hrp : 0 < rows := by omega
            have htp : 0 < tokens := by omega
            have hgxF : ¬(ceilDivTotal rows 128 > 65535) := by omega
            have hgyF : ¬(ceilDivTotal tokens 128 > 65535) := by omega
            simp [hr, ht, hrp, htp, hgx, hgy, hgxF, hgyF, hgyM, h512M, h1M, h1M56]
          · have hgyG : ceilDivTotal tokens 128 > 65535 := by omega
            simp [hr, ht, hgx, hgy, hgyG]
        · have hgxG : ceilDivTotal rows 128 > 65535 := by omega
          simp [hr, ht, hgx, hgxG]
  · simp [hu]
    by_cases hr : rows = 0
    · simp [hr]
    · by_cases ht : tokens = 0
      · simp [hr, ht]
      · by_cases hgx : ceilDivTotal rows 128 ≤ 65535
        · by_cases hgy : ceilDivTotal tokens 64 ≤ 65535
          · have hgyM : ceilDivTotal tokens 64 * 2 ^ 16 % (u64MaxNat + 1) = ceilDivTotal tokens 64 * 2 ^ 16 :=
              Nat.mod_eq_of_lt (by unfold u64MaxNat; omega)
            have h256M : 256 * 2 ^ 32 % (u64MaxNat + 1) = 256 * 2 ^ 32 := by decide
            have h2M : 2 * 2 ^ 48 % (u64MaxNat + 1) = 2 * 2 ^ 48 := by decide
            have hrp : 0 < rows := by omega
            have htp : 0 < tokens := by omega
            have hgxF : ¬(ceilDivTotal rows 128 > 65535) := by omega
            have hgyF : ¬(ceilDivTotal tokens 64 > 65535) := by omega
            simp [hr, ht, hrp, htp, hgx, hgy, hgxF, hgyF, hgyM, h256M, h2M]
          · have hgyG : ceilDivTotal tokens 64 > 65535 := by omega
            simp [hr, ht, hgx, hgy, hgyG]
        · have hgxG : ceilDivTotal rows 128 > 65535 := by omega
          simp [hr, ht, hgx, hgxG]

/-- 4 (#935): Universal exactness for `check_hybrid_state_pool_ir` over all non-overflowing 64-bit inputs. -/
theorem ir_check_hybrid_state_pool_exact
    (maxSlots specWin maxBatch kvAlign swaWin swaRing recSlots margin : Nat)
    (hSwa : swaWin + maxBatch ≤ u64MaxNat)
    (hSpec1 : 1 + specWin ≤ u64MaxNat)
    (hRec : maxSlots * (1 + specWin) ≤ u64MaxNat)
    (hMarg100 : 100 + margin ≤ u64MaxNat)
    (hMarg8 : 8 * (100 + margin) ≤ u64MaxNat)
    (hSpec100 : specWin * 100 ≤ u64MaxNat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "max_concurrent_slots" then maxSlots
          else if s == "spec_verify_window" then specWin
          else if s == "max_batch_rows" then maxBatch
          else if s == "kv_block_align_tokens" then kvAlign
          else if s == "swa_window_tokens" then swaWin
          else if s == "swa_ring_capacity_tokens" then swaRing
          else if s == "recurrent_state_slots" then recSlots
          else if s == "suffix_margin_percent" then margin
          else 0
        boolVal := fun _ => false }
    evalBool env irCheckHybridStatePoolExpr =
      checkHybridStatePoolPolicy maxSlots specWin maxBatch kvAlign swaWin swaRing recSlots margin := by
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have h1 : Nat.min u64MaxNat 1 = 1 := by decide
  have h8 : Nat.min u64MaxNat 8 = 8 := by decide
  have h16 : Nat.min u64MaxNat 16 = 16 := by decide
  have h64 : Nat.min u64MaxNat 64 = 64 := by decide
  have h100 : Nat.min u64MaxNat 100 = 100 := by decide
  have hSwaSat : satAdd64 swaWin maxBatch = swaWin + maxBatch := by
    unfold satAdd64; exact Nat.min_eq_right hSwa
  have hSpec1Sat : satAdd64 1 specWin = 1 + specWin := by
    unfold satAdd64; exact Nat.min_eq_right hSpec1
  have hRecSat : satMul64 maxSlots (1 + specWin) = maxSlots * (1 + specWin) := by
    unfold satMul64; exact Nat.min_eq_right hRec
  have hMarg100Sat : satAdd64 100 margin = 100 + margin := by
    unfold satAdd64; exact Nat.min_eq_right hMarg100
  have hMarg8Sat : satMul64 8 (100 + margin) = 8 * (100 + margin) := by
    unfold satMul64; exact Nat.min_eq_right hMarg8
  have hSpec100Sat : satMul64 specWin 100 = specWin * 100 := by
    unfold satMul64; exact Nat.min_eq_right hSpec100
  simp [irCheckHybridStatePoolExpr, checkHybridStatePoolPolicy, evalBool, evalU64,
    h0, h1, h8, h16, h64, h100, hSwaSat, hSpec1Sat, hRecSat, hMarg100Sat, hMarg8Sat, hSpec100Sat,
    Bool.and_assoc]
  by_cases hk64 : kvAlign = 64
  · subst hk64; simp
  · simp [hk64]

/-- 5 (#935): Universal exactness for `plan_q4_nvfp4_streamk_packed_ir`. -/
theorem ir_plan_q4_nvfp4_streamk_exact (m nTot smCount : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "m" then m
          else if s == "n_tot" then nTot
          else if s == "sm_count" then smCount
          else 0
        boolVal := fun _ => false }
    evalU64 env irPlanQ4Nvfp4StreamKExpr = packQ4Nvfp4StreamKPlan m nTot smCount := by
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have h1 : Nat.min u64MaxNat 1 = 1 := by decide
  have h128 : Nat.min u64MaxNat 128 = 128 := by decide
  have h256 : Nat.min u64MaxNat 256 = 256 := by decide
  have h55296 : Nat.min u64MaxNat 55296 = 55296 := by decide
  have h65535 : Nat.min u64MaxNat 65535 = 65535 := by decide
  have h256M : 256 * 2 ^ 16 % (u64MaxNat + 1) = 256 * 2 ^ 16 := by decide
  have h55296M : 55296 * 2 ^ 32 % (u64MaxNat + 1) = 55296 * 2 ^ 32 := by decide
  have h1M48 : 1 * 2 ^ 48 % (u64MaxNat + 1) = 1 * 2 ^ 48 := by decide
  simp [irPlanQ4Nvfp4StreamKExpr, packQ4Nvfp4StreamKPlan, evalU64, evalBool, Env.bindU64,
    h0, h1, h128, h256, h55296, h65535, h256M, h55296M, h1M48]
  by_cases hm : m = 0
  · simp [hm]
  · by_cases hn : nTot = 0
    · simp [hm, hn]
    · by_cases hmod : nTot % 128 = 0
      · by_cases hsm0 : smCount = 0
        · simp [hm, hn, hmod, hsm0]
        · by_cases hsmMax : smCount ≤ 65535
          · by_cases hgx0 : Nat.min smCount (satMul64 (ceilDivTotal m 128) (nTot / 128)) = 0
            · have hMn0 : satMul64 (ceilDivTotal m 128) (nTot / 128) = 0 :=
                (nat_min_eq_zero_iff smCount _ hsm0).mp hgx0
              simp [hm, hn, hmod, hsm0, hsmMax, hMn0]
            · have hMnNe : satMul64 (ceilDivTotal m 128) (nTot / 128) ≠ 0 := by
                intro h0
                exact hgx0 ((nat_min_eq_zero_iff smCount _ hsm0).mpr h0)
              have hgxMax : Nat.min smCount (satMul64 (ceilDivTotal m 128) (nTot / 128)) ≤ 65535 :=
                Nat.le_trans (Nat.min_le_left _ _) hsmMax
              have hmp : 0 < m := by omega
              have hnp : 0 < nTot := by omega
              have hsmp : 0 < smCount := by omega
              have hgxp : 0 < Nat.min smCount (satMul64 (ceilDivTotal m 128) (nTot / 128)) := by omega
              have hsmF : ¬(smCount > 65535) := by omega
              have hgxF : ¬(Nat.min smCount (satMul64 (ceilDivTotal m 128) (nTot / 128)) > 65535) := by omega
              simp [hm, hn, hmod, hsm0, hsmMax, hMnNe, hgxMax, hmp, hnp, hsmp, hgxp, hsmF, hgxF]
          · have hsmG : smCount > 65535 := by omega
            simp [hm, hn, hmod, hsm0, hsmMax, hsmG]
      · simp [hm, hn, hmod]

private theorem ir_plan_q4_bf16_tc_exact_hi (m n minTiles128x128 : Nat)
    (hu : 96 ≤ m ∧ minTiles128x128 ≤ satMul64 (n / 128) (ceilDivTotal m 128)) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "m" then m
          else if s == "n" then n
          else if s == "min_tiles_128x128" then minTiles128x128
          else 0
        boolVal := fun _ => false }
    evalU64 env irPlanQ4Bf16TcExpr = packQ4Bf16TcPlan m n minTiles128x128 := by
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have h1 : Nat.min u64MaxNat 1 = 1 := by decide
  have h96 : Nat.min u64MaxNat 96 = 96 := by decide
  have h128 : Nat.min u64MaxNat 128 = 128 := by decide
  have h256 : Nat.min u64MaxNat 256 = 256 := by decide
  have h65535 : Nat.min u64MaxNat 65535 = 65535 := by decide
  have h256M : 256 * 2 ^ 32 % (u64MaxNat + 1) = 256 * 2 ^ 32 := by decide
  have h1M48 : 1 * 2 ^ 48 % (u64MaxNat + 1) = 1 * 2 ^ 48 := by decide
  simp [irPlanQ4Bf16TcExpr, packQ4Bf16TcPlan, evalU64, evalBool, Env.bindU64,
    h0, h1, h96, h128, h256, h65535, hu.1, hu.2]
  by_cases hm : m = 0
  · simp [hm]
  by_cases hn : n = 0
  · simp [hm, hn]
  by_cases hmod : n % 128 ≠ 0
  · simp [hm, hn, hmod]
  have hmod : n % 128 = 0 := by omega
  by_cases hgx0 : n / 128 = 0
  · have hlt128 : n < 128 := by omega
    have hge128 : ¬(128 ≤ n) := by omega
    simp [hm, hn, hmod, hgx0, hlt128, hge128]
  have hge128 : 128 ≤ n := by omega
  have hlt128 : ¬(n < 128) := by omega
  by_cases hgxG : n / 128 > 65535
  · have hgxMax : ¬(n / 128 ≤ 65535) := by omega
    simp [hm, hn, hmod, hge128, hlt128, hgxMax, hgxG]
  have hgxMax : n / 128 ≤ 65535 := by omega
  by_cases hgy0 : ceilDivTotal m 128 = 0
  · simp [hm, hn, hmod, hge128, hlt128, hgxMax, hgy0]
  by_cases hgyG : ceilDivTotal m 128 > 65535
  · have hgyMax : ¬(ceilDivTotal m 128 ≤ 65535) := by omega
    simp [hm, hn, hmod, hge128, hlt128, hgxMax, hgy0, hgyMax, hgyG]
  have hgyMax : ceilDivTotal m 128 ≤ 65535 := by omega
  have hgyM : ceilDivTotal m 128 * 2 ^ 16 % (u64MaxNat + 1) = ceilDivTotal m 128 * 2 ^ 16 :=
    Nat.mod_eq_of_lt (by unfold u64MaxNat; omega)
  have hmp : 0 < m := by omega
  have hnp : 0 < n := by omega
  have hgyp : 0 < ceilDivTotal m 128 := by omega
  have hgxF : ¬(n / 128 > 65535) := by omega
  have hgyF : ¬(ceilDivTotal m 128 > 65535) := by omega
  simp [hm, hn, hmod, hge128, hlt128, hgxMax, hgy0, hgyMax, hmp, hnp, hgyp, hgxF, hgyF, hgyM, h256M, h1M48]

private theorem ir_plan_q4_bf16_tc_exact_lo (m n minTiles128x128 : Nat)
    (hnot : ¬(96 ≤ m ∧ minTiles128x128 ≤ satMul64 (n / 128) (ceilDivTotal m 128))) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "m" then m
          else if s == "n" then n
          else if s == "min_tiles_128x128" then minTiles128x128
          else 0
        boolVal := fun _ => false }
    evalU64 env irPlanQ4Bf16TcExpr = packQ4Bf16TcPlan m n minTiles128x128 := by
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have h2 : Nat.min u64MaxNat 2 = 2 := by decide
  have h64 : Nat.min u64MaxNat 64 = 64 := by decide
  have h96 : Nat.min u64MaxNat 96 = 96 := by decide
  have h128 : Nat.min u64MaxNat 128 = 128 := by decide
  have h65535 : Nat.min u64MaxNat 65535 = 65535 := by decide
  have h128M : 128 * 2 ^ 32 % (u64MaxNat + 1) = 128 * 2 ^ 32 := by decide
  have h2M48 : 2 * 2 ^ 48 % (u64MaxNat + 1) = 2 * 2 ^ 48 := by decide
  simp [irPlanQ4Bf16TcExpr, packQ4Bf16TcPlan, evalU64, evalBool, Env.bindU64,
    h0, h2, h64, h96, h128, h65535, hnot]
  by_cases hm : m = 0
  · simp [hm]
  by_cases hn : n = 0
  · simp [hm, hn]
  by_cases hmod : n % 128 ≠ 0
  · simp [hm, hn, hmod]
  have hmod : n % 128 = 0 := by omega
  by_cases hgx0 : n / 128 = 0
  · have hlt128 : n < 128 := by omega
    have hge128 : ¬(128 ≤ n) := by omega
    simp [hm, hn, hmod, hgx0, hlt128, hge128]
  have hge128 : 128 ≤ n := by omega
  have hlt128 : ¬(n < 128) := by omega
  by_cases hgxG : n / 128 > 65535
  · have hgxMax : ¬(n / 128 ≤ 65535) := by omega
    simp [hm, hn, hmod, hge128, hlt128, hgxMax, hgxG]
  have hgxMax : n / 128 ≤ 65535 := by omega
  by_cases hgy0 : ceilDivTotal m 64 = 0
  · simp [hm, hn, hmod, hge128, hlt128, hgxMax, hgy0]
  by_cases hgyG : ceilDivTotal m 64 > 65535
  · have hgyMax : ¬(ceilDivTotal m 64 ≤ 65535) := by omega
    simp [hm, hn, hmod, hge128, hlt128, hgxMax, hgy0, hgyMax, hgyG]
  have hgyMax : ceilDivTotal m 64 ≤ 65535 := by omega
  have hgyM : ceilDivTotal m 64 * 2 ^ 16 % (u64MaxNat + 1) = ceilDivTotal m 64 * 2 ^ 16 :=
    Nat.mod_eq_of_lt (by unfold u64MaxNat; omega)
  have hmp : 0 < m := by omega
  have hnp : 0 < n := by omega
  have hgyp : 0 < ceilDivTotal m 64 := by omega
  have hgxF : ¬(n / 128 > 65535) := by omega
  have hgyF : ¬(ceilDivTotal m 64 > 65535) := by omega
  simp [hm, hn, hmod, hge128, hlt128, hgxMax, hgy0, hgyMax, hmp, hnp, hgyp, hgxF, hgyF, hgyM, h128M, h2M48]

/-- 6 (#935): Universal exactness for `plan_q4_bf16_tc_packed_ir`. -/
theorem ir_plan_q4_bf16_tc_exact (m n minTiles128x128 : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "m" then m
          else if s == "n" then n
          else if s == "min_tiles_128x128" then minTiles128x128
          else 0
        boolVal := fun _ => false }
    evalU64 env irPlanQ4Bf16TcExpr = packQ4Bf16TcPlan m n minTiles128x128 := by
  by_cases hu : 96 ≤ m ∧ minTiles128x128 ≤ satMul64 (n / 128) (ceilDivTotal m 128)
  · exact ir_plan_q4_bf16_tc_exact_hi m n minTiles128x128 hu
  · exact ir_plan_q4_bf16_tc_exact_lo m n minTiles128x128 hu

/-- 8 (#935): Universal exactness for `plan_q4_qsa_flash_attn_packed_ir`. -/
theorem ir_plan_q4_qsa_flash_attn_exact (bTokens : Nat) :
    let env : Env :=
      { u64Val := fun s => if s == "b_tokens" then bTokens else 0
        boolVal := fun _ => false }
    evalU64 env irPlanQ4QsaFlashAttnExpr = packQ4QsaFlashAttnPlan bTokens := by
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have h2 : Nat.min u64MaxNat 2 = 2 := by decide
  have h4 : Nat.min u64MaxNat 4 = 4 := by decide
  have h256 : Nat.min u64MaxNat 256 = 256 := by decide
  have h65535 : Nat.min u64MaxNat 65535 = 65535 := by decide
  have h256M : 256 * 2 ^ 32 % (u64MaxNat + 1) = 256 * 2 ^ 32 := by decide
  simp [irPlanQ4QsaFlashAttnExpr, packQ4QsaFlashAttnPlan, evalU64, evalBool, Env.bindU64,
    h0, h2, h4, h256, h65535, h256M]
  by_cases hb : bTokens = 0
  · simp [hb]
  · by_cases hgy : ceilDivTotal bTokens 4 ≤ 65535
    · have hgyM : ceilDivTotal bTokens 4 * 2 ^ 16 % (u64MaxNat + 1) = ceilDivTotal bTokens 4 * 2 ^ 16 :=
        Nat.mod_eq_of_lt (by unfold u64MaxNat; omega)
      have hbp : 0 < bTokens := by omega
      have hgyF : ¬(ceilDivTotal bTokens 4 > 65535) := by omega
      simp [hb, hgy, hbp, hgyF, hgyM]
    · have hgyG : ceilDivTotal bTokens 4 > 65535 := by omega
      simp [hb, hgy, hgyG]

/-- 9 (#935): Universal exactness for `cert_head_mixed_chunk_dispatch_924_ir`. -/
theorem ir_cert_head_mixed_chunk_dispatch_924_exact (rowMask subRows : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "row_mask" then rowMask
          else if s == "sub_rows" then subRows
          else 0
        boolVal := fun _ => false }
    evalU64 env irCertHeadMixedChunkDispatch924Expr =
      certHeadMixedChunkDispatch924Nat rowMask subRows := by
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have h1 : Nat.min u64MaxNat 1 = 1 := by decide
  have h2 : Nat.min u64MaxNat 2 = 2 := by decide
  have h3 : Nat.min u64MaxNat 3 = 3 := by decide
  have h64 : Nat.min u64MaxNat 64 = 64 := by decide
  have hMax : Nat.min u64MaxNat u64MaxNat = u64MaxNat := Nat.min_self _
  simp [irCertHeadMixedChunkDispatch924Expr, certHeadMixedChunkDispatch924Nat,
    certHeadChunkFullMask924Nat, evalU64, evalBool, Env.bindU64,
    h0, h1, h2, h3, h64, hMax]
  by_cases hs0 : subRows = 0
  · simp [hs0]
  · by_cases hs64 : 64 < subRows
    · simp [hs0, hs64]
    · by_cases hlt : subRows < 64
      · simp [hs0, hs64, hlt]
      · simp [hs0, hs64, hlt]

/-- 10 (#935): Universal exactness for `forbid_mask_row_active_924_ir`. -/
theorem ir_forbid_mask_row_active_924_exact (rowMask localRow subRows : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "row_mask" then rowMask
          else if s == "local_row" then localRow
          else if s == "sub_rows" then subRows
          else 0
        boolVal := fun _ => false }
    evalBool env irForbidMaskRowActive924Expr =
      forbidMaskRowActive924Nat rowMask localRow subRows := by
  have h1 : Nat.min u64MaxNat 1 = 1 := by decide
  have h64 : Nat.min u64MaxNat 64 = 64 := by decide
  simp [irForbidMaskRowActive924Expr, forbidMaskRowActive924Nat, evalBool, evalU64, h1, h64]

/-- 11 (#935): Universal exactness for `adaptive_suffix_burst_k_928_ir`. -/
theorem ir_adaptive_suffix_burst_k_928_exact
    (matchLen minMatch maxBurstK cSlots maxC : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "match_len" then matchLen
          else if s == "min_match" then minMatch
          else if s == "max_burst_k" then maxBurstK
          else if s == "c_slots" then cSlots
          else if s == "max_c" then maxC
          else 0
        boolVal := fun _ => false }
    evalU64 env irAdaptiveSuffixBurstK928Expr =
      adaptiveSuffixBurstK928Nat matchLen minMatch maxBurstK cSlots maxC := by
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have h7 : Nat.min u64MaxNat 7 = 7 := by decide
  have h8 : Nat.min u64MaxNat 8 = 8 := by decide
  have h12 : Nat.min u64MaxNat 12 = 12 := by decide
  have h15 : Nat.min u64MaxNat 15 = 15 := by decide
  have h16 : Nat.min u64MaxNat 16 = 16 := by decide
  simp [irAdaptiveSuffixBurstK928Expr, adaptiveSuffixBurstK928Nat, evalU64, evalBool,
    h0, h7, h8, h12, h15, h16]

/-- Universal exactness for `plan_q4_bf16_dense_qsa_931_packed_ir` (`#931`, `#935`). -/
theorem ir_plan_q4_bf16_dense_qsa_931_exact (kvMode selPtr startPos bTokens smMaj : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "kv_mode" then kvMode
          else if s == "sel_ptr" then selPtr
          else if s == "start_pos" then startPos
          else if s == "b_tokens" then bTokens
          else if s == "sm_maj" then smMaj
          else 0
        boolVal := fun _ => false }
    evalU64 env irPlanQ4Bf16DenseQsa931Expr =
      packQ4Bf16DenseQsa931Plan kvMode selPtr startPos bTokens smMaj := by
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have h1 : Nat.min u64MaxNat 1 = 1 := by decide
  have h2 : Nat.min u64MaxNat 2 = 2 := by decide
  have h4 : Nat.min u64MaxNat 4 = 4 := by decide
  have h12 : Nat.min u64MaxNat 12 = 12 := by decide
  have h256 : Nat.min u64MaxNat 256 = 256 := by decide
  have h2048 : Nat.min u64MaxNat 2048 = 2048 := by decide
  have h256M : 256 * 2 ^ 16 % (u64MaxNat + 1) = 256 * 2 ^ 16 := by decide
  have h1M32 : 1 * 2 ^ 32 % (u64MaxNat + 1) = 1 * 2 ^ 32 := by decide
  simp [irPlanQ4Bf16DenseQsa931Expr, packQ4Bf16DenseQsa931Plan, evalU64, evalBool, Env.bindU64,
    h0, h1, h2, h4, h12, h256, h2048, h256M, h1M32, and_assoc]

/-- Universal exactness for `plan_df2_wide_gemm_929_packed_ir` (`#929`, `#935`). -/
theorem ir_plan_df2_wide_gemm_929_exact (rows cols c slices minWideC : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "rows" then rows
          else if s == "cols" then cols
          else if s == "c" then c
          else if s == "slices" then slices
          else if s == "min_wide_c" then minWideC
          else 0
        boolVal := fun _ => false }
    evalU64 env irPlanDf2WideGemm929Expr =
      packDf2WideGemm929Plan rows cols c slices minWideC := by
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have h1 : Nat.min u64MaxNat 1 = 1 := by decide
  have h2 : Nat.min u64MaxNat 2 = 2 := by decide
  have h4 : Nat.min u64MaxNat 4 = 4 := by decide
  have h8 : Nat.min u64MaxNat 8 = 8 := by decide
  have h64 : Nat.min u64MaxNat 64 = 64 := by decide
  have h128 : Nat.min u64MaxNat 128 = 128 := by decide
  have h256 : Nat.min u64MaxNat 256 = 256 := by decide
  have h65535 : Nat.min u64MaxNat 65535 = 65535 := by decide
  simp [irPlanDf2WideGemm929Expr, packDf2WideGemm929Plan, evalU64, evalBool, Env.bindU64,
    h0, h1, h2, h4, h8, h64, h128, h256, h65535]
  by_cases hw : minWideC ≤ c
  · have h256M : 256 * 2 ^ 32 % (u64MaxNat + 1) = 256 * 2 ^ 32 := by decide
    have h2M48 : 2 * 2 ^ 48 % (u64MaxNat + 1) = 2 * 2 ^ 48 := by decide
    by_cases hc64 : c ≤ 64
    · have hgyM : ceilDivTotal c 8 * 2 ^ 16 % (u64MaxNat + 1) = ceilDivTotal c 8 * 2 ^ 16 := by
        have hlt : ceilDivTotal c 8 * 2 ^ 16 < u64MaxNat + 1 := by
          simp [ceilDivTotal, u64MaxNat]; omega
        exact Nat.mod_eq_of_lt hlt
      by_cases hs0 : slices = 0
      · simp [hs0]
      · simp [hw, hc64, hs0, hgyM, h256M, h2M48, and_assoc]
    · simp [hc64]
  · have h128M : 128 * 2 ^ 32 % (u64MaxNat + 1) = 128 * 2 ^ 32 := by decide
    have h1M48 : 1 * 2 ^ 48 % (u64MaxNat + 1) = 1 * 2 ^ 48 := by decide
    by_cases hc64 : c ≤ 64
    · have hgyM : ceilDivTotal c 4 * 2 ^ 16 % (u64MaxNat + 1) = ceilDivTotal c 4 * 2 ^ 16 := by
        have hlt : ceilDivTotal c 4 * 2 ^ 16 < u64MaxNat + 1 := by
          simp [ceilDivTotal, u64MaxNat]; omega
        exact Nat.mod_eq_of_lt hlt
      by_cases hs0 : slices = 0
      · simp [hs0]
      · simp [hw, hc64, hs0, hgyM, h128M, h1M48, and_assoc]
    · simp [hc64]

/-- Universal Layer 1 == Layer 2 exactness for `plan_q4_gdn_wy_scan_v310_packed_ir` (`v3.1.0`). -/
theorem ir_plan_q4_gdn_wy_scan_v310_exact (smCount : Nat) :
    let env : Env :=
      { u64Val := fun s => if s == "sm_count" then smCount else 0
        boolVal := fun _ => false }
    evalU64 env irPlanQ4GdnWyScanV310Expr = packQ4GdnWyScanV310Plan smCount := by
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have h1 : Nat.min u64MaxNat 1 = 1 := by decide
  have h64 : Nat.min u64MaxNat 64 = 64 := by decide
  have h96 : Nat.min u64MaxNat 96 = 96 := by decide
  have h128 : Nat.min u64MaxNat 128 = 128 := by decide
  have h192 : Nat.min u64MaxNat 192 = 192 := by decide
  have h65535 : Nat.min u64MaxNat 65535 = 65535 := by decide
  have h128M16 : 128 * 2 ^ 16 % (u64MaxNat + 1) = 128 * 2 ^ 16 := by decide
  have h192M16 : 192 * 2 ^ 16 % (u64MaxNat + 1) = 192 * 2 ^ 16 := by decide
  have h1M32 : 1 * 2 ^ 32 % (u64MaxNat + 1) = 1 * 2 ^ 32 := by decide
  simp [irPlanQ4GdnWyScanV310Expr, packQ4GdnWyScanV310Plan, gdnWyScanWaves96, gdnWyScanWaves128,
    evalU64, evalBool, Env.bindU64, h0, h1, h64, h96, h128, h192, h65535,
    h128M16, h192M16, h1M32]
  by_cases hPos : 0 < smCount
  · by_cases hLe : smCount ≤ 65535
    · have hNe0 : smCount ≠ 0 := by omega
      have hW96Le : ceilDivTotal 96 smCount ≤ 96 := by
        simp [ceilDivTotal, hNe0]
        exact Nat.div_le_of_le_mul (by omega)
      have hW128Le : ceilDivTotal 64 smCount ≤ 64 := by
        simp [ceilDivTotal, hNe0]
        exact Nat.div_le_of_le_mul (by omega)
      have hw96M : ceilDivTotal 96 smCount * 2 ^ 40 % (u64MaxNat + 1) =
          ceilDivTotal 96 smCount * 2 ^ 40 := by
        have hlt : ceilDivTotal 96 smCount * 2 ^ 40 < u64MaxNat + 1 := by
          simp [u64MaxNat]; omega
        exact Nat.mod_eq_of_lt hlt
      have hw128M : ceilDivTotal 64 smCount * 2 ^ 40 % (u64MaxNat + 1) =
          ceilDivTotal 64 smCount * 2 ^ 40 := by
        have hlt : ceilDivTotal 64 smCount * 2 ^ 40 < u64MaxNat + 1 := by
          simp [u64MaxNat]; omega
        exact Nat.mod_eq_of_lt hlt
      simp [hPos, hLe, hw96M, hw128M]
    · simp [hPos, hLe]
  · simp [hPos]

end LeanSonic.Proofs.V3Foundation
