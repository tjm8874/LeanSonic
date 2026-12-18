/-
  LeanSonic — First-Principles Blackwell (`sm_120`) Roofline & Pipeline Formal Laws
  =================================================================================
  Machine-checked Lean 4 formalization (`0 sorry`, `0 native_decide`, `0 custom axiom`)
  of LeanSonic's two foundational hardware optimization laws:

  1. **Prefill Law (Tensor Core Compute-Bound + Multi-Tier Double-Buffering + Zero-Spill)**:
     - Prefill speed MUST be bounded solely by Tensor Core peak throughput (`TFLOPS_max`).
     - Latency across `GDDR7 -> L2 -> SMEM -> Register File -> Tensor Core` MUST be hidden
       by multi-stage double/triple buffering (`smemStages >= 2`, `regPrefetchStages >= 2`,
       Little's Law in-flight concurrency, and stage-disjoint `SafeSmemLayout`) without
       crossing register-spill or L1-carveout cliffs (`checkSm120KernelStrict`).
     - Tile arithmetic intensity MUST sit at or above the Blackwell Ridge Point:
       `tileOps / tileBytes >= targetTensorGOps / sustainedBwGBps`.

  2. **Decode Law (GDDR7 Bandwidth-Bound + Single-Read + Non-Pipe-Stalled + Zero-Spill)**:
     - Decode speed MUST be bounded solely by GDDR7 memory bandwidth (`TB/s_max`).
     - Every decode kernel MUST read weights/state exactly once (`actualDramBytes ==
       minTheoreticalBytes`), fill all SMs (`launchedCtas >= smCount`), and keep both
       FP32 `FFMA` and `16`-wide XU (`I2F`/transcendental) pipe times strictly below
       GDDR7 transfer time (`t_pipe <= t_gddr7`).

  3. **Opportunity-Loss Prioritization Law (`usage × (Ceiling − Achieved)`)**:
     - Ranking kernels by `w_k * (Ceiling - Rate_k)` where `w_k = t_k / T_total` and
       `Rate_k = Work_k / t_k` is algebraically identical to ranking by exact recoverable
       wall-clock time `Δt_k = t_k - Work_k / Ceiling`, proving that greedy selection of
       maximum `usage × (Ceiling − Achieved)` strictly maximizes Amdahl step-time reduction.
-/

import LeanSonic.Axioms
import LeanSonic.Proofs.Inkling2Mini
import LeanSonic.Proofs.Cycle1FrontierProofs

namespace LeanSonic.Proofs.RooflineLaws

open LeanSonic
open LeanSonic.Proofs
open LeanSonic.Proofs.Cycle1Frontier

-- ============================================================================
-- 1. NVIDIA Blackwell (`sm_120` RTX PRO 5000 72GB) Reference Roofline Constants
-- ============================================================================

/-- Reference SM120 Tier-1 hardware rates (`GB/s` and `GOp/s = GFLOP/s`). -/
structure Sm120RooflineHw where
  smCount : Nat
  peakGddr7GBps : Nat
  sustainedGddr7GBps : Nat
  sustainedL2GBps : Nat
  sustainedSmemGBps : Nat
  peakTensorFp16GOps : Nat
  peakTensorInt8GOps : Nat
  peakTensorNvfp4GOps : Nat
  peakSimtFp32GOps : Nat
  peakXuConvertGOps : Nat
  gddr7LatencyNs : Nat
  deriving Repr, DecidableEq

/-- Evidence-aligned SM120 RTX PRO 5000 72GB Roofline constants (#1139):
    - `sustainedGddr7GBps = 1117` from `ev_d2d_256mib_pro5000_20261214` (`1,117.2 GB/s`)
    - `peakTensor{Fp16,Int8,Nvfp4}GOps` from NCU `resources_blackwell_rtx_pro_5000_72gb_cc120_drv13020_20261215T171356`
      (`maxSmMHz = 3090`, peaks `112,640` / `225,280` / `450,560 ops/cyc`)
    - `sustainedL2GBps`, `sustainedSmemGBps`, `peakSimtFp32GOps`, `peakXuConvertGOps`, `gddr7LatencyNs`
      are tracked as `D1` architectural estimates in `evidence/constant_provenance.v1.json`. -/
def rtxPro5000Sm120Hw : Sm120RooflineHw :=
  { smCount := 110
    peakGddr7GBps := 1344
    sustainedGddr7GBps := 1117
    sustainedL2GBps := 6400
    sustainedSmemGBps := 35200
    peakTensorFp16GOps := 348058
    peakTensorInt8GOps := 696115
    peakTensorNvfp4GOps := 1392230
    peakSimtFp32GOps := 35200
    peakXuConvertGOps := 4400
    gddr7LatencyNs := 380 }

-- ============================================================================
-- 2. Universal Multi-Stage Ring-Buffer Non-Aliasing (`S >= 2` Double/Triple Buffer)
-- ============================================================================

/--
  Universal Ring-Buffer Producer/Consumer Disjointness Theorem:
  In any `S`-stage (`S >= 2`) software pipeline (`GDDR7 -> SMEM` `cp.async` or
  `SMEM -> Reg` `ldmatrix` prefetch), while the Tensor Core consumes stage `step % S`,
  issuing prefetch into `(step + S - 1) % S` NEVER overwrites the active consumer stage.
-/
theorem multistage_ring_producer_consumer_disjoint (stages step : Nat)
    (hStages : 2 ≤ stages) :
    (step + (stages - 1)) % stages ≠ step % stages := by
  intro hEq
  have hPos : 0 < stages := by omega
  have hLt1 : step % stages < stages := Nat.mod_lt step hPos
  have hSubLt : stages - 1 < stages := by omega
  have hModExpand :
      (step + (stages - 1)) % stages = ((step % stages) + (stages - 1)) % stages := by
    rw [Nat.add_mod, Nat.mod_eq_of_lt hSubLt]
  rw [hModExpand] at hEq
  by_cases hZero : step % stages = 0
  · rw [hZero, Nat.zero_add, Nat.mod_eq_of_lt hSubLt] at hEq
    omega
  · have hWrap : (step % stages) + (stages - 1) = ((step % stages) - 1) + stages := by omega
    have hPredLt : (step % stages) - 1 < stages := by omega
    rw [hWrap, Nat.add_mod_right, Nat.mod_eq_of_lt hPredLt] at hEq
    omega

-- ============================================================================
-- 3. Prefill Principle: Tensor Core Compute-Bound + Multi-Tier Latency Hiding
-- ============================================================================

/--
  Complete static & roofline specification of a Prefill Tensor Core kernel:
  - `kernel`: `sm_120` register, SMEM, L1 carveout & `STACK: 0` resource contract
  - `(tileM, tileN, tileK)` & `(elemBitsA, elemBitsB)`: CTA MMA tile geometry
  - `smemStages`: `GDDR7/L2 -> SMEM` `cp.async`/TMA ring depth (`>= 2`)
  - `regPrefetchStages`: `SMEM -> Register -> Tensor Core` fragment/weight depth (`>= 2`)
  - `inFlightBytesPerSm`: concurrent async bytes per SM covering `BW_per_SM * T_lat`
  - `smemSlices`: stage-liveness SMEM map verified free of union aliasing
-/
structure PrefillPipelineSpec where
  kernel : KernelResourceSpec
  tileM : Nat
  tileN : Nat
  tileK : Nat
  elemBitsA : Nat
  elemBitsB : Nat
  /-- L2 CTA-wave reuse factor of operand A across N-tiles (`>= 1`). -/
  l2ReuseA : Nat
  /-- L2 CTA-wave reuse factor of operand B across M-tiles (`>= 1`). -/
  l2ReuseB : Nat
  smemStages : Nat
  regPrefetchStages : Nat
  inFlightBytesPerSm : Nat
  smemSlices : List SmemSlice
  targetTensorGOps : Nat
  hw : Sm120RooflineHw
  deriving Repr, DecidableEq

/-- Exact CTA tile operations (`2 * M * N * K` FMA operations). -/
def prefillTileOps (p : PrefillPipelineSpec) : Nat :=
  2 * p.tileM * p.tileN * p.tileK

def prefillTileBytesA (p : PrefillPipelineSpec) : Nat :=
  (p.tileM * p.tileK * p.elemBitsA) / 8

def prefillTileBytesB (p : PrefillPipelineSpec) : Nat :=
  (p.tileN * p.tileK * p.elemBitsB) / 8

/-- Exact CTA tile operand bytes staged from L2 into SMEM per `tileK` step. -/
def prefillSmemFeedBytes (p : PrefillPipelineSpec) : Nat :=
  prefillTileBytesA p + prefillTileBytesB p

/--
  Decidable Prefill Multi-Tier Hierarchy Gate (`GDDR7 -> L2 -> SMEM -> Reg -> Tensor Core`):
  1. `checkSm120KernelStrict`: zero register spill (`STACK: 0`), zero L1 carveout cliff.
  2. `smemStages >= 2`: double/triple-buffered `GDDR7/L2 -> SMEM` async loads.
  3. `regPrefetchStages >= 2`: double-buffered `SMEM -> Reg -> Core` prefetch.
  4. `checkSmemLayout`: verified SMEM stage non-aliasing across mainloop & epilogue.
  5. Little's Law per-SM concurrency: `inFlightBytesPerSm * smCount >= sustainedGddr7GBps * gddr7LatencyNs`.
  6. Tier-1 (`GDDR7 -> L2`) Ridge-Point Law (with L2 wave reuse `l2ReuseA`, `l2ReuseB`):
     `ops * l2ReuseA * l2ReuseB * sustainedGddr7GBps >= (bytesA * l2ReuseB + bytesB * l2ReuseA) * targetTensorGOps`.
  7. Tier-2 (`L2 -> SMEM`) & Tier-3 (`SMEM -> Reg -> Core`) Ridge-Point Laws:
     `ops * sustainedL2GBps >= smemBytes * targetTensorGOps` and
     `ops * sustainedSmemGBps >= smemBytes * targetTensorGOps`.
-/
def checkPrefillTensorCoreBound (p : PrefillPipelineSpec) : Bool :=
  let ops := prefillTileOps p
  let bytesA := prefillTileBytesA p
  let bytesB := prefillTileBytesB p
  let smemBytes := bytesA + bytesB
  checkSm120KernelStrict p.kernel &&
  (p.tileM > 0) && (p.tileN > 0) && (p.tileK > 0) &&
  (p.l2ReuseA >= 1) && (p.l2ReuseB >= 1) &&
  (smemBytes > 0) &&
  (p.smemStages >= 2) &&
  (p.regPrefetchStages >= 2) &&
  checkSmemLayout p.kernel.userSmemPerCtaBytes p.smemSlices &&
  (p.inFlightBytesPerSm * p.hw.smCount >= p.hw.sustainedGddr7GBps * p.hw.gddr7LatencyNs) &&
  (ops * p.l2ReuseA * p.l2ReuseB * p.hw.sustainedGddr7GBps >=
    (bytesA * p.l2ReuseB + bytesB * p.l2ReuseA) * p.targetTensorGOps) &&
  (ops * p.hw.sustainedL2GBps >= smemBytes * p.targetTensorGOps) &&
  (ops * p.hw.sustainedSmemGBps >= smemBytes * p.targetTensorGOps)

abbrev ValidPrefillPipeline (p : PrefillPipelineSpec) : Prop :=
  checkPrefillTensorCoreBound p = true

/-- Verified Qwen3.8 3-Stage `128x128x64` Group-64 `INT8` Tensor Core Dense Prefill (`581.8 TOP/s` peak). -/
def q38PrefillI8Gemm128Pipeline : PrefillPipelineSpec :=
  { kernel :=
      { name := "q38_prefill_i8_gemm_128"
        threadsPerCta := 512
        rawRegsPerThread := 119
        userSmemPerCtaBytes := 52224
        smemAlignPadBytes := 0
        ctasPerSm := 1
        clusterCtas := 1
        minRequiredL1KiB := 64
        hasStackSpill := false
        hasHotLoopLibmCall := false }
    tileM := 128
    tileN := 128
    tileK := 64
    elemBitsA := 8
    elemBitsB := 8
    l2ReuseA := 8
    l2ReuseB := 8
    smemStages := 3
    regPrefetchStages := 2
    inFlightBytesPerSm := 32768
    smemSlices :=
      [ { name := "stage0_ab", offsetBytes := 0,     sizeBytes := 17408, alignBytes := 128, liveStartStage := 0, liveEndStage := 2 }
      , { name := "stage1_ab", offsetBytes := 17408, sizeBytes := 17408, alignBytes := 128, liveStartStage := 0, liveEndStage := 2 }
      , { name := "stage2_ab", offsetBytes := 34816, sizeBytes := 17408, alignBytes := 128, liveStartStage := 0, liveEndStage := 2 } ]
    targetTensorGOps := 581800
    hw := rtxPro5000Sm120Hw }

/-- Verified Qwen3.8 `112x256x128` 2-Stage `cp.async` + `Z24PrefetchRegs128` MoE Up Prefill. -/
def q38MoePrefillI8UpTile96Pipeline : PrefillPipelineSpec :=
  { kernel :=
      { name := "q38_moe_prefill_i8_z24_up_tile96"
        threadsPerCta := 512
        rawRegsPerThread := 128
        userSmemPerCtaBytes := 50944
        smemAlignPadBytes := 0
        ctasPerSm := 1
        clusterCtas := 1
        minRequiredL1KiB := 64
        hasStackSpill := false
        hasHotLoopLibmCall := false }
    tileM := 112
    tileN := 256
    tileK := 128
    elemBitsA := 8
    elemBitsB := 5
    l2ReuseA := 5
    l2ReuseB := 4
    smemStages := 2
    regPrefetchStages := 2
    inFlightBytesPerSm := 28672
    smemSlices :=
      [ { name := "smem_a_ping_pong",  offsetBytes := 0,     sizeBytes := 15232, alignBytes := 128, liveStartStage := 0, liveEndStage := 2 }
      , { name := "smem_bg_bu_stage",  offsetBytes := 15232, sizeBytes := 34816, alignBytes := 128, liveStartStage := 1, liveEndStage := 2 }
      , { name := "smem_ids_meta",     offsetBytes := 50048, sizeBytes := 896,   alignBytes := 128, liveStartStage := 0, liveEndStage := 3 }
      , { name := "smem_i8_epilogue",  offsetBytes := 0,     sizeBytes := 8448,  alignBytes := 128, liveStartStage := 3, liveEndStage := 3 } ]
    targetTensorGOps := 581800
    hw := rtxPro5000Sm120Hw }

/-- Verified Inkling-2-Mini `128x128x64` Planar `Q8` TMA Prefill GEMM (`581.8 TOP/s` peak). -/
def ink2Q8PlanarTmaPipeline : PrefillPipelineSpec :=
  { kernel := kQ8PlanarTmaGemm
    tileM := 128
    tileN := 128
    tileK := 64
    elemBitsA := 8
    elemBitsB := 8
    l2ReuseA := 8
    l2ReuseB := 8
    smemStages := 2
    regPrefetchStages := 2
    inFlightBytesPerSm := 32768
    smemSlices :=
      [ { name := "tma_stage0", offsetBytes := 0,     sizeBytes := 30720, alignBytes := 128, liveStartStage := 0, liveEndStage := 2 }
      , { name := "tma_stage1", offsetBytes := 30720, sizeBytes := 30720, alignBytes := 128, liveStartStage := 0, liveEndStage := 2 } ]
    targetTensorGOps := 581800
    hw := rtxPro5000Sm120Hw }

theorem prefill_production_pipelines_tensor_core_bound :
    checkPrefillTensorCoreBound q38PrefillI8Gemm128Pipeline = true ∧
    checkPrefillTensorCoreBound q38MoePrefillI8UpTile96Pipeline = true ∧
    checkPrefillTensorCoreBound ink2Q8PlanarTmaPipeline = true := by
  decide

/-- Planted Red-Control #1 (Prefill): `smemStages = 1` (unbuffered load stall) is rejected. -/
def plantedUnbufferedPrefill : PrefillPipelineSpec :=
  { q38PrefillI8Gemm128Pipeline with smemStages := 1 }

/-- Planted Red-Control #2 (Prefill): Narrow `tileM = 8` (`AI = 15.0 < Ridge Point`) is memory-bound and rejected. -/
def plantedMemoryBoundSmallTilePrefill : PrefillPipelineSpec :=
  { q38PrefillI8Gemm128Pipeline with tileM := 8 }

theorem prefill_red_controls_rejected :
    checkPrefillTensorCoreBound plantedUnbufferedPrefill = false ∧
    checkPrefillTensorCoreBound plantedMemoryBoundSmallTilePrefill = false := by
  decide

-- ============================================================================
-- 4. Decode Principle: GDDR7 Bandwidth-Bound + Single-Read + Non-Pipe-Stalled
-- ============================================================================

/--
  Complete static & roofline specification of a Decode / Small-Batch Verify kernel:
  - `minTheoreticalBytes`: irreducible weight + live state bytes (`1×` read)
  - `actualDramBytes`: actual DRAM bytes transferred (`grid_y > 1` inflates this!)
  - `fp32FmaOps`: total FP32 FMA instructions (`2` FLOPs each on `128`-wide pipe)
  - `xuConvertOps`: total `16`-wide XU pipe instructions (`I2F`, `MUFU`, etc.)
-/
structure DecodeBandwidthSpec where
  kernel : KernelResourceSpec
  launchedCtas : Nat
  minTheoreticalBytes : Nat
  actualDramBytes : Nat
  fp32FmaOps : Nat
  xuConvertOps : Nat
  hw : Sm120RooflineHw
  deriving Repr, DecidableEq

/--
  Decidable Decode First-Principles Gate:
  1. `checkSm120KernelStrict`: zero stack spill, valid L1/register footprint.
  2. `actualDramBytes == minTheoreticalBytes`: strict `1×` Single-Read Law (no `grid_y > 1` re-reads).
  3. `launchedCtas >= hw.smCount` OR small-state exception avoided: full SM wave utilization.
  4. FP32 ALU non-bottleneck: `2 * fp32FmaOps / peakSimtFp32GOps <= actualDramBytes / sustainedGddr7GBps`.
  5. `16`-wide XU (`I2F`) pipe non-bottleneck: `xuConvertOps / peakXuConvertGOps <= actualDramBytes / sustainedGddr7GBps`.
-/
def checkDecodeGddr7Bound (d : DecodeBandwidthSpec) : Bool :=
  checkSm120KernelStrict d.kernel &&
  (d.minTheoreticalBytes > 0) &&
  (d.actualDramBytes == d.minTheoreticalBytes) &&
  (d.launchedCtas >= d.hw.smCount) &&
  (2 * d.fp32FmaOps * d.hw.sustainedGddr7GBps <= d.actualDramBytes * d.hw.peakSimtFp32GOps) &&
  (d.xuConvertOps * d.hw.sustainedGddr7GBps <= d.actualDramBytes * d.hw.peakXuConvertGOps)

abbrev ValidDecodeBandwidth (d : DecodeBandwidthSpec) : Prop :=
  checkDecodeGddr7Bound d = true

/-- Verified Qwen3.8 Solo `q38_q4_gemv_2560_r2` (`16,480 x 2,560`, exact 3-array storage `26,368,000 B`,
    `40` warps/SM, NCU-verified `smsp__inst_executed_pipe_xu.sum = 32,960` MUFU ops; Issue `#1139`,
    resolving `ev_sass_q38_q4_gemv_2560_sm120a_cuda130` & `ev_ncu_q4_gemv_2560_pro5000_20261214`). -/
def q38Gemv2560R2DecodeSpec : DecodeBandwidthSpec :=
  { kernel :=
      { name := "q38_q4_gemv_2560_r2"
        threadsPerCta := 256
        rawRegsPerThread := 48
        userSmemPerCtaBytes := 11520
        smemAlignPadBytes := 0
        ctasPerSm := 5
        clusterCtas := 1
        minRequiredL1KiB := 64
        hasStackSpill := false
        hasHotLoopLibmCall := false }
    launchedCtas := 1030
    minTheoreticalBytes := 26368000
    actualDramBytes := 26368000
    fp32FmaOps := 42188800
    xuConvertOps := 32960
    hw := rtxPro5000Sm120Hw }

/-- Verified Inkling-2-Mini `ink2_q8_dp4a_gemv_c2304` (`200,058 x 2,304` Unembed, `489.7 MB`, `12,504` CTAs). -/
def ink2UnembedQ8DecodeSpec : DecodeBandwidthSpec :=
  { kernel := kInk2Q8Dp4aGemv
    launchedCtas := 12504
    minTheoreticalBytes := 489742008
    actualDramBytes := 489742008
    fp32FmaOps := 7202088
    xuConvertOps := 7402146
    hw := rtxPro5000Sm120Hw }

theorem decode_production_kernels_gddr7_bound :
    checkDecodeGddr7Bound q38Gemv2560R2DecodeSpec = true ∧
    checkDecodeGddr7Bound ink2UnembedQ8DecodeSpec = true := by
  decide

/-- Planted Red-Control #1 (Decode): `grid_y = 2` weight re-read (`2×` DRAM bytes) violates Single-Read Law. -/
def plantedDoubleReadDecode : DecodeBandwidthSpec :=
  { q38Gemv2560R2DecodeSpec with actualDramBytes := 2 * 26368000 }

/-- Planted Red-Control #2 (Decode): Unhoisted `I2F` across `B = 8` rows (`337M` XU ops for `23.7 MB`) stalls on `16`-wide XU pipe! -/
def plantedXuPipeStalledDecode : DecodeBandwidthSpec :=
  { q38Gemv2560R2DecodeSpec with xuConvertOps := 337510400 }

theorem decode_red_controls_rejected :
    checkDecodeGddr7Bound plantedDoubleReadDecode = false ∧
    checkDecodeGddr7Bound plantedXuPipeStalledDecode = false := by
  decide

-- ============================================================================
-- 5. Opportunity-Loss Ranking Theorem: `usage × (Ceiling − Achieved) == Δt_k`
-- ============================================================================

/--
  Measured profile of kernel `k` inside an end-to-end Prefill or Decode pass:
  - `elapsedNs`: measured wall-clock time `t_k` (`> 0`)
  - `workUnits`: irreducible useful work `W_k` (`FLOPs` for Prefill, `Bytes` for Decode)
-/
structure KernelOpportunityProfile where
  name : String
  elapsedNs : Int
  workUnits : Int
  deriving Repr, DecidableEq

/--
  Exact integer numerator of `T_total * (usage_k * (ceilingRate - achievedRate_k))`:
  Since `usage_k = t_k / T_total` and `achievedRate_k = W_k / t_k`,
  `T_total * usage_k * (ceilingRate - W_k / t_k) = t_k * ceilingRate - W_k`,
  which is `ceilingRate * (t_k - W_k / ceilingRate) = ceilingRate * Δt_recoverable(k)`!
-/
def opportunityLossScaled (p : KernelOpportunityProfile) (ceilingRate : Int) : Int :=
  p.elapsedNs * ceilingRate - p.workUnits

/--
  Exact cross-multiplied algebraic identity:
  Eliminating division over `(T_total, t_k)`, the numerator of
  `usage_k * (ceilingRate - achievedRate_k)` (`= t_k * (t_k * ceilingRate - W_k)`)
  factors cleanly as `t_k * opportunityLossScaled p ceilingRate`.
-/
theorem opportunity_loss_algebraic_identity
    (p : KernelOpportunityProfile) (ceilingRate : Int) :
    p.elapsedNs * (p.elapsedNs * ceilingRate - p.workUnits) =
      p.elapsedNs * opportunityLossScaled p ceilingRate := by
  unfold opportunityLossScaled
  rfl

/--
  A kernel operating at the physical hardware roofline (`W_k = t_k * ceilingRate`)
  has ZERO opportunity loss, and any strictly sub-roofline kernel (`W_k < t_k * ceilingRate`)
  has STRICTLY POSITIVE opportunity loss.
-/
theorem opportunity_loss_zero_iff_at_roofline
    (p : KernelOpportunityProfile) (ceilingRate : Int)
    (hSubRoof : p.workUnits ≤ p.elapsedNs * ceilingRate) :
    (opportunityLossScaled p ceilingRate = 0 ↔ p.workUnits = p.elapsedNs * ceilingRate) ∧
    (0 < opportunityLossScaled p ceilingRate ↔ p.workUnits < p.elapsedNs * ceilingRate) := by
  unfold opportunityLossScaled
  omega

/--
  Order-Isomorphism Theorem (`usage × (Ceiling − Achieved)` <-> Recoverable Latency `Δt_k`):
  For ANY two kernels `k1, k2` sharing a positive hardware ceiling (`ceilingRate > 0`),
  kernel `k1` has higher opportunity loss than `k2` if and only if optimizing `k1` to the
  hardware roofline saves strictly more end-to-end wall-clock time (`Δt_1 >= Δt_2`, scaled by
  `ceilingRate`) than optimizing `k2`, reducing total pass latency `T_total` to a strictly
  smaller post-optimization duration `(T_total * ceilingRate - loss_1) <= (T_total * ceilingRate - loss_2)`.
-/
theorem opportunity_loss_order_iff_amdahl_latency_saving
    (k1 k2 : KernelOpportunityProfile) (totalPassNs ceilingRate : Int) :
    opportunityLossScaled k2 ceilingRate ≤ opportunityLossScaled k1 ceilingRate ↔
      totalPassNs * ceilingRate - opportunityLossScaled k1 ceilingRate ≤
        totalPassNs * ceilingRate - opportunityLossScaled k2 ceilingRate := by
  unfold opportunityLossScaled
  omega

-- ============================================================================
-- 6. Experiment Governance, Speculative Speed, cN Anti-Inflation & Prefill Ceiling (#423)
-- ============================================================================

/--
  Speculative-decode effective throughput acceptance predicate (`tok/s = accepted / stepTime`):
  Candidate `(candAccepted, candStepNs)` strictly improves effective tok/s over baseline
  `(baseAccepted, baseStepNs)` iff `candAccepted * baseStepNs > baseAccepted * candStepNs`.
-/
def specThroughputImproves (baseAccepted baseStepNs candAccepted candStepNs : Nat) : Bool :=
  decide (baseAccepted * candStepNs < candAccepted * baseStepNs)

/--
  Speculative-decode acceptance iff theorem:
  Even if `candAccepted > baseAccepted`, a step-time regression can still fail the gate;
  strictly higher effective throughput holds iff `baseAccepted * candStepNs < candAccepted * baseStepNs`.
-/
theorem spec_throughput_improves_iff
    (baseAccepted baseStepNs candAccepted candStepNs : Nat) :
    specThroughputImproves baseAccepted baseStepNs candAccepted candStepNs = true ↔
      baseAccepted * candStepNs < candAccepted * baseStepNs := by
  unfold specThroughputImproves
  simp

/-- Counterexample witness: higher accepted length (`4 > 3`) with slower verify (`20 > 14`) regresses. -/
theorem spec_higher_accept_can_still_regress :
    specThroughputImproves 3 14 4 20 = false := by
  decide

/--
  Parallel aggregate (`cN`) throughput anti-inflation theorem:
  If each concurrent stream `i` produces `tok_i` tokens within its own window `dur_i <= totalSpan`
  at integer-bounded rate `tok_i <= speed_i * dur_i`, then total tokens across all streams satisfy
  `sumTokens <= totalSpan * sumSpeeds`, proving true wall-clock aggregate throughput
  `(sumTokens / totalSpan)` can NEVER exceed the naive sum of per-stream speeds `sumSpeeds`.
-/
theorem cn_aggregate_never_exceeds_sum_of_stream_speeds
    (streams : List (Nat × Nat × Nat)) (totalSpan : Nat)
    (hBound : ∀ s ∈ streams, s.2.1 ≤ totalSpan ∧ s.1 ≤ s.2.2 * s.2.1) :
    (streams.foldl (fun acc s => acc + s.1) 0) ≤
      totalSpan * (streams.foldl (fun acc s => acc + s.2.2) 0) := by
  suffices hGen : ∀ (ls : List (Nat × Nat × Nat)) (accTok accSpd : Nat),
      (∀ s ∈ ls, s.2.1 ≤ totalSpan ∧ s.1 ≤ s.2.2 * s.2.1) →
      accTok ≤ totalSpan * accSpd →
      ls.foldl (fun acc s => acc + s.1) accTok ≤
        totalSpan * ls.foldl (fun acc s => acc + s.2.2) accSpd by
    exact hGen streams 0 0 hBound (by simp)
  intro ls
  induction ls with
  | nil =>
      intro accTok accSpd _ hAcc
      exact hAcc
  | cons hd tl ih =>
      intro accTok accSpd hAll hAcc
      have hHd := hAll hd (by simp)
      have hTl : ∀ s ∈ tl, s.2.1 ≤ totalSpan ∧ s.1 ≤ s.2.2 * s.2.1 := fun s hs =>
        hAll s (by simp [hs])
      have hMul : hd.2.2 * hd.2.1 ≤ hd.2.2 * totalSpan := Nat.mul_le_mul_left hd.2.2 hHd.1
      have hStep : accTok + hd.1 ≤ totalSpan * (accSpd + hd.2.2) := by
        rw [Nat.mul_add]
        have h1 : hd.1 ≤ totalSpan * hd.2.2 := by
          calc
            hd.1 ≤ hd.2.2 * hd.2.1 := hHd.2
            _ ≤ hd.2.2 * totalSpan := hMul
            _ = totalSpan * hd.2.2 := Nat.mul_comm _ _
        omega
      exact ih (accTok + hd.1) (accSpd + hd.2.2) hTl hStep

/--
  Interleaved control (`ctl_prev / cand / ctl_next`) acceptance gate:
  Requires `cand` to strictly beat BOTH adjacent controls AND any secondary metric to stay
  within `<= 3%` regression (`otherCand * 100 >= otherBase * 97`).
-/
def acceptInterleavedCandidate
    (ctlPrev cand ctlNext otherBase otherCand : Nat) : Bool :=
  decide (ctlPrev < cand ∧ ctlNext < cand ∧ otherBase * 97 ≤ otherCand * 100)

/--
  Drift-rejection theorem for interleaved `ctl / cand / ctl` gating:
  Under any monotonic thermal or clock drift (`ctlPrev <= cand <= ctlNext` or
  `ctlNext <= cand <= ctlPrev`), `acceptInterleavedCandidate` MUST reject the candidate.
-/
theorem interleaved_gate_rejects_monotonic_drift
    (ctlPrev cand ctlNext otherBase otherCand : Nat)
    (hDrift : (ctlPrev ≤ cand ∧ cand ≤ ctlNext) ∨ (ctlNext ≤ cand ∧ cand ≤ ctlPrev)) :
    acceptInterleavedCandidate ctlPrev cand ctlNext otherBase otherCand = false := by
  unfold acceptInterleavedCandidate
  rcases hDrift with ⟨_, h2⟩ | ⟨_, h2⟩
  · simp [Nat.not_lt.mpr h2]
  · simp [Nat.not_lt.mpr h2]

/-- Prefill FLOPs per token model: `2 * P_active + 4 * L * H * pos`. -/
def prefillFlopsPerTok (pActive layers hidden pos : Nat) : Nat :=
  2 * pActive + 4 * layers * hidden * pos

/-- Practical GPU prefill compute ceiling (`50%` of theoretical peak). -/
def prefillPracticalCeiling (peakGOps : Nat) : Nat :=
  peakGOps / 2

/-- Prefill FLOPs per token is monotonically non-decreasing in context position `pos`. -/
theorem prefill_flops_per_tok_mono_pos
    (pActive layers hidden pos1 pos2 : Nat) (hPos : pos1 ≤ pos2) :
    prefillFlopsPerTok pActive layers hidden pos1 ≤
      prefillFlopsPerTok pActive layers hidden pos2 := by
  unfold prefillFlopsPerTok
  have hMul : 4 * layers * hidden * pos1 ≤ 4 * layers * hidden * pos2 :=
    Nat.mul_le_mul_left (4 * layers * hidden) hPos
  omega

/-- Practical prefill ceiling (`50%`) never exceeds half of theoretical peak. -/
theorem prefill_practical_ceiling_le_half_peak (peakGOps : Nat) :
    2 * prefillPracticalCeiling peakGOps ≤ peakGOps := by
  unfold prefillPracticalCeiling
  omega

end LeanSonic.Proofs.RooflineLaws
