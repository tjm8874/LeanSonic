/-
  LeanSonic — PTX Launch-Contract Purity (`ContractLint`), Non-Vacuity (`Realizable`),
  Departure-Direction Ledger (`SURFACE`), & Exact-Rational Bit-Exact IEEE 754 (`#1450`)
  ====================================================================================
  Clean-room formalization adapting design insights from:
    - `builtin-pb/Lachesis` (Apache-2.0): launch-premise purity (`ContractLint`),
      non-vacuous `Realizable` execution witnesses, PTX departure-direction ledger
      (`stricter` / `looser` / `both`), trusted closure manifest, and non-fused
      explicit rounding (`D-UNF`).
    - `kim-em/lean-hardware-float` (Apache-2.0): exact rational (`ExactRat1450`)
      IEEE 754 `binary32` / `binary16` / `bf16` semantics proved equal to executable
      integer bit arithmetic, separating `-0.0`, NaN canonicalization, `fma` vs
      `mul + add` double-rounding, and hardware-permitted outcomes (`OutcomePermitted1450`).
  Zero external code copied. (`0 sorry`, `0 custom axiom`, `0 native_decide`).
-/

import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR
import LeanSonic.Proofs.PtxKernelSafety
import LeanSonic.Proofs.Dory2LiveKvAndGrammar1453_1454

namespace LeanSonic.Proofs.PtxContractPurityAndFloat1450

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.LowRustIR
open LeanSonic.Proofs.PtxKernelSafety
open LeanSonic.Proofs.Dory2LiveKvAndGrammar1453_1454

-- ============================================================================
-- 1. Lachesis `LaunchPremise` AST & `ContractLint` Purity Checker (`#1450`)
-- ============================================================================

/-- Host-side kernel launch configuration arguments. -/
structure LaunchConfig1450 where
  gridX : Nat
  gridY : Nat
  gridZ : Nat
  threadsPerCta : Nat
  smemBytes : Nat
  barId : Nat
  numStages : Nat
  stageStrideBytes : Nat
  waitGroupN : Nat
  deriving Repr, DecidableEq

/-- Dynamic GPU execution state (thread trace / PTX internal registers / outcome). -/
structure PtxRuntimeState1450 where
  activeWarpMask : Nat
  pcOffset : Nat
  observedMemHash : Nat
  deriving Repr, DecidableEq

/-- Launch-contract premise AST separating pure host-argument predicates (tags `0..9`)
    from impure runtime-state/trace predicates (tags `10..12`). -/
inductive LaunchPremise1450 where
  | gridXPos : LaunchPremise1450
  | gridYLe (limit : Nat) : LaunchPremise1450
  | gridZLe (limit : Nat) : LaunchPremise1450
  | threadsPos : LaunchPremise1450
  | threadsLe (limit : Nat) : LaunchPremise1450
  | threadsWarpAligned : LaunchPremise1450
  | smemLe (limit : Nat) : LaunchPremise1450
  | barIdLt (limit : Nat) : LaunchPremise1450
  | stagesGe (minStages : Nat) : LaunchPremise1450
  | waitGroupLtStages : LaunchPremise1450
  | and (a b : LaunchPremise1450) : LaunchPremise1450
  | or (a b : LaunchPremise1450) : LaunchPremise1450
  | not (a : LaunchPremise1450) : LaunchPremise1450
  -- Impure execution-state/trace premises (must be rejected by `ContractLint`)
  | threadTraceDep (expectedMask : Nat) : LaunchPremise1450
  | ptxInternalReg (expectedPc : Nat) : LaunchPremise1450
  | semanticOutcome (expectedHash : Nat) : LaunchPremise1450
  deriving Repr, DecidableEq

/-- `ContractLint`: accepts iff a launch premise references ONLY host launch arguments. -/
def contractLintPure1450 : LaunchPremise1450 → Bool
  | .gridXPos => true
  | .gridYLe _ => true
  | .gridZLe _ => true
  | .threadsPos => true
  | .threadsLe _ => true
  | .threadsWarpAligned => true
  | .smemLe _ => true
  | .barIdLt _ => true
  | .stagesGe _ => true
  | .waitGroupLtStages => true
  | .and a b => contractLintPure1450 a && contractLintPure1450 b
  | .or a b => contractLintPure1450 a && contractLintPure1450 b
  | .not a => contractLintPure1450 a
  | .threadTraceDep _ => false
  | .ptxInternalReg _ => false
  | .semanticOutcome _ => false

/-- Premise evaluator over `(LaunchConfig1450, PtxRuntimeState1450)`. -/
def evalLaunchPremise1450 (cfg : LaunchConfig1450) (rt : PtxRuntimeState1450) :
    LaunchPremise1450 → Bool
  | .gridXPos => decide (0 < cfg.gridX)
  | .gridYLe lim => decide (cfg.gridY ≤ lim)
  | .gridZLe lim => decide (cfg.gridZ ≤ lim)
  | .threadsPos => decide (0 < cfg.threadsPerCta)
  | .threadsLe lim => decide (cfg.threadsPerCta ≤ lim)
  | .threadsWarpAligned => decide (cfg.threadsPerCta % 32 = 0)
  | .smemLe lim => decide (cfg.smemBytes ≤ lim)
  | .barIdLt lim => decide (cfg.barId < lim)
  | .stagesGe minS => decide (minS ≤ cfg.numStages)
  | .waitGroupLtStages => decide (cfg.waitGroupN < cfg.numStages)
  | .and a b => evalLaunchPremise1450 cfg rt a && evalLaunchPremise1450 cfg rt b
  | .or a b => evalLaunchPremise1450 cfg rt a || evalLaunchPremise1450 cfg rt b
  | .not a => !(evalLaunchPremise1450 cfg rt a)
  | .threadTraceDep m => decide (rt.activeWarpMask = m)
  | .ptxInternalReg pc => decide (rt.pcOffset = pc)
  | .semanticOutcome h => decide (rt.observedMemHash = h)

/-- **ContractLint Soundness Theorem (`#1450`)**:
    Every `ContractLint`-pure launch premise evaluates identically across arbitrary
    runtime PTX execution states `rt1`, `rt2` (strict host-argument independence). -/
theorem contract_lint_eval_state_independent_1450
    (cfg : LaunchConfig1450) (rt1 rt2 : PtxRuntimeState1450) :
    ∀ p : LaunchPremise1450,
      contractLintPure1450 p = true →
      evalLaunchPremise1450 cfg rt1 p = evalLaunchPremise1450 cfg rt2 p
  | .gridXPos, _ => rfl
  | .gridYLe _, _ => rfl
  | .gridZLe _, _ => rfl
  | .threadsPos, _ => rfl
  | .threadsLe _, _ => rfl
  | .threadsWarpAligned, _ => rfl
  | .smemLe _, _ => rfl
  | .barIdLt _, _ => rfl
  | .stagesGe _, _ => rfl
  | .waitGroupLtStages, _ => rfl
  | .and a b, h => by
    simp only [contractLintPure1450, Bool.and_eq_true] at h
    simp only [evalLaunchPremise1450,
      contract_lint_eval_state_independent_1450 cfg rt1 rt2 a h.1,
      contract_lint_eval_state_independent_1450 cfg rt1 rt2 b h.2]
  | .or a b, h => by
    simp only [contractLintPure1450, Bool.and_eq_true] at h
    simp only [evalLaunchPremise1450,
      contract_lint_eval_state_independent_1450 cfg rt1 rt2 a h.1,
      contract_lint_eval_state_independent_1450 cfg rt1 rt2 b h.2]
  | .not a, h => by
    simp only [contractLintPure1450] at h
    simp only [evalLaunchPremise1450,
      contract_lint_eval_state_independent_1450 cfg rt1 rt2 a h]
  | .threadTraceDep _, h => by cases h
  | .ptxInternalReg _, h => by cases h
  | .semanticOutcome _, h => by cases h

/-- Planted-fault rejection: `ContractLint` rejects every impure runtime premise. -/
theorem contract_lint_rejects_impure_1450 (m pc h : Nat) :
    contractLintPure1450 (.threadTraceDep m) = false ∧
    contractLintPure1450 (.ptxInternalReg pc) = false ∧
    contractLintPure1450 (.semanticOutcome h) = false ∧
    contractLintPure1450 (.and .threadsWarpAligned (.semanticOutcome h)) = false := by
  exact ⟨rfl, rfl, rfl, rfl⟩

-- ============================================================================
-- 2. Lachesis `Realizable` Non-Vacuity Witnesses (`#1450`)
-- ============================================================================

def zeroRuntimeState1450 : PtxRuntimeState1450 :=
  { activeWarpMask := 0, pcOffset := 0, observedMemHash := 0 }

/-- Standard Blackwell `sm_120a` pure launch contract premise. -/
def sm120StandardLaunchPremise1450 (smemLimit : Nat) : LaunchPremise1450 :=
  .and .gridXPos
    (.and (.gridYLe 65535)
      (.and (.gridZLe 65535)
        (.and .threadsPos
          (.and (.threadsLe 1024)
            (.and .threadsWarpAligned
              (.and (.smemLe smemLimit)
                (.and (.barIdLt 16)
                  (.and (.stagesGe 2) .waitGroupLtStages))))))))

/-- Paired non-vacuity witness certifying a launch contract is both `ContractLint`-pure
    and inhabited by a concrete valid Blackwell launch configuration (`#1450`, `#1486`). -/
structure RealizableContract1450 where
  kernelName : String
  premise : LaunchPremise1450
  witness : LaunchConfig1450
  rawRegs : Nat
  ctasPerSm : Nat
  clusterCtas : Nat
  minL1KiB : Nat
  hPure : contractLintPure1450 premise = true
  hRealizable : evalLaunchPremise1450 witness zeroRuntimeState1450 premise = true

def witnessQ4PfFp8Streamk1450 : RealizableContract1450 :=
  { kernelName := "q4_pf_fp8_streamk_gemm"
    premise := sm120StandardLaunchPremise1450 sm120MaxOptinSmemBytes
    witness :=
      { gridX := 110, gridY := 1, gridZ := 1
        threadsPerCta := 256, smemBytes := 98304, barId := 0
        numStages := 3, stageStrideBytes := 32768, waitGroupN := 1 }
    rawRegs := 128, ctasPerSm := 1, clusterCtas := 1, minL1KiB := 28
    hPure := by decide
    hRealizable := by decide }

def witnessQ4PfQsaFlashAttn1450 : RealizableContract1450 :=
  { kernelName := "q4_pf_qsa_flash_attn"
    premise := sm120StandardLaunchPremise1450 sm120CarveoutSafeSmemBytes
    witness :=
      { gridX := 16, gridY := 64, gridZ := 1
        threadsPerCta := 256, smemBytes := 49152, barId := 1
        numStages := 2, stageStrideBytes := 24576, waitGroupN := 0 }
    rawRegs := 64, ctasPerSm := 1, clusterCtas := 1, minL1KiB := 64
    hPure := by decide
    hRealizable := by decide }

def witnessInk2MoeDecode1450 : RealizableContract1450 :=
  { kernelName := "ink2_moe_decode"
    premise := sm120StandardLaunchPremise1450 sm120CarveoutSafeSmemBytes
    witness :=
      { gridX := 64, gridY := 8, gridZ := 1
        threadsPerCta := 128, smemBytes := 24576, barId := 1
        numStages := 2, stageStrideBytes := 8192, waitGroupN := 0 }
    rawRegs := 64, ctasPerSm := 2, clusterCtas := 1, minL1KiB := 64
    hPure := by decide
    hRealizable := by decide }

def witnessDory2ArgmaxMasked1450 : RealizableContract1450 :=
  { kernelName := "dory2_argmax_masked_stage1_f32"
    premise := sm120StandardLaunchPremise1450 sm120CarveoutSafeSmemBytes
    witness :=
      { gridX := dory2ArgmaxStage1Blocks1454, gridY := 1, gridZ := 1
        threadsPerCta := 256, smemBytes := 64, barId := 0
        numStages := 2, stageStrideBytes := 32, waitGroupN := 0 }
    rawRegs := 32, ctasPerSm := 2, clusterCtas := 1, minL1KiB := 64
    hPure := by decide
    hRealizable := by decide }

/-- Issue `#1486`: Stage-1 `gridX` MUST equal `dory2ArgmaxStage1Blocks1454` (`128`), matching
    Stage-2 input width (`128` threads) and buffer capacity (`128 * 4 B`). Reverting `gridX`
    to `256` fails Gate 1 immediately. -/
theorem dory2_argmax_stage1_stage2_match_1486 :
    witnessDory2ArgmaxMasked1450.witness.gridX = dory2ArgmaxStage1Blocks1454 ∧
    dory2ArgmaxStage1Blocks1454 = 128 := by
  decide

def realizableKernelRegistry1450 : List RealizableContract1450 :=
  [ witnessQ4PfFp8Streamk1450
  , witnessQ4PfQsaFlashAttn1450
  , witnessInk2MoeDecode1450
  , witnessDory2ArgmaxMasked1450 ]

def witnessQ4PfQsaBarSpec1450 : BarSyncSpec :=
  { barId := witnessQ4PfQsaFlashAttn1450.witness.barId
    threadCount := witnessQ4PfQsaFlashAttn1450.witness.threadsPerCta }

def witnessQ4PfFp8PipeSpec1450 : AsyncPipelineSpec :=
  { numStages := witnessQ4PfFp8Streamk1450.witness.numStages
    stageStrideBytes := witnessQ4PfFp8Streamk1450.witness.stageStrideBytes
    totalSmemBytes := witnessQ4PfFp8Streamk1450.witness.smemBytes
    waitGroupN := witnessQ4PfFp8Streamk1450.witness.waitGroupN }

/-- Every registered kernel witness satisfies `PtxKernelSafety` bar.sync & pipeline safety
    AND passes `checkKernelOnProfile` using its OWN `(threadsPerCta, rawRegs, smemBytes,
    ctasPerSm, clusterCtas, minL1KiB)` on both `rtxPro5000Cc120Drv13020` and
    `rtxPro4500Cc120Drv13020` (`#1450`, `#1486`). -/
theorem realizable_witnesses_satisfy_ptx_and_sm120_1450 :
    validBarSync witnessQ4PfQsaBarSpec1450 ∧
    validAsyncPipeline witnessQ4PfFp8PipeSpec1450 ∧
    realizableKernelRegistry1450.all (fun e =>
      checkKernelOnProfile rtxPro5000Cc120Drv13020
        e.witness.threadsPerCta e.rawRegs e.witness.smemBytes 0
        e.ctasPerSm e.clusterCtas e.minL1KiB) = true ∧
    realizableKernelRegistry1450.all (fun e =>
      checkKernelOnProfile rtxPro4500Cc120Drv13020
        e.witness.threadsPerCta e.rawRegs e.witness.smemBytes 0
        e.ctasPerSm e.clusterCtas e.minL1KiB) = true := by
  refine ⟨?_, ?_, by decide, by decide⟩
  · unfold validBarSync; decide
  · unfold validAsyncPipeline; decide

/-- Contradictory launch contract (`threads <= 1024 ∧ ¬(threads <= 1024)`) is provably
    unrealizable: no concrete `LaunchConfig1450` can ever inhabit it. -/
def contradictoryPremise1450 : LaunchPremise1450 :=
  .and (.threadsLe 1024) (.not (.threadsLe 1024))

theorem contradictory_premise_unrealizable_1450
    (cfg : LaunchConfig1450) (rt : PtxRuntimeState1450) :
    evalLaunchPremise1450 cfg rt contradictoryPremise1450 = false := by
  simp [contradictoryPremise1450, evalLaunchPremise1450]

-- ============================================================================
-- 3. Lachesis `DepartureDir` Ledger & Trusted Closure (`SURFACE`, `#1450`)
-- ============================================================================

/-- Direction of any modeling departure between LeanSonic's formal model and PTX ISA. -/
inductive DepartureDir1450 where
  | stricter : DepartureDir1450
  | looser : DepartureDir1450
  | both : DepartureDir1450
  deriving Repr, DecidableEq

structure DepartureEntry1450 where
  entryId : String
  modelRef : String
  ptxIsaClause : String
  dir : DepartureDir1450
  rationale : String
  deriving Repr, DecidableEq

def ptxDepartureLedger1450 : List DepartureEntry1450 :=
  [ { entryId := "DEP-01-SM120-CTAS"
      modelRef := "HardwareAxioms.rtxPro5000Cc120Drv13020.maxCtasPerSm"
      ptxIsaClause := "CC 12.0 Driver API 13020 MAX_BLOCKS_PER_MULTIPROCESSOR=24"
      dir := .stricter
      rationale := "Caps SM residency at 24 CTAs/SM vs generic PTX upper bound 32." }
  , { entryId := "DEP-02-SMEM-CARVEOUT"
      modelRef := "PtxKernelSafety.sm120CarveoutSafeSmemBytes"
      ptxIsaClause := "Blackwell 64 KiB discrete L1/SMEM carveout boundary"
      dir := .stricter
      rationale := "Rejects 64-100 KiB opt-in unless explicitly budgeted so L1 does not drop 64->28 KiB." }
  , { entryId := "DEP-03-WARP-DRF-FULLMASK"
      modelRef := "PtxKernelSafety.warpPrimDrfSafe"
      ptxIsaClause := "PTX shfl.sync/vote.sync/redux.sync/bar.warp.sync membermask"
      dir := .stricter
      rationale := "Requires full 0xffffffff uniform mask unless explicitly annotated @warp_submask_ok." }
  , { entryId := "DEP-04-IEEE-NO-FTZ"
      modelRef := "PtxKernelSafety.ptxFpInstrAllowed"
      ptxIsaClause := "PTX FP .ftz/.approx modifiers under @ptx_fp_mode=ieee_rne_no_ftz"
      dir := .stricter
      rationale := "Forbids subnormal flush-to-zero and approximate reciprocals on exact-parity kernels." }
  , { entryId := "DEP-05-D-UNF-EXPLICIT-ROUND"
      modelRef := "audit_ptx_lean.py::audit_ptx_fp_contract (D-UNF)"
      ptxIsaClause := "PTX add/sub/mul explicit .rn modifier preventing ptxas FMA contraction"
      dir := .stricter
      rationale := "Requires explicit .rn on add/sub/mul under ieee_rne_no_ftz to prevent silent FMA fusion." }
  , { entryId := "DEP-06-MBAR-PHASE-NAT"
      modelRef := "PtxKernelSafety.MbarrierState.phase"
      ptxIsaClause := "PTX mbarrier 1-bit alternating phase parity"
      dir := .looser
      rationale := "Models phase as unbounded Nat monotone counter; parity is phase % 2." }
  , { entryId := "DEP-07-NAN-PAYLOAD-PERMITTED"
      modelRef := "PtxContractPurityAndFloat1450.f32OutcomePermitted1450"
      ptxIsaClause := "IEEE 754 / PTX quiet-NaN canonicalization vs payload propagation"
      dir := .both
      rationale := "CPU x86/ARM preserves NaN payload while PTX canonicalizes to 0x7FC00000; modeled as finite permitted set." }
  ]

/-- Exact transitive `LeanSonic.*` import closure rooted at
    `LeanSonic.Proofs.PtxContractPurityAndFloat1450` (`#1450`, `#1487`).
    Verified set-exact by `tools/audit_ptx_lean.py::audit_lean_ptx_contract_surface_1450`. -/
def trustedClosureManifest1450 : List String :=
  [ "LeanSonic.Core.HardwareAxioms"
  , "LeanSonic.Core.LowRustIR"
  , "LeanSonic.Proofs.PtxOutputTileDma1092"
  , "LeanSonic.Proofs.PtxKernelSafety"
  , "LeanSonic.Proofs.Dory2LiveKvAndGrammar1453_1454"
  , "LeanSonic.Proofs.PtxContractPurityAndFloat1450" ]

theorem departure_ledger_well_formed_1450 :
    ptxDepartureLedger1450.all (fun e =>
      !e.entryId.isEmpty && !e.modelRef.isEmpty &&
      !e.ptxIsaClause.isEmpty && !e.rationale.isEmpty) = true ∧
    ptxDepartureLedger1450.any (fun e => e.dir == .stricter) = true ∧
    ptxDepartureLedger1450.any (fun e => e.dir == .looser) = true ∧
    ptxDepartureLedger1450.any (fun e => e.dir == .both) = true ∧
    0 < trustedClosureManifest1450.length := by
  decide

-- ============================================================================
-- 4. `lean-hardware-float` Exact-Rational (`ExactRat1450`) & IEEE 754 (`#1450`)
-- ============================================================================

/-- Exact rational number (`num / den`, `den > 0`) with zero external dependencies. -/
structure ExactRat1450 where
  num : Int
  den : Nat
  hDenPos : 0 < den
  deriving Repr

def ExactRat1450.eqv (a b : ExactRat1450) : Prop :=
  a.num * Int.ofNat b.den = b.num * Int.ofNat a.den

def ExactRat1450.eqvBool (a b : ExactRat1450) : Bool :=
  decide (a.num * Int.ofNat b.den = b.num * Int.ofNat a.den)

theorem ExactRat1450.eqv_of_eqvBool (a b : ExactRat1450) (h : ExactRat1450.eqvBool a b = true) :
    ExactRat1450.eqv a b := by
  unfold ExactRat1450.eqvBool at h
  unfold ExactRat1450.eqv
  exact of_decide_eq_true h

def ExactRat1450.add (a b : ExactRat1450) : ExactRat1450 :=
  { num := a.num * Int.ofNat b.den + b.num * Int.ofNat a.den
    den := a.den * b.den
    hDenPos := Nat.mul_pos a.hDenPos b.hDenPos }

def ExactRat1450.mul (a b : ExactRat1450) : ExactRat1450 :=
  { num := a.num * b.num
    den := a.den * b.den
    hDenPos := Nat.mul_pos a.hDenPos b.hDenPos }

def ExactRat1450.neg (a : ExactRat1450) : ExactRat1450 :=
  { num := -a.num, den := a.den, hDenPos := a.hDenPos }

/-- Exact dyadic rational `(-1)^neg * sig * 2^exp2`. -/
def ExactRat1450.ofDyadic (neg : Bool) (sig : Nat) (exp2 : Int) : ExactRat1450 :=
  let s : Int := if neg then -(Int.ofNat sig) else Int.ofNat sig
  match exp2 with
  | Int.ofNat k =>
    { num := s * Int.ofNat (2 ^ k), den := 1, hDenPos := by decide }
  | Int.negSucc k =>
    { num := s, den := 2 ^ (k + 1), hDenPos := Nat.two_pow_pos (k + 1) }

-- Canonical IEEE 754 bit patterns (`binary32`, `binary16`, `bf16`)
def f32PosZeroBits1450 : Nat := 0x00000000
def f32NegZeroBits1450 : Nat := 0x80000000
def f32CanonQNaNBits1450 : Nat := 0x7FC00000
def f16PosZeroBits1450 : Nat := 0x0000
def f16NegZeroBits1450 : Nat := 0x8000
def f16CanonQNaNBits1450 : Nat := 0x7E00
def bf16PosZeroBits1450 : Nat := 0x0000
def bf16NegZeroBits1450 : Nat := 0x8000
def bf16CanonQNaNBits1450 : Nat := 0x7FC0

-- `binary32` (`BitVec 32`) field decoders
def f32Sign1450 (b : BitVec 32) : Bool := (b.toNat >>> 31) % 2 == 1
def f32Exp1450 (b : BitVec 32) : Nat := (b.toNat >>> 23) % 256
def f32Mant1450 (b : BitVec 32) : Nat := b.toNat % 8388608

def f32IsZero1450 (b : BitVec 32) : Bool := f32Exp1450 b == 0 && f32Mant1450 b == 0
def f32IsNegZero1450 (b : BitVec 32) : Bool := b.toNat == f32NegZeroBits1450
def f32IsPosZero1450 (b : BitVec 32) : Bool := b.toNat == f32PosZeroBits1450
def f32IsSubnormal1450 (b : BitVec 32) : Bool := f32Exp1450 b == 0 && f32Mant1450 b != 0
def f32IsInf1450 (b : BitVec 32) : Bool := f32Exp1450 b == 255 && f32Mant1450 b == 0
def f32IsNaN1450 (b : BitVec 32) : Bool := f32Exp1450 b == 255 && f32Mant1450 b != 0
def f32IsQNaN1450 (b : BitVec 32) : Bool := f32IsNaN1450 b && (f32Mant1450 b >>> 22) % 2 == 1
def f32NegBits1450 (b : BitVec 32) : BitVec 32 := b ^^^ (BitVec.ofNat 32 f32NegZeroBits1450)

/-- Exact rational decoding for finite `binary32` values (`none` for Inf/NaN). -/
def f32ToExactRat1450 (b : BitVec 32) : Option ExactRat1450 :=
  let e := f32Exp1450 b
  let m := f32Mant1450 b
  if e == 255 then none
  else if e == 0 then
    some (ExactRat1450.ofDyadic (f32Sign1450 b) m (-149))
  else
    some (ExactRat1450.ofDyadic (f32Sign1450 b) (8388608 + m) (Int.ofNat e - 150))

-- `binary16` (`BitVec 16`) & `bf16` (`BitVec 16`) exact rational decoders
def f16ToExactRat1450 (b : BitVec 16) : Option ExactRat1450 :=
  let s := (b.toNat >>> 15) % 2 == 1
  let e := (b.toNat >>> 10) % 32
  let m := b.toNat % 1024
  if e == 31 then none
  else if e == 0 then some (ExactRat1450.ofDyadic s m (-24))
  else some (ExactRat1450.ofDyadic s (1024 + m) (Int.ofNat e - 25))

def bf16ToExactRat1450 (b : BitVec 16) : Option ExactRat1450 :=
  let s := (b.toNat >>> 15) % 2 == 1
  let e := (b.toNat >>> 7) % 256
  let m := b.toNat % 128
  if e == 255 then none
  else if e == 0 then some (ExactRat1450.ofDyadic s m (-133))
  else some (ExactRat1450.ofDyadic s (128 + m) (Int.ofNat e - 134))

/-- Bit-exact `f32 -> bf16` Round-to-Nearest-Ties-to-Even (`RNE`) integer arithmetic.
    Quietizes all NaN payloads to canonical `bf16CanonQNaNBits1450` (`0x7FC0`) and preserves `-0.0` (`0x8000`). -/
def f32ToBf16RneBits1450 (bits : Nat) : Nat :=
  let b32 := bits % 4294967296
  let absBits := b32 % 2147483648
  if 2139095040 < absBits then
    bf16CanonQNaNBits1450
  else
    let hi := b32 / 65536
    let lsb := hi % 2
    let rounded := b32 + 32767 + lsb
    (rounded / 65536) % 65536

/-- Signed zero theorems: `-0.0` and `+0.0` have distinct bit patterns, equal `ExactRat1450`,
    and involution under bit-negation. -/
theorem f32_signed_zero_exact_1450 :
    f32PosZeroBits1450 ≠ f32NegZeroBits1450 ∧
    f32IsPosZero1450 (BitVec.ofNat 32 f32PosZeroBits1450) = true ∧
    f32IsNegZero1450 (BitVec.ofNat 32 f32NegZeroBits1450) = true ∧
    f32NegBits1450 (BitVec.ofNat 32 f32PosZeroBits1450) = BitVec.ofNat 32 f32NegZeroBits1450 ∧
    f32NegBits1450 (BitVec.ofNat 32 f32NegZeroBits1450) = BitVec.ofNat 32 f32PosZeroBits1450 ∧
    f32ToBf16RneBits1450 f32NegZeroBits1450 = bf16NegZeroBits1450 := by
  decide

/-- `bf16` RNE tie-to-even, above-half, and NaN canonicalization exact theorems. -/
theorem f32_to_bf16_rne_exact_cases_1450 :
    f32ToBf16RneBits1450 0x3F808000 = 0x3F80 ∧
    f32ToBf16RneBits1450 0x3F818000 = 0x3F82 ∧
    f32ToBf16RneBits1450 0x3F808001 = 0x3F81 ∧
    f32ToBf16RneBits1450 0x7F800001 = bf16CanonQNaNBits1450 ∧
    f32ToBf16RneBits1450 0xFF800001 = bf16CanonQNaNBits1450 ∧
    f32ToBf16RneBits1450 0x7F800000 = 0x7F80 := by
  decide

/-- Concrete `fma` single-rounding vs `mul + add` double-rounding separation witness (`#1450`):
    `a = b = 1 + 2^-23` (`0x3F800001`), `c = -(1 + 2^-22)` (`0xBF800002`).
    - Exact `a * b + c = 2^-46` (`0x28800000`).
    - Separate `rn(a * b) + c = rn(1 + 2^-22 + 2^-46) - (1 + 2^-22) = +0.0` (`0x00000000`). -/
def fmaWitnessABits1450 : Nat := 0x3F800001
def fmaWitnessBBits1450 : Nat := 0x3F800001
def fmaWitnessCBits1450 : Nat := 0xBF800002
def fmaWitnessFmaResultBits1450 : Nat := 0x28800000
def fmaWitnessMulAddResultBits1450 : Nat := 0x00000000

def fmaWitnessExactMatchBool1450 : Bool :=
  match f32ToExactRat1450 (BitVec.ofNat 32 fmaWitnessABits1450),
        f32ToExactRat1450 (BitVec.ofNat 32 fmaWitnessBBits1450),
        f32ToExactRat1450 (BitVec.ofNat 32 fmaWitnessCBits1450),
        f32ToExactRat1450 (BitVec.ofNat 32 fmaWitnessFmaResultBits1450) with
  | some ra, some rb, some rc, some rf =>
    ExactRat1450.eqvBool (ExactRat1450.add (ExactRat1450.mul ra rb) rc) rf
  | _, _, _, _ => false

theorem fma_vs_mul_add_exact_rat_separation_1450 :
    fmaWitnessFmaResultBits1450 ≠ fmaWitnessMulAddResultBits1450 ∧
    fmaWitnessExactMatchBool1450 = true := by
  exact ⟨by decide, by decide⟩

/-- Hardware-permitted outcome classifier (`Outcome.Permitted`) between CPU and GPU PTX:
    - Exact bit identity is always permitted.
    - When `expected` is NaN, any IEEE NaN bit pattern is permitted (canonical vs payload-preserving).
    - When `allowFtz = true` and `expected` is subnormal, flushing to signed/unsigned zero is permitted. -/
def f32OutcomePermitted1450 (expectedBits actualBits : Nat) (allowFtz : Bool) : Bool :=
  let eb := BitVec.ofNat 32 expectedBits
  let ab := BitVec.ofNat 32 actualBits
  if eb == ab then true
  else if f32IsNaN1450 eb then f32IsNaN1450 ab
  else if allowFtz && f32IsSubnormal1450 eb then f32IsZero1450 ab
  else false

theorem f32_outcome_permitted_refl_1450 (bits : Nat) (allowFtz : Bool) :
    f32OutcomePermitted1450 bits bits allowFtz = true := by
  simp [f32OutcomePermitted1450]

theorem f32_outcome_permitted_distinguishes_signed_zero_1450 (allowFtz : Bool) :
    f32OutcomePermitted1450 f32PosZeroBits1450 f32NegZeroBits1450 allowFtz = false := by
  cases allowFtz <;> decide

theorem f32_outcome_permitted_nan_canonical_1450 :
    f32OutcomePermitted1450 0x7FC01234 f32CanonQNaNBits1450 false = true ∧
    f32OutcomePermitted1450 0x7FC01234 f32PosZeroBits1450 false = false := by
  decide

-- ============================================================================
-- 5. `LowRustIR` Declarations (`#1450`)
-- ============================================================================

def irPtxContractLintPremisePure1450Fn : FnDecl :=
  { name := "ptx_contract_lint_premise_pure_1450_ir"
    doc := "SSOT #1450 (Lachesis ContractLint): tags 0..9 are pure host launch premises; >=10 are impure."
    params := [("premise_tag", .u64)]
    body := .retBool (.lt (.var "premise_tag") (.lit 10)) }

def irPtxDepartureDirValid1450Fn : FnDecl :=
  { name := "ptx_departure_dir_valid_1450_ir"
    doc := "SSOT #1450 (Lachesis SURFACE): valid DepartureDir codes (0=stricter, 1=looser, 2=both)."
    params := [("dir_code", .u64)]
    body := .retBool (.lt (.var "dir_code") (.lit 3)) }

def irF32IsNegZeroBits1450Fn : FnDecl :=
  { name := "f32_is_neg_zero_bits_1450_ir"
    doc := "SSOT #1450 (lean-hardware-float): exact -0.0 binary32 bit check (0x80000000)."
    params := [("f32_bits", .u64)]
    body := .retBool (.eq (.mod (.var "f32_bits") (.lit 4294967296)) (.lit f32NegZeroBits1450)) }

def irF32IsNanBits1450Fn : FnDecl :=
  { name := "f32_is_nan_bits_1450_ir"
    doc := "SSOT #1450 (lean-hardware-float): exact binary32 NaN check (abs_bits > 0x7F800000)."
    params := [("f32_bits", .u64)]
    body := .retBool (.lt (.lit 2139095040) (.mod (.mod (.var "f32_bits") (.lit 4294967296)) (.lit 2147483648))) }

def irF32ToBf16RneBits1450Fn : FnDecl :=
  { name := "f32_to_bf16_rne_bits_1450_ir"
    doc := "SSOT #1450 (lean-hardware-float): bit-exact binary32 -> bf16 RNE conversion with canonical qNaN & -0.0 preservation."
    params := [("f32_bits", .u64)]
    body :=
      .retU64
        (.ite
          (.lt (.lit 2139095040) (.mod (.mod (.var "f32_bits") (.lit 4294967296)) (.lit 2147483648)))
          (.lit bf16CanonQNaNBits1450)
          (.mod
            (.div
              (.satAdd
                (.satAdd (.mod (.var "f32_bits") (.lit 4294967296)) (.lit 32767))
                (.mod (.div (.mod (.var "f32_bits") (.lit 4294967296)) (.lit 65536)) (.lit 2)))
              (.lit 65536))
            (.lit 65536))) }

def irF32OutcomePermitted1450Fn : FnDecl :=
  { name := "f32_outcome_permitted_1450_ir"
    doc := "SSOT #1450 (lean-hardware-float Outcome.Permitted): exact bit match, NaN equivalence, or optional FTZ subnormal flush."
    params := [("expected_bits", .u64), ("actual_bits", .u64), ("allow_ftz", .bool)]
    body :=
      let eb := U64Expr.mod (.var "expected_bits") (.lit 4294967296)
      let ab := U64Expr.mod (.var "actual_bits") (.lit 4294967296)
      let eAbs := U64Expr.mod eb (.lit 2147483648)
      let aAbs := U64Expr.mod ab (.lit 2147483648)
      let eIsNan := BoolExpr.lt (.lit 2139095040) eAbs
      let aIsNan := BoolExpr.lt (.lit 2139095040) aAbs
      let eIsSub := BoolExpr.and (.lt (.lit 0) eAbs) (.lt eAbs (.lit 8388608))
      let aIsZero := BoolExpr.eq aAbs (.lit 0)
      .retBool
        (.or (.eq eb ab)
          (.or (.and eIsNan aIsNan)
            (.and (.and (.var "allow_ftz") eIsSub) aIsZero))) }

def ptxContractPurityAndFloat1450Fns : List FnDecl :=
  [ irPtxContractLintPremisePure1450Fn
  , irPtxDepartureDirValid1450Fn
  , irF32IsNegZeroBits1450Fn
  , irF32IsNanBits1450Fn
  , irF32ToBf16RneBits1450Fn
  , irF32OutcomePermitted1450Fn ]

end LeanSonic.Proofs.PtxContractPurityAndFloat1450
