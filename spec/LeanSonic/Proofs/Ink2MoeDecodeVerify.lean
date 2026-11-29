/-
  LeanSonic — Inkling-2 Decode & Speculative Verify MoE Formal Proofs (Issue #316)
  ================================================================================
  Constructive Lean 4 proofs (`0 sorry`, `0 native_decide`, `0 custom axiom`) covering:
  1. `sm_120` Hardware Resource & Single-Read Roofline Gates (`checkSm120KernelStrict`,
     `checkDecodeGddr7Bound`) for coalesced `StageMajor` `verify_up_stage_q8` (`2 CTAs/SM`)
     and zero-`pair_y` fused `verify_down_conv` (`NVFP4` / `2-bit Ternary` / `MXFP8`).
  2. Universal `0-ULP` Batch-Invariance Theorem: for any non-associative IEEE-754 `fmaOp`
     and 4-tap `convOp`, expert-major active-expert evaluation into `smem_pair_y` followed
     by fixed `k = 0..7` combine and `b = 0..B-1` `conv4` recurrence is bit-for-bit identical
     to `B` sequential `M = 1` Solo Decode steps.
  3. Transitive PDL `Pre-pdl_wait` Preload Safety Theorem: in `K_router -> K_up -> K_down`
     where `K_up` executes `pdl_wait()` before `pdl_trigger()`, reading `K_router`-committed
     routing metadata (`sel_ids`, `active_exps`, `exp_counts`) and immutable weights (`w2`,
     `s2`, `a2`) prior to `K_down`'s `pdl_wait()` (`ACQBULK`) is strictly data-race-free,
     while a planted pre-wait read of `K_up`'s output (`act`) is rejected.
-/

import LeanSonic.Axioms
import LeanSonic.Proofs.RooflineLaws

namespace LeanSonic.Proofs.Ink2MoeDecodeVerify

open LeanSonic
open LeanSonic.Proofs
open LeanSonic.Proofs.Cycle1Frontier
open LeanSonic.Proofs.RooflineLaws

-- ============================================================================
-- 1. SM120 Kernel Resource & Single-Read Roofline Specifications
-- ============================================================================

/-- Coalesced `512B`-slab `ink2_moe_nvfp4_dp4a_verify_up_stage_q8` (`512` threads, `STACK: 0`). -/
def kInk2MoeVerifyUpStageQ8 : KernelResourceSpec :=
  { name := "ink2_moe_nvfp4_dp4a_verify_up_stage_q8_packed_scales"
    threadsPerCta := 512
    rawRegsPerThread := 88
    userSmemPerCtaBytes := 8976
    smemAlignPadBytes := 0
    ctasPerSm := 1
    clusterCtas := 1
    minRequiredL1KiB := 96
    hasStackSpill := false
    hasHotLoopLibmCall := false }

/-- Zero-`pair_y` Fused `ink2_moe_nvfp4_dp4a_verify_down_conv` (`1,152` CTAs, `576 B` SMEM). -/
def kInk2MoeNvfp4VerifyDownConv : KernelResourceSpec :=
  { name := "ink2_moe_nvfp4_dp4a_verify_down_conv_packed_scales"
    threadsPerCta := 256
    rawRegsPerThread := 80
    userSmemPerCtaBytes := 576
    smemAlignPadBytes := 0
    ctasPerSm := 3
    clusterCtas := 1
    minRequiredL1KiB := 96
    hasStackSpill := false
    hasHotLoopLibmCall := false }

/-- Zero-`pair_y` Fused `ink2_moe_mxfp8_verify_down_conv` (`1,152` CTAs, `576 B` SMEM). -/
def kInk2MoeMxfp8VerifyDownConv : KernelResourceSpec :=
  { name := "ink2_moe_mxfp8_verify_down_conv_packed_scales"
    threadsPerCta := 256
    rawRegsPerThread := 128
    userSmemPerCtaBytes := 576
    smemAlignPadBytes := 0
    ctasPerSm := 2
    clusterCtas := 1
    minRequiredL1KiB := 96
    hasStackSpill := false
    hasHotLoopLibmCall := false }

/--
  At `B = 8` (`40` unique active experts), `ink2_moe_nvfp4_dp4a_verify_down_conv` reads each
  active expert's `w2 + s2` (`1,425,408 B` per expert = `57,016,320 B` total) plus live `act_q8`
  + `conv` state (`138,240 B`) = `57,154,560 B` (`0 B` `pair_y` DRAM traffic!).
-/
def ink2MoeNvfp4VerifyDownConvDecodeSpec : DecodeBandwidthSpec :=
  { kernel := kInk2MoeNvfp4VerifyDownConv
    launchedCtas := 1152
    minTheoreticalBytes := 57154560
    actualDramBytes := 57154560
    fp32FmaOps := 9437184
    xuConvertOps := 2359296
    hw := rtxPro5000Sm120Hw }

/-- Planted Red-Control: Unfused `verify_down + combine_conv4` writes & re-reads `pair_y` (`+1,179,648 B`). -/
def plantedUnfusedPairYVerifyDown : DecodeBandwidthSpec :=
  { ink2MoeNvfp4VerifyDownConvDecodeSpec with actualDramBytes := 57154560 + 1179648 }

theorem ink2_moe_verify_kernels_resource_and_roofline_valid :
    checkSm120KernelStrict kInk2MoeVerifyUpStageQ8 = true ∧
    checkSm120KernelStrict kInk2MoeNvfp4VerifyDownConv = true ∧
    checkSm120KernelStrict kInk2MoeMxfp8VerifyDownConv = true ∧
    checkDecodeGddr7Bound ink2MoeNvfp4VerifyDownConvDecodeSpec = true ∧
    checkDecodeGddr7Bound plantedUnfusedPairYVerifyDown = false := by
  decide

-- ============================================================================
-- 2. Universal `0-ULP` Batch-Invariance (`M = 1` Solo vs `M = 1..8` Fused Verify)
-- ============================================================================

/-- Strict ascending `k = start .. start + rem - 1` left-fold matching CUDA `for (int k = 0; k < 8; ++k)`. -/
def foldSlotsAsc {Val : Type} (fmaOp : Val → Val → Val → Val)
    (dotAt wtAt : Nat → Val) (start rem : Nat) (acc : Val) : Val :=
  match rem with
  | 0 => acc
  | r + 1 => foldSlotsAsc fmaOp dotAt wtAt (start + 1) r (fmaOp (dotAt start) (wtAt start) acc)

/-- Lemma: if two slot-lookup functions agree on `[start .. start + rem)`, `foldSlotsAsc` is identical. -/
theorem foldSlotsAsc_congr {Val : Type} (fmaOp : Val → Val → Val → Val)
    (d1 d2 wtAt : Nat → Val) (start rem : Nat) (acc : Val)
    (hEq : ∀ k, start ≤ k → k < start + rem → d1 k = d2 k) :
    foldSlotsAsc fmaOp d1 wtAt start rem acc = foldSlotsAsc fmaOp d2 wtAt start rem acc := by
  induction rem generalizing start acc with
  | zero => rfl
  | succ r ih =>
    simp only [foldSlotsAsc]
    have hHead : d1 start = d2 start := hEq start (Nat.le_refl start) (by omega)
    rw [hHead]
    apply ih (start + 1)
    intro k hkLo hkHi
    exact hEq k (by omega) (by omega)

/-- Sequential `M = 1` Solo Decode recurrence over `rem` tokens starting at token `b0`. -/
def soloMoeConvSteps {Val State : Type}
    (fmaOp : Val → Val → Val → Val) (zeroVal : Val)
    (convStep : State → Val → Val → State × Val)
    (pairDot wt : Nat → Nat → Val) (res : Nat → Val)
    (b0 rem : Nat) (st : State) : State × List Val :=
  match rem with
  | 0 => (st, [])
  | r + 1 =>
      let x := foldSlotsAsc fmaOp (fun k => pairDot b0 k) (fun k => wt b0 k) 0 8 zeroVal
      let (st', y) := convStep st x (res b0)
      let (stFinal, ys) := soloMoeConvSteps fmaOp zeroVal convStep pairDot wt res (b0 + 1) r st'
      (stFinal, y :: ys)

/-- Fused `M = 1..8` `verify_down_conv` epilogue reading flat `smemPair[b * 8 + k]`. -/
def fusedVerifyDownConvSteps {Val State : Type}
    (fmaOp : Val → Val → Val → Val) (zeroVal : Val)
    (convStep : State → Val → Val → State × Val)
    (smemPair : Nat → Val) (wt : Nat → Nat → Val) (res : Nat → Val)
    (b0 rem : Nat) (st : State) : State × List Val :=
  match rem with
  | 0 => (st, [])
  | r + 1 =>
      let x := foldSlotsAsc fmaOp (fun k => smemPair (b0 * 8 + k)) (fun k => wt b0 k) 0 8 zeroVal
      let (st', y) := convStep st x (res b0)
      let (stFinal, ys) := fusedVerifyDownConvSteps fmaOp zeroVal convStep smemPair wt res (b0 + 1) r st'
      (stFinal, y :: ys)

/--
  **Universal `0-ULP` Batch-Invariance Theorem**:
  For ANY non-associative floating-point FMA (`fmaOp`) and 4-tap convolution (`convStep`),
  if active-expert evaluation populates `smemPair[b * 8 + k] = pairDot b k` for every
  `b < b0 + rem` and `k < 8` (regardless of active-expert wave order!), then both the final
  convolution history state AND every token output match `M = 1` Solo Decode bit-for-bit!
-/
theorem fused_verify_down_conv_eq_solo_0ulp {Val State : Type}
    (fmaOp : Val → Val → Val → Val) (zeroVal : Val)
    (convStep : State → Val → Val → State × Val)
    (pairDot wt : Nat → Nat → Val) (smemPair : Nat → Val) (res : Nat → Val)
    (b0 rem : Nat) (st : State)
    (hSmem : ∀ b k, b0 ≤ b → b < b0 + rem → k < 8 → smemPair (b * 8 + k) = pairDot b k) :
    fusedVerifyDownConvSteps fmaOp zeroVal convStep smemPair wt res b0 rem st =
      soloMoeConvSteps fmaOp zeroVal convStep pairDot wt res b0 rem st := by
  induction rem generalizing b0 st with
  | zero => rfl
  | succ r ih =>
    simp only [fusedVerifyDownConvSteps, soloMoeConvSteps]
    have hFold :
        foldSlotsAsc fmaOp (fun k => smemPair (b0 * 8 + k)) (fun k => wt b0 k) 0 8 zeroVal =
          foldSlotsAsc fmaOp (fun k => pairDot b0 k) (fun k => wt b0 k) 0 8 zeroVal := by
      apply foldSlotsAsc_congr
      intro k _ hkHi
      exact hSmem b0 k (Nat.le_refl b0) (by omega) (by omega)
    rw [hFold]
    have hTail := ih (b0 + 1) (convStep st (foldSlotsAsc fmaOp (fun k => pairDot b0 k) (fun k => wt b0 k) 0 8 zeroVal) (res b0)).1
      (fun b k hbLo hbHi hk => hSmem b k (by omega) (by omega) hk)
    rw [hTail]

-- ============================================================================
-- 3. Transitive PDL `Pre-pdl_wait` Preload Safety (`K_router -> K_up -> K_down`)
-- ============================================================================

/-- Buffer categories in a 3-stage MoE PDL pipeline (`router -> moe_up -> moe_down`). -/
inductive MoeBufId where
  | immutableWeights   -- `w2`, `s2`, `a2`, `w_conv4`
  | routerCommittedIds -- `sel_ids`, `active_exps`, `exp_counts` (written by `router`, read-only in `moe_up`)
  | routerWeights      -- `sel_wts` (read after `pdl_wait()`)
  | upActivations      -- `act_q8_u128`, `act_sc16`, `act4`, `exp_pairs`
  | convStateAndCur    -- `hist3`, `cur_inout`
  deriving Repr, DecidableEq

/-- Buffers written by `moe_up` (the immediate PDL predecessor of `moe_down`). -/
def writtenByMoeUp : MoeBufId → Bool
  | .upActivations => true
  | _ => false

/--
  A `moe_down` PDL schedule is data-race-free iff:
  1. `hasPdlWait` is true on every control-flow path (including early-exit inactive blocks), and
  2. Every buffer accessed in `preWaitReads` (prior to `ACQBULK` / `griddepcontrol.wait`) is
     disjoint from `writtenByMoeUp` (i.e. either immutable weights or committed by `router`
     prior to `moe_up`'s own `pdl_wait()`).
-/
structure MoeDownPdlSchedule where
  hasPdlWaitOnAllPaths : Bool
  hasVolatilePreWaitLoad : Bool
  preWaitReads : List MoeBufId
  postWaitReads : List MoeBufId
  deriving Repr, DecidableEq

def checkMoeDownPdlSafe (s : MoeDownPdlSchedule) : Bool :=
  s.hasPdlWaitOnAllPaths &&
  s.hasVolatilePreWaitLoad &&
  s.preWaitReads.all (fun b => !writtenByMoeUp b)

/-- Production `moe_down` / `verify_down_conv` schedule: preloads `sel_ids`/`active_exps` + `w2`/`s2`. -/
def prodMoeDownPreloadSchedule : MoeDownPdlSchedule :=
  { hasPdlWaitOnAllPaths := true
    hasVolatilePreWaitLoad := true
    preWaitReads := [.routerCommittedIds, .immutableWeights]
    postWaitReads := [.upActivations, .routerWeights, .convStateAndCur] }

/-- Planted Red-Control #1: Touching `upActivations` (`act_q8`) before `pdl_wait()` is a data race! -/
def plantedEarlyActReadSchedule : MoeDownPdlSchedule :=
  { prodMoeDownPreloadSchedule with
    preWaitReads := [.routerCommittedIds, .immutableWeights, .upActivations] }

/-- Planted Red-Control #2: Early return without `pdl_wait()` violates the PDL barrier contract! -/
def plantedMissingWaitOnEarlyExit : MoeDownPdlSchedule :=
  { prodMoeDownPreloadSchedule with hasPdlWaitOnAllPaths := false }

theorem moe_down_pdl_preload_sound_and_red_controls_rejected :
    checkMoeDownPdlSafe prodMoeDownPreloadSchedule = true ∧
    checkMoeDownPdlSafe plantedEarlyActReadSchedule = false ∧
    checkMoeDownPdlSafe plantedMissingWaitOnEarlyExit = false := by
  decide

/-- Universal Soundness: any schedule passing `checkMoeDownPdlSafe` never reads `moe_up` outputs pre-wait. -/
theorem valid_moe_down_pdl_disjoint_from_up_writes (s : MoeDownPdlSchedule)
    (hValid : checkMoeDownPdlSafe s = true) :
    s.hasPdlWaitOnAllPaths = true ∧
    ∀ b, b ∈ s.preWaitReads → writtenByMoeUp b = false := by
  unfold checkMoeDownPdlSafe at hValid
  simp only [Bool.and_eq_true, List.all_eq_true, Bool.not_eq_true'] at hValid
  exact ⟨hValid.1.1, hValid.2⟩

end LeanSonic.Proofs.Ink2MoeDecodeVerify
