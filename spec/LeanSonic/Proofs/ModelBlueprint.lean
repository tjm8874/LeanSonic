/-
  LeanSonic — Declarative Verified Model-Block Blueprint (`ModelBlueprint.lean`, `#1529`)
  =======================================================================================
  Formalizes composable verified model blocks (`BlockContract`, `QuantFmt`, `StateKind`,
  `LayerSpec`, `ModelBlueprint`), Blackwell physical cliff safety (`SMEM <= 31,744 / 65,536 B`,
  `grid.y <= 65,535`), layer-chain well-typedness (`layerChainWellTyped`), VRAM admission
  compatibility, `0-ULP` rollback reversibility, automatic `ModelOptSynthesis` (`#1374`)
  trait derivation, compile-time negative controls (Gate 5), and `LowRustIR` runtime guards.

  Constructive Lean 4 proofs (`0 sorry`, `0` custom axioms, `0 native_decide`).
-/

import LeanSonic.Axioms
import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR
import LeanSonic.Proofs.ModelOptSynthesis

namespace LeanSonic.Proofs.ModelBlueprint

open LeanSonic
open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.LowRustIR
open LeanSonic.Proofs.ModelOptSynthesis

-- ============================================================================
-- 1. Core Algebraic Types (Single Source of Truth for Blocks & Blueprints)
-- ============================================================================

def blueprintSm120Smem2CtaMax1529 : Nat := 31744
def blueprintSm120Smem64kMax1529 : Nat := 65536
def blueprintCudaMaxGridY1529 : Nat := 65535
def blueprintMgLayers1529 : Nat := 52
def blueprintMgSwaLayers1529 : Nat := 39
def blueprintMgGlobalLayers1529 : Nat := 13
def blueprintMgHiddenDim1529 : Nat := 6656
def blueprintMgVocab1529 : Nat := 202752
def blueprintDory2PhysLayers1529 : Nat := 52
def blueprintDory2LoopCount1529 : Nat := 4
def blueprintDory2HiddenDim1529 : Nat := 2560
def blueprintDory2Vocab1529 : Nat := 131072

inductive QuantFmt where
  | bf16
  | fp16
  | w8a8
  | mxfp8
  | nvfp4
  | flist
  | q8_0
  deriving DecidableEq, Repr

inductive StateKind where
  | none
  | kvFull
  | kvSwaRing
  | recurrentGdn
  | recurrentGdp
  | pleConv
  | drafterRing
  deriving DecidableEq, Repr

structure BlockContract where
  inDim              : Nat
  outDim             : Nat
  quantFmt           : QuantFmt
  stateKind          : StateKind
  perSlotStateBytes  : Nat
  rollbackReversible : Bool
  smemBytes          : Nat
  maxGridY           : Nat
  deriving DecidableEq, Repr

inductive MixerKind where
  | gdn
  | gdp
  | qsa
  | dsa
  | swa
  | gqaFull
  deriving DecidableEq, Repr

inductive FfnKind where
  | routedMoe (numExperts topK : Nat)
  | denseSwiglu
  | denseRelu2
  deriving DecidableEq, Repr

structure LayerSpec where
  mixerKind       : MixerKind
  mixer           : BlockContract
  ffnKind         : FfnKind
  ffn             : BlockContract
  residualStreams : Nat
  pleMemory       : Option BlockContract
  deriving DecidableEq, Repr

structure ModelBlueprint where
  slug             : String
  hiddenDim        : Nat
  vocabSize        : Nat
  residualTrait    : ResidualTrait
  layers           : List LayerSpec
  head             : BlockContract
  drafter          : Option BlockContract
  hasNativeMtp     : Bool
  hasDFlash2       : Bool
  totalWeightBytes : Nat
  deriving DecidableEq, Repr

-- ============================================================================
-- 2. Blackwell Cliff Safety, Well-Typed Composition & VRAM Admission
-- ============================================================================

def blackwellCliffSafe (c : BlockContract) : Bool :=
  decide (c.smemBytes ≤ blueprintSm120Smem64kMax1529) &&
  decide (c.maxGridY ≤ blueprintCudaMaxGridY1529)

def twoCtaCliffSafe (c : BlockContract) : Bool :=
  decide (c.smemBytes ≤ blueprintSm120Smem2CtaMax1529) &&
  decide (c.maxGridY ≤ blueprintCudaMaxGridY1529)

def blockDimMatches (c : BlockContract) (expectedIn expectedOut : Nat) : Bool :=
  decide (c.inDim = expectedIn) && decide (c.outDim = expectedOut)

def optBlockWellTyped (hiddenDim : Nat) : Option BlockContract → Bool
  | none => true
  | some c =>
      blockDimMatches c hiddenDim hiddenDim &&
      blackwellCliffSafe c &&
      c.rollbackReversible

def layerWellTyped (hiddenDim residualStreams : Nat) (l : LayerSpec) : Bool :=
  blockDimMatches l.mixer hiddenDim hiddenDim &&
  blockDimMatches l.ffn hiddenDim hiddenDim &&
  decide (l.residualStreams = residualStreams) &&
  blackwellCliffSafe l.mixer &&
  blackwellCliffSafe l.ffn &&
  l.mixer.rollbackReversible &&
  l.ffn.rollbackReversible &&
  optBlockWellTyped hiddenDim l.pleMemory

def layerChainWellTyped (bp : ModelBlueprint) : Bool :=
  decide (0 < bp.hiddenDim) &&
  decide (0 < bp.vocabSize) &&
  decide (0 < bp.layers.length) &&
  bp.layers.all (layerWellTyped bp.hiddenDim bp.residualTrait.streamsCount) &&
  blockDimMatches bp.head bp.hiddenDim bp.vocabSize &&
  blackwellCliffSafe bp.head &&
  match bp.drafter with
  | none => true
  | some d =>
      decide (d.inDim = bp.hiddenDim) &&
      blackwellCliffSafe d &&
      d.rollbackReversible

def layerPerSlotStateBytes (l : LayerSpec) : Nat :=
  l.mixer.perSlotStateBytes +
  l.ffn.perSlotStateBytes +
  match l.pleMemory with
  | none => 0
  | some p => p.perSlotStateBytes

def blueprintPerSlotStateBytes (bp : ModelBlueprint) : Nat :=
  (bp.layers.foldl (fun acc l => acc + layerPerSlotStateBytes l) 0) +
  bp.head.perSlotStateBytes +
  match bp.drafter with
  | none => 0
  | some d => d.perSlotStateBytes

def blueprintVramAdmissible (bp : ModelBlueprint) (maxSlots usableVramBytes : Nat) : Bool :=
  decide (bp.totalWeightBytes + maxSlots * blueprintPerSlotStateBytes bp ≤ usableVramBytes)

/-- Constructive soundness proposition for a declarative `ModelBlueprint`. -/
def BlueprintSound (bp : ModelBlueprint) : Prop :=
  layerChainWellTyped bp = true

-- ============================================================================
-- 3. Block Constructors & Canonical Blueprints (`Muse-Glimmer-1.5` & `Dory2.0-4B`)
-- ============================================================================

def mkSwaContract (d ringBytes : Nat) (q : QuantFmt) : BlockContract :=
  { inDim := d, outDim := d, quantFmt := q, stateKind := .kvSwaRing
    perSlotStateBytes := ringBytes, rollbackReversible := true
    smemBytes := 31744, maxGridY := 64 }

def mkGqaFullContract (d kvBytes : Nat) (q : QuantFmt) : BlockContract :=
  { inDim := d, outDim := d, quantFmt := q, stateKind := .kvFull
    perSlotStateBytes := kvBytes, rollbackReversible := true
    smemBytes := 31744, maxGridY := 64 }

def mkGdpContract (d stateBytes : Nat) (q : QuantFmt) : BlockContract :=
  { inDim := d, outDim := d, quantFmt := q, stateKind := .recurrentGdp
    perSlotStateBytes := stateBytes, rollbackReversible := true
    smemBytes := 24576, maxGridY := 64 }

def mkGdnContract (d stateBytes : Nat) (q : QuantFmt) : BlockContract :=
  { inDim := d, outDim := d, quantFmt := q, stateKind := .recurrentGdn
    perSlotStateBytes := stateBytes, rollbackReversible := true
    smemBytes := 16384, maxGridY := 16 }

def mkQsaContract (d kvBytes : Nat) (q : QuantFmt) : BlockContract :=
  { inDim := d, outDim := d, quantFmt := q, stateKind := .kvFull
    perSlotStateBytes := kvBytes, rollbackReversible := true
    smemBytes := 24576, maxGridY := 66 }

def mkDsaContract (d kvBytes : Nat) (q : QuantFmt) : BlockContract :=
  { inDim := d, outDim := d, quantFmt := q, stateKind := .kvFull
    perSlotStateBytes := kvBytes, rollbackReversible := true
    smemBytes := 31744, maxGridY := 64 }

def mkDenseFfnContract (d : Nat) (q : QuantFmt) : BlockContract :=
  { inDim := d, outDim := d, quantFmt := q, stateKind := .none
    perSlotStateBytes := 0, rollbackReversible := true
    smemBytes := 31744, maxGridY := 64 }

def mkRoutedMoeContract (d : Nat) (q : QuantFmt) : BlockContract :=
  { inDim := d, outDim := d, quantFmt := q, stateKind := .none
    perSlotStateBytes := 0, rollbackReversible := true
    smemBytes := 31744, maxGridY := 64 }

def mkHeadContract (d vocab : Nat) (q : QuantFmt) : BlockContract :=
  { inDim := d, outDim := vocab, quantFmt := q, stateKind := .none
    perSlotStateBytes := 0, rollbackReversible := true
    smemBytes := 16384, maxGridY := 64 }

def mkDFlash2Contract (d ringBytes : Nat) (q : QuantFmt) : BlockContract :=
  { inDim := d, outDim := d, quantFmt := q, stateKind := .drafterRing
    perSlotStateBytes := ringBytes, rollbackReversible := true
    smemBytes := 32768, maxGridY := 16 }

/-- Canonical `Muse-Glimmer-1.5-30B-NVFP4` declarative blueprint (`39` SWA + `13` Global NoPE). -/
def museGlimmerBlueprint1529 : ModelBlueprint :=
  let swaLayer : LayerSpec :=
    { mixerKind := .swa
      mixer := mkSwaContract 6656 (2048 * 8 * 128 * 4) .nvfp4
      ffnKind := .denseSwiglu
      ffn := mkDenseFfnContract 6656 .nvfp4
      residualStreams := 1
      pleMemory := none }
  let gqaLayer : LayerSpec :=
    { mixerKind := .gqaFull
      mixer := mkGqaFullContract 6656 (4096 * 8 * 128 * 4) .nvfp4
      ffnKind := .denseSwiglu
      ffn := mkDenseFfnContract 6656 .nvfp4
      residualStreams := 1
      pleMemory := none }
  { slug := "muse-glimmer"
    hiddenDim := 6656
    vocabSize := 202752
    residualTrait := .standard
    layers := List.replicate 39 swaLayer ++ List.replicate 13 gqaLayer
    head := mkHeadContract 6656 202752 .nvfp4
    drafter := some (mkDFlash2Contract 6656 (5 * 2 * 2112 * 8 * 128 * 2) .nvfp4)
    hasNativeMtp := false
    hasDFlash2 := true
    totalWeightBytes := 17287243366 }

/-- Canonical `Dory2.0-4B` declarative blueprint (`52` physical layers: GDP `r=3` + Global GQA). -/
def dory2Blueprint1529 : ModelBlueprint :=
  let gdpLayer : LayerSpec :=
    { mixerKind := .gdp
      mixer := mkGdpContract 2560 (24 * 128 * 128 * 4) .q8_0
      ffnKind := .denseRelu2
      ffn := mkDenseFfnContract 2560 .q8_0
      residualStreams := 1
      pleMemory := none }
  let gqaLayer : LayerSpec :=
    { mixerKind := .gqaFull
      mixer := mkGqaFullContract 2560 (4096 * 4 * 128 * 4) .q8_0
      ffnKind := .denseRelu2
      ffn := mkDenseFfnContract 2560 .q8_0
      residualStreams := 1
      pleMemory := none }
  { slug := "dory2"
    hiddenDim := 2560
    vocabSize := 131072
    residualTrait := .standard
    layers := List.replicate 42 gdpLayer ++ List.replicate 10 gqaLayer
    head := mkHeadContract 2560 131072 .q8_0
    drafter := none
    hasNativeMtp := true
    hasDFlash2 := false
    totalWeightBytes := 4617089843 }

/-- Canonical `Qwen4-35B-A3B` declarative blueprint (`30` GDN + `10` QSA, HC-4, 256E Top-8). -/
def qwen4Blueprint1529 : ModelBlueprint :=
  let gdnLayer : LayerSpec :=
    { mixerKind := .gdn
      mixer := mkGdnContract 2048 (32 * 128 * 128 * 4) .nvfp4
      ffnKind := .routedMoe 256 8
      ffn := mkRoutedMoeContract 2048 .nvfp4
      residualStreams := 4
      pleMemory := none }
  let qsaLayer : LayerSpec :=
    { mixerKind := .qsa
      mixer := mkQsaContract 2048 (4096 * 2 * 256 * 2) .nvfp4
      ffnKind := .routedMoe 256 8
      ffn := mkRoutedMoeContract 2048 .nvfp4
      residualStreams := 4
      pleMemory := none }
  { slug := "qwen4"
    hiddenDim := 2048
    vocabSize := 248320
    residualTrait := .hyperConnection 4 128
    layers := List.replicate 30 gdnLayer ++ List.replicate 10 qsaLayer
    head := mkHeadContract 2048 248320 .bf16
    drafter := some (mkDFlash2Contract 2048 (5 * 2 * 4096 * 4 * 128 * 2) .w8a8)
    hasNativeMtp := true
    hasDFlash2 := true
    totalWeightBytes := 21582210662 }

-- ============================================================================
-- 4. Bridge: `ModelBlueprint` -> `ModelOptSynthesis.ModelArchTraits` (`#1374`)
-- ============================================================================

def blueprintToArchTraits (bp : ModelBlueprint) : ModelArchTraits :=
  let hasRec := bp.layers.any (fun l => l.mixerKind == .gdn || l.mixerKind == .gdp)
  let hasSparse := bp.layers.any (fun l => l.mixerKind == .qsa || l.mixerKind == .dsa)
  let hasSwa := bp.layers.any (fun l => l.mixerKind == .swa)
  let hasFull := bp.layers.any (fun l => l.mixerKind == .gqaFull)
  let hasPle := bp.layers.any (fun l => l.pleMemory.isSome)
  let firstMoe := bp.layers.findSome? (fun l =>
    match l.ffnKind with
    | .routedMoe n k => some (n, k)
    | _ => none)
  let (isMoe, nExp, topK) := match firstMoe with
    | some (n, k) => (true, n, k)
    | none => (false, 0, 0)
  { numLayers := bp.layers.length
    hasRecurrentMixer := hasRec
    hasSparseTopkAttn := hasSparse
    hasSlidingWindowAttn := hasSwa
    hasFullGlobalGqa := hasFull
    residual := bp.residualTrait
    isRoutedMoe := isMoe
    numExperts := nExp
    topKExperts := topK
    vocabSize := bp.vocabSize
    hasPleEngram := hasPle
    hasNativeMtp := bp.hasNativeMtp
    hasDFlash2 := bp.hasDFlash2
    totalWeightBytes := bp.totalWeightBytes }

-- ============================================================================
-- 5. Core Soundness, Rollback Reversibility & Gate 5 Negative Control Theorems
-- ============================================================================

theorem muse_glimmer_blueprint_sound_1529 : BlueprintSound museGlimmerBlueprint1529 := by
  unfold BlueprintSound; decide

theorem dory2_blueprint_sound_1529 : BlueprintSound dory2Blueprint1529 := by
  unfold BlueprintSound; decide

theorem qwen4_blueprint_sound_1529 : BlueprintSound qwen4Blueprint1529 := by
  unfold BlueprintSound; decide

theorem muse_glimmer_blueprint_matches_opt_synthesis_1529 :
    blueprintToArchTraits museGlimmerBlueprint1529 = archTraitsOf .museGlimmer := by
  decide

theorem dory2_blueprint_matches_opt_synthesis_1529 :
    blueprintToArchTraits dory2Blueprint1529 = archTraitsOf .dory2 := by
  decide

theorem muse_glimmer_vram_admissible_pro4500_1529 :
    blueprintVramAdmissible museGlimmerBlueprint1529 1 (32 * 1024 * 1024 * 1024) = true := by
  decide

theorem dory2_vram_admissible_rtx5070ti_1529 :
    blueprintVramAdmissible dory2Blueprint1529 4 (16 * 1024 * 1024 * 1024) = true := by
  decide

/-- Rollback reversibility (`0-ULP` position inverse): advancing by `nDraft` and rolling back
    `nDraft` restores the exact pre-verify position `pos`. -/
theorem rollback_commit_inverse_1529 (pos nDraft : Nat) :
    (pos + nDraft) - nDraft = pos := by
  omega

/-- Partial acceptance reversibility: verifying `nDraft` tokens and keeping `nAcc <= nDraft`
    leaves position `pos + nAcc` identically to committing `nAcc` tokens directly. -/
theorem rollback_partial_accept_1529 (pos nDraft nAcc : Nat) (hLe : nAcc ≤ nDraft) :
    (pos + nDraft) - (nDraft - nAcc) = pos + nAcc := by
  omega

-- Gate 5 Compile-Time Negative Controls (Constructive Rejection of Malformed Blueprints)
def badDimMismatchBlueprint1529 : ModelBlueprint :=
  { museGlimmerBlueprint1529 with
    head := mkHeadContract 4096 202752 .nvfp4 }

def badSmemCliffBlueprint1529 : ModelBlueprint :=
  let badMixer : BlockContract :=
    { mkSwaContract 6656 1024 .nvfp4 with smemBytes := blueprintSm120Smem64kMax1529 + 1 }
  let badLayer : LayerSpec :=
    { mixerKind := .swa, mixer := badMixer, ffnKind := .denseSwiglu
      ffn := mkDenseFfnContract 6656 .nvfp4, residualStreams := 1, pleMemory := none }
  { museGlimmerBlueprint1529 with layers := [badLayer] }

def badGridYBlueprint1529 : ModelBlueprint :=
  let badMixer : BlockContract :=
    { mkSwaContract 6656 1024 .nvfp4 with maxGridY := blueprintCudaMaxGridY1529 + 1 }
  let badLayer : LayerSpec :=
    { mixerKind := .swa, mixer := badMixer, ffnKind := .denseSwiglu
      ffn := mkDenseFfnContract 6656 .nvfp4, residualStreams := 1, pleMemory := none }
  { museGlimmerBlueprint1529 with layers := [badLayer] }

def badResidualStreamBlueprint1529 : ModelBlueprint :=
  let badLayer : LayerSpec :=
    { mixerKind := .swa, mixer := mkSwaContract 6656 1024 .nvfp4
      ffnKind := .denseSwiglu, ffn := mkDenseFfnContract 6656 .nvfp4
      residualStreams := 4, pleMemory := none }
  { museGlimmerBlueprint1529 with layers := [badLayer] }

theorem neg_control_dim_mismatch_rejected_1529 :
    layerChainWellTyped badDimMismatchBlueprint1529 = false := by
  decide

theorem neg_control_smem_cliff_rejected_1529 :
    layerChainWellTyped badSmemCliffBlueprint1529 = false := by
  decide

theorem neg_control_grid_y_rejected_1529 :
    layerChainWellTyped badGridYBlueprint1529 = false := by
  decide

theorem neg_control_residual_mismatch_rejected_1529 :
    layerChainWellTyped badResidualStreamBlueprint1529 = false := by
  decide

theorem neg_control_vram_overbudget_rejected_1529 :
    blueprintVramAdmissible museGlimmerBlueprint1529 1 1024 = false := by
  decide

-- ============================================================================
-- 6. LowRustIR Runtime Validators (One-Way Codegen into `generated_low_ir.rs`)
-- ============================================================================

def blueprintCliffAdmitSpec (smemBytes maxGridY : Nat) : Bool :=
  decide (smemBytes ≤ blueprintSm120Smem64kMax1529) &&
  decide (maxGridY ≤ blueprintCudaMaxGridY1529)

def blueprintVramAdmitSpec (weightBytes perSlotBytes maxSlots usableBytes : Nat) : Bool :=
  decide (weightBytes + maxSlots * perSlotBytes ≤ usableBytes)

def blueprintLayerDimOkSpec (inDim outDim hiddenDim : Nat) : Bool :=
  decide (0 < hiddenDim) && decide (inDim = hiddenDim) && decide (outDim = hiddenDim)

def blueprintRollbackPosSpec (pos nDrop : Nat) : Nat :=
  pos - nDrop

def irBlueprintCliffAdmit1529Expr : BoolExpr :=
  .and
    (.le (.var "smem_bytes") (.lit blueprintSm120Smem64kMax1529))
    (.le (.var "max_grid_y") (.lit blueprintCudaMaxGridY1529))

def irBlueprintVramAdmit1529Expr : BoolExpr :=
  .le
    (.satAdd (.var "weight_bytes") (.satMul (.var "max_slots") (.var "per_slot_bytes")))
    (.var "usable_bytes")

def irBlueprintLayerDimOk1529Expr : BoolExpr :=
  .and
    (.and (.lt (.lit 0) (.var "hidden_dim")) (.eq (.var "in_dim") (.var "hidden_dim")))
    (.eq (.var "out_dim") (.var "hidden_dim"))

def irBlueprintRollbackPos1529Expr : U64Expr :=
  .satSub (.var "pos") (.var "n_drop")

theorem irBlueprintCliffAdmit1529_sound (smemBytes maxGridY : Nat) :
    evalBool
      { u64Val := fun k =>
          if k == "smem_bytes" then smemBytes
          else if k == "max_grid_y" then maxGridY
          else 0
        boolVal := fun _ => false }
      irBlueprintCliffAdmit1529Expr =
    blueprintCliffAdmitSpec smemBytes maxGridY := by
  dsimp only [irBlueprintCliffAdmit1529Expr, blueprintCliffAdmitSpec,
    blueprintSm120Smem64kMax1529, blueprintCudaMaxGridY1529]
  simp [evalBool, evalU64,
    Nat.min_eq_right (by decide : 65536 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 65535 ≤ u64MaxNat)]
  rfl

theorem irBlueprintVramAdmit1529_sound
    (weightBytes perSlotBytes maxSlots usableBytes : Nat)
    (hMulNoOv : maxSlots * perSlotBytes ≤ u64MaxNat)
    (hAddNoOv : weightBytes + maxSlots * perSlotBytes ≤ u64MaxNat) :
    evalBool
      { u64Val := fun k =>
          if k == "weight_bytes" then weightBytes
          else if k == "per_slot_bytes" then perSlotBytes
          else if k == "max_slots" then maxSlots
          else if k == "usable_bytes" then usableBytes
          else 0
        boolVal := fun _ => false }
      irBlueprintVramAdmit1529Expr =
    blueprintVramAdmitSpec weightBytes perSlotBytes maxSlots usableBytes := by
  dsimp only [irBlueprintVramAdmit1529Expr, blueprintVramAdmitSpec]
  simp [evalBool, evalU64, satAdd64, satMul64,
    Nat.min_eq_right hMulNoOv, Nat.min_eq_right hAddNoOv]

theorem irBlueprintLayerDimOk1529_sound (inDim outDim hiddenDim : Nat) :
    evalBool
      { u64Val := fun k =>
          if k == "in_dim" then inDim
          else if k == "out_dim" then outDim
          else if k == "hidden_dim" then hiddenDim
          else 0
        boolVal := fun _ => false }
      irBlueprintLayerDimOk1529Expr =
    blueprintLayerDimOkSpec inDim outDim hiddenDim := by
  dsimp only [irBlueprintLayerDimOk1529Expr, blueprintLayerDimOkSpec]
  simp [evalBool, evalU64, Nat.min_eq_right (by decide : 0 ≤ u64MaxNat)]

theorem irBlueprintRollbackPos1529_sound (pos nDrop : Nat) :
    evalU64
      { u64Val := fun k =>
          if k == "pos" then pos
          else if k == "n_drop" then nDrop
          else 0
        boolVal := fun _ => false }
      irBlueprintRollbackPos1529Expr =
    blueprintRollbackPosSpec pos nDrop := by
  dsimp only [irBlueprintRollbackPos1529Expr, blueprintRollbackPosSpec]
  simp [evalU64]

def modelBlueprint1529Fns : List FnDecl :=
  [ { name := "blueprint_cliff_admit_1529_ir"
      doc := "Issue #1529: True iff block SMEM (<= 65,536 B) and max grid.y (<= 65,535) respect Blackwell sm_120 cliffs."
      params := [("smem_bytes", .u64), ("max_grid_y", .u64)]
      body := .retBool irBlueprintCliffAdmit1529Expr }
  , { name := "blueprint_vram_admit_1529_ir"
      doc := "Issue #1529: True iff blueprint weights + max_slots * per_slot_state_bytes fit within usable VRAM bytes."
      params := [("weight_bytes", .u64), ("per_slot_bytes", .u64), ("max_slots", .u64), ("usable_bytes", .u64)]
      body := .retBool irBlueprintVramAdmit1529Expr }
  , { name := "blueprint_layer_dim_ok_1529_ir"
      doc := "Issue #1529: True iff hidden_dim > 0 and block (in_dim, out_dim) both equal hidden_dim."
      params := [("in_dim", .u64), ("out_dim", .u64), ("hidden_dim", .u64)]
      body := .retBool irBlueprintLayerDimOk1529Expr }
  , { name := "blueprint_rollback_pos_1529_ir"
      doc := "Issue #1529: Exact saturating rollback position pos - n_drop for 0-ULP speculative verify recovery."
      params := [("pos", .u64), ("n_drop", .u64)]
      body := .retU64 irBlueprintRollbackPos1529Expr }
  ]

end LeanSonic.Proofs.ModelBlueprint
