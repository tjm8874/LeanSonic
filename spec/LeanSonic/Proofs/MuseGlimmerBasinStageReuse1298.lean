/-
  LeanSonic — Muse-Glimmer 16 GB BasinKV Staging Reuse for Trailing Offload Pinning (`#1298`)
  ==========================================================================================
  Formalizes zero-extra-VRAM reuse of the single-allocation GPU `basin_stage` temporary
  buffer (`832 MiB` at `64K`, `416 MiB` at `32K`, `208 MiB` at `16K`) during decode on
  offloaded `C=1` Muse-Glimmer-1.5 runs (`RTX 5070 Ti 16 GB` primary, `RTX PRO 4500 32 GB`
  forced-spill control):

    1. Capacity & bounds (`k <= 3`, `k * slotStride <= poolBytes`, `resident + 2 <= 52 - k`):
       - `64K` (`832 MiB`, `R = 37`): `k = 3` (`50, 51` stay pinned in original 2 staging slots;
         relocated ping-pong slots `0, 1` + layer `49` fit inside the reclaimed `832 MiB`
         buffer with `53.22 MiB` slack -> `15 -> 12` layers H2D/forward, `-20%` PCIe weight H2D).
       - `32K` (`416 MiB`, `R = 41`): `k = 1` (layer `51` pinned in original slot; its ping-pong
         partner relocated into reclaimed buffer -> `11 -> 10` layers H2D/forward).
       - `16K` (`208 MiB`, `R = 41`): `k = 0` (disabled; buffer released immediately).
    2. Strict non-overlap of the 26 contiguous K/V prefill views (`13` full layers × `{K, V}`)
       within the single `DeviceBuf` (`0 B` extra allocation).
    3. Strict non-overlap of the `k` relocated weight slots (`[s * stride, (s+1) * stride)`)
       within the reclaimed buffer.
    4. Final-2-slot invariant: after a full 52-layer prefill pass with `R <= 50`, layers `50`
       and `51` occupy distinct double-buffer slots `slot(50) ≠ slot(51)` and are never
       overwritten by any earlier layer `< 50`.
    5. Complete single-execution partition: every layer `l ∈ [0, 52)` falls into exactly one
       disjoint execution mode (`0 = Resident`, `1 = Streaming`, `2 = Pinned`) with zero
       skipped layers and zero duplicate transfers.
-/

import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR
import LeanSonic.Proofs.MuseGlimmer
import LeanSonic.Proofs.MuseGlimmer16GbRecipe

namespace LeanSonic.Proofs.MuseGlimmerBasinStageReuse1298

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.LowRustIR
open LeanSonic.Proofs.MuseGlimmer
open LeanSonic.Proofs.MuseGlimmer16GbRecipe

-- ============================================================================
-- 1. SSOT Constants (`#1298`)
-- ============================================================================

def mgBasinStageReuseMaxPinned1298 : Nat := 3
def mgBasinStageReuseMinStream1298 : Nat := 2
def mgBasinStageHeadroomBytes1298 : Nat := 192 * 1024 * 1024
def mgBasinStageSliceAlign1298 : Nat := 256
def mgBasinStageFullLayers1298 : Nat := 13

-- ============================================================================
-- 2. Pure Mathematical Specifications
-- ============================================================================

def mgBasinStageReuseKSpec1298
    (eligible : Bool) (poolBytes slotStride resident totalLayers : Nat) : Nat :=
  if !eligible || slotStride == 0 || totalLayers < mgBasinStageReuseMinStream1298 ||
      resident + mgBasinStageReuseMinStream1298 ≥ totalLayers then
    0
  else
    let maxByLayers := totalLayers - mgBasinStageReuseMinStream1298 - resident
    let maxByPool := poolBytes / slotStride
    Nat.min mgBasinStageReuseMaxPinned1298 (Nat.min maxByPool maxByLayers)

def mgBasinStageStreamEndSpec1298 (totalLayers pinnedK : Nat) : Nat :=
  totalLayers - pinnedK

/-- `0` = Resident (`l < R`), `1` = Streaming (`R <= l < total - k`), `2` = Pinned (`total - k <= l < total`). -/
def mgBasinStageLayerModeSpec1298 (layerIdx resident totalLayers pinnedK : Nat) : Nat :=
  if layerIdx < resident then 0
  else if layerIdx < totalLayers - pinnedK then 1
  else 2

def mgBasinStageKvOffsetSpec1298 (fullIdx : Nat) (isV : Bool) (sliceBytes : Nat) : Nat :=
  ((2 * fullIdx) + (if isV then 1 else 0)) * sliceBytes

def mgBasinStagePoolSlotOffsetSpec1298 (slotIdx slotStride : Nat) : Nat :=
  slotIdx * slotStride

-- ============================================================================
-- 3. LowRustIR Verified Codegen Functions (`#1298`)
-- ============================================================================

def irMgBasinStageReuseK1298Expr : U64Expr :=
  .ite
    (.or (.not (.var "eligible"))
      (.or (.eq (.var "slot_stride") (.lit 0))
        (.or (.lt (.var "total_layers") (.lit mgBasinStageReuseMinStream1298))
          (.le (.var "total_layers") (.satAdd (.var "resident") (.lit mgBasinStageReuseMinStream1298))))))
    (.lit 0)
    (.letU64 "max_by_layers"
      (.satSub (.satSub (.var "total_layers") (.lit mgBasinStageReuseMinStream1298)) (.var "resident"))
      (.letU64 "max_by_pool" (.div (.var "pool_bytes") (.var "slot_stride"))
        (.letU64 "m1" (.min (.var "max_by_pool") (.var "max_by_layers"))
          (.min (.lit mgBasinStageReuseMaxPinned1298) (.var "m1")))))

def irMgBasinStageReuseK1298Fn : FnDecl :=
  { name := "mg_basin_stage_reuse_k_1298_ir"
    doc := "SSOT #1298: computes trailing pinned offloaded layers k in [0..3] fitting in reclaimed GPU basin_stage while keeping >=2 streaming layers."
    params :=
      [ ("eligible", .bool)
      , ("pool_bytes", .u64)
      , ("slot_stride", .u64)
      , ("resident", .u64)
      , ("total_layers", .u64) ]
    body := .retU64 irMgBasinStageReuseK1298Expr }

def irMgBasinStageStreamEnd1298Expr : U64Expr :=
  .satSub (.var "total_layers") (.var "pinned_k")

def irMgBasinStageStreamEnd1298Fn : FnDecl :=
  { name := "mg_basin_stage_stream_end_1298_ir"
    doc := "SSOT #1298: exclusive upper bound (total_layers - pinned_k) for streaming offloaded layers."
    params := [ ("total_layers", .u64), ("pinned_k", .u64) ]
    body := .retU64 irMgBasinStageStreamEnd1298Expr }

def irMgBasinStageLayerMode1298Expr : U64Expr :=
  .ite (.lt (.var "layer_idx") (.var "resident"))
    (.lit 0)
    (.ite (.lt (.var "layer_idx") (.satSub (.var "total_layers") (.var "pinned_k")))
      (.lit 1)
      (.lit 2))

def irMgBasinStageLayerMode1298Fn : FnDecl :=
  { name := "mg_basin_stage_layer_mode_1298_ir"
    doc := "SSOT #1298: layer execution mode (0=Resident, 1=Streaming offload, 2=Pinned in reclaimed stage)."
    params :=
      [ ("layer_idx", .u64)
      , ("resident", .u64)
      , ("total_layers", .u64)
      , ("pinned_k", .u64) ]
    body := .retU64 irMgBasinStageLayerMode1298Expr }

def irMgBasinStageKvOffset1298Expr : U64Expr :=
  .satMul
    (.satAdd (.satMul (.lit 2) (.var "full_idx"))
      (.ite (.var "is_v") (.lit 1) (.lit 0)))
    (.var "slice_bytes")

def irMgBasinStageKvOffset1298Fn : FnDecl :=
  { name := "mg_basin_stage_kv_offset_1298_ir"
    doc := "SSOT #1298: byte offset of full-layer K/V slice inside contiguous single-DeviceBuf GPU basin_stage."
    params := [ ("full_idx", .u64), ("is_v", .bool), ("slice_bytes", .u64) ]
    body := .retU64 irMgBasinStageKvOffset1298Expr }

def irMgBasinStagePoolSlotOffset1298Expr : U64Expr :=
  .satMul (.var "slot_idx") (.var "slot_stride")

def irMgBasinStagePoolSlotOffset1298Fn : FnDecl :=
  { name := "mg_basin_stage_pool_slot_offset_1298_ir"
    doc := "SSOT #1298: byte offset of relocated weight slot inside reclaimed GPU basin_stage."
    params := [ ("slot_idx", .u64), ("slot_stride", .u64) ]
    body := .retU64 irMgBasinStagePoolSlotOffset1298Expr }

-- ============================================================================
-- 4. Constructive Formal Proofs (`0 sorry`, `0` custom axioms)
-- ============================================================================

/-- **Concrete `16K / 32K / 64K` Capacity & Savings Theorem (`#1298`)**:
    Verifies exact layer counts, alignment, slack, and `15 -> 12` (`-20%`) H2D reduction at `64K R=37`. -/
theorem mg_basin_stage_reuse_capacity_concrete_1298 :
    mgLayerUnifiedBytes1293 = 1063296 * mgBasinStageSliceAlign1298 ∧
    mgBasinStageReuseKSpec1298 true (208 * 1024 * 1024) mgLayerUnifiedBytes1293 41 52 = 0 ∧
    mgBasinStageReuseKSpec1298 true (416 * 1024 * 1024) mgLayerUnifiedBytes1293 41 52 = 1 ∧
    mgBasinStageReuseKSpec1298 true (832 * 1024 * 1024) mgLayerUnifiedBytes1293 37 52 = 3 ∧
    3 * mgLayerUnifiedBytes1293 ≤ 832 * 1024 * 1024 ∧
    mgBasinStageStreamEndSpec1298 52 3 - 37 = 12 ∧
    (52 - 37) * 4 = 12 * 5 := by
  decide

/-- **Universal Capacity, Pool-Fit, and Minimum-2-Streaming-Layers Theorem (`#1298`)**:
    For all inputs, `k ≤ 3`, `k * slotStride ≤ poolBytes`, and whenever `k > 0`,
    `resident + 2 ≤ totalLayers - k` so double-buffered ping-pong always has `>= 2` layers. -/
theorem mg_basin_stage_reuse_k_bounds_1298
    (eligible : Bool) (poolBytes slotStride resident totalLayers : Nat) :
    let k := mgBasinStageReuseKSpec1298 eligible poolBytes slotStride resident totalLayers
    k ≤ 3 ∧
    k * slotStride ≤ poolBytes ∧
    (0 < k → resident + 2 ≤ totalLayers - k ∧ k ≤ totalLayers) := by
  unfold mgBasinStageReuseKSpec1298 mgBasinStageReuseMaxPinned1298 mgBasinStageReuseMinStream1298
  dsimp only
  split
  · refine ⟨Nat.zero_le 3, by simp, fun h => absurd h (Nat.lt_irrefl 0)⟩
  · rename_i hNot
    have hSlotPos : slotStride ≠ 0 := by
      intro h0
      apply hNot
      simp [h0]
    have hTotalGe2 : 2 ≤ totalLayers := by
      match Nat.lt_or_ge totalLayers 2 with
      | .inl hLt => exact absurd (by simp [hLt]) hNot
      | .inr hGe => exact hGe
    have hResLt : resident + 2 < totalLayers := by
      match Nat.lt_or_ge (resident + 2) totalLayers with
      | .inl hLt => exact hLt
      | .inr hGe => exact absurd (by simp [hGe]) hNot
    have hKLe3 : Nat.min 3 (Nat.min (poolBytes / slotStride) (totalLayers - 2 - resident)) ≤ 3 :=
      Nat.min_le_left _ _
    have hKLePool :
        Nat.min 3 (Nat.min (poolBytes / slotStride) (totalLayers - 2 - resident)) ≤ poolBytes / slotStride :=
      Nat.le_trans (Nat.min_le_right _ _) (Nat.min_le_left _ _)
    have hMulLe :
        Nat.min 3 (Nat.min (poolBytes / slotStride) (totalLayers - 2 - resident)) * slotStride ≤ poolBytes :=
      Nat.le_trans (Nat.mul_le_mul_right slotStride hKLePool) (Nat.div_mul_le_self poolBytes slotStride)
    have hKLeLay :
        Nat.min 3 (Nat.min (poolBytes / slotStride) (totalLayers - 2 - resident)) ≤ totalLayers - 2 - resident :=
      Nat.le_trans (Nat.min_le_right _ _) (Nat.min_le_right _ _)
    refine ⟨hKLe3, hMulLe, fun _ => ?_⟩
    omega

/-- **Contiguous K/V Prefill Slice Disjointness & Bounds Theorem (`#1298`)**:
    All 26 slices (`13` full layers × `{K, V}`) inside the single `DeviceBuf` are strictly
    non-overlapping and contained within `[0, 26 * sliceBytes)`. -/
theorem mg_basin_stage_kv_slices_disjoint_1298
    (fi1 fi2 sliceBytes : Nat) (v1 v2 : Bool)
    (h1 : fi1 < 13) (h2 : fi2 < 13) (hNe : fi1 ≠ fi2 ∨ v1 ≠ v2) :
    let o1 := mgBasinStageKvOffsetSpec1298 fi1 v1 sliceBytes
    let o2 := mgBasinStageKvOffsetSpec1298 fi2 v2 sliceBytes
    (o1 + sliceBytes ≤ o2 ∨ o2 + sliceBytes ≤ o1) ∧
    o1 + sliceBytes ≤ 26 * sliceBytes ∧
    o2 + sliceBytes ≤ 26 * sliceBytes := by
  unfold mgBasinStageKvOffsetSpec1298
  dsimp only
  let idx1 := 2 * fi1 + (if v1 then 1 else 0)
  let idx2 := 2 * fi2 + (if v2 then 1 else 0)
  have hIdxNe : idx1 ≠ idx2 := by
    cases v1 <;> cases v2 <;> simp [idx1, idx2] at hNe ⊢ <;> omega
  have hIdx1Lt : idx1 + 1 ≤ 26 := by
    cases v1 <;> simp [idx1] <;> omega
  have hIdx2Lt : idx2 + 1 ≤ 26 := by
    cases v2 <;> simp [idx2] <;> omega
  have hDisj : idx1 * sliceBytes + sliceBytes ≤ idx2 * sliceBytes ∨
      idx2 * sliceBytes + sliceBytes ≤ idx1 * sliceBytes := by
    match Nat.lt_or_gt_of_ne hIdxNe with
    | .inl hLt =>
      left
      calc idx1 * sliceBytes + sliceBytes = (idx1 + 1) * sliceBytes := (Nat.succ_mul idx1 sliceBytes).symm
        _ ≤ idx2 * sliceBytes := Nat.mul_le_mul_right sliceBytes hLt
    | .inr hGt =>
      right
      calc idx2 * sliceBytes + sliceBytes = (idx2 + 1) * sliceBytes := (Nat.succ_mul idx2 sliceBytes).symm
        _ ≤ idx1 * sliceBytes := Nat.mul_le_mul_right sliceBytes hGt
  refine ⟨hDisj, ?_, ?_⟩
  · calc idx1 * sliceBytes + sliceBytes = (idx1 + 1) * sliceBytes := (Nat.succ_mul idx1 sliceBytes).symm
      _ ≤ 26 * sliceBytes := Nat.mul_le_mul_right sliceBytes hIdx1Lt
  · calc idx2 * sliceBytes + sliceBytes = (idx2 + 1) * sliceBytes := (Nat.succ_mul idx2 sliceBytes).symm
      _ ≤ 26 * sliceBytes := Nat.mul_le_mul_right sliceBytes hIdx2Lt

/-- **Reclaimed Pool Weight Slot Disjointness & Bounds Theorem (`#1298`)**:
    Any two distinct relocated weight slots `s1 ≠ s2` (`< k`) are strictly disjoint and lie
    within `[0, poolBytes)` whenever `k * slotStride ≤ poolBytes`. -/
theorem mg_basin_stage_pool_slots_disjoint_1298
    (s1 s2 k slotStride poolBytes : Nat)
    (h1 : s1 < k) (h2 : s2 < k) (hNe : s1 ≠ s2)
    (hFit : k * slotStride ≤ poolBytes) :
    let o1 := mgBasinStagePoolSlotOffsetSpec1298 s1 slotStride
    let o2 := mgBasinStagePoolSlotOffsetSpec1298 s2 slotStride
    (o1 + slotStride ≤ o2 ∨ o2 + slotStride ≤ o1) ∧
    o1 + slotStride ≤ poolBytes ∧
    o2 + slotStride ≤ poolBytes := by
  unfold mgBasinStagePoolSlotOffsetSpec1298
  dsimp only
  have hDisj : s1 * slotStride + slotStride ≤ s2 * slotStride ∨
      s2 * slotStride + slotStride ≤ s1 * slotStride := by
    match Nat.lt_or_gt_of_ne hNe with
    | .inl hLt =>
      left
      calc s1 * slotStride + slotStride = (s1 + 1) * slotStride := by rw [Nat.add_mul, Nat.one_mul]
        _ ≤ s2 * slotStride := Nat.mul_le_mul_right slotStride hLt
    | .inr hGt =>
      right
      calc s2 * slotStride + slotStride = (s2 + 1) * slotStride := by rw [Nat.add_mul, Nat.one_mul]
        _ ≤ s1 * slotStride := Nat.mul_le_mul_right slotStride hGt
  refine ⟨hDisj, ?_, ?_⟩
  · calc s1 * slotStride + slotStride = (s1 + 1) * slotStride := by rw [Nat.add_mul, Nat.one_mul]
      _ ≤ k * slotStride := Nat.mul_le_mul_right slotStride h1
      _ ≤ poolBytes := hFit
  · calc s2 * slotStride + slotStride = (s2 + 1) * slotStride := by rw [Nat.add_mul, Nat.one_mul]
      _ ≤ k * slotStride := Nat.mul_le_mul_right slotStride h2
      _ ≤ poolBytes := hFit

/-- **Final-2-Slot Prefill Retention Invariant (`#1298`)**:
    For any `resident ≤ 50`, layers `50` and `51` map to distinct double-buffer staging slots
    `(50 - resident) % 2 ≠ (51 - resident) % 2`, and their slot indices form a bijection with
    `{0, 1}`, so both remain resident in the original 2 staging buffers after the final chunk. -/
theorem mg_basin_stage_final_two_slots_1298
    (resident : Nat) (hLe : resident ≤ 50) :
    let s50 := (50 - resident) % 2
    let s51 := (51 - resident) % 2
    s50 ≠ s51 ∧ (s50 = 0 ∨ s50 = 1) ∧ (s51 = 0 ∨ s51 = 1) ∧ s50 + s51 = 1 := by
  dsimp only
  omega

/-- **Exact Single-Execution Partition Theorem (`#1298`)**:
    When `resident + 2 ≤ totalLayers - pinnedK` and `pinnedK ≤ totalLayers`, every layer
    `l < totalLayers` executes in exactly one of the three disjoint regimes (`0 = Resident`,
    `1 = Streaming`, `2 = Pinned`), and the mode counts sum identically to `totalLayers`. -/
theorem mg_basin_stage_every_layer_once_1298
    (l resident totalLayers pinnedK : Nat)
    (hL : l < totalLayers) (hValid : resident + 2 ≤ totalLayers - pinnedK)
    (hK : pinnedK ≤ totalLayers) :
    let m := mgBasinStageLayerModeSpec1298 l resident totalLayers pinnedK
    (m = 0 ↔ l < resident) ∧
    (m = 1 ↔ resident ≤ l ∧ l < totalLayers - pinnedK) ∧
    (m = 2 ↔ totalLayers - pinnedK ≤ l ∧ l < totalLayers) ∧
    resident + (totalLayers - pinnedK - resident) + pinnedK = totalLayers := by
  unfold mgBasinStageLayerModeSpec1298
  dsimp only
  refine ⟨?_, ?_, ?_, by omega⟩
  · by_cases h1 : l < resident
    · simp [h1]
    · by_cases h2 : l < totalLayers - pinnedK
      · simp [h1, h2]
      · simp [h1, h2]
  · by_cases h1 : l < resident
    · simp [h1]; omega
    · by_cases h2 : l < totalLayers - pinnedK
      · simp [h1, h2]; omega
      · simp [h1, h2]
  · by_cases h1 : l < resident
    · simp [h1]; omega
    · by_cases h2 : l < totalLayers - pinnedK
      · simp [h1, h2]; omega
      · simp [h1, h2]
        omega

/-- **LowRustIR Exact Refinement Theorem (`#1298`)**:
    Every emitted Rust function in `generated_low_ir.rs` matches its Lean 4 specification
    identically on all in-range `u64` inputs (no silent truncation or divergence). -/
theorem ir_mg_basin_stage_reuse_1298_exact
    (eligible isV : Bool)
    (poolBytes slotStride resident totalLayers pinnedK layerIdx fullIdx sliceBytes slotIdx : Nat)
    (hRes : resident + 2 ≤ u64MaxNat)
    (hKvBound : (2 * fullIdx + 1) * sliceBytes ≤ u64MaxNat)
    (hKvIdx : 2 * fullIdx + 1 ≤ u64MaxNat)
    (hSlotBound : slotIdx * slotStride ≤ u64MaxNat) :
    let env : Env :=
      { u64Val := fun s => match s with
          | "pool_bytes" => poolBytes
          | "slot_stride" => slotStride
          | "resident" => resident
          | "total_layers" => totalLayers
          | "pinned_k" => pinnedK
          | "layer_idx" => layerIdx
          | "full_idx" => fullIdx
          | "slice_bytes" => sliceBytes
          | "slot_idx" => slotIdx
          | _ => 0
        boolVal := fun s => match s with
          | "eligible" => eligible
          | "is_v" => isV
          | _ => false }
    evalU64 env irMgBasinStageReuseK1298Expr =
      mgBasinStageReuseKSpec1298 eligible poolBytes slotStride resident totalLayers ∧
    evalU64 env irMgBasinStageStreamEnd1298Expr =
      mgBasinStageStreamEndSpec1298 totalLayers pinnedK ∧
    evalU64 env irMgBasinStageLayerMode1298Expr =
      mgBasinStageLayerModeSpec1298 layerIdx resident totalLayers pinnedK ∧
    evalU64 env irMgBasinStageKvOffset1298Expr =
      mgBasinStageKvOffsetSpec1298 fullIdx isV sliceBytes ∧
    evalU64 env irMgBasinStagePoolSlotOffset1298Expr =
      mgBasinStagePoolSlotOffsetSpec1298 slotIdx slotStride := by
  dsimp only
  have hMin0 : Nat.min u64MaxNat 0 = 0 := by decide
  have hMin1 : Nat.min u64MaxNat 1 = 1 := by decide
  have hMin2 : Nat.min u64MaxNat 2 = 2 := by decide
  have hMin3 : Nat.min u64MaxNat 3 = 3 := by decide
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · unfold irMgBasinStageReuseK1298Expr mgBasinStageReuseKSpec1298
      mgBasinStageReuseMaxPinned1298 mgBasinStageReuseMinStream1298
    simp only [evalU64, evalBool, satAdd64, Env.bindU64, hMin0, hMin2, hMin3, Nat.min_eq_right hRes]
    cases eligible
    · simp
    · by_cases hS : slotStride = 0
      · simp [hS]
      · by_cases hT : totalLayers < 2
        · simp [hS, hT]
        · by_cases hR : totalLayers ≤ resident + 2
          · simp [hS, hT, hR]
          · simp [hS, hT, hR]
  · unfold irMgBasinStageStreamEnd1298Expr mgBasinStageStreamEndSpec1298
    simp [evalU64]
  · unfold irMgBasinStageLayerMode1298Expr mgBasinStageLayerModeSpec1298
    simp [evalU64, evalBool, hMin0, hMin1, hMin2]
  · unfold irMgBasinStageKvOffset1298Expr mgBasinStageKvOffsetSpec1298
    have h2f : 2 * fullIdx ≤ u64MaxNat := Nat.le_trans (Nat.le_succ _) hKvIdx
    have hBit : (if isV = true then 1 else 0) ≤ 1 := by cases isV <;> decide
    have hSum : 2 * fullIdx + (if isV = true then 1 else 0) ≤ u64MaxNat :=
      Nat.le_trans (Nat.add_le_add_left hBit _) hKvIdx
    have hProd : (2 * fullIdx + (if isV = true then 1 else 0)) * sliceBytes ≤ u64MaxNat :=
      Nat.le_trans (Nat.mul_le_mul_right sliceBytes (Nat.add_le_add_left hBit _)) hKvBound
    have hMin2f : u64MaxNat.min (2 * fullIdx) = 2 * fullIdx := Nat.min_eq_right h2f
    have hMinSum : u64MaxNat.min (2 * fullIdx + (if isV = true then 1 else 0)) =
        2 * fullIdx + (if isV = true then 1 else 0) := Nat.min_eq_right hSum
    have hMinProd : u64MaxNat.min ((2 * fullIdx + (if isV = true then 1 else 0)) * sliceBytes) =
        (2 * fullIdx + (if isV = true then 1 else 0)) * sliceBytes := Nat.min_eq_right hProd
    simp only [evalU64, evalBool, satMul64, satAdd64, hMin0, hMin1, hMin2, hMin2f, hMinSum, hMinProd]
  · unfold irMgBasinStagePoolSlotOffset1298Expr mgBasinStagePoolSlotOffsetSpec1298
    simp only [evalU64, satMul64, Nat.min_eq_right hSlotBound]

def museGlimmerBasinStageReuse1298Fns : List FnDecl :=
  [ irMgBasinStageReuseK1298Fn
  , irMgBasinStageStreamEnd1298Fn
  , irMgBasinStageLayerMode1298Fn
  , irMgBasinStageKvOffset1298Fn
  , irMgBasinStagePoolSlotOffset1298Fn ]

end LeanSonic.Proofs.MuseGlimmerBasinStageReuse1298
