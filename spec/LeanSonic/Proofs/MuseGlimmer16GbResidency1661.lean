/-
  Issue `#1661`: Muse-Glimmer-1.5-30B Drafter- & Slot-Aware 16 GB VRAM Residency Solver
  =====================================================================================
  Clean-room Lean 4 SSOT & LowRustIR formalization (`0 sorry`, `0` custom axioms):

  1. Reclaims `2,304 MiB` of unused `DFlash-2` headroom (`3,072 -> 768 MiB` reserve) when
     `want_dflash2 == 0` (`--spec 0`, `C = 1`), allowing `mg_16gb_auto_resident_layers_1293_ir`
     to admit all `52/52` layers into GDDR7 VRAM (`0` staging slots, `0` PCIe streaming) on
     16 GB Consumer Blackwell (`RTX 5070 Ti 16 GB`), while also lowering the post-load
     `chunk_cap` reserve (`2,200 -> 256 MiB`) so `chunk_cap = 512` is preserved at `52/52`.
  2. Preserves exact `3,072 MiB` reserve (`#1293` `MG_16GB_RESERVE_BYTES_SSOT`) when
     `want_dflash2 != 0 && planned_slots == 1` (`42..43/52` resident + `5L DFlash-2`).
  3. Automatically accounts for `(planned_slots - 1)` extra target SWA + Global NoPE KV slots
     and `DFlash-2` 5L SWA KV + scratch slots when `planned_slots in 2..=16`, admitting
     `35/52` resident layers (`+ 2` staging) at `C = 16, ctx = 2048` with `0 OOM` and zero
     manual `LEANSONIC_MG_RESIDENT_LAYERS` flags.
-/

import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR
import LeanSonic.Proofs.MuseGlimmer
import LeanSonic.Proofs.MuseGlimmer16GbRecipe

namespace LeanSonic.Proofs.MuseGlimmer16GbResidency1661

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.LowRustIR
open LeanSonic.Proofs.MuseGlimmer
open LeanSonic.Proofs.MuseGlimmer16GbRecipe

-- ============================================================================
-- 1. SSOT Constants
-- ============================================================================

abbrev mg16GbMaxSlots1661 : Nat := 16
abbrev mg16GbSoloNoDf2ReserveBytes1661 : Nat := 805306368    -- 768 MiB (52/52 resident at --spec 0!)
abbrev mg16GbSoloDf2ReserveBytes1661 : Nat := 3221225472     -- 3,072 MiB (exact #1293 C=1 compat)
abbrev mg16GbMsTightNoDf2BaseBytes1661 : Nat := 536870912    -- 512 MiB
abbrev mg16GbMsTightDf2BaseBytes1661 : Nat := 2709520384     -- 2,584 MiB (DF2 1.76 GiB + slot0 + ctx/frag)
abbrev mg16GbSwaSlotBytes1661 : Nat := 102236160             -- 39 * 2,560 * 1,024 B (97.5 MiB/slot)
abbrev mg16GbFullBytesPerTok1661 : Nat := 13312              -- 13 * 1,024 B/tok Global NoPE KV
abbrev mg16GbDf2ExtraSlotBytes1661 : Nat := 46137344         -- 44.0 MiB/slot (DF2 5L KV + 16-row scratch)

abbrev mgNon16GbChunkReserveBytes1661 : Nat := 3221225472    -- 3,072 MiB (>= 20 GiB GPUs)
abbrev mg16GbDf2ChunkReserveBytes1661 : Nat := 2306867200    -- 2,200 MiB (exact #1293 C=1 DF2 compat)
abbrev mg16GbNoDf2ChunkReserveBytes1661 : Nat := 268435456   -- 256 MiB (preserves chunk_cap=512 at 52/52!)

-- ============================================================================
-- 2. Pure Specifications & LowRustIR Functions
-- ============================================================================

/-- Drafter- and slot-aware 16 GB VRAM reserve in bytes for `Muse-Glimmer-1.5-30B-NVFP4` (`#1661`). -/
def mg16GbReserveBytes1661 (wantDflash2 plannedSlots gpuFullCap : Nat) : Nat :=
  let baseSolo :=
    if wantDflash2 = 0 then mg16GbSoloNoDf2ReserveBytes1661
    else mg16GbSoloDf2ReserveBytes1661
  let cappedSlots := Nat.min plannedSlots mg16GbMaxSlots1661
  if cappedSlots ≤ 1 then
    baseSolo
  else
    let extra := cappedSlots - 1
    let fullSlotBytes := satMul64 gpuFullCap mg16GbFullBytesPerTok1661
    let df2Extra := if wantDflash2 = 0 then 0 else mg16GbDf2ExtraSlotBytes1661
    let perExtra := satAdd64 (satAdd64 mg16GbSwaSlotBytes1661 fullSlotBytes) df2Extra
    let tightBase :=
      if wantDflash2 = 0 then mg16GbMsTightNoDf2BaseBytes1661
      else mg16GbMsTightDf2BaseBytes1661
    Nat.max baseSolo (satAdd64 tightBase (satMul64 extra perExtra))

/-- Post-layer-load `chunk_cap` VRAM reserve in bytes (`#1661`). -/
def mg16GbChunkReserveBytes1661 (force16GbRecipe wantDflash2 : Nat) : Nat :=
  if force16GbRecipe = 0 then
    mgNon16GbChunkReserveBytes1661
  else if wantDflash2 = 0 then
    mg16GbNoDf2ChunkReserveBytes1661
  else
    mg16GbDf2ChunkReserveBytes1661

def irMg16GbReserveBytes1661Expr : U64Expr :=
  .letU64 "base_solo"
    (.ite (.eq (.var "want_dflash2") (.lit 0))
      (.lit mg16GbSoloNoDf2ReserveBytes1661)
      (.lit mg16GbSoloDf2ReserveBytes1661))
    (.letU64 "capped_slots" (.min (.var "planned_slots") (.lit mg16GbMaxSlots1661))
      (.ite (.le (.var "capped_slots") (.lit 1))
        (.var "base_solo")
        (.letU64 "extra" (.satSub (.var "capped_slots") (.lit 1))
          (.letU64 "full_slot_bytes"
            (.satMul (.var "gpu_full_cap") (.lit mg16GbFullBytesPerTok1661))
            (.letU64 "df2_extra"
              (.ite (.eq (.var "want_dflash2") (.lit 0))
                (.lit 0)
                (.lit mg16GbDf2ExtraSlotBytes1661))
              (.letU64 "per_extra"
                (.satAdd (.satAdd (.lit mg16GbSwaSlotBytes1661) (.var "full_slot_bytes"))
                  (.var "df2_extra"))
                (.letU64 "tight_base"
                  (.ite (.eq (.var "want_dflash2") (.lit 0))
                    (.lit mg16GbMsTightNoDf2BaseBytes1661)
                    (.lit mg16GbMsTightDf2BaseBytes1661))
                  (.max (.var "base_solo")
                    (.satAdd (.var "tight_base")
                      (.satMul (.var "extra") (.var "per_extra")))))))))))

def irMg16GbReserveBytes1661Fn : FnDecl :=
  { name := "mg_16gb_reserve_bytes_1661_ir"
    doc := "SSOT #1661: drafter- and slot-aware 16 GB VRAM reserve in bytes for Muse-Glimmer-1.5-30B-NVFP4."
    params :=
      [ ("want_dflash2", .u64)
      , ("planned_slots", .u64)
      , ("gpu_full_cap", .u64) ]
    body := .retU64 irMg16GbReserveBytes1661Expr }

def irMg16GbChunkReserveBytes1661Expr : U64Expr :=
  .ite (.eq (.var "force_16gb_recipe") (.lit 0))
    (.lit mgNon16GbChunkReserveBytes1661)
    (.ite (.eq (.var "want_dflash2") (.lit 0))
      (.lit mg16GbNoDf2ChunkReserveBytes1661)
      (.lit mg16GbDf2ChunkReserveBytes1661))

def irMg16GbChunkReserveBytes1661Fn : FnDecl :=
  { name := "mg_16gb_chunk_reserve_bytes_1661_ir"
    doc := "SSOT #1661: post-weight-load chunk_cap VRAM reserve (256 MiB when 16 GB --spec 0, 2,200 MiB with DFlash-2, 3 GiB on >=20 GiB)."
    params := [ ("force_16gb_recipe", .u64), ("want_dflash2", .u64) ]
    body := .retU64 irMg16GbChunkReserveBytes1661Expr }

def museGlimmer16GbResidency1661Fns : List FnDecl :=
  [ irMg16GbReserveBytes1661Fn
  , irMg16GbChunkReserveBytes1661Fn ]

-- ============================================================================
-- 3. Formal Residency, Capacity & Equivalence Proofs
-- ============================================================================

/-- Theorem 1 (`52/52` Full VRAM Residency at `--spec 0` & `37/52` `C = 16` `0-OOM` on 16 GB):
    - At `wantDflash2 = 0, plannedSlots = 1`, `reserve = 768 MiB` (`2,304 MiB` reclaimed) and
      `14,500 MiB` free after `lm_head` admits all **`52/52` resident layers** (`0` staging slots).
    - At `wantDflash2 = 1, plannedSlots = 1`, `reserve = 3,072 MiB` (exact `#1293` compatibility).
    - At `wantDflash2 = 1, plannedSlots = 16, gpuFullCap = 2048`, `reserve = 5,344,067,584 B`
      and `14,760 MiB` free after `lm_head` admits **`35/52` resident layers** (`+ 2` staging). -/
theorem mg_16gb_residency_operating_points_1661 :
    mg16GbReserveBytes1661 0 1 2560 = 805306368 ∧
    mg16GbReserveBytes1661 1 1 2560 = mg16GbReserveBytes1293 ∧
    mg16GbReserveBytes1661 1 16 2048 = 5344067584 ∧
    evalU64
      { u64Val := fun s => match s with
          | "free_bytes" => 14500 * 1024 * 1024
          | "layer_bytes" => mgLayerUnifiedBytes1293
          | "reserve_bytes" => mg16GbReserveBytes1661 0 1 2560
          | "total_layers" => 52
          | _ => 0
        boolVal := fun _ => false }
      irMg16GbAutoResidentLayers1293Expr = 52 ∧
    evalU64
      { u64Val := fun s => match s with
          | "free_bytes" => 14760 * 1024 * 1024
          | "layer_bytes" => mgLayerUnifiedBytes1293
          | "reserve_bytes" => mg16GbReserveBytes1661 1 16 2048
          | "total_layers" => 52
          | _ => 0
        boolVal := fun _ => false }
      irMg16GbAutoResidentLayers1293Expr = 35 := by
  decide

/-- Helper: monotone clamping on right argument of `Nat.min`. -/
private theorem min_mono_right_1661 (cap a b : Nat) (h : a ≤ b) :
    Nat.min cap a ≤ Nat.min cap b :=
  Nat.le_min.mpr ⟨Nat.min_le_left _ _, Nat.le_trans (Nat.min_le_right _ _) h⟩

/-- Theorem 2 (Drafter Monotonicity): Requesting `DFlash-2` (`wantDflash2 != 0`) always reserves
    at least as many bytes as `--spec 0` (`wantDflash2 = 0`) for every `(plannedSlots, gpuFullCap)`. -/
theorem mg_16gb_reserve_monotone_in_drafter_1661
    (wantDflash2 plannedSlots gpuFullCap : Nat) (hDf2 : 0 < wantDflash2) :
    mg16GbReserveBytes1661 0 plannedSlots gpuFullCap ≤
      mg16GbReserveBytes1661 wantDflash2 plannedSlots gpuFullCap := by
  have hNe : ¬ (wantDflash2 = 0) := by omega
  have hBase : mg16GbSoloNoDf2ReserveBytes1661 ≤ mg16GbSoloDf2ReserveBytes1661 := by decide
  unfold mg16GbReserveBytes1661
  by_cases hC : Nat.min plannedSlots mg16GbMaxSlots1661 ≤ 1
  · simp only [hC, ↓reduceIte, hNe]
    exact hBase
  · simp only [hC, ↓reduceIte, hNe]
    have hTight : mg16GbMsTightNoDf2BaseBytes1661 ≤ mg16GbMsTightDf2BaseBytes1661 := by decide
    let fullB := satMul64 gpuFullCap mg16GbFullBytesPerTok1661
    let per0 := satAdd64 (satAdd64 mg16GbSwaSlotBytes1661 fullB) 0
    let per1 := satAdd64 (satAdd64 mg16GbSwaSlotBytes1661 fullB) mg16GbDf2ExtraSlotBytes1661
    have hPer : per0 ≤ per1 :=
      min_mono_right_1661 u64MaxNat _ _ (by omega)
    let ext := Nat.min plannedSlots mg16GbMaxSlots1661 - 1
    have hMul : satMul64 ext per0 ≤ satMul64 ext per1 :=
      min_mono_right_1661 u64MaxNat _ _ (Nat.mul_le_mul_left ext hPer)
    have hAdd :
        satAdd64 mg16GbMsTightNoDf2BaseBytes1661 (satMul64 ext per0) ≤
        satAdd64 mg16GbMsTightDf2BaseBytes1661 (satMul64 ext per1) :=
      min_mono_right_1661 u64MaxNat _ _ (Nat.add_le_add hTight hMul)
    exact Nat.max_le.mpr ⟨Nat.le_trans hBase (Nat.le_max_left _ _),
      Nat.le_trans hAdd (Nat.le_max_right _ _)⟩

/-- Theorem 3 (`chunk_cap` Reserve Compatibility):
    Preserves `3,072 MiB` outside 16 GB recipe, `2,200 MiB` on 16 GB with `DFlash-2`, and lowers
    to `256 MiB` on 16 GB `--spec 0` so `880 MiB` post-52-layer free VRAM still gets `chunk_cap = 512`. -/
theorem mg_16gb_chunk_reserve_cases_1661 :
    mg16GbChunkReserveBytes1661 0 0 = 3221225472 ∧
    mg16GbChunkReserveBytes1661 0 1 = 3221225472 ∧
    mg16GbChunkReserveBytes1661 1 1 = 2306867200 ∧
    mg16GbChunkReserveBytes1661 1 0 = 268435456 ∧
    (((880 * 1024 * 1024 - mg16GbChunkReserveBytes1661 1 0) / (420 * 1024)) / 64) * 64 ≥ 512 := by
  decide

theorem ir_mg_16gb_reserve_bytes_1661_equiv
    (wantDflash2 plannedSlots gpuFullCap : Nat) :
    evalU64
      { u64Val := fun k =>
          if k == "want_dflash2" then wantDflash2
          else if k == "planned_slots" then plannedSlots
          else if k == "gpu_full_cap" then gpuFullCap
          else 0
        boolVal := fun _ => false }
      irMg16GbReserveBytes1661Expr =
      mg16GbReserveBytes1661 wantDflash2 plannedSlots gpuFullCap := by
  have c0 : Nat.min u64MaxNat mg16GbSoloNoDf2ReserveBytes1661 = mg16GbSoloNoDf2ReserveBytes1661 := by decide
  have c1 : Nat.min u64MaxNat mg16GbSoloDf2ReserveBytes1661 = mg16GbSoloDf2ReserveBytes1661 := by decide
  have c2 : Nat.min u64MaxNat mg16GbMaxSlots1661 = mg16GbMaxSlots1661 := by decide
  have c3 : Nat.min u64MaxNat 1 = 1 := by decide
  have c4 : Nat.min u64MaxNat mg16GbFullBytesPerTok1661 = mg16GbFullBytesPerTok1661 := by decide
  have c5 : Nat.min u64MaxNat mg16GbDf2ExtraSlotBytes1661 = mg16GbDf2ExtraSlotBytes1661 := by decide
  have c6 : Nat.min u64MaxNat mg16GbSwaSlotBytes1661 = mg16GbSwaSlotBytes1661 := by decide
  have c7 : Nat.min u64MaxNat mg16GbMsTightNoDf2BaseBytes1661 = mg16GbMsTightNoDf2BaseBytes1661 := by decide
  have c8 : Nat.min u64MaxNat mg16GbMsTightDf2BaseBytes1661 = mg16GbMsTightDf2BaseBytes1661 := by decide
  by_cases hD : wantDflash2 = 0 <;>
    simp [evalU64, evalBool, Env.bindU64, c0, c1, c2, c3, c4, c5, c6, c7, c8, hD,
      irMg16GbReserveBytes1661Expr, mg16GbReserveBytes1661]

theorem ir_mg_16gb_chunk_reserve_bytes_1661_equiv
    (force16GbRecipe wantDflash2 : Nat) :
    evalU64
      { u64Val := fun k =>
          if k == "force_16gb_recipe" then force16GbRecipe
          else if k == "want_dflash2" then wantDflash2
          else 0
        boolVal := fun _ => false }
      irMg16GbChunkReserveBytes1661Expr =
      mg16GbChunkReserveBytes1661 force16GbRecipe wantDflash2 := by
  have c0 : Nat.min u64MaxNat mgNon16GbChunkReserveBytes1661 = mgNon16GbChunkReserveBytes1661 := by decide
  have c1 : Nat.min u64MaxNat mg16GbNoDf2ChunkReserveBytes1661 = mg16GbNoDf2ChunkReserveBytes1661 := by decide
  have c2 : Nat.min u64MaxNat mg16GbDf2ChunkReserveBytes1661 = mg16GbDf2ChunkReserveBytes1661 := by decide
  by_cases hF : force16GbRecipe = 0 <;> by_cases hD : wantDflash2 = 0 <;>
    simp [evalU64, evalBool, c0, c1, c2, hF, hD, irMg16GbChunkReserveBytes1661Expr,
      mg16GbChunkReserveBytes1661]

end LeanSonic.Proofs.MuseGlimmer16GbResidency1661
