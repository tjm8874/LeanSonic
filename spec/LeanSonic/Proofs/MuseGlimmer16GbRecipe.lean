/-
  LeanSonic — Muse-Glimmer-1.5 16 GB GPU Recipe SSOT (`#1293`)
  ============================================================================
  Formalizes Plan A for running `Muse-Glimmer-1.5-30B-NVFP4` + `5L DFlash-2`
  + `BasinKV` (host-RAM KV offload) at 100% `0-ULP` parity on 16 GB Blackwell
  GPUs (`RTX 5070 Ti 16 GB`, ~15.0–15.4 GiB usable VRAM) with ZERO overhead
  on >= 24 GB GPUs:
    1. Exact per-layer unified `128x4`-swizzled byte budget (`272,203,776 B`).
    2. Double-buffered async H2D staging (`2` GPU slots) & strict adjacent
       layer slot disjointness (`slot(l) != slot(l + 1)`).
    3. Dynamic VRAM-based `mg_16gb_auto_resident_layers_1293_ir` planner:
       - Returns `52` (all resident, `0` staging slots) on 32 GB / 72 GB GPUs.
       - Returns `42` (`10` offloaded + `2` staging = `44` layer-equivalents)
         on 16 GB `RTX 5070 Ti`, keeping peak VRAM `<= 14.6 GiB` including
         `DFlash-2` + `BasinKV` + scratch + CUDA context.
    4. Host-Mapped `embed_tokens` (`-721 MiB`), Host-Mapped `DFlash-2`
       codebooks (`-197 MiB`), and Host-Mapped `BasinKV` prefill staging
       (`0 B` GPU VRAM spike up to 128K context).
-/

import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR
import LeanSonic.Proofs.MuseGlimmer

namespace LeanSonic.Proofs.MuseGlimmer16GbRecipe

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.LowRustIR
open LeanSonic.Proofs.MuseGlimmer

-- ============================================================================
-- 1. Exact Per-Layer Unified NVFP4 Byte Accounting & 16 GB Budget Constants
-- ============================================================================

def mgLayerQkvgBytes1293 : Nat := (8704 * 6656 / 2) + (8704 * 6656 / 16)
def mgLayerOProjBytes1293 : Nat := (6656 * 4096 / 2) + (6656 * 4096 / 16)
def mgLayerMlpGuBytes1293 : Nat := (39936 * 6656 / 2) + (39936 * 6656 / 16)
def mgLayerMlpDownBytes1293 : Nat := (6656 * 19968 / 2) + (6656 * 19968 / 16)

def mgLayerUnifiedBytes1293 : Nat :=
  mgLayerQkvgBytes1293 + mgLayerOProjBytes1293 + mgLayerMlpGuBytes1293 + mgLayerMlpDownBytes1293

def mgOffloadStagingSlots1293 : Nat := 2
def mg16GbTierThresholdBytes1293 : Nat := 20 * 1024 * 1024 * 1024
def mg16GbReserveBytes1293 : Nat := 3072 * 1024 * 1024

theorem mg_16gb_layer_bytes_exact_1293 :
    mgLayerUnifiedBytes1293 = 272203776 ∧
    52 * mgLayerUnifiedBytes1293 = 14154596352 ∧
    (42 + mgOffloadStagingSlots1293) * mgLayerUnifiedBytes1293 = 11976966144 ∧
    (52 - (42 + mgOffloadStagingSlots1293)) * mgLayerUnifiedBytes1293 = 2177630208 := by
  decide

/-- 16 GB `RTX 5070 Ti` full Plan A VRAM budget proof (`#1293`):
    `42` resident + `2` staging (`11.15 GiB`) + `lm_head` (`0.78 GiB`) +
    `DFlash-2` unified/host-mapped (`1.55 GiB`) + `BasinKV W=2048` (`0.13 GiB`) +
    scratch (`0.29 GiB`) + CUDA context (`0.42 GiB`) <= `15,400 MiB` (`15.04 GiB`). -/
theorem mg_16gb_rtx5070ti_budget_fits_1293 :
    let layersAndStage := (42 + mgOffloadStagingSlots1293) * mgLayerUnifiedBytes1293
    let lmHeadBytes := 840542208
    let df2UnifiedMappedBytes := 1663000000
    let basinKvBytes := 136314880
    let scratchBytes := 304087040
    let cudaCtxBytes := 450887680
    layersAndStage + lmHeadBytes + df2UnifiedMappedBytes + basinKvBytes + scratchBytes + cudaCtxBytes
      ≤ 15400 * 1024 * 1024 := by
  decide

-- ============================================================================
-- 2. LowRustIR Planners for Auto Resident Layers, Double-Buffer Slot & 16 GB Mode
-- ============================================================================

/-- Auto-computes `resident_layers ∈ [0..total_layers]` from available GPU VRAM (`#1293`).
    When all `total_layers` fit with `reserve_bytes`, returns `total_layers` (`0` staging slots).
    Otherwise reserves `2` staging slots (`2 * layer_bytes`) so async double-buffered H2D
    offload never overflows VRAM. -/
def irMg16GbAutoResidentLayers1293Expr : U64Expr :=
  .ite
    (.le (.satAdd (.satMul (.var "total_layers") (.var "layer_bytes")) (.var "reserve_bytes"))
         (.var "free_bytes"))
    (.var "total_layers")
    (.letU64 "need_fixed" (.satAdd (.var "reserve_bytes") (.satMul (.lit 2) (.var "layer_bytes")))
      (.ite (.le (.var "free_bytes") (.var "need_fixed"))
        (.lit 0)
        (.letU64 "avail" (.satSub (.var "free_bytes") (.var "need_fixed"))
          (.letU64 "fit" (.div (.var "avail") (.var "layer_bytes"))
            (.ite (.lt (.var "fit") (.var "total_layers")) (.var "fit") (.var "total_layers"))))))

def irMg16GbAutoResidentLayers1293Fn : FnDecl :=
  { name := "mg_16gb_auto_resident_layers_1293_ir"
    doc := "SSOT #1293: computes resident Muse-Glimmer layers from free VRAM (52 on >=24GB, ~42 on 16GB with 2 staging slots)."
    params :=
      [ ("free_bytes", .u64)
      , ("layer_bytes", .u64)
      , ("reserve_bytes", .u64)
      , ("total_layers", .u64) ]
    body := .retU64 irMg16GbAutoResidentLayers1293Expr }

/-- Double-buffer staging slot index (`0` or `1`) for offloaded layer `layer_idx >= resident_layers`. -/
def irMgOffloadStageSlot1293Expr : U64Expr :=
  .mod (.satSub (.var "layer_idx") (.var "resident_layers")) (.lit 2)

def irMgOffloadStageSlot1293Fn : FnDecl :=
  { name := "mg_offload_stage_slot_1293_ir"
    doc := "SSOT #1293: maps offloaded layer index >= resident_layers to double-buffer staging slot 0 or 1."
    params := [ ("layer_idx", .u64), ("resident_layers", .u64) ]
    body := .retU64 irMgOffloadStageSlot1293Expr }

/-- Enables Host-Mapped embeddings/codebooks & Host-Mapped BasinKV staging on 16 GB GPUs or explicit recipe mode. -/
def irMgUseHostMapped16Gb1293Expr : BoolExpr :=
  .or (.var "force_recipe")
    (.or (.lt (.var "total_vram_bytes") (.lit mg16GbTierThresholdBytes1293))
      (.lt (.var "resident_layers") (.lit mgNumLayers)))

def irMgUseHostMapped16Gb1293Fn : FnDecl :=
  { name := "mg_use_host_mapped_16gb_1293_ir"
    doc := "SSOT #1293: enables Host-Mapped embed/codebooks & BasinKV staging on <20 GiB GPUs or when offloading."
    params :=
      [ ("total_vram_bytes", .u64)
      , ("force_recipe", .bool)
      , ("resident_layers", .u64) ]
    body := .retBool irMgUseHostMapped16Gb1293Expr }

-- ============================================================================
-- 3. Soundness Theorems (Double-Buffer Disjointness & Tier Admission)
-- ============================================================================

/-- Adjacent offloaded layers ALWAYS map to distinct double-buffer staging slots (`0` vs `1`),
    preventing H2D prefetch of layer `l + 1` from aliasing compute on layer `l` (`#1293`). -/
theorem mg_offload_double_buf_adjacent_disjoint_1293
    (resident l : Nat) (hGe : resident ≤ l) :
    let d := l - resident
    d % 2 ≠ (d + 1) % 2 ∧ l + 1 = resident + (d + 1) := by
  dsimp only
  omega

/-- Concrete tier verification (`#1293`):
    - On 32 GB GPU (`31,000 MiB` free after `lm_head`): returns `52` (zero offload, `0` staging).
    - On 16 GB `RTX 5070 Ti` (`14,500 MiB` free after `lm_head`): returns `42` (`10` offloaded + `2` staging). -/
theorem mg_16gb_auto_resident_tier_cases_1293 :
    evalU64
      { u64Val := fun s => match s with
          | "free_bytes" => 31000 * 1024 * 1024
          | "layer_bytes" => mgLayerUnifiedBytes1293
          | "reserve_bytes" => mg16GbReserveBytes1293
          | "total_layers" => 52
          | _ => 0
        boolVal := fun _ => false }
      irMg16GbAutoResidentLayers1293Expr = 52 ∧
    evalU64
      { u64Val := fun s => match s with
          | "free_bytes" => 14500 * 1024 * 1024
          | "layer_bytes" => mgLayerUnifiedBytes1293
          | "reserve_bytes" => mg16GbReserveBytes1293
          | "total_layers" => 52
          | _ => 0
        boolVal := fun _ => false }
      irMg16GbAutoResidentLayers1293Expr = 42 := by
  decide

def museGlimmer16GbRecipeFns : List FnDecl :=
  [ irMg16GbAutoResidentLayers1293Fn
  , irMgOffloadStageSlot1293Fn
  , irMgUseHostMapped16Gb1293Fn ]

end LeanSonic.Proofs.MuseGlimmer16GbRecipe
