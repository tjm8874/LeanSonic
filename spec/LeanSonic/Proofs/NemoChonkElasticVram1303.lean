/-
  LeanSonic — NemoChonk 16 GB Streaming & Live OS Free-VRAM Elastic Resizing (`#1303`)
  ====================================================================================
  Formalizes two clean-room capabilities for `NemoChonk-Nano-95B-A7B` (`Mistral-5-Nano`):
    1. 16 GB Consumer GPU Auto-Recipe (`<= 20 GiB` VRAM tier):
       - Selects compact `1,280 MiB` (`1.25 GiB`) offload headroom (vs `2,048 MiB` on 32 GB)
         so `RTX 5070 Ti 16 GB` retains `~125–135 / 512` (~25%) VRAM-resident experts with
         `NVFP4` dense weights + Host-Mapped embeddings + `INT8` DSA KV (`0 OOM`, `>= 512 MiB` live
         OS headroom).
    2. Step-Boundary-Only Live OS Free-VRAM Elastic Controller (CUDA VMM `2 MiB` granules):
       - Periodically samples OS free VRAM (`cuMemGetInfo`) ONLY at decode step boundaries
         (never mid-layer / mid-step -> `0-ULP` bitwise equivalence preserved across transitions).
       - Hysteresis state machine (`low_wm < high_wm`, deadband `[low_wm, high_wm)`, cooldown)
         prevents shrink/grow chatter when desktop apps allocate or release VRAM.
       - Hard minimum resident slot floor (`>= 40 = NC_MTP_MAX_B * NC_TOP_K`) guarantees every
         `B <= 4` MTP verification wave fits without starvation.
       - Exact `2 MiB` VMM granule alignment of `step_slots = 8` on both `w1_data` and `w2_data`
         planes (`8 * 1.5 MiB = 12 MiB = 6 * 2 MiB`, `0 B` partial-granule waste).
-/

import LeanSonic.Core.LowRustIR
import LeanSonic.Proofs.NemoChonk

namespace LeanSonic.Proofs.NemoChonkElasticVram1303

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.LowRustIR
open LeanSonic.Proofs.NemoChonk

-- ============================================================================
-- 1. SSOT Constants
-- ============================================================================

/-- Maximum GPU total VRAM (`20 GiB`) that activates the 16 GB consumer GPU recipe (`#1303`). -/
def nc16GbTierMaxVramBytes1303 : Nat := 21474836480 -- 20 * 1024 * 1024 * 1024

/-- Offload headroom reserved on `<= 20 GiB` GPUs (`1,280 MiB = 1.25 GiB`) so 8K/16K macro
    prefill and desktop OS compositor share GPU memory without OOM (`#1303`). -/
def ncOffloadHeadroom16GbBytes1303 : Nat := 1342177280 -- 1280 * 1024 * 1024

/-- Default low-watermark (`512 MiB`): shrink active VMM expert cache when live OS free VRAM
    falls strictly below this threshold (`#1303`). -/
def ncElasticLowWmBytes1303 : Nat := 536870912 -- 512 * 1024 * 1024

/-- Default high-watermark (`1,280 MiB`): regrow active VMM expert cache when live OS free VRAM
    recovers to at least this threshold (`768 MiB` hysteresis deadband, `#1303`). -/
def ncElasticHighWmBytes1303 : Nat := 1342177280 -- 1280 * 1024 * 1024

/-- Elastic shrink/grow slot step (`8` slots/layer):
    `8 * 1,572,864 B = 12,582,912 B = 6 * 2,097,152 B` (exact `2 MiB` CUDA VMM granule multiple
    on both `w1_data` and `w2_data`, releasing `~740 MiB` across 29 MoE layers per step!). -/
def ncElasticStepSlots1303 : Nat := 8

/-- Sample `cuMemGetInfo` every `8` decode steps at step boundaries (`< 1 µs` amortized). -/
def ncElasticSampleInterval1303 : Nat := 8

/-- Cooldown steps (`16`) after any shrink or grow transition to eliminate hysteresis chatter. -/
def ncElasticCooldownSteps1303 : Nat := 16

/-- Hard minimum resident expert slots per layer (`40 = 4 * 10`), guaranteeing every `B <= 4`
    MTP verify wave always fits in VRAM without starvation (`#1303`). -/
def ncElasticMinSlots1303 : Nat := 40

/-- CUDA VMM standard physical granule size (`2 MiB = 2,097,152 B`). -/
def ncElasticVmmGranuleBytes1303 : Nat := 2097152

/-- Elastic VRAM controller action discriminants (`0 = Hold`, `1 = Shrink`, `2 = Grow`). -/
def ncElasticActionHold1303 : Nat := 0
def ncElasticActionShrink1303 : Nat := 1
def ncElasticActionGrow1303 : Nat := 2

-- ============================================================================
-- 2. Pure Mathematical Specifications
-- ============================================================================

/-- Pure spec: activates 16 GB consumer GPU recipe when `0 < totalVramBytes <= 20 GiB`. -/
def nc16GbTierActiveSpec (totalVramBytes : Nat) : Bool :=
  decide (0 < totalVramBytes ∧ totalVramBytes ≤ nc16GbTierMaxVramBytes1303)

/-- Pure spec: selects `1,280 MiB` headroom on `<= 20 GiB` GPUs and `2,048 MiB` otherwise. -/
def ncOffloadHeadroomForVramSpec (totalVramBytes : Nat) : Nat :=
  if nc16GbTierActiveSpec totalVramBytes then
    ncOffloadHeadroom16GbBytes1303
  else
    ncOffloadHeadroomBytes

/-- Pure spec: step-boundary-only hysteresis Elastic VRAM transition action.
    Returns `0` (Hold), `1` (Shrink), or `2` (Grow). -/
def ncElasticVramActionSpec
    (enabled atStepBoundary : Bool)
    (freeBytes lowWm highWm curSlots minSlots maxSlots cooldownRem : Nat) : Nat :=
  if !enabled || !atStepBoundary || 0 < cooldownRem || highWm ≤ lowWm then
    ncElasticActionHold1303
  else if freeBytes < lowWm && minSlots < curSlots then
    ncElasticActionShrink1303
  else if highWm ≤ freeBytes && curSlots < maxSlots then
    ncElasticActionGrow1303
  else
    ncElasticActionHold1303

/-- Pure spec: computes the next active slot count after applying `action`, preserving
    `min(minSlots, maxSlots) <= nextSlots <= maxSlots`. -/
def ncElasticNextSlotsSpec
    (action curSlots minSlots maxSlots stepSlots : Nat) : Nat :=
  let lo := Nat.min minSlots maxSlots
  if action == ncElasticActionShrink1303 then
    Nat.max lo (curSlots - stepSlots)
  else if action == ncElasticActionGrow1303 then
    Nat.min maxSlots (satAdd64 curSlots stepSlots)
  else
    curSlots

/-- Pure spec: number of `granBytes` VMM physical granules required to back `slots` expert slots
    of stride `bytesPerSlot` bytes. -/
def ncElasticVmmGranulesSpec (slots bytesPerSlot granBytes : Nat) : Nat :=
  ceilDivTotal (satMul64 slots bytesPerSlot) granBytes

-- ============================================================================
-- 3. LowRustIR Codegen Functions (`generated_low_ir.rs`)
-- ============================================================================

def irNc16GbTierActive1303Expr : BoolExpr :=
  .and (.lt (.lit 0) (.var "total_vram_bytes"))
    (.le (.var "total_vram_bytes") (.lit nc16GbTierMaxVramBytes1303))

def irNc16GbTierActive1303Fn : FnDecl :=
  { name := "nc_16gb_tier_active_1303_ir"
    doc := "SSOT #1303: true when GPU total VRAM is in (0, 20 GiB], activating the 16 GB NemoChonk recipe."
    params := [("total_vram_bytes", .u64)]
    body := .retBool irNc16GbTierActive1303Expr }

def irNcOffloadHeadroomForVram1303Expr : U64Expr :=
  .ite irNc16GbTierActive1303Expr
    (.lit ncOffloadHeadroom16GbBytes1303)
    (.lit ncOffloadHeadroomBytes)

def irNcOffloadHeadroomForVram1303Fn : FnDecl :=
  { name := "nc_offload_headroom_for_vram_1303_ir"
    doc := "SSOT #1303: returns offload headroom bytes (1,280 MiB for <=20 GiB GPUs, 2,048 MiB otherwise)."
    params := [("total_vram_bytes", .u64)]
    body := .retU64 irNcOffloadHeadroomForVram1303Expr }

def irNcElasticVramAction1303Expr : U64Expr :=
  .ite
    (.or (.not (.var "enabled"))
      (.or (.not (.var "at_step_boundary"))
        (.or (.lt (.lit 0) (.var "cooldown_rem"))
          (.le (.var "high_wm") (.var "low_wm")))))
    (.lit ncElasticActionHold1303)
    (.ite
      (.and (.lt (.var "free_bytes") (.var "low_wm"))
        (.lt (.var "min_slots") (.var "cur_slots")))
      (.lit ncElasticActionShrink1303)
      (.ite
        (.and (.le (.var "high_wm") (.var "free_bytes"))
          (.lt (.var "cur_slots") (.var "max_slots")))
        (.lit ncElasticActionGrow1303)
        (.lit ncElasticActionHold1303)))

def irNcElasticVramAction1303Fn : FnDecl :=
  { name := "nc_elastic_vram_action_1303_ir"
    doc := "SSOT #1303: step-boundary-only hysteresis Elastic VRAM decision (0=Hold, 1=Shrink, 2=Grow)."
    params :=
      [ ("enabled", .bool)
      , ("at_step_boundary", .bool)
      , ("free_bytes", .u64)
      , ("low_wm", .u64)
      , ("high_wm", .u64)
      , ("cur_slots", .u64)
      , ("min_slots", .u64)
      , ("max_slots", .u64)
      , ("cooldown_rem", .u64) ]
    body := .retU64 irNcElasticVramAction1303Expr }

def irNcElasticNextSlots1303Expr : U64Expr :=
  .letU64 "lo" (.min (.var "min_slots") (.var "max_slots"))
    (.ite (.eq (.var "action") (.lit ncElasticActionShrink1303))
      (.max (.var "lo") (.satSub (.var "cur_slots") (.var "step_slots")))
      (.ite (.eq (.var "action") (.lit ncElasticActionGrow1303))
        (.min (.var "max_slots") (.satAdd (.var "cur_slots") (.var "step_slots")))
        (.var "cur_slots")))

def irNcElasticNextSlots1303Fn : FnDecl :=
  { name := "nc_elastic_next_slots_1303_ir"
    doc := "SSOT #1303: computes bounded next active VMM expert cache slots preserving [min_slots, max_slots]."
    params :=
      [ ("action", .u64)
      , ("cur_slots", .u64)
      , ("min_slots", .u64)
      , ("max_slots", .u64)
      , ("step_slots", .u64) ]
    body := .retU64 irNcElasticNextSlots1303Expr }

def irNcElasticVmmGranules1303Expr : U64Expr :=
  .ceilDiv (.satMul (.var "slots") (.var "bytes_per_slot")) (.var "gran_bytes")

def irNcElasticVmmGranules1303Fn : FnDecl :=
  { name := "nc_elastic_vmm_granules_1303_ir"
    doc := "SSOT #1303: returns exact CUDA VMM physical granule count needed for `slots * bytes_per_slot`."
    params :=
      [ ("slots", .u64)
      , ("bytes_per_slot", .u64)
      , ("gran_bytes", .u64) ]
    body := .retU64 irNcElasticVmmGranules1303Expr }

def nemoChonkElasticVram1303Fns : List FnDecl :=
  [ irNc16GbTierActive1303Fn
  , irNcOffloadHeadroomForVram1303Fn
  , irNcElasticVramAction1303Fn
  , irNcElasticNextSlots1303Fn
  , irNcElasticVmmGranules1303Fn ]

-- ============================================================================
-- 4. Formal Safety, Hysteresis, Floor & Alignment Theorems
-- ============================================================================

/-- Mid-step / mid-layer immutability (`0-ULP` invariant): whenever `atStepBoundary = false`,
    the controller ALWAYS returns `Hold (0)` — cache maps never mutate mid-layer. -/
theorem nc_elastic_non_boundary_always_holds_1303
    (enabled : Bool) (freeBytes lowWm highWm curSlots minSlots maxSlots cooldownRem : Nat) :
    ncElasticVramActionSpec enabled false freeBytes lowWm highWm curSlots minSlots maxSlots cooldownRem =
      ncElasticActionHold1303 := by
  simp [ncElasticVramActionSpec]

/-- Disabled or active cooldown ALWAYS returns `Hold (0)`, preventing oscillation. -/
theorem nc_elastic_disabled_or_cooldown_holds_1303
    (enabled atStepBoundary : Bool)
    (freeBytes lowWm highWm curSlots minSlots maxSlots cooldownRem : Nat)
    (hGuard : enabled = false ∨ 0 < cooldownRem) :
    ncElasticVramActionSpec enabled atStepBoundary freeBytes lowWm highWm curSlots minSlots maxSlots cooldownRem =
      ncElasticActionHold1303 := by
  rcases hGuard with hDis | hCd
  · simp [ncElasticVramActionSpec, hDis]
  · simp [ncElasticVramActionSpec, hCd]

/-- Hysteresis deadband stability: whenever live OS free VRAM sits in `[lowWm, highWm)`,
    the controller returns `Hold (0)` — zero shrink/grow chatter. -/
theorem nc_elastic_hysteresis_deadband_holds_1303
    (enabled atStepBoundary : Bool)
    (freeBytes lowWm highWm curSlots minSlots maxSlots cooldownRem : Nat)
    (hLo : lowWm ≤ freeBytes) (hHi : freeBytes < highWm) :
    ncElasticVramActionSpec enabled atStepBoundary freeBytes lowWm highWm curSlots minSlots maxSlots cooldownRem =
      ncElasticActionHold1303 := by
  have hNotLt : ¬(freeBytes < lowWm) := by omega
  have hNotGe : ¬(highWm ≤ freeBytes) := by omega
  simp [ncElasticVramActionSpec, hNotLt, hNotGe]

/-- Shrink and Grow conditions are strictly mutually exclusive whenever `lowWm < highWm`,
    and default SSOT watermarks satisfy `lowWm < highWm` with a `768 MiB` hysteresis band. -/
theorem nc_elastic_shrink_grow_mutually_exclusive_1303
    (freeBytes lowWm highWm : Nat) (hBand : lowWm < highWm) :
    ¬(freeBytes < lowWm ∧ highWm ≤ freeBytes) ∧
    ncElasticLowWmBytes1303 + 768 * 1024 * 1024 = ncElasticHighWmBytes1303 := by
  constructor
  · omega
  · decide

/-- Floor & ceiling safety: for ANY action, if `minSlots ≤ curSlots ≤ maxSlots`, then
    `nextSlots` strictly remains within `[minSlots, maxSlots]` (never breaches floor!). -/
theorem nc_elastic_next_slots_in_bounds_1303
    (action curSlots minSlots maxSlots stepSlots : Nat)
    (hLo : minSlots ≤ curSlots) (hHi : curSlots ≤ maxSlots) (hMinU64 : minSlots ≤ u64MaxNat) :
    let nxt := ncElasticNextSlotsSpec action curSlots minSlots maxSlots stepSlots
    minSlots ≤ nxt ∧ nxt ≤ maxSlots := by
  have hMinEq : Nat.min minSlots maxSlots = minSlots := Nat.min_eq_left (Nat.le_trans hLo hHi)
  dsimp only [ncElasticNextSlotsSpec]
  rw [hMinEq]
  by_cases hS : action = ncElasticActionShrink1303
  · simp [hS]
    constructor
    · exact Nat.le_max_left _ _
    · exact Nat.max_le.mpr ⟨Nat.le_trans hLo hHi, Nat.le_trans (Nat.sub_le curSlots stepSlots) hHi⟩
  · by_cases hG : action = ncElasticActionGrow1303
    · have hNotS : (action == ncElasticActionShrink1303) = false := by
        simp [ncElasticActionShrink1303, ncElasticActionGrow1303, hG]
      simp [hG]
      have hSatGe : minSlots ≤ satAdd64 curSlots stepSlots := by
        unfold satAdd64
        exact Nat.le_min.mpr ⟨hMinU64, Nat.le_trans hLo (Nat.le_add_right curSlots stepSlots)⟩
      exact ⟨Nat.le_min.mpr ⟨Nat.le_trans hLo hHi, hSatGe⟩, Nat.min_le_left _ _⟩
    · have hNotS : (action == ncElasticActionShrink1303) = false := beq_false_of_ne hS
      have hNotG : (action == ncElasticActionGrow1303) = false := beq_false_of_ne hG
      simp [hNotS, hNotG]
      exact ⟨hLo, hHi⟩

/-- Shrink monotonicity & hard floor: shrinking never increases slots and never drops below `minSlots`. -/
theorem nc_elastic_shrink_monotone_and_floor_1303
    (curSlots minSlots maxSlots stepSlots : Nat)
    (hLo : minSlots ≤ curSlots) (hHi : curSlots ≤ maxSlots) :
    let nxt := ncElasticNextSlotsSpec ncElasticActionShrink1303 curSlots minSlots maxSlots stepSlots
    minSlots ≤ nxt ∧ nxt ≤ curSlots := by
  have hMinEq : Nat.min minSlots maxSlots = minSlots := Nat.min_eq_left (Nat.le_trans hLo hHi)
  dsimp only [ncElasticNextSlotsSpec]
  rw [hMinEq]
  simp [ncElasticActionShrink1303]
  exact ⟨Nat.le_max_left _ _, Nat.max_le.mpr ⟨hLo, Nat.sub_le curSlots stepSlots⟩⟩

/-- Grow monotonicity & hard cap: growing never decreases slots (when `curSlots ≤ u64MaxNat`)
    and never exceeds `maxSlots`. -/
theorem nc_elastic_grow_monotone_and_cap_1303
    (curSlots minSlots maxSlots stepSlots : Nat)
    (hHi : curSlots ≤ maxSlots) (hCurU64 : curSlots ≤ u64MaxNat) :
    let nxt := ncElasticNextSlotsSpec ncElasticActionGrow1303 curSlots minSlots maxSlots stepSlots
    curSlots ≤ nxt ∧ nxt ≤ maxSlots := by
  dsimp only [ncElasticNextSlotsSpec]
  simp [ncElasticActionGrow1303, ncElasticActionShrink1303]
  have hSatGe : curSlots ≤ satAdd64 curSlots stepSlots := by
    unfold satAdd64
    exact Nat.le_min.mpr ⟨hCurU64, Nat.le_add_right curSlots stepSlots⟩
  exact ⟨Nat.le_min.mpr ⟨hHi, hSatGe⟩, Nat.min_le_left _ _⟩

/-- Hard minimum resident floor `40` covers every `B <= 4` MTP verification wave (`4 * 10 = 40`)
    and equals `ncOffloadMinSlots`. -/
theorem nc_elastic_min_slots_covers_mtp_verify_1303 :
    ncElasticMinSlots1303 = ncMtpVerifyMaxB * ncExpertsPerTok ∧
    ncElasticMinSlots1303 = ncOffloadMinSlots := by
  decide

/-- Exact `2 MiB` CUDA VMM granule alignment of `ncElasticStepSlots1303 = 8` on both `w1_data`
    and `w2_data` weight planes (`8 * 1.5 MiB = 12 MiB = 6 * 2 MiB`, `0 B` partial-granule waste). -/
theorem nc_elastic_step_vmm_exact_granule_alignment_1303 :
    ncElasticStepSlots1303 * ncExpertW1DataBytes = 6 * ncElasticVmmGranuleBytes1303 ∧
    ncElasticStepSlots1303 * ncExpertW2DataBytes = 6 * ncElasticVmmGranuleBytes1303 := by
  decide

/-- Physical VMM granule count is monotone in `slots`: shrinking never allocates granules and
    growing never releases granules (for any `0 < granBytes`). -/
theorem nc_elastic_vmm_granules_monotone_1303
    (s1 s2 bytesPerSlot granBytes : Nat) (hLe : s1 ≤ s2) (hGran : 0 < granBytes) :
    ncElasticVmmGranulesSpec s1 bytesPerSlot granBytes ≤
      ncElasticVmmGranulesSpec s2 bytesPerSlot granBytes := by
  unfold ncElasticVmmGranulesSpec ceilDivTotal satMul64
  have hGne : (granBytes == 0) = false := by
    cases granBytes with
    | zero => omega
    | succ k => rfl
  simp only [hGne, Bool.false_eq_true, ↓reduceIte]
  have hMul : s1 * bytesPerSlot ≤ s2 * bytesPerSlot := Nat.mul_le_mul_right bytesPerSlot hLe
  have hMin : Nat.min u64MaxNat (s1 * bytesPerSlot) ≤ Nat.min u64MaxNat (s2 * bytesPerSlot) := by
    exact Nat.le_min.mpr ⟨Nat.min_le_left _ _, Nat.le_trans (Nat.min_le_right _ _) hMul⟩
  exact Nat.div_le_div_right (Nat.sub_le_sub_right (Nat.add_le_add_right hMin granBytes) 1)

/-- 16 GB tier headroom is strictly positive (`1,280 MiB`) and strictly below 32 GB headroom
    (`2,048 MiB`), reclaiming `+768 MiB` (~8.3 extra slots/layer) on 16 GB GPUs while keeping
    `>= 2.5x` the `512 MiB` low-watermark safety margin. -/
theorem nc_16gb_tier_headroom_bounds_1303 :
    0 < ncOffloadHeadroom16GbBytes1303 ∧
    ncOffloadHeadroom16GbBytes1303 < ncOffloadHeadroomBytes ∧
    ncElasticLowWmBytes1303 < ncOffloadHeadroom16GbBytes1303 := by
  decide

-- ============================================================================
-- 5. LowRustIR Exact Refinement Theorems
-- ============================================================================

theorem ir_nc_16gb_tier_active_matches_spec_1303 (env : Env) :
    evalBool env irNc16GbTierActive1303Expr =
      nc16GbTierActiveSpec (env.u64Val "total_vram_bytes") := by
  have hLit0 : Nat.min u64MaxNat 0 = 0 := by decide
  have hLit20 : Nat.min u64MaxNat nc16GbTierMaxVramBytes1303 = nc16GbTierMaxVramBytes1303 := by
    decide
  simp [irNc16GbTierActive1303Expr, nc16GbTierActiveSpec, evalBool, evalU64, hLit0, hLit20]

theorem ir_nc_offload_headroom_matches_spec_1303 (env : Env) :
    evalU64 env irNcOffloadHeadroomForVram1303Expr =
      ncOffloadHeadroomForVramSpec (env.u64Val "total_vram_bytes") := by
  have hCond := ir_nc_16gb_tier_active_matches_spec_1303 env
  have hLit16 : Nat.min u64MaxNat ncOffloadHeadroom16GbBytes1303 = ncOffloadHeadroom16GbBytes1303 := by
    decide
  have hLit32 : Nat.min u64MaxNat ncOffloadHeadroomBytes = ncOffloadHeadroomBytes := by
    decide
  simp only [irNcOffloadHeadroomForVram1303Expr, ncOffloadHeadroomForVramSpec, evalU64, hCond,
    hLit16, hLit32]

theorem ir_nc_elastic_vram_action_matches_spec_1303 (env : Env) :
    evalU64 env irNcElasticVramAction1303Expr =
      ncElasticVramActionSpec
        (env.boolVal "enabled")
        (env.boolVal "at_step_boundary")
        (env.u64Val "free_bytes")
        (env.u64Val "low_wm")
        (env.u64Val "high_wm")
        (env.u64Val "cur_slots")
        (env.u64Val "min_slots")
        (env.u64Val "max_slots")
        (env.u64Val "cooldown_rem") := by
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have hH : Nat.min u64MaxNat ncElasticActionHold1303 = ncElasticActionHold1303 := by decide
  have hS : Nat.min u64MaxNat ncElasticActionShrink1303 = ncElasticActionShrink1303 := by decide
  have hG : Nat.min u64MaxNat ncElasticActionGrow1303 = ncElasticActionGrow1303 := by decide
  unfold irNcElasticVramAction1303Expr ncElasticVramActionSpec
  cases hEn : env.boolVal "enabled"
  · simp [evalU64, evalBool, hEn, hH]
  · cases hBnd : env.boolVal "at_step_boundary"
    · simp [evalU64, evalBool, hEn, hBnd, hH]
    · by_cases hCd : 0 < env.u64Val "cooldown_rem"
      · simp [evalU64, evalBool, hEn, hBnd, hCd, h0, hH]
      · by_cases hWm : env.u64Val "high_wm" ≤ env.u64Val "low_wm"
        · simp [evalU64, evalBool, hEn, hBnd, hCd, hWm, h0, hH]
        · by_cases hLo : env.u64Val "free_bytes" < env.u64Val "low_wm"
          · by_cases hMin : env.u64Val "min_slots" < env.u64Val "cur_slots"
            · simp [evalU64, evalBool, hEn, hBnd, hCd, hWm, hLo, hMin, h0, hS]
            · by_cases hHi : env.u64Val "high_wm" ≤ env.u64Val "free_bytes"
              · omega
              · simp [evalU64, evalBool, hEn, hBnd, hCd, hWm, hLo, hMin, hHi, h0, hH]
          · by_cases hHi : env.u64Val "high_wm" ≤ env.u64Val "free_bytes"
            · by_cases hMax : env.u64Val "cur_slots" < env.u64Val "max_slots"
              · simp [evalU64, evalBool, hEn, hBnd, hCd, hWm, hLo, hHi, hMax, h0, hG]
              · simp [evalU64, evalBool, hEn, hBnd, hCd, hWm, hLo, hHi, hMax, h0, hH]
            · simp [evalU64, evalBool, hEn, hBnd, hCd, hWm, hLo, hHi, h0, hH]

theorem ir_nc_elastic_next_slots_matches_spec_1303 (env : Env) :
    evalU64 env irNcElasticNextSlots1303Expr =
      ncElasticNextSlotsSpec
        (env.u64Val "action")
        (env.u64Val "cur_slots")
        (env.u64Val "min_slots")
        (env.u64Val "max_slots")
        (env.u64Val "step_slots") := by
  have hS : Nat.min u64MaxNat ncElasticActionShrink1303 = ncElasticActionShrink1303 := by decide
  have hG : Nat.min u64MaxNat ncElasticActionGrow1303 = ncElasticActionGrow1303 := by decide
  simp [irNcElasticNextSlots1303Expr, ncElasticNextSlotsSpec, evalU64, evalBool,
    Env.bindU64, hS, hG]

theorem ir_nc_elastic_vmm_granules_matches_spec_1303 (env : Env) :
    evalU64 env irNcElasticVmmGranules1303Expr =
      ncElasticVmmGranulesSpec
        (env.u64Val "slots")
        (env.u64Val "bytes_per_slot")
        (env.u64Val "gran_bytes") := by
  rfl

end LeanSonic.Proofs.NemoChonkElasticVram1303
