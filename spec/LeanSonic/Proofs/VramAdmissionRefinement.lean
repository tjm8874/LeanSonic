/-
  LeanSonic — Rust 64-bit `usize` Refinement Proofs for `vram_admission.rs` (Issue #637)
  ======================================================================================
  Bridges the AST-extracted 64-bit saturating Rust model (`VramAdmissionRustModel.lean`)
  with the unbounded `Nat` mathematical specification (`VramAdmission.lean`):

  Compile-time formal theorems (0 `sorry`, 0 `native_decide`, 0 custom `axiom`):
    1. `rust_kv_mode_supported_exact`               — exact boolean equivalence
    2. `rust_unembed_vram_bytes_exact`              — exact byte equivalence
    3. `rust_max_fit_layers_exact`                  — exact layer count equivalence
    4. `rust_kv_footprint_refines_nat_no_overflow`  — I1: exact equality whenever `kvFootprintBytes < 2^64`
    5. `rust_kv_footprint_saturates_to_u64_max`     — I2a: saturates to `usize::MAX` (`2^64 - 1`) on overflow
    6. `rust_plan_bytes_eq_min_u64_max`             — exact `min (planBytes ...) u64MaxNat` characterization
    7. `rust_solve_vram_plan_rejects_saturated_kv`  — I2b: saturated KV never admits when `freeVram < usize::MAX`
    8. `rust_solve_vram_plan_never_oom`             — 64-bit Rust solver never exceeds `freeVram` (even with saturation!)
    9. `rust_solve_vram_plan_refines_nat_no_overflow` — exact `AdmissionResult` equality when no intermediate overflows
-/

import LeanSonic.Proofs.VramAdmission
import LeanSonic.Proofs.CrossSkuPortability
import LeanSonic.Generated.VramAdmissionRustModel

namespace LeanSonic.Proofs.VramAdmissionRefinement

open LeanSonic.Proofs.VramAdmission
open LeanSonic.Proofs.CrossSkuPortability
open LeanSonic.Generated.VramAdmissionRustModel

private theorem nat_min_eq_left_of_le {a b : Nat} (h : a ≤ b) : Nat.min a b = a := by
  simp [h]

private theorem nat_min_eq_right_of_le {a b : Nat} (h : b ≤ a) : Nat.min a b = b := by
  simp only [Nat.min_def]
  split <;> omega

/-- `rustSaturatingAdd` equals `min (a + b) u64MaxNat`. -/
theorem rustSaturatingAdd_eq (a b : Nat) :
    rustSaturatingAdd a b = Nat.min (a + b) u64MaxNat := rfl

/-- `rustSaturatingAdd` absorbs `Nat.min _ u64MaxNat` on the left. -/
theorem rustSaturatingAdd_min_left (a b : Nat) :
    rustSaturatingAdd (Nat.min a u64MaxNat) b = Nat.min (a + b) u64MaxNat := by
  unfold rustSaturatingAdd
  simp only [Nat.min_def]
  repeat (first | split | omega)

/-- `rustSaturatingAdd` absorbs `Nat.min _ u64MaxNat` on the right. -/
theorem rustSaturatingAdd_min_right (a b : Nat) :
    rustSaturatingAdd a (Nat.min b u64MaxNat) = Nat.min (a + b) u64MaxNat := by
  unfold rustSaturatingAdd
  simp only [Nat.min_def]
  repeat (first | split | omega)

/-- `rustSaturatingMul (rustSaturatingMul a b) c = min (a * b * c) u64MaxNat`. -/
theorem rustSaturatingMul_assoc_min (a b c : Nat) :
    rustSaturatingMul (rustSaturatingMul a b) c = Nat.min (a * b * c) u64MaxNat := by
  unfold rustSaturatingMul
  by_cases hc : c = 0
  · subst hc; simp [Nat.min_def]
  · by_cases hab : a * b ≤ u64MaxNat
    · rw [nat_min_eq_left_of_le hab]
    · have hgt : u64MaxNat < a * b := Nat.lt_of_not_le hab
      rw [nat_min_eq_right_of_le (Nat.le_of_lt hgt)]
      have hc1 : 1 ≤ c := Nat.pos_of_ne_zero hc
      have h1 : u64MaxNat ≤ u64MaxNat * c := by
        simpa using Nat.mul_le_mul_left u64MaxNat hc1
      have h2 : u64MaxNat ≤ a * b * c :=
        Nat.le_trans h1 (Nat.mul_le_mul_right c (Nat.le_of_lt hgt))
      rw [nat_min_eq_right_of_le h1, nat_min_eq_right_of_le h2]

/-- Exact characterization of `rustKvFootprintBytes`: always `min (kvFootprintBytes ...) u64MaxNat`. -/
theorem rust_kv_footprint_eq_min (fp : ModelFootprint) (ctx nSeqs : Nat) (mode : KvMode) :
    rustKvFootprintBytes fp ctx nSeqs mode = Nat.min (kvFootprintBytes fp ctx nSeqs mode) u64MaxNat := by
  cases mode with
  | denseFp16 =>
    simp [rustKvFootprintBytes, kvFootprintBytes, rustSaturatingMul_assoc_min]
  | denseInt8 =>
    simp [rustKvFootprintBytes, kvFootprintBytes, rustSaturatingMul_assoc_min]
  | denseNvfp4 =>
    simp [rustKvFootprintBytes, kvFootprintBytes, rustSaturatingMul_assoc_min]
  | basinKv =>
    simp [rustKvFootprintBytes, kvFootprintBytes, rustSaturatingMul]

/-- **Theorem 1 (`rust_kv_mode_supported_exact`)**:
    Lowered Rust `kv_mode_supported` is identically equal to Lean `kvModeSupported`. -/
theorem rust_kv_mode_supported_exact (fp : ModelFootprint) (ctx nSeqs : Nat) (mode : KvMode) :
    rustKvModeSupported fp ctx nSeqs mode = kvModeSupported fp ctx nSeqs mode := by
  cases mode <;> rfl

/-- **Theorem 2 (`rust_unembed_vram_bytes_exact`)**:
    Lowered Rust `unembed_vram_bytes` is identically equal to Lean `unembedVramBytes`. -/
theorem rust_unembed_vram_bytes_exact (fp : ModelFootprint) (tier : UnembedTier) :
    rustUnembedVramBytes fp tier = unembedVramBytes fp tier := by
  cases tier <;> rfl

/-- **Theorem 3 (`rust_max_fit_layers_exact`)**:
    Lowered Rust `max_fit_layers` is identically equal to Lean `maxFitLayers`. -/
theorem rust_max_fit_layers_exact (expertLayers bytesPerLayer avail : Nat) :
    rustMaxFitLayers expertLayers bytesPerLayer avail =
      maxFitLayers expertLayers bytesPerLayer avail := by
  unfold rustMaxFitLayers maxFitLayers
  by_cases hb : bytesPerLayer == 0
  · simp [hb]
  · simp only [hb, Bool.false_eq_true, ↓reduceIte, Nat.min_def]
    split <;> split <;> omega

/-- **Theorem 4 (`rust_kv_footprint_refines_nat_no_overflow`, Issue #637 Invariant I1)**:
    Whenever `kvFootprintBytes fp ctx nSeqs mode < 2^64`, the 64-bit saturating Rust
    `kv_footprint_bytes` equals the unbounded Lean `Nat` specification exactly. -/
theorem rust_kv_footprint_refines_nat_no_overflow
    (fp : ModelFootprint) (ctx nSeqs : Nat) (mode : KvMode)
    (hNoOverflow : kvFootprintBytes fp ctx nSeqs mode < u64Mod) :
    rustKvFootprintBytes fp ctx nSeqs mode = kvFootprintBytes fp ctx nSeqs mode := by
  rw [rust_kv_footprint_eq_min]
  apply nat_min_eq_left_of_le
  unfold u64Mod u64MaxNat at *
  omega

/-- **Theorem 5 (`rust_kv_footprint_saturates_to_u64_max`, Issue #637 Invariant I2a)**:
    Whenever `kvFootprintBytes fp ctx nSeqs mode ≥ 2^64`, the 64-bit saturating Rust
    `kv_footprint_bytes` deterministically saturates to `usize::MAX` (`u64MaxNat`). -/
theorem rust_kv_footprint_saturates_to_u64_max
    (fp : ModelFootprint) (ctx nSeqs : Nat) (mode : KvMode)
    (hOverflow : u64Mod ≤ kvFootprintBytes fp ctx nSeqs mode) :
    rustKvFootprintBytes fp ctx nSeqs mode = u64MaxNat := by
  rw [rust_kv_footprint_eq_min]
  apply nat_min_eq_right_of_le
  unfold u64Mod u64MaxNat at *
  omega

/-- **Theorem 6 (`rust_plan_bytes_eq_min_u64_max`)**:
    Lowered Rust `plan_bytes` equals `min (planBytes ...) u64MaxNat` for all inputs. -/
theorem rust_plan_bytes_eq_min_u64_max
    (fp : ModelFootprint) (ctx nSeqs residentLayers : Nat)
    (tier : UnembedTier) (kvMode : KvMode) :
    rustPlanBytes fp ctx nSeqs residentLayers tier kvMode =
      Nat.min (planBytes fp ctx nSeqs residentLayers tier kvMode) u64MaxNat := by
  unfold rustPlanBytes planBytes
  dsimp only
  rw [rust_unembed_vram_bytes_exact, rust_kv_footprint_eq_min]
  unfold rustSaturatingMul
  rw [rustSaturatingAdd_min_right]
  rw [rustSaturatingAdd_min_left]
  rw [rustSaturatingAdd_min_right]
  rw [rustSaturatingAdd_min_left]
  rw [rustSaturatingAdd_min_left]
  simp only [Nat.min_def]
  repeat (first | split | omega)

/-- Helper: `baseNoUnembed + unembed` in `rustSolveVramPlan` equals `min (baseWithTier ...) u64MaxNat`. -/
theorem rust_base_with_tier_eq_min
    (fp : ModelFootprint) (ctx nSeqs : Nat) (tier : UnembedTier) (kvMode : KvMode) :
    rustSaturatingAdd
      (rustSaturatingAdd
        (rustSaturatingAdd
          (rustSaturatingAdd fp.fixedWeightsBytes (rustKvFootprintBytes fp ctx nSeqs kvMode))
          fp.peakScratchBytes)
        fp.reserveBytes)
      (rustUnembedVramBytes fp tier) =
    Nat.min (baseWithTier fp ctx nSeqs tier kvMode) u64MaxNat := by
  unfold baseWithTier
  rw [rust_unembed_vram_bytes_exact, rust_kv_footprint_eq_min]
  rw [rustSaturatingAdd_min_right]
  rw [rustSaturatingAdd_min_left]
  rw [rustSaturatingAdd_min_left]
  rw [rustSaturatingAdd_min_left]

/-- **Theorem 7 (`rust_solve_vram_plan_rejects_saturated_kv`, Issue #637 Invariant I2b)**:
    Whenever KV footprint overflows 64-bit (`kvFootprintBytes ≥ 2^64`) and `freeVram < usize::MAX`
    (true for every physical GPU), `rustSolveVramPlan` NEVER returns `.admitted`. -/
theorem rust_solve_vram_plan_rejects_saturated_kv
    (freeVram : Nat) (fp : ModelFootprint) (ctx nSeqs : Nat) (kvMode : KvMode)
    (hOverflow : u64Mod ≤ kvFootprintBytes fp ctx nSeqs kvMode)
    (hPhysGpu : freeVram < u64MaxNat) :
    ∀ plan, rustSolveVramPlan freeVram fp ctx nSeqs kvMode ≠ .admitted plan := by
  intro plan hAdmit
  unfold rustSolveVramPlan at hAdmit
  dsimp only at hAdmit
  cases hSup : rustKvModeSupported fp ctx nSeqs kvMode with
  | false =>
    simp [hSup] at hAdmit
  | true =>
    simp only [hSup, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hAdmit
    have hFull : rustPlanBytes fp ctx nSeqs fp.expertLayers .vram kvMode = u64MaxNat := by
      rw [rust_plan_bytes_eq_min_u64_max]
      apply nat_min_eq_right_of_le
      unfold planBytes u64Mod u64MaxNat at *
      omega
    have hNotFull : ¬ (rustPlanBytes fp ctx nSeqs fp.expertLayers .vram kvMode ≤ freeVram) := by
      omega
    simp only [hNotFull, ↓reduceIte] at hAdmit
    have hBase :
        rustSaturatingAdd
          (rustSaturatingAdd
            (rustSaturatingAdd
              (rustSaturatingAdd fp.fixedWeightsBytes (rustKvFootprintBytes fp ctx nSeqs kvMode))
              fp.peakScratchBytes)
            fp.reserveBytes)
          (rustUnembedVramBytes fp (fallbackUnembedTier fp)) = u64MaxNat := by
      rw [rust_base_with_tier_eq_min]
      apply nat_min_eq_right_of_le
      unfold baseWithTier u64Mod u64MaxNat at *
      omega
    have hNotBase :
        ¬ (rustSaturatingAdd
            (rustSaturatingAdd
              (rustSaturatingAdd
                (rustSaturatingAdd fp.fixedWeightsBytes (rustKvFootprintBytes fp ctx nSeqs kvMode))
                fp.peakScratchBytes)
              fp.reserveBytes)
            (rustUnembedVramBytes fp (fallbackUnembedTier fp)) ≤ freeVram) := by
      omega
    simp only [hNotBase, ↓reduceIte, reduceCtorEq] at hAdmit

/-- **Theorem 8 (`rust_solve_vram_plan_never_oom`)**:
    For ALL 64-bit inputs (including saturating boundary cases), any plan admitted by the
    lowered Rust `solve_vram_plan` satisfies `plan.totalUsedBytes ≤ freeVram`. -/
theorem rust_solve_vram_plan_never_oom
    (freeVram : Nat) (fp : ModelFootprint) (ctx nSeqs : Nat) (kvMode : KvMode)
    (plan : VramPlan)
    (hAdmit : rustSolveVramPlan freeVram fp ctx nSeqs kvMode = .admitted plan) :
    plan.totalUsedBytes ≤ freeVram := by
  unfold rustSolveVramPlan at hAdmit
  dsimp only at hAdmit
  cases hSup : rustKvModeSupported fp ctx nSeqs kvMode with
  | false =>
    simp [hSup] at hAdmit
  | true =>
    simp only [hSup, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hAdmit
    by_cases hFull : rustPlanBytes fp ctx nSeqs fp.expertLayers .vram kvMode ≤ freeVram
    · simp only [hFull, ↓reduceIte, AdmissionResult.admitted.injEq] at hAdmit
      subst hAdmit
      exact hFull
    · simp only [hFull, ↓reduceIte] at hAdmit
      have hBaseEq := rust_base_with_tier_eq_min fp ctx nSeqs (fallbackUnembedTier fp) kvMode
      rw [hBaseEq] at hAdmit
      by_cases hBase : Nat.min (baseWithTier fp ctx nSeqs (fallbackUnembedTier fp) kvMode) u64MaxNat ≤ freeVram
      · simp only [hBase, ↓reduceIte, AdmissionResult.admitted.injEq] at hAdmit
        subst hAdmit
        dsimp only
        rw [rust_plan_bytes_eq_min_u64_max, rust_max_fit_layers_exact]
        by_cases hCap : baseWithTier fp ctx nSeqs (fallbackUnembedTier fp) kvMode ≤ u64MaxNat
        · rw [nat_min_eq_left_of_le hCap] at hBase ⊢
          have hFit := maxFitLayers_mul_le fp.expertLayers fp.bytesPerExpertLayer
            (freeVram - baseWithTier fp ctx nSeqs (fallbackUnembedTier fp) kvMode)
          have hLe : planBytes fp ctx nSeqs
              (maxFitLayers fp.expertLayers fp.bytesPerExpertLayer
                (freeVram - baseWithTier fp ctx nSeqs (fallbackUnembedTier fp) kvMode))
              (fallbackUnembedTier fp) kvMode ≤ freeVram := by
            unfold planBytes baseWithTier at *
            omega
          exact Nat.le_trans (Nat.min_le_left _ _) hLe
        · have hGt : u64MaxNat ≤ baseWithTier fp ctx nSeqs (fallbackUnembedTier fp) kvMode :=
            Nat.le_of_lt (Nat.lt_of_not_le hCap)
          rw [nat_min_eq_right_of_le hGt] at hBase
          exact Nat.le_trans (Nat.min_le_right _ _) hBase
      · simp only [hBase, ↓reduceIte, reduceCtorEq] at hAdmit

/-- **Theorem 9 (`rust_solve_vram_plan_refines_nat_no_overflow`)**:
    Whenever both the full-VRAM plan and the fallback base footprint fit below `2^64`,
    the lowered Rust `solve_vram_plan` returns the EXACT same `AdmissionResult` as
    the mathematical Lean specification `VramAdmission.solveVramPlan`. -/
theorem rust_solve_vram_plan_refines_nat_no_overflow
    (freeVram : Nat) (fp : ModelFootprint) (ctx nSeqs : Nat) (kvMode : KvMode)
    (hFullNoOv : planBytes fp ctx nSeqs fp.expertLayers .vram kvMode < u64Mod)
    (hBaseNoOv : baseWithTier fp ctx nSeqs (fallbackUnembedTier fp) kvMode < u64Mod)
    (hFreeNoOv : freeVram < u64Mod) :
    rustSolveVramPlan freeVram fp ctx nSeqs kvMode =
      solveVramPlan freeVram fp ctx nSeqs kvMode := by
  unfold rustSolveVramPlan solveVramPlan
  rw [rust_kv_mode_supported_exact]
  cases hSup : kvModeSupported fp ctx nSeqs kvMode with
  | false => simp
  | true =>
    simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
    have hFullEq : rustPlanBytes fp ctx nSeqs fp.expertLayers .vram kvMode =
        planBytes fp ctx nSeqs fp.expertLayers .vram kvMode := by
      rw [rust_plan_bytes_eq_min_u64_max]
      apply nat_min_eq_left_of_le
      unfold u64Mod u64MaxNat at *
      omega
    rw [hFullEq]
    by_cases hFull : planBytes fp ctx nSeqs fp.expertLayers .vram kvMode ≤ freeVram
    · simp [hFull]
    · simp only [hFull, ↓reduceIte]
      have hBaseEq :
          rustSaturatingAdd
            (rustSaturatingAdd
              (rustSaturatingAdd
                (rustSaturatingAdd fp.fixedWeightsBytes (rustKvFootprintBytes fp ctx nSeqs kvMode))
                fp.peakScratchBytes)
              fp.reserveBytes)
            (rustUnembedVramBytes fp (fallbackUnembedTier fp)) =
          baseWithTier fp ctx nSeqs (fallbackUnembedTier fp) kvMode := by
        rw [rust_base_with_tier_eq_min]
        apply nat_min_eq_left_of_le
        unfold u64Mod u64MaxNat at *
        omega
      rw [hBaseEq]
      by_cases hBase : baseWithTier fp ctx nSeqs (fallbackUnembedTier fp) kvMode ≤ freeVram
      · simp only [hBase, ↓reduceIte, rust_max_fit_layers_exact]
        have hFit := maxFitLayers_mul_le fp.expertLayers fp.bytesPerExpertLayer
          (freeVram - baseWithTier fp ctx nSeqs (fallbackUnembedTier fp) kvMode)
        have hKPlan : rustPlanBytes fp ctx nSeqs
            (maxFitLayers fp.expertLayers fp.bytesPerExpertLayer
              (freeVram - baseWithTier fp ctx nSeqs (fallbackUnembedTier fp) kvMode))
            (fallbackUnembedTier fp) kvMode =
          planBytes fp ctx nSeqs
            (maxFitLayers fp.expertLayers fp.bytesPerExpertLayer
              (freeVram - baseWithTier fp ctx nSeqs (fallbackUnembedTier fp) kvMode))
            (fallbackUnembedTier fp) kvMode := by
          rw [rust_plan_bytes_eq_min_u64_max]
          apply nat_min_eq_left_of_le
          unfold planBytes baseWithTier u64Mod u64MaxNat at *
          omega
        rw [hKPlan]
      · simp [hBase]

-- ============================================================================
-- Issue #761 — 64-bit Refinement & Fail-Closed Proofs for the Remaining 8 Functions
--   (`effective_memory_budget`, `memory_plan_fits`, `VramState::used_bytes`,
--    `VramState::within_budget`, `ceil_div`, `grow_kv_step`,
--    `VramBudgetLedger::try_reserve`, `VramBudgetLedger::release`)
-- ============================================================================

/-- Mathematical `Nat` specification of `effective_memory_budget` (#707, #761):
    Unified Memory uses a single shared pool `min(freeVram, freeRam) - max(vramRes, ramRes)`;
    Discrete VRAM deducts each pool's reserve independently. -/
def effectiveMemoryBudget
    (freeVram freeRam vramRes ramRes : Nat) : MemoryTopology → Nat × Nat
  | .discreteVram => (freeVram - vramRes, freeRam - ramRes)
  | .unifiedMemory =>
      let avail := Nat.min freeVram freeRam - unifiedSinglePoolReserve vramRes ramRes
      (avail, avail)

/-- Mathematical `Nat` specification of `memory_plan_fits` (strict `>` inequality, #707, #761). -/
def memoryPlanFits
    (freeVram freeRam vramNeeded hostNeeded vramRes ramRes : Nat) : MemoryTopology → Bool
  | .discreteVram =>
      decide (vramNeeded + vramRes < freeVram) &&
      decide (hostNeeded + ramRes < freeRam)
  | .unifiedMemory =>
      decide (vramNeeded + hostNeeded + unifiedSinglePoolReserve vramRes ramRes < Nat.min freeVram freeRam)

/-- **Theorem 10 (`rust_effective_memory_budget_exact`, #761)**:
    Lowered Rust `effective_memory_budget` is unconditionally identical to `effectiveMemoryBudget`
    for both `DiscreteVram` (separate pools) and `UnifiedMemory` (`min(free) - max(reserve)`). -/
theorem rust_effective_memory_budget_exact
    (freeVram freeRam vramRes ramRes : Nat) (topo : MemoryTopology) :
    rustEffectiveMemoryBudget freeVram freeRam vramRes ramRes topo =
      effectiveMemoryBudget freeVram freeRam vramRes ramRes topo := by
  cases topo with
  | discreteVram => rfl
  | unifiedMemory =>
    unfold rustEffectiveMemoryBudget effectiveMemoryBudget rustSaturatingSub unifiedSinglePoolReserve
    dsimp only
    have hPool : (if freeVram ≤ freeRam then freeVram else freeRam) = Nat.min freeVram freeRam := by
      simp [Nat.min_def]
    have hRes : (if vramRes ≥ ramRes then vramRes else ramRes) = Nat.max vramRes ramRes := by
      simp only [Nat.max_def]
      split <;> split <;> omega
    rw [hPool, hRes]

/-- **Theorem 11 (`rust_effective_memory_budget_unified_single_pool`, #761)**:
    On `UnifiedMemory`, when the shared pool covers `max(vramRes, ramRes)`, both returned budgets
    are equal and `avail + max(vramRes, ramRes) = min(freeVram, freeRam)` (single-pool conservation). -/
theorem rust_effective_memory_budget_unified_single_pool
    (freeVram freeRam vramRes ramRes : Nat)
    (hPool : unifiedSinglePoolReserve vramRes ramRes ≤ Nat.min freeVram freeRam) :
    let b := rustEffectiveMemoryBudget freeVram freeRam vramRes ramRes .unifiedMemory
    b.1 = b.2 ∧ b.1 + unifiedSinglePoolReserve vramRes ramRes = Nat.min freeVram freeRam := by
  rw [rust_effective_memory_budget_exact]
  dsimp only [effectiveMemoryBudget]
  exact ⟨rfl, Nat.sub_add_cancel hPool⟩

private theorem sat_add_lt_decide (a b bound : Nat) (hB : bound ≤ u64MaxNat) :
    decide (rustSaturatingAdd a b < bound) = decide (a + b < bound) := by
  unfold rustSaturatingAdd
  simp only [Nat.min_def]
  by_cases h1 : a + b ≤ u64MaxNat
  · simp [h1]
  · have hlt1 : ¬ (u64MaxNat < bound) := by omega
    have hlt2 : ¬ (a + b < bound) := by omega
    simp [h1, hlt1, hlt2]

/-- **Theorem 12 (`rust_memory_plan_fits_refines_nat`, #761)**:
    Because `memory_plan_fits` uses strict `>`, for ALL 64-bit `usize` pool sizes
    (`freeVram ≤ u64MaxNat`, `freeRam ≤ u64MaxNat`) — even when `vramNeeded + hostNeeded + reserve`
    saturates to `usize::MAX` — lowered Rust `memory_plan_fits` equals `memoryPlanFits` identically. -/
theorem rust_memory_plan_fits_refines_nat
    (freeVram freeRam vramNeeded hostNeeded vramRes ramRes : Nat)
    (topo : MemoryTopology)
    (hVram : freeVram ≤ u64MaxNat)
    (hRam : freeRam ≤ u64MaxNat) :
    rustMemoryPlanFits freeVram freeRam vramNeeded hostNeeded vramRes ramRes topo =
      memoryPlanFits freeVram freeRam vramNeeded hostNeeded vramRes ramRes topo := by
  cases topo with
  | discreteVram =>
    unfold rustMemoryPlanFits memoryPlanFits
    rw [sat_add_lt_decide vramNeeded vramRes freeVram hVram,
        sat_add_lt_decide hostNeeded ramRes freeRam hRam]
  | unifiedMemory =>
    unfold rustMemoryPlanFits memoryPlanFits unifiedSinglePoolReserve
    dsimp only
    have hPoolEq : (if freeVram ≤ freeRam then freeVram else freeRam) = Nat.min freeVram freeRam := by
      simp [Nat.min_def]
    have hResEq : (if vramRes ≥ ramRes then vramRes else ramRes) = Nat.max vramRes ramRes := by
      simp only [Nat.max_def]
      split <;> split <;> omega
    rw [hPoolEq, hResEq]
    have hMinLe : Nat.min freeVram freeRam ≤ u64MaxNat := Nat.le_trans (Nat.min_le_left _ _) hVram
    have hSatEq :
        rustSaturatingAdd (rustSaturatingAdd vramNeeded hostNeeded) (Nat.max vramRes ramRes) =
          rustSaturatingAdd (vramNeeded + hostNeeded) (Nat.max vramRes ramRes) := by
      unfold rustSaturatingAdd
      simp only [Nat.min_def]
      repeat (first | split | omega)
    rw [hSatEq, sat_add_lt_decide (vramNeeded + hostNeeded) (Nat.max vramRes ramRes) (Nat.min freeVram freeRam) hMinLe]

/-- **Theorem 13 (`rust_memory_plan_fits_fail_closed_no_oom`, #761)**:
    Whenever `rustMemoryPlanFits` returns `true` for 64-bit `usize` pools, the true mathematical
    `Nat` demand + reserve is strictly below the available pool (never admitted on saturation). -/
theorem rust_memory_plan_fits_fail_closed_no_oom
    (freeVram freeRam vramNeeded hostNeeded vramRes ramRes : Nat)
    (topo : MemoryTopology)
    (hVram : freeVram ≤ u64MaxNat)
    (hRam : freeRam ≤ u64MaxNat)
    (hFits : rustMemoryPlanFits freeVram freeRam vramNeeded hostNeeded vramRes ramRes topo = true) :
    match topo with
    | .discreteVram => vramNeeded + vramRes < freeVram ∧ hostNeeded + ramRes < freeRam
    | .unifiedMemory => vramNeeded + hostNeeded + unifiedSinglePoolReserve vramRes ramRes < Nat.min freeVram freeRam := by
  rw [rust_memory_plan_fits_refines_nat freeVram freeRam vramNeeded hostNeeded vramRes ramRes topo hVram hRam] at hFits
  cases topo with
  | discreteVram =>
    unfold memoryPlanFits at hFits
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hFits
    exact hFits
  | unifiedMemory =>
    unfold memoryPlanFits at hFits
    simp only [decide_eq_true_eq] at hFits
    exact hFits

/-- **Theorem 14 (`rust_vram_state_used_bytes_eq_min`, #761)**:
    Lowered Rust `VramState::used_bytes` equals `min s.usedBytes u64MaxNat` for all inputs. -/
theorem rust_vram_state_used_bytes_eq_min (s : VramState) :
    rustVramStateUsedBytes s = Nat.min s.usedBytes u64MaxNat := by
  unfold rustVramStateUsedBytes VramState.usedBytes rustSaturatingAdd rustSaturatingMul
  simp only [Nat.min_def]
  repeat (first | split | omega)

/-- **Theorem 15 (`rust_vram_state_within_budget_refines_nat`, #761)**:
    For every physical budget `s.budgetBytes < u64MaxNat`, lowered Rust `VramState::within_budget`
    is equivalent to the mathematical `Nat` predicate `withinBudget s` (saturation always rejects). -/
theorem rust_vram_state_within_budget_refines_nat
    (s : VramState) (hPhys : s.budgetBytes < u64MaxNat) :
    rustVramStateWithinBudget s = true ↔ withinBudget s := by
  unfold rustVramStateWithinBudget withinBudget
  rw [rust_vram_state_used_bytes_eq_min]
  simp only [decide_eq_true_eq, Nat.min_def]
  split <;> omega

private theorem nat_div_ceil_eq_add_sub (a b : Nat) (hb : 0 < b) :
    (a / b) + (if a % b = 0 then 0 else 1) = (a + b - 1) / b := by
  have hModLt : a % b < b := Nat.mod_lt a hb
  have hDivEq : b * (a / b) + a % b = a := Nat.div_add_mod a b
  by_cases hRem : a % b = 0
  · simp only [hRem, ↓reduceIte, Nat.add_zero]
    have hNum : a + b - 1 = (b - 1) + b * (a / b) := by omega
    rw [hNum, Nat.add_mul_div_left _ _ hb, Nat.div_eq_of_lt (by omega : b - 1 < b), Nat.zero_add]
  · simp only [hRem, ↓reduceIte]
    have hNum : a + b - 1 = (a % b - 1) + b * (a / b + 1) := by
      have : b * (a / b + 1) = b * (a / b) + b := Nat.mul_succ b (a / b)
      omega
    rw [hNum, Nat.add_mul_div_left _ _ hb, Nat.div_eq_of_lt (by omega : a % b - 1 < b), Nat.zero_add]

/-- **Theorem 16 (`rust_ceil_div_exact`, #761)**:
    Lowered Rust `ceil_div` (including its `checked_add` overflow fallback to `div_ceil`) equals
    the unbounded mathematical `Nat` `ceilDiv` identically for ALL `a b : Nat`. -/
theorem rust_ceil_div_exact (a b : Nat) :
    rustCeilDiv a b = ceilDiv a b := by
  unfold rustCeilDiv ceilDiv rustCheckedAdd rustSaturatingSub
  by_cases hb : b = 0
  · subst hb
    by_cases hOv : a ≤ u64MaxNat <;> simp [hOv]
  · have hPos : 0 < b := Nat.pos_of_ne_zero hb
    have hBeq : (b == 0) = false := beq_false_of_ne hb
    have hSub : a + (b - 1) = a + b - 1 := by omega
    rw [hSub]
    by_cases hOv : a + b - 1 ≤ u64MaxNat
    · simp only [hOv, ↓reduceIte, hBeq, Bool.false_eq_true]
    · simp only [hOv, ↓reduceIte, hBeq, Bool.false_eq_true]
      have hMod : (if (a % b == 0) = true then 0 else 1) = (if a % b = 0 then 0 else 1) := by
        by_cases hm : a % b = 0 <;> simp [hm]
      rw [hMod]
      exact nat_div_ceil_eq_add_sub a b hPos

/-- **Theorem 17 (`rust_grow_kv_step_preserves_budget_fail_closed`, #761)**:
    For every physical budget `s.budgetBytes < u64MaxNat`, ANY successful 64-bit `rustGrowKvStep`
    (zero-demote, elastic demotion, or last-layer demotion — even under token/byte saturation)
    preserves the true mathematical `Nat` `withinBudget s'` and layer conservation. -/
theorem rust_grow_kv_step_preserves_budget_fail_closed
    (s s' : VramState) (delta demoted : Nat)
    (hPhys : s.budgetBytes < u64MaxNat)
    (hStep : rustGrowKvStep s delta = .ok s' demoted) :
    withinBudget s' ∧ s'.residentLayers + demoted = s.residentLayers := by
  unfold rustGrowKvStep at hStep
  dsimp only at hStep
  split at hStep
  · rename_i hFit
    injection hStep with hEq hDem
    subst hEq; subst hDem
    refine ⟨?_, by simp⟩
    rw [rust_vram_state_used_bytes_eq_min] at hFit
    unfold rustSaturatingAdd rustSaturatingMul at hFit
    have hNatFit : s.usedBytes + delta * s.kvBytesPerToken ≤ s.budgetBytes := by
      simp only [Nat.min_def] at hFit
      repeat (first | split at hFit | omega)
    unfold withinBudget VramState.usedBytes rustSaturatingAdd at *
    dsimp only at *
    have hTokLe : Nat.min (s.kvCapTokens + delta) u64MaxNat ≤ s.kvCapTokens + delta := Nat.min_le_left _ _
    have hMulLe : Nat.min (s.kvCapTokens + delta) u64MaxNat * s.kvBytesPerToken ≤
        (s.kvCapTokens + delta) * s.kvBytesPerToken := Nat.mul_le_mul_right _ hTokLe
    have hDist : (s.kvCapTokens + delta) * s.kvBytesPerToken =
        s.kvCapTokens * s.kvBytesPerToken + delta * s.kvBytesPerToken :=
      Nat.add_mul s.kvCapTokens delta s.kvBytesPerToken
    omega
  · split at hStep
    · rename_i _ hCond
      split at hStep
      · rename_i hNextLe
        injection hStep with hEq hDem
        subst hEq; subst hDem
        simp only [Bool.and_eq_true, decide_eq_true_eq] at hCond
        have hWithin : withinBudget
            { s with
              residentLayers := s.residentLayers - rustCeilDiv
                (rustSaturatingSub
                  (rustSaturatingAdd (rustVramStateUsedBytes s) (rustSaturatingMul delta s.kvBytesPerToken))
                  s.budgetBytes)
                s.bytesPerExpertLayer
              kvCapTokens := rustSaturatingAdd s.kvCapTokens delta } := by
          have hWB := rust_vram_state_within_budget_refines_nat
            { s with
              residentLayers := s.residentLayers - rustCeilDiv
                (rustSaturatingSub
                  (rustSaturatingAdd (rustVramStateUsedBytes s) (rustSaturatingMul delta s.kvBytesPerToken))
                  s.budgetBytes)
                s.bytesPerExpertLayer
              kvCapTokens := rustSaturatingAdd s.kvCapTokens delta } hPhys
          exact hWB.mp (by unfold rustVramStateWithinBudget; simpa using hNextLe)
        exact ⟨hWithin, Nat.sub_add_cancel hCond.2⟩
      · cases hStep
    · cases hStep

/-- **Theorem 18 (`rust_grow_kv_step_rejects_saturated_delta`, #761)**:
    When `delta * kvBytesPerToken ≥ 2^64` (multiplication saturation) on any physical GPU
    (`s.budgetBytes < u64MaxNat`), `rustGrowKvStep` ALWAYS fails closed with
    `ContextLimitReached s.kvCapTokens` (never admits an overflowed KV allocation). -/
theorem rust_grow_kv_step_rejects_saturated_delta
    (s : VramState) (delta : Nat)
    (hPhys : s.budgetBytes < u64MaxNat)
    (hSat : u64Mod ≤ delta * s.kvBytesPerToken) :
    rustGrowKvStep s delta = .contextLimitReached s.kvCapTokens := by
  have hKvPos : 1 ≤ s.kvBytesPerToken := by
    by_cases h0 : s.kvBytesPerToken = 0
    · simp [h0, u64Mod] at hSat
    · omega
  have hDeltaMul : rustSaturatingMul delta s.kvBytesPerToken = u64MaxNat := by
    unfold rustSaturatingMul u64Mod u64MaxNat at *
    apply nat_min_eq_right_of_le
    omega
  have hAddSat : rustSaturatingAdd (rustVramStateUsedBytes s) u64MaxNat = u64MaxNat := by
    unfold rustSaturatingAdd
    apply nat_min_eq_right_of_le
    omega
  have hNotFit : ¬ (rustSaturatingAdd (rustVramStateUsedBytes s) (rustSaturatingMul delta s.kvBytesPerToken) ≤ s.budgetBytes) := by
    rw [hDeltaMul, hAddSat]; omega
  unfold rustGrowKvStep
  dsimp only
  simp only [hNotFit, ↓reduceIte]
  split
  · have hNextSat :
        rustVramStateUsedBytes
          { s with
            residentLayers := s.residentLayers - rustCeilDiv
              (rustSaturatingSub
                (rustSaturatingAdd (rustVramStateUsedBytes s) (rustSaturatingMul delta s.kvBytesPerToken))
                s.budgetBytes)
              s.bytesPerExpertLayer
            kvCapTokens := rustSaturatingAdd s.kvCapTokens delta } = u64MaxNat := by
      rw [rust_vram_state_used_bytes_eq_min]
      apply nat_min_eq_right_of_le
      unfold VramState.usedBytes rustSaturatingAdd
      dsimp only
      have hTokMul : u64MaxNat ≤ Nat.min (s.kvCapTokens + delta) u64MaxNat * s.kvBytesPerToken := by
        by_cases hCap : s.kvCapTokens + delta ≤ u64MaxNat
        · rw [nat_min_eq_left_of_le hCap]
          have hLe : delta * s.kvBytesPerToken ≤ (s.kvCapTokens + delta) * s.kvBytesPerToken :=
            Nat.mul_le_mul_right _ (Nat.le_add_left delta s.kvCapTokens)
          unfold u64Mod u64MaxNat at *
          omega
        · rw [nat_min_eq_right_of_le (Nat.le_of_lt (Nat.lt_of_not_le hCap))]
          simpa using Nat.mul_le_mul_left u64MaxNat hKvPos
      omega
    have hNextFail :
        ¬ (rustVramStateUsedBytes
          { s with
            residentLayers := s.residentLayers - rustCeilDiv
              (rustSaturatingSub
                (rustSaturatingAdd (rustVramStateUsedBytes s) (rustSaturatingMul delta s.kvBytesPerToken))
                s.budgetBytes)
              s.bytesPerExpertLayer
            kvCapTokens := rustSaturatingAdd s.kvCapTokens delta } ≤ s.budgetBytes) := by
      rw [hNextSat]; omega
    simp [hNextFail]
  · rfl

/-- **Theorem 19 (`rust_grow_kv_step_refines_nat`, #761)**:
    Whenever neither the token counter (`s.kvCapTokens + delta < 2^64`) nor the combined byte
    footprint (`s.usedBytes + delta * kvBytesPerToken < 2^64`) overflows 64 bits, lowered Rust
    `grow_kv_step` equals the unbounded `Nat` specification `VramAdmission.growKvStep` identically. -/
theorem rust_grow_kv_step_refines_nat
    (s : VramState) (delta : Nat)
    (hTokNoOv : s.kvCapTokens + delta < u64Mod)
    (hBytesNoOv : s.usedBytes + delta * s.kvBytesPerToken < u64Mod) :
    rustGrowKvStep s delta = growKvStep s delta := by
  have hUsedEq : rustVramStateUsedBytes s = s.usedBytes := by
    rw [rust_vram_state_used_bytes_eq_min]
    apply nat_min_eq_left_of_le
    unfold u64Mod u64MaxNat at *
    omega
  have hDeltaEq : rustSaturatingMul delta s.kvBytesPerToken = delta * s.kvBytesPerToken := by
    unfold rustSaturatingMul u64Mod u64MaxNat at *
    apply nat_min_eq_left_of_le
    omega
  have hSumEq : rustSaturatingAdd (rustVramStateUsedBytes s) (rustSaturatingMul delta s.kvBytesPerToken) =
      s.usedBytes + delta * s.kvBytesPerToken := by
    rw [hUsedEq, hDeltaEq]
    unfold rustSaturatingAdd u64Mod u64MaxNat at *
    apply nat_min_eq_left_of_le
    omega
  have hTokEq : rustSaturatingAdd s.kvCapTokens delta = s.kvCapTokens + delta := by
    unfold rustSaturatingAdd u64Mod u64MaxNat at *
    apply nat_min_eq_left_of_le
    omega
  unfold rustGrowKvStep growKvStep
  dsimp only
  rw [hSumEq, hTokEq]
  by_cases hFit : s.usedBytes + delta * s.kvBytesPerToken ≤ s.budgetBytes
  · simp [hFit]
  · simp only [hFit, ↓reduceIte, rustSaturatingSub, rust_ceil_div_exact]
    by_cases hCan : (s.bytesPerExpertLayer > 0 &&
        ceilDiv (s.usedBytes + delta * s.kvBytesPerToken - s.budgetBytes) s.bytesPerExpertLayer ≤ s.residentLayers) = true
    · simp only [hCan, ↓reduceIte]
      have hNextUsedLe :
          ({ s with
            residentLayers := s.residentLayers -
              ceilDiv (s.usedBytes + delta * s.kvBytesPerToken - s.budgetBytes) s.bytesPerExpertLayer
            kvCapTokens := s.kvCapTokens + delta } : VramState).usedBytes ≤
          s.usedBytes + delta * s.kvBytesPerToken := by
        generalize ceilDiv (s.usedBytes + delta * s.kvBytesPerToken - s.budgetBytes) s.bytesPerExpertLayer = kDem
        unfold VramState.usedBytes
        dsimp only
        have hSubLe : (s.residentLayers - kDem) * s.bytesPerExpertLayer ≤ s.residentLayers * s.bytesPerExpertLayer :=
          Nat.mul_le_mul_right _ (Nat.sub_le _ _)
        have hDist : (s.kvCapTokens + delta) * s.kvBytesPerToken =
            s.kvCapTokens * s.kvBytesPerToken + delta * s.kvBytesPerToken :=
          Nat.add_mul s.kvCapTokens delta s.kvBytesPerToken
        omega
      have hNextEq :
          rustVramStateUsedBytes
            { s with
              residentLayers := s.residentLayers -
                ceilDiv (s.usedBytes + delta * s.kvBytesPerToken - s.budgetBytes) s.bytesPerExpertLayer
              kvCapTokens := s.kvCapTokens + delta } =
          ({ s with
            residentLayers := s.residentLayers -
              ceilDiv (s.usedBytes + delta * s.kvBytesPerToken - s.budgetBytes) s.bytesPerExpertLayer
            kvCapTokens := s.kvCapTokens + delta } : VramState).usedBytes := by
        rw [rust_vram_state_used_bytes_eq_min]
        apply nat_min_eq_left_of_le
        unfold u64Mod u64MaxNat at *
        omega
      rw [hNextEq]
    · simp [hCan]

/-- **Theorem 20 (`rust_ledger_try_reserve_exact_refines_nat`, #761)**:
    Because `VramBudgetLedger::try_reserve` uses `checked_add`, for EVERY 64-bit `usize` budget
    (`l.budgetBytes ≤ u64MaxNat` — INCLUDING `budget == usize::MAX`!), `rustLedgerTryReserve`
    equals the unbounded mathematical `Nat` `ledgerTryReserve` with ZERO saturation over-reserve. -/
theorem rust_ledger_try_reserve_exact_refines_nat
    (l : VramLedger) (bytes : Nat)
    (hBud : l.budgetBytes ≤ u64MaxNat) :
    rustLedgerTryReserve l bytes = ledgerTryReserve l bytes := by
  unfold rustLedgerTryReserve ledgerTryReserve rustCheckedAdd
  by_cases hOv : l.committedBytes + bytes ≤ u64MaxNat
  · simp only [hOv, ↓reduceIte]
  · simp only [hOv, ↓reduceIte]
    have hGt : ¬ (l.committedBytes + bytes ≤ l.budgetBytes) := by omega
    simp [hGt]

/-- **Theorem 21 (`rust_ledger_try_reserve_rejects_u64_max_overflow_counterexample`, #761)**:
    Concrete regression proof for the `usize::MAX` saturating-add counterexample:
    with `budget = usize::MAX` and `committed = 1`, requesting `bytes = usize::MAX` MUST fail
    closed (`none`), whereas `saturating_add` erroneously admitted `1 + usize::MAX > usize::MAX`. -/
theorem rust_ledger_try_reserve_rejects_u64_max_overflow_counterexample :
    rustLedgerTryReserve { budgetBytes := u64MaxNat, committedBytes := 1 } u64MaxNat = none := by
  decide

/-- **Theorem 22 (`rust_ledger_try_reserve_sound`, #761)**:
    Any accepted reservation advances `committedBytes` by exact mathematical `Nat` addition
    without exceeding `budgetBytes` (even when `budgetBytes = u64MaxNat`). -/
theorem rust_ledger_try_reserve_sound
    (l l' : VramLedger) (bytes : Nat)
    (hOk : rustLedgerTryReserve l bytes = some l') :
    l'.budgetBytes = l.budgetBytes ∧
    l'.committedBytes = l.committedBytes + bytes ∧
    l'.committedBytes ≤ l'.budgetBytes := by
  unfold rustLedgerTryReserve rustCheckedAdd at hOk
  by_cases hOv : l.committedBytes + bytes ≤ u64MaxNat
  · simp only [hOv, ↓reduceIte] at hOk
    by_cases hLe : l.committedBytes + bytes ≤ l.budgetBytes
    · simp only [hLe, ↓reduceIte, Option.some.injEq] at hOk
      subst hOk
      exact ⟨rfl, rfl, hLe⟩
    · simp [hLe] at hOk
  · simp [hOv] at hOk

/-- **Theorem 23 (`rust_ledger_release_exact_and_preserves_budget`, #761)**:
    Lowered Rust `VramBudgetLedger::release` (`saturating_sub`) equals `ledgerRelease` identically
    for all inputs and never increases `committedBytes` above `l.committedBytes` (clamping to `0`
    on over-release). -/
theorem rust_ledger_release_exact_and_preserves_budget (l : VramLedger) (bytes : Nat) :
    rustLedgerRelease l bytes = ledgerRelease l bytes ∧
    (rustLedgerRelease l bytes).committedBytes ≤ l.committedBytes ∧
    (l.committedBytes ≤ bytes → (rustLedgerRelease l bytes).committedBytes = 0) := by
  refine ⟨rfl, Nat.sub_le _ _, ?_⟩
  intro hOver
  unfold rustLedgerRelease rustSaturatingSub
  dsimp only
  omega

/-- **Theorem 24 (`rust_ledger_new_and_getters_exact_1006`, Issue #1006)**:
    `VramBudgetLedger::new(budget)` initializes `committedBytes = 0`, preserves `budget_bytes = budget`,
    yields `remaining_bytes = budget`, and satisfies the ledger budget invariant `committed ≤ budget`. -/
theorem rust_ledger_new_and_getters_exact_1006 (budget : Nat) :
    let l := rustLedgerNew budget
    rustLedgerBudgetBytes l = budget ∧
    rustLedgerCommittedBytes l = 0 ∧
    rustLedgerRemainingBytes l = budget ∧
    l.committedBytes ≤ l.budgetBytes := by
  simp [rustLedgerNew, rustLedgerBudgetBytes, rustLedgerCommittedBytes,
    rustLedgerRemainingBytes, rustSaturatingSub]

/-- **Theorem 25 (`rust_ledger_remaining_bytes_exact_1006`, Issue #1006)**:
    Whenever `l.committedBytes ≤ l.budgetBytes`, `committed + remaining_bytes = budget`;
    otherwise `remaining_bytes` saturates fail-closed at `0`. -/
theorem rust_ledger_remaining_bytes_exact_1006 (l : VramLedger) :
    (l.committedBytes ≤ l.budgetBytes →
      rustLedgerCommittedBytes l + rustLedgerRemainingBytes l = rustLedgerBudgetBytes l) ∧
    (l.budgetBytes ≤ l.committedBytes → rustLedgerRemainingBytes l = 0) := by
  unfold rustLedgerCommittedBytes rustLedgerRemainingBytes rustLedgerBudgetBytes rustSaturatingSub
  constructor <;> intro h <;> omega

/-- **Theorem 26 (`rust_ledger_try_reserve_decreases_remaining_1006`, Issue #1006)**:
    Every accepted `try_reserve(bytes)` leaves `budget_bytes` unchanged and reduces
    `remaining_bytes` by exact `bytes` without underflow. -/
theorem rust_ledger_try_reserve_decreases_remaining_1006
    (l l' : VramLedger) (bytes : Nat)
    (hOk : rustLedgerTryReserve l bytes = some l') :
    rustLedgerBudgetBytes l' = rustLedgerBudgetBytes l ∧
    rustLedgerRemainingBytes l' + bytes = rustLedgerRemainingBytes l := by
  have ⟨hBud, hCom, hLe⟩ := rust_ledger_try_reserve_sound l l' bytes hOk
  unfold rustLedgerBudgetBytes rustLedgerRemainingBytes rustSaturatingSub at *
  omega

end LeanSonic.Proofs.VramAdmissionRefinement
