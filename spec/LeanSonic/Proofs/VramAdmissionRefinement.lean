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
import LeanSonic.Generated.VramAdmissionRustModel

namespace LeanSonic.Proofs.VramAdmissionRefinement

open LeanSonic.Proofs.VramAdmission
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

end LeanSonic.Proofs.VramAdmissionRefinement
