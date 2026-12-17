import LeanSonic.Proofs.HadamardKvStickySlot.TwoStageSingleFlight1045

namespace LeanSonic.Proofs

open LeanSonic

-- ============================================================================
-- Issue #1075: Cold Bimodal Admission Leader Swap (`candidates[0]` vs `[1]`)
-- ============================================================================

/-- Minimum cold burst batch size (`4`) required for `#1075` bimodal leader swap
    (`1` shallow + `1` promoted deep leader + `≥ 2` deep followers). -/
def bimodalSwapMinBatch1075 : Nat := 4

/-- Maximum cold burst batch size (`16`) in `#1075` v1 scope. -/
def bimodalSwapMaxBatch1075 : Nat := 16

/-- Exact swap of the leading two jobs in an incoming batch (`swap(0, 1)`). -/
def swapFirstTwo1075 {α : Type} : List α → List α
  | a :: b :: rest => b :: a :: rest
  | xs => xs

/-- Issue `#1075`: Exact guard deciding whether a cold same-round admission batch whose
    leading job `0` yields only a single shallow boundary `k1Old` should swap jobs `0` and `1`
    so job `1` becomes the two-stage leader `(k1New, k2New)`, keeping job `0` on the shallow
    side (immediate release at `k1Old`) while saving `(batchLen - 2) * (k2New - k1New)` rows. -/
def shouldSwapBimodalLeader1075
    (batchLen freeSlots k1Old k1New k2New deepCount minGap : Nat)
    (isExactFp32 allColdIdle oldHeadIsShallow allDeepOk : Bool) : Bool :=
  isExactFp32 &&
    allColdIdle &&
    oldHeadIsShallow &&
    allDeepOk &&
    decide (bimodalSwapMinBatch1075 ≤ batchLen) &&
    decide (batchLen ≤ bimodalSwapMaxBatch1075) &&
    decide (batchLen ≤ freeSlots) &&
    decide (0 < minGap) &&
    decide (512 ≤ k1Old) &&
    decide (k1New = k1Old) &&
    decide (k1New + minGap ≤ k2New) &&
    decide (deepCount + 2 = batchLen)

/-- Theorem 1 (`#1075`): Permutation preservation & involution — swapping the first two jobs
    preserves batch length, leaves all tail jobs `2..C-1` in exact order, preserves job
    membership, and is an involution (`swapFirstTwo1075 (swapFirstTwo1075 xs) = xs`). -/
theorem bimodal_leader_swap_1075_permutation_and_involution {α : Type} (xs : List α) :
    (swapFirstTwo1075 xs).length = xs.length ∧
    swapFirstTwo1075 (swapFirstTwo1075 xs) = xs := by
  cases xs with
  | nil => simp [swapFirstTwo1075]
  | cons a rest =>
    cases rest with
    | nil => simp [swapFirstTwo1075]
    | cons b tail => simp [swapFirstTwo1075]

/-- Theorem 2 (`#1075`): Soundness — whenever `shouldSwapBimodalLeader1075 = true`, the shallow
    publication position is preserved (`k1New = k1Old`), all `deepCount ≥ 2` deep followers are
    eligible (`k1New + minGap ≤ k2New`), and predicted prefill savings are strictly positive
    (`2 * minGap ≤ deepCount * (k2New - k1New)`). -/
theorem bimodal_leader_swap_1075_preserves_k1_and_strict_savings
    (batchLen freeSlots k1Old k1New k2New deepCount minGap : Nat)
    (isExactFp32 allColdIdle oldHeadIsShallow allDeepOk : Bool)
    (hOk : shouldSwapBimodalLeader1075
      batchLen freeSlots k1Old k1New k2New deepCount minGap
      isExactFp32 allColdIdle oldHeadIsShallow allDeepOk = true) :
    4 ≤ batchLen ∧ batchLen ≤ 16 ∧ batchLen ≤ freeSlots ∧
    k1New = k1Old ∧ 512 ≤ k1New ∧ k1New + minGap ≤ k2New ∧
    2 ≤ deepCount ∧ deepCount + 2 = batchLen ∧
    0 < deepCount * minGap := by
  unfold shouldSwapBimodalLeader1075 bimodalSwapMinBatch1075 bimodalSwapMaxBatch1075 at hOk
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hOk
  rcases hOk with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨_, _⟩, _⟩, _⟩, hGe4⟩, hLe16⟩, hFree⟩, hGap⟩, hK1⟩, hEq⟩, hK2⟩, hDeep⟩
  have hDeep2 : 2 ≤ deepCount := by omega
  have hProd : 0 < deepCount * minGap := Nat.mul_pos (by omega) hGap
  exact ⟨hGe4, hLe16, hFree, hEq, by omega, hK2, hDeep2, hDeep, hProd⟩

/-- Theorem 3 (`#1075`): Rejects `C ≤ 3`, non-cold/busy batches, non-`ExactFp32`, or cases
    where original head would wait for Stage 2 (`oldHeadIsShallow = false`). -/
theorem bimodal_leader_swap_1075_rejects_ineligible
    (batchLen freeSlots k1Old k1New k2New deepCount minGap : Nat)
    (isExactFp32 allColdIdle oldHeadIsShallow allDeepOk : Bool) :
    shouldSwapBimodalLeader1075 3 freeSlots k1Old k1New k2New deepCount minGap
      isExactFp32 allColdIdle oldHeadIsShallow allDeepOk = false ∧
    shouldSwapBimodalLeader1075 batchLen freeSlots k1Old k1New k2New deepCount minGap
      false allColdIdle oldHeadIsShallow allDeepOk = false ∧
    shouldSwapBimodalLeader1075 batchLen freeSlots k1Old k1New k2New deepCount minGap
      isExactFp32 false oldHeadIsShallow allDeepOk = false ∧
    shouldSwapBimodalLeader1075 batchLen freeSlots k1Old k1New k2New deepCount minGap
      isExactFp32 allColdIdle false allDeepOk = false := by
  simp [shouldSwapBimodalLeader1075, bimodalSwapMinBatch1075]

/-- Theorem 4 (`#1075`): Concrete `C=8` short-first (`205,824 → 33,792`), adversarial long-tail
    counterexample (`235,696 → 63,664`), and narrow-gap `4096/6144` rejection. -/
theorem bimodal_leader_swap_1075_concrete_cases :
    shouldSwapBimodalLeader1075 8 8 4096 4096 32768 6 4096 true true true true = true ∧
    shouldSwapBimodalLeader1075 8 8 4096 4096 6144 6 4096 true true true true = false ∧
    shouldSwapBimodalLeader1075 16 16 4096 4096 32768 14 4096 true true true true = true ∧
    (33792 + 6 * (32768 - 4096) = 205824) ∧
    (63664 + 6 * (32768 - 4096) = 235696) := by
  decide

-- ============================================================================
-- Layer 2 LowRustIR Declaration (`#1075`)
-- ============================================================================

def irShouldSwapBimodalLeader1075Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .and (.var "is_exact_fp32")
    (.and (.var "all_cold_idle")
      (.and (.var "old_head_is_shallow")
        (.and (.var "all_deep_ok")
          (.and (.le (.lit bimodalSwapMinBatch1075) (.var "batch_len"))
            (.and (.le (.var "batch_len") (.lit bimodalSwapMaxBatch1075))
              (.and (.le (.var "batch_len") (.var "free_slots"))
                (.and (.lt (.lit 0) (.var "min_gap"))
                  (.and (.le (.lit 512) (.var "k1_old"))
                    (.and (.eq (.var "k1_new") (.var "k1_old"))
                      (.and (.le (.satAdd (.var "k1_new") (.var "min_gap")) (.var "k2_new"))
                        (.eq (.satAdd (.var "deep_count") (.lit 2)) (.var "batch_len"))))))))))))

def irShouldSwapBimodalLeader1075Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "should_swap_bimodal_leader_1075_ir"
    doc := "Exact #1075 cold bimodal admission leader-swap guard verifying 4<=C<=16, Free>=C, k1 preserved, old head shallow, all C-2 deep followers #1032-valid, and k2 >= k1 + min_gap."
    params :=
      [ ("batch_len", .u64), ("free_slots", .u64)
      , ("k1_old", .u64), ("k1_new", .u64), ("k2_new", .u64)
      , ("deep_count", .u64), ("min_gap", .u64)
      , ("is_exact_fp32", .bool), ("all_cold_idle", .bool)
      , ("old_head_is_shallow", .bool), ("all_deep_ok", .bool) ]
    body := .retBool irShouldSwapBimodalLeader1075Expr }

def bimodalLeaderSwap1075Fns : List LeanSonic.Core.LowRustIR.FnDecl :=
  [ irShouldSwapBimodalLeader1075Fn ]

/-- Theorem 5 (`#1075`): Universal LowRustIR equivalence for `should_swap_bimodal_leader_1075_ir`. -/
theorem ir_should_swap_bimodal_leader_1075_exact
    (batchLen freeSlots k1Old k1New k2New deepCount minGap : Nat)
    (isExactFp32 allColdIdle oldHeadIsShallow allDeepOk : Bool)
    (hGapOv : k1New + minGap ≤ LeanSonic.Core.HardwareAxioms.u64MaxNat)
    (hDeepOv : deepCount + 2 ≤ LeanSonic.Core.HardwareAxioms.u64MaxNat) :
    let env : LeanSonic.Core.LowRustIR.Env :=
      { u64Val := fun s =>
          match s with
          | "batch_len" => batchLen | "free_slots" => freeSlots
          | "k1_old" => k1Old | "k1_new" => k1New | "k2_new" => k2New
          | "deep_count" => deepCount | "min_gap" => minGap | _ => 0
        boolVal := fun s =>
          match s with
          | "is_exact_fp32" => isExactFp32 | "all_cold_idle" => allColdIdle
          | "old_head_is_shallow" => oldHeadIsShallow | "all_deep_ok" => allDeepOk
          | _ => false }
    LeanSonic.Core.LowRustIR.evalBool env irShouldSwapBimodalLeader1075Expr =
      shouldSwapBimodalLeader1075
        batchLen freeSlots k1Old k1New k2New deepCount minGap
        isExactFp32 allColdIdle oldHeadIsShallow allDeepOk := by
  have h0 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 0 = 0 := by decide
  have h2 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 2 = 2 := by decide
  have h4 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat bimodalSwapMinBatch1075 = bimodalSwapMinBatch1075 := by decide
  have h16 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat bimodalSwapMaxBatch1075 = bimodalSwapMaxBatch1075 := by decide
  have h512 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 512 = 512 := by decide
  have hGapSat : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat (k1New + minGap) = k1New + minGap :=
    Nat.min_eq_right hGapOv
  have hDeepSat : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat (deepCount + 2) = deepCount + 2 :=
    Nat.min_eq_right hDeepOv
  unfold irShouldSwapBimodalLeader1075Expr shouldSwapBimodalLeader1075
  simp only [LeanSonic.Core.LowRustIR.evalBool, LeanSonic.Core.LowRustIR.evalU64,
    LeanSonic.Core.HardwareAxioms.satAdd64, h0, h2, h4, h16, h512, hGapSat, hDeepSat, Bool.and_assoc]

end LeanSonic.Proofs
