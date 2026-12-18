/-
  LeanSonic — Single-Sequence C=1 DFlash2 Prefill KV Ring Batching (#1180)
  =========================================================================
  Formalizes:
  1. Reuse of the `#651` batched DFlash2 KV commit kernels (`32 × 8 = 256` rows/call)
     for single-sequence `C=1` prefill tail updates with metadata
     `[slot, ctx_end + off, row_start + off, 8]` where `off = batch_start + 8 * i`.
  2. Pairwise disjointness and bounds of all `[off_i, off_i + 8)` slices in a batch.
  3. Minimal lazy `Q4Df2CommitBatchScratch` (`22.66 MiB`, `23,760,896 B`, 8 meta slots)
     strictly skipped on `< 20 GiB` GPUs when `batch_scr` is `None` (`+0 B` on 16 GiB).
  4. Exact single-commit equivalence for `(ctx_end, lo)` and `LowRustIR` equivalence.
-/

import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.Df2PrefillKvBatch1180

open LeanSonic.Core.LowRustIR
open LeanSonic.Core.HardwareAxioms

def df2CommitBatchCap1180 : Nat := 32
def df2CommitBatchBlock1180 : Nat := 8
def df2CommitBatchMinMib1180 : Nat := 20480
def df2CommitBatchReserveMib1180 : Nat := 280
def df2CommitBatchMetaSlots1180 : Nat := 8
def df2CommitBatchSkpBytes1180 : Nat := 20971520
def df2CommitBatchXqBytes1180 : Nat := 2621440
def df2CommitBatchXsBytes1180 : Nat := 163840
def df2CommitBatchMetaBytes1180 : Nat := 4096
def df2CommitBatchScratchBytes1180 : Nat :=
  df2CommitBatchSkpBytes1180 + df2CommitBatchXqBytes1180 +
    df2CommitBatchXsBytes1180 + df2CommitBatchMetaBytes1180
def df2CommitRing1180 : Nat := 2112

/-- Number of full 8-row groups to submit in one batched call (capped at `32`, i.e., `256` rows). -/
def df2CommitBatchCount1180Spec (rem : Nat) : Nat :=
  Nat.min (rem / df2CommitBatchBlock1180) df2CommitBatchCap1180

/-- Admission predicate for single-sequence batched DFlash2 KV commit (`+0 B` on `16 GiB`). -/
def df2CommitBatchAllow1180Spec
    (isFcQ8 hasBatchScr : Bool) (totalMib freeMib rem : Nat) : Bool :=
  isFcQ8 && decide (df2CommitBatchBlock1180 ≤ rem) &&
    (hasBatchScr || (decide (df2CommitBatchMinMib1180 ≤ totalMib) &&
                     decide (df2CommitBatchReserveMib1180 ≤ freeMib)))

/-- Row offset for group `i` starting from `batchStart` (`off = batchStart + 8 * i`). -/
def df2CommitGroupOff1180 (batchStart i : Nat) : Nat :=
  batchStart + df2CommitBatchBlock1180 * i

/-! ## Gate 1 Formal Theorems -/

/-- **Theorem 1 (`df2_commit_batch_scratch_mib_1180`, Issue #1180)**:
    Exact minimal scratch footprint (`23,760,896 B`, `ceil = 23 MiB`, `8` meta slots). -/
theorem df2_commit_batch_scratch_mib_1180 :
    df2CommitBatchScratchBytes1180 = 23760896 ∧
    (df2CommitBatchScratchBytes1180 + 1048575) / 1048576 = 23 ∧
    df2CommitBatchMetaSlots1180 * df2CommitBatchCap1180 * df2CommitBatchBlock1180 = 2048 := by
  decide

/-- **Theorem 2 (`df2_commit_batch_count_bounds_1180`, Issue #1180)**:
    Batch count is `0` for tails `< 8`, `>= 1` for `rem >= 8`, capped at `32`, and covers `<= rem`. -/
theorem df2_commit_batch_count_bounds_1180 (rem : Nat) :
    (rem < 8 → df2CommitBatchCount1180Spec rem = 0) ∧
    (8 ≤ rem → 1 ≤ df2CommitBatchCount1180Spec rem) ∧
    df2CommitBatchCount1180Spec rem ≤ 32 ∧
    df2CommitBatchCount1180Spec rem * 8 ≤ rem := by
  unfold df2CommitBatchCount1180Spec df2CommitBatchBlock1180 df2CommitBatchCap1180
  simp only [Nat.min_def]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> (split <;> omega)

/-- **Theorem 3 (`df2_commit_batch_groups_disjoint_1180`, Issue #1180)**:
    Every pair of groups `i < j < c` writes strictly disjoint 8-row intervals within `[batchStart, batchStart + 8 * c)`. -/
theorem df2_commit_batch_groups_disjoint_1180
    (batchStart i j c : Nat) (hij : i < j) (hjc : j < c) :
    df2CommitGroupOff1180 batchStart i + 8 ≤ df2CommitGroupOff1180 batchStart j ∧
    df2CommitGroupOff1180 batchStart j + 8 ≤ batchStart + 8 * c := by
  unfold df2CommitGroupOff1180 df2CommitBatchBlock1180
  omega

/-- **Theorem 4 (`df2_commit_batch_guards_16gb_1180`, Issue #1180)**:
    Falls back cleanly on non-Q8 FC, `< 8` rows, or `< 20 GiB` GPUs without `batch_scr`. -/
theorem df2_commit_batch_guards_16gb_1180
    (isFcQ8 hasBatchScr : Bool) (totalMib freeMib rem : Nat) :
    (isFcQ8 = false → df2CommitBatchAllow1180Spec isFcQ8 hasBatchScr totalMib freeMib rem = false) ∧
    (rem < 8 → df2CommitBatchAllow1180Spec isFcQ8 hasBatchScr totalMib freeMib rem = false) ∧
    (hasBatchScr = false → totalMib < 20480 →
      df2CommitBatchAllow1180Spec isFcQ8 hasBatchScr totalMib freeMib rem = false) ∧
    (hasBatchScr = false → freeMib < 280 →
      df2CommitBatchAllow1180Spec isFcQ8 hasBatchScr totalMib freeMib rem = false) := by
  unfold df2CommitBatchAllow1180Spec df2CommitBatchBlock1180 df2CommitBatchMinMib1180 df2CommitBatchReserveMib1180
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro h; simp [h]
  · intro h; simp [show ¬ (8 ≤ rem) by omega]
  · intro hb ht; simp [hb, show ¬ (20480 ≤ totalMib) by omega]
  · intro hb hf; simp [hb, show ¬ (280 ≤ freeMib) by omega]

/-- **Theorem 5 (`df2_commit_batch_single_ctx_lo_1180`, Issue #1180)**:
    Committing `ctx_end` and `lo` once after `batchedRows + tailRows = nToks` matches updating per step. -/
theorem df2_commit_batch_single_ctx_lo_1180
    (ctxEnd loAfterSkip batchedRows tailRows : Nat) :
    let finalEnd := ctxEnd + (batchedRows + tailRows)
    let loOneShot := Nat.max loAfterSkip (finalEnd - (df2CommitRing1180 - df2CommitBatchBlock1180))
    let midEnd := ctxEnd + batchedRows
    let loTwoStep := Nat.max (Nat.max loAfterSkip (midEnd - (df2CommitRing1180 - df2CommitBatchBlock1180)))
                             ((midEnd + tailRows) - (df2CommitRing1180 - df2CommitBatchBlock1180))
    loOneShot = loTwoStep := by
  unfold df2CommitRing1180 df2CommitBatchBlock1180
  simp only [Nat.max_def]
  repeat (first | omega | split)

/-! ## Layer 2 `LowRustIR` Functions (`generated_low_ir.rs`) -/

def irDf2CommitBatchCount1180Fn : FnDecl :=
  { name := "df2_commit_batch_count_1180_ir"
    doc := "Groups of 8 rows for one C=1 batched DFlash2 KV commit (0 if < 8, capped at 32) (#1180)."
    params := [("rem", .u64)]
    body := .retU64 (.min (.div (.var "rem") (.lit df2CommitBatchBlock1180)) (.lit df2CommitBatchCap1180)) }

def irDf2CommitBatchAllow1180Fn : FnDecl :=
  { name := "df2_commit_batch_allow_1180_ir"
    doc := "Admission gate for C=1 batched DFlash2 KV commit (+0 B on < 20 GiB without batch_scr) (#1180)."
    params := [("is_fc_q8", .bool), ("has_batch_scr", .bool), ("total_mib", .u64), ("free_mib", .u64), ("rem", .u64)]
    body := .retBool (
      .and (.and (.var "is_fc_q8") (.le (.lit df2CommitBatchBlock1180) (.var "rem")))
           (.or (.var "has_batch_scr")
                (.and (.le (.lit df2CommitBatchMinMib1180) (.var "total_mib"))
                      (.le (.lit df2CommitBatchReserveMib1180) (.var "free_mib"))))) }

/-- **Theorem 6 (`ir_df2_prefill_kv_batch_1180_exact`, Issue #1180)**:
    Exact `LowRustIR` equivalence for both emitted `#1180` helpers. -/
theorem ir_df2_prefill_kv_batch_1180_exact
    (isFcQ8 hasBatchScr : Bool) (totalMib freeMib rem : Nat) :
    let env : Env :=
      { u64Val := fun name =>
          if name == "total_mib" then totalMib
          else if name == "free_mib" then freeMib
          else if name == "rem" then rem
          else 0
        boolVal := fun name =>
          if name == "is_fc_q8" then isFcQ8
          else if name == "has_batch_scr" then hasBatchScr
          else false }
    (match irDf2CommitBatchCount1180Fn.body with
      | .retU64 e => evalU64 env e = df2CommitBatchCount1180Spec rem
      | _ => False) ∧
    (match irDf2CommitBatchAllow1180Fn.body with
      | .retBool e => evalBool env e = df2CommitBatchAllow1180Spec isFcQ8 hasBatchScr totalMib freeMib rem
      | _ => False) := by
  have h8 : Nat.min u64MaxNat 8 = 8 := Nat.min_eq_right (by unfold u64MaxNat; omega)
  have h32 : Nat.min u64MaxNat 32 = 32 := Nat.min_eq_right (by unfold u64MaxNat; omega)
  have h280 : Nat.min u64MaxNat 280 = 280 := Nat.min_eq_right (by unfold u64MaxNat; omega)
  have h20480 : Nat.min u64MaxNat 20480 = 20480 := Nat.min_eq_right (by unfold u64MaxNat; omega)
  dsimp only [irDf2CommitBatchCount1180Fn, irDf2CommitBatchAllow1180Fn,
    df2CommitBatchCount1180Spec, df2CommitBatchAllow1180Spec]
  refine ⟨?_, ?_⟩
  · simp [evalU64, df2CommitBatchBlock1180, df2CommitBatchCap1180, h8, h32]
  · simp [evalBool, evalU64, df2CommitBatchBlock1180, df2CommitBatchMinMib1180,
      df2CommitBatchReserveMib1180, h8, h280, h20480]
    by_cases h1 : 8 ≤ rem <;> by_cases h2 : 20480 ≤ totalMib <;> by_cases h3 : 280 ≤ freeMib <;>
      simp [h1, h2, h3]

def df2PrefillKvBatch1180Fns : List FnDecl :=
  [ irDf2CommitBatchCount1180Fn
  , irDf2CommitBatchAllow1180Fn
  ]

end LeanSonic.Proofs.Df2PrefillKvBatch1180
