/-
  LeanSonic — Front Interior Prefix Checkpoint Protection & Multi-Offset Edit Tracker
  (`EditBoundaryTracker` / `GdnPromptEndStore`, Issue `#1082`)
  ===================================================================================
  Constructive Lean 4 proofs (`0 sorry`, `0 native_decide`, `0` custom axioms) for:
    1. Closed 3-role checkpoint protection (`TurnEnd = 0`, `TurnAnchor = 1`, `FrontInteriorAnchor = 2`)
       allowing each slot to independently protect up to 1 `FrontInteriorAnchor` and 1 `TurnAnchor`
       with mutual non-interference and strict priority over `TurnEnd` during LRU eviction,
    2. Aligned & bounded `interior_checkpoint_pos_1082_ir` (`floor_aligned(div_pos, align)`),
    3. Monotonic front-boundary promotion in `EditBoundaryTracker` across multi-offset alternating
       edits (`min(prev_target, cand_ckpt)`), plus bounded `<= 64`-entry capacity,
    4. Universal `LowRustIR` equivalence theorems for all 7 emitted Rust SSOT guards.
-/

import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.FrontAnchorEdit1082

open LeanSonic.Core.LowRustIR
open LeanSonic.Core.HardwareAxioms

-- ============================================================================
-- 1. SSOT Constants & Closed Role Codes (`sticky_slot.rs`, Issue `#1082`)
-- ============================================================================

def editMinDivPos1082 : Nat := 512
def editDefaultChunkAlign1082 : Nat := 4096
def editTrackerMaxEntries1082 : Nat := 64

def ckptRoleTurnEnd1082 : Nat := 0
def ckptRoleTurnAnchor1082 : Nat := 1
def ckptRoleFrontInteriorAnchor1082 : Nat := 2

-- ============================================================================
-- 2. Pure Mathematical Specifications (`Nat`)
-- ============================================================================

def gdnCkptShouldClearRole1082Spec (sameSlot : Bool) (existingRole incomingRole : Nat) : Bool :=
  sameSlot &&
    ((decide (incomingRole = ckptRoleTurnAnchor1082) &&
        decide (existingRole = ckptRoleTurnAnchor1082)) ||
      (decide (incomingRole = ckptRoleFrontInteriorAnchor1082) &&
        decide (existingRole = ckptRoleFrontInteriorAnchor1082)))

def gdnCkptCanOverwriteRole1082Spec
    (sameSlot sameBucket exactMatch : Bool) (existingRole incomingRole : Nat) : Bool :=
  sameSlot &&
    (exactMatch ||
      (sameBucket &&
        (decide (existingRole = ckptRoleTurnEnd1082) || decide (existingRole = incomingRole))))

def gdnCkptMergeExactRole1082Spec (existingRole incomingRole : Nat) : Nat :=
  if existingRole == ckptRoleFrontInteriorAnchor1082 ||
      incomingRole == ckptRoleFrontInteriorAnchor1082 then
    ckptRoleFrontInteriorAnchor1082
  else if existingRole == ckptRoleTurnAnchor1082 ||
      incomingRole == ckptRoleTurnAnchor1082 then
    ckptRoleTurnAnchor1082
  else
    ckptRoleTurnEnd1082

def gdnCkptVictimBetterRole1082Spec (candRole bestRole candTick bestTick : Nat) : Bool :=
  let candProt := decide (candRole ≠ ckptRoleTurnEnd1082)
  let bestProt := decide (bestRole ≠ ckptRoleTurnEnd1082)
  if !candProt && bestProt then
    true
  else if candProt && !bestProt then
    false
  else
    decide (candTick < bestTick)

def interiorCheckpointAlign1082Spec (divPos chunkRows : Nat) : Nat :=
  if chunkRows ≤ divPos && editMinDivPos1082 ≤ chunkRows then
    chunkRows
  else
    editMinDivPos1082

def interiorCheckpointPos1082Spec (divPos chunkRows : Nat) : Nat :=
  if divPos < editMinDivPos1082 then
    0
  else
    let align := interiorCheckpointAlign1082Spec divPos chunkRows
    (divPos / align) * align

def editTrackerNextTarget1082Spec (prevTarget candCkpt : Nat) : Nat :=
  Nat.min prevTarget candCkpt

def editTrackerNextHits1082Spec (prevHits : Nat) : Nat :=
  satAdd64 prevHits 1

def editTrackerCanRecommend1082Spec (hits targetCkpt reuseLen promptLen : Nat) : Bool :=
  decide (2 ≤ hits) && decide (reuseLen < targetCkpt) && decide (targetCkpt < promptLen)

def editTrackerPostInsertLen1082 (curLen maxEntries : Nat) : Nat :=
  if maxEntries ≤ curLen then (curLen - 1) + 1 else curLen + 1

-- ============================================================================
-- 3. Constructive Mathematical Theorems
-- ============================================================================

/-- Issue `#1082`: Mutual non-interference between `FrontInteriorAnchor (2)`,
    `TurnAnchor (1)`, and `TurnEnd (0)`: saving a `TurnAnchor` or `TurnEnd` NEVER clears,
    downgrades, or bucket-overwrites a slot's `FrontInteriorAnchor`, and vice versa. -/
theorem front_anchor_non_interference_1082 (sameSlot : Bool) :
    gdnCkptShouldClearRole1082Spec sameSlot ckptRoleFrontInteriorAnchor1082 ckptRoleTurnAnchor1082 = false ∧
    gdnCkptShouldClearRole1082Spec sameSlot ckptRoleFrontInteriorAnchor1082 ckptRoleTurnEnd1082 = false ∧
    gdnCkptShouldClearRole1082Spec sameSlot ckptRoleTurnAnchor1082 ckptRoleFrontInteriorAnchor1082 = false ∧
    gdnCkptCanOverwriteRole1082Spec true true false ckptRoleFrontInteriorAnchor1082 ckptRoleTurnEnd1082 = false ∧
    gdnCkptCanOverwriteRole1082Spec true true false ckptRoleFrontInteriorAnchor1082 ckptRoleTurnAnchor1082 = false ∧
    gdnCkptCanOverwriteRole1082Spec true true false ckptRoleTurnAnchor1082 ckptRoleTurnEnd1082 = false ∧
    gdnCkptCanOverwriteRole1082Spec true true false ckptRoleTurnAnchor1082 ckptRoleFrontInteriorAnchor1082 = false ∧
    gdnCkptMergeExactRole1082Spec ckptRoleFrontInteriorAnchor1082 ckptRoleTurnEnd1082 = ckptRoleFrontInteriorAnchor1082 ∧
    gdnCkptMergeExactRole1082Spec ckptRoleFrontInteriorAnchor1082 ckptRoleTurnAnchor1082 = ckptRoleFrontInteriorAnchor1082 := by
  cases sameSlot <;> decide

/-- Issue `#1082`: Both `FrontInteriorAnchor (2)` and `TurnAnchor (1)` are strictly protected
    ahead of `TurnEnd (0)` during bounded LRU eviction regardless of timestamps. -/
theorem front_and_turn_anchors_protected_eviction_1082 (candTick bestTick : Nat) :
    gdnCkptVictimBetterRole1082Spec ckptRoleTurnEnd1082 ckptRoleFrontInteriorAnchor1082 candTick bestTick = true ∧
    gdnCkptVictimBetterRole1082Spec ckptRoleFrontInteriorAnchor1082 ckptRoleTurnEnd1082 candTick bestTick = false ∧
    gdnCkptVictimBetterRole1082Spec ckptRoleTurnEnd1082 ckptRoleTurnAnchor1082 candTick bestTick = true ∧
    gdnCkptVictimBetterRole1082Spec ckptRoleTurnAnchor1082 ckptRoleTurnEnd1082 candTick bestTick = false := by
  unfold gdnCkptVictimBetterRole1082Spec ckptRoleTurnEnd1082 ckptRoleTurnAnchor1082
    ckptRoleFrontInteriorAnchor1082
  simp

/-- Issue `#1082`: `interiorCheckpointPos1082Spec` returns `0` below `512`, and for `divPos ≥ 512`
    is strictly aligned (`pos % align = 0`) and bounded (`512 ≤ pos ≤ divPos`). -/
theorem interior_checkpoint_pos_aligned_and_bounded_1082 (divPos chunkRows : Nat) :
    (divPos < editMinDivPos1082 → interiorCheckpointPos1082Spec divPos chunkRows = 0) ∧
    (editMinDivPos1082 ≤ divPos →
      let align := interiorCheckpointAlign1082Spec divPos chunkRows
      let pos := interiorCheckpointPos1082Spec divPos chunkRows
      editMinDivPos1082 ≤ pos ∧ pos ≤ divPos ∧ pos % align = 0) := by
  refine ⟨?_, ?_⟩
  · intro hLt
    unfold interiorCheckpointPos1082Spec
    simp [hLt]
  · intro hGe
    unfold interiorCheckpointPos1082Spec interiorCheckpointAlign1082Spec editMinDivPos1082 at *
    have hNotLt : ¬ divPos < 512 := by omega
    simp only [hNotLt, ↓reduceIte]
    by_cases hc : chunkRows ≤ divPos ∧ 512 ≤ chunkRows
    · rcases hc with ⟨h1, h2⟩
      have hCond : (decide (chunkRows ≤ divPos) && decide (512 ≤ chunkRows)) = true := by
        simp [h1, h2]
      simp only [hCond, ↓reduceIte]
      have hQPos : 1 ≤ divPos / chunkRows := (Nat.le_div_iff_mul_le (by omega)).2 (by omega)
      have hMulGe : chunkRows ≤ (divPos / chunkRows) * chunkRows := by
        simpa [Nat.one_mul] using Nat.mul_le_mul_right chunkRows hQPos
      have hMulLe : (divPos / chunkRows) * chunkRows ≤ divPos := by
        rw [Nat.mul_comm]; exact Nat.mul_div_le divPos chunkRows
      exact ⟨by omega, hMulLe, Nat.mul_mod_left (divPos / chunkRows) chunkRows⟩
    · have hf : (decide (chunkRows ≤ divPos) && decide (512 ≤ chunkRows)) = false := by
        simp only [Bool.and_eq_false_iff, decide_eq_false_iff_not]
        by_cases h1 : chunkRows ≤ divPos
        · right; intro h2; exact hc ⟨h1, h2⟩
        · left; exact h1
      simp only [hf, Bool.false_eq_true, ↓reduceIte]
      have hQPos : 1 ≤ divPos / 512 := (Nat.le_div_iff_mul_le (by omega)).2 (by omega)
      have hMulGe : 512 ≤ (divPos / 512) * 512 := by
        simpa [Nat.one_mul] using Nat.mul_le_mul_right 512 hQPos
      have hMulLe : (divPos / 512) * 512 ≤ divPos := by
        rw [Nat.mul_comm]; exact Nat.mul_div_le divPos 512
      exact ⟨by omega, hMulLe, Nat.mul_mod_left (divPos / 512) 512⟩

/-- Issue `#1082`: Multi-offset front-boundary promotion converges monotonically to
    `min(prevTarget, candCkpt)`, promotes on the 2nd interior edit (`hits ≥ 2`), and handles
    alternating `16K` / `25K` edits in either order cleanly at `16,384`. -/
theorem edit_tracker_multi_offset_front_convergence_1082
    (prevTarget candCkpt prevHits : Nat) :
    editTrackerNextTarget1082Spec prevTarget candCkpt ≤ prevTarget ∧
    editTrackerNextTarget1082Spec prevTarget candCkpt ≤ candCkpt ∧
    (editMinDivPos1082 ≤ prevTarget → editMinDivPos1082 ≤ candCkpt →
      editMinDivPos1082 ≤ editTrackerNextTarget1082Spec prevTarget candCkpt) ∧
    (1 ≤ prevHits → 2 ≤ editTrackerNextHits1082Spec prevHits) ∧
    editTrackerNextTarget1082Spec
      (interiorCheckpointPos1082Spec 16500 4096)
      (interiorCheckpointPos1082Spec 25000 4096) = 16384 ∧
    editTrackerNextTarget1082Spec
      (interiorCheckpointPos1082Spec 25000 4096)
      (interiorCheckpointPos1082Spec 16500 4096) = 16384 := by
  refine ⟨Nat.min_le_left _ _, Nat.min_le_right _ _, ?_, ?_, by decide, by decide⟩
  · intro h1 h2
    unfold editTrackerNextTarget1082Spec
    simp only [Nat.min_def]
    split <;> omega
  · intro h1
    unfold editTrackerNextHits1082Spec satAdd64 u64MaxNat
    simp only [Nat.min_def]
    split <;> omega

/-- Issue `#1082`: Bounded `EditBoundaryTracker` capacity invariant (`len ≤ maxEntries`). -/
theorem edit_tracker_bounded_capacity_1082 (curLen maxEntries : Nat)
    (hPos : 1 ≤ maxEntries) (hCur : curLen ≤ maxEntries) :
    editTrackerPostInsertLen1082 curLen maxEntries ≤ maxEntries := by
  unfold editTrackerPostInsertLen1082
  split <;> omega

-- ============================================================================
-- 4. LowRustIR Expressions & Function Declarations
-- ============================================================================

def irGdnCkptShouldClearRole1082Expr : BoolExpr :=
  .and (.var "same_slot")
    (.or
      (.and (.eq (.var "incoming_role") (.lit ckptRoleTurnAnchor1082))
        (.eq (.var "existing_role") (.lit ckptRoleTurnAnchor1082)))
      (.and (.eq (.var "incoming_role") (.lit ckptRoleFrontInteriorAnchor1082))
        (.eq (.var "existing_role") (.lit ckptRoleFrontInteriorAnchor1082))))

def irGdnCkptCanOverwriteRole1082Expr : BoolExpr :=
  .and (.var "same_slot")
    (.or (.var "exact_match")
      (.and (.var "same_bucket")
        (.or (.eq (.var "existing_role") (.lit ckptRoleTurnEnd1082))
          (.eq (.var "existing_role") (.var "incoming_role")))))

def irGdnCkptMergeExactRole1082Expr : U64Expr :=
  .ite
    (.or (.eq (.var "existing_role") (.lit ckptRoleFrontInteriorAnchor1082))
      (.eq (.var "incoming_role") (.lit ckptRoleFrontInteriorAnchor1082)))
    (.lit ckptRoleFrontInteriorAnchor1082)
    (.ite
      (.or (.eq (.var "existing_role") (.lit ckptRoleTurnAnchor1082))
        (.eq (.var "incoming_role") (.lit ckptRoleTurnAnchor1082)))
      (.lit ckptRoleTurnAnchor1082)
      (.lit ckptRoleTurnEnd1082))

def irGdnCkptVictimBetterRole1082Expr : BoolExpr :=
  .or
    (.and (.eq (.var "cand_role") (.lit ckptRoleTurnEnd1082))
      (.not (.eq (.var "best_role") (.lit ckptRoleTurnEnd1082))))
    (.and
      (.or
        (.and (.eq (.var "cand_role") (.lit ckptRoleTurnEnd1082))
          (.eq (.var "best_role") (.lit ckptRoleTurnEnd1082)))
        (.and (.not (.eq (.var "cand_role") (.lit ckptRoleTurnEnd1082)))
          (.not (.eq (.var "best_role") (.lit ckptRoleTurnEnd1082)))))
      (.lt (.var "cand_tick") (.var "best_tick")))

def irInteriorCheckpointPos1082Expr : U64Expr :=
  .ite (.lt (.var "div_pos") (.lit editMinDivPos1082))
    (.lit 0)
    (.letU64 "align"
      (.ite
        (.and (.le (.var "chunk_rows") (.var "div_pos"))
          (.le (.lit editMinDivPos1082) (.var "chunk_rows")))
        (.var "chunk_rows")
        (.lit editMinDivPos1082))
      (.satMul (.div (.var "div_pos") (.var "align")) (.var "align")))

def irEditTrackerNextTarget1082Expr : U64Expr :=
  .min (.var "prev_target") (.var "cand_ckpt")

def irEditTrackerNextHits1082Expr : U64Expr :=
  .satAdd (.var "prev_hits") (.lit 1)

def irEditTrackerCanRecommend1082Expr : BoolExpr :=
  .and (.le (.lit 2) (.var "hits"))
    (.and (.lt (.var "reuse_len") (.var "target_ckpt"))
      (.lt (.var "target_ckpt") (.var "prompt_len")))

def frontAnchorEdit1082Fns : List FnDecl :=
  [ { name := "gdn_ckpt_should_clear_role_1082_ir"
      doc := "SSOT #1082 per-slot role clearing guard (TurnAnchor and FrontInteriorAnchor never clear each other)."
      params := [ ("same_slot", .bool), ("existing_role", .u64), ("incoming_role", .u64) ]
      body := .retBool irGdnCkptShouldClearRole1082Expr }
  , { name := "gdn_ckpt_can_overwrite_role_1082_ir"
      doc := "SSOT #1082 3-role bucket overwrite guard preserving both TurnAnchor and FrontInteriorAnchor."
      params :=
        [ ("same_slot", .bool), ("same_bucket", .bool), ("exact_match", .bool)
        , ("existing_role", .u64), ("incoming_role", .u64) ]
      body := .retBool irGdnCkptCanOverwriteRole1082Expr }
  , { name := "gdn_ckpt_merge_exact_role_1082_ir"
      doc := "SSOT #1082 exact-match role promotion (FrontInteriorAnchor > TurnAnchor > TurnEnd)."
      params := [ ("existing_role", .u64), ("incoming_role", .u64) ]
      body := .retU64 irGdnCkptMergeExactRole1082Expr }
  , { name := "gdn_ckpt_victim_better_role_1082_ir"
      doc := "SSOT #1082 3-role LRU eviction comparator protecting TurnAnchor and FrontInteriorAnchor over TurnEnd."
      params :=
        [ ("cand_role", .u64), ("best_role", .u64), ("cand_tick", .u64), ("best_tick", .u64) ]
      body := .retBool irGdnCkptVictimBetterRole1082Expr }
  , { name := "interior_checkpoint_pos_1082_ir"
      doc := "SSOT #1082 aligned interior checkpoint offset (0 if div_pos < 512, else floor_aligned)."
      params := [ ("div_pos", .u64), ("chunk_rows", .u64) ]
      body := .retU64 irInteriorCheckpointPos1082Expr }
  , { name := "edit_tracker_next_target_1082_ir"
      doc := "SSOT #1082 monotonic front-boundary target min(prev_target, cand_ckpt) for multi-offset edits."
      params := [ ("prev_target", .u64), ("cand_ckpt", .u64) ]
      body := .retU64 irEditTrackerNextTarget1082Expr }
  , { name := "edit_tracker_next_hits_1082_ir"
      doc := "SSOT #1082 saturating hit counter promotion across recurring/multi-offset interior edits."
      params := [ ("prev_hits", .u64) ]
      body := .retU64 irEditTrackerNextHits1082Expr }
  , { name := "edit_tracker_can_recommend_1082_ir"
      doc := "SSOT #1082 recommendation guard (hits >= 2 && reuse_len < target_ckpt < prompt_len)."
      params :=
        [ ("hits", .u64), ("target_ckpt", .u64), ("reuse_len", .u64), ("prompt_len", .u64) ]
      body := .retBool irEditTrackerCanRecommend1082Expr } ]

-- ============================================================================
-- 5. Universal LowRustIR Equivalence Theorems
-- ============================================================================

/-- Universal LowRustIR equivalence for `GdnPromptEndStore` 3-role protection (`#1082`). -/
theorem ir_gdn_ckpt_role_exact_1082
    (sameSlot sameBucket exactMatch : Bool)
    (existingRole incomingRole candRole bestRole candTick bestTick : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          match s with
          | "existing_role" => existingRole
          | "incoming_role" => incomingRole
          | "cand_role" => candRole
          | "best_role" => bestRole
          | "cand_tick" => candTick
          | "best_tick" => bestTick
          | _ => 0
        boolVal := fun s =>
          match s with
          | "same_slot" => sameSlot
          | "same_bucket" => sameBucket
          | "exact_match" => exactMatch
          | _ => false }
    evalBool env irGdnCkptShouldClearRole1082Expr =
      gdnCkptShouldClearRole1082Spec sameSlot existingRole incomingRole ∧
    evalBool env irGdnCkptCanOverwriteRole1082Expr =
      gdnCkptCanOverwriteRole1082Spec sameSlot sameBucket exactMatch existingRole incomingRole ∧
    evalU64 env irGdnCkptMergeExactRole1082Expr =
      gdnCkptMergeExactRole1082Spec existingRole incomingRole ∧
    evalBool env irGdnCkptVictimBetterRole1082Expr =
      gdnCkptVictimBetterRole1082Spec candRole bestRole candTick bestTick := by
  have hL0 : Nat.min u64MaxNat ckptRoleTurnEnd1082 = ckptRoleTurnEnd1082 := by decide
  have hL1 : Nat.min u64MaxNat ckptRoleTurnAnchor1082 = ckptRoleTurnAnchor1082 := by decide
  have hL2 : Nat.min u64MaxNat ckptRoleFrontInteriorAnchor1082 = ckptRoleFrontInteriorAnchor1082 := by decide
  refine ⟨?_, ?_, ?_, ?_⟩
  · unfold irGdnCkptShouldClearRole1082Expr gdnCkptShouldClearRole1082Spec
    simp [evalBool, evalU64, hL1, hL2]
  · unfold irGdnCkptCanOverwriteRole1082Expr gdnCkptCanOverwriteRole1082Spec
    simp [evalBool, evalU64, hL0]
  · unfold irGdnCkptMergeExactRole1082Expr gdnCkptMergeExactRole1082Spec
    simp only [evalU64, evalBool, hL0, hL1, hL2]
    unfold ckptRoleFrontInteriorAnchor1082 ckptRoleTurnAnchor1082 ckptRoleTurnEnd1082
    by_cases h2e : existingRole = 2 <;> by_cases h2i : incomingRole = 2 <;>
      by_cases h1e : existingRole = 1 <;> by_cases h1i : incomingRole = 1 <;>
      simp [h2e, h2i, h1e, h1i]
  · unfold irGdnCkptVictimBetterRole1082Expr gdnCkptVictimBetterRole1082Spec
    simp only [evalBool, evalU64, hL0]
    by_cases hc : candRole = ckptRoleTurnEnd1082 <;> by_cases hb : bestRole = ckptRoleTurnEnd1082 <;>
      simp [hc, hb]

/-- Universal LowRustIR equivalence for `EditBoundaryTracker` & `interior_checkpoint_pos` (`#1082`). -/
theorem ir_edit_tracker_exact_1082
    (divPos chunkRows prevTarget candCkpt prevHits hits targetCkpt reuseLen promptLen : Nat)
    (hDivU64 : divPos ≤ u64MaxNat) :
    let env : Env :=
      { u64Val := fun s =>
          match s with
          | "div_pos" => divPos
          | "chunk_rows" => chunkRows
          | "prev_target" => prevTarget
          | "cand_ckpt" => candCkpt
          | "prev_hits" => prevHits
          | "hits" => hits
          | "target_ckpt" => targetCkpt
          | "reuse_len" => reuseLen
          | "prompt_len" => promptLen
          | _ => 0
        boolVal := fun _ => false }
    evalU64 env irInteriorCheckpointPos1082Expr =
      interiorCheckpointPos1082Spec divPos chunkRows ∧
    evalU64 env irEditTrackerNextTarget1082Expr =
      editTrackerNextTarget1082Spec prevTarget candCkpt ∧
    evalU64 env irEditTrackerNextHits1082Expr =
      editTrackerNextHits1082Spec prevHits ∧
    evalBool env irEditTrackerCanRecommend1082Expr =
      editTrackerCanRecommend1082Spec hits targetCkpt reuseLen promptLen := by
  have hL0 : Nat.min u64MaxNat 0 = 0 := by decide
  have hL1 : Nat.min u64MaxNat 1 = 1 := by decide
  have hL2 : Nat.min u64MaxNat 2 = 2 := by decide
  have hL512 : Nat.min u64MaxNat editMinDivPos1082 = editMinDivPos1082 := by decide
  refine ⟨?_, ?_, ?_, ?_⟩
  · unfold irInteriorCheckpointPos1082Expr interiorCheckpointPos1082Spec interiorCheckpointAlign1082Spec
    by_cases hLt : divPos < editMinDivPos1082
    · simp [evalU64, evalBool, hL0, hL512, hLt]
    · by_cases hc : chunkRows ≤ divPos ∧ editMinDivPos1082 ≤ chunkRows
      · rcases hc with ⟨h1, h2⟩
        have hNe0 : chunkRows ≠ 0 := by unfold editMinDivPos1082 at h2; omega
        have hProdLe : divPos / chunkRows * chunkRows ≤ divPos := by
          rw [Nat.mul_comm]; exact Nat.mul_div_le divPos chunkRows
        have hSat : satMul64 (divPos / chunkRows) chunkRows = divPos / chunkRows * chunkRows :=
          Nat.min_eq_right (Nat.le_trans hProdLe hDivU64)
        simp [evalU64, evalBool, Env.bindU64, hL512, hLt, h1, h2, hNe0, hSat]
      · have hf : (decide (chunkRows ≤ divPos) && decide (editMinDivPos1082 ≤ chunkRows)) = false := by
          simp only [Bool.and_eq_false_iff, decide_eq_false_iff_not]
          by_cases h1 : chunkRows ≤ divPos
          · right; intro h2; exact hc ⟨h1, h2⟩
          · left; exact h1
        have hNe0 : editMinDivPos1082 ≠ 0 := by decide
        have hProdLe : divPos / editMinDivPos1082 * editMinDivPos1082 ≤ divPos := by
          rw [Nat.mul_comm]; exact Nat.mul_div_le divPos editMinDivPos1082
        have hSat :
            satMul64 (divPos / editMinDivPos1082) editMinDivPos1082 =
              divPos / editMinDivPos1082 * editMinDivPos1082 :=
          Nat.min_eq_right (Nat.le_trans hProdLe hDivU64)
        simp [evalU64, evalBool, Env.bindU64, hL512, hLt, hf, hNe0, hSat]
  · unfold irEditTrackerNextTarget1082Expr editTrackerNextTarget1082Spec
    simp [evalU64]
  · unfold irEditTrackerNextHits1082Expr editTrackerNextHits1082Spec
    simp [evalU64, hL1]
  · unfold irEditTrackerCanRecommend1082Expr editTrackerCanRecommend1082Spec
    simp [evalBool, evalU64, hL2, Bool.and_assoc]

end LeanSonic.Proofs.FrontAnchorEdit1082
