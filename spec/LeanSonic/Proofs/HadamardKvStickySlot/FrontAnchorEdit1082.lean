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
-- 2b. Issue `#1094`: 2-Pass Exact-Key-First Overwrite Priority & Key Uniqueness
-- ============================================================================

def gdnCkptIsExactKey1094Spec
    (eSlot incSlot eHash incHash ePos incPos : Nat) : Bool :=
  decide (eSlot = incSlot) && decide (eHash = incHash) && decide (ePos = incPos)

def gdnCkptShouldUpdateBucketOnExact1094Spec (existingRole incomingRole : Nat) : Bool :=
  !(decide (existingRole = ckptRoleFrontInteriorAnchor1082) &&
    decide (incomingRole ≠ ckptRoleFrontInteriorAnchor1082))

structure CkptEntry1094 where
  slotId : Nat
  turnBucket : Nat
  prefixHash : Nat
  promptEndPos : Nat
  role : Nat
  deriving Repr, DecidableEq

def exactKeyMatch1094 (a b : CkptEntry1094) : Bool :=
  gdnCkptIsExactKey1094Spec a.slotId b.slotId a.prefixHash b.prefixHash a.promptEndPos b.promptEndPos

def bucketOverwriteMatch1094 (e inc : CkptEntry1094) : Bool :=
  gdnCkptCanOverwriteRole1082Spec
    (decide (e.slotId = inc.slotId))
    (decide (e.turnBucket = inc.turnBucket))
    false
    e.role
    inc.role

/-- 2-pass overwrite target selector (`#1094`): search exact `(slotId, prefixHash, promptEndPos)`
    match FIRST across the entire table; ONLY if absent search for a same-bucket overwrite target. -/
def selectOverwriteIdx1094 (entries : List CkptEntry1094) (inc : CkptEntry1094) : Option Nat :=
  match entries.findIdx? (fun e => exactKeyMatch1094 e inc) with
  | some idx => some idx
  | none => entries.findIdx? (fun e => bucketOverwriteMatch1094 e inc)

def updatedEntry1094 (old inc : CkptEntry1094) (isExact : Bool) : CkptEntry1094 :=
  let nextRole :=
    if isExact then gdnCkptMergeExactRole1082Spec old.role inc.role else inc.role
  let nextBucket :=
    if !isExact || gdnCkptShouldUpdateBucketOnExact1094Spec old.role inc.role then
      inc.turnBucket
    else
      old.turnBucket
  { slotId := inc.slotId
    turnBucket := nextBucket
    prefixHash := inc.prefixHash
    promptEndPos := inc.promptEndPos
    role := nextRole }

def applySave1094 (entries : List CkptEntry1094) (inc : CkptEntry1094) : List CkptEntry1094 :=
  match entries.findIdx? (fun e => exactKeyMatch1094 e inc) with
  | some idx => entries.set idx (updatedEntry1094 (entries.getD idx inc) inc true)
  | none =>
    match entries.findIdx? (fun e => bucketOverwriteMatch1094 e inc) with
    | some idx => entries.set idx (updatedEntry1094 (entries.getD idx inc) inc false)
    | none => entries ++ [inc]

def keysUnique1094 (entries : List CkptEntry1094) : Prop :=
  ∀ i j (hi : i < entries.length) (hj : j < entries.length),
    exactKeyMatch1094 entries[i] entries[j] = true → i = j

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

private theorem exactKeyMatch1094_iff (a b : CkptEntry1094) :
    exactKeyMatch1094 a b = true ↔
      (a.slotId = b.slotId ∧ a.prefixHash = b.prefixHash ∧ a.promptEndPos = b.promptEndPos) := by
  unfold exactKeyMatch1094 gdnCkptIsExactKey1094Spec
  simp only [Bool.and_eq_true, decide_eq_true_eq]
  constructor
  · rintro ⟨⟨h1, h2⟩, h3⟩; exact ⟨h1, h2, h3⟩
  · rintro ⟨h1, h2, h3⟩; exact ⟨⟨h1, h2⟩, h3⟩

private theorem updatedEntry1094_keys (old inc : CkptEntry1094) (isExact : Bool) :
    (updatedEntry1094 old inc isExact).slotId = inc.slotId ∧
    (updatedEntry1094 old inc isExact).prefixHash = inc.prefixHash ∧
    (updatedEntry1094 old inc isExact).promptEndPos = inc.promptEndPos :=
  ⟨rfl, rfl, rfl⟩

/-- Issue `#1094`: Exact-key selection priority — whenever an entry with the same
    `(slotId, prefixHash, promptEndPos)` exists anywhere in `entries`, `selectOverwriteIdx1094`
    ALWAYS selects an exact-key match and NEVER clobbers an earlier same-bucket entry. -/
theorem gdn_ckpt_exact_key_priority_over_bucket_1094
    (entries : List CkptEntry1094) (inc : CkptEntry1094)
    (k : Nat) (hk : k < entries.length) (hMatch : exactKeyMatch1094 entries[k] inc = true) :
    ∃ idx, selectOverwriteIdx1094 entries inc = some idx ∧
      ∃ (hIdx : idx < entries.length), exactKeyMatch1094 entries[idx] inc = true := by
  cases hFind : entries.findIdx? (fun e => exactKeyMatch1094 e inc) with
  | none =>
    have hFalse := List.findIdx?_eq_none_iff.mp hFind entries[k] (List.getElem_mem hk)
    rw [hMatch] at hFalse
    cases hFalse
  | some idx =>
    rcases List.findIdx?_eq_some_iff_getElem.mp hFind with ⟨hIdxLt, hIdxMatch, _⟩
    refine ⟨idx, ?_, hIdxLt, hIdxMatch⟩
    unfold selectOverwriteIdx1094
    rw [hFind]

private theorem keysUnique_set_inc_1094
    (entries : List CkptEntry1094) (inc v : CkptEntry1094) (idx : Nat)
    (hUniq : keysUnique1094 entries)
    (hKeysV : v.slotId = inc.slotId ∧ v.prefixHash = inc.prefixHash ∧ v.promptEndPos = inc.promptEndPos)
    (hNoOther : ∀ m (hm : m < entries.length), m ≠ idx → exactKeyMatch1094 entries[m] inc = false) :
    keysUnique1094 (entries.set idx v) := by
  intro i j hi hj hEq
  rw [List.length_set] at hi hj
  by_cases h1 : idx = i <;> by_cases h2 : idx = j
  · omega
  · have hNe : j ≠ idx := fun h => h2 h.symm
    subst h1
    rw [List.getElem_set_self, List.getElem_set_ne h2] at hEq
    have hBad : exactKeyMatch1094 entries[j] inc = true := by
      rw [exactKeyMatch1094_iff] at hEq ⊢
      exact ⟨hEq.1.symm.trans hKeysV.1, hEq.2.1.symm.trans hKeysV.2.1, hEq.2.2.symm.trans hKeysV.2.2⟩
    rw [hNoOther j hj hNe] at hBad
    cases hBad
  · have hNe : i ≠ idx := fun h => h1 h.symm
    subst h2
    rw [List.getElem_set_ne h1, List.getElem_set_self] at hEq
    have hBad : exactKeyMatch1094 entries[i] inc = true := by
      rw [exactKeyMatch1094_iff] at hEq ⊢
      exact ⟨hEq.1.trans hKeysV.1, hEq.2.1.trans hKeysV.2.1, hEq.2.2.trans hKeysV.2.2⟩
    rw [hNoOther i hi hNe] at hBad
    cases hBad
  · rw [List.getElem_set_ne h1, List.getElem_set_ne h2] at hEq
    exact hUniq i j hi hj hEq

/-- Issue `#1094`: Key uniqueness preservation — 2-pass `applySave1094` preserves uniqueness of
    `(slotId, prefixHash, promptEndPos)` keys across every exact-match, bucket-overwrite, and
    fresh-insert path. -/
theorem gdn_ckpt_save_preserves_key_uniqueness_1094
    (entries : List CkptEntry1094) (inc : CkptEntry1094)
    (hUniq : keysUnique1094 entries) :
    keysUnique1094 (applySave1094 entries inc) := by
  unfold applySave1094
  cases hExact : entries.findIdx? (fun e => exactKeyMatch1094 e inc) with
  | some idx =>
    rcases List.findIdx?_eq_some_iff_getElem.mp hExact with ⟨hIdxLt, hIdxMatch, _⟩
    refine keysUnique_set_inc_1094 entries inc _ idx hUniq (updatedEntry1094_keys _ _ _) ?_
    intro m hm hNe
    cases hVal : exactKeyMatch1094 entries[m] inc with
    | false => rfl
    | true =>
      have hSame : exactKeyMatch1094 entries[m] entries[idx] = true := by
        rw [exactKeyMatch1094_iff] at hVal ⊢
        have hIdxK := (exactKeyMatch1094_iff _ _).mp hIdxMatch
        exact ⟨hVal.1.trans hIdxK.1.symm, hVal.2.1.trans hIdxK.2.1.symm, hVal.2.2.trans hIdxK.2.2.symm⟩
      exact absurd (hUniq m idx hm hIdxLt hSame) hNe
  | none =>
    have hNoExact : ∀ m (hm : m < entries.length), exactKeyMatch1094 entries[m] inc = false :=
      fun m hm => List.findIdx?_eq_none_iff.mp hExact entries[m] (List.getElem_mem hm)
    cases hBuck : entries.findIdx? (fun e => bucketOverwriteMatch1094 e inc) with
    | some idx =>
      exact keysUnique_set_inc_1094 entries inc _ idx hUniq (updatedEntry1094_keys _ _ _)
        (fun m hm _ => hNoExact m hm)
    | none =>
      intro i j hi hj hEq
      rw [List.length_append, List.length_singleton] at hi hj
      by_cases hiLt : i < entries.length <;> by_cases hjLt : j < entries.length
      · rw [List.getElem_append_left hiLt, List.getElem_append_left hjLt] at hEq
        exact hUniq i j hiLt hjLt hEq
      · have hjEq : j = entries.length := by omega
        subst hjEq
        rw [List.getElem_append_left hiLt, List.getElem_append_right (Nat.le_refl _)] at hEq
        simp only [Nat.sub_self, List.getElem_singleton] at hEq
        rw [hNoExact i hiLt] at hEq
        cases hEq
      · have hiEq : i = entries.length := by omega
        subst hiEq
        rw [List.getElem_append_right (Nat.le_refl _), List.getElem_append_left hjLt] at hEq
        simp only [Nat.sub_self, List.getElem_singleton] at hEq
        have hBad : exactKeyMatch1094 entries[j] inc = true := by
          rw [exactKeyMatch1094_iff] at hEq ⊢
          exact ⟨hEq.1.symm, hEq.2.1.symm, hEq.2.2.symm⟩
        rw [hNoExact j hjLt] at hBad
        cases hBad
      · omega

/-- Issue `#1094`: Concrete order-invariance witness for both `A → B → B'` and `B → A → B'` —
    in both save orders, `A` (pos `16448`, `TurnEnd`, bucket `32`) survives untouched and `B`
    (pos `16384`, `FrontInteriorAnchor`, bucket `32 | HIGH_BIT`) merges with `B'` (`TurnEnd`,
    bucket `32`) into a single `FrontInteriorAnchor` retaining its anchor bucket. -/
theorem gdn_ckpt_order_invariance_witness_1094 :
    let eA : CkptEntry1094 := ⟨0, 32, 1001, 16448, ckptRoleTurnEnd1082⟩
    let eB : CkptEntry1094 := ⟨0, 1000032, 2002, 16384, ckptRoleFrontInteriorAnchor1082⟩
    let eB' : CkptEntry1094 := ⟨0, 32, 2002, 16384, ckptRoleTurnEnd1082⟩
    applySave1094 [eA, eB] eB' = [eA, eB] ∧
    applySave1094 [eB, eA] eB' = [eB, eA] := by
  decide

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

def irGdnCkptIsExactKey1094Expr : BoolExpr :=
  .and (.eq (.var "e_slot") (.var "inc_slot"))
    (.and (.eq (.var "e_hash") (.var "inc_hash"))
      (.eq (.var "e_pos") (.var "inc_pos")))

def irGdnCkptShouldUpdateBucketOnExact1094Expr : BoolExpr :=
  .not
    (.and (.eq (.var "existing_role") (.lit ckptRoleFrontInteriorAnchor1082))
      (.not (.eq (.var "incoming_role") (.lit ckptRoleFrontInteriorAnchor1082))))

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
      body := .retBool irEditTrackerCanRecommend1082Expr }
  , { name := "gdn_ckpt_is_exact_key_1094_ir"
      doc := "SSOT #1094 Pass-1 exact-key predicate (slot_id, prefix_hash, prompt_end_pos) checked before any bucket overwrite."
      params :=
        [ ("e_slot", .u64), ("inc_slot", .u64), ("e_hash", .u64), ("inc_hash", .u64)
        , ("e_pos", .u64), ("inc_pos", .u64) ]
      body := .retBool irGdnCkptIsExactKey1094Expr }
  , { name := "gdn_ckpt_should_update_bucket_on_exact_1094_ir"
      doc := "SSOT #1094 bucket preservation guard keeping FrontInteriorAnchor high-bit bucket on exact-key TurnEnd merges."
      params := [ ("existing_role", .u64), ("incoming_role", .u64) ]
      body := .retBool irGdnCkptShouldUpdateBucketOnExact1094Expr } ]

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

/-- Universal LowRustIR equivalence for `#1094` exact-key & bucket-preservation guards. -/
theorem ir_gdn_ckpt_exact_key_1094_exact
    (eSlot incSlot eHash incHash ePos incPos existingRole incomingRole : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          match s with
          | "e_slot" => eSlot
          | "inc_slot" => incSlot
          | "e_hash" => eHash
          | "inc_hash" => incHash
          | "e_pos" => ePos
          | "inc_pos" => incPos
          | "existing_role" => existingRole
          | "incoming_role" => incomingRole
          | _ => 0
        boolVal := fun _ => false }
    evalBool env irGdnCkptIsExactKey1094Expr =
      gdnCkptIsExactKey1094Spec eSlot incSlot eHash incHash ePos incPos ∧
    evalBool env irGdnCkptShouldUpdateBucketOnExact1094Expr =
      gdnCkptShouldUpdateBucketOnExact1094Spec existingRole incomingRole := by
  have hL2 : Nat.min u64MaxNat ckptRoleFrontInteriorAnchor1082 = ckptRoleFrontInteriorAnchor1082 := by decide
  refine ⟨?_, ?_⟩
  · unfold irGdnCkptIsExactKey1094Expr gdnCkptIsExactKey1094Spec
    simp [evalBool, evalU64, Bool.and_assoc]
  · unfold irGdnCkptShouldUpdateBucketOnExact1094Expr gdnCkptShouldUpdateBucketOnExact1094Spec
    simp [evalBool, evalU64, hL2]

end LeanSonic.Proofs.FrontAnchorEdit1082
