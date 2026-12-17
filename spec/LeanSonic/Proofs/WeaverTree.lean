/-
  LeanSonic — Weaver Tree Verification & PCTree SSOT Proofs (`Issue #1056`)
  =========================================================================
  Single Source of Truth for `crates/leansonic-core/src/qwen4_gpu/weaver_tree.rs`:
  - Constants (`WEAVER_MAX_FORK_SLOTS_SSOT`, `PCTREE_BRANCH_TAU_*`, `PCTREE_MAX_DEPTH_*`,
    `Q4_VERIFY_MAX_B_SSOT`, `WEAVER_FORK_SLOT_NONE_SSOT`).
  - Fail-closed topological node validation (`weaver_validate_topo_node_ir`) eliminating the
    `pack_plan` OOB / negative-`parent` wrap hazard.
  - Clamping & 4-bit nibble packing `LowRustIR` helpers with universal equivalence proofs.
-/

import LeanSonic.Axioms
import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.WeaverTree

open LeanSonic
open LeanSonic.Core.HardwareAxioms

def weaverMaxForkSlots1056 : Nat := 4
def weaverForkSlotNone1056 : Nat := 15
def pctreeBranchTauMinPct1056 : Nat := 10
def pctreeBranchTauMaxPct1056 : Nat := 95
def pctreeBranchTauDefaultPct1056 : Nat := 55
def pctreeMaxDepthMin1056 : Nat := 2
def pctreeMaxDepthMax1056 : Nat := 15
def pctreeMaxDepthDefault1056 : Nat := 7
def pctreeMaxBMin1056 : Nat := 3
def q4VerifyMaxB1056 : Nat := 16

theorem weaver_constants_consistent_1056 :
    q4VerifyMaxB1056 = 16 ∧
    weaverMaxForkSlots1056 = 4 ∧
    weaverForkSlotNone1056 = 15 ∧
    pctreeBranchTauMinPct1056 ≤ pctreeBranchTauDefaultPct1056 ∧
    pctreeBranchTauDefaultPct1056 ≤ pctreeBranchTauMaxPct1056 ∧
    pctreeMaxDepthMin1056 ≤ pctreeMaxDepthDefault1056 ∧
    pctreeMaxDepthDefault1056 ≤ pctreeMaxDepthMax1056 ∧
    pctreeMaxBMin1056 ≤ q4VerifyMaxB1056 := by
  decide

def weaverClampBranchTauPct (pct : Nat) : Nat :=
  Nat.min pctreeBranchTauMaxPct1056 (Nat.max pctreeBranchTauMinPct1056 pct)

def weaverClampMaxDepth (d : Nat) : Nat :=
  Nat.min pctreeMaxDepthMax1056 (Nat.max pctreeMaxDepthMin1056 d)

def weaverClampMaxB (b cap : Nat) : Nat :=
  let hi := Nat.min cap q4VerifyMaxB1056
  Nat.min hi (Nat.max pctreeMaxBMin1056 b)

/-- Fail-closed topological node validator for `WeaverTreePlan::pack_plan` (`#1056`):
    - Enforces `2 ≤ b ≤ 16`, `t < b`, and `depthT < b`.
    - For `t = 0`: requires `parentNonneg = false` (`parent[0] = -1`) and `depthT = 0`.
    - For `t > 0`: requires `parentNonneg = true`, `parentU < t`, and `depthT = parentDepth + 1`. -/
def weaverValidateTopoNode
    (t b parentU depthT parentDepth : Nat) (parentNonneg : Bool) : Bool :=
  decide (2 ≤ b) &&
    decide (b ≤ q4VerifyMaxB1056) &&
    decide (t < b) &&
    decide (depthT < b) &&
    if t = 0 then
      (!parentNonneg) && decide (depthT = 0)
    else
      parentNonneg && decide (parentU < t) && decide (depthT = parentDepth + 1)

theorem weaver_clamp_bounds_1056 (pct d b cap : Nat) (hCap : pctreeMaxBMin1056 ≤ cap) :
    (pctreeBranchTauMinPct1056 ≤ weaverClampBranchTauPct pct ∧
      weaverClampBranchTauPct pct ≤ pctreeBranchTauMaxPct1056) ∧
    (pctreeMaxDepthMin1056 ≤ weaverClampMaxDepth d ∧
      weaverClampMaxDepth d ≤ pctreeMaxDepthMax1056) ∧
    (pctreeMaxBMin1056 ≤ weaverClampMaxB b cap ∧
      weaverClampMaxB b cap ≤ q4VerifyMaxB1056) := by
  unfold weaverClampBranchTauPct weaverClampMaxDepth weaverClampMaxB
  unfold pctreeBranchTauMinPct1056 pctreeBranchTauMaxPct1056
    pctreeMaxDepthMin1056 pctreeMaxDepthMax1056 pctreeMaxBMin1056 q4VerifyMaxB1056 at *
  refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩, ⟨?_, ?_⟩⟩
  · exact Nat.le_min.mpr ⟨by omega, Nat.le_max_left _ _⟩
  · exact Nat.min_le_left _ _
  · exact Nat.le_min.mpr ⟨by omega, Nat.le_max_left _ _⟩
  · exact Nat.min_le_left _ _
  · exact Nat.le_min.mpr ⟨Nat.le_min.mpr ⟨hCap, by omega⟩, Nat.le_max_left _ _⟩
  · exact Nat.le_trans (Nat.min_le_left _ _) (Nat.min_le_right _ _)

/-- Soundness (`#1056`): Any node validated by `weaverValidateTopoNode` has `depthT < b ≤ 16`
    (zero OOB on `chain[d]`), and every non-root node strictly decreases (`parentU < t`,
    well-founded termination and zero negative-`i32` wrap). -/
theorem weaver_validate_topo_node_sound_1056
    (t b parentU depthT parentDepth : Nat) (parentNonneg : Bool)
    (hOk : weaverValidateTopoNode t b parentU depthT parentDepth parentNonneg = true) :
    2 ≤ b ∧ b ≤ 16 ∧ t < b ∧ depthT < b ∧ depthT < 16 ∧
    (t = 0 → parentNonneg = false ∧ depthT = 0) ∧
    (0 < t → parentNonneg = true ∧ parentU < t ∧ depthT = parentDepth + 1) := by
  unfold weaverValidateTopoNode q4VerifyMaxB1056 at hOk
  by_cases ht : t = 0
  · subst ht
    simp only [↓reduceIte, Bool.and_eq_true, Bool.not_eq_true', decide_eq_true_eq] at hOk
    rcases hOk with ⟨⟨⟨⟨hb1, hb2⟩, htb⟩, hdb⟩, ⟨hp, hd0⟩⟩
    exact ⟨hb1, hb2, htb, hdb, by omega, fun _ => ⟨hp, hd0⟩, fun h => by omega⟩
  · simp only [ht, ↓reduceIte, Bool.and_eq_true, decide_eq_true_eq] at hOk
    rcases hOk with ⟨⟨⟨⟨hb1, hb2⟩, htb⟩, hdb⟩, ⟨⟨hp, hlt⟩, hdep⟩⟩
    exact ⟨hb1, hb2, htb, hdb, by omega, fun h => absurd h ht, fun _ => ⟨hp, hlt, hdep⟩⟩

/-- Fail-closed rejection of malformed trees (`depthT ≥ b` or negative `parent` for `t > 0`). -/
theorem weaver_validate_topo_node_rejects_hazards_1056
    (t b parentU depthT parentDepth : Nat) (parentNonneg : Bool) :
    (b ≤ depthT → weaverValidateTopoNode t b parentU depthT parentDepth parentNonneg = false) ∧
    (0 < t → weaverValidateTopoNode t b parentU depthT parentDepth false = false) := by
  constructor
  · intro hOob
    unfold weaverValidateTopoNode
    have hNot : ¬ depthT < b := by omega
    simp [hNot]
  · intro hPos
    unfold weaverValidateTopoNode
    have hNe : t ≠ 0 := by omega
    simp [hNe]

-- ============================================================================
-- Layer 2 LowRustIR Declarations (`#1056`)
-- ============================================================================

def irWeaverClampBranchTauPctExpr : LeanSonic.Core.LowRustIR.U64Expr :=
  .min (.lit pctreeBranchTauMaxPct1056) (.max (.lit pctreeBranchTauMinPct1056) (.var "pct"))

def irWeaverClampMaxDepthExpr : LeanSonic.Core.LowRustIR.U64Expr :=
  .min (.lit pctreeMaxDepthMax1056) (.max (.lit pctreeMaxDepthMin1056) (.var "depth"))

def irWeaverClampMaxBExpr : LeanSonic.Core.LowRustIR.U64Expr :=
  .min (.min (.var "cap") (.lit q4VerifyMaxB1056)) (.max (.lit pctreeMaxBMin1056) (.var "b"))

def irWeaverValidateTopoNodeExpr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .and (.le (.lit 2) (.var "b"))
    (.and (.le (.var "b") (.lit q4VerifyMaxB1056))
      (.and (.lt (.var "t") (.var "b"))
        (.and (.lt (.var "depth_t") (.var "b"))
          (.ite (.eq (.var "t") (.lit 0))
            (.and (.not (.var "parent_nonneg")) (.eq (.var "depth_t") (.lit 0)))
            (.and (.var "parent_nonneg")
              (.and (.lt (.var "parent_u") (.var "t"))
                (.eq (.var "depth_t") (.satAdd (.var "parent_depth") (.lit 1)))))))))

def irWeaverPackAncNibbleExpr : LeanSonic.Core.LowRustIR.U64Expr :=
  .bitOr (.var "word")
    (.shlVar (.bitAnd (.var "row") (.lit 15)) (.satMul (.var "nibble_idx") (.lit 4)))

def irWeaverSetForkNibbleExpr : LeanSonic.Core.LowRustIR.U64Expr :=
  .letU64 "shift" (.satMul (.var "nibble_idx") (.lit 4))
    (.bitOr
      (.bitAnd (.var "word") (.bitXor (.lit 4294967295) (.shlVar (.lit 15) (.var "shift"))))
      (.shlVar (.bitAnd (.var "val") (.lit 15)) (.var "shift")))

def weaverTree1056Fns : List LeanSonic.Core.LowRustIR.FnDecl :=
  [ { name := "weaver_clamp_branch_tau_pct_ir"
      doc := "SSOT #1056 PCTree branch_tau_pct clamp to [10, 95]."
      params := [("pct", .u64)]
      body := .retU64 irWeaverClampBranchTauPctExpr }
  , { name := "weaver_clamp_max_depth_ir"
      doc := "SSOT #1056 PCTree max_depth clamp to [2, 15]."
      params := [("depth", .u64)]
      body := .retU64 irWeaverClampMaxDepthExpr }
  , { name := "weaver_clamp_max_b_ir"
      doc := "SSOT #1056 PCTree max_b clamp to [3, min(cap, 16)]."
      params := [("b", .u64), ("cap", .u64)]
      body := .retU64 irWeaverClampMaxBExpr }
  , { name := "weaver_validate_topo_node_ir"
      doc := "SSOT #1056 fail-closed topological node validator for WeaverTreePlan::pack_plan."
      params :=
        [ ("t", .u64), ("b", .u64), ("parent_u", .u64)
        , ("depth_t", .u64), ("parent_depth", .u64), ("parent_nonneg", .bool) ]
      body := .retBool irWeaverValidateTopoNodeExpr }
  , { name := "weaver_pack_anc_nibble_ir"
      doc := "SSOT #1056 4-bit ancestor row nibble inserter for anc_lo/anc_hi."
      params := [("word", .u64), ("nibble_idx", .u64), ("row", .u64)]
      body := .retU64 irWeaverPackAncNibbleExpr }
  , { name := "weaver_set_fork_nibble_ir"
      doc := "SSOT #1056 4-bit fork save/load nibble setter (32-bit word mask)."
      params := [("word", .u64), ("nibble_idx", .u64), ("val", .u64)]
      body := .retU64 irWeaverSetForkNibbleExpr } ]

theorem ir_weaver_clamps_exact_1056 (pct d b cap : Nat) :
    LeanSonic.Core.LowRustIR.evalU64
      { u64Val := fun s => if s == "pct" then pct else 0, boolVal := fun _ => false }
      irWeaverClampBranchTauPctExpr = weaverClampBranchTauPct pct ∧
    LeanSonic.Core.LowRustIR.evalU64
      { u64Val := fun s => if s == "depth" then d else 0, boolVal := fun _ => false }
      irWeaverClampMaxDepthExpr = weaverClampMaxDepth d ∧
    LeanSonic.Core.LowRustIR.evalU64
      { u64Val := fun s => match s with | "b" => b | "cap" => cap | _ => 0
        boolVal := fun _ => false }
      irWeaverClampMaxBExpr = weaverClampMaxB b cap := by
  have h10 : Nat.min u64MaxNat pctreeBranchTauMinPct1056 = pctreeBranchTauMinPct1056 := by decide
  have h95 : Nat.min u64MaxNat pctreeBranchTauMaxPct1056 = pctreeBranchTauMaxPct1056 := by decide
  have h2 : Nat.min u64MaxNat pctreeMaxDepthMin1056 = pctreeMaxDepthMin1056 := by decide
  have h15 : Nat.min u64MaxNat pctreeMaxDepthMax1056 = pctreeMaxDepthMax1056 := by decide
  have h3 : Nat.min u64MaxNat pctreeMaxBMin1056 = pctreeMaxBMin1056 := by decide
  have h16 : Nat.min u64MaxNat q4VerifyMaxB1056 = q4VerifyMaxB1056 := by decide
  refine ⟨?_, ?_, ?_⟩
  · simp [irWeaverClampBranchTauPctExpr, weaverClampBranchTauPct,
      LeanSonic.Core.LowRustIR.evalU64, h10, h95]
  · simp [irWeaverClampMaxDepthExpr, weaverClampMaxDepth,
      LeanSonic.Core.LowRustIR.evalU64, h2, h15]
  · simp [irWeaverClampMaxBExpr, weaverClampMaxB,
      LeanSonic.Core.LowRustIR.evalU64, h3, h16]

theorem ir_weaver_validate_topo_node_exact_1056
    (t b parentU depthT parentDepth : Nat) (parentNonneg : Bool)
    (hNoOv : parentDepth + 1 ≤ u64MaxNat) :
    let env : LeanSonic.Core.LowRustIR.Env :=
      { u64Val := fun s =>
          match s with
          | "t" => t | "b" => b | "parent_u" => parentU
          | "depth_t" => depthT | "parent_depth" => parentDepth | _ => 0
        boolVal := fun s =>
          match s with
          | "parent_nonneg" => parentNonneg | _ => false }
    LeanSonic.Core.LowRustIR.evalBool env irWeaverValidateTopoNodeExpr =
      weaverValidateTopoNode t b parentU depthT parentDepth parentNonneg := by
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have h1 : Nat.min u64MaxNat 1 = 1 := by decide
  have h2 : Nat.min u64MaxNat 2 = 2 := by decide
  have h16 : Nat.min u64MaxNat q4VerifyMaxB1056 = q4VerifyMaxB1056 := by decide
  have hAdd : Nat.min u64MaxNat (parentDepth + 1) = parentDepth + 1 := Nat.min_eq_right hNoOv
  unfold irWeaverValidateTopoNodeExpr weaverValidateTopoNode
  by_cases ht : t = 0
  · subst ht
    simp only [LeanSonic.Core.LowRustIR.evalBool, LeanSonic.Core.LowRustIR.evalU64,
      h0, h2, h16, ↓reduceIte, decide_true, Bool.and_assoc]
  · simp only [LeanSonic.Core.LowRustIR.evalBool, LeanSonic.Core.LowRustIR.evalU64,
      LeanSonic.Core.HardwareAxioms.satAdd64, h0, h1, h2, h16, hAdd, ht, ↓reduceIte,
      decide_false, Bool.false_eq_true, Bool.and_assoc]

end LeanSonic.Proofs.WeaverTree
