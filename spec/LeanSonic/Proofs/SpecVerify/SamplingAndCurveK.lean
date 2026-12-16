/-
  LeanSonic — `SpecVerify/SamplingAndCurveK.lean` (split from `Proofs/SpecVerify.lean`, Issue #1010)
  #995/#998/#999/#1008/#1007 LowRustIR SSOT closures for spec_sampling and spec_curvek.
-/

import LeanSonic.Proofs.SpecVerify.SuffixAndShortlist

namespace LeanSonic.Proofs

-- ============================================================================
-- Issue #995: `spec_sampling.rs` Loop Guards, Shortlist K_sup, Tree Bounds &
-- `clzll` Sanitizers (`LowRustIR` SSOT Closure for Critical Domain)
-- ============================================================================

/-- Shortlist support ceiling (`K_sup = 16`, Issue #317 / #900 / #995). -/
def shortlistKSup995 : Nat := 16

/-- Bounded slice iteration guard (`idx < len`, Issue #995). -/
def samplingIndexContinue995 (idx len : Nat) : Bool :=
  decide (idx < len)

/-- `top_k` truncation trigger (`0 < topK ∧ topK < candLen`, Issue #995). -/
def samplingShouldTruncateTopK995 (topK candLen : Nat) : Bool :=
  decide (0 < topK ∧ topK < candLen)

/-- Effective shortlist support size clamped to `min(idsLen, min(qLen, 16))` (`#995`). -/
def shortlistEffectiveKSup995 (idsLen qLen : Nat) : Nat :=
  Nat.min idsLen (Nat.min qLen shortlistKSup995)

/-- Shortlist support loop guard (`j < kSup ∧ kSup ≤ 16`, proving `j < 16`, `#995`). -/
def shortlistLoopContinue995 (j kSup : Nat) : Bool :=
  decide (j < kSup) && decide (kSup ≤ shortlistKSup995)

/-- Draft index membership check in active shortlist support (`draftIdx < kSup ∧ kSup ≤ 16`, `#995`). -/
def shortlistDraftInSupport995 (draftIdx kSup : Nat) : Bool :=
  decide (draftIdx < kSup) && decide (kSup ≤ shortlistKSup995)

/-- Minimum-1 verify batch capacity for `TailGraftedTree::build` (`max(maxVerifyBatch, 1)`, `#995`). -/
def treeVerifyCap995 (maxVerifyBatch : Nat) : Nat :=
  Nat.max maxVerifyBatch 1

/-- Effective root branching width (`min(rootWidth, branchesLen)`, `#995`). -/
def treeRootWidth995 (rootWidth branchesLen : Nat) : Nat :=
  Nat.min rootWidth branchesLen

/-- Combined branch/tail node-append guard (`d < branchLen ∧ d < branchDepth ∧ nodesLen < cap`, `#995`). -/
def treeBranchStepContinue995 (d branchLen branchDepth nodesLen cap : Nat) : Bool :=
  decide (d < branchLen) && decide (d < branchDepth) && decide (nodesLen < cap)

/-- Child node depth calculation (`satAdd64 (satAdd64 baseDepth 1) offset`, `#995`). -/
def treeChildDepth995 (baseDepth offset : Nat) : Nat :=
  LeanSonic.Core.HardwareAxioms.satAdd64 (LeanSonic.Core.HardwareAxioms.satAdd64 baseDepth 1) offset

/-- Tree traversal active-node invariant (`curNode < nodesLen`, `#995`). -/
def treeTraversalActive995 (curNode nodesLen : Nat) : Bool :=
  decide (curNode < nodesLen)

/-- Zero-word sanitizer for `clzll_uniform_f32` (`if k = 0 then 1 else k`, `#995`). -/
def clzllSanitizeWord995 (k : Nat) : Nat :=
  if k == 0 then 1 else k

/-- Leading-zero shift cap for `clzll_uniform_f32` (`min(lz, 40)`, `#995`). -/
def clzllShiftCap995 (lz : Nat) : Nat :=
  Nat.min lz 40

/-- **Theorem (`sampling_index_and_topk_bounds_995`, Issue #995)**:
    Loop continuation guarantees `idx < len`, and `top_k` truncation only fires when
    `0 < topK < candLen` (preserving non-empty candidate vector). -/
theorem sampling_index_and_topk_bounds_995 (idx len topK candLen : Nat) :
    (samplingIndexContinue995 idx len = true → idx < len) ∧
    (samplingShouldTruncateTopK995 topK candLen = true → 0 < topK ∧ topK < candLen) := by
  constructor
  · intro h; simp only [samplingIndexContinue995, decide_eq_true_eq] at h; exact h
  · intro h; simp only [samplingShouldTruncateTopK995, decide_eq_true_eq] at h; exact h

/-- **Theorem (`shortlist_effective_k_sup_bounds_995`, Issue #995)**:
    `shortlistEffectiveKSup995` is simultaneously bounded by `16`, `idsLen`, and `qLen`. -/
theorem shortlist_effective_k_sup_bounds_995 (idsLen qLen : Nat) :
    shortlistEffectiveKSup995 idsLen qLen ≤ 16 ∧
    shortlistEffectiveKSup995 idsLen qLen ≤ idsLen ∧
    shortlistEffectiveKSup995 idsLen qLen ≤ qLen := by
  unfold shortlistEffectiveKSup995 shortlistKSup995
  refine ⟨Nat.le_trans (Nat.min_le_right _ _) (Nat.min_le_right _ _),
          Nat.min_le_left _ _,
          Nat.le_trans (Nat.min_le_right _ _) (Nat.min_le_left _ _)⟩

/-- **Theorem (`shortlist_loop_and_draft_bounds_995`, Issue #995)**:
    Both `shortlistLoopContinue995` and `shortlistDraftInSupport995` strictly prove
    fixed-array bounds `< 16` (`SHORTLIST_K_SUP`) as well as `< kSup`. -/
theorem shortlist_loop_and_draft_bounds_995 (j draftIdx kSup : Nat) :
    (shortlistLoopContinue995 j kSup = true → j < kSup ∧ j < 16) ∧
    (shortlistDraftInSupport995 draftIdx kSup = true → draftIdx < kSup ∧ draftIdx < 16) := by
  constructor
  · intro h
    unfold shortlistLoopContinue995 shortlistKSup995 at h
    rcases (Bool.and_eq_true _ _).mp h with ⟨h1, h2⟩
    rw [decide_eq_true_eq] at h1 h2
    omega
  · intro h
    unfold shortlistDraftInSupport995 shortlistKSup995 at h
    rcases (Bool.and_eq_true _ _).mp h with ⟨h1, h2⟩
    rw [decide_eq_true_eq] at h1 h2
    omega

/-- **Theorem (`tree_build_cap_and_depth_bounds_995`, Issue #995)**:
    `TailGraftedTree::build` always has capacity `≥ 1`, root width `≤ min(rootWidth, branchesLen)`,
    every appended node preserves `nodesLen + 1 ≤ cap`, and child depth strictly exceeds `baseDepth`
    whenever `baseDepth + 1 + offset ≤ u64MaxNat`. -/
theorem tree_build_cap_and_depth_bounds_995
    (maxVerifyBatch rootWidth branchesLen d branchLen branchDepth nodesLen cap baseDepth offset : Nat) :
    1 ≤ treeVerifyCap995 maxVerifyBatch ∧
    treeRootWidth995 rootWidth branchesLen ≤ rootWidth ∧
    treeRootWidth995 rootWidth branchesLen ≤ branchesLen ∧
    (treeBranchStepContinue995 d branchLen branchDepth nodesLen cap = true →
      d < branchLen ∧ d < branchDepth ∧ nodesLen + 1 ≤ cap) ∧
    (baseDepth + 1 + offset ≤ LeanSonic.Core.HardwareAxioms.u64MaxNat →
      baseDepth < treeChildDepth995 baseDepth offset) := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · exact Nat.le_max_right maxVerifyBatch 1
  · exact Nat.min_le_left rootWidth branchesLen
  · exact Nat.min_le_right rootWidth branchesLen
  · intro h
    simp [treeBranchStepContinue995] at h
    omega
  · intro hBound
    unfold LeanSonic.Core.HardwareAxioms.u64MaxNat at hBound
    unfold treeChildDepth995 LeanSonic.Core.HardwareAxioms.satAdd64
      LeanSonic.Core.HardwareAxioms.u64MaxNat
    simp only [Nat.min_def]
    split <;> split <;> omega

/-- **Theorem (`clzll_sanitize_and_shift_bounds_995`, Issue #995)**:
    `clzllSanitizeWord995 k ≥ 1` for all `k` (eliminating `k = 0`) and `clzllShiftCap995 lz ≤ 40`. -/
theorem clzll_sanitize_and_shift_bounds_995 (k lz : Nat) :
    1 ≤ clzllSanitizeWord995 k ∧ clzllShiftCap995 lz ≤ 40 := by
  constructor
  · unfold clzllSanitizeWord995
    cases k with
    | zero => simp
    | succ m => simp
  · exact Nat.min_le_right lz 40

-- LowRustIR descriptors for `spec_sampling.rs` (#995)

def irSamplingIndexContinue995Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .lt (.var "idx") (.var "len")

def irSamplingIndexContinue995Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "sampling_index_continue_995_ir"
    doc := "Lean #995 LowRustIR: bounded slice scan guard (idx < len)."
    params := [("idx", .u64), ("len", .u64)]
    body := .retBool irSamplingIndexContinue995Expr }

def irSamplingShouldTruncateTopK995Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .and (.lt (.lit 0) (.var "top_k")) (.lt (.var "top_k") (.var "cand_len"))

def irSamplingShouldTruncateTopK995Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "sampling_should_truncate_topk_995_ir"
    doc := "Lean #995 LowRustIR: true iff 0 < top_k < cand_len."
    params := [("top_k", .u64), ("cand_len", .u64)]
    body := .retBool irSamplingShouldTruncateTopK995Expr }

def irShortlistEffectiveKSup995Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .min (.var "ids_len") (.min (.var "q_len") (.lit 16))

def irShortlistEffectiveKSup995Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "shortlist_effective_k_sup_995_ir"
    doc := "Lean #995 LowRustIR: effective shortlist support size min(ids_len, min(q_len, 16))."
    params := [("ids_len", .u64), ("q_len", .u64)]
    body := .retU64 irShortlistEffectiveKSup995Expr }

def irShortlistLoopContinue995Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .and (.lt (.var "j") (.var "k_sup")) (.le (.var "k_sup") (.lit 16))

def irShortlistLoopContinue995Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "shortlist_loop_continue_995_ir"
    doc := "Lean #995 LowRustIR: shortlist support loop guard (j < k_sup <= 16)."
    params := [("j", .u64), ("k_sup", .u64)]
    body := .retBool irShortlistLoopContinue995Expr }

def irShortlistDraftInSupport995Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .and (.lt (.var "draft_idx") (.var "k_sup")) (.le (.var "k_sup") (.lit 16))

def irShortlistDraftInSupport995Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "shortlist_draft_in_support_995_ir"
    doc := "Lean #995 LowRustIR: draft token membership guard (draft_idx < k_sup <= 16)."
    params := [("draft_idx", .u64), ("k_sup", .u64)]
    body := .retBool irShortlistDraftInSupport995Expr }

def irTreeVerifyCap995Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .max (.var "max_verify_batch") (.lit 1)

def irTreeVerifyCap995Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "tree_verify_cap_995_ir"
    doc := "Lean #995 LowRustIR: TailGraftedTree capacity max(max_verify_batch, 1)."
    params := [("max_verify_batch", .u64)]
    body := .retU64 irTreeVerifyCap995Expr }

def irTreeRootWidth995Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .min (.var "root_width") (.var "branches_len")

def irTreeRootWidth995Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "tree_root_width_995_ir"
    doc := "Lean #995 LowRustIR: effective root branch width min(root_width, branches_len)."
    params := [("root_width", .u64), ("branches_len", .u64)]
    body := .retU64 irTreeRootWidth995Expr }

def irTreeBranchStepContinue995Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .and (.and (.lt (.var "d") (.var "branch_len")) (.lt (.var "d") (.var "branch_depth")))
       (.lt (.var "nodes_len") (.var "cap"))

def irTreeBranchStepContinue995Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "tree_branch_step_continue_995_ir"
    doc := "Lean #995 LowRustIR: branch/tail append guard (d < branch_len, d < branch_depth, nodes_len < cap)."
    params := [("d", .u64), ("branch_len", .u64), ("branch_depth", .u64), ("nodes_len", .u64), ("cap", .u64)]
    body := .retBool irTreeBranchStepContinue995Expr }

def irTreeChildDepth995Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .satAdd (.satAdd (.var "base_depth") (.lit 1)) (.var "offset")

def irTreeChildDepth995Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "tree_child_depth_995_ir"
    doc := "Lean #995 LowRustIR: saturating child depth (base_depth + 1 + offset)."
    params := [("base_depth", .u64), ("offset", .u64)]
    body := .retU64 irTreeChildDepth995Expr }

def irTreeTraversalActive995Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .lt (.var "cur_node") (.var "nodes_len")

def irTreeTraversalActive995Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "tree_traversal_active_995_ir"
    doc := "Lean #995 LowRustIR: exact tree traversal active-node guard (cur_node < nodes_len)."
    params := [("cur_node", .u64), ("nodes_len", .u64)]
    body := .retBool irTreeTraversalActive995Expr }

def irClzllSanitizeWord995Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .ite (.eq (.var "k") (.lit 0)) (.lit 1) (.var "k")

def irClzllSanitizeWord995Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "clzll_sanitize_word_995_ir"
    doc := "Lean #995 LowRustIR: maps zero RNG word to 1 for strictly positive clzll uniform."
    params := [("k", .u64)]
    body := .retU64 irClzllSanitizeWord995Expr }

def irClzllShiftCap995Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .min (.var "lz") (.lit 40)

def irClzllShiftCap995Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "clzll_shift_cap_995_ir"
    doc := "Lean #995 LowRustIR: clamps leading-zero shift to <= 40."
    params := [("lz", .u64)]
    body := .retU64 irClzllShiftCap995Expr }

def specSamplingLowRustIr995Fns : List LeanSonic.Core.LowRustIR.FnDecl :=
  [ irSamplingIndexContinue995Fn
  , irSamplingShouldTruncateTopK995Fn
  , irShortlistEffectiveKSup995Fn
  , irShortlistLoopContinue995Fn
  , irShortlistDraftInSupport995Fn
  , irTreeVerifyCap995Fn
  , irTreeRootWidth995Fn
  , irTreeBranchStepContinue995Fn
  , irTreeChildDepth995Fn
  , irTreeTraversalActive995Fn
  , irClzllSanitizeWord995Fn
  , irClzllShiftCap995Fn ]

/-- **Universal `LowRustIR` Equivalence (`ir_spec_sampling_guards_exact_995`, Issue #995)**:
    All 12 emitted `spec_sampling.rs` `LowRustIR` guard/bound functions match their Lean 4
    specifications identically across all natural-number inputs. -/
theorem ir_spec_sampling_guards_exact_995
    (idx len topK candLen idsLen qLen j kSup draftIdx maxVerifyBatch rootWidth branchesLen : Nat)
    (d branchLen branchDepth nodesLen cap baseDepth offset curNode k lz : Nat) :
    let env : LeanSonic.Core.LowRustIR.Env :=
      { u64Val := fun s =>
          match s with
          | "idx" => idx | "len" => len | "top_k" => topK | "cand_len" => candLen
          | "ids_len" => idsLen | "q_len" => qLen | "j" => j | "k_sup" => kSup
          | "draft_idx" => draftIdx | "max_verify_batch" => maxVerifyBatch
          | "root_width" => rootWidth | "branches_len" => branchesLen | "d" => d
          | "branch_len" => branchLen | "branch_depth" => branchDepth
          | "nodes_len" => nodesLen | "cap" => cap | "base_depth" => baseDepth
          | "offset" => offset | "cur_node" => curNode | "k" => k | "lz" => lz | _ => 0
        boolVal := fun _ => false }
    LeanSonic.Core.LowRustIR.evalBool env irSamplingIndexContinue995Expr =
      samplingIndexContinue995 idx len ∧
    LeanSonic.Core.LowRustIR.evalBool env irSamplingShouldTruncateTopK995Expr =
      samplingShouldTruncateTopK995 topK candLen ∧
    LeanSonic.Core.LowRustIR.evalU64 env irShortlistEffectiveKSup995Expr =
      shortlistEffectiveKSup995 idsLen qLen ∧
    LeanSonic.Core.LowRustIR.evalBool env irShortlistLoopContinue995Expr =
      shortlistLoopContinue995 j kSup ∧
    LeanSonic.Core.LowRustIR.evalBool env irShortlistDraftInSupport995Expr =
      shortlistDraftInSupport995 draftIdx kSup ∧
    LeanSonic.Core.LowRustIR.evalU64 env irTreeVerifyCap995Expr =
      treeVerifyCap995 maxVerifyBatch ∧
    LeanSonic.Core.LowRustIR.evalU64 env irTreeRootWidth995Expr =
      treeRootWidth995 rootWidth branchesLen ∧
    LeanSonic.Core.LowRustIR.evalBool env irTreeBranchStepContinue995Expr =
      treeBranchStepContinue995 d branchLen branchDepth nodesLen cap ∧
    LeanSonic.Core.LowRustIR.evalU64 env irTreeChildDepth995Expr =
      treeChildDepth995 baseDepth offset ∧
    LeanSonic.Core.LowRustIR.evalBool env irTreeTraversalActive995Expr =
      treeTraversalActive995 curNode nodesLen ∧
    LeanSonic.Core.LowRustIR.evalU64 env irClzllSanitizeWord995Expr =
      clzllSanitizeWord995 k ∧
    LeanSonic.Core.LowRustIR.evalU64 env irClzllShiftCap995Expr =
      clzllShiftCap995 lz := by
  have hm : Nat.min (2 ^ 64 - 1) 0 = 0 ∧ Nat.min (2 ^ 64 - 1) 1 = 1 ∧
    Nat.min (2 ^ 64 - 1) 16 = 16 ∧ Nat.min (2 ^ 64 - 1) 40 = 40 := by decide
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · simp [irSamplingIndexContinue995Expr, samplingIndexContinue995,
      LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool]
  · simp [irSamplingShouldTruncateTopK995Expr, samplingShouldTruncateTopK995,
      LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool,
      LeanSonic.Core.HardwareAxioms.u64MaxNat, hm]
  · simp [irShortlistEffectiveKSup995Expr, shortlistEffectiveKSup995, shortlistKSup995,
      LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.HardwareAxioms.u64MaxNat, hm]
  · simp only [irShortlistLoopContinue995Expr, shortlistLoopContinue995, shortlistKSup995,
      LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool,
      LeanSonic.Core.HardwareAxioms.u64MaxNat, hm]; rfl
  · simp only [irShortlistDraftInSupport995Expr, shortlistDraftInSupport995, shortlistKSup995,
      LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool,
      LeanSonic.Core.HardwareAxioms.u64MaxNat, hm]; rfl
  · simp [irTreeVerifyCap995Expr, treeVerifyCap995,
      LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.HardwareAxioms.u64MaxNat, hm]
  · simp [irTreeRootWidth995Expr, treeRootWidth995, LeanSonic.Core.LowRustIR.evalU64]
  · simp only [irTreeBranchStepContinue995Expr, treeBranchStepContinue995,
      LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool]
  · simp [irTreeChildDepth995Expr, treeChildDepth995,
      LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.HardwareAxioms.u64MaxNat, hm]
  · simp [irTreeTraversalActive995Expr, treeTraversalActive995,
      LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool]
  · simp only [irClzllSanitizeWord995Expr, clzllSanitizeWord995,
      LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool,
      LeanSonic.Core.HardwareAxioms.u64MaxNat, hm]
    cases k <;> rfl
  · simp [irClzllShiftCap995Expr, clzllShiftCap995,
      LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.HardwareAxioms.u64MaxNat, hm]

/-! ## Issue #998: Unified Shortlist Support Partition (`scan` == `verify`) -/

/-- Canonical shortlist support length shared by BOTH `shortlist_single_pass_scan` and
    `shortlist_leviathan_verify` (Issue #998). Depends ONLY on `idsLen` and `16`, never on
    `qLen`, so short `support_q` cannot drop scanned support logits from verification. -/
def shortlistSupportLen998 (idsLen : Nat) : Nat :=
  Nat.min idsLen shortlistKSup995

/-- Bounds predicate for reading `support_q[j]` during verification (missing entries default to `0.0`). -/
def shortlistQSlotInBounds998 (j qLen : Nat) : Bool :=
  decide (j < qLen)

theorem shortlist_support_len_bounds_998 (idsLen : Nat) :
    shortlistSupportLen998 idsLen ≤ idsLen ∧
    shortlistSupportLen998 idsLen ≤ shortlistKSup995 := by
  exact ⟨Nat.min_le_left _ _, Nat.min_le_right _ _⟩

theorem shortlist_support_partition_preserves_all_scanned_998 (idsLen qLen j : Nat)
    (h : j < shortlistSupportLen998 idsLen) :
    j < idsLen ∧ j < shortlistKSup995 ∧
    (shortlistQSlotInBounds998 j qLen = true ↔ j < qLen) := by
  have hb := shortlist_support_len_bounds_998 idsLen
  exact ⟨Nat.lt_of_lt_of_le h hb.1, Nat.lt_of_lt_of_le h hb.2, by
    simp [shortlistQSlotInBounds998]⟩

def irShortlistSupportLen998Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .min (.var "ids_len") (.lit shortlistKSup995)

def irShortlistSupportLen998Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "shortlist_support_len_998_ir"
    doc := "Lean #998 LowRustIR: unified scan/verify shortlist support length min(ids_len, 16) independent of q_len."
    params := [("ids_len", .u64)]
    body := .retU64 irShortlistSupportLen998Expr }

def irShortlistQSlotInBounds998Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .lt (.var "j") (.var "q_len")

def irShortlistQSlotInBounds998Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "shortlist_q_slot_in_bounds_998_ir"
    doc := "Lean #998 LowRustIR: exact draft-probability index guard (j < q_len); out-of-range defaults to 0.0."
    params := [("j", .u64), ("q_len", .u64)]
    body := .retBool irShortlistQSlotInBounds998Expr }

def shortlistSupportLowRustIr998Fns : List LeanSonic.Core.LowRustIR.FnDecl :=
  [ irShortlistSupportLen998Fn, irShortlistQSlotInBounds998Fn ]

theorem ir_shortlist_support_998_exact (idsLen j qLen : Nat) :
    let env : LeanSonic.Core.LowRustIR.Env :=
      { u64Val := fun s =>
          match s with
          | "ids_len" => idsLen
          | "j" => j
          | "q_len" => qLen
          | _ => 0
        boolVal := fun _ => false }
    LeanSonic.Core.LowRustIR.evalU64 env irShortlistSupportLen998Expr =
      shortlistSupportLen998 idsLen ∧
    LeanSonic.Core.LowRustIR.evalBool env irShortlistQSlotInBounds998Expr =
      shortlistQSlotInBounds998 j qLen := by
  have hMin16 : Nat.min (2 ^ 64 - 1) 16 = 16 := by decide
  refine ⟨?_, ?_⟩
  · simp [irShortlistSupportLen998Expr, shortlistSupportLen998, shortlistKSup995,
      LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.HardwareAxioms.u64MaxNat, hMin16]
  · simp [irShortlistQSlotInBounds998Expr, shortlistQSlotInBounds998,
      LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool]

/-! ## Issue #999: `copy_run` & `draft_long_context` Search Window & Cyclic Reuse SSOT -/

def draftLongCtxNumGrams999 : Nat := 5
def draftLongCtxWin3Gram999 : Nat := 4096
def draftLongCtxWin2Gram999 : Nat := 2048

def draftLongCtxGram999 (idx : Nat) : Nat :=
  if idx = 0 then 8
  else if idx = 1 then 6
  else if idx = 2 then 4
  else if idx = 3 then 3
  else 2

def draftLongCtxWin999 (idx : Nat) : Nat :=
  if idx = 3 then draftLongCtxWin3Gram999
  else if idx = 4 then draftLongCtxWin2Gram999
  else LeanSonic.Core.HardwareAxioms.u64MaxNat

def suffixWindowMinEnd999 (n gram win : Nat) : Nat :=
  Nat.max gram ((n - 1) - win)

def suffixGramLoopContinue999 (idx : Nat) : Bool :=
  decide (idx < draftLongCtxNumGrams999)

def suffixRevEndContinue999 (endPos minEnd : Nat) : Bool :=
  decide (minEnd ≤ endPos)

def suffixEmitStepContinue999 (i maxK : Nat) : Bool :=
  decide (i < maxK)

def suffixReuseFromHistory999 (endPos i n : Nat) : Bool :=
  decide (endPos + i < n)

def suffixCyclicOutIdx999 (endPos i n : Nat) : Nat :=
  i - (n - endPos)

theorem suffix_window_min_end_bounds_999 (n gram win : Nat) (h : gram < n) :
    gram ≤ suffixWindowMinEnd999 n gram win ∧
    suffixWindowMinEnd999 n gram win < n := by
  unfold suffixWindowMinEnd999
  constructor
  · exact Nat.le_max_left _ _
  · exact Nat.max_lt.mpr ⟨h, by omega⟩

theorem suffix_rev_end_in_bounds_999 (n gram win endPos : Nat)
    (hGram : gram < n) (hEndLt : endPos < n)
    (hCont : suffixRevEndContinue999 endPos (suffixWindowMinEnd999 n gram win) = true) :
    gram ≤ endPos ∧ endPos < n := by
  have hMin := (suffix_window_min_end_bounds_999 n gram win hGram).1
  have hGe : suffixWindowMinEnd999 n gram win ≤ endPos := by
    simpa [suffixRevEndContinue999] using hCont
  exact ⟨Nat.le_trans hMin hGe, hEndLt⟩

theorem suffix_cyclic_out_idx_strictly_lt_999 (endPos i n : Nat)
    (hEndLt : endPos < n) (hWrap : suffixReuseFromHistory999 endPos i n = false) :
    suffixCyclicOutIdx999 endPos i n < i := by
  have hGe : ¬ (endPos + i < n) := by
    simpa [suffixReuseFromHistory999] using hWrap
  unfold suffixCyclicOutIdx999
  omega

theorem draft_long_ctx_window_boundaries_999 :
    suffixWindowMinEnd999 2051 2 draftLongCtxWin2Gram999 = 2 ∧
    suffixWindowMinEnd999 2052 2 draftLongCtxWin2Gram999 = 3 ∧
    suffixWindowMinEnd999 4100 3 draftLongCtxWin3Gram999 = 3 ∧
    suffixWindowMinEnd999 4101 3 draftLongCtxWin3Gram999 = 4 := by
  decide

def irDraftLongCtxGram999Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .ite (.eq (.var "idx") (.lit 0)) (.lit 8)
    (.ite (.eq (.var "idx") (.lit 1)) (.lit 6)
      (.ite (.eq (.var "idx") (.lit 2)) (.lit 4)
        (.ite (.eq (.var "idx") (.lit 3)) (.lit 3) (.lit 2))))

def irDraftLongCtxGram999Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "draft_long_ctx_gram_999_ir"
    doc := "Lean #999 LowRustIR: long-context N-gram schedule [8, 6, 4, 3, 2]."
    params := [("idx", .u64)]
    body := .retU64 irDraftLongCtxGram999Expr }

def irDraftLongCtxWin999Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .ite (.eq (.var "idx") (.lit 3)) (.lit draftLongCtxWin3Gram999)
    (.ite (.eq (.var "idx") (.lit 4)) (.lit draftLongCtxWin2Gram999)
      (.lit LeanSonic.Core.HardwareAxioms.u64MaxNat))

def irDraftLongCtxWin999Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "draft_long_ctx_win_999_ir"
    doc := "Lean #999 LowRustIR: search window per gram (full for 8/6/4, 4096 for 3-gram, 2048 for 2-gram)."
    params := [("idx", .u64)]
    body := .retU64 irDraftLongCtxWin999Expr }

def irSuffixWindowMinEnd999Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .max (.var "gram") (.satSub (.satSub (.var "n") (.lit 1)) (.var "win"))

def irSuffixWindowMinEnd999Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "suffix_window_min_end_999_ir"
    doc := "Lean #999 LowRustIR: exact lower bound max(gram, (n - 1) - win) in [gram, n)."
    params := [("n", .u64), ("gram", .u64), ("win", .u64)]
    body := .retU64 irSuffixWindowMinEnd999Expr }

def irSuffixGramLoopContinue999Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .lt (.var "idx") (.lit draftLongCtxNumGrams999)

def irSuffixGramLoopContinue999Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "suffix_gram_loop_continue_999_ir"
    doc := "Lean #999 LowRustIR: outer gram-schedule loop guard (idx < 5)."
    params := [("idx", .u64)]
    body := .retBool irSuffixGramLoopContinue999Expr }

def irSuffixRevEndContinue999Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .le (.var "min_end") (.var "end_pos")

def irSuffixRevEndContinue999Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "suffix_rev_end_continue_999_ir"
    doc := "Lean #999 LowRustIR: reverse suffix-scan loop guard (min_end <= end_pos)."
    params := [("end_pos", .u64), ("min_end", .u64)]
    body := .retBool irSuffixRevEndContinue999Expr }

def irSuffixEmitStepContinue999Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .lt (.var "i") (.var "max_k")

def irSuffixEmitStepContinue999Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "suffix_emit_step_continue_999_ir"
    doc := "Lean #999 LowRustIR: continuation emit loop guard (i < max_k)."
    params := [("i", .u64), ("max_k", .u64)]
    body := .retBool irSuffixEmitStepContinue999Expr }

def irSuffixReuseFromHistory999Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .lt (.satAdd (.var "end_pos") (.var "i")) (.var "n")

def irSuffixReuseFromHistory999Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "suffix_reuse_from_history_999_ir"
    doc := "Lean #999 LowRustIR: history vs cyclic output-reuse switch (end_pos + i < n)."
    params := [("end_pos", .u64), ("i", .u64), ("n", .u64)]
    body := .retBool irSuffixReuseFromHistory999Expr }

def irSuffixCyclicOutIdx999Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .satSub (.var "i") (.satSub (.var "n") (.var "end_pos"))

def irSuffixCyclicOutIdx999Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "suffix_cyclic_out_idx_999_ir"
    doc := "Lean #999 LowRustIR: cyclic output-reuse index i - (n - end_pos) < i."
    params := [("end_pos", .u64), ("i", .u64), ("n", .u64)]
    body := .retU64 irSuffixCyclicOutIdx999Expr }

def suffixCopyRunLongCtxLowRustIr999Fns : List LeanSonic.Core.LowRustIR.FnDecl :=
  [ irDraftLongCtxGram999Fn
  , irDraftLongCtxWin999Fn
  , irSuffixWindowMinEnd999Fn
  , irSuffixGramLoopContinue999Fn
  , irSuffixRevEndContinue999Fn
  , irSuffixEmitStepContinue999Fn
  , irSuffixReuseFromHistory999Fn
  , irSuffixCyclicOutIdx999Fn ]

theorem ir_draft_long_ctx_schedule_999_exact (idx : Nat) :
    let env : LeanSonic.Core.LowRustIR.Env :=
      { u64Val := fun s => if s = "idx" then idx else 0, boolVal := fun _ => false }
    LeanSonic.Core.LowRustIR.evalU64 env irDraftLongCtxGram999Expr = draftLongCtxGram999 idx ∧
    LeanSonic.Core.LowRustIR.evalU64 env irDraftLongCtxWin999Expr = draftLongCtxWin999 idx ∧
    LeanSonic.Core.LowRustIR.evalBool env irSuffixGramLoopContinue999Expr =
      suffixGramLoopContinue999 idx := by
  have hMin : Nat.min (2 ^ 64 - 1) (2 ^ 64 - 1) = 2 ^ 64 - 1 := Nat.min_self _
  refine ⟨?_, ?_, ?_⟩
  · rcases idx with _ | _ | _ | _ | _ | k <;>
      simp [irDraftLongCtxGram999Expr, draftLongCtxGram999,
        LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool,
        LeanSonic.Core.HardwareAxioms.u64MaxNat]
  · rcases idx with _ | _ | _ | _ | _ | k <;>
      simp [irDraftLongCtxWin999Expr, draftLongCtxWin999,
        draftLongCtxWin3Gram999, draftLongCtxWin2Gram999,
        LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool,
        LeanSonic.Core.HardwareAxioms.u64MaxNat, hMin]
  · simp [irSuffixGramLoopContinue999Expr, suffixGramLoopContinue999, draftLongCtxNumGrams999,
      LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool,
      LeanSonic.Core.HardwareAxioms.u64MaxNat]; rfl

theorem ir_suffix_copy_run_guards_999_exact (n gram win endPos minEnd i maxK : Nat)
    (hNoOv : endPos + i ≤ LeanSonic.Core.HardwareAxioms.u64MaxNat) :
    let env : LeanSonic.Core.LowRustIR.Env :=
      { u64Val := fun s =>
          match s with
          | "n" => n | "gram" => gram | "win" => win | "end_pos" => endPos
          | "min_end" => minEnd | "i" => i | "max_k" => maxK | _ => 0
        boolVal := fun _ => false }
    LeanSonic.Core.LowRustIR.evalU64 env irSuffixWindowMinEnd999Expr =
      suffixWindowMinEnd999 n gram win ∧
    LeanSonic.Core.LowRustIR.evalBool env irSuffixRevEndContinue999Expr =
      suffixRevEndContinue999 endPos minEnd ∧
    LeanSonic.Core.LowRustIR.evalBool env irSuffixEmitStepContinue999Expr =
      suffixEmitStepContinue999 i maxK ∧
    LeanSonic.Core.LowRustIR.evalBool env irSuffixReuseFromHistory999Expr =
      suffixReuseFromHistory999 endPos i n ∧
    LeanSonic.Core.LowRustIR.evalU64 env irSuffixCyclicOutIdx999Expr =
      suffixCyclicOutIdx999 endPos i n := by
  have hMin1 : Nat.min (2 ^ 64 - 1) 1 = 1 := by decide
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · simp [irSuffixWindowMinEnd999Expr, suffixWindowMinEnd999,
      LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.HardwareAxioms.u64MaxNat, hMin1]
  · simp [irSuffixRevEndContinue999Expr, suffixRevEndContinue999,
      LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool]
  · simp [irSuffixEmitStepContinue999Expr, suffixEmitStepContinue999,
      LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool]
  · simp only [irSuffixReuseFromHistory999Expr, suffixReuseFromHistory999,
      LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool,
      LeanSonic.Core.HardwareAxioms.satAdd64]
    have hSat : LeanSonic.Core.HardwareAxioms.u64MaxNat.min (endPos + i) = endPos + i :=
      Nat.min_eq_right hNoOv
    rw [hSat]
  · simp [irSuffixCyclicOutIdx999Expr, suffixCyclicOutIdx999, LeanSonic.Core.LowRustIR.evalU64]

-- ============================================================================
-- Issue #1008: `spec_sampling.rs` Remaining Functions & Branch Guards LowRustIR SSOT
-- ============================================================================

def samplingDefaultSeed1008 : Nat := 42
def samplingDefaultTopK1008 : Nat := 0
def treeCfgDefaultRootWidth1008 : Nat := 2
def treeCfgDefaultBranchDepth1008 : Nat := 2
def treeCfgDefaultTailLen1008 : Nat := 3
def treeCfgDefaultMaxVerifyBatch1008 : Nat := 8
def diracSuffixSupportLen1008 : Nat := 1
def draftTempDefaultConfPct1008 : Nat := 50
def draftTempDefaultAlphaPct1008 : Nat := 20

def samplingIsGreedyBits1008 (isFinite tempPos : Nat) : Bool :=
  decide (isFinite = 0) || decide (tempPos = 0)

def sparseProbIdMatches1008 (id tok : Nat) : Bool :=
  decide (id = tok)

def clzllGumbelUsesLog1p1008 (vLtHalf : Nat) : Bool :=
  !decide (vLtHalf = 0)

def treeNodeHasParent1008 (hasParent parentIdx targetIdx : Nat) : Bool :=
  (!decide (hasParent = 0)) && decide (parentIdx = targetIdx)

def draftTempCapDisabled1008 (capPos targetFinite targetPos : Nat) : Bool :=
  decide (capPos = 0) || decide (targetFinite = 0) || decide (targetPos = 0)

def draftTempObserveValid1008 (drafted : Nat) : Bool :=
  !decide (drafted = 0)

def draftTempAcceptedClamped1008 (accepted drafted : Nat) : Nat :=
  Nat.min accepted drafted

def coupledVerifySubkey1008 (slot : Nat) : Nat :=
  slot

def irSamplingDefaultSeed1008Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "sampling_default_seed_1008_ir"
    doc := "Lean #1008 LowRustIR: default deterministic SplitMix64 sampling seed (42)."
    params := []
    body := .retU64 (.lit samplingDefaultSeed1008) }

def irSamplingDefaultTopK1008Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "sampling_default_top_k_1008_ir"
    doc := "Lean #1008 LowRustIR: default SamplingConfig top_k (0 = disabled)."
    params := []
    body := .retU64 (.lit samplingDefaultTopK1008) }

def irSamplingIsGreedyBits1008Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .or (.eq (.var "is_finite") (.lit 0)) (.eq (.var "temp_pos") (.lit 0))

def irSamplingIsGreedyBits1008Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "sampling_is_greedy_bits_1008_ir"
    doc := "Lean #1008 LowRustIR: greedy predicate (!temperature.is_finite() || temperature <= 0.0)."
    params := [("is_finite", .u64), ("temp_pos", .u64)]
    body := .retBool irSamplingIsGreedyBits1008Expr }

def irSparseProbIdMatches1008Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .eq (.var "id") (.var "tok")

def irSparseProbIdMatches1008Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "sparse_prob_id_matches_1008_ir"
    doc := "Lean #1008 LowRustIR: sparse distribution token-ID match guard."
    params := [("id", .u64), ("tok", .u64)]
    body := .retBool irSparseProbIdMatches1008Expr }

def irClzllGumbelUsesLog1p1008Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .not (.eq (.var "v_lt_half") (.lit 0))

def irClzllGumbelUsesLog1p1008Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "clzll_gumbel_uses_log1p_1008_ir"
    doc := "Lean #1008 LowRustIR: tail-exact Gumbel branch selector (-log1p(-v) when v < 0.5)."
    params := [("v_lt_half", .u64)]
    body := .retBool irClzllGumbelUsesLog1p1008Expr }

def irTreeCfgDefaultRootWidth1008Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "tree_cfg_default_root_width_1008_ir"
    doc := "Lean #1008 LowRustIR: default TailGraftedTreeConfig root_width (2)."
    params := []
    body := .retU64 (.lit treeCfgDefaultRootWidth1008) }

def irTreeCfgDefaultBranchDepth1008Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "tree_cfg_default_branch_depth_1008_ir"
    doc := "Lean #1008 LowRustIR: default TailGraftedTreeConfig branch_depth (2)."
    params := []
    body := .retU64 (.lit treeCfgDefaultBranchDepth1008) }

def irTreeCfgDefaultTailLen1008Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "tree_cfg_default_tail_len_1008_ir"
    doc := "Lean #1008 LowRustIR: default TailGraftedTreeConfig tail_len (3)."
    params := []
    body := .retU64 (.lit treeCfgDefaultTailLen1008) }

def irTreeCfgDefaultMaxVerifyBatch1008Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "tree_cfg_default_max_verify_batch_1008_ir"
    doc := "Lean #1008 LowRustIR: default TailGraftedTreeConfig max_verify_batch (8)."
    params := []
    body := .retU64 (.lit treeCfgDefaultMaxVerifyBatch1008) }

def irTreeNodeHasParent1008Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .and (.not (.eq (.var "has_parent") (.lit 0))) (.eq (.var "parent_idx") (.var "target_idx"))

def irTreeNodeHasParent1008Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "tree_node_has_parent_1008_ir"
    doc := "Lean #1008 LowRustIR: TailGraftedTree::children_of parent-index match predicate."
    params := [("has_parent", .u64), ("parent_idx", .u64), ("target_idx", .u64)]
    body := .retBool irTreeNodeHasParent1008Expr }

def irDiracSuffixSupportLen1008Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "dirac_suffix_support_len_1008_ir"
    doc := "Lean #1008 LowRustIR: Dirac point-mass suffix distribution support cardinality (1)."
    params := []
    body := .retU64 (.lit diracSuffixSupportLen1008) }

def irDraftTempDefaultConfPct1008Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "draft_temp_default_conf_pct_1008_ir"
    doc := "Lean #1008 LowRustIR: default DraftTempCapController ema_conf percent (50 -> 0.5)."
    params := []
    body := .retU64 (.lit draftTempDefaultConfPct1008) }

def irDraftTempDefaultAlphaPct1008Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "draft_temp_default_alpha_pct_1008_ir"
    doc := "Lean #1008 LowRustIR: default DraftTempCapController alpha percent (20 -> 0.2)."
    params := []
    body := .retU64 (.lit draftTempDefaultAlphaPct1008) }

def irDraftTempCapDisabled1008Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .or
    (.or (.eq (.var "cap_pos") (.lit 0)) (.eq (.var "target_finite") (.lit 0)))
    (.eq (.var "target_pos") (.lit 0))

def irDraftTempCapDisabled1008Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "draft_temp_cap_disabled_1008_ir"
    doc := "Lean #1008 LowRustIR: DraftTempCapController bypass guard (disabled/non-positive temp)."
    params := [("cap_pos", .u64), ("target_finite", .u64), ("target_pos", .u64)]
    body := .retBool irDraftTempCapDisabled1008Expr }

def irDraftTempObserveValid1008Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .not (.eq (.var "drafted") (.lit 0))

def irDraftTempObserveValid1008Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "draft_temp_observe_valid_1008_ir"
    doc := "Lean #1008 LowRustIR: DraftTempCapController::observe_acceptance non-zero drafted guard."
    params := [("drafted", .u64)]
    body := .retBool irDraftTempObserveValid1008Expr }

def irDraftTempAcceptedClamped1008Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .min (.var "accepted") (.var "drafted")

def irDraftTempAcceptedClamped1008Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "draft_temp_accepted_clamped_1008_ir"
    doc := "Lean #1008 LowRustIR: bounded acceptance numerator min(accepted, drafted) <= drafted."
    params := [("accepted", .u64), ("drafted", .u64)]
    body := .retU64 irDraftTempAcceptedClamped1008Expr }

def irCoupledVerifySubkey1008Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .var "slot"

def irCoupledVerifySubkey1008Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "coupled_verify_subkey_1008_ir"
    doc := "Lean #1008 LowRustIR: distinct counter-RNG subkey slot (0=draft, 1=accept, 2=resample)."
    params := [("slot", .u64)]
    body := .retU64 irCoupledVerifySubkey1008Expr }

def specSamplingRemainingLowRustIr1008Fns : List LeanSonic.Core.LowRustIR.FnDecl :=
  [ irSamplingDefaultSeed1008Fn
  , irSamplingDefaultTopK1008Fn
  , irSamplingIsGreedyBits1008Fn
  , irSparseProbIdMatches1008Fn
  , irClzllGumbelUsesLog1p1008Fn
  , irTreeCfgDefaultRootWidth1008Fn
  , irTreeCfgDefaultBranchDepth1008Fn
  , irTreeCfgDefaultTailLen1008Fn
  , irTreeCfgDefaultMaxVerifyBatch1008Fn
  , irTreeNodeHasParent1008Fn
  , irDiracSuffixSupportLen1008Fn
  , irDraftTempDefaultConfPct1008Fn
  , irDraftTempDefaultAlphaPct1008Fn
  , irDraftTempCapDisabled1008Fn
  , irDraftTempObserveValid1008Fn
  , irDraftTempAcceptedClamped1008Fn
  , irCoupledVerifySubkey1008Fn ]

theorem ir_spec_sampling_remaining_guards_1008_exact
    (isFinite tempPos id tok vLtHalf hasParent parentIdx targetIdx
      capPos targetFinite targetPos drafted accepted slot : Nat) :
    let env : LeanSonic.Core.LowRustIR.Env :=
      { u64Val := fun s =>
          match s with
          | "is_finite" => isFinite | "temp_pos" => tempPos | "id" => id | "tok" => tok
          | "v_lt_half" => vLtHalf | "has_parent" => hasParent | "parent_idx" => parentIdx
          | "target_idx" => targetIdx | "cap_pos" => capPos | "target_finite" => targetFinite
          | "target_pos" => targetPos | "drafted" => drafted | "accepted" => accepted
          | "slot" => slot | _ => 0
        boolVal := fun _ => false }
    LeanSonic.Core.LowRustIR.evalBool env irSamplingIsGreedyBits1008Expr =
      samplingIsGreedyBits1008 isFinite tempPos ∧
    LeanSonic.Core.LowRustIR.evalBool env irSparseProbIdMatches1008Expr =
      sparseProbIdMatches1008 id tok ∧
    LeanSonic.Core.LowRustIR.evalBool env irClzllGumbelUsesLog1p1008Expr =
      clzllGumbelUsesLog1p1008 vLtHalf ∧
    LeanSonic.Core.LowRustIR.evalBool env irTreeNodeHasParent1008Expr =
      treeNodeHasParent1008 hasParent parentIdx targetIdx ∧
    LeanSonic.Core.LowRustIR.evalBool env irDraftTempCapDisabled1008Expr =
      draftTempCapDisabled1008 capPos targetFinite targetPos ∧
    LeanSonic.Core.LowRustIR.evalBool env irDraftTempObserveValid1008Expr =
      draftTempObserveValid1008 drafted ∧
    LeanSonic.Core.LowRustIR.evalU64 env irDraftTempAcceptedClamped1008Expr =
      draftTempAcceptedClamped1008 accepted drafted ∧
    LeanSonic.Core.LowRustIR.evalU64 env irCoupledVerifySubkey1008Expr =
      coupledVerifySubkey1008 slot := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
    simp [irSamplingIsGreedyBits1008Expr, samplingIsGreedyBits1008,
      irSparseProbIdMatches1008Expr, sparseProbIdMatches1008,
      irClzllGumbelUsesLog1p1008Expr, clzllGumbelUsesLog1p1008,
      irTreeNodeHasParent1008Expr, treeNodeHasParent1008,
      irDraftTempCapDisabled1008Expr, draftTempCapDisabled1008,
      irDraftTempObserveValid1008Expr, draftTempObserveValid1008,
      irDraftTempAcceptedClamped1008Expr, draftTempAcceptedClamped1008,
      irCoupledVerifySubkey1008Expr, coupledVerifySubkey1008,
      LeanSonic.Core.LowRustIR.evalBool, LeanSonic.Core.LowRustIR.evalU64]

theorem spec_sampling_defaults_and_bounds_1008 (accepted drafted : Nat) :
    1 + treeCfgDefaultRootWidth1008 * treeCfgDefaultBranchDepth1008 + treeCfgDefaultTailLen1008 =
      treeCfgDefaultMaxVerifyBatch1008 ∧
    draftTempAcceptedClamped1008 accepted drafted ≤ drafted ∧
    draftTempDefaultConfPct1008 ≤ 100 ∧
    draftTempDefaultAlphaPct1008 ≤ 100 ∧
    coupledVerifySubkey1008 0 ≠ coupledVerifySubkey1008 1 ∧
    coupledVerifySubkey1008 1 ≠ coupledVerifySubkey1008 2 ∧
    coupledVerifySubkey1008 0 ≠ coupledVerifySubkey1008 2 := by
  refine ⟨by decide, Nat.min_le_right _ _, by decide, by decide, by decide, by decide, by decide⟩

-- ============================================================================
-- Issue #1007: `spec_curvek.rs` Remaining Loops, Bounds & Functions LowRustIR SSOT
-- ============================================================================

def curveKCostDefaultExperts1007 : Nat := 256
def curveKCostDefaultTopK1007 : Nat := 8
def curveKCtrlProbeInterval1007 : Nat := 12
def suffixShortSearchWin1007 : Nat := 2048
def suffixShortNumGrams1007 : Nat := 3
def foresparkDefaultMaxK1007 : Nat := 7

def curveKClampK1007 (k : Nat) : Nat := Nat.min k curveKMaxK928
def curveKClampB1007 (b : Nat) : Nat := Nat.max b 1
def curveKClampExperts1007 (e : Nat) : Nat := Nat.max e curveKMaxK928
def curveKIdxLt1007 (idx limit : Nat) : Bool := decide (idx < limit)
def curveKIdxLe1007 (idx limit : Nat) : Bool := decide (idx ≤ limit)
def curveKSnapBucketFits1007 (bk b : Nat) : Bool := decide (bk ≤ b)
def tapsParentIdxClamped1007 (parent i : Nat) : Nat := Nat.min parent (i - 1)
def tapsBucketValid1007 (bk maxBudget : Nat) : Bool :=
  (!decide (bk = 0)) && decide (bk ≤ maxBudget)
def curveKCtrlShouldProbe1007 (probeInterval zeroStreak : Nat) : Bool :=
  (!decide (probeInterval = 0)) && decide (probeInterval ≤ zeroStreak)
def suffixShortGram1007 (idx : Nat) : Nat :=
  if idx = 0 then 4 else if idx = 1 then 3 else 2
def suffixShortPosContinue1007 (pos startMin gram : Nat) : Bool :=
  decide (LeanSonic.Core.HardwareAxioms.satAdd64 startMin gram ≤ pos)
def foresparkBucketCovers1007 (b rows : Nat) : Bool := decide (rows ≤ b)

def irCurveKClampK1007Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .min (.var "k") (.lit curveKMaxK928)
def irCurveKClampK1007Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "curvek_clamp_k_1007_ir"
    doc := "Lean #1007 LowRustIR: clamp draft length k to CURVEK_MAX_K (16)."
    params := [("k", .u64)]
    body := .retU64 irCurveKClampK1007Expr }

def irCurveKClampB1007Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .max (.var "b") (.lit 1)
def irCurveKClampB1007Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "curvek_clamp_b_1007_ir"
    doc := "Lean #1007 LowRustIR: clamp active slot count b >= 1."
    params := [("b", .u64)]
    body := .retU64 irCurveKClampB1007Expr }

def irCurveKClampExperts1007Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .max (.var "e") (.lit curveKMaxK928)
def irCurveKClampExperts1007Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "curvek_clamp_experts_1007_ir"
    doc := "Lean #1007 LowRustIR: clamp MoE expert count >= 16."
    params := [("e", .u64)]
    body := .retU64 irCurveKClampExperts1007Expr }

def irCurveKCostDefaultExperts1007Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "curvek_cost_default_experts_1007_ir"
    doc := "Lean #1007 LowRustIR: Qwen4-35B-A3B default MoE expert count (256)."
    params := []
    body := .retU64 (.lit curveKCostDefaultExperts1007) }

def irCurveKCostDefaultTopK1007Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "curvek_cost_default_top_k_1007_ir"
    doc := "Lean #1007 LowRustIR: default MoE active top-k experts (8)."
    params := []
    body := .retU64 (.lit curveKCostDefaultTopK1007) }

def irCurveKIdxLt1007Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .lt (.var "idx") (.var "limit")
def irCurveKIdxLt1007Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "curvek_idx_lt_1007_ir"
    doc := "Lean #1007 LowRustIR: strict bounded loop guard idx < limit."
    params := [("idx", .u64), ("limit", .u64)]
    body := .retBool irCurveKIdxLt1007Expr }

def irCurveKIdxLe1007Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .le (.var "idx") (.var "limit")
def irCurveKIdxLe1007Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "curvek_idx_le_1007_ir"
    doc := "Lean #1007 LowRustIR: inclusive bounded loop guard idx <= limit."
    params := [("idx", .u64), ("limit", .u64)]
    body := .retBool irCurveKIdxLe1007Expr }

def irCurveKSnapBucketFits1007Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .le (.var "bk") (.var "b")
def irCurveKSnapBucketFits1007Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "curvek_snap_bucket_fits_1007_ir"
    doc := "Lean #1007 LowRustIR: CUDA Graph bucket snap guard bk <= b."
    params := [("bk", .u64), ("b", .u64)]
    body := .retBool irCurveKSnapBucketFits1007Expr }

def irTapsParentIdxClamped1007Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .min (.var "parent") (.satSub (.var "i") (.lit 1))
def irTapsParentIdxClamped1007Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "taps_parent_idx_clamped_1007_ir"
    doc := "Lean #1007 LowRustIR: TAPS parent index clamp min(parent, i - 1) < i."
    params := [("parent", .u64), ("i", .u64)]
    body := .retU64 irTapsParentIdxClamped1007Expr }

def irTapsBucketValid1007Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .and (.not (.eq (.var "bk") (.lit 0))) (.le (.var "bk") (.var "max_budget"))
def irTapsBucketValid1007Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "taps_bucket_valid_1007_ir"
    doc := "Lean #1007 LowRustIR: TAPS verify bucket guard 0 < bk <= max_budget."
    params := [("bk", .u64), ("max_budget", .u64)]
    body := .retBool irTapsBucketValid1007Expr }

def irCurveKCtrlProbeInterval1007Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "curvek_ctrl_probe_interval_1007_ir"
    doc := "Lean #1007 LowRustIR: CurveKController periodic re-probe interval (12)."
    params := []
    body := .retU64 (.lit curveKCtrlProbeInterval1007) }

def irCurveKCtrlShouldProbe1007Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .and (.not (.eq (.var "probe_interval") (.lit 0)))
    (.le (.var "probe_interval") (.var "zero_streak"))
def irCurveKCtrlShouldProbe1007Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "curvek_ctrl_should_probe_1007_ir"
    doc := "Lean #1007 LowRustIR: CurveKController re-probe trigger guard."
    params := [("probe_interval", .u64), ("zero_streak", .u64)]
    body := .retBool irCurveKCtrlShouldProbe1007Expr }

def irSuffixShortGram1007Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .ite (.eq (.var "idx") (.lit 0)) (.lit 4)
    (.ite (.eq (.var "idx") (.lit 1)) (.lit 3) (.lit 2))
def irSuffixShortGram1007Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "suffix_short_gram_1007_ir"
    doc := "Lean #1007 LowRustIR: SuffixDrafter::draft_from_history N-gram schedule [4, 3, 2]."
    params := [("idx", .u64)]
    body := .retU64 irSuffixShortGram1007Expr }

def irSuffixShortNumGrams1007Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "suffix_short_num_grams_1007_ir"
    doc := "Lean #1007 LowRustIR: SuffixDrafter::draft_from_history N-gram count (3)."
    params := []
    body := .retU64 (.lit suffixShortNumGrams1007) }

def irSuffixShortSearchWin1007Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "suffix_short_search_win_1007_ir"
    doc := "Lean #1007 LowRustIR: SuffixDrafter::draft_from_history search window (2048)."
    params := []
    body := .retU64 (.lit suffixShortSearchWin1007) }

def irSuffixShortPosContinue1007Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .le (.satAdd (.var "start_min") (.var "gram")) (.var "pos")
def irSuffixShortPosContinue1007Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "suffix_short_pos_continue_1007_ir"
    doc := "Lean #1007 LowRustIR: reverse suffix scan guard pos >= start_min + gram."
    params := [("pos", .u64), ("start_min", .u64), ("gram", .u64)]
    body := .retBool irSuffixShortPosContinue1007Expr }

def irForesparkDefaultMaxK1007Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "forespark_default_max_k_1007_ir"
    doc := "Lean #1007 LowRustIR: default ForesparkConfig max_per_slot_k (7)."
    params := []
    body := .retU64 (.lit foresparkDefaultMaxK1007) }

def irForesparkBucketCovers1007Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .le (.var "rows") (.var "b")
def irForesparkBucketCovers1007Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "forespark_bucket_covers_1007_ir"
    doc := "Lean #1007 LowRustIR: FORESPARK next-bucket cover guard b >= rows."
    params := [("b", .u64), ("rows", .u64)]
    body := .retBool irForesparkBucketCovers1007Expr }

def specCurveKLowRustIr1007Fns : List LeanSonic.Core.LowRustIR.FnDecl :=
  [ irCurveKClampK1007Fn
  , irCurveKClampB1007Fn
  , irCurveKClampExperts1007Fn
  , irCurveKCostDefaultExperts1007Fn
  , irCurveKCostDefaultTopK1007Fn
  , irCurveKIdxLt1007Fn
  , irCurveKIdxLe1007Fn
  , irCurveKSnapBucketFits1007Fn
  , irTapsParentIdxClamped1007Fn
  , irTapsBucketValid1007Fn
  , irCurveKCtrlProbeInterval1007Fn
  , irCurveKCtrlShouldProbe1007Fn
  , irSuffixShortGram1007Fn
  , irSuffixShortNumGrams1007Fn
  , irSuffixShortSearchWin1007Fn
  , irSuffixShortPosContinue1007Fn
  , irForesparkDefaultMaxK1007Fn
  , irForesparkBucketCovers1007Fn ]

theorem ir_spec_curvek_bounds_1007_exact
    (k b e idx limit bk parent i maxBudget probeInterval zeroStreak pos startMin gram rows : Nat) :
    let env : LeanSonic.Core.LowRustIR.Env :=
      { u64Val := fun s =>
          match s with
          | "k" => k | "b" => b | "e" => e | "idx" => idx | "limit" => limit
          | "bk" => bk | "parent" => parent | "i" => i | "max_budget" => maxBudget
          | "probe_interval" => probeInterval | "zero_streak" => zeroStreak
          | "pos" => pos | "start_min" => startMin | "gram" => gram | "rows" => rows | _ => 0
        boolVal := fun _ => false }
    LeanSonic.Core.LowRustIR.evalU64 env irCurveKClampK1007Expr = curveKClampK1007 k ∧
    LeanSonic.Core.LowRustIR.evalU64 env irCurveKClampB1007Expr = curveKClampB1007 b ∧
    LeanSonic.Core.LowRustIR.evalU64 env irCurveKClampExperts1007Expr = curveKClampExperts1007 e ∧
    LeanSonic.Core.LowRustIR.evalBool env irCurveKIdxLt1007Expr = curveKIdxLt1007 idx limit ∧
    LeanSonic.Core.LowRustIR.evalBool env irCurveKIdxLe1007Expr = curveKIdxLe1007 idx limit ∧
    LeanSonic.Core.LowRustIR.evalBool env irCurveKSnapBucketFits1007Expr = curveKSnapBucketFits1007 bk b ∧
    LeanSonic.Core.LowRustIR.evalU64 env irTapsParentIdxClamped1007Expr = tapsParentIdxClamped1007 parent i ∧
    LeanSonic.Core.LowRustIR.evalBool env irTapsBucketValid1007Expr = tapsBucketValid1007 bk maxBudget ∧
    LeanSonic.Core.LowRustIR.evalBool env irCurveKCtrlShouldProbe1007Expr =
      curveKCtrlShouldProbe1007 probeInterval zeroStreak ∧
    LeanSonic.Core.LowRustIR.evalBool env irSuffixShortPosContinue1007Expr =
      suffixShortPosContinue1007 pos startMin gram ∧
    LeanSonic.Core.LowRustIR.evalBool env irForesparkBucketCovers1007Expr =
      foresparkBucketCovers1007 b rows := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
    simp [irCurveKClampK1007Expr, curveKClampK1007, irCurveKClampB1007Expr, curveKClampB1007,
      irCurveKClampExperts1007Expr, curveKClampExperts1007, irCurveKIdxLt1007Expr, curveKIdxLt1007,
      irCurveKIdxLe1007Expr, curveKIdxLe1007, irCurveKSnapBucketFits1007Expr, curveKSnapBucketFits1007,
      irTapsParentIdxClamped1007Expr, tapsParentIdxClamped1007, irTapsBucketValid1007Expr,
      tapsBucketValid1007, irCurveKCtrlShouldProbe1007Expr, curveKCtrlShouldProbe1007,
      irSuffixShortPosContinue1007Expr, suffixShortPosContinue1007,
      irForesparkBucketCovers1007Expr, foresparkBucketCovers1007,
      curveKMaxK928, LeanSonic.Core.HardwareAxioms.u64MaxNat,
      LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool]

theorem ir_suffix_short_gram_1007_exact (idx : Nat) :
    let env : LeanSonic.Core.LowRustIR.Env :=
      { u64Val := fun s => if s = "idx" then idx else 0, boolVal := fun _ => false }
    LeanSonic.Core.LowRustIR.evalU64 env irSuffixShortGram1007Expr = suffixShortGram1007 idx ∧
    2 ≤ suffixShortGram1007 idx ∧ suffixShortGram1007 idx ≤ 4 := by
  rcases idx with _ | _ | _ | k <;>
    simp [irSuffixShortGram1007Expr, suffixShortGram1007,
      LeanSonic.Core.HardwareAxioms.u64MaxNat,
      LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool]

theorem spec_curvek_safety_invariants_1007 (k b parent i : Nat) (hi : 0 < i) :
    curveKClampK1007 k ≤ curveKMaxK928 ∧
    1 ≤ curveKClampB1007 b ∧
    tapsParentIdxClamped1007 parent i < i ∧
    foresparkDefaultMaxK1007 ≤ curveKMaxK928 := by
  refine ⟨Nat.min_le_right _ _, Nat.le_max_right _ _, ?_, by decide⟩
  unfold tapsParentIdxClamped1007
  have hLe : Nat.min parent (i - 1) ≤ i - 1 := Nat.min_le_right _ _
  omega

-- ============================================================================
-- Issue #1013: Exact Nucleus (`top_p`) Cutoff Invariance & Tail-Exclusion
-- Recompute Guard (`spec_sampling.rs::truncated_distribution`)
-- ============================================================================

/-- Exact prefix mass sum of the first `k` sorted candidates (`#1013`). -/
def nucleusPrefixMass (ws : List Nat) (k : Nat) : Nat :=
  (ws.take k).sum

/-- Exact nucleus (`top_p`) cutoff specification (`#1013`):
    `1 ≤ k ≤ ws.length`, every proper prefix `0 < j < k` stays strictly below `pNum / denom * totalMass`,
    and including the `k`-th candidate reaches or exceeds `pNum / denom * totalMass` (or exhausts `ws`). -/
def nucleusSatisfiesCutoff (ws : List Nat) (totalMass pNum denom k : Nat) : Prop :=
  1 ≤ k ∧ k ≤ ws.length ∧
  (∀ j, 1 ≤ j → j < k → nucleusPrefixMass ws j * denom < pNum * totalMass) ∧
  (nucleusPrefixMass ws k * denom ≥ pNum * totalMass ∨ k = ws.length)

/-- Executable accumulator returning the exact nucleus keep count `k` (`#1013`). -/
def nucleusKeepAux (acc : Nat) : List Nat → Nat → Nat → Nat → Nat
  | [], _, _, _ => 0
  | w :: rest, totalMass, pNum, denom =>
      let acc' := acc + w
      if acc' * denom ≥ pNum * totalMass then 1
      else nucleusKeepAux acc' rest totalMass pNum denom + 1

def nucleusKeepCount (ws : List Nat) (totalMass pNum denom : Nat) : Nat :=
  nucleusKeepAux 0 ws totalMass pNum denom

private theorem nucleusKeepAux_spec (acc : Nat) (ws : List Nat) (totalMass pNum denom : Nat)
    (hne : ws ≠ []) :
    let k := nucleusKeepAux acc ws totalMass pNum denom
    1 ≤ k ∧ k ≤ ws.length ∧
    (∀ j, 1 ≤ j → j < k → (acc + nucleusPrefixMass ws j) * denom < pNum * totalMass) ∧
    ((acc + nucleusPrefixMass ws k) * denom ≥ pNum * totalMass ∨ k = ws.length) := by
  induction ws generalizing acc with
  | nil => exact False.elim (hne rfl)
  | cons w rest ih =>
    unfold nucleusKeepAux
    dsimp only
    by_cases hStop : (acc + w) * denom ≥ pNum * totalMass
    · simp only [hStop, ↓reduceIte]
      refine ⟨Nat.le_refl 1, by simp, fun _ _ h => by omega, Or.inl ?_⟩
      simp [nucleusPrefixMass]; exact hStop
    simp only [hStop, ↓reduceIte]
    cases rest with
    | nil =>
      simp only [nucleusKeepAux, Nat.zero_add, List.length_singleton]
      exact ⟨Nat.le_refl 1, Nat.le_refl 1, fun _ _ h => by omega, Or.inr trivial⟩
    | cons w2 rest2 =>
      rcases ih (acc + w) (List.cons_ne_nil _ _) with ⟨hk1, hkLe, hLtR, hGeR⟩
      refine ⟨by omega, by simp only [List.length_cons] at hkLe ⊢; omega, ?_, ?_⟩
      · intro j hj1 hjlt
        rcases j with _ | _ | j''
        · omega
        · simp only [nucleusPrefixMass, List.take_succ_cons, List.take_zero, List.sum_cons,
            List.sum_nil, Nat.add_zero]
          omega
        · have hStep := hLtR (j'' + 1) (by omega) (by omega)
          simp only [nucleusPrefixMass, List.take_succ_cons, List.sum_cons] at hStep ⊢
          have hAssoc : acc + (w + (w2 + (List.take j'' rest2).sum)) =
              acc + w + (w2 + (List.take j'' rest2).sum) := by omega
          rw [hAssoc]; exact hStep
      · rcases hGeR with hGe | hLen
        · left
          simp only [nucleusPrefixMass, List.take_succ_cons, List.sum_cons] at hGe ⊢
          have hAssoc : acc + (w + (List.take (nucleusKeepAux (acc + w) (w2 :: rest2) totalMass pNum denom) (w2 :: rest2)).sum) =
              acc + w + (List.take (nucleusKeepAux (acc + w) (w2 :: rest2) totalMass pNum denom) (w2 :: rest2)).sum := by omega
          rw [hAssoc]; exact hGe
        · right; simp [hLen]

/-- Theorem 1 (`#1013`): `nucleusKeepCount` satisfies the exact cutoff specification. -/
theorem nucleusKeepCount_satisfies_cutoff_1013 (ws : List Nat) (totalMass pNum denom : Nat)
    (hne : ws ≠ []) :
    nucleusSatisfiesCutoff ws totalMass pNum denom (nucleusKeepCount ws totalMass pNum denom) := by
  have h := nucleusKeepAux_spec 0 ws totalMass pNum denom hne
  simpa [nucleusKeepCount, nucleusSatisfiesCutoff, Nat.zero_add] using h

/-- Theorem 2 (`#1013`): The nucleus cutoff count `k` satisfying `nucleusSatisfiesCutoff` is unique. -/
theorem nucleusKeepCount_unique_1013 (ws : List Nat) (totalMass pNum denom k1 k2 : Nat)
    (h1 : nucleusSatisfiesCutoff ws totalMass pNum denom k1)
    (h2 : nucleusSatisfiesCutoff ws totalMass pNum denom k2) :
    k1 = k2 := by
  rcases h1 with ⟨h1Ge, h1Le, h1Lt, h1Stop⟩
  rcases h2 with ⟨h2Ge, h2Le, h2Lt, h2Stop⟩
  by_cases hlt12 : k1 < k2
  · have hStrict := h2Lt k1 h1Ge hlt12
    rcases h1Stop with hGe | hEnd <;> omega
  · by_cases hlt21 : k2 < k1
    · have hStrict := h1Lt k2 h2Ge hlt21
      rcases h2Stop with hGe | hEnd <;> omega
    · omega

/-- Theorem 3 (`#1013`): Tail-Exclusion Mass-Bound Invariance Certificate.
    If the pre-filtered keep count `k` clears `pNum * (wsKept.sum + tailMassUpper)`,
    then adding ANY dropped tail `wsTail` with `wsTail.sum ≤ tailMassUpper` yields the
    EXACT same nucleus keep count `k` and IDENTICAL kept candidate slice `wsFull.take k = wsKept.take k`. -/
theorem nucleusKeepCount_prefilter_invariant_1013
    (wsKept wsTail : List Nat) (pNum denom tailMassUpper : Nat)
    (hne : wsKept ≠ [])
    (hTailBound : wsTail.sum ≤ tailMassUpper)
    (hCert : nucleusPrefixMass wsKept (nucleusKeepCount wsKept wsKept.sum pNum denom) * denom ≥
      pNum * (wsKept.sum + tailMassUpper)) :
    let wsFull := wsKept ++ wsTail
    let k := nucleusKeepCount wsKept wsKept.sum pNum denom
    nucleusKeepCount wsFull wsFull.sum pNum denom = k ∧
    wsFull.take k = wsKept.take k := by
  intro wsFull k
  have hKeptSat := nucleusKeepCount_satisfies_cutoff_1013 wsKept wsKept.sum pNum denom hne
  rcases hKeptSat with ⟨hk1, hkLe, hKeptLt, _⟩
  have hFullNe : wsFull ≠ [] := by
    intro hNil; exact hne (List.append_eq_nil_iff.mp hNil).1
  have hFullSum : wsFull.sum = wsKept.sum + wsTail.sum := List.sum_append
  have hTakeEq : ∀ j, j ≤ wsKept.length → wsFull.take j = wsKept.take j := fun j hj =>
    List.take_append_of_le_length hj
  have hFullSatK : nucleusSatisfiesCutoff wsFull wsFull.sum pNum denom k := by
    refine ⟨hk1, by simp [wsFull]; omega, ?_, Or.inl ?_⟩
    · intro j hj1 hjlt
      have hjLe : j ≤ wsKept.length := by omega
      have hPm : nucleusPrefixMass wsFull j = nucleusPrefixMass wsKept j := by
        simp [nucleusPrefixMass, hTakeEq j hjLe]
      rw [hPm, hFullSum]
      have hBase := hKeptLt j hj1 hjlt
      have hMono : pNum * wsKept.sum ≤ pNum * (wsKept.sum + wsTail.sum) :=
        Nat.mul_le_mul_left pNum (Nat.le_add_right _ _)
      omega
    · have hPm : nucleusPrefixMass wsFull k = nucleusPrefixMass wsKept k := by
        simp [nucleusPrefixMass, hTakeEq k hkLe]
      rw [hPm, hFullSum]
      have hUp : pNum * (wsKept.sum + wsTail.sum) ≤ pNum * (wsKept.sum + tailMassUpper) :=
        Nat.mul_le_mul_left pNum (Nat.add_le_add_left hTailBound _)
      exact Nat.le_trans hUp hCert
  have hFullSat := nucleusKeepCount_satisfies_cutoff_1013 wsFull wsFull.sum pNum denom hFullNe
  exact ⟨nucleusKeepCount_unique_1013 wsFull wsFull.sum pNum denom _ k hFullSat hFullSatK,
         hTakeEq k hkLe⟩

/-- Theorem 4 (`#1013`): Certified pre-filtered nucleus slice preserves exact Leviathan
    rejection-sampling marginal identity (`leviathan_marginal_eq_target`). -/
theorem nucleus_prefilter_exact_rejection_input_1013
    (wsKept wsTail : List Nat) (pNum denom tailMassUpper pv qv Z : Nat)
    (hne : wsKept ≠ [])
    (hTailBound : wsTail.sum ≤ tailMassUpper)
    (hCert : nucleusPrefixMass wsKept (nucleusKeepCount wsKept wsKept.sum pNum denom) * denom ≥
      pNum * (wsKept.sum + tailMassUpper)) :
    (wsKept ++ wsTail).take (nucleusKeepCount (wsKept ++ wsTail) (wsKept ++ wsTail).sum pNum denom) =
      wsKept.take (nucleusKeepCount wsKept wsKept.sum pNum denom) ∧
    Nat.min pv qv * Z + Z * (pv - Nat.min pv qv) = pv * Z := by -- allow-unguarded: Nat.min_le_left pv qv
  rcases nucleusKeepCount_prefilter_invariant_1013 wsKept wsTail pNum denom tailMassUpper hne hTailBound hCert
    with ⟨hK, hTake⟩
  rw [hK]
  exact ⟨hTake, leviathan_marginal_eq_target pv qv Z⟩

-- LowRustIR guards for `spec_sampling.rs::truncated_distribution` (#1013)
def samplingPrefilterInclude1013 (vOrd cutoffOrd forceAll : Nat) : Bool :=
  decide (forceAll ≠ 0) || decide (cutoffOrd ≤ vOrd)

def irSamplingPrefilterInclude1013Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .or (.lt (.lit 0) (.var "force_all")) (.le (.var "cutoff_ord") (.var "v_ord"))

def irSamplingPrefilterInclude1013Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "sampling_prefilter_include_1013_ir"
    doc := "Exact #1013 prefilter inclusion guard (`force_all != 0 || v_ord >= cutoff_ord`)."
    params := [("v_ord", .u64), ("cutoff_ord", .u64), ("force_all", .u64)]
    body := .retBool irSamplingPrefilterInclude1013Expr }

def samplingPrefilterTailCount1013 (topK keptLen droppedLen : Nat) : Nat :=
  if topK = 0 then droppedLen
  else if topK ≤ keptLen then 0
  else Nat.min droppedLen (topK - keptLen)

def irSamplingPrefilterTailCount1013Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .ite (.eq (.var "top_k") (.lit 0))
    (.var "dropped_len")
    (.ite (.le (.var "top_k") (.var "kept_len"))
      (.lit 0)
      (.min (.var "dropped_len") (.satSub (.var "top_k") (.var "kept_len"))))

def irSamplingPrefilterTailCount1013Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "sampling_prefilter_tail_count_1013_ir"
    doc := "Exact #1013 upper-bound count of dropped finite tail candidates that could survive top_k."
    params := [("top_k", .u64), ("kept_len", .u64), ("dropped_len", .u64)]
    body := .retU64 irSamplingPrefilterTailCount1013Expr }

def samplingNucleusActive1013 (topPBits oneBits : Nat) : Bool :=
  decide (topPBits < oneBits)

def irSamplingNucleusActive1013Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .lt (.var "top_p_bits") (.var "one_bits")

def irSamplingNucleusActive1013Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "sampling_nucleus_active_1013_ir"
    doc := "Exact #1013 bit-ordered non-negative f64 guard (`top_p < 1.0`)."
    params := [("top_p_bits", .u64), ("one_bits", .u64)]
    body := .retBool irSamplingNucleusActive1013Expr }

def samplingNucleusStop1013 (cumBits topPBits : Nat) : Bool :=
  decide (topPBits ≤ cumBits)

def irSamplingNucleusStop1013Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .le (.var "top_p_bits") (.var "cum_bits")

def irSamplingNucleusStop1013Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "sampling_nucleus_stop_1013_ir"
    doc := "Exact #1013 bit-ordered non-negative f64 nucleus cutoff stop guard (`cum >= top_p`)."
    params := [("cum_bits", .u64), ("top_p_bits", .u64)]
    body := .retBool irSamplingNucleusStop1013Expr }

def samplingPrefilterNeedsRecompute1013 (droppedTail topPActive lowerCumBits topPBits : Nat) : Bool :=
  decide (0 < droppedTail) && decide (0 < topPActive) && decide (lowerCumBits < topPBits)

def irSamplingPrefilterNeedsRecompute1013Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .and (.and (.lt (.lit 0) (.var "dropped_tail")) (.lt (.lit 0) (.var "top_p_active")))
       (.lt (.var "lower_cum_bits") (.var "top_p_bits"))

def irSamplingPrefilterNeedsRecompute1013Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "sampling_prefilter_needs_recompute_1013_ir"
    doc := "Exact #1013 tail-exclusion invariance certificate check: true iff full-candidate recompute is required."
    params := [("dropped_tail", .u64), ("top_p_active", .u64), ("lower_cum_bits", .u64), ("top_p_bits", .u64)]
    body := .retBool irSamplingPrefilterNeedsRecompute1013Expr }

def samplingPositiveFiniteF64Bits1013 (bits maxFiniteBits : Nat) : Bool :=
  decide (0 < bits) && decide (bits ≤ maxFiniteBits)

def irSamplingPositiveFiniteF64Bits1013Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .and (.lt (.lit 0) (.var "bits")) (.le (.var "bits") (.var "max_finite_bits"))

def irSamplingPositiveFiniteF64Bits1013Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "sampling_positive_finite_f64_bits_1013_ir"
    doc := "Exact #1013 IEEE-754 f64 positive-finite bit guard (`0 < bits <= f64::MAX.to_bits()`)."
    params := [("bits", .u64), ("max_finite_bits", .u64)]
    body := .retBool irSamplingPositiveFiniteF64Bits1013Expr }

def specSamplingTopP1013Fns : List LeanSonic.Core.LowRustIR.FnDecl :=
  [ irSamplingPrefilterInclude1013Fn
  , irSamplingPrefilterTailCount1013Fn
  , irSamplingNucleusActive1013Fn
  , irSamplingNucleusStop1013Fn
  , irSamplingPrefilterNeedsRecompute1013Fn
  , irSamplingPositiveFiniteF64Bits1013Fn ]

theorem ir_sampling_topp_prefilter_1013_exact
    (vOrd cutoffOrd forceAll topK keptLen droppedLen topPBits oneBits cumBits
     droppedTail topPActive lowerCumBits bits maxFiniteBits : Nat) :
    let env : LeanSonic.Core.LowRustIR.Env :=
      { u64Val := fun s =>
          match s with
          | "v_ord" => vOrd | "cutoff_ord" => cutoffOrd | "force_all" => forceAll
          | "top_k" => topK | "kept_len" => keptLen | "dropped_len" => droppedLen
          | "top_p_bits" => topPBits | "one_bits" => oneBits | "cum_bits" => cumBits
          | "dropped_tail" => droppedTail | "top_p_active" => topPActive
          | "lower_cum_bits" => lowerCumBits | "bits" => bits | "max_finite_bits" => maxFiniteBits
          | _ => 0
        boolVal := fun _ => false }
    LeanSonic.Core.LowRustIR.evalBool env irSamplingPrefilterInclude1013Expr =
      samplingPrefilterInclude1013 vOrd cutoffOrd forceAll ∧
    LeanSonic.Core.LowRustIR.evalU64 env irSamplingPrefilterTailCount1013Expr =
      samplingPrefilterTailCount1013 topK keptLen droppedLen ∧
    LeanSonic.Core.LowRustIR.evalBool env irSamplingNucleusActive1013Expr =
      samplingNucleusActive1013 topPBits oneBits ∧
    LeanSonic.Core.LowRustIR.evalBool env irSamplingNucleusStop1013Expr =
      samplingNucleusStop1013 cumBits topPBits ∧
    LeanSonic.Core.LowRustIR.evalBool env irSamplingPrefilterNeedsRecompute1013Expr =
      samplingPrefilterNeedsRecompute1013 droppedTail topPActive lowerCumBits topPBits ∧
    LeanSonic.Core.LowRustIR.evalBool env irSamplingPositiveFiniteF64Bits1013Expr =
      samplingPositiveFiniteF64Bits1013 bits maxFiniteBits := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · simp [irSamplingPrefilterInclude1013Expr, samplingPrefilterInclude1013,
      LeanSonic.Core.HardwareAxioms.u64MaxNat, LeanSonic.Core.LowRustIR.evalU64,
      LeanSonic.Core.LowRustIR.evalBool]
    by_cases h : forceAll = 0
    · simp [h]
    · simp [h]; left; omega
  · simp [irSamplingPrefilterTailCount1013Expr, samplingPrefilterTailCount1013,
      LeanSonic.Core.HardwareAxioms.u64MaxNat, LeanSonic.Core.LowRustIR.evalU64,
      LeanSonic.Core.LowRustIR.evalBool]
  · simp [irSamplingNucleusActive1013Expr, samplingNucleusActive1013,
      LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool]
  · simp [irSamplingNucleusStop1013Expr, samplingNucleusStop1013,
      LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool]
  · simp [irSamplingPrefilterNeedsRecompute1013Expr, samplingPrefilterNeedsRecompute1013,
      LeanSonic.Core.HardwareAxioms.u64MaxNat, LeanSonic.Core.LowRustIR.evalU64,
      LeanSonic.Core.LowRustIR.evalBool]
  · simp [irSamplingPositiveFiniteF64Bits1013Expr, samplingPositiveFiniteF64Bits1013,
      LeanSonic.Core.HardwareAxioms.u64MaxNat, LeanSonic.Core.LowRustIR.evalU64,
      LeanSonic.Core.LowRustIR.evalBool]

-- ============================================================================
-- Issue #1020: Exact Dyadic-Rational Nucleus Cutoff & `top_p = 1.0` Full Support
-- ============================================================================

/-- Updated #1020 prefilter recompute predicate: recompute when `droppedTail > 0` AND
    either `top_p = 1.0` (`topPActive = 0`, all post-`top_k` positive weights must be retained)
    or the tail-mass lower bound does not clear `top_p` (`lowerCumBits < topPBits`). -/
def samplingPrefilterNeedsRecompute1020 (droppedTail topPActive lowerCumBits topPBits : Nat) : Bool :=
  decide (0 < droppedTail) && (decide (topPActive = 0) || decide (lowerCumBits < topPBits))

def irSamplingPrefilterNeedsRecompute1020Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .and (.lt (.lit 0) (.var "dropped_tail"))
       (.or (.eq (.var "top_p_active") (.lit 0)) (.lt (.var "lower_cum_bits") (.var "top_p_bits")))

def irSamplingPrefilterNeedsRecompute1020Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "sampling_prefilter_needs_recompute_1020_ir"
    doc := "Exact #1020 recompute guard: handles both top_p < 1 boundary and top_p = 1 full positive retention."
    params := [("dropped_tail", .u64), ("top_p_active", .u64), ("lower_cum_bits", .u64), ("top_p_bits", .u64)]
    body := .retBool irSamplingPrefilterNeedsRecompute1020Expr }

/-- Exact #1020 rounding-band straddle guard: returns true iff `[lowBits, highBits]` cannot
    certify both `prevHighBits < topPBits` and `curLowBits >= topPBits` (triggering exact
    common-integer-unit dyadic comparison matching Lean `nucleusKeepCount`). -/
def samplingNucleusBandUncertain1020 (keepCount prevHighBits curLowBits topPBits candsLen : Nat) : Bool :=
  (decide (1 < keepCount) && decide (topPBits ≤ prevHighBits)) ||
  (decide (keepCount < candsLen) && decide (curLowBits < topPBits))

def irSamplingNucleusBandUncertain1020Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .or (.and (.lt (.lit 1) (.var "keep_count")) (.le (.var "top_p_bits") (.var "prev_high_bits")))
      (.and (.lt (.var "keep_count") (.var "cands_len")) (.lt (.var "cur_low_bits") (.var "top_p_bits")))

def irSamplingNucleusBandUncertain1020Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "sampling_nucleus_band_uncertain_1020_ir"
    doc := "Exact #1020 guard triggering common-integer-unit dyadic nucleus comparison whenever f64 rounding straddles top_p."
    params := [("keep_count", .u64), ("prev_high_bits", .u64), ("cur_low_bits", .u64), ("top_p_bits", .u64), ("cands_len", .u64)]
    body := .retBool irSamplingNucleusBandUncertain1020Expr }

/-- Exact #1020 initial pass selector: skip prefilter immediately when `top_p = 1.0` and `top_k = 0`. -/
def samplingInitialForceAll1020 (topPBits oneBits topK : Nat) : Nat :=
  if topPBits < oneBits then 0 else if topK = 0 then 1 else 0

def irSamplingInitialForceAll1020Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .ite (.lt (.var "top_p_bits") (.var "one_bits")) (.lit 0)
    (.ite (.eq (.var "top_k") (.lit 0)) (.lit 1) (.lit 0))

def irSamplingInitialForceAll1020Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "sampling_initial_force_all_1020_ir"
    doc := "Exact #1020 initial force_all flag (1 when top_p=1 and top_k=0 so all positive weights are kept in one pass)."
    params := [("top_p_bits", .u64), ("one_bits", .u64), ("top_k", .u64)]
    body := .retU64 irSamplingInitialForceAll1020Expr }

private theorem list_sum_replicate_nat (n x : Nat) : (List.replicate n x).sum = n * x := by
  induction n with
  | zero => simp
  | succ k ih =>
      simp only [List.replicate_succ, List.sum_cons, ih, Nat.succ_mul]
      omega

/-- Exact #1020 witness theorem: `6` weights of `1.0` + `1024` weights of `exp(-36)`
    at `top_p = 1/2` MUST keep `4` candidates (never `3` from descending f64 absorption). -/
theorem nucleus_keep_count_1020_six_plus_1024_tail_eq_4 :
    let w0 := 5070602400912917605986812821504
    let wt := 1176137803200537
    let ws := List.replicate 6 w0 ++ List.replicate 1024 wt
    nucleusKeepCount ws ws.sum 1 2 = 4 := by
  intro w0 wt ws
  have hSum : ws.sum = 6 * w0 + 1024 * wt := by
    dsimp only [ws]; rw [List.sum_append, list_sum_replicate_nat, list_sum_replicate_nat]
  have hLen : ws.length = 6 + 1024 := by
    dsimp only [ws]; rw [List.length_append, List.length_replicate, List.length_replicate]
  have hNe : ws ≠ [] := by
    intro hNil; have : ws.length = 0 := by simp [hNil]
    omega
  have hSat := nucleusKeepCount_satisfies_cutoff_1013 ws ws.sum 1 2 hNe
  have h4 : nucleusSatisfiesCutoff ws ws.sum 1 2 4 := by
    refine ⟨by omega, by omega, ?_, Or.inl ?_⟩
    · intro j hj1 hjlt
      have hTake : ws.take j = List.replicate j w0 := by
        dsimp only [ws]
        rw [List.take_append_of_le_length (by rw [List.length_replicate]; omega),
            List.take_replicate, Nat.min_eq_left (by omega : j ≤ 6)]
      rw [nucleusPrefixMass, hTake, list_sum_replicate_nat, hSum]
      dsimp only [w0, wt]; omega
    · have hTake4 : ws.take 4 = List.replicate 4 w0 := by
        dsimp only [ws]
        rw [List.take_append_of_le_length (by rw [List.length_replicate]; omega),
            List.take_replicate, Nat.min_eq_left (by omega : 4 ≤ 6)]
      rw [nucleusPrefixMass, hTake4, list_sum_replicate_nat, hSum]
      dsimp only [w0, wt]; omega
  exact nucleusKeepCount_unique_1013 ws ws.sum 1 2 _ 4 hSat h4

/-- When `pNum = denom` (`top_p = 1.0`) and every weight in `ws` is strictly positive (`> 0`),
    the unique exact nucleus cutoff keeps ALL `ws.length` candidates (`#1020`). -/
theorem nucleus_keep_count_top_p_one_keeps_all_1020 (ws : List Nat) (denom : Nat)
    (hne : ws ≠ []) (hDen : 0 < denom) (hPos : ∀ w, w ∈ ws → 0 < w) :
    nucleusKeepCount ws ws.sum denom denom = ws.length := by
  have hSat := nucleusKeepCount_satisfies_cutoff_1013 ws ws.sum denom denom hne
  have hAll : nucleusSatisfiesCutoff ws ws.sum denom denom ws.length := by
    refine ⟨?_, Nat.le_refl _, ?_, Or.inr rfl⟩
    · cases ws with
      | nil => exact False.elim (hne rfl)
      | cons _ _ => simp
    · intro j hj1 hjlt
      have hSplit : ws = ws.take j ++ ws.drop j := (List.take_append_drop j ws).symm
      have hDropNe : ws.drop j ≠ [] := by
        intro hNil
        have hLen : (ws.drop j).length = 0 := by simp [hNil]
        simp only [List.length_drop] at hLen; omega
      have hDropPos : 0 < (ws.drop j).sum := by
        cases hD : ws.drop j with
        | nil => exact False.elim (hDropNe hD)
        | cons x xs =>
            have hxMem : x ∈ ws := by
              rw [hSplit]; exact List.mem_append_right _ (by rw [hD]; exact List.mem_cons_self ..)
            have hxPos := hPos x hxMem
            simp; omega
      have hSumEq : ws.sum = nucleusPrefixMass ws j + (ws.drop j).sum := by
        unfold nucleusPrefixMass; rw [← List.sum_append, List.take_append_drop]
      rw [hSumEq, Nat.mul_comm denom, Nat.add_mul]
      have hMulPos : 0 < (ws.drop j).sum * denom := Nat.mul_pos hDropPos hDen
      omega
  exact nucleusKeepCount_unique_1013 ws ws.sum denom denom _ ws.length hSat hAll

-- ============================================================================
-- Issue #1021: Exact Tree Sampling Child-Acceptance & Cursor Transition SSOT
-- ============================================================================

/-- Formal tree-verify single-step result (`#1021`): tracks emitted token, the exact source node
    of that token (if accepted from a child), next cursor node, and updated accepted draft count. -/
structure TreeStepOut1021 where
  emittedToken : Nat
  acceptedChild : Option Nat
  nextNode : Nat
  nextDrafts : Nat
  deriving DecidableEq, Repr

/-- Pure Lean transition for one depth of `verify_exact_tree_traversal` (`#1021`).
    When child slot `some ci` (`ci < children.length`) is accepted, the emitted token is read
    from `children[ci]` AND `nextNode` advances to the EXACT SAME `children[ci]`. -/
def treeVerifyStep1021 (nodeToken : Nat → Nat) (curNode : Nat) (children : List Nat)
    (acceptedSlot : Option Nat) (fallbackToken : Nat) (acceptedDrafts : Nat) : TreeStepOut1021 :=
  match acceptedSlot with
  | some ci =>
      match children[ci]? with
      | some hitChild =>
          { emittedToken := nodeToken hitChild
            acceptedChild := some hitChild
            nextNode := hitChild
            nextDrafts := acceptedDrafts + 1 }
      | none =>
          { emittedToken := fallbackToken
            acceptedChild := none
            nextNode := curNode
            nextDrafts := acceptedDrafts }
  | none =>
      { emittedToken := fallbackToken
        acceptedChild := none
        nextNode := curNode
        nextDrafts := acceptedDrafts }

/-- Theorem (`#1021`): Whenever a valid sibling slot `ci < children.length` is accepted,
    the adopted child is a direct child of `curNode` (`hitChild ∈ children`), the emitted token
    is read from `hitChild`, `nextNode = hitChild` (same source and destination node), and
    `nextDrafts = acceptedDrafts + 1`. -/
theorem treeVerifyStep_child_membership_and_same_source_1021
    (nodeToken : Nat → Nat) (curNode ci fallbackToken acceptedDrafts : Nat)
    (children : List Nat) (hCi : ci < children.length) :
    let out := treeVerifyStep1021 nodeToken curNode children (some ci) fallbackToken acceptedDrafts
    let hitChild := children[ci]
    hitChild ∈ children ∧
    out.acceptedChild = some hitChild ∧
    out.nextNode = hitChild ∧
    out.emittedToken = nodeToken out.nextNode ∧
    out.nextDrafts = acceptedDrafts + 1 := by
  have hGet : children[ci]? = some children[ci] := List.getElem?_eq_getElem hCi
  simp [treeVerifyStep1021, hGet]

/-- Concrete witness (`#1021`): Root `2` with children `[1, 2]` (tokens `0`, `1`).
    Accepting the 2nd child (`slot = 1`) moves to node `2` (NOT `children[0] = 1`),
    emitting `[1, 2]` with `accepted_node_idx = 2, accepted_drafts = 1`. -/
theorem treeVerifyStep_1021_second_sibling_witness :
    let nodeTok := fun n => if n = 1 then 0 else if n = 2 then 1 else 2
    let step1 := treeVerifyStep1021 nodeTok 0 [1, 2] (some 1) 0 0
    let step2 := treeVerifyStep1021 nodeTok step1.nextNode [] none 2 step1.nextDrafts
    [step1.emittedToken, step2.emittedToken] = [1, 2] ∧
    step2.nextNode = 2 ∧ step2.nextDrafts = 1 ∧ step1.nextNode ≠ 1 := by
  decide

-- LowRustIR guards & transition selectors for `verify_exact_tree_traversal` (#1021)
def treeHasChildren1021 (childrenLen : Nat) : Bool := decide (0 < childrenLen)
def irTreeHasChildren1021Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .lt (.lit 0) (.var "children_len")
def irTreeHasChildren1021Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "tree_has_children_1021_ir"
    doc := "Exact #1021 guard: true iff current tree node has at least one child."
    params := [("children_len", .u64)]
    body := .retBool irTreeHasChildren1021Expr }

def treeChildTokenMatches1021 (childTok targetTok : Nat) : Bool := decide (childTok = targetTok)
def irTreeChildTokenMatches1021Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .eq (.var "child_tok") (.var "target_tok")
def irTreeChildTokenMatches1021Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "tree_child_token_matches_1021_ir"
    doc := "Exact #1021 guard: true iff candidate token equals target/draft token."
    params := [("child_tok", .u64), ("target_tok", .u64)]
    body := .retBool irTreeChildTokenMatches1021Expr }

def treeStochasticAccept1021 (uBits pBits : Nat) : Bool := decide (uBits < pBits)
def irTreeStochasticAccept1021Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .lt (.var "u_bits") (.var "p_bits")
def irTreeStochasticAccept1021Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "tree_stochastic_accept_1021_ir"
    doc := "Exact #1021 bit-ordered non-negative f64 sibling acceptance guard (`u_acc < p_d`)."
    params := [("u_bits", .u64), ("p_bits", .u64)]
    body := .retBool irTreeStochasticAccept1021Expr }

def treeStepAccepted1021 (acceptedSlotPlus1 : Nat) : Bool := decide (0 < acceptedSlotPlus1)
def irTreeStepAccepted1021Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .lt (.lit 0) (.var "accepted_slot_plus1")
def irTreeStepAccepted1021Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "tree_step_accepted_1021_ir"
    doc := "Exact #1021 guard: true iff a child sibling slot was accepted."
    params := [("accepted_slot_plus1", .u64)]
    body := .retBool irTreeStepAccepted1021Expr }

def treeStepChildSlot1021 (acceptedSlotPlus1 : Nat) : Nat := acceptedSlotPlus1 - 1
def irTreeStepChildSlot1021Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .satSub (.var "accepted_slot_plus1") (.lit 1)
def irTreeStepChildSlot1021Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "tree_step_child_slot_1021_ir"
    doc := "Exact #1021 accepted child slot index (`accepted_slot_plus1 - 1`)."
    params := [("accepted_slot_plus1", .u64)]
    body := .retU64 irTreeStepChildSlot1021Expr }

def treeStepNextNode1021 (curNode hitChild acceptedSlotPlus1 : Nat) : Nat :=
  if 0 < acceptedSlotPlus1 then hitChild else curNode
def irTreeStepNextNode1021Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .ite (.lt (.lit 0) (.var "accepted_slot_plus1")) (.var "hit_child") (.var "cur_node")
def irTreeStepNextNode1021Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "tree_step_next_node_1021_ir"
    doc := "Exact #1021 next tree cursor node transition (advances to accepted hit_child)."
    params := [("cur_node", .u64), ("hit_child", .u64), ("accepted_slot_plus1", .u64)]
    body := .retU64 irTreeStepNextNode1021Expr }

def treeStepNextDrafts1021 (acceptedDrafts acceptedSlotPlus1 : Nat) : Nat :=
  if 0 < acceptedSlotPlus1 then LeanSonic.Core.HardwareAxioms.satAdd64 acceptedDrafts 1 else acceptedDrafts
def irTreeStepNextDrafts1021Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .ite (.lt (.lit 0) (.var "accepted_slot_plus1")) (.satAdd (.var "accepted_drafts") (.lit 1)) (.var "accepted_drafts")
def irTreeStepNextDrafts1021Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "tree_step_next_drafts_1021_ir"
    doc := "Exact #1021 accepted draft counter transition."
    params := [("accepted_drafts", .u64), ("accepted_slot_plus1", .u64)]
    body := .retU64 irTreeStepNextDrafts1021Expr }

def specSampling1020And1021Fns : List LeanSonic.Core.LowRustIR.FnDecl :=
  [ irSamplingPrefilterNeedsRecompute1020Fn
  , irSamplingNucleusBandUncertain1020Fn
  , irSamplingInitialForceAll1020Fn
  , irTreeHasChildren1021Fn
  , irTreeChildTokenMatches1021Fn
  , irTreeStochasticAccept1021Fn
  , irTreeStepAccepted1021Fn
  , irTreeStepChildSlot1021Fn
  , irTreeStepNextNode1021Fn
  , irTreeStepNextDrafts1021Fn ]

theorem ir_sampling_1020_1021_exact
    (droppedTail topPActive lowerCumBits topPBits oneBits topK keepCount prevHighBits curLowBits
     candsLen childrenLen childTok targetTok uBits pBits acceptedSlotPlus1 curNode hitChild acceptedDrafts : Nat) :
    let env : LeanSonic.Core.LowRustIR.Env :=
      { u64Val := fun s =>
          match s with
          | "dropped_tail" => droppedTail | "top_p_active" => topPActive
          | "lower_cum_bits" => lowerCumBits | "top_p_bits" => topPBits
          | "one_bits" => oneBits | "top_k" => topK
          | "keep_count" => keepCount | "prev_high_bits" => prevHighBits
          | "cur_low_bits" => curLowBits | "cands_len" => candsLen
          | "children_len" => childrenLen | "child_tok" => childTok | "target_tok" => targetTok
          | "u_bits" => uBits | "p_bits" => pBits
          | "accepted_slot_plus1" => acceptedSlotPlus1 | "cur_node" => curNode
          | "hit_child" => hitChild | "accepted_drafts" => acceptedDrafts | _ => 0
        boolVal := fun _ => false }
    LeanSonic.Core.LowRustIR.evalBool env irSamplingPrefilterNeedsRecompute1020Expr =
      samplingPrefilterNeedsRecompute1020 droppedTail topPActive lowerCumBits topPBits ∧
    LeanSonic.Core.LowRustIR.evalBool env irSamplingNucleusBandUncertain1020Expr =
      samplingNucleusBandUncertain1020 keepCount prevHighBits curLowBits topPBits candsLen ∧
    LeanSonic.Core.LowRustIR.evalU64 env irSamplingInitialForceAll1020Expr =
      samplingInitialForceAll1020 topPBits oneBits topK ∧
    LeanSonic.Core.LowRustIR.evalBool env irTreeHasChildren1021Expr = treeHasChildren1021 childrenLen ∧
    LeanSonic.Core.LowRustIR.evalBool env irTreeChildTokenMatches1021Expr = treeChildTokenMatches1021 childTok targetTok ∧
    LeanSonic.Core.LowRustIR.evalBool env irTreeStochasticAccept1021Expr = treeStochasticAccept1021 uBits pBits ∧
    LeanSonic.Core.LowRustIR.evalBool env irTreeStepAccepted1021Expr = treeStepAccepted1021 acceptedSlotPlus1 ∧
    LeanSonic.Core.LowRustIR.evalU64 env irTreeStepChildSlot1021Expr = treeStepChildSlot1021 acceptedSlotPlus1 ∧
    LeanSonic.Core.LowRustIR.evalU64 env irTreeStepNextNode1021Expr =
      treeStepNextNode1021 curNode hitChild acceptedSlotPlus1 ∧
    LeanSonic.Core.LowRustIR.evalU64 env irTreeStepNextDrafts1021Expr =
      treeStepNextDrafts1021 acceptedDrafts acceptedSlotPlus1 := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
    simp [irSamplingPrefilterNeedsRecompute1020Expr, samplingPrefilterNeedsRecompute1020,
      irSamplingNucleusBandUncertain1020Expr, samplingNucleusBandUncertain1020,
      irSamplingInitialForceAll1020Expr, samplingInitialForceAll1020,
      irTreeHasChildren1021Expr, treeHasChildren1021,
      irTreeChildTokenMatches1021Expr, treeChildTokenMatches1021,
      irTreeStochasticAccept1021Expr, treeStochasticAccept1021,
      irTreeStepAccepted1021Expr, treeStepAccepted1021,
      irTreeStepChildSlot1021Expr, treeStepChildSlot1021,
      irTreeStepNextNode1021Expr, treeStepNextNode1021,
      irTreeStepNextDrafts1021Expr, treeStepNextDrafts1021,
      LeanSonic.Core.HardwareAxioms.u64MaxNat, LeanSonic.Core.LowRustIR.evalU64,
      LeanSonic.Core.LowRustIR.evalBool]

-- ============================================================================
-- Issue #1030: Final Exact-Keep Tail-Exclusion Certificate Alignment
-- ============================================================================

/-- Exact #1030 guard: when dropped tail candidates remain (`droppedTail > 0`) and exact dyadic
    re-evaluation changes the keep count (`exactKeep ≠ approxKeep`), the prefilter lower bound
    computed at `approxKeep` no longer certifies `hCert` at `exactKeep`, so full recompute is
    required. -/
def samplingExactKeepNeedsTailRecheck1030 (droppedTail exactKeep approxKeep : Nat) : Bool :=
  decide (0 < droppedTail) && decide (exactKeep ≠ approxKeep)

def irSamplingExactKeepNeedsTailRecheck1030Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .and (.lt (.lit 0) (.var "dropped_tail"))
       (.not (.eq (.var "exact_keep") (.var "approx_keep")))

def irSamplingExactKeepNeedsTailRecheck1030Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "sampling_exact_keep_needs_tail_recheck_1030_ir"
    doc := "Exact #1030 guard: true iff dropped_tail > 0 and exact_keep != approx_keep, requiring full recompute."
    params := [("dropped_tail", .u64), ("exact_keep", .u64), ("approx_keep", .u64)]
    body := .retBool irSamplingExactKeepNeedsTailRecheck1030Expr }

def specSampling1030Fns : List LeanSonic.Core.LowRustIR.FnDecl :=
  [ irSamplingExactKeepNeedsTailRecheck1030Fn ]

/-- Theorem 1 (`#1030`): Soundness of aligning the prefilter lower-bound certificate with the
    final exact keep count. Whenever `samplingExactKeepNeedsTailRecheck1030` is `false`
    (either no finite tail was dropped, or `exactKeep = approxKeep` so `hApproxCert` applies
    verbatim at `exactKeep`), the prefiltered exact keep count equals the full-vocabulary
    exact keep count and preserves the exact kept slice. -/
theorem nucleusKeepCount_certified_by_approx_and_tail_recheck_1030
    (wsKept wsTail : List Nat) (pNum denom tailMassUpper droppedTail approxKeep : Nat)
    (hne : wsKept ≠ [])
    (hTailBound : wsTail.sum ≤ tailMassUpper)
    (hNoTail : droppedTail = 0 → wsTail = [])
    (hApproxCert :
      droppedTail = 0 ∨
      nucleusPrefixMass wsKept approxKeep * denom ≥ pNum * (wsKept.sum + tailMassUpper))
    (hNoRecheck :
      samplingExactKeepNeedsTailRecheck1030
        droppedTail (nucleusKeepCount wsKept wsKept.sum pNum denom) approxKeep = false) :
    let wsFull := wsKept ++ wsTail
    let exactKeep := nucleusKeepCount wsKept wsKept.sum pNum denom
    nucleusKeepCount wsFull wsFull.sum pNum denom = exactKeep ∧
    wsFull.take exactKeep = wsKept.take exactKeep := by
  intro wsFull exactKeep
  by_cases hDrop : droppedTail = 0
  · have hNil : wsTail = [] := hNoTail hDrop
    have hFullEq : wsFull = wsKept := by simp [wsFull, hNil]
    simp [hFullEq, exactKeep]
  · have hDropPos : 0 < droppedTail := Nat.pos_of_ne_zero hDrop
    have hEqKeep : exactKeep = approxKeep := by
      unfold samplingExactKeepNeedsTailRecheck1030 at hNoRecheck
      have hDecPos : decide (0 < droppedTail) = true := decide_eq_true hDropPos
      simp only [hDecPos, Bool.true_and, decide_eq_false_iff_not, Classical.not_not] at hNoRecheck
      exact hNoRecheck
    have hCert :
        nucleusPrefixMass wsKept exactKeep * denom ≥ pNum * (wsKept.sum + tailMassUpper) := by
      rcases hApproxCert with h0 | hC
      · exact False.elim (hDrop h0)
      · rwa [hEqKeep]
    exact nucleusKeepCount_prefilter_invariant_1013 wsKept wsTail pNum denom tailMassUpper
      hne hTailBound hCert

/-- Helper for the `#1030` 2^-81 scaled witness list (`1 + 65 + 2 = 68` kept weights). -/
def nucleus1030FilteredWeights : List Nat :=
  [2417851639229258349412352] ++
  List.replicate 65 1956543480781817195266048 ++
  [461307933075352340922368, 225372049806750496]

private theorem nucleus1030_filtered_sum :
    nucleus1030FilteredWeights.sum =
      2417851639229258349412352 + 65 * 1956543480781817195266048 +
      461307933075352340922368 + 225372049806750496 := by
  unfold nucleus1030FilteredWeights
  rw [List.sum_append, List.sum_append, list_sum_replicate_nat]
  simp only [List.sum_cons, List.sum_nil]
  omega

private theorem nucleus1030_filtered_take (j : Nat) (hj1 : 1 ≤ j) (hj66 : j ≤ 66) :
    nucleusPrefixMass nucleus1030FilteredWeights j =
      2417851639229258349412352 + (j - 1) * 1956543480781817195266048 := by
  unfold nucleusPrefixMass nucleus1030FilteredWeights
  have h1 : ([2417851639229258349412352] ++ List.replicate 65 1956543480781817195266048).length = 66 := by
    simp
  rw [List.take_append_of_le_length (by omega)]
  cases j with
  | zero => omega
  | succ k =>
      simp only [List.cons_append, List.nil_append, List.take_succ_cons, List.take_replicate,
        List.sum_cons, list_sum_replicate_nat, Nat.add_sub_cancel]
      have hMin : min k 65 = k := Nat.min_eq_left (by omega)
      rw [hMin]

/-- Theorem 2 (`#1030`): Concrete 2^-81 witness proving that checking `hCert` at the approximate
    keep count `34` is insufficient when exact dyadic evaluation shrinks the filtered keep count
    to `33`: full vocabulary requires `34`, `34` clears `allW.sum`, `33` does NOT, and the
    `#1030` guard flags recomputation (`true`). -/
theorem nucleus_keep_count_1030_shrink_34_to_33_witness :
    let filtered := nucleus1030FilteredWeights
    let allW := filtered ++ [1833350616018171]
    nucleusKeepCount filtered filtered.sum 1 2 = 33 ∧
    nucleusKeepCount allW allW.sum 1 2 = 34 ∧
    nucleusPrefixMass filtered 34 * 2 ≥ allW.sum ∧
    ¬ (nucleusPrefixMass filtered 33 * 2 ≥ allW.sum) ∧
    samplingExactKeepNeedsTailRecheck1030 1 33 34 = true := by
  intro filtered allW
  have hLenF : filtered.length = 68 := by simp [filtered, nucleus1030FilteredWeights]
  have hSumF : filtered.sum =
      2417851639229258349412352 + 65 * 1956543480781817195266048 +
      461307933075352340922368 + 225372049806750496 := nucleus1030_filtered_sum
  have hSumAll : allW.sum = filtered.sum + 1833350616018171 := by simp [allW]
  have hPm33 : nucleusPrefixMass filtered 33 =
      2417851639229258349412352 + 32 * 1956543480781817195266048 :=
    nucleus1030_filtered_take 33 (by omega) (by omega)
  have hPm34 : nucleusPrefixMass filtered 34 =
      2417851639229258349412352 + 33 * 1956543480781817195266048 :=
    nucleus1030_filtered_take 34 (by omega) (by omega)
  have hFNe : filtered ≠ [] := by intro h; rw [h] at hLenF; simp at hLenF
  have hAllNe : allW ≠ [] := by intro h; exact hFNe (List.append_eq_nil_iff.mp h).1
  have hK33 : nucleusKeepCount filtered filtered.sum 1 2 = 33 := by
    have hSat := nucleusKeepCount_satisfies_cutoff_1013 filtered filtered.sum 1 2 hFNe
    refine nucleusKeepCount_unique_1013 filtered filtered.sum 1 2 _ 33 hSat
      ⟨by omega, by omega, ?_, Or.inl (by omega)⟩
    intro j hj1 hjlt
    rw [nucleus1030_filtered_take j hj1 (by omega)]
    omega
  have hK34 : nucleusKeepCount allW allW.sum 1 2 = 34 := by
    have hSat := nucleusKeepCount_satisfies_cutoff_1013 allW allW.sum 1 2 hAllNe
    have hLenA : allW.length = 69 := by simp [allW, hLenF]
    have hPmAll : ∀ j, j ≤ 66 → nucleusPrefixMass allW j = nucleusPrefixMass filtered j := by
      intro j hj
      simp only [nucleusPrefixMass, allW, List.take_append_of_le_length (by omega : j ≤ filtered.length)]
    refine nucleusKeepCount_unique_1013 allW allW.sum 1 2 _ 34 hSat
      ⟨by omega, by omega, ?_, Or.inl (by rw [hPmAll 34 (by omega)]; omega)⟩
    intro j hj1 hjlt
    rw [hPmAll j (by omega), nucleus1030_filtered_take j hj1 (by omega)]
    omega
  refine ⟨hK33, hK34, by omega, by omega, by decide⟩

/-- Theorem 3 (`#1030`): `LowRustIR` equivalence for `sampling_exact_keep_needs_tail_recheck_1030_ir`. -/
theorem ir_sampling_1030_exact (droppedTail exactKeep approxKeep : Nat) :
    let env : LeanSonic.Core.LowRustIR.Env :=
      { u64Val := fun s =>
          match s with
          | "dropped_tail" => droppedTail
          | "exact_keep" => exactKeep
          | "approx_keep" => approxKeep
          | _ => 0
        boolVal := fun _ => false }
    LeanSonic.Core.LowRustIR.evalBool env irSamplingExactKeepNeedsTailRecheck1030Expr =
      samplingExactKeepNeedsTailRecheck1030 droppedTail exactKeep approxKeep := by
  simp [irSamplingExactKeepNeedsTailRecheck1030Expr, samplingExactKeepNeedsTailRecheck1030,
    LeanSonic.Core.HardwareAxioms.u64MaxNat, LeanSonic.Core.LowRustIR.evalU64,
    LeanSonic.Core.LowRustIR.evalBool]

end LeanSonic.Proofs
