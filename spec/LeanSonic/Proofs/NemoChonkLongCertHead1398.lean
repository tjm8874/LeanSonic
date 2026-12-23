/-
  Issue #1398: NemoChonk Non-Graph Long-Context Greedy CertHead SSOT & Proofs
  ===========================================================================
  Decouples:
    1. Device-managed position (`use_dev_state`: CUDA Graph `pos < 2048` vs host-stepped `pos >= 2048`
       where long-context DSA Top-2048 indexer MUST still execute!), and
    2. Output projection requirement (`NcOutputProjMode`: `0 = None`, `1 = GreedyIdOnly`, `2 = FullLogits`).

  Proves (`0 sorry`, `0` custom axioms):
    - `FullLogits` (`2`) and `None` (`0`) NEVER enter `CertHead` (preserves full 262K `logits_f32`
      for public `forward_token(_, true)`, grammar, prefill, logprobs).
    - Offloaded (`resident = false`) or disabled (`cert_head_enabled = false`) NEVER enters `CertHead`.
    - Non-graph (`use_dev_state = false`) enters `CertHead` iff `resident && cert_head_enabled && proj_mode == 1 && allow_non_graph`.
    - Graph (`use_dev_state = true`) preserves existing behavior (`resident && cert_head_enabled && proj_mode == 1`).
    - `logits_valid` after a single step is `true` iff `proj_mode == 2 && !used_cert_head`
      (guarantees zero stale `logits_f32` / `argmax_vals` reads after any ID-only step).
    - Host-vs-device `pos` advance mutual exclusion (`uses_dev_pos = use_dev_state`).
-/

import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.NemoChonkLongCertHead1398

open LeanSonic.Core.LowRustIR

-- ============================================================================
-- 1. Single-Source Output Projection Mode Constants
-- ============================================================================

def ncOutProjNone1398 : Nat := 0
def ncOutProjGreedyIdOnly1398 : Nat := 1
def ncOutProjFullLogits1398 : Nat := 2
def ncCertHeadFaultForceOverflow1398 : Nat := 7

-- ============================================================================
-- 2. Pure Lean Specifications
-- ============================================================================

def ncCertHeadSingleTokenEligibleSpec1398
    (resident certHeadEnabled : Bool)
    (projMode : Nat)
    (useDevState allowNonGraph : Bool) : Bool :=
  resident && certHeadEnabled && decide (projMode = ncOutProjGreedyIdOnly1398) &&
    (useDevState || allowNonGraph)

def ncLogitsValidAfterSingleStepSpec1398
    (projMode : Nat)
    (usedCertHead : Bool) : Bool :=
  decide (projMode = ncOutProjFullLogits1398) && !usedCertHead

def ncCertHeadUsesDevPosSpec1398 (useDevState : Bool) : Bool :=
  useDevState

-- ============================================================================
-- 3. LowRustIR Codegen Definitions (`generated_low_ir.rs`)
-- ============================================================================

def irNcCertHeadSingleTokenEligible1398Expr : BoolExpr :=
  .and (.var "resident")
    (.and (.var "cert_head_enabled")
      (.and (.eq (.var "proj_mode") (.lit ncOutProjGreedyIdOnly1398))
        (.or (.var "use_dev_state") (.var "allow_non_graph"))))

def irNcCertHeadSingleTokenEligible1398Fn : FnDecl :=
  { name := "nc_cert_head_single_token_eligible_1398_ir"
    doc := "SSOT #1398: gates single-token CertHead on resident && cert_head_enabled && proj_mode == GreedyIdOnly && (use_dev_state || allow_non_graph)."
    params :=
      [ ("resident", .bool)
      , ("cert_head_enabled", .bool)
      , ("proj_mode", .u64)
      , ("use_dev_state", .bool)
      , ("allow_non_graph", .bool) ]
    body := .retBool irNcCertHeadSingleTokenEligible1398Expr }

def irNcLogitsValidAfterSingleStep1398Expr : BoolExpr :=
  .and (.eq (.var "proj_mode") (.lit ncOutProjFullLogits1398))
    (.not (.var "used_cert_head"))

def irNcLogitsValidAfterSingleStep1398Fn : FnDecl :=
  { name := "nc_logits_valid_after_single_step_1398_ir"
    doc := "SSOT #1398: full-vocab logits_f32 and argmax_vals are valid after a single step iff proj_mode == FullLogits && !used_cert_head."
    params := [("proj_mode", .u64), ("used_cert_head", .bool)]
    body := .retBool irNcLogitsValidAfterSingleStep1398Expr }

def irNcCertHeadUsesDevPos1398Expr : BoolExpr :=
  .var "use_dev_state"

def irNcCertHeadUsesDevPos1398Fn : FnDecl :=
  { name := "nc_cert_head_uses_dev_pos_1398_ir"
    doc := "SSOT #1398: passes non-null d_pos_dev pointer to CertHead only when use_dev_state == true (host advances pos otherwise)."
    params := [("use_dev_state", .bool)]
    body := .retBool irNcCertHeadUsesDevPos1398Expr }

def nemoChonkLongCertHead1398Fns : List FnDecl :=
  [ irNcCertHeadSingleTokenEligible1398Fn
  , irNcLogitsValidAfterSingleStep1398Fn
  , irNcCertHeadUsesDevPos1398Fn ]

-- ============================================================================
-- 4. Constructive Safety & Soundness Theorems (`0 sorry`, `0` custom axioms)
-- ============================================================================

theorem nc_out_proj_modes_distinct_1398 :
    ncOutProjNone1398 ≠ ncOutProjGreedyIdOnly1398 ∧
    ncOutProjNone1398 ≠ ncOutProjFullLogits1398 ∧
    ncOutProjGreedyIdOnly1398 ≠ ncOutProjFullLogits1398 := by
  decide

theorem nc_cert_head_full_logits_never_1398
    (resident certHeadEnabled useDevState allowNonGraph : Bool) :
    ncCertHeadSingleTokenEligibleSpec1398
      resident certHeadEnabled ncOutProjFullLogits1398 useDevState allowNonGraph = false := by
  simp [ncCertHeadSingleTokenEligibleSpec1398, ncOutProjFullLogits1398, ncOutProjGreedyIdOnly1398]

theorem nc_cert_head_none_never_1398
    (resident certHeadEnabled useDevState allowNonGraph : Bool) :
    ncCertHeadSingleTokenEligibleSpec1398
      resident certHeadEnabled ncOutProjNone1398 useDevState allowNonGraph = false := by
  simp [ncCertHeadSingleTokenEligibleSpec1398, ncOutProjNone1398, ncOutProjGreedyIdOnly1398]

theorem nc_cert_head_offload_or_disabled_never_1398
    (resident certHeadEnabled useDevState allowNonGraph : Bool) (projMode : Nat)
    (h : resident = false ∨ certHeadEnabled = false) :
    ncCertHeadSingleTokenEligibleSpec1398
      resident certHeadEnabled projMode useDevState allowNonGraph = false := by
  rcases h with rfl | rfl <;> simp [ncCertHeadSingleTokenEligibleSpec1398]

theorem nc_cert_head_non_graph_iff_1398
    (resident certHeadEnabled allowNonGraph : Bool) (projMode : Nat) :
    ncCertHeadSingleTokenEligibleSpec1398
      resident certHeadEnabled projMode false allowNonGraph = true ↔
      resident = true ∧ certHeadEnabled = true ∧
      projMode = ncOutProjGreedyIdOnly1398 ∧ allowNonGraph = true := by
  simp [ncCertHeadSingleTokenEligibleSpec1398, Bool.and_eq_true, decide_eq_true_eq, and_assoc]

theorem nc_cert_head_graph_preserves_existing_1398
    (resident certHeadEnabled allowNonGraph : Bool) (projMode : Nat) :
    ncCertHeadSingleTokenEligibleSpec1398
      resident certHeadEnabled projMode true allowNonGraph = true ↔
      resident = true ∧ certHeadEnabled = true ∧ projMode = ncOutProjGreedyIdOnly1398 := by
  simp [ncCertHeadSingleTokenEligibleSpec1398, Bool.and_eq_true, decide_eq_true_eq, and_assoc]

theorem nc_logits_valid_after_cert_head_false_1398 (projMode : Nat) :
    ncLogitsValidAfterSingleStepSpec1398 projMode true = false := by
  simp [ncLogitsValidAfterSingleStepSpec1398]

theorem nc_logits_valid_after_greedy_id_only_false_1398 (usedCertHead : Bool) :
    ncLogitsValidAfterSingleStepSpec1398 ncOutProjGreedyIdOnly1398 usedCertHead = false := by
  simp [ncLogitsValidAfterSingleStepSpec1398, ncOutProjGreedyIdOnly1398, ncOutProjFullLogits1398]

theorem nc_logits_valid_iff_full_unpruned_1398 (projMode : Nat) (usedCertHead : Bool) :
    ncLogitsValidAfterSingleStepSpec1398 projMode usedCertHead = true ↔
      projMode = ncOutProjFullLogits1398 ∧ usedCertHead = false := by
  simp [ncLogitsValidAfterSingleStepSpec1398, Bool.and_eq_true, decide_eq_true_eq]

theorem nc_non_graph_pos_advance_host_only_1398 :
    ncCertHeadUsesDevPosSpec1398 false = false ∧
    ncCertHeadUsesDevPosSpec1398 true = true := by
  decide

theorem nc_cert_head_1398_ir_sound
    (env : Env) :
    evalBool env irNcCertHeadSingleTokenEligible1398Expr =
      ncCertHeadSingleTokenEligibleSpec1398
        (env.boolVal "resident")
        (env.boolVal "cert_head_enabled")
        (env.u64Val "proj_mode")
        (env.boolVal "use_dev_state")
        (env.boolVal "allow_non_graph") ∧
    evalBool env irNcLogitsValidAfterSingleStep1398Expr =
      ncLogitsValidAfterSingleStepSpec1398
        (env.u64Val "proj_mode")
        (env.boolVal "used_cert_head") ∧
    evalBool env irNcCertHeadUsesDevPos1398Expr =
      ncCertHeadUsesDevPosSpec1398 (env.boolVal "use_dev_state") := by
  have h1 : Core.HardwareAxioms.u64MaxNat.min ncOutProjGreedyIdOnly1398 = ncOutProjGreedyIdOnly1398 := by decide
  have h2 : Core.HardwareAxioms.u64MaxNat.min ncOutProjFullLogits1398 = ncOutProjFullLogits1398 := by decide
  refine ⟨?_, ?_, ?_⟩
  · simp [evalBool, evalU64, irNcCertHeadSingleTokenEligible1398Expr,
      ncCertHeadSingleTokenEligibleSpec1398, h1, Bool.and_assoc]
  · simp [evalBool, evalU64, irNcLogitsValidAfterSingleStep1398Expr,
      ncLogitsValidAfterSingleStepSpec1398, h2]
  · rfl

end LeanSonic.Proofs.NemoChonkLongCertHead1398
