/-
  LeanSonic — NemoChonk LayerNorm WAR SMEM Disjointness (`#1482`) &
              Unoffered Tool-Call Name Rejection (`#1483`)
  ===================================================================
  Clean-room Lean 4 SSOT formal proofs and Layer 2 `LowRustIR` guards
  (`0 sorry`, `0` custom axioms, `0 native_decide`):
    1. Issue `#1482` (`TensorFold#11778` self-audit): proves that splitting
       `nc_layernorm_3072` / `nc_layernorm_3072_batch` shared reduction scratch
       into disjoint `sm_sum[8]` (`[0, 32)`) and `sm_sq[8]` (`[32, 64)`)
       eliminates cross-warp Write-After-Read hazards with `0` extra barriers
       and `64 B <= 65,536 B` SMEM.
    2. Issue `#1483` (`basalt#4522`/`PR #4616`, `Strata#11587`/`#11596` self-audit):
       proves that unoffered tool names are rejected across NemoChonk, Inkling-2,
       Dory2, and Qwen4 (`serving_tool_call_name_allowed_1483_ir`) and that when
       every parsed call is unoffered (`validCount = 0`), HTTP finish_reason
       reconciliation never emits `ToolCalls (2)` and safely yields `Stop (0)`
       when not truncated at `max_tokens`.
-/

import LeanSonic.Core.LowRustIR
import LeanSonic.Proofs.ServingHardening1275_1276

namespace LeanSonic.Proofs.HardeningAudit1482_1483

open LeanSonic.Core.LowRustIR
open LeanSonic.Proofs.ServingHardening1275_1276

-- ============================================================================
-- 1. Issue `#1482`: Disjoint Shared-Memory Reduction Banks (`sm_sum` vs `sm_sq`)
-- ============================================================================

def ncLayernormWarps1482 : Nat := 8
def ncLayernormSmemSumOffset1482 : Nat := 0
def ncLayernormSmemSumBytes1482 : Nat := ncLayernormWarps1482 * 4
def ncLayernormSmemSqOffset1482 : Nat := ncLayernormSmemSumBytes1482
def ncLayernormSmemSqBytes1482 : Nat := ncLayernormWarps1482 * 4
def ncLayernormSmemTotalBytes1482 : Nat := ncLayernormSmemSumBytes1482 + ncLayernormSmemSqBytes1482

/-- Theorem (`#1482`): Every byte address written to `sm_sq[w]` is strictly greater than
    every byte address read from `sm_sum[l]`, making WAR hazards structurally impossible
    without adding any extra `__syncthreads()`, while staying at `64 B <= 65,536 B` SMEM. -/
theorem nc_layernorm_smem_war_disjoint_1482 (l w : Nat) (hl : l < ncLayernormWarps1482)
    (_hw : w < ncLayernormWarps1482) :
    ncLayernormSmemSumOffset1482 + l * 4 + 4 ≤ ncLayernormSmemSqOffset1482 + w * 4 ∧
    ncLayernormSmemTotalBytes1482 = 64 ∧
    ncLayernormSmemTotalBytes1482 ≤ 65536 := by
  unfold ncLayernormWarps1482 at hl
  unfold ncLayernormSmemSumOffset1482 ncLayernormSmemSqOffset1482 ncLayernormSmemTotalBytes1482
  unfold ncLayernormSmemSumBytes1482 ncLayernormSmemSqBytes1482 ncLayernormWarps1482
  omega

-- ============================================================================
-- 2. Issue `#1483`: Unoffered Tool-Call Name Rejection & `finish_reason` Safety
-- ============================================================================

def servingToolCallNameAllowed1483 (toolsActive isDeclared : Bool) : Bool :=
  toolsActive && isDeclared

def countAllowedToolCalls1483 (toolsActive : Bool) (declaredFlags : List Bool) : Nat :=
  (declaredFlags.filter (fun d => servingToolCallNameAllowed1483 toolsActive d)).length

theorem serving_unoffered_tool_rejected_1483 (toolsActive : Bool) :
    servingToolCallNameAllowed1483 toolsActive false = false := by
  cases toolsActive <;> rfl

theorem serving_inactive_tools_rejected_1483 (isDeclared : Bool) :
    servingToolCallNameAllowed1483 false isDeclared = false := by
  rfl

theorem serving_all_unoffered_yields_zero_count_1483
    (toolsActive : Bool) (flags : List Bool)
    (hNone : ∀ f ∈ flags, f = false) :
    countAllowedToolCalls1483 toolsActive flags = 0 := by
  induction flags with
  | nil => rfl
  | cons hd tl ih =>
      have hhd : hd = false := hNone hd (List.mem_cons_self ..)
      have htl : ∀ f ∈ tl, f = false := fun f hf => hNone f (List.mem_cons_of_mem hd hf)
      subst hhd
      unfold countAllowedToolCalls1483 at ih ⊢
      simp only [List.filter_cons, serving_unoffered_tool_rejected_1483, Bool.false_eq_true, ite_false]
      exact ih htl

/-- End-to-end HTTP `finish_reason` safety (`#1483` × `#1389`):
    When all parsed model tool calls are unoffered (`countAllowedToolCalls1483 = 0`)
    and generation did not hit `max_tokens`, `http_reconcile_finish_reason_1389_ir`
    never emits `ToolCalls (2)` and always falls back to `Stop (0)` when `rawFinish = 2`. -/
theorem serving_unoffered_only_yields_stop_1483
    (toolsActive : Bool) (flags : List Bool)
    (hNone : ∀ f ∈ flags, f = false) :
    let validCnt := countAllowedToolCalls1483 toolsActive flags
    let env : Env :=
      { u64Val := fun k =>
          if k == "raw_finish_code" then 2
          else if k == "valid_tool_calls_count" then validCnt
          else 0
        boolVal := fun _ => false }
    evalU64 env irHttpReconcileFinishReason1389Expr = 0 ∧
    evalU64 env irHttpReconcileFinishReason1389Expr ≠ 2 := by
  have hZero : countAllowedToolCalls1483 toolsActive flags = 0 :=
    serving_all_unoffered_yields_zero_count_1483 toolsActive flags hNone
  have hDemote := ir_http_reconcile_finish_reason_demotes_empty_1389
    { u64Val := fun k =>
        if k == "raw_finish_code" then 2
        else if k == "valid_tool_calls_count" then 0
        else 0
      boolVal := fun _ => false }
    rfl rfl
  dsimp only
  rw [hZero, hDemote]
  decide

-- ============================================================================
-- 3. `LowRustIR` Expression, Exactness Proof & Export List
-- ============================================================================

def irServingToolCallNameAllowed1483Expr : BoolExpr :=
  .and (.var "tools_active") (.var "is_declared")

theorem ir_serving_tool_call_name_allowed_1483_exact (toolsActive isDeclared : Bool) :
    evalBool
      { u64Val := fun _ => 0
        boolVal := fun k =>
          if k == "tools_active" then toolsActive
          else if k == "is_declared" then isDeclared
          else false }
      irServingToolCallNameAllowed1483Expr =
      servingToolCallNameAllowed1483 toolsActive isDeclared := by
  cases toolsActive <;> cases isDeclared <;> rfl

def hardeningAudit1482_1483Fns : List FnDecl :=
  [ { name := "serving_tool_call_name_allowed_1483_ir"
      doc := "SSOT #1483: accept a parsed tool call into OpenAI tool_calls iff tools_active && is_declared in req.tools."
      params := [("tools_active", .bool), ("is_declared", .bool)]
      body := .retBool irServingToolCallNameAllowed1483Expr }
  ]

end LeanSonic.Proofs.HardeningAudit1482_1483
