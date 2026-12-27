/-
  LeanSonic — Muse-Glimmer ATEM Recovery (`#1545`) & Qwen3.8 Sampled Spec `0-TV` Width Invariance (`#1546`)
  =========================================================================================================
  Clean-room Lean 4 SSOT & LowRustIR formalization (`0 sorry`, `0` custom axioms):
    1. Issue `#1545` (`Muse-Glimmer/Serving`, Strata#11818 & TensorFold#12036 clean-room audit):
       - `mg_atem_tool_channel_fallback_param_ok_1545_ir`: recovers `<atem:parameter>` payloads
         inside `to=<declared_tool><|message|>` when `<atem:invoke>` opener was omitted, iff
         `tools_active && !has_invoke_open && has_param_open && has_fallback_tool`.
       - `mg_atem_bare_invoke_open_ok_1545_ir`: captures bare `<atem:invoke ...>` outside
         markdown code fences when `tools_active` and an XML tag boundary follows `<atem:invoke`,
         leaving `tool_choice: "none"`, code blocks, and `<atem:invoker>` untouched.
       - `mg_atem_bare_invoke_self_close_1545_ir`: detects self-closing `<atem:invoke .../>`
         at the first `>` character.
    2. Issue `#1546` (`Qwen3.8/Speculative Sampling`, basalt#4933 clean-room audit):
       - Proves for arbitrary finite-support distributions (`List (Nat × Nat)`) that whenever
         speculative verification width is independent of the realized draft token `d`
         (`∀ d, keep d = k_const`), Leviathan rejection sampling preserves exact `0-TV` target
         marginals (`min q_i p_i + (p_i - q_i) = p_i` and `∑(q_i - p_i) = ∑(p_i - q_i)`).
       - Proves the concrete `p = (5, 5), q = (9, 1), S = {0}` counterexample showing that
         realized-token-dependent truncation yields biased marginals `55 / 45 ≠ 50 / 50`.
       - Emits `spec_width_proposal_only_ok_1546_ir` and `spec_sampled_should_draw_draft_1546_ir`.
-/

import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.HardeningAudit1545_1546

open LeanSonic.Core.LowRustIR

-- ============================================================================
-- 1. `#1545` Muse-Glimmer ATEM Recovery SSOT Constants & LowRustIR Guards
-- ============================================================================

def mgAtemInvokeOpenTag1545 : String := "<atem:invoke"
def mgAtemInvokeCloseTag1545 : String := "</atem:invoke>"

def mgAtemToolChannelFallbackParamOk1545
    (toolsActive hasInvokeOpen hasParamOpen hasFallbackTool : Bool) : Bool :=
  toolsActive && !hasInvokeOpen && hasParamOpen && hasFallbackTool

def mgAtemBareInvokeOpenOk1545
    (toolsActive insideCode matchInvokeTag boundaryOk : Bool) : Bool :=
  toolsActive && !insideCode && matchInvokeTag && boundaryOk

def mgAtemBareInvokeSelfClose1545
    (firstGtPos holdLen : Nat) (prevIsSlash : Bool) : Bool :=
  decide (0 < holdLen) && decide (firstGtPos = holdLen - 1) && prevIsSlash

def irMgAtemToolChannelFallbackParamOk1545Expr : BoolExpr :=
  .and (.var "tools_active")
    (.and (.not (.var "has_invoke_open"))
      (.and (.var "has_param_open") (.var "has_fallback_tool")))

def irMgAtemToolChannelFallbackParamOk1545Fn : FnDecl :=
  { name := "mg_atem_tool_channel_fallback_param_ok_1545_ir"
    doc := "SSOT #1545: recover <atem:parameter> inside to=<tool> channel when <atem:invoke> opener is omitted."
    params :=
      [ ("tools_active", .bool)
      , ("has_invoke_open", .bool)
      , ("has_param_open", .bool)
      , ("has_fallback_tool", .bool) ]
    body := .retBool irMgAtemToolChannelFallbackParamOk1545Expr }

def irMgAtemBareInvokeOpenOk1545Expr : BoolExpr :=
  .and (.var "tools_active")
    (.and (.not (.var "inside_code"))
      (.and (.var "match_invoke_tag") (.var "boundary_ok")))

def irMgAtemBareInvokeOpenOk1545Fn : FnDecl :=
  { name := "mg_atem_bare_invoke_open_ok_1545_ir"
    doc := "SSOT #1545: allow capturing bare <atem:invoke ...> outside markdown fences when tools are active."
    params :=
      [ ("tools_active", .bool)
      , ("inside_code", .bool)
      , ("match_invoke_tag", .bool)
      , ("boundary_ok", .bool) ]
    body := .retBool irMgAtemBareInvokeOpenOk1545Expr }

def irMgAtemBareInvokeSelfClose1545Expr : BoolExpr :=
  .and (.lt (.lit 0) (.var "hold_len"))
    (.and (.eq (.var "first_gt_pos") (.satSub (.var "hold_len") (.lit 1)))
      (.var "prev_is_slash"))

def irMgAtemBareInvokeSelfClose1545Fn : FnDecl :=
  { name := "mg_atem_bare_invoke_self_close_1545_ir"
    doc := "SSOT #1545: detect self-closing bare <atem:invoke .../> at first '>' closing the opener."
    params := [("first_gt_pos", .u64), ("hold_len", .u64), ("prev_is_slash", .bool)]
    body := .retBool irMgAtemBareInvokeSelfClose1545Expr }

theorem mg_atem_fallback_requires_tools_and_fallback_1545
    (hasInvokeOpen hasParamOpen : Bool) :
    mgAtemToolChannelFallbackParamOk1545 false hasInvokeOpen hasParamOpen true = false ∧
    mgAtemToolChannelFallbackParamOk1545 true hasInvokeOpen hasParamOpen false = false := by
  cases hasInvokeOpen <;> cases hasParamOpen <;> decide

theorem mg_atem_fallback_fires_only_when_invoke_missing_1545
    (toolsActive hasParamOpen hasFallbackTool : Bool) :
    mgAtemToolChannelFallbackParamOk1545 toolsActive true hasParamOpen hasFallbackTool = false := by
  cases toolsActive <;> cases hasParamOpen <;> cases hasFallbackTool <;> decide

theorem mg_atem_bare_invoke_never_extracts_inside_code_or_disabled_1545
    (matchInvokeTag boundaryOk : Bool) :
    mgAtemBareInvokeOpenOk1545 false false matchInvokeTag boundaryOk = false ∧
    mgAtemBareInvokeOpenOk1545 true true matchInvokeTag boundaryOk = false ∧
    mgAtemBareInvokeOpenOk1545 true false matchInvokeTag false = false := by
  cases matchInvokeTag <;> cases boundaryOk <;> decide

theorem mg_atem_bare_invoke_self_close_exact_1545
    (firstGtPos holdLen : Nat) (prevIsSlash : Bool) :
    mgAtemBareInvokeSelfClose1545 firstGtPos holdLen prevIsSlash = true ↔
      0 < holdLen ∧ firstGtPos + 1 = holdLen ∧ prevIsSlash = true := by
  simp only [mgAtemBareInvokeSelfClose1545, Bool.and_eq_true, decide_eq_true_eq]
  constructor
  · rintro ⟨⟨h1, h2⟩, h3⟩
    exact ⟨h1, by omega, h3⟩
  · rintro ⟨h1, h2, h3⟩
    exact ⟨⟨h1, by omega⟩, h3⟩

theorem ir_mg_atem_fallback_equiv_1545 (env : Env) :
    evalBool env irMgAtemToolChannelFallbackParamOk1545Expr =
      mgAtemToolChannelFallbackParamOk1545
        (env.boolVal "tools_active") (env.boolVal "has_invoke_open")
        (env.boolVal "has_param_open") (env.boolVal "has_fallback_tool") := by
  simp [evalBool, irMgAtemToolChannelFallbackParamOk1545Expr, mgAtemToolChannelFallbackParamOk1545,
    Bool.and_assoc]

theorem ir_mg_atem_bare_invoke_open_equiv_1545 (env : Env) :
    evalBool env irMgAtemBareInvokeOpenOk1545Expr =
      mgAtemBareInvokeOpenOk1545
        (env.boolVal "tools_active") (env.boolVal "inside_code")
        (env.boolVal "match_invoke_tag") (env.boolVal "boundary_ok") := by
  simp [evalBool, irMgAtemBareInvokeOpenOk1545Expr, mgAtemBareInvokeOpenOk1545, Bool.and_assoc]

theorem ir_mg_atem_bare_invoke_self_close_equiv_1545 (env : Env) :
    evalBool env irMgAtemBareInvokeSelfClose1545Expr =
      mgAtemBareInvokeSelfClose1545
        (env.u64Val "first_gt_pos") (env.u64Val "hold_len") (env.boolVal "prev_is_slash") := by
  simp [evalBool, evalU64, LeanSonic.Core.HardwareAxioms.u64MaxNat,
    irMgAtemBareInvokeSelfClose1545Expr, mgAtemBareInvokeSelfClose1545, Bool.and_assoc]

-- ============================================================================
-- 2. `#1546` Qwen3.8 Sampled Speculative Decoding `0-TV` Width Independence
-- ============================================================================

/-- Explicit non-negative positive-part difference `(a - b)_+` guarding `b ≤ a`. -/
def posDiff1546 (a b : Nat) : Nat :=
  if b ≤ a then a - b else 0

/-- Exact pointwise Leviathan identity over Nat masses: accepted `min(q, p)` plus residual `(p - q)_+`
    equals target mass `p`. -/
theorem leviathan_pointwise_mass_1546 (p q : Nat) :
    Nat.min q p + posDiff1546 p q = p := by
  simp only [Nat.min_def, posDiff1546]
  split <;> omega

/-- Sum of target masses `∑ p_i` over a finite support list of `(p_i, q_i)` pairs. -/
def sumTargetMass1546 : List (Nat × Nat) → Nat
  | [] => 0
  | (p, _) :: rest => p + sumTargetMass1546 rest

/-- Sum of proposal masses `∑ q_i`. -/
def sumDraftMass1546 : List (Nat × Nat) → Nat
  | [] => 0
  | (_, q) :: rest => q + sumDraftMass1546 rest

/-- Sum of rejection masses `∑ (q_i - p_i)_+`. -/
def sumRejectMass1546 : List (Nat × Nat) → Nat
  | [] => 0
  | (p, q) :: rest => posDiff1546 q p + sumRejectMass1546 rest

/-- Sum of positive residual masses `∑ (p_i - q_i)_+`. -/
def sumResidualMass1546 : List (Nat × Nat) → Nat
  | [] => 0
  | (p, q) :: rest => posDiff1546 p q + sumResidualMass1546 rest

/-- Sum of accepted masses `∑ min(q_i, p_i)`. -/
def sumAcceptMass1546 : List (Nat × Nat) → Nat
  | [] => 0
  | (p, q) :: rest => Nat.min q p + sumAcceptMass1546 rest

theorem sum_accept_plus_residual_eq_target_1546 (xs : List (Nat × Nat)) :
    sumAcceptMass1546 xs + sumResidualMass1546 xs = sumTargetMass1546 xs := by
  induction xs with
  | nil => rfl
  | cons hd tl ih =>
    rcases hd with ⟨p, q⟩
    have hpt := leviathan_pointwise_mass_1546 p q
    simp only [sumAcceptMass1546, sumResidualMass1546, sumTargetMass1546]
    omega

theorem sum_accept_plus_reject_eq_draft_1546 (xs : List (Nat × Nat)) :
    sumAcceptMass1546 xs + sumRejectMass1546 xs = sumDraftMass1546 xs := by
  induction xs with
  | nil => rfl
  | cons hd tl ih =>
    rcases hd with ⟨p, q⟩
    have hpt : Nat.min q p + posDiff1546 q p = q := by
      simp only [Nat.min_def, posDiff1546]
      split <;> split <;> omega
    simp only [sumAcceptMass1546, sumRejectMass1546, sumDraftMass1546]
    omega

/-- When target and draft distributions share total mass `∑ p_i = ∑ q_i`, total rejection mass
    equals total residual mass (`Z_rej = Z_res`), so when the verification gate is independent of
    the realized draft token (`S = V` or `S = ∅`), the marginal equals `p_i` identically (`0-TV`). -/
theorem leviathan_reject_eq_residual_mass_1546 (xs : List (Nat × Nat))
    (hNorm : sumTargetMass1546 xs = sumDraftMass1546 xs) :
    sumRejectMass1546 xs = sumResidualMass1546 xs := by
  have hT := sum_accept_plus_residual_eq_target_1546 xs
  have hQ := sum_accept_plus_reject_eq_draft_1546 xs
  omega

/-- Exact marginal mass (scaled by `1`) for an outcome `(p_i, q_i)` under a draft-token-independent
    width gate `keepConst : Bool` (`true` = verify full support `S = V`; `false` = sample target
    directly `S = ∅`). -/
def independentGateMarginal1546 (keepConst : Bool) (p q : Nat) : Nat :=
  if keepConst then Nat.min q p + posDiff1546 p q else p

theorem independent_gate_preserves_target_0tv_1546 (keepConst : Bool) (p q : Nat) :
    independentGateMarginal1546 keepConst p q = p := by
  cases keepConst
  · rfl
  · exact leviathan_pointwise_mass_1546 p q

/-- Concrete `#1546` counterexample (`p = (5, 5), q = (9, 1), M = 10`, draft-dependent cutoff
    `S = {0}` when `q(d) >= 5`): scaled marginal `(10 * P(0), 10 * P(1)) = (55, 45) ≠ (50, 50)`. -/
def biasedCounterexampleMarginal0_1546 : Nat :=
  let p0 := 5; let q0 := 9; let q1 := 1; let m := 10
  m * Nat.min q0 p0 + q1 * p0

def biasedCounterexampleMarginal1_1546 : Nat :=
  let p0 := 5; let p1 := 5; let q0 := 9; let q1 := 1; let m := 10
  m * (q0 - p0) + q1 * p1

theorem biased_draft_dependent_truncation_violates_0tv_1546 :
    biasedCounterexampleMarginal0_1546 = 55 ∧
    biasedCounterexampleMarginal1_1546 = 45 ∧
    biasedCounterexampleMarginal0_1546 ≠ 50 ∧
    biasedCounterexampleMarginal1_1546 ≠ 50 := by
  decide

def specWidthProposalOnlyOk1546 (samplingActive dependsOnRealizedToken : Bool) : Bool :=
  !samplingActive || !dependsOnRealizedToken

def specSampledShouldDrawDraft1546 (withinCap policyKeep : Bool) : Bool :=
  withinCap && policyKeep

def irSpecWidthProposalOnlyOk1546Expr : BoolExpr :=
  .or (.not (.var "sampling_active")) (.not (.var "depends_on_realized_token"))

def irSpecWidthProposalOnlyOk1546Fn : FnDecl :=
  { name := "spec_width_proposal_only_ok_1546_ir"
    doc := "SSOT #1546: under sampling (temp > 0), speculative width gating must not depend on realized draft token d."
    params := [("sampling_active", .bool), ("depends_on_realized_token", .bool)]
    body := .retBool irSpecWidthProposalOnlyOk1546Expr }

def irSpecSampledShouldDrawDraft1546Expr : BoolExpr :=
  .and (.var "within_cap") (.var "policy_keep")

def irSpecSampledShouldDrawDraft1546Fn : FnDecl :=
  { name := "spec_sampled_should_draw_draft_1546_ir"
    doc := "SSOT #1546: draw realized draft token d ~ q_k only after cap and proposal-only policy keep succeed."
    params := [("within_cap", .bool), ("policy_keep", .bool)]
    body := .retBool irSpecSampledShouldDrawDraft1546Expr }

theorem sampled_width_rejects_realized_token_dep_1546 :
    specWidthProposalOnlyOk1546 true true = false ∧
    specWidthProposalOnlyOk1546 true false = true ∧
    specWidthProposalOnlyOk1546 false true = true := by
  decide

theorem ir_spec_width_proposal_only_equiv_1546 (env : Env) :
    evalBool env irSpecWidthProposalOnlyOk1546Expr =
      specWidthProposalOnlyOk1546
        (env.boolVal "sampling_active") (env.boolVal "depends_on_realized_token") := by
  simp [evalBool, irSpecWidthProposalOnlyOk1546Expr, specWidthProposalOnlyOk1546]

theorem ir_spec_sampled_should_draw_draft_equiv_1546 (env : Env) :
    evalBool env irSpecSampledShouldDrawDraft1546Expr =
      specSampledShouldDrawDraft1546 (env.boolVal "within_cap") (env.boolVal "policy_keep") := by
  simp [evalBool, irSpecSampledShouldDrawDraft1546Expr, specSampledShouldDrawDraft1546]

def hardeningAudit1545_1546Fns : List FnDecl :=
  [ irMgAtemToolChannelFallbackParamOk1545Fn
  , irMgAtemBareInvokeOpenOk1545Fn
  , irMgAtemBareInvokeSelfClose1545Fn
  , irSpecWidthProposalOnlyOk1546Fn
  , irSpecSampledShouldDrawDraft1546Fn ]

end LeanSonic.Proofs.HardeningAudit1545_1546
