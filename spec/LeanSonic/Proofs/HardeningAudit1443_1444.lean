/-
  LeanSonic — Serving Prefix-Reuse & Cgroup Hierarchy Hardening (`#1443`, `#1444`)
  ============================================================================
  Clean-room Lean 4 LowRustIR formalization for:
    1. Issue `#1443` (`tool_choice: "none"` prompt-prefix invariance):
       Separates prompt-side `tools` declaration injection (`serving_tools_inject_prompt_1443_ir`)
       from decode-side tool-call extraction (`serving_tools_allow_call_1443_ir`) and
       `ToolChoice::None` opener-token logit masking (`serving_tool_choice_none_mask_active_1443_ir`),
       proving that system-prompt tool declarations stay bit-identical across `auto` / `none` turns
       while tool execution is strictly blocked when `tool_choice = "none"`.
    2. Issue `#1444` (Linux cgroup v2/v1 parent-hierarchy minimum available RAM):
       Formalizes associative minimum reduction across cgroup ancestor directories
       (`systemd` `user.slice` / `user-1000.slice` / leaf) and proves that the folded minimum
       never exceeds any ancestor's available limit (`cgroup_hierarchy_min_le_all_1444`).
-/

import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.HardeningAudit1443_1444

open LeanSonic.Core.LowRustIR

-- ============================================================================
-- 1. `#1443` Separated Tool Prompt Injection vs Extraction vs Logit Mask
-- ============================================================================

def servingToolsInjectPrompt1443 (hasTools : Bool) : Bool := hasTools

def servingToolsAllowCall1443 (hasTools toolChoiceNone : Bool) : Bool :=
  hasTools && !toolChoiceNone

def servingToolChoiceNoneMaskActive1443 (hasTools toolChoiceNone : Bool) : Bool :=
  hasTools && toolChoiceNone

def irServingToolsInjectPrompt1443Expr : BoolExpr := .var "has_tools"

def irServingToolsInjectPrompt1443Fn : FnDecl :=
  { name := "serving_tools_inject_prompt_1443_ir"
    doc := "SSOT #1443: inject tool declarations into prompt whenever tools are non-empty, independent of tool_choice=none so multi-turn prefix caches stay hot."
    params := [("has_tools", .bool)]
    body := .retBool irServingToolsInjectPrompt1443Expr }

def irServingToolsAllowCall1443Expr : BoolExpr :=
  .and (.var "has_tools") (.not (.var "tool_choice_none"))

def irServingToolsAllowCall1443Fn : FnDecl :=
  { name := "serving_tools_allow_call_1443_ir"
    doc := "SSOT #1443: allow structured tool-call extraction only when tools are declared and tool_choice != none."
    params := [("has_tools", .bool), ("tool_choice_none", .bool)]
    body := .retBool irServingToolsAllowCall1443Expr }

def irServingToolChoiceNoneMaskActive1443Expr : BoolExpr :=
  .and (.var "has_tools") (.var "tool_choice_none")

def irServingToolChoiceNoneMaskActive1443Fn : FnDecl :=
  { name := "serving_tool_choice_none_mask_active_1443_ir"
    doc := "SSOT #1443: activate tool-call opener logit suppression iff tools are present and tool_choice == none (0-ULP no-op otherwise)."
    params := [("has_tools", .bool), ("tool_choice_none", .bool)]
    body := .retBool irServingToolChoiceNoneMaskActive1443Expr }

theorem prompt_prefix_invariant_under_tool_choice_none_1443
    (hasTools : Bool) :
    servingToolsInjectPrompt1443 hasTools = hasTools := rfl

theorem allow_call_false_when_none_1443 (hasTools : Bool) :
    servingToolsAllowCall1443 hasTools true = false := by
  cases hasTools <;> rfl

theorem allow_call_false_when_no_tools_1443 (tcNone : Bool) :
    servingToolsAllowCall1443 false tcNone = false := rfl

theorem none_mask_active_iff_1443 (hasTools tcNone : Bool) :
    servingToolChoiceNoneMaskActive1443 hasTools tcNone = true ↔
      (hasTools = true ∧ tcNone = true) := by
  cases hasTools <;> cases tcNone <;> simp [servingToolChoiceNoneMaskActive1443]

theorem allow_call_and_none_mask_disjoint_1443 (hasTools tcNone : Bool) :
    (servingToolsAllowCall1443 hasTools tcNone &&
      servingToolChoiceNoneMaskActive1443 hasTools tcNone) = false := by
  cases hasTools <;> cases tcNone <;> rfl

theorem no_mask_overhead_when_auto_1443 (hasTools : Bool) :
    servingToolChoiceNoneMaskActive1443 hasTools false = false := by
  cases hasTools <;> rfl

theorem partition_when_tools_present_1443 (tcNone : Bool) :
    (servingToolsAllowCall1443 true tcNone ||
      servingToolChoiceNoneMaskActive1443 true tcNone) = true := by
  cases tcNone <;> rfl

theorem ir_serving_tools_inject_prompt_1443_exact (hasTools : Bool) :
    evalBool { u64Val := fun _ => 0, boolVal := fun k => if k == "has_tools" then hasTools else false }
      irServingToolsInjectPrompt1443Expr =
      servingToolsInjectPrompt1443 hasTools := rfl

theorem ir_serving_tools_allow_call_1443_exact (hasTools tcNone : Bool) :
    evalBool
      { u64Val := fun _ => 0
        boolVal := fun k => if k == "has_tools" then hasTools else if k == "tool_choice_none" then tcNone else false }
      irServingToolsAllowCall1443Expr =
      servingToolsAllowCall1443 hasTools tcNone := by
  cases hasTools <;> cases tcNone <;> rfl

theorem ir_serving_tool_choice_none_mask_active_1443_exact (hasTools tcNone : Bool) :
    evalBool
      { u64Val := fun _ => 0
        boolVal := fun k => if k == "has_tools" then hasTools else if k == "tool_choice_none" then tcNone else false }
      irServingToolChoiceNoneMaskActive1443Expr =
      servingToolChoiceNoneMaskActive1443 hasTools tcNone := by
  cases hasTools <;> cases tcNone <;> rfl

-- ============================================================================
-- 2. `#1444` Cgroup v2/v1 Parent-Hierarchy Minimum Available Bytes
-- ============================================================================

def cgroupParentMinStep1444 (accHas : Bool) (accAvail : Nat) (curHas : Bool) (curAvail : Nat) : Nat :=
  if !curHas then accAvail
  else if !accHas then curAvail
  else min accAvail curAvail

def irCgroupParentMinStep1444Expr : U64Expr :=
  .ite (.not (.var "cur_has"))
    (.var "acc_avail")
    (.ite (.not (.var "acc_has"))
      (.var "cur_avail")
      (.min (.var "acc_avail") (.var "cur_avail")))

def irCgroupParentMinStep1444Fn : FnDecl :=
  { name := "cgroup_parent_min_step_1444_ir"
    doc := "SSOT #1444: fold step returning tightest available memory limit across cgroup ancestor hierarchy."
    params :=
      [ ("acc_has", .bool)
      , ("acc_avail", .u64)
      , ("cur_has", .bool)
      , ("cur_avail", .u64) ]
    body := .retU64 irCgroupParentMinStep1444Expr }

def foldCgroupMin1444 : List (Option Nat) → Option Nat
  | [] => none
  | none :: rest => foldCgroupMin1444 rest
  | some v :: rest =>
    match foldCgroupMin1444 rest with
    | none => some v
    | some m => some (min v m)

theorem fold_cgroup_min_le_all_1444 :
    ∀ (xs : List (Option Nat)) (m v : Nat),
      foldCgroupMin1444 xs = some m →
      some v ∈ xs →
      m ≤ v
  | [], _, _, h, _ => by cases h
  | none :: rest, m, v, h, hMem => by
    simp only [foldCgroupMin1444] at h
    cases hMem with
    | tail _ hTail => exact fold_cgroup_min_le_all_1444 rest m v h hTail
  | some x :: rest, m, v, h, hMem => by
    simp only [foldCgroupMin1444] at h
    cases hRest : foldCgroupMin1444 rest with
    | none =>
      rw [hRest] at h
      injection h with hEq
      subst hEq
      cases hMem with
      | head => exact Nat.le_refl _
      | tail _ hTail =>
        exfalso
        have hSome : ∃ r, foldCgroupMin1444 rest = some r := by
          clear hRest
          induction rest with
          | nil => cases hTail
          | cons y ys ih =>
            cases y with
            | none =>
              cases hTail with
              | tail _ ht => exact ih ht
            | some w =>
              simp only [foldCgroupMin1444]
              cases foldCgroupMin1444 ys with
              | none => exact ⟨w, rfl⟩
              | some u => exact ⟨min w u, rfl⟩
        rcases hSome with ⟨r, hr⟩
        rw [hRest] at hr
        cases hr
    | some r =>
      rw [hRest] at h
      injection h with hEq
      subst hEq
      cases hMem with
      | head => exact Nat.min_le_left x r
      | tail _ hTail =>
        have hLe := fold_cgroup_min_le_all_1444 rest r v hRest hTail
        exact Nat.le_trans (Nat.min_le_right x r) hLe

theorem cgroup_parent_min_step_tighter_1444 (a b : Nat) :
    cgroupParentMinStep1444 true a true b ≤ a ∧
    cgroupParentMinStep1444 true a true b ≤ b := by
  simp only [cgroupParentMinStep1444, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
  exact ⟨Nat.min_le_left a b, Nat.min_le_right a b⟩

theorem cgroup_parent_min_step_identity_none_1444 (a : Nat) :
    cgroupParentMinStep1444 true a false 0 = a := rfl

theorem cgroup_parent_min_step_init_1444 (b : Nat) :
    cgroupParentMinStep1444 false 0 true b = b := rfl

theorem ir_cgroup_parent_min_step_1444_exact
    (accHas curHas : Bool) (accAvail curAvail : Nat) :
    evalU64
      { u64Val := fun k => if k == "acc_avail" then accAvail else if k == "cur_avail" then curAvail else 0
        boolVal := fun k => if k == "acc_has" then accHas else if k == "cur_has" then curHas else false }
      irCgroupParentMinStep1444Expr =
      cgroupParentMinStep1444 accHas accAvail curHas curAvail := by
  cases accHas <;> cases curHas <;> rfl

def hardeningAudit1443_1444Fns : List FnDecl :=
  [ irServingToolsInjectPrompt1443Fn
  , irServingToolsAllowCall1443Fn
  , irServingToolChoiceNoneMaskActive1443Fn
  , irCgroupParentMinStep1444Fn ]

end LeanSonic.Proofs.HardeningAudit1443_1444
