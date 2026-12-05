/-
  LeanSonic — Cross-Model Non-Interference & Sound Regression Test Selection (`Issue #499`)
  =========================================================================================
  Machine-checked Lean 4 Single Source of Truth (`0 sorry`, `0 native_decide`, `0 custom axiom`)
  governing:
    1. **Cross-Model `0-ULP` Non-Interference (`domain_non_interference`)**:
       Proves symmetrically across all three model families (`Inkling-2-Mini`,
       `Qwen3.8-Flash-Next`, `Qwen4-35B-A3B`) that when a change set `Δ` touches only
       one model's domain `m_changed`, the transitive `uses`-dependency closure of every
       other model `m_other ≠ m_changed` is strictly disjoint from `Δ`, guaranteeing
       bit-for-bit (`0-ULP`) output invariance.
    2. **Sound Regression Test Selection (`sound_test_selection_complete`)**:
       Proves that for any change set `Δ`, every test obligation of every component in
       the reverse-dependency impact closure `impactClosure Δ` is included in `selectTests Δ`,
       and any modification in `ModelDomain.common` automatically selects all model gates
       (zero false negatives).
    3. **Proof-Carrying Refinement Boundary Coverage (`refinement_boundary_covered`)**:
       Proves that for every component `c`, `selectTests [c]` covers all four refinement
       boundaries connecting Lean 4 formal proofs to hardware execution (`LeanFormalSpec`,
       `EmitCodegenSync`, `PtxasResourceAudit`, and `RuntimeZeroUlpMemcheck`).
-/

import LeanSonic.Axioms

namespace LeanSonic

/-- Canonical model ownership domain (`Issue #499`). -/
inductive ModelDomain where
  | common   -- Shared runtime, serving, grammar, FLIST, VramAdmission, Axioms & top-level CLI dispatch
  | inkling2 -- Inkling-2-Mini / Mid engine, kernels (`include/ink2/*`), and proofs
  | qwen38   -- Qwen3.8-Flash-Next engine, Engram/QSA/GDN/Looped kernels, and proofs
  | qwen4    -- Qwen4-35B-A3B engine, FP8/NVFP4/DFlash2/MTP kernels, and proofs
  deriving Repr, DecidableEq

/-- Concrete LLM families whose runtime execution must be pairwise non-interfering. -/
inductive TargetModel where
  | inkling2
  | qwen38
  | qwen4
  deriving Repr, DecidableEq

/-- Embeds a concrete `TargetModel` into `ModelDomain`. -/
def modelDomain : TargetModel → ModelDomain
  | .inkling2 => .inkling2
  | .qwen38   => .qwen38
  | .qwen4    => .qwen4

theorem modelDomain_injective (m₁ m₂ : TargetModel) (h : modelDomain m₁ = modelDomain m₂) :
    m₁ = m₂ := by
  cases m₁ <;> cases m₂ <;> cases h <;> rfl

theorem modelDomain_ne_common (m : TargetModel) : modelDomain m ≠ .common := by
  cases m <;> decide

/-- Exhaustive 15-component partition of the LeanSonic repository (`spec/`, `kernels/`, `crates/`).
    CI Gate 2 (`non_interference_gate.rs`) verifies 0 unclassified files and 0 undeclared edges
    against this exact SSOT emitted by `Emit.lean`. -/
inductive Component where
  | commonSpec
  | commonHeaders
  | commonFlist
  | commonCore
  | commonServing
  | inkling2Spec
  | inkling2Kernels
  | inkling2Engine
  | qwen38Spec
  | qwen38Kernels
  | qwen38Engine
  | qwen4Spec
  | qwen4Kernels
  | qwen4Engine
  | topDispatch
  deriving Repr, DecidableEq

def allComponents : List Component :=
  [ .commonSpec, .commonHeaders, .commonFlist, .commonCore, .commonServing
  , .inkling2Spec, .inkling2Kernels, .inkling2Engine
  , .qwen38Spec, .qwen38Kernels, .qwen38Engine
  , .qwen4Spec, .qwen4Kernels, .qwen4Engine
  , .topDispatch ]

theorem mem_allComponents (c : Component) : c ∈ allComponents := by
  cases c <;> simp [allComponents]

/-- Canonical string identifier emitted into `generated_non_interference.rs`. -/
def componentName : Component → String
  | .commonSpec      => "common_spec"
  | .commonHeaders   => "common_headers"
  | .commonFlist     => "common_flist"
  | .commonCore      => "common_core"
  | .commonServing   => "common_serving"
  | .inkling2Spec    => "inkling2_spec"
  | .inkling2Kernels => "inkling2_kernels"
  | .inkling2Engine  => "inkling2_engine"
  | .qwen38Spec      => "qwen38_spec"
  | .qwen38Kernels   => "qwen38_kernels"
  | .qwen38Engine    => "qwen38_engine"
  | .qwen4Spec       => "qwen4_spec"
  | .qwen4Kernels    => "qwen4_kernels"
  | .qwen4Engine     => "qwen4_engine"
  | .topDispatch     => "top_dispatch"

def domainName : ModelDomain → String
  | .common   => "common"
  | .inkling2 => "inkling2"
  | .qwen38   => "qwen38"
  | .qwen4    => "qwen4"

/-- Assigns each `Component` to its `ModelDomain`. -/
def domain : Component → ModelDomain
  | .commonSpec      => .common
  | .commonHeaders   => .common
  | .commonFlist     => .common
  | .commonCore      => .common
  | .commonServing   => .common
  | .inkling2Spec    => .inkling2
  | .inkling2Kernels => .inkling2
  | .inkling2Engine  => .inkling2
  | .qwen38Spec      => .qwen38
  | .qwen38Kernels   => .qwen38
  | .qwen38Engine    => .qwen38
  | .qwen4Spec       => .qwen4
  | .qwen4Kernels    => .qwen4
  | .qwen4Engine     => .qwen4
  | .topDispatch     => .common

/-- Root execution engine component for each `TargetModel`. -/
def engineOf : TargetModel → Component
  | .inkling2 => .inkling2Engine
  | .qwen38   => .qwen38Engine
  | .qwen4    => .qwen4Engine

/-- Direct forward dependency (`uses` / `#include` / `import`) list `usesDeps c`:
    lists all components `d` that `c` is allowed to depend on. -/
def usesDeps : Component → List Component
  | .commonSpec      => [.commonSpec]
  | .commonHeaders   => [.commonHeaders, .commonSpec]
  | .commonFlist     => [.commonFlist, .commonHeaders, .commonCore, .commonSpec]
  | .commonCore      => [.commonCore, .commonHeaders, .commonFlist, .commonServing, .commonSpec]
  | .commonServing   => [.commonServing, .commonCore, .commonSpec]
  | .inkling2Spec    => [.inkling2Spec, .commonSpec]
  | .inkling2Kernels => [.inkling2Kernels, .inkling2Spec, .commonHeaders, .commonSpec]
  | .inkling2Engine  => [.inkling2Engine, .inkling2Kernels, .inkling2Spec, .commonCore, .commonFlist, .commonServing, .commonHeaders, .commonSpec]
  | .qwen38Spec      => [.qwen38Spec, .commonSpec]
  | .qwen38Kernels   => [.qwen38Kernels, .qwen38Spec, .commonHeaders, .commonSpec]
  | .qwen38Engine    => [.qwen38Engine, .qwen38Kernels, .qwen38Spec, .commonCore, .commonFlist, .commonServing, .commonHeaders, .commonSpec]
  | .qwen4Spec       => [.qwen4Spec, .commonSpec]
  | .qwen4Kernels    => [.qwen4Kernels, .qwen4Spec, .commonHeaders, .commonSpec]
  | .qwen4Engine     => [.qwen4Engine, .qwen4Kernels, .qwen4Spec, .commonCore, .commonFlist, .commonServing, .commonHeaders, .commonSpec]
  | .topDispatch     => allComponents

/-- Exact pre-computed and transitively closed forward dependency set for each component. -/
def usesClosureOf : Component → List Component
  | .commonSpec      => [.commonSpec]
  | .commonHeaders   => [.commonHeaders, .commonSpec]
  | .commonFlist     => [.commonFlist, .commonHeaders, .commonCore, .commonServing, .commonSpec]
  | .commonCore      => [.commonCore, .commonHeaders, .commonFlist, .commonServing, .commonSpec]
  | .commonServing   => [.commonServing, .commonCore, .commonHeaders, .commonFlist, .commonSpec]
  | .inkling2Spec    => [.inkling2Spec, .commonSpec]
  | .inkling2Kernels => [.inkling2Kernels, .inkling2Spec, .commonHeaders, .commonSpec]
  | .inkling2Engine  => [.inkling2Engine, .inkling2Kernels, .inkling2Spec, .commonCore, .commonFlist, .commonServing, .commonHeaders, .commonSpec]
  | .qwen38Spec      => [.qwen38Spec, .commonSpec]
  | .qwen38Kernels   => [.qwen38Kernels, .qwen38Spec, .commonHeaders, .commonSpec]
  | .qwen38Engine    => [.qwen38Engine, .qwen38Kernels, .qwen38Spec, .commonCore, .commonFlist, .commonServing, .commonHeaders, .commonSpec]
  | .qwen4Spec       => [.qwen4Spec, .commonSpec]
  | .qwen4Kernels    => [.qwen4Kernels, .qwen4Spec, .commonHeaders, .commonSpec]
  | .qwen4Engine     => [.qwen4Engine, .qwen4Kernels, .qwen4Spec, .commonCore, .commonFlist, .commonServing, .commonHeaders, .commonSpec]
  | .topDispatch     => allComponents

/-- `usesClosureOf` is reflexive (`c ∈ usesClosureOf c`) and transitively closed under `usesDeps`! -/
theorem usesClosureOf_refl (c : Component) : c ∈ usesClosureOf c := by
  cases c <;> simp [usesClosureOf, allComponents]

theorem usesDeps_subset_usesClosureOf (u v : Component) (hv : v ∈ usesDeps u) :
    v ∈ usesClosureOf u := by
  revert hv
  cases u <;> cases v <;> simp [usesDeps, usesClosureOf, allComponents]

theorem usesClosureOf_trans (a b c : Component)
    (hb : b ∈ usesClosureOf a) (hc : c ∈ usesClosureOf b) :
    c ∈ usesClosureOf a := by
  cases a <;> cases b <;>
    (first | contradiction | (cases c <;> simp_all [usesClosureOf, allComponents]))

theorem usesClosureOf_closed (c u v : Component)
    (hu : u ∈ usesClosureOf c) (hv : v ∈ usesDeps u) :
    v ∈ usesClosureOf c :=
  usesClosureOf_trans c u v hu (usesDeps_subset_usesClosureOf u v hv)

/-- Direct cross-model edge prohibition: no component in model `m₁` ever depends on model `m₂ ≠ m₁`. -/
theorem zero_cross_model_uses_edges (c d : Component) (m₁ m₂ : TargetModel)
    (hNe : m₁ ≠ m₂)
    (hc : domain c = modelDomain m₁)
    (hd : d ∈ usesDeps c) :
    domain d ≠ modelDomain m₂ := by
  cases c <;> cases m₁ <;> (first | contradiction | (cases d <;> cases m₂ <;> simp_all [domain, modelDomain, usesDeps]))

/-- Domain isolation of the transitive `usesClosureOf`: every dependency reachable from `engineOf m`
    belongs exclusively to `.common` or `modelDomain m`. -/
theorem uses_closure_domain_isolated (m : TargetModel) (c : Component)
    (hc : c ∈ usesClosureOf (engineOf m)) :
    domain c = .common ∨ domain c = modelDomain m := by
  cases m <;> cases c <;> simp_all [engineOf, usesClosureOf, domain, modelDomain]

-- ============================================================================
-- Theorem 1: Cross-Model `0-ULP` Non-Interference (`domain_non_interference`)
-- ============================================================================

/-- Codebase snapshot mapping each `Component` to its source/binary digest (`Nat`). -/
abbrev CodeState := Component → Nat

/-- Theorem 1 (`domain_non_interference`, `Issue #499`):
    If all modified components in `delta` belong to `modelDomain mChanged` (e.g. `inkling2`),
    then for every other model `mOther ≠ mChanged` (e.g. `qwen4` or `qwen38`):
      1. `usesClosureOf (engineOf mOther)` is strictly disjoint from `delta`, and
      2. For any deterministic execution semantics `eval` that depends solely on a model's
         transitive `usesClosureOf`, `eval mOther st₁ = eval mOther st₂` (`0-ULP` bit-exact). -/
theorem domain_non_interference {α : Type}
    (mChanged mOther : TargetModel)
    (hDistinct : mChanged ≠ mOther)
    (delta : List Component)
    (hDeltaDomain : ∀ c ∈ delta, domain c = modelDomain mChanged)
    (st₁ st₂ : CodeState)
    (hUnchangedOutside : ∀ c, c ∉ delta → st₁ c = st₂ c)
    (eval : TargetModel → CodeState → α)
    (hExtensional : ∀ m s₁ s₂,
      (∀ c ∈ usesClosureOf (engineOf m), s₁ c = s₂ c) → eval m s₁ = eval m s₂) :
    (∀ c ∈ usesClosureOf (engineOf mOther), c ∉ delta) ∧
    eval mOther st₁ = eval mOther st₂ := by
  have hDisjoint : ∀ c ∈ usesClosureOf (engineOf mOther), c ∉ delta := by
    intro c hc hInDelta
    have hDomDelta : domain c = modelDomain mChanged := hDeltaDomain c hInDelta
    have hIso := uses_closure_domain_isolated mOther c hc
    cases hIso with
    | inl hCommon =>
      rw [hCommon] at hDomDelta
      exact modelDomain_ne_common mChanged hDomDelta.symm
    | inr hOther =>
      rw [hOther] at hDomDelta
      exact hDistinct (modelDomain_injective mChanged mOther hDomDelta.symm)
  refine ⟨hDisjoint, hExtensional mOther st₁ st₂ ?_⟩
  intro c hc
  exact hUnchangedOutside c (hDisjoint c hc)

-- ============================================================================
-- 2. Reverse-Impact Closure & Sound Regression Test Selection (`#499`)
-- ============================================================================

/-- Verification gates & per-model obligations connecting Lean 4 proofs to runtime execution. -/
inductive TestObligation where
  | leanLakeBuild          -- `lake build` + `ci/check_lean_axioms.py` (`Gate 1`)
  | emitHeaderSync         -- `lake exe leansonic-gen ..` + `git diff --exit-code` (`Gate 1`)
  | cargoWorkspaceTest     -- `cargo clippy` + `cargo test --workspace` + `non_interference_gate` (`Gate 2/3`)
  | commonSassAndParity    -- Shared kernels SASS `STACK: 0` + `leansonic verify-parity` (`Gate 2/3`)
  | inkling2SassPtxas      -- `inkling2_*_sm120.cu` SASS `STACK: 0` & `ptxas` resource parity (`Gate 2`)
  | inkling2ZeroUlpMemcheck -- `Inkling-2` `0-ULP` parity & `compute-sanitizer` memcheck (`Gate 3`)
  | qwen38SassPtxas        -- `qwen38_*_sm120.cu` SASS `STACK: 0` & `ptxas` resource parity (`Gate 2`)
  | qwen38ZeroUlpMemcheck  -- `Qwen3.8` `0-ULP` parity & `compute-sanitizer` memcheck (`Gate 3`)
  | qwen4SassPtxas         -- `qwen4_*_sm120.cu` SASS `STACK: 0` & `ptxas` resource parity (`Gate 2`)
  | qwen4ZeroUlpMemcheck   -- `Qwen4` `0-ULP` parity & `compute-sanitizer` memcheck (`Gate 3`)
  deriving Repr, DecidableEq

def allTestObligations : List TestObligation :=
  [ .leanLakeBuild, .emitHeaderSync, .cargoWorkspaceTest, .commonSassAndParity
  , .inkling2SassPtxas, .inkling2ZeroUlpMemcheck
  , .qwen38SassPtxas, .qwen38ZeroUlpMemcheck
  , .qwen4SassPtxas, .qwen4ZeroUlpMemcheck ]

theorem mem_allTestObligations (ob : TestObligation) : ob ∈ allTestObligations := by
  cases ob <;> simp [allTestObligations]

def obligationName : TestObligation → String
  | .leanLakeBuild           => "lean_lake_build_and_axiom_audit"
  | .emitHeaderSync          => "emit_codegen_header_sync"
  | .cargoWorkspaceTest      => "cargo_clippy_and_workspace_tests"
  | .commonSassAndParity     => "common_sass_and_verify_parity"
  | .inkling2SassPtxas       => "inkling2_sass_and_ptxas_audit"
  | .inkling2ZeroUlpMemcheck => "inkling2_0ulp_and_memcheck"
  | .qwen38SassPtxas         => "qwen38_sass_and_ptxas_audit"
  | .qwen38ZeroUlpMemcheck   => "qwen38_0ulp_and_memcheck"
  | .qwen4SassPtxas          => "qwen4_sass_and_ptxas_audit"
  | .qwen4ZeroUlpMemcheck    => "qwen4_0ulp_and_memcheck"

/-- Intrinsic test obligations required when component `c` is affected. -/
def obligations : Component → List TestObligation
  | .commonSpec      => allTestObligations
  | .commonHeaders   => allTestObligations
  | .commonFlist     => allTestObligations
  | .commonCore      => allTestObligations
  | .commonServing   => allTestObligations
  | .inkling2Spec    => [.leanLakeBuild, .emitHeaderSync, .cargoWorkspaceTest, .inkling2SassPtxas, .inkling2ZeroUlpMemcheck]
  | .inkling2Kernels => [.leanLakeBuild, .emitHeaderSync, .cargoWorkspaceTest, .inkling2SassPtxas, .inkling2ZeroUlpMemcheck]
  | .inkling2Engine  => [.leanLakeBuild, .emitHeaderSync, .cargoWorkspaceTest, .inkling2SassPtxas, .inkling2ZeroUlpMemcheck]
  | .qwen38Spec      => [.leanLakeBuild, .emitHeaderSync, .cargoWorkspaceTest, .qwen38SassPtxas, .qwen38ZeroUlpMemcheck]
  | .qwen38Kernels   => [.leanLakeBuild, .emitHeaderSync, .cargoWorkspaceTest, .qwen38SassPtxas, .qwen38ZeroUlpMemcheck]
  | .qwen38Engine    => [.leanLakeBuild, .emitHeaderSync, .cargoWorkspaceTest, .qwen38SassPtxas, .qwen38ZeroUlpMemcheck]
  | .qwen4Spec       => [.leanLakeBuild, .emitHeaderSync, .cargoWorkspaceTest, .qwen4SassPtxas, .qwen4ZeroUlpMemcheck]
  | .qwen4Kernels    => [.leanLakeBuild, .emitHeaderSync, .cargoWorkspaceTest, .qwen4SassPtxas, .qwen4ZeroUlpMemcheck]
  | .qwen4Engine     => [.leanLakeBuild, .emitHeaderSync, .cargoWorkspaceTest, .qwen4SassPtxas, .qwen4ZeroUlpMemcheck]
  | .topDispatch     => [.leanLakeBuild, .emitHeaderSync, .cargoWorkspaceTest]

/-- Reverse-dependency impact set for a single changed component `src`:
    every component `dst` whose transitive `usesClosureOf dst` contains `src`. -/
def impactOf (src : Component) : List Component :=
  allComponents.filter (fun dst => decide (src ∈ usesClosureOf dst))

/-- Transitive reverse-dependency impact closure `Reachable(Δ)`:
    contains `dst` iff `dst` transitively depends on at least one `src ∈ delta`. -/
def impactReachable (delta : List Component) : List Component :=
  allComponents.filter (fun dst => delta.any (fun src => decide (src ∈ usesClosureOf dst)))

theorem mem_impactReachable_iff (delta : List Component) (dst : Component) :
    dst ∈ impactReachable delta ↔ ∃ src ∈ delta, src ∈ usesClosureOf dst := by
  simp [impactReachable, mem_allComponents]

theorem delta_subset_impactReachable (delta : List Component) (c : Component) (hc : c ∈ delta) :
    c ∈ impactReachable delta := by
  rw [mem_impactReachable_iff]
  exact ⟨c, hc, usesClosureOf_refl c⟩

/-- Impact closure is closed under reverse `usesDeps`: if `u ∈ impactReachable delta` and
    `u ∈ usesDeps v` (`v` directly imports/includes `u`), then `v ∈ impactReachable delta`! -/
theorem impactReachable_closed_reverse_uses (delta : List Component) (u v : Component)
    (hu : u ∈ impactReachable delta) (hvu : u ∈ usesDeps v) :
    v ∈ impactReachable delta := by
  rw [mem_impactReachable_iff] at hu ⊢
  rcases hu with ⟨src, hSrcDelta, hSrcInU⟩
  exact ⟨src, hSrcDelta, usesClosureOf_trans v u src (usesDeps_subset_usesClosureOf v u hvu) hSrcInU⟩

/-- Deduplicated sound regression test selector `selectTests Δ` (`Issue #499`):
    - If any `c ∈ delta` has `domain c = .common` (including `topDispatch`), returns `allTestObligations`
      (100% full-suite fallback, zero false negatives).
    - Otherwise, collects every obligation of every `dst ∈ impactReachable delta` in canonical order. -/
def selectTests (delta : List Component) : List TestObligation :=
  if delta.any (fun c => decide (domain c = .common)) then
    allTestObligations
  else
    let reached := impactReachable delta
    allTestObligations.filter (fun ob => reached.any (fun c => decide (ob ∈ obligations c)))

/-- Theorem 2A (`sound_test_selection_complete`, `Issue #499`):
    For ANY change set `delta` and ANY component `c ∈ impactReachable delta`,
    every obligation `ob ∈ obligations c` is included in `selectTests delta`:
      `∀ c ∈ Reachable(Δ), obligations(c) ⊆ selectTests(Δ)`. -/
theorem sound_test_selection_complete (delta : List Component) (c : Component)
    (hc : c ∈ impactReachable delta) (ob : TestObligation) (hob : ob ∈ obligations c) :
    ob ∈ selectTests delta := by
  unfold selectTests
  split
  · exact mem_allTestObligations ob
  · simp only [List.mem_filter, mem_allTestObligations, true_and, List.any_eq_true, decide_eq_true_eq]
    exact ⟨c, hc, hob⟩

/-- Theorem 2B (`common` Fallback Completeness):
    If even a single component in `delta` belongs to `ModelDomain.common`, `selectTests delta`
    automatically includes ALL model obligations across `Inkling-2`, `Qwen3.8`, and `Qwen4`. -/
theorem common_change_selects_all_obligations (delta : List Component) (c : Component)
    (hc : c ∈ delta) (hCommon : domain c = .common) (ob : TestObligation) :
    ob ∈ selectTests delta := by
  unfold selectTests
  have hAny : (delta.any (fun x => decide (domain x = .common))) = true := by
    rw [List.any_eq_true]
    exact ⟨c, hc, decide_eq_true hCommon⟩
  simp only [hAny, ↓reduceIte]
  exact mem_allTestObligations ob

/-- Precision / Minimality Witness (`Issue #499` Gate 3):
    An `Inkling-2`-only change (`[.inkling2Kernels, .inkling2Engine]`) selects `Inkling-2` + base
    gates and strictly excludes `Qwen3.8` and `Qwen4` GPU gates! -/
theorem inkling2_only_diff_minimal_and_excludes_qwen :
    selectTests [.inkling2Kernels, .inkling2Engine] =
      [ .leanLakeBuild, .emitHeaderSync, .cargoWorkspaceTest
      , .inkling2SassPtxas, .inkling2ZeroUlpMemcheck ] := by
  decide

theorem qwen4_only_diff_minimal_and_excludes_inkling2_and_qwen38 :
    selectTests [.qwen4Spec, .qwen4Kernels, .qwen4Engine] =
      [ .leanLakeBuild, .emitHeaderSync, .cargoWorkspaceTest
      , .qwen4SassPtxas, .qwen4ZeroUlpMemcheck ] := by
  decide

theorem qwen38_only_diff_minimal_and_excludes_inkling2_and_qwen4 :
    selectTests [.qwen38Spec, .qwen38Kernels, .qwen38Engine] =
      [ .leanLakeBuild, .emitHeaderSync, .cargoWorkspaceTest
      , .qwen38SassPtxas, .qwen38ZeroUlpMemcheck ] := by
  decide

-- ============================================================================
-- Theorem 3: Proof-Carrying Refinement Boundary Coverage (`#499`)
-- ============================================================================

/-- The 4 proof-to-runtime refinement boundary layers connecting Layer 1 (Lean 4) to Layer 3 (CUDA/Rust). -/
inductive RefinementBoundary where
  | leanFormalSpec        -- Universal all-input / all-SKU Lean 4 theorems (`lake build` + axiom check)
  | emitCodegenSync       -- `Emit.lean` -> `.rs` / `.cuh` SSOT synchronization (`git diff --exit-code`)
  | ptxasResourceAudit    -- `ptxas` / `cuobjdump` SASS `STACK: 0` & SMEM/register bound verification
  | runtimeZeroUlpMemcheck -- Concrete GPU/CPU `0-ULP` parity & `compute-sanitizer` memcheck
  deriving Repr, DecidableEq, BEq

/-- Checks whether a selected test plan `plan` covers boundary `b` for domain `dom`. -/
def boundaryCoveredForDomain (b : RefinementBoundary) (dom : ModelDomain) (plan : List TestObligation) : Bool :=
  let has (ob : TestObligation) : Bool := decide (ob ∈ plan)
  match b with
  | .leanFormalSpec  => has .leanLakeBuild
  | .emitCodegenSync => has .emitHeaderSync
  | .ptxasResourceAudit =>
      match dom with
      | .common   => has .commonSassAndParity && has .inkling2SassPtxas &&
                     has .qwen38SassPtxas && has .qwen4SassPtxas
      | .inkling2 => has .inkling2SassPtxas
      | .qwen38   => has .qwen38SassPtxas
      | .qwen4    => has .qwen4SassPtxas
  | .runtimeZeroUlpMemcheck =>
      match dom with
      | .common   => has .cargoWorkspaceTest && has .commonSassAndParity &&
                     has .inkling2ZeroUlpMemcheck && has .qwen38ZeroUlpMemcheck &&
                     has .qwen4ZeroUlpMemcheck
      | .inkling2 => has .cargoWorkspaceTest && has .inkling2ZeroUlpMemcheck
      | .qwen38   => has .cargoWorkspaceTest && has .qwen38ZeroUlpMemcheck
      | .qwen4    => has .cargoWorkspaceTest && has .qwen4ZeroUlpMemcheck

/-- Theorem 3 (`refinement_boundary_covered`, `Issue #499`):
    For EVERY component `c : Component` and EVERY refinement boundary `b : RefinementBoundary`,
    the selected test plan `selectTests [c]` covers `b` for `domain c` with zero gaps. -/
theorem refinement_boundary_covered (c : Component) (b : RefinementBoundary) :
    boundaryCoveredForDomain b (domain c) (selectTests [c]) = true := by
  cases c <;> cases b <;> decide

-- ============================================================================
-- SSOT Repository Path Classification Rules (Emitted to Rust via `Emit.lean`)
-- ============================================================================

/-- Match kind for mapping repository relative paths to their owning `Component`. -/
inductive PathMatchKind where
  | exact
  | prefixMatch
  deriving Repr, DecidableEq, BEq

structure PathRule where
  kind : PathMatchKind
  pattern : String
  component : Component
  deriving Repr, DecidableEq

/-- Ordered first-match-wins SSOT path table covering 100% of `spec/`, `kernels/`, and `crates/`. -/
def repoPathRules : List PathRule :=
  [ -- Top-level workspace & dispatch aggregators (`topDispatch`)
    { kind := .exact,       pattern := "Cargo.toml", component := .topDispatch }
  , { kind := .exact,       pattern := "crates/leansonic-core/Cargo.toml", component := .topDispatch }
  , { kind := .prefixMatch, pattern := "crates/leansonic-cli/", component := .topDispatch }
  , { kind := .exact,       pattern := "crates/leansonic-core/src/lib.rs", component := .topDispatch }
  , { kind := .exact,       pattern := "crates/leansonic-core/src/non_interference.rs", component := .topDispatch }
  , { kind := .exact,       pattern := "crates/leansonic-core/src/cert_head_e2e_tests.rs", component := .topDispatch }
  , { kind := .exact,       pattern := "crates/leansonic-core/src/generated_non_interference.rs", component := .topDispatch }
  , { kind := .exact,       pattern := "crates/leansonic-core/tests/qwen38_z24_roundtrip.rs", component := .qwen38Engine }
  , { kind := .prefixMatch, pattern := "crates/leansonic-core/tests/", component := .topDispatch }
  , { kind := .exact,       pattern := "spec/LeanSonic.lean", component := .topDispatch }
  , { kind := .exact,       pattern := "spec/LeanSonic/Emit.lean", component := .topDispatch }
  , { kind := .exact,       pattern := "spec/LeanSonic/Proofs/ChangeImpactAndNonInterference.lean", component := .topDispatch }

    -- Model-specific Lean 4 specifications (`inkling2Spec`, `qwen38Spec`, `qwen4Spec`)
  , { kind := .prefixMatch, pattern := "spec/LeanSonic/Proofs/Ink2", component := .inkling2Spec }
  , { kind := .exact,       pattern := "spec/LeanSonic/Proofs/MemT.lean", component := .inkling2Spec }
  , { kind := .prefixMatch, pattern := "spec/LeanSonic/Proofs/Qwen38", component := .qwen38Spec }
  , { kind := .exact,       pattern := "spec/LeanSonic/Proofs/EngramPrefetch.lean", component := .qwen38Spec }
  , { kind := .prefixMatch, pattern := "spec/LeanSonic/Proofs/Qwen4", component := .qwen4Spec }

    -- Shared Lean 4 specifications (`commonSpec`, `commonFlist`)
  , { kind := .exact,       pattern := "spec/LeanSonic/Proofs/FlistQuant.lean", component := .commonFlist }
  , { kind := .prefixMatch, pattern := "spec/", component := .commonSpec }

    -- CUDA kernels & headers (`commonFlist`, `inkling2Kernels`, `qwen38Kernels`, `qwen4Kernels`, `commonHeaders`)
  , { kind := .exact,       pattern := "kernels/flist_quant_sm120.cu", component := .commonFlist }
  , { kind := .exact,       pattern := "kernels/inkling2_flist_sm120.cu", component := .commonFlist }
  , { kind := .prefixMatch, pattern := "kernels/include/ink2/", component := .inkling2Kernels }
  , { kind := .prefixMatch, pattern := "kernels/inkling2_", component := .inkling2Kernels }
  , { kind := .prefixMatch, pattern := "kernels/tests/inkling_", component := .inkling2Kernels }
  , { kind := .prefixMatch, pattern := "kernels/qwen38_", component := .qwen38Kernels }
  , { kind := .prefixMatch, pattern := "kernels/qwen4_", component := .qwen4Kernels }
  , { kind := .prefixMatch, pattern := "kernels/", component := .commonHeaders }

    -- Rust crate components (`commonFlist`, `commonServing`, `inkling2Engine`, `qwen38Engine`, `qwen4Engine`, `commonCore`)
  , { kind := .exact,       pattern := "crates/leansonic-core/src/flist_quant.rs", component := .commonFlist }
  , { kind := .exact,       pattern := "crates/leansonic-core/src/flist_quant_gpu.rs", component := .commonFlist }
  , { kind := .exact,       pattern := "crates/leansonic-core/src/inkling2_flist.rs", component := .commonFlist }
  , { kind := .prefixMatch, pattern := "crates/leansonic-core/src/serving/", component := .commonServing }
  , { kind := .prefixMatch, pattern := "crates/leansonic-core/src/inkling", component := .inkling2Engine }
  , { kind := .prefixMatch, pattern := "crates/leansonic-core/examples/inkling_", component := .inkling2Engine }
  , { kind := .prefixMatch, pattern := "crates/leansonic-core/src/qwen38_", component := .qwen38Engine }
  , { kind := .prefixMatch, pattern := "crates/leansonic-core/examples/qwen38_", component := .qwen38Engine }
  , { kind := .prefixMatch, pattern := "crates/leansonic-core/src/qwen4_", component := .qwen4Engine }
  , { kind := .prefixMatch, pattern := "crates/leansonic-core/", component := .commonCore }
  , { kind := .prefixMatch, pattern := "crates/leansonic-tuner/", component := .commonCore }
  ]

end LeanSonic
