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
  , { kind := .exact,       pattern := "spec/LeanSonic/AllProofs.lean", component := .topDispatch }
  , { kind := .exact,       pattern := "spec/LeanSonic/Emit.lean", component := .topDispatch }
  , { kind := .exact,       pattern := "spec/LeanSonic/Generated/EmitKernel.lean", component := .topDispatch }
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
  , { kind := .prefixMatch, pattern := "kernels/include/qwen4/", component := .qwen4Kernels }
  , { kind := .prefixMatch, pattern := "kernels/inkling2_", component := .inkling2Kernels }
  , { kind := .prefixMatch, pattern := "kernels/tests/inkling_", component := .inkling2Kernels }
  , { kind := .prefixMatch, pattern := "kernels/qwen38_", component := .qwen38Kernels }
  , { kind := .prefixMatch, pattern := "kernels/qwen4_", component := .qwen4Kernels }
  , { kind := .prefixMatch, pattern := "kernels/", component := .commonHeaders }

    -- Rust crate components (`commonFlist`, `commonServing`, `inkling2Engine`, `qwen38Engine`, `qwen4Engine`, `commonCore`)
  , { kind := .exact,       pattern := "crates/leansonic-core/src/flist_codec.rs", component := .commonFlist }
  , { kind := .exact,       pattern := "crates/leansonic-core/src/flist_quant.rs", component := .commonFlist }
  , { kind := .exact,       pattern := "crates/leansonic-core/src/flist_quant_gpu.rs", component := .commonFlist }
  , { kind := .exact,       pattern := "crates/leansonic-core/src/inkling2_flist.rs", component := .commonFlist }
  , { kind := .prefixMatch, pattern := "crates/leansonic-core/src/serving/", component := .commonServing }
  , { kind := .prefixMatch, pattern := "crates/leansonic-core/src/inkling", component := .inkling2Engine }
  , { kind := .prefixMatch, pattern := "crates/leansonic-core/examples/inkling_", component := .inkling2Engine }
  , { kind := .prefixMatch, pattern := "crates/leansonic-core/src/qwen38_", component := .qwen38Engine }
  , { kind := .prefixMatch, pattern := "crates/leansonic-core/examples/qwen38_", component := .qwen38Engine }
  , { kind := .prefixMatch, pattern := "crates/leansonic-core/src/qwen4_gpu/", component := .qwen4Engine }
  , { kind := .prefixMatch, pattern := "crates/leansonic-core/src/qwen4_", component := .qwen4Engine }
  , { kind := .prefixMatch, pattern := "crates/leansonic-core/", component := .commonCore }
  , { kind := .prefixMatch, pattern := "crates/leansonic-fitq2/", component := .commonCore }
  , { kind := .prefixMatch, pattern := "crates/leansonic-tuner/", component := .commonCore }
  , { kind := .prefixMatch, pattern := "crates/leansonic-lean-ffi/", component := .commonCore }
  ]

-- ============================================================================
-- 4. SSOT Kernel Reverse-Lookup Catalog (`Issue #505` Pillar 2)
-- ============================================================================

/-- Verified reference to a concrete Lean 4 `theorem` (`ConstantInfo.thmInfo`) in `spec/`.
    `LeanSonic.lean` resolves every `declName` in the Lean 4 kernel environment at `lake build`
    time and rejects missing names, non-theorem declarations, or file/module mismatches (#538). -/
structure KernelTheoremRef where
  file     : String
  declName : String
  deriving Repr, DecidableEq

/-- Canonical display string emitted into `generated_non_interference.rs` and architecture docs. -/
def KernelTheoremRef.format (r : KernelTheoremRef) : String :=
  r.file ++ " (" ++ r.declName ++ ")"

/-- SSOT mapping from CUDA kernel prefix family to its `Component`, execution stage,
    CUDA header/TU, Rust callers (Resident & Spilled), Lean 4 theorems, and minimal
    regression test + benchmark commands. Emitted by `Emit.lean` into both
    `generated_non_interference.rs` and `docs/ARCHITECTURE_AND_KERNEL_MAP.md`. -/
structure KernelFamilySpec where
  prefixPattern   : String
  component       : Component
  stage           : String
  cudaUnit        : String
  rustCallers     : String
  leanTheorems    : List KernelTheoremRef
  minTestCmd      : String
  minBenchCmd     : String
  deriving Repr, DecidableEq

/-- Ordered first-match-wins SSOT catalog covering 100% of `extern "C" __global__` kernels in `kernels/`. -/
def kernelFamilyCatalog : List KernelFamilySpec :=
  [ -- Qwen4-35B-A3B Kernel Families (`qwen4Kernels`)
    { prefixPattern := "q4_pf_gdn_"
    , component     := .qwen4Kernels
    , stage         := "Qwen4::Prefill::GDN (Chunkwise-64 WY & 2D Conv)"
    , cudaUnit      := "kernels/include/qwen4/02_prefill_dense_gdn_qsa.cuh"
    , rustCallers   := "crates/leansonic-core/src/qwen4_gpu/gdn_qsa.rs (prefill_attn_layer_chunk: Resident & Spilled)"
    , leanTheorems  :=
        [ { file := "spec/LeanSonic/Proofs/Qwen38GdnWy.lean", declName := "LeanSonic.Proofs.Qwen38GdnWy.q38_gdn_wy_folded_a_tri_disjoint" }
        , { file := "spec/LeanSonic/Proofs/CrossSkuPortability.lean", declName := "LeanSonic.Proofs.CrossSkuPortability.arch_dispatch_covers_sm120a_and_sm121a" } ]
    , minTestCmd    := "cargo test -p leansonic-core qwen4_gpu"
    , minBenchCmd   := "./target/release/leansonic bench --weights <QWEN4_DIR> --tokens synth:4096 --gen 1 --spec 0" }
  , { prefixPattern := "q4_pf_qsa_"
    , component     := .qwen4Kernels
    , stage         := "Qwen4::Prefill::QSA (FlashAttention & Top-512 Radix Sparse Indexer)"
    , cudaUnit      := "kernels/include/qwen4/02_prefill_dense_gdn_qsa.cuh + 04_mtp_nvfp4_and_qsa_index.cuh"
    , rustCallers   := "crates/leansonic-core/src/qwen4_gpu/gdn_qsa.rs (prefill_attn_layer_chunk: Resident & Spilled)"
    , leanTheorems  :=
        [ { file := "spec/LeanSonic/Proofs/Qwen4Dflash2Qsa.lean", declName := "LeanSonic.Proofs.Qwen4Dflash2Qsa.q4_qsa_top512_sm120_smem_guard" }
        , { file := "spec/LeanSonic/Proofs/Qwen4Dflash2Qsa.lean", declName := "LeanSonic.Proofs.Qwen4Dflash2Qsa.q4_v2120_prefill28k_kernels_sm120_valid" } ]
    , minTestCmd    := "cargo test -p leansonic-core q4_qsa_select_top512_radix"
    , minBenchCmd   := "./target/release/leansonic bench --weights <QWEN4_DIR> --tokens synth:16384 --gen 1 --spec 0" }
  , { prefixPattern := "q4_pf_moe_"
    , component     := .qwen4Kernels
    , stage         := "Qwen4::Prefill::MoE (2-Term mxf4nvf4.block_scale & Grouped NVFP4 / FP8 / FLIST / BF16)"
    , cudaUnit      := "kernels/include/qwen4/03_prefill_moe_and_multiseq.cuh + 04_mtp_nvfp4_and_qsa_index.cuh"
    , rustCallers   := "crates/leansonic-core/src/qwen4_gpu/prefill.rs (forward_prefill) + spilled.rs (TierBuf::Vram & HostPinned)"
    , leanTheorems  :=
        [ { file := "spec/LeanSonic/Proofs/Qwen4Dflash2Qsa.lean", declName := "LeanSonic.Proofs.Qwen4Dflash2Qsa.q4_v290_step5_kernels_sm120_valid" }
        , { file := "spec/LeanSonic/Proofs/Qwen4Dflash2Qsa.lean", declName := "LeanSonic.Proofs.Qwen4Dflash2Qsa.q4_mxf4_scratch_fits_in_dead_qkv" }
        , { file := "spec/LeanSonic/Proofs/VramAdmission/CoreAndLedger.lean", declName := "LeanSonic.Proofs.VramAdmission.admitted_plan_never_oom" } ]
    , minTestCmd    := "cargo test -p leansonic-core qwen4_gpu"
    , minBenchCmd   := "./target/release/leansonic bench --weights <QWEN4_DIR> --tokens synth:16384 --gen 1 --spec 0" }
  , { prefixPattern := "q4_pf_quant_nvfp4_"
    , component     := .qwen4Kernels
    , stage         := "Qwen4::Prefill::MoE_Quant (1-Pass 2-Term NVFP4 Activation Quantizer)"
    , cudaUnit      := "kernels/include/qwen4/04_mtp_nvfp4_and_qsa_index.cuh"
    , rustCallers   := "crates/leansonic-core/src/qwen4_gpu/prefill.rs (forward_prefill: x_codes & mid_codes)"
    , leanTheorems  :=
        [ { file := "spec/LeanSonic/Proofs/Qwen4Dflash2Qsa.lean", declName := "LeanSonic.Proofs.Qwen4Dflash2Qsa.q4_v290_step5_kernels_sm120_valid" }
        , { file := "spec/LeanSonic/Proofs/Qwen4Dflash2Qsa.lean", declName := "LeanSonic.Proofs.Qwen4Dflash2Qsa.q4_mxf4_scratch_fits_in_dead_qkv" } ]
    , minTestCmd    := "cargo test -p leansonic-core --test ptx_arch_guards"
    , minBenchCmd   := "./target/release/leansonic bench --weights <QWEN4_DIR> --tokens synth:16384 --gen 1 --spec 0" }
  , { prefixPattern := "q4_pf_bq_"
    , component     := .qwen4Kernels
    , stage         := "Qwen4::Prefill::Dense_BlockQuant_TC (Planar Block-128 Q8/Q6/Q4/FP8 Tensor Core GEMM)"
    , cudaUnit      := "kernels/include/qwen4/06_dense_hc_quant.cuh"
    , rustCallers   := "crates/leansonic-core/src/qwen4_gpu/prefill.rs (pf_gemm_bq) + dense_quant.rs"
    , leanTheorems  :=
        [ { file := "spec/LeanSonic/Proofs/Qwen4Dflash2Qsa.lean", declName := "LeanSonic.Proofs.Qwen4Dflash2Qsa.q4_v280_quant_kernels_sm120_valid" }
        , { file := "spec/LeanSonic/Proofs/Qwen4Dflash2Qsa.lean", declName := "LeanSonic.Proofs.Qwen4Dflash2Qsa.q4_block128_i8_dot_no_overflow" } ]
    , minTestCmd    := "cargo test -p leansonic-core q4_bq_kernels_0ulp_solo_verify_and_prefill_tc"
    , minBenchCmd   := "./target/release/leansonic bench --weights <QWEN4_DIR> --tokens synth:16384 --gen 1 --spec 0" }
  , { prefixPattern := "q4_pf_fp8_"
    , component     := .qwen4Kernels
    , stage         := "Qwen4::Prefill::Dense_BlockQuant_TC (Fused Block-128 FP8 Activation Quantizer)"
    , cudaUnit      := "kernels/include/qwen4/06_dense_hc_quant.cuh"
    , rustCallers   := "crates/leansonic-core/src/qwen4_gpu/prefill.rs (pf_gemm_bq) + dense_quant.rs"
    , leanTheorems  :=
        [ { file := "spec/LeanSonic/Proofs/Qwen4Dflash2Qsa.lean", declName := "LeanSonic.Proofs.Qwen4Dflash2Qsa.q4_v280_quant_kernels_sm120_valid" } ]
    , minTestCmd    := "cargo test -p leansonic-core q4_bq_kernels_0ulp_solo_verify_and_prefill_tc"
    , minBenchCmd   := "./target/release/leansonic bench --weights <QWEN4_DIR> --tokens synth:16384 --gen 1 --spec 0" }
  , { prefixPattern := "q4_pf_hc_"
    , component     := .qwen4Kernels
    , stage         := "Qwen4::Prefill::HC (4-Stream Hyper-Connection Fused Norm & BF16/BlockQuant TC Up-Mix)"
    , cudaUnit      := "kernels/include/qwen4/02_prefill_dense_gdn_qsa.cuh + 06_dense_hc_quant.cuh"
    , rustCallers   := "crates/leansonic-core/src/qwen4_gpu/prefill.rs (run_pf_hc) + dense_quant.rs"
    , leanTheorems  :=
        [ { file := "spec/LeanSonic/Proofs/Qwen4Dflash2Qsa.lean", declName := "LeanSonic.Proofs.Qwen4Dflash2Qsa.q4_v280_quant_kernels_sm120_valid" }
        , { file := "spec/LeanSonic/Proofs/RooflineLaws.lean", declName := "LeanSonic.Proofs.RooflineLaws.prefill_practical_ceiling_le_half_peak" } ]
    , minTestCmd    := "cargo test -p leansonic-core q4_pf_embed_hc4_65537_rows_0ulp_parity"
    , minBenchCmd   := "./target/release/leansonic bench --weights <QWEN4_DIR> --tokens synth:16384 --gen 1 --spec 0" }
  , { prefixPattern := "q4_pf_ple_"
    , component     := .qwen4Kernels
    , stage         := "Qwen4::Prefill::Engram_PLE (Layer-1 128-Shard 3-Gram Injection)"
    , cudaUnit      := "kernels/include/qwen4/02_prefill_dense_gdn_qsa.cuh"
    , rustCallers   := "crates/leansonic-core/src/qwen4_gpu/prefill.rs (forward_prefill: Host RAM mmap -> Pinned HtoD)"
    , leanTheorems  :=
        [ { file := "spec/LeanSonic/Proofs/EngramPrefetch.lean", declName := "LeanSonic.Proofs.engram_double_buffer_exclusive" } ]
    , minTestCmd    := "cargo test -p leansonic-core qwen4_gpu"
    , minBenchCmd   := "./target/release/leansonic bench --weights <QWEN4_DIR> --tokens synth:4096 --gen 1 --spec 0" }
  , { prefixPattern := "q4_pf_"
    , component     := .qwen4Kernels
    , stage         := "Qwen4::Prefill::Dense_TC (BF16 / Q8 Tensor Core GEMM & Embed)"
    , cudaUnit      := "kernels/include/qwen4/02_prefill_dense_gdn_qsa.cuh"
    , rustCallers   := "crates/leansonic-core/src/qwen4_gpu/prefill.rs (pf_gemm_bf16_ext, pf_gemm_dense, launch_pf_embed_hc4_rows)"
    , leanTheorems  :=
        [ { file := "spec/LeanSonic/Proofs/ServingAndPrompt/SchedulerAndSse.lean", declName := "LeanSonic.Proofs.cuda_grid_yz_chunk_valid" }
        , { file := "spec/LeanSonic/Proofs/RooflineLaws.lean", declName := "LeanSonic.Proofs.RooflineLaws.prefill_flops_per_tok_mono_pos" } ]
    , minTestCmd    := "cargo test -p leansonic-core q4_pf_embed_hc4_65537_rows_0ulp_parity"
    , minBenchCmd   := "./target/release/leansonic bench --weights <QWEN4_DIR> --tokens synth:16384 --gen 1 --spec 0" }
  , { prefixPattern := "q4_vf_"
    , component     := .qwen4Kernels
    , stage         := "Qwen4::SpecVerify (B<=16 Active-Expert-Grouped NVFP4 / FP8 / FLIST & 2-Branch Tree Verify)"
    , cudaUnit      := "kernels/include/qwen4/01_helpers_and_decode.cuh + 04_mtp_nvfp4_and_qsa_index.cuh + 05_spec_verify_and_mask.cuh"
    , rustCallers   := "crates/leansonic-core/src/qwen4_mtp.rs (verify_spec_tokens, verify_spec_tree_tokens: Resident & Spilled)"
    , leanTheorems  :=
        [ { file := "spec/LeanSonic/Proofs/SpecVerify/CoreAndTree.lean", declName := "LeanSonic.Proofs.spec_any_drafter_eq_solo_greedy" }
        , { file := "spec/LeanSonic/Proofs/SpecVerify/CoreAndTree.lean", declName := "LeanSonic.Proofs.mtp_dflash2_tree_eq_solo_greedy" }
        , { file := "spec/LeanSonic/Proofs/Qwen4Dflash2Qsa.lean", declName := "LeanSonic.Proofs.Qwen4Dflash2Qsa.q4_v2120_tree_verify_kernels_sm120_valid" } ]
    , minTestCmd    := "./target/release/leansonic canary --weights <QWEN4_DIR> --short-only"
    , minBenchCmd   := "./target/release/leansonic bench --weights <QWEN4_DIR> --drafter <QWEN4_DF2_DIR> --tokens synth:16384 --gen 512 --spec 7" }
  , { prefixPattern := "q4_gdn_"
    , component     := .qwen4Kernels
    , stage         := "Qwen4::Decode::GDN (Recurrent DeltaNet Step & 8-Col Verify)"
    , cudaUnit      := "kernels/include/qwen4/01_helpers_and_decode.cuh + 03_prefill_moe_and_multiseq.cuh"
    , rustCallers   := "crates/leansonic-core/src/qwen4_gpu/gdn_qsa.rs (step_attn_layer_decode) + multiseq.rs + qwen4_mtp.rs"
    , leanTheorems  :=
        [ { file := "spec/LeanSonic/Proofs/SpecVerify/CoreAndTree.lean", declName := "LeanSonic.Proofs.spec_rollback_restores_committed_pos" } ]
    , minTestCmd    := "cargo test -p leansonic-core qwen4_gpu"
    , minBenchCmd   := "./target/release/leansonic bench --weights <QWEN4_DIR> --tokens synth:1024 --gen 256 --spec 0" }
  , { prefixPattern := "q4_qsa_"
    , component     := .qwen4Kernels
    , stage         := "Qwen4::Decode::QSA (Split-KV Flash-Decoding & Top-512 Radix Indexer)"
    , cudaUnit      := "kernels/include/qwen4/01_helpers_and_decode.cuh + 04_mtp_nvfp4_and_qsa_index.cuh"
    , rustCallers   := "crates/leansonic-core/src/qwen4_gpu/gdn_qsa.rs (step_attn_layer_decode) + multiseq.rs + qwen4_mtp.rs"
    , leanTheorems  :=
        [ { file := "spec/LeanSonic/Proofs/Qwen4Dflash2Qsa.lean", declName := "LeanSonic.Proofs.Qwen4Dflash2Qsa.q4_qsa_top512_sm120_smem_guard" }
        , { file := "spec/LeanSonic/Proofs/Qwen4Dflash2Qsa.lean", declName := "LeanSonic.Proofs.Qwen4Dflash2Qsa.q4_qsa_2q_sparse_union_bounds" } ]
    , minTestCmd    := "cargo test -p leansonic-core q4_qsa_select_top512_radix_cuda_graph_0ulp_ties"
    , minBenchCmd   := "./target/release/leansonic bench --weights <QWEN4_DIR> --tokens synth:16384 --gen 256 --spec 0" }
  , { prefixPattern := "q4_moe_"
    , component     := .qwen4Kernels
    , stage         := "Qwen4::Decode::MoE (Top-8 NVFP4 / FP8 / FLIST / BF16 Resident & Spilled)"
    , cudaUnit      := "kernels/include/qwen4/01_helpers_and_decode.cuh + 04_mtp_nvfp4_and_qsa_index.cuh"
    , rustCallers   := "crates/leansonic-core/src/qwen4_gpu/decode.rs (record_forward_token) + multiseq.rs + spilled.rs (TierBuf)"
    , leanTheorems  :=
        [ { file := "spec/LeanSonic/Proofs/VramAdmission/CoreAndLedger.lean", declName := "LeanSonic.Proofs.VramAdmission.admitted_plan_never_oom" }
        , { file := "spec/LeanSonic/Proofs/SpilledAndEngram.lean", declName := "LeanSonic.Proofs.resident_eq_spilled_moe_0ulp" } ]
    , minTestCmd    := "cargo test -p leansonic-core verify_16gb_q8_dense_zero_spill"
    , minBenchCmd   := "./target/release/leansonic bench --weights <QWEN4_DIR> --tokens synth:1024 --gen 256 --spec 0" }
  , { prefixPattern := "q4_hc_"
    , component     := .qwen4Kernels
    , stage         := "Qwen4::Decode::HC (4-Stream Hyper-Connection RMSNorm & Residual Mix)"
    , cudaUnit      := "kernels/include/qwen4/01_helpers_and_decode.cuh"
    , rustCallers   := "crates/leansonic-core/src/qwen4_gpu/mod.rs (run_hc_norm, run_hc_mix) + decode.rs + multiseq.rs"
    , leanTheorems  :=
        [ { file := "spec/LeanSonic/Proofs/Qwen4Dflash2Qsa.lean", declName := "LeanSonic.Proofs.Qwen4Dflash2Qsa.q4_dense_hc_shapes_128_aligned" } ]
    , minTestCmd    := "cargo test -p leansonic-core qwen4_gpu"
    , minBenchCmd   := "./target/release/leansonic bench --weights <QWEN4_DIR> --tokens synth:512 --gen 128 --spec 0" }
  , { prefixPattern := "q4_ple_"
    , component     := .qwen4Kernels
    , stage         := "Qwen4::Decode::Engram_PLE (Layer-1 3-Gram Gate & ShortConv)"
    , cudaUnit      := "kernels/include/qwen4/01_helpers_and_decode.cuh"
    , rustCallers   := "crates/leansonic-core/src/qwen4_gpu/decode.rs (record_forward_token) + mod.rs (upload_ple_embedding)"
    , leanTheorems  :=
        [ { file := "spec/LeanSonic/Proofs/SpilledAndEngram.lean", declName := "LeanSonic.Proofs.scanTrigrams_append_exact" } ]
    , minTestCmd    := "cargo test -p leansonic-core qwen4_gpu"
    , minBenchCmd   := "./target/release/leansonic bench --weights <QWEN4_DIR> --tokens synth:512 --gen 128 --spec 0" }
  , { prefixPattern := "q4_df2_"
    , component     := .qwen4Kernels
    , stage         := "Qwen4::Spec::DFlash2 (8-Token Block-Diffusion Drafter)"
    , cudaUnit      := "kernels/qwen4_dflash2_sm120.cu"
    , rustCallers   := "crates/leansonic-core/src/qwen4_dflash2.rs + qwen4_mtp.rs (draft_dflash2)"
    , leanTheorems  :=
        [ { file := "spec/LeanSonic/Proofs/Qwen4Dflash2Qsa.lean", declName := "LeanSonic.Proofs.Qwen4Dflash2Qsa.q4_df2_splitk_and_vocab_exact" }
        , { file := "spec/LeanSonic/Proofs/RooflineLaws.lean", declName := "LeanSonic.Proofs.RooflineLaws.spec_throughput_improves_iff" } ]
    , minTestCmd    := "cargo test -p leansonic-core adaptive_prose_gate"
    , minBenchCmd   := "./target/release/leansonic bench --weights <QWEN4_DIR> --drafter <QWEN4_DF2_DIR> --tokens synth:4096 --gen 512 --spec 7" }
  , { prefixPattern := "q4_mtp_"
    , component     := .qwen4Kernels
    , stage         := "Qwen4::Spec::MTP (Built-in 1-Layer FP8/BF16 MTP Drafter)"
    , cudaUnit      := "kernels/include/qwen4/04_mtp_nvfp4_and_qsa_index.cuh"
    , rustCallers   := "crates/leansonic-core/src/qwen4_mtp.rs (draft_mtp, extend_mtp_kv)"
    , leanTheorems  :=
        [ { file := "spec/LeanSonic/Proofs/SpecVerify/CoreAndTree.lean", declName := "LeanSonic.Proofs.spec_any_drafter_eq_solo_greedy" }
        , { file := "spec/LeanSonic/Proofs/Qwen4Dflash2Qsa.lean", declName := "LeanSonic.Proofs.Qwen4Dflash2Qsa.q4_mtp_teacher_forced_commit_invariant" } ]
    , minTestCmd    := "cargo test -p leansonic-core qwen4_gpu"
    , minBenchCmd   := "./target/release/leansonic bench --weights <QWEN4_DIR> --tokens synth:4096 --gen 512 --spec 4" }
  , { prefixPattern := "q4_mask_"
    , component     := .qwen4Kernels
    , stage         := "GlueStage::LogitMask (Qwen4 GPU Vocabulary AllowBitset)"
    , cudaUnit      := "kernels/include/qwen4/05_spec_verify_and_mask.cuh"
    , rustCallers   := "crates/leansonic-core/src/qwen4_gpu/mod.rs (mask_think_open_if_forbidden, set_allow_bitset)"
    , leanTheorems  :=
        [ { file := "spec/LeanSonic/Proofs/GrammarBitset/CoreAndBitset.lean", declName := "LeanSonic.Proofs.GrammarBitset.masked_argmax_sound" }
        , { file := "spec/LeanSonic/Proofs/FeatureZeroUlpContract.lean", declName := "LeanSonic.Proofs.FeatureZeroUlpContract.disabled_semantic_feature_is_identity" } ]
    , minTestCmd    := "cargo test -p leansonic-core q4_mask_logits_allow_bitset_c4_0ulp_parity"
    , minBenchCmd   := "./target/release/leansonic bench --weights <QWEN4_DIR> --tokens synth:512 --gen 64 --spec 0" }
  , { prefixPattern := "q4_bq_"
    , component     := .qwen4Kernels
    , stage         := "Qwen4::Decode & SpecVerify::Dense_BlockQuant_GEMV (Planar Block-128 Q8/Q6/Q4/FP8 B=1..16 & Fused Pair/Multi4)"
    , cudaUnit      := "kernels/include/qwen4/06_dense_hc_quant.cuh"
    , rustCallers   := "crates/leansonic-core/src/qwen4_gpu/{mod.rs, decode.rs, gdn_qsa.rs, dense_quant.rs} + qwen4_mtp.rs"
    , leanTheorems  :=
        [ { file := "spec/LeanSonic/Proofs/Qwen4Dflash2Qsa.lean", declName := "LeanSonic.Proofs.Qwen4Dflash2Qsa.q4_v280_quant_kernels_sm120_valid" }
        , { file := "spec/LeanSonic/Proofs/Qwen4Dflash2Qsa.lean", declName := "LeanSonic.Proofs.Qwen4Dflash2Qsa.q4_v290_step5_kernels_sm120_valid" }
        , { file := "spec/LeanSonic/Proofs/Qwen4Dflash2Qsa.lean", declName := "LeanSonic.Proofs.Qwen4Dflash2Qsa.q4_planar_q4_pack_unpack_exact" }
        , { file := "spec/LeanSonic/Proofs/Qwen4Dflash2Qsa.lean", declName := "LeanSonic.Proofs.Qwen4Dflash2Qsa.q4_planar_q6_pack_unpack_exact" } ]
    , minTestCmd    := "cargo test -p leansonic-core q4_bq_kernels_0ulp_solo_verify_and_prefill_tc"
    , minBenchCmd   := "./target/release/leansonic bench --weights <QWEN4_DIR> --tokens synth:16384 --gen 2048 --spec 0" }
  , { prefixPattern := "q4_cert_head_"
    , component     := .qwen4Kernels
    , stage         := "Qwen4::Decode & SpecVerify::CertifiedHead (NVFP4 mxf4nvf4 Proxy Dual-Bound 0-ULP Exact Argmax)"
    , cudaUnit      := "kernels/include/qwen4/05_spec_verify_and_mask.cuh"
    , rustCallers   := "crates/leansonic-core/src/qwen4_gpu/cert_head.rs + decode.rs + qwen4_mtp.rs"
    , leanTheorems  :=
        [ { file := "spec/LeanSonic/Proofs/Qwen4Dflash2Qsa.lean", declName := "LeanSonic.Proofs.Qwen4Dflash2Qsa.q4_v260_kernels_sm120_valid" } ]
    , minTestCmd    := "cargo test -p leansonic-core q4_cert_head_exact_0ulp_forbid_and_sanitizer -- --ignored"
    , minBenchCmd   := "./target/release/leansonic bench --weights <QWEN4_DIR> --tokens synth:16384 --gen 2048 --spec 0" }
  , { prefixPattern := "q4_loop_"
    , component     := .qwen4Kernels
    , stage         := "GlueStage::LoopSchedule (Looped-Qwen4 T=2/3 HCWorkspaceEntry & HCCrossPassMixers)"
    , cudaUnit      := "kernels/include/qwen4/07_loop_adapter.cuh"
    , rustCallers   := "crates/leansonic-core/src/qwen4_loop.rs + qwen4_gpu/{prefill.rs, decode.rs}"
    , leanTheorems  :=
        [ { file := "spec/LeanSonic/Proofs/Qwen4LoopedAdapter.lean", declName := "LeanSonic.Proofs.Qwen4LoopedAdapter.q4_t3_state_slot_injective" }
        , { file := "spec/LeanSonic/Proofs/Qwen4LoopedAdapter.lean", declName := "LeanSonic.Proofs.Qwen4LoopedAdapter.q4_t1_bypass_identity" }
        , { file := "spec/LeanSonic/Proofs/Qwen4LoopedAdapter.lean", declName := "LeanSonic.Proofs.Qwen4LoopedAdapter.q4_loop_t3_vram_admission_three_backends" } ]
    , minTestCmd    := "cargo test -p leansonic-core qwen4_loop"
    , minBenchCmd   := "./target/release/leansonic bench --weights <QWEN4_DIR> --loop <LOOP_DIR> --loops 3 --tokens synth:1024 --gen 128 --spec 0" }
  , { prefixPattern := "q4_"
    , component     := .qwen4Kernels
    , stage         := "Qwen4::Decode & SpecVerify::Dense_GEMV (BF16 / Q8 B=1, C=4, B<=16 & Shared SwiGLU)"
    , cudaUnit      := "kernels/include/qwen4/01_helpers_and_decode.cuh + 03_prefill_moe_and_multiseq.cuh + 05_spec_verify_and_mask.cuh"
    , rustCallers   := "crates/leansonic-core/src/qwen4_gpu/{mod.rs, decode.rs, multiseq.rs} + qwen4_mtp.rs"
    , leanTheorems  :=
        [ { file := "spec/LeanSonic/Proofs/CrossSkuPortability.lean", declName := "LeanSonic.Proofs.CrossSkuPortability.arch_dispatch_covers_sm120a_and_sm121a" }
        , { file := "spec/LeanSonic/Proofs/RooflineLaws.lean", declName := "LeanSonic.Proofs.RooflineLaws.spec_throughput_improves_iff" } ]
    , minTestCmd    := "cargo test -p leansonic-core qwen4_gpu"
    , minBenchCmd   := "./target/release/leansonic bench --weights <QWEN4_DIR> --tokens synth:16384 --gen 2048 --spec 0" }

    -- Qwen3.8-Flash-Next Kernel Families (`qwen38Kernels`)
  , { prefixPattern := "q38_gdn_"
    , component     := .qwen38Kernels
    , stage         := "Qwen38::Prefill & Decode::GDN (Chunk-64 WY Tensor Core & Recurrent DeltaNet)"
    , cudaUnit      := "kernels/qwen38_gdn_wy_sm120.cu + kernels/qwen38_sm120.cu"
    , rustCallers   := "crates/leansonic-core/src/qwen38_gpu/{decode.rs, prefill_impl.rs, moe_verify.rs}"
    , leanTheorems  :=
        [ { file := "spec/LeanSonic/Proofs/Qwen38GdnWy.lean", declName := "LeanSonic.Proofs.Qwen38GdnWy.q38_gdn_wy_resources_valid" }
        , { file := "spec/LeanSonic/Proofs/Qwen38GdnWy.lean", declName := "LeanSonic.Proofs.Qwen38GdnWy.q38_gdn_wy_folded_a_tri_disjoint" } ]
    , minTestCmd    := "cargo test -p leansonic-core qwen38_gdn_wy"
    , minBenchCmd   := "./target/release/leansonic bench --weights <QWEN38_DIR> --tokens synth:16384 --gen 256 --spec 0" }
  , { prefixPattern := "q38_qsa_"
    , component     := .qwen38Kernels
    , stage         := "Qwen38::Prefill & Decode::QSA (Top-512 Sparse GQA & BasinKV O(1) Working Set)"
    , cudaUnit      := "kernels/qwen38_qsa_sm120.cu + kernels/qwen38_sm120.cu"
    , rustCallers   := "crates/leansonic-core/src/qwen38_gpu/{decode.rs, prefill_impl.rs, moe_verify.rs}"
    , leanTheorems  :=
        [ { file := "spec/LeanSonic/Proofs/Qwen38QsaTc.lean", declName := "LeanSonic.Proofs.Qwen38QsaTc.q38_qsa_fast_resources_valid" }
        , { file := "spec/LeanSonic/Proofs/BasinKv.lean", declName := "LeanSonic.Proofs.BasinKv.active_gpu_tokens_bounded_o1" } ]
    , minTestCmd    := "cargo test -p leansonic-core basin_kv_looped_t2_qsa_slots_and_cert_head_verify_pos_contract"
    , minBenchCmd   := "./target/release/leansonic bench --weights <QWEN38_DIR> --tokens synth:16384 --gen 256 --spec auto" }
  , { prefixPattern := "q38_engram_"
    , component     := .qwen38Kernels
    , stage         := "Qwen38::Engram (128-Shard 27.6 GiB HostPinned / VRAM Async Gather)"
    , cudaUnit      := "kernels/qwen38_engram_sm120.cu"
    , rustCallers   := "crates/leansonic-core/src/qwen38_engram.rs + qwen38_gpu/{decode.rs, prefill_impl.rs}"
    , leanTheorems  :=
        [ { file := "spec/LeanSonic/Proofs/EngramPrefetch.lean", declName := "LeanSonic.Proofs.engram_double_buffer_exclusive" }
        , { file := "spec/LeanSonic/Proofs/SpilledAndEngram.lean", declName := "LeanSonic.Proofs.q38_engram_gather_gpu_valid" } ]
    , minTestCmd    := "cargo test -p leansonic-core direct_engram"
    , minBenchCmd   := "./target/release/leansonic bench --weights <QWEN38_DIR> --tokens synth:4096 --gen 128 --spec 0" }
  , { prefixPattern := "q38_prefill_"
    , component     := .qwen38Kernels
    , stage         := "Qwen38::Prefill::MXFP8_TC (Group-32 UE8M0 Hardware Block-Scaled Tensor Core)"
    , cudaUnit      := "kernels/qwen38_gdn_wy_sm120.cu + kernels/qwen38_prefill_sm120.cu"
    , rustCallers   := "crates/leansonic-core/src/qwen38_prefill.rs + qwen38_gpu/prefill_impl.rs"
    , leanTheorems  :=
        [ { file := "spec/LeanSonic/Proofs/Qwen38PrefillTc.lean", declName := "LeanSonic.Proofs.Qwen38PrefillTc.mxfp8_prefill_kernels_valid" } ]
    , minTestCmd    := "cargo test -p leansonic-core qwen38_gpu"
    , minBenchCmd   := "./target/release/leansonic bench --weights <QWEN38_DIR> --tokens synth:16384 --gen 1 --spec 0" }
  , { prefixPattern := "q38_dmtp_"
    , component     := .qwen38Kernels
    , stage         := "Qwen38::Spec::DMTP (5-Layer Block-Diffusion Drafter Conditioned on Native MTP)"
    , cudaUnit      := "kernels/qwen38_dmtp_sm120.cu"
    , rustCallers   := "crates/leansonic-core/src/qwen38_dmtp.rs + qwen38_gpu/prefill_impl.rs"
    , leanTheorems  :=
        [ { file := "spec/LeanSonic/Proofs/SpecVerify/SuffixAndShortlist.lean", declName := "LeanSonic.Proofs.q38_dmtp_ring_no_alias_845" }
        , { file := "spec/LeanSonic/Proofs/SpecVerify/SuffixAndShortlist.lean", declName := "LeanSonic.Proofs.q38_dmtp_verify_rollback_and_0ulp_845" }
        , { file := "spec/LeanSonic/Proofs/SpecVerify/SuffixAndShortlist.lean", declName := "LeanSonic.Proofs.q38_dmtp_kernels_valid_845" } ]
    , minTestCmd    := "cargo test -p leansonic-core qwen38_dmtp"
    , minBenchCmd   := "./target/release/leansonic bench --weights <QWEN38_DIR> --drafter <QWEN38_DMTP_DIR> --tokens synth:4096 --gen 256" }
  , { prefixPattern := "q38_mtp_"
    , component     := .qwen38Kernels
    , stage         := "Qwen38::Spec::MTP (1-Layer QSA+MoE MTP Drafter)"
    , cudaUnit      := "kernels/qwen38_mtp_sm120.cu"
    , rustCallers   := "crates/leansonic-core/src/qwen38_mtp.rs"
    , leanTheorems  :=
        [ { file := "spec/LeanSonic/Proofs/Qwen38Mtp.lean", declName := "LeanSonic.Proofs.qwen38_mtp_kernels_valid" }
        , { file := "spec/LeanSonic/Proofs/SpecVerify/CoreAndTree.lean", declName := "LeanSonic.Proofs.spec_any_drafter_eq_solo_greedy" } ]
    , minTestCmd    := "cargo test -p leansonic-core qwen38_gpu"
    , minBenchCmd   := "./target/release/leansonic bench --weights <QWEN38_DIR> --tokens synth:4096 --gen 512 --spec auto" }
  , { prefixPattern := "q38_loop_"
    , component     := .qwen38Kernels
    , stage         := "GlueStage::LoopSchedule (Qwen3.8 Looped T=2 Residual Adapter)"
    , cudaUnit      := "kernels/qwen38_loop_sm120.cu"
    , rustCallers   := "crates/leansonic-core/src/qwen38_loop_adapter.rs + qwen38_gpu/decode.rs"
    , leanTheorems  :=
        [ { file := "spec/LeanSonic/Proofs/Qwen38LoopedAdapter.lean", declName := "LeanSonic.Proofs.Qwen38LoopedAdapter.t2_state_slot_injective" } ]
    , minTestCmd    := "cargo test -p leansonic-core looped_adapter"
    , minBenchCmd   := "./target/release/leansonic bench --weights <QWEN38_DIR> --tokens synth:1024 --gen 128 --spec 0" }
  , { prefixPattern := "q38_"
    , component     := .qwen38Kernels
    , stage         := "Qwen38::Decode & SpecVerify (Z24 Q4 GEMV / B<=16 TC, HC, PLE & Resident/Spilled MoE)"
    , cudaUnit      := "kernels/qwen38_sm120.cu + kernels/qwen38_gdn_wy_sm120.cu"
    , rustCallers   := "crates/leansonic-core/src/qwen38_gpu/{decode.rs, moe_verify.rs, load.rs}"
    , leanTheorems  :=
        [ { file := "spec/LeanSonic/Proofs/Qwen38MixedExperts.lean", declName := "LeanSonic.Proofs.Qwen38MixedExperts.spilled_kernels_valid" }
        , { file := "spec/LeanSonic/Proofs/Qwen38DenseQ8.lean", declName := "LeanSonic.Proofs.Qwen38DenseQ8.launch_resources_valid" } ]
    , minTestCmd    := "cargo test -p leansonic-core --test qwen38_z24_roundtrip"
    , minBenchCmd   := "./target/release/leansonic bench --weights <QWEN38_DIR> --tokens synth:16384 --gen 2048 --spec auto" }

    -- Inkling-2-Mini Kernel Families (`inkling2Kernels`)
  , { prefixPattern := "ink2_memt_"
    , component     := .inkling2Kernels
    , stage         := "Inkling2::MemT (Episodic Memory Sidecar)"
    , cudaUnit      := "kernels/inkling2_memt_sm120.cu"
    , rustCallers   := "crates/leansonic-core/src/inkling2_memt.rs + inkling2_gpu/decode.rs"
    , leanTheorems  :=
        [ { file := "spec/LeanSonic/Proofs/MemT.lean", declName := "LeanSonic.Proofs.MemT.memt_engine_slot_injective" } ]
    , minTestCmd    := "cargo test -p leansonic-core inkling2_memt"
    , minBenchCmd   := "./target/release/leansonic bench --weights <INKLING2_DIR> --tokens synth:2048 --gen 128 --spec 0" }
  , { prefixPattern := "ink2_moe_"
    , component     := .inkling2Kernels
    , stage         := "Inkling2::Prefill & Decode::MoE (NVFP4 / MXFP8 1-Term K=128 TC & DP4A Resident/Spilled)"
    , cudaUnit      := "kernels/include/ink2/03_moe_and_multiseq.cuh + 04_prefill_tc_and_conv.cuh"
    , rustCallers   := "crates/leansonic-core/src/inkling2_gpu/{decode.rs, prefill.rs, batch_visit.rs, multiseq.rs}"
    , leanTheorems  :=
        [ { file := "spec/LeanSonic/Proofs/Ink2MoeDecodeVerify.lean", declName := "LeanSonic.Proofs.Ink2MoeDecodeVerify.ink2_moe_verify_kernels_resource_and_roofline_valid" }
        , { file := "spec/LeanSonic/Proofs/Ink2PrefillArena.lean", declName := "LeanSonic.Proofs.Ink2PrefillArena.ink2_prefill_arena_valid_all_widths" } ]
    , minTestCmd    := "cargo test -p leansonic-core inkling2_gpu"
    , minBenchCmd   := "./target/release/leansonic bench --weights <INKLING2_DIR> --tokens synth:16384 --gen 256 --spec 0" }
  , { prefixPattern := "ink2_gqa_"
    , component     := .inkling2Kernels
    , stage         := "Inkling2::Decode & SpecVerify::Attention (Single-Sweep FP16 TC verify_tc16 & SWA)"
    , cudaUnit      := "kernels/include/ink2/01_helpers_and_decode.cuh + 02_batch_and_verify.cuh"
    , rustCallers   := "crates/leansonic-core/src/inkling2_gpu/{decode.rs, batch_visit.rs, multiseq.rs}"
    , leanTheorems  :=
        [ { file := "spec/LeanSonic/Proofs/Ink2GqaSingleSweep.lean", declName := "LeanSonic.Proofs.Ink2GqaSingleSweep.ink2_gqa_verify_single_sweep_valid_and_red_controls_rejected" }
        , { file := "spec/LeanSonic/Proofs/Inkling2Mini/ScheduleAndEarlyCycles.lean", declName := "LeanSonic.Proofs.inkling2_schedule_valid" } ]
    , minTestCmd    := "./target/release/leansonic canary --weights <INKLING2_DIR> --short-only"
    , minBenchCmd   := "./target/release/leansonic bench --weights <INKLING2_DIR> --tokens synth:16384 --gen 2048 --spec 7" }
  , { prefixPattern := "ink2_"
    , component     := .inkling2Kernels
    , stage         := "Inkling2::48-Visit Backbone (Q8_64 Dense, Flash Prefill, ShortConv, Loop Ctrl & Grammar)"
    , cudaUnit      := "kernels/include/ink2/01..05_*.cuh"
    , rustCallers   := "crates/leansonic-core/src/inkling2_gpu/{decode.rs, prefill.rs, batch_step.rs, batch_visit.rs, multiseq.rs}"
    , leanTheorems  :=
        [ { file := "spec/LeanSonic/Proofs/Inkling2Mini/ScheduleAndEarlyCycles.lean", declName := "LeanSonic.Proofs.inkling2_schedule_valid" }
        , { file := "spec/LeanSonic/Proofs/Ink2PrefillArena.lean", declName := "LeanSonic.Proofs.Ink2PrefillArena.ink2_prefill_arena_valid_all_widths" } ]
    , minTestCmd    := "cargo test -p leansonic-core phase1_inkling2_mini_48_visits_0ulp_batch_identical"
    , minBenchCmd   := "./target/release/leansonic bench --weights <INKLING2_DIR> --tokens synth:16384 --gen 2048 --spec 7" }
  , { prefixPattern := "df2_"
    , component     := .inkling2Kernels
    , stage         := "Inkling2::Spec::DFlash2 (Block-Diffusion Speculative Drafter)"
    , cudaUnit      := "kernels/inkling2_dflash2_sm120.cu"
    , rustCallers   := "crates/leansonic-core/src/inkling2_dflash2.rs + inkling2_gpu/multiseq.rs"
    , leanTheorems  :=
        [ { file := "spec/LeanSonic/Proofs/SpecVerify/CoreAndTree.lean", declName := "LeanSonic.Proofs.df2_shortlist_kernels_valid" }
        , { file := "spec/LeanSonic/Proofs/RooflineLaws.lean", declName := "LeanSonic.Proofs.RooflineLaws.spec_throughput_improves_iff" } ]
    , minTestCmd    := "./target/release/leansonic canary --weights <INKLING2_DIR> --short-only"
    , minBenchCmd   := "./target/release/leansonic bench --weights <INKLING2_DIR> --tokens synth:16384 --gen 2048 --spec 7" }
  , { prefixPattern := "mtp_"
    , component     := .inkling2Kernels
    , stage         := "Inkling2::Spec::DSpark_MTP (Lightweight Markov/Tap Drafter)"
    , cudaUnit      := "kernels/inkling2_mtp_sm120.cu"
    , rustCallers   := "crates/leansonic-core/src/inkling2_mtp.rs"
    , leanTheorems  :=
        [ { file := "spec/LeanSonic/Proofs/SpecVerify/CoreAndTree.lean", declName := "LeanSonic.Proofs.spec_any_drafter_eq_solo_greedy" } ]
    , minTestCmd    := "cargo test -p leansonic-core inkling2_mtp"
    , minBenchCmd   := "./target/release/leansonic bench --weights <INKLING2_DIR> --tokens synth:2048 --gen 512 --spec 5" }

    -- Shared Cross-Model Kernel Families (`commonFlist`, `commonHeaders`)
  , { prefixPattern := "flist_"
    , component     := .commonFlist
    , stage         := "Common::FLIST (FWHT-128 Sub-Byte Codebook MoE Decode/Verify/Prefill — Resident & Spilled)"
    , cudaUnit      := "kernels/inkling2_flist_sm120.cu + kernels/flist_quant_sm120.cu"
    , rustCallers   := "crates/leansonic-core/src/{inkling2_flist.rs, flist_quant_gpu.rs, qwen38_gpu/moe_verify.rs, inkling2_gpu/decode.rs}"
    , leanTheorems  :=
        [ { file := "spec/LeanSonic/Proofs/FlistQuant.lean", declName := "LeanSonic.Proofs.flist_sm120_kernels_valid" } ]
    , minTestCmd    := "cargo test -p leansonic-core flist_quant"
    , minBenchCmd   := "./target/release/leansonic bench --weights <FLIST_DIR> --tokens synth:4096 --gen 512 --spec auto" }
  , { prefixPattern := "cert_head_"
    , component     := .commonHeaders
    , stage         := "Common::CertifiedHead (Exact 0-ULP Dual-Bound 2-Bit Proxy Shortlist LM Head)"
    , cudaUnit      := "kernels/include/certified_head_sm120.cuh"
    , rustCallers   := "crates/leansonic-core/src/certified_head.rs + inkling2_gpu/decode.rs + qwen38_gpu/moe_verify.rs"
    , leanTheorems  :=
        [ { file := "spec/LeanSonic/Proofs/CertifiedHead.lean", declName := "LeanSonic.Proofs.CertifiedHead.certified_lex_argmax_eq_full_exact" } ]
    , minTestCmd    := "cargo test -p leansonic-core cert_head"
    , minBenchCmd   := "./target/release/leansonic verify-parity" }
  , { prefixPattern := "attn_blocklist"
    , component     := .commonHeaders
    , stage         := "Common::VerifiedTemplate (Phase 1 Blocklist Tensor Core Attention Template)"
    , cudaUnit      := "kernels/sm120_verified_kernels.cu"
    , rustCallers   := "crates/leansonic-core/src/kernels.rs"
    , leanTheorems  :=
        [ { file := "spec/LeanSonic/Proofs/Inkling2Mini/ScheduleAndEarlyCycles.lean", declName := "LeanSonic.Proofs.attn_blocklist_tc_valid" } ]
    , minTestCmd    := "./target/release/leansonic verify-parity"
    , minBenchCmd   := "./target/release/leansonic verify-parity" }
  , { prefixPattern := "moe_"
    , component     := .commonHeaders
    , stage         := "Common::VerifiedTemplate (Phase 1 SIMT & Grouped MMA MoE Reference Templates)"
    , cudaUnit      := "kernels/sm120_verified_kernels.cu"
    , rustCallers   := "crates/leansonic-core/src/kernels.rs"
    , leanTheorems  :=
        [ { file := "spec/LeanSonic/Proofs/Inkling2Mini/ScheduleAndEarlyCycles.lean", declName := "LeanSonic.Proofs.moe_simt_low_batch_valid" }
        , { file := "spec/LeanSonic/Proofs/Inkling2Mini/ScheduleAndEarlyCycles.lean", declName := "LeanSonic.Proofs.moe_grouped_mma_int8_valid" } ]
    , minTestCmd    := "./target/release/leansonic verify-parity"
    , minBenchCmd   := "./target/release/leansonic verify-parity" }
  , { prefixPattern := "loop_residual"
    , component     := .commonHeaders
    , stage         := "Common::VerifiedTemplate (Phase 1 Looped Residual Mix Template)"
    , cudaUnit      := "kernels/sm120_verified_kernels.cu"
    , rustCallers   := "crates/leansonic-core/src/kernels.rs"
    , leanTheorems  :=
        [ { file := "spec/LeanSonic/Proofs/Inkling2Mini/ScheduleAndEarlyCycles.lean", declName := "LeanSonic.Proofs.loop_residual_blend_valid" } ]
    , minTestCmd    := "./target/release/leansonic verify-parity"
    , minBenchCmd   := "./target/release/leansonic verify-parity" }
  , { prefixPattern := "mg_df2_"
    , component     := .commonHeaders
    , stage         := "MuseGlimmer::DFlash2 (5-layer SWA Assistant & Selector Kernels)"
    , cudaUnit      := "kernels/muse_glimmer_dflash2_sm120.cu"
    , rustCallers   := "crates/leansonic-core/src/muse_glimmer_gpu/dflash2.rs"
    , leanTheorems  :=
        [ { file := "spec/LeanSonic/Proofs/MuseGlimmer.lean", declName := "LeanSonic.Proofs.MuseGlimmer.mg_df2_target_count" }
        , { file := "spec/LeanSonic/Proofs/MuseGlimmer.lean", declName := "LeanSonic.Proofs.MuseGlimmer.mg_df2_targets_in_bounds" }
        , { file := "spec/LeanSonic/Proofs/MuseGlimmer.lean", declName := "LeanSonic.Proofs.MuseGlimmer.mg_df2_fc_nvfp4_dims" } ]
    , minTestCmd    := "cargo test -p leansonic-core muse_glimmer"
    , minBenchCmd   := "./target/release/leansonic verify-parity" }
  , { prefixPattern := "mg_"
    , component     := .commonHeaders
    , stage         := "MuseGlimmer::Target (52-layer NVFP4 3:1 SWA/Global NoPE & Batched Decode)"
    , cudaUnit      := "kernels/muse_glimmer_sm120.cu"
    , rustCallers   := "crates/leansonic-core/src/muse_glimmer_gpu/mod.rs"
    , leanTheorems  :=
        [ { file := "spec/LeanSonic/Proofs/MuseGlimmer.lean", declName := "LeanSonic.Proofs.MuseGlimmer.mg_layer_partition_sum" }
        , { file := "spec/LeanSonic/Proofs/MuseGlimmer.lean", declName := "LeanSonic.Proofs.MuseGlimmer.mg_swa_ring_no_clobber" }
        , { file := "spec/LeanSonic/Proofs/MuseGlimmer.lean", declName := "LeanSonic.Proofs.MuseGlimmer.mg_nvfp4_dims_aligned" } ]
    , minTestCmd    := "cargo test -p leansonic-core muse_glimmer"
    , minBenchCmd   := "./target/release/leansonic verify-parity" }
  , { prefixPattern := "nc_"
    , component     := .commonHeaders
    , stage         := "NemoChonk::Target (95B-A7B Algebraic MXFP4->NVFP4 Latent MoE, GDP r=3, DSA MQA & Wide Residual)"
    , cudaUnit      := "kernels/nemochonk_sm120.cu"
    , rustCallers   := "crates/leansonic-core/src/nemochonk_gpu/mod.rs"
    , leanTheorems  :=
        [ { file := "spec/LeanSonic/Proofs/NemoChonk.lean", declName := "LeanSonic.Proofs.NemoChonk.nc_mxfp4_to_nvfp4_exact_identity_1270" }
        , { file := "spec/LeanSonic/Proofs/NemoChonk.lean", declName := "LeanSonic.Proofs.NemoChonk.nc_hybrid_block_counts_1270" }
        , { file := "spec/LeanSonic/Proofs/NemoChonk.lean", declName := "LeanSonic.Proofs.NemoChonk.nc_gdp_state_exact_24mib_1270" } ]
    , minTestCmd    := "cargo test -p leansonic-core nemochonk"
    , minBenchCmd   := "./target/release/leansonic verify-parity" }
  , { prefixPattern := "dory2_"
    , component     := .commonHeaders
    , stage         := "Dory2::Target+LoopDraft (52-phys/124-logical Elastic Loops K=1..4, 3-Householder GDP, NoPE GQA & W8A8/DP4A; see Dory2LoopSpec1423.lean)"
    , cudaUnit      := "kernels/dory2_sm120.cu"
    , rustCallers   := "crates/leansonic-core/src/dory2_gpu/mod.rs"
    , leanTheorems  :=
        [ { file := "spec/LeanSonic/Core/MathAndIsa.lean", declName := "LeanSonic.Core.MathAndIsa.butterfly_reduce4_0ulp_exact" }
        , { file := "spec/LeanSonic/Core/MathAndIsa.lean", declName := "LeanSonic.Core.MathAndIsa.smem_interval_boundary_exact" }
        , { file := "spec/LeanSonic/Proofs/GrammarBitset/CoreAndBitset.lean", declName := "LeanSonic.Proofs.GrammarBitset.masked_argmax_sound" } ]
    , minTestCmd    := "cargo test -p leansonic-core dory2_gpu"
    , minBenchCmd   := "python3 tools/bench_tool_usage_6models_1423.py --bin ./target/release/leansonic --only dory2_4b" }
  ]

/-- Theorem 4A (`Issue #505` Pillar 2): Every registered kernel family maps to at least one
    explicit Lean 4 formal proof obligation (`0` unmapped kernel families). -/
theorem kernelFamilyCatalog_all_have_lean_proofs :
    (kernelFamilyCatalog.all (fun k => decide (k.leanTheorems ≠ []))) = true := by
  decide

/-- Theorem 4B (`Issue #505` Pillar 2): Every registered kernel family's owning `Component`
    satisfies all 4 proof-carrying refinement boundaries under `selectTests [k.component]`. -/
theorem kernelFamilyCatalog_refinement_covered (k : KernelFamilySpec)
    (_hk : k ∈ kernelFamilyCatalog) (b : RefinementBoundary) :
    boundaryCoveredForDomain b (domain k.component) (selectTests [k.component]) = true :=
  refinement_boundary_covered k.component b

end LeanSonic
