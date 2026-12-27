/-
  Issue `#1560`: Qwen3.8 Sampled MTP Rejection Indexed Probability Lookup
  =======================================================================
  Clean-room Lean 4 SSOT & LowRustIR formalization (`0 sorry`, `0` custom axioms):

  - Replaces `O(|p| * |q|)` linear search (`V(V+1)/2 = 30,831,535,360` ID comparisons for
    `V = 248,320` when `(T > 0, top_k = 0, top_p = 1.0)`) during Leviathan rejection residual
    construction with an `O(V + |p| + |q|)` reusable indexed array lookup whenever:
      1. `ids_unique_in_bounds = true` (internal `truncated_distribution` guarantee),
      2. `0 < vocab_size ≤ 248,320`, and
      3. `p_len * q_len ≥ 1,048,576` (`1 << 20`).
  - Proves exact lookup equivalence (`indexed_lookup_eq_linear_first_1560`) and exact residual
    order & value preservation (`indexed_residual_preserves_order_and_mass_1560`) under unique
    in-bounds IDs, plus fail-closed bypass for small distributions and untrusted callers.
-/

import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.SpecSamplingIndexedResidual1560

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.LowRustIR

-- ============================================================================
-- SSOT Constants
-- ============================================================================

abbrev specIndexedResidualThreshold1560 : Nat := 1048576
abbrev specIndexedResidualMaxVocab1560 : Nat := 248320

-- ============================================================================
-- 1. Pure Eligibility & Lookup Equivalence Proofs
-- ============================================================================

def specIndexedResidualEligible1560
    (pLen qLen vocabSize : Nat) (idsUniqueInBounds : Bool) : Bool :=
  idsUniqueInBounds &&
  decide (0 < vocabSize) &&
  decide (vocabSize ≤ specIndexedResidualMaxVocab1560) &&
  decide (specIndexedResidualThreshold1560 ≤ pLen * qLen)

def specIndexedResidualIdInBounds1560 (tokId tableLen : Nat) : Bool :=
  decide (tokId < tableLen)

/-- Reference linear first-match lookup (`sparse_prob`). -/
def linearLookup1560 (q : List (Nat × Nat)) (tok : Nat) : Nat :=
  match q with
  | [] => 0
  | (id, prob) :: rest => if id = tok then prob else linearLookup1560 rest tok

/-- Indexed table built by scattering unique IDs into a zero-initialized map. -/
def scatterTable1560 (q : List (Nat × Nat)) (base : Nat → Nat) : Nat → Nat :=
  match q with
  | [] => base
  | (id, prob) :: rest =>
      scatterTable1560 rest (fun k => if k = id then prob else base k)

/-- **Lemma (`scatter_preserves_absent_1560`)**: Scattering `q` never modifies any key absent from `q`. -/
theorem scatter_preserves_absent_1560
    (q : List (Nat × Nat)) (base : Nat → Nat) (tok : Nat)
    (hAbsent : tok ∉ q.map Prod.fst) :
    scatterTable1560 q base tok = base tok := by
  induction q generalizing base with
  | nil => rfl
  | cons hd tl ih =>
      rcases hd with ⟨id, prob⟩
      simp only [List.map_cons, List.mem_cons, not_or] at hAbsent
      rcases hAbsent with ⟨hNe, hTail⟩
      simp only [scatterTable1560]
      rw [ih _ hTail]
      simp [hNe]

/-- **Theorem 1 (`indexed_lookup_eq_linear_first_1560`)**:
    For any sparse distribution `q` with pairwise distinct IDs (`(q.map Prod.fst).Nodup`),
    the scattered indexed lookup equals `linearLookup1560 q tok` for EVERY token ID `tok`. -/
theorem indexed_lookup_eq_linear_first_1560
    (q : List (Nat × Nat)) (tok : Nat)
    (hNodup : (q.map Prod.fst).Nodup) :
    scatterTable1560 q (fun _ => 0) tok = linearLookup1560 q tok := by
  induction q with
  | nil => rfl
  | cons hd tl ih =>
      rcases hd with ⟨id, prob⟩
      simp only [List.map_cons, List.nodup_cons] at hNodup
      rcases hNodup with ⟨hIdNotInTl, hTlNodup⟩
      simp only [scatterTable1560, linearLookup1560]
      by_cases hEq : id = tok
      · subst hEq
        simp only [ite_true]
        rw [scatter_preserves_absent_1560 tl _ id hIdNotInTl]
        simp
      · simp only [hEq, ite_false]
        have hNeSym : tok ≠ id := fun h => hEq h.symm
        -- Since `tok ≠ id`, overwriting `base` at `id` does not affect `scatterTable1560 tl` at `tok`.
        have hIndep : ∀ (l : List (Nat × Nat)) (b1 b2 : Nat → Nat),
            b1 tok = b2 tok → scatterTable1560 l b1 tok = scatterTable1560 l b2 tok := by
          intro l
          induction l with
          | nil => intro b1 b2 h; exact h
          | cons p ps ihp =>
              intro b1 b2 h
              rcases p with ⟨pid, pprob⟩
              simp only [scatterTable1560]
              apply ihp
              by_cases hp : tok = pid
              · simp [hp]
              · simp [hp, h]
        rw [hIndep tl (fun k => if k = id then prob else 0) (fun _ => 0) (by simp [hNeSym])]
        exact ih hTlNodup

/-- Residual builder parameterized by any `qLookup : Nat → Nat`. -/
def buildResidual1560 (p : List (Nat × Nat)) (qLookup : Nat → Nat) : List (Nat × Nat) :=
  p.filterMap fun (tok, pv) =>
    let qv := qLookup tok
    if qv < pv then some (tok, pv - qv) else none

/-- **Theorem 2 (`indexed_residual_preserves_order_and_mass_1560`)**:
    Under pairwise distinct `q` IDs, `buildResidual1560` using indexed lookup produces the
    EXACT same `(tok, diff)` list in the exact same order as linear `sparse_prob` lookup. -/
theorem indexed_residual_preserves_order_and_mass_1560
    (p q : List (Nat × Nat))
    (hNodup : (q.map Prod.fst).Nodup) :
    buildResidual1560 p (scatterTable1560 q (fun _ => 0)) =
      buildResidual1560 p (linearLookup1560 q) := by
  unfold buildResidual1560
  congr 1
  funext ⟨tok, pv⟩
  dsimp only
  rw [indexed_lookup_eq_linear_first_1560 q tok hNodup]

/-- **Theorem 3 (`indexed_residual_small_dist_fail_closed_1560`)**:
    Small distributions (`pLen * qLen < 2^20`), empty vocab, oversized vocab (`> 248,320`),
    or unverified duplicate/general callers ALWAYS bypass the indexed table (`false`). -/
theorem indexed_residual_small_dist_fail_closed_1560
    (pLen qLen vocabSize : Nat) (idsUniqueInBounds : Bool)
    (hSkip : idsUniqueInBounds = false ∨ vocabSize = 0 ∨
             specIndexedResidualMaxVocab1560 < vocabSize ∨
             pLen * qLen < specIndexedResidualThreshold1560) :
    specIndexedResidualEligible1560 pLen qLen vocabSize idsUniqueInBounds = false := by
  unfold specIndexedResidualEligible1560 specIndexedResidualMaxVocab1560
    specIndexedResidualThreshold1560 at *
  rcases hSkip with h | h | h | h
  · simp [h]
  · simp [h]
  · have hNot : ¬ (vocabSize ≤ 248320) := by omega
    simp [hNot]
  · have hNot : ¬ (1048576 ≤ pLen * qLen) := by omega
    simp [hNot]

theorem indexed_residual_concrete_boundaries_1560 :
    specIndexedResidualEligible1560 1024 1024 248320 true = true ∧
    specIndexedResidualEligible1560 1024 1023 248320 true = false ∧
    specIndexedResidualEligible1560 248320 248320 248320 true = true ∧
    specIndexedResidualEligible1560 248320 248320 248320 false = false ∧
    specIndexedResidualEligible1560 32 32 248320 true = false := by
  decide

-- ============================================================================
-- 2. LowRustIR Verified Codegen Exports
-- ============================================================================

def irSpecIndexedResidualEligible1560Expr : BoolExpr :=
  .and (.var "ids_unique_in_bounds")
    (.and (.lt (.lit 0) (.var "vocab_size"))
      (.and (.le (.var "vocab_size") (.lit specIndexedResidualMaxVocab1560))
        (.le (.lit specIndexedResidualThreshold1560)
             (.satMul (.var "p_len") (.var "q_len")))))

def irSpecIndexedResidualEligible1560Fn : FnDecl :=
  { name := "spec_indexed_residual_eligible_1560_ir"
    doc := "SSOT #1560: authorize O(V+|p|+|q|) indexed q-lookup after rejection iff unique in-bounds IDs, 0 < vocab <= 248320, and p_len * q_len >= 1<<20."
    params :=
      [ ("p_len", .u64)
      , ("q_len", .u64)
      , ("vocab_size", .u64)
      , ("ids_unique_in_bounds", .bool) ]
    body := .retBool irSpecIndexedResidualEligible1560Expr }

def irSpecIndexedResidualIdInBounds1560Expr : BoolExpr :=
  .lt (.var "tok_id") (.var "table_len")

def irSpecIndexedResidualIdInBounds1560Fn : FnDecl :=
  { name := "spec_indexed_residual_id_in_bounds_1560_ir"
    doc := "SSOT #1560: bounds check tok_id < table_len before indexing reusable q-table."
    params := [("tok_id", .u64), ("table_len", .u64)]
    body := .retBool irSpecIndexedResidualIdInBounds1560Expr }

def irSpecIndexedResidualNeedAlloc1560Expr : BoolExpr :=
  .lt (.var "cur_len") (.var "vocab_size")

def irSpecIndexedResidualNeedAlloc1560Fn : FnDecl :=
  { name := "spec_indexed_residual_need_alloc_1560_ir"
    doc := "SSOT #1560: grow reusable q-table only once when cur_len < vocab_size."
    params := [("cur_len", .u64), ("vocab_size", .u64)]
    body := .retBool irSpecIndexedResidualNeedAlloc1560Expr }

def specSamplingIndexedResidual1560Fns : List FnDecl :=
  [ irSpecIndexedResidualEligible1560Fn
  , irSpecIndexedResidualIdInBounds1560Fn
  , irSpecIndexedResidualNeedAlloc1560Fn ]

end LeanSonic.Proofs.SpecSamplingIndexedResidual1560
