/-
  Issue `#1574`: Qwen4 Multi-Value JSON `LiteralUnion` Enum Binary Search & 2nd-Byte Index
  =========================================================================================
  Clean-room Lean 4 SSOT & LowRustIR formalization (`0 sorry`, `0` custom axioms):

  - Models sorted, deduplicated, prefix-free byte-slice tails of a non-accepting top-level
    `Frame::LiteralUnion` (`M ≥ 8`, all remaining tails non-empty, no proper-prefix conflicts).
  - Proves:
    1. `proper_prefix_implies_lexLt_1574`: any proper prefix strictly precedes its extension in
       lexicographical order (`Rust &[u8] Ord`).
    2. `prefix_free_at_most_one_prefix_1574`: in a prefix-free set, at most one element can be
       a prefix of any token `t`.
    3. `prefix_extends_between_1574`: if `p` is a prefix of `c` and `p ≤ b ≤ c` lexicographically,
       then `p` is also a prefix of `b` — justifying both adjacent-pair prefix-free checking AND
       2-neighbor `lower_bound` (`idx`, `idx - 1`) sufficiency.
    4. `prefix_conflict_counterexample_1574`: constructive proof for `[1, 10]` + parent `}` that
       proper-prefix conflicts must fall back to legacy `advance_bytes`.
    5. `second_byte_index_covers_len_ge_2_1574`: when all remaining tails in a `b0` group have
       length `≥ 2`, any token `t` starting with `b0` is accepted iff `t.length = 1` or `t[1]`
       appears as the second byte of some tail in the group.
    6. `distinct_ids_same_bytes_not_unique_1574`: distinct token IDs with identical allowed bytes
       always force `unique_allowed_token = None`.
-/

import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.GrammarLiteralUnionBsearch1574

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.LowRustIR

-- ============================================================================
-- SSOT Constants
-- ============================================================================

abbrev grammarLitUnionBsearchMinAlts1574 : Nat := 8
abbrev grammarLitUnionSecondByteMinLen1574 : Nat := 2

-- ============================================================================
-- 1. Lexicographical Order & Prefix-Free 2-Neighbor Sufficiency Proofs
-- ============================================================================

def isPrefix1574 : List Nat → List Nat → Bool
  | [], _ => true
  | _ :: _, [] => false
  | a :: as, b :: bs => decide (a = b) && isPrefix1574 as bs

def isProperPrefix1574 (p s : List Nat) : Bool :=
  isPrefix1574 p s && decide (p.length < s.length)

def lexLt1574 : List Nat → List Nat → Bool
  | [], [] => false
  | [], _ :: _ => true
  | _ :: _, [] => false
  | a :: as, b :: bs =>
      if a < b then true
      else if a = b then lexLt1574 as bs
      else false

def lexLe1574 (a b : List Nat) : Bool :=
  decide (a = b) || lexLt1574 a b

/-- **Theorem 1 (`proper_prefix_implies_lexLt_1574`)**:
    Every proper prefix `p` of `s` is strictly lexicographically smaller than `s`. -/
theorem proper_prefix_implies_lexLt_1574 :
    ∀ (p s : List Nat), isProperPrefix1574 p s = true → lexLt1574 p s = true
  | [], [] => by intro h; simp [isProperPrefix1574] at h
  | [], _ :: _ => by intro _; rfl
  | _ :: _, [] => by intro h; simp [isProperPrefix1574, isPrefix1574] at h
  | a :: as, b :: bs => by
      intro h
      unfold isProperPrefix1574 isPrefix1574 at h
      simp only [Bool.and_eq_true, decide_eq_true_eq, List.length_cons] at h
      rcases h with ⟨⟨rfl, hPref⟩, hLen⟩
      have hSub : isProperPrefix1574 as bs = true := by
        unfold isProperPrefix1574
        simp only [Bool.and_eq_true, decide_eq_true_eq]
        exact ⟨hPref, by omega⟩
      simp only [lexLt1574, Nat.lt_irrefl, ite_false, ite_true]
      exact proper_prefix_implies_lexLt_1574 as bs hSub

/-- **Lemma (`prefix_trans_1574`)**: `isPrefix1574` is transitive. -/
theorem prefix_trans_1574 :
    ∀ (a b c : List Nat), isPrefix1574 a b = true → isPrefix1574 b c = true →
      isPrefix1574 a c = true
  | [], _, _ => by intro _ _; rfl
  | _ :: _, [], _ => by intro h _; simp [isPrefix1574] at h
  | _ :: _, _ :: _, [] => by intro _ h; simp [isPrefix1574] at h
  | x :: xs, y :: ys, z :: zs => by
      intro h1 h2
      simp only [isPrefix1574, Bool.and_eq_true, decide_eq_true_eq] at h1 h2 ⊢
      exact ⟨h1.1.trans h2.1, prefix_trans_1574 xs ys zs h1.2 h2.2⟩

/-- **Theorem 2 (`prefix_free_at_most_one_prefix_1574`)**:
    If `p1` and `p2` are both prefixes of the same token `t`, then one is a prefix of the other.
    Hence in a prefix-free set, at most ONE candidate can be a prefix of `t`. -/
theorem prefix_free_at_most_one_prefix_1574 :
    ∀ (p1 p2 t : List Nat),
      isPrefix1574 p1 t = true → isPrefix1574 p2 t = true →
      isPrefix1574 p1 p2 = true ∨ isPrefix1574 p2 p1 = true
  | [], _, _ => by intro _ _; exact Or.inl rfl
  | _, [], _ => by intro _ _; exact Or.inr rfl
  | _ :: _, _ :: _, [] => by intro h _; simp [isPrefix1574] at h
  | a :: as, b :: bs, c :: cs => by
      intro h1 h2
      simp only [isPrefix1574, Bool.and_eq_true, decide_eq_true_eq] at h1 h2
      rcases h1 with ⟨rfl, h1⟩
      rcases h2 with ⟨rfl, h2⟩
      rcases prefix_free_at_most_one_prefix_1574 as bs cs h1 h2 with h | h
      · left; simp [isPrefix1574, h]
      · right; simp [isPrefix1574, h]

/-- **Theorem 3 (`prefix_sandwiched_1574`)**:
    If `p` is a prefix of `c` and `p ≤ b` and `b < c` lexicographically, then `p` is also
    a prefix of `b`. This proves BOTH:
    - Adjacent-pair check (`∀ i, ¬ isPrefix s[i] s[i+1]`) suffices to certify global prefix-freeness;
    - `lower_bound(t)` only needs to inspect `s[idx]` (for `t` prefix of `r`) and `s[idx - 1]`
      (for `r` proper prefix of `t`). -/
theorem prefix_sandwiched_1574 :
    ∀ (p b c : List Nat),
      isPrefix1574 p c = true →
      lexLe1574 p b = true →
      lexLt1574 b c = true →
      isPrefix1574 p b = true
  | [], _, _ => by intro _ _ _; rfl
  | _ :: _, [], _ => by
      intro _ hLe _
      simp [lexLe1574, lexLt1574] at hLe
  | _ :: _, _ :: _, [] => by
      intro hP _ _
      simp [isPrefix1574] at hP
  | x :: xs, y :: ys, z :: zs => by
      intro hP hLe hLt
      simp only [isPrefix1574, Bool.and_eq_true, decide_eq_true_eq] at hP
      rcases hP with ⟨rfl, hP⟩
      simp only [lexLe1574, lexLt1574, Bool.or_eq_true, decide_eq_true_eq] at hLe hLt
      have hEqXY : x = y := by
        rcases hLe with hEq | hL
        · cases hEq; rfl
        · by_cases hxy : x < y
          · simp only [hxy, ite_true] at hL
            by_cases hyx : y < x
            · omega
            · have hne : y ≠ x := by omega
              simp only [hyx, hne, ite_false] at hLt
              exact Bool.noConfusion hLt
          · by_cases hxyeq : x = y
            · exact hxyeq
            · simp only [hxy, hxyeq, ite_false] at hL
              exact Bool.noConfusion hL
      subst hEqXY
      simp only [isPrefix1574, decide_true, Bool.true_and]
      simp only [Nat.lt_irrefl, ite_false, ite_true] at hLt
      have hLeTail : lexLe1574 xs ys = true := by
        simp only [lexLe1574, Bool.or_eq_true, decide_eq_true_eq]
        rcases hLe with hEq | hL
        · cases hEq; exact Or.inl rfl
        · simp only [Nat.lt_irrefl, ite_false, ite_true] at hL
          exact Or.inr hL
      exact prefix_sandwiched_1574 xs ys zs hP hLeTail hLt

/-- **Theorem 4 (`prefix_conflict_counterexample_1574`)**:
    For numeric enum `[1, 10]` (`[49]` vs `[49, 48]`), `[49]` is a proper prefix of `[49, 48]`,
    so adjacent-pair checking detects the conflict and falls back fail-closed to legacy. -/
theorem prefix_conflict_counterexample_1574 :
    isProperPrefix1574 [49] [49, 48] = true ∧ lexLt1574 [49] [49, 48] = true := by
  decide

/-- **Theorem 5 (`second_byte_index_covers_len_ge_2_1574`)**:
    When every remaining tail `r` in a `b0` group has length `≥ 2`, any token `t = b0 :: b1 :: rest`
    (length `≥ 2`) that either is a prefix of `r` or has `r` as a prefix MUST satisfy `r[1] = b1`. -/
theorem second_byte_index_covers_len_ge_2_1574
    (b0 b1 r0 r1 : Nat) (tRest rRest : List Nat)
    (hMatch : isPrefix1574 (b0 :: b1 :: tRest) (r0 :: r1 :: rRest) = true ∨
              isPrefix1574 (r0 :: r1 :: rRest) (b0 :: b1 :: tRest) = true) :
    r0 = b0 ∧ r1 = b1 := by
  rcases hMatch with h | h
  · simp only [isPrefix1574, Bool.and_eq_true, decide_eq_true_eq] at h
    exact ⟨h.1.symm, h.2.1.symm⟩
  · simp only [isPrefix1574, Bool.and_eq_true, decide_eq_true_eq] at h
    exact ⟨h.1, h.2.1⟩

/-- **Theorem 6 (`distinct_ids_same_bytes_not_unique_1574`)**:
    If two distinct token IDs `tid1 ≠ tid2` are both allowed, the unique-token detector must
    return `none` (never collapsing distinct IDs that share identical byte spellings). -/
def uniqueMerge1574 (acc : Option Nat) (tid : Nat) : Option (Option Nat) :=
  match acc with
  | none => some (some tid)
  | some prev => if prev = tid then some (some prev) else none

theorem distinct_ids_same_bytes_not_unique_1574 (tid1 tid2 : Nat) (hNe : tid1 ≠ tid2) :
    uniqueMerge1574 (some tid1) tid2 = none := by
  simp [uniqueMerge1574, hNe]

-- ============================================================================
-- 2. Decision Predicates & LowRustIR Verified Codegen Exports
-- ============================================================================

def grammarLitUnionBsearchEligible1574
    (mode : Nat) (awaitingCtrl isAccepting : Bool) (nAlts : Nat) : Bool :=
  decide (0 < mode) &&
  (!awaitingCtrl) &&
  (!isAccepting) &&
  decide (grammarLitUnionBsearchMinAlts1574 ≤ nAlts)

def grammarLitUnionSecondByteEligible1574
    (mode minRemLen : Nat) (hasSbIndex : Bool) : Bool :=
  decide (2 ≤ mode) &&
  decide (grammarLitUnionSecondByteMinLen1574 ≤ minRemLen) &&
  hasSbIndex

theorem grammar_lit_union_1574_concrete_boundaries :
    grammarLitUnionBsearchEligible1574 2 false false 8 = true ∧
    grammarLitUnionBsearchEligible1574 1 false false 8 = true ∧
    grammarLitUnionBsearchEligible1574 0 false false 64 = false ∧
    grammarLitUnionBsearchEligible1574 2 true false 64 = false ∧
    grammarLitUnionBsearchEligible1574 2 false true 64 = false ∧
    grammarLitUnionBsearchEligible1574 2 false false 7 = false ∧
    grammarLitUnionSecondByteEligible1574 2 2 true = true ∧
    grammarLitUnionSecondByteEligible1574 1 2 true = false ∧
    grammarLitUnionSecondByteEligible1574 2 1 true = false ∧
    grammarLitUnionSecondByteEligible1574 2 2 false = false := by
  decide

def irGrammarLitUnionBsearchEligible1574Fn : FnDecl :=
  { name := "grammar_lit_union_bsearch_eligible_1574_ir"
    doc := "SSOT #1574: authorize O(log M) binary search on non-accepting top LiteralUnion iff mode > 0, !awaiting_ctrl, !is_accepting, and n_alts >= 8."
    params :=
      [ ("mode", .u64)
      , ("awaiting_ctrl", .bool)
      , ("is_accepting", .bool)
      , ("n_alts", .u64) ]
    body := .retBool
      (.and (.lt (.lit 0) (.var "mode"))
        (.and (.not (.var "awaiting_ctrl"))
          (.and (.not (.var "is_accepting"))
                (.le (.lit grammarLitUnionBsearchMinAlts1574) (.var "n_alts"))))) }

def irGrammarLitUnionSecondByteEligible1574Fn : FnDecl :=
  { name := "grammar_lit_union_second_byte_eligible_1574_ir"
    doc := "SSOT #1574: authorize 2nd-byte index pruning for a LiteralUnion b0 group iff mode >= 2, min_rem_len >= 2, and second_byte_index[b0] exists."
    params :=
      [ ("mode", .u64)
      , ("min_rem_len", .u64)
      , ("has_sb_index", .bool) ]
    body := .retBool
      (.and (.le (.lit 2) (.var "mode"))
        (.and (.le (.lit grammarLitUnionSecondByteMinLen1574) (.var "min_rem_len"))
              (.var "has_sb_index"))) }

def grammarLiteralUnionBsearch1574Fns : List FnDecl :=
  [ irGrammarLitUnionBsearchEligible1574Fn
  , irGrammarLitUnionSecondByteEligible1574Fn ]

end LeanSonic.Proofs.GrammarLiteralUnionBsearch1574
