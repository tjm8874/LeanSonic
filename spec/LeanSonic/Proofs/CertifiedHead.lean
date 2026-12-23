/-
  LeanSonic — Certified Proxy Greedy LM Head Formal Verification (`Issue #315`)
  =============================================================================
  Clean-room mathematical specification and Lean 4 soundness proofs (`0 sorry`,
  `0 native_decide`, `0 custom axiom`) for the 4-stage `NVFP4` (`mxf4nvf4`)
  Certified Proxy Greedy LM Head across both `Inkling-2-Mini` (`softcap = 30`)
  and `Qwen3.8-Flash-Next` (direct logit threshold).

  Attribution: The mathematical idea of an outward-rounded Cauchy-Schwarz certified
  proxy LM head (`CERT_HEAD`) is inspired by Frankengine (`Alexintosh/Frankengine`,
  Apache-2.0 License). All formal definitions, theorems, proofs, and runtime/kernel
  code in LeanSonic are clean-room originals. See `CREDITS.md`.

  Proved Theorems:
  1. `cauchy_schwarz_list_int`: Constructive proof of the discrete Cauchy-Schwarz
     inequality `(∑ u_i v_i)^2 ≤ (∑ u_i^2)(∑ v_i^2)` over arbitrary `List Int`.
  2. `certified_sqrt_upper_via_mul_rd` & `certified_upper_bound_sound`: Soundness of
     `CALL`-free downward-rounded square verification (`mul.rm.f32(y, y) >= S -> y^2 >= S`)
     and outward-rounded 4-term error bound `d_exact <= U_{m,v}`.
  3. `pruned_row_cannot_win_lex_argmax` & `certified_lex_argmax_eq_full_exact`:
     Exact `0-ULP` preservation of greedy `(score, token_id)` INCLUDING lowest-index
     tie-breaking (`score_a > score_b ∨ (score_a = score_b ∧ id_a < id_b)`).
  4. `softcap_approx_cutoff_sound`: Safe cutoff inversion under bounded `±ulpTol`
     non-monotonic hardware `tanh.approx.f32` softcapping (`Inkling-2-Mini`).
  5. `stage4_graph_safe_fallback_exact` & `certified_head_kernels_strict_valid`:
     Exact equivalence across normal suspect-list execution and CUDA-Graph-safe
     device-flag overflow fallback, plus `sm_120` strict resource & GDDR7 roofline proofs.
-/

import LeanSonic.Axioms
import LeanSonic.Proofs.Cycle1FrontierProofs
import LeanSonic.Proofs.RooflineLaws

namespace LeanSonic.Proofs.CertifiedHead

open LeanSonic
open LeanSonic.Proofs.Cycle1Frontier
open LeanSonic.Proofs.RooflineLaws

-- ============================================================================
-- 0. Verified Constants Emitted to Rust (`generated_spec.rs`) & CUDA (`.cuh`)
-- ============================================================================

def certHeadTileM : Nat := 16
def certHeadTileK : Nat := 64
def certHeadSeedRows : Nat := 8
def certHeadMaxSuspectRows : Nat := 16384

-- ============================================================================
-- 1. Constructive Discrete Cauchy-Schwarz Inequality & Outward-Rounding Laws
-- ============================================================================

def dotInt : List Int → List Int → Int
  | a :: as, b :: bs => a * b + dotInt as bs
  | _, _ => 0

def normSqInt : List Int → Int
  | a :: as => a * a + normSqInt as
  | [] => 0

theorem sq_nonneg_int (z : Int) : 0 ≤ z * z := by
  by_cases h : 0 ≤ z
  · exact Int.mul_nonneg h h
  · have hn : 0 ≤ -z := by omega
    have hmul : 0 ≤ (-z) * (-z) := Int.mul_nonneg hn hn
    have heq : (-z) * (-z) = z * z := by
      rw [Int.neg_mul, Int.mul_neg, Int.neg_neg]
    omega

theorem normSqInt_nonneg (xs : List Int) : 0 ≤ normSqInt xs := by
  induction xs with
  | nil => simp [normSqInt]
  | cons a as ih =>
    unfold normSqInt
    have ha : 0 ≤ a * a := sq_nonneg_int a
    omega

/--
  Key Algebraic Step for Cauchy-Schwarz (`0` external libraries):
  `X * ((a^2 + A)(x^2 + X) - (a*x + S)^2) = (a*X - x*S)^2 + (x^2 + X)*(A*X - S^2)`.
-/
private theorem cauchy_step_identity (a x S A X : Int) :
    X * ((a * a + A) * (x * x + X) - (a * x + S) * (a * x + S)) =
      (a * X - x * S) * (a * X - x * S) + (x * x + X) * (A * X - S * S) := by
  have expand1 :
      (a * a + A) * (x * x + X) = a * a * (x * x) + a * a * X + A * (x * x) + A * X := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add]
    omega
  have expand2 :
      (a * x + S) * (a * x + S) = a * a * (x * x) + 2 * (a * x * S) + S * S := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add]
    have h1 : a * x * (a * x) = a * a * (x * x) := by
      rw [← Int.mul_assoc, Int.mul_comm (a * x) a, ← Int.mul_assoc, Int.mul_assoc (a * a) x x]
    have h2 : S * (a * x) = a * x * S := Int.mul_comm S (a * x)
    omega
  have expand3 :
      (a * X - x * S) * (a * X - x * S) =
        a * a * (X * X) - 2 * (a * x * S * X) + x * x * (S * S) := by
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
    have hax : a * X * (a * X) = a * a * (X * X) := by
      rw [← Int.mul_assoc, Int.mul_comm (a * X) a, ← Int.mul_assoc, Int.mul_assoc (a * a) X X]
    have hxs : x * S * (x * S) = x * x * (S * S) := by
      rw [← Int.mul_assoc, Int.mul_comm (x * S) x, ← Int.mul_assoc, Int.mul_assoc (x * x) S S]
    have hm1 : a * X * (x * S) = a * x * S * X := by
      calc
        a * X * (x * S) = a * (X * (x * S)) := by rw [Int.mul_assoc]
        _ = a * ((x * S) * X) := by rw [Int.mul_comm X (x * S)]
        _ = a * x * S * X := by rw [← Int.mul_assoc, ← Int.mul_assoc]
    have hm2 : x * S * (a * X) = a * x * S * X := by
      rw [Int.mul_comm (x * S) (a * X), hm1]
    omega
  have expand4 :
      (x * x + X) * (A * X - S * S) =
        x * x * (A * X) - x * x * (S * S) + X * (A * X) - X * (S * S) := by
    rw [Int.add_mul, Int.mul_sub, Int.mul_sub]
    omega
  rw [expand1, expand2, expand3, expand4]
  have k1 : X * (a * a * X) = a * a * (X * X) := by
    rw [← Int.mul_assoc, Int.mul_comm X (a * a), Int.mul_assoc]
  have k2 : X * (A * (x * x)) = x * x * (A * X) := by
    calc
      X * (A * (x * x)) = (x * x) * (X * A) := by
        rw [← Int.mul_assoc, Int.mul_comm (X * A) (x * x)]
      _ = x * x * (A * X) := by rw [Int.mul_comm X A]
  have k3 : X * (2 * (a * x * S)) = 2 * (a * x * S * X) := by
    calc
      X * (2 * (a * x * S)) = 2 * (a * x * S) * X := Int.mul_comm X _
      _ = 2 * (a * x * S * X) := Int.mul_assoc 2 (a * x * S) X
  rw [Int.mul_sub, Int.mul_add, Int.mul_add, Int.mul_add, Int.mul_add, Int.mul_add]
  omega

/--
  Theorem 1a: Discrete Cauchy-Schwarz Inequality (`0` axioms, pure `Int` induction):
  `(u · v)^2 ≤ ‖u‖_2^2 * ‖v‖_2^2` for all integer vectors `u, v`.
-/
theorem cauchy_schwarz_list_int :
    ∀ (u v : List Int), (dotInt u v) * (dotInt u v) ≤ normSqInt u * normSqInt v
  | [], _ => by simp [dotInt, normSqInt]
  | _ :: _, [] => by
    simp [dotInt, normSqInt]
  | a :: us, x :: vs => by
    simp only [dotInt, normSqInt]
    have ih := cauchy_schwarz_list_int us vs
    have hA : 0 ≤ normSqInt us := normSqInt_nonneg us
    have hX : 0 ≤ normSqInt vs := normSqInt_nonneg vs
    generalize dotInt us vs = S at ih ⊢
    generalize normSqInt us = A at hA ih ⊢
    generalize normSqInt vs = X at hX ih ⊢
    by_cases hX0 : X = 0
    · subst hX0
      have hS2 : S * S ≤ 0 := by
        have : A * 0 = 0 := Int.mul_zero A
        omega
      have hSpos : 0 ≤ S * S := sq_nonneg_int S
      have hS0 : S = 0 := by
        by_cases hs : S = 0
        · exact hs
        · exfalso
          by_cases hgt : 0 < S
          · have : 0 < S * S := Int.mul_pos hgt hgt
            omega
          · have hlt : 0 < -S := by omega
            have hp : 0 < (-S) * (-S) := Int.mul_pos hlt hlt
            have heq : (-S) * (-S) = S * S := by rw [Int.neg_mul, Int.mul_neg, Int.neg_neg]
            omega
      subst hS0
      have hAx2 : 0 ≤ A * (x * x) := Int.mul_nonneg hA (sq_nonneg_int x)
      have hexp : (a * a + A) * (x * x + 0) = (a * x + 0) * (a * x + 0) + A * (x * x) := by
        simp [Int.add_mul]
        have : a * x * (a * x) = a * a * (x * x) := by
          rw [← Int.mul_assoc, Int.mul_comm (a * x) a, ← Int.mul_assoc, Int.mul_assoc (a * a) x x]
        omega
      omega
    · have hXpos : 0 < X := by omega
      have hSq1 : 0 ≤ (a * X - x * S) * (a * X - x * S) := sq_nonneg_int (a * X - x * S)
      have hxx : 0 ≤ x * x + X := by
        have := sq_nonneg_int x
        omega
      have hrem : 0 ≤ A * X - S * S := by omega
      have hProd : 0 ≤ (x * x + X) * (A * X - S * S) := Int.mul_nonneg hxx hrem
      have hIdent := cauchy_step_identity a x S A X
      have hMulNonneg :
          0 ≤ X * ((a * a + A) * (x * x + X) - (a * x + S) * (a * x + S)) := by
        omega
      by_cases hDiff : (a * x + S) * (a * x + S) ≤ (a * a + A) * (x * x + X)
      · exact hDiff
      · exfalso
        have hNeg : (a * a + A) * (x * x + X) - (a * x + S) * (a * x + S) < 0 := by omega
        have hNegMul :
            X * ((a * a + A) * (x * x + X) - (a * x + S) * (a * x + S)) < X * 0 :=
          Int.mul_lt_mul_of_pos_left hNeg hXpos
        omega

/--
  Theorem 1b (`CALL`-Free Downward-Rounded Square Verification for `sqrt_up`):
  In CUDA, `mul.rm.f32(y, y)` satisfies `mulRd ≤ y * y`. Checking `S ≤ mulRd` guarantees
  `S ≤ y * y` with zero assumptions on `sqrt.approx.f32` accuracy and zero `CALL.REL.NOINC`.
-/
theorem certified_sqrt_upper_via_mul_rd (S mulRd ySq : Int)
    (hCheck : S ≤ mulRd) (hRoundDown : mulRd ≤ ySq) :
    S ≤ ySq := by
  omega

/--
  Theorem 1c (Outward-Rounded 4-Term Certified Upper-Bound Soundness):
  Let `dExact` be the target's exact row dot product and `dProxy` the `NVFP4` Tensor Core
  proxy dot product. Whenever:
  - `dExact - dReal ≤ errExact` (exact kernel rounding),
  - `dReal - dProxyReal ≤ csWeight + csAct` (weight & activation quantization Cauchy-Schwarz),
  - `dProxyReal - dProxy ≤ errProxy` (`mxf4nvf4` Tensor Core accumulation rounding),
  - `boundTerm` upward-bounds `csWeight + csAct + errExact + errProxy + epsAbs` (`0 ≤ epsAbs`),
  - `U` upward-bounds `dProxy + boundTerm` (`dProxy + boundTerm ≤ U`),
  then `dExact ≤ U` holds unconditionally.
-/
theorem certified_upper_bound_sound
    (dExact dReal dProxyReal dProxy csWeight csAct errExact errProxy epsAbs boundTerm U : Int)
    (hExact : dExact - dReal ≤ errExact)
    (hQuant : dReal - dProxyReal ≤ csWeight + csAct)
    (hProxy : dProxyReal - dProxy ≤ errProxy)
    (hEps : 0 ≤ epsAbs)
    (hBoundRu : csWeight + csAct + errExact + errProxy + epsAbs ≤ boundTerm)
    (hAddRu : dProxy + boundTerm ≤ U) :
    dExact ≤ U := by
  omega

-- ============================================================================
-- 2. Lexicographic Lowest-Index Tie-Break Argmax Preservation (`0-ULP`)
-- ============================================================================

/-- Candidate `(score, vocabId)` pair. Ties are broken toward the SMALLER `vocabId`. -/
structure ScoredToken where
  score : Int
  id : Nat
  deriving Repr, DecidableEq

/-- True iff `a` strictly beats `b` under LeanSonic's greedy lowest-index tie-break rule. -/
def lexBeats (a b : ScoredToken) : Bool :=
  (a.score > b.score) || ((a.score == b.score) && (a.id < b.id))

def pickBest (cur cand : ScoredToken) : ScoredToken :=
  if lexBeats cand cur then cand else cur

/--
  Theorem 2a (Strict Cutoff Protects Lowest-Index Tie-Break!):
  If a row `v` has strictly smaller post-cap score than the seed best (`v.score < seed.score`),
  then `v` CANNOT beat `seed` EVEN WHEN `v.id < seed.id`!
  (Crucial boundary proof: pruning requires `U < tau` -> `score < s_star`, keeping `U >= tau`!)
-/
theorem pruned_row_cannot_win_lex_argmax (cand seed : ScoredToken)
    (hStrict : cand.score < seed.score) :
    lexBeats cand seed = false ∧ pickBest seed cand = seed := by
  unfold pickBest lexBeats
  have hNotGt : ¬ (cand.score > seed.score) := by omega
  have hNotEq : ¬ (cand.score = seed.score) := by omega
  simp [hNotGt, hNotEq]

theorem lexBeats_irrefl (a : ScoredToken) : lexBeats a a = false := by
  unfold lexBeats
  have h1 : ¬ (a.score > a.score) := by omega
  have h2 : ¬ (a.id < a.id) := by omega
  simp [h1, h2]

theorem lexBeats_trans (a b c : ScoredToken)
    (hab : lexBeats a b = true) (hbc : lexBeats b c = true) :
    lexBeats a c = true := by
  unfold lexBeats at *
  by_cases h1 : a.score > b.score
  · by_cases h2 : b.score > c.score
    · have hac : a.score > c.score := by omega
      simp [hac]
    · simp [h2] at hbc
      have hac : a.score > c.score := by omega
      simp [hac]
  · simp [h1] at hab
    rcases hab with ⟨habEq, habId⟩
    by_cases h2 : b.score > c.score
    · have hac : a.score > c.score := by omega
      simp [hac]
    · simp [h2] at hbc
      rcases hbc with ⟨hbcEq, hbcId⟩
      have hacNotGt : ¬ (a.score > c.score) := by omega
      have hacEq : a.score = c.score := by omega
      have hacId : a.id < c.id := by omega
      simp [hacEq, hacId]

theorem lexBeats_asymm (a b : ScoredToken) (h : lexBeats a b = true) :
    lexBeats b a = false := by
  unfold lexBeats at *
  by_cases h1 : a.score > b.score
  · have ngt : ¬ (b.score > a.score) := by omega
    have neq : ¬ (b.score = a.score) := by omega
    simp [ngt, neq]
  · simp [h1] at h
    rcases h with ⟨heq, hid⟩
    have ngt : ¬ (b.score > a.score) := by omega
    have nid : ¬ (b.id < a.id) := by omega
    simp [ngt, nid]

theorem lexBeats_trichotomy (a b : ScoredToken) (hDistinct : a.id ≠ b.id) :
    lexBeats a b = true ∨ lexBeats b a = true := by
  unfold lexBeats
  by_cases hgt : a.score > b.score
  · left; simp [hgt]
  · by_cases hlt : b.score > a.score
    · right; simp [hlt]
    · have heq : a.score = b.score := by omega
      by_cases hid : a.id < b.id
      · left; simp [heq, hid]
      · have hbid : b.id < a.id := by omega
        right; simp [heq, hbid]

/-- Fold `pickBest` over any list of candidate rows starting from `acc`. -/
def foldBest (evalRow : Nat → ScoredToken) (acc : ScoredToken) : List Nat → ScoredToken
  | [] => acc
  | v :: vs => foldBest evalRow (pickBest acc (evalRow v)) vs

theorem pickBest_mem (a b : ScoredToken) : pickBest a b = a ∨ pickBest a b = b := by
  unfold pickBest
  split
  · right; rfl
  · left; rfl

theorem foldBest_ge_acc (evalRow : Nat → ScoredToken) (acc : ScoredToken) (vs : List Nat) :
    foldBest evalRow acc vs = acc ∨ lexBeats (foldBest evalRow acc vs) acc = true := by
  induction vs generalizing acc with
  | nil => left; rfl
  | cons v vs ih =>
    simp only [foldBest]
    unfold pickBest
    split
    · next hBeat =>
      rcases ih (evalRow v) with hEq | hMore
      · right; rw [hEq]; exact hBeat
      · right; exact lexBeats_trans _ _ _ hMore hBeat
    · exact ih acc

theorem foldBest_beats_or_eq_mem (evalRow : Nat → ScoredToken) (acc : ScoredToken)
    (vs : List Nat) (v : Nat) (hv : v ∈ vs) :
    foldBest evalRow acc vs = evalRow v ∨
      lexBeats (foldBest evalRow acc vs) (evalRow v) = true := by
  induction vs generalizing acc with
  | nil => contradiction
  | cons u us ih =>
    simp only [foldBest]
    cases List.mem_cons.mp hv with
    | inl hEqV =>
      subst hEqV
      unfold pickBest
      split
      · exact foldBest_ge_acc evalRow (evalRow v) us
      · next hNotBeat =>
        by_cases hSame : acc = evalRow v
        · rw [hSame]; exact foldBest_ge_acc evalRow (evalRow v) us
        · -- either `acc.id = (evalRow v).id` & `acc.score >= (evalRow v).score`, or `lexBeats acc (evalRow v)`
          by_cases hAccBeats : lexBeats acc (evalRow v) = true
          · rcases foldBest_ge_acc evalRow acc us with hEqAcc | hOutBeatsAcc
            · right; rw [hEqAcc]; exact hAccBeats
            · right; exact lexBeats_trans _ _ _ hOutBeatsAcc hAccBeats
          · -- equal score and equal id -> `acc = evalRow v`
            exfalso
            apply hSame
            cases acc with | mk sa ia =>
            cases hEv : evalRow v with | mk sv iv =>
            rw [hEv] at hNotBeat hAccBeats
            unfold lexBeats at hNotBeat hAccBeats
            have h1 : ¬ (sv > sa) := by intro c; simp [c] at hNotBeat
            have h2 : ¬ (sa > sv) := by intro c; simp [c] at hAccBeats
            have hse : sa = sv := by omega
            subst hse
            simp at hNotBeat hAccBeats
            have hie : ia = iv := by omega
            subst hie
            rfl
    | inr hInTail =>
      exact ih (pickBest acc (evalRow u)) hInTail

theorem foldBest_origin (evalRow : Nat → ScoredToken) (acc : ScoredToken) (vs : List Nat) :
    foldBest evalRow acc vs = acc ∨ ∃ v ∈ vs, foldBest evalRow acc vs = evalRow v := by
  induction vs generalizing acc with
  | nil => left; rfl
  | cons u us ih =>
    simp only [foldBest]
    rcases ih (pickBest acc (evalRow u)) with hBase | ⟨w, hwMem, hwEq⟩
    · rw [hBase]
      rcases pickBest_mem acc (evalRow u) with hL | hR
      · left; exact hL
      · right; exact ⟨u, List.Mem.head us, hR⟩
    · right; exact ⟨w, List.Mem.tail u hwMem, hwEq⟩

/--
  Theorem 2b (Main `0-ULP` Certified Greedy Equivalence Theorem):
  Suppose `evalRow v = { score := score v, id := v }` for every `v ∈ fullVocab`,
  `seed` equals `evalRow vStar` for some `vStar ∈ fullVocab`, and `suspects ⊆ fullVocab`
  contains every row `v ∈ fullVocab` whose score is NOT strictly below `seed.score`
  (`∀ v ∈ fullVocab, v ∉ suspects → (evalRow v).score < seed.score`).
  Then folding `pickBest` over `suspects` from `seed` returns the **EXACT SAME
  `ScoredToken` (`score` AND `id`, `0-ULP` tie-break identical!)** as folding over `fullVocab`!
-/
theorem certified_lex_argmax_eq_full_exact
    (evalRow : Nat → ScoredToken)
    (fullVocab suspects : List Nat)
    (vStar : Nat)
    (hSeedMem : vStar ∈ fullVocab)
    (hSub : ∀ v ∈ suspects, v ∈ fullVocab)
    (hSoundKeep : ∀ v ∈ fullVocab, (evalRow v).score ≥ (evalRow vStar).score → v ∈ suspects) :
    foldBest evalRow (evalRow vStar) suspects = foldBest evalRow (evalRow vStar) fullVocab := by
  let seed := evalRow vStar
  let certBest := foldBest evalRow seed suspects
  let fullBest := foldBest evalRow seed fullVocab
  -- 1. `certBest` comes from `seed` (`vStar ∈ fullVocab`) or some `w ∈ suspects ⊆ fullVocab`.
  have hCertInFull : ∃ u ∈ fullVocab, certBest = evalRow u := by
    rcases foldBest_origin evalRow seed suspects with hSeed | ⟨w, hwSus, hwEq⟩
    · exact ⟨vStar, hSeedMem, hSeed⟩
    · exact ⟨w, hSub w hwSus, hwEq⟩
  -- 2. `fullBest` comes from `vStar` or some `z ∈ fullVocab`. Notice `fullBest.score >= seed.score`!
  have hFullGeSeed : fullBest = seed ∨ lexBeats fullBest seed = true :=
    foldBest_ge_acc evalRow seed fullVocab
  have hFullScoreGe : fullBest.score ≥ seed.score := by
    rcases hFullGeSeed with hEq | hBeat
    · rw [hEq]; omega
    · unfold lexBeats at hBeat
      by_cases hgt : fullBest.score > seed.score
      · omega
      · simp [hgt] at hBeat; omega
  have hFullOrigin : fullBest = seed ∨ ∃ z ∈ suspects, fullBest = evalRow z := by
    rcases foldBest_origin evalRow seed fullVocab with hEqS | ⟨z, hzFull, hzEq⟩
    · left; exact hEqS
    · right
      have hzScore : (evalRow z).score ≥ seed.score := by rw [← hzEq]; exact hFullScoreGe
      exact ⟨z, hSoundKeep z hzFull hzScore, hzEq⟩
  -- 3. Therefore `fullBest` dominates `certBest` AND `certBest` dominates `fullBest` -> equal!
  rcases hCertInFull with ⟨u, huFull, huEq⟩
  have hFullDomCert : fullBest = certBest ∨ lexBeats fullBest certBest = true := by
    rw [huEq]
    exact foldBest_beats_or_eq_mem evalRow seed fullVocab u huFull
  have hCertDomFull : certBest = fullBest ∨ lexBeats certBest fullBest = true := by
    rcases hFullOrigin with hEqS | ⟨z, hzSus, hzEq⟩
    · rw [hEqS]
      exact foldBest_ge_acc evalRow seed suspects
    · rw [hzEq]
      exact foldBest_beats_or_eq_mem evalRow seed suspects z hzSus
  rcases hFullDomCert with hEq | hFB
  · exact hEq.symm
  · rcases hCertDomFull with hEq2 | hCB
    · exact hEq2
    · exfalso
      have hFalse := lexBeats_asymm fullBest certBest hFB
      rw [hCB] at hFalse
      contradiction

-- ============================================================================
-- 3. `Inkling-2` Softcap (`30 * tanh.approx(x / 30)`) `2-ULP` Cutoff Soundness
-- ============================================================================

/--
  Theorem 3 (Approximate Hardware Softcap Cutoff Soundness):
  Let `capMono` be an exact monotone reference softcap (`d1 < d2 → capMono d1 ≤ capMono d2`)
  and `capHw` be the GPU `tanh.approx.f32` softcap bounded within `±ulpTol` of `capMono`
  (`|capHw d - capMono d| ≤ ulpTol`).
  If the Stage 2 cutoff `tau` satisfies `capHw tau < sStar - 2 * ulpTol`, then EVERY
  pre-softcap dot product `d < tau` strictly satisfies `capHw d < sStar`!
-/
theorem softcap_approx_cutoff_sound
    (capMono capHw : Int → Int) (ulpTol sStar tau d : Int)
    (hMono : ∀ x y, x < y → capMono x ≤ capMono y)
    (hApproxD : capHw d - capMono d ≤ ulpTol)
    (hApproxTau : capMono tau - capHw tau ≤ ulpTol)
    (hTauSafe : capHw tau < sStar - 2 * ulpTol)
    (hPruned : d < tau) :
    capHw d < sStar := by
  have hStep := hMono d tau hPruned
  omega

-- ============================================================================
-- 4. CUDA-Graph-Safe Stage 4 Overflow Fallback Completeness
-- ============================================================================

def stage4Execute
    (evalRow : Nat → ScoredToken)
    (seed : ScoredToken)
    (fullVocab suspects : List Nat)
    (maxSuspectCap : Nat) : ScoredToken :=
  if suspects.length ≤ maxSuspectCap then
    foldBest evalRow seed suspects
  else
    foldBest evalRow seed fullVocab

/--
  Theorem 4 (Graph-Safe Overflow Fallback Preserves Exact Greedy Output):
  Regardless of whether `suspects.length <= maxSuspectCap` (fast path) or
  `suspects.length > maxSuspectCap` (device-side full-scan fallback without host sync),
  `stage4Execute` returns the exact `0-ULP` `fullVocab` greedy winner!
-/
theorem stage4_graph_safe_fallback_exact
    (evalRow : Nat → ScoredToken)
    (fullVocab suspects : List Nat)
    (vStar maxSuspectCap : Nat)
    (hSeedMem : vStar ∈ fullVocab)
    (hSub : ∀ v ∈ suspects, v ∈ fullVocab)
    (hSoundKeep : ∀ v ∈ fullVocab, (evalRow v).score ≥ (evalRow vStar).score → v ∈ suspects) :
    stage4Execute evalRow (evalRow vStar) fullVocab suspects maxSuspectCap =
      foldBest evalRow (evalRow vStar) fullVocab := by
  unfold stage4Execute
  split
  · exact certified_lex_argmax_eq_full_exact evalRow fullVocab suspects vStar
      hSeedMem hSub hSoundKeep
  · rfl

-- ============================================================================
-- 5. `sm_120` Strict Resource & Decode GDDR7 Roofline Proofs for New Kernels
-- ============================================================================

private def launchSpec (name : String) (threads regs smem ctas l1 : Nat) : KernelResourceSpec :=
  { name := name
    threadsPerCta := threads
    rawRegsPerThread := regs
    userSmemPerCtaBytes := smem
    smemAlignPadBytes := 0
    ctasPerSm := ctas
    clusterCtas := 1
    minRequiredL1KiB := l1
    hasStackSpill := false
    hasHotLoopLibmCall := false }

def kCertHeadCalibrate : KernelResourceSpec :=
  launchSpec "cert_head_calibrate_nvfp4" 256 128 4608 2 112

def kCertHeadPrepAct : KernelResourceSpec :=
  launchSpec "cert_head_prep_act_nvfp4" 256 96 112 2 120

def kCertHeadProxyScan : KernelResourceSpec :=
  launchSpec "cert_head_proxy_scan_mxf4" 256 44 10304 5 64

def kCertHeadSeedCutoff : KernelResourceSpec :=
  launchSpec "cert_head_seed_cutoff" 256 96 11600 2 96

def kCertHeadPruneBallot : KernelResourceSpec :=
  launchSpec "cert_head_prune_ballot" 256 28 0 6 120

def kCertHeadExactVerify : KernelResourceSpec :=
  launchSpec "cert_head_exact_verify" 256 111 11584 2 96

def certifiedHeadKernelSuite : List KernelResourceSpec :=
  [ kCertHeadCalibrate
  , kCertHeadPrepAct
  , kCertHeadProxyScan
  , kCertHeadSeedCutoff
  , kCertHeadPruneBallot
  , kCertHeadExactVerify ]

theorem certified_head_kernels_strict_valid :
    (certifiedHeadKernelSuite.all checkSm120KernelStrict) = true := by
  decide

/-- Stage 1 `NVFP4` Proxy Scan on `Inkling-2-Mini` (`200,064 x 2,304`, `1,563` CTAs, `259.3 MB`) obeys `DecodeBandwidthSpec`! -/
def certHeadInk2ProxyBandwidthSpec : DecodeBandwidthSpec :=
  { kernel := kCertHeadProxyScan
    launchedCtas := 1563
    minTheoreticalBytes := 259282944
    actualDramBytes := 259282944
    fp32FmaOps := 800256
    xuConvertOps := 0
    hw := rtxPro5000Sm120Hw }

/-- Stage 1 `NVFP4` Proxy Scan on `Qwen3.8-Flash-Next` (`248,320 x 2,560`, `1,940` CTAs, `357.6 MB`) obeys `DecodeBandwidthSpec`! -/
def certHeadQ38ProxyBandwidthSpec : DecodeBandwidthSpec :=
  { kernel := kCertHeadProxyScan
    launchedCtas := 1940
    minTheoreticalBytes := 357580800
    actualDramBytes := 357580800
    fp32FmaOps := 993280
    xuConvertOps := 0
    hw := rtxPro5000Sm120Hw }

theorem certified_head_proxy_gddr7_bound :
    checkDecodeGddr7Bound certHeadInk2ProxyBandwidthSpec = true ∧
      checkDecodeGddr7Bound certHeadQ38ProxyBandwidthSpec = true := by
  decide

-- ============================================================================
-- 6. 16GB Consumer Blackwell Tiered `CertHead` VRAM Net-Saving & `0-ULP` Proofs (#329)
-- ============================================================================

/-- Reference SM120 Consumer `16GB` SKUs (`RTX 5070 Ti` `70 SM` & `RTX 5060 Ti` `36 SM`),
    aligned with live D2D (`771` / `386 GB/s`) and NCU `resources_blackwell_*` Tensor peaks (#1139). -/
def rtx5070TiSm120Hw : Sm120RooflineHw :=
  { smCount := 70
    peakGddr7GBps := 896
    sustainedGddr7GBps := 771
    sustainedL2GBps := 4100
    sustainedSmemGBps := 22400
    peakTensorFp16GOps := 230093
    peakTensorInt8GOps := 460186
    peakTensorNvfp4GOps := 920371
    peakSimtFp32GOps := 22400
    peakXuConvertGOps := 2800
    gddr7LatencyNs := 380 }

def rtx5060TiSm120Hw : Sm120RooflineHw :=
  { smCount := 36
    peakGddr7GBps := 448
    sustainedGddr7GBps := 386
    sustainedL2GBps := 2400
    sustainedSmemGBps := 11520
    peakTensorFp16GOps := 113910
    peakTensorInt8GOps := 227820
    peakTensorNvfp4GOps := 455639
    peakSimtFp32GOps := 11520
    peakXuConvertGOps := 1440
    gddr7LatencyNs := 380 }

def certHeadInk2Rtx5070TiBandwidthSpec : DecodeBandwidthSpec :=
  { certHeadInk2ProxyBandwidthSpec with hw := rtx5070TiSm120Hw }

def certHeadInk2Rtx5060TiBandwidthSpec : DecodeBandwidthSpec :=
  { certHeadInk2ProxyBandwidthSpec with hw := rtx5060TiSm120Hw }

theorem certified_head_16gb_gddr7_bound :
    checkDecodeGddr7Bound certHeadInk2Rtx5070TiBandwidthSpec = true ∧
      checkDecodeGddr7Bound certHeadInk2Rtx5060TiBandwidthSpec = true := by
  decide

/-- Exact GDDR7 byte footprint of `Inkling-2-Mini`'s Planar `Q8_64` `unembed` (`codes + scales64`). -/
def ink2ExactUnembedBytes (vocab cols : Nat) : Nat :=
  vocab * cols + vocab * (cols / 64) * 4

/-- Exact GDDR7 byte footprint of `CertifiedHeadGpu` (`NVFP4` proxy + row bounds + `maxM` scratch). -/
def ink2CertHeadVramBytes (vocab cols maxM maxSuspects : Nat) : Nat :=
  let vTiles16 := (vocab + 15) / 16
  let vocabStride := vTiles16 * 16
  let n64 := cols / 64
  let nb16 := cols / 16
  let proxyWBytes := vTiles16 * n64 * 32 * 16
  let proxyScBytes := vTiles16 * n64 * 16 * 4
  let rowMetaBytes := vocab * 4 + vocab * 8 + cols * 8
  let scratchBytes :=
    maxM * (2 * nb16 * 8 + n64 * 8 + 4 + 8 + vocabStride * 4 + 32) + maxM * maxSuspects * 4
  proxyWBytes + proxyScBytes + rowMetaBytes + scratchBytes

/--
  Theorem 6A (Tiered `CertHead` Strictly Reduces 16GB GDDR7 Footprint by `> 200 MiB`):
  Demoting cold `unembed_q8_64` (`489,742,008 B` ≈ `467.05 MiB`) to Zero-Copy `DEVICEMAP`
  host memory while keeping the calibrated `NVFP4` proxy + scratch in GDDR7 reduces net
  GDDR7 consumption by `> 200 MiB` (`210.02 MiB` at `maxM = 9`, `204.17 MiB` at `maxM = 16`).
-/
theorem tiered_cert_head_saves_vram :
    ink2CertHeadVramBytes 200058 2304 9 certHeadMaxSuspectRows + 200 * 1024 * 1024 <
        ink2ExactUnembedBytes 200058 2304 ∧
      ink2CertHeadVramBytes 200058 2304 certHeadTileM certHeadMaxSuspectRows + 200 * 1024 * 1024 <
        ink2ExactUnembedBytes 200058 2304 := by
  decide

inductive ExactTableTier where
  | vram
  | hostPinnedDevicemap
  deriving Repr, DecidableEq

def evalTieredRow
    (tier : ExactTableTier)
    (vramEval pinnedEval : Nat → ScoredToken)
    (v : Nat) : ScoredToken :=
  match tier with
  | .vram => vramEval v
  | .hostPinnedDevicemap => pinnedEval v

theorem foldBest_congr_on_list
    (f g : Nat → ScoredToken)
    (acc : ScoredToken)
    (vs : List Nat)
    (hEq : ∀ v ∈ vs, f v = g v) :
    foldBest f acc vs = foldBest g acc vs := by
  induction vs generalizing acc with
  | nil => rfl
  | cons v rest ih =>
    simp only [foldBest]
    have hv : f v = g v := hEq v (List.Mem.head rest)
    rw [hv]
    exact ih (pickBest acc (g v)) (fun u hu => hEq u (List.Mem.tail v hu))

/--
  Theorem 6B (Memory-Tier Invariance of Stage 4 Exact Verification — `0-ULP` Equivalence):
  Whenever the Zero-Copy `DEVICEMAP` host-pinned `Q8_64` planes hold bit-identical bytes to
  the original GDDR7 `Q8_64` planes (`∀ v ∈ fullVocab, pinnedEval v = vramEval v`), executing
  Stage 4 (`stage4Execute`, including its Graph-safe overflow fallback) against `DEVICEMAP`
  produces the exact same `0-ULP` lowest-ID winner as full-VRAM dense evaluation!
-/
theorem tiered_exact_verify_0ulp_equiv
    (vramEval pinnedEval : Nat → ScoredToken)
    (fullVocab suspects : List Nat)
    (vStar maxSuspectCap : Nat)
    (hSeedMem : vStar ∈ fullVocab)
    (hSub : ∀ v ∈ suspects, v ∈ fullVocab)
    (hBitEq : ∀ v ∈ fullVocab, pinnedEval v = vramEval v)
    (hSoundKeep : ∀ v ∈ fullVocab, (vramEval v).score ≥ (vramEval vStar).score → v ∈ suspects) :
    let evalPinned := evalTieredRow .hostPinnedDevicemap vramEval pinnedEval
    stage4Execute evalPinned (evalPinned vStar) fullVocab suspects maxSuspectCap =
      foldBest vramEval (vramEval vStar) fullVocab := by
  intro evalPinned
  have hEqSeed : evalPinned vStar = vramEval vStar := hBitEq vStar hSeedMem
  unfold stage4Execute
  split
  · rw [hEqSeed]
    rw [foldBest_congr_on_list evalPinned vramEval (vramEval vStar) suspects
      (fun v hv => hBitEq v (hSub v hv))]
    exact certified_lex_argmax_eq_full_exact vramEval fullVocab suspects vStar
      hSeedMem hSub hSoundKeep
  · rw [hEqSeed]
    exact foldBest_congr_on_list evalPinned vramEval (vramEval vStar) fullVocab hBitEq

-- ============================================================================
-- 7. Issue `#806`: `AllowBitset`-Aware Masked `CertHead` Soundness & Budget
-- ============================================================================

/-- Eligible vocabulary subset (`allow[v] && v != forbid_id`). -/
def eligibleVocab (fullVocab : List Nat) (eligible : Nat → Bool) : List Nat :=
  fullVocab.filter eligible

/--
  Theorem 7A (Masked `CertHead` Eligible-Set Exact `0-ULP` Argmax Preservation, Issue `#806`):
  Suppose:
  1. `vStar` is an eligible seed (`vStar ∈ fullVocab ∧ eligible vStar = true`) — NEVER an
     unconditional disallowed fallback ID `0`/`1`.
  2. Every suspect row in `suspects` is in `fullVocab` and eligible (`eligible v = true`).
  3. `upperBound v` is a sound upper bound for every eligible row (`(evalRow v).score ≤ upperBound v`).
  4. Stage 3 keeps every eligible row satisfying `upperBound v ≥ (evalRow vStar).score`
     (retaining exact ties `U == tau`).
  Then `stage4Execute` over `(eligibleVocab fullVocab eligible)` (both normal suspect verification
  and masked overflow full-vocab fallback) returns the **EXACT SAME `ScoredToken` (`score` AND
  lowest-ID `0-ULP` tie-break)** as full dense evaluation over `eligibleVocab fullVocab eligible`!
-/
theorem masked_cert_head_preserves_eligible_argmax_806
    (evalRow : Nat → ScoredToken)
    (upperBound : Nat → Int)
    (eligible : Nat → Bool)
    (fullVocab suspects : List Nat)
    (vStar maxSuspectCap : Nat)
    (hSeedMem : vStar ∈ fullVocab)
    (hSeedElig : eligible vStar = true)
    (hSusSub : ∀ v ∈ suspects, v ∈ fullVocab)
    (hSusElig : ∀ v ∈ suspects, eligible v = true)
    (hUpperSound : ∀ v ∈ fullVocab, eligible v = true → (evalRow v).score ≤ upperBound v)
    (hPruneKeep :
      ∀ v ∈ fullVocab, eligible v = true → upperBound v ≥ (evalRow vStar).score → v ∈ suspects) :
    stage4Execute evalRow (evalRow vStar) (eligibleVocab fullVocab eligible) suspects maxSuspectCap =
      foldBest evalRow (evalRow vStar) (eligibleVocab fullVocab eligible) := by
  have hSeedInElig : vStar ∈ eligibleVocab fullVocab eligible :=
    List.mem_filter.mpr ⟨hSeedMem, hSeedElig⟩
  have hSusInElig : ∀ v ∈ suspects, v ∈ eligibleVocab fullVocab eligible := by
    intro v hv
    exact List.mem_filter.mpr ⟨hSusSub v hv, hSusElig v hv⟩
  have hSoundKeep :
      ∀ v ∈ eligibleVocab fullVocab eligible,
        (evalRow v).score ≥ (evalRow vStar).score → v ∈ suspects := by
    intro v hv hScoreGe
    rcases List.mem_filter.mp hv with ⟨hvFull, hvElig⟩
    have hUb := hUpperSound v hvFull hvElig
    have hUbGe : upperBound v ≥ (evalRow vStar).score := by omega
    exact hPruneKeep v hvFull hvElig hUbGe
  unfold stage4Execute
  split
  · exact certified_lex_argmax_eq_full_exact evalRow
      (eligibleVocab fullVocab eligible) suspects vStar hSeedInElig hSusInElig hSoundKeep
  · rfl

/--
  Theorem 7B (Why Unconditional Fixed Fallback Seed ID `0` Is Unsound Under `AllowBitset`):
  If token `0` is disallowed (`eligible 0 = false`) with higher score (`100`) than the true
  eligible winner `1` (`10`), seeding Stage 2 with row `0` raises `tau` to `100`, pruning row `1`
  and returning disallowed token `0` instead of eligible winner `1`.
-/
theorem masked_cert_head_fixed_seed_zero_unsound_806 :
    let evalRow : Nat → ScoredToken := fun v =>
      if v == 0 then { score := 100, id := 0 } else { score := 10, id := v }
    let eligible : Nat → Bool := fun v => v != 0
    let eligVocab := eligibleVocab [0, 1] eligible
    foldBest evalRow (evalRow 0) [] ≠ foldBest evalRow (evalRow 1) eligVocab := by
  decide

/--
  Theorem 7C (Lazy `read_logits()` Mask Snapshot Device Buffer Budget `<= 64 KiB`, Issue `#806`):
  For Qwen4's `248,320`-token vocabulary, `d_logits_dirty_allow_bitset` occupies `31,040 B`
  (`30.3125 KiB`), strictly below the `64 KiB` (`65,536 B`) additional VRAM budget.
-/
theorem masked_cert_head_snapshot_vram_budget_806 :
    (248320 / 8) = 31040 ∧ (248320 / 8) ≤ 65536 := by
  decide

-- ============================================================================
-- 8. Issue `#816`: Lossless `0-ULP` Top-K (`1 <= K <= 64`) Pigeonhole Soundness
-- ============================================================================

/-- Maximum supported lossless Top-K shortlist width (`1 <= K <= 64`). -/
def certHeadTopKMax : Nat := 64

/-- Number of elements in `vs` that strictly beat `target` under `lexBeats`. -/
def countLexBeating (evalRow : Nat → ScoredToken) (target : ScoredToken) : List Nat → Nat
  | [] => 0
  | u :: us => (if lexBeats (evalRow u) target then 1 else 0) + countLexBeating evalRow target us

/-- A token `v ∈ fullVocab` belongs to the exact Top-`k` iff fewer than `k` rows beat it. -/
def inTrueTopK (evalRow : Nat → ScoredToken) (fullVocab : List Nat) (k : Nat) (v : Nat) : Prop :=
  v ∈ fullVocab ∧ countLexBeating evalRow (evalRow v) fullVocab < k

private theorem countLexBeating_erase_ge
    (evalRow : Nat → ScoredToken) (target : ScoredToken) (s : Nat) (vs : List Nat)
    (hs : s ∈ vs) (hBeat : lexBeats (evalRow s) target = true) :
    countLexBeating evalRow target vs ≥
      1 + countLexBeating evalRow target (vs.erase s) := by
  induction vs with
  | nil => contradiction
  | cons u us ih =>
    simp only [List.erase_cons]
    by_cases heq : u == s
    · have hUs : u = s := eq_of_beq heq
      subst hUs
      simp only [beq_self_eq_true, ↓reduceIte, countLexBeating, hBeat]
      omega
    · have hNe : u ≠ s := fun h => heq (by subst h; simp)
      simp only [heq, Bool.false_eq_true, ↓reduceIte, countLexBeating]
      have hInTail : s ∈ us := by
        cases List.mem_cons.mp hs with
        | inl h => exact absurd h.symm hNe
        | inr h => exact h
      have hRec := ih hInTail
      omega

private theorem countLexBeating_ge_of_nodup_subset
    (evalRow : Nat → ScoredToken) (target : ScoredToken) :
    ∀ (seeds fullVocab : List Nat),
      seeds.Nodup →
      (∀ s ∈ seeds, s ∈ fullVocab) →
      (∀ s ∈ seeds, lexBeats (evalRow s) target = true) →
      countLexBeating evalRow target fullVocab ≥ seeds.length
  | [], _, _, _, _ => by simp
  | s :: rest, fullVocab, hNodup, hSub, hAllBeat => by
    have hNodupCons := List.nodup_cons.mp hNodup
    have hNotMem : s ∉ rest := hNodupCons.1
    have hRestNodup : rest.Nodup := hNodupCons.2
    have hSinFull : s ∈ fullVocab := hSub s (List.Mem.head rest)
    have hSBeat : lexBeats (evalRow s) target = true := hAllBeat s (List.Mem.head rest)
    have hEraseStep := countLexBeating_erase_ge evalRow target s fullVocab hSinFull hSBeat
    have hRestSub : ∀ r ∈ rest, r ∈ fullVocab.erase s := by
      intro r hr
      have hrFull : r ∈ fullVocab := hSub r (List.Mem.tail s hr)
      have hNe : r ≠ s := fun h => hNotMem (h ▸ hr)
      exact (List.mem_erase_of_ne hNe).mpr hrFull
    have hRestBeat : ∀ r ∈ rest, lexBeats (evalRow r) target = true :=
      fun r hr => hAllBeat r (List.Mem.tail s hr)
    have ih :=
      countLexBeating_ge_of_nodup_subset evalRow target rest (fullVocab.erase s)
        hRestNodup hRestSub hRestBeat
    simp only [List.length_cons]
    omega

/--
  Theorem 8A (Pigeonhole Principle Top-K Threshold Soundness, Issue `#816`):
  Suppose `seeds ⊆ fullVocab` are `Nodup` (mutually distinct) with `seeds.length ≥ k` and every
  seed `s ∈ seeds` has exact score `≥ tau` (e.g. `tau` is the `k`-th highest exact score among
  `M_seed ≥ k` distinct seed evaluations). Suppose `upperBound v ≥ (evalRow v).score` for all
  `v ∈ fullVocab` (outward-rounded Cauchy-Schwarz upper bound).
  Then EVERY true Top-`k` element `v` (`inTrueTopK evalRow fullVocab k v`) MUST satisfy
  `upperBound v ≥ tau` and therefore survives Stage 2 pruning (`!(U < tau)`)!
-/
theorem pigeonhole_topk_threshold_sound_816
    (evalRow : Nat → ScoredToken)
    (upperBound : Nat → Int)
    (seeds fullVocab : List Nat)
    (k : Nat)
    (tau : Int)
    (hDistinct : seeds.Nodup)
    (hLenGe : seeds.length ≥ k)
    (hSeedsSub : ∀ s ∈ seeds, s ∈ fullVocab)
    (hSeedsGeTau : ∀ s ∈ seeds, (evalRow s).score ≥ tau)
    (hUpperSound : ∀ v ∈ fullVocab, (evalRow v).score ≤ upperBound v)
    (v : Nat)
    (hTopK : inTrueTopK evalRow fullVocab k v) :
    upperBound v ≥ tau := by
  rcases hTopK with ⟨hvFull, hvLtK⟩
  have hvUb := hUpperSound v hvFull
  by_cases hScoreGe : (evalRow v).score ≥ tau
  · omega
  · exfalso
    have hAllBeat : ∀ s ∈ seeds, lexBeats (evalRow s) (evalRow v) = true := by
      intro s hs
      have hsGe := hSeedsGeTau s hs
      have hGt : (evalRow s).score > (evalRow v).score := by omega
      unfold lexBeats
      simp [hGt]
    have hGe :=
      countLexBeating_ge_of_nodup_subset evalRow (evalRow v) seeds fullVocab
        hDistinct hSeedsSub hAllBeat
    omega

/--
  Theorem 8B (Top-K Lowest-Index Tie-Break Preservation Under Non-Strict Cutoff, Issue `#816`):
  If candidate `v` ties the `k`-th seed score (`(evalRow v).score = tau`), then regardless of
  whether `v.id < seed_k.id` (which beats `seed_k` under `lexBeats`), the outward-rounded
  upper bound satisfies `upperBound v ≥ tau`, so strict pruning (`U < tau`) NEVER drops `v`.
-/
theorem topk_lex_tiebreak_preserved_by_non_strict_cutoff_816
    (evalRow : Nat → ScoredToken)
    (upperBound : Nat → Int)
    (v : Nat)
    (tau : Int)
    (hTie : (evalRow v).score = tau)
    (hUpper : (evalRow v).score ≤ upperBound v) :
    ¬ (upperBound v < tau) := by
  omega

/--
  Theorem 8C (Top-K Certified LM Head Bounds & Scratch VRAM Budget, Issue `#816`):
  With `1 ≤ K ≤ 64` and `16` base CTA slots per token (`d_topk_cta [maxM, 16, 64] uint64_t`,
  reused across fused Stage 1.5 seed cutoff and adaptive `16..128`-CTA Stage 3 exact verification),
  total extra scratch is `128 KiB` (`M = 16`) or `512 KiB` (`M = 64`) with `0 B` additional
  weight VRAM.
-/
theorem topk_cert_head_scratch_budget_816 :
    certHeadTopKMax = 64 ∧
      (16 * 16 * certHeadTopKMax * 8 = 131072) ∧
      (64 * 16 * certHeadTopKMax * 8 = 524288) ∧
      (131072 ≤ 532480) ∧ (524288 ≤ 532480) := by
  decide

/--
  Theorem 9 (`qwen4_batch_cert_head_per_slot_mask_exact_897`, Issue `#897`):
  In a shared batch of `c` slots with `mPer > 0` rows per slot (`row = si * mPer + t`),
  each row `row` uniquely maps back to physical slot index `row / mPer = si` and local offset
  `row % mPer = t`. Therefore applying slot `si`'s `(forbid_id, allow_bitset)` over contiguous
  rows `[si * mPer, (si + 1) * mPer)` covers every row of slot `si` with zero cross-slot overlap.
-/
theorem qwen4_batch_cert_head_per_slot_mask_exact_897
    (si sj mPer t u : Nat)
    (hm : 0 < mPer)
    (ht : t < mPer)
    (hu : u < mPer) :
    (si * mPer + t) / mPer = si ∧
    (si * mPer + t) % mPer = t ∧
    (si ≠ sj → si * mPer + t ≠ sj * mPer + u) := by
  have hDiv : (si * mPer + t) / mPer = si := by
    rw [Nat.mul_comm, Nat.mul_add_div hm, Nat.div_eq_of_lt ht, Nat.add_zero]
  have hMod : (si * mPer + t) % mPer = t := by
    rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt ht]
  refine ⟨hDiv, hMod, ?_⟩
  intro hNe hEq
  have hDivJ : (sj * mPer + u) / mPer = sj := by
    rw [Nat.mul_comm, Nat.mul_add_div hm, Nat.div_eq_of_lt hu, Nat.add_zero]
  have hSame : si = sj := by
    calc
      si = (si * mPer + t) / mPer := hDiv.symm
      _ = (sj * mPer + u) / mPer := by rw [hEq]
      _ = sj := hDivJ
  exact hNe hSame

-- ============================================================================
-- 10. Issue `#1237`: Strict-Monotone Softcap Invariance (`argmax` & `Top-K`)
-- ============================================================================

/--
  Helper: Any strictly monotone increasing map `f : Int → Int` (modeling
  `softcap(z) = S * tanh((m * z) / S)` with `S = 20.0 > 0, m = 0.196116... > 0`)
  preserves `lexBeats` including lowest-index tie-breaking.
-/
theorem strict_monotone_preserves_lexBeats
    (f : Int → Int)
    (hMono : ∀ a b, a < b → f a < f b)
    (a b : ScoredToken) :
    lexBeats { score := f a.score, id := a.id } { score := f b.score, id := b.id } =
      lexBeats a b := by
  have hGt : (f a.score > f b.score) ↔ (a.score > b.score) := by
    constructor
    · intro h
      by_cases hlt : b.score < a.score
      · exact hlt
      · by_cases heq : a.score = b.score
        · rw [heq] at h; omega
        · have hlt' : a.score < b.score := by omega
          have hf := hMono a.score b.score hlt'
          omega
    · intro h
      exact hMono b.score a.score h
  have hEq : (f a.score = f b.score) ↔ (a.score = b.score) := by
    constructor
    · intro h
      by_cases hlt : a.score < b.score
      · have hf := hMono a.score b.score hlt; omega
      · by_cases hgt : b.score < a.score
        · have hf := hMono b.score a.score hgt; omega
        · omega
    · intro h
      rw [h]
  have hBeq : (f a.score == f b.score) = (a.score == b.score) :=
    Bool.eq_iff_iff.mpr (by simpa [beq_iff_eq] using hEq)
  unfold lexBeats
  simp [hGt, hBeq]

/--
  Theorem 10A (`strict_monotone_preserves_lex_argmax`, Issue `#1237`):
  Applying any strictly monotone increasing transformation `f` to every row's raw logit
  preserves the exact winning token ID selected by `foldBest` (including lowest-index ties).
-/
theorem strict_monotone_preserves_lex_argmax
    (f : Int → Int)
    (hMono : ∀ a b, a < b → f a < f b)
    (evalRow : Nat → ScoredToken)
    (init : ScoredToken)
    (vs : List Nat) :
    let liftTok : ScoredToken → ScoredToken := fun t => { score := f t.score, id := t.id }
    let evalF : Nat → ScoredToken := fun v => liftTok (evalRow v)
    (foldBest evalF (liftTok init) vs).id = (foldBest evalRow init vs).id := by
  induction vs generalizing init with
  | nil => rfl
  | cons v rest ih =>
    simp only [foldBest]
    have hPick :
        pickBest { score := f init.score, id := init.id }
          { score := f (evalRow v).score, id := (evalRow v).id } =
        { score := f (pickBest init (evalRow v)).score, id := (pickBest init (evalRow v)).id } := by
      unfold pickBest
      rw [strict_monotone_preserves_lexBeats f hMono (evalRow v) init]
      cases lexBeats (evalRow v) init <;> rfl
    dsimp only at ih ⊢
    rw [hPick]
    exact ih (pickBest init (evalRow v))

/--
  Theorem 10B (`strict_monotone_preserves_topK`, Issue `#1237`):
  Applying any strictly monotone increasing transformation `f` to every row's raw logit
  preserves exact `countLexBeating` and exact Top-`k` membership (`inTrueTopK`) for all `k`.
-/
theorem strict_monotone_preserves_topK
    (f : Int → Int)
    (hMono : ∀ a b, a < b → f a < f b)
    (evalRow : Nat → ScoredToken)
    (fullVocab : List Nat)
    (k v : Nat) :
    let evalF : Nat → ScoredToken := fun u => { score := f (evalRow u).score, id := (evalRow u).id }
    countLexBeating evalF (evalF v) fullVocab = countLexBeating evalRow (evalRow v) fullVocab ∧
    (inTrueTopK evalF fullVocab k v ↔ inTrueTopK evalRow fullVocab k v) := by
  have hCnt :
      ∀ (ws : List Nat),
        countLexBeating (fun u => { score := f (evalRow u).score, id := (evalRow u).id })
          { score := f (evalRow v).score, id := (evalRow v).id } ws =
        countLexBeating evalRow (evalRow v) ws := by
    intro ws
    induction ws with
    | nil => rfl
    | cons u us ih =>
      simp only [countLexBeating, strict_monotone_preserves_lexBeats f hMono (evalRow u) (evalRow v), ih]
  have hAll := hCnt fullVocab
  exact ⟨hAll, by unfold inTrueTopK; dsimp only; rw [hAll]⟩

-- ============================================================================
-- 11. Analytical `min_p` Cutoff Certification (`Issue #1388`, `basalt#4079` clean-room)
-- ============================================================================

/--
  Theorem 11A (`min_p_pruned_row_cannot_survive`, Issue `#1388`):
  In `min_p` sampling (`p_v >= min_p * p_max ⟺ z_v >= z_max + T * ln(min_p) = z_max - Δ`),
  let `z_seed_max <= z_max` be the exact maximum logit over the evaluated seed rows and let
  `U(v) >= z_v` be the outward-rounded Cauchy-Schwarz upper bound for vocabulary row `v`.
  Whenever `U(v) < z_seed_max - Δ`, row `v` strictly satisfies `z_v < z_max - Δ` and can NEVER
  enter the `min_p` survival set.
-/
theorem min_p_pruned_row_cannot_survive
    (z_v U_v z_seed_max z_max delta : Int)
    (hUpper : z_v ≤ U_v)
    (hSeedLeMax : z_seed_max ≤ z_max)
    (hPruned : U_v < z_seed_max - delta) :
    z_v < z_max - delta := by
  omega

/--
  Theorem 11B (`min_p_outward_cutoff_sound`, Issue `#1388`):
  When CUDA computes an outward-rounded downward threshold `tau_minp <= z_seed_max - delta`,
  pruning any row with `U_v < tau_minp` guarantees `z_v < z_max - delta` (zero false pruning).
-/
theorem min_p_outward_cutoff_sound
    (z_v U_v tau_minp z_seed_max z_max delta : Int)
    (hUpper : z_v ≤ U_v)
    (hTauLe : tau_minp ≤ z_seed_max - delta)
    (hSeedLeMax : z_seed_max ≤ z_max)
    (hPruned : U_v < tau_minp) :
    z_v < z_max - delta := by
  omega

/--
  Theorem 11C (`min_p_survival_set_exact`, Issue `#1388`):
  Contrapositive completeness: every vocabulary row `v` that survives the true `min_p`
  threshold (`z_max - delta <= z_v`) MUST pass the outward-rounded Cauchy-Schwarz pruning
  filter (`tau_minp <= U_v`), guaranteeing `0-ULP` identical `min_p` survival sets.
-/
theorem min_p_survival_set_exact
    (z_v U_v tau_minp z_seed_max z_max delta : Int)
    (hUpper : z_v ≤ U_v)
    (hTauLe : tau_minp ≤ z_seed_max - delta)
    (hSeedLeMax : z_seed_max ≤ z_max)
    (hSurvives : z_max - delta ≤ z_v) :
    tau_minp ≤ U_v := by
  omega

end LeanSonic.Proofs.CertifiedHead
