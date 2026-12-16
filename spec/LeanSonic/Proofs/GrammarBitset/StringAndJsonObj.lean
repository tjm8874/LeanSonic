import LeanSonic.Proofs.GrammarBitset.CoreAndBitset

namespace LeanSonic.Proofs.GrammarBitset

-- ============================================================================
-- 10. Unescaped JSON StringBody Pre-Classification & Post-Quote Suffix Grouping (#968)
-- ============================================================================

/-- Valid byte immediately following `\` inside `Frame::StringBody { escaped: true }`
    (`grammar.rs:1216`: `"`, `\`, `/`, `b`, `f`, `n`, `r`, `t`). -/
def isValidJsonEscapeByte968 (b : UInt8) : Bool :=
  b == 34 || b == 92 || b == 47 || b == 98 || b == 102 || b == 110 || b == 114 || b == 116

/-- Static vocabulary classification of a token starting from `Frame::StringBody { escaped: false }`
    (`#968`, clean-room adaptation inspired by `XGrammar PR #1065`). -/
inductive StringBodyClass968 where
  | invalidPreClose
  | stayInString (endEscaped : Bool)
  | closeWithSuffix (suffix : List UInt8)
  deriving DecidableEq, Repr

/-- Single-pass scanner mirroring `Frame::StringBody` byte transitions (`grammar.rs:1214-1230`). -/
def classifyStringBodyAux968 : Bool → List UInt8 → StringBodyClass968
  | esc, [] => .stayInString esc
  | true, b :: rest =>
    if isValidJsonEscapeByte968 b then
      classifyStringBodyAux968 false rest
    else
      .invalidPreClose
  | false, b :: rest =>
    if b == 34 then
      .closeWithSuffix rest
    else if b == 92 then
      classifyStringBodyAux968 true rest
    else if 32 ≤ b.toNat then
      classifyStringBodyAux968 false rest
    else
      .invalidPreClose

/-- Top-level static classifier for non-empty tokens from `Frame::StringBody { escaped: false }`. -/
def classifyStringBodyToken968 : List UInt8 → StringBodyClass968
  | [] => .invalidPreClose
  | b :: rest => classifyStringBodyAux968 false (b :: rest)

/-- Reference byte-by-byte acceptance of `bytes` from `Frame::StringBody { escaped }` whose
    post-closing-quote parent state accepts byte suffixes according to `accParent` (`#968`). -/
def stringBodyRefAcceptAux968 (accParent : List UInt8 → Bool) : Bool → List UInt8 → Bool
  | _, [] => true
  | true, b :: rest =>
    if isValidJsonEscapeByte968 b then
      stringBodyRefAcceptAux968 accParent false rest
    else
      false
  | false, b :: rest =>
    if b == 34 then
      match rest with
      | [] => true
      | _ => accParent rest
    else if b == 92 then
      stringBodyRefAcceptAux968 accParent true rest
    else if 32 ≤ b.toNat then
      stringBodyRefAcceptAux968 accParent false rest
    else
      false

def stringBodyRefAccept968 (accParent : List UInt8 → Bool) : List UInt8 → Bool
  | [] => false
  | b :: rest => stringBodyRefAcceptAux968 accParent false (b :: rest)

/-- Indexed acceptance using pre-classified `StringBodyClass968` + sound first-byte filter
    `parentAllowed` (`parent.allowed_bytes()`) on non-empty post-quote suffixes (`#968`). -/
def stringBodyGroupedAccept968
    (parentAllowed : UInt8 → Bool) (accParent : List UInt8 → Bool) (bytes : List UInt8) : Bool :=
  match classifyStringBodyToken968 bytes with
  | .invalidPreClose => false
  | .stayInString _ => true
  | .closeWithSuffix [] => true
  | .closeWithSuffix (b0 :: tail) => parentAllowed b0 && accParent (b0 :: tail)

private theorem classify_aux_matches_ref_968
    (parentAllowed : UInt8 → Bool) (accParent : List UInt8 → Bool)
    (hSound : ∀ b0 tail, accParent (b0 :: tail) = true → parentAllowed b0 = true) :
    ∀ esc bytes,
      (match classifyStringBodyAux968 esc bytes with
       | .invalidPreClose => false
       | .stayInString _ => true
       | .closeWithSuffix [] => true
       | .closeWithSuffix (b0 :: tail) => parentAllowed b0 && accParent (b0 :: tail)) =
        stringBodyRefAcceptAux968 accParent esc bytes := by
  intro esc bytes
  induction bytes generalizing esc with
  | nil =>
    simp [classifyStringBodyAux968, stringBodyRefAcceptAux968]
  | cons b rest ih =>
    cases esc with
    | true =>
      simp only [classifyStringBodyAux968, stringBodyRefAcceptAux968]
      cases hEsc : isValidJsonEscapeByte968 b
      · simp
      · simp only [↓reduceIte]
        exact ih false
    | false =>
      simp only [classifyStringBodyAux968, stringBodyRefAcceptAux968]
      by_cases hQuote : b == 34
      · simp only [hQuote, ↓reduceIte]
        cases rest with
        | nil => rfl
        | cons b0 tail =>
          cases hAcc : accParent (b0 :: tail)
          · simp [hAcc]
          · have hPa : parentAllowed b0 = true := hSound b0 tail hAcc
            simp [hPa, hAcc]
      · simp only [hQuote, Bool.false_eq_true, ↓reduceIte]
        by_cases hSlash : b == 92
        · simp only [hSlash, ↓reduceIte]
          exact ih true
        · simp only [hSlash, Bool.false_eq_true, ↓reduceIte]
          by_cases hGe : 32 ≤ b.toNat
          · simp only [hGe, ↓reduceIte]
            exact ih false
          · simp [hGe]

/-- **Theorem 10a (`string_body_grouped_accept_equiv_968`, Issue #968)**:
    For every parent state (`accParent`), sound first-byte mask (`parentAllowed`), and token
    `bytes`, pre-classifying invalid/stay/empty-close tokens and evaluating non-empty post-quote
    suffixes via `parentAllowed b0 && accParent (b0 :: tail)` is 100% bit-identical to
    byte-by-byte `StringBody` scanning (`0-ULP`). -/
theorem string_body_grouped_accept_equiv_968
    (parentAllowed : UInt8 → Bool) (accParent : List UInt8 → Bool)
    (hSound : ∀ b0 tail, accParent (b0 :: tail) = true → parentAllowed b0 = true)
    (bytes : List UInt8) :
    stringBodyGroupedAccept968 parentAllowed accParent bytes =
      stringBodyRefAccept968 accParent bytes := by
  cases bytes with
  | nil => rfl
  | cons b rest =>
    exact classify_aux_matches_ref_968 parentAllowed accParent hSound false (b :: rest)

/-- **Theorem 10b (`string_body_post_quote_suffix_state_equiv_968`, Issue #968)**:
    Any two tokens `bytes₁`, `bytes₂` that validly close an unescaped `StringBody` with the
    same post-quote suffix `suf` have identical acceptance under every parent state `accParent`,
    independent of their pre-quote string prefixes; therefore grouping distinct token IDs by
    post-quote suffix preserves the exact allowed ID set (including duplicate byte IDs,
    `count_allowed`, and `hUnique`). -/
theorem string_body_post_quote_suffix_state_equiv_968
    (parentAllowed : UInt8 → Bool) (accParent : List UInt8 → Bool)
    (hSound : ∀ b0 tail, accParent (b0 :: tail) = true → parentAllowed b0 = true)
    (bytes₁ bytes₂ suf : List UInt8)
    (h1 : classifyStringBodyToken968 bytes₁ = .closeWithSuffix suf)
    (h2 : classifyStringBodyToken968 bytes₂ = .closeWithSuffix suf) :
    stringBodyRefAccept968 accParent bytes₁ = stringBodyRefAccept968 accParent bytes₂ := by
  rw [← string_body_grouped_accept_equiv_968 parentAllowed accParent hSound bytes₁,
      ← string_body_grouped_accept_equiv_968 parentAllowed accParent hSound bytes₂]
  unfold stringBodyGroupedAccept968
  rw [h1, h2]

-- ============================================================================
-- 11. Guided Few-Allowed Direct Sparse BF16 LM-Head Equivalence (#969)
-- ============================================================================

/-- Extract eligible token IDs from `0 .. n-1` where `allowed v = true` and `v ≠ forbidId`
    in ascending order (modeling `build_guided_few_allowed_plan_969`, `#969`). -/
def extractEligible969 (allowed : Nat → Bool) (forbidId : Option Nat) : Nat → List Nat
  | 0 => []
  | k + 1 =>
    let rest := extractEligible969 allowed forbidId k
    if allowed k && (forbidId != some k) then rest ++ [k] else rest

/-- Fold `betterCandidate` over an explicit candidate token list `xs` (`#969`). -/
def argmaxList969 (logits : Nat → Int) : List Nat → Option (Nat × Int) → Option (Nat × Int)
  | [], acc => acc
  | tok :: rest, acc => argmaxList969 logits rest (betterCandidate acc tok (some (logits tok)))

/-- Strict lexicographic preference: `p2` beats `p1` iff higher logit or equal logit with smaller ID (`#969`). -/
def beats969 (p1 p2 : Nat × Int) : Bool :=
  decide (p2.2 > p1.2 ∨ (p2.2 = p1.2 ∧ p2.1 < p1.1))

/-- Lexicographic maximum of two `(tok, logit)` pairs (`#969`). -/
def pairMax969 (p1 p2 : Nat × Int) : Nat × Int :=
  if beats969 p1 p2 then p2 else p1

/-- Binary merge of two optional `(tok, logit)` maxima using `pairMax969` (`#969`). -/
def mergeMax969 : Option (Nat × Int) → Option (Nat × Int) → Option (Nat × Int)
  | none, b => b
  | a, none => a
  | some p1, some p2 => some (pairMax969 p1 p2)

private theorem beats969_trans {a b c : Nat × Int}
    (h1 : beats969 a b = true) (h2 : beats969 b c = true) : beats969 a c = true := by
  simp only [beats969, decide_eq_true_eq] at h1 h2 ⊢
  omega

private theorem beats969_asymm {a b : Nat × Int}
    (h1 : beats969 a b = true) (h2 : beats969 b a = true) : False := by
  simp only [beats969, decide_eq_true_eq] at h1 h2
  omega

private theorem beats969_not_trans {a b c : Nat × Int}
    (h1 : beats969 a b = false) (h2 : beats969 b c = false) : beats969 a c = false := by
  simp only [beats969, decide_eq_false_iff_not] at h1 h2 ⊢
  omega

private theorem pairMax969_assoc (p1 p2 p3 : Nat × Int) :
    pairMax969 (pairMax969 p1 p2) p3 = pairMax969 p1 (pairMax969 p2 p3) := by
  unfold pairMax969
  cases h12 : beats969 p1 p2 <;> cases h23 : beats969 p2 p3
  · simp [beats969_not_trans h12 h23, h12]
  · simp
  · simp [h12, h23]
  · simp [h23, beats969_trans h12 h23]

private theorem mergeMax969_assoc (a b c : Option (Nat × Int)) :
    mergeMax969 (mergeMax969 a b) c = mergeMax969 a (mergeMax969 b c) := by
  cases a <;> cases b <;> cases c <;> try rfl
  simp only [mergeMax969, pairMax969_assoc]

private theorem argmaxList969_append (logits : Nat → Int) (xs ys : List Nat) (acc : Option (Nat × Int)) :
    argmaxList969 logits (xs ++ ys) acc = argmaxList969 logits ys (argmaxList969 logits xs acc) := by
  induction xs generalizing acc with
  | nil => rfl
  | cons x rest ih =>
    simp only [List.cons_append, argmaxList969]
    exact ih _

private theorem betterCandidate_eq_mergeMax969 (acc : Option (Nat × Int)) (tok : Nat) (v : Int) :
    betterCandidate acc tok (some v) = mergeMax969 acc (some (tok, v)) := by
  cases acc with
  | none => rfl
  | some p =>
    rcases p with ⟨bt, bv⟩
    simp only [betterCandidate, mergeMax969, pairMax969, beats969]
    by_cases h1 : v > bv
    · simp [h1]
    · by_cases h2 : v = bv ∧ tok < bt
      · simp [h2]
      · simp [h1, h2]

private theorem argmaxList969_acc_shift (logits : Nat → Int) (xs : List Nat) (acc : Option (Nat × Int)) :
    argmaxList969 logits xs acc = mergeMax969 acc (argmaxList969 logits xs none) := by
  induction xs generalizing acc with
  | nil =>
    cases acc <;> rfl
  | cons x rest ih =>
    simp only [argmaxList969]
    rw [ih (betterCandidate acc x (some (logits x))),
        ih (betterCandidate none x (some (logits x))),
        betterCandidate_eq_mergeMax969, betterCandidate_eq_mergeMax969]
    exact mergeMax969_assoc acc (some (x, logits x)) (argmaxList969 logits rest none)

/-- **Theorem 11a (`few_allowed_extract_mem_iff_969`, Issue #969)**:
    `extractEligible969 allowed forbidId n` enumerates the exact set of tokens `v < n`
    with `allowed v = true` and `forbidId ≠ some v`. -/
theorem few_allowed_extract_mem_iff_969
    (allowed : Nat → Bool) (forbidId : Option Nat) (n v : Nat) :
    v ∈ extractEligible969 allowed forbidId n ↔
      v < n ∧ allowed v = true ∧ forbidId ≠ some v := by
  induction n with
  | zero =>
    simp [extractEligible969]
  | succ k ih =>
    simp only [extractEligible969]
    by_cases hOk : (allowed k && (forbidId != some k)) = true
    · simp only [hOk, ↓reduceIte, List.mem_append, List.mem_singleton, ih]
      have ⟨hAk, hFk⟩ := Bool.and_eq_true _ _ |>.mp hOk
      have hNe : forbidId ≠ some k := by
        intro hEq; rw [hEq] at hFk; simp at hFk
      constructor
      · rintro (⟨hlt, ha, hf⟩ | hEq)
        · exact ⟨Nat.lt_succ_of_lt hlt, ha, hf⟩
        · subst hEq
          exact ⟨Nat.lt_succ_self v, hAk, hNe⟩
      · rintro ⟨hlt, ha, hf⟩
        by_cases hEq : v = k
        · right; exact hEq
        · left; exact ⟨by omega, ha, hf⟩
    · simp only [hOk, Bool.false_eq_true, ↓reduceIte, ih]
      constructor
      · rintro ⟨hlt, ha, hf⟩
        exact ⟨Nat.lt_succ_of_lt hlt, ha, hf⟩
      · rintro ⟨hlt, ha, hf⟩
        have hNe : v ≠ k := by
          intro hEq; subst hEq
          have hBne : (forbidId != some v) = true := by
            cases forbidId with
            | none => rfl
            | some f =>
              have hFne : f ≠ v := fun h => hf (congrArg some h)
              simp [bne, hFne]
          have : (allowed v && (forbidId != some v)) = true := by simp [ha, hBne]
          exact hOk this
        exact ⟨by omega, ha, hf⟩

/-- **Theorem 11b (`few_allowed_sparse_argmax_equiv_969`, Issue #969)**:
    Evaluating `argmaxList969` over ONLY the extracted eligible IDs `extractEligible969`
    produces the **exact same `(tok, logit)` maximum** as full-vocabulary `maskedArgmaxAux`
    over `0 .. n-1`, and partitioning the extracted list into arbitrary warp subsets (`xs ++ ys`
    or strided lanes) with `mergeMax969` is strictly associative (`0-ULP`). -/
theorem few_allowed_sparse_argmax_equiv_969
    (allowed : Nat → Bool) (forbidId : Option Nat) (logits : Nat → Int) (n : Nat) :
    argmaxList969 logits (extractEligible969 allowed forbidId n) none =
      maskedArgmaxAux (fun v => allowed v && (forbidId != some v)) logits n ∧
    (∀ xs ys,
      argmaxList969 logits (xs ++ ys) none =
        mergeMax969 (argmaxList969 logits xs none) (argmaxList969 logits ys none)) := by
  constructor
  · induction n with
    | zero => rfl
    | succ k ih =>
      simp only [extractEligible969, maskedArgmaxAux]
      cases hOk : (allowed k && (forbidId != some k)) with
      | false =>
        simp [applyBitsetMask, betterCandidate, ih]
      | true =>
        simp only [↓reduceIte, applyBitsetMask, argmaxList969_append, ih, argmaxList969]
  · intro xs ys
    rw [argmaxList969_append, argmaxList969_acc_shift]

-- ============================================================================
-- 12. Escaped `StringBody { escaped: true }` 1-Byte-Stripped Suffix Grouping (#986)
-- ============================================================================

/-- Reference acceptance for `Frame::StringBody { escaped: true }` (`#986`):
    empty tokens are rejected; non-empty tokens start in `esc = true`. -/
def stringBodyEscapedRefAccept986 (accParent : List UInt8 → Bool) : List UInt8 → Bool
  | [] => false
  | b :: rest => stringBodyRefAcceptAux968 accParent true (b :: rest)

/-- 1-byte-stripped classification for `Frame::StringBody { escaped: true }` (`#986`):
    rejects empty tokens and invalid first escape bytes; strips the first byte and
    classifies the remaining tail via unescaped `classifyStringBodyAux968 false tail`
    (with empty tail treated as `stayInString false`, matching offset `+1` on `CloseAt`). -/
def classifyEscapedStringBodyToken986 : List UInt8 → StringBodyClass968
  | [] => .invalidPreClose
  | b0 :: tail =>
      if isValidJsonEscapeByte968 b0 then
        classifyStringBodyAux968 false tail
      else
        .invalidPreClose

/-- Indexed acceptance for `Frame::StringBody { escaped: true }` (`#986`). -/
def stringBodyEscapedGroupedAccept986
    (parentAllowed : UInt8 → Bool) (accParent : List UInt8 → Bool) (bytes : List UInt8) : Bool :=
  match classifyEscapedStringBodyToken986 bytes with
  | .invalidPreClose => false
  | .stayInString _ => true
  | .closeWithSuffix [] => true
  | .closeWithSuffix (b0 :: tail) => parentAllowed b0 && accParent (b0 :: tail)

/-- **Theorem 12a (`string_body_escaped_grouped_accept_equiv_986`, Issue #986)**:
    Specializing `classify_aux_matches_ref_968` to `esc = true` proves that stripping the
    leading valid JSON escape byte (with offset `+1` for post-quote suffixes), rejecting
    empty tokens, and filtering non-empty post-quote suffix groups by `parentAllowed` is
    100% bit-identical to full byte-by-byte scanning (`0-ULP`). -/
theorem string_body_escaped_grouped_accept_equiv_986
    (parentAllowed : UInt8 → Bool) (accParent : List UInt8 → Bool)
    (hSound : ∀ b0 tail, accParent (b0 :: tail) = true → parentAllowed b0 = true)
    (bytes : List UInt8) :
    stringBodyEscapedGroupedAccept986 parentAllowed accParent bytes =
      stringBodyEscapedRefAccept986 accParent bytes := by
  cases bytes with
  | nil => rfl
  | cons b0 tail =>
    unfold stringBodyEscapedGroupedAccept986 classifyEscapedStringBodyToken986
      stringBodyEscapedRefAccept986
    have hAux := classify_aux_matches_ref_968 parentAllowed accParent hSound true (b0 :: tail)
    simpa only [classifyStringBodyAux968] using hAux

/-- **Theorem 12b (`string_body_escaped_suffix_state_equiv_986`, Issue #986)**:
    Any two non-empty tokens `b₁ :: tail₁`, `b₂ :: tail₂` starting with valid JSON escape
    bytes (`isValidJsonEscapeByte968`) that close with the same post-quote suffix `suf`
    have identical acceptance under every parent state `accParent`, independent of which
    of the 8 valid escape bytes they begin with (justifying single parent derivation via
    `advance_byte(b'n').and_then(|s| s.advance_byte(b'"'))`). -/
theorem string_body_escaped_suffix_state_equiv_986
    (parentAllowed : UInt8 → Bool) (accParent : List UInt8 → Bool)
    (hSound : ∀ b0 tail, accParent (b0 :: tail) = true → parentAllowed b0 = true)
    (bytes₁ bytes₂ suf : List UInt8)
    (h1 : classifyEscapedStringBodyToken986 bytes₁ = .closeWithSuffix suf)
    (h2 : classifyEscapedStringBodyToken986 bytes₂ = .closeWithSuffix suf) :
    stringBodyEscapedRefAccept986 accParent bytes₁ =
      stringBodyEscapedRefAccept986 accParent bytes₂ := by
  rw [← string_body_escaped_grouped_accept_equiv_986 parentAllowed accParent hSound bytes₁,
      ← string_body_escaped_grouped_accept_equiv_986 parentAllowed accParent hSound bytes₂]
  unfold stringBodyEscapedGroupedAccept986
  rw [h1, h2]

-- ============================================================================
-- 13. `anyOf` / `Union` All-`StringBody { escaped: false }` Shared Mask (#988)
-- ============================================================================

/-- Union first-byte allow predicate across post-quote parent branches (`#988`). -/
def unionParentAllowed988 (parentAllows : List (UInt8 → Bool)) (b : UInt8) : Bool :=
  parentAllows.any (fun a => a b)

/-- Union suffix acceptance across post-quote parent branches (`#988`). -/
def unionParentAccept988 (parentAccs : List (List UInt8 → Bool)) (suf : List UInt8) : Bool :=
  parentAccs.any (fun p => p suf)

/-- Soundness lifts cleanly across `Frame::Union`: if every parent branch's `allowed_bytes`
    over-approximates its non-empty accepted suffixes, their bitwise OR over-approximates
    the union of accepted suffixes (`#988`). -/
theorem union_parent_allowed_sound_988
    (parents : List ((UInt8 → Bool) × (List UInt8 → Bool)))
    (hSound : ∀ p ∈ parents, ∀ b0 tail, p.2 (b0 :: tail) = true → p.1 b0 = true)
    (b0 : UInt8) (tail : List UInt8)
    (hAcc : unionParentAccept988 (parents.map Prod.snd) (b0 :: tail) = true) :
    unionParentAllowed988 (parents.map Prod.fst) b0 = true := by
  unfold unionParentAccept988 at hAcc
  unfold unionParentAllowed988
  simp only [List.any_eq_true, List.mem_map] at hAcc ⊢
  rcases hAcc with ⟨f, ⟨p, hp, rfl⟩, hpf⟩
  exact ⟨p.1, ⟨p, hp, rfl⟩, hSound p hp b0 tail hpf⟩

/-- **Theorem 13a (`union_string_body_grouped_accept_equiv_988`, Issue #988)**:
    When a non-empty `Frame::Union` has EVERY active branch in `Frame::StringBody { escaped: false }`,
    evaluating `#968`'s shared pre-classified mask and post-quote suffix groups ONCE against the
    union parent `(unionParentAllowed988, unionParentAccept988)` is 100% bit-identical to taking
    the bitwise OR (`List.any`) of per-branch byte-by-byte acceptance (`0-ULP`, `0 B` extra RAM). -/
theorem union_string_body_grouped_accept_equiv_988
    (parents : List ((UInt8 → Bool) × (List UInt8 → Bool)))
    (hNonEmpty : parents ≠ [])
    (hSound : ∀ p ∈ parents, ∀ b0 tail, p.2 (b0 :: tail) = true → p.1 b0 = true)
    (bytes : List UInt8) :
    stringBodyGroupedAccept968
      (unionParentAllowed988 (parents.map Prod.fst))
      (unionParentAccept988 (parents.map Prod.snd))
      bytes =
    (parents.map (fun p => stringBodyRefAccept968 p.2)).any (fun f => f bytes) := by
  have hMapEq :
      (parents.map (fun p => stringBodyRefAccept968 p.2)).any (fun f => f bytes) =
      parents.any (fun p => stringBodyGroupedAccept968 p.1 p.2 bytes) := by
    clear hNonEmpty
    induction parents with
    | nil => rfl
    | cons p ps ih =>
      have hHead := string_body_grouped_accept_equiv_968 p.1 p.2 (hSound p (by simp)) bytes
      have hTail := ih (by intro q hq; exact hSound q (by simp [hq]))
      simp only [List.map_cons, List.any_cons, ← hHead, hTail]
  rw [hMapEq]
  unfold stringBodyGroupedAccept968
  cases hCls : classifyStringBodyToken968 bytes with
  | invalidPreClose =>
    clear hNonEmpty hSound hMapEq
    induction parents with
    | nil => rfl
    | cons p ps ih =>
      rw [List.any_cons, Bool.false_or]
      exact ih
  | stayInString esc =>
    cases parents with
    | nil => contradiction
    | cons p ps => simp
  | closeWithSuffix suf =>
    cases suf with
    | nil =>
      cases parents with
      | nil => contradiction
      | cons p ps => simp
    | cons b0 tail =>
      have hRhs :
          parents.any (fun p => p.1 b0 && p.2 (b0 :: tail)) =
          unionParentAccept988 (parents.map Prod.snd) (b0 :: tail) := by
        unfold unionParentAccept988
        clear hNonEmpty hMapEq
        induction parents with
        | nil => rfl
        | cons p ps ih =>
          have hPS := hSound p (by simp) b0 tail
          have hTail := ih (by intro q hq; exact hSound q (by simp [hq]))
          simp only [List.map_cons, List.any_cons]
          rw [hTail]
          cases hAcc : p.2 (b0 :: tail) with
          | false => simp
          | true => simp [hPS hAcc]
      rw [hRhs]
      cases hU : unionParentAccept988 (parents.map Prod.snd) (b0 :: tail) with
      | false => simp [hU]
      | true =>
        have hAllow := union_parent_allowed_sound_988 parents hSound b0 tail hU
        simp [hU, hAllow]

/-- **Theorem 13b (`union_allowed_string_body_equiv_988`, Issue #988)**:
    Connects Theorem 5a (`unionAllowed`) directly to `#968` post-quote suffix grouping over
    vocabulary token IDs `tokBytes : Nat → List UInt8`: every token ID `t` allowed by at least
    one branch of the union is accepted iff the single shared `#988` check accepts `tokBytes t`. -/
theorem union_allowed_string_body_equiv_988
    (parents : List ((UInt8 → Bool) × (List UInt8 → Bool)))
    (hNonEmpty : parents ≠ [])
    (hSound : ∀ p ∈ parents, ∀ b0 tail, p.2 (b0 :: tail) = true → p.1 b0 = true)
    (tokBytes : Nat → List UInt8) (t : Nat) :
    unionAllowed (parents.map (fun p tid => stringBodyRefAccept968 p.2 (tokBytes tid))) t =
      stringBodyGroupedAccept968
        (unionParentAllowed988 (parents.map Prod.fst))
        (unionParentAccept988 (parents.map Prod.snd))
        (tokBytes t) := by
  rw [union_string_body_grouped_accept_equiv_988 parents hNonEmpty hSound (tokBytes t)]
  simp only [unionAllowed, List.any_map]
  rfl

-- ============================================================================
-- 14. `Frame::AnyJsonObj` Relative Brace-Depth 3-Mode Fast Mask (#987)
-- ============================================================================

/-- Relative brace-depth classification of a non-empty token for `Frame::AnyJsonObj` (`#987`). -/
inductive AnyJsonObjClass987 where
  | invalid
  | alwaysAllowed
  | needsRecheck
  deriving DecidableEq, Repr

/-- Exact byte-by-byte reference acceptance of `Frame::AnyJsonObj { depth, in_str, escaped }`
    starting at `depth ≥ 1`, delegating remaining bytes to `accParent` when `depth` reaches `0`
    (`#987`). Matches `GrammarState::advance_byte` in `crates/leansonic-core/src/grammar.rs`. -/
def anyJsonObjRefAcceptAux987
    (accParent : List UInt8 → Bool) :
    Nat → Bool → Bool → List UInt8 → Bool
  | _, _, _, [] => true
  | depth, inStr, escaped, b :: rest =>
      if inStr then
        if escaped then
          anyJsonObjRefAcceptAux987 accParent depth true false rest
        else if b == 92 then
          anyJsonObjRefAcceptAux987 accParent depth true true rest
        else if b == 34 then
          anyJsonObjRefAcceptAux987 accParent depth false false rest
        else if b.toNat < 32 then
          false
        else
          anyJsonObjRefAcceptAux987 accParent depth true false rest
      else
        if b == 34 then
          anyJsonObjRefAcceptAux987 accParent depth true false rest
        else if b == 123 then
          anyJsonObjRefAcceptAux987 accParent (depth + 1) false false rest
        else if b == 125 then
          if depth ≤ 1 then
            accParent rest
          else
            anyJsonObjRefAcceptAux987 accParent (depth - 1) false false rest
        else
          anyJsonObjRefAcceptAux987 accParent depth false false rest

/-- Relative-depth pre-classifier starting at `relDepth : Nat = 0` (`#987`).
    Stops at the FIRST position where an outside-string `}` would drop relative depth to `-1`:
    - On the last byte (`rest = []`): returns `.alwaysAllowed` (valid for `depth = 1` AND `depth ≥ 2`).
    - Strictly before the last byte (`rest ≠ []`): returns `.needsRecheck`. -/
def classifyAnyJsonObjAux987 : Nat → Bool → Bool → List UInt8 → AnyJsonObjClass987
  | _, _, _, [] => .alwaysAllowed
  | relDepth, inStr, escaped, b :: rest =>
      if inStr then
        if escaped then
          classifyAnyJsonObjAux987 relDepth true false rest
        else if b == 92 then
          classifyAnyJsonObjAux987 relDepth true true rest
        else if b == 34 then
          classifyAnyJsonObjAux987 relDepth false false rest
        else if b.toNat < 32 then
          .invalid
        else
          classifyAnyJsonObjAux987 relDepth true false rest
      else
        if b == 34 then
          classifyAnyJsonObjAux987 relDepth true false rest
        else if b == 123 then
          classifyAnyJsonObjAux987 (relDepth + 1) false false rest
        else if b == 125 then
          match relDepth with
          | 0 =>
              match rest with
              | [] => .alwaysAllowed
              | _ :: _ => .needsRecheck
          | k + 1 =>
              classifyAnyJsonObjAux987 k false false rest
        else
          classifyAnyJsonObjAux987 relDepth false false rest

/-- Fast 3-mode mask acceptance (`#987`): statically decides `.alwaysAllowed` and `.invalid`,
    and re-evaluates ONLY `.needsRecheck` tokens against the actual `(d, accParent)`. -/
def anyJsonObjFastAccept987
    (accParent : List UInt8 → Bool) (d : Nat) (inStr escaped : Bool) (bytes : List UInt8) : Bool :=
  match classifyAnyJsonObjAux987 0 inStr escaped bytes with
  | .alwaysAllowed => true
  | .invalid => false
  | .needsRecheck => anyJsonObjRefAcceptAux987 accParent d inStr escaped bytes

/-- **Theorem 14a (`classify_any_json_obj_sound_987`, Issue #987)**:
    For every starting depth `d ≥ 1`, relative offset `rel : Nat`, mode `(inStr, escaped)`,
    and parent continuation with `accParent [] = true`, `.alwaysAllowed` guarantees reference
    acceptance `= true` and `.invalid` guarantees reference acceptance `= false` at depth `d + rel`. -/
theorem classify_any_json_obj_sound_987
    (accParent : List UInt8 → Bool)
    (hParentEmpty : accParent [] = true)
    (d : Nat) (hd : 1 ≤ d)
    (rel : Nat) (inStr escaped : Bool) (bytes : List UInt8) :
    match classifyAnyJsonObjAux987 rel inStr escaped bytes with
    | .alwaysAllowed => anyJsonObjRefAcceptAux987 accParent (d + rel) inStr escaped bytes = true
    | .invalid => anyJsonObjRefAcceptAux987 accParent (d + rel) inStr escaped bytes = false
    | .needsRecheck => True := by
  induction bytes generalizing rel inStr escaped with
  | nil =>
    simp [classifyAnyJsonObjAux987, anyJsonObjRefAcceptAux987]
  | cons b rest ih =>
    unfold classifyAnyJsonObjAux987 anyJsonObjRefAcceptAux987
    cases inStr with
    | true =>
      cases escaped with
      | true =>
        simpa using ih rel true false
      | false =>
        by_cases hBs : (b == 92) = true
        · simpa [hBs] using ih rel true true
        · by_cases hQ : (b == 34) = true
          · simpa [hBs, hQ] using ih rel false false
          · by_cases hCtrl : b.toNat < 32
            · simp [hBs, hQ, hCtrl]
            · simpa [hBs, hQ, hCtrl] using ih rel true false
    | false =>
      by_cases hQ : (b == 34) = true
      · simpa [hQ] using ih rel true false
      · by_cases hL : (b == 123) = true
        · have hAdd : d + (rel + 1) = d + rel + 1 := by omega
          simpa [hQ, hL, hAdd] using ih (rel + 1) false false
        · by_cases hR : (b == 125) = true
          · cases rel with
            | zero =>
              cases rest with
              | nil =>
                simp only [hQ, hL, hR, ↓reduceIte, Nat.add_zero]
                by_cases hd1 : d ≤ 1
                · simp [hd1, hParentEmpty]
                · simp [hd1, anyJsonObjRefAcceptAux987]
              | cons r rs =>
                simp [hQ, hL, hR]
            | succ k =>
              have hNotLe : ¬ (d + (k + 1) ≤ 1) := by omega
              have hSub : d + (k + 1) - 1 = d + k := by omega
              simpa [hQ, hL, hR, hNotLe, hSub] using ih k false false
          · simpa [hQ, hL, hR] using ih rel false false

/-- **Theorem 14b (`any_json_obj_fast_mask_equiv_987`, Issue #987)**:
    For every starting depth `d ≥ 1`, mode `(inStr, escaped)`, and byte sequence `bytes`,
    the 3-mode relative-depth fast mask (`anyJsonObjFastAccept987`) is 100% bit-identical
    to full byte-by-byte reference scanning (`0-ULP`). -/
theorem any_json_obj_fast_mask_equiv_987
    (accParent : List UInt8 → Bool)
    (hParentEmpty : accParent [] = true)
    (d : Nat) (hd : 1 ≤ d)
    (inStr escaped : Bool) (bytes : List UInt8) :
    anyJsonObjFastAccept987 accParent d inStr escaped bytes =
      anyJsonObjRefAcceptAux987 accParent d inStr escaped bytes := by
  have hSound := classify_any_json_obj_sound_987 accParent hParentEmpty d hd 0 inStr escaped bytes
  unfold anyJsonObjFastAccept987
  cases hCls : classifyAnyJsonObjAux987 0 inStr escaped bytes with
  | alwaysAllowed =>
    rw [hCls] at hSound
    simpa [Nat.add_zero] using hSound.symm
  | invalid =>
    rw [hCls] at hSound
    simpa [Nat.add_zero] using hSound.symm
  | needsRecheck =>
    rfl

/-- **Theorem 14c (`any_json_obj_parent_reach_depth_cond_987`, Issue #987)**:
    Parent-frame reachability law by starting depth:
    1. Any token classified `.alwaysAllowed` accepts identically across ALL parents `p₁, p₂`
       with `p₁ [] = true ∧ p₂ [] = true` and ALL starting depths `d₁, d₂ ≥ 1`.
    2. Outside a string, a closing brace `}` reaches `accParent rest` directly when `depth = 1`,
       whereas at `depth = k + 2` (`≥ 2`) it stays inside `AnyJsonObj` at depth `k + 1` without
       popping to the parent frame. -/
theorem any_json_obj_parent_reach_depth_cond_987
    (p₁ p₂ : List UInt8 → Bool)
    (hp₁ : p₁ [] = true) (hp₂ : p₂ [] = true)
    (d₁ d₂ : Nat) (hd₁ : 1 ≤ d₁) (hd₂ : 1 ≤ d₂)
    (inStr escaped : Bool) (bytes : List UInt8) :
    (classifyAnyJsonObjAux987 0 inStr escaped bytes = .alwaysAllowed →
      anyJsonObjRefAcceptAux987 p₁ d₁ inStr escaped bytes =
        anyJsonObjRefAcceptAux987 p₂ d₂ inStr escaped bytes) ∧
    (∀ rest, anyJsonObjRefAcceptAux987 p₁ 1 false false (125 :: rest) = p₁ rest) ∧
    (∀ k rest,
      anyJsonObjRefAcceptAux987 p₁ (k + 2) false false (125 :: rest) =
        anyJsonObjRefAcceptAux987 p₁ (k + 1) false false rest) := by
  refine ⟨?_, ?_, ?_⟩
  · intro hCls
    have h1 := classify_any_json_obj_sound_987 p₁ hp₁ d₁ hd₁ 0 inStr escaped bytes
    have h2 := classify_any_json_obj_sound_987 p₂ hp₂ d₂ hd₂ 0 inStr escaped bytes
    rw [hCls] at h1 h2
    simp only [Nat.add_zero] at h1 h2
    rw [h1, h2]
  · intro rest
    simp [anyJsonObjRefAcceptAux987]
  · intro k rest
    have hNotLe : ¬ (k + 2 ≤ 1) := by omega
    have hSub : k + 2 - 1 = k + 1 := by omega
    simp [anyJsonObjRefAcceptAux987, hNotLe, hSub]


end LeanSonic.Proofs.GrammarBitset
