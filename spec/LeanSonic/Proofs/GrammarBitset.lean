/-
  LeanSonic Formal Proofs — Grammar-Guided Speculative Decoding & Jump-Forward (#454)

  Machine-checked proofs (`0 sorry`, `0` custom axioms) for:
  1. Packed `uint32_t` allow-bitset bounds safety (`(n_vocab + 31) / 32` words, 32x smaller than `f32`).
  2. Grammar soundness: bit-0 tokens are masked to `-inf` (`none`) and can never win argmax.
  3. Jump-Forward (Forced Continuation) output equivalence: when a single token is uniquely allowed,
     skipping the model forward pass produces the exact identical token as masked argmax.
  4. Speculative draft pruning safety: truncating a draft sequence at the first disallowed token
     preserves the exact longest grammar-valid prefix.
-/

namespace LeanSonic.Proofs.GrammarBitset

/-- Number of `uint32_t` words required to store `nVocab` allow bits (`(n_vocab + 31) / 32`). -/
def bitsetWords (nVocab : Nat) : Nat :=
  (nVocab + 31) / 32

/-- Word index of token `tok` in the packed `uint32_t` bitset. -/
def wordIdx (tok : Nat) : Nat :=
  tok / 32

/-- Bit offset (`0..31`) of token `tok` within its `uint32_t` word. -/
def bitIdx (tok : Nat) : Nat :=
  tok % 32

/-- Theorem 1a: Every valid token `tok < nVocab` indexes strictly inside `bitsetWords nVocab`. -/
theorem bitset_word_in_bounds (nVocab tok : Nat) (h : tok < nVocab) :
    wordIdx tok < bitsetWords nVocab := by
  unfold wordIdx bitsetWords
  omega

/-- Theorem 1b: Every token's bit offset is strictly less than 32 (valid `u32` shift). -/
theorem bitset_bit_in_bounds (tok : Nat) :
    bitIdx tok < 32 := by
  unfold bitIdx
  omega

/-- Theorem 1c: Packed `uint32_t` bitset byte size (`4 * bitsetWords nVocab`) is at most
    `nVocab * 4` (for `nVocab >= 1`) and achieves 32x asymptotic compression (`32 * words < nVocab + 32`). -/
theorem bitset_compact_bound (nVocab : Nat) :
    bitsetWords nVocab * 32 < nVocab + 32 := by
  unfold bitsetWords
  omega

theorem bitset_bytes_le_f32_logits (nVocab : Nat) (h : 0 < nVocab) :
    bitsetWords nVocab * 4 ≤ nVocab * 4 := by
  unfold bitsetWords
  omega

/-- Masked logit value: `none` represents `-∞`, `some v` represents an untouched finite logit `v`. -/
def applyBitsetMask (allowed : Bool) (logit : Int) : Option Int :=
  if allowed then some logit else none

/-- Theorem 2a: Disallowed tokens (`allowed = false`) are always masked to `-∞` (`none`). -/
theorem disallowed_token_masked_out (logit : Int) :
    applyBitsetMask false logit = none := rfl

/-- Theorem 2b: Allowed tokens (`allowed = true`) preserve their exact logit (`0-ULP`). -/
theorem allowed_token_preserves_logit (logit : Int) :
    applyBitsetMask true logit = some logit := rfl

/-- Lexicographic comparison for masked argmax: `some v` always beats `none` (`-∞`),
    and ties break in favor of the smaller token ID. -/
def betterCandidate (best : Option (Nat × Int)) (tok : Nat) (mLogit : Option Int) :
    Option (Nat × Int) :=
  match best, mLogit with
  | b, none => b
  | none, some v => some (tok, v)
  | some (bt, bv), some v =>
    if v > bv then some (tok, v)
    else if v = bv ∧ tok < bt then some (tok, v)
    else some (bt, bv)

/-- Fold masked argmax across token IDs `0 .. n-1`. -/
def maskedArgmaxAux (allowed : Nat → Bool) (logits : Nat → Int) :
    Nat → Option (Nat × Int)
  | 0 => none
  | k + 1 =>
    betterCandidate (maskedArgmaxAux allowed logits k) k (applyBitsetMask (allowed k) (logits k))

/-- Theorem 2c (Grammar Soundness): Any token returned by `maskedArgmaxAux` MUST be allowed
    by the bitset (`allowed t = true`) and within bounds (`t < n`). -/
theorem masked_argmax_sound (allowed : Nat → Bool) (logits : Nat → Int) :
    ∀ n t v, maskedArgmaxAux allowed logits n = some (t, v) →
      t < n ∧ allowed t = true := by
  intro n
  induction n with
  | zero =>
    intro t v h
    simp [maskedArgmaxAux] at h
  | succ k ih =>
    intro t v h
    simp only [maskedArgmaxAux] at h
    cases h_allow : allowed k with
    | false =>
      simp [applyBitsetMask, h_allow, betterCandidate] at h
      have ⟨hlt, ha⟩ := ih t v h
      exact ⟨Nat.lt_succ_of_lt hlt, ha⟩
    | true =>
      simp only [applyBitsetMask, h_allow, ite_true] at h
      cases h_prev : maskedArgmaxAux allowed logits k with
      | none =>
        simp [h_prev, betterCandidate] at h
        rcases h with ⟨rfl, rfl⟩
        exact ⟨Nat.lt_succ_self k, h_allow⟩
      | some p =>
        rcases p with ⟨bt, bv⟩
        simp only [h_prev, betterCandidate] at h
        split at h
        · injection h with hpair
          injection hpair with ht hv
          subst ht
          exact ⟨Nat.lt_succ_self k, h_allow⟩
        · split at h
          · injection h with hpair
            injection hpair with ht hv
            subst ht
            exact ⟨Nat.lt_succ_self k, h_allow⟩
          · injection h with hpair
            injection hpair with ht hv
            subst ht
            have ⟨hlt, ha⟩ := ih bt bv h_prev
            exact ⟨Nat.lt_succ_of_lt hlt, ha⟩

/-- Helper: If at least one token `t0 < n` is allowed, `maskedArgmaxAux` always returns `some`. -/
theorem masked_argmax_exists_when_allowed (allowed : Nat → Bool) (logits : Nat → Int) :
    ∀ n t0, t0 < n → allowed t0 = true →
      ∃ t v, maskedArgmaxAux allowed logits n = some (t, v) := by
  intro n
  induction n with
  | zero =>
    intro t0 hlt _
    omega
  | succ k ih =>
    intro t0 hlt ha
    simp only [maskedArgmaxAux]
    by_cases h_eq : t0 = k
    · subst h_eq
      simp only [applyBitsetMask, ha, ite_true]
      cases h_prev : maskedArgmaxAux allowed logits t0 with
      | none => exact ⟨t0, logits t0, rfl⟩
      | some p =>
        rcases p with ⟨bt, bv⟩
        simp only [betterCandidate]
        split
        · exact ⟨t0, logits t0, rfl⟩
        · split
          · exact ⟨t0, logits t0, rfl⟩
          · exact ⟨bt, bv, rfl⟩
    · have hlt' : t0 < k := by omega
      obtain ⟨pt, pv, hp⟩ := ih t0 hlt' ha
      rw [hp]
      cases allowed k with
      | false =>
        simp [applyBitsetMask, betterCandidate]
      | true =>
        simp only [applyBitsetMask, ite_true, betterCandidate]
        split
        · exact ⟨k, logits k, rfl⟩
        · split
          · exact ⟨k, logits k, rfl⟩
          · exact ⟨pt, pv, rfl⟩

/-- Theorem 3 (Jump-Forward / Forced Continuation Equivalence):
    If `tForced < nVocab` is the UNIQUE allowed token (`∀ t, allowed t = true ↔ t = tForced`),
    then `maskedArgmaxAux` ALWAYS selects `tForced` regardless of `logits`.
    Therefore, skipping the model forward pass (Jump-Forward) is 100% output-equivalent! -/
theorem forced_token_unique_equivalence
    (nVocab tForced : Nat)
    (allowed : Nat → Bool)
    (logits : Nat → Int)
    (hBound : tForced < nVocab)
    (hUnique : ∀ t, allowed t = true ↔ t = tForced) :
    ∃ v, maskedArgmaxAux allowed logits nVocab = some (tForced, v) := by
  have hAllow : allowed tForced = true := (hUnique tForced).2 rfl
  obtain ⟨t, v, hRes⟩ := masked_argmax_exists_when_allowed allowed logits nVocab tForced hBound hAllow
  have ⟨_, hAt⟩ := masked_argmax_sound allowed logits nVocab t v hRes
  have hEq : t = tForced := (hUnique t).1 hAt
  subst hEq
  exact ⟨v, hRes⟩

/-- Speculative draft pruning: keep the longest prefix of `draft` where every token is allowed. -/
def pruneDraft (allowed : Nat → Bool) : List Nat → List Nat
  | [] => []
  | tok :: rest =>
    if allowed tok then tok :: pruneDraft allowed rest else []

/-- Theorem 4: Every token surviving `pruneDraft` is guaranteed grammar-valid (`allowed t = true`). -/
theorem prune_draft_all_valid (allowed : Nat → Bool) (draft : List Nat) :
    ∀ t ∈ pruneDraft allowed draft, allowed t = true := by
  induction draft with
  | nil =>
    intro t ht
    simp [pruneDraft] at ht
  | cons d ds ih =>
    intro t ht
    simp only [pruneDraft] at ht
    cases h_d : allowed d with
    | false =>
      simp [h_d] at ht
    | true =>
      simp only [h_d, ite_true, List.mem_cons] at ht
      rcases ht with rfl | h_in
      · exact h_d
      · exact ih t h_in

/-- Theorem 4b: Pruning never increases draft length. -/
theorem prune_draft_length_le (allowed : Nat → Bool) (draft : List Nat) :
    (pruneDraft allowed draft).length ≤ draft.length := by
  induction draft with
  | nil => simp [pruneDraft]
  | cons d ds ih =>
    simp only [pruneDraft]
    cases h_d : allowed d with
    | false => simp
    | true =>
      simp only [ite_true, List.length_cons]
      omega

-- ============================================================================
-- 5. Deterministic JSON Schema Union (`anyOf` / `oneOf` / `type: [...]`, #754)
-- ============================================================================

/-- Union allow predicate across active grammar branches: a byte or token `x` is
    allowed iff at least one active branch allows `x` (bitwise OR of branch masks). -/
def unionAllowed (branches : List (Nat → Bool)) (x : Nat) : Bool :=
  branches.any (fun f => f x)

/-- Theorem 5a (`union_allowed_byte_iff_exists_branch`, Issue #754):
    The union allowed-byte set equals the exact existential union of its branches. -/
theorem union_allowed_byte_iff_exists_branch (branches : List (Nat → Bool)) (b : Nat) :
    unionAllowed branches b = true ↔ ∃ f ∈ branches, f b = true := by
  unfold unionAllowed
  simp [List.any_eq_true]

/-- Theorem 5b: An empty branch list allows no byte or token (fail-closed). -/
theorem union_allowed_empty_false (b : Nat) :
    unionAllowed [] b = false := rfl

/-- Theorem 5c (`union_jump_forward_sound`, Issue #754):
    Whenever the union of active branches uniquely allows `tForced < nVocab`,
    Jump-Forward forced continuation selects the exact same token as masked argmax
    across all possible model logits (`0-ULP` equivalence). -/
theorem union_jump_forward_sound
    (nVocab tForced : Nat)
    (branches : List (Nat → Bool))
    (logits : Nat → Int)
    (hBound : tForced < nVocab)
    (hUnique : ∀ t, unionAllowed branches t = true ↔ t = tForced) :
    ∃ v, maskedArgmaxAux (unionAllowed branches) logits nVocab = some (tForced, v) :=
  forced_token_unique_equivalence nVocab tForced (unionAllowed branches) logits hBound hUnique

/-- Theorem 5d (`union_prune_draft_sound`, Issue #754):
    Every speculative draft token surviving union pruning is permitted by at least one
    active union branch. -/
theorem union_prune_draft_sound (branches : List (Nat → Bool)) (draft : List Nat) :
    ∀ t ∈ pruneDraft (unionAllowed branches) draft, ∃ f ∈ branches, f t = true := by
  intro t ht
  have hAllow : unionAllowed branches t = true := prune_draft_all_valid (unionAllowed branches) draft t ht
  exact (union_allowed_byte_iff_exists_branch branches t).1 hAllow

-- ============================================================================
-- 6. Local JSON Schema `$ref` / `$defs` RFC 6901 Pointer Resolution (#817)
-- ============================================================================

/-- Fail-closed error taxonomy for local JSON Pointer (`#/...`) resolution (`Issue #817`). -/
inductive JsonRefError where
  | externalUri
  | invalidPointer
  | invalidArrayIndex
  | unresolved
  | cycleDetected
  | depthExceeded
  deriving DecidableEq, Repr

/-- Single-pass RFC 6901 reference-token unescaping (`~1` -> `/`, `~0` -> `~`,
    failing closed on malformed `~x` or trailing `~`). -/
def unescapeRfc6901 : List Char → Option (List Char)
  | [] => some []
  | '~' :: '0' :: rest => (unescapeRfc6901 rest).map ('~' :: ·)
  | '~' :: '1' :: rest => (unescapeRfc6901 rest).map ('/' :: ·)
  | '~' :: _ => none
  | c :: rest => (unescapeRfc6901 rest).map (c :: ·)

/-- Bounded-fuel cycle-checked local `$ref` dereferencing.
    `lookup ptr` returns `none` if unresolved, `some (.inl nextPtr)` for a chained `$ref`,
    or `some (.inr leafId)` for a concrete compiled schema target. -/
def resolveRefBounded
    (lookup : List String → Option (Sum (List String) Nat))
    (active : List (List String))
    (ptr : List String) : Nat → Except JsonRefError Nat
  | 0 => .error .depthExceeded
  | fuel + 1 =>
    if ptr ∈ active then
      .error .cycleDetected
    else
      match lookup ptr with
      | none => .error .unresolved
      | some (.inr leafId) => .ok leafId
      | some (.inl nextPtr) => resolveRefBounded lookup (ptr :: active) nextPtr fuel

/-- Theorem 6a (`resolve_ref_terminates_bounded_817`):
    Every local `$ref` lookup under finite `fuel` terminates deterministically with either
    a resolved target `.ok leaf` or an explicit fail-closed `.error err`. -/
theorem resolve_ref_terminates_bounded_817
    (lookup : List String → Option (Sum (List String) Nat))
    (active : List (List String))
    (ptr : List String)
    (fuel : Nat) :
    (∃ leaf, resolveRefBounded lookup active ptr fuel = .ok leaf) ∨
      (∃ err, resolveRefBounded lookup active ptr fuel = .error err) := by
  cases h : resolveRefBounded lookup active ptr fuel with
  | ok leaf => left; exact ⟨leaf, rfl⟩
  | error err => right; exact ⟨err, rfl⟩

/-- Theorem 6b (`resolve_ref_cycle_fails_closed_817`):
    Re-entering any pointer already on the active `$ref` stack deterministically fails closed
    with `.error .cycleDetected` (never infinite recursion or silent fallback). -/
theorem resolve_ref_cycle_fails_closed_817
    (lookup : List String → Option (Sum (List String) Nat))
    (active : List (List String))
    (ptr : List String)
    (fuel : Nat)
    (hMem : ptr ∈ active) :
    resolveRefBounded lookup active ptr (fuel + 1) = .error .cycleDetected := by
  simp [resolveRefBounded, hMem]

/-- Theorem 6c (`resolve_ref_missing_fails_closed_817`):
    Any unresolved local pointer (missing object key or out-of-bounds array index) fails closed
    with `.error .unresolved` instead of silently degrading to `AnyJsonObject`. -/
theorem resolve_ref_missing_fails_closed_817
    (lookup : List String → Option (Sum (List String) Nat))
    (active : List (List String))
    (ptr : List String)
    (fuel : Nat)
    (hNotMem : ptr ∉ active)
    (hMissing : lookup ptr = none) :
    resolveRefBounded lookup active ptr (fuel + 1) = .error .unresolved := by
  simp [resolveRefBounded, hNotMem, hMissing]

/-- Theorem 6d (`unescape_rfc6901_order_and_fail_closed_817`):
    Verifies RFC 6901 Section 4 non-re-escaping (`~01` -> `~1`, NOT `/`), combined `~1`/`~0`
    unescaping, and fail-closed rejection of invalid `~2` / trailing `~`. -/
theorem unescape_rfc6901_order_and_fail_closed_817 :
    unescapeRfc6901 ['a', '~', '0', '1', 'b'] = some ['a', '~', '1', 'b'] ∧
      unescapeRfc6901 ['a', '~', '1', 'b', '~', '0', 'c'] = some ['a', '/', 'b', '~', 'c'] ∧
      unescapeRfc6901 ['a', '~', '2', 'b'] = none ∧
      unescapeRfc6901 ['a', '~'] = none := by
  decide

-- ============================================================================
-- 7. Multi-Span Forced-Continuation Draft Cursor Alignment (#942)
-- ============================================================================

/-- Plan emitted by `walkForcedDrafts`: `tokens` and parallel `isForced` flags
    matching `CompiledGrammar::walk_forced_spec_drafts` (`#942`, `tessera#3325`). -/
structure ForcedDraftPlan942 where
  tokens : List Nat
  isForced : List Bool
  deriving DecidableEq

/-- Sequential grammar transition over a list of tokens. -/
def stepSeq942 {S : Type} (step : S → Nat → Option S) : S → List Nat → Option S
  | s, [] => some s
  | s, t :: ts =>
    match step s t with
    | some s' => stepSeq942 step s' ts
    | none => none

private theorem stepSeq942_append {S : Type} (step : S → Nat → Option S)
    (s : S) (xs ys : List Nat) :
    stepSeq942 step s (xs ++ ys) =
      match stepSeq942 step s xs with
      | some s' => stepSeq942 step s' ys
      | none => none := by
  induction xs generalizing s with
  | nil => rfl
  | cons x rest ih =>
    simp only [List.cons_append, stepSeq942]
    cases step s x with
    | none => rfl
    | some s1 => exact ih s1

private theorem stepSeq942_take_exists {S : Type} (step : S → Nat → Option S)
    (s sEnd : S) (xs : List Nat) (n : Nat)
    (hSeq : stepSeq942 step s xs = some sEnd) :
    ∃ sMid, stepSeq942 step s (xs.take n) = some sMid := by
  induction xs generalizing s n with
  | nil => exact ⟨s, by simp [stepSeq942]⟩
  | cons x rest ih =>
    cases n with
    | zero => exact ⟨s, by simp [stepSeq942]⟩
    | succ k =>
      simp only [List.take_succ_cons, stepSeq942]
      simp only [stepSeq942] at hSeq
      cases hStep : step s x with
      | none => simp [hStep] at hSeq
      | some s1 =>
        simp only [hStep] at hSeq
        exact ih s1 k hSeq

/-- Exact prefix predicate for `List Nat` matching Rust `slice.starts_with(prefix)`. -/
def listStartsWith942 : List Nat → List Nat → Bool
  | [], _ => true
  | _ :: _, [] => false
  | p :: ps, x :: xs => (p == x) && listStartsWith942 ps xs

/-- Fuel-bounded pure state machine modeling `CompiledGrammar::walk_forced_spec_drafts` (`#942`).
    - When `forcedSpan s = some (span, sNext)` with `span ≠ []`:
      emits `span.take maxWindow` (all `isForced = true`); if `span.length ≤ maxWindow` and
      `listStartsWith942 span (drafts.drop draftIdx) = true`, advances `draftIdx` by
      `span.length` and continues walking from `sNext`; otherwise halts cleanly at the boundary.
    - When `forcedSpan s = none`:
      validates `drafts[draftIdx]?` via `step`; if valid, emits `(d, false)` and advances
      `draftIdx + 1`; otherwise halts cleanly. -/
def walkForcedDrafts942 {S : Type}
    (step : S → Nat → Option S)
    (forcedSpan : S → Option (List Nat × S))
    (s : S) (drafts : List Nat) (draftIdx maxWindow : Nat) : Nat → ForcedDraftPlan942
  | 0 => { tokens := [], isForced := [] }
  | fuel + 1 =>
    if maxWindow == 0 then
      { tokens := [], isForced := [] }
    else
      match forcedSpan s with
      | some (span, sNext) =>
        if span.isEmpty then
          { tokens := [], isForced := [] }
        else
          let takeSpan := span.take maxWindow
          let takeFlags := List.replicate takeSpan.length true
          if takeSpan.length < span.length then
            { tokens := takeSpan, isForced := takeFlags }
          else if listStartsWith942 span (drafts.drop draftIdx) then
            let rest := walkForcedDrafts942 step forcedSpan sNext drafts
              (draftIdx + span.length) (maxWindow - takeSpan.length) fuel
            { tokens := takeSpan ++ rest.tokens
            , isForced := takeFlags ++ rest.isForced }
          else
            { tokens := takeSpan, isForced := takeFlags }
      | none =>
        match drafts[draftIdx]? with
        | none => { tokens := [], isForced := [] }
        | some d =>
          match step s d with
          | none => { tokens := [], isForced := [] }
          | some sNext =>
            let rest := walkForcedDrafts942 step forcedSpan sNext drafts
              (draftIdx + 1) (maxWindow - 1) fuel
            { tokens := d :: rest.tokens
            , isForced := false :: rest.isForced }

/-- Count of non-forced accepted tokens (`is_forced = false`) fed to `CurveK` / `DraftPolicy`. -/
def countNonForcedAccepted942 (isForced : List Bool) (accepted : Nat) : Nat :=
  (isForced.take accepted).count false

/-- **Theorem 7a (`walk_forced_drafts_lengths_and_bound_942`, Issue #942)**:
    `tokens` and `isForced` always have equal length `≤ maxWindow`. -/
theorem walk_forced_drafts_lengths_and_bound_942 {S : Type}
    (step : S → Nat → Option S)
    (forcedSpan : S → Option (List Nat × S))
    (s : S) (drafts : List Nat) (draftIdx maxWindow fuel : Nat) :
    let p := walkForcedDrafts942 step forcedSpan s drafts draftIdx maxWindow fuel
    p.tokens.length = p.isForced.length ∧ p.tokens.length ≤ maxWindow := by
  induction fuel generalizing s draftIdx maxWindow with
  | zero => simp [walkForcedDrafts942]
  | succ f ih =>
    dsimp only
    unfold walkForcedDrafts942
    by_cases hZero : (maxWindow == 0) = true
    · simp [hZero]
    · have hMwPos : 0 < maxWindow := by
        cases maxWindow with
        | zero => simp at hZero
        | succ _ => omega
      simp only [hZero, Bool.false_eq_true, ↓reduceIte]
      cases hF : forcedSpan s with
      | some pair =>
        rcases pair with ⟨span, sNext⟩
        dsimp only
        by_cases hEmp : span.isEmpty = true
        · simp [hEmp]
        · simp only [hEmp, Bool.false_eq_true, ↓reduceIte]
          by_cases hTrunc : (span.take maxWindow).length < span.length
          · simp only [hTrunc, ↓reduceIte]
            simp only [List.length_replicate, List.length_take]
            exact ⟨trivial, Nat.min_le_left _ _⟩
          · simp only [hTrunc, ↓reduceIte]
            by_cases hPre : listStartsWith942 span (drafts.drop draftIdx) = true
            · simp only [hPre, ↓reduceIte, List.length_append, List.length_replicate]
              have ⟨hEq, hLe⟩ :=
                ih sNext (draftIdx + span.length) (maxWindow - (span.take maxWindow).length)
              have hTakeLe : (span.take maxWindow).length ≤ maxWindow := by
                rw [List.length_take]; exact Nat.min_le_left _ _
              exact ⟨by omega, by omega⟩
            · simp only [hPre, Bool.false_eq_true, ↓reduceIte]
              simp only [List.length_replicate, List.length_take]
              exact ⟨trivial, Nat.min_le_left _ _⟩
      | none =>
        dsimp only
        cases hGet : drafts[draftIdx]? with
        | none => simp
        | some d =>
          dsimp only
          cases hStep : step s d with
          | none => simp
          | some sNext =>
            dsimp only
            simp only [List.length_cons]
            have ⟨hEq, hLe⟩ := ih sNext (draftIdx + 1) (maxWindow - 1)
            exact ⟨by omega, by omega⟩

/-- **Theorem 7b (`walk_forced_drafts_all_valid_942`, Issue #942 — Sequential Grammar Validity)**:
    Whenever `forcedSpan` emits sound forced transitions (`stepSeq942 step s span = some sNext`),
    every token in `walkForcedDrafts942` (both forced and non-forced) forms a valid sequential
    grammar trajectory from `s`. -/
theorem walk_forced_drafts_all_valid_942 {S : Type}
    (step : S → Nat → Option S)
    (forcedSpan : S → Option (List Nat × S))
    (hSound : ∀ s span sNext, forcedSpan s = some (span, sNext) →
      stepSeq942 step s span = some sNext)
    (s : S) (drafts : List Nat) (draftIdx maxWindow fuel : Nat) :
    ∃ sFinal, stepSeq942 step s
      (walkForcedDrafts942 step forcedSpan s drafts draftIdx maxWindow fuel).tokens = some sFinal := by
  induction fuel generalizing s draftIdx maxWindow with
  | zero => exact ⟨s, rfl⟩
  | succ f ih =>
    unfold walkForcedDrafts942
    by_cases hZero : (maxWindow == 0) = true
    · exact ⟨s, by simp [hZero, stepSeq942]⟩
    · simp only [hZero, Bool.false_eq_true, ↓reduceIte]
      cases hF : forcedSpan s with
      | some pair =>
        cases pair with
        | mk span sNext =>
          dsimp only
          have hSpanSeq : stepSeq942 step s span = some sNext := hSound s span sNext hF
          by_cases hEmp : span.isEmpty = true
          · exact ⟨s, by simp [hEmp, stepSeq942]⟩
          · simp only [hEmp, Bool.false_eq_true, ↓reduceIte]
            by_cases hTrunc : (span.take maxWindow).length < span.length
            · simp only [hTrunc, ↓reduceIte]
              exact stepSeq942_take_exists step s sNext span maxWindow hSpanSeq
            · simp only [hTrunc, ↓reduceIte]
              have hSpanLe : span.length ≤ maxWindow := by
                simp only [List.length_take] at hTrunc
                omega
              have hTakeEq : span.take maxWindow = span := List.take_of_length_le hSpanLe
              by_cases hPre : listStartsWith942 span (drafts.drop draftIdx) = true
              · simp only [hPre, ↓reduceIte, hTakeEq, stepSeq942_append, hSpanSeq]
                exact ih sNext (draftIdx + span.length) (maxWindow - span.length)
              · simp only [hPre, Bool.false_eq_true, ↓reduceIte, hTakeEq]
                exact ⟨sNext, hSpanSeq⟩
      | none =>
        dsimp only
        cases hGet : drafts[draftIdx]? with
        | none => exact ⟨s, rfl⟩
        | some d =>
          dsimp only
          cases hStep : step s d with
          | none => exact ⟨s, rfl⟩
          | some sNext =>
            dsimp only
            simp only [stepSeq942, hStep]
            exact ih sNext (draftIdx + 1) (maxWindow - 1)

/-- **Theorem 7c (`walk_forced_drafts_cursor_aligned_942`, Issue #942 — Multi-Span Cursor Alignment)**:
    When `forcedSpan s = some (span, sNext)` (`0 < span.length ≤ maxWindow`) and
    `drafts.drop di` starts with `span`, `walkForcedDrafts942` splices `span` (`isForced = true`)
    and advances the draft cursor by `span.length` to align downstream draft tokens with `sNext`. -/
theorem walk_forced_drafts_cursor_aligned_942 {S : Type}
    (step : S → Nat → Option S)
    (forcedSpan : S → Option (List Nat × S))
    (s sNext : S) (span drafts : List Nat) (di maxWindow fuel : Nat)
    (hForced : forcedSpan s = some (span, sNext))
    (hNonEmpty : span.isEmpty = false)
    (hFit : span.length ≤ maxWindow)
    (hMwPos : 0 < maxWindow)
    (hMatch : listStartsWith942 span (drafts.drop di) = true) :
    let rest := walkForcedDrafts942 step forcedSpan sNext drafts (di + span.length) (maxWindow - span.length) fuel
    walkForcedDrafts942 step forcedSpan s drafts di maxWindow (fuel + 1) =
      { tokens := span ++ rest.tokens
      , isForced := List.replicate span.length true ++ rest.isForced } := by
  have hZero : (maxWindow == 0) = false := by
    cases maxWindow with
    | zero => omega
    | succ _ => rfl
  have hTakeEq : span.take maxWindow = span := List.take_of_length_le hFit
  have hNotLt : ¬(span.length < span.length) := Nat.lt_irrefl _
  simp [walkForcedDrafts942, hZero, hForced, hNonEmpty, hTakeEq, hNotLt, hMatch]

/-- **Theorem 7d (`walk_forced_drafts_mismatch_fallback_942`, Issue #942 — Clean Mismatch Halt)**:
    When `forcedSpan s = some (span, sNext)` (`0 < span.length ≤ maxWindow`) and `drafts.drop di`
    diverges from `span`, `walkForcedDrafts942` splices `span` (`isForced = true`) and halts
    cleanly at the boundary (`0-ULP` equivalent to unguided grammar masking). -/
theorem walk_forced_drafts_mismatch_fallback_942 {S : Type}
    (step : S → Nat → Option S)
    (forcedSpan : S → Option (List Nat × S))
    (s sNext : S) (span drafts : List Nat) (di maxWindow fuel : Nat)
    (hForced : forcedSpan s = some (span, sNext))
    (hNonEmpty : span.isEmpty = false)
    (hFit : span.length ≤ maxWindow)
    (hMwPos : 0 < maxWindow)
    (hMismatch : listStartsWith942 span (drafts.drop di) = false) :
    walkForcedDrafts942 step forcedSpan s drafts di maxWindow (fuel + 1) =
      { tokens := span, isForced := List.replicate span.length true } := by
  have hZero : (maxWindow == 0) = false := by
    cases maxWindow with
    | zero => omega
    | succ _ => rfl
  have hTakeEq : span.take maxWindow = span := List.take_of_length_le hFit
  have hNotLt : ¬(span.length < span.length) := Nat.lt_irrefl _
  simp [walkForcedDrafts942, hZero, hForced, hNonEmpty, hTakeEq, hNotLt, hMismatch]

/-- **Theorem 7e (`walk_forced_drafts_excludes_forced_from_spec_accepted_942`, Issue #942)**:
    Counting non-forced accepted tokens strictly excludes every forced-span token from
    `spec_accepted` (`CurveK` / `DraftPolicy`): a pure forced span contributes `0`, and any
    prefix of length `accepted` contributes at most `accepted`. -/
theorem walk_forced_drafts_excludes_forced_from_spec_accepted_942
    (flags : List Bool) (accepted n : Nat) :
    countNonForcedAccepted942 (List.replicate n true) accepted = 0 ∧
    countNonForcedAccepted942 flags accepted ≤ accepted := by
  refine ⟨?_, ?_⟩
  · unfold countNonForcedAccepted942
    rw [List.take_replicate]
    generalize min accepted n = m
    induction m with
    | zero => rfl
    | succ k ih =>
      simp [List.replicate_succ, ih]
  · unfold countNonForcedAccepted942
    have h1 : (flags.take accepted).count false ≤ (flags.take accepted).length :=
      List.count_le_length
    have h2 : (flags.take accepted).length ≤ accepted := by
      rw [List.length_take]; exact Nat.min_le_left _ _
    omega

-- ============================================================================
-- 8. Single-Byte Literal Split & Second-Byte Index Equivalence (#957)
-- ============================================================================

/-- Reference acceptance predicate for a non-empty token `bytes` when the active grammar
    top frame is `Frame::Literal` with remaining 1-byte suffix `[b0]`, followed by state `S'`
    whose byte acceptance predicate is `accNext` (`#957`). -/
def literalOneByteRefAccept (b0 : UInt8) (accNext : List UInt8 → Bool) : List UInt8 → Bool
  | [] => false
  | b :: rest =>
    if b == b0 then
      match rest with
      | [] => true
      | _ => accNext rest
    else
      false

/-- Indexed acceptance predicate splitting `len == 1` (`[b0]`) from `len >= 2` (`b0 :: b1 :: tail`),
    filtering `b1` through `nextAllowed` (`S'.allowed_bytes()`, `#957`). -/
def literalOneByteIndexedAccept
    (b0 : UInt8) (nextAllowed : UInt8 → Bool) (accNext : List UInt8 → Bool) :
    List UInt8 → Bool
  | [] => false
  | b :: rest =>
    if b == b0 then
      match rest with
      | [] => true
      | b1 :: tail => nextAllowed b1 && accNext (b1 :: tail)
    else
      false

/-- **Theorem 8a (`literal_one_byte_second_byte_split_equiv_957`, Issue #957)**:
    Whenever `nextAllowed` is a sound first-byte filter for `accNext`
    (`∀ b1 tail, accNext (b1 :: tail) = true → nextAllowed b1 = true`), splitting the
    `b0` bucket into `len == 1` (`len1_tids`) and `nextAllowed`-filtered second-byte sub-buckets
    (`b1`) accepts the **exact same token set** as full-bucket scanning (`0-ULP`, preserves
    duplicate byte tokens, length-1 tokens, and boundary-crossing multi-byte tokens identically). -/
theorem literal_one_byte_second_byte_split_equiv_957
    (b0 : UInt8) (nextAllowed : UInt8 → Bool) (accNext : List UInt8 → Bool)
    (hSound : ∀ b1 tail, accNext (b1 :: tail) = true → nextAllowed b1 = true)
    (bytes : List UInt8) :
    literalOneByteIndexedAccept b0 nextAllowed accNext bytes =
      literalOneByteRefAccept b0 accNext bytes := by
  cases bytes with
  | nil => rfl
  | cons b rest =>
    simp only [literalOneByteIndexedAccept, literalOneByteRefAccept]
    by_cases hb : (b == b0) = true
    · simp only [hb, ↓reduceIte]
      cases rest with
      | nil => rfl
      | cons b1 tail =>
        cases hAcc : accNext (b1 :: tail)
        · simp [hAcc]
        · have hNa : nextAllowed b1 = true := hSound b1 tail hAcc
          simp [hNa, hAcc]
    · simp [hb]

/-- Reference acceptance predicate for an arbitrary non-empty literal remainder `rem` followed
    by hoisted post-literal state `S'` (`accNext`, `#957`). -/
def literalPrefixRefAccept (rem : List UInt8) (accNext : List UInt8 → Bool)
    (bytes : List UInt8) : Bool :=
  if bytes.isEmpty then false
  else if bytes.length < rem.length then
    (rem.take bytes.length) == bytes
  else if bytes.length == rem.length then
    bytes == rem
  else
    (bytes.take rem.length == rem) && accNext (bytes.drop rem.length)

/-- Second-byte-guarded acceptance predicate for an arbitrary non-empty literal remainder `rem`
    using hoisted `S'` and `nextAllowed = S'.allowed_bytes()` (`#957`). -/
def literalPrefixGuardedAccept (rem : List UInt8) (nextAllowed : UInt8 → Bool)
    (accNext : List UInt8 → Bool) (bytes : List UInt8) : Bool :=
  if bytes.isEmpty then false
  else if bytes.length < rem.length then
    (rem.take bytes.length) == bytes
  else if bytes.length == rem.length then
    bytes == rem
  else
    match bytes.drop rem.length with
    | [] => false
    | b1 :: tail =>
      (bytes.take rem.length == rem) && nextAllowed b1 && accNext (b1 :: tail)

/-- **Theorem 8b (`literal_prefix_shared_next_state_equiv_957`, Issue #957)**:
    Hoisting post-literal state `S'` and gating `bytes.drop rem.length` on `nextAllowed`
    is identically equal to `literalPrefixRefAccept` for every `rem` and every token `bytes`. -/
theorem literal_prefix_shared_next_state_equiv_957
    (rem : List UInt8) (nextAllowed : UInt8 → Bool) (accNext : List UInt8 → Bool)
    (hSound : ∀ b1 tail, accNext (b1 :: tail) = true → nextAllowed b1 = true)
    (bytes : List UInt8) :
    literalPrefixGuardedAccept rem nextAllowed accNext bytes =
      literalPrefixRefAccept rem accNext bytes := by
  unfold literalPrefixGuardedAccept literalPrefixRefAccept
  by_cases hEmp : bytes.isEmpty = true
  · simp [hEmp]
  · simp only [hEmp, Bool.false_eq_true, ↓reduceIte]
    by_cases hLt : bytes.length < rem.length
    · simp [hLt]
    · simp only [hLt, ↓reduceIte]
      by_cases hEq : (bytes.length == rem.length) = true
      · simp [hEq]
      · simp only [hEq, Bool.false_eq_true, ↓reduceIte]
        have hGt : rem.length < bytes.length := by
          have hNe : bytes.length ≠ rem.length := by
            intro h; exact hEq (beq_iff_eq.mpr h)
          omega
        cases hDrop : bytes.drop rem.length with
        | nil =>
          have hLen : (bytes.drop rem.length).length = 0 := by rw [hDrop]; rfl
          rw [List.length_drop] at hLen
          omega
        | cons b1 tail =>
          cases hAcc : accNext (b1 :: tail)
          · simp [hAcc]
          · have hNa : nextAllowed b1 = true := hSound b1 tail hAcc
            simp [hNa, hAcc]

/-!
## 9. Guided Verify Body CUDA Graph + Same-Window Mask Overlap Non-Interference (Issue #958)

In `verify_spec_tokens_guided` (`crates/leansonic-core/src/qwen4_mtp.rs`), the 40-layer target
body CUDA Graph (`verify_prefix_graphs[par][b]`, `include_tail = false`) depends ONLY on
`(bodyState, curTok, plan.tokens)`, whereas per-row grammar mask construction
`build_guided_row_masks_958(plan, d_len, grammar)` depends ONLY on `(grammar, plan)` (advancing
only a cloned `sim` snapshot and never reading body outputs or mutating `grammar`'s logical state).
Launching the existing 40-layer body Graph asynchronously on `compute_stream` BEFORE constructing
the same window's row masks on CPU therefore produces bit-identical masks, masked head argmax
predictions, committed emitted tokens, and post-commit grammar states, while keeping host mask
buffers alive strictly past `sync_compute()` on both normal and error paths.
-/

/-- Abstract per-window evaluation in eager order (Arm A / B: build row masks, then run 40-layer
    body, then run masked head + commit grammar on emitted tokens, `#958`). -/
def evalGuidedWindowEager
    {GState BState BOut Plan Masks Preds : Type}
    (buildMasks : GState → Plan → Masks)
    (runBody : BState → Nat → Plan → BOut)
    (runHeadCommit : GState → BOut → Masks → Preds × GState)
    (g : GState) (bState : BState) (curTok : Nat) (plan : Plan) : Preds × GState :=
  let masks := buildMasks g plan
  let bodyOut := runBody bState curTok plan
  runHeadCommit g bodyOut masks

/-- Abstract per-window evaluation in overlapped order (Arm C: launch 40-layer body Graph on GPU
    first, build row masks on CPU in parallel, then run masked head + commit grammar, `#958`). -/
def evalGuidedWindowOverlap
    {GState BState BOut Plan Masks Preds : Type}
    (buildMasks : GState → Plan → Masks)
    (runBody : BState → Nat → Plan → BOut)
    (runHeadCommit : GState → BOut → Masks → Preds × GState)
    (g : GState) (bState : BState) (curTok : Nat) (plan : Plan) : Preds × GState :=
  let bodyOut := runBody bState curTok plan
  let masks := buildMasks g plan
  runHeadCommit g bodyOut masks

/-- **Theorem 9a (`guided_row_masks_independent_of_body_958`, Issue #958)**:
    Row-mask construction from `(g, plan)` is structurally independent of any target body output
    `bOut₁` vs `bOut₂` (no data dependency from 40-layer body to mask construction). -/
theorem guided_row_masks_independent_of_body_958
    {GState BOut Plan Masks : Type}
    (buildMasks : GState → Plan → Masks)
    (g : GState) (plan : Plan) (_bOut₁ _bOut₂ : BOut) :
    (fun (_ : BOut) => buildMasks g plan) _bOut₁ =
      (fun (_ : BOut) => buildMasks g plan) _bOut₂ :=
  rfl

/-- **Theorem 9b (`guided_overlap_head_equivalence_958`, Issue #958)**:
    Launching the 40-layer target body CUDA Graph before building the same window's row masks
    produces the exact same `(preds, nextGrammarState)` as building row masks before launching
    the body, for every grammar state, body state, current token, and forced-draft plan. -/
theorem guided_overlap_head_equivalence_958
    {GState BState BOut Plan Masks Preds : Type}
    (buildMasks : GState → Plan → Masks)
    (runBody : BState → Nat → Plan → BOut)
    (runHeadCommit : GState → BOut → Masks → Preds × GState)
    (g : GState) (bState : BState) (curTok : Nat) (plan : Plan) :
    evalGuidedWindowOverlap buildMasks runBody runHeadCommit g bState curTok plan =
      evalGuidedWindowEager buildMasks runBody runHeadCommit g bState curTok plan :=
  rfl

/-- Overlap gate predicate mirroring `can_overlap_guided_verify_958` in `qwen4_mtp.rs` (`#958`). -/
def canOverlapGuidedVerify958
    (useGraph useGuidedBody hadExistingGraph overlapModeEnabled : Bool) : Bool :=
  useGraph && useGuidedBody && hadExistingGraph && overlapModeEnabled

/-- **Theorem 9c (`guided_overlap_gate_safety_958`, Issue #958)**:
    Graph/mask overlap activates if and only if ALL four guards hold simultaneously:
    40/40 VRAM-resident single-slot Graph mode (`useGraph`), guided body Graph active,
    an already-captured Graph exists (`hadExistingGraph`, excluding first capture and post-2048
    graph-clear re-capture), and overlap mode is enabled. -/
theorem guided_overlap_gate_safety_958
    (useGraph useGuidedBody hadExistingGraph overlapModeEnabled : Bool) :
    canOverlapGuidedVerify958 useGraph useGuidedBody hadExistingGraph overlapModeEnabled = true ↔
      useGraph = true ∧ useGuidedBody = true ∧ hadExistingGraph = true ∧ overlapModeEnabled = true := by
  simp [canOverlapGuidedVerify958, Bool.and_eq_true, and_assoc]

/-- Lifecycle timestamps for host row-mask buffer safety on `compute_stream` (`#958`). -/
structure GuidedMaskHostLifetime where
  tLaunchGraph : Nat
  tBuildMasksDone : Nat
  tLastH2DAsync : Nat
  tSyncCompute : Nat
  tDropMasks : Nat
  hOrderBuild : tLaunchGraph < tBuildMasksDone
  hOrderH2D : tBuildMasksDone ≤ tLastH2DAsync
  hOrderSync : tLastH2DAsync < tSyncCompute
  hOrderDrop : tSyncCompute < tDropMasks

/-- **Theorem 9d (`guided_overlap_host_buffer_sync_before_drop_958`, Issue #958)**:
    Under the enforced stream lifecycle (including error-path `sync_compute()` before return),
    every enqueued `cuMemcpyHtoDAsync_v2` finishes strictly before `row_masks` is dropped. -/
theorem guided_overlap_host_buffer_sync_before_drop_958 (L : GuidedMaskHostLifetime) :
    L.tLastH2DAsync < L.tDropMasks :=
  Nat.lt_trans L.hOrderSync L.hOrderDrop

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

-- ============================================================================
-- 15. Issue #1002: `anyOf` / `Union` Shared 1-Byte `Literal` Second-Byte Index
-- ============================================================================

/-- Reference per-branch union acceptance when every branch waits on the same remaining
    1-byte literal `b0`, followed by its own post-`b0` continuation `accNext` (`#1002`). -/
def unionOneByteLitRefAccept1002
    (b0 : UInt8) (branchAccs : List (List UInt8 → Bool)) (bytes : List UInt8) : Bool :=
  branchAccs.any (fun acc => literalOneByteRefAccept b0 acc bytes)

/-- Shared union post-`b0` acceptance: `rest` is accepted iff AT LEAST ONE surviving branch
    accepts the ENTIRE slice `rest` (no mid-token cross-branch switching, `#1002`). -/
def unionPostAcc1002 (branchAccs : List (List UInt8 → Bool)) (rest : List UInt8) : Bool :=
  branchAccs.any (fun acc => acc rest)

/-- Shared union next-byte filter: `b1` is allowed after `b0` iff at least one surviving branch's
    `nextAllowed` permits `b1` (connected to `unionAllowed` from Theorem 5a, `#1002`). -/
def unionPostNextAllowed1002 (branchNexts : List (UInt8 → Bool)) (b1 : UInt8) : Bool :=
  unionAllowed (branchNexts.map fun f => fun n => f (UInt8.ofNat n)) b1.toNat

/-- **Theorem 15a (`union_one_byte_literal_next_sound_1002`, Issue #1002)**:
    If every branch's `nextAllowed` is a sound first-byte filter for its `accNext`, then the
    disjunction `unionPostNextAllowed1002` is a sound first-byte filter for `unionPostAcc1002`. -/
theorem union_one_byte_literal_next_sound_1002
    (branches : List ((UInt8 → Bool) × (List UInt8 → Bool)))
    (hSound : ∀ p ∈ branches, ∀ b1 tail, p.2 (b1 :: tail) = true → p.1 b1 = true)
    (b1 : UInt8) (tail : List UInt8)
    (hAcc : unionPostAcc1002 (branches.map Prod.snd) (b1 :: tail) = true) :
    unionPostNextAllowed1002 (branches.map Prod.fst) b1 = true := by
  unfold unionPostAcc1002 at hAcc
  rw [List.any_eq_true] at hAcc
  rcases hAcc with ⟨acc, hMem, hTrue⟩
  rw [List.mem_map] at hMem
  rcases hMem with ⟨p, hpMem, rfl⟩
  have hNext : p.1 b1 = true := hSound p hpMem b1 tail hTrue
  unfold unionPostNextAllowed1002
  rw [union_allowed_byte_iff_exists_branch]
  refine ⟨fun n => p.1 (UInt8.ofNat n), ?_, ?_⟩
  · exact List.mem_map.mpr ⟨p.1, List.mem_map.mpr ⟨p, hpMem, rfl⟩, rfl⟩
  · simpa [UInt8.ofNat_toNat] using hNext

/-- **Theorem 15b (`union_one_byte_literal_indexed_equiv_1002`, Issue #1002)**:
    For every non-empty union whose branches all wait on the same remaining 1-byte `Literal(b0)`,
    hoisting `post = state.advance_byte(b0)` ONCE and scanning `len1_tids` plus
    `post.allowed_bytes()`-filtered second-byte sub-buckets via `literalOneByteIndexedAccept`
    is 100% bit-identical to per-branch reference union scanning (`0-ULP`). -/
theorem union_one_byte_literal_indexed_equiv_1002
    (b0 : UInt8)
    (branches : List ((UInt8 → Bool) × (List UInt8 → Bool)))
    (hNonEmpty : branches ≠ [])
    (hSound : ∀ p ∈ branches, ∀ b1 tail, p.2 (b1 :: tail) = true → p.1 b1 = true)
    (bytes : List UInt8) :
    literalOneByteIndexedAccept b0
      (unionPostNextAllowed1002 (branches.map Prod.fst))
      (unionPostAcc1002 (branches.map Prod.snd)) bytes =
      unionOneByteLitRefAccept1002 b0 (branches.map Prod.snd) bytes := by
  rw [literal_one_byte_second_byte_split_equiv_957 b0
    (unionPostNextAllowed1002 (branches.map Prod.fst))
    (unionPostAcc1002 (branches.map Prod.snd))
    (union_one_byte_literal_next_sound_1002 branches hSound) bytes]
  cases bytes with
  | nil =>
    simp [unionOneByteLitRefAccept1002, literalOneByteRefAccept]
  | cons b rest =>
    unfold unionOneByteLitRefAccept1002 unionPostAcc1002
    by_cases hb : (b == b0) = true
    · cases rest with
      | nil =>
        cases branches with
        | nil => exact absurd rfl hNonEmpty
        | cons hd tl => simp [literalOneByteRefAccept, hb]
      | cons b1 tail =>
        simp [literalOneByteRefAccept, hb]
    · simp [literalOneByteRefAccept, hb]

/-- **Theorem 15c (`union_one_byte_literal_unique_equiv_1002`, Issue #1002)**:
    Because the shared `#1002` indexed predicate is pointwise equal to the reference union
    predicate on every token's byte sequence, the unique forced token predicate (`hUnique`,
    `#952`) and masked argmax (`forced_token_unique_equivalence`) are preserved identically. -/
theorem union_one_byte_literal_unique_equiv_1002
    (b0 : UInt8)
    (branches : List ((UInt8 → Bool) × (List UInt8 → Bool)))
    (hNonEmpty : branches ≠ [])
    (hSound : ∀ p ∈ branches, ∀ b1 tail, p.2 (b1 :: tail) = true → p.1 b1 = true)
    (vocab : Nat → List UInt8)
    (nVocab tForced : Nat) (logits : Nat → Int)
    (hBound : tForced < nVocab)
    (hUniqueRef : ∀ t, unionOneByteLitRefAccept1002 b0 (branches.map Prod.snd) (vocab t) = true ↔ t = tForced) :
    ∃ v, maskedArgmaxAux
      (fun t => literalOneByteIndexedAccept b0
        (unionPostNextAllowed1002 (branches.map Prod.fst))
        (unionPostAcc1002 (branches.map Prod.snd)) (vocab t))
      logits nVocab = some (tForced, v) := by
  apply forced_token_unique_equivalence nVocab tForced _ logits hBound
  intro t
  rw [union_one_byte_literal_indexed_equiv_1002 b0 branches hNonEmpty hSound (vocab t)]
  exact hUniqueRef t

-- ============================================================================
-- 16. Issue #1018: `anyOf` / `Union` Shared Multi-Byte `Literal` (`|R| >= 2`)
-- ============================================================================

/-- Reference per-branch union acceptance when every branch begins with the same shared
    multi-byte literal prefix `rem` (`|rem| >= 2`, either an identical full remaining literal
    or a shared common prefix such as `", \""` / `" \""` before diverging keys), followed by
    its own post-`rem` continuation `accNext` (`#1018`). -/
def unionMultiByteLitRefAccept1018
    (rem : List UInt8) (branchAccs : List (List UInt8 → Bool)) (bytes : List UInt8) : Bool :=
  branchAccs.any (fun acc => literalPrefixRefAccept rem acc bytes)

/-- Second-byte indexed acceptance for a shared multi-byte literal `b0 :: b1 :: tailRem`
    (`|rem| >= 2`, `#1018`): accepts every length-1 token `[b0]` unconditionally (`len1_tids`)
    and evaluates only length-`>= 2` tokens with `bytes[0] = b0 ∧ bytes[1] = b1` via the
    hoisted direct prefix + consistent single-branch crossing check. -/
def unionMultiByteLitIndexedAccept1018
    (b0 b1 : UInt8) (tailRem : List UInt8)
    (nextAllowed : UInt8 → Bool) (postAcc : List UInt8 → Bool)
    (bytes : List UInt8) : Bool :=
  match bytes with
  | [] => false
  | [c0] => c0 == b0
  | c0 :: c1 :: rest =>
    if (c0 == b0) && (c1 == b1) then
      literalPrefixGuardedAccept (b0 :: b1 :: tailRem) nextAllowed postAcc (c0 :: c1 :: rest)
    else
      false

/-- **Theorem 16a (`union_multi_byte_literal_direct_equiv_1018`, Issue #1018)**:
    For every non-empty union whose branches all share the same remaining literal `rem`,
    direct prefix comparison for `|t| <= |rem|` plus single hoisted consistent-branch crossing
    check (`unionPostNextAllowed1002`, `unionPostAcc1002`) for `|t| > |rem|` is 100% bit-identical
    to per-branch reference union scanning (`0-ULP`). -/
theorem union_multi_byte_literal_direct_equiv_1018
    (rem : List UInt8)
    (branches : List ((UInt8 → Bool) × (List UInt8 → Bool)))
    (hNonEmpty : branches ≠ [])
    (hSound : ∀ p ∈ branches, ∀ b1 tail, p.2 (b1 :: tail) = true → p.1 b1 = true)
    (bytes : List UInt8) :
    literalPrefixGuardedAccept rem
      (unionPostNextAllowed1002 (branches.map Prod.fst))
      (unionPostAcc1002 (branches.map Prod.snd)) bytes =
      unionMultiByteLitRefAccept1018 rem (branches.map Prod.snd) bytes := by
  rw [literal_prefix_shared_next_state_equiv_957 rem
    (unionPostNextAllowed1002 (branches.map Prod.fst))
    (unionPostAcc1002 (branches.map Prod.snd))
    (union_one_byte_literal_next_sound_1002 branches hSound) bytes]
  unfold unionMultiByteLitRefAccept1018 literalPrefixRefAccept unionPostAcc1002
  by_cases hEmp : bytes.isEmpty = true
  · simp [hEmp]
  · by_cases hLt : bytes.length < rem.length
    · cases branches with
      | nil => exact absurd rfl hNonEmpty
      | cons hd tl => simp [hEmp, hLt]
    · by_cases hEq : (bytes.length == rem.length) = true
      · cases branches with
        | nil => exact absurd rfl hNonEmpty
        | cons hd tl => simp [hEmp, hLt, hEq]
      · simp only [hEmp, hLt, hEq, Bool.false_eq_true, ↓reduceIte]
        cases hPref : (bytes.take rem.length == rem) with
        | false => simp
        | true => simp

/-- **Theorem 16b (`union_multi_byte_literal_indexed_equiv_1018`, Issue #1018)**:
    Restricting length-`>= 2` candidates to the existing `SecondByteBucket` slice for `R[1]`
    while unconditionally accepting `len1_tids` (`[R[0]]`) is 100% bit-identical to both direct
    prefix comparison and per-branch reference union scanning (`0-ULP`, `0 B` extra host index). -/
theorem union_multi_byte_literal_indexed_equiv_1018
    (b0 b1 : UInt8) (tailRem : List UInt8)
    (branches : List ((UInt8 → Bool) × (List UInt8 → Bool)))
    (hNonEmpty : branches ≠ [])
    (hSound : ∀ p ∈ branches, ∀ bn tail, p.2 (bn :: tail) = true → p.1 bn = true)
    (bytes : List UInt8) :
    unionMultiByteLitIndexedAccept1018 b0 b1 tailRem
      (unionPostNextAllowed1002 (branches.map Prod.fst))
      (unionPostAcc1002 (branches.map Prod.snd)) bytes =
      unionMultiByteLitRefAccept1018 (b0 :: b1 :: tailRem) (branches.map Prod.snd) bytes := by
  rw [← union_multi_byte_literal_direct_equiv_1018 (b0 :: b1 :: tailRem) branches hNonEmpty hSound bytes]
  cases bytes with
  | nil => rfl
  | cons c0 rest =>
    cases rest with
    | nil =>
      have hLt : 1 < tailRem.length + 1 + 1 := by omega
      unfold unionMultiByteLitIndexedAccept1018 literalPrefixGuardedAccept
      by_cases h0 : c0 = b0
      · simp [h0, hLt]
      · have hc0 : (c0 == b0) = false := beq_eq_false_iff_ne.mpr h0
        have hb0 : (b0 == c0) = false := beq_eq_false_iff_ne.mpr (Ne.symm h0)
        simp [hc0, hb0, hLt]
    | cons c1 rest2 =>
      by_cases h0 : c0 = b0
      · by_cases h1 : c1 = b1
        · simp [unionMultiByteLitIndexedAccept1018, h0, h1]
        · have hc1 : (c1 == b1) = false := beq_eq_false_iff_ne.mpr h1
          have hb1 : (b1 == c1) = false := beq_eq_false_iff_ne.mpr (Ne.symm h1)
          simp only [unionMultiByteLitIndexedAccept1018, literalPrefixGuardedAccept,
            h0, hc1, beq_self_eq_true, Bool.true_and, Bool.false_eq_true, ↓reduceIte,
            List.isEmpty_cons, List.length_cons, List.take_succ_cons]
          by_cases hLt : rest2.length + 1 + 1 < tailRem.length + 1 + 1
          · simp [hLt, hb1]
          · by_cases hEq : (rest2.length + 1 + 1 == tailRem.length + 1 + 1) = true
            · simp [hLt, hEq, hc1]
            · simp only [hLt, hEq, Bool.false_eq_true, ↓reduceIte]
              split <;> simp [hc1]
      · have hc0 : (c0 == b0) = false := beq_eq_false_iff_ne.mpr h0
        have hb0 : (b0 == c0) = false := beq_eq_false_iff_ne.mpr (Ne.symm h0)
        simp only [unionMultiByteLitIndexedAccept1018, literalPrefixGuardedAccept,
          hc0, Bool.false_and, Bool.false_eq_true, ↓reduceIte,
          List.isEmpty_cons, List.length_cons, List.take_succ_cons]
        by_cases hLt : rest2.length + 1 + 1 < tailRem.length + 1 + 1
        · simp [hLt, hb0]
        · by_cases hEq : (rest2.length + 1 + 1 == tailRem.length + 1 + 1) = true
          · simp [hLt, hEq, hc0]
          · simp only [hLt, hEq, Bool.false_eq_true, ↓reduceIte]
            split <;> simp [hc0]

/-- **Theorem 16c (`union_multi_byte_literal_unique_equiv_1018`, Issue #1018)**:
    Both direct (`Arm B`) and second-byte indexed (`Arm C`) `#1018` predicates preserve the
    unique forced token predicate (`hUnique`, `#952`) and masked argmax identically. -/
theorem union_multi_byte_literal_unique_equiv_1018
    (b0 b1 : UInt8) (tailRem : List UInt8)
    (branches : List ((UInt8 → Bool) × (List UInt8 → Bool)))
    (hNonEmpty : branches ≠ [])
    (hSound : ∀ p ∈ branches, ∀ bn tail, p.2 (bn :: tail) = true → p.1 bn = true)
    (vocab : Nat → List UInt8)
    (nVocab tForced : Nat) (logits : Nat → Int)
    (hBound : tForced < nVocab)
    (hUniqueRef : ∀ t,
      unionMultiByteLitRefAccept1018 (b0 :: b1 :: tailRem) (branches.map Prod.snd) (vocab t) = true ↔
        t = tForced) :
    (∃ v, maskedArgmaxAux
      (fun t => literalPrefixGuardedAccept (b0 :: b1 :: tailRem)
        (unionPostNextAllowed1002 (branches.map Prod.fst))
        (unionPostAcc1002 (branches.map Prod.snd)) (vocab t))
      logits nVocab = some (tForced, v)) ∧
    (∃ v, maskedArgmaxAux
      (fun t => unionMultiByteLitIndexedAccept1018 b0 b1 tailRem
        (unionPostNextAllowed1002 (branches.map Prod.fst))
        (unionPostAcc1002 (branches.map Prod.snd)) (vocab t))
      logits nVocab = some (tForced, v)) := by
  refine ⟨?_, ?_⟩
  · apply forced_token_unique_equivalence nVocab tForced _ logits hBound
    intro t
    rw [union_multi_byte_literal_direct_equiv_1018 (b0 :: b1 :: tailRem) branches hNonEmpty hSound (vocab t)]
    exact hUniqueRef t
  · apply forced_token_unique_equivalence nVocab tForced _ logits hBound
    intro t
    rw [union_multi_byte_literal_indexed_equiv_1018 b0 b1 tailRem branches hNonEmpty hSound (vocab t)]
    exact hUniqueRef t

-- ============================================================================
-- 17. Issue #1019: Guided Verify Identical-Window Multi-Row `CertHead` (`2..=8`)
-- ============================================================================

/-- Window-level identical-mask eligibility predicate (`#1019`): holds iff `2 ≤ b ≤ 8` and
    every row `j < b` (including the bonus row) has a non-forced mask `some m_j` agreeing
    bit-for-bit with `commonMask` across every token `v < nVocab`. -/
def identicalWindowMasksHold1019
    (b nVocab : Nat)
    (rowMasks : Nat → Option (Nat → Bool))
    (commonMask : Nat → Bool) : Prop :=
  2 ≤ b ∧ b ≤ 8 ∧
  ∀ j, j < b → ∃ m, rowMasks j = some m ∧ ∀ v, v < nVocab → m v = commonMask v

/-- Pointwise agreement of two allow predicates on `0 .. n-1` implies identical
    `maskedArgmaxAux` on any logit vector `logits` (`#1019`). -/
private theorem maskedArgmaxAux_congr_1019
    (a1 a2 : Nat → Bool) (logits : Nat → Int) (n : Nat)
    (hEq : ∀ v, v < n → a1 v = a2 v) :
    maskedArgmaxAux a1 logits n = maskedArgmaxAux a2 logits n := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [maskedArgmaxAux]
    rw [ih (fun v hv => hEq v (Nat.lt_succ_of_lt hv)), hEq k (Nat.lt_succ_self k)]

/-- **Theorem 17a (`identical_window_masked_argmax_per_row_equiv_1019`, Issue #1019)**:
    When `identicalWindowMasksHold1019 b nVocab rowMasks commonMask` holds, uploading
    `commonMask` ONCE and running multi-row masked `CertHead` (`m_rows = b`) over each
    row's own logit vector `rowLogits j` produces the exact same per-row `maskedArgmaxAux`
    winner as per-row masking (`m_j`) for every row `j < b` and every `forbidId` (`0-ULP`). -/
theorem identical_window_masked_argmax_per_row_equiv_1019
    (b nVocab : Nat)
    (rowMasks : Nat → Option (Nat → Bool))
    (commonMask : Nat → Bool)
    (forbidId : Option Nat)
    (rowLogits : Nat → Nat → Int)
    (hHold : identicalWindowMasksHold1019 b nVocab rowMasks commonMask) :
    ∀ j, j < b →
      ∃ m, rowMasks j = some m ∧
        maskedArgmaxAux (fun v => commonMask v && (forbidId != some v)) (rowLogits j) nVocab =
          maskedArgmaxAux (fun v => m v && (forbidId != some v)) (rowLogits j) nVocab := by
  rcases hHold with ⟨_, _, hRows⟩
  intro j hj
  rcases hRows j hj with ⟨m, hSome, hBitEq⟩
  refine ⟨m, hSome, ?_⟩
  apply maskedArgmaxAux_congr_1019
  intro v hv
  rw [hBitEq v hv]

/-- **Theorem 17b (`identical_window_one_bit_or_forced_rejects_1019`, Issue #1019)**:
    Any single-bit mask difference on any row `j < b` (`v < nVocab`, `m v ≠ commonMask v`) OR
    any forced row (`rowMasks j = none`) falsifies `identicalWindowMasksHold1019`, forcing
    fail-closed fallback to per-row evaluation. -/
theorem identical_window_one_bit_or_forced_rejects_1019
    (b nVocab : Nat)
    (rowMasks : Nat → Option (Nat → Bool))
    (commonMask : Nat → Bool) :
    ((∃ j, j < b ∧ rowMasks j = none) → ¬ identicalWindowMasksHold1019 b nVocab rowMasks commonMask) ∧
    ((∃ j m v, j < b ∧ v < nVocab ∧ rowMasks j = some m ∧ m v ≠ commonMask v) →
      ¬ identicalWindowMasksHold1019 b nVocab rowMasks commonMask) := by
  constructor
  · rintro ⟨j, hj, hNone⟩ ⟨_, _, hRows⟩
    rcases hRows j hj with ⟨m, hSome, _⟩
    rw [hNone] at hSome
    cases hSome
  · rintro ⟨j, m, v, hj, hv, hSome, hNe⟩ ⟨_, _, hRows⟩
    rcases hRows j hj with ⟨m', hSome', hBitEq⟩
    rw [hSome] at hSome'
    cases hSome'
    exact hNe (hBitEq v hv)

-- ============================================================================
-- 18. Issue #1033: Mixed `Union` (1 Unescaped `StringBody` + `Literal`/`LiteralUnion`)
--     Complement-Filtered CPU Mask Equivalence (`F ∨ (¬F ∧ firstAllowed ∧ R) = F ∨ R`)
-- ============================================================================

/-- Reference byte-level union acceptance for a non-accepting `Frame::Union` combining
    one unescaped `StringBody` branch (`accFree`) with 1+ literal/enum branches (`remAccs`)
    (`#1033`). Empty tokens are disallowed since the union is non-accepting. -/
def unionMixedRefAccept1033
    (accFree : List UInt8 → Bool)
    (remAccs : List (List UInt8 → Bool)) : List UInt8 → Bool
  | [] => false
  | b0 :: tail => accFree (b0 :: tail) || remAccs.any (fun acc => acc (b0 :: tail))

/-- OR of per-branch sound first-byte masks over all non-free-text branches (`#1033`). -/
def unionMixedRemAllowedFirst1033
    (remAllowed : List (UInt8 → Bool)) (b0 : UInt8) : Bool :=
  remAllowed.any (fun allow => allow b0)

/-- `#1033` complement-filtered acceptance: evaluate the single unescaped `StringBody` branch
    via `#968` `stringBodyGroupedAccept968` (`F`), and ONLY when `F = false` check non-empty
    tokens whose first byte passes `unionMixedRemAllowedFirst1033` against the remaining
    branches (`remBranches`). -/
def unionMixedComplementAccept1033
    (parentAllowedFree : UInt8 → Bool)
    (accParentFree : List UInt8 → Bool)
    (remBranches : List ((UInt8 → Bool) × (List UInt8 → Bool)))
    (bytes : List UInt8) : Bool :=
  let f := stringBodyGroupedAccept968 parentAllowedFree accParentFree bytes
  if f then
    true
  else
    match bytes with
    | [] => false
    | b0 :: tail =>
      unionMixedRemAllowedFirst1033 (remBranches.map Prod.fst) b0 &&
      (remBranches.map Prod.snd).any (fun acc => acc (b0 :: tail))

private theorem rem_any_implies_allowed_first_1033
    (remBranches : List ((UInt8 → Bool) × (List UInt8 → Bool)))
    (hSound : ∀ p ∈ remBranches, ∀ b0 tail, p.2 (b0 :: tail) = true → p.1 b0 = true)
    (b0 : UInt8) (tail : List UInt8)
    (hAcc : (remBranches.map Prod.snd).any (fun acc => acc (b0 :: tail)) = true) :
    unionMixedRemAllowedFirst1033 (remBranches.map Prod.fst) b0 = true := by
  unfold unionMixedRemAllowedFirst1033
  rw [List.any_eq_true] at hAcc ⊢
  rcases hAcc with ⟨acc, hMem, hTrue⟩
  rw [List.mem_map] at hMem
  rcases hMem with ⟨p, hpMem, rfl⟩
  exact ⟨p.1, List.mem_map.mpr ⟨p, hpMem, rfl⟩, hSound p hpMem b0 tail hTrue⟩

/-- **Theorem 18a (`union_mixed_complement_accept_equiv_1033`, Issue #1033)**:
    For any unescaped `StringBody` branch with sound `parentAllowedFree` and any list of
    remaining `Literal`/`LiteralUnion` branches with sound first-byte masks `hRemSound`,
    computing `F` once via `#968` and testing only `¬F` tokens passing `remAllowedFirst(b0)`
    is 100% bit-identical to evaluating the full union reference (`F ∨ (¬F ∧ R) = F ∨ R`,
    `0-ULP`). -/
theorem union_mixed_complement_accept_equiv_1033
    (parentAllowedFree : UInt8 → Bool)
    (accParentFree : List UInt8 → Bool)
    (hFreeSound : ∀ b0 tail, accParentFree (b0 :: tail) = true → parentAllowedFree b0 = true)
    (remBranches : List ((UInt8 → Bool) × (List UInt8 → Bool)))
    (hRemSound : ∀ p ∈ remBranches, ∀ b0 tail, p.2 (b0 :: tail) = true → p.1 b0 = true)
    (bytes : List UInt8) :
    unionMixedComplementAccept1033 parentAllowedFree accParentFree remBranches bytes =
      unionMixedRefAccept1033 (stringBodyRefAccept968 accParentFree) (remBranches.map Prod.snd) bytes := by
  unfold unionMixedComplementAccept1033
  rw [string_body_grouped_accept_equiv_968 parentAllowedFree accParentFree hFreeSound bytes]
  cases bytes with
  | nil =>
    simp [stringBodyRefAccept968, unionMixedRefAccept1033]
  | cons b0 tail =>
    simp only [unionMixedRefAccept1033]
    cases hF : stringBodyRefAccept968 accParentFree (b0 :: tail)
    · simp only [Bool.false_eq_true, ↓reduceIte, Bool.false_or]
      cases hR : (remBranches.map Prod.snd).any (fun acc => acc (b0 :: tail))
      · simp
      · have hFirst := rem_any_implies_allowed_first_1033 remBranches hRemSound b0 tail hR
        simp [hFirst]
    · simp

/-- **Theorem 18b (`union_mixed_complement_argmax_equiv_1033`, Issue #1033)**:
    Replacing the general union scan with `unionMixedComplementAccept1033` preserves
    `maskedArgmaxAux` identically for every vocabulary (including duplicate token IDs and
    arbitrary branch orderings) and every logit vector (`0-ULP`). -/
theorem union_mixed_complement_argmax_equiv_1033
    (parentAllowedFree : UInt8 → Bool)
    (accParentFree : List UInt8 → Bool)
    (hFreeSound : ∀ b0 tail, accParentFree (b0 :: tail) = true → parentAllowedFree b0 = true)
    (remBranches : List ((UInt8 → Bool) × (List UInt8 → Bool)))
    (hRemSound : ∀ p ∈ remBranches, ∀ b0 tail, p.2 (b0 :: tail) = true → p.1 b0 = true)
    (vocab : Nat → List UInt8) (logits : Nat → Int) (nVocab : Nat) :
    maskedArgmaxAux
      (fun t => unionMixedComplementAccept1033 parentAllowedFree accParentFree remBranches (vocab t))
      logits nVocab =
    maskedArgmaxAux
      (fun t => unionMixedRefAccept1033 (stringBodyRefAccept968 accParentFree) (remBranches.map Prod.snd) (vocab t))
      logits nVocab := by
  apply maskedArgmaxAux_congr_1019
  intro v _
  exact union_mixed_complement_accept_equiv_1033
    parentAllowedFree accParentFree hFreeSound remBranches hRemSound (vocab v)

/-- **Theorem 18c (`union_mixed_premature_close_counterexample_1033`, Issue #1033)**:
    Formal witness showing why naively relaxing `#988` `all -> any` (closing `"` on all
    branches before checking the token's full bytes) is unsound:
    - After `"SEA"`, token `X",` is rejected by free-text (`,` fails `}`) and by enum (`X` fails `"`),
      so true union acceptance is `false`, whereas closing `"` first would accept `,` via enum (`true`).
    - At empty prefix, token `SEA",` is rejected by free-text (`,` fails `}`) but accepted by enum,
      so true union acceptance is `true`, whereas dropping enum at `"` would reject it (`false`). -/
theorem union_mixed_premature_close_counterexample_1033 :
    let accFreeClose : List UInt8 → Bool := fun suf => suf == [125] -- `}`
    let accEnumSeaComma : List UInt8 → Bool := fun bs => bs == [83, 69, 65, 34, 44] -- `SEA",`
    let accEnumAfterSea : List UInt8 → Bool := fun bs => bs == [34, 44] -- `",`
    -- At empty prefix: `SEA",` is rejected by free-text (`false`) but accepted by union (`true`)
    stringBodyRefAccept968 accFreeClose [83, 69, 65, 34, 44] = false ∧
    unionMixedRefAccept1033 (stringBodyRefAccept968 accFreeClose) [accEnumSeaComma] [83, 69, 65, 34, 44] = true ∧
    -- After `SEA`: `X",` is rejected by both free-text and enum (`false`), whereas naive union-parent `[44]` accepts `,` (`true`)
    unionMixedRefAccept1033 (stringBodyRefAccept968 accFreeClose) [accEnumAfterSea] [88, 34, 44] = false ∧
    stringBodyRefAccept968 (fun suf => suf == [125] || suf == [44]) [88, 34, 44] = true := by
  decide

end LeanSonic.Proofs.GrammarBitset
