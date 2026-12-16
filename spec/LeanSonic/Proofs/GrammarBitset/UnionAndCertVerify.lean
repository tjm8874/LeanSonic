import LeanSonic.Proofs.GrammarBitset.StringAndJsonObj

namespace LeanSonic.Proofs.GrammarBitset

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
