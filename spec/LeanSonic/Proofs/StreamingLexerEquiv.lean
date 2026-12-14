/-
  LeanSonic — Velvet/Loom-Style Monadic Streaming Lexer, BPE LUT & Cursor Observational Equivalence
  ==================================================================================================
  Issue `#832`:
  Clean-room formal verification inspired by:
  - Velvet (`verse-lab/velvet`, Apache-2.0, CAV 2026) & Loom (`verse-lab/loom`, Apache-2.0):
    shallowly embedded `StateM` monadic verification of imperative loop invariants and
    chunk-split observational equivalence.
  - ProofWright (`arXiv:2511.12294`): kernel / streaming contract separation invariants.

  Models and proves:
  1. Arbitrary chunk-split observational equivalence for any `StateM`-modeled streaming lexer /
     UTF-8 / BPE cursor (`runChunksM step chunks = runOneShotM step chunks.flatten`), covering
     empty chunks, single-byte splits, UTF-8 multi-byte boundaries, and mid-stream truncation.
  2. 65,536-entry `u16` BPE pair-LUT (`(a << 8) | b`) totality, injectivity, and lookup
     observational equivalence against linear pair-rank search (`#799` / `#823`).
  3. `PrefixTokenCache` longest-prefix soundness & maximality (`#828`) and yielded-vs-restored
     streaming cursor separation invariants (`#801` / `#831`).

  All theorems are 100% kernel-checked (`0 sorry`, `0 native_decide`, `0` custom axioms)
  and accepted by `leanchecker` and `con-ron --verified`.
-/

namespace LeanSonic.Proofs.StreamingLexerEquiv

/-! ## 1. Monadic `StateM` Streaming Observational Equivalence (Velvet / Loom Pattern) -/

/-- Lift a single-element imperative state transition `step : σ → α → List β × σ` into `StateM`. -/
def stepM {σ α β : Type} (step : σ → α → List β × σ) (a : α) : StateM σ (List β) :=
  fun s => step s a

/-- One-shot sequential streaming execution over an input list `xs : List α` in `StateM σ`. -/
def runOneShotM {σ α β : Type} (step : σ → α → List β × σ) : List α → StateM σ (List β)
  | [] => pure []
  | x :: xs => do
      let out1 ← stepM step x
      let out2 ← runOneShotM step xs
      pure (out1 ++ out2)

/-- Chunked streaming execution over an arbitrary partition `chunks : List (List α)` in `StateM σ`. -/
def runChunksM {σ α β : Type} (step : σ → α → List β × σ) : List (List α) → StateM σ (List β)
  | [] => pure []
  | c :: cs => do
      let out1 ← runOneShotM step c
      let out2 ← runChunksM step cs
      pure (out1 ++ out2)

/-- **Theorem 1 (`stream_oneshot_append_homomorphism`)**: Monadic one-shot execution over
    `xs ++ ys` splits identically into running `xs` followed by running `ys` from the
    resulting cursor state (Kleisli homomorphism). -/
theorem stream_oneshot_append_homomorphism {σ α β : Type}
    (step : σ → α → List β × σ) (xs ys : List α) (s0 : σ) :
    (runOneShotM step (xs ++ ys)).run s0 =
      let r1 := (runOneShotM step xs).run s0
      let r2 := (runOneShotM step ys).run r1.2
      (r1.1 ++ r2.1, r2.2) := by
  induction xs generalizing s0 with
  | nil =>
    simp [runOneShotM, StateT.run, pure, StateT.pure]
    rfl
  | cons x tl ih =>
    simp only [List.cons_append, runOneShotM, stepM, StateT.run, bind, StateT.bind, pure,
      StateT.pure]
    have hih := ih (step s0 x).2
    simp only [StateT.run] at hih
    rw [hih]
    cases htl : runOneShotM step tl (step s0 x).2 with
    | mk o1 s1 =>
      cases hys : runOneShotM step ys s1 with
      | mk o2 s2 =>
        simp [List.append_assoc]

/-- **Theorem 2 (`stream_chunks_obs_equiv_oneshot`)**: For ANY streaming state machine `step`,
    ANY initial cursor state `s0`, and ANY arbitrary chunking `chunks : List (List α)`
    (including empty chunks, 1-byte chunks, or UTF-8 boundary splits), chunked execution
    produces the EXACT same emitted stream AND final cursor state as one-shot execution
    on `chunks.flatten`. -/
theorem stream_chunks_obs_equiv_oneshot {σ α β : Type}
    (step : σ → α → List β × σ) (chunks : List (List α)) (s0 : σ) :
    (runChunksM step chunks).run s0 = (runOneShotM step chunks.flatten).run s0 := by
  induction chunks generalizing s0 with
  | nil =>
    simp [runChunksM, runOneShotM, List.flatten]
  | cons c cs ih =>
    simp only [runChunksM, List.flatten_cons, StateT.run, bind, StateT.bind, pure, StateT.pure]
    have happ := stream_oneshot_append_homomorphism step c cs.flatten s0
    simp only [StateT.run] at happ
    rw [happ]
    cases hc : runOneShotM step c s0 with
    | mk o1 s1 =>
      dsimp only
      have hih := ih s1
      simp only [StateT.run] at hih
      rw [hih]
      cases hcs : runOneShotM step cs.flatten s1 with
      | mk o2 s2 => rfl

/-- **Theorem 3 (`stream_splitAt_obs_equiv`)**: Splitting any input `xs` at an arbitrary
    byte/token offset `k` into `[xs.take k, xs.drop k]` is observationally identical to
    one-shot execution over `xs`. -/
theorem stream_splitAt_obs_equiv {σ α β : Type}
    (step : σ → α → List β × σ) (k : Nat) (xs : List α) (s0 : σ) :
    (runChunksM step [xs.take k, xs.drop k]).run s0 = (runOneShotM step xs).run s0 := by
  rw [stream_chunks_obs_equiv_oneshot]
  simp [List.flatten, List.take_append_drop]

/-- **Theorem 4 (`stream_empty_chunk_identity`)**: Inserting an empty chunk `[]` anywhere in a
    chunk stream is a strict observational identity (`0` state leak, `0` spurious emission). -/
theorem stream_empty_chunk_identity {σ α β : Type}
    (step : σ → α → List β × σ) (pre post : List (List α)) (s0 : σ) :
    (runChunksM step (pre ++ [[]] ++ post)).run s0 =
      (runChunksM step (pre ++ post)).run s0 := by
  rw [stream_chunks_obs_equiv_oneshot, stream_chunks_obs_equiv_oneshot]
  simp [List.flatten_append]

/-! ## 2. 65,536-Entry BPE Pair-LUT Totality, Injectivity & Lookup Equivalence (`#799`/`#823`) -/

/-- Direct `u16` pair-LUT index `(a << 8) | b` for byte pairs `(a, b) : UInt8 × UInt8`. -/
def bpePairKey (a b : UInt8) : Nat :=
  a.toNat * 256 + b.toNat

/-- **Theorem 5 (`bpe_pair_key_in_bounds`)**: Every byte pair `(a, b)` maps strictly within
    the `65,536`-entry flat LUT `[0, 65536)`. -/
theorem bpe_pair_key_in_bounds (a b : UInt8) : bpePairKey a b < 65536 := by
  unfold bpePairKey
  have ha : a.toNat < 256 := a.toBitVec.isLt
  have hb : b.toNat < 256 := b.toBitVec.isLt
  omega

/-- **Theorem 6 (`bpe_pair_key_injective`)**: The flat `u16` pair-LUT index is collision-free
    (strictly injective over all `256 × 256 = 65,536` byte pairs). -/
theorem bpe_pair_key_injective (a1 b1 a2 b2 : UInt8)
    (h : bpePairKey a1 b1 = bpePairKey a2 b2) : a1 = a2 ∧ b1 = b2 := by
  unfold bpePairKey at h
  have hb1 : b1.toNat < 256 := b1.toBitVec.isLt
  have hb2 : b2.toNat < 256 := b2.toBitVec.isLt
  have haEq : a1.toNat = a2.toNat := by omega
  have hbEq : b1.toNat = b2.toNat := by omega
  constructor
  · exact UInt8.eq_of_toBitVec_eq (BitVec.eq_of_toNat_eq haEq)
  · exact UInt8.eq_of_toBitVec_eq (BitVec.eq_of_toNat_eq hbEq)

/-- Linear reference pair-rank lookup in a BPE merge table. -/
def linearPairRank : List (UInt8 × UInt8 × Nat) → UInt8 → UInt8 → Option Nat
  | [], _, _ => none
  | (pa, pb, rk) :: rest, a, b =>
      if pa == a && pb == b then some rk else linearPairRank rest a b

/-- Flat 65,536-keyed LUT builder (functional model of the precomputed O(1) array). -/
def buildPairLut : List (UInt8 × UInt8 × Nat) → (Nat → Option Nat)
  | [] => fun _ => none
  | (pa, pb, rk) :: rest =>
      let tailLut := buildPairLut rest
      fun idx => if idx == bpePairKey pa pb then some rk else tailLut idx

/-- **Theorem 7 (`bpe_lut_lookup_obs_equiv_linear`)**: O(1) flat LUT indexing at
    `bpePairKey a b` returns the EXACT same merge rank as linear scan over the BPE merge list. -/
theorem bpe_lut_lookup_obs_equiv_linear (merges : List (UInt8 × UInt8 × Nat)) (a b : UInt8) :
    buildPairLut merges (bpePairKey a b) = linearPairRank merges a b := by
  induction merges with
  | nil => rfl
  | cons hd tl ih =>
    rcases hd with ⟨pa, pb, rk⟩
    simp only [buildPairLut, linearPairRank]
    by_cases hKey : bpePairKey a b == bpePairKey pa pb
    · have hEq : bpePairKey a b = bpePairKey pa pb := by simpa using hKey
      have ⟨ha, hb⟩ := bpe_pair_key_injective a b pa pb hEq
      subst ha; subst hb
      simp
    · have hNe : bpePairKey a b ≠ bpePairKey pa pb := by simpa using hKey
      have hPairNe : ¬(pa == a && pb == b) = true := by
        intro hT
        simp only [Bool.and_eq_true, beq_iff_eq] at hT
        rcases hT with ⟨rfl, rfl⟩
        exact hNe rfl
      simp [hKey, hPairNe, ih]

/-! ## 3. `PrefixTokenCache` Longest-Prefix & Yielded-vs-Restored Cursor Separation (`#801`/`#828`/`#831`) -/

/-- Exact longest common prefix length of two token sequences. -/
def commonPrefixLen : List Nat → List Nat → Nat
  | [], _ => 0
  | _, [] => 0
  | x :: xs, y :: ys => if x = y then 1 + commonPrefixLen xs ys else 0

/-- **Theorem 8 (`prefix_cache_len_bounded_and_exact`)**: `commonPrefixLen xs ys` is bounded
    by `min xs.length ys.length` AND `xs.take n = ys.take n` holds bit-for-bit. -/
theorem prefix_cache_len_bounded_and_exact (xs ys : List Nat) :
    let n := commonPrefixLen xs ys
    n ≤ xs.length ∧ n ≤ ys.length ∧ xs.take n = ys.take n := by
  induction xs generalizing ys with
  | nil =>
    simp [commonPrefixLen]
  | cons x xtl ih =>
    cases ys with
    | nil => simp [commonPrefixLen]
    | cons y ytl =>
      by_cases hxy : x = y
      · subst hxy
        have ⟨h1, h2, h3⟩ := ih ytl
        simp only [commonPrefixLen, ite_true, List.length_cons]
        refine ⟨by omega, by omega, ?_⟩
        rw [Nat.add_comm, List.take_succ_cons, List.take_succ_cons, h3]
      · simp [commonPrefixLen, hxy]

/-- **Theorem 9 (`prefix_cache_len_maximal`)**: Any shared prefix of length `k` satisfies
    `k ≤ commonPrefixLen xs ys` (maximality of `PrefixTokenCache` longest-prefix matching). -/
theorem prefix_cache_len_maximal (xs ys : List Nat) (k : Nat)
    (hkx : k ≤ xs.length) (hky : k ≤ ys.length)
    (heq : xs.take k = ys.take k) :
    k ≤ commonPrefixLen xs ys := by
  induction xs generalizing ys k with
  | nil =>
    simp only [List.length_nil] at hkx
    omega
  | cons x xtl ih =>
    cases ys with
    | nil =>
      simp only [List.length_nil] at hky
      omega
    | cons y ytl =>
      cases k with
      | zero => exact Nat.zero_le _
      | succ k' =>
        simp only [List.take_succ_cons, List.cons.injEq] at heq
        rcases heq with ⟨rfl, htl⟩
        simp only [List.length_cons] at hkx hky
        simp only [commonPrefixLen, ite_true]
        have hrec := ih ytl k' (by omega) (by omega) htl
        omega

/-- Separation state for yielded-vs-restored prompt/decode cursors (`#801` / `#831`). -/
structure CursorSeparation where
  promptLen      : Nat
  restoredCursor : Nat
  yieldedCursor  : Nat
  hYieldLeRest   : yieldedCursor ≤ restoredCursor
  hRestLePrompt  : restoredCursor ≤ promptLen

/-- Advance `restoredCursor` after restoring a cached prefix of length `matched ≤ promptLen`. -/
def advanceRestored (c : CursorSeparation) (matched : Nat)
    (hGe : c.restoredCursor ≤ matched) (hLe : matched ≤ c.promptLen) : CursorSeparation :=
  { promptLen := c.promptLen
  , restoredCursor := matched
  , yieldedCursor := c.yieldedCursor
  , hYieldLeRest := Nat.le_trans c.hYieldLeRest hGe
  , hRestLePrompt := hLe }

/-- Advance `yieldedCursor` by `delta` tokens without crossing `restoredCursor`. -/
def advanceYielded (c : CursorSeparation) (delta : Nat) : CursorSeparation :=
  let next := Nat.min c.restoredCursor (c.yieldedCursor + delta)
  { promptLen := c.promptLen
  , restoredCursor := c.restoredCursor
  , yieldedCursor := next
  , hYieldLeRest := Nat.min_le_left _ _
  , hRestLePrompt := c.hRestLePrompt }

/-- **Theorem 10 (`cursor_separation_invariant_preserved`)**: Restoring a cached prefix and
    yielding streaming tokens monotonically preserves `yieldedCursor ≤ restoredCursor ≤ promptLen`
    and never leaks un-restored suffix tokens past `restoredCursor`. -/
theorem cursor_separation_invariant_preserved (c : CursorSeparation)
    (matched delta : Nat)
    (hGe : c.restoredCursor ≤ matched) (hLe : matched ≤ c.promptLen) :
    let c1 := advanceRestored c matched hGe hLe
    let c2 := advanceYielded c1 delta
    c.yieldedCursor ≤ c2.yieldedCursor ∧
    c2.yieldedCursor ≤ c2.restoredCursor ∧
    c2.restoredCursor ≤ c2.promptLen ∧
    c2.restoredCursor = matched := by
  dsimp only [advanceRestored, advanceYielded]
  refine ⟨?_, Nat.min_le_left _ _, hLe, rfl⟩
  exact Nat.le_min.mpr ⟨Nat.le_trans c.hYieldLeRest hGe, Nat.le_add_right _ _⟩

end LeanSonic.Proofs.StreamingLexerEquiv
