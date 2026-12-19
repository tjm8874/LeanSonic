import LeanSonic.Proofs.HadamardKvStickySlot.DiskEvictAndPrefixReuse

namespace LeanSonic.Proofs

open LeanSonic

-- ============================================================================
-- Issue #1058: Cold Single-Flight 0-ULP Aligned Shared Prefix Position Selection
-- ============================================================================

/-- Checks whether a candidate single-flight shared boundary `k` (`≥ 512`) passes `#1032`'s
    `canReuseQwen4PrefixZeroUlp1032` guard for BOTH `leaderLen` and `followerLen` (`#1058`). -/
def singleFlightPairOk1058
    (leaderLen followerLen k maxB : Nat) (isExactFp32 : Bool) : Bool :=
  decide (512 ≤ k) &&
    canReuseQwen4PrefixZeroUlp1032 leaderLen k maxB isExactFp32 false &&
    canReuseQwen4PrefixZeroUlp1032 followerLen k maxB isExactFp32 false

/-- Issue `#1058`: Closed-form `O(1)` selector for the LARGEST `0-ULP`-valid single-flight
    shared prefix boundary `K` (`512 ≤ K ≤ min lcp (min (leaderLen - 1) (followerLen - 1))`,
    `K % 64 = 0`) that passes `#1032` for both `leaderLen` and `followerLen`, or `0` if none exists.

    Because `canReuseQwen4PrefixZeroUlp1032` for `64`-aligned `K ≥ 512` (with `maxB ≥ 64, maxB % 64 = 0`)
    holds iff `K % maxB = 0 ∨ (lastChunk(len, maxB) ≥ 32 ∧ lastChunk(len - K, maxB) ≥ 32)`,
    stepping down by `64` from `k0 = (h / 64) * 64` hits at most one forbidden `[1..31]` residue
    per prompt, so checking `{k0, k0 - 64, k0 - 128, (h / maxB) * maxB}` is provably optimal. -/
def selectSingleFlightSharedPosPair1058
    (leaderLen followerLen lcp maxB : Nat) (isExactFp32 : Bool) : Nat :=
  if !isExactFp32 || maxB < 64 || maxB % 64 != 0 || leaderLen < 515 || followerLen < 515 then
    0
  else
    let h := Nat.min lcp (Nat.min (leaderLen - 3) (followerLen - 3))
    if h < 512 then
      0
    else
      let k0 := (h / 64) * 64
      if singleFlightPairOk1058 leaderLen followerLen k0 maxB true then
        k0
      else
        let k1 := k0 - 64
        if singleFlightPairOk1058 leaderLen followerLen k1 maxB true then
          k1
        else
          let k2 := k0 - 128
          if singleFlightPairOk1058 leaderLen followerLen k2 maxB true then
            k2
          else
            let km := (h / maxB) * maxB
            if singleFlightPairOk1058 leaderLen followerLen km maxB true then
              km
            else
              0

theorem canReuse1032_props_of_true
    (promptLen k maxB : Nat)
    (hGe : 512 ≤ k)
    (hOk : canReuseQwen4PrefixZeroUlp1032 promptLen k maxB true false = true) :
    k + 3 ≤ promptLen ∧ k % 64 = 0 ∧ 64 ≤ maxB ∧ maxB % 64 = 0 := by
  unfold canReuseQwen4PrefixZeroUlp1032 qwen4WyPrefillMinBatch1032 qwen4WyChunkStride1032 at hOk
  by_cases hle : promptLen ≤ k
  · simp [hle] at hOk
  · have hlt : k < promptLen := by omega
    have hk0 : k ≠ 0 := by omega
    have hnot32 : ¬ promptLen < 32 := by omega
    simp only [Bool.not_true, Bool.false_or, hk0, hle, hnot32, decide_false,
      Bool.false_eq_true, ↓reduceIte, Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq] at hOk
    have hs3 : 3 ≤ promptLen - k := by
      rcases hOk.2 with ⟨hs, _⟩ | ⟨_, hlc⟩
      · exact hs
      · dsimp only [qwen4LastChunkLen1032] at hlc
        have hmb0 : maxB ≠ 0 := by omega
        simp only [hmb0, ite_false] at hlc
        by_cases h0 : (promptLen - k) % maxB = 0
        · have := Nat.le_of_dvd (by omega) (Nat.dvd_of_mod_eq_zero h0); omega
        · simp only [h0, ite_false] at hlc
          have := Nat.mod_le (promptLen - k) maxB; omega
    exact ⟨by omega, hOk.1.1.1.2, hOk.1.1.2, hOk.1.2⟩

theorem sound_of_pairOk_le_h
    (leaderLen followerLen lcp maxB k : Nat)
    (hLeLcp : k ≤ lcp)
    (hOk : singleFlightPairOk1058 leaderLen followerLen k maxB true = true) :
    512 ≤ k ∧ k % 64 = 0 ∧ k < leaderLen ∧ k < followerLen ∧ k ≤ lcp ∧
    True ∧
    canReuseQwen4PrefixZeroUlp1032 leaderLen k maxB true false = true ∧
    canReuseQwen4PrefixZeroUlp1032 followerLen k maxB true false = true := by
  unfold singleFlightPairOk1058 at hOk
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hOk
  have hpL := canReuse1032_props_of_true leaderLen k maxB hOk.1.1 hOk.1.2
  have hpF := canReuse1032_props_of_true followerLen k maxB hOk.1.1 hOk.2
  exact ⟨hOk.1.1, hpL.2.1, by omega, by omega, hLeLcp, trivial, hOk.1.2, hOk.2⟩

theorem single_flight_pair_1058_sound_core
    (leaderLen followerLen lcp maxB h : Nat)
    (hLeLcp : h ≤ lcp) (hMbPos : 0 < maxB)
    (hPos : (if singleFlightPairOk1058 leaderLen followerLen ((h / 64) * 64) maxB true = true then (h / 64) * 64
      else if singleFlightPairOk1058 leaderLen followerLen ((h / 64) * 64 - 64) maxB true = true then (h / 64) * 64 - 64
      else if singleFlightPairOk1058 leaderLen followerLen ((h / 64) * 64 - 128) maxB true = true then (h / 64) * 64 - 128
      else if singleFlightPairOk1058 leaderLen followerLen ((h / maxB) * maxB) maxB true = true then (h / maxB) * maxB
      else 0) > 0) :
    let k := if singleFlightPairOk1058 leaderLen followerLen ((h / 64) * 64) maxB true = true then (h / 64) * 64
      else if singleFlightPairOk1058 leaderLen followerLen ((h / 64) * 64 - 64) maxB true = true then (h / 64) * 64 - 64
      else if singleFlightPairOk1058 leaderLen followerLen ((h / 64) * 64 - 128) maxB true = true then (h / 64) * 64 - 128
      else if singleFlightPairOk1058 leaderLen followerLen ((h / maxB) * maxB) maxB true = true then (h / maxB) * maxB
      else 0
    512 ≤ k ∧ k % 64 = 0 ∧ k < leaderLen ∧ k < followerLen ∧ k ≤ lcp ∧ True ∧
    canReuseQwen4PrefixZeroUlp1032 leaderLen k maxB true false = true ∧
    canReuseQwen4PrefixZeroUlp1032 followerLen k maxB true false = true := by
  have _ := hMbPos
  by_cases h0 : singleFlightPairOk1058 leaderLen followerLen ((h / 64) * 64) maxB true = true
  · simp only [h0, ↓reduceIte]
    exact sound_of_pairOk_le_h leaderLen followerLen lcp maxB _ (by omega) h0
  simp only [h0, Bool.false_eq_true, ↓reduceIte] at hPos ⊢
  by_cases h1 : singleFlightPairOk1058 leaderLen followerLen ((h / 64) * 64 - 64) maxB true = true
  · simp only [h1, ↓reduceIte]
    exact sound_of_pairOk_le_h leaderLen followerLen lcp maxB _ (by omega) h1
  simp only [h1, Bool.false_eq_true, ↓reduceIte] at hPos ⊢
  by_cases h2 : singleFlightPairOk1058 leaderLen followerLen ((h / 64) * 64 - 128) maxB true = true
  · simp only [h2, ↓reduceIte]
    exact sound_of_pairOk_le_h leaderLen followerLen lcp maxB _ (by omega) h2
  simp only [h2, Bool.false_eq_true, ↓reduceIte] at hPos ⊢
  by_cases hm : singleFlightPairOk1058 leaderLen followerLen ((h / maxB) * maxB) maxB true = true
  · simp only [hm, ↓reduceIte]
    exact sound_of_pairOk_le_h leaderLen followerLen lcp maxB _
      (Nat.le_trans (Nat.div_mul_le_self h maxB) hLeLcp) hm
  simp [hm] at hPos

/-- Theorem 1 (`#1058`): Soundness — whenever `selectSingleFlightSharedPosPair1058` returns `K > 0`,
    `K` satisfies `512 ≤ K`, `K % 64 = 0`, `K < leaderLen`, `K < followerLen`, `K ≤ lcp`,
    `isExactFp32 = true`, and passes `#1032` for BOTH leader and follower. -/
theorem single_flight_pair_1058_sound
    (leaderLen followerLen lcp maxB : Nat) (isExactFp32 : Bool)
    (hPos : selectSingleFlightSharedPosPair1058 leaderLen followerLen lcp maxB isExactFp32 > 0) :
    let k := selectSingleFlightSharedPosPair1058 leaderLen followerLen lcp maxB isExactFp32
    512 ≤ k ∧ k % 64 = 0 ∧ k < leaderLen ∧ k < followerLen ∧ k ≤ lcp ∧
    isExactFp32 = true ∧
    canReuseQwen4PrefixZeroUlp1032 leaderLen k maxB isExactFp32 false = true ∧
    canReuseQwen4PrefixZeroUlp1032 followerLen k maxB isExactFp32 false = true := by
  cases isExactFp32
  · simp [selectSingleFlightSharedPosPair1058] at hPos
  unfold selectSingleFlightSharedPosPair1058 at hPos ⊢
  by_cases hMb : maxB < 64
  · simp [hMb] at hPos
  by_cases hMb64 : maxB % 64 ≠ 0
  · simp [hMb, hMb64] at hPos
  have hMb64z : maxB % 64 = 0 := by omega
  by_cases hL : leaderLen < 515
  · simp [hMb, hMb64z, hL] at hPos
  by_cases hF : followerLen < 515
  · simp [hMb, hMb64z, hL, hF] at hPos
  simp only [Bool.not_true, hMb, hMb64z, hL, hF, decide_false, bne_self_eq_false,
    Bool.false_or, Bool.false_eq_true, ↓reduceIte] at hPos ⊢
  generalize hhEq : Nat.min lcp (Nat.min (leaderLen - 3) (followerLen - 3)) = h at hPos ⊢
  by_cases hh : h < 512
  · simp [hh] at hPos
  simp only [hh, ↓reduceIte] at hPos ⊢
  exact single_flight_pair_1058_sound_core leaderLen followerLen lcp maxB h
    (hhEq ▸ Nat.min_le_left _ _) (by omega) hPos

/-- Theorem 2 (`#1058`): Non-ExactFp32 mode (`RestingInt8ValueAxis`) always returns `0`
    so followers never stall waiting for a checkpoint that cannot be restored at `0-ULP`. -/
theorem single_flight_pair_1058_non_fp32_zero
    (leaderLen followerLen lcp maxB : Nat) :
    selectSingleFlightSharedPosPair1058 leaderLen followerLen lcp maxB false = 0 := by
  simp [selectSingleFlightSharedPosPair1058]

/-- Theorem 3 (`#1058`): Concrete `C=8` identical `32,768`-token prompts (`maxB = 4,096`, `ExactFp32`):
    raw `H = 32,767` fails `#1032`, whereas `selectSingleFlightSharedPosPair1058` selects
    `K = 32,704` (`64`-aligned, leaving `64` suffix tokens for leader + all 7 followers). -/
theorem single_flight_pair_1058_concrete_32768 :
    selectSingleFlightSharedPosPair1058 32768 32768 32768 4096 true = 32704 ∧
    canReuseQwen4PrefixZeroUlp1032 32768 32767 4096 true false = false ∧
    canReuseQwen4PrefixZeroUlp1032 32768 32704 4096 true false = true := by
  decide

theorem two_shifted_not_both_small_mod
    (n k0 step maxB : Nat) (hStep : step = 64 ∨ step = 128) (hMb : 192 ≤ maxB)
    (h1 : (n - k0) % maxB < 32 ∧ (n - k0) % maxB ≠ 0)
    (h2 : (n - (k0 - step)) % maxB < 32 ∧ (n - (k0 - step)) % maxB ≠ 0)
    (hk : step ≤ k0) (hkn : k0 ≤ n) : False := by
  have heq : n - (k0 - step) = (n - k0) + step := by omega
  rw [heq] at h2
  have hmod : ((n - k0) + step) % maxB = ((n - k0) % maxB + step) % maxB := by
    rw [Nat.add_mod, Nat.mod_eq_of_lt (by omega : step < maxB)]
  rw [hmod, Nat.mod_eq_of_lt (by omega : (n - k0) % maxB + step < maxB)] at h2
  omega

theorem lastChunk_lt32_iff_mod
    (x maxB : Nat) (hMb : 64 ≤ maxB) :
    qwen4LastChunkLen1032 x maxB < 32 ↔ (x % maxB < 32 ∧ x % maxB ≠ 0) := by
  unfold qwen4LastChunkLen1032
  have h0 : maxB ≠ 0 := by omega
  simp only [h0, ↓reduceIte]
  by_cases hr : x % maxB = 0
  · simp [hr]; omega
  · simp [hr]

theorem pair_fail_implies_small_tail
    (leaderLen followerLen k maxB : Nat)
    (h512 : 512 ≤ k) (hMod : k % 64 = 0)
    (_hLtL0 : k < leaderLen) (_hLtF0 : k < followerLen)
    (hLtL : k + 3 ≤ leaderLen) (hLtF : k + 3 ≤ followerLen)
    (hMb : 64 ≤ maxB) (hMb64 : maxB % 64 = 0)
    (hLcL : 32 ≤ qwen4LastChunkLen1032 leaderLen maxB)
    (hLcF : 32 ≤ qwen4LastChunkLen1032 followerLen maxB)
    (hFail : singleFlightPairOk1058 leaderLen followerLen k maxB true = false) :
    ((leaderLen - k) % maxB < 32 ∧ (leaderLen - k) % maxB ≠ 0) ∨
    ((followerLen - k) % maxB < 32 ∧ (followerLen - k) % maxB ≠ 0) := by
  by_cases hL : qwen4LastChunkLen1032 (leaderLen - k) maxB < 32
  · exact Or.inl ((lastChunk_lt32_iff_mod (leaderLen - k) maxB hMb).mp hL)
  · by_cases hF : qwen4LastChunkLen1032 (followerLen - k) maxB < 32
    · exact Or.inr ((lastChunk_lt32_iff_mod (followerLen - k) maxB hMb).mp hF)
    · exfalso
      have mk : ∀ len, k + 3 ≤ len → 32 ≤ qwen4LastChunkLen1032 len maxB →
          32 ≤ qwen4LastChunkLen1032 (len - k) maxB →
          canReuseQwen4PrefixZeroUlp1032 len k maxB true false = true := by
        intro len hlt hlc1 hlc2
        unfold canReuseQwen4PrefixZeroUlp1032 qwen4WyPrefillMinBatch1032 qwen4WyChunkStride1032
        simp [show k ≠ 0 by omega, show ¬ len ≤ k by omega, show ¬ len < 32 by omega,
          hMod, hMb, hMb64, hlc1, hlc2, show 64 ≤ k by omega]
      have hOk : singleFlightPairOk1058 leaderLen followerLen k maxB true = true := by
        simp [singleFlightPairOk1058, h512,
          mk leaderLen hLtL hLcL (by omega), mk followerLen hLtF hLcF (by omega)]
      rw [hOk] at hFail
      cases hFail

theorem three_consecutive_64_cannot_all_fail
    (leaderLen followerLen k0 maxB : Nat)
    (hk0 : 640 ≤ k0) (hk0Mod : k0 % 64 = 0)
    (hLtL : k0 + 3 ≤ leaderLen) (hLtF : k0 + 3 ≤ followerLen)
    (hMbGe : 64 ≤ maxB) (hMb64 : maxB % 64 = 0)
    (hLcL : 32 ≤ qwen4LastChunkLen1032 leaderLen maxB)
    (hLcF : 32 ≤ qwen4LastChunkLen1032 followerLen maxB)
    (hf0 : ¬ singleFlightPairOk1058 leaderLen followerLen k0 maxB true = true)
    (hf1 : ¬ singleFlightPairOk1058 leaderLen followerLen (k0 - 64) maxB true = true)
    (hf2 : ¬ singleFlightPairOk1058 leaderLen followerLen (k0 - 128) maxB true = true) : False := by
  have mkMul : ∀ k, 512 ≤ k → k + 3 ≤ leaderLen → k + 3 ≤ followerLen → k % 64 = 0 → k % maxB = 0 →
      singleFlightPairOk1058 leaderLen followerLen k maxB true = true := by
    intro k h512 hll hlf hk64 hkm
    have mk1 : ∀ len, k + 3 ≤ len → canReuseQwen4PrefixZeroUlp1032 len k maxB true false = true := by
      intro len hlt
      unfold canReuseQwen4PrefixZeroUlp1032 qwen4WyPrefillMinBatch1032 qwen4WyChunkStride1032
      simp [show k ≠ 0 by omega, show ¬ len ≤ k by omega, show ¬ len < 32 by omega,
        show 64 ≤ k by omega, hk64, hMbGe, hMb64, hkm, show 3 ≤ len - k by omega]
    simp [singleFlightPairOk1058, h512, mk1 leaderLen hll, mk1 followerLen hlf]
  by_cases hMb192 : 192 ≤ maxB
  · have hfail0 := pair_fail_implies_small_tail leaderLen followerLen k0 maxB
      (by omega) hk0Mod (by omega) (by omega) hLtL hLtF hMbGe hMb64 hLcL hLcF (Bool.eq_false_iff.mpr hf0)
    have hfail1 := pair_fail_implies_small_tail leaderLen followerLen (k0 - 64) maxB
      (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) hMbGe hMb64 hLcL hLcF (Bool.eq_false_iff.mpr hf1)
    have hfail2 := pair_fail_implies_small_tail leaderLen followerLen (k0 - 128) maxB
      (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) hMbGe hMb64 hLcL hLcF (Bool.eq_false_iff.mpr hf2)
    rcases hfail0 with h0L | h0F
    · rcases hfail1 with h1L | h1F
      · exact two_shifted_not_both_small_mod leaderLen k0 64 maxB (Or.inl rfl) hMb192 h0L h1L (by omega) (by omega)
      · rcases hfail2 with h2L | h2F
        · exact two_shifted_not_both_small_mod leaderLen k0 128 maxB (Or.inr rfl) hMb192 h0L h2L (by omega) (by omega)
        · exact two_shifted_not_both_small_mod followerLen (k0 - 64) 64 maxB (Or.inl rfl) hMb192 h1F
            (by rw [show k0 - 64 - 64 = k0 - 128 by omega]; exact h2F) (by omega) (by omega)
    · rcases hfail1 with h1L | h1F
      · rcases hfail2 with h2L | h2F
        · exact two_shifted_not_both_small_mod leaderLen (k0 - 64) 64 maxB (Or.inl rfl) hMb192 h1L
            (by rw [show k0 - 64 - 64 = k0 - 128 by omega]; exact h2L) (by omega) (by omega)
        · exact two_shifted_not_both_small_mod followerLen k0 128 maxB (Or.inr rfl) hMb192 h0F h2F (by omega) (by omega)
      · exact two_shifted_not_both_small_mod followerLen k0 64 maxB (Or.inl rfl) hMb192 h0F h1F (by omega) (by omega)
  · have h64or128 : maxB = 64 ∨ maxB = 128 := by omega
    rcases h64or128 with rfl | rfl
    · exact hf0 (mkMul k0 (by omega) hLtL hLtF hk0Mod hk0Mod)
    · have h128 : k0 % 128 = 0 ∨ (k0 - 64) % 128 = 0 := by omega
      rcases h128 with h0m | h1m
      · exact hf0 (mkMul k0 (by omega) hLtL hLtF hk0Mod h0m)
      · exact hf1 (mkMul (k0 - 64) (by omega) (by omega) (by omega) (by omega) h1m)

/-- Theorem 4 (`#1058`): Global Optimality — for ANY `k' ≤ lcp` passing `singleFlightPairOk1058`,
    `k' ≤ selectSingleFlightSharedPosPair1058 ...`.
    Proves the `O(1)` 4-probe selector is mathematically equivalent to exhaustive descending search. -/
theorem single_flight_pair_1058_optimal
    (leaderLen followerLen lcp maxB k' : Nat) (isExactFp32 : Bool)
    (hLeLcp : k' ≤ lcp)
    (hOk : singleFlightPairOk1058 leaderLen followerLen k' maxB isExactFp32 = true) :
    k' ≤ selectSingleFlightSharedPosPair1058 leaderLen followerLen lcp maxB isExactFp32 := by
  have hOkCopy := hOk
  unfold singleFlightPairOk1058 at hOk
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hOk
  rcases hOk with ⟨⟨h512, hOkL⟩, hOkF⟩
  cases isExactFp32
  · unfold canReuseQwen4PrefixZeroUlp1032 at hOkL; simp at hOkL
  · have ⟨hLtL, hkMod64, hMbGe, hMbMod64⟩ := canReuse1032_props_of_true leaderLen k' maxB h512 hOkL
    have ⟨hLtF, _, _, _⟩ := canReuse1032_props_of_true followerLen k' maxB h512 hOkF
    have hBound : k' ≤ Nat.min lcp (Nat.min (leaderLen - 3) (followerLen - 3)) := by
      exact Nat.le_min.mpr ⟨hLeLcp, Nat.le_min.mpr ⟨by omega, by omega⟩⟩
    unfold selectSingleFlightSharedPosPair1058
    have hMbN : ¬ maxB < 64 := by omega
    have hLN : ¬ leaderLen < 515 := by omega
    have hFN : ¬ followerLen < 515 := by omega
    simp only [Bool.not_true, hMbN, hMbMod64, hLN, hFN, decide_false, bne_self_eq_false,
      Bool.false_or, Bool.false_eq_true, ↓reduceIte]
    generalize hhEq : Nat.min lcp (Nat.min (leaderLen - 3) (followerLen - 3)) = h at hBound ⊢
    have hLeLF : h ≤ Nat.min (leaderLen - 3) (followerLen - 3) := hhEq ▸ Nat.min_le_right _ _
    have hLeL : h ≤ leaderLen - 3 := Nat.le_trans hLeLF (Nat.min_le_left _ _)
    have hLeF : h ≤ followerLen - 3 := Nat.le_trans hLeLF (Nat.min_le_right _ _)
    have hh : ¬ h < 512 := by omega
    simp only [hh, ↓reduceIte]
    by_cases h0 : singleFlightPairOk1058 leaderLen followerLen ((h / 64) * 64) maxB true = true
    · simp only [h0, ↓reduceIte]; omega
    simp only [h0, Bool.false_eq_true, ↓reduceIte]
    have hne0 : k' ≠ (h / 64) * 64 := fun heq => h0 (heq ▸ hOkCopy)
    by_cases h1 : singleFlightPairOk1058 leaderLen followerLen ((h / 64) * 64 - 64) maxB true = true
    · simp only [h1, ↓reduceIte]; omega
    simp only [h1, Bool.false_eq_true, ↓reduceIte]
    have hne1 : k' ≠ (h / 64) * 64 - 64 := fun heq => h1 (heq ▸ hOkCopy)
    by_cases h2 : singleFlightPairOk1058 leaderLen followerLen ((h / 64) * 64 - 128) maxB true = true
    · simp only [h2, ↓reduceIte]; omega
    simp only [h2, Bool.false_eq_true, ↓reduceIte]
    have hne2 : k' ≠ (h / 64) * 64 - 128 := fun heq => h2 (heq ▸ hOkCopy)
    have hk'LeK3 : k' ≤ (h / 64) * 64 - 192 := by omega
    by_cases hMul : k' % maxB = 0
    · have hk'LeKm : k' ≤ (h / maxB) * maxB := by
        have hdiv : k' / maxB ≤ h / maxB := Nat.div_le_div_right hBound
        have hmul : (k' / maxB) * maxB ≤ (h / maxB) * maxB := Nat.mul_le_mul_right maxB hdiv
        have hEq : (k' / maxB) * maxB = k' := by
          have := Nat.div_add_mod k' maxB
          rw [hMul, Nat.add_zero, Nat.mul_comm] at this; exact this
        omega
      have hkmOk : singleFlightPairOk1058 leaderLen followerLen ((h / maxB) * maxB) maxB true = true := by
        have hkmLeH : (h / maxB) * maxB ≤ h := Nat.div_mul_le_self h maxB
        have hkmModMb : ((h / maxB) * maxB) % maxB = 0 := Nat.mul_mod_left _ _
        have hkmMod64 : ((h / maxB) * maxB) % 64 = 0 := by
          rw [Nat.mul_mod, hMbMod64, Nat.mul_zero, Nat.zero_mod]
        have mk1 : ∀ len, (h / maxB) * maxB + 3 ≤ len →
            canReuseQwen4PrefixZeroUlp1032 len ((h / maxB) * maxB) maxB true false = true := by
          intro len hlt
          unfold canReuseQwen4PrefixZeroUlp1032 qwen4WyPrefillMinBatch1032 qwen4WyChunkStride1032
          simp [show (h / maxB) * maxB ≠ 0 by omega, show ¬ len ≤ (h / maxB) * maxB by omega,
            show ¬ len < 32 by omega, hkmMod64, hMbGe, hMbMod64, hkmModMb,
            show 64 ≤ (h / maxB) * maxB by omega, show 3 ≤ len - (h / maxB) * maxB by omega]
        simp [singleFlightPairOk1058, show 512 ≤ (h / maxB) * maxB by omega,
          mk1 leaderLen (by omega), mk1 followerLen (by omega)]
      simp [hkmOk, hk'LeKm]
    · exfalso
      have extr : ∀ len, k' + 3 ≤ len → canReuseQwen4PrefixZeroUlp1032 len k' maxB true false = true →
          32 ≤ qwen4LastChunkLen1032 len maxB := by
        intro len hlt hok
        unfold canReuseQwen4PrefixZeroUlp1032 qwen4WyPrefillMinBatch1032 qwen4WyChunkStride1032 at hok
        simp [show k' ≠ 0 by omega, show ¬ len ≤ k' by omega, show ¬ len < 32 by omega, hMul] at hok
        exact hok.2.1
      exact three_consecutive_64_cannot_all_fail leaderLen followerLen ((h / 64) * 64) maxB
        (by omega) (by omega) (by omega) (by omega) hMbGe hMbMod64
        (extr leaderLen hLtL hOkL) (extr followerLen hLtF hOkF) h0 h1 h2

-- ============================================================================
-- Layer 2 LowRustIR Declaration (`#1058`)
-- ============================================================================

def irCanReuseSingleExact1058Expr
    (lenExpr kExpr maxBExpr : LeanSonic.Core.LowRustIR.U64Expr) :
    LeanSonic.Core.LowRustIR.BoolExpr :=
  .and (.le (.lit 512) kExpr)
    (.and (.lt kExpr lenExpr)
      (.and (.eq (.mod kExpr (.lit 64)) (.lit 0))
        (.and (.le (.lit 64) maxBExpr)
          (.and (.eq (.mod maxBExpr (.lit 64)) (.lit 0))
            (.or (.and (.le (.lit 3) (.satSub lenExpr kExpr)) (.eq (.mod kExpr maxBExpr) (.lit 0)))
              (.and
                (.le (.lit 32) (irQwen4LastChunkLen1032Expr lenExpr maxBExpr))
                (.le (.lit 32) (irQwen4LastChunkLen1032Expr (.satSub lenExpr kExpr) maxBExpr))))))))

def irSingleFlightPairOk1058Expr
    (kExpr : LeanSonic.Core.LowRustIR.U64Expr) : LeanSonic.Core.LowRustIR.BoolExpr :=
  .and
    (irCanReuseSingleExact1058Expr (.var "leader_len") kExpr (.var "max_b"))
    (irCanReuseSingleExact1058Expr (.var "follower_len") kExpr (.var "max_b"))

def irFourProbes1058Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .letU64 "k0" (.satMul (.div (.var "h") (.lit 64)) (.lit 64))
    (.ite (irSingleFlightPairOk1058Expr (.var "k0")) (.var "k0")
      (.letU64 "k1" (.satSub (.var "k0") (.lit 64))
        (.ite (irSingleFlightPairOk1058Expr (.var "k1")) (.var "k1")
          (.letU64 "k2" (.satSub (.var "k0") (.lit 128))
            (.ite (irSingleFlightPairOk1058Expr (.var "k2")) (.var "k2")
              (.letU64 "km" (.satMul (.div (.var "h") (.var "max_b")) (.var "max_b"))
                (.ite (irSingleFlightPairOk1058Expr (.var "km")) (.var "km") (.lit 0))))))))

def irSelectSingleFlightSharedPosPair1058Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .ite
    (.or (.not (.var "is_exact_fp32"))
      (.or (.lt (.var "max_b") (.lit 64))
        (.or (.not (.eq (.mod (.var "max_b") (.lit 64)) (.lit 0)))
          (.or (.lt (.var "leader_len") (.lit 515))
            (.lt (.var "follower_len") (.lit 515))))))
    (.lit 0)
    (.letU64 "h"
      (.min (.var "lcp")
        (.min (.satSub (.var "leader_len") (.lit 3))
          (.satSub (.var "follower_len") (.lit 3))))
      (.ite (.lt (.var "h") (.lit 512)) (.lit 0) irFourProbes1058Expr))

def irSelectSingleFlightSharedPosPair1058Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "select_single_flight_shared_pos_pair_1058_ir"
    doc := "Exact #1058 O(1) optimal selector for the largest 0-ULP-valid 64-aligned single-flight shared prefix boundary K <= min(lcp, leader_len-3, follower_len-3) passing #1032 for both leader and follower (0 if none)."
    params :=
      [ ("leader_len", .u64), ("follower_len", .u64)
      , ("lcp", .u64), ("max_b", .u64), ("is_exact_fp32", .bool) ]
    body := .retU64 irSelectSingleFlightSharedPosPair1058Expr }

def singleFlightAligned1058Fns : List LeanSonic.Core.LowRustIR.FnDecl :=
  [ irSelectSingleFlightSharedPosPair1058Fn ]

theorem eval_irCanReuseSingleExact1058
    (env : LeanSonic.Core.LowRustIR.Env)
    (lenExpr kExpr : LeanSonic.Core.LowRustIR.U64Expr)
    (hMbPos : 0 < env.u64Val "max_b") :
    LeanSonic.Core.LowRustIR.evalBool env (irCanReuseSingleExact1058Expr lenExpr kExpr (.var "max_b")) =
      (decide (512 ≤ LeanSonic.Core.LowRustIR.evalU64 env kExpr) &&
        canReuseQwen4PrefixZeroUlp1032
          (LeanSonic.Core.LowRustIR.evalU64 env lenExpr)
          (LeanSonic.Core.LowRustIR.evalU64 env kExpr)
          (env.u64Val "max_b") true false) := by
  unfold irCanReuseSingleExact1058Expr irQwen4LastChunkLen1032Expr
    canReuseQwen4PrefixZeroUlp1032 qwen4LastChunkLen1032
    qwen4WyPrefillMinBatch1032 qwen4WyChunkStride1032
  have hMin0 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 0 = 0 := by decide
  have hMin3 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 3 = 3 := by decide
  have hMin32 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 32 = 32 := by decide
  have hMin64 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 64 = 64 := by decide
  have hMin512 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 512 = 512 := by decide
  simp only [LeanSonic.Core.LowRustIR.evalBool, LeanSonic.Core.LowRustIR.evalU64,
    LeanSonic.Core.LowRustIR.Env.bindU64, hMin0, hMin3, hMin32, hMin64, hMin512,
    show ("max_b" == "rem") = false by decide, Bool.false_eq_true, ↓reduceIte]
  generalize LeanSonic.Core.LowRustIR.evalU64 env lenExpr = len
  generalize LeanSonic.Core.LowRustIR.evalU64 env kExpr = k
  by_cases h512 : 512 ≤ k
  · by_cases hlt : k < len
    · have hk0 : k ≠ 0 := by omega
      have hle : ¬ len ≤ k := by omega
      have h32 : ¬ len < 32 := by omega
      have hk64 : 64 ≤ k := by omega
      have hmb0 : env.u64Val "max_b" ≠ 0 := by omega
      simp [h512, hlt, hk0, hle, h32, hk64, hmb0, Bool.and_assoc]
    · have hle : len ≤ k := by omega
      simp [h512, hlt, hle]
  · simp [h512]

theorem eval_irSingleFlightPairOk1058
    (e : LeanSonic.Core.LowRustIR.Env) (v : String)
    (leaderLen followerLen maxB : Nat)
    (h1 : e.u64Val "leader_len" = leaderLen)
    (h2 : e.u64Val "follower_len" = followerLen)
    (h3 : e.u64Val "max_b" = maxB)
    (hMbPos : 0 < maxB) :
    LeanSonic.Core.LowRustIR.evalBool e (irSingleFlightPairOk1058Expr (.var v)) =
      singleFlightPairOk1058 leaderLen followerLen (e.u64Val v) maxB true := by
  unfold irSingleFlightPairOk1058Expr singleFlightPairOk1058
  simp only [LeanSonic.Core.LowRustIR.evalBool]
  rw [eval_irCanReuseSingleExact1058 e (.var "leader_len") (.var v) (h3.symm ▸ hMbPos),
      eval_irCanReuseSingleExact1058 e (.var "follower_len") (.var v) (h3.symm ▸ hMbPos)]
  simp only [LeanSonic.Core.LowRustIR.evalU64, h1, h2, h3]
  by_cases h512 : 512 ≤ e.u64Val v <;> simp [h512]

theorem eval_probe_step
    (e : LeanSonic.Core.LowRustIR.Env) (v : String)
    (valExpr rest : LeanSonic.Core.LowRustIR.U64Expr)
    (leaderLen followerLen maxB val : Nat)
    (hVal : LeanSonic.Core.LowRustIR.evalU64 e valExpr = val)
    (hL : e.u64Val "leader_len" = leaderLen) (hNeL : v ≠ "leader_len")
    (hF : e.u64Val "follower_len" = followerLen) (hNeF : v ≠ "follower_len")
    (hM : e.u64Val "max_b" = maxB) (hNeM : v ≠ "max_b")
    (hMbPos : 0 < maxB) :
    LeanSonic.Core.LowRustIR.evalU64 e
      (.letU64 v valExpr (.ite (irSingleFlightPairOk1058Expr (.var v)) (.var v) rest)) =
      if singleFlightPairOk1058 leaderLen followerLen val maxB true = true then val
      else LeanSonic.Core.LowRustIR.evalU64 (e.bindU64 v val) rest := by
  simp only [LeanSonic.Core.LowRustIR.evalU64, hVal]
  have hL' : (e.bindU64 v val).u64Val "leader_len" = leaderLen := by
    simp [LeanSonic.Core.LowRustIR.Env.bindU64, Ne.symm hNeL, hL]
  have hF' : (e.bindU64 v val).u64Val "follower_len" = followerLen := by
    simp [LeanSonic.Core.LowRustIR.Env.bindU64, Ne.symm hNeF, hF]
  have hM' : (e.bindU64 v val).u64Val "max_b" = maxB := by
    simp [LeanSonic.Core.LowRustIR.Env.bindU64, Ne.symm hNeM, hM]
  have hV' : (e.bindU64 v val).u64Val v = val := by
    simp [LeanSonic.Core.LowRustIR.Env.bindU64]
  rw [eval_irSingleFlightPairOk1058 (e.bindU64 v val) v leaderLen followerLen maxB hL' hF' hM' hMbPos, hV']

theorem eval_four_probes_1058
    (env : LeanSonic.Core.LowRustIR.Env)
    (leaderLen followerLen maxB h : Nat)
    (hL : env.u64Val "leader_len" = leaderLen)
    (hF : env.u64Val "follower_len" = followerLen)
    (hM : env.u64Val "max_b" = maxB)
    (hMbPos : 0 < maxB) (hHLe : h ≤ LeanSonic.Core.HardwareAxioms.u64MaxNat) :
    let e0 := env.bindU64 "h" h
    LeanSonic.Core.LowRustIR.evalU64 e0 irFourProbes1058Expr =
      if singleFlightPairOk1058 leaderLen followerLen ((h / 64) * 64) maxB true = true then (h / 64) * 64
      else if singleFlightPairOk1058 leaderLen followerLen ((h / 64) * 64 - 64) maxB true = true then (h / 64) * 64 - 64
      else if singleFlightPairOk1058 leaderLen followerLen ((h / 64) * 64 - 128) maxB true = true then (h / 64) * 64 - 128
      else if singleFlightPairOk1058 leaderLen followerLen ((h / maxB) * maxB) maxB true = true then (h / maxB) * maxB
      else 0 := by
  intro e0
  unfold irFourProbes1058Expr
  have hMin0 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 0 = 0 := by decide
  have hMin64 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 64 = 64 := by decide
  have hMin128 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 128 = 128 := by decide
  have hK0Sat : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat ((h / 64) * 64) = (h / 64) * 64 :=
    Nat.min_eq_right (by omega)
  have hKmSat : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat ((h / maxB) * maxB) = (h / maxB) * maxB := by
    have := Nat.div_mul_le_self h maxB; exact Nat.min_eq_right (by omega)
  have hK0Val : LeanSonic.Core.LowRustIR.evalU64 e0 (.satMul (.div (.var "h") (.lit 64)) (.lit 64)) = (h / 64) * 64 := by
    simp [e0, LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.Env.bindU64,
      LeanSonic.Core.HardwareAxioms.satMul64, hMin64, hK0Sat]
  have hL0 : e0.u64Val "leader_len" = leaderLen := by simp [e0, LeanSonic.Core.LowRustIR.Env.bindU64, hL]
  have hF0 : e0.u64Val "follower_len" = followerLen := by simp [e0, LeanSonic.Core.LowRustIR.Env.bindU64, hF]
  have hM0 : e0.u64Val "max_b" = maxB := by simp [e0, LeanSonic.Core.LowRustIR.Env.bindU64, hM]
  rw [eval_probe_step e0 "k0" _ _ leaderLen followerLen maxB ((h / 64) * 64) hK0Val
    hL0 (by decide) hF0 (by decide) hM0 (by decide) hMbPos]
  split; · rfl
  let e1 := e0.bindU64 "k0" ((h / 64) * 64)
  have hK1Val : LeanSonic.Core.LowRustIR.evalU64 e1 (.satSub (.var "k0") (.lit 64)) = (h / 64) * 64 - 64 := by
    simp [e1, LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.Env.bindU64, hMin64]
  have hL1 : e1.u64Val "leader_len" = leaderLen := by simp [e1, LeanSonic.Core.LowRustIR.Env.bindU64, hL0]
  have hF1 : e1.u64Val "follower_len" = followerLen := by simp [e1, LeanSonic.Core.LowRustIR.Env.bindU64, hF0]
  have hM1 : e1.u64Val "max_b" = maxB := by simp [e1, LeanSonic.Core.LowRustIR.Env.bindU64, hM0]
  rw [eval_probe_step e1 "k1" _ _ leaderLen followerLen maxB ((h / 64) * 64 - 64) hK1Val
    hL1 (by decide) hF1 (by decide) hM1 (by decide) hMbPos]
  split; · rfl
  let e2 := e1.bindU64 "k1" ((h / 64) * 64 - 64)
  have hK2Val : LeanSonic.Core.LowRustIR.evalU64 e2 (.satSub (.var "k0") (.lit 128)) = (h / 64) * 64 - 128 := by
    simp [e2, e1, LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.Env.bindU64, hMin128]
  have hL2 : e2.u64Val "leader_len" = leaderLen := by simp [e2, LeanSonic.Core.LowRustIR.Env.bindU64, hL1]
  have hF2 : e2.u64Val "follower_len" = followerLen := by simp [e2, LeanSonic.Core.LowRustIR.Env.bindU64, hF1]
  have hM2 : e2.u64Val "max_b" = maxB := by simp [e2, LeanSonic.Core.LowRustIR.Env.bindU64, hM1]
  rw [eval_probe_step e2 "k2" _ _ leaderLen followerLen maxB ((h / 64) * 64 - 128) hK2Val
    hL2 (by decide) hF2 (by decide) hM2 (by decide) hMbPos]
  split; · rfl
  let e3 := e2.bindU64 "k2" ((h / 64) * 64 - 128)
  have hKmVal : LeanSonic.Core.LowRustIR.evalU64 e3 (.satMul (.div (.var "h") (.var "max_b")) (.var "max_b")) = (h / maxB) * maxB := by
    simp [e3, e2, e1, e0, hM, LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.Env.bindU64,
      LeanSonic.Core.HardwareAxioms.satMul64, show maxB ≠ 0 by omega, hKmSat]
  have hL3 : e3.u64Val "leader_len" = leaderLen := by simp [e3, LeanSonic.Core.LowRustIR.Env.bindU64, hL2]
  have hF3 : e3.u64Val "follower_len" = followerLen := by simp [e3, LeanSonic.Core.LowRustIR.Env.bindU64, hF2]
  have hM3 : e3.u64Val "max_b" = maxB := by simp [e3, LeanSonic.Core.LowRustIR.Env.bindU64, hM2]
  rw [eval_probe_step e3 "km" _ _ leaderLen followerLen maxB ((h / maxB) * maxB) hKmVal
    hL3 (by decide) hF3 (by decide) hM3 (by decide) hMbPos]
  split
  · rfl
  · simp [LeanSonic.Core.LowRustIR.evalU64, hMin0]

/-- Theorem 5 (`#1058`): Universal LowRustIR equivalence for `select_single_flight_shared_pos_pair_1058_ir`. -/
theorem ir_select_single_flight_shared_pos_pair_1058_exact
    (leaderLen followerLen lcp maxB : Nat) (isExactFp32 : Bool)
    (hL : leaderLen ≤ LeanSonic.Core.HardwareAxioms.u64MaxNat) :
    let env : LeanSonic.Core.LowRustIR.Env :=
      { u64Val := fun s =>
          match s with
          | "leader_len" => leaderLen | "follower_len" => followerLen
          | "lcp" => lcp | "max_b" => maxB | _ => 0
        boolVal := fun s =>
          match s with
          | "is_exact_fp32" => isExactFp32 | _ => false }
    LeanSonic.Core.LowRustIR.evalU64 env irSelectSingleFlightSharedPosPair1058Expr =
      selectSingleFlightSharedPosPair1058 leaderLen followerLen lcp maxB isExactFp32 := by
  intro env
  have hMin0 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 0 = 0 := by decide
  have hMin3 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 3 = 3 := by decide
  have hMin64 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 64 = 64 := by decide
  have hMin512 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 512 = 512 := by decide
  have hMin515 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 515 = 515 := by decide
  unfold irSelectSingleFlightSharedPosPair1058Expr selectSingleFlightSharedPosPair1058
  cases isExactFp32
  · simp [env, LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool, hMin0]
  by_cases hMb : maxB < 64
  · simp [env, LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool, hMin0, hMin64, hMb]
  by_cases hMb64 : maxB % 64 ≠ 0
  · simp [env, LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool, hMin0, hMin64, hMb, hMb64]
  have hMb64z : maxB % 64 = 0 := by omega
  by_cases hL515 : leaderLen < 515
  · simp [env, LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool, hMin0, hMin64, hMin515, hMb, hMb64z, hL515]
  by_cases hF515 : followerLen < 515
  · simp [env, LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool, hMin0, hMin64, hMin515, hMb, hMb64z, hL515, hF515]
  have hGuardIr :
      LeanSonic.Core.LowRustIR.evalBool env
        (.or (.not (.var "is_exact_fp32"))
          (.or (.lt (.var "max_b") (.lit 64))
            (.or (.not (.eq (.mod (.var "max_b") (.lit 64)) (.lit 0)))
              (.or (.lt (.var "leader_len") (.lit 515))
                (.lt (.var "follower_len") (.lit 515)))))) = false := by
    simp [env, LeanSonic.Core.LowRustIR.evalBool, LeanSonic.Core.LowRustIR.evalU64,
      hMin0, hMin64, hMin515, hMb, hMb64z, hL515, hF515]
  have hGuardSpec :
      (!true || decide (maxB < 64) || (maxB % 64 != 0) ||
        decide (leaderLen < 515) || decide (followerLen < 515)) = false := by
    simp [hMb, hMb64z, hL515, hF515]
  rw [LeanSonic.Core.LowRustIR.evalU64.eq_def]; dsimp only
  rw [hGuardIr, hGuardSpec]; simp only [Bool.false_eq_true, ↓reduceIte]
  have hHVal :
      LeanSonic.Core.LowRustIR.evalU64 env
        (.min (.var "lcp")
          (.min (.satSub (.var "leader_len") (.lit 3))
            (.satSub (.var "follower_len") (.lit 3)))) =
        Nat.min lcp (Nat.min (leaderLen - 3) (followerLen - 3)) := by
    simp [env, LeanSonic.Core.LowRustIR.evalU64, hMin3]
  rw [LeanSonic.Core.LowRustIR.evalU64.eq_def]; dsimp only; rw [hHVal]
  generalize hhEq : Nat.min lcp (Nat.min (leaderLen - 3) (followerLen - 3)) = h
  have hLeLF : h ≤ Nat.min (leaderLen - 3) (followerLen - 3) := hhEq ▸ Nat.min_le_right _ _
  have hLeL : h ≤ leaderLen - 3 := Nat.le_trans hLeLF (Nat.min_le_left _ _)
  let e0 := env.bindU64 "h" h
  rw [LeanSonic.Core.LowRustIR.evalU64.eq_def]; dsimp only
  have hLtH : LeanSonic.Core.LowRustIR.evalBool e0 (.lt (.var "h") (.lit 512)) = decide (h < 512) := by
    simp [e0, LeanSonic.Core.LowRustIR.evalBool, LeanSonic.Core.LowRustIR.evalU64,
      LeanSonic.Core.LowRustIR.Env.bindU64, hMin512]
  rw [hLtH]
  by_cases hh : h < 512
  · simp [hh, LeanSonic.Core.LowRustIR.evalU64, hMin0]
  simp only [hh, decide_false, Bool.false_eq_true, ↓reduceIte]
  exact eval_four_probes_1058 env leaderLen followerLen maxB h rfl rfl rfl (by omega) (by omega)

end LeanSonic.Proofs
