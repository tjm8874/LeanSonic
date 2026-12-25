/-
  LeanSonic — Dory2 Speculative Width Clamping (`#1490`) &
              Cold Long-Prompt Short-Output Draft Prefill Skip (`#1491`)
  ======================================================================
  Clean-room Lean 4 SSOT constants, constructive safety proofs, and Layer 2
  `LowRustIR` one-way codegen (`0 sorry`, `0` custom axioms, `0 native_decide`).

  1. **Issue `#1490`**:
     - `dory2TierRowsRemaining1490(pos)`: remaining rows before the next GQA-3
       Split-KV tier boundary (`512`, `2048`, `8192`; final tier capped at `8`).
     - `dory2SpecBcap1490(rem, pos, maxCtx)`: `min(rem, maxCtx - (pos + 1), T, 8)`.
       Proves `Bcap = 0 ↔ rem = 0 ∨ maxCtx ≤ pos + 1` (exact Solo parity, fixing
       the `P=8190, max_ctx=8192, max_new=2` dropped final token), every verified
       input position `pos + i < maxCtx - 1` (`0` OOB KV access), identical Split-KV
       tier across `[pos, pos + Bcap - 1]`, and bonus-inclusive output `g + 1 ≤ rem`.
     - `dory2DynGammaCanObserve1490(reqG, clampedG, acc)`: never treats a clamped
       full-accept as evidence to inflate or corrupt dynamic `γ`.
     - `dory2SuffixIndexNeeded1490(remAfterFirst)`: skips dead `O(P)` Suffix
       indexing when `remAfterFirst < 3` (`max_new ≤ 3`).

  2. **Issue `#1491`**:
     - `dory2HostPrefixSaveEligible1491(promptLen)`: shared SSOT predicate
       (`promptLen ≤ 16384`) used by BOTH prefix-cache registration and `#1491`.
     - `dory2ColdLongShortOutSkipDraft1491(...)`: skips the `38`-layer draft cold
       prefill (`190` layer calls at `P=19,600`) ONLY when `effective_max_new ∈ {1, 2}`,
       `K = 4, d = 1`, `spec_enabled`, no grammar/tools/thinking, greedy,
       `prompt_len > 16384` (uncacheable), no reusable host/Input14/Row-7 hit,
       and `!keep_draft_for_resend`. Proves `syncDraft = false` never registers
       an unsynced Row-7 entry (`#1479`).
-/

import LeanSonic.Core.LowRustIR
import LeanSonic.Proofs.Dory2LoopSpec1423
import LeanSonic.Proofs.Dory2PrefillSplitKv1452
import LeanSonic.Proofs.Dory2LiveKvAndGrammar1453_1454
import LeanSonic.Proofs.Dory2CacheAndLongResend1477_1479_1485

namespace LeanSonic.Proofs.Dory2SpecWidthAndColdDraft1490_1491

open LeanSonic.Core.LowRustIR
open LeanSonic.Core.HardwareAxioms
open LeanSonic.Proofs.Dory2LoopSpec1423
open LeanSonic.Proofs.Dory2PrefillSplitKv1452
open LeanSonic.Proofs.Dory2LiveKvAndGrammar1453_1454
open LeanSonic.Proofs.Dory2CacheAndLongResend1477_1479_1485

-- ============================================================================
-- 1. SSOT Constants (`#1490` & `#1491`)
-- ============================================================================

def dory2SplitKvTier0End1490 : Nat := 512
def dory2SplitKvTier1End1490 : Nat := 2048
def dory2SplitKvTier2End1490 : Nat := 8192
def dory2SuffixMinRemAfterFirst1490 : Nat := 3

def dory2ColdShortMaxNew1491 : Nat := 2
def dory2DraftPrefillLayersPerChunk1491 : Nat := 38
def dory2TargetPrefillLayersPerChunk1491 : Nat := 124

-- ============================================================================
-- 2. Issue `#1490`: Speculative Width Clamping (`R`, `H`, `T`)
-- ============================================================================

/-- Remaining rows in the current Split-KV tier before the next boundary (`512 / 2048 / 8192`).
    In the final tier (`pos ≥ 8192`), capped at `dory2MaxVerifyB1454 = 8` (identical under `min(_, 8)`). -/
def dory2TierRowsRemaining1490 (pos : Nat) : Nat :=
  if pos < dory2SplitKvTier0End1490 then dory2SplitKvTier0End1490 - pos
  else if pos < dory2SplitKvTier1End1490 then dory2SplitKvTier1End1490 - pos
  else if pos < dory2SplitKvTier2End1490 then dory2SplitKvTier2End1490 - pos
  else dory2MaxVerifyB1454

/-- Mode B (`rem` + `ctx` headroom only, without tier clamping, for same-binary ABBA). -/
def dory2SpecBcapNoTier1490 (rem pos maxCtx : Nat) : Nat :=
  Nat.min (Nat.min rem (maxCtx - (pos + 1))) dory2MaxVerifyB1454

/-- Mode C (default ON): `Bcap = min(R, H, T, 8)`. -/
def dory2SpecBcap1490 (rem pos maxCtx : Nat) : Nat :=
  Nat.min (Nat.min rem (maxCtx - (pos + 1)))
    (Nat.min (dory2TierRowsRemaining1490 pos) dory2MaxVerifyB1454)

/-- Maximum draft tokens `g_cap = Bcap - 1` (saturating). -/
def dory2SpecDraftCap1490 (bcap : Nat) : Nat :=
  bcap - 1

/-- Dynamic `γ` observation guard (`#1490`): do NOT treat a width-clamped full-accept
    (`clampedG < requestedG ∧ accepted ≥ clampedG`) as evidence to update `γ`. -/
def dory2DynGammaCanObserve1490 (requestedG clampedG accepted : Nat) : Bool :=
  decide (requestedG ≤ clampedG) || decide (accepted < clampedG)

/-- Suffix drafter index eligibility (`#1490`/`#1491`): Suffix requires `g ≥ 2` (`Bcap ≥ 3`),
    so when `remAfterFirst < 3` (`max_new ≤ 3`), Suffix indexing is provably dead work. -/
def dory2SuffixIndexNeeded1490 (remAfterFirst : Nat) : Bool :=
  decide (dory2SuffixMinRemAfterFirst1490 ≤ remAfterFirst)

/-- Helper: `dory2TierRowsRemaining1490 pos ≥ 1` for every `pos`. -/
theorem dory2_1490_tier_rows_pos (pos : Nat) :
    1 ≤ dory2TierRowsRemaining1490 pos := by
  unfold dory2TierRowsRemaining1490 dory2SplitKvTier0End1490
    dory2SplitKvTier1End1490 dory2SplitKvTier2End1490 dory2MaxVerifyB1454
  by_cases h0 : pos < 512
  · simp [h0]; omega
  · by_cases h1 : pos < 2048
    · simp [h0, h1]; omega
    · by_cases h2 : pos < 8192
      · simp [h0, h1, h2]; omega
      · simp [h0, h1, h2]

/-- `Bcap` satisfies all four upper bounds simultaneously (`≤ 8, ≤ rem, ≤ H, ≤ T`). -/
theorem dory2_1490_bcap_bounds (rem pos maxCtx : Nat) :
    dory2SpecBcap1490 rem pos maxCtx ≤ dory2MaxVerifyB1454 ∧
    dory2SpecBcap1490 rem pos maxCtx ≤ rem ∧
    dory2SpecBcap1490 rem pos maxCtx ≤ maxCtx - (pos + 1) ∧
    dory2SpecBcap1490 rem pos maxCtx ≤ dory2TierRowsRemaining1490 pos := by
  unfold dory2SpecBcap1490
  refine ⟨Nat.le_trans (Nat.min_le_right _ _) (Nat.min_le_right _ _),
          Nat.le_trans (Nat.min_le_left _ _) (Nat.min_le_left _ _),
          Nat.le_trans (Nat.min_le_left _ _) (Nat.min_le_right _ _),
          Nat.le_trans (Nat.min_le_right _ _) (Nat.min_le_left _ _)⟩

/-- Exact termination equivalence with Solo (`pos + 2 ≤ maxCtx ↔ maxCtx > pos + 1`):
    `Bcap = 0 ↔ rem = 0 ∨ maxCtx ≤ pos + 1`. Eliminates the `P=8190, max_ctx=8192, max_new=2`
    dropped final token bug! -/
theorem dory2_1490_bcap_zero_iff (rem pos maxCtx : Nat) :
    dory2SpecBcap1490 rem pos maxCtx = 0 ↔ rem = 0 ∨ maxCtx ≤ pos + 1 := by
  have hT := dory2_1490_tier_rows_pos pos
  unfold dory2SpecBcap1490 dory2MaxVerifyB1454
  simp only [Nat.min_eq_zero_iff]
  omega

/-- Last verified input position & post-round `pos` stay strictly `< maxCtx` (`0` OOB KV writes). -/
theorem dory2_1490_last_input_pos_in_bounds (rem pos maxCtx : Nat)
    (hPos : 1 ≤ dory2SpecBcap1490 rem pos maxCtx) :
    let bcap := dory2SpecBcap1490 rem pos maxCtx
    pos + (bcap - 1) + 1 < maxCtx ∧ pos + bcap < maxCtx := by
  have hH := (dory2_1490_bcap_bounds rem pos maxCtx).2.2.1
  omega

/-- Same Split-KV tier across every verified row `[pos, pos + bcap - 1]`. -/
theorem dory2_1490_same_splitkv_tier (pos bcap i : Nat)
    (hB : bcap ≤ dory2TierRowsRemaining1490 pos) (hi : i < bcap) :
    dory2Gqa3TierForPos1452 (pos + i) = dory2Gqa3TierForPos1452 pos := by
  unfold dory2Gqa3TierForPos1452
  unfold dory2TierRowsRemaining1490 dory2SplitKvTier0End1490
    dory2SplitKvTier1End1490 dory2SplitKvTier2End1490 dory2MaxVerifyB1454 at hB
  by_cases h0 : pos < 512
  · simp only [h0, ite_true] at hB ⊢
    have hpi : pos + i < 512 := by omega
    simp [hpi]
  · simp only [h0, ite_false] at hB ⊢
    by_cases h1 : pos < 2048
    · simp only [h1, ite_true] at hB ⊢
      have hge0 : ¬ (pos + i < 512) := by omega
      have hlt1 : pos + i < 2048 := by omega
      simp [hge0, hlt1]
    · simp only [h1, ite_false] at hB ⊢
      by_cases h2 : pos < 8192
      · simp only [h2, ite_true] at hB ⊢
        have hge0 : ¬ (pos + i < 512) := by omega
        have hge1 : ¬ (pos + i < 2048) := by omega
        have hlt2 : pos + i < 8192 := by omega
        simp [hge0, hge1, hlt2]
      · simp only [h2, ite_false] at hB ⊢
        have hge0 : ¬ (pos + i < 512) := by omega
        have hge1 : ¬ (pos + i < 2048) := by omega
        have hge2 : ¬ (pos + i < 8192) := by omega
        simp [hge0, hge1, hge2]

/-- Bonus-inclusive output bound: whenever `2 ≤ bcap` and `g ≤ bcap - 1`,
    full-accept emits `g + 1 ≤ bcap ≤ rem` (never overflows `rem`, zero wasted rollback!). -/
theorem dory2_1490_bonus_output_bound (rem pos maxCtx g : Nat)
    (hB : 2 ≤ dory2SpecBcap1490 rem pos maxCtx)
    (hG : g ≤ dory2SpecDraftCap1490 (dory2SpecBcap1490 rem pos maxCtx)) :
    g + 1 ≤ rem ∧ g + 1 ≤ dory2MaxVerifyB1454 := by
  have hBnd := dory2_1490_bcap_bounds rem pos maxCtx
  unfold dory2SpecDraftCap1490 at hG
  omega

/-- Clamped full-accept (`clampedG < requestedG`) is never fed into `dyn_gamma.observe`. -/
theorem dory2_1490_clamped_full_accept_not_gamma_evidence (requestedG clampedG : Nat)
    (hClamp : clampedG < requestedG) :
    dory2DynGammaCanObserve1490 requestedG clampedG clampedG = false := by
  unfold dory2DynGammaCanObserve1490
  have h1 : ¬ (requestedG ≤ clampedG) := by omega
  have h2 : ¬ (clampedG < clampedG) := by omega
  simp [h1, h2]

/-- Concrete verification of all `#1490` boundary cases (bugfix, zero-rollback, tier clamp). -/
theorem dory2_1490_concrete_cases :
    dory2SpecBcap1490 1 8190 8192 = 1 ∧
    dory2SpecBcap1490 1 8191 8192 = 0 ∧
    dory2SpecBcap1490 1 128 8192 = 1 ∧
    dory2SpecBcap1490 31 508 8192 = 4 ∧
    dory2SpecDraftCap1490 (dory2SpecBcap1490 31 508 8192) = 3 ∧
    dory2SpecBcap1490 31 2044 8192 = 4 ∧
    dory2SpecBcap1490 31 8188 18432 = 4 ∧
    dory2SpecBcap1490 31 511 8192 = 1 ∧
    dory2SuffixIndexNeeded1490 1 = false ∧
    dory2SuffixIndexNeeded1490 2 = false ∧
    dory2SuffixIndexNeeded1490 3 = true := by
  decide

-- ============================================================================
-- 3. Issue `#1491`: Uncacheable Long-Prompt Short-Output Draft Prefill Skip
-- ============================================================================

/-- Shared SSOT host prefix-cache eligibility (`prompt_len ≤ 16,384`):
    shared by BOTH prefix-cache registration (`prefix_cache.rs`) and `#1491` decision (`serve_dory2.rs`). -/
def dory2HostPrefixSaveEligible1491 (promptLen : Nat) : Bool :=
  decide (promptLen ≤ dory2LongResendPromptMin1479)

/-- Issue `#1491` skip predicate: returns `true` ONLY when skipping the 38-layer draft cold prefill
    is provably lossless (`max_new ∈ {1, 2}`, `K=4, d=1`, `specEnabled`, no grammar/tools/thinking,
    greedy, uncacheable `P > 16,384`, zero reusable host/Input14/Row-7 state, and `!keepDraftForResend`). -/
def dory2ColdLongShortOutSkipDraft1491
    (promptLen effectiveMaxNew numLoops draftLoops : Nat)
    (specEnabled hasGrammar hasTools thinkingOn isGreedy
     hasAnyReusable keepDraftForResend enabled : Bool) : Bool :=
  enabled &&
    specEnabled &&
    decide (1 ≤ effectiveMaxNew) &&
    decide (effectiveMaxNew ≤ dory2ColdShortMaxNew1491) &&
    decide (numLoops = 4) &&
    decide (draftLoops = 1) &&
    !hasGrammar &&
    !hasTools &&
    !thinkingOn &&
    isGreedy &&
    !(dory2HostPrefixSaveEligible1491 promptLen) &&
    !hasAnyReusable &&
    !keepDraftForResend

/-- Whenever `#1491` fires:
    1. `promptLen > 16,384` (host prefix cache will NOT store this prompt).
    2. `effectiveMaxNew - 1 ≤ 1` (at most 1 post-prefill token; speculation cannot beat 1 Solo step).
    3. Passing `syncDraft = false` forces `#1479` Row-7 save to `false` (zero unsynced draft reuse!). -/
theorem dory2_1491_skip_implies_uncacheable_short_and_no_row7_leak
    (promptLen effectiveMaxNew numLoops draftLoops : Nat)
    (specEnabled hasGrammar hasTools thinkingOn isGreedy
     hasAnyReusable keepDraftForResend enabled : Bool)
    (isPerLoop needFirstLogits useFp8Prefill row7En : Bool)
    (hSkip : dory2ColdLongShortOutSkipDraft1491 promptLen effectiveMaxNew numLoops draftLoops
      specEnabled hasGrammar hasTools thinkingOn isGreedy
      hasAnyReusable keepDraftForResend enabled = true) :
    dory2HostPrefixSaveEligible1491 promptLen = false ∧
    dory2LongResendPromptMin1479 < promptLen ∧
    (1 ≤ effectiveMaxNew ∧ effectiveMaxNew ≤ 2) ∧
    dory2Row7ResendSaveEligible1479 promptLen numLoops isPerLoop false
      needFirstLogits useFp8Prefill row7En = false := by
  unfold dory2ColdLongShortOutSkipDraft1491 dory2HostPrefixSaveEligible1491
    dory2ColdShortMaxNew1491 dory2LongResendPromptMin1479 at hSkip
  simp only [Bool.and_eq_true, Bool.not_eq_true', decide_eq_true_eq, decide_eq_false_iff_not] at hSkip
  have hP : 16384 < promptLen := by omega
  have hM : 1 ≤ effectiveMaxNew ∧ effectiveMaxNew ≤ 2 := by omega
  refine ⟨?_, hP, hM, ?_⟩
  · unfold dory2HostPrefixSaveEligible1491 dory2LongResendPromptMin1479
    simp [Nat.not_le.mpr hP]
  · unfold dory2Row7ResendSaveEligible1479
    simp

/-- Safety exclusions (`#1491`): any reusable parent/Input14/Row-7 hit, any cacheable prompt
    (`P ≤ 16,384`), any `effectiveMaxNew ≥ 3`, or `keepDraftForResend = true` forces `false`. -/
theorem dory2_1491_exclusions_fail_closed
    (promptLen effectiveMaxNew numLoops draftLoops : Nat)
    (specEnabled hasGrammar hasTools thinkingOn isGreedy
     hasAnyReusable keepDraftForResend enabled : Bool) :
    dory2ColdLongShortOutSkipDraft1491 promptLen effectiveMaxNew numLoops draftLoops
      specEnabled hasGrammar hasTools thinkingOn isGreedy true keepDraftForResend enabled = false ∧
    dory2ColdLongShortOutSkipDraft1491 promptLen effectiveMaxNew numLoops draftLoops
      specEnabled hasGrammar hasTools thinkingOn isGreedy hasAnyReusable true enabled = false ∧
    (promptLen ≤ dory2LongResendPromptMin1479 →
      dory2ColdLongShortOutSkipDraft1491 promptLen effectiveMaxNew numLoops draftLoops
        specEnabled hasGrammar hasTools thinkingOn isGreedy hasAnyReusable keepDraftForResend enabled = false) ∧
    (3 ≤ effectiveMaxNew →
      dory2ColdLongShortOutSkipDraft1491 promptLen effectiveMaxNew numLoops draftLoops
        specEnabled hasGrammar hasTools thinkingOn isGreedy hasAnyReusable keepDraftForResend enabled = false) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · unfold dory2ColdLongShortOutSkipDraft1491; simp
  · unfold dory2ColdLongShortOutSkipDraft1491; simp
  · intro hLe
    unfold dory2ColdLongShortOutSkipDraft1491 dory2HostPrefixSaveEligible1491
    simp [hLe]
  · intro hGe
    unfold dory2ColdLongShortOutSkipDraft1491 dory2ColdShortMaxNew1491
    have hNot : ¬ (effectiveMaxNew ≤ 2) := by omega
    simp [hNot]

/-- Static layer arithmetic for `P = 19,600` (`5` chunks of `4,096`): `5 × 38 = 190` draft layer calls. -/
theorem dory2_1491_static_layer_counts :
    14 + 4 * 24 + 14 = dory2TargetPrefillLayersPerChunk1491 ∧
    24 + 14 = dory2DraftPrefillLayersPerChunk1491 ∧
    5 * dory2DraftPrefillLayersPerChunk1491 = 190 := by
  decide

-- ============================================================================
-- 4. Layer 2 `LowRustIR` Expressions, Exactness Proofs & Export List
-- ============================================================================

def irDory2TierRowsRemaining1490Expr : U64Expr :=
  let p := U64Expr.var "pos"
  .ite (.lt p (.lit dory2SplitKvTier0End1490)) (.satSub (.lit dory2SplitKvTier0End1490) p)
    (.ite (.lt p (.lit dory2SplitKvTier1End1490)) (.satSub (.lit dory2SplitKvTier1End1490) p)
      (.ite (.lt p (.lit dory2SplitKvTier2End1490)) (.satSub (.lit dory2SplitKvTier2End1490) p)
        (.lit dory2MaxVerifyB1454)))

theorem ir_dory2_tier_rows_remaining_1490_exact (pos : Nat) :
    evalU64 { u64Val := fun k => if k == "pos" then pos else 0, boolVal := fun _ => false }
      irDory2TierRowsRemaining1490Expr = dory2TierRowsRemaining1490 pos := by
  unfold irDory2TierRowsRemaining1490Expr dory2TierRowsRemaining1490
    dory2SplitKvTier0End1490 dory2SplitKvTier1End1490 dory2SplitKvTier2End1490 dory2MaxVerifyB1454
  simp [evalU64, evalBool,
    Nat.min_eq_right (by decide : 512 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 2048 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 8192 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 8 ≤ u64MaxNat)]

def irDory2SpecBcapNoTier1490Expr : U64Expr :=
  .min (.min (.var "rem") (.satSub (.var "max_ctx") (.satAdd (.var "pos") (.lit 1))))
    (.lit dory2MaxVerifyB1454)

theorem ir_dory2_spec_bcap_no_tier_1490_exact (rem pos maxCtx : Nat)
    (hPos1 : pos + 1 ≤ u64MaxNat) :
    evalU64
      { u64Val := fun k =>
          if k == "rem" then rem
          else if k == "pos" then pos
          else if k == "max_ctx" then maxCtx
          else 0
        boolVal := fun _ => false }
      irDory2SpecBcapNoTier1490Expr = dory2SpecBcapNoTier1490 rem pos maxCtx := by
  unfold irDory2SpecBcapNoTier1490Expr dory2SpecBcapNoTier1490 dory2MaxVerifyB1454
  simp [evalU64, satAdd64,
    Nat.min_eq_right (by decide : 1 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 8 ≤ u64MaxNat),
    Nat.min_eq_right hPos1]

def irDory2SpecBcap1490Expr : U64Expr :=
  .min (.min (.var "rem") (.satSub (.var "max_ctx") (.satAdd (.var "pos") (.lit 1))))
    (.min irDory2TierRowsRemaining1490Expr (.lit dory2MaxVerifyB1454))

theorem ir_dory2_spec_bcap_1490_exact (rem pos maxCtx : Nat)
    (hPos1 : pos + 1 ≤ u64MaxNat) :
    evalU64
      { u64Val := fun k =>
          if k == "rem" then rem
          else if k == "pos" then pos
          else if k == "max_ctx" then maxCtx
          else 0
        boolVal := fun _ => false }
      irDory2SpecBcap1490Expr = dory2SpecBcap1490 rem pos maxCtx := by
  unfold irDory2SpecBcap1490Expr dory2SpecBcap1490
    irDory2TierRowsRemaining1490Expr dory2TierRowsRemaining1490
    dory2SplitKvTier0End1490 dory2SplitKvTier1End1490 dory2SplitKvTier2End1490 dory2MaxVerifyB1454
  simp [evalU64, evalBool, satAdd64,
    Nat.min_eq_right (by decide : 1 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 8 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 512 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 2048 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 8192 ≤ u64MaxNat),
    Nat.min_eq_right hPos1]

def irDory2SpecDraftCap1490Expr : U64Expr :=
  .satSub (.var "bcap") (.lit 1)

theorem ir_dory2_spec_draft_cap_1490_exact (bcap : Nat) :
    evalU64 { u64Val := fun k => if k == "bcap" then bcap else 0, boolVal := fun _ => false }
      irDory2SpecDraftCap1490Expr = dory2SpecDraftCap1490 bcap := by
  unfold irDory2SpecDraftCap1490Expr dory2SpecDraftCap1490
  simp [evalU64, Nat.min_eq_right (by decide : 1 ≤ u64MaxNat)]

def irDory2DynGammaCanObserve1490Expr : BoolExpr :=
  .or (.le (.var "requested_g") (.var "clamped_g"))
    (.lt (.var "accepted") (.var "clamped_g"))

theorem ir_dory2_dyn_gamma_can_observe_1490_exact (requestedG clampedG accepted : Nat) :
    evalBool
      { u64Val := fun k =>
          if k == "requested_g" then requestedG
          else if k == "clamped_g" then clampedG
          else if k == "accepted" then accepted
          else 0
        boolVal := fun _ => false }
      irDory2DynGammaCanObserve1490Expr = dory2DynGammaCanObserve1490 requestedG clampedG accepted := by
  unfold irDory2DynGammaCanObserve1490Expr dory2DynGammaCanObserve1490
  simp [evalBool, evalU64]

def irDory2SuffixIndexNeeded1490Expr : BoolExpr :=
  .le (.lit dory2SuffixMinRemAfterFirst1490) (.var "rem_after_first")

theorem ir_dory2_suffix_index_needed_1490_exact (remAfterFirst : Nat) :
    evalBool
      { u64Val := fun k => if k == "rem_after_first" then remAfterFirst else 0
        boolVal := fun _ => false }
      irDory2SuffixIndexNeeded1490Expr = dory2SuffixIndexNeeded1490 remAfterFirst := by
  unfold irDory2SuffixIndexNeeded1490Expr dory2SuffixIndexNeeded1490 dory2SuffixMinRemAfterFirst1490
  simp [evalBool, evalU64, Nat.min_eq_right (by decide : 3 ≤ u64MaxNat)]

def irDory2HostPrefixSaveEligible1491Expr : BoolExpr :=
  .le (.var "prompt_len") (.lit dory2LongResendPromptMin1479)

theorem ir_dory2_host_prefix_save_eligible_1491_exact (promptLen : Nat) :
    evalBool
      { u64Val := fun k => if k == "prompt_len" then promptLen else 0
        boolVal := fun _ => false }
      irDory2HostPrefixSaveEligible1491Expr = dory2HostPrefixSaveEligible1491 promptLen := by
  unfold irDory2HostPrefixSaveEligible1491Expr dory2HostPrefixSaveEligible1491
    dory2LongResendPromptMin1479
  simp [evalBool, evalU64, Nat.min_eq_right (by decide : 16384 ≤ u64MaxNat)]

def irDory2ColdLongShortOutSkipDraft1491Expr : BoolExpr :=
  .and (.var "enabled")
    (.and (.var "spec_enabled")
      (.and (.le (.lit 1) (.var "effective_max_new"))
        (.and (.le (.var "effective_max_new") (.lit dory2ColdShortMaxNew1491))
          (.and (.eq (.var "num_loops") (.lit 4))
            (.and (.eq (.var "draft_loops") (.lit 1))
              (.and (.not (.var "has_grammar"))
                (.and (.not (.var "has_tools"))
                  (.and (.not (.var "thinking_on"))
                    (.and (.var "is_greedy")
                      (.and (.lt (.lit dory2LongResendPromptMin1479) (.var "prompt_len"))
                        (.and (.not (.var "has_any_reusable"))
                          (.not (.var "keep_draft_for_resend")))))))))))))

theorem ir_dory2_cold_long_short_out_skip_draft_1491_exact
    (promptLen effectiveMaxNew numLoops draftLoops : Nat)
    (specEnabled hasGrammar hasTools thinkingOn isGreedy
     hasAnyReusable keepDraftForResend enabled : Bool) :
    evalBool
      { u64Val := fun k =>
          if k == "prompt_len" then promptLen
          else if k == "effective_max_new" then effectiveMaxNew
          else if k == "num_loops" then numLoops
          else if k == "draft_loops" then draftLoops
          else 0
        boolVal := fun k =>
          if k == "enabled" then enabled
          else if k == "spec_enabled" then specEnabled
          else if k == "has_grammar" then hasGrammar
          else if k == "has_tools" then hasTools
          else if k == "thinking_on" then thinkingOn
          else if k == "is_greedy" then isGreedy
          else if k == "has_any_reusable" then hasAnyReusable
          else if k == "keep_draft_for_resend" then keepDraftForResend
          else false }
      irDory2ColdLongShortOutSkipDraft1491Expr =
      dory2ColdLongShortOutSkipDraft1491 promptLen effectiveMaxNew numLoops draftLoops
        specEnabled hasGrammar hasTools thinkingOn isGreedy
        hasAnyReusable keepDraftForResend enabled := by
  unfold irDory2ColdLongShortOutSkipDraft1491Expr dory2ColdLongShortOutSkipDraft1491
    dory2HostPrefixSaveEligible1491
    dory2ColdShortMaxNew1491 dory2LongResendPromptMin1479
  have hGt : decide (16384 < promptLen) = !decide (promptLen ≤ 16384) := by
    by_cases h : promptLen ≤ 16384
    · simp [h, Nat.not_lt.mpr h]
    · have hlt : 16384 < promptLen := by omega
      simp [h, hlt]
  simp [evalBool, evalU64, hGt,
    Nat.min_eq_right (by decide : 1 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 2 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 4 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 16384 ≤ u64MaxNat),
    Bool.and_assoc]

def dory2SpecWidthAndColdDraft1490_1491Fns : List FnDecl :=
  [ { name := "dory2_tier_rows_remaining_1490_ir"
      doc := "Issue `#1490`: Remaining rows before the next GQA-3 Split-KV tier boundary (`512/2048/8192`; final tier capped at 8)."
      params := [("pos", .u64)]
      body := .retU64 irDory2TierRowsRemaining1490Expr }
  , { name := "dory2_spec_bcap_no_tier_1490_ir"
      doc := "Issue `#1490` Mode B: Speculative verify width cap `min(rem, max_ctx - (pos+1), 8)` without Split-KV tier clamp."
      params := [("rem", .u64), ("pos", .u64), ("max_ctx", .u64)]
      body := .retU64 irDory2SpecBcapNoTier1490Expr }
  , { name := "dory2_spec_bcap_1490_ir"
      doc := "Issue `#1490` Mode C: Speculative verify width cap `min(rem, max_ctx - (pos+1), tier_rows_remaining(pos), 8)`."
      params := [("rem", .u64), ("pos", .u64), ("max_ctx", .u64)]
      body := .retU64 irDory2SpecBcap1490Expr }
  , { name := "dory2_spec_draft_cap_1490_ir"
      doc := "Issue `#1490`: Maximum draft count `bcap.saturating_sub(1)` before Suffix/Loop draft proposal."
      params := [("bcap", .u64)]
      body := .retU64 irDory2SpecDraftCap1490Expr }
  , { name := "dory2_dyn_gamma_can_observe_1490_ir"
      doc := "Issue `#1490`: Never treat a width-clamped full-accept as evidence to update dynamic gamma."
      params := [("requested_g", .u64), ("clamped_g", .u64), ("accepted", .u64)]
      body := .retBool irDory2DynGammaCanObserve1490Expr }
  , { name := "dory2_suffix_index_needed_1490_ir"
      doc := "Issue `#1490`/`#1491`: Skip dead `O(P)` Suffix indexing when `rem_after_first < 3` (`max_new <= 3`)."
      params := [("rem_after_first", .u64)]
      body := .retBool irDory2SuffixIndexNeeded1490Expr }
  , { name := "dory2_host_prefix_save_eligible_1491_ir"
      doc := "Issue `#1491`: Shared SSOT host prefix-cache eligibility (`prompt_len <= 16,384`)."
      params := [("prompt_len", .u64)]
      body := .retBool irDory2HostPrefixSaveEligible1491Expr }
  , { name := "dory2_cold_long_short_out_skip_draft_1491_ir"
      doc := "Issue `#1491`: Skip 38-layer draft cold prefill on uncacheable (`P > 16,384`) short-output (`max_new in {1, 2}`) cold prompts."
      params :=
        [ ("prompt_len", .u64)
        , ("effective_max_new", .u64)
        , ("num_loops", .u64)
        , ("draft_loops", .u64)
        , ("spec_enabled", .bool)
        , ("has_grammar", .bool)
        , ("has_tools", .bool)
        , ("thinking_on", .bool)
        , ("is_greedy", .bool)
        , ("has_any_reusable", .bool)
        , ("keep_draft_for_resend", .bool)
        , ("enabled", .bool) ]
      body := .retBool irDory2ColdLongShortOutSkipDraft1491Expr }
  ]

end LeanSonic.Proofs.Dory2SpecWidthAndColdDraft1490_1491
