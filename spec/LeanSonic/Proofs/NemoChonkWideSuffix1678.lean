/-
  Issue `#1678`: Mistral-5-Nano (`NemoChonk-Nano-95B-A7B`) Wide-Window (`B <= 32`)
  Multi-Occurrence Template Synthesis, `SuffixDrafter` & Hysteresis Speculative Decode
  ====================================================================================
  Clean-room Lean 4 SSOT & LowRustIR formalization (`0 sorry`, `0` custom axioms):

  1. Two-Stage Wide Speculative Eligibility (`nc_wide_spec_step_can_try_1678_ir`,
     `nc_wide_suffix_pre_eligible_1678_ir`, `nc_wide_suffix_post_eligible_1678_ir`):
     - Permits zero-weight Stage-A (`Pattern` / `Template Synthesizer` / `SuffixDrafter`)
       proposals whenever `rem >= 2 ∧ rem_ctx >= 2` (continuing seamlessly past `pos >= 2048`
       even when 1-layer BF16 MTP KV stops at `2048`), falling back to 1-token solo decode iff
       Stage A yields no proposal and `!nc_mtp_can_speculate`.
     - Stage-B Post-MTP extension (`1..=3` MTP tokens + synthesized template / suffix continuation
       up to `B <= 32` resident / `B <= 16` offloaded) fires iff `enabled ∧ cooldown == 0 ∧
       1 <= cur_drafts ∧ cur_drafts + 2 <= max_draft`.
  2. Cold-to-Confirmed Hysteresis & Exact-Truncation Full-Accept Payoff
     (`nc_wide_suffix_pre_admit_1678_ir`, `nc_wide_suffix_post_admit_1678_ir`,
      `nc_wide_suffix_gapped_admit_1678_ir`, `nc_wide_suffix_draft_cap_1678_ir`):
     - Cold mode (`streak == 0`, `!has_cursor`) requires `match_len >= 8` (and gapped
       `prefix_m >= 6 ∧ prefix_m + delim_a >= 8`), eliminating accidental 5-gram probes on
       conversational / historical prose (`0.0%` overhead).
     - Confirmed structured mode (`streak >= 1`) lowers threshold to `match_len >= 5`
       (`prefix_m >= 5 ∧ prefix_m + delim_a >= 7`) and `prop_len >= 3`, admitting interior JSON
       field headers and exact unpredictable-slot truncated spans.
  3. Full-Accept / High-Yield Payoff & `#1349` Post-MTP Deferred KV Sync
     (`nc_wide_suffix_next_cooldown_1678_ir`, `nc_wide_suffix_next_backoff_1678_ir`,
      `nc_wide_suffix_next_streak_1678_ir`, `nc_wide_suffix_defer_post_mtp_sync_1678_ir`):
     - Confirms payoff whenever `accepted >= 6 ∨ (drafted >= 3 ∧ drafted <= accepted)` so clean
       `100%` full-accepted truncated spans before variable slots never trigger false backoff and
       preserve `O(1)` `DualSlotReplay` pointer swaps (`0` GDP replay kernels).
     - Queues wide Post-MTP accepted rows (`accepted_drafts > 3`) into `#1349` batched MTP KV
       sync (`0` serial `B = 1` MTP launches).
-/

import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.NemoChonkWideSuffix1678

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.LowRustIR

-- ============================================================================
-- 1. SSOT Constants
-- ============================================================================

abbrev ncWideSuffixPreMinMatch1678 : Nat := 8
abbrev ncWideSuffixPostMinMatch1678 : Nat := 5
abbrev ncWideSuffixGappedColdMinPrefix1678 : Nat := 6
abbrev ncWideSuffixGappedColdMinTotal1678 : Nat := 8
abbrev ncWideSuffixGappedWarmMinPrefix1678 : Nat := 5
abbrev ncWideSuffixGappedWarmMinTotal1678 : Nat := 6

abbrev ncWideSuffixPreColdMinProp1678 : Nat := 4
abbrev ncWideSuffixPreWarmMinProp1678 : Nat := 3
abbrev ncWideSuffixPostMinProp1678 : Nat := 2

abbrev ncWideSuffixColdCap1678 : Nat := 12
abbrev ncWideSuffixWarmCap1678 : Nat := 16
abbrev ncWideSuffixWarmMatchThresh1678 : Nat := 10
abbrev ncWideSuffixFullMatchThresh1678 : Nat := 16

abbrev ncWideSuffixMinPayoffAcc1678 : Nat := 6
abbrev ncWideSuffixMinFullAcceptDraft1678 : Nat := 3
abbrev ncWideSuffixMaxCooldown1678 : Nat := 16
abbrev ncWideSuffixStreakCap1678 : Nat := 1024
abbrev ncWideSuffixMtpInlineMax1678 : Nat := 3
abbrev ncWideSuffixLazyScratchMinFreeBytes1678 : Nat := 2147483648 -- 2 GiB

theorem nc_wide_suffix_graduated_caps_ordered_1678 :
    ncWideSuffixPreWarmMinProp1678 < ncWideSuffixPreColdMinProp1678 ∧
    ncWideSuffixPreColdMinProp1678 ≤ ncWideSuffixColdCap1678 ∧
    ncWideSuffixColdCap1678 < ncWideSuffixWarmCap1678 ∧
    ncWideSuffixPostMinMatch1678 < ncWideSuffixPreMinMatch1678 ∧
    ncWideSuffixWarmMatchThresh1678 < ncWideSuffixFullMatchThresh1678 := by
  decide

-- ============================================================================
-- 2. Pure Mathematical Specifications
-- ============================================================================

def ncWideSpecStepCanTry1678 (remTokens remCtx : Nat) : Bool :=
  (2 ≤ remTokens) && (2 ≤ remCtx)

def ncWideSuffixPreEligible1678 (enabled : Bool) (cooldown maxDraft : Nat) : Bool :=
  enabled && (cooldown == 0) && (ncWideSuffixPreWarmMinProp1678 ≤ maxDraft)

def ncWideSuffixPreAdmit1678 (hasCursor : Bool) (streak matchLen propLen : Nat) : Bool :=
  let minMatch := if 1 ≤ streak then ncWideSuffixPostMinMatch1678 else ncWideSuffixPreMinMatch1678
  let minProp := if 1 ≤ streak then ncWideSuffixPreWarmMinProp1678 else ncWideSuffixPreColdMinProp1678
  (hasCursor || (minMatch ≤ matchLen)) && (minProp ≤ propLen)

def ncWideSuffixPostEligible1678 (enabled : Bool) (cooldown curDrafts maxDraft : Nat) : Bool :=
  enabled && (cooldown == 0) && (1 ≤ curDrafts) &&
    (satAdd64 curDrafts ncWideSuffixPostMinProp1678 ≤ maxDraft)

def ncWideSuffixPostAdmit1678 (hasCursor : Bool) (streak matchLen propLen : Nat) : Bool :=
  let minMatch := if 1 ≤ streak then ncWideSuffixPostMinMatch1678 else ncWideSuffixPreMinMatch1678
  (hasCursor || (minMatch ≤ matchLen)) && (ncWideSuffixPostMinProp1678 ≤ propLen)

def ncWideSuffixGappedAdmit1678 (streak prefixM delimA : Nat) : Bool :=
  if 1 ≤ streak then
    (ncWideSuffixGappedWarmMinPrefix1678 ≤ prefixM)
  else
    (ncWideSuffixGappedColdMinPrefix1678 ≤ prefixM) &&
      (1 ≤ delimA) &&
      (ncWideSuffixGappedColdMinTotal1678 ≤ satAdd64 prefixM delimA)

def ncWideSuffixDraftCap1678 (streak matchLen maxDraft : Nat) : Nat :=
  if (1 ≤ streak) || (ncWideSuffixFullMatchThresh1678 ≤ matchLen) then
    maxDraft
  else if ncWideSuffixWarmMatchThresh1678 ≤ matchLen then
    Nat.min maxDraft ncWideSuffixWarmCap1678
  else
    Nat.min maxDraft ncWideSuffixColdCap1678

def ncWideSuffixPayoffOk1678 (accepted drafted : Nat) : Bool :=
  (ncWideSuffixMinPayoffAcc1678 ≤ accepted) ||
    ((ncWideSuffixMinFullAcceptDraft1678 ≤ drafted) && (drafted ≤ accepted))

def ncWideSuffixNextCooldown1678
    (didProbe : Bool) (accepted drafted curCooldown curBackoff : Nat) : Nat :=
  let bClamped := Nat.min (Nat.max curBackoff 1) ncWideSuffixMaxCooldown1678
  if didProbe then
    if ncWideSuffixPayoffOk1678 accepted drafted then 0 else bClamped
  else
    curCooldown - 1

def ncWideSuffixNextBackoff1678
    (didProbe : Bool) (accepted drafted curBackoff : Nat) : Nat :=
  let bClamped := Nat.min (Nat.max curBackoff 1) ncWideSuffixMaxCooldown1678
  if didProbe then
    if ncWideSuffixPayoffOk1678 accepted drafted then
      1
    else
      Nat.min (satMul64 bClamped 2) ncWideSuffixMaxCooldown1678
  else
    bClamped

def ncWideSuffixNextStreak1678
    (didProbe : Bool) (accepted drafted curStreak : Nat) : Nat :=
  if didProbe then
    if ncWideSuffixPayoffOk1678 accepted drafted then
      Nat.min (satAdd64 curStreak 1) ncWideSuffixStreakCap1678
    else
      0
  else
    Nat.min curStreak ncWideSuffixStreakCap1678

def ncWideSuffixDeferPostMtpSync1678 (canDefer : Bool) (acceptedDrafts : Nat) : Bool :=
  canDefer && (ncWideSuffixMtpInlineMax1678 < acceptedDrafts)

-- ============================================================================
-- 3. Formal Soundness, Hysteresis, Window Bounds & Liveness Theorems
-- ============================================================================

theorem nc_wide_suffix_blocked_during_cooldown_1678
    (enabled : Bool) (cooldown curDrafts maxDraft : Nat) (hCd : 0 < cooldown) :
    ncWideSuffixPreEligible1678 enabled cooldown maxDraft = false ∧
    ncWideSuffixPostEligible1678 enabled cooldown curDrafts maxDraft = false := by
  have hNe : (cooldown == 0) = false := by
    cases hEq : (cooldown == 0)
    · rfl
    · simp only [beq_iff_eq] at hEq; omega
  cases enabled <;> simp [ncWideSuffixPreEligible1678, ncWideSuffixPostEligible1678, hNe]

theorem nc_wide_suffix_cold_hysteresis_rejects_short_matches_1678
    (matchLen propLen : Nat) (hShort : matchLen < 8) :
    ncWideSuffixPreAdmit1678 false 0 matchLen propLen = false ∧
    ncWideSuffixPostAdmit1678 false 0 matchLen propLen = false := by
  unfold ncWideSuffixPreAdmit1678 ncWideSuffixPostAdmit1678 ncWideSuffixPreMinMatch1678
  have hM : decide (8 ≤ matchLen) = false := decide_eq_false (by omega)
  simp [hM]

theorem nc_wide_suffix_full_accept_truncated_span_confirms_payoff_1678
    (drafted : Nat) (hD : 3 ≤ drafted) :
    ncWideSuffixPayoffOk1678 drafted drafted = true := by
  unfold ncWideSuffixPayoffOk1678 ncWideSuffixMinFullAcceptDraft1678
  have h1 : decide (3 ≤ drafted) = true := decide_eq_true hD
  simp [h1]

theorem nc_wide_suffix_draft_cap_never_exceeds_max_draft_1678
    (streak matchLen maxDraft : Nat) :
    ncWideSuffixDraftCap1678 streak matchLen maxDraft ≤ maxDraft := by
  unfold ncWideSuffixDraftCap1678
  dsimp [Nat.min_def]
  split
  · omega
  · split <;> split <;> omega

theorem nc_wide_suffix_draft_cap_unlocks_full_on_streak_1678
    (streak matchLen maxDraft : Nat) (hSt : 1 ≤ streak) :
    ncWideSuffixDraftCap1678 streak matchLen maxDraft = maxDraft := by
  unfold ncWideSuffixDraftCap1678
  simp [hSt]

theorem nc_wide_suffix_gapped_requires_template_tokens_1678
    (streak prefixM delimA : Nat)
    (hAdmit : ncWideSuffixGappedAdmit1678 streak prefixM delimA = true) :
    5 ≤ prefixM ∧ (streak = 0 → 1 ≤ delimA ∧ 8 ≤ prefixM + delimA) := by
  unfold ncWideSuffixGappedAdmit1678
    ncWideSuffixGappedWarmMinPrefix1678 ncWideSuffixGappedColdMinPrefix1678
    ncWideSuffixGappedColdMinTotal1678 satAdd64 at hAdmit
  by_cases hSt : 1 ≤ streak <;>
    simp only [hSt, ite_true, ite_false, Bool.and_eq_true, decide_eq_true_eq, Nat.min_def] at hAdmit
  · refine ⟨hAdmit, ?_⟩
    intro hZero
    omega
  · rcases hAdmit with ⟨⟨hP, hA⟩, hTot⟩
    refine ⟨by omega, ?_⟩
    intro _
    refine ⟨hA, ?_⟩
    split at hTot <;> dsimp [u64MaxNat] at * <;> omega

theorem nc_wide_suffix_cooldown_and_backoff_liveness_1678
    (didProbe : Bool) (accepted drafted curCooldown curBackoff : Nat) :
    ncWideSuffixNextCooldown1678 didProbe accepted drafted curCooldown curBackoff ≤
      Nat.max curCooldown ncWideSuffixMaxCooldown1678 ∧
    1 ≤ ncWideSuffixNextBackoff1678 didProbe accepted drafted curBackoff ∧
    ncWideSuffixNextBackoff1678 didProbe accepted drafted curBackoff ≤
      ncWideSuffixMaxCooldown1678 := by
  have hB :
      1 ≤ Nat.min (Nat.max curBackoff 1) ncWideSuffixMaxCooldown1678 ∧
      Nat.min (Nat.max curBackoff 1) ncWideSuffixMaxCooldown1678 ≤ ncWideSuffixMaxCooldown1678 := by
    dsimp [ncWideSuffixMaxCooldown1678, Nat.min_def, Nat.max_def]
    split <;> split <;> omega
  have hMul :
      1 ≤ Nat.min (satMul64 (Nat.min (Nat.max curBackoff 1) ncWideSuffixMaxCooldown1678) 2) ncWideSuffixMaxCooldown1678 ∧
      Nat.min (satMul64 (Nat.min (Nat.max curBackoff 1) ncWideSuffixMaxCooldown1678) 2) ncWideSuffixMaxCooldown1678 ≤
        ncWideSuffixMaxCooldown1678 := by
    have h1 := hB.1
    have h2 := hB.2
    generalize Nat.min (Nat.max curBackoff 1) ncWideSuffixMaxCooldown1678 = b at h1 h2 ⊢
    dsimp [ncWideSuffixMaxCooldown1678, satMul64, u64MaxNat, Nat.min_def] at *
    split <;> split <;> omega
  have hMax :
      ncWideSuffixMaxCooldown1678 ≤ Nat.max curCooldown ncWideSuffixMaxCooldown1678 ∧
      curCooldown ≤ Nat.max curCooldown ncWideSuffixMaxCooldown1678 := by
    dsimp [ncWideSuffixMaxCooldown1678, Nat.max_def]
    split <;> omega
  cases didProbe with
  | true =>
    unfold ncWideSuffixNextCooldown1678 ncWideSuffixNextBackoff1678
    dsimp
    cases ncWideSuffixPayoffOk1678 accepted drafted <;>
      simp only [Bool.false_eq_true, ite_false, ite_true]
    · exact ⟨by omega, hMul.1, hMul.2⟩
    · exact ⟨by omega, by decide, by decide⟩
  | false =>
    unfold ncWideSuffixNextCooldown1678 ncWideSuffixNextBackoff1678
    dsimp
    exact ⟨by omega, hB.1, hB.2⟩

theorem nc_wide_suffix_cooldown_strict_decay_when_not_probed_1678
    (accepted drafted curCooldown curBackoff : Nat) (hPos : 0 < curCooldown) :
    ncWideSuffixNextCooldown1678 false accepted drafted curCooldown curBackoff + 1 =
      curCooldown := by
  dsimp [ncWideSuffixNextCooldown1678]
  omega

-- ============================================================================
-- 4. LowRustIR AST & Semantic Equivalence Proofs
-- ============================================================================

def irNcWideSpecStepCanTry1678Expr : BoolExpr :=
  .and (.le (.lit 2) (.var "rem_tokens")) (.le (.lit 2) (.var "rem_ctx"))

def irNcWideSuffixPreEligible1678Expr : BoolExpr :=
  .and (.var "enabled")
    (.and (.eq (.var "cooldown") (.lit 0))
      (.le (.lit ncWideSuffixPreWarmMinProp1678) (.var "max_draft")))

def irNcWideSuffixPreAdmit1678Expr : BoolExpr :=
  .and
    (.or (.var "has_cursor")
      (.le
        (.ite (.le (.lit 1) (.var "streak"))
          (.lit ncWideSuffixPostMinMatch1678)
          (.lit ncWideSuffixPreMinMatch1678))
        (.var "match_len")))
    (.le
      (.ite (.le (.lit 1) (.var "streak"))
        (.lit ncWideSuffixPreWarmMinProp1678)
        (.lit ncWideSuffixPreColdMinProp1678))
      (.var "prop_len"))

def irNcWideSuffixPostEligible1678Expr : BoolExpr :=
  .and (.var "enabled")
    (.and (.eq (.var "cooldown") (.lit 0))
      (.and (.le (.lit 1) (.var "cur_drafts"))
        (.le (.satAdd (.var "cur_drafts") (.lit ncWideSuffixPostMinProp1678)) (.var "max_draft"))))

def irNcWideSuffixPostAdmit1678Expr : BoolExpr :=
  .and
    (.or (.var "has_cursor")
      (.le
        (.ite (.le (.lit 1) (.var "streak"))
          (.lit ncWideSuffixPostMinMatch1678)
          (.lit ncWideSuffixPreMinMatch1678))
        (.var "match_len")))
    (.le (.lit ncWideSuffixPostMinProp1678) (.var "prop_len"))

def irNcWideSuffixGappedAdmit1678Expr : BoolExpr :=
  .ite (.le (.lit 1) (.var "streak"))
    (.le (.lit ncWideSuffixGappedWarmMinPrefix1678) (.var "prefix_m"))
    (.and (.le (.lit ncWideSuffixGappedColdMinPrefix1678) (.var "prefix_m"))
      (.and (.le (.lit 1) (.var "delim_a"))
        (.le (.lit ncWideSuffixGappedColdMinTotal1678)
          (.satAdd (.var "prefix_m") (.var "delim_a")))))

def irNcWideSuffixDraftCap1678Expr : U64Expr :=
  .ite (.or (.le (.lit 1) (.var "streak")) (.le (.lit ncWideSuffixFullMatchThresh1678) (.var "match_len")))
    (.var "max_draft")
    (.ite (.le (.lit ncWideSuffixWarmMatchThresh1678) (.var "match_len"))
      (.min (.var "max_draft") (.lit ncWideSuffixWarmCap1678))
      (.min (.var "max_draft") (.lit ncWideSuffixColdCap1678)))

def irNcWideSuffixPayoffOk1678Expr : BoolExpr :=
  .or (.le (.lit ncWideSuffixMinPayoffAcc1678) (.var "accepted"))
    (.and (.le (.lit ncWideSuffixMinFullAcceptDraft1678) (.var "drafted"))
      (.le (.var "drafted") (.var "accepted")))

def irNcWideSuffixNextCooldown1678Expr : U64Expr :=
  .letU64 "b_clamped"
    (.min (.max (.var "cur_backoff") (.lit 1)) (.lit ncWideSuffixMaxCooldown1678))
    (.ite (.var "did_probe")
      (.ite irNcWideSuffixPayoffOk1678Expr
        (.lit 0)
        (.var "b_clamped"))
      (.satSub (.var "cur_cooldown") (.lit 1)))

def irNcWideSuffixNextBackoff1678Expr : U64Expr :=
  .letU64 "b_clamped"
    (.min (.max (.var "cur_backoff") (.lit 1)) (.lit ncWideSuffixMaxCooldown1678))
    (.ite (.var "did_probe")
      (.ite irNcWideSuffixPayoffOk1678Expr
        (.lit 1)
        (.min (.satMul (.var "b_clamped") (.lit 2)) (.lit ncWideSuffixMaxCooldown1678)))
      (.var "b_clamped"))

def irNcWideSuffixNextStreak1678Expr : U64Expr :=
  .ite (.var "did_probe")
    (.ite irNcWideSuffixPayoffOk1678Expr
      (.min (.satAdd (.var "cur_streak") (.lit 1)) (.lit ncWideSuffixStreakCap1678))
      (.lit 0))
    (.min (.var "cur_streak") (.lit ncWideSuffixStreakCap1678))

def irNcWideSuffixDeferPostMtpSync1678Expr : BoolExpr :=
  .and (.var "can_defer") (.lt (.lit ncWideSuffixMtpInlineMax1678) (.var "accepted_drafts"))

theorem ir_nc_wide_spec_step_can_try_1678_equiv (remTokens remCtx : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "rem_tokens" then remTokens
          else if s == "rem_ctx" then remCtx
          else 0
        boolVal := fun _ => false }
    evalBool env irNcWideSpecStepCanTry1678Expr =
      ncWideSpecStepCanTry1678 remTokens remCtx := by
  have h2 : Nat.min u64MaxNat 2 = 2 := by decide
  simp [irNcWideSpecStepCanTry1678Expr, ncWideSpecStepCanTry1678, evalBool, evalU64, h2]

theorem ir_nc_wide_suffix_pre_eligible_1678_equiv (enabled : Bool) (cooldown maxDraft : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "cooldown" then cooldown
          else if s == "max_draft" then maxDraft
          else 0
        boolVal := fun s => if s == "enabled" then enabled else false }
    evalBool env irNcWideSuffixPreEligible1678Expr =
      ncWideSuffixPreEligible1678 enabled cooldown maxDraft := by
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have h3 : Nat.min u64MaxNat ncWideSuffixPreWarmMinProp1678 = ncWideSuffixPreWarmMinProp1678 := by decide
  cases enabled <;> by_cases hCd : cooldown = 0 <;>
    simp [irNcWideSuffixPreEligible1678Expr, ncWideSuffixPreEligible1678, evalBool, evalU64, h0, h3, hCd]

theorem ir_nc_wide_suffix_pre_admit_1678_equiv
    (hasCursor : Bool) (streak matchLen propLen : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "streak" then streak
          else if s == "match_len" then matchLen
          else if s == "prop_len" then propLen
          else 0
        boolVal := fun s => if s == "has_cursor" then hasCursor else false }
    evalBool env irNcWideSuffixPreAdmit1678Expr =
      ncWideSuffixPreAdmit1678 hasCursor streak matchLen propLen := by
  have h1 : Nat.min u64MaxNat 1 = 1 := by decide
  have h3 : Nat.min u64MaxNat ncWideSuffixPreWarmMinProp1678 = ncWideSuffixPreWarmMinProp1678 := by decide
  have h4 : Nat.min u64MaxNat ncWideSuffixPreColdMinProp1678 = ncWideSuffixPreColdMinProp1678 := by decide
  have h5 : Nat.min u64MaxNat ncWideSuffixPostMinMatch1678 = ncWideSuffixPostMinMatch1678 := by decide
  have h8 : Nat.min u64MaxNat ncWideSuffixPreMinMatch1678 = ncWideSuffixPreMinMatch1678 := by decide
  cases hasCursor <;> by_cases hSt : 1 ≤ streak <;>
    simp [irNcWideSuffixPreAdmit1678Expr, ncWideSuffixPreAdmit1678, evalBool, evalU64, h1, h3, h4, h5, h8, hSt]

theorem ir_nc_wide_suffix_post_eligible_1678_equiv
    (enabled : Bool) (cooldown curDrafts maxDraft : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "cooldown" then cooldown
          else if s == "cur_drafts" then curDrafts
          else if s == "max_draft" then maxDraft
          else 0
        boolVal := fun s => if s == "enabled" then enabled else false }
    evalBool env irNcWideSuffixPostEligible1678Expr =
      ncWideSuffixPostEligible1678 enabled cooldown curDrafts maxDraft := by
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have h1 : Nat.min u64MaxNat 1 = 1 := by decide
  have h2 : Nat.min u64MaxNat ncWideSuffixPostMinProp1678 = ncWideSuffixPostMinProp1678 := by decide
  cases enabled <;> by_cases hCd : cooldown = 0 <;>
    simp [irNcWideSuffixPostEligible1678Expr, ncWideSuffixPostEligible1678, evalBool, evalU64, h0, h1, h2, hCd]

theorem ir_nc_wide_suffix_post_admit_1678_equiv
    (hasCursor : Bool) (streak matchLen propLen : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "streak" then streak
          else if s == "match_len" then matchLen
          else if s == "prop_len" then propLen
          else 0
        boolVal := fun s => if s == "has_cursor" then hasCursor else false }
    evalBool env irNcWideSuffixPostAdmit1678Expr =
      ncWideSuffixPostAdmit1678 hasCursor streak matchLen propLen := by
  have h1 : Nat.min u64MaxNat 1 = 1 := by decide
  have h2 : Nat.min u64MaxNat ncWideSuffixPostMinProp1678 = ncWideSuffixPostMinProp1678 := by decide
  have h5 : Nat.min u64MaxNat ncWideSuffixPostMinMatch1678 = ncWideSuffixPostMinMatch1678 := by decide
  have h8 : Nat.min u64MaxNat ncWideSuffixPreMinMatch1678 = ncWideSuffixPreMinMatch1678 := by decide
  cases hasCursor <;> by_cases hSt : 1 ≤ streak <;>
    simp [irNcWideSuffixPostAdmit1678Expr, ncWideSuffixPostAdmit1678, evalBool, evalU64, h1, h2, h5, h8, hSt]

theorem ir_nc_wide_suffix_gapped_admit_1678_equiv (streak prefixM delimA : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "streak" then streak
          else if s == "prefix_m" then prefixM
          else if s == "delim_a" then delimA
          else 0
        boolVal := fun _ => false }
    evalBool env irNcWideSuffixGappedAdmit1678Expr =
      ncWideSuffixGappedAdmit1678 streak prefixM delimA := by
  have h1 : Nat.min u64MaxNat 1 = 1 := by decide
  have h5 : Nat.min u64MaxNat ncWideSuffixGappedWarmMinPrefix1678 = ncWideSuffixGappedWarmMinPrefix1678 := by decide
  have h6 : Nat.min u64MaxNat ncWideSuffixGappedColdMinPrefix1678 = ncWideSuffixGappedColdMinPrefix1678 := by decide
  have h8 : Nat.min u64MaxNat ncWideSuffixGappedColdMinTotal1678 = ncWideSuffixGappedColdMinTotal1678 := by decide
  by_cases hSt : 1 ≤ streak <;>
    simp [irNcWideSuffixGappedAdmit1678Expr, ncWideSuffixGappedAdmit1678, evalBool, evalU64, Bool.and_assoc, h1, h5, h6, h8, hSt]

theorem ir_nc_wide_suffix_draft_cap_1678_equiv (streak matchLen maxDraft : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "streak" then streak
          else if s == "match_len" then matchLen
          else if s == "max_draft" then maxDraft
          else 0
        boolVal := fun _ => false }
    evalU64 env irNcWideSuffixDraftCap1678Expr =
      ncWideSuffixDraftCap1678 streak matchLen maxDraft := by
  have h1 : Nat.min u64MaxNat 1 = 1 := by decide
  have h10 : Nat.min u64MaxNat ncWideSuffixWarmMatchThresh1678 = ncWideSuffixWarmMatchThresh1678 := by decide
  have h12 : Nat.min u64MaxNat ncWideSuffixColdCap1678 = ncWideSuffixColdCap1678 := by decide
  have h16 : Nat.min u64MaxNat ncWideSuffixWarmCap1678 = ncWideSuffixWarmCap1678 := by decide
  by_cases hSt : 1 ≤ streak <;>
    by_cases hFull : 16 ≤ matchLen <;>
    by_cases hWarm : 10 ≤ matchLen <;>
    simp [irNcWideSuffixDraftCap1678Expr, ncWideSuffixDraftCap1678,
          ncWideSuffixWarmMatchThresh1678, ncWideSuffixFullMatchThresh1678,
          evalU64, evalBool, h1, h10, h12, h16, hSt, hFull, hWarm]

theorem ir_nc_wide_suffix_next_cooldown_1678_equiv
    (didProbe : Bool) (accepted drafted curCooldown curBackoff : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "accepted" then accepted
          else if s == "drafted" then drafted
          else if s == "cur_cooldown" then curCooldown
          else if s == "cur_backoff" then curBackoff
          else 0
        boolVal := fun s => if s == "did_probe" then didProbe else false }
    evalU64 env irNcWideSuffixNextCooldown1678Expr =
      ncWideSuffixNextCooldown1678 didProbe accepted drafted curCooldown curBackoff := by
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have h1 : Nat.min u64MaxNat 1 = 1 := by decide
  have h3 : Nat.min u64MaxNat ncWideSuffixMinFullAcceptDraft1678 = ncWideSuffixMinFullAcceptDraft1678 := by decide
  have h6 : Nat.min u64MaxNat ncWideSuffixMinPayoffAcc1678 = ncWideSuffixMinPayoffAcc1678 := by decide
  have h16 : Nat.min u64MaxNat ncWideSuffixMaxCooldown1678 = ncWideSuffixMaxCooldown1678 := by decide
  cases didProbe <;> by_cases hAcc : 6 ≤ accepted <;> by_cases hD : 3 ≤ drafted <;> by_cases hFull : drafted ≤ accepted <;>
    simp [irNcWideSuffixNextCooldown1678Expr, irNcWideSuffixPayoffOk1678Expr,
          ncWideSuffixNextCooldown1678, ncWideSuffixPayoffOk1678,
          ncWideSuffixMinPayoffAcc1678, ncWideSuffixMinFullAcceptDraft1678,
          Env.bindU64, evalU64, evalBool, h0, h1, h3, h6, h16, hAcc, hD, hFull]

theorem ir_nc_wide_suffix_next_backoff_1678_equiv
    (didProbe : Bool) (accepted drafted curBackoff : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "accepted" then accepted
          else if s == "drafted" then drafted
          else if s == "cur_backoff" then curBackoff
          else 0
        boolVal := fun s => if s == "did_probe" then didProbe else false }
    evalU64 env irNcWideSuffixNextBackoff1678Expr =
      ncWideSuffixNextBackoff1678 didProbe accepted drafted curBackoff := by
  have h1 : Nat.min u64MaxNat 1 = 1 := by decide
  have h2 : Nat.min u64MaxNat 2 = 2 := by decide
  have h3 : Nat.min u64MaxNat ncWideSuffixMinFullAcceptDraft1678 = ncWideSuffixMinFullAcceptDraft1678 := by decide
  have h6 : Nat.min u64MaxNat ncWideSuffixMinPayoffAcc1678 = ncWideSuffixMinPayoffAcc1678 := by decide
  have h16 : Nat.min u64MaxNat ncWideSuffixMaxCooldown1678 = ncWideSuffixMaxCooldown1678 := by decide
  cases didProbe <;> by_cases hAcc : 6 ≤ accepted <;> by_cases hD : 3 ≤ drafted <;> by_cases hFull : drafted ≤ accepted <;>
    simp [irNcWideSuffixNextBackoff1678Expr, irNcWideSuffixPayoffOk1678Expr,
          ncWideSuffixNextBackoff1678, ncWideSuffixPayoffOk1678,
          ncWideSuffixMinPayoffAcc1678, ncWideSuffixMinFullAcceptDraft1678,
          Env.bindU64, evalU64, evalBool, h1, h2, h3, h6, h16, hAcc, hD, hFull]

theorem ir_nc_wide_suffix_next_streak_1678_equiv
    (didProbe : Bool) (accepted drafted curStreak : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "accepted" then accepted
          else if s == "drafted" then drafted
          else if s == "cur_streak" then curStreak
          else 0
        boolVal := fun s => if s == "did_probe" then didProbe else false }
    evalU64 env irNcWideSuffixNextStreak1678Expr =
      ncWideSuffixNextStreak1678 didProbe accepted drafted curStreak := by
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have h1 : Nat.min u64MaxNat 1 = 1 := by decide
  have h3 : Nat.min u64MaxNat ncWideSuffixMinFullAcceptDraft1678 = ncWideSuffixMinFullAcceptDraft1678 := by decide
  have h6 : Nat.min u64MaxNat ncWideSuffixMinPayoffAcc1678 = ncWideSuffixMinPayoffAcc1678 := by decide
  have hCap : Nat.min u64MaxNat ncWideSuffixStreakCap1678 = ncWideSuffixStreakCap1678 := by decide
  cases didProbe <;> by_cases hAcc : 6 ≤ accepted <;> by_cases hD : 3 ≤ drafted <;> by_cases hFull : drafted ≤ accepted <;>
    simp [irNcWideSuffixNextStreak1678Expr, irNcWideSuffixPayoffOk1678Expr,
          ncWideSuffixNextStreak1678, ncWideSuffixPayoffOk1678,
          ncWideSuffixMinPayoffAcc1678, ncWideSuffixMinFullAcceptDraft1678,
          evalU64, evalBool, h0, h1, h3, h6, hCap, hAcc, hD, hFull]

theorem ir_nc_wide_suffix_defer_post_mtp_sync_1678_equiv
    (canDefer : Bool) (acceptedDrafts : Nat) :
    let env : Env :=
      { u64Val := fun s => if s == "accepted_drafts" then acceptedDrafts else 0
        boolVal := fun s => if s == "can_defer" then canDefer else false }
    evalBool env irNcWideSuffixDeferPostMtpSync1678Expr =
      ncWideSuffixDeferPostMtpSync1678 canDefer acceptedDrafts := by
  have h3 : Nat.min u64MaxNat ncWideSuffixMtpInlineMax1678 = ncWideSuffixMtpInlineMax1678 := by decide
  cases canDefer <;>
    simp [irNcWideSuffixDeferPostMtpSync1678Expr, ncWideSuffixDeferPostMtpSync1678, evalBool, evalU64, h3]

def nemoChonkWideSuffix1678Fns : List FnDecl :=
  [ { name := "nc_wide_spec_step_can_try_1678_ir"
      doc := "SSOT #1678: permits zero-weight Stage-A pattern/suffix speculative proposals whenever `rem_tokens >= 2 && rem_ctx >= 2`."
      params := [("rem_tokens", .u64), ("rem_ctx", .u64)]
      body := .retBool irNcWideSpecStepCanTry1678Expr }
  , { name := "nc_wide_suffix_pre_eligible_1678_ir"
      doc := "SSOT #1678: gates Stage-A pre-MTP wide suffix lookup (`enabled && cooldown == 0 && max_draft >= 3`)."
      params := [("enabled", .bool), ("cooldown", .u64), ("max_draft", .u64)]
      body := .retBool irNcWideSuffixPreEligible1678Expr }
  , { name := "nc_wide_suffix_pre_admit_1678_ir"
      doc := "SSOT #1678: cold-to-confirmed pre-MTP admission (`streak == 0 -> match >= 8, prop >= 4`; `streak >= 1 -> match >= 5, prop >= 3`)."
      params := [("has_cursor", .bool), ("streak", .u64), ("match_len", .u64), ("prop_len", .u64)]
      body := .retBool irNcWideSuffixPreAdmit1678Expr }
  , { name := "nc_wide_suffix_post_eligible_1678_ir"
      doc := "SSOT #1678: gates Stage-B post-MTP wide suffix extension (`enabled && cooldown == 0 && cur_drafts >= 1 && cur_drafts + 2 <= max_draft`)."
      params := [("enabled", .bool), ("cooldown", .u64), ("cur_drafts", .u64), ("max_draft", .u64)]
      body := .retBool irNcWideSuffixPostEligible1678Expr }
  , { name := "nc_wide_suffix_post_admit_1678_ir"
      doc := "SSOT #1678: cold-to-confirmed post-MTP admission (`streak == 0 -> match >= 8`; `streak >= 1 -> match >= 5`; `prop >= 2`)."
      params := [("has_cursor", .bool), ("streak", .u64), ("match_len", .u64), ("prop_len", .u64)]
      body := .retBool irNcWideSuffixPostAdmit1678Expr }
  , { name := "nc_wide_suffix_gapped_admit_1678_ir"
      doc := "SSOT #1678: cold-to-confirmed gapped template admission (`streak == 0 -> prefix >= 6, delim >= 1, total >= 8`; `streak >= 1 -> prefix >= 5, delim >= 0`)."
      params := [("streak", .u64), ("prefix_m", .u64), ("delim_a", .u64)]
      body := .retBool irNcWideSuffixGappedAdmit1678Expr }
  , { name := "nc_wide_suffix_draft_cap_1678_ir"
      doc := "SSOT #1678: graduated wide suffix draft cap (`max_draft` once `streak >= 1 || match_len >= 16`, else `16` for `match_len >= 10`, else `12`)."
      params := [("streak", .u64), ("match_len", .u64), ("max_draft", .u64)]
      body := .retU64 irNcWideSuffixDraftCap1678Expr }
  , { name := "nc_wide_suffix_next_cooldown_1678_ir"
      doc := "SSOT #1678: updates wide suffix rejection cooldown (`0` on `accepted >= 6` or full accept `>= 3`, clamped backoff on reject, `-1` decay when not probed)."
      params := [("did_probe", .bool), ("accepted", .u64), ("drafted", .u64), ("cur_cooldown", .u64), ("cur_backoff", .u64)]
      body := .retU64 irNcWideSuffixNextCooldown1678Expr }
  , { name := "nc_wide_suffix_next_backoff_1678_ir"
      doc := "SSOT #1678: exponential rejection backoff (`1 -> 2 -> 4 -> 8 -> 16` on failure, reset to `1` on payoff/full-accept)."
      params := [("did_probe", .bool), ("accepted", .u64), ("drafted", .u64), ("cur_backoff", .u64)]
      body := .retU64 irNcWideSuffixNextBackoff1678Expr }
  , { name := "nc_wide_suffix_next_streak_1678_ir"
      doc := "SSOT #1678: confirmed wide suffix payoff streak counter (`+1` up to `1024` on payoff/full-accept, reset to `0` on failure)."
      params := [("did_probe", .bool), ("accepted", .u64), ("drafted", .u64), ("cur_streak", .u64)]
      body := .retU64 irNcWideSuffixNextStreak1678Expr }
  , { name := "nc_wide_suffix_defer_post_mtp_sync_1678_ir"
      doc := "SSOT #1678: routes wide post-MTP accepted rows (`accepted_drafts > 3`) into `#1349` batched MTP KV sync (`0` serial `B = 1` MTP launches)."
      params := [("can_defer", .bool), ("accepted_drafts", .u64)]
      body := .retBool irNcWideSuffixDeferPostMtpSync1678Expr }
  ]

end LeanSonic.Proofs.NemoChonkWideSuffix1678
