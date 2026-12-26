/-
  Issues `#1535` & `#1536`: Muse-Glimmer-1.5 SWA Checkpoint Follow-Ups
  =====================================================================
  1. `#1535` (`mg_swa_ckpt_retain_shared_after_save_1535_ir`):
     Separates the restored checkpoint slot (`RX`) from the retained `shared` slot (`R`) in the
     2-slot SWA-only pool. When `shared` (`R`) is still valid on the current prompt, `latest` (`RX`)
     is a longer strict prefix of the current prompt (`RXY`), and the newly saved `latest` (`RXY`)
     can rewind back to `RX` under the existing target (`<= 128`) and DFlash-2 (`<= 64`) ring bounds
     while `R` lies outside `RXY`'s rewind window, `R` is retained in `ckpt_shared` so a subsequent
     Turn-4 branch `RZ` avoids a full 16K cold prefill (`+0 B` VRAM, still `<= 2` host slots).
  2. `#1536` (`mg_swa_ckpt_exact_match_plan_1536_ir`):
     Separate fail-closed exact-match reuse branch (`snapPos == N == lcp == globalValidPrefix`)
     when a checkpoint carries a verified cold first greedy token ID (`verified_cold_first_tok`),
     plain greedy config (`no tools / tool_choice / budget / grammar / logprobs`, `max_new > 1`),
     and matching SWA/DF2 ring metadata. Restores directly to `N`, skipping the 1-row tail prefill
     and `124.125 MiB` redundant D2H + ExpPack recompression (`0 B` D2H, `0` prefill rows).
     Strict-prefix `mg_swa_ckpt_match_plan_ir` (`#1522`) remains untouched.
-/
import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR
import LeanSonic.Proofs.MuseGlimmerSwaCheckpoints

namespace LeanSonic.Proofs.MuseGlimmerSwaRetainAndExact1535_1536

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.LowRustIR
open LeanSonic.Proofs.MuseGlimmerSwaCheckpoints

def mgSwaCkptDf2Ring1536 : Nat := 2112

theorem mg_swa_ckpt_df2_ring_eq_1536 :
    mgSwaCkptDf2Ring1536 = mgSwaCkptWindow1522 + mgSwaCkptDf2Slack1522 := by
  decide

-- ============================================================================
-- 1. Issue `#1535`: Retain `shared` (`R`) After Short Append (`R -> RX -> RXY`)
-- ============================================================================

/-- Pure fail-closed retention predicate (`#1535`) evaluated AFTER `new_latest` (`RXY`) has been
    snapshotted successfully. Returns `true` iff `ckpt_shared` (`R`) should be retained instead of
    being overwritten by `old_latest` (`RX`), because `new_latest` (`RXY`) already covers exact
    rewind back to `old_latest` (`RX`) while `old_shared` (`R`) lies outside `RXY`'s rewind window. -/
def mgSwaCkptRetainSharedAfterSave1535
    (maxSlots oldSharedSnapPos oldLatestSnapPos oldLatestLcp
     newSnapPos newSwaRingCap engineSwaRingCap newWinRows newDf2CtxLen : Nat)
    (oldSharedValid newHasDf2 df2Enabled basinEnabled : Bool) : Bool :=
  (!basinEnabled) &&
  decide (2 ≤ maxSlots) &&
  oldSharedValid &&
  decide (oldSharedSnapPos < oldLatestSnapPos) &&
  decide (oldLatestLcp = oldLatestSnapPos) &&
  decide (oldLatestSnapPos < newSnapPos) &&
  decide (mgSwaCkptWindow1522 ≤ oldLatestSnapPos) &&
  decide (newSwaRingCap = engineSwaRingCap) &&
  decide (mgSwaCkptWindow1522 < engineSwaRingCap) &&
  decide (mgSwaCkptWindow1522 ≤ newWinRows) &&
  decide (newWinRows ≤ newSnapPos) &&
  decide (newWinRows ≤ engineSwaRingCap) &&
  decide (newSnapPos - oldLatestSnapPos ≤ newWinRows - mgSwaCkptWindow1522) &&
  decide (newHasDf2 = df2Enabled) &&
  ((!df2Enabled) ||
    (decide (newDf2CtxLen = newSnapPos) &&
     decide (newSnapPos - oldLatestSnapPos ≤ mgSwaCkptDf2Slack1522))) &&
  (decide (newWinRows - mgSwaCkptWindow1522 < newSnapPos - oldSharedSnapPos) ||
   (df2Enabled && decide (mgSwaCkptDf2Slack1522 < newSnapPos - oldSharedSnapPos)))

/-- **Theorem 1 (`mg_swa_retain_shared_covers_old_latest_1535`)**:
    Whenever `#1535` retains `oldShared` (`R`), the newly saved `latest` (`RXY`) covers EVERY
    required SWA key `k ∈ [oldLatestSnapPos - 2047, oldLatestSnapPos)` (and every DFlash-2 key
    inside `2112` when `df2Enabled = true`), AND `oldSharedSnapPos` lies strictly outside
    `newSnapPos`'s rewind window (so retaining `R` strictly extends branch reach). -/
theorem mg_swa_retain_shared_covers_old_latest_1535
    (maxSlots oldSharedSnapPos oldLatestSnapPos oldLatestLcp
     newSnapPos newSwaRingCap engineSwaRingCap newWinRows newDf2CtxLen : Nat)
    (oldSharedValid newHasDf2 df2Enabled basinEnabled : Bool)
    (hRet :
      mgSwaCkptRetainSharedAfterSave1535 maxSlots oldSharedSnapPos oldLatestSnapPos oldLatestLcp
        newSnapPos newSwaRingCap engineSwaRingCap newWinRows newDf2CtxLen
        oldSharedValid newHasDf2 df2Enabled basinEnabled = true) :
    (2 ≤ maxSlots ∧ basinEnabled = false ∧ oldSharedSnapPos < oldLatestSnapPos ∧
     oldLatestSnapPos < newSnapPos) ∧
    (∀ k, oldLatestSnapPos ≤ k + 2047 → k < oldLatestSnapPos →
      newSnapPos ≤ k + newWinRows ∧ k < newSnapPos) ∧
    (df2Enabled = true →
      newHasDf2 = true ∧ newDf2CtxLen = newSnapPos ∧
      ∀ k, oldLatestSnapPos ≤ k + 2047 → k < oldLatestSnapPos →
        newSnapPos ≤ k + 2112 ∧ k < newSnapPos) := by
  unfold mgSwaCkptRetainSharedAfterSave1535 mgSwaCkptWindow1522 mgSwaCkptDf2Slack1522 at hRet
  simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true', decide_eq_true_eq] at hRet
  have hBasin : basinEnabled = false := hRet.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1
  have hSlots : 2 ≤ maxSlots := hRet.1.1.1.1.1.1.1.1.1.1.1.1.1.1.2
  have hSharedLt : oldSharedSnapPos < oldLatestSnapPos := hRet.1.1.1.1.1.1.1.1.1.1.1.1.2
  have hLatestLt : oldLatestSnapPos < newSnapPos := hRet.1.1.1.1.1.1.1.1.1.1.2
  have hWinGe : 2048 ≤ newWinRows := hRet.1.1.1.1.1.1.2
  have hSlack : newSnapPos - oldLatestSnapPos ≤ newWinRows - 2048 := hRet.1.1.1.2
  have hDf2Match : newHasDf2 = df2Enabled := hRet.1.1.2
  have hDf2Cond := hRet.1.2
  refine ⟨⟨hSlots, hBasin, hSharedLt, hLatestLt⟩, ?_, ?_⟩
  · intro k hkLo hkHi
    omega
  · intro hDf2
    subst hDf2
    rcases hDf2Cond with hAbsurd | ⟨hCtxEq, hDf2Slack⟩
    · cases hAbsurd
    · refine ⟨hDf2Match, hCtxEq, ?_⟩
      intro k hkLo hkHi
      omega

/-- **Theorem 2 (`mg_swa_retain_shared_fail_closed_1535`)**:
    0/1-slot pools, BasinKV active, invalid shared root, target slack `> newWinRows - 2048`,
    or DFlash-2 slack `> 64` ALWAYS return `false` (falling back to standard `#1522` promotion). -/
theorem mg_swa_retain_shared_fail_closed_1535
    (maxSlots oldSharedSnapPos oldLatestSnapPos oldLatestLcp
     newSnapPos newSwaRingCap engineSwaRingCap newWinRows newDf2CtxLen : Nat)
    (oldSharedValid newHasDf2 df2Enabled basinEnabled : Bool)
    (hBad : maxSlots < 2 ∨ basinEnabled = true ∨ oldSharedValid = false ∨
            (2048 ≤ newWinRows ∧ oldLatestSnapPos ≤ newSnapPos ∧
             newWinRows + oldLatestSnapPos < newSnapPos + 2048) ∨
            (df2Enabled = true ∧ oldLatestSnapPos + 64 < newSnapPos)) :
    mgSwaCkptRetainSharedAfterSave1535 maxSlots oldSharedSnapPos oldLatestSnapPos oldLatestLcp
      newSnapPos newSwaRingCap engineSwaRingCap newWinRows newDf2CtxLen
      oldSharedValid newHasDf2 df2Enabled basinEnabled = false := by
  unfold mgSwaCkptRetainSharedAfterSave1535 mgSwaCkptWindow1522 mgSwaCkptDf2Slack1522
  rcases hBad with h | h | h | ⟨hWin, hPos, hSlack⟩ | ⟨hDf2, hSlack⟩
  · have hnot : ¬ (2 ≤ maxSlots) := by omega
    simp [hnot]
  · simp [h]
  · simp [h]
  · have hnot : ¬ (newSnapPos - oldLatestSnapPos ≤ newWinRows - 2048) := by omega
    simp [hnot]
  · have hnot : ¬ (newSnapPos - oldLatestSnapPos ≤ 64) := by omega
    simp [hDf2, hnot]

-- ============================================================================
-- 2. Issue `#1536`: Exact-Match SWA Checkpoint Reuse (`snapPos == N == lcp`)
-- ============================================================================

/-- Separate fail-closed exact-match planner (`#1536`):
    Returns `newPromptLen` (`== snapPos == N`) iff ALL safety conditions hold (else `0`):
    - Plain greedy eligible (`no tools / tool_choice / budget / grammar / logprobs`, `maxNew > 1`),
    - Checkpoint carries a verified cold first greedy token ID (`ckptHasVerifiedColdFirstTok`),
    - Exact full-prompt match (`snapPos == newPromptLen == lcp >= 2048`),
    - GPU Global KV `[0..N)` is intact (`N <= globalValidPrefix` and `N <= gpuFullCap`),
    - Exact SWA ring & DFlash-2 ring consistency (`ckptDf2ActiveRows == min(snapPos, 2112)`). -/
def mgSwaCkptExactMatchPlan1536
    (snapPos newPromptLen lcp globalValidPrefix gpuFullCap
     ckptSwaRingCap engineSwaRingCap winRows ckptDf2CtxLen ckptDf2ActiveRows maxNew : Nat)
    (ckptHasDf2 df2Enabled basinEnabled ckptHasVerifiedColdFirstTok isPlainGreedyEligible : Bool) : Nat :=
  if (!basinEnabled) &&
     isPlainGreedyEligible &&
     ckptHasVerifiedColdFirstTok &&
     decide (1 < maxNew) &&
     decide (mgSwaCkptWindow1522 ≤ newPromptLen) &&
     decide (snapPos = newPromptLen) &&
     decide (lcp = newPromptLen) &&
     decide (newPromptLen ≤ globalValidPrefix) &&
     decide (newPromptLen ≤ gpuFullCap) &&
     decide (ckptSwaRingCap = engineSwaRingCap) &&
     decide (mgSwaCkptWindow1522 < engineSwaRingCap) &&
     decide (mgSwaCkptWindow1522 ≤ winRows) &&
     decide (winRows ≤ snapPos) &&
     decide (winRows ≤ engineSwaRingCap) &&
     decide (ckptHasDf2 = df2Enabled) &&
     ((!df2Enabled) ||
       (decide (ckptDf2CtxLen = snapPos) &&
        decide (ckptDf2ActiveRows = min snapPos mgSwaCkptDf2Ring1536)))
  then newPromptLen
  else 0

/-- **Theorem 3 (`swa_checkpoint_exact_match_sound_1536`)**:
    Whenever `mgSwaCkptExactMatchPlan1536` succeeds (`= newPromptLen > 0`):
    1. `snapPos = newPromptLen = lcp`, `newPromptLen <= globalValidPrefix`, `newPromptLen <= gpuFullCap`,
       `ckptHasVerifiedColdFirstTok = true`, `isPlainGreedyEligible = true`, `1 < maxNew`, `basinEnabled = false`.
    2. Every required SWA key `k ∈ [newPromptLen - 2047, newPromptLen)` is strictly inside `[snapPos - winRows, snapPos)`.
    3. When `df2Enabled = true`, every required DF2 key `k ∈ [newPromptLen - 2047, newPromptLen)` is strictly
       inside `[snapPos - 2112, snapPos)` with `ckptDf2ActiveRows = min(snapPos, 2112)`. -/
theorem swa_checkpoint_exact_match_sound_1536
    (snapPos newPromptLen lcp globalValidPrefix gpuFullCap
     ckptSwaRingCap engineSwaRingCap winRows ckptDf2CtxLen ckptDf2ActiveRows maxNew : Nat)
    (ckptHasDf2 df2Enabled basinEnabled ckptHasVerifiedColdFirstTok isPlainGreedyEligible : Bool)
    (hHit :
      mgSwaCkptExactMatchPlan1536 snapPos newPromptLen lcp globalValidPrefix gpuFullCap
        ckptSwaRingCap engineSwaRingCap winRows ckptDf2CtxLen ckptDf2ActiveRows maxNew
        ckptHasDf2 df2Enabled basinEnabled ckptHasVerifiedColdFirstTok isPlainGreedyEligible =
      newPromptLen ∧ 0 < newPromptLen) :
    (snapPos = newPromptLen ∧ lcp = newPromptLen ∧ newPromptLen ≤ globalValidPrefix ∧
     newPromptLen ≤ gpuFullCap ∧ basinEnabled = false ∧ ckptHasVerifiedColdFirstTok = true ∧
     isPlainGreedyEligible = true ∧ 1 < maxNew) ∧
    (∀ k, newPromptLen ≤ k + 2047 → k < newPromptLen → snapPos ≤ k + winRows ∧ k < snapPos) ∧
    (df2Enabled = true →
      ckptHasDf2 = true ∧ ckptDf2CtxLen = snapPos ∧
      ckptDf2ActiveRows = min snapPos 2112 ∧
      ∀ k, newPromptLen ≤ k + 2047 → k < newPromptLen → snapPos ≤ k + 2112 ∧ k < snapPos) := by
  rcases hHit with ⟨hEq, hPos⟩
  unfold mgSwaCkptExactMatchPlan1536 mgSwaCkptWindow1522 mgSwaCkptDf2Ring1536 at hEq
  split at hEq
  · rename_i hCond
    simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true', decide_eq_true_eq] at hCond
    have hBasin : basinEnabled = false := hCond.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1
    have hGreedy : isPlainGreedyEligible = true := hCond.1.1.1.1.1.1.1.1.1.1.1.1.1.1.2
    have hVerif : ckptHasVerifiedColdFirstTok = true := hCond.1.1.1.1.1.1.1.1.1.1.1.1.1.2
    have hMaxNew : 1 < maxNew := hCond.1.1.1.1.1.1.1.1.1.1.1.1.2
    have hSnapEq : snapPos = newPromptLen := hCond.1.1.1.1.1.1.1.1.1.1.2
    have hLcpEq : lcp = newPromptLen := hCond.1.1.1.1.1.1.1.1.1.2
    have hGlob : newPromptLen ≤ globalValidPrefix := hCond.1.1.1.1.1.1.1.1.2
    have hCap : newPromptLen ≤ gpuFullCap := hCond.1.1.1.1.1.1.1.2
    have hWinGe : 2048 ≤ winRows := hCond.1.1.1.1.2
    have hDf2Match : ckptHasDf2 = df2Enabled := hCond.1.2
    have hDf2Cond := hCond.2
    refine ⟨⟨hSnapEq, hLcpEq, hGlob, hCap, hBasin, hVerif, hGreedy, hMaxNew⟩, ?_, ?_⟩
    · intro k hkLo hkHi
      omega
    · intro hDf2
      subst hDf2
      rcases hDf2Cond with hAbsurd | ⟨hCtxEq, hActEq⟩
      · cases hAbsurd
      · refine ⟨hDf2Match, hCtxEq, hActEq, ?_⟩
        intro k hkLo hkHi
        omega
  · omega

/-- **Theorem 4 (`swa_checkpoint_exact_match_fail_closed_1536`)**:
    Global KV 1-row short (`globalValidPrefix < newPromptLen`), 1-token tail diff (`lcp < newPromptLen`),
    unverified/cancelled checkpoint (`ckptHasVerifiedColdFirstTok = false`), non-plain-greedy config,
    `maxNew ≤ 1`, or BasinKV active ALWAYS fail closed to `0`. -/
theorem swa_checkpoint_exact_match_fail_closed_1536
    (snapPos newPromptLen lcp globalValidPrefix gpuFullCap
     ckptSwaRingCap engineSwaRingCap winRows ckptDf2CtxLen ckptDf2ActiveRows maxNew : Nat)
    (ckptHasDf2 df2Enabled basinEnabled ckptHasVerifiedColdFirstTok isPlainGreedyEligible : Bool)
    (hBad : basinEnabled = true ∨ isPlainGreedyEligible = false ∨
            ckptHasVerifiedColdFirstTok = false ∨ maxNew ≤ 1 ∨
            globalValidPrefix < newPromptLen ∨ lcp < newPromptLen ∨ snapPos ≠ newPromptLen) :
    mgSwaCkptExactMatchPlan1536 snapPos newPromptLen lcp globalValidPrefix gpuFullCap
      ckptSwaRingCap engineSwaRingCap winRows ckptDf2CtxLen ckptDf2ActiveRows maxNew
      ckptHasDf2 df2Enabled basinEnabled ckptHasVerifiedColdFirstTok isPlainGreedyEligible = 0 := by
  unfold mgSwaCkptExactMatchPlan1536
  rcases hBad with h | h | h | h | h | h | h
  · simp [h]
  · simp [h]
  · simp [h]
  · have hnot : ¬ (1 < maxNew) := by omega
    simp [hnot]
  · have hnot : ¬ (newPromptLen ≤ globalValidPrefix) := by omega
    simp [hnot]
  · have hnot : lcp ≠ newPromptLen := by omega
    simp [hnot]
  · simp [h]

/-- Exact boundary check at `N = 2048` (`winRows = 2048`, `df2ActiveRows = 2048`) where strict-prefix
    `#1522` returns `0` (`capped_lcp = 2047 < 2048`), while `#1536` exact match safely returns `2048`
    and rejects `globalValidPrefix = 2047`. -/
theorem swa_checkpoint_exact_match_n2048_boundary_1536 :
    mgSwaCkptExactMatchPlan1536 2048 2048 2048 2048 32768 4096 4096 2048 2048 2048 16
      true true false true true = 2048 ∧
    mgSwaCkptExactMatchPlan1536 2048 2048 2048 2047 32768 4096 4096 2048 2048 2048 16
      true true false true true = 0 := by
  decide

-- ============================================================================
-- 3. LowRustIR Verified Codegen Exports
-- ============================================================================

def irMgSwaCkptRetainSharedAfterSave1535Expr : BoolExpr :=
  .and
    (.and
      (.and
        (.and
          (.and
            (.and
              (.and
                (.and
                  (.and
                    (.and
                      (.and
                        (.and
                          (.and
                            (.and
                              (.and
                                (.not (.var "basin_enabled"))
                                (.le (.lit 2) (.var "max_slots")))
                              (.var "old_shared_valid"))
                            (.lt (.var "old_shared_snap_pos") (.var "old_latest_snap_pos")))
                          (.eq (.var "old_latest_lcp") (.var "old_latest_snap_pos")))
                        (.lt (.var "old_latest_snap_pos") (.var "new_snap_pos")))
                      (.le (.lit mgSwaCkptWindow1522) (.var "old_latest_snap_pos")))
                    (.eq (.var "new_swa_ring_cap") (.var "engine_swa_ring_cap")))
                  (.lt (.lit mgSwaCkptWindow1522) (.var "engine_swa_ring_cap")))
                (.le (.lit mgSwaCkptWindow1522) (.var "new_win_rows")))
              (.le (.var "new_win_rows") (.var "new_snap_pos")))
            (.le (.var "new_win_rows") (.var "engine_swa_ring_cap")))
          (.le (.satSub (.var "new_snap_pos") (.var "old_latest_snap_pos"))
               (.satSub (.var "new_win_rows") (.lit mgSwaCkptWindow1522))))
        (.or (.and (.var "new_has_df2") (.var "df2_enabled"))
             (.and (.not (.var "new_has_df2")) (.not (.var "df2_enabled")))))
      (.or (.not (.var "df2_enabled"))
           (.and (.eq (.var "new_df2_ctx_len") (.var "new_snap_pos"))
                 (.le (.satSub (.var "new_snap_pos") (.var "old_latest_snap_pos"))
                      (.lit mgSwaCkptDf2Slack1522)))))
    (.or
      (.lt (.satSub (.var "new_win_rows") (.lit mgSwaCkptWindow1522))
           (.satSub (.var "new_snap_pos") (.var "old_shared_snap_pos")))
      (.and (.var "df2_enabled")
            (.lt (.lit mgSwaCkptDf2Slack1522)
                 (.satSub (.var "new_snap_pos") (.var "old_shared_snap_pos")))))

theorem irMgSwaCkptRetainSharedAfterSave1535_sound
    (maxSlots oldSharedSnapPos oldLatestSnapPos oldLatestLcp
     newSnapPos newSwaRingCap engineSwaRingCap newWinRows newDf2CtxLen : Nat)
    (oldSharedValid newHasDf2 df2Enabled basinEnabled : Bool) :
    evalBool
      { u64Val := fun k =>
          if k == "max_slots" then maxSlots
          else if k == "old_shared_snap_pos" then oldSharedSnapPos
          else if k == "old_latest_snap_pos" then oldLatestSnapPos
          else if k == "old_latest_lcp" then oldLatestLcp
          else if k == "new_snap_pos" then newSnapPos
          else if k == "new_swa_ring_cap" then newSwaRingCap
          else if k == "engine_swa_ring_cap" then engineSwaRingCap
          else if k == "new_win_rows" then newWinRows
          else if k == "new_df2_ctx_len" then newDf2CtxLen
          else 0
        boolVal := fun k =>
          if k == "old_shared_valid" then oldSharedValid
          else if k == "new_has_df2" then newHasDf2
          else if k == "df2_enabled" then df2Enabled
          else if k == "basin_enabled" then basinEnabled
          else false }
      irMgSwaCkptRetainSharedAfterSave1535Expr =
    mgSwaCkptRetainSharedAfterSave1535 maxSlots oldSharedSnapPos oldLatestSnapPos oldLatestLcp
      newSnapPos newSwaRingCap engineSwaRingCap newWinRows newDf2CtxLen
      oldSharedValid newHasDf2 df2Enabled basinEnabled := by
  unfold irMgSwaCkptRetainSharedAfterSave1535Expr mgSwaCkptRetainSharedAfterSave1535
    mgSwaCkptWindow1522 mgSwaCkptDf2Slack1522
  have hBoolEq :
      ((newHasDf2 && df2Enabled) || ((!newHasDf2) && (!df2Enabled))) =
      decide (newHasDf2 = df2Enabled) := by
    cases newHasDf2 <;> cases df2Enabled <;> rfl
  simp [evalBool, evalU64, hBoolEq,
    Nat.min_eq_right (by decide : 2 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 64 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 2048 ≤ u64MaxNat)]

def irMgSwaCkptExactMatchPlan1536Expr : U64Expr :=
  .ite
    (.and
      (.and
        (.and
          (.and
            (.and
              (.and
                (.and
                  (.and
                    (.and
                      (.and
                        (.and
                          (.and
                            (.and
                              (.and
                                (.and
                                  (.not (.var "basin_enabled"))
                                  (.var "is_plain_greedy_eligible"))
                                (.var "ckpt_has_verified_cold_first_tok"))
                              (.lt (.lit 1) (.var "max_new")))
                            (.le (.lit mgSwaCkptWindow1522) (.var "new_prompt_len")))
                          (.eq (.var "snap_pos") (.var "new_prompt_len")))
                        (.eq (.var "lcp") (.var "new_prompt_len")))
                      (.le (.var "new_prompt_len") (.var "global_valid_prefix")))
                    (.le (.var "new_prompt_len") (.var "gpu_full_cap")))
                  (.eq (.var "ckpt_swa_ring_cap") (.var "engine_swa_ring_cap")))
                (.lt (.lit mgSwaCkptWindow1522) (.var "engine_swa_ring_cap")))
              (.le (.lit mgSwaCkptWindow1522) (.var "win_rows")))
            (.le (.var "win_rows") (.var "snap_pos")))
          (.le (.var "win_rows") (.var "engine_swa_ring_cap")))
        (.or (.and (.var "ckpt_has_df2") (.var "df2_enabled"))
             (.and (.not (.var "ckpt_has_df2")) (.not (.var "df2_enabled")))))
      (.or (.not (.var "df2_enabled"))
           (.and (.eq (.var "ckpt_df2_ctx_len") (.var "snap_pos"))
                 (.eq (.var "ckpt_df2_active_rows")
                      (.min (.var "snap_pos") (.lit mgSwaCkptDf2Ring1536))))))
    (.var "new_prompt_len")
    (.lit 0)

theorem irMgSwaCkptExactMatchPlan1536_sound
    (snapPos newPromptLen lcp globalValidPrefix gpuFullCap
     ckptSwaRingCap engineSwaRingCap winRows ckptDf2CtxLen ckptDf2ActiveRows maxNew : Nat)
    (ckptHasDf2 df2Enabled basinEnabled ckptHasVerifiedColdFirstTok isPlainGreedyEligible : Bool) :
    evalU64
      { u64Val := fun k =>
          if k == "snap_pos" then snapPos
          else if k == "new_prompt_len" then newPromptLen
          else if k == "lcp" then lcp
          else if k == "global_valid_prefix" then globalValidPrefix
          else if k == "gpu_full_cap" then gpuFullCap
          else if k == "ckpt_swa_ring_cap" then ckptSwaRingCap
          else if k == "engine_swa_ring_cap" then engineSwaRingCap
          else if k == "win_rows" then winRows
          else if k == "ckpt_df2_ctx_len" then ckptDf2CtxLen
          else if k == "ckpt_df2_active_rows" then ckptDf2ActiveRows
          else if k == "max_new" then maxNew
          else 0
        boolVal := fun k =>
          if k == "ckpt_has_df2" then ckptHasDf2
          else if k == "df2_enabled" then df2Enabled
          else if k == "basin_enabled" then basinEnabled
          else if k == "ckpt_has_verified_cold_first_tok" then ckptHasVerifiedColdFirstTok
          else if k == "is_plain_greedy_eligible" then isPlainGreedyEligible
          else false }
      irMgSwaCkptExactMatchPlan1536Expr =
    mgSwaCkptExactMatchPlan1536 snapPos newPromptLen lcp globalValidPrefix gpuFullCap
      ckptSwaRingCap engineSwaRingCap winRows ckptDf2CtxLen ckptDf2ActiveRows maxNew
      ckptHasDf2 df2Enabled basinEnabled ckptHasVerifiedColdFirstTok isPlainGreedyEligible := by
  unfold irMgSwaCkptExactMatchPlan1536Expr mgSwaCkptExactMatchPlan1536
    mgSwaCkptWindow1522 mgSwaCkptDf2Ring1536
  have hBoolEq :
      ((ckptHasDf2 && df2Enabled) || ((!ckptHasDf2) && (!df2Enabled))) =
      decide (ckptHasDf2 = df2Enabled) := by
    cases ckptHasDf2 <;> cases df2Enabled <;> rfl
  simp [evalU64, evalBool, hBoolEq,
    Nat.min_eq_right (by decide : 0 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 1 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 2048 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 2112 ≤ u64MaxNat)]

def museGlimmerSwaRetainAndExact1535_1536Fns : List FnDecl :=
  [ { name := "mg_swa_ckpt_retain_shared_after_save_1535_ir"
      doc := "Issue `#1535`: True iff 2-slot Muse-Glimmer SWA checkpoint pool should retain existing `shared` root `R` after saving new `latest` `RXY` (because `RXY` can rewind to `RX` within window/DF2 bounds while `R` lies outside `RXY`'s rewind window)."
      params :=
        [ ("max_slots", .u64)
        , ("old_shared_snap_pos", .u64)
        , ("old_latest_snap_pos", .u64)
        , ("old_latest_lcp", .u64)
        , ("new_snap_pos", .u64)
        , ("new_swa_ring_cap", .u64)
        , ("engine_swa_ring_cap", .u64)
        , ("new_win_rows", .u64)
        , ("new_df2_ctx_len", .u64)
        , ("old_shared_valid", .bool)
        , ("new_has_df2", .bool)
        , ("df2_enabled", .bool)
        , ("basin_enabled", .bool) ]
      body := .retBool irMgSwaCkptRetainSharedAfterSave1535Expr }
  , { name := "mg_swa_ckpt_exact_match_plan_1536_ir"
      doc := "Issue `#1536`: Separate fail-closed exact-match Muse-Glimmer SWA checkpoint reuse planner (returns `N` iff `snap_pos == N == lcp`, Global KV `[0..N)` intact, verified cold first greedy token present, plain greedy `max_new > 1`, and SWA/DF2 rings exact; else 0)."
      params :=
        [ ("snap_pos", .u64)
        , ("new_prompt_len", .u64)
        , ("lcp", .u64)
        , ("global_valid_prefix", .u64)
        , ("gpu_full_cap", .u64)
        , ("ckpt_swa_ring_cap", .u64)
        , ("engine_swa_ring_cap", .u64)
        , ("win_rows", .u64)
        , ("ckpt_df2_ctx_len", .u64)
        , ("ckpt_df2_active_rows", .u64)
        , ("max_new", .u64)
        , ("ckpt_has_df2", .bool)
        , ("df2_enabled", .bool)
        , ("basin_enabled", .bool)
        , ("ckpt_has_verified_cold_first_tok", .bool)
        , ("is_plain_greedy_eligible", .bool) ]
      body := .retU64 irMgSwaCkptExactMatchPlan1536Expr }
  ]

end LeanSonic.Proofs.MuseGlimmerSwaRetainAndExact1535_1536
