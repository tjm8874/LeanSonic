/-
  Issue `#1522`: Muse-Glimmer-1.5 Opt-In 2-Slot Host-RAM SWA-Only Ring Checkpoints
  for Long-Decode Branching / Retry Reuse (clean-room inspiration: `Niko1221/Strata#11759`, MIT).
  =============================================================================================
  1. Constant Host-RAM footprint (`82.88 MiB` for 39 SWA layers x 2,176 rows, `0 B` Global KV
     copied, `+0 B` GPU VRAM) independent of context length (`16K..262K`).
  2. Proves `swa_checkpoint_restores_exact_window`: whenever `2048 ≤ lcp ≤ snapPos`,
     `snapPos - lcp ≤ winRows - 2048`, `lcp ≤ globalValidPrefix`, and `lcp ≤ gpuFullCap`,
     restoring the saved SWA ring window `[snapPos - winRows, snapPos)` to exact physical slots
     `p % swaRingCap` covers every required past key `k ∈ [lcp - 2047, lcp)` AND is strictly
     disjoint modulo `swaRingCap` from the first resumed prefill chunk `[lcp, lcp + chunkCap)`.
  3. Proves `swa_checkpoint_df2_ring_exact_window`: when DFlash-2 is enabled (`df2Ring = 2112`),
     requiring `snapPos - lcp ≤ 64` guarantees every `k ∈ [lcp - 2047, lcp)` is preserved inside
     the restored 5-layer DFlash-2 ring (`[snapPos - 2112, snapPos)`).
  4. Exports `mg_swa_ckpt_match_plan_ir` to `generated_low_ir.rs` so `serve_muse_glimmer.rs`
     and `muse_glimmer_gpu/mod.rs` share one fail-closed SSOT matcher.
-/
import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR
import LeanSonic.Proofs.MuseGlimmer

namespace LeanSonic.Proofs.MuseGlimmerSwaCheckpoints

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.LowRustIR
open LeanSonic.Proofs.MuseGlimmer

-- ============================================================================
-- 1. SSOT Constants (`+0 B` GPU VRAM, `82.88 MiB` SWA-only raw Host RAM)
-- ============================================================================

def mgSwaCkptMaxSlots1522 : Nat := 2
def mgSwaCkptWindow1522 : Nat := 2048
def mgSwaCkptMaxSlack1522 : Nat := 128
def mgSwaCkptDf2Slack1522 : Nat := 64       -- DF2_SWA_RING (2112) - 2048
def mgSwaCkptWinRowsDefault1522 : Nat := mgSwaCkptWindow1522 + mgSwaCkptMaxSlack1522 -- 2176
def mgSwaCkptSwaLayers1522 : Nat := 39
def mgSwaCkptKvDim1522 : Nat := 256
def mgSwaCkptRawBytesDefault1522 : Nat :=
  mgSwaCkptSwaLayers1522 * 2 * mgSwaCkptWinRowsDefault1522 * mgSwaCkptKvDim1522 * 2 -- 86,900,736 B

theorem mg_swa_ckpt_footprint_constants_1522 :
    mgSwaCkptWinRowsDefault1522 = 2176 ∧
    mgSwaCkptRawBytesDefault1522 = 86900736 ∧
    mgSwaCkptDf2Slack1522 + mgSwaCkptWindow1522 = 2112 := by
  decide

-- ============================================================================
-- 2. Pure Fail-Closed SWA-Only Checkpoint Match Planner
-- ============================================================================

/-- Pure fail-closed SWA-only checkpoint match planner (`#1522`):
    Returns `lcp` iff ALL safety invariants hold (otherwise `0`, forcing safe cold prefill):
    1. BasinKV is OFF (`!basinEnabled`),
    2. `lcp >= 2048`, `lcp <= snapPos`, `lcp < newPromptLen`,
    3. GPU Global KV `[0..lcp)` is intact (`lcp <= globalValidPrefix` and `lcp <= gpuFullCap`),
    4. SWA ring capacity matches (`ckptSwaRingCap == engineSwaRingCap` and `2048 < engineSwaRingCap`),
    5. Saved SWA window covers `[lcp - 2047, lcp)` (`2048 <= winRows ≤ snapPos` and
       `snapPos - lcp ≤ winRows - 2048`),
    6. DFlash-2 consistency: `ckptHasDf2 == df2Enabled`, and when `df2Enabled` is true,
       `ckptDf2CtxLen == snapPos` and `snapPos - lcp ≤ 64` (preserving the full 2048-token
       DFlash-2 ring window inside `DF2_SWA_RING = 2112`). -/
def mgSwaCkptMatchPlan1522
    (snapPos newPromptLen lcp globalValidPrefix gpuFullCap
     ckptSwaRingCap engineSwaRingCap winRows ckptDf2CtxLen : Nat)
    (ckptHasDf2 df2Enabled basinEnabled : Bool) : Nat :=
  if (!basinEnabled) &&
     decide (mgSwaCkptWindow1522 ≤ lcp) &&
     decide (lcp ≤ snapPos) &&
     decide (lcp < newPromptLen) &&
     decide (lcp ≤ globalValidPrefix) &&
     decide (lcp ≤ gpuFullCap) &&
     decide (ckptSwaRingCap = engineSwaRingCap) &&
     decide (mgSwaCkptWindow1522 < engineSwaRingCap) &&
     decide (mgSwaCkptWindow1522 ≤ winRows) &&
     decide (winRows ≤ snapPos) &&
     decide (winRows ≤ engineSwaRingCap) &&
     decide (snapPos - lcp ≤ winRows - mgSwaCkptWindow1522) &&
     decide (ckptHasDf2 = df2Enabled) &&
     ((!df2Enabled) ||
       (decide (ckptDf2CtxLen = snapPos) &&
        decide (snapPos - lcp ≤ mgSwaCkptDf2Slack1522)))
  then lcp
  else 0

-- ============================================================================
-- 3. Constructive Ring Coverage, Non-Aliasing & Fail-Closed Safety Theorems
-- ============================================================================

private theorem nat_mod_ne_of_lt_diff (k w R : Nat) (hR : 0 < R) (hLo : k < w) (hHi : w < k + R) :
    k % R ≠ w % R := by
  have hDiffLt : w - k < R := by omega
  intro hModEq
  have hMod : (k + (w - k)) % R = (k % R + (w - k)) % R := by
    rw [Nat.add_mod, Nat.mod_eq_of_lt hDiffLt]
  have hSum : k + (w - k) = w := by omega
  rw [hSum, hModEq] at hMod
  have hLt : w % R < R := Nat.mod_lt w hR
  by_cases hWrap : w % R + (w - k) < R
  · rw [Nat.mod_eq_of_lt hWrap] at hMod
    omega
  · have hSmall : w % R + (w - k) - R < R := by omega
    have hSplit : w % R + (w - k) = (w % R + (w - k) - R) + R := by omega
    have h1 := Nat.add_mod_right (w % R + (w - k) - R) R
    rw [← hSplit, Nat.mod_eq_of_lt hSmall] at h1
    omega

/-- **Theorem 1 (`swa_checkpoint_restores_exact_window`, Issue #1522)**:
    Whenever `mgSwaCkptMatchPlan1522` returns a non-zero reuse length `lcp`:
    1. Every required SWA key position `k` within the 2048-token sliding window
       (`lcp ≤ k + 2047 ∧ k < lcp`) lies strictly inside the saved SWA checkpoint window
       (`snapPos ≤ k + winRows ∧ k < snapPos`), so restoring those `winRows` rows to physical
       slots `p % engineSwaRingCap` restores every SWA key/value bit-for-bit.
    2. For any write `w` in the first resumed prefill chunk (`lcp ≤ w ∧ w + 2048 < lcp + engineSwaRingCap`),
       `k % engineSwaRingCap ≠ w % engineSwaRingCap` (zero modular aliasing).
    3. Global KV `[0..lcp)` is strictly intact (`lcp ≤ globalValidPrefix ∧ lcp ≤ gpuFullCap`). -/
theorem swa_checkpoint_restores_exact_window
    (snapPos newPromptLen lcp globalValidPrefix gpuFullCap
     ckptSwaRingCap engineSwaRingCap winRows ckptDf2CtxLen : Nat)
    (ckptHasDf2 df2Enabled basinEnabled : Bool)
    (hRingPos : 0 < engineSwaRingCap)
    (hHit :
      mgSwaCkptMatchPlan1522 snapPos newPromptLen lcp globalValidPrefix gpuFullCap
        ckptSwaRingCap engineSwaRingCap winRows ckptDf2CtxLen
        ckptHasDf2 df2Enabled basinEnabled = lcp ∧ 0 < lcp) :
    (lcp ≤ globalValidPrefix ∧ lcp ≤ gpuFullCap ∧ basinEnabled = false) ∧
    (∀ k, lcp ≤ k + 2047 → k < lcp → snapPos ≤ k + winRows ∧ k < snapPos) ∧
    (∀ k w, lcp ≤ k + 2047 → k < lcp →
      lcp ≤ w → w + 2048 < lcp + engineSwaRingCap →
      k % engineSwaRingCap ≠ w % engineSwaRingCap) := by
  rcases hHit with ⟨hEq, hPos⟩
  unfold mgSwaCkptMatchPlan1522 mgSwaCkptWindow1522 mgSwaCkptDf2Slack1522 at hEq
  split at hEq
  · rename_i hCond
    simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true', decide_eq_true_eq] at hCond
    have hBasin : basinEnabled = false := hCond.1.1.1.1.1.1.1.1.1.1.1.1.1
    have hLcpGe : 2048 ≤ lcp := hCond.1.1.1.1.1.1.1.1.1.1.1.1.2
    have hLcpLeSnap : lcp ≤ snapPos := hCond.1.1.1.1.1.1.1.1.1.1.1.2
    have hGlob : lcp ≤ globalValidPrefix := hCond.1.1.1.1.1.1.1.1.1.2
    have hCap : lcp ≤ gpuFullCap := hCond.1.1.1.1.1.1.1.1.2
    have hRingGt : 2048 < engineSwaRingCap := hCond.1.1.1.1.1.1.2
    have hWinGe : 2048 ≤ winRows := hCond.1.1.1.1.1.2
    have hWinLeSnap : winRows ≤ snapPos := hCond.1.1.1.1.2
    have hSlack : snapPos - lcp ≤ winRows - 2048 := hCond.1.1.2
    refine ⟨⟨hGlob, hCap, hBasin⟩, ?_, ?_⟩
    · intro k hkLo hkHi
      omega
    · intro k w hkLo hkHi hwLo hwHi
      exact nat_mod_ne_of_lt_diff k w engineSwaRingCap hRingPos (by omega) (by omega)
  · omega

/-- **Theorem 2 (`swa_checkpoint_df2_ring_exact_window`, Issue #1522)**:
    When DFlash-2 is enabled (`df2Enabled = true`) and `mgSwaCkptMatchPlan1522` returns `lcp > 0`,
    every required DFlash-2 SWA key `k` (`lcp ≤ k + 2047 ∧ k < lcp`) lies strictly inside the saved
    5-layer DFlash-2 ring window (`snapPos ≤ k + 2112 ∧ k < snapPos`, `0` overwritten DF2 rows). -/
theorem swa_checkpoint_df2_ring_exact_window
    (snapPos newPromptLen lcp globalValidPrefix gpuFullCap
     ckptSwaRingCap engineSwaRingCap winRows ckptDf2CtxLen : Nat)
    (ckptHasDf2 basinEnabled : Bool)
    (hHit :
      mgSwaCkptMatchPlan1522 snapPos newPromptLen lcp globalValidPrefix gpuFullCap
        ckptSwaRingCap engineSwaRingCap winRows ckptDf2CtxLen
        ckptHasDf2 true basinEnabled = lcp ∧ 0 < lcp) :
    ckptHasDf2 = true ∧ ckptDf2CtxLen = snapPos ∧
    (∀ k, lcp ≤ k + 2047 → k < lcp → snapPos ≤ k + 2112 ∧ k < snapPos) := by
  rcases hHit with ⟨hEq, hPos⟩
  unfold mgSwaCkptMatchPlan1522 mgSwaCkptWindow1522 mgSwaCkptDf2Slack1522 at hEq
  split at hEq
  · rename_i hCond
    simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true', decide_eq_true_eq] at hCond
    have hLcpGe : 2048 ≤ lcp := hCond.1.1.1.1.1.1.1.1.1.1.1.1.2
    have hLcpLeSnap : lcp ≤ snapPos := hCond.1.1.1.1.1.1.1.1.1.1.1.2
    have hHasDf2 : ckptHasDf2 = true := hCond.1.2
    have hDf2Branch := hCond.2
    rcases hDf2Branch with hAbsurd | ⟨hCtxEq, hDf2Slack⟩
    · cases hAbsurd
    · refine ⟨hHasDf2, hCtxEq, ?_⟩
      intro k hkLo hkHi
      omega
  · omega

/-- **Theorem 3 (`swa_checkpoint_fail_closed_guards_1522`)**:
    BasinKV enabled, Global KV prefix exceeded (`globalValidPrefix < lcp`), GPU capacity exceeded
    (`gpuFullCap < lcp`), or SWA ring capacity mismatch ALWAYS fail closed to `0`. -/
theorem swa_checkpoint_fail_closed_guards_1522
    (snapPos newPromptLen lcp globalValidPrefix gpuFullCap
     ckptSwaRingCap engineSwaRingCap winRows ckptDf2CtxLen : Nat)
    (ckptHasDf2 df2Enabled basinEnabled : Bool)
    (hBad : basinEnabled = true ∨ globalValidPrefix < lcp ∨ gpuFullCap < lcp ∨
            ckptSwaRingCap ≠ engineSwaRingCap) :
    mgSwaCkptMatchPlan1522 snapPos newPromptLen lcp globalValidPrefix gpuFullCap
      ckptSwaRingCap engineSwaRingCap winRows ckptDf2CtxLen
      ckptHasDf2 df2Enabled basinEnabled = 0 := by
  unfold mgSwaCkptMatchPlan1522
  rcases hBad with h | h | h | h
  · simp [h]
  · have hnot : ¬ (lcp ≤ globalValidPrefix) := by omega
    simp [hnot]
  · have hnot : ¬ (lcp ≤ gpuFullCap) := by omega
    simp [hnot]
  · simp [h]

-- ============================================================================
-- 4. LowRustIR Verified Codegen Export (`mg_swa_ckpt_match_plan_ir`)
-- ============================================================================

def irMgSwaCkptMatchPlan1522Expr : U64Expr :=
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
                              (.not (.var "basin_enabled"))
                              (.le (.lit mgSwaCkptWindow1522) (.var "lcp")))
                            (.le (.var "lcp") (.var "snap_pos")))
                          (.lt (.var "lcp") (.var "new_prompt_len")))
                        (.le (.var "lcp") (.var "global_valid_prefix")))
                      (.le (.var "lcp") (.var "gpu_full_cap")))
                    (.eq (.var "ckpt_swa_ring_cap") (.var "engine_swa_ring_cap")))
                  (.lt (.lit mgSwaCkptWindow1522) (.var "engine_swa_ring_cap")))
                (.le (.lit mgSwaCkptWindow1522) (.var "win_rows")))
              (.le (.var "win_rows") (.var "snap_pos")))
            (.le (.var "win_rows") (.var "engine_swa_ring_cap")))
          (.le (.satSub (.var "snap_pos") (.var "lcp"))
               (.satSub (.var "win_rows") (.lit mgSwaCkptWindow1522))))
        (.or (.and (.var "ckpt_has_df2") (.var "df2_enabled"))
             (.and (.not (.var "ckpt_has_df2")) (.not (.var "df2_enabled")))))
      (.or (.not (.var "df2_enabled"))
           (.and (.eq (.var "ckpt_df2_ctx_len") (.var "snap_pos"))
                 (.le (.satSub (.var "snap_pos") (.var "lcp"))
                      (.lit mgSwaCkptDf2Slack1522)))))
    (.var "lcp")
    (.lit 0)

theorem irMgSwaCkptMatchPlan1522_sound
    (snapPos newPromptLen lcp globalValidPrefix gpuFullCap
     ckptSwaRingCap engineSwaRingCap winRows ckptDf2CtxLen : Nat)
    (ckptHasDf2 df2Enabled basinEnabled : Bool) :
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
          else 0
        boolVal := fun k =>
          if k == "ckpt_has_df2" then ckptHasDf2
          else if k == "df2_enabled" then df2Enabled
          else if k == "basin_enabled" then basinEnabled
          else false }
      irMgSwaCkptMatchPlan1522Expr =
    mgSwaCkptMatchPlan1522 snapPos newPromptLen lcp globalValidPrefix gpuFullCap
      ckptSwaRingCap engineSwaRingCap winRows ckptDf2CtxLen
      ckptHasDf2 df2Enabled basinEnabled := by
  unfold irMgSwaCkptMatchPlan1522Expr mgSwaCkptMatchPlan1522
    mgSwaCkptWindow1522 mgSwaCkptDf2Slack1522
  have hBoolEq :
      ((ckptHasDf2 && df2Enabled) || ((!ckptHasDf2) && (!df2Enabled))) =
      decide (ckptHasDf2 = df2Enabled) := by
    cases ckptHasDf2 <;> cases df2Enabled <;> rfl
  simp [evalU64, evalBool, hBoolEq,
    Nat.min_eq_right (by decide : 0 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 64 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 2048 ≤ u64MaxNat)]

def museGlimmerSwaCheckpointsFns : List FnDecl :=
  [ { name := "mg_swa_ckpt_match_plan_ir"
      doc := "Issue `#1522`: Fail-closed Muse-Glimmer SWA-only ring checkpoint match planner (returns reusable `lcp` iff Global KV `[0..lcp)` is intact, SWA ring window covers `[lcp-2047, lcp)`, and DF2 slack <= 64; else 0)."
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
        , ("ckpt_has_df2", .bool)
        , ("df2_enabled", .bool)
        , ("basin_enabled", .bool) ]
      body := .retU64 irMgSwaCkptMatchPlan1522Expr } ]

end LeanSonic.Proofs.MuseGlimmerSwaCheckpoints
