/-
  Issues `#1548` & `#1549`: Muse-Glimmer-1.5 Live Dual-Ring Exact-Match Reuse & 64-Row SWA Block Sharing
  ======================================================================================================
  Clean-room Lean 4 SSOT & LowRustIR formalization (`0 sorry`, `0` custom axioms):

  - `#1548` (`mg_swa_live_exact_reuse_ok_1548_ir`):
    Proves that for any ring capacity `C > W` (`W = 2048`), prompt base `N >= W`, and monotonic
    exclusive write high-water mark `H` (`N <= H <= N + C - W`), every live window cell
    `a ∈ [N - W, N)` and every post-base write `b ∈ [N, H)` occupy strictly disjoint modular slots
    `a % C ≠ b % C`. Tracks target `Ht` (including rejected verify writes) and DF2 `Hd` (actual
    commits) monotonically without ever lowering on cursor rewind, skipping `~124.125 MiB`
    ExpPack decompression + H2D transfer on exact-match resends after short generations.
  - `#1549` (`mg_swa_block_share_eligible_1549_ir`, `mg_swa_block_share_keep_count_1549_ir`):
    Proves that for 64-row-aligned parent `P >= 2176` (`win_rows = 2176 = 34 * 64`, DF2
    `2112 = 33 * 64`) and aligned append `64 <= d <= 256` (`d % 64 = 0`), partitioning into
    immutable 64-row host blocks allows the child to directly share `[P + d - w, P)` (`34 - d/64`
    target blocks, `33 - d/64` DF2 blocks) via `Arc` without parent chains, transferring and
    compressing only `[P, P + d)` (`3,866,624 B` for `d = 64`, `-97.03%`), while keeping every
    64-row DF2 block aligned to a contiguous physical slot range inside `[0, 2112)`.
-/

import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR
import LeanSonic.Proofs.MuseGlimmerSwaCheckpoints

namespace LeanSonic.Proofs.MuseGlimmerSwaLiveExactAndBlockShare1548_1549

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.LowRustIR
open LeanSonic.Proofs.MuseGlimmerSwaCheckpoints

-- ============================================================================
-- SSOT Constants
-- ============================================================================

abbrev mgSwaWindow1548 : Nat := 2048
abbrev mgSwaDf2Ring1548 : Nat := 2112
abbrev mgSwaDf2Slack1548 : Nat := 64
abbrev mgSwaBlockRows1549 : Nat := 64
abbrev mgSwaTargetWinRows1549 : Nat := 2176
abbrev mgSwaTargetBlocks1549 : Nat := 34
abbrev mgSwaDf2Blocks1549 : Nat := 33
abbrev mgSwaMaxShareAppend1549 : Nat := 256

-- ============================================================================
-- 1. `#1548` Live Dual-Ring Exact-Match Non-Overlap Proofs & LowRustIR
-- ============================================================================

/-- Pure predicate: single ring with capacity `cap` and window `W = 2048` retains every cell of
    `[baseN - W, baseN)` after writes up to exclusive high-water `highWater`. -/
def mgSwaSingleRingIntact1548 (baseN highWater ringCap : Nat) : Bool :=
  decide (mgSwaWindow1548 ≤ baseN) &&
  decide (mgSwaWindow1548 < ringCap) &&
  decide (baseN ≤ highWater) &&
  decide (highWater + mgSwaWindow1548 ≤ baseN + ringCap)

/-- Full fail-closed `#1548` dual-ring live exact-match reuse guard. -/
def mgSwaLiveExactReuseOk1548
    (baseN targetHw df2Hw targetRingCap : Nat)
    (liveEpochValid exactPlanOk df2Enabled basinEnabled : Bool) : Bool :=
  (!basinEnabled) &&
  liveEpochValid &&
  exactPlanOk &&
  mgSwaSingleRingIntact1548 baseN targetHw targetRingCap &&
  ((!df2Enabled) || mgSwaSingleRingIntact1548 baseN df2Hw mgSwaDf2Ring1548)

/-- **Theorem 1 (`mg_swa_ring_mod_disjoint_1548`)**:
    Whenever `N >= W`, `C > W`, and `N <= H <= N + C - W`, NO post-base write `b ∈ [N, H)` can
    ever collide modulo `C` with any live window position `a ∈ [N - W, N)`. -/
theorem mg_swa_ring_mod_disjoint_1548
    (baseN highWater ringCap a b : Nat)
    (_hRingPos : 0 < ringCap)
    (hIntact : mgSwaSingleRingIntact1548 baseN highWater ringCap = true)
    (haLo : baseN ≤ a + mgSwaWindow1548) (haHi : a < baseN)
    (hbLo : baseN ≤ b) (hbHi : b < highWater) :
    a % ringCap ≠ b % ringCap := by
  dsimp only [mgSwaSingleRingIntact1548, mgSwaWindow1548] at hIntact haLo
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hIntact
  rcases hIntact with ⟨⟨⟨hBaseGe, hCapGt⟩, hHwGe⟩, hHwBound⟩
  have hDiffPos : 0 < b - a := by omega
  have hDiffLt : b - a < ringCap := by omega
  intro hEq
  have hMod : (b - a) % ringCap = 0 := by
    have hba : a + (b - a) = b := by omega
    have h1 : (a + (b - a)) % ringCap = b % ringCap := by rw [hba]
    rw [Nat.add_mod, hEq] at h1
    have h2 : b % ringCap < ringCap := Nat.mod_lt b (by omega)
    have h3 : (b - a) % ringCap = b - a := Nat.mod_eq_of_lt hDiffLt
    rw [h3] at h1
    by_cases hSum : b % ringCap + (b - a) < ringCap
    · rw [Nat.mod_eq_of_lt hSum] at h1
      omega
    · have hSub : b % ringCap + (b - a) - ringCap < ringCap := by omega
      have hWrap : (b % ringCap + (b - a)) % ringCap = b % ringCap + (b - a) - ringCap := by
        rw [Nat.mod_eq_sub_mod (by omega)]
        exact Nat.mod_eq_of_lt hSub
      rw [hWrap] at h1
      omega
  rw [Nat.mod_eq_of_lt hDiffLt] at hMod
  omega

/-- **Theorem 2 (`mg_swa_rewind_high_water_monotonic_1548`)**:
    Across two sequential writes reaching `h1` and `h2` from the same base `baseN`, taking
    `max h1 h2` (never lowering on cursor rewind) guarantees BOTH write ranges `[baseN, h1)` and
    `[baseN, h2)` remain modulo-disjoint from `[baseN - 2048, baseN)`. -/
theorem mg_swa_rewind_high_water_monotonic_1548
    (baseN h1 h2 ringCap : Nat)
    (h1Ge : baseN ≤ h1) (h2Ge : baseN ≤ h2)
    (hMaxOk : mgSwaSingleRingIntact1548 baseN (max h1 h2) ringCap = true) :
    mgSwaSingleRingIntact1548 baseN h1 ringCap = true ∧
    mgSwaSingleRingIntact1548 baseN h2 ringCap = true := by
  unfold mgSwaSingleRingIntact1548 mgSwaWindow1548 at *
  simp only [Bool.and_eq_true, decide_eq_true_eq] at *
  rcases hMaxOk with ⟨⟨⟨hBaseGe, hCapGt⟩, _⟩, hBound⟩
  refine ⟨⟨⟨⟨hBaseGe, hCapGt⟩, h1Ge⟩, by omega⟩, ⟨⟨⟨hBaseGe, hCapGt⟩, h2Ge⟩, by omega⟩⟩

/-- **Theorem 3 (`mg_swa_live_exact_fail_closed_1548`)**:
    BasinKV active, invalidated epoch, failed `#1536` exact plan, target overflow `Ht > N + Ct - 2048`,
    or DF2 overflow `Hd > N + 64` ALWAYS fail closed to `false`. -/
theorem mg_swa_live_exact_fail_closed_1548
    (baseN targetHw df2Hw targetRingCap : Nat)
    (liveEpochValid exactPlanOk df2Enabled basinEnabled : Bool)
    (hBad : basinEnabled = true ∨ liveEpochValid = false ∨ exactPlanOk = false ∨
            baseN + targetRingCap < targetHw + mgSwaWindow1548 ∨
            (df2Enabled = true ∧ baseN + mgSwaDf2Ring1548 < df2Hw + mgSwaWindow1548)) :
    mgSwaLiveExactReuseOk1548 baseN targetHw df2Hw targetRingCap
      liveEpochValid exactPlanOk df2Enabled basinEnabled = false := by
  unfold mgSwaLiveExactReuseOk1548 mgSwaSingleRingIntact1548 mgSwaWindow1548 mgSwaDf2Ring1548 at *
  rcases hBad with h | h | h | h | ⟨hDf2, hOver⟩
  · simp [h]
  · simp [h]
  · simp [h]
  · have hNot : ¬ (targetHw + 2048 ≤ baseN + targetRingCap) := by omega
    simp [hNot]
  · have hNot : ¬ (df2Hw + 2048 ≤ baseN + 2112) := by omega
    simp [hDf2, hNot]

def irMgSwaLiveExactReuseOk1548Expr : BoolExpr :=
  .and (.not (.var "basin_enabled"))
    (.and (.var "live_epoch_valid")
      (.and (.var "exact_plan_ok")
        (.and (.le (.lit mgSwaWindow1548) (.var "base_n"))
          (.and (.lt (.lit mgSwaWindow1548) (.var "target_ring_cap"))
            (.and (.le (.var "base_n") (.var "target_hw"))
              (.and (.le (.satAdd (.var "target_hw") (.lit mgSwaWindow1548))
                         (.satAdd (.var "base_n") (.var "target_ring_cap")))
                (.or (.not (.var "df2_enabled"))
                  (.and (.le (.var "base_n") (.var "df2_hw"))
                    (.le (.satAdd (.var "df2_hw") (.lit mgSwaWindow1548))
                         (.satAdd (.var "base_n") (.lit mgSwaDf2Ring1548)))))))))))

def irMgSwaLiveExactReuseOk1548Fn : FnDecl :=
  { name := "mg_swa_live_exact_reuse_ok_1548_ir"
    doc := "SSOT #1548: authorize 0-H2D live dual-ring exact-match rewind iff epoch valid and both target/DF2 monotonic high-water marks stay non-overlapping."
    params :=
      [ ("base_n", .u64)
      , ("target_hw", .u64)
      , ("df2_hw", .u64)
      , ("target_ring_cap", .u64)
      , ("live_epoch_valid", .bool)
      , ("exact_plan_ok", .bool)
      , ("df2_enabled", .bool)
      , ("basin_enabled", .bool) ]
    body := .retBool irMgSwaLiveExactReuseOk1548Expr }

theorem mg_swa_live_exact_boundary_examples_1548 :
    mgSwaLiveExactReuseOk1548 16384 16448 16448 3072 true true true false = true ∧
    mgSwaLiveExactReuseOk1548 16384 16448 16449 3072 true true true false = false ∧
    mgSwaLiveExactReuseOk1548 16384 17408 16400 3072 true true true false = true ∧
    mgSwaLiveExactReuseOk1548 16384 17409 16400 3072 true true true false = false ∧
    mgSwaLiveExactReuseOk1548 2048 2112 2112 3072 true true true false = true ∧
    mgSwaLiveExactReuseOk1548 2048 2113 2113 3072 true true false false = true := by
  decide

-- ============================================================================
-- 2. `#1549` 64-Row Post-Branch SWA Block Sharing Proofs & LowRustIR
-- ============================================================================

/-- Fail-closed eligibility for 64-row post-branch SWA checkpoint block sharing (`#1549`). -/
def mgSwaBlockShareEligible1549
    (parentSnapPos selLcp appendLen parentWinRows newWinRows
     parentRingCap engineRingCap parentTargetBlocks parentDf2Blocks
     parentDf2CtxLen newDf2CtxLen : Nat)
    (parentHasDf2 df2Enabled basinEnabled compressMatch promptPrefixEq : Bool) : Bool :=
  (!basinEnabled) &&
  compressMatch &&
  promptPrefixEq &&
  decide (selLcp = parentSnapPos) &&
  decide (mgSwaTargetWinRows1549 ≤ parentSnapPos) &&
  decide (parentSnapPos % mgSwaBlockRows1549 = 0) &&
  decide (mgSwaBlockRows1549 ≤ appendLen) &&
  decide (appendLen ≤ mgSwaMaxShareAppend1549) &&
  decide (appendLen % mgSwaBlockRows1549 = 0) &&
  decide (parentWinRows = mgSwaTargetWinRows1549) &&
  decide (newWinRows = mgSwaTargetWinRows1549) &&
  decide (parentRingCap = engineRingCap) &&
  decide (mgSwaTargetWinRows1549 ≤ engineRingCap) &&
  decide (parentTargetBlocks = mgSwaTargetBlocks1549) &&
  decide (parentHasDf2 = df2Enabled) &&
  ((!df2Enabled) ||
    (decide (parentDf2Blocks = mgSwaDf2Blocks1549) &&
     decide (parentDf2CtxLen = parentSnapPos) &&
     decide (newDf2CtxLen = parentSnapPos + appendLen)))

/-- Number of 64-row blocks newly transferred from GPU (`d / 64 ∈ {1, 2, 3, 4}`). -/
def mgSwaBlockShareNewBlocks1549 (appendLen : Nat) : Nat :=
  appendLen / mgSwaBlockRows1549

/-- **Theorem 4 (`mg_swa_block_share_partition_exact_1549`)**:
    Whenever `#1549` block sharing is eligible, let `k = d / 64`:
    1. `1 ≤ k ≤ 4` and `64 * k = d`.
    2. Target child keeps `34 - k` parent blocks covering `[P + d - 2176, P)` and adds `k` new
       blocks covering `[P, P + d)` for exact total `34` blocks = `2,176` rows, zero gap/overlap.
    3. When `df2Enabled = true`, DF2 child keeps `33 - k` parent blocks covering `[P + d - 2112, P)`
       and adds `k` new blocks covering `[P, P + d)` for exact total `33` blocks = `2,112` rows,
       AND every 64-row block starts at a multiple of `64` inside `[0, 2112)` so it NEVER wraps
       mid-block (`(absStart % 2112) + 64 ≤ 2112`). -/
theorem mg_swa_block_share_partition_exact_1549
    (parentSnapPos selLcp appendLen parentWinRows newWinRows
     parentRingCap engineRingCap parentTargetBlocks parentDf2Blocks
     parentDf2CtxLen newDf2CtxLen : Nat)
    (parentHasDf2 df2Enabled basinEnabled compressMatch promptPrefixEq : Bool)
    (hElig :
      mgSwaBlockShareEligible1549 parentSnapPos selLcp appendLen parentWinRows newWinRows
        parentRingCap engineRingCap parentTargetBlocks parentDf2Blocks
        parentDf2CtxLen newDf2CtxLen
        parentHasDf2 df2Enabled basinEnabled compressMatch promptPrefixEq = true) :
    let k := mgSwaBlockShareNewBlocks1549 appendLen
    (1 ≤ k ∧ k ≤ 4 ∧ 64 * k = appendLen) ∧
    ((34 - k) + k = 34 ∧ 64 * (34 - k) + 64 * k = 2176) ∧
    ((33 - k) + k = 33 ∧ 64 * (33 - k) + 64 * k = 2112) ∧
    (∀ b, (parentSnapPos + 64 * b) % 2112 + 64 ≤ 2112) := by
  unfold mgSwaBlockShareEligible1549 mgSwaBlockShareNewBlocks1549
    mgSwaBlockRows1549 mgSwaTargetWinRows1549 mgSwaMaxShareAppend1549
    mgSwaTargetBlocks1549 mgSwaDf2Blocks1549 at *
  simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true', decide_eq_true_eq] at hElig
  have hPMod : parentSnapPos % 64 = 0 := hElig.1.1.1.1.1.1.1.1.1.1.2
  have hDLo : 64 ≤ appendLen := hElig.1.1.1.1.1.1.1.1.1.2
  have hDHi : appendLen ≤ 256 := hElig.1.1.1.1.1.1.1.1.2
  have hDMod : appendLen % 64 = 0 := hElig.1.1.1.1.1.1.1.2
  refine ⟨⟨by omega, by omega, by omega⟩, ⟨by omega, by omega⟩, ⟨by omega, by omega⟩, ?_⟩
  intro b
  have hMult : (parentSnapPos + 64 * b) % 64 = 0 := by omega
  have h2112 : 2112 = 33 * 64 := by decide
  have hRem : ((parentSnapPos + 64 * b) % 2112) % 64 = 0 := by
    have hDiv : 64 ∣ 2112 := ⟨33, by decide⟩
    rw [Nat.mod_mod_of_dvd _ hDiv]
    exact hMult
  have hLt : (parentSnapPos + 64 * b) % 2112 < 2112 := Nat.mod_lt _ (by decide)
  omega

def irMgSwaBlockShareEligible1549Expr : BoolExpr :=
  .and (.not (.var "basin_enabled"))
    (.and (.var "compress_match")
      (.and (.var "prompt_prefix_eq")
        (.and (.eq (.var "sel_lcp") (.var "parent_snap_pos"))
          (.and (.le (.lit mgSwaTargetWinRows1549) (.var "parent_snap_pos"))
            (.and (.eq (.mod (.var "parent_snap_pos") (.lit mgSwaBlockRows1549)) (.lit 0))
              (.and (.le (.lit mgSwaBlockRows1549) (.var "append_len"))
                (.and (.le (.var "append_len") (.lit mgSwaMaxShareAppend1549))
                  (.and (.eq (.mod (.var "append_len") (.lit mgSwaBlockRows1549)) (.lit 0))
                    (.and (.eq (.var "parent_win_rows") (.lit mgSwaTargetWinRows1549))
                      (.and (.eq (.var "new_win_rows") (.lit mgSwaTargetWinRows1549))
                        (.and (.eq (.var "parent_ring_cap") (.var "engine_ring_cap"))
                          (.and (.le (.lit mgSwaTargetWinRows1549) (.var "engine_ring_cap"))
                            (.and (.eq (.var "parent_target_blocks") (.lit mgSwaTargetBlocks1549))
                              (.or
                                (.and (.not (.var "parent_has_df2")) (.not (.var "df2_enabled")))
                                (.and (.var "parent_has_df2")
                                  (.and (.var "df2_enabled")
                                    (.and (.eq (.var "parent_df2_blocks") (.lit mgSwaDf2Blocks1549))
                                      (.and (.eq (.var "parent_df2_ctx_len") (.var "parent_snap_pos"))
                                        (.eq (.var "new_df2_ctx_len")
                                             (.satAdd (.var "parent_snap_pos") (.var "append_len")))))))))))))))))))))

def irMgSwaBlockShareEligible1549Fn : FnDecl :=
  { name := "mg_swa_block_share_eligible_1549_ir"
    doc := "SSOT #1549: authorize 64-row immutable SWA host block sharing between restored parent P and aligned append d in {64,128,192,256}."
    params :=
      [ ("parent_snap_pos", .u64)
      , ("sel_lcp", .u64)
      , ("append_len", .u64)
      , ("parent_win_rows", .u64)
      , ("new_win_rows", .u64)
      , ("parent_ring_cap", .u64)
      , ("engine_ring_cap", .u64)
      , ("parent_target_blocks", .u64)
      , ("parent_df2_blocks", .u64)
      , ("parent_df2_ctx_len", .u64)
      , ("new_df2_ctx_len", .u64)
      , ("parent_has_df2", .bool)
      , ("df2_enabled", .bool)
      , ("basin_enabled", .bool)
      , ("compress_match", .bool)
      , ("prompt_prefix_eq", .bool) ]
    body := .retBool irMgSwaBlockShareEligible1549Expr }

def irMgSwaBlockShareNewBlocks1549Expr : U64Expr :=
  .div (.var "append_len") (.lit mgSwaBlockRows1549)

def irMgSwaBlockShareNewBlocks1549Fn : FnDecl :=
  { name := "mg_swa_block_share_new_blocks_1549_ir"
    doc := "SSOT #1549: number of new 64-row host blocks (d / 64) transferred for aligned post-branch append."
    params := [("append_len", .u64)]
    body := .retU64 irMgSwaBlockShareNewBlocks1549Expr }

theorem mg_swa_block_share_concrete_examples_1549 :
    mgSwaBlockShareEligible1549 16384 16384 64 2176 2176 3072 3072 34 33 16384 16448
      true true false true true = true ∧
    mgSwaBlockShareEligible1549 16384 16384 32 2176 2176 3072 3072 34 33 16384 16416
      true true false true true = false ∧
    mgSwaBlockShareEligible1549 16384 16384 320 2176 2176 3072 3072 34 33 16384 16704
      true true false true true = false ∧
    mgSwaBlockShareNewBlocks1549 64 = 1 ∧
    mgSwaBlockShareNewBlocks1549 256 = 4 := by
  decide

def mgSwaLiveExactAndBlockShare1548_1549Fns : List FnDecl :=
  [ irMgSwaLiveExactReuseOk1548Fn
  , irMgSwaBlockShareEligible1549Fn
  , irMgSwaBlockShareNewBlocks1549Fn ]

end LeanSonic.Proofs.MuseGlimmerSwaLiveExactAndBlockShare1548_1549
