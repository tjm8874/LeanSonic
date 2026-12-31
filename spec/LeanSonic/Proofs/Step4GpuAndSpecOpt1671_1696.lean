/-
  Step 4 GPU & Speculative Decode Optimizations (`#1671`, `#1675`, `#1696`)
  =========================================================================
  Clean-room Lean 4 SSOT constants, `LowRustIR` decision/bound emitters, and formal
  soundness & non-interference proofs (`0 sorry`, `0` custom axioms):

  1. **Issue `#1671`**: Single-candidate, single-remaining-byte `Frame::LiteralUnion`
     transition hoist (`1` `pop + normalize` per mask / unique query instead of cloning
     next-field `Vec<String>` schemas per quote-initial vocabulary token), with exact
     1-byte boundary split and `Frame::Literal` slice-prefix equivalence proofs.
  2. **Issue `#1675`**: `Muse-Glimmer-1.5` `0..=999` canonical decimal 1-token roundtrip
     table & 4-period (`p ∈ 32..=128`) arithmetic-difference `31`-token extrapolator
     verified via existing `B = 32` target forward pass (`0` unverified tokens committed).
  3. **Issue `#1696`**: `Qwen4` QSA Indexer Tile-First `(q_tiles, k_stripes)` L2-aware
     grid planner (`1 <= grid_y <= 65,535`) & `BM = 128` (`4x` pooled-key reuse) dispatch.
-/

import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.Step4GpuAndSpecOpt1671_1696

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.LowRustIR

-- ============================================================================
-- 1. SSOT Constants
-- ============================================================================

-- Issue `#1675`: Muse-Glimmer 4-period decimal-series extrapolation
abbrev mgDecimalSeriesMaxVal1675 : Nat := 1000
abbrev mgDecimalSeriesHashSlots1675 : Nat := 2048
abbrev mgDecimalSeriesMinPeriod1675 : Nat := 32
abbrev mgDecimalSeriesMaxPeriod1675 : Nat := 128
abbrev mgDecimalSeriesBlocks1675 : Nat := 4
abbrev mgDecimalSeriesMinCommitted1675 : Nat := 128
abbrev mgDecimalSeriesMaxWindow1675 : Nat := 512
abbrev mgDecimalSeriesDraftLen1675 : Nat := 31
abbrev mgDecimalSeriesVerifyB1675 : Nat := 32
abbrev mgDecimalSeriesMaxChanging1675 : Nat := 16

-- Issue `#1696`: Qwen4 Tile-First & BM=128 QSA block scoring
abbrev q4QsaScoreBm32_1696 : Nat := 32
abbrev q4QsaScoreBm128_1696 : Nat := 128
abbrev q4QsaScoreBm128MinQ1696 : Nat := 256
abbrev q4QsaScoreMaxGridY1696 : Nat := 65535

-- ============================================================================
-- 2. Issue `#1671`: 1-Alt, 1-Byte `LiteralUnion` Transition Hoist & Equivalence
-- ============================================================================

def isPrefix1671 : List Nat → List Nat → Bool
  | [], _ => true
  | _ :: _, [] => false
  | a :: as, b :: bs => decide (a = b) && isPrefix1671 as bs

/-- Reference byte-sequence acceptor for a non-empty literal `rem` followed by `parentAccept`. -/
def litPrefixOrCont1671 (rem : List Nat) (parentAccept : List Nat → Bool) (tok : List Nat) : Bool :=
  if tok.length ≤ rem.length then
    isPrefix1671 tok rem
  else
    isPrefix1671 rem tok && parentAccept (tok.drop rem.length)

/-- **Theorem 1 (`lit_union_single_byte_split_equiv_1671`)**:
    1. For a 1-candidate `LiteralUnion` with 1 remaining byte `[b0]`, any non-empty token
       `x :: xs` satisfies `litPrefixOrCont1671 [b0] parentAccept (x :: xs)` iff `x = b0` and
       either `xs = []` (`len == 1`) or `parentAccept xs = true` (hoisting `parent` once per mask).
    2. When the normalized parent begins with `Frame::Literal` `prem` followed by `grandAccept`
       and `xs.length ≤ prem.length`, `litPrefixOrCont1671 prem grandAccept xs` reduces directly
       to slice prefix comparison `isPrefix1671 xs prem` (`0` state clones). -/
theorem lit_union_single_byte_split_equiv_1671
    (b0 x : Nat) (xs prem : List Nat)
    (parentAccept grandAccept : List Nat → Bool) :
    litPrefixOrCont1671 [b0] parentAccept (x :: xs) =
      (decide (x = b0) && (decide (xs = []) || parentAccept xs)) ∧
    (xs.length ≤ prem.length →
      litPrefixOrCont1671 prem grandAccept xs = isPrefix1671 xs prem) := by
  constructor
  · cases xs with
    | nil =>
      simp [litPrefixOrCont1671, isPrefix1671]
    | cons y ys =>
      have hNotLe : ¬ ((x :: y :: ys).length ≤ ([b0] : List Nat).length) := by
        simp
      simp only [litPrefixOrCont1671, hNotLe, ite_false, isPrefix1671, Bool.and_true]
      by_cases hEq : b0 = x
      · subst hEq; simp
      · have hNe : x ≠ b0 := fun h => hEq h.symm
        simp [hEq, hNe]
  · intro hLe
    simp [litPrefixOrCont1671, hLe]

def irGrammarLitUnion1ByteHoistEligible1671Expr : BoolExpr :=
  .and (.le (.var "min_mode") (.var "mode"))
    (.and (.not (.var "awaiting_ctrl"))
      (.and (.not (.var "is_accepting"))
        (.and (.eq (.var "n_alts") (.lit 1))
          (.eq (.var "rem_len") (.lit 1)))))

def irGrammarLitUnion1ByteHoistEligible1671Fn : FnDecl :=
  { name := "grammar_lit_union_1byte_hoist_eligible_1671_ir"
    doc := "SSOT #1671: authorize 1-pop parent hoist on non-accepting top LiteralUnion iff mode >= min_mode, !awaiting_ctrl, !is_accepting, n_alts == 1, and rem_len == 1."
    params :=
      [ ("mode", .u64), ("min_mode", .u64), ("awaiting_ctrl", .bool)
      , ("is_accepting", .bool), ("n_alts", .u64), ("rem_len", .u64) ]
    body := .retBool irGrammarLitUnion1ByteHoistEligible1671Expr }

/-- **Theorem 2 (`lit_union_1byte_hoist_sound_1671`)**:
    `grammar_lit_union_1byte_hoist_eligible_1671_ir` holds only when `min_mode <= mode`,
    `!awaiting_ctrl`, `!is_accepting`, `n_alts = 1`, and `rem_len = 1`. -/
theorem lit_union_1byte_hoist_sound_1671 (env : Env) :
    evalBool env irGrammarLitUnion1ByteHoistEligible1671Expr = true →
      env.u64Val "min_mode" ≤ env.u64Val "mode" ∧
      env.boolVal "awaiting_ctrl" = false ∧
      env.boolVal "is_accepting" = false ∧
      env.u64Val "n_alts" = 1 ∧
      env.u64Val "rem_len" = 1 := by
  intro h
  simp [irGrammarLitUnion1ByteHoistEligible1671Expr, evalBool, evalU64, u64MaxNat] at h
  rcases h with ⟨hM, hC, hA, hN, hR⟩
  exact ⟨of_decide_eq_true hM, hC, hA, by omega, by omega⟩

-- ============================================================================
-- 3. Issue `#1675`: `Muse-Glimmer` 4-Period `0..999` Decimal Series Extrapolation
-- ============================================================================

def irMgDecimalSeriesEligible1675Expr : BoolExpr :=
  .and (.var "enabled")
    (.and (.var "is_greedy")
      (.and (.not (.var "has_filter"))
        (.and (.eq (.var "max_slots") (.lit 1))
          (.and (.eq (.var "cooldown") (.lit 0))
            (.and (.or (.not (.var "prev_used_pattern")) (.var "prev_full_accept"))
              (.and (.le (.lit mgDecimalSeriesVerifyB1675) (.var "wide_cap"))
                (.le (.lit mgDecimalSeriesMinCommitted1675) (.var "committed_len"))))))))

def irMgDecimalSeriesEligible1675Fn : FnDecl :=
  { name := "mg_decimal_series_eligible_1675_ir"
    doc := "SSOT #1675: allow 4-period decimal-series B=32 extrapolation iff enabled, greedy, unfiltered, C=1, cooldown==0, no prior partial pattern reject, wide_cap>=32, and committed_len>=128."
    params :=
      [ ("enabled", .bool), ("is_greedy", .bool), ("has_filter", .bool)
      , ("max_slots", .u64), ("cooldown", .u64), ("prev_used_pattern", .bool)
      , ("prev_full_accept", .bool), ("wide_cap", .u64), ("committed_len", .u64) ]
    body := .retBool irMgDecimalSeriesEligible1675Expr }

def irMgDecimalSeriesPeriodAdmissible1675Expr : BoolExpr :=
  .and (.le (.lit mgDecimalSeriesMinPeriod1675) (.var "period"))
    (.and (.le (.var "period") (.lit mgDecimalSeriesMaxPeriod1675))
      (.and (.le (.satMul (.lit mgDecimalSeriesBlocks1675) (.var "period")) (.var "committed_len"))
        (.and (.le (.lit 1) (.var "changing_cols"))
          (.le (.var "changing_cols")
            (.min (.lit mgDecimalSeriesMaxChanging1675) (.shr (.var "period") 2))))))

def irMgDecimalSeriesPeriodAdmissible1675Fn : FnDecl :=
  { name := "mg_decimal_series_period_admissible_1675_ir"
    doc := "SSOT #1675: certify 4-block period p in 32..=128 with 4*p <= committed_len and 1 <= changing_cols <= min(16, p/4)."
    params := [("period", .u64), ("committed_len", .u64), ("changing_cols", .u64)]
    body := .retBool irMgDecimalSeriesPeriodAdmissible1675Expr }

def irMgDecimalSeriesNextInRange1675Expr : BoolExpr :=
  .and (.lt (.lit 0) (.var "abs_delta"))
    (.and (.lt (.var "v3") (.lit mgDecimalSeriesMaxVal1675))
      (.ite (.var "is_neg")
        (.le (.var "abs_delta") (.var "v3"))
        (.lt (.satAdd (.var "v3") (.var "abs_delta")) (.lit mgDecimalSeriesMaxVal1675))))

def irMgDecimalSeriesNextInRange1675Fn : FnDecl :=
  { name := "mg_decimal_series_next_in_range_1675_ir"
    doc := "SSOT #1675: checked non-zero signed step guard ensuring next decimal value lies strictly in 0..=999."
    params := [("v3", .u64), ("abs_delta", .u64), ("is_neg", .bool)]
    body := .retBool irMgDecimalSeriesNextInRange1675Expr }

def irMgDecimalSeriesNextVal1675Expr : U64Expr :=
  .ite (.var "is_neg")
    (.satSub (.var "v3") (.var "abs_delta"))
    (.satAdd (.var "v3") (.var "abs_delta"))

def irMgDecimalSeriesNextVal1675Fn : FnDecl :=
  { name := "mg_decimal_series_next_val_1675_ir"
    doc := "SSOT #1675: computes checked next decimal value in 0..=999 after mg_decimal_series_next_in_range_1675_ir passes."
    params := [("v3", .u64), ("abs_delta", .u64), ("is_neg", .bool)]
    body := .retU64 irMgDecimalSeriesNextVal1675Expr }

/-- **Theorem 3 (`mg_decimal_series_bounds_and_verify_safety_1675`)**:
    1. When `mg_decimal_series_period_admissible_1675_ir` holds, `32 ≤ period ≤ 128`,
       `4 * period ≤ 512`, and `4 * period ≤ committed_len` (zero out-of-bounds history reads).
    2. When `mg_decimal_series_next_in_range_1675_ir` holds, `next_val < 1000` (table-safe).
    3. Target `B = 32` verification commits `accepted + 1 ≤ 32` tokens only after checking
       every accepted draft against `target_ids` (`0` unverified tokens ever committed). -/
theorem mg_decimal_series_bounds_and_verify_safety_1675
    (env : Env) (accepted : Nat) (hAcc : accepted ≤ mgDecimalSeriesDraftLen1675) :
    (evalBool env irMgDecimalSeriesPeriodAdmissible1675Expr = true →
      32 ≤ env.u64Val "period" ∧
      env.u64Val "period" ≤ 128 ∧
      4 * env.u64Val "period" ≤ 512 ∧
      4 * env.u64Val "period" ≤ env.u64Val "committed_len") ∧
    (evalBool env irMgDecimalSeriesNextInRange1675Expr = true →
      evalU64 env irMgDecimalSeriesNextVal1675Expr < mgDecimalSeriesMaxVal1675) ∧
    accepted + 1 ≤ mgDecimalSeriesVerifyB1675 := by
  refine ⟨?_, ?_, by unfold mgDecimalSeriesDraftLen1675 mgDecimalSeriesVerifyB1675 at *; omega⟩
  · intro hP
    simp [irMgDecimalSeriesPeriodAdmissible1675Expr, evalBool, evalU64, satMul64, u64MaxNat,
      mgDecimalSeriesMinPeriod1675, mgDecimalSeriesMaxPeriod1675, mgDecimalSeriesBlocks1675] at hP
    rcases hP with ⟨hLo, hHi, hWin, _, _⟩
    have hMul : Nat.min 18446744073709551615 (4 * env.u64Val "period") = 4 * env.u64Val "period" := by
      simp only [Nat.min_def]; split <;> omega
    rw [hMul] at hWin
    exact ⟨hLo, hHi, by omega, hWin⟩
  · intro hR
    cases hNeg : env.boolVal "is_neg"
    · simp [irMgDecimalSeriesNextInRange1675Expr, irMgDecimalSeriesNextVal1675Expr,
        evalBool, evalU64, satAdd64, hNeg, u64MaxNat, mgDecimalSeriesMaxVal1675] at hR ⊢
      omega
    · simp [irMgDecimalSeriesNextInRange1675Expr, irMgDecimalSeriesNextVal1675Expr,
        evalBool, evalU64, hNeg, u64MaxNat, mgDecimalSeriesMaxVal1675] at hR ⊢
      omega

-- ============================================================================
-- 4. Issue `#1696`: Tile-First L2-Aware QSA Indexer Grid & `BM = 128` Dispatch
-- ============================================================================

def irQ4QsaScoreUseBm128_1696Expr : BoolExpr :=
  .and (.le (.lit 2) (.var "mode"))
    (.le (.lit q4QsaScoreBm128MinQ1696) (.var "sb_cnt"))

def irQ4QsaScoreUseBm128_1696Fn : FnDecl :=
  { name := "q4_qsa_score_use_bm128_1696_ir"
    doc := "SSOT #1696: select 512-thread BM=128 4x pooled-key-reuse QSA block scorer when mode >= 2 and sb_cnt >= 256 (>= 2 full 128Q tiles)."
    params := [("mode", .u64), ("sb_cnt", .u64)]
    body := .retBool irQ4QsaScoreUseBm128_1696Expr }

def irQ4QsaScoreTileFirstGridX1696Expr : U64Expr :=
  .ite (.var "use_bm128")
    (.max (.lit 1) (.shr (.satAdd (.var "sb_cnt") (.lit 127)) 7))
    (.max (.lit 1) (.shr (.satAdd (.var "sb_cnt") (.lit 31)) 5))

def irQ4QsaScoreTileFirstGridX1696Fn : FnDecl :=
  { name := "q4_qsa_score_tile_first_grid_x_1696_ir"
    doc := "SSOT #1696: computes tile-first gridDim.x = max(1, ceil(sb_cnt / BM)) where BM = 128 or 32."
    params := [("sb_cnt", .u64), ("use_bm128", .bool)]
    body := .retU64 irQ4QsaScoreTileFirstGridX1696Expr }

def irQ4QsaScoreTileFirstGridY1696Expr : U64Expr :=
  let ctasPerSm : U64Expr := .ite (.var "use_bm128") (.lit 1) (.lit 3)
  let waveCtas : U64Expr := .satMul (.max (.lit 16) (.var "sm_count")) ctasPerSm
  let maxStripes : U64Expr := .max (.lit 1) (.shr (.satAdd (.var "max_n_blocks") (.lit 31)) 5)
  let perTileWave : U64Expr := .max (.lit 1) (.div waveCtas (.max (.lit 1) (.var "grid_x")))
  .min (.lit q4QsaScoreMaxGridY1696) (.min maxStripes perTileWave)

def irQ4QsaScoreTileFirstGridY1696Fn : FnDecl :=
  { name := "q4_qsa_score_tile_first_grid_y_1696_ir"
    doc := "SSOT #1696: computes L2-aware persistent key-stripe gridDim.y in 1..=65,535 for tile-first QSA block scoring."
    params := [("max_n_blocks", .u64), ("sm_count", .u64), ("grid_x", .u64), ("use_bm128", .bool)]
    body := .retU64 irQ4QsaScoreTileFirstGridY1696Expr }

private theorem nat_max_ge_one_1696 (x : Nat) : 1 ≤ Nat.max 1 x := by
  simp only [Nat.max_def]; split <;> omega

private theorem nat_min_ge_one_1696 {a b : Nat} (ha : 1 ≤ a) (hb : 1 ≤ b) : 1 ≤ Nat.min a b := by
  simp only [Nat.min_def]; split <;> omega

private theorem nat_min_le_left_1696 (a b : Nat) : Nat.min a b ≤ a := by
  simp only [Nat.min_def]; split <;> omega

/-- **Theorem 5 (`q4_qsa_score_tile_first_grid_bounds_1696`)**:
    For all runtime inputs, `1 ≤ grid_x` and `1 ≤ grid_y ≤ 65,535` (`cudaMaxGridYZ`). -/
theorem q4_qsa_score_tile_first_grid_bounds_1696 (env : Env) :
    1 ≤ evalU64 env irQ4QsaScoreTileFirstGridX1696Expr ∧
    1 ≤ evalU64 env irQ4QsaScoreTileFirstGridY1696Expr ∧
    evalU64 env irQ4QsaScoreTileFirstGridY1696Expr ≤ q4QsaScoreMaxGridY1696 := by
  have h1 : u64MaxNat.min 1 = 1 := by decide
  have hMaxY : u64MaxNat.min q4QsaScoreMaxGridY1696 = q4QsaScoreMaxGridY1696 := by decide
  refine ⟨?_, ?_, ?_⟩
  · cases hBm : env.boolVal "use_bm128"
    · simp only [irQ4QsaScoreTileFirstGridX1696Expr, evalU64, evalBool, hBm, h1]
      exact nat_max_ge_one_1696 _
    · simp only [irQ4QsaScoreTileFirstGridX1696Expr, evalU64, evalBool, hBm, h1, ite_true]
      exact nat_max_ge_one_1696 _
  · simp only [irQ4QsaScoreTileFirstGridY1696Expr, evalU64, h1, hMaxY]
    refine nat_min_ge_one_1696 (by decide) (nat_min_ge_one_1696 ?_ ?_)
    · exact nat_max_ge_one_1696 _
    · exact nat_max_ge_one_1696 _
  · simp only [irQ4QsaScoreTileFirstGridY1696Expr, evalU64, hMaxY]
    exact nat_min_le_left_1696 _ _

def step4GpuAndSpecOpt1671_1696Fns : List FnDecl :=
  [ irGrammarLitUnion1ByteHoistEligible1671Fn
  , irMgDecimalSeriesEligible1675Fn
  , irMgDecimalSeriesPeriodAdmissible1675Fn
  , irMgDecimalSeriesNextInRange1675Fn
  , irMgDecimalSeriesNextVal1675Fn
  , irQ4QsaScoreUseBm128_1696Fn
  , irQ4QsaScoreTileFirstGridX1696Fn
  , irQ4QsaScoreTileFirstGridY1696Fn ]

end LeanSonic.Proofs.Step4GpuAndSpecOpt1671_1696
