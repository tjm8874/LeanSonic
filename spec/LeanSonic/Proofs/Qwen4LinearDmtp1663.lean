/-
  Issue `#1663`: Qwen4-35B-A3B Linear Hybrid `1L MTP + 5L DFlash-2` (`dMTP`) Without Tree Drag
  ============================================================================================
  Clean-room Lean 4 SSOT & LowRustIR formalization (`0 sorry`, `0` custom axioms):

  1. Disjoint Zero-Alloc `pinned_out` Handoff Layout (`2048 B` per slot):
     - `[0..32)`    : `ids[0..8)` (`8 × i32`)
     - `[32..64)`   : `conf[0..8)` (`8 × f32`)
     - `[64..96)`   : `step_meta[0..8)` (`8 × i32`)
     - `[96..112)`  : `commit_taps` `sm_ptr` (`4 × i32`)
     - `[112..128)` : `ids[28..32)` (`alt_step0`, `alt_step1`)
     - `[128..1152)`: `q_base` sampled PMFs (`8 × 32 × 4 = 1024 B`)
     - `[1152..1168)` = `step_meta[272..276)`: `Linear dMTP` device-to-device handoff
       (`mode`, `t1_id`, `t1_prob_bits`, `tau_pin_bits`) — strictly disjoint from all other
       regions (`1152 = 64 + 272 * 4`, `1168 <= 2048`, `+0 B` VRAM / host RAM).
  2. Ceilings-First High-EMA Bypass (`q4_linear_dmtp_admit_1663_ir`):
     Runs `1L NVFP4 MTP` (`~0.28 ms`) ahead of `5L DFlash-2` only on greedy single-slot windows
     where `df2_wins < 4 || df2_ema_milli < 4500`, preserving `0.000 ms` MTP overhead on
     ultra-high-acceptance structured spans (`df2_ema >= 4.50`) while boosting `conv`/`prose`.
  3. Linear Window & Short-Circuit Bounds (`q4_linear_dmtp_draft_cap_1663_ir`):
     Adapts linear draft depth `1 <= d_cap <= 7` (`B = 1 + d_cap <= 8`, `0` tree branching):
     short-circuits to `d_cap = 1` (`B = 2` fast 2-launch PDL GEMV) on ultra-low MTP confidence
     (`p1_milli < 180`), caps to `d_cap <= 4` (`B <= 5 <= 6` 2-launch PDL GEMV) on moderate
     confidence (`p1_milli < 360`), and allows full `d_cap <= 7` (`B <= 8`) when `p1_milli >= 360`.
-/

import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR
import LeanSonic.Proofs.Qwen4Dflash2Qsa

namespace LeanSonic.Proofs.Qwen4LinearDmtp1663

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.LowRustIR

-- ============================================================================
-- 1. SSOT Constants
-- ============================================================================

abbrev q4Df2SlotBytes1663 : Nat := 2048
abbrev q4Df2StepMetaByteOff1663 : Nat := 64
abbrev q4Df2QpmfEndByte1663 : Nat := 1152
abbrev q4Df2DmtpMetaByteOff1663 : Nat := 1152
abbrev q4Df2DmtpMetaBytes1663 : Nat := 16

abbrev q4Df2DmtpModeIdx1663 : Nat := 272
abbrev q4Df2DmtpT1Idx1663 : Nat := 273
abbrev q4Df2DmtpProbIdx1663 : Nat := 274
abbrev q4Df2DmtpTauIdx1663 : Nat := 275

abbrev q4LinearDmtpMaxBlockDraft1663 : Nat := 7
abbrev q4LinearDmtpMaxVerifyB1663 : Nat := 8
abbrev q4LinearDmtpBypassMinWins1663 : Nat := 4
abbrev q4LinearDmtpBypassEmaMilli1663 : Nat := 4500
abbrev q4LinearDmtpPinTauMilli1663 : Nat := 200
abbrev q4LinearDmtpShortTauMilli1663 : Nat := 180
abbrev q4LinearDmtpMidTauMilli1663 : Nat := 360
abbrev q4LinearDmtpMidMaxDraft1663 : Nat := 4

abbrev q4Df2UltraHighEmaMinWins1663 : Nat := 4
abbrev q4Df2UltraHighEmaMilli1663 : Nat := 5000
abbrev q4Df2VerbatimMinMatch1663 : Nat := 32
abbrev q4Df2ConfirmedStreak1663 : Nat := 2
abbrev q4BenchAutoSuffixBurstMax1663 : Nat := 15

-- ============================================================================
-- 2. LowRustIR Functions
-- ============================================================================

def irQ4LinearDmtpAdmit1663Expr : BoolExpr :=
  .and (.lt (.lit 0) (.var "dmtp_mode"))
    (.and (.le (.var "dmtp_mode") (.lit 3))
      (.and (.var "has_mtp")
        (.and (.var "has_df2")
          (.and (.var "is_greedy_slot0")
            (.and (.lt (.lit 0) (.var "pos"))
              (.and (.lt (.lit 0) (.var "k_rec"))
                (.or (.lt (.var "df2_wins") (.lit q4LinearDmtpBypassMinWins1663))
                  (.lt (.var "df2_ema_milli") (.lit q4LinearDmtpBypassEmaMilli1663)))))))))

def irQ4LinearDmtpAdmit1663Fn : FnDecl :=
  { name := "q4_linear_dmtp_admit_1663_ir"
    doc := "SSOT #1663: admits 1L MTP + 5L DFlash-2 linear dMTP iff mode in 1..=3, greedy slot 0, pos > 0, and not in ultra-high-EMA (>= 4.50) bypass."
    params :=
      [ ("dmtp_mode", .u64)
      , ("has_mtp", .bool)
      , ("has_df2", .bool)
      , ("is_greedy_slot0", .bool)
      , ("pos", .u64)
      , ("k_rec", .u64)
      , ("df2_wins", .u64)
      , ("df2_ema_milli", .u64) ]
    body := .retBool irQ4LinearDmtpAdmit1663Expr }

def irQ4LinearDmtpDraftCap1663Expr : U64Expr :=
  .letU64 "base_cap"
    (.min (.max (.var "k_rec") (.lit 1)) (.lit q4LinearDmtpMaxBlockDraft1663))
    (.ite (.lt (.var "p1_milli") (.lit q4LinearDmtpShortTauMilli1663))
      (.lit 1)
      (.ite (.lt (.var "p1_milli") (.lit q4LinearDmtpMidTauMilli1663))
        (.min (.var "base_cap") (.lit q4LinearDmtpMidMaxDraft1663))
        (.var "base_cap")))

def irQ4LinearDmtpDraftCap1663Fn : FnDecl :=
  { name := "q4_linear_dmtp_draft_cap_1663_ir"
    doc := "SSOT #1663: bounds linear dMTP draft depth in 1..=7 (short-circuit 1 when p1 < 0.18, <= 4 PDL-GEMV tier when p1 < 0.36, <= 7 otherwise)."
    params :=
      [ ("k_rec", .u64)
      , ("p1_milli", .u64) ]
    body := .retU64 irQ4LinearDmtpDraftCap1663Expr }

def irQ4LinearDmtpPinT1_1663Expr : BoolExpr :=
  .and (.var "t1_nonneg")
    (.and (.lt (.var "t1_id") (.var "vocab"))
      (.or (.le (.lit q4LinearDmtpPinTauMilli1663) (.var "p1_milli"))
        (.lt (.var "df2_p0_milli") (.var "p1_milli"))))

def irQ4LinearDmtpPinT1_1663Fn : FnDecl :=
  { name := "q4_linear_dmtp_pin_t1_1663_ir"
    doc := "SSOT #1663: pins linear dMTP step-0 draft token to MTP t1 when t1 is in-vocab and p1 >= 0.20 (or p1 > df2_p0)."
    params :=
      [ ("t1_nonneg", .bool)
      , ("t1_id", .u64)
      , ("vocab", .u64)
      , ("p1_milli", .u64)
      , ("df2_p0_milli", .u64) ]
    body := .retBool irQ4LinearDmtpPinT1_1663Expr }

def irQ4BenchWantMtpTree1663Expr : BoolExpr :=
  .and (.var "loaded_df2")
    (.ite (.var "has_explicit_tree_flag")
      (.var "explicit_tree_val")
      (.lt (.lit 0) (.var "dmtp_mode")))

def irQ4BenchWantMtpTree1663Fn : FnDecl :=
  { name := "q4_bench_want_mtp_tree_1663_ir"
    doc := "SSOT #1663: disables auto-loading 1L MTP and WeaverTree on --spec auto when 5L DFlash-2 is loaded unless --tree-spec or linear dMTP mode > 0 is explicitly requested."
    params :=
      [ ("loaded_df2", .bool)
      , ("has_explicit_tree_flag", .bool)
      , ("explicit_tree_val", .bool)
      , ("dmtp_mode", .u64) ]
    body := .retBool irQ4BenchWantMtpTree1663Expr }

def irQ4BenchSpecBurstMax1663Expr : U64Expr :=
  .ite (.and (.var "has_df2") (.and (.var "spec_auto") (.var "suffix_burst_on")))
    (.max (.var "spec_k") (.lit q4BenchAutoSuffixBurstMax1663))
    (.var "spec_k")

def irQ4BenchSpecBurstMax1663Fn : FnDecl :=
  { name := "q4_bench_spec_burst_max_1663_ir"
    doc := "SSOT #1663: expands suffix burst cap to 15 only on --spec auto (preserving explicit --spec 1..7)."
    params :=
      [ ("has_df2", .bool)
      , ("spec_auto", .bool)
      , ("suffix_burst_on", .bool)
      , ("spec_k", .u64) ]
    body := .retU64 irQ4BenchSpecBurstMax1663Expr }

def irQ4Df2UltraHighEmaDeclineSuffix1663Expr : BoolExpr :=
  .and (.var "adaptive_greedy")
    (.and (.le (.lit q4Df2UltraHighEmaMinWins1663) (.var "df2_wins"))
      (.and (.le (.lit q4Df2UltraHighEmaMilli1663) (.var "df2_ema_milli"))
        (.and (.lt (.var "match_len") (.lit q4Df2VerbatimMinMatch1663))
          (.lt (.var "copy_streak") (.lit q4Df2ConfirmedStreak1663)))))

def irQ4Df2UltraHighEmaDeclineSuffix1663Fn : FnDecl :=
  { name := "q4_df2_ultra_high_ema_decline_suffix_1663_ir"
    doc := "SSOT #1663: declines short unconfirmed distant suffix bursts (< 32 match, streak < 2) when DFlash-2 EMA >= 5.00 so structured outputs stay on graphed fast_b8 B=8 verify."
    params :=
      [ ("adaptive_greedy", .bool)
      , ("df2_wins", .u64)
      , ("df2_ema_milli", .u64)
      , ("match_len", .u64)
      , ("copy_streak", .u64) ]
    body := .retBool irQ4Df2UltraHighEmaDeclineSuffix1663Expr }

def qwen4LinearDmtp1663Fns : List FnDecl :=
  [ irQ4LinearDmtpAdmit1663Fn
  , irQ4LinearDmtpDraftCap1663Fn
  , irQ4LinearDmtpPinT1_1663Fn
  , irQ4BenchWantMtpTree1663Fn
  , irQ4BenchSpecBurstMax1663Fn
  , irQ4Df2UltraHighEmaDeclineSuffix1663Fn ]

-- ============================================================================
-- 3. Formal Disjointness, Admission & Linear Window Proofs
-- ============================================================================

/-- Theorem 1 (Zero-Alloc `pinned_out` Slot Disjointness & In-Bounds Guarantee):
    `step_meta[272..276)` maps to bytes `[1152, 1168)`, strictly above `q_base` `[128, 1152)`
    and `commit_taps` `[96, 112)`, and strictly within the `2048 B` per-slot allocation. -/
theorem q4_df2_dmtp_meta_disjoint_and_in_bounds_1663 :
    q4Df2StepMetaByteOff1663 + q4Df2DmtpModeIdx1663 * 4 = q4Df2DmtpMetaByteOff1663 ∧
    q4Df2StepMetaByteOff1663 + q4Df2DmtpT1Idx1663 * 4 = 1156 ∧
    q4Df2StepMetaByteOff1663 + q4Df2DmtpProbIdx1663 * 4 = 1160 ∧
    q4Df2StepMetaByteOff1663 + q4Df2DmtpTauIdx1663 * 4 = 1164 ∧
    q4Df2QpmfEndByte1663 ≤ q4Df2DmtpMetaByteOff1663 ∧
    q4Df2DmtpMetaByteOff1663 + q4Df2DmtpMetaBytes1663 ≤ q4Df2SlotBytes1663 := by
  decide

/-- Theorem 2 (Admission Soundness & High-EMA Zero-Overhead Bypass):
    1. Admission guarantees `1 <= dmtp_mode <= 3`, `has_mtp`, `has_df2`, `is_greedy_slot0`,
       `pos > 0`, and `k_rec > 0`.
    2. Whenever `df2_wins >= 4` and `df2_ema_milli >= 4500` (or `dmtp_mode == 0`),
       `q4_linear_dmtp_admit_1663_ir` evaluates strictly to `false` (`0` MTP launches). -/
theorem ir_q4_linear_dmtp_admit_sound_and_high_ema_bypass_1663 (env : Env) :
    (evalBool env irQ4LinearDmtpAdmit1663Expr = true →
      1 ≤ env.u64Val "dmtp_mode" ∧
      env.u64Val "dmtp_mode" ≤ 3 ∧
      env.boolVal "has_mtp" = true ∧
      env.boolVal "has_df2" = true ∧
      env.boolVal "is_greedy_slot0" = true ∧
      1 ≤ env.u64Val "pos" ∧
      1 ≤ env.u64Val "k_rec") ∧
    ((env.u64Val "dmtp_mode" = 0 ∨
      (q4LinearDmtpBypassMinWins1663 ≤ env.u64Val "df2_wins" ∧
       q4LinearDmtpBypassEmaMilli1663 ≤ env.u64Val "df2_ema_milli")) →
      evalBool env irQ4LinearDmtpAdmit1663Expr = false) := by
  constructor
  · intro hOk
    simp [irQ4LinearDmtpAdmit1663Expr, evalBool, evalU64, u64MaxNat] at hOk
    rcases hOk with ⟨hM0, hM3, hMtp, hDf2, hGr, hPos, hKr, _⟩
    exact ⟨by omega, hM3, hMtp, hDf2, hGr, by omega, by omega⟩
  · intro hSkip
    cases hB : evalBool env irQ4LinearDmtpAdmit1663Expr
    · rfl
    · exfalso
      simp [irQ4LinearDmtpAdmit1663Expr, evalBool, evalU64, u64MaxNat,
        q4LinearDmtpBypassMinWins1663, q4LinearDmtpBypassEmaMilli1663] at hB
      rcases hB with ⟨hM0, _, _, _, _, _, _, hOr⟩
      rcases hSkip with hZ | ⟨hW, hE⟩
      · omega
      · unfold q4LinearDmtpBypassMinWins1663 at hW
        unfold q4LinearDmtpBypassEmaMilli1663 at hE
        omega

/-- Theorem 3 (Linear Draft Cap & Short-Circuit Tier Bounds — Zero Tree Branching):
    For every `(k_rec, p1_milli)`, `1 <= d_cap <= 7` (hence linear verify `B = 1 + d_cap`
    satisfies `2 <= B <= 8`), `p1_milli < 180` short-circuits strictly to `d_cap = 1` (`B = 2`),
    and `p1_milli < 360` bounds `d_cap <= 4` (`B <= 5 <= 6` 2-launch PDL GEMV tier). -/
theorem ir_q4_linear_dmtp_draft_cap_bounds_1663 (env : Env) :
    let d := evalU64 env irQ4LinearDmtpDraftCap1663Expr
    1 ≤ d ∧
    d ≤ q4LinearDmtpMaxBlockDraft1663 ∧
    1 + d ≤ q4LinearDmtpMaxVerifyB1663 ∧
    (env.u64Val "p1_milli" < q4LinearDmtpShortTauMilli1663 → d = 1) ∧
    (env.u64Val "p1_milli" < q4LinearDmtpMidTauMilli1663 → d ≤ q4LinearDmtpMidMaxDraft1663) := by
  simp only [irQ4LinearDmtpDraftCap1663Expr, evalU64, evalBool, Env.bindU64,
    q4LinearDmtpMaxBlockDraft1663, q4LinearDmtpMaxVerifyB1663,
    q4LinearDmtpShortTauMilli1663, q4LinearDmtpMidTauMilli1663,
    q4LinearDmtpMidMaxDraft1663]
  have hS1 : (("p1_milli" == "base_cap") = true) = False := by decide
  have hS2 : (("base_cap" == "base_cap") = true) = True := by decide
  have hC1 : u64MaxNat.min 1 = 1 := by decide
  have hC4 : u64MaxNat.min 4 = 4 := by decide
  have hC7 : u64MaxNat.min 7 = 7 := by decide
  have hC180 : u64MaxNat.min 180 = 180 := by decide
  have hC360 : u64MaxNat.min 360 = 360 := by decide
  simp only [hS1, hS2, ite_false, ite_true, hC1, hC4, hC7, hC180, hC360]
  have hBaseGe1 : 1 ≤ Nat.min (Nat.max (env.u64Val "k_rec") 1) 7 :=
    Nat.le_min.mpr ⟨Nat.le_max_right _ 1, by decide⟩
  have hBaseLe7 : Nat.min (Nat.max (env.u64Val "k_rec") 1) 7 ≤ 7 :=
    Nat.min_le_right _ 7
  by_cases hShort : env.u64Val "p1_milli" < 180
  · simp [hShort]
  · by_cases hMid : env.u64Val "p1_milli" < 360
    · simp only [hShort, hMid, decide_false, decide_true, Bool.false_eq_true, ite_false, ite_true]
      have hMinGe1 : 1 ≤ Nat.min (Nat.min (Nat.max (env.u64Val "k_rec") 1) 7) 4 :=
        Nat.le_min.mpr ⟨hBaseGe1, by decide⟩
      have hMinLe4 : Nat.min (Nat.min (Nat.max (env.u64Val "k_rec") 1) 7) 4 ≤ 4 :=
        Nat.min_le_right _ 4
      refine ⟨hMinGe1, by omega, by omega, ?_, ?_⟩
      · intro hF; cases hF
      · intro _; exact hMinLe4
    · simp only [hShort, hMid, decide_false, Bool.false_eq_true, ite_false]
      refine ⟨hBaseGe1, hBaseLe7, by omega, ?_, ?_⟩
      · intro hF; cases hF
      · intro hF; cases hF

/-- Theorem 4 (Vocabulary Safety of Step-0 `t1` Pinning):
    Whenever `q4_linear_dmtp_pin_t1_1663_ir` holds, `t1_nonneg = true` and `t1_id < vocab`. -/
theorem ir_q4_linear_dmtp_pin_t1_vocab_safe_1663 (env : Env)
    (hPin : evalBool env irQ4LinearDmtpPinT1_1663Expr = true) :
    env.boolVal "t1_nonneg" = true ∧ env.u64Val "t1_id" < env.u64Val "vocab" := by
  simp [irQ4LinearDmtpPinT1_1663Expr, evalBool, evalU64] at hPin
  exact ⟨hPin.1, of_decide_eq_true hPin.2.1⟩

/-- Theorem 5 (Linear `--spec auto` No-Tree / No-MTP-Drag Policy & Explicit `--tree-spec` Respect):
    When `5L DFlash-2` is loaded and neither `--tree-spec` nor `dmtp_mode > 0` is requested,
    `q4_bench_want_mtp_tree_1663_ir` evaluates strictly to `false`; explicit `--tree-spec` is respected. -/
theorem ir_q4_bench_want_mtp_tree_no_auto_drag_1663 (env : Env) :
    ((env.boolVal "loaded_df2" = false ∨
      (env.boolVal "has_explicit_tree_flag" = false ∧ env.u64Val "dmtp_mode" = 0)) →
      evalBool env irQ4BenchWantMtpTree1663Expr = false) ∧
    ((env.boolVal "loaded_df2" = true ∧ env.boolVal "has_explicit_tree_flag" = true) →
      evalBool env irQ4BenchWantMtpTree1663Expr = env.boolVal "explicit_tree_val") := by
  constructor
  · intro hOff
    rcases hOff with hNoDf2 | ⟨hNoExp, hZero⟩
    · simp [irQ4BenchWantMtpTree1663Expr, evalBool, hNoDf2]
    · simp [irQ4BenchWantMtpTree1663Expr, evalBool, evalU64, u64MaxNat, hNoExp, hZero]
  · rintro ⟨hDf2, hExp⟩
    simp [irQ4BenchWantMtpTree1663Expr, evalBool, hDf2, hExp]

/-- Theorem 6 (Explicit `--spec K` Preservation vs `--spec auto` Burst Expansion):
    Whenever `spec_auto = false`, `q4_bench_spec_burst_max_1663_ir` returns exact `spec_k`. -/
theorem ir_q4_bench_spec_burst_max_preserves_explicit_k_1663 (env : Env) :
    (env.boolVal "spec_auto" = false →
      evalU64 env irQ4BenchSpecBurstMax1663Expr = env.u64Val "spec_k") ∧
    ((env.boolVal "has_df2" = true ∧
      env.boolVal "spec_auto" = true ∧
      env.boolVal "suffix_burst_on" = true) →
      Nat.max (env.u64Val "spec_k") q4BenchAutoSuffixBurstMax1663 =
        evalU64 env irQ4BenchSpecBurstMax1663Expr) := by
  constructor
  · intro hNotAuto
    simp [irQ4BenchSpecBurstMax1663Expr, evalU64, evalBool, hNotAuto]
  · rintro ⟨hDf2, hAuto, hSuf⟩
    have hC15 : u64MaxNat.min 15 = 15 := by decide
    simp [irQ4BenchSpecBurstMax1663Expr, evalU64, evalBool, q4BenchAutoSuffixBurstMax1663,
      hDf2, hAuto, hSuf, hC15]

/-- Theorem 7 (Ultra-High-EMA Structured Suffix Hijack Guard Preserves Verbatim Copy-Paste):
    `q4_df2_ultra_high_ema_decline_suffix_1663_ir` declines short unconfirmed suffix bursts when
    `DFlash-2` EMA `>= 5.00`, and strictly preserves long verbatim matches (`match_len >= 32`),
    confirmed streaks (`copy_streak >= 2`), and low/mid-EMA windows (`df2_ema_milli < 5000`). -/
theorem ir_q4_df2_ultra_high_ema_decline_suffix_sound_1663 (env : Env) :
    ((q4Df2VerbatimMinMatch1663 ≤ env.u64Val "match_len" ∨
      q4Df2ConfirmedStreak1663 ≤ env.u64Val "copy_streak" ∨
      env.u64Val "df2_ema_milli" < q4Df2UltraHighEmaMilli1663) →
      evalBool env irQ4Df2UltraHighEmaDeclineSuffix1663Expr = false) ∧
    ((env.boolVal "adaptive_greedy" = true ∧
      q4Df2UltraHighEmaMinWins1663 ≤ env.u64Val "df2_wins" ∧
      q4Df2UltraHighEmaMilli1663 ≤ env.u64Val "df2_ema_milli" ∧
      env.u64Val "match_len" < q4Df2VerbatimMinMatch1663 ∧
      env.u64Val "copy_streak" < q4Df2ConfirmedStreak1663) →
      evalBool env irQ4Df2UltraHighEmaDeclineSuffix1663Expr = true) := by
  have hC4 : u64MaxNat.min 4 = 4 := by decide
  have hC5000 : u64MaxNat.min 5000 = 5000 := by decide
  have hC32 : u64MaxNat.min 32 = 32 := by decide
  have hC2 : u64MaxNat.min 2 = 2 := by decide
  constructor
  · intro hKeep
    cases hB : evalBool env irQ4Df2UltraHighEmaDeclineSuffix1663Expr
    · rfl
    · exfalso
      simp [irQ4Df2UltraHighEmaDeclineSuffix1663Expr, evalBool, evalU64,
        q4Df2UltraHighEmaMinWins1663, q4Df2UltraHighEmaMilli1663,
        q4Df2VerbatimMinMatch1663, q4Df2ConfirmedStreak1663,
        hC4, hC5000, hC32, hC2] at hB
      unfold q4Df2VerbatimMinMatch1663 q4Df2ConfirmedStreak1663 q4Df2UltraHighEmaMilli1663 at hKeep
      omega
  · rintro ⟨hAg, hW, hE, hM, hS⟩
    unfold q4Df2UltraHighEmaMinWins1663 at hW
    unfold q4Df2UltraHighEmaMilli1663 at hE
    unfold q4Df2VerbatimMinMatch1663 at hM
    unfold q4Df2ConfirmedStreak1663 at hS
    simp [irQ4Df2UltraHighEmaDeclineSuffix1663Expr, evalBool, evalU64,
      q4Df2UltraHighEmaMinWins1663, q4Df2UltraHighEmaMilli1663,
      q4Df2VerbatimMinMatch1663, q4Df2ConfirmedStreak1663,
      hC4, hC5000, hC32, hC2, hAg]
    omega

private def mkEnv1663 (u : String → Nat) (b : String → Bool) : Env :=
  { u64Val := u, boolVal := b }

/-- Theorem 8 (Boundary Operating Points for Mutation Faithfulness): -/
theorem q4_linear_dmtp_operating_points_1663 :
    evalBool (mkEnv1663 (fun s =>
      if s = "dmtp_mode" then 1 else if s = "pos" then 16
      else if s = "k_rec" then 7 else if s = "df2_wins" then 10
      else if s = "df2_ema_milli" then 4499 else 0)
      (fun s => s = "has_mtp" || s = "has_df2" || s = "is_greedy_slot0"))
      irQ4LinearDmtpAdmit1663Expr = true ∧
    evalBool (mkEnv1663 (fun s =>
      if s = "dmtp_mode" then 1 else if s = "pos" then 16
      else if s = "k_rec" then 7 else if s = "df2_wins" then 4
      else if s = "df2_ema_milli" then 4500 else 0)
      (fun s => s = "has_mtp" || s = "has_df2" || s = "is_greedy_slot0"))
      irQ4LinearDmtpAdmit1663Expr = false ∧
    evalU64 (mkEnv1663 (fun s =>
      if s = "k_rec" then 7 else if s = "p1_milli" then 179 else 0)
      (fun _ => false)) irQ4LinearDmtpDraftCap1663Expr = 1 ∧
    evalU64 (mkEnv1663 (fun s =>
      if s = "k_rec" then 7 else if s = "p1_milli" then 250 else 0)
      (fun _ => false)) irQ4LinearDmtpDraftCap1663Expr = 4 ∧
    evalU64 (mkEnv1663 (fun s =>
      if s = "k_rec" then 7 else if s = "p1_milli" then 360 else 0)
      (fun _ => false)) irQ4LinearDmtpDraftCap1663Expr = 7 ∧
    evalBool (mkEnv1663 (fun s =>
      if s = "t1_id" then 100 else if s = "vocab" then 248320
      else if s = "p1_milli" then 200 else 0)
      (fun s => s = "t1_nonneg")) irQ4LinearDmtpPinT1_1663Expr = true ∧
    evalBool (mkEnv1663 (fun s =>
      if s = "t1_id" then 248320 else if s = "vocab" then 248320
      else if s = "p1_milli" then 900 else 0)
      (fun s => s = "t1_nonneg")) irQ4LinearDmtpPinT1_1663Expr = false ∧
    evalBool (mkEnv1663 (fun _ => 0) (fun s => s = "loaded_df2"))
      irQ4BenchWantMtpTree1663Expr = false ∧
    evalBool (mkEnv1663 (fun s => if s = "dmtp_mode" then 1 else 0) (fun s => s = "loaded_df2"))
      irQ4BenchWantMtpTree1663Expr = true ∧
    evalBool (mkEnv1663 (fun _ => 0)
      (fun s => s = "loaded_df2" || s = "has_explicit_tree_flag" || s = "explicit_tree_val"))
      irQ4BenchWantMtpTree1663Expr = true ∧
    evalU64 (mkEnv1663 (fun s => if s = "spec_k" then 3 else 0)
      (fun s => s = "has_df2" || s = "suffix_burst_on"))
      irQ4BenchSpecBurstMax1663Expr = 3 ∧
    evalU64 (mkEnv1663 (fun s => if s = "spec_k" then 7 else 0)
      (fun s => s = "has_df2" || s = "spec_auto" || s = "suffix_burst_on"))
      irQ4BenchSpecBurstMax1663Expr = 15 ∧
    evalBool (mkEnv1663 (fun s =>
      if s = "df2_wins" then 4 else if s = "df2_ema_milli" then 5000
      else if s = "match_len" then 31 else if s = "copy_streak" then 1 else 0)
      (fun s => s = "adaptive_greedy"))
      irQ4Df2UltraHighEmaDeclineSuffix1663Expr = true ∧
    evalBool (mkEnv1663 (fun s =>
      if s = "df2_wins" then 4 else if s = "df2_ema_milli" then 5000
      else if s = "match_len" then 32 else if s = "copy_streak" then 1 else 0)
      (fun s => s = "adaptive_greedy"))
      irQ4Df2UltraHighEmaDeclineSuffix1663Expr = false ∧
    evalBool (mkEnv1663 (fun s =>
      if s = "df2_wins" then 4 else if s = "df2_ema_milli" then 4999
      else if s = "match_len" then 12 else 0)
      (fun s => s = "adaptive_greedy"))
      irQ4Df2UltraHighEmaDeclineSuffix1663Expr = false := by
  decide

end LeanSonic.Proofs.Qwen4LinearDmtp1663
