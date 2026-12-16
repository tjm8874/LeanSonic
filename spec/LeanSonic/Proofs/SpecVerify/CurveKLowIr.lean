import LeanSonic.Proofs.SpecVerify.SamplingBase

namespace LeanSonic.Proofs

-- ============================================================================
-- Issue #1007: `spec_curvek.rs` Remaining Loops, Bounds & Functions LowRustIR SSOT
-- ============================================================================

def curveKCostDefaultExperts1007 : Nat := 256
def curveKCostDefaultTopK1007 : Nat := 8
def curveKCtrlProbeInterval1007 : Nat := 12
def suffixShortSearchWin1007 : Nat := 2048
def suffixShortNumGrams1007 : Nat := 3
def foresparkDefaultMaxK1007 : Nat := 7

def curveKClampK1007 (k : Nat) : Nat := Nat.min k curveKMaxK928
def curveKClampB1007 (b : Nat) : Nat := Nat.max b 1
def curveKClampExperts1007 (e : Nat) : Nat := Nat.max e curveKMaxK928
def curveKIdxLt1007 (idx limit : Nat) : Bool := decide (idx < limit)
def curveKIdxLe1007 (idx limit : Nat) : Bool := decide (idx ≤ limit)
def curveKSnapBucketFits1007 (bk b : Nat) : Bool := decide (bk ≤ b)
def tapsParentIdxClamped1007 (parent i : Nat) : Nat := Nat.min parent (i - 1)
def tapsBucketValid1007 (bk maxBudget : Nat) : Bool :=
  (!decide (bk = 0)) && decide (bk ≤ maxBudget)
def curveKCtrlShouldProbe1007 (probeInterval zeroStreak : Nat) : Bool :=
  (!decide (probeInterval = 0)) && decide (probeInterval ≤ zeroStreak)
def suffixShortGram1007 (idx : Nat) : Nat :=
  if idx = 0 then 4 else if idx = 1 then 3 else 2
def suffixShortPosContinue1007 (pos startMin gram : Nat) : Bool :=
  decide (LeanSonic.Core.HardwareAxioms.satAdd64 startMin gram ≤ pos)
def foresparkBucketCovers1007 (b rows : Nat) : Bool := decide (rows ≤ b)

def irCurveKClampK1007Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .min (.var "k") (.lit curveKMaxK928)
def irCurveKClampK1007Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "curvek_clamp_k_1007_ir"
    doc := "Lean #1007 LowRustIR: clamp draft length k to CURVEK_MAX_K (16)."
    params := [("k", .u64)]
    body := .retU64 irCurveKClampK1007Expr }

def irCurveKClampB1007Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .max (.var "b") (.lit 1)
def irCurveKClampB1007Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "curvek_clamp_b_1007_ir"
    doc := "Lean #1007 LowRustIR: clamp active slot count b >= 1."
    params := [("b", .u64)]
    body := .retU64 irCurveKClampB1007Expr }

def irCurveKClampExperts1007Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .max (.var "e") (.lit curveKMaxK928)
def irCurveKClampExperts1007Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "curvek_clamp_experts_1007_ir"
    doc := "Lean #1007 LowRustIR: clamp MoE expert count >= 16."
    params := [("e", .u64)]
    body := .retU64 irCurveKClampExperts1007Expr }

def irCurveKCostDefaultExperts1007Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "curvek_cost_default_experts_1007_ir"
    doc := "Lean #1007 LowRustIR: Qwen4-35B-A3B default MoE expert count (256)."
    params := []
    body := .retU64 (.lit curveKCostDefaultExperts1007) }

def irCurveKCostDefaultTopK1007Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "curvek_cost_default_top_k_1007_ir"
    doc := "Lean #1007 LowRustIR: default MoE active top-k experts (8)."
    params := []
    body := .retU64 (.lit curveKCostDefaultTopK1007) }

def irCurveKIdxLt1007Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .lt (.var "idx") (.var "limit")
def irCurveKIdxLt1007Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "curvek_idx_lt_1007_ir"
    doc := "Lean #1007 LowRustIR: strict bounded loop guard idx < limit."
    params := [("idx", .u64), ("limit", .u64)]
    body := .retBool irCurveKIdxLt1007Expr }

def irCurveKIdxLe1007Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .le (.var "idx") (.var "limit")
def irCurveKIdxLe1007Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "curvek_idx_le_1007_ir"
    doc := "Lean #1007 LowRustIR: inclusive bounded loop guard idx <= limit."
    params := [("idx", .u64), ("limit", .u64)]
    body := .retBool irCurveKIdxLe1007Expr }

def irCurveKSnapBucketFits1007Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .le (.var "bk") (.var "b")
def irCurveKSnapBucketFits1007Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "curvek_snap_bucket_fits_1007_ir"
    doc := "Lean #1007 LowRustIR: CUDA Graph bucket snap guard bk <= b."
    params := [("bk", .u64), ("b", .u64)]
    body := .retBool irCurveKSnapBucketFits1007Expr }

def irTapsParentIdxClamped1007Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .min (.var "parent") (.satSub (.var "i") (.lit 1))
def irTapsParentIdxClamped1007Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "taps_parent_idx_clamped_1007_ir"
    doc := "Lean #1007 LowRustIR: TAPS parent index clamp min(parent, i - 1) < i."
    params := [("parent", .u64), ("i", .u64)]
    body := .retU64 irTapsParentIdxClamped1007Expr }

def irTapsBucketValid1007Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .and (.not (.eq (.var "bk") (.lit 0))) (.le (.var "bk") (.var "max_budget"))
def irTapsBucketValid1007Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "taps_bucket_valid_1007_ir"
    doc := "Lean #1007 LowRustIR: TAPS verify bucket guard 0 < bk <= max_budget."
    params := [("bk", .u64), ("max_budget", .u64)]
    body := .retBool irTapsBucketValid1007Expr }

def irCurveKCtrlProbeInterval1007Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "curvek_ctrl_probe_interval_1007_ir"
    doc := "Lean #1007 LowRustIR: CurveKController periodic re-probe interval (12)."
    params := []
    body := .retU64 (.lit curveKCtrlProbeInterval1007) }

def irCurveKCtrlShouldProbe1007Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .and (.not (.eq (.var "probe_interval") (.lit 0)))
    (.le (.var "probe_interval") (.var "zero_streak"))
def irCurveKCtrlShouldProbe1007Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "curvek_ctrl_should_probe_1007_ir"
    doc := "Lean #1007 LowRustIR: CurveKController re-probe trigger guard."
    params := [("probe_interval", .u64), ("zero_streak", .u64)]
    body := .retBool irCurveKCtrlShouldProbe1007Expr }

def irSuffixShortGram1007Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .ite (.eq (.var "idx") (.lit 0)) (.lit 4)
    (.ite (.eq (.var "idx") (.lit 1)) (.lit 3) (.lit 2))
def irSuffixShortGram1007Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "suffix_short_gram_1007_ir"
    doc := "Lean #1007 LowRustIR: SuffixDrafter::draft_from_history N-gram schedule [4, 3, 2]."
    params := [("idx", .u64)]
    body := .retU64 irSuffixShortGram1007Expr }

def irSuffixShortNumGrams1007Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "suffix_short_num_grams_1007_ir"
    doc := "Lean #1007 LowRustIR: SuffixDrafter::draft_from_history N-gram count (3)."
    params := []
    body := .retU64 (.lit suffixShortNumGrams1007) }

def irSuffixShortSearchWin1007Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "suffix_short_search_win_1007_ir"
    doc := "Lean #1007 LowRustIR: SuffixDrafter::draft_from_history search window (2048)."
    params := []
    body := .retU64 (.lit suffixShortSearchWin1007) }

def irSuffixShortPosContinue1007Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .le (.satAdd (.var "start_min") (.var "gram")) (.var "pos")
def irSuffixShortPosContinue1007Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "suffix_short_pos_continue_1007_ir"
    doc := "Lean #1007 LowRustIR: reverse suffix scan guard pos >= start_min + gram."
    params := [("pos", .u64), ("start_min", .u64), ("gram", .u64)]
    body := .retBool irSuffixShortPosContinue1007Expr }

def irForesparkDefaultMaxK1007Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "forespark_default_max_k_1007_ir"
    doc := "Lean #1007 LowRustIR: default ForesparkConfig max_per_slot_k (7)."
    params := []
    body := .retU64 (.lit foresparkDefaultMaxK1007) }

def irForesparkBucketCovers1007Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .le (.var "rows") (.var "b")
def irForesparkBucketCovers1007Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "forespark_bucket_covers_1007_ir"
    doc := "Lean #1007 LowRustIR: FORESPARK next-bucket cover guard b >= rows."
    params := [("b", .u64), ("rows", .u64)]
    body := .retBool irForesparkBucketCovers1007Expr }

def specCurveKLowRustIr1007Fns : List LeanSonic.Core.LowRustIR.FnDecl :=
  [ irCurveKClampK1007Fn
  , irCurveKClampB1007Fn
  , irCurveKClampExperts1007Fn
  , irCurveKCostDefaultExperts1007Fn
  , irCurveKCostDefaultTopK1007Fn
  , irCurveKIdxLt1007Fn
  , irCurveKIdxLe1007Fn
  , irCurveKSnapBucketFits1007Fn
  , irTapsParentIdxClamped1007Fn
  , irTapsBucketValid1007Fn
  , irCurveKCtrlProbeInterval1007Fn
  , irCurveKCtrlShouldProbe1007Fn
  , irSuffixShortGram1007Fn
  , irSuffixShortNumGrams1007Fn
  , irSuffixShortSearchWin1007Fn
  , irSuffixShortPosContinue1007Fn
  , irForesparkDefaultMaxK1007Fn
  , irForesparkBucketCovers1007Fn ]

theorem ir_spec_curvek_bounds_1007_exact
    (k b e idx limit bk parent i maxBudget probeInterval zeroStreak pos startMin gram rows : Nat) :
    let env : LeanSonic.Core.LowRustIR.Env :=
      { u64Val := fun s =>
          match s with
          | "k" => k | "b" => b | "e" => e | "idx" => idx | "limit" => limit
          | "bk" => bk | "parent" => parent | "i" => i | "max_budget" => maxBudget
          | "probe_interval" => probeInterval | "zero_streak" => zeroStreak
          | "pos" => pos | "start_min" => startMin | "gram" => gram | "rows" => rows | _ => 0
        boolVal := fun _ => false }
    LeanSonic.Core.LowRustIR.evalU64 env irCurveKClampK1007Expr = curveKClampK1007 k ∧
    LeanSonic.Core.LowRustIR.evalU64 env irCurveKClampB1007Expr = curveKClampB1007 b ∧
    LeanSonic.Core.LowRustIR.evalU64 env irCurveKClampExperts1007Expr = curveKClampExperts1007 e ∧
    LeanSonic.Core.LowRustIR.evalBool env irCurveKIdxLt1007Expr = curveKIdxLt1007 idx limit ∧
    LeanSonic.Core.LowRustIR.evalBool env irCurveKIdxLe1007Expr = curveKIdxLe1007 idx limit ∧
    LeanSonic.Core.LowRustIR.evalBool env irCurveKSnapBucketFits1007Expr = curveKSnapBucketFits1007 bk b ∧
    LeanSonic.Core.LowRustIR.evalU64 env irTapsParentIdxClamped1007Expr = tapsParentIdxClamped1007 parent i ∧
    LeanSonic.Core.LowRustIR.evalBool env irTapsBucketValid1007Expr = tapsBucketValid1007 bk maxBudget ∧
    LeanSonic.Core.LowRustIR.evalBool env irCurveKCtrlShouldProbe1007Expr =
      curveKCtrlShouldProbe1007 probeInterval zeroStreak ∧
    LeanSonic.Core.LowRustIR.evalBool env irSuffixShortPosContinue1007Expr =
      suffixShortPosContinue1007 pos startMin gram ∧
    LeanSonic.Core.LowRustIR.evalBool env irForesparkBucketCovers1007Expr =
      foresparkBucketCovers1007 b rows := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
    simp [irCurveKClampK1007Expr, curveKClampK1007, irCurveKClampB1007Expr, curveKClampB1007,
      irCurveKClampExperts1007Expr, curveKClampExperts1007, irCurveKIdxLt1007Expr, curveKIdxLt1007,
      irCurveKIdxLe1007Expr, curveKIdxLe1007, irCurveKSnapBucketFits1007Expr, curveKSnapBucketFits1007,
      irTapsParentIdxClamped1007Expr, tapsParentIdxClamped1007, irTapsBucketValid1007Expr,
      tapsBucketValid1007, irCurveKCtrlShouldProbe1007Expr, curveKCtrlShouldProbe1007,
      irSuffixShortPosContinue1007Expr, suffixShortPosContinue1007,
      irForesparkBucketCovers1007Expr, foresparkBucketCovers1007,
      curveKMaxK928, LeanSonic.Core.HardwareAxioms.u64MaxNat,
      LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool]

theorem ir_suffix_short_gram_1007_exact (idx : Nat) :
    let env : LeanSonic.Core.LowRustIR.Env :=
      { u64Val := fun s => if s = "idx" then idx else 0, boolVal := fun _ => false }
    LeanSonic.Core.LowRustIR.evalU64 env irSuffixShortGram1007Expr = suffixShortGram1007 idx ∧
    2 ≤ suffixShortGram1007 idx ∧ suffixShortGram1007 idx ≤ 4 := by
  rcases idx with _ | _ | _ | k <;>
    simp [irSuffixShortGram1007Expr, suffixShortGram1007,
      LeanSonic.Core.HardwareAxioms.u64MaxNat,
      LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool]

theorem spec_curvek_safety_invariants_1007 (k b parent i : Nat) (hi : 0 < i) :
    curveKClampK1007 k ≤ curveKMaxK928 ∧
    1 ≤ curveKClampB1007 b ∧
    tapsParentIdxClamped1007 parent i < i ∧
    foresparkDefaultMaxK1007 ≤ curveKMaxK928 := by
  refine ⟨Nat.min_le_right _ _, Nat.le_max_right _ _, ?_, by decide⟩
  unfold tapsParentIdxClamped1007
  have hLe : Nat.min parent (i - 1) ≤ i - 1 := Nat.min_le_right _ _
  omega


-- ============================================================================
-- Round 2: Critical-Domain Remaining Guards & `qwen4_mtp.rs` Suffix Burst Cap
-- ============================================================================

def q4VerifyMaxBR2 : Nat := 16

def q4EffectiveSuffixBurstCapR2 (cap maxCtx pos : Nat) : Nat :=
  let ctxRem := maxCtx - LeanSonic.Core.HardwareAxioms.satAdd64 pos 1
  let verifyCap := q4VerifyMaxBR2 - 1
  Nat.min (Nat.min cap verifyCap) ctxRem

def q4SuffixPeekIsValidR2 (packed : Nat) : Bool :=
  decide (Nat.land (packed / (2 ^ 48)) 1 ≠ 0)

def q4SuffixPeekTakeR2 (packed : Nat) : Nat :=
  Nat.land packed 4294967295

def q4SuffixPeekDeltaR2 (packed : Nat) : Nat :=
  Nat.land (packed / (2 ^ 32)) 255

def q4SuffixPeekNewMR2 (packed : Nat) : Nat :=
  Nat.land (packed / (2 ^ 40)) 255

def curvekEqU64R2 (a b : Nat) : Bool := decide (a = b)
def curvekIsZeroR2 (x : Nat) : Bool := decide (x = 0)
def curvekOrdGtR2 (aOrd bOrd : Nat) : Bool := decide (bOrd < aOrd)
def curvekOrdLeR2 (aOrd bOrd : Nat) : Bool := decide (aOrd ≤ bOrd)

def irQ4EffectiveSuffixBurstCapR2Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .letU64 "ctx_rem" (.satSub (.var "max_ctx") (.satAdd (.var "pos") (.lit 1)))
    (.min (.min (.var "cap") (.lit 15)) (.var "ctx_rem"))

def irQ4SuffixPeekIsValidR2Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .not (.eq (.bitAnd (.shr (.var "packed") 48) (.lit 1)) (.lit 0))

def irQ4SuffixPeekTakeR2Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .bitAnd (.var "packed") (.lit 4294967295)

def irQ4SuffixPeekDeltaR2Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .bitAnd (.shr (.var "packed") 32) (.lit 255)

def irQ4SuffixPeekNewMR2Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .bitAnd (.shr (.var "packed") 40) (.lit 255)

def irCurveKEqU64R2Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .eq (.var "a") (.var "b")

def irCurveKIsZeroR2Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .eq (.var "x") (.lit 0)

def irCurveKOrdGtR2Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .lt (.var "b_ord") (.var "a_ord")

def irCurveKOrdLeR2Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .le (.var "a_ord") (.var "b_ord")

def specRound2GuardLowRustIrFns : List LeanSonic.Core.LowRustIR.FnDecl :=
  [ { name := "q4_effective_suffix_burst_cap_r2_ir"
      doc := "Lean SSOT Qwen4 suffix burst cap bounded by verify batch (15) and remaining context (`#774`, Round 2)."
      params := [("cap", .u64), ("max_ctx", .u64), ("pos", .u64)]
      body := .retU64 irQ4EffectiveSuffixBurstCapR2Expr }
  , { name := "q4_suffix_peek_is_valid_r2_ir"
      doc := "Lean SSOT validity bit unpacker for `q4_suffix_peek_bounds_928_ir` (eliminates magic `48`, Round 2)."
      params := [("packed", .u64)]
      body := .retBool irQ4SuffixPeekIsValidR2Expr }
  , { name := "q4_suffix_peek_take_r2_ir"
      doc := "Lean SSOT `take` field unpacker for `q4_suffix_peek_bounds_928_ir` (Round 2)."
      params := [("packed", .u64)]
      body := .retU64 irQ4SuffixPeekTakeR2Expr }
  , { name := "q4_suffix_peek_delta_r2_ir"
      doc := "Lean SSOT `delta` field unpacker for `q4_suffix_peek_bounds_928_ir` (Round 2)."
      params := [("packed", .u64)]
      body := .retU64 irQ4SuffixPeekDeltaR2Expr }
  , { name := "q4_suffix_peek_new_m_r2_ir"
      doc := "Lean SSOT `new_m` field unpacker for `q4_suffix_peek_bounds_928_ir` (Round 2)."
      params := [("packed", .u64)]
      body := .retU64 irQ4SuffixPeekNewMR2Expr }
  , { name := "curvek_eq_u64_r2_ir"
      doc := "Lean SSOT u64 equality guard for CurveK / Suffix / Sampling state transitions (Round 2)."
      params := [("a", .u64), ("b", .u64)]
      body := .retBool irCurveKEqU64R2Expr }
  , { name := "curvek_is_zero_r2_ir"
      doc := "Lean SSOT zero-value guard for CurveK / Suffix / Sampling (Round 2)."
      params := [("x", .u64)]
      body := .retBool irCurveKIsZeroR2Expr }
  , { name := "curvek_ord_gt_r2_ir"
      doc := "Lean SSOT strict order-key greater-than guard for IEEE-754 total-order comparisons (Round 2)."
      params := [("a_ord", .u64), ("b_ord", .u64)]
      body := .retBool irCurveKOrdGtR2Expr }
  , { name := "curvek_ord_le_r2_ir"
      doc := "Lean SSOT order-key less-or-equal guard for IEEE-754 total-order comparisons (Round 2)."
      params := [("a_ord", .u64), ("b_ord", .u64)]
      body := .retBool irCurveKOrdLeR2Expr }
  ]

theorem q4_effective_suffix_burst_cap_bounds_r2
    (cap maxCtx pos : Nat)
    (hPos : pos < maxCtx)
    (hMaxCtx : maxCtx ≤ LeanSonic.Core.HardwareAxioms.u64MaxNat) :
    let k := q4EffectiveSuffixBurstCapR2 cap maxCtx pos
    k ≤ cap ∧ k ≤ 15 ∧ pos + 1 + k ≤ maxCtx := by
  unfold q4EffectiveSuffixBurstCapR2 q4VerifyMaxBR2
    LeanSonic.Core.HardwareAxioms.satAdd64 LeanSonic.Core.HardwareAxioms.u64MaxNat at *
  dsimp only
  have hAdd : Nat.min 18446744073709551615 (pos + 1) = pos + 1 := Nat.min_eq_right (by omega)
  rw [hAdd]
  refine ⟨Nat.le_trans (Nat.min_le_left _ _) (Nat.min_le_left _ _),
          Nat.le_trans (Nat.min_le_left _ _) (Nat.min_le_right _ _), ?_⟩
  have hRem : Nat.min (Nat.min cap (16 - 1)) (maxCtx - (pos + 1)) ≤ maxCtx - (pos + 1) :=
    Nat.min_le_right _ _
  omega

theorem ir_spec_round2_guards_exact
    (cap maxCtx pos packed a b x aOrd bOrd : Nat) :
    let env : LeanSonic.Core.LowRustIR.Env :=
      { u64Val := fun s =>
          match s with
          | "cap" => cap | "max_ctx" => maxCtx | "pos" => pos
          | "packed" => packed | "a" => a | "b" => b | "x" => x
          | "a_ord" => aOrd | "b_ord" => bOrd | _ => 0
        boolVal := fun _ => false }
    LeanSonic.Core.LowRustIR.evalU64 env irQ4EffectiveSuffixBurstCapR2Expr =
      q4EffectiveSuffixBurstCapR2 cap maxCtx pos ∧
    LeanSonic.Core.LowRustIR.evalBool env irQ4SuffixPeekIsValidR2Expr =
      q4SuffixPeekIsValidR2 packed ∧
    LeanSonic.Core.LowRustIR.evalU64 env irQ4SuffixPeekTakeR2Expr =
      q4SuffixPeekTakeR2 packed ∧
    LeanSonic.Core.LowRustIR.evalU64 env irQ4SuffixPeekDeltaR2Expr =
      q4SuffixPeekDeltaR2 packed ∧
    LeanSonic.Core.LowRustIR.evalU64 env irQ4SuffixPeekNewMR2Expr =
      q4SuffixPeekNewMR2 packed ∧
    LeanSonic.Core.LowRustIR.evalBool env irCurveKEqU64R2Expr = curvekEqU64R2 a b ∧
    LeanSonic.Core.LowRustIR.evalBool env irCurveKIsZeroR2Expr = curvekIsZeroR2 x ∧
    LeanSonic.Core.LowRustIR.evalBool env irCurveKOrdGtR2Expr = curvekOrdGtR2 aOrd bOrd ∧
    LeanSonic.Core.LowRustIR.evalBool env irCurveKOrdLeR2Expr = curvekOrdLeR2 aOrd bOrd := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · simp [irQ4EffectiveSuffixBurstCapR2Expr, q4EffectiveSuffixBurstCapR2, q4VerifyMaxBR2,
      LeanSonic.Core.HardwareAxioms.u64MaxNat, LeanSonic.Core.LowRustIR.Env.bindU64,
      LeanSonic.Core.LowRustIR.evalU64]
  · simp only [irQ4SuffixPeekIsValidR2Expr, q4SuffixPeekIsValidR2,
      LeanSonic.Core.LowRustIR.evalBool, LeanSonic.Core.LowRustIR.evalU64,
      LeanSonic.Core.HardwareAxioms.u64MaxNat]
    have hMin : Nat.min 18446744073709551615 1 = 1 := by decide
    have hMin0 : Nat.min 18446744073709551615 0 = 0 := by decide
    rw [hMin, hMin0]
    have hBit : Nat.land (packed / 2 ^ 48) 1 = (packed / 2 ^ 48) % 2 := Nat.and_one_is_mod _
    rw [hBit]
    have hLt2 : (packed / 2 ^ 48) % 2 < 2 := Nat.mod_lt _ (by omega)
    by_cases h0 : (packed / 2 ^ 48) % 2 = 0
    · simp [h0]
    · have h1 : (packed / 2 ^ 48) % 2 = 1 := by omega
      simp [h1]
  · simp [irQ4SuffixPeekTakeR2Expr, q4SuffixPeekTakeR2, LeanSonic.Core.HardwareAxioms.u64MaxNat,
      LeanSonic.Core.LowRustIR.evalU64]
  · simp [irQ4SuffixPeekDeltaR2Expr, q4SuffixPeekDeltaR2, LeanSonic.Core.HardwareAxioms.u64MaxNat,
      LeanSonic.Core.LowRustIR.evalU64]
  · simp [irQ4SuffixPeekNewMR2Expr, q4SuffixPeekNewMR2, LeanSonic.Core.HardwareAxioms.u64MaxNat,
      LeanSonic.Core.LowRustIR.evalU64]
  · simp [irCurveKEqU64R2Expr, curvekEqU64R2, LeanSonic.Core.LowRustIR.evalBool,
      LeanSonic.Core.LowRustIR.evalU64]
  · simp [irCurveKIsZeroR2Expr, curvekIsZeroR2, LeanSonic.Core.HardwareAxioms.u64MaxNat,
      LeanSonic.Core.LowRustIR.evalBool, LeanSonic.Core.LowRustIR.evalU64]
  · simp [irCurveKOrdGtR2Expr, curvekOrdGtR2, LeanSonic.Core.LowRustIR.evalBool,
      LeanSonic.Core.LowRustIR.evalU64]
  · simp [irCurveKOrdLeR2Expr, curvekOrdLeR2, LeanSonic.Core.LowRustIR.evalBool,
      LeanSonic.Core.LowRustIR.evalU64]

end LeanSonic.Proofs
