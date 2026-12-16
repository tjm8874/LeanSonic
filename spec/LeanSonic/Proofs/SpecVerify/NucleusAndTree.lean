import LeanSonic.Proofs.SpecVerify.SamplingBase

namespace LeanSonic.Proofs

-- ============================================================================
-- Issue #1013: Exact Nucleus (`top_p`) Cutoff Invariance & Tail-Exclusion
-- Recompute Guard (`spec_sampling.rs::truncated_distribution`)
-- ============================================================================

/-- Exact prefix mass sum of the first `k` sorted candidates (`#1013`). -/
def nucleusPrefixMass (ws : List Nat) (k : Nat) : Nat :=
  (ws.take k).sum

/-- Exact nucleus (`top_p`) cutoff specification (`#1013`):
    `1 ≤ k ≤ ws.length`, every proper prefix `0 < j < k` stays strictly below `pNum / denom * totalMass`,
    and including the `k`-th candidate reaches or exceeds `pNum / denom * totalMass` (or exhausts `ws`). -/
def nucleusSatisfiesCutoff (ws : List Nat) (totalMass pNum denom k : Nat) : Prop :=
  1 ≤ k ∧ k ≤ ws.length ∧
  (∀ j, 1 ≤ j → j < k → nucleusPrefixMass ws j * denom < pNum * totalMass) ∧
  (nucleusPrefixMass ws k * denom ≥ pNum * totalMass ∨ k = ws.length)

/-- Executable accumulator returning the exact nucleus keep count `k` (`#1013`). -/
def nucleusKeepAux (acc : Nat) : List Nat → Nat → Nat → Nat → Nat
  | [], _, _, _ => 0
  | w :: rest, totalMass, pNum, denom =>
      let acc' := acc + w
      if acc' * denom ≥ pNum * totalMass then 1
      else nucleusKeepAux acc' rest totalMass pNum denom + 1

def nucleusKeepCount (ws : List Nat) (totalMass pNum denom : Nat) : Nat :=
  nucleusKeepAux 0 ws totalMass pNum denom

private theorem nucleusKeepAux_spec (acc : Nat) (ws : List Nat) (totalMass pNum denom : Nat)
    (hne : ws ≠ []) :
    let k := nucleusKeepAux acc ws totalMass pNum denom
    1 ≤ k ∧ k ≤ ws.length ∧
    (∀ j, 1 ≤ j → j < k → (acc + nucleusPrefixMass ws j) * denom < pNum * totalMass) ∧
    ((acc + nucleusPrefixMass ws k) * denom ≥ pNum * totalMass ∨ k = ws.length) := by
  induction ws generalizing acc with
  | nil => exact False.elim (hne rfl)
  | cons w rest ih =>
    unfold nucleusKeepAux
    dsimp only
    by_cases hStop : (acc + w) * denom ≥ pNum * totalMass
    · simp only [hStop, ↓reduceIte]
      refine ⟨Nat.le_refl 1, by simp, fun _ _ h => by omega, Or.inl ?_⟩
      simp [nucleusPrefixMass]; exact hStop
    simp only [hStop, ↓reduceIte]
    cases rest with
    | nil =>
      simp only [nucleusKeepAux, Nat.zero_add, List.length_singleton]
      exact ⟨Nat.le_refl 1, Nat.le_refl 1, fun _ _ h => by omega, Or.inr trivial⟩
    | cons w2 rest2 =>
      rcases ih (acc + w) (List.cons_ne_nil _ _) with ⟨hk1, hkLe, hLtR, hGeR⟩
      refine ⟨by omega, by simp only [List.length_cons] at hkLe ⊢; omega, ?_, ?_⟩
      · intro j hj1 hjlt
        rcases j with _ | _ | j''
        · omega
        · simp only [nucleusPrefixMass, List.take_succ_cons, List.take_zero, List.sum_cons,
            List.sum_nil, Nat.add_zero]
          omega
        · have hStep := hLtR (j'' + 1) (by omega) (by omega)
          simp only [nucleusPrefixMass, List.take_succ_cons, List.sum_cons] at hStep ⊢
          have hAssoc : acc + (w + (w2 + (List.take j'' rest2).sum)) =
              acc + w + (w2 + (List.take j'' rest2).sum) := by omega
          rw [hAssoc]; exact hStep
      · rcases hGeR with hGe | hLen
        · left
          simp only [nucleusPrefixMass, List.take_succ_cons, List.sum_cons] at hGe ⊢
          have hAssoc : acc + (w + (List.take (nucleusKeepAux (acc + w) (w2 :: rest2) totalMass pNum denom) (w2 :: rest2)).sum) =
              acc + w + (List.take (nucleusKeepAux (acc + w) (w2 :: rest2) totalMass pNum denom) (w2 :: rest2)).sum := by omega
          rw [hAssoc]; exact hGe
        · right; simp [hLen]

/-- Theorem 1 (`#1013`): `nucleusKeepCount` satisfies the exact cutoff specification. -/
theorem nucleusKeepCount_satisfies_cutoff_1013 (ws : List Nat) (totalMass pNum denom : Nat)
    (hne : ws ≠ []) :
    nucleusSatisfiesCutoff ws totalMass pNum denom (nucleusKeepCount ws totalMass pNum denom) := by
  have h := nucleusKeepAux_spec 0 ws totalMass pNum denom hne
  simpa [nucleusKeepCount, nucleusSatisfiesCutoff, Nat.zero_add] using h

/-- Theorem 2 (`#1013`): The nucleus cutoff count `k` satisfying `nucleusSatisfiesCutoff` is unique. -/
theorem nucleusKeepCount_unique_1013 (ws : List Nat) (totalMass pNum denom k1 k2 : Nat)
    (h1 : nucleusSatisfiesCutoff ws totalMass pNum denom k1)
    (h2 : nucleusSatisfiesCutoff ws totalMass pNum denom k2) :
    k1 = k2 := by
  rcases h1 with ⟨h1Ge, h1Le, h1Lt, h1Stop⟩
  rcases h2 with ⟨h2Ge, h2Le, h2Lt, h2Stop⟩
  by_cases hlt12 : k1 < k2
  · have hStrict := h2Lt k1 h1Ge hlt12
    rcases h1Stop with hGe | hEnd <;> omega
  · by_cases hlt21 : k2 < k1
    · have hStrict := h1Lt k2 h2Ge hlt21
      rcases h2Stop with hGe | hEnd <;> omega
    · omega

/-- Theorem 3 (`#1013`): Tail-Exclusion Mass-Bound Invariance Certificate.
    If the pre-filtered keep count `k` clears `pNum * (wsKept.sum + tailMassUpper)`,
    then adding ANY dropped tail `wsTail` with `wsTail.sum ≤ tailMassUpper` yields the
    EXACT same nucleus keep count `k` and IDENTICAL kept candidate slice `wsFull.take k = wsKept.take k`. -/
theorem nucleusKeepCount_prefilter_invariant_1013
    (wsKept wsTail : List Nat) (pNum denom tailMassUpper : Nat)
    (hne : wsKept ≠ [])
    (hTailBound : wsTail.sum ≤ tailMassUpper)
    (hCert : nucleusPrefixMass wsKept (nucleusKeepCount wsKept wsKept.sum pNum denom) * denom ≥
      pNum * (wsKept.sum + tailMassUpper)) :
    let wsFull := wsKept ++ wsTail
    let k := nucleusKeepCount wsKept wsKept.sum pNum denom
    nucleusKeepCount wsFull wsFull.sum pNum denom = k ∧
    wsFull.take k = wsKept.take k := by
  intro wsFull k
  have hKeptSat := nucleusKeepCount_satisfies_cutoff_1013 wsKept wsKept.sum pNum denom hne
  rcases hKeptSat with ⟨hk1, hkLe, hKeptLt, _⟩
  have hFullNe : wsFull ≠ [] := by
    intro hNil; exact hne (List.append_eq_nil_iff.mp hNil).1
  have hFullSum : wsFull.sum = wsKept.sum + wsTail.sum := List.sum_append
  have hTakeEq : ∀ j, j ≤ wsKept.length → wsFull.take j = wsKept.take j := fun j hj =>
    List.take_append_of_le_length hj
  have hFullSatK : nucleusSatisfiesCutoff wsFull wsFull.sum pNum denom k := by
    refine ⟨hk1, by simp [wsFull]; omega, ?_, Or.inl ?_⟩
    · intro j hj1 hjlt
      have hjLe : j ≤ wsKept.length := by omega
      have hPm : nucleusPrefixMass wsFull j = nucleusPrefixMass wsKept j := by
        simp [nucleusPrefixMass, hTakeEq j hjLe]
      rw [hPm, hFullSum]
      have hBase := hKeptLt j hj1 hjlt
      have hMono : pNum * wsKept.sum ≤ pNum * (wsKept.sum + wsTail.sum) :=
        Nat.mul_le_mul_left pNum (Nat.le_add_right _ _)
      omega
    · have hPm : nucleusPrefixMass wsFull k = nucleusPrefixMass wsKept k := by
        simp [nucleusPrefixMass, hTakeEq k hkLe]
      rw [hPm, hFullSum]
      have hUp : pNum * (wsKept.sum + wsTail.sum) ≤ pNum * (wsKept.sum + tailMassUpper) :=
        Nat.mul_le_mul_left pNum (Nat.add_le_add_left hTailBound _)
      exact Nat.le_trans hUp hCert
  have hFullSat := nucleusKeepCount_satisfies_cutoff_1013 wsFull wsFull.sum pNum denom hFullNe
  exact ⟨nucleusKeepCount_unique_1013 wsFull wsFull.sum pNum denom _ k hFullSat hFullSatK,
         hTakeEq k hkLe⟩

/-- Theorem 4 (`#1013`): Certified pre-filtered nucleus slice preserves exact Leviathan
    rejection-sampling marginal identity (`leviathan_marginal_eq_target`). -/
theorem nucleus_prefilter_exact_rejection_input_1013
    (wsKept wsTail : List Nat) (pNum denom tailMassUpper pv qv Z : Nat)
    (hne : wsKept ≠ [])
    (hTailBound : wsTail.sum ≤ tailMassUpper)
    (hCert : nucleusPrefixMass wsKept (nucleusKeepCount wsKept wsKept.sum pNum denom) * denom ≥
      pNum * (wsKept.sum + tailMassUpper)) :
    (wsKept ++ wsTail).take (nucleusKeepCount (wsKept ++ wsTail) (wsKept ++ wsTail).sum pNum denom) =
      wsKept.take (nucleusKeepCount wsKept wsKept.sum pNum denom) ∧
    Nat.min pv qv * Z + Z * (pv - Nat.min pv qv) = pv * Z := by -- allow-unguarded: Nat.min_le_left pv qv
  rcases nucleusKeepCount_prefilter_invariant_1013 wsKept wsTail pNum denom tailMassUpper hne hTailBound hCert
    with ⟨hK, hTake⟩
  rw [hK]
  exact ⟨hTake, leviathan_marginal_eq_target pv qv Z⟩

-- LowRustIR guards for `spec_sampling.rs::truncated_distribution` (#1013)
def samplingPrefilterInclude1013 (vOrd cutoffOrd forceAll : Nat) : Bool :=
  decide (forceAll ≠ 0) || decide (cutoffOrd ≤ vOrd)

def irSamplingPrefilterInclude1013Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .or (.lt (.lit 0) (.var "force_all")) (.le (.var "cutoff_ord") (.var "v_ord"))

def irSamplingPrefilterInclude1013Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "sampling_prefilter_include_1013_ir"
    doc := "Exact #1013 prefilter inclusion guard (`force_all != 0 || v_ord >= cutoff_ord`)."
    params := [("v_ord", .u64), ("cutoff_ord", .u64), ("force_all", .u64)]
    body := .retBool irSamplingPrefilterInclude1013Expr }

def samplingPrefilterTailCount1013 (topK keptLen droppedLen : Nat) : Nat :=
  if topK = 0 then droppedLen
  else if topK ≤ keptLen then 0
  else Nat.min droppedLen (topK - keptLen)

def irSamplingPrefilterTailCount1013Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .ite (.eq (.var "top_k") (.lit 0))
    (.var "dropped_len")
    (.ite (.le (.var "top_k") (.var "kept_len"))
      (.lit 0)
      (.min (.var "dropped_len") (.satSub (.var "top_k") (.var "kept_len"))))

def irSamplingPrefilterTailCount1013Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "sampling_prefilter_tail_count_1013_ir"
    doc := "Exact #1013 upper-bound count of dropped finite tail candidates that could survive top_k."
    params := [("top_k", .u64), ("kept_len", .u64), ("dropped_len", .u64)]
    body := .retU64 irSamplingPrefilterTailCount1013Expr }

def samplingNucleusActive1013 (topPBits oneBits : Nat) : Bool :=
  decide (topPBits < oneBits)

def irSamplingNucleusActive1013Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .lt (.var "top_p_bits") (.var "one_bits")

def irSamplingNucleusActive1013Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "sampling_nucleus_active_1013_ir"
    doc := "Exact #1013 bit-ordered non-negative f64 guard (`top_p < 1.0`)."
    params := [("top_p_bits", .u64), ("one_bits", .u64)]
    body := .retBool irSamplingNucleusActive1013Expr }

def samplingNucleusStop1013 (cumBits topPBits : Nat) : Bool :=
  decide (topPBits ≤ cumBits)

def irSamplingNucleusStop1013Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .le (.var "top_p_bits") (.var "cum_bits")

def irSamplingNucleusStop1013Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "sampling_nucleus_stop_1013_ir"
    doc := "Exact #1013 bit-ordered non-negative f64 nucleus cutoff stop guard (`cum >= top_p`)."
    params := [("cum_bits", .u64), ("top_p_bits", .u64)]
    body := .retBool irSamplingNucleusStop1013Expr }

def samplingPrefilterNeedsRecompute1013 (droppedTail topPActive lowerCumBits topPBits : Nat) : Bool :=
  decide (0 < droppedTail) && decide (0 < topPActive) && decide (lowerCumBits < topPBits)

def irSamplingPrefilterNeedsRecompute1013Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .and (.and (.lt (.lit 0) (.var "dropped_tail")) (.lt (.lit 0) (.var "top_p_active")))
       (.lt (.var "lower_cum_bits") (.var "top_p_bits"))

def irSamplingPrefilterNeedsRecompute1013Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "sampling_prefilter_needs_recompute_1013_ir"
    doc := "Exact #1013 tail-exclusion invariance certificate check: true iff full-candidate recompute is required."
    params := [("dropped_tail", .u64), ("top_p_active", .u64), ("lower_cum_bits", .u64), ("top_p_bits", .u64)]
    body := .retBool irSamplingPrefilterNeedsRecompute1013Expr }

def samplingPositiveFiniteF64Bits1013 (bits maxFiniteBits : Nat) : Bool :=
  decide (0 < bits) && decide (bits ≤ maxFiniteBits)

def irSamplingPositiveFiniteF64Bits1013Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .and (.lt (.lit 0) (.var "bits")) (.le (.var "bits") (.var "max_finite_bits"))

def irSamplingPositiveFiniteF64Bits1013Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "sampling_positive_finite_f64_bits_1013_ir"
    doc := "Exact #1013 IEEE-754 f64 positive-finite bit guard (`0 < bits <= f64::MAX.to_bits()`)."
    params := [("bits", .u64), ("max_finite_bits", .u64)]
    body := .retBool irSamplingPositiveFiniteF64Bits1013Expr }

def specSamplingTopP1013Fns : List LeanSonic.Core.LowRustIR.FnDecl :=
  [ irSamplingPrefilterInclude1013Fn
  , irSamplingPrefilterTailCount1013Fn
  , irSamplingNucleusActive1013Fn
  , irSamplingNucleusStop1013Fn
  , irSamplingPrefilterNeedsRecompute1013Fn
  , irSamplingPositiveFiniteF64Bits1013Fn ]

theorem ir_sampling_topp_prefilter_1013_exact
    (vOrd cutoffOrd forceAll topK keptLen droppedLen topPBits oneBits cumBits
     droppedTail topPActive lowerCumBits bits maxFiniteBits : Nat) :
    let env : LeanSonic.Core.LowRustIR.Env :=
      { u64Val := fun s =>
          match s with
          | "v_ord" => vOrd | "cutoff_ord" => cutoffOrd | "force_all" => forceAll
          | "top_k" => topK | "kept_len" => keptLen | "dropped_len" => droppedLen
          | "top_p_bits" => topPBits | "one_bits" => oneBits | "cum_bits" => cumBits
          | "dropped_tail" => droppedTail | "top_p_active" => topPActive
          | "lower_cum_bits" => lowerCumBits | "bits" => bits | "max_finite_bits" => maxFiniteBits
          | _ => 0
        boolVal := fun _ => false }
    LeanSonic.Core.LowRustIR.evalBool env irSamplingPrefilterInclude1013Expr =
      samplingPrefilterInclude1013 vOrd cutoffOrd forceAll ∧
    LeanSonic.Core.LowRustIR.evalU64 env irSamplingPrefilterTailCount1013Expr =
      samplingPrefilterTailCount1013 topK keptLen droppedLen ∧
    LeanSonic.Core.LowRustIR.evalBool env irSamplingNucleusActive1013Expr =
      samplingNucleusActive1013 topPBits oneBits ∧
    LeanSonic.Core.LowRustIR.evalBool env irSamplingNucleusStop1013Expr =
      samplingNucleusStop1013 cumBits topPBits ∧
    LeanSonic.Core.LowRustIR.evalBool env irSamplingPrefilterNeedsRecompute1013Expr =
      samplingPrefilterNeedsRecompute1013 droppedTail topPActive lowerCumBits topPBits ∧
    LeanSonic.Core.LowRustIR.evalBool env irSamplingPositiveFiniteF64Bits1013Expr =
      samplingPositiveFiniteF64Bits1013 bits maxFiniteBits := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · simp [irSamplingPrefilterInclude1013Expr, samplingPrefilterInclude1013,
      LeanSonic.Core.HardwareAxioms.u64MaxNat, LeanSonic.Core.LowRustIR.evalU64,
      LeanSonic.Core.LowRustIR.evalBool]
    by_cases h : forceAll = 0
    · simp [h]
    · simp [h]; left; omega
  · simp [irSamplingPrefilterTailCount1013Expr, samplingPrefilterTailCount1013,
      LeanSonic.Core.HardwareAxioms.u64MaxNat, LeanSonic.Core.LowRustIR.evalU64,
      LeanSonic.Core.LowRustIR.evalBool]
  · simp [irSamplingNucleusActive1013Expr, samplingNucleusActive1013,
      LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool]
  · simp [irSamplingNucleusStop1013Expr, samplingNucleusStop1013,
      LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool]
  · simp [irSamplingPrefilterNeedsRecompute1013Expr, samplingPrefilterNeedsRecompute1013,
      LeanSonic.Core.HardwareAxioms.u64MaxNat, LeanSonic.Core.LowRustIR.evalU64,
      LeanSonic.Core.LowRustIR.evalBool]
  · simp [irSamplingPositiveFiniteF64Bits1013Expr, samplingPositiveFiniteF64Bits1013,
      LeanSonic.Core.HardwareAxioms.u64MaxNat, LeanSonic.Core.LowRustIR.evalU64,
      LeanSonic.Core.LowRustIR.evalBool]

-- ============================================================================
-- Issue #1020: Exact Dyadic-Rational Nucleus Cutoff & `top_p = 1.0` Full Support
-- ============================================================================

/-- Updated #1020 prefilter recompute predicate: recompute when `droppedTail > 0` AND
    either `top_p = 1.0` (`topPActive = 0`, all post-`top_k` positive weights must be retained)
    or the tail-mass lower bound does not clear `top_p` (`lowerCumBits < topPBits`). -/
def samplingPrefilterNeedsRecompute1020 (droppedTail topPActive lowerCumBits topPBits : Nat) : Bool :=
  decide (0 < droppedTail) && (decide (topPActive = 0) || decide (lowerCumBits < topPBits))

def irSamplingPrefilterNeedsRecompute1020Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .and (.lt (.lit 0) (.var "dropped_tail"))
       (.or (.eq (.var "top_p_active") (.lit 0)) (.lt (.var "lower_cum_bits") (.var "top_p_bits")))

def irSamplingPrefilterNeedsRecompute1020Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "sampling_prefilter_needs_recompute_1020_ir"
    doc := "Exact #1020 recompute guard: handles both top_p < 1 boundary and top_p = 1 full positive retention."
    params := [("dropped_tail", .u64), ("top_p_active", .u64), ("lower_cum_bits", .u64), ("top_p_bits", .u64)]
    body := .retBool irSamplingPrefilterNeedsRecompute1020Expr }

/-- Exact #1020 rounding-band straddle guard: returns true iff `[lowBits, highBits]` cannot
    certify both `prevHighBits < topPBits` and `curLowBits >= topPBits` (triggering exact
    common-integer-unit dyadic comparison matching Lean `nucleusKeepCount`). -/
def samplingNucleusBandUncertain1020 (keepCount prevHighBits curLowBits topPBits candsLen : Nat) : Bool :=
  (decide (1 < keepCount) && decide (topPBits ≤ prevHighBits)) ||
  (decide (keepCount < candsLen) && decide (curLowBits < topPBits))

def irSamplingNucleusBandUncertain1020Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .or (.and (.lt (.lit 1) (.var "keep_count")) (.le (.var "top_p_bits") (.var "prev_high_bits")))
      (.and (.lt (.var "keep_count") (.var "cands_len")) (.lt (.var "cur_low_bits") (.var "top_p_bits")))

def irSamplingNucleusBandUncertain1020Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "sampling_nucleus_band_uncertain_1020_ir"
    doc := "Exact #1020 guard triggering common-integer-unit dyadic nucleus comparison whenever f64 rounding straddles top_p."
    params := [("keep_count", .u64), ("prev_high_bits", .u64), ("cur_low_bits", .u64), ("top_p_bits", .u64), ("cands_len", .u64)]
    body := .retBool irSamplingNucleusBandUncertain1020Expr }

/-- Exact #1020 initial pass selector: skip prefilter immediately when `top_p = 1.0` and `top_k = 0`. -/
def samplingInitialForceAll1020 (topPBits oneBits topK : Nat) : Nat :=
  if topPBits < oneBits then 0 else if topK = 0 then 1 else 0

def irSamplingInitialForceAll1020Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .ite (.lt (.var "top_p_bits") (.var "one_bits")) (.lit 0)
    (.ite (.eq (.var "top_k") (.lit 0)) (.lit 1) (.lit 0))

def irSamplingInitialForceAll1020Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "sampling_initial_force_all_1020_ir"
    doc := "Exact #1020 initial force_all flag (1 when top_p=1 and top_k=0 so all positive weights are kept in one pass)."
    params := [("top_p_bits", .u64), ("one_bits", .u64), ("top_k", .u64)]
    body := .retU64 irSamplingInitialForceAll1020Expr }

private theorem list_sum_replicate_nat (n x : Nat) : (List.replicate n x).sum = n * x := by
  induction n with
  | zero => simp
  | succ k ih =>
      simp only [List.replicate_succ, List.sum_cons, ih, Nat.succ_mul]
      omega

/-- Exact #1020 witness theorem: `6` weights of `1.0` + `1024` weights of `exp(-36)`
    at `top_p = 1/2` MUST keep `4` candidates (never `3` from descending f64 absorption). -/
theorem nucleus_keep_count_1020_six_plus_1024_tail_eq_4 :
    let w0 := 5070602400912917605986812821504
    let wt := 1176137803200537
    let ws := List.replicate 6 w0 ++ List.replicate 1024 wt
    nucleusKeepCount ws ws.sum 1 2 = 4 := by
  intro w0 wt ws
  have hSum : ws.sum = 6 * w0 + 1024 * wt := by
    dsimp only [ws]; rw [List.sum_append, list_sum_replicate_nat, list_sum_replicate_nat]
  have hLen : ws.length = 6 + 1024 := by
    dsimp only [ws]; rw [List.length_append, List.length_replicate, List.length_replicate]
  have hNe : ws ≠ [] := by
    intro hNil; have : ws.length = 0 := by simp [hNil]
    omega
  have hSat := nucleusKeepCount_satisfies_cutoff_1013 ws ws.sum 1 2 hNe
  have h4 : nucleusSatisfiesCutoff ws ws.sum 1 2 4 := by
    refine ⟨by omega, by omega, ?_, Or.inl ?_⟩
    · intro j hj1 hjlt
      have hTake : ws.take j = List.replicate j w0 := by
        dsimp only [ws]
        rw [List.take_append_of_le_length (by rw [List.length_replicate]; omega),
            List.take_replicate, Nat.min_eq_left (by omega : j ≤ 6)]
      rw [nucleusPrefixMass, hTake, list_sum_replicate_nat, hSum]
      dsimp only [w0, wt]; omega
    · have hTake4 : ws.take 4 = List.replicate 4 w0 := by
        dsimp only [ws]
        rw [List.take_append_of_le_length (by rw [List.length_replicate]; omega),
            List.take_replicate, Nat.min_eq_left (by omega : 4 ≤ 6)]
      rw [nucleusPrefixMass, hTake4, list_sum_replicate_nat, hSum]
      dsimp only [w0, wt]; omega
  exact nucleusKeepCount_unique_1013 ws ws.sum 1 2 _ 4 hSat h4

/-- When `pNum = denom` (`top_p = 1.0`) and every weight in `ws` is strictly positive (`> 0`),
    the unique exact nucleus cutoff keeps ALL `ws.length` candidates (`#1020`). -/
theorem nucleus_keep_count_top_p_one_keeps_all_1020 (ws : List Nat) (denom : Nat)
    (hne : ws ≠ []) (hDen : 0 < denom) (hPos : ∀ w, w ∈ ws → 0 < w) :
    nucleusKeepCount ws ws.sum denom denom = ws.length := by
  have hSat := nucleusKeepCount_satisfies_cutoff_1013 ws ws.sum denom denom hne
  have hAll : nucleusSatisfiesCutoff ws ws.sum denom denom ws.length := by
    refine ⟨?_, Nat.le_refl _, ?_, Or.inr rfl⟩
    · cases ws with
      | nil => exact False.elim (hne rfl)
      | cons _ _ => simp
    · intro j hj1 hjlt
      have hSplit : ws = ws.take j ++ ws.drop j := (List.take_append_drop j ws).symm
      have hDropNe : ws.drop j ≠ [] := by
        intro hNil
        have hLen : (ws.drop j).length = 0 := by simp [hNil]
        simp only [List.length_drop] at hLen; omega
      have hDropPos : 0 < (ws.drop j).sum := by
        cases hD : ws.drop j with
        | nil => exact False.elim (hDropNe hD)
        | cons x xs =>
            have hxMem : x ∈ ws := by
              rw [hSplit]; exact List.mem_append_right _ (by rw [hD]; exact List.mem_cons_self ..)
            have hxPos := hPos x hxMem
            simp; omega
      have hSumEq : ws.sum = nucleusPrefixMass ws j + (ws.drop j).sum := by
        unfold nucleusPrefixMass; rw [← List.sum_append, List.take_append_drop]
      rw [hSumEq, Nat.mul_comm denom, Nat.add_mul]
      have hMulPos : 0 < (ws.drop j).sum * denom := Nat.mul_pos hDropPos hDen
      omega
  exact nucleusKeepCount_unique_1013 ws ws.sum denom denom _ ws.length hSat hAll

-- ============================================================================
-- Issue #1021: Exact Tree Sampling Child-Acceptance & Cursor Transition SSOT
-- ============================================================================

/-- Formal tree-verify single-step result (`#1021`): tracks emitted token, the exact source node
    of that token (if accepted from a child), next cursor node, and updated accepted draft count. -/
structure TreeStepOut1021 where
  emittedToken : Nat
  acceptedChild : Option Nat
  nextNode : Nat
  nextDrafts : Nat
  deriving DecidableEq, Repr

/-- Pure Lean transition for one depth of `verify_exact_tree_traversal` (`#1021`).
    When child slot `some ci` (`ci < children.length`) is accepted, the emitted token is read
    from `children[ci]` AND `nextNode` advances to the EXACT SAME `children[ci]`. -/
def treeVerifyStep1021 (nodeToken : Nat → Nat) (curNode : Nat) (children : List Nat)
    (acceptedSlot : Option Nat) (fallbackToken : Nat) (acceptedDrafts : Nat) : TreeStepOut1021 :=
  match acceptedSlot with
  | some ci =>
      match children[ci]? with
      | some hitChild =>
          { emittedToken := nodeToken hitChild
            acceptedChild := some hitChild
            nextNode := hitChild
            nextDrafts := acceptedDrafts + 1 }
      | none =>
          { emittedToken := fallbackToken
            acceptedChild := none
            nextNode := curNode
            nextDrafts := acceptedDrafts }
  | none =>
      { emittedToken := fallbackToken
        acceptedChild := none
        nextNode := curNode
        nextDrafts := acceptedDrafts }

/-- Theorem (`#1021`): Whenever a valid sibling slot `ci < children.length` is accepted,
    the adopted child is a direct child of `curNode` (`hitChild ∈ children`), the emitted token
    is read from `hitChild`, `nextNode = hitChild` (same source and destination node), and
    `nextDrafts = acceptedDrafts + 1`. -/
theorem treeVerifyStep_child_membership_and_same_source_1021
    (nodeToken : Nat → Nat) (curNode ci fallbackToken acceptedDrafts : Nat)
    (children : List Nat) (hCi : ci < children.length) :
    let out := treeVerifyStep1021 nodeToken curNode children (some ci) fallbackToken acceptedDrafts
    let hitChild := children[ci]
    hitChild ∈ children ∧
    out.acceptedChild = some hitChild ∧
    out.nextNode = hitChild ∧
    out.emittedToken = nodeToken out.nextNode ∧
    out.nextDrafts = acceptedDrafts + 1 := by
  have hGet : children[ci]? = some children[ci] := List.getElem?_eq_getElem hCi
  simp [treeVerifyStep1021, hGet]

/-- Concrete witness (`#1021`): Root `2` with children `[1, 2]` (tokens `0`, `1`).
    Accepting the 2nd child (`slot = 1`) moves to node `2` (NOT `children[0] = 1`),
    emitting `[1, 2]` with `accepted_node_idx = 2, accepted_drafts = 1`. -/
theorem treeVerifyStep_1021_second_sibling_witness :
    let nodeTok := fun n => if n = 1 then 0 else if n = 2 then 1 else 2
    let step1 := treeVerifyStep1021 nodeTok 0 [1, 2] (some 1) 0 0
    let step2 := treeVerifyStep1021 nodeTok step1.nextNode [] none 2 step1.nextDrafts
    [step1.emittedToken, step2.emittedToken] = [1, 2] ∧
    step2.nextNode = 2 ∧ step2.nextDrafts = 1 ∧ step1.nextNode ≠ 1 := by
  decide

-- LowRustIR guards & transition selectors for `verify_exact_tree_traversal` (#1021)
def treeHasChildren1021 (childrenLen : Nat) : Bool := decide (0 < childrenLen)
def irTreeHasChildren1021Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .lt (.lit 0) (.var "children_len")
def irTreeHasChildren1021Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "tree_has_children_1021_ir"
    doc := "Exact #1021 guard: true iff current tree node has at least one child."
    params := [("children_len", .u64)]
    body := .retBool irTreeHasChildren1021Expr }

def treeChildTokenMatches1021 (childTok targetTok : Nat) : Bool := decide (childTok = targetTok)
def irTreeChildTokenMatches1021Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .eq (.var "child_tok") (.var "target_tok")
def irTreeChildTokenMatches1021Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "tree_child_token_matches_1021_ir"
    doc := "Exact #1021 guard: true iff candidate token equals target/draft token."
    params := [("child_tok", .u64), ("target_tok", .u64)]
    body := .retBool irTreeChildTokenMatches1021Expr }

def treeStochasticAccept1021 (uBits pBits : Nat) : Bool := decide (uBits < pBits)
def irTreeStochasticAccept1021Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .lt (.var "u_bits") (.var "p_bits")
def irTreeStochasticAccept1021Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "tree_stochastic_accept_1021_ir"
    doc := "Exact #1021 bit-ordered non-negative f64 sibling acceptance guard (`u_acc < p_d`)."
    params := [("u_bits", .u64), ("p_bits", .u64)]
    body := .retBool irTreeStochasticAccept1021Expr }

def treeStepAccepted1021 (acceptedSlotPlus1 : Nat) : Bool := decide (0 < acceptedSlotPlus1)
def irTreeStepAccepted1021Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .lt (.lit 0) (.var "accepted_slot_plus1")
def irTreeStepAccepted1021Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "tree_step_accepted_1021_ir"
    doc := "Exact #1021 guard: true iff a child sibling slot was accepted."
    params := [("accepted_slot_plus1", .u64)]
    body := .retBool irTreeStepAccepted1021Expr }

def treeStepChildSlot1021 (acceptedSlotPlus1 : Nat) : Nat := acceptedSlotPlus1 - 1
def irTreeStepChildSlot1021Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .satSub (.var "accepted_slot_plus1") (.lit 1)
def irTreeStepChildSlot1021Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "tree_step_child_slot_1021_ir"
    doc := "Exact #1021 accepted child slot index (`accepted_slot_plus1 - 1`)."
    params := [("accepted_slot_plus1", .u64)]
    body := .retU64 irTreeStepChildSlot1021Expr }

def treeStepNextNode1021 (curNode hitChild acceptedSlotPlus1 : Nat) : Nat :=
  if 0 < acceptedSlotPlus1 then hitChild else curNode
def irTreeStepNextNode1021Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .ite (.lt (.lit 0) (.var "accepted_slot_plus1")) (.var "hit_child") (.var "cur_node")
def irTreeStepNextNode1021Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "tree_step_next_node_1021_ir"
    doc := "Exact #1021 next tree cursor node transition (advances to accepted hit_child)."
    params := [("cur_node", .u64), ("hit_child", .u64), ("accepted_slot_plus1", .u64)]
    body := .retU64 irTreeStepNextNode1021Expr }

def treeStepNextDrafts1021 (acceptedDrafts acceptedSlotPlus1 : Nat) : Nat :=
  if 0 < acceptedSlotPlus1 then LeanSonic.Core.HardwareAxioms.satAdd64 acceptedDrafts 1 else acceptedDrafts
def irTreeStepNextDrafts1021Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .ite (.lt (.lit 0) (.var "accepted_slot_plus1")) (.satAdd (.var "accepted_drafts") (.lit 1)) (.var "accepted_drafts")
def irTreeStepNextDrafts1021Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "tree_step_next_drafts_1021_ir"
    doc := "Exact #1021 accepted draft counter transition."
    params := [("accepted_drafts", .u64), ("accepted_slot_plus1", .u64)]
    body := .retU64 irTreeStepNextDrafts1021Expr }

def specSampling1020And1021Fns : List LeanSonic.Core.LowRustIR.FnDecl :=
  [ irSamplingPrefilterNeedsRecompute1020Fn
  , irSamplingNucleusBandUncertain1020Fn
  , irSamplingInitialForceAll1020Fn
  , irTreeHasChildren1021Fn
  , irTreeChildTokenMatches1021Fn
  , irTreeStochasticAccept1021Fn
  , irTreeStepAccepted1021Fn
  , irTreeStepChildSlot1021Fn
  , irTreeStepNextNode1021Fn
  , irTreeStepNextDrafts1021Fn ]

theorem ir_sampling_1020_1021_exact
    (droppedTail topPActive lowerCumBits topPBits oneBits topK keepCount prevHighBits curLowBits
     candsLen childrenLen childTok targetTok uBits pBits acceptedSlotPlus1 curNode hitChild acceptedDrafts : Nat) :
    let env : LeanSonic.Core.LowRustIR.Env :=
      { u64Val := fun s =>
          match s with
          | "dropped_tail" => droppedTail | "top_p_active" => topPActive
          | "lower_cum_bits" => lowerCumBits | "top_p_bits" => topPBits
          | "one_bits" => oneBits | "top_k" => topK
          | "keep_count" => keepCount | "prev_high_bits" => prevHighBits
          | "cur_low_bits" => curLowBits | "cands_len" => candsLen
          | "children_len" => childrenLen | "child_tok" => childTok | "target_tok" => targetTok
          | "u_bits" => uBits | "p_bits" => pBits
          | "accepted_slot_plus1" => acceptedSlotPlus1 | "cur_node" => curNode
          | "hit_child" => hitChild | "accepted_drafts" => acceptedDrafts | _ => 0
        boolVal := fun _ => false }
    LeanSonic.Core.LowRustIR.evalBool env irSamplingPrefilterNeedsRecompute1020Expr =
      samplingPrefilterNeedsRecompute1020 droppedTail topPActive lowerCumBits topPBits ∧
    LeanSonic.Core.LowRustIR.evalBool env irSamplingNucleusBandUncertain1020Expr =
      samplingNucleusBandUncertain1020 keepCount prevHighBits curLowBits topPBits candsLen ∧
    LeanSonic.Core.LowRustIR.evalU64 env irSamplingInitialForceAll1020Expr =
      samplingInitialForceAll1020 topPBits oneBits topK ∧
    LeanSonic.Core.LowRustIR.evalBool env irTreeHasChildren1021Expr = treeHasChildren1021 childrenLen ∧
    LeanSonic.Core.LowRustIR.evalBool env irTreeChildTokenMatches1021Expr = treeChildTokenMatches1021 childTok targetTok ∧
    LeanSonic.Core.LowRustIR.evalBool env irTreeStochasticAccept1021Expr = treeStochasticAccept1021 uBits pBits ∧
    LeanSonic.Core.LowRustIR.evalBool env irTreeStepAccepted1021Expr = treeStepAccepted1021 acceptedSlotPlus1 ∧
    LeanSonic.Core.LowRustIR.evalU64 env irTreeStepChildSlot1021Expr = treeStepChildSlot1021 acceptedSlotPlus1 ∧
    LeanSonic.Core.LowRustIR.evalU64 env irTreeStepNextNode1021Expr =
      treeStepNextNode1021 curNode hitChild acceptedSlotPlus1 ∧
    LeanSonic.Core.LowRustIR.evalU64 env irTreeStepNextDrafts1021Expr =
      treeStepNextDrafts1021 acceptedDrafts acceptedSlotPlus1 := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
    simp [irSamplingPrefilterNeedsRecompute1020Expr, samplingPrefilterNeedsRecompute1020,
      irSamplingNucleusBandUncertain1020Expr, samplingNucleusBandUncertain1020,
      irSamplingInitialForceAll1020Expr, samplingInitialForceAll1020,
      irTreeHasChildren1021Expr, treeHasChildren1021,
      irTreeChildTokenMatches1021Expr, treeChildTokenMatches1021,
      irTreeStochasticAccept1021Expr, treeStochasticAccept1021,
      irTreeStepAccepted1021Expr, treeStepAccepted1021,
      irTreeStepChildSlot1021Expr, treeStepChildSlot1021,
      irTreeStepNextNode1021Expr, treeStepNextNode1021,
      irTreeStepNextDrafts1021Expr, treeStepNextDrafts1021,
      LeanSonic.Core.HardwareAxioms.u64MaxNat, LeanSonic.Core.LowRustIR.evalU64,
      LeanSonic.Core.LowRustIR.evalBool]

-- ============================================================================
-- Issue #1030: Final Exact-Keep Tail-Exclusion Certificate Alignment
-- ============================================================================

/-- Exact #1030 guard: when dropped tail candidates remain (`droppedTail > 0`) and exact dyadic
    re-evaluation changes the keep count (`exactKeep ≠ approxKeep`), the prefilter lower bound
    computed at `approxKeep` no longer certifies `hCert` at `exactKeep`, so full recompute is
    required. -/
def samplingExactKeepNeedsTailRecheck1030 (droppedTail exactKeep approxKeep : Nat) : Bool :=
  decide (0 < droppedTail) && decide (exactKeep ≠ approxKeep)

def irSamplingExactKeepNeedsTailRecheck1030Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .and (.lt (.lit 0) (.var "dropped_tail"))
       (.not (.eq (.var "exact_keep") (.var "approx_keep")))

def irSamplingExactKeepNeedsTailRecheck1030Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "sampling_exact_keep_needs_tail_recheck_1030_ir"
    doc := "Exact #1030 guard: true iff dropped_tail > 0 and exact_keep != approx_keep, requiring full recompute."
    params := [("dropped_tail", .u64), ("exact_keep", .u64), ("approx_keep", .u64)]
    body := .retBool irSamplingExactKeepNeedsTailRecheck1030Expr }

def specSampling1030Fns : List LeanSonic.Core.LowRustIR.FnDecl :=
  [ irSamplingExactKeepNeedsTailRecheck1030Fn ]

/-- Theorem 1 (`#1030`): Soundness of aligning the prefilter lower-bound certificate with the
    final exact keep count. Whenever `samplingExactKeepNeedsTailRecheck1030` is `false`
    (either no finite tail was dropped, or `exactKeep = approxKeep` so `hApproxCert` applies
    verbatim at `exactKeep`), the prefiltered exact keep count equals the full-vocabulary
    exact keep count and preserves the exact kept slice. -/
theorem nucleusKeepCount_certified_by_approx_and_tail_recheck_1030
    (wsKept wsTail : List Nat) (pNum denom tailMassUpper droppedTail approxKeep : Nat)
    (hne : wsKept ≠ [])
    (hTailBound : wsTail.sum ≤ tailMassUpper)
    (hNoTail : droppedTail = 0 → wsTail = [])
    (hApproxCert :
      droppedTail = 0 ∨
      nucleusPrefixMass wsKept approxKeep * denom ≥ pNum * (wsKept.sum + tailMassUpper))
    (hNoRecheck :
      samplingExactKeepNeedsTailRecheck1030
        droppedTail (nucleusKeepCount wsKept wsKept.sum pNum denom) approxKeep = false) :
    let wsFull := wsKept ++ wsTail
    let exactKeep := nucleusKeepCount wsKept wsKept.sum pNum denom
    nucleusKeepCount wsFull wsFull.sum pNum denom = exactKeep ∧
    wsFull.take exactKeep = wsKept.take exactKeep := by
  intro wsFull exactKeep
  by_cases hDrop : droppedTail = 0
  · have hNil : wsTail = [] := hNoTail hDrop
    have hFullEq : wsFull = wsKept := by simp [wsFull, hNil]
    simp [hFullEq, exactKeep]
  · have hDropPos : 0 < droppedTail := Nat.pos_of_ne_zero hDrop
    have hEqKeep : exactKeep = approxKeep := by
      unfold samplingExactKeepNeedsTailRecheck1030 at hNoRecheck
      have hDecPos : decide (0 < droppedTail) = true := decide_eq_true hDropPos
      simp only [hDecPos, Bool.true_and, decide_eq_false_iff_not, Classical.not_not] at hNoRecheck
      exact hNoRecheck
    have hCert :
        nucleusPrefixMass wsKept exactKeep * denom ≥ pNum * (wsKept.sum + tailMassUpper) := by
      rcases hApproxCert with h0 | hC
      · exact False.elim (hDrop h0)
      · rwa [hEqKeep]
    exact nucleusKeepCount_prefilter_invariant_1013 wsKept wsTail pNum denom tailMassUpper
      hne hTailBound hCert

/-- Helper for the `#1030` 2^-81 scaled witness list (`1 + 65 + 2 = 68` kept weights). -/
def nucleus1030FilteredWeights : List Nat :=
  [2417851639229258349412352] ++
  List.replicate 65 1956543480781817195266048 ++
  [461307933075352340922368, 225372049806750496]

private theorem nucleus1030_filtered_sum :
    nucleus1030FilteredWeights.sum =
      2417851639229258349412352 + 65 * 1956543480781817195266048 +
      461307933075352340922368 + 225372049806750496 := by
  unfold nucleus1030FilteredWeights
  rw [List.sum_append, List.sum_append, list_sum_replicate_nat]
  simp only [List.sum_cons, List.sum_nil]
  omega

private theorem nucleus1030_filtered_take (j : Nat) (hj1 : 1 ≤ j) (hj66 : j ≤ 66) :
    nucleusPrefixMass nucleus1030FilteredWeights j =
      2417851639229258349412352 + (j - 1) * 1956543480781817195266048 := by
  unfold nucleusPrefixMass nucleus1030FilteredWeights
  have h1 : ([2417851639229258349412352] ++ List.replicate 65 1956543480781817195266048).length = 66 := by
    simp
  rw [List.take_append_of_le_length (by omega)]
  cases j with
  | zero => omega
  | succ k =>
      simp only [List.cons_append, List.nil_append, List.take_succ_cons, List.take_replicate,
        List.sum_cons, list_sum_replicate_nat, Nat.add_sub_cancel]
      have hMin : min k 65 = k := Nat.min_eq_left (by omega)
      rw [hMin]

/-- Theorem 2 (`#1030`): Concrete 2^-81 witness proving that checking `hCert` at the approximate
    keep count `34` is insufficient when exact dyadic evaluation shrinks the filtered keep count
    to `33`: full vocabulary requires `34`, `34` clears `allW.sum`, `33` does NOT, and the
    `#1030` guard flags recomputation (`true`). -/
theorem nucleus_keep_count_1030_shrink_34_to_33_witness :
    let filtered := nucleus1030FilteredWeights
    let allW := filtered ++ [1833350616018171]
    nucleusKeepCount filtered filtered.sum 1 2 = 33 ∧
    nucleusKeepCount allW allW.sum 1 2 = 34 ∧
    nucleusPrefixMass filtered 34 * 2 ≥ allW.sum ∧
    ¬ (nucleusPrefixMass filtered 33 * 2 ≥ allW.sum) ∧
    samplingExactKeepNeedsTailRecheck1030 1 33 34 = true := by
  intro filtered allW
  have hLenF : filtered.length = 68 := by simp [filtered, nucleus1030FilteredWeights]
  have hSumF : filtered.sum =
      2417851639229258349412352 + 65 * 1956543480781817195266048 +
      461307933075352340922368 + 225372049806750496 := nucleus1030_filtered_sum
  have hSumAll : allW.sum = filtered.sum + 1833350616018171 := by simp [allW]
  have hPm33 : nucleusPrefixMass filtered 33 =
      2417851639229258349412352 + 32 * 1956543480781817195266048 :=
    nucleus1030_filtered_take 33 (by omega) (by omega)
  have hPm34 : nucleusPrefixMass filtered 34 =
      2417851639229258349412352 + 33 * 1956543480781817195266048 :=
    nucleus1030_filtered_take 34 (by omega) (by omega)
  have hFNe : filtered ≠ [] := by intro h; rw [h] at hLenF; simp at hLenF
  have hAllNe : allW ≠ [] := by intro h; exact hFNe (List.append_eq_nil_iff.mp h).1
  have hK33 : nucleusKeepCount filtered filtered.sum 1 2 = 33 := by
    have hSat := nucleusKeepCount_satisfies_cutoff_1013 filtered filtered.sum 1 2 hFNe
    refine nucleusKeepCount_unique_1013 filtered filtered.sum 1 2 _ 33 hSat
      ⟨by omega, by omega, ?_, Or.inl (by omega)⟩
    intro j hj1 hjlt
    rw [nucleus1030_filtered_take j hj1 (by omega)]
    omega
  have hK34 : nucleusKeepCount allW allW.sum 1 2 = 34 := by
    have hSat := nucleusKeepCount_satisfies_cutoff_1013 allW allW.sum 1 2 hAllNe
    have hLenA : allW.length = 69 := by simp [allW, hLenF]
    have hPmAll : ∀ j, j ≤ 66 → nucleusPrefixMass allW j = nucleusPrefixMass filtered j := by
      intro j hj
      simp only [nucleusPrefixMass, allW, List.take_append_of_le_length (by omega : j ≤ filtered.length)]
    refine nucleusKeepCount_unique_1013 allW allW.sum 1 2 _ 34 hSat
      ⟨by omega, by omega, ?_, Or.inl (by rw [hPmAll 34 (by omega)]; omega)⟩
    intro j hj1 hjlt
    rw [hPmAll j (by omega), nucleus1030_filtered_take j hj1 (by omega)]
    omega
  refine ⟨hK33, hK34, by omega, by omega, by decide⟩

/-- Theorem 3 (`#1030`): `LowRustIR` equivalence for `sampling_exact_keep_needs_tail_recheck_1030_ir`. -/
theorem ir_sampling_1030_exact (droppedTail exactKeep approxKeep : Nat) :
    let env : LeanSonic.Core.LowRustIR.Env :=
      { u64Val := fun s =>
          match s with
          | "dropped_tail" => droppedTail
          | "exact_keep" => exactKeep
          | "approx_keep" => approxKeep
          | _ => 0
        boolVal := fun _ => false }
    LeanSonic.Core.LowRustIR.evalBool env irSamplingExactKeepNeedsTailRecheck1030Expr =
      samplingExactKeepNeedsTailRecheck1030 droppedTail exactKeep approxKeep := by
  simp [irSamplingExactKeepNeedsTailRecheck1030Expr, samplingExactKeepNeedsTailRecheck1030,
    LeanSonic.Core.HardwareAxioms.u64MaxNat, LeanSonic.Core.LowRustIR.evalU64,
    LeanSonic.Core.LowRustIR.evalBool]


end LeanSonic.Proofs
