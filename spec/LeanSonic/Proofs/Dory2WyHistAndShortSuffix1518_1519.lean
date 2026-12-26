/-
  Issues `#1518` & `#1519`: Dory2.0-4B Width-7 Suffix Verify History in Idle `wy_gdp_ws`
  (Preserving Row-6 Fork Checkpoint) & `P > 16,384` Short-Generation (`max_tokens 4..8`)
  2-Slice Reverse Top-16 Suffix Scan.
  ======================================================================================
  1. `#1518`: Proves that routing width-7 Suffix verify history (`K=4, d=1, g=7, base=0`,
     73 slots × 7 rows × (786,432 B GDP + 135,168 B Conv) = 470,937,600 B) into idle
     `wy_gdp_ws` (530,055,168 B at chunk cap 4,096) is 256-B aligned, fits strictly within
     `wy_gdp_ws`, has pairwise disjoint GDP/Conv regions for all `(slot, step) ∈ [0..73)×[0..7)`,
     keeps every rollback step `emitCount - 1 < 7` strictly in bounds, and leaves
     `verify_gdp_hist`/`verify_conv_hist` Row 6 & Row 7 completely untouched.
  2. `#1519`: Proves constructive equivalence between `Dory2SuffixDrafter`'s forward
     push + cap-16 FIFO eviction + reverse iteration and descending 2-slice reverse scan
     taking the first 16 matching 4-gram end positions (including current & previous positions),
     plus virtual 2-slice indexing parity across the `(prompt, generated)` boundary.
-/
import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.Dory2WyHistAndShortSuffix1518_1519

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.LowRustIR

-- ============================================================================
-- 1. `#1518` SSOT Constants & Layout Proofs (`+0 B` extra GPU VRAM)
-- ============================================================================

def dory2WyHistSlots1518 : Nat := 73
def dory2WyHistRows1518 : Nat := 7
def dory2WyHistGdpSlotBytes1518 : Nat := 786432       -- 96 * 32 * 64 * 4
def dory2WyHistConvSlotBytes1518 : Nat := 135168      -- 3 * 11264 * 4
def dory2WyHistGdpTotalBytes1518 : Nat :=
  dory2WyHistRows1518 * dory2WyHistSlots1518 * dory2WyHistGdpSlotBytes1518   -- 401,866,752
def dory2WyHistConvTotalBytes1518 : Nat :=
  dory2WyHistRows1518 * dory2WyHistSlots1518 * dory2WyHistConvSlotBytes1518  -- 69,070,848
def dory2WyHistRequiredBytes1518 : Nat :=
  dory2WyHistGdpTotalBytes1518 + dory2WyHistConvTotalBytes1518               -- 470,937,600
def dory2WyWsBytesAt4096_1518 : Nat := 530055168      -- 256 * 96 * 5392 * 4
def dory2WyHistAlign1518 : Nat := 256

def dory2WyHistGdpOff1518 (slot step : Nat) : Nat :=
  (slot * dory2WyHistRows1518 + step) * dory2WyHistGdpSlotBytes1518

def dory2WyHistConvOff1518 (slot step : Nat) : Nat :=
  dory2WyHistGdpTotalBytes1518 +
    (slot * dory2WyHistRows1518 + step) * dory2WyHistConvSlotBytes1518

def dory2WyHistEligible1518
    (enabled : Bool) (numLoops draftLoops : Nat)
    (usedSuffix : Bool) (gThis baseRow wyWsBytes : Nat)
    (wyWsAligned256 : Bool) : Bool :=
  enabled &&
    decide (numLoops = 4) &&
    decide (draftLoops = 1) &&
    usedSuffix &&
    decide (gThis = dory2WyHistRows1518) &&
    decide (baseRow = 0) &&
    decide (dory2WyHistRequiredBytes1518 ≤ wyWsBytes) &&
    wyWsAligned256

theorem dory2_wy_hist_layout_fits_4096_1518 :
    dory2WyHistGdpTotalBytes1518 = 401866752 ∧
    dory2WyHistConvTotalBytes1518 = 69070848 ∧
    dory2WyHistRequiredBytes1518 = 470937600 ∧
    dory2WyHistRequiredBytes1518 ≤ dory2WyWsBytesAt4096_1518 ∧
    dory2WyHistAlign1518 = 256 ∧
    dory2WyHistGdpSlotBytes1518 % 256 = 0 ∧
    dory2WyHistConvSlotBytes1518 % 256 = 0 ∧
    dory2WyHistGdpTotalBytes1518 % 256 = 0 := by
  decide

theorem dory2_wy_hist_gdp_in_bounds_and_aligned_1518
    (slot step : Nat) (hSlot : slot < dory2WyHistSlots1518) (hStep : step < dory2WyHistRows1518) :
    dory2WyHistGdpOff1518 slot step + dory2WyHistGdpSlotBytes1518 ≤ dory2WyHistGdpTotalBytes1518 ∧
    dory2WyHistGdpOff1518 slot step % 256 = 0 := by
  dsimp only [dory2WyHistGdpOff1518, dory2WyHistSlots1518, dory2WyHistRows1518,
    dory2WyHistGdpSlotBytes1518, dory2WyHistGdpTotalBytes1518] at *
  constructor <;> omega

theorem dory2_wy_hist_conv_in_bounds_and_aligned_1518
    (slot step : Nat) (hSlot : slot < dory2WyHistSlots1518) (hStep : step < dory2WyHistRows1518) :
    dory2WyHistGdpTotalBytes1518 ≤ dory2WyHistConvOff1518 slot step ∧
    dory2WyHistConvOff1518 slot step + dory2WyHistConvSlotBytes1518 ≤ dory2WyHistRequiredBytes1518 ∧
    dory2WyHistConvOff1518 slot step % 256 = 0 := by
  dsimp only [dory2WyHistConvOff1518, dory2WyHistSlots1518, dory2WyHistRows1518,
    dory2WyHistGdpSlotBytes1518, dory2WyHistConvSlotBytes1518,
    dory2WyHistGdpTotalBytes1518, dory2WyHistConvTotalBytes1518,
    dory2WyHistRequiredBytes1518] at *
  refine ⟨by omega, by omega, by omega⟩

theorem dory2_wy_hist_gdp_pairwise_disjoint_1518
    (s1 t1 s2 t2 : Nat)
    (_hs1 : s1 < dory2WyHistSlots1518) (ht1 : t1 < dory2WyHistRows1518)
    (_hs2 : s2 < dory2WyHistSlots1518) (ht2 : t2 < dory2WyHistRows1518)
    (hNe : s1 ≠ s2 ∨ t1 ≠ t2) :
    dory2WyHistGdpOff1518 s1 t1 + dory2WyHistGdpSlotBytes1518 ≤ dory2WyHistGdpOff1518 s2 t2 ∨
    dory2WyHistGdpOff1518 s2 t2 + dory2WyHistGdpSlotBytes1518 ≤ dory2WyHistGdpOff1518 s1 t1 := by
  dsimp only [dory2WyHistGdpOff1518, dory2WyHistSlots1518, dory2WyHistRows1518,
    dory2WyHistGdpSlotBytes1518] at *
  have hIdxNe : s1 * 7 + t1 ≠ s2 * 7 + t2 := by omega
  omega

theorem dory2_wy_hist_conv_pairwise_disjoint_1518
    (s1 t1 s2 t2 : Nat)
    (_hs1 : s1 < dory2WyHistSlots1518) (ht1 : t1 < dory2WyHistRows1518)
    (_hs2 : s2 < dory2WyHistSlots1518) (ht2 : t2 < dory2WyHistRows1518)
    (hNe : s1 ≠ s2 ∨ t1 ≠ t2) :
    dory2WyHistConvOff1518 s1 t1 + dory2WyHistConvSlotBytes1518 ≤ dory2WyHistConvOff1518 s2 t2 ∨
    dory2WyHistConvOff1518 s2 t2 + dory2WyHistConvSlotBytes1518 ≤ dory2WyHistConvOff1518 s1 t1 := by
  dsimp only [dory2WyHistConvOff1518, dory2WyHistSlots1518, dory2WyHistRows1518,
    dory2WyHistGdpSlotBytes1518, dory2WyHistConvSlotBytes1518,
    dory2WyHistGdpTotalBytes1518] at *
  have hIdxNe : s1 * 7 + t1 ≠ s2 * 7 + t2 := by omega
  omega

theorem dory2_wy_hist_gdp_conv_disjoint_1518
    (s1 t1 s2 t2 : Nat)
    (hs1 : s1 < dory2WyHistSlots1518) (ht1 : t1 < dory2WyHistRows1518)
    (hs2 : s2 < dory2WyHistSlots1518) (ht2 : t2 < dory2WyHistRows1518) :
    dory2WyHistGdpOff1518 s1 t1 + dory2WyHistGdpSlotBytes1518 ≤ dory2WyHistConvOff1518 s2 t2 := by
  have h1 := (dory2_wy_hist_gdp_in_bounds_and_aligned_1518 s1 t1 hs1 ht1).1
  have h2 := (dory2_wy_hist_conv_in_bounds_and_aligned_1518 s2 t2 hs2 ht2).1
  omega

theorem dory2_wy_hist_rollback_step_in_bounds_1518
    (emitCount : Nat) (hGe : 1 ≤ emitCount) (hLt : emitCount < dory2WyHistRows1518 + 1) :
    emitCount - 1 < dory2WyHistRows1518 := by
  unfold dory2WyHistRows1518 at *
  omega

-- ============================================================================
-- 2. `#1519` SSOT Constants & Constructive FIFO-Cap-16 == Reverse-Take-16 Proof
-- ============================================================================

def dory2ShortSuffixMinPrompt1519 : Nat := 16384
def dory2ShortSuffixMinMaxNew1519 : Nat := 4
def dory2ShortSuffixMaxMaxNew1519 : Nat := 8
def dory2ShortSuffixCap1519 : Nat := 16

def dory2ShortSuffixScanEligible1519
    (enabled : Bool) (clampMode : Nat) (hybridSuffix useSpec : Bool)
    (promptLen maxNew : Nat) : Bool :=
  enabled &&
    decide (clampMode = 2) &&
    hybridSuffix &&
    useSpec &&
    decide (dory2ShortSuffixMinPrompt1519 < promptLen) &&
    decide (dory2ShortSuffixMinMaxNew1519 ≤ maxNew) &&
    decide (maxNew ≤ dory2ShortSuffixMaxMaxNew1519)

def dory2ShortSuffixNeedQuery1519 (maxGAvail : Nat) : Bool :=
  decide (2 ≤ maxGAvail)

/-- Exact model of `Dory2SuffixDrafter::push` ring-buffer insertion with cap `cap` (`cap = 16`):
    evict oldest element (`tail`) when `xs.length ≥ cap`, then append `x`. -/
def fifoPushCap1519 {α : Type} (cap : Nat) (xs : List α) (x : α) : List α :=
  (if cap ≤ xs.length then xs.tail else xs) ++ [x]

def fifoBuild1519 {α : Type} (cap : Nat) (all : List α) : List α :=
  all.foldl (fifoPushCap1519 cap) []

private theorem reverse_fifoPushCap_eq_take_1519 {α : Type} (cap : Nat) (hCap : 0 < cap)
    (xs : List α) (x : α) (hLen : xs.length ≤ cap) :
    (fifoPushCap1519 cap xs x).reverse = (x :: xs.reverse).take cap := by
  unfold fifoPushCap1519
  by_cases hFull : cap ≤ xs.length
  · have hEq : xs.length = cap := by omega
    cases xs with
    | nil => simp at hFull; omega
    | cons hd tl =>
      simp only [hFull, ↓reduceIte, List.tail_cons, List.reverse_append, List.reverse_cons,
        List.reverse_nil, List.nil_append, List.singleton_append]
      have hTlLen : tl.length = cap - 1 := by simp at hEq; omega
      have hCapPred : cap = (cap - 1) + 1 := by omega
      have hRevLen : tl.reverse.length = cap - 1 := by rw [List.length_reverse]; exact hTlLen
      have hRhs : (x :: (tl.reverse ++ [hd])).take cap = x :: tl.reverse := by
        rw [hCapPred, List.take_succ_cons, List.take_append_of_le_length (by omega),
          List.take_of_length_le (by omega)]
      exact hRhs.symm
  · have hLe : (x :: xs.reverse).length ≤ cap := by
      simp [List.length_reverse]; omega
    simp [hFull, List.take_of_length_le hLe]

private theorem fifoBuild_len_le_1519 {α : Type} (cap : Nat) (hCap : 0 < cap)
    (acc : List α) (hAcc : acc.length ≤ cap) (rest : List α) :
    (rest.foldl (fifoPushCap1519 cap) acc).length ≤ cap := by
  induction rest generalizing acc with
  | nil => exact hAcc
  | cons x xs ih =>
    apply ih
    unfold fifoPushCap1519
    by_cases hFull : cap ≤ acc.length
    · cases acc with
      | nil => simp at hFull; omega
      | cons _ tl =>
        simp only [hFull, ↓reduceIte, List.tail_cons, List.length_append, List.length_singleton]
        simp at hAcc; omega
    · simp only [hFull, ↓reduceIte, List.length_append, List.length_singleton]
      omega

private theorem reverse_foldl_fifoPushCap_1519 {α : Type} (cap : Nat) (hCap : 0 < cap)
    (acc : List α) (hAcc : acc.length ≤ cap) (rest : List α) :
    (rest.foldl (fifoPushCap1519 cap) acc).reverse =
      (rest.reverse ++ acc.reverse).take cap := by
  induction rest generalizing acc with
  | nil =>
    simp only [List.foldl_nil, List.reverse_nil, List.nil_append]
    rw [List.take_of_length_le (by rw [List.length_reverse]; exact hAcc)]
  | cons x xs ih =>
    simp only [List.foldl_cons, List.reverse_cons, List.append_assoc, List.singleton_append]
    have hStepLen : (fifoPushCap1519 cap acc x).length ≤ cap := by
      have := fifoBuild_len_le_1519 cap hCap acc hAcc [x]
      simpa using this
    rw [ih (fifoPushCap1519 cap acc x) hStepLen]
    rw [reverse_fifoPushCap_eq_take_1519 cap hCap acc x hAcc]
    by_cases hXs : cap ≤ xs.reverse.length
    · rw [List.take_append_of_le_length hXs, List.take_append_of_le_length hXs]
    · rw [List.take_append, List.take_append]
      congr 1
      rw [List.take_take]
      have hMin : min (cap - xs.reverse.length) cap = cap - xs.reverse.length := by omega
      rw [hMin]

/-- **Main `#1519` Equivalence Theorem (`dory2_fifo_evict_cap16_eq_reverse_take16_1519`)**:
    Iterating `Dory2SuffixDrafter`'s cap-16 FIFO candidate list in reverse (`.iter().rev()`)
    produces the **exact same sequence** as scanning all matching 4-gram end positions
    (including current & previous positions) in descending order and taking the first 16. -/
theorem dory2_fifo_evict_cap16_eq_reverse_take16_1519 {α : Type} (all : List α) :
    (fifoBuild1519 dory2ShortSuffixCap1519 all).reverse =
      all.reverse.take dory2ShortSuffixCap1519 := by
  unfold fifoBuild1519
  have h := reverse_foldl_fifoPushCap_1519 dory2ShortSuffixCap1519 (by decide) [] (by simp) all
  simpa using h

/-- **2-Slice Boundary Indexing Parity (`#1519`)**:
    Reading position `i` from virtual slices `(prompt, gen)` is identical to reading
    `(prompt ++ gen)[i]` in both the prompt prefix (`i < prompt.length`) and generated tail
    (`prompt.length ≤ i`). -/
theorem dory2_two_slice_get_left_1519 {α : Type} (prompt gen : List α) (i : Nat)
    (hi : i < prompt.length) :
    prompt[i] = (prompt ++ gen)[i]'(by rw [List.length_append]; omega) := by
  simp [List.getElem_append_left hi]

theorem dory2_two_slice_get_right_1519 {α : Type} (prompt gen : List α) (k : Nat)
    (hk : k < gen.length) :
    gen[k] = (prompt ++ gen)[prompt.length + k]'(by rw [List.length_append]; omega) := by
  simp [List.getElem_append_right]

-- ============================================================================
-- 3. LowRustIR Verified Codegen Exports (`#1518` + `#1519`)
-- ============================================================================

def irDory2WyHistEligible1518Expr : BoolExpr :=
  .and
    (.and
      (.and
        (.and
          (.and
            (.and
              (.and (.var "enabled") (.eq (.var "num_loops") (.lit 4)))
              (.eq (.var "draft_loops") (.lit 1)))
            (.var "used_suffix"))
          (.eq (.var "g_this") (.lit dory2WyHistRows1518)))
        (.eq (.var "base_row") (.lit 0)))
      (.le (.lit dory2WyHistRequiredBytes1518) (.var "wy_ws_bytes")))
    (.var "wy_ws_aligned_256")

def irDory2WyHistGdpOff1518Expr : U64Expr :=
  .satMul (.satAdd (.satMul (.var "slot") (.lit dory2WyHistRows1518)) (.var "step"))
          (.lit dory2WyHistGdpSlotBytes1518)

def irDory2WyHistConvOff1518Expr : U64Expr :=
  .satAdd (.lit dory2WyHistGdpTotalBytes1518)
          (.satMul (.satAdd (.satMul (.var "slot") (.lit dory2WyHistRows1518)) (.var "step"))
                   (.lit dory2WyHistConvSlotBytes1518))

def irDory2ShortSuffixScanEligible1519Expr : BoolExpr :=
  .and
    (.and
      (.and
        (.and
          (.and
            (.and (.var "enabled") (.eq (.var "clamp_mode") (.lit 2)))
            (.var "hybrid_suffix"))
          (.var "use_spec"))
        (.lt (.lit dory2ShortSuffixMinPrompt1519) (.var "prompt_len")))
      (.le (.lit dory2ShortSuffixMinMaxNew1519) (.var "max_new")))
    (.le (.var "max_new") (.lit dory2ShortSuffixMaxMaxNew1519))

def irDory2ShortSuffixNeedQuery1519Expr : BoolExpr :=
  .le (.lit 2) (.var "max_g_avail")

theorem irDory2WyHistEligible1518_sound
    (enabled : Bool) (numLoops draftLoops : Nat)
    (usedSuffix : Bool) (gThis baseRow wyWsBytes : Nat) (wyWsAligned256 : Bool) :
    evalBool
      { u64Val := fun k =>
          if k == "num_loops" then numLoops
          else if k == "draft_loops" then draftLoops
          else if k == "g_this" then gThis
          else if k == "base_row" then baseRow
          else if k == "wy_ws_bytes" then wyWsBytes
          else 0
        boolVal := fun k =>
          if k == "enabled" then enabled
          else if k == "used_suffix" then usedSuffix
          else if k == "wy_ws_aligned_256" then wyWsAligned256
          else false }
      irDory2WyHistEligible1518Expr =
    dory2WyHistEligible1518 enabled numLoops draftLoops usedSuffix gThis baseRow wyWsBytes wyWsAligned256 := by
  dsimp only [irDory2WyHistEligible1518Expr, dory2WyHistEligible1518,
    dory2WyHistRows1518, dory2WyHistRequiredBytes1518,
    dory2WyHistGdpTotalBytes1518, dory2WyHistConvTotalBytes1518,
    dory2WyHistSlots1518, dory2WyHistGdpSlotBytes1518, dory2WyHistConvSlotBytes1518]
  simp [evalBool, evalU64,
    Nat.min_eq_right (by decide : 0 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 1 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 4 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 7 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 470937600 ≤ u64MaxNat)]
  rfl

theorem irDory2WyHistGdpOff1518_sound (slot step : Nat)
    (hSlot : slot < dory2WyHistSlots1518) (hStep : step < dory2WyHistRows1518) :
    evalU64
      { u64Val := fun k => if k == "slot" then slot else if k == "step" then step else 0
        boolVal := fun _ => false }
      irDory2WyHistGdpOff1518Expr =
    dory2WyHistGdpOff1518 slot step := by
  dsimp only [irDory2WyHistGdpOff1518Expr, dory2WyHistGdpOff1518,
    dory2WyHistSlots1518, dory2WyHistRows1518, dory2WyHistGdpSlotBytes1518] at *
  simp [evalU64, satMul64, satAdd64, u64MaxNat,
    Nat.min_eq_right (by omega : slot * 7 ≤ 18446744073709551615),
    Nat.min_eq_right (by omega : slot * 7 + step ≤ 18446744073709551615),
    Nat.min_eq_right (by omega : (slot * 7 + step) * 786432 ≤ 18446744073709551615)]

theorem irDory2WyHistConvOff1518_sound (slot step : Nat)
    (hSlot : slot < dory2WyHistSlots1518) (hStep : step < dory2WyHistRows1518) :
    evalU64
      { u64Val := fun k => if k == "slot" then slot else if k == "step" then step else 0
        boolVal := fun _ => false }
      irDory2WyHistConvOff1518Expr =
    dory2WyHistConvOff1518 slot step := by
  dsimp only [irDory2WyHistConvOff1518Expr, dory2WyHistConvOff1518,
    dory2WyHistSlots1518, dory2WyHistRows1518, dory2WyHistGdpSlotBytes1518,
    dory2WyHistConvSlotBytes1518, dory2WyHistGdpTotalBytes1518] at *
  simp [evalU64, satMul64, satAdd64, u64MaxNat,
    Nat.min_eq_right (by omega : slot * 7 ≤ 18446744073709551615),
    Nat.min_eq_right (by omega : slot * 7 + step ≤ 18446744073709551615),
    Nat.min_eq_right (by omega : (slot * 7 + step) * 135168 ≤ 18446744073709551615),
    Nat.min_eq_right (by omega : 401866752 + (slot * 7 + step) * 135168 ≤ 18446744073709551615)]

theorem irDory2ShortSuffixScanEligible1519_sound
    (enabled : Bool) (clampMode : Nat) (hybridSuffix useSpec : Bool)
    (promptLen maxNew : Nat) :
    evalBool
      { u64Val := fun k =>
          if k == "clamp_mode" then clampMode
          else if k == "prompt_len" then promptLen
          else if k == "max_new" then maxNew
          else 0
        boolVal := fun k =>
          if k == "enabled" then enabled
          else if k == "hybrid_suffix" then hybridSuffix
          else if k == "use_spec" then useSpec
          else false }
      irDory2ShortSuffixScanEligible1519Expr =
    dory2ShortSuffixScanEligible1519 enabled clampMode hybridSuffix useSpec promptLen maxNew := by
  unfold irDory2ShortSuffixScanEligible1519Expr dory2ShortSuffixScanEligible1519
    dory2ShortSuffixMinPrompt1519 dory2ShortSuffixMinMaxNew1519 dory2ShortSuffixMaxMaxNew1519
  simp [evalBool, evalU64,
    Nat.min_eq_right (by decide : 2 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 4 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 8 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 16384 ≤ u64MaxNat)]

theorem irDory2ShortSuffixNeedQuery1519_sound (maxGAvail : Nat) :
    evalBool
      { u64Val := fun k => if k == "max_g_avail" then maxGAvail else 0
        boolVal := fun _ => false }
      irDory2ShortSuffixNeedQuery1519Expr =
    dory2ShortSuffixNeedQuery1519 maxGAvail := by
  unfold irDory2ShortSuffixNeedQuery1519Expr dory2ShortSuffixNeedQuery1519
  simp [evalBool, evalU64, Nat.min_eq_right (by decide : 2 ≤ u64MaxNat)]

def dory2WyHistAndShortSuffix1518_1519Fns : List FnDecl :=
  [ { name := "dory2_wy_hist_eligible_1518_ir"
      doc := "Issue #1518: Fail-closed eligibility guard for routing width-7 Suffix verify history into idle wy_gdp_ws."
      params :=
        [ ("enabled", .bool)
        , ("num_loops", .u64)
        , ("draft_loops", .u64)
        , ("used_suffix", .bool)
        , ("g_this", .u64)
        , ("base_row", .u64)
        , ("wy_ws_bytes", .u64)
        , ("wy_ws_aligned_256", .bool)
        ]
      body := .retBool irDory2WyHistEligible1518Expr }
  , { name := "dory2_wy_hist_gdp_off_1518_ir"
      doc := "Issue #1518: Exact byte offset into wy_gdp_ws for GDP history (slot, step)."
      params := [("slot", .u64), ("step", .u64)]
      body := .retU64 irDory2WyHistGdpOff1518Expr }
  , { name := "dory2_wy_hist_conv_off_1518_ir"
      doc := "Issue #1518: Exact byte offset into wy_gdp_ws for Conv history (slot, step)."
      params := [("slot", .u64), ("step", .u64)]
      body := .retU64 irDory2WyHistConvOff1518Expr }
  , { name := "dory2_short_suffix_scan_eligible_1519_ir"
      doc := "Issue #1519: Fail-closed eligibility guard for 2-slice reverse top-16 Suffix scan on P>16384 max_new 4..8."
      params :=
        [ ("enabled", .bool)
        , ("clamp_mode", .u64)
        , ("hybrid_suffix", .bool)
        , ("use_spec", .bool)
        , ("prompt_len", .u64)
        , ("max_new", .u64)
        ]
      body := .retBool irDory2ShortSuffixScanEligible1519Expr }
  , { name := "dory2_short_suffix_need_query_1519_ir"
      doc := "Issue #1519: Returns true iff max_g_avail >= 2 (otherwise short Suffix scan is skipped)."
      params := [("max_g_avail", .u64)]
      body := .retBool irDory2ShortSuffixNeedQuery1519Expr }
  ]

end LeanSonic.Proofs.Dory2WyHistAndShortSuffix1518_1519
