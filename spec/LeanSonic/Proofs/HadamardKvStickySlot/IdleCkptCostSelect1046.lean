import LeanSonic.Proofs.HadamardKvStickySlot.SingleFlightAligned1058

namespace LeanSonic.Proofs

open LeanSonic

-- ============================================================================
-- Issue #1046: Short IdleCached Strict Prefix vs Longer ExactFp32 Checkpoint
-- ============================================================================

/-- Default minimum token advantage (`Δ = 4,096`) required before preferring another
    `IdleCached` slot's `ExactFp32` GDN checkpoint (`ckptPos`) over a shorter exact-ID
    strict-prefix live slot (`liveLen`, `#1046`). -/
def idleCkptPreferDeltaDefault1046 : Nat := 4096

/-- Conservative control token advantage (`Δ = 8,192`) for `#1046` ABBA comparison. -/
def idleCkptPreferDeltaAlt1046 : Nat := 8192

/-- Issue `#1046`: Side-effect-free selector deciding whether an `IdleCached` slot's
    `ExactFp32` GDN checkpoint at `ckptPos` should be preferred over an existing live
    exact-ID strict-prefix `IdleCached` hit of length `liveLen > 0`.

    Enforces ALL `#1046` safety invariants simultaneously:
    1. `ckptIsExactFp32 = true` (never selects quantized `RestingInt8` checkpoints),
    2. `ckptZeroUlpOk = true` (pre-verified `#1032` `0-ULP` eligibility),
    3. `0 < liveLen` and `0 < delta` (only triggers when a live strict-prefix exists and feature enabled),
    4. `liveLen + delta ≤ ckptPos` (strict token advantage `≥ Δ`; ties and short diffs keep live),
    5. `ckptPos < promptLen` (strict prefix leaving `≥ 1` suffix token),
    6. `ckptPos ≤ ckptLcp` and `ckptPos ≤ ckptSlotPos` (verified real token LCP and GPU slot position). -/
def shouldPreferLongerIdleCkpt1046
    (promptLen liveLen ckptPos ckptSlotPos ckptLcp delta : Nat)
    (ckptIsExactFp32 ckptZeroUlpOk : Bool) : Bool :=
  ckptIsExactFp32 &&
    ckptZeroUlpOk &&
    decide (0 < liveLen) &&
    decide (0 < delta) &&
    decide (liveLen + delta ≤ ckptPos) &&
    decide (ckptPos < promptLen) &&
    decide (ckptPos ≤ ckptLcp) &&
    decide (ckptPos ≤ ckptSlotPos)

/-- Theorem 1 (`#1046`): Soundness — whenever `shouldPreferLongerIdleCkpt1046 = true`,
    the chosen checkpoint is strictly longer by at least `Δ`, strictly below `promptLen`,
    bounded by both real token LCP and GPU `slot_pos`, and verified `ExactFp32` + `#1032`. -/
theorem prefer_idle_ckpt_1046_bounds
    (promptLen liveLen ckptPos ckptSlotPos ckptLcp delta : Nat)
    (ckptIsExactFp32 ckptZeroUlpOk : Bool)
    (hOk : shouldPreferLongerIdleCkpt1046
      promptLen liveLen ckptPos ckptSlotPos ckptLcp delta
      ckptIsExactFp32 ckptZeroUlpOk = true) :
    ckptIsExactFp32 = true ∧ ckptZeroUlpOk = true ∧
    0 < liveLen ∧ 0 < delta ∧
    liveLen + delta ≤ ckptPos ∧ liveLen < ckptPos ∧
    ckptPos < promptLen ∧ ckptPos ≤ ckptLcp ∧ ckptPos ≤ ckptSlotPos := by
  unfold shouldPreferLongerIdleCkpt1046 at hOk
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hOk
  rcases hOk with ⟨⟨⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩, h7⟩, h8⟩
  exact ⟨h1, h2, h3, h4, h5, by omega, h6, h7, h8⟩

/-- Theorem 2 (`#1046`): Ties (`ckptPos = liveLen`), shorter checkpoints, and short differences
    (`ckptPos < liveLen + delta`) ALWAYS preserve the existing live `IdleCached` slot. -/
theorem prefer_idle_ckpt_1046_tie_and_short_diff_keep_live
    (promptLen liveLen ckptPos ckptSlotPos ckptLcp delta : Nat)
    (ckptIsExactFp32 ckptZeroUlpOk : Bool)
    (hShort : ckptPos < liveLen + delta) :
    shouldPreferLongerIdleCkpt1046
      promptLen liveLen ckptPos ckptSlotPos ckptLcp delta
      ckptIsExactFp32 ckptZeroUlpOk = false := by
  unfold shouldPreferLongerIdleCkpt1046
  have hNot : ¬ liveLen + delta ≤ ckptPos := by omega
  simp [hNot]

/-- Theorem 3 (`#1046`): Quantized (`RestingInt8`), `#1032`-ineligible, or feature-disabled (`delta = 0`)
    candidates ALWAYS preserve the existing live `IdleCached` slot. -/
theorem prefer_idle_ckpt_1046_non_fp32_or_disabled_keep_live
    (promptLen liveLen ckptPos ckptSlotPos ckptLcp delta : Nat)
    (ckptIsExactFp32 ckptZeroUlpOk : Bool) :
    shouldPreferLongerIdleCkpt1046
      promptLen liveLen ckptPos ckptSlotPos ckptLcp delta false ckptZeroUlpOk = false ∧
    shouldPreferLongerIdleCkpt1046
      promptLen liveLen ckptPos ckptSlotPos ckptLcp delta ckptIsExactFp32 false = false ∧
    shouldPreferLongerIdleCkpt1046
      promptLen liveLen ckptPos ckptSlotPos ckptLcp 0 ckptIsExactFp32 ckptZeroUlpOk = false := by
  simp [shouldPreferLongerIdleCkpt1046]

/-- Theorem 4 (`#1046`): Concrete primary case (`Q = 20,571`, live `s = 2,048`, checkpoint `d = 20,480`):
    selected under both `Δ = 4,096` and `Δ = 8,192`, while 1-ID mismatch (`ckptLcp = 20,479`)
    and quantized `RestingInt8` are rejected. -/
theorem prefer_idle_ckpt_1046_concrete_20571 :
    shouldPreferLongerIdleCkpt1046 20571 2048 20480 20608 20480 4096 true true = true ∧
    shouldPreferLongerIdleCkpt1046 20571 2048 20480 20608 20480 8192 true true = true ∧
    shouldPreferLongerIdleCkpt1046 20571 2048 20480 20608 20479 4096 true true = false ∧
    shouldPreferLongerIdleCkpt1046 20571 2048 20480 20608 20480 4096 false true = false := by
  decide

-- ============================================================================
-- Layer 2 LowRustIR Declaration (`#1046`)
-- ============================================================================

def irShouldPreferLongerIdleCkpt1046Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .and (.var "ckpt_is_exact_fp32")
    (.and (.var "ckpt_zero_ulp_ok")
      (.and (.lt (.lit 0) (.var "live_len"))
        (.and (.lt (.lit 0) (.var "delta"))
          (.and (.le (.satAdd (.var "live_len") (.var "delta")) (.var "ckpt_pos"))
            (.and (.lt (.var "ckpt_pos") (.var "prompt_len"))
              (.and (.le (.var "ckpt_pos") (.var "ckpt_lcp"))
                (.le (.var "ckpt_pos") (.var "ckpt_slot_pos"))))))))

def irShouldPreferLongerIdleCkpt1046Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "should_prefer_longer_idle_ckpt_1046_ir"
    doc := "Exact #1046 guard deciding whether an IdleCached slot's ExactFp32 #1032-verified checkpoint (ckpt_pos >= live_len + delta) should be preferred over a shorter live exact-ID strict-prefix slot."
    params :=
      [ ("prompt_len", .u64), ("live_len", .u64), ("ckpt_pos", .u64)
      , ("ckpt_slot_pos", .u64), ("ckpt_lcp", .u64), ("delta", .u64)
      , ("ckpt_is_exact_fp32", .bool), ("ckpt_zero_ulp_ok", .bool) ]
    body := .retBool irShouldPreferLongerIdleCkpt1046Expr }

def idleCkptCostSelect1046Fns : List LeanSonic.Core.LowRustIR.FnDecl :=
  [ irShouldPreferLongerIdleCkpt1046Fn ]

/-- Theorem 5 (`#1046`): Universal LowRustIR equivalence for `should_prefer_longer_idle_ckpt_1046_ir`. -/
theorem ir_should_prefer_longer_idle_ckpt_1046_exact
    (promptLen liveLen ckptPos ckptSlotPos ckptLcp delta : Nat)
    (ckptIsExactFp32 ckptZeroUlpOk : Bool)
    (hNoOverflow : liveLen + delta ≤ LeanSonic.Core.HardwareAxioms.u64MaxNat) :
    let env : LeanSonic.Core.LowRustIR.Env :=
      { u64Val := fun s =>
          match s with
          | "prompt_len" => promptLen | "live_len" => liveLen
          | "ckpt_pos" => ckptPos | "ckpt_slot_pos" => ckptSlotPos
          | "ckpt_lcp" => ckptLcp | "delta" => delta | _ => 0
        boolVal := fun s =>
          match s with
          | "ckpt_is_exact_fp32" => ckptIsExactFp32
          | "ckpt_zero_ulp_ok" => ckptZeroUlpOk | _ => false }
    LeanSonic.Core.LowRustIR.evalBool env irShouldPreferLongerIdleCkpt1046Expr =
      shouldPreferLongerIdleCkpt1046
        promptLen liveLen ckptPos ckptSlotPos ckptLcp delta
        ckptIsExactFp32 ckptZeroUlpOk := by
  have hMin0 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 0 = 0 := by decide
  have hAdd : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat (liveLen + delta) = liveLen + delta :=
    Nat.min_eq_right hNoOverflow
  unfold irShouldPreferLongerIdleCkpt1046Expr shouldPreferLongerIdleCkpt1046
  simp only [LeanSonic.Core.LowRustIR.evalBool, LeanSonic.Core.LowRustIR.evalU64,
    LeanSonic.Core.HardwareAxioms.satAdd64, hMin0, hAdd, Bool.and_assoc]

end LeanSonic.Proofs
