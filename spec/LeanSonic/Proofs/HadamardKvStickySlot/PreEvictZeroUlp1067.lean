import LeanSonic.Proofs.HadamardKvStickySlot.DiskEvictAndPrefixReuse

namespace LeanSonic.Proofs

open LeanSonic

-- ============================================================================
-- Issue #1067: Pre-Eviction `#1032` `0-ULP` Unrestorable Filter (Auto Park)
-- ============================================================================

/-- Issue `#1067`: Necessary condition for an `Auto`-evicted `Qwen4` slot of length `heldLen`
    under resting GDN mode `isExactFp32` to ever be restorable with `0-ULP` by ANY future
    prompt (`∀ promptLen maxB hasDecodeTokens`).

    Returns `false` iff `heldLen ≥ 64 ∧ (¬ isExactFp32 ∨ heldLen % 64 ≠ 0)`.
    Short conversations (`heldLen < 64`) and 64-aligned `ExactFp32` conversations (e.g.,
    `65,536` or `65,600`) return `true` so no valid future hit is ever dropped. -/
def canAutoParkZeroUlp1067 (heldLen : Nat) (isExactFp32 : Bool) : Bool :=
  decide (heldLen < 64) || (isExactFp32 && decide (heldLen % 64 = 0))

/-- Theorem 1 (`#1067`): Universal soundness — whenever `canAutoParkZeroUlp1067 = false`,
    NO future `promptLen` (including any BPE-respelled effective length), NO `maxB`, and NO
    `hasDecodeTokens` can EVER pass `canReuseQwen4PrefixZeroUlp1032` (`0` false rejections). -/
theorem pre_evict_1067_false_implies_unrestorable_forall
    (heldLen promptLen maxB : Nat) (isExactFp32 hasDecodeTokens : Bool)
    (hSkip : canAutoParkZeroUlp1067 heldLen isExactFp32 = false) :
    canReuseQwen4PrefixZeroUlp1032 promptLen heldLen maxB isExactFp32 hasDecodeTokens = false := by
  unfold canAutoParkZeroUlp1067 at hSkip
  simp only [Bool.or_eq_false_iff, Bool.and_eq_false_iff, decide_eq_false_iff_not] at hSkip
  rcases hSkip with ⟨hGe64, hBad⟩
  by_cases hLe : promptLen ≤ heldLen
  · unfold canReuseQwen4PrefixZeroUlp1032
    simp [hLe]
  · have hPromptGe32 : 32 ≤ promptLen := by omega
    rcases hBad with hNotFp32 | hUnaligned
    · subst hNotFp32
      simp [canReuseQwen4PrefixZeroUlp1032]
    · exact can_reuse_qwen4_zero_ulp_rejects_unaligned_1032
        promptLen heldLen maxB isExactFp32 hasDecodeTokens hPromptGe32 hUnaligned

/-- Theorem 2 (`#1067`): Short conversations (`heldLen < 64`) and 64-aligned `ExactFp32`
    conversations ALWAYS remain eligible for automatic parking (`0` valid-hit loss). -/
theorem pre_evict_1067_preserves_short_and_aligned_fp32
    (heldLen : Nat) (isExactFp32 : Bool) :
    (heldLen < 64 → canAutoParkZeroUlp1067 heldLen isExactFp32 = true) ∧
    (heldLen % 64 = 0 → canAutoParkZeroUlp1067 heldLen true = true) := by
  constructor
  · intro hLt
    simp [canAutoParkZeroUlp1067, hLt]
  · intro hMod
    simp [canAutoParkZeroUlp1067, hMod]

/-- Theorem 3 (`#1067`): Concrete boundary cases — `65,537` ExactFp32 and `65,536` RestingInt8
    are skipped before GPU D2H / NVMe write, while `65,536` ExactFp32, `65,600` ExactFp32
    (restorable by `+128` even though not `+16`), and short `32` RestingInt8 are preserved. -/
theorem pre_evict_1067_concrete_cases :
    canAutoParkZeroUlp1067 65537 true = false ∧
    canAutoParkZeroUlp1067 65536 false = false ∧
    canAutoParkZeroUlp1067 65536 true = true ∧
    canAutoParkZeroUlp1067 65600 true = true ∧
    canAutoParkZeroUlp1067 32 false = true := by
  decide

-- ============================================================================
-- Layer 2 LowRustIR Declaration (`#1067`)
-- ============================================================================

def irCanAutoParkZeroUlp1067Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .or (.lt (.var "held_len") (.lit 64))
    (.and (.var "is_exact_fp32")
      (.eq (.mod (.var "held_len") (.lit 64)) (.lit 0)))

def irCanAutoParkZeroUlp1067Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "can_auto_park_zero_ulp_1067_ir"
    doc := "Exact #1067 pre-eviction Auto-park filter: returns false iff held_len >= 64 && (!is_exact_fp32 || held_len % 64 != 0), proven unrestorable by #1032 for every future prompt."
    params := [("held_len", .u64), ("is_exact_fp32", .bool)]
    body := .retBool irCanAutoParkZeroUlp1067Expr }

def preEvictZeroUlp1067Fns : List LeanSonic.Core.LowRustIR.FnDecl :=
  [ irCanAutoParkZeroUlp1067Fn ]

/-- Theorem 4 (`#1067`): Universal LowRustIR equivalence for `can_auto_park_zero_ulp_1067_ir`. -/
theorem ir_can_auto_park_zero_ulp_1067_exact (heldLen : Nat) (isExactFp32 : Bool) :
    let env : LeanSonic.Core.LowRustIR.Env :=
      { u64Val := fun s => match s with | "held_len" => heldLen | _ => 0
        boolVal := fun s => match s with | "is_exact_fp32" => isExactFp32 | _ => false }
    LeanSonic.Core.LowRustIR.evalBool env irCanAutoParkZeroUlp1067Expr =
      canAutoParkZeroUlp1067 heldLen isExactFp32 := by
  have h0 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 0 = 0 := by decide
  have h64 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 64 = 64 := by decide
  have h64Ne : ((64 : Nat) == 0) = false := by decide
  unfold irCanAutoParkZeroUlp1067Expr canAutoParkZeroUlp1067
  simp only [LeanSonic.Core.LowRustIR.evalBool, LeanSonic.Core.LowRustIR.evalU64,
    h0, h64, h64Ne, Bool.false_eq_true, ↓reduceIte]

end LeanSonic.Proofs
