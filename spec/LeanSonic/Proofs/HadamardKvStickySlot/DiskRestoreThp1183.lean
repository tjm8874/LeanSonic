/-
  LeanSonic — NVMe DirectSplitRead Linux 2 MiB THP Inner-Range Guard (#1183)
  =========================================================================
  Pure Lean 4 specification and LowRustIR emission for opt-in `MADV_HUGEPAGE`
  advisory hints on short-lived `Vec<u8>` buffers allocated per NVMe restore in
  `StreamingDiskEvictor::restore_stream_bytes_into_pair`:

  1. Checks `enabled == true`, `len > 0`, `base + len <= u64::MAX` (no overflow),
     and `base <= u64::MAX - 2097151` (so `align_up_2m(base)` cannot saturate).
  2. Returns the maximal strictly-contained `2 MiB`-aligned inner range
     `[align_up_2m(base), align_down_2m(base + len))` (empty / `len = 0` when
     disabled, overflowing, or smaller than one aligned `2 MiB` page).
-/

import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.DiskRestoreThp1183

open LeanSonic.Core.LowRustIR
open LeanSonic.Core.HardwareAxioms

def thpPageBytes1183 : Nat := 2097152 -- 2 MiB
def thpAlignMask1183 : Nat := 2097151 -- 2 MiB - 1
def thpAlignUpMaxBase1183 : Nat := 18446744073707417600 -- u64MaxNat - 2097151

def thpCanAdvise1183 (enabled : Bool) (base len : Nat) : Bool :=
  enabled &&
    decide (0 < len) &&
    decide (base ≤ thpAlignUpMaxBase1183) &&
    decide (len ≤ u64MaxNat - base) &&
    let alignedStart := ((base + thpAlignMask1183) / thpPageBytes1183) * thpPageBytes1183
    let alignedEnd := ((base + len) / thpPageBytes1183) * thpPageBytes1183
    decide (alignedStart < alignedEnd)

def thpInnerStart1183 (enabled : Bool) (base len : Nat) : Nat :=
  if thpCanAdvise1183 enabled base len then
    ((base + thpAlignMask1183) / thpPageBytes1183) * thpPageBytes1183
  else
    0

def thpInnerLen1183 (enabled : Bool) (base len : Nat) : Nat :=
  if thpCanAdvise1183 enabled base len then
    let alignedStart := ((base + thpAlignMask1183) / thpPageBytes1183) * thpPageBytes1183
    let alignedEnd := ((base + len) / thpPageBytes1183) * thpPageBytes1183
    alignedEnd - alignedStart
  else
    0

/-! ## Gate 1 Formal Theorems -/

/-- **Theorem 1 (`thp_1183_noop_guards`)**: Disabled, empty, or overflowing inputs emit `len = 0`. -/
theorem thp_1183_noop_guards (enabled : Bool) (base len : Nat) :
    thpInnerLen1183 false base len = 0 ∧
    thpInnerLen1183 enabled base 0 = 0 ∧
    (thpAlignUpMaxBase1183 < base → thpInnerLen1183 enabled base len = 0) ∧
    (base ≤ u64MaxNat → u64MaxNat < base + len → thpInnerLen1183 enabled base len = 0) := by
  refine ⟨by simp [thpInnerLen1183, thpCanAdvise1183], by simp [thpInnerLen1183, thpCanAdvise1183], ?_, ?_⟩
  · intro h
    have hnot : ¬ (base ≤ thpAlignUpMaxBase1183) := by omega
    simp [thpInnerLen1183, thpCanAdvise1183, hnot]
  · intro _ h
    have hnot : ¬ (len ≤ u64MaxNat - base) := by omega
    simp [thpInnerLen1183, thpCanAdvise1183, hnot]

/-- **Theorem 2 (`thp_1183_inner_range_sound`)**: Any non-empty advised range is strictly
    contained inside `[base, base + len)` and both start and length are `2 MiB`-aligned. -/
theorem thp_1183_inner_range_sound (enabled : Bool) (base len : Nat)
    (hPage : 0 < thpPageBytes1183)
    (hPos : 0 < thpInnerLen1183 enabled base len) :
    base ≤ thpInnerStart1183 enabled base len ∧
    thpInnerStart1183 enabled base len + thpInnerLen1183 enabled base len ≤ base + len ∧
    thpInnerStart1183 enabled base len % thpPageBytes1183 = 0 ∧
    thpInnerLen1183 enabled base len % thpPageBytes1183 = 0 := by
  have _ := hPage
  unfold thpInnerLen1183 at hPos ⊢
  unfold thpInnerStart1183
  by_cases hOk : thpCanAdvise1183 enabled base len = true
  · simp only [hOk, ite_true] at hPos ⊢
    unfold thpPageBytes1183 thpAlignMask1183 at hPos ⊢
    omega
  · simp [hOk] at hPos

/-- **Theorem 3 (`thp_1183_concrete_examples`)**: Verifies exact aligned, unaligned, sub-2MiB,
    and overflow witnesses. -/
theorem thp_1183_concrete_examples :
    thpInnerStart1183 true 2097152 4194304 = 2097152 ∧
    thpInnerLen1183 true 2097152 4194304 = 4194304 ∧
    thpInnerStart1183 true 2097168 4194304 = 4194304 ∧
    thpInnerLen1183 true 2097168 4194304 = 2097152 ∧
    thpInnerLen1183 true 2097168 2097152 = 0 ∧
    thpInnerLen1183 true (u64MaxNat - 10) 20 = 0 := by
  decide

/-! ## Layer 2 LowRustIR Declarations (`#1183`) -/

def irThpInnerStart1183Expr : U64Expr :=
  .ite (.not (.var "enabled")) (.lit 0)
    (.ite (.eq (.var "len") (.lit 0)) (.lit 0)
      (.ite (.lt (.lit thpAlignUpMaxBase1183) (.var "base")) (.lit 0)
        (.ite (.lt (.satSub (.lit u64MaxNat) (.var "base")) (.var "len")) (.lit 0)
          (.letU64 "s" (.satMul (.div (.satAdd (.var "base") (.lit thpAlignMask1183)) (.lit thpPageBytes1183)) (.lit thpPageBytes1183))
            (.letU64 "e" (.satMul (.div (.satAdd (.var "base") (.var "len")) (.lit thpPageBytes1183)) (.lit thpPageBytes1183))
              (.ite (.lt (.var "s") (.var "e")) (.var "s") (.lit 0)))))))

def irThpInnerLen1183Expr : U64Expr :=
  .ite (.not (.var "enabled")) (.lit 0)
    (.ite (.eq (.var "len") (.lit 0)) (.lit 0)
      (.ite (.lt (.lit thpAlignUpMaxBase1183) (.var "base")) (.lit 0)
        (.ite (.lt (.satSub (.lit u64MaxNat) (.var "base")) (.var "len")) (.lit 0)
          (.letU64 "s" (.satMul (.div (.satAdd (.var "base") (.lit thpAlignMask1183)) (.lit thpPageBytes1183)) (.lit thpPageBytes1183))
            (.letU64 "e" (.satMul (.div (.satAdd (.var "base") (.var "len")) (.lit thpPageBytes1183)) (.lit thpPageBytes1183))
              (.ite (.lt (.var "s") (.var "e")) (.satSub (.var "e") (.var "s")) (.lit 0)))))))

def irThpInnerStart1183Fn : FnDecl :=
  { name := "nvme_thp_inner_start_1183_ir"
    doc := "Returns 2 MiB-aligned inner THP start strictly inside [base, base+len), else 0 (#1183)."
    params := [("enabled", .bool), ("base", .u64), ("len", .u64)]
    body := .retU64 irThpInnerStart1183Expr }

def irThpInnerLen1183Fn : FnDecl :=
  { name := "nvme_thp_inner_len_1183_ir"
    doc := "Returns 2 MiB-aligned inner THP length strictly inside [base, base+len), else 0 (#1183)."
    params := [("enabled", .bool), ("base", .u64), ("len", .u64)]
    body := .retU64 irThpInnerLen1183Expr }

def diskRestoreThp1183Fns : List FnDecl :=
  [ irThpInnerStart1183Fn, irThpInnerLen1183Fn ]

/-- **Theorem 4 (`ir_disk_restore_thp_1183_exact`)**: Bit-exact universal LowRustIR equivalence
    across all `u64` `(base, len)` inputs and both `enabled` values. -/
theorem ir_disk_restore_thp_1183_exact (enabled : Bool) (base len : Nat)
    (hBase : base ≤ u64MaxNat) (_hLen : len ≤ u64MaxNat) :
    let env : Env :=
      { u64Val := fun s => match s with | "base" => base | "len" => len | _ => 0
        boolVal := fun s => match s with | "enabled" => enabled | _ => false }
    evalU64 env irThpInnerStart1183Expr = thpInnerStart1183 enabled base len ∧
    evalU64 env irThpInnerLen1183Expr = thpInnerLen1183 enabled base len := by
  have hMin0 : Nat.min u64MaxNat 0 = 0 := by decide
  have hMinMax : Nat.min u64MaxNat u64MaxNat = u64MaxNat := by decide
  have hMinUp : Nat.min u64MaxNat thpAlignUpMaxBase1183 = thpAlignUpMaxBase1183 := by decide
  have hMinM : Nat.min u64MaxNat thpAlignMask1183 = thpAlignMask1183 := by decide
  cases enabled
  · simp [irThpInnerStart1183Expr, irThpInnerLen1183Expr, thpInnerStart1183, thpInnerLen1183,
      thpCanAdvise1183, evalU64, evalBool, hMin0]
  · by_cases hL0 : len = 0
    · simp [hL0, irThpInnerStart1183Expr, irThpInnerLen1183Expr, thpInnerStart1183, thpInnerLen1183,
        thpCanAdvise1183, evalU64, evalBool, hMin0]
    · by_cases hBOv : thpAlignUpMaxBase1183 < base
      · have hNot : ¬ (base ≤ thpAlignUpMaxBase1183) := by omega
        simp [hL0, hBOv, hNot, irThpInnerStart1183Expr, irThpInnerLen1183Expr,
          thpInnerStart1183, thpInnerLen1183, thpCanAdvise1183, evalU64, evalBool,
          hMin0, hMinUp]
      · by_cases hEOv : u64MaxNat - base < len
        · have hNot : ¬ (len ≤ u64MaxNat - base) := by omega
          simp [hL0, hBOv, hEOv, hNot, irThpInnerStart1183Expr, irThpInnerLen1183Expr,
            thpInnerStart1183, thpInnerLen1183, thpCanAdvise1183, evalU64, evalBool,
            hMin0, hMinMax, hMinUp]
        · have hSA : base + thpAlignMask1183 ≤ u64MaxNat := by
            unfold thpAlignUpMaxBase1183 thpAlignMask1183 u64MaxNat at *; omega
          have hEA : base + len ≤ u64MaxNat := by omega
          have hSLe : ((base + thpAlignMask1183) / thpPageBytes1183) * thpPageBytes1183 ≤ u64MaxNat := by
            have := Nat.div_mul_le_self (base + thpAlignMask1183) thpPageBytes1183; omega
          have hELe : ((base + len) / thpPageBytes1183) * thpPageBytes1183 ≤ u64MaxNat := by
            have := Nat.div_mul_le_self (base + len) thpPageBytes1183; omega
          have hOkL : 0 < len := by omega
          have hOkB : base ≤ thpAlignUpMaxBase1183 := by omega
          have hOkE : len ≤ u64MaxNat - base := by omega
          have hMinP2 : Nat.min u64MaxNat 2097152 = 2097152 := by decide
          simp [irThpInnerStart1183Expr, irThpInnerLen1183Expr,
            thpInnerStart1183, thpInnerLen1183, thpCanAdvise1183,
            evalU64, evalBool, Env.bindU64, satAdd64, satMul64,
            hMin0, hMinMax, hMinUp, hMinM, hMinP2,
            hL0, hBOv, hEOv, hOkL, hOkB, hOkE,
            Nat.min_eq_right hSA, Nat.min_eq_right hEA,
            Nat.min_eq_right (show ((base + thpAlignMask1183) / 2097152) * 2097152 ≤ u64MaxNat from hSLe),
            Nat.min_eq_right (show ((base + len) / 2097152) * 2097152 ≤ u64MaxNat from hELe),
            show thpPageBytes1183 = 2097152 from rfl]

end LeanSonic.Proofs.DiskRestoreThp1183
