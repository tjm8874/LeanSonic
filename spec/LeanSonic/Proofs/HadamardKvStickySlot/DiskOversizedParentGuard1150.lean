/-
  LeanSonic — NVMe Oversized Incoming Snapshot Parent Protection (#1150)
  ======================================================================
  Formalizes pre-eviction single-snapshot total-budget admission before `#966`
  `drop_superseded` on both RAM (`PromptParkPool`) and NVMe (`StreamingDiskParkStore`).

  When an extended conversation snapshot `Y` has exact stream-park byte length `y > D`
  (or `exactBytesKnown = false` / `y = 0`), `Y` can NEVER fit in total disk budget `D`.
  Rejecting BEFORE calling `#966` `drop_superseded` preserves restorable parent `X`
  intact on both RAM and disk with `0` D2H bytes, `0` NVMe writes, and `0` unlinks,
  while allowing `y = D` (and free-space shortages with `0 < y <= D`) to proceed
  normally through `#966` and `#1131`.
-/

import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR
import LeanSonic.Proofs.HadamardKvStickySlot.DiskEvictAndPrefixReuse

namespace LeanSonic.Proofs.DiskOversizedParentGuard1150

open LeanSonic.Core.LowRustIR

/-- Pure total-budget admission gate executed BEFORE `#966` `drop_superseded` on RAM/NVMe (`#1150`).
    Returns `true` iff the exact incoming stream-park byte length is known, strictly positive,
    and fits within the total NVMe budget `diskBudgetBytes` (`0 < incomingBytes ≤ diskBudgetBytes`). -/
def canProceedDiskParkSuperseded1150Spec
    (exactBytesKnown : Bool)
    (incomingBytes diskBudgetBytes : Nat) : Bool :=
  exactBytesKnown && decide (0 < incomingBytes) && decide (incomingBytes ≤ diskBudgetBytes)

/-- Minimal two-tier store state tracking preserved parent entries and I/O counters (`#1150`). -/
structure TwoTierParkState1150 where
  ramEntries : Nat
  diskEntries : Nat
  parentFileIntact : Bool
  parentHashIntact : Bool
  parentReuseCount : Nat
  accountedBytes : Nat
  d2hBytes : Nat
  writeBytes : Nat
  unlinkCount : Nat
  deriving DecidableEq

/-- Transition modeling `#1150` pre-guard: when `canProceedDiskParkSuperseded1150Spec` is `false`,
    both RAM and disk `drop_superseded` plus D2H/write/unlink are skipped (exact identity). -/
def stepOversizedGuard1150
    (exactBytesKnown : Bool)
    (incomingBytes diskBudgetBytes : Nat)
    (st : TwoTierParkState1150)
    (onProceed : TwoTierParkState1150 → TwoTierParkState1150) : TwoTierParkState1150 :=
  if canProceedDiskParkSuperseded1150Spec exactBytesKnown incomingBytes diskBudgetBytes then
    onProceed st
  else
    st

/-- **Theorem 1 (`disk_oversized_preserves_parent_1150`, Issue #1150 — `y > D` Non-Destructiveness)**:
    Whenever `diskBudgetBytes < incomingBytes` (`y > D`), the pre-guard returns `false` and
    leaves RAM/disk parent entries, file/hash/reuse metadata, accounting, and I/O counters
    (`d2hBytes`, `writeBytes`, `unlinkCount`) 100% unchanged. -/
theorem disk_oversized_preserves_parent_1150
    (exactBytesKnown : Bool)
    (incomingBytes diskBudgetBytes : Nat)
    (st : TwoTierParkState1150)
    (onProceed : TwoTierParkState1150 → TwoTierParkState1150)
    (hOver : diskBudgetBytes < incomingBytes) :
    canProceedDiskParkSuperseded1150Spec exactBytesKnown incomingBytes diskBudgetBytes = false ∧
    stepOversizedGuard1150 exactBytesKnown incomingBytes diskBudgetBytes st onProceed = st := by
  have hNotLe : ¬ (incomingBytes ≤ diskBudgetBytes) := Nat.not_le_of_gt hOver
  have hFalse : canProceedDiskParkSuperseded1150Spec exactBytesKnown incomingBytes diskBudgetBytes = false := by
    unfold canProceedDiskParkSuperseded1150Spec
    simp [hNotLe]
  exact ⟨hFalse, by simp [stepOversizedGuard1150, hFalse]⟩

/-- **Theorem 2 (`disk_unknown_size_preserves_parent_1150`, Issue #1150 — Uncomputable Size Fail-Closed)**:
    Whenever exact incoming stream-park byte size cannot be computed (`exactBytesKnown = false`),
    the pre-guard returns `false` and never drops parent history `X`. -/
theorem disk_unknown_size_preserves_parent_1150
    (incomingBytes diskBudgetBytes : Nat)
    (st : TwoTierParkState1150)
    (onProceed : TwoTierParkState1150 → TwoTierParkState1150) :
    canProceedDiskParkSuperseded1150Spec false incomingBytes diskBudgetBytes = false ∧
    stepOversizedGuard1150 false incomingBytes diskBudgetBytes st onProceed = st := by
  simp [canProceedDiskParkSuperseded1150Spec, stepOversizedGuard1150]

/-- **Theorem 3 (`disk_empty_size_preserves_parent_1150`, Issue #1150 — Zero-Byte Fail-Closed)**:
    An empty incoming snapshot (`incomingBytes = 0`) never triggers `#966` deletion of parent `X`. -/
theorem disk_empty_size_preserves_parent_1150
    (exactBytesKnown : Bool)
    (diskBudgetBytes : Nat)
    (st : TwoTierParkState1150)
    (onProceed : TwoTierParkState1150 → TwoTierParkState1150) :
    canProceedDiskParkSuperseded1150Spec exactBytesKnown 0 diskBudgetBytes = false ∧
    stepOversizedGuard1150 exactBytesKnown 0 diskBudgetBytes st onProceed = st := by
  simp [canProceedDiskParkSuperseded1150Spec, stepOversizedGuard1150]

/-- **Theorem 4 (`disk_exact_budget_passes_1150`, Issue #1150 — Exact Boundary `y = D` Pass)**:
    At the exact boundary `incomingBytes = diskBudgetBytes > 0` with `exactBytesKnown = true`,
    the pre-guard passes (`true`) so `#966` / `#1131` can reclaim and admit `Y`. -/
theorem disk_exact_budget_passes_1150
    (diskBudgetBytes : Nat)
    (hPos : 0 < diskBudgetBytes) :
    canProceedDiskParkSuperseded1150Spec true diskBudgetBytes diskBudgetBytes = true := by
  unfold canProceedDiskParkSuperseded1150Spec
  simp [hPos]

/-- **Theorem 5 (`disk_free_shortage_distinguished_from_oversize_1150`, Issue #1150)**:
    Distinguishes insufficient free space (`diskBudgetBytes < usedBytes + incomingBytes` while
    `0 < incomingBytes ≤ diskBudgetBytes`) from total-budget excess (`diskBudgetBytes < incomingBytes`):
    free-space shortages still pass the pre-guard so `#966` / `#1131` proceed unchanged. -/
theorem disk_free_shortage_distinguished_from_oversize_1150
    (usedBytes incomingBytes diskBudgetBytes : Nat)
    (hPos : 0 < incomingBytes)
    (hFitsTotal : incomingBytes ≤ diskBudgetBytes)
    (_hFreeShort : diskBudgetBytes < usedBytes + incomingBytes) :
    canProceedDiskParkSuperseded1150Spec true incomingBytes diskBudgetBytes = true := by
  unfold canProceedDiskParkSuperseded1150Spec
  simp [hPos, hFitsTotal]

/-! ### Layer 2 `LowRustIR` Guard Function (`#1150`) -/

def irCanProceedDiskParkSuperseded1150Expr : BoolExpr :=
  .and
    (.and (.var "exact_bytes_known") (.lt (.lit 0) (.var "incoming_bytes")))
    (.le (.var "incoming_bytes") (.var "disk_budget_bytes"))

def irCanProceedDiskParkSuperseded1150Fn : FnDecl :=
  { name := "can_proceed_disk_park_superseded_1150_ir"
    doc := "Lean SSOT #1150: allow #966 drop_superseded + NVMe stream-park iff exact_bytes_known && 0 < incoming_bytes && incoming_bytes <= disk_budget_bytes."
    params :=
      [ ("exact_bytes_known", .bool)
      , ("incoming_bytes", .u64)
      , ("disk_budget_bytes", .u64) ]
    body := .retBool irCanProceedDiskParkSuperseded1150Expr }

def diskOversizedParentGuard1150Fns : List FnDecl :=
  [ irCanProceedDiskParkSuperseded1150Fn ]

/-- **Theorem 6 (`ir_can_proceed_disk_park_superseded_1150_exact`, Issue #1150 — Exact LowRustIR Parity)**:
    `can_proceed_disk_park_superseded_1150_ir` is bit-for-bit identical to
    `canProceedDiskParkSuperseded1150Spec` for all `u64`-bounded inputs. -/
theorem ir_can_proceed_disk_park_superseded_1150_exact
    (exactBytesKnown : Bool)
    (incomingBytes diskBudgetBytes : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "incoming_bytes" then incomingBytes
          else if s == "disk_budget_bytes" then diskBudgetBytes
          else 0
        boolVal := fun s =>
          if s == "exact_bytes_known" then exactBytesKnown else false }
    evalBool env irCanProceedDiskParkSuperseded1150Expr =
      canProceedDiskParkSuperseded1150Spec exactBytesKnown incomingBytes diskBudgetBytes := by
  have h0 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 0 = 0 := by decide
  simp [irCanProceedDiskParkSuperseded1150Expr, canProceedDiskParkSuperseded1150Spec,
    evalBool, evalU64, h0]

end LeanSonic.Proofs.DiskOversizedParentGuard1150
