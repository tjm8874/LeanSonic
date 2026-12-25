/-
  LeanSonic — Qwen4 Park Disk-over-RAM Preference & Muse-Glimmer ATEM Recovery (`#1466`, `#1467`)
  ================================================================================================
  Clean-room Lean 4 LowRustIR formalization (`0 sorry`, `0` custom axioms) for:
    1. Issue `#1466` (`Qwen4/Park`, Strata#11410 clean-room self-audit):
       - `should_prefer_disk_park_over_ram_1466_ir(disk_len, ram_len)`: strictly prefers NVMe
         `StreamingDiskParkStore` over RAM `PromptParkPool` iff `disk_len > ram_len`, keeping ties
         (`disk_len == ram_len`) in zero-I/O RAM.
       - `should_fallback_ram_after_disk_fail_1466_ir(prefer_disk, disk_succeeded, ram_len)`:
         authorizes fail-closed RAM fallback ONLY when disk was preferred, disk restore failed,
         and an intact RAM candidate (`ram_len > 0`) remains.
       - Proves `disk_strictly_longer_than_ram_1466`, `tie_stays_in_ram_1466`, and
         `ram_preserved_on_disk_attempt_1466` (non-destructive RAM preservation during disk try).
    2. Issue `#1467` (`Muse-Glimmer/Serving`, Strata#11397 clean-room self-audit):
       - `mg_atem_invoke_body_end_1467_ir` & `mg_atem_invoke_used_close_1467_ir`: bounds any
         `<atem:invoke>` / `<atem:parameter>` body strictly before the next opening tag
         (`body_end <= next_open_idx` and `body_end <= block_len`), proving zero cross-pairing
         when `</atem:invoke>` or `</atem:parameter>` is omitted.
       - `mg_atem_eof_should_recover_1467_ir`: recovers unclosed `<atem:function_calls>` blocks on
         `<|eot|>` / channel reset / EOF iff `in_atem_block && tools_active && extracted_count > 0`,
         preserving `#1310`/`#1443` fail-closed visibility for undeclared tools, fences, and
         `tool_choice: "none"`.
-/

import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.HardeningAudit1466_1467

open LeanSonic.Core.LowRustIR

-- ============================================================================
-- 1. `#1466` Qwen4 Park: Disk-over-RAM Strict Length Preference & RAM Preservation
-- ============================================================================

def shouldPreferDiskParkOverRam1466 (diskLen ramLen : Nat) : Bool :=
  decide (ramLen < diskLen)

def shouldFallbackRamAfterDiskFail1466
    (preferDisk diskSucceeded : Bool) (ramLen : Nat) : Bool :=
  preferDisk && !diskSucceeded && decide (0 < ramLen)

def irShouldPreferDiskParkOverRam1466Expr : BoolExpr :=
  .lt (.var "ram_len") (.var "disk_len")

def irShouldPreferDiskParkOverRam1466Fn : FnDecl :=
  { name := "should_prefer_disk_park_over_ram_1466_ir"
    doc := "SSOT #1466: prefer NVMe StreamingDiskParkStore over RAM PromptParkPool iff disk_len > ram_len (ties stay in zero-I/O RAM)."
    params := [("disk_len", .u64), ("ram_len", .u64)]
    body := .retBool irShouldPreferDiskParkOverRam1466Expr }

def irShouldFallbackRamAfterDiskFail1466Expr : BoolExpr :=
  .and (.var "prefer_disk")
    (.and (.not (.var "disk_succeeded")) (.lt (.lit 0) (.var "ram_len")))

def irShouldFallbackRamAfterDiskFail1466Fn : FnDecl :=
  { name := "should_fallback_ram_after_disk_fail_1466_ir"
    doc := "SSOT #1466: fall back to intact RAM candidate iff disk was preferred, disk restore failed, and ram_len > 0."
    params := [("prefer_disk", .bool), ("disk_succeeded", .bool), ("ram_len", .u64)]
    body := .retBool irShouldFallbackRamAfterDiskFail1466Expr }

theorem disk_strictly_longer_than_ram_1466 (diskLen ramLen : Nat) :
    shouldPreferDiskParkOverRam1466 diskLen ramLen = true ↔ diskLen > ramLen := by
  simp [shouldPreferDiskParkOverRam1466]

theorem tie_stays_in_ram_1466 (diskLen ramLen : Nat) (h : diskLen ≤ ramLen) :
    shouldPreferDiskParkOverRam1466 diskLen ramLen = false := by
  simp [shouldPreferDiskParkOverRam1466]
  omega

theorem zero_disk_stays_in_ram_1466 (ramLen : Nat) :
    shouldPreferDiskParkOverRam1466 0 ramLen = false := by
  simp [shouldPreferDiskParkOverRam1466]

theorem scenario_16384_disk_vs_8192_ram_1466 :
    shouldPreferDiskParkOverRam1466 16384 8192 = true ∧
    shouldPreferDiskParkOverRam1466 8192 8192 = false ∧
    shouldPreferDiskParkOverRam1466 8192 16384 = false := by
  decide

/-- Abstract tier-selection state machine proving RAM preservation during disk attempt (`#1466`). -/
structure ParkTierOutcome1466 where
  restoredLen : Nat
  usedDisk : Bool
  ramEntryIntact : Bool
  deriving Repr, DecidableEq

def resolveParkTierModel1466
    (diskLen ramLen : Nat) (diskRestoreOk : Bool) : ParkTierOutcome1466 :=
  if shouldPreferDiskParkOverRam1466 diskLen ramLen then
    if diskRestoreOk then
      { restoredLen := diskLen, usedDisk := true, ramEntryIntact := true }
    else if shouldFallbackRamAfterDiskFail1466 true false ramLen then
      { restoredLen := ramLen, usedDisk := false, ramEntryIntact := false }
    else
      { restoredLen := 0, usedDisk := false, ramEntryIntact := true }
  else if ramLen > 0 then
    { restoredLen := ramLen, usedDisk := false, ramEntryIntact := false }
  else if diskLen > 0 && diskRestoreOk then
    { restoredLen := diskLen, usedDisk := true, ramEntryIntact := true }
  else
    { restoredLen := 0, usedDisk := false, ramEntryIntact := true }

theorem ram_preserved_on_disk_attempt_1466
    (diskLen ramLen : Nat) (hLong : diskLen > ramLen) :
    let okOut := resolveParkTierModel1466 diskLen ramLen true
    let failOut := resolveParkTierModel1466 diskLen ramLen false
    okOut.usedDisk = true ∧
    okOut.restoredLen = diskLen ∧
    okOut.ramEntryIntact = true ∧
    (ramLen > 0 → failOut.usedDisk = false ∧ failOut.restoredLen = ramLen) := by
  have hPref : shouldPreferDiskParkOverRam1466 diskLen ramLen = true := by
    simp [shouldPreferDiskParkOverRam1466, hLong]
  refine ⟨?_, ?_, ?_, ?_⟩
  · simp [resolveParkTierModel1466, hPref]
  · simp [resolveParkTierModel1466, hPref]
  · simp [resolveParkTierModel1466, hPref]
  · intro hRam
    have hFb : shouldFallbackRamAfterDiskFail1466 true false ramLen = true := by
      simp [shouldFallbackRamAfterDiskFail1466, hRam]
    simp [resolveParkTierModel1466, hPref, hFb]

theorem tie_uses_ram_zero_disk_io_1466
    (len : Nat) (hPos : len > 0) (diskOk : Bool) :
    let out := resolveParkTierModel1466 len len diskOk
    out.usedDisk = false ∧ out.restoredLen = len := by
  have hTie : shouldPreferDiskParkOverRam1466 len len = false :=
    tie_stays_in_ram_1466 len len (Nat.le_refl len)
  simp [resolveParkTierModel1466, hTie, hPos]

theorem ir_should_prefer_disk_park_over_ram_1466_exact (diskLen ramLen : Nat) :
    evalBool
      { u64Val := fun k => if k == "disk_len" then diskLen else if k == "ram_len" then ramLen else 0
        boolVal := fun _ => false }
      irShouldPreferDiskParkOverRam1466Expr =
      shouldPreferDiskParkOverRam1466 diskLen ramLen := rfl

theorem ir_should_fallback_ram_after_disk_fail_1466_exact
    (preferDisk diskSucceeded : Bool) (ramLen : Nat) :
    evalBool
      { u64Val := fun k => if k == "ram_len" then ramLen else 0
        boolVal := fun k =>
          if k == "prefer_disk" then preferDisk
          else if k == "disk_succeeded" then diskSucceeded
          else false }
      irShouldFallbackRamAfterDiskFail1466Expr =
      shouldFallbackRamAfterDiskFail1466 preferDisk diskSucceeded ramLen := by
  cases preferDisk <;> cases diskSucceeded <;> rfl

-- ============================================================================
-- 2. `#1467` Muse-Glimmer ATEM Non-Crossing Span & EOF Recovery
-- ============================================================================

def mgAtemSpanCap1467 (nextOpenIdx : Nat) (hasNextOpen : Bool) (blockLen : Nat) : Nat :=
  if hasNextOpen && decide (nextOpenIdx < blockLen) then nextOpenIdx else blockLen

def mgAtemInvokeUsedClose1467
    (closeIdx : Nat) (hasClose : Bool)
    (nextOpenIdx : Nat) (hasNextOpen : Bool) (blockLen : Nat) : Bool :=
  let cap := mgAtemSpanCap1467 nextOpenIdx hasNextOpen blockLen
  hasClose && decide (closeIdx ≤ cap)

def mgAtemInvokeBodyEnd1467
    (closeIdx : Nat) (hasClose : Bool)
    (nextOpenIdx : Nat) (hasNextOpen : Bool) (blockLen : Nat) : Nat :=
  let cap := mgAtemSpanCap1467 nextOpenIdx hasNextOpen blockLen
  if hasClose && decide (closeIdx ≤ cap) then closeIdx else cap

def mgAtemEofShouldRecover1467
    (inAtemBlock toolsActive : Bool) (extractedCount : Nat) : Bool :=
  inAtemBlock && toolsActive && decide (0 < extractedCount)

def irMgAtemSpanCap1467Expr : U64Expr :=
  .ite (.and (.var "has_next_open") (.lt (.var "next_open_idx") (.var "block_len")))
    (.var "next_open_idx")
    (.var "block_len")

def irMgAtemInvokeUsedClose1467Expr : BoolExpr :=
  .and (.var "has_close") (.le (.var "close_idx") irMgAtemSpanCap1467Expr)

def irMgAtemInvokeUsedClose1467Fn : FnDecl :=
  { name := "mg_atem_invoke_used_close_1467_ir"
    doc := "SSOT #1467: true iff </atem:invoke> (or </atem:parameter>) occurred at or before the next sibling opener and within block_len."
    params :=
      [ ("close_idx", .u64), ("has_close", .bool)
      , ("next_open_idx", .u64), ("has_next_open", .bool)
      , ("block_len", .u64) ]
    body := .retBool irMgAtemInvokeUsedClose1467Expr }

def irMgAtemInvokeBodyEnd1467Expr : U64Expr :=
  .ite irMgAtemInvokeUsedClose1467Expr (.var "close_idx") irMgAtemSpanCap1467Expr

def irMgAtemInvokeBodyEnd1467Fn : FnDecl :=
  { name := "mg_atem_invoke_body_end_1467_ir"
    doc := "SSOT #1467: non-crossing end offset for an <atem:invoke> or <atem:parameter> body, strictly bounded by min(next_open_idx, block_len)."
    params :=
      [ ("close_idx", .u64), ("has_close", .bool)
      , ("next_open_idx", .u64), ("has_next_open", .bool)
      , ("block_len", .u64) ]
    body := .retU64 irMgAtemInvokeBodyEnd1467Expr }

def irMgAtemEofShouldRecover1467Expr : BoolExpr :=
  .and (.var "in_atem_block")
    (.and (.var "tools_active") (.lt (.lit 0) (.var "extracted_count")))

def irMgAtemEofShouldRecover1467Fn : FnDecl :=
  { name := "mg_atem_eof_should_recover_1467_ir"
    doc := "SSOT #1467: recover unclosed ATEM block on <|eot|>/reset/EOF iff inside ATEM block, tools are active, and >= 1 declared call was extracted."
    params := [("in_atem_block", .bool), ("tools_active", .bool), ("extracted_count", .u64)]
    body := .retBool irMgAtemEofShouldRecover1467Expr }

theorem mg_atem_span_cap_le_block_len_1467
    (nextOpenIdx : Nat) (hasNextOpen : Bool) (blockLen : Nat) :
    mgAtemSpanCap1467 nextOpenIdx hasNextOpen blockLen ≤ blockLen := by
  unfold mgAtemSpanCap1467
  cases hasNextOpen <;> simp
  split <;> omega

theorem mg_atem_invoke_body_end_le_block_len_1467
    (closeIdx : Nat) (hasClose : Bool)
    (nextOpenIdx : Nat) (hasNextOpen : Bool) (blockLen : Nat) :
    mgAtemInvokeBodyEnd1467 closeIdx hasClose nextOpenIdx hasNextOpen blockLen ≤ blockLen := by
  have hCap := mg_atem_span_cap_le_block_len_1467 nextOpenIdx hasNextOpen blockLen
  unfold mgAtemInvokeBodyEnd1467
  cases hasClose <;> simp
  · exact hCap
  · split
    · rename_i hLe; exact Nat.le_trans hLe hCap
    · exact hCap

/-- Core non-crossing theorem (`#1467`): an unclosed `<atem:invoke>` can NEVER cross into a
    subsequent `<atem:invoke>` even when a later `</atem:invoke>` exists past `nextOpenIdx`. -/
theorem mg_atem_invoke_body_end_le_next_open_1467
    (closeIdx : Nat) (hasClose : Bool) (nextOpenIdx blockLen : Nat)
    (hBound : nextOpenIdx ≤ blockLen) :
    mgAtemInvokeBodyEnd1467 closeIdx hasClose nextOpenIdx true blockLen ≤ nextOpenIdx := by
  have hCap : mgAtemSpanCap1467 nextOpenIdx true blockLen = nextOpenIdx := by
    unfold mgAtemSpanCap1467
    by_cases hLt : nextOpenIdx < blockLen
    · simp [hLt]
    · have hEq : nextOpenIdx = blockLen := by omega
      simp [hEq]
  unfold mgAtemInvokeBodyEnd1467
  rw [hCap]
  cases hasClose <;> simp
  split
  · assumption
  · exact Nat.le_refl _

/-- Backward-compatibility theorem (`#1310`): well-formed closed calls before `nextOpenIdx`
    return the exact `closeIdx` with `usedClose = true`. -/
theorem mg_atem_invoke_closed_before_next_exact_1467
    (closeIdx nextOpenIdx blockLen : Nat) (hasNextOpen : Bool)
    (hCloseLeCap : closeIdx ≤ mgAtemSpanCap1467 nextOpenIdx hasNextOpen blockLen) :
    mgAtemInvokeBodyEnd1467 closeIdx true nextOpenIdx hasNextOpen blockLen = closeIdx ∧
    mgAtemInvokeUsedClose1467 closeIdx true nextOpenIdx hasNextOpen blockLen = true := by
  simp [mgAtemInvokeBodyEnd1467, mgAtemInvokeUsedClose1467, hCloseLeCap]

/-- Cross-pair prevention theorem (`#1467`): if `closeIdx > nextOpenIdx` (belonging to invoke #2),
    invoke #1 caps at `nextOpenIdx` and reports `usedClose = false` so invoke #2 is parsed cleanly. -/
theorem mg_atem_invoke_cross_pair_blocked_1467
    (closeIdx nextOpenIdx blockLen : Nat)
    (hNextLt : nextOpenIdx < blockLen) (hClosePast : nextOpenIdx < closeIdx) :
    mgAtemInvokeBodyEnd1467 closeIdx true nextOpenIdx true blockLen = nextOpenIdx ∧
    mgAtemInvokeUsedClose1467 closeIdx true nextOpenIdx true blockLen = false := by
  have hNotLe : ¬ (closeIdx ≤ nextOpenIdx) := by omega
  simp [mgAtemInvokeBodyEnd1467, mgAtemInvokeUsedClose1467, mgAtemSpanCap1467, hNextLt, hNotLe]

theorem mg_atem_eof_recover_requires_tools_active_1467
    (inAtemBlock : Bool) (extractedCount : Nat) :
    mgAtemEofShouldRecover1467 inAtemBlock false extractedCount = false := by
  cases inAtemBlock <;> rfl

theorem mg_atem_eof_recover_requires_in_block_1467
    (toolsActive : Bool) (extractedCount : Nat) :
    mgAtemEofShouldRecover1467 false toolsActive extractedCount = false := rfl

theorem mg_atem_eof_recover_requires_extracted_1467
    (inAtemBlock toolsActive : Bool) :
    mgAtemEofShouldRecover1467 inAtemBlock toolsActive 0 = false := by
  cases inAtemBlock <;> cases toolsActive <;> rfl

theorem ir_mg_atem_invoke_used_close_1467_exact
    (closeIdx : Nat) (hasClose : Bool)
    (nextOpenIdx : Nat) (hasNextOpen : Bool) (blockLen : Nat) :
    evalBool
      { u64Val := fun k =>
          if k == "close_idx" then closeIdx
          else if k == "next_open_idx" then nextOpenIdx
          else if k == "block_len" then blockLen
          else 0
        boolVal := fun k =>
          if k == "has_close" then hasClose
          else if k == "has_next_open" then hasNextOpen
          else false }
      irMgAtemInvokeUsedClose1467Expr =
      mgAtemInvokeUsedClose1467 closeIdx hasClose nextOpenIdx hasNextOpen blockLen := by
  cases hasClose <;> cases hasNextOpen <;> simp [
    evalBool, evalU64, irMgAtemInvokeUsedClose1467Expr, irMgAtemSpanCap1467Expr,
    mgAtemInvokeUsedClose1467, mgAtemSpanCap1467]

theorem ir_mg_atem_invoke_body_end_1467_exact
    (closeIdx : Nat) (hasClose : Bool)
    (nextOpenIdx : Nat) (hasNextOpen : Bool) (blockLen : Nat) :
    evalU64
      { u64Val := fun k =>
          if k == "close_idx" then closeIdx
          else if k == "next_open_idx" then nextOpenIdx
          else if k == "block_len" then blockLen
          else 0
        boolVal := fun k =>
          if k == "has_close" then hasClose
          else if k == "has_next_open" then hasNextOpen
          else false }
      irMgAtemInvokeBodyEnd1467Expr =
      mgAtemInvokeBodyEnd1467 closeIdx hasClose nextOpenIdx hasNextOpen blockLen := by
  cases hasClose <;> cases hasNextOpen <;> simp [
    evalBool, evalU64, irMgAtemInvokeBodyEnd1467Expr, irMgAtemInvokeUsedClose1467Expr,
    irMgAtemSpanCap1467Expr, mgAtemInvokeBodyEnd1467, mgAtemSpanCap1467]

theorem ir_mg_atem_eof_should_recover_1467_exact
    (inAtemBlock toolsActive : Bool) (extractedCount : Nat) :
    evalBool
      { u64Val := fun k => if k == "extracted_count" then extractedCount else 0
        boolVal := fun k =>
          if k == "in_atem_block" then inAtemBlock
          else if k == "tools_active" then toolsActive
          else false }
      irMgAtemEofShouldRecover1467Expr =
      mgAtemEofShouldRecover1467 inAtemBlock toolsActive extractedCount := by
  cases inAtemBlock <;> cases toolsActive <;> rfl

-- ============================================================================
-- 3. Export List
-- ============================================================================

def hardeningAudit1466_1467Fns : List FnDecl :=
  [ irShouldPreferDiskParkOverRam1466Fn
  , irShouldFallbackRamAfterDiskFail1466Fn
  , irMgAtemInvokeUsedClose1467Fn
  , irMgAtemInvokeBodyEnd1467Fn
  , irMgAtemEofShouldRecover1467Fn
  ]

end LeanSonic.Proofs.HardeningAudit1466_1467
