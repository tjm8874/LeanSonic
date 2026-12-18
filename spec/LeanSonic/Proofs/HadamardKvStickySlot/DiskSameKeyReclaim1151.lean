/-
  LeanSonic — NVMe Same-Key Same-Size Overwrite Reclaim Before Unrelated Eviction (#1151)
  =======================================================================================
  Formalizes pre-eviction same-key same-size replacement in `StreamingDiskParkStore`.

  When NVMe holds `[X, old_Y]` under budget `D` (e.g. `2s <= D < 3s`) and a fresh snapshot
  `new_Y` with identical `(model, quant, adapter, loop, key, tokens, total_bytes)` and pure-
  prefill provenance arrives while `open_read = 0`, `queued_write = 0`, `pending_unlinks = 0`:
  1. Reclaiming `old_Y` physically via `#1119` classified unlink BEFORE `evict_lru_for_write`
     restores enough budget (`(totalDiskBytes - oldEntryBytes) + newWriteBytes = totalDiskBytes <= D`)
     so `new_Y` is admitted with ZERO eviction of unrelated `X`, inheriting `old_Y.reuse_count` once.
  2. If physical unlink of `old_Y` fails (`totalDiskBytes` unchanged, tombstone queued),
     `#1022` admission remains false and the write aborts WITHOUT evicting unrelated `X`.
  3. No accounting headroom is ever credited before physical unlink confirmation, and no
     double-reclaim or unverified publication on write abort can occur.
-/

import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR
import LeanSonic.Proofs.HadamardKvStickySlot.DiskEvictAndPrefixReuse

namespace LeanSonic.Proofs.DiskSameKeyReclaim1151

open LeanSonic.Core.LowRustIR

/-- Pure admission guard for reclaiming an existing identical-key, identical-tokens,
    identical-size pure-prefill NVMe entry `old_Y` BEFORE `evict_lru_for_write` (`#1151`).
    Uses overflow-free headroom test `diskBudgetBytes - totalDiskBytes < newWriteBytes`
    guarded by `totalDiskBytes ≤ diskBudgetBytes`. -/
def canReclaimSameKeyOverwrite1151Spec
    (openReadBytes queuedWriteBytes pendingUnlinks : Nat)
    (sameKeyAndTokens sameSize bothPure : Bool)
    (totalDiskBytes oldEntryBytes newWriteBytes diskBudgetBytes : Nat) : Bool :=
  decide (openReadBytes = 0) &&
  decide (queuedWriteBytes = 0) &&
  decide (pendingUnlinks = 0) &&
  sameKeyAndTokens &&
  sameSize &&
  bothPure &&
  decide (0 < newWriteBytes) &&
  decide (oldEntryBytes = newWriteBytes) &&
  decide (oldEntryBytes ≤ totalDiskBytes) &&
  decide (totalDiskBytes ≤ diskBudgetBytes) &&
  decide (diskBudgetBytes - totalDiskBytes < newWriteBytes)

/-- Accounting transition after physical `#1119` classified removal of `old_Y` (`#1151`).
    Returns `(newTotalDiskBytes, canAdmitNow, mustAbortWithoutEvictingX, pendingTombstones)`. -/
def postSameKeyUnlink1151
    (unlinkMainGone : Bool)
    (totalDiskBytes oldEntryBytes newWriteBytes diskBudgetBytes : Nat) :
    Nat × Bool × Bool × Nat :=
  if unlinkMainGone then
    let after := totalDiskBytes - oldEntryBytes
    let fits := decide (after + newWriteBytes ≤ diskBudgetBytes)
    (after, fits, !fits, 0)
  else
    let fits := decide (totalDiskBytes + newWriteBytes ≤ diskBudgetBytes)
    (totalDiskBytes, fits, !fits, 1)

/-- Final committed store accounting after write completion vs write abort (`#1151`). -/
def postSameKeyWrite1151
    (writeCommitted : Bool)
    (afterUnlinkDiskBytes newWriteBytes : Nat)
    (otherCount : Nat)
    (inheritedReuse : Nat) : Nat × Nat × Nat :=
  if writeCommitted then
    (afterUnlinkDiskBytes + newWriteBytes, otherCount + 1, inheritedReuse)
  else
    (afterUnlinkDiskBytes, otherCount, 0)

/-- **Theorem 1 (`same_key_reclaim_fits_without_evicting_unrelated_1151`, Issue #1151)**:
    When `canReclaimSameKeyOverwrite1151Spec` holds and physical `#1119` unlink confirms
    `old_Y` is removed (`unlinkMainGone = true`), `#1022` admission immediately succeeds
    (`canAdmitNow = true`, `mustAbort = false`, `pendingTombstones = 0`) and committing
    `new_Y` restores exact unique billing `after + newWriteBytes = totalDiskBytes ≤ diskBudgetBytes`
    with zero eviction of unrelated entries `X`. -/
theorem same_key_reclaim_fits_without_evicting_unrelated_1151
    (openReadBytes queuedWriteBytes pendingUnlinks : Nat)
    (sameKeyAndTokens sameSize bothPure : Bool)
    (totalDiskBytes oldEntryBytes newWriteBytes diskBudgetBytes : Nat)
    (hGuard : canReclaimSameKeyOverwrite1151Spec
      openReadBytes queuedWriteBytes pendingUnlinks
      sameKeyAndTokens sameSize bothPure
      totalDiskBytes oldEntryBytes newWriteBytes diskBudgetBytes = true) :
    let res := postSameKeyUnlink1151 true totalDiskBytes oldEntryBytes newWriteBytes diskBudgetBytes
    res.2.1 = true ∧
    res.2.2.1 = false ∧
    res.2.2.2 = 0 ∧
    res.1 + newWriteBytes = totalDiskBytes ∧
    res.1 + newWriteBytes ≤ diskBudgetBytes := by
  unfold canReclaimSameKeyOverwrite1151Spec at hGuard
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hGuard
  rcases hGuard with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨_, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, hEqSz⟩, hLeTot⟩, hTotBud⟩, _⟩
  have hSum : totalDiskBytes - oldEntryBytes + newWriteBytes = totalDiskBytes := by omega
  simp [postSameKeyUnlink1151, hSum, hTotBud]

/-- **Theorem 2 (`same_key_unlink_fail_aborts_without_evicting_x_1151`, Issue #1151)**:
    When `canReclaimSameKeyOverwrite1151Spec` holds and physical `#1119` unlink fails
    (`unlinkMainGone = false`), disk accounting stays at `totalDiskBytes` (no phantom free
    space), `pendingTombstones = 1`, `#1022` admission is `false`, and `mustAbortWithoutEvictingX`
    is `true` so unrelated `X` is never evicted. -/
theorem same_key_unlink_fail_aborts_without_evicting_x_1151
    (openReadBytes queuedWriteBytes pendingUnlinks : Nat)
    (sameKeyAndTokens sameSize bothPure : Bool)
    (totalDiskBytes oldEntryBytes newWriteBytes diskBudgetBytes : Nat)
    (hGuard : canReclaimSameKeyOverwrite1151Spec
      openReadBytes queuedWriteBytes pendingUnlinks
      sameKeyAndTokens sameSize bothPure
      totalDiskBytes oldEntryBytes newWriteBytes diskBudgetBytes = true) :
    let res := postSameKeyUnlink1151 false totalDiskBytes oldEntryBytes newWriteBytes diskBudgetBytes
    res.1 = totalDiskBytes ∧
    res.2.1 = false ∧
    res.2.2.1 = true ∧
    res.2.2.2 = 1 := by
  unfold canReclaimSameKeyOverwrite1151Spec at hGuard
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hGuard
  rcases hGuard with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨_, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, hTotBud⟩, hShort⟩
  have hNotFits : ¬ (totalDiskBytes + newWriteBytes ≤ diskBudgetBytes) := by omega
  simp [postSameKeyUnlink1151, hNotFits]

/-- **Theorem 3 (`same_key_reclaim_blocks_active_transfer_or_pending_1151`, Issue #1151)**:
    Any active open read, queued write, or pending `#1106` unlink tombstone strictly disables
    pre-eviction same-key reclaim. -/
theorem same_key_reclaim_blocks_active_transfer_or_pending_1151
    (openReadBytes queuedWriteBytes pendingUnlinks : Nat)
    (sameKeyAndTokens sameSize bothPure : Bool)
    (totalDiskBytes oldEntryBytes newWriteBytes diskBudgetBytes : Nat)
    (hBusy : 0 < openReadBytes ∨ 0 < queuedWriteBytes ∨ 0 < pendingUnlinks) :
    canReclaimSameKeyOverwrite1151Spec
      openReadBytes queuedWriteBytes pendingUnlinks
      sameKeyAndTokens sameSize bothPure
      totalDiskBytes oldEntryBytes newWriteBytes diskBudgetBytes = false := by
  unfold canReclaimSameKeyOverwrite1151Spec
  rcases hBusy with hR | hQ | hP
  · have hNe : openReadBytes ≠ 0 := Nat.ne_of_gt hR
    simp [hNe]
  · have hNe : queuedWriteBytes ≠ 0 := Nat.ne_of_gt hQ
    simp [hNe]
  · have hNe : pendingUnlinks ≠ 0 := Nat.ne_of_gt hP
    simp [hNe]

/-- **Theorem 4 (`same_key_reclaim_requires_identity_size_purity_1151`, Issue #1151)**:
    Any mismatch in key/tokens, byte length, or pure-prefill provenance strictly blocks
    same-key overwrite reclaim. -/
theorem same_key_reclaim_requires_identity_size_purity_1151
    (openReadBytes queuedWriteBytes pendingUnlinks : Nat)
    (sameKeyAndTokens sameSize bothPure : Bool)
    (totalDiskBytes oldEntryBytes newWriteBytes diskBudgetBytes : Nat)
    (hMismatch : sameKeyAndTokens = false ∨ sameSize = false ∨ bothPure = false ∨ oldEntryBytes ≠ newWriteBytes) :
    canReclaimSameKeyOverwrite1151Spec
      openReadBytes queuedWriteBytes pendingUnlinks
      sameKeyAndTokens sameSize bothPure
      totalDiskBytes oldEntryBytes newWriteBytes diskBudgetBytes = false := by
  unfold canReclaimSameKeyOverwrite1151Spec
  rcases hMismatch with hK | hS | hP | hB
  · simp [hK]
  · simp [hS]
  · simp [hP]
  · simp [hB]

/-- **Theorem 5 (`same_key_write_abort_publishes_zero_and_preserves_other_1151`, Issue #1151)**:
    If streaming write of `new_Y` aborts (`writeCommitted = false`), no unverified `new_Y` is
    published (`count = otherCount`, accounting stays `afterUnlinkDiskBytes`); on commit
    (`writeCommitted = true`), exactly one `new_Y` is published carrying `inheritedReuse`. -/
theorem same_key_write_abort_publishes_zero_and_preserves_other_1151
    (afterUnlinkDiskBytes newWriteBytes otherCount inheritedReuse : Nat) :
    postSameKeyWrite1151 false afterUnlinkDiskBytes newWriteBytes otherCount inheritedReuse =
      (afterUnlinkDiskBytes, otherCount, 0) ∧
    postSameKeyWrite1151 true afterUnlinkDiskBytes newWriteBytes otherCount inheritedReuse =
      (afterUnlinkDiskBytes + newWriteBytes, otherCount + 1, inheritedReuse) := by
  exact ⟨rfl, rfl⟩

/-! ### Layer 2 `LowRustIR` Guard Function (`#1151`) -/

def irCanReclaimSameKeyOverwrite1151Expr : BoolExpr :=
  .and
    (.and
      (.and
        (.and
          (.and
            (.and
              (.and
                (.and
                  (.and
                    (.and
                      (.eq (.var "open_read_bytes") (.lit 0))
                      (.eq (.var "queued_write_bytes") (.lit 0)))
                    (.eq (.var "pending_unlinks") (.lit 0)))
                  (.var "same_key_and_tokens"))
                (.var "same_size"))
              (.var "both_pure"))
            (.lt (.lit 0) (.var "new_write_bytes")))
          (.eq (.var "old_entry_bytes") (.var "new_write_bytes")))
        (.le (.var "old_entry_bytes") (.var "total_disk_bytes")))
      (.le (.var "total_disk_bytes") (.var "disk_budget_bytes")))
    (.lt (.satSub (.var "disk_budget_bytes") (.var "total_disk_bytes")) (.var "new_write_bytes"))

def irCanReclaimSameKeyOverwrite1151Fn : FnDecl :=
  { name := "can_reclaim_same_key_overwrite_1151_ir"
    doc := "Lean SSOT #1151: reclaim identical-key/tokens/size pure-prefill NVMe entry before evict_lru_for_write iff idle, zero pending unlinks, and reclaiming old_Y alone admits new_Y."
    params :=
      [ ("open_read_bytes", .u64)
      , ("queued_write_bytes", .u64)
      , ("pending_unlinks", .u64)
      , ("same_key_and_tokens", .bool)
      , ("same_size", .bool)
      , ("both_pure", .bool)
      , ("total_disk_bytes", .u64)
      , ("old_entry_bytes", .u64)
      , ("new_write_bytes", .u64)
      , ("disk_budget_bytes", .u64) ]
    body := .retBool irCanReclaimSameKeyOverwrite1151Expr }

def diskSameKeyReclaim1151Fns : List FnDecl :=
  [ irCanReclaimSameKeyOverwrite1151Fn ]

/-- **Theorem 6 (`ir_can_reclaim_same_key_overwrite_1151_exact`, Issue #1151 — Exact LowRustIR Parity)**:
    `can_reclaim_same_key_overwrite_1151_ir` is bit-for-bit identical to
    `canReclaimSameKeyOverwrite1151Spec`. -/
theorem ir_can_reclaim_same_key_overwrite_1151_exact
    (openReadBytes queuedWriteBytes pendingUnlinks : Nat)
    (sameKeyAndTokens sameSize bothPure : Bool)
    (totalDiskBytes oldEntryBytes newWriteBytes diskBudgetBytes : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "open_read_bytes" then openReadBytes
          else if s == "queued_write_bytes" then queuedWriteBytes
          else if s == "pending_unlinks" then pendingUnlinks
          else if s == "total_disk_bytes" then totalDiskBytes
          else if s == "old_entry_bytes" then oldEntryBytes
          else if s == "new_write_bytes" then newWriteBytes
          else if s == "disk_budget_bytes" then diskBudgetBytes
          else 0
        boolVal := fun s =>
          if s == "same_key_and_tokens" then sameKeyAndTokens
          else if s == "same_size" then sameSize
          else if s == "both_pure" then bothPure
          else false }
    evalBool env irCanReclaimSameKeyOverwrite1151Expr =
      canReclaimSameKeyOverwrite1151Spec
        openReadBytes queuedWriteBytes pendingUnlinks
        sameKeyAndTokens sameSize bothPure
        totalDiskBytes oldEntryBytes newWriteBytes diskBudgetBytes := by
  have h0 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 0 = 0 := by decide
  simp [irCanReclaimSameKeyOverwrite1151Expr, canReclaimSameKeyOverwrite1151Spec,
    evalBool, evalU64, h0]

end LeanSonic.Proofs.DiskSameKeyReclaim1151
