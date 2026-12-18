/-
  LeanSonic — NVMe Corrupt + Unlink-Failure Retry & Capacity Reclamation (`#1106`)
  ================================================================================
  Constructive Lean 4 proofs (`0 sorry`, `0 native_decide`, `0` custom axioms) closing the
  capacity-recovery gap reported in `#1106` after `#1097`:
    1. Closed 3-state unlink outcome taxonomy:
         - `0` (`Completed`): both committed `.evict.bin` and `.tmp` are absent/deleted.
         - `1` (`TmpOnlyRemains`): committed `.evict.bin` is absent/deleted, only `.tmp` failed unlink.
         - `2` (`FinalRemains`): committed `.evict.bin` still remains on disk.
    2. Pure specifications + emitted `LowRustIR` guards for outcome classification, retry tracking,
       single-shot reclaimable bytes, next `bytes_reclaimed` flag, corrupt non-restorability, and
       tight-swap scope/prefix matching.
    3. Constructive proofs of:
         - No undercounting while `FinalRemains` (`reclaimable = 0`, `totalDiskBytes` retains full `x`).
         - Zero double-free across `TmpOnlyRemains → Completed` and repeated retries (`alreadyReclaimed`
           monotonically latches `true` on first reclamation, forcing all future `reclaimable = 0`).
         - Corrupt entries are never re-queued into restorable `entries`, yet their disk capacity is
           fully recovered once retry completes so subsequent stores (`y ≤ budget`) succeed.
         - Universal `LowRustIR` equivalence across all 7 emitted Rust guards.
-/

import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.NvmeUnlinkRetry1106

open LeanSonic.Core.LowRustIR

-- ============================================================================
-- 1. Closed 3-State Unlink Outcome Constants & Pure Specifications
-- ============================================================================

def unlinkOutcomeCompleted1106 : Nat := 0
def unlinkOutcomeTmpOnlyRemains1106 : Nat := 1
def unlinkOutcomeFinalRemains1106 : Nat := 2

/-- Classifies `(finalDeleted, tmpDeleted)` into `0 = Completed`, `1 = TmpOnlyRemains`, `2 = FinalRemains`. -/
def nvmeUnlinkClassifyOutcome1106Spec (finalDeleted tmpDeleted : Bool) : Nat :=
  if !finalDeleted then unlinkOutcomeFinalRemains1106
  else if !tmpDeleted then unlinkOutcomeTmpOnlyRemains1106
  else unlinkOutcomeCompleted1106

/-- Returns `true` iff the session must remain in the non-restorable unlink retry queue. -/
def nvmeUnlinkNeedsRetry1106Spec (outcomeTag : Nat) : Bool :=
  decide (outcomeTag ≠ unlinkOutcomeCompleted1106)

/-- Returns bytes safely reclaimable from `total_disk_bytes` right now:
    - `0` whenever `alreadyReclaimed = true` (prevents double-free)
    - `0` whenever `outcomeTag > 1` (`FinalRemains`: prevents undercounting while main file remains)
    - `accountedBytes` iff `!alreadyReclaimed ∧ outcomeTag ≤ 1` (main file is gone). -/
def nvmeUnlinkReclaimableBytes1106Spec
    (outcomeTag accountedBytes : Nat) (alreadyReclaimed : Bool) : Nat :=
  if !alreadyReclaimed && decide (outcomeTag ≤ unlinkOutcomeTmpOnlyRemains1106) then
    accountedBytes
  else
    0

/-- Monotonic next value of `bytes_reclaimed` after applying an unlink outcome. -/
def nvmeUnlinkNextReclaimed1106Spec (outcomeTag : Nat) (alreadyReclaimed : Bool) : Bool :=
  alreadyReclaimed || decide (outcomeTag ≤ unlinkOutcomeTmpOnlyRemains1106)

/-- Corrupt snapshots are NEVER re-queued into restorable `entries` under any unlink outcome. -/
def nvmeCorruptRequeueRestorable1106Spec (_outcomeTag : Nat) : Bool :=
  false

/-- Scope equality predicate for `#1097`/`#1106` tight-swap lookup. -/
def nvmeTightSwapScopeMatches1106Spec (modelEq quantEq adapterEq loopEq : Bool) : Bool :=
  modelEq && quantEq && adapterEq && loopEq

/-- Strict exact-prefix match predicate for `#1097`/`#1106` tight-swap lookup. -/
def nvmeTightSwapExactPrefix1106Spec (heldLen promptLen : Nat) (prefixEq : Bool) : Bool :=
  decide (heldLen < promptLen) && prefixEq

-- ============================================================================
-- 2. Corrupt-Unlink Retry & Capacity-Recovery State Machine
-- ============================================================================

structure CorruptTombstone1106 where
  accountedBytes : Nat
  bytesReclaimed : Bool
  deriving Repr, DecidableEq

structure NvmeRetryStoreState1106 where
  restorableCount : Nat
  totalDiskBytes : Nat
  openReadBytes : Nat
  diskBudget : Nat
  pendingTombstone : Option CorruptTombstone1106
  deriving Repr, DecidableEq

/-- Transition after corrupt `X` read fails and checked unlink returns `(finalDeleted, tmpDeleted)`:
    releases `openReadBytes` (`0` leak), retains un-reclaimed bytes in `totalDiskBytes`, never
    re-adds to `restorableCount`, and records a non-restorable retry tombstone iff `needsRetry`. -/
def applyCorruptUnlink1106
    (s : NvmeRetryStoreState1106) (xBytes : Nat) (finalDeleted tmpDeleted : Bool) :
    NvmeRetryStoreState1106 :=
  let tag := nvmeUnlinkClassifyOutcome1106Spec finalDeleted tmpDeleted
  let reclaim := nvmeUnlinkReclaimableBytes1106Spec tag xBytes false
  let nextRec := nvmeUnlinkNextReclaimed1106Spec tag false
  let needsRetry := nvmeUnlinkNeedsRetry1106Spec tag
  let restorableAdd := if nvmeCorruptRequeueRestorable1106Spec tag then 1 else 0
  { s with
    restorableCount := s.restorableCount + restorableAdd
    openReadBytes := s.openReadBytes - xBytes
    totalDiskBytes := s.totalDiskBytes + (xBytes - reclaim)
    pendingTombstone :=
      if needsRetry then some { accountedBytes := xBytes, bytesReclaimed := nextRec }
      else none }

/-- Single retry attempt on `pendingTombstone` returning `(finalDeleted, tmpDeleted)`. -/
def retryPendingTombstone1106
    (s : NvmeRetryStoreState1106) (finalDeleted tmpDeleted : Bool) :
    NvmeRetryStoreState1106 :=
  match s.pendingTombstone with
  | none => s
  | some t =>
      let tag := nvmeUnlinkClassifyOutcome1106Spec finalDeleted tmpDeleted
      let reclaim := nvmeUnlinkReclaimableBytes1106Spec tag t.accountedBytes t.bytesReclaimed
      let nextRec := nvmeUnlinkNextReclaimed1106Spec tag t.bytesReclaimed
      let needsRetry := nvmeUnlinkNeedsRetry1106Spec tag
      { s with
        totalDiskBytes := s.totalDiskBytes - reclaim
        pendingTombstone :=
          if needsRetry then some { t with bytesReclaimed := nextRec }
          else none }

def canAdmitStore1106 (s : NvmeRetryStoreState1106) (yBytes : Nat) : Bool :=
  decide (s.totalDiskBytes + s.openReadBytes + yBytes ≤ s.diskBudget)

-- ============================================================================
-- 3. Constructive Mathematical Theorems
-- ============================================================================

/-- Theorem 1 (`#1106` No Undercount While Main File Remains): Whenever `finalDeleted = false`,
    classification yields `FinalRemains (2)`, `needsRetry = true`, `reclaimable = 0`, `totalDiskBytes`
    retains the full `xBytes` (no premature capacity release), `restorableCount` stays `0`, and
    the tombstone stays queued for retry. -/
theorem nvme_unlink_final_remains_no_undercount_1106
    (xBytes budget : Nat) (tmpDeleted : Bool)
    (hTight : budget < xBytes + xBytes) :
    let s0 : NvmeRetryStoreState1106 :=
      { restorableCount := 0, totalDiskBytes := 0, openReadBytes := xBytes
      , diskBudget := budget, pendingTombstone := none }
    let s1 := applyCorruptUnlink1106 s0 xBytes false tmpDeleted
    let s2 := retryPendingTombstone1106 s1 true true
    nvmeUnlinkClassifyOutcome1106Spec false tmpDeleted = unlinkOutcomeFinalRemains1106 ∧
    s1.restorableCount = 0 ∧
    s1.openReadBytes = 0 ∧
    s1.totalDiskBytes = xBytes ∧
    s1.pendingTombstone = some { accountedBytes := xBytes, bytesReclaimed := false } ∧
    canAdmitStore1106 s1 xBytes = false ∧
    s2.restorableCount = 0 ∧
    s2.totalDiskBytes = 0 ∧
    s2.pendingTombstone = none := by
  cases tmpDeleted <;>
    simp [applyCorruptUnlink1106, retryPendingTombstone1106, canAdmitStore1106,
      nvmeUnlinkClassifyOutcome1106Spec, nvmeUnlinkReclaimableBytes1106Spec,
      nvmeUnlinkNextReclaimed1106Spec, nvmeUnlinkNeedsRetry1106Spec,
      nvmeCorruptRequeueRestorable1106Spec, unlinkOutcomeCompleted1106,
      unlinkOutcomeTmpOnlyRemains1106, unlinkOutcomeFinalRemains1106] <;>
    omega

/-- Theorem 2 (`#1106` `TmpOnlyRemains → Completed` Zero Double-Free & Subsequent Store Admission):
    When the main file is deleted (`finalDeleted = true`) but `.tmp` unlink fails (`tmpDeleted = false`),
    `xBytes` is reclaimed ONCE (`bytesReclaimed` latches `true`), the tombstone remains queued for
    `.tmp` cleanup, and when retry later completes (`true, true`), `reclaimable = 0` (ZERO double-free,
    even if another valid `yBytes` entry is already accounted in `totalDiskBytes`!). -/
theorem nvme_unlink_tmp_only_then_completed_no_double_free_1106
    (xBytes yBytes budget : Nat) (hYLe : yBytes ≤ budget) :
    let s0 : NvmeRetryStoreState1106 :=
      { restorableCount := 0, totalDiskBytes := 0, openReadBytes := xBytes
      , diskBudget := budget, pendingTombstone := none }
    let s1 := applyCorruptUnlink1106 s0 xBytes true false
    let sWithY : NvmeRetryStoreState1106 := { s1 with totalDiskBytes := s1.totalDiskBytes + yBytes }
    let s2 := retryPendingTombstone1106 sWithY true true
    nvmeUnlinkClassifyOutcome1106Spec true false = unlinkOutcomeTmpOnlyRemains1106 ∧
    s1.restorableCount = 0 ∧
    s1.openReadBytes = 0 ∧
    s1.totalDiskBytes = 0 ∧
    s1.pendingTombstone = some { accountedBytes := xBytes, bytesReclaimed := true } ∧
    canAdmitStore1106 s1 yBytes = true ∧
    s2.totalDiskBytes = yBytes ∧
    s2.pendingTombstone = none := by
  simp [applyCorruptUnlink1106, retryPendingTombstone1106, canAdmitStore1106,
    nvmeUnlinkClassifyOutcome1106Spec, nvmeUnlinkReclaimableBytes1106Spec,
    nvmeUnlinkNextReclaimed1106Spec, nvmeUnlinkNeedsRetry1106Spec,
    nvmeCorruptRequeueRestorable1106Spec, unlinkOutcomeCompleted1106,
    unlinkOutcomeTmpOnlyRemains1106, hYLe]

/-- Theorem 3 (`#1106` Completed Direct Cleanup & Monotonic Single-Shot Reclamation Guard):
    Any call to `nvmeUnlinkReclaimableBytes1106Spec` with `alreadyReclaimed = true` unconditionally
    returns `0`, and `FinalRemains` unconditionally returns `0`. -/
theorem nvme_unlink_reclaimable_single_shot_and_bounded_1106
    (outcomeTag accountedBytes : Nat) (alreadyReclaimed : Bool) :
    nvmeUnlinkReclaimableBytes1106Spec outcomeTag accountedBytes true = 0 ∧
    nvmeUnlinkReclaimableBytes1106Spec unlinkOutcomeFinalRemains1106 accountedBytes alreadyReclaimed = 0 ∧
    nvmeUnlinkReclaimableBytes1106Spec outcomeTag accountedBytes alreadyReclaimed ≤ accountedBytes ∧
    nvmeCorruptRequeueRestorable1106Spec outcomeTag = false := by
  unfold nvmeUnlinkReclaimableBytes1106Spec nvmeCorruptRequeueRestorable1106Spec
    unlinkOutcomeTmpOnlyRemains1106 unlinkOutcomeFinalRemains1106
  refine ⟨by simp, by simp, ?_, rfl⟩
  split <;> omega

-- ============================================================================
-- 4. LowRustIR Codegen + Universal Equivalence
-- ============================================================================

def irNvmeUnlinkClassifyOutcome1106Expr : U64Expr :=
  .ite (.not (.var "final_deleted"))
    (.lit unlinkOutcomeFinalRemains1106)
    (.ite (.not (.var "tmp_deleted"))
      (.lit unlinkOutcomeTmpOnlyRemains1106)
      (.lit unlinkOutcomeCompleted1106))

def irNvmeUnlinkNeedsRetry1106Expr : BoolExpr :=
  .not (.eq (.var "outcome_tag") (.lit unlinkOutcomeCompleted1106))

def irNvmeUnlinkReclaimableBytes1106Expr : U64Expr :=
  .ite (.and (.not (.var "already_reclaimed")) (.le (.var "outcome_tag") (.lit unlinkOutcomeTmpOnlyRemains1106)))
    (.var "accounted_bytes")
    (.lit 0)

def irNvmeUnlinkNextReclaimed1106Expr : BoolExpr :=
  .or (.var "already_reclaimed") (.le (.var "outcome_tag") (.lit unlinkOutcomeTmpOnlyRemains1106))

def irNvmeCorruptRequeueRestorable1106Expr : BoolExpr :=
  .lit false

def irNvmeTightSwapScopeMatches1106Expr : BoolExpr :=
  .and (.var "model_eq")
    (.and (.var "quant_eq")
      (.and (.var "adapter_eq") (.var "loop_eq")))

def irNvmeTightSwapExactPrefix1106Expr : BoolExpr :=
  .and (.lt (.var "held_len") (.var "prompt_len")) (.var "prefix_eq")

def nvmeUnlinkRetry1106Fns : List FnDecl :=
  [ { name := "nvme_unlink_classify_outcome_1106_ir"
      doc := "SSOT #1106 3-state NVMe unlink classifier (0=Completed, 1=TmpOnlyRemains, 2=FinalRemains)."
      params := [("final_deleted", .bool), ("tmp_deleted", .bool)]
      body := .retU64 irNvmeUnlinkClassifyOutcome1106Expr }
  , { name := "nvme_unlink_needs_retry_1106_ir"
      doc := "SSOT #1106 retry-queue membership predicate (true iff outcome_tag != Completed)."
      params := [("outcome_tag", .u64)]
      body := .retBool irNvmeUnlinkNeedsRetry1106Expr }
  , { name := "nvme_unlink_reclaimable_bytes_1106_ir"
      doc := "SSOT #1106 single-shot reclaimable bytes (0 while FinalRemains or already_reclaimed)."
      params := [("outcome_tag", .u64), ("accounted_bytes", .u64), ("already_reclaimed", .bool)]
      body := .retU64 irNvmeUnlinkReclaimableBytes1106Expr }
  , { name := "nvme_unlink_next_reclaimed_1106_ir"
      doc := "SSOT #1106 monotonic latch for tombstone bytes_reclaimed state."
      params := [("outcome_tag", .u64), ("already_reclaimed", .bool)]
      body := .retBool irNvmeUnlinkNextReclaimed1106Expr }
  , { name := "nvme_corrupt_requeue_restorable_1106_ir"
      doc := "SSOT #1106 fail-closed guard forbidding restoration of corrupted NVMe entries."
      params := [("_outcome_tag", .u64)]
      body := .retBool irNvmeCorruptRequeueRestorable1106Expr }
  , { name := "nvme_tight_swap_scope_matches_1106_ir"
      doc := "SSOT #1106/#1097 tight-swap scope identity match guard."
      params := [("model_eq", .bool), ("quant_eq", .bool), ("adapter_eq", .bool), ("loop_eq", .bool)]
      body := .retBool irNvmeTightSwapScopeMatches1106Expr }
  , { name := "nvme_tight_swap_exact_prefix_1106_ir"
      doc := "SSOT #1106/#1097 tight-swap strict exact-prefix match guard."
      params := [("held_len", .u64), ("prompt_len", .u64), ("prefix_eq", .bool)]
      body := .retBool irNvmeTightSwapExactPrefix1106Expr } ]

/-- Theorem 4 (`#1106` Universal LowRustIR Equivalence): All 7 emitted Rust guards equal their
    pure Lean 4 specifications identically across all `u64` and `Bool` inputs. -/
theorem ir_nvme_unlink_retry_1106_exact
    (outcomeTag accountedBytes heldLen promptLen : Nat)
    (finalDeleted tmpDeleted alreadyReclaimed modelEq quantEq adapterEq loopEq prefixEq : Bool) :
    let env : Env :=
      { u64Val := fun s =>
          match s with
          | "outcome_tag" => outcomeTag | "accounted_bytes" => accountedBytes
          | "held_len" => heldLen | "prompt_len" => promptLen | _ => 0
        boolVal := fun s =>
          match s with
          | "final_deleted" => finalDeleted | "tmp_deleted" => tmpDeleted
          | "already_reclaimed" => alreadyReclaimed | "model_eq" => modelEq
          | "quant_eq" => quantEq | "adapter_eq" => adapterEq
          | "loop_eq" => loopEq | "prefix_eq" => prefixEq | _ => false }
    evalU64 env irNvmeUnlinkClassifyOutcome1106Expr =
      nvmeUnlinkClassifyOutcome1106Spec finalDeleted tmpDeleted ∧
    evalBool env irNvmeUnlinkNeedsRetry1106Expr =
      nvmeUnlinkNeedsRetry1106Spec outcomeTag ∧
    evalU64 env irNvmeUnlinkReclaimableBytes1106Expr =
      nvmeUnlinkReclaimableBytes1106Spec outcomeTag accountedBytes alreadyReclaimed ∧
    evalBool env irNvmeUnlinkNextReclaimed1106Expr =
      nvmeUnlinkNextReclaimed1106Spec outcomeTag alreadyReclaimed ∧
    evalBool env irNvmeCorruptRequeueRestorable1106Expr =
      nvmeCorruptRequeueRestorable1106Spec outcomeTag ∧
    evalBool env irNvmeTightSwapScopeMatches1106Expr =
      nvmeTightSwapScopeMatches1106Spec modelEq quantEq adapterEq loopEq ∧
    evalBool env irNvmeTightSwapExactPrefix1106Expr =
      nvmeTightSwapExactPrefix1106Spec heldLen promptLen prefixEq := by
  have hMin0 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 0 = 0 := by decide
  have hMin1 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 1 = 1 := by decide
  have hMin2 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 2 = 2 := by decide
  refine ⟨?_, ?_, ?_, ?_, rfl, ?_, ?_⟩
  · cases finalDeleted <;> cases tmpDeleted <;>
      simp [irNvmeUnlinkClassifyOutcome1106Expr, nvmeUnlinkClassifyOutcome1106Spec,
        unlinkOutcomeCompleted1106, unlinkOutcomeTmpOnlyRemains1106,
        unlinkOutcomeFinalRemains1106, evalU64, evalBool, hMin0, hMin1, hMin2]
  · simp only [irNvmeUnlinkNeedsRetry1106Expr, nvmeUnlinkNeedsRetry1106Spec,
      unlinkOutcomeCompleted1106, evalBool, evalU64, hMin0]
    by_cases h0 : outcomeTag = 0 <;> simp [h0]
  · cases alreadyReclaimed <;>
      simp [irNvmeUnlinkReclaimableBytes1106Expr, nvmeUnlinkReclaimableBytes1106Spec,
        unlinkOutcomeTmpOnlyRemains1106, evalU64, evalBool, hMin0, hMin1]
    by_cases h1 : outcomeTag ≤ 1 <;> simp [h1]
  · cases alreadyReclaimed <;>
      simp [irNvmeUnlinkNextReclaimed1106Expr, nvmeUnlinkNextReclaimed1106Spec,
        unlinkOutcomeTmpOnlyRemains1106, evalBool, evalU64, hMin1]
    by_cases h1 : outcomeTag ≤ 1 <;> simp [h1]
  · cases modelEq <;> cases quantEq <;> cases adapterEq <;> cases loopEq <;>
      simp [irNvmeTightSwapScopeMatches1106Expr, nvmeTightSwapScopeMatches1106Spec, evalBool]
  · cases prefixEq <;>
      simp [irNvmeTightSwapExactPrefix1106Expr, nvmeTightSwapExactPrefix1106Spec, evalBool, evalU64]

-- ============================================================================
-- 5. Issue `#1119` Normal LRU / Superseded / Overwrite Unlink Failure Guard
-- ============================================================================

/-- Issue `#1119`: Models normal LRU / superseded / overwrite eviction of a committed `xBytes`
    snapshot using the exact same `#1106` classified unlink rules: bytes are subtracted from
    `totalDiskBytes` ONLY when `nvmeUnlinkReclaimableBytes1106Spec` permits it, and any
    uncompleted unlink (`FinalRemains` or `TmpOnlyRemains`) is queued in `pendingTombstone`. -/
def applyLruEvictUnlink1119
    (s : NvmeRetryStoreState1106) (xBytes : Nat) (finalDeleted tmpDeleted : Bool) :
    NvmeRetryStoreState1106 :=
  let tag := nvmeUnlinkClassifyOutcome1106Spec finalDeleted tmpDeleted
  let reclaim := nvmeUnlinkReclaimableBytes1106Spec tag xBytes false
  let nextRec := nvmeUnlinkNextReclaimed1106Spec tag false
  let needsRetry := nvmeUnlinkNeedsRetry1106Spec tag
  { s with
    restorableCount := s.restorableCount - 1
    totalDiskBytes := s.totalDiskBytes - reclaim
    pendingTombstone :=
      if needsRetry then some { accountedBytes := xBytes, bytesReclaimed := nextRec }
      else none }

/-- Theorem 5 (`#1119` Normal LRU Unlink Failure Preserves Budget & Reclaims Once):
    When `X` (`xBytes ≤ budget < 2 * xBytes`) is evicted by LRU and `finalDeleted = false`
    (e.g., `0555` directory permissions), `totalDiskBytes` remains `xBytes` (no premature
    budget release), `pendingTombstone` holds `X` with `bytesReclaimed = false`, no new
    `xBytes` write (`Y` / `Z2`) can be admitted while `X` remains on disk, and once retry
    completes `(true, true)` `xBytes` is reclaimed EXACTLY ONCE so `Z` fits within `budget`. -/
theorem nvme_lru_evict_unlink_failure_preserves_budget_and_reclaims_once_1119
    (xBytes budget : Nat) (tmpDeleted : Bool)
    (hFits : xBytes ≤ budget)
    (hTight : budget < xBytes + xBytes) :
    let s0 : NvmeRetryStoreState1106 :=
      { restorableCount := 1, totalDiskBytes := xBytes, openReadBytes := 0
      , diskBudget := budget, pendingTombstone := none }
    let s1 := applyLruEvictUnlink1119 s0 xBytes false tmpDeleted
    let s2 := retryPendingTombstone1106 s1 true true
    let s3 := retryPendingTombstone1106 s2 true true
    s1.restorableCount = 0 ∧
    s1.totalDiskBytes = xBytes ∧
    s1.pendingTombstone = some { accountedBytes := xBytes, bytesReclaimed := false } ∧
    canAdmitStore1106 s1 xBytes = false ∧
    s2.totalDiskBytes = 0 ∧
    s2.pendingTombstone = none ∧
    canAdmitStore1106 s2 xBytes = true ∧
    s3 = s2 := by
  cases tmpDeleted <;>
    simp [applyLruEvictUnlink1119, retryPendingTombstone1106, canAdmitStore1106,
      nvmeUnlinkClassifyOutcome1106Spec, nvmeUnlinkReclaimableBytes1106Spec,
      nvmeUnlinkNextReclaimed1106Spec, nvmeUnlinkNeedsRetry1106Spec,
      unlinkOutcomeCompleted1106, unlinkOutcomeTmpOnlyRemains1106,
      unlinkOutcomeFinalRemains1106] <;>
    omega

end LeanSonic.Proofs.NvmeUnlinkRetry1106
