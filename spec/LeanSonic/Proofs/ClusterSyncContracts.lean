/-
  LeanSonic — Inter-SM Cluster Narrow PTX Fence (`sync_restrict::shared::cta.cluster`)
  Soundness & Cross-SM DSM Buffer Reuse Contracts (`#1573`, clean-room adaptation of
  `arXiv:2612.37482`).

  Machine-checked Lean 4 proofs (`0 sorry`, `0 native_decide`, `0 custom axioms`):
  1. `narrow_fence_rejects_remote_dsm_write`: `fence.release.sync_restrict::shared::cta.cluster`
     only orders local `shared::cta` writes; combining it with remote DSM writes
     (`st.shared::cluster` / `st.async.shared::cluster`) before `barrier.cluster.arrive`
     is rejected fail-closed.
  2. `full_cluster_fence_allows_remote_dsm_write`: full `fence.release.cluster` properly
     orders prior remote DSM writes before `barrier.cluster.arrive`.
  3. `narrow_fence_allows_local_shared_write`: CTA-local `shared::cta` writes paired with
     `fence.release.sync_restrict::shared::cta.cluster` remain valid.
  4. `dsm_reuse_requires_remote_ack`: reusing a cross-SM DSM buffer after publication
     (`clusterArrive`) without a matching consumer completion synchronization (`clusterWait`)
     is rejected fail-closed; reusing after `clusterWait` is accepted.
-/

namespace LeanSonic.Proofs.ClusterSyncContracts

/-- Ordering scope of a cluster-level PTX release fence (`#1573`). -/
inductive ClusterFenceScope where
  | fullClusterRelease   -- `fence.release.cluster` / `fence.acq_rel.cluster`
  | restrictedCtaOnly    -- `fence.release.sync_restrict::shared::cta.cluster`
  deriving Repr, DecidableEq

/-- Abstract instruction events in a Thread Block Cluster DSM synchronization trace (`#1573`). -/
inductive DsmAccessKind where
  | localSharedWrite                      -- `st.shared::cta` (local CTA shared memory)
  | remoteDsmWrite                        -- `st.shared::cluster` / `st.async.shared::cluster`
  | remoteDsmRead                         -- `ld.shared::cluster`
  | fenceRelease (scope : ClusterFenceScope)
  | clusterArrive                         -- `barrier.cluster.arrive`
  | clusterWait                           -- `barrier.cluster.wait` (consumer completion ack)
  | bufferReuse                           -- overwrite/reuse of shared DSM staging buffer
  deriving Repr, DecidableEq

/-- Abstract verification state tracking unordered remote DSM writes and unacked published
    DSM buffers awaiting remote consumer completion (`#1573`). -/
structure ClusterSyncState where
  pendingRemoteDsmWrite : Bool := false
  pendingLocalSharedWrite : Bool := false
  dsmBufferInFlight : Bool := false
  deriving Repr, DecidableEq

/-- Single-step transition of the decidable cluster DSM verifier. Returns `none` on any
    narrow-fence ordering violation or unacknowledged DSM buffer reuse race. -/
def stepClusterSync (st : ClusterSyncState) (op : DsmAccessKind) : Option ClusterSyncState :=
  match op with
  | .localSharedWrite =>
      if st.dsmBufferInFlight then
        none
      else
        some { st with pendingLocalSharedWrite := true }
  | .remoteDsmWrite =>
      if st.dsmBufferInFlight then
        none
      else
        some { st with pendingRemoteDsmWrite := true }
  | .remoteDsmRead =>
      some st
  | .fenceRelease .fullClusterRelease =>
      some { st with pendingRemoteDsmWrite := false, pendingLocalSharedWrite := false }
  | .fenceRelease .restrictedCtaOnly =>
      -- Narrow CTA-only release fence orders local `shared::cta` writes ONLY;
      -- it does NOT clear `pendingRemoteDsmWrite` (`arXiv:2612.37482`).
      some { st with pendingLocalSharedWrite := false }
  | .clusterArrive =>
      if st.pendingRemoteDsmWrite then
        none
      else
        some { st with
          pendingLocalSharedWrite := false
          dsmBufferInFlight := true }
  | .clusterWait =>
      some { st with dsmBufferInFlight := false }
  | .bufferReuse =>
      if st.dsmBufferInFlight then
        none
      else
        some st

/-- Decidable whole-trace verifier mirroring `tools/ptx_cfg_sync_audit.py::audit_ptx_cluster_dsm_sync_1573`. -/
def clusterTraceSafe (st : ClusterSyncState) : List DsmAccessKind → Bool
  | [] => true
  | op :: rest =>
      match stepClusterSync st op with
      | none => false
      | some st' => clusterTraceSafe st' rest

/-- Theorem 1 (`#1573`): `remoteDsmWrite` followed only by narrow CTA-restricted fence
    (`sync_restrict::shared::cta.cluster`) and `clusterArrive` is ALWAYS rejected for any suffix. -/
theorem narrow_fence_rejects_remote_dsm_write (st : ClusterSyncState) (rest : List DsmAccessKind) :
    clusterTraceSafe st
      (.remoteDsmWrite :: .fenceRelease .restrictedCtaOnly :: .clusterArrive :: rest) = false := by
  cases hIn : st.dsmBufferInFlight <;>
    simp [clusterTraceSafe, stepClusterSync, hIn]

/-- Theorem 2 (`#1573`): direct `remoteDsmWrite` followed by `clusterArrive` without any
    full cluster release fence is ALWAYS rejected. -/
theorem unfenced_remote_dsm_write_rejected (st : ClusterSyncState) (rest : List DsmAccessKind) :
    clusterTraceSafe st (.remoteDsmWrite :: .clusterArrive :: rest) = false := by
  cases hIn : st.dsmBufferInFlight <;>
    simp [clusterTraceSafe, stepClusterSync, hIn]

/-- Theorem 3 (`#1573`): `remoteDsmWrite` ordered by a full cluster release fence
    (`fence.release.cluster`) before `clusterArrive` is accepted. -/
theorem full_cluster_fence_allows_remote_dsm_write :
    clusterTraceSafe {}
      [ .remoteDsmWrite
      , .fenceRelease .fullClusterRelease
      , .clusterArrive
      , .clusterWait
      , .bufferReuse ] = true := by
  decide

/-- Theorem 4 (`#1573`): CTA-local `shared::cta` write ordered by narrow
    `fence.release.sync_restrict::shared::cta.cluster` before `clusterArrive` is accepted. -/
theorem narrow_fence_allows_local_shared_write :
    clusterTraceSafe {}
      [ .localSharedWrite
      , .fenceRelease .restrictedCtaOnly
      , .clusterArrive
      , .clusterWait
      , .bufferReuse ] = true := by
  decide

/-- Theorem 5 (`#1573`): reusing a cross-SM DSM buffer after `clusterArrive` without an
    intervening `clusterWait` consumer completion ack is ALWAYS rejected. -/
theorem dsm_reuse_requires_remote_ack (st : ClusterSyncState) (rest : List DsmAccessKind)
    (hClean : st.pendingRemoteDsmWrite = false) :
    clusterTraceSafe st (.clusterArrive :: .bufferReuse :: rest) = false := by
  simp [clusterTraceSafe, stepClusterSync, hClean]

/-- Theorem 6 (`#1573`): local or remote DSM write overwriting an in-flight published buffer
    before `clusterWait` is rejected, while overwriting after `clusterWait` is accepted. -/
theorem dsm_write_after_arrive_requires_wait (st : ClusterSyncState) (rest : List DsmAccessKind)
    (hClean : st.pendingRemoteDsmWrite = false) :
    clusterTraceSafe st (.clusterArrive :: .localSharedWrite :: rest) = false ∧
    clusterTraceSafe st (.clusterArrive :: .remoteDsmWrite :: rest) = false ∧
    clusterTraceSafe {}
      [ .localSharedWrite
      , .fenceRelease .restrictedCtaOnly
      , .clusterArrive
      , .clusterWait
      , .localSharedWrite
      , .fenceRelease .restrictedCtaOnly
      , .clusterArrive
      , .clusterWait ] = true := by
  refine ⟨?_, ?_, by decide⟩
  · simp [clusterTraceSafe, stepClusterSync, hClean]
  · simp [clusterTraceSafe, stepClusterSync, hClean]

/-- Theorem 7 (`#1573`): Exhaustive 8-case differential trace oracle matching
    `tools/ptx_cfg_sync_audit.py::audit_ptx_cluster_dsm_sync_1573`. -/
theorem cluster_sync_differential_oracle_suite_1573 :
    clusterTraceSafe {} [.localSharedWrite, .fenceRelease .restrictedCtaOnly, .clusterArrive] = true ∧
    clusterTraceSafe {} [.remoteDsmWrite, .fenceRelease .fullClusterRelease, .clusterArrive] = true ∧
    clusterTraceSafe {} [.remoteDsmWrite, .fenceRelease .restrictedCtaOnly, .clusterArrive] = false ∧
    clusterTraceSafe {} [.remoteDsmWrite, .clusterArrive] = false ∧
    clusterTraceSafe {} [.localSharedWrite, .fenceRelease .restrictedCtaOnly, .clusterArrive, .clusterWait, .bufferReuse] = true ∧
    clusterTraceSafe {} [.localSharedWrite, .fenceRelease .restrictedCtaOnly, .clusterArrive, .bufferReuse] = false ∧
    clusterTraceSafe {} [.remoteDsmWrite, .fenceRelease .fullClusterRelease, .clusterArrive, .remoteDsmRead, .bufferReuse] = false ∧
    clusterTraceSafe {} [.remoteDsmWrite, .fenceRelease .fullClusterRelease, .clusterArrive, .remoteDsmRead, .clusterWait, .bufferReuse] = true := by
  decide

end LeanSonic.Proofs.ClusterSyncContracts
