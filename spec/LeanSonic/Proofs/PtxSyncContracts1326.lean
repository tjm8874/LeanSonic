/-
  LeanSonic — Blackwell PTX Synchronization, Proxy Fence, PDL Wait,
  mbarrier Lifecycle & Morally-Strong Atomic Scope Contracts (Issue #1326)
  ==============================================================================
  Clean-room formal verification model inspired conceptually by `NVIDIA/cuda-rust`
  (`cuda-oxide`, Apache-2.0 License) PTX synchronization bug taxonomy and PTX ISA
  §8.4 memory consistency rules; authored completely from scratch for LeanSonic.

  Machine-checked Lean 4 proofs (`0 sorry`, `0 native_decide`, `0 custom axiom`):
  1. PDL (`griddepcontrol.wait`) ordering contract: allows pre-wait immutable
     weight/constant prefetch while rejecting any read of prior-kernel mutable
     outputs (`dependentRead`) before `griddepcontrol.wait`.
  2. Generic <-> Async proxy coherence (`fence.proxy.async.shared::cta`):
     enforces CTA-wide proxy fences across generic (`st.shared`/`ld.shared`) and
     async (`cp.async.bulk`) boundaries, rejecting single-elected-thread-only
     proxy fences and bare `bar.sync` substitutions.
  3. Single-thread election & `mbarrier` lifecycle: requires single-thread
     election for `mbarrier.init`, `cp.async.bulk`, and `mbarrier.inval`,
     forbids re-initialization without `mbarrier.inval`, and requires convergent
     warp-aligned execution for named barriers (`bar.sync N, M`).
  4. PTX ISA §8.4 `morallyStrongAtomic` scope model: formalizes CTA/cluster/GPU
     atomic scope coverage, proves symmetry, and rejects mixed atomic/non-atomic
     and under-scoped cross-CTA shared/global races.
-/

namespace LeanSonic.Proofs.PtxSyncContracts1326

-- ============================================================================
-- 1. PDL (`griddepcontrol.wait`) Ordering Contract
-- ============================================================================

/-- Classification of memory/sync instructions in a Blackwell PDL kernel. -/
inductive PdlAccessKind where
  | immutableRead            -- Read-only model weights / constants (safe before wait)
  | dependentRead            -- Prior-kernel mutable output (MUST follow griddepcontrol.wait)
  | dependentWrite           -- Current-kernel mutable output write
  | localOp                  -- Register / shared-only ALU operation
  | gridDepWait              -- `griddepcontrol.wait;` (ACQBULK)
  | gridDepLaunchDependents  -- `griddepcontrol.launch_dependents;`
  deriving Repr, DecidableEq

/-- A single abstract instruction in a PDL kernel trace. -/
structure PdlInstr where
  kind : PdlAccessKind
  ptrTag : Nat
  isPredicated : Bool := false
  deriving Repr, DecidableEq

/-- Decidable PDL ordering verifier:
    - `immutableRead`, `dependentWrite`, `localOp`, `gridDepLaunchDependents` are permitted.
    - `dependentRead` requires `waitSeen = true`.
    - `gridDepWait` sets `waitSeen := true` only when executed unconditionally
      (`!instr.isPredicated`); a predicated `griddepcontrol.wait` is rejected. -/
def pdlOrderedTrace (waitSeen : Bool) : List PdlInstr → Bool
  | [] => true
  | instr :: rest =>
      match instr.kind with
      | .immutableRead => pdlOrderedTrace waitSeen rest
      | .dependentRead => waitSeen && pdlOrderedTrace waitSeen rest
      | .dependentWrite => pdlOrderedTrace waitSeen rest
      | .localOp => pdlOrderedTrace waitSeen rest
      | .gridDepWait => (!instr.isPredicated) && pdlOrderedTrace true rest
      | .gridDepLaunchDependents => pdlOrderedTrace waitSeen rest

/-- Composition lemma: appending a post-wait suffix after an already-waited prefix. -/
theorem pdl_trace_append_after_wait (xs ys : List PdlInstr) :
    pdlOrderedTrace true (xs ++ ys) =
      (pdlOrderedTrace true xs && pdlOrderedTrace true ys) := by
  induction xs with
  | nil => simp [pdlOrderedTrace]
  | cons x rest ih =>
      cases hk : x.kind <;> simp [pdlOrderedTrace, hk, ih, Bool.and_assoc]

/-- Pre-wait immutable weight prefetch followed by unconditional `griddepcontrol.wait`
    and dependent reads/writes satisfies the Blackwell PDL contract. -/
theorem pdl_immutable_overlap_before_wait_safe_1326 (wTag depTag outTag : Nat) :
    pdlOrderedTrace false
      [ ⟨.immutableRead, wTag, false⟩,
        ⟨.gridDepWait, 0, false⟩,
        ⟨.dependentRead, depTag, false⟩,
        ⟨.dependentWrite, outTag, false⟩,
        ⟨.gridDepLaunchDependents, 0, false⟩ ] = true := by
  simp [pdlOrderedTrace]

/-- Mutation rejection: reading a prior-kernel dependent buffer before
    `griddepcontrol.wait` (`pdl-bias-read-before-griddepcontrol-wait`) is rejected. -/
theorem pdl_mutation_dependent_read_before_wait_rejected_1326
    (depTag : Nat) (rest : List PdlInstr) :
    pdlOrderedTrace false (⟨.dependentRead, depTag, false⟩ :: rest) = false := by
  simp [pdlOrderedTrace]

/-- Mutation rejection: a predicated (non-uniform) `griddepcontrol.wait` is rejected. -/
theorem pdl_mutation_predicated_wait_rejected_1326
    (waitSeen : Bool) (rest : List PdlInstr) :
    pdlOrderedTrace waitSeen (⟨.gridDepWait, 0, true⟩ :: rest) = false := by
  simp [pdlOrderedTrace]

-- ============================================================================
-- 2. Generic <-> Async Proxy Coherence (`fence.proxy.async.shared::cta`)
-- ============================================================================

/-- Thread execution scope for a proxy fence instruction. -/
inductive ProxyFenceExec where
  | allCtaThreads     -- Executed uniformly by all CTA threads (valid)
  | electedThreadOnly -- Executed only inside a single elected thread (INVALID!)
  deriving Repr, DecidableEq

/-- Abstract SMEM proxy operation sequence. -/
inductive ProxyOp where
  | genericWrite                           -- `st.shared` / generic proxy write
  | genericRead                            -- `ld.shared` / generic proxy read
  | asyncRead                              -- TMA store (`cp.async.bulk.global.shared::cta`)
  | asyncWrite                             -- TMA load (`cp.async.bulk.shared::cta.global`)
  | proxyFenceAsync (exec : ProxyFenceExec) -- `fence.proxy.async.shared::cta`
  | ctaBarrier                             -- `bar.sync` / `mbarrier.try_wait` (does NOT flush proxy!)
  deriving Repr, DecidableEq

/-- Proxy visibility state for a shared-memory buffer:
    - `genericDirty`: generic writes have not yet been made visible to the async proxy.
    - `asyncDirty`: async writes have not yet been made visible to the generic proxy
      (or consumer reuse has not fenced before producer async overwrite). -/
structure ProxyState where
  genericDirty : Bool
  asyncDirty : Bool
  deriving Repr, DecidableEq

/-- Decidable generic <-> async proxy coherence verifier (`#1326`). -/
def proxyCoherentTrace (st : ProxyState) : List ProxyOp → Bool
  | [] => true
  | op :: rest =>
      match op with
      | .genericWrite =>
          (!st.asyncDirty) && proxyCoherentTrace { st with genericDirty := true } rest
      | .genericRead =>
          (!st.asyncDirty) && proxyCoherentTrace st rest
      | .asyncRead =>
          (!st.genericDirty) && proxyCoherentTrace st rest
      | .asyncWrite =>
          (!st.genericDirty) && proxyCoherentTrace { st with asyncDirty := true } rest
      | .proxyFenceAsync .allCtaThreads =>
          proxyCoherentTrace { genericDirty := false, asyncDirty := false } rest
      | .proxyFenceAsync .electedThreadOnly =>
          false
      | .ctaBarrier =>
          proxyCoherentTrace st rest

/-- Clean TMA store sequence: generic `st.shared` -> CTA-wide `fence.proxy.async` ->
    `bar.sync` -> async TMA store (`cp.async.bulk.global.shared::cta`). -/
theorem proxy_generic_to_async_with_cta_fence_safe_1326 :
    proxyCoherentTrace ⟨false, false⟩
      [ .genericWrite,
        .proxyFenceAsync .allCtaThreads,
        .ctaBarrier,
        .asyncRead ] = true := by
  decide

/-- Clean TMA load & consumer sequence: async TMA load -> CTA-wide `fence.proxy.async` ->
    generic read -> CTA-wide `fence.proxy.async` -> buffer reuse. -/
theorem proxy_async_to_generic_with_cta_fence_safe_1326 :
    proxyCoherentTrace ⟨false, false⟩
      [ .asyncWrite,
        .proxyFenceAsync .allCtaThreads,
        .genericRead,
        .genericWrite,
        .proxyFenceAsync .allCtaThreads,
        .asyncRead ] = true := by
  decide

/-- Mutation rejection: generic `st.shared` followed directly by async TMA store
    without `fence.proxy.async.shared::cta` (`smem-store-to-tma-without-proxy-fence`). -/
theorem proxy_mutation_missing_fence_before_tma_store_rejected_1326 :
    proxyCoherentTrace ⟨false, false⟩ [ .genericWrite, .asyncRead ] = false := by
  decide

/-- Mutation rejection: bare `bar.sync` does NOT establish generic -> async proxy visibility. -/
theorem proxy_mutation_bar_sync_alone_insufficient_for_proxy_rejected_1326 :
    proxyCoherentTrace ⟨false, false⟩ [ .genericWrite, .ctaBarrier, .asyncRead ] = false := by
  decide

/-- Mutation rejection: executing `fence.proxy.async` only inside a single elected thread
    (`tma-store-proxy-fence-only-in-elected-thread`) is rejected in ANY state. -/
theorem proxy_mutation_elected_only_fence_rejected_1326
    (st : ProxyState) (rest : List ProxyOp) :
    proxyCoherentTrace st (.proxyFenceAsync .electedThreadOnly :: rest) = false := by
  simp [proxyCoherentTrace]

/-- Mutation rejection: generic read/write consuming an async TMA load buffer without
    a consumer proxy fence (`cp-async-smem-into-mma-without-proxy-fence` /
    `tma-buffer-reuse-without-consumer-proxy-fence`). -/
theorem proxy_mutation_async_to_generic_without_fence_rejected_1326 :
    proxyCoherentTrace ⟨false, false⟩ [ .asyncWrite, .ctaBarrier, .genericRead ] = false ∧
    proxyCoherentTrace ⟨false, false⟩ [ .asyncWrite, .ctaBarrier, .genericWrite ] = false := by
  decide

-- ============================================================================
-- 3. Single-Thread Election, `mbarrier` Lifecycle & Named-Barrier Convergence
-- ============================================================================

/-- Static thread-election guard around single-issuer PTX operations. -/
inductive ElectionGuard where
  | singleThreadElected  -- Guarded by single CTA thread (e.g. `tid == 0` or `warp == 0 && elect.sync`)
  | everyWarpElected     -- Guarded by `elect.sync` in EVERY warp (multi-issuer hazard!)
  | unguardedAllThreads  -- Issued by every thread in the CTA (multi-issuer hazard!)
  deriving Repr, DecidableEq

/-- Lifecycle state of a shared-memory `mbarrier` object. -/
inductive MbarLifecycleState where
  | uninitialized
  | active
  | invalidated
  deriving Repr, DecidableEq

/-- Abstract `mbarrier` + bulk-copy operation. -/
inductive MbarOp where
  | init (guard : ElectionGuard)
  | bulkCopy (guard : ElectionGuard)
  | arriveExpectTx (guard : ElectionGuard)
  | tryWait
  | inval (guard : ElectionGuard)
  deriving Repr, DecidableEq

/-- Decidable `mbarrier` lifecycle & single-thread election verifier (`#1326`):
    - `init` requires `st ≠ .active` (must be `uninitialized` or `invalidated`) AND
      `singleThreadElected` guard.
    - `bulkCopy` and `arriveExpectTx` require `st == .active` AND `singleThreadElected`.
    - `tryWait` requires `st == .active`.
    - `inval` requires `st == .active` AND `singleThreadElected`, transitioning to `invalidated`. -/
def mbarLifecycleValid (st : MbarLifecycleState) : List MbarOp → Bool
  | [] => true
  | op :: rest =>
      match op with
      | .init g =>
          (st != .active) && (g == .singleThreadElected) && mbarLifecycleValid .active rest
      | .bulkCopy g =>
          (st == .active) && (g == .singleThreadElected) && mbarLifecycleValid st rest
      | .arriveExpectTx g =>
          (st == .active) && (g == .singleThreadElected) && mbarLifecycleValid st rest
      | .tryWait =>
          (st == .active) && mbarLifecycleValid st rest
      | .inval g =>
          (st == .active) && (g == .singleThreadElected) && mbarLifecycleValid .invalidated rest

/-- Clean full `mbarrier` lifecycle including invalidation and safe re-initialization. -/
theorem mbar_full_lifecycle_init_bulk_wait_inval_reinit_safe_1326 :
    mbarLifecycleValid .uninitialized
      [ .init .singleThreadElected,
        .arriveExpectTx .singleThreadElected,
        .bulkCopy .singleThreadElected,
        .tryWait,
        .inval .singleThreadElected,
        .init .singleThreadElected,
        .tryWait ] = true := by
  decide

/-- Mutation rejection: re-initializing an active `mbarrier` without `mbarrier.inval`
    (`mbarrier-reinitialized-without-inval`). -/
theorem mbar_mutation_reinit_without_inval_rejected_1326 (rest : List MbarOp) :
    mbarLifecycleValid .active (.init .singleThreadElected :: rest) = false := by
  simp [mbarLifecycleValid]

/-- Mutation rejection: `cp.async.bulk` issued by every thread or every warp
    (`bulk-copy-issued-by-every-thread`). -/
theorem mbar_mutation_bulk_copy_non_single_thread_rejected_1326
    (st : MbarLifecycleState) (rest : List MbarOp) :
    mbarLifecycleValid st (.bulkCopy .unguardedAllThreads :: rest) = false ∧
    mbarLifecycleValid st (.bulkCopy .everyWarpElected :: rest) = false := by
  cases st <;> simp [mbarLifecycleValid]

/-- Mutation rejection: `mbarrier.init` executed under `elect.sync` in every warp or unguarded
    (`mbarrier-init-under-elect-in-every-warp`). -/
theorem mbar_mutation_init_every_warp_rejected_1326
    (st : MbarLifecycleState) (rest : List MbarOp) :
    mbarLifecycleValid st (.init .everyWarpElected :: rest) = false ∧
    mbarLifecycleValid st (.init .unguardedAllThreads :: rest) = false := by
  cases st <;> simp [mbarLifecycleValid]

/-- Named barrier (`bar.sync <id>, <count>`) convergence contract. -/
structure NamedBarrierCall where
  barId : Nat
  threadCount : Nat
  divergentReach : Bool
  deriving Repr, DecidableEq

/-- Named barrier safety predicate:
    1. `barId < 16` (PTX named barrier ID range `0..15`).
    2. `0 < threadCount ≤ 1024` and warp-aligned (`threadCount % 32 == 0`).
    3. Participating warps must reach the barrier non-divergently (`!divergentReach`). -/
def namedBarrierConvergentSafe (c : NamedBarrierCall) : Bool :=
  decide (c.barId < 16) &&
  decide (0 < c.threadCount) &&
  decide (c.threadCount ≤ 1024) &&
  (c.threadCount % 32 == 0) &&
  !c.divergentReach

theorem named_barrier_convergent_128_safe_1326 :
    namedBarrierConvergentSafe ⟨1, 128, false⟩ = true := by
  decide

/-- Mutation rejection: divergent rendezvous on a named barrier
    (`named-barrier-aligned-under-divergent-rendezvous`). -/
theorem named_barrier_mutation_divergent_rendezvous_rejected_1326
    (barId cnt : Nat) :
    namedBarrierConvergentSafe ⟨barId, cnt, true⟩ = false := by
  simp [namedBarrierConvergentSafe]

-- ============================================================================
-- 4. PTX ISA §8.4 `morallyStrongAtomic` Scope Coverage & Shared-Race Freedom
-- ============================================================================

/-- PTX memory synchronization scope hierarchy (PTX ISA §8.4). -/
inductive PtxMemScope where
  | cta
  | cluster
  | gpu
  | sys
  deriving Repr, DecidableEq

/-- PTX memory operation ordering (non-atomic vs atomic). -/
inductive PtxOrdering where
  | nonAtomic
  | relaxed
  | acquire
  | release
  | acqRel
  deriving Repr, DecidableEq

/-- Single shared/global memory access event for race checking. -/
structure PtxAccessEvent where
  threadId : Nat
  ctaId : Nat
  addr : Nat
  isWrite : Bool
  ordering : PtxOrdering
  scope : PtxMemScope
  deriving Repr, DecidableEq

/-- Scope coverage predicate: `.cta` covers only same-CTA pairs (`cta1 == cta2`);
    `.cluster`, `.gpu`, and `.sys` cover cross-CTA pairs within the modeled grid. -/
def scopeCovers (s : PtxMemScope) (cta1 cta2 : Nat) : Bool :=
  match s with
  | .cta => cta1 == cta2
  | .cluster => true
  | .gpu => true
  | .sys => true

/-- PTX ISA §8.4 morally-strong atomic relation between two conflicting accesses:
    both operations must be atomic (`ordering ≠ .nonAtomic`) and each operation's
    scope must include the other operation's CTA. -/
def morallyStrongPair (e1 e2 : PtxAccessEvent) : Bool :=
  (e1.ordering != .nonAtomic) &&
  (e2.ordering != .nonAtomic) &&
  scopeCovers e1.scope e1.ctaId e2.ctaId &&
  scopeCovers e2.scope e2.ctaId e1.ctaId

/-- Data-race freedom for a pair of memory accesses:
    disjoint addresses, same thread, or read-read pairs are trivially race-free;
    otherwise, the pair must be either happens-before separated (`hbSeparated = true`)
    or morally-strong atomic (`morallyStrongPair e1 e2 = true`). -/
def memoryAccessPairRaceFree (e1 e2 : PtxAccessEvent) (hbSeparated : Bool) : Bool :=
  (e1.addr != e2.addr) ||
  (e1.threadId == e2.threadId) ||
  (!e1.isWrite && !e2.isWrite) ||
  hbSeparated ||
  morallyStrongPair e1 e2

/-- Symmetry of `scopeCovers`. -/
theorem scope_covers_symmetric_1326 (s : PtxMemScope) (c1 c2 : Nat) :
    scopeCovers s c1 c2 = scopeCovers s c2 c1 := by
  cases s with
  | cta =>
      unfold scopeCovers
      by_cases h : c1 = c2
      · subst h; simp
      · have h1 : (c1 == c2) = false := beq_false_of_ne h
        have h2 : (c2 == c1) = false := beq_false_of_ne (Ne.symm h)
        rw [h1, h2]
  | cluster => rfl
  | gpu => rfl
  | sys => rfl

/-- Symmetry of `morallyStrongPair`: PTX ISA §8.4 morally-strong relation is symmetric. -/
theorem morally_strong_symmetric_1326 (e1 e2 : PtxAccessEvent) :
    morallyStrongPair e1 e2 = morallyStrongPair e2 e1 := by
  unfold morallyStrongPair
  rw [scope_covers_symmetric_1326 e1.scope e1.ctaId e2.ctaId]
  rw [scope_covers_symmetric_1326 e2.scope e2.ctaId e1.ctaId]
  cases (e1.ordering != PtxOrdering.nonAtomic) <;>
    cases (e2.ordering != PtxOrdering.nonAtomic) <;>
    cases (scopeCovers e1.scope e2.ctaId e1.ctaId) <;>
    cases (scopeCovers e2.scope e1.ctaId e2.ctaId) <;>
    rfl

/-- Same-CTA `.cta`-scoped atomic read-modify-write pair is race-free without a barrier. -/
theorem morally_strong_same_cta_atomic_race_free_1326 (cta addr : Nat) :
    memoryAccessPairRaceFree
      ⟨0, cta, addr, true, .relaxed, .cta⟩
      ⟨1, cta, addr, true, .relaxed, .cta⟩
      false = true := by
  simp [memoryAccessPairRaceFree, morallyStrongPair, scopeCovers]

/-- Cross-CTA `.gpu`-scoped atomic write pair is race-free without a barrier. -/
theorem morally_strong_cross_cta_gpu_scope_race_free_1326 (addr : Nat) :
    memoryAccessPairRaceFree
      ⟨0, 0, addr, true, .acqRel, .gpu⟩
      ⟨32, 1, addr, true, .acqRel, .gpu⟩
      false = true := by
  simp [memoryAccessPairRaceFree, morallyStrongPair, scopeCovers]

/-- Mutation rejection: mixing an atomic write with a non-atomic read/write on the
    same address without happens-before ordering is a data race. -/
theorem mutation_mixed_atomic_nonatomic_race_rejected_1326 (cta addr : Nat) :
    memoryAccessPairRaceFree
      ⟨0, cta, addr, true, .relaxed, .cta⟩
      ⟨1, cta, addr, false, .nonAtomic, .cta⟩
      false = false ∧
    memoryAccessPairRaceFree
      ⟨0, cta, addr, true, .relaxed, .cta⟩
      ⟨1, cta, addr, true, .nonAtomic, .cta⟩
      false = false := by
  simp [memoryAccessPairRaceFree, morallyStrongPair]

/-- Mutation rejection: cross-CTA `.cta`-scoped atomic accesses do NOT satisfy
    PTX ISA §8.4 morally-strong scope coverage and are rejected as a data race. -/
theorem mutation_cross_cta_cta_scope_atomic_rejected_1326 (addr : Nat) :
    memoryAccessPairRaceFree
      ⟨0, 0, addr, true, .relaxed, .cta⟩
      ⟨32, 1, addr, true, .relaxed, .cta⟩
      false = false := by
  simp [memoryAccessPairRaceFree, morallyStrongPair, scopeCovers]

end LeanSonic.Proofs.PtxSyncContracts1326
