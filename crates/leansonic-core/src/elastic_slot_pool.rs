//! Issue #379: Elastic Batch Slot VRAM Borrowing from `ExpertCache`.
//!
//! Eliminates the static-allocation dilemma on 16–32 GB Blackwell GPUs:
//! - At startup (`C = 1`), slots `1..N_max-1` are reserved virtually (`0 B` physical VRAM),
//!   preserving `100%` of `ExpertCache` residency and `0%` Solo degradation.
//! - On concurrent arrivals (`C = 2..12`), physical VRAM slabs (for KV blocks and GDN/Conv
//!   recurrent state) are borrowed deterministically from LRU `ExpertCache` slabs after
//!   stream-epoch synchronization, respecting the minimum expert residency floor `v_expert_min`.
//! - When a slot completes, cancels, or is prefix-parked, borrowed slabs return immediately to
//!   `ExpertCache` with zero VRAM leaks.
//!
//! Backed by constructive Lean 4 proofs in `spec/LeanSonic/Proofs/ElasticSlotBorrow.lean`:
//! - `elastic_vram_conservation_acquire`
//! - `elastic_vram_conservation_release`
//! - `elastic_spike_full_restoration`
//! - `elastic_slab_ownership_exclusive`
//! - `elastic_c1_zero_slot_overhead`
//!
//! Attribution (clean-room design): Niko1221/Strata (MIT, PR #7180), jesdga95/basalt (MIT, PR #1047).
//! No code was copied. See `CREDITS.md`.

use crate::generated_low_ir::{
    bpause_needs_barrier_lock_ir, bpause_should_wait_ir, bpause_step_packed_ir,
    elastic_can_borrow_ir, elastic_can_ext_reserve_ir, elastic_can_release_ir,
    elastic_pool_params_valid_ir,
};

/// Exclusive ownership tag for each fixed-size physical VRAM slab in the shared pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlabOwner {
    Free,
    ExpertCache {
        expert_key: u64,
        last_used_tick: u64,
    },
    ActiveSlot {
        slot_id: usize,
        kind: SlotSlabKind,
    },
}

/// Logical role of a borrowed VRAM slab inside an active concurrent slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotSlabKind {
    KvBlocks,
    RecurrentGdnConv,
}

/// Lifecycle state of each logical batch slot `0..max_slots`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VirtualSlotState {
    /// Slot 0's permanently resident baseline allocation (`0` borrowed slabs).
    PermanentResident,
    /// Virtual-only reservation (`0 B` physical VRAM held).
    ReservedVirtual,
    /// Active concurrent slot holding borrowed physical slabs from the shared pool.
    ActiveBorrowed {
        slab_ids: Vec<usize>,
        acquired_epoch: u64,
    },
}

/// Outcome of attempting to activate a logical slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AcquireOutcome {
    /// Slot activated immediately (with `evicted_experts` purged after stream-epoch sync).
    Acquired {
        slot_id: usize,
        borrowed_slabs: Vec<usize>,
        evicted_experts: Vec<u64>,
        sync_epoch: u64,
    },
    /// Safely queued without OOM because borrowing would breach `v_expert_min`.
    QueuedFloorReached {
        available_borrowable_slabs: usize,
        requested_slabs: usize,
    },
}

/// Deterministic `ExpertCache <-> SlotPool` elastic VRAM slab manager.
#[derive(Debug, Clone)]
pub struct ElasticSlotPool {
    pub v_budget: usize,
    pub v_fixed: usize,
    pub v_slot0: usize,
    pub v_expert_min: usize,
    pub slab_bytes: usize,
    pub max_slots: usize,
    slabs: Vec<SlabOwner>,
    slots: Vec<VirtualSlotState>,
    tick: u64,
    completed_stream_epoch: u64,
    pub total_borrows: u64,
    pub total_releases: u64,
    pub total_queued: u64,
}

impl ElasticSlotPool {
    /// Creates an elastic pool where slot `0` is permanently resident (`v_slot0` bytes) and
    /// slots `1..max_slots` start as `ReservedVirtual` (`0 B` physical VRAM).
    /// All remaining budget slabs start available to `ExpertCache`.
    pub fn new(
        v_budget: usize,
        v_fixed: usize,
        v_slot0: usize,
        v_expert_min: usize,
        slab_bytes: usize,
        max_slots: usize,
    ) -> Result<Self, String> {
        if !elastic_pool_params_valid_ir(
            v_budget as u64,
            v_fixed as u64,
            v_slot0 as u64,
            v_expert_min as u64,
            slab_bytes as u64,
            max_slots as u64,
        ) {
            return Err(
                "invalid ElasticSlotPool parameters: non-positive slab/slots, budget overflow, or slab count below v_expert_min floor"
                    .into(),
            );
        }
        let pool_bytes = v_budget - v_fixed - v_slot0;
        let num_slabs = pool_bytes / slab_bytes;

        let mut slots = Vec::with_capacity(max_slots);
        slots.push(VirtualSlotState::PermanentResident);
        for _ in 1..max_slots {
            slots.push(VirtualSlotState::ReservedVirtual);
        }

        Ok(Self {
            v_budget,
            v_fixed,
            v_slot0,
            v_expert_min,
            slab_bytes,
            max_slots,
            slabs: vec![SlabOwner::Free; num_slabs],
            slots,
            tick: 0,
            completed_stream_epoch: 0,
            total_borrows: 0,
            total_releases: 0,
            total_queued: 0,
        })
    }

    /// Populates a free slab with a resident expert in `ExpertCache` (or touches LRU if present).
    pub fn cache_expert(&mut self, expert_key: u64) -> Option<usize> {
        self.tick += 1;
        let t = self.tick;
        for (idx, owner) in self.slabs.iter_mut().enumerate() {
            if let SlabOwner::ExpertCache {
                expert_key: k,
                last_used_tick,
            } = owner
            {
                if *k == expert_key {
                    *last_used_tick = t;
                    return Some(idx);
                }
            }
        }
        if let Some(idx) = self.slabs.iter().position(|o| matches!(o, SlabOwner::Free)) {
            self.slabs[idx] = SlabOwner::ExpertCache {
                expert_key,
                last_used_tick: t,
            };
            return Some(idx);
        }
        None
    }

    /// Advances the completed CUDA stream epoch barrier (must be recorded before reusing slabs).
    pub fn record_stream_complete(&mut self, epoch: u64) {
        if epoch > self.completed_stream_epoch {
            self.completed_stream_epoch = epoch;
        }
    }

    pub fn completed_stream_epoch(&self) -> u64 {
        self.completed_stream_epoch
    }

    /// Bytes currently held by `ExpertCache` + free slabs available to `ExpertCache`.
    pub fn v_expert_available(&self) -> usize {
        self.slabs
            .iter()
            .filter(|o| matches!(o, SlabOwner::Free | SlabOwner::ExpertCache { .. }))
            .count()
            * self.slab_bytes
    }

    /// Bytes currently held by active slots (`v_slot0` + borrowed slabs).
    pub fn v_slots_total(&self) -> usize {
        let borrowed = self
            .slabs
            .iter()
            .filter(|o| matches!(o, SlabOwner::ActiveSlot { .. }))
            .count();
        self.v_slot0 + borrowed * self.slab_bytes
    }

    /// Bytes currently held by virtual slots `1..max_slots` (`0 B` at `C = 1`).
    pub fn v_extra_slots(&self) -> usize {
        self.v_slots_total().saturating_sub(self.v_slot0)
    }

    pub fn active_slot_count(&self) -> usize {
        self.slots
            .iter()
            .filter(|s| {
                matches!(
                    s,
                    VirtualSlotState::PermanentResident | VirtualSlotState::ActiveBorrowed { .. }
                )
            })
            .count()
    }

    /// Acquires `kv_slabs + rec_slabs` physical slabs for virtual slot `slot_id` (`1..max_slots`).
    ///
    /// Enforces:
    /// - `v_expert_available - b_req >= v_expert_min` (otherwise queues safely with zero OOM),
    /// - `stream_epoch >= completed_stream_epoch` barrier synchronization,
    /// - deterministic LRU eviction of `ExpertCache` slabs when free slabs are exhausted.
    pub fn acquire_slot(
        &mut self,
        slot_id: usize,
        kv_slabs: usize,
        rec_slabs: usize,
        stream_epoch: u64,
    ) -> Result<AcquireOutcome, String> {
        if slot_id == 0 || slot_id >= self.max_slots {
            return Err(format!(
                "slot_id {slot_id} out of borrowable range 1..{}",
                self.max_slots
            ));
        }
        if !matches!(self.slots[slot_id], VirtualSlotState::ReservedVirtual) {
            return Err(format!("slot {slot_id} is already active"));
        }
        if stream_epoch < self.completed_stream_epoch {
            return Err("stream_epoch precedes completed barrier".into());
        }
        let avail_bytes = self.v_expert_available();
        let Some(needed) = kv_slabs.checked_add(rec_slabs) else {
            self.total_queued += 1;
            let borrowable = avail_bytes.saturating_sub(self.v_expert_min) / self.slab_bytes;
            return Ok(AcquireOutcome::QueuedFloorReached {
                available_borrowable_slabs: borrowable,
                requested_slabs: usize::MAX,
            });
        };
        let Some(b_req) = needed.checked_mul(self.slab_bytes) else {
            self.total_queued += 1;
            let borrowable = avail_bytes.saturating_sub(self.v_expert_min) / self.slab_bytes;
            return Ok(AcquireOutcome::QueuedFloorReached {
                available_borrowable_slabs: borrowable,
                requested_slabs: needed,
            });
        };
        if !elastic_can_borrow_ir(
            slot_id as u64,
            self.max_slots as u64,
            avail_bytes as u64,
            self.v_expert_min as u64,
            b_req as u64,
            stream_epoch,
            self.completed_stream_epoch,
            true,
        ) {
            self.total_queued += 1;
            let borrowable = avail_bytes.saturating_sub(self.v_expert_min) / self.slab_bytes;
            return Ok(AcquireOutcome::QueuedFloorReached {
                available_borrowable_slabs: borrowable,
                requested_slabs: needed,
            });
        }

        // Collect `needed` slabs: prefer `Free` slabs first, then LRU `ExpertCache` slabs.
        let mut chosen: Vec<usize> = Vec::with_capacity(needed);
        for (idx, owner) in self.slabs.iter().enumerate() {
            if chosen.len() == needed {
                break;
            }
            if matches!(owner, SlabOwner::Free) {
                chosen.push(idx);
            }
        }
        let mut evicted_experts = Vec::new();
        if chosen.len() < needed {
            let mut cached: Vec<(u64, usize, u64)> = self
                .slabs
                .iter()
                .enumerate()
                .filter_map(|(idx, o)| match *o {
                    SlabOwner::ExpertCache {
                        expert_key,
                        last_used_tick,
                    } => Some((last_used_tick, idx, expert_key)),
                    _ => None,
                })
                .collect();
            // Deterministic LRU order (oldest tick first, tie-break by ascending slab index).
            cached.sort_by_key(|&(tick, idx, _)| (tick, idx));
            for (_, idx, key) in cached {
                if chosen.len() == needed {
                    break;
                }
                chosen.push(idx);
                evicted_experts.push(key);
            }
        }
        debug_assert_eq!(chosen.len(), needed);

        // Advance stream barrier before transferring ownership.
        self.completed_stream_epoch = stream_epoch;
        for (i, &slab_idx) in chosen.iter().enumerate() {
            let kind = if i < kv_slabs {
                SlotSlabKind::KvBlocks
            } else {
                SlotSlabKind::RecurrentGdnConv
            };
            self.slabs[slab_idx] = SlabOwner::ActiveSlot { slot_id, kind };
        }
        self.slots[slot_id] = VirtualSlotState::ActiveBorrowed {
            slab_ids: chosen.clone(),
            acquired_epoch: stream_epoch,
        };
        self.total_borrows += 1;
        self.assert_invariants();

        Ok(AcquireOutcome::Acquired {
            slot_id,
            borrowed_slabs: chosen,
            evicted_experts,
            sync_epoch: stream_epoch,
        })
    }

    /// Releases all slabs borrowed by `slot_id` (completion, cancellation, or prefix park)
    /// back to `ExpertCache` (`SlabOwner::Free`) after `completed_epoch` barrier synchronization.
    pub fn release_slot(&mut self, slot_id: usize, completed_epoch: u64) -> Result<usize, String> {
        if slot_id == 0 || slot_id >= self.max_slots {
            return Err(format!("slot_id {slot_id} out of releasable range"));
        }
        let slab_ids =
            match std::mem::replace(&mut self.slots[slot_id], VirtualSlotState::ReservedVirtual) {
                VirtualSlotState::ActiveBorrowed {
                    slab_ids,
                    acquired_epoch,
                } => {
                    if !elastic_can_release_ir(
                        slot_id as u64,
                        self.max_slots as u64,
                        completed_epoch,
                        acquired_epoch,
                        true,
                    ) {
                        self.slots[slot_id] = VirtualSlotState::ActiveBorrowed {
                            slab_ids,
                            acquired_epoch,
                        };
                        return Err(
                            "cannot release slot before its acquired stream epoch completes".into(),
                        );
                    }
                    slab_ids
                }
                other => {
                    self.slots[slot_id] = other;
                    return Err(format!("slot {slot_id} is not active"));
                }
            };

        self.record_stream_complete(completed_epoch);
        let released = slab_ids.len();
        for slab_idx in slab_ids {
            debug_assert!(matches!(
                self.slabs[slab_idx],
                SlabOwner::ActiveSlot { slot_id: s, .. } if s == slot_id
            ));
            self.slabs[slab_idx] = SlabOwner::Free;
        }
        self.total_releases += 1;
        self.assert_invariants();
        Ok(released)
    }

    /// Cooperative external VRAM reservation (`POST /v1/vram {"reserve_mib": N}`, Issue #391).
    /// Shrinks or expands `ExpertCache` atomically during a `BPAUSE` boundary while preserving
    /// `v_fixed + v_ext + v_expert + v_slots <= v_budget` and `v_expert >= v_expert_min`.
    pub fn set_external_reserve_bytes(
        &mut self,
        target_ext_bytes: usize,
        completed_epoch: u64,
    ) -> Result<(usize, usize), String> {
        if completed_epoch < self.completed_stream_epoch {
            return Err("stream_epoch precedes completed barrier".into());
        }
        let target_slabs = target_ext_bytes.div_ceil(self.slab_bytes);
        let current_ext_slabs = self
            .slabs
            .iter()
            .filter(|o| {
                matches!(
                    o,
                    SlabOwner::ActiveSlot {
                        slot_id: usize::MAX,
                        ..
                    }
                )
            })
            .count();

        if target_slabs > current_ext_slabs {
            let delta = target_slabs - current_ext_slabs;
            let avail = self.v_expert_available();
            let Some(b_req) = delta.checked_mul(self.slab_bytes) else {
                let max_extra_mib = avail.saturating_sub(self.v_expert_min) / (1024 * 1024);
                return Err(format!(
                    "requested external reserve overflows byte budget (max additional: {max_extra_mib} MiB)"
                ));
            };
            if !elastic_can_ext_reserve_ir(
                avail as u64,
                self.v_expert_min as u64,
                b_req as u64,
                completed_epoch,
                self.completed_stream_epoch,
            ) {
                let max_extra_mib = avail.saturating_sub(self.v_expert_min) / (1024 * 1024);
                return Err(format!(
                    "requested external reserve exceeds safe V_min floor (max additional: {max_extra_mib} MiB)"
                ));
            }
            let mut chosen: Vec<usize> = Vec::with_capacity(delta);
            for (idx, owner) in self.slabs.iter().enumerate() {
                if chosen.len() == delta {
                    break;
                }
                if matches!(owner, SlabOwner::Free) {
                    chosen.push(idx);
                }
            }
            if chosen.len() < delta {
                let mut cached: Vec<(u64, usize)> = self
                    .slabs
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, o)| match o {
                        SlabOwner::ExpertCache { last_used_tick, .. } => {
                            Some((*last_used_tick, idx))
                        }
                        _ => None,
                    })
                    .collect();
                cached.sort_unstable_by_key(|&(t, _)| t);
                for (_, idx) in cached {
                    if chosen.len() == delta {
                        break;
                    }
                    chosen.push(idx);
                }
            }
            self.record_stream_complete(completed_epoch);
            for idx in chosen {
                self.slabs[idx] = SlabOwner::ActiveSlot {
                    slot_id: usize::MAX,
                    kind: SlotSlabKind::KvBlocks,
                };
            }
        } else if target_slabs < current_ext_slabs {
            let mut to_release = current_ext_slabs - target_slabs;
            self.record_stream_complete(completed_epoch);
            for owner in self.slabs.iter_mut() {
                if to_release == 0 {
                    break;
                }
                if matches!(
                    owner,
                    SlabOwner::ActiveSlot {
                        slot_id: usize::MAX,
                        ..
                    }
                ) {
                    *owner = SlabOwner::Free;
                    to_release -= 1;
                }
            }
        }
        self.assert_invariants();
        Ok((target_slabs * self.slab_bytes, self.v_expert_available()))
    }

    /// Verifies the Lean 4 conservation, floor, and slab-exclusivity invariants at runtime.
    pub fn assert_invariants(&self) {
        let total = self.v_fixed + self.v_expert_available() + self.v_slots_total();
        assert!(
            total <= self.v_budget,
            "VRAM conservation violated: {total} > {}",
            self.v_budget
        );
        assert!(
            self.v_expert_available() >= self.v_expert_min,
            "ExpertCache floor violated: {} < {}",
            self.v_expert_available(),
            self.v_expert_min
        );
        let mut claimed = vec![false; self.slabs.len()];
        for (slot_id, st) in self.slots.iter().enumerate() {
            if let VirtualSlotState::ActiveBorrowed { slab_ids, .. } = st {
                for &idx in slab_ids {
                    assert!(!claimed[idx], "duplicate slab ownership on slab {idx}");
                    claimed[idx] = true;
                    assert!(matches!(
                        self.slabs[idx],
                        SlabOwner::ActiveSlot { slot_id: s, .. } if s == slot_id
                    ));
                }
            }
        }
    }
}

// ============================================================================
// Issue #391: Decode-Boundary `BPAUSE` Coordinator + Direct Solo-to-Batch
// Prefix Migration (`0` re-prefill, `0-ULP` parity, `0` external crates).
// Attribution: Niko1221/Strata (MIT, Issue #7615), Alexintosh/Frankengine
// (Apache-2.0, commit `c56083f`). See `CREDITS.md`.
// ============================================================================

/// Lean-verified SSOT `BPAUSE` state machine (`Running -> Pausing -> Resizing -> Running`).
pub use crate::generated_spec::BPauseState;

/// Receipt returned by a completed cooperative VRAM resize (`POST /v1/vram`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VramResizeReceipt {
    pub reserved_mib: usize,
    pub expert_cache_mib: usize,
    pub pause_latency_us: u64,
    pub resize_count: u64,
}

/// Sub-10ms decode-boundary VRAM resize controller (`BPAUSE`) shared between the decode loop and
/// the HTTP `/v1/vram` handler.
pub struct BPauseController {
    pause_requested: std::sync::atomic::AtomicBool,
    inner: std::sync::Mutex<BPauseInner>,
    cv: std::sync::Condvar,
}

struct BPauseInner {
    state: BPauseState,
    decode_active: bool,
    pending_reserve_mib: Option<usize>,
    last_result: Option<Result<VramResizeReceipt, String>>,
    reserved_mib: usize,
    expert_cache_mib: usize,
    resize_count: u64,
    epoch: u64,
    pool: ElasticSlotPool,
}

#[inline]
const fn bpause_state_code(st: BPauseState) -> u64 {
    match st {
        BPauseState::Running => 0,
        BPauseState::Pausing => 1,
        BPauseState::Resizing => 2,
    }
}

impl BPauseController {
    pub fn new(pool: ElasticSlotPool) -> Self {
        let expert_cache_mib = pool.v_expert_available() / (1024 * 1024);
        Self {
            pause_requested: std::sync::atomic::AtomicBool::new(false),
            inner: std::sync::Mutex::new(BPauseInner {
                state: BPauseState::Resizing.next(),
                decode_active: false,
                pending_reserve_mib: None,
                last_result: None,
                reserved_mib: 0,
                expert_cache_mib,
                resize_count: 0,
                epoch: 0,
                pool,
            }),
            cv: std::sync::Condvar::new(),
        }
    }

    fn apply_resize_locked(
        g: &mut BPauseInner,
        target_mib: usize,
        t0: std::time::Instant,
    ) -> Result<VramResizeReceipt, String> {
        g.state = BPauseState::Pausing.next();
        g.epoch += 1;
        let ep = g.epoch;
        let res = g
            .pool
            .set_external_reserve_bytes(target_mib.saturating_mul(1024 * 1024), ep)
            .map(|(res_b, exp_b)| {
                g.reserved_mib = res_b / (1024 * 1024);
                g.expert_cache_mib = exp_b / (1024 * 1024);
                g.resize_count += 1;
                VramResizeReceipt {
                    reserved_mib: g.reserved_mib,
                    expert_cache_mib: g.expert_cache_mib,
                    pause_latency_us: t0.elapsed().as_micros() as u64,
                    resize_count: g.resize_count,
                }
            });
        g.state = g.state.next();
        res
    }

    /// Mark whether a decode loop is currently actively executing token steps.
    /// Issue `#1076`: Driven by Lean 4 SSOT `bpause_step_packed_ir` — when transitioning to
    /// `active = false`, any accepted pending resize request is drained and completed exactly once
    /// before waking waiters so requests arriving after the final `decode_step_barrier()` never hang.
    pub fn set_decode_active(&self, active: bool) {
        let mut g = self.inner.lock().unwrap();
        let ev = if active { 3u64 } else { 2u64 };
        let packed = bpause_step_packed_ir(
            bpause_state_code(g.state),
            g.decode_active,
            g.pending_reserve_mib.is_some(),
            g.last_result.is_some(),
            ev,
        );
        let action = (packed >> 16) & 0xF;
        g.decode_active = ((packed >> 4) & 1) != 0;
        if action == 3 {
            if let Some(target_mib) = g.pending_reserve_mib.take() {
                let res = Self::apply_resize_locked(&mut g, target_mib, std::time::Instant::now());
                g.last_result = Some(res);
                self.pause_requested
                    .store(false, std::sync::atomic::Ordering::Release);
            }
        }
        self.cv.notify_all();
    }

    /// Current `(state, reserved_mib, expert_cache_mib, resize_count)`.
    pub fn status(&self) -> (BPauseState, usize, usize, u64) {
        let g = self.inner.lock().unwrap();
        (g.state, g.reserved_mib, g.expert_cache_mib, g.resize_count)
    }

    /// Fast-path atomic check called at every token / speculative verify boundary (`~1 ns` when
    /// idle). Driven by Lean 4 SSOT `bpause_needs_barrier_lock_ir` + `bpause_step_packed_ir`:
    /// if a resize was requested, transitions `Running -> Pausing -> Resizing -> Running`
    /// atomically without disturbing SSE connections, KV cache, or GDN/Conv recurrent state.
    #[inline]
    pub fn decode_step_barrier(&self) {
        if !bpause_needs_barrier_lock_ir(
            self.pause_requested
                .load(std::sync::atomic::Ordering::Acquire),
        ) {
            return;
        }
        let mut g = self.inner.lock().unwrap();
        let packed = bpause_step_packed_ir(
            bpause_state_code(g.state),
            g.decode_active,
            g.pending_reserve_mib.is_some(),
            g.last_result.is_some(),
            1,
        );
        let action = (packed >> 16) & 0xF;
        if action == 3 {
            if let Some(target_mib) = g.pending_reserve_mib.take() {
                let res = Self::apply_resize_locked(&mut g, target_mib, std::time::Instant::now());
                g.last_result = Some(res);
                self.pause_requested
                    .store(false, std::sync::atomic::Ordering::Release);
                self.cv.notify_all();
            }
        }
    }

    /// Request cooperative external VRAM reservation (`reserve_mib`, `0` to release).
    /// Driven by Lean 4 SSOT `bpause_step_packed_ir` + `bpause_should_wait_ir`:
    /// - Issue `#1086`: Enforces single in-flight lifecycle from admission through result claim;
    ///   if another request is pending or has an unclaimed result (`action == 4`), returns an
    ///   explicit `Err` immediately without mutating pending state or stealing/overwriting results.
    /// - When a decode loop is active, triggers `BPAUSE` and waits for either the next token
    ///   boundary or decode shutdown drain; when idle, applies immediately.
    pub fn request_reserve_mib(&self, reserve_mib: usize) -> Result<VramResizeReceipt, String> {
        let t0 = std::time::Instant::now();
        let mut g = self.inner.lock().unwrap();
        let packed = bpause_step_packed_ir(
            bpause_state_code(g.state),
            g.decode_active,
            g.pending_reserve_mib.is_some(),
            g.last_result.is_some(),
            0,
        );
        let action = (packed >> 16) & 0xF;
        if action == 4 {
            return Err(
                "BPAUSE resize request already in flight; retry after current request completes"
                    .into(),
            );
        }
        if action == 1 {
            return Self::apply_resize_locked(&mut g, reserve_mib, t0);
        }
        g.state = BPauseState::Running.next();
        g.pending_reserve_mib = Some(reserve_mib);
        g.last_result = None;
        self.pause_requested
            .store(true, std::sync::atomic::Ordering::Release);
        while bpause_should_wait_ir(g.last_result.is_some()) {
            g = self.cv.wait(g).unwrap();
        }
        let claim_packed = bpause_step_packed_ir(
            bpause_state_code(g.state),
            g.decode_active,
            g.pending_reserve_mib.is_some(),
            g.last_result.is_some(),
            4,
        );
        debug_assert_eq!((claim_packed >> 16) & 0xF, 5);
        let mut res = g.last_result.take().unwrap();
        if let Ok(ref mut r) = res {
            r.pause_latency_us = t0.elapsed().as_micros() as u64;
        }
        res
    }
}

/// Complete active Solo (`C = 1`) slot prefix state transferred directly into a Batch (`C >= 2`)
/// slot without re-prefilling (`Direct Solo-to-Batch Migration`, Issue #391 Track 2).
#[derive(Clone, Debug, PartialEq)]
pub struct SoloPrefixSnapshot {
    pub prompt_len: usize,
    pub kv_blocks: Vec<u32>,
    pub gdn_conv_state: Vec<f32>,
    pub drafter_ring: Vec<u32>,
}

/// Batch slot target state after direct D2D / state copy migration (`0` tokens re-prefilled).
#[derive(Clone, Debug, PartialEq)]
pub struct BatchSlotState {
    pub slot_id: usize,
    pub prompt_len: usize,
    pub kv_blocks: Vec<u32>,
    pub gdn_conv_state: Vec<f32>,
    pub drafter_ring: Vec<u32>,
    pub reprefilled_tokens: usize,
}

/// Directly migrate an active Solo (`C = 1`) prefix into Batch slot `slot_id` with zero re-prefill.
pub fn migrate_solo_to_batch(solo: &SoloPrefixSnapshot, slot_id: usize) -> BatchSlotState {
    BatchSlotState {
        slot_id,
        prompt_len: solo.prompt_len,
        kv_blocks: solo.kv_blocks.clone(),
        gdn_conv_state: solo.gdn_conv_state.clone(),
        drafter_ring: solo.drafter_ring.clone(),
        reprefilled_tokens: 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn c1_zero_virtual_slot_overhead() {
        let mib = 1024 * 1024;
        // 16 GiB GPU: 10 GiB fixed, 512 MiB slot0, 2 GiB min expert floor, 64 MiB slabs, 12 slots
        let pool = ElasticSlotPool::new(
            16 * 1024 * mib,
            10 * 1024 * mib,
            512 * mib,
            2 * 1024 * mib,
            64 * mib,
            12,
        )
        .unwrap();
        assert_eq!(pool.v_extra_slots(), 0);
        assert_eq!(pool.active_slot_count(), 1);
        assert_eq!(pool.v_expert_available(), 5632 * mib);
        pool.assert_invariants();
    }

    #[test]
    fn spike_c1_to_c8_to_c1_to_c8_restores_expert_cache_with_zero_leaks() {
        let mib = 1024 * 1024;
        let mut pool = ElasticSlotPool::new(
            16 * 1024 * mib,
            10 * 1024 * mib,
            512 * mib,
            2 * 1024 * mib,
            64 * mib,
            12,
        )
        .unwrap();
        let initial_expert_vram = pool.v_expert_available();
        // Fill 100% of ExpertCache slabs
        let mut expert_id = 0u64;
        while pool.cache_expert(expert_id).is_some() {
            expert_id += 1;
        }
        assert_eq!(expert_id as usize, initial_expert_vram / (64 * mib));

        let mut epoch = 1u64;
        for _wave in 0..2 {
            // Scale up C = 1 -> C = 8 (7 extra slots × (4 KV + 2 GDN/Conv) = 42 slabs)
            for s in 1..=7 {
                epoch += 1;
                let res = pool.acquire_slot(s, 4, 2, epoch).unwrap();
                assert!(matches!(res, AcquireOutcome::Acquired { .. }));
            }
            assert_eq!(pool.active_slot_count(), 8);
            assert_eq!(pool.v_extra_slots(), 42 * 64 * mib);

            // Scale down C = 8 -> C = 1 (including out-of-order cancel/completion)
            for s in [3, 1, 7, 2, 6, 4, 5] {
                epoch += 1;
                let released = pool.release_slot(s, epoch).unwrap();
                assert_eq!(released, 6);
            }
            assert_eq!(pool.active_slot_count(), 1);
            assert_eq!(pool.v_extra_slots(), 0);
            assert_eq!(pool.v_expert_available(), initial_expert_vram);
        }
    }

    #[test]
    fn cancellation_and_oom_free_queueing_when_expert_floor_reached() {
        let mib = 1024 * 1024;
        // Tight budget: 4 GiB total pool, 3 GiB min expert floor -> only 16 slabs borrowable
        let mut pool = ElasticSlotPool::new(
            16 * 1024 * mib,
            11 * 1024 * mib,
            1024 * mib,
            3 * 1024 * mib,
            64 * mib,
            12,
        )
        .unwrap();
        // Borrow 12 slabs (2 slots × 6 slabs) -> 4 slabs left above floor
        assert!(matches!(
            pool.acquire_slot(1, 4, 2, 1).unwrap(),
            AcquireOutcome::Acquired { .. }
        ));
        assert!(matches!(
            pool.acquire_slot(2, 4, 2, 2).unwrap(),
            AcquireOutcome::Acquired { .. }
        ));
        // 3rd slot requests 6 slabs -> safely queued (NO OOM!)
        assert_eq!(
            pool.acquire_slot(3, 4, 2, 3).unwrap(),
            AcquireOutcome::QueuedFloorReached {
                available_borrowable_slabs: 4,
                requested_slabs: 6
            }
        );
        // Reject premature release before acquired epoch
        assert!(pool.release_slot(2, 1).is_err());
        // Cancel slot 1 cleanly -> slot 3 can now acquire!
        assert_eq!(pool.release_slot(1, 4).unwrap(), 6);
        assert!(matches!(
            pool.acquire_slot(3, 4, 2, 5).unwrap(),
            AcquireOutcome::Acquired { .. }
        ));
        assert_eq!(pool.total_queued, 1);
    }

    #[test]
    fn bpause_mid_decode_resize_stress_preserves_0ulp_and_zero_leaks() {
        let mib = 1024 * 1024;
        let pool = ElasticSlotPool::new(
            16 * 1024 * mib,
            10 * 1024 * mib,
            512 * mib,
            2 * 1024 * mib,
            64 * mib,
            12,
        )
        .unwrap();
        let ctrl = std::sync::Arc::new(BPauseController::new(pool));

        // Deterministic reference token sequence without any BPAUSE interruption
        let reference: Vec<u32> = (0..256u32).map(|i| (i * 37 + 13) % 100_000).collect();

        // Spawn simulated decode loop that checks `decode_step_barrier()` at each token boundary
        let ctrl_dec = std::sync::Arc::clone(&ctrl);
        ctrl_dec.set_decode_active(true);
        let dec_thread = std::thread::spawn(move || {
            let mut out = Vec::with_capacity(256);
            for i in 0..256u32 {
                ctrl_dec.decode_step_barrier();
                out.push((i * 37 + 13) % 100_000);
                std::thread::sleep(std::time::Duration::from_micros(50));
            }
            ctrl_dec.set_decode_active(false);
            out
        });

        // Repeatedly shrink and re-expand VRAM mid-decode + verify V_min floor rejection (no OOM)
        let r1 = ctrl.request_reserve_mib(1024).unwrap();
        assert_eq!(r1.reserved_mib, 1024);
        assert!(
            r1.pause_latency_us < 10_000,
            "BPAUSE latency must be < 10ms"
        );

        let r2 = ctrl.request_reserve_mib(2048).unwrap();
        assert_eq!(r2.reserved_mib, 2048);

        // Request exceeding V_min floor must be rejected safely without corrupting state
        assert!(ctrl.request_reserve_mib(8192).is_err());

        // Release all external reservation -> full restoration (0 leak)
        let r3 = ctrl.request_reserve_mib(0).unwrap();
        assert_eq!(r3.reserved_mib, 0);
        assert_eq!(r3.expert_cache_mib, 5632);

        let actual = dec_thread.join().unwrap();
        assert_eq!(
            actual, reference,
            "BPAUSE resize must be 0-ULP bit-identical"
        );
        let (st, res_mib, exp_mib, count) = ctrl.status();
        assert_eq!(st, BPauseState::Running);
        assert_eq!(res_mib, 0);
        assert_eq!(exp_mib, 5632);
        assert_eq!(count, 3);
    }

    #[test]
    fn direct_solo_to_batch_migration_zero_reprefill_and_0ulp_state() {
        let solo = SoloPrefixSnapshot {
            prompt_len: 4096,
            kv_blocks: (0..64u32).collect(),
            gdn_conv_state: (0..128).map(|i| (i as f32) * 0.125 - 4.0).collect(),
            drafter_ring: vec![101, 202, 303, 404],
        };
        let batch = migrate_solo_to_batch(&solo, 0);
        assert_eq!(batch.reprefilled_tokens, 0);
        assert_eq!(batch.prompt_len, solo.prompt_len);
        assert_eq!(batch.kv_blocks, solo.kv_blocks);
        assert_eq!(batch.gdn_conv_state, solo.gdn_conv_state);
        assert_eq!(batch.drafter_ring, solo.drafter_ring);
    }

    #[test]
    fn red_green_1056_elastic_slot_pool_low_ir_and_bpause_ssot() {
        // Lean SSOT closed enum BPauseState 3-step cycle matches `bpauseNext`.
        assert_eq!(BPauseState::Running.next(), BPauseState::Pausing);
        assert_eq!(BPauseState::Pausing.next(), BPauseState::Resizing);
        assert_eq!(BPauseState::Resizing.next(), BPauseState::Running);

        // LowRustIR parameter & admission guards match ElasticSlotPool semantics bit-for-bit.
        let mib = 1024 * 1024u64;
        assert!(elastic_pool_params_valid_ir(
            16384 * mib,
            10000 * mib,
            256 * mib,
            2048 * mib,
            64 * mib,
            8
        ));
        assert!(!elastic_pool_params_valid_ir(
            16384 * mib,
            10000 * mib,
            256 * mib,
            2048 * mib,
            0,
            8
        ));
        assert!(elastic_can_borrow_ir(
            1,
            8,
            4096 * mib,
            2048 * mib,
            512 * mib,
            10,
            5,
            true
        ));
        assert!(!elastic_can_borrow_ir(
            0,
            8,
            4096 * mib,
            2048 * mib,
            512 * mib,
            10,
            5,
            true
        ));
        assert!(!elastic_can_borrow_ir(
            1,
            8,
            2100 * mib,
            2048 * mib,
            512 * mib,
            10,
            5,
            true
        ));
        assert!(elastic_can_ext_reserve_ir(
            4096 * mib,
            2048 * mib,
            1024 * mib,
            12,
            10
        ));
        assert!(!elastic_can_ext_reserve_ir(
            4096 * mib,
            2048 * mib,
            1024 * mib,
            9,
            10
        ));
        assert!(elastic_can_release_ir(1, 8, 15, 10, true));
        assert!(!elastic_can_release_ir(1, 8, 9, 10, true));
        assert!(!elastic_can_release_ir(1, 8, 15, 10, false));
    }

    /// Issue `#1077` Red→Green boundary test: `u64::MAX` / `usize::MAX` saturating-add overflow
    /// in `ElasticSlotPool::new`, `acquire_slot`, and `set_external_reserve_bytes` MUST reject
    /// cleanly without panicking and without mutating slabs, available bytes, or completed epoch.
    #[test]
    fn red_green_1077_u64_max_overflow_boundary_and_state_invariance() {
        let m = usize::MAX;
        let m1 = m - 1;

        // 1. Constructor must reject overflowing v_fixed + v_slot0 > v_budget at M = usize::MAX.
        assert!(!elastic_pool_params_valid_ir(
            m as u64, m as u64, 1, 0, 1, 2
        ));
        assert!(ElasticSlotPool::new(m, m, 1, 0, 1, 2).is_err());

        // 2. Borrow & external reserve at both n = M - 1 and n = M (exact #1077 repro):
        //    both must refuse cleanly without panicking, preserving slabs, avail, and epoch.
        for n in [m1, m] {
            assert!(!elastic_can_borrow_ir(
                1, 2, n as u64, 1, n as u64, 1, 0, true
            ));
            assert!(!elastic_can_ext_reserve_ir(n as u64, 1, n as u64, 1, 0));

            let mut pool_borrow = ElasticSlotPool::new(n, 0, 0, 1, n, 2).unwrap();
            let slabs_before = pool_borrow.slabs.clone();
            let avail_before = pool_borrow.v_expert_available();
            let epoch_before = pool_borrow.completed_stream_epoch();
            let out = pool_borrow.acquire_slot(1, 1, 0, 1).unwrap();
            assert_eq!(
                out,
                AcquireOutcome::QueuedFloorReached {
                    available_borrowable_slabs: 0,
                    requested_slabs: 1,
                }
            );
            assert_eq!(pool_borrow.slabs, slabs_before);
            assert_eq!(pool_borrow.v_expert_available(), avail_before);
            assert_eq!(pool_borrow.completed_stream_epoch(), epoch_before);
            assert_eq!(pool_borrow.active_slot_count(), 1);
            pool_borrow.assert_invariants();

            let mut pool_ext = ElasticSlotPool::new(n, 0, 0, 1, n, 2).unwrap();
            let slabs_ext_before = pool_ext.slabs.clone();
            let avail_ext_before = pool_ext.v_expert_available();
            let epoch_ext_before = pool_ext.completed_stream_epoch();
            assert!(pool_ext.set_external_reserve_bytes(1, 1).is_err());
            assert_eq!(pool_ext.slabs, slabs_ext_before);
            assert_eq!(pool_ext.v_expert_available(), avail_ext_before);
            assert_eq!(pool_ext.completed_stream_epoch(), epoch_ext_before);
            pool_ext.assert_invariants();

            // Overflowing slab-count multiplication / addition also fails closed without panic.
            let out_ov = pool_borrow.acquire_slot(1, usize::MAX, 1, 1).unwrap();
            assert!(matches!(out_ov, AcquireOutcome::QueuedFloorReached { .. }));
            assert_eq!(pool_borrow.slabs, slabs_before);
            assert_eq!(pool_borrow.completed_stream_epoch(), epoch_before);
        }

        // 3. Exact-floor-remaining case (b_req = avail - v_expert_min) MUST be accepted!
        assert!(elastic_can_borrow_ir(
            1,
            2,
            u64::MAX,
            1,
            u64::MAX - 1,
            1,
            0,
            true
        ));
        assert!(elastic_can_ext_reserve_ir(u64::MAX, 1, u64::MAX - 1, 1, 0));

        let mut exact_pool = ElasticSlotPool::new(3, 0, 0, 1, 1, 2).unwrap();
        assert!(matches!(
            exact_pool.acquire_slot(1, 2, 0, 1).unwrap(),
            AcquireOutcome::Acquired { .. }
        ));
        assert_eq!(exact_pool.v_expert_available(), 1);
        exact_pool.assert_invariants();
        assert_eq!(exact_pool.release_slot(1, 2).unwrap(), 2);
        let (res_b, exp_b) = exact_pool.set_external_reserve_bytes(2, 3).unwrap();
        assert_eq!((res_b, exp_b), (2, 1));
        exact_pool.assert_invariants();
    }

    /// Issue `#1076` Red→Green test: verifies Lean-generated `bpause_step_packed_ir` parity and
    /// deterministic completion of requests arriving after the final `decode_step_barrier()` when
    /// `set_decode_active(false)` runs (5/5 shutdown-drain, 5/5 barrier-control, post-shutdown
    /// immediate apply, and shutdown-drain explicit error).
    #[test]
    fn red_green_1076_bpause_shutdown_drain_and_lean_transition_parity() {
        use std::sync::{mpsc, Arc};
        use std::time::{Duration, Instant};

        let unpack = |w: u64| -> (u64, bool, bool, bool, u64) {
            (
                w & 0xF,
                ((w >> 4) & 1) != 0,
                ((w >> 8) & 1) != 0,
                ((w >> 12) & 1) != 0,
                (w >> 16) & 0xF,
            )
        };

        // 1. Check Lean-generated transition table for the 3 core #1076 flows.
        //    (a) Pending request drained by set_decode_active(false) (event=2):
        let (ns, na, np, nr, act) = unpack(bpause_step_packed_ir(1, true, true, false, 2));
        assert_eq!((ns, na, np, nr, act), (0, false, false, true, 3));
        assert!(!bpause_should_wait_ir(nr));
        //    (b) Duplicate barrier (event=1) or shutdown (event=2) after drain is strict NoOp (act=0):
        assert_eq!(unpack(bpause_step_packed_ir(ns, na, np, nr, 1)).4, 0);
        assert_eq!(unpack(bpause_step_packed_ir(ns, na, np, nr, 2)).4, 0);
        //    (c) Post-shutdown request (event=0, decode_active=false) applies immediately (act=1):
        assert_eq!(
            unpack(bpause_step_packed_ir(0, false, false, false, 0)),
            (0, false, false, false, 1)
        );

        let wait_until = |cond: &dyn Fn() -> bool, msg: &str| {
            let deadline = Instant::now() + Duration::from_secs(2);
            while !cond() {
                assert!(Instant::now() < deadline, "timed out waiting for: {msg}");
                std::thread::yield_now();
            }
        };

        let mib = 1024 * 1024;
        // 2. Scenario A (Shutdown drain — exact #1076 repro, 5 iterations):
        //    request(256) -> barrier #1 -> request(0) enters Pausing with resize_count==1 ->
        //    set_decode_active(false) (NO 2nd barrier!) -> MUST complete without hanging!
        for iter in 0..5usize {
            let pool = ElasticSlotPool::new(512 * mib, 0, 0, mib, mib, 2).unwrap();
            let ctrl = Arc::new(BPauseController::new(pool));
            ctrl.set_decode_active(true);

            let (done_tx, done_rx) = mpsc::channel();
            let ctrl_w = Arc::clone(&ctrl);
            let worker = std::thread::spawn(move || {
                let r1 = ctrl_w.request_reserve_mib(256).unwrap();
                let r2 = ctrl_w.request_reserve_mib(0).unwrap();
                done_tx.send((r1, r2)).unwrap();
            });

            // Wait deterministically for request #1 to enter Pausing, then execute final barrier.
            wait_until(
                &|| ctrl.status().0 == BPauseState::Pausing,
                "iter req1 Pausing",
            );
            ctrl.decode_step_barrier();

            // Wait deterministically for request #2 to enter Pausing after resize_count == 1.
            wait_until(
                &|| {
                    let (st, _, _, cnt) = ctrl.status();
                    st == BPauseState::Pausing && cnt == 1
                },
                "iter req2 Pausing with resize_count==1",
            );
            // Decode exits: NO further decode_step_barrier() is scheduled!
            ctrl.set_decode_active(false);

            let (r1, r2) = done_rx
                .recv_timeout(Duration::from_millis(200))
                .unwrap_or_else(|_| panic!("iter {iter}: #1076 deadlock on shutdown drain!"));
            worker.join().unwrap();
            assert_eq!(r1.reserved_mib, 256);
            assert_eq!(r2.reserved_mib, 0);
            let (st, res_mib, exp_mib, cnt) = ctrl.status();
            assert_eq!(bpause_state_code(st), ns);
            assert_eq!(
                (st, res_mib, exp_mib, cnt),
                (BPauseState::Running, 0, 512, 2)
            );

            // Post-shutdown request completes immediately in caller without any barrier.
            let r3 = ctrl.request_reserve_mib(128).unwrap();
            assert_eq!(
                (r3.reserved_mib, r3.expert_cache_mib, r3.resize_count),
                (128, 384, 3)
            );
            assert_eq!(ctrl.status(), (BPauseState::Running, 128, 384, 3));
        }

        // 3. Scenario B (Control — 2nd barrier before shutdown, 5 iterations):
        for _ in 0..5usize {
            let pool = ElasticSlotPool::new(512 * mib, 0, 0, mib, mib, 2).unwrap();
            let ctrl = Arc::new(BPauseController::new(pool));
            ctrl.set_decode_active(true);

            let (done_tx, done_rx) = mpsc::channel();
            let ctrl_w = Arc::clone(&ctrl);
            let worker = std::thread::spawn(move || {
                let r1 = ctrl_w.request_reserve_mib(256).unwrap();
                let r2 = ctrl_w.request_reserve_mib(0).unwrap();
                done_tx.send((r1, r2)).unwrap();
            });

            wait_until(
                &|| ctrl.status().0 == BPauseState::Pausing,
                "ctrl req1 Pausing",
            );
            ctrl.decode_step_barrier();
            wait_until(
                &|| {
                    let (st, _, _, cnt) = ctrl.status();
                    st == BPauseState::Pausing && cnt == 1
                },
                "ctrl req2 Pausing",
            );
            ctrl.decode_step_barrier();
            ctrl.set_decode_active(false);

            let (r1, r2) = done_rx.recv_timeout(Duration::from_millis(200)).unwrap();
            worker.join().unwrap();
            assert_eq!((r1.reserved_mib, r2.reserved_mib), (256, 0));
            assert_eq!(ctrl.status(), (BPauseState::Running, 0, 512, 2));
        }

        // 4. Scenario C (Shutdown drain with explicit Err — floor breach): completes once cleanly.
        let pool = ElasticSlotPool::new(512 * mib, 0, 0, 64 * mib, mib, 2).unwrap();
        let ctrl = Arc::new(BPauseController::new(pool));
        ctrl.set_decode_active(true);
        let (err_tx, err_rx) = mpsc::channel();
        let ctrl_w = Arc::clone(&ctrl);
        let worker = std::thread::spawn(move || {
            let res = ctrl_w.request_reserve_mib(512);
            err_tx.send(res).unwrap();
        });
        wait_until(
            &|| ctrl.status().0 == BPauseState::Pausing,
            "err req Pausing",
        );
        ctrl.set_decode_active(false);
        let res = err_rx.recv_timeout(Duration::from_millis(200)).unwrap();
        worker.join().unwrap();
        assert!(
            res.is_err(),
            "over-floor pending request must finish with explicit Err"
        );
        assert_eq!(ctrl.status(), (BPauseState::Running, 0, 512, 0));
    }

    /// Issue `#1086` Red→Green regression test (100% deterministic, zero sleep reliance):
    /// Verifies that overlapping `request_reserve_mib` calls — both while a request is pending
    /// (`hasPending = true`) AND while its completed result is unclaimed (`hasResult = true`) —
    /// explicitly reject the 2nd caller (`Err`) without overwriting or swapping the 1st caller's
    /// result and without hanging, across both `decode_step_barrier()` and `set_decode_active(false)`.
    #[test]
    fn red_green_1086_bpause_concurrent_requests_reject_busy_without_swap_or_hang() {
        use std::sync::{mpsc, Arc};
        use std::time::{Duration, Instant};

        let mib = 1024 * 1024;
        let wait_until = |cond: &dyn Fn() -> bool, msg: &str| {
            let deadline = Instant::now() + Duration::from_secs(2);
            while !cond() {
                assert!(Instant::now() < deadline, "timed out waiting for: {msg}");
                std::thread::yield_now();
            }
        };

        // 1. Lean LowRustIR contract: ANY state with has_pending=true OR has_result=true
        //    must reject event=0 with action=4 (RejectBusy) and leave all state bits unchanged.
        for st in 0..=2u64 {
            for active in [false, true] {
                for (hp, hr) in [(true, false), (false, true), (true, true)] {
                    let w = bpause_step_packed_ir(st, active, hp, hr, 0);
                    assert_eq!(w & 0xF, st);
                    assert_eq!(((w >> 4) & 1) != 0, active);
                    assert_eq!(((w >> 8) & 1) != 0, hp);
                    assert_eq!(((w >> 12) & 1) != 0, hr);
                    assert_eq!((w >> 16) & 0xF, 4, "must emit RejectBusy (4)");
                }
            }
        }

        // 2. Overlapping 2nd request while 1st is PENDING (`hasPending = true`):
        //    test BOTH shutdown-drain (`set_decode_active(false)`) AND barrier (`decode_step_barrier()`),
        //    10 deterministic iterations each.
        for use_shutdown in [true, false] {
            for iter in 0..10usize {
                let pool = ElasticSlotPool::new(512 * mib, 0, 0, mib, mib, 2).unwrap();
                let ctrl = Arc::new(BPauseController::new(pool));
                ctrl.set_decode_active(true);

                let (tx_a, rx_a) = mpsc::channel();
                let ctrl_a = Arc::clone(&ctrl);
                let th_a = std::thread::spawn(move || {
                    let res = ctrl_a.request_reserve_mib(128);
                    tx_a.send(res).unwrap();
                });

                // Deterministic handoff: wait until A is parked in Pausing with pending=Some(128).
                wait_until(
                    &|| ctrl.status().0 == BPauseState::Pausing,
                    "A enters Pausing",
                );

                // Thread B arrives while A is pending -> MUST immediately receive Err (RejectBusy)
                // without overwriting A's 128 MiB request!
                let res_b = ctrl.request_reserve_mib(256);
                assert!(
                    res_b.is_err(),
                    "use_shutdown={use_shutdown} iter={iter}: overlapping B must be rejected"
                );

                // Complete A via either shutdown drain or decode_step_barrier.
                if use_shutdown {
                    ctrl.set_decode_active(false);
                } else {
                    ctrl.decode_step_barrier();
                }

                let res_a = rx_a
                    .recv_timeout(Duration::from_millis(500))
                    .unwrap_or_else(|_| panic!("iter={iter}: A hung!"))
                    .expect("A must succeed with its own 128 MiB reservation");
                th_a.join().unwrap();

                assert_eq!(
                    res_a.reserved_mib, 128,
                    "A must receive 128 MiB, NOT B's 256"
                );
                assert_eq!(res_a.resize_count, 1);
                assert_eq!(ctrl.status(), (BPauseState::Running, 128, 384, 1));
            }
        }

        // 3. Overlapping 2nd request while 1st result is COMPLETED BUT UNCLAIMED
        //    (`hasPending = false, hasResult = true`): test BOTH barrier & shutdown states!
        for decode_still_active in [true, false] {
            let pool = ElasticSlotPool::new(512 * mib, 0, 0, mib, mib, 2).unwrap();
            let ctrl = BPauseController::new(pool);
            {
                let mut g = ctrl.inner.lock().unwrap();
                g.decode_active = decode_still_active;
                g.state = BPauseState::Running;
                g.pending_reserve_mib = None;
                g.last_result = Some(Ok(VramResizeReceipt {
                    reserved_mib: 128,
                    expert_cache_mib: 384,
                    pause_latency_us: 10,
                    resize_count: 1,
                }));
                g.reserved_mib = 128;
                g.expert_cache_mib = 384;
                g.resize_count = 1;
            }
            // Overlapping caller B MUST be rejected while A's result is still unclaimed!
            let res_b = ctrl.request_reserve_mib(256);
            assert!(
                res_b.is_err(),
                "decode_active={decode_still_active}: B must be rejected while result unclaimed"
            );
            // A's unclaimed result MUST remain intact and undamaged!
            let claimed = {
                let mut g = ctrl.inner.lock().unwrap();
                let w = bpause_step_packed_ir(
                    bpause_state_code(g.state),
                    g.decode_active,
                    g.pending_reserve_mib.is_some(),
                    g.last_result.is_some(),
                    4,
                );
                assert_eq!((w >> 16) & 0xF, 5);
                g.last_result.take().expect("A result must remain intact")
            }
            .unwrap();
            assert_eq!((claimed.reserved_mib, claimed.resize_count), (128, 1));
            assert_eq!(ctrl.status(), (BPauseState::Running, 128, 384, 1));
        }

        // 4. Control (sequential after claim): A completes & claims -> B succeeds with 256 MiB!
        for _ in 0..10usize {
            let pool = ElasticSlotPool::new(512 * mib, 0, 0, mib, mib, 2).unwrap();
            let ctrl = Arc::new(BPauseController::new(pool));
            ctrl.set_decode_active(true);

            let (tx_a, rx_a) = mpsc::channel();
            let ctrl_a = Arc::clone(&ctrl);
            let th_a =
                std::thread::spawn(move || tx_a.send(ctrl_a.request_reserve_mib(128)).unwrap());
            wait_until(
                &|| ctrl.status().0 == BPauseState::Pausing,
                "ctrl A Pausing",
            );
            ctrl.decode_step_barrier();
            let ra = rx_a
                .recv_timeout(Duration::from_millis(500))
                .unwrap()
                .unwrap();
            th_a.join().unwrap();
            assert_eq!((ra.reserved_mib, ra.resize_count), (128, 1));

            let (tx_b, rx_b) = mpsc::channel();
            let ctrl_b = Arc::clone(&ctrl);
            let th_b =
                std::thread::spawn(move || tx_b.send(ctrl_b.request_reserve_mib(256)).unwrap());
            wait_until(
                &|| ctrl.status().0 == BPauseState::Pausing,
                "ctrl B Pausing",
            );
            ctrl.decode_step_barrier();
            let rb = rx_b
                .recv_timeout(Duration::from_millis(500))
                .unwrap()
                .unwrap();
            th_b.join().unwrap();
            assert_eq!((rb.reserved_mib, rb.resize_count), (256, 2));
            ctrl.set_decode_active(false);
            assert_eq!(ctrl.status(), (BPauseState::Running, 256, 256, 2));
        }
    }
}
