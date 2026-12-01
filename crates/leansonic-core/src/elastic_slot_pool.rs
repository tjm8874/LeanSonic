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
        if slab_bytes == 0 || max_slots == 0 {
            return Err("slab_bytes and max_slots must be > 0".into());
        }
        let base = v_fixed.saturating_add(v_slot0);
        if base.saturating_add(v_expert_min) > v_budget {
            return Err("v_fixed + v_slot0 + v_expert_min exceeds v_budget".into());
        }
        let pool_bytes = v_budget - base;
        let num_slabs = pool_bytes / slab_bytes;
        let min_slabs = v_expert_min.div_ceil(slab_bytes);
        if num_slabs < min_slabs {
            return Err("pool slab count below v_expert_min floor".into());
        }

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
        let needed = kv_slabs.saturating_add(rec_slabs);
        let b_req = needed.saturating_mul(self.slab_bytes);
        let avail_bytes = self.v_expert_available();
        if avail_bytes < self.v_expert_min.saturating_add(b_req) {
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
                    if completed_epoch < acquired_epoch {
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
}
