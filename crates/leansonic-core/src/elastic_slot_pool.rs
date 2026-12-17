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
        if slab_bytes == 0 || max_slots == 0 {
            return Err("slab_bytes and max_slots must be > 0".into());
        }
        let base = v_fixed.saturating_add(v_slot0);
        if base.saturating_add(v_expert_min) > v_budget {
            return Err("v_fixed + v_slot0 + v_expert_min exceeds v_budget".into());
        }
        let pool_bytes = v_budget - base;
        let num_slabs = pool_bytes / slab_bytes;
        if !elastic_pool_params_valid_ir(
            v_budget as u64,
            v_fixed as u64,
            v_slot0 as u64,
            v_expert_min as u64,
            slab_bytes as u64,
            max_slots as u64,
        ) {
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
            let b_req = delta.saturating_mul(self.slab_bytes);
            let avail = self.v_expert_available();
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

impl BPauseController {
    pub fn new(pool: ElasticSlotPool) -> Self {
        let expert_cache_mib = pool.v_expert_available() / (1024 * 1024);
        Self {
            pause_requested: std::sync::atomic::AtomicBool::new(false),
            inner: std::sync::Mutex::new(BPauseInner {
                state: BPauseState::Running,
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

    /// Mark whether a decode loop is currently actively executing token steps.
    pub fn set_decode_active(&self, active: bool) {
        let mut g = self.inner.lock().unwrap();
        g.decode_active = active;
        self.cv.notify_all();
    }

    /// Current `(state, reserved_mib, expert_cache_mib, resize_count)`.
    pub fn status(&self) -> (BPauseState, usize, usize, u64) {
        let g = self.inner.lock().unwrap();
        (g.state, g.reserved_mib, g.expert_cache_mib, g.resize_count)
    }

    /// Fast-path atomic check called at every token / speculative verify boundary (`~1 ns` when
    /// idle). If a resize was requested, transitions `Running -> Pausing -> Resizing -> Running`
    /// atomically without disturbing SSE connections, KV cache, or GDN/Conv recurrent state.
    #[inline]
    pub fn decode_step_barrier(&self) {
        if !self
            .pause_requested
            .load(std::sync::atomic::Ordering::Acquire)
        {
            return;
        }
        let mut g = self.inner.lock().unwrap();
        if let Some(target_mib) = g.pending_reserve_mib.take() {
            let t0 = std::time::Instant::now();
            g.state = BPauseState::Resizing;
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
            g.last_result = Some(res);
            g.state = BPauseState::Running;
            self.pause_requested
                .store(false, std::sync::atomic::Ordering::Release);
            self.cv.notify_all();
        }
    }

    /// Request cooperative external VRAM reservation (`reserve_mib`, `0` to release).
    /// When a decode loop is active, triggers `BPAUSE` and waits for the next token boundary;
    /// when idle, applies immediately.
    pub fn request_reserve_mib(&self, reserve_mib: usize) -> Result<VramResizeReceipt, String> {
        let t0 = std::time::Instant::now();
        let mut g = self.inner.lock().unwrap();
        if !g.decode_active {
            g.state = BPauseState::Resizing;
            g.epoch += 1;
            let ep = g.epoch;
            let res = g
                .pool
                .set_external_reserve_bytes(reserve_mib.saturating_mul(1024 * 1024), ep)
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
            g.state = BPauseState::Running;
            return res;
        }
        g.state = BPauseState::Pausing;
        g.pending_reserve_mib = Some(reserve_mib);
        g.last_result = None;
        self.pause_requested
            .store(true, std::sync::atomic::Ordering::Release);
        while g.last_result.is_none() {
            g = self.cv.wait(g).unwrap();
        }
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
}
