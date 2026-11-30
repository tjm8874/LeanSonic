//! Issue #334 Track 2: In-Place Sticky-Slot (`IdleCached`) Multi-Turn KV + GDN/ShortConv/PLE
//! State Persistence for `leansonic serve`.
//!
//! Backed by constructive Lean 4 proofs in `spec/LeanSonic/Proofs/HadamardKvStickySlot.lean`:
//! - `sticky_slot_reuse_strict_prefix_bound` (`L_reuse < prompt.len()`)
//! - `sticky_slot_delta_prefill_eq_cold` (`0-ULP` bit-exact equivalence vs cold full prefill)
//! - `sticky_slot_ple_seed_exact` (`9`-token PLE / Engram tail sync, `tessera#1247`)
//! - `sticky_slot_state_partition` (mutually exclusive `Free | Active | IdleCached`, zero leaks)
//!
//! Attribution: clean-room design avoiding host KV copy thrashing (`Niko1221/Strata#4450`, MIT),
//! adopting zero-copy in-place LRU slot pinning (`ashhart/TensorFold#5681`, Apache-2.0) and
//! PLE prefix tail seeding (`kindlingai/tessera#1247`, MIT). No code was copied. See `CREDITS.md`.

/// Lifecycle state of one physical engine slot (`0..n_slots`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StickySlotState {
    Free,
    Active,
    /// Slot retains its exact in-place VRAM KV + recurrent (`GDN`/`ShortConv`/`PLE`) state
    /// at the committed token history `tokens`. Zero host copies are performed on release.
    IdleCached {
        tokens: Vec<u32>,
        last_used: u64,
    },
}

/// Result of acquiring a physical slot for an incoming prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotAcquisition {
    pub slot_id: usize,
    /// Number of leading prompt tokens already resident in `slot_id`'s in-place VRAM state.
    /// Guaranteed `reuse_len < prompt.len()` whenever `prompt.len() > 0`.
    /// When `reuse_len == 0`, the caller MUST reset the slot before prefilling `prompt`.
    /// When `reuse_len > 0`, the caller skips `reset()` and prefills only `&prompt[reuse_len..]`.
    pub reuse_len: usize,
}

/// Zero-copy in-place sticky-slot table (`Free | Active | IdleCached`) with LRU eviction.
///
/// For stateful recurrent models (`Inkling-2` ShortConv / `Qwen3.8` GDN + PLE), an in-place
/// slot's recurrent tip is valid specifically at `cached.len()`, so an exact prefix match
/// (`prompt.starts_with(cached) && cached.len() < prompt.len()`) reuses all `cached.len()`
/// tokens with `0-ULP` equivalence to cold full prefill and zero KV copies!
#[derive(Debug, Clone)]
pub struct StickySlotTable {
    slots: Vec<StickySlotState>,
    tick: u64,
    pub total_acquisitions: u64,
    pub cache_hits: u64,
    pub reused_tokens: u64,
}

impl StickySlotTable {
    pub fn new(n_slots: usize) -> Self {
        Self {
            slots: vec![StickySlotState::Free; n_slots],
            tick: 0,
            total_acquisitions: 0,
            cache_hits: 0,
            reused_tokens: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Returns `true` if at least one slot is `Free` or `IdleCached` (immediately acquirable).
    pub fn has_available(&self) -> bool {
        self.slots
            .iter()
            .any(|s| !matches!(s, StickySlotState::Active))
    }

    /// Acquires a slot for `prompt`, preferring:
    /// 1. The `IdleCached` slot with the longest exact strict prefix (`cached.len() < prompt.len()`
    ///    and `prompt.starts_with(cached)`), reusing all `cached.len()` tokens in-place (`0-ULP`).
    /// 2. Any `Free` slot (`reuse_len = 0`).
    /// 3. The least-recently-used `IdleCached` slot (`reuse_len = 0`, evicted in-place).
    pub fn acquire(&mut self, prompt: &[u32]) -> Option<SlotAcquisition> {
        let mut best_hit: Option<(usize, usize)> = None;
        for (id, st) in self.slots.iter().enumerate() {
            if let StickySlotState::IdleCached { tokens, .. } = st {
                let n = tokens.len();
                if n > 0
                    && n < prompt.len()
                    && prompt[..n] == tokens[..]
                    && best_hit.is_none_or(|(_, best_n)| n > best_n)
                {
                    best_hit = Some((id, n));
                }
            }
        }

        if let Some((slot_id, reuse_len)) = best_hit {
            self.slots[slot_id] = StickySlotState::Active;
            self.total_acquisitions += 1;
            self.cache_hits += 1;
            self.reused_tokens += reuse_len as u64;
            return Some(SlotAcquisition { slot_id, reuse_len });
        }

        if let Some(slot_id) = self
            .slots
            .iter()
            .position(|s| matches!(s, StickySlotState::Free))
        {
            self.slots[slot_id] = StickySlotState::Active;
            self.total_acquisitions += 1;
            return Some(SlotAcquisition {
                slot_id,
                reuse_len: 0,
            });
        }

        // Evict LRU `IdleCached` slot (never touches `Active` slots).
        let lru = self
            .slots
            .iter()
            .enumerate()
            .filter_map(|(id, st)| match st {
                StickySlotState::IdleCached { last_used, .. } => Some((id, *last_used)),
                _ => None,
            })
            .min_by_key(|&(_, ts)| ts);

        if let Some((slot_id, _)) = lru {
            self.slots[slot_id] = StickySlotState::Active;
            self.total_acquisitions += 1;
            return Some(SlotAcquisition {
                slot_id,
                reuse_len: 0,
            });
        }
        None
    }

    /// Releases `slot_id` into `IdleCached` retaining its exact committed token history.
    pub fn release_cached(&mut self, slot_id: usize, committed_tokens: Vec<u32>) {
        debug_assert!(slot_id < self.slots.len());
        self.tick = self.tick.saturating_add(1);
        if committed_tokens.is_empty() {
            self.slots[slot_id] = StickySlotState::Free;
        } else {
            self.slots[slot_id] = StickySlotState::IdleCached {
                tokens: committed_tokens,
                last_used: self.tick,
            };
        }
    }

    /// Releases `slot_id` as `Free` (e.g. after an error or explicit reset).
    pub fn release_free(&mut self, slot_id: usize) {
        debug_assert!(slot_id < self.slots.len());
        self.slots[slot_id] = StickySlotState::Free;
    }

    /// Issue #352 Track 2: Cancel-safe partial Prefill checkpoint publication.
    /// When a long-context Prefill is cancelled after `completed_chunks` full chunks of size
    /// `chunk_size`, safely truncates `prompt_tokens` to `min(completed_chunks * chunk_size, prompt.len())`
    /// and publishes `IdleCached` so a subsequent retry reuses all completed chunks (`0` wasted work!).
    pub fn release_cancelled_prefix_checkpoint(
        &mut self,
        slot_id: usize,
        prompt_tokens: &[u32],
        completed_chunks: usize,
        chunk_size: usize,
    ) -> usize {
        let committed_len = completed_chunks
            .saturating_mul(chunk_size)
            .min(prompt_tokens.len());
        if committed_len == 0 {
            self.release_free(slot_id);
        } else {
            self.release_cached(slot_id, prompt_tokens[..committed_len].to_vec());
        }
        committed_len
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alternating_two_sessions_never_thrash_on_two_slots() {
        let mut tbl = StickySlotTable::new(2);
        // Turn 1 Session A
        let a1 = tbl.acquire(&[1, 2, 3, 4]).unwrap();
        assert_eq!(a1.reuse_len, 0);
        tbl.release_cached(a1.slot_id, vec![1, 2, 3, 4, 10, 11]);

        // Turn 1 Session B -> takes second free slot (does NOT evict A!)
        let b1 = tbl.acquire(&[9, 8, 7]).unwrap();
        assert_eq!(b1.reuse_len, 0);
        assert_ne!(a1.slot_id, b1.slot_id);
        tbl.release_cached(b1.slot_id, vec![9, 8, 7, 20, 21]);

        // Turn 2 Session A -> 100% in-place hit on A's slot!
        let a2 = tbl.acquire(&[1, 2, 3, 4, 10, 11, 5, 6]).unwrap();
        assert_eq!(a2.slot_id, a1.slot_id);
        assert_eq!(a2.reuse_len, 6);
        tbl.release_cached(a2.slot_id, vec![1, 2, 3, 4, 10, 11, 5, 6, 12]);

        // Turn 2 Session B -> 100% in-place hit on B's slot!
        let b2 = tbl.acquire(&[9, 8, 7, 20, 21, 99]).unwrap();
        assert_eq!(b2.slot_id, b1.slot_id);
        assert_eq!(b2.reuse_len, 5);
        tbl.release_cached(b2.slot_id, vec![9, 8, 7, 20, 21, 99, 22]);

        assert_eq!(tbl.cache_hits, 2);
        assert_eq!(tbl.reused_tokens, 11);
    }

    #[test]
    fn lru_evicts_oldest_idle_slot_and_enforces_strict_prefix_bound() {
        let mut tbl = StickySlotTable::new(2);
        let s0 = tbl.acquire(&[1, 2, 3]).unwrap();
        tbl.release_cached(s0.slot_id, vec![1, 2, 3]);
        let s1 = tbl.acquire(&[4, 5, 6]).unwrap();
        tbl.release_cached(s1.slot_id, vec![4, 5, 6]);

        // Identical prompt (not strict prefix: `cached.len() == prompt.len()`) must NOT reuse
        // because at least 1 token must be evaluated to produce fresh logits (`L_reuse < prompt.len()`).
        let exact_same = tbl.acquire(&[1, 2, 3]).unwrap();
        assert_eq!(exact_same.reuse_len, 0);
        // Evicted LRU slot s0 (`last_used = 1 < 2`)
        assert_eq!(exact_same.slot_id, s0.slot_id);
    }

    #[test]
    fn cancelled_long_prefill_preserves_completed_chunks_for_retry() {
        let mut tbl = StickySlotTable::new(2);
        let prompt: Vec<u32> = (1..=5000).collect();
        let acq1 = tbl.acquire(&prompt).unwrap();
        assert_eq!(acq1.reuse_len, 0);
        let committed = tbl.release_cancelled_prefix_checkpoint(acq1.slot_id, &prompt, 2, 2048);
        assert_eq!(committed, 4096);

        let acq2 = tbl.acquire(&prompt).unwrap();
        assert_eq!(acq2.slot_id, acq1.slot_id);
        assert_eq!(acq2.reuse_len, 4096);

        let committed0 = tbl.release_cancelled_prefix_checkpoint(acq2.slot_id, &prompt, 0, 2048);
        assert_eq!(committed0, 0);
        let acq3 = tbl.acquire(&prompt).unwrap();
        assert_eq!(acq3.reuse_len, 0);
    }
}
