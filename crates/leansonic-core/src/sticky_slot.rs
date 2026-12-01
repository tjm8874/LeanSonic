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

    #[test]
    fn prompt_park_compaction_warmup_16k_restore_0ulp() {
        // Simulate single-slot 16 GB GPU (`StickySlotTable::new(1)`) + 2 GiB Host-RAM Park Pool:
        //   1. Session A (16K tokens) finishes turn 1 on slot 0.
        //   2. Compaction warm-up B (`max_tokens=1`, 512 tokens) arrives and evicts slot 0.
        //      - Session A (`16384` tokens, ~512 MiB KV+recurrent) is parked to Host RAM (cost model: H2D ~21 ms << Prefill ~3,200 ms).
        //      - Warm-up B (`512` tokens) is bypassed by cost model (`< 2048` tokens -> never parked).
        //   3. Session A (turn 2, `16384 + 64` tokens) arrives -> restores exact `0-ULP` KV+recurrent
        //      bytes from Host RAM and prefills only the 64-token tail!
        let mut pool = PromptParkPool::new(2 * (1024 * 1024 * 1024));
        let prompt_a: Vec<u32> = (1..=16_384).collect();
        let prompt_b_warmup: Vec<u32> = (90_000..90_512).collect();
        let mut prompt_a_turn2 = prompt_a.clone();
        prompt_a_turn2.extend(50_000..50_064);

        // Cost model check: 16K parks (`true`), 512-token warmup bypasses (`false`)
        assert!(should_park_or_restore(
            prompt_a.len(),
            512 * 1024 * 1024,
            24.0,
            5000.0
        ));
        assert!(!should_park_or_restore(
            prompt_b_warmup.len(),
            16 * 1024 * 1024,
            24.0,
            5000.0
        ));

        // Park Inkling-2-Mini & Qwen3.8 indivisible KV + recurrent snapshots
        for (model_sha, quant) in [
            ("inkling2-flist-v2-4.0", "flist_v2_4bpw"),
            ("qwen38-flist-3.5", "flist_v1_3.5bpw"),
        ] {
            let kv_ref: Vec<u8> = (0..65_536).map(|i| ((i * 17 + 3) & 0xFF) as u8).collect();
            let rec_ref: Vec<u8> = (0..16_384).map(|i| ((i * 29 + 11) & 0xFF) as u8).collect();
            let snap = ParkedPromptSnapshot {
                kv_bytes: kv_ref.clone(),
                recurrent_bytes: rec_ref.clone(),
            };
            let key = PromptParkKey::from_tokens(model_sha, quant, &prompt_a);
            assert!(pool.park(key, prompt_a.clone(), snap));

            // Turn 2 restores exact 0-ULP bytes + metadata
            let restored = pool
                .restore_longest_prefix(model_sha, quant, &prompt_a_turn2)
                .expect("16K session must restore after warmup interruption");
            assert_eq!(restored.key.token_len, prompt_a.len());
            assert_eq!(restored.key.prefix_token_hash, prefix_token_hash(&prompt_a));
            assert_eq!(restored.snapshot.kv_bytes, kv_ref);
            assert_eq!(restored.snapshot.recurrent_bytes, rec_ref);
        }
        assert!(pool.used_bytes() <= pool.budget_bytes());
    }

    #[test]
    fn prompt_park_lru_eviction_a_b_c_a_zero_leaks() {
        // Budget fits exactly 2 snapshots (2 × 4096 = 8192 B):
        // Park A -> Park B -> Park C (evicts LRU A) -> A misses, B & C hit, used_bytes exact!
        let mut pool = PromptParkPool::new(8192);
        let mk = |tag: u32| -> (Vec<u32>, ParkedPromptSnapshot) {
            let toks: Vec<u32> = (0..2048).map(|i| tag * 10_000 + i).collect();
            let snap = ParkedPromptSnapshot {
                kv_bytes: vec![tag as u8; 3072],
                recurrent_bytes: vec![(tag + 1) as u8; 1024],
            };
            (toks, snap)
        };
        let (ta, sa) = mk(1);
        let (tb, sb) = mk(2);
        let (tc, sc) = mk(3);

        assert!(pool.park(PromptParkKey::from_tokens("m", "q", &ta), ta.clone(), sa));
        assert_eq!(pool.used_bytes(), 4096);
        assert!(pool.park(PromptParkKey::from_tokens("m", "q", &tb), tb.clone(), sb));
        assert_eq!(pool.used_bytes(), 8192);
        // Touch B so A remains LRU
        let mut tb_ext = tb.clone();
        tb_ext.push(999);
        assert!(pool.restore_longest_prefix("m", "q", &tb_ext).is_some());

        // Park C -> must evict LRU A, preserving `used_bytes <= 8192` with 0 leaks
        assert!(pool.park(PromptParkKey::from_tokens("m", "q", &tc), tc.clone(), sc));
        assert_eq!(pool.used_bytes(), 8192);
        assert_eq!(pool.evictions, 1);

        let mut ta_ext = ta.clone();
        ta_ext.push(999);
        assert!(pool.restore_longest_prefix("m", "q", &ta_ext).is_none());
        let mut tc_ext = tc.clone();
        tc_ext.push(999);
        assert!(pool.restore_longest_prefix("m", "q", &tc_ext).is_some());

        pool.clear();
        assert_eq!(pool.used_bytes(), 0);
        assert_eq!(pool.len(), 0);
    }
}

// ============================================================================
// Issue #398: Bounded Host-RAM Prompt/Recurrent State Parking (`0-ULP`)
// ============================================================================

/// Default safe Host-RAM parking budget (`4 GiB`) when `--prompt-park-gib` /
/// `LEANSONIC_PROMPT_PARK_GIB` is not explicitly specified.
pub const DEFAULT_PROMPT_PARK_GIB: usize = 4;

/// Minimum context length (`2048` tokens) before PCIe D2H/H2D parking is considered;
/// short prompts (including `max_tokens=1` compaction warmups) are automatically bypassed.
pub const PROMPT_PARK_MIN_TOKENS: usize = 2048;

/// Deterministic 64-bit FNV-1a prefix hash over token IDs (paired with exact token comparison
/// on lookup so hash collisions can never cause false prefix restores).
#[inline]
pub fn prefix_token_hash(tokens: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &t in tokens {
        h ^= t as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// PCIe transfer vs re-prefill cost bypass gate (Issue #398).
///
/// Returns `true` iff `token_len >= PROMPT_PARK_MIN_TOKENS` (`2048`) AND estimated H2D restore
/// time (`snapshot_bytes / (pcie_gbps * 1e9)`) is strictly less than estimated cold re-prefill
/// time (`token_len / prefill_tps`).
#[inline]
pub fn should_park_or_restore(
    token_len: usize,
    snapshot_bytes: usize,
    pcie_gbps: f64,
    prefill_tps: f64,
) -> bool {
    if token_len < PROMPT_PARK_MIN_TOKENS || snapshot_bytes == 0 {
        return false;
    }
    if pcie_gbps <= 0.0 || prefill_tps <= 0.0 {
        return false;
    }
    let t_h2d_s = (snapshot_bytes as f64) / (pcie_gbps * 1e9);
    let t_prefill_s = (token_len as f64) / prefill_tps;
    t_h2d_s < t_prefill_s
}

/// Resolves the Host-RAM parking budget in bytes from CLI override (`--prompt-park-gib`) or
/// `LEANSONIC_PROMPT_PARK_GIB` env var (falling back to `DEFAULT_PROMPT_PARK_GIB = 4 GiB`).
pub fn resolve_prompt_park_budget_bytes(cli_gib: Option<usize>) -> usize {
    let gib = cli_gib.unwrap_or_else(|| {
        std::env::var("LEANSONIC_PROMPT_PARK_GIB")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_PROMPT_PARK_GIB)
    });
    gib.saturating_mul(1024 * 1024 * 1024)
}

/// Composite key identifying an indivisible parked prompt + recurrent state snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromptParkKey {
    pub model_sha: String,
    pub quant_mode: String,
    pub prefix_token_hash: u64,
    pub token_len: usize,
}

impl PromptParkKey {
    pub fn from_tokens(model_sha: &str, quant_mode: &str, tokens: &[u32]) -> Self {
        Self {
            model_sha: model_sha.to_string(),
            quant_mode: quant_mode.to_string(),
            prefix_token_hash: prefix_token_hash(tokens),
            token_len: tokens.len(),
        }
    }
}

/// Indivisible Host-RAM snapshot of VRAM KV cache + recurrent (`SWA`/`DFlash2` or `GDN`/`Conv`/`PLE`) state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParkedPromptSnapshot {
    pub kv_bytes: Vec<u8>,
    pub recurrent_bytes: Vec<u8>,
}

impl ParkedPromptSnapshot {
    #[inline]
    pub fn byte_len(&self) -> usize {
        self.kv_bytes
            .len()
            .saturating_add(self.recurrent_bytes.len())
    }
}

/// One LRU-tracked entry in `PromptParkPool`.
#[derive(Debug, Clone)]
pub struct ParkedPromptEntry {
    pub key: PromptParkKey,
    pub tokens: Vec<u32>,
    pub snapshot: ParkedPromptSnapshot,
    pub last_used: u64,
}

/// Bounded LRU Host-RAM Prompt/Recurrent State Parking Pool (Issue #398).
///
/// Backed by Lean 4 theorems in `spec/LeanSonic/Proofs/HadamardKvStickySlot.lean`:
/// - `host_park_pool_capacity_conservation`: `∑ bytes(e) ≤ H_budget` at every step
/// - `host_park_lru_eviction_recovers_capacity`: exact capacity recovery, zero leaks
/// - `host_park_restore_metadata_invariant`: `Park -> Restore` preserves `(token_len, prefix_hash)` & `0-ULP`
#[derive(Debug, Clone)]
pub struct PromptParkPool {
    budget_bytes: usize,
    used_bytes: usize,
    tick: u64,
    entries: Vec<ParkedPromptEntry>,
    pub parks: u64,
    pub restores: u64,
    pub evictions: u64,
}

impl PromptParkPool {
    pub fn new(budget_bytes: usize) -> Self {
        Self {
            budget_bytes,
            used_bytes: 0,
            tick: 0,
            entries: Vec::new(),
            parks: 0,
            restores: 0,
            evictions: 0,
        }
    }

    #[inline]
    pub fn budget_bytes(&self) -> usize {
        self.budget_bytes
    }

    #[inline]
    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.used_bytes = 0;
    }

    /// Parks `(key, tokens, snapshot)` into the bounded LRU pool, evicting oldest entries first
    /// to preserve `used_bytes <= budget_bytes`. Returns `false` if `snapshot.byte_len() > budget_bytes`.
    pub fn park(
        &mut self,
        key: PromptParkKey,
        tokens: Vec<u32>,
        snapshot: ParkedPromptSnapshot,
    ) -> bool {
        let entry_bytes = snapshot.byte_len();
        if entry_bytes == 0 || entry_bytes > self.budget_bytes {
            return false;
        }
        // Replace existing entry with identical key if present
        if let Some(pos) = self
            .entries
            .iter()
            .position(|e| e.key == key && e.tokens == tokens)
        {
            let old_bytes = self.entries.swap_remove(pos).snapshot.byte_len();
            self.used_bytes = self.used_bytes.saturating_sub(old_bytes);
        }
        while self.used_bytes.saturating_add(entry_bytes) > self.budget_bytes {
            let Some((lru_idx, _)) = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_used)
            else {
                break;
            };
            let evicted = self.entries.swap_remove(lru_idx);
            self.used_bytes = self.used_bytes.saturating_sub(evicted.snapshot.byte_len());
            self.evictions += 1;
        }
        self.tick = self.tick.saturating_add(1);
        self.used_bytes = self.used_bytes.saturating_add(entry_bytes);
        self.entries.push(ParkedPromptEntry {
            key,
            tokens,
            snapshot,
            last_used: self.tick,
        });
        self.parks += 1;
        true
    }

    /// Looks up the longest strict-prefix (`entry.tokens.len() < prompt.len()`) parked snapshot
    /// matching `(model_sha, quant_mode)` and returns a `0-ULP` clone while refreshing LRU recency.
    pub fn restore_longest_prefix(
        &mut self,
        model_sha: &str,
        quant_mode: &str,
        prompt: &[u32],
    ) -> Option<ParkedPromptEntry> {
        let mut best: Option<(usize, usize)> = None;
        for (idx, e) in self.entries.iter().enumerate() {
            let n = e.tokens.len();
            if e.key.model_sha == model_sha
                && e.key.quant_mode == quant_mode
                && n > 0
                && n < prompt.len()
                && prompt[..n] == e.tokens[..]
                && best.is_none_or(|(_, best_n)| n > best_n)
            {
                best = Some((idx, n));
            }
        }
        let (idx, _) = best?;
        self.tick = self.tick.saturating_add(1);
        self.entries[idx].last_used = self.tick;
        self.restores += 1;
        Some(self.entries[idx].clone())
    }
}
