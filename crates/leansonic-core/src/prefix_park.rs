//! Issue `#1527` Phase 2: Unified Generic Host-RAM Prefix Parking Pool (`UnifiedPrefixParkPool<S>`).
//!
//! Consolidates the cross-model Host-RAM session parking invariants into one Lean 4-governed
//! generic pool (`session_park_admit_1425_ir`):
//! - Pop-Before-Park (`#728`): strict prefix lookup pops the longest entry before parking.
//! - Cgroup-clamped default budget (`#683`, `#1444`): delegates to
//!   [`crate::sticky_slot::resolve_prompt_park_budget_bytes`].
//! - Threshold-gated Linux `glibc` `malloc_trim(0)` (`#830`) via [`crate::host_ram`].
//! - `0-ULP` `ExpPack` BF16 KV toggle (`#1425`: `LEANSONIC_EXPPACK_KV`, default `true`).
//! - Disk-over-RAM priority (`#1466`) and strict `0700`/`0600` Unix permissions (`#1503`).
//! - `sm_121` unified-memory (`CU_DEVICE_ATTRIBUTE_INTEGRATED == 1`) auto-routing (`#1503`).
//!
//! Replaces the duplicated `MgSessionParkPool` (`serve_muse_glimmer.rs`) and `NcSessionParkPool`
//! (`serve_nemochonk.rs`) implementations and shares policy SSOT with `PromptParkPool` and
//! `Dory2PrefixCache`.

use std::path::Path;

use crate::generated_low_ir::{
    park_snapshot_pos_invariant_1582_ir, session_park_admit_1425_ir,
    unified_park_is_superseded_1582_ir,
};
use crate::generated_spec::EXPPACK_PARK_MIN_TOKENS_1425_SSOT;
use crate::sticky_slot::PromptParkMode;

/// Any model-specific parked session snapshot storable in [`UnifiedPrefixParkPool`].
pub trait ParkedSnapshot {
    /// Exact resident host-memory footprint in bytes (compressed or raw).
    fn stored_bytes(&self) -> usize;

    /// Logical KV/recurrent cursor position captured in this snapshot (`#1582`).
    fn snap_pos(&self) -> usize;

    /// `true` iff this snapshot was captured at a pure-prefill boundary with zero
    /// post-decode KV/SWA contamination (`#1582`, `TensorFold#12252`).
    fn is_pure_prefill(&self) -> bool;

    /// Issue `#1757` (`Strata#13067`): optional hook to advise `MADV_NOHUGEPAGE` on large
    /// (`>= 1 MiB`) host-memory snapshot backing buffers before long-lived parking.
    #[inline]
    fn apply_nohugepage_hint_1757(&self) {}
}

/// Returns whether reversible `0-ULP` `ExpPack` BF16 KV exponent/mantissa compression is enabled
/// (`LEANSONIC_EXPPACK_KV`, default `true`; `#1425`).
#[inline]
pub fn exppack_kv_enabled() -> bool {
    std::env::var("LEANSONIC_EXPPACK_KV")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true)
}

/// Returns `true` when Host-RAM D2H parking should be bypassed because the device is a
/// unified/integrated-memory GPU (`sm_121` DGX Spark GB10, `CU_DEVICE_ATTRIBUTE_INTEGRATED == 1`)
/// running in `PromptParkMode::Auto` (`#1503`, `basalt#4675`).
#[inline]
pub const fn should_bypass_ram_park_on_integrated(
    mode: PromptParkMode,
    is_integrated_gpu: bool,
) -> bool {
    is_integrated_gpu && matches!(mode, PromptParkMode::Auto)
}

/// Ensures a disk-park directory exists with owner-only `0700` permissions on Unix (`#1503`).
pub fn ensure_private_park_dir_0700(dir: &Path) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("create_dir_all({}): {e}", dir.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let perms = std::fs::Permissions::from_mode(0o700);
        std::fs::set_permissions(dir, perms)
            .map_err(|e| format!("chmod 0700 {}: {e}", dir.display()))?;
    }
    Ok(())
}

/// Enforces owner-only `0600` permissions on a parked snapshot file on Unix (`#1503`).
pub fn enforce_private_park_file_0600(path: &Path) -> Result<(), String> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let perms = std::fs::Permissions::from_mode(0o600);
        std::fs::set_permissions(path, perms)
            .map_err(|e| format!("chmod 0600 {}: {e}", path.display()))?;
    }
    #[cfg(not(unix))]
    let _ = path;
    Ok(())
}

struct ParkedEntry<S: ParkedSnapshot> {
    tokens: Vec<u32>,
    cache_salt_tag: u64,
    snapshot: S,
    last_used: u64,
}

/// Bounded LRU Host-RAM Prefix Parking Pool governed by Lean 4 `session_park_admit_1425_ir`.
///
/// Guarantees:
/// 1. **Capacity conservation**: `used_bytes == sum(e.snapshot.stored_bytes()) <= budget_bytes`
///    at every step.
/// 2. **Fail-closed admission**: entries with `tokens.len() < min_tokens` or
///    `stored_bytes > budget_bytes` or `budget_bytes == 0` are rejected before mutating existing
///    entries.
/// 3. **Pop-Before-Park (`#728`)**: `pop_longest_strict_prefix` pops the longest strict prefix
///    before callers park the outgoing live slot.
/// 4. **Heap reclamation (`#830`)**: calls `host_ram::release_free_heap_if_linux()` whenever
///    evicted/replaced bytes meet `host_ram::should_trim_heap`.
pub struct UnifiedPrefixParkPool<S: ParkedSnapshot> {
    budget_bytes: usize,
    used_bytes: usize,
    min_tokens: usize,
    tick: u64,
    entries: Vec<ParkedEntry<S>>,
    pub parks: u64,
    pub restores: u64,
    pub evictions: u64,
    pub superseded_drops: u64,
    pub heap_trims: u64,
}

impl<S: ParkedSnapshot> Default for UnifiedPrefixParkPool<S> {
    fn default() -> Self {
        Self::new(crate::sticky_slot::resolve_prompt_park_budget_bytes(None))
    }
}

impl<S: ParkedSnapshot> UnifiedPrefixParkPool<S> {
    pub fn new(budget_bytes: usize) -> Self {
        Self::with_min_tokens(budget_bytes, EXPPACK_PARK_MIN_TOKENS_1425_SSOT)
    }

    pub fn with_min_tokens(budget_bytes: usize, min_tokens: usize) -> Self {
        Self {
            budget_bytes,
            used_bytes: 0,
            min_tokens,
            tick: 0,
            entries: Vec::new(),
            parks: 0,
            restores: 0,
            evictions: 0,
            superseded_drops: 0,
            heap_trims: 0,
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

    /// Issue `#1651`: Read-only inspection of the longest strict-prefix parked entry matching
    /// `prompt_ids`. Returns `Some((matched_tokens, stored_bytes))` without popping or altering
    /// `used_bytes`, enabling park-before-mutate planning and combined pop+park budget checks.
    pub fn peek_longest_strict_prefix(&self, prompt_ids: &[u32]) -> Option<(usize, usize)> {
        self.peek_longest_strict_prefix_with_salt(prompt_ids, 0)
    }

    /// Issue `#1651` + `#1616`: Tenant-isolated read-only strict-prefix peek.
    pub fn peek_longest_strict_prefix_with_salt(
        &self,
        prompt_ids: &[u32],
        cache_salt_tag: u64,
    ) -> Option<(usize, usize)> {
        let mut best: Option<(usize, usize)> = None;
        for e in &self.entries {
            let plen = e.tokens.len();
            let prefix_ok = plen >= self.min_tokens
                && plen < prompt_ids.len()
                && prompt_ids.starts_with(&e.tokens)
                && park_snapshot_pos_invariant_1582_ir(
                    plen as u64,
                    e.snapshot.snap_pos() as u64,
                    e.snapshot.is_pure_prefill(),
                );
            if crate::generated_low_ir::cache_salt_prefix_match_1616_ir(
                prefix_ok,
                e.cache_salt_tag,
                cache_salt_tag,
            ) && best.is_none_or(|(bl, _)| plen > bl)
            {
                best = Some((plen, e.snapshot.stored_bytes()));
            }
        }
        best
    }

    /// Pops and returns the longest strict-prefix parked entry matching `prompt_ids`
    /// (`min_tokens <= e.tokens.len() < prompt_ids.len()`, `prompt_ids.starts_with(&e.tokens)`,
    /// and passing Lean 4 `#1582` pure-prefill provenance).
    pub fn pop_longest_strict_prefix(&mut self, prompt_ids: &[u32]) -> Option<(Vec<u32>, S)> {
        self.pop_longest_strict_prefix_with_salt(prompt_ids, 0)
    }

    /// Issue `#1616`: Tenant-isolated strict-prefix pop matching `cache_salt_tag`.
    pub fn pop_longest_strict_prefix_with_salt(
        &mut self,
        prompt_ids: &[u32],
        cache_salt_tag: u64,
    ) -> Option<(Vec<u32>, S)> {
        let mut best: Option<(usize, usize)> = None;
        for (idx, e) in self.entries.iter().enumerate() {
            let plen = e.tokens.len();
            let prefix_ok = plen >= self.min_tokens
                && plen < prompt_ids.len()
                && prompt_ids.starts_with(&e.tokens)
                && park_snapshot_pos_invariant_1582_ir(
                    plen as u64,
                    e.snapshot.snap_pos() as u64,
                    e.snapshot.is_pure_prefill(),
                );
            if crate::generated_low_ir::cache_salt_prefix_match_1616_ir(
                prefix_ok,
                e.cache_salt_tag,
                cache_salt_tag,
            ) && best.is_none_or(|(_, bl)| plen > bl)
            {
                best = Some((idx, plen));
            }
        }
        let (idx, _) = best?;
        let entry = self.entries.swap_remove(idx);
        self.used_bytes = self
            .used_bytes
            .saturating_sub(entry.snapshot.stored_bytes());
        self.restores = self.restores.saturating_add(1);
        Some((entry.tokens, entry.snapshot))
    }

    /// Pops and returns an exact-token parked entry if present and provenance-valid (`#1582`).
    pub fn pop_exact(&mut self, prompt_ids: &[u32]) -> Option<S> {
        self.pop_exact_with_salt(prompt_ids, 0)
    }

    /// Issue `#1616`: Tenant-isolated exact-match pop matching `cache_salt_tag`.
    pub fn pop_exact_with_salt(&mut self, prompt_ids: &[u32], cache_salt_tag: u64) -> Option<S> {
        let idx = self.entries.iter().position(|e| {
            let exact_ok = e.tokens == prompt_ids
                && park_snapshot_pos_invariant_1582_ir(
                    e.tokens.len() as u64,
                    e.snapshot.snap_pos() as u64,
                    e.snapshot.is_pure_prefill(),
                );
            crate::generated_low_ir::cache_salt_prefix_match_1616_ir(
                exact_ok,
                e.cache_salt_tag,
                cache_salt_tag,
            )
        })?;
        let entry = self.entries.swap_remove(idx);
        self.used_bytes = self
            .used_bytes
            .saturating_sub(entry.snapshot.stored_bytes());
        self.restores = self.restores.saturating_add(1);
        Some(entry.snapshot)
    }

    /// Reclaims any parked strict-prefix prior generations of the same conversation
    /// (`unified_park_is_superseded_1582_ir`, `#1582` / `basalt#5072`) BEFORE unrelated
    /// conversations are evicted via LRU. Returns `(dropped_count, freed_bytes)`.
    pub fn drop_superseded(&mut self, incoming_tokens: &[u32]) -> (usize, usize) {
        self.drop_superseded_with_salt(incoming_tokens, 0)
    }

    /// Issue `#1616`: Tenant-scoped superseded reclamation (never drops another tenant's entry).
    pub fn drop_superseded_with_salt(
        &mut self,
        incoming_tokens: &[u32],
        cache_salt_tag: u64,
    ) -> (usize, usize) {
        let new_len = incoming_tokens.len();
        let mut dropped = 0usize;
        let mut freed_bytes = 0usize;
        let mut idx = 0usize;
        while idx < self.entries.len() {
            if !crate::generated_low_ir::cache_salt_tag_matches_1616_ir(
                self.entries[idx].cache_salt_tag,
                cache_salt_tag,
            ) {
                idx += 1;
                continue;
            }
            let old_len = self.entries[idx].tokens.len();
            let lcp_len = self.entries[idx]
                .tokens
                .iter()
                .zip(incoming_tokens.iter())
                .take_while(|(a, b)| a == b)
                .count();
            if unified_park_is_superseded_1582_ir(old_len as u64, new_len as u64, lcp_len as u64) {
                let evicted = self.entries.swap_remove(idx);
                let ev_bytes = evicted.snapshot.stored_bytes();
                self.used_bytes = self.used_bytes.saturating_sub(ev_bytes);
                freed_bytes = freed_bytes.saturating_add(ev_bytes);
                self.superseded_drops = self.superseded_drops.saturating_add(1);
                dropped += 1;
            } else {
                idx += 1;
            }
        }
        (dropped, freed_bytes)
    }

    /// Issue `#1651` (`Strata#12260`): Pre-allocation combined pop+park Host-RAM budget gate and
    /// proactive headroom eviction.
    ///
    /// Checks Lean 4 `park_with_pinned_budget_fits_1651_ir(budget, pinned_restore_bytes, incoming_snap_bytes)`
    /// BEFORE the caller allocates the outgoing GPU snapshot. When it returns `false`, existing
    /// entries are left completely untouched and the caller MUST skip snapshot allocation so peak
    /// live Host RAM (`pool_used + pinned_restore + outgoing_snap`) never spikes past `budget_bytes`.
    /// When it returns `true`, superseded/duplicate/LRU entries are evicted down to
    /// `park_pinned_headroom_1651_ir` so `used_bytes + pinned_restore_bytes + incoming_snap_bytes <= budget_bytes`
    /// holds even DURING snapshot allocation.
    pub fn evict_for_pinned_and_incoming(
        &mut self,
        incoming_tokens: &[u32],
        cache_salt_tag: u64,
        pinned_restore_bytes: usize,
        incoming_snap_bytes: usize,
    ) -> bool {
        if incoming_tokens.len() < self.min_tokens
            || !crate::generated_low_ir::park_with_pinned_budget_fits_1651_ir(
                self.budget_bytes as u64,
                pinned_restore_bytes as u64,
                incoming_snap_bytes as u64,
            )
        {
            return false;
        }
        let max_retained = crate::generated_low_ir::park_pinned_headroom_1651_ir(
            self.budget_bytes as u64,
            pinned_restore_bytes as u64,
            incoming_snap_bytes as u64,
        ) as usize;
        let mut freed = 0usize;
        if let Some(dup_idx) = self.entries.iter().position(|e| {
            crate::generated_low_ir::cache_salt_tag_matches_1616_ir(
                e.cache_salt_tag,
                cache_salt_tag,
            ) && e.tokens == incoming_tokens
        }) {
            let old = self.entries.swap_remove(dup_idx);
            let old_bytes = old.snapshot.stored_bytes();
            self.used_bytes = self.used_bytes.saturating_sub(old_bytes);
            freed = freed.saturating_add(old_bytes);
        }
        let (_, sup_freed) = self.drop_superseded_with_salt(incoming_tokens, cache_salt_tag);
        freed = freed.saturating_add(sup_freed);
        while self.used_bytes > max_retained {
            let Some((lru_idx, _)) = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_used)
            else {
                break;
            };
            let evicted = self.entries.swap_remove(lru_idx);
            let ev_bytes = evicted.snapshot.stored_bytes();
            self.used_bytes = self.used_bytes.saturating_sub(ev_bytes);
            freed = freed.saturating_add(ev_bytes);
            self.evictions = self.evictions.saturating_add(1);
        }
        if crate::host_ram::should_trim_heap(freed) {
            let _ = crate::host_ram::release_free_heap_if_linux();
            self.heap_trims = self.heap_trims.saturating_add(1);
        }
        true
    }

    /// Parks `(tokens, snapshot)` under Lean 4 `park_snapshot_pos_invariant_1582_ir` +
    /// `session_park_admit_1425_ir` admission control, reclaiming exact duplicates and
    /// superseded strict-prefix prior turns (`#1582`, `basalt#5072`) BEFORE evicting
    /// unrelated LRU entries. Triggers threshold-gated Linux `malloc_trim(0)` (`#830`).
    pub fn park(&mut self, tokens: Vec<u32>, snapshot: S) -> bool {
        self.park_with_pinned_budget_with_salt(tokens, 0, snapshot, 0)
    }

    /// Issue `#1616`: Tenant-isolated park recording `cache_salt_tag`.
    pub fn park_with_salt(&mut self, tokens: Vec<u32>, cache_salt_tag: u64, snapshot: S) -> bool {
        self.park_with_pinned_budget_with_salt(tokens, cache_salt_tag, snapshot, 0)
    }

    /// Issue `#1651`: Park while accounting for a currently live `pinned_restore_bytes` buffer
    /// popped for GPU H2D restore so `used_bytes + pinned_restore_bytes <= budget_bytes` strictly.
    pub fn park_with_pinned_budget(
        &mut self,
        tokens: Vec<u32>,
        snapshot: S,
        pinned_restore_bytes: usize,
    ) -> bool {
        self.park_with_pinned_budget_with_salt(tokens, 0, snapshot, pinned_restore_bytes)
    }

    /// Issue `#1651` + `#1616`: Tenant-isolated park with combined pinned-restore RAM budget.
    pub fn park_with_pinned_budget_with_salt(
        &mut self,
        tokens: Vec<u32>,
        cache_salt_tag: u64,
        snapshot: S,
        pinned_restore_bytes: usize,
    ) -> bool {
        let entry_bytes = snapshot.stored_bytes();
        snapshot.apply_nohugepage_hint_1757();
        if !park_snapshot_pos_invariant_1582_ir(
            tokens.len() as u64,
            snapshot.snap_pos() as u64,
            snapshot.is_pure_prefill(),
        ) {
            return false;
        }
        if !session_park_admit_1425_ir(
            self.budget_bytes > 0,
            tokens.len() as u64,
            self.min_tokens as u64,
            entry_bytes as u64,
            self.budget_bytes as u64,
        ) {
            return false;
        }
        if !self.evict_for_pinned_and_incoming(
            &tokens,
            cache_salt_tag,
            pinned_restore_bytes,
            entry_bytes,
        ) {
            return false;
        }
        self.tick = self.tick.wrapping_add(1);
        self.used_bytes = self.used_bytes.saturating_add(entry_bytes);
        self.parks = self.parks.saturating_add(1);
        self.entries.push(ParkedEntry {
            tokens,
            cache_salt_tag,
            snapshot,
            last_used: self.tick,
        });
        true
    }

    /// Clears all parked entries and triggers `#830` heap trim if freed bytes qualify.
    pub fn clear(&mut self) {
        let freed = self.used_bytes;
        self.entries.clear();
        self.used_bytes = 0;
        if crate::host_ram::should_trim_heap(freed) {
            let _ = crate::host_ram::release_free_heap_if_linux();
            self.heap_trims = self.heap_trims.saturating_add(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct DummySnap {
        id: u32,
        bytes: usize,
        pos: usize,
        pure_prefill: bool,
    }

    impl DummySnap {
        fn pure(id: u32, bytes: usize, pos: usize) -> Self {
            Self {
                id,
                bytes,
                pos,
                pure_prefill: true,
            }
        }
    }

    impl ParkedSnapshot for DummySnap {
        fn stored_bytes(&self) -> usize {
            self.bytes
        }

        fn snap_pos(&self) -> usize {
            self.pos
        }

        fn is_pure_prefill(&self) -> bool {
            self.pure_prefill
        }
    }

    #[test]
    fn red_green_1527_unified_park_pool_capacity_lru_and_fail_closed() {
        let mut pool: UnifiedPrefixParkPool<DummySnap> =
            UnifiedPrefixParkPool::with_min_tokens(1000, 4);

        // Fail-closed: too short (< min_tokens) and oversized (> budget) both rejected cleanly.
        assert!(!pool.park(vec![1, 2, 3], DummySnap::pure(0, 100, 3)));
        assert!(!pool.park(vec![1, 2, 3, 4], DummySnap::pure(1, 1001, 4)));
        assert_eq!(pool.used_bytes(), 0);
        assert!(pool.is_empty());

        // Admit unrelated A (400 B) and B (500 B): total 900 <= 1000.
        assert!(pool.park(vec![1, 2, 3, 4], DummySnap::pure(1, 400, 4)));
        assert!(pool.park(vec![10, 20, 30, 40, 50, 60], DummySnap::pure(2, 500, 6)));
        assert_eq!(pool.used_bytes(), 900);

        // Admit C (500 B): evicts LRU A (400 B), retains B (500 B), total = 1000 B.
        assert!(pool.park(vec![99, 98, 97, 96], DummySnap::pure(3, 500, 4)));
        assert_eq!(pool.used_bytes(), 1000);
        assert_eq!(pool.evictions, 1);

        // Strict prefix lookup pops B (len 6 < len 7) and updates used_bytes exactly.
        let (toks, snap) = pool
            .pop_longest_strict_prefix(&[10, 20, 30, 40, 50, 60, 70])
            .expect("must hit B");
        assert_eq!(toks.len(), 6);
        assert_eq!(snap.id, 2);
        assert_eq!(pool.used_bytes(), 500);
        assert_eq!(pool.restores, 1);

        // Exact-length prompt does NOT match strict-prefix pop.
        assert!(pool.pop_longest_strict_prefix(&[99, 98, 97, 96]).is_none());
        let exact = pool.pop_exact(&[99, 98, 97, 96]).expect("exact hit C");
        assert_eq!(exact.id, 3);
        assert_eq!(pool.used_bytes(), 0);
    }

    #[test]
    fn red_green_1582_pure_prefill_provenance_and_superseded_before_lru() {
        use crate::generated_low_ir::{
            mg_pure_prefill_park_safe_1582_ir, park_snapshot_pos_invariant_1582_ir,
            unified_park_is_superseded_1582_ir,
        };

        // 1. Lean LowRustIR boundary checks (TensorFold#12252 & basalt#5072).
        assert!(park_snapshot_pos_invariant_1582_ir(128, 128, true));
        assert!(!park_snapshot_pos_invariant_1582_ir(128, 138, true)); // +10 decoded tokens shifted!
        assert!(!park_snapshot_pos_invariant_1582_ir(128, 128, false)); // non-pure prefill rejected
        assert!(!park_snapshot_pos_invariant_1582_ir(0, 0, true));
        // Unwrapped ring (hw <= 2176, df2_hw <= 2112) allows pure-prefill slice `[0..P)`.
        assert!(mg_pure_prefill_park_safe_1582_ir(
            512, 528, 528, 2176, 528, 2112, true
        ));
        // Wrapped SWA ring after decode (pos > P && hw > 2176) MUST fail closed.
        assert!(!mg_pure_prefill_park_safe_1582_ir(
            2200, 2216, 2216, 2176, 2216, 2112, true
        ));
        // Wrapped DF2 ring after decode (pos > P && df2_hw > 2112) MUST fail closed.
        assert!(!mg_pure_prefill_park_safe_1582_ir(
            2100, 2120, 2120, 2176, 2120, 2112, true
        ));
        // Exact pure-prefill boundary (`pos == P == hw`) passes even at `16K > 2176`.
        assert!(mg_pure_prefill_park_safe_1582_ir(
            16384, 16384, 16384, 2176, 16384, 2112, true
        ));
        assert!(unified_park_is_superseded_1582_ir(4, 6, 4));
        assert!(!unified_park_is_superseded_1582_ir(4, 4, 4)); // equal-len never superseded (#1426)
        assert!(!unified_park_is_superseded_1582_ir(4, 6, 3)); // sibling branch preserved

        // 2. Pool rejects post-decode shifted snapshot (`snap.pos = P + em != P`) without mutating pool.
        let mut pool: UnifiedPrefixParkPool<DummySnap> =
            UnifiedPrefixParkPool::with_min_tokens(1000, 4);
        assert!(pool.park(vec![10, 20, 30, 40], DummySnap::pure(1, 400, 4)));
        assert!(!pool.park(
            vec![50, 60, 70, 80],
            DummySnap {
                id: 99,
                bytes: 400,
                pos: 14, // P=4, em=10 -> shifted!
                pure_prefill: true,
            }
        ));
        assert!(!pool.park(
            vec![50, 60, 70, 80],
            DummySnap {
                id: 98,
                bytes: 400,
                pos: 4,
                pure_prefill: false,
            }
        ));
        assert_eq!(pool.len(), 1);
        assert_eq!(pool.used_bytes(), 400);

        // 3. `basalt#5072`: `A_v1` (400 B) + unrelated `B` (500 B) = 900 B <= 1000 B.
        //    Parking `A_v2` (500 B, strict extension of `A_v1`) MUST drop `A_v1` first via
        //    `drop_superseded`, preserving unrelated `B` with ZERO LRU evictions!
        assert!(pool.park(vec![50, 60, 70, 80], DummySnap::pure(2, 500, 4)));
        assert_eq!(pool.used_bytes(), 900);
        assert!(pool.park(vec![10, 20, 30, 40, 41, 42], DummySnap::pure(3, 500, 6)));
        assert_eq!(pool.superseded_drops, 1);
        assert_eq!(pool.evictions, 0);
        assert_eq!(pool.used_bytes(), 1000);
        // Unrelated `B` is still alive and restorable!
        let b_snap = pool
            .pop_exact(&[50, 60, 70, 80])
            .expect("unrelated B preserved");
        assert_eq!(b_snap.id, 2);
        // Sibling branch of `A_v2` is NOT dropped when another sibling parks.
        assert!(pool.park(vec![10, 20, 30, 99], DummySnap::pure(4, 300, 4)));
        assert_eq!(pool.superseded_drops, 1);
        assert_eq!(pool.len(), 2);
    }

    #[test]
    fn red_green_1527_integrated_gpu_bypass_and_0700_permissions() {
        assert!(should_bypass_ram_park_on_integrated(
            PromptParkMode::Auto,
            true
        ));
        assert!(!should_bypass_ram_park_on_integrated(
            PromptParkMode::Auto,
            false
        ));
        assert!(!should_bypass_ram_park_on_integrated(
            PromptParkMode::Image,
            true
        ));

        let dir = std::env::temp_dir().join(format!("leansonic_park_1527_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        ensure_private_park_dir_0700(&dir).unwrap();
        let file = dir.join("snap.bin");
        std::fs::write(&file, b"ok").unwrap();
        enforce_private_park_file_0600(&file).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                std::fs::metadata(&dir).unwrap().permissions().mode() & 0o777,
                0o700
            );
            assert_eq!(
                std::fs::metadata(&file).unwrap().permissions().mode() & 0o777,
                0o600
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn red_green_1651_opening_divergence_and_combined_pop_park_budget() {
        use crate::generated_low_ir::{
            park_on_opening_divergence_1651_ir, park_with_pinned_budget_fits_1651_ir,
        };
        use crate::generated_spec::PARK_OPENING_DIVERGENCE_CAP_1651_SSOT;

        // 1. Bug A (`Strata#12277`): Long live conversation A (33,574 tokens sharing a 3,175-token
        //    system prompt opening) vs short side request B (3,175 + 128 tokens).
        //    Must trigger parking of A, while normal continuation (reused == live) & minor edit do not.
        assert!(park_on_opening_divergence_1651_ir(
            33_574,
            3_175,
            256,
            PARK_OPENING_DIVERGENCE_CAP_1651_SSOT as u64,
        ));
        assert!(!park_on_opening_divergence_1651_ir(
            33_574,
            33_574,
            256,
            PARK_OPENING_DIVERGENCE_CAP_1651_SSOT as u64,
        ));
        assert!(!park_on_opening_divergence_1651_ir(
            10_000,
            8_000,
            256,
            PARK_OPENING_DIVERGENCE_CAP_1651_SSOT as u64,
        ));

        // 2. Bug B (`Strata#12260`): Tight budget where max(size(A), size(B)) <= budget < size(A) + size(B).
        //    Budget = 1,000 B; parked B = 600 B; outgoing live A = 600 B.
        let mut pool: UnifiedPrefixParkPool<DummySnap> =
            UnifiedPrefixParkPool::with_min_tokens(1_000, 4);
        let sess_b: Vec<u32> = (1..=8).collect();
        let sess_a: Vec<u32> = (101..=120).collect();
        assert!(pool.park(sess_b.clone(), DummySnap::pure(1, 600, sess_b.len())));
        assert_eq!(pool.used_bytes(), 600);

        // Read-only peek does not mutate pool or used_bytes.
        let mut prompt_b_next = sess_b.clone();
        prompt_b_next.push(999);
        assert_eq!(
            pool.peek_longest_strict_prefix(&prompt_b_next),
            Some((8, 600))
        );
        assert_eq!(pool.used_bytes(), 600);

        // Pop B (600 B live pinned restore buffer). Combined 600 + 600 = 1,200 > 1,000 -> MUST
        // reject BEFORE allocating A's snapshot and keep peak live Host RAM <= 1,000 B!
        let (_pop_toks, pop_snap) = pool
            .pop_longest_strict_prefix(&prompt_b_next)
            .expect("pop B");
        let pinned_bytes = pop_snap.stored_bytes();
        assert_eq!(pinned_bytes, 600);
        assert!(!park_with_pinned_budget_fits_1651_ir(1_000, 600, 600));
        assert!(!pool.evict_for_pinned_and_incoming(&sess_a, 0, pinned_bytes, 600));
        assert!(
            pool.used_bytes() + pinned_bytes <= pool.budget_bytes(),
            "peak live Host RAM must stay <= budget_bytes"
        );
        // Even if caller somehow had a 600 B snapshot, park_with_pinned_budget rejects it fail-closed.
        assert!(!pool.park_with_pinned_budget(
            sess_a.clone(),
            DummySnap::pure(2, 600, sess_a.len()),
            pinned_bytes,
        ));
        assert_eq!(pool.used_bytes(), 0);
        let _ = pop_snap;

        // 3. When budget CAN hold pinned (400 B) + incoming (400 B) <= 1,000 B, proactive eviction
        //    frees older LRU C (500 B) BEFORE allocation so pool + pinned + incoming <= 1,000 B!
        let sess_c: Vec<u32> = (201..=210).collect();
        assert!(pool.park(sess_c.clone(), DummySnap::pure(3, 500, sess_c.len())));
        assert!(pool.park(sess_b.clone(), DummySnap::pure(4, 400, sess_b.len())));
        assert_eq!(pool.used_bytes(), 900);
        let (_, pop_b2) = pool
            .pop_longest_strict_prefix(&prompt_b_next)
            .expect("pop B2");
        let pinned2 = pop_b2.stored_bytes();
        assert_eq!(pinned2, 400);
        assert_eq!(pool.used_bytes(), 500); // C still in pool (500 B)
                                            // Before allocating A (400 B), pool(500) + pinned(400) + A(400) = 1300 > 1000 -> must evict C first!
        assert!(pool.evict_for_pinned_and_incoming(&sess_a, 0, pinned2, 400));
        assert_eq!(
            pool.used_bytes(),
            0,
            "C must be evicted before allocating A"
        );
        assert!(pool.used_bytes() + pinned2 + 400 <= pool.budget_bytes());
        assert!(pool.park_with_pinned_budget(
            sess_a.clone(),
            DummySnap::pure(5, 400, sess_a.len()),
            pinned2,
        ));
        assert_eq!(pool.used_bytes() + pinned2, 800);
        assert!(pool.used_bytes() + pinned2 <= pool.budget_bytes());
        let _ = pop_b2;
        // Returning to A later restores A cleanly!
        let mut prompt_a_next = sess_a.clone();
        prompt_a_next.push(777);
        assert_eq!(
            pool.peek_longest_strict_prefix(&prompt_a_next),
            Some((20, 400))
        );
    }
}
