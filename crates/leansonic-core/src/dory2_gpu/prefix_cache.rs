//! Tiered `(num_loops, kv_mode)`-Salted Prefix Snapshot Cache, Live GPU KV Reuse (`#1453`),
//! and Exact Masked Grammar Argmax (`#1454`) for `Dory2.0-4B` (`v3.10.2`–`v3.10.4`).
//!
//! Two formally-governed tiers (`dory2_prefix_tier_select_1447v2_ir`):
//! 1. **Tier 2 (`FullState`)**: Exact zero-clone CPU snapshot of active GDP (`56`/`73`),
//!    Conv1d, and BF16 KV cache rows keyed by `(tokens, num_loops, kv_mode)`, optionally
//!    carrying exact `first_logits` (`512 KiB`) for `#1454` grammar exact-hit safety.
//!    When live GPU KV `[0, P)` is proven untouched on the same engine/generation/config
//!    (`dory2_live_kv_reuse_eligible_1453_ir`), restores skip all 38 KV H2D transfers!
//! 2. **Tier 1 (`Input14Boundary`)**: Loop-count-agnostic lightweight checkpoint storing ONLY
//!    the `6` Input-14 GDP slots + `6` Conv slots + `2` Attn KV slots plus exact `h_in`.

use core::ffi::c_void;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::cuda_ffi::{check_cu, CUdeviceptr, CapturedGraphExec};
use crate::generated_low_ir::{
    dory2_grammar_exact_hit_has_logits_1454_ir, dory2_live_kv_lineage_evict_1465_ir,
    dory2_live_kv_reuse_eligible_1453_ir, dory2_live_kv_shrink_len_1453_ir,
    dory2_prefix_cache_lru_evict_1465_ir, dory2_prefix_salt_match_1447_ir,
    dory2_prefix_tier_select_1447v2_ir,
};
use crate::generated_spec::{
    DORY2_ALLOW_MASK_BYTES_1454_SSOT, DORY2_ALLOW_MASK_WORDS_1454_SSOT,
    DORY2_ARGMAX_STAGE1_BLOCKS_1454_SSOT, DORY2_ATTN_HEAD_DIM_1423_SSOT,
    DORY2_ATTN_KV_HEADS_1423_SSOT, DORY2_CONV_CHANNELS_1423_SSOT,
    DORY2_FIRST_LOGITS_BYTES_1454_SSOT, DORY2_GDP_K_HEAD_DIM_1423_SSOT,
    DORY2_GDP_V_HEADS_1423_SSOT, DORY2_GDP_V_HEAD_DIM_1423_SSOT, DORY2_HIDDEN_1423_SSOT,
    DORY2_ID_COUNTER_INIT_1465_SSOT, DORY2_INPUT14_ATTN_SLOTS_1447V2_SSOT,
    DORY2_INPUT14_GDP_SLOTS_1447V2_SSOT, DORY2_MASK_ROW1_BYTE_OFFSET_1454_SSOT,
    DORY2_PREFIX_TIER_FULL_1447V2_SSOT, DORY2_PREFIX_TIER_INPUT14_1447V2_SSOT,
    DORY2_VOCAB_1423_SSOT,
};
use crate::grammar::AllowBitset;

use super::{Dory2GpuEngine, Dory2KvMode, DORY2_TOK_IM_END};

static NEXT_DORY2_ENGINE_ID: AtomicU64 = AtomicU64::new(DORY2_ID_COUNTER_INIT_1465_SSOT);
static NEXT_DORY2_SNAPSHOT_ID: AtomicU64 = AtomicU64::new(DORY2_ID_COUNTER_INIT_1465_SSOT);

const DORY2_KV_ROW_BYTES: usize = DORY2_ATTN_KV_HEADS_1423_SSOT * DORY2_ATTN_HEAD_DIM_1423_SSOT * 2;
const DORY2_GDP_SLOT_BYTES: usize = DORY2_GDP_V_HEADS_1423_SSOT
    * DORY2_GDP_K_HEAD_DIM_1423_SSOT
    * DORY2_GDP_V_HEAD_DIM_1423_SSOT
    * 4;
const DORY2_CONV_SLOT_BYTES: usize = 3 * DORY2_CONV_CHANNELS_1423_SSOT * 4;
const DORY2_HIN_ROW_BYTES: usize = DORY2_HIDDEN_1423_SSOT * 4;

/// Telemetry counters for `#1453` live GPU KV reuse vs full H2D restores.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Dory2LiveKvStats {
    pub kv_reuse_hits: u64,
    pub kv_full_h2d_restores: u64,
    pub kv_h2d_bytes_saved: u64,
    pub kv_h2d_bytes_copied: u64,
}

/// Live GPU KV provenance tracker (`#1453`).
///
/// Tracks which `(snapshot_id, prefix_len, attn_slot_mask)` ancestors are provably untouched
/// in GPU `k_cache`/`v_cache` for the engine's current `(engine_id, buffer_gen, num_loops,
/// kv_mode, draft_loops)`. Any write at `write_start` shrinks/prunes every entry with
/// `len > write_start` BEFORE the write occurs; any reset/config-change/error bumps
/// `buffer_gen` and clears all lineage entries fail-closed.
pub(super) struct Dory2LiveKvTracker {
    engine_id: u64,
    buffer_gen: u64,
    num_loops: usize,
    kv_mode: Dory2KvMode,
    draft_loops: usize,
    valid_kv_len: usize,
    covered_attn_mask: u32,
    lineage: Vec<(u64, usize, u32)>, // (snapshot_id, len, attn_mask)
    reuse_enabled: bool,
    stats: Dory2LiveKvStats,
}

impl Dory2LiveKvTracker {
    pub(super) fn new() -> Self {
        Self {
            engine_id: NEXT_DORY2_ENGINE_ID.fetch_add(1, Ordering::Relaxed),
            buffer_gen: 1,
            num_loops: 0,
            kv_mode: Dory2KvMode::PerLoop,
            draft_loops: 0,
            valid_kv_len: 0,
            covered_attn_mask: 0,
            lineage: Vec::new(),
            reuse_enabled: true,
            stats: Dory2LiveKvStats::default(),
        }
    }

    pub(super) fn invalidate(&mut self) {
        self.buffer_gen = self.buffer_gen.wrapping_add(1).max(1);
        self.valid_kv_len = 0;
        self.covered_attn_mask = 0;
        self.lineage.clear();
    }

    pub(super) fn on_kv_write_at(&mut self, write_start: usize) {
        self.valid_kv_len =
            dory2_live_kv_shrink_len_1453_ir(self.valid_kv_len as u64, write_start as u64) as usize;
        if self.valid_kv_len == 0 {
            self.covered_attn_mask = 0;
            self.lineage.clear();
        } else {
            self.lineage.retain(|&(_, len, _)| len <= self.valid_kv_len);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_snapshot_live(
        &mut self,
        snap_id: u64,
        len: usize,
        attn_mask: u32,
        num_loops: usize,
        kv_mode: Dory2KvMode,
        draft_loops: usize,
        full_replace: bool,
    ) {
        if full_replace
            || self.num_loops != num_loops
            || self.kv_mode != kv_mode
            || self.draft_loops != draft_loops
        {
            self.invalidate();
            self.num_loops = num_loops;
            self.kv_mode = kv_mode;
            self.draft_loops = draft_loops;
        }
        self.valid_kv_len = self.valid_kv_len.max(len);
        self.covered_attn_mask |= attn_mask;
        if let Some(slot) = self.lineage.iter_mut().find(|(id, _, _)| *id == snap_id) {
            slot.1 = len;
            slot.2 |= attn_mask;
        } else {
            if dory2_live_kv_lineage_evict_1465_ir(self.lineage.len() as u64) {
                self.lineage.remove(0);
            }
            self.lineage.push((snap_id, len, attn_mask));
        }
    }

    pub(super) fn can_reuse_for(
        &self,
        snap: &Dory2PrefixSnapshot,
        cur_num_loops: usize,
        cur_kv_mode: Dory2KvMode,
        cur_draft_loops: usize,
    ) -> bool {
        if !self.reuse_enabled {
            return false;
        }
        let lineage_hit = self
            .lineage
            .iter()
            .find(|&&(id, len, mask)| {
                id == snap.snapshot_id
                    && len == snap.tokens.len()
                    && (mask & snap.attn_mask) == snap.attn_mask
            })
            .copied();
        let Some((_, _, entry_mask)) = lineage_hit else {
            return false;
        };
        let same_engine = snap.origin_engine_id == self.engine_id || lineage_hit.is_some();
        let same_gen = self.buffer_gen != 0;
        let same_loops = self.num_loops == cur_num_loops && snap.num_loops == cur_num_loops;
        let same_kv_mode = self.kv_mode == cur_kv_mode && snap.kv_mode == cur_kv_mode;
        let same_draft_loops = self.draft_loops == cur_draft_loops;
        let slots_covered = (entry_mask & snap.attn_mask) == snap.attn_mask
            && (self.covered_attn_mask & snap.attn_mask) == snap.attn_mask;
        dory2_live_kv_reuse_eligible_1453_ir(
            same_engine,
            same_gen,
            same_loops,
            same_kv_mode,
            same_draft_loops,
            slots_covered,
            self.valid_kv_len as u64,
            snap.tokens.len() as u64,
        )
    }
}

#[inline]
fn attn_slots_bitmask(attn_ids: &[usize]) -> u32 {
    let mut m = 0u32;
    for &s in attn_ids {
        if s < 32 {
            m |= 1u32 << s;
        }
    }
    m
}

/// Active GDP and Attention slot indices for a given `(num_loops, kv_mode, has_draft)`.
pub(crate) fn active_slots_for_config(
    num_loops: usize,
    kv_mode: Dory2KvMode,
    include_draft: bool,
) -> (Vec<usize>, Vec<usize>) {
    let mut gdp = Vec::with_capacity(73);
    let target_gdp_end = 6 + num_loops * 11 + 6;
    for s in 0..target_gdp_end {
        gdp.push(s);
    }
    if include_draft {
        for s in 56..73 {
            gdp.push(s);
        }
    }
    let mut attn = Vec::with_capacity(19);
    let target_attn_end = if kv_mode == Dory2KvMode::LastLoop {
        2 + 3 + 1
    } else {
        2 + num_loops * 3 + 1
    };
    for s in 0..target_attn_end {
        attn.push(s);
    }
    if include_draft {
        for s in 15..19 {
            attn.push(s);
        }
    }
    (gdp, attn)
}

/// Exact estimated host byte footprint for `(FullState, Input14Boundary)`.
pub fn estimate_prefix_tier_bytes(
    prompt_len: usize,
    num_loops: usize,
    kv_mode: Dory2KvMode,
    include_draft: bool,
) -> (usize, usize) {
    estimate_prefix_tier_bytes_with_logits(prompt_len, num_loops, kv_mode, include_draft, false)
}

/// Exact estimated host byte footprint including optional `#1454` `512 KiB` `first_logits`.
pub fn estimate_prefix_tier_bytes_with_logits(
    prompt_len: usize,
    num_loops: usize,
    kv_mode: Dory2KvMode,
    include_draft: bool,
    include_first_logits: bool,
) -> (usize, usize) {
    let (gdp, attn) = active_slots_for_config(num_loops, kv_mode, include_draft);
    let kv_bytes = prompt_len * DORY2_KV_ROW_BYTES;
    let logits_extra = if include_first_logits {
        DORY2_FIRST_LOGITS_BYTES_1454_SSOT
    } else {
        0
    };
    let full = gdp.len() * (DORY2_GDP_SLOT_BYTES + DORY2_CONV_SLOT_BYTES)
        + attn.len() * 2 * kv_bytes
        + logits_extra;
    let input14 = DORY2_INPUT14_GDP_SLOTS_1447V2_SSOT
        * (DORY2_GDP_SLOT_BYTES + DORY2_CONV_SLOT_BYTES)
        + DORY2_INPUT14_ATTN_SLOTS_1447V2_SSOT * 2 * kv_bytes
        + prompt_len * DORY2_HIN_ROW_BYTES;
    (full, input14)
}

/// Exact CPU-side snapshot of a Dory2 prompt prefix state (target + optional draft bank).
pub struct Dory2PrefixSnapshot {
    pub snapshot_id: u64,
    pub origin_engine_id: u64,
    pub attn_mask: u32,
    pub tokens: Vec<u32>,
    pub num_loops: usize,
    pub kv_mode: Dory2KvMode,
    pub has_draft: bool,
    pub first_tok: u32,
    /// Optional exact prompt-end FP32 logits (`512 KiB`) for `#1454` grammar exact-hit safety.
    pub first_logits: Option<Vec<f32>>,
    gdp_slots: Vec<(usize, Vec<u8>)>,
    conv_slots: Vec<(usize, Vec<u8>)>,
    k_slots: Vec<(usize, Vec<u8>)>,
    v_slots: Vec<(usize, Vec<u8>)>,
}

impl Dory2PrefixSnapshot {
    pub fn byte_len(&self) -> usize {
        self.gdp_slots.iter().map(|(_, v)| v.len()).sum::<usize>()
            + self.conv_slots.iter().map(|(_, v)| v.len()).sum::<usize>()
            + self.k_slots.iter().map(|(_, v)| v.len()).sum::<usize>()
            + self.v_slots.iter().map(|(_, v)| v.len()).sum::<usize>()
            + self.first_logits.as_ref().map_or(0, |v| v.len() * 4)
    }

    pub fn kv_byte_len(&self) -> usize {
        self.k_slots.iter().map(|(_, v)| v.len()).sum::<usize>()
            + self.v_slots.iter().map(|(_, v)| v.len()).sum::<usize>()
    }
}

/// Loop-count-agnostic lightweight `Input-14` boundary checkpoint (`6` GDP + `2` Attn + `h_in`).
/// Reusable across any `K ∈ {1, 2, 3, 4}` and `per_loop` / `last_loop` KV mode at `100% 0-ULP`!
pub struct Dory2Input14Checkpoint {
    pub tokens: Vec<u32>,
    gdp_slots: Vec<(usize, Vec<u8>)>,  // slots 0..6
    conv_slots: Vec<(usize, Vec<u8>)>, // slots 0..6
    k_slots: Vec<(usize, Vec<u8>)>,    // slots 0..2
    v_slots: Vec<(usize, Vec<u8>)>,    // slots 0..2
    h_in_bytes: Vec<u8>,               // [tokens.len(), 3072] f32 exact
}

impl Dory2Input14Checkpoint {
    pub fn byte_len(&self) -> usize {
        self.gdp_slots.iter().map(|(_, v)| v.len()).sum::<usize>()
            + self.conv_slots.iter().map(|(_, v)| v.len()).sum::<usize>()
            + self.k_slots.iter().map(|(_, v)| v.len()).sum::<usize>()
            + self.v_slots.iter().map(|(_, v)| v.len()).sum::<usize>()
            + self.h_in_bytes.len()
    }
}

/// Bounded LRU tiered cache of `FullState` (`(K, kv_mode)`-salted) + `Input-14` checkpoints.
pub struct Dory2PrefixCache {
    cap: usize,
    host_budget_bytes: usize,
    entries: VecDeque<Dory2PrefixSnapshot>,
    input14_entries: VecDeque<Dory2Input14Checkpoint>,
}

impl Dory2PrefixCache {
    pub fn new(cap: usize) -> Self {
        Self::with_budget(cap, 2 * 1024 * 1024 * 1024) // 2 GiB default host snapshot budget
    }

    pub fn with_budget(cap: usize, host_budget_bytes: usize) -> Self {
        Self {
            cap: cap.max(1),
            host_budget_bytes,
            entries: VecDeque::with_capacity(cap.max(1)),
            input14_entries: VecDeque::with_capacity(cap.max(1)),
        }
    }

    pub fn set_host_budget_bytes(&mut self, budget: usize) {
        self.host_budget_bytes = budget;
    }

    pub fn find_best_idx(
        &self,
        tokens: &[u32],
        num_loops: usize,
        kv_mode: Dory2KvMode,
        need_draft: bool,
    ) -> Option<usize> {
        let last_req = kv_mode == Dory2KvMode::LastLoop;
        let mut best: Option<(usize, usize)> = None;
        for (idx, entry) in self.entries.iter().enumerate() {
            let last_ent = entry.kv_mode == Dory2KvMode::LastLoop;
            if !dory2_prefix_salt_match_1447_ir(
                entry.num_loops as u64,
                num_loops as u64,
                last_ent,
                last_req,
            ) {
                continue;
            }
            if need_draft && !entry.has_draft {
                continue;
            }
            let n = entry.tokens.len();
            if n == 0 || n > tokens.len() {
                continue;
            }
            if tokens[..n] == entry.tokens[..] && best.is_none_or(|(_, bn)| n > bn) {
                best = Some((idx, n));
            }
        }
        best.map(|(i, _)| i)
    }

    pub fn find_best(
        &self,
        tokens: &[u32],
        num_loops: usize,
        kv_mode: Dory2KvMode,
        need_draft: bool,
    ) -> Option<&Dory2PrefixSnapshot> {
        self.find_best_idx(tokens, num_loops, kv_mode, need_draft)
            .map(|i| &self.entries[i])
    }

    pub fn find_exact_input14_idx(&self, tokens: &[u32]) -> Option<usize> {
        self.input14_entries
            .iter()
            .position(|e| e.tokens.as_slice() == tokens)
    }

    pub fn insert(&mut self, snap: Dory2PrefixSnapshot) {
        if let Some(pos) = self.entries.iter().position(|e| {
            e.num_loops == snap.num_loops
                && e.kv_mode == snap.kv_mode
                && e.has_draft == snap.has_draft
                && e.tokens == snap.tokens
        }) {
            self.entries.remove(pos);
        }
        while dory2_prefix_cache_lru_evict_1465_ir(self.entries.len() as u64, self.cap as u64) {
            self.entries.pop_front();
        }
        self.entries.push_back(snap);
    }

    pub fn insert_input14(&mut self, ckpt: Dory2Input14Checkpoint) {
        if let Some(pos) = self
            .input14_entries
            .iter()
            .position(|e| e.tokens == ckpt.tokens)
        {
            self.input14_entries.remove(pos);
        }
        while dory2_prefix_cache_lru_evict_1465_ir(
            self.input14_entries.len() as u64,
            self.cap as u64,
        ) {
            self.input14_entries.pop_front();
        }
        self.input14_entries.push_back(ckpt);
    }
}

/// Pure CPU reference matching `dory2_argmax_masked_stage1/2_f32` bit-for-bit (`#1454`):
/// - Excluded: masked-out bits, `NaN`, and `-inf`
/// - `-0.0` and `+0.0` compare equal (lowest token ID wins)
/// - `+inf` is valid and beats all finite floats (lowest token ID wins)
/// - Empty / all-excluded set returns `fallback_tok` (`DORY2_TOK_IM_END`).
#[inline]
pub fn dory2_f32_to_order_key_cpu_1454(v: f32) -> u32 {
    let bits = v.to_bits();
    let mag = bits & 0x7FFF_FFFF;
    if mag > 0x7F80_0000 || bits == 0xFF80_0000 {
        return 0;
    }
    if mag == 0 {
        return 0x8000_0000;
    }
    if (bits & 0x8000_0000) != 0 {
        !bits
    } else {
        bits | 0x8000_0000
    }
}

/// CPU reference masked argmax over FP32 logits (`#1454`, bit-exact with GPU masked argmax).
pub fn masked_argmax_dory2_cpu_1454(logits: &[f32], allow: &AllowBitset, fallback_tok: u32) -> u32 {
    let mut best_k = 0u32;
    let mut best_id = fallback_tok;
    for (id, &v) in logits.iter().enumerate() {
        if allow.is_allowed(id) {
            let k = dory2_f32_to_order_key_cpu_1454(v);
            if k > best_k {
                best_k = k;
                best_id = id as u32;
            }
        }
    }
    best_id
}

impl Dory2GpuEngine {
    /// Toggle `#1453` live GPU KV reuse (for ABBA benchmarking & diagnostics).
    pub fn set_live_kv_reuse_enabled(&mut self, enabled: bool) {
        self.live_kv.reuse_enabled = enabled;
    }

    /// Snapshot `#1453` live GPU KV reuse counters.
    pub fn live_kv_stats(&self) -> Dory2LiveKvStats {
        self.live_kv.stats
    }

    /// Reset `#1453` live GPU KV reuse counters.
    pub fn reset_live_kv_stats(&mut self) {
        self.live_kv.stats = Dory2LiveKvStats::default();
    }

    /// Toggle `#1454` GPU masked Solo CUDA Graph argmax (`true` = GPU 4 B D2H, `false` = CPU 512 KiB D2H).
    pub fn set_gpu_masked_argmax_enabled(&mut self, enabled: bool) {
        self.use_gpu_masked_argmax = enabled;
    }

    /// Returns whether GPU `logits_buf` row 0 currently holds valid logits for `self.pos`.
    pub fn logits_valid(&self) -> bool {
        self.logits_valid
    }

    /// Capture an exact CPU-side `FullState` snapshot (`0..self.pos`) for zero-clone prefix reuse.
    pub fn capture_prefix_snapshot(
        &mut self,
        tokens: &[u32],
        has_draft: bool,
        first_tok: u32,
    ) -> Result<Dory2PrefixSnapshot, String> {
        self.capture_prefix_snapshot_with_logits(tokens, has_draft, first_tok, None)
    }

    /// Capture a `FullState` snapshot with optional `#1454` exact `first_logits` (`512 KiB`).
    pub fn capture_prefix_snapshot_with_logits(
        &mut self,
        tokens: &[u32],
        has_draft: bool,
        first_tok: u32,
        first_logits: Option<Vec<f32>>,
    ) -> Result<Dory2PrefixSnapshot, String> {
        if tokens.len() != self.pos {
            return Err(format!(
                "capture_prefix_snapshot: tokens.len() {} != engine.pos {}",
                tokens.len(),
                self.pos
            ));
        }
        self.ctx.sync_compute()?;
        let (gdp_ids, attn_ids) = active_slots_for_config(self.num_loops, self.kv_mode, has_draft);
        let attn_mask = attn_slots_bitmask(&attn_ids);
        let kv_bytes = self.pos * DORY2_KV_ROW_BYTES;

        let mut gdp_slots = Vec::with_capacity(gdp_ids.len());
        let mut conv_slots = Vec::with_capacity(gdp_ids.len());
        for s in gdp_ids {
            let mut gb = vec![0u8; DORY2_GDP_SLOT_BYTES];
            self.gdp_state[s].copy_to_host_bytes(&mut gb)?;
            gdp_slots.push((s, gb));
            let mut cb = vec![0u8; DORY2_CONV_SLOT_BYTES];
            self.conv_state[s].copy_to_host_bytes(&mut cb)?;
            conv_slots.push((s, cb));
        }
        let mut k_slots = Vec::with_capacity(attn_ids.len());
        let mut v_slots = Vec::with_capacity(attn_ids.len());
        for s in attn_ids {
            let mut kb = vec![0u8; kv_bytes];
            let mut vb = vec![0u8; kv_bytes];
            if kv_bytes > 0 {
                self.k_cache[s].copy_to_host_bytes(&mut kb)?;
                self.v_cache[s].copy_to_host_bytes(&mut vb)?;
            }
            k_slots.push((s, kb));
            v_slots.push((s, vb));
        }
        let snapshot_id = NEXT_DORY2_SNAPSHOT_ID.fetch_add(1, Ordering::Relaxed);
        self.live_kv.record_snapshot_live(
            snapshot_id,
            tokens.len(),
            attn_mask,
            self.num_loops,
            self.kv_mode,
            self.draft_loops,
            false,
        );
        Ok(Dory2PrefixSnapshot {
            snapshot_id,
            origin_engine_id: self.live_kv.engine_id,
            attn_mask,
            tokens: tokens.to_vec(),
            num_loops: self.num_loops,
            kv_mode: self.kv_mode,
            has_draft,
            first_tok,
            first_logits,
            gdp_slots,
            conv_slots,
            k_slots,
            v_slots,
        })
    }

    /// Restore an exact CPU-side snapshot directly by reference (ZERO host `.clone()`!).
    /// Issue `#1453`: when live GPU KV `[0, snap.tokens.len())` is proven untouched on this
    /// engine/generation/config, skips all 38 BF16 KV H2D transfers (`~360 MiB` saved at 4.8K)!
    pub fn restore_prefix_snapshot(&mut self, snap: &Dory2PrefixSnapshot) -> Result<(), String> {
        let last_self = self.kv_mode == Dory2KvMode::LastLoop;
        let last_snap = snap.kv_mode == Dory2KvMode::LastLoop;
        if !dory2_prefix_salt_match_1447_ir(
            self.num_loops as u64,
            snap.num_loops as u64,
            last_self,
            last_snap,
        ) {
            return Err("Dory2 prefix snapshot salt mismatch".into());
        }
        self.logits_valid = false;
        let reuse_kv =
            self.live_kv
                .can_reuse_for(snap, self.num_loops, self.kv_mode, self.draft_loops);

        let res: Result<(), String> = (|| {
            for (s, gb) in &snap.gdp_slots {
                self.gdp_state[*s].copy_from_host_bytes_fenced(gb)?;
            }
            for (s, cb) in &snap.conv_slots {
                self.conv_state[*s].copy_from_host_bytes_fenced(cb)?;
            }
            if !reuse_kv {
                for (s, kb) in &snap.k_slots {
                    if !kb.is_empty() {
                        self.k_cache[*s].copy_from_host_bytes_fenced(kb)?;
                    }
                }
                for (s, vb) in &snap.v_slots {
                    if !vb.is_empty() {
                        self.v_cache[*s].copy_from_host_bytes_fenced(vb)?;
                    }
                }
            }
            self.ctx.sync_compute()
        })();

        if let Err(e) = res {
            self.live_kv.invalidate();
            return Err(e);
        }

        let kv_bytes = snap.kv_byte_len() as u64;
        if reuse_kv {
            self.live_kv.stats.kv_reuse_hits += 1;
            self.live_kv.stats.kv_h2d_bytes_saved += kv_bytes;
        } else {
            self.live_kv.stats.kv_full_h2d_restores += 1;
            self.live_kv.stats.kv_h2d_bytes_copied += kv_bytes;
            self.live_kv.record_snapshot_live(
                snap.snapshot_id,
                snap.tokens.len(),
                snap.attn_mask,
                self.num_loops,
                self.kv_mode,
                self.draft_loops,
                true,
            );
        }
        self.pos = snap.tokens.len();
        Ok(())
    }

    /// Capture a loop-count-agnostic lightweight `Input-14` boundary checkpoint (`6` GDP + `2` Attn + `h_in`).
    pub fn capture_input14_checkpoint(
        &mut self,
        tokens: &[u32],
    ) -> Result<Dory2Input14Checkpoint, String> {
        if tokens.is_empty() || tokens.len() >= self.max_ctx {
            return Err("capture_input14_checkpoint: invalid token len".into());
        }
        self.reset()?;
        let mut h_in_bytes = vec![0u8; tokens.len() * DORY2_HIN_ROW_BYTES];
        let mut offset = 0usize;
        while offset < tokens.len() {
            let chunk = (tokens.len() - offset).min(self.effective_prefill_chunk);
            let tier = if chunk >= 16 {
                0
            } else {
                Self::gqa_tier_for_pos(offset)
            };
            self.run_input_block(
                &tokens[offset..offset + chunk],
                self.h_in_buf.ptr,
                offset,
                tier,
                None,
            )?;
            self.ctx.sync_compute()?;
            let dst = &mut h_in_bytes
                [offset * DORY2_HIN_ROW_BYTES..(offset + chunk) * DORY2_HIN_ROW_BYTES];
            self.h_in_buf.copy_to_host_bytes(dst)?;
            offset += chunk;
        }
        self.ctx.sync_compute()?;
        let kv_bytes = tokens.len() * DORY2_KV_ROW_BYTES;
        let mut gdp_slots = Vec::with_capacity(DORY2_INPUT14_GDP_SLOTS_1447V2_SSOT);
        let mut conv_slots = Vec::with_capacity(DORY2_INPUT14_GDP_SLOTS_1447V2_SSOT);
        for s in 0..DORY2_INPUT14_GDP_SLOTS_1447V2_SSOT {
            let mut gb = vec![0u8; DORY2_GDP_SLOT_BYTES];
            self.gdp_state[s].copy_to_host_bytes(&mut gb)?;
            gdp_slots.push((s, gb));
            let mut cb = vec![0u8; DORY2_CONV_SLOT_BYTES];
            self.conv_state[s].copy_to_host_bytes(&mut cb)?;
            conv_slots.push((s, cb));
        }
        let mut k_slots = Vec::with_capacity(DORY2_INPUT14_ATTN_SLOTS_1447V2_SSOT);
        let mut v_slots = Vec::with_capacity(DORY2_INPUT14_ATTN_SLOTS_1447V2_SSOT);
        for s in 0..DORY2_INPUT14_ATTN_SLOTS_1447V2_SSOT {
            let mut kb = vec![0u8; kv_bytes];
            let mut vb = vec![0u8; kv_bytes];
            self.k_cache[s].copy_to_host_bytes(&mut kb)?;
            self.v_cache[s].copy_to_host_bytes(&mut vb)?;
            k_slots.push((s, kb));
            v_slots.push((s, vb));
        }
        self.live_kv.invalidate();
        self.logits_valid = false;
        Ok(Dory2Input14Checkpoint {
            tokens: tokens.to_vec(),
            gdp_slots,
            conv_slots,
            k_slots,
            v_slots,
            h_in_bytes,
        })
    }

    /// Restore an `Input-14` lightweight boundary (`6` GDP + `2` Attn) and run ONLY Recurrent + Output
    /// for the current `(num_loops, kv_mode)` — skipping all 14 Input layers at `100% 0-ULP`!
    pub fn prefill_from_input14_checkpoint(
        &mut self,
        ckpt: &Dory2Input14Checkpoint,
        sync_draft_bank: bool,
    ) -> Result<u32, String> {
        self.reset()?;
        for (s, gb) in &ckpt.gdp_slots {
            self.gdp_state[*s].copy_from_host_bytes_fenced(gb)?;
        }
        for (s, cb) in &ckpt.conv_slots {
            self.conv_state[*s].copy_from_host_bytes_fenced(cb)?;
        }
        for (s, kb) in &ckpt.k_slots {
            if !kb.is_empty() {
                self.k_cache[*s].copy_from_host_bytes_fenced(kb)?;
            }
        }
        for (s, vb) in &ckpt.v_slots {
            if !vb.is_empty() {
                self.v_cache[*s].copy_from_host_bytes_fenced(vb)?;
            }
        }
        let len = ckpt.tokens.len();
        let mut offset = 0usize;
        while offset < len {
            let chunk = (len - offset).min(self.effective_prefill_chunk);
            let is_last = offset + chunk == len;
            let tier = if chunk >= 16 {
                0
            } else {
                Self::gqa_tier_for_pos(offset)
            };
            let src = &ckpt.h_in_bytes
                [offset * DORY2_HIN_ROW_BYTES..(offset + chunk) * DORY2_HIN_ROW_BYTES];
            self.h_in_buf.copy_from_host_bytes_fenced(src)?;
            self.run_recurrent_and_output_dev(
                self.h_in_buf.ptr,
                chunk,
                0,
                offset as i32,
                tier,
                false,
                self.num_loops,
                None,
                false,
                is_last,
            )?;
            if sync_draft_bank && self.num_loops > 1 {
                self.run_recurrent_and_output_dev(
                    self.h_in_buf.ptr,
                    chunk,
                    0,
                    offset as i32,
                    tier,
                    true,
                    self.draft_loops,
                    None,
                    false,
                    false,
                )?;
            }
            self.ctx.sync_compute()?;
            offset += chunk;
        }
        self.pos = len;
        self.last_prompt_tokens = ckpt.tokens.clone();
        self.logits_valid = true;
        Ok(self.argmax_logits_rows(1)?[0])
    }

    /// Tiered zero-clone prefix cache prefill (`FullState` -> `Input14Boundary` -> Cold Prefill).
    /// Returns `(first_tok, cached_tokens)`.
    pub fn prefill_with_prefix_cache(
        &mut self,
        tokens: &[u32],
        sync_draft_bank: bool,
        cache: &mut Dory2PrefixCache,
    ) -> Result<(u32, usize), String> {
        let (tok, cached, _) =
            self.prefill_with_prefix_cache_for_grammar(tokens, sync_draft_bank, false, cache)?;
        Ok((tok, cached))
    }

    /// Issue `#1454`: Grammar-safe tiered prefix cache prefill.
    ///
    /// When `need_first_logits == true`, guarantees that `Some(exact_first_logits)` is returned
    /// for the prompt end — NEVER returning stale GPU `logits_buf` on an exact `FullState` hit!
    /// If an exact `FullState` cache entry lacks `first_logits`, fails closed to cold prefill
    /// and caches fresh `first_logits` (accounting for `+512 KiB` in tier budget).
    pub fn prefill_with_prefix_cache_for_grammar(
        &mut self,
        tokens: &[u32],
        sync_draft_bank: bool,
        need_first_logits: bool,
        cache: &mut Dory2PrefixCache,
    ) -> Result<(u32, usize, Option<Vec<f32>>), String> {
        if tokens.is_empty() {
            return Err("Dory2 prefill_with_prefix_cache: empty prompt".into());
        }
        if tokens.len() >= self.max_ctx {
            return Err(format!(
                "prompt len {} exceeds max_ctx {}",
                tokens.len(),
                self.max_ctx
            ));
        }

        // 1. Tier 2 (`FullState`) zero-clone exact or partial prefix hit under `(K, kv_mode)` salt
        if let Some(idx) =
            cache.find_best_idx(tokens, self.num_loops, self.kv_mode, sync_draft_bank)
        {
            let is_exact = cache.entries[idx].tokens.len() == tokens.len();
            let has_first_logits = cache.entries[idx].first_logits.is_some();
            if !is_exact
                || dory2_grammar_exact_hit_has_logits_1454_ir(need_first_logits, has_first_logits)
            {
                let (n, first_tok, saved_logits) = {
                    let snap = &cache.entries[idx];
                    self.restore_prefix_snapshot(snap)?;
                    (
                        snap.tokens.len(),
                        snap.first_tok,
                        if need_first_logits && is_exact {
                            snap.first_logits.clone()
                        } else {
                            None
                        },
                    )
                };
                self.last_prompt_tokens = tokens.to_vec();
                if n == tokens.len() {
                    return Ok((first_tok, n, saved_logits));
                }
                let next_first = self.prefill_tail_tokens(&tokens[n..], n, sync_draft_bank)?;
                let fresh_logits = if need_first_logits {
                    Some(self.read_last_logits()?)
                } else {
                    None
                };
                let (fb, ib) = estimate_prefix_tier_bytes_with_logits(
                    tokens.len(),
                    self.num_loops,
                    self.kv_mode,
                    sync_draft_bank,
                    need_first_logits,
                );
                let tier = dory2_prefix_tier_select_1447v2_ir(
                    fb as u64,
                    ib as u64,
                    cache.host_budget_bytes as u64,
                );
                if tier == DORY2_PREFIX_TIER_FULL_1447V2_SSOT && tokens.len() <= 16_384 {
                    if let Ok(new_snap) = self.capture_prefix_snapshot_with_logits(
                        tokens,
                        sync_draft_bank,
                        next_first,
                        fresh_logits.clone(),
                    ) {
                        cache.insert(new_snap);
                    }
                }
                return Ok((next_first, n, fresh_logits));
            }
            // Exact `FullState` hit had `first_logits == None` while caller requires exact logits:
            // fail closed and fall through to Input14 or cold prefill so logits are guaranteed fresh.
        }

        // 2. Tier 1 (`Input14Boundary`) cross-loop / memory-bounded exact hit (`0-ULP`!)
        if let Some(i14_idx) = cache.find_exact_input14_idx(tokens) {
            let first_tok = {
                let ckpt = &cache.input14_entries[i14_idx];
                self.prefill_from_input14_checkpoint(ckpt, sync_draft_bank)?
            };
            let fresh_logits = if need_first_logits {
                Some(self.read_last_logits()?)
            } else {
                None
            };
            let (fb, ib) = estimate_prefix_tier_bytes_with_logits(
                tokens.len(),
                self.num_loops,
                self.kv_mode,
                sync_draft_bank,
                need_first_logits,
            );
            let tier = dory2_prefix_tier_select_1447v2_ir(
                fb as u64,
                ib as u64,
                cache.host_budget_bytes as u64,
            );
            if tier == DORY2_PREFIX_TIER_FULL_1447V2_SSOT && tokens.len() <= 16_384 {
                if let Ok(snap) = self.capture_prefix_snapshot_with_logits(
                    tokens,
                    sync_draft_bank,
                    first_tok,
                    fresh_logits.clone(),
                ) {
                    cache.insert(snap);
                }
            }
            return Ok((first_tok, tokens.len(), fresh_logits));
        }

        // 3. Cache miss (or fail-closed exact hit without first_logits): cold prefill + save!
        let (fb, ib) = estimate_prefix_tier_bytes_with_logits(
            tokens.len(),
            self.num_loops,
            self.kv_mode,
            sync_draft_bank,
            need_first_logits,
        );
        let tier = dory2_prefix_tier_select_1447v2_ir(
            fb as u64,
            ib as u64,
            cache.host_budget_bytes as u64,
        );
        if tier == DORY2_PREFIX_TIER_INPUT14_1447V2_SSOT && tokens.len() <= 16_384 {
            let ckpt = self.capture_input14_checkpoint(tokens)?;
            let first_tok = self.prefill_from_input14_checkpoint(&ckpt, sync_draft_bank)?;
            let fresh_logits = if need_first_logits {
                Some(self.read_last_logits()?)
            } else {
                None
            };
            cache.insert_input14(ckpt);
            return Ok((first_tok, 0, fresh_logits));
        }
        let first_tok = self.prefill_tokens(tokens, sync_draft_bank)?;
        let fresh_logits = if need_first_logits {
            Some(self.read_last_logits()?)
        } else {
            None
        };
        if tier == DORY2_PREFIX_TIER_FULL_1447V2_SSOT && tokens.len() <= 16_384 {
            if let Ok(snap) = self.capture_prefix_snapshot_with_logits(
                tokens,
                sync_draft_bank,
                first_tok,
                fresh_logits.clone(),
            ) {
                cache.insert(snap);
            }
        }
        Ok((first_tok, 0, fresh_logits))
    }

    // ========================================================================
    // Issue `#1454`: Zero-Extra-VRAM Masked 2-Stage Argmax in Solo CUDA Graph
    // ========================================================================

    #[inline]
    fn mask_row1_dev_ptr_1454(&self) -> CUdeviceptr {
        self.logits_buf.ptr + DORY2_MASK_ROW1_BYTE_OFFSET_1454_SSOT as u64
    }

    fn upload_allow_mask_async_1454(&self, allow: &AllowBitset) -> Result<(), String> {
        let words = allow.as_u32_slice();
        if words.len() != DORY2_ALLOW_MASK_WORDS_1454_SSOT {
            return Err(format!(
                "Dory2 allow mask word count {} != expected {}",
                words.len(),
                DORY2_ALLOW_MASK_WORDS_1454_SSOT
            ));
        }
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    self.mask_row1_dev_ptr_1454(),
                    words.as_ptr().cast(),
                    DORY2_ALLOW_MASK_BYTES_1454_SSOT,
                    self.ctx.compute_stream,
                ),
                "dory2 h2d allow_mask row1",
            )
        }
    }

    pub(crate) fn launch_masked_argmax_2stage_1454(
        &self,
        out_tok_dev: CUdeviceptr,
        fallback_tok: u32,
    ) -> Result<(), String> {
        let stream = self.ctx.compute_stream;
        let mut pl = self.logits_buf.ptr;
        let mut pm = self.mask_row1_dev_ptr_1454();
        let mut pk = self.argmax_vals.ptr;
        let mut pi = self.argmax_ids.ptr;
        let mut pv = DORY2_VOCAB_1423_SSOT as i32;
        let mut args1: [*mut c_void; 5] = [
            (&mut pl as *mut CUdeviceptr).cast(),
            (&mut pm as *mut CUdeviceptr).cast(),
            (&mut pk as *mut CUdeviceptr).cast(),
            (&mut pi as *mut CUdeviceptr).cast(),
            (&mut pv as *mut i32).cast(),
        ];
        unsafe {
            self.launch(
                self.fns.argmax_masked_stage1_f32,
                (DORY2_ARGMAX_STAGE1_BLOCKS_1454_SSOT as u32, 1, 1),
                (256, 1, 1),
                &mut args1,
                stream,
            )?;
        }
        let mut po = out_tok_dev;
        let mut pfb = fallback_tok as i32;
        let mut args2: [*mut c_void; 4] = [
            (&mut pk as *mut CUdeviceptr).cast(),
            (&mut pi as *mut CUdeviceptr).cast(),
            (&mut po as *mut CUdeviceptr).cast(),
            (&mut pfb as *mut i32).cast(),
        ];
        unsafe {
            self.launch(
                self.fns.argmax_masked_stage2_f32,
                (1, 1, 1),
                (DORY2_ARGMAX_STAGE1_BLOCKS_1454_SSOT as u32, 1, 1),
                &mut args2,
                stream,
            )?;
        }
        Ok(())
    }

    /// Run `#1454` GPU masked 2-stage argmax directly on current `logits_buf` row 0 (for testing
    /// and direct GPU masked selection without `512 KiB` D2H).
    pub fn masked_argmax_on_device_1454(
        &self,
        allow: &AllowBitset,
        fallback_tok: u32,
    ) -> Result<u32, String> {
        self.upload_allow_mask_async_1454(allow)?;
        self.launch_masked_argmax_2stage_1454(self.target_toks_dev.ptr, fallback_tok)?;
        self.ctx.sync_compute()?;
        let mut out_id = [0i32; 1];
        let bytes = unsafe { core::slice::from_raw_parts_mut(out_id.as_mut_ptr().cast::<u8>(), 4) };
        self.target_toks_dev.copy_to_host_bytes(bytes)?;
        Ok(out_id[0] as u32)
    }

    /// Single-token Solo forward step (`B = 1`) with GPU-side grammar masked argmax (`#1454`)!
    ///
    /// Stages the `16 KiB` `AllowBitset` into unused row 1 of `logits_buf` (`+0 B` extra VRAM),
    /// replays the dedicated masked Solo CUDA Graph, and reads back **4 bytes** instead of
    /// **512 KiB** per visible grammar step (`0-ULP` identical to CPU `masked_argmax_dory2_cpu_1454`).
    pub fn forward_token_masked_1454(
        &mut self,
        tok: u32,
        allow: &AllowBitset,
    ) -> Result<u32, String> {
        if !self.use_gpu_masked_argmax {
            let _ = self.forward_token(tok)?;
            let logits = self.read_last_logits()?;
            return Ok(masked_argmax_dory2_cpu_1454(
                &logits,
                allow,
                DORY2_TOK_IM_END,
            ));
        }
        if self.pos + 1 >= self.max_ctx {
            return Err("Dory2 context limit reached".into());
        }
        let p = self.pos;
        self.live_kv.on_kv_write_at(p);
        let tier = Self::gqa_tier_for_pos(p);
        if self.use_cuda_graphs {
            let key = (self.num_loops, self.kv_mode, tier);
            if !self.masked_solo_graphs.contains_key(&key) {
                self.ctx.sync_compute()?;
                let nl = self.num_loops;
                let graph = CapturedGraphExec::capture(&self.ctx, |_stream| {
                    self.run_input_block_dev(
                        self.tok_ids_dev.ptr,
                        self.h_in_buf.ptr,
                        1,
                        self.d_pos_dev.ptr,
                        0,
                        tier,
                        None,
                    )?;
                    self.run_recurrent_and_output_dev(
                        self.h_in_buf.ptr,
                        1,
                        self.d_pos_dev.ptr,
                        0,
                        tier,
                        false,
                        nl,
                        None,
                        false,
                        true,
                    )?;
                    self.launch_masked_argmax_2stage_1454(
                        self.target_toks_dev.ptr,
                        DORY2_TOK_IM_END,
                    )
                })?;
                self.masked_solo_graphs.insert(key, graph);
            }
            self.h2d_i32_async(self.tok_ids_dev.ptr, tok as i32)?;
            self.h2d_i32_async(self.d_pos_dev.ptr, p as i32)?;
            self.upload_allow_mask_async_1454(allow)?;
            self.masked_solo_graphs.get(&key).unwrap().replay()?;
            self.ctx.sync_compute()?;
            let mut out_id = [0i32; 1];
            let bytes =
                unsafe { core::slice::from_raw_parts_mut(out_id.as_mut_ptr().cast::<u8>(), 4) };
            self.target_toks_dev.copy_to_host_bytes(bytes)?;
            self.pos = p + 1;
            self.logits_valid = true;
            return Ok(out_id[0] as u32);
        }

        self.run_input_block(&[tok], self.h_in_buf.ptr, p, tier, None)?;
        self.run_recurrent_and_output_dev(
            self.h_in_buf.ptr,
            1,
            0,
            p as i32,
            tier,
            false,
            self.num_loops,
            None,
            false,
            true,
        )?;
        self.pos = p + 1;
        self.logits_valid = true;
        self.masked_argmax_on_device_1454(allow, DORY2_TOK_IM_END)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_snap(
        snapshot_id: u64,
        origin_engine_id: u64,
        len: usize,
        num_loops: usize,
        kv_mode: Dory2KvMode,
        attn_mask: u32,
        first_logits: Option<Vec<f32>>,
    ) -> Dory2PrefixSnapshot {
        Dory2PrefixSnapshot {
            snapshot_id,
            origin_engine_id,
            attn_mask,
            tokens: vec![1; len],
            num_loops,
            kv_mode,
            has_draft: true,
            first_tok: 42,
            first_logits,
            gdp_slots: Vec::new(),
            conv_slots: Vec::new(),
            k_slots: Vec::new(),
            v_slots: Vec::new(),
        }
    }

    #[test]
    fn red_green_1453_live_kv_tracker_invalidation_and_reuse_matrix() {
        let mut tr = Dory2LiveKvTracker::new();
        tr.reuse_enabled = true;
        let full_mask = 0x7FFFFu32;
        let s1 = dummy_snap(
            101,
            tr.engine_id,
            4849,
            4,
            Dory2KvMode::PerLoop,
            full_mask,
            None,
        );
        tr.record_snapshot_live(101, 4849, full_mask, 4, Dory2KvMode::PerLoop, 1, false);
        assert!(tr.can_reuse_for(&s1, 4, Dory2KvMode::PerLoop, 1));

        // Decode writes at >= 4849 preserve [0, 4849) -> STILL REUSABLE!
        tr.on_kv_write_at(4849);
        tr.on_kv_write_at(4900);
        assert!(tr.can_reuse_for(&s1, 4, Dory2KvMode::PerLoop, 1));

        // Extension capture at 5000 keeps ancestor s1 (4849) AND new s2 (5000) valid!
        let s2 = dummy_snap(
            102,
            tr.engine_id,
            5000,
            4,
            Dory2KvMode::PerLoop,
            full_mask,
            None,
        );
        tr.record_snapshot_live(102, 5000, full_mask, 4, Dory2KvMode::PerLoop, 1, false);
        assert!(tr.can_reuse_for(&s1, 4, Dory2KvMode::PerLoop, 1));
        assert!(tr.can_reuse_for(&s2, 4, Dory2KvMode::PerLoop, 1));

        // Branching write at 4849 invalidates s2 (5000) while preserving s1 (4849)!
        tr.on_kv_write_at(4849);
        assert!(tr.can_reuse_for(&s1, 4, Dory2KvMode::PerLoop, 1));
        assert!(!tr.can_reuse_for(&s2, 4, Dory2KvMode::PerLoop, 1));

        // Write inside [0, 4849) invalidates s1 immediately!
        tr.on_kv_write_at(4848);
        assert!(!tr.can_reuse_for(&s1, 4, Dory2KvMode::PerLoop, 1));

        // Config mismatch (num_loops / kv_mode / draft_loops / slot gap) rejected fail-closed
        tr.record_snapshot_live(101, 4849, 0x7FFF, 4, Dory2KvMode::PerLoop, 1, true);
        assert!(!tr.can_reuse_for(&s1, 4, Dory2KvMode::PerLoop, 1)); // missing draft slots 15..19
        tr.record_snapshot_live(101, 4849, full_mask, 4, Dory2KvMode::PerLoop, 1, true);
        assert!(!tr.can_reuse_for(&s1, 2, Dory2KvMode::PerLoop, 1));
        assert!(!tr.can_reuse_for(&s1, 4, Dory2KvMode::LastLoop, 1));
        assert!(!tr.can_reuse_for(&s1, 4, Dory2KvMode::PerLoop, 2));

        // Cross-engine snapshot never reuses on fresh engine
        let tr2 = Dory2LiveKvTracker::new();
        assert!(!tr2.can_reuse_for(&s1, 4, Dory2KvMode::PerLoop, 1));

        // Reset invalidates everything
        tr.invalidate();
        assert!(!tr.can_reuse_for(&s1, 4, Dory2KvMode::PerLoop, 1));
    }

    #[test]
    fn red_green_1454_first_logits_budget_and_ftz_safe_order_key_768_cases() {
        // 1. Budget accounting includes +512 KiB for first_logits
        let (full_no, i14_no) =
            estimate_prefix_tier_bytes_with_logits(4849, 4, Dory2KvMode::PerLoop, true, false);
        let (full_yes, i14_yes) =
            estimate_prefix_tier_bytes_with_logits(4849, 4, Dory2KvMode::PerLoop, true, true);
        assert_eq!(full_yes - full_no, DORY2_FIRST_LOGITS_BYTES_1454_SSOT);
        assert_eq!(i14_yes, i14_no);
        let snap = dummy_snap(
            201,
            1,
            16,
            4,
            Dory2KvMode::PerLoop,
            0x7FFF,
            Some(vec![0.0; DORY2_VOCAB_1423_SSOT]),
        );
        assert_eq!(snap.byte_len(), DORY2_FIRST_LOGITS_BYTES_1454_SSOT);

        // 2. Grammar exact-hit guard rejects stale logits_buf when first_logits is absent
        assert!(!dory2_grammar_exact_hit_has_logits_1454_ir(true, false));
        assert!(dory2_grammar_exact_hit_has_logits_1454_ir(true, true));
        assert!(dory2_grammar_exact_hit_has_logits_1454_ir(false, false));

        // 3. Exhaustive IEEE 754 order-key edge cases (NaN, -inf, +inf, -0.0 == +0.0, subnormals, ties)
        let specials = [
            f32::NEG_INFINITY,
            f32::MIN,
            -1.0f32,
            -f32::from_bits(1), // -min subnormal
            -0.0f32,
            0.0f32,
            f32::from_bits(1), // +min subnormal
            1.0f32,
            f32::MAX,
            f32::INFINITY,
            f32::NAN,
            f32::from_bits(0xFFC0_0001),
            f32::from_bits(0x7F80_0001),
        ];
        assert_eq!(dory2_f32_to_order_key_cpu_1454(f32::NEG_INFINITY), 0);
        assert_eq!(dory2_f32_to_order_key_cpu_1454(f32::NAN), 0);
        assert_eq!(
            dory2_f32_to_order_key_cpu_1454(-0.0),
            dory2_f32_to_order_key_cpu_1454(0.0)
        );
        assert!(dory2_f32_to_order_key_cpu_1454(f32::MIN) > 0);
        assert!(
            dory2_f32_to_order_key_cpu_1454(-f32::from_bits(1))
                < dory2_f32_to_order_key_cpu_1454(0.0)
        );
        assert!(
            dory2_f32_to_order_key_cpu_1454(0.0)
                < dory2_f32_to_order_key_cpu_1454(f32::from_bits(1))
        );
        assert!(
            dory2_f32_to_order_key_cpu_1454(f32::MAX)
                < dory2_f32_to_order_key_cpu_1454(f32::INFINITY)
        );

        // 768-case differential check against naive CPU `v > best_val` reference
        let mut rng: u64 = 0xD021_1454_CAFE_BABE;
        let mut next_u64 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        for case in 0..768 {
            let n = 64;
            let mut logits = vec![f32::NEG_INFINITY; n];
            let mut allow = AllowBitset::new_empty(n);
            for (i, slot) in logits.iter_mut().enumerate() {
                let r = next_u64();
                *slot = if (r & 3) == 0 {
                    specials[(r as usize >> 2) % specials.len()]
                } else {
                    f32::from_bits((r >> 8) as u32)
                };
                if case % 16 != 0 && ((r >> 40) & 3) == 0 {
                    allow.allow(i);
                }
            }
            let got = masked_argmax_dory2_cpu_1454(&logits, &allow, DORY2_TOK_IM_END);
            let mut ref_best = f32::NEG_INFINITY;
            let mut ref_id = DORY2_TOK_IM_END;
            for (i, &v) in logits.iter().enumerate() {
                if allow.is_allowed(i) && v > ref_best {
                    ref_best = v;
                    ref_id = i as u32;
                }
            }
            assert_eq!(got, ref_id, "mismatch on case {case}");
        }
    }

    #[test]
    fn gate5_1465_prefix_cache_cross_salt_isolation_negative() {
        let mut cache = Dory2PrefixCache::new(4);
        let snap = Dory2PrefixSnapshot {
            snapshot_id: 1,
            origin_engine_id: 1,
            attn_mask: 0x3F,
            tokens: vec![10, 20, 30, 40],
            num_loops: 4,
            kv_mode: Dory2KvMode::PerLoop,
            has_draft: true,
            first_tok: 50,
            first_logits: None,
            gdp_slots: Vec::new(),
            conv_slots: Vec::new(),
            k_slots: Vec::new(),
            v_slots: Vec::new(),
        };
        cache.insert(snap);

        // Matching salt `(K=4, PerLoop)` hits!
        assert!(cache
            .find_best(&[10, 20, 30, 40, 50], 4, Dory2KvMode::PerLoop, true)
            .is_some());
        // Negative 1: cross-loop salt `(K=2 vs K=4)` MUST miss!
        assert!(cache
            .find_best(&[10, 20, 30, 40, 50], 2, Dory2KvMode::PerLoop, true)
            .is_none());
        // Negative 2: cross-kv_mode salt (`LastLoop vs PerLoop`) MUST miss!
        assert!(cache
            .find_best(&[10, 20, 30, 40, 50], 4, Dory2KvMode::LastLoop, true)
            .is_none());
    }
}
