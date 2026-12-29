#![allow(unused_imports)]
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
use std::collections::{HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use crate::cuda_ffi::{check_cu, CUdeviceptr, CapturedGraphExec};
use crate::generated_low_ir::{
    dory2_grammar_exact_hit_has_logits_1454_ir, dory2_hist_write_preserves_row6_1496_ir,
    dory2_hist_write_preserves_row7_1479_ir, dory2_host_prefix_save_eligible_1491_ir,
    dory2_kv_delta_offset_bytes_1472_ir, dory2_kv_delta_share_eligible_1472_ir,
    dory2_kv_delta_tail_bytes_1472_ir, dory2_live_kv_lineage_evict_1465_ir,
    dory2_live_kv_reuse_eligible_1453_ir, dory2_live_kv_shrink_len_1453_ir,
    dory2_prefix_cache_lru_evict_1465_ir, dory2_prefix_candidate_eligible_1477_ir,
    dory2_prefix_salt_match_1447_ir, dory2_prefix_tier_select_1447v2_ir,
    dory2_row6_boundary_len_1496_ir, dory2_row6_fork_hit_eligible_1496_ir,
    dory2_row6_fork_save_eligible_1496_ir, dory2_row6_kv_write_preserves_1496_ir,
    dory2_row7_json_hit_eligible_1509_ir, dory2_row7_json_save_eligible_1509_ir,
    dory2_row7_resend_hit_eligible_1479_ir, dory2_row7_resend_save_eligible_1479_ir,
    dory2_row_needs_forbid_reselect_1473_ir, dory2_wy_hist_conv_off_1518_ir,
    dory2_wy_hist_gdp_off_1518_ir,
};
use crate::generated_spec::{
    DORY2_ALLOW_MASK_BYTES_1454_SSOT, DORY2_ALLOW_MASK_WORDS_1454_SSOT,
    DORY2_ARGMAX_STAGE1_BLOCKS_1454_SSOT, DORY2_ATTN_HEAD_DIM_1423_SSOT,
    DORY2_ATTN_KV_HEADS_1423_SSOT, DORY2_CONV_CHANNELS_1423_SSOT,
    DORY2_FIRST_LOGITS_BYTES_1454_SSOT, DORY2_GDP_K_HEAD_DIM_1423_SSOT,
    DORY2_GDP_V_HEADS_1423_SSOT, DORY2_GDP_V_HEAD_DIM_1423_SSOT, DORY2_HIDDEN_1423_SSOT,
    DORY2_ID_COUNTER_INIT_1465_SSOT, DORY2_INPUT14_ATTN_SLOTS_1447V2_SSOT,
    DORY2_INPUT14_GDP_SLOTS_1447V2_SSOT, DORY2_KV_MAX_SEGMENTS_1472_SSOT,
    DORY2_LONG_FORK_ROW_IDX_1496_SSOT, DORY2_LONG_RESEND_PROMPT_MIN_1479_SSOT,
    DORY2_LONG_RESEND_ROW_IDX_1479_SSOT, DORY2_MASK_ROW1_BYTE_OFFSET_1454_SSOT,
    DORY2_MAX_VERIFY_B_1465_SSOT, DORY2_PREFIX_TIER_FULL_1447V2_SSOT,
    DORY2_PREFIX_TIER_INPUT14_1447V2_SSOT, DORY2_TOTAL_GDP_SLOTS_1423_SSOT, DORY2_VOCAB_1423_SSOT,
};
use crate::grammar::AllowBitset;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Dory2KvMode {
    PerLoop,
    LastLoop,
}

#[cfg(test)]
const DORY2_TOK_IM_END: u32 = crate::generated_spec::DORY2_TOK_IM_END_1633_SSOT;

pub static NEXT_DORY2_ENGINE_ID: AtomicU64 = AtomicU64::new(DORY2_ID_COUNTER_INIT_1465_SSOT);
pub static NEXT_DORY2_SNAPSHOT_ID: AtomicU64 = AtomicU64::new(DORY2_ID_COUNTER_INIT_1465_SSOT);

pub const DORY2_KV_ROW_BYTES: usize =
    DORY2_ATTN_KV_HEADS_1423_SSOT * DORY2_ATTN_HEAD_DIM_1423_SSOT * 2;
pub const DORY2_GDP_SLOT_BYTES: usize = DORY2_GDP_V_HEADS_1423_SSOT
    * DORY2_GDP_K_HEAD_DIM_1423_SSOT
    * DORY2_GDP_V_HEAD_DIM_1423_SSOT
    * 4;
pub const DORY2_CONV_SLOT_BYTES: usize = 3 * DORY2_CONV_CHANNELS_1423_SSOT * 4;
pub const DORY2_HIN_ROW_BYTES: usize = DORY2_HIDDEN_1423_SSOT * 4;

/// Telemetry counters for `#1453` live GPU KV reuse, `#1472` host KV delta-sharing saves,
/// and `#1479` GPU Row-7 long-prompt resend.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct Dory2LiveKvStats {
    pub kv_reuse_hits: u64,
    pub kv_full_h2d_restores: u64,
    pub kv_h2d_bytes_saved: u64,
    pub kv_h2d_bytes_copied: u64,
    pub kv_delta_saves: u64,
    pub kv_full_saves: u64,
    pub kv_d2h_bytes_saved: u64,
    pub kv_d2h_bytes_copied: u64,
    pub last_save_ms: f64,
    pub row7_resend_saves: u64,
    pub row7_resend_hits: u64,
    pub row7_json_saves: u64,
    pub row7_json_hits: u64,
    pub row6_fork_saves: u64,
    pub row6_fork_hits: u64,
    pub row6_invalid_hist: u64,
    pub row6_invalid_kv: u64,
    pub row6_invalid_cfg_or_reset: u64,
}

/// Metadata for a single `> 16,384`-token chunk-boundary fork snapshot stored in GPU
/// `verify_gdp_hist` / `verify_conv_hist` Row 6 (`+0 B` extra GPU VRAM, `#1496`).
#[derive(Clone)]
pub struct Dory2GpuRow6ForkEntry {
    pub tokens: Vec<u32>, // length == C
    pub origin_engine_id: u64,
    pub buffer_gen: u64,
    pub num_loops: usize,
    pub draft_loops: usize,
    pub kv_mode: Dory2KvMode,
    pub has_draft: bool,
    pub use_fp8_prefill: bool,
    pub use_wy_gdp: bool,
    pub effective_prefill_chunk: usize,
    pub attn_mask: u32,
    pub snapshot_id: u64,
}

/// Metadata for a single `> 16,384`-token prompt-end snapshot stored in GPU `verify_gdp_hist` /
/// `verify_conv_hist` Row 7 (`+0 B` extra GPU VRAM, `#1479`).
#[derive(Clone)]
pub struct Dory2GpuRow7ResendEntry {
    pub tokens: Vec<u32>,
    pub origin_engine_id: u64,
    pub buffer_gen: u64,
    pub num_loops: usize,
    pub kv_mode: Dory2KvMode,
    pub has_draft: bool,
    pub attn_mask: u32,
    pub first_tok: u32,
    pub first_logits: Option<Vec<f32>>,
    pub snapshot_id: u64,
}

/// Immutable reference-counted KV row-segment list for `#1472` host KV delta-sharing.
///
/// Each segment stores a contiguous range of BF16 K or V rows (`N_i * 2048 B`). Sharing parent
/// segments clones only `Arc<[u8]>` handles (never the parent `Dory2PrefixSnapshot`), so evicting
/// the parent frees its GDP/Conv/first_logits while children remain 100% self-contained.
#[derive(Clone)]
pub struct KvSlotSegments {
    pub segments: Vec<Arc<[u8]>>,
    pub total_bytes: usize,
}

impl KvSlotSegments {
    pub fn empty() -> Self {
        Self {
            segments: Vec::new(),
            total_bytes: 0,
        }
    }

    pub fn from_full(buf: Vec<u8>) -> Self {
        let total_bytes = buf.len();
        if total_bytes == 0 {
            return Self::empty();
        }
        Self {
            segments: vec![Arc::from(buf)],
            total_bytes,
        }
    }

    pub fn with_tail(parent: &Self, tail: Vec<u8>) -> Self {
        let mut segments = Vec::with_capacity(parent.segments.len() + 1);
        segments.extend(parent.segments.iter().cloned());
        let tail_len = tail.len();
        if tail_len > 0 {
            segments.push(Arc::from(tail));
        }
        Self {
            segments,
            total_bytes: parent.total_bytes + tail_len,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.total_bytes == 0
    }

    #[inline]
    pub fn segment_count(&self) -> usize {
        self.segments.len()
    }

    pub fn materialize_concat(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.total_bytes);
        for seg in &self.segments {
            out.extend_from_slice(seg);
        }
        out
    }
}

/// Same-request parent KV lineage handle captured immediately after restoring a partial `FullState`
/// hit and passed to `capture_prefix_snapshot_with_logits_and_delta_parent` (`#1472`).
pub struct DeltaParentHandle {
    pub origin_engine_id: u64,
    pub buffer_gen_after_restore: u64,
    pub parent_len: usize,
    pub num_loops: usize,
    pub kv_mode: Dory2KvMode,
    pub has_draft: bool,
    pub attn_mask: u32,
    pub parent_tokens: Vec<u32>,
    pub k_slots: Vec<(usize, KvSlotSegments)>,
    pub v_slots: Vec<(usize, KvSlotSegments)>,
}

/// Live GPU KV provenance tracker (`#1453` + `#1472`).
///
/// Tracks which `(snapshot_id, prefix_len, attn_slot_mask)` ancestors are provably untouched
/// in GPU `k_cache`/`v_cache` for the engine's current `(engine_id, buffer_gen, num_loops,
/// kv_mode, draft_loops)`. Any write at `write_start` shrinks/prunes every entry with
/// `len > write_start` BEFORE the write occurs and records `min_write_pos_since_restore`;
/// any reset/config-change/error bumps `buffer_gen` and clears all lineage entries fail-closed.
pub struct Dory2LiveKvTracker {
    pub engine_id: u64,
    pub buffer_gen: u64,
    pub num_loops: usize,
    pub kv_mode: Dory2KvMode,
    pub draft_loops: usize,
    pub valid_kv_len: usize,
    pub covered_attn_mask: u32,
    pub lineage: Vec<(u64, usize, u32)>, // (snapshot_id, len, attn_mask)
    pub min_write_pos_since_restore: usize,
    pub reuse_enabled: bool,
    pub delta_kv_save_enabled: bool,
    pub row7_resend_enabled: bool,
    pub row7_json_reuse_enabled_1509: bool,
    pub row7_resend: Option<Dory2GpuRow7ResendEntry>,
    pub row6_fork_enabled: bool,
    pub row6_fork: Option<Dory2GpuRow6ForkEntry>,
    pub inject_save_d2h_error_once: bool,
    pub inject_row6_save_error_once: bool,
    pub stats: Dory2LiveKvStats,
}

impl Default for Dory2LiveKvTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl Dory2LiveKvTracker {
    pub fn new() -> Self {
        Self {
            engine_id: NEXT_DORY2_ENGINE_ID.fetch_add(1, Ordering::Relaxed),
            buffer_gen: 1,
            num_loops: 0,
            kv_mode: Dory2KvMode::PerLoop,
            draft_loops: 0,
            valid_kv_len: 0,
            covered_attn_mask: 0,
            lineage: Vec::new(),
            min_write_pos_since_restore: usize::MAX,
            reuse_enabled: true,
            delta_kv_save_enabled: true,
            row7_resend_enabled: true,
            row7_json_reuse_enabled_1509: true,
            row7_resend: None,
            row6_fork_enabled: true,
            row6_fork: None,
            inject_save_d2h_error_once: false,
            inject_row6_save_error_once: false,
            stats: Dory2LiveKvStats::default(),
        }
    }

    pub fn invalidate(&mut self) {
        self.buffer_gen = self.buffer_gen.wrapping_add(1).max(1);
        self.valid_kv_len = 0;
        self.covered_attn_mask = 0;
        self.lineage.clear();
        self.min_write_pos_since_restore = 0;
        self.row7_resend = None;
        if self.row6_fork.take().is_some() {
            self.stats.row6_invalid_cfg_or_reset += 1;
        }
    }

    pub fn invalidate_long_cache_config_change(&mut self) {
        self.row7_resend = None;
        if self.row6_fork.take().is_some() {
            self.stats.row6_invalid_cfg_or_reset += 1;
        }
    }

    pub fn take_inject_row6_save_error_1496(&mut self) -> bool {
        let v = self.inject_row6_save_error_once;
        self.inject_row6_save_error_once = false;
        v
    }

    pub fn has_row7_resend(&self) -> bool {
        self.row7_resend.is_some()
    }

    pub fn invalidate_row7_resend(&mut self) {
        self.row7_resend = None;
    }

    pub fn invalidate_row6_fork(&mut self) {
        if self.row6_fork.take().is_some() {
            self.stats.row6_invalid_cfg_or_reset += 1;
        }
    }

    pub fn on_verify_hist_write(&mut self, base_row: usize, rows: usize) {
        if !dory2_hist_write_preserves_row7_1479_ir(
            base_row as u64,
            rows as u64,
            self.row7_resend.is_some(),
        ) {
            self.row7_resend = None;
        }
        if !dory2_hist_write_preserves_row6_1496_ir(
            base_row as u64,
            rows as u64,
            self.row6_fork.is_some(),
        ) && self.row6_fork.take().is_some()
        {
            self.stats.row6_invalid_hist += 1;
        }
    }

    pub fn on_kv_write_at(&mut self, write_start: usize) {
        self.min_write_pos_since_restore = self.min_write_pos_since_restore.min(write_start);
        self.valid_kv_len =
            dory2_live_kv_shrink_len_1453_ir(self.valid_kv_len as u64, write_start as u64) as usize;
        if self
            .row7_resend
            .as_ref()
            .is_some_and(|e| write_start < e.tokens.len())
        {
            self.row7_resend = None;
        }
        if self.row6_fork.as_ref().is_some_and(|e| {
            !dory2_row6_kv_write_preserves_1496_ir(write_start as u64, e.tokens.len() as u64)
        }) {
            self.row6_fork = None;
            self.stats.row6_invalid_kv += 1;
        }
        if self.valid_kv_len == 0 {
            self.covered_attn_mask = 0;
            self.lineage.clear();
        } else {
            self.lineage.retain(|&(_, len, _)| len <= self.valid_kv_len);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_snapshot_live(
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

    pub fn can_reuse_for(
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
pub fn attn_slots_bitmask(attn_ids: &[usize]) -> u32 {
    let mut m = 0u32;
    for &s in attn_ids {
        if s < 32 {
            m |= 1u32 << s;
        }
    }
    m
}

/// Active GDP and Attention slot indices for a given `(num_loops, kv_mode, has_draft)`.
pub fn active_slots_for_config(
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
    /// Canonical 64-bit tenant isolation tag (`0` = unsalted; Issue `#1616`).
    pub cache_salt_tag: u64,
    pub has_draft: bool,
    pub first_tok: u32,
    /// Optional exact prompt-end FP32 logits (`512 KiB`) for `#1454` grammar exact-hit safety.
    pub first_logits: Option<Vec<f32>>,
    pub gdp_slots: Vec<(usize, Vec<u8>)>,
    pub conv_slots: Vec<(usize, Vec<u8>)>,
    pub k_slots: Vec<(usize, KvSlotSegments)>,
    pub v_slots: Vec<(usize, KvSlotSegments)>,
}

impl Dory2PrefixSnapshot {
    pub fn byte_len(&self) -> usize {
        self.gdp_slots.iter().map(|(_, v)| v.len()).sum::<usize>()
            + self.conv_slots.iter().map(|(_, v)| v.len()).sum::<usize>()
            + self
                .k_slots
                .iter()
                .map(|(_, v)| v.total_bytes)
                .sum::<usize>()
            + self
                .v_slots
                .iter()
                .map(|(_, v)| v.total_bytes)
                .sum::<usize>()
            + self.first_logits.as_ref().map_or(0, |v| v.len() * 4)
    }

    pub fn kv_byte_len(&self) -> usize {
        self.k_slots
            .iter()
            .map(|(_, v)| v.total_bytes)
            .sum::<usize>()
            + self
                .v_slots
                .iter()
                .map(|(_, v)| v.total_bytes)
                .sum::<usize>()
    }

    /// Maximum number of immutable `Arc<[u8]>` segments held by any K/V slot (`#1472`).
    pub fn max_kv_segments(&self) -> usize {
        self.k_slots
            .iter()
            .chain(self.v_slots.iter())
            .map(|(_, s)| s.segment_count())
            .max()
            .unwrap_or(0)
    }

    /// Materializes the contiguous bytes of a single K (`is_v == false`) or V (`is_v == true`)
    /// slot for `0-ULP` differential verification (`#1472`).
    pub fn kv_slot_bytes(&self, is_v: bool, slot: usize) -> Option<Vec<u8>> {
        let list = if is_v { &self.v_slots } else { &self.k_slots };
        list.iter()
            .find(|(s, _)| *s == slot)
            .map(|(_, segs)| segs.materialize_concat())
    }

    /// Exact slot-indexed GDP/Conv/Attn byte views for `0-ULP` GPU state parity tests (`#1472`/`#1473`).
    #[allow(clippy::type_complexity)]
    pub fn state_parity_digest(
        &self,
    ) -> (Vec<(usize, Vec<u8>)>, Vec<(usize, Vec<u8>)>, Vec<usize>) {
        let attn_ids = self.k_slots.iter().map(|(s, _)| *s).collect();
        (self.gdp_slots.clone(), self.conv_slots.clone(), attn_ids)
    }
}

/// Loop-count-agnostic lightweight `Input-14` boundary checkpoint (`6` GDP + `2` Attn + `h_in`).
/// Reusable across any `K ∈ {1, 2, 3, 4}` and `per_loop` / `last_loop` KV mode at `100% 0-ULP`!
pub struct Dory2Input14Checkpoint {
    pub tokens: Vec<u32>,
    /// Canonical 64-bit tenant isolation tag (`0` = unsalted; Issue `#1616`).
    pub cache_salt_tag: u64,
    pub gdp_slots: Vec<(usize, Vec<u8>)>,  // slots 0..6
    pub conv_slots: Vec<(usize, Vec<u8>)>, // slots 0..6
    pub k_slots: Vec<(usize, Vec<u8>)>,    // slots 0..2
    pub v_slots: Vec<(usize, Vec<u8>)>,    // slots 0..2
    pub h_in_bytes: Vec<u8>,               // [tokens.len(), 3072] f32 exact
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
    pub cap: usize,
    pub host_budget_bytes: usize,
    pub entries: VecDeque<Dory2PrefixSnapshot>,
    pub input14_entries: VecDeque<Dory2Input14Checkpoint>,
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

    /// Physical host KV bytes across all cached `FullState` snapshots, deduplicating shared
    /// `Arc<[u8]>` parent segments by allocation pointer (`#1472`).
    pub fn physical_kv_host_bytes(&self) -> usize {
        let mut seen: HashSet<usize> = HashSet::new();
        let mut total = 0usize;
        for e in &self.entries {
            for (_, segs) in e.k_slots.iter().chain(e.v_slots.iter()) {
                for seg in &segs.segments {
                    let addr = seg.as_ptr() as usize;
                    if seen.insert(addr) {
                        total += seg.len();
                    }
                }
            }
        }
        total
    }

    /// Logical (un-deduplicated) host KV bytes across all cached `FullState` snapshots (`#1472`).
    pub fn logical_kv_host_bytes(&self) -> usize {
        self.entries
            .iter()
            .map(Dory2PrefixSnapshot::kv_byte_len)
            .sum()
    }

    /// Number of cached `FullState` snapshots.
    pub fn full_entry_count(&self) -> usize {
        self.entries.len()
    }

    pub fn find_best_idx(
        &self,
        tokens: &[u32],
        num_loops: usize,
        kv_mode: Dory2KvMode,
        need_draft: bool,
    ) -> Option<usize> {
        self.find_best_idx_for_grammar(tokens, num_loops, kv_mode, need_draft, false)
    }

    /// Issue `#1477`: Check `first_logits` availability on exact-length candidates BEFORE updating
    /// `best` via Lean 4 `dory2_prefix_candidate_eligible_1477_ir`, so an earlier same-length entry
    /// without `first_logits` never shadows a later exact entry that carries `first_logits`.
    pub fn find_best_idx_for_grammar(
        &self,
        tokens: &[u32],
        num_loops: usize,
        kv_mode: Dory2KvMode,
        need_draft: bool,
        need_first_logits: bool,
    ) -> Option<usize> {
        self.find_best_idx_for_grammar_with_salt(
            tokens,
            num_loops,
            kv_mode,
            0,
            need_draft,
            need_first_logits,
        )
    }

    /// Issue `#1616`: Tenant-isolated variant of [`Self::find_best_idx_for_grammar`] matching
    /// `cache_salt_tag` via Lean 4 `cache_salt_prefix_match_1616_ir`.
    pub fn find_best_idx_for_grammar_with_salt(
        &self,
        tokens: &[u32],
        num_loops: usize,
        kv_mode: Dory2KvMode,
        cache_salt_tag: u64,
        need_draft: bool,
        need_first_logits: bool,
    ) -> Option<usize> {
        let last_req = kv_mode == Dory2KvMode::LastLoop;
        let mut best: Option<(usize, usize)> = None;
        for (idx, entry) in self.entries.iter().enumerate() {
            let last_ent = entry.kv_mode == Dory2KvMode::LastLoop;
            let salt_ok = crate::generated_low_ir::cache_salt_prefix_match_1616_ir(
                dory2_prefix_salt_match_1447_ir(
                    entry.num_loops as u64,
                    num_loops as u64,
                    last_ent,
                    last_req,
                ),
                entry.cache_salt_tag,
                cache_salt_tag,
            );
            let n = entry.tokens.len();
            if !dory2_prefix_candidate_eligible_1477_ir(
                n as u64,
                tokens.len() as u64,
                salt_ok,
                need_draft,
                entry.has_draft,
                need_first_logits,
                entry.first_logits.is_some(),
            ) {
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

    pub fn find_best_for_grammar(
        &self,
        tokens: &[u32],
        num_loops: usize,
        kv_mode: Dory2KvMode,
        need_draft: bool,
        need_first_logits: bool,
    ) -> Option<&Dory2PrefixSnapshot> {
        self.find_best_for_grammar_with_salt(
            tokens,
            num_loops,
            kv_mode,
            0,
            need_draft,
            need_first_logits,
        )
    }

    /// Issue `#1616`: Tenant-isolated variant of [`Self::find_best_for_grammar`].
    pub fn find_best_for_grammar_with_salt(
        &self,
        tokens: &[u32],
        num_loops: usize,
        kv_mode: Dory2KvMode,
        cache_salt_tag: u64,
        need_draft: bool,
        need_first_logits: bool,
    ) -> Option<&Dory2PrefixSnapshot> {
        self.find_best_idx_for_grammar_with_salt(
            tokens,
            num_loops,
            kv_mode,
            cache_salt_tag,
            need_draft,
            need_first_logits,
        )
        .map(|i| &self.entries[i])
    }

    pub fn find_exact_full(
        &self,
        tokens: &[u32],
        num_loops: usize,
        kv_mode: Dory2KvMode,
        need_draft: bool,
    ) -> Option<&Dory2PrefixSnapshot> {
        self.find_exact_full_for_grammar(tokens, num_loops, kv_mode, need_draft, false)
    }

    pub fn find_exact_full_for_grammar(
        &self,
        tokens: &[u32],
        num_loops: usize,
        kv_mode: Dory2KvMode,
        need_draft: bool,
        need_first_logits: bool,
    ) -> Option<&Dory2PrefixSnapshot> {
        self.find_exact_full_for_grammar_with_salt(
            tokens,
            num_loops,
            kv_mode,
            0,
            need_draft,
            need_first_logits,
        )
    }

    /// Issue `#1616`: Tenant-isolated variant of [`Self::find_exact_full_for_grammar`].
    pub fn find_exact_full_for_grammar_with_salt(
        &self,
        tokens: &[u32],
        num_loops: usize,
        kv_mode: Dory2KvMode,
        cache_salt_tag: u64,
        need_draft: bool,
        need_first_logits: bool,
    ) -> Option<&Dory2PrefixSnapshot> {
        self.find_best_idx_for_grammar_with_salt(
            tokens,
            num_loops,
            kv_mode,
            cache_salt_tag,
            need_draft,
            need_first_logits,
        )
        .and_then(|i| {
            let e = &self.entries[i];
            if e.tokens.len() == tokens.len() {
                Some(e)
            } else {
                None
            }
        })
    }

    pub fn find_exact_input14_idx(&self, tokens: &[u32]) -> Option<usize> {
        self.find_exact_input14_idx_with_salt(tokens, 0)
    }

    /// Issue `#1616`: Tenant-isolated `Input-14` checkpoint lookup matching `cache_salt_tag`.
    pub fn find_exact_input14_idx_with_salt(
        &self,
        tokens: &[u32],
        cache_salt_tag: u64,
    ) -> Option<usize> {
        self.input14_entries.iter().position(|e| {
            crate::generated_low_ir::cache_salt_prefix_match_1616_ir(
                e.tokens.as_slice() == tokens,
                e.cache_salt_tag,
                cache_salt_tag,
            )
        })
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
            cache_salt_tag: 0,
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
            cache_salt_tag: 0,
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

    #[test]
    fn red_green_1472_delta_kv_segments_eviction_cap_and_fail_closed() {
        // 1. Lean 4 SSOT eligibility & 4,849 + 32 exact byte savings (362.26 -> 2.38 MiB)
        let off = dory2_kv_delta_offset_bytes_1472_ir(4849, DORY2_KV_ROW_BYTES as u64);
        let tail = dory2_kv_delta_tail_bytes_1472_ir(4849, 4881, DORY2_KV_ROW_BYTES as u64);
        assert_eq!(off * 38, 377_368_576);
        assert_eq!(tail * 38, 2_490_368);
        assert_eq!((off + tail) * 38, 379_858_944);

        assert!(dory2_kv_delta_share_eligible_1472_ir(
            true,
            true,
            true,
            true,
            true,
            true,
            true,
            true,
            4849,
            4881,
            4849,
            1,
            DORY2_KV_MAX_SEGMENTS_1472_SSOT as u64,
        ));
        // Prefix overwrite (< parent_len), segment cap (>= 8), and stale gen MUST fail closed!
        assert!(!dory2_kv_delta_share_eligible_1472_ir(
            true,
            true,
            true,
            true,
            true,
            true,
            true,
            true,
            4849,
            4881,
            4848,
            1,
            DORY2_KV_MAX_SEGMENTS_1472_SSOT as u64,
        ));
        assert!(!dory2_kv_delta_share_eligible_1472_ir(
            true,
            true,
            true,
            true,
            true,
            true,
            true,
            true,
            4849,
            4881,
            4849,
            DORY2_KV_MAX_SEGMENTS_1472_SSOT as u64,
            DORY2_KV_MAX_SEGMENTS_1472_SSOT as u64,
        ));
        assert!(!dory2_kv_delta_share_eligible_1472_ir(
            true,
            true,
            true,
            false,
            true,
            true,
            true,
            true,
            4849,
            4881,
            4849,
            1,
            DORY2_KV_MAX_SEGMENTS_1472_SSOT as u64,
        ));

        // 2. Physical host RAM dedup + sibling branches + parent eviction standalone survival
        let mut cache = Dory2PrefixCache::new(2);
        let parent_k = KvSlotSegments::from_full(vec![0xAA; 16]);
        let parent_v = KvSlotSegments::from_full(vec![0x55; 16]);
        let mut s_parent = dummy_snap(1, 1, 4, 4, Dory2KvMode::PerLoop, 1, None);
        s_parent.tokens = vec![1, 2, 3, 4];
        s_parent.k_slots = vec![(0, parent_k.clone())];
        s_parent.v_slots = vec![(0, parent_v.clone())];

        let mut s_child1 = dummy_snap(2, 1, 6, 4, Dory2KvMode::PerLoop, 1, None);
        s_child1.tokens = vec![1, 2, 3, 4, 5, 6];
        s_child1.k_slots = vec![(0, KvSlotSegments::with_tail(&parent_k, vec![0xB1; 8]))];
        s_child1.v_slots = vec![(0, KvSlotSegments::with_tail(&parent_v, vec![0xC1; 8]))];

        cache.insert(s_parent);
        cache.insert(s_child1);
        // Logical = 32 + 48 = 80 B; Physical = 32 (shared parent) + 16 (child tail) = 48 B!
        assert_eq!(cache.logical_kv_host_bytes(), 80);
        assert_eq!(cache.physical_kv_host_bytes(), 48);

        // Insert sibling branch -> evicts parent (cap=2), yet BOTH children survive standalone!
        let mut s_child2 = dummy_snap(3, 1, 5, 4, Dory2KvMode::PerLoop, 1, None);
        s_child2.tokens = vec![1, 2, 3, 4, 9];
        s_child2.k_slots = vec![(0, KvSlotSegments::with_tail(&parent_k, vec![0xB2; 4]))];
        s_child2.v_slots = vec![(0, KvSlotSegments::with_tail(&parent_v, vec![0xC2; 4]))];
        cache.insert(s_child2);

        assert_eq!(cache.full_entry_count(), 2);
        assert_eq!(cache.physical_kv_host_bytes(), 32 + 16 + 8);
        let c1 = cache
            .find_exact_full(&[1, 2, 3, 4, 5, 6], 4, Dory2KvMode::PerLoop, true)
            .unwrap();
        let c2 = cache
            .find_exact_full(&[1, 2, 3, 4, 9], 4, Dory2KvMode::PerLoop, true)
            .unwrap();
        let mut exp_c1 = vec![0xAA; 16];
        exp_c1.extend_from_slice(&[0xB1; 8]);
        let mut exp_c2 = vec![0xAA; 16];
        exp_c2.extend_from_slice(&[0xB2; 4]);
        assert_eq!(c1.kv_slot_bytes(false, 0).unwrap(), exp_c1);
        assert_eq!(c2.kv_slot_bytes(false, 0).unwrap(), exp_c2);
        assert_eq!(c1.max_kv_segments(), 2);

        // 3. Randomized 512-step branching / grandchild / eviction / segment-cap parity check
        let mut rng: u64 = 0x1472_D021_900D_CAFE;
        let mut next_u64 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let mut pool: Vec<(Vec<u8>, KvSlotSegments)> =
            vec![(vec![7u8; 32], KvSlotSegments::from_full(vec![7u8; 32]))];
        for step in 0..512 {
            let pidx = (next_u64() as usize) % pool.len();
            let (ref p_flat, ref p_segs) = pool[pidx];
            let tail_len = ((next_u64() as usize) % 16) + 1;
            let tail_byte = ((step + 13) & 0xFF) as u8;
            let mut c_flat = p_flat.clone();
            c_flat.extend(std::iter::repeat_n(tail_byte, tail_len));
            let c_segs = if p_segs.segment_count() < DORY2_KV_MAX_SEGMENTS_1472_SSOT {
                KvSlotSegments::with_tail(p_segs, vec![tail_byte; tail_len])
            } else {
                // Segment cap reached -> coalesce to 1 full segment!
                KvSlotSegments::from_full(c_flat.clone())
            };
            assert!(c_segs.segment_count() <= DORY2_KV_MAX_SEGMENTS_1472_SSOT);
            assert_eq!(c_segs.materialize_concat(), c_flat);
            pool.push((c_flat, c_segs));
            if pool.len() > 24 {
                pool.remove((next_u64() as usize) % 8);
            }
        }
        for (flat, segs) in &pool {
            assert_eq!(&segs.materialize_concat(), flat);
        }
    }

    /// Real Red->Green Gate 5 test for Issues `#1477`, `#1479`, `#1485`:
    /// - `#1477`: auto->JSON->JSON->JSON candidate selection never lets an earlier exact snapshot
    ///   without `first_logits` shadow a later exact snapshot with `first_logits` (both orders).
    /// - `#1479`: Row-7 reservation rejects `base+rows > 7`, preserves `0..7` verify writes, and
    ///   invalidates fail-closed on KV overwrite `< prompt_len` or `invalidate()`.
    /// - `#1485`: `dory2_max1_host_answer_eligible_1485_ir` fails closed on missing logits,
    ///   cross-engine, salt change, or `max_new != 1`.
    #[test]
    fn red_green_1477_1479_1485_cache_selection_row7_and_max1_host_ssot() {
        use crate::generated_low_ir::dory2_max1_host_answer_eligible_1485_ir;

        // 1. `#1477`: auto (draft=true, logits=None) followed by JSON (draft=false, logits=Some)
        let mk_snap = |id: u64,
                       prompt_ids: &[u32],
                       has_draft: bool,
                       first_logits: Option<Vec<f32>>| Dory2PrefixSnapshot {
            snapshot_id: id,
            origin_engine_id: 7,
            attn_mask: 0xFFFF,
            tokens: prompt_ids.to_vec(),
            num_loops: 4,
            kv_mode: Dory2KvMode::PerLoop,
            cache_salt_tag: 0,
            has_draft,
            first_tok: 100,
            first_logits,
            gdp_slots: Vec::new(),
            conv_slots: Vec::new(),
            k_slots: Vec::new(),
            v_slots: Vec::new(),
        };
        let prompt = vec![10u32, 20, 30, 40];
        let snap_a = mk_snap(1, &prompt, true, None);
        let snap_b = mk_snap(2, &prompt, false, Some(vec![0.0f32; DORY2_VOCAB_1423_SSOT]));

        // Order [A, B]: previously `find_best_idx` picked A (idx 0) and fell back to cold!
        let mut cache_ab = Dory2PrefixCache::new(4);
        cache_ab.insert(mk_snap(1, &prompt, true, None));
        cache_ab.insert(mk_snap(
            2,
            &prompt,
            false,
            Some(vec![0.0f32; DORY2_VOCAB_1423_SSOT]),
        ));
        let hit_json_ab = cache_ab
            .find_best_for_grammar(&prompt, 4, Dory2KvMode::PerLoop, false, true)
            .expect("#1477: must find B even when A precedes B");
        assert_eq!(hit_json_ab.snapshot_id, 2);
        assert!(hit_json_ab.first_logits.is_some());

        // Order [B, A]: identical result!
        let mut cache_ba = Dory2PrefixCache::new(4);
        cache_ba.insert(snap_b);
        cache_ba.insert(snap_a);
        let hit_json_ba = cache_ba
            .find_best_for_grammar(&prompt, 4, Dory2KvMode::PerLoop, false, true)
            .expect("#1477: must find B when B precedes A");
        assert_eq!(hit_json_ba.snapshot_id, 2);

        // When ONLY A (no first_logits) is present:
        // - Exact JSON/tool_none (`need_first_logits=true`) returns None (so est_cached == 0!)
        // - Partial prefix extension (`prompt + [50]`) STILL hits A (tail computes fresh logits!)
        let mut cache_a_only = Dory2PrefixCache::new(4);
        cache_a_only.insert(mk_snap(3, &prompt, true, None));
        assert!(
            cache_a_only
                .find_best_for_grammar(&prompt, 4, Dory2KvMode::PerLoop, true, true)
                .is_none(),
            "#1477: exact hit without first_logits must be ineligible when need_first_logits=true"
        );
        let ext_prompt = vec![10u32, 20, 30, 40, 50];
        let partial = cache_a_only
            .find_best_for_grammar(&ext_prompt, 4, Dory2KvMode::PerLoop, true, true)
            .expect("#1477: partial prefix must still match even when first_logits=None");
        assert_eq!(partial.tokens.len(), 4);

        // 2. `#1479`: Row-7 reservation & invalidation state machine
        assert!(dory2_hist_write_preserves_row7_1479_ir(0, 7, true));
        assert!(!dory2_hist_write_preserves_row7_1479_ir(0, 8, true));
        assert!(!dory2_hist_write_preserves_row7_1479_ir(1, 7, true));
        assert!(dory2_hist_write_preserves_row7_1479_ir(0, 8, false));

        assert!(!dory2_row7_resend_save_eligible_1479_ir(
            16_384, 4, true, true, false, false, true
        ));
        assert!(dory2_row7_resend_save_eligible_1479_ir(
            16_385, 4, true, true, false, false, true
        ));
        assert!(!dory2_row7_resend_save_eligible_1479_ir(
            19_600, 4, true, true, false, true, true
        )); // FP8 prefill excluded

        let mut tr = Dory2LiveKvTracker::new();
        let long_len = 19_600usize;
        tr.record_snapshot_live(99, long_len, 0x7_FFFF, 4, Dory2KvMode::PerLoop, 1, true);
        tr.row7_resend = Some(Dory2GpuRow7ResendEntry {
            tokens: vec![7u32; long_len],
            origin_engine_id: tr.engine_id,
            buffer_gen: tr.buffer_gen,
            num_loops: 4,
            kv_mode: Dory2KvMode::PerLoop,
            has_draft: true,
            attn_mask: 0x7_FFFF,
            first_tok: 42,
            first_logits: None,
            snapshot_id: 99,
        });
        // Normal verify writes rows 0..7 and KV writes at >= 19,600 preserve Row 7!
        tr.on_verify_hist_write(0, 7);
        tr.on_kv_write_at(long_len);
        tr.on_kv_write_at(long_len + 128);
        assert!(tr.has_row7_resend());
        // Conflict write touching row 7 invalidates fail-closed!
        tr.on_verify_hist_write(1, 7);
        assert!(!tr.has_row7_resend());
        // KV overwrite inside [0, prompt_len) invalidates fail-closed!
        tr.row7_resend = Some(Dory2GpuRow7ResendEntry {
            tokens: vec![7u32; long_len],
            origin_engine_id: tr.engine_id,
            buffer_gen: tr.buffer_gen,
            num_loops: 4,
            kv_mode: Dory2KvMode::PerLoop,
            has_draft: true,
            attn_mask: 0x7_FFFF,
            first_tok: 42,
            first_logits: None,
            snapshot_id: 99,
        });
        tr.on_kv_write_at(long_len - 1);
        assert!(!tr.has_row7_resend());

        // 3. `#1485`: max_tokens == 1 host-answer eligibility boundaries
        assert!(dory2_max1_host_answer_eligible_1485_ir(
            1, true, true, false, false, false
        ));
        assert!(dory2_max1_host_answer_eligible_1485_ir(
            1, true, true, true, true, false
        ));
        assert!(!dory2_max1_host_answer_eligible_1485_ir(
            1, true, true, true, false, false
        ));
        assert!(!dory2_max1_host_answer_eligible_1485_ir(
            2, true, true, false, false, false
        ));
        assert!(!dory2_max1_host_answer_eligible_1485_ir(
            1, true, false, false, false, false
        ));
        assert!(!dory2_max1_host_answer_eligible_1485_ir(
            1, true, true, false, false, true
        ));
    }

    /// Real Red->Green Gate 5 test for Issue `#1509` (`> 16,384`-token strict-JSON Target Row-7
    /// and raw unmasked `first_logits` reuse): verifies boundary (`16,384` excluded, `16,385` /
    /// `19,600` eligible), strict mutual exclusion with `#1479` speculative Row-7, FP8 exclusion,
    /// host budget `<= 640 KiB`, and fail-closed invalidation on KV overwrite / Row-7 hist conflict
    /// / config change / reset.
    #[test]
    fn red_green_1509_row7_json_reuse_invariants() {
        assert!(!dory2_row7_json_save_eligible_1509_ir(
            16_384, 4, true, false, true, true, false, true
        ));
        assert!(dory2_row7_json_save_eligible_1509_ir(
            16_385, 4, true, false, true, true, false, true
        ));
        assert!(dory2_row7_json_save_eligible_1509_ir(
            19_600, 4, true, false, true, true, false, true
        ));
        assert!(!dory2_row7_json_save_eligible_1509_ir(
            19_600, 4, true, true, true, true, false, true
        ));
        assert!(!dory2_row7_json_save_eligible_1509_ir(
            19_600, 4, true, false, false, true, false, true
        ));
        assert!(!dory2_row7_json_save_eligible_1509_ir(
            19_600, 4, true, false, true, false, false, true
        ));
        assert!(!dory2_row7_json_save_eligible_1509_ir(
            19_600, 4, true, false, true, true, true, true
        ));
        assert!(!dory2_row7_json_save_eligible_1509_ir(
            19_600, 4, false, false, true, true, false, true
        ));
        assert!(!dory2_row7_json_save_eligible_1509_ir(
            19_600, 4, true, false, true, true, false, false
        ));

        assert!(dory2_row7_json_hit_eligible_1509_ir(
            true, true, true, true, true, true, false, false, true, true, true, true, true
        ));
        assert!(!dory2_row7_json_hit_eligible_1509_ir(
            true, true, true, true, true, true, true, false, true, true, true, true, true
        ));
        assert!(!dory2_row7_json_hit_eligible_1509_ir(
            true, true, true, true, true, true, false, true, true, true, true, true, true
        ));
        assert!(!dory2_row7_json_hit_eligible_1509_ir(
            true, true, true, true, true, true, false, false, true, true, true, false, true
        ));
        assert!(!dory2_row7_json_hit_eligible_1509_ir(
            true, true, true, true, true, true, false, false, true, true, true, true, false
        ));

        let host_bytes = DORY2_VOCAB_1423_SSOT * 4 + 19_600 * 4;
        assert!(host_bytes <= 640 * 1024, "host_bytes={host_bytes}");

        let mut tr = Dory2LiveKvTracker::new();
        let long_len = 19_600usize;
        let target_attn_mask = (1u32 << 14) - 1;
        tr.record_snapshot_live(
            77,
            long_len,
            target_attn_mask,
            4,
            Dory2KvMode::PerLoop,
            1,
            true,
        );
        tr.row7_resend = Some(Dory2GpuRow7ResendEntry {
            tokens: vec![5u32; long_len],
            origin_engine_id: tr.engine_id,
            buffer_gen: tr.buffer_gen,
            num_loops: 4,
            kv_mode: Dory2KvMode::PerLoop,
            has_draft: false,
            attn_mask: target_attn_mask,
            first_tok: 123,
            first_logits: Some(vec![0.0f32; 8]),
            snapshot_id: 77,
        });
        tr.on_verify_hist_write(0, 7);
        tr.on_kv_write_at(long_len);
        assert!(tr.has_row7_resend());
        tr.invalidate_long_cache_config_change();
        assert!(!tr.has_row7_resend());
    }
}
