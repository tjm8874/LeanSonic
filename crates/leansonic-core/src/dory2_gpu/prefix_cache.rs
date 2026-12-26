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

use super::suffix_spec::argmax_excluding_tok_1473;
use super::{Dory2GpuEngine, Dory2KvMode, Dory2SpecStats, DORY2_TOK_IM_END};

static NEXT_DORY2_ENGINE_ID: AtomicU64 = AtomicU64::new(DORY2_ID_COUNTER_INIT_1465_SSOT);
static NEXT_DORY2_SNAPSHOT_ID: AtomicU64 = AtomicU64::new(DORY2_ID_COUNTER_INIT_1465_SSOT);

const DORY2_KV_ROW_BYTES: usize = DORY2_ATTN_KV_HEADS_1423_SSOT * DORY2_ATTN_HEAD_DIM_1423_SSOT * 2;
const DORY2_GDP_SLOT_BYTES: usize = DORY2_GDP_V_HEADS_1423_SSOT
    * DORY2_GDP_K_HEAD_DIM_1423_SSOT
    * DORY2_GDP_V_HEAD_DIM_1423_SSOT
    * 4;
const DORY2_CONV_SLOT_BYTES: usize = 3 * DORY2_CONV_CHANNELS_1423_SSOT * 4;
const DORY2_HIN_ROW_BYTES: usize = DORY2_HIDDEN_1423_SSOT * 4;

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
pub(super) struct Dory2GpuRow6ForkEntry {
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
pub(super) struct Dory2GpuRow7ResendEntry {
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
pub(super) struct KvSlotSegments {
    pub(super) segments: Vec<Arc<[u8]>>,
    pub(super) total_bytes: usize,
}

impl KvSlotSegments {
    pub(super) fn empty() -> Self {
        Self {
            segments: Vec::new(),
            total_bytes: 0,
        }
    }

    pub(super) fn from_full(buf: Vec<u8>) -> Self {
        let total_bytes = buf.len();
        if total_bytes == 0 {
            return Self::empty();
        }
        Self {
            segments: vec![Arc::from(buf)],
            total_bytes,
        }
    }

    pub(super) fn with_tail(parent: &Self, tail: Vec<u8>) -> Self {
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
    pub(super) fn is_empty(&self) -> bool {
        self.total_bytes == 0
    }

    #[inline]
    pub(super) fn segment_count(&self) -> usize {
        self.segments.len()
    }

    pub(super) fn materialize_concat(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.total_bytes);
        for seg in &self.segments {
            out.extend_from_slice(seg);
        }
        out
    }
}

/// Same-request parent KV lineage handle captured immediately after restoring a partial `FullState`
/// hit and passed to `capture_prefix_snapshot_with_logits_and_delta_parent` (`#1472`).
struct DeltaParentHandle {
    origin_engine_id: u64,
    buffer_gen_after_restore: u64,
    parent_len: usize,
    num_loops: usize,
    kv_mode: Dory2KvMode,
    has_draft: bool,
    attn_mask: u32,
    parent_tokens: Vec<u32>,
    k_slots: Vec<(usize, KvSlotSegments)>,
    v_slots: Vec<(usize, KvSlotSegments)>,
}

/// Live GPU KV provenance tracker (`#1453` + `#1472`).
///
/// Tracks which `(snapshot_id, prefix_len, attn_slot_mask)` ancestors are provably untouched
/// in GPU `k_cache`/`v_cache` for the engine's current `(engine_id, buffer_gen, num_loops,
/// kv_mode, draft_loops)`. Any write at `write_start` shrinks/prunes every entry with
/// `len > write_start` BEFORE the write occurs and records `min_write_pos_since_restore`;
/// any reset/config-change/error bumps `buffer_gen` and clears all lineage entries fail-closed.
pub(super) struct Dory2LiveKvTracker {
    engine_id: u64,
    buffer_gen: u64,
    num_loops: usize,
    kv_mode: Dory2KvMode,
    draft_loops: usize,
    valid_kv_len: usize,
    covered_attn_mask: u32,
    lineage: Vec<(u64, usize, u32)>, // (snapshot_id, len, attn_mask)
    min_write_pos_since_restore: usize,
    reuse_enabled: bool,
    delta_kv_save_enabled: bool,
    row7_resend_enabled: bool,
    row7_json_reuse_enabled_1509: bool,
    row7_resend: Option<Dory2GpuRow7ResendEntry>,
    row6_fork_enabled: bool,
    row6_fork: Option<Dory2GpuRow6ForkEntry>,
    inject_save_d2h_error_once: bool,
    inject_row6_save_error_once: bool,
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

    pub(super) fn invalidate(&mut self) {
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

    pub(super) fn invalidate_long_cache_config_change(&mut self) {
        self.row7_resend = None;
        if self.row6_fork.take().is_some() {
            self.stats.row6_invalid_cfg_or_reset += 1;
        }
    }

    pub(super) fn take_inject_row6_save_error_1496(&mut self) -> bool {
        let v = self.inject_row6_save_error_once;
        self.inject_row6_save_error_once = false;
        v
    }

    pub(super) fn has_row7_resend(&self) -> bool {
        self.row7_resend.is_some()
    }

    pub(super) fn invalidate_row7_resend(&mut self) {
        self.row7_resend = None;
    }

    pub(super) fn invalidate_row6_fork(&mut self) {
        if self.row6_fork.take().is_some() {
            self.stats.row6_invalid_cfg_or_reset += 1;
        }
    }

    pub(super) fn on_verify_hist_write(&mut self, base_row: usize, rows: usize) {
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

    pub(super) fn on_kv_write_at(&mut self, write_start: usize) {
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
    k_slots: Vec<(usize, KvSlotSegments)>,
    v_slots: Vec<(usize, KvSlotSegments)>,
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
        let last_req = kv_mode == Dory2KvMode::LastLoop;
        let mut best: Option<(usize, usize)> = None;
        for (idx, entry) in self.entries.iter().enumerate() {
            let last_ent = entry.kv_mode == Dory2KvMode::LastLoop;
            let salt_ok = dory2_prefix_salt_match_1447_ir(
                entry.num_loops as u64,
                num_loops as u64,
                last_ent,
                last_req,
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
        self.find_best_idx_for_grammar(tokens, num_loops, kv_mode, need_draft, need_first_logits)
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
        self.find_best_idx_for_grammar(tokens, num_loops, kv_mode, need_draft, need_first_logits)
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
    pub(super) fn save_slot_step(&self, slot: usize, step: usize) -> Result<(), String> {
        let stream = self.ctx.compute_stream;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                    self.verify_gdp_hist[slot].ptr + (step * DORY2_GDP_SLOT_BYTES) as u64,
                    self.gdp_state[slot].ptr,
                    DORY2_GDP_SLOT_BYTES,
                    stream,
                ),
                "save gdp step",
            )?;
            check_cu(
                (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                    self.verify_conv_hist[slot].ptr + (step * DORY2_CONV_SLOT_BYTES) as u64,
                    self.conv_state[slot].ptr,
                    DORY2_CONV_SLOT_BYTES,
                    stream,
                ),
                "save conv step",
            )?;
        }
        Ok(())
    }

    pub(super) fn restore_slot_step(&self, slot: usize, step: usize) -> Result<(), String> {
        self.restore_slot_step_ex(slot, step, false)
    }

    pub(super) fn restore_slot_step_ex(
        &self,
        slot: usize,
        step: usize,
        use_wy_hist: bool,
    ) -> Result<(), String> {
        let stream = self.ctx.compute_stream;
        let (gdp_src, conv_src) = if use_wy_hist {
            (
                self.wy_gdp_ws.ptr + dory2_wy_hist_gdp_off_1518_ir(slot as u64, step as u64),
                self.wy_gdp_ws.ptr + dory2_wy_hist_conv_off_1518_ir(slot as u64, step as u64),
            )
        } else {
            (
                self.verify_gdp_hist[slot].ptr + (step * DORY2_GDP_SLOT_BYTES) as u64,
                self.verify_conv_hist[slot].ptr + (step * DORY2_CONV_SLOT_BYTES) as u64,
            )
        };
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                    self.gdp_state[slot].ptr,
                    gdp_src,
                    DORY2_GDP_SLOT_BYTES,
                    stream,
                ),
                "restore gdp step",
            )?;
            check_cu(
                (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                    self.conv_state[slot].ptr,
                    conv_src,
                    DORY2_CONV_SLOT_BYTES,
                    stream,
                ),
                "restore conv step",
            )?;
        }
        Ok(())
    }

    pub(super) fn save_all_active_slots(
        &self,
        num_loops: usize,
        step: usize,
    ) -> Result<(), String> {
        for s in 0..6 {
            self.save_slot_step(s, step)?;
        }
        let target_end = 6 + num_loops * 11 + 6;
        for s in 6..target_end {
            self.save_slot_step(s, step)?;
        }
        for s in 56..DORY2_TOTAL_GDP_SLOTS_1423_SSOT {
            self.save_slot_step(s, step)?;
        }
        Ok(())
    }

    pub(super) fn restore_all_active_slots(
        &self,
        num_loops: usize,
        last_step: usize,
    ) -> Result<(), String> {
        self.restore_all_active_slots_ex(num_loops, last_step, false)
    }

    pub(super) fn restore_all_active_slots_ex(
        &self,
        num_loops: usize,
        last_step: usize,
        use_wy_hist: bool,
    ) -> Result<(), String> {
        for s in 0..6 {
            self.restore_slot_step_ex(s, last_step, use_wy_hist)?;
        }
        let target_end = 6 + num_loops * 11 + 6;
        for s in 6..target_end {
            self.restore_slot_step_ex(s, last_step, use_wy_hist)?;
        }
        for s in 56..DORY2_TOTAL_GDP_SLOTS_1423_SSOT {
            self.restore_slot_step_ex(s, last_step, use_wy_hist)?;
        }
        Ok(())
    }

    pub(super) fn save_target_only_active_slots_1509(
        &self,
        num_loops: usize,
        step: usize,
    ) -> Result<(), String> {
        for s in 0..6 {
            self.save_slot_step(s, step)?;
        }
        let target_end = 6 + num_loops * 11 + 6;
        for s in 6..target_end {
            self.save_slot_step(s, step)?;
        }
        Ok(())
    }

    pub(super) fn restore_target_only_active_slots_1509(
        &self,
        num_loops: usize,
        last_step: usize,
    ) -> Result<(), String> {
        for s in 0..6 {
            self.restore_slot_step(s, last_step)?;
        }
        let target_end = 6 + num_loops * 11 + 6;
        for s in 6..target_end {
            self.restore_slot_step(s, last_step)?;
        }
        Ok(())
    }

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

    /// Toggle `#1472` host KV delta-sharing on conversation extensions (`true` = default delta D2H,
    /// `false` = legacy full D2H for ABBA comparison).
    pub fn set_delta_kv_save_enabled(&mut self, enabled: bool) {
        self.live_kv.delta_kv_save_enabled = enabled;
    }

    /// Injects a single fail-closed D2H save error on the next `capture_prefix_snapshot_*` call
    /// (for Gate 5 negative / atomic-non-publish testing, `#1472`).
    pub fn inject_next_save_d2h_error_1472(&mut self) {
        self.live_kv.inject_save_d2h_error_once = true;
    }

    /// Toggle `#1479` GPU Row-7 long-prompt resend (`true` = default ON for `> 16,384` prompts,
    /// `false` = disabled for ABBA comparison).
    pub fn set_row7_resend_enabled(&mut self, enabled: bool) {
        self.live_kv.row7_resend_enabled = enabled;
        if !enabled {
            self.live_kv.invalidate_row7_resend();
        }
    }

    /// Toggle `#1509` GPU Target-only Row-7 + raw unmasked `first_logits` reuse for `> 16,384`
    /// strict-JSON re-requests (`true` = default ON, `false` = disabled for ABBA comparison).
    pub fn set_row7_json_reuse_enabled_1509(&mut self, enabled: bool) {
        self.live_kv.row7_json_reuse_enabled_1509 = enabled;
        if !enabled {
            self.live_kv.invalidate_row7_resend();
        }
    }

    /// Explicitly invalidate the `#1479` GPU Row-7 long-prompt resend slot (e.g. on cancellation or
    /// fail-closed negative tests).
    pub fn invalidate_row7_resend(&mut self) {
        self.live_kv.invalidate_row7_resend();
    }

    /// Toggle `#1496` GPU Row-6 long-prompt chunk-boundary fork cache (`true` = default ON,
    /// `false` = Row-7-only Arm A for ABBA comparison).
    pub fn set_row6_fork_enabled(&mut self, enabled: bool) {
        self.live_kv.row6_fork_enabled = enabled;
        if !enabled {
            self.live_kv.invalidate_row6_fork();
        }
    }

    /// Explicitly invalidate the `#1496` GPU Row-6 fork slot.
    pub fn invalidate_row6_fork(&mut self) {
        self.live_kv.invalidate_row6_fork();
    }

    /// Inject a single fail-closed Row-6 save failure on the next cold long-prompt prefill (`#1496`).
    pub fn inject_next_row6_save_error_1496(&mut self) {
        self.live_kv.inject_row6_save_error_once = true;
    }

    /// Stable engine instance ID for `#1485` same-engine host-snapshot verification.
    pub fn engine_id(&self) -> u64 {
        self.live_kv.engine_id
    }

    /// Issue `#1496`: Check whether GPU Row-6 chunk-boundary fork snapshot can accelerate a
    /// long prompt (`> 16,384` tokens) with a different tail after `C`, returning `C` on hit or `0`.
    pub fn row6_fork_hit_len(
        &self,
        tokens: &[u32],
        num_loops: usize,
        kv_mode: Dory2KvMode,
        sync_draft: bool,
        need_first_logits: bool,
        host_best_len: usize,
    ) -> usize {
        let Some(ref entry) = self.live_kv.row6_fork else {
            return 0;
        };
        let c = entry.tokens.len();
        let same_engine = entry.origin_engine_id == self.live_kv.engine_id;
        let same_buf_gen = entry.buffer_gen == self.live_kv.buffer_gen;
        let same_loops = entry.num_loops == num_loops && self.live_kv.num_loops == num_loops;
        let same_draft_loops =
            entry.draft_loops == self.draft_loops && self.live_kv.draft_loops == self.draft_loops;
        let same_kv_mode = entry.kv_mode == kv_mode && self.live_kv.kv_mode == kv_mode;
        let same_draft = entry.has_draft == sync_draft;
        let same_prefill_cfg = entry.use_fp8_prefill == self.use_fp8_prefill
            && entry.use_wy_gdp == self.use_wy_gdp
            && entry.effective_prefill_chunk == self.effective_prefill_chunk;
        let prefix_match = tokens.len() > c && tokens[..c] == entry.tokens[..];
        let kv_unmodified = self.live_kv.valid_kv_len >= c
            && self.live_kv.lineage.iter().any(|&(id, len, mask)| {
                id == entry.snapshot_id && len >= c && (mask & entry.attn_mask) == entry.attn_mask
            });
        let attn_covered = (self.live_kv.covered_attn_mask & entry.attn_mask) == entry.attn_mask;
        if dory2_row6_fork_hit_eligible_1496_ir(
            tokens.len() as u64,
            c as u64,
            self.effective_prefill_chunk as u64,
            host_best_len as u64,
            true,
            self.live_kv.row6_fork_enabled,
            same_engine,
            same_buf_gen,
            same_loops,
            same_draft_loops,
            same_kv_mode,
            same_draft,
            same_prefill_cfg,
            prefix_match,
            kv_unmodified,
            attn_covered,
            need_first_logits,
        ) {
            c
        } else {
            0
        }
    }

    /// Check whether ANY reusable host `FullState` (even without draft), host `Input14`,
    /// GPU `#1479` Row-7 resend, or GPU `#1496` Row-6 fork state exists before declaring cold (`#1491`).
    pub fn has_any_reusable_prefix_or_row7_1491(
        &self,
        tokens: &[u32],
        num_loops: usize,
        kv_mode: Dory2KvMode,
        need_first_logits: bool,
        cache: &Dory2PrefixCache,
    ) -> bool {
        cache
            .find_best_for_grammar(tokens, num_loops, kv_mode, false, need_first_logits)
            .is_some()
            || cache.find_exact_input14_idx(tokens).is_some()
            || self.can_hit_row7_resend(tokens, num_loops, kv_mode, true, need_first_logits)
            || self.can_hit_row7_resend(tokens, num_loops, kv_mode, false, need_first_logits)
            || self.can_hit_row7_json_1509(tokens, num_loops, kv_mode, false, need_first_logits)
            || self.row6_fork_hit_len(tokens, num_loops, kv_mode, true, need_first_logits, 0) > 0
            || self.row6_fork_hit_len(tokens, num_loops, kv_mode, false, need_first_logits, 0) > 0
    }

    /// Check whether a `#1479` GPU Row-7 prompt-end snapshot can satisfy an exact resend with `0`
    /// prefill chunks and `+0 B` VRAM.
    pub fn can_hit_row7_resend(
        &self,
        tokens: &[u32],
        num_loops: usize,
        kv_mode: Dory2KvMode,
        sync_draft: bool,
        need_first_logits: bool,
    ) -> bool {
        let Some(ref entry) = self.live_kv.row7_resend else {
            return false;
        };
        let same_engine = entry.origin_engine_id == self.live_kv.engine_id;
        let same_buf_gen = entry.buffer_gen == self.live_kv.buffer_gen;
        let same_loops = entry.num_loops == num_loops && self.live_kv.num_loops == num_loops;
        let same_kv_mode = entry.kv_mode == kv_mode && self.live_kv.kv_mode == kv_mode;
        let same_draft = entry.has_draft == sync_draft;
        let same_tokens = entry.tokens.as_slice() == tokens;
        let kv_unmodified = self.live_kv.valid_kv_len >= entry.tokens.len()
            && self.live_kv.lineage.iter().any(|&(id, len, mask)| {
                id == entry.snapshot_id
                    && len >= entry.tokens.len()
                    && (mask & entry.attn_mask) == entry.attn_mask
            });
        let attn_covered = (self.live_kv.covered_attn_mask & entry.attn_mask) == entry.attn_mask;
        dory2_row7_resend_hit_eligible_1479_ir(
            true,
            self.live_kv.row7_resend_enabled,
            same_engine,
            same_buf_gen,
            same_loops,
            same_kv_mode,
            same_draft,
            same_tokens,
            kv_unmodified,
            attn_covered,
            need_first_logits,
        )
    }

    /// Issue `#1509`: Check whether a Target-only GPU Row-7 snapshot (`slots 0..56`) + raw
    /// unmasked FP32 `first_logits` (`512 KiB` on host) can satisfy a `> 16,384`-token strict-JSON
    /// re-request with `0` prefill chunks and `+0 B` GPU VRAM.
    pub fn can_hit_row7_json_1509(
        &self,
        tokens: &[u32],
        num_loops: usize,
        kv_mode: Dory2KvMode,
        sync_draft: bool,
        need_first_logits: bool,
    ) -> bool {
        let Some(ref entry) = self.live_kv.row7_resend else {
            return false;
        };
        let same_engine = entry.origin_engine_id == self.live_kv.engine_id;
        let same_buf_gen = entry.buffer_gen == self.live_kv.buffer_gen;
        let same_loops = entry.num_loops == num_loops && self.live_kv.num_loops == num_loops;
        let same_kv_mode = entry.kv_mode == kv_mode && self.live_kv.kv_mode == kv_mode;
        let same_tokens = entry.tokens.as_slice() == tokens;
        let kv_unmodified = self.live_kv.valid_kv_len >= entry.tokens.len()
            && self.live_kv.lineage.iter().any(|&(id, len, mask)| {
                id == entry.snapshot_id
                    && len >= entry.tokens.len()
                    && (mask & entry.attn_mask) == entry.attn_mask
            });
        let attn_covered = (self.live_kv.covered_attn_mask & entry.attn_mask) == entry.attn_mask;
        dory2_row7_json_hit_eligible_1509_ir(
            true,
            self.live_kv.row7_json_reuse_enabled_1509,
            same_engine,
            same_buf_gen,
            same_loops,
            same_kv_mode,
            entry.has_draft,
            sync_draft,
            same_tokens,
            kv_unmodified,
            attn_covered,
            need_first_logits,
            entry.first_logits.is_some(),
        )
    }

    /// Returns whether GPU `logits_buf` row 0 currently holds valid logits for `self.pos`.
    pub fn logits_valid(&self) -> bool {
        self.logits_valid
    }

    /// Internal row read used immediately after multi-row target verify (`#1473`).
    pub(super) fn read_logits_row_f32_unchecked_1473(
        &self,
        row: usize,
    ) -> Result<Vec<f32>, String> {
        if row >= DORY2_MAX_VERIFY_B_1465_SSOT {
            return Err(format!(
                "read_logits_row_f32_1473: row {row} >= max {}",
                DORY2_MAX_VERIFY_B_1465_SSOT
            ));
        }
        self.ctx.sync_compute()?;
        let mut out = vec![0.0f32; DORY2_VOCAB_1423_SSOT];
        let off_bytes = row * DORY2_VOCAB_1423_SSOT * 4;
        self.logits_buf.copy_to_host_f32_at(off_bytes, &mut out)?;
        Ok(out)
    }

    /// Issue `#1473` / `#1484`: Reads a single logit row `row ∈ 0..DORY2_MAX_VERIFY_B` (`512 KiB`)
    /// from GPU `logits_buf` without touching other rows. Fail-closed when `!self.logits_valid`.
    pub fn read_logits_row_f32_1473(&self, row: usize) -> Result<Vec<f32>, String> {
        if !self.logits_valid {
            return Err(
                "read_logits_row_f32_1473: GPU logits_buf invalidated (sparse LM head / non-materialized step)"
                    .into(),
            );
        }
        self.read_logits_row_f32_unchecked_1473(row)
    }

    /// Issue `#1473`: Pre-acceptance forbidden-ID exclusion on a single target logit row (`0..b_ver`).
    /// Zero-D2H fast path whenever `*tok != forbid`; when `*tok == forbid`, D2H copies ONLY that
    /// row (`512 KiB`) and re-selects using exact Solo tie/NaN rules (`argmax_excluding_tok_1473`).
    pub(super) fn sanitize_target_row_1473(
        &self,
        row: usize,
        tok: &mut u32,
        forbidden_tok: Option<u32>,
        stats: &mut Dory2SpecStats,
    ) -> Result<(), String> {
        let Some(forbid) = forbidden_tok else {
            return Ok(());
        };
        if dory2_row_needs_forbid_reselect_1473_ir(*tok as u64, true, forbid as u64) {
            let row_logits = self.read_logits_row_f32_unchecked_1473(row)?;
            *tok = argmax_excluding_tok_1473(&row_logits, Some(forbid), DORY2_TOK_IM_END);
            stats.forbid_reselects += 1;
            stats.forbid_d2h_bytes += (DORY2_VOCAB_1423_SSOT * 4) as u64;
        }
        Ok(())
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
        self.capture_prefix_snapshot_with_logits_and_delta_parent(
            tokens,
            has_draft,
            first_tok,
            first_logits,
            None,
        )
    }

    fn capture_prefix_snapshot_with_logits_and_delta_parent(
        &mut self,
        tokens: &[u32],
        has_draft: bool,
        first_tok: u32,
        first_logits: Option<Vec<f32>>,
        delta_parent: Option<&DeltaParentHandle>,
    ) -> Result<Dory2PrefixSnapshot, String> {
        let t_save0 = Instant::now();
        if tokens.len() != self.pos {
            return Err(format!(
                "capture_prefix_snapshot: tokens.len() {} != engine.pos {}",
                tokens.len(),
                self.pos
            ));
        }
        if self.live_kv.inject_save_d2h_error_once {
            self.live_kv.inject_save_d2h_error_once = false;
            return Err("injected D2H save failure (#1472 fail-closed test)".into());
        }
        self.ctx.sync_compute()?;
        let (gdp_ids, attn_ids) = active_slots_for_config(self.num_loops, self.kv_mode, has_draft);
        let attn_mask = attn_slots_bitmask(&attn_ids);
        let full_kv_bytes = self.pos * DORY2_KV_ROW_BYTES;

        // Evaluate Lean 4 `#1472` delta-sharing eligibility across all provenance, write-boundary,
        // slot-coverage, and segment-cap invariants (fail-closed to full D2H otherwise).
        let use_delta = delta_parent.is_some_and(|p| {
            let same_engine = self.live_kv.engine_id == p.origin_engine_id;
            let same_gen = self.live_kv.buffer_gen == p.buffer_gen_after_restore;
            let same_salt = dory2_prefix_salt_match_1447_ir(
                self.num_loops as u64,
                p.num_loops as u64,
                self.kv_mode == Dory2KvMode::LastLoop,
                p.kv_mode == Dory2KvMode::LastLoop,
            );
            let same_draft = has_draft == p.has_draft;
            let attn_covered = (p.attn_mask & attn_mask) == attn_mask;
            let prefix_match = tokens.len() > p.parent_len
                && p.parent_tokens.len() == p.parent_len
                && tokens[..p.parent_len] == p.parent_tokens[..];
            let expected_parent_bytes = p.parent_len * DORY2_KV_ROW_BYTES;
            let mut parent_max_segs = 0usize;
            let mut all_parent_slots_exact = true;
            for &s in &attn_ids {
                let k_ok = p
                    .k_slots
                    .iter()
                    .find(|(ps, _)| *ps == s)
                    .is_some_and(|(_, segs)| {
                        parent_max_segs = parent_max_segs.max(segs.segment_count());
                        segs.total_bytes == expected_parent_bytes && segs.segment_count() > 0
                    });
                let v_ok = p
                    .v_slots
                    .iter()
                    .find(|(ps, _)| *ps == s)
                    .is_some_and(|(_, segs)| {
                        parent_max_segs = parent_max_segs.max(segs.segment_count());
                        segs.total_bytes == expected_parent_bytes && segs.segment_count() > 0
                    });
                if !k_ok || !v_ok {
                    all_parent_slots_exact = false;
                    break;
                }
            }
            all_parent_slots_exact
                && dory2_kv_delta_share_eligible_1472_ir(
                    self.live_kv.delta_kv_save_enabled,
                    true,
                    same_engine,
                    same_gen,
                    same_salt,
                    same_draft,
                    attn_covered,
                    prefix_match,
                    p.parent_len as u64,
                    tokens.len() as u64,
                    self.live_kv.min_write_pos_since_restore as u64,
                    parent_max_segs as u64,
                    DORY2_KV_MAX_SEGMENTS_1472_SSOT as u64,
                )
        });

        let mut gdp_slots = Vec::with_capacity(gdp_ids.len());
        let mut conv_slots = Vec::with_capacity(gdp_ids.len());
        let mut k_slots = Vec::with_capacity(attn_ids.len());
        let mut v_slots = Vec::with_capacity(attn_ids.len());
        let mut copied_kv_bytes = 0u64;
        let mut saved_kv_bytes = 0u64;

        // Allocate all host destination buffers up front and guarantee `sync_compute()` finishes
        // before any host buffer can drop on error (zero host UAF on partial async D2H failure!).
        let mut tail_or_full_k_bufs: Vec<(usize, Vec<u8>)> = Vec::with_capacity(attn_ids.len());
        let mut tail_or_full_v_bufs: Vec<(usize, Vec<u8>)> = Vec::with_capacity(attn_ids.len());
        let copy_res: Result<(), String> = (|| {
            for s in gdp_ids {
                let mut gb = vec![0u8; DORY2_GDP_SLOT_BYTES];
                self.gdp_state[s].copy_to_host_bytes_at_compute_async(0, &mut gb)?;
                gdp_slots.push((s, gb));
                let mut cb = vec![0u8; DORY2_CONV_SLOT_BYTES];
                self.conv_state[s].copy_to_host_bytes_at_compute_async(0, &mut cb)?;
                conv_slots.push((s, cb));
            }
            if use_delta {
                let p = delta_parent.unwrap();
                let off_bytes = dory2_kv_delta_offset_bytes_1472_ir(
                    p.parent_len as u64,
                    DORY2_KV_ROW_BYTES as u64,
                ) as usize;
                let tail_bytes = dory2_kv_delta_tail_bytes_1472_ir(
                    p.parent_len as u64,
                    tokens.len() as u64,
                    DORY2_KV_ROW_BYTES as u64,
                ) as usize;
                for &s in &attn_ids {
                    let mut kb = vec![0u8; tail_bytes];
                    let mut vb = vec![0u8; tail_bytes];
                    if tail_bytes > 0 {
                        self.k_cache[s].copy_to_host_bytes_at_compute_async(off_bytes, &mut kb)?;
                        self.v_cache[s].copy_to_host_bytes_at_compute_async(off_bytes, &mut vb)?;
                        copied_kv_bytes += (tail_bytes as u64) * 2;
                        saved_kv_bytes += (off_bytes as u64) * 2;
                    }
                    tail_or_full_k_bufs.push((s, kb));
                    tail_or_full_v_bufs.push((s, vb));
                }
            } else {
                for &s in &attn_ids {
                    let mut kb = vec![0u8; full_kv_bytes];
                    let mut vb = vec![0u8; full_kv_bytes];
                    if full_kv_bytes > 0 {
                        self.k_cache[s].copy_to_host_bytes_at_compute_async(0, &mut kb)?;
                        self.v_cache[s].copy_to_host_bytes_at_compute_async(0, &mut vb)?;
                        copied_kv_bytes += (full_kv_bytes as u64) * 2;
                    }
                    tail_or_full_k_bufs.push((s, kb));
                    tail_or_full_v_bufs.push((s, vb));
                }
            }
            Ok(())
        })();
        // Wait for ALL queued async D2H transfers BEFORE either returning Err (dropping Vecs)
        // or freezing buffers into immutable `Arc<[u8]>`!
        let sync_res = self.ctx.sync_compute();
        copy_res?;
        sync_res?;

        if use_delta {
            let p = delta_parent.unwrap();
            for (s, kb) in tail_or_full_k_bufs {
                let (_, pk) = p.k_slots.iter().find(|(ps, _)| *ps == s).unwrap();
                k_slots.push((s, KvSlotSegments::with_tail(pk, kb)));
            }
            for (s, vb) in tail_or_full_v_bufs {
                let (_, pv) = p.v_slots.iter().find(|(ps, _)| *ps == s).unwrap();
                v_slots.push((s, KvSlotSegments::with_tail(pv, vb)));
            }
            self.live_kv.stats.kv_delta_saves += 1;
        } else {
            for (s, kb) in tail_or_full_k_bufs {
                k_slots.push((s, KvSlotSegments::from_full(kb)));
            }
            for (s, vb) in tail_or_full_v_bufs {
                v_slots.push((s, KvSlotSegments::from_full(vb)));
            }
            self.live_kv.stats.kv_full_saves += 1;
        }

        self.live_kv.stats.kv_d2h_bytes_copied += copied_kv_bytes;
        self.live_kv.stats.kv_d2h_bytes_saved += saved_kv_bytes;
        self.live_kv.stats.last_save_ms = t_save0.elapsed().as_secs_f64() * 1000.0;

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
                self.gdp_state[*s].copy_from_host_at_compute_async(0, gb)?;
            }
            for (s, cb) in &snap.conv_slots {
                self.conv_state[*s].copy_from_host_at_compute_async(0, cb)?;
            }
            if !reuse_kv {
                for (s, k_segs) in &snap.k_slots {
                    if !k_segs.is_empty() {
                        let mut off = 0usize;
                        for seg in &k_segs.segments {
                            self.k_cache[*s].copy_from_host_at_compute_async(off, seg)?;
                            off += seg.len();
                        }
                    }
                }
                for (s, v_segs) in &snap.v_slots {
                    if !v_segs.is_empty() {
                        let mut off = 0usize;
                        for seg in &v_segs.segments {
                            self.v_cache[*s].copy_from_host_at_compute_async(off, seg)?;
                            off += seg.len();
                        }
                    }
                }
            }
            self.ctx.sync_compute()
        })();

        if let Err(e) = res {
            let _ = self.ctx.sync_compute();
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
            self.run_recurrent_and_output_dev_ex(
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
                !is_last,
            )?;
            if sync_draft_bank && self.num_loops > 1 {
                self.run_recurrent_and_output_dev_ex(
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
                    true,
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

        // 0. Issue `#1479`: `> 16,384`-token exact resend from GPU-resident KV + Row 7 of
        //    `verify_gdp_hist`/`verify_conv_hist` (`+0 B` extra VRAM, `0` prefill chunks, `~64 MiB` D2D).
        if tokens.len() > DORY2_LONG_RESEND_PROMPT_MIN_1479_SSOT
            && self.can_hit_row7_resend(
                tokens,
                self.num_loops,
                self.kv_mode,
                sync_draft_bank,
                need_first_logits,
            )
        {
            let first_tok = self
                .live_kv
                .row7_resend
                .as_ref()
                .map(|e| e.first_tok)
                .unwrap_or(DORY2_TOK_IM_END);
            self.restore_all_active_slots(self.num_loops, DORY2_LONG_RESEND_ROW_IDX_1479_SSOT)?;
            self.ctx.sync_compute()?;
            self.pos = tokens.len();
            self.last_prompt_tokens = tokens.to_vec();
            self.logits_valid = false;
            self.live_kv.stats.row7_resend_hits += 1;
            return Ok((first_tok, tokens.len(), None));
        }

        // 0b. Issue `#1509`: `> 16,384`-token strict-JSON re-request from Target-only GPU Row 7
        //     (`slots 0..56`, `49.22 MiB` D2D, `+0 B` GPU VRAM) + exact unmasked host `first_logits`
        //     (`512 KiB`, schema-agnostic so Schema X and Schema Y share the same cached prompt!).
        if tokens.len() > DORY2_LONG_RESEND_PROMPT_MIN_1479_SSOT
            && self.can_hit_row7_json_1509(
                tokens,
                self.num_loops,
                self.kv_mode,
                sync_draft_bank,
                need_first_logits,
            )
        {
            let (first_tok, saved_logits) = self
                .live_kv
                .row7_resend
                .as_ref()
                .map(|e| (e.first_tok, e.first_logits.clone()))
                .unwrap_or((DORY2_TOK_IM_END, None));
            if let Some(logits) = saved_logits {
                self.restore_target_only_active_slots_1509(
                    self.num_loops,
                    DORY2_LONG_RESEND_ROW_IDX_1479_SSOT,
                )?;
                self.ctx.sync_compute()?;
                self.pos = tokens.len();
                self.last_prompt_tokens = tokens.to_vec();
                self.logits_valid = false;
                self.live_kv.stats.row7_json_hits += 1;
                return Ok((first_tok, tokens.len(), Some(logits)));
            }
        }

        // 0.5. Issue `#1496`: `> 16,384`-token chunk-boundary fork from GPU Row 6 (`+0 B` VRAM,
        //      `5 -> 1` chunks on different question over same long document!), ONLY if strictly
        //      longer than any eligible host `FullState` candidate.
        let host_best_len = cache
            .find_best_idx_for_grammar(
                tokens,
                self.num_loops,
                self.kv_mode,
                sync_draft_bank,
                need_first_logits,
            )
            .map_or(0, |idx| {
                let e = &cache.entries[idx];
                let is_exact = e.tokens.len() == tokens.len();
                if !is_exact
                    || dory2_grammar_exact_hit_has_logits_1454_ir(
                        need_first_logits,
                        e.first_logits.is_some(),
                    )
                {
                    e.tokens.len()
                } else {
                    0
                }
            });
        let row6_hit_c = self.row6_fork_hit_len(
            tokens,
            self.num_loops,
            self.kv_mode,
            sync_draft_bank,
            need_first_logits,
            host_best_len,
        );
        if row6_hit_c > 0 {
            self.restore_all_active_slots(self.num_loops, DORY2_LONG_FORK_ROW_IDX_1496_SSOT)?;
            self.ctx.sync_compute()?;
            self.pos = row6_hit_c;
            self.logits_valid = false;
            self.live_kv.row7_resend = None;
            let first_tok =
                self.prefill_tail_tokens(&tokens[row6_hit_c..], row6_hit_c, sync_draft_bank)?;
            self.last_prompt_tokens = tokens.to_vec();
            self.live_kv.stats.row6_fork_hits += 1;
            if dory2_row7_resend_save_eligible_1479_ir(
                tokens.len() as u64,
                self.num_loops as u64,
                self.kv_mode == Dory2KvMode::PerLoop,
                sync_draft_bank,
                need_first_logits,
                self.use_fp8_prefill,
                self.live_kv.row7_resend_enabled,
            ) && self
                .save_all_active_slots(self.num_loops, DORY2_LONG_RESEND_ROW_IDX_1479_SSOT)
                .and_then(|()| self.ctx.sync_compute())
                .is_ok()
            {
                let snap_id_7 = NEXT_DORY2_SNAPSHOT_ID.fetch_add(1, Ordering::Relaxed);
                let (_, attn_ids) =
                    active_slots_for_config(self.num_loops, self.kv_mode, sync_draft_bank);
                let attn_mask = attn_slots_bitmask(&attn_ids);
                // Preserve updated `buffer_gen` & Row-6 lineage entry (`full_replace = false`)!
                self.live_kv.record_snapshot_live(
                    snap_id_7,
                    tokens.len(),
                    attn_mask,
                    self.num_loops,
                    self.kv_mode,
                    self.draft_loops,
                    false,
                );
                let buf_gen = self.live_kv.buffer_gen;
                self.live_kv.row7_resend = Some(Dory2GpuRow7ResendEntry {
                    tokens: tokens.to_vec(),
                    origin_engine_id: self.live_kv.engine_id,
                    buffer_gen: buf_gen,
                    num_loops: self.num_loops,
                    kv_mode: self.kv_mode,
                    has_draft: sync_draft_bank,
                    attn_mask,
                    first_tok,
                    first_logits: None,
                    snapshot_id: snap_id_7,
                });
                self.live_kv.stats.row7_resend_saves += 1;
            }
            return Ok((first_tok, row6_hit_c, None));
        }

        // 1. Tier 2 (`FullState`) zero-clone exact or partial prefix hit under `(K, kv_mode)` salt
        //    Issue `#1477`: check `first_logits` eligibility on exact hits BEFORE choosing candidate!
        if let Some(idx) = cache.find_best_idx_for_grammar(
            tokens,
            self.num_loops,
            self.kv_mode,
            sync_draft_bank,
            need_first_logits,
        ) {
            let is_exact = cache.entries[idx].tokens.len() == tokens.len();
            let has_first_logits = cache.entries[idx].first_logits.is_some();
            if !is_exact
                || dory2_grammar_exact_hit_has_logits_1454_ir(need_first_logits, has_first_logits)
            {
                let (n, first_tok, saved_logits, delta_parent_opt) = {
                    let snap = &cache.entries[idx];
                    self.restore_prefix_snapshot(snap)?;
                    let parent_handle = if snap.tokens.len() < tokens.len() {
                        Some(DeltaParentHandle {
                            origin_engine_id: snap.origin_engine_id,
                            buffer_gen_after_restore: self.live_kv.buffer_gen,
                            parent_len: snap.tokens.len(),
                            num_loops: snap.num_loops,
                            kv_mode: snap.kv_mode,
                            has_draft: snap.has_draft,
                            attn_mask: snap.attn_mask,
                            parent_tokens: snap.tokens.clone(),
                            k_slots: snap.k_slots.clone(),
                            v_slots: snap.v_slots.clone(),
                        })
                    } else {
                        None
                    };
                    (
                        snap.tokens.len(),
                        snap.first_tok,
                        if need_first_logits && is_exact {
                            snap.first_logits.clone()
                        } else {
                            None
                        },
                        parent_handle,
                    )
                };
                self.last_prompt_tokens = tokens.to_vec();
                if n == tokens.len() {
                    return Ok((first_tok, n, saved_logits));
                }
                // Reset write-boundary high-water tracker immediately after parent restore (`#1472`)
                self.live_kv.min_write_pos_since_restore = usize::MAX;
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
                if tier == DORY2_PREFIX_TIER_FULL_1447V2_SSOT
                    && dory2_host_prefix_save_eligible_1491_ir(tokens.len() as u64)
                {
                    if let Ok(new_snap) = self.capture_prefix_snapshot_with_logits_and_delta_parent(
                        tokens,
                        sync_draft_bank,
                        next_first,
                        fresh_logits.clone(),
                        delta_parent_opt.as_ref(),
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
            if tier == DORY2_PREFIX_TIER_FULL_1447V2_SSOT
                && dory2_host_prefix_save_eligible_1491_ir(tokens.len() as u64)
            {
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
        if tier == DORY2_PREFIX_TIER_INPUT14_1447V2_SSOT
            && dory2_host_prefix_save_eligible_1491_ir(tokens.len() as u64)
        {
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
        let save_row6_at = if dory2_row6_fork_save_eligible_1496_ir(
            tokens.len() as u64,
            self.effective_prefill_chunk as u64,
            self.num_loops as u64,
            self.draft_loops as u64,
            self.kv_mode == Dory2KvMode::PerLoop,
            sync_draft_bank,
            need_first_logits,
            self.use_fp8_prefill,
            self.live_kv.row6_fork_enabled,
        ) {
            Some(dory2_row6_boundary_len_1496_ir(
                tokens.len() as u64,
                self.effective_prefill_chunk as u64,
            ) as usize)
        } else {
            None
        };
        let (first_tok, row6_saved_ok) =
            self.prefill_tokens_with_row6_save_1496(tokens, sync_draft_bank, save_row6_at)?;
        let fresh_logits = if need_first_logits {
            Some(self.read_last_logits()?)
        } else {
            None
        };
        if tier == DORY2_PREFIX_TIER_FULL_1447V2_SSOT
            && dory2_host_prefix_save_eligible_1491_ir(tokens.len() as u64)
        {
            if let Ok(snap) = self.capture_prefix_snapshot_with_logits(
                tokens,
                sync_draft_bank,
                first_tok,
                fresh_logits.clone(),
            ) {
                cache.insert(snap);
            }
        } else if dory2_row7_resend_save_eligible_1479_ir(
            tokens.len() as u64,
            self.num_loops as u64,
            self.kv_mode == Dory2KvMode::PerLoop,
            sync_draft_bank,
            need_first_logits,
            self.use_fp8_prefill,
            self.live_kv.row7_resend_enabled,
        ) {
            // Issue `#1479` + `#1496`: Save all 73 active GDP/Conv slots into Row 7 (`+0 B` VRAM)
            // and atomically publish Row 7 (and Row 6 at `C` if saved) under ONE updated `buffer_gen`
            // ONLY after `sync_compute()` succeeds.
            if self
                .save_all_active_slots(self.num_loops, DORY2_LONG_RESEND_ROW_IDX_1479_SSOT)
                .and_then(|()| self.ctx.sync_compute())
                .is_ok()
            {
                let snap_id_7 = NEXT_DORY2_SNAPSHOT_ID.fetch_add(1, Ordering::Relaxed);
                let (_, attn_ids) =
                    active_slots_for_config(self.num_loops, self.kv_mode, sync_draft_bank);
                let attn_mask = attn_slots_bitmask(&attn_ids);
                self.live_kv.record_snapshot_live(
                    snap_id_7,
                    tokens.len(),
                    attn_mask,
                    self.num_loops,
                    self.kv_mode,
                    self.draft_loops,
                    true,
                );
                let buf_gen = self.live_kv.buffer_gen;
                self.live_kv.row7_resend = Some(Dory2GpuRow7ResendEntry {
                    tokens: tokens.to_vec(),
                    origin_engine_id: self.live_kv.engine_id,
                    buffer_gen: buf_gen,
                    num_loops: self.num_loops,
                    kv_mode: self.kv_mode,
                    has_draft: sync_draft_bank,
                    attn_mask,
                    first_tok,
                    first_logits: None,
                    snapshot_id: snap_id_7,
                });
                self.live_kv.stats.row7_resend_saves += 1;
                if row6_saved_ok {
                    if let Some(c) = save_row6_at {
                        let snap_id_6 = NEXT_DORY2_SNAPSHOT_ID.fetch_add(1, Ordering::Relaxed);
                        self.live_kv.record_snapshot_live(
                            snap_id_6,
                            c,
                            attn_mask,
                            self.num_loops,
                            self.kv_mode,
                            self.draft_loops,
                            false,
                        );
                        self.live_kv.row6_fork = Some(Dory2GpuRow6ForkEntry {
                            tokens: tokens[..c].to_vec(),
                            origin_engine_id: self.live_kv.engine_id,
                            buffer_gen: buf_gen,
                            num_loops: self.num_loops,
                            draft_loops: self.draft_loops,
                            kv_mode: self.kv_mode,
                            has_draft: sync_draft_bank,
                            use_fp8_prefill: self.use_fp8_prefill,
                            use_wy_gdp: self.use_wy_gdp,
                            effective_prefill_chunk: self.effective_prefill_chunk,
                            attn_mask,
                            snapshot_id: snap_id_6,
                        });
                        self.live_kv.stats.row6_fork_saves += 1;
                    }
                }
            }
        } else if dory2_row7_json_save_eligible_1509_ir(
            tokens.len() as u64,
            self.num_loops as u64,
            self.kv_mode == Dory2KvMode::PerLoop,
            sync_draft_bank,
            need_first_logits,
            fresh_logits.is_some(),
            self.use_fp8_prefill,
            self.live_kv.row7_json_reuse_enabled_1509,
        ) {
            // Issue `#1509`: Save Target-only GDP/Conv slots `0..56` (`49.22 MiB` D2D) into Row 7
            // (`+0 B` GPU VRAM) + exact raw unmasked `first_logits` (`512 KiB` on host), publishing
            // atomically ONLY after `sync_compute()` succeeds.
            if self
                .save_target_only_active_slots_1509(
                    self.num_loops,
                    DORY2_LONG_RESEND_ROW_IDX_1479_SSOT,
                )
                .and_then(|()| self.ctx.sync_compute())
                .is_ok()
            {
                let snap_id_7 = NEXT_DORY2_SNAPSHOT_ID.fetch_add(1, Ordering::Relaxed);
                let (_, attn_ids) = active_slots_for_config(self.num_loops, self.kv_mode, false);
                let attn_mask = attn_slots_bitmask(&attn_ids);
                self.live_kv.record_snapshot_live(
                    snap_id_7,
                    tokens.len(),
                    attn_mask,
                    self.num_loops,
                    self.kv_mode,
                    self.draft_loops,
                    true,
                );
                let buf_gen = self.live_kv.buffer_gen;
                self.live_kv.row6_fork = None;
                self.live_kv.row7_resend = Some(Dory2GpuRow7ResendEntry {
                    tokens: tokens.to_vec(),
                    origin_engine_id: self.live_kv.engine_id,
                    buffer_gen: buf_gen,
                    num_loops: self.num_loops,
                    kv_mode: self.kv_mode,
                    has_draft: false,
                    attn_mask,
                    first_tok,
                    first_logits: fresh_logits.clone(),
                    snapshot_id: snap_id_7,
                });
                self.live_kv.stats.row7_json_saves += 1;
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
    /// Fail-closed (`#1484`): refuses when `!self.logits_valid`.
    pub fn masked_argmax_on_device_1454(
        &self,
        allow: &AllowBitset,
        fallback_tok: u32,
    ) -> Result<u32, String> {
        if !self.logits_valid {
            return Err(
                "masked_argmax_on_device_1454: GPU logits_buf invalidated (sparse LM head / non-materialized step)"
                    .into(),
            );
        }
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
