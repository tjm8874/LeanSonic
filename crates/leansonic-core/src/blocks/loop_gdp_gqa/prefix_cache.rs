//! `LoopGdpGqaEngine` prefix-cache CUDA hooks delegating tiered snapshot state to `crate::prefix_park_tiered` (`#1527` Phase 2).
#![allow(unused_imports)]
use super::{Dory2SpecStats, LoopGdpGqaEngine, DORY2_TOK_IM_END};
use crate::copy_drafter::dory_suffix::argmax_excluding_tok_1473;
use crate::cuda_ffi::{check_cu, CUdeviceptr, CapturedGraphExec};
use crate::generated_low_ir::*;
use crate::generated_spec::*;
use crate::grammar::AllowBitset;
pub use crate::prefix_park_tiered::*;
use core::ffi::c_void;
use std::collections::HashSet;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Instant;

impl LoopGdpGqaEngine {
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

    /// Issue `#1685`: Reads a single materialized target/verify logit row `0..DORY2_MAX_VERIFY_B`
    /// on demand when a `ScriptGuard` disallowed candidate hit requires masked reselection.
    pub fn read_verify_row_logits_1685(&self, row: usize) -> Result<Vec<f32>, String> {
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
            cache_salt_tag: 0,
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
            cache_salt_tag: 0,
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
        self.prefill_with_prefix_cache_for_grammar_with_salt(
            tokens,
            sync_draft_bank,
            need_first_logits,
            0,
            cache,
        )
    }

    /// Issue `#1616`: Tenant-isolated variant of [`Self::prefill_with_prefix_cache_for_grammar`].
    /// Restricts `FullState` and `Input14Boundary` lookup to entries matching `cache_salt_tag`
    /// and stamps all newly saved snapshots/checkpoints with `cache_salt_tag`.
    pub fn prefill_with_prefix_cache_for_grammar_with_salt(
        &mut self,
        tokens: &[u32],
        sync_draft_bank: bool,
        need_first_logits: bool,
        cache_salt_tag: u64,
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
            .find_best_idx_for_grammar_with_salt(
                tokens,
                self.num_loops,
                self.kv_mode,
                cache_salt_tag,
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
        if let Some(idx) = cache.find_best_idx_for_grammar_with_salt(
            tokens,
            self.num_loops,
            self.kv_mode,
            cache_salt_tag,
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
                    if let Ok(mut new_snap) = self
                        .capture_prefix_snapshot_with_logits_and_delta_parent(
                            tokens,
                            sync_draft_bank,
                            next_first,
                            fresh_logits.clone(),
                            delta_parent_opt.as_ref(),
                        )
                    {
                        new_snap.cache_salt_tag = cache_salt_tag;
                        cache.insert(new_snap);
                    }
                }
                return Ok((next_first, n, fresh_logits));
            }
            // Exact `FullState` hit had `first_logits == None` while caller requires exact logits:
            // fail closed and fall through to Input14 or cold prefill so logits are guaranteed fresh.
        }

        // 2. Tier 1 (`Input14Boundary`) cross-loop / memory-bounded exact hit (`0-ULP`!)
        if let Some(i14_idx) = cache.find_exact_input14_idx_with_salt(tokens, cache_salt_tag) {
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
                if let Ok(mut snap) = self.capture_prefix_snapshot_with_logits(
                    tokens,
                    sync_draft_bank,
                    first_tok,
                    fresh_logits.clone(),
                ) {
                    snap.cache_salt_tag = cache_salt_tag;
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
            let mut ckpt = self.capture_input14_checkpoint(tokens)?;
            ckpt.cache_salt_tag = cache_salt_tag;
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
            if let Ok(mut snap) = self.capture_prefix_snapshot_with_logits(
                tokens,
                sync_draft_bank,
                first_tok,
                fresh_logits.clone(),
            ) {
                snap.cache_salt_tag = cache_salt_tag;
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
