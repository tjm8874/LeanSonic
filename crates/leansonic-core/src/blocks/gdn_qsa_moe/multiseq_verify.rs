//! `Qwen4-35B-A3B` Multi-Slot (`C = 1..=32`) Batched DFlash2 Speculative Verify (`#531`).
use core::ffi::c_void;

use crate::cuda_ffi::{
    check_cu, CUdeviceptr, CUevent, CUstream, DeviceBuf, CU_EVENT_DISABLE_TIMING,
    CU_STREAM_NON_BLOCKING,
};

use super::*;
use crate::generated_low_ir as low_ir;

/// Read-Only Zero-Copy Multi-Slot Shared Prefix state (`Issue #770`, `pc=6` parity).
///
/// Positions `[0 .. prefix_len)` of QSA KV (`k_cache`, `v_cache`, `k_scales`, `v_scales`) and
/// finalized `idx_block_k[0 .. prefix_len / 4)` are stored ONCE in `owner_slot` and read by all
/// attached slots in `attached_mask` (`100%` L2 cache hit, `0 B` KV duplication). Slot-private
/// writes strictly target `pos >= prefix_len`, preserving `100% 0-ULP` bit-exact parity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Q4SharedPrefixState {
    pub owner_slot: usize,
    pub prefix_len: usize,
    pub ref_count: usize,
    pub attached_mask: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PrefixDetachAction {
    NotAttached,
    DetachedKeepOwner,
    PromoteOwner {
        old_owner: usize,
        new_owner: usize,
        prefix_len: usize,
    },
    ReleasedAll,
}

impl Q4SharedPrefixState {
    pub(crate) fn new(owner_slot: usize, prefix_len: usize, slots: &[usize]) -> Option<Self> {
        if !low_ir::ms_shared_prefix_init_ok_1115_ir(
            prefix_len as u64,
            slots.len() as u64,
            owner_slot as u64,
        ) {
            return None;
        }
        let mut mask = 0u64;
        let mut has_owner = false;
        for &s in slots {
            if !low_ir::ms_shared_prefix_slot_valid_1115_ir(s as u64) {
                return None;
            }
            mask |= 1u64 << s;
            if low_ir::ms_eq_u64_1403_ir(s as u64, owner_slot as u64) {
                has_owner = true;
            }
        }
        let rc = mask.count_ones() as usize;
        if !low_ir::ms_shared_prefix_final_ok_1115_ir(has_owner, rc as u64) {
            return None;
        }
        Some(Self {
            owner_slot,
            prefix_len,
            ref_count: rc,
            attached_mask: mask,
        })
    }

    #[inline]
    pub(crate) fn is_attached(&self, slot: usize) -> bool {
        low_ir::ms_shared_prefix_is_attached_1115_ir(slot as u64, self.attached_mask)
    }

    #[inline]
    pub(crate) fn applies_to_slots(&self, slots: &[usize]) -> bool {
        let all_attached = slots.iter().all(|&s| self.is_attached(s));
        low_ir::ms_shared_prefix_applies_1115_ir(
            self.prefix_len as u64,
            slots.len() as u64,
            all_attached,
        )
    }

    /// Returns `Some(owner_slot)` iff `reset_mask` covers EVERY currently attached slot
    /// (`(self.attached_mask & !reset_mask) == 0`) including `owner_slot`, so detaching
    /// non-owners before `owner_slot` releases the old prefix with zero QSA KV promotions (`#883`).
    #[inline]
    pub(crate) fn full_replace_old_owner(&self, reset_mask: u64) -> Option<usize> {
        if low_ir::ms_shared_prefix_full_replace_ok_1115_ir(
            self.attached_mask,
            reset_mask,
            self.owner_slot as u64,
        ) {
            Some(self.owner_slot)
        } else {
            None
        }
    }

    pub(crate) fn detach(&mut self, slot: usize) -> PrefixDetachAction {
        let attached = self.is_attached(slot);
        let rc_after = if attached {
            self.attached_mask &= !(1u64 << slot);
            self.ref_count = self.attached_mask.count_ones() as usize;
            self.ref_count
        } else {
            self.ref_count
        };
        match low_ir::ms_shared_prefix_detach_action_1115_ir(
            attached,
            rc_after as u64,
            slot == self.owner_slot,
        ) {
            0 => PrefixDetachAction::NotAttached,
            1 => PrefixDetachAction::ReleasedAll,
            2 => {
                let new_owner = self.attached_mask.trailing_zeros() as usize;
                let old_owner = self.owner_slot;
                self.owner_slot = new_owner;
                PrefixDetachAction::PromoteOwner {
                    old_owner,
                    new_owner,
                    prefix_len: self.prefix_len,
                }
            }
            _ => PrefixDetachAction::DetachedKeepOwner,
        }
    }
}

pub(crate) fn async_gdn_commit_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("LEANSONIC_ASYNC_GDN_COMMIT")
            .map(|v| !matches!(v.as_str(), "0" | "false" | "FALSE" | "off" | "OFF"))
            .unwrap_or(true)
    })
}

pub(crate) fn gdn_commit_persist_ctas(_c: usize) -> u32 {
    static OVERRIDE: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    let ov = *OVERRIDE.get_or_init(|| {
        std::env::var("LEANSONIC_GDN_COMMIT_CTAS")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
    });
    ov.unwrap_or(low_ir::ms_gdn_commit_default_ctas_1115_ir() as u32)
}

impl Qwen4GpuEngine {
    /// Returns `(owner_slot, prefix_len)` when every slot in `slots` is attached to the active
    /// Read-Only shared prefix (`Issue #770`).
    #[inline]
    pub(crate) fn shared_prefix_for_slots(&self, slots: &[usize]) -> Option<(usize, usize)> {
        self.shared_prefix
            .as_ref()
            .filter(|sp| sp.applies_to_slots(slots))
            .map(|sp| (sp.owner_slot, sp.prefix_len))
    }

    /// Active Read-Only shared prefix length (`0` when inactive).
    #[inline]
    pub fn active_shared_prefix_len(&self) -> usize {
        self.shared_prefix.as_ref().map_or(0, |sp| sp.prefix_len)
    }

    /// Returns device pointers `(k_cache, v_cache, k_scales, v_scales, idx_block_k)` for QSA layer
    /// index `qi` (`0..10`) of `owner_slot`.
    pub(crate) fn qsa_prefix_ptrs(
        &self,
        owner_slot: usize,
        qi: usize,
    ) -> (
        CUdeviceptr,
        CUdeviceptr,
        CUdeviceptr,
        CUdeviceptr,
        CUdeviceptr,
    ) {
        if !low_ir::ms_slot_is_extra_1115_ir(owner_slot as u64) {
            let mut cur_qi = 0usize;
            for layer in &self.layers {
                if let AttnLayerGpu::Qsa {
                    k_cache,
                    v_cache,
                    k_scales,
                    v_scales,
                    idx_block_k,
                    ..
                } = &layer.attn
                {
                    if low_ir::ms_eq_u64_1403_ir(cur_qi as u64, qi as u64) {
                        return (
                            k_cache.ptr,
                            v_cache.ptr,
                            k_scales.as_ref().map_or(0, |b| b.ptr),
                            v_scales.as_ref().map_or(0, |b| b.ptr),
                            idx_block_k.ptr,
                        );
                    }
                    cur_qi += 1;
                }
            }
            (0, 0, 0, 0, 0)
        } else {
            let st = &self.extra_slots[owner_slot - 1];
            (
                st.qsa_k[qi].ptr,
                st.qsa_v[qi].ptr,
                st.qsa_ks[qi].as_ref().map_or(0, |b| b.ptr),
                st.qsa_vs[qi].as_ref().map_or(0, |b| b.ptr),
                st.qsa_idx_blk[qi].ptr,
            )
        }
    }

    /// Copies QSA prefix KV (`0..prefix_len`) and finalized `idx_block_k` (`0..prefix_len/4`)
    /// from `src_slot` to `dst_slot` via async GPU D2D (ensuring VMM COW RW backing first).
    pub(crate) fn copy_slot_qsa_prefix_d2d(
        &mut self,
        src_slot: usize,
        dst_slot: usize,
        prefix_len: usize,
    ) -> Result<(), String> {
        if !low_ir::ms_shared_prefix_copy_needed_1403_ir(
            src_slot as u64,
            dst_slot as u64,
            prefix_len as u64,
        ) {
            return Ok(());
        }
        self.ensure_slot_kv_rw(dst_slot, 0, prefix_len)?;
        let kv_slice_bytes =
            prefix_len * (low_ir::ms_kv_row_bytes_1115_ir(self.kv_mode as u64) as usize);
        let sc_slice_bytes =
            prefix_len * (low_ir::ms_kv_scale_row_bytes_1115_ir(self.kv_mode as u64) as usize);
        let blk_slice_bytes =
            (prefix_len / 4) * crate::generated_spec::MS_Q4_IDX_BLOCK_BYTES_1403_SSOT;
        let qsa_count = self
            .layers
            .iter()
            .filter(|l| matches!(l.attn, AttnLayerGpu::Qsa { .. }))
            .count();
        let mut qi = 0usize;
        while low_ir::ms_lt_u64_1403_ir(qi as u64, qsa_count as u64) {
            let (sk, sv, sks, svs, sib) = self.qsa_prefix_ptrs(src_slot, qi);
            let (dk, dv, dks, dvs, dib) = self.qsa_prefix_ptrs(dst_slot, qi);
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                        dk,
                        sk,
                        kv_slice_bytes,
                        self.ctx.compute_stream,
                    ),
                    "DtoD(qsa_prefix_k)",
                )?;
                check_cu(
                    (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                        dv,
                        sv,
                        kv_slice_bytes,
                        self.ctx.compute_stream,
                    ),
                    "DtoD(qsa_prefix_v)",
                )?;
                if low_ir::ms_kv_copy_ptrs_valid_1403_ir(sc_slice_bytes as u64, sks, dks) {
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                            dks,
                            sks,
                            sc_slice_bytes,
                            self.ctx.compute_stream,
                        ),
                        "DtoD(qsa_prefix_ks)",
                    )?;
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                            dvs,
                            svs,
                            sc_slice_bytes,
                            self.ctx.compute_stream,
                        ),
                        "DtoD(qsa_prefix_vs)",
                    )?;
                }
                if low_ir::ms_count_pos_1403_ir(blk_slice_bytes as u64) {
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                            dib,
                            sib,
                            blk_slice_bytes,
                            self.ctx.compute_stream,
                        ),
                        "DtoD(qsa_prefix_ibk)",
                    )?;
                }
            }
            qi += 1;
        }
        Ok(())
    }

    /// Detaches `slot` from the active Read-Only shared prefix (called before wiping/reusing `slot`).
    /// If `slot` was `owner_slot` while other slots remain attached (`ref_count > 0`), safely
    /// promotes the lowest remaining attached slot by copying `[0..prefix_len)` QSA KV via async
    /// GPU D2D BEFORE returning (refcount safety invariant).
    pub(crate) fn detach_slot_shared_prefix(&mut self, slot: usize) -> Result<(), String> {
        let action = match self.shared_prefix.as_mut() {
            Some(sp) => sp.detach(slot),
            None => return Ok(()),
        };
        match action {
            PrefixDetachAction::NotAttached | PrefixDetachAction::DetachedKeepOwner => Ok(()),
            PrefixDetachAction::ReleasedAll => {
                self.shared_prefix = None;
                Ok(())
            }
            PrefixDetachAction::PromoteOwner {
                old_owner,
                new_owner,
                prefix_len,
            } => {
                self.copy_slot_qsa_prefix_d2d(old_owner, new_owner, prefix_len)?;
                self.ctx.sync_compute()?;
                Ok(())
            }
        }
    }

    /// Materializes `[0..prefix_len)` QSA KV into `slot` and detaches it when a non-owner attached
    /// slot enters a single-slot fallback path (`spec_decode_slot`, `spec_decode_slot_solo`,
    /// `prefill_slot_chunk`), guaranteeing `0-ULP` correctness on solo tails.
    pub(crate) fn materialize_and_detach_slot_shared_prefix(
        &mut self,
        slot: usize,
    ) -> Result<(), String> {
        let info = self.shared_prefix.as_ref().and_then(|sp| {
            if sp.is_attached(slot) && !low_ir::ms_eq_u64_1403_ir(sp.owner_slot as u64, slot as u64)
            {
                Some((sp.owner_slot, sp.prefix_len))
            } else {
                None
            }
        });
        if let Some((owner_slot, prefix_len)) = info {
            self.copy_slot_qsa_prefix_d2d(owner_slot, slot, prefix_len)?;
            self.detach_slot_shared_prefix(slot)?;
        }
        Ok(())
    }

    /// Zero-Copy Multi-Slot Shared-Prefix Prefill (`Issue #770`, `pc=6` parity):
    ///
    /// Finds the longest common token prefix across `prompts`, prefills that prefix **once** in
    /// `slots[0]` (`owner_slot`), broadcasts recurrent state (`GDN ssm/conv`, `PLE conv/prev1/2`,
    /// `d_hc`, `qsa_idx_ring`, and `DFlash 2` ring) via `O(1)` async GPU D2D without duplicating
    /// QSA KV (`0 B` prefix KV copy), attaches all `slots` to Read-Only shared prefix state, and
    /// advances any unique per-slot suffixes in batched decode steps (`100% 0-ULP` parity).
    ///
    /// Returns `(first_predicted_tokens, shared_prefix_len)`.
    pub fn prefill_slots_shared_prefix(
        &mut self,
        slots: &[usize],
        prompts: &[&[u32]],
    ) -> Result<(Vec<u32>, usize), String> {
        let c = slots.len();
        if !low_ir::ms_count_pos_1403_ir(c as u64)
            || !low_ir::ms_eq_u64_1403_ir(c as u64, prompts.len() as u64)
        {
            return Err(format!(
                "prefill_slots_shared_prefix: mismatched slots ({c}) vs prompts ({})",
                prompts.len()
            ));
        }
        if low_ir::ms_batch_is_solo_1403_ir(c as u64) {
            let tok = self.prefill_slot(slots[0], prompts[0])?;
            return Ok((vec![tok], prompts[0].len()));
        }
        if !low_ir::ms_shared_prefix_prefill_valid_1403_ir(
            c as u64,
            prompts.len() as u64,
            self.num_slots() as u64,
        ) || slots
            .iter()
            .any(|&s| !low_ir::ms_slot_in_bounds_1115_ir(s as u64, self.num_slots() as u64))
        {
            return Err(format!(
                "prefill_slots_shared_prefix: invalid slots for num_slots={}",
                self.num_slots()
            ));
        }
        let mut seen = 0u64;
        for &s in slots {
            if low_ir::ms_shared_prefix_slot_dup_1403_ir(seen, s as u64) {
                return Err(format!("prefill_slots_shared_prefix: duplicate slot {s}"));
            }
            seen |= 1u64 << s;
        }
        if prompts
            .iter()
            .any(|p| !low_ir::ms_count_pos_1403_ir(p.len() as u64))
        {
            return Err("prefill_slots_shared_prefix: empty prompt".into());
        }

        // Compute longest common prefix across all prompts in the batch.
        let mut prefix_len = prompts.iter().map(|p| p.len()).min().unwrap_or(0);
        let p0 = prompts[0];
        for p in &prompts[1..] {
            let mut k = 0usize;
            while low_ir::ms_lt_u64_1403_ir(k as u64, prefix_len as u64) && p0[k] == p[k] {
                k += 1;
            }
            prefix_len = k;
        }
        if !low_ir::ms_count_pos_1403_ir(prefix_len as u64) {
            let mut out = Vec::with_capacity(c);
            for (&sl, &p) in slots.iter().zip(prompts) {
                out.push(self.prefill_slot(sl, p)?);
            }
            return Ok((out, 0));
        }

        self.sync_pending_gdn_commit()?;
        if let Some(old_owner) = self
            .shared_prefix
            .as_ref()
            .and_then(|sp| sp.full_replace_old_owner(seen))
        {
            // Issue #883: Every attached participant of the old shared prefix is being replaced.
            // Sync compute once so prior kernels finish reading the old owner's prefix KV, then
            // detach all non-owners before `old_owner` -> 0 QSA KV owner promotions & 0 stalls.
            self.ctx.sync_compute()?;
            for &sl in slots {
                if !low_ir::ms_eq_u64_1403_ir(sl as u64, old_owner as u64) {
                    self.detach_slot_shared_prefix(sl)?;
                }
            }
            self.detach_slot_shared_prefix(old_owner)?;
        } else {
            for &sl in slots {
                self.detach_slot_shared_prefix(sl)?;
            }
        }

        // 1. Run Batched Blackwell TC Prefill ONCE for `[0..prefix_len)` on `owner = slots[0]`.
        let owner = slots[0];
        let owner_tok = self.prefill_slot(owner, &p0[..prefix_len])?;

        // 2. Collect owner's recurrent state pointers + scalars (slot 0 lives in primary buffers).
        let (owner_pos, owner_ple1, owner_ple2, owner_hc, owner_ple_conv) =
            if !low_ir::ms_slot_is_extra_1115_ir(owner as u64) {
                let ple_ptr = self.layers[1]
                    .ple
                    .as_ref()
                    .ok_or("missing L1 PLE")?
                    .conv_hist4
                    .ptr;
                (
                    self.pos,
                    self.ple_prev1,
                    self.ple_prev2,
                    self.d_hc.ptr,
                    ple_ptr,
                )
            } else {
                let st = &self.extra_slots[owner - 1];
                (
                    st.pos,
                    st.ple_prev1,
                    st.ple_prev2,
                    st.d_hc.ptr,
                    st.ple_conv_hist4.ptr,
                )
            };
        let mut owner_gdn_conv = Vec::with_capacity(self.num_gdn_layers);
        let mut owner_gdn_ssm = Vec::with_capacity(self.num_gdn_layers);
        let mut owner_qsa_ring = Vec::with_capacity(self.num_qsa_layers);
        if !low_ir::ms_slot_is_extra_1115_ir(owner as u64) {
            for layer in &self.layers {
                match &layer.attn {
                    AttnLayerGpu::Gdn {
                        conv_state,
                        ssm_state,
                        ..
                    } => {
                        owner_gdn_conv.push(conv_state.ptr);
                        owner_gdn_ssm.push(ssm_state.ptr);
                    }
                    AttnLayerGpu::Qsa { idx_raw_k_ring, .. } => {
                        owner_qsa_ring.push(idx_raw_k_ring.ptr);
                    }
                }
            }
        } else {
            let st = &self.extra_slots[owner - 1];
            owner_gdn_conv.extend(st.gdn_conv.iter().map(|b| b.ptr));
            owner_gdn_ssm.extend(st.gdn_ssm.iter().map(|b| b.ptr));
            owner_qsa_ring.extend(st.qsa_idx_ring.iter().map(|b| b.ptr));
        }

        // 3. O(1) async GPU broadcast of recurrent state ONLY (0 B QSA KV copy; #884 fused Arm C).
        self.broadcast_shared_prefix_recurrent_884(
            slots,
            owner_pos,
            owner_ple1,
            owner_ple2,
            owner_hc,
            owner_ple_conv,
            &owner_gdn_conv,
            &owner_gdn_ssm,
            &owner_qsa_ring,
        )?;
        if let Some(df2) = &mut self.dflash2 {
            df2.broadcast_seq_ring_d2d(owner, &slots[1..])?;
        }
        self.shared_prefix = Q4SharedPrefixState::new(owner, prefix_len, slots);

        // 4. Advance any unique per-slot suffixes (`prompts[i].len() > prefix_len`) via batched
        //    prefix-aware decode steps (zero prefix KV copy, slot-private writes strictly at `pos >= prefix_len`).
        //    Issue #911: when greedy, unmasked, BF16 LM head, `max_suffix > 1`, and every step has
        //    `>= 2` participating slots (no solo tail), skip intermediate LM Head projections and
        //    project only the final suffix rows (Arm B per-step or Arm C deferred single batch).
        let mut out_toks = vec![owner_tok; c];
        let max_suffix = prompts
            .iter()
            .map(|p| p.len() - prefix_len)
            .max()
            .unwrap_or(0);
        let suffix_mode = self.shared_suffix_lm_head_mode_911();
        let all_steps_ge2 = low_ir::ms_multi_slot_active_1403_ir(max_suffix as u64)
            && (0..max_suffix).all(|st| {
                let n_part = prompts
                    .iter()
                    .filter(|p| {
                        low_ir::ms_shared_prefix_suffix_active_1403_ir(
                            prefix_len as u64,
                            st as u64,
                            p.len() as u64,
                        )
                    })
                    .count();
                low_ir::ms_multi_slot_active_1403_ir(n_part as u64)
            });
        let eligible_911 = low_ir::ms_count_pos_1403_ir(suffix_mode as u64)
            && all_steps_ge2
            && self.sampling_temp == 0.0
            && !self.any_slot_mask_active(slots)
            && !self.certified_rounding
            && matches!(self.lm_head, DenseWeight::Bf16(_));

        if eligible_911 && low_ir::ms_eq_u64_1403_ir(suffix_mode as u64, 2) {
            // Arm C (`#911`): collect each non-empty slot's final FP32 row into `suffix_tail_buf_911`
            // and project all non-empty slots in ONE final batched LM Head + D2H call.
            let mut nonempty_orig_idx = Vec::with_capacity(c);
            let mut nonempty_slots = Vec::with_capacity(c);
            let mut orig_to_compact = [usize::MAX; crate::generated_spec::MS_MAX_SLOTS_1403_SSOT];
            for (idx, (&sl, &p)) in slots.iter().zip(prompts).enumerate() {
                if low_ir::ms_lt_u64_1403_ir(prefix_len as u64, p.len() as u64) {
                    orig_to_compact[idx] = nonempty_slots.len();
                    nonempty_orig_idx.push(idx);
                    nonempty_slots.push(sl);
                }
            }
            let mut step = 0usize;
            while low_ir::ms_lt_u64_1403_ir(step as u64, max_suffix as u64) {
                let mut step_slots = Vec::new();
                let mut step_toks = Vec::new();
                let mut finishing = Vec::new();
                for (idx, (&sl, &p)) in slots.iter().zip(prompts).enumerate() {
                    if low_ir::ms_shared_prefix_suffix_active_1403_ir(
                        prefix_len as u64,
                        step as u64,
                        p.len() as u64,
                    ) {
                        let local_s = step_slots.len();
                        step_slots.push(sl);
                        step_toks.push(p[prefix_len + step]);
                        if low_ir::ms_shared_prefix_suffix_last_1403_ir(
                            prefix_len as u64,
                            step as u64,
                            p.len() as u64,
                        ) {
                            finishing.push((local_s, orig_to_compact[idx]));
                        }
                    }
                }
                let _ = self.forward_batch_decode_slots_impl(
                    &step_slots,
                    &step_toks,
                    slot_masks_897::SuffixLmHeadAction::DeferredCollect {
                        finishing: &finishing,
                    },
                )?;
                step += 1;
            }
            let preds = self.run_deferred_suffix_lm_head_911(&nonempty_slots)?;
            for (orig_idx, pred) in nonempty_orig_idx.into_iter().zip(preds) {
                out_toks[orig_idx] = pred;
            }
        } else if eligible_911 && low_ir::ms_eq_u64_1403_ir(suffix_mode as u64, 1) {
            // Arm B (`#911`): project ONLY rows finishing on each step (skip intermediate rows).
            let mut step = 0usize;
            while low_ir::ms_lt_u64_1403_ir(step as u64, max_suffix as u64) {
                let mut step_slots = Vec::new();
                let mut step_toks = Vec::new();
                let mut finishing = Vec::new();
                let mut finishing_slots = Vec::new();
                let mut finishing_orig = Vec::new();
                for (idx, (&sl, &p)) in slots.iter().zip(prompts).enumerate() {
                    if low_ir::ms_shared_prefix_suffix_active_1403_ir(
                        prefix_len as u64,
                        step as u64,
                        p.len() as u64,
                    ) {
                        let local_s = step_slots.len();
                        step_slots.push(sl);
                        step_toks.push(p[prefix_len + step]);
                        if low_ir::ms_shared_prefix_suffix_last_1403_ir(
                            prefix_len as u64,
                            step as u64,
                            p.len() as u64,
                        ) {
                            finishing.push((local_s, 0));
                            finishing_slots.push(sl);
                            finishing_orig.push(idx);
                        }
                    }
                }
                let preds = self.forward_batch_decode_slots_impl(
                    &step_slots,
                    &step_toks,
                    slot_masks_897::SuffixLmHeadAction::PerStepFinishing {
                        finishing: &finishing,
                        finishing_slots: &finishing_slots,
                    },
                )?;
                for (orig_idx, pred) in finishing_orig.into_iter().zip(preds) {
                    out_toks[orig_idx] = pred;
                }
                step += 1;
            }
        } else {
            let mut step = 0usize;
            while low_ir::ms_lt_u64_1403_ir(step as u64, max_suffix as u64) {
                let mut step_indices = Vec::new();
                let mut step_slots = Vec::new();
                let mut step_toks = Vec::new();
                for (idx, (&sl, &p)) in slots.iter().zip(prompts).enumerate() {
                    if low_ir::ms_shared_prefix_suffix_active_1403_ir(
                        prefix_len as u64,
                        step as u64,
                        p.len() as u64,
                    ) {
                        step_indices.push(idx);
                        step_slots.push(sl);
                        step_toks.push(p[prefix_len + step]);
                    }
                }
                let preds = self.forward_batch_decode_slots(&step_slots, &step_toks)?;
                for (idx, pred) in step_indices.into_iter().zip(preds) {
                    out_toks[idx] = pred;
                }
                step += 1;
            }
        }
        Ok((out_toks, prefix_len))
    }

    /// Non-blocking GPU-side barrier: orders `compute_stream` after any in-flight async GDN/PLE
    /// commit on `commit_stream` (Issue #648). Zero-cost no-op when no commit is pending.
    pub(crate) fn wait_pending_gdn_commit(&self) -> Result<(), String> {
        let pending = self
            .ms_verify_snap
            .as_ref()
            .is_some_and(|v| v.commit_pending.get());
        if low_ir::ms_gdn_commit_pending_1115_ir(self.ms_verify_snap.is_some(), pending) {
            if let Some(vsnap) = &self.ms_verify_snap {
                unsafe {
                    check_cu(
                        (self.ctx.api.cuStreamWaitEvent)(
                            self.ctx.compute_stream,
                            vsnap.ev_commit_done,
                            0,
                        ),
                        "cuStreamWaitEvent(compute<-commit_done)",
                    )?;
                }
                vsnap.commit_pending.set(false);
            }
        }
        Ok(())
    }

    /// Host-blocking drain of any in-flight async GDN/PLE commit on `commit_stream` (used before
    /// default-stream `cuMemsetD8_v2` in `reset()` or `cuMemcpyDtoH_v2` in StateTier park/restore).
    pub(crate) fn sync_pending_gdn_commit(&self) -> Result<(), String> {
        let pending = self
            .ms_verify_snap
            .as_ref()
            .is_some_and(|v| v.commit_pending.get());
        if low_ir::ms_gdn_commit_pending_1115_ir(self.ms_verify_snap.is_some(), pending) {
            if let Some(vsnap) = &self.ms_verify_snap {
                unsafe {
                    check_cu(
                        (self.ctx.api.cuStreamSynchronize)(vsnap.commit_stream),
                        "cuStreamSynchronize(commit_stream)",
                    )?;
                }
                vsnap.commit_pending.set(false);
            }
        }
        Ok(())
    }

    pub(crate) fn invalidate_pf_scratch_graphs_1660(&mut self) {
        if let Some(vs) = self.verify_snap.as_mut() {
            vs.clear_graphs();
        }
        if let Some(ms) = self.ms_verify_snap.as_mut() {
            ms.verify_graphs.clear();
        }
        if let Some(mtp) = self.mtp.as_mut() {
            for g in &mut mtp.commit_graphs {
                *g = None;
            }
            mtp.commit_graph_64 = None;
        }
    }

    pub(crate) fn ensure_verify_pf_scratch_1660(&mut self, req_b: usize) -> Result<(), String> {
        let need_pf_realloc = {
            let (has_pf, is_compact, is_nvfp4_compact, pf_max_b) = match self.pf_scratch.as_ref() {
                Some(pf) => (
                    1u64,
                    u64::from(pf.is_compact),
                    u64::from(pf.is_nvfp4_compact),
                    pf.max_b as u64,
                ),
                None => (0u64, 0u64, 0u64, 0u64),
            };
            low_ir::ms_verify_pf_scratch_needs_realloc_1660_ir(
                has_pf,
                is_compact,
                is_nvfp4_compact,
                pf_max_b,
                req_b as u64,
            )
        };
        if need_pf_realloc {
            self.ctx.sync_compute()?;
            self.invalidate_pf_scratch_graphs_1660();
            self.pf_scratch = None;
            self.pf_scratch = Some(Q4PrefillScratch::alloc_for_verify(
                &self.ctx,
                self.spilled_layers,
                req_b.max(32),
            )?);
        }
        Ok(())
    }

    pub(crate) fn ensure_ms_verify_snap(&mut self) -> Result<(), String> {
        if self.ms_verify_snap.is_some() {
            return Ok(());
        }
        let max_b =
            low_ir::ms_spilled_verify_snap_max_b_1660_ir(self.spilled_layers as u64) as usize;
        let n_gdn = self.num_gdn_layers;
        let n_qsa = self.num_qsa_layers;
        let mut gdn_meta = vec![0u64; 2 * n_gdn];
        let mut gi = 0usize;
        for layer in &self.layers {
            if let AttnLayerGpu::Gdn { a_log, dt_bias, .. } = &layer.attn {
                gdn_meta[gi] = a_log.ptr;
                gdn_meta[n_gdn + gi] = dt_bias.ptr;
                gi += 1;
            }
        }
        let meta_bytes: &[u8] = unsafe {
            core::slice::from_raw_parts(gdn_meta.as_ptr().cast::<u8>(), gdn_meta.len() * 8)
        };
        let d_gdn_meta_u64 = DeviceBuf::from_host_bytes(&self.ctx, meta_bytes)?;
        let mut commit_stream: CUstream = core::ptr::null_mut();
        let mut ev_verify_done: CUevent = core::ptr::null_mut();
        let mut ev_commit_done: CUevent = core::ptr::null_mut();
        unsafe {
            check_cu(
                (self.ctx.api.cuStreamCreate)(&mut commit_stream, CU_STREAM_NON_BLOCKING),
                "cuStreamCreate(ms_gdn_commit)",
            )?;
            check_cu(
                (self.ctx.api.cuEventCreate)(&mut ev_verify_done, CU_EVENT_DISABLE_TIMING),
                "cuEventCreate(ms_verify_done)",
            )?;
            check_cu(
                (self.ctx.api.cuEventCreate)(&mut ev_commit_done, CU_EVENT_DISABLE_TIMING),
                "cuEventCreate(ms_commit_done)",
            )?;
        }
        self.ms_verify_snap = Some(Q4MsVerifySnap {
            ctx: Arc::clone(&self.ctx),
            max_b,
            gdn_qkv_raw: DeviceBuf::alloc_zeroed(&self.ctx, n_gdn * max_b * 8192 * 4)?,
            gdn_kv_norm: DeviceBuf::alloc_zeroed(&self.ctx, n_gdn * max_b * 6144 * 4)?,
            gdn_a: DeviceBuf::alloc_zeroed(&self.ctx, n_gdn * max_b * 32 * 4)?,
            gdn_b: DeviceBuf::alloc_zeroed(&self.ctx, n_gdn * max_b * 32 * 4)?,
            d_gdn_meta_u64,
            h_slot_meta: PinnedHostBuf::alloc_zeroed(&self.ctx, 64 * 4)?,
            d_slot_pos0: DeviceBuf::alloc_zeroed(&self.ctx, 32 * 4)?,
            d_commit_keeps: DeviceBuf::alloc_zeroed(&self.ctx, 32 * 4)?,
            ple_key_snap: DeviceBuf::alloc_zeroed(&self.ctx, max_b * Q4_HC_D * 4)?,
            qsa_idx_k_snap: DeviceBuf::alloc_zeroed(&self.ctx, n_qsa * max_b * 128 * 4)?,
            qsa_idx_q_b: DeviceBuf::alloc_zeroed(&self.ctx, max_b * 4 * 128 * 4)?,
            verify_graphs: std::collections::HashMap::new(),
            graph_failed: false,
            forbid_graph_failed: false,
            commit_stream,
            ev_verify_done,
            ev_commit_done,
            commit_pending: std::cell::Cell::new(false),
        });
        Ok(())
    }

    /// Returns true if the engine is currently configured for greedy decoding (`sampling_temp <= 0`).
    #[inline]
    pub fn is_greedy(&self) -> bool {
        self.sampling_temp <= 0.0
    }

    /// Returns true when multi-slot verify scratch is already resident or free VRAM clears the
    /// Lean-verified `512 MiB` admission headroom before lazy workspace allocation (`#1601`).
    #[inline]
    pub fn has_verify_batch_vram_headroom_1601(&self) -> bool {
        if self.ms_verify_snap.is_some() {
            return true;
        }
        const HEADROOM_1601: usize = crate::generated_spec::Q4_BATCH_THINK_HEADROOM_1601_SSOT;
        self.ctx.mem_info().is_ok_and(|(free, _)| {
            low_ir::gdn_qsa_vram_headroom_ok_1633_ir(free as u64, HEADROOM_1601 as u64)
        })
    }

    /// Returns true if all `slots` can safely run `verify_batch_slots` (both dense `< 2048` and
    /// Sparse QSA `>= 2048` supported at `0-ULP`, `slots.len() * m <= 256`; Issue `#669` Track 2).
    pub fn can_verify_batch_slots(&self, slots: &[usize], m_per_slot: usize) -> bool {
        let c = slots.len();
        if !low_ir::ms_verify_batch_shape_valid_1115_ir(c as u64, c as u64, m_per_slot as u64) {
            return false;
        }
        let max_snap_b = self.ms_verify_snap.as_ref().map_or_else(
            || low_ir::ms_spilled_verify_snap_max_b_1660_ir(self.spilled_layers as u64) as usize,
            |vs| vs.max_b,
        );
        if c.saturating_mul(m_per_slot) > max_snap_b {
            return false;
        }
        if self.dflash2.is_none() {
            return false;
        }
        let n_slots = self.num_slots();
        slots.iter().all(|&sl| {
            if !low_ir::ms_slot_in_bounds_1115_ir(sl as u64, n_slots as u64) {
                return false;
            }
            let p = if !low_ir::ms_slot_is_extra_1115_ir(sl as u64) {
                self.pos
            } else {
                self.extra_slots[sl - 1].pos
            };
            low_ir::ms_verify_slot_ctx_fits_1115_ir(
                p as u64,
                m_per_slot as u64,
                self.max_ctx as u64,
            )
        })
    }

    /// Returns true when a single active slot (`C = 1`) in continuous-batch serving can run
    /// solo speculative decoding (`DFlash 2` or `MTP`) instead of falling back to `M = 1` decode
    /// (Issue `#669` Track 1).
    pub fn can_solo_spec_decode(&self) -> bool {
        low_ir::ms_solo_spec_decode_eligible_1115_ir(
            self.dflash2.is_some(),
            self.mtp.is_some(),
            self.allow_bitset_active,
            self.loop_active(),
        )
    }

    /// Unified `Solo -> Shared` demotion barrier (Issue `#669` Track 1, `kindlingai/tessera#2784`).
    /// Must be invoked before transitioning from `C = 1` solo speculative execution back to
    /// multi-slot shared execution (new admission, prefill completion, or slot resume).
    pub fn demote_solo_to_shared(&mut self) -> Result<(), String> {
        self.wait_pending_gdn_commit()?;
        if low_ir::ms_needs_canonical_ssm_parity_1115_ir(self.ssm_parity as u64) {
            self.ensure_canonical_ssm_parity()?;
        }
        if let Some(df2) = &mut self.dflash2 {
            let _ = df2.select_seq(0);
        }
        Ok(())
    }

    /// Runs solo `spec_decode_step` on physical slot `slot` (`0..num_slots()`) for `C = 1`
    /// continuous-batch tail execution (`0-ULP == C=1`, Issue `#669` Track 1).
    /// Returns all tokens emitted by the step (length `1..=max_k + 1`), where all except the
    /// final token have been committed to `slot`'s GPU state alongside `cur_tok`.
    pub fn spec_decode_slot_solo(
        &mut self,
        slot: usize,
        history: &[u32],
        cur_tok: u32,
        max_k: usize,
    ) -> Result<Vec<u32>, String> {
        if !low_ir::ms_slot_in_bounds_1115_ir(slot as u64, self.num_slots() as u64) {
            return Err(format!("spec_decode_slot_solo: slot {slot} out of range"));
        }
        self.wait_pending_gdn_commit()?;
        self.materialize_and_detach_slot_shared_prefix(slot)?;
        if low_ir::ms_slot_is_extra_1115_ir(slot as u64) {
            if let Some(df2) = &mut self.dflash2 {
                df2.select_seq(slot)?;
            }
            self.swap_slot_state(slot);
        }
        let res = self
            .spec_decode_step(history, cur_tok, max_k)
            .map(|(emitted, _, _, _)| emitted);
        if low_ir::ms_slot_is_extra_1115_ir(slot as u64) {
            self.swap_slot_state(slot);
            if let Some(df2) = &mut self.dflash2 {
                let _ = df2.select_seq(0);
            }
        }
        res
    }

    /// Returns the active `--engram-ssd` store (if enabled on L1 PLE).
    pub fn engram_ssd_store(&self) -> Option<&crate::engram_ssd::EngramSsdStore> {
        self.layers
            .get(1)
            .and_then(|l| l.ple.as_ref())
            .and_then(|p| p.ssd_store.as_ref())
    }

    /// Multi-Slot (`C in 2..=32`) Wide-Batch (`B = C * M <= 256`, `M in 2..=8`) `0-ULP` Speculative
    /// Verify & 1-Launch Batched GDN/PLE Commit (Issue `#531`).
    ///
    /// Every slot `i` supplies `M` tokens `[root_tok, draft_1, ..., draft_{M-1}]`.
    /// Returns `(emitted_tokens, k_keep)` per slot where `emitted_tokens` has length `k_keep in 1..=M`
    /// and is `0-ULP` bit-exact to `C = 1` solo greedy decoding.
    pub fn verify_batch_slots(
        &mut self,
        slots: &[usize],
        slot_tokens: &[&[u32]],
    ) -> Result<Vec<(Vec<u32>, usize)>, String> {
        self.verify_batch_slots_with_think_cut(slots, slot_tokens, false)
    }

    /// Multi-Slot (`C in 2..=32`) Wide-Batch (`B = C * M <= 256`, `M in 2..=8`) `0-ULP` Speculative
    /// Verify & 1-Launch Batched GDN/PLE Commit with optional per-slot thinking-boundary commit cut
    /// (`#1601`): when `cut_on_think_boundary == true`, stops each slot's committed prefix right
    /// after its first verified `</think>` (`248069`) or thinking-phase stop `<|im_end|>` (`248046`)
    /// BEFORE GDN, PLE, position, HC, and DFlash-2 tap commits.
    pub fn verify_batch_slots_with_think_cut(
        &mut self,
        slots: &[usize],
        slot_tokens: &[&[u32]],
        cut_on_think_boundary: bool,
    ) -> Result<Vec<(Vec<u32>, usize)>, String> {
        let c = slots.len();
        let m_per = slot_tokens.first().map_or(0, |t| t.len());
        if !low_ir::ms_verify_batch_shape_valid_1115_ir(
            c as u64,
            slot_tokens.len() as u64,
            m_per as u64,
        ) || slot_tokens.iter().any(|t| t.len() != m_per)
        {
            return Err(format!("verify_batch_slots: invalid c={c} m_per={m_per}"));
        }
        let b = c * m_per;
        self.ensure_ms_verify_snap()?;
        let snap_max_b = self.ms_verify_snap.as_ref().map_or(256, |vs| vs.max_b);
        if b > snap_max_b {
            return Err(format!(
                "verify_batch_slots: batch rows b={b} exceeds ms_verify_snap.max_b={snap_max_b}"
            ));
        }
        // Order next verify's H2D & graph launch after any previous window's async GDN/PLE commit.
        self.wait_pending_gdn_commit()?;
        self.ensure_verify_pf_scratch_1660(b.max(snap_max_b.min(64)))?;
        for &sl in slots {
            let sp = self.slot_pos(sl);
            self.ensure_slot_kv_rw(sl, sp, sp + m_per)?;
        }
        let b_i32 = b as i32;
        let m_i32 = m_per as i32;

        // 1. Gather PLE embeddings + tok_ids + step_metas for all `B = C * M` rows (read-only on slot state!)
        let (ple_m, head_sizes, head_offsets, fp8_lut) = {
            let ple = self.layers[1].ple.as_ref().ok_or("missing L1 PLE")?;
            (
                ple.multipliers,
                ple.head_sizes,
                ple.head_offsets,
                ple.fp8_lut,
            )
        };
        let (pf_tok_ids, d_metas_base, h_ple_ptr, h_tok_ptr) = {
            let pf_ref = self.pf_scratch.as_ref().ok_or("init_slots not called")?;
            (
                pf_ref.tok_ids.ptr,
                pf_ref.tok_ids.ptr + (256 * 4) as u64,
                pf_ref.h_ple_emb[0].host_ptr as *mut f32,
                pf_ref.h_tok_ids[0].host_ptr as *mut i32,
            )
        };
        let ple_host = unsafe { core::slice::from_raw_parts_mut(h_ple_ptr, b * Q4_D) };
        let h_tok_meta = unsafe { core::slice::from_raw_parts_mut(h_tok_ptr, 256 + 512) };
        let mut slot_pos0_arr = [0i32; 32];
        let mut ple_hist_after = [[(0i64, 0i64); 8]; 32];
        let ple_ref = self.layers[1].ple.as_ref().ok_or("missing L1 PLE")?;
        let ple_ram_shards: Option<Vec<(&[u8], bool)>> =
            if ple_ref.quant_table.is_none() && ple_ref.ssd_store.is_none() {
                let mut v = Vec::with_capacity(ple_ref.shard_keys.len());
                for key in &ple_ref.shard_keys {
                    let tv = self
                        .sharded
                        .get(key)
                        .ok_or_else(|| format!("missing {key}"))?;
                    v.push((tv.data, tv.dtype == "F8_E4M3"));
                }
                Some(v)
            } else {
                None
            };
        let ssd_direct = if ple_ref.quant_table.is_none() {
            ple_ref.ssd_store.as_ref()
        } else {
            None
        };
        if let Some(ssd_store) = ssd_direct {
            let mut ssd_reqs = [(0usize, 0usize); crate::engram_ssd::MAX_VERIFY_WINDOW_REFS];
            for (si, &sl) in slots.iter().enumerate() {
                let (mut p1, mut p2, pos0) = if !low_ir::ms_slot_is_extra_1115_ir(sl as u64) {
                    (self.ple_prev1, self.ple_prev2, self.pos)
                } else {
                    let st = &self.extra_slots[sl - 1];
                    (st.ple_prev1, st.ple_prev2, st.pos)
                };
                if !low_ir::ms_verify_slot_window_fits_1403_ir(
                    pos0 as u64,
                    m_per as u64,
                    self.max_ctx as u64,
                ) {
                    return Err(format!(
                        "slot {sl} pos {pos0}+{m_per} > max_ctx {}",
                        self.max_ctx
                    ));
                }
                slot_pos0_arr[si] = pos0 as i32;
                let mut t = 0usize;
                while low_ir::ms_lt_u64_1403_ir(t as u64, m_per as u64) {
                    let row = si * m_per + t;
                    let tok = slot_tokens[si][t];
                    let s0 = tok as i64;
                    let s1 = p1;
                    let s2 = p2;
                    p2 = p1;
                    p1 = s0;
                    ple_hist_after[si][t] = (p1, p2);
                    h_tok_meta[row] = tok as i32;
                    h_tok_meta[256 + row * 2] = tok as i32;
                    h_tok_meta[256 + row * 2 + 1] = (pos0 + t) as i32;
                    let mut h = 0usize;
                    while low_ir::ms_lt_u64_1403_ir(h as u64, 16) {
                        let mixed = if low_ir::ms_lt_u64_1403_ir(h as u64, 8) {
                            s0.wrapping_mul(ple_m[0]) ^ s1.wrapping_mul(ple_m[1])
                        } else {
                            s0.wrapping_mul(ple_m[0])
                                ^ s1.wrapping_mul(ple_m[1])
                                ^ s2.wrapping_mul(ple_m[2])
                        };
                        let gid = mixed.rem_euclid(head_sizes[h]) + head_offsets[h];
                        let shard_idx = (gid / Q4_PLE_SHARD_ROWS) as usize;
                        let row_idx = (gid % Q4_PLE_SHARD_ROWS) as usize;
                        ssd_reqs[row * 16 + h] = (shard_idx, row_idx);
                        h += 1;
                    }
                    t += 1;
                }
            }
            // Fail-closed: returns Err BEFORE any H2D, GPU graph launch, or slot history commit.
            ssd_store.gather_verify_window_f32(&ssd_reqs[..b * 16], &fp8_lut, ple_host)?;
        } else {
            for (si, &sl) in slots.iter().enumerate() {
                let (mut p1, mut p2, pos0) = if !low_ir::ms_slot_is_extra_1115_ir(sl as u64) {
                    (self.ple_prev1, self.ple_prev2, self.pos)
                } else {
                    let st = &self.extra_slots[sl - 1];
                    (st.ple_prev1, st.ple_prev2, st.pos)
                };
                if !low_ir::ms_verify_slot_window_fits_1403_ir(
                    pos0 as u64,
                    m_per as u64,
                    self.max_ctx as u64,
                ) {
                    return Err(format!(
                        "slot {sl} pos {pos0}+{m_per} > max_ctx {}",
                        self.max_ctx
                    ));
                }
                slot_pos0_arr[si] = pos0 as i32;
                let mut t = 0usize;
                while low_ir::ms_lt_u64_1403_ir(t as u64, m_per as u64) {
                    let row = si * m_per + t;
                    let tok = slot_tokens[si][t];
                    let s0 = tok as i64;
                    let s1 = p1;
                    let s2 = p2;
                    p2 = p1;
                    p1 = s0;
                    ple_hist_after[si][t] = (p1, p2);
                    h_tok_meta[row] = tok as i32;
                    h_tok_meta[256 + row * 2] = tok as i32;
                    h_tok_meta[256 + row * 2 + 1] = (pos0 + t) as i32;
                    let dst = &mut ple_host[row * Q4_D..(row + 1) * Q4_D];
                    let mut h = 0usize;
                    while low_ir::ms_lt_u64_1403_ir(h as u64, 16) {
                        let mixed = if low_ir::ms_lt_u64_1403_ir(h as u64, 8) {
                            s0.wrapping_mul(ple_m[0]) ^ s1.wrapping_mul(ple_m[1])
                        } else {
                            s0.wrapping_mul(ple_m[0])
                                ^ s1.wrapping_mul(ple_m[1])
                                ^ s2.wrapping_mul(ple_m[2])
                        };
                        let gid = mixed.rem_euclid(head_sizes[h]) + head_offsets[h];
                        let shard_idx = (gid / Q4_PLE_SHARD_ROWS) as usize;
                        let row_idx = (gid % Q4_PLE_SHARD_ROWS) as usize;
                        let out_h = &mut dst[h * 128..(h + 1) * 128];
                        if let Some(ref shards) = ple_ram_shards {
                            let (data, is_fp8) = shards[shard_idx];
                            if is_fp8 {
                                let row_u8 = &data[row_idx * 128..(row_idx + 1) * 128];
                                let mut j = 0usize;
                                while low_ir::ms_lt_u64_1403_ir(j as u64, 128) {
                                    out_h[j] = fp8_lut[row_u8[j] as usize];
                                    j += 1;
                                }
                            } else {
                                let off = row_idx * 256;
                                let row_b = &data[off..off + 256];
                                let mut j = 0usize;
                                while low_ir::ms_lt_u64_1403_ir(j as u64, 128) {
                                    let u = u16::from_le_bytes([row_b[j * 2], row_b[j * 2 + 1]]);
                                    out_h[j] = f32::from_bits((u as u32) << 16);
                                    j += 1;
                                }
                            }
                        } else {
                            ple_ref.read_row_f32(&self.sharded, shard_idx, row_idx, out_h)?;
                        }
                        h += 1;
                    }
                    t += 1;
                }
            }
        }

        let pf = self.pf_scratch.as_ref().ok_or("init_slots not called")?;
        pf.x_q8_src.set(0);
        pf.x_quant_fmt.set(-1);
        let pf_hc = pf.hc.ptr;
        let pf_hc_norm = pf.hc_norm.ptr;
        let pf_hc_low = pf.hc_low.ptr;
        let pf_hc_up = pf.hc_up.ptr;
        let pf_hc_inj = pf.hc_inj.ptr;
        let pf_x = pf.x.ptr;
        let pf_branch = pf.branch.ptr;
        let pf_ple_emb = pf.ple_emb.ptr;
        let pf_ple_val = pf.ple_val.ptr;
        let pf_qkv = pf.qkv.ptr;
        let pf_qkv_norm = pf.qkv_norm.ptr;
        let pf_z = pf.z.ptr;
        let pf_attn_out = pf.attn_out.ptr;
        let pf_q_rot = pf.q_rot.ptr;
        let pf_q_gate = pf.q_gate.ptr;
        let pf_k_tmp = pf.k_tmp.ptr;
        let pf_v_tmp = pf.v_tmp.ptr;
        let pf_router_logits = pf.router_logits.ptr;
        let pf_top8_ids = pf.top8_ids.ptr;
        let pf_top8_w = pf.top8_w.ptr;
        let pf_exp_offsets = pf.exp_offsets.ptr;
        let pf_exp_tok_idx = pf.exp_tok_idx.ptr;
        let pf_exp_slot_idx = pf.exp_slot_idx.ptr;
        let pf_moe_mid = pf.moe_mid.ptr;
        let pf_moe_down_out = pf.moe_down_out.ptr;
        let pf_flist_xq = pf.flist_xq.ptr;
        let pf_flist_xsc = pf.flist_xsc.ptr;
        let pf_sh_g = pf.sh_g.ptr;
        let pf_sh_u = pf.sh_u.ptr;
        let pf_sh_mid = pf.sh_mid.ptr;
        let pf_sh_out = pf.sh_out.ptr;
        let pf_sh_gate = pf.sh_gate.ptr;
        let argmax_c4 = self.d_argmax_c4.as_ref().ok_or("missing d_argmax_c4")?.ptr;

        let ms_scr = self
            .ms_decode_scratch
            .as_ref()
            .ok_or("missing ms_decode_scratch")?;
        let d_slot_ptrs = ms_scr.d_slot_ptrs.ptr;
        let slot_ptr_rows = low_ir::gdn_qsa_slot_ptr_rows_ir(
            self.num_gdn_layers as u64,
            self.num_qsa_layers as u64,
        ) as usize;
        let qsa_ptr_base =
            low_ir::gdn_qsa_slot_ptr_qsa_base_ir(self.num_gdn_layers as u64) as usize;
        {
            let h_ptrs = unsafe {
                core::slice::from_raw_parts_mut(
                    ms_scr.h_slot_ptrs.host_ptr as *mut u64,
                    slot_ptr_rows * 32,
                )
            };
            if let Some(ple) = &self.layers[1].ple {
                let mut s = 0usize;
                while low_ir::ms_lt_u64_1403_ir(s as u64, c as u64) {
                    let sl = slots[s];
                    h_ptrs[s] = if !low_ir::ms_slot_is_extra_1115_ir(sl as u64) {
                        ple.conv_hist4.ptr
                    } else {
                        self.extra_slots[sl - 1].ple_conv_hist4.ptr
                    };
                    s += 1;
                }
            }
            let mut gi_p = 0usize;
            let mut qi_p = 0usize;
            let mut li_p = 0usize;
            while low_ir::ms_lt_u64_1403_ir(li_p as u64, self.layers.len() as u64) {
                let layer = &self.layers[li_p];
                match &layer.attn {
                    AttnLayerGpu::Gdn {
                        conv_state,
                        ssm_state,
                        ..
                    } => {
                        let base = (1 + gi_p * 2) * 32;
                        let mut s = 0usize;
                        while low_ir::ms_lt_u64_1403_ir(s as u64, c as u64) {
                            let sl = slots[s];
                            h_ptrs[base + s] = if !low_ir::ms_slot_is_extra_1115_ir(sl as u64) {
                                conv_state.ptr
                            } else {
                                self.extra_slots[sl - 1].gdn_conv[gi_p].ptr
                            };
                            h_ptrs[base + 32 + s] = if !low_ir::ms_slot_is_extra_1115_ir(sl as u64)
                            {
                                ssm_state.ptr
                            } else {
                                self.extra_slots[sl - 1].gdn_ssm[gi_p].ptr
                            };
                            s += 1;
                        }
                        gi_p += 1;
                    }
                    AttnLayerGpu::Qsa {
                        k_cache,
                        v_cache,
                        k_scales,
                        v_scales,
                        idx_raw_k_ring,
                        idx_block_k,
                        ..
                    } => {
                        let base = (qsa_ptr_base + qi_p * 6) * 32;
                        let mut s = 0usize;
                        while low_ir::ms_lt_u64_1403_ir(s as u64, c as u64) {
                            let sl = slots[s];
                            if !low_ir::ms_slot_is_extra_1115_ir(sl as u64) {
                                h_ptrs[base + s] = k_cache.ptr;
                                h_ptrs[base + 32 + s] = v_cache.ptr;
                                h_ptrs[base + 64 + s] =
                                    k_scales.as_ref().map(|b| b.ptr).unwrap_or(0);
                                h_ptrs[base + 96 + s] =
                                    v_scales.as_ref().map(|b| b.ptr).unwrap_or(0);
                                h_ptrs[base + 128 + s] = idx_raw_k_ring.ptr;
                                h_ptrs[base + 160 + s] = idx_block_k.ptr;
                            } else {
                                let es = &self.extra_slots[sl - 1];
                                h_ptrs[base + s] = es.qsa_k[qi_p].ptr;
                                h_ptrs[base + 32 + s] = es.qsa_v[qi_p].ptr;
                                h_ptrs[base + 64 + s] =
                                    es.qsa_ks[qi_p].as_ref().map(|b| b.ptr).unwrap_or(0);
                                h_ptrs[base + 96 + s] =
                                    es.qsa_vs[qi_p].as_ref().map(|b| b.ptr).unwrap_or(0);
                                h_ptrs[base + 128 + s] = es.qsa_idx_ring[qi_p].ptr;
                                h_ptrs[base + 160 + s] = es.qsa_idx_blk[qi_p].ptr;
                            }
                            s += 1;
                        }
                        qi_p += 1;
                    }
                }
                li_p += 1;
            }
        }
        let vsnap = self.ms_verify_snap.as_ref().unwrap();
        let snap_max_b = vsnap.max_b;
        let d_slot_pos0 = vsnap.d_slot_pos0.ptr;
        let d_commit_keeps = vsnap.d_commit_keeps.ptr;
        let ple_key_snap = vsnap.ple_key_snap.ptr;
        let gdn_qkv_raw_base = vsnap.gdn_qkv_raw.ptr;
        let gdn_kv_norm_base = vsnap.gdn_kv_norm.ptr;
        let gdn_a_base = vsnap.gdn_a.ptr;
        let gdn_b_base = vsnap.gdn_b.ptr;
        let d_gdn_meta_u64 = vsnap.d_gdn_meta_u64.ptr;
        let h_slot_meta_ptr = vsnap.h_slot_meta.host_ptr as *mut i32;
        unsafe {
            let mut si = 0usize;
            while low_ir::ms_lt_u64_1403_ir(si as u64, c as u64) {
                *h_slot_meta_ptr.add(si) = slot_pos0_arr[si];
                si += 1;
            }
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    pf_tok_ids,
                    h_tok_ptr.cast(),
                    (256 + b * 2) * 4,
                    self.ctx.compute_stream,
                ),
                "cuMemcpyHtoDAsync(ms_vf_tok_meta)",
            )?;
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    d_slot_pos0,
                    h_slot_meta_ptr.cast(),
                    c * 4,
                    self.ctx.compute_stream,
                ),
                "cuMemcpyHtoDAsync(ms_vf_pos0)",
            )?;
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    d_slot_ptrs,
                    ms_scr.h_slot_ptrs.host_ptr.cast(),
                    slot_ptr_rows * 32 * 8,
                    self.ctx.compute_stream,
                ),
                "cuMemcpyHtoDAsync(ms_vf_slot_ptrs)",
            )?;
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    pf_ple_emb,
                    h_ple_ptr.cast(),
                    b * Q4_D * 4,
                    self.ctx.compute_stream,
                ),
                "cuMemcpyHtoDAsync(ms_vf_ple_emb)",
            )?;
        }

        let (qsa_idx_k_snap_base, qsa_idx_q_b_ptr) = {
            let vsnap = self.ms_verify_snap.as_ref().unwrap();
            (vsnap.qsa_idx_k_snap.ptr, vsnap.qsa_idx_q_b.ptr)
        };
        let any_sparse = slots.iter().any(|&sl| self.slot_pos(sl) + m_per > 2048);
        if let Some(df2) = &mut self.dflash2 {
            if low_ir::ms_multi_slot_active_1403_ir(c as u64)
                && low_ir::ms_eq_u64_1403_ir(
                    m_per as u64,
                    crate::blocks::spec::dflash2_w8_host::Q4_DF2_BLOCK as u64,
                )
            {
                df2.ensure_batch_scratch()?;
            }
        }

        // 2. Bucketed CUDA Graph Replay or Capture for `(c, m_per, any_sparse, pfx_owner, pfx_len, graph_forbid_id)` (`B = C * M <= 256`, `#920`)
        let mask_class = self.classify_batch_slot_masks_920(slots);
        let uniform_graph_on = matches!(self.uniform_forbid_think_mode_920(), 2 | 3);
        let graph_forbid_opt: Option<i32> = match mask_class {
            slot_masks_897::BatchSlotMaskClass920::UniformUnmasked => Some(-1),
            slot_masks_897::BatchSlotMaskClass920::UniformForbidThink
                if uniform_graph_on
                    && self.sampling_temp == 0.0
                    && !self.certified_rounding
                    && self.cert_head.is_some()
                    && matches!(self.lm_head, DenseWeight::Bf16(_)) =>
            {
                Some(crate::qwen_bpe::QWEN_TOK_THINK_OPEN as i32)
            }
            _ => None,
        };
        let pfx_info = self.shared_prefix_for_slots(slots);
        let (pfx_owner, pfx_len) = pfx_info.unwrap_or((0, 0));
        let bucket_key_opt =
            graph_forbid_opt.map(|fid| (c, m_per, any_sparse, pfx_owner, pfx_len, fid));
        let graph_hit = bucket_key_opt
            .and_then(|bk| {
                self.ms_verify_snap
                    .as_ref()
                    .and_then(|v| v.verify_graphs.get(&bk))
            })
            .is_some();
        if graph_hit {
            let bk = bucket_key_opt.unwrap();
            self.ms_verify_snap
                .as_ref()
                .unwrap()
                .verify_graphs
                .get(&bk)
                .unwrap()
                .replay()?;
        } else {
            let can_cap = bucket_key_opt.is_some_and(|bk| {
                self.ms_verify_snap.as_ref().is_some_and(|v| {
                    let failed = if bk.5 >= 0 {
                        v.forbid_graph_failed
                    } else {
                        v.graph_failed
                    };
                    low_ir::ms_verify_graph_capture_allowed_1660_ir(
                        self.spilled_layers as u64,
                        u64::from(failed),
                        v.verify_graphs.len() as u64,
                    )
                })
            });
            let run_body = || -> Result<(), String> {
                self.launch_pf_embed_hc4_rows(pf_tok_ids, pf_hc, b)?;

                let run_hc_b = |hc: &HyperConnGpu, fold_branch: bool| -> Result<(), String> {
                    let (fuse_q, is_fp8) = match &hc.mix_down {
                        DenseWeight::BlockQuant(bq) => {
                            (true, bq.fmt == dense_quant::Q4DenseFmt::Fp8)
                        }
                        _ => (false, false),
                    };
                    let mut st = pf_hc;
                    let mut br = if fold_branch { pf_branch } else { 0 };
                    let mut ij = if fold_branch { pf_hc_inj } else { 0 };
                    let mut gm = hc.hc_norm.ptr;
                    let mut dst = pf_hc_norm;
                    let mut zc = self.zero_centered | if is_fp8 { 2 } else { 0 };
                    let mut xqo = if fuse_q { pf_flist_xq } else { 0 };
                    let mut xsco = if fuse_q { pf_flist_xsc } else { 0 };
                    let mut a_norm: [*mut c_void; 8] = [
                        (&mut st as *mut CUdeviceptr).cast(),
                        (&mut br as *mut CUdeviceptr).cast(),
                        (&mut ij as *mut CUdeviceptr).cast(),
                        (&mut gm as *mut CUdeviceptr).cast(),
                        (&mut dst as *mut CUdeviceptr).cast(),
                        (&mut zc as *mut i32).cast(),
                        (&mut xqo as *mut CUdeviceptr).cast(),
                        (&mut xsco as *mut CUdeviceptr).cast(),
                    ];
                    self.launch_pdl(self.fns.hc_norm4, 4, b as u32, 256, &mut a_norm)?;
                    if let Some(pf_ref) = self.pf_scratch.as_ref() {
                        if fuse_q {
                            pf_ref.x_q8_src.set(pf_hc_norm);
                            pf_ref.x_quant_fmt.set(if is_fp8 { 3 } else { 0 });
                        } else {
                            pf_ref.x_q8_src.set(0);
                            pf_ref.x_quant_fmt.set(-1);
                        }
                    }
                    match (&hc.mix_down, &hc.mix_up) {
                        (DenseWeight::Bf16(md_buf), DenseWeight::Bf16(mu_buf)) => {
                            let _ = pf_hc_up;
                            if let Some(inj_w) = &hc.block_inj {
                                self.gemv_small_pair_b8(
                                    md_buf.ptr,
                                    inj_w.ptr,
                                    pf_hc_norm,
                                    pf_hc_low,
                                    pf_hc_inj,
                                    Q4_HC_LOW as i32,
                                    4,
                                    Q4_HC_D as i32,
                                    b_i32,
                                    1,
                                    0,
                                )?;
                            } else {
                                self.gemv_b8(
                                    md_buf.ptr,
                                    pf_hc_norm,
                                    pf_hc_low,
                                    Q4_HC_LOW as i32,
                                    Q4_HC_D as i32,
                                    b_i32,
                                    1,
                                )?;
                            }
                            let mut mu = mu_buf.ptr;
                            let mut hl = pf_hc_low;
                            let mut hn = pf_hc_norm;
                            let mut out = pf_x;
                            let mut bb = b_i32;
                            let mut a_mix: [*mut c_void; 5] = [
                                (&mut mu as *mut CUdeviceptr).cast(),
                                (&mut hl as *mut CUdeviceptr).cast(),
                                (&mut hn as *mut CUdeviceptr).cast(),
                                (&mut out as *mut CUdeviceptr).cast(),
                                (&mut bb as *mut i32).cast(),
                            ];
                            self.launch(
                                self.fns.hc_up_mix4_b8,
                                (Q4_D / 8) as u32,
                                (b as u32).div_ceil(8),
                                256,
                                &mut a_mix,
                            )?;
                        }
                        (DenseWeight::BlockQuant(md), DenseWeight::BlockQuant(mu)) => {
                            self.run_hc_bq_b(
                                md,
                                mu,
                                hc.block_inj.as_ref(),
                                pf_hc_norm,
                                pf_hc_low,
                                if hc.block_inj.is_some() { pf_hc_inj } else { 0 },
                                pf_x,
                                b_i32,
                            )?;
                        }
                        _ => {
                            return Err(
                                "unsupported mixed HyperConnGpu weights in verify_batch_slots"
                                    .into(),
                            )
                        }
                    }
                    if let Some(pf_ref) = self.pf_scratch.as_ref() {
                        pf_ref.x_q8_src.set(0);
                        pf_ref.x_quant_fmt.set(-1);
                    }
                    Ok(())
                };

                let max_tile_slots = (b * Q4_TOP_K).min(Q4_EXP) as u32;
                let mut gi = 0usize;
                let mut qi = 0usize;
                let mut df2_aux_forked = false;
                for l in 0..self.num_layers {
                    let fold_here = l > 0 && self.layers[l].ple.is_some();
                    if fold_here {
                        self.fold_before_ple(pf_hc, pf_branch, 0, 0, 0, pf_hc_inj, 0, b as i32)?;
                    }
                    // Layer 1 PLE (read-only verify; saves ring entries into dedicated `ple_key_snap`
                    // disjoint from `pf_scratch.phase_arena` so QSA/GDN layers never clobber it, #730).
                    if let Some(ple) = &self.layers[l].ple {
                        self.gemv_b8(
                            ple.key_proj.ptr,
                            pf_ple_emb,
                            ple_key_snap,
                            Q4_HC_D as i32,
                            Q4_D as i32,
                            b_i32,
                            0,
                        )?;
                        self.gemv_b8(
                            ple.value_proj.ptr,
                            pf_ple_emb,
                            pf_ple_val,
                            Q4_D as i32,
                            Q4_D as i32,
                            b_i32,
                            0,
                        )?;
                        let mut hc = pf_hc;
                        let mut kr = ple_key_snap;
                        let mut vr = pf_ple_val;
                        let mut nk = ple.norm_key.ptr;
                        let mut nq = ple.norm_query.ptr;
                        let mut nc = ple.norm_conv.ptr;
                        let mut cw = ple.conv_w.ptr;
                        let mut ch_ptrs = d_slot_ptrs;
                        let mut sp0 = d_slot_pos0;
                        let mut mm = m_i32;
                        let mut zc = self.zero_centered;
                        let mut a: [*mut c_void; 11] = [
                            (&mut hc as *mut CUdeviceptr).cast(),
                            (&mut kr as *mut CUdeviceptr).cast(),
                            (&mut vr as *mut CUdeviceptr).cast(),
                            (&mut nk as *mut CUdeviceptr).cast(),
                            (&mut nq as *mut CUdeviceptr).cast(),
                            (&mut nc as *mut CUdeviceptr).cast(),
                            (&mut cw as *mut CUdeviceptr).cast(),
                            (&mut ch_ptrs as *mut CUdeviceptr).cast(),
                            (&mut sp0 as *mut CUdeviceptr).cast(),
                            (&mut mm as *mut i32).cast(),
                            (&mut zc as *mut i32).cast(),
                        ];
                        self.launch(self.fns.ms_ple_gate_conv_verify, 4, c as u32, 256, &mut a)?;
                    }

                    run_hc_b(&self.layers[l].attn_hc, l > 0 && !fold_here)?;
                    if let Some(df2) = &self.dflash2 {
                        df2.maybe_record_layer_tap(l, false, pf_hc, pf_hc_norm, pf_x, 0, b)?;
                        if df2.maybe_fork_aux_batch(l, false, c, m_per)? {
                            df2_aux_forked = true;
                        }
                    }

                    // Attention
                    match &self.layers[l].attn {
                        AttnLayerGpu::Gdn {
                            in_proj_qkv,
                            in_proj_z,
                            in_proj_a,
                            in_proj_b,
                            conv_w,
                            a_log,
                            dt_bias,
                            norm_w,
                            out_proj,
                            ..
                        } => {
                            let gdn_a_l = gdn_a_base + (gi * snap_max_b * 32 * 4) as u64;
                            let gdn_b_l = gdn_b_base + (gi * snap_max_b * 32 * 4) as u64;
                            let gdn_qkv_raw_l =
                                gdn_qkv_raw_base + (gi * snap_max_b * 8192 * 4) as u64;
                            let gdn_kv_norm_l =
                                gdn_kv_norm_base + (gi * snap_max_b * 6144 * 4) as u64;
                            let fuse_in_i8 = matches!(
                                in_proj_qkv,
                                DenseWeight::Q8 { .. }
                                    | DenseWeight::BlockQuant(dense_quant::BlockQuantGpu {
                                        fmt: dense_quant::Q4DenseFmt::Q8
                                            | dense_quant::Q4DenseFmt::Q6
                                            | dense_quant::Q4DenseFmt::Q4,
                                        ..
                                    })
                            );
                            self.gemv_small_pair_b8_ext(
                                in_proj_a.ptr,
                                in_proj_b.ptr,
                                pf_x,
                                gdn_a_l,
                                gdn_b_l,
                                32,
                                32,
                                Q4_D as i32,
                                b_i32,
                                0,
                                0,
                                if fuse_in_i8 { pf_flist_xq } else { 0 },
                                if fuse_in_i8 { pf_flist_xsc } else { 0 },
                            )?;
                            if fuse_in_i8 {
                                if let Some(pf_ref) = self.pf_scratch.as_ref() {
                                    pf_ref.x_q8_src.set(pf_x);
                                    pf_ref.x_quant_fmt.set(0);
                                }
                            }
                            match (in_proj_qkv, in_proj_z) {
                                (
                                    DenseWeight::BlockQuant(bq_qkv),
                                    DenseWeight::BlockQuant(bq_z),
                                ) if bq_qkv.fmt == bq_z.fmt => {
                                    let (xq_p, xs_p) = if bq_qkv.fmt != dense_quant::Q4DenseFmt::Fp8
                                    {
                                        self.ensure_verify_xq_i8(pf_x, Q4_D as i32, b_i32)?
                                    } else {
                                        (0, 0)
                                    };
                                    self.gemv_bq_multi4_launch(
                                        (bq_qkv, pf_qkv, 8192),
                                        (bq_z, pf_z, 4096),
                                        None,
                                        None,
                                        pf_x,
                                        xq_p,
                                        xs_p,
                                        Q4_D as i32,
                                        b_i32,
                                    )?;
                                }
                                _ => {
                                    self.gemv_dense_b8(
                                        in_proj_qkv,
                                        pf_x,
                                        pf_qkv,
                                        8192,
                                        Q4_D as i32,
                                        b_i32,
                                        0,
                                    )?;
                                    self.gemv_dense_b8(
                                        in_proj_z,
                                        pf_x,
                                        pf_z,
                                        4096,
                                        Q4_D as i32,
                                        b_i32,
                                        0,
                                    )?;
                                }
                            }
                            let gbase = d_slot_ptrs + ((1 + gi * 2) * 32 * 8) as u64;
                            let mut cs_ptrs = gbase;
                            let mut ss_ptrs = gbase + (32 * 8) as u64;
                            {
                                let mut qi_p = pf_qkv;
                                let mut cw = conv_w.ptr;
                                let mut qo_p = pf_qkv;
                                let mut qraw = gdn_qkv_raw_l;
                                let mut kvn = gdn_kv_norm_l;
                                let mut sp0 = d_slot_pos0;
                                let mut mm = m_i32;
                                let mut a_cv: [*mut c_void; 8] = [
                                    (&mut qi_p as *mut CUdeviceptr).cast(),
                                    (&mut cw as *mut CUdeviceptr).cast(),
                                    (&mut cs_ptrs as *mut CUdeviceptr).cast(),
                                    (&mut qo_p as *mut CUdeviceptr).cast(),
                                    (&mut qraw as *mut CUdeviceptr).cast(),
                                    (&mut kvn as *mut CUdeviceptr).cast(),
                                    (&mut sp0 as *mut CUdeviceptr).cast(),
                                    (&mut mm as *mut i32).cast(),
                                ];
                                self.launch_pdl(
                                    self.fns.ms_gdn_conv_norm_verify,
                                    64,
                                    c as u32,
                                    128,
                                    &mut a_cv,
                                )?;
                            }
                            {
                                let mut qn = pf_qkv;
                                let mut ar = gdn_a_l;
                                let mut br = gdn_b_l;
                                let mut al = a_log.ptr;
                                let mut db = dt_bias.ptr;
                                let mut ro = pf_q_rot; // [B, 4096]
                                let mut mm = m_i32;
                                let mut a_vf: [*mut c_void; 8] = [
                                    (&mut qn as *mut CUdeviceptr).cast(),
                                    (&mut ar as *mut CUdeviceptr).cast(),
                                    (&mut br as *mut CUdeviceptr).cast(),
                                    (&mut al as *mut CUdeviceptr).cast(),
                                    (&mut db as *mut CUdeviceptr).cast(),
                                    (&mut ss_ptrs as *mut CUdeviceptr).cast(),
                                    (&mut ro as *mut CUdeviceptr).cast(),
                                    (&mut mm as *mut i32).cast(),
                                ];
                                self.launch_pdl(
                                    self.fns.ms_gdn_verify_8col,
                                    64,
                                    c as u32,
                                    256,
                                    &mut a_vf,
                                )?;
                            }
                            let fuse_gdn_i8 = matches!(
                                out_proj,
                                DenseWeight::Q8 { .. }
                                    | DenseWeight::BlockQuant(dense_quant::BlockQuantGpu {
                                        fmt: dense_quant::Q4DenseFmt::Q8
                                            | dense_quant::Q4DenseFmt::Q6
                                            | dense_quant::Q4DenseFmt::Q4,
                                        ..
                                    })
                            );
                            {
                                let mut ro = pf_q_rot;
                                let mut z = pf_z;
                                let mut nw = norm_w.ptr;
                                let mut ao = pf_attn_out;
                                let mut aob_null: CUdeviceptr = 0;
                                let mut oq = if fuse_gdn_i8 { pf_flist_xq } else { 0 };
                                let mut osc = if fuse_gdn_i8 { pf_flist_xsc } else { 0 };
                                let mut qf = if fuse_gdn_i8 { 0i32 } else { -1i32 };
                                let mut a_on: [*mut c_void; 8] = [
                                    (&mut ro as *mut CUdeviceptr).cast(),
                                    (&mut z as *mut CUdeviceptr).cast(),
                                    (&mut nw as *mut CUdeviceptr).cast(),
                                    (&mut ao as *mut CUdeviceptr).cast(),
                                    (&mut aob_null as *mut CUdeviceptr).cast(),
                                    (&mut oq as *mut CUdeviceptr).cast(),
                                    (&mut osc as *mut CUdeviceptr).cast(),
                                    (&mut qf as *mut i32).cast(),
                                ];
                                self.launch_pdl(
                                    self.fns.pf_gdn_out_norm,
                                    32,
                                    b as u32,
                                    128,
                                    &mut a_on,
                                )?;
                            }
                            if let Some(pf_ref) = self.pf_scratch.as_ref() {
                                if fuse_gdn_i8 {
                                    pf_ref.x_q8_src.set(pf_attn_out);
                                    pf_ref.x_quant_fmt.set(0);
                                } else {
                                    pf_ref.x_q8_src.set(0);
                                    pf_ref.x_quant_fmt.set(-1);
                                }
                            }
                            self.gemv_dense_b8(
                                out_proj,
                                pf_attn_out,
                                pf_branch,
                                Q4_D as i32,
                                4096,
                                b_i32,
                                0,
                            )?;
                            if let Some(pf_ref) = self.pf_scratch.as_ref() {
                                pf_ref.x_q8_src.set(0);
                                pf_ref.x_quant_fmt.set(-1);
                            }
                            gi += 1;
                        }
                        AttnLayerGpu::Qsa {
                            q_proj,
                            k_proj,
                            v_proj,
                            q_norm,
                            k_norm,
                            o_proj,
                            index_qk_proj,
                            idx_q_norm,
                            idx_k_norm,
                            ..
                        } => {
                            match (q_proj, k_proj, v_proj) {
                                (
                                    DenseWeight::BlockQuant(bq_q),
                                    DenseWeight::BlockQuant(bq_k),
                                    DenseWeight::BlockQuant(bq_v),
                                ) if bq_q.fmt == bq_k.fmt && bq_q.fmt == bq_v.fmt => {
                                    let (xq_p, xs_p) = if bq_q.fmt != dense_quant::Q4DenseFmt::Fp8 {
                                        self.ensure_verify_xq_i8(pf_x, Q4_D as i32, b_i32)?
                                    } else {
                                        (0, 0)
                                    };
                                    self.gemv_bq_multi4_launch(
                                        (bq_q, pf_qkv, 8192),
                                        (bq_k, pf_k_tmp, 512),
                                        Some((bq_v, pf_v_tmp, 512)),
                                        None,
                                        pf_x,
                                        xq_p,
                                        xs_p,
                                        Q4_D as i32,
                                        b_i32,
                                    )?;
                                }
                                _ => {
                                    self.gemv_dense_b8(
                                        q_proj,
                                        pf_x,
                                        pf_qkv,
                                        8192,
                                        Q4_D as i32,
                                        b_i32,
                                        0,
                                    )?;
                                    self.gemv_dense_b8(
                                        k_proj,
                                        pf_x,
                                        pf_k_tmp,
                                        512,
                                        Q4_D as i32,
                                        b_i32,
                                        0,
                                    )?;
                                    self.gemv_dense_b8(
                                        v_proj,
                                        pf_x,
                                        pf_v_tmp,
                                        512,
                                        Q4_D as i32,
                                        b_i32,
                                        0,
                                    )?;
                                }
                            }
                            let qbase = d_slot_ptrs + ((qsa_ptr_base + qi * 6) * 32 * 8) as u64;
                            let mut kc_ptrs = qbase;
                            let mut vc_ptrs = qbase + (32 * 8) as u64;
                            let mut ks_ptrs = qbase + (64 * 8) as u64;
                            let mut vs_ptrs = qbase + (96 * 8) as u64;
                            let mut irk_ptrs = qbase + (128 * 8) as u64;
                            let mut ibk_ptrs = qbase + (160 * 8) as u64;
                            // Issue #669 Track 2: Always maintain QSA `idx_block_k` + raw-k snap so
                            // `pos = 2040..2060` boundary crossings and `>= 2048` Sparse QSA are 0-ULP!
                            if let (Some(iqp), Some(iqn), Some(ikn)) =
                                (index_qk_proj, idx_q_norm, idx_k_norm)
                            {
                                self.gemv_dense_b8(
                                    iqp,
                                    pf_x,
                                    pf_qkv_norm,
                                    640,
                                    Q4_D as i32,
                                    b_i32,
                                    0,
                                )?;
                                let mut ip = pf_qkv_norm;
                                let mut qnw = iqn.ptr;
                                let mut knw = ikn.ptr;
                                let mut ifr = self.inv_freq32.ptr;
                                let mut sm = d_metas_base;
                                let mut mm = m_i32;
                                let mut zc = self.zero_centered;
                                let mut iqo: CUdeviceptr =
                                    if any_sparse { qsa_idx_q_b_ptr } else { 0 };
                                let mut rk_snap =
                                    qsa_idx_k_snap_base + (qi * snap_max_b * 128 * 4) as u64;
                                let mut ia: [*mut c_void; 11] = [
                                    (&mut ip as *mut CUdeviceptr).cast(),
                                    (&mut qnw as *mut CUdeviceptr).cast(),
                                    (&mut knw as *mut CUdeviceptr).cast(),
                                    (&mut ifr as *mut CUdeviceptr).cast(),
                                    (&mut irk_ptrs as *mut CUdeviceptr).cast(),
                                    (&mut ibk_ptrs as *mut CUdeviceptr).cast(),
                                    (&mut sm as *mut CUdeviceptr).cast(),
                                    (&mut mm as *mut i32).cast(),
                                    (&mut zc as *mut i32).cast(),
                                    (&mut iqo as *mut CUdeviceptr).cast(),
                                    (&mut rk_snap as *mut CUdeviceptr).cast(),
                                ];
                                self.launch_pdl(
                                    self.fns.ms_qsa_idx_prep_m,
                                    5,
                                    b as u32,
                                    128,
                                    &mut ia,
                                )?;
                            }
                            {
                                let mut qp = pf_qkv;
                                let mut kp = pf_k_tmp;
                                let mut vp = pf_v_tmp;
                                let mut qn = q_norm.ptr;
                                let mut kn = k_norm.ptr;
                                let mut ifr = self.inv_freq32.ptr;
                                let mut qo = pf_q_rot;
                                let mut qg = pf_q_gate;
                                let mut sm = d_metas_base;
                                let mut mm = m_i32;
                                let mut ki8 = self.kv_mode;
                                let mut zc = self.zero_centered;
                                let mut args: [*mut c_void; 16] = [
                                    (&mut qp as *mut CUdeviceptr).cast(),
                                    (&mut kp as *mut CUdeviceptr).cast(),
                                    (&mut vp as *mut CUdeviceptr).cast(),
                                    (&mut qn as *mut CUdeviceptr).cast(),
                                    (&mut kn as *mut CUdeviceptr).cast(),
                                    (&mut ifr as *mut CUdeviceptr).cast(),
                                    (&mut qo as *mut CUdeviceptr).cast(),
                                    (&mut qg as *mut CUdeviceptr).cast(),
                                    (&mut kc_ptrs as *mut CUdeviceptr).cast(),
                                    (&mut vc_ptrs as *mut CUdeviceptr).cast(),
                                    (&mut ks_ptrs as *mut CUdeviceptr).cast(),
                                    (&mut vs_ptrs as *mut CUdeviceptr).cast(),
                                    (&mut sm as *mut CUdeviceptr).cast(),
                                    (&mut mm as *mut i32).cast(),
                                    (&mut ki8 as *mut i32).cast(),
                                    (&mut zc as *mut i32).cast(),
                                ];
                                self.launch_pdl(
                                    self.fns.ms_qsa_norm_rope_kv_write_m,
                                    18,
                                    b as u32,
                                    256,
                                    &mut args,
                                )?;
                            }
                            let fuse_qsa_i8 = matches!(
                                o_proj,
                                DenseWeight::Q8 { .. }
                                    | DenseWeight::BlockQuant(dense_quant::BlockQuantGpu {
                                        fmt: dense_quant::Q4DenseFmt::Q8
                                            | dense_quant::Q4DenseFmt::Q6
                                            | dense_quant::Q4DenseFmt::Q4,
                                        ..
                                    })
                            );
                            let max_blocks = (self.max_ctx >> 2) + 16;
                            let score_ctas = (max_blocks.div_ceil(8)).min(512) as u32;
                            let m_u = (m_i32 as usize).max(1);
                            let use_fused_qsa_1598 = self.qsa_fused_verify
                                && low_ir::q4_ms_qsa_fused_eligible_1598_ir(
                                    b as u64,
                                    2,
                                    self.sm_count as u64,
                                    self.kv_mode as u64,
                                    false,
                                );
                            if use_fused_qsa_1598 {
                                // #1598: Zero-scratch single-CTA fused multi-span QSA verify (`+0 B` extra VRAM).
                                // Alias unused `ms_scr.d_split_out` (`>= 16 MiB`) for `sel_blocks[b, 512]` (`<= 1 MiB`),
                                // then launch ONE single fused attention + q_gate (+ optional INT8 quant) kernel
                                // across all `b` rows (`Grid = (2, 1, b)`), eliminating `split_out`/`split_ml` DRAM
                                // traffic and all `q4_qsa_attn_reduce_s32_*` launches!
                                let mut sel_all_ptr: CUdeviceptr = 0;
                                if any_sparse && index_qk_proj.is_some() {
                                    let rows_per_chunk = (32usize / m_u).max(1) * m_u;
                                    let mut r0 = 0usize;
                                    while low_ir::ms_lt_u64_1403_ir(r0 as u64, b as u64) {
                                        let sub = (b - r0).min(rows_per_chunk);
                                        let mut iqo = qsa_idx_q_b_ptr;
                                        let mut sm = d_metas_base;
                                        let mut r0_i = r0 as i32;
                                        let mut mm = m_i32;
                                        let mut mstride = max_blocks as i32;
                                        let mut isc = ms_scr.d_idx_scores.ptr;
                                        let n_slots_sub = sub / m_u;
                                        let q_groups_per_slot = m_u.div_ceil(8);
                                        if low_ir::ms_count_pos_1403_ir(pfx_len as u64) {
                                            let (_, _, _, _, mut pfx_ibk) =
                                                self.qsa_prefix_ptrs(pfx_owner, qi);
                                            let mut pfx_blks = (pfx_len / 4) as i32;
                                            let mut sap: [*mut c_void; 9] = [
                                                (&mut iqo as *mut CUdeviceptr).cast(),
                                                (&mut ibk_ptrs as *mut CUdeviceptr).cast(),
                                                (&mut sm as *mut CUdeviceptr).cast(),
                                                (&mut r0_i as *mut i32).cast(),
                                                (&mut mm as *mut i32).cast(),
                                                (&mut mstride as *mut i32).cast(),
                                                (&mut isc as *mut CUdeviceptr).cast(),
                                                (&mut pfx_ibk as *mut CUdeviceptr).cast(),
                                                (&mut pfx_blks as *mut i32).cast(),
                                            ];
                                            self.launch_pdl(
                                                self.fns.ms_qsa_score_blocks_prefix_m,
                                                score_ctas,
                                                (n_slots_sub * q_groups_per_slot) as u32,
                                                256,
                                                &mut sap,
                                            )?;
                                        } else {
                                            let mut sa: [*mut c_void; 7] = [
                                                (&mut iqo as *mut CUdeviceptr).cast(),
                                                (&mut ibk_ptrs as *mut CUdeviceptr).cast(),
                                                (&mut sm as *mut CUdeviceptr).cast(),
                                                (&mut r0_i as *mut i32).cast(),
                                                (&mut mm as *mut i32).cast(),
                                                (&mut mstride as *mut i32).cast(),
                                                (&mut isc as *mut CUdeviceptr).cast(),
                                            ];
                                            self.launch_pdl(
                                                self.fns.ms_qsa_score_blocks_m,
                                                score_ctas,
                                                (n_slots_sub * q_groups_per_slot) as u32,
                                                256,
                                                &mut sa,
                                            )?;
                                        }
                                        let mut sm_sub = d_metas_base + (r0 * 2 * 4) as u64;
                                        let mut sp_zero = 0i32;
                                        let mut sb = ms_scr.d_split_out.ptr + (r0 * 512 * 4) as u64;
                                        let mut ra: [*mut c_void; 5] = [
                                            (&mut isc as *mut CUdeviceptr).cast(),
                                            (&mut sp_zero as *mut i32).cast(),
                                            (&mut mstride as *mut i32).cast(),
                                            (&mut sb as *mut CUdeviceptr).cast(),
                                            (&mut sm_sub as *mut CUdeviceptr).cast(),
                                        ];
                                        self.launch_qsa_select_top512(
                                            sub as u32, max_blocks, &mut ra,
                                        )?;
                                        r0 += rows_per_chunk;
                                    }
                                    sel_all_ptr = ms_scr.d_split_out.ptr;
                                }
                                let (mut pk, mut pv, mut pks, mut pvs, _) =
                                    if low_ir::ms_count_pos_1403_ir(pfx_len as u64) {
                                        self.qsa_prefix_ptrs(pfx_owner, qi)
                                    } else {
                                        (0, 0, 0, 0, 0)
                                    };
                                let mut qo = pf_q_rot;
                                let mut qg = pf_q_gate;
                                let mut sm = d_metas_base;
                                let mut plen_i32 = pfx_len as i32;
                                let mut mm = m_i32;
                                let mut ki8 = self.qsa_kv_flags();
                                let mut out = pf_attn_out;
                                let mut oq = if fuse_qsa_i8 { pf_flist_xq } else { 0 };
                                let mut osc = if fuse_qsa_i8 { pf_flist_xsc } else { 0 };
                                let mut af: [*mut c_void; 18] = [
                                    (&mut qo as *mut CUdeviceptr).cast(),
                                    (&mut qg as *mut CUdeviceptr).cast(),
                                    (&mut kc_ptrs as *mut CUdeviceptr).cast(),
                                    (&mut vc_ptrs as *mut CUdeviceptr).cast(),
                                    (&mut ks_ptrs as *mut CUdeviceptr).cast(),
                                    (&mut vs_ptrs as *mut CUdeviceptr).cast(),
                                    (&mut sm as *mut CUdeviceptr).cast(),
                                    (&mut sel_all_ptr as *mut CUdeviceptr).cast(),
                                    (&mut pk as *mut CUdeviceptr).cast(),
                                    (&mut pv as *mut CUdeviceptr).cast(),
                                    (&mut pks as *mut CUdeviceptr).cast(),
                                    (&mut pvs as *mut CUdeviceptr).cast(),
                                    (&mut plen_i32 as *mut i32).cast(),
                                    (&mut mm as *mut i32).cast(),
                                    (&mut ki8 as *mut i32).cast(),
                                    (&mut out as *mut CUdeviceptr).cast(),
                                    (&mut oq as *mut CUdeviceptr).cast(),
                                    (&mut osc as *mut CUdeviceptr).cast(),
                                ];
                                let f = if fuse_qsa_i8 {
                                    self.fns.ms_qsa_attn_i8_fused_i8
                                } else {
                                    self.fns.ms_qsa_attn_i8_fused_f32
                                };
                                self.launch_pdl_3d(f, 2, 1, b as u32, 64, &mut af)?;
                            } else {
                                let chunk_cap = if any_sparse { 32 } else { ms_scr.split_rows };
                                let rows_per_chunk = (chunk_cap / m_u).max(1) * m_u;
                                let mut r0 = 0usize;
                                while low_ir::ms_lt_u64_1403_ir(r0 as u64, b as u64) {
                                    let sub = (b - r0).min(rows_per_chunk);
                                    let mut sel_ptr: CUdeviceptr = 0;
                                    if any_sparse && index_qk_proj.is_some() {
                                        let mut iqo = qsa_idx_q_b_ptr;
                                        let mut sm = d_metas_base;
                                        let mut r0_i = r0 as i32;
                                        let mut mm = m_i32;
                                        let mut mstride = max_blocks as i32;
                                        let mut isc = ms_scr.d_idx_scores.ptr;
                                        let mut sa: [*mut c_void; 7] = [
                                            (&mut iqo as *mut CUdeviceptr).cast(),
                                            (&mut ibk_ptrs as *mut CUdeviceptr).cast(),
                                            (&mut sm as *mut CUdeviceptr).cast(),
                                            (&mut r0_i as *mut i32).cast(),
                                            (&mut mm as *mut i32).cast(),
                                            (&mut mstride as *mut i32).cast(),
                                            (&mut isc as *mut CUdeviceptr).cast(),
                                        ];
                                        let n_slots_sub = sub / m_u;
                                        let q_groups_per_slot = m_u.div_ceil(8);
                                        if low_ir::ms_count_pos_1403_ir(pfx_len as u64) {
                                            let (_, _, _, _, mut pfx_ibk) =
                                                self.qsa_prefix_ptrs(pfx_owner, qi);
                                            let mut pfx_blks = (pfx_len / 4) as i32;
                                            let mut sap: [*mut c_void; 9] = [
                                                (&mut iqo as *mut CUdeviceptr).cast(),
                                                (&mut ibk_ptrs as *mut CUdeviceptr).cast(),
                                                (&mut sm as *mut CUdeviceptr).cast(),
                                                (&mut r0_i as *mut i32).cast(),
                                                (&mut mm as *mut i32).cast(),
                                                (&mut mstride as *mut i32).cast(),
                                                (&mut isc as *mut CUdeviceptr).cast(),
                                                (&mut pfx_ibk as *mut CUdeviceptr).cast(),
                                                (&mut pfx_blks as *mut i32).cast(),
                                            ];
                                            self.launch_pdl(
                                                self.fns.ms_qsa_score_blocks_prefix_m,
                                                score_ctas,
                                                (n_slots_sub * q_groups_per_slot) as u32,
                                                256,
                                                &mut sap,
                                            )?;
                                        } else {
                                            self.launch_pdl(
                                                self.fns.ms_qsa_score_blocks_m,
                                                score_ctas,
                                                (n_slots_sub * q_groups_per_slot) as u32,
                                                256,
                                                &mut sa,
                                            )?;
                                        }
                                        let mut sm_sub = d_metas_base + (r0 * 2 * 4) as u64;
                                        let mut sp_zero = 0i32;
                                        let mut sb = ms_scr.d_sel_blocks.ptr;
                                        let mut ra: [*mut c_void; 5] = [
                                            (&mut isc as *mut CUdeviceptr).cast(),
                                            (&mut sp_zero as *mut i32).cast(),
                                            (&mut mstride as *mut i32).cast(),
                                            (&mut sb as *mut CUdeviceptr).cast(),
                                            (&mut sm_sub as *mut CUdeviceptr).cast(),
                                        ];
                                        self.launch_qsa_select_top512(
                                            sub as u32, max_blocks, &mut ra,
                                        )?;
                                        sel_ptr = ms_scr.d_sel_blocks.ptr;
                                    }
                                    let mut qo = pf_q_rot;
                                    let mut so = ms_scr.d_split_out.ptr;
                                    let mut sml = ms_scr.d_split_ml.ptr;
                                    let mut sm = d_metas_base;
                                    let mut r0_i = r0 as i32;
                                    let mut mm = m_i32;
                                    let mut ki8 = self.qsa_kv_flags();
                                    let mut a2: [*mut c_void; 12] = [
                                        (&mut qo as *mut CUdeviceptr).cast(),
                                        (&mut kc_ptrs as *mut CUdeviceptr).cast(),
                                        (&mut vc_ptrs as *mut CUdeviceptr).cast(),
                                        (&mut ks_ptrs as *mut CUdeviceptr).cast(),
                                        (&mut vs_ptrs as *mut CUdeviceptr).cast(),
                                        (&mut so as *mut CUdeviceptr).cast(),
                                        (&mut sml as *mut CUdeviceptr).cast(),
                                        (&mut sm as *mut CUdeviceptr).cast(),
                                        (&mut r0_i as *mut i32).cast(),
                                        (&mut mm as *mut i32).cast(),
                                        (&mut ki8 as *mut i32).cast(),
                                        (&mut sel_ptr as *mut CUdeviceptr).cast(),
                                    ];
                                    let (mut pk, mut pv, mut pks, mut pvs, _) =
                                        if low_ir::ms_count_pos_1403_ir(pfx_len as u64) {
                                            self.qsa_prefix_ptrs(pfx_owner, qi)
                                        } else {
                                            (0, 0, 0, 0, 0)
                                        };
                                    let mut plen_i32 = pfx_len as i32;
                                    if any_sparse && self.use_qsa_nvfp4_tc_decode() {
                                        if low_ir::ms_count_pos_1403_ir(pfx_len as u64) {
                                            let mut ap: [*mut c_void; 17] = [
                                                (&mut qo as *mut CUdeviceptr).cast(),
                                                (&mut kc_ptrs as *mut CUdeviceptr).cast(),
                                                (&mut vc_ptrs as *mut CUdeviceptr).cast(),
                                                (&mut ks_ptrs as *mut CUdeviceptr).cast(),
                                                (&mut vs_ptrs as *mut CUdeviceptr).cast(),
                                                (&mut so as *mut CUdeviceptr).cast(),
                                                (&mut sml as *mut CUdeviceptr).cast(),
                                                (&mut sm as *mut CUdeviceptr).cast(),
                                                (&mut r0_i as *mut i32).cast(),
                                                (&mut mm as *mut i32).cast(),
                                                (&mut ki8 as *mut i32).cast(),
                                                (&mut sel_ptr as *mut CUdeviceptr).cast(),
                                                (&mut pk as *mut CUdeviceptr).cast(),
                                                (&mut pv as *mut CUdeviceptr).cast(),
                                                (&mut pks as *mut CUdeviceptr).cast(),
                                                (&mut pvs as *mut CUdeviceptr).cast(),
                                                (&mut plen_i32 as *mut i32).cast(),
                                            ];
                                            self.launch_pdl_3d(
                                                self.fns.ms_qsa_attn_decode_m_nvfp4_tc_prefix,
                                                2,
                                                32,
                                                sub as u32,
                                                128,
                                                &mut ap,
                                            )?;
                                        } else {
                                            self.launch_pdl_3d(
                                                self.fns.ms_qsa_attn_decode_m_nvfp4_tc,
                                                2,
                                                32,
                                                sub as u32,
                                                128,
                                                &mut a2,
                                            )?;
                                        }
                                    } else if !any_sparse
                                        && !low_ir::ms_lt_u64_1403_ir(m_u as u64, 4)
                                        && m_u.is_multiple_of(4)
                                    {
                                        let mut a4: [*mut c_void; 16] = [
                                            (&mut qo as *mut CUdeviceptr).cast(),
                                            (&mut kc_ptrs as *mut CUdeviceptr).cast(),
                                            (&mut vc_ptrs as *mut CUdeviceptr).cast(),
                                            (&mut ks_ptrs as *mut CUdeviceptr).cast(),
                                            (&mut vs_ptrs as *mut CUdeviceptr).cast(),
                                            (&mut so as *mut CUdeviceptr).cast(),
                                            (&mut sml as *mut CUdeviceptr).cast(),
                                            (&mut sm as *mut CUdeviceptr).cast(),
                                            (&mut r0_i as *mut i32).cast(),
                                            (&mut mm as *mut i32).cast(),
                                            (&mut ki8 as *mut i32).cast(),
                                            (&mut pk as *mut CUdeviceptr).cast(),
                                            (&mut pv as *mut CUdeviceptr).cast(),
                                            (&mut pks as *mut CUdeviceptr).cast(),
                                            (&mut pvs as *mut CUdeviceptr).cast(),
                                            (&mut plen_i32 as *mut i32).cast(),
                                        ];
                                        self.launch_pdl_3d(
                                            self.fns.ms_qsa_attn_verify_dense_4q_prefix,
                                            2,
                                            32,
                                            (sub / 4) as u32,
                                            256,
                                            &mut a4,
                                        )?;
                                    } else if !any_sparse
                                        && !low_ir::ms_count_pos_1403_ir(pfx_len as u64)
                                        && !low_ir::ms_lt_u64_1403_ir(m_u as u64, 2)
                                        && m_u.is_multiple_of(2)
                                    {
                                        self.launch_pdl_3d(
                                            self.fns.ms_qsa_attn_verify_dense_2q,
                                            2,
                                            32,
                                            (sub / 2) as u32,
                                            256,
                                            &mut a2[..11],
                                        )?;
                                    } else if low_ir::ms_count_pos_1403_ir(pfx_len as u64) {
                                        let mut ap: [*mut c_void; 17] = [
                                            (&mut qo as *mut CUdeviceptr).cast(),
                                            (&mut kc_ptrs as *mut CUdeviceptr).cast(),
                                            (&mut vc_ptrs as *mut CUdeviceptr).cast(),
                                            (&mut ks_ptrs as *mut CUdeviceptr).cast(),
                                            (&mut vs_ptrs as *mut CUdeviceptr).cast(),
                                            (&mut so as *mut CUdeviceptr).cast(),
                                            (&mut sml as *mut CUdeviceptr).cast(),
                                            (&mut sm as *mut CUdeviceptr).cast(),
                                            (&mut r0_i as *mut i32).cast(),
                                            (&mut mm as *mut i32).cast(),
                                            (&mut ki8 as *mut i32).cast(),
                                            (&mut sel_ptr as *mut CUdeviceptr).cast(),
                                            (&mut pk as *mut CUdeviceptr).cast(),
                                            (&mut pv as *mut CUdeviceptr).cast(),
                                            (&mut pks as *mut CUdeviceptr).cast(),
                                            (&mut pvs as *mut CUdeviceptr).cast(),
                                            (&mut plen_i32 as *mut i32).cast(),
                                        ];
                                        self.launch_pdl_3d(
                                            self.fns.ms_qsa_attn_decode_m_prefix,
                                            2,
                                            32,
                                            sub as u32,
                                            256,
                                            &mut ap,
                                        )?;
                                    } else {
                                        self.launch_pdl_3d(
                                            self.fns.ms_qsa_attn_decode_m,
                                            2,
                                            32,
                                            sub as u32,
                                            256,
                                            &mut a2,
                                        )?;
                                    }
                                    let mut qg = pf_q_gate + (r0 * 4096 * 4) as u64;
                                    let mut out = pf_attn_out + (r0 * 4096 * 4) as u64;
                                    let mut oq = if fuse_qsa_i8 {
                                        pf_flist_xq + (r0 * 1024 * 4) as u64
                                    } else {
                                        0
                                    };
                                    let mut osc = if fuse_qsa_i8 {
                                        pf_flist_xsc + (r0 * 32 * 4) as u64
                                    } else {
                                        0
                                    };
                                    let mut r_flags = self.qsa_reduce_flags(32);
                                    let mut a3: [*mut c_void; 7] = [
                                        (&mut so as *mut CUdeviceptr).cast(),
                                        (&mut sml as *mut CUdeviceptr).cast(),
                                        (&mut qg as *mut CUdeviceptr).cast(),
                                        (&mut out as *mut CUdeviceptr).cast(),
                                        (&mut oq as *mut CUdeviceptr).cast(),
                                        (&mut osc as *mut CUdeviceptr).cast(),
                                        (&mut r_flags as *mut i32).cast(),
                                    ];
                                    self.launch_pdl(
                                        self.qsa_reduce_s32_fn(fuse_qsa_i8),
                                        16,
                                        sub as u32,
                                        256,
                                        &mut a3,
                                    )?;
                                    r0 += rows_per_chunk;
                                }
                            }
                            if let Some(pf_ref) = self.pf_scratch.as_ref() {
                                if fuse_qsa_i8 {
                                    pf_ref.x_q8_src.set(pf_attn_out);
                                    pf_ref.x_quant_fmt.set(0);
                                } else {
                                    pf_ref.x_q8_src.set(0);
                                    pf_ref.x_quant_fmt.set(-1);
                                }
                            }
                            self.gemv_dense_b8(
                                o_proj,
                                pf_attn_out,
                                pf_branch,
                                Q4_D as i32,
                                4096,
                                b_i32,
                                0,
                            )?;
                            if let Some(pf_ref) = self.pf_scratch.as_ref() {
                                pf_ref.x_q8_src.set(0);
                                pf_ref.x_quant_fmt.set(-1);
                            }
                            qi += 1;
                        }
                    }

                    // MLP HC + Router + Shared + Grouped `0-ULP` MoE across `B = C * M` rows
                    run_hc_b(&self.layers[l].mlp_hc, true)?;
                    if let Some(df2) = &self.dflash2 {
                        df2.maybe_record_layer_tap(l, true, pf_hc, pf_hc_norm, pf_x, 0, b)?;
                        if df2.maybe_fork_aux_batch(l, true, c, m_per)? {
                            df2_aux_forked = true;
                        }
                    }
                    let layer = &self.layers[l];
                    self.gemv_small_pair_b8(
                        layer.router_gate.ptr,
                        layer.shared_gate.ptr,
                        pf_x,
                        pf_router_logits,
                        pf_sh_gate,
                        Q4_EXP as i32,
                        1,
                        Q4_D as i32,
                        b_i32,
                        0,
                        0,
                    )?;
                    {
                        let fuse_r_i8 = matches!(
                            &layer.shared_gate_proj,
                            DenseWeight::Q8 { .. }
                                | DenseWeight::BlockQuant(dense_quant::BlockQuantGpu {
                                    fmt: dense_quant::Q4DenseFmt::Q8
                                        | dense_quant::Q4DenseFmt::Q6
                                        | dense_quant::Q4DenseFmt::Q4,
                                    ..
                                })
                        );
                        let mut rl = pf_router_logits;
                        let mut ids = pf_top8_ids;
                        let mut ws = pf_top8_w;
                        let mut xf = if fuse_r_i8 { pf_x } else { 0 };
                        let mut xq = if fuse_r_i8 { pf_flist_xq } else { 0 };
                        let mut xs = if fuse_r_i8 { pf_flist_xsc } else { 0 };
                        let mut ar: [*mut c_void; 6] = [
                            (&mut rl as *mut CUdeviceptr).cast(),
                            (&mut ids as *mut CUdeviceptr).cast(),
                            (&mut ws as *mut CUdeviceptr).cast(),
                            (&mut xf as *mut CUdeviceptr).cast(),
                            (&mut xq as *mut CUdeviceptr).cast(),
                            (&mut xs as *mut CUdeviceptr).cast(),
                        ];
                        self.launch_pdl(self.fns.pf_moe_router_top8, b as u32, 1, 256, &mut ar)?;
                        let is_res_moe = layer.moe.is_resident();
                        if matches!(layer.moe, MoeWeightsGpu::Nvfp4 { .. })
                            && low_ir::ms_bevy_verify_eligible_1660_ir(
                                u64::from(is_res_moe),
                                u64::from(self.bevy_enabled),
                                b as u64,
                            )
                        {
                            self.prefetch_bevy_router_async(l, pf_top8_ids, b)?;
                        }
                        if fuse_r_i8 {
                            if let Some(pf_ref) = self.pf_scratch.as_ref() {
                                pf_ref.x_q8_src.set(pf_x);
                                pf_ref.x_quant_fmt.set(0);
                            }
                        }
                    }
                    let fuse_sh_down_i8 = b >= 32
                        && matches!(
                            &layer.shared_down_proj,
                            DenseWeight::BlockQuant(dense_quant::BlockQuantGpu {
                                fmt: dense_quant::Q4DenseFmt::Q8
                                    | dense_quant::Q4DenseFmt::Q6
                                    | dense_quant::Q4DenseFmt::Q4,
                                ..
                            })
                        );
                    let mut did_fused_sh_down = false;
                    match (
                        &layer.shared_gate_proj,
                        &layer.shared_up_proj,
                        &layer.shared_down_proj,
                    ) {
                        (
                            DenseWeight::BlockQuant(gb),
                            DenseWeight::BlockQuant(ub),
                            DenseWeight::BlockQuant(db),
                        ) if b >= 192
                            && gb.fmt == dense_quant::Q4DenseFmt::Q8
                            && ub.fmt == dense_quant::Q4DenseFmt::Q8
                            && matches!(
                                db.fmt,
                                dense_quant::Q4DenseFmt::Q8
                                    | dense_quant::Q4DenseFmt::Q6
                                    | dense_quant::Q4DenseFmt::Q4
                            ) =>
                        {
                            // Issue #770: Fused `shared_gate + shared_up + SwiGLU + quant_i8(mid)` in 1 TC launch
                            // using disjoint `(pf.x_q8, pf.x_sc)` for `mid` output (`0` WAR race, `100% 0-ULP`!).
                            let (mut xq, mut xs) =
                                self.ensure_verify_xq_i8(pf_x, Q4_D as i32, b_i32)?;
                            let (mut mq, mut ms) = {
                                let pf_ref = self.pf_scratch.as_ref().unwrap();
                                (pf_ref.x_q8.ptr, pf_ref.x_sc.ptr)
                            };
                            let mut wgi = gb.main.ptr;
                            let mut wgs = gb.scales_f16.ptr;
                            let mut wui = ub.main.ptr;
                            let mut wus = ub.scales_f16.ptr;
                            let mut mv = b_i32;
                            let mut qf = 0i32;
                            let mut args: [*mut c_void; 10] = [
                                (&mut wgi as *mut CUdeviceptr).cast(),
                                (&mut wgs as *mut CUdeviceptr).cast(),
                                (&mut wui as *mut CUdeviceptr).cast(),
                                (&mut wus as *mut CUdeviceptr).cast(),
                                (&mut xq as *mut CUdeviceptr).cast(),
                                (&mut xs as *mut CUdeviceptr).cast(),
                                (&mut mq as *mut CUdeviceptr).cast(),
                                (&mut ms as *mut CUdeviceptr).cast(),
                                (&mut mv as *mut i32).cast(),
                                (&mut qf as *mut i32).cast(),
                            ];
                            self.launch_pdl_dyn(
                                self.fns.pf_shared_gate_up_swiglu_w8a8,
                                4,
                                (b as u32).div_ceil(64),
                                256,
                                51_712,
                                false,
                                &mut args,
                            )?;
                            self.gemv_bq_launch(
                                db,
                                pf_sh_mid,
                                mq,
                                ms,
                                pf_sh_out,
                                Q4_D as i32,
                                Q4_MOE_FF as i32,
                                b_i32,
                                0,
                            )?;
                            did_fused_sh_down = true;
                        }
                        (DenseWeight::BlockQuant(gb), DenseWeight::BlockQuant(ub), _)
                            if gb.fmt == ub.fmt && b < 96 =>
                        {
                            let (mut xq, mut xs) = if gb.fmt != dense_quant::Q4DenseFmt::Fp8 {
                                self.ensure_verify_xq_i8(pf_x, Q4_D as i32, b_i32)?
                            } else {
                                (0, 0)
                            };
                            let mut wgm = gb.main.ptr;
                            let mut wga = gb.aux.as_ref().map_or(0, |buf| buf.ptr);
                            let mut wgs = gb.scales_f16.ptr;
                            let mut wum = ub.main.ptr;
                            let mut wua = ub.aux.as_ref().map_or(0, |buf| buf.ptr);
                            let mut wus = ub.scales_f16.ptr;
                            let mut xf = pf_x;
                            let mut o = pf_sh_mid;
                            let mut rows = Q4_MOE_FF as i32;
                            let mut cols = Q4_D as i32;
                            let mut bb = b_i32;
                            let mut fmt = gb.fmt.as_kernel_fmt().unwrap_or(0);
                            let mut asw: [*mut c_void; 14] = [
                                (&mut wgm as *mut CUdeviceptr).cast(),
                                (&mut wga as *mut CUdeviceptr).cast(),
                                (&mut wgs as *mut CUdeviceptr).cast(),
                                (&mut wum as *mut CUdeviceptr).cast(),
                                (&mut wua as *mut CUdeviceptr).cast(),
                                (&mut wus as *mut CUdeviceptr).cast(),
                                (&mut xf as *mut CUdeviceptr).cast(),
                                (&mut xq as *mut CUdeviceptr).cast(),
                                (&mut xs as *mut CUdeviceptr).cast(),
                                (&mut o as *mut CUdeviceptr).cast(),
                                (&mut rows as *mut i32).cast(),
                                (&mut cols as *mut i32).cast(),
                                (&mut bb as *mut i32).cast(),
                                (&mut fmt as *mut i32).cast(),
                            ];
                            self.launch(
                                self.fns.bq_shared_gate_up_swiglu_b8,
                                (Q4_MOE_FF / 2) as u32,
                                (b as u32).div_ceil(8),
                                256,
                                &mut asw,
                            )?;
                        }
                        _ => {
                            self.gemv_dense_b8(
                                &layer.shared_gate_proj,
                                pf_x,
                                pf_sh_g,
                                Q4_MOE_FF as i32,
                                Q4_D as i32,
                                b_i32,
                                0,
                            )?;
                            self.gemv_dense_b8(
                                &layer.shared_up_proj,
                                pf_x,
                                pf_sh_u,
                                Q4_MOE_FF as i32,
                                Q4_D as i32,
                                b_i32,
                                0,
                            )?;
                            let mut g = pf_sh_g;
                            let mut u = pf_sh_u;
                            let mut o = pf_sh_mid;
                            let mut ob_null: CUdeviceptr = 0;
                            let mut oq_p = if fuse_sh_down_i8 { pf_flist_xq } else { 0 };
                            let mut osc_p = if fuse_sh_down_i8 { pf_flist_xsc } else { 0 };
                            let mut qf = if fuse_sh_down_i8 { 0i32 } else { -1i32 };
                            let mut asw: [*mut c_void; 7] = [
                                (&mut g as *mut CUdeviceptr).cast(),
                                (&mut u as *mut CUdeviceptr).cast(),
                                (&mut o as *mut CUdeviceptr).cast(),
                                (&mut ob_null as *mut CUdeviceptr).cast(),
                                (&mut oq_p as *mut CUdeviceptr).cast(),
                                (&mut osc_p as *mut CUdeviceptr).cast(),
                                (&mut qf as *mut i32).cast(),
                            ];
                            self.launch(self.fns.pf_shared_swiglu, 1, b as u32, 128, &mut asw)?;
                        }
                    }
                    if !did_fused_sh_down {
                        if let Some(pf_ref) = self.pf_scratch.as_ref() {
                            if fuse_sh_down_i8 && b >= 96 {
                                pf_ref.x_q8_src.set(pf_sh_mid);
                                pf_ref.x_quant_fmt.set(0);
                            } else {
                                pf_ref.x_q8_src.set(0);
                                pf_ref.x_quant_fmt.set(-1);
                            }
                        }
                        self.gemv_dense_b8(
                            &layer.shared_down_proj,
                            pf_sh_mid,
                            pf_sh_out,
                            Q4_D as i32,
                            Q4_MOE_FF as i32,
                            b_i32,
                            0,
                        )?;
                    }
                    if let Some(pf_ref) = self.pf_scratch.as_ref() {
                        pf_ref.x_q8_src.set(0);
                        pf_ref.x_quant_fmt.set(-1);
                    }

                    match &layer.moe {
                        MoeWeightsGpu::Nvfp4 {
                            gate_up,
                            gate_up_sc,
                            gate_up_sc2,
                            down,
                            down_sc,
                            down_sc2,
                        } => {
                            let is_res = gate_up.is_vram();
                            let handled_bevy = if low_ir::ms_bevy_verify_eligible_1660_ir(
                                u64::from(is_res),
                                u64::from(self.bevy_enabled),
                                b as u64,
                            ) {
                                self.run_spilled_nvfp4_moe_bevy(
                                    l,
                                    pf_x,
                                    pf_top8_ids,
                                    pf_top8_w,
                                    pf_exp_offsets,
                                    pf_exp_tok_idx,
                                    pf_exp_slot_idx,
                                    pf_moe_mid,
                                    pf_qkv,
                                    pf_moe_down_out,
                                    pf_sh_out,
                                    pf_sh_gate,
                                    pf_branch,
                                    b,
                                )?
                            } else {
                                false
                            };
                            if handled_bevy {
                                // Handled via Bevy Per-Expert VRAM cache + bulk PCIe H2D DMA (`#1191`, `#1660`, `0-ULP`).
                            } else if self.use_mxf4_moe_decode && (is_res || b < 64) {
                                self.run_nvfp4_moe_mxf4_n8(
                                    gate_up.dev_ptr(),
                                    gate_up_sc.dev_ptr(),
                                    gate_up_sc2.dev_ptr(),
                                    down.dev_ptr(),
                                    down_sc.dev_ptr(),
                                    down_sc2.dev_ptr(),
                                    pf_x,
                                    pf_top8_ids,
                                    pf_top8_w,
                                    pf_exp_offsets,
                                    pf_exp_tok_idx,
                                    pf_exp_slot_idx,
                                    pf_moe_mid,
                                    pf_qkv,
                                    pf_moe_down_out,
                                    pf_sh_out,
                                    pf_sh_gate,
                                    pf_branch,
                                    b,
                                )?;
                            } else {
                                let mut ids = pf_top8_ids;
                                let mut eo = pf_exp_offsets;
                                let mut et = pf_exp_tok_idx;
                                let mut es = pf_exp_slot_idx;
                                let mut pairs = (b * Q4_TOP_K) as i32;
                                let mut ags: [*mut c_void; 5] = [
                                    (&mut ids as *mut CUdeviceptr).cast(),
                                    (&mut eo as *mut CUdeviceptr).cast(),
                                    (&mut et as *mut CUdeviceptr).cast(),
                                    (&mut es as *mut CUdeviceptr).cast(),
                                    (&mut pairs as *mut i32).cast(),
                                ];
                                self.launch_pdl(self.fns.pf_moe_group_sort, 1, 1, 256, &mut ags)?;
                                let mut gu = gate_up.dev_ptr();
                                let mut gus = gate_up_sc.dev_ptr();
                                let mut gus2 = gate_up_sc2.dev_ptr();
                                let mut x = pf_x;
                                let mut mid = pf_moe_mid;
                                let mut a1: [*mut c_void; 8] = [
                                    (&mut gu as *mut CUdeviceptr).cast(),
                                    (&mut gus as *mut CUdeviceptr).cast(),
                                    (&mut gus2 as *mut CUdeviceptr).cast(),
                                    (&mut x as *mut CUdeviceptr).cast(),
                                    (&mut eo as *mut CUdeviceptr).cast(),
                                    (&mut et as *mut CUdeviceptr).cast(),
                                    (&mut es as *mut CUdeviceptr).cast(),
                                    (&mut mid as *mut CUdeviceptr).cast(),
                                ];
                                self.launch(
                                    self.fns.vf_moe_nvfp4_up_grouped,
                                    (Q4_MOE_FF / 8) as u32,
                                    max_tile_slots,
                                    256,
                                    &mut a1,
                                )?;
                                let mut dn = down.dev_ptr();
                                let mut dns = down_sc.dev_ptr();
                                let mut bp = pf_moe_down_out;
                                let mut a2: [*mut c_void; 7] = [
                                    (&mut dn as *mut CUdeviceptr).cast(),
                                    (&mut dns as *mut CUdeviceptr).cast(),
                                    (&mut mid as *mut CUdeviceptr).cast(),
                                    (&mut eo as *mut CUdeviceptr).cast(),
                                    (&mut et as *mut CUdeviceptr).cast(),
                                    (&mut es as *mut CUdeviceptr).cast(),
                                    (&mut bp as *mut CUdeviceptr).cast(),
                                ];
                                self.launch(
                                    self.fns.vf_moe_nvfp4_down_grouped,
                                    (Q4_D / 32) as u32,
                                    max_tile_slots,
                                    256,
                                    &mut a2,
                                )?;
                                let mut tw = pf_top8_w;
                                let mut ti = pf_top8_ids;
                                let mut sc2 = down_sc2.dev_ptr();
                                let mut so = pf_sh_out;
                                let mut sg = pf_sh_gate;
                                let mut bo = pf_branch;
                                let mut a3: [*mut c_void; 7] = [
                                    (&mut bp as *mut CUdeviceptr).cast(),
                                    (&mut tw as *mut CUdeviceptr).cast(),
                                    (&mut ti as *mut CUdeviceptr).cast(),
                                    (&mut sc2 as *mut CUdeviceptr).cast(),
                                    (&mut so as *mut CUdeviceptr).cast(),
                                    (&mut sg as *mut CUdeviceptr).cast(),
                                    (&mut bo as *mut CUdeviceptr).cast(),
                                ];
                                self.launch_pdl(
                                    self.fns.vf_moe_reduce8_shared,
                                    (Q4_D / 256) as u32,
                                    b as u32,
                                    256,
                                    &mut a3,
                                )?;
                            }
                        }
                        _ => {
                            return Err(
                                "verify_batch_slots currently supports NVFP4 MoE checkpoints"
                                    .into(),
                            );
                        }
                    }
                }

                // 3. Final HC + Per-Slot Masked/Unmasked Certified `0-ULP` Greedy LM Head (`#897`)
                run_hc_b(&self.final_hc, true)?;
                let chunk_lim = self.cert_head.as_ref().map_or(16, |ch| ch.max_m());
                let used_cert = self
                    .enqueue_batch_slots_lm_head(slots, m_per, pf_x, argmax_c4, chunk_lim, true)?;
                if !used_cert {
                    let logits_buf = self.d_logits_c4.as_ref().ok_or("missing d_logits_c4")?;
                    let logits_c4 = logits_buf.ptr;
                    let logits_byte_len = logits_buf.byte_len;
                    let mut off = 0usize;
                    while low_ir::ms_lt_u64_1403_ir(off as u64, b as u64) {
                        let sub = low_ir::ms_lm_head_chunk_rows_1660_ir(
                            b as u64,
                            off as u64,
                            logits_byte_len as u64,
                        ) as usize;
                        if sub == 0 {
                            return Err(format!(
                                "verify_batch_slots: d_logits_c4 byte_len={} < 1 vocab row ({})",
                                logits_byte_len,
                                Q4_VOCAB * 4
                            ));
                        }
                        self.lm_head_launch(pf_x + (off * Q4_D * 4) as u64, logits_c4, sub as i32)?;
                        let mut lg = logits_c4;
                        let mut out = argmax_c4 + (off * 4) as u64;
                        let mut a: [*mut c_void; 2] = [
                            (&mut lg as *mut CUdeviceptr).cast(),
                            (&mut out as *mut CUdeviceptr).cast(),
                        ];
                        self.launch(self.fns.argmax_vocab, 1, sub as u32, 256, &mut a)?;
                        off += sub;
                    }
                }
                if df2_aux_forked {
                    if let Some(df2) = &self.dflash2 {
                        df2.join_aux_stream()?;
                    }
                }
                Ok(())
            };
            if can_cap {
                let bk = bucket_key_opt.unwrap();
                self.ctx.sync_compute()?;
                let cap_res = CapturedGraphExec::capture(&self.ctx, |_| run_body());
                match cap_res {
                    Ok(g) => {
                        g.replay()?;
                        self.ms_verify_snap
                            .as_mut()
                            .unwrap()
                            .verify_graphs
                            .insert(bk, g);
                    }
                    Err(_) => {
                        run_body()?;
                        let vs = self.ms_verify_snap.as_mut().unwrap();
                        if bk.5 >= 0 {
                            vs.forbid_graph_failed = true;
                        } else {
                            vs.graph_failed = true;
                        }
                    }
                }
            } else {
                run_body()?;
            }
        }
        if let Some(df2) = &mut self.dflash2 {
            if df2.aux_overlap_batch_eligible(c, m_per) {
                df2.mark_aux_precomputed_batch(c);
            }
        }

        // 4. Sync & read back all `B = C * M` greedy argmax tokens -> exact greedy acceptance per slot!
        let mut preds = [0i32; 256];
        self.ctx.sync_compute()?;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoH_v2)(preds.as_mut_ptr().cast(), argmax_c4, b * 4),
                "cuMemcpyDtoH(ms_vf_argmax)",
            )?;
        }

        let mut results: Vec<(Vec<u32>, usize)> = Vec::with_capacity(c);
        let mut keeps = [1i32; 32];
        let mut si = 0usize;
        while low_ir::ms_lt_u64_1403_ir(si as u64, c as u64) {
            let toks = slot_tokens[si];
            let base = si * m_per;
            let (emitted, k_keep) = scan_batch_verify_prefix_1601(
                &preds[base..base + m_per],
                toks,
                cut_on_think_boundary,
            );
            keeps[si] = k_keep as i32;
            results.push((emitted, k_keep));
            si += 1;
        }

        // 5. Commit accepted prefix `k_keep[si]` across PLE, 30 GDN layers, DFlash2 taps, and slot state!
        unsafe {
            let mut si = 0usize;
            while low_ir::ms_lt_u64_1403_ir(si as u64, c as u64) {
                *h_slot_meta_ptr.add(32 + si) = keeps[si];
                si += 1;
            }
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    d_commit_keeps,
                    h_slot_meta_ptr.add(32).cast(),
                    c * 4,
                    self.ctx.compute_stream,
                ),
                "cuMemcpyHtoDAsync(ms_vf_keeps)",
            )?;
        }
        let use_async_commit = async_gdn_commit_enabled();
        let (commit_stream, ev_verify_done, ev_commit_done) = {
            let vsnap = self.ms_verify_snap.as_ref().unwrap();
            (
                vsnap.commit_stream,
                vsnap.ev_verify_done,
                vsnap.ev_commit_done,
            )
        };
        let target_stream = if use_async_commit {
            unsafe {
                check_cu(
                    (self.ctx.api.cuEventRecord)(ev_verify_done, self.ctx.compute_stream),
                    "cuEventRecord(ms_verify_done)",
                )?;
                check_cu(
                    (self.ctx.api.cuStreamWaitEvent)(commit_stream, ev_verify_done, 0),
                    "cuStreamWaitEvent(commit<-verify_done)",
                )?;
            }
            commit_stream
        } else {
            self.ctx.compute_stream
        };
        {
            let mut ks = ple_key_snap;
            let mut ch_ptrs = d_slot_ptrs;
            let mut sp0 = d_slot_pos0;
            let mut ck = d_commit_keeps;
            let mut mm = m_i32;
            let mut a: [*mut c_void; 5] = [
                (&mut ks as *mut CUdeviceptr).cast(),
                (&mut ch_ptrs as *mut CUdeviceptr).cast(),
                (&mut sp0 as *mut CUdeviceptr).cast(),
                (&mut ck as *mut CUdeviceptr).cast(),
                (&mut mm as *mut i32).cast(),
            ];
            let _contract =
                self.fns
                    .ms_ple_gate_conv_commit
                    .build_contract((4, c as u32, 1), 256, 0, false)?;
            unsafe {
                check_cu(
                    (self.ctx.api.cuLaunchKernel)(
                        self.fns.ms_ple_gate_conv_commit.func,
                        4,
                        c as u32,
                        1,
                        256,
                        1,
                        1,
                        0,
                        target_stream,
                        a.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "launch(ms_ple_gate_conv_commit)",
                )?;
            }
        }
        {
            let mut qsnap = qsa_idx_k_snap_base;
            let mut sp = d_slot_ptrs;
            let mut sp0 = d_slot_pos0;
            let mut ck = d_commit_keeps;
            let mut mm = m_i32;
            let mut bs = snap_max_b as i32;
            let mut a: [*mut c_void; 6] = [
                (&mut qsnap as *mut CUdeviceptr).cast(),
                (&mut sp as *mut CUdeviceptr).cast(),
                (&mut sp0 as *mut CUdeviceptr).cast(),
                (&mut ck as *mut CUdeviceptr).cast(),
                (&mut mm as *mut i32).cast(),
                (&mut bs as *mut i32).cast(),
            ];
            let n_qsa_u32 = self.num_qsa_layers as u32;
            let _contract = self.fns.ms_qsa_idx_ring_commit_all.build_contract(
                (1, c as u32, n_qsa_u32),
                128,
                0,
                false,
            )?;
            unsafe {
                check_cu(
                    (self.ctx.api.cuLaunchKernel)(
                        self.fns.ms_qsa_idx_ring_commit_all.func,
                        1,
                        c as u32,
                        n_qsa_u32,
                        128,
                        1,
                        1,
                        0,
                        target_stream,
                        a.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "launch(ms_qsa_idx_ring_commit_all)",
                )?;
            }
        }
        {
            let mut qraw = gdn_qkv_raw_base;
            let mut sp = d_slot_ptrs;
            let mut sp0 = d_slot_pos0;
            let mut ck = d_commit_keeps;
            let mut mm = m_i32;
            let mut bs = snap_max_b as i32;
            let mut a: [*mut c_void; 6] = [
                (&mut qraw as *mut CUdeviceptr).cast(),
                (&mut sp as *mut CUdeviceptr).cast(),
                (&mut sp0 as *mut CUdeviceptr).cast(),
                (&mut ck as *mut CUdeviceptr).cast(),
                (&mut mm as *mut i32).cast(),
                (&mut bs as *mut i32).cast(),
            ];
            let n_gdn_u32 = self.num_gdn_layers as u32;
            let _contract = self.fns.ms_gdn_conv_commit_all.build_contract(
                (64, c as u32, n_gdn_u32),
                128,
                0,
                false,
            )?;
            unsafe {
                check_cu(
                    (self.ctx.api.cuLaunchKernel)(
                        self.fns.ms_gdn_conv_commit_all.func,
                        64,
                        c as u32,
                        n_gdn_u32,
                        128,
                        1,
                        1,
                        0,
                        target_stream,
                        a.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "launch(ms_gdn_conv_commit_all)",
                )?;
            }
        }
        {
            let mut kvn = gdn_kv_norm_base;
            let mut aa = gdn_a_base;
            let mut bb = gdn_b_base;
            let mut gm = d_gdn_meta_u64;
            let mut sp = d_slot_ptrs;
            let mut ck = d_commit_keeps;
            let mut mm = m_i32;
            let mut bs = snap_max_b as i32;
            let persist_ctas = if use_async_commit {
                gdn_commit_persist_ctas(c)
            } else {
                0
            };
            if persist_ctas > 0 {
                let n_gdn = self.num_gdn_layers;
                let mut cc = if n_gdn == 30 {
                    c as i32
                } else {
                    ((n_gdn << 16) | (c & 0xFFFF)) as i32
                };
                let total_tasks = (n_gdn * c * 32) as u32;
                let grid_x = persist_ctas.min(total_tasks).max(1);
                let mut a: [*mut c_void; 9] = [
                    (&mut kvn as *mut CUdeviceptr).cast(),
                    (&mut aa as *mut CUdeviceptr).cast(),
                    (&mut bb as *mut CUdeviceptr).cast(),
                    (&mut gm as *mut CUdeviceptr).cast(),
                    (&mut sp as *mut CUdeviceptr).cast(),
                    (&mut ck as *mut CUdeviceptr).cast(),
                    (&mut mm as *mut i32).cast(),
                    (&mut bs as *mut i32).cast(),
                    (&mut cc as *mut i32).cast(),
                ];
                let _contract = self.fns.ms_gdn_ssm_commit_all_persist.build_contract(
                    (grid_x, 1, 1),
                    256,
                    0,
                    false,
                )?;
                unsafe {
                    check_cu(
                        (self.ctx.api.cuLaunchKernel)(
                            self.fns.ms_gdn_ssm_commit_all_persist.func,
                            grid_x,
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            target_stream,
                            a.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "launch(ms_gdn_ssm_commit_all_persist)",
                    )?;
                }
            } else {
                let mut a: [*mut c_void; 8] = [
                    (&mut kvn as *mut CUdeviceptr).cast(),
                    (&mut aa as *mut CUdeviceptr).cast(),
                    (&mut bb as *mut CUdeviceptr).cast(),
                    (&mut gm as *mut CUdeviceptr).cast(),
                    (&mut sp as *mut CUdeviceptr).cast(),
                    (&mut ck as *mut CUdeviceptr).cast(),
                    (&mut mm as *mut i32).cast(),
                    (&mut bs as *mut i32).cast(),
                ];
                let n_gdn_u32 = self.num_gdn_layers as u32;
                let _contract = self.fns.ms_gdn_ssm_commit_all.build_contract(
                    (32, c as u32, n_gdn_u32),
                    256,
                    0,
                    false,
                )?;
                unsafe {
                    check_cu(
                        (self.ctx.api.cuLaunchKernel)(
                            self.fns.ms_gdn_ssm_commit_all.func,
                            32,
                            c as u32,
                            n_gdn_u32,
                            256,
                            1,
                            1,
                            0,
                            target_stream,
                            a.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "launch(ms_gdn_ssm_commit_all)",
                    )?;
                }
            }
        }
        if use_async_commit {
            unsafe {
                check_cu(
                    (self.ctx.api.cuEventRecord)(ev_commit_done, commit_stream),
                    "cuEventRecord(ms_commit_done)",
                )?;
            }
            self.ms_verify_snap
                .as_ref()
                .unwrap()
                .commit_pending
                .set(true);
        }

        if let Some(df2) = &mut self.dflash2 {
            df2.commit_tap_range_batch(slots, m_per, &keeps[..c])?;
        }
        let mut si = 0usize;
        while low_ir::ms_lt_u64_1403_ir(si as u64, c as u64) {
            let sl = slots[si];
            let kk = keeps[si] as usize;
            let (p1_new, p2_new) = ple_hist_after[si][kk - 1];
            let dst_hc = if !low_ir::ms_slot_is_extra_1115_ir(sl as u64) {
                self.pos += kk;
                self.has_decode_tokens = true;
                self.ple_prev1 = p1_new;
                self.ple_prev2 = p2_new;
                self.d_hc.ptr
            } else {
                let st = &mut self.extra_slots[sl - 1];
                st.pos += kk;
                st.has_decode_tokens = true;
                st.ple_prev1 = p1_new;
                st.ple_prev2 = p2_new;
                st.d_hc.ptr
            };
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                        dst_hc,
                        pf_hc + ((si * m_per + kk - 1) * Q4_HC_D * 4) as u64,
                        Q4_HC_D * 4,
                        self.ctx.compute_stream,
                    ),
                    "DtoD(ms_vf_hc_keep)",
                )?;
            }
            si += 1;
        }
        Ok(results)
    }

    /// Multi-Slot (`C in 2..=32`) Speculative Decode Step with DFlash 2 + Wide-Batch Target Verify
    /// (Issue `#531`, `0-ULP == C=1`).
    /// Returns `(emitted_tokens, drafted_count, accepted_count)` per slot.
    pub fn spec_decode_batch_slots(
        &mut self,
        slots: &[usize],
        cur_toks: &[u32],
        k_draft: usize,
    ) -> Result<Vec<(Vec<u32>, usize, usize)>, String> {
        self.spec_decode_batch_slots_with_histories(slots, cur_toks, None, k_draft)
    }

    /// Multi-Slot (`C in 2..=32`) Speculative Decode Step with optional per-slot `SuffixDrafter`
    /// bypass (`Issue #788`, `0-ULP == C=1`): when `histories` is provided and every active slot
    /// has a high-confidence verbatim suffix match (`>= suffix_fill_threshold(k)`), skips
    /// `df2.draft_tokens_batch` completely and proceeds directly to `verify_batch_slots`.
    pub fn spec_decode_batch_slots_with_histories(
        &mut self,
        slots: &[usize],
        cur_toks: &[u32],
        histories: Option<&[&[u32]]>,
        k_draft: usize,
    ) -> Result<Vec<(Vec<u32>, usize, usize)>, String> {
        self.spec_decode_batch_slots_with_histories_and_think_cut(
            slots, cur_toks, histories, k_draft, false,
        )
    }

    /// Multi-Slot (`C in 2..=32`) Speculative Decode Step with optional per-slot `SuffixDrafter`
    /// bypass (`#788`) and optional thinking-boundary commit cut (`#1601`) before GDN/PLE/tap commit.
    pub fn spec_decode_batch_slots_with_histories_and_think_cut(
        &mut self,
        slots: &[usize],
        cur_toks: &[u32],
        histories: Option<&[&[u32]]>,
        k_draft: usize,
        cut_on_think_boundary: bool,
    ) -> Result<Vec<(Vec<u32>, usize, usize)>, String> {
        let c = slots.len();
        self.maybe_grow_vmm_pool_for_decode_1664b()?;
        let k = low_ir::ms_spilled_cap_k_draft_1753_ir(
            self.spilled_layers as u64,
            c as u64,
            k_draft as u64,
        ) as usize;
        if k == 0 {
            let next = self.forward_batch_decode_slots(slots, cur_toks)?;
            return Ok(next.into_iter().map(|t| (vec![t], 0, 0)).collect());
        }
        let m_per = 1 + k;
        if !self.can_verify_batch_slots(slots, m_per) {
            let next = self.forward_batch_decode_slots(slots, cur_toks)?;
            return Ok(next.into_iter().map(|t| (vec![t], 0, 0)).collect());
        }
        let target_head = match &self.lm_head {
            DenseWeight::Bf16(b) => {
                crate::blocks::spec::dflash2_w8_host::Q4TargetHeadRef::Bf16 { ptr: b.ptr }
            }
            DenseWeight::Q8 { data, scales } => {
                crate::blocks::spec::dflash2_w8_host::Q4TargetHeadRef::Q8Row {
                    data: data.ptr,
                    scales: scales.ptr,
                }
            }
            DenseWeight::BlockQuant(_) => {
                let next = self.forward_batch_decode_slots(slots, cur_toks)?;
                return Ok(next.into_iter().map(|t| (vec![t], 0, 0)).collect());
            }
        };
        let embed_ptr = self.embed_tokens.dev_ptr();
        let mut all_toks: Vec<[u32; 8]> = vec![[0u32; 8]; c];
        let mut max_drafted = 1usize;
        let suffix_burst_on = self.hot_env.suffix_burst_enabled;
        let suffix_batch_max_c = self.hot_env.suffix_batch_max_c;
        let (all_suffix_hit, suffix_overlay) = if suffix_burst_on {
            if let Some(hists) = histories {
                super::mtp::try_batch_suffix_overlay_912(
                    &mut self.suffix_cursors,
                    slots,
                    hists,
                    cur_toks,
                    k,
                    suffix_batch_max_c,
                )
            } else {
                (false, Vec::new())
            }
        } else {
            let legacy = histories.and_then(|hists| {
                let positions: Vec<usize> = slots.iter().map(|&sl| self.slot_pos(sl)).collect();
                super::mtp::try_batch_suffix_drafts(hists, cur_toks, &positions, k)
            });
            match legacy {
                Some(v) => (true, v.into_iter().map(Some).collect()),
                None => (false, Vec::new()),
            }
        };
        if all_suffix_hit {
            let mut si = 0usize;
            while low_ir::ms_lt_u64_1403_ir(si as u64, suffix_overlay.len() as u64) {
                let toks = suffix_overlay[si].as_deref().unwrap_or(&[]);
                max_drafted = max_drafted.max(toks.len());
                all_toks[si][0] = cur_toks[si];
                let mut j = 0usize;
                while low_ir::ms_lt_u64_1403_ir(j as u64, k as u64) {
                    all_toks[si][1 + j] = toks.get(j).copied().unwrap_or(cur_toks[si]);
                    j += 1;
                }
                si += 1;
            }
        } else {
            let mode_923 = self.slot_masks.partial_suffix_mode_923;
            let is_greedy = self.sampling_temp == 0.0;
            let df2 = self.dflash2.as_mut().unwrap();
            if let Some(cert_ref) = self.cert_head.as_ref() {
                max_drafted = Self::draft_batch_with_partial_suffix_923(
                    df2,
                    embed_ptr,
                    cert_ref,
                    slots,
                    cur_toks,
                    k,
                    mode_923,
                    is_greedy,
                    &suffix_overlay,
                    &mut all_toks,
                    max_drafted,
                )?;
            } else {
                let mut ns = [0usize; 32];
                let mut skipped_1740 = [false; 32];
                let mut any_enqueued = false;
                let mut si = 0usize;
                while low_ir::ms_lt_u64_1403_ir(si as u64, c as u64) {
                    let full_hit = is_greedy
                        && suffix_overlay
                            .get(si)
                            .and_then(|o| o.as_deref())
                            .is_some_and(|hit| hit.len() >= k);
                    if full_hit {
                        skipped_1740[si] = true;
                    } else {
                        let sl = slots[si];
                        df2.select_seq(sl)?;
                        ns[si] = df2.enqueue_draft_nosync(
                            embed_ptr,
                            target_head,
                            None::<&crate::blocks::gdn_qsa_moe::cert_head::Q4CertHeadGpu>,
                            cur_toks[si],
                            k,
                            false,
                        )?;
                        any_enqueued = true;
                    }
                    si += 1;
                }
                if any_enqueued {
                    self.ctx.sync_compute()?;
                }
                let mut si = 0usize;
                while low_ir::ms_lt_u64_1403_ir(si as u64, c as u64) {
                    let drafted_toks = if skipped_1740[si] {
                        Vec::new()
                    } else {
                        let sl = slots[si];
                        df2.select_seq(sl)?;
                        let (toks, _, _, _) = df2.read_draft_out_after_sync(ns[si]);
                        toks
                    };
                    let chosen = suffix_overlay
                        .get(si)
                        .and_then(|o| o.as_deref())
                        .unwrap_or(drafted_toks.as_slice());
                    max_drafted = max_drafted.max(chosen.len());
                    all_toks[si][0] = cur_toks[si];
                    let mut j = 0usize;
                    while low_ir::ms_lt_u64_1403_ir(j as u64, k as u64) {
                        all_toks[si][1 + j] = chosen.get(j).copied().unwrap_or(cur_toks[si]);
                        j += 1;
                    }
                    si += 1;
                }
                df2.select_seq(0)?;
            }
        }
        let eff_k = max_drafted.clamp(1, k);
        let eff_m = 1 + eff_k;
        let slices: Vec<&[u32]> = all_toks.iter().map(|a| &a[..eff_m]).collect();
        let verified =
            self.verify_batch_slots_with_think_cut(slots, &slices, cut_on_think_boundary)?;
        Ok(verified
            .into_iter()
            .map(|(emitted, k_keep)| {
                let acc = k_keep.saturating_sub(1);
                (emitted, eff_k, acc)
            })
            .collect())
    }

    /// Queries `(free_vram_bytes, total_vram_bytes)` on this engine's CUDA context (`#861`).
    pub fn vram_mem_info(&self) -> Result<(usize, usize), String> {
        self.ctx.mem_info()
    }
}

/// Pure per-slot greedy verify acceptance scan with optional `#1601` thinking-boundary commit cut.
/// Stops immediately after pushing a verified `</think>` (`248069`) or thinking-phase stop
/// `<|im_end|>` (`248046`) so `k_keep = min(k_orig, first_boundary + 1)` and zero post-boundary
/// unconstrained answer tokens can ever be committed to GDN/PLE/KV/HC/DFlash-2.
pub fn scan_batch_verify_prefix_1601(
    preds: &[i32],
    toks: &[u32],
    cut_on_think_boundary: bool,
) -> (Vec<u32>, usize) {
    let m_per = preds.len().min(toks.len());
    let mut emitted = Vec::with_capacity(m_per);
    let mut k_keep = 0usize;
    let mut j = 0usize;
    while low_ir::ms_lt_u64_1403_ir(j as u64, m_per as u64) {
        let p = preds[j] as u32;
        emitted.push(p);
        k_keep = j + 1;
        if cut_on_think_boundary && low_ir::q4_batch_think_cut_is_boundary_1601_ir(p as u64) {
            break;
        }
        if low_ir::ms_lt_u64_1403_ir((j + 1) as u64, m_per as u64)
            && !low_ir::ms_eq_u64_1403_ir(p as u64, toks[j + 1] as u64)
        {
            break;
        }
        j += 1;
    }
    (emitted, k_keep)
}

#[cfg(test)]
#[path = "prefix_state_tests_770.rs"]
pub(crate) mod prefix_state_tests;
