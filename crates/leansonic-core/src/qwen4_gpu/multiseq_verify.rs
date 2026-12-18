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
pub(super) struct Q4SharedPrefixState {
    pub owner_slot: usize,
    pub prefix_len: usize,
    pub ref_count: usize,
    pub attached_mask: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PrefixDetachAction {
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
    pub(super) fn new(owner_slot: usize, prefix_len: usize, slots: &[usize]) -> Option<Self> {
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
            if s == owner_slot {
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
    pub(super) fn is_attached(&self, slot: usize) -> bool {
        low_ir::ms_shared_prefix_is_attached_1115_ir(slot as u64, self.attached_mask)
    }

    #[inline]
    pub(super) fn applies_to_slots(&self, slots: &[usize]) -> bool {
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
    pub(super) fn full_replace_old_owner(&self, reset_mask: u64) -> Option<usize> {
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

    pub(super) fn detach(&mut self, slot: usize) -> PrefixDetachAction {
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

fn async_gdn_commit_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("LEANSONIC_ASYNC_GDN_COMMIT")
            .map(|v| !matches!(v.as_str(), "0" | "false" | "FALSE" | "off" | "OFF"))
            .unwrap_or(true)
    })
}

fn gdn_commit_persist_ctas(_c: usize) -> u32 {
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
    pub(super) fn shared_prefix_for_slots(&self, slots: &[usize]) -> Option<(usize, usize)> {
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
    pub(super) fn qsa_prefix_ptrs(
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
        if owner_slot == 0 {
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
                    if cur_qi == qi {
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
    fn copy_slot_qsa_prefix_d2d(
        &mut self,
        src_slot: usize,
        dst_slot: usize,
        prefix_len: usize,
    ) -> Result<(), String> {
        if src_slot == dst_slot || prefix_len == 0 {
            return Ok(());
        }
        self.ensure_slot_kv_rw(dst_slot, 0, prefix_len)?;
        let kv_slice_bytes = match self.kv_mode {
            2 => prefix_len * 2 * 128,
            1 => prefix_len * 2 * 256,
            _ => prefix_len * 2 * 256 * 2,
        };
        let sc_slice_bytes = match self.kv_mode {
            2 => prefix_len * 2 * 8 * 2,
            1 => prefix_len * 4,
            _ => 0,
        };
        let blk_slice_bytes = (prefix_len / 4) * 128 * 2;
        let qsa_count = self
            .layers
            .iter()
            .filter(|l| matches!(l.attn, AttnLayerGpu::Qsa { .. }))
            .count();
        for qi in 0..qsa_count {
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
                if sc_slice_bytes > 0 && sks != 0 && dks != 0 {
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
                if blk_slice_bytes > 0 {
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
        }
        Ok(())
    }

    /// Detaches `slot` from the active Read-Only shared prefix (called before wiping/reusing `slot`).
    /// If `slot` was `owner_slot` while other slots remain attached (`ref_count > 0`), safely
    /// promotes the lowest remaining attached slot by copying `[0..prefix_len)` QSA KV via async
    /// GPU D2D BEFORE returning (refcount safety invariant).
    pub(super) fn detach_slot_shared_prefix(&mut self, slot: usize) -> Result<(), String> {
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
            if sp.is_attached(slot) && sp.owner_slot != slot {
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
        if c == 0 || c != prompts.len() {
            return Err(format!(
                "prefill_slots_shared_prefix: mismatched slots ({c}) vs prompts ({})",
                prompts.len()
            ));
        }
        if c == 1 {
            let tok = self.prefill_slot(slots[0], prompts[0])?;
            return Ok((vec![tok], prompts[0].len()));
        }
        if c > 32 || slots.iter().any(|&s| s >= self.num_slots()) {
            return Err(format!(
                "prefill_slots_shared_prefix: invalid slots for num_slots={}",
                self.num_slots()
            ));
        }
        let mut seen = 0u64;
        for &s in slots {
            if (seen & (1u64 << s)) != 0 {
                return Err(format!("prefill_slots_shared_prefix: duplicate slot {s}"));
            }
            seen |= 1u64 << s;
        }
        if prompts.iter().any(|p| p.is_empty()) {
            return Err("prefill_slots_shared_prefix: empty prompt".into());
        }

        // Compute longest common prefix across all prompts in the batch.
        let mut prefix_len = prompts.iter().map(|p| p.len()).min().unwrap_or(0);
        let p0 = prompts[0];
        for p in &prompts[1..] {
            let mut k = 0usize;
            while k < prefix_len && p0[k] == p[k] {
                k += 1;
            }
            prefix_len = k;
        }
        if prefix_len == 0 {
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
                if sl != old_owner {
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
        let (owner_pos, owner_ple1, owner_ple2, owner_hc, owner_ple_conv) = if owner == 0 {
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
        let mut owner_gdn_conv = Vec::with_capacity(30);
        let mut owner_gdn_ssm = Vec::with_capacity(30);
        let mut owner_qsa_ring = Vec::with_capacity(10);
        if owner == 0 {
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
        let all_steps_ge2 = max_suffix > 1
            && (0..max_suffix)
                .all(|st| prompts.iter().filter(|p| prefix_len + st < p.len()).count() >= 2);
        let eligible_911 = suffix_mode != 0
            && all_steps_ge2
            && self.sampling_temp == 0.0
            && !self.any_slot_mask_active(slots)
            && !self.certified_rounding
            && matches!(self.lm_head, DenseWeight::Bf16(_));

        if eligible_911 && suffix_mode == 2 {
            // Arm C (`#911`): collect each non-empty slot's final FP32 row into `suffix_tail_buf_911`
            // and project all non-empty slots in ONE final batched LM Head + D2H call.
            let mut nonempty_orig_idx = Vec::with_capacity(c);
            let mut nonempty_slots = Vec::with_capacity(c);
            let mut orig_to_compact = [usize::MAX; 32];
            for (idx, (&sl, &p)) in slots.iter().zip(prompts).enumerate() {
                if p.len() > prefix_len {
                    orig_to_compact[idx] = nonempty_slots.len();
                    nonempty_orig_idx.push(idx);
                    nonempty_slots.push(sl);
                }
            }
            for step in 0..max_suffix {
                let mut step_slots = Vec::new();
                let mut step_toks = Vec::new();
                let mut finishing = Vec::new();
                for (idx, (&sl, &p)) in slots.iter().zip(prompts).enumerate() {
                    if prefix_len + step < p.len() {
                        let local_s = step_slots.len();
                        step_slots.push(sl);
                        step_toks.push(p[prefix_len + step]);
                        if prefix_len + step + 1 == p.len() {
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
            }
            let preds = self.run_deferred_suffix_lm_head_911(&nonempty_slots)?;
            for (orig_idx, pred) in nonempty_orig_idx.into_iter().zip(preds) {
                out_toks[orig_idx] = pred;
            }
        } else if eligible_911 && suffix_mode == 1 {
            // Arm B (`#911`): project ONLY rows finishing on each step (skip intermediate rows).
            for step in 0..max_suffix {
                let mut step_slots = Vec::new();
                let mut step_toks = Vec::new();
                let mut finishing = Vec::new();
                let mut finishing_slots = Vec::new();
                let mut finishing_orig = Vec::new();
                for (idx, (&sl, &p)) in slots.iter().zip(prompts).enumerate() {
                    if prefix_len + step < p.len() {
                        let local_s = step_slots.len();
                        step_slots.push(sl);
                        step_toks.push(p[prefix_len + step]);
                        if prefix_len + step + 1 == p.len() {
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
            }
        } else {
            for step in 0..max_suffix {
                let mut step_indices = Vec::new();
                let mut step_slots = Vec::new();
                let mut step_toks = Vec::new();
                for (idx, (&sl, &p)) in slots.iter().zip(prompts).enumerate() {
                    if prefix_len + step < p.len() {
                        step_indices.push(idx);
                        step_slots.push(sl);
                        step_toks.push(p[prefix_len + step]);
                    }
                }
                let preds = self.forward_batch_decode_slots(&step_slots, &step_toks)?;
                for (idx, pred) in step_indices.into_iter().zip(preds) {
                    out_toks[idx] = pred;
                }
            }
        }
        Ok((out_toks, prefix_len))
    }

    /// Non-blocking GPU-side barrier: orders `compute_stream` after any in-flight async GDN/PLE
    /// commit on `commit_stream` (Issue #648). Zero-cost no-op when no commit is pending.
    pub(super) fn wait_pending_gdn_commit(&self) -> Result<(), String> {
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
    pub(super) fn sync_pending_gdn_commit(&self) -> Result<(), String> {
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

    fn ensure_ms_verify_snap(&mut self) -> Result<(), String> {
        if self.ms_verify_snap.is_some() {
            return Ok(());
        }
        let max_b = 256usize;
        let mut gdn_meta = [0u64; 60];
        let mut gi = 0usize;
        for layer in &self.layers {
            if let AttnLayerGpu::Gdn { a_log, dt_bias, .. } = &layer.attn {
                gdn_meta[gi] = a_log.ptr;
                gdn_meta[30 + gi] = dt_bias.ptr;
                gi += 1;
            }
        }
        let meta_bytes: &[u8] =
            unsafe { core::slice::from_raw_parts(gdn_meta.as_ptr().cast::<u8>(), 60 * 8) };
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
            gdn_qkv_raw: DeviceBuf::alloc_zeroed(&self.ctx, 30 * max_b * 8192 * 4)?,
            gdn_kv_norm: DeviceBuf::alloc_zeroed(&self.ctx, 30 * max_b * 6144 * 4)?,
            gdn_a: DeviceBuf::alloc_zeroed(&self.ctx, 30 * max_b * 32 * 4)?,
            gdn_b: DeviceBuf::alloc_zeroed(&self.ctx, 30 * max_b * 32 * 4)?,
            d_gdn_meta_u64,
            h_slot_meta: PinnedHostBuf::alloc_zeroed(&self.ctx, 64 * 4)?,
            d_slot_pos0: DeviceBuf::alloc_zeroed(&self.ctx, 32 * 4)?,
            d_commit_keeps: DeviceBuf::alloc_zeroed(&self.ctx, 32 * 4)?,
            ple_key_snap: DeviceBuf::alloc_zeroed(&self.ctx, max_b * Q4_HC_D * 4)?,
            qsa_idx_k_snap: DeviceBuf::alloc_zeroed(&self.ctx, 10 * max_b * 128 * 4)?,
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

    /// Returns true if all `slots` can safely run `verify_batch_slots` (both dense `< 2048` and
    /// Sparse QSA `>= 2048` supported at `0-ULP`, `slots.len() * m <= 256`; Issue `#669` Track 2).
    pub fn can_verify_batch_slots(&self, slots: &[usize], m_per_slot: usize) -> bool {
        let c = slots.len();
        if !low_ir::ms_verify_batch_shape_valid_1115_ir(c as u64, c as u64, m_per_slot as u64) {
            return false;
        }
        if self.dflash2.is_none() {
            return false;
        }
        slots.iter().all(|&sl| {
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
        if slot >= self.num_slots() {
            return Err(format!("spec_decode_slot_solo: slot {slot} out of range"));
        }
        self.wait_pending_gdn_commit()?;
        self.materialize_and_detach_slot_shared_prefix(slot)?;
        if slot != 0 {
            if let Some(df2) = &mut self.dflash2 {
                df2.select_seq(slot)?;
            }
            self.swap_slot_state(slot);
        }
        let res = self
            .spec_decode_step(history, cur_tok, max_k)
            .map(|(emitted, _, _, _)| emitted);
        if slot != 0 {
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
        // Order next verify's H2D & graph launch after any previous window's async GDN/PLE commit.
        self.wait_pending_gdn_commit()?;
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
                let (mut p1, mut p2, pos0) = if sl == 0 {
                    (self.ple_prev1, self.ple_prev2, self.pos)
                } else {
                    let st = &self.extra_slots[sl - 1];
                    (st.ple_prev1, st.ple_prev2, st.pos)
                };
                if pos0 + m_per > self.max_ctx {
                    return Err(format!(
                        "slot {sl} pos {pos0}+{m_per} > max_ctx {}",
                        self.max_ctx
                    ));
                }
                slot_pos0_arr[si] = pos0 as i32;
                for t in 0..m_per {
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
                    for h in 0..16usize {
                        let mixed = if h < 8 {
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
                    }
                }
            }
            // Fail-closed: returns Err BEFORE any H2D, GPU graph launch, or slot history commit.
            ssd_store.gather_verify_window_f32(&ssd_reqs[..b * 16], &fp8_lut, ple_host)?;
        } else {
            for (si, &sl) in slots.iter().enumerate() {
                let (mut p1, mut p2, pos0) = if sl == 0 {
                    (self.ple_prev1, self.ple_prev2, self.pos)
                } else {
                    let st = &self.extra_slots[sl - 1];
                    (st.ple_prev1, st.ple_prev2, st.pos)
                };
                if pos0 + m_per > self.max_ctx {
                    return Err(format!(
                        "slot {sl} pos {pos0}+{m_per} > max_ctx {}",
                        self.max_ctx
                    ));
                }
                slot_pos0_arr[si] = pos0 as i32;
                for t in 0..m_per {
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
                    for h in 0..16usize {
                        let mixed = if h < 8 {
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
                                for j in 0..128 {
                                    out_h[j] = fp8_lut[row_u8[j] as usize];
                                }
                            } else {
                                let off = row_idx * 256;
                                let row_b = &data[off..off + 256];
                                for j in 0..128 {
                                    let u = u16::from_le_bytes([row_b[j * 2], row_b[j * 2 + 1]]);
                                    out_h[j] = f32::from_bits((u as u32) << 16);
                                }
                            }
                        } else {
                            ple_ref.read_row_f32(&self.sharded, shard_idx, row_idx, out_h)?;
                        }
                    }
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
        {
            let h_ptrs = unsafe {
                core::slice::from_raw_parts_mut(ms_scr.h_slot_ptrs.host_ptr as *mut u64, 121 * 32)
            };
            if let Some(ple) = &self.layers[1].ple {
                for (s, &sl) in slots.iter().enumerate().take(c) {
                    h_ptrs[s] = if sl == 0 {
                        ple.conv_hist4.ptr
                    } else {
                        self.extra_slots[sl - 1].ple_conv_hist4.ptr
                    };
                }
            }
            let mut gi_p = 0usize;
            let mut qi_p = 0usize;
            for layer in &self.layers {
                match &layer.attn {
                    AttnLayerGpu::Gdn {
                        conv_state,
                        ssm_state,
                        ..
                    } => {
                        let base = (1 + gi_p * 2) * 32;
                        for (s, &sl) in slots.iter().enumerate().take(c) {
                            h_ptrs[base + s] = if sl == 0 {
                                conv_state.ptr
                            } else {
                                self.extra_slots[sl - 1].gdn_conv[gi_p].ptr
                            };
                            h_ptrs[base + 32 + s] = if sl == 0 {
                                ssm_state.ptr
                            } else {
                                self.extra_slots[sl - 1].gdn_ssm[gi_p].ptr
                            };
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
                        let base = (61 + qi_p * 6) * 32;
                        for (s, &sl) in slots.iter().enumerate().take(c) {
                            if sl == 0 {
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
                        }
                        qi_p += 1;
                    }
                }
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
            for (si, &p0) in slot_pos0_arr.iter().enumerate().take(c) {
                *h_slot_meta_ptr.add(si) = p0;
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
                    121 * 32 * 8,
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
            if c >= 2 && m_per == crate::qwen4_dflash2::Q4_DF2_BLOCK {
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
                    !failed && v.verify_graphs.len() < 16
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
                for l in 0..Q4_LAYERS {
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
                            let qbase = d_slot_ptrs + ((61 + qi * 6) * 32 * 8) as u64;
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
                            let chunk_cap = if any_sparse { 32 } else { ms_scr.split_rows };
                            let rows_per_chunk = (chunk_cap / m_u).max(1) * m_u;
                            for r0 in (0..b).step_by(rows_per_chunk) {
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
                                    if pfx_len > 0 {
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
                                    self.launch_pdl(
                                        self.fns.pf_qsa_select_top512_fast,
                                        1,
                                        sub as u32,
                                        256,
                                        &mut ra,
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
                                let (mut pk, mut pv, mut pks, mut pvs, _) = if pfx_len > 0 {
                                    self.qsa_prefix_ptrs(pfx_owner, qi)
                                } else {
                                    (0, 0, 0, 0, 0)
                                };
                                let mut plen_i32 = pfx_len as i32;
                                if any_sparse && self.use_qsa_nvfp4_tc_decode() {
                                    if pfx_len > 0 {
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
                                } else if !any_sparse && m_u >= 4 && m_u.is_multiple_of(4) {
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
                                    && pfx_len == 0
                                    && m_u >= 2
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
                                } else if pfx_len > 0 {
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
                            if self.use_mxf4_moe_decode {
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
                    let logits_c4 = self.d_logits_c4.as_ref().ok_or("missing d_logits_c4")?.ptr;
                    for off in (0..b).step_by(32) {
                        let sub = (b - off).min(32);
                        self.lm_head_launch(pf_x + (off * Q4_D * 4) as u64, logits_c4, sub as i32)?;
                        let mut lg = logits_c4;
                        let mut out = argmax_c4 + (off * 4) as u64;
                        let mut a: [*mut c_void; 2] = [
                            (&mut lg as *mut CUdeviceptr).cast(),
                            (&mut out as *mut CUdeviceptr).cast(),
                        ];
                        self.launch(self.fns.argmax_vocab, 1, sub as u32, 256, &mut a)?;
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
        for si in 0..c {
            let toks = slot_tokens[si];
            let base = si * m_per;
            let mut emitted = Vec::with_capacity(m_per);
            let mut k_keep = 0usize;
            for j in 0..m_per {
                let p = preds[base + j] as u32;
                emitted.push(p);
                k_keep = j + 1;
                if j + 1 < m_per && p != toks[j + 1] {
                    break;
                }
            }
            keeps[si] = k_keep as i32;
            results.push((emitted, k_keep));
        }

        // 5. Commit accepted prefix `k_keep[si]` across PLE, 30 GDN layers, DFlash2 taps, and slot state!
        unsafe {
            for (si, &kp) in keeps.iter().enumerate().take(c) {
                *h_slot_meta_ptr.add(32 + si) = kp;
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
            let _contract = self.fns.ms_qsa_idx_ring_commit_all.build_contract(
                (1, c as u32, 10),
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
                        10,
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
            let _contract = self.fns.ms_gdn_conv_commit_all.build_contract(
                (64, c as u32, 30),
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
                        30,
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
                let mut cc = c as i32;
                let total_tasks = (30 * c * 32) as u32;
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
                let _contract = self.fns.ms_gdn_ssm_commit_all.build_contract(
                    (32, c as u32, 30),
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
                            30,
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
        for (si, &sl) in slots.iter().enumerate() {
            let kk = keeps[si] as usize;
            let (p1_new, p2_new) = ple_hist_after[si][kk - 1];
            let dst_hc = if sl == 0 {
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
        let c = slots.len();
        let k = low_ir::ms_spec_clamp_k_draft_1115_ir(k_draft as u64) as usize;
        let m_per = 1 + k;
        if !self.can_verify_batch_slots(slots, m_per) {
            let next = self.forward_batch_decode_slots(slots, cur_toks)?;
            return Ok(next.into_iter().map(|t| (vec![t], 0, 0)).collect());
        }
        let target_head = match &self.lm_head {
            DenseWeight::Bf16(b) => crate::qwen4_dflash2::Q4TargetHeadRef::Bf16 { ptr: b.ptr },
            DenseWeight::Q8 { data, scales } => crate::qwen4_dflash2::Q4TargetHeadRef::Q8Row {
                data: data.ptr,
                scales: scales.ptr,
            },
            DenseWeight::BlockQuant(_) => {
                let next = self.forward_batch_decode_slots(slots, cur_toks)?;
                return Ok(next.into_iter().map(|t| (vec![t], 0, 0)).collect());
            }
        };
        let embed_ptr = self.embed_tokens.dev_ptr();
        let mut all_toks: Vec<[u32; 8]> = vec![[0u32; 8]; c];
        let mut max_drafted = 1usize;
        let suffix_burst_on = std::env::var("LEANSONIC_SUFFIX_BURST").ok().as_deref() != Some("0");
        let suffix_batch_max_c: usize = std::env::var("LEANSONIC_SUFFIX_BATCH_MAX_C")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(32);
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
            for (si, toks_opt) in suffix_overlay.into_iter().enumerate() {
                let toks = toks_opt.unwrap_or_default();
                max_drafted = max_drafted.max(toks.len());
                all_toks[si][0] = cur_toks[si];
                for j in 0..k {
                    all_toks[si][1 + j] = toks.get(j).copied().unwrap_or(cur_toks[si]);
                }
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
                for (si, &sl) in slots.iter().enumerate() {
                    df2.select_seq(sl)?;
                    ns[si] = df2.enqueue_draft_nosync(
                        embed_ptr,
                        target_head,
                        None,
                        cur_toks[si],
                        k,
                        false,
                    )?;
                }
                self.ctx.sync_compute()?;
                for (si, &sl) in slots.iter().enumerate() {
                    df2.select_seq(sl)?;
                    let (toks, _, _, _) = df2.read_draft_out_after_sync(ns[si]);
                    let chosen = suffix_overlay
                        .get(si)
                        .and_then(|o| o.as_deref())
                        .unwrap_or(toks.as_slice());
                    max_drafted = max_drafted.max(chosen.len());
                    all_toks[si][0] = cur_toks[si];
                    for j in 0..k {
                        all_toks[si][1 + j] = chosen.get(j).copied().unwrap_or(cur_toks[si]);
                    }
                }
                df2.select_seq(0)?;
            }
        }
        let eff_k = max_drafted.clamp(1, k);
        let eff_m = 1 + eff_k;
        let slices: Vec<&[u32]> = all_toks.iter().map(|a| &a[..eff_m]).collect();
        let verified = self.verify_batch_slots(slots, &slices)?;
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

    /// Streams an evicted slot's full `[0..pos)` QSA KV + non-KV state directly from GPU to
    /// `StreamingDiskParkStore` in `<= 32 MiB` bounded staging chunks (`#846`), avoiding any
    /// multi-GiB Host-RAM snapshot materialization while emitting bit-exact `Q4KVPK01 || Q4RECP01`
    /// wire bytes (`0-ULP` identical to `park_slot_snapshot_with_buf`).
    pub fn stream_park_slot_to_disk(
        &mut self,
        slot: usize,
        mode: crate::sticky_slot::GdnRestQuantMode,
        store: &mut crate::nvme_prefix_cache::StreamingDiskParkStore,
        key: crate::sticky_slot::PromptParkKey,
        tokens: Vec<u32>,
        on_yield: impl FnMut(crate::nvme_prefix_cache::StreamingEvictProgress) -> Result<(), String>,
    ) -> Result<crate::nvme_prefix_cache::StreamingEvictReceipt, String> {
        if !low_ir::ms_slot_in_bounds_1115_ir(slot as u64, self.num_slots() as u64) {
            return Err(format!("slot {slot} out of range"));
        }
        self.ctx.bind_current()?;
        self.sync_pending_gdn_commit()?;
        self.ctx.sync_compute()?;
        if low_ir::ms_needs_canonical_ssm_parity_1115_ir(self.ssm_parity as u64) {
            self.ensure_canonical_ssm_parity()?;
        }
        if low_ir::ms_slot_is_extra_1115_ir(slot as u64) {
            if let Some(df2) = &mut self.dflash2 {
                let _ = df2.select_seq(slot);
            }
            self.swap_slot_state(slot);
        }

        enum StreamSeg {
            Host(Vec<u8>),
            Device { ptr: CUdeviceptr, len: usize },
        }
        impl StreamSeg {
            fn len(&self) -> usize {
                match self {
                    Self::Host(v) => v.len(),
                    Self::Device { len, .. } => *len,
                }
            }
        }

        let res = (|| -> Result<crate::nvme_prefix_cache::StreamingEvictReceipt, String> {
            let pos = self.pos;
            let row_bytes = match self.kv_mode {
                2 => 2 * 128,
                1 => 2 * 256,
                _ => 2 * 256 * 2,
            };
            let sc_row_bytes = match self.kv_mode {
                2 => 2 * 8 * 2,
                1 => 4,
                _ => 0,
            };
            let kv_slice_bytes = pos
                .checked_mul(row_bytes)
                .ok_or_else(|| "Q4KVPK01 kv_slice_bytes overflow".to_string())?;
            let sc_slice_bytes = pos
                .checked_mul(sc_row_bytes)
                .ok_or_else(|| "Q4KVPK01 sc_slice_bytes overflow".to_string())?;
            let blk_slice_bytes = (pos >> 2)
                .checked_mul(256)
                .ok_or_else(|| "Q4KVPK01 blk_slice_bytes overflow".to_string())?;

            let mut qsa_layers = 0usize;
            let mut scale_slices = 0usize;
            for layer in &self.layers {
                if let AttnLayerGpu::Qsa {
                    k_scales, v_scales, ..
                } = &layer.attn
                {
                    qsa_layers += 1;
                    if sc_slice_bytes > 0 {
                        if k_scales.is_some() {
                            scale_slices += 1;
                        }
                        if v_scales.is_some() {
                            scale_slices += 1;
                        }
                    }
                }
            }
            let kv_exact_bytes = crate::sticky_slot::qwen4_park_kv_exact_bytes(
                pos,
                qsa_layers,
                scale_slices,
                self.kv_mode as u32,
            )
            .ok_or_else(|| "Q4KVPK01 snapshot byte size overflow".to_string())?;

            let mut segs: Vec<StreamSeg> = Vec::with_capacity(qsa_layers * 5 + 36);
            let mut kv_hdr = Vec::with_capacity(24);
            kv_hdr.extend_from_slice(b"Q4KVPK01");
            kv_hdr.extend_from_slice(&(pos as u64).to_le_bytes());
            kv_hdr.extend_from_slice(&(self.kv_mode as u32).to_le_bytes());
            kv_hdr.extend_from_slice(&(qsa_layers as u32).to_le_bytes());
            segs.push(StreamSeg::Host(kv_hdr));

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
                    if kv_slice_bytes > 0 {
                        segs.push(StreamSeg::Device {
                            ptr: k_cache.ptr,
                            len: kv_slice_bytes,
                        });
                        segs.push(StreamSeg::Device {
                            ptr: v_cache.ptr,
                            len: kv_slice_bytes,
                        });
                    }
                    if sc_slice_bytes > 0 {
                        if let Some(ks) = k_scales {
                            segs.push(StreamSeg::Device {
                                ptr: ks.ptr,
                                len: sc_slice_bytes,
                            });
                        }
                        if let Some(vs) = v_scales {
                            segs.push(StreamSeg::Device {
                                ptr: vs.ptr,
                                len: sc_slice_bytes,
                            });
                        }
                    }
                    if blk_slice_bytes > 0 {
                        segs.push(StreamSeg::Device {
                            ptr: idx_block_k.ptr,
                            len: blk_slice_bytes,
                        });
                    }
                }
            }

            // Build `Q4RECP01` segments without allocating the 60 MiB ExactFp32 `ssm_blob`!
            let (conv_f32, extra) = self.capture_active_conv_and_extra()?;
            let df2_ring_blob = if let Some(df2) = &self.dflash2 {
                df2.snapshot_cur_seq_ring()?
            } else {
                Vec::new()
            };
            let rec_exact_bytes: usize;
            if mode == crate::sticky_slot::GdnRestQuantMode::ExactFp32 {
                let layer_bytes = mode.compressed_bytes(32 * 128, 128);
                let gdn_ptrs: Vec<CUdeviceptr> = self
                    .layers
                    .iter()
                    .filter_map(|l| match &l.attn {
                        AttnLayerGpu::Gdn { ssm_state, .. } => Some(ssm_state.ptr),
                        _ => None,
                    })
                    .collect();
                let ssm_bytes = gdn_ptrs
                    .len()
                    .checked_mul(layer_bytes)
                    .ok_or_else(|| "Q4RECP01 ssm_bytes overflow".to_string())?;
                rec_exact_bytes = crate::sticky_slot::qwen4_park_rec_exact_bytes(
                    ssm_bytes,
                    conv_f32.len(),
                    extra.len(),
                    df2_ring_blob.len(),
                )
                .ok_or_else(|| "Q4RECP01 snapshot byte size overflow".to_string())?;
                let mut rec_hdr = Vec::with_capacity(16);
                rec_hdr.extend_from_slice(b"Q4RECP01");
                rec_hdr.extend_from_slice(&(ssm_bytes as u64).to_le_bytes());
                segs.push(StreamSeg::Host(rec_hdr));
                for ptr in gdn_ptrs {
                    segs.push(StreamSeg::Device {
                        ptr,
                        len: layer_bytes,
                    });
                }
            } else {
                let (ssm_blob, _) = self.park_gdn_states_resting(mode)?;
                rec_exact_bytes = crate::sticky_slot::qwen4_park_rec_exact_bytes(
                    ssm_blob.len(),
                    conv_f32.len(),
                    extra.len(),
                    df2_ring_blob.len(),
                )
                .ok_or_else(|| "Q4RECP01 snapshot byte size overflow".to_string())?;
                let mut rec_hdr = Vec::with_capacity(16);
                rec_hdr.extend_from_slice(b"Q4RECP01");
                rec_hdr.extend_from_slice(&(ssm_blob.len() as u64).to_le_bytes());
                segs.push(StreamSeg::Host(rec_hdr));
                segs.push(StreamSeg::Host(ssm_blob));
            }

            let tail_cap = 16
                + conv_f32.len() * 4
                + extra.len()
                + if df2_ring_blob.is_empty() {
                    0
                } else {
                    8 + df2_ring_blob.len()
                };
            let mut rec_tail = Vec::with_capacity(tail_cap);
            rec_tail.extend_from_slice(&((conv_f32.len() * 4) as u64).to_le_bytes());
            for &v in &conv_f32 {
                rec_tail.extend_from_slice(&v.to_le_bytes());
            }
            rec_tail.extend_from_slice(&(extra.len() as u64).to_le_bytes());
            rec_tail.extend_from_slice(&extra);
            if !df2_ring_blob.is_empty() {
                rec_tail.extend_from_slice(&(df2_ring_blob.len() as u64).to_le_bytes());
                rec_tail.extend_from_slice(&df2_ring_blob);
            }
            segs.push(StreamSeg::Host(rec_tail));

            // Precompute prefix offsets for O(log N) chunk-slice lookups across segments.
            let mut seg_starts = Vec::with_capacity(segs.len());
            let mut cursor = 0usize;
            for seg in &segs {
                seg_starts.push(cursor);
                cursor = cursor
                    .checked_add(seg.len())
                    .ok_or_else(|| "stream_park_slot_to_disk byte offset overflow".to_string())?;
            }
            debug_assert_eq!(cursor, kv_exact_bytes + rec_exact_bytes);

            let pure_prefill_verified = !self.slot_has_decode_tokens(0);
            let api_d2h = self.ctx.api.cuMemcpyDtoH_v2;
            store.stream_park_seekable_byte_stream_with_checkpoints_and_purity(
                key,
                tokens,
                kv_exact_bytes,
                rec_exact_bytes,
                &[],
                pure_prefill_verified,
                |mut stream_off, dst| {
                    let mut dst_off = 0usize;
                    let mut seg_idx = seg_starts
                        .partition_point(|&s| s <= stream_off)
                        .saturating_sub(1);
                    while dst_off < dst.len() {
                        let seg = &segs[seg_idx];
                        let seg_off = stream_off - seg_starts[seg_idx];
                        let avail = seg.len() - seg_off;
                        let take = (dst.len() - dst_off).min(avail);
                        match seg {
                            StreamSeg::Host(buf) => {
                                dst[dst_off..dst_off + take]
                                    .copy_from_slice(&buf[seg_off..seg_off + take]);
                            }
                            StreamSeg::Device { ptr, .. } => unsafe {
                                check_cu(
                                    (api_d2h)(
                                        dst[dst_off..dst_off + take].as_mut_ptr().cast(),
                                        ptr + seg_off as u64,
                                        take,
                                    ),
                                    "cuMemcpyDtoH(q4_stream_disk_park)",
                                )?;
                            },
                        }
                        dst_off += take;
                        stream_off += take;
                        if seg_off + take == seg.len() {
                            seg_idx += 1;
                        }
                    }
                    Ok(())
                },
                on_yield,
            )
        })();

        if slot != 0 {
            self.swap_slot_state(slot);
            if let Some(df2) = &mut self.dflash2 {
                let _ = df2.select_seq(0);
            }
        }
        res
    }
}

#[cfg(test)]
mod prefix_state_tests {
    use super::*;

    #[test]
    fn shared_prefix_refcount_and_owner_promotion_770() {
        let mut st = Q4SharedPrefixState::new(0, 98, &[0, 1, 2, 3]).expect("valid prefix state");
        assert_eq!(st.ref_count, 4);
        assert!(st.applies_to_slots(&[0, 1, 2, 3]));
        assert!(st.applies_to_slots(&[1, 3]));
        assert!(!st.applies_to_slots(&[0, 4]));

        // Detaching a non-owner keeps owner=0 and decrements refcount.
        assert_eq!(st.detach(2), PrefixDetachAction::DetachedKeepOwner);
        assert_eq!(st.owner_slot, 0);
        assert_eq!(st.ref_count, 3);
        assert!(!st.is_attached(2));
        // Double detach is a safe no-op.
        assert_eq!(st.detach(2), PrefixDetachAction::NotAttached);
        assert_eq!(st.ref_count, 3);

        // Detaching owner while refcount > 1 MUST promote lowest remaining slot (1) before release!
        assert_eq!(
            st.detach(0),
            PrefixDetachAction::PromoteOwner {
                old_owner: 0,
                new_owner: 1,
                prefix_len: 98,
            }
        );
        assert_eq!(st.owner_slot, 1);
        assert_eq!(st.ref_count, 2);
        assert!(st.applies_to_slots(&[1, 3]));

        // Detaching new owner promotes slot 3.
        assert_eq!(
            st.detach(1),
            PrefixDetachAction::PromoteOwner {
                old_owner: 1,
                new_owner: 3,
                prefix_len: 98,
            }
        );
        assert_eq!(st.owner_slot, 3);
        assert_eq!(st.ref_count, 1);

        // Detaching final slot releases all.
        assert_eq!(st.detach(3), PrefixDetachAction::ReleasedAll);
        assert_eq!(st.ref_count, 0);
        assert_eq!(st.attached_mask, 0);
    }

    #[test]
    fn shared_prefix_full_replace_detach_order_zero_promotions_883() {
        // Test C=4, 16, 32 with owner=0, middle owner, and last owner across forward & reversed orders.
        for &(c, owner) in &[
            (4usize, 0usize),
            (4, 2),
            (16, 0),
            (16, 9),
            (32, 0),
            (32, 31),
        ] {
            let slots: Vec<usize> = (0..c).collect();
            let seen: u64 = slots.iter().fold(0u64, |acc, &s| acc | (1u64 << s));
            let mut st = Q4SharedPrefixState::new(owner, 4096, &slots).expect("valid prefix state");
            assert_eq!(st.full_replace_old_owner(seen), Some(owner));

            let mut promotions = 0usize;
            for &sl in &slots {
                if sl != owner {
                    match st.detach(sl) {
                        PrefixDetachAction::DetachedKeepOwner => {}
                        PrefixDetachAction::PromoteOwner { .. } => promotions += 1,
                        other => panic!("unexpected non-owner detach action: {other:?}"),
                    }
                }
            }
            assert_eq!(st.detach(owner), PrefixDetachAction::ReleasedAll);
            assert_eq!(promotions, 0, "full replace must incur 0 owner promotions");
            assert_eq!(st.attached_mask, 0);
            assert_eq!(st.ref_count, 0);
        }

        // Partial replacement MUST return None so survivors still receive owner promotion.
        let mut partial = Q4SharedPrefixState::new(0, 4096, &[0, 1, 2, 3]).expect("valid");
        let reset_partial = (1u64 << 0) | (1u64 << 1);
        assert_eq!(partial.full_replace_old_owner(reset_partial), None);
        assert_eq!(
            partial.detach(0),
            PrefixDetachAction::PromoteOwner {
                old_owner: 0,
                new_owner: 1,
                prefix_len: 4096,
            }
        );
        assert_eq!(
            partial.detach(1),
            PrefixDetachAction::PromoteOwner {
                old_owner: 1,
                new_owner: 2,
                prefix_len: 4096,
            }
        );
        assert_eq!(partial.owner_slot, 2);
        assert!(partial.applies_to_slots(&[2, 3]));
    }
}
