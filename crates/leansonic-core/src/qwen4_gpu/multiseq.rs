//! `Qwen4-35B-A3B` Multi-Slot (`C = 1..=4`) Concurrent Batch Decode & Slot State Swap (`#482`, `#505`).
use core::ffi::c_void;

use crate::cuda_ffi::{check_cu, CUdeviceptr, DeviceBuf};

use super::*;

impl Qwen4GpuEngine {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gemv_c4(
        &self,
        w: CUdeviceptr,
        x: CUdeviceptr,
        y: CUdeviceptr,
        rows: i32,
        cols: i32,
        c_slots: i32,
        post_op: i32,
    ) -> Result<(), String> {
        let mut w = w;
        let mut x = x;
        let mut y = y;
        let mut r = rows;
        let mut c = cols;
        let mut cs = c_slots;
        let mut po = post_op;
        let mut args: [*mut c_void; 7] = [
            (&mut w as *mut CUdeviceptr).cast(),
            (&mut x as *mut CUdeviceptr).cast(),
            (&mut y as *mut CUdeviceptr).cast(),
            (&mut r as *mut i32).cast(),
            (&mut c as *mut i32).cast(),
            (&mut cs as *mut i32).cast(),
            (&mut po as *mut i32).cast(),
        ];
        if rows <= 512 && cols >= 2048 {
            self.launch(self.fns.bf16_gemv_small_c4, rows as u32, 1, 256, &mut args)
        } else {
            self.launch(
                self.fns.bf16_gemv_c4,
                (rows as u32).div_ceil(8),
                1,
                256,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments, dead_code)]
    pub(super) fn gemv_dense_c4(
        &self,
        w: &DenseWeight,
        x: CUdeviceptr,
        y: CUdeviceptr,
        rows: i32,
        cols: i32,
        c_slots: i32,
        post_op: i32,
    ) -> Result<(), String> {
        match w {
            DenseWeight::Bf16(buf) => self.gemv_c4(buf.ptr, x, y, rows, cols, c_slots, post_op),
            DenseWeight::Q8 { data, scales } => {
                let mut w_ptr = data.ptr;
                let mut sc_ptr = scales.ptr;
                let mut x = x;
                let mut y = y;
                let mut r = rows;
                let mut c = cols;
                let mut cs = c_slots;
                let mut po = post_op;
                let mut args: [*mut c_void; 8] = [
                    (&mut w_ptr as *mut CUdeviceptr).cast(),
                    (&mut sc_ptr as *mut CUdeviceptr).cast(),
                    (&mut x as *mut CUdeviceptr).cast(),
                    (&mut y as *mut CUdeviceptr).cast(),
                    (&mut r as *mut i32).cast(),
                    (&mut c as *mut i32).cast(),
                    (&mut cs as *mut i32).cast(),
                    (&mut po as *mut i32).cast(),
                ];
                self.launch(
                    self.fns.q8_gemv_c4,
                    (rows as u32).div_ceil(8),
                    1,
                    256,
                    &mut args,
                )
            }
            DenseWeight::BlockQuant(bq) => {
                let (xq_pre, xsc_pre) = if c_slots > 1 && bq.fmt != dense_quant::Q4DenseFmt::Fp8 {
                    let pf = self.pf_scratch.as_ref().ok_or("missing pf_scratch")?;
                    let mut xi = x;
                    let mut xq = pf.flist_xq.ptr;
                    let mut xs = pf.flist_xsc.ptr;
                    let mut c = cols;
                    let mut qa: [*mut c_void; 4] = [
                        (&mut xi as *mut CUdeviceptr).cast(),
                        (&mut xq as *mut CUdeviceptr).cast(),
                        (&mut xs as *mut CUdeviceptr).cast(),
                        (&mut c as *mut i32).cast(),
                    ];
                    self.launch_pdl(
                        self.fns.bq_i8_quant_act_w8,
                        ((cols as u32) / 128).div_ceil(8),
                        c_slots as u32,
                        256,
                        &mut qa,
                    )?;
                    pf.x_q8_src.set(0);
                    pf.x_quant_fmt.set(-1);
                    (pf.flist_xq.ptr, pf.flist_xsc.ptr)
                } else {
                    (0, 0)
                };
                self.gemv_bq_launch(bq, x, xq_pre, xsc_pre, y, rows, cols, c_slots, post_op)
            }
        }
    }

    /// Initialize `n_slots` (`1..=32`) concurrent decode slots (Slot 0 reuses primary buffers;
    /// slots `1..n_slots` allocate isolated GDN/QSA/PLE state buffers).
    pub fn init_slots(&mut self, n_slots: usize) -> Result<(), String> {
        // Issue #664 Track 2: Drain any in-flight async GDN commit before modifying slot state.
        self.sync_pending_gdn_commit()?;
        if self.adaptive_q6 && n_slots > 1 {
            return Err("adaptive Q6 supports one decode slot".into());
        }
        if !(1..=32).contains(&n_slots) {
            return Err(format!("Qwen4 init_slots supports 1..=32, got {n_slots}"));
        }
        if n_slots >= 2
            && self
                .ctx
                .compute_capability()
                .is_some_and(|(maj, _)| maj == 12)
            && std::env::var("LEANSONIC_Q4_TC_MOE").ok().as_deref() != Some("0")
        {
            self.use_mxf4_moe_decode = true;
        }
        let need_extra = n_slots - 1;
        while self.extra_slots.len() < need_extra {
            let mut gdn_conv = Vec::with_capacity(30);
            let mut gdn_ssm = Vec::with_capacity(30);
            let mut qsa_k = Vec::with_capacity(10);
            let mut qsa_v = Vec::with_capacity(10);
            let mut qsa_ks = Vec::with_capacity(10);
            let mut qsa_vs = Vec::with_capacity(10);
            let mut qsa_idx_ring = Vec::with_capacity(10);
            let mut qsa_idx_blk = Vec::with_capacity(10);
            let kv_bytes = match self.kv_mode {
                2 => self.max_ctx * 2 * 128,
                1 => self.max_ctx * 2 * 256,
                _ => self.max_ctx * 2 * 256 * 2,
            };
            let kv_scale_bytes = match self.kv_mode {
                2 => self.max_ctx * 2 * 8 * 2,
                1 => self.max_ctx * 4,
                _ => 0,
            };
            let max_idx_blocks = (self.max_ctx >> 2) + 16;
            let use_vmm_cow = std::env::var("LEANSONIC_VMM_COW_KV").ok().as_deref() != Some("0")
                && self.ctx.vmm_granule_bytes().is_some();
            let alloc_kv = |bytes: usize| -> Result<DeviceBuf, String> {
                if use_vmm_cow {
                    DeviceBuf::alloc_vmm_cow_reserved(&self.ctx, bytes)
                } else {
                    DeviceBuf::alloc_zeroed(&self.ctx, bytes)
                }
            };
            for layer in &self.layers {
                match &layer.attn {
                    AttnLayerGpu::Gdn { .. } => {
                        gdn_conv.push(DeviceBuf::alloc_zeroed(&self.ctx, 4 * 8192 * 4)?);
                        gdn_ssm.push(DeviceBuf::alloc_zeroed(&self.ctx, 32 * 128 * 128 * 4)?);
                    }
                    AttnLayerGpu::Qsa { .. } => {
                        qsa_k.push(alloc_kv(kv_bytes)?);
                        qsa_v.push(alloc_kv(kv_bytes)?);
                        qsa_idx_ring.push(DeviceBuf::alloc_zeroed(&self.ctx, 4 * 128 * 4)?);
                        qsa_idx_blk.push(alloc_kv(max_idx_blocks * 128 * 2)?);
                        if kv_scale_bytes > 0 {
                            qsa_ks.push(Some(alloc_kv(kv_scale_bytes)?));
                            qsa_vs.push(Some(alloc_kv(kv_scale_bytes)?));
                        } else {
                            qsa_ks.push(None);
                            qsa_vs.push(None);
                        }
                    }
                }
            }
            self.extra_slots.push(Q4SlotState {
                pos: 0,
                has_decode_tokens: false,
                ple_prev1: Q4_PLE_EOS_ID,
                ple_prev2: Q4_PLE_EOS_ID,
                ple_conv_hist4: DeviceBuf::alloc_zeroed(&self.ctx, 4 * 8192 * 4)?,
                gdn_conv,
                gdn_ssm,
                qsa_k,
                qsa_v,
                qsa_ks,
                qsa_vs,
                qsa_idx_ring,
                qsa_idx_blk,
                mtp_k: None,
                mtp_v: None,
                mtp_ks: None,
                mtp_vs: None,
                mtp_idx_ring: None,
                mtp_idx_blk: None,
                mtp_committed_pos: 0,
                d_step_meta: DeviceBuf::alloc_zeroed(&self.ctx, 8)?,
                d_hc: DeviceBuf::alloc_zeroed(&self.ctx, Q4_HC_D * 4)?,
            });
        }
        if self.mtp.is_some() {
            self.ensure_extra_slots_mtp_kv()?;
        }
        if n_slots > 1 {
            if self.pf_scratch.is_none() {
                self.pf_scratch = Some(Q4PrefillScratch::alloc_for_verify(
                    &self.ctx,
                    self.spilled_layers,
                    n_slots.max(32),
                )?);
            }
            let need_logits_bytes = n_slots.max(16) * Q4_VOCAB * 4;
            if self
                .d_logits_c4
                .as_ref()
                .is_none_or(|b| b.byte_len < need_logits_bytes)
            {
                self.d_logits_c4 = Some(DeviceBuf::alloc_zeroed(&self.ctx, need_logits_bytes)?);
            }
            let need_argmax_bytes = 256 * 4;
            if self
                .d_argmax_c4
                .as_ref()
                .is_none_or(|b| b.byte_len < need_argmax_bytes)
            {
                self.d_argmax_c4 = Some(DeviceBuf::alloc_zeroed(&self.ctx, need_argmax_bytes)?);
            }
            if self.ms_decode_scratch.is_none() {
                let ptr_bytes = 121 * 32 * 8;
                let max_blocks = (self.max_ctx >> 2) + 16;
                let split_rows = if n_slots >= 16 { 64 } else { 32 };
                self.ms_decode_scratch = Some(Q4MsDecodeScratch {
                    h_slot_ptrs: PinnedHostBuf::alloc_zeroed(&self.ctx, ptr_bytes)?,
                    d_slot_ptrs: DeviceBuf::alloc_zeroed(&self.ctx, ptr_bytes)?,
                    h_ragged_meta: PinnedHostBuf::alloc_zeroed(&self.ctx, RAGGED_META_TOTAL_BYTES)?,
                    d_ragged_meta: DeviceBuf::alloc_zeroed(&self.ctx, RAGGED_META_TOTAL_BYTES)?,
                    d_split_out: DeviceBuf::alloc_zeroed(
                        &self.ctx,
                        split_rows * 32 * 16 * 256 * 4,
                    )?,
                    d_split_ml: DeviceBuf::alloc_zeroed(&self.ctx, split_rows * 32 * 16 * 2 * 4)?,
                    split_rows,
                    d_idx_q: DeviceBuf::alloc_zeroed(&self.ctx, 32 * 4 * 128 * 4)?,
                    d_idx_scores: DeviceBuf::alloc_zeroed(&self.ctx, 32 * max_blocks * 4)?,
                    d_sel_blocks: DeviceBuf::alloc_zeroed(&self.ctx, 32 * 512 * 4)?,
                });
            }
        }
        Ok(())
    }

    pub(crate) fn ensure_extra_slots_mtp_kv(&mut self) -> Result<(), String> {
        let kv_bytes = match self.kv_mode {
            2 => self.max_ctx * 2 * 128,
            1 => self.max_ctx * 2 * 256,
            _ => self.max_ctx * 2 * 256 * 2,
        };
        let kv_scale_bytes = match self.kv_mode {
            2 => self.max_ctx * 2 * 8 * 2,
            1 => self.max_ctx * 4,
            _ => 0,
        };
        let max_idx_blocks = (self.max_ctx >> 2) + 16;
        for s in &mut self.extra_slots {
            if s.mtp_k.is_none() {
                s.mtp_k = Some(DeviceBuf::alloc_zeroed(&self.ctx, kv_bytes)?);
                s.mtp_v = Some(DeviceBuf::alloc_zeroed(&self.ctx, kv_bytes)?);
                s.mtp_idx_ring = Some(DeviceBuf::alloc_zeroed(&self.ctx, 4 * 128 * 4)?);
                s.mtp_idx_blk = Some(DeviceBuf::alloc_zeroed(
                    &self.ctx,
                    max_idx_blocks * 128 * 2,
                )?);
                if kv_scale_bytes > 0 {
                    s.mtp_ks = Some(DeviceBuf::alloc_zeroed(&self.ctx, kv_scale_bytes)?);
                    s.mtp_vs = Some(DeviceBuf::alloc_zeroed(&self.ctx, kv_scale_bytes)?);
                }
            }
        }
        Ok(())
    }

    pub fn num_slots(&self) -> usize {
        1 + self.extra_slots.len()
    }

    pub(super) fn swap_slot_state(&mut self, slot: usize) {
        if slot == 0 {
            return;
        }
        if self.active_slot == 0 {
            let _ = self.flush_mtp_pending();
        }
        if self.active_slot == 0 && self.ssm_parity != 0 {
            let _ = self.ensure_canonical_ssm_parity();
        }
        self.active_slot = if self.active_slot == 0 { slot } else { 0 };
        self.swap_slot_mask_state(slot);
        self.suffix_cursors.swap_with_slot0(slot);
        let s = &mut self.extra_slots[slot - 1];
        core::mem::swap(&mut self.pos, &mut s.pos);
        core::mem::swap(&mut self.has_decode_tokens, &mut s.has_decode_tokens);
        core::mem::swap(&mut self.ple_prev1, &mut s.ple_prev1);
        core::mem::swap(&mut self.ple_prev2, &mut s.ple_prev2);
        core::mem::swap(&mut self.d_hc, &mut s.d_hc);
        let mut gi = 0usize;
        let mut qi = 0usize;
        for layer in &mut self.layers {
            if let Some(ple) = &mut layer.ple {
                core::mem::swap(&mut ple.conv_hist4, &mut s.ple_conv_hist4);
            }
            match &mut layer.attn {
                AttnLayerGpu::Gdn {
                    conv_state,
                    ssm_state,
                    ..
                } => {
                    core::mem::swap(conv_state, &mut s.gdn_conv[gi]);
                    core::mem::swap(ssm_state, &mut s.gdn_ssm[gi]);
                    gi += 1;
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
                    core::mem::swap(k_cache, &mut s.qsa_k[qi]);
                    core::mem::swap(v_cache, &mut s.qsa_v[qi]);
                    core::mem::swap(k_scales, &mut s.qsa_ks[qi]);
                    core::mem::swap(v_scales, &mut s.qsa_vs[qi]);
                    core::mem::swap(idx_raw_k_ring, &mut s.qsa_idx_ring[qi]);
                    core::mem::swap(idx_block_k, &mut s.qsa_idx_blk[qi]);
                    qi += 1;
                }
            }
        }
        if let Some(mtp) = &mut self.mtp {
            core::mem::swap(&mut mtp.committed_pos, &mut s.mtp_committed_pos);
            if let AttnLayerGpu::Qsa {
                k_cache,
                v_cache,
                k_scales,
                v_scales,
                idx_raw_k_ring,
                idx_block_k,
                ..
            } = &mut mtp.layer0.attn
            {
                if let (Some(mk), Some(mv), Some(mr), Some(mb)) = (
                    s.mtp_k.as_mut(),
                    s.mtp_v.as_mut(),
                    s.mtp_idx_ring.as_mut(),
                    s.mtp_idx_blk.as_mut(),
                ) {
                    core::mem::swap(k_cache, mk);
                    core::mem::swap(v_cache, mv);
                    core::mem::swap(k_scales, &mut s.mtp_ks);
                    core::mem::swap(v_scales, &mut s.mtp_vs);
                    core::mem::swap(idx_raw_k_ring, mr);
                    core::mem::swap(idx_block_k, mb);
                }
            }
        }
    }

    /// Reset slot `slot` (`0..num_slots()`) without running prefill (used by interleaved
    /// chunked prefill yielding, Issue #596).
    pub fn reset_slot(&mut self, slot: usize) -> Result<(), String> {
        if slot >= self.num_slots() {
            return Err(format!(
                "slot {slot} out of range (num_slots={})",
                self.num_slots()
            ));
        }
        // Issue #664 Track 2: Drain any in-flight async GDN commit BEFORE resetting or reclaiming
        // a slot (preemption, cancel, or reuse).
        self.sync_pending_gdn_commit()?;
        self.detach_slot_shared_prefix(slot)?;
        if let Some(df2) = &mut self.dflash2 {
            let _ = df2.select_seq(slot);
        }
        self.swap_slot_state(slot);
        let res = self.reset_active_slot_only();
        self.swap_slot_state(slot);
        if let Some(df2) = &mut self.dflash2 {
            let _ = df2.select_seq(0);
        }
        res
    }

    /// Execute one incremental prefill chunk on `slot` (`0..num_slots()`) without resetting its
    /// GDN / QSA / PLE / DFlash 2 state (Issue #596). Between calls, shared `pf_scratch` holds no
    /// live state and may be safely used by concurrent decode rounds (`0-ULP` exact parity).
    pub fn prefill_slot_chunk(
        &mut self,
        slot: usize,
        tokens: &[u32],
        compute_last_logits: bool,
    ) -> Result<u32, String> {
        if slot >= self.num_slots() {
            return Err(format!(
                "slot {slot} out of range (num_slots={})",
                self.num_slots()
            ));
        }
        self.ctx.bind_current()?;
        self.wait_pending_gdn_commit()?;
        self.materialize_and_detach_slot_shared_prefix(slot)?;
        if let Some(df2) = &mut self.dflash2 {
            let _ = df2.select_seq(slot);
        }
        self.swap_slot_state(slot);
        let res = self.forward_prefill(tokens, compute_last_logits);
        self.swap_slot_state(slot);
        if let Some(df2) = &mut self.dflash2 {
            let _ = df2.select_seq(0);
        }
        res
    }

    /// Reset slot `slot` (`0..num_slots()`) and run Batched Blackwell TC Prefill on `tokens`.
    pub fn prefill_slot(&mut self, slot: usize, tokens: &[u32]) -> Result<u32, String> {
        if slot >= self.num_slots() {
            return Err(format!(
                "slot {slot} out of range (num_slots={})",
                self.num_slots()
            ));
        }
        self.ctx.bind_current()?;
        self.sync_pending_gdn_commit()?;
        self.detach_slot_shared_prefix(slot)?;
        if let Some(df2) = &mut self.dflash2 {
            let _ = df2.select_seq(slot);
        }
        self.swap_slot_state(slot);
        let res = self
            .reset_active_slot_only()
            .and_then(|_| self.forward_prefill(tokens, true));
        self.swap_slot_state(slot);
        if let Some(df2) = &mut self.dflash2 {
            let _ = df2.select_seq(0);
        }
        res
    }

    /// Weight-sharing Multi-Slot decode step for `C in 1..=4` concurrent slots (`0-ULP == C=1`).
    pub fn forward_batch_decode(&mut self, slot_toks: &[u32]) -> Result<Vec<u32>, String> {
        let slots: Vec<usize> = (0..slot_toks.len()).collect();
        self.forward_batch_decode_slots(&slots, slot_toks)
    }

    /// Weight-sharing Multi-Slot decode step for an arbitrary subset `slots` (`1..=4`, `0-ULP == C=1`),
    /// keeping per-slot `Qwen4DFlash2Drafter` KV rings synchronized when `CurveK` chooses `k* = 0`.
    pub fn forward_batch_decode_slots(
        &mut self,
        slots: &[usize],
        slot_toks: &[u32],
    ) -> Result<Vec<u32>, String> {
        self.forward_batch_decode_slots_impl(
            slots,
            slot_toks,
            slot_masks_897::SuffixLmHeadAction::FullAll,
        )
    }

    pub(super) fn forward_batch_decode_slots_impl(
        &mut self,
        slots: &[usize],
        slot_toks: &[u32],
        lm_action: slot_masks_897::SuffixLmHeadAction<'_>,
    ) -> Result<Vec<u32>, String> {
        self.wait_pending_gdn_commit()?;
        let c = slot_toks.len();
        if c == 0 {
            return Ok(Vec::new());
        }
        if slots.len() != c {
            return Err("forward_batch_decode_slots: slots.len() != slot_toks.len()".into());
        }
        let pfx_info = self.shared_prefix_for_slots(slots);
        if c == 1 && pfx_info.is_none_or(|(owner, _)| owner == slots[0]) {
            let sl = slots[0];
            if sl == 0 {
                return Ok(vec![self.forward_token(slot_toks[0], true)?]);
            }
            if let Some(df2) = &mut self.dflash2 {
                let _ = df2.select_seq(sl);
            }
            self.swap_slot_state(sl);
            let res = self.forward_token(slot_toks[0], true);
            self.swap_slot_state(sl);
            if let Some(df2) = &mut self.dflash2 {
                let _ = df2.select_seq(0);
            }
            return Ok(vec![res?]);
        }
        if c > 32 || slots.iter().any(|&s| s >= self.num_slots()) {
            return Err(format!(
                "forward_batch_decode_slots: C={c}, num_slots={}",
                self.num_slots()
            ));
        }
        let c_i32 = c as i32;
        for &sl in slots {
            let sp = self.slot_pos(sl);
            self.ensure_slot_kv_rw(sl, sp, sp + 1)?;
        }

        // 1. Update per-slot PLE state & upload [C, 2048] PLE embeddings + packed [C] tok_ids + [C, 2] step_meta
        let (m, head_sizes, head_offsets, fp8_lut) = {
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
                pf_ref.tok_ids.ptr + 128,
                pf_ref.h_ple_emb[0].host_ptr as *mut f32,
                pf_ref.h_tok_ids[0].host_ptr as *mut i32,
            )
        };
        let ple_host = unsafe { core::slice::from_raw_parts_mut(h_ple_ptr, c * Q4_D) };
        let h_tok_meta = unsafe { core::slice::from_raw_parts_mut(h_tok_ptr, 32 + 64) };
        let mut meta_ptrs = [0u64; 32];
        for (i, &sl) in slots.iter().enumerate() {
            let tok = slot_toks[i];
            let (s0, s1, s2, cur_pos) = if sl == 0 {
                let s0 = tok as i64;
                let s1 = self.ple_prev1;
                let s2 = self.ple_prev2;
                self.ple_prev2 = self.ple_prev1;
                self.ple_prev1 = s0;
                let p = self.pos;
                self.pos += 1;
                self.has_decode_tokens = true;
                (s0, s1, s2, p)
            } else {
                let st = &mut self.extra_slots[sl - 1];
                let s0 = tok as i64;
                let s1 = st.ple_prev1;
                let s2 = st.ple_prev2;
                st.ple_prev2 = st.ple_prev1;
                st.ple_prev1 = s0;
                let p = st.pos;
                st.pos += 1;
                st.has_decode_tokens = true;
                (s0, s1, s2, p)
            };
            if cur_pos >= self.max_ctx {
                return Err(format!(
                    "slot {sl} pos {cur_pos} >= max_ctx {}",
                    self.max_ctx
                ));
            }
            meta_ptrs[i] = d_metas_base + (i * 8) as u64;
            h_tok_meta[i] = tok as i32;
            h_tok_meta[32 + i * 2] = tok as i32;
            h_tok_meta[32 + i * 2 + 1] = cur_pos as i32;
            let dst = &mut ple_host[i * Q4_D..(i + 1) * Q4_D];
            for h in 0..16usize {
                let mixed = if h < 8 {
                    s0.wrapping_mul(m[0]) ^ s1.wrapping_mul(m[1])
                } else {
                    s0.wrapping_mul(m[0]) ^ s1.wrapping_mul(m[1]) ^ s2.wrapping_mul(m[2])
                };
                let gid = mixed.rem_euclid(head_sizes[h]) + head_offsets[h];
                let shard_idx = (gid / Q4_PLE_SHARD_ROWS) as usize;
                let row_idx = (gid % Q4_PLE_SHARD_ROWS) as usize;
                let _ = fp8_lut;
                self.layers[1].ple.as_ref().unwrap().read_row_f32(
                    &self.sharded,
                    shard_idx,
                    row_idx,
                    &mut dst[h * 128..(h + 1) * 128],
                )?;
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
        let pf_ple_key = pf.ple_key.ptr;
        let pf_ple_val = pf.ple_val.ptr;
        let pf_qkv = pf.qkv.ptr;
        let pf_z = pf.z.ptr;
        let pf_a = pf.a.ptr;
        let pf_b = pf.b.ptr;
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
        let logits_c4 = self.d_logits_c4.as_ref().ok_or("missing d_logits_c4")?.ptr;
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
        let _ = meta_ptrs;

        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    pf_tok_ids,
                    h_tok_ptr.cast(),
                    128 + c * 8,
                    self.ctx.compute_stream,
                ),
                "cuMemcpyHtoDAsync(multiseq_tok_meta)",
            )?;
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    d_slot_ptrs,
                    ms_scr.h_slot_ptrs.host_ptr.cast(),
                    121 * 32 * 8,
                    self.ctx.compute_stream,
                ),
                "cuMemcpyHtoDAsync(multiseq_slot_ptrs)",
            )?;
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    pf_ple_emb,
                    h_ple_ptr.cast(),
                    c * Q4_D * 4,
                    self.ctx.compute_stream,
                ),
                "cuMemcpyHtoDAsync(multiseq_ple_emb)",
            )?;
        }

        // 2. Embed all `c` slots into `pf_hc[0..c, 8192]` in 1 launch
        self.launch_pf_embed_hc4_rows(pf_tok_ids, pf_hc, c)?;

        let run_hc_c4 = |hc: &HyperConnGpu, fold_branch: bool| -> Result<(), String> {
            let (fuse_q, is_fp8) = match &hc.mix_down {
                DenseWeight::BlockQuant(bq) => (true, bq.fmt == dense_quant::Q4DenseFmt::Fp8),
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
            self.launch_pdl(self.fns.hc_norm4, 4, c as u32, 256, &mut a_norm)?;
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
                            c_i32,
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
                            c_i32,
                            1,
                        )?;
                    }
                    let mut mu = mu_buf.ptr;
                    let mut hl = pf_hc_low;
                    let mut hn = pf_hc_norm;
                    let mut out = pf_x;
                    let mut bb = c_i32;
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
                        (c as u32).div_ceil(8),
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
                        c_i32,
                    )?;
                }
                _ => return Err("unsupported mixed HyperConnGpu weights in multiseq".into()),
            }
            if let Some(pf_ref) = self.pf_scratch.as_ref() {
                pf_ref.x_q8_src.set(0);
                pf_ref.x_quant_fmt.set(-1);
            }
            Ok(())
        };

        let max_tile_slots = (c * Q4_TOP_K).min(Q4_EXP) as u32;
        let mut gi = 0usize;
        let mut qi = 0usize;
        for l in 0..Q4_LAYERS {
            let fold_here = l > 0 && self.layers[l].ple.is_some();
            if fold_here {
                self.fold_before_ple(pf_hc, pf_branch, 0, 0, 0, pf_hc_inj, 0, c as i32)?;
            }
            // Layer 1 PLE
            if let Some(ple) = &self.layers[l].ple {
                self.gemv_b8(
                    ple.key_proj.ptr,
                    pf_ple_emb,
                    pf_ple_key,
                    Q4_HC_D as i32,
                    Q4_D as i32,
                    c_i32,
                    0,
                )?;
                self.gemv_b8(
                    ple.value_proj.ptr,
                    pf_ple_emb,
                    pf_ple_val,
                    Q4_D as i32,
                    Q4_D as i32,
                    c_i32,
                    0,
                )?;
                {
                    let mut hc = pf_hc;
                    let mut kr = pf_ple_key;
                    let mut vr = pf_ple_val;
                    let mut nk = ple.norm_key.ptr;
                    let mut nq = ple.norm_query.ptr;
                    let mut nc = ple.norm_conv.ptr;
                    let mut cw = ple.conv_w.ptr;
                    let mut ch_ptrs = d_slot_ptrs;
                    let mut sm = d_metas_base;
                    let mut zc = self.zero_centered;
                    let mut a: [*mut c_void; 10] = [
                        (&mut hc as *mut CUdeviceptr).cast(),
                        (&mut kr as *mut CUdeviceptr).cast(),
                        (&mut vr as *mut CUdeviceptr).cast(),
                        (&mut nk as *mut CUdeviceptr).cast(),
                        (&mut nq as *mut CUdeviceptr).cast(),
                        (&mut nc as *mut CUdeviceptr).cast(),
                        (&mut cw as *mut CUdeviceptr).cast(),
                        (&mut ch_ptrs as *mut CUdeviceptr).cast(),
                        (&mut sm as *mut CUdeviceptr).cast(),
                        (&mut zc as *mut i32).cast(),
                    ];
                    self.launch(self.fns.ms_ple_gate_conv, 4, c as u32, 256, &mut a)?;
                }
            }

            run_hc_c4(&self.layers[l].attn_hc, l > 0 && !fold_here)?;
            if let Some(df2) = &self.dflash2 {
                df2.maybe_record_layer_tap(l, false, pf_hc, pf_hc_norm, pf_x, 0, c)?;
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
                    conv_state,
                    ssm_state,
                } => {
                    let fuse_in_i8 = c > 1
                        && matches!(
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
                        pf_a,
                        pf_b,
                        32,
                        32,
                        Q4_D as i32,
                        c_i32,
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
                        (DenseWeight::BlockQuant(bq_qkv), DenseWeight::BlockQuant(bq_z))
                            if bq_qkv.fmt == bq_z.fmt =>
                        {
                            let (xq_p, xs_p) =
                                if c > 1 && bq_qkv.fmt != dense_quant::Q4DenseFmt::Fp8 {
                                    self.ensure_verify_xq_i8(pf_x, Q4_D as i32, c_i32)?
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
                                c_i32,
                            )?;
                        }
                        _ => {
                            self.gemv_dense_b8(
                                in_proj_qkv,
                                pf_x,
                                pf_qkv,
                                8192,
                                Q4_D as i32,
                                c_i32,
                                0,
                            )?;
                            self.gemv_dense_b8(in_proj_z, pf_x, pf_z, 4096, Q4_D as i32, c_i32, 0)?;
                        }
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
                        let _ = (conv_state, ssm_state);
                        let gbase = d_slot_ptrs + ((1 + gi * 2) * 32 * 8) as u64;
                        let mut qkv = pf_qkv;
                        let mut z = pf_z;
                        let mut a = pf_a;
                        let mut b = pf_b;
                        let mut cw = conv_w.ptr;
                        let mut al = a_log.ptr;
                        let mut db = dt_bias.ptr;
                        let mut nw = norm_w.ptr;
                        let mut cs_ptrs = gbase;
                        let mut ss_ptrs = gbase + (32 * 8) as u64;
                        let mut out = pf_attn_out;
                        let mut sm = d_metas_base;
                        let mut oq = if fuse_gdn_i8 { pf_flist_xq } else { 0 };
                        let mut osc = if fuse_gdn_i8 { pf_flist_xsc } else { 0 };
                        let mut args: [*mut c_void; 14] = [
                            (&mut qkv as *mut CUdeviceptr).cast(),
                            (&mut z as *mut CUdeviceptr).cast(),
                            (&mut a as *mut CUdeviceptr).cast(),
                            (&mut b as *mut CUdeviceptr).cast(),
                            (&mut cw as *mut CUdeviceptr).cast(),
                            (&mut al as *mut CUdeviceptr).cast(),
                            (&mut db as *mut CUdeviceptr).cast(),
                            (&mut nw as *mut CUdeviceptr).cast(),
                            (&mut cs_ptrs as *mut CUdeviceptr).cast(),
                            (&mut ss_ptrs as *mut CUdeviceptr).cast(),
                            (&mut out as *mut CUdeviceptr).cast(),
                            (&mut sm as *mut CUdeviceptr).cast(),
                            (&mut oq as *mut CUdeviceptr).cast(),
                            (&mut osc as *mut CUdeviceptr).cast(),
                        ];
                        self.launch(self.fns.ms_gdn_decode_step, 32, c as u32, 1024, &mut args)?;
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
                        c_i32,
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
                    k_cache,
                    v_cache,
                    k_scales,
                    v_scales,
                    index_qk_proj,
                    idx_q_norm,
                    idx_k_norm,
                    idx_raw_k_ring,
                    idx_block_k,
                } => {
                    let pf_idx_c4 = pf_z; // [C, 640] f32 inside dead [B, 4096] f32!
                    let mut idx_done = false;
                    match (q_proj, k_proj, v_proj) {
                        (
                            DenseWeight::BlockQuant(bq_q),
                            DenseWeight::BlockQuant(bq_k),
                            DenseWeight::BlockQuant(bq_v),
                        ) if bq_q.fmt == bq_k.fmt && bq_q.fmt == bq_v.fmt => {
                            let t3_idx = match index_qk_proj {
                                Some(DenseWeight::BlockQuant(bq_idx)) if bq_idx.fmt == bq_q.fmt => {
                                    idx_done = true;
                                    Some((bq_idx, pf_idx_c4, 640))
                                }
                                _ => None,
                            };
                            let (xq_p, xs_p) = if bq_q.fmt != dense_quant::Q4DenseFmt::Fp8 {
                                self.ensure_verify_xq_i8(pf_x, Q4_D as i32, c_i32)?
                            } else {
                                (0, 0)
                            };
                            self.gemv_bq_multi4_launch(
                                (bq_q, pf_qkv, 8192),
                                (bq_k, pf_k_tmp, 512),
                                Some((bq_v, pf_v_tmp, 512)),
                                t3_idx,
                                pf_x,
                                xq_p,
                                xs_p,
                                Q4_D as i32,
                                c_i32,
                            )?;
                        }
                        _ => {
                            self.gemv_dense_b8(q_proj, pf_x, pf_qkv, 8192, Q4_D as i32, c_i32, 0)?;
                            self.gemv_dense_b8(k_proj, pf_x, pf_k_tmp, 512, Q4_D as i32, c_i32, 0)?;
                            self.gemv_dense_b8(v_proj, pf_x, pf_v_tmp, 512, Q4_D as i32, c_i32, 0)?;
                        }
                    }
                    if let Some(idx_proj) = index_qk_proj.as_ref().filter(|_| !idx_done) {
                        self.gemv_dense_b8(idx_proj, pf_x, pf_idx_c4, 640, Q4_D as i32, c_i32, 0)?;
                    }
                    let _ = (
                        k_cache,
                        v_cache,
                        k_scales,
                        v_scales,
                        idx_raw_k_ring,
                        idx_block_k,
                    );
                    let qbase = d_slot_ptrs + ((61 + qi * 6) * 32 * 8) as u64;
                    let mut kc_ptrs = qbase;
                    let mut vc_ptrs = qbase + (32 * 8) as u64;
                    let mut ks_ptrs = qbase + (64 * 8) as u64;
                    let mut vs_ptrs = qbase + (96 * 8) as u64;
                    let mut irk_ptrs = qbase + (128 * 8) as u64;
                    let mut ibk_ptrs = qbase + (160 * 8) as u64;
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
                        let mut ki8 = self.kv_mode;
                        let mut zc = self.zero_centered;
                        let mut args: [*mut c_void; 15] = [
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
                            (&mut ki8 as *mut i32).cast(),
                            (&mut zc as *mut i32).cast(),
                        ];
                        self.launch_pdl(
                            self.fns.ms_qsa_norm_rope_kv_write,
                            18,
                            c as u32,
                            256,
                            &mut args,
                        )?;
                    }
                    let mut sel_batch_ptr: CUdeviceptr = 0;
                    if let (Some(_), Some(iqn), Some(ikn)) = (index_qk_proj, idx_q_norm, idx_k_norm)
                    {
                        let max_blocks = (self.max_ctx >> 2) + 16;
                        let score_ctas = (max_blocks.div_ceil(8)).min(256) as u32;
                        let mut ip = pf_idx_c4;
                        let mut qnw = iqn.ptr;
                        let mut knw = ikn.ptr;
                        let mut ifr = self.inv_freq32.ptr;
                        let mut sm = d_metas_base;
                        let mut zc = self.zero_centered;
                        let mut iqo = ms_scr.d_idx_q.ptr;
                        let mut ia: [*mut c_void; 9] = [
                            (&mut ip as *mut CUdeviceptr).cast(),
                            (&mut qnw as *mut CUdeviceptr).cast(),
                            (&mut knw as *mut CUdeviceptr).cast(),
                            (&mut ifr as *mut CUdeviceptr).cast(),
                            (&mut sm as *mut CUdeviceptr).cast(),
                            (&mut zc as *mut i32).cast(),
                            (&mut iqo as *mut CUdeviceptr).cast(),
                            (&mut irk_ptrs as *mut CUdeviceptr).cast(),
                            (&mut ibk_ptrs as *mut CUdeviceptr).cast(),
                        ];
                        self.launch_pdl(
                            self.fns.ms_qsa_idx_prep_decode,
                            5,
                            c as u32,
                            128,
                            &mut ia,
                        )?;

                        let mut mstride = max_blocks as i32;
                        let mut isc = ms_scr.d_idx_scores.ptr;
                        if let Some((pfx_owner, pfx_len)) = pfx_info {
                            let (_, _, _, _, mut pfx_ibk) = self.qsa_prefix_ptrs(pfx_owner, qi);
                            let mut r0_zero = 0i32;
                            let mut m_one = 1i32;
                            let mut pfx_blks = (pfx_len / 4) as i32;
                            let mut sa: [*mut c_void; 9] = [
                                (&mut iqo as *mut CUdeviceptr).cast(),
                                (&mut ibk_ptrs as *mut CUdeviceptr).cast(),
                                (&mut sm as *mut CUdeviceptr).cast(),
                                (&mut r0_zero as *mut i32).cast(),
                                (&mut m_one as *mut i32).cast(),
                                (&mut mstride as *mut i32).cast(),
                                (&mut isc as *mut CUdeviceptr).cast(),
                                (&mut pfx_ibk as *mut CUdeviceptr).cast(),
                                (&mut pfx_blks as *mut i32).cast(),
                            ];
                            self.launch_pdl(
                                self.fns.ms_qsa_score_blocks_prefix_m,
                                score_ctas,
                                c as u32,
                                256,
                                &mut sa,
                            )?;
                        } else {
                            let mut sa: [*mut c_void; 5] = [
                                (&mut iqo as *mut CUdeviceptr).cast(),
                                (&mut ibk_ptrs as *mut CUdeviceptr).cast(),
                                (&mut sm as *mut CUdeviceptr).cast(),
                                (&mut mstride as *mut i32).cast(),
                                (&mut isc as *mut CUdeviceptr).cast(),
                            ];
                            self.launch_pdl(
                                self.fns.ms_qsa_score_blocks_decode,
                                score_ctas,
                                c as u32,
                                256,
                                &mut sa,
                            )?;
                        }

                        let mut sp_zero = 0i32;
                        let mut sb = ms_scr.d_sel_blocks.ptr;
                        let mut ra: [*mut c_void; 5] = [
                            (&mut isc as *mut CUdeviceptr).cast(),
                            (&mut sp_zero as *mut i32).cast(),
                            (&mut mstride as *mut i32).cast(),
                            (&mut sb as *mut CUdeviceptr).cast(),
                            (&mut sm as *mut CUdeviceptr).cast(),
                        ];
                        self.launch_pdl(
                            self.fns.pf_qsa_select_top512_fast,
                            1,
                            c as u32,
                            256,
                            &mut ra,
                        )?;
                        sel_batch_ptr = ms_scr.d_sel_blocks.ptr;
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
                    {
                        let mut qo = pf_q_rot;
                        let mut so = ms_scr.d_split_out.ptr;
                        let mut sml = ms_scr.d_split_ml.ptr;
                        let mut sm = d_metas_base;
                        let mut ki8 = self.qsa_kv_flags();
                        let mut a2: [*mut c_void; 10] = [
                            (&mut qo as *mut CUdeviceptr).cast(),
                            (&mut kc_ptrs as *mut CUdeviceptr).cast(),
                            (&mut vc_ptrs as *mut CUdeviceptr).cast(),
                            (&mut ks_ptrs as *mut CUdeviceptr).cast(),
                            (&mut vs_ptrs as *mut CUdeviceptr).cast(),
                            (&mut so as *mut CUdeviceptr).cast(),
                            (&mut sml as *mut CUdeviceptr).cast(),
                            (&mut sm as *mut CUdeviceptr).cast(),
                            (&mut ki8 as *mut i32).cast(),
                            (&mut sel_batch_ptr as *mut CUdeviceptr).cast(),
                        ];
                        if let Some((pfx_owner, pfx_len)) = pfx_info {
                            let (mut pk, mut pv, mut pks, mut pvs, _) =
                                self.qsa_prefix_ptrs(pfx_owner, qi);
                            let mut plen_i32 = pfx_len as i32;
                            if sel_batch_ptr != 0 && self.use_qsa_nvfp4_tc_decode() {
                                let mut r0_zero = 0i32;
                                let mut m_one = 1i32;
                                let mut ap: [*mut c_void; 17] = [
                                    (&mut qo as *mut CUdeviceptr).cast(),
                                    (&mut kc_ptrs as *mut CUdeviceptr).cast(),
                                    (&mut vc_ptrs as *mut CUdeviceptr).cast(),
                                    (&mut ks_ptrs as *mut CUdeviceptr).cast(),
                                    (&mut vs_ptrs as *mut CUdeviceptr).cast(),
                                    (&mut so as *mut CUdeviceptr).cast(),
                                    (&mut sml as *mut CUdeviceptr).cast(),
                                    (&mut sm as *mut CUdeviceptr).cast(),
                                    (&mut r0_zero as *mut i32).cast(),
                                    (&mut m_one as *mut i32).cast(),
                                    (&mut ki8 as *mut i32).cast(),
                                    (&mut sel_batch_ptr as *mut CUdeviceptr).cast(),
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
                                    c as u32,
                                    128,
                                    &mut ap,
                                )?;
                            } else {
                                let mut ap: [*mut c_void; 15] = [
                                    (&mut qo as *mut CUdeviceptr).cast(),
                                    (&mut kc_ptrs as *mut CUdeviceptr).cast(),
                                    (&mut vc_ptrs as *mut CUdeviceptr).cast(),
                                    (&mut ks_ptrs as *mut CUdeviceptr).cast(),
                                    (&mut vs_ptrs as *mut CUdeviceptr).cast(),
                                    (&mut so as *mut CUdeviceptr).cast(),
                                    (&mut sml as *mut CUdeviceptr).cast(),
                                    (&mut sm as *mut CUdeviceptr).cast(),
                                    (&mut ki8 as *mut i32).cast(),
                                    (&mut sel_batch_ptr as *mut CUdeviceptr).cast(),
                                    (&mut pk as *mut CUdeviceptr).cast(),
                                    (&mut pv as *mut CUdeviceptr).cast(),
                                    (&mut pks as *mut CUdeviceptr).cast(),
                                    (&mut pvs as *mut CUdeviceptr).cast(),
                                    (&mut plen_i32 as *mut i32).cast(),
                                ];
                                self.launch_pdl_3d(
                                    self.fns.ms_qsa_attn_decode_prefix,
                                    2,
                                    32,
                                    c as u32,
                                    256,
                                    &mut ap,
                                )?;
                            }
                        } else if sel_batch_ptr != 0 && self.use_qsa_nvfp4_tc_decode() {
                            self.launch_pdl_3d(
                                self.fns.ms_qsa_attn_decode_nvfp4_tc,
                                2,
                                32,
                                c as u32,
                                128,
                                &mut a2,
                            )?;
                        } else {
                            self.launch_pdl_3d(
                                self.fns.ms_qsa_attn_decode,
                                2,
                                32,
                                c as u32,
                                256,
                                &mut a2,
                            )?;
                        }
                        let mut qg = pf_q_gate;
                        let mut out = pf_attn_out;
                        let mut oq = if fuse_qsa_i8 { pf_flist_xq } else { 0 };
                        let mut osc = if fuse_qsa_i8 { pf_flist_xsc } else { 0 };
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
                            c as u32,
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
                        c_i32,
                        0,
                    )?;
                    if let Some(pf_ref) = self.pf_scratch.as_ref() {
                        pf_ref.x_q8_src.set(0);
                        pf_ref.x_quant_fmt.set(-1);
                    }
                    qi += 1;
                }
            }

            // MLP HC + Router + Shared Expert + Grouped `0-ULP` MoE across `c` slots
            run_hc_c4(&self.layers[l].mlp_hc, true)?;
            if let Some(df2) = &self.dflash2 {
                df2.maybe_record_layer_tap(l, true, pf_hc, pf_hc_norm, pf_x, 0, c)?;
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
                c_i32,
                0,
                0,
            )?;
            {
                let fuse_r_i8 = c > 1
                    && matches!(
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
                self.launch_pdl(self.fns.pf_moe_router_top8, c as u32, 1, 256, &mut ar)?;
                if fuse_r_i8 {
                    if let Some(pf_ref) = self.pf_scratch.as_ref() {
                        pf_ref.x_q8_src.set(pf_x);
                        pf_ref.x_quant_fmt.set(0);
                    }
                }
            }
            let sh_overlap_c = self.use_sh_overlap
                && c < 32
                && !self.use_mxf4_moe_decode
                && matches!(&layer.moe, MoeWeightsGpu::Nvfp4 { gate_up, .. } if gate_up.is_vram())
                && matches!(
                    (&layer.shared_gate_proj, &layer.shared_up_proj, &layer.shared_down_proj),
                    (
                        DenseWeight::BlockQuant(gb),
                        DenseWeight::BlockQuant(ub),
                        DenseWeight::BlockQuant(_),
                    ) if gb.fmt == ub.fmt
                );
            let mut sh_forked = false;
            match (&layer.shared_gate_proj, &layer.shared_up_proj) {
                (DenseWeight::Bf16(gb), DenseWeight::Bf16(ub)) => {
                    let mut wg = gb.ptr;
                    let mut wu = ub.ptr;
                    let mut x = pf_x;
                    let mut o = pf_sh_mid;
                    let mut rows = Q4_MOE_FF as i32;
                    let mut cols = Q4_D as i32;
                    let mut bb = c_i32;
                    let mut asw: [*mut c_void; 7] = [
                        (&mut wg as *mut CUdeviceptr).cast(),
                        (&mut wu as *mut CUdeviceptr).cast(),
                        (&mut x as *mut CUdeviceptr).cast(),
                        (&mut o as *mut CUdeviceptr).cast(),
                        (&mut rows as *mut i32).cast(),
                        (&mut cols as *mut i32).cast(),
                        (&mut bb as *mut i32).cast(),
                    ];
                    self.launch(
                        self.fns.shared_gate_up_swiglu_b8,
                        Q4_MOE_FF as u32,
                        (c as u32).div_ceil(8),
                        256,
                        &mut asw,
                    )?;
                }
                (DenseWeight::BlockQuant(gb), DenseWeight::BlockQuant(ub)) if gb.fmt == ub.fmt => {
                    let (mut xq, mut xs) = if c > 1 && gb.fmt != dense_quant::Q4DenseFmt::Fp8 {
                        self.ensure_verify_xq_i8(pf_x, Q4_D as i32, c_i32)?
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
                    let mut bb = c_i32;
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
                    let sh_exec_stream = if sh_overlap_c {
                        self.sh_fork()?;
                        sh_forked = true;
                        self.sh_stream
                    } else {
                        self.ctx.compute_stream
                    };
                    self.launch_pdl_on_stream(
                        sh_exec_stream,
                        self.fns.bq_shared_gate_up_swiglu_b8,
                        (Q4_MOE_FF / 2) as u32,
                        (c as u32).div_ceil(8),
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
                        c_i32,
                        0,
                    )?;
                    self.gemv_dense_b8(
                        &layer.shared_up_proj,
                        pf_x,
                        pf_sh_u,
                        Q4_MOE_FF as i32,
                        Q4_D as i32,
                        c_i32,
                        0,
                    )?;
                    let mut g = pf_sh_g;
                    let mut u = pf_sh_u;
                    let mut o = pf_sh_mid;
                    let mut ob_null: CUdeviceptr = 0;
                    let mut oq_null: CUdeviceptr = 0;
                    let mut osc_null: CUdeviceptr = 0;
                    let mut qf = -1i32;
                    let mut asw: [*mut c_void; 7] = [
                        (&mut g as *mut CUdeviceptr).cast(),
                        (&mut u as *mut CUdeviceptr).cast(),
                        (&mut o as *mut CUdeviceptr).cast(),
                        (&mut ob_null as *mut CUdeviceptr).cast(),
                        (&mut oq_null as *mut CUdeviceptr).cast(),
                        (&mut osc_null as *mut CUdeviceptr).cast(),
                        (&mut qf as *mut i32).cast(),
                    ];
                    self.launch(self.fns.pf_shared_swiglu, 1, c as u32, 128, &mut asw)?;
                }
            }
            if let Some(pf_ref) = self.pf_scratch.as_ref() {
                pf_ref.x_q8_src.set(0);
                pf_ref.x_quant_fmt.set(-1);
            }
            if sh_forked {
                if let DenseWeight::BlockQuant(bq) = &layer.shared_down_proj {
                    let mut wm = bq.main.ptr;
                    let mut wa = bq.aux.as_ref().map_or(0, |buf| buf.ptr);
                    let mut ws = bq.scales_f16.ptr;
                    let mut xf = pf_sh_mid;
                    let mut xq_null: CUdeviceptr = 0;
                    let mut xs_null: CUdeviceptr = 0;
                    let mut yo = pf_sh_out;
                    let mut r = Q4_D as i32;
                    let mut cols_i = Q4_MOE_FF as i32;
                    let mut bb = c_i32;
                    let mut fmt = bq.fmt.as_kernel_fmt().unwrap_or(0);
                    let mut po = 0i32;
                    let mut args: [*mut c_void; 12] = [
                        (&mut wm as *mut CUdeviceptr).cast(),
                        (&mut wa as *mut CUdeviceptr).cast(),
                        (&mut ws as *mut CUdeviceptr).cast(),
                        (&mut xf as *mut CUdeviceptr).cast(),
                        (&mut xq_null as *mut CUdeviceptr).cast(),
                        (&mut xs_null as *mut CUdeviceptr).cast(),
                        (&mut yo as *mut CUdeviceptr).cast(),
                        (&mut r as *mut i32).cast(),
                        (&mut cols_i as *mut i32).cast(),
                        (&mut bb as *mut i32).cast(),
                        (&mut fmt as *mut i32).cast(),
                        (&mut po as *mut i32).cast(),
                    ];
                    self.launch_pdl_on_stream(
                        self.sh_stream,
                        self.fns.bq_gemv_1r_b8,
                        (Q4_D as u32).div_ceil(8),
                        (c as u32).div_ceil(8),
                        256,
                        &mut args,
                    )?;
                    self.sh_record_join()?;
                }
            } else {
                self.gemv_dense_b8(
                    &layer.shared_down_proj,
                    pf_sh_mid,
                    pf_sh_out,
                    Q4_D as i32,
                    Q4_MOE_FF as i32,
                    c_i32,
                    0,
                )?;
            }
            if let Some(pf_ref) = self.pf_scratch.as_ref() {
                pf_ref.x_q8_src.set(0);
                pf_ref.x_quant_fmt.set(-1);
            }

            match &layer.moe {
                MoeWeightsGpu::Fp8 {
                    gate_up,
                    gate_up_sc,
                    down,
                    down_sc,
                } => {
                    {
                        let mut ids = pf_top8_ids;
                        let mut eo = pf_exp_offsets;
                        let mut et = pf_exp_tok_idx;
                        let mut es = pf_exp_slot_idx;
                        let mut pairs = (c * Q4_TOP_K) as i32;
                        let mut ags: [*mut c_void; 5] = [
                            (&mut ids as *mut CUdeviceptr).cast(),
                            (&mut eo as *mut CUdeviceptr).cast(),
                            (&mut et as *mut CUdeviceptr).cast(),
                            (&mut es as *mut CUdeviceptr).cast(),
                            (&mut pairs as *mut i32).cast(),
                        ];
                        self.launch(self.fns.pf_moe_group_sort, 1, 1, 256, &mut ags)?;
                    }
                    {
                        let mut gu = gate_up.dev_ptr();
                        let mut gus = gate_up_sc.dev_ptr();
                        let mut x = pf_x;
                        let mut eo = pf_exp_offsets;
                        let mut et = pf_exp_tok_idx;
                        let mut es = pf_exp_slot_idx;
                        let mut mid = pf_moe_mid;
                        let mut a1: [*mut c_void; 7] = [
                            (&mut gu as *mut CUdeviceptr).cast(),
                            (&mut gus as *mut CUdeviceptr).cast(),
                            (&mut x as *mut CUdeviceptr).cast(),
                            (&mut eo as *mut CUdeviceptr).cast(),
                            (&mut et as *mut CUdeviceptr).cast(),
                            (&mut es as *mut CUdeviceptr).cast(),
                            (&mut mid as *mut CUdeviceptr).cast(),
                        ];
                        self.launch(
                            self.fns.vf_moe_fp8_up_grouped,
                            (Q4_MOE_FF / 8) as u32,
                            max_tile_slots,
                            256,
                            &mut a1,
                        )?;
                    }
                    {
                        let mut dn = down.dev_ptr();
                        let mut dns = down_sc.dev_ptr();
                        let mut mid = pf_moe_mid;
                        let mut eo = pf_exp_offsets;
                        let mut et = pf_exp_tok_idx;
                        let mut es = pf_exp_slot_idx;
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
                            self.fns.vf_moe_fp8_down_grouped,
                            (Q4_D / 8) as u32,
                            max_tile_slots,
                            256,
                            &mut a2,
                        )?;
                    }
                    {
                        let mut bp = pf_moe_down_out;
                        let mut tw = pf_top8_w;
                        let mut ti = pf_top8_ids;
                        let mut sc2_null: CUdeviceptr = 0;
                        let mut so = pf_sh_out;
                        let mut sg = pf_sh_gate;
                        let mut bo = pf_branch;
                        let mut a3: [*mut c_void; 7] = [
                            (&mut bp as *mut CUdeviceptr).cast(),
                            (&mut tw as *mut CUdeviceptr).cast(),
                            (&mut ti as *mut CUdeviceptr).cast(),
                            (&mut sc2_null as *mut CUdeviceptr).cast(),
                            (&mut so as *mut CUdeviceptr).cast(),
                            (&mut sg as *mut CUdeviceptr).cast(),
                            (&mut bo as *mut CUdeviceptr).cast(),
                        ];
                        self.launch(
                            self.fns.vf_moe_reduce8_shared,
                            (Q4_D / 256) as u32,
                            c as u32,
                            256,
                            &mut a3,
                        )?;
                    }
                }
                MoeWeightsGpu::Nvfp4 {
                    gate_up,
                    gate_up_sc,
                    gate_up_sc2,
                    down,
                    down_sc,
                    down_sc2,
                } => {
                    let is_res = gate_up.is_vram();
                    let gu_p = gate_up.dev_ptr();
                    let gusc_p = gate_up_sc.dev_ptr();
                    let gusc2_p = gate_up_sc2.dev_ptr();
                    let dn_p = down.dev_ptr();
                    let dnsc_p = down_sc.dev_ptr();
                    let dnsc2_p = down_sc2.dev_ptr();
                    let handled_bevy = if !is_res && self.bevy_enabled && c >= 2 {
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
                            c,
                        )?
                    } else {
                        false
                    };
                    if handled_bevy {
                        // Already computed via Bevy VRAM Expert Cache + h2d_stream DMA overlap (`0-ULP == Resident`)!
                    } else if self.use_mxf4_moe_decode {
                        self.run_nvfp4_moe_mxf4_n8(
                            gu_p,
                            gusc_p,
                            gusc2_p,
                            dn_p,
                            dnsc_p,
                            dnsc2_p,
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
                            c,
                        )?;
                    } else if c <= 5 {
                        {
                            let mut gu = gu_p;
                            let mut gus = gusc_p;
                            let mut gus2 = gusc2_p;
                            let mut x = pf_x;
                            let mut ids = pf_top8_ids;
                            let mut mid = pf_moe_mid;
                            let mut a1: [*mut c_void; 6] = [
                                (&mut gu as *mut CUdeviceptr).cast(),
                                (&mut gus as *mut CUdeviceptr).cast(),
                                (&mut gus2 as *mut CUdeviceptr).cast(),
                                (&mut x as *mut CUdeviceptr).cast(),
                                (&mut ids as *mut CUdeviceptr).cast(),
                                (&mut mid as *mut CUdeviceptr).cast(),
                            ];
                            self.launch_pdl(
                                self.fns.moe_nvfp4_up_swiglu,
                                (Q4_MOE_FF / 16) as u32,
                                (c * Q4_TOP_K) as u32,
                                256,
                                &mut a1,
                            )?;
                        }
                        {
                            let mut dn = dn_p;
                            let mut dns = dnsc_p;
                            let mut dns2 = dnsc2_p;
                            let mut mid = pf_moe_mid;
                            let mut ids = pf_top8_ids;
                            let mut ws = pf_top8_w;
                            let mut so = pf_sh_out;
                            let mut sg = pf_sh_gate;
                            let mut bo = pf_branch;
                            let mut a2: [*mut c_void; 9] = [
                                (&mut dn as *mut CUdeviceptr).cast(),
                                (&mut dns as *mut CUdeviceptr).cast(),
                                (&mut dns2 as *mut CUdeviceptr).cast(),
                                (&mut mid as *mut CUdeviceptr).cast(),
                                (&mut ids as *mut CUdeviceptr).cast(),
                                (&mut ws as *mut CUdeviceptr).cast(),
                                (&mut so as *mut CUdeviceptr).cast(),
                                (&mut sg as *mut CUdeviceptr).cast(),
                                (&mut bo as *mut CUdeviceptr).cast(),
                            ];
                            if sh_forked {
                                self.sh_wait_join()?;
                            }
                            self.launch_pdl(
                                self.fns.moe_nvfp4_down_reduce,
                                (Q4_D / 16) as u32,
                                c as u32,
                                128,
                                &mut a2,
                            )?;
                        }
                    } else {
                        {
                            let mut ids = pf_top8_ids;
                            let mut eo = pf_exp_offsets;
                            let mut et = pf_exp_tok_idx;
                            let mut es = pf_exp_slot_idx;
                            let mut pairs = (c * Q4_TOP_K) as i32;
                            let mut ags: [*mut c_void; 5] = [
                                (&mut ids as *mut CUdeviceptr).cast(),
                                (&mut eo as *mut CUdeviceptr).cast(),
                                (&mut et as *mut CUdeviceptr).cast(),
                                (&mut es as *mut CUdeviceptr).cast(),
                                (&mut pairs as *mut i32).cast(),
                            ];
                            self.launch_pdl(self.fns.pf_moe_group_sort, 1, 1, 256, &mut ags)?;
                        }
                        {
                            let mut gu = gate_up.dev_ptr();
                            let mut gus = gate_up_sc.dev_ptr();
                            let mut gus2 = gate_up_sc2.dev_ptr();
                            let mut x = pf_x;
                            let mut eo = pf_exp_offsets;
                            let mut et = pf_exp_tok_idx;
                            let mut es = pf_exp_slot_idx;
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
                        }
                        {
                            let mut dn = down.dev_ptr();
                            let mut dns = down_sc.dev_ptr();
                            let mut mid = pf_moe_mid;
                            let mut eo = pf_exp_offsets;
                            let mut et = pf_exp_tok_idx;
                            let mut es = pf_exp_slot_idx;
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
                        }
                        {
                            let mut bp = pf_moe_down_out;
                            let mut tw = pf_top8_w;
                            let mut ti = pf_top8_ids;
                            let mut dsc2 = down_sc2.dev_ptr();
                            let mut so = pf_sh_out;
                            let mut sg = pf_sh_gate;
                            let mut bo = pf_branch;
                            let mut a3: [*mut c_void; 7] = [
                                (&mut bp as *mut CUdeviceptr).cast(),
                                (&mut tw as *mut CUdeviceptr).cast(),
                                (&mut ti as *mut CUdeviceptr).cast(),
                                (&mut dsc2 as *mut CUdeviceptr).cast(),
                                (&mut so as *mut CUdeviceptr).cast(),
                                (&mut sg as *mut CUdeviceptr).cast(),
                                (&mut bo as *mut CUdeviceptr).cast(),
                            ];
                            if sh_forked {
                                self.sh_wait_join()?;
                            }
                            self.launch_pdl(
                                self.fns.vf_moe_reduce8_shared,
                                (Q4_D / 256) as u32,
                                c as u32,
                                256,
                                &mut a3,
                            )?;
                        }
                    }
                }
                MoeWeightsGpu::Flist {
                    w13_codes,
                    w13_u8_scales,
                    w13_row_scales,
                    w13_offsets,
                    w2_codes,
                    w2_u8_scales,
                    w2_row_scales,
                    w2_offsets,
                    half_bpws,
                } => {
                    {
                        let mut ids = pf_top8_ids;
                        let mut eo = pf_exp_offsets;
                        let mut et = pf_exp_tok_idx;
                        let mut es = pf_exp_slot_idx;
                        let mut pairs = (c * Q4_TOP_K) as i32;
                        let mut ags: [*mut c_void; 5] = [
                            (&mut ids as *mut CUdeviceptr).cast(),
                            (&mut eo as *mut CUdeviceptr).cast(),
                            (&mut et as *mut CUdeviceptr).cast(),
                            (&mut es as *mut CUdeviceptr).cast(),
                            (&mut pairs as *mut i32).cast(),
                        ];
                        self.launch_pdl(self.fns.pf_moe_group_sort, 1, 1, 256, &mut ags)?;
                    }
                    {
                        let mut x = pf_x;
                        let mut xq = pf_flist_xq;
                        let mut xsc = pf_flist_xsc;
                        let mut cols = Q4_D as i32;
                        let mut aq: [*mut c_void; 4] = [
                            (&mut x as *mut CUdeviceptr).cast(),
                            (&mut xq as *mut CUdeviceptr).cast(),
                            (&mut xsc as *mut CUdeviceptr).cast(),
                            (&mut cols as *mut i32).cast(),
                        ];
                        self.launch_pdl(
                            self.fns.pf_flist_quant_act,
                            (Q4_D / 128) as u32,
                            c as u32,
                            32,
                            &mut aq,
                        )?;
                    }
                    {
                        let mut wc = w13_codes.dev_ptr();
                        let mut wu = w13_u8_scales.dev_ptr();
                        let mut wr = w13_row_scales.dev_ptr();
                        let mut wo = w13_offsets.ptr;
                        let mut hb = half_bpws.ptr;
                        let mut xq = pf_flist_xq;
                        let mut xsc = pf_flist_xsc;
                        let mut lut = self.flist_lut.ptr;
                        let mut eo = pf_exp_offsets;
                        let mut et = pf_exp_tok_idx;
                        let mut es = pf_exp_slot_idx;
                        let mut mid = pf_moe_mid;
                        let mut a1: [*mut c_void; 12] = [
                            (&mut wc as *mut CUdeviceptr).cast(),
                            (&mut wu as *mut CUdeviceptr).cast(),
                            (&mut wr as *mut CUdeviceptr).cast(),
                            (&mut wo as *mut CUdeviceptr).cast(),
                            (&mut hb as *mut CUdeviceptr).cast(),
                            (&mut xq as *mut CUdeviceptr).cast(),
                            (&mut xsc as *mut CUdeviceptr).cast(),
                            (&mut lut as *mut CUdeviceptr).cast(),
                            (&mut eo as *mut CUdeviceptr).cast(),
                            (&mut et as *mut CUdeviceptr).cast(),
                            (&mut es as *mut CUdeviceptr).cast(),
                            (&mut mid as *mut CUdeviceptr).cast(),
                        ];
                        self.launch_pdl(
                            self.fns.vf_moe_flist_up_grouped,
                            (Q4_MOE_FF / 16) as u32,
                            max_tile_slots,
                            256,
                            &mut a1,
                        )?;
                    }
                    {
                        let mut m = pf_moe_mid;
                        let mut mq = pf_flist_xq;
                        let mut msc = pf_flist_xsc;
                        let mut cols = Q4_MOE_FF as i32;
                        let mut aq: [*mut c_void; 4] = [
                            (&mut m as *mut CUdeviceptr).cast(),
                            (&mut mq as *mut CUdeviceptr).cast(),
                            (&mut msc as *mut CUdeviceptr).cast(),
                            (&mut cols as *mut i32).cast(),
                        ];
                        self.launch_pdl(
                            self.fns.pf_flist_quant_act,
                            (Q4_MOE_FF / 128) as u32,
                            (c * Q4_TOP_K) as u32,
                            32,
                            &mut aq,
                        )?;
                    }
                    {
                        let mut wc = w2_codes.dev_ptr();
                        let mut wu = w2_u8_scales.dev_ptr();
                        let mut wr = w2_row_scales.dev_ptr();
                        let mut wo = w2_offsets.ptr;
                        let mut hb = half_bpws.ptr;
                        let mut mq = pf_flist_xq;
                        let mut msc = pf_flist_xsc;
                        let mut lut = self.flist_lut.ptr;
                        let mut eo = pf_exp_offsets;
                        let mut et = pf_exp_tok_idx;
                        let mut es = pf_exp_slot_idx;
                        let mut bp = pf_moe_down_out;
                        let mut a2: [*mut c_void; 12] = [
                            (&mut wc as *mut CUdeviceptr).cast(),
                            (&mut wu as *mut CUdeviceptr).cast(),
                            (&mut wr as *mut CUdeviceptr).cast(),
                            (&mut wo as *mut CUdeviceptr).cast(),
                            (&mut hb as *mut CUdeviceptr).cast(),
                            (&mut mq as *mut CUdeviceptr).cast(),
                            (&mut msc as *mut CUdeviceptr).cast(),
                            (&mut lut as *mut CUdeviceptr).cast(),
                            (&mut eo as *mut CUdeviceptr).cast(),
                            (&mut et as *mut CUdeviceptr).cast(),
                            (&mut es as *mut CUdeviceptr).cast(),
                            (&mut bp as *mut CUdeviceptr).cast(),
                        ];
                        self.launch_pdl(
                            self.fns.vf_moe_flist_down_grouped,
                            (Q4_D / 64) as u32,
                            max_tile_slots,
                            256,
                            &mut a2,
                        )?;
                    }
                    {
                        let mut bp = pf_moe_down_out;
                        let mut tw = pf_top8_w;
                        let mut ti = pf_top8_ids;
                        let mut sc2_null: CUdeviceptr = 0;
                        let mut so = pf_sh_out;
                        let mut sg = pf_sh_gate;
                        let mut bo = pf_branch;
                        let mut a3: [*mut c_void; 7] = [
                            (&mut bp as *mut CUdeviceptr).cast(),
                            (&mut tw as *mut CUdeviceptr).cast(),
                            (&mut ti as *mut CUdeviceptr).cast(),
                            (&mut sc2_null as *mut CUdeviceptr).cast(),
                            (&mut so as *mut CUdeviceptr).cast(),
                            (&mut sg as *mut CUdeviceptr).cast(),
                            (&mut bo as *mut CUdeviceptr).cast(),
                        ];
                        self.launch(
                            self.fns.vf_moe_reduce8_shared,
                            (Q4_D / 256) as u32,
                            c as u32,
                            256,
                            &mut a3,
                        )?;
                    }
                }
                MoeWeightsGpu::Bf16 { gate_up, down } => {
                    for s in 0..c {
                        let x_s = pf_x + (s * Q4_D * 4) as u64;
                        let ids_s = pf_top8_ids + (s * Q4_TOP_K * 4) as u64;
                        let ws_s = pf_top8_w + (s * Q4_TOP_K * 4) as u64;
                        let mid_s = pf_moe_mid + (s * Q4_TOP_K * Q4_MOE_FF * 4) as u64;
                        let so_s = pf_sh_out + (s * Q4_D * 4) as u64;
                        let sg_s = pf_sh_gate + (s * 4) as u64;
                        let out_s = pf_branch + (s * Q4_D * 4) as u64;
                        let mut gu = gate_up.dev_ptr();
                        let mut x = x_s;
                        let mut ids = ids_s;
                        let mut mid = mid_s;
                        let mut a1: [*mut c_void; 4] = [
                            (&mut gu as *mut CUdeviceptr).cast(),
                            (&mut x as *mut CUdeviceptr).cast(),
                            (&mut ids as *mut CUdeviceptr).cast(),
                            (&mut mid as *mut CUdeviceptr).cast(),
                        ];
                        self.launch(
                            self.fns.moe_bf16_up_swiglu,
                            (Q4_MOE_FF / 8) as u32,
                            Q4_TOP_K as u32,
                            256,
                            &mut a1,
                        )?;
                        let mut dn = down.dev_ptr();
                        let mut ws = ws_s;
                        let mut so = so_s;
                        let mut sg = sg_s;
                        let mut out = out_s;
                        let mut a2: [*mut c_void; 7] = [
                            (&mut dn as *mut CUdeviceptr).cast(),
                            (&mut mid as *mut CUdeviceptr).cast(),
                            (&mut ids as *mut CUdeviceptr).cast(),
                            (&mut ws as *mut CUdeviceptr).cast(),
                            (&mut so as *mut CUdeviceptr).cast(),
                            (&mut sg as *mut CUdeviceptr).cast(),
                            (&mut out as *mut CUdeviceptr).cast(),
                        ];
                        self.launch(
                            self.fns.moe_bf16_down_reduce,
                            (Q4_D / 8) as u32,
                            1,
                            256,
                            &mut a2,
                        )?;
                    }
                }
            }
        }

        // 3. Final HC + Certified `NVFP4` Proxy / Weight-sharing LM Head + Batched Argmax + DFlash2 per-slot tap commit!
        run_hc_c4(&self.final_hc, true)?;
        let readback_n =
            self.dispatch_batch_decode_lm_head_911(slots, pf_x, logits_c4, argmax_c4, lm_action)?;
        if let Some(df2) = &mut self.dflash2 {
            for (s, &sl) in slots.iter().enumerate() {
                df2.select_seq(sl)?;
                df2.commit_tap_range(s, 1)?;
            }
            df2.select_seq(0)?;
        }
        for (s, &sl) in slots.iter().enumerate() {
            let dst_hc = if sl == 0 {
                self.d_hc.ptr
            } else {
                self.extra_slots[sl - 1].d_hc.ptr
            };
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                        dst_hc,
                        pf_hc + (s * Q4_HC_D * 4) as u64,
                        Q4_HC_D * 4,
                        self.ctx.compute_stream,
                    ),
                    "DtoD(c4_hc_keep)",
                )?;
            }
        }
        self.ctx.sync_compute()?;
        if readback_n == 0 {
            return Ok(Vec::new());
        }
        let mut next_toks = [0i32; 32];
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoH_v2)(
                    next_toks.as_mut_ptr().cast(),
                    argmax_c4,
                    readback_n * 4,
                ),
                "cuMemcpyDtoH(c4_argmax)",
            )?;
        }
        Ok(next_toks[..readback_n].iter().map(|&t| t as u32).collect())
    }

    /// Current committed token position `pos` for physical slot `slot` (`0..num_slots()`).
    #[inline]
    pub fn slot_pos(&self, slot: usize) -> usize {
        if slot == 0 {
            self.pos
        } else {
            self.extra_slots.get(slot - 1).map_or(0, |s| s.pos)
        }
    }

    /// Returns `true` when QSA KV cache uses Hadamard NVFP4 (`kv_mode == 2`).
    #[inline]
    pub fn kv_is_nvfp4(&self) -> bool {
        self.kv_mode == 2
    }

    /// Canonical KV mode label for `PromptParkKey` disambiguation.
    #[inline]
    pub fn kv_mode_label(&self) -> &'static str {
        match self.kv_mode {
            2 => "nvfp4",
            1 => "int8",
            _ => "fp16",
        }
    }

    #[allow(clippy::type_complexity)]
    pub(super) fn capture_active_non_kv_state(
        &self,
        mode: crate::sticky_slot::GdnRestQuantMode,
    ) -> Result<(Vec<u8>, Vec<f32>, usize, usize, Vec<u8>), String> {
        let (ssm_blob, _) = self.park_gdn_states_resting(mode)?;
        let gdn_layers = self
            .layers
            .iter()
            .filter(|l| matches!(l.attn, AttnLayerGpu::Gdn { .. }))
            .count();
        let n_rows = gdn_layers * 32 * 128;
        let cols = 128usize;
        let (conv_f32, extra) = self.capture_active_conv_and_extra()?;
        Ok((ssm_blob, conv_f32, n_rows, cols, extra))
    }

    fn restore_active_non_kv_state(
        &mut self,
        ssm_blob: &[u8],
        conv_f32: &[f32],
        mode: crate::sticky_slot::GdnRestQuantMode,
        extra: &[u8],
        allow_gt_pos: bool,
    ) -> Result<usize, String> {
        if extra.len() < 8 + 6 * 8 || &extra[..8] != b"Q4CKPT01" {
            return Err("invalid Q4CKPT01 header".into());
        }
        let mut cur = 8usize;
        let read_u64 = |buf: &[u8], c: &mut usize| -> Result<u64, String> {
            if *c + 8 > buf.len() {
                return Err("truncated Q4CKPT01 u64".into());
            }
            let v = u64::from_le_bytes(buf[*c..*c + 8].try_into().unwrap());
            *c += 8;
            Ok(v)
        };
        let read_i64 = |buf: &[u8], c: &mut usize| -> Result<i64, String> {
            if *c + 8 > buf.len() {
                return Err("truncated Q4CKPT01 i64".into());
            }
            let v = i64::from_le_bytes(buf[*c..*c + 8].try_into().unwrap());
            *c += 8;
            Ok(v)
        };
        let read_u32 = |buf: &[u8], c: &mut usize| -> Result<u32, String> {
            if *c + 4 > buf.len() {
                return Err("truncated Q4CKPT01 u32".into());
            }
            let v = u32::from_le_bytes(buf[*c..*c + 4].try_into().unwrap());
            *c += 4;
            Ok(v)
        };

        let target_pos = read_u64(extra, &mut cur)? as usize;
        let ple_prev1 = read_i64(extra, &mut cur)?;
        let ple_prev2 = read_i64(extra, &mut cur)?;
        let _df2_ctx_end = read_u64(extra, &mut cur)? as usize;
        let df2_lo = read_u64(extra, &mut cur)? as usize;
        let mtp_pos = read_u64(extra, &mut cur)? as usize;

        if !allow_gt_pos && target_pos > self.pos {
            return Err(format!(
                "Q4 checkpoint target_pos ({target_pos}) > slot pos ({})",
                self.pos
            ));
        }

        let old_pos = self.pos;
        self.restore_gdn_states_resting(ssm_blob, mode)?;

        let mut conv_off = 0usize;
        for layer in &self.layers {
            if let AttnLayerGpu::Gdn { conv_state, .. } = &layer.attn {
                let n = conv_state.byte_len / 4;
                if conv_off + n > conv_f32.len() {
                    return Err("Q4 checkpoint conv_f32 truncated".into());
                }
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemcpyHtoD_v2)(
                            conv_state.ptr,
                            conv_f32[conv_off..conv_off + n].as_ptr().cast(),
                            conv_state.byte_len,
                        ),
                        "cuMemcpyHtoD(q4_ckpt_gdn_conv)",
                    )?;
                }
                conv_off += n;
            }
        }

        let hc_len = read_u64(extra, &mut cur)? as usize;
        if hc_len != self.d_hc.byte_len || cur + hc_len > extra.len() {
            return Err("Q4 checkpoint d_hc len mismatch".into());
        }
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyHtoD_v2)(
                    self.d_hc.ptr,
                    extra[cur..cur + hc_len].as_ptr().cast(),
                    hc_len,
                ),
                "cuMemcpyHtoD(q4_ckpt_d_hc)",
            )?;
        }
        cur += hc_len;

        let ple_cnt = read_u32(extra, &mut cur)? as usize;
        let mut seen_ple = 0usize;
        for layer in &self.layers {
            if let Some(ple) = &layer.ple {
                let len = read_u64(extra, &mut cur)? as usize;
                if len != ple.conv_hist4.byte_len || cur + len > extra.len() {
                    return Err("Q4 checkpoint ple_conv_hist4 len mismatch".into());
                }
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemcpyHtoD_v2)(
                            ple.conv_hist4.ptr,
                            extra[cur..cur + len].as_ptr().cast(),
                            len,
                        ),
                        "cuMemcpyHtoD(q4_ckpt_ple_hist)",
                    )?;
                }
                cur += len;
                seen_ple += 1;
            }
        }
        if seen_ple != ple_cnt {
            return Err("Q4 checkpoint ple count mismatch".into());
        }

        let qsa_cnt = read_u32(extra, &mut cur)? as usize;
        let mut seen_qsa = 0usize;
        for layer in &self.layers {
            if let AttnLayerGpu::Qsa {
                idx_raw_k_ring,
                idx_block_k,
                ..
            } = &layer.attn
            {
                let len = read_u64(extra, &mut cur)? as usize;
                if len != idx_raw_k_ring.byte_len || cur + len > extra.len() {
                    return Err("Q4 checkpoint idx_raw_k_ring len mismatch".into());
                }
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemcpyHtoD_v2)(
                            idx_raw_k_ring.ptr,
                            extra[cur..cur + len].as_ptr().cast(),
                            len,
                        ),
                        "cuMemcpyHtoD(q4_ckpt_qsa_ring)",
                    )?;
                }
                // Zero any idx_block_k blocks at or after `target_pos >> 2` written beyond `target_pos`.
                if !allow_gt_pos && old_pos >= target_pos {
                    let start_blk = target_pos >> 2;
                    let end_blk = ((old_pos >> 2) + 2).min(idx_block_k.byte_len / 256);
                    if end_blk > start_blk {
                        let byte_off = start_blk * 256;
                        let byte_len = (end_blk - start_blk) * 256;
                        idx_block_k.zero_rw_range(byte_off, byte_off + byte_len)?;
                    }
                }
                cur += len;
                seen_qsa += 1;
            }
        }
        if seen_qsa != qsa_cnt {
            return Err("Q4 checkpoint qsa count mismatch".into());
        }

        self.pos = target_pos;
        self.has_decode_tokens = false;
        self.ple_prev1 = ple_prev1;
        self.ple_prev2 = ple_prev2;
        self.logits_dirty.set(false);
        self.logits_dirty_forbid.set(false);
        self.logits_dirty_allow_bitset.set(false);
        if let Some(df2) = &mut self.dflash2 {
            if allow_gt_pos {
                // Full-slot restore from PromptParkPool does not copy DFlash2 ring KV, so clamp lo=target_pos.
                df2.rewind_cur_seq(target_pos, target_pos);
            } else {
                df2.rewind_cur_seq(target_pos, df2_lo);
            }
        }
        if let Some(mtp) = &mut self.mtp {
            mtp.committed_pos = mtp_pos.min(target_pos);
            mtp.pending_toks.clear();
        }
        Ok(target_pos)
    }

    /// Captures a slot-bound prompt-end non-KV checkpoint into `store` (Issue #668 Track 2 & 3).
    pub fn save_slot_prompt_end_checkpoint(
        &mut self,
        slot: usize,
        prompt: &[u32],
        mode: crate::sticky_slot::GdnRestQuantMode,
        store: &mut crate::sticky_slot::GdnPromptEndStore,
    ) -> Result<(), String> {
        self.save_slot_prompt_end_checkpoint_with_anchor(slot, prompt, mode, store, false)
    }

    /// Captures a slot-bound prompt-end non-KV checkpoint with explicit `#1023` turn-anchor flag.
    pub fn save_slot_prompt_end_checkpoint_with_anchor(
        &mut self,
        slot: usize,
        prompt: &[u32],
        mode: crate::sticky_slot::GdnRestQuantMode,
        store: &mut crate::sticky_slot::GdnPromptEndStore,
        is_anchor: bool,
    ) -> Result<(), String> {
        let role = if is_anchor {
            crate::sticky_slot::GdnCheckpointRole::TurnAnchor
        } else {
            crate::sticky_slot::GdnCheckpointRole::TurnEnd
        };
        self.save_slot_checkpoint_with_bucket(slot, prompt, prompt.len() / 512, mode, store, role)
    }

    /// Captures a slot-bound interior edit-boundary checkpoint into `store` (`Issue #787`, `#1082`),
    /// using a disjoint bucket namespace (`high bit set`) and `FrontInteriorAnchor` role so
    /// subsequent `TurnEnd` / `TurnAnchor` saves on the same slot never overwrite or prematurely
    /// evict the front interior checkpoint.
    pub fn save_slot_interior_checkpoint(
        &mut self,
        slot: usize,
        prefix: &[u32],
        mode: crate::sticky_slot::GdnRestQuantMode,
        store: &mut crate::sticky_slot::GdnPromptEndStore,
    ) -> Result<(), String> {
        let bucket = (prefix.len() / 512) | (1usize << (usize::BITS - 1));
        self.save_slot_checkpoint_with_bucket(
            slot,
            prefix,
            bucket,
            mode,
            store,
            crate::sticky_slot::GdnCheckpointRole::FrontInteriorAnchor,
        )
    }

    fn save_slot_checkpoint_with_bucket(
        &mut self,
        slot: usize,
        prompt: &[u32],
        bucket: usize,
        mode: crate::sticky_slot::GdnRestQuantMode,
        store: &mut crate::sticky_slot::GdnPromptEndStore,
        role: crate::sticky_slot::GdnCheckpointRole,
    ) -> Result<(), String> {
        if slot >= self.num_slots() || prompt.is_empty() {
            return Ok(());
        }
        self.ctx.bind_current()?;
        self.sync_pending_gdn_commit()?;
        self.ctx.sync_compute()?;
        if self.ssm_parity != 0 {
            self.ensure_canonical_ssm_parity()?;
        }
        if slot != 0 {
            if let Some(df2) = &mut self.dflash2 {
                let _ = df2.select_seq(slot);
            }
            self.swap_slot_state(slot);
        }
        let res = if self.pos == prompt.len() {
            self.capture_active_non_kv_state(mode)
        } else {
            Err(format!(
                "prompt-end checkpoint pos mismatch: slot={slot} pos={} prompt_len={}",
                self.pos,
                prompt.len()
            ))
        };
        if slot != 0 {
            self.swap_slot_state(slot);
            if let Some(df2) = &mut self.dflash2 {
                let _ = df2.select_seq(0);
            }
        }
        let (ssm_blob, conv_f32, n_rows, cols, extra) = res?;
        let hash = crate::sticky_slot::prefix_token_hash(prompt);
        store.save_for_slot_with_role(
            slot,
            bucket,
            hash,
            prompt.len(),
            mode,
            ssm_blob,
            conv_f32,
            n_rows,
            cols,
            extra,
            role,
        );
        Ok(())
    }

    /// Restores a slot-bound prompt-end non-KV checkpoint at `T0 <= slot_pos` while preserving
    /// the append-only QSA KV `[0, T0)` in-place (`0-ULP` exact under `ExactFp32`, Issue #668).
    pub fn restore_slot_prompt_end_checkpoint(
        &mut self,
        slot: usize,
        ckpt: &crate::sticky_slot::GdnPromptEndCheckpoint,
    ) -> Result<usize, String> {
        if slot >= self.num_slots() {
            return Err(format!("slot {slot} out of range"));
        }
        self.ctx.bind_current()?;
        self.sync_pending_gdn_commit()?;
        self.ctx.sync_compute()?;
        if self.ssm_parity != 0 {
            self.ensure_canonical_ssm_parity()?;
        }
        if slot != 0 {
            if let Some(df2) = &mut self.dflash2 {
                let _ = df2.select_seq(slot);
            }
            self.swap_slot_state(slot);
        }
        // Issue #808: CoW-privatize any shared RO VMM prefix granules at or beyond `ckpt.prompt_end_pos`
        // BEFORE zeroing `idx_block_k` tail or resuming writes from `target_pos`.
        let priv_res = self.privatize_active_slot_kv_from(ckpt.prompt_end_pos);
        let res = priv_res.and_then(|_| {
            self.restore_active_non_kv_state(
                &ckpt.ssm_blob,
                &ckpt.conv_f32,
                ckpt.mode,
                &ckpt.extra_non_kv,
                false,
            )
        });
        if slot != 0 {
            self.swap_slot_state(slot);
            if let Some(df2) = &mut self.dflash2 {
                let _ = df2.select_seq(0);
            }
        }
        res
    }

    #[inline]
    fn kv_slice_byte_bounds(
        &self,
        start_pos: usize,
        end_pos: usize,
    ) -> (usize, usize, usize, usize, usize, usize) {
        let kv_row = match self.kv_mode {
            2 => 2 * 128,
            1 => 2 * 256,
            _ => 2 * 256 * 2,
        };
        let sc_row = match self.kv_mode {
            2 => 2 * 8 * 2,
            1 => 4,
            _ => 0,
        };
        (
            start_pos.saturating_mul(kv_row),
            end_pos.saturating_mul(kv_row),
            start_pos.saturating_mul(sc_row),
            end_pos.saturating_mul(sc_row),
            (start_pos >> 2).saturating_mul(256),
            ((end_pos >> 2).saturating_add(2)).saturating_mul(256),
        )
    }

    /// Issue #808: Ensures VMM CoW QSA KV granules covering `[start_pos, end_pos)` on the
    /// currently swapped-in active slot are mapped RW (O(1) fast path when already backed RW).
    pub(crate) fn ensure_active_slot_kv_rw(
        &mut self,
        start_pos: usize,
        end_pos: usize,
    ) -> Result<(), String> {
        let (ks0, ks1, ss0, ss1, bs0, bs1) = self.kv_slice_byte_bounds(start_pos, end_pos);
        for layer in &mut self.layers {
            if let AttnLayerGpu::Qsa {
                k_cache,
                v_cache,
                k_scales,
                v_scales,
                idx_block_k,
                ..
            } = &mut layer.attn
            {
                k_cache.vmm_ensure_rw_range(ks0, ks1)?;
                v_cache.vmm_ensure_rw_range(ks0, ks1)?;
                if ss1 > ss0 {
                    if let Some(ks) = k_scales {
                        ks.vmm_ensure_rw_range(ss0, ss1)?;
                    }
                    if let Some(vs) = v_scales {
                        vs.vmm_ensure_rw_range(ss0, ss1)?;
                    }
                }
                idx_block_k.vmm_ensure_rw_range(bs0, bs1)?;
            }
        }
        Ok(())
    }

    /// Issue #808: Ensures VMM CoW QSA KV granules covering `[start_pos, end_pos)` on `slot`
    /// (`0..num_slots()`) are mapped RW without swapping slot state.
    pub(super) fn ensure_slot_kv_rw(
        &mut self,
        slot: usize,
        start_pos: usize,
        end_pos: usize,
    ) -> Result<(), String> {
        if slot == 0 {
            return self.ensure_active_slot_kv_rw(start_pos, end_pos);
        }
        let (ks0, ks1, ss0, ss1, bs0, bs1) = self.kv_slice_byte_bounds(start_pos, end_pos);
        let es = &mut self.extra_slots[slot - 1];
        for qi in 0..es.qsa_k.len() {
            es.qsa_k[qi].vmm_ensure_rw_range(ks0, ks1)?;
            es.qsa_v[qi].vmm_ensure_rw_range(ks0, ks1)?;
            if ss1 > ss0 {
                if let Some(ks) = &mut es.qsa_ks[qi] {
                    ks.vmm_ensure_rw_range(ss0, ss1)?;
                }
                if let Some(vs) = &mut es.qsa_vs[qi] {
                    vs.vmm_ensure_rw_range(ss0, ss1)?;
                }
            }
            es.qsa_idx_blk[qi].vmm_ensure_rw_range(bs0, bs1)?;
        }
        Ok(())
    }

    /// Issue #808: CoW-privatizes any shared RO VMM QSA KV granules at or after `pos` on the
    /// currently swapped-in active slot (preserving `[0, pos)` bit-identically).
    pub(super) fn privatize_active_slot_kv_from(&mut self, pos: usize) -> Result<usize, String> {
        let (ks0, _, ss0, _, bs0, _) = self.kv_slice_byte_bounds(pos, pos);
        let mut total = 0usize;
        for layer in &mut self.layers {
            if let AttnLayerGpu::Qsa {
                k_cache,
                v_cache,
                k_scales,
                v_scales,
                idx_block_k,
                ..
            } = &mut layer.attn
            {
                total += k_cache.vmm_privatize_from(ks0)?;
                total += v_cache.vmm_privatize_from(ks0)?;
                if let Some(ks) = k_scales {
                    total += ks.vmm_privatize_from(ss0)?;
                }
                if let Some(vs) = v_scales {
                    total += vs.vmm_privatize_from(ss0)?;
                }
                total += idx_block_k.vmm_privatize_from(bs0)?;
            }
        }
        Ok(total)
    }

    /// Issue #808: Releases shared RO VMM QSA KV granules on `pos = 0` reset (zero CoW copies),
    /// and when `release_private` is true (idle extra slots) also returns private RW granules.
    pub(super) fn reset_vmm_kv_on_active_slot(
        &mut self,
        release_private: bool,
    ) -> Result<usize, String> {
        let mut total = 0usize;
        for layer in &mut self.layers {
            if let AttnLayerGpu::Qsa {
                k_cache,
                v_cache,
                k_scales,
                v_scales,
                idx_block_k,
                ..
            } = &mut layer.attn
            {
                let drop_buf = |b: &mut DeviceBuf| -> Result<usize, String> {
                    if release_private {
                        b.vmm_release_all()
                    } else {
                        b.vmm_drop_shared()
                    }
                };
                total += drop_buf(k_cache)?;
                total += drop_buf(v_cache)?;
                if let Some(ks) = k_scales {
                    total += drop_buf(ks)?;
                }
                if let Some(vs) = v_scales {
                    total += drop_buf(vs)?;
                }
                total += drop_buf(idx_block_k)?;
            }
        }
        Ok(total)
    }

    /// Issue #808: Returns deduplicated physical VMM KV VRAM usage across all slots:
    /// `(unique_physical_bytes, logical_mapped_bytes, saved_bytes)`.
    pub fn vmm_cow_kv_stats(&self) -> (usize, usize, usize) {
        let mut handles: Vec<(u64, usize)> = Vec::new();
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
                k_cache.vmm_collect_handles(&mut handles);
                v_cache.vmm_collect_handles(&mut handles);
                if let Some(ks) = k_scales {
                    ks.vmm_collect_handles(&mut handles);
                }
                if let Some(vs) = v_scales {
                    vs.vmm_collect_handles(&mut handles);
                }
                idx_block_k.vmm_collect_handles(&mut handles);
            }
        }
        for es in &self.extra_slots {
            for qi in 0..es.qsa_k.len() {
                es.qsa_k[qi].vmm_collect_handles(&mut handles);
                es.qsa_v[qi].vmm_collect_handles(&mut handles);
                if let Some(ks) = &es.qsa_ks[qi] {
                    ks.vmm_collect_handles(&mut handles);
                }
                if let Some(vs) = &es.qsa_vs[qi] {
                    vs.vmm_collect_handles(&mut handles);
                }
                es.qsa_idx_blk[qi].vmm_collect_handles(&mut handles);
            }
        }
        let mut uniq = std::collections::HashMap::<u64, usize>::new();
        let mut logical = 0usize;
        for (h, sz) in handles {
            logical = logical.saturating_add(sz);
            uniq.entry(h).or_insert(sz);
        }
        let unique: usize = uniq.values().copied().sum();
        (unique, logical, logical.saturating_sub(unique))
    }

    /// Issue #829: Clones immutable QSA KV `[0..ckpt.prompt_end_pos)` (plus completed 4-token
    /// index blocks `[0..ckpt.prompt_end_pos >> 2)`) directly on-GPU via `cuMemcpyDtoDAsync_v2`
    /// from live `src_slot` (Active or PendingPrefill) into `dst_slot`, then restores the
    /// non-KV `GdnPromptEndCheckpoint` (`0-ULP` exact under `ExactFp32`).
    ///
    /// Safety invariant (proved in Lean 4 `active_slot_immutable_prefix_disjoint_829`):
    /// `src_slot != dst_slot`, `0 < ckpt.prompt_end_pos <= self.slot_pos(src_slot)`, and
    /// `src_slot` only ever appends at `pos >= ckpt.prompt_end_pos`.
    pub fn clone_slot_prefix_from_checkpoint(
        &mut self,
        src_slot: usize,
        dst_slot: usize,
        ckpt: &crate::sticky_slot::GdnPromptEndCheckpoint,
    ) -> Result<usize, String> {
        if src_slot >= self.num_slots() || dst_slot >= self.num_slots() {
            return Err(format!(
                "clone_slot_prefix_from_checkpoint: slot out of range (src={src_slot}, dst={dst_slot}, n={})",
                self.num_slots()
            ));
        }
        if src_slot == dst_slot {
            return Err("clone_slot_prefix_from_checkpoint: src_slot == dst_slot".into());
        }
        let target_pos = ckpt.prompt_end_pos;
        let src_pos = self.slot_pos(src_slot);
        if target_pos == 0 || target_pos > src_pos || target_pos > self.max_ctx {
            return Err(format!(
                "clone_slot_prefix_from_checkpoint: invalid target_pos={target_pos} (src_pos={src_pos}, max_ctx={})",
                self.max_ctx
            ));
        }

        self.ctx.bind_current()?;
        self.sync_pending_gdn_commit()?;
        self.ctx.sync_compute()?;
        if self.ssm_parity != 0 {
            self.ensure_canonical_ssm_parity()?;
        }

        // Clean `dst_slot` first so stale `idx_block_k` tail blocks / MTP KV / scratch are zeroed.
        self.reset_slot(dst_slot)?;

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
        let kv_slice_bytes = target_pos
            .checked_mul(row_bytes)
            .ok_or_else(|| "clone_slot_prefix kv_slice_bytes overflow".to_string())?;
        let sc_slice_bytes = target_pos
            .checked_mul(sc_row_bytes)
            .ok_or_else(|| "clone_slot_prefix sc_slice_bytes overflow".to_string())?;
        let blk_slice_bytes = (target_pos >> 2)
            .checked_mul(256)
            .ok_or_else(|| "clone_slot_prefix blk_slice_bytes overflow".to_string())?;

        // Issue #808 + #829: Share completely immutable leading VMM granules (`0..floor(bytes/G)`)
        // via zero-copy `PROT_READ` multi-mapping; fall back to `cuMemcpyDtoDAsync_v2` for sub-granule
        // buffers or when `LEANSONIC_VMM_COW_KV=0`.
        let mut d2d_fallbacks: Vec<(CUdeviceptr, CUdeviceptr, usize)> = Vec::new();
        let mut share_or_queue =
            |dst: &mut DeviceBuf, src: &mut DeviceBuf, bytes: usize| -> Result<(), String> {
                if bytes == 0 {
                    return Ok(());
                }
                if dst.vmm_share_prefix_from(src, bytes)?.is_none() {
                    d2d_fallbacks.push((dst.ptr, src.ptr, bytes));
                }
                Ok(())
            };

        let mut qi = 0usize;
        for layer in &mut self.layers {
            if let AttnLayerGpu::Qsa {
                k_cache,
                v_cache,
                k_scales,
                v_scales,
                idx_block_k,
                ..
            } = &mut layer.attn
            {
                if src_slot == 0 {
                    let d = &mut self.extra_slots[dst_slot - 1];
                    share_or_queue(&mut d.qsa_k[qi], k_cache, kv_slice_bytes)?;
                    share_or_queue(&mut d.qsa_v[qi], v_cache, kv_slice_bytes)?;
                    if sc_slice_bytes > 0 {
                        if let (Some(db), Some(sb)) = (&mut d.qsa_ks[qi], k_scales) {
                            share_or_queue(db, sb, sc_slice_bytes)?;
                        }
                        if let (Some(db), Some(sb)) = (&mut d.qsa_vs[qi], v_scales) {
                            share_or_queue(db, sb, sc_slice_bytes)?;
                        }
                    }
                    share_or_queue(&mut d.qsa_idx_blk[qi], idx_block_k, blk_slice_bytes)?;
                } else if dst_slot == 0 {
                    let s = &mut self.extra_slots[src_slot - 1];
                    share_or_queue(k_cache, &mut s.qsa_k[qi], kv_slice_bytes)?;
                    share_or_queue(v_cache, &mut s.qsa_v[qi], kv_slice_bytes)?;
                    if sc_slice_bytes > 0 {
                        if let (Some(db), Some(sb)) = (k_scales, &mut s.qsa_ks[qi]) {
                            share_or_queue(db, sb, sc_slice_bytes)?;
                        }
                        if let (Some(db), Some(sb)) = (v_scales, &mut s.qsa_vs[qi]) {
                            share_or_queue(db, sb, sc_slice_bytes)?;
                        }
                    }
                    share_or_queue(idx_block_k, &mut s.qsa_idx_blk[qi], blk_slice_bytes)?;
                } else {
                    let (si, di) = (src_slot - 1, dst_slot - 1);
                    let (s_slot, d_slot) = if si < di {
                        let (left, right) = self.extra_slots.split_at_mut(di);
                        (&mut left[si], &mut right[0])
                    } else {
                        let (left, right) = self.extra_slots.split_at_mut(si);
                        (&mut right[0], &mut left[di])
                    };
                    share_or_queue(&mut d_slot.qsa_k[qi], &mut s_slot.qsa_k[qi], kv_slice_bytes)?;
                    share_or_queue(&mut d_slot.qsa_v[qi], &mut s_slot.qsa_v[qi], kv_slice_bytes)?;
                    if sc_slice_bytes > 0 {
                        if let (Some(db), Some(sb)) =
                            (&mut d_slot.qsa_ks[qi], &mut s_slot.qsa_ks[qi])
                        {
                            share_or_queue(db, sb, sc_slice_bytes)?;
                        }
                        if let (Some(db), Some(sb)) =
                            (&mut d_slot.qsa_vs[qi], &mut s_slot.qsa_vs[qi])
                        {
                            share_or_queue(db, sb, sc_slice_bytes)?;
                        }
                    }
                    share_or_queue(
                        &mut d_slot.qsa_idx_blk[qi],
                        &mut s_slot.qsa_idx_blk[qi],
                        blk_slice_bytes,
                    )?;
                }
                qi += 1;
            }
        }

        for (dst_ptr, src_ptr, len) in d2d_fallbacks {
            if len == 0 {
                continue;
            }
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                        dst_ptr,
                        src_ptr,
                        len,
                        self.ctx.compute_stream,
                    ),
                    "cuMemcpyDtoDAsync(q4_clone_slot_prefix)",
                )?;
            }
        }
        self.ctx.sync_compute()?;

        if dst_slot != 0 {
            if let Some(df2) = &mut self.dflash2 {
                let _ = df2.select_seq(dst_slot);
            }
            self.swap_slot_state(dst_slot);
        }
        let res = self.restore_active_non_kv_state(
            &ckpt.ssm_blob,
            &ckpt.conv_f32,
            ckpt.mode,
            &ckpt.extra_non_kv,
            true,
        );
        // MTP KV is not cloned across slots; reset `committed_pos = 0` so MTP re-seeds cleanly.
        if let Some(mtp) = &mut self.mtp {
            mtp.committed_pos = 0;
            mtp.pending_toks.clear();
        }
        if dst_slot != 0 {
            self.swap_slot_state(dst_slot);
            if let Some(df2) = &mut self.dflash2 {
                let _ = df2.select_seq(0);
            }
        }
        res
    }

    /// Returns a sound zero-GPU-read lower bound on the serialized byte size of `park_slot_snapshot`
    /// for `slot` (`#688`), counting only mandatory QSA K/V + block-index slices.
    pub fn park_slot_snapshot_lower_bound_bytes(&self, slot: usize) -> Option<usize> {
        let pos = self.slot_pos(slot);
        let qsa_layers = self
            .layers
            .iter()
            .filter(|l| matches!(l.attn, AttnLayerGpu::Qsa { .. }))
            .count();
        crate::sticky_slot::qwen4_park_kv_lower_bound_bytes(pos, qsa_layers, self.kv_mode as u32)
    }

    /// Parks an evicted slot's full `[0..pos)` QSA KV + non-KV state into a Host-RAM
    /// `ParkedPromptSnapshot` for `PromptParkPool` (Issue #668 Track 1).
    pub fn park_slot_snapshot(
        &mut self,
        slot: usize,
        mode: crate::sticky_slot::GdnRestQuantMode,
    ) -> Result<crate::sticky_slot::ParkedPromptSnapshot, String> {
        self.park_slot_snapshot_with_buf(slot, mode, None)
    }

    /// Prepares a cleared pageable host `kv_bytes` buffer for exact-sized D2H capture (`#812`).
    /// Reuses `spare` directly when `exact_bytes <= cap <= exact_bytes + max(exact_bytes/8, 16 MiB)`
    /// (`0` faults) or via `try_reserve_exact(exact_bytes)` on slight growth (`cap < exact_bytes`
    /// with `exact_bytes - cap <= max(cap/4, 16 MiB)`, keeping mapped pages via `mremap` on Linux).
    /// Drops `spare` and falls back to fresh `Vec::new() + try_reserve_exact` on size mismatch.
    pub(crate) fn prepare_reusable_kv_buf(
        spare: Option<Vec<u8>>,
        exact_bytes: usize,
    ) -> Result<(Vec<u8>, bool), String> {
        const MIN_SLACK_BYTES: usize = 16 * 1024 * 1024;
        if let Some(mut buf) = spare {
            buf.clear();
            let cap = buf.capacity();
            if cap >= exact_bytes {
                let max_cap = exact_bytes.saturating_add((exact_bytes / 8).max(MIN_SLACK_BYTES));
                if cap <= max_cap {
                    return Ok((buf, true));
                }
            } else if cap > 0 {
                let max_grow = (cap / 4).max(MIN_SLACK_BYTES);
                if exact_bytes - cap <= max_grow {
                    buf.try_reserve_exact(exact_bytes).map_err(|e| {
                        format!("Q4KVPK01 host buffer grow failed ({exact_bytes} B): {e}")
                    })?;
                    return Ok((buf, true));
                }
            }
            drop(buf);
        }
        let mut kv_bytes = Vec::new();
        kv_bytes
            .try_reserve_exact(exact_bytes)
            .map_err(|e| format!("Q4KVPK01 host allocation failed ({exact_bytes} B): {e}"))?;
        Ok((kv_bytes, false))
    }

    /// Parks an evicted slot's full `[0..pos)` QSA KV + non-KV state into a Host-RAM
    /// `ParkedPromptSnapshot`, optionally reusing a cleared pageable `kv_bytes` buffer from
    /// `PromptParkPool` (`#812`) and directly D2H-streaming ExactFp32 GDN SSM states into
    /// `Q4RECP01` (`#843`).
    pub fn park_slot_snapshot_with_buf(
        &mut self,
        slot: usize,
        mode: crate::sticky_slot::GdnRestQuantMode,
        spare_kv_buf: Option<Vec<u8>>,
    ) -> Result<crate::sticky_slot::ParkedPromptSnapshot, String> {
        self.park_slot_snapshot_with_buf_strategy(
            slot,
            mode,
            spare_kv_buf,
            super::gdn_qsa::Q4Recp01Fp32Strategy::DirectUninit,
        )
        .map(|(snap, _)| snap)
    }

    /// Strategy-parameterized entry point for `park_slot_snapshot_with_buf` returning separated
    /// `Q4RECP01` capture timings (`#843` ABBA benchmarking and parity audits).
    pub fn park_slot_snapshot_with_buf_strategy(
        &mut self,
        slot: usize,
        mode: crate::sticky_slot::GdnRestQuantMode,
        spare_kv_buf: Option<Vec<u8>>,
        strategy: super::gdn_qsa::Q4Recp01Fp32Strategy,
    ) -> Result<
        (
            crate::sticky_slot::ParkedPromptSnapshot,
            super::gdn_qsa::Q4Recp01CaptureBreakdown,
        ),
        String,
    > {
        if slot >= self.num_slots() {
            return Err(format!("slot {slot} out of range"));
        }
        self.ctx.bind_current()?;
        self.sync_pending_gdn_commit()?;
        self.ctx.sync_compute()?;
        if self.ssm_parity != 0 {
            self.ensure_canonical_ssm_parity()?;
        }
        if slot != 0 {
            if let Some(df2) = &mut self.dflash2 {
                let _ = df2.select_seq(slot);
            }
            self.swap_slot_state(slot);
        }
        let res = (|| -> Result<
            (
                crate::sticky_slot::ParkedPromptSnapshot,
                super::gdn_qsa::Q4Recp01CaptureBreakdown,
            ),
            String,
        > {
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
            // Issue #736 / #812: Exact 24 B header + checked payload reservation, reusing a
            // cleared previously-restored `kv_bytes` buffer when size-compatible to eliminate
            // 64K first-touch minor page faults while keeping identical wire bytes.
            let kv_exact_bytes = crate::sticky_slot::qwen4_park_kv_exact_bytes(
                pos,
                qsa_layers,
                scale_slices,
                self.kv_mode as u32,
            )
            .ok_or_else(|| "Q4KVPK01 snapshot byte size overflow".to_string())?;
            let (mut kv_bytes, _reused) =
                Self::prepare_reusable_kv_buf(spare_kv_buf, kv_exact_bytes)?;
            kv_bytes.extend_from_slice(b"Q4KVPK01");
            kv_bytes.extend_from_slice(&(pos as u64).to_le_bytes());
            kv_bytes.extend_from_slice(&(self.kv_mode as u32).to_le_bytes());
            kv_bytes.extend_from_slice(&(qsa_layers as u32).to_le_bytes());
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
                    let append_d2h =
                        |dst: &mut Vec<u8>, ptr: CUdeviceptr, len: usize| -> Result<(), String> {
                            append_uninit_exact_with(dst, len, |out_ptr, n| unsafe {
                                // CUDA Driver API guarantee: `cuMemcpyDtoH_v2` to pageable host
                                // memory is synchronous and writes all `n` bytes before returning
                                // `CUDA_SUCCESS`.
                                check_cu(
                                    (self.ctx.api.cuMemcpyDtoH_v2)(out_ptr.cast(), ptr, n),
                                    "cuMemcpyDtoH(q4_park_kv)",
                                )
                            })
                        };
                    append_d2h(&mut kv_bytes, k_cache.ptr, kv_slice_bytes)?;
                    append_d2h(&mut kv_bytes, v_cache.ptr, kv_slice_bytes)?;
                    if sc_slice_bytes > 0 {
                        if let Some(ks) = k_scales {
                            append_d2h(&mut kv_bytes, ks.ptr, sc_slice_bytes)?;
                        }
                        if let Some(vs) = v_scales {
                            append_d2h(&mut kv_bytes, vs.ptr, sc_slice_bytes)?;
                        }
                    }
                    append_d2h(&mut kv_bytes, idx_block_k.ptr, blk_slice_bytes)?;
                }
            }
            debug_assert_eq!(kv_bytes.len(), kv_exact_bytes);
            let (rec, bd) = self.capture_q4recp01_active_slot(mode, strategy)?;
            Ok((
                crate::sticky_slot::ParkedPromptSnapshot {
                    kv_bytes,
                    recurrent_bytes: rec,
                },
                bd,
            ))
        })();
        if slot != 0 {
            self.swap_slot_state(slot);
            if let Some(df2) = &mut self.dflash2 {
                let _ = df2.select_seq(0);
            }
        }
        res
    }

    /// Restores a Host-RAM `ParkedPromptSnapshot` into `slot` (`0..num_slots()`, Issue #668 Track 1).
    pub fn restore_slot_snapshot(
        &mut self,
        slot: usize,
        snap: &crate::sticky_slot::ParkedPromptSnapshot,
        mode: crate::sticky_slot::GdnRestQuantMode,
    ) -> Result<usize, String> {
        if slot >= self.num_slots() {
            return Err(format!("slot {slot} out of range"));
        }
        self.reset_slot(slot)?;
        self.ctx.bind_current()?;
        if slot != 0 {
            if let Some(df2) = &mut self.dflash2 {
                let _ = df2.select_seq(slot);
            }
            self.swap_slot_state(slot);
        }
        let res = (|| -> Result<usize, String> {
            let kv = &snap.kv_bytes;
            if kv.len() < 24 || &kv[..8] != b"Q4KVPK01" {
                return Err("invalid Q4KVPK01 header".into());
            }
            let pos = u64::from_le_bytes(kv[8..16].try_into().unwrap()) as usize;
            let kv_mode = u32::from_le_bytes(kv[16..20].try_into().unwrap()) as i32;
            let qsa_layers = u32::from_le_bytes(kv[20..24].try_into().unwrap()) as usize;
            if kv_mode != self.kv_mode || pos > self.max_ctx {
                return Err(format!(
                    "Q4KVPK01 mismatch: kv_mode={kv_mode} (cur={}), pos={pos} (max={})",
                    self.kv_mode, self.max_ctx
                ));
            }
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
            let kv_slice_bytes = pos * row_bytes;
            let sc_slice_bytes = pos * sc_row_bytes;
            let blk_slice_bytes = (pos >> 2) * 256;
            self.ensure_active_slot_kv_rw(0, pos)?;
            let mut cur = 24usize;
            let mut seen_qsa = 0usize;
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
                    let copy_h2d =
                        |ptr: CUdeviceptr, len: usize, c: &mut usize| -> Result<(), String> {
                            if len == 0 {
                                return Ok(());
                            }
                            if *c + len > kv.len() {
                                return Err("Q4KVPK01 truncated".into());
                            }
                            unsafe {
                                check_cu(
                                    (self.ctx.api.cuMemcpyHtoD_v2)(
                                        ptr,
                                        kv[*c..*c + len].as_ptr().cast(),
                                        len,
                                    ),
                                    "cuMemcpyHtoD(q4_restore_kv)",
                                )?;
                            }
                            *c += len;
                            Ok(())
                        };
                    copy_h2d(k_cache.ptr, kv_slice_bytes, &mut cur)?;
                    copy_h2d(v_cache.ptr, kv_slice_bytes, &mut cur)?;
                    if sc_slice_bytes > 0 {
                        if let Some(ks) = k_scales {
                            copy_h2d(ks.ptr, sc_slice_bytes, &mut cur)?;
                        }
                        if let Some(vs) = v_scales {
                            copy_h2d(vs.ptr, sc_slice_bytes, &mut cur)?;
                        }
                    }
                    copy_h2d(idx_block_k.ptr, blk_slice_bytes, &mut cur)?;
                    seen_qsa += 1;
                }
            }
            if seen_qsa != qsa_layers {
                return Err("Q4KVPK01 layer count mismatch".into());
            }

            let rec = &snap.recurrent_bytes;
            if rec.len() < 16 || &rec[..8] != b"Q4RECP01" {
                return Err("invalid Q4RECP01 header".into());
            }
            let mut rc = 8usize;
            let ssm_len = u64::from_le_bytes(rec[rc..rc + 8].try_into().unwrap()) as usize;
            rc += 8;
            if rc + ssm_len + 8 > rec.len() {
                return Err("Q4RECP01 ssm truncated".into());
            }
            let ssm_blob = &rec[rc..rc + ssm_len];
            rc += ssm_len;
            let conv_bytes = u64::from_le_bytes(rec[rc..rc + 8].try_into().unwrap()) as usize;
            rc += 8;
            if rc + conv_bytes + 8 > rec.len() || !conv_bytes.is_multiple_of(4) {
                return Err("Q4RECP01 conv truncated".into());
            }
            let conv_f32: Vec<f32> = rec[rc..rc + conv_bytes]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            rc += conv_bytes;
            let extra_len = u64::from_le_bytes(rec[rc..rc + 8].try_into().unwrap()) as usize;
            rc += 8;
            if rc + extra_len > rec.len() {
                return Err("Q4RECP01 extra truncated".into());
            }
            let extra = &rec[rc..rc + extra_len];
            rc += extra_len;
            let restored =
                self.restore_active_non_kv_state(ssm_blob, &conv_f32, mode, extra, true)?;
            // Issue #694: Restore optional trailing `Q4DF2R01` DFlash 2 KV ring if present
            // (fail-closed: missing or mismatched ring leaves `lo = restored` safe).
            if let Some(df2) = &mut self.dflash2 {
                if rc + 8 <= rec.len() {
                    let ring_len = u64::from_le_bytes(rec[rc..rc + 8].try_into().unwrap()) as usize;
                    rc += 8;
                    if rc + ring_len <= rec.len() {
                        let _ = df2.restore_cur_seq_ring(restored, &rec[rc..rc + ring_len])?;
                    }
                }
            }
            Ok(restored)
        })();
        if slot != 0 {
            self.swap_slot_state(slot);
            if let Some(df2) = &mut self.dflash2 {
                let _ = df2.select_seq(0);
            }
        }
        res
    }

    /// Audits DFlash 2 ring `(ctx_end, lo)` alignment against `self.slot_pos(slot)` (`#694`).
    /// On any mismatch (e.g. cancelled chunked prefill reuse or solo prefix switch), fails closed
    /// by clamping `lo = target_pos` so stale ring slots are never referenced.
    pub fn audit_dflash2_slot_alignment(&mut self, slot: usize) -> bool {
        let target_pos = self.slot_pos(slot);
        let Some(df2) = &mut self.dflash2 else {
            return true;
        };
        if slot != 0 && df2.select_seq(slot).is_err() {
            return false;
        }
        let ok = df2.audit_cur_seq_alignment(target_pos);
        if slot != 0 {
            let _ = df2.select_seq(0);
        }
        ok
    }

    /// Returns `(ctx_end, lo)` of `slot`'s DFlash 2 KV ring if DFlash 2 is loaded (`#694`).
    pub fn dflash2_slot_ring_state(&mut self, slot: usize) -> Option<(usize, usize)> {
        let df2 = self.dflash2.as_mut()?;
        if slot != 0 && df2.select_seq(slot).is_err() {
            return None;
        }
        let st = df2.cur_seq_state();
        if slot != 0 {
            let _ = df2.select_seq(0);
        }
        Some(st)
    }
}

/// Appends `len` bytes into `dst`'s pre-reserved spare capacity by invoking `write_fn` directly on
/// the uninitialized tail pointer, advancing `dst.len()` via `set_len` **only** after `write_fn`
/// returns `Ok(())` (Issue `#746`).
///
/// Safety / fail-closed invariants:
/// - `len == 0`: skips without mutating `dst` or calling `write_fn`.
/// - Checked `dst.len().checked_add(len)` guards against `usize` overflow.
/// - Requires `dst.spare_capacity_mut().len() >= len` (no hidden reallocation).
/// - Never creates `&mut [u8]` over uninitialized bytes; passes raw `*mut u8` from `MaybeUninit<u8>`.
/// - On error (including partial writes before `write_fn` returns `Err`), `dst.len()` and existing
///   bytes `dst[..st]` remain unchanged and no uninitialized/partial tail is exposed.
pub(crate) fn append_uninit_exact_with<F>(
    dst: &mut Vec<u8>,
    len: usize,
    write_fn: F,
) -> Result<(), String>
where
    F: FnOnce(*mut u8, usize) -> Result<(), String>,
{
    if len == 0 {
        return Ok(());
    }
    let st = dst.len();
    let new_len = st
        .checked_add(len)
        .ok_or_else(|| format!("Q4KVPK01 append length overflow ({st} + {len})"))?;
    let spare = dst.spare_capacity_mut();
    if spare.len() < len {
        return Err(format!(
            "Q4KVPK01 insufficient reserved capacity: need {len} B, spare {} B (len={st}, cap={})",
            spare.len(),
            dst.capacity()
        ));
    }
    let out_ptr = spare.as_mut_ptr().cast::<u8>();
    write_fn(out_ptr, len)?;
    // SAFETY: `spare.len() >= len`, `new_len == st + len <= dst.capacity()`, and `write_fn`
    // returned `Ok(())` after synchronously initializing all `len` bytes starting at `out_ptr`.
    unsafe {
        dst.set_len(new_len);
    }
    Ok(())
}

#[cfg(test)]
mod park_d2h_uninit_tests_746 {
    use super::append_uninit_exact_with;

    #[test]
    fn append_uninit_exact_edge_cases_and_fail_closed_746() {
        // 1. Zero-length append is a no-op and never invokes `write_fn`.
        let mut buf = Vec::with_capacity(8);
        buf.extend_from_slice(b"HEAD");
        let cap0 = buf.capacity();
        let mut called = false;
        append_uninit_exact_with(&mut buf, 0, |_, _| {
            called = true;
            Ok(())
        })
        .expect("zero-length append must succeed");
        assert!(!called);
        assert_eq!(buf.as_slice(), b"HEAD");
        assert_eq!(buf.capacity(), cap0);

        // 2. Checked addition overflow fails closed without mutating `buf`.
        let err_ovf = append_uninit_exact_with(&mut buf, usize::MAX, |_, _| Ok(()))
            .expect_err("overflow must fail");
        assert!(err_ovf.contains("overflow"), "unexpected err: {err_ovf}");
        assert_eq!(buf.as_slice(), b"HEAD");
        assert_eq!(buf.capacity(), cap0);

        // 3. Insufficient spare capacity fails closed without reallocating or invoking `write_fn`.
        let mut called_cap = false;
        let err_cap = append_uninit_exact_with(&mut buf, 5, |_, _| {
            called_cap = true;
            Ok(())
        })
        .expect_err("insufficient spare capacity must fail");
        assert!(!called_cap);
        assert!(
            err_cap.contains("insufficient reserved capacity"),
            "unexpected err: {err_cap}"
        );
        assert_eq!(buf.as_slice(), b"HEAD");
        assert_eq!(buf.capacity(), cap0);

        // 4. Simulated partial write + D2H error preserves old len & existing bytes (never exposes partial tail).
        let err_d2h = append_uninit_exact_with(&mut buf, 4, |ptr, n| {
            assert_eq!(n, 4);
            // Simulate partial write of first 2 bytes before CUDA returns an error.
            unsafe {
                ptr.write(0xAA);
                ptr.add(1).write(0xBB);
            }
            Err("simulated cuMemcpyDtoH error".to_string())
        })
        .expect_err("simulated D2H error must propagate");
        assert!(err_d2h.contains("simulated cuMemcpyDtoH error"));
        assert_eq!(buf.len(), 4);
        assert_eq!(buf.as_slice(), b"HEAD");
        assert_eq!(buf.capacity(), cap0);

        // 5. Full write succeeds, exposes exact bytes, and performs zero reallocations.
        append_uninit_exact_with(&mut buf, 4, |ptr, n| {
            assert_eq!(n, 4);
            unsafe {
                std::ptr::copy_nonoverlapping(b"TAIL".as_ptr(), ptr, n);
            }
            Ok(())
        })
        .expect("exact-fit append must succeed");
        assert_eq!(buf.as_slice(), b"HEADTAIL");
        assert_eq!(buf.capacity(), cap0);
    }

    #[test]
    fn prepare_reusable_kv_buf_exact_grow_shrink_and_mismatch_812() {
        use super::Qwen4GpuEngine;
        // 1. Exact fit reuses same allocation (0 realloc, cleared len == 0).
        let mut b0 = Vec::with_capacity(64 * 1024);
        b0.extend_from_slice(&[0x55; 1024]);
        let ptr0 = b0.as_ptr();
        let (out0, reused0) =
            Qwen4GpuEngine::prepare_reusable_kv_buf(Some(b0), 64 * 1024).expect("exact reuse");
        assert!(reused0);
        assert_eq!(out0.len(), 0);
        assert_eq!(out0.as_ptr(), ptr0);

        // 2. Slight growth within cap/4 (or 16 MiB) reuses & reserves exact target capacity.
        let b1 = Vec::with_capacity(64 * 1024);
        let (out1, reused1) = Qwen4GpuEngine::prepare_reusable_kv_buf(Some(b1), 64 * 1024 + 4096)
            .expect("slight grow reuse");
        assert!(reused1);
        assert_eq!(out1.len(), 0);
        assert!(out1.capacity() >= 64 * 1024 + 4096);

        // 3. Large mismatch (e.g. 64 MiB spare for 1 KiB snapshot) rejects reuse & allocates fresh.
        let b2 = Vec::with_capacity(64 * 1024 * 1024);
        let (out2, reused2) =
            Qwen4GpuEngine::prepare_reusable_kv_buf(Some(b2), 1024).expect("mismatch fresh");
        assert!(!reused2);
        assert_eq!(out2.len(), 0);
        assert_eq!(out2.capacity(), 1024);

        // 4. First capture (`None`) allocates fresh exact capacity.
        let (out3, reused3) =
            Qwen4GpuEngine::prepare_reusable_kv_buf(None, 2048).expect("none fresh");
        assert!(!reused3);
        assert_eq!(out3.capacity(), 2048);
    }
}
