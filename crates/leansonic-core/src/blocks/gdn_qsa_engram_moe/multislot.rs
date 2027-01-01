//! Issue `#1713`: Lean-verified `C = 2..16` `0-ULP` multi-slot continuous-batching state &
//! single-sweep 48-layer + deduplicated-MoE decode for `Qwen3.8-Flash-Next`.
//!
//! Shares ONE 48-layer dense-projection + active-expert-deduplicated Routed/Shared MoE + LM-Head
//! sweep across `1 <= M <= 16` concurrent slots (`C <= 16 <= 32 = Q38_MAX_VERIFY_BATCH`), while
//! updating each slot's disjoint `36`-layer GDN `(conv_hist3, state_f32)`, `12`-layer `2`-KV-head
//! QSA KV/indexer cache, and Layer-1 PLE `hist9` via the exact solo kernels (`100% 0-ULP` `C=1 == C=16`).

use super::*;

pub(crate) struct Q38MultiSlotPtrTable1713 {
    pub(crate) active_slots_ring: PinnedHostBuf,
    pub(crate) d_active_slots: DeviceBuf,
    pub(crate) d_slot_pos_ptrs: DeviceBuf,
    pub(crate) d_slot_hc_ptrs: DeviceBuf,
    pub(crate) d_slot_ple_hist9_ptrs: DeviceBuf,
    pub(crate) d_slot_gdn_ch3_ptrs: DeviceBuf,
    pub(crate) d_slot_gdn_state_ptrs: DeviceBuf,
    pub(crate) d_slot_qsa_ptrs: DeviceBuf,
}

pub(crate) struct Qwen38ExtraSlot1713 {
    pub(crate) host_pos: usize,
    pub(crate) kv_cap: usize,
    pub(crate) d_pos: DeviceBuf,
    pub(crate) d_hc: DeviceBuf,
    pub(crate) ple_prev2: i64,
    pub(crate) ple_prev1: i64,
    pub(crate) ple_hist9: Vec<DeviceBuf>,
    pub(crate) gdn_conv_hist3: Vec<DeviceBuf>,
    pub(crate) gdn_state_f32: Vec<DeviceBuf>,
    pub(crate) qsa_k_cache: Vec<DeviceBuf>,
    pub(crate) qsa_v_cache: Vec<DeviceBuf>,
    pub(crate) qsa_k_scales: Vec<Option<DeviceBuf>>,
    pub(crate) qsa_v_scales: Vec<Option<DeviceBuf>>,
    pub(crate) qsa_idx_raw_k: Vec<DeviceBuf>,
    pub(crate) qsa_idx_block_k: Vec<DeviceBuf>,
}

impl Qwen38GpuEngine {
    #[inline]
    pub fn num_slots(&self) -> usize {
        1 + self.extra_slots_1713.len()
    }

    #[inline]
    pub fn slot_max_ctx(&self) -> usize {
        self.slot_max_ctx_1713.unwrap_or(self.max_ctx)
    }

    #[inline]
    pub fn slot_pos(&self, slot: usize) -> usize {
        if slot == self.active_slot_1713 {
            self.host_pos
        } else if slot == 0 {
            self.extra_slots_1713[self.active_slot_1713 - 1].host_pos
        } else {
            self.extra_slots_1713[slot - 1].host_pos
        }
    }

    /// Initializes `n_seqs` (`1..=16`) independent GDN + QSA + PLE sequence slots (`#1713`).
    /// Returns the effective per-slot context limit (`<= self.max_ctx`).
    pub fn init_slots(&mut self, requested_seqs: usize) -> Result<usize, String> {
        let n_seqs =
            crate::generated_low_ir::q38_multislot_clamp_1713_ir(requested_seqs as u64) as usize;
        self.ctx.bind_current()?;
        self.ctx.sync_compute()?;
        if self.active_slot_1713 != 0 {
            let cur = self.active_slot_1713;
            self.swap_slot_state(cur);
        }
        if self.ssm_parity != 0 {
            self.swap_gdn_states_with_alt();
        }
        self.extra_slots_1713.clear();
        self.multislot_ptrs_1713 = None;
        if n_seqs <= 1 {
            self.slot_max_ctx_1713 = Some(self.max_ctx);
            return Ok(self.max_ctx);
        }
        if self.basin_kv.is_some() {
            return Err("Qwen3.8 multi-slot batching (#1713) does not combine with BasinKV".into());
        }
        if self.loop_adapter.is_some() {
            return Err(
                "Qwen3.8 multi-slot batching (#1713) does not combine with external loop adapter"
                    .into(),
            );
        }

        // Pre-allocate `batch_bufs` (`~90 MiB`) BEFORE measuring `free_vram` so per-slot admission
        // and `cuMemAlloc_v2` slab overhead (`~384 MiB` across `15 * 145` buffers) never OOM!
        self.ensure_batch_buffers()?;

        let extra = n_seqs - 1;
        let qsa_bpt = if self.qsa_kv_int8 {
            21_504usize
        } else {
            32_256usize
        };
        let alloc_pad_bytes: usize = 384 * 1024 * 1024;
        let gdn_per_slot = 36usize * (48 * 128 * 128 * 4 + Q38_HC_D * 3 * 4);
        let full_need = extra
            .saturating_mul(gdn_per_slot + self.max_ctx.saturating_mul(qsa_bpt) + 4 * 1024 * 1024)
            .saturating_add(512 * 1024 * 1024 + alloc_pad_bytes);

        let (mut free_vram, _) = self.ctx.mem_info()?;
        if free_vram < full_need {
            // Release transient wide prefill scratch only when VRAM is tight (`Z24` on `72 GB`).
            self.release_prefill_workspace()?;
            (free_vram, _) = self.ctx.mem_info()?;
        }
        while free_vram < full_need && self.demote_one_vram_engram_shard()? {
            (free_vram, _) = self.ctx.mem_info()?;
        }

        loop {
            while (crate::generated_low_ir::q38_multislot_per_slot_ctx_1713_ir(
                self.max_ctx as u64,
                n_seqs as u64,
                free_vram.saturating_sub(alloc_pad_bytes) as u64,
                self.qsa_kv_int8,
            ) as usize)
                < crate::generated_spec::Q38_MIN_SLOT_CTX_1713_SSOT
                && self.demote_one_expert_layer_for_drafter()?
            {
                (free_vram, _) = self.ctx.mem_info()?;
            }

            let per_slot_ctx = crate::generated_low_ir::q38_multislot_per_slot_ctx_1713_ir(
                self.max_ctx as u64,
                n_seqs as u64,
                free_vram.saturating_sub(alloc_pad_bytes) as u64,
                self.qsa_kv_int8,
            ) as usize;
            if per_slot_ctx < crate::generated_spec::Q38_MIN_SLOT_CTX_1713_SSOT {
                return Err(format!(
                    "Qwen3.8 multi-slot admission rejected: n_seqs={n_seqs} fits only {per_slot_ctx} tok/slot (< {}) in {:.2} GiB free VRAM",
                    crate::generated_spec::Q38_MIN_SLOT_CTX_1713_SSOT,
                    free_vram as f64 / (1u64 << 30) as f64
                ));
            }
            // Align per-slot KV capacity to 64 tokens (`>= 512`, `<= max_ctx`) and pre-ensure slot 0!
            let aligned_slot_ctx = ((per_slot_ctx / 64) * 64)
                .max(crate::generated_spec::Q38_MIN_SLOT_CTX_1713_SSOT)
                .min(self.max_ctx);
            self.ensure_kv_capacity(aligned_slot_ctx)?;
            self.ensure_batch_buffers()?;
            let slot_kv_cap = aligned_slot_ctx;
            let slot_blocks = (slot_kv_cap / 4).max(512);
            let kv_elem_bytes = if self.qsa_kv_int8 { 1usize } else { 2usize };

            let try_alloc: Result<Vec<Qwen38ExtraSlot1713>, String> = (|| {
                let mut slots_vec = Vec::with_capacity(extra);
                for _ in 0..extra {
                    let mut ple_hist9 = Vec::new();
                    let mut gdn_conv_hist3 = Vec::with_capacity(36);
                    let mut gdn_state_f32 = Vec::with_capacity(36);
                    let mut qsa_k_cache = Vec::with_capacity(12);
                    let mut qsa_v_cache = Vec::with_capacity(12);
                    let mut qsa_k_scales = Vec::with_capacity(12);
                    let mut qsa_v_scales = Vec::with_capacity(12);
                    let mut qsa_idx_raw_k = Vec::with_capacity(12);
                    let mut qsa_idx_block_k = Vec::with_capacity(12);

                    for layer in &self.layers {
                        if layer.ple.is_some() {
                            ple_hist9.push(DeviceBuf::alloc_zeroed(&self.ctx, 9 * Q38_HC_D * 4)?);
                        }
                        match &layer.attn {
                            AttentionBranchGpu::Gdn { .. } => {
                                gdn_conv_hist3
                                    .push(DeviceBuf::alloc_zeroed(&self.ctx, Q38_HC_D * 3 * 4)?);
                                gdn_state_f32
                                    .push(DeviceBuf::alloc_zeroed(&self.ctx, 48 * 128 * 128 * 4)?);
                            }
                            AttentionBranchGpu::Qsa { .. } => {
                                qsa_k_cache.push(DeviceBuf::alloc_zeroed(
                                    &self.ctx,
                                    slot_kv_cap * 512 * kv_elem_bytes,
                                )?);
                                qsa_v_cache.push(DeviceBuf::alloc_zeroed(
                                    &self.ctx,
                                    slot_kv_cap * 512 * kv_elem_bytes,
                                )?);
                                if self.qsa_kv_int8 {
                                    qsa_k_scales.push(Some(DeviceBuf::alloc_zeroed(
                                        &self.ctx,
                                        slot_kv_cap * 64,
                                    )?));
                                    qsa_v_scales.push(Some(DeviceBuf::alloc_zeroed(
                                        &self.ctx,
                                        slot_kv_cap * 64,
                                    )?));
                                } else {
                                    qsa_k_scales.push(None);
                                    qsa_v_scales.push(None);
                                }
                                qsa_idx_raw_k.push(DeviceBuf::alloc_zeroed(
                                    &self.ctx,
                                    slot_kv_cap * 128 * 4,
                                )?);
                                qsa_idx_block_k.push(DeviceBuf::alloc_zeroed(
                                    &self.ctx,
                                    slot_blocks * 128 * 4,
                                )?);
                            }
                        }
                    }

                    slots_vec.push(Qwen38ExtraSlot1713 {
                        host_pos: 0,
                        kv_cap: slot_kv_cap,
                        d_pos: DeviceBuf::alloc_zeroed(&self.ctx, 4)?,
                        d_hc: DeviceBuf::alloc_zeroed(&self.ctx, Q38_HC_D * 4)?,
                        ple_prev2: Q38_PLE_EOS_ID,
                        ple_prev1: Q38_PLE_EOS_ID,
                        ple_hist9,
                        gdn_conv_hist3,
                        gdn_state_f32,
                        qsa_k_cache,
                        qsa_v_cache,
                        qsa_k_scales,
                        qsa_v_scales,
                        qsa_idx_raw_k,
                        qsa_idx_block_k,
                    });
                }
                Ok(slots_vec)
            })();

            match try_alloc {
                Ok(slots_vec) => {
                    self.extra_slots_1713 = slots_vec;
                    self.slot_max_ctx_1713 = Some(slot_kv_cap);
                    self.rebuild_multislot_ptr_table_1713()?;
                    return Ok(slot_kv_cap);
                }
                Err(e)
                    if e.contains("CUDA error 2")
                        && self.demote_one_expert_layer_for_drafter()? =>
                {
                    (free_vram, _) = self.ctx.mem_info()?;
                }
                Err(e) => return Err(e),
            }
        }
    }

    pub(crate) fn rebuild_multislot_ptr_table_1713(&mut self) -> Result<(), String> {
        const MAX_SLOTS: usize = crate::generated_spec::Q38_MAX_CONCURRENT_SLOTS_1713_SSOT;
        const QSA_STRIDE: usize = crate::generated_spec::Q38_QSA_PTR_TABLE_STRIDE_1713_SSOT;

        self.ensure_canonical_slot0();
        if self.ssm_parity != 0 {
            self.swap_gdn_states_with_alt();
        }
        let n_slots = self.num_slots().min(MAX_SLOTS);
        if n_slots <= 1 {
            self.multislot_ptrs_1713 = None;
            return Ok(());
        }
        let n_ple = self
            .layers
            .iter()
            .filter(|l| l.ple.is_some())
            .count()
            .max(1);
        let n_gdn = self
            .layers
            .iter()
            .filter(|l| matches!(l.attn, AttentionBranchGpu::Gdn { .. }))
            .count()
            .max(1);
        let n_qsa = self
            .layers
            .iter()
            .filter(|l| matches!(l.attn, AttentionBranchGpu::Qsa { .. }))
            .count()
            .max(1);

        let mut h_pos = vec![0u64; MAX_SLOTS];
        let mut h_hc = vec![0u64; MAX_SLOTS];
        let mut h_ple = vec![0u64; n_ple * MAX_SLOTS];
        let mut h_gdn_ch3 = vec![0u64; n_gdn * MAX_SLOTS];
        let mut h_gdn_st = vec![0u64; n_gdn * MAX_SLOTS];
        let mut h_qsa = vec![0u64; n_qsa * MAX_SLOTS * QSA_STRIDE];

        for slot in 0..n_slots {
            h_pos[slot] = self.slot_d_pos_ptr_1713(slot);
            h_hc[slot] = self.slot_d_hc_ptr_1713(slot);
            let mut pi = 0usize;
            let mut gi = 0usize;
            let mut qi = 0usize;
            for (l_idx, layer) in self.layers.iter().enumerate() {
                if layer.ple.is_some() {
                    h_ple[pi * MAX_SLOTS + slot] = self.slot_ple_hist9_ptr_1713(slot, pi, l_idx);
                    pi += 1;
                }
                match &layer.attn {
                    AttentionBranchGpu::Gdn { .. } => {
                        let (ch3, st) = self.slot_gdn_ptrs_1713(slot, gi, l_idx);
                        h_gdn_ch3[gi * MAX_SLOTS + slot] = ch3;
                        h_gdn_st[gi * MAX_SLOTS + slot] = st;
                        gi += 1;
                    }
                    AttentionBranchGpu::Qsa {
                        k_cache_fp16,
                        v_cache_fp16,
                        k_scales_f16,
                        v_scales_f16,
                        idx_raw_k_cache,
                        idx_block_k_cache,
                        ..
                    } => {
                        let (kc, ks, vc, vs, irk, ibk) = if slot == 0 {
                            (
                                k_cache_fp16.ptr,
                                k_scales_f16.as_ref().map_or(0, |b| b.ptr),
                                v_cache_fp16.ptr,
                                v_scales_f16.as_ref().map_or(0, |b| b.ptr),
                                idx_raw_k_cache.ptr,
                                idx_block_k_cache.ptr,
                            )
                        } else {
                            let es = &self.extra_slots_1713[slot - 1];
                            (
                                es.qsa_k_cache[qi].ptr,
                                es.qsa_k_scales[qi].as_ref().map_or(0, |b| b.ptr),
                                es.qsa_v_cache[qi].ptr,
                                es.qsa_v_scales[qi].as_ref().map_or(0, |b| b.ptr),
                                es.qsa_idx_raw_k[qi].ptr,
                                es.qsa_idx_block_k[qi].ptr,
                            )
                        };
                        let base = (qi * MAX_SLOTS + slot) * QSA_STRIDE;
                        h_qsa[base] = kc;
                        h_qsa[base + 1] = ks;
                        h_qsa[base + 2] = vc;
                        h_qsa[base + 3] = vs;
                        h_qsa[base + 4] = irk;
                        h_qsa[base + 5] = ibk;
                        qi += 1;
                    }
                }
            }
        }

        let u64_bytes = |v: &[u64]| -> &[u8] {
            unsafe { core::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 8) }
        };
        let active_slots_ring =
            PinnedHostBuf::alloc_zeroed(&self.ctx, PLE_BATCH_RING_SLOTS * MAX_SLOTS * 4)?;
        let d_active_slots = DeviceBuf::alloc_zeroed(&self.ctx, MAX_SLOTS * 4)?;
        self.multislot_ptrs_1713 = Some(Q38MultiSlotPtrTable1713 {
            active_slots_ring,
            d_active_slots,
            d_slot_pos_ptrs: DeviceBuf::from_host_bytes(&self.ctx, u64_bytes(&h_pos))?,
            d_slot_hc_ptrs: DeviceBuf::from_host_bytes(&self.ctx, u64_bytes(&h_hc))?,
            d_slot_ple_hist9_ptrs: DeviceBuf::from_host_bytes(&self.ctx, u64_bytes(&h_ple))?,
            d_slot_gdn_ch3_ptrs: DeviceBuf::from_host_bytes(&self.ctx, u64_bytes(&h_gdn_ch3))?,
            d_slot_gdn_state_ptrs: DeviceBuf::from_host_bytes(&self.ctx, u64_bytes(&h_gdn_st))?,
            d_slot_qsa_ptrs: DeviceBuf::from_host_bytes(&self.ctx, u64_bytes(&h_qsa))?,
        });
        Ok(())
    }

    /// Swaps `slot` (`1..num_slots()`) into/out of the primary engine state (`O(1)` pointer swap).
    /// Because CUDA Graphs capture raw device pointers on `slot 0`, swapping invalidates graphs
    /// whenever `active_slot_1713 != 0` unless swapped back before graph replay.
    pub(crate) fn swap_slot_state(&mut self, slot: usize) {
        if slot == 0 || slot > self.extra_slots_1713.len() {
            return;
        }
        if self.ssm_parity != 0 {
            self.swap_gdn_states_with_alt();
        }
        // Invalidate device-pointer-bound single-slot graphs whenever extra slots swap.
        self.decode_graph = None;
        self.prefill_graph = None;
        self.verify_graphs = core::array::from_fn(|_| None);
        self.verify_graphs_p1 = core::array::from_fn(|_| None);

        self.active_slot_1713 = if self.active_slot_1713 == 0 { slot } else { 0 };
        let es = &mut self.extra_slots_1713[slot - 1];
        core::mem::swap(&mut self.host_pos, &mut es.host_pos);
        core::mem::swap(&mut self.kv_cap, &mut es.kv_cap);
        core::mem::swap(&mut self.d_pos, &mut es.d_pos);
        core::mem::swap(&mut self.d_hc, &mut es.d_hc);
        core::mem::swap(&mut self.ple_prev2, &mut es.ple_prev2);
        core::mem::swap(&mut self.ple_prev1, &mut es.ple_prev1);

        let mut pi = 0usize;
        let mut gi = 0usize;
        let mut qi = 0usize;
        for layer in &mut self.layers {
            if let Some(ple) = &mut layer.ple {
                core::mem::swap(&mut ple.hist9, &mut es.ple_hist9[pi]);
                pi += 1;
            }
            match &mut layer.attn {
                AttentionBranchGpu::Gdn {
                    conv_hist3,
                    state_f32,
                    ..
                } => {
                    core::mem::swap(conv_hist3, &mut es.gdn_conv_hist3[gi]);
                    core::mem::swap(state_f32, &mut es.gdn_state_f32[gi]);
                    gi += 1;
                }
                AttentionBranchGpu::Qsa {
                    k_cache_fp16,
                    v_cache_fp16,
                    k_scales_f16,
                    v_scales_f16,
                    idx_raw_k_cache,
                    idx_block_k_cache,
                    ..
                } => {
                    core::mem::swap(k_cache_fp16, &mut es.qsa_k_cache[qi]);
                    core::mem::swap(v_cache_fp16, &mut es.qsa_v_cache[qi]);
                    core::mem::swap(k_scales_f16, &mut es.qsa_k_scales[qi]);
                    core::mem::swap(v_scales_f16, &mut es.qsa_v_scales[qi]);
                    core::mem::swap(idx_raw_k_cache, &mut es.qsa_idx_raw_k[qi]);
                    core::mem::swap(idx_block_k_cache, &mut es.qsa_idx_block_k[qi]);
                    qi += 1;
                }
            }
        }
    }

    fn ensure_canonical_slot0(&mut self) {
        if self.active_slot_1713 != 0 {
            let cur = self.active_slot_1713;
            self.swap_slot_state(cur);
        }
    }

    pub fn reset_slot(&mut self, slot: usize) -> Result<(), String> {
        if slot >= self.num_slots() {
            return Err(format!(
                "slot {slot} out of range (num_slots={})",
                self.num_slots()
            ));
        }
        self.ensure_canonical_slot0();
        if slot == 0 {
            return self.reset();
        }
        self.swap_slot_state(slot);
        let res = self.reset();
        self.swap_slot_state(slot);
        res
    }

    pub fn prefill_slot_tokens(
        &mut self,
        slot: usize,
        prompt_ids: &[u32],
    ) -> Result<(u32, f64), String> {
        if slot >= self.num_slots() {
            return Err(format!(
                "slot {slot} out of range (num_slots={})",
                self.num_slots()
            ));
        }
        self.ensure_canonical_slot0();
        if slot == 0 {
            return self.prefill_tokens(prompt_ids);
        }
        self.swap_slot_state(slot);
        let res = self.prefill_tokens(prompt_ids);
        self.swap_slot_state(slot);
        res
    }

    pub fn step_slot_greedy(&mut self, slot: usize, tok: u32) -> Result<u32, String> {
        if slot >= self.num_slots() {
            return Err(format!(
                "slot {slot} out of range (num_slots={})",
                self.num_slots()
            ));
        }
        self.ensure_canonical_slot0();
        if slot == 0 {
            return self.forward_greedy_token(tok);
        }
        self.swap_slot_state(slot);
        let res = self.forward_greedy_token(tok);
        self.swap_slot_state(slot);
        res
    }

    pub fn read_slot_last_logits(&mut self, slot: usize) -> Result<Vec<f32>, String> {
        if slot >= self.num_slots() {
            return Err(format!(
                "slot {slot} out of range (num_slots={})",
                self.num_slots()
            ));
        }
        self.ensure_canonical_slot0();
        if slot == 0 {
            return self.read_last_logits();
        }
        self.swap_slot_state(slot);
        let res = self.read_last_logits();
        self.swap_slot_state(slot);
        res
    }

    #[inline]
    fn advance_slot_ple_trigram_1713(&mut self, slot: usize, tok: u32) -> (i64, i64, i64) {
        if slot == 0 {
            return self.advance_ple_trigram(tok);
        }
        let es = &mut self.extra_slots_1713[slot - 1];
        let s0 = tok as i64;
        let s1 = es.ple_prev1;
        let s2 = es.ple_prev2;
        if s0 == Q38_PLE_EOS_ID {
            es.ple_prev2 = Q38_PLE_EOS_ID;
            es.ple_prev1 = Q38_PLE_EOS_ID;
        } else {
            es.ple_prev2 = es.ple_prev1;
            es.ple_prev1 = s0;
        }
        (s0, s1, s2)
    }

    #[inline]
    fn slot_d_pos_ptr_1713(&self, slot: usize) -> CUdeviceptr {
        if slot == 0 {
            self.d_pos.ptr
        } else {
            self.extra_slots_1713[slot - 1].d_pos.ptr
        }
    }

    #[inline]
    fn slot_d_hc_ptr_1713(&self, slot: usize) -> CUdeviceptr {
        if slot == 0 {
            self.d_hc.ptr
        } else {
            self.extra_slots_1713[slot - 1].d_hc.ptr
        }
    }

    #[inline]
    fn slot_ple_hist9_ptr_1713(&self, slot: usize, ple_idx: usize, l_idx: usize) -> CUdeviceptr {
        if slot == 0 {
            self.layers[l_idx].ple.as_ref().unwrap().hist9.ptr
        } else {
            self.extra_slots_1713[slot - 1].ple_hist9[ple_idx].ptr
        }
    }

    #[inline]
    fn slot_gdn_ptrs_1713(
        &self,
        slot: usize,
        gdn_idx: usize,
        l_idx: usize,
    ) -> (CUdeviceptr, CUdeviceptr) {
        if slot == 0 {
            if let AttentionBranchGpu::Gdn {
                conv_hist3,
                state_f32,
                ..
            } = &self.layers[l_idx].attn
            {
                (conv_hist3.ptr, state_f32.ptr)
            } else {
                unreachable!("expected GDN layer")
            }
        } else {
            let es = &self.extra_slots_1713[slot - 1];
            (
                es.gdn_conv_hist3[gdn_idx].ptr,
                es.gdn_state_f32[gdn_idx].ptr,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_qsa_decode_slot_row_1713(
        &self,
        stream: CUstream,
        slot: usize,
        qsa_idx: usize,
        l_idx: usize,
        mut qp: CUdeviceptr,
        mut aout: CUdeviceptr,
        q_norm_w: &DeviceBuf,
        k_norm_w: &DeviceBuf,
        idx_q_norm_w: &DeviceBuf,
        idx_k_norm_w: &DeviceBuf,
    ) -> Result<(), String> {
        let qk = self
            .fns
            .qsa_fast
            .as_ref()
            .ok_or("Qwen3.8 multi-slot step_batch requires qsa_fast kernels")?;
        let (mut kc, mut vc, mut ks_p, mut vs_p, mut irk, mut ibk) = if slot == 0 {
            if let AttentionBranchGpu::Qsa {
                k_cache_fp16,
                v_cache_fp16,
                k_scales_f16,
                v_scales_f16,
                idx_raw_k_cache,
                idx_block_k_cache,
                ..
            } = &self.layers[l_idx].attn
            {
                (
                    k_cache_fp16.ptr,
                    v_cache_fp16.ptr,
                    k_scales_f16.as_ref().map_or(0, |b| b.ptr),
                    v_scales_f16.as_ref().map_or(0, |b| b.ptr),
                    idx_raw_k_cache.ptr,
                    idx_block_k_cache.ptr,
                )
            } else {
                unreachable!("expected QSA layer")
            }
        } else {
            let es = &self.extra_slots_1713[slot - 1];
            (
                es.qsa_k_cache[qsa_idx].ptr,
                es.qsa_v_cache[qsa_idx].ptr,
                es.qsa_k_scales[qsa_idx].as_ref().map_or(0, |b| b.ptr),
                es.qsa_v_scales[qsa_idx].as_ref().map_or(0, |b| b.ptr),
                es.qsa_idx_raw_k[qsa_idx].ptr,
                es.qsa_idx_block_k[qsa_idx].ptr,
            )
        };
        let scratch = &self.qsa_scratch;
        let (mut qnw, mut knw, mut iqnw, mut iknw, mut invf, mut pos_p) = (
            q_norm_w.ptr,
            k_norm_w.ptr,
            idx_q_norm_w.ptr,
            idx_k_norm_w.ptr,
            self.inv_freq32.ptr,
            self.slot_d_pos_ptr_1713(slot),
        );
        let (mut qrot, mut qgate, mut iq) = (self.d_q_rot.ptr, self.d_q_gate.ptr, self.d_idx_q.ptr);
        let mut is_i8: i32 = i32::from(ks_p != 0);
        if is_i8 == 1 {
            let mut p_prep = kargs![
                qp, qnw, knw, iqnw, iknw, invf, pos_p, qrot, qgate, kc, ks_p, vc, vs_p, iq, irk,
                ibk
            ];
            self.launch_kern(
                stream,
                qk.prep_i8,
                (31, 1),
                256,
                &mut p_prep,
                "q38_qsa_prep_and_cache_i8",
            )?;
        } else {
            let mut p_prep =
                kargs![qp, qnw, knw, iqnw, iknw, invf, pos_p, qrot, qgate, kc, vc, iq, irk, ibk];
            self.launch_kern(
                stream,
                self.fns.qsa_prep_and_cache,
                (31, 1),
                256,
                &mut p_prep,
                "q38_qsa_prep_and_cache",
            )?;
        }

        let (mut sc_buf, mut sel_buf) = (self.d_qsa_scores.ptr, scratch.sel_blocks.ptr);
        let mut zero_stride: i32 = 0;
        let mut p_sc = kargs![iq, ibk, pos_p, zero_stride, sc_buf];
        let use_u4 = crate::generated_low_ir::q38_qsa_prefetch_u4_1347_ir(
            self.hot_env.qsa_prefetch_u4,
            qk.score_graph_u4.is_some(),
        );
        let (sc_fn, sc_name) = if use_u4 {
            (qk.score_graph_u4.unwrap(), "q38_qsa_score_blocks_graph_u4")
        } else {
            (qk.score_graph, "q38_qsa_score_blocks_graph")
        };
        self.launch_kern(stream, sc_fn, (110, 1), 256, &mut p_sc, sc_name)?;

        let mut p_sel = kargs![sc_buf, pos_p, sel_buf];
        self.launch_kern(
            stream,
            qk.select_compact,
            (1, 1),
            256,
            &mut p_sel,
            "q38_qsa_select_top512_compact",
        )?;

        let (mut pm, mut pl, mut po) = (scratch.part_m.ptr, scratch.part_l.ptr, scratch.part_o.ptr);
        let mut p_split = kargs![qrot, kc, ks_p, vc, vs_p, sel_buf, pos_p, is_i8, pm, pl, po];
        self.launch_kern(
            stream,
            qk.attn_split_i8,
            (2, qsa::QSA_ATTN_SPLITS as u32),
            128,
            &mut p_split,
            "q38_qsa_attn_split_i8",
        )?;

        let mut p_red = kargs![pm, pl, po, qgate, aout];
        self.launch_kern(
            stream,
            qk.attn_reduce,
            (24, 1),
            256,
            &mut p_red,
            "q38_qsa_attn_reduce",
        )
    }

    /// Issue `#1713`: Executes one `0-ULP` continuous-batching decode step across `1..=16` active
    /// slots in ONE 48-layer weight + deduplicated-MoE sweep (`C = 1 == C = 16` bit-exact!).
    ///
    /// When `compute_full_logits` is `true` (e.g. an active request uses `TurnScriptFilter`), skips
    /// `CertifiedHeadGpu` so `copy_verify_logits_row(row, &mut logits)` has exact full-vocab FP32
    /// logits ready for every row `0..slot_toks.len()`.
    pub fn step_batch_with_logits_flag(
        &mut self,
        slot_toks: &[(usize, u32)],
        compute_full_logits: bool,
    ) -> Result<Vec<u32>, String> {
        let m = slot_toks.len();
        if m == 0 {
            return Ok(Vec::new());
        }
        if m > crate::generated_spec::Q38_MAX_CONCURRENT_SLOTS_1713_SSOT || m > Q38_MAX_VERIFY_BATCH
        {
            return Err(format!(
                "step_batch supports 1..={} slots, got {m}",
                crate::generated_spec::Q38_MAX_CONCURRENT_SLOTS_1713_SSOT
            ));
        }
        self.ensure_canonical_slot0();

        let mut seen_mask = 0u32;
        for &(slot, _) in slot_toks {
            if slot >= self.num_slots() {
                return Err(format!(
                    "step_batch slot {slot} out of range (num_slots={})",
                    self.num_slots()
                ));
            }
            if (seen_mask & (1u32 << slot)) != 0 {
                return Err(format!("duplicate slot {slot} in step_batch"));
            }
            seen_mask |= 1u32 << slot;
            let cap = if slot == 0 {
                self.kv_cap
            } else {
                self.extra_slots_1713[slot - 1].kv_cap
            };
            let next_pos = self.slot_pos(slot) + 1;
            if next_pos > cap {
                if slot == 0 {
                    self.ensure_kv_capacity(next_pos)?;
                } else {
                    return Err(format!(
                        "slot {slot} sequence length {next_pos} exceeds per-slot kv_cap {cap}"
                    ));
                }
            }
        }

        if m == 1 && !compute_full_logits {
            let (slot, tok) = slot_toks[0];
            return Ok(vec![self.step_slot_greedy(slot, tok)?]);
        }

        if !self.supports_batched_verify()
            || self.fns.qsa_fast.is_none()
            || self.loop_active()
            || self.basin_kv.is_some()
            || self.engram_gpu.is_none()
        {
            let mut out = Vec::with_capacity(m);
            for &(slot, tok) in slot_toks {
                out.push(self.step_slot_greedy(slot, tok)?);
            }
            return Ok(out);
        }

        self.ctx.bind_current()?;
        if self.ssm_parity != 0 {
            self.swap_gdn_states_with_alt();
        }
        self.ensure_batch_buffers()?;
        let stream = self.ctx.compute_stream;
        let m_u32 = m as u32;
        let mut mc = m as i32;

        // 1. Stage `[M, 4]` per-slot Engram trigrams + `[M]` token IDs and fork `ple_stream`.
        {
            let seq = self.engram_gpu.as_ref().unwrap().batch_seq;
            if seq > 0 && seq.is_multiple_of(PLE_BATCH_RING_SLOTS) {
                self.ctx.sync_compute()?;
            }
            let ring_slot = seq % PLE_BATCH_RING_SLOTS;
            let tri_host_base = unsafe {
                self.engram_gpu
                    .as_ref()
                    .unwrap()
                    .batch_trigram_ring
                    .host_ptr
                    .add(ring_slot * prefill::MAX_PROMPT_ROWS * 16)
            };
            let tok_host_base = unsafe {
                self.engram_gpu
                    .as_ref()
                    .unwrap()
                    .batch_tok_ring
                    .host_ptr
                    .add(ring_slot * prefill::MAX_PROMPT_ROWS * 4)
            };
            for (idx, &(slot, tok)) in slot_toks.iter().enumerate() {
                let (s0, s1, s2) = self.advance_slot_ple_trigram_1713(slot, tok);
                let tri_i32 = [tok as i32, s0 as i32, s1 as i32, s2 as i32];
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        tri_i32.as_ptr().cast::<u8>(),
                        tri_host_base.add(idx * 16),
                        16,
                    );
                    core::ptr::copy_nonoverlapping(
                        (tok as i32).to_le_bytes().as_ptr(),
                        tok_host_base.add(idx * 4),
                        4,
                    );
                }
            }
            let d_b_tri_ptr = self.engram_gpu.as_ref().unwrap().d_b_trigrams.ptr;
            self.engram_gpu.as_mut().unwrap().batch_seq = seq + 1;
            if let Some(pt) = self.multislot_ptrs_1713.as_ref() {
                let act_host_base = unsafe {
                    pt.active_slots_ring.host_ptr.add(
                        ring_slot * crate::generated_spec::Q38_MAX_CONCURRENT_SLOTS_1713_SSOT * 4,
                    )
                };
                for (idx, &(slot, _)) in slot_toks.iter().enumerate() {
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            (slot as i32).to_le_bytes().as_ptr(),
                            act_host_base.add(idx * 4),
                            4,
                        );
                    }
                }
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                            pt.d_active_slots.ptr,
                            act_host_base.cast(),
                            m * 4,
                            stream,
                        ),
                        "HtoD(d_active_slots multislot)",
                    )?;
                }
            }
            let bb = self.batch_bufs.as_ref().unwrap();
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                        d_b_tri_ptr,
                        tri_host_base.cast(),
                        m * 16,
                        stream,
                    ),
                    "HtoD(d_b_trigrams multislot)",
                )?;
                check_cu(
                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                        bb.d_b_tokens.ptr,
                        tok_host_base.cast(),
                        m * 4,
                        stream,
                    ),
                    "HtoD(d_b_tokens multislot)",
                )?;
            }
        }

        let bb = self.batch_bufs.as_ref().unwrap();
        if let Some(eg) = self.engram_gpu.as_ref() {
            unsafe {
                check_cu(
                    (self.ctx.api.cuEventRecord)(eg.fork_event, stream),
                    "cuEventRecord(ple_fork multislot)",
                )?;
                check_cu(
                    (self.ctx.api.cuStreamWaitEvent)(eg.ple_stream, eg.fork_event, 0),
                    "cuStreamWaitEvent(ple_fork multislot)",
                )?;
            }
            eg.launch_gather(
                eg.ple_stream,
                self.pdl,
                false,
                eg.d_b_trigrams.ptr,
                m,
                bb.ple_emb_ptr(m),
            )?;
            unsafe {
                check_cu(
                    (self.ctx.api.cuEventRecord)(self.ple_ready_event, eg.ple_stream),
                    "cuEventRecord(ple_ready multislot)",
                )?;
            }
        }

        {
            let (mut ew, mut esc, mut ebi, mut tin, mut dhc) = (
                self.embed.w.dev_ptr,
                self.embed.sc.dev_ptr,
                self.embed.bias_ptr(),
                bb.d_b_tokens.ptr,
                bb.d_b_hc.ptr,
            );
            let mut p = kargs![ew, esc, ebi, tin, dhc];
            self.launch_kern(
                stream,
                self.fns.embed_init_hc4_batch,
                (10, m_u32),
                256,
                &mut p,
                "q38_embed_init_hc4_batch",
            )?;
        }

        let mut ple_idx = 0usize;
        let mut gdn_idx = 0usize;
        let mut qsa_idx = 0usize;
        let mut hc_prepacked = false;

        for l_idx in 0..Q38_LAYERS {
            let layer = &self.layers[l_idx];
            if let Some(ple) = &layer.ple {
                unsafe {
                    check_cu(
                        (self.ctx.api.cuStreamWaitEvent)(stream, self.ple_ready_event, 0),
                        "cuStreamWaitEvent(ple_ready multislot)",
                    )?;
                }
                self.launch_dense_projection_0ulp_1713(
                    stream,
                    &ple.kv_proj,
                    bb.ple_emb_ptr(m),
                    bb.ple_kv_ptr(),
                    m,
                )?;
                let (mut nk, mut nq, mut nc, mut cw) = (
                    ple.norm_key.ptr,
                    ple.norm_query.ptr,
                    ple.norm_conv.ptr,
                    ple.conv_w4.ptr,
                );
                if let (Some(ms), Some(pt)) = (
                    self.fns.multislot_1713.as_ref(),
                    self.multislot_ptrs_1713.as_ref(),
                ) {
                    let max_s = crate::generated_spec::Q38_MAX_CONCURRENT_SLOTS_1713_SSOT;
                    let mut hc_b = bb.d_b_hc.ptr;
                    let mut kv_b = bb.ple_kv_ptr();
                    let mut act_s = pt.d_active_slots.ptr;
                    let mut h9_ptrs = pt.d_slot_ple_hist9_ptrs.ptr + ((ple_idx * max_s * 8) as u64);
                    let mut pos_ptrs = pt.d_slot_pos_ptrs.ptr;
                    let mut p_ple = kargs![hc_b, kv_b, nk, nq, nc, cw, act_s, h9_ptrs, pos_ptrs];
                    self.launch_kern(
                        stream,
                        ms.ple_inject_multislot,
                        (4, m_u32),
                        256,
                        &mut p_ple,
                        "q38_ple_inject_multislot_1713",
                    )?;
                } else {
                    for (r, &(slot, _)) in slot_toks.iter().enumerate() {
                        let mut hc_io = bb.d_b_hc.ptr + (r * Q38_HC_D * 4) as u64;
                        let mut k_raw = bb.ple_kv_ptr() + (r * (Q38_HC_D + Q38_D) * 4) as u64;
                        let mut v_raw = k_raw + (Q38_HC_D * 4) as u64;
                        let mut h9 = self.slot_ple_hist9_ptr_1713(slot, ple_idx, l_idx);
                        let mut pos_p = self.slot_d_pos_ptr_1713(slot);
                        let mut p_ple = kargs![hc_io, k_raw, v_raw, nk, nq, nc, cw, h9, pos_p];
                        self.launch_kern(
                            stream,
                            self.fns.ple_inject,
                            (4, 1),
                            256,
                            &mut p_ple,
                            "q38_ple_inject",
                        )?;
                    }
                }
                ple_idx += 1;
            }

            let refresh_attn = l_idx == 0 || layer.ple.is_some();
            self.launch_hc_pre_batch_0ulp_1713(
                stream,
                &layer.attn_hc,
                bb,
                m,
                hc_prepacked && !refresh_attn,
            )?;

            match &layer.attn {
                AttentionBranchGpu::Gdn {
                    in_all,
                    out_proj,
                    conv_w4,
                    a_log,
                    dt_bias,
                    norm_w,
                    ..
                } => {
                    self.launch_dense_projection_0ulp_1713(
                        stream,
                        in_all,
                        bb.mixed_ptr(m),
                        bb.gdn_in_ptr(),
                        m,
                    )?;
                    let mut cw = conv_w4.ptr;
                    let (mut al, mut dtb, mut nw, mut sig_gate) = (
                        a_log.ptr,
                        dt_bias.ptr,
                        norm_w.ptr,
                        self.use_gdn_sigmoid_gate,
                    );
                    if let (Some(ms), Some(pt)) = (
                        self.fns.multislot_1713.as_ref(),
                        self.multislot_ptrs_1713.as_ref(),
                    ) {
                        let max_s = crate::generated_spec::Q38_MAX_CONCURRENT_SLOTS_1713_SSOT;
                        let mut gin = bb.gdn_in_ptr();
                        let mut qkv_c = bb.d_b_qkv_conv.ptr;
                        let mut gout = bb.d_b_gdn_out.ptr;
                        let mut act_s = pt.d_active_slots.ptr;
                        let mut ch3_ptrs =
                            pt.d_slot_gdn_ch3_ptrs.ptr + ((gdn_idx * max_s * 8) as u64);
                        let mut st_ptrs =
                            pt.d_slot_gdn_state_ptrs.ptr + ((gdn_idx * max_s * 8) as u64);
                        let mut p_conv = kargs![gin, cw, act_s, ch3_ptrs, qkv_c];
                        self.launch_kern(
                            stream,
                            ms.gdn_conv_silu_multislot,
                            (40, m_u32),
                            256,
                            &mut p_conv,
                            "q38_gdn_conv_silu_multislot_1713",
                        )?;
                        let mut p_rec =
                            kargs![qkv_c, gin, al, dtb, nw, sig_gate, act_s, st_ptrs, gout];
                        self.launch_kern(
                            stream,
                            ms.gdn_recurrent_step_r32_multislot,
                            (48, m_u32),
                            512,
                            &mut p_rec,
                            "q38_gdn_recurrent_step_r32_multislot_1713",
                        )?;
                    } else {
                        for (r, &(slot, _)) in slot_toks.iter().enumerate() {
                            let (mut ch3, mut st_p) = self.slot_gdn_ptrs_1713(slot, gdn_idx, l_idx);
                            let mut qkv_r = bb.gdn_in_ptr() + (r * 16_480 * 4) as u64;
                            let mut qkv_c = bb.d_b_qkv_conv.ptr + (r * Q38_HC_D * 4) as u64;
                            let mut gout = bb.d_b_gdn_out.ptr + (r * 6_144 * 4) as u64;
                            let mut p_conv = kargs![qkv_r, cw, ch3, qkv_c];
                            self.launch_kern(
                                stream,
                                self.fns.gdn_conv_silu,
                                (40, 1),
                                256,
                                &mut p_conv,
                                "q38_gdn_conv_silu",
                            )?;
                            let mut zba = qkv_r + (10_240 * 4) as u64;
                            let mut p_rec = kargs![qkv_c, zba, al, dtb, nw, sig_gate, st_p, gout];
                            if let Some(gk) = &self.fns.gdn_wy {
                                self.launch_kern(
                                    stream,
                                    gk.step_r32,
                                    (48, 1),
                                    512,
                                    &mut p_rec,
                                    "q38_gdn_recurrent_step_r32",
                                )?;
                            } else {
                                self.launch_kern(
                                    stream,
                                    self.fns.gdn_recurrent_step,
                                    (48, 1),
                                    128,
                                    &mut p_rec,
                                    "q38_gdn_recurrent_step",
                                )?;
                            }
                        }
                    }
                    self.launch_dense_projection_0ulp_1713(
                        stream,
                        out_proj,
                        bb.d_b_gdn_out.ptr,
                        bb.branch_out_ptr(m),
                        m,
                    )?;
                    gdn_idx += 1;
                }
                AttentionBranchGpu::Qsa {
                    qkv_idx,
                    o_proj,
                    q_norm_w,
                    k_norm_w,
                    idx_q_norm_w,
                    idx_k_norm_w,
                    ..
                } => {
                    self.launch_dense_projection_0ulp_1713(
                        stream,
                        qkv_idx,
                        bb.mixed_ptr(m),
                        bb.gdn_in_ptr(),
                        m,
                    )?;
                    if let (true, Some(ms), Some(pt), Some(qk)) = (
                        self.qsa_kv_int8,
                        self.fns.multislot_1713.as_ref(),
                        self.multislot_ptrs_1713.as_ref(),
                        self.fns.qsa_fast.as_ref(),
                    ) {
                        let max_s = crate::generated_spec::Q38_MAX_CONCURRENT_SLOTS_1713_SSOT;
                        let qsa_stride = crate::generated_spec::Q38_QSA_PTR_TABLE_STRIDE_1713_SSOT;
                        let mut qp_b = bb.gdn_in_ptr();
                        let (mut qnw, mut knw, mut iqnw, mut iknw, mut invf) = (
                            q_norm_w.ptr,
                            k_norm_w.ptr,
                            idx_q_norm_w.ptr,
                            idx_k_norm_w.ptr,
                            self.inv_freq32.ptr,
                        );
                        let mut act_s = pt.d_active_slots.ptr;
                        let mut pos_ptrs = pt.d_slot_pos_ptrs.ptr;
                        let mut qsa_ptrs =
                            pt.d_slot_qsa_ptrs.ptr + ((qsa_idx * max_s * qsa_stride * 8) as u64);
                        let (mut qrot_b, mut qgate_b, mut iq_b) =
                            (bb.d_b_q_rot.ptr, bb.d_b_q_gate.ptr, bb.d_b_idx_q.ptr);
                        let mut p_prep = kargs![
                            qp_b, qnw, knw, iqnw, iknw, invf, act_s, pos_ptrs, qsa_ptrs, qrot_b,
                            qgate_b, iq_b
                        ];
                        self.launch_kern(
                            stream,
                            ms.qsa_prep_i8_multislot,
                            (31, m_u32),
                            256,
                            &mut p_prep,
                            "q38_qsa_prep_i8_multislot_1713",
                        )?;

                        let mut mstride = bb.mask_stride as i32;
                        let mut sc_b = bb.d_b_qsa_scores.ptr;
                        let mut p_sc = kargs![iq_b, act_s, pos_ptrs, qsa_ptrs, mstride, sc_b];
                        self.launch_kern(
                            stream,
                            ms.qsa_score_u4_multislot,
                            (110, m_u32),
                            256,
                            &mut p_sc,
                            "q38_qsa_score_u4_multislot_1713",
                        )?;

                        let mut sel_b = self.qsa_scratch.sel_blocks.ptr;
                        let mut p_sel = kargs![sc_b, act_s, pos_ptrs, mstride, sel_b];
                        self.launch_kern(
                            stream,
                            ms.qsa_select_top512_multislot,
                            (1, m_u32),
                            256,
                            &mut p_sel,
                            "q38_qsa_select_top512_multislot_1713",
                        )?;

                        let mut is_i8 = 1i32;
                        let (mut pm, mut pl, mut po) = (
                            self.qsa_scratch.part_m.ptr,
                            self.qsa_scratch.part_l.ptr,
                            self.qsa_scratch.part_o.ptr,
                        );
                        let mut p_split =
                            kargs![qrot_b, act_s, pos_ptrs, qsa_ptrs, sel_b, is_i8, pm, pl, po];
                        self.launch_kern(
                            stream,
                            ms.qsa_attn_split_i8_multislot,
                            (2, (qsa::QSA_ATTN_SPLITS * m) as u32),
                            128,
                            &mut p_split,
                            "q38_qsa_attn_split_i8_multislot_1713",
                        )?;

                        let mut aout_b = bb.d_b_gdn_out.ptr;
                        let mut p_red = kargs![pm, pl, po, qgate_b, aout_b];
                        self.launch_kern(
                            stream,
                            qk.attn_reduce,
                            (24, m_u32),
                            256,
                            &mut p_red,
                            "q38_qsa_attn_reduce",
                        )?;
                    } else {
                        for (r, &(slot, _)) in slot_toks.iter().enumerate() {
                            let qp_r = bb.gdn_in_ptr() + (r * 13_952 * 4) as u64;
                            let aout_r = bb.d_b_gdn_out.ptr + (r * 6_144 * 4) as u64;
                            self.launch_qsa_decode_slot_row_1713(
                                stream,
                                slot,
                                qsa_idx,
                                l_idx,
                                qp_r,
                                aout_r,
                                q_norm_w,
                                k_norm_w,
                                idx_q_norm_w,
                                idx_k_norm_w,
                            )?;
                        }
                    }
                    self.launch_dense_projection_0ulp_1713(
                        stream,
                        o_proj,
                        bb.d_b_gdn_out.ptr,
                        bb.branch_out_ptr(m),
                        m,
                    )?;
                    qsa_idx += 1;
                }
            }

            let mlp_packed =
                self.launch_hc_post_batch(stream, bb, m, Some(layer.mlp_hc.hc_norm.ptr))?;
            self.launch_hc_pre_batch_0ulp_1713(stream, &layer.mlp_hc, bb, m, mlp_packed)?;

            let (mut rw, mut mx, mut rlog, mut sids, mut swts) = (
                layer.router_bf16.ptr,
                bb.mixed_ptr(m),
                bb.router_logits_ptr(),
                bb.d_b_sel_ids10.ptr,
                bb.d_b_sel_wts11.ptr,
            );
            if let Some(f_b9) = self
                .fns
                .bf16_router_512_b9
                .filter(|_| (2..=9).contains(&m) && self.hot_env.router_b9)
            {
                let mut p_rt = kargs![rw, mx, rlog, mc];
                self.launch_kern(
                    stream,
                    f_b9,
                    (64, m_u32.div_ceil(9)),
                    256,
                    &mut p_rt,
                    "q38_bf16_router_512_b9",
                )?;
            } else if let Some(f_regx) = self
                .fns
                .bf16_router_512_regx
                .filter(|_| m_u32 >= 4 && self.hot_env.router_regx)
            {
                let mut p_rt = kargs![rw, mx, rlog, mc];
                self.launch_kern(
                    stream,
                    f_regx,
                    (4, m_u32),
                    256,
                    &mut p_rt,
                    "q38_bf16_router_512_regx",
                )?;
            } else {
                let mut p_rt = kargs![rw, mx, rlog, mc];
                self.launch_kern(
                    stream,
                    self.fns.bf16_router_512_b4,
                    (64, m_u32.div_ceil(4)),
                    256,
                    &mut p_rt,
                    "q38_bf16_router_512_b4",
                )?;
            }
            let mut p_tk = kargs![rlog, sids, swts];
            self.launch_kern(
                stream,
                self.fns.softmax_topk10_batch,
                (1, m_u32),
                256,
                &mut p_tk,
                "q38_softmax_topk10_batch",
            )?;

            if let SwitchMlpTier::FlistVram { w13, w2 } = &layer.switch_mlp {
                self.run_flist_moe_batch_mode(
                    stream,
                    bb,
                    layer,
                    w13,
                    w2,
                    mx,
                    sids,
                    swts,
                    bb.branch_out_ptr(m),
                    m,
                    None,
                    true,
                )?;
            } else {
                let (
                    [mut gw_p, mut glo_p, mut ghi_p, mut uw_p, mut ulo_p, mut uhi_p, mut dw_p, mut dlo_p, mut dhi_p],
                    z24_bases,
                ) = layer
                    .switch_mlp
                    .z24_parts()
                    .ok_or("batched MoE requires Z24 Vram/Mixed/HostPinned tiers")?;
                let mut up_bases = z24_bases.up_packed_m1;
                let mut dn_bases = z24_bases.down_packed_m1;
                let (mut sh_gu_w, mut sh_gu_sc, mut sh_gu_bi) = layer.sh_gu_gate.planes();
                let (mut sh_dw, mut sh_dsc, mut sh_dbi) = layer.sh_down.planes();
                let (mut act11, mut mout) = (bb.moe_act11_ptr(), bb.branch_out_ptr(m));
                if let Some(gk) = self.fns.gdn_wy.as_ref() {
                    let (mut eoff, mut epairs, mut eact, mut dpart) = (
                        bb.d_b_exp_offsets.ptr,
                        bb.d_b_exp_pairs.ptr,
                        bb.active_experts_ptr(),
                        bb.d_b_down_part.ptr,
                    );
                    let grid_act_y = 10 * m_u32 + 1;
                    let mut p_plan = kargs![sids, mc, eoff, epairs, eact];
                    self.launch_kern(
                        stream,
                        gk.moe_build_active_b8,
                        (1, 1),
                        512,
                        &mut p_plan,
                        "q38_moe_build_active_b8",
                    )?;
                    let mut p_up = kargs![
                        gw_p, glo_p, ghi_p, uw_p, ulo_p, uhi_p, up_bases, sh_gu_w, sh_gu_sc,
                        sh_gu_bi, mx, eoff, epairs, eact, mc, swts, act11
                    ];
                    let up81_smem = (m.min(4) * 80 * 9 * 16) as u32;
                    self.launch_kern_smem(
                        stream,
                        gk.moe_verify_up81,
                        (80, grid_act_y),
                        512,
                        up81_smem,
                        &mut p_up,
                        "q38_moe_verify_grouped_z24_up81",
                    )?;
                    let mut p_dn = kargs![
                        dw_p, dlo_p, dhi_p, dn_bases, sh_dw, sh_dsc, sh_dbi, act11, eoff, epairs,
                        eact, swts, mc, dpart
                    ];
                    let down81_smem = (m.min(8) * 20 * 9 * 16) as u32;
                    self.launch_kern_smem(
                        stream,
                        gk.moe_verify_down81,
                        (40, grid_act_y),
                        256,
                        down81_smem,
                        &mut p_dn,
                        "q38_moe_verify_grouped_z24_down81",
                    )?;
                    let mut p_cmb = kargs![dpart, mout];
                    self.launch_kern(
                        stream,
                        self.fns.moe_combine11_batch,
                        (10, m_u32),
                        256,
                        &mut p_cmb,
                        "q38_moe_combine11_batch",
                    )?;
                } else {
                    let mut p_up = kargs![
                        gw_p, glo_p, ghi_p, uw_p, ulo_p, uhi_p, up_bases, sh_gu_w, sh_gu_sc,
                        sh_gu_bi, mx, sids, swts, act11
                    ];
                    self.launch_kern(
                        stream,
                        self.fns.moe_up_swiglu11_z24_bn,
                        (160, 11 * m_u32),
                        256,
                        &mut p_up,
                        "q38_moe_up_swiglu11_z24_bn",
                    )?;
                    let mut p_dn = kargs![
                        dw_p, dlo_p, dhi_p, dn_bases, sh_dw, sh_dsc, sh_dbi, act11, sids, swts,
                        mout
                    ];
                    self.launch_kern(
                        stream,
                        self.fns.moe_down_combine11_z24_bn,
                        (80, m_u32),
                        256,
                        &mut p_dn,
                        "q38_moe_down_combine11_z24_bn",
                    )?;
                }
            }

            let next_attn_gamma = self
                .layers
                .get(l_idx + 1)
                .filter(|nl| nl.ple.is_none())
                .map(|nl| nl.attn_hc.hc_norm.ptr);
            hc_prepacked = self.launch_hc_post_batch(stream, bb, m, next_attn_gamma)?;
        }

        // Save post-Layer-47 HC row for each slot and advance each slot's `d_pos` by `+1`.
        if let (Some(ms), Some(pt)) = (
            self.fns.multislot_1713.as_ref(),
            self.multislot_ptrs_1713.as_ref(),
        ) {
            let mut src_hc = bb.d_b_hc.ptr;
            let mut act_s = pt.d_active_slots.ptr;
            let mut hc_ptrs = pt.d_slot_hc_ptrs.ptr;
            let mut pos_ptrs = pt.d_slot_pos_ptrs.ptr;
            let mut p_cmt = kargs![src_hc, act_s, hc_ptrs, pos_ptrs];
            self.launch_kern(
                stream,
                ms.commit_hc_and_inc_pos_multislot,
                (10, m_u32),
                256,
                &mut p_cmt,
                "q38_commit_hc_and_inc_pos_multislot_1713",
            )?;
        } else {
            let mut one_i32 = 1i32;
            for (r, &(slot, _)) in slot_toks.iter().enumerate() {
                let dst_hc = self.slot_d_hc_ptr_1713(slot);
                let src_hc = bb.d_b_hc.ptr + (r * Q38_HC_D * 4) as u64;
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoDAsync_v2)(dst_hc, src_hc, Q38_HC_D * 4, stream),
                        "DtoD(multislot d_hc)",
                    )?;
                }
                let mut pos_p = self.slot_d_pos_ptr_1713(slot);
                let mut p_add = kargs![pos_p, one_i32];
                self.launch_kern(
                    stream,
                    self.fns.add_pos,
                    (1, 1),
                    1,
                    &mut p_add,
                    "q38_add_pos",
                )?;
            }
        }

        // Final HC + LM Head + greedy argmax (`pos_delta = 0` since per-slot `d_pos` updated above).
        self.launch_hc_pre_batch_0ulp_1713(stream, &self.final_hc, bb, m, false)?;
        if let Some(ch) = self
            .cert_head
            .as_ref()
            .filter(|ch| !compute_full_logits && ch.should_dispatch_chunked_1709(m))
        {
            let (w_p, sc_p, bi_p) = self.lm_head.planes();
            let mut row0 = 0usize;
            while row0 < m {
                let chunk = crate::generated_low_ir::ink2_cert_head_chunk_rows_1709_ir(
                    m as u64,
                    row0 as u64,
                    ch.max_m() as u64,
                ) as usize;
                ch.enqueue_greedy(
                    &self.ctx,
                    stream,
                    self.pdl,
                    w_p,
                    sc_p,
                    bi_p,
                    bb.mixed_ptr(m) + (row0 * Q38_D * 4) as u64,
                    0,
                    chunk,
                    bb.d_b_token_out.ptr + (row0 * 4) as u64,
                    self.d_pos.ptr,
                    0,
                )?;
                row0 += chunk;
            }
        } else {
            self.launch_dense_projection_0ulp_1713(
                stream,
                &self.lm_head,
                bb.mixed_ptr(m),
                bb.d_b_logits.ptr,
                m,
            )?;
            let (mut log_p, mut out_p, mut pos_p, mut zero_delta) = (
                bb.d_b_logits.ptr,
                bb.d_b_token_out.ptr,
                self.d_pos.ptr,
                0i32,
            );
            let mut p_arg = kargs![log_p, out_p, pos_p, zero_delta];
            self.launch_kern(
                stream,
                self.fns.argmax_fast_batch,
                (m_u32, 1),
                1024,
                &mut p_arg,
                "q38_argmax_fast_batch",
            )?;
        }

        self.ctx.sync_compute()?;
        let mut raw_ids = vec![0i32; m];
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoH_v2)(
                    raw_ids.as_mut_ptr().cast(),
                    bb.d_b_token_out.ptr,
                    m * 4,
                ),
                "DtoH(multislot d_b_token_out)",
            )?;
        }

        for &(slot, _) in slot_toks {
            if slot == 0 {
                self.host_pos += 1;
            } else {
                self.extra_slots_1713[slot - 1].host_pos += 1;
            }
        }
        Ok(raw_ids.into_iter().map(|v| v as u32).collect())
    }

    pub fn step_batch(&mut self, slot_toks: &[(usize, u32)]) -> Result<Vec<u32>, String> {
        self.step_batch_with_logits_flag(slot_toks, false)
    }
}
