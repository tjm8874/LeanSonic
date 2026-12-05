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

    #[allow(clippy::too_many_arguments)]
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
                    self.launch(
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

    /// Initialize `n_slots` (`1..=4`) concurrent decode slots (Slot 0 reuses primary buffers;
    /// slots `1..n_slots` allocate isolated GDN/QSA/PLE state buffers).
    pub fn init_slots(&mut self, n_slots: usize) -> Result<(), String> {
        if !(1..=4).contains(&n_slots) {
            return Err(format!("Qwen4 init_slots supports 1..=4, got {n_slots}"));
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
            let kv_bytes = self.max_ctx * 2 * 256 * if self.kv_int8 { 1 } else { 2 };
            let max_idx_blocks = (self.max_ctx >> 2) + 16;
            for layer in &self.layers {
                match &layer.attn {
                    AttnLayerGpu::Gdn { .. } => {
                        gdn_conv.push(DeviceBuf::alloc_zeroed(&self.ctx, 4 * 8192 * 4)?);
                        gdn_ssm.push(DeviceBuf::alloc_zeroed(&self.ctx, 32 * 128 * 128 * 4)?);
                    }
                    AttnLayerGpu::Qsa { .. } => {
                        qsa_k.push(DeviceBuf::alloc_zeroed(&self.ctx, kv_bytes)?);
                        qsa_v.push(DeviceBuf::alloc_zeroed(&self.ctx, kv_bytes)?);
                        qsa_idx_ring.push(DeviceBuf::alloc_zeroed(&self.ctx, 4 * 128 * 4)?);
                        qsa_idx_blk.push(DeviceBuf::alloc_zeroed(
                            &self.ctx,
                            max_idx_blocks * 128 * 2,
                        )?);
                        if self.kv_int8 {
                            qsa_ks
                                .push(Some(DeviceBuf::alloc_zeroed(&self.ctx, self.max_ctx * 4)?));
                            qsa_vs
                                .push(Some(DeviceBuf::alloc_zeroed(&self.ctx, self.max_ctx * 4)?));
                        } else {
                            qsa_ks.push(None);
                            qsa_vs.push(None);
                        }
                    }
                }
            }
            self.extra_slots.push(Q4SlotState {
                pos: 0,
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
                d_step_meta: DeviceBuf::alloc_zeroed(&self.ctx, 8)?,
                d_hc: DeviceBuf::alloc_zeroed(&self.ctx, Q4_HC_D * 4)?,
            });
        }
        if self.mtp.is_some() {
            self.ensure_extra_slots_mtp_kv()?;
        }
        if n_slots > 1 {
            if self.pf_scratch.is_none() {
                self.pf_scratch = Some(Q4PrefillScratch::alloc(&self.ctx)?);
            }
            if self.d_logits_c4.is_none() {
                self.d_logits_c4 = Some(DeviceBuf::alloc_zeroed(&self.ctx, 4 * Q4_VOCAB * 4)?);
            }
            if self.d_argmax_c4.is_none() {
                self.d_argmax_c4 = Some(DeviceBuf::alloc_zeroed(&self.ctx, 4 * 4)?);
            }
        }
        Ok(())
    }

    pub(crate) fn ensure_extra_slots_mtp_kv(&mut self) -> Result<(), String> {
        let kv_bytes = self.max_ctx * 2 * 256 * if self.kv_int8 { 1 } else { 2 };
        for s in &mut self.extra_slots {
            if s.mtp_k.is_none() {
                s.mtp_k = Some(DeviceBuf::alloc_zeroed(&self.ctx, kv_bytes)?);
                s.mtp_v = Some(DeviceBuf::alloc_zeroed(&self.ctx, kv_bytes)?);
                s.mtp_idx_ring = Some(DeviceBuf::alloc_zeroed(&self.ctx, 4 * 128 * 4)?);
                if self.kv_int8 {
                    s.mtp_ks = Some(DeviceBuf::alloc_zeroed(&self.ctx, self.max_ctx * 4)?);
                    s.mtp_vs = Some(DeviceBuf::alloc_zeroed(&self.ctx, self.max_ctx * 4)?);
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
        self.active_slot = if self.active_slot == 0 { slot } else { 0 };
        let s = &mut self.extra_slots[slot - 1];
        core::mem::swap(&mut self.pos, &mut s.pos);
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
            if let AttnLayerGpu::Qsa {
                k_cache,
                v_cache,
                k_scales,
                v_scales,
                idx_raw_k_ring,
                ..
            } = &mut mtp.layer0.attn
            {
                if let (Some(mk), Some(mv), Some(mr)) =
                    (s.mtp_k.as_mut(), s.mtp_v.as_mut(), s.mtp_idx_ring.as_mut())
                {
                    core::mem::swap(k_cache, mk);
                    core::mem::swap(v_cache, mv);
                    core::mem::swap(k_scales, &mut s.mtp_ks);
                    core::mem::swap(v_scales, &mut s.mtp_vs);
                    core::mem::swap(idx_raw_k_ring, mr);
                }
            }
        }
    }

    /// Reset slot `slot` (`0..num_slots()`) and run Batched Blackwell TC Prefill on `tokens`.
    pub fn prefill_slot(&mut self, slot: usize, tokens: &[u32]) -> Result<u32, String> {
        if slot >= self.num_slots() {
            return Err(format!(
                "slot {slot} out of range (num_slots={})",
                self.num_slots()
            ));
        }
        if let Some(df2) = &mut self.dflash2 {
            let _ = df2.select_seq(slot);
        }
        self.swap_slot_state(slot);
        let res = self
            .reset()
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
        let c = slot_toks.len();
        if c == 0 {
            return Ok(Vec::new());
        }
        if slots.len() != c {
            return Err("forward_batch_decode_slots: slots.len() != slot_toks.len()".into());
        }
        if c == 1 {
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
        if c > 4 || slots.iter().any(|&s| s >= self.num_slots()) {
            return Err(format!(
                "forward_batch_decode_slots: C={c}, num_slots={}",
                self.num_slots()
            ));
        }
        let c_i32 = c as i32;

        // 1. Update per-slot PLE state & upload [C, 2048] PLE embeddings + per-slot step_meta
        let (m, head_sizes, head_offsets, fp8_lut) = {
            let ple = self.layers[1].ple.as_ref().ok_or("missing L1 PLE")?;
            (
                ple.multipliers,
                ple.head_sizes,
                ple.head_offsets,
                ple.fp8_lut,
            )
        };
        let mut ple_host = vec![0.0f32; c * Q4_D];
        let mut meta_ptrs = [0u64; 4];
        for (i, &sl) in slots.iter().enumerate() {
            let tok = slot_toks[i];
            let (s0, s1, s2, cur_pos, mptr) = if sl == 0 {
                let s0 = tok as i64;
                let s1 = self.ple_prev1;
                let s2 = self.ple_prev2;
                self.ple_prev2 = self.ple_prev1;
                self.ple_prev1 = s0;
                let p = self.pos;
                self.pos += 1;
                (s0, s1, s2, p, self.d_step_meta.ptr)
            } else {
                let st = &mut self.extra_slots[sl - 1];
                let s0 = tok as i64;
                let s1 = st.ple_prev1;
                let s2 = st.ple_prev2;
                st.ple_prev2 = st.ple_prev1;
                st.ple_prev1 = s0;
                let p = st.pos;
                st.pos += 1;
                (s0, s1, s2, p, st.d_step_meta.ptr)
            };
            if cur_pos >= self.max_ctx {
                return Err(format!(
                    "slot {sl} pos {cur_pos} >= max_ctx {}",
                    self.max_ctx
                ));
            }
            meta_ptrs[i] = mptr;
            let meta = [tok as i32, cur_pos as i32];
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyHtoD_v2)(mptr, meta.as_ptr().cast(), 8),
                    "cuMemcpyHtoD(slot_meta)",
                )?;
            }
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
                let key = &self.layers[1].ple.as_ref().unwrap().shard_keys[shard_idx];
                let tv = self
                    .sharded
                    .get(key)
                    .ok_or_else(|| format!("missing {key}"))?;
                if tv.dtype == "F8_E4M3" {
                    let row_u8 = &tv.data[row_idx * 128..(row_idx + 1) * 128];
                    for j in 0..128 {
                        dst[h * 128 + j] = fp8_lut[row_u8[j] as usize];
                    }
                } else {
                    let row_u16 = &tv.as_u16_slice()[row_idx * 128..(row_idx + 1) * 128];
                    for j in 0..128 {
                        dst[h * 128 + j] = f32::from_bits((row_u16[j] as u32) << 16);
                    }
                }
            }
        }

        let pf = self.pf_scratch.as_ref().ok_or("init_slots not called")?;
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

        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyHtoD_v2)(pf_ple_emb, ple_host.as_ptr().cast(), c * Q4_D * 4),
                "cuMemcpyHtoD(c4_ple_emb)",
            )?;
        }

        // 2. Embed each slot into pf_hc[s, 8192]
        for (s, &mptr) in meta_ptrs.iter().enumerate().take(c) {
            let mut emb = self.embed_tokens.dev_ptr();
            let mut meta = mptr;
            let mut out = pf_hc + (s * Q4_HC_D * 4) as u64;
            let mut args: [*mut c_void; 3] = [
                (&mut emb as *mut CUdeviceptr).cast(),
                (&mut meta as *mut CUdeviceptr).cast(),
                (&mut out as *mut CUdeviceptr).cast(),
            ];
            self.launch(self.fns.embed_hc4, (Q4_D / 256) as u32, 1, 256, &mut args)?;
        }

        let run_hc_c4 = |hc: &HyperConnGpu, fold_branch: bool| -> Result<(), String> {
            for s in 0..c {
                let mut st = pf_hc + (s * Q4_HC_D * 4) as u64;
                let mut br = if fold_branch {
                    pf_branch + (s * Q4_D * 4) as u64
                } else {
                    0
                };
                let mut ij = if fold_branch {
                    pf_hc_inj + (s * 4 * 4) as u64
                } else {
                    0
                };
                let mut gm = hc.hc_norm.ptr;
                let mut dst = pf_hc_norm + (s * Q4_HC_D * 4) as u64;
                let mut zc = self.zero_centered;
                let mut a: [*mut c_void; 6] = [
                    (&mut st as *mut CUdeviceptr).cast(),
                    (&mut br as *mut CUdeviceptr).cast(),
                    (&mut ij as *mut CUdeviceptr).cast(),
                    (&mut gm as *mut CUdeviceptr).cast(),
                    (&mut dst as *mut CUdeviceptr).cast(),
                    (&mut zc as *mut i32).cast(),
                ];
                self.launch(self.fns.hc_norm4, 4, 1, 256, &mut a)?;
            }
            match (&hc.mix_down, &hc.mix_up) {
                (DenseWeight::Bf16(md_buf), DenseWeight::Bf16(mu_buf)) => {
                    self.gemv_c4(
                        md_buf.ptr,
                        pf_hc_norm,
                        pf_hc_low,
                        Q4_HC_LOW as i32,
                        Q4_HC_D as i32,
                        c_i32,
                        1,
                    )?;
                    self.gemv_c4(
                        mu_buf.ptr,
                        pf_hc_low,
                        pf_hc_up,
                        Q4_HC_D as i32,
                        Q4_HC_LOW as i32,
                        c_i32,
                        2,
                    )?;
                    if let Some(inj_w) = &hc.block_inj {
                        self.gemv_c4(
                            inj_w.ptr,
                            pf_hc_norm,
                            pf_hc_inj,
                            4,
                            Q4_HC_D as i32,
                            c_i32,
                            0,
                        )?;
                    }
                    for s in 0..c {
                        let mut hn = pf_hc_norm + (s * Q4_HC_D * 4) as u64;
                        let mut up = pf_hc_up + (s * Q4_HC_D * 4) as u64;
                        let mut out = pf_x + (s * Q4_D * 4) as u64;
                        let mut a: [*mut c_void; 3] = [
                            (&mut hn as *mut CUdeviceptr).cast(),
                            (&mut up as *mut CUdeviceptr).cast(),
                            (&mut out as *mut CUdeviceptr).cast(),
                        ];
                        self.launch(self.fns.hc_mix4, (Q4_D / 256) as u32, 1, 256, &mut a)?;
                    }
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
            Ok(())
        };

        let max_tile_slots = (c * Q4_TOP_K).min(Q4_EXP) as u32;
        let mut gi = 0usize;
        let mut qi = 0usize;
        for l in 0..Q4_LAYERS {
            run_hc_c4(&self.layers[l].attn_hc, l > 0)?;
            if let Some(df2) = &self.dflash2 {
                df2.maybe_record_layer_tap(l, false, pf_hc, pf_hc_norm, pf_x, 0, c)?;
            }

            // Layer 1 PLE
            if let Some(ple) = &self.layers[l].ple {
                self.gemv_c4(
                    ple.key_proj.ptr,
                    pf_ple_emb,
                    pf_ple_key,
                    Q4_HC_D as i32,
                    Q4_D as i32,
                    c_i32,
                    0,
                )?;
                self.gemv_c4(
                    ple.value_proj.ptr,
                    pf_ple_emb,
                    pf_ple_val,
                    Q4_D as i32,
                    Q4_D as i32,
                    c_i32,
                    0,
                )?;
                for (s, &mptr) in meta_ptrs.iter().enumerate().take(c) {
                    let sl = slots[s];
                    let mut hc = pf_hc + (s * Q4_HC_D * 4) as u64;
                    let mut kr = pf_ple_key + (s * Q4_HC_D * 4) as u64;
                    let mut vr = pf_ple_val + (s * Q4_D * 4) as u64;
                    let mut nk = ple.norm_key.ptr;
                    let mut nq = ple.norm_query.ptr;
                    let mut nc = ple.norm_conv.ptr;
                    let mut cw = ple.conv_w.ptr;
                    let mut ch = if sl == 0 {
                        ple.conv_hist4.ptr
                    } else {
                        self.extra_slots[sl - 1].ple_conv_hist4.ptr
                    };
                    let mut sm = mptr;
                    let mut zc = self.zero_centered;
                    let mut a: [*mut c_void; 10] = [
                        (&mut hc as *mut CUdeviceptr).cast(),
                        (&mut kr as *mut CUdeviceptr).cast(),
                        (&mut vr as *mut CUdeviceptr).cast(),
                        (&mut nk as *mut CUdeviceptr).cast(),
                        (&mut nq as *mut CUdeviceptr).cast(),
                        (&mut nc as *mut CUdeviceptr).cast(),
                        (&mut cw as *mut CUdeviceptr).cast(),
                        (&mut ch as *mut CUdeviceptr).cast(),
                        (&mut sm as *mut CUdeviceptr).cast(),
                        (&mut zc as *mut i32).cast(),
                    ];
                    self.launch(self.fns.ple_gate_conv, 4, 1, 256, &mut a)?;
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
                    conv_state,
                    ssm_state,
                } => {
                    self.gemv_dense_c4(in_proj_qkv, pf_x, pf_qkv, 8192, Q4_D as i32, c_i32, 0)?;
                    self.gemv_dense_c4(in_proj_z, pf_x, pf_z, 4096, Q4_D as i32, c_i32, 0)?;
                    self.gemv_c4(in_proj_a.ptr, pf_x, pf_a, 32, Q4_D as i32, c_i32, 0)?;
                    self.gemv_c4(in_proj_b.ptr, pf_x, pf_b, 32, Q4_D as i32, c_i32, 0)?;
                    for (s, &mptr) in meta_ptrs.iter().enumerate().take(c) {
                        let sl = slots[s];
                        let mut qkv = pf_qkv + (s * 8192 * 4) as u64;
                        let mut z = pf_z + (s * 4096 * 4) as u64;
                        let mut a = pf_a + (s * 32 * 4) as u64;
                        let mut b = pf_b + (s * 32 * 4) as u64;
                        let mut cw = conv_w.ptr;
                        let mut al = a_log.ptr;
                        let mut db = dt_bias.ptr;
                        let mut nw = norm_w.ptr;
                        let mut cs = if sl == 0 {
                            conv_state.ptr
                        } else {
                            self.extra_slots[sl - 1].gdn_conv[gi].ptr
                        };
                        let mut ss = if sl == 0 {
                            ssm_state.ptr
                        } else {
                            self.extra_slots[sl - 1].gdn_ssm[gi].ptr
                        };
                        let mut out = pf_attn_out + (s * 4096 * 4) as u64;
                        let mut sm = mptr;
                        let mut oq_null: CUdeviceptr = 0;
                        let mut osc_null: CUdeviceptr = 0;
                        let mut args: [*mut c_void; 14] = [
                            (&mut qkv as *mut CUdeviceptr).cast(),
                            (&mut z as *mut CUdeviceptr).cast(),
                            (&mut a as *mut CUdeviceptr).cast(),
                            (&mut b as *mut CUdeviceptr).cast(),
                            (&mut cw as *mut CUdeviceptr).cast(),
                            (&mut al as *mut CUdeviceptr).cast(),
                            (&mut db as *mut CUdeviceptr).cast(),
                            (&mut nw as *mut CUdeviceptr).cast(),
                            (&mut cs as *mut CUdeviceptr).cast(),
                            (&mut ss as *mut CUdeviceptr).cast(),
                            (&mut out as *mut CUdeviceptr).cast(),
                            (&mut sm as *mut CUdeviceptr).cast(),
                            (&mut oq_null as *mut CUdeviceptr).cast(),
                            (&mut osc_null as *mut CUdeviceptr).cast(),
                        ];
                        self.launch(self.fns.gdn_decode_step, 32, 1, 256, &mut args)?;
                    }
                    self.gemv_dense_c4(
                        out_proj,
                        pf_attn_out,
                        pf_branch,
                        Q4_D as i32,
                        4096,
                        c_i32,
                        0,
                    )?;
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
                    self.gemv_dense_c4(q_proj, pf_x, pf_qkv, 8192, Q4_D as i32, c_i32, 0)?;
                    self.gemv_dense_c4(k_proj, pf_x, pf_k_tmp, 512, Q4_D as i32, c_i32, 0)?;
                    self.gemv_dense_c4(v_proj, pf_x, pf_v_tmp, 512, Q4_D as i32, c_i32, 0)?;
                    let pf_idx_c4 = pf_z; // [C, 640] f32 inside dead [B, 4096] f32!
                    if let Some(idx_proj) = index_qk_proj {
                        self.gemv_dense_c4(idx_proj, pf_x, pf_idx_c4, 640, Q4_D as i32, c_i32, 0)?;
                    }
                    for (s, &mptr) in meta_ptrs.iter().enumerate().take(c) {
                        let sl = slots[s];
                        let mut qp = pf_qkv + (s * 8192 * 4) as u64;
                        let mut kp = pf_k_tmp + (s * 512 * 4) as u64;
                        let mut vp = pf_v_tmp + (s * 512 * 4) as u64;
                        let mut qn = q_norm.ptr;
                        let mut kn = k_norm.ptr;
                        let mut ifr = self.inv_freq32.ptr;
                        let mut qo = pf_q_rot + (s * 4096 * 4) as u64;
                        let mut qg = pf_q_gate + (s * 4096 * 4) as u64;
                        let mut kc = if sl == 0 {
                            k_cache.ptr
                        } else {
                            self.extra_slots[sl - 1].qsa_k[qi].ptr
                        };
                        let mut vc = if sl == 0 {
                            v_cache.ptr
                        } else {
                            self.extra_slots[sl - 1].qsa_v[qi].ptr
                        };
                        let mut ks = if sl == 0 {
                            k_scales.as_ref().map(|b| b.ptr).unwrap_or(0)
                        } else {
                            self.extra_slots[sl - 1].qsa_ks[qi]
                                .as_ref()
                                .map(|b| b.ptr)
                                .unwrap_or(0)
                        };
                        let mut vs = if sl == 0 {
                            v_scales.as_ref().map(|b| b.ptr).unwrap_or(0)
                        } else {
                            self.extra_slots[sl - 1].qsa_vs[qi]
                                .as_ref()
                                .map(|b| b.ptr)
                                .unwrap_or(0)
                        };
                        let mut sm = mptr;
                        let mut ki8 = if self.kv_int8 { 1i32 } else { 0i32 };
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
                            (&mut kc as *mut CUdeviceptr).cast(),
                            (&mut vc as *mut CUdeviceptr).cast(),
                            (&mut ks as *mut CUdeviceptr).cast(),
                            (&mut vs as *mut CUdeviceptr).cast(),
                            (&mut sm as *mut CUdeviceptr).cast(),
                            (&mut ki8 as *mut i32).cast(),
                            (&mut zc as *mut i32).cast(),
                        ];
                        self.launch(self.fns.qsa_norm_rope_kv_write, 18, 1, 256, &mut args)?;
                        let mut sel_ptr: CUdeviceptr = 0;
                        if let (Some(_), Some(iqn), Some(ikn)) =
                            (index_qk_proj, idx_q_norm, idx_k_norm)
                        {
                            let mut ip = pf_idx_c4 + (s * 640 * 4) as u64;
                            let mut qnw = iqn.ptr;
                            let mut knw = ikn.ptr;
                            let mut iqo = self.d_idx_q.ptr;
                            let mut irk = if sl == 0 {
                                idx_raw_k_ring.ptr
                            } else {
                                self.extra_slots[sl - 1].qsa_idx_ring[qi].ptr
                            };
                            let mut ibk = if sl == 0 {
                                idx_block_k.ptr
                            } else {
                                self.extra_slots[sl - 1].qsa_idx_blk[qi].ptr
                            };
                            let mut ia: [*mut c_void; 9] = [
                                (&mut ip as *mut CUdeviceptr).cast(),
                                (&mut qnw as *mut CUdeviceptr).cast(),
                                (&mut knw as *mut CUdeviceptr).cast(),
                                (&mut ifr as *mut CUdeviceptr).cast(),
                                (&mut sm as *mut CUdeviceptr).cast(),
                                (&mut zc as *mut i32).cast(),
                                (&mut iqo as *mut CUdeviceptr).cast(),
                                (&mut irk as *mut CUdeviceptr).cast(),
                                (&mut ibk as *mut CUdeviceptr).cast(),
                            ];
                            self.launch(self.fns.qsa_idx_prep_decode, 5, 1, 128, &mut ia)?;
                            let max_blocks = (self.max_ctx >> 2) + 16;
                            let score_ctas = (max_blocks.div_ceil(8)).min(256) as u32;
                            let mut isc = self.d_idx_scores.ptr;
                            let mut sa: [*mut c_void; 4] = [
                                (&mut iqo as *mut CUdeviceptr).cast(),
                                (&mut ibk as *mut CUdeviceptr).cast(),
                                (&mut sm as *mut CUdeviceptr).cast(),
                                (&mut isc as *mut CUdeviceptr).cast(),
                            ];
                            self.launch(
                                self.fns.qsa_score_blocks_decode,
                                score_ctas,
                                1,
                                256,
                                &mut sa,
                            )?;
                            let mut sp_zero = 0i32;
                            let mut mstride = max_blocks as i32;
                            let mut sb = self.d_sel_blocks.ptr;
                            let mut ra: [*mut c_void; 5] = [
                                (&mut isc as *mut CUdeviceptr).cast(),
                                (&mut sm as *mut CUdeviceptr).cast(),
                                (&mut sp_zero as *mut i32).cast(),
                                (&mut mstride as *mut i32).cast(),
                                (&mut sb as *mut CUdeviceptr).cast(),
                            ];
                            self.launch(self.fns.qsa_select_top512_radix, 1, 1, 256, &mut ra)?;
                            sel_ptr = self.d_sel_blocks.ptr;
                        }
                        let mut so = self.d_qsa_split_out.ptr;
                        let mut sml = self.d_qsa_split_ml.ptr;
                        let mut a2: [*mut c_void; 10] = [
                            (&mut qo as *mut CUdeviceptr).cast(),
                            (&mut kc as *mut CUdeviceptr).cast(),
                            (&mut vc as *mut CUdeviceptr).cast(),
                            (&mut ks as *mut CUdeviceptr).cast(),
                            (&mut vs as *mut CUdeviceptr).cast(),
                            (&mut so as *mut CUdeviceptr).cast(),
                            (&mut sml as *mut CUdeviceptr).cast(),
                            (&mut sm as *mut CUdeviceptr).cast(),
                            (&mut ki8 as *mut i32).cast(),
                            (&mut sel_ptr as *mut CUdeviceptr).cast(),
                        ];
                        self.launch(self.fns.qsa_attn_decode, 2, 32, 256, &mut a2)?;
                        let mut out = pf_attn_out + (s * 4096 * 4) as u64;
                        let mut oq_null: CUdeviceptr = 0;
                        let mut osc_null: CUdeviceptr = 0;
                        let mut a3: [*mut c_void; 6] = [
                            (&mut so as *mut CUdeviceptr).cast(),
                            (&mut sml as *mut CUdeviceptr).cast(),
                            (&mut qg as *mut CUdeviceptr).cast(),
                            (&mut out as *mut CUdeviceptr).cast(),
                            (&mut oq_null as *mut CUdeviceptr).cast(),
                            (&mut osc_null as *mut CUdeviceptr).cast(),
                        ];
                        self.launch(self.fns.qsa_attn_reduce, 16, 1, 256, &mut a3)?;
                    }
                    self.gemv_dense_c4(
                        o_proj,
                        pf_attn_out,
                        pf_branch,
                        Q4_D as i32,
                        4096,
                        c_i32,
                        0,
                    )?;
                    qi += 1;
                }
            }

            // MLP HC + Router + Shared Expert + Grouped `0-ULP` MoE across `c` slots
            run_hc_c4(&self.layers[l].mlp_hc, true)?;
            if let Some(df2) = &self.dflash2 {
                df2.maybe_record_layer_tap(l, true, pf_hc, pf_hc_norm, pf_x, 0, c)?;
            }
            let layer = &self.layers[l];
            self.gemv_c4(
                layer.router_gate.ptr,
                pf_x,
                pf_router_logits,
                Q4_EXP as i32,
                Q4_D as i32,
                c_i32,
                0,
            )?;
            self.gemv_dense_c4(
                &layer.shared_gate_proj,
                pf_x,
                pf_sh_g,
                Q4_MOE_FF as i32,
                Q4_D as i32,
                c_i32,
                0,
            )?;
            self.gemv_dense_c4(
                &layer.shared_up_proj,
                pf_x,
                pf_sh_u,
                Q4_MOE_FF as i32,
                Q4_D as i32,
                c_i32,
                0,
            )?;
            self.gemv_c4(
                layer.shared_gate.ptr,
                pf_x,
                pf_sh_gate,
                1,
                Q4_D as i32,
                c_i32,
                0,
            )?;
            {
                let mut rl = pf_router_logits;
                let mut ids = pf_top8_ids;
                let mut ws = pf_top8_w;
                let mut ar: [*mut c_void; 3] = [
                    (&mut rl as *mut CUdeviceptr).cast(),
                    (&mut ids as *mut CUdeviceptr).cast(),
                    (&mut ws as *mut CUdeviceptr).cast(),
                ];
                self.launch(self.fns.pf_moe_router_top8, c as u32, 1, 256, &mut ar)?;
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
            self.gemv_dense_c4(
                &layer.shared_down_proj,
                pf_sh_mid,
                pf_sh_out,
                Q4_D as i32,
                Q4_MOE_FF as i32,
                c_i32,
                0,
            )?;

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
                            max_tile_slots.min(44),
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
                            (Q4_D / 16) as u32,
                            max_tile_slots.min(44),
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
                        self.launch(
                            self.fns.vf_moe_reduce8_shared,
                            (Q4_D / 256) as u32,
                            c as u32,
                            256,
                            &mut a3,
                        )?;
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
                        self.launch(self.fns.pf_moe_group_sort, 1, 1, 256, &mut ags)?;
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
                        self.launch(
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
                        self.launch(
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
                        self.launch(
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
                        self.launch(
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

        // 3. Final HC + Weight-sharing LM Head + Batched Argmax + DFlash2 per-slot tap commit!
        run_hc_c4(&self.final_hc, true)?;
        self.gemv_dense_c4(
            &self.lm_head,
            pf_x,
            logits_c4,
            Q4_VOCAB as i32,
            Q4_D as i32,
            c_i32,
            0,
        )?;
        self.mask_think_open_if_forbidden(logits_c4, c)?;
        {
            let mut lg = logits_c4;
            let mut out = argmax_c4;
            let mut a: [*mut c_void; 2] = [
                (&mut lg as *mut CUdeviceptr).cast(),
                (&mut out as *mut CUdeviceptr).cast(),
            ];
            self.launch(self.fns.argmax_vocab, 1, c as u32, 256, &mut a)?;
        }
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
        let mut next_toks = [0i32; 4];
        self.ctx.sync_compute()?;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoH_v2)(next_toks.as_mut_ptr().cast(), argmax_c4, c * 4),
                "cuMemcpyDtoH(c4_argmax)",
            )?;
        }
        Ok(next_toks[..c].iter().map(|&t| t as u32).collect())
    }
}
