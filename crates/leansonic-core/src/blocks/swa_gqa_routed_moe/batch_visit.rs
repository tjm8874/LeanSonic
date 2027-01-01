//! Inkling-2 GPU batched layer visit execution (enqueue_batch_visit).

use super::*;

impl Inkling2GpuEngine {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn enqueue_batch_visit(
        &self,
        stream: CUstream,
        il: usize,
        slot_idx: usize,
        b_len: usize,
        n_blocks: &mut usize,
        msg_base_ptr: CUdeviceptr,
        record_seq: bool,
        spilled_schedule: &[usize],
        spilled_cursor: &mut usize,
    ) -> Result<(), String> {
        let l = &self.layers[il];
        let st = &self.slots[slot_idx];
        let b_u32 = b_len as u32;
        let (conv, conv_save, channels_per_block) = match self
            .fns
            .short_conv4_tiled
            .filter(|_| crate::generated_low_ir::ink2_conv_tiled_mode_1208_ir(b_len as u64))
        {
            Some((plain, save)) => (plain, Some(save), 32),
            None => (self.fns.short_conv4_b, self.fns.short_conv4_save_b, 256),
        };
        let kv_conv_grid = (1024 / channels_per_block, 1);
        let hidden_conv_grid = (D as u32 / channels_per_block, 1);
        let b_i32 = b_len as i32;
        let bd_floats = b_len * D;
        let bd_bytes = (bd_floats * 4) as u64;
        let has_msgs = crate::generated_low_ir::ink2_flag_set_1208_ir(msg_base_ptr);
        let distinct_k_v = crate::generated_low_ir::ink2_distinct_kv_1208_ir(l.global, has_msgs);
        let norm_count: u32 = crate::generated_low_ir::ink2_norm_count_1208_ir(distinct_k_v) as u32;
        let slot_seq_base = if record_seq {
            self.d_conv_seq.ptr + (slot_idx * CONV_SEQ_SLOT_FLOATS * 4) as u64
        } else {
            0
        };

        // 1–3. Batched Attention inputs `[xq, xk, xv]` + optional Loop Controller + `RMSNorm + Q8_64 / Q8_16_2T`!
        let memt_active_visit =
            l.global && self.memt.as_ref().is_some_and(|m| m.mode != MemTMode::Off);
        let use_attn_q8_16 = crate::generated_low_ir::ink2_attn_q816_spec_ok_1208_ir(
            self.attn_q8_16
                && l.wo_q8.q16.is_some()
                && !crate::generated_low_ir::ink2_is_ms_active_1208_ir(self.ms_rows.get()),
            b_len as u64,
        );
        if !crate::generated_low_ir::ink2_flag_set_1208_ir(msg_base_ptr) {
            if let Some(ref aq) = l.attn_query {
                let n_q: u32 = crate::generated_low_ir::ink2_num_queries_1208_ir(l.global) as u32;
                let fused_dm_fn = if memt_active_visit {
                    None
                } else if use_attn_q8_16 {
                    self.fns.depth_mix_rmsnorm_quant_q8_16_2t_b
                } else {
                    self.fns.depth_mix_rmsnorm_quant_q8_64_b
                };
                if let Some(f_fused) = fused_dm_fn {
                    let mut pb = self.prefill.d_b_blocks.ptr;
                    let mut nb = *n_blocks as i32;
                    let mut sb = b_i32;
                    let mut bo = 0i32;
                    let mut bout = b_i32;
                    let mut pc = self.prefill.d_b_cur.ptr;
                    let mut ac = 1i32;
                    let mut pq = aq.ptr;
                    let mut pg = l.norms_packed.ptr;
                    let mut pq8 = self.prefill.d_b_act_codes.ptr;
                    let mut psc = self.prefill.d_b_act_scales.ptr;
                    let mut args: [*mut c_void; 11] = [
                        (&mut pb as *mut _) as *mut c_void,
                        (&mut nb as *mut _) as *mut c_void,
                        (&mut sb as *mut _) as *mut c_void,
                        (&mut bo as *mut _) as *mut c_void,
                        (&mut bout as *mut _) as *mut c_void,
                        (&mut pc as *mut _) as *mut c_void,
                        (&mut ac as *mut _) as *mut c_void,
                        (&mut pq as *mut _) as *mut c_void,
                        (&mut pg as *mut _) as *mut c_void,
                        (&mut pq8 as *mut _) as *mut c_void,
                        (&mut psc as *mut _) as *mut c_void,
                    ];
                    self.launch(stream, f_fused, (n_q, b_u32), 256, &mut args)?;
                } else {
                    let mut pb = self.prefill.d_b_blocks.ptr;
                    let mut nb = *n_blocks as i32;
                    let mut sb = b_i32;
                    let mut bo = 0i32;
                    let mut bout = b_i32;
                    let mut pc = self.prefill.d_b_cur.ptr;
                    let mut ac = 1i32;
                    let mut pq = aq.ptr;
                    let mut pout = self.prefill.layer_workspace.attn_x_in;
                    let mut b3 = 0i32;
                    let mut args: [*mut c_void; 10] = [
                        (&mut pb as *mut _) as *mut c_void,
                        (&mut nb as *mut _) as *mut c_void,
                        (&mut sb as *mut _) as *mut c_void,
                        (&mut bo as *mut _) as *mut c_void,
                        (&mut bout as *mut _) as *mut c_void,
                        (&mut pc as *mut _) as *mut c_void,
                        (&mut ac as *mut _) as *mut c_void,
                        (&mut pq as *mut _) as *mut c_void,
                        (&mut pout as *mut _) as *mut c_void,
                        (&mut b3 as *mut _) as *mut c_void,
                    ];
                    if crate::generated_low_ir::ink2_multi_q_1208_ir(n_q as u64) {
                        if let Some(f_dm_m) = self.fns.depth_mix_multi_b {
                            let mut nqi = n_q as i32;
                            let mut m_args: [*mut c_void; 11] = [
                                (&mut pb as *mut _) as *mut c_void,
                                (&mut nb as *mut _) as *mut c_void,
                                (&mut sb as *mut _) as *mut c_void,
                                (&mut bo as *mut _) as *mut c_void,
                                (&mut bout as *mut _) as *mut c_void,
                                (&mut pc as *mut _) as *mut c_void,
                                (&mut ac as *mut _) as *mut c_void,
                                (&mut pq as *mut _) as *mut c_void,
                                (&mut pout as *mut _) as *mut c_void,
                                (&mut b3 as *mut _) as *mut c_void,
                                (&mut nqi as *mut _) as *mut c_void,
                            ];
                            self.launch(stream, f_dm_m, (1, b_u32), 256, &mut m_args)?;
                        } else {
                            self.launch(
                                stream,
                                self.fns.depth_mix_b,
                                (n_q, b_u32),
                                256,
                                &mut args,
                            )?;
                        }
                    } else {
                        self.launch(stream, self.fns.depth_mix_b, (n_q, b_u32), 256, &mut args)?;
                    }
                    if use_attn_q8_16 {
                        self.enqueue_rmsnorm_quant_q8_16_2t_b(
                            stream,
                            self.prefill.layer_workspace.attn_x_in,
                            l.norms_packed.ptr,
                            self.prefill.d_b_act_codes.ptr,
                            self.prefill.d_b_act_scales.ptr,
                            norm_count,
                            b_len,
                            false,
                        )?;
                    } else {
                        self.enqueue_rmsnorm_quant_q8_64_b(
                            stream,
                            self.prefill.layer_workspace.attn_x_in,
                            l.norms_packed.ptr,
                            norm_count,
                            b_len,
                        )?;
                    }
                }
            } else {
                // Layer 0 (`il == 0`): `!l.global && !has_msgs`, quantize `d_b_cur` directly (`0` `copy_d` launches!)
                debug_assert!(!distinct_k_v);
                if use_attn_q8_16 {
                    self.enqueue_rmsnorm_quant_q8_16_2t_b(
                        stream,
                        self.prefill.d_b_cur.ptr,
                        l.norms_packed.ptr,
                        self.prefill.d_b_act_codes.ptr,
                        self.prefill.d_b_act_scales.ptr,
                        1,
                        b_len,
                        false,
                    )?;
                } else {
                    self.enqueue_rmsnorm_quant_q8_64_b(
                        stream,
                        self.prefill.d_b_cur.ptr,
                        l.norms_packed.ptr,
                        1,
                        b_len,
                    )?;
                }
            }
        } else {
            let aq = l.attn_query.as_ref().unwrap();
            let n_q: u32 = crate::generated_low_ir::ink2_num_queries_1208_ir(
                crate::generated_low_ir::ink2_is_global_layer_1208_ir(il as u64),
            ) as u32;
            let mut pb = self.prefill.d_b_blocks.ptr;
            let mut nb = *n_blocks as i32;
            let mut sb = b_i32;
            let mut bo = 0i32;
            let mut bout = b_i32;
            let mut pc = self.prefill.d_b_cur.ptr;
            let mut ac = 1i32;
            let mut pq = aq.ptr;
            let mut pout = self.prefill.layer_workspace.attn_x_in;
            let mut b3 = i32::from(!l.global);
            let mut args: [*mut c_void; 10] = [
                (&mut pb as *mut _) as *mut c_void,
                (&mut nb as *mut _) as *mut c_void,
                (&mut sb as *mut _) as *mut c_void,
                (&mut bo as *mut _) as *mut c_void,
                (&mut bout as *mut _) as *mut c_void,
                (&mut pc as *mut _) as *mut c_void,
                (&mut ac as *mut _) as *mut c_void,
                (&mut pq as *mut _) as *mut c_void,
                (&mut pout as *mut _) as *mut c_void,
                (&mut b3 as *mut _) as *mut c_void,
            ];
            let mut norm_bf16_ready = false;
            if let (true, Some(f_fused)) = (
                !record_seq
                    && self.tc_bf16
                    && self.tc_rows(b_len)
                    && self.fns.bf16_tc_gemm_b.is_some(),
                self.fns.depth_mix_multi_ctrl_norm_bf16_b,
            ) {
                let mut nqi = n_q as i32;
                let mut pmsg = msg_base_ptr;
                let mut pbf16 = self.prefill.layer_workspace.pair_output.ptr
                    + (self.prefill.capacity * (D + N_EXP) * 4) as u64;
                let mut f_args: [*mut c_void; 13] = [
                    (&mut pb as *mut _) as *mut c_void,
                    (&mut nb as *mut _) as *mut c_void,
                    (&mut sb as *mut _) as *mut c_void,
                    (&mut bo as *mut _) as *mut c_void,
                    (&mut bout as *mut _) as *mut c_void,
                    (&mut pc as *mut _) as *mut c_void,
                    (&mut ac as *mut _) as *mut c_void,
                    (&mut pq as *mut _) as *mut c_void,
                    (&mut pout as *mut _) as *mut c_void,
                    (&mut b3 as *mut _) as *mut c_void,
                    (&mut nqi as *mut _) as *mut c_void,
                    (&mut pmsg as *mut _) as *mut c_void,
                    (&mut pbf16 as *mut _) as *mut c_void,
                ];
                self.launch(stream, f_fused, (1, b_u32), 256, &mut f_args)?;
                norm_bf16_ready = true;
            } else if crate::generated_low_ir::ink2_multi_q_1208_ir(n_q as u64) || !record_seq {
                if let Some(f_dm_m) = self.fns.depth_mix_multi_b {
                    let mut nqi = n_q as i32;
                    let mut m_args: [*mut c_void; 11] = [
                        (&mut pb as *mut _) as *mut c_void,
                        (&mut nb as *mut _) as *mut c_void,
                        (&mut sb as *mut _) as *mut c_void,
                        (&mut bo as *mut _) as *mut c_void,
                        (&mut bout as *mut _) as *mut c_void,
                        (&mut pc as *mut _) as *mut c_void,
                        (&mut ac as *mut _) as *mut c_void,
                        (&mut pq as *mut _) as *mut c_void,
                        (&mut pout as *mut _) as *mut c_void,
                        (&mut b3 as *mut _) as *mut c_void,
                        (&mut nqi as *mut _) as *mut c_void,
                    ];
                    self.launch(stream, f_dm_m, (1, b_u32), 256, &mut m_args)?;
                } else {
                    self.launch(stream, self.fns.depth_mix_b, (n_q, b_u32), 256, &mut args)?;
                }
            } else {
                self.launch(stream, self.fns.depth_mix_b, (n_q, b_u32), 256, &mut args)?;
            }
            self.enqueue_ctrl_n_b_inner(
                stream,
                self.prefill.layer_workspace.attn_x_in,
                msg_base_ptr,
                l.ctrl3.as_ref().unwrap(),
                3,
                b_len,
                norm_bf16_ready,
            )?;
            if use_attn_q8_16 {
                self.enqueue_rmsnorm_quant_q8_16_2t_b(
                    stream,
                    self.prefill.layer_workspace.attn_x_in,
                    l.norms_packed.ptr,
                    self.prefill.d_b_act_codes.ptr,
                    self.prefill.d_b_act_scales.ptr,
                    norm_count,
                    b_len,
                    false,
                )?;
            } else {
                self.enqueue_rmsnorm_quant_q8_64_b(
                    stream,
                    self.prefill.layer_workspace.attn_x_in,
                    l.norms_packed.ptr,
                    norm_count,
                    b_len,
                )?;
            }
        }

        // Optional MemT Persistent Memory pre-attention hook (8 Global Attention visits only;
        // 0-ULP no-op when `self.memt` is `None` or `MemTMode::Off`).
        let memt_read_active = if crate::generated_low_ir::ink2_is_global_layer_1208_ir(il as u64) {
            if let (Some(memt), Some(m_idx)) =
                (self.memt.as_ref(), memt_slot_for_engine_slot(slot_idx))
            {
                if memt.mode != MemTMode::Off {
                    memt.run_pre_attention(
                        stream,
                        m_idx,
                        self.prefill.layer_workspace.attn_x_in,
                        l.norms_packed.ptr,
                        b_len,
                    )?;
                }
                memt.reads_active()
            } else {
                false
            }
        } else {
            false
        };

        let k_raw_ptr: CUdeviceptr;
        let k_in_stride: i32;
        let v_raw_ptr: CUdeviceptr;
        let v_in_stride: i32;

        if use_attn_q8_16 {
            if !crate::generated_low_ir::ink2_distinct_kv_1208_ir(l.global, has_msgs) {
                self.enqueue_q8_16_2t_gemm_slice_at(
                    stream,
                    &l.wq_all_q8,
                    0,
                    SWA_ALL_ROWS as i32,
                    0,
                    b_len,
                    self.prefill.d_b_act_codes.ptr,
                    self.prefill.d_b_act_scales.ptr,
                    self.prefill.layer_workspace.qrgs,
                    SWA_ALL_ROWS as i32,
                    false,
                )?;
                k_raw_ptr = self.prefill.layer_workspace.qrgs + (SWA_K_OFFSET as u64) * 4;
                k_in_stride = SWA_ALL_ROWS as i32;
                v_raw_ptr = self.prefill.layer_workspace.qrgs + (SWA_V_OFFSET as u64) * 4;
                v_in_stride = SWA_ALL_ROWS as i32;
            } else {
                let kv_rows = crate::generated_low_ir::ink2_kv_rows_1208_ir(l.global) as i32;
                self.enqueue_q8_16_2t_qkv3(
                    stream,
                    l,
                    self.prefill.d_b_act_codes.ptr,
                    self.prefill.d_b_act_scales.ptr,
                    self.prefill.layer_workspace.qrgs,
                    self.prefill.layer_workspace.k_raw,
                    self.prefill.layer_workspace.v_raw,
                    b_len,
                    false,
                )?;
                k_raw_ptr = self.prefill.layer_workspace.k_raw;
                k_in_stride = kv_rows;
                v_raw_ptr = self.prefill.layer_workspace.v_raw;
                v_in_stride = kv_rows;
            }
        } else if !crate::generated_low_ir::ink2_distinct_kv_1208_ir(l.global, has_msgs) {
            self.enqueue_q8_gemm_slice_at(
                stream,
                &l.wq_all_q8,
                0,
                SWA_ALL_ROWS as i32,
                0,
                b_len,
                self.prefill.layer_workspace.qrgs,
                SWA_ALL_ROWS as i32,
                0.0,
            )?;
            k_raw_ptr = self.prefill.layer_workspace.qrgs + (SWA_K_OFFSET as u64) * 4;
            k_in_stride = SWA_ALL_ROWS as i32;
            v_raw_ptr = self.prefill.layer_workspace.qrgs + (SWA_V_OFFSET as u64) * 4;
            v_in_stride = SWA_ALL_ROWS as i32;
        } else {
            let (wk_ref, wk_off, wv_ref, wv_off, kv_rows) =
                if crate::generated_low_ir::ink2_is_global_layer_1208_ir(il as u64) {
                    (
                        l.wk_glob_q8.as_ref().unwrap(),
                        0usize,
                        l.wv_glob_q8.as_ref().unwrap(),
                        0usize,
                        1056i32,
                    )
                } else {
                    (
                        &l.wq_all_q8,
                        SWA_K_OFFSET,
                        &l.wq_all_q8,
                        SWA_V_OFFSET,
                        1024i32,
                    )
                };
            if let (true, Some(f_qkv3_tc)) = (
                self.tc_q8 && self.tc_rows(b_len),
                self.fns.q8_tc_qkv3_gemm_b,
            ) {
                let mut pwq = l.wq_all_q8.codes.ptr;
                let mut pwqs = l.wq_all_q8.scales64.ptr;
                let mut pwk = wk_ref.codes.ptr + (wk_off * D) as u64;
                let mut pwks = wk_ref.scales64.ptr + (wk_off * (D / 64) * 4) as u64;
                let mut pwv = wv_ref.codes.ptr + (wv_off * D) as u64;
                let mut pwvs = wv_ref.scales64.ptr + (wv_off * (D / 64) * 4) as u64;
                let mut px = self.prefill.d_b_act_codes.ptr;
                let mut pxs = self.prefill.d_b_act_scales.ptr;
                let mut pyq = self.prefill.layer_workspace.qrgs;
                let mut pyk = self.prefill.layer_workspace.k_raw;
                let mut pyv = self.prefill.layer_workspace.v_raw;
                let mut rq = QRGS_ROWS as i32;
                let mut rkv = kv_rows;
                let mut bi = b_i32;
                let mut args: [*mut c_void; 14] = [
                    (&mut pwq as *mut _) as *mut c_void,
                    (&mut pwqs as *mut _) as *mut c_void,
                    (&mut pwk as *mut _) as *mut c_void,
                    (&mut pwks as *mut _) as *mut c_void,
                    (&mut pwv as *mut _) as *mut c_void,
                    (&mut pwvs as *mut _) as *mut c_void,
                    (&mut px as *mut _) as *mut c_void,
                    (&mut pxs as *mut _) as *mut c_void,
                    (&mut pyq as *mut _) as *mut c_void,
                    (&mut pyk as *mut _) as *mut c_void,
                    (&mut pyv as *mut _) as *mut c_void,
                    (&mut rq as *mut _) as *mut c_void,
                    (&mut rkv as *mut _) as *mut c_void,
                    (&mut bi as *mut _) as *mut c_void,
                ];
                let nb_q = (QRGS_ROWS as u32).div_ceil(128);
                let nb_kv = (kv_rows as u32).div_ceil(128);
                self.launch_smem(
                    stream,
                    f_qkv3_tc,
                    (nb_q + 2 * nb_kv, b_u32.div_ceil(128)),
                    512,
                    64_512,
                    &mut args,
                )?;
            } else if let (true, Some(f_qkv3_b8)) = (
                b_len <= MAX_MS_ROWS && self.hot_env.q8_r8_b8,
                self.fns.q8_qkv3_r8_b8,
            ) {
                let mut pwq = l.wq_all_q8.codes.ptr;
                let mut pwqs = l.wq_all_q8.scales64.ptr;
                let mut pwk = wk_ref.codes.ptr + (wk_off * D) as u64;
                let mut pwks = wk_ref.scales64.ptr + (wk_off * (D / 64) * 4) as u64;
                let mut pwv = wv_ref.codes.ptr + (wv_off * D) as u64;
                let mut pwvs = wv_ref.scales64.ptr + (wv_off * (D / 64) * 4) as u64;
                let mut px = self.prefill.d_b_act_codes.ptr;
                let mut pxs = self.prefill.d_b_act_scales.ptr;
                let mut pyq = self.prefill.layer_workspace.qrgs;
                let mut pyk = self.prefill.layer_workspace.k_raw;
                let mut pyv = self.prefill.layer_workspace.v_raw;
                let mut rq = QRGS_ROWS as i32;
                let mut rkv = kv_rows;
                let mut yqs = SWA_ALL_ROWS as i32;
                let mut bi = b_i32;
                let mut args: [*mut c_void; 15] = [
                    (&mut pwq as *mut _) as *mut c_void,
                    (&mut pwqs as *mut _) as *mut c_void,
                    (&mut pwk as *mut _) as *mut c_void,
                    (&mut pwks as *mut _) as *mut c_void,
                    (&mut pwv as *mut _) as *mut c_void,
                    (&mut pwvs as *mut _) as *mut c_void,
                    (&mut px as *mut _) as *mut c_void,
                    (&mut pxs as *mut _) as *mut c_void,
                    (&mut pyq as *mut _) as *mut c_void,
                    (&mut pyk as *mut _) as *mut c_void,
                    (&mut pyv as *mut _) as *mut c_void,
                    (&mut rq as *mut _) as *mut c_void,
                    (&mut rkv as *mut _) as *mut c_void,
                    (&mut yqs as *mut _) as *mut c_void,
                    (&mut bi as *mut _) as *mut c_void,
                ];
                let nb_q = (QRGS_ROWS as u32).div_ceil(8);
                let nb_kv = (kv_rows as u32).div_ceil(8);
                self.launch(stream, f_qkv3_b8, (nb_q + 2 * nb_kv, 1), 256, &mut args)?;
            } else {
                self.enqueue_q8_gemm_slice_at(
                    stream,
                    &l.wq_all_q8,
                    0,
                    QRGS_ROWS as i32,
                    0,
                    b_len,
                    self.prefill.layer_workspace.qrgs,
                    SWA_ALL_ROWS as i32,
                    0.0,
                )?;
                self.enqueue_q8_gemm_slice_at(
                    stream,
                    wk_ref,
                    wk_off,
                    kv_rows,
                    1,
                    b_len,
                    self.prefill.layer_workspace.k_raw,
                    kv_rows,
                    0.0,
                )?;
                self.enqueue_q8_gemm_slice_at(
                    stream,
                    wv_ref,
                    wv_off,
                    kv_rows,
                    2,
                    b_len,
                    self.prefill.layer_workspace.v_raw,
                    kv_rows,
                    0.0,
                )?;
            }
            k_raw_ptr = self.prefill.layer_workspace.k_raw;
            k_in_stride = kv_rows;
            v_raw_ptr = self.prefill.layer_workspace.v_raw;
            v_in_stride = kv_rows;
        }

        // 4. Register-Persistent / Token-Parallel Causal `short_conv4` for K & V
        let mut kv_pair: Vec<Conv4BArgs> = Vec::with_capacity(2);
        for (raw_ptr, raw_stride, conv_w, hist_ptr, dst_ptr, seq_off_floats) in [
            (
                k_raw_ptr,
                k_in_stride,
                l.k_conv4.ptr,
                st.hist_k_at(self.cur_seq),
                self.prefill.layer_workspace.k_conv,
                0usize,
            ),
            (
                v_raw_ptr,
                v_in_stride,
                l.v_conv4.ptr,
                st.hist_v_at(self.cur_seq),
                self.prefill.layer_workspace.v_conv,
                1024 * CONV_SEQ_STEPS,
            ),
        ] {
            let dyn_ptr = crate::generated_low_ir::ink2_dyn_ptr_off_1208_ir(l.global, raw_ptr);
            if crate::generated_low_ir::ink2_is_ms_active_1208_ir(self.ms_rows.get()) {
                let hist0 = hist_ptr - self.cur_seq as u64 * st.seq_hist_bytes;
                self.enqueue_short_conv4_ms(
                    stream,
                    raw_ptr,
                    raw_stride,
                    conv_w,
                    dyn_ptr,
                    264,
                    hist0,
                    st.seq_hist_bytes,
                    dst_ptr,
                    1024,
                    0,
                    0,
                    0,
                    1024,
                    b_len,
                    i32::from(l.global),
                    0,
                    slot_idx,
                    seq_off_floats / CONV_SEQ_STEPS,
                )?;
                continue;
            }
            if !record_seq
                && self.enqueue_short_conv4_par_b(
                    stream,
                    raw_ptr,
                    raw_stride,
                    conv_w,
                    dyn_ptr,
                    264,
                    hist_ptr,
                    dst_ptr,
                    1024,
                    0,
                    0,
                    0,
                    1024,
                    b_len,
                    i32::from(l.global),
                    0,
                )?
            {
                continue;
            }
            let mut p_cur = raw_ptr;
            let mut ins = raw_stride;
            let mut p_w = conv_w;
            let mut p_dyn = dyn_ptr;
            let mut df4 = 264i32; // 1056 / 4
            let mut p_hist = hist_ptr;
            let mut p_out = dst_ptr;
            let mut outs = 1024i32;
            let mut p_res: CUdeviceptr = 0;
            let mut ress = 0i32;
            let mut p_seq = if record_seq {
                slot_seq_base + (seq_off_floats * 4) as u64
            } else {
                0
            };
            let mut ch = 1024i32;
            let mut bi = b_i32;
            let mut hd = i32::from(l.global);
            let mut dr = 0i32;
            if self.fns.short_conv4_pair_b.is_some()
                && conv == self.fns.short_conv4_b
                && self.hot_env.conv_pair
            {
                // K and V go out as one `ink2_short_conv4_pair_b` launch below.
                kv_pair.push(Conv4BArgs {
                    cur_base: p_cur,
                    w_conv4: p_w,
                    dyn_base: p_dyn,
                    hist3: p_hist,
                    out_base: p_out,
                    res_base: p_res,
                    seq_out: p_seq,
                    in_stride: ins,
                    dyn_f4_stride: df4,
                    out_stride: outs,
                    res_stride: ress,
                    channels: ch,
                    b: bi,
                    has_dyn: hd,
                    do_res_add: dr,
                });
                continue;
            }
            let mut args: [*mut c_void; 15] = [
                (&mut p_cur as *mut _) as *mut c_void,
                (&mut ins as *mut _) as *mut c_void,
                (&mut p_w as *mut _) as *mut c_void,
                (&mut p_dyn as *mut _) as *mut c_void,
                (&mut df4 as *mut _) as *mut c_void,
                (&mut p_hist as *mut _) as *mut c_void,
                (&mut p_out as *mut _) as *mut c_void,
                (&mut outs as *mut _) as *mut c_void,
                (&mut p_res as *mut _) as *mut c_void,
                (&mut ress as *mut _) as *mut c_void,
                (&mut p_seq as *mut _) as *mut c_void,
                (&mut ch as *mut _) as *mut c_void,
                (&mut bi as *mut _) as *mut c_void,
                (&mut hd as *mut _) as *mut c_void,
                (&mut dr as *mut _) as *mut c_void,
            ];
            self.launch(stream, conv, kv_conv_grid, 256, &mut args)?;
        }
        match (kv_pair.as_mut_slice(), self.fns.short_conv4_pair_b) {
            ([k_args, v_args], Some(f_pair)) => {
                let mut args: [*mut c_void; 2] = [
                    (k_args as *mut Conv4BArgs).cast(),
                    (v_args as *mut Conv4BArgs).cast(),
                ];
                if crate::generated_low_ir::ink2_is_spec_batch_1208_ir(b_len as u64) {
                    self.launch(stream, f_pair, ((1024 / 32) as u32, 2), 32, &mut args)?;
                } else {
                    self.launch(stream, f_pair, (kv_conv_grid.0, 2), 256, &mut args)?;
                }
            }
            ([], _) => {}
            _ => return Err("short_conv4 K/V pair: expected two launches".into()),
        }

        // 5. Batched Q/R/K Clip + V RMSNorm + KV Cache Write (Ring-Hazard-Free via `1088 >= 1024 + 64`!)
        if !record_seq
            && !crate::generated_low_ir::ink2_is_ms_active_1208_ir(self.ms_rows.get())
            && l.global
            && self.basin_kv.is_some()
        {
            self.basin_kv_prefill_prepare_slot(stream, slot_idx, st, b_len)?;
        }
        {
            let mut pqrgs = self.prefill.layer_workspace.qrgs;
            let mut qstride = SWA_ALL_ROWS as i32;
            let mut pk = self.prefill.layer_workspace.k_conv;
            let mut pv = self.prefill.layer_workspace.v_conv;
            let mut pqc = l.q_clip.ptr;
            let mut prc = l.rel_clip.ptr;
            let mut pkc = st.k_at(self.cur_seq);
            let mut pvc = st.v_at(self.cur_seq);
            let (mut pks, mut pvs) = st.kv_scale_ptrs_at(self.cur_seq);
            let mut ppos = self.pos_ptr_for_slot(l.global);
            let mut cap = st.kv_cap as i32;
            let mut ig = i32::from(l.global);
            if crate::generated_low_ir::ink2_is_ms_active_1208_ir(self.ms_rows.get()) {
                // Multi-sequence round: sequence 0's buffers + per-row `{pos, seq}`.
                pkc = st.k_at(0);
                pvc = st.v_at(0);
                (pks, pvs) = st.kv_scale_ptrs_at(0);
                ppos = if crate::generated_low_ir::ink2_global_basin_active_1208_ir(
                    l.global,
                    self.basin_kv.is_some(),
                ) {
                    self.d_ms_global_rows.ptr
                } else {
                    self.ms_rows.get()
                };
                let mut skb = st.seq_kv_bytes as i64;
                let mut ssf = (st.seq_scale_bytes / 4) as i32;
                let mut args: [*mut c_void; 15] = [
                    (&mut pqrgs as *mut _) as *mut c_void,
                    (&mut qstride as *mut _) as *mut c_void,
                    (&mut pk as *mut _) as *mut c_void,
                    (&mut pv as *mut _) as *mut c_void,
                    (&mut pqc as *mut _) as *mut c_void,
                    (&mut prc as *mut _) as *mut c_void,
                    (&mut pkc as *mut _) as *mut c_void,
                    (&mut pvc as *mut _) as *mut c_void,
                    (&mut pks as *mut _) as *mut c_void,
                    (&mut pvs as *mut _) as *mut c_void,
                    (&mut ppos as *mut _) as *mut c_void,
                    (&mut cap as *mut _) as *mut c_void,
                    (&mut ig as *mut _) as *mut c_void,
                    (&mut skb as *mut _) as *mut c_void,
                    (&mut ssf as *mut _) as *mut c_void,
                ];
                let f = self
                    .fns
                    .prep_qkv_and_cache_ms
                    .ok_or("cubin lacks ink2_prep_qkv_and_cache_ms")?;
                self.launch(stream, f, (5, b_u32), 256, &mut args)?;
            } else {
                let mut args: [*mut c_void; 13] = [
                    (&mut pqrgs as *mut _) as *mut c_void,
                    (&mut qstride as *mut _) as *mut c_void,
                    (&mut pk as *mut _) as *mut c_void,
                    (&mut pv as *mut _) as *mut c_void,
                    (&mut pqc as *mut _) as *mut c_void,
                    (&mut prc as *mut _) as *mut c_void,
                    (&mut pkc as *mut _) as *mut c_void,
                    (&mut pvc as *mut _) as *mut c_void,
                    (&mut pks as *mut _) as *mut c_void,
                    (&mut pvs as *mut _) as *mut c_void,
                    (&mut ppos as *mut _) as *mut c_void,
                    (&mut cap as *mut _) as *mut c_void,
                    (&mut ig as *mut _) as *mut c_void,
                ];
                self.launch(
                    stream,
                    self.fns.prep_qkv_and_cache_b,
                    (5, b_u32),
                    256,
                    &mut args,
                )?;
            }
        }

        // 6. Batched GQA Relative-Bias + Sink Attention + In-Register `Q8_64` Epilogue!
        if !record_seq
            && !crate::generated_low_ir::ink2_is_ms_active_1208_ir(self.ms_rows.get())
            && l.global
            && self.basin_kv.is_some()
        {
            self.basin_kv_prefill_append_slot(stream, slot_idx, st, b_len)?;
        }
        let mut attn_done = false;
        if !memt_read_active
            && !record_seq
            && !crate::generated_low_ir::ink2_is_ms_active_1208_ir(self.ms_rows.get())
            && l.global
        {
            if let (Some(ref bkv_cell), Some(ref bfns)) = (&self.bounded_kv, &self.bkv_fns) {
                let g_idx = bkv_cell.borrow().slot_to_global[slot_idx].expect("Global slot index");
                let mut sb_ptr = bkv_cell.borrow().slot_bias[g_idx].ptr;
                let mut pqrgs = self.prefill.layer_workspace.qrgs;
                let mut qstride = SWA_ALL_ROWS as i32;
                let mut prp = l.rel_proj.ptr;
                let mut pkc = st.k_at(self.cur_seq);
                let mut pvc = st.v_at(self.cur_seq);
                let (mut pks, mut pvs) = st.kv_scale_ptrs_at(self.cur_seq);
                let mut ppos = self.pos_ptr_for_slot(true);
                let mut bi = b_i32;
                let mut pout = self.prefill.layer_workspace.attn_out;
                let mut args: [*mut c_void; 11] = [
                    (&mut pqrgs as *mut _) as *mut c_void,
                    (&mut qstride as *mut _) as *mut c_void,
                    (&mut prp as *mut _) as *mut c_void,
                    (&mut pkc as *mut _) as *mut c_void,
                    (&mut pvc as *mut _) as *mut c_void,
                    (&mut pks as *mut _) as *mut c_void,
                    (&mut pvs as *mut _) as *mut c_void,
                    (&mut sb_ptr as *mut _) as *mut c_void,
                    (&mut ppos as *mut _) as *mut c_void,
                    (&mut bi as *mut _) as *mut c_void,
                    (&mut pout as *mut _) as *mut c_void,
                ];
                self.launch(
                    stream,
                    bfns.gqa_rel_sink_attn_bias_b,
                    (24, b_u32),
                    256,
                    &mut args,
                )?;
                if use_attn_q8_16 {
                    self.enqueue_quant_q8_16_2t_b(
                        stream,
                        self.prefill.layer_workspace.attn_out,
                        self.prefill.d_b_act_codes.ptr,
                        self.prefill.d_b_act_scales.ptr,
                        3072,
                        b_len,
                    )?;
                } else {
                    self.enqueue_quant_q8_64_b(
                        stream,
                        self.prefill.layer_workspace.attn_out,
                        3072,
                        b_len,
                    )?;
                }
                attn_done = true;
            }
        }
        if !attn_done && !memt_read_active && !record_seq && self.tc_attn && self.tc_rows(b_len) {
            let total_kv = if crate::generated_low_ir::ink2_is_global_layer_1208_ir(il as u64) {
                if let Some(ref bkv) = self.basin_kv {
                    bkv.borrow().global_eff_pos[self.cur_seq] + b_len
                } else {
                    self.host_pos + b_len
                }
            } else {
                self.host_pos + b_len
            };
            let use_long_split = crate::generated_low_ir::ink2_long_split_eligible_1208_ir(
                l.global,
                total_kv as u64,
            ) && self.fns.flash_attn_split_combine_q8_b.is_some()
                && if st.k_scale.is_some() {
                    self.fns.flash_attn_tc_split_b_i8.is_some()
                } else {
                    self.fns.flash_attn_tc_split_b.is_some()
                };
            if use_long_split {
                // `n_splits = 6` (`1,536` CTAs = `99.7%` wave eff on 110-SM PRO 5000) or `5` (`1,280` CTAs = `100%` on 80-SM PRO 4500),
                // reusing dead `k_raw .. pair_output_end` (`<= 9,504 * b_len <= 9,832 * capacity` dwords, `0` extra VRAM)!
                let long_splits: u32 = self.hot_env.long_splits.unwrap_or_else(|| {
                    crate::generated_low_ir::ink2_long_splits_1208_ir(
                        b_len as u64,
                        self.host_pos as u64,
                        self.ctx.device_name.contains("4500"),
                    ) as u32
                });
                let mut part_o_ptr = self.prefill.layer_workspace.k_raw;
                let mut part_ml_ptr =
                    part_o_ptr + (long_splits as usize * b_len * N_HEAD * 64 * 4) as u64;
                let mut pqrgs = self.prefill.layer_workspace.qrgs;
                let mut qstride = SWA_ALL_ROWS as i32;
                let mut prp = l.rel_proj.ptr;
                let mut pkc = st.k_at(self.cur_seq);
                let mut pvc = st.v_at(self.cur_seq);
                let mut ppos = self.d_pos.ptr;
                let mut cap = st.kv_cap as i32;
                let mut ig = i32::from(l.global);
                let mut bi = b_i32;
                if st.k_scale.is_some() {
                    let (mut pks, mut pvs) = st.kv_scale_ptrs_at(self.cur_seq);
                    let f_sp_i8 = self.fns.flash_attn_tc_split_b_i8.unwrap();
                    let mut s_args: [*mut c_void; 13] = [
                        (&mut pqrgs as *mut _) as *mut c_void,
                        (&mut qstride as *mut _) as *mut c_void,
                        (&mut prp as *mut _) as *mut c_void,
                        (&mut pkc as *mut _) as *mut c_void,
                        (&mut pvc as *mut _) as *mut c_void,
                        (&mut pks as *mut _) as *mut c_void,
                        (&mut pvs as *mut _) as *mut c_void,
                        (&mut ppos as *mut _) as *mut c_void,
                        (&mut cap as *mut _) as *mut c_void,
                        (&mut ig as *mut _) as *mut c_void,
                        (&mut bi as *mut _) as *mut c_void,
                        (&mut part_o_ptr as *mut _) as *mut c_void,
                        (&mut part_ml_ptr as *mut _) as *mut c_void,
                    ];
                    self.launch_smem_3d(
                        stream,
                        f_sp_i8,
                        (8, b_u32.div_ceil(64), long_splits),
                        384,
                        63_984,
                        &mut s_args,
                    )?;
                } else if let (true, Some(f_sp80)) =
                    (self.flash_split96, self.fns.flash_attn_tc_split80_b)
                {
                    let mut s80_args: [*mut c_void; 9] = [
                        (&mut pqrgs as *mut _) as *mut c_void,
                        (&mut qstride as *mut _) as *mut c_void,
                        (&mut prp as *mut _) as *mut c_void,
                        (&mut pkc as *mut _) as *mut c_void,
                        (&mut pvc as *mut _) as *mut c_void,
                        (&mut ppos as *mut _) as *mut c_void,
                        (&mut bi as *mut _) as *mut c_void,
                        (&mut part_o_ptr as *mut _) as *mut c_void,
                        (&mut part_ml_ptr as *mut _) as *mut c_void,
                    ];
                    self.launch_smem_3d(
                        stream,
                        f_sp80,
                        (b_u32.div_ceil(80), 8, long_splits),
                        480,
                        99_920,
                        &mut s80_args,
                    )?;
                } else {
                    let f_sp = self.fns.flash_attn_tc_split_b.unwrap();
                    let mut s_args: [*mut c_void; 11] = [
                        (&mut pqrgs as *mut _) as *mut c_void,
                        (&mut qstride as *mut _) as *mut c_void,
                        (&mut prp as *mut _) as *mut c_void,
                        (&mut pkc as *mut _) as *mut c_void,
                        (&mut pvc as *mut _) as *mut c_void,
                        (&mut ppos as *mut _) as *mut c_void,
                        (&mut cap as *mut _) as *mut c_void,
                        (&mut ig as *mut _) as *mut c_void,
                        (&mut bi as *mut _) as *mut c_void,
                        (&mut part_o_ptr as *mut _) as *mut c_void,
                        (&mut part_ml_ptr as *mut _) as *mut c_void,
                    ];
                    self.launch_smem_3d(
                        stream,
                        f_sp,
                        (8, b_u32.div_ceil(64), long_splits),
                        384,
                        64_496,
                        &mut s_args,
                    )?;
                }
                let f_comb = self.fns.flash_attn_split_combine_q8_b.unwrap();
                let mut n_sp = long_splits as i32;
                let mut pq8 = self.prefill.d_b_act_codes.ptr;
                let mut psc = self.prefill.d_b_act_scales.ptr;
                let mut c_args: [*mut c_void; 8] = [
                    (&mut part_o_ptr as *mut _) as *mut c_void,
                    (&mut part_ml_ptr as *mut _) as *mut c_void,
                    (&mut pqrgs as *mut _) as *mut c_void,
                    (&mut qstride as *mut _) as *mut c_void,
                    (&mut bi as *mut _) as *mut c_void,
                    (&mut n_sp as *mut _) as *mut c_void,
                    (&mut pq8 as *mut _) as *mut c_void,
                    (&mut psc as *mut _) as *mut c_void,
                ];
                self.launch(stream, f_comb, (N_HEAD as u32, b_u32), 64, &mut c_args)?;
                attn_done = true;
            } else if st.k_scale.is_some() {
                if let Some(f_flash_i8) = self.fns.flash_attn_tc_q8_b_i8 {
                    let mut pqrgs = self.prefill.layer_workspace.qrgs;
                    let mut qstride = SWA_ALL_ROWS as i32;
                    let mut prp = l.rel_proj.ptr;
                    let mut pkc = st.k_at(self.cur_seq);
                    let mut pvc = st.v_at(self.cur_seq);
                    let (mut pks, mut pvs) = st.kv_scale_ptrs_at(self.cur_seq);
                    let mut ppos = self.d_pos.ptr;
                    let mut cap = st.kv_cap as i32;
                    let mut ig = i32::from(l.global);
                    let mut bi = b_i32;
                    let mut pq8 = self.prefill.d_b_act_codes.ptr;
                    let mut psc = self.prefill.d_b_act_scales.ptr;
                    let mut args: [*mut c_void; 13] = [
                        (&mut pqrgs as *mut _) as *mut c_void,
                        (&mut qstride as *mut _) as *mut c_void,
                        (&mut prp as *mut _) as *mut c_void,
                        (&mut pkc as *mut _) as *mut c_void,
                        (&mut pvc as *mut _) as *mut c_void,
                        (&mut pks as *mut _) as *mut c_void,
                        (&mut pvs as *mut _) as *mut c_void,
                        (&mut ppos as *mut _) as *mut c_void,
                        (&mut cap as *mut _) as *mut c_void,
                        (&mut ig as *mut _) as *mut c_void,
                        (&mut bi as *mut _) as *mut c_void,
                        (&mut pq8 as *mut _) as *mut c_void,
                        (&mut psc as *mut _) as *mut c_void,
                    ];
                    self.launch_smem(
                        stream,
                        f_flash_i8,
                        (8, b_u32.div_ceil(64)),
                        384,
                        63_984,
                        &mut args,
                    )?;
                    attn_done = true;
                }
            } else if let Some(f_flash_tc) = self.fns.flash_attn_tc_q8_b {
                let mut pqrgs = self.prefill.layer_workspace.qrgs;
                let mut qstride = SWA_ALL_ROWS as i32;
                let mut prp = l.rel_proj.ptr;
                let mut pkc = st.k_at(self.cur_seq);
                let mut pvc = st.v_at(self.cur_seq);
                let mut ppos = self.pos_ptr_for_slot(l.global);
                let mut cap = st.kv_cap as i32;
                let mut ig = i32::from(l.global);
                let mut bi = b_i32;
                let mut pq8 = self.prefill.d_b_act_codes.ptr;
                let mut psc = self.prefill.d_b_act_scales.ptr;
                let mut args: [*mut c_void; 11] = [
                    (&mut pqrgs as *mut _) as *mut c_void,
                    (&mut qstride as *mut _) as *mut c_void,
                    (&mut prp as *mut _) as *mut c_void,
                    (&mut pkc as *mut _) as *mut c_void,
                    (&mut pvc as *mut _) as *mut c_void,
                    (&mut ppos as *mut _) as *mut c_void,
                    (&mut cap as *mut _) as *mut c_void,
                    (&mut ig as *mut _) as *mut c_void,
                    (&mut bi as *mut _) as *mut c_void,
                    (&mut pq8 as *mut _) as *mut c_void,
                    (&mut psc as *mut _) as *mut c_void,
                ];
                self.launch_smem(
                    stream,
                    f_flash_tc,
                    (8, b_u32.div_ceil(64)),
                    384,
                    64_496,
                    &mut args,
                )?;
                attn_done = true;
            }
        }
        let g_batch = if memt_read_active {
            0
        } else if !crate::generated_low_ir::ink2_is_ms_active_1208_ir(self.ms_rows.get())
            && crate::generated_low_ir::ink2_is_spec_batch_1208_ir(b_len as u64)
        {
            if record_seq
                && self.has_short_decode_regime()
                && crate::generated_low_ir::ink2_short_decode_ctx_1208_ir(
                    self.host_pos as u64,
                    b_len as u64,
                )
            {
                0
            } else if crate::generated_low_ir::ink2_is_global_layer_1208_ir(il as u64) {
                self.attn_split_g_decode_global
            } else {
                self.attn_split_g_decode
            }
        } else {
            self.attn_split_g
        };
        if !attn_done && crate::generated_low_ir::ink2_flag_zero_1208_ir(g_batch as u64) {
            // Small speculative verification batches match the active decode attention path (`spec 0 == spec K`).
            let q8_opt = if memt_read_active {
                None
            } else if use_attn_q8_16 {
                if self.g1_attn {
                    self.fns.gqa_attn_g1_q8_16_2t_decode.map(|f| (f, 8u32))
                } else {
                    None
                }
            } else {
                let g1_opt = if record_seq
                    && crate::generated_low_ir::ink2_is_spec_batch_1208_ir(b_len as u64)
                {
                    self.attn_g1_q8_fn(st).map(|f| (f, 8u32))
                } else {
                    None
                };
                g1_opt.or_else(|| {
                    self.attn_q8_fn(
                        st,
                        record_seq
                            && crate::generated_low_ir::ink2_is_spec_batch_1208_ir(b_len as u64),
                    )
                    .map(|f| (f, 24u32))
                })
            };
            if let Some((f_attn_q8, attn_ctas)) = q8_opt {
                let mut pqrgs = self.prefill.layer_workspace.qrgs;
                let mut qstride = SWA_ALL_ROWS as i32;
                let mut prp = l.rel_proj.ptr;
                let mut pkc = st.k_at(self.cur_seq);
                let mut pvc = st.v_at(self.cur_seq);
                let (mut pks, mut pvs) = st.kv_scale_ptrs_at(self.cur_seq);
                let mut ppos = self.pos_ptr_for_slot(l.global);
                let mut cap = st.kv_cap as i32;
                let mut ig = i32::from(l.global);
                let mut pq8 = self.prefill.d_b_act_codes.ptr;
                let mut psc = self.prefill.d_b_act_scales.ptr;
                let mut args: [*mut c_void; 12] = [
                    (&mut pqrgs as *mut _) as *mut c_void,
                    (&mut qstride as *mut _) as *mut c_void,
                    (&mut prp as *mut _) as *mut c_void,
                    (&mut pkc as *mut _) as *mut c_void,
                    (&mut pvc as *mut _) as *mut c_void,
                    (&mut pks as *mut _) as *mut c_void,
                    (&mut pvs as *mut _) as *mut c_void,
                    (&mut ppos as *mut _) as *mut c_void,
                    (&mut cap as *mut _) as *mut c_void,
                    (&mut ig as *mut _) as *mut c_void,
                    (&mut pq8 as *mut _) as *mut c_void,
                    (&mut psc as *mut _) as *mut c_void,
                ];
                self.launch(stream, f_attn_q8, (attn_ctas, b_u32), 256, &mut args)?;
            } else {
                let mut pqrgs = self.prefill.layer_workspace.qrgs;
                let mut qstride = SWA_ALL_ROWS as i32;
                let mut prp = l.rel_proj.ptr;
                let mut pkc = st.k_at(self.cur_seq);
                let mut pvc = st.v_at(self.cur_seq);
                let (mut pks, mut pvs) = st.kv_scale_ptrs_at(self.cur_seq);
                let mut ppos = self.pos_ptr_for_slot(l.global);
                let mut cap = st.kv_cap as i32;
                let mut ig = i32::from(l.global);
                let mut pout = self.prefill.layer_workspace.attn_out;
                let mut args: [*mut c_void; 11] = [
                    (&mut pqrgs as *mut _) as *mut c_void,
                    (&mut qstride as *mut _) as *mut c_void,
                    (&mut prp as *mut _) as *mut c_void,
                    (&mut pkc as *mut _) as *mut c_void,
                    (&mut pvc as *mut _) as *mut c_void,
                    (&mut pks as *mut _) as *mut c_void,
                    (&mut pvs as *mut _) as *mut c_void,
                    (&mut ppos as *mut _) as *mut c_void,
                    (&mut cap as *mut _) as *mut c_void,
                    (&mut ig as *mut _) as *mut c_void,
                    (&mut pout as *mut _) as *mut c_void,
                ];
                self.launch(
                    stream,
                    self.fns.gqa_rel_sink_attn_b,
                    (24, b_u32),
                    256,
                    &mut args,
                )?;
                if memt_read_active {
                    self.memt.as_ref().unwrap().add_readout_to_attn_out(
                        stream,
                        self.prefill.layer_workspace.attn_out,
                        b_len,
                    )?;
                }
                if use_attn_q8_16 {
                    self.enqueue_quant_q8_16_2t_b(
                        stream,
                        self.prefill.layer_workspace.attn_out,
                        self.prefill.d_b_act_codes.ptr,
                        self.prefill.d_b_act_scales.ptr,
                        3072,
                        b_len,
                    )?;
                } else {
                    self.enqueue_quant_q8_64_b(
                        stream,
                        self.prefill.layer_workspace.attn_out,
                        3072,
                        b_len,
                    )?;
                }
            }
        } else if !attn_done {
            // A multi-sequence round passes sequence 0's caches (+ per-row sequence offsets).
            let kv_seq = if crate::generated_low_ir::ink2_is_ms_active_1208_ir(self.ms_rows.get()) {
                0
            } else {
                self.cur_seq
            };
            self.enqueue_gqa_attn_split_impl(
                stream,
                self.prefill.layer_workspace.qrgs,
                SWA_ALL_ROWS as i32,
                l.rel_proj.ptr,
                st.k_at(kv_seq),
                st.v_at(kv_seq),
                st.kv_scale_ptrs_at(kv_seq),
                st.kv_cap as i32,
                i32::from(l.global),
                self.prefill.layer_workspace.attn_out,
                self.prefill.d_b_act_codes.ptr,
                self.prefill.d_b_act_scales.ptr,
                b_len,
                (self.ms_rows.get() != 0).then_some((st.seq_kv_bytes, st.seq_scale_bytes)),
                use_attn_q8_16,
                memt_read_active,
            )?;
        }

        // 7. `wo` Batched `Q8_64 / Q8_16_2T` GEMM + `attn_sconv` (+ fused block-start save!)
        let is_block_start = il.is_multiple_of(6);
        let save_blk_ptr = if is_block_start {
            let blk_dst = self.prefill.d_b_blocks.ptr + (*n_blocks as u64) * bd_bytes;
            *n_blocks += 1;
            blk_dst
        } else {
            0
        };
        let attn_res_ptr = if is_block_start {
            0
        } else {
            self.prefill.d_b_cur.ptr
        };
        let allow_wo_conv_b8 = self.ms_rows.get() == 0
            && b_len <= MAX_SPEC_TOKENS
            && l.wo_q8.cols == 3072
            && self.hot_env.wo_conv_b8;
        let wo_conv_fused_done = if let (true, true, Some(f_wo_q16)) = (
            use_attn_q8_16,
            allow_wo_conv_b8,
            self.fns.wo_conv4_save_q8_16_2t_c3072_r8_b8,
        ) {
            let (ref wo_c16, ref wo_s16) = *l.wo_q8.q16.as_ref().unwrap();
            let mut pw = wo_c16.ptr;
            let mut pws = wo_s16.ptr;
            let mut px = self.prefill.d_b_act_codes.ptr;
            let mut pxs = self.prefill.d_b_act_scales.ptr;
            let mut pwc = l.attn_conv4.ptr;
            let mut phist = st.hist_attn_at(self.cur_seq);
            let mut pcur = self.prefill.d_b_cur.ptr;
            let mut psave = save_blk_ptr;
            let mut pseq = if record_seq {
                slot_seq_base + (2048 * CONV_SEQ_STEPS * 4) as u64
            } else {
                0
            };
            let mut bi = b_i32;
            let mut dr = i32::from(!is_block_start);
            let mut args: [*mut c_void; 11] = [
                (&mut pw as *mut _) as *mut c_void,
                (&mut pws as *mut _) as *mut c_void,
                (&mut px as *mut _) as *mut c_void,
                (&mut pxs as *mut _) as *mut c_void,
                (&mut pwc as *mut _) as *mut c_void,
                (&mut phist as *mut _) as *mut c_void,
                (&mut pcur as *mut _) as *mut c_void,
                (&mut psave as *mut _) as *mut c_void,
                (&mut pseq as *mut _) as *mut c_void,
                (&mut bi as *mut _) as *mut c_void,
                (&mut dr as *mut _) as *mut c_void,
            ];
            self.launch(stream, f_wo_q16, ((D / 8) as u32, 1), 256, &mut args)?;
            true
        } else if let (false, true, Some(f_wo_sc)) = (
            use_attn_q8_16,
            allow_wo_conv_b8,
            self.fns.wo_conv4_save_c3072_r8_b8,
        ) {
            let mut pw = l.wo_q8.codes.ptr;
            let mut pws = l.wo_q8.scales64.ptr;
            let mut px = self.prefill.d_b_act_codes.ptr;
            let mut pxs = self.prefill.d_b_act_scales.ptr;
            let mut pwc = l.attn_conv4.ptr;
            let mut phist = st.hist_attn_at(self.cur_seq);
            let mut pcur = self.prefill.d_b_cur.ptr;
            let mut psave = save_blk_ptr;
            let mut pseq = if record_seq {
                slot_seq_base + (2048 * CONV_SEQ_STEPS * 4) as u64
            } else {
                0
            };
            let mut bi = b_i32;
            let mut dr = i32::from(!is_block_start);
            let mut args: [*mut c_void; 11] = [
                (&mut pw as *mut _) as *mut c_void,
                (&mut pws as *mut _) as *mut c_void,
                (&mut px as *mut _) as *mut c_void,
                (&mut pxs as *mut _) as *mut c_void,
                (&mut pwc as *mut _) as *mut c_void,
                (&mut phist as *mut _) as *mut c_void,
                (&mut pcur as *mut _) as *mut c_void,
                (&mut psave as *mut _) as *mut c_void,
                (&mut pseq as *mut _) as *mut c_void,
                (&mut bi as *mut _) as *mut c_void,
                (&mut dr as *mut _) as *mut c_void,
            ];
            self.launch(stream, f_wo_sc, ((D / 8) as u32, 1), 256, &mut args)?;
            true
        } else if use_attn_q8_16 {
            self.enqueue_q8_16_2t_gemm_slice_at(
                stream,
                &l.wo_q8,
                0,
                D as i32,
                0,
                b_len,
                self.prefill.d_b_act_codes.ptr,
                self.prefill.d_b_act_scales.ptr,
                self.prefill.layer_workspace.wo_out,
                D as i32,
                false,
            )?;
            false
        } else {
            self.enqueue_q8_gemm_slice_at(
                stream,
                &l.wo_q8,
                0,
                D as i32,
                0,
                b_len,
                self.prefill.layer_workspace.wo_out,
                D as i32,
                0.0,
            )?;
            false
        };
        let attn_conv_done = if wo_conv_fused_done {
            true
        } else if crate::generated_low_ir::ink2_is_ms_active_1208_ir(self.ms_rows.get()) {
            self.enqueue_short_conv4_ms(
                stream,
                self.prefill.layer_workspace.wo_out,
                D as i32,
                l.attn_conv4.ptr,
                0,
                0,
                st.hist_attn_at(0),
                st.seq_hist_bytes,
                self.prefill.d_b_cur.ptr,
                D as i32,
                attn_res_ptr,
                D as i32,
                save_blk_ptr,
                D as i32,
                b_len,
                0,
                i32::from(!is_block_start),
                slot_idx,
                2048,
            )?;
            true
        } else {
            false
        };
        let attn_conv_done = attn_conv_done
            || !record_seq
                && self.enqueue_short_conv4_par_b(
                    stream,
                    self.prefill.layer_workspace.wo_out,
                    D as i32,
                    l.attn_conv4.ptr,
                    0,
                    0,
                    st.hist_attn_at(self.cur_seq),
                    self.prefill.d_b_cur.ptr,
                    D as i32,
                    attn_res_ptr,
                    D as i32,
                    save_blk_ptr,
                    D as i32,
                    b_len,
                    0,
                    i32::from(!is_block_start),
                )?;
        if !attn_conv_done {
            if let Some(f_sc_save_b) = conv_save {
                let mut p_cur = self.prefill.layer_workspace.wo_out;
                let mut ins = D as i32;
                let mut p_w = l.attn_conv4.ptr;
                let mut p_dyn: CUdeviceptr = 0;
                let mut df4 = 0i32;
                let mut p_hist = st.hist_attn_at(self.cur_seq);
                let mut p_out = self.prefill.d_b_cur.ptr;
                let mut outs = D as i32;
                let mut p_res = attn_res_ptr;
                let mut ress = D as i32;
                let mut p_save = save_blk_ptr;
                let mut p_seq = if record_seq {
                    slot_seq_base + (2048 * CONV_SEQ_STEPS * 4) as u64
                } else {
                    0
                };
                let mut ch = D as i32;
                let mut bi = b_i32;
                let mut hd = 0i32;
                let mut dr = i32::from(!is_block_start);
                let mut args: [*mut c_void; 16] = [
                    (&mut p_cur as *mut _) as *mut c_void,
                    (&mut ins as *mut _) as *mut c_void,
                    (&mut p_w as *mut _) as *mut c_void,
                    (&mut p_dyn as *mut _) as *mut c_void,
                    (&mut df4 as *mut _) as *mut c_void,
                    (&mut p_hist as *mut _) as *mut c_void,
                    (&mut p_out as *mut _) as *mut c_void,
                    (&mut outs as *mut _) as *mut c_void,
                    (&mut p_res as *mut _) as *mut c_void,
                    (&mut ress as *mut _) as *mut c_void,
                    (&mut p_save as *mut _) as *mut c_void,
                    (&mut p_seq as *mut _) as *mut c_void,
                    (&mut ch as *mut _) as *mut c_void,
                    (&mut bi as *mut _) as *mut c_void,
                    (&mut hd as *mut _) as *mut c_void,
                    (&mut dr as *mut _) as *mut c_void,
                ];
                self.launch(stream, f_sc_save_b, hidden_conv_grid, 256, &mut args)?;
            } else {
                if crate::generated_low_ir::ink2_flag_set_1208_ir(save_blk_ptr) {
                    self.enqueue_copy_n(stream, self.prefill.d_b_cur.ptr, save_blk_ptr, bd_floats)?;
                }
                let mut p_cur = self.prefill.layer_workspace.wo_out;
                let mut ins = D as i32;
                let mut p_w = l.attn_conv4.ptr;
                let mut p_dyn: CUdeviceptr = 0;
                let mut df4 = 0i32;
                let mut p_hist = st.hist_attn_at(self.cur_seq);
                let mut p_out = self.prefill.d_b_cur.ptr;
                let mut outs = D as i32;
                let mut p_res = attn_res_ptr;
                let mut ress = D as i32;
                let mut p_seq = if record_seq {
                    slot_seq_base + (2048 * CONV_SEQ_STEPS * 4) as u64
                } else {
                    0
                };
                let mut ch = D as i32;
                let mut bi = b_i32;
                let mut hd = 0i32;
                let mut dr = i32::from(!is_block_start);
                let mut args: [*mut c_void; 15] = [
                    (&mut p_cur as *mut _) as *mut c_void,
                    (&mut ins as *mut _) as *mut c_void,
                    (&mut p_w as *mut _) as *mut c_void,
                    (&mut p_dyn as *mut _) as *mut c_void,
                    (&mut df4 as *mut _) as *mut c_void,
                    (&mut p_hist as *mut _) as *mut c_void,
                    (&mut p_out as *mut _) as *mut c_void,
                    (&mut outs as *mut _) as *mut c_void,
                    (&mut p_res as *mut _) as *mut c_void,
                    (&mut ress as *mut _) as *mut c_void,
                    (&mut p_seq as *mut _) as *mut c_void,
                    (&mut ch as *mut _) as *mut c_void,
                    (&mut bi as *mut _) as *mut c_void,
                    (&mut hd as *mut _) as *mut c_void,
                    (&mut dr as *mut _) as *mut c_void,
                ];
                self.launch(stream, conv, hidden_conv_grid, 256, &mut args)?;
            }
        }

        // 8. Fused Batched MLP Prologue (`depth_mix + rmsnorm_d + quant_q8_16` when `!has_msgs`)
        let has_nvfp4_tc = self.tc_nvfp4
            && self.tc_rows(b_len)
            && self.fns.quant_nvfp4_2term_b.is_some()
            && self.fns.gather_nvfp4_sorted_b.is_some()
            && match &l.expert_scales {
                ExpertScales::Nvfp4 { s13, s2, .. } => {
                    s13.kernels.nvfp4_tc_up_situ.is_some() && s2.kernels.nvfp4_tc_down.is_some()
                }
                ExpertScales::Mxfp8 { .. } | ExpertScales::Flist { .. } => false,
            };
        let [w13, w2] = &self.expert_weights[il];
        const EXP_W13_BYTES: usize = crate::generated_spec::INK2_EXP_W13_BYTES_SSOT;
        const EXP_W2_BYTES: usize = crate::generated_spec::INK2_EXP_W2_BYTES_SSOT;
        let pair_rows = b_len * TOP_K;
        let pair_end = self.prefill.layer_workspace.pair_output.ptr
            + self.prefill.layer_workspace.pair_output.byte_len as u64;
        let stage_reserved =
            (pair_rows * (D + D / 8 + 4)).max(self.prefill.capacity * ((D + N_EXP) * 4 + D * 2));
        let stage_ptr =
            (self.prefill.layer_workspace.pair_output.ptr + stage_reserved as u64 + 4095) & !4095;
        let avail_stage = pair_end.saturating_sub(stage_ptr) as usize;
        let half_stage_bytes = (avail_stage / 2) & !4095;
        let pingpong_exps = (half_stage_bytes / EXP_W13_BYTES).min(N_EXP);
        let use_async_w13_pingpong = has_nvfp4_tc
            && !record_seq
            && stream == self.ctx.compute_stream
            && pingpong_exps >= 3
            && matches!(l.expert_scales, ExpertScales::Nvfp4 { .. })
            && matches!(w13, TierBuf::HostPinned(_));
        let pf_opt = if use_async_w13_pingpong
            && crate::generated_low_ir::ink2_df2_has_rows_1208_ir(spilled_schedule.len() as u64)
        {
            self.d_w13_prefetch.as_ref()
        } else {
            None
        };
        let pf_n = pf_opt.map(|pf| pf.pf_exps.min(N_EXP)).unwrap_or(0);
        let next_spilled_il = if pf_opt.is_some() {
            let idx = *spilled_cursor;
            *spilled_cursor += 1;
            spilled_schedule.get(idx + 1).copied()
        } else {
            None
        };
        if crate::generated_low_ir::ink2_has_async_w13_pf_1208_ir(
            use_async_w13_pingpong,
            pf_n as u64,
        ) {
            // Attention finished reading `wo_out` in `pair_output` tail: start Copy-Engine HtoD prefetch
            // of Batch 0 & Batch 1 (`[pf_n .. )`) on `h2d_stream` NOW so MLP Prologue + Router + Quant + Gather overlap PCIe!
            if let TierBuf::HostPinned(hp) = w13 {
                unsafe {
                    check_cu(
                        (self.ctx.api.cuEventRecord)(self.stage_events.comp_done[0], stream),
                        "cuEventRecord(attn_tail_done)",
                    )?;
                    check_cu(
                        (self.ctx.api.cuStreamWaitEvent)(
                            self.ctx.h2d_stream,
                            self.stage_events.comp_done[0],
                            0,
                        ),
                        "cuStreamWaitEvent(h2d_wait_attn_tail)",
                    )?;
                    let b0_end = (pf_n + pingpong_exps).min(N_EXP);
                    check_cu(
                        (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                            stage_ptr,
                            hp.host_ptr.add(pf_n * EXP_W13_BYTES).cast(),
                            (b0_end - pf_n) * EXP_W13_BYTES,
                            self.ctx.h2d_stream,
                        ),
                        "HtoD(w13_pingpong_b0)",
                    )?;
                    check_cu(
                        (self.ctx.api.cuEventRecord)(
                            self.stage_events.h2d_ready[0],
                            self.ctx.h2d_stream,
                        ),
                        "cuEventRecord(w13_b0_ready)",
                    )?;
                    if crate::generated_low_ir::ink2_expert_loop_active_1208_ir(b0_end as u64) {
                        let b1_end = (b0_end + pingpong_exps).min(N_EXP);
                        check_cu(
                            (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                stage_ptr + half_stage_bytes as u64,
                                hp.host_ptr.add(b0_end * EXP_W13_BYTES).cast(),
                                (b1_end - b0_end) * EXP_W13_BYTES,
                                self.ctx.h2d_stream,
                            ),
                            "HtoD(w13_pingpong_b1)",
                        )?;
                        check_cu(
                            (self.ctx.api.cuEventRecord)(
                                self.stage_events.h2d_ready[1],
                                self.ctx.h2d_stream,
                            ),
                            "cuEventRecord(w13_b1_ready)",
                        )?;
                    }
                }
            }
        }

        let wants_mlp_q8_16 =
            matches!(l.expert_scales, ExpertScales::Nvfp4 { .. }) && !has_nvfp4_tc;
        let mut mlp_h_ready = false;
        let mut mlp_q8_16_ready = false;
        if !crate::generated_low_ir::ink2_flag_set_1208_ir(msg_base_ptr) {
            if let Some(f_mlp_fused) = self.fns.depth_mix_rmsnorm_d_quant_q8_16_b {
                let mut pb = self.prefill.d_b_blocks.ptr;
                let mut nb = *n_blocks as i32;
                let mut sb = b_i32;
                let mut bo = 0i32;
                let mut pc = self.prefill.d_b_cur.ptr;
                let mut ac = 1i32;
                let mut pq = l.mlp_query.ptr;
                let mut pg = l.mlp_norm.ptr;
                let mut pout = self.prefill.layer_workspace.mlp_hidden;
                let mut dq = i32::from(wants_mlp_q8_16);
                let mut pq8 = self.prefill.d_b_act_codes.ptr;
                let mut psc = self.prefill.d_b_act_scales.ptr;
                let mut args: [*mut c_void; 12] = [
                    (&mut pb as *mut _) as *mut c_void,
                    (&mut nb as *mut _) as *mut c_void,
                    (&mut sb as *mut _) as *mut c_void,
                    (&mut bo as *mut _) as *mut c_void,
                    (&mut pc as *mut _) as *mut c_void,
                    (&mut ac as *mut _) as *mut c_void,
                    (&mut pq as *mut _) as *mut c_void,
                    (&mut pg as *mut _) as *mut c_void,
                    (&mut pout as *mut _) as *mut c_void,
                    (&mut dq as *mut _) as *mut c_void,
                    (&mut pq8 as *mut _) as *mut c_void,
                    (&mut psc as *mut _) as *mut c_void,
                ];
                self.launch(stream, f_mlp_fused, (1, b_u32), 256, &mut args)?;
                mlp_h_ready = true;
                mlp_q8_16_ready = wants_mlp_q8_16;
            }
        }
        if !mlp_h_ready {
            let mut pb = self.prefill.d_b_blocks.ptr;
            let mut nb = *n_blocks as i32;
            let mut sb = b_i32;
            let mut bo = 0i32;
            let mut bout = b_i32;
            let mut pc = self.prefill.d_b_cur.ptr;
            let mut ac = 1i32;
            let mut pq = l.mlp_query.ptr;
            let mut pout = self.prefill.layer_workspace.mlp_hidden;
            let mut b3 = 0i32;
            let mut mlp_norm_bf16_ready = false;
            if let (true, Some(f_fused)) = (
                has_msgs
                    && !record_seq
                    && self.tc_bf16
                    && self.tc_rows(b_len)
                    && self.fns.bf16_tc_gemm_b.is_some(),
                self.fns.depth_mix_multi_ctrl_norm_bf16_b,
            ) {
                let mut nqi = 1i32;
                let mut pmsg = msg_base_ptr + 3 * bd_bytes;
                let mut pbf16 = self.prefill.layer_workspace.pair_output.ptr
                    + (self.prefill.capacity * (D + N_EXP) * 4) as u64;
                let mut f_args: [*mut c_void; 13] = [
                    (&mut pb as *mut _) as *mut c_void,
                    (&mut nb as *mut _) as *mut c_void,
                    (&mut sb as *mut _) as *mut c_void,
                    (&mut bo as *mut _) as *mut c_void,
                    (&mut bout as *mut _) as *mut c_void,
                    (&mut pc as *mut _) as *mut c_void,
                    (&mut ac as *mut _) as *mut c_void,
                    (&mut pq as *mut _) as *mut c_void,
                    (&mut pout as *mut _) as *mut c_void,
                    (&mut b3 as *mut _) as *mut c_void,
                    (&mut nqi as *mut _) as *mut c_void,
                    (&mut pmsg as *mut _) as *mut c_void,
                    (&mut pbf16 as *mut _) as *mut c_void,
                ];
                self.launch(stream, f_fused, (1, b_u32), 256, &mut f_args)?;
                mlp_norm_bf16_ready = true;
            } else if let (false, Some(f_dm_m)) = (record_seq, self.fns.depth_mix_multi_b) {
                let mut nqi = 1i32;
                let mut m_args: [*mut c_void; 11] = [
                    (&mut pb as *mut _) as *mut c_void,
                    (&mut nb as *mut _) as *mut c_void,
                    (&mut sb as *mut _) as *mut c_void,
                    (&mut bo as *mut _) as *mut c_void,
                    (&mut bout as *mut _) as *mut c_void,
                    (&mut pc as *mut _) as *mut c_void,
                    (&mut ac as *mut _) as *mut c_void,
                    (&mut pq as *mut _) as *mut c_void,
                    (&mut pout as *mut _) as *mut c_void,
                    (&mut b3 as *mut _) as *mut c_void,
                    (&mut nqi as *mut _) as *mut c_void,
                ];
                self.launch(stream, f_dm_m, (1, b_u32), 256, &mut m_args)?;
            } else {
                let mut args: [*mut c_void; 10] = [
                    (&mut pb as *mut _) as *mut c_void,
                    (&mut nb as *mut _) as *mut c_void,
                    (&mut sb as *mut _) as *mut c_void,
                    (&mut bo as *mut _) as *mut c_void,
                    (&mut bout as *mut _) as *mut c_void,
                    (&mut pc as *mut _) as *mut c_void,
                    (&mut ac as *mut _) as *mut c_void,
                    (&mut pq as *mut _) as *mut c_void,
                    (&mut pout as *mut _) as *mut c_void,
                    (&mut b3 as *mut _) as *mut c_void,
                ];
                self.launch(stream, self.fns.depth_mix_b, (1, b_u32), 256, &mut args)?;
            }
            if crate::generated_low_ir::ink2_flag_set_1208_ir(msg_base_ptr) {
                self.enqueue_ctrl_n_b_inner(
                    stream,
                    self.prefill.layer_workspace.mlp_hidden,
                    msg_base_ptr + 3 * bd_bytes,
                    l.ctrl_mlp.as_ref().unwrap(),
                    1,
                    b_len,
                    mlp_norm_bf16_ready,
                )?;
            }
            if wants_mlp_q8_16 {
                if let Some(f_rn_q8) = self.fns.rmsnorm_d_quant_q8_16_b {
                    let mut pin = self.prefill.layer_workspace.mlp_hidden;
                    let mut pg = l.mlp_norm.ptr;
                    let mut pout = self.prefill.layer_workspace.mlp_hidden;
                    let mut pq8 = self.prefill.d_b_act_codes.ptr;
                    let mut psc = self.prefill.d_b_act_scales.ptr;
                    let mut args: [*mut c_void; 5] = [
                        (&mut pin as *mut _) as *mut c_void,
                        (&mut pg as *mut _) as *mut c_void,
                        (&mut pout as *mut _) as *mut c_void,
                        (&mut pq8 as *mut _) as *mut c_void,
                        (&mut psc as *mut _) as *mut c_void,
                    ];
                    self.launch(stream, f_rn_q8, (1, b_u32), 256, &mut args)?;
                    mlp_q8_16_ready = true;
                }
            }
            if !mlp_q8_16_ready {
                let mut pin = self.prefill.layer_workspace.mlp_hidden;
                let mut pg = l.mlp_norm.ptr;
                let mut pout = self.prefill.layer_workspace.mlp_hidden;
                let mut hg = 1i32;
                let mut args: [*mut c_void; 4] = [
                    (&mut pin as *mut _) as *mut c_void,
                    (&mut pg as *mut _) as *mut c_void,
                    (&mut pout as *mut _) as *mut c_void,
                    (&mut hg as *mut _) as *mut c_void,
                ];
                self.launch(stream, self.fns.rmsnorm_d_b, (b_u32, 1), 256, &mut args)?;
            }
        }

        // 9. Batched BF16 Router + TopK8 + Zero-Atomic Grouped-Expert MoE + Combine!
        if let (true, Some(f_pack), Some(f_tc)) = (
            self.tc_bf16 && self.tc_rows(b_len),
            self.fns.f32_to_bf16_b,
            self.fns.bf16_tc_gemm_b,
        ) {
            let mut px = self.prefill.layer_workspace.mlp_hidden;
            // Disjoint from `mlp_hidden` and `router_logits` inside `pair_output`!
            let mut pbf = self.prefill.layer_workspace.pair_output.ptr
                + (self.prefill.capacity * (D + N_EXP) * 4) as u64;
            let n_vec8 = ((b_len * D) / 8) as i32;
            let mut nv = n_vec8;
            let mut pack_args: [*mut c_void; 3] = [
                (&mut px as *mut _) as *mut c_void,
                (&mut pbf as *mut _) as *mut c_void,
                (&mut nv as *mut _) as *mut c_void,
            ];
            self.launch(
                stream,
                f_pack,
                ((n_vec8 as u32).div_ceil(256), 1),
                256,
                &mut pack_args,
            )?;

            let mut pw = l.router_w.ptr;
            let mut py = self.prefill.layer_workspace.router_logits;
            let mut rows = N_EXP as i32;
            let mut cols = D as i32;
            let mut bi = b_i32;
            let t_blocks = b_u32.div_ceil(64);
            let mut tb = t_blocks as i32;
            let mut gemm_args: [*mut c_void; 7] = [
                (&mut pw as *mut _) as *mut c_void,
                (&mut pbf as *mut _) as *mut c_void,
                (&mut py as *mut _) as *mut c_void,
                (&mut rows as *mut _) as *mut c_void,
                (&mut cols as *mut _) as *mut c_void,
                (&mut bi as *mut _) as *mut c_void,
                (&mut tb as *mut _) as *mut c_void,
            ];
            self.launch(stream, f_tc, (2, t_blocks), 256, &mut gemm_args)?;
        } else {
            let mut pw = l.router_w.ptr;
            let mut px = self.prefill.layer_workspace.mlp_hidden;
            let mut py = self.prefill.layer_workspace.router_logits;
            let mut bi = b_i32;
            let mut args: [*mut c_void; 4] = [
                (&mut pw as *mut _) as *mut c_void,
                (&mut px as *mut _) as *mut c_void,
                (&mut py as *mut _) as *mut c_void,
                (&mut bi as *mut _) as *mut c_void,
            ];
            match (self.fns.bf16_gemv_router_b8, self.fns.bf16_gemv_router_b) {
                (Some(f8), _)
                    if crate::generated_low_ir::ink2_router_gemv_b8_ok_1709_ir(b_len as u64)
                        && self.hot_env.router_gemv
                        && self.hot_env.router_b8 =>
                {
                    self.launch(stream, f8, (N_EXP as u32, 1), 32, &mut args)?
                }
                (_, Some(f))
                    if crate::generated_low_ir::ink2_router_small_b_1208_ir(b_len as u64)
                        && self.hot_env.router_gemv =>
                {
                    self.launch(stream, f, (N_EXP as u32, b_u32.div_ceil(4)), 32, &mut args)?
                }
                _ if !crate::generated_low_ir::ink2_router_small_b_1208_ir(b_len as u64)
                    && self.fns.bf16_router_regx_b.is_some()
                    && self.hot_env.router_regx =>
                {
                    self.launch(
                        stream,
                        self.fns.bf16_router_regx_b.unwrap(),
                        (2, b_u32),
                        256,
                        &mut args,
                    )?
                }
                _ => self.launch(
                    stream,
                    self.fns.bf16_gemm_router_b,
                    (16, b_u32.div_ceil(4)),
                    256,
                    &mut args,
                )?,
            }
        }
        // Speculative verify: top-8 and the active-expert groups in one CTA.
        let fused_groups = if self.verify_moe
            && b_len <= MAX_MS_ROWS
            && self.fns.build_expert_groups_active_b.is_some()
            && self.hot_env.topk_groups
        {
            if let (true, Some(f_par)) = (
                self.par_topk && self.hot_env.topk_groups_par,
                self.fns.router_topk8_groups_par_b,
            ) {
                Some((f_par, 1024u32))
            } else if b_len <= crate::generated_spec::INK2_DF2_BLOCK_SSOT {
                self.fns.router_topk8_groups_b.map(|f| (f, 256u32))
            } else {
                None
            }
        } else {
            None
        };
        if let Some((f_fused, fused_block)) = fused_groups {
            let mut pl = self.prefill.layer_workspace.router_logits;
            let mut pb = l.router_bias.ptr;
            let mut pids = self.prefill.d_b_sel_ids.ptr;
            let mut pwts = self.prefill.d_b_sel_wts.ptr;
            let mut pcnt = self.d_b_exp_counts.ptr;
            let mut ptok = self.prefill.d_b_exp_toks.ptr;
            let mut ppair = self.prefill.d_b_exp_pairs.ptr;
            let mut pact_exps = self.d_b_active_exps.ptr;
            let mut bi = b_i32;
            let mut args: [*mut c_void; 9] = [
                (&mut pl as *mut _) as *mut c_void,
                (&mut pb as *mut _) as *mut c_void,
                (&mut pids as *mut _) as *mut c_void,
                (&mut pwts as *mut _) as *mut c_void,
                (&mut pcnt as *mut _) as *mut c_void,
                (&mut ptok as *mut _) as *mut c_void,
                (&mut ppair as *mut _) as *mut c_void,
                (&mut pact_exps as *mut _) as *mut c_void,
                (&mut bi as *mut _) as *mut c_void,
            ];
            self.launch(stream, f_fused, (1, 1), fused_block, &mut args)?;
        } else {
            let mut pl = self.prefill.layer_workspace.router_logits;
            let mut pb = l.router_bias.ptr;
            let mut pids = self.prefill.d_b_sel_ids.ptr;
            let mut pwts = self.prefill.d_b_sel_wts.ptr;
            let mut args: [*mut c_void; 4] = [
                (&mut pl as *mut _) as *mut c_void,
                (&mut pb as *mut _) as *mut c_void,
                (&mut pids as *mut _) as *mut c_void,
                (&mut pwts as *mut _) as *mut c_void,
            ];
            if let (true, Some(f_par_b)) = (self.par_topk, self.fns.router_topk8_par_b) {
                self.launch(stream, f_par_b, (b_u32, 1), 512, &mut args)?;
            } else {
                self.launch(stream, self.fns.router_topk8_b, (b_u32, 1), 32, &mut args)?;
            }
        }
        // Opt-in Per-Expert Hessian-LDLQ-H calibration capture (#436; `None` during normal inference).
        if let Some(calib) = self.moe_calib_capture.borrow_mut().as_mut() {
            self.ctx.sync_compute()?;
            let mut h_x = vec![0.0f32; b_len * D];
            let mut h_ids = vec![0i32; b_len * TOP_K];
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyDtoH_v2)(
                        h_x.as_mut_ptr().cast(),
                        self.prefill.layer_workspace.mlp_hidden,
                        b_len * D * 4,
                    ),
                    "DtoH(calib mlp_hidden)",
                )?;
                check_cu(
                    (self.ctx.api.cuMemcpyDtoH_v2)(
                        h_ids.as_mut_ptr().cast(),
                        self.prefill.d_b_sel_ids.ptr,
                        b_len * TOP_K * 4,
                    ),
                    "DtoH(calib d_b_sel_ids)",
                )?;
            }
            if let Some(layer_buf) = calib.layers.get_mut(il) {
                layer_buf.n_tokens += b_len;
                layer_buf.x_bf16.reserve(b_len * D);
                for &v in &h_x {
                    layer_buf.x_bf16.push(f32_to_bf16_rn(v));
                }
                layer_buf.topk_ids.reserve(b_len * TOP_K);
                for &id in &h_ids {
                    layer_buf
                        .topk_ids
                        .push(id.clamp(0, (N_EXP - 1) as i32) as u16);
                }
            }
        }
        let mut active_groups_ready = fused_groups.is_some();
        if active_groups_ready {
            // Groups were built by `ink2_router_topk8_groups_b`.
        } else if let (true, Some(f_act)) = (
            self.verify_moe && b_len <= MAX_MS_ROWS,
            self.fns.build_expert_groups_active_b,
        ) {
            let mut pids = self.prefill.d_b_sel_ids.ptr;
            let mut pcnt = self.d_b_exp_counts.ptr;
            let mut ptok = self.prefill.d_b_exp_toks.ptr;
            let mut ppair = self.prefill.d_b_exp_pairs.ptr;
            let mut pact_exps = self.d_b_active_exps.ptr;
            let mut bi = b_i32;
            let mut args: [*mut c_void; 6] = [
                (&mut pids as *mut _) as *mut c_void,
                (&mut pcnt as *mut _) as *mut c_void,
                (&mut ptok as *mut _) as *mut c_void,
                (&mut ppair as *mut _) as *mut c_void,
                (&mut pact_exps as *mut _) as *mut c_void,
                (&mut bi as *mut _) as *mut c_void,
            ];
            self.launch(stream, f_act, (1, 1), 128, &mut args)?;
            active_groups_ready = true;
        } else {
            let mut pids = self.prefill.d_b_sel_ids.ptr;
            let mut pcnt = self.d_b_exp_counts.ptr;
            let mut ptok = self.prefill.d_b_exp_toks.ptr;
            let mut ppair = self.prefill.d_b_exp_pairs.ptr;
            let mut bi = b_i32;
            let mut args: [*mut c_void; 5] = [
                (&mut pids as *mut _) as *mut c_void,
                (&mut pcnt as *mut _) as *mut c_void,
                (&mut ptok as *mut _) as *mut c_void,
                (&mut ppair as *mut _) as *mut c_void,
                (&mut bi as *mut _) as *mut c_void,
            ];
            // One CTA per expert (`_par_b`) beyond speculative-verify sizes: the single CTA scans
            // all `8 B` selections per expert serially (C=64: 14 us of a 41 ms round). For
            // `b_len <= 64` its `expert_map_offset` layout equals the single-CTA `ex * 64 + rank`,
            // and both list each expert's pairs in input order, so the groups are identical.
            let (kernel, grid_x, block_x) =
                if !crate::generated_low_ir::ink2_is_spec_batch_1208_ir(b_len as u64) {
                    if let Some(f_par) = self.fns.build_expert_groups_par_b {
                        (f_par, N_EXP as u32, 256)
                    } else {
                        (
                            self.fns
                                .build_expert_groups_wide_b
                                .ok_or("wide expert grouping unavailable")?,
                            N_EXP as u32 / 4,
                            128,
                        )
                    }
                } else {
                    (self.fns.build_expert_groups_b, 1, 128)
                };
            self.launch(stream, kernel, (grid_x, 1), block_x, &mut args)?;
        }

        let mut moe_wrote_f16 = false;
        let mut moe_fused_conv_done = false;
        let allow_verify_down_conv = self.ms_rows.get() == 0
            && b_len <= 8
            && self.hot_env.verify_down_conv.unwrap_or(b_len == 1);
        let mlp_seq_ptr = if record_seq {
            slot_seq_base + (4352 * CONV_SEQ_STEPS * 4) as u64
        } else {
            0
        };
        let mut moe_flist_combined = false;
        match &l.expert_scales {
            ExpertScales::Nvfp4 { s13, a13, s2, a2 } => {
                let (opt_up, opt_dn, nvfp4_grid_x, nvfp4_block, nvfp4_tile_toks, nvfp4_smem) =
                    if b_len >= self.nvfp4_t160_min
                        && self
                            .gate_stage_cache
                            .get(il)
                            .and_then(Option::as_ref)
                            .is_none()
                        && s13.kernels.nvfp4_tc_up_situ_t160.is_some()
                        && s2.kernels.nvfp4_tc_down_t160.is_some()
                    {
                        (
                            s13.kernels.nvfp4_tc_up_situ_t160,
                            s2.kernels.nvfp4_tc_down_t160,
                            12u32,
                            384u32,
                            160usize,
                            57_616u32,
                        )
                    } else {
                        (
                            s13.kernels.nvfp4_tc_up_situ,
                            s2.kernels.nvfp4_tc_down,
                            9u32,
                            512u32,
                            128usize,
                            62_480u32,
                        )
                    };
                if let (true, Some(f_q2), Some(f_gather), Some(f_up), Some(f_dn)) = (
                    has_nvfp4_tc,
                    self.fns.quant_nvfp4_2term_b,
                    self.fns.gather_nvfp4_sorted_b,
                    opt_up,
                    opt_dn,
                ) {
                    let nvfp4_1term = b_len >= 512
                        && nvfp4_tile_toks == 128
                        && self.fns.quant_nvfp4_2term_1p_b.is_some()
                        && self.hot_env.nvfp4_prefill_1term;
                    // Quantize `mlp_hidden` (`[b_len, D]`) into `(codes, ue4m3_scales, gs)` inside `(d_b_act_codes, d_b_act_scales)`
                    let gs_up_ptr = self.prefill.d_b_act_scales.ptr + (b_len * (D / 8)) as u64;
                    {
                        let mut px = self.prefill.layer_workspace.mlp_hidden;
                        let mut pcodes = self.prefill.d_b_act_codes.ptr;
                        let mut psc = self.prefill.d_b_act_scales.ptr;
                        let mut pgs = gs_up_ptr;
                        let mut nr = b_i32;
                        let mut cols = if nvfp4_1term { -(D as i32) } else { D as i32 };
                        let mut q_args: [*mut c_void; 6] = [
                            (&mut px as *mut _) as *mut c_void,
                            (&mut pcodes as *mut _) as *mut c_void,
                            (&mut psc as *mut _) as *mut c_void,
                            (&mut pgs as *mut _) as *mut c_void,
                            (&mut nr as *mut _) as *mut c_void,
                            (&mut cols as *mut _) as *mut c_void,
                        ];
                        if let Some(f_q2_1p) = self.fns.quant_nvfp4_2term_1p_b {
                            self.launch(stream, f_q2_1p, (b_u32, 1), 160, &mut q_args)?;
                        } else {
                            self.launch(stream, f_q2, (b_u32.div_ceil(4), 1), 128, &mut q_args)?;
                        }
                    }

                    // Pre-gather `[b_len, D]` 2-term NVFP4 activations ONCE into contiguous `sorted_base` order inside `pair_output`!
                    let gather_tiles = (pair_rows.div_ceil(128) + N_EXP) as u32;
                    let nvfp4_tiles = (pair_rows.div_ceil(nvfp4_tile_toks) + N_EXP) as u32;
                    let sorted_codes_ptr = self.prefill.layer_workspace.pair_output.ptr;
                    let sorted_sc_ptr = sorted_codes_ptr + (pair_rows * D) as u64;
                    let sorted_gs_ptr = sorted_sc_ptr + (pair_rows * (D / 8)) as u64;
                    {
                        let mut psrc_c = self.prefill.d_b_act_codes.ptr | u64::from(nvfp4_1term);
                        let mut psrc_s = self.prefill.d_b_act_scales.ptr;
                        let mut psrc_g = gs_up_ptr;
                        let mut pcnt = self.d_b_exp_counts.ptr;
                        let mut ptok = self.prefill.d_b_exp_toks.ptr;
                        let mut pdst_c = sorted_codes_ptr;
                        let mut pdst_s = sorted_sc_ptr;
                        let mut pdst_g = sorted_gs_ptr;
                        let mut g_args: [*mut c_void; 8] = [
                            (&mut psrc_c as *mut _) as *mut c_void,
                            (&mut psrc_s as *mut _) as *mut c_void,
                            (&mut psrc_g as *mut _) as *mut c_void,
                            (&mut pcnt as *mut _) as *mut c_void,
                            (&mut ptok as *mut _) as *mut c_void,
                            (&mut pdst_c as *mut _) as *mut c_void,
                            (&mut pdst_s as *mut _) as *mut c_void,
                            (&mut pdst_g as *mut _) as *mut c_void,
                        ];
                        self.launch(stream, f_gather, (1, gather_tiles), 256, &mut g_args)?;
                    }

                    let mut psorted_c = sorted_codes_ptr;
                    let mut psorted_s = sorted_sc_ptr;
                    let mut psorted_g = sorted_gs_ptr;
                    let mut pcnt = self.d_b_exp_counts.ptr;
                    let mut ptok = self.prefill.d_b_exp_toks.ptr;
                    let mut ppair = self.prefill.d_b_exp_pairs.ptr;
                    let mut pact = self.prefill.d_b_activations.ptr;
                    let mut ps13 = s13.buffer.ptr;
                    let mut pa13 = a13.ptr;
                    let stage_exps = (avail_stage / EXP_W13_BYTES).min(N_EXP);
                    let f_up_spilled = if nvfp4_1term {
                        self.fns
                            .packed_experts
                            .as_ref()
                            .filter(|pk| pk.nvfp4_tc_up_situ == Some(f_up))
                            .and(self.fns.nvfp4_tc_up_situ_1term_k128)
                            .unwrap_or(f_up)
                    } else {
                        f_up
                    };
                    if let (TierBuf::HostPinned(hp), true) = (w13, use_async_w13_pingpong) {
                        if let Some(pf) = pf_opt {
                            unsafe {
                                check_cu(
                                    (self.ctx.api.cuStreamWaitEvent)(stream, pf.ready_ev, 0),
                                    "cuStreamWaitEvent(comp_wait_w13_pf)",
                                )?;
                            }
                            let mut pw13 = pf.buf.ptr;
                            let mut eb = 0i32;
                            let mut ee = encode_nvfp4_exp_end(pf_n, nvfp4_1term);
                            let mut up_args: [*mut c_void; 12] = [
                                (&mut pw13 as *mut _) as *mut c_void,
                                (&mut ps13 as *mut _) as *mut c_void,
                                (&mut pa13 as *mut _) as *mut c_void,
                                (&mut psorted_c as *mut _) as *mut c_void,
                                (&mut psorted_s as *mut _) as *mut c_void,
                                (&mut psorted_g as *mut _) as *mut c_void,
                                (&mut pcnt as *mut _) as *mut c_void,
                                (&mut ptok as *mut _) as *mut c_void,
                                (&mut ppair as *mut _) as *mut c_void,
                                (&mut eb as *mut _) as *mut c_void,
                                (&mut ee as *mut _) as *mut c_void,
                                (&mut pact as *mut _) as *mut c_void,
                            ];
                            self.launch_smem(
                                stream,
                                f_up_spilled,
                                (nvfp4_grid_x, nvfp4_tiles),
                                nvfp4_block,
                                nvfp4_smem,
                                &mut up_args,
                            )?;
                            unsafe {
                                check_cu(
                                    (self.ctx.api.cuEventRecord)(pf.consumed_ev, stream),
                                    "cuEventRecord(w13_pf_consumed)",
                                )?;
                            }
                        }
                        // Double-buffered `h2d_stream` + `compute_stream` ping-pong overlap for `[pf_n .. N_EXP)`!
                        let mut batch_idx = 0usize;
                        let mut exp_begin = pf_n;
                        while crate::generated_low_ir::ink2_expert_loop_active_1208_ir(
                            exp_begin as u64,
                        ) {
                            let slot = batch_idx & 1;
                            let exp_end = (exp_begin + pingpong_exps).min(N_EXP);
                            let cur_stage_ptr = stage_ptr + (slot * half_stage_bytes) as u64;
                            unsafe {
                                check_cu(
                                    (self.ctx.api.cuStreamWaitEvent)(
                                        stream,
                                        self.stage_events.h2d_ready[slot],
                                        0,
                                    ),
                                    "cuStreamWaitEvent(comp_wait_w13_h2d)",
                                )?;
                            }
                            let mut pw13 = cur_stage_ptr;
                            let mut eb = exp_begin as i32;
                            let mut ee = encode_nvfp4_exp_end(exp_end, nvfp4_1term);
                            let mut up_args: [*mut c_void; 12] = [
                                (&mut pw13 as *mut _) as *mut c_void,
                                (&mut ps13 as *mut _) as *mut c_void,
                                (&mut pa13 as *mut _) as *mut c_void,
                                (&mut psorted_c as *mut _) as *mut c_void,
                                (&mut psorted_s as *mut _) as *mut c_void,
                                (&mut psorted_g as *mut _) as *mut c_void,
                                (&mut pcnt as *mut _) as *mut c_void,
                                (&mut ptok as *mut _) as *mut c_void,
                                (&mut ppair as *mut _) as *mut c_void,
                                (&mut eb as *mut _) as *mut c_void,
                                (&mut ee as *mut _) as *mut c_void,
                                (&mut pact as *mut _) as *mut c_void,
                            ];
                            self.launch_smem(
                                stream,
                                f_up_spilled,
                                (nvfp4_grid_x, nvfp4_tiles),
                                nvfp4_block,
                                nvfp4_smem,
                                &mut up_args,
                            )?;
                            let next2_begin = exp_begin + 2 * pingpong_exps;
                            if crate::generated_low_ir::ink2_expert_loop_active_1208_ir(
                                next2_begin as u64,
                            ) {
                                let next2_end = (next2_begin + pingpong_exps).min(N_EXP);
                                unsafe {
                                    check_cu(
                                        (self.ctx.api.cuEventRecord)(
                                            self.stage_events.comp_done[slot],
                                            stream,
                                        ),
                                        "cuEventRecord(w13_comp_done)",
                                    )?;
                                    check_cu(
                                        (self.ctx.api.cuStreamWaitEvent)(
                                            self.ctx.h2d_stream,
                                            self.stage_events.comp_done[slot],
                                            0,
                                        ),
                                        "cuStreamWaitEvent(h2d_wait_comp_done)",
                                    )?;
                                    check_cu(
                                        (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                            cur_stage_ptr,
                                            hp.host_ptr.add(next2_begin * EXP_W13_BYTES).cast(),
                                            (next2_end - next2_begin) * EXP_W13_BYTES,
                                            self.ctx.h2d_stream,
                                        ),
                                        "HtoD(w13_pingpong_next)",
                                    )?;
                                    check_cu(
                                        (self.ctx.api.cuEventRecord)(
                                            self.stage_events.h2d_ready[slot],
                                            self.ctx.h2d_stream,
                                        ),
                                        "cuEventRecord(w13_next_ready)",
                                    )?;
                                }
                            }
                            exp_begin = exp_end;
                            batch_idx += 1;
                        }
                        if let (Some(pf), Some(next_il)) = (pf_opt, next_spilled_il) {
                            if let TierBuf::HostPinned(hp_next) = &self.expert_weights[next_il][0] {
                                unsafe {
                                    check_cu(
                                        (self.ctx.api.cuStreamWaitEvent)(
                                            self.ctx.h2d_stream,
                                            pf.consumed_ev,
                                            0,
                                        ),
                                        "cuStreamWaitEvent(h2d_wait_pf_consumed)",
                                    )?;
                                    check_cu(
                                        (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                            pf.buf.ptr,
                                            hp_next.host_ptr.cast(),
                                            pf_n * EXP_W13_BYTES,
                                            self.ctx.h2d_stream,
                                        ),
                                        "HtoD(w13_prefetch_next)",
                                    )?;
                                    check_cu(
                                        (self.ctx.api.cuEventRecord)(
                                            pf.ready_ev,
                                            self.ctx.h2d_stream,
                                        ),
                                        "cuEventRecord(w13_pf_ready_next)",
                                    )?;
                                }
                            }
                        }
                    } else if let (TierBuf::HostPinned(hp), true) = (
                        w13,
                        crate::generated_low_ir::ink2_stage_exps_ready_1208_ir(stage_exps as u64),
                    ) {
                        let mut exp_begin = 0usize;
                        while crate::generated_low_ir::ink2_expert_loop_active_1208_ir(
                            exp_begin as u64,
                        ) {
                            let exp_end = (exp_begin + stage_exps).min(N_EXP);
                            unsafe {
                                check_cu(
                                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                        stage_ptr,
                                        hp.host_ptr.add(exp_begin * EXP_W13_BYTES).cast(),
                                        (exp_end - exp_begin) * EXP_W13_BYTES,
                                        stream,
                                    ),
                                    "HtoD(spilled_w13_stage)",
                                )?;
                            }
                            let mut pw13 = stage_ptr;
                            let mut eb = exp_begin as i32;
                            let mut ee = encode_nvfp4_exp_end(exp_end, nvfp4_1term);
                            let mut up_args: [*mut c_void; 12] = [
                                (&mut pw13 as *mut _) as *mut c_void,
                                (&mut ps13 as *mut _) as *mut c_void,
                                (&mut pa13 as *mut _) as *mut c_void,
                                (&mut psorted_c as *mut _) as *mut c_void,
                                (&mut psorted_s as *mut _) as *mut c_void,
                                (&mut psorted_g as *mut _) as *mut c_void,
                                (&mut pcnt as *mut _) as *mut c_void,
                                (&mut ptok as *mut _) as *mut c_void,
                                (&mut ppair as *mut _) as *mut c_void,
                                (&mut eb as *mut _) as *mut c_void,
                                (&mut ee as *mut _) as *mut c_void,
                                (&mut pact as *mut _) as *mut c_void,
                            ];
                            self.launch_smem(
                                stream,
                                f_up_spilled,
                                (nvfp4_grid_x, nvfp4_tiles),
                                nvfp4_block,
                                nvfp4_smem,
                                &mut up_args,
                            )?;
                            exp_begin = exp_end;
                        }
                    } else {
                        let direct = if self.ternary_up_scratch.is_none()
                            || !matches!(w13, TierBuf::Vram(_))
                        {
                            None
                        } else if crate::generated_low_ir::ink2_nvfp4_t160_tile_1208_ir(
                            nvfp4_tile_toks as u64,
                        ) {
                            s13.kernels.ternary_tc_up_t160
                        } else {
                            s13.kernels.ternary_tc_up
                        };
                        let cached = self
                            .gate_stage_cache
                            .get(il)
                            .and_then(Option::as_ref)
                            .filter(|_| nvfp4_tile_toks == 128)
                            .zip(s13.kernels.nvfp4_tc_up_stage);
                        let (mut f_up, mut pw13) = if let Some((buf, kernel)) = cached {
                            (kernel, buf.ptr)
                        } else if let Some(kernel) = direct {
                            (kernel, w13.ptr())
                        } else {
                            (f_up, self.raw_nvfp4_up(stream, w13)?)
                        };
                        if nvfp4_1term {
                            if let Some(ref pk) = self.fns.packed_experts {
                                if pk.nvfp4_tc_up_stage == Some(f_up) {
                                    if let Some(k128) = self.fns.nvfp4_tc_up_stage_1term_k128 {
                                        f_up = k128;
                                    }
                                } else if pk.nvfp4_tc_up_situ == Some(f_up) {
                                    if let Some(k128) = self.fns.nvfp4_tc_up_situ_1term_k128 {
                                        f_up = k128;
                                    }
                                }
                            }
                        }
                        let mut eb = 0i32;
                        let mut ee = encode_nvfp4_exp_end(N_EXP, nvfp4_1term);
                        let mut up_args: [*mut c_void; 12] = [
                            (&mut pw13 as *mut _) as *mut c_void,
                            (&mut ps13 as *mut _) as *mut c_void,
                            (&mut pa13 as *mut _) as *mut c_void,
                            (&mut psorted_c as *mut _) as *mut c_void,
                            (&mut psorted_s as *mut _) as *mut c_void,
                            (&mut psorted_g as *mut _) as *mut c_void,
                            (&mut pcnt as *mut _) as *mut c_void,
                            (&mut ptok as *mut _) as *mut c_void,
                            (&mut ppair as *mut _) as *mut c_void,
                            (&mut eb as *mut _) as *mut c_void,
                            (&mut ee as *mut _) as *mut c_void,
                            (&mut pact as *mut _) as *mut c_void,
                        ];
                        self.launch_smem(
                            stream,
                            f_up,
                            (nvfp4_grid_x, nvfp4_tiles),
                            nvfp4_block,
                            nvfp4_smem,
                            &mut up_args,
                        )?;
                    }

                    // Quantize `d_b_activations` (`[b_len * TOP_K, FF]`) into 2-term `(codes, ue4m3_scales, gs)`
                    let gs_dn_ptr = self.prefill.d_b_act_scales.ptr + (pair_rows * (FF / 8)) as u64;
                    let mut pxq = self.prefill.d_b_act_codes.ptr;
                    let mut pxs = self.prefill.d_b_act_scales.ptr;
                    {
                        let mut px = self.prefill.d_b_activations.ptr | u64::from(nvfp4_1term);
                        let mut pcodes = pxq;
                        let mut psc = pxs;
                        let mut pgs = gs_dn_ptr;
                        let mut nr = pair_rows as i32;
                        let mut cols = if nvfp4_1term { -(FF as i32) } else { FF as i32 };
                        let mut q_args: [*mut c_void; 6] = [
                            (&mut px as *mut _) as *mut c_void,
                            (&mut pcodes as *mut _) as *mut c_void,
                            (&mut psc as *mut _) as *mut c_void,
                            (&mut pgs as *mut _) as *mut c_void,
                            (&mut nr as *mut _) as *mut c_void,
                            (&mut cols as *mut _) as *mut c_void,
                        ];
                        if let Some(f_q2_1p) = self.fns.quant_nvfp4_2term_1p_b {
                            self.launch(stream, f_q2_1p, (pair_rows as u32, 1), 96, &mut q_args)?;
                        } else {
                            self.launch(
                                stream,
                                f_q2,
                                ((pair_rows as u32).div_ceil(4), 1),
                                128,
                                &mut q_args,
                            )?;
                        }
                    }
                    let mut pxgs_dn = gs_dn_ptr;
                    let mut ppy = self.prefill.layer_workspace.pair_output.ptr;
                    let mut ps2 = s2.buffer.ptr;
                    let mut pa2 = a2.ptr;
                    let w2_stage_ptr = (ppy + (pair_rows * D * 2) as u64 + 4095) & !4095;
                    let w2_stage_exps =
                        (pair_end.saturating_sub(w2_stage_ptr) as usize / EXP_W2_BYTES).min(N_EXP);
                    if let (TierBuf::HostPinned(hp2), true) =
                        (w2, !self.ternary_down_layers[il] && w2_stage_exps >= 4)
                    {
                        let f_dn_spilled = if nvfp4_1term {
                            self.fns
                                .packed_experts
                                .as_ref()
                                .filter(|pk| pk.nvfp4_tc_down == Some(f_dn))
                                .and(self.fns.nvfp4_tc_down_1term_k128)
                                .unwrap_or(f_dn)
                        } else {
                            f_dn
                        };
                        let mut exp_begin = 0usize;
                        while crate::generated_low_ir::ink2_expert_loop_active_1208_ir(
                            exp_begin as u64,
                        ) {
                            let exp_end = (exp_begin + w2_stage_exps).min(N_EXP);
                            unsafe {
                                check_cu(
                                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                        w2_stage_ptr,
                                        hp2.host_ptr.add(exp_begin * EXP_W2_BYTES).cast(),
                                        (exp_end - exp_begin) * EXP_W2_BYTES,
                                        stream,
                                    ),
                                    "HtoD(spilled_w2_stage)",
                                )?;
                            }
                            let mut pw2 = w2_stage_ptr;
                            let mut eb = exp_begin as i32;
                            let mut ee = encode_nvfp4_exp_end(exp_end, nvfp4_1term);
                            let mut dn_args: [*mut c_void; 11] = [
                                (&mut pw2 as *mut _) as *mut c_void,
                                (&mut ps2 as *mut _) as *mut c_void,
                                (&mut pa2 as *mut _) as *mut c_void,
                                (&mut pxq as *mut _) as *mut c_void,
                                (&mut pxs as *mut _) as *mut c_void,
                                (&mut pxgs_dn as *mut _) as *mut c_void,
                                (&mut pcnt as *mut _) as *mut c_void,
                                (&mut ppair as *mut _) as *mut c_void,
                                (&mut eb as *mut _) as *mut c_void,
                                (&mut ee as *mut _) as *mut c_void,
                                (&mut ppy as *mut _) as *mut c_void,
                            ];
                            self.launch_smem(
                                stream,
                                f_dn_spilled,
                                (nvfp4_grid_x, nvfp4_tiles),
                                nvfp4_block,
                                nvfp4_smem,
                                &mut dn_args,
                            )?;
                            exp_begin = exp_end;
                        }
                    } else {
                        let direct = if !self.ternary_down_layers[il] {
                            None
                        } else if crate::generated_low_ir::ink2_nvfp4_t160_tile_1208_ir(
                            nvfp4_tile_toks as u64,
                        ) {
                            s2.kernels.ternary_tc_down_t160
                        } else {
                            s2.kernels.ternary_tc_down
                        };
                        let (mut f_dn, mut pw2) = if let Some(kernel) = direct {
                            (kernel, w2.ptr())
                        } else {
                            (f_dn, self.raw_nvfp4_down(il, stream, w2)?)
                        };
                        if nvfp4_1term {
                            if let Some(ref pk) = self.fns.packed_experts {
                                if pk.nvfp4_tc_down == Some(f_dn) {
                                    if let Some(k128) = self.fns.nvfp4_tc_down_1term_k128 {
                                        f_dn = k128;
                                    }
                                }
                            }
                        }
                        let mut eb = 0i32;
                        let mut ee = encode_nvfp4_exp_end(N_EXP, nvfp4_1term);
                        let mut dn_args: [*mut c_void; 11] = [
                            (&mut pw2 as *mut _) as *mut c_void,
                            (&mut ps2 as *mut _) as *mut c_void,
                            (&mut pa2 as *mut _) as *mut c_void,
                            (&mut pxq as *mut _) as *mut c_void,
                            (&mut pxs as *mut _) as *mut c_void,
                            (&mut pxgs_dn as *mut _) as *mut c_void,
                            (&mut pcnt as *mut _) as *mut c_void,
                            (&mut ppair as *mut _) as *mut c_void,
                            (&mut eb as *mut _) as *mut c_void,
                            (&mut ee as *mut _) as *mut c_void,
                            (&mut ppy as *mut _) as *mut c_void,
                        ];
                        self.launch_smem(
                            stream,
                            f_dn,
                            (nvfp4_grid_x, nvfp4_tiles),
                            nvfp4_block,
                            nvfp4_smem,
                            &mut dn_args,
                        )?;
                    }
                    moe_wrote_f16 = true;
                } else if crate::generated_low_ir::ink2_verify_active_groups_1208_ir(
                    active_groups_ready,
                    b_len as u64,
                ) {
                    let ternary_up =
                        self.ternary_up_scratch.is_some() && matches!(w13, TierBuf::Vram(_));
                    let stage_cached = self
                        .gate_stage_cache
                        .get(il)
                        .and_then(Option::as_ref)
                        .filter(|_| !ternary_up)
                        .zip(self.fns.single_gate);
                    let opt_vup = if ternary_up && s13.kernels.ternary_verify_up.is_some() {
                        s13.kernels.ternary_verify_up
                    } else if let Some((_, sg)) = stage_cached {
                        Some(sg.verify)
                    } else {
                        s13.kernels.nvfp4_dp4a_verify_up_half_q8
                    };
                    let ternary_dn = self.ternary_down_layers[il];
                    let opt_vdn_conv = if !allow_verify_down_conv {
                        None
                    } else if ternary_dn {
                        s2.kernels.ternary_verify_down_conv
                    } else {
                        s2.kernels.nvfp4_dp4a_verify_down_conv
                    };
                    let opt_vdn_pair = if ternary_dn && s2.kernels.ternary_verify_down.is_some() {
                        s2.kernels.ternary_verify_down
                    } else {
                        s2.kernels.nvfp4_dp4a_verify_down
                    };
                    if let (Some(f_vup), true) =
                        (opt_vup, opt_vdn_conv.is_some() || opt_vdn_pair.is_some())
                    {
                        if !mlp_q8_16_ready {
                            self.enqueue_quant_q8_16_b(
                                stream,
                                self.prefill.layer_workspace.mlp_hidden,
                                b_len,
                                D,
                            )?;
                        }
                        let max_active = (b_len * TOP_K).min(N_EXP) as u32;
                        let mut ps13 = s13.buffer.ptr;
                        let mut pa13 = a13.ptr;
                        let mut pxq = self.prefill.d_b_act_codes.ptr;
                        let mut pxs = self.prefill.d_b_act_scales.ptr;
                        let mut pact_exps = self.d_b_active_exps.ptr;
                        let mut pcnt = self.d_b_exp_counts.ptr;
                        let mut ptok = self.prefill.d_b_exp_toks.ptr;
                        let mut ppair = self.prefill.d_b_exp_pairs.ptr;
                        // Stage quantized intermediate `[B * 8, FF]` inside disjoint `d_b_activations` (`>= 2.25 MiB`)!
                        let mut pout_q8 = self.prefill.d_b_activations.ptr;
                        let mut pout_sc =
                            pout_q8 + (b_len.max(MAX_SPEC_TOKENS) * TOP_K * FF) as u64;
                        let mut used_hot_pool_vup = false;
                        if matches!(w13, TierBuf::HostPinned(_))
                            && !ternary_up
                            && stage_cached.is_none()
                        {
                            if let Some(ref pool_cell) = self.hot_expert_pool {
                                let pool = pool_cell.borrow();
                                if let (Some(si), Some(f_stage), Some(f_vlut)) = (
                                    pool.layer_to_spilled[il],
                                    self.fns.stage_cold_nvfp4_w13_b,
                                    s13.kernels.nvfp4_dp4a_verify_up_lut_q8,
                                ) {
                                    let mut ppool = pool.d_pool.ptr;
                                    let mut pcold = pool.cold_stage_ptr(
                                        &self.prefill.layer_workspace.pair_output,
                                        self.prefill.capacity,
                                    )?;
                                    let mut plut = pool.slot_lut_ptr(si);
                                    let mut phits = pool.hit_counts_ptr(si);
                                    let mut phost = w13.ptr();
                                    let tile_cap = crate::generated_spec::INK2_HOT_POOL_COLD_STAGE_SLOTS_1711_SSOT as u32;
                                    let mut a_off = 0u32;
                                    while a_off < max_active {
                                        let tile_n = (max_active - a_off).min(tile_cap);
                                        let mut pact_tile = pact_exps + (a_off as u64) * 4;
                                        let mut stage_args: [*mut c_void; 5] = [
                                            (&mut phost as *mut _) as *mut c_void,
                                            (&mut pact_tile as *mut _) as *mut c_void,
                                            (&mut plut as *mut _) as *mut c_void,
                                            (&mut pcold as *mut _) as *mut c_void,
                                            (&mut phits as *mut _) as *mut c_void,
                                        ];
                                        self.launch(
                                            stream,
                                            f_stage,
                                            (32, tile_n),
                                            256,
                                            &mut stage_args,
                                        )?;
                                        let mut lut_args: [*mut c_void; 13] = [
                                            (&mut ppool as *mut _) as *mut c_void,
                                            (&mut pcold as *mut _) as *mut c_void,
                                            (&mut plut as *mut _) as *mut c_void,
                                            (&mut ps13 as *mut _) as *mut c_void,
                                            (&mut pa13 as *mut _) as *mut c_void,
                                            (&mut pxq as *mut _) as *mut c_void,
                                            (&mut pxs as *mut _) as *mut c_void,
                                            (&mut pact_tile as *mut _) as *mut c_void,
                                            (&mut pcnt as *mut _) as *mut c_void,
                                            (&mut ptok as *mut _) as *mut c_void,
                                            (&mut ppair as *mut _) as *mut c_void,
                                            (&mut pout_q8 as *mut _) as *mut c_void,
                                            (&mut pout_sc as *mut _) as *mut c_void,
                                        ];
                                        self.launch(
                                            stream,
                                            f_vlut,
                                            (72, tile_n),
                                            512,
                                            &mut lut_args,
                                        )?;
                                        a_off += tile_n;
                                    }
                                    used_hot_pool_vup = true;
                                }
                            }
                        }
                        if !used_hot_pool_vup {
                            let mut pw13 = if ternary_up && s13.kernels.ternary_verify_up.is_some()
                            {
                                w13.ptr()
                            } else if let Some((buf, _)) = stage_cached {
                                buf.ptr
                            } else {
                                self.raw_nvfp4_up(stream, w13)?
                            };
                            let mut up_args: [*mut c_void; 11] = [
                                (&mut pw13 as *mut _) as *mut c_void,
                                (&mut ps13 as *mut _) as *mut c_void,
                                (&mut pa13 as *mut _) as *mut c_void,
                                (&mut pxq as *mut _) as *mut c_void,
                                (&mut pxs as *mut _) as *mut c_void,
                                (&mut pact_exps as *mut _) as *mut c_void,
                                (&mut pcnt as *mut _) as *mut c_void,
                                (&mut ptok as *mut _) as *mut c_void,
                                (&mut ppair as *mut _) as *mut c_void,
                                (&mut pout_q8 as *mut _) as *mut c_void,
                                (&mut pout_sc as *mut _) as *mut c_void,
                            ];
                            self.launch(stream, f_vup, (72, max_active), 512, &mut up_args)?;
                        }

                        let mut ps2 = s2.buffer.ptr;
                        let mut pa2 = a2.ptr;
                        if let Some(f_vdn_c) = opt_vdn_conv {
                            let mut pw2 = w2.ptr();
                            let mut pwts = self.prefill.d_b_sel_wts.ptr;
                            let mut pwc = l.mlp_conv4.ptr;
                            let mut phist = st.hist_mlp_at(self.cur_seq);
                            let mut pcur = self.prefill.d_b_cur.ptr;
                            let mut pseq = mlp_seq_ptr;
                            let mut bi = b_i32;
                            let mut dn_conv_args: [*mut c_void; 14] = [
                                (&mut pw2 as *mut _) as *mut c_void,
                                (&mut ps2 as *mut _) as *mut c_void,
                                (&mut pa2 as *mut _) as *mut c_void,
                                (&mut pout_q8 as *mut _) as *mut c_void,
                                (&mut pout_sc as *mut _) as *mut c_void,
                                (&mut pact_exps as *mut _) as *mut c_void,
                                (&mut pcnt as *mut _) as *mut c_void,
                                (&mut ppair as *mut _) as *mut c_void,
                                (&mut pwts as *mut _) as *mut c_void,
                                (&mut pwc as *mut _) as *mut c_void,
                                (&mut phist as *mut _) as *mut c_void,
                                (&mut pcur as *mut _) as *mut c_void,
                                (&mut pseq as *mut _) as *mut c_void,
                                (&mut bi as *mut _) as *mut c_void,
                            ];
                            self.launch(
                                stream,
                                f_vdn_c,
                                ((D / 2) as u32, 1),
                                256,
                                &mut dn_conv_args,
                            )?;
                            moe_fused_conv_done = true;
                        } else {
                            let f_vdn = opt_vdn_pair.unwrap();
                            let mut pw2 = if ternary_dn && s2.kernels.ternary_verify_down.is_some()
                            {
                                w2.ptr()
                            } else {
                                self.raw_nvfp4_down(il, stream, w2)?
                            };
                            let mut ppy = self.prefill.layer_workspace.pair_output.ptr;
                            let mut dn_args: [*mut c_void; 9] = [
                                (&mut pw2 as *mut _) as *mut c_void,
                                (&mut ps2 as *mut _) as *mut c_void,
                                (&mut pa2 as *mut _) as *mut c_void,
                                (&mut pout_q8 as *mut _) as *mut c_void,
                                (&mut pout_sc as *mut _) as *mut c_void,
                                (&mut pact_exps as *mut _) as *mut c_void,
                                (&mut pcnt as *mut _) as *mut c_void,
                                (&mut ppair as *mut _) as *mut c_void,
                                (&mut ppy as *mut _) as *mut c_void,
                            ];
                            self.launch(stream, f_vdn, (288, max_active), 256, &mut dn_args)?;
                        }
                    } else {
                        if !mlp_q8_16_ready {
                            self.enqueue_quant_q8_16_b(
                                stream,
                                self.prefill.layer_workspace.mlp_hidden,
                                b_len,
                                D,
                            )?;
                        }
                        let mut pw13 = self.raw_nvfp4_up(stream, w13)?;
                        let mut ps13 = s13.buffer.ptr;
                        let mut pa13 = a13.ptr;
                        let mut pxq = self.prefill.d_b_act_codes.ptr;
                        let mut pxs = self.prefill.d_b_act_scales.ptr;
                        let mut pcnt = self.d_b_exp_counts.ptr;
                        let mut ptok = self.prefill.d_b_exp_toks.ptr;
                        let mut ppair = self.prefill.d_b_exp_pairs.ptr;
                        let mut pact = self.prefill.d_b_activations.ptr;
                        let mut up_args: [*mut c_void; 9] = [
                            (&mut pw13 as *mut _) as *mut c_void,
                            (&mut ps13 as *mut _) as *mut c_void,
                            (&mut pa13 as *mut _) as *mut c_void,
                            (&mut pxq as *mut _) as *mut c_void,
                            (&mut pxs as *mut _) as *mut c_void,
                            (&mut pcnt as *mut _) as *mut c_void,
                            (&mut ptok as *mut _) as *mut c_void,
                            (&mut ppair as *mut _) as *mut c_void,
                            (&mut pact as *mut _) as *mut c_void,
                        ];
                        self.launch(
                            stream,
                            s13.kernels.nvfp4_dp4a_grouped_up_situ,
                            (72, 128),
                            256,
                            &mut up_args,
                        )?;

                        self.enqueue_quant_q8_16_b(
                            stream,
                            self.prefill.d_b_activations.ptr,
                            b_len * TOP_K,
                            FF,
                        )?;
                        let mut pw2 = self.raw_nvfp4_down(il, stream, w2)?;
                        let mut ps2 = s2.buffer.ptr;
                        let mut pa2 = a2.ptr;
                        let mut ppy = self.prefill.layer_workspace.pair_output.ptr;
                        let mut dn_args: [*mut c_void; 8] = [
                            (&mut pw2 as *mut _) as *mut c_void,
                            (&mut ps2 as *mut _) as *mut c_void,
                            (&mut pa2 as *mut _) as *mut c_void,
                            (&mut pxq as *mut _) as *mut c_void,
                            (&mut pxs as *mut _) as *mut c_void,
                            (&mut pcnt as *mut _) as *mut c_void,
                            (&mut ppair as *mut _) as *mut c_void,
                            (&mut ppy as *mut _) as *mut c_void,
                        ];
                        self.launch(
                            stream,
                            s2.kernels.nvfp4_dp4a_grouped_down,
                            (72, 128),
                            256,
                            &mut dn_args,
                        )?;
                    }
                } else {
                    if !mlp_q8_16_ready {
                        self.enqueue_quant_q8_16_b(
                            stream,
                            self.prefill.layer_workspace.mlp_hidden,
                            b_len,
                            D,
                        )?;
                    }
                    let mut pw13 = self.raw_nvfp4_up(stream, w13)?;
                    let mut ps13 = s13.buffer.ptr;
                    let mut pa13 = a13.ptr;
                    let mut pxq = self.prefill.d_b_act_codes.ptr;
                    let mut pxs = self.prefill.d_b_act_scales.ptr;
                    let mut pcnt = self.d_b_exp_counts.ptr;
                    let mut ptok = self.prefill.d_b_exp_toks.ptr;
                    let mut ppair = self.prefill.d_b_exp_pairs.ptr;
                    let mut pact = self.prefill.d_b_activations.ptr;
                    let mut up_args: [*mut c_void; 9] = [
                        (&mut pw13 as *mut _) as *mut c_void,
                        (&mut ps13 as *mut _) as *mut c_void,
                        (&mut pa13 as *mut _) as *mut c_void,
                        (&mut pxq as *mut _) as *mut c_void,
                        (&mut pxs as *mut _) as *mut c_void,
                        (&mut pcnt as *mut _) as *mut c_void,
                        (&mut ptok as *mut _) as *mut c_void,
                        (&mut ppair as *mut _) as *mut c_void,
                        (&mut pact as *mut _) as *mut c_void,
                    ];
                    self.launch(
                        stream,
                        s13.kernels.nvfp4_dp4a_grouped_up_situ,
                        (72, 128),
                        256,
                        &mut up_args,
                    )?;

                    self.enqueue_quant_q8_16_b(
                        stream,
                        self.prefill.d_b_activations.ptr,
                        b_len * TOP_K,
                        FF,
                    )?;
                    let mut pw2 = self.raw_nvfp4_down(il, stream, w2)?;
                    let mut ps2 = s2.buffer.ptr;
                    let mut pa2 = a2.ptr;
                    let mut ppy = self.prefill.layer_workspace.pair_output.ptr;
                    let mut dn_args: [*mut c_void; 8] = [
                        (&mut pw2 as *mut _) as *mut c_void,
                        (&mut ps2 as *mut _) as *mut c_void,
                        (&mut pa2 as *mut _) as *mut c_void,
                        (&mut pxq as *mut _) as *mut c_void,
                        (&mut pxs as *mut _) as *mut c_void,
                        (&mut pcnt as *mut _) as *mut c_void,
                        (&mut ppair as *mut _) as *mut c_void,
                        (&mut ppy as *mut _) as *mut c_void,
                    ];
                    self.launch(
                        stream,
                        s2.kernels.nvfp4_dp4a_grouped_down,
                        (72, 128),
                        256,
                        &mut dn_args,
                    )?;
                }
            }
            ExpertScales::Mxfp8 { s13, s2 } => {
                let (opt_mup, opt_mdn, mxfp8_block, mxfp8_tile_toks, mxfp8_smem) =
                    if crate::generated_low_ir::ink2_mxfp8_big_batch_1208_ir(b_len as u64)
                        && s13.kernels.mxfp8_tc_up_situ_t160.is_some()
                        && s2.kernels.mxfp8_tc_down_t160.is_some()
                    {
                        (
                            s13.kernels.mxfp8_tc_up_situ_t160,
                            s2.kernels.mxfp8_tc_down_t160,
                            256u32,
                            160usize,
                            87_568u32,
                        )
                    } else {
                        (
                            s13.kernels.mxfp8_tc_up_situ,
                            s2.kernels.mxfp8_tc_down,
                            512u32,
                            128usize,
                            77_840u32,
                        )
                    };
                if let (true, Some(f_qm), Some(f_up), Some(f_dn)) = (
                    self.tc_mxfp8 && self.tc_rows(b_len),
                    self.fns.quant_mxfp8_b,
                    opt_mup,
                    opt_mdn,
                ) {
                    // Quantize `mlp_hidden` (`[b_len, D]`) -> `(d_b_act_codes, d_b_act_scales)` as block-32 MXFP8
                    {
                        let mut px = self.prefill.layer_workspace.mlp_hidden;
                        let mut pq8 = self.prefill.d_b_act_codes.ptr;
                        let mut psc = self.prefill.d_b_act_scales.ptr;
                        let mut cols = D as i32;
                        let mut q_args: [*mut c_void; 4] = [
                            (&mut px as *mut _) as *mut c_void,
                            (&mut pq8 as *mut _) as *mut c_void,
                            (&mut psc as *mut _) as *mut c_void,
                            (&mut cols as *mut _) as *mut c_void,
                        ];
                        self.launch(stream, f_qm, (b_u32, (D / 128) as u32), 32, &mut q_args)?;
                    }
                    let mut pw13 = if self.direct_device_tc {
                        w13.ptr()
                    } else {
                        self.mxfp8_weight_ptr(stream, w13, 2 * FF * D, false)?
                    };
                    let mut ps13 = s13.buffer.ptr;
                    let mut pxq = self.prefill.d_b_act_codes.ptr;
                    let mut pxs = self.prefill.d_b_act_scales.ptr;
                    let mut pcnt = self.d_b_exp_counts.ptr;
                    let mut ptok = self.prefill.d_b_exp_toks.ptr;
                    let mut ppair = self.prefill.d_b_exp_pairs.ptr;
                    let mut pact = self.prefill.d_b_activations.ptr;
                    let mut up_args: [*mut c_void; 8] = [
                        (&mut pw13 as *mut _) as *mut c_void,
                        (&mut ps13 as *mut _) as *mut c_void,
                        (&mut pxq as *mut _) as *mut c_void,
                        (&mut pxs as *mut _) as *mut c_void,
                        (&mut pcnt as *mut _) as *mut c_void,
                        (&mut ptok as *mut _) as *mut c_void,
                        (&mut ppair as *mut _) as *mut c_void,
                        (&mut pact as *mut _) as *mut c_void,
                    ];
                    let mxfp8_tiles = ((b_len * TOP_K).div_ceil(mxfp8_tile_toks) + N_EXP) as u32;
                    self.launch_smem(
                        stream,
                        f_up,
                        (18, mxfp8_tiles),
                        mxfp8_block,
                        mxfp8_smem,
                        &mut up_args,
                    )?;

                    // Quantize `d_b_activations` (`[b_len * TOP_K, FF]`) -> `(d_b_act_codes, d_b_act_scales)` as block-32 MXFP8
                    {
                        let mut px = self.prefill.d_b_activations.ptr;
                        let mut pq8 = self.prefill.d_b_act_codes.ptr;
                        let mut psc = self.prefill.d_b_act_scales.ptr;
                        let mut cols = FF as i32;
                        let mut q_args: [*mut c_void; 4] = [
                            (&mut px as *mut _) as *mut c_void,
                            (&mut pq8 as *mut _) as *mut c_void,
                            (&mut psc as *mut _) as *mut c_void,
                            (&mut cols as *mut _) as *mut c_void,
                        ];
                        self.launch(
                            stream,
                            f_qm,
                            ((b_len * TOP_K) as u32, (FF / 128) as u32),
                            32,
                            &mut q_args,
                        )?;
                    }
                    let mut pw2 = if self.direct_device_tc {
                        w2.ptr()
                    } else {
                        self.mxfp8_weight_ptr(stream, w2, FF * D, false)?
                    };
                    let mut ps2 = s2.buffer.ptr;
                    let mut ppy = self.prefill.layer_workspace.pair_output.ptr;
                    let mut dn_args: [*mut c_void; 7] = [
                        (&mut pw2 as *mut _) as *mut c_void,
                        (&mut ps2 as *mut _) as *mut c_void,
                        (&mut pxq as *mut _) as *mut c_void,
                        (&mut pxs as *mut _) as *mut c_void,
                        (&mut pcnt as *mut _) as *mut c_void,
                        (&mut ppair as *mut _) as *mut c_void,
                        (&mut ppy as *mut _) as *mut c_void,
                    ];
                    self.launch_smem(
                        stream,
                        f_dn,
                        (18, mxfp8_tiles),
                        mxfp8_block,
                        mxfp8_smem,
                        &mut dn_args,
                    )?;
                    moe_wrote_f16 = true;
                } else if let (true, Some(f_vup), Some(f_vdn)) = (
                    active_groups_ready && b_len <= MAX_MS_ROWS,
                    s13.kernels.mxfp8_verify_up_situ,
                    s2.kernels.mxfp8_verify_down,
                ) {
                    let max_active = (b_len * TOP_K).min(N_EXP) as u32;
                    let mut pw13 = self.mxfp8_weight_ptr(stream, w13, 2 * FF * D, false)?;
                    let mut ps13 = s13.buffer.ptr;
                    let mut px = self.prefill.layer_workspace.mlp_hidden;
                    let mut pact_exps = self.d_b_active_exps.ptr;
                    let mut pcnt = self.d_b_exp_counts.ptr;
                    let mut ptok = self.prefill.d_b_exp_toks.ptr;
                    let mut ppair = self.prefill.d_b_exp_pairs.ptr;
                    let mut pact = self.prefill.d_b_activations.ptr;
                    let mut up_args: [*mut c_void; 8] = [
                        (&mut pw13 as *mut _) as *mut c_void,
                        (&mut ps13 as *mut _) as *mut c_void,
                        (&mut px as *mut _) as *mut c_void,
                        (&mut pact_exps as *mut _) as *mut c_void,
                        (&mut pcnt as *mut _) as *mut c_void,
                        (&mut ptok as *mut _) as *mut c_void,
                        (&mut ppair as *mut _) as *mut c_void,
                        (&mut pact as *mut _) as *mut c_void,
                    ];
                    self.launch(stream, f_vup, (288, max_active), 256, &mut up_args)?;

                    let mut pw2 = self.mxfp8_weight_ptr(stream, w2, FF * D, false)?;
                    let mut ps2 = s2.buffer.ptr;
                    if let (true, Some(f_vdn_c)) =
                        (allow_verify_down_conv, s2.kernels.mxfp8_verify_down_conv)
                    {
                        let mut pwts = self.prefill.d_b_sel_wts.ptr;
                        let mut pwc = l.mlp_conv4.ptr;
                        let mut phist = st.hist_mlp_at(self.cur_seq);
                        let mut pcur = self.prefill.d_b_cur.ptr;
                        let mut pseq = mlp_seq_ptr;
                        let mut bi = b_i32;
                        let mut dn_conv_args: [*mut c_void; 12] = [
                            (&mut pw2 as *mut _) as *mut c_void,
                            (&mut ps2 as *mut _) as *mut c_void,
                            (&mut pact as *mut _) as *mut c_void,
                            (&mut pact_exps as *mut _) as *mut c_void,
                            (&mut pcnt as *mut _) as *mut c_void,
                            (&mut ppair as *mut _) as *mut c_void,
                            (&mut pwts as *mut _) as *mut c_void,
                            (&mut pwc as *mut _) as *mut c_void,
                            (&mut phist as *mut _) as *mut c_void,
                            (&mut pcur as *mut _) as *mut c_void,
                            (&mut pseq as *mut _) as *mut c_void,
                            (&mut bi as *mut _) as *mut c_void,
                        ];
                        self.launch(stream, f_vdn_c, ((D / 2) as u32, 1), 256, &mut dn_conv_args)?;
                        moe_fused_conv_done = true;
                    } else {
                        let mut ppy = self.prefill.layer_workspace.pair_output.ptr;
                        let mut dn_args: [*mut c_void; 7] = [
                            (&mut pw2 as *mut _) as *mut c_void,
                            (&mut ps2 as *mut _) as *mut c_void,
                            (&mut pact as *mut _) as *mut c_void,
                            (&mut pact_exps as *mut _) as *mut c_void,
                            (&mut pcnt as *mut _) as *mut c_void,
                            (&mut ppair as *mut _) as *mut c_void,
                            (&mut ppy as *mut _) as *mut c_void,
                        ];
                        self.launch(stream, f_vdn, (288, max_active), 256, &mut dn_args)?;
                    }
                } else {
                    let mut pw13 = self.mxfp8_weight_ptr(stream, w13, 2 * FF * D, false)?;
                    let mut ps13 = s13.buffer.ptr;
                    let mut px = self.prefill.layer_workspace.mlp_hidden;
                    let mut pcnt = self.d_b_exp_counts.ptr;
                    let mut ptok = self.prefill.d_b_exp_toks.ptr;
                    let mut ppair = self.prefill.d_b_exp_pairs.ptr;
                    let mut pact = self.prefill.d_b_activations.ptr;
                    let mut up_args: [*mut c_void; 7] = [
                        (&mut pw13 as *mut _) as *mut c_void,
                        (&mut ps13 as *mut _) as *mut c_void,
                        (&mut px as *mut _) as *mut c_void,
                        (&mut pcnt as *mut _) as *mut c_void,
                        (&mut ptok as *mut _) as *mut c_void,
                        (&mut ppair as *mut _) as *mut c_void,
                        (&mut pact as *mut _) as *mut c_void,
                    ];
                    self.launch(
                        stream,
                        s13.kernels.mxfp8_grouped_up_situ,
                        (72, 128),
                        256,
                        &mut up_args,
                    )?;

                    let mut pw2 = self.mxfp8_weight_ptr(stream, w2, FF * D, false)?;
                    let mut ps2 = s2.buffer.ptr;
                    let mut ppy = self.prefill.layer_workspace.pair_output.ptr;
                    let mut dn_args: [*mut c_void; 6] = [
                        (&mut pw2 as *mut _) as *mut c_void,
                        (&mut ps2 as *mut _) as *mut c_void,
                        (&mut pact as *mut _) as *mut c_void,
                        (&mut pcnt as *mut _) as *mut c_void,
                        (&mut ppair as *mut _) as *mut c_void,
                        (&mut ppy as *mut _) as *mut c_void,
                    ];
                    self.launch(
                        stream,
                        s2.kernels.mxfp8_grouped_down,
                        (72, 128),
                        256,
                        &mut dn_args,
                    )?;
                }
            }
            ExpertScales::Flist { w13, w2 } => {
                let rt = self
                    .flist_rt
                    .as_ref()
                    .ok_or("FLIST layer loaded without FlistRuntime")?;
                rt.enqueue_moe_layer_grouped(
                    &self.ctx,
                    stream,
                    w13,
                    w2,
                    self.prefill.layer_workspace.mlp_hidden,
                    self.prefill.d_b_sel_ids.ptr,
                    self.prefill.d_b_sel_wts.ptr,
                    self.d_b_exp_counts.ptr,
                    self.prefill.d_b_exp_pairs.ptr,
                    b_len,
                    self.prefill.d_b_activations.ptr,
                )?;
                moe_flist_combined = true;
            }
        }

        // Speculative verify: top-8 combine + MLP conv in one launch (unless already fused inside `verify_down_conv`).
        let combine_conv = if moe_fused_conv_done || moe_flist_combined {
            None
        } else {
            match self.fns.moe_combine_conv4_b {
                Some(f)
                    if !moe_wrote_f16
                        && !crate::generated_low_ir::ink2_is_ms_active_1208_ir(
                            self.ms_rows.get(),
                        )
                        && crate::generated_low_ir::ink2_is_spec_batch_1208_ir(b_len as u64)
                        && self.hot_env.combine_conv =>
                {
                    Some(f)
                }
                _ => None,
            }
        };
        if moe_fused_conv_done || moe_flist_combined {
            // Zero-`pair_y` `verify_down_conv` already completed `W2 + Top-8 + mlp_sconv + residual`.
        } else if let Some(f_cc) = combine_conv {
            let mut ppy = self.prefill.layer_workspace.pair_output.ptr;
            let mut pwts = self.prefill.d_b_sel_wts.ptr;
            let mut pout: CUdeviceptr = 0;
            let mut p_w = l.mlp_conv4.ptr;
            let mut p_hist = st.hist_mlp_at(self.cur_seq);
            let mut p_cur = self.prefill.d_b_cur.ptr;
            let mut p_seq = if record_seq {
                slot_seq_base + (4352 * CONV_SEQ_STEPS * 4) as u64
            } else {
                0
            };
            let mut bi = b_i32;
            let mut args: [*mut c_void; 8] = [
                (&mut ppy as *mut _) as *mut c_void,
                (&mut pwts as *mut _) as *mut c_void,
                (&mut pout as *mut _) as *mut c_void,
                (&mut p_w as *mut _) as *mut c_void,
                (&mut p_hist as *mut _) as *mut c_void,
                (&mut p_cur as *mut _) as *mut c_void,
                (&mut p_seq as *mut _) as *mut c_void,
                (&mut bi as *mut _) as *mut c_void,
            ];
            self.launch(stream, f_cc, (D as u32 / 32, 1), 32, &mut args)?;
        } else {
            let mut ppy = self.prefill.layer_workspace.pair_output.ptr;
            let mut pwts = self.prefill.d_b_sel_wts.ptr;
            let mut pout = self.prefill.d_b_activations.ptr;
            let mut bi = b_i32;
            let mut args: [*mut c_void; 4] = [
                (&mut ppy as *mut _) as *mut c_void,
                (&mut pwts as *mut _) as *mut c_void,
                (&mut pout as *mut _) as *mut c_void,
                (&mut bi as *mut _) as *mut c_void,
            ];
            if moe_wrote_f16 {
                let f_f16 = self
                    .fns
                    .moe_combine_top8_f16_b
                    .ok_or("missing ink2_moe_combine_top8_f16_b")?;
                self.launch(stream, f_f16, (1, b_u32), 288, &mut args)?;
            } else if let Some(f_vec4) = self.fns.moe_combine_top8_vec4_b {
                self.launch(stream, f_vec4, (3, b_u32), 192, &mut args)?;
            } else {
                self.launch(
                    stream,
                    self.fns.moe_combine_top8_b,
                    (9, b_u32),
                    256,
                    &mut args,
                )?;
            }
        }

        // 10. `mlp_sconv` + Residual Add into `d_b_cur`
        if moe_fused_conv_done || combine_conv.is_some() {
            // Done by `verify_down_conv` or `ink2_moe_combine_conv4_b` above.
        } else if crate::generated_low_ir::ink2_is_ms_active_1208_ir(self.ms_rows.get()) {
            self.enqueue_short_conv4_ms(
                stream,
                self.prefill.d_b_activations.ptr,
                D as i32,
                l.mlp_conv4.ptr,
                0,
                0,
                st.hist_mlp_at(0),
                st.seq_hist_bytes,
                self.prefill.d_b_cur.ptr,
                D as i32,
                self.prefill.d_b_cur.ptr,
                D as i32,
                0,
                D as i32,
                b_len,
                0,
                1,
                slot_idx,
                4352,
            )?;
        } else if record_seq
            || !self.enqueue_short_conv4_par_b(
                stream,
                self.prefill.d_b_activations.ptr,
                D as i32,
                l.mlp_conv4.ptr,
                0,
                0,
                st.hist_mlp_at(self.cur_seq),
                self.prefill.d_b_cur.ptr,
                D as i32,
                self.prefill.d_b_cur.ptr,
                D as i32,
                0,
                D as i32,
                b_len,
                0,
                1,
            )?
        {
            let mut p_cur = self.prefill.d_b_activations.ptr;
            let mut ins = D as i32;
            let mut p_w = l.mlp_conv4.ptr;
            let mut p_dyn: CUdeviceptr = 0;
            let mut df4 = 0i32;
            let mut p_hist = st.hist_mlp_at(self.cur_seq);
            let mut p_out = self.prefill.d_b_cur.ptr;
            let mut outs = D as i32;
            let mut p_res = self.prefill.d_b_cur.ptr;
            let mut ress = D as i32;
            let mut p_seq = if record_seq {
                slot_seq_base + (4352 * CONV_SEQ_STEPS * 4) as u64
            } else {
                0
            };
            let mut ch = D as i32;
            let mut bi = b_i32;
            let mut hd = 0i32;
            let mut dr = 1i32;
            let mut args: [*mut c_void; 15] = [
                (&mut p_cur as *mut _) as *mut c_void,
                (&mut ins as *mut _) as *mut c_void,
                (&mut p_w as *mut _) as *mut c_void,
                (&mut p_dyn as *mut _) as *mut c_void,
                (&mut df4 as *mut _) as *mut c_void,
                (&mut p_hist as *mut _) as *mut c_void,
                (&mut p_out as *mut _) as *mut c_void,
                (&mut outs as *mut _) as *mut c_void,
                (&mut p_res as *mut _) as *mut c_void,
                (&mut ress as *mut _) as *mut c_void,
                (&mut p_seq as *mut _) as *mut c_void,
                (&mut ch as *mut _) as *mut c_void,
                (&mut bi as *mut _) as *mut c_void,
                (&mut hd as *mut _) as *mut c_void,
                (&mut dr as *mut _) as *mut c_void,
            ];
            self.launch(stream, conv, hidden_conv_grid, 256, &mut args)?;
        }

        if let Some(taps) = &self.prefill.d_taps {
            if let Some(tap_idx) = crate::generated_spec::INK2_TAP_SLOTS_SSOT
                .iter()
                .position(|&s| s == slot_idx)
            {
                let dst = taps.ptr + (tap_idx * self.prefill.capacity * D * 4) as u64;
                self.enqueue_copy_n(stream, self.prefill.d_b_cur.ptr, dst, bd_floats)?;
            }
        }

        Ok(())
    }
}
