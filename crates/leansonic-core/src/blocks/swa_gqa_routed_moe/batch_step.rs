//! Inkling-2 GPU batched step dispatch and verification orchestration.

use super::*;

impl Inkling2GpuEngine {
    pub(crate) fn enqueue_batch_step_impl(
        &self,
        stream: CUstream,
        tokens_dev_ptr: CUdeviceptr,
        b_len: usize,
        head_mode: BatchHeadMode,
        record_seq: bool,
    ) -> Result<(), String> {
        let b_u32 = b_len as u32;
        let b_i32 = b_len as i32;
        let bd_floats = b_len * D;
        let bd_bytes = (bd_floats * 4) as u64;

        // 0. Batched Embed + `embed_norm`
        {
            let mut pe = self.embed.ptr();
            let mut pn = self.embed_norm.ptr;
            let mut pt = tokens_dev_ptr;
            let mut px = self.prefill.d_b_cur.ptr;
            let mut args: [*mut c_void; 4] = [
                (&mut pe as *mut _) as *mut c_void,
                (&mut pn as *mut _) as *mut c_void,
                (&mut pt as *mut _) as *mut c_void,
                (&mut px as *mut _) as *mut c_void,
            ];
            self.launch(stream, self.fns.embed_rmsnorm_b, (b_u32, 1), 256, &mut args)?;
        }

        let mut spilled_schedule = Vec::new();
        if self.tc_rows(b_len)
            && !record_seq
            && stream == self.ctx.compute_stream
            && self.tc_nvfp4
            && self.fns.quant_nvfp4_2term_b.is_some()
            && self.fns.gather_nvfp4_sorted_b.is_some()
            && self.fns.experts.nvfp4_tc_up_situ.is_some()
            && self.fns.experts.nvfp4_tc_down.is_some()
            && self.d_w13_prefetch.is_some()
        {
            for il in (0..6).chain((0..3).flat_map(|_| 6..18)).chain(18..24) {
                if matches!(self.layers[il].expert_scales, ExpertScales::Nvfp4 { .. })
                    && matches!(self.expert_weights[il][0], TierBuf::HostPinned(_))
                {
                    spilled_schedule.push(il);
                }
            }
            if let (Some(&first_il), Some(pf)) = (spilled_schedule.first(), &self.d_w13_prefetch) {
                if let TierBuf::HostPinned(hp0) = &self.expert_weights[first_il][0] {
                    const EXP_W13_BYTES: usize =
                        crate::generated_spec::INK2_EXP_W13_BYTES_1633_SSOT;
                    let pf_n = pf.pf_exps.min(N_EXP);
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuStreamWaitEvent)(
                                self.ctx.h2d_stream,
                                pf.consumed_ev,
                                0,
                            ),
                            "cuStreamWaitEvent(h2d_wait_pf_consumed_init)",
                        )?;
                        check_cu(
                            (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                pf.buf.ptr,
                                hp0.host_ptr.cast(),
                                pf_n * EXP_W13_BYTES,
                                self.ctx.h2d_stream,
                            ),
                            "HtoD(w13_prefetch_first)",
                        )?;
                        check_cu(
                            (self.ctx.api.cuEventRecord)(pf.ready_ev, self.ctx.h2d_stream),
                            "cuEventRecord(w13_pf_ready_first)",
                        )?;
                    }
                }
            }
        }
        let mut spilled_cursor = 0usize;

        let mut n_blocks = 0usize;
        for il in 0..6 {
            self.enqueue_batch_visit(
                stream,
                il,
                il,
                b_len,
                &mut n_blocks,
                0,
                record_seq,
                &spilled_schedule,
                &mut spilled_cursor,
            )?;
        }
        debug_assert_eq!(n_blocks, 1);
        if let Some(f_setup) = self.fns.loop_pass_setup_b {
            let mut p_cur = self.prefill.d_b_cur.ptr;
            let mut p_blk = self.prefill.d_b_blocks.ptr;
            let mut p_px = self.prefill.d_b_prelude_x.ptr;
            let mut p_pb0 = self.prefill.d_b_prelude_block0.ptr;
            let mut p_bank = self.prefill.d_b_bank.ptr;
            let mut bi = b_i32;
            let mut mode = 0i32;
            let mut args: [*mut c_void; 7] = [
                (&mut p_cur as *mut _) as *mut c_void,
                (&mut p_blk as *mut _) as *mut c_void,
                (&mut p_px as *mut _) as *mut c_void,
                (&mut p_pb0 as *mut _) as *mut c_void,
                (&mut p_bank as *mut _) as *mut c_void,
                (&mut bi as *mut _) as *mut c_void,
                (&mut mode as *mut _) as *mut c_void,
            ];
            self.launch(stream, f_setup, (9, b_u32), 256, &mut args)?;
        } else {
            self.enqueue_copy_n(
                stream,
                self.prefill.d_b_cur.ptr,
                self.prefill.d_b_prelude_x.ptr,
                bd_floats,
            )?;
            self.enqueue_copy_n(
                stream,
                self.prefill.d_b_blocks.ptr,
                self.prefill.d_b_prelude_block0.ptr,
                bd_floats,
            )?;
        }

        let precompute_all_msgs =
            self.small_rows(b_len) && (48 * b_len * D * 4) <= self.prefill.d_b_msgs.byte_len;
        for pass in 0..3 {
            if pass > 0 {
                if let Some(f_setup) = self.fns.loop_pass_setup_b {
                    let mut p_cur = self.prefill.d_b_cur.ptr;
                    let mut p_blk = self.prefill.d_b_blocks.ptr;
                    let mut p_px = self.prefill.d_b_prelude_x.ptr;
                    let mut p_pb0 = self.prefill.d_b_prelude_block0.ptr;
                    let mut p_bank = self.prefill.d_b_bank.ptr;
                    let mut bi = b_i32;
                    let mut mode = 1i32;
                    let mut args: [*mut c_void; 7] = [
                        (&mut p_cur as *mut _) as *mut c_void,
                        (&mut p_blk as *mut _) as *mut c_void,
                        (&mut p_px as *mut _) as *mut c_void,
                        (&mut p_pb0 as *mut _) as *mut c_void,
                        (&mut p_bank as *mut _) as *mut c_void,
                        (&mut bi as *mut _) as *mut c_void,
                        (&mut mode as *mut _) as *mut c_void,
                    ];
                    self.launch(stream, f_setup, (9, b_u32), 256, &mut args)?;
                } else {
                    self.enqueue_copy_n(
                        stream,
                        self.prefill.d_b_blocks.ptr + 2 * bd_bytes,
                        self.prefill.d_b_bank.ptr,
                        bd_floats,
                    )?;
                    self.enqueue_copy_n(
                        stream,
                        self.prefill.d_b_cur.ptr,
                        self.prefill.d_b_bank.ptr + bd_bytes,
                        bd_floats,
                    )?;
                    self.enqueue_copy_n(
                        stream,
                        self.prefill.d_b_prelude_x.ptr,
                        self.prefill.d_b_cur.ptr,
                        bd_floats,
                    )?;
                    self.enqueue_copy_n(
                        stream,
                        self.prefill.d_b_prelude_block0.ptr,
                        self.prefill.d_b_blocks.ptr,
                        bd_floats,
                    )?;
                }
                n_blocks = 1;
                if precompute_all_msgs {
                    let mut pb = self.prefill.d_b_bank.ptr;
                    let mut nb = 2i32;
                    let mut sb = b_i32;
                    let mut bo = 0i32;
                    let mut bout = b_i32;
                    let mut pc: CUdeviceptr = 0;
                    let mut ac = 0i32;
                    let mut pq = self.d_all_msg_queries.ptr;
                    let mut pout = self.prefill.d_b_msgs.ptr;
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
                    self.launch(stream, self.fns.depth_mix_b, (48, b_u32), 256, &mut args)?;
                }
            }
            for ip in 6..18 {
                let slot = if pass == 0 {
                    ip
                } else {
                    N_LAYER + (pass - 1) * 12 + (ip - 6)
                };
                let msg_ptr = if pass == 0 {
                    0
                } else if precompute_all_msgs {
                    self.prefill.d_b_msgs.ptr + ((ip - 6) * 4) as u64 * bd_bytes
                } else {
                    let mq = self.layers[ip].msg_query.as_ref().unwrap();
                    let mut pb = self.prefill.d_b_bank.ptr;
                    let mut nb = 2i32;
                    let mut sb = b_i32;
                    let mut bo = 0i32;
                    let mut bout = b_i32;
                    let mut pc: CUdeviceptr = 0;
                    let mut ac = 0i32;
                    let mut pq = mq.ptr;
                    let mut pout = self.prefill.d_b_msgs_wide.ptr;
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
                    if let Some(f_dm_m) = self.fns.depth_mix_multi_b {
                        let mut nqi = 4i32;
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
                        self.launch(stream, self.fns.depth_mix_b, (4, b_u32), 256, &mut args)?;
                    }
                    self.prefill.d_b_msgs_wide.ptr
                };
                self.enqueue_batch_visit(
                    stream,
                    ip,
                    slot,
                    b_len,
                    &mut n_blocks,
                    msg_ptr,
                    record_seq,
                    &spilled_schedule,
                    &mut spilled_cursor,
                )?;
            }
        }

        for il in 18..24 {
            self.enqueue_batch_visit(
                stream,
                il,
                il,
                b_len,
                &mut n_blocks,
                0,
                record_seq,
                &spilled_schedule,
                &mut spilled_cursor,
            )?;
        }
        debug_assert_eq!(n_blocks, 4);

        let fuse_tap3_into_all_heads = matches!(head_mode, BatchHeadMode::AllHeads)
            && self.prefill.d_taps.is_some()
            && self.fns.depth_mix_rmsnorm_f32_quant_q8_64_b.is_some();

        if let (false, Some(taps)) = (fuse_tap3_into_all_heads, &self.prefill.d_taps) {
            // Compute `tap 3` (`final_norm(output_query_mix)`) across all `b_len` tokens!
            let p_tap3_dst = taps.ptr + (3 * self.prefill.capacity * D * 4) as u64;
            if let Some(f_mlp_fused) = self.fns.depth_mix_rmsnorm_d_quant_q8_16_b {
                let mut pb = self.prefill.d_b_blocks.ptr;
                let mut nb = n_blocks as i32;
                let mut sb = b_i32;
                let mut bo = 0i32;
                let mut pc = self.prefill.d_b_cur.ptr;
                let mut ac = 1i32;
                let mut pq = self.output_query.ptr;
                let mut pg = self.final_norm.ptr;
                let mut p_tap3 = p_tap3_dst;
                let mut dq = 0i32;
                let mut z_q8: CUdeviceptr = 0;
                let mut z_sc: CUdeviceptr = 0;
                let mut args: [*mut c_void; 12] = [
                    (&mut pb as *mut _) as *mut c_void,
                    (&mut nb as *mut _) as *mut c_void,
                    (&mut sb as *mut _) as *mut c_void,
                    (&mut bo as *mut _) as *mut c_void,
                    (&mut pc as *mut _) as *mut c_void,
                    (&mut ac as *mut _) as *mut c_void,
                    (&mut pq as *mut _) as *mut c_void,
                    (&mut pg as *mut _) as *mut c_void,
                    (&mut p_tap3 as *mut _) as *mut c_void,
                    (&mut dq as *mut _) as *mut c_void,
                    (&mut z_q8 as *mut _) as *mut c_void,
                    (&mut z_sc as *mut _) as *mut c_void,
                ];
                self.launch(stream, f_mlp_fused, (1, b_u32), 256, &mut args)?;
            } else {
                let mut pb = self.prefill.d_b_blocks.ptr;
                let mut nb = n_blocks as i32;
                let mut sb = b_i32;
                let mut bo = 0i32;
                let mut bout = b_i32;
                let mut pc = self.prefill.d_b_cur.ptr;
                let mut ac = 1i32;
                let mut pq = self.output_query.ptr;
                let mut pout = self.prefill.layer_workspace.mlp_hidden;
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
                self.launch(stream, self.fns.depth_mix_b, (1, b_u32), 256, &mut args)?;
                let mut pin = self.prefill.layer_workspace.mlp_hidden;
                let mut pg = self.final_norm.ptr;
                let mut p_tap3 = p_tap3_dst;
                let mut hg = 1i32;
                let mut rn_args: [*mut c_void; 4] = [
                    (&mut pin as *mut _) as *mut c_void,
                    (&mut pg as *mut _) as *mut c_void,
                    (&mut p_tap3 as *mut _) as *mut c_void,
                    (&mut hg as *mut _) as *mut c_void,
                ];
                self.launch(stream, self.fns.rmsnorm_d_b, (b_u32, 1), 256, &mut rn_args)?;
            }
        }

        match head_mode {
            BatchHeadMode::None => {}
            BatchHeadMode::LastOnly => {
                if let Some(f_fused) = self.fns.depth_mix_rmsnorm_quant_q8_64_b {
                    let mut pb = self.prefill.d_b_blocks.ptr;
                    let mut nb = n_blocks as i32;
                    let mut sb = b_i32;
                    let mut bo = (b_len - 1) as i32;
                    let mut bout = 1i32;
                    let mut pc = self.prefill.d_b_cur.ptr;
                    let mut ac = 1i32;
                    let mut pq = self.output_query.ptr;
                    let mut pg = self.final_norm.ptr;
                    let mut pq8 = self.d_act_q8_64.ptr;
                    let mut psc = self.d_act_sc_64.ptr;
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
                    self.launch(stream, f_fused, (1, 1), 256, &mut args)?;
                } else {
                    let mut pb = self.prefill.d_b_blocks.ptr;
                    let mut nb = n_blocks as i32;
                    let mut sb = b_i32;
                    let mut bo = (b_len - 1) as i32;
                    let mut bout = 1i32;
                    let mut pc = self.prefill.d_b_cur.ptr;
                    let mut ac = 1i32;
                    let mut pq = self.output_query.ptr;
                    let mut pout = self.d_mlp_h.ptr;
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
                    self.launch(stream, self.fns.depth_mix_b, (1, 1), 256, &mut args)?;
                    self.enqueue_rmsnorm_quant_q8_64(
                        stream,
                        self.d_mlp_h.ptr,
                        self.final_norm.ptr,
                        1,
                    )?;
                }
                if let Some(ch) = self.cert_head.as_ref().filter(|ch| ch.should_dispatch(1)) {
                    ch.enqueue_greedy(
                        &self.ctx,
                        stream,
                        self.pdl_all,
                        self.unembed_q8.codes_ptr(),
                        self.unembed_q8.scales64_ptr(),
                        0,
                        self.d_act_q8_64.ptr,
                        self.d_act_sc_64.ptr,
                        1,
                        self.d_token_out.ptr,
                        0,
                        0,
                    )?;
                    self.logits_dirty.set(true);
                } else {
                    self.enqueue_q8_gemv_ptrs(
                        stream,
                        self.unembed_q8.codes_ptr(),
                        self.unembed_q8.scales64_ptr(),
                        self.unembed_q8.cols(),
                        0,
                        VOCAB as i32,
                        0,
                        self.d_logits.ptr,
                        30.0,
                    )?;
                    self.logits_dirty.set(false);
                    let mut pl = self.d_logits.ptr;
                    let mut pt = self.d_token_out.ptr;
                    let mut am_args: [*mut c_void; 2] = [
                        (&mut pl as *mut _) as *mut c_void,
                        (&mut pt as *mut _) as *mut c_void,
                    ];
                    self.launch(stream, self.fns.argmax_b, (1, 1), 256, &mut am_args)?;
                }
            }
            BatchHeadMode::AllHeads => {
                if let (true, Some(taps), Some(f_f32_q8)) = (
                    fuse_tap3_into_all_heads,
                    &self.prefill.d_taps,
                    self.fns.depth_mix_rmsnorm_f32_quant_q8_64_b,
                ) {
                    let mut pb = self.prefill.d_b_blocks.ptr;
                    let mut nb = n_blocks as i32;
                    let mut sb = b_i32;
                    let mut bo = 0i32;
                    let mut bout = b_i32;
                    let mut pc = self.prefill.d_b_cur.ptr;
                    let mut ac = 1i32;
                    let mut pq = self.output_query.ptr;
                    let mut pg = self.final_norm.ptr;
                    let mut p_tap3 = taps.ptr + (3 * self.prefill.capacity * D * 4) as u64;
                    let mut pq8 = self.prefill.d_b_act_codes.ptr;
                    let mut psc = self.prefill.d_b_act_scales.ptr;
                    let mut args: [*mut c_void; 12] = [
                        (&mut pb as *mut _) as *mut c_void,
                        (&mut nb as *mut _) as *mut c_void,
                        (&mut sb as *mut _) as *mut c_void,
                        (&mut bo as *mut _) as *mut c_void,
                        (&mut bout as *mut _) as *mut c_void,
                        (&mut pc as *mut _) as *mut c_void,
                        (&mut ac as *mut _) as *mut c_void,
                        (&mut pq as *mut _) as *mut c_void,
                        (&mut pg as *mut _) as *mut c_void,
                        (&mut p_tap3 as *mut _) as *mut c_void,
                        (&mut pq8 as *mut _) as *mut c_void,
                        (&mut psc as *mut _) as *mut c_void,
                    ];
                    self.launch(stream, f_f32_q8, (1, b_u32), 256, &mut args)?;
                } else if let Some(f_fused) = self.fns.depth_mix_rmsnorm_quant_q8_64_b {
                    let mut pb = self.prefill.d_b_blocks.ptr;
                    let mut nb = n_blocks as i32;
                    let mut sb = b_i32;
                    let mut bo = 0i32;
                    let mut bout = b_i32;
                    let mut pc = self.prefill.d_b_cur.ptr;
                    let mut ac = 1i32;
                    let mut pq = self.output_query.ptr;
                    let mut pg = self.final_norm.ptr;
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
                    self.launch(stream, f_fused, (1, b_u32), 256, &mut args)?;
                } else {
                    let mut pb = self.prefill.d_b_blocks.ptr;
                    let mut nb = n_blocks as i32;
                    let mut sb = b_i32;
                    let mut bo = 0i32;
                    let mut bout = b_i32;
                    let mut pc = self.prefill.d_b_cur.ptr;
                    let mut ac = 1i32;
                    let mut pq = self.output_query.ptr;
                    let mut pout = self.prefill.layer_workspace.mlp_hidden;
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
                    self.launch(stream, self.fns.depth_mix_b, (1, b_u32), 256, &mut args)?;
                    self.enqueue_rmsnorm_quant_q8_64_b(
                        stream,
                        self.prefill.layer_workspace.mlp_hidden,
                        self.final_norm.ptr,
                        1,
                        b_len,
                    )?;
                }
                if let Some(ch) = self
                    .cert_head
                    .as_ref()
                    .filter(|ch| ch.should_dispatch_chunked_1709(b_len))
                {
                    let max_m = ch.max_m();
                    let mut row0 = 0usize;
                    while row0 < b_len {
                        let chunk_m = crate::generated_low_ir::ink2_cert_head_chunk_rows_1709_ir(
                            b_len as u64,
                            row0 as u64,
                            max_m as u64,
                        ) as usize;
                        ch.enqueue_greedy(
                            &self.ctx,
                            stream,
                            self.pdl_all,
                            self.unembed_q8.codes_ptr(),
                            self.unembed_q8.scales64_ptr(),
                            0,
                            self.prefill.d_b_act_codes.ptr + (row0 * D) as u64,
                            self.prefill.d_b_act_scales.ptr + (row0 * (D / 64) * 4) as u64,
                            chunk_m,
                            self.d_spec_tokens_out.ptr + (row0 * 4) as u64,
                            0,
                            0,
                        )?;
                        row0 += chunk_m;
                    }
                } else {
                    self.enqueue_q8_gemm_ptrs(
                        stream,
                        self.unembed_q8.codes_ptr(),
                        self.unembed_q8.scales64_ptr(),
                        self.unembed_q8.cols(),
                        0,
                        VOCAB as i32,
                        0,
                        b_len,
                        self.d_spec_logits.ptr,
                        VOCAB as i32,
                        30.0,
                    )?;
                    if let (true, Some(f_par_am_b)) =
                        (self.par_argmax && b_len <= 64, self.fns.argmax_par_b)
                    {
                        let mut pl = self.d_spec_logits.ptr;
                        let mut pval = self.d_sync_counters.ptr + 4352;
                        let mut pidx = self.d_sync_counters.ptr + 12544;
                        let mut pdone = self.d_sync_counters.ptr + 4096;
                        let mut pt = self.d_spec_tokens_out.ptr;
                        let mut am_args: [*mut c_void; 5] = [
                            (&mut pl as *mut _) as *mut c_void,
                            (&mut pval as *mut _) as *mut c_void,
                            (&mut pidx as *mut _) as *mut c_void,
                            (&mut pdone as *mut _) as *mut c_void,
                            (&mut pt as *mut _) as *mut c_void,
                        ];
                        self.launch(stream, f_par_am_b, (32, b_u32), 256, &mut am_args)?;
                    } else {
                        let mut pl = self.d_spec_logits.ptr;
                        let mut pt = self.d_spec_tokens_out.ptr;
                        let mut am_args: [*mut c_void; 2] = [
                            (&mut pl as *mut _) as *mut c_void,
                            (&mut pt as *mut _) as *mut c_void,
                        ];
                        self.launch(stream, self.fns.argmax_b, (b_u32, 1), 256, &mut am_args)?;
                    }
                }
            }
        }

        if self.ms_rows.get() != 0 {
            // Multi-sequence round: the host advances each sequence's own position.
            return Ok(());
        }
        let mut pp = self.d_pos.ptr;
        let mut delta = b_i32;
        let mut pos_args: [*mut c_void; 2] = [
            (&mut pp as *mut _) as *mut c_void,
            (&mut delta as *mut _) as *mut c_void,
        ];
        self.launch(stream, self.fns.inc_pos_by, (1, 1), 32, &mut pos_args)?;
        if self.basin_kv.is_some() || self.bounded_kv.is_some() {
            let mut pg = self.d_global_pos.ptr;
            let mut g_args: [*mut c_void; 2] = [
                (&mut pg as *mut _) as *mut c_void,
                (&mut delta as *mut _) as *mut c_void,
            ];
            self.launch(stream, self.fns.inc_pos_by, (1, 1), 32, &mut g_args)?;
            if let Some(ref bkv) = self.basin_kv {
                bkv.borrow_mut().global_eff_pos[self.cur_seq] += b_len;
            }
            if let Some(ref bkv) = self.bounded_kv {
                bkv.borrow_mut().eff_pos += b_len;
            }
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn pos_ptr_for_slot(&self, is_global: bool) -> CUdeviceptr {
        if is_global && (self.basin_kv.is_some() || self.bounded_kv.is_some()) {
            self.d_global_pos.ptr
        } else {
            self.d_pos.ptr
        }
    }

    pub(crate) fn set_global_pos_gpu(&self, stream: CUstream, pos: usize) -> Result<(), String> {
        let p_i32 = pos as i32;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    self.d_global_pos.ptr,
                    (&p_i32 as *const i32).cast(),
                    4,
                    stream,
                ),
                "HtoD(global_pos)",
            )
        }
    }

    /// Before `prep_qkv_and_cache_b` on a Global slot during prefill:
    /// captures the chunk's trailing query `Q` (`12 KiB` DtoH) and, once `host_pos > W`,
    /// selects `Top-K` sparse blocks via `SphereIndex` (`alpha = 0.25`) + `b + 1` 1-Hop
    /// and materializes `[0 .. W)` (`Sinks + Sparse + Local`) into `st.k_cache` / `st.v_cache`.
    pub(crate) fn basin_kv_prefill_prepare_slot(
        &self,
        stream: CUstream,
        s_idx: usize,
        st: &SlotStateGpu,
        b_len: usize,
    ) -> Result<(), String> {
        let Some(ref bkv) = self.basin_kv else {
            return Ok(());
        };
        let mut b = bkv.borrow_mut();
        let Some(b_idx) = b.slot_to_basin[s_idx] else {
            return Ok(());
        };
        let store_idx = self.cur_seq * b.n_global + b_idx;
        let need_materialize = self.host_pos > b.cfg.working_set;
        // Read trailing `min(b_len, 32)` queries from `qrgs` so the question tokens (not just
        // the trailing delimiter token) drive `SphereIndex` sparse block selection.
        self.ctx.sync_compute()?;
        let q_rows = b_len.min(32);
        let q_start_row = b_len - q_rows;
        let gqa = N_HEAD / N_KV;
        let inv_norm = 1.0f32 / ((q_rows * gqa) as f32);
        let b_ref = &mut *b;
        for q_head in b_ref.last_q_per_kv_head[store_idx].iter_mut().take(N_KV) {
            q_head.fill(0.0);
        }
        for r in 0..q_rows {
            let q_dev = self.prefill.layer_workspace.qrgs
                + ((q_start_row + r) * SWA_ALL_ROWS * size_of::<f32>()) as u64;
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyDtoH_v2)(
                        b_ref.q_stage.as_mut_ptr().cast(),
                        q_dev,
                        N_HEAD * HD * size_of::<f32>(),
                    ),
                    "DtoH(basin_kv_q)",
                )?;
            }
            for h in 0..N_KV {
                for g in 0..gqa {
                    let src = &b_ref.q_stage[(h * gqa + g) * HD..(h * gqa + g + 1) * HD];
                    for (dst, &v) in b_ref.last_q_per_kv_head[store_idx][h]
                        .iter_mut()
                        .zip(src.iter())
                    {
                        *dst += v * inv_norm;
                    }
                }
            }
        }
        if !need_materialize {
            return Ok(());
        }
        let total_toks = b_ref.stores[store_idx].total_tokens;
        b_ref.stores[store_idx].select_top_k_blocks(
            &b_ref.last_q_per_kv_head[store_idx],
            total_toks,
            &mut b_ref.sel_blocks,
        );
        let eff_len = b_ref.stores[store_idx].materialize_working_set_f16(
            &b_ref.sel_blocks,
            total_toks,
            &mut b_ref.stage_k,
            &mut b_ref.stage_v,
        );
        let bytes = eff_len * N_KV * HD * size_of::<u16>();
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    st.k_at(self.cur_seq),
                    b_ref.stage_k.as_ptr().cast(),
                    bytes,
                    stream,
                ),
                "HtoD(basin_kv_k)",
            )?;
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    st.v_at(self.cur_seq),
                    b_ref.stage_v.as_ptr().cast(),
                    bytes,
                    stream,
                ),
                "HtoD(basin_kv_v)",
            )?;
        }
        Ok(())
    }

    /// After `prep_qkv_and_cache_b` on a Global slot during prefill:
    /// copies the newly written chunk `[eff_pos .. eff_pos + b_len)` from GPU to Host RAM
    /// (`INT8` or `WHT-INT4`) and incrementally builds `SphereIndex` blocks.
    pub(crate) fn basin_kv_prefill_append_slot(
        &self,
        _stream: CUstream,
        s_idx: usize,
        st: &SlotStateGpu,
        b_len: usize,
    ) -> Result<(), String> {
        let Some(ref bkv) = self.basin_kv else {
            return Ok(());
        };
        let mut b = bkv.borrow_mut();
        let Some(b_idx) = b.slot_to_basin[s_idx] else {
            return Ok(());
        };
        let store_idx = self.cur_seq * b.n_global + b_idx;
        self.ctx.sync_compute()?;
        let row_bytes = N_KV * HD * size_of::<u16>();
        let off_bytes = (b.global_eff_pos[self.cur_seq] * row_bytes) as u64;
        let copy_bytes = b_len * row_bytes;
        let n_elems = b_len * N_KV * HD;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoH_v2)(
                    b.stage_k.as_mut_ptr().cast(),
                    st.k_at(self.cur_seq) + off_bytes,
                    copy_bytes,
                ),
                "DtoH(basin_kv_append_k)",
            )?;
            check_cu(
                (self.ctx.api.cuMemcpyDtoH_v2)(
                    b.stage_v.as_mut_ptr().cast(),
                    st.v_at(self.cur_seq) + off_bytes,
                    copy_bytes,
                ),
                "DtoH(basin_kv_append_v)",
            )?;
        }
        let b_ref = &mut *b;
        b_ref.stores[store_idx].append_f16_rows(
            &b_ref.stage_k[..n_elems],
            &b_ref.stage_v[..n_elems],
            b_len,
        )
    }

    /// After prefill completes (when `host_pos > W`), compacts all Global slots back into
    /// `[0 .. W)` using the trailing prompt query so `2,048` free decode slots `[W .. W+2048)`
    /// are available for full-speed GPU decode & speculative verification.
    pub(crate) fn basin_kv_compact_for_decode(&self) -> Result<(), String> {
        let Some(ref bkv) = self.basin_kv else {
            return Ok(());
        };
        let mut b = bkv.borrow_mut();
        if self.host_pos <= b.cfg.working_set {
            return Ok(());
        }
        let b_ref = &mut *b;
        let seq_base = self.cur_seq * b_ref.n_global;
        let mut final_eff = b_ref.cfg.working_set;
        for (s_idx, st) in self.slots.iter().enumerate() {
            let Some(b_idx) = b_ref.slot_to_basin[s_idx] else {
                continue;
            };
            let store_idx = seq_base + b_idx;
            let total_toks = b_ref.stores[store_idx].total_tokens;
            b_ref.stores[store_idx].select_top_k_blocks(
                &b_ref.last_q_per_kv_head[store_idx],
                total_toks,
                &mut b_ref.sel_blocks,
            );
            let eff_len = b_ref.stores[store_idx].materialize_working_set_f16(
                &b_ref.sel_blocks,
                total_toks,
                &mut b_ref.stage_k,
                &mut b_ref.stage_v,
            );
            final_eff = eff_len;
            let bytes = eff_len * N_KV * HD * size_of::<u16>();
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                        st.k_at(self.cur_seq),
                        b_ref.stage_k.as_ptr().cast(),
                        bytes,
                        self.ctx.compute_stream,
                    ),
                    "HtoD(basin_kv_compact_k)",
                )?;
                check_cu(
                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                        st.v_at(self.cur_seq),
                        b_ref.stage_v.as_ptr().cast(),
                        bytes,
                        self.ctx.compute_stream,
                    ),
                    "HtoD(basin_kv_compact_v)",
                )?;
            }
        }
        b_ref.global_eff_pos[self.cur_seq] = final_eff;
        drop(b);
        self.set_global_pos_gpu(self.ctx.compute_stream, final_eff)?;
        self.ctx.sync_compute()
    }
}
