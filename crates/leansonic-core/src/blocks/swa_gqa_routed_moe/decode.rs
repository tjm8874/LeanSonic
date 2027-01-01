//! Inkling-2 GPU decode graph capture, host-staging selection, and single-token decode.

use super::*;

impl Inkling2GpuEngine {
    /// Host-mapped loads depend on the PCIe link as well as the GPU. Time both
    /// paths on an actual spilled matrix before capturing the decode graph.
    pub(crate) fn select_host_up_staging(&self) -> Result<bool, String> {
        let target =
            self.layers
                .iter()
                .zip(&self.expert_weights)
                .find_map(
                    |(layer, weights)| match (&weights[0], &layer.expert_scales) {
                        (w @ TierBuf::HostPinned(_), ExpertScales::Nvfp4 { s13, a13, .. })
                            if self.use_moe_dp4a
                                && s13.kernels.nvfp4_staged_up.is_some()
                                && crate::generated_low_ir::ink2_pair_workspace_fits_1208_ir(
                                    self.prefill.layer_workspace.pair_output.byte_len as u64,
                                ) =>
                        {
                            Some((w, s13, a13))
                        }
                        _ => None,
                    },
                );
        let Some((w, scales, alpha)) = target else {
            return Ok(false);
        };
        match std::env::var("LEANSONIC_STAGE_HOST_UP").as_deref() {
            Ok("0") => return Ok(false),
            Ok("1") => return Ok(true),
            _ => {}
        }
        let stream = self.ctx.compute_stream;
        let mut times = [std::time::Duration::ZERO; 2];
        // Select distinct experts on both passes. Swapping the order balances warm-up bias.
        for (pass, order) in [[false, true], [true, false]].into_iter().enumerate() {
            let ids: Vec<u8> = (0..TOP_K)
                .flat_map(|k| ((pass * 7 + k * 13) as i32).to_le_bytes())
                .collect();
            self.d_sel_ids.copy_from_host_at(0, &ids)?;
            for mode in order {
                let _ = self.enqueue_nvfp4_up(stream, None, w, scales, alpha, mode)?;
                self.ctx.sync_compute()?;
                let start = Instant::now();
                for _ in 0..2 {
                    let _ = self.enqueue_nvfp4_up(stream, None, w, scales, alpha, mode)?;
                }
                self.ctx.sync_compute()?;
                times[mode as usize] += start.elapsed();
            }
        }
        // The first real router overwrites the probe IDs before any expert reads them.
        Ok(times[1].as_secs_f64() < 0.97 * times[0].as_secs_f64())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn enqueue_visit(
        &self,
        stream: CUstream,
        il: usize,
        slot_idx: usize,
        n_blocks: &mut usize,
        msg_base_ptr: CUdeviceptr,
        msg_inv_base_ptr: CUdeviceptr,
        force_short_attn: bool,
    ) -> Result<(), String> {
        let l = &self.layers[il];
        let st = &self.slots[slot_idx];
        let d_bytes = (D * 4) as u64;
        let has_msgs = crate::generated_low_ir::ink2_flag_set_1208_ir(msg_base_ptr);
        let distinct_k_v = crate::generated_low_ir::ink2_distinct_kv_1208_ir(l.global, has_msgs);
        let norm_count: u32 = crate::generated_low_ir::ink2_norm_count_1208_ir(distinct_k_v) as u32;

        // 1–3. Attention inputs `[xq, xk, xv]` + optional Loop Controller + `RMSNorm + Q8_64 / Q8_16_2T Quant`!
        let memt_active_visit =
            l.global && self.memt.as_ref().is_some_and(|m| m.mode != MemTMode::Off);
        let use_attn_q8_16 = crate::generated_low_ir::ink2_attn_q816_spec_ok_1208_ir(
            self.attn_q8_16 && l.wo_q8.q16.is_some(),
            1,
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
                    let mut pb = self.d_blocks.ptr;
                    let mut nb = *n_blocks as i32;
                    let mut sb = 1i32;
                    let mut bo = 0i32;
                    let mut bout = 1i32;
                    let mut pc = self.d_cur.ptr;
                    let mut ac = 1i32;
                    let mut pq = aq.ptr;
                    let mut pg = l.norms_packed.ptr;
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
                    self.launch_pdl(stream, f_fused, (n_q, 1), 256, &mut args)?;
                } else {
                    let mut pb = self.d_blocks.ptr;
                    let mut nb = *n_blocks as i32;
                    let mut pc = self.d_cur.ptr;
                    let mut ac = 1i32;
                    let mut pq = aq.ptr;
                    let mut pout = self.d_inputs.ptr;
                    let mut b3 = 0i32;
                    let mut args: [*mut c_void; 7] = [
                        (&mut pb as *mut _) as *mut c_void,
                        (&mut nb as *mut _) as *mut c_void,
                        (&mut pc as *mut _) as *mut c_void,
                        (&mut ac as *mut _) as *mut c_void,
                        (&mut pq as *mut _) as *mut c_void,
                        (&mut pout as *mut _) as *mut c_void,
                        (&mut b3 as *mut _) as *mut c_void,
                    ];
                    self.launch_pdl(stream, self.fns.depth_mix, (n_q, 1), 256, &mut args)?;
                    if use_attn_q8_16 {
                        self.enqueue_rmsnorm_quant_q8_16_2t_b(
                            stream,
                            self.d_inputs.ptr,
                            l.norms_packed.ptr,
                            self.d_act_q8_64.ptr,
                            self.d_act_sc_64.ptr,
                            norm_count,
                            1,
                            true,
                        )?;
                    } else {
                        self.enqueue_rmsnorm_quant_q8_64(
                            stream,
                            self.d_inputs.ptr,
                            l.norms_packed.ptr,
                            norm_count,
                        )?;
                    }
                }
            } else {
                // Layer 0 (`il == 0`): `!l.global && !has_msgs`, quantize `d_cur` directly (`0` `copy_d` launches!)
                debug_assert!(!distinct_k_v);
                if use_attn_q8_16 {
                    self.enqueue_rmsnorm_quant_q8_16_2t_b(
                        stream,
                        self.d_cur.ptr,
                        l.norms_packed.ptr,
                        self.d_act_q8_64.ptr,
                        self.d_act_sc_64.ptr,
                        1,
                        1,
                        true,
                    )?;
                } else {
                    self.enqueue_rmsnorm_quant_q8_64(
                        stream,
                        self.d_cur.ptr,
                        l.norms_packed.ptr,
                        1,
                    )?;
                }
            }
        } else {
            let aq = l.attn_query.as_ref().unwrap();
            let n_q: u32 = crate::generated_low_ir::ink2_num_queries_1208_ir(
                crate::generated_low_ir::ink2_is_global_layer_1208_ir(il as u64),
            ) as u32;
            let mut pb = self.d_blocks.ptr;
            let mut nb = *n_blocks as i32;
            let mut pc = self.d_cur.ptr;
            let mut ac = 1i32;
            let mut pq = aq.ptr;
            let mut pout = self.d_inputs.ptr;
            let mut b3 = i32::from(!l.global);
            let inv_cur_ptr = if let Some(f_dmi) = self.fns.depth_mix_inv {
                let mut pinv = self.d_ctrl_inv_cur.ptr;
                let mut args: [*mut c_void; 8] = [
                    (&mut pb as *mut _) as *mut c_void,
                    (&mut nb as *mut _) as *mut c_void,
                    (&mut pc as *mut _) as *mut c_void,
                    (&mut ac as *mut _) as *mut c_void,
                    (&mut pq as *mut _) as *mut c_void,
                    (&mut pout as *mut _) as *mut c_void,
                    (&mut b3 as *mut _) as *mut c_void,
                    (&mut pinv as *mut _) as *mut c_void,
                ];
                self.launch_pdl(stream, f_dmi, (n_q, 1), 256, &mut args)?;
                self.d_ctrl_inv_cur.ptr
            } else {
                let mut args: [*mut c_void; 7] = [
                    (&mut pb as *mut _) as *mut c_void,
                    (&mut nb as *mut _) as *mut c_void,
                    (&mut pc as *mut _) as *mut c_void,
                    (&mut ac as *mut _) as *mut c_void,
                    (&mut pq as *mut _) as *mut c_void,
                    (&mut pout as *mut _) as *mut c_void,
                    (&mut b3 as *mut _) as *mut c_void,
                ];
                self.launch_pdl(stream, self.fns.depth_mix, (n_q, 1), 256, &mut args)?;
                0
            };
            self.enqueue_ctrl_n(
                stream,
                self.d_inputs.ptr,
                msg_base_ptr,
                inv_cur_ptr,
                msg_inv_base_ptr,
                l.ctrl3.as_ref().unwrap(),
                3,
            )?;
            if use_attn_q8_16 {
                self.enqueue_rmsnorm_quant_q8_16_2t_b(
                    stream,
                    self.d_inputs.ptr,
                    l.norms_packed.ptr,
                    self.d_act_q8_64.ptr,
                    self.d_act_sc_64.ptr,
                    norm_count,
                    1,
                    true,
                )?;
            } else {
                self.enqueue_rmsnorm_quant_q8_64(
                    stream,
                    self.d_inputs.ptr,
                    l.norms_packed.ptr,
                    norm_count,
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
                        self.d_inputs.ptr,
                        l.norms_packed.ptr,
                        1,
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
        let v_raw_ptr: CUdeviceptr;

        if use_attn_q8_16 {
            if !crate::generated_low_ir::ink2_distinct_kv_1208_ir(l.global, has_msgs) {
                self.enqueue_q8_16_2t_gemm_slice_at(
                    stream,
                    &l.wq_all_q8,
                    0,
                    SWA_ALL_ROWS as i32,
                    0,
                    1,
                    self.d_act_q8_64.ptr,
                    self.d_act_sc_64.ptr,
                    self.d_qrgs.ptr,
                    SWA_ALL_ROWS as i32,
                    true,
                )?;
                k_raw_ptr = self.d_qrgs.ptr + (SWA_K_OFFSET as u64) * 4;
                v_raw_ptr = self.d_qrgs.ptr + (SWA_V_OFFSET as u64) * 4;
            } else {
                self.enqueue_q8_16_2t_qkv3(
                    stream,
                    l,
                    self.d_act_q8_64.ptr,
                    self.d_act_sc_64.ptr,
                    self.d_qrgs.ptr,
                    self.d_k_raw.ptr,
                    self.d_v_raw.ptr,
                    1,
                    true,
                )?;
                k_raw_ptr = self.d_k_raw.ptr;
                v_raw_ptr = self.d_v_raw.ptr;
            }
        } else if !crate::generated_low_ir::ink2_distinct_kv_1208_ir(l.global, has_msgs) {
            self.enqueue_q8_gemv_slice_at(
                stream,
                &l.wq_all_q8,
                0,
                SWA_ALL_ROWS as i32,
                0,
                self.d_qrgs.ptr,
                0.0,
            )?;
            k_raw_ptr = self.d_qrgs.ptr + (SWA_K_OFFSET as u64) * 4;
            v_raw_ptr = self.d_qrgs.ptr + (SWA_V_OFFSET as u64) * 4;
        } else if let Some(f_qkv3) = self.fns.q8_dp4a_qkv3_gemv {
            let (wk_codes, wk_sc, rk, wv_codes, wv_sc, rv) =
                if crate::generated_low_ir::ink2_is_global_layer_1208_ir(il as u64) {
                    let wk = l.wk_glob_q8.as_ref().unwrap();
                    let wv = l.wv_glob_q8.as_ref().unwrap();
                    (
                        wk.codes.ptr,
                        wk.scales64.ptr,
                        1056i32,
                        wv.codes.ptr,
                        wv.scales64.ptr,
                        1056i32,
                    )
                } else {
                    (
                        l.wq_all_q8.codes.ptr + (SWA_K_OFFSET * D) as u64,
                        l.wq_all_q8.scales64.ptr + (SWA_K_OFFSET * (D / 64) * 4) as u64,
                        1024i32,
                        l.wq_all_q8.codes.ptr + (SWA_V_OFFSET * D) as u64,
                        l.wq_all_q8.scales64.ptr + (SWA_V_OFFSET * (D / 64) * 4) as u64,
                        1024i32,
                    )
                };
            let mut pwq = l.wq_all_q8.codes.ptr;
            let mut pwqs = l.wq_all_q8.scales64.ptr;
            let mut rq = QRGS_ROWS as i32;
            let mut pyq = self.d_qrgs.ptr;
            let mut pwk = wk_codes;
            let mut pwks = wk_sc;
            let mut rk_mut = rk;
            let mut pyk = self.d_k_raw.ptr;
            let mut pwv = wv_codes;
            let mut pwvs = wv_sc;
            let mut rv_mut = rv;
            let mut pyv = self.d_v_raw.ptr;
            let mut px = self.d_act_q8_64.ptr;
            let mut pxs = self.d_act_sc_64.ptr;
            let mut args: [*mut c_void; 14] = [
                (&mut pwq as *mut _) as *mut c_void,
                (&mut pwqs as *mut _) as *mut c_void,
                (&mut rq as *mut _) as *mut c_void,
                (&mut pyq as *mut _) as *mut c_void,
                (&mut pwk as *mut _) as *mut c_void,
                (&mut pwks as *mut _) as *mut c_void,
                (&mut rk_mut as *mut _) as *mut c_void,
                (&mut pyk as *mut _) as *mut c_void,
                (&mut pwv as *mut _) as *mut c_void,
                (&mut pwvs as *mut _) as *mut c_void,
                (&mut rv_mut as *mut _) as *mut c_void,
                (&mut pyv as *mut _) as *mut c_void,
                (&mut px as *mut _) as *mut c_void,
                (&mut pxs as *mut _) as *mut c_void,
            ];
            let (f_use, rows_per_cta) = match (self.c3072_r1, self.fns.q8_dp4a_qkv3_gemv_r1) {
                (true, Some(f_r1)) => (f_r1, 8u32),
                _ => (f_qkv3, 16u32),
            };
            let grid_x = (QRGS_ROWS as u32).div_ceil(rows_per_cta)
                + (rk as u32).div_ceil(rows_per_cta)
                + (rv as u32).div_ceil(rows_per_cta);
            self.launch_pdl(stream, f_use, (grid_x, 1), 256, &mut args)?;
            k_raw_ptr = self.d_k_raw.ptr;
            v_raw_ptr = self.d_v_raw.ptr;
        } else if crate::generated_low_ir::ink2_is_global_layer_1208_ir(il as u64) {
            self.enqueue_q8_gemv_slice_at(
                stream,
                &l.wq_all_q8,
                0,
                QRGS_ROWS as i32,
                0,
                self.d_qrgs.ptr,
                0.0,
            )?;
            self.enqueue_q8_gemv_slice_at(
                stream,
                l.wk_glob_q8.as_ref().unwrap(),
                0,
                1056,
                1,
                self.d_k_raw.ptr,
                0.0,
            )?;
            self.enqueue_q8_gemv_slice_at(
                stream,
                l.wv_glob_q8.as_ref().unwrap(),
                0,
                1056,
                2,
                self.d_v_raw.ptr,
                0.0,
            )?;
            k_raw_ptr = self.d_k_raw.ptr;
            v_raw_ptr = self.d_v_raw.ptr;
        } else {
            self.enqueue_q8_gemv_slice_at(
                stream,
                &l.wq_all_q8,
                0,
                QRGS_ROWS as i32,
                0,
                self.d_qrgs.ptr,
                0.0,
            )?;
            self.enqueue_q8_gemv_slice_at(
                stream,
                &l.wq_all_q8,
                SWA_K_OFFSET,
                1024,
                1,
                self.d_k_raw.ptr,
                0.0,
            )?;
            self.enqueue_q8_gemv_slice_at(
                stream,
                &l.wq_all_q8,
                SWA_V_OFFSET,
                1024,
                2,
                self.d_v_raw.ptr,
                0.0,
            )?;
            k_raw_ptr = self.d_k_raw.ptr;
            v_raw_ptr = self.d_v_raw.ptr;
        }

        // 5 + 6. K/V Short-Conv4 + Q/R/K Clip + V Head-RMSNorm + Log-Scaling + KV Cache Write
        let q_ptr = self.d_qrgs.ptr;
        let r_ptr = q_ptr + 3072 * 4;
        let gate_ptr = r_ptr + 384 * 4;
        let sink_ptr = gate_ptr + 3072 * 4;
        if let (true, Some(f_kv_prep)) = (self.kv_conv_prep, self.fns.kv_conv4_prep_cache) {
            let mut pq = q_ptr;
            let mut pr = r_ptr;
            let mut pkr = k_raw_ptr;
            let mut pwk = l.k_conv4.ptr;
            let mut phk = st.hist_k_at(self.cur_seq);
            let mut pvr = v_raw_ptr;
            let mut pwv = l.v_conv4.ptr;
            let mut phv = st.hist_v_at(self.cur_seq);
            let mut pqc = l.q_clip.ptr;
            let mut prc = l.rel_clip.ptr;
            let mut pkc = st.k_at(self.cur_seq);
            let mut pvc = st.v_at(self.cur_seq);
            let (mut pks, mut pvs) = st.kv_scale_ptrs_at(self.cur_seq);
            let mut ppos = self.pos_ptr_for_slot(l.global);
            let mut cap = st.kv_cap as i32;
            let mut ig = i32::from(l.global);
            let mut args: [*mut c_void; 17] = [
                (&mut pq as *mut _) as *mut c_void,
                (&mut pr as *mut _) as *mut c_void,
                (&mut pkr as *mut _) as *mut c_void,
                (&mut pwk as *mut _) as *mut c_void,
                (&mut phk as *mut _) as *mut c_void,
                (&mut pvr as *mut _) as *mut c_void,
                (&mut pwv as *mut _) as *mut c_void,
                (&mut phv as *mut _) as *mut c_void,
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
            self.launch_pdl(stream, f_kv_prep, (5, 1), 256, &mut args)?;
        } else {
            if let Some(f_kv2) = self.fns.short_conv4_kv2 {
                let mut pk = k_raw_ptr;
                let mut pwk = l.k_conv4.ptr;
                let mut pdk =
                    crate::generated_low_ir::ink2_dyn_ptr_off_1208_ir(l.global, k_raw_ptr);
                let mut phk = st.hist_k_at(self.cur_seq);
                let mut pok = self.d_k_conv.ptr;
                let mut pv = v_raw_ptr;
                let mut pwv = l.v_conv4.ptr;
                let mut pdv =
                    crate::generated_low_ir::ink2_dyn_ptr_off_1208_ir(l.global, v_raw_ptr);
                let mut phv = st.hist_v_at(self.cur_seq);
                let mut pov = self.d_v_conv.ptr;
                let mut hd = i32::from(l.global);
                let mut args: [*mut c_void; 11] = [
                    (&mut pk as *mut _) as *mut c_void,
                    (&mut pwk as *mut _) as *mut c_void,
                    (&mut pdk as *mut _) as *mut c_void,
                    (&mut phk as *mut _) as *mut c_void,
                    (&mut pok as *mut _) as *mut c_void,
                    (&mut pv as *mut _) as *mut c_void,
                    (&mut pwv as *mut _) as *mut c_void,
                    (&mut pdv as *mut _) as *mut c_void,
                    (&mut phv as *mut _) as *mut c_void,
                    (&mut pov as *mut _) as *mut c_void,
                    (&mut hd as *mut _) as *mut c_void,
                ];
                self.launch_pdl(stream, f_kv2, (4, 2), 256, &mut args)?;
            } else {
                for (raw_ptr, conv_w, hist_ptr, dst_ptr) in [
                    (
                        k_raw_ptr,
                        l.k_conv4.ptr,
                        st.hist_k_at(self.cur_seq),
                        self.d_k_conv.ptr,
                    ),
                    (
                        v_raw_ptr,
                        l.v_conv4.ptr,
                        st.hist_v_at(self.cur_seq),
                        self.d_v_conv.ptr,
                    ),
                ] {
                    let mut p_cur = raw_ptr;
                    let mut p_w = conv_w;
                    let mut p_dyn =
                        crate::generated_low_ir::ink2_dyn_ptr_off_1208_ir(l.global, raw_ptr);
                    let mut p_hist = hist_ptr;
                    let mut p_out = dst_ptr;
                    let mut p_res: CUdeviceptr = 0;
                    let mut ch = 1024i32;
                    let mut hd = i32::from(l.global);
                    let mut dr = 0i32;
                    let mut args: [*mut c_void; 9] = [
                        (&mut p_cur as *mut _) as *mut c_void,
                        (&mut p_w as *mut _) as *mut c_void,
                        (&mut p_dyn as *mut _) as *mut c_void,
                        (&mut p_hist as *mut _) as *mut c_void,
                        (&mut p_out as *mut _) as *mut c_void,
                        (&mut p_res as *mut _) as *mut c_void,
                        (&mut ch as *mut _) as *mut c_void,
                        (&mut hd as *mut _) as *mut c_void,
                        (&mut dr as *mut _) as *mut c_void,
                    ];
                    self.launch_pdl(stream, self.fns.short_conv4, (4, 1), 256, &mut args)?;
                }
            }

            let mut pq = q_ptr;
            let mut pr = r_ptr;
            let mut pk = self.d_k_conv.ptr;
            let mut pv = self.d_v_conv.ptr;
            let mut pqc = l.q_clip.ptr;
            let mut prc = l.rel_clip.ptr;
            let mut pkc = st.k_at(self.cur_seq);
            let mut pvc = st.v_at(self.cur_seq);
            let (mut pks, mut pvs) = st.kv_scale_ptrs_at(self.cur_seq);
            let mut ppos = self.pos_ptr_for_slot(l.global);
            let mut cap = st.kv_cap as i32;
            let mut ig = i32::from(l.global);
            let mut args: [*mut c_void; 13] = [
                (&mut pq as *mut _) as *mut c_void,
                (&mut pr as *mut _) as *mut c_void,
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
            self.launch_pdl(stream, self.fns.prep_qkv_and_cache, (5, 1), 256, &mut args)?;
        }

        // 7. GQA Relative-Bias + Sink Attention + In-Register `Q8_64` Epilogue!
        let mut dec_attn_done = false;
        if !memt_read_active && crate::generated_low_ir::ink2_is_global_layer_1208_ir(il as u64) {
            if let (Some(ref bkv_cell), Some(ref bfns)) = (&self.bounded_kv, &self.bkv_fns) {
                let g_idx = bkv_cell.borrow().slot_to_global[slot_idx].expect("Global slot index");
                let mut sb_ptr = bkv_cell.borrow().slot_bias[g_idx].ptr;
                let mut pqrgs = self.d_qrgs.ptr;
                let mut qstride = SWA_ALL_ROWS as i32;
                let mut prp = l.rel_proj.ptr;
                let mut pkc = st.k_at(self.cur_seq);
                let mut pvc = st.v_at(self.cur_seq);
                let (mut pks, mut pvs) = st.kv_scale_ptrs_at(self.cur_seq);
                let mut ppos = self.pos_ptr_for_slot(true);
                let split_bias_fn = if use_attn_q8_16 {
                    bfns.gqa_attn_split_fused_q8_16_2t_dec_bias
                } else if crate::generated_low_ir::ink2_is_int8_kv_1208_ir(pks) {
                    bfns.gqa_attn_split_fused_q8_dec_i8_bias
                } else {
                    bfns.gqa_attn_split_fused_q8_dec_bias
                };
                if let (true, Some(f_split)) = (
                    crate::generated_low_ir::ink2_global_split_enabled_1208_ir(
                        self.attn_split_g_decode_global as u64,
                    ),
                    split_bias_fn,
                ) {
                    let mut cap = st.kv_cap as i32;
                    let mut ig = 1i32;
                    let mut pml = self.d_dec_part_ml.ptr;
                    let mut po = self.d_dec_part_o.ptr;
                    let mut pdone = self.d_sync_counters.ptr;
                    let mut pq8 = self.d_act_q8_64.ptr;
                    let mut psc = self.d_act_sc_64.ptr;
                    let mut args: [*mut c_void; 16] = [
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
                        (&mut pml as *mut _) as *mut c_void,
                        (&mut po as *mut _) as *mut c_void,
                        (&mut pdone as *mut _) as *mut c_void,
                        (&mut pq8 as *mut _) as *mut c_void,
                        (&mut psc as *mut _) as *mut c_void,
                        (&mut sb_ptr as *mut _) as *mut c_void,
                    ];
                    let g_u32 = self.attn_split_g_decode_global.max(1) as u32;
                    self.launch_pdl(stream, f_split, (8, g_u32), 256, &mut args)?;
                } else {
                    let mut bi = 1i32;
                    let mut pout = self.d_attn_out.ptr;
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
                    self.launch_pdl(
                        stream,
                        bfns.gqa_rel_sink_attn_bias_b,
                        (24, 1),
                        256,
                        &mut args,
                    )?;
                    if use_attn_q8_16 {
                        self.enqueue_quant_q8_16_2t_b(
                            stream,
                            self.d_attn_out.ptr,
                            self.d_act_q8_64.ptr,
                            self.d_act_sc_64.ptr,
                            3072,
                            1,
                        )?;
                    } else {
                        self.enqueue_quant_q8_64(stream, self.d_attn_out.ptr, 3072)?;
                    }
                }
                dec_attn_done = true;
            }
        }
        let g_dec = if force_short_attn {
            0
        } else {
            crate::generated_low_ir::ink2_global_attn_split_g_1208_ir(
                l.global,
                self.attn_split_g_decode_global as u64,
                self.attn_split_g_decode as u64,
            ) as usize
        };
        if dec_attn_done {
            // Opt-in `--bounded-kv merge` slot_bias Global attention completed above.
        } else if crate::generated_low_ir::ink2_flag_zero_1208_ir(g_dec as u64) {
            let q8_opt = if memt_read_active {
                None
            } else if use_attn_q8_16 {
                if self.g1_attn {
                    self.fns.gqa_attn_g1_q8_16_2t_decode.map(|f| (f, 8u32))
                } else {
                    None
                }
            } else {
                let g1_opt = self.attn_g1_q8_fn(st).map(|f| (f, 8u32));
                g1_opt.or_else(|| self.attn_q8_fn(st, true).map(|f| (f, 24u32)))
            };
            if let Some((f_attn_q8, attn_ctas)) = q8_opt {
                let mut pqrgs = self.d_qrgs.ptr;
                let mut qstride = SWA_ALL_ROWS as i32;
                let mut prp = l.rel_proj.ptr;
                let mut pkc = st.k_at(self.cur_seq);
                let mut pvc = st.v_at(self.cur_seq);
                let (mut pks, mut pvs) = st.kv_scale_ptrs_at(self.cur_seq);
                let mut ppos = self.pos_ptr_for_slot(l.global);
                let mut cap = st.kv_cap as i32;
                let mut ig = i32::from(l.global);
                let mut pq8 = self.d_act_q8_64.ptr;
                let mut psc = self.d_act_sc_64.ptr;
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
                self.launch_pdl(stream, f_attn_q8, (attn_ctas, 1), 256, &mut args)?;
            } else {
                let mut pq = q_ptr;
                let mut pr = r_ptr;
                let mut pg = gate_ptr;
                let mut ps = sink_ptr;
                let mut prp = l.rel_proj.ptr;
                let mut pkc = st.k_at(self.cur_seq);
                let mut pvc = st.v_at(self.cur_seq);
                let (mut pks, mut pvs) = st.kv_scale_ptrs_at(self.cur_seq);
                let mut ppos = self.pos_ptr_for_slot(l.global);
                let mut cap = st.kv_cap as i32;
                let mut ig = i32::from(l.global);
                let mut pout = self.d_attn_out.ptr;
                let mut args: [*mut c_void; 13] = [
                    (&mut pq as *mut _) as *mut c_void,
                    (&mut pr as *mut _) as *mut c_void,
                    (&mut pg as *mut _) as *mut c_void,
                    (&mut ps as *mut _) as *mut c_void,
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
                self.launch(stream, self.fns.gqa_rel_sink_attn, (24, 1), 256, &mut args)?;
                if memt_read_active {
                    self.memt.as_ref().unwrap().add_readout_to_attn_out(
                        stream,
                        self.d_attn_out.ptr,
                        1,
                    )?;
                }
                if use_attn_q8_16 {
                    self.enqueue_quant_q8_16_2t_b(
                        stream,
                        self.d_attn_out.ptr,
                        self.d_act_q8_64.ptr,
                        self.d_act_sc_64.ptr,
                        3072,
                        1,
                    )?;
                } else {
                    self.enqueue_quant_q8_64(stream, self.d_attn_out.ptr, 3072)?;
                }
            }
        } else {
            self.enqueue_gqa_attn_split_impl(
                stream,
                self.d_qrgs.ptr,
                SWA_ALL_ROWS as i32,
                l.rel_proj.ptr,
                st.k_at(self.cur_seq),
                st.v_at(self.cur_seq),
                st.kv_scale_ptrs_at(self.cur_seq),
                st.kv_cap as i32,
                i32::from(l.global),
                self.d_attn_out.ptr,
                self.d_act_q8_64.ptr,
                self.d_act_sc_64.ptr,
                1,
                None,
                use_attn_q8_16,
                memt_read_active,
            )?;
        }

        // 8. `wo` Planar `Q8_64 / Q8_16_2T` `__dp4a` Projection + `attn_sconv` (+ fused block-start save!)
        let is_block_start = il.is_multiple_of(6);
        let save_blk_ptr = if is_block_start {
            let blk_dst = self.d_blocks.ptr + (*n_blocks as u64) * d_bytes;
            *n_blocks += 1;
            blk_dst
        } else {
            0
        };
        let wants_mlp_q8_16 =
            matches!(l.expert_scales, ExpertScales::Nvfp4 { .. }) && self.use_moe_dp4a;
        let can_fuse_sc_save = self.sc_save_fuse
            && ((!has_msgs && self.fns.sc_save_depth_mix_rmsnorm_d_quant_q8_16.is_some())
                || (has_msgs && self.fns.sc_save_depth_mix_inv.is_some()));
        let mut sc_save_deferred = false;
        if let (true, false, true, Some(f_wo_r1)) = (
            use_attn_q8_16,
            can_fuse_sc_save,
            self.solo_wo_conv_q16,
            self.fns.wo_conv4_save_q8_16_2t_c3072_r1,
        ) {
            let (ref wo_c16, ref wo_s16) = *l.wo_q8.q16.as_ref().unwrap();
            let mut pw = wo_c16.ptr;
            let mut pws = wo_s16.ptr;
            let mut px = self.d_act_q8_64.ptr;
            let mut pxs = self.d_act_sc_64.ptr;
            let mut pwc = l.attn_conv4.ptr;
            let mut phist = st.hist_attn_at(self.cur_seq);
            let mut pcur = self.d_cur.ptr;
            let mut psave = save_blk_ptr;
            let mut dr = i32::from(!is_block_start);
            let mut args: [*mut c_void; 9] = [
                (&mut pw as *mut _) as *mut c_void,
                (&mut pws as *mut _) as *mut c_void,
                (&mut px as *mut _) as *mut c_void,
                (&mut pxs as *mut _) as *mut c_void,
                (&mut pwc as *mut _) as *mut c_void,
                (&mut phist as *mut _) as *mut c_void,
                (&mut pcur as *mut _) as *mut c_void,
                (&mut psave as *mut _) as *mut c_void,
                (&mut dr as *mut _) as *mut c_void,
            ];
            self.launch_pdl(stream, f_wo_r1, ((D / 8) as u32, 1), 256, &mut args)?;
        } else if let (true, false, true, Some(f_wo_q16)) = (
            use_attn_q8_16,
            can_fuse_sc_save,
            self.solo_wo_conv_q16,
            self.fns.wo_conv4_save_q8_16_2t_c3072_r8_b8,
        ) {
            let (ref wo_c16, ref wo_s16) = *l.wo_q8.q16.as_ref().unwrap();
            let mut pw = wo_c16.ptr;
            let mut pws = wo_s16.ptr;
            let mut px = self.d_act_q8_64.ptr;
            let mut pxs = self.d_act_sc_64.ptr;
            let mut pwc = l.attn_conv4.ptr;
            let mut phist = st.hist_attn_at(self.cur_seq);
            let mut pcur = self.d_cur.ptr;
            let mut psave = save_blk_ptr;
            let mut pseq: CUdeviceptr = 0;
            let mut bi = 1i32;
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
            self.launch_pdl(stream, f_wo_q16, ((D / 8) as u32, 1), 256, &mut args)?;
        } else if let (false, true, Some(f_wo_conv)) = (
            use_attn_q8_16,
            self.solo_conv_fuse,
            self.fns.wo_conv4_save_c3072,
        ) {
            let mut pw = l.wo_q8.codes.ptr;
            let mut pws = l.wo_q8.scales64.ptr;
            let mut px = self.d_act_q8_64.ptr;
            let mut pxs = self.d_act_sc_64.ptr;
            let mut pwc = l.attn_conv4.ptr;
            let mut phist = st.hist_attn_at(self.cur_seq);
            let mut pcur = self.d_cur.ptr;
            let mut psave = save_blk_ptr;
            let mut dr = i32::from(!is_block_start);
            let mut args: [*mut c_void; 9] = [
                (&mut pw as *mut _) as *mut c_void,
                (&mut pws as *mut _) as *mut c_void,
                (&mut px as *mut _) as *mut c_void,
                (&mut pxs as *mut _) as *mut c_void,
                (&mut pwc as *mut _) as *mut c_void,
                (&mut phist as *mut _) as *mut c_void,
                (&mut pcur as *mut _) as *mut c_void,
                (&mut psave as *mut _) as *mut c_void,
                (&mut dr as *mut _) as *mut c_void,
            ];
            self.launch_pdl(stream, f_wo_conv, (144, 1), 256, &mut args)?;
        } else {
            if use_attn_q8_16 {
                self.enqueue_q8_16_2t_gemm_slice_at(
                    stream,
                    &l.wo_q8,
                    0,
                    D as i32,
                    0,
                    1,
                    self.d_act_q8_64.ptr,
                    self.d_act_sc_64.ptr,
                    self.d_wo_out.ptr,
                    D as i32,
                    true,
                )?;
            } else {
                self.enqueue_q8_gemv_slice_at(
                    stream,
                    &l.wo_q8,
                    0,
                    D as i32,
                    0,
                    self.d_wo_out.ptr,
                    0.0,
                )?;
            }
            if can_fuse_sc_save {
                sc_save_deferred = true;
            } else if let Some(f_sc_save) = self.fns.short_conv4_save {
                let mut p_cur = self.d_wo_out.ptr;
                let mut p_w = l.attn_conv4.ptr;
                let mut p_dyn: CUdeviceptr = 0;
                let mut p_hist = st.hist_attn_at(self.cur_seq);
                let mut p_out = self.d_cur.ptr;
                let mut p_res = if is_block_start { 0 } else { self.d_cur.ptr };
                let mut p_save = save_blk_ptr;
                let mut ch = D as i32;
                let mut hd = 0i32;
                let mut dr = i32::from(!is_block_start);
                let mut args: [*mut c_void; 10] = [
                    (&mut p_cur as *mut _) as *mut c_void,
                    (&mut p_w as *mut _) as *mut c_void,
                    (&mut p_dyn as *mut _) as *mut c_void,
                    (&mut p_hist as *mut _) as *mut c_void,
                    (&mut p_out as *mut _) as *mut c_void,
                    (&mut p_res as *mut _) as *mut c_void,
                    (&mut p_save as *mut _) as *mut c_void,
                    (&mut ch as *mut _) as *mut c_void,
                    (&mut hd as *mut _) as *mut c_void,
                    (&mut dr as *mut _) as *mut c_void,
                ];
                self.launch_pdl(stream, f_sc_save, (9, 1), 256, &mut args)?;
            } else {
                if crate::generated_low_ir::ink2_flag_set_1208_ir(save_blk_ptr) {
                    self.enqueue_copy_d(stream, self.d_cur.ptr, save_blk_ptr)?;
                }
                let mut p_cur = self.d_wo_out.ptr;
                let mut p_w = l.attn_conv4.ptr;
                let mut p_dyn: CUdeviceptr = 0;
                let mut p_hist = st.hist_attn_at(self.cur_seq);
                let mut p_out = self.d_cur.ptr;
                let mut p_res = if is_block_start { 0 } else { self.d_cur.ptr };
                let mut ch = D as i32;
                let mut hd = 0i32;
                let mut dr = i32::from(!is_block_start);
                let mut args: [*mut c_void; 9] = [
                    (&mut p_cur as *mut _) as *mut c_void,
                    (&mut p_w as *mut _) as *mut c_void,
                    (&mut p_dyn as *mut _) as *mut c_void,
                    (&mut p_hist as *mut _) as *mut c_void,
                    (&mut p_out as *mut _) as *mut c_void,
                    (&mut p_res as *mut _) as *mut c_void,
                    (&mut ch as *mut _) as *mut c_void,
                    (&mut hd as *mut _) as *mut c_void,
                    (&mut dr as *mut _) as *mut c_void,
                ];
                self.launch_pdl(stream, self.fns.short_conv4, (9, 1), 256, &mut args)?;
            }
        }

        // 9. Fused MLP Prologue (`depth_mix + rmsnorm_d + quant_q8_16` when `!has_msgs`)
        let mut mlp_h_ready = false;
        let mut mlp_q8_16_ready = false;
        if sc_save_deferred && !crate::generated_low_ir::ink2_flag_set_1208_ir(msg_base_ptr) {
            let f_sc_mlp = self.fns.sc_save_depth_mix_rmsnorm_d_quant_q8_16.unwrap();
            let mut pwo = self.d_wo_out.ptr;
            let mut pwc = l.attn_conv4.ptr;
            let mut phist = st.hist_attn_at(self.cur_seq);
            let mut pcur = self.d_cur.ptr;
            let mut psave = save_blk_ptr;
            let mut dr = i32::from(!is_block_start);
            let mut pb = self.d_blocks.ptr;
            let mut nb = *n_blocks as i32;
            let mut pq = l.mlp_query.ptr;
            let mut pg = l.mlp_norm.ptr;
            let mut pout = self.d_mlp_h.ptr;
            let mut dq = i32::from(wants_mlp_q8_16);
            let mut pq8 = self.d_act_q8_16.ptr;
            let mut psc = self.d_act_sc_16.ptr;
            let mut args: [*mut c_void; 14] = [
                (&mut pwo as *mut _) as *mut c_void,
                (&mut pwc as *mut _) as *mut c_void,
                (&mut phist as *mut _) as *mut c_void,
                (&mut pcur as *mut _) as *mut c_void,
                (&mut psave as *mut _) as *mut c_void,
                (&mut dr as *mut _) as *mut c_void,
                (&mut pb as *mut _) as *mut c_void,
                (&mut nb as *mut _) as *mut c_void,
                (&mut pq as *mut _) as *mut c_void,
                (&mut pg as *mut _) as *mut c_void,
                (&mut pout as *mut _) as *mut c_void,
                (&mut dq as *mut _) as *mut c_void,
                (&mut pq8 as *mut _) as *mut c_void,
                (&mut psc as *mut _) as *mut c_void,
            ];
            self.launch_pdl(stream, f_sc_mlp, (1, 1), 256, &mut args)?;
            mlp_h_ready = true;
            mlp_q8_16_ready = wants_mlp_q8_16;
        } else if !crate::generated_low_ir::ink2_flag_set_1208_ir(msg_base_ptr) {
            if let Some(f_mlp_fused) = self.fns.depth_mix_rmsnorm_d_quant_q8_16_b {
                let mut pb = self.d_blocks.ptr;
                let mut nb = *n_blocks as i32;
                let mut sb = 1i32;
                let mut bo = 0i32;
                let mut pc = self.d_cur.ptr;
                let mut ac = 1i32;
                let mut pq = l.mlp_query.ptr;
                let mut pg = l.mlp_norm.ptr;
                let mut pout = self.d_mlp_h.ptr;
                let mut dq = i32::from(wants_mlp_q8_16);
                let mut pq8 = self.d_act_q8_16.ptr;
                let mut psc = self.d_act_sc_16.ptr;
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
                self.launch_pdl(stream, f_mlp_fused, (1, 1), 256, &mut args)?;
                mlp_h_ready = true;
                mlp_q8_16_ready = wants_mlp_q8_16;
            }
        }
        if !mlp_h_ready {
            let mut pb = self.d_blocks.ptr;
            let mut nb = *n_blocks as i32;
            let mut pc = self.d_cur.ptr;
            let mut ac = 1i32;
            let mut pq = l.mlp_query.ptr;
            let mut pout = self.d_mlp_h.ptr;
            let mut b3 = 0i32;
            let inv_cur_ptr = if sc_save_deferred
                && crate::generated_low_ir::ink2_flag_set_1208_ir(msg_base_ptr)
            {
                let f_sc_dmi = self.fns.sc_save_depth_mix_inv.unwrap();
                let mut pwo = self.d_wo_out.ptr;
                let mut pwc = l.attn_conv4.ptr;
                let mut phist = st.hist_attn_at(self.cur_seq);
                let mut psave = save_blk_ptr;
                let mut dr = i32::from(!is_block_start);
                let mut pinv = self.d_ctrl_inv_cur.ptr;
                let mut args: [*mut c_void; 11] = [
                    (&mut pwo as *mut _) as *mut c_void,
                    (&mut pwc as *mut _) as *mut c_void,
                    (&mut phist as *mut _) as *mut c_void,
                    (&mut pc as *mut _) as *mut c_void,
                    (&mut psave as *mut _) as *mut c_void,
                    (&mut dr as *mut _) as *mut c_void,
                    (&mut pb as *mut _) as *mut c_void,
                    (&mut nb as *mut _) as *mut c_void,
                    (&mut pq as *mut _) as *mut c_void,
                    (&mut pout as *mut _) as *mut c_void,
                    (&mut pinv as *mut _) as *mut c_void,
                ];
                self.launch_pdl(stream, f_sc_dmi, (1, 1), 256, &mut args)?;
                self.d_ctrl_inv_cur.ptr
            } else if crate::generated_low_ir::ink2_flag_set_1208_ir(msg_base_ptr) {
                if let Some(f_dmi) = self.fns.depth_mix_inv {
                    let mut pinv = self.d_ctrl_inv_cur.ptr;
                    let mut args: [*mut c_void; 8] = [
                        (&mut pb as *mut _) as *mut c_void,
                        (&mut nb as *mut _) as *mut c_void,
                        (&mut pc as *mut _) as *mut c_void,
                        (&mut ac as *mut _) as *mut c_void,
                        (&mut pq as *mut _) as *mut c_void,
                        (&mut pout as *mut _) as *mut c_void,
                        (&mut b3 as *mut _) as *mut c_void,
                        (&mut pinv as *mut _) as *mut c_void,
                    ];
                    self.launch_pdl(stream, f_dmi, (1, 1), 256, &mut args)?;
                    self.d_ctrl_inv_cur.ptr
                } else {
                    let mut args: [*mut c_void; 7] = [
                        (&mut pb as *mut _) as *mut c_void,
                        (&mut nb as *mut _) as *mut c_void,
                        (&mut pc as *mut _) as *mut c_void,
                        (&mut ac as *mut _) as *mut c_void,
                        (&mut pq as *mut _) as *mut c_void,
                        (&mut pout as *mut _) as *mut c_void,
                        (&mut b3 as *mut _) as *mut c_void,
                    ];
                    self.launch_pdl(stream, self.fns.depth_mix, (1, 1), 256, &mut args)?;
                    0
                }
            } else {
                let mut args: [*mut c_void; 7] = [
                    (&mut pb as *mut _) as *mut c_void,
                    (&mut nb as *mut _) as *mut c_void,
                    (&mut pc as *mut _) as *mut c_void,
                    (&mut ac as *mut _) as *mut c_void,
                    (&mut pq as *mut _) as *mut c_void,
                    (&mut pout as *mut _) as *mut c_void,
                    (&mut b3 as *mut _) as *mut c_void,
                ];
                self.launch_pdl(stream, self.fns.depth_mix, (1, 1), 256, &mut args)?;
                0
            };
            if crate::generated_low_ir::ink2_flag_set_1208_ir(msg_base_ptr) {
                let mlp_inv_msg =
                    if crate::generated_low_ir::ink2_flag_set_1208_ir(msg_inv_base_ptr) {
                        msg_inv_base_ptr + 3 * 4
                    } else {
                        0
                    };
                self.enqueue_ctrl_n(
                    stream,
                    self.d_mlp_h.ptr,
                    msg_base_ptr + 3 * d_bytes,
                    inv_cur_ptr,
                    mlp_inv_msg,
                    l.ctrl_mlp.as_ref().unwrap(),
                    1,
                )?;
            }
            if wants_mlp_q8_16 {
                if let Some(f_rn_q8) = self.fns.rmsnorm_d_quant_q8_16_b {
                    let mut pin = self.d_mlp_h.ptr;
                    let mut pg = l.mlp_norm.ptr;
                    let mut pout = self.d_mlp_h.ptr;
                    let mut pq8 = self.d_act_q8_16.ptr;
                    let mut psc = self.d_act_sc_16.ptr;
                    let mut args: [*mut c_void; 5] = [
                        (&mut pin as *mut _) as *mut c_void,
                        (&mut pg as *mut _) as *mut c_void,
                        (&mut pout as *mut _) as *mut c_void,
                        (&mut pq8 as *mut _) as *mut c_void,
                        (&mut psc as *mut _) as *mut c_void,
                    ];
                    self.launch_pdl(stream, f_rn_q8, (1, 1), 256, &mut args)?;
                    mlp_q8_16_ready = true;
                }
            }
            if !mlp_q8_16_ready {
                let mut pin = self.d_mlp_h.ptr;
                let mut pg = l.mlp_norm.ptr;
                let mut pout = self.d_mlp_h.ptr;
                let mut hg = 1i32;
                let mut args: [*mut c_void; 4] = [
                    (&mut pin as *mut _) as *mut c_void,
                    (&mut pg as *mut _) as *mut c_void,
                    (&mut pout as *mut _) as *mut c_void,
                    (&mut hg as *mut _) as *mut c_void,
                ];
                self.launch_pdl(stream, self.fns.rmsnorm_d, (1, 1), 256, &mut args)?;
            }
        }

        // 10. Exact BF16 Router + Warp-Butterfly TopK8 + Wide `uint4` Full-GPU MoE!
        if let (true, Some(f_rg)) = (self.fuse_router, self.fns.router_gemv_topk8) {
            let mut pw = l.router_w.ptr;
            let mut px = self.d_mlp_h.ptr;
            let mut pl = self.d_router_logits.ptr;
            let mut pb = l.router_bias.ptr;
            let mut pids = self.d_sel_ids.ptr;
            let mut pwts = self.d_sel_wts.ptr;
            let mut pdone = self.d_router_done.ptr;
            let mut args: [*mut c_void; 7] = [
                (&mut pw as *mut _) as *mut c_void,
                (&mut px as *mut _) as *mut c_void,
                (&mut pl as *mut _) as *mut c_void,
                (&mut pb as *mut _) as *mut c_void,
                (&mut pids as *mut _) as *mut c_void,
                (&mut pwts as *mut _) as *mut c_void,
                (&mut pdone as *mut _) as *mut c_void,
            ];
            self.launch_pdl(stream, f_rg, (N_EXP as u32, 1), 32, &mut args)?;
        } else {
            self.enqueue_bf16_gemv(
                stream,
                l.router_w.ptr,
                self.d_mlp_h.ptr,
                self.d_router_logits.ptr,
                N_EXP as i32,
                D as i32,
                0.0,
            )?;
            let mut pl = self.d_router_logits.ptr;
            let mut pb = l.router_bias.ptr;
            let mut pids = self.d_sel_ids.ptr;
            let mut pwts = self.d_sel_wts.ptr;
            let mut args: [*mut c_void; 4] = [
                (&mut pl as *mut _) as *mut c_void,
                (&mut pb as *mut _) as *mut c_void,
                (&mut pids as *mut _) as *mut c_void,
                (&mut pwts as *mut _) as *mut c_void,
            ];
            if let (true, Some(f_par)) = (self.par_topk, self.fns.router_topk8_par) {
                self.launch_pdl(stream, f_par, (1, 1), 512, &mut args)?;
            } else {
                self.launch_pdl(stream, self.fns.router_topk8, (1, 1), 32, &mut args)?;
            }
        }

        let [w13, w2] = &self.expert_weights[il];
        let mut mlp_conv_done = false;
        match &l.expert_scales {
            ExpertScales::Nvfp4 { s13, a13, s2, a2 } => {
                if self.use_moe_dp4a {
                    if !mlp_q8_16_ready {
                        self.enqueue_quant_q8_16(stream, self.d_mlp_h.ptr, 1, D)?;
                    }
                    let q8_fused =
                        self.enqueue_nvfp4_up(stream, Some(il), w13, s13, a13, self.stage_host_up)?;
                    let (mut pxq, mut pxs) = if q8_fused {
                        (self.d_moe_q8_16.ptr, self.d_moe_sc_16.ptr)
                    } else {
                        self.enqueue_quant_q8_16(stream, self.d_moe_act.ptr, TOP_K, FF)?;
                        (self.d_act_q8_16.ptr, self.d_act_sc_16.ptr)
                    };
                    let mut pids = self.d_sel_ids.ptr;
                    let mut ps2 = s2.buffer.ptr;
                    let mut pa2 = a2.ptr;
                    let mut pwts = self.d_sel_wts.ptr;
                    let allow_xw = self.moe_down_xw == 2
                        || (self.moe_down_xw == 1 && matches!(w2, TierBuf::Vram(_)));
                    let ternary = self.ternary_down_layers[il];
                    let xw = if ternary {
                        s2.kernels.ternary_down
                    } else {
                        s2.kernels.nvfp4_dp4a_down_xw
                    };
                    let conv = if ternary {
                        s2.kernels.ternary_down_conv
                    } else {
                        s2.kernels.nvfp4_dp4a_down_xw_conv
                    };
                    let fuse = self.down_conv_fuse || self.solo_conv_fuse;
                    let mut pw2 = if allow_xw && (xw.is_some() || (fuse && conv.is_some())) {
                        w2.ptr()
                    } else {
                        self.raw_nvfp4_down(il, stream, w2)?
                    };
                    if let (true, true, Some(f_conv)) = (allow_xw, fuse, conv) {
                        let mut pwc = l.mlp_conv4.ptr;
                        let mut phist = st.hist_mlp_at(self.cur_seq);
                        let mut pcur = self.d_cur.ptr;
                        let mut dn_conv_args: [*mut c_void; 10] = [
                            (&mut pw2 as *mut _) as *mut c_void,
                            (&mut ps2 as *mut _) as *mut c_void,
                            (&mut pa2 as *mut _) as *mut c_void,
                            (&mut pxq as *mut _) as *mut c_void,
                            (&mut pxs as *mut _) as *mut c_void,
                            (&mut pids as *mut _) as *mut c_void,
                            (&mut pwts as *mut _) as *mut c_void,
                            (&mut pwc as *mut _) as *mut c_void,
                            (&mut phist as *mut _) as *mut c_void,
                            (&mut pcur as *mut _) as *mut c_void,
                        ];
                        self.launch_pdl(
                            stream,
                            f_conv,
                            ((D / 2) as u32, 1),
                            256,
                            &mut dn_conv_args,
                        )?;
                        mlp_conv_done = true;
                    } else {
                        let mut py = self.d_moe_y.ptr;
                        let mut dn_args: [*mut c_void; 8] = [
                            (&mut pw2 as *mut _) as *mut c_void,
                            (&mut ps2 as *mut _) as *mut c_void,
                            (&mut pa2 as *mut _) as *mut c_void,
                            (&mut pxq as *mut _) as *mut c_void,
                            (&mut pxs as *mut _) as *mut c_void,
                            (&mut pids as *mut _) as *mut c_void,
                            (&mut pwts as *mut _) as *mut c_void,
                            (&mut py as *mut _) as *mut c_void,
                        ];
                        if let (true, Some(f)) = (allow_xw, xw) {
                            self.launch_pdl(stream, f, ((D / 2) as u32, 1), 256, &mut dn_args)?;
                        } else {
                            self.launch(
                                stream,
                                s2.kernels.nvfp4_dp4a_down,
                                (288, 1),
                                256,
                                &mut dn_args,
                            )?;
                        }
                    }
                } else {
                    let mut pw13 = self.raw_nvfp4_up(stream, w13)?;
                    let mut ps13 = s13.buffer.ptr;
                    let mut pa13 = a13.ptr;
                    let mut px = self.d_mlp_h.ptr;
                    let mut pids = self.d_sel_ids.ptr;
                    let mut pact = self.d_moe_act.ptr;
                    let mut up_args: [*mut c_void; 6] = [
                        (&mut pw13 as *mut _) as *mut c_void,
                        (&mut ps13 as *mut _) as *mut c_void,
                        (&mut pa13 as *mut _) as *mut c_void,
                        (&mut px as *mut _) as *mut c_void,
                        (&mut pids as *mut _) as *mut c_void,
                        (&mut pact as *mut _) as *mut c_void,
                    ];
                    self.launch(
                        stream,
                        s13.kernels
                            .nvfp4_up_situ
                            .ok_or("row-major NVFP4 gate reader unavailable for these weights")?,
                        (288, 8),
                        256,
                        &mut up_args,
                    )?;

                    let mut pw2 = self.raw_nvfp4_down(il, stream, w2)?;
                    let mut ps2 = s2.buffer.ptr;
                    let mut pa2 = a2.ptr;
                    let mut pwts = self.d_sel_wts.ptr;
                    let mut py = self.d_moe_y.ptr;
                    let mut dn_args: [*mut c_void; 7] = [
                        (&mut pw2 as *mut _) as *mut c_void,
                        (&mut ps2 as *mut _) as *mut c_void,
                        (&mut pa2 as *mut _) as *mut c_void,
                        (&mut pact as *mut _) as *mut c_void,
                        (&mut pids as *mut _) as *mut c_void,
                        (&mut pwts as *mut _) as *mut c_void,
                        (&mut py as *mut _) as *mut c_void,
                    ];
                    self.launch(stream, s2.kernels.nvfp4_down, (288, 1), 256, &mut dn_args)?;
                }
            }
            ExpertScales::Mxfp8 { s13, s2 } => {
                let (mut pw13, up_kernel) = if self.direct_device_up {
                    (
                        w13.ptr(),
                        s13.kernels
                            .mxfp8_up_situ_u4
                            .ok_or("missing ink2_moe_mxfp8_up_situ_u4")?,
                    )
                } else {
                    (
                        self.mxfp8_weight_ptr(stream, w13, 2 * FF * D, true)?,
                        s13.kernels.mxfp8_up_situ,
                    )
                };
                let mut ps13 = s13.buffer.ptr;
                let mut px = self.d_mlp_h.ptr;
                let mut pids = self.d_sel_ids.ptr;
                let mut pact = self.d_moe_act.ptr;
                let mut up_args: [*mut c_void; 5] = [
                    (&mut pw13 as *mut _) as *mut c_void,
                    (&mut ps13 as *mut _) as *mut c_void,
                    (&mut px as *mut _) as *mut c_void,
                    (&mut pids as *mut _) as *mut c_void,
                    (&mut pact as *mut _) as *mut c_void,
                ];
                self.launch_pdl(stream, up_kernel, (288, 8), 256, &mut up_args)?;

                let mut pw2 = self.mxfp8_weight_ptr(stream, w2, FF * D, true)?;
                let mut ps2 = s2.buffer.ptr;
                let mut pwts = self.d_sel_wts.ptr;
                let allow_xw = self.moe_down_xw == 2
                    || (self.moe_down_xw == 1 && matches!(w2, TierBuf::Vram(_)));
                if let (true, true, Some(f_conv)) = (
                    allow_xw,
                    self.down_conv_fuse || self.solo_conv_fuse,
                    s2.kernels.mxfp8_down_xw_conv,
                ) {
                    let mut pwc = l.mlp_conv4.ptr;
                    let mut phist = st.hist_mlp_at(self.cur_seq);
                    let mut pcur = self.d_cur.ptr;
                    let mut dn_conv_args: [*mut c_void; 8] = [
                        (&mut pw2 as *mut _) as *mut c_void,
                        (&mut ps2 as *mut _) as *mut c_void,
                        (&mut pact as *mut _) as *mut c_void,
                        (&mut pids as *mut _) as *mut c_void,
                        (&mut pwts as *mut _) as *mut c_void,
                        (&mut pwc as *mut _) as *mut c_void,
                        (&mut phist as *mut _) as *mut c_void,
                        (&mut pcur as *mut _) as *mut c_void,
                    ];
                    self.launch_pdl(stream, f_conv, ((D / 2) as u32, 1), 256, &mut dn_conv_args)?;
                    mlp_conv_done = true;
                } else {
                    let mut py = self.d_moe_y.ptr;
                    let mut dn_args: [*mut c_void; 6] = [
                        (&mut pw2 as *mut _) as *mut c_void,
                        (&mut ps2 as *mut _) as *mut c_void,
                        (&mut pact as *mut _) as *mut c_void,
                        (&mut pids as *mut _) as *mut c_void,
                        (&mut pwts as *mut _) as *mut c_void,
                        (&mut py as *mut _) as *mut c_void,
                    ];
                    if let (true, Some(f)) = (allow_xw, s2.kernels.mxfp8_down_xw) {
                        self.launch_pdl(stream, f, ((D / 2) as u32, 1), 256, &mut dn_args)?;
                    } else {
                        self.launch(stream, s2.kernels.mxfp8_down, (288, 1), 256, &mut dn_args)?;
                    }
                }
            }
            ExpertScales::Flist { w13, w2 } => {
                let rt = self
                    .flist_rt
                    .as_ref()
                    .ok_or("FLIST layer loaded without FlistRuntime")?;
                rt.enqueue_moe_layer(
                    &self.ctx,
                    stream,
                    w13,
                    w2,
                    self.d_mlp_h.ptr,
                    self.d_sel_ids.ptr,
                    self.d_sel_wts.ptr,
                    1,
                    self.d_moe_y.ptr,
                )?;
            }
        }

        // 11. `mlp_sconv` + Residual Add in-place into `d_cur`!
        if !mlp_conv_done {
            let mut p_cur = self.d_moe_y.ptr;
            let mut p_w = l.mlp_conv4.ptr;
            let mut p_dyn: CUdeviceptr = 0;
            let mut p_hist = st.hist_mlp_at(self.cur_seq);
            let mut p_out = self.d_cur.ptr;
            let mut p_res = self.d_cur.ptr;
            let mut ch = D as i32;
            let mut hd = 0i32;
            let mut dr = 1i32;
            let mut args: [*mut c_void; 9] = [
                (&mut p_cur as *mut _) as *mut c_void,
                (&mut p_w as *mut _) as *mut c_void,
                (&mut p_dyn as *mut _) as *mut c_void,
                (&mut p_hist as *mut _) as *mut c_void,
                (&mut p_out as *mut _) as *mut c_void,
                (&mut p_res as *mut _) as *mut c_void,
                (&mut ch as *mut _) as *mut c_void,
                (&mut hd as *mut _) as *mut c_void,
                (&mut dr as *mut _) as *mut c_void,
            ];
            self.launch_pdl(stream, self.fns.short_conv4, (9, 1), 256, &mut args)?;
        }

        if let Some(taps) = &self.prefill.d_taps {
            if let Some(tap_idx) = crate::generated_spec::INK2_TAP_SLOTS_SSOT
                .iter()
                .position(|&s| s == slot_idx)
            {
                let dst = taps.ptr + (tap_idx * self.prefill.capacity * D * 4) as u64;
                self.enqueue_copy_d(stream, self.d_cur.ptr, dst)?;
            }
        }

        Ok(())
    }

    pub(crate) fn enqueue_step_impl(
        &self,
        stream: CUstream,
        prefill_only: bool,
        force_short_attn: bool,
    ) -> Result<(), String> {
        let d_bytes = (D * 4) as u64;

        // 0. Embed + `embed_norm` (`prefill_only` indexes `d_prefill_tokens[*d_pos]` on GPU!)
        {
            let mut pe = self.embed.ptr();
            let mut pn = self.embed_norm.ptr;
            let mut pt = if prefill_only {
                self.d_prefill_tokens.ptr
            } else {
                self.d_token_in.ptr
            };
            let mut pp = self.d_pos.ptr;
            let mut up = i32::from(prefill_only);
            let mut px = self.d_cur.ptr;
            let mut args: [*mut c_void; 6] = [
                (&mut pe as *mut _) as *mut c_void,
                (&mut pn as *mut _) as *mut c_void,
                (&mut pt as *mut _) as *mut c_void,
                (&mut pp as *mut _) as *mut c_void,
                (&mut up as *mut _) as *mut c_void,
                (&mut px as *mut _) as *mut c_void,
            ];
            self.launch(stream, self.fns.embed_rmsnorm, (1, 1), 256, &mut args)?;
        }

        let mut n_blocks = 0usize;
        for il in 0..crate::generated_spec::INK2_LOOP_PRELUDE_END_SSOT {
            self.enqueue_visit(stream, il, il, &mut n_blocks, 0, 0, force_short_attn)?;
        }
        debug_assert_eq!(n_blocks, 1);
        if let Some(f_setup) = self.fns.loop_pass_setup_b {
            let mut p_cur = self.d_cur.ptr;
            let mut p_blk = self.d_blocks.ptr;
            let mut p_px = self.d_prelude_x.ptr;
            let mut p_pb0 = self.d_prelude_block0.ptr;
            let mut p_bank = self.d_bank.ptr;
            let mut bi = 1i32;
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
            self.launch_pdl(stream, f_setup, (9, 1), 256, &mut args)?;
        } else {
            self.enqueue_copy_d(stream, self.d_cur.ptr, self.d_prelude_x.ptr)?;
            self.enqueue_copy_d(stream, self.d_blocks.ptr, self.d_prelude_block0.ptr)?;
        }

        for pass in 0..crate::generated_spec::INK2_LOOP_PASSES_SSOT {
            let mut have_msg_invs = false;
            if crate::generated_low_ir::ink2_pass_needs_setup_1208_ir(pass as u64) {
                if let Some(f_setup) = self.fns.loop_pass_setup_b {
                    let mut p_cur = self.d_cur.ptr;
                    let mut p_blk = self.d_blocks.ptr;
                    let mut p_px = self.d_prelude_x.ptr;
                    let mut p_pb0 = self.d_prelude_block0.ptr;
                    let mut p_bank = self.d_bank.ptr;
                    let mut bi = 1i32;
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
                    self.launch_pdl(stream, f_setup, (9, 1), 256, &mut args)?;
                } else {
                    self.enqueue_copy_d(stream, self.d_blocks.ptr + 2 * d_bytes, self.d_bank.ptr)?;
                    self.enqueue_copy_d(stream, self.d_cur.ptr, self.d_bank.ptr + d_bytes)?;
                    self.enqueue_copy_d(stream, self.d_prelude_x.ptr, self.d_cur.ptr)?;
                    self.enqueue_copy_d(stream, self.d_prelude_block0.ptr, self.d_blocks.ptr)?;
                }
                n_blocks = 1;
                // Precompute ALL `12 * 4 = 48` cross-pass messages (+ RMS inverses!) in ONE `48`-CTA launch!
                let mut pb = self.d_bank.ptr;
                let mut nb = 2i32;
                let mut pc: CUdeviceptr = 0;
                let mut ac = 0i32;
                let mut pq = self.d_all_msg_queries.ptr;
                let mut pout = self.d_msgs.ptr;
                let mut b3 = 0i32;
                if let Some(f_dmi) = self.fns.depth_mix_inv {
                    let mut pinv = self.d_ctrl_inv_msgs.ptr;
                    let mut args: [*mut c_void; 8] = [
                        (&mut pb as *mut _) as *mut c_void,
                        (&mut nb as *mut _) as *mut c_void,
                        (&mut pc as *mut _) as *mut c_void,
                        (&mut ac as *mut _) as *mut c_void,
                        (&mut pq as *mut _) as *mut c_void,
                        (&mut pout as *mut _) as *mut c_void,
                        (&mut b3 as *mut _) as *mut c_void,
                        (&mut pinv as *mut _) as *mut c_void,
                    ];
                    self.launch_pdl(stream, f_dmi, (48, 1), 256, &mut args)?;
                    have_msg_invs = true;
                } else {
                    let mut args: [*mut c_void; 7] = [
                        (&mut pb as *mut _) as *mut c_void,
                        (&mut nb as *mut _) as *mut c_void,
                        (&mut pc as *mut _) as *mut c_void,
                        (&mut ac as *mut _) as *mut c_void,
                        (&mut pq as *mut _) as *mut c_void,
                        (&mut pout as *mut _) as *mut c_void,
                        (&mut b3 as *mut _) as *mut c_void,
                    ];
                    self.launch_pdl(stream, self.fns.depth_mix, (48, 1), 256, &mut args)?;
                }
            }
            for ip in crate::generated_spec::INK2_LOOP_PRELUDE_END_SSOT
                ..crate::generated_spec::INK2_LOOP_BODY_END_SSOT
            {
                let slot = if crate::generated_low_ir::ink2_flag_zero_1208_ir(pass as u64) {
                    ip
                } else {
                    N_LAYER + (pass - 1) * 12 + (ip - 6)
                };
                let (msg_ptr, msg_inv_ptr) =
                    if crate::generated_low_ir::ink2_pass_needs_setup_1208_ir(pass as u64) {
                        let m_off = (ip - 6) * 4;
                        (
                            self.d_msgs.ptr + (m_off as u64) * d_bytes,
                            if have_msg_invs {
                                self.d_ctrl_inv_msgs.ptr + (m_off as u64) * 4
                            } else {
                                0
                            },
                        )
                    } else {
                        (0, 0)
                    };
                self.enqueue_visit(
                    stream,
                    ip,
                    slot,
                    &mut n_blocks,
                    msg_ptr,
                    msg_inv_ptr,
                    force_short_attn,
                )?;
            }
        }

        for il in
            crate::generated_spec::INK2_LOOP_BODY_END_SSOT..crate::generated_spec::INK2_N_LAYER_SSOT
        {
            self.enqueue_visit(stream, il, il, &mut n_blocks, 0, 0, force_short_attn)?;
        }
        debug_assert_eq!(n_blocks, 4);

        if prefill_only {
            if let Some(taps) = &self.prefill.d_taps {
                if let Some(f_mlp_fused) = self.fns.depth_mix_rmsnorm_d_quant_q8_16_b {
                    let mut pb = self.d_blocks.ptr;
                    let mut nb = n_blocks as i32;
                    let mut sb = 1i32;
                    let mut bo = 0i32;
                    let mut pc = self.d_cur.ptr;
                    let mut ac = 1i32;
                    let mut pq = self.output_query.ptr;
                    let mut pg = self.final_norm.ptr;
                    let mut p_tap3 = taps.ptr + (3 * self.prefill.capacity * D * 4) as u64;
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
                    self.launch_pdl(stream, f_mlp_fused, (1, 1), 256, &mut args)?;
                } else {
                    let mut pb = self.d_blocks.ptr;
                    let mut nb = n_blocks as i32;
                    let mut pc = self.d_cur.ptr;
                    let mut ac = 1i32;
                    let mut pq = self.output_query.ptr;
                    let mut pout = self.d_mlp_h.ptr;
                    let mut b3 = 0i32;
                    let mut args: [*mut c_void; 7] = [
                        (&mut pb as *mut _) as *mut c_void,
                        (&mut nb as *mut _) as *mut c_void,
                        (&mut pc as *mut _) as *mut c_void,
                        (&mut ac as *mut _) as *mut c_void,
                        (&mut pq as *mut _) as *mut c_void,
                        (&mut pout as *mut _) as *mut c_void,
                        (&mut b3 as *mut _) as *mut c_void,
                    ];
                    self.launch_pdl(stream, self.fns.depth_mix, (1, 1), 256, &mut args)?;
                    let mut pin = self.d_mlp_h.ptr;
                    let mut pg = self.final_norm.ptr;
                    let mut p_tap3 = taps.ptr + (3 * self.prefill.capacity * D * 4) as u64;
                    let mut hg = 1i32;
                    let mut rn_args: [*mut c_void; 4] = [
                        (&mut pin as *mut _) as *mut c_void,
                        (&mut pg as *mut _) as *mut c_void,
                        (&mut p_tap3 as *mut _) as *mut c_void,
                        (&mut hg as *mut _) as *mut c_void,
                    ];
                    self.launch_pdl(stream, self.fns.rmsnorm_d, (1, 1), 256, &mut rn_args)?;
                }
            }
            let mut pp = self.d_pos.ptr;
            let mut args: [*mut c_void; 1] = [(&mut pp as *mut _) as *mut c_void];
            self.launch_pdl(stream, self.fns.inc_pos, (1, 1), 32, &mut args)?;
            if self.basin_kv.is_some() || self.bounded_kv.is_some() {
                let mut pg = self.d_global_pos.ptr;
                let mut g_args: [*mut c_void; 1] = [(&mut pg as *mut _) as *mut c_void];
                self.launch_pdl(stream, self.fns.inc_pos, (1, 1), 32, &mut g_args)?;
            }
            return Ok(());
        }

        // Output Depth Mix + Fused `final_norm + Q8_64` + Planar `Q8_64` `unembed` (`softcap = 30.0`) + ArgMax
        if let (true, Some(f_fused)) = (
            !self.has_neural_drafter(),
            self.fns.depth_mix_rmsnorm_quant_q8_64_b,
        ) {
            let mut pb = self.d_blocks.ptr;
            let mut nb = n_blocks as i32;
            let mut sb = 1i32;
            let mut bo = 0i32;
            let mut bout = 1i32;
            let mut pc = self.d_cur.ptr;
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
            self.launch_pdl(stream, f_fused, (1, 1), 256, &mut args)?;
        } else {
            let mut pb = self.d_blocks.ptr;
            let mut nb = n_blocks as i32;
            let mut pc = self.d_cur.ptr;
            let mut ac = 1i32;
            let mut pq = self.output_query.ptr;
            let mut pout = self.d_mlp_h.ptr;
            let mut b3 = 0i32;
            let mut args: [*mut c_void; 7] = [
                (&mut pb as *mut _) as *mut c_void,
                (&mut nb as *mut _) as *mut c_void,
                (&mut pc as *mut _) as *mut c_void,
                (&mut ac as *mut _) as *mut c_void,
                (&mut pq as *mut _) as *mut c_void,
                (&mut pout as *mut _) as *mut c_void,
                (&mut b3 as *mut _) as *mut c_void,
            ];
            self.launch_pdl(stream, self.fns.depth_mix, (1, 1), 256, &mut args)?;
            if let Some(taps) = &self.prefill.d_taps {
                let mut pin = self.d_mlp_h.ptr;
                let mut pg = self.final_norm.ptr;
                let mut p_tap3 = taps.ptr + (3 * self.prefill.capacity * D * 4) as u64;
                let mut hg = 1i32;
                let mut rn_args: [*mut c_void; 4] = [
                    (&mut pin as *mut _) as *mut c_void,
                    (&mut pg as *mut _) as *mut c_void,
                    (&mut p_tap3 as *mut _) as *mut c_void,
                    (&mut hg as *mut _) as *mut c_void,
                ];
                self.launch_pdl(stream, self.fns.rmsnorm_d, (1, 1), 256, &mut rn_args)?;
            }
            self.enqueue_rmsnorm_quant_q8_64(stream, self.d_mlp_h.ptr, self.final_norm.ptr, 1)?;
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
                self.d_token_in.ptr,
                self.d_pos.ptr,
                1,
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
            if let (true, Some(f_par_am)) = (self.par_argmax, self.fns.argmax_par_and_inc_pos) {
                let mut pl = self.d_logits.ptr;
                let mut pval = self.d_sync_counters.ptr + 2304;
                let mut pidx = self.d_sync_counters.ptr + 2560;
                let mut pdone = self.d_sync_counters.ptr + 2048;
                let mut pt = self.d_token_in.ptr;
                let mut pp = self.d_pos.ptr;
                let mut args: [*mut c_void; 6] = [
                    (&mut pl as *mut _) as *mut c_void,
                    (&mut pval as *mut _) as *mut c_void,
                    (&mut pidx as *mut _) as *mut c_void,
                    (&mut pdone as *mut _) as *mut c_void,
                    (&mut pt as *mut _) as *mut c_void,
                    (&mut pp as *mut _) as *mut c_void,
                ];
                self.launch_pdl(stream, f_par_am, (32, 1), 256, &mut args)?;
            } else {
                let mut pl = self.d_logits.ptr;
                let mut pt = self.d_token_in.ptr;
                let mut pp = self.d_pos.ptr;
                let mut args: [*mut c_void; 3] = [
                    (&mut pl as *mut _) as *mut c_void,
                    (&mut pt as *mut _) as *mut c_void,
                    (&mut pp as *mut _) as *mut c_void,
                ];
                self.launch_pdl(stream, self.fns.argmax_and_inc_pos, (1, 1), 256, &mut args)?;
            }
        }
        if self.basin_kv.is_some() || self.bounded_kv.is_some() {
            let mut pg = self.d_global_pos.ptr;
            let mut g_args: [*mut c_void; 1] = [(&mut pg as *mut _) as *mut c_void];
            self.launch_pdl(stream, self.fns.inc_pos, (1, 1), 32, &mut g_args)?;
        }

        Ok(())
    }

    pub(crate) fn enqueue_drafter_context(&mut self, rows: usize) -> Result<(), String> {
        self.enqueue_drafter_context_tail(
            rows,
            crate::blocks::spec::dflash2_compact_host::DF2_WINDOW,
        )
    }

    pub(crate) fn enqueue_drafter_context_tail(
        &mut self,
        rows: usize,
        df2_keep_tail: usize,
    ) -> Result<(), String> {
        if let Some(df2) = &mut self.dflash2 {
            let taps = self
                .prefill
                .d_taps
                .as_ref()
                .ok_or("missing drafter tap storage")?;
            df2.enqueue_add_ctx_tail(
                self.ctx.compute_stream,
                taps.ptr,
                self.prefill.capacity,
                rows,
                df2_keep_tail,
            )?;
        }
        if let Some(drafter) = &mut self.drafter {
            let taps = self
                .prefill
                .d_taps
                .as_ref()
                .ok_or("missing DSpark tap storage")?;
            drafter.enqueue_add_ctx(
                self.ctx.compute_stream,
                taps.ptr,
                self.prefill.capacity,
                rows,
            )?;
        }
        Ok(())
    }

    pub fn forward_greedy_token(&mut self, token: u32) -> Result<u32, String> {
        let _nvtx = crate::nvtx_range!("Inkling2::Decode::Step");
        if !crate::generated_low_ir::ink2_ctx_fits_1208_ir(
            self.host_pos as u64,
            1,
            self.max_ctx as u64,
        ) {
            return Err(format!("sequence exceeded max_ctx ({})", self.max_ctx));
        }
        unsafe {
            let ring = self.h_token_ring.host_ptr.cast::<i32>();
            core::ptr::write_volatile(ring, token as i32);
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    self.d_token_in.ptr,
                    ring.cast(),
                    4,
                    self.ctx.compute_stream,
                ),
                "HtoD(token_in)",
            )?;
        }
        if self.bounded_kv.is_some() {
            self.compact_bounded_kv_global_if_full(self.ctx.compute_stream)?;
        }
        let use_short = self.bounded_kv.is_none()
            && self.has_short_decode_regime()
            && self.host_pos < SHORT_UNSPLIT_CTX;
        if use_short {
            if let Some(ref sgraph) = self.decode_graph_short {
                sgraph.replay()?;
            } else if let Some(ref graph) = self.decode_graph {
                graph.replay()?;
            } else {
                self.enqueue_step_impl(self.ctx.compute_stream, false, true)?;
            }
        } else if let Some(ref graph) = self.decode_graph {
            graph.replay()?;
        } else {
            self.enqueue_step_impl(self.ctx.compute_stream, false, false)?;
        }
        self.logits_dirty.set(
            self.cert_head
                .as_ref()
                .is_some_and(|ch| ch.should_dispatch(1)),
        );
        self.enqueue_drafter_context(1)?;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                    self.h_token_ring.dev_ptr + 4,
                    self.d_token_in.ptr,
                    4,
                    self.ctx.compute_stream,
                ),
                "DtoHAsync(token_out)",
            )?;
        }
        self.ctx.sync_compute()?;
        let out_tok =
            unsafe { core::ptr::read_volatile(self.h_token_ring.host_ptr.cast::<i32>().add(1)) };
        self.host_pos += 1;
        if let Some(ref bkv) = self.basin_kv {
            bkv.borrow_mut().global_eff_pos[self.cur_seq] += 1;
        }
        if let Some(ref bkv) = self.bounded_kv {
            bkv.borrow_mut().eff_pos += 1;
        }
        self.compact_bounded_kv_global_if_full(self.ctx.compute_stream)?;
        self.poll_hot_expert_pool_1711()?;
        Ok(out_tok as u32)
    }

    pub fn read_last_logits(&self) -> Result<Vec<f32>, String> {
        if self.logits_dirty.replace(false) {
            self.enqueue_q8_gemv_ptrs(
                self.ctx.compute_stream,
                self.unembed_q8.codes_ptr(),
                self.unembed_q8.scales64_ptr(),
                self.unembed_q8.cols(),
                0,
                VOCAB as i32,
                0,
                self.d_logits.ptr,
                30.0,
            )?;
        }
        self.ctx.sync_compute()?;
        let mut host = vec![0.0f32; VOCAB];
        self.d_logits.copy_to_host_f32(&mut host)?;
        Ok(host)
    }

    pub fn read_last_spec_logits(&self) -> Result<Vec<f32>, String> {
        self.ctx.sync_compute()?;
        let mut host = vec![0.0f32; VOCAB];
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoH_v2)(
                    host.as_mut_ptr().cast(),
                    self.d_spec_logits.ptr,
                    VOCAB * 4,
                ),
                "DtoH(spec_logits[0])",
            )?;
        }
        Ok(host)
    }

    pub fn cert_head_active(&self) -> bool {
        self.cert_head.is_some()
    }

    pub fn unembed_is_vram(&self) -> bool {
        self.unembed_q8.is_vram()
    }

    /// Used by `eval-kld` (which materializes full `200,058`-vocab FP32 logits on 100% of tokens):
    /// drops `CertHead` and promotes `unembed_q8` back to GDDR7 so full-logit evaluation runs at
    /// native GDDR7 bandwidth with zero redundant greedy proxy work.
    pub fn disable_cert_head_for_dense_logits(&mut self) -> Result<(), String> {
        self.cert_head = None;
        if !self.unembed_q8.is_vram() {
            if let Ok((free_vram, _)) = self.ctx.mem_info() {
                if crate::generated_low_ir::ink2_need_prefill_shrink_1208_ir(
                    free_vram as u64,
                    self.prefill.capacity as u64,
                    crate::generated_spec::INK2_CERT_HEAD_RESIZE_VRAM_SSOT as u64,
                ) {
                    let _ = self
                        .resize_prefill(crate::generated_spec::INK2_PREFILL_RESIZE_MIN_CAP_SSOT);
                }
            }
            if let Ok((free_vram, _)) = self.ctx.mem_info() {
                if crate::generated_low_ir::ink2_can_promote_unembed_1208_ir(free_vram as u64) {
                    let _ = self.unembed_q8.promote_to_vram(&self.ctx);
                }
            }
        }
        if self.enable_cuda_graph {
            self.recapture_cuda_graphs()?;
        }
        Ok(())
    }

    pub fn set_cert_head_policy(
        &mut self,
        policy: crate::certified_head::CertHeadPolicy,
    ) -> Result<(), String> {
        // Keep same-session `ABBA` honest (`#329`): if `unembed_q8` was demoted to `HostPinned`,
        // promote it back to GDDR7 when benchmarking `Off` so Baseline A never incurs an artificial
        // PCIe penalty. On tight `16GB + DFlash 2` configs where `unembed_q8` (467 MiB) and
        // `CertHead` (257 MiB) cannot both fit simultaneously, drop `cert_head` first before
        // promoting `unembed_q8`, and recreate `cert_head` after demoting back to `Tiered`.
        if policy == crate::certified_head::CertHeadPolicy::Off && !self.unembed_q8.is_vram() {
            let mut free_vram = self.ctx.mem_info().map(|(f, _)| f).unwrap_or(0);
            if crate::generated_low_ir::ink2_need_prefill_shrink_1208_ir(
                free_vram as u64,
                self.prefill.capacity as u64,
                crate::generated_spec::INK2_CERT_HEAD_VRAM_RESERVE_SSOT as u64,
            ) {
                let _ =
                    self.resize_prefill(crate::generated_spec::INK2_PREFILL_RESIZE_MIN_CAP_SSOT);
                free_vram = self.ctx.mem_info().map(|(f, _)| f).unwrap_or(0);
            }
            if !crate::generated_low_ir::ink2_can_promote_unembed_1208_ir(free_vram as u64)
                && self.cert_head.is_some()
            {
                self.cert_head = None;
                free_vram = self.ctx.mem_info().map(|(f, _)| f).unwrap_or(0);
            }
            if crate::generated_low_ir::ink2_can_promote_unembed_1208_ir(free_vram as u64) {
                self.unembed_q8.promote_to_vram(&self.ctx)?;
            }
        } else if policy == crate::certified_head::CertHeadPolicy::Tiered {
            if self.unembed_q8.is_vram() {
                self.unembed_q8.demote_to_host_pinned(&self.ctx)?;
            }
            if self.cert_head.is_none() {
                self.init_cert_head(0)?;
            }
        }
        if let Some(ref mut ch) = self.cert_head {
            ch.set_policy(policy);
        }
        if self.enable_cuda_graph {
            self.recapture_cuda_graphs()?;
        }
        Ok(())
    }

    pub(crate) fn init_cert_head(&mut self, extra_vram_reserve_bytes: usize) -> Result<(), String> {
        let cert_max_m = (MAX_SPEC_TOKENS + 1).min(crate::certified_head::CERT_HEAD_MAX_M);
        self.cert_head = crate::certified_head::CertifiedHeadGpu::try_new(
            &self.ctx,
            self.fns._module,
            crate::certified_head::CertHeadMode::Ink2PlanarQ8,
            self.unembed_q8.codes_ptr(),
            self.unembed_q8.scales64_ptr(),
            0,
            Some(&self.final_norm_hint),
            VOCAB,
            D,
            cert_max_m,
            30.0,
            self.spilled_expert_layers,
            extra_vram_reserve_bytes.saturating_add(32 << 20),
        )?;
        // Fallback (`#329`): if free VRAM was too tight to hold BOTH `unembed_q8` (`467 MiB`) and
        // `CertHead` (`257 MiB`) simultaneously (e.g. `32GB` GPU at `128K` context), demoting
        // `unembed_q8` to `DEVICEMAP` first frees `+467 MiB` so `CertHead` fits with `-210 MiB` net!
        let pol = crate::certified_head::CertHeadPolicy::from_env();
        if self.cert_head.is_none()
            && pol != crate::certified_head::CertHeadPolicy::Off
            && self.spilled_expert_layers == 0
            && self.n_seqs == 1
            && self.drafter.is_none()
            && self.unembed_q8.is_vram()
        {
            self.unembed_q8.demote_to_host_pinned(&self.ctx)?;
            self.cert_head = crate::certified_head::CertifiedHeadGpu::try_new(
                &self.ctx,
                self.fns._module,
                crate::certified_head::CertHeadMode::Ink2PlanarQ8,
                self.unembed_q8.codes_ptr(),
                self.unembed_q8.scales64_ptr(),
                0,
                Some(&self.final_norm_hint),
                VOCAB,
                D,
                cert_max_m,
                30.0,
                0,
                extra_vram_reserve_bytes.saturating_add(32 << 20),
            )?;
            if self.cert_head.is_none() {
                self.unembed_q8.promote_to_vram(&self.ctx)?;
            }
        }
        Ok(())
    }

    pub fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<(u32, f64), String> {
        let (tok_opt, ms) =
            self.prefill_tokens_with_outer_remaining_1524(tokens, 0, false, false)?;
        Ok((tok_opt.expect("outer_remaining=0 always emits token"), ms))
    }

    /// Issue `#1524`: Read-only host position query for sequence `seq` (`0` GPU sync, `+0 B` VRAM).
    pub fn seq_host_pos_1524(&self, seq: usize) -> usize {
        if seq == self.cur_seq {
            self.host_pos
        } else {
            self.seq_pos.get(seq).copied().unwrap_or(0)
        }
    }

    /// Issue `#1524`: Read-only DFlash-2 `(ctx_end, lo)` state for sequence `seq`.
    pub fn seq_df2_ring_state_1524(&self, seq: usize) -> Option<(usize, usize)> {
        self.dflash2.as_ref().and_then(|d| d.seq_ring_state(seq))
    }

    /// Issue `#1524`: Returns `true` iff DFlash-2 drafter is attached (DSpark excluded from B2).
    pub fn has_dflash2_1524(&self) -> bool {
        self.dflash2.is_some()
    }

    /// Issue `#1523`: Clears pending drafter selection state when candidate truncation before
    /// `TOK_CONTENT_TEXT` leaves zero drafted tokens, excluding that round from acceptance learning.
    pub fn clear_draft_sel_pending_1523(&mut self, seq: usize) {
        if let Some(sel) = self.draft_sel.get_mut(seq) {
            sel.pending = None;
        }
    }

    /// Issue `#1524`: Multi-slot chunked prefill entrypoint accepting `outer_remaining`
    /// (`prompt.len() - end`):
    /// - Arm `B1` (`b1_enabled`): When `outer_remaining > 0`, runs `BatchHeadMode::None`
    ///   (skips final RMSNorm + LM-head + 4 B DtoH + forbid-thinking resample), syncs stream
    ///   for chunk-boundary error detection, clears `logits_dirty`, and returns `Ok((None, ms))`.
    /// - Arm `B2` (`b2_enabled`): When `outer_remaining >= DF2_WINDOW (2048)`, passes
    ///   `df2_keep_tail = 0` so out-of-window DFlash-2 tap/FC/KV projections are skipped while
    ///   advancing `(ctx_end, lo)` identically.
    ///
    /// Serial prefill, single-token calls, `BasinKV`, and `BoundedKV` fall back to the
    /// baseline `outer_remaining = 0` path (`#1524` scope).
    pub fn prefill_tokens_with_outer_remaining_1524(
        &mut self,
        tokens: &[u32],
        outer_remaining: usize,
        b1_enabled: bool,
        b2_enabled: bool,
    ) -> Result<(Option<u32>, f64), String> {
        self.prefill_tokens_with_outer_remaining_1541(
            tokens,
            outer_remaining,
            b1_enabled,
            b2_enabled,
            false,
        )
    }

    /// Issue `#1541`: Extends `#1524` chunked prefill with 8-row block-aligned fractional DFlash-2
    /// prefill skipping (`frac_skip_enabled`) when `0 < outer_remaining < DF2_WINDOW (2048)` on
    /// standalone DFlash-2 (no DSpark/BasinKV/BoundedKV/MemT).
    pub fn prefill_tokens_with_outer_remaining_1541(
        &mut self,
        tokens: &[u32],
        outer_remaining: usize,
        b1_enabled: bool,
        b2_enabled: bool,
        frac_skip_enabled: bool,
    ) -> Result<(Option<u32>, f64), String> {
        let _nvtx = crate::nvtx_range!("Inkling2::Prefill");
        assert!(!tokens.is_empty());
        if !crate::generated_low_ir::ink2_ctx_fits_1208_ir(
            self.host_pos as u64,
            tokens.len() as u64,
            self.max_ctx as u64,
        ) {
            return Err(format!("prefill exceeded max_ctx ({})", self.max_ctx));
        }
        let t0 = Instant::now();

        if std::env::var("LEANSONIC_SERIAL_PREFILL")
            .map(|v| v == "1")
            .unwrap_or(false)
        {
            let n_prefix = tokens.len() - 1;
            if crate::generated_low_ir::ink2_df2_has_rows_1208_ir(n_prefix as u64) {
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                            self.d_prefill_tokens.ptr + (self.host_pos * 4) as u64,
                            tokens.as_ptr().cast(),
                            n_prefix * 4,
                            self.ctx.compute_stream,
                        ),
                        "HtoD(prefill_tokens)",
                    )?;
                }
                for _ in 0..n_prefix {
                    if let Some(ref p_graph) = self.prefill_graph {
                        p_graph.replay()?;
                    } else {
                        self.enqueue_step_impl(self.ctx.compute_stream, true, false)?;
                    }
                    self.enqueue_drafter_context(1)?;
                }
                self.host_pos += n_prefix;
            }
            let next_tok = self.forward_greedy_token(tokens[n_prefix])?;
            return Ok((Some(next_tok), t0.elapsed().as_secs_f64() * 1000.0));
        }

        // Fast Single-Token Shortcut when `tokens.len() == 1` (`#1524`: single-row untouched)
        if crate::generated_low_ir::ink2_is_single_row_1208_ir(tokens.len() as u64) {
            let next_tok = self.forward_greedy_token(tokens[0])?;
            return Ok((Some(next_tok), t0.elapsed().as_secs_f64() * 1000.0));
        }

        // `#1524` / `#1541`: BasinKV and BoundedKV remain on baseline `outer_remaining = 0`;
        // fractional 8-row DFlash-2 skip (`#1541`) is gated strictly to standalone DFlash-2.
        let use_b1 = b1_enabled && self.basin_kv.is_none() && self.bounded_kv.is_none();
        let use_b2 = b2_enabled
            && self.basin_kv.is_none()
            && self.bounded_kv.is_none()
            && self.dflash2.is_some();
        let use_frac = use_b2 && frac_skip_enabled && self.drafter.is_none() && self.memt.is_none();

        self.ensure_prefill_capacity(tokens.len())?;
        if let Some(memt) = self.memt.as_mut() {
            memt.ensure_scratch(self.prefill.capacity)?;
        }

        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    self.d_prefill_tokens.ptr + (self.host_pos * 4) as u64,
                    tokens.as_ptr().cast(),
                    tokens.len() * 4,
                    self.ctx.compute_stream,
                ),
                "HtoD(prefill_tokens_batch)",
            )?;
        }

        let mut offset = 0usize;
        let mut next_tok_opt: Option<u32> = None;
        let eff_cap = self.prefill.capacity.min(self.max_prefill_chunk);
        while crate::generated_low_ir::ink2_df2_ctx_loop_active_1208_ir(
            offset as u64,
            tokens.len() as u64,
        ) {
            let rem = tokens.len() - offset;
            let bkv_avail = self.bounded_kv.as_ref().map(|cell| {
                let b = cell.borrow();
                b.frame.capacity().saturating_sub(b.eff_pos).max(1)
            });
            let eff_limit = bkv_avail.map_or(eff_cap, |a| eff_cap.min(a));
            let chunk_len = if crate::generated_low_ir::ink2_chunk_avoid_tail1_1208_ir(
                rem as u64,
                eff_limit as u64,
            ) {
                rem - 1
            } else {
                rem.min(eff_limit)
            };
            let is_last = offset + chunk_len == tokens.len();
            let emit_head = crate::generated_low_ir::ink2_prefill_emit_head_1524_ir(
                is_last,
                outer_remaining as u64,
                use_b1,
            );

            if emit_head && crate::generated_low_ir::ink2_is_single_row_1208_ir(chunk_len as u64) {
                next_tok_opt = Some(self.forward_greedy_token(tokens[offset])?);
                break;
            }

            let tok_ptr = self.d_prefill_tokens.ptr + ((self.host_pos) * 4) as u64;
            let head_mode = if emit_head {
                BatchHeadMode::LastOnly
            } else {
                BatchHeadMode::None
            };
            if let Some(ref bkv) = self.basin_kv {
                let eff_pos = {
                    let mut b = bkv.borrow_mut();
                    let ep = self.host_pos.min(b.cfg.working_set);
                    b.global_eff_pos[self.cur_seq] = ep;
                    ep
                };
                self.set_global_pos_gpu(self.ctx.compute_stream, eff_pos)?;
            }
            self.enqueue_batch_step_impl(
                self.ctx.compute_stream,
                tok_ptr,
                chunk_len,
                head_mode,
                false,
            )?;
            self.compact_bounded_kv_global_if_full(self.ctx.compute_stream)?;
            let rem_after = tokens.len() - (offset + chunk_len);
            let df2_keep = crate::generated_low_ir::ink2_prefill_df2_keep_tail_1541_ir(
                chunk_len as u64,
                rem_after as u64,
                outer_remaining as u64,
                use_b2,
                use_frac,
            ) as usize;
            self.enqueue_drafter_context_tail(chunk_len, df2_keep)?;
            self.host_pos += chunk_len;
            offset += chunk_len;

            if is_last {
                self.ctx.sync_compute()?;
                if emit_head {
                    let mut out_tok = 0i32;
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuMemcpyDtoH_v2)(
                                (&mut out_tok as *mut i32).cast(),
                                self.d_token_out.ptr,
                                4,
                            ),
                            "DtoH(batch_token_out)",
                        )?;
                    }
                    let mut next_tok = out_tok as u32;
                    if self
                        .seq_forbid_thinking
                        .get(self.cur_seq)
                        .copied()
                        .unwrap_or(false)
                        && next_tok == crate::tiktoken::TOK_CONTENT_THINKING
                    {
                        next_tok = self.resample_forbid_thinking_row(None)?;
                    }
                    if self.basin_kv.is_some() {
                        self.basin_kv_compact_for_decode()?;
                    }
                    next_tok_opt = Some(next_tok);
                } else {
                    // Intermediate outer chunk (`#1524` B1): never expose stale logits.
                    self.logits_dirty.set(false);
                }
            }
        }

        Ok((next_tok_opt, t0.elapsed().as_secs_f64() * 1000.0))
    }
}
