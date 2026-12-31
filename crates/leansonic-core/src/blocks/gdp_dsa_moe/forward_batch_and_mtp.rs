//! `NemoChonkGpuEngine` batched verify, GPU-chained MTP rounds, and streaming decode.

use super::*;

impl NemoChonkGpuEngine {
    /// Batched prefill chunk (`4 <= chunk.len() <= NC_PREFILL_CHUNK`, `self.pos + chunk.len() <= NC_DSA_TOPK`)
    /// using `libcublasLt` BF16 Tensor Core GEMMs + Register-Resident Chunked GDP + Batched DSA MQA + Batched MoE.
    /// Unified batched forward pass for BOTH prompt prefill (`verify_mode == None`) AND
    /// speculative MTP verification (`verify_mode == Some(mode)`, `1 <= B <= 4`), supporting
    /// BOTH `72 GB` Resident AND `32 GB` Offloaded (`ExactRouterLookahead` / `SerialPostMixer`).
    pub(crate) fn forward_batch_internal(
        &mut self,
        chunk: &[u32],
        verify_mode: Option<NcRollbackMode>,
        compute_last_logits: bool,
    ) -> Result<Vec<u32>, String> {
        let b = chunk.len();
        debug_assert!((1..=NC_PREFILL_CHUNK).contains(&b));
        let pos0 = self.pos;
        if !nc_batch_ctx_valid_1387_ir(
            pos0 as u64,
            b as u64,
            self.max_ctx as u64,
            verify_mode.is_some(),
        ) {
            return Err("forward_batch_internal out of bounds".to_string());
        }
        if verify_mode.is_some() {
            let max_verify_b = self.pattern_verify_max_b();
            if nc_cursor_has_more_1387_ir(max_verify_b as u64, b as u64) {
                return Err(format!(
                    "verify batch {b} exceeds max verify window {max_verify_b}"
                ));
            }
            self.ensure_verify_ckpt_cap(b)?;
        }
        let stream = self.ctx.compute_stream;
        let schedule = self
            .offload_rt
            .as_ref()
            .map(|r| r.schedule)
            .unwrap_or(NcOffloadSchedule::ExactRouterLookahead);
        let lookahead = schedule == NcOffloadSchedule::ExactRouterLookahead;

        let tok_bytes = unsafe { core::slice::from_raw_parts(chunk.as_ptr().cast::<u8>(), b * 4) };
        // Resident speculative verify 2-parity CUDA Graph fast path (`2 <= B <= 4`, `pos0 + B <= 2048`):
        // replaces ~450 CPU kernel launches per verify step with ONE `cuGraphLaunch` (`0-ULP` exact!).
        if let Some(vmode) = verify_mode {
            let mode_idx = match vmode {
                NcRollbackMode::NaiveSnapshot => Some(0usize),
                NcRollbackMode::DualSlotReplay => Some(1usize),
                NcRollbackMode::ReadOnlyReplay => None,
            };
            if self.use_verify_graph
                && !self.is_offloaded()
                && nc_batch_use_verify_dedup_1387_ir(b as u64)
                && b <= NC_MTP_VERIFY_MAX_B_SSOT
                && !nc_dsa_use_topk_1387_ir((pos0 + b) as u64)
            {
                if let Some(mi) = mode_idx {
                    let bi_g = b - 2;
                    let par = self.ssm_parity & 1;
                    // Copy `tok_ids[0..b]` + `pos0` asynchronously on `compute_stream` (0 host sync!).
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                self.prefill_tok_ids_dev.ptr,
                                tok_bytes.as_ptr().cast(),
                                tok_bytes.len(),
                                stream,
                            ),
                            "HtoDAsync(verify tok_ids)",
                        )?;
                        let pos0_i32 = pos0 as i32;
                        check_cu(
                            (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                self.d_pos_dev.ptr,
                                (&pos0_i32 as *const i32).cast(),
                                4,
                                stream,
                            ),
                            "HtoDAsync(verify d_pos_dev)",
                        )?;
                    }
                    if self.verify_graphs[bi_g][mi][par].is_none() {
                        let ctx_clone = Arc::clone(&self.ctx);
                        let graph = CapturedGraphExec::capture(&ctx_clone, |s| {
                            self.record_batch_body(s, b, 0, true, Some(vmode), false)
                        })?;
                        self.verify_graphs[bi_g][mi][par] = Some(graph);
                    }
                    self.verify_graphs[bi_g][mi][par]
                        .as_ref()
                        .unwrap()
                        .replay()?;
                    let ckpt = self.verify_ckpt.as_mut().unwrap();
                    ckpt.last_pos0 = pos0;
                    ckpt.last_b = b;
                    ckpt.last_mode = vmode;
                    self.bump_gpu_state_gen();
                    self.pos = pos0 + b;
                    self.ctx.sync_compute()?;
                    let mut raw = vec![0u8; b * 4];
                    self.verify_ckpt
                        .as_ref()
                        .unwrap()
                        .out_toks_b
                        .copy_to_host_bytes(&mut raw)?;
                    let mut toks = Vec::with_capacity(b);
                    for ch in raw.chunks_exact(4) {
                        toks.push(u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
                    }
                    return Ok(toks);
                }
            }
        }

        self.prefill_tok_ids_dev.copy_from_host_at(0, tok_bytes)?;
        unsafe {
            check_cu(
                (self.ctx.api.cuStreamSynchronize)(core::ptr::null_mut()),
                "sync legacy after batch tok_ids H2D",
            )?;
        }

        self.record_batch_body(stream, b, pos0, false, verify_mode, lookahead)?;

        if let Some(vmode) = verify_mode {
            let ckpt = self.verify_ckpt.as_mut().unwrap();
            ckpt.last_pos0 = pos0;
            ckpt.last_b = b;
            ckpt.last_mode = vmode;
            self.bump_gpu_state_gen();
            self.pos = pos0 + b;
            self.ctx.sync_compute()?;
            self.logits_valid = false;
            let mut raw = vec![0u8; b * 4];
            self.verify_ckpt
                .as_ref()
                .unwrap()
                .out_toks_b
                .copy_to_host_bytes(&mut raw)?;
            let mut toks = Vec::with_capacity(b);
            for ch in raw.chunks_exact(4) {
                toks.push(u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
            }
            return Ok(toks);
        }

        self.bump_gpu_state_gen();
        self.pos += b;
        if !compute_last_logits {
            self.logits_valid = false;
            return Ok(Vec::new());
        }

        // 3. LM Head on ONLY the last token row `b - 1` of `x_buf`!
        unsafe {
            let last_x_ptr = self.x_buf.ptr + ((b - 1) * NC_DIM * 2) as u64;
            self.launch_linear_gemv(
                self.output_weight.as_ptr(),
                last_x_ptr,
                self.logits_f32.ptr,
                NC_VOCAB as i32,
                NC_DIM as i32,
                1,
                0,
                stream,
            )?;

            let n_blocks_arg = (NC_VOCAB as u32).div_ceil(1024);
            {
                let mut p_l = self.logits_f32.ptr;
                let mut p_bv = self.argmax_vals.ptr;
                let mut p_bi = self.argmax_ids.ptr;
                let mut pv = NC_VOCAB as i32;
                let mut args: [*mut c_void; 4] = [
                    (&mut p_l as *mut CUdeviceptr).cast(),
                    (&mut p_bv as *mut CUdeviceptr).cast(),
                    (&mut p_bi as *mut CUdeviceptr).cast(),
                    (&mut pv as *mut i32).cast(),
                ];
                self.launch(
                    self.fns.argmax_stage1,
                    (n_blocks_arg, 1, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )?;
            }
            {
                let mut p_bv = self.argmax_vals.ptr;
                let mut p_bi = self.argmax_ids.ptr;
                let mut p_out = self.out_tok_dev.ptr;
                let mut p_dp = 0u64;
                let mut pn = n_blocks_arg as i32;
                let mut args: [*mut c_void; 5] = [
                    (&mut p_bv as *mut CUdeviceptr).cast(),
                    (&mut p_bi as *mut CUdeviceptr).cast(),
                    (&mut p_out as *mut CUdeviceptr).cast(),
                    (&mut p_dp as *mut CUdeviceptr).cast(),
                    (&mut pn as *mut i32).cast(),
                ];
                self.launch(
                    self.fns.argmax_stage2,
                    (1, 1, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )?;
            }
        }
        self.ctx.sync_compute()?;
        self.logits_valid = true;
        let mut out_bytes = [0u8; 4];
        self.out_tok_dev.copy_to_host_bytes(&mut out_bytes)?;
        Ok(vec![u32::from_le_bytes(out_bytes)])
    }

    pub(crate) fn record_batch_body(
        &mut self,
        stream: CUstream,
        b: usize,
        pos0: usize,
        use_dev_pos: bool,
        verify_mode: Option<NcRollbackMode>,
        lookahead: bool,
    ) -> Result<(), String> {
        let d_pos_ptr: CUdeviceptr = if use_dev_pos { self.d_pos_dev.ptr } else { 0 };
        unsafe {
            // 1. Batched Embedding -> Wide Residual streams [B, 3, 3072]
            {
                let mut p_emb = self.tok_embd.dev_ptr();
                let mut p_ids = self.prefill_tok_ids_dev.ptr;
                let mut p_str = self.streams_buf.ptr;
                let mut pb = b as i32;
                let mut args: [*mut c_void; 4] = [
                    (&mut p_emb as *mut CUdeviceptr).cast(),
                    (&mut p_ids as *mut CUdeviceptr).cast(),
                    (&mut p_str as *mut CUdeviceptr).cast(),
                    (&mut pb as *mut i32).cast(),
                ];
                self.launch(
                    self.fns.embed_wide_init_batch,
                    ((NC_DIM as u32).div_ceil(256), b as u32, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )?;
            }

            // 1b. Block 0 initial read
            {
                let b0 = &self.blocks[0];
                let mut p_str = self.streams_buf.ptr;
                let mut rw0 = b0.attn_conn.read_w[0];
                let mut rw1 = b0.attn_conn.read_w[1];
                let mut rw2 = b0.attn_conn.read_w[2];
                let mut p_nw = b0.attn_norm_w.ptr;
                let mut p_o = self.x_buf.ptr;
                let mut eps = NC_EPS_RMS;
                let mut pb = b as i32;
                let mut args: [*mut c_void; 8] = [
                    (&mut p_str as *mut CUdeviceptr).cast(),
                    (&mut rw0 as *mut f32).cast(),
                    (&mut rw1 as *mut f32).cast(),
                    (&mut rw2 as *mut f32).cast(),
                    (&mut p_nw as *mut CUdeviceptr).cast(),
                    (&mut p_o as *mut CUdeviceptr).cast(),
                    (&mut eps as *mut f32).cast(),
                    (&mut pb as *mut i32).cast(),
                ];
                self.launch(
                    self.fns.wide_read_rmsnorm,
                    (b as u32, 1, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )?;
            }

            // 2. All 40 blocks in batched TC + register-resident GDP chunk / verify mode
            let n_blocks = self.blocks.len();
            let mut moe_ring_idx = 0usize;
            for bi in 0..n_blocks.min(NC_NUM_BLOCKS_SSOT) {
                // Arm B (`ExactRouterLookahead`): for offloaded MoE blocks, run exact router BEFORE mixer!
                let mut lookahead_fired = false;
                if lookahead {
                    if let FfnGpu::Moe(ref moe) = self.blocks[bi].ffn {
                        if nc_offload_lookahead_active_1387_ir(
                            lookahead,
                            moe.experts.is_offloaded(),
                        ) {
                            self.launch_bf16_linear_batch(
                                moe.w_gate_down.ptr,
                                self.shortcut_buf.ptr,
                                self.moe_gate_down.ptr,
                                (NC_MOE_EXPERTS + NC_MOE_LATENT) as i32,
                                NC_DIM as i32,
                                b as i32,
                                false,
                                stream,
                            )?;
                            {
                                let mut p_gd = self.moe_gate_down.ptr;
                                let mut p_rb = moe.router_biases.ptr;
                                let mut p_ids = self.moe_top_ids.ptr;
                                let mut p_ws = self.moe_top_weights.ptr;
                                let mut pb = b as i32;
                                let mut args: [*mut c_void; 5] = [
                                    (&mut p_gd as *mut CUdeviceptr).cast(),
                                    (&mut p_rb as *mut CUdeviceptr).cast(),
                                    (&mut p_ids as *mut CUdeviceptr).cast(),
                                    (&mut p_ws as *mut CUdeviceptr).cast(),
                                    (&mut pb as *mut i32).cast(),
                                ];
                                self.launch(
                                    self.fns.moe_router_topk10_batch,
                                    (b as u32, 1, 1),
                                    (NC_MOE_EXPERTS as u32, 1, 1),
                                    &mut args,
                                    stream,
                                )?;
                            }
                            if let Some(ref rt) = self.offload_rt {
                                rt.enqueue_router_dtoh_hybrid_async(
                                    self.moe_top_ids.ptr,
                                    self.moe_top_weights.ptr,
                                    self.moe_gate_down.ptr,
                                    b,
                                    stream,
                                )?;
                            }
                            lookahead_fired = true;
                        }
                    }
                }

                match &self.blocks[bi].mixer {
                    MixerGpu::Gdp(gdp) => {
                        self.launch_linear_batch(
                            gdp.w_in.as_ptr(),
                            self.x_buf.ptr,
                            self.gdp_in_buf.ptr,
                            NC_GDP_IN_ROWS as i32,
                            NC_DIM as i32,
                            b as i32,
                            false,
                            stream,
                        )?;
                        if let Some(vmode) = verify_mode {
                            let ckpt = self.verify_ckpt.as_ref().unwrap();
                            let gi = gdp.gdp_idx;
                            if vmode == NcRollbackMode::NaiveSnapshot {
                                // Arm A: pre-verify 30.2 MiB DtoD snapshot!
                                check_cu(
                                    (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                        ckpt.gdp_conv_alt[gi].ptr,
                                        self.gdp_conv_states[gi].ptr,
                                        self.gdp_conv_states[gi].byte_len,
                                        stream,
                                    ),
                                    "DtoD(naive snap gdp_conv)",
                                )?;
                                check_cu(
                                    (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                        ckpt.gdp_states_alt[gi].ptr,
                                        self.gdp_states[gi].ptr,
                                        self.gdp_states[gi].byte_len,
                                        stream,
                                    ),
                                    "DtoD(naive snap gdp_state)",
                                )?;
                            }
                            let (conv_alt_ptr, state_alt_ptr) = match vmode {
                                NcRollbackMode::NaiveSnapshot => {
                                    (self.gdp_conv_states[gi].ptr, self.gdp_states[gi].ptr)
                                }
                                NcRollbackMode::DualSlotReplay => {
                                    (ckpt.gdp_conv_alt[gi].ptr, ckpt.gdp_states_alt[gi].ptr)
                                }
                                NcRollbackMode::ReadOnlyReplay => (0u64, 0u64),
                            };
                            {
                                let mut p_raw = self.gdp_in_buf.ptr;
                                let mut p_cw = gdp.conv_w.ptr;
                                let mut p_cs = self.gdp_conv_states[gi].ptr;
                                let mut p_calt = conv_alt_ptr;
                                let mut p_crep = ckpt.gdp_conv_replay[gi].ptr;
                                let mut p_co = self.gdp_conv_out.ptr;
                                let mut pb = b as i32;
                                let mut args: [*mut c_void; 7] = [
                                    (&mut p_raw as *mut CUdeviceptr).cast(),
                                    (&mut p_cw as *mut CUdeviceptr).cast(),
                                    (&mut p_cs as *mut CUdeviceptr).cast(),
                                    (&mut p_calt as *mut CUdeviceptr).cast(),
                                    (&mut p_crep as *mut CUdeviceptr).cast(),
                                    (&mut p_co as *mut CUdeviceptr).cast(),
                                    (&mut pb as *mut i32).cast(),
                                ];
                                self.launch(
                                    self.fns.gdp_conv_silu_verify_b,
                                    ((NC_GDP_CONV_CH as u32).div_ceil(256), 1, 1),
                                    (256, 1, 1),
                                    &mut args,
                                    stream,
                                )?;
                            }
                            {
                                let mut p_co = self.gdp_conv_out.ptr;
                                let mut p_ri = self.gdp_in_buf.ptr;
                                let mut p_nea = gdp.neg_exp_a.ptr;
                                let mut p_dtb = gdp.dt_bias.ptr;
                                let mut p_onw = gdp.o_norm_w.ptr;
                                let mut p_st = self.gdp_states[gi].ptr;
                                let mut p_salt = state_alt_ptr;
                                let mut p_rb = ckpt.gdp_replay_bufs[gi].ptr;
                                let mut p_out = self.gdp_out_bf16.ptr;
                                let mut eps = NC_EPS_RMS;
                                let mut pb = b as i32;
                                let mut args: [*mut c_void; 11] = [
                                    (&mut p_co as *mut CUdeviceptr).cast(),
                                    (&mut p_ri as *mut CUdeviceptr).cast(),
                                    (&mut p_nea as *mut CUdeviceptr).cast(),
                                    (&mut p_dtb as *mut CUdeviceptr).cast(),
                                    (&mut p_onw as *mut CUdeviceptr).cast(),
                                    (&mut p_st as *mut CUdeviceptr).cast(),
                                    (&mut p_salt as *mut CUdeviceptr).cast(),
                                    (&mut p_rb as *mut CUdeviceptr).cast(),
                                    (&mut p_out as *mut CUdeviceptr).cast(),
                                    (&mut eps as *mut f32).cast(),
                                    (&mut pb as *mut i32).cast(),
                                ];
                                self.launch(
                                    self.fns.gdp_householder3_verify_b,
                                    (NC_GDP_HEADS as u32, 1, 1),
                                    (512, 1, 1),
                                    &mut args,
                                    stream,
                                )?;
                            }
                        } else {
                            {
                                let mut p_raw = self.gdp_in_buf.ptr;
                                let mut p_cw = gdp.conv_w.ptr;
                                let mut p_cs = self.gdp_conv_states[gdp.gdp_idx].ptr;
                                let mut p_co = self.gdp_conv_out.ptr;
                                let mut pb = b as i32;
                                let mut args: [*mut c_void; 5] = [
                                    (&mut p_raw as *mut CUdeviceptr).cast(),
                                    (&mut p_cw as *mut CUdeviceptr).cast(),
                                    (&mut p_cs as *mut CUdeviceptr).cast(),
                                    (&mut p_co as *mut CUdeviceptr).cast(),
                                    (&mut pb as *mut i32).cast(),
                                ];
                                self.launch(
                                    self.fns.gdp_conv_silu_chunk,
                                    ((NC_GDP_CONV_CH as u32).div_ceil(256), 1, 1),
                                    (256, 1, 1),
                                    &mut args,
                                    stream,
                                )?;
                            }
                            {
                                let mut p_co = self.gdp_conv_out.ptr;
                                let mut p_ri = self.gdp_in_buf.ptr;
                                let mut p_nea = gdp.neg_exp_a.ptr;
                                let mut p_dtb = gdp.dt_bias.ptr;
                                let mut p_onw = gdp.o_norm_w.ptr;
                                let mut p_st = self.gdp_states[gdp.gdp_idx].ptr;
                                let mut p_out = self.gdp_out_bf16.ptr;
                                let mut eps = NC_EPS_RMS;
                                let mut pb = b as i32;
                                let mut args: [*mut c_void; 9] = [
                                    (&mut p_co as *mut CUdeviceptr).cast(),
                                    (&mut p_ri as *mut CUdeviceptr).cast(),
                                    (&mut p_nea as *mut CUdeviceptr).cast(),
                                    (&mut p_dtb as *mut CUdeviceptr).cast(),
                                    (&mut p_onw as *mut CUdeviceptr).cast(),
                                    (&mut p_st as *mut CUdeviceptr).cast(),
                                    (&mut p_out as *mut CUdeviceptr).cast(),
                                    (&mut eps as *mut f32).cast(),
                                    (&mut pb as *mut i32).cast(),
                                ];
                                self.launch(
                                    self.fns.gdp_householder3_chunk,
                                    (NC_GDP_HEADS as u32, 1, 1),
                                    (512, 1, 1),
                                    &mut args,
                                    stream,
                                )?;
                            }
                        }
                        self.launch_linear_batch(
                            gdp.wo.as_ptr(),
                            self.gdp_out_bf16.ptr,
                            self.update_buf.ptr,
                            NC_DIM as i32,
                            NC_GDP_V_TOTAL as i32,
                            b as i32,
                            false,
                            stream,
                        )?;
                    }
                    MixerGpu::Dsa(dsa) => {
                        self.launch_linear_batch(
                            dsa.w_qkv.as_ptr(),
                            self.x_buf.ptr,
                            self.dsa_qkv_buf.ptr,
                            (NC_DSA_HEADS * NC_DSA_HEAD_DIM + 512) as i32,
                            NC_DIM as i32,
                            b as i32,
                            false,
                            stream,
                        )?;
                        self.launch_bf16_linear_batch(
                            dsa.idx_wk.ptr,
                            self.x_buf.ptr,
                            self.idx_k_raw.ptr,
                            NC_DSA_IDX_DIM as i32,
                            NC_DIM as i32,
                            b as i32,
                            false,
                            stream,
                        )?;
                        self.launch_dsa_kv_store_raw(
                            &self.dsa_kv[dsa.dsa_idx],
                            dsa,
                            self.dsa_qkv_buf.ptr,
                            self.idx_k_raw.ptr,
                            d_pos_ptr,
                            pos0,
                            b,
                            stream,
                        )?;
                        if verify_mode.is_some() {
                            // Use exact `dsa_mqa_decode_split` (`n_splits = NC_DSA_SPLIT_KV`) for
                            // 0-ULP bitwise parity with `B=1` decode, AND support `> 2048` ctx via
                            // 0-host-sync GPU Radix Top-2048!
                            // Issue #1292: share INT8 Lightning Indexer Pass 1 across B<=4 verify rows
                            // using idle `macro_prefill` scratch (0 B extra VRAM, -75% key reads at B=4).
                            let kv = &self.dsa_kv[dsa.dsa_idx];
                            let n_splits = NC_DSA_SPLIT_KV as i32;
                            let macro_sc = self.macro_prefill.as_ref();
                            let use_shared_idx = nc_dsa_verify_idx_share_eligible_1292_ir(
                                self.verify_idx_share,
                                true,
                                kv.is_int8(),
                                use_dev_pos,
                                macro_sc.is_some(),
                                pos0 as u64,
                                b as u64,
                                self.max_ctx as u64,
                                macro_sc.map_or(0, |sc| sc.max_ctx_alloc as u64),
                                NC_MACRO_IDX_SUB_B as u64,
                            );
                            if use_shared_idx {
                                self.launch_dsa_indexer_verify_batch_pass1_raw(
                                    kv,
                                    dsa,
                                    macro_sc.unwrap(),
                                    self.x_buf.ptr,
                                    pos0,
                                    b,
                                    stream,
                                )?;
                            }
                            let align_mask = (NC_VERIFY_MQA_BATCH_ALIGN_BYTES_1339_SSOT - 1) as u64;
                            let use_mqa_batch = nc_dsa_verify_mqa_batch_eligible_1339_ir(
                                self.verify_mqa_batch,
                                use_shared_idx,
                                nc_dsa_mqa_use_prefetch_u4_1331_ir(
                                    self.mqa_prefetch_u4,
                                    n_splits.max(0) as u64,
                                ),
                                n_splits.max(0) as u64,
                                b as u64,
                                macro_sc.map_or(0, |sc| sc.wave_mid_bf16.byte_len as u64),
                                macro_sc.is_some_and(|sc| (sc.wave_mid_bf16.ptr & align_mask) == 0),
                                macro_sc.map_or(0, |sc| sc.idx_topk_sub.byte_len as u64),
                                macro_sc.is_some_and(|sc| (sc.idx_topk_sub.ptr & align_mask) == 0),
                            );
                            if use_mqa_batch {
                                let sc = macro_sc.unwrap();
                                if nc_dsa_verify_pass2_batch_eligible_1364_ir(
                                    self.verify_pass2_batch,
                                    use_mqa_batch,
                                    pos0 as u64,
                                    b as u64,
                                    sc.max_ctx_alloc as u64,
                                ) {
                                    self.launch_dsa_indexer_pass2_batch_raw(sc, pos0, b, stream)?;
                                } else {
                                    for t in 0..b {
                                        let dst_topk = sc.idx_topk_sub.ptr
                                            + nc_dsa_verify_mqa_batch_topk_row_offset_1339_ir(
                                                t as u64,
                                            );
                                        let _ = self.launch_dsa_indexer_pass2_row_to_raw(
                                            sc,
                                            pos0 + t,
                                            t,
                                            dst_topk,
                                            stream,
                                        )?;
                                    }
                                }
                                let split_o_ptr = sc.wave_mid_bf16.ptr;
                                let split_ml_ptr = sc.wave_mid_bf16.ptr
                                    + nc_dsa_verify_mqa_batch_split_ml_offset_1339_ir(b as u64);
                                self.launch_dsa_mqa_decode_batch_raw(
                                    kv,
                                    self.dsa_qkv_buf.ptr,
                                    sc.idx_topk_sub.ptr,
                                    self.dsa_out_bf16.ptr,
                                    split_o_ptr,
                                    split_ml_ptr,
                                    NC_DSA_TOPK as i32,
                                    n_splits,
                                    b,
                                    stream,
                                )?;
                            } else {
                                for t in 0..b.min(NC_PREFILL_CHUNK_SSOT) {
                                    let seq_t = pos0 + t + 1;
                                    let (tk_ptr, n_att) = if use_shared_idx {
                                        self.launch_dsa_indexer_pass2_row_raw(
                                            macro_sc.unwrap(),
                                            pos0 + t,
                                            t,
                                            stream,
                                        )?
                                    } else if !use_dev_pos && nc_dsa_use_topk_1387_ir(seq_t as u64)
                                    {
                                        self.launch_dsa_indexer_single_raw(
                                            kv,
                                            dsa,
                                            self.x_buf.ptr + (t * NC_DIM * 2) as u64,
                                            seq_t,
                                            stream,
                                        )?
                                    } else {
                                        (0u64, if use_dev_pos { t as i32 } else { seq_t as i32 })
                                    };
                                    self.launch_dsa_mqa_decode_raw(
                                        kv,
                                        self.dsa_qkv_buf.ptr
                                            + (t * (NC_DSA_HEADS * NC_DSA_HEAD_DIM + 512) * 4)
                                                as u64,
                                        tk_ptr,
                                        self.dsa_out_bf16.ptr
                                            + (t * NC_DSA_HEADS * NC_DSA_HEAD_DIM * 2) as u64,
                                        if !nc_tekken_text_nonempty_1387_ir(tk_ptr) {
                                            d_pos_ptr
                                        } else {
                                            0
                                        },
                                        n_att,
                                        n_splits,
                                        stream,
                                    )?;
                                }
                            }
                        } else if self.dsa_kv[dsa.dsa_idx].is_int8() {
                            let kv = &self.dsa_kv[dsa.dsa_idx];
                            let mut p_qkv = self.dsa_qkv_buf.ptr;
                            let mut p_kc = kv.k_cache.ptr;
                            let mut p_ks = kv.k_scale.as_ref().unwrap().ptr;
                            let mut p_vc = kv.v_cache.ptr;
                            let mut p_vs = kv.v_scale.as_ref().unwrap().ptr;
                            let mut p_tk: CUdeviceptr = 0;
                            let mut p_o = self.dsa_out_bf16.ptr;
                            let mut p_pos0 = pos0 as i32;
                            let mut pb = b as i32;
                            let mut args: [*mut c_void; 9] = [
                                (&mut p_qkv as *mut CUdeviceptr).cast(),
                                (&mut p_kc as *mut CUdeviceptr).cast(),
                                (&mut p_ks as *mut CUdeviceptr).cast(),
                                (&mut p_vc as *mut CUdeviceptr).cast(),
                                (&mut p_vs as *mut CUdeviceptr).cast(),
                                (&mut p_tk as *mut CUdeviceptr).cast(),
                                (&mut p_o as *mut CUdeviceptr).cast(),
                                (&mut p_pos0 as *mut i32).cast(),
                                (&mut pb as *mut i32).cast(),
                            ];
                            self.launch(
                                self.fns.dsa_mqa_prefill_fused16_int8,
                                (b as u32, 1, 1),
                                (128, 1, 1),
                                &mut args,
                                stream,
                            )?;
                        } else {
                            let kv = &self.dsa_kv[dsa.dsa_idx];
                            let mut p_qkv = self.dsa_qkv_buf.ptr;
                            let mut p_kc = kv.k_cache.ptr;
                            let mut p_vc = kv.v_cache.ptr;
                            let mut p_o = self.dsa_out_bf16.ptr;
                            let mut p_pos0 = pos0 as i32;
                            let mut pb = b as i32;
                            let mut args: [*mut c_void; 6] = [
                                (&mut p_qkv as *mut CUdeviceptr).cast(),
                                (&mut p_kc as *mut CUdeviceptr).cast(),
                                (&mut p_vc as *mut CUdeviceptr).cast(),
                                (&mut p_o as *mut CUdeviceptr).cast(),
                                (&mut p_pos0 as *mut i32).cast(),
                                (&mut pb as *mut i32).cast(),
                            ];
                            self.launch(
                                self.fns.dsa_mqa_prefill,
                                (NC_DSA_HEADS as u32, b as u32, 1),
                                (256, 1, 1),
                                &mut args,
                                stream,
                            )?;
                        }
                        self.launch_linear_batch(
                            dsa.wo.as_ptr(),
                            self.dsa_out_bf16.ptr,
                            self.update_buf.ptr,
                            NC_DIM as i32,
                            (NC_DSA_HEADS * NC_DSA_HEAD_DIM) as i32,
                            b as i32,
                            false,
                            stream,
                        )?;
                    }
                }

                let attn_conn = self.blocks[bi].attn_conn;
                let post_conn = match self.blocks[bi].ffn {
                    FfnGpu::None => attn_conn,
                    FfnGpu::Dense(ref dense) => {
                        let d_conn = dense.conn;
                        let nw = dense.norm_w.ptr;
                        let w1 = dense.w1.as_ptr();
                        let w2 = dense.w2.as_ptr();
                        self.launch_wide_write_and_read_batch(
                            attn_conn,
                            d_conn.read_w,
                            nw,
                            self.x_buf.ptr,
                            b as i32,
                            stream,
                        )?;
                        self.launch_linear_batch(
                            w1,
                            self.x_buf.ptr,
                            self.dense_mid_f32.ptr,
                            NC_HIDDEN_DIM as i32,
                            NC_DIM as i32,
                            b as i32,
                            false,
                            stream,
                        )?;
                        {
                            let mut p_src = self.dense_mid_f32.ptr;
                            let mut p_dst = self.dense_mid_bf16.ptr;
                            let mut pn = (b * NC_HIDDEN_DIM) as i32;
                            let mut args: [*mut c_void; 3] = [
                                (&mut p_src as *mut CUdeviceptr).cast(),
                                (&mut p_dst as *mut CUdeviceptr).cast(),
                                (&mut pn as *mut i32).cast(),
                            ];
                            self.launch(
                                self.fns.clamped_relu2_f32_to_bf16,
                                (((b * NC_HIDDEN_DIM) as u32).div_ceil(256), 1, 1),
                                (256, 1, 1),
                                &mut args,
                                stream,
                            )?;
                        }
                        self.launch_linear_batch(
                            w2,
                            self.dense_mid_bf16.ptr,
                            self.update_buf.ptr,
                            NC_DIM as i32,
                            NC_HIDDEN_DIM as i32,
                            b as i32,
                            false,
                            stream,
                        )?;
                        d_conn
                    }
                    FfnGpu::Moe(_) => {
                        let (
                            m_conn,
                            m_norm_w,
                            m_w_gd,
                            m_rb,
                            m_rnw,
                            m_rup,
                            m_sw1,
                            m_sw2,
                            m_ptrs,
                            m_is_off,
                        ) = if let FfnGpu::Moe(ref moe) = self.blocks[bi].ffn {
                            (
                                moe.conn,
                                moe.norm_w.ptr,
                                moe.w_gate_down.ptr,
                                moe.router_biases.ptr,
                                moe.routed_norm_w.ptr,
                                moe.routed_up_proj.as_ptr(),
                                moe.shared_w1.as_ptr(),
                                moe.shared_w2.as_ptr(),
                                moe.experts.dev_ptrs(),
                                moe.experts.is_offloaded(),
                            )
                        } else {
                            unreachable!()
                        };

                        self.launch_wide_write_and_read_batch(
                            attn_conn,
                            m_conn.read_w,
                            m_norm_w,
                            self.x_buf.ptr,
                            b as i32,
                            stream,
                        )?;

                        if !lookahead_fired {
                            self.launch_bf16_linear_batch(
                                m_w_gd,
                                self.shortcut_buf.ptr,
                                self.moe_gate_down.ptr,
                                (NC_MOE_EXPERTS + NC_MOE_LATENT) as i32,
                                NC_DIM as i32,
                                b as i32,
                                false,
                                stream,
                            )?;
                            {
                                let mut p_gd = self.moe_gate_down.ptr;
                                let mut p_rb = m_rb;
                                let mut p_ids = self.moe_top_ids.ptr;
                                let mut p_ws = self.moe_top_weights.ptr;
                                let mut pb = b as i32;
                                let mut args: [*mut c_void; 5] = [
                                    (&mut p_gd as *mut CUdeviceptr).cast(),
                                    (&mut p_rb as *mut CUdeviceptr).cast(),
                                    (&mut p_ids as *mut CUdeviceptr).cast(),
                                    (&mut p_ws as *mut CUdeviceptr).cast(),
                                    (&mut pb as *mut i32).cast(),
                                ];
                                self.launch(
                                    self.fns.moe_router_topk10_batch,
                                    (b as u32, 1, 1),
                                    (NC_MOE_EXPERTS as u32, 1, 1),
                                    &mut args,
                                    stream,
                                )?;
                            }
                        }

                        // Run Shared Expert first when lookahead is active so H2D DMA overlaps BOTH Mixer + Shared!
                        if lookahead_fired {
                            self.launch_linear_batch(
                                m_sw1,
                                self.x_buf.ptr,
                                self.dense_mid_f32.ptr,
                                NC_MOE_HIDDEN as i32,
                                NC_DIM as i32,
                                b as i32,
                                false,
                                stream,
                            )?;
                            {
                                let mut p_src = self.dense_mid_f32.ptr;
                                let mut p_dst = self.dense_mid_bf16.ptr;
                                let mut pn = (b * NC_MOE_HIDDEN) as i32;
                                let mut args: [*mut c_void; 3] = [
                                    (&mut p_src as *mut CUdeviceptr).cast(),
                                    (&mut p_dst as *mut CUdeviceptr).cast(),
                                    (&mut pn as *mut i32).cast(),
                                ];
                                self.launch(
                                    self.fns.clamped_relu2_f32_to_bf16,
                                    (((b * NC_MOE_HIDDEN) as u32).div_ceil(256), 1, 1),
                                    (256, 1, 1),
                                    &mut args,
                                    stream,
                                )?;
                            }
                            self.launch_linear_batch(
                                m_sw2,
                                self.dense_mid_bf16.ptr,
                                self.update_buf.ptr,
                                NC_DIM as i32,
                                NC_MOE_HIDDEN as i32,
                                b as i32,
                                false,
                                stream,
                            )?;
                        }

                        let ring_slot = moe_ring_idx;
                        moe_ring_idx += 1;
                        let mut plan = NcMoeResolvePlan {
                            had_blocking_dma: false,
                            gpu_uniq_cnt: b * NC_MOE_TOPK,
                            gpu_resident_cnt: 0,
                            gpu_promoted_cnt: b * NC_MOE_TOPK,
                            has_cpu_work: false,
                            cpu_accum_dev_ptr: 0,
                        };
                        let mut cpu_dedup_ready = false;
                        if m_is_off {
                            if let (Some(ref mut rt), FfnGpu::Moe(ref mut moe)) =
                                (&mut self.offload_rt, &mut self.blocks[bi].ffn)
                            {
                                if let NcExpertStorage::Offloaded(ref mut off) = moe.experts {
                                    if !lookahead_fired {
                                        rt.enqueue_router_dtoh_hybrid_async(
                                            self.moe_top_ids.ptr,
                                            self.moe_top_weights.ptr,
                                            self.moe_gate_down.ptr,
                                            b,
                                            stream,
                                        )?;
                                    }
                                    if b <= crate::generated_spec::NC_CPU_MOE_WIDE_MAX_B_1715_SSOT {
                                        plan =
                                            rt.resolve_hybrid_or_h2d(off, b, ring_slot, stream)?;
                                        cpu_dedup_ready = nc_batch_use_gemv_1387_ir(b as u64);
                                    } else {
                                        plan.had_blocking_dma =
                                            rt.resolve_and_enqueue_h2d(off, b, stream)?;
                                    }
                                    let defer_wait_for_split = cpu_dedup_ready
                                        && nc_small_batch_wshare_1387_ir(b as u64)
                                        && nc_dual_split_should_split_1319_ir(
                                            plan.had_blocking_dma,
                                            lookahead_fired,
                                            plan.gpu_resident_cnt as u64,
                                            plan.gpu_promoted_cnt as u64,
                                        );
                                    if nc_offload_wait_dma_before_moe_1387_ir(
                                        plan.had_blocking_dma,
                                        defer_wait_for_split,
                                    ) {
                                        if lookahead_fired {
                                            rt.wait_w1_on_compute(stream)?;
                                        } else {
                                            rt.wait_w2_on_compute(stream)?;
                                        }
                                    }
                                }
                            }
                        }

                        let ids_ptr = if m_is_off {
                            self.offload_rt
                                .as_ref()
                                .map(|r| r.d_slot_ids.ptr)
                                .unwrap_or(self.moe_top_ids.ptr)
                        } else {
                            self.moe_top_ids.ptr
                        };

                        if nc_small_batch_wshare_1387_ir(b as u64) {
                            // Deduplicated Multi-Token Verify MoE: loads each unique expert ONCE
                            // across all `B` speculative tokens (`~40-45%` less MoE GDDR7 traffic!).
                            // Offloaded layers reuse CPU-computed dedup table (`0.0 us` GPU dedup + exact `grid.y`!).
                            let (uid_ptr, umk_ptr, usl_ptr) = if cpu_dedup_ready {
                                let rt = self.offload_rt.as_ref().unwrap();
                                (
                                    rt.d_uniq_ids_ptr(),
                                    rt.d_uniq_mask_ptr(),
                                    rt.d_uniq_slots_ptr(),
                                )
                            } else {
                                {
                                    let mut p_ids = ids_ptr;
                                    let mut p_uid = self.moe_uniq_ids.ptr;
                                    let mut p_umk = self.moe_uniq_mask.ptr;
                                    let mut p_usl = self.moe_uniq_slots.ptr;
                                    let mut pb = b as i32;
                                    let mut args: [*mut c_void; 5] = [
                                        (&mut p_ids as *mut CUdeviceptr).cast(),
                                        (&mut p_uid as *mut CUdeviceptr).cast(),
                                        (&mut p_umk as *mut CUdeviceptr).cast(),
                                        (&mut p_usl as *mut CUdeviceptr).cast(),
                                        (&mut pb as *mut i32).cast(),
                                    ];
                                    self.launch(
                                        self.fns.moe_group_dedup_b,
                                        (1, 1, 1),
                                        (32, 1, 1),
                                        &mut args,
                                        stream,
                                    )?;
                                }
                                (
                                    self.moe_uniq_ids.ptr,
                                    self.moe_uniq_mask.ptr,
                                    self.moe_uniq_slots.ptr,
                                )
                            };
                            let split_resident_first = m_is_off
                                && cpu_dedup_ready
                                && nc_dual_split_should_split_1319_ir(
                                    plan.had_blocking_dma,
                                    lookahead_fired,
                                    plan.gpu_resident_cnt as u64,
                                    plan.gpu_promoted_cnt as u64,
                                );
                            if split_resident_first {
                                // `#1319`: Execute resident experts [0..H) W1->W2 while PCIe H2D transfers [H..H+D).
                                let h_cnt = plan.gpu_resident_cnt;
                                let d_cnt = plan.gpu_promoted_cnt;
                                let off_b =
                                    nc_dual_split_promoted_byte_offset_1319_ir(h_cnt as u64);
                                {
                                    let mut p_w1 = m_ptrs.0;
                                    let mut p_s1 = m_ptrs.1;
                                    let mut p_s2 = m_ptrs.2;
                                    let mut p_gd = self.moe_gate_down.ptr;
                                    let mut p_uid = uid_ptr;
                                    let mut p_umk = umk_ptr;
                                    let mut p_usl = usl_ptr;
                                    let mut p_mid = self.moe_mid_f16.ptr;
                                    let mut args: [*mut c_void; 8] = [
                                        (&mut p_w1 as *mut CUdeviceptr).cast(),
                                        (&mut p_s1 as *mut CUdeviceptr).cast(),
                                        (&mut p_s2 as *mut CUdeviceptr).cast(),
                                        (&mut p_gd as *mut CUdeviceptr).cast(),
                                        (&mut p_uid as *mut CUdeviceptr).cast(),
                                        (&mut p_umk as *mut CUdeviceptr).cast(),
                                        (&mut p_usl as *mut CUdeviceptr).cast(),
                                        (&mut p_mid as *mut CUdeviceptr).cast(),
                                    ];
                                    self.launch(
                                        self.fns.moe_nvfp4_w1_dedup_b,
                                        ((NC_MOE_HIDDEN as u32) / 8, h_cnt as u32, 1),
                                        (128, 1, 1),
                                        &mut args,
                                        stream,
                                    )?;
                                }
                                {
                                    let mut p_w2 = m_ptrs.3;
                                    let mut p_s1 = m_ptrs.4;
                                    let mut p_s2 = m_ptrs.5;
                                    let mut p_mid = self.moe_mid_f16.ptr;
                                    let mut p_uid = uid_ptr;
                                    let mut p_umk = umk_ptr;
                                    let mut p_usl = usl_ptr;
                                    let mut p_ws = self.moe_top_weights.ptr;
                                    let mut p_part = self.moe_w2_part_f32.ptr;
                                    let mut args: [*mut c_void; 9] = [
                                        (&mut p_w2 as *mut CUdeviceptr).cast(),
                                        (&mut p_s1 as *mut CUdeviceptr).cast(),
                                        (&mut p_s2 as *mut CUdeviceptr).cast(),
                                        (&mut p_mid as *mut CUdeviceptr).cast(),
                                        (&mut p_uid as *mut CUdeviceptr).cast(),
                                        (&mut p_umk as *mut CUdeviceptr).cast(),
                                        (&mut p_usl as *mut CUdeviceptr).cast(),
                                        (&mut p_ws as *mut CUdeviceptr).cast(),
                                        (&mut p_part as *mut CUdeviceptr).cast(),
                                    ];
                                    self.launch_smem(
                                        self.fns.moe_nvfp4_w2_dedup_b,
                                        ((NC_MOE_LATENT as u32) / 8, h_cnt as u32, 1),
                                        (256, 1, 1),
                                        (b as u32) * 8192,
                                        &mut args,
                                        stream,
                                    )?;
                                }
                                if let Some(ref rt) = self.offload_rt {
                                    rt.wait_w1_on_compute(stream)?;
                                }
                                {
                                    let mut p_w1 = m_ptrs.0;
                                    let mut p_s1 = m_ptrs.1;
                                    let mut p_s2 = m_ptrs.2;
                                    let mut p_gd = self.moe_gate_down.ptr;
                                    let mut p_uid = uid_ptr + off_b;
                                    let mut p_umk = umk_ptr + off_b;
                                    let mut p_usl = usl_ptr + off_b;
                                    let mut p_mid = self.moe_mid_f16.ptr;
                                    let mut args: [*mut c_void; 8] = [
                                        (&mut p_w1 as *mut CUdeviceptr).cast(),
                                        (&mut p_s1 as *mut CUdeviceptr).cast(),
                                        (&mut p_s2 as *mut CUdeviceptr).cast(),
                                        (&mut p_gd as *mut CUdeviceptr).cast(),
                                        (&mut p_uid as *mut CUdeviceptr).cast(),
                                        (&mut p_umk as *mut CUdeviceptr).cast(),
                                        (&mut p_usl as *mut CUdeviceptr).cast(),
                                        (&mut p_mid as *mut CUdeviceptr).cast(),
                                    ];
                                    self.launch(
                                        self.fns.moe_nvfp4_w1_dedup_b,
                                        ((NC_MOE_HIDDEN as u32) / 8, d_cnt as u32, 1),
                                        (128, 1, 1),
                                        &mut args,
                                        stream,
                                    )?;
                                }
                                if let Some(ref rt) = self.offload_rt {
                                    rt.wait_w2_on_compute(stream)?;
                                }
                                {
                                    let mut p_w2 = m_ptrs.3;
                                    let mut p_s1 = m_ptrs.4;
                                    let mut p_s2 = m_ptrs.5;
                                    let mut p_mid = self.moe_mid_f16.ptr;
                                    let mut p_uid = uid_ptr + off_b;
                                    let mut p_umk = umk_ptr + off_b;
                                    let mut p_usl = usl_ptr + off_b;
                                    let mut p_ws = self.moe_top_weights.ptr;
                                    let mut p_part = self.moe_w2_part_f32.ptr;
                                    let mut args: [*mut c_void; 9] = [
                                        (&mut p_w2 as *mut CUdeviceptr).cast(),
                                        (&mut p_s1 as *mut CUdeviceptr).cast(),
                                        (&mut p_s2 as *mut CUdeviceptr).cast(),
                                        (&mut p_mid as *mut CUdeviceptr).cast(),
                                        (&mut p_uid as *mut CUdeviceptr).cast(),
                                        (&mut p_umk as *mut CUdeviceptr).cast(),
                                        (&mut p_usl as *mut CUdeviceptr).cast(),
                                        (&mut p_ws as *mut CUdeviceptr).cast(),
                                        (&mut p_part as *mut CUdeviceptr).cast(),
                                    ];
                                    self.launch_smem(
                                        self.fns.moe_nvfp4_w2_dedup_b,
                                        ((NC_MOE_LATENT as u32) / 8, d_cnt as u32, 1),
                                        (256, 1, 1),
                                        (b as u32) * 8192,
                                        &mut args,
                                        stream,
                                    )?;
                                }
                            } else if nc_offload_has_gpu_work_1387_ir(plan.gpu_uniq_cnt as u64) {
                                {
                                    let mut p_w1 = m_ptrs.0;
                                    let mut p_s1 = m_ptrs.1;
                                    let mut p_s2 = m_ptrs.2;
                                    let mut p_gd = self.moe_gate_down.ptr;
                                    let mut p_uid = uid_ptr;
                                    let mut p_umk = umk_ptr;
                                    let mut p_usl = usl_ptr;
                                    let mut p_mid = self.moe_mid_f16.ptr;
                                    let mut args: [*mut c_void; 8] = [
                                        (&mut p_w1 as *mut CUdeviceptr).cast(),
                                        (&mut p_s1 as *mut CUdeviceptr).cast(),
                                        (&mut p_s2 as *mut CUdeviceptr).cast(),
                                        (&mut p_gd as *mut CUdeviceptr).cast(),
                                        (&mut p_uid as *mut CUdeviceptr).cast(),
                                        (&mut p_umk as *mut CUdeviceptr).cast(),
                                        (&mut p_usl as *mut CUdeviceptr).cast(),
                                        (&mut p_mid as *mut CUdeviceptr).cast(),
                                    ];
                                    self.launch(
                                        self.fns.moe_nvfp4_w1_dedup_b,
                                        ((NC_MOE_HIDDEN as u32) / 8, plan.gpu_uniq_cnt as u32, 1),
                                        (128, 1, 1),
                                        &mut args,
                                        stream,
                                    )?;
                                }
                                if nc_offload_dma_wait_lookahead_1387_ir(
                                    m_is_off,
                                    lookahead_fired,
                                    plan.had_blocking_dma,
                                ) {
                                    if let Some(ref rt) = self.offload_rt {
                                        rt.wait_w2_on_compute(stream)?;
                                    }
                                }
                                {
                                    let mut p_w2 = m_ptrs.3;
                                    let mut p_s1 = m_ptrs.4;
                                    let mut p_s2 = m_ptrs.5;
                                    let mut p_mid = self.moe_mid_f16.ptr;
                                    let mut p_uid = uid_ptr;
                                    let mut p_umk = umk_ptr;
                                    let mut p_usl = usl_ptr;
                                    let mut p_ws = self.moe_top_weights.ptr;
                                    let mut p_part = self.moe_w2_part_f32.ptr;
                                    let mut args: [*mut c_void; 9] = [
                                        (&mut p_w2 as *mut CUdeviceptr).cast(),
                                        (&mut p_s1 as *mut CUdeviceptr).cast(),
                                        (&mut p_s2 as *mut CUdeviceptr).cast(),
                                        (&mut p_mid as *mut CUdeviceptr).cast(),
                                        (&mut p_uid as *mut CUdeviceptr).cast(),
                                        (&mut p_umk as *mut CUdeviceptr).cast(),
                                        (&mut p_usl as *mut CUdeviceptr).cast(),
                                        (&mut p_ws as *mut CUdeviceptr).cast(),
                                        (&mut p_part as *mut CUdeviceptr).cast(),
                                    ];
                                    self.launch_smem(
                                        self.fns.moe_nvfp4_w2_dedup_b,
                                        ((NC_MOE_LATENT as u32) / 8, plan.gpu_uniq_cnt as u32, 1),
                                        (256, 1, 1),
                                        (b as u32) * 8192,
                                        &mut args,
                                        stream,
                                    )?;
                                }
                            }
                        } else if crate::generated_low_ir::nc_moe_use_group_dedup_b32_1716_ir(
                            b as u64,
                        ) {
                            // Issue `#1716`: `5 <= b <= 32` (resident & offloaded!) 9-bit `MAX_GROUP_K = 3`
                            // (`24,576 B <= 31,744 B` -> `2 CTAs/SM`) deduplicated NVFP4 MoE (`0-ULP`).
                            let max_groups = (b * NC_MOE_TOPK) as u32;
                            {
                                let mut p_ids = ids_ptr;
                                let mut p_uid = self.moe_uniq_ids_b32.ptr;
                                let mut p_upk = self.moe_uniq_packed_b32.ptr;
                                let mut pb = b as i32;
                                let mut args: [*mut c_void; 4] = [
                                    (&mut p_ids as *mut CUdeviceptr).cast(),
                                    (&mut p_uid as *mut CUdeviceptr).cast(),
                                    (&mut p_upk as *mut CUdeviceptr).cast(),
                                    (&mut pb as *mut i32).cast(),
                                ];
                                self.launch(
                                    self.fns.moe_group_dedup_b32_1716,
                                    (1, 1, 1),
                                    (32, 1, 1),
                                    &mut args,
                                    stream,
                                )?;
                            }
                            {
                                let mut p_w1 = m_ptrs.0;
                                let mut p_s1 = m_ptrs.1;
                                let mut p_s2 = m_ptrs.2;
                                let mut p_gd = self.moe_gate_down.ptr;
                                let mut p_uid = self.moe_uniq_ids_b32.ptr;
                                let mut p_upk = self.moe_uniq_packed_b32.ptr;
                                let mut p_mid = self.moe_mid_f16.ptr;
                                let mut args: [*mut c_void; 7] = [
                                    (&mut p_w1 as *mut CUdeviceptr).cast(),
                                    (&mut p_s1 as *mut CUdeviceptr).cast(),
                                    (&mut p_s2 as *mut CUdeviceptr).cast(),
                                    (&mut p_gd as *mut CUdeviceptr).cast(),
                                    (&mut p_uid as *mut CUdeviceptr).cast(),
                                    (&mut p_upk as *mut CUdeviceptr).cast(),
                                    (&mut p_mid as *mut CUdeviceptr).cast(),
                                ];
                                self.launch(
                                    self.fns.moe_nvfp4_w1_dedup_b32_1716,
                                    ((NC_MOE_HIDDEN as u32) / 32, max_groups, 1),
                                    (128, 1, 1),
                                    &mut args,
                                    stream,
                                )?;
                            }
                            if nc_offload_dma_wait_lookahead_1387_ir(
                                m_is_off,
                                lookahead_fired,
                                plan.had_blocking_dma,
                            ) {
                                if let Some(ref rt) = self.offload_rt {
                                    rt.wait_w2_on_compute(stream)?;
                                }
                            }
                            {
                                let mut p_w2 = m_ptrs.3;
                                let mut p_s1 = m_ptrs.4;
                                let mut p_s2 = m_ptrs.5;
                                let mut p_mid = self.moe_mid_f16.ptr;
                                let mut p_uid = self.moe_uniq_ids_b32.ptr;
                                let mut p_upk = self.moe_uniq_packed_b32.ptr;
                                let mut p_ws = self.moe_top_weights.ptr;
                                let mut p_part = self.moe_w2_part_f32.ptr;
                                let mut args: [*mut c_void; 8] = [
                                    (&mut p_w2 as *mut CUdeviceptr).cast(),
                                    (&mut p_s1 as *mut CUdeviceptr).cast(),
                                    (&mut p_s2 as *mut CUdeviceptr).cast(),
                                    (&mut p_mid as *mut CUdeviceptr).cast(),
                                    (&mut p_uid as *mut CUdeviceptr).cast(),
                                    (&mut p_upk as *mut CUdeviceptr).cast(),
                                    (&mut p_ws as *mut CUdeviceptr).cast(),
                                    (&mut p_part as *mut CUdeviceptr).cast(),
                                ];
                                self.launch(
                                    self.fns.moe_nvfp4_w2_dedup_b32_1716,
                                    ((NC_MOE_LATENT as u32) / 16, max_groups, 1),
                                    (256, 1, 1),
                                    &mut args,
                                    stream,
                                )?;
                            }
                        } else {
                            {
                                let mut p_w1 = m_ptrs.0;
                                let mut p_s1 = m_ptrs.1;
                                let mut p_s2 = m_ptrs.2;
                                let mut p_gd = self.moe_gate_down.ptr;
                                let mut p_ids = ids_ptr;
                                let mut p_mid = self.moe_mid_f16.ptr;
                                let mut args: [*mut c_void; 6] = [
                                    (&mut p_w1 as *mut CUdeviceptr).cast(),
                                    (&mut p_s1 as *mut CUdeviceptr).cast(),
                                    (&mut p_s2 as *mut CUdeviceptr).cast(),
                                    (&mut p_gd as *mut CUdeviceptr).cast(),
                                    (&mut p_ids as *mut CUdeviceptr).cast(),
                                    (&mut p_mid as *mut CUdeviceptr).cast(),
                                ];
                                self.launch(
                                    self.fns.moe_nvfp4_w1_clamped_relu2_batch,
                                    ((NC_MOE_HIDDEN as u32) / 8, NC_MOE_TOPK as u32, b as u32),
                                    (128, 1, 1),
                                    &mut args,
                                    stream,
                                )?;
                            }
                            if nc_offload_dma_wait_lookahead_1387_ir(
                                m_is_off,
                                lookahead_fired,
                                plan.had_blocking_dma,
                            ) {
                                if let Some(ref rt) = self.offload_rt {
                                    rt.wait_w2_on_compute(stream)?;
                                }
                            }
                            {
                                let mut p_w2 = m_ptrs.3;
                                let mut p_s1 = m_ptrs.4;
                                let mut p_s2 = m_ptrs.5;
                                let mut p_mid = self.moe_mid_f16.ptr;
                                let mut p_ids = ids_ptr;
                                let mut p_ws = self.moe_top_weights.ptr;
                                let mut p_part = self.moe_w2_part_f32.ptr;
                                let mut args: [*mut c_void; 7] = [
                                    (&mut p_w2 as *mut CUdeviceptr).cast(),
                                    (&mut p_s1 as *mut CUdeviceptr).cast(),
                                    (&mut p_s2 as *mut CUdeviceptr).cast(),
                                    (&mut p_mid as *mut CUdeviceptr).cast(),
                                    (&mut p_ids as *mut CUdeviceptr).cast(),
                                    (&mut p_ws as *mut CUdeviceptr).cast(),
                                    (&mut p_part as *mut CUdeviceptr).cast(),
                                ];
                                self.launch(
                                    self.fns.moe_nvfp4_w2_part_batch,
                                    ((NC_MOE_LATENT as u32) / 8, NC_MOE_TOPK as u32, b as u32),
                                    (256, 1, 1),
                                    &mut args,
                                    stream,
                                )?;
                            }
                        }
                        if m_is_off {
                            if let (Some(ref mut rt), FfnGpu::Moe(ref mut moe)) =
                                (&mut self.offload_rt, &mut self.blocks[bi].ffn)
                            {
                                if let NcExpertStorage::Offloaded(ref mut off) = moe.experts {
                                    rt.enqueue_bg_promote_after_moe(off, stream)?;
                                }
                                if plan.has_cpu_work {
                                    rt.join_cpu_cold_moe();
                                }
                            }
                        }
                        if plan.has_cpu_work {
                            let mut p_part = self.moe_w2_part_f32.ptr;
                            let mut p_sids = ids_ptr;
                            let mut p_cpu = plan.cpu_accum_dev_ptr;
                            let mut p_nw = m_rnw;
                            let mut p_dst = self.moe_out_lat_bf16.ptr;
                            let mut eps = NC_EPS_RMS;
                            let mut pb = b as i32;
                            let mut args: [*mut c_void; 7] = [
                                (&mut p_part as *mut CUdeviceptr).cast(),
                                (&mut p_sids as *mut CUdeviceptr).cast(),
                                (&mut p_cpu as *mut CUdeviceptr).cast(),
                                (&mut p_nw as *mut CUdeviceptr).cast(),
                                (&mut p_dst as *mut CUdeviceptr).cast(),
                                (&mut eps as *mut f32).cast(),
                                (&mut pb as *mut i32).cast(),
                            ];
                            self.launch(
                                self.fns.moe_w2_reduce_rmsnorm_768_hybrid_batch,
                                (b as u32, 1, 1),
                                (256, 1, 1),
                                &mut args,
                                stream,
                            )?;
                        } else {
                            let mut p_part = self.moe_w2_part_f32.ptr;
                            let mut p_nw = m_rnw;
                            let mut p_dst = self.moe_out_lat_bf16.ptr;
                            let mut eps = NC_EPS_RMS;
                            let mut pb = b as i32;
                            let mut args: [*mut c_void; 5] = [
                                (&mut p_part as *mut CUdeviceptr).cast(),
                                (&mut p_nw as *mut CUdeviceptr).cast(),
                                (&mut p_dst as *mut CUdeviceptr).cast(),
                                (&mut eps as *mut f32).cast(),
                                (&mut pb as *mut i32).cast(),
                            ];
                            self.launch(
                                self.fns.moe_w2_reduce_rmsnorm_768_batch,
                                (b as u32, 1, 1),
                                (256, 1, 1),
                                &mut args,
                                stream,
                            )?;
                        }
                        if !lookahead_fired {
                            self.launch_linear_batch(
                                m_sw1,
                                self.x_buf.ptr,
                                self.dense_mid_f32.ptr,
                                NC_MOE_HIDDEN as i32,
                                NC_DIM as i32,
                                b as i32,
                                false,
                                stream,
                            )?;
                            {
                                let mut p_src = self.dense_mid_f32.ptr;
                                let mut p_dst = self.dense_mid_bf16.ptr;
                                let mut pn = (b * NC_MOE_HIDDEN) as i32;
                                let mut args: [*mut c_void; 3] = [
                                    (&mut p_src as *mut CUdeviceptr).cast(),
                                    (&mut p_dst as *mut CUdeviceptr).cast(),
                                    (&mut pn as *mut i32).cast(),
                                ];
                                self.launch(
                                    self.fns.clamped_relu2_f32_to_bf16,
                                    (((b * NC_MOE_HIDDEN) as u32).div_ceil(256), 1, 1),
                                    (256, 1, 1),
                                    &mut args,
                                    stream,
                                )?;
                            }
                            self.launch_linear_batch(
                                m_sw2,
                                self.dense_mid_bf16.ptr,
                                self.update_buf.ptr,
                                NC_DIM as i32,
                                NC_MOE_HIDDEN as i32,
                                b as i32,
                                false,
                                stream,
                            )?;
                        }
                        self.launch_linear_batch(
                            m_rup,
                            self.moe_out_lat_bf16.ptr,
                            self.update_buf.ptr,
                            NC_DIM as i32,
                            NC_MOE_LATENT as i32,
                            b as i32,
                            true,
                            stream,
                        )?;
                        m_conn
                    }
                };

                if nc_block_has_next_1387_ir(bi as u64, n_blocks as u64) {
                    let next_blk = &self.blocks[bi + 1];
                    if let FfnGpu::Moe(ref next_moe) = next_blk.ffn {
                        self.launch_wide_write_and_read_dual_batch(
                            post_conn,
                            next_blk.attn_conn.read_w,
                            next_blk.attn_norm_w.ptr,
                            self.x_buf.ptr,
                            next_moe.shortcut_read_w,
                            next_moe.shortcut_norm_w.ptr,
                            self.shortcut_buf.ptr,
                            b as i32,
                            stream,
                        )?;
                    } else {
                        self.launch_wide_write_and_read_batch(
                            post_conn,
                            next_blk.attn_conn.read_w,
                            next_blk.attn_norm_w.ptr,
                            self.x_buf.ptr,
                            b as i32,
                            stream,
                        )?;
                    }
                } else if let Some(ckpt) =
                    self.verify_ckpt.as_ref().filter(|_| verify_mode.is_some())
                {
                    // Verify tail: emit BOTH `h_raw_batch[B, 3072]` (for MTP) AND `x_buf[B, 3072]`!
                    let mut p_str = self.streams_buf.ptr;
                    let mut p_upd = self.update_buf.ptr;
                    let mut r0 = post_conn.ret_w[0];
                    let mut r1 = post_conn.ret_w[1];
                    let mut r2 = post_conn.ret_w[2];
                    let mut w0 = post_conn.write_w[0];
                    let mut w1 = post_conn.write_w[1];
                    let mut w2 = post_conn.write_w[2];
                    let mut rw0 = self.final_read_w[0];
                    let mut rw1 = self.final_read_w[1];
                    let mut rw2 = self.final_read_w[2];
                    let mut p_nw = self.final_norm_w.ptr;
                    let mut p_hr = ckpt.h_raw_batch.ptr;
                    let mut p_o = self.x_buf.ptr;
                    let mut eps = NC_EPS_RMS;
                    let mut pb = b as i32;
                    let mut args: [*mut c_void; 16] = [
                        (&mut p_str as *mut CUdeviceptr).cast(),
                        (&mut p_upd as *mut CUdeviceptr).cast(),
                        (&mut r0 as *mut f32).cast(),
                        (&mut r1 as *mut f32).cast(),
                        (&mut r2 as *mut f32).cast(),
                        (&mut w0 as *mut f32).cast(),
                        (&mut w1 as *mut f32).cast(),
                        (&mut w2 as *mut f32).cast(),
                        (&mut rw0 as *mut f32).cast(),
                        (&mut rw1 as *mut f32).cast(),
                        (&mut rw2 as *mut f32).cast(),
                        (&mut p_nw as *mut CUdeviceptr).cast(),
                        (&mut p_hr as *mut CUdeviceptr).cast(),
                        (&mut p_o as *mut CUdeviceptr).cast(),
                        (&mut eps as *mut f32).cast(),
                        (&mut pb as *mut i32).cast(),
                    ];
                    self.launch(
                        self.fns.wide_write_read_final_with_h,
                        (b as u32, 1, 1),
                        (256, 1, 1),
                        &mut args,
                        stream,
                    )?;
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                            self.prefill_h_norm_bf16.ptr,
                            self.x_buf.ptr,
                            b * NC_DIM * 2,
                            stream,
                        ),
                        "DtoD(verify prefill_h_norm_bf16)",
                    )?;
                } else {
                    // Prefill tail: emit BOTH `prefill_h_raw_f32[B, 3072]` AND `x_buf[B, 3072]`!
                    let mut p_str = self.streams_buf.ptr;
                    let mut p_upd = self.update_buf.ptr;
                    let mut r0 = post_conn.ret_w[0];
                    let mut r1 = post_conn.ret_w[1];
                    let mut r2 = post_conn.ret_w[2];
                    let mut w0 = post_conn.write_w[0];
                    let mut w1 = post_conn.write_w[1];
                    let mut w2 = post_conn.write_w[2];
                    let mut rw0 = self.final_read_w[0];
                    let mut rw1 = self.final_read_w[1];
                    let mut rw2 = self.final_read_w[2];
                    let mut p_nw = self.final_norm_w.ptr;
                    let mut p_hr = self.prefill_h_raw_f32.ptr;
                    let mut p_o = self.x_buf.ptr;
                    let mut eps = NC_EPS_RMS;
                    let mut pb = b as i32;
                    let mut args: [*mut c_void; 16] = [
                        (&mut p_str as *mut CUdeviceptr).cast(),
                        (&mut p_upd as *mut CUdeviceptr).cast(),
                        (&mut r0 as *mut f32).cast(),
                        (&mut r1 as *mut f32).cast(),
                        (&mut r2 as *mut f32).cast(),
                        (&mut w0 as *mut f32).cast(),
                        (&mut w1 as *mut f32).cast(),
                        (&mut w2 as *mut f32).cast(),
                        (&mut rw0 as *mut f32).cast(),
                        (&mut rw1 as *mut f32).cast(),
                        (&mut rw2 as *mut f32).cast(),
                        (&mut p_nw as *mut CUdeviceptr).cast(),
                        (&mut p_hr as *mut CUdeviceptr).cast(),
                        (&mut p_o as *mut CUdeviceptr).cast(),
                        (&mut eps as *mut f32).cast(),
                        (&mut pb as *mut i32).cast(),
                    ];
                    self.launch(
                        self.fns.wide_write_read_final_with_h,
                        (b as u32, 1, 1),
                        (256, 1, 1),
                        &mut args,
                        stream,
                    )?;
                    // Copy `x_buf[0..b]` -> `prefill_h_norm_bf16` and last row -> `last_h_raw_f32`/`last_h_norm_bf16`
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                            self.prefill_h_norm_bf16.ptr,
                            self.x_buf.ptr,
                            b * NC_DIM * 2,
                            stream,
                        ),
                        "DtoD(prefill_h_norm_bf16)",
                    )?;
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                            self.last_h_raw_f32.ptr,
                            self.prefill_h_raw_f32.ptr + ((b - 1) * NC_DIM * 4) as u64,
                            NC_DIM * 4,
                            stream,
                        ),
                        "DtoD(last_h_raw_f32)",
                    )?;
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                            self.last_h_norm_bf16.ptr,
                            self.x_buf.ptr + ((b - 1) * NC_DIM * 2) as u64,
                            NC_DIM * 2,
                            stream,
                        ),
                        "DtoD(last_h_norm_bf16)",
                    )?;
                }
            }

            if verify_mode.is_some() {
                let ckpt = self.verify_ckpt.as_ref().unwrap();
                let out_ptr = ckpt.out_toks_b.ptr;
                if nc_cert_head_wide_verify_eligible_1677_ir(self.cert_head_enabled, b as u64) {
                    if let Some(ref ch) = self.cert_head {
                        let mut row_off = 0usize;
                        while nc_cursor_has_more_1387_ir(row_off as u64, b as u64) {
                            let chunk_b =
                                nc_cert_head_verify_chunk_rows_1677_ir(row_off as u64, b as u64)
                                    as usize;
                            ch.enqueue_greedy(
                                self.x_buf.ptr + (row_off * NC_DIM * 2) as u64,
                                out_ptr + (row_off * 4) as u64,
                                0,
                                chunk_b,
                                0,
                                stream,
                            )?;
                            row_off += chunk_b;
                        }
                        return Ok(());
                    }
                }
                // Batched FP32 LM Head (`[B, 262144]` via `nc_bf16_gemv_batch_wshare`)
                let logits_ptr = ckpt.logits_batch_f32.ptr;
                let vals_ptr = ckpt.argmax_vals_b.ptr;
                let ids_ptr = ckpt.argmax_ids_b.ptr;
                self.launch_linear_batch(
                    self.output_weight.as_ptr(),
                    self.x_buf.ptr,
                    logits_ptr,
                    NC_VOCAB as i32,
                    NC_DIM as i32,
                    b as i32,
                    false,
                    stream,
                )?;
                let n_blocks_arg = (NC_VOCAB as u32).div_ceil(1024);
                {
                    let mut p_l = logits_ptr;
                    let mut p_bv = vals_ptr;
                    let mut p_bi = ids_ptr;
                    let mut pv = NC_VOCAB as i32;
                    let mut pb = b as i32;
                    let mut args: [*mut c_void; 5] = [
                        (&mut p_l as *mut CUdeviceptr).cast(),
                        (&mut p_bv as *mut CUdeviceptr).cast(),
                        (&mut p_bi as *mut CUdeviceptr).cast(),
                        (&mut pv as *mut i32).cast(),
                        (&mut pb as *mut i32).cast(),
                    ];
                    self.launch(
                        self.fns.argmax_batch_stage1,
                        (n_blocks_arg, b as u32, 1),
                        (256, 1, 1),
                        &mut args,
                        stream,
                    )?;
                }
                {
                    let mut p_bv = vals_ptr;
                    let mut p_bi = ids_ptr;
                    let mut p_out = out_ptr;
                    let mut pn = n_blocks_arg as i32;
                    let mut pb = b as i32;
                    let mut args: [*mut c_void; 5] = [
                        (&mut p_bv as *mut CUdeviceptr).cast(),
                        (&mut p_bi as *mut CUdeviceptr).cast(),
                        (&mut p_out as *mut CUdeviceptr).cast(),
                        (&mut pn as *mut i32).cast(),
                        (&mut pb as *mut i32).cast(),
                    ];
                    self.launch(
                        self.fns.argmax_batch_stage2,
                        (b as u32, 1, 1),
                        (256, 1, 1),
                        &mut args,
                        stream,
                    )?;
                }
            }
        }
        Ok(())
    }

    pub(crate) fn prefill_chunk_batched(
        &mut self,
        chunk: &[u32],
        compute_last_logits: bool,
    ) -> Result<Option<u32>, String> {
        let res = self.forward_batch_internal(chunk, None, compute_last_logits)?;
        Ok(res.into_iter().next())
    }

    /// Issue `#1421`: Enqueues target speculative verification for `b` tokens ALREADY resident in
    /// `self.prefill_tok_ids_dev[0..b]` on `compute_stream` (`0` candidate H2D, `0` legacy stream sync,
    /// `0` host stream sync). Caller MUST validate `nc_mtp_chain_eligible_1421_ir` beforehand.
    pub(crate) fn enqueue_verify_from_device_tok_ids(
        &mut self,
        b: usize,
        vmode: NcRollbackMode,
    ) -> Result<(), String> {
        let pos0 = self.pos;
        let stream = self.ctx.compute_stream;
        let uses_graph = self.use_verify_graph
            && !self.is_offloaded()
            && nc_batch_use_verify_dedup_1387_ir(b as u64)
            && b <= NC_MTP_VERIFY_MAX_B_SSOT
            && !nc_dsa_use_topk_1387_ir((pos0 + b) as u64);
        if uses_graph {
            let bi_g = b - 2;
            let par = self.ssm_parity & 1;
            if self.mtp_chain_pinned_in_flight {
                self.ctx.sync_compute()?;
                self.mtp_chain_pinned_in_flight = false;
            }
            {
                let pinned = self
                    .mtp_chain_pinned
                    .as_mut()
                    .ok_or("missing mtp_chain_pinned")?;
                let pos0_bytes = (pos0 as i32).to_le_bytes();
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        pos0_bytes.as_ptr(),
                        pinned
                            .host_ptr
                            .add(NC_MTP_CHAIN_POS0_OFFSET_BYTES_1421_SSOT),
                        4,
                    );
                }
            }
            self.mtp_chain_pinned_in_flight = true;
            let pinned_ref = self.mtp_chain_pinned.as_ref().unwrap();
            self.d_pos_dev.copy_from_pinned_compute_async(
                pinned_ref,
                NC_MTP_CHAIN_POS0_OFFSET_BYTES_1421_SSOT,
                4,
            )?;
            self.verify_graphs[bi_g][1][par]
                .as_ref()
                .ok_or("verify_graph not yet captured for #1421 fast path")?
                .replay()?;
        } else {
            self.record_batch_body(stream, b, pos0, false, Some(vmode), false)?;
        }
        let ckpt = self
            .verify_ckpt
            .as_mut()
            .ok_or("verify_ckpt not initialized for #1421 fast path")?;
        ckpt.last_pos0 = pos0;
        ckpt.last_b = b;
        ckpt.last_mode = vmode;
        self.bump_gpu_state_gen();
        self.pos = pos0 + b;
        self.logits_valid = false;
        Ok(())
    }

    /// Issue `#1421`: Enqueues `eff_depth ∈ {2, 3}` native MTP draft steps + `B = 1 + eff_depth`
    /// target verification + `2×` `4*B`-byte async pinned D2H readbacks on `compute_stream` and
    /// synchronizes ONCE. On any mid-enqueue error, drains `compute_stream` before returning `Err`
    /// without re-executing partially mutated state.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_mtp_gpu_chained_round_1421(
        &mut self,
        h_ptr: CUdeviceptr,
        h_is_bf16: bool,
        cur: u32,
        eff_depth: usize,
        mtp_kv_pos: usize,
        use_normed_h: bool,
        mode: NcRollbackMode,
    ) -> Result<(Vec<u32>, Vec<u32>), String> {
        let b = 1 + eff_depth;
        let copy_bytes = nc_mtp_chain_copy_bytes_1421_ir(b as u64) as usize;

        // Strata #10476 discipline: never touch pinned payload while a prior DMA is still in flight.
        if self.mtp_chain_pinned_in_flight {
            self.ctx.sync_compute()?;
            self.mtp_chain_pinned_in_flight = false;
        }
        if let Some(ref mut pinned) = self.mtp_chain_pinned {
            unsafe {
                core::ptr::write_bytes(pinned.host_ptr, 0xFF, 32);
            }
        }

        let enqueue_res: Result<(), String> = (|| {
            let mut draft_h = h_ptr;
            let mut draft_h_bf16 = h_is_bf16;
            for j in 0..eff_depth {
                self.enqueue_mtp_chain_draft_step(draft_h, draft_h_bf16, cur, j, mtp_kv_pos + j)?;
                if let Some((fault_slot, bad_id)) = self.mtp_chain_fault_inject {
                    if fault_slot == j + 1 && fault_slot < b {
                        unsafe {
                            check_cu(
                                (self.ctx.api.cuMemsetD32Async)(
                                    self.prefill_tok_ids_dev.ptr + (fault_slot * 4) as u64,
                                    bad_id,
                                    1,
                                    self.ctx.compute_stream,
                                ),
                                "cuMemsetD32Async(mtp_chain_fault_inject)",
                            )?;
                        }
                    }
                }
                if use_normed_h {
                    draft_h = self.x_buf.ptr;
                    draft_h_bf16 = true;
                } else {
                    draft_h = self.mtp.as_ref().unwrap().x_f32.ptr;
                    draft_h_bf16 = false;
                }
            }

            self.enqueue_verify_from_device_tok_ids(b, mode)?;

            let mut pinned = self
                .mtp_chain_pinned
                .take()
                .ok_or("missing mtp_chain_pinned")?;
            let d2h_res = (|| {
                self.prefill_tok_ids_dev.copy_to_pinned_compute_async(
                    &mut pinned,
                    NC_MTP_CHAIN_CANDS_OFFSET_BYTES_1421_SSOT,
                    copy_bytes,
                )?;
                self.verify_ckpt
                    .as_ref()
                    .ok_or("missing verify_ckpt")?
                    .out_toks_b
                    .copy_to_pinned_compute_async(
                        &mut pinned,
                        NC_MTP_CHAIN_PREDS_OFFSET_BYTES_1421_SSOT,
                        copy_bytes,
                    )?;
                Ok(())
            })();
            self.mtp_chain_pinned = Some(pinned);
            self.mtp_chain_pinned_in_flight = true;
            d2h_res
        })();

        if let Err(e) = enqueue_res {
            let _ = self.ctx.sync_compute();
            self.mtp_chain_pinned_in_flight = false;
            return Err(e);
        }

        // Single compute_stream wait for the entire `d` MTP drafts + `B` target verify round!
        if let Err(e) = self.ctx.sync_compute() {
            self.mtp_chain_pinned_in_flight = false;
            return Err(e);
        }
        self.mtp_chain_pinned_in_flight = false;

        let pinned = self
            .mtp_chain_pinned
            .as_ref()
            .ok_or("missing mtp_chain_pinned after sync")?;
        let mut cands = Vec::with_capacity(b);
        let mut preds = Vec::with_capacity(b);
        for i in 0..b {
            let c_off = NC_MTP_CHAIN_CANDS_OFFSET_BYTES_1421_SSOT + i * 4;
            let p_off = NC_MTP_CHAIN_PREDS_OFFSET_BYTES_1421_SSOT + i * 4;
            let (cid, pid) = unsafe {
                let cb = core::slice::from_raw_parts(pinned.host_ptr.add(c_off), 4);
                let pb = core::slice::from_raw_parts(pinned.host_ptr.add(p_off), 4);
                (
                    u32::from_le_bytes([cb[0], cb[1], cb[2], cb[3]]),
                    u32::from_le_bytes([pb[0], pb[1], pb[2], pb[3]]),
                )
            };
            if !nc_mtp_chain_tok_id_valid_1421_ir(cid as u64, NC_VOCAB as u64) {
                return Err(format!(
                    "MTP GPU chain (#1421): out-of-range candidate token id {cid} at slot {i} (vocab {NC_VOCAB})"
                ));
            }
            if !nc_mtp_chain_tok_id_valid_1421_ir(pid as u64, NC_VOCAB as u64) {
                return Err(format!(
                    "MTP GPU chain (#1421): out-of-range target token id {pid} at slot {i} (vocab {NC_VOCAB})"
                ));
            }
            cands.push(cid);
            preds.push(pid);
        }
        Ok((cands, preds))
    }

    /// Runs a `1 <= B <= 4` speculative verification batch through all 40 blocks using the
    /// specified `NcRollbackMode` (`NaiveSnapshot`, `ReadOnlyReplay`, or `DualSlotReplay`).
    /// Returns the `B` target greedy next-token predictions (`0-ULP` identical to sequential `B=1`!).
    pub fn verify_tokens_batch(
        &mut self,
        tokens: &[u32],
        mode: NcRollbackMode,
    ) -> Result<Vec<u32>, String> {
        self.forward_batch_internal(tokens, Some(mode), false)
    }

    /// Issue `#1685`: Projects `self.prefill_h_norm_bf16[row]` (after `verify_tokens_batch` /
    /// GPU-chained MTP verify) through `self.output_weight` into `self.logits_f32` and reads it
    /// to host on demand when a `ScriptGuard` disallowed candidate hit requires reselection.
    pub fn compute_verify_row_logits_1685(&mut self, row: usize) -> Result<Vec<f32>, String> {
        let off = row * NC_DIM * 2;
        if off + NC_DIM * 2 > self.prefill_h_norm_bf16.byte_len {
            return Err(format!(
                "compute_verify_row_logits_1685 row {row} out of bounds"
            ));
        }
        unsafe {
            self.launch_linear_gemv(
                self.output_weight.as_ptr(),
                self.prefill_h_norm_bf16.ptr + off as u64,
                self.logits_f32.ptr,
                NC_VOCAB as i32,
                NC_DIM as i32,
                1,
                0,
                self.ctx.compute_stream,
            )?;
        }
        self.ctx.sync_compute()?;
        self.logits_valid = true;
        self.read_logits()
    }

    /// Native 3-Token MTP Speculative Decoding (`#1270`), verified `0-ULP` greedy-identical to
    /// `decode_streaming`! Uses `DualSlotReplaySSM` (or `NaiveSnapshot` / `ReadOnlyReplay` for ABBA).
    pub fn decode_mtp_streaming<F>(
        &mut self,
        first_tok: u32,
        max_tokens: usize,
        stop_tokens: &[u32],
        mode: NcRollbackMode,
        cancel: &AtomicBool,
        on_token: F,
    ) -> Result<(usize, bool, NcMtpStats), String>
    where
        F: FnMut(u32),
    {
        self.decode_mtp_streaming_with_filter_1685(
            first_tok,
            max_tokens,
            stop_tokens,
            mode,
            cancel,
            None,
            on_token,
        )
    }

    /// Issue `#1685`: Native MTP + Suffix speculative streaming decode with optional lazy single-row
    /// `ScriptGuard` validator (`0 B` D2H on unhit tokens; projects 1 row only on disallowed hits).
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn decode_mtp_streaming_with_filter_1685<F>(
        &mut self,
        first_tok: u32,
        max_tokens: usize,
        stop_tokens: &[u32],
        mode: NcRollbackMode,
        cancel: &AtomicBool,
        mut row_filter: Option<
            &mut dyn FnMut(&mut NemoChonkGpuEngine, Option<usize>, u32) -> Result<u32, String>,
        >,
        mut on_token: F,
    ) -> Result<(usize, bool, NcMtpStats), String>
    where
        F: FnMut(u32),
    {
        if !nc_cursor_has_more_1387_ir(0, max_tokens as u64) {
            return Ok((0, false, NcMtpStats::default()));
        }
        if !self.has_native_mtp() {
            let (n, stop) = self.decode_streaming_with_filter_1685(
                first_tok,
                max_tokens,
                stop_tokens,
                cancel,
                row_filter,
                on_token,
            )?;
            return Ok((n, stop, NcMtpStats::default()));
        }

        let mut stats = NcMtpStats::default();
        let mut emitted = 0usize;
        let mut cur = if let Some(rf) = row_filter.as_deref_mut() {
            rf(self, None, first_tok)?
        } else {
            first_tok
        };

        // Emit the first token produced by prefill
        if stop_tokens.contains(&cur) {
            return Ok((0, true, stats));
        }
        on_token(cur);
        emitted += 1;
        if !nc_cursor_has_more_1387_ir(emitted as u64, max_tokens as u64) {
            return Ok((emitted, false, stats));
        }
        // Issue `#1568`: entering MTP verify loop mutates live GPU GDP/MTP state.
        self.bump_gpu_state_gen();

        let mut history: Vec<u32> = self.prompt_history.clone();
        history.push(cur);
        let mut suffix_drafter =
            if nc_wide_suffix_pre_eligible_1678_ir(self.wide_suffix_1678, 0, NC_MACRO_SUB_B as u64)
            {
                SuffixDrafter::with_history(&history)
            } else {
                SuffixDrafter::new()
            };
        let mut wide_sfx_cooldown: u64 = 0;
        let mut wide_sfx_backoff: u64 = 1;
        let mut wide_sfx_streak: u64 = 0;

        let use_normed_h = self.mtp.as_ref().is_some_and(|m| m.use_normed_h);
        let mut mtp_kv_pos: usize = self.mtp_kv_pos;
        let mut h_ptr = if use_normed_h {
            self.last_h_norm_bf16.ptr
        } else {
            self.last_h_raw_f32.ptr
        };
        let mut h_is_bf16 = use_normed_h;
        let mut commit_unsynced = false;

        while nc_cursor_has_more_1387_ir(emitted as u64, max_tokens as u64) {
            if cancel.load(Ordering::Relaxed) {
                if commit_unsynced {
                    self.ctx.sync_compute()?;
                }
                return Ok((emitted, false, stats));
            }
            // Issue #1303: Step-boundary-only live OS free-VRAM Elastic VMM check (`0-ULP` invariant).
            let _ = self.poll_elastic_vram_step_boundary()?;
            let rem = max_tokens - emitted;
            let target_rem_ctx = self.max_ctx.saturating_sub(self.pos);
            let can_mtp = nc_mtp_can_speculate(self.pos, self.max_ctx, self.kv_int8);
            // Fallback to single token immediately only at final token / max_ctx boundary
            // (`#1678`: when `wide_suffix_1678` is active, Stage-A zero-weight proposals may still
            // verify up to `self.max_ctx` past `pos >= 2048` even when 1-layer BF16 MTP KV stops at 2048!).
            let immediate_solo = if nc_wide_suffix_pre_eligible_1678_ir(
                self.wide_suffix_1678,
                0,
                NC_MACRO_SUB_B as u64,
            ) {
                !nc_wide_spec_step_can_try_1678_ir(rem as u64, target_rem_ctx as u64)
            } else {
                nc_mtp_step_fallback_solo_1387_ir(rem as u64, can_mtp)
            };
            if immediate_solo {
                commit_unsynced = false;
                let raw_next = self.forward_token_greedy_id_only(cur)?;
                cur = if let Some(rf) = row_filter.as_deref_mut() {
                    rf(self, None, raw_next)?
                } else {
                    raw_next
                };
                if stop_tokens.contains(&cur) {
                    return Ok((emitted, true, stats));
                }
                on_token(cur);
                history.push(cur);
                if nc_wide_suffix_pre_eligible_1678_ir(
                    self.wide_suffix_1678,
                    0,
                    NC_MACRO_SUB_B as u64,
                ) {
                    suffix_drafter.push(cur);
                }
                emitted += 1;
                h_ptr = if use_normed_h {
                    self.x_buf.ptr
                } else {
                    self.last_h_raw_f32.ptr
                };
                h_is_bf16 = use_normed_h;
                continue;
            }

            // 1. Stage A (`#1297` + `#1678`): Try zero-weight greedy pattern extrapolation,
            //    prompt+output `SuffixDrafter`, and gapped variable-slot template re-sync with wide
            //    verify window (`B <= 32` resident / `B <= 16` offload) BEFORE invoking native MTP!
            let rem_ctx = if nc_wide_suffix_pre_eligible_1678_ir(
                self.wide_suffix_1678,
                0,
                NC_MACRO_SUB_B as u64,
            ) || self.kv_int8
            {
                target_rem_ctx
            } else {
                target_rem_ctx.min(NC_DSA_TOPK.saturating_sub(self.pos))
            };
            let max_verify_w = self.pattern_verify_max_b();
            let max_draft = max_verify_w
                .saturating_sub(1)
                .min(rem.saturating_sub(1))
                .min(rem_ctx.saturating_sub(1));
            let mut cands = Vec::new();
            let mut chained_target_preds: Option<Vec<u32>> = None;
            let mut used_pattern = false;
            let mut probed_wide_suffix = false;
            if self.pattern_extrap
                && pattern_extrap_enabled_1297_ir(true, false, rem_ctx as u64)
                && nc_cursor_has_more_1387_ir(0, max_draft as u64)
            {
                if let Some(prop) = extrapolate_pattern_tokens(
                    &history,
                    &[],
                    max_draft,
                    NC_VOCAB,
                    true,
                    false,
                    rem_ctx,
                ) {
                    let win_len = pattern_verify_window_len_1297_ir(
                        prop.tokens.len() as u64,
                        rem as u64,
                        rem_ctx as u64,
                        max_verify_w as u64,
                    ) as usize;
                    let take = win_len.saturating_sub(1).min(prop.tokens.len());
                    if nc_cursor_has_more_1387_ir(0, take as u64) {
                        cands.reserve(1 + take);
                        cands.push(cur);
                        cands.extend_from_slice(&prop.tokens[..take]);
                        used_pattern = true;
                    }
                }
            }
            if nc_wide_suffix_pre_eligible_1678_ir(
                !used_pattern && self.wide_suffix_1678,
                wide_sfx_cooldown,
                max_draft as u64,
            ) {
                let min_direct = if nc_cursor_has_more_1387_ir(0, wide_sfx_streak) {
                    NC_WIDE_SUFFIX_POST_MIN_MATCH_1678_SSOT
                } else {
                    NC_WIDE_SUFFIX_PRE_MIN_MATCH_1678_SSOT
                };
                // Step A1: 5-rule multi-occurrence structured template synthesizer + exact
                // unpredictable-slot truncator over the recent 2048-token window.
                if let Some((toks, eff_m)) = extrapolate_gapped_or_min_suffix_1678(
                    &history,
                    &[],
                    wide_sfx_streak,
                    min_direct,
                    max_draft,
                    NC_VOCAB,
                ) {
                    let cap = nc_wide_suffix_draft_cap_1678_ir(
                        wide_sfx_streak,
                        eff_m as u64,
                        max_draft as u64,
                    ) as usize;
                    let take = toks.len().min(cap);
                    if nc_wide_suffix_pre_admit_1678_ir(
                        false,
                        wide_sfx_streak,
                        eff_m as u64,
                        take as u64,
                    ) {
                        suffix_drafter.reset_cursor();
                        cands.reserve(1 + take);
                        cands.push(cur);
                        cands.extend_from_slice(&toks[..take]);
                        used_pattern = true;
                        probed_wide_suffix = true;
                    }
                }
                // Step A2: Full-context (`0..max_ctx`) O(1) SuffixDrafter fallback for long-range
                // verbatim prompt/code/RAG spans outside the 2048-token template window
                // (requires active cursor, confirmed streak, or long `>= 16` match via `draft_cap == max_draft`).
                if nc_wide_suffix_pre_eligible_1678_ir(
                    !used_pattern,
                    wide_sfx_cooldown,
                    max_draft as u64,
                ) {
                    let had_cursor = suffix_drafter.cursor().is_some();
                    if let Some((prop, anchor_pos)) =
                        suffix_drafter.propose_with_anchor(&[], max_draft)
                    {
                        let cap = nc_wide_suffix_draft_cap_1678_ir(
                            wide_sfx_streak,
                            prop.match_len as u64,
                            max_draft as u64,
                        ) as usize;
                        let long_or_warm = had_cursor
                            || nc_cursor_has_more_1387_ir(0, wide_sfx_streak)
                            || nc_prefill_is_last_chunk_1387_ir(cap as u64, max_draft as u64);
                        let take = prop.tokens.len().min(cap);
                        if nc_wide_suffix_pre_admit_1678_ir(
                            had_cursor,
                            wide_sfx_streak,
                            prop.match_len as u64,
                            take as u64,
                        ) && nc_wide_suffix_pre_eligible_1678_ir(
                            long_or_warm,
                            0,
                            NC_MACRO_SUB_B as u64,
                        ) {
                            suffix_drafter.arm_cursor(anchor_pos, prop.match_len);
                            cands.reserve(1 + take);
                            cands.push(cur);
                            cands.extend_from_slice(&prop.tokens[..take]);
                            used_pattern = true;
                            probed_wide_suffix = true;
                        }
                    }
                }
            }
            // When Stage A finds no zero-weight proposal and 1-layer native MTP cannot speculate
            // (e.g., BF16 KV at `pos >= 2045`), execute one solo greedy step and resume Stage A!
            if nc_mtp_step_fallback_solo_1387_ir(rem as u64, used_pattern || can_mtp) {
                wide_sfx_cooldown = nc_wide_suffix_next_cooldown_1678_ir(
                    false,
                    0,
                    0,
                    wide_sfx_cooldown,
                    wide_sfx_backoff,
                );
                commit_unsynced = false;
                cur = self.forward_token_greedy_id_only(cur)?;
                if stop_tokens.contains(&cur) {
                    return Ok((emitted, true, stats));
                }
                on_token(cur);
                history.push(cur);
                if nc_wide_suffix_pre_eligible_1678_ir(
                    self.wide_suffix_1678,
                    0,
                    NC_MACRO_SUB_B as u64,
                ) {
                    suffix_drafter.push(cur);
                }
                emitted += 1;
                h_ptr = if use_normed_h {
                    self.x_buf.ptr
                } else {
                    self.last_h_raw_f32.ptr
                };
                h_is_bf16 = use_normed_h;
                continue;
            }
            if nc_wide_suffix_pre_eligible_1678_ir(
                used_pattern && self.wide_suffix_1678,
                0,
                NC_MACRO_SUB_B as u64,
            ) {
                self.ensure_verify_macro_scratch_1678();
            }

            let t_dr = Instant::now();
            let defer_this_step = nc_mtp_should_defer_sync_1349_ir(
                used_pattern,
                self.mtp_defer_sync,
                self.pending_mtp_toks.len() as u64,
                NC_MACRO_SUB_B as u64,
            );
            let mtp_row_bytes = if h_is_bf16 { NC_DIM * 2 } else { NC_DIM * 4 };
            let max_sync_pos = if self.kv_int8 {
                self.max_ctx
            } else {
                self.max_ctx.min(NC_DSA_TOPK)
            };
            if used_pattern {
                if defer_this_step {
                    // Issue #1349: Queue 1-row hidden state on host (`6 KiB` BF16 / `0 B` GPU VRAM)
                    // instead of launching serial `B=1` `run_mtp_single_step`!
                    let logical_pos = self.mtp_kv_pos + self.pending_mtp_toks.len();
                    if nc_cursor_has_more_1387_ir(logical_pos as u64, max_sync_pos as u64) {
                        if !nc_tekken_text_nonempty_1387_ir(self.pending_mtp_toks.len() as u64) {
                            self.pending_mtp_h_is_bf16 = h_is_bf16;
                        }
                        if commit_unsynced {
                            self.ctx.sync_compute()?;
                        }
                        let off = self.pending_mtp_h.len();
                        self.pending_mtp_h.resize(off + mtp_row_bytes, 0);
                        unsafe {
                            check_cu(
                                (self.ctx.api.cuMemcpyDtoH_v2)(
                                    self.pending_mtp_h[off..off + mtp_row_bytes]
                                        .as_mut_ptr()
                                        .cast(),
                                    h_ptr,
                                    mtp_row_bytes,
                                ),
                                "DtoH(defer_mtp_h0)",
                            )?;
                        }
                        self.pending_mtp_toks.push(cur);
                    }
                } else {
                    if nc_mtp_needs_flush_1349_ir(
                        false,
                        self.pending_mtp_toks.len() as u64,
                        NC_MACRO_SUB_B as u64,
                    ) {
                        let _ = self.flush_pending_mtp_kv()?;
                        mtp_kv_pos = self.mtp_kv_pos;
                    }
                    // Keep native MTP KV synced at `mtp_kv_pos` before `verify_tokens_batch` overwrites `h_ptr`
                    // (`compute_logits = false` skips the 262K LM head!).
                    if nc_cursor_has_more_1387_ir(mtp_kv_pos as u64, max_sync_pos as u64) {
                        let _ =
                            self.run_mtp_single_step(h_ptr, h_is_bf16, cur, mtp_kv_pos, false)?;
                    }
                }
            } else {
                // Issue #1349: Before native MTP drafts, catch up any deferred pattern rows in ONE batch!
                if nc_mtp_needs_flush_1349_ir(
                    false,
                    self.pending_mtp_toks.len() as u64,
                    NC_MACRO_SUB_B as u64,
                ) {
                    let _ = self.flush_pending_mtp_kv()?;
                    mtp_kv_pos = self.mtp_kv_pos;
                }
                let eff_depth =
                    nc_mtp_chain_effective_depth_1421_ir(self.mtp_depth as u64, rem as u64)
                        as usize;
                let b_cand = 1 + eff_depth;
                let uses_graph = self.use_verify_graph
                    && !self.is_offloaded()
                    && nc_batch_use_verify_dedup_1387_ir(b_cand as u64)
                    && b_cand <= NC_MTP_VERIFY_MAX_B_SSOT
                    && !nc_dsa_use_topk_1387_ir((self.pos + b_cand) as u64);
                let graph_ready = !uses_graph
                    || ((2..=NC_MTP_VERIFY_MAX_B_SSOT).contains(&b_cand)
                        && self.verify_graphs[b_cand - 2][1][self.ssm_parity & 1].is_some());
                let mtp_all_resident = self
                    .mtp
                    .as_ref()
                    .is_some_and(|m| matches!(m.experts, NcExpertStorage::Resident { .. }));
                let mtp_kv_int8 = self.mtp.as_ref().is_some_and(|m| m.kv.is_int8());
                let ckpt_cap_b = self.verify_ckpt.as_ref().map_or(0u64, |c| c.cap_b as u64);
                let pinned_cap = self
                    .mtp_chain_pinned
                    .as_ref()
                    .map_or(0u64, |p| p.byte_len as u64);
                if nc_mtp_chain_eligible_1421_ir(
                    self.mtp_gpu_chain_mode == 1,
                    false,
                    !self.is_offloaded(),
                    mtp_all_resident,
                    matches!(self.dense_quant, NcDenseQuantMode::Nvfp4),
                    matches!(self.output_weight.as_ptr(), NcLinearPtr::Nvfp4 { .. }),
                    self.cert_head_active(),
                    self.kv_int8,
                    mtp_kv_int8,
                    mode == NcRollbackMode::DualSlotReplay,
                    self.mtp_adaptive_tau == 0.0,
                    nc_mtp_chain_tok_id_valid_1421_ir(cur as u64, NC_VOCAB as u64),
                    eff_depth as u64,
                    self.pos as u64,
                    mtp_kv_pos as u64,
                    self.max_ctx as u64,
                    max_sync_pos as u64,
                    ckpt_cap_b,
                    self.prefill_tok_ids_dev.byte_len as u64,
                    pinned_cap,
                    graph_ready,
                ) {
                    let (ch_cands, ch_preds) = self.run_mtp_gpu_chained_round_1421(
                        h_ptr,
                        h_is_bf16,
                        cur,
                        eff_depth,
                        mtp_kv_pos,
                        use_normed_h,
                        mode,
                    )?;
                    cands = ch_cands;
                    chained_target_preds = Some(ch_preds);
                } else {
                    // Fallback: draft up to `mtp_depth` (`1..=3`, cached at load time; Issue #1350) via native MTP!
                    let max_depth = self.mtp_depth;
                    let draft_n = max_depth.min(rem.saturating_sub(1));
                    cands.reserve(1 + draft_n);
                    cands.push(cur);
                    let mut draft_h = h_ptr;
                    let mut draft_h_bf16 = h_is_bf16;
                    let mut draft_tok = cur;
                    let adaptive_tau = self.mtp_adaptive_tau;
                    for d in 0..draft_n.min(NC_MTP_DEPTH) {
                        let (next_draft, margin) = self
                            .run_mtp_single_step(
                                draft_h,
                                draft_h_bf16,
                                draft_tok,
                                mtp_kv_pos + d,
                                true,
                            )?
                            .ok_or("missing mtp draft token")?;
                        cands.push(next_draft);
                        // Adaptive MTP early-stop when top1-top2 confidence margin < adaptive_tau!
                        if adaptive_tau > 0.0 && margin < adaptive_tau {
                            break;
                        }
                        // Chain post-`mtp_norm` BF16 hidden (`x_buf`) when `use_normed_h` is true!
                        if use_normed_h {
                            draft_h = self.x_buf.ptr;
                            draft_h_bf16 = true;
                        } else {
                            draft_h = self.mtp.as_ref().unwrap().x_f32.ptr;
                            draft_h_bf16 = false;
                        }
                        draft_tok = next_draft;
                    }
                    // Stage B (`#1678`): After `1..=3` native MTP draft tokens cross a variable
                    // field (`"id": 17,` / `"value": 119,`), extend `cands` up to `B <= 32` using
                    // 5-rule multi-occurrence template synthesis or long-range `SuffixDrafter`!
                    let cur_drafts = cands.len().saturating_sub(1);
                    if nc_wide_suffix_post_eligible_1678_ir(
                        self.wide_suffix_1678,
                        wide_sfx_cooldown,
                        cur_drafts as u64,
                        max_draft as u64,
                    ) {
                        let rem_budget = max_draft - cur_drafts;
                        let min_direct = if nc_cursor_has_more_1387_ir(0, wide_sfx_streak) {
                            NC_WIDE_SUFFIX_POST_MIN_MATCH_1678_SSOT
                        } else {
                            NC_WIDE_SUFFIX_PRE_MIN_MATCH_1678_SSOT
                        };
                        let mut extended_post = false;
                        if let Some((toks, eff_m)) = extrapolate_gapped_or_min_suffix_1678(
                            &history,
                            &cands[1..],
                            wide_sfx_streak,
                            min_direct,
                            rem_budget,
                            NC_VOCAB,
                        ) {
                            let total_cap = nc_wide_suffix_draft_cap_1678_ir(
                                wide_sfx_streak,
                                eff_m as u64,
                                max_draft as u64,
                            ) as usize;
                            let take = toks.len().min(total_cap.saturating_sub(cur_drafts));
                            if nc_wide_suffix_post_admit_1678_ir(
                                false,
                                wide_sfx_streak,
                                eff_m as u64,
                                take as u64,
                            ) {
                                suffix_drafter.reset_cursor();
                                cands.extend_from_slice(&toks[..take]);
                                probed_wide_suffix = true;
                                extended_post = true;
                            }
                        }
                        if nc_wide_suffix_post_eligible_1678_ir(
                            !extended_post,
                            wide_sfx_cooldown,
                            cur_drafts as u64,
                            max_draft as u64,
                        ) {
                            let had_cursor = suffix_drafter.cursor().is_some();
                            if let Some((prop, anchor_pos)) =
                                suffix_drafter.propose_with_anchor(&cands[1..], rem_budget)
                            {
                                let total_cap = nc_wide_suffix_draft_cap_1678_ir(
                                    wide_sfx_streak,
                                    prop.match_len as u64,
                                    max_draft as u64,
                                ) as usize;
                                let long_or_warm = had_cursor
                                    || nc_cursor_has_more_1387_ir(0, wide_sfx_streak)
                                    || nc_prefill_is_last_chunk_1387_ir(
                                        total_cap as u64,
                                        max_draft as u64,
                                    );
                                let take =
                                    prop.tokens.len().min(total_cap.saturating_sub(cur_drafts));
                                if nc_wide_suffix_post_admit_1678_ir(
                                    had_cursor,
                                    wide_sfx_streak,
                                    prop.match_len as u64,
                                    take as u64,
                                ) && nc_wide_suffix_pre_eligible_1678_ir(
                                    long_or_warm,
                                    0,
                                    NC_MACRO_SUB_B as u64,
                                ) {
                                    suffix_drafter.arm_cursor(anchor_pos, prop.match_len);
                                    cands.extend_from_slice(&prop.tokens[..take]);
                                    probed_wide_suffix = true;
                                    extended_post = true;
                                }
                            }
                        }
                        if nc_wide_suffix_pre_eligible_1678_ir(
                            extended_post,
                            0,
                            NC_MACRO_SUB_B as u64,
                        ) {
                            self.ensure_verify_macro_scratch_1678();
                        }
                    }
                }
            }
            let actual_draft_n = cands.len() - 1;
            let used_chained_round = chained_target_preds.is_some();
            let target_preds = if let Some(preds) = chained_target_preds {
                commit_unsynced = false;
                stats.verify_ms += t_dr.elapsed().as_secs_f64() * 1000.0;
                preds
            } else {
                commit_unsynced = false;
                stats.draft_ms += t_dr.elapsed().as_secs_f64() * 1000.0;
                // 2. Verify all `B = 1 + actual_draft_n` (`<= 32` pattern / `<= 4` MTP) tokens in ONE batched target forward pass!
                let t_vf = Instant::now();
                let preds = self.verify_tokens_batch(&cands, mode)?;
                stats.verify_ms += t_vf.elapsed().as_secs_f64() * 1000.0;
                preds
            };
            stats.verify_steps += 1;
            stats.total_drafted += actual_draft_n as u64;

            // 3. Exact greedy verification (`0-ULP` identical to B=1 solo!)
            let mut target_preds = target_preds;
            let mut accepted_drafts = 0usize;
            let draft_limit = actual_draft_n.min(NC_PATTERN_VERIFY_MAX_B_RESIDENT_SSOT);
            loop {
                if let Some(rf) = row_filter.as_deref_mut() {
                    target_preds[accepted_drafts] =
                        rf(self, Some(accepted_drafts), target_preds[accepted_drafts])?;
                }
                if accepted_drafts < draft_limit
                    && nc_prefill_is_last_chunk_1387_ir(
                        target_preds[accepted_drafts] as u64,
                        cands[accepted_drafts + 1] as u64,
                    )
                {
                    if nc_mtp_depth_idx_valid_1387_ir(accepted_drafts as u64) {
                        stats.depth_accepts[accepted_drafts] += 1;
                    }
                    accepted_drafts += 1;
                } else {
                    break;
                }
            }
            let accepted_row = accepted_drafts; // 0..=actual_draft_n
            let bonus_tok = target_preds[accepted_row];
            stats.total_accepted += accepted_drafts as u64;
            if used_pattern || probed_wide_suffix {
                stats.pattern_steps += 1;
                stats.pattern_accepted += accepted_drafts as u64;
            }
            if nc_wide_suffix_pre_eligible_1678_ir(self.wide_suffix_1678, 0, NC_MACRO_SUB_B as u64)
            {
                wide_sfx_cooldown = nc_wide_suffix_next_cooldown_1678_ir(
                    probed_wide_suffix,
                    accepted_drafts as u64,
                    actual_draft_n as u64,
                    wide_sfx_cooldown,
                    wide_sfx_backoff,
                );
                wide_sfx_backoff = nc_wide_suffix_next_backoff_1678_ir(
                    probed_wide_suffix,
                    accepted_drafts as u64,
                    actual_draft_n as u64,
                    wide_sfx_backoff,
                );
                wide_sfx_streak = nc_wide_suffix_next_streak_1678_ir(
                    probed_wide_suffix,
                    accepted_drafts as u64,
                    actual_draft_n as u64,
                    wide_sfx_streak,
                );
            }
            if nc_prefill_is_last_chunk_1387_ir(accepted_drafts as u64, actual_draft_n as u64) {
                stats.full_accepts += 1;
            } else {
                stats.partial_rejects += 1;
            }

            // 4. Commit / rollback GDP + conv + pos (`O(1)` DualSlot swap on full accept, 0 B restore on reject!)
            let t_cm = Instant::now();
            self.commit_or_rollback_verify(accepted_row, Some(&mut stats))?;
            if defer_this_step {
                // Issue #1349: Stage accepted rows `[0..accepted_drafts]` in ONE contiguous DtoH
                // (`0` serial GPU MTP launches!) and batch-flush only if queue hits `NC_MACRO_SUB_B`.
                let logical_pos = self.mtp_kv_pos + self.pending_mtp_toks.len();
                let cap = accepted_drafts.min(max_sync_pos.saturating_sub(logical_pos));
                if nc_cursor_has_more_1387_ir(0, cap as u64) {
                    let src_ptr = if use_normed_h {
                        self.prefill_h_norm_bf16.ptr
                    } else {
                        self.verify_ckpt.as_ref().unwrap().h_raw_batch.ptr
                    };
                    let bytes = cap * mtp_row_bytes;
                    let off = self.pending_mtp_h.len();
                    self.pending_mtp_h.resize(off + bytes, 0);
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuMemcpyDtoH_v2)(
                                self.pending_mtp_h[off..off + bytes].as_mut_ptr().cast(),
                                src_ptr,
                                bytes,
                            ),
                            "DtoH(defer_mtp_accepted)",
                        )?;
                    }
                    self.pending_mtp_toks.extend_from_slice(&cands[1..=cap]);
                }
                if nc_mtp_needs_flush_1349_ir(
                    true,
                    self.pending_mtp_toks.len() as u64,
                    NC_MACRO_SUB_B as u64,
                ) {
                    let _ = self.flush_pending_mtp_kv()?;
                    mtp_kv_pos = self.mtp_kv_pos;
                } else {
                    self.ctx.sync_compute()?;
                }
                stats.commit_ms += t_cm.elapsed().as_secs_f64() * 1000.0;
            } else if nc_wide_suffix_defer_post_mtp_sync_1678_ir(
                self.wide_suffix_1678 && self.mtp_defer_sync,
                accepted_drafts as u64,
            ) {
                // Issue #1678: Native MTP `d = 0` already synced `(h_ptr, cur)` into `mtp_kv_pos`;
                // advance `mtp_kv_pos` by 1 and stage wide accepted rows `0..accepted_drafts` into
                // `#1349` batched MTP KV sync (`0` serial `B = 1` MTP launches!).
                mtp_kv_pos = (mtp_kv_pos + 1).min(self.max_ctx.saturating_sub(NC_MTP_MAX_B));
                self.mtp_kv_pos = mtp_kv_pos;
                let logical_pos = self.mtp_kv_pos + self.pending_mtp_toks.len();
                let cap = accepted_drafts.min(max_sync_pos.saturating_sub(logical_pos));
                if nc_cursor_has_more_1387_ir(0, cap as u64) {
                    if !nc_tekken_text_nonempty_1387_ir(self.pending_mtp_toks.len() as u64) {
                        self.pending_mtp_h_is_bf16 = use_normed_h;
                    }
                    let row_bytes = if use_normed_h { NC_DIM * 2 } else { NC_DIM * 4 };
                    let src_ptr = if use_normed_h {
                        self.prefill_h_norm_bf16.ptr
                    } else {
                        self.verify_ckpt.as_ref().unwrap().h_raw_batch.ptr
                    };
                    let bytes = cap * row_bytes;
                    let off = self.pending_mtp_h.len();
                    self.pending_mtp_h.resize(off + bytes, 0);
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuMemcpyDtoH_v2)(
                                self.pending_mtp_h[off..off + bytes].as_mut_ptr().cast(),
                                src_ptr,
                                bytes,
                            ),
                            "DtoH(defer_post_mtp_accepted_1678)",
                        )?;
                    }
                    self.pending_mtp_toks.extend_from_slice(&cands[1..=cap]);
                }
                if nc_mtp_needs_flush_1349_ir(
                    true,
                    self.pending_mtp_toks.len() as u64,
                    NC_MACRO_SUB_B as u64,
                ) {
                    let _ = self.flush_pending_mtp_kv()?;
                    mtp_kv_pos = self.mtp_kv_pos;
                } else {
                    self.ctx.sync_compute()?;
                }
                commit_unsynced = false;
                stats.commit_ms += t_cm.elapsed().as_secs_f64() * 1000.0;
            } else {
                // Sync MTP KV cache for accepted drafts `1..=accepted_drafts` using exact target hidden states!
                for j in 0..accepted_drafts.min(NC_PATTERN_VERIFY_MAX_B_RESIDENT_SSOT) {
                    let pos_j = mtp_kv_pos + 1 + j;
                    if !nc_cursor_has_more_1387_ir(pos_j as u64, max_sync_pos as u64) {
                        break;
                    }
                    let target_h = if use_normed_h {
                        self.prefill_h_norm_bf16.ptr + (j * NC_DIM * 2) as u64
                    } else {
                        self.verify_ckpt.as_ref().unwrap().h_raw_batch.ptr + (j * NC_DIM * 4) as u64
                    };
                    let _ = self.run_mtp_single_step(
                        target_h,
                        use_normed_h,
                        cands[j + 1],
                        pos_j,
                        false,
                    )?;
                }
                if used_chained_round {
                    // Issue #1421: keep each GPU-chained MTP round at strictly 1 stream sync!
                    // GDP replay + accepted-draft MTP KV sync stay ordered on `compute_stream`
                    // ahead of the next round (and drain cleanly on exit / null-stream D2H).
                    commit_unsynced = true;
                } else {
                    self.ctx.sync_compute()?;
                    commit_unsynced = false;
                }
                stats.commit_ms += t_cm.elapsed().as_secs_f64() * 1000.0;
                mtp_kv_pos = (mtp_kv_pos + accepted_drafts + 1)
                    .min(self.max_ctx.saturating_sub(NC_MTP_MAX_B));
                self.mtp_kv_pos = mtp_kv_pos;
            }

            // 5. Emit all accepted draft tokens + bonus target token
            let mut hit_stop = false;
            for &t in &cands[1..=accepted_drafts] {
                if !nc_cursor_has_more_1387_ir(emitted as u64, max_tokens as u64) {
                    break;
                }
                if stop_tokens.contains(&t) {
                    hit_stop = true;
                    break;
                }
                on_token(t);
                history.push(t);
                if nc_wide_suffix_pre_eligible_1678_ir(
                    self.wide_suffix_1678,
                    0,
                    NC_MACRO_SUB_B as u64,
                ) {
                    suffix_drafter.push(t);
                }
                emitted += 1;
                stats.total_tokens_emitted += 1;
            }
            if hit_stop {
                if commit_unsynced {
                    self.ctx.sync_compute()?;
                }
                return Ok((emitted, true, stats));
            }
            if nc_cursor_has_more_1387_ir(emitted as u64, max_tokens as u64) {
                if stop_tokens.contains(&bonus_tok) {
                    if commit_unsynced {
                        self.ctx.sync_compute()?;
                    }
                    return Ok((emitted, true, stats));
                }
                on_token(bonus_tok);
                history.push(bonus_tok);
                if nc_wide_suffix_pre_eligible_1678_ir(
                    self.wide_suffix_1678,
                    0,
                    NC_MACRO_SUB_B as u64,
                ) {
                    suffix_drafter.push(bonus_tok);
                }
                emitted += 1;
                stats.total_tokens_emitted += 1;
            }
            cur = bonus_tok;
            // Point MTP hidden seed to the exact committed row `accepted_row`!
            h_ptr = if use_normed_h {
                self.prefill_h_norm_bf16.ptr + (accepted_row * NC_DIM * 2) as u64
            } else {
                self.verify_ckpt.as_ref().unwrap().h_raw_batch.ptr
                    + (accepted_row * NC_DIM * 4) as u64
            };
            h_is_bf16 = use_normed_h;
        }
        if commit_unsynced {
            self.ctx.sync_compute()?;
        }
        Ok((emitted, false, stats))
    }

    /// Prefills `prompt_ids` AND populates the native 1-layer MTP DSA KV cache across
    /// `0..prompt_ids.len() - 1` so MTP drafts with full prompt attention context!
    pub fn prefill_tokens_with_mtp(&mut self, prompt_ids: &[u32]) -> Result<u32, String> {
        if !self.has_native_mtp() {
            return self.prefill_tokens(prompt_ids);
        }
        if !nc_tekken_text_nonempty_1387_ir(prompt_ids.len() as u64) {
            return Err("empty prompt".to_string());
        }
        // Issue #1282: skip all MTP history generation when the prompt length already
        // exceeds the Lean-proven speculation boundary (`ir_nc_mtp_bf16_past_2044_never_speculates_1282`).
        if !nc_mtp_can_speculate(prompt_ids.len(), self.max_ctx, self.kv_int8) {
            return self.prefill_tokens(prompt_ids);
        }
        let force_macro = std::env::var("LEANSONIC_NC_PREFILL_MACRO").is_ok();
        let disable_macro = matches!(
            std::env::var("LEANSONIC_NC_PREFILL_MACRO").as_deref(),
            Ok("0") | Ok("false")
        );
        if nc_prefill_use_macro_1387_ir(
            disable_macro,
            force_macro,
            prompt_ids.len() as u64,
            prompt_ids.len() as u64,
        ) {
            return self.prefill_macro_chunked(prompt_ids, true);
        }
        self.reset()?;
        self.prompt_history.extend_from_slice(prompt_ids);
        let use_normed_h = self.mtp.as_ref().is_some_and(|m| m.use_normed_h);
        let total = prompt_ids.len();
        let mut offset = 0usize;
        let chunk_cap = if self.is_offloaded() {
            (self.cache_slots_per_layer / NC_MOE_TOPK).clamp(NC_MTP_MAX_B, NC_PREFILL_CHUNK)
        } else {
            NC_PREFILL_CHUNK
        };
        while nc_cursor_has_more_1387_ir(offset as u64, total as u64) {
            let rem = total - offset;
            let max_fast = NC_DSA_TOPK_SSOT.saturating_sub(self.pos).min(chunk_cap);
            if nc_fast_prefill_chunk_eligible_1387_ir(rem as u64, max_fast as u64) {
                let take = rem.min(max_fast);
                let is_last = offset + take == total;
                let res =
                    self.prefill_chunk_batched(&prompt_ids[offset..offset + take], is_last)?;
                // Feed `(h[i], prompt[offset + i + 1])` into MTP DSA KV cache!
                for i in 0..take.min(NC_PREFILL_CHUNK_SSOT) {
                    let next_idx = offset + i + 1;
                    if nc_cursor_has_more_1387_ir(next_idx as u64, total as u64) {
                        let h_p = if use_normed_h {
                            self.prefill_h_norm_bf16.ptr + (i * NC_DIM * 2) as u64
                        } else {
                            self.prefill_h_raw_f32.ptr + (i * NC_DIM * 4) as u64
                        };
                        let _ = self.run_mtp_single_step(
                            h_p,
                            use_normed_h,
                            prompt_ids[next_idx],
                            offset + i,
                            false,
                        )?;
                        self.mtp_kv_pos = offset + i + 1;
                    }
                }
                offset += take;
                if nc_prefill_is_last_chunk_1387_ir(offset as u64, total as u64) {
                    return res.ok_or_else(|| "missing batched prefill first token".to_string());
                }
            } else {
                let is_last = nc_prefill_is_last_chunk_1387_ir((offset + 1) as u64, total as u64);
                let res = self.forward_token(prompt_ids[offset], is_last)?;
                if nc_cursor_has_more_1387_ir((offset + 1) as u64, total as u64) {
                    let h_p = if use_normed_h {
                        self.x_buf.ptr
                    } else {
                        self.last_h_raw_f32.ptr
                    };
                    let _ = self.run_mtp_single_step(
                        h_p,
                        use_normed_h,
                        prompt_ids[offset + 1],
                        offset,
                        false,
                    )?;
                    self.mtp_kv_pos = offset + 1;
                }
                offset += 1;
                if nc_prefill_is_last_chunk_1387_ir(offset as u64, total as u64) {
                    return res.ok_or_else(|| "missing prefill first token".to_string());
                }
            }
        }
        unreachable!()
    }

    pub fn prefill_tokens(&mut self, prompt_ids: &[u32]) -> Result<u32, String> {
        if !nc_tekken_text_nonempty_1387_ir(prompt_ids.len() as u64) {
            return Err("empty prompt".to_string());
        }
        let force_macro = std::env::var("LEANSONIC_NC_PREFILL_MACRO").is_ok();
        let disable_macro = matches!(
            std::env::var("LEANSONIC_NC_PREFILL_MACRO").as_deref(),
            Ok("0") | Ok("false")
        );
        if nc_prefill_use_macro_1387_ir(
            disable_macro,
            force_macro,
            prompt_ids.len() as u64,
            prompt_ids.len() as u64,
        ) {
            return self.prefill_macro_chunked(prompt_ids, false);
        }
        self.reset()?;
        self.prompt_history.extend_from_slice(prompt_ids);
        let total = prompt_ids.len();
        let mut offset = 0usize;
        let chunk_cap = if self.is_offloaded() {
            (self.cache_slots_per_layer / NC_MOE_TOPK).clamp(NC_MTP_MAX_B, NC_PREFILL_CHUNK)
        } else {
            NC_PREFILL_CHUNK
        };
        while nc_cursor_has_more_1387_ir(offset as u64, total as u64) {
            let rem = total - offset;
            // Use fast cuBLASLt BF16 Tensor Core + register-resident GDP chunked prefill while `pos + chunk <= 2048`.
            let max_fast = NC_DSA_TOPK_SSOT.saturating_sub(self.pos).min(chunk_cap);
            if nc_fast_prefill_chunk_eligible_1387_ir(rem as u64, max_fast as u64) {
                let take = rem.min(max_fast);
                let is_last =
                    nc_prefill_is_last_chunk_1387_ir((offset + take) as u64, total as u64);
                let res =
                    self.prefill_chunk_batched(&prompt_ids[offset..offset + take], is_last)?;
                offset += take;
                if nc_prefill_is_last_chunk_1387_ir(offset as u64, total as u64) {
                    return res.ok_or_else(|| "missing batched prefill first token".to_string());
                }
            } else {
                let is_last = nc_prefill_is_last_chunk_1387_ir((offset + 1) as u64, total as u64);
                let res = self.forward_token(prompt_ids[offset], is_last)?;
                offset += 1;
                if nc_prefill_is_last_chunk_1387_ir(offset as u64, total as u64) {
                    return res.ok_or_else(|| "missing prefill first token".to_string());
                }
            }
        }
        unreachable!()
    }

    pub fn decode_streaming<F>(
        &mut self,
        first_tok: u32,
        max_tokens: usize,
        stop_tokens: &[u32],
        cancel: &AtomicBool,
        on_token: F,
    ) -> Result<(usize, bool), String>
    where
        F: FnMut(u32),
    {
        self.decode_streaming_with_filter_1685(
            first_tok,
            max_tokens,
            stop_tokens,
            cancel,
            None,
            on_token,
        )
    }

    /// Issue `#1685`: Solo CUDA Graph streaming decode with optional lazy single-row `ScriptGuard`
    /// validator (`0 B` D2H on unhit tokens; updates `out_tok_dev` only on disallowed hits).
    #[allow(clippy::type_complexity)]
    pub fn decode_streaming_with_filter_1685<F>(
        &mut self,
        first_tok: u32,
        max_tokens: usize,
        stop_tokens: &[u32],
        cancel: &AtomicBool,
        mut row_filter: Option<
            &mut dyn FnMut(&mut NemoChonkGpuEngine, Option<usize>, u32) -> Result<u32, String>,
        >,
        mut on_token: F,
    ) -> Result<(usize, bool), String>
    where
        F: FnMut(u32),
    {
        if !nc_cursor_has_more_1387_ir(0, max_tokens as u64) {
            return Ok((0, false));
        }
        let first_tok = if let Some(rf) = row_filter.as_deref_mut() {
            rf(self, None, first_tok)?
        } else {
            first_tok
        };
        // Issue `#1568`: For `max_tokens == 1`, emit `first_tok` and exit cleanly BEFORE touching
        // `d_pos_dev`/`out_tok_dev` or launching any forward pass, keeping live GPU GDP intact.
        if !nc_cursor_has_more_1387_ir(1, max_tokens as u64) {
            if cancel.load(Ordering::Relaxed) {
                return Ok((0, false));
            }
            if stop_tokens.contains(&first_tok) {
                return Ok((0, true));
            }
            on_token(first_tok);
            return Ok((1, false));
        }
        // Seed device `d_pos_dev` and `out_tok_dev` ONCE before entering CUDA Graph decode loop.
        let mut graph_synced = false;
        if nc_decode_graph_eligible_1387_ir(self.use_graph, true, self.pos as u64) {
            self.d_pos_dev
                .copy_from_host_bytes_fenced(&(self.pos as i32).to_le_bytes())?;
            self.out_tok_dev
                .copy_from_host_bytes_fenced(&first_tok.to_le_bytes())?;
            if self.decode_graph.is_none() {
                let graph = CapturedGraphExec::capture(&self.ctx, |stream| {
                    self.record_single_token_on_stream(
                        stream,
                        true,
                        0,
                        0,
                        NcOutputProjMode::GreedyIdOnly,
                    )
                    .map(|_| ())
                })?;
                self.decode_graph = Some(graph);
            }
            graph_synced = true;
        }

        let mut cur = first_tok;
        let mut emitted = 0usize;
        for step in 0..max_tokens {
            if cancel.load(Ordering::Relaxed) {
                return Ok((emitted, false));
            }
            if stop_tokens.contains(&cur) {
                return Ok((emitted, true));
            }
            on_token(cur);
            emitted += 1;
            if !nc_cursor_has_more_1387_ir((step + 1) as u64, max_tokens as u64) {
                break;
            }
            if nc_decode_graph_eligible_1387_ir(self.use_graph, graph_synced, self.pos as u64) {
                if !nc_decode_pos_valid_1387_ir(self.pos as u64, self.max_ctx as u64) {
                    return Err(format!(
                        "context length {} exceeded max_ctx {}",
                        self.pos, self.max_ctx
                    ));
                }
                self.bump_gpu_state_gen();
                self.decode_graph.as_ref().unwrap().replay()?;
                self.ctx.sync_compute()?;
                self.pos += 1;
                let graph_used_ch = nc_cert_head_single_token_eligible_1398_ir(
                    !self.is_offloaded(),
                    self.cert_head_enabled,
                    NcOutputProjMode::GreedyIdOnly.to_u64(),
                    true,
                    self.cert_head_non_graph_enabled,
                );
                self.logits_valid = nc_logits_valid_after_single_step_1398_ir(
                    NcOutputProjMode::GreedyIdOnly.to_u64(),
                    graph_used_ch,
                );
                if graph_used_ch {
                    self.diag_graph_cert_head_steps += 1;
                } else {
                    self.diag_full_vocab_steps += 1;
                }
                let mut out_bytes = [0u8; 4];
                self.out_tok_dev.copy_to_host_bytes(&mut out_bytes)?;
                let raw_cur = u32::from_le_bytes(out_bytes);
                cur = if let Some(rf) = row_filter.as_deref_mut() {
                    let chosen = rf(self, None, raw_cur)?;
                    if chosen != raw_cur {
                        self.out_tok_dev
                            .copy_from_host_bytes_fenced(&chosen.to_le_bytes())?;
                    }
                    chosen
                } else {
                    raw_cur
                };
            } else {
                // Issue #1303: Step-boundary-only live OS free-VRAM Elastic VMM check (`0-ULP` invariant).
                let _ = self.poll_elastic_vram_step_boundary()?;
                let raw_cur = self.forward_token_greedy_id_only(cur)?;
                cur = if let Some(rf) = row_filter.as_deref_mut() {
                    rf(self, None, raw_cur)?
                } else {
                    raw_cur
                };
            }
        }
        Ok((emitted, false))
    }
}
