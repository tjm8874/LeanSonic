//! Qwen3.8 GPU single-token decode, loop LoRA, and CUDA graph execution.

use super::*;

impl Qwen38GpuEngine {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_loop_lora_add(
        &self,
        stream: CUstream,
        lora: &crate::loop_adapter::q38::LoopLoraGpu,
        mut x: CUdeviceptr,
        mut in_stride: i32,
        mut y_io: CUdeviceptr,
        mut out_stride: i32,
        mut out_offset: i32,
        b_count: usize,
        mut row_scale: CUdeviceptr,
        mut row_scale_stride: i32,
        mut row_scale_off: i32,
    ) -> Result<(), String> {
        let f = self
            .fns
            .loop_fns
            .ok_or("qwen38 loop adapter kernels not loaded in module")?;
        let adapter = self
            .loop_adapter
            .as_ref()
            .ok_or("loop adapter not loaded")?;
        let b_u32 = b_count as u32;
        let mut mat_a = lora.lora_a.ptr;
        let mut mid = adapter.d_mid128.ptr;
        let mut in_dim: i32 = lora.in_dim as i32;
        let mut rank: i32 = crate::loop_adapter::q38::Q38_LOOP_LORA_RANK as i32;
        let mut p_a = kargs![x, mat_a, mid, in_dim, in_stride, rank];
        self.launch_kern(
            stream,
            f.lowrank_a,
            (rank as u32, b_u32),
            256,
            &mut p_a,
            "q38_loop_lora_a_f32",
        )?;

        let mut scale_r = lora.scale_r.ptr;
        let mut mat_b = lora.lora_b.ptr;
        let mut out_dim: i32 = lora.out_dim as i32;
        let mut p_b = kargs![
            mid,
            scale_r,
            mat_b,
            y_io,
            out_dim,
            out_stride,
            out_offset,
            row_scale,
            row_scale_stride,
            row_scale_off
        ];
        self.launch_kern(
            stream,
            f.lora_b_add,
            ((lora.out_dim as u32).div_ceil(256), b_u32),
            256,
            &mut p_b,
            "q38_loop_lora_b_add_f32",
        )
    }

    pub(crate) fn launch_loop_gdn_in_loras(
        &self,
        stream: CUstream,
        loras: &crate::loop_adapter::q38::LoopLayerLorasGpu,
        x_mixed: CUdeviceptr,
        gdn_in: CUdeviceptr,
        b_count: usize,
    ) -> Result<(), String> {
        if let Some(l) = &loras.gdn_in_qkv {
            self.launch_loop_lora_add(
                stream,
                l,
                x_mixed,
                Q38_D as i32,
                gdn_in,
                16_480,
                0,
                b_count,
                0,
                0,
                0,
            )?;
        }
        if let Some(l) = &loras.gdn_in_z {
            self.launch_loop_lora_add(
                stream,
                l,
                x_mixed,
                Q38_D as i32,
                gdn_in,
                16_480,
                10_240,
                b_count,
                0,
                0,
                0,
            )?;
        }
        if let Some(l) = &loras.gdn_in_b {
            self.launch_loop_lora_add(
                stream,
                l,
                x_mixed,
                Q38_D as i32,
                gdn_in,
                16_480,
                16_384,
                b_count,
                0,
                0,
                0,
            )?;
        }
        if let Some(l) = &loras.gdn_in_a {
            self.launch_loop_lora_add(
                stream,
                l,
                x_mixed,
                Q38_D as i32,
                gdn_in,
                16_480,
                16_432,
                b_count,
                0,
                0,
                0,
            )?;
        }
        Ok(())
    }

    pub(crate) fn launch_loop_qsa_in_loras(
        &self,
        stream: CUstream,
        loras: &crate::loop_adapter::q38::LoopLayerLorasGpu,
        x_mixed: CUdeviceptr,
        qsa_proj: CUdeviceptr,
        b_count: usize,
    ) -> Result<(), String> {
        if let Some(l) = &loras.qsa_q {
            self.launch_loop_lora_add(
                stream,
                l,
                x_mixed,
                Q38_D as i32,
                qsa_proj,
                13_952,
                0,
                b_count,
                0,
                0,
                0,
            )?;
        }
        if let Some(l) = &loras.qsa_k {
            self.launch_loop_lora_add(
                stream,
                l,
                x_mixed,
                Q38_D as i32,
                qsa_proj,
                13_952,
                12_288,
                b_count,
                0,
                0,
                0,
            )?;
        }
        if let Some(l) = &loras.qsa_v {
            self.launch_loop_lora_add(
                stream,
                l,
                x_mixed,
                Q38_D as i32,
                qsa_proj,
                13_952,
                12_800,
                b_count,
                0,
                0,
                0,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_loop_sh_swiglu(
        &self,
        stream: CUstream,
        mut sh_gu: CUdeviceptr,
        mut sh_act: CUdeviceptr,
        mut swts: CUdeviceptr,
        mut act_stride: i32,
        mut act_off: i32,
        b_count: usize,
    ) -> Result<(), String> {
        let f = self
            .fns
            .loop_fns
            .ok_or("qwen38 loop adapter kernels not loaded in module")?;
        let mut p = kargs![sh_gu, sh_act, swts, act_stride, act_off];
        self.launch_kern(
            stream,
            f.sh_swiglu,
            (3, b_count as u32),
            256,
            &mut p,
            "q38_loop_sh_swiglu_f32",
        )
    }

    /// Benchmark-only helper (`LEANSONIC_BENCH_DECODE_AT=<pos>`): moves decode position to `pos`
    /// after ensuring QSA KV buffers cover `pos + 256`.
    pub fn bench_jump_position(&mut self, pos: usize) -> Result<(), String> {
        let target_cap = if crate::generated_low_ir::q38_decode_pos_fits_ir(
            pos as u64,
            256,
            self.max_ctx as u64,
        ) {
            pos + 256
        } else {
            self.max_ctx
        };
        self.ensure_kv_capacity(target_cap)?;
        self.host_pos = pos;
        let pos_i32 = pos as i32;
        self.d_pos
            .copy_from_host_bytes_fenced(&pos_i32.to_le_bytes())
    }

    // ------------------------------------------------------------------------
    // MTP Speculative Drafter Integration Hooks (`Track 3`, `#248`)
    // ------------------------------------------------------------------------

    /// Shared CUDA context handle (`compute_stream`, `h2d_stream`, driver API).
    #[inline]
    pub fn cuda_ctx(&self) -> &Arc<CudaContextHandle> {
        &self.ctx
    }

    /// Loaded `qwen38_sm120a` CUDA module handle so `qwen38_mtp` can resolve shared kernels.
    #[inline]
    pub fn cuda_module(&self) -> CUmodule {
        self.fns._module
    }

    #[inline]
    pub fn pdl_enabled(&self) -> bool {
        self.pdl
    }

    /// Device pointer to `[4, 2560]` FP32 Hyper-Connection state right after Layer 47
    /// (before `final_hc`), ready for `language_model.mtp` fusion!
    #[inline]
    pub fn hc_state_ptr(&self) -> CUdeviceptr {
        self.d_hc.ptr
    }

    /// Device pointer to row `row_idx` (`0 <= row_idx < Q38_MAX_BATCH`) of the batched
    /// `[B, 4, 2560]` HC state produced by `forward_verify_tokens`.
    #[inline]
    pub fn hc_batch_row_ptr(&self, row_idx: usize) -> Option<CUdeviceptr> {
        self.batch_bufs
            .as_ref()
            .map(|b| b.d_b_hc.ptr + ((row_idx * Q38_HC_D * 4) as u64))
    }

    /// Copies row `row_idx` of `d_b_hc` into `self.d_hc` so subsequent `hc_state_ptr()` / decode
    /// steps observe the exact accepted speculative token's `[4, 2560]` HC hidden state.
    pub fn copy_batch_hc_row_to_main(&mut self, row_idx: usize) -> Result<(), String> {
        let Some(src) = self.hc_batch_row_ptr(row_idx) else {
            return Err("batch_bufs not initialized".into());
        };
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                    self.d_hc.ptr,
                    src,
                    Q38_HC_D * 4,
                    self.ctx.compute_stream,
                ),
                "DtoD(copy_batch_hc_row_to_main)",
            )
        }
    }

    /// Embedding planes. A zero bias denotes signed Q8 codes and group-32 BF16 scales.
    #[inline]
    pub fn embed_ptrs(&self) -> (CUdeviceptr, CUdeviceptr, CUdeviceptr) {
        (
            self.embed.w.dev_ptr,
            self.embed.sc.dev_ptr,
            self.embed.bias_ptr(),
        )
    }

    /// Head planes and shape. A zero bias denotes signed Q8 codes and group-32 BF16 scales.
    #[inline]
    pub fn lm_head_ptrs(&self) -> (CUdeviceptr, CUdeviceptr, CUdeviceptr, i32, i32) {
        let (w, sc, bi) = self.lm_head.planes();
        (w, sc, bi, Q38_VOCAB as i32, Q38_D as i32)
    }

    #[inline]
    pub fn current_pos(&self) -> usize {
        self.host_pos
    }

    #[inline]
    pub fn ple_tail_state(&self) -> (i64, i64) {
        (self.ple_prev2, self.ple_prev1)
    }

    pub(crate) fn pin_full_expert_layer(&mut self, index: usize) -> Result<(), String> {
        let tier = &mut self.layers[index].switch_mlp;
        let SwitchMlpTier::Vram { buf, z24 } = tier else {
            return Err(format!("expert layer {index} is not fully resident"));
        };
        let pinned = PinnedHostBuf::alloc_uninit(&self.ctx, buf.byte_len)?;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoH_v2)(pinned.host_ptr.cast(), buf.ptr, buf.byte_len),
                "DtoH(demote full expert layer)",
            )?;
        }
        if z24.is_some() {
            self.hot_resident_experts -= Q38_EXP;
        }
        *tier = SwitchMlpTier::HostPinned {
            buf: pinned,
            z24: *z24,
        };
        self.resident_expert_layers -= 1;
        self.pinned_expert_layers += 1;
        Ok(())
    }

    /// Frees ~`1,425 MiB` of GDDR7 VRAM by demoting one trailing `Vram` expert slab to `HostPinned`,
    /// making room for `language_model.mtp`'s 1-layer MoE slab on `RTX PRO 5000 72GB`.
    pub fn demote_one_expert_layer_for_drafter(&mut self) -> Result<bool, String> {
        self.ctx.bind_current()?;
        self.ctx.sync_compute()?;
        self.ctx.sync_h2d()?;
        let Some(demote_idx) = self
            .layers
            .iter()
            .rposition(|ly| matches!(ly.switch_mlp, SwitchMlpTier::Vram { .. }))
        else {
            return Ok(false);
        };
        let saved_pos = self.host_pos;
        let saved_p1 = self.ple_prev1;
        let saved_p2 = self.ple_prev2;
        self.decode_graph = None;
        self.prefill_graph = None;

        self.pin_full_expert_layer(demote_idx)?;
        if self.enable_cuda_graph
            && self.compact_expert_layers == 0
            && !self.hybrid_decode_b1_enabled()
        {
            self.decode_graph = Some(CapturedGraphExec::capture(&self.ctx, |stream| {
                self.enqueue_all_48_layers(stream, true, false)
            })?);
            self.prefill_graph = Some(CapturedGraphExec::capture(&self.ctx, |stream| {
                self.enqueue_all_48_layers(stream, false, false)
            })?);
            self.host_pos = saved_pos;
            self.ple_prev1 = saved_p1;
            self.ple_prev2 = saved_p2;
        }
        Ok(true)
    }

    pub fn alloc_recurrent_snapshot(&self) -> Result<Qwen38RecurrentSnapshot, String> {
        let ple_hist9 = DeviceBuf::alloc_zeroed(&self.ctx, 9 * Q38_HC_D * 4)?;
        let mut gdn_conv_hists = Vec::with_capacity(36);
        let mut gdn_states = Vec::with_capacity(36);
        for l in &self.layers {
            if let AttentionBranchGpu::Gdn {
                conv_hist3,
                state_f32,
                ..
            } = &l.attn
            {
                gdn_conv_hists.push(DeviceBuf::alloc_zeroed(&self.ctx, conv_hist3.byte_len)?);
                gdn_states.push(DeviceBuf::alloc_zeroed(&self.ctx, state_f32.byte_len)?);
            }
        }
        Ok(Qwen38RecurrentSnapshot {
            ple_hist9,
            gdn_conv_hists,
            gdn_states,
            saved_pos: 0,
            saved_prev2: Q38_PLE_EOS_ID,
            saved_prev1: Q38_PLE_EOS_ID,
        })
    }

    pub fn snapshot_recurrent_state(
        &self,
        snap: &mut Qwen38RecurrentSnapshot,
    ) -> Result<(), String> {
        snap.saved_pos = self.host_pos;
        snap.saved_prev2 = self.ple_prev2;
        snap.saved_prev1 = self.ple_prev1;
        let stream = self.ctx.compute_stream;
        let mut gdn_idx = 0usize;
        unsafe {
            for l in &self.layers {
                if let Some(ple) = &l.ple {
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                            snap.ple_hist9.ptr,
                            ple.hist9.ptr,
                            ple.hist9.byte_len,
                            stream,
                        ),
                        "DtoD(snapshot ple.hist9)",
                    )?;
                }
                if let AttentionBranchGpu::Gdn {
                    conv_hist3,
                    state_f32,
                    ..
                } = &l.attn
                {
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                            snap.gdn_conv_hists[gdn_idx].ptr,
                            conv_hist3.ptr,
                            conv_hist3.byte_len,
                            stream,
                        ),
                        "DtoD(snapshot gdn.conv_hist3)",
                    )?;
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                            snap.gdn_states[gdn_idx].ptr,
                            state_f32.ptr,
                            state_f32.byte_len,
                            stream,
                        ),
                        "DtoD(snapshot gdn.state_f32)",
                    )?;
                    gdn_idx += 1;
                }
            }
        }
        Ok(())
    }

    pub fn restore_recurrent_state(
        &mut self,
        snap: &Qwen38RecurrentSnapshot,
    ) -> Result<(), String> {
        self.host_pos = snap.saved_pos;
        self.ple_prev2 = snap.saved_prev2;
        self.ple_prev1 = snap.saved_prev1;
        let pos_i32 = snap.saved_pos as i32;
        let stream = self.ctx.compute_stream;
        let mut gdn_idx = 0usize;
        unsafe {
            for l in &self.layers {
                if let Some(ple) = &l.ple {
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                            ple.hist9.ptr,
                            snap.ple_hist9.ptr,
                            ple.hist9.byte_len,
                            stream,
                        ),
                        "DtoD(restore ple.hist9)",
                    )?;
                }
                if let AttentionBranchGpu::Gdn {
                    conv_hist3,
                    state_f32,
                    ..
                } = &l.attn
                {
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                            conv_hist3.ptr,
                            snap.gdn_conv_hists[gdn_idx].ptr,
                            conv_hist3.byte_len,
                            stream,
                        ),
                        "DtoD(restore gdn.conv_hist3)",
                    )?;
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                            state_f32.ptr,
                            snap.gdn_states[gdn_idx].ptr,
                            state_f32.byte_len,
                            stream,
                        ),
                        "DtoD(restore gdn.state_f32)",
                    )?;
                    gdn_idx += 1;
                }
            }
        }
        self.d_pos
            .copy_from_host_bytes_fenced(&pos_i32.to_le_bytes())
    }

    /// Issue `#1353`: Host-RAM snapshot (`+0 B` VRAM) of Qwen3.8 PLE + 36-layer GDN recurrent state
    /// so `C=1` multi-turn serving can rewind on conversation branching or shared-system-prompt hits
    /// without resetting to position 0 (`0-ULP`).
    pub fn snapshot_recurrent_state_host(
        &self,
        prefix_tokens: &[u32],
    ) -> Result<Qwen38HostRecurrentSnapshot, String> {
        self.ctx.sync_compute()?;
        let mut ple_hist9: Option<Vec<u8>> = None;
        let mut gdn_conv_hists = Vec::with_capacity(36);
        let mut gdn_states = Vec::with_capacity(36);
        for l in &self.layers {
            if let Some(ple) = &l.ple {
                let mut v = vec![0u8; ple.hist9.byte_len];
                ple.hist9.copy_to_host_bytes(&mut v)?;
                ple_hist9 = Some(v);
            }
            if let AttentionBranchGpu::Gdn {
                conv_hist3,
                state_f32,
                ..
            } = &l.attn
            {
                let mut ch = vec![0u8; conv_hist3.byte_len];
                conv_hist3.copy_to_host_bytes(&mut ch)?;
                gdn_conv_hists.push(ch);
                let mut st = vec![0u8; state_f32.byte_len];
                state_f32.copy_to_host_bytes(&mut st)?;
                gdn_states.push(st);
            }
        }
        Ok(Qwen38HostRecurrentSnapshot {
            tokens: prefix_tokens.to_vec(),
            ple_hist9,
            gdn_conv_hists,
            gdn_states,
            saved_pos: self.host_pos,
            saved_prev2: self.ple_prev2,
            saved_prev1: self.ple_prev1,
        })
    }

    /// Issue `#1353`: Restore host-RAM recurrent snapshot (`+0 B` VRAM) into active PLE/GDN buffers
    /// while retaining all 12-layer QSA KV entries `0..snap.saved_pos` in VRAM (`0-ULP`).
    pub fn restore_recurrent_state_host(
        &mut self,
        snap: &Qwen38HostRecurrentSnapshot,
    ) -> Result<(), String> {
        self.host_pos = snap.saved_pos;
        self.ple_prev2 = snap.saved_prev2;
        self.ple_prev1 = snap.saved_prev1;
        let pos_i32 = snap.saved_pos as i32;
        let mut gdn_idx = 0usize;
        for l in &self.layers {
            if let Some(ple) = &l.ple {
                if let Some(ref bytes) = snap.ple_hist9 {
                    ple.hist9.copy_from_host_bytes_fenced(bytes)?;
                }
            }
            if let AttentionBranchGpu::Gdn {
                conv_hist3,
                state_f32,
                ..
            } = &l.attn
            {
                conv_hist3.copy_from_host_bytes_fenced(&snap.gdn_conv_hists[gdn_idx])?;
                state_f32.copy_from_host_bytes_fenced(&snap.gdn_states[gdn_idx])?;
                gdn_idx += 1;
            }
        }
        self.d_pos
            .copy_from_host_bytes_fenced(&pos_i32.to_le_bytes())?;
        self.ctx.sync_compute()
    }

    pub(crate) fn ensure_batch_buffers(&mut self) -> Result<(), String> {
        let mask_stride = (self.kv_cap / 4) + 16;
        if self
            .batch_bufs
            .as_ref()
            .is_none_or(|bb| bb.mask_stride < mask_stride)
        {
            self.verify_graphs = core::array::from_fn(|_| None);
            self.verify_graphs_p1 = core::array::from_fn(|_| None);
            self.batch_bufs = Some(Qwen38BatchBuffers::alloc(
                &self.ctx,
                mask_stride,
                Q38_MAX_BATCH,
            )?);
        }
        Ok(())
    }

    /// Attaches or resizes the optional DMTP target-layer tap hook (`#845`), invalidating
    /// `verify_graphs` whenever the tap device pointer changes so future captures include taps.
    pub fn attach_dmtp_tap_hook(
        &mut self,
        fn_tap: CUfunction,
        cap_rows: usize,
    ) -> Result<(), String> {
        let cap_rows = cap_rows.max(Q38_MAX_VERIFY_BATCH);
        if let Some(ref mut hook) = self.dmtp_taps {
            if hook.cap_rows == cap_rows && hook.fn_tap == fn_tap {
                hook.enabled = true;
                hook.prefill_skip = 0;
                hook.prefill_take = None;
                return Ok(());
            }
        }
        self.ctx.bind_current()?;
        self.ctx.sync_compute()?;
        self.verify_graphs = core::array::from_fn(|_| None);
        self.verify_graphs_p1 = core::array::from_fn(|_| None);
        let bytes =
            cap_rows * super::dmtp_drafter::Q38_DMTP_TAPS * super::dmtp_drafter::Q38_DMTP_D * 4;
        let d_taps = DeviceBuf::alloc_zeroed(&self.ctx, bytes)?;
        self.dmtp_taps = Some(Q38DmtpTapHook {
            fn_tap,
            d_taps,
            cap_rows,
            enabled: true,
            prefill_skip: 0,
            prefill_take: None,
        });
        Ok(())
    }

    pub fn set_dmtp_tap_capture_enabled(&mut self, enabled: bool) {
        if let Some(ref mut hook) = self.dmtp_taps {
            hook.enabled = enabled;
            if enabled {
                hook.prefill_skip = 0;
                hook.prefill_take = None;
            }
        }
    }

    /// Sets an explicit `[skip, skip + take)` row window for DMTP tap capture during prefill
    /// (`#901`). Pass `(0, None)` to restore full `[0, b_count)` verify capture.
    pub fn set_dmtp_tap_capture_range(&mut self, skip: usize, take: Option<usize>) {
        if let Some(ref mut hook) = self.dmtp_taps {
            hook.prefill_skip = skip;
            hook.prefill_take = take;
            hook.enabled = take.is_none_or(|t| t > 0);
        }
    }

    pub fn dmtp_tap_buf_bytes(&self) -> usize {
        self.dmtp_taps.as_ref().map_or(0, |h| h.d_taps.byte_len)
    }

    #[inline]
    pub fn verify_graph_capture_gen(&self) -> u64 {
        self.verify_graph_capture_gen
    }

    pub fn clear_dmtp_tap_hook(&mut self) {
        if self.dmtp_taps.is_some() {
            let _ = self.ctx.sync_compute();
            self.verify_graphs = core::array::from_fn(|_| None);
            self.verify_graphs_p1 = core::array::from_fn(|_| None);
            self.dmtp_taps = None;
        }
    }

    pub fn dmtp_tap_buf_ptr(&self) -> Option<CUdeviceptr> {
        self.dmtp_taps.as_ref().map(|h| h.d_taps.ptr)
    }

    pub(crate) fn ensure_verify_row_ckpt(&mut self, needed_rows: usize) -> Result<(), String> {
        if needed_rows == 0 {
            return Ok(());
        }
        let target_rows = if self.replay_ssm {
            needed_rows.max(Q38_MAX_VERIFY_BATCH)
        } else {
            needed_rows.max(Q38_MAX_VERIFY_BATCH - 1)
        };
        let cur_cap = self.verify_ckpt.as_ref().map(|c| c.cap_rows).unwrap_or(0);
        let snap_matches = self
            .verify_ckpt
            .as_ref()
            .is_some_and(|c| c.gdn_state_snap.is_empty() == self.replay_ssm);
        if cur_cap >= target_rows && snap_matches {
            return Ok(());
        }
        self.ctx.sync_compute()?;
        if self.ssm_parity != 0 {
            self.ssm_parity = 0;
            self.decode_graph = None;
            self.prefill_graph = None;
        }
        self.verify_ckpt = None;
        self.verify_graphs = core::array::from_fn(|_| None);
        self.verify_graphs_p1 = core::array::from_fn(|_| None);
        let ple_hist9_rows = VerifyCkptSlab::alloc(&self.ctx, target_rows * 9 * Q38_HC_D * 4)?;
        let mut gdn_conv_rows = Vec::with_capacity(48);
        let mut gdn_state_snap = Vec::with_capacity(if self.replay_ssm { 0 } else { 48 });
        let mut gdn_replay_rows = Vec::with_capacity(48);
        let replay_row_bytes = GDN_VERIFY_REPLAY_FLOATS * 4;
        for l in &self.layers {
            if let AttentionBranchGpu::Gdn {
                conv_hist3,
                state_f32,
                ..
            } = &l.attn
            {
                gdn_conv_rows.push(VerifyCkptSlab::alloc(
                    &self.ctx,
                    target_rows * conv_hist3.byte_len,
                )?);
                if !self.replay_ssm {
                    gdn_state_snap.push(VerifyCkptSlab::alloc(&self.ctx, state_f32.byte_len)?);
                }
                gdn_replay_rows.push(VerifyCkptSlab::alloc(
                    &self.ctx,
                    target_rows * replay_row_bytes,
                )?);
            }
        }
        if let Some(ref adapter) = self.loop_adapter {
            for g in adapter.pass1_gdn.iter().flatten() {
                gdn_conv_rows.push(VerifyCkptSlab::alloc(
                    &self.ctx,
                    target_rows * g.conv_hist3.byte_len,
                )?);
                if !self.replay_ssm {
                    gdn_state_snap.push(VerifyCkptSlab::alloc(&self.ctx, g.state_f32.byte_len)?);
                }
                gdn_replay_rows.push(VerifyCkptSlab::alloc(
                    &self.ctx,
                    target_rows * replay_row_bytes,
                )?);
            }
        }
        self.verify_ckpt = Some(Qwen38VerifyRowCkpt {
            cap_rows: target_rows,
            ple_hist9_rows,
            gdn_conv_rows,
            gdn_state_snap,
            gdn_replay_rows,
            last_pos0: 0,
            last_b_count: 0,
            ple_tails_after_row: [(Q38_PLE_EOS_ID, Q38_PLE_EOS_ID); Q38_MAX_VERIFY_BATCH],
        });
        Ok(())
    }

    /// Commits or rolls back the engine after `forward_verify_tokens(&cand)` (`B = cand.len()`, `0 <= accepted_row < B`):
    /// - Sets `self.d_hc` to `d_b_hc[accepted_row]` (`[4, 2560]` HC state right after `cand[accepted_row]`).
    /// - If `accepted_row + 1 == B` (all draft tokens accepted), recurrent states & `host_pos` are already at `pos0 + B` (`< 5 µs`!).
    /// - If `accepted_row + 1 < B`, restores `ple.hist9`, `36` GDN `conv_hist3`, restores `state_f32` at `pos0` from the
    ///   single `113 MiB` snapshot, and replays `accepted_row + 1` compact `(k_conv, v_conv, b_raw, a_raw)` steps (`0 ULP`!).
    #[inline]
    pub(crate) fn dualslot_ssm_active(&self) -> bool {
        self.dualslot_ssm
            && !self.replay_ssm
            && self.fns.gdn_wy.and_then(|g| g.step_dualslot_r32).is_some()
            && self.verify_ckpt.as_ref().is_some_and(|c| {
                !c.gdn_state_snap.is_empty()
                    && c.gdn_state_snap
                        .iter()
                        .all(|s| matches!(s, VerifyCkptSlab::Vram(_)))
            })
    }

    pub(crate) fn swap_gdn_states_with_alt(&mut self) {
        let Some(ckpt) = self.verify_ckpt.as_mut() else {
            return;
        };
        let mut gdn_idx = 0usize;
        for l in &mut self.layers {
            if let AttentionBranchGpu::Gdn { state_f32, .. } = &mut l.attn {
                if let Some(VerifyCkptSlab::Vram(alt)) = ckpt.gdn_state_snap.get_mut(gdn_idx) {
                    core::mem::swap(state_f32, alt);
                }
                gdn_idx += 1;
            }
        }
        if let Some(ref mut adapter) = self.loop_adapter {
            for p1g in adapter.pass1_gdn.iter_mut().flatten() {
                if let Some(VerifyCkptSlab::Vram(alt)) = ckpt.gdn_state_snap.get_mut(gdn_idx) {
                    core::mem::swap(&mut p1g.state_f32, alt);
                }
                gdn_idx += 1;
            }
        }
        self.ssm_parity ^= 1;
    }

    pub fn commit_or_rollback_verify_row(&mut self, accepted_row: usize) -> Result<(), String> {
        self.ctx.bind_current()?;
        self.copy_batch_hc_row_to_main(accepted_row)?;
        let dualslot = self.dualslot_ssm_active();
        let Some(ckpt) = self.verify_ckpt.as_ref() else {
            return Ok(());
        };
        if ckpt.last_b_count == 0 {
            return Err("commit_or_rollback_verify_row called before forward_verify_tokens".into());
        }
        if accepted_row >= ckpt.last_b_count {
            return Err(format!(
                "accepted_row {accepted_row} out of range for verify batch {}",
                ckpt.last_b_count
            ));
        }
        let full_accept = accepted_row + 1 == ckpt.last_b_count;
        if ckpt.last_b_count < 2 {
            return Ok(());
        }
        if dualslot {
            let action = crate::generated_low_ir::nc_gdp_rollback_action_1270_ir(
                accepted_row as u64,
                ckpt.last_b_count as u64,
                true,
            );
            if action == 2 {
                return Ok(());
            }
            if action == 0 {
                // O(1) DualSlot pointer swap: 0 B DtoD copy, 0 replay launches!
                self.swap_gdn_states_with_alt();
                return Ok(());
            }
        } else if full_accept && (!self.replay_ssm || ckpt.last_b_count < 2) {
            return Ok(());
        }
        let Some(ckpt) = self.verify_ckpt.as_ref() else {
            return Ok(());
        };

        let new_pos = ckpt.last_pos0 + accepted_row + 1;
        let (p2, p1) = ckpt.ple_tails_after_row[accepted_row];
        let stream = self.ctx.compute_stream;
        let ple_row_bytes = 9 * Q38_HC_D * 4;
        let mut replay_steps = (accepted_row + 1) as i32;
        let gk = self
            .fns
            .gdn_wy
            .ok_or("q38_gdn_replay_state_r32 kernel required for compact verify rollback")?;
        let mut gdn_idx = 0usize;
        for l in &self.layers {
            if !full_accept {
                if let Some(ple) = &l.ple {
                    unsafe {
                        ckpt.ple_hist9_rows.copy_row_to_dev_async(
                            &self.ctx,
                            ple.hist9.ptr,
                            accepted_row,
                            ple_row_bytes,
                            stream,
                            "rollback verify ple.hist9",
                        )?;
                    }
                }
            }
            if let AttentionBranchGpu::Gdn {
                a_log,
                dt_bias,
                conv_hist3,
                state_f32,
                ..
            } = &l.attn
            {
                let c_bytes = conv_hist3.byte_len;
                let s_bytes = state_f32.byte_len;
                unsafe {
                    if !full_accept {
                        ckpt.gdn_conv_rows[gdn_idx].copy_row_to_dev_async(
                            &self.ctx,
                            conv_hist3.ptr,
                            accepted_row,
                            c_bytes,
                            stream,
                            "rollback verify gdn.conv_hist3",
                        )?;
                    }
                    if !self.replay_ssm && !dualslot {
                        ckpt.gdn_state_snap[gdn_idx].copy_row_to_dev_async(
                            &self.ctx,
                            state_f32.ptr,
                            0,
                            s_bytes,
                            stream,
                            "rollback verify gdn.state_snap",
                        )?;
                    }
                }
                let (mut rep_p, mut al_p, mut dt_p, mut st_p) = (
                    ckpt.gdn_replay_rows[gdn_idx].dev_ptr(),
                    a_log.ptr,
                    dt_bias.ptr,
                    state_f32.ptr,
                );
                let mut args = kargs![rep_p, al_p, dt_p, replay_steps, st_p];
                self.launch_kern(
                    stream,
                    gk.replay_state_r32,
                    (48, 1),
                    512,
                    &mut args,
                    "q38_gdn_replay_state_r32",
                )?;
                gdn_idx += 1;
            }
        }
        if self.loop_active() {
            if let Some(ref adapter) = self.loop_adapter {
                for (core_i, opt_g) in adapter.pass1_gdn.iter().enumerate() {
                    let Some(p1g) = opt_g else { continue };
                    let phys = crate::loop_adapter::q38::Q38_LOOP_CORE_START + core_i;
                    if let AttentionBranchGpu::Gdn { a_log, dt_bias, .. } = &self.layers[phys].attn
                    {
                        let c_bytes = p1g.conv_hist3.byte_len;
                        let s_bytes = p1g.state_f32.byte_len;
                        unsafe {
                            if !full_accept {
                                ckpt.gdn_conv_rows[gdn_idx].copy_row_to_dev_async(
                                    &self.ctx,
                                    p1g.conv_hist3.ptr,
                                    accepted_row,
                                    c_bytes,
                                    stream,
                                    "rollback verify pass1 gdn.conv_hist3",
                                )?;
                            }
                            if !self.replay_ssm && !dualslot {
                                ckpt.gdn_state_snap[gdn_idx].copy_row_to_dev_async(
                                    &self.ctx,
                                    p1g.state_f32.ptr,
                                    0,
                                    s_bytes,
                                    stream,
                                    "rollback verify pass1 gdn.state_snap",
                                )?;
                            }
                        }
                        let (mut rep_p, mut al_p, mut dt_p, mut st_p) = (
                            ckpt.gdn_replay_rows[gdn_idx].dev_ptr(),
                            a_log.ptr,
                            dt_bias.ptr,
                            p1g.state_f32.ptr,
                        );
                        let mut args = kargs![rep_p, al_p, dt_p, replay_steps, st_p];
                        self.launch_kern(
                            stream,
                            gk.replay_state_r32,
                            (48, 1),
                            512,
                            &mut args,
                            "q38_gdn_replay_state_r32_pass1",
                        )?;
                        gdn_idx += 1;
                    }
                }
            }
        }
        if full_accept {
            return Ok(());
        }
        let rewind_n = self.host_pos.saturating_sub(new_pos);
        self.host_pos = new_pos;
        self.ple_prev2 = p2;
        self.ple_prev1 = p1;
        let pos_i32 = new_pos as i32;
        self.ctx.sync_compute()?;
        self.d_pos
            .copy_from_host_bytes_fenced(&pos_i32.to_le_bytes())?;
        if let Some(ref bkv) = self.basin_kv {
            let gpos = {
                let mut b = bkv.borrow_mut();
                b.global_eff_pos = b.global_eff_pos.saturating_sub(rewind_n);
                b.global_eff_pos as i32
            };
            self.d_global_pos
                .copy_from_host_bytes_fenced(&gpos.to_le_bytes())?;
        }
        Ok(())
    }

    #[inline]
    pub fn supports_batched_verify(&self) -> bool {
        self.all_layers_z24 && self.compact_expert_layers == 0
    }

    #[inline]
    pub fn has_verify_graph(&self, b: usize) -> bool {
        if !self.enable_cuda_graph {
            return true;
        }
        if b == 1 {
            self.decode_graph.is_some()
        } else if self.ssm_parity == 0 {
            self.verify_graphs.get(b).is_some_and(|slot| slot.is_some())
        } else {
            self.verify_graphs_p1
                .get(b)
                .is_some_and(|slot| slot.is_some())
        }
    }

    #[inline]
    pub fn sharded_safetensors(&self) -> &ShardedSafeTensors {
        &self.sharded_mmap
    }

    #[inline]
    pub fn zero_centered_norms(&self) -> bool {
        self.zero_centered
    }

    /// Prompt chunk width for the speculative prefill of `prompt` tokens (#306): the same
    /// width [`Self::prefill_tokens`] uses (wide Tensor Core chunks of up to `1024` rows, #302),
    /// so `--spec` prompts are processed exactly like `--spec 0` prompts. Reserves the KV cache
    /// for the whole prompt first, as `prefill_tokens` does.
    pub fn mtp_prefill_width(&mut self, prompt: usize) -> Result<usize, String> {
        self.ensure_kv_capacity(self.host_pos + prompt)?;
        self.ctx.bind_current()?;
        self.ensure_batch_buffers()?;
        self.prefill_width(prompt)
    }

    /// Allocates the per-row verify checkpoints for `rows` drafts up front (#306) and reports
    /// whether they all landed in VRAM.
    pub fn reserve_verify_rows(&mut self, rows: usize) -> Result<bool, String> {
        self.ctx.bind_current()?;
        self.ensure_batch_buffers()?;
        self.ensure_verify_row_ckpt(rows.clamp(1, Q38_MAX_VERIFY_BATCH - 1))?;
        Ok(self.verify_rows_in_vram())
    }

    /// Marginal VRAM bytes per verify checkpoint row (PLE history plus every GDN layer's
    /// convolution history and compact replay record, plus amortized single pre-verify snapshot).
    pub fn verify_row_bytes(&self) -> usize {
        let max_rows = (Q38_MAX_VERIFY_BATCH - 1).max(1);
        let snap_div = |len: usize| {
            if self.replay_ssm {
                0
            } else {
                len.div_ceil(max_rows)
            }
        };
        let mut gdn: usize = self
            .layers
            .iter()
            .map(|l| match &l.attn {
                AttentionBranchGpu::Gdn {
                    conv_hist3,
                    state_f32,
                    ..
                } => {
                    conv_hist3.byte_len
                        + GDN_VERIFY_REPLAY_FLOATS * 4
                        + snap_div(state_f32.byte_len)
                }
                _ => 0,
            })
            .sum();
        if let Some(ref adapter) = self.loop_adapter {
            for g in adapter.pass1_gdn.iter().flatten() {
                gdn += g.conv_hist3.byte_len
                    + GDN_VERIFY_REPLAY_FLOATS * 4
                    + snap_div(g.state_f32.byte_len);
            }
        }
        9 * Q38_HC_D * 4 + gdn
    }

    /// Whether the verify checkpoints reserved so far all live in VRAM.
    pub fn verify_rows_in_vram(&self) -> bool {
        self.verify_ckpt.as_ref().is_some_and(|c| {
            let vram = |s: &VerifyCkptSlab| matches!(s, VerifyCkptSlab::Vram(_));
            vram(&c.ple_hist9_rows)
                && c.gdn_conv_rows.iter().all(vram)
                && c.gdn_state_snap.iter().all(vram)
                && c.gdn_replay_rows.iter().all(vram)
        })
    }

    /// Frees the wide prompt workspace (#306): before a speculative prompt when tight VRAM must
    /// go to the verify checkpoints first, and after it because decode only uses the `B <= 8`
    /// verify buffers. The next wide prompt allocates it again.
    pub fn release_prefill_workspace(&mut self) -> Result<(), String> {
        if self.wide_prefill.is_some() {
            self.ctx.sync_compute()?;
            self.wide_prefill = None;
        }
        Ok(())
    }

    /// Rows the reserved verify checkpoints cover (`0` before the first reservation or verify).
    pub fn reserved_verify_rows(&self) -> usize {
        self.verify_ckpt.as_ref().map_or(0, |c| c.cap_rows)
    }

    /// Frees the verify checkpoints so a smaller reservation can take VRAM instead (#306).
    pub fn release_verify_rows(&mut self) -> Result<(), String> {
        if self.verify_ckpt.is_some() {
            self.ctx.sync_compute()?;
            if self.ssm_parity != 0 {
                self.ssm_parity = 0;
                self.decode_graph = None;
                self.prefill_graph = None;
            }
            self.verify_ckpt = None;
            self.verify_graphs = core::array::from_fn(|_| None);
            self.verify_graphs_p1 = core::array::from_fn(|_| None);
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn uses_wide_workspace(&self, chunk_len: usize) -> bool {
        let has_spilled = self.mixed_expert_layers > 0 || self.pinned_expert_layers > 0;
        let min_rows = prefill::wide_min_rows(has_spilled, self.flist_fns.is_some());
        chunk_len >= min_rows
            && self
                .wide_prefill
                .as_ref()
                .is_some_and(|w| chunk_len <= w.rows)
    }

    /// Device pointer to row `row_idx` of the post-Layer-47 HC rows left by the last
    /// [`Self::prefill_chunk_for_mtp`] call of `chunk_len` tokens (wide chunks keep their rows in
    /// the wide prompt workspace).
    pub fn mtp_prefill_hc_row_ptr(&self, chunk_len: usize, row_idx: usize) -> Option<CUdeviceptr> {
        if row_idx >= chunk_len {
            return None;
        }
        if self.uses_wide_workspace(chunk_len) {
            self.wide_prefill
                .as_ref()
                .map(|w| w.batch.d_b_hc.ptr + ((row_idx * Q38_HC_D * 4) as u64))
        } else {
            self.hc_batch_row_ptr(row_idx)
        }
    }

    /// Runs one prefill chunk for MTP KV warm-up, leaving all `slice.len()` post-Layer-47 HC
    /// rows where [`Self::mtp_prefill_hc_row_ptr`] finds them (`NoLogits` for earlier chunks,
    /// `LastLogitOnly` for the final chunk). Chunks of up to `Q38_MAX_BATCH` (`64`) tokens use
    /// the batched verify buffers; wider chunks (up to [`Self::mtp_prefill_width`]) use the wide
    /// Tensor Core prompt path (#302, #306).
    pub fn prefill_chunk_for_mtp(
        &mut self,
        slice: &[u32],
        is_last_chunk: bool,
    ) -> Result<Option<u32>, String> {
        let wide_rows = self.wide_prefill.as_ref().map_or(0, |w| w.rows);
        if slice.is_empty() || slice.len() > Q38_MAX_BATCH.max(wide_rows) {
            return Err(format!(
                "prefill_chunk_for_mtp requires 1..={} tokens, got {}",
                Q38_MAX_BATCH.max(wide_rows),
                slice.len()
            ));
        }
        if !self.supports_batched_verify() {
            return Err("prefill_chunk_for_mtp requires Z24 batched verify engine".into());
        }
        self.ensure_kv_capacity(self.host_pos + slice.len())?;
        self.ctx.bind_current()?;
        self.ensure_batch_buffers()?;
        let mode = if is_last_chunk {
            BatchLogitMode::LastLogitOnly
        } else {
            BatchLogitMode::NoLogits
        };
        let out = self.forward_batch_chunk(slice, mode)?;
        if is_last_chunk && self.basin_kv.is_some() {
            self.basin_kv_q38_compact_for_decode()?;
        }
        Ok(if is_last_chunk { Some(out[0]) } else { None })
    }

    /// `0-ULP` multi-row target verification (`1 <= tokens.len() <= Q38_MAX_VERIFY_BATCH`):
    /// Evaluates all `B` tokens in ONE 48-layer weight sweep (recording per-row GDN/PLE checkpoints on the fly)
    /// and returns the `B` greedy argmax IDs! Pair with `commit_or_rollback_verify_row(accepted_row)`.
    pub fn forward_verify_tokens(&mut self, tokens: &[u32]) -> Result<Vec<u32>, String> {
        if tokens.is_empty() || tokens.len() > Q38_MAX_VERIFY_BATCH {
            return Err(format!(
                "forward_verify_tokens requires 1..={Q38_MAX_VERIFY_BATCH} tokens, got {}",
                tokens.len()
            ));
        }
        self.ensure_kv_capacity(self.host_pos + tokens.len())?;
        self.ctx.bind_current()?;
        if !self.supports_batched_verify() {
            if let Some(ckpt) = self.verify_ckpt.as_mut() {
                ckpt.last_b_count = 0;
            }
            let mut out = Vec::with_capacity(tokens.len());
            for &t in tokens {
                out.push(self.forward_token_internal(t, true)?);
            }
            return Ok(out);
        }
        self.ensure_batch_buffers()?;
        if tokens.len() >= 2 {
            // Allocate full `Q38_MAX_VERIFY_BATCH - 1` (`7`) checkpoint rows once so device
            // pointers remain static across `T = 2..8` CUDA Graph captures!
            self.ensure_verify_row_ckpt(Q38_MAX_VERIFY_BATCH - 1)?;
            let b = tokens.len();
            self.ensure_loop_scratch(Q38_MAX_VERIFY_BATCH)?;
            let need_capture = if self.ssm_parity == 0 {
                self.verify_graphs[b].is_none()
            } else {
                self.verify_graphs_p1[b].is_none()
            };
            if self.enable_cuda_graph
                && self.compact_expert_layers == 0
                && self.fns.qsa_fast.is_some()
                && self.engram_gpu.is_some()
                && need_capture
            {
                self.ctx.sync_compute()?;
                let g = CapturedGraphExec::capture(&self.ctx, |stream| {
                    let bb = self.batch_bufs.as_ref().unwrap();
                    let ckpt_ref = self.verify_ckpt.as_ref();
                    self.enqueue_batch_48_layers(stream, bb, ckpt_ref, b, false)?;
                    self.enqueue_verify_logits_tail(stream, bb, b)
                })?;
                if self.ssm_parity == 0 {
                    self.verify_graphs[b] = Some(g);
                } else {
                    self.verify_graphs_p1[b] = Some(g);
                }
                self.verify_graph_capture_gen = self.verify_graph_capture_gen.wrapping_add(1);
            }
        }
        self.forward_batch_chunk(tokens, BatchLogitMode::AllVerifyLogits)
    }

    /// Copies the FP32 logits for verify row `row` (`0 <= row < B`) produced by the most recent
    /// `forward_verify_tokens` call into `out` (`out.len() == Q38_VOCAB`).
    pub fn copy_verify_logits_row(&self, row: usize, out: &mut [f32]) -> Result<(), String> {
        if out.len() != Q38_VOCAB {
            return Err(format!(
                "copy_verify_logits_row expects {} floats, got {}",
                Q38_VOCAB,
                out.len()
            ));
        }
        let bb = self.batch_bufs.as_ref().ok_or_else(|| {
            "copy_verify_logits_row called before forward_verify_tokens".to_string()
        })?;
        let byte_off = row
            .checked_mul(Q38_VOCAB * 4)
            .ok_or_else(|| "verify logit row offset overflow".to_string())?;
        let bytes = Q38_VOCAB * 4;
        if byte_off + bytes > bb.d_b_logits.byte_len {
            return Err(format!(
                "copy_verify_logits_row row {row} out of bounds (buf={} B)",
                bb.d_b_logits.byte_len
            ));
        }
        self.ctx.bind_current()?;
        self.ctx.sync_compute()?;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoH_v2)(
                    out.as_mut_ptr().cast(),
                    bb.d_b_logits.ptr + byte_off as u64,
                    bytes,
                ),
                "DtoH(verify_logits_row)",
            )
        }
    }

    #[allow(clippy::manual_is_multiple_of)]
    pub fn prefill_tokens(&mut self, prompt_ids: &[u32]) -> Result<(u32, f64), String> {
        let _nvtx = crate::nvtx_range!("Qwen38::Prefill");
        if prompt_ids.is_empty() {
            return Err("prefill_tokens requires at least 1 token".into());
        }
        let needed = self.host_pos + prompt_ids.len();
        self.ensure_kv_capacity(needed)?;
        self.ctx.bind_current()?;

        let force_serial = self.hot_env.serial_prefill;

        let use_batched = !force_serial
            && prompt_ids.len() > 1
            && self.all_layers_z24
            && self.compact_expert_layers == 0;
        let width = if use_batched {
            let n = prompt_ids.len();
            let w = self.prefill_width(n)?;
            let tail = n % w;
            if !self.uses_wide_workspace(w) || (tail > 0 && !self.uses_wide_workspace(tail)) {
                self.ensure_batch_buffers()?;
            }
            w
        } else {
            0
        };

        let t0 = Instant::now();
        if use_batched {
            let n = prompt_ids.len();
            let mut cursor = 0usize;
            while cursor < n {
                let rem = (n - cursor).min(width);
                let step = if self.flist_fns.is_some() && !self.uses_wide_workspace(rem) {
                    rem.min(Q38_MAX_VERIFY_BATCH)
                } else {
                    rem
                };
                let end = cursor + step;
                let slice = &prompt_ids[cursor..end];
                if end < n {
                    let _ = self.forward_batch_chunk(slice, BatchLogitMode::NoLogitsEarlyStop)?;
                } else {
                    let out = self.forward_batch_chunk(slice, BatchLogitMode::LastLogitOnly)?;
                    if self.basin_kv.is_some() {
                        self.basin_kv_q38_compact_for_decode()?;
                    }
                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                    return Ok((out[0], ms));
                }
                cursor = end;
            }
            unreachable!()
        }

        for (idx, &tok) in prompt_ids[..prompt_ids.len() - 1].iter().enumerate() {
            if idx > 0 && idx % PLE_RING_SLOTS == 0 {
                self.ctx.sync_compute()?;
            }
            self.forward_token_internal(tok, false)?;
        }
        if prompt_ids.len() > 1 {
            self.ctx.sync_compute()?;
        }
        let next = self.forward_token_internal(*prompt_ids.last().unwrap(), true)?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok((next, ms))
    }

    pub fn forward_greedy_token(&mut self, tok: u32) -> Result<u32, String> {
        let _nvtx = crate::nvtx_range!("Qwen38::Decode::Step");
        self.ensure_kv_capacity(self.host_pos + 1)?;
        self.ctx.bind_current()?;
        self.forward_token_internal(tok, true)
    }

    pub fn generate_greedy_tokens<F>(
        &mut self,
        first_tok: u32,
        max_new_tokens: usize,
        stop_ids: &[u32],
        mut on_token: F,
    ) -> Result<Vec<u32>, String>
    where
        F: FnMut(u32),
    {
        let mut out = Vec::with_capacity(max_new_tokens);
        if max_new_tokens == 0 {
            return Ok(out);
        }
        let mut cur = first_tok;
        for step in 0..max_new_tokens {
            if stop_ids.contains(&cur) {
                break;
            }
            out.push(cur);
            on_token(cur);
            if step + 1 == max_new_tokens {
                break;
            }
            cur = self.forward_greedy_token(cur)?;
        }
        Ok(out)
    }

    pub fn read_last_logits(&self) -> Result<Vec<f32>, String> {
        if self.logits_dirty.replace(false) {
            self.launch_dense_projection(
                self.ctx.compute_stream,
                &self.lm_head,
                self.d_mixed.ptr,
                self.d_logits.ptr,
                1,
            )?;
        }
        self.ctx.sync_compute()?;
        let mut out = vec![0.0f32; Q38_VOCAB];
        self.d_logits.copy_to_host_f32(&mut out)?;
        Ok(out)
    }

    pub fn cert_head_active(&self) -> bool {
        self.cert_head.is_some()
    }

    pub fn set_cert_head_policy(
        &mut self,
        policy: crate::certified_head::CertHeadPolicy,
    ) -> Result<(), String> {
        if let Some(ref mut ch) = self.cert_head {
            ch.set_policy(policy);
        }
        self.verify_graphs = core::array::from_fn(|_| None);
        self.verify_graphs_p1 = core::array::from_fn(|_| None);
        self.rebuild_graphs_if_enabled()
    }

    pub(crate) fn init_cert_head(&mut self) -> Result<(), String> {
        let (mode, (w_p, sc_p, bi_p)) = match &self.lm_head {
            DenseProjection::Q4(_) => (
                crate::certified_head::CertHeadMode::Qwen38Q4,
                self.lm_head.planes(),
            ),
            DenseProjection::Q8 { .. } => (
                crate::certified_head::CertHeadMode::Qwen38Q8,
                self.lm_head.planes(),
            ),
        };
        let mut hc_gam = vec![0.0f32; 4 * Q38_D];
        let gamma_hint = if self.final_hc.hc_norm.copy_to_host_f32(&mut hc_gam).is_ok() {
            let mut rms_col = vec![1.0f32; Q38_D];
            for d in 0..Q38_D {
                let mut sq = 0.0f64;
                for s in 0..4 {
                    let v = hc_gam[s * Q38_D + d] as f64;
                    sq += v * v;
                }
                rms_col[d] = (sq * 0.25).sqrt() as f32;
            }
            Some(rms_col)
        } else {
            None
        };
        let spilled = Q38_LAYERS.saturating_sub(self.resident_expert_layers);
        // Reserve `544 MiB` in `auto` mode (`128 MiB` MTP dense/KV + `128 MiB` 45-slot MTP
        // hot-expert cache + `40 MiB` `batch_bufs` + `205 MiB` 36-GDN K=7 verify checkpoints
        // + `43 MiB` CUDA Graph headroom) so `auto` never evicts MTP hot-expert cache slots on
        // tight 72 GB VRAM while activating automatically on >= 80-96 GB GPUs (or when
        // explicitly requested via `LEANSONIC_CERT_HEAD=1`).
        self.cert_head = crate::certified_head::CertifiedHeadGpu::try_new(
            &self.ctx,
            self.fns._module,
            mode,
            w_p,
            sc_p,
            bi_p,
            gamma_hint.as_deref(),
            Q38_VOCAB,
            Q38_D,
            16,
            0.0,
            spilled,
            544 << 20,
        )?;
        Ok(())
    }

    pub(crate) fn launch_kern(
        &self,
        stream: CUstream,
        func: CUfunction,
        grid: (u32, u32),
        block: u32,
        params: &mut [*mut c_void],
        op_name: &str,
    ) -> Result<(), String> {
        self.launch_kern_smem(stream, func, grid, block, 0, params, op_name)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_kern_smem(
        &self,
        stream: CUstream,
        func: CUfunction,
        grid: (u32, u32),
        block: u32,
        smem_bytes: u32,
        params: &mut [*mut c_void],
        op_name: &str,
    ) -> Result<(), String> {
        if self.pdl {
            if let Some(launch_ex) = self.ctx.api.cuLaunchKernelEx {
                let mut attr = CUlaunchAttribute::programmatic_stream_serialization();
                let cfg = CUlaunchConfig {
                    gridDimX: grid.0,
                    gridDimY: grid.1,
                    gridDimZ: 1,
                    blockDimX: block,
                    blockDimY: 1,
                    blockDimZ: 1,
                    sharedMemBytes: smem_bytes,
                    _pad0: 0,
                    hStream: stream,
                    attrs: &mut attr,
                    numAttrs: 1,
                    _pad1: 0,
                };
                return unsafe {
                    check_cu(
                        launch_ex(&cfg, func, params.as_mut_ptr(), core::ptr::null_mut()),
                        op_name,
                    )
                };
            }
        }
        unsafe {
            check_cu(
                (self.ctx.api.cuLaunchKernel)(
                    func,
                    grid.0,
                    grid.1,
                    1,
                    block,
                    1,
                    1,
                    smem_bytes,
                    stream,
                    params.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                op_name,
            )
        }
    }

    #[inline]
    pub(crate) fn advance_ple_trigram(&mut self, tok: u32) -> (i64, i64, i64) {
        let s0 = tok as i64;
        let s1 = self.ple_prev1;
        let s2 = self.ple_prev2;
        if s0 == Q38_PLE_EOS_ID {
            self.ple_prev2 = Q38_PLE_EOS_ID;
            self.ple_prev1 = Q38_PLE_EOS_ID;
        } else {
            self.ple_prev2 = self.ple_prev1;
            self.ple_prev1 = s0;
        }
        (s0, s1, s2)
    }

    pub(crate) fn stage_compact16_ple_into_ring_slot(
        &mut self,
        tok: u32,
        ring_slot: usize,
    ) -> Result<*const u8, String> {
        let (s0, s1, s2) = self.advance_ple_trigram(tok);
        let ple = self.layers[1]
            .ple
            .as_ref()
            .expect("layer 1 must carry PLE metadata");
        let m = ple.multipliers;
        let slot_ptr = unsafe {
            self.ple_stage_ring
                .host_ptr
                .add(ring_slot * COMPACT16_PLE_BYTES)
        };

        for h in 0..16usize {
            let mixed = if h < 8 {
                s0.wrapping_mul(m[0]) ^ s1.wrapping_mul(m[1])
            } else {
                s0.wrapping_mul(m[0]) ^ s1.wrapping_mul(m[1]) ^ s2.wrapping_mul(m[2])
            };
            let gid = mixed.rem_euclid(ple.head_sizes[h]) + ple.head_offsets[h];
            let shard_idx = (gid / Q38_PLE_SHARD_ROWS) as usize;
            let row_idx = (gid % Q38_PLE_SHARD_ROWS) as usize;
            let (w_row, scales, biases) = ple.shards[shard_idx].row(&self.sharded_mmap, row_idx)?;
            unsafe {
                let head_dst = slot_ptr.add(h * 112);
                core::ptr::copy_nonoverlapping(w_row.as_ptr(), head_dst, 80);
                for g in 0..5usize {
                    core::ptr::copy_nonoverlapping(
                        scales[g].to_le_bytes().as_ptr(),
                        head_dst.add(80 + 2 * g),
                        2,
                    );
                    core::ptr::copy_nonoverlapping(
                        biases[g].to_le_bytes().as_ptr(),
                        head_dst.add(90 + 2 * g),
                        2,
                    );
                }
            }
        }
        Ok(slot_ptr.cast_const())
    }

    pub(crate) fn decode_ple_into_ring_slot(
        &mut self,
        tok: u32,
        ring_slot: usize,
    ) -> Result<*const u8, String> {
        assert!(ring_slot < PLE_RING_SLOTS);
        let slot_ptr = unsafe { self.ple_stage_ring.host_ptr.add(ring_slot * Q38_D * 4) };
        self.decode_ple_at(tok, slot_ptr)
    }

    pub(crate) fn decode_ple_at(
        &mut self,
        tok: u32,
        slot_ptr: *mut u8,
    ) -> Result<*const u8, String> {
        let (s0, s1, s2) = self.advance_ple_trigram(tok);

        let ple = self.layers[1]
            .ple
            .as_ref()
            .expect("layer 1 must carry PLE metadata");
        let m = ple.multipliers;
        let dst_f32 = unsafe { core::slice::from_raw_parts_mut(slot_ptr.cast::<f32>(), Q38_D) };

        for h in 0..16usize {
            let mixed = if h < 8 {
                s0.wrapping_mul(m[0]) ^ s1.wrapping_mul(m[1])
            } else {
                s0.wrapping_mul(m[0]) ^ s1.wrapping_mul(m[1]) ^ s2.wrapping_mul(m[2])
            };
            let gid = mixed.rem_euclid(ple.head_sizes[h]) + ple.head_offsets[h];
            let shard_idx = (gid / Q38_PLE_SHARD_ROWS) as usize;
            let row_idx = (gid % Q38_PLE_SHARD_ROWS) as usize;
            let sp = &ple.shards[shard_idx];
            let (w_row, scales, biases) = sp.row(&self.sharded_mmap, row_idx)?;
            let out_h = &mut dst_f32[h * 160..(h + 1) * 160];

            for g in 0..5usize {
                let sc = bf16_to_f32(scales[g]);
                let bi = bf16_to_f32(biases[g]);
                for wi in 0..4usize {
                    let off = (g * 4 + wi) * 4;
                    let word = u32::from_le_bytes(w_row[off..off + 4].try_into().unwrap());
                    let base = g * 32 + wi * 8;
                    for j in 0..8usize {
                        let nib = ((word >> (4 * j)) & 0xFu32) as f32;
                        out_h[base + j] = nib.mul_add(sc, bi);
                    }
                }
            }
        }
        Ok(slot_ptr.cast_const())
    }

    pub(crate) fn launch_dense_projection(
        &self,
        stream: CUstream,
        matrix: &DenseProjection,
        input: CUdeviceptr,
        output: CUdeviceptr,
        batch: usize,
    ) -> Result<(), String> {
        if self.uses_wide_workspace(batch)
            && self.launch_prefill_dense(stream, matrix, input, output, batch)?
        {
            return Ok(());
        }
        self.launch_dense_projection_inner(stream, matrix, input, output, batch, false)
    }

    /// Issue `#1713`: `0-ULP` batch-invariant dense projection (`C = 1 == C = 16` bit-exact!).
    /// Skips wide-prefill `MXFP8` quantization, BF16 Tensor Core `q4_gemm_b8_tc_bf16`, and
    /// 16-lane half-warp `q4_gemm_b9_hw`, preserving the exact 32-lane `warp_sum` reduction tree
    /// of solo `B = 1` (`q38_q4_gemv*` / `q38_dense_q8_gemv`).
    pub(crate) fn launch_dense_projection_0ulp_1713(
        &self,
        stream: CUstream,
        matrix: &DenseProjection,
        input: CUdeviceptr,
        output: CUdeviceptr,
        batch: usize,
    ) -> Result<(), String> {
        self.launch_dense_projection_inner(stream, matrix, input, output, batch, true)
    }

    fn launch_dense_projection_inner(
        &self,
        stream: CUstream,
        matrix: &DenseProjection,
        mut input: CUdeviceptr,
        mut output: CUdeviceptr,
        batch: usize,
        exact_0ulp: bool,
    ) -> Result<(), String> {
        match matrix {
            DenseProjection::Q4(linear) => {
                self.launch_q4_gemm_b8_mode(stream, linear, input, output, batch, 0, exact_0ulp)
            }
            DenseProjection::Q8 {
                weights,
                scales,
                rows,
                cols,
                kernel,
                batch_kernel,
            } => {
                let (mut wp, mut sp, mut nr, mut nc) = (weights.ptr, scales.ptr, *rows, *cols);
                // Older Q8 cubins use the single-token kernel across the grid.
                if let (2.., Some(batch_kernel)) = (batch, batch_kernel) {
                    let mut count = batch as i32;
                    let mut args = kargs![wp, sp, input, output, nr, nc, count];
                    return self.launch_kern(
                        stream,
                        *batch_kernel,
                        ((nr as u32).div_ceil(8), (batch as u32).div_ceil(4)),
                        256,
                        &mut args,
                        "q38_dense_q8_gemm_b4",
                    );
                }
                let mut args = kargs![wp, sp, input, output, nr, nc];
                self.launch_kern(
                    stream,
                    *kernel,
                    ((nr as u32).div_ceil(8), batch as u32),
                    256,
                    &mut args,
                    "q38_dense_q8_gemv",
                )
            }
        }
    }

    pub(crate) fn launch_q4_gemv(
        &self,
        stream: CUstream,
        lin: &Q4LinearGpu,
        x_ptr: CUdeviceptr,
        y_ptr: CUdeviceptr,
        post_mode: i32,
    ) -> Result<(), String> {
        let (mut w_p, mut sc_p, mut bi_p, mut x_p, mut y_p) =
            (lin.w.ptr, lin.sc.ptr, lin.bi.ptr, x_ptr, y_ptr);
        let (mut rows, mut cols, mut mode) = (lin.rows, lin.cols, post_mode);
        let grid_x = (rows as u32).div_ceil(8);

        if cols == (Q38_HC_D as i32) {
            let mut p = kargs![w_p, sc_p, bi_p, x_p, y_p, rows, mode];
            self.launch_kern(
                stream,
                self.fns.q4_gemv_10k,
                (grid_x, 1),
                256,
                &mut p,
                "q38_q4_gemv_10k",
            )
        } else if cols == (Q38_D as i32) {
            let mut p = kargs![w_p, sc_p, bi_p, x_p, y_p, rows, mode];
            let has_r2 = self.fns.gdn_wy.is_some();
            let plan = plan_q4_gemv_2560_verified(rows.max(0) as u64, has_r2)?;
            verify_q4_gemv_2560_launch(rows.max(0) as u64, has_r2, plan)?;
            match plan.kernel_id {
                Q4_GEMV_2560_KERNEL_R2 => {
                    let gk =
                        self.fns.gdn_wy.as_ref().ok_or(
                            "Lean plan selected q38_q4_gemv_2560_r2 but module not loaded",
                        )?;
                    self.launch_kern(
                        stream,
                        gk.q4_gemv_2560_r2,
                        (plan.grid_x, 1),
                        plan.block_x,
                        &mut p,
                        "q38_q4_gemv_2560_r2",
                    )
                }
                Q4_GEMV_2560_KERNEL_R1 => self.launch_kern(
                    stream,
                    self.fns.q4_gemv_2560,
                    (plan.grid_x, 1),
                    plan.block_x,
                    &mut p,
                    "q38_q4_gemv_2560",
                ),
                other => Err(format!(
                    "Lean LowRustIR returned unknown Q4 GEMV kernel_id={other}"
                )),
            }
        } else {
            let mut p = kargs![w_p, sc_p, bi_p, x_p, y_p, rows, cols, mode];
            self.launch_kern(
                stream,
                self.fns.q4_gemv,
                (grid_x, 1),
                256,
                &mut p,
                "q38_q4_gemv",
            )
        }
    }

    pub(crate) fn launch_hc_pre(
        &self,
        stream: CUstream,
        hc: &HyperConnGpu,
        inject: bool,
    ) -> Result<(), String> {
        let (mut hc_in, mut gam, mut normed) =
            (self.d_hc.ptr, hc.hc_norm.ptr, self.d_hc_normed.ptr);
        if let Some(fused) = self.fns.hc_inject_and_norm4.filter(|_| inject) {
            let (mut branch, mut weights) = (self.d_branch_out.ptr, self.d_hc_inj4.ptr);
            self.launch_kern(
                stream,
                fused,
                (4, 1),
                256,
                &mut kargs![hc_in, branch, weights, gam, normed],
                "q38_hc_inject_and_norm4",
            )?;
        } else {
            if inject {
                self.launch_hc_post(stream)?;
            }
            self.launch_kern(
                stream,
                self.fns.hc_norm4,
                (4, 1),
                256,
                &mut kargs![hc_in, gam, normed],
                "q38_hc_norm4",
            )?;
        }

        self.launch_hc_projections(
            stream,
            hc,
            normed,
            self.d_hc_low.ptr,
            self.d_hc_inj4.ptr,
            self.d_mixed.ptr,
            1,
        )
    }

    pub(crate) fn launch_hc_post(&self, stream: CUstream) -> Result<(), String> {
        let (mut hc_io, mut br, mut inj4) =
            (self.d_hc.ptr, self.d_branch_out.ptr, self.d_hc_inj4.ptr);
        let mut p = kargs![hc_io, br, inj4];
        self.launch_kern(
            stream,
            self.fns.hc_inject4_vec,
            (3, 1),
            256,
            &mut p,
            "q38_hc_inject4_vec",
        )
    }

    pub(crate) fn stage_compact_top10(&self, layer_idx: usize) -> Result<CUdeviceptr, String> {
        let host_stage = self
            .compact_host_stage
            .as_ref()
            .expect("compact_host_stage allocated");
        let dev_stage = self
            .compact_dev_stage
            .as_ref()
            .expect("compact_dev_stage allocated");

        self.ctx.sync_compute()?;
        let mut sel = [0i32; Q38_TOP_K];
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoH_v2)(
                    sel.as_mut_ptr().cast(),
                    self.d_sel_ids10.ptr,
                    core::mem::size_of_val(&sel),
                ),
                "DtoH(sel_ids10)",
            )?;
        }

        let swp = format!("language_model.model.layers.{layer_idx}.mlp.switch_mlp");
        let gw = ExpertWeight::open(
            &self.sharded_mmap,
            &format!("{swp}.gate_proj.weight"),
            &[512, 640, 320],
        )?;
        let gsc = ExpertParameter::open(
            &self.sharded_mmap,
            &format!("{swp}.gate_proj.scales"),
            &[512, 640, 80],
        )?;
        let gbi = ExpertParameter::open(
            &self.sharded_mmap,
            &format!("{swp}.gate_proj.biases"),
            &[512, 640, 80],
        )?;
        let uw = ExpertWeight::open(
            &self.sharded_mmap,
            &format!("{swp}.up_proj.weight"),
            &[512, 640, 320],
        )?;
        let usc = ExpertParameter::open(
            &self.sharded_mmap,
            &format!("{swp}.up_proj.scales"),
            &[512, 640, 80],
        )?;
        let ubi = ExpertParameter::open(
            &self.sharded_mmap,
            &format!("{swp}.up_proj.biases"),
            &[512, 640, 80],
        )?;
        let dw = ExpertWeight::open(
            &self.sharded_mmap,
            &format!("{swp}.down_proj.weight"),
            &[512, 2560, 80],
        )?;
        let dsc = ExpertParameter::open(
            &self.sharded_mmap,
            &format!("{swp}.down_proj.scales"),
            &[512, 2560, 20],
        )?;
        let dbi = ExpertParameter::open(
            &self.sharded_mmap,
            &format!("{swp}.down_proj.biases"),
            &[512, 2560, 20],
        )?;

        unsafe {
            let dst = host_stage.host_ptr;
            for (k, &ex_i32) in sel.iter().enumerate() {
                let ex = ex_i32 as usize;
                if ex >= Q38_EXP {
                    return Err("router returned an out-of-range compact expert".into());
                }
                gw.copy_record(
                    ex,
                    core::slice::from_raw_parts_mut(
                        dst.add(COFF_GATE_W + k * EX_W_BYTES),
                        EX_W_BYTES,
                    ),
                )?;
                core::ptr::copy_nonoverlapping(
                    gsc.bytes(ex * EX_SB_BYTES, EX_SB_BYTES)?.as_ptr(),
                    dst.add(COFF_GATE_SC + k * EX_SB_BYTES),
                    EX_SB_BYTES,
                );
                core::ptr::copy_nonoverlapping(
                    gbi.bytes(ex * EX_SB_BYTES, EX_SB_BYTES)?.as_ptr(),
                    dst.add(COFF_GATE_BI + k * EX_SB_BYTES),
                    EX_SB_BYTES,
                );
                uw.copy_record(
                    ex,
                    core::slice::from_raw_parts_mut(
                        dst.add(COFF_UP_W + k * EX_W_BYTES),
                        EX_W_BYTES,
                    ),
                )?;
                core::ptr::copy_nonoverlapping(
                    usc.bytes(ex * EX_SB_BYTES, EX_SB_BYTES)?.as_ptr(),
                    dst.add(COFF_UP_SC + k * EX_SB_BYTES),
                    EX_SB_BYTES,
                );
                core::ptr::copy_nonoverlapping(
                    ubi.bytes(ex * EX_SB_BYTES, EX_SB_BYTES)?.as_ptr(),
                    dst.add(COFF_UP_BI + k * EX_SB_BYTES),
                    EX_SB_BYTES,
                );
                dw.copy_record(
                    ex,
                    core::slice::from_raw_parts_mut(
                        dst.add(COFF_DOWN_W + k * EX_W_BYTES),
                        EX_W_BYTES,
                    ),
                )?;
                core::ptr::copy_nonoverlapping(
                    dsc.bytes(ex * EX_SB_BYTES, EX_SB_BYTES)?.as_ptr(),
                    dst.add(COFF_DOWN_SC + k * EX_SB_BYTES),
                    EX_SB_BYTES,
                );
                core::ptr::copy_nonoverlapping(
                    dbi.bytes(ex * EX_SB_BYTES, EX_SB_BYTES)?.as_ptr(),
                    dst.add(COFF_DOWN_BI + k * EX_SB_BYTES),
                    EX_SB_BYTES,
                );
            }
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    dev_stage.ptr,
                    dst.cast(),
                    COMPACT_TOTAL_BYTES,
                    self.ctx.compute_stream,
                ),
                "HtoD(compact_top10)",
            )?;
        }
        Ok(dev_stage.ptr)
    }

    pub(crate) fn enqueue_all_48_layers(
        &self,
        stream: CUstream,
        compute_logits: bool,
        wait_ple_event_at_layer1: bool,
    ) -> Result<(), String> {
        let all_vram_engram = self
            .engram_gpu
            .as_ref()
            .is_some_and(|eg| eg.all_shards_in_vram());
        if all_vram_engram {
            let eg = self.engram_gpu.as_ref().unwrap();
            eg.launch_gather(
                stream,
                self.pdl,
                true,
                self.d_token_in.ptr,
                1,
                self.d_ple_emb.ptr,
            )?;
        }

        {
            let (mut ew, mut esc, mut ebi, mut tin, mut dhc) = (
                self.embed.w.dev_ptr,
                self.embed.sc.dev_ptr,
                self.embed.bias_ptr(),
                self.d_token_in.ptr,
                self.d_hc.ptr,
            );
            let mut p = kargs![ew, esc, ebi, tin, dhc];
            self.launch_kern(
                stream,
                self.fns.embed_init_hc4,
                (10, 1),
                256,
                &mut p,
                "q38_embed_init_hc4",
            )?;
        }

        let loop_on = self.loop_active();
        let schedule = crate::loop_adapter::q38::build_loop_schedule(if loop_on { 2 } else { 1 });

        for step in &schedule {
            let l_idx = step.physical_layer;
            let layer = &self.layers[l_idx];
            let mut hc_post_done = false;

            if loop_on {
                let adapter = self.loop_adapter.as_ref().unwrap();
                if step.step_idx == crate::loop_adapter::q38::Q38_LOOP_CORE_START {
                    // Save anchor = d_hc right before Layer 16 Pass 0.
                    self.launch_hc_post(stream)?;
                    hc_post_done = true;
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                adapter.d_anchor.ptr,
                                self.d_hc.ptr,
                                Q38_HC_D * 4,
                                stream,
                            ),
                            "save loop anchor (decode)",
                        )?;
                    }
                } else if step.step_idx == crate::loop_adapter::q38::Q38_LOOP_CORE_END {
                    // End of Core Pass 0 -> save m_prev = d_hc, run HCWorkspaceEntry -> d_hc.
                    self.launch_hc_post(stream)?;
                    hc_post_done = true;
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                adapter.d_m_prev.ptr,
                                self.d_hc.ptr,
                                Q38_HC_D * 4,
                                stream,
                            ),
                            "save loop m_prev (decode)",
                        )?;
                    }
                    self.launch_loop_workspace_entry(stream, 1, self.d_hc.ptr)?;
                }
                if step.is_core_pass1 {
                    if !hc_post_done {
                        self.launch_hc_post(stream)?;
                        hc_post_done = true;
                    }
                    let core_i = l_idx - crate::loop_adapter::q38::Q38_LOOP_CORE_START;
                    self.launch_loop_mixer(stream, core_i, 1, self.d_hc.ptr)?;
                }
            }

            let active_lora = if loop_on {
                let adapter = self.loop_adapter.as_ref().unwrap();
                if step.is_core_pass1 {
                    Some(&adapter.core_loras[l_idx - crate::loop_adapter::q38::Q38_LOOP_CORE_START])
                } else {
                    step.coda_idx.map(|c| &adapter.coda_loras[c])
                }
            } else {
                None
            };

            if !step.is_core_pass1 {
                if let Some(ple) = &layer.ple {
                    // PLE reads and updates HC before the attention normalization.
                    if step.step_idx > 0 && !hc_post_done {
                        self.launch_hc_post(stream)?;
                        hc_post_done = true;
                    }
                    if wait_ple_event_at_layer1 && !all_vram_engram {
                        unsafe {
                            check_cu(
                                (self.ctx.api.cuStreamWaitEvent)(stream, self.ple_ready_event, 0),
                                "cuStreamWaitEvent(ple_ready)",
                            )?;
                        }
                    }
                    self.launch_dense_projection(
                        stream,
                        &ple.kv_proj,
                        self.d_ple_emb.ptr,
                        self.d_ple_kv.ptr,
                        1,
                    )?;
                    let (mut hc_io, mut k_raw, mut v_raw) = (
                        self.d_hc.ptr,
                        self.d_ple_kv.ptr,
                        self.d_ple_kv.ptr + (Q38_HC_D as u64) * 4,
                    );
                    let (mut nk, mut nq, mut nc, mut cw, mut h9, mut pos_p) = (
                        ple.norm_key.ptr,
                        ple.norm_query.ptr,
                        ple.norm_conv.ptr,
                        ple.conv_w4.ptr,
                        ple.hist9.ptr,
                        self.d_pos.ptr,
                    );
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

            self.launch_hc_pre(stream, &layer.attn_hc, step.step_idx > 0 && !hc_post_done)?;

            match &layer.attn {
                AttentionBranchGpu::Gdn {
                    in_all,
                    out_proj,
                    conv_w4,
                    a_log,
                    dt_bias,
                    norm_w,
                    conv_hist3,
                    state_f32,
                } => {
                    let (ch3_buf, st_buf) = if step.is_core_pass1 {
                        let core_i = l_idx - crate::loop_adapter::q38::Q38_LOOP_CORE_START;
                        let p1g = self.loop_adapter.as_ref().unwrap().pass1_gdn[core_i]
                            .as_ref()
                            .unwrap();
                        (&p1g.conv_hist3, &p1g.state_f32)
                    } else {
                        (conv_hist3, state_f32)
                    };
                    self.launch_dense_projection(
                        stream,
                        in_all,
                        self.d_mixed.ptr,
                        self.d_gdn_in.ptr,
                        1,
                    )?;
                    if let Some(loras) = active_lora {
                        self.launch_loop_gdn_in_loras(
                            stream,
                            loras,
                            self.d_mixed.ptr,
                            self.d_gdn_in.ptr,
                            1,
                        )?;
                    }
                    let (mut qkv_r, mut cw, mut ch3, mut qkv_c) = (
                        self.d_gdn_in.ptr,
                        conv_w4.ptr,
                        ch3_buf.ptr,
                        self.d_qkv_conv.ptr,
                    );
                    let mut p_conv = kargs![qkv_r, cw, ch3, qkv_c];
                    self.launch_kern(
                        stream,
                        self.fns.gdn_conv_silu,
                        (40, 1),
                        256,
                        &mut p_conv,
                        "q38_gdn_conv_silu",
                    )?;
                    let (mut zba, mut al, mut dtb, mut nw, mut sig_gate, mut st_p, mut gout) = (
                        self.d_gdn_in.ptr + 10_240 * 4,
                        a_log.ptr,
                        dt_bias.ptr,
                        norm_w.ptr,
                        self.use_gdn_sigmoid_gate,
                        st_buf.ptr,
                        self.d_gdn_out.ptr,
                    );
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
                    self.launch_dense_projection(
                        stream,
                        out_proj,
                        self.d_gdn_out.ptr,
                        self.d_branch_out.ptr,
                        1,
                    )?;
                    if let Some(l) = active_lora.and_then(|al| al.gdn_out_proj.as_ref()) {
                        self.launch_loop_lora_add(
                            stream,
                            l,
                            self.d_gdn_out.ptr,
                            6_144,
                            self.d_branch_out.ptr,
                            Q38_D as i32,
                            0,
                            1,
                            0,
                            0,
                            0,
                        )?;
                    }
                }
                AttentionBranchGpu::Qsa {
                    qkv_idx,
                    o_proj,
                    q_norm_w,
                    k_norm_w,
                    idx_q_norm_w,
                    idx_k_norm_w,
                    k_cache_fp16,
                    v_cache_fp16,
                    k_scales_f16,
                    v_scales_f16,
                    idx_raw_k_cache,
                    idx_block_k_cache,
                } => {
                    let (kc_buf, vc_buf, ks_ref, vs_ref, irk_buf, ibk_buf) = if step.is_core_pass1 {
                        let core_i = l_idx - crate::loop_adapter::q38::Q38_LOOP_CORE_START;
                        let p1q = self.loop_adapter.as_ref().unwrap().pass1_qsa[core_i]
                            .as_ref()
                            .unwrap();
                        (
                            &p1q.k_cache_fp16,
                            &p1q.v_cache_fp16,
                            p1q.k_scales_f16.as_ref(),
                            p1q.v_scales_f16.as_ref(),
                            &p1q.idx_raw_k_cache,
                            &p1q.idx_block_k_cache,
                        )
                    } else {
                        (
                            k_cache_fp16,
                            v_cache_fp16,
                            k_scales_f16.as_ref(),
                            v_scales_f16.as_ref(),
                            idx_raw_k_cache,
                            idx_block_k_cache,
                        )
                    };
                    self.launch_dense_projection(
                        stream,
                        qkv_idx,
                        self.d_mixed.ptr,
                        self.d_qsa_proj.ptr,
                        1,
                    )?;
                    if let Some(loras) = active_lora {
                        self.launch_loop_qsa_in_loras(
                            stream,
                            loras,
                            self.d_mixed.ptr,
                            self.d_qsa_proj.ptr,
                            1,
                        )?;
                    }
                    if let Some(qk) = &self.fns.qsa_fast {
                        self.launch_qsa_decode_fast(
                            stream,
                            qk,
                            q_norm_w,
                            k_norm_w,
                            idx_q_norm_w,
                            idx_k_norm_w,
                            kc_buf,
                            vc_buf,
                            ks_ref,
                            vs_ref,
                            irk_buf,
                            ibk_buf,
                        )?;
                    } else {
                        let (mut qp, mut qnw, mut knw, mut iqnw, mut iknw, mut invf, mut pos_p) = (
                            self.d_qsa_proj.ptr,
                            q_norm_w.ptr,
                            k_norm_w.ptr,
                            idx_q_norm_w.ptr,
                            idx_k_norm_w.ptr,
                            self.inv_freq32.ptr,
                            self.qsa_pos_ptr(),
                        );
                        let (mut qrot, mut qgate, mut kc, mut vc, mut iq, mut irk, mut ibk) = (
                            self.d_q_rot.ptr,
                            self.d_q_gate.ptr,
                            kc_buf.ptr,
                            vc_buf.ptr,
                            self.d_idx_q.ptr,
                            irk_buf.ptr,
                            ibk_buf.ptr,
                        );
                        let mut p_prep = kargs![
                            qp, qnw, knw, iqnw, iknw, invf, pos_p, qrot, qgate, kc, vc, iq, irk,
                            ibk
                        ];
                        self.launch_kern(
                            stream,
                            self.fns.qsa_prep_and_cache,
                            (31, 1),
                            256,
                            &mut p_prep,
                            "q38_qsa_prep_and_cache",
                        )?;

                        let seq_len = self
                            .basin_kv
                            .as_ref()
                            .map_or(self.host_pos, |b| b.borrow().global_eff_pos)
                            + 1;
                        let n_blocks = (seq_len / 4) as i32;
                        let mut use_mask: i32 = if n_blocks > 512 { 1 } else { 0 };
                        if use_mask == 1 {
                            let (mut nb, mut sc_buf, mut mask_buf) =
                                (n_blocks, self.d_qsa_scores.ptr, self.d_qsa_mask.ptr);
                            let grid_sb = (n_blocks as u32).div_ceil(8);
                            let mut p_sc = kargs![iq, ibk, nb, sc_buf];
                            let mut p_sel = kargs![sc_buf, nb, mask_buf];
                            self.launch_kern(
                                stream,
                                self.fns.qsa_score_blocks,
                                (grid_sb, 1),
                                256,
                                &mut p_sc,
                                "q38_qsa_score_blocks",
                            )?;
                            self.launch_kern(
                                stream,
                                self.fns.qsa_select_top512,
                                (1, 1),
                                256,
                                &mut p_sel,
                                "q38_qsa_select_top512",
                            )?;
                        }

                        let (mut mask_p, mut aout) = (self.d_qsa_mask.ptr, self.d_attn_out.ptr);
                        let mut p_attn = kargs![qrot, qgate, kc, vc, mask_p, pos_p, use_mask, aout];
                        let (attn_fn, attn_name) =
                            if crate::generated_low_ir::q38_qsa_prefetch_u4_1347_ir(
                                self.hot_env.qsa_prefetch_u4,
                                self.fns.qsa_attn_u4.is_some(),
                            ) {
                                (self.fns.qsa_attn_u4.unwrap(), "q38_qsa_attn_u4")
                            } else {
                                (self.fns.qsa_attn, "q38_qsa_attn")
                            };
                        self.launch_kern(stream, attn_fn, (24, 1), 256, &mut p_attn, attn_name)?;
                    }
                    self.launch_dense_projection(
                        stream,
                        o_proj,
                        self.d_attn_out.ptr,
                        self.d_branch_out.ptr,
                        1,
                    )?;
                    if let Some(l) = active_lora.and_then(|al| al.qsa_o.as_ref()) {
                        self.launch_loop_lora_add(
                            stream,
                            l,
                            self.d_attn_out.ptr,
                            6_144,
                            self.d_branch_out.ptr,
                            Q38_D as i32,
                            0,
                            1,
                            0,
                            0,
                            0,
                        )?;
                    }
                }
            }

            self.launch_hc_pre(stream, &layer.mlp_hc, true)?;

            {
                let (mut rw, mut mx, mut rlog, mut sids, mut swts) = (
                    layer.router_bf16.ptr,
                    self.d_mixed.ptr,
                    self.d_router_logits.ptr,
                    self.d_sel_ids10.ptr,
                    self.d_sel_wts11.ptr,
                );
                let mut p_rt = kargs![rw, mx, rlog];
                let mut p_tk = kargs![rlog, sids, swts];
                if let Some(gk) = &self.fns.gdn_wy {
                    self.launch_kern(
                        stream,
                        gk.router_fast,
                        (128, 1),
                        128,
                        &mut p_rt,
                        "q38_bf16_router_512_fast",
                    )?;
                } else {
                    self.launch_kern(
                        stream,
                        self.fns.bf16_router_512,
                        (64, 1),
                        256,
                        &mut p_rt,
                        "q38_bf16_router_512",
                    )?;
                }
                if let Some(loras) = active_lora {
                    self.launch_loop_lora_add(
                        stream,
                        &loras.mlp_gate,
                        mx,
                        Q38_D as i32,
                        rlog,
                        Q38_EXP as i32,
                        0,
                        1,
                        0,
                        0,
                        0,
                    )?;
                }
                self.launch_kern(
                    stream,
                    self.fns.softmax_topk10,
                    (1, 1),
                    256,
                    &mut p_tk,
                    "q38_softmax_topk10",
                )?;
            }

            let (mut sh_gu_w, mut sh_gu_sc, mut sh_gu_bi) = layer.sh_gu_gate.planes();
            let (mut sh_dw, mut sh_dsc, mut sh_dbi) = layer.sh_down.planes();
            let (mut mx, mut sids, mut swts, mut act11, mut mout) = (
                self.d_mixed.ptr,
                self.d_sel_ids10.ptr,
                self.d_sel_wts11.ptr,
                self.d_moe_act11.ptr,
                self.d_branch_out.ptr,
            );

            if let SwitchMlpTier::FlistVram { w13, w2 } = &layer.switch_mlp {
                self.run_flist_moe_b1(stream, layer, w13, w2, mx, sids, swts, mout, active_lora)?;
            } else if let Some((z24_ptrs, z24_bases)) = layer.switch_mlp.z24_parts() {
                let mut up_bases = z24_bases.up_packed_m1;
                let mut dn_bases = z24_bases.down_packed_m1;

                let hybrid_b1_ran = if active_lora.is_none() {
                    if let (Some(gk), Some(cold_host_ptrs)) =
                        (&self.fns.gdn_wy, layer.switch_mlp.spilled_host_ptrs())
                    {
                        let next_cold_host_ptrs = self
                            .layers
                            .get(l_idx + 1)
                            .and_then(|nl| nl.switch_mlp.spilled_host_ptrs());
                        self.try_run_hybrid_spilled_decode_b1(
                            stream,
                            l_idx,
                            layer,
                            gk,
                            z24_ptrs,
                            up_bases,
                            dn_bases,
                            cold_host_ptrs,
                            next_cold_host_ptrs,
                            mx,
                            sids,
                            swts,
                            mout,
                        )?
                    } else {
                        false
                    }
                } else {
                    false
                };

                if !hybrid_b1_ran {
                    let [mut gw_p, mut glo_p, mut ghi_p, mut uw_p, mut ulo_p, mut uhi_p, mut dw_p, mut dlo_p, mut dhi_p] =
                        z24_ptrs;
                    let mut p_up = kargs![
                        gw_p, glo_p, ghi_p, uw_p, ulo_p, uhi_p, up_bases, sh_gu_w, sh_gu_sc,
                        sh_gu_bi, mx, sids, swts, act11
                    ];
                    let mut p_dn = kargs![
                        dw_p, dlo_p, dhi_p, dn_bases, sh_dw, sh_dsc, sh_dbi, act11, sids, swts,
                        mout
                    ];
                    self.launch_kern(
                        stream,
                        self.fns.moe_up_swiglu11_z24,
                        (80, 11),
                        256,
                        &mut p_up,
                        "q38_moe_up_swiglu11_z24",
                    )?;
                    if let Some(loras) = active_lora {
                        let sh_gu_z24 = self.loop_adapter.as_ref().unwrap().d_sh_gu_z24.ptr;
                        self.launch_dense_projection(stream, &layer.sh_gu_gate, mx, sh_gu_z24, 1)?;
                        self.launch_loop_lora_add(
                            stream,
                            &loras.sh_gate,
                            mx,
                            Q38_D as i32,
                            sh_gu_z24,
                            1281,
                            0,
                            1,
                            0,
                            0,
                            0,
                        )?;
                        self.launch_loop_lora_add(
                            stream,
                            &loras.sh_up,
                            mx,
                            Q38_D as i32,
                            sh_gu_z24,
                            1281,
                            640,
                            1,
                            0,
                            0,
                            0,
                        )?;
                        self.launch_loop_sh_swiglu(
                            stream,
                            sh_gu_z24,
                            act11,
                            swts,
                            (11 * Q38_MOE_FF) as i32,
                            (10 * Q38_MOE_FF) as i32,
                            1,
                        )?;
                    }
                    self.launch_kern(
                        stream,
                        self.fns.moe_down_combine11_z24,
                        (320, 1),
                        128,
                        &mut p_dn,
                        "q38_moe_down_combine11_z24",
                    )?;
                    if let Some(loras) = active_lora {
                        self.launch_loop_lora_add(
                            stream,
                            &loras.sh_down,
                            act11 + (10 * Q38_MOE_FF * 4) as u64,
                            (11 * Q38_MOE_FF) as i32,
                            mout,
                            Q38_D as i32,
                            0,
                            1,
                            swts,
                            11,
                            10,
                        )?;
                    }
                }
            } else {
                let (
                    mut gw_p,
                    mut gsc_p,
                    mut gbi_p,
                    mut uw_p,
                    mut usc_p,
                    mut ubi_p,
                    mut dw_p,
                    mut dsc_p,
                    mut dbi_p,
                    mut is_compact,
                ) = match &layer.switch_mlp {
                    SwitchMlpTier::Mixed(_) | SwitchMlpTier::FlistVram { .. } => {
                        unreachable!("Mixed/FlistVram handled before fallback")
                    }
                    SwitchMlpTier::Vram { buf: b, .. } => (
                        b.ptr + OFF_GATE_W as u64,
                        b.ptr + OFF_GATE_SC as u64,
                        b.ptr + OFF_GATE_BI as u64,
                        b.ptr + OFF_UP_W as u64,
                        b.ptr + OFF_UP_SC as u64,
                        b.ptr + OFF_UP_BI as u64,
                        b.ptr + OFF_DOWN_W as u64,
                        b.ptr + OFF_DOWN_SC as u64,
                        b.ptr + OFF_DOWN_BI as u64,
                        0i32,
                    ),
                    SwitchMlpTier::HostPinned { buf: b, .. } => (
                        b.dev_ptr + OFF_GATE_W as u64,
                        b.dev_ptr + OFF_GATE_SC as u64,
                        b.dev_ptr + OFF_GATE_BI as u64,
                        b.dev_ptr + OFF_UP_W as u64,
                        b.dev_ptr + OFF_UP_SC as u64,
                        b.dev_ptr + OFF_UP_BI as u64,
                        b.dev_ptr + OFF_DOWN_W as u64,
                        b.dev_ptr + OFF_DOWN_SC as u64,
                        b.dev_ptr + OFF_DOWN_BI as u64,
                        0i32,
                    ),
                    SwitchMlpTier::MmapCompact { layer_idx } => {
                        let base = self.stage_compact_top10(*layer_idx)?;
                        (
                            base + COFF_GATE_W as u64,
                            base + COFF_GATE_SC as u64,
                            base + COFF_GATE_BI as u64,
                            base + COFF_UP_W as u64,
                            base + COFF_UP_SC as u64,
                            base + COFF_UP_BI as u64,
                            base + COFF_DOWN_W as u64,
                            base + COFF_DOWN_SC as u64,
                            base + COFF_DOWN_BI as u64,
                            1i32,
                        )
                    }
                };

                let mut p_up = kargs![
                    gw_p, gsc_p, gbi_p, uw_p, usc_p, ubi_p, sh_gu_w, sh_gu_sc, sh_gu_bi, mx, sids,
                    is_compact, swts, act11
                ];
                let mut p_dn = kargs![
                    dw_p, dsc_p, dbi_p, sh_dw, sh_dsc, sh_dbi, act11, sids, is_compact, swts, mout
                ];
                self.launch_kern(
                    stream,
                    self.fns.moe_up_swiglu11,
                    (160, 11),
                    256,
                    &mut p_up,
                    "q38_moe_up_swiglu11",
                )?;
                self.launch_kern(
                    stream,
                    self.fns.moe_down_combine11,
                    (320, 1),
                    256,
                    &mut p_dn,
                    "q38_moe_down_combine11",
                )?;
            }
        }
        if !compute_logits {
            self.launch_hc_post(stream)?;
        }
        if compute_logits {
            self.launch_hc_pre(stream, &self.final_hc, true)?;
            if let Some(ch) = self.cert_head.as_ref().filter(|ch| ch.should_dispatch(1)) {
                let (w_p, sc_p, bi_p) = self.lm_head.planes();
                ch.enqueue_greedy(
                    &self.ctx,
                    stream,
                    self.pdl,
                    w_p,
                    sc_p,
                    bi_p,
                    self.d_mixed.ptr,
                    0,
                    1,
                    self.d_token_out.ptr,
                    self.d_pos.ptr,
                    1,
                )?;
                self.logits_dirty.set(true);
            } else {
                self.launch_dense_projection(
                    stream,
                    &self.lm_head,
                    self.d_mixed.ptr,
                    self.d_logits.ptr,
                    1,
                )?;
                self.logits_dirty.set(false);
                let (mut log_p, mut out_p, mut pos_p) =
                    (self.d_logits.ptr, self.d_token_out.ptr, self.d_pos.ptr);
                let mut p_arg = kargs![log_p, out_p, pos_p];
                self.launch_kern(
                    stream,
                    self.fns.argmax_fast,
                    (1, 1),
                    1024,
                    &mut p_arg,
                    "q38_argmax_fast",
                )?;
            }
        } else {
            let mut pos_p = self.d_pos.ptr;
            let mut p_inc = kargs![pos_p];
            self.launch_kern(
                stream,
                self.fns.inc_pos,
                (1, 1),
                1,
                &mut p_inc,
                "q38_inc_pos",
            )?;
        }
        if self.basin_kv.is_some() {
            let mut gpos_p = self.d_global_pos.ptr;
            let mut p_ginc = kargs![gpos_p];
            self.launch_kern(
                stream,
                self.fns.inc_pos,
                (1, 1),
                1,
                &mut p_ginc,
                "q38_inc_pos",
            )?;
        }
        Ok(())
    }
}

/// Lean v3.0.0 Layer 2 (`LowRustIR`) kernel IDs for `cols = 2560` Q4 GEMV.
pub const Q4_GEMV_2560_KERNEL_R2: u8 = crate::generated_spec::Q38_Q4_GEMV_2560_KERNEL_R2_SSOT;
pub const Q4_GEMV_2560_KERNEL_R1: u8 = crate::generated_spec::Q38_Q4_GEMV_2560_KERNEL_R1_SSOT;

/// Co-determined Q4 GEMV (`cols = 2560`) launch plan decoded from
/// `crate::generated_low_ir::plan_q4_gemv_2560_packed_ir`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Q4Gemv2560LaunchPlan {
    pub kernel_id: u8,
    pub grid_x: u32,
    pub block_x: u32,
    pub smem_bytes: u32,
}

/// Decode and validate a Q4 GEMV (`cols = 2560`) launch plan directly from Lean `LowRustIR`.
#[inline]
pub fn plan_q4_gemv_2560_verified(rows: u64, has_r2: bool) -> Result<Q4Gemv2560LaunchPlan, String> {
    let raw = crate::generated_low_ir::plan_q4_gemv_2560_packed_ir(rows, has_r2);
    if raw == 0 {
        return Err(format!(
            "Lean LowRustIR rejected Q4 GEMV (cols=2560) launch for rows={rows}, has_r2={has_r2}"
        ));
    }
    Ok(Q4Gemv2560LaunchPlan {
        grid_x: (raw & 0xFFFF) as u32,
        block_x: ((raw >> 16) & 0xFFFF) as u32,
        smem_bytes: ((raw >> 32) & 0xFFFF) as u32,
        kernel_id: ((raw >> 48) & 0xFF) as u8,
    })
}

/// Layer 3 Trace Guard: rejects any `(kernel_id, grid_x, block_x, smem_bytes)` that disagrees
/// with the Lean `LowRustIR` plan for `(rows, has_r2)`.
#[inline]
pub fn verify_q4_gemv_2560_launch(
    rows: u64,
    has_r2: bool,
    attempted: Q4Gemv2560LaunchPlan,
) -> Result<(), String> {
    let expected = plan_q4_gemv_2560_verified(rows, has_r2)?;
    if attempted != expected {
        return Err(format!(
            "Q4 GEMV launch violation for rows={rows} has_r2={has_r2}: attempted={attempted:?} != lean_expected={expected:?}"
        ));
    }
    Ok(())
}

#[cfg(test)]
mod v3_q4_gemv_launch_tests {
    use super::*;

    #[test]
    fn lean_low_ir_plans_q4_gemv_16480_and_rejects_planted_faults() {
        let r2 = plan_q4_gemv_2560_verified(16_480, true).expect("16480 r2 valid");
        assert_eq!(
            r2,
            Q4Gemv2560LaunchPlan {
                kernel_id: Q4_GEMV_2560_KERNEL_R2,
                grid_x: 1030,
                block_x: 256,
                smem_bytes: 11_520,
            }
        );
        let r1 = plan_q4_gemv_2560_verified(16_480, false).expect("16480 r1 valid");
        assert_eq!(
            r1,
            Q4Gemv2560LaunchPlan {
                kernel_id: Q4_GEMV_2560_KERNEL_R1,
                grid_x: 2060,
                block_x: 256,
                smem_bytes: 11_520,
            }
        );
        assert!(verify_q4_gemv_2560_launch(16_480, true, r2).is_ok());
        assert!(verify_q4_gemv_2560_launch(16_480, false, r1).is_ok());

        // Red-Control #1: zero rows rejected
        assert!(plan_q4_gemv_2560_verified(0, true).is_err());
        // Red-Control #2: 1 block short (1029 < 1030) rejected
        let short_grid = Q4Gemv2560LaunchPlan { grid_x: 1029, ..r2 };
        assert!(verify_q4_gemv_2560_launch(16_480, true, short_grid).is_err());
        // Red-Control #3: kernel/grid mismatch (r2 kernel with r1 grid 2060) rejected
        let mismatched = Q4Gemv2560LaunchPlan { grid_x: 2060, ..r2 };
        assert!(verify_q4_gemv_2560_launch(16_480, true, mismatched).is_err());
        // Red-Control #4: grid_x > 65535 overflow rejected
        assert!(plan_q4_gemv_2560_verified(65_535 * 16 + 1, true).is_err());
    }
}
