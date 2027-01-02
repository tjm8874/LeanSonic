//! `Qwen4GpuEngine` batched speculative tree/chain verification & SSM rollback.

use super::*;

impl Qwen4GpuEngine {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gemv_b8(
        &self,
        w: CUdeviceptr,
        x: CUdeviceptr,
        y: CUdeviceptr,
        rows: i32,
        cols: i32,
        b: i32,
        post_op: i32,
    ) -> Result<(), String> {
        let mut w = w;
        let mut x = x;
        let mut y = y;
        let mut r = rows;
        let mut c = cols;
        let mut bb = b;
        let mut po = post_op;
        let mut args: [*mut c_void; 7] = [
            (&mut w as *mut CUdeviceptr).cast(),
            (&mut x as *mut CUdeviceptr).cast(),
            (&mut y as *mut CUdeviceptr).cast(),
            (&mut r as *mut i32).cast(),
            (&mut c as *mut i32).cast(),
            (&mut bb as *mut i32).cast(),
            (&mut po as *mut i32).cast(),
        ];
        let gy = (b as u32).div_ceil(8);
        if rows <= 512 && cols >= 2048 {
            self.launch(self.fns.bf16_gemv_small_b8, rows as u32, gy, 256, &mut args)
        } else {
            self.launch(
                self.fns.bf16_gemv_b8,
                (rows as u32).div_ceil(16),
                gy,
                256,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gemv_small_pair_b8(
        &self,
        wa: CUdeviceptr,
        wb: CUdeviceptr,
        x: CUdeviceptr,
        ya: CUdeviceptr,
        yb: CUdeviceptr,
        rows_a: i32,
        rows_b: i32,
        cols: i32,
        b: i32,
        post_op_a: i32,
        post_op_b: i32,
    ) -> Result<(), String> {
        self.gemv_small_pair_b8_ext(
            wa, wb, x, ya, yb, rows_a, rows_b, cols, b, post_op_a, post_op_b, 0, 0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gemv_small_pair_b8_ext(
        &self,
        wa: CUdeviceptr,
        wb: CUdeviceptr,
        x: CUdeviceptr,
        ya: CUdeviceptr,
        yb: CUdeviceptr,
        rows_a: i32,
        rows_b: i32,
        cols: i32,
        b: i32,
        post_op_a: i32,
        post_op_b: i32,
        xq_out: CUdeviceptr,
        xsc_out: CUdeviceptr,
    ) -> Result<(), String> {
        let mut wa = wa;
        let mut wb = wb;
        let mut x = x;
        let mut ya = ya;
        let mut yb = yb;
        let mut ra = rows_a;
        let mut rb = rows_b;
        let mut c = cols;
        let use_r4m16 = cols == 2048 && b >= 16;
        let mut bb = if use_r4m16 { b | 0x4000_0000 } else { b };
        let mut pa = post_op_a;
        let mut pb = post_op_b;
        let mut xqo = xq_out;
        let mut xso = xsc_out;
        let mut args: [*mut c_void; 13] = [
            (&mut wa as *mut CUdeviceptr).cast(),
            (&mut wb as *mut CUdeviceptr).cast(),
            (&mut x as *mut CUdeviceptr).cast(),
            (&mut ya as *mut CUdeviceptr).cast(),
            (&mut yb as *mut CUdeviceptr).cast(),
            (&mut ra as *mut i32).cast(),
            (&mut rb as *mut i32).cast(),
            (&mut c as *mut i32).cast(),
            (&mut bb as *mut i32).cast(),
            (&mut pa as *mut i32).cast(),
            (&mut pb as *mut i32).cast(),
            (&mut xqo as *mut CUdeviceptr).cast(),
            (&mut xso as *mut CUdeviceptr).cast(),
        ];
        let mut gx = if use_r4m16 {
            ((rows_a + rows_b) as u32).div_ceil(4)
        } else {
            ((rows_a + rows_b) as u32).div_ceil(2)
        };
        if xq_out != 0 && xsc_out != 0 {
            gx = gx.max((cols as u32) >> 7);
        }
        let gy = if use_r4m16 {
            (b as u32).div_ceil(16)
        } else {
            (b as u32).div_ceil(8)
        };
        self.launch_pdl(self.fns.bf16_gemv_small_pair_b8, gx, gy, 256, &mut args)
    }

    pub(crate) fn ensure_verify_xq_i8(
        &self,
        x: CUdeviceptr,
        cols: i32,
        b: i32,
    ) -> Result<(CUdeviceptr, CUdeviceptr), String> {
        self.verify_xq_on(self.ctx.compute_stream, x, cols, b)
    }

    pub(crate) fn verify_xq_on(
        &self,
        stream: crate::cuda_ffi::CUstream,
        x: CUdeviceptr,
        cols: i32,
        b: i32,
    ) -> Result<(CUdeviceptr, CUdeviceptr), String> {
        let pf = self.pf_scratch.as_ref().ok_or("missing pf_scratch")?;
        if pf.x_q8_src.get() != x || pf.x_quant_fmt.get() != 0 {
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
            self.launch_pdl_on_stream(
                stream,
                self.fns.bq_i8_quant_act_w8,
                ((cols as u32) / 128).div_ceil(8),
                b as u32,
                256,
                &mut qa,
            )?;
            pf.x_q8_src.set(x);
            pf.x_quant_fmt.set(0);
        }
        Ok((pf.flist_xq.ptr, pf.flist_xsc.ptr))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gemv_dense_b8(
        &self,
        w: &DenseWeight,
        x: CUdeviceptr,
        y: CUdeviceptr,
        rows: i32,
        cols: i32,
        b: i32,
        post_op: i32,
    ) -> Result<(), String> {
        match w {
            DenseWeight::Bf16(buf) => self.gemv_b8(buf.ptr, x, y, rows, cols, b, post_op),
            DenseWeight::Q8 { data, scales } => {
                let (mut xq, mut xs) = self.ensure_verify_xq_i8(x, cols, b)?;
                let mut wd = data.ptr;
                let mut ws = scales.ptr;
                let mut y = y;
                let mut r = rows;
                let mut c = cols;
                let mut bb = b;
                let mut po = post_op;
                let mut args: [*mut c_void; 9] = [
                    (&mut wd as *mut CUdeviceptr).cast(),
                    (&mut ws as *mut CUdeviceptr).cast(),
                    (&mut xq as *mut CUdeviceptr).cast(),
                    (&mut xs as *mut CUdeviceptr).cast(),
                    (&mut y as *mut CUdeviceptr).cast(),
                    (&mut r as *mut i32).cast(),
                    (&mut c as *mut i32).cast(),
                    (&mut bb as *mut i32).cast(),
                    (&mut po as *mut i32).cast(),
                ];
                self.launch(
                    self.fns.q8_gemv_b8,
                    (rows as u32).div_ceil(16),
                    (b as u32).div_ceil(8),
                    256,
                    &mut args,
                )
            }
            DenseWeight::BlockQuant(bq) => {
                // Issue #651: only use scalar `bq_gemv_1r_b8` for small batches (`b < 32`);
                // at `b >= 32` (C >= 4), route `shared_down_proj` (`2048 x 512`) to TC GEMM!
                if b > 1
                    && b < 32
                    && cols <= 512
                    && rows <= 2048
                    && bq.fmt != dense_quant::Q4DenseFmt::Fp8
                {
                    let mut wm = bq.main.ptr;
                    let mut wa = bq.aux.as_ref().map_or(0, |buf| buf.ptr);
                    let mut ws = bq.scales_f16.ptr;
                    let mut xf = x;
                    let mut xq_null: CUdeviceptr = 0;
                    let mut xs_null: CUdeviceptr = 0;
                    let mut yo = y;
                    let mut r = rows;
                    let mut c = cols;
                    let mut bb = b;
                    let mut fmt = bq.fmt.as_kernel_fmt().unwrap_or(0);
                    let mut po = post_op;
                    let mut args: [*mut c_void; 12] = [
                        (&mut wm as *mut CUdeviceptr).cast(),
                        (&mut wa as *mut CUdeviceptr).cast(),
                        (&mut ws as *mut CUdeviceptr).cast(),
                        (&mut xf as *mut CUdeviceptr).cast(),
                        (&mut xq_null as *mut CUdeviceptr).cast(),
                        (&mut xs_null as *mut CUdeviceptr).cast(),
                        (&mut yo as *mut CUdeviceptr).cast(),
                        (&mut r as *mut i32).cast(),
                        (&mut c as *mut i32).cast(),
                        (&mut bb as *mut i32).cast(),
                        (&mut fmt as *mut i32).cast(),
                        (&mut po as *mut i32).cast(),
                    ];
                    return self.launch_pdl(
                        self.fns.bq_gemv_1r_b8,
                        (rows as u32).div_ceil(8),
                        (b as u32).div_ceil(8),
                        256,
                        &mut args,
                    );
                }
                let (xq_pre, xsc_pre) = if b > 1 && bq.fmt != dense_quant::Q4DenseFmt::Fp8 {
                    self.ensure_verify_xq_i8(x, cols, b)?
                } else {
                    (0, 0)
                };
                self.gemv_bq_launch(bq, x, xq_pre, xsc_pre, y, rows, cols, b, post_op)
            }
        }
    }

    /// Universal `B = 1 + drafts.len()` (`<= 16`) `0-ULP` Weight-Sharing + Active-Expert-Grouped
    /// Speculative Verification across Official FP8, ModelOpt NVFP4, and FLIST `3.0 bpw` + Q8.
    pub fn verify_spec_tokens(
        &mut self,
        cur_tok: u32,
        drafts: &[u32],
    ) -> Result<(Vec<u32>, usize), String> {
        self.verify_spec_tree_tokens(cur_tok, drafts, 0, 1 + drafts.len())
            .map(|(em, acc, _)| (em, acc))
    }

    /// Universal `B <= 16` Single-Tile 2-Branch Tree Speculative Verification (`#529`, `0-ULP == Solo`):
    /// Packs `[Root(0)..=Trunk(split_parent), D(split_parent+1..split_m), M(split_m..b)]` into one pass
    /// (`split_m >= b` reduces to standard linear-chain verification) and returns `(emitted, acc, win_branch_m)`.
    pub fn verify_spec_tree_tokens(
        &mut self,
        cur_tok: u32,
        drafts: &[u32],
        split_parent: usize,
        split_m: usize,
    ) -> Result<(Vec<u32>, usize, bool), String> {
        self.verify_spec_tree_tokens_impl(
            cur_tok,
            drafts,
            split_parent,
            split_m,
            GuidedVerifyInput::None,
        )
    }

    /// Returns total `verify_prefix_graphs` captures recorded on this engine (`#958` telemetry).
    #[inline]
    pub fn verify_prefix_graph_capture_count(&self) -> u64 {
        self.verify_snap
            .as_ref()
            .map_or(0, |vs| vs.verify_prefix_graph_captures)
    }

    /// Guided multi-span speculative verification (`#942`, `#958`, `kindlingai/tessera#3325`):
    /// verifies a `ForcedDraftPlan` (`plan.tokens` + `plan.is_forced`) in a single batched
    /// target forward pass (`B = 1 + plan.len()`) with per-row `CompiledGrammar` masking on
    /// non-forced rows (`0-ULP` identical to grammar-masked `--spec 0`), skipping mask + argmax
    /// on deterministically forced rows (`forced_token_unique_equivalence`), overlapping CPU
    /// row-mask construction with the already-captured 40-layer body CUDA Graph (`#958`), and
    /// advancing `grammar` only across the committed `emitted` tokens.
    pub fn verify_spec_tokens_guided(
        &mut self,
        cur_tok: u32,
        plan: &crate::grammar::ForcedDraftPlan,
        grammar: &mut crate::grammar::CompiledGrammar,
    ) -> Result<(Vec<u32>, usize), String> {
        let d_len = low_ir::mtp_verify_clamp_dlen_1116_ir(plan.tokens.len() as u64) as usize;
        if d_len == 0 || self.pos + 1 + d_len > self.max_ctx {
            let bs = grammar.allow_bitset().clone();
            self.set_allow_bitset(&bs)?;
            let t = self.forward_token(cur_tok, true)?;
            grammar.advance_token(t);
            return Ok((vec![t], 0));
        }
        let b = 1 + d_len;
        if self.d_allow_bitset.is_none() {
            self.d_allow_bitset = Some(DeviceBuf::alloc_zeroed(
                &self.ctx,
                Q4_VOCAB.div_ceil(32) * 4,
            )?);
        }
        if self.d_logits_dirty_allow_bitset.is_none() {
            self.d_logits_dirty_allow_bitset = Some(DeviceBuf::alloc_zeroed(
                &self.ctx,
                Q4_VOCAB.div_ceil(32) * 4,
            )?);
        }
        let (emitted, acc, _) = if self.slot_masks.guided_verify_overlap_mode_958 == 0 {
            let prepared = build_guided_row_masks_958(plan, d_len, grammar);
            self.verify_spec_tree_tokens_impl(
                cur_tok,
                &plan.tokens[..d_len],
                0,
                b,
                GuidedVerifyInput::Prepared(prepared),
            )?
        } else {
            self.verify_spec_tree_tokens_impl(
                cur_tok,
                &plan.tokens[..d_len],
                0,
                b,
                GuidedVerifyInput::Deferred { plan, grammar },
            )?
        };
        for &t in &emitted {
            grammar.advance_token(t);
        }
        Ok((emitted, acc))
    }

    /// Fail-closed Lean 4 SSOT boundary guard (`#1366`): rejects `k_keep > draft_len`
    /// or `pos + k_keep > max_ctx` before advancing KV/MTP/DFlash2 commit cursors.
    #[inline]
    pub(crate) fn checked_verify_k_keep_1366(
        k_keep: usize,
        draft_len: usize,
        pos: usize,
        max_ctx: usize,
    ) -> Result<usize, String> {
        if !low_ir::q4_verify_k_keep_valid_1366_ir(
            k_keep as u64,
            draft_len as u64,
            pos as u64,
            max_ctx as u64,
        ) {
            return Err(format!(
                "verify k_keep={k_keep} violates Lean SSOT bounds (draft_len={draft_len}, pos={pos}, max_ctx={max_ctx})"
            ));
        }
        Ok(k_keep)
    }

    pub(crate) fn verify_spec_tree_tokens_impl(
        &mut self,
        cur_tok: u32,
        drafts: &[u32],
        split_parent: usize,
        split_m: usize,
        guided: GuidedVerifyInput<'_>,
    ) -> Result<(Vec<u32>, usize, bool), String> {
        // Order solo reads after asynchronous batched GDN and PLE writes.
        self.wait_pending_gdn_commit()?;
        if !low_ir::df2_nonzero_len_1153_ir(drafts.len() as u64) {
            let t = self.forward_token(cur_tok, true)?;
            return Ok((vec![t], 0, false));
        }
        let d_len = low_ir::mtp_verify_clamp_dlen_1116_ir(drafts.len() as u64) as usize;
        let b = 1 + d_len;
        if !low_ir::q4_verify_k_keep_valid_1366_ir(
            b as u64,
            b as u64,
            self.pos as u64,
            self.max_ctx as u64,
        ) {
            let t = self.forward_token(cur_tok, true)?;
            return Ok((vec![t], 0, false));
        }
        self.ensure_active_slot_kv_rw(self.pos, self.pos + b)?;
        let is_guided = !matches!(guided, GuidedVerifyInput::None);
        let is_tree = low_ir::q4_verify_tree_valid_1366_ir(
            is_guided,
            self.sampling_temp != 0.0,
            self.allow_bitset_active,
            self.active_slot as u64,
            split_parent as u64,
            split_m as u64,
            b as u64,
        );
        let eff_parent = low_ir::q4_vf_select_u64_1366_ir(is_tree, split_parent as u64, 0) as usize;
        let eff_split_m =
            low_ir::q4_vf_select_u64_1366_ir(is_tree, split_m as u64, b as u64) as usize;
        self.ensure_verify_pf_scratch_1660(b.max(32))?;
        let need_logits_bytes = Q4_VERIFY_MAX_B * Q4_VOCAB * 4;
        if self
            .d_logits_c4
            .as_ref()
            .is_none_or(|buf| buf.byte_len < need_logits_bytes)
        {
            self.d_logits_c4 = Some(DeviceBuf::alloc_zeroed(&self.ctx, need_logits_bytes)?);
        }
        let need_argmax_bytes = Q4_VERIFY_MAX_B * 4;
        if self
            .d_argmax_c4
            .as_ref()
            .is_none_or(|buf| buf.byte_len < need_argmax_bytes)
        {
            self.d_argmax_c4 = Some(DeviceBuf::alloc_zeroed(&self.ctx, need_argmax_bytes)?);
        }
        if self.verify_snap.is_none() {
            self.verify_snap = Some(Q4VerifySnap::alloc(&self.ctx, &self.layers, self.max_ctx)?);
        }

        let mut toks = [0u32; Q4_VERIFY_MAX_B];
        toks[0] = cur_tok;
        toks[1..b].copy_from_slice(&drafts[..d_len]);
        let base_pos = self.pos;
        if low_ir::q4_verify_mtp_needs_sync_1366_ir(self.mtp.is_some(), base_pos as u64) {
            let need_cur_commit = self
                .mtp
                .as_ref()
                .is_some_and(|mtp| mtp.committed_pos + mtp.pending_toks.len() < base_pos);
            if need_cur_commit {
                let d_hc_ptr = self.d_hc.ptr;
                self.enqueue_mtp_pending(d_hc_ptr, &[cur_tok])?;
            } else if let Some(mtp) = &self.mtp {
                if !low_ir::df2_nonzero_len_1153_ir(mtp.pending_toks.len() as u64) {
                    if let AttnLayerGpu::Qsa { idx_raw_k_ring, .. } = &mtp.layer0.attn {
                        unsafe {
                            check_cu(
                                (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                    idx_raw_k_ring.ptr,
                                    mtp.d_ring_snap.ptr,
                                    idx_raw_k_ring.byte_len,
                                    self.ctx.compute_stream,
                                ),
                                "DtoD(restore_mtp_ring)",
                            )?;
                        }
                    }
                }
            }
        }
        let mut ple_hist_states = [(0i64, 0i64); Q4_VERIFY_MAX_B];

        // 1. Gather sequential/branched PLE embeddings into pinned host buffer & upload per-step meta
        let (m, head_sizes, head_offsets, fp8_lut) = {
            let ple = self.layers[1].ple.as_ref().ok_or("missing L1 PLE")?;
            (
                ple.multipliers,
                ple.head_sizes,
                ple.head_offsets,
                ple.fp8_lut,
            )
        };
        let h_ple_ptr = self.pf_scratch.as_ref().unwrap().h_ple_emb[0].host_ptr as *mut f32;
        let ple_host = unsafe { core::slice::from_raw_parts_mut(h_ple_ptr, b * Q4_D) };
        let h_mt_ptr = self.verify_snap.as_ref().unwrap().h_meta_toks.host_ptr as *mut i32;
        let d_metas_base = self.verify_snap.as_ref().unwrap().d_metas_packed.ptr;
        let h_mt_slice = unsafe { core::slice::from_raw_parts_mut(h_mt_ptr, VERIFY_FORWARD_WORDS) };
        let has_ssd = self.layers[1]
            .ple
            .as_ref()
            .and_then(|p| p.ssd_store.as_ref())
            .is_some();
        let mut ssd_reqs = [(0usize, 0usize); Q4_VERIFY_MAX_B * 16];
        for t in 0..b.min(Q4_VERIFY_MAX_B_SSOT) {
            if low_ir::q4_verify_tree_fork_at_split_1366_ir(is_tree, t as u64, eff_split_m as u64) {
                let (fp1, fp2) = ple_hist_states[eff_parent];
                self.ple_prev1 = fp1;
                self.ple_prev2 = fp2;
            }
            let s0 = toks[t] as i64;
            let s1 = self.ple_prev1;
            let s2 = self.ple_prev2;
            self.ple_prev2 = self.ple_prev1;
            self.ple_prev1 = s0;
            ple_hist_states[t] = (self.ple_prev1, self.ple_prev2);

            let rope_pos = low_ir::q4_verify_rope_pos_1366_ir(
                base_pos as u64,
                t as u64,
                eff_parent as u64,
                eff_split_m as u64,
            ) as usize;
            h_mt_slice[t * 2] = toks[t] as i32;
            h_mt_slice[t * 2 + 1] = rope_pos as i32;
            h_mt_slice[128 + t] = toks[t] as i32;

            if has_ssd {
                for h in 0..16usize {
                    let mixed = if low_ir::q4_verify_anchor_primary_1366_ir(h as u64) {
                        s0.wrapping_mul(m[0]) ^ s1.wrapping_mul(m[1])
                    } else {
                        s0.wrapping_mul(m[0]) ^ s1.wrapping_mul(m[1]) ^ s2.wrapping_mul(m[2])
                    };
                    let gid = mixed.rem_euclid(head_sizes[h]) + head_offsets[h];
                    ssd_reqs[t * 16 + h] = (
                        (gid / Q4_PLE_SHARD_ROWS) as usize,
                        (gid % Q4_PLE_SHARD_ROWS) as usize,
                    );
                }
            } else {
                let dst = &mut ple_host[t * Q4_D..(t + 1) * Q4_D];
                for h in 0..16usize {
                    let mixed = if low_ir::q4_verify_anchor_primary_1366_ir(h as u64) {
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
        }
        if has_ssd {
            if let Some(ssd) = self.layers[1]
                .ple
                .as_ref()
                .and_then(|p| p.ssd_store.as_ref())
            {
                ssd.gather_verify_window_with_anchor_f32(
                    &ssd_reqs[..b * 16],
                    &fp8_lut,
                    &mut ple_host[..b * Q4_D],
                )?;
            }
        }

        let pf = self.pf_scratch.as_ref().unwrap();
        let pf_tok_ids = pf.tok_ids.ptr;
        let pf_hc = pf.hc.ptr;
        let pf_ple_emb = pf.ple_emb.ptr;
        let logits_b = self.d_logits_c4.as_ref().unwrap().ptr;
        let _argmax_b = self.d_argmax_c4.as_ref().unwrap().ptr;

        h_mt_slice[32] = eff_parent as i32;
        h_mt_slice[33] = eff_split_m as i32;
        h_mt_slice[34] = 0;
        h_mt_slice[35] = 0;
        h_mt_slice[36] = 0; // tree_mode = 0 (legacy linear / #529 2-branch)
        h_mt_slice[128 + b] = -1;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    d_metas_base,
                    h_mt_ptr.cast(),
                    40 * 4,
                    self.ctx.compute_stream,
                ),
                "HtoDAsync(verify_metas_packed)",
            )?;
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    pf_tok_ids,
                    h_mt_ptr.add(128).cast(),
                    (b + 1) * 4,
                    self.ctx.compute_stream,
                ),
                "HtoDAsync(verify_tok_ids)",
            )?;
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    pf_ple_emb,
                    h_ple_ptr.cast(),
                    b * Q4_D * 4,
                    self.ctx.compute_stream,
                ),
                "HtoDAsync(verify_ple_emb)",
            )?;
        }

        // Capture/replay per-bucket CUDA Graph on slot 0 when 100% VRAM-resident (`~2.2 ms/win` saved!)
        let want_vf_sparse = low_ir::q4_verify_want_sparse_1366_ir(base_pos as u64, b as u64);
        if low_ir::q4_mtp_sparse_stale_1366_ir(self.verify_sparse_active, want_vf_sparse) {
            self.verify_sparse_active = want_vf_sparse;
            if let Some(vs) = &mut self.verify_snap {
                vs.clear_graphs();
            }
        }
        let dual_lut_on = self.ensure_dual_lut_step_1664(b)?;
        let use_graph = low_ir::q4_dual_lut_graph_allowed_1664_ir(
            self.active_slot as u64,
            self.spilled_layers as u64,
            dual_lut_on,
            self.graph_capture_failed,
            b as u64,
        ) && {
            #[cfg(test)]
            {
                !self.exact_cpu_topk_ref
            }
            #[cfg(not(test))]
            {
                true
            }
        };
        let use_prefix_graph = !use_graph
            && self.active_slot == 0
            && self.spilled_layers > 0
            && self.bevy_enabled
            && self.resident_layers > 0
            && !self.graph_capture_failed;
        let use_guided_body_graph =
            is_guided && (use_graph || use_prefix_graph) && self.resident_layers > 0;
        let par = self.ssm_parity as usize;
        let mut had_existing_prefix_graph = false;
        if use_prefix_graph || use_guided_body_graph {
            let has_pg = self
                .verify_snap
                .as_ref()
                .and_then(|vs| vs.verify_prefix_graphs[par].get(b).and_then(|g| g.as_ref()))
                .is_some();
            had_existing_prefix_graph = has_pg;
            if !has_pg {
                self.ctx.sync_compute()?;
                match CapturedGraphExec::capture(&self.ctx, |_| {
                    self.record_verify_forward_range(b, 0, self.resident_layers, true, false)
                }) {
                    Ok(g) => {
                        let vs = self.verify_snap.as_mut().unwrap();
                        vs.verify_prefix_graphs[par][b] = Some(g);
                        vs.verify_prefix_graph_captures += 1;
                    }
                    Err(e) => {
                        eprintln!(
                            "[Qwen4GpuEngine] Verify Prefix CUDA Graph capture disabled for b={b} ({e})"
                        );
                        self.graph_capture_failed = true;
                    }
                }
            }
        }
        if use_graph && !is_guided {
            let has_g = self
                .verify_snap
                .as_ref()
                .and_then(|vs| vs.verify_graphs[par].get(b).and_then(|g| g.as_ref()))
                .is_some();
            if !has_g {
                self.ctx.sync_compute()?;
                match CapturedGraphExec::capture(&self.ctx, |_| self.record_verify_forward(b)) {
                    Ok(g) => {
                        self.verify_snap.as_mut().unwrap().verify_graphs[par][b] = Some(g);
                    }
                    Err(e) => {
                        eprintln!(
                            "[Qwen4GpuEngine] Verify CUDA Graph capture disabled for b={b} ({e})"
                        );
                        self.graph_capture_failed = true;
                    }
                }
            }
        }
        // Issue #958: overlap same-window CPU row-mask construction ONLY on existing 40/40 VRAM-resident
        // single-slot CUDA Graph replay (`can_overlap_guided_verify_958`); first capture, capture failure,
        // spill (`spilled_layers > 0`), `slot != 0`, and post-2048 graph-clear re-capture stay in original order.
        let can_overlap_958 = can_overlap_guided_verify_958(
            use_graph,
            use_guided_body_graph,
            had_existing_prefix_graph,
            self.slot_masks.guided_verify_overlap_mode_958 == 2,
        );
        // `guided_resolved` stays alive strictly past `self.ctx.sync_compute()` (and on error paths
        // we explicitly sync before returning) so in-flight H2D transfers never read freed host buffers.
        let mut guided_resolved: Option<GuidedRowMasks> = None;
        let guided_used_cert_head = if is_guided {
            let has_pg = use_guided_body_graph
                && self
                    .verify_snap
                    .as_ref()
                    .and_then(|vs| vs.verify_prefix_graphs[par].get(b).and_then(|x| x.as_ref()))
                    .is_some();
            if has_pg {
                if can_overlap_958 {
                    if let Err(e) = self
                        .verify_snap
                        .as_ref()
                        .and_then(|vs| vs.verify_prefix_graphs[par].get(b).and_then(|x| x.as_ref()))
                        .unwrap()
                        .replay()
                    {
                        let _ = self.ctx.sync_compute();
                        return Err(e);
                    }
                    guided_resolved = Some(materialize_guided_row_masks_958(guided, d_len));
                    let row_masks = &guided_resolved.as_ref().unwrap().row_masks;
                    match self.record_verify_forward_range_with_head(
                        b,
                        self.resident_layers,
                        self.num_layers,
                        false,
                        true,
                        Some(row_masks),
                    ) {
                        Ok(used_cert) => used_cert,
                        Err(e) => {
                            let _ = self.ctx.sync_compute();
                            return Err(e);
                        }
                    }
                } else {
                    guided_resolved = Some(materialize_guided_row_masks_958(guided, d_len));
                    self.verify_snap
                        .as_ref()
                        .and_then(|vs| vs.verify_prefix_graphs[par].get(b).and_then(|x| x.as_ref()))
                        .unwrap()
                        .replay()?;
                    let row_masks = &guided_resolved.as_ref().unwrap().row_masks;
                    match self.record_verify_forward_range_with_head(
                        b,
                        self.resident_layers,
                        self.num_layers,
                        false,
                        true,
                        Some(row_masks),
                    ) {
                        Ok(used_cert) => used_cert,
                        Err(e) => {
                            let _ = self.ctx.sync_compute();
                            return Err(e);
                        }
                    }
                }
            } else {
                guided_resolved = Some(materialize_guided_row_masks_958(guided, d_len));
                let row_masks = &guided_resolved.as_ref().unwrap().row_masks;
                match self.record_verify_forward_range_with_head(
                    b,
                    0,
                    self.num_layers,
                    true,
                    true,
                    Some(row_masks),
                ) {
                    Ok(used_cert) => used_cert,
                    Err(e) => {
                        let _ = self.ctx.sync_compute();
                        return Err(e);
                    }
                }
            }
        } else if use_prefix_graph {
            if let Some(g) = self
                .verify_snap
                .as_ref()
                .and_then(|vs| vs.verify_prefix_graphs[par].get(b).and_then(|x| x.as_ref()))
            {
                g.replay()?;
                self.record_verify_forward_range(
                    b,
                    self.resident_layers,
                    self.num_layers,
                    false,
                    true,
                )?;
            } else {
                self.record_verify_forward(b)?;
            }
            false
        } else if use_graph {
            if let Some(g) = self
                .verify_snap
                .as_ref()
                .and_then(|vs| vs.verify_graphs[par].get(b).and_then(|x| x.as_ref()))
            {
                g.replay()?;
            } else {
                self.record_verify_forward(b)?;
            }
            false
        } else {
            self.record_verify_forward(b)?;
            false
        };
        if let Some(df2) = &mut self.dflash2 {
            if df2.aux_overlap_c1_eligible(b) {
                df2.mark_aux_precomputed_c1(b);
            }
        }
        if dual_lut_on {
            self.enqueue_dual_lut_window_ids_dtoh_1664()?;
        }

        self.ctx.sync_compute()?;
        let (emitted, acc, win_m, last_row) = if !is_guided
            && self.sampling_temp > 0.0
            && !self.allow_bitset_active
        {
            // Exact Lossless Speculative Rejection Sampling (Leviathan et al. 2023 / Chen et al. 2023):
            // Preserves 100% exact target `softmax(logits / temp)` + `top_p` distribution (`0` bias!).
            let mut em = Vec::with_capacity(b);
            let mut acc_cnt = 0usize;
            for (t, &x_draft) in drafts
                .iter()
                .enumerate()
                .take(d_len.min(Q4_VERIFY_MAX_B_SSOT))
            {
                let (p_pmf, extra_opt) = self.build_target_pmf_from_pinned(t);
                let p_x = p_pmf
                    .iter()
                    .find(|&&(tid, _)| tid == x_draft)
                    .map(|&(_, p)| p)
                    .or_else(|| extra_opt.filter(|&(tid, _)| tid == x_draft).map(|(_, p)| p))
                    .unwrap_or(0.0);
                let q_pmf_opt: Option<&[(u32, f32)]> = if let Some(df2) = &self.dflash2 {
                    df2.last_q_pmfs.get(t).map(Vec::as_slice)
                } else if self.mtp.is_some() {
                    self.last_mtp_q_pmfs.get(t).map(Vec::as_slice)
                } else {
                    None
                };
                let q_x = q_pmf_opt
                    .and_then(|qp| qp.iter().find(|&&(tid, _)| tid == x_draft).map(|&(_, p)| p))
                    .unwrap_or(1.0)
                    .max(1e-12);
                let accept_prob = if q_pmf_opt.is_none() {
                    p_x.min(1.0)
                } else {
                    (p_x / q_x).min(1.0)
                };
                let u_acc = Self::splitmix64_u01(
                    self.sampling_seed,
                    ((base_pos + t) as u64).wrapping_mul(0xA24B_AED4),
                );
                if u_acc < accept_prob {
                    em.push(x_draft);
                    acc_cnt += 1;
                } else {
                    let mut resid: Vec<(u32, f32)> = Vec::with_capacity(p_pmf.len());
                    let mut r_sum = 0.0f32;
                    for &(ytok, py) in &p_pmf {
                        let qy = if let Some(qp) = q_pmf_opt {
                            qp.iter()
                                .find(|&&(tid, _)| tid == ytok)
                                .map_or(0.0, |&(_, p)| p)
                        } else if ytok == x_draft {
                            1.0
                        } else {
                            0.0
                        };
                        let diff = (py - qy).max(0.0);
                        if diff > 0.0 {
                            resid.push((ytok, diff));
                            r_sum += diff;
                        }
                    }
                    let bonus = if r_sum > 1e-12 {
                        let u_res = Self::splitmix64_u01(
                            self.sampling_seed,
                            ((base_pos + t) as u64).wrapping_mul(0x9FB2_1C65),
                        );
                        let target = u_res * r_sum;
                        let mut run = 0.0f32;
                        let mut pick = resid[0].0;
                        for (ri, &(ytok, w)) in resid.iter().enumerate() {
                            run += w;
                            if low_ir::q4_verify_pmf_pick_1366_ir(
                                target < run,
                                ri as u64,
                                resid.len() as u64,
                            ) {
                                pick = ytok;
                                break;
                            }
                        }
                        pick
                    } else {
                        self.sample_row_from_pinned(t, base_pos + t)
                    };
                    em.push(bonus);
                    break;
                }
            }
            if low_ir::q4_verify_full_linear_accept_1366_ir(false, acc_cnt as u64, d_len as u64) {
                let bonus = self.sample_row_from_pinned(d_len, base_pos + d_len);
                em.push(bonus);
            }
            (em, acc_cnt, false, acc_cnt)
        } else {
            let mut preds_i32 = [0i32; Q4_VERIFY_MAX_B];
            unsafe {
                let hp = self.verify_snap.as_ref().unwrap().h_preds_pinned.host_ptr as *const i32;
                for (i, slot) in preds_i32
                    .iter_mut()
                    .take(b.min(Q4_VERIFY_MAX_B_SSOT))
                    .enumerate()
                {
                    *slot = core::ptr::read_volatile(hp.add(i));
                }
            }
            if let Some(resolved) = &guided_resolved {
                for (i, fopt) in resolved
                    .forced_toks
                    .iter()
                    .enumerate()
                    .take(b.min(Q4_VERIFY_MAX_B_SSOT))
                {
                    if let Some(ftok) = fopt {
                        preds_i32[i] = *ftok as i32;
                    }
                }
            }
            if !is_tree {
                let mut acc_cnt = 0usize;
                while low_ir::q4_verify_acc_match_1366_ir(
                    acc_cnt as u64,
                    d_len as u64,
                    acc_cnt < d_len && preds_i32[acc_cnt] as u32 == drafts[acc_cnt],
                ) {
                    acc_cnt += 1;
                }
                let k_keep = acc_cnt + 1;
                let em: Vec<u32> = preds_i32[..k_keep].iter().map(|&x| x as u32).collect();
                (em, acc_cnt, false, acc_cnt)
            } else {
                let mut trunk_acc = 0usize;
                while low_ir::q4_verify_acc_match_1366_ir(
                    trunk_acc as u64,
                    eff_parent as u64,
                    trunk_acc < eff_parent && preds_i32[trunk_acc] as u32 == toks[trunk_acc + 1],
                ) {
                    trunk_acc += 1;
                }
                if low_ir::q4_mtp_commit_has_more_1366_ir(trunk_acc as u64, eff_parent as u64) {
                    let em: Vec<u32> = preds_i32[..=trunk_acc].iter().map(|&x| x as u32).collect();
                    (em, trunk_acc, false, trunk_acc)
                } else {
                    let fork_pred = preds_i32[eff_parent] as u32;
                    if !low_ir::q4_mtp_graph_key_stale_1366_ir(
                        fork_pred as u64,
                        toks[eff_parent + 1] as u64,
                    ) {
                        let mut r = eff_parent + 1;
                        while low_ir::q4_verify_branch_match_1366_ir(
                            r as u64,
                            eff_split_m as u64,
                            r + 1 < eff_split_m && preds_i32[r] as u32 == toks[r + 1],
                        ) {
                            r += 1;
                        }
                        let em: Vec<u32> = preds_i32[..=r].iter().map(|&x| x as u32).collect();
                        (em, r, false, r)
                    } else if !low_ir::q4_mtp_graph_key_stale_1366_ir(
                        fork_pred as u64,
                        toks[eff_split_m] as u64,
                    ) {
                        let mut r = eff_split_m;
                        while low_ir::q4_verify_branch_match_1366_ir(
                            r as u64,
                            b as u64,
                            r + 1 < b && preds_i32[r] as u32 == toks[r + 1],
                        ) {
                            r += 1;
                        }
                        let acc_m = (r - eff_split_m) + 1;
                        let acc_cnt = eff_parent + acc_m;
                        let mut em: Vec<u32> = Vec::with_capacity(acc_cnt + 1);
                        for &x in preds_i32[..=eff_parent].iter().take(Q4_VERIFY_MAX_B_SSOT) {
                            em.push(x as u32);
                        }
                        for &x in preds_i32[eff_split_m..=r].iter().take(Q4_VERIFY_MAX_B_SSOT) {
                            em.push(x as u32);
                        }
                        (em, acc_cnt, true, r)
                    } else {
                        let em: Vec<u32> =
                            preds_i32[..=eff_parent].iter().map(|&x| x as u32).collect();
                        (em, eff_parent, false, eff_parent)
                    }
                }
            }
        };
        let k_keep = Self::checked_verify_k_keep_1366(acc + 1, b, base_pos, self.max_ctx)?;
        let row_of = |j: usize| -> usize {
            low_ir::q4_verify_tree_row_of_1366_ir(
                win_m,
                j as u64,
                eff_parent as u64,
                eff_split_m as u64,
            ) as usize
        };
        self.observe_tok_slice(&emitted);
        self.pos = base_pos + k_keep;
        let (p1, p2) = ple_hist_states[last_row];
        self.ple_prev1 = p1;
        self.ple_prev2 = p2;

        // Commit ONLY the `k_keep = acc + 1` accepted target positions into DFlash2's KV ring,
        // and copy the last accepted token's logits into `self.d_logits` for `read_logits()`.
        if self.dflash2.is_some() {
            let mut kept_toks = [0u32; Q4_VERIFY_MAX_B];
            for (j, slot) in kept_toks
                .iter_mut()
                .take(k_keep.min(Q4_VERIFY_MAX_B_SSOT))
                .enumerate()
            {
                *slot = toks[row_of(j)];
            }
            let head_ref = self.target_head_ref();
            if let Some(df2) = &mut self.dflash2 {
                df2.note_tokens(&kept_toks[..k_keep], head_ref)?;
                if win_m {
                    let acc_m = k_keep - (eff_parent + 1);
                    df2.compact_branch_taps(eff_parent + 1, eff_split_m, acc_m)?;
                }
                df2.commit_taps(k_keep)?;
            }
        }
        if low_ir::q4_verify_mtp_needs_sync_1366_ir(self.mtp.is_some(), acc as u64) {
            if low_ir::q4_verify_mtp_branch_commit_split_1366_ir(
                win_m,
                acc as u64,
                eff_parent as u64,
            ) {
                let n_trunk = eff_parent + 1;
                self.enqueue_mtp_pending(pf_hc, &emitted[..n_trunk])?;
                self.enqueue_mtp_pending(
                    pf_hc + (eff_split_m * Q4_HC_D * 4) as u64,
                    &emitted[n_trunk..acc],
                )?;
            } else {
                self.enqueue_mtp_pending(pf_hc, &emitted[..acc])?;
            }
        }
        let pf_x = self.pf_scratch.as_ref().unwrap().x.ptr;
        // Single-source-of-truth `used_cert_head` (`#953`): guided path receives the exact boolean
        // returned by `record_verify_forward_range_with_head` (so `non_forced == 3` can never drift!).
        let used_cert_head = if is_guided {
            guided_used_cert_head
        } else {
            !self.allow_bitset_active
                && !self.certified_rounding
                && (self.sampling_temp > 0.0
                    || (self.cert_head.is_some() && matches!(self.lm_head, DenseWeight::Bf16(_))))
        };
        let mut dirty_allow_bitset = false;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                    self.d_hc.ptr,
                    pf_hc + (last_row * Q4_HC_D * 4) as u64,
                    Q4_HC_D * 4,
                    self.ctx.compute_stream,
                ),
                "DtoD(verify_hc_keep)",
            )?;
            if used_cert_head {
                check_cu(
                    (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                        self.d_last_logits_x.ptr,
                        pf_x + (last_row * Q4_D * 4) as u64,
                        Q4_D * 4,
                        self.ctx.compute_stream,
                    ),
                    "DtoD(verify_last_x_keep)",
                )?;
                if is_guided {
                    let row_bs: Option<crate::grammar::AllowBitset> = guided_resolved
                        .as_ref()
                        .and_then(|g| g.row_masks.get(last_row))
                        .and_then(|m| m.clone())
                        .or_else(|| {
                            guided_resolved
                                .as_ref()
                                .and_then(|g| g.forced_toks.get(last_row))
                                .and_then(|&f| f)
                                .map(|ftok| {
                                    let mut bs = crate::grammar::AllowBitset::new_empty(Q4_VOCAB);
                                    bs.allow(ftok as usize);
                                    bs
                                })
                        });
                    if let (Some(bs), Some(db_snap)) = (row_bs, &self.d_logits_dirty_allow_bitset) {
                        check_cu(
                            (self.ctx.api.cuMemcpyHtoD_v2)(
                                db_snap.ptr,
                                bs.as_u32_slice().as_ptr().cast(),
                                bs.byte_len(),
                            ),
                            "cuMemcpyHtoD(guided_logits_dirty_allow_bitset)",
                        )?;
                        dirty_allow_bitset = true;
                    }
                }
            } else {
                check_cu(
                    (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                        self.d_logits.ptr,
                        logits_b + (last_row * Q4_VOCAB * 4) as u64,
                        Q4_VOCAB * 4,
                        self.ctx.compute_stream,
                    ),
                    "DtoD(verify_logits_keep)",
                )?;
                // If dense guided verify committed a uniquely forced row (whose row skipped
                // `mask_logits_allow_bitset`), apply its 1-bit `AllowBitset` + `forbid_thinking`
                // so `read_logits()` matches masked dense logits 0-ULP across the entire vocab!
                if is_guided
                    && guided_resolved
                        .as_ref()
                        .and_then(|g| g.row_masks.get(last_row))
                        .is_some_and(Option::is_none)
                {
                    if let (Some(ftok), Some(db_snap)) = (
                        guided_resolved
                            .as_ref()
                            .and_then(|g| g.forced_toks.get(last_row))
                            .and_then(|&f| f),
                        &self.d_logits_dirty_allow_bitset,
                    ) {
                        let mut bs = crate::grammar::AllowBitset::new_empty(Q4_VOCAB);
                        bs.allow(ftok as usize);
                        check_cu(
                            (self.ctx.api.cuMemcpyHtoD_v2)(
                                db_snap.ptr,
                                bs.as_u32_slice().as_ptr().cast(),
                                bs.byte_len(),
                            ),
                            "cuMemcpyHtoD(guided_dense_forced_bitset)",
                        )?;
                        let mut lg = self.d_logits.ptr;
                        let mut aw = db_snap.ptr;
                        let mut m_args: [*mut c_void; 2] = [
                            (&mut lg as *mut CUdeviceptr).cast(),
                            (&mut aw as *mut CUdeviceptr).cast(),
                        ];
                        self.launch(
                            self.fns.mask_logits_allow_bitset,
                            (Q4_VOCAB / 256) as u32,
                            1,
                            256,
                            &mut m_args,
                        )?;
                        if self.forbid_thinking {
                            let neg_inf_src = self.h_step_meta.host_ptr.add(8).cast();
                            let dst = self.d_logits.ptr
                                + (crate::qwen_bpe::QWEN_TOK_THINK_OPEN as usize * 4) as u64;
                            check_cu(
                                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                    dst,
                                    neg_inf_src,
                                    4,
                                    self.ctx.compute_stream,
                                ),
                                "cuMemcpyHtoDAsync(guided_dense_forced_forbid)",
                            )?;
                        }
                    }
                }
            }
        }
        self.logits_dirty.set(used_cert_head);
        self.logits_dirty_forbid
            .set(used_cert_head && self.forbid_thinking);
        self.logits_dirty_allow_bitset.set(dirty_allow_bitset);
        if dual_lut_on {
            let n_acc_rows =
                low_ir::q4_accepted_verify_rows_1664_ir(is_tree, acc as u64, b as u64) as usize;
            self.step_dual_lut_hot_promotion_1664(n_acc_rows)?;
        }

        // Zero-Copy Dual-Parity Verify State Commit/Rollback (`0 B` SSM DtoD on BOTH full & partial accept!):
        // - `record_verify_forward` keeps `ssm_state` untouched (`P_par`) and writes speculative post-`b` SSM state into `gdn_ssm0` (`P_{1-par}`).
        // - On linear full accept (`!is_tree && acc == d_len` on slot 0): O(1) CPU pointer swap `ssm_state <-> gdn_ssm0` + `ssm_parity ^= 1` (`0 B` GDDR7 copied, `0` launches!).
        // - On partial / 2-branch tree accept: upload 16B `[eff_parent, eff_split_m, win_m, last_row]` and replay `rollback_graphs[par][k_keep]` (`0` graph re-captures!).
        let use_state_graph = low_ir::q4_dual_lut_graph_allowed_1664_ir(
            self.active_slot as u64,
            self.spilled_layers as u64,
            dual_lut_on,
            self.graph_capture_failed,
            b as u64,
        );
        if low_ir::q4_verify_full_linear_accept_1366_ir(is_tree, acc as u64, d_len as u64) {
            if low_ir::q4_verify_is_slot0_1366_ir(self.active_slot as u64) {
                self.swap_ssm_with_verify_snap();
                self.ssm_parity ^= 1;
            } else {
                self.record_commit_verify_ssm()?;
            }
        } else {
            unsafe {
                let h_rb = h_mt_ptr.add(VERIFY_FORWARD_WORDS);
                core::ptr::write_volatile(h_rb, eff_parent as i32);
                core::ptr::write_volatile(h_rb.add(1), eff_split_m as i32);
                core::ptr::write_volatile(h_rb.add(2), i32::from(win_m));
                core::ptr::write_volatile(h_rb.add(3), last_row as i32);
                check_cu(
                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                        d_metas_base + 32 * 4,
                        h_rb.cast(),
                        16,
                        self.ctx.compute_stream,
                    ),
                    "HtoDAsync(verify_rb_tree_meta)",
                )?;
            }
            let par = self.ssm_parity as usize;
            if use_state_graph {
                let has_rg = self
                    .verify_snap
                    .as_ref()
                    .and_then(|vs| vs.rollback_graphs[par].get(k_keep).and_then(|g| g.as_ref()))
                    .is_some();
                if !has_rg {
                    self.ctx.sync_compute()?;
                    match CapturedGraphExec::capture(&self.ctx, |_| {
                        self.record_verify_rollback(k_keep)
                    }) {
                        Ok(g) => {
                            self.verify_snap.as_mut().unwrap().rollback_graphs[par][k_keep] =
                                Some(g);
                        }
                        Err(e) => {
                            eprintln!(
                                "[Qwen4GpuEngine] Rollback CUDA Graph capture disabled for k_keep={k_keep} ({e})"
                            );
                            self.graph_capture_failed = true;
                        }
                    }
                }
            }
            if use_state_graph {
                if let Some(rg) = self
                    .verify_snap
                    .as_ref()
                    .and_then(|vs| vs.rollback_graphs[par].get(k_keep).and_then(|x| x.as_ref()))
                {
                    rg.replay()?;
                } else {
                    self.record_verify_rollback(k_keep)?;
                }
            } else {
                self.record_verify_rollback(k_keep)?;
            }
        }
        Ok((emitted, acc, win_m))
    }

    pub(crate) fn swap_ssm_with_verify_snap(&mut self) {
        let Some(vsnap) = self.verify_snap.as_mut() else {
            return;
        };
        let mut g_idx = 0usize;
        for l in &mut self.layers {
            if let AttnLayerGpu::Gdn { ssm_state, .. } = &mut l.attn {
                core::mem::swap(ssm_state, &mut vsnap.gdn_ssm0[g_idx]);
                g_idx += 1;
            }
        }
    }

    pub(crate) fn ensure_canonical_ssm_parity(&mut self) -> Result<(), String> {
        if low_ir::ms_needs_canonical_ssm_parity_1115_ir(self.ssm_parity as u64) {
            self.swap_ssm_with_verify_snap();
            self.record_commit_verify_ssm()?;
            self.ssm_parity = 0;
        }
        Ok(())
    }

    pub(crate) fn record_commit_verify_ssm(&self) -> Result<(), String> {
        let vsnap = self.verify_snap.as_ref().unwrap();
        let mut g_idx = 0usize;
        for l in &self.layers {
            if let AttnLayerGpu::Gdn { ssm_state, .. } = &l.attn {
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                            ssm_state.ptr,
                            vsnap.gdn_ssm0[g_idx].ptr,
                            ssm_state.byte_len,
                            self.ctx.compute_stream,
                        ),
                        "DtoD(commit_gdn_ssm0)",
                    )?;
                }
                g_idx += 1;
            }
        }
        Ok(())
    }

    /// Position-independent (`d_metas_packed` device-resident) GDN/QSA/PLE state rollback for `k_keep = acc + 1` (`1..=15`).
    pub(crate) fn record_verify_rollback(&self, k_keep: usize) -> Result<(), String> {
        let acc = k_keep - 1;
        let k_keep_i32 = k_keep as i32;
        let vsnap = self.verify_snap.as_ref().unwrap();
        let d_metas_base = vsnap.d_metas_packed.ptr;
        if !low_ir::ms_slot_is_extra_1115_ir(self.active_slot as u64) {
            let par = self.ssm_parity as usize;
            let mut rbm = vsnap.d_rb_meta.ptr;
            let mut sm = d_metas_base;
            let mut kk = k_keep_i32;
            let mut a_cq: [*mut c_void; 3] = [
                (&mut rbm as *mut CUdeviceptr).cast(),
                (&mut sm as *mut CUdeviceptr).cast(),
                (&mut kk as *mut i32).cast(),
            ];
            self.launch(
                self.fns.rb_conv_qsa_all,
                32,
                (self.num_layers + 1) as u32,
                256,
                &mut a_cq,
            )?;

            let mut rbg = vsnap.d_rb_gdn[par].ptr;
            let mut sm2 = d_metas_base;
            let mut a_ssm: [*mut c_void; 3] = [
                (&mut rbg as *mut CUdeviceptr).cast(),
                (&mut sm2 as *mut CUdeviceptr).cast(),
                (&mut kk as *mut i32).cast(),
            ];
            return self.launch(
                self.fns.rb_gdn_ssm_all,
                64,
                self.num_gdn_layers as u32,
                256,
                &mut a_ssm,
            );
        }
        if let Some(ple) = &self.layers[1].ple {
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                        ple.conv_hist4.ptr,
                        vsnap.ple_snaps[acc].ptr,
                        ple.conv_hist4.byte_len,
                        self.ctx.compute_stream,
                    ),
                    "DtoD(restore_ple)",
                )?;
            }
        }
        let mut g_idx = 0usize;
        let mut q_idx = 0usize;
        for l in &self.layers {
            match &l.attn {
                AttnLayerGpu::Gdn {
                    a_log,
                    dt_bias,
                    conv_state,
                    ssm_state,
                    ..
                } => {
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                conv_state.ptr,
                                vsnap.gdn_conv0[g_idx].ptr,
                                conv_state.byte_len,
                                self.ctx.compute_stream,
                            ),
                            "DtoD(restore_gdn_conv0)",
                        )?;
                    }
                    let mut qi_ptr = vsnap.saved_qkv_in[g_idx].ptr;
                    let mut cs = conv_state.ptr;
                    let mut sp_unused = 0i32;
                    let mut kk = k_keep_i32;
                    let mut sm = d_metas_base;
                    let mut snap_null: CUdeviceptr = 0;
                    let mut acc_cm: [*mut c_void; 6] = [
                        (&mut qi_ptr as *mut CUdeviceptr).cast(),
                        (&mut cs as *mut CUdeviceptr).cast(),
                        (&mut sp_unused as *mut i32).cast(),
                        (&mut kk as *mut i32).cast(),
                        (&mut sm as *mut CUdeviceptr).cast(),
                        (&mut snap_null as *mut CUdeviceptr).cast(),
                    ];
                    self.launch(self.fns.pf_gdn_conv_commit, 32, 1, 256, &mut acc_cm)?;
                    let mut qn = vsnap.saved_qkv_norm[g_idx].ptr;
                    let mut ar = vsnap.saved_a[g_idx].ptr;
                    let mut br = vsnap.saved_b[g_idx].ptr;
                    let mut al = a_log.ptr;
                    let mut db = dt_bias.ptr;
                    let mut ss_in_null: CUdeviceptr = 0;
                    let mut ss = ssm_state.ptr;
                    let mut ro_null: CUdeviceptr = 0;
                    let mut sm_null: CUdeviceptr = 0;
                    let mut av: [*mut c_void; 10] = [
                        (&mut qn as *mut CUdeviceptr).cast(),
                        (&mut ar as *mut CUdeviceptr).cast(),
                        (&mut br as *mut CUdeviceptr).cast(),
                        (&mut al as *mut CUdeviceptr).cast(),
                        (&mut db as *mut CUdeviceptr).cast(),
                        (&mut ss_in_null as *mut CUdeviceptr).cast(),
                        (&mut ss as *mut CUdeviceptr).cast(),
                        (&mut ro_null as *mut CUdeviceptr).cast(),
                        (&mut kk as *mut i32).cast(),
                        (&mut sm_null as *mut CUdeviceptr).cast(),
                    ];
                    self.launch(self.fns.gdn_verify_8col, 256, 1, 256, &mut av)?;
                    g_idx += 1;
                }
                AttnLayerGpu::Qsa {
                    index_qk_proj,
                    idx_raw_k_ring,
                    ..
                } => {
                    if index_qk_proj.is_some() {
                        unsafe {
                            check_cu(
                                (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                    idx_raw_k_ring.ptr,
                                    vsnap.qsa_idx_ring0[q_idx].ptr,
                                    idx_raw_k_ring.byte_len,
                                    self.ctx.compute_stream,
                                ),
                                "DtoD(restore_qsa_ring0)",
                            )?;
                        }
                        let mut ip = vsnap.saved_idx_proj[q_idx].ptr;
                        let mut irk = idx_raw_k_ring.ptr;
                        let mut sm = d_metas_base;
                        let mut kk = k_keep_i32;
                        let mut snap_null: CUdeviceptr = 0;
                        let mut arc: [*mut c_void; 5] = [
                            (&mut ip as *mut CUdeviceptr).cast(),
                            (&mut irk as *mut CUdeviceptr).cast(),
                            (&mut sm as *mut CUdeviceptr).cast(),
                            (&mut kk as *mut i32).cast(),
                            (&mut snap_null as *mut CUdeviceptr).cast(),
                        ];
                        self.launch(self.fns.vf_qsa_idx_ring_commit, 1, 1, 128, &mut arc)?;
                    }
                    q_idx += 1;
                }
            }
        }
        Ok(())
    }

    /// Position-independent 40-layer speculative forward verification pass (`b` tokens),
    /// safe for per-bucket CUDA Graph capture (`b in {2, 3, 5, 8, ...}`).
    pub(crate) fn record_verify_forward(&self, b: usize) -> Result<(), String> {
        self.record_verify_forward_range(b, 0, self.num_layers, true, true)
    }

    pub(crate) fn record_verify_forward_range(
        &self,
        b: usize,
        l_start: usize,
        l_end: usize,
        include_embed: bool,
        include_tail: bool,
    ) -> Result<(), String> {
        let _ = self.record_verify_forward_range_with_head(
            b,
            l_start,
            l_end,
            include_embed,
            include_tail,
            None,
        )?;
        Ok(())
    }

    /// Returns `Ok(true)` iff the guided head bypassed dense `lm_head_launch` into `logits_b`
    /// (`non_forced == 0` or `CertHead` masked path), so callers preserve `d_last_logits_x` +
    /// `d_logits_dirty_allow_bitset` with zero threshold drift (`#953`).
    pub(crate) fn record_verify_forward_range_with_head(
        &self,
        b: usize,
        l_start: usize,
        l_end: usize,
        include_embed: bool,
        include_tail: bool,
        guided_row_masks: Option<&[Option<crate::grammar::AllowBitset>]>,
    ) -> Result<bool, String> {
        let pf = self.pf_scratch.as_ref().unwrap();
        pf.x_q8_src.set(0);
        let pf_tok_ids = pf.tok_ids.ptr;
        let pf_hc = pf.hc.ptr;
        let pf_hc_norm = pf.hc_norm.ptr;
        let pf_hc_low = pf.hc_low.ptr;
        let pf_hc_inj = pf.hc_inj.ptr;
        let pf_x = pf.x.ptr;
        let pf_branch = pf.branch.ptr;
        let pf_ple_emb = pf.ple_emb.ptr;
        let pf_ple_key = pf.ple_key.ptr;
        let pf_ple_val = pf.ple_val.ptr;
        let pf_qkv = pf.qkv.ptr;
        let pf_qkv_norm = pf.qkv_norm.ptr;
        let pf_z = pf.z.ptr;
        let pf_attn_raw = pf.attn_raw.ptr;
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
        let logits_b = self.d_logits_c4.as_ref().unwrap().ptr;
        let argmax_b = self.verify_snap.as_ref().unwrap().h_preds_pinned.dev_ptr;
        let d_metas_base = self.verify_snap.as_ref().unwrap().d_metas_packed.ptr;
        let b_i32 = b as i32;

        if include_embed {
            self.launch_pf_embed_hc4_rows(pf_tok_ids, pf_hc, b)?;
        }

        // Shape-only dispatch: captured graphs are cached by verify width and parity.
        // Process-constant so a cached graph cannot change its dispatch on replay.
        let wide_cache =
            low_ir::mtp_wide_cache_1116_ir(self.l2_cache_bytes as u64, self.adaptive_q6);
        let fast_b8 = low_ir::mtp_fast_b8_1116_ir(self.use_sh_overlap, wide_cache, b as u64);
        let parallel_idx = fast_b8 && !self.verify_sparse_active;
        let mut pending_join = false;
        let run_hc_b = |hc: &HyperConnGpu, fold: bool, join: bool| -> Result<(), String> {
            let (fuse_q, is_fp8) = match &hc.mix_down {
                DenseWeight::BlockQuant(bq) => (true, bq.fmt == dense_quant::Q4DenseFmt::Fp8),
                _ => (false, false),
            };
            let mut st = pf_hc;
            let mut br = low_ir::q4_vf_select_u64_1366_ir(fold, pf_branch, 0);
            let mut ij = low_ir::q4_vf_select_u64_1366_ir(fold, pf_hc_inj, 0);
            let mut gm = hc.hc_norm.ptr;
            let mut dst = pf_hc_norm;
            let mut zc = self.zero_centered | low_ir::q4_vf_hc_fp8_bit_1366_ir(is_fp8) as i32;
            let mut xqo = low_ir::q4_vf_select_u64_1366_ir(fuse_q, pf_flist_xq, 0);
            let mut xsco = low_ir::q4_vf_select_u64_1366_ir(fuse_q, pf_flist_xsc, 0);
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
            if join {
                debug_assert!(fold);
                let mut sh = pf_sh_out;
                let mut sg = pf_sh_gate;
                let mut args = [std::ptr::null_mut(); 10];
                args[..8].copy_from_slice(&a_norm);
                args[8] = (&mut sh as *mut CUdeviceptr).cast();
                args[9] = (&mut sg as *mut CUdeviceptr).cast();
                self.launch_pdl(self.fns.hc_norm4_join, 4, b as u32, 256, &mut args)?;
            } else {
                self.launch_pdl(self.fns.hc_norm4, 4, b as u32, 256, &mut a_norm)?;
            }
            if let Some(pf_ref) = self.pf_scratch.as_ref() {
                pf_ref
                    .x_q8_src
                    .set(low_ir::q4_vf_select_u64_1366_ir(fuse_q, pf_hc_norm, 0));
                pf_ref.x_quant_fmt.set(low_ir::q4_vf_select_u64_1366_ir(
                    fuse_q,
                    low_ir::q4_vf_hc_quant_fmt_1366_ir(is_fp8),
                    (-1i32) as u32 as u64,
                ) as u32 as i32);
            }
            match (&hc.mix_down, &hc.mix_up) {
                (DenseWeight::Bf16(md_buf), DenseWeight::Bf16(mu_buf)) => {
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
                        low_ir::q4_vf_select_u64_1366_ir(hc.block_inj.is_some(), pf_hc_inj, 0),
                        pf_x,
                        b_i32,
                    )?;
                }
                _ => return Err("unsupported mixed HyperConnGpu weights in verify".into()),
            }
            if let Some(pf_ref) = self.pf_scratch.as_ref() {
                pf_ref.x_q8_src.set(0);
                pf_ref.x_quant_fmt.set(-1);
            }
            Ok(())
        };

        let vsnap = self.verify_snap.as_ref().unwrap();
        let max_tile_slots = (b * Q4_TOP_K).min(Q4_EXP) as u32;
        let mut gi = (0..l_start)
            .filter(|&i| matches!(self.layers[i].attn, AttnLayerGpu::Gdn { .. }))
            .count();
        let mut qi = (0..l_start)
            .filter(|&i| matches!(self.layers[i].attn, AttnLayerGpu::Qsa { .. }))
            .count();
        let mut df2_aux_forked = false;

        for l in l_start..l_end.min(self.num_layers) {
            let fold_here = l > 0 && self.layers[l].ple.is_some();
            if fold_here {
                self.fold_before_ple(pf_hc, pf_branch, 0, 0, 0, pf_hc_inj, 0, b as i32)?;
            }
            if let Some(ple) = &self.layers[l].ple {
                self.gemv_b8(
                    ple.key_proj.ptr,
                    pf_ple_emb,
                    pf_ple_key,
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
                {
                    let mut hc = pf_hc;
                    let mut kr = pf_ple_key;
                    let mut vr = pf_ple_val;
                    let mut nk = ple.norm_key.ptr;
                    let mut nq = ple.norm_query.ptr;
                    let mut nc = ple.norm_conv.ptr;
                    let mut cw = ple.conv_w.ptr;
                    let mut ch = ple.conv_hist4.ptr;
                    let mut rbm = vsnap.d_rb_meta.ptr;
                    let mut sm = d_metas_base;
                    let mut bb = b_i32;
                    let mut zc = self.zero_centered;
                    let mut a_ple: [*mut c_void; 12] = [
                        (&mut hc as *mut CUdeviceptr).cast(),
                        (&mut kr as *mut CUdeviceptr).cast(),
                        (&mut vr as *mut CUdeviceptr).cast(),
                        (&mut nk as *mut CUdeviceptr).cast(),
                        (&mut nq as *mut CUdeviceptr).cast(),
                        (&mut nc as *mut CUdeviceptr).cast(),
                        (&mut cw as *mut CUdeviceptr).cast(),
                        (&mut ch as *mut CUdeviceptr).cast(),
                        (&mut rbm as *mut CUdeviceptr).cast(),
                        (&mut sm as *mut CUdeviceptr).cast(),
                        (&mut bb as *mut i32).cast(),
                        (&mut zc as *mut i32).cast(),
                    ];
                    self.launch_pdl(self.fns.vf_ple_gate_conv_batch, 4, 1, 256, &mut a_ple)?;
                }
            }

            run_hc_b(&self.layers[l].attn_hc, l > 0 && !fold_here, pending_join)?;
            pending_join = false;
            if let Some(df2) = &self.dflash2 {
                df2.maybe_record_layer_tap(l, false, pf_hc, pf_hc_norm, pf_x, 0, b)?;
                if df2.maybe_fork_aux_c1(l, false, b)? {
                    df2_aux_forked = true;
                }
            }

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
                    let qkv_save = vsnap.saved_qkv_in[gi].ptr;
                    let a_save = vsnap.saved_a[gi].ptr;
                    let b_save = vsnap.saved_b[gi].ptr;
                    let _ = pf_qkv;
                    let fuse_in_i8 = b > 1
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
                        a_save,
                        b_save,
                        32,
                        32,
                        Q4_D as i32,
                        b_i32,
                        0,
                        0,
                        low_ir::q4_vf_select_u64_1366_ir(fuse_in_i8, pf_flist_xq, 0),
                        low_ir::q4_vf_select_u64_1366_ir(fuse_in_i8, pf_flist_xsc, 0),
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
                            let (xq_p, xs_p) = if low_ir::q4_vf_bq_non_fp8_batch_1366_ir(
                                b as u64,
                                bq_qkv.fmt == dense_quant::Q4DenseFmt::Fp8,
                            ) {
                                self.ensure_verify_xq_i8(pf_x, Q4_D as i32, b_i32)?
                            } else {
                                (0, 0)
                            };
                            self.gemv_bq_multi4_launch(
                                (bq_qkv, qkv_save, 8192),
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
                                qkv_save,
                                8192,
                                Q4_D as i32,
                                b_i32,
                                0,
                            )?;
                            self.gemv_dense_b8(in_proj_z, pf_x, pf_z, 4096, Q4_D as i32, b_i32, 0)?;
                        }
                    }
                    // 2D token-parallel Conv1d+L2Norm + fused pre-commit `gdn_conv0` snapshot + 512-CTA 8-Col GDN Verify!
                    let qkv_norm_save = vsnap.saved_qkv_norm[gi].ptr;
                    let _ = pf_qkv_norm;
                    {
                        let mut qi_ptr = qkv_save;
                        let mut cw = conv_w.ptr;
                        let mut cs = conv_state.ptr;
                        let mut qo = qkv_norm_save;
                        let mut sp_unused = 0i32;
                        let mut bb = b_i32;
                        let mut sm = d_metas_base;
                        let mut csnap = vsnap.gdn_conv0[gi].ptr;
                        let mut ac: [*mut c_void; 8] = [
                            (&mut qi_ptr as *mut CUdeviceptr).cast(),
                            (&mut cw as *mut CUdeviceptr).cast(),
                            (&mut cs as *mut CUdeviceptr).cast(),
                            (&mut qo as *mut CUdeviceptr).cast(),
                            (&mut sp_unused as *mut i32).cast(),
                            (&mut bb as *mut i32).cast(),
                            (&mut sm as *mut CUdeviceptr).cast(),
                            (&mut csnap as *mut CUdeviceptr).cast(),
                        ];
                        self.launch_pdl(self.fns.pf_gdn_conv_norm, 64, 1, 128, &mut ac)?;
                    }
                    {
                        let mut qn = qkv_norm_save;
                        let mut ar = a_save;
                        let mut br = b_save;
                        let mut al = a_log.ptr;
                        let mut db = dt_bias.ptr;
                        let mut ss_in = ssm_state.ptr;
                        let mut ss_out = vsnap.gdn_ssm0[gi].ptr;
                        let mut ro = pf_attn_raw;
                        let mut bb = b_i32;
                        let mut sm = d_metas_base;
                        let mut av: [*mut c_void; 10] = [
                            (&mut qn as *mut CUdeviceptr).cast(),
                            (&mut ar as *mut CUdeviceptr).cast(),
                            (&mut br as *mut CUdeviceptr).cast(),
                            (&mut al as *mut CUdeviceptr).cast(),
                            (&mut db as *mut CUdeviceptr).cast(),
                            (&mut ss_in as *mut CUdeviceptr).cast(),
                            (&mut ss_out as *mut CUdeviceptr).cast(),
                            (&mut ro as *mut CUdeviceptr).cast(),
                            (&mut bb as *mut i32).cast(),
                            (&mut sm as *mut CUdeviceptr).cast(),
                        ];

                        self.launch_pdl(
                            if fast_b8 {
                                self.fns.front_gdn
                            } else {
                                self.fns.gdn_verify_8col
                            },
                            256,
                            1,
                            256,
                            &mut av,
                        )?;
                    }
                    {
                        let mut ro = pf_attn_raw;
                        let mut zi = pf_z;
                        let mut nw = norm_w.ptr;
                        let mut ao = pf_attn_out;
                        let fuse_i8 = b > 1
                            && matches!(
                                out_proj,
                                DenseWeight::Q8 { .. }
                                    | DenseWeight::BlockQuant(dense_quant::BlockQuantGpu {
                                        fmt: dense_quant::Q4DenseFmt::Q8
                                            | dense_quant::Q4DenseFmt::Q6
                                            | dense_quant::Q4DenseFmt::Q4,
                                        ..
                                    })
                            );
                        let mut aob_null: CUdeviceptr = 0;
                        let mut oq = low_ir::q4_vf_select_u64_1366_ir(fuse_i8, pf_flist_xq, 0);
                        let mut osc = low_ir::q4_vf_select_u64_1366_ir(fuse_i8, pf_flist_xsc, 0);
                        let mut qf =
                            low_ir::q4_vf_select_u64_1366_ir(fuse_i8, 0, (-1i32) as u32 as u64)
                                as u32 as i32;
                        let mut an: [*mut c_void; 8] = [
                            (&mut ro as *mut CUdeviceptr).cast(),
                            (&mut zi as *mut CUdeviceptr).cast(),
                            (&mut nw as *mut CUdeviceptr).cast(),
                            (&mut ao as *mut CUdeviceptr).cast(),
                            (&mut aob_null as *mut CUdeviceptr).cast(),
                            (&mut oq as *mut CUdeviceptr).cast(),
                            (&mut osc as *mut CUdeviceptr).cast(),
                            (&mut qf as *mut i32).cast(),
                        ];
                        self.launch_pdl(self.fns.pf_gdn_out_norm, 32, b as u32, 128, &mut an)?;
                        if let Some(pf_ref) = self.pf_scratch.as_ref() {
                            pf_ref.x_q8_src.set(low_ir::q4_vf_select_u64_1366_ir(
                                fuse_i8,
                                pf_attn_out,
                                0,
                            ));
                            pf_ref.x_quant_fmt.set(low_ir::q4_vf_select_u64_1366_ir(
                                fuse_i8,
                                0,
                                (-1i32) as u32 as u64,
                            ) as u32 as i32);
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
                    let idx_save = vsnap.saved_idx_proj[qi].ptr;
                    let mut idx_already_computed = false;
                    match (q_proj, k_proj, v_proj) {
                        (
                            DenseWeight::BlockQuant(bq_q),
                            DenseWeight::BlockQuant(bq_k),
                            DenseWeight::BlockQuant(bq_v),
                        ) if bq_q.fmt == bq_k.fmt && bq_q.fmt == bq_v.fmt => {
                            let t3_idx = match index_qk_proj {
                                Some(DenseWeight::BlockQuant(bq_idx)) if bq_idx.fmt == bq_q.fmt => {
                                    idx_already_computed = true;
                                    Some((bq_idx, idx_save, 640))
                                }
                                _ => None,
                            };
                            let (xq_p, xs_p) = if low_ir::q4_vf_bq_non_fp8_batch_1366_ir(
                                b as u64,
                                bq_q.fmt == dense_quant::Q4DenseFmt::Fp8,
                            ) {
                                self.ensure_verify_xq_i8(pf_x, Q4_D as i32, b_i32)?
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
                                b_i32,
                            )?;
                        }
                        _ => {
                            self.gemv_dense_b8(q_proj, pf_x, pf_qkv, 8192, Q4_D as i32, b_i32, 0)?;
                            match (k_proj, v_proj) {
                                (DenseWeight::Bf16(kb), DenseWeight::Bf16(vb)) => {
                                    self.gemv_small_pair_b8(
                                        kb.ptr,
                                        vb.ptr,
                                        pf_x,
                                        pf_k_tmp,
                                        pf_v_tmp,
                                        512,
                                        512,
                                        Q4_D as i32,
                                        b_i32,
                                        0,
                                        0,
                                    )?;
                                }
                                _ => {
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
                        }
                    }
                    if let Some(idx_proj) = index_qk_proj {
                        if !idx_already_computed {
                            self.gemv_dense_b8(
                                idx_proj,
                                pf_x,
                                idx_save,
                                640,
                                Q4_D as i32,
                                b_i32,
                                0,
                            )?;
                        }
                    }
                    // 1. Batched Q/K RMSNorm + Partial RoPE + KV Write across all `b` tokens (`1` launch instead of `b`!)
                    {
                        let mut qp = pf_qkv;
                        let mut kp = pf_k_tmp;
                        let mut vp = pf_v_tmp;
                        let mut qn = q_norm.ptr;
                        let mut kn = k_norm.ptr;
                        let mut ifr = self.inv_freq32.ptr;
                        let mut qo = pf_q_rot;
                        let mut qg = pf_q_gate;
                        let mut kc = k_cache.ptr;
                        let mut vc = v_cache.ptr;
                        let mut ks = k_scales.as_ref().map(|x| x.ptr).unwrap_or(0);
                        let mut vs = v_scales.as_ref().map(|x| x.ptr).unwrap_or(0);
                        let mut sm = d_metas_base;
                        let mut ki8 = self.kv_mode;
                        let mut zc = self.zero_centered;
                        let mut a1: [*mut c_void; 15] = [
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
                        self.launch_pdl(
                            self.fns.qsa_norm_rope_kv_write,
                            18,
                            b as u32,
                            256,
                            &mut a1,
                        )?;
                    }
                    // 2. Batched Position-Independent QSA Sparse Indexer (`4` launches instead of `3 * b` = `24`!)
                    let mut split_idx = false;
                    let mut sel_batch_ptr: CUdeviceptr = 0;
                    if let (Some(_), Some(iqn), Some(ikn)) = (index_qk_proj, idx_q_norm, idx_k_norm)
                    {
                        let max_blocks = (self.max_ctx >> 2) + 16;
                        let score_ctas = (max_blocks.div_ceil(8)).min(256) as u32;
                        let mut ip = idx_save;
                        let mut qnw = iqn.ptr;
                        let mut knw = ikn.ptr;
                        let mut ifr = self.inv_freq32.ptr;
                        let mut irk = idx_raw_k_ring.ptr;
                        let mut sm = d_metas_base;
                        let mut zc = self.zero_centered;
                        let mut iqo = vsnap.d_idx_q_b.ptr;
                        let mut ibk = idx_block_k.ptr;
                        let mut alt_ibk = vsnap.alt_idx_block_k[qi].ptr;
                        let mut ia: [*mut c_void; 10] = [
                            (&mut ip as *mut CUdeviceptr).cast(),
                            (&mut qnw as *mut CUdeviceptr).cast(),
                            (&mut knw as *mut CUdeviceptr).cast(),
                            (&mut ifr as *mut CUdeviceptr).cast(),
                            (&mut irk as *mut CUdeviceptr).cast(),
                            (&mut sm as *mut CUdeviceptr).cast(),
                            (&mut zc as *mut i32).cast(),
                            (&mut iqo as *mut CUdeviceptr).cast(),
                            (&mut ibk as *mut CUdeviceptr).cast(),
                            (&mut alt_ibk as *mut CUdeviceptr).cast(),
                        ];
                        if parallel_idx {
                            self.sh_fork()?;
                            split_idx = true;
                            self.launch_pdl_on_stream(
                                self.sh_stream,
                                self.fns.vf_qsa_idx_prep,
                                5,
                                b as u32,
                                128,
                                &mut ia,
                            )?;
                        } else {
                            self.launch_pdl(self.fns.vf_qsa_idx_prep, 5, b as u32, 128, &mut ia)?;
                        }

                        let mut bb = b_i32;
                        let mut rsnap = vsnap.qsa_idx_ring0[qi].ptr;
                        let mut ca: [*mut c_void; 5] = [
                            (&mut ip as *mut CUdeviceptr).cast(),
                            (&mut irk as *mut CUdeviceptr).cast(),
                            (&mut sm as *mut CUdeviceptr).cast(),
                            (&mut bb as *mut i32).cast(),
                            (&mut rsnap as *mut CUdeviceptr).cast(),
                        ];
                        if split_idx {
                            self.launch_pdl_on_stream(
                                self.sh_stream,
                                self.fns.vf_qsa_idx_ring_commit,
                                1,
                                1,
                                128,
                                &mut ca,
                            )?;
                            self.sh_record_join()?;
                        } else {
                            self.launch_pdl(self.fns.vf_qsa_idx_ring_commit, 1, 1, 128, &mut ca)?;
                        }

                        if self.verify_sparse_active {
                            let mut mstride = max_blocks as i32;
                            let mut isc = vsnap.d_idx_scores_b.ptr;
                            let mut b_tot = b as i32;
                            let mut sa: [*mut c_void; 7] = [
                                (&mut iqo as *mut CUdeviceptr).cast(),
                                (&mut ibk as *mut CUdeviceptr).cast(),
                                (&mut sm as *mut CUdeviceptr).cast(),
                                (&mut mstride as *mut i32).cast(),
                                (&mut isc as *mut CUdeviceptr).cast(),
                                (&mut alt_ibk as *mut CUdeviceptr).cast(),
                                (&mut b_tot as *mut i32).cast(),
                            ];
                            self.launch_pdl(
                                self.fns.vf_qsa_score_blocks,
                                score_ctas,
                                b.div_ceil(8) as u32,
                                256,
                                &mut sa,
                            )?;

                            let mut sp_zero = 0i32;
                            let mut sb = vsnap.d_sel_blocks_b.ptr;
                            let mut ra: [*mut c_void; 5] = [
                                (&mut isc as *mut CUdeviceptr).cast(),
                                (&mut sp_zero as *mut i32).cast(),
                                (&mut mstride as *mut i32).cast(),
                                (&mut sb as *mut CUdeviceptr).cast(),
                                (&mut sm as *mut CUdeviceptr).cast(),
                            ];
                            self.launch_qsa_select_top512(b as u32, max_blocks, &mut ra)?;
                            sel_batch_ptr = vsnap.d_sel_blocks_b.ptr;
                        }
                    }
                    // 3. Batched QSA Split-KV Decode + Reduce across all `b` tokens (`2` launches instead of `2 * b`!)
                    {
                        let mut qo = pf_q_rot;
                        let mut kc = k_cache.ptr;
                        let mut vc = v_cache.ptr;
                        let mut ks = k_scales.as_ref().map(|x| x.ptr).unwrap_or(0);
                        let mut vs = v_scales.as_ref().map(|x| x.ptr).unwrap_or(0);
                        let mut so = vsnap.d_qsa_split_out_b.ptr;
                        let mut sml = vsnap.d_qsa_split_ml_b.ptr;
                        let mut sm = d_metas_base;
                        let mut ki8 = self.qsa_kv_flags();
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
                            (&mut sel_batch_ptr as *mut CUdeviceptr).cast(),
                        ];
                        if low_ir::q4_vf_qsa_sparse_nvfp4_1366_ir(
                            self.verify_sparse_active,
                            self.use_qsa_nvfp4_tc_decode(),
                        ) {
                            self.launch_pdl_3d(
                                self.fns.qsa_attn_decode_nvfp4_tc,
                                2,
                                32,
                                b as u32,
                                128,
                                &mut a2,
                            )?;
                        } else if low_ir::q4_vf_qsa_dense_pair_1366_ir(
                            self.verify_sparse_active,
                            b as u64,
                        ) {
                            self.launch_pdl_3d(
                                if low_ir::q4_vf_qsa_fast_b8_i8_1366_ir(fast_b8, ki8 as u32 as u64)
                                {
                                    self.fns.front_short
                                } else {
                                    self.fns.qsa_attn_verify_dense_2q
                                },
                                2,
                                32,
                                (b / 2) as u32,
                                256,
                                &mut a2[..9],
                            )?;
                        } else {
                            self.launch_pdl_3d(
                                self.fns.qsa_attn_decode,
                                2,
                                32,
                                b as u32,
                                256,
                                &mut a2,
                            )?;
                        }
                        let fuse_o_i8 = b > 1
                            && matches!(
                                o_proj,
                                DenseWeight::Q8 { .. }
                                    | DenseWeight::BlockQuant(dense_quant::BlockQuantGpu {
                                        fmt: dense_quant::Q4DenseFmt::Q8
                                            | dense_quant::Q4DenseFmt::Q6
                                            | dense_quant::Q4DenseFmt::Q4,
                                        ..
                                    })
                            );
                        let mut qg = pf_q_gate;
                        let mut out = pf_attn_out;
                        let mut oq = low_ir::q4_vf_select_u64_1366_ir(fuse_o_i8, pf_flist_xq, 0);
                        let mut osc = low_ir::q4_vf_select_u64_1366_ir(fuse_o_i8, pf_flist_xsc, 0);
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
                            self.qsa_reduce_s32_fn(fuse_o_i8),
                            16,
                            b as u32,
                            256,
                            &mut a3,
                        )?;
                        if let Some(pf_ref) = self.pf_scratch.as_ref() {
                            pf_ref.x_q8_src.set(low_ir::q4_vf_select_u64_1366_ir(
                                fuse_o_i8,
                                pf_attn_out,
                                0,
                            ));
                            pf_ref.x_quant_fmt.set(low_ir::q4_vf_select_u64_1366_ir(
                                fuse_o_i8,
                                0,
                                (-1i32) as u32 as u64,
                            ) as u32 as i32);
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
                    if split_idx {
                        self.sh_wait_join()?;
                    }
                    qi += 1;
                }
            }

            run_hc_b(&self.layers[l].mlp_hc, true, false)?;
            if let Some(df2) = &self.dflash2 {
                df2.maybe_record_layer_tap(l, true, pf_hc, pf_hc_norm, pf_x, 0, b)?;
                if df2.maybe_fork_aux_c1(l, true, b)? {
                    df2_aux_forked = true;
                }
            }
            let layer = &self.layers[l];
            let dual_lut_on = !layer.moe.is_resident()
                && matches!(&layer.moe, MoeWeightsGpu::Nvfp4 { .. })
                && self.dual_lut_active_now_1664(b);
            let layer_top8_ids_ptr = if dual_lut_on {
                self.dual_lut_layer_ids_ptr_1664(l).unwrap_or(pf_top8_ids)
            } else {
                pf_top8_ids
            };
            let sh_overlap_b8 = self.use_sh_overlap
                && b <= 16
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
            let early_shared =
                low_ir::mtp_early_shared_1116_ir(sh_overlap_b8, wide_cache, b as u64);
            let paired =
                low_ir::mtp_paired_1116_ir(sh_overlap_b8, fast_b8, self.adaptive_q6, b as u64);
            // Send the shared projections first. The router reads the same unmodified
            // activation and must not write into the side stream's quantization scratch.
            let launch_route = || -> Result<(), String> {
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
                    let fuse_r_i8 = !early_shared
                        && b > 1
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
                    let mut ids = layer_top8_ids_ptr;
                    let mut ws = pf_top8_w;
                    let mut xf = low_ir::q4_vf_select_u64_1366_ir(fuse_r_i8, pf_x, 0);
                    let mut xq = low_ir::q4_vf_select_u64_1366_ir(fuse_r_i8, pf_flist_xq, 0);
                    let mut xs = low_ir::q4_vf_select_u64_1366_ir(fuse_r_i8, pf_flist_xsc, 0);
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
                    if !dual_lut_on
                        && !layer.moe.is_resident()
                        && matches!(&layer.moe, MoeWeightsGpu::Nvfp4 { .. })
                    {
                        self.prefetch_bevy_router_async(l, pf_top8_ids, b)?;
                    }
                }
                Ok(())
            };
            if !early_shared {
                launch_route()?;
            }
            let mut sh_forked = false;
            match (&layer.shared_gate_proj, &layer.shared_up_proj) {
                (DenseWeight::Bf16(gb), DenseWeight::Bf16(ub)) => {
                    let mut wg = gb.ptr;
                    let mut wu = ub.ptr;
                    let mut x = pf_x;
                    let mut o = pf_sh_mid;
                    let mut rows = Q4_MOE_FF as i32;
                    let mut cols = Q4_D as i32;
                    let mut bb = b_i32;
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
                        (b as u32).div_ceil(8),
                        256,
                        &mut asw,
                    )?;
                }
                (DenseWeight::BlockQuant(gb), DenseWeight::BlockQuant(ub)) if gb.fmt == ub.fmt => {
                    let quant_side = paired && gb.fmt != dense_quant::Q4DenseFmt::Fp8;
                    if quant_side {
                        self.sh_fork()?;
                    }
                    let (mut xq, mut xs) = if low_ir::q4_vf_bq_non_fp8_batch_1366_ir(
                        b as u64,
                        gb.fmt == dense_quant::Q4DenseFmt::Fp8,
                    ) {
                        let stream = if quant_side {
                            self.sh_stream
                        } else {
                            self.ctx.compute_stream
                        };
                        self.verify_xq_on(stream, pf_x, Q4_D as i32, b_i32)?
                    } else {
                        (0, 0)
                    };
                    let sh_exec_stream = if sh_overlap_b8 {
                        if !quant_side {
                            self.sh_fork()?;
                        }
                        sh_forked = true;
                        self.sh_stream
                    } else {
                        self.ctx.compute_stream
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
                    self.launch_pdl_on_stream(
                        sh_exec_stream,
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
                    self.launch(self.fns.pf_shared_swiglu, 1, b as u32, 128, &mut asw)?;
                }
            }
            if let Some(pf_ref) = self.pf_scratch.as_ref() {
                pf_ref.x_q8_src.set(0);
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
                    let mut c = Q4_MOE_FF as i32;
                    let mut bb = b_i32;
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
                        (&mut c as *mut i32).cast(),
                        (&mut bb as *mut i32).cast(),
                        (&mut fmt as *mut i32).cast(),
                        (&mut po as *mut i32).cast(),
                    ];
                    let special = low_ir::q4_vf_sh_down_special_1366_ir(
                        fast_b8,
                        paired,
                        bq.fmt == dense_quant::Q4DenseFmt::Fp8,
                    );
                    self.launch_pdl_on_stream(
                        self.sh_stream,
                        if special {
                            self.fns.reuse_shared
                        } else {
                            self.fns.bq_gemv_1r_b8
                        },
                        low_ir::q4_vf_select_u64_1366_ir(
                            special,
                            self.sm_count as u64,
                            (Q4_D as u32).div_ceil(8) as u64,
                        ) as u32,
                        (b as u32).div_ceil(8),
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
                    b_i32,
                    0,
                )?;
            }

            // Active-Expert-Grouped `0-ULP` Verify MoE (`Fp8`, `Nvfp4`, `Flist`, `Bf16`)
            if early_shared {
                launch_route()?;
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
                        let mut pairs = (b * Q4_TOP_K) as i32;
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
                            b as u32,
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
                    let used_dual_lut = if dual_lut_on && !gate_up.is_vram() {
                        self.launch_dual_lut_nvfp4_moe_1664(
                            l,
                            pf_x,
                            layer_top8_ids_ptr,
                            pf_top8_w,
                            pf_moe_mid,
                            pf_sh_out,
                            pf_sh_gate,
                            pf_branch,
                            b,
                            false,
                        )?;
                        true
                    } else {
                        false
                    };
                    let used_bevy = !used_dual_lut
                        && !gate_up.is_vram()
                        && self.run_spilled_nvfp4_moe_bevy(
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
                        )?;
                    if used_dual_lut || used_bevy {
                        // Handled via Bevy Per-Expert VRAM cache + bulk PCIe 5.0 H2D DMA (`#703`, `0-ULP`).
                    } else if self.use_mxf4_moe_decode {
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
                    } else if b <= low_ir::mtp_direct_moe_max_b_1116_ir(wide_cache) as usize {
                        let split = early_shared && sh_forked;
                        // The 64 entries fit in the existing expert-offset buffer, unused
                        // by this direct path. Only equal expert IDs share a weight load.
                        if paired {
                            let mut ids = pf_top8_ids;
                            let mut table = pf_exp_offsets;
                            let mut live =
                                low_ir::mtp_reuse_plan_live_1116_ir(b as u64, Q4_TOP_K as u64)
                                    as i32;
                            let mut args: [*mut c_void; 3] = [
                                (&mut ids as *mut CUdeviceptr).cast(),
                                (&mut table as *mut CUdeviceptr).cast(),
                                (&mut live as *mut i32).cast(),
                            ];
                            self.launch_pdl(self.fns.reuse_plan, 1, 1, 64, &mut args)?;
                        }
                        {
                            let mut gu = gate_up.dev_ptr();
                            let mut gus = gate_up_sc.dev_ptr();
                            let mut gus2 = gate_up_sc2.dev_ptr();
                            let mut x = pf_x;
                            let mut ids = low_ir::q4_vf_select_u64_1366_ir(
                                paired,
                                pf_exp_offsets,
                                pf_top8_ids,
                            );
                            let mut mid = pf_moe_mid;
                            let mut a1: [*mut c_void; 6] = [
                                (&mut gu as *mut CUdeviceptr).cast(),
                                (&mut gus as *mut CUdeviceptr).cast(),
                                (&mut gus2 as *mut CUdeviceptr).cast(),
                                (&mut x as *mut CUdeviceptr).cast(),
                                (&mut ids as *mut CUdeviceptr).cast(),
                                (&mut mid as *mut CUdeviceptr).cast(),
                            ];
                            let kernel = if paired {
                                self.fns.reuse_pair
                            } else if split {
                                self.fns.moe_up_early
                            } else {
                                self.fns.moe_nvfp4_up_swiglu
                            };
                            self.launch_pdl(
                                kernel,
                                (Q4_MOE_FF / 16) as u32,
                                (b * Q4_TOP_K) as u32,
                                256,
                                &mut a1,
                            )?;
                        }
                        {
                            let mut dn = down.dev_ptr();
                            let mut dns = down_sc.dev_ptr();
                            let mut dns2 = down_sc2.dev_ptr();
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
                            if low_ir::q4_vf_sh_wait_before_down_1366_ir(sh_forked, split) {
                                self.sh_wait_join()?;
                            }
                            if paired {
                                let mut parts = pf_moe_down_out;
                                let mut plan = pf_exp_offsets;
                                let mut args = [
                                    a2[0],
                                    a2[1],
                                    a2[3],
                                    (&mut plan as *mut CUdeviceptr).cast(),
                                    (&mut parts as *mut CUdeviceptr).cast(),
                                ];
                                self.launch_pdl(
                                    self.fns.down_fix6occ,
                                    32,
                                    (b * Q4_TOP_K) as u32,
                                    128,
                                    &mut args,
                                )?;
                                // Scatter by original route rank before the deterministic sum.
                                let mut ordered = [args[4], a2[4], a2[5], a2[2], a2[8]];
                                self.launch_pdl(
                                    self.fns.down_ordered,
                                    4,
                                    b as u32,
                                    128,
                                    &mut ordered,
                                )?;
                            } else {
                                self.launch_pdl(
                                    if split {
                                        self.fns.moe_down_only
                                    } else {
                                        self.fns.moe_nvfp4_down_reduce
                                    },
                                    (Q4_D / 16) as u32,
                                    b as u32,
                                    128,
                                    &mut a2,
                                )?;
                            }
                            if split {
                                self.sh_wait_join()?;
                                if low_ir::q4_vf_moe_next_layer_join_1366_ir(
                                    l as u64,
                                    l_end as u64,
                                    l + 1 < l_end && self.layers[l + 1].ple.is_some(),
                                ) {
                                    pending_join = true;
                                } else {
                                    let mut add: [*mut c_void; 3] = [
                                        (&mut so as *mut CUdeviceptr).cast(),
                                        (&mut sg as *mut CUdeviceptr).cast(),
                                        (&mut bo as *mut CUdeviceptr).cast(),
                                    ];
                                    self.launch_pdl(
                                        self.fns.moe_combine,
                                        (Q4_D / 512) as u32,
                                        b as u32,
                                        128,
                                        &mut add,
                                    )?;
                                }
                            }
                        }
                    } else {
                        {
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
                                b as u32,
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
                    if let Some(pf_ref) = self.pf_scratch.as_ref() {
                        pf_ref.x_q8_src.set(0);
                    }
                    {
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
                            b as u32,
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
                            (b * Q4_TOP_K) as u32,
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
                            b as u32,
                            256,
                            &mut a3,
                        )?;
                    }
                }
                MoeWeightsGpu::Bf16 { gate_up, down } => {
                    for t in 0..b.min(Q4_VERIFY_MAX_B_SSOT) {
                        let mut gu = gate_up.dev_ptr();
                        let mut x = pf_x + (t * Q4_D * 4) as u64;
                        let mut ids = pf_top8_ids + (t * Q4_TOP_K * 4) as u64;
                        let mut mid = pf_moe_mid + (t * Q4_TOP_K * Q4_MOE_FF * 4) as u64;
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
                        let mut ws = pf_top8_w + (t * Q4_TOP_K * 4) as u64;
                        let mut so = pf_sh_out + (t * Q4_D * 4) as u64;
                        let mut sg = pf_sh_gate + (t * 4) as u64;
                        let mut out = pf_branch + (t * Q4_D * 4) as u64;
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

        if !include_tail {
            if df2_aux_forked {
                if let Some(df2) = &self.dflash2 {
                    df2.join_aux_stream()?;
                }
            }
            return Ok(false);
        }
        // Final HC + Certified `NVFP4` Proxy / Weight-Sharing LM Head + Argmax / Sampling -> Mapped Pinned Host (`0` DtoH!)
        run_hc_b(&self.final_hc, true, pending_join)?;
        let finish_aux = |used_cert: bool| -> Result<bool, String> {
            if df2_aux_forked {
                if let Some(df2) = &self.dflash2 {
                    df2.join_aux_stream()?;
                }
            }
            Ok(used_cert)
        };
        if let Some(row_masks) = guided_row_masks {
            let non_forced = row_masks.iter().filter(|m| m.is_some()).count();
            if !low_ir::df2_nonzero_len_1153_ir(non_forced as u64) {
                return finish_aux(true);
            }
            let db = self
                .d_allow_bitset
                .as_ref()
                .ok_or("guided verify missing d_allow_bitset")?;
            let forbid_id = low_ir::q4_vf_select_u64_1366_ir(
                self.forbid_thinking,
                crate::qwen_bpe::QWEN_TOK_THINK_OPEN as u64,
                (-1i32) as u32 as u64,
            ) as u32 as i32;
            // Issue #969: When all non-forced rows in a resident greedy BF16-head verify window
            // (`b <= 8`) have 2..=64 allowed token IDs, evaluate only those exact BF16 rows in 1
            // zero-alloc kernel launch (`0-ULP` FMA order, `finish_aux(true)` for #953 `read_logits`).
            if low_ir::q4_verify_guided_few_allowed_ok_1366_ir(
                self.sampling_temp == 0.0,
                self.certified_rounding,
                self.spilled_layers as u64,
                b as u64,
                self.slot_masks.guided_few_allowed_mode_969 as u64,
            ) {
                if let DenseWeight::Bf16(w_buf) = &self.lm_head {
                    if let Some((mut plan, n_rows)) = build_guided_few_allowed_plan_969(
                        row_masks,
                        b,
                        forbid_id,
                        GUIDED_FEW_ALLOWED_MAX_T_969,
                    ) {
                        let mut w_ptr = w_buf.ptr;
                        let mut x_ptr = pf_x;
                        let mut am_ptr = argmax_b;
                        let mut f_args: [*mut c_void; 4] = [
                            (&mut w_ptr as *mut CUdeviceptr).cast(),
                            (&mut x_ptr as *mut CUdeviceptr).cast(),
                            (&mut am_ptr as *mut CUdeviceptr).cast(),
                            (&mut plan as *mut Q4FewAllowedPlan969).cast(),
                        ];
                        self.launch(
                            self.fns.cert_head_few_allowed_bf16,
                            n_rows as u32,
                            1,
                            256,
                            &mut f_args,
                        )?;
                        return finish_aux(true);
                    }
                }
            }
            // Issue #1019: When all `b` rows (`2 <= b <= 8`, including bonus row) share the exact
            // same wide `AllowBitset` (and `> 1` allowed after `forbid_id`), upload the common
            // bitset ONCE to `d_allow_bitset` and evaluate all `b` rows in one multi-row masked
            // `CertHead` launch (`0 B` extra VRAM, `finish_aux(true)` for `#953` `read_logits`).
            if low_ir::q4_verify_guided_ident_ok_1366_ir(
                self.sampling_temp == 0.0,
                self.certified_rounding,
                self.spilled_layers as u64,
                self.slot_masks.guided_identical_window_mode_1019 as u64,
            ) {
                if let (Some(ch), DenseWeight::Bf16(w_buf)) = (&self.cert_head, &self.lm_head) {
                    if let Some(common_bs) = match_guided_identical_window_mask_1019(
                        row_masks,
                        b,
                        forbid_id,
                        self.slot_masks.guided_identical_window_mode_1019,
                    ) {
                        unsafe {
                            check_cu(
                                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                    db.ptr,
                                    common_bs.as_u32_slice().as_ptr().cast(),
                                    common_bs.byte_len(),
                                    self.ctx.compute_stream,
                                ),
                                "cuMemcpyHtoDAsync(guided_identical_window_bitset_1019)",
                            )?;
                        }
                        ch.enqueue_greedy_masked(
                            &self.ctx,
                            self.ctx.compute_stream,
                            w_buf.ptr,
                            pf_x,
                            b,
                            argmax_b,
                            db.ptr,
                            forbid_id,
                        )?;
                        return finish_aux(true);
                    }
                }
            }
            if guided_verify_uses_cert_head_953(
                non_forced,
                self.certified_rounding,
                self.cert_head.is_some(),
                matches!(self.lm_head, DenseWeight::Bf16(_)),
            ) {
                if let (Some(ch), DenseWeight::Bf16(w_buf)) = (&self.cert_head, &self.lm_head) {
                    for (j, m_opt) in row_masks
                        .iter()
                        .enumerate()
                        .take(b.min(Q4_VERIFY_MAX_B_SSOT))
                    {
                        if let Some(bs) = m_opt {
                            unsafe {
                                check_cu(
                                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                        db.ptr,
                                        bs.as_u32_slice().as_ptr().cast(),
                                        bs.byte_len(),
                                        self.ctx.compute_stream,
                                    ),
                                    "cuMemcpyHtoDAsync(guided_row_bitset)",
                                )?;
                            }
                            ch.enqueue_greedy_masked(
                                &self.ctx,
                                self.ctx.compute_stream,
                                w_buf.ptr,
                                pf_x + (j * Q4_D * 4) as u64,
                                1,
                                argmax_b + (j * 4) as u64,
                                db.ptr,
                                forbid_id,
                            )?;
                        }
                    }
                    return finish_aux(true);
                }
            }
            self.lm_head_launch(pf_x, logits_b, b_i32)?;
            for (j, m_opt) in row_masks
                .iter()
                .enumerate()
                .take(b.min(Q4_VERIFY_MAX_B_SSOT))
            {
                if let Some(bs) = m_opt {
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                db.ptr,
                                bs.as_u32_slice().as_ptr().cast(),
                                bs.byte_len(),
                                self.ctx.compute_stream,
                            ),
                            "cuMemcpyHtoDAsync(guided_row_bitset_dense)",
                        )?;
                    }
                    let mut row_lg = logits_b + (j * Q4_VOCAB * 4) as u64;
                    let mut aw = db.ptr;
                    let mut m_args: [*mut c_void; 2] = [
                        (&mut row_lg as *mut CUdeviceptr).cast(),
                        (&mut aw as *mut CUdeviceptr).cast(),
                    ];
                    self.launch(
                        self.fns.mask_logits_allow_bitset,
                        (Q4_VOCAB / 256) as u32,
                        1,
                        256,
                        &mut m_args,
                    )?;
                    if self.forbid_thinking {
                        let neg_inf_src = unsafe { self.h_step_meta.host_ptr.add(8).cast() };
                        let dst =
                            row_lg + (crate::qwen_bpe::QWEN_TOK_THINK_OPEN as usize * 4) as u64;
                        unsafe {
                            check_cu(
                                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                    dst,
                                    neg_inf_src,
                                    4,
                                    self.ctx.compute_stream,
                                ),
                                "cuMemcpyHtoDAsync(guided_forbid_think)",
                            )?;
                        }
                    }
                    let mut out_j = argmax_b + (j * 4) as u64;
                    let mut a_args: [*mut c_void; 2] = [
                        (&mut row_lg as *mut CUdeviceptr).cast(),
                        (&mut out_j as *mut CUdeviceptr).cast(),
                    ];
                    self.launch(self.fns.argmax_vocab, 1, 1, 256, &mut a_args)?;
                }
            }
            return finish_aux(false);
        }
        if !self.allow_bitset_active && self.sampling_temp > 0.0 {
            self.enqueue_sample_rows(pf_x, logits_b, pf_tok_ids + 4, b, false)?;
            return finish_aux(true);
        }
        if !self.allow_bitset_active && !self.certified_rounding {
            if let (Some(ch), DenseWeight::Bf16(w_buf)) = (&self.cert_head, &self.lm_head) {
                let forbid_id = low_ir::q4_vf_select_u64_1366_ir(
                    self.forbid_thinking,
                    crate::qwen_bpe::QWEN_TOK_THINK_OPEN as u64,
                    u32::MAX as u64,
                ) as u32 as i32;
                ch.enqueue_greedy(
                    &self.ctx,
                    self.ctx.compute_stream,
                    w_buf.ptr,
                    pf_x,
                    b,
                    argmax_b,
                    forbid_id,
                )?;
                return finish_aux(true);
            }
        }
        self.lm_head_launch(pf_x, logits_b, b_i32)?;
        self.mask_think_open_if_forbidden(logits_b, b)?;
        let mut lg = logits_b;
        let mut out = argmax_b;
        let mut a: [*mut c_void; 2] = [
            (&mut lg as *mut CUdeviceptr).cast(),
            (&mut out as *mut CUdeviceptr).cast(),
        ];
        self.launch(self.fns.argmax_vocab, 1, b as u32, 256, &mut a)?;
        finish_aux(false)
    }
}
