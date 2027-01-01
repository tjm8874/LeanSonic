//! Inkling-2 GPU multi-token verification, speculative decode, and multi-sequence helpers.

use super::*;

impl Inkling2GpuEngine {
    /// Unified Multi-Token Verification Step (`1 <= tokens.len() <= MAX_SPEC_TOKENS`):
    /// Computes greedy argmax predictions for ALL `B` input tokens in one forward pass!
    pub fn forward_verify_batch_tokens(&mut self, tokens: &[u32]) -> Result<Vec<u32>, String> {
        assert!(!tokens.is_empty() && tokens.len() <= MAX_SPEC_TOKENS);
        if !crate::generated_low_ir::ink2_ctx_fits_1208_ir(
            self.host_pos as u64,
            tokens.len() as u64,
            self.max_ctx as u64,
        ) {
            return Err(format!("verify batch exceeded max_ctx ({})", self.max_ctx));
        }
        let b_len = tokens.len();
        if b_len > 16 && self.prefill.capacity < 64 {
            self.ensure_prefill_capacity(64)?;
        }
        let tok_ptr = self.d_prefill_tokens.ptr + (self.host_pos * 4) as u64;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    tok_ptr,
                    tokens.as_ptr().cast(),
                    b_len * 4,
                    self.ctx.compute_stream,
                ),
                "HtoD(verify_tokens)",
            )?;
        }
        self.enqueue_batch_step_impl(
            self.ctx.compute_stream,
            tok_ptr,
            b_len,
            BatchHeadMode::AllHeads,
            self.spec_k > 0,
        )?;
        self.ctx.sync_compute()?;
        self.host_pos += b_len;
        let mut out_i32 = vec![0i32; b_len];
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoH_v2)(
                    out_i32.as_mut_ptr().cast(),
                    self.d_spec_tokens_out.ptr,
                    b_len * 4,
                ),
                "DtoH(spec_tokens_out)",
            )?;
        }
        let mut out_toks: Vec<u32> = out_i32.into_iter().map(|v| v as u32).collect();
        if self
            .seq_forbid_thinking
            .get(self.cur_seq)
            .copied()
            .unwrap_or(false)
        {
            for (row_idx, tok) in out_toks.iter_mut().enumerate() {
                if *tok == crate::tiktoken::TOK_CONTENT_THINKING {
                    *tok = self.resample_forbid_thinking_row(Some(row_idx))?;
                }
            }
        }
        Ok(out_toks)
    }

    /// Tensor Core prefill batch paths (`> MAX_SPEC_TOKENS` rows) are off in speculative verify
    /// (`1..=MAX_SPEC_TOKENS`) and multi-sequence rounds, whose rows must match `B = 1` `0-ULP` decode.
    pub(crate) fn tc_rows(&self, b_len: usize) -> bool {
        b_len > MAX_SPEC_TOKENS && self.ms_rows.get() == 0
    }
    /// Decode / verify-style rows: `<= MAX_SPEC_TOKENS`, or any multi-sequence round.
    pub(crate) fn small_rows(&self, b_len: usize) -> bool {
        b_len <= MAX_SPEC_TOKENS || self.ms_rows.get() != 0
    }

    /// Issue `#809`: Configure per-slot `<|content_thinking|>` (`200_008`) suppression
    /// independently for sequence `seq` without affecting any other active slot in the batch.
    pub fn set_seq_forbid_thinking(&mut self, seq: usize, forbid: bool) {
        if let Some(slot) = self.seq_forbid_thinking.get_mut(seq) {
            *slot = forbid;
        }
    }

    #[allow(dead_code)]
    pub fn seq_forbid_thinking(&self, seq: usize) -> bool {
        self.seq_forbid_thinking.get(seq).copied().unwrap_or(false)
    }

    /// Lazy `0-ULP` exact runner-up argmax when a `forbid_thinking` slot produces
    /// `TOK_CONTENT_THINKING` (`200_008`): recomputes exact dense Q8 unembed logits for that
    /// single row, masks `logits[TOK_CONTENT_THINKING] = -inf`, and runs `argmax_b`.
    pub(crate) fn resample_forbid_thinking_row(
        &self,
        batch_row: Option<usize>,
    ) -> Result<u32, String> {
        let stream = self.ctx.compute_stream;
        if let Some(row) = batch_row {
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                        self.d_act_q8_64.ptr,
                        self.prefill.d_b_act_codes.ptr + (row * D) as u64,
                        D,
                        stream,
                    ),
                    "DtoD(forbid_think_act_q8)",
                )?;
                check_cu(
                    (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                        self.d_act_sc_64.ptr,
                        self.prefill.d_b_act_scales.ptr + (row * (D / 64) * 4) as u64,
                        (D / 64) * 4,
                        stream,
                    ),
                    "DtoD(forbid_think_act_sc)",
                )?;
            }
        }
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
        self.ctx.sync_compute()?;
        let neg_inf = f32::NEG_INFINITY.to_bits();
        let think_idx = crate::tiktoken::TOK_CONTENT_THINKING as usize;
        if crate::generated_low_ir::ink2_df2_token_valid_1208_ir(think_idx as u64) {
            let dst = self.d_logits.ptr + (think_idx * 4) as u64;
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyHtoD_v2)(dst, (&neg_inf as *const u32).cast(), 4),
                    "HtoD(mask_inkling_content_thinking)",
                )?;
            }
        }
        let mut pl = self.d_logits.ptr;
        let mut pt = self.d_token_out.ptr;
        let mut am_args: [*mut c_void; 2] = [
            (&mut pl as *mut _) as *mut c_void,
            (&mut pt as *mut _) as *mut c_void,
        ];
        self.launch(stream, self.fns.argmax_b, (1, 1), 256, &mut am_args)?;
        self.ctx.sync_compute()?;
        let mut out_tok = 0i32;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoH_v2)(
                    (&mut out_tok as *mut i32).cast(),
                    self.d_token_out.ptr,
                    4,
                ),
                "DtoH(forbid_think_token_out)",
            )?;
        }
        self.logits_dirty.set(false);
        Ok(out_tok as u32)
    }

    /// Issue `#1685`: Lazily materializes and reads the exact dense Q8 unembed FP32 logits for
    /// `batch_row` (`Some(row)` after `forward_verify_batch_tokens` / `decode_round` / `verify_round`,
    /// or `None` after a scalar step) ONLY when a `ScriptGuard` disallowed candidate hit occurs.
    pub fn read_batch_row_logits_1685(&self, batch_row: Option<usize>) -> Result<Vec<f32>, String> {
        let stream = self.ctx.compute_stream;
        if let Some(row) = batch_row {
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                        self.d_act_q8_64.ptr,
                        self.prefill.d_b_act_codes.ptr + (row * D) as u64,
                        D,
                        stream,
                    ),
                    "DtoD(script_guard_act_q8)",
                )?;
                check_cu(
                    (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                        self.d_act_sc_64.ptr,
                        self.prefill.d_b_act_scales.ptr + (row * (D / 64) * 4) as u64,
                        (D / 64) * 4,
                        stream,
                    ),
                    "DtoD(script_guard_act_sc)",
                )?;
            }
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
        }
        self.read_last_logits()
    }

    /// One decode step for up to `MAX_SPEC_TOKENS` independent sequences in a single batched
    /// pass (#107): row `i` feeds `tokens[i]` to sequence `seqs[i]` at that sequence's position
    /// and returns its greedy next token. Each row uses the same arithmetic as a B = 1 decode
    /// step of that sequence, so the tokens equal `select_seq(s)` + `forward_greedy_token`.
    pub fn decode_round(&mut self, seqs: &[usize], tokens: &[u32]) -> Result<Vec<u32>, String> {
        let b_len = seqs.len();
        let max_rows = crate::generated_low_ir::ink2_ms_max_rows_1208_ir(
            self.n_seqs as u64,
            self.prefill.capacity as u64,
        ) as usize;
        if !crate::generated_low_ir::ink2_ms_rows_valid_1208_ir(
            b_len as u64,
            max_rows as u64,
            tokens.len() as u64,
        ) {
            return Err(format!(
                "decode_round: 1..={max_rows} rows with one token each"
            ));
        }
        if self.attn_split_g == 0 || self.drafter.is_some() {
            return Err("decode_round needs split-KV attention and --spec 0".into());
        }
        let mut rows = Vec::with_capacity(b_len * 2);
        let mut global_rows = if self.basin_kv.is_some() {
            Vec::with_capacity(b_len * 2)
        } else {
            Vec::new()
        };
        for (i, &s) in seqs.iter().enumerate() {
            if !crate::generated_low_ir::ink2_df2_select_seq_valid_1208_ir(
                s as u64,
                self.n_seqs as u64,
            ) || seqs[..i].contains(&s)
            {
                return Err(format!("decode_round: bad or repeated sequence {s}"));
            }
            let pos = if crate::generated_low_ir::ink2_is_cur_seq_1208_ir(
                s as u64,
                self.cur_seq as u64,
            ) {
                self.host_pos
            } else {
                self.seq_pos[s]
            };
            if !crate::generated_low_ir::ink2_ctx_fits_1208_ir(pos as u64, 1, self.max_ctx as u64) {
                return Err(format!("decode_round: sequence {s} reached max_ctx"));
            }
            rows.push(pos as i32);
            rows.push(s as i32);
            if let Some(ref bkv) = self.basin_kv {
                global_rows.push(bkv.borrow().global_eff_pos[s] as i32);
                global_rows.push(s as i32);
            }
        }
        self.ctx.bind_current()?;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    self.d_ms_rows.ptr,
                    rows.as_ptr().cast(),
                    b_len * 8,
                    self.ctx.compute_stream,
                ),
                "HtoD(ms_rows)",
            )?;
            if !global_rows.is_empty() {
                check_cu(
                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                        self.d_ms_global_rows.ptr,
                        global_rows.as_ptr().cast(),
                        b_len * 8,
                        self.ctx.compute_stream,
                    ),
                    "HtoD(ms_global_rows)",
                )?;
            }
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    self.d_ms_tokens.ptr,
                    tokens.as_ptr().cast(),
                    b_len * 4,
                    self.ctx.compute_stream,
                ),
                "HtoD(ms_tokens)",
            )?;
        }
        self.ms_rows.set(self.d_ms_rows.ptr);
        // Rows, positions and tokens live in device tables, so a round of `b_len` rows replays
        // the same launch sequence every step: capture it once the row count repeats.
        let hits = {
            let h = self.ms_round_hits.entry(b_len).or_insert(0);
            *h += 1;
            *h
        };
        let r = if !self.enable_cuda_graph || !self.ms_graph {
            self.enqueue_batch_step_impl(
                self.ctx.compute_stream,
                self.d_ms_tokens.ptr,
                b_len,
                BatchHeadMode::AllHeads,
                false,
            )
        } else if let Some(g) = self.ms_graphs.get(&b_len) {
            g.replay()
        } else if crate::generated_low_ir::ink2_graph_capture_ready_1208_ir(hits as u64) {
            let ctx_clone = Arc::clone(&self.ctx);
            let tok_ptr = self.d_ms_tokens.ptr;
            match CapturedGraphExec::capture(&ctx_clone, |stream| {
                self.enqueue_batch_step_impl(stream, tok_ptr, b_len, BatchHeadMode::AllHeads, false)
            }) {
                Ok(g) => {
                    let r = g.replay();
                    self.ms_graphs.insert(b_len, g);
                    r
                }
                Err(e) => Err(e),
            }
        } else {
            self.enqueue_batch_step_impl(
                self.ctx.compute_stream,
                self.d_ms_tokens.ptr,
                b_len,
                BatchHeadMode::AllHeads,
                false,
            )
        };
        self.ms_rows.set(0);
        r?;
        self.ctx.sync_compute()?;
        for &s in seqs {
            if crate::generated_low_ir::ink2_is_cur_seq_1208_ir(s as u64, self.cur_seq as u64) {
                self.host_pos += 1;
            } else {
                self.seq_pos[s] += 1;
            }
            if let Some(ref bkv) = self.basin_kv {
                bkv.borrow_mut().global_eff_pos[s] += 1;
            }
        }
        let pos = self.host_pos as i32;
        let mut out_i32 = vec![0i32; b_len];
        unsafe {
            let slot = self.pos_stage_idx.get();
            self.pos_stage_idx.set((slot + 1) & 127);
            let h_pos = (self.h_pos_stage.host_ptr as *mut i32).add(slot * 2);
            *h_pos = pos;
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    self.d_pos.ptr,
                    h_pos.cast(),
                    4,
                    self.ctx.compute_stream,
                ),
                "HtoDAsync(pos)",
            )?;
            if let Some(ref bkv) = self.basin_kv {
                let gpos = bkv.borrow().global_eff_pos[self.cur_seq] as i32;
                let h_gpos = h_pos.add(1);
                *h_gpos = gpos;
                check_cu(
                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                        self.d_global_pos.ptr,
                        h_gpos.cast(),
                        4,
                        self.ctx.compute_stream,
                    ),
                    "HtoDAsync(global_pos)",
                )?;
            }
            check_cu(
                (self.ctx.api.cuMemcpyDtoH_v2)(
                    out_i32.as_mut_ptr().cast(),
                    self.d_spec_tokens_out.ptr,
                    b_len * 4,
                ),
                "DtoH(ms_tokens_out)",
            )?;
        }
        let mut out_toks: Vec<u32> = out_i32.into_iter().map(|v| v as u32).collect();
        for (row_idx, (&s, tok)) in seqs.iter().zip(out_toks.iter_mut()).enumerate() {
            if self.seq_forbid_thinking.get(s).copied().unwrap_or(false)
                && *tok == crate::tiktoken::TOK_CONTENT_THINKING
            {
                *tok = self.resample_forbid_thinking_row(Some(row_idx))?;
            }
        }
        Ok(out_toks)
    }

    /// Speculative verify round over several sequences (#107 stage 3). `runs[r] = (seq, tokens)`
    /// feeds `tokens` (the last accepted token, then drafts) to `seq` at consecutive positions;
    /// all runs share one batched pass of at most `MAX_MS_ROWS` rows. Returns every row's greedy
    /// token, which equals what B = 1 decode steps of that sequence would produce. Positions and
    /// `short_conv4` histories do not move until `commit_verify_round` keeps each run's
    /// accepted prefix.
    /// Issue `#1540`: Maximum rows a single `verify_round` call can accept (`<= MAX_MS_ROWS`).
    pub fn verify_row_capacity_1540(&self) -> usize {
        MAX_MS_ROWS.min(self.prefill.capacity)
    }

    /// Issue `#1540`: Remaining context headroom (`max_ctx - pos`) for sequence `seq`.
    pub fn seq_rem_ctx_1540(&self, seq: usize) -> usize {
        let pos =
            if crate::generated_low_ir::ink2_is_cur_seq_1208_ir(seq as u64, self.cur_seq as u64) {
                self.host_pos
            } else {
                self.seq_pos.get(seq).copied().unwrap_or(0)
            };
        self.max_ctx.saturating_sub(pos)
    }

    pub fn verify_round(&mut self, runs: &[(usize, &[u32])]) -> Result<Vec<Vec<u32>>, String> {
        let b_len: usize = runs.iter().map(|r| r.1.len()).sum();
        let max_rows = MAX_MS_ROWS.min(self.prefill.capacity);
        if !crate::generated_low_ir::ink2_ms_rows_valid_1208_ir(
            b_len as u64,
            max_rows as u64,
            b_len as u64,
        ) || runs.is_empty()
        {
            return Err(format!("verify_round: 1..={max_rows} rows"));
        }
        if self.attn_split_g == 0 {
            return Err("verify_round needs split-KV attention".into());
        }
        if self.fns.short_conv4_vms.is_none() || self.fns.conv_commit_ms.is_none() {
            return Err("cubin lacks ink2_short_conv4_vms / ink2_conv_commit_ms".into());
        }
        if self.d_ms_xrec.is_none() {
            self.d_ms_xrec = Some(DeviceBuf::alloc_zeroed(
                &self.ctx,
                N_SLOT * CONV_XREC_SLOT_FLOATS * 4,
            )?);
        }
        let use_verify_graph = self.enable_cuda_graph && self.ms_graph;
        let b_exec = if use_verify_graph {
            crate::generated_low_ir::ink2_verify_bucket_rows_1710_ir(b_len as u64, max_rows as u64)
                as usize
        } else {
            b_len
        };
        let mut rows = Vec::with_capacity(b_exec * 2);
        let mut global_rows = if self.basin_kv.is_some() {
            Vec::with_capacity(b_exec * 2)
        } else {
            Vec::new()
        };
        let mut js = Vec::with_capacity(b_exec);
        let mut tokens = Vec::with_capacity(b_exec);
        for (i, &(s, toks)) in runs.iter().enumerate() {
            if !crate::generated_low_ir::ink2_verify_run_valid_1208_ir(
                s as u64,
                self.n_seqs as u64,
                toks.len() as u64,
            ) || runs[..i].iter().any(|r| r.0 == s)
            {
                return Err(format!("verify_round: bad, repeated or empty sequence {s}"));
            }
            let pos = if crate::generated_low_ir::ink2_is_cur_seq_1208_ir(
                s as u64,
                self.cur_seq as u64,
            ) {
                self.host_pos
            } else {
                self.seq_pos[s]
            };
            if !crate::generated_low_ir::ink2_ctx_fits_1208_ir(
                pos as u64,
                toks.len() as u64,
                self.max_ctx as u64,
            ) {
                return Err(format!("verify_round: sequence {s} would pass max_ctx"));
            }
            let gpos = self
                .basin_kv
                .as_ref()
                .map(|bkv| bkv.borrow().global_eff_pos[s]);
            for (j, &t) in toks.iter().enumerate() {
                rows.push((pos + j) as i32);
                rows.push(s as i32);
                if let Some(gp) = gpos {
                    global_rows.push((gp + j) as i32);
                    global_rows.push(s as i32);
                }
                js.push(j as i32);
                tokens.push(t);
            }
        }
        if b_exec > b_len {
            let pad_tok = tokens[0];
            for _ in b_len..b_exec {
                rows.push(-1);
                rows.push(0);
                if !global_rows.is_empty() {
                    global_rows.push(-1);
                    global_rows.push(0);
                }
                js.push(0);
                tokens.push(pad_tok);
            }
        }
        self.ctx.bind_current()?;
        unsafe {
            if !global_rows.is_empty() {
                check_cu(
                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                        self.d_ms_global_rows.ptr,
                        global_rows.as_ptr().cast(),
                        b_exec * 8,
                        self.ctx.compute_stream,
                    ),
                    "HtoD(ms_global_rows)",
                )?;
            }
            for (dst, src, bytes, what) in [
                (
                    self.d_ms_rows.ptr,
                    rows.as_ptr().cast::<c_void>(),
                    b_exec * 8,
                    "HtoD(ms_rows)",
                ),
                (
                    self.d_ms_j.ptr,
                    js.as_ptr().cast(),
                    b_exec * 4,
                    "HtoD(ms_j)",
                ),
                (
                    self.d_ms_tokens.ptr,
                    tokens.as_ptr().cast(),
                    b_exec * 4,
                    "HtoD(ms_tokens)",
                ),
            ] {
                check_cu(
                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(dst, src, bytes, self.ctx.compute_stream),
                    what,
                )?;
            }
        }
        self.ms_rows.set(self.d_ms_rows.ptr);
        self.ms_xrec
            .set(self.d_ms_xrec.as_ref().map_or(0, |b| b.ptr));
        let hits = if use_verify_graph {
            let h = self.ms_verify_hits.entry(b_exec).or_insert(0);
            *h += 1;
            *h
        } else {
            0
        };
        let r = if !use_verify_graph {
            self.enqueue_batch_step_impl(
                self.ctx.compute_stream,
                self.d_ms_tokens.ptr,
                b_exec,
                BatchHeadMode::AllHeads,
                false,
            )
        } else if let Some(g) = self.ms_verify_graphs.get(&b_exec) {
            g.replay()
        } else if crate::generated_low_ir::ink2_graph_capture_ready_1208_ir(hits as u64) {
            let ctx_clone = Arc::clone(&self.ctx);
            let tok_ptr = self.d_ms_tokens.ptr;
            match CapturedGraphExec::capture(&ctx_clone, |stream| {
                self.enqueue_batch_step_impl(
                    stream,
                    tok_ptr,
                    b_exec,
                    BatchHeadMode::AllHeads,
                    false,
                )
            }) {
                Ok(g) => {
                    let r = g.replay();
                    self.ms_verify_graphs.insert(b_exec, g);
                    r
                }
                Err(e) => Err(e),
            }
        } else {
            self.enqueue_batch_step_impl(
                self.ctx.compute_stream,
                self.d_ms_tokens.ptr,
                b_exec,
                BatchHeadMode::AllHeads,
                false,
            )
        };
        self.ms_rows.set(0);
        self.ms_xrec.set(0);
        r?;
        self.ctx.sync_compute()?;
        let mut out_i32 = vec![0i32; b_len];
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoH_v2)(
                    out_i32.as_mut_ptr().cast(),
                    self.d_spec_tokens_out.ptr,
                    b_len * 4,
                ),
                "DtoH(ms_tokens_out)",
            )?;
        }
        self.ms_verify_runs = runs.iter().map(|r| (r.0, r.1.len())).collect();
        let mut out = Vec::with_capacity(runs.len());
        let mut b = 0;
        for &(s, toks) in runs {
            let forbid_s = self.seq_forbid_thinking.get(s).copied().unwrap_or(false);
            let mut row_preds = Vec::with_capacity(toks.len());
            for (j, &raw_v) in out_i32[b..b + toks.len()].iter().enumerate() {
                let mut v = raw_v as u32;
                if forbid_s && v == crate::tiktoken::TOK_CONTENT_THINKING {
                    v = self.resample_forbid_thinking_row(Some(b + j))?;
                }
                row_preds.push(v);
            }
            out.push(row_preds);
            b += toks.len();
        }
        Ok(out)
    }

    /// Keeps the first `keep[r]` rows (`1..=len`) of each run of the last `verify_round`:
    /// advances those sequences' positions and sets their `short_conv4` histories to what
    /// `keep[r]` B = 1 decode steps would have left. Later rows' KV entries are overwritten
    /// by the next rounds, as in single-sequence speculative decoding.
    pub fn commit_verify_round(&mut self, keep: &[usize]) -> Result<(), String> {
        let runs = std::mem::take(&mut self.ms_verify_runs);
        if !crate::generated_low_ir::ink2_commit_verify_len_match_1208_ir(
            keep.len() as u64,
            runs.len() as u64,
        ) {
            return Err("commit_verify_round: one keep count per run".into());
        }
        let mut table = Vec::with_capacity(runs.len() * 4);
        let mut first = 0usize;
        for (&(s, len), &k) in runs.iter().zip(keep) {
            if !crate::generated_low_ir::ink2_commit_verify_keep_valid_1208_ir(k as u64, len as u64)
            {
                return Err(format!("commit_verify_round: keep {k} outside 1..={len}"));
            }
            table.extend_from_slice(&[first as i32, k as i32, s as i32, 0]);
            first += len;
        }
        let f = self
            .fns
            .conv_commit_ms
            .ok_or("cubin lacks ink2_conv_commit_ms")?;
        let xrec = self
            .d_ms_xrec
            .as_ref()
            .ok_or("commit_verify_round without a round")?;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    self.d_ms_runs.ptr,
                    table.as_ptr().cast(),
                    table.len() * 4,
                    self.ctx.compute_stream,
                ),
                "HtoD(ms_runs)",
            )?;
        }
        let mut p_x = xrec.ptr;
        let mut p_h = self.d_conv_hist_ptrs.ptr;
        let mut p_r = self.d_ms_runs.ptr;
        let mut stride = MAX_MS_ROWS as i32;
        let mut args: [*mut c_void; 4] = [
            (&mut p_x as *mut _) as *mut c_void,
            (&mut p_h as *mut _) as *mut c_void,
            (&mut p_r as *mut _) as *mut c_void,
            (&mut stride as *mut _) as *mut c_void,
        ];
        self.launch_smem_3d(
            self.ctx.compute_stream,
            f,
            (9, (N_SLOT * 4) as u32, runs.len() as u32),
            256,
            0,
            &mut args,
        )?;
        self.ctx.sync_compute()?;
        for (&(s, _), &k) in runs.iter().zip(keep) {
            if crate::generated_low_ir::ink2_is_cur_seq_1208_ir(s as u64, self.cur_seq as u64) {
                self.host_pos += k;
            } else {
                self.seq_pos[s] += k;
            }
            if let Some(ref bkv) = self.basin_kv {
                bkv.borrow_mut().global_eff_pos[s] += k;
            }
        }
        for (&(s, len), &k) in runs.iter().zip(keep) {
            if let Some((d, drafted)) = self.draft_sel[s].pending.take() {
                self.draft_sel[s].record(d, drafted.min(len - 1), k - 1);
            }
        }
        // DSpark: each sequence's drafter context takes its kept rows' taps.
        if let Some(d) = &mut self.drafter {
            let taps = self
                .prefill
                .d_taps
                .as_ref()
                .ok_or("missing DSpark tap storage")?;
            let mut first = 0usize;
            for (&(s, len), &k) in runs.iter().zip(keep) {
                d.select_seq(s)?;
                d.enqueue_add_ctx(
                    self.ctx.compute_stream,
                    taps.ptr + (first * D * 4) as u64,
                    self.prefill.capacity,
                    k,
                )?;
                first += len;
            }
            d.select_seq(self.cur_seq)?;
        }
        // DFlash 2: batched multi-slot context ring commit (#1710).
        if let Some(d) = &mut self.dflash2 {
            let taps = self
                .prefill
                .d_taps
                .as_ref()
                .ok_or("missing drafter tap storage")?;
            d.enqueue_add_ctx_batch(
                self.ctx.compute_stream,
                taps.ptr,
                self.prefill.capacity,
                &runs,
                keep,
            )?;
            d.select_seq(self.cur_seq)?;
        }
        let pos = self.host_pos as i32;
        unsafe {
            let slot = self.pos_stage_idx.get();
            self.pos_stage_idx.set((slot + 1) & 127);
            let h_pos = (self.h_pos_stage.host_ptr as *mut i32).add(slot * 2);
            *h_pos = pos;
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    self.d_pos.ptr,
                    h_pos.cast(),
                    4,
                    self.ctx.compute_stream,
                ),
                "HtoDAsync(pos)",
            )?;
            if let Some(ref bkv) = self.basin_kv {
                let gpos = bkv.borrow().global_eff_pos[self.cur_seq] as i32;
                let h_gpos = h_pos.add(1);
                *h_gpos = gpos;
                check_cu(
                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                        self.d_global_pos.ptr,
                        h_gpos.cast(),
                        4,
                        self.ctx.compute_stream,
                    ),
                    "HtoDAsync(global_pos)",
                )?;
            }
        }
        Ok(())
    }

    /// DSpark drafts for several sequences at once: `reqs[i] = (seq, next_tok, max_k)`. Each
    /// sequence drafts from its own context and scratch on its own stream, so the drafts run
    /// concurrently; the tokens equal `draft_for_seq` one sequence at a time.
    pub fn draft_for_seqs(
        &mut self,
        reqs: &[(usize, u32, usize)],
    ) -> Result<Vec<Vec<u32>>, String> {
        match (self.dflash2.is_some(), self.drafter.is_some()) {
            (true, false) => return self.draft_for_seqs_dflash2(reqs),
            (false, false) => return Ok(vec![Vec::new(); reqs.len()]),
            (false, true) => return self.draft_for_seqs_dspark(reqs),
            (true, true) => {}
        }
        // Both loaded: each sequence drafts with its currently better drafter.
        let picks: Vec<usize> = reqs
            .iter()
            .map(|&(seq, _, _)| self.draft_sel[seq].pick())
            .collect();
        let df2: Vec<(usize, u32, usize)> = reqs
            .iter()
            .zip(&picks)
            .filter(|(_, &d)| d == 0)
            .map(|(r, _)| *r)
            .collect();
        let dsp: Vec<(usize, u32, usize)> = reqs
            .iter()
            .zip(&picks)
            .filter(|(_, &d)| d == 1)
            .map(|(r, _)| *r)
            .collect();
        let mut df2_out = self.draft_for_seqs_dflash2(&df2)?.into_iter();
        let mut dsp_out = if dsp.is_empty() {
            Vec::new()
        } else {
            self.draft_for_seqs_dspark(&dsp)?
        }
        .into_iter();
        let mut out = Vec::with_capacity(reqs.len());
        for (&(seq, _, _), &d) in reqs.iter().zip(&picks) {
            let draft = if d == 0 {
                df2_out.next()
            } else {
                dsp_out.next()
            }
            .unwrap_or_default();
            self.draft_sel[seq].pending = Some((d, draft.len()));
            out.push(draft);
        }
        Ok(out)
    }

    /// DSpark drafts for several sequences (`draft_for_seqs`).
    pub(crate) fn draft_for_seqs_dspark(
        &mut self,
        reqs: &[(usize, u32, usize)],
    ) -> Result<Vec<Vec<u32>>, String> {
        while self.draft_streams.len() < reqs.len() {
            let mut st: CUstream = core::ptr::null_mut();
            unsafe {
                check_cu(
                    (self.ctx.api.cuStreamCreate)(&mut st, 1 /* CU_STREAM_NON_BLOCKING */),
                    "cuStreamCreate(draft)",
                )?;
            }
            self.draft_streams.push(st);
        }
        if self.draft_ready.is_null() {
            unsafe {
                check_cu(
                    (self.ctx.api.cuEventCreate)(&mut self.draft_ready, CU_EVENT_DISABLE_TIMING),
                    "cuEventCreate(draft_ready)",
                )?;
            }
        }
        // Drafts read the contexts the compute stream last appended to.
        unsafe {
            check_cu(
                (self.ctx.api.cuEventRecord)(self.draft_ready, self.ctx.compute_stream),
                "cuEventRecord(draft_ready)",
            )?;
        }
        let n_drafts = reqs.iter().filter(|r| r.2 > 0).count();
        if crate::generated_low_ir::ink2_draft_batch_min_1208_ir(n_drafts as u64)
            && self.fns.q8_dp4a_gemm_b_ms4.is_some()
            && self.hot_env.draft_batch_unembed
        {
            return self.draft_for_seqs_batched(reqs);
        }
        let mut pending = Vec::with_capacity(reqs.len());
        for (i, &(seq, tok, max_k)) in reqs.iter().enumerate() {
            let pos = if crate::generated_low_ir::ink2_is_cur_seq_1208_ir(
                seq as u64,
                self.cur_seq as u64,
            ) {
                self.host_pos
            } else {
                self.seq_pos[seq]
            };
            let max_k = max_k.min(self.max_ctx.saturating_sub(pos + 1));
            let stream = self.draft_streams[i];
            unsafe {
                check_cu(
                    (self.ctx.api.cuStreamWaitEvent)(stream, self.draft_ready, 0),
                    "cuStreamWaitEvent(draft)",
                )?;
            }
            let d = self.drafter.as_mut().unwrap();
            d.select_seq(seq)?;
            pending.push(d.enqueue_draft(
                stream,
                self.embed.ptr(),
                self.embed_norm.ptr,
                self.unembed_q8.ptrs_2(),
                tok,
                max_k,
            )?);
        }
        while self.draft_front_done.len() < reqs.len() {
            let mut ev: CUevent = core::ptr::null_mut();
            unsafe {
                check_cu(
                    (self.ctx.api.cuEventCreate)(&mut ev, 2 /* CU_EVENT_DISABLE_TIMING */),
                    "cuEventCreate(draft_join)",
                )?;
            }
            self.draft_front_done.push(ev);
        }
        if !reqs.is_empty() {
            let s0 = self.draft_streams[0];
            for i in 1..reqs.len() {
                unsafe {
                    check_cu(
                        (self.ctx.api.cuEventRecord)(
                            self.draft_front_done[i],
                            self.draft_streams[i],
                        ),
                        "cuEventRecord(draft_join)",
                    )?;
                    check_cu(
                        (self.ctx.api.cuStreamWaitEvent)(s0, self.draft_front_done[i], 0),
                        "cuStreamWaitEvent(draft_join)",
                    )?;
                }
            }
            self.ctx.sync_stream(s0)?;
        }
        let mut out = Vec::with_capacity(reqs.len());
        for (i, &(seq, _, _)) in reqs.iter().enumerate() {
            let (k, tau) = pending[i];
            let d = self.drafter.as_mut().unwrap();
            d.select_seq(seq)?;
            out.push(if k == 0 {
                Vec::new()
            } else {
                d.finish_draft(k, tau)?
            });
        }
        let cur = self.cur_seq;
        self.drafter.as_mut().unwrap().select_seq(cur)?;
        Ok(out)
    }

    /// Multi-sequence `BatchDFlash2` (#317 Track 3): enqueues all active slots asynchronously on
    /// `compute_stream` with a SINGLE `sync_stream` barrier and confidence-adaptive `D-cut`.
    pub(crate) fn draft_for_seqs_dflash2(
        &mut self,
        reqs: &[(usize, u32, usize)],
    ) -> Result<Vec<Vec<u32>>, String> {
        let clamped: Vec<(usize, u32, usize)> = reqs
            .iter()
            .map(|&(seq, tok, max_k)| {
                let pos = if crate::generated_low_ir::ink2_is_cur_seq_1208_ir(
                    seq as u64,
                    self.cur_seq as u64,
                ) {
                    self.host_pos
                } else {
                    self.seq_pos[seq]
                };
                (seq, tok, max_k.min(self.max_ctx.saturating_sub(pos + 1)))
            })
            .collect();
        let cert_ref = self.cert_head.as_ref();
        let d = self.dflash2.as_mut().unwrap();
        let out = d.draft_tokens_batch_with_cert_1711(
            self.ctx.compute_stream,
            self.embed.ptr(),
            self.embed_norm.ptr,
            self.unembed_q8.ptrs_3(),
            cert_ref,
            &clamped,
        )?;
        let cur = self.cur_seq;
        self.dflash2.as_mut().unwrap().select_seq(cur)?;
        Ok(out)
    }

    /// `draft_for_seqs` with one unembed GEMM for every sequence's 7 hidden rows (#107 stage 3e):
    /// each sequence's drafter layers run on its own stream, the shared `[VOCAB, D]` unembed is
    /// read once for all of them on draft stream 0, and then each Markov head reads its slice.
    /// Drafts only steer speculation: the verified tokens are unchanged.
    pub(crate) fn draft_for_seqs_batched(
        &mut self,
        reqs: &[(usize, u32, usize)],
    ) -> Result<Vec<Vec<u32>>, String> {
        let n = reqs.len();
        let make_ev = |ctx: &CudaContextHandle| -> Result<CUevent, String> {
            let mut ev: CUevent = core::ptr::null_mut();
            unsafe {
                check_cu(
                    (ctx.api.cuEventCreate)(&mut ev, CU_EVENT_DISABLE_TIMING),
                    "cuEventCreate(draft batch)",
                )?;
            }
            Ok(ev)
        };
        while self.draft_front_done.len() < n {
            let ev = make_ev(&self.ctx)?;
            self.draft_front_done.push(ev);
        }
        if self.draft_base_ready.is_null() {
            self.draft_base_ready = make_ev(&self.ctx)?;
        }
        if self.draft_batch_bufs.as_ref().is_none_or(|b| b.0 < n) {
            let rows = 7 * n;
            self.draft_batch_bufs = Some((
                n,
                DeviceBuf::alloc_zeroed(&self.ctx, rows * D)?,
                DeviceBuf::alloc_zeroed(&self.ctx, rows * (D / 64) * 4)?,
                DeviceBuf::alloc_zeroed(&self.ctx, rows * VOCAB * 4)?,
            ));
        }
        let (x_q8, x_sc, base) = {
            let b = self.draft_batch_bufs.as_ref().unwrap();
            (b.1.ptr, b.2.ptr, b.3.ptr)
        };
        // Phase A: drafter layers per sequence; hidden rows 1..7 of draft `slot` -> rows 7 slot ..
        let mut pending = vec![(0usize, 0.0f32, usize::MAX); n];
        let mut slot = 0usize;
        for (i, &(seq, tok, max_k)) in reqs.iter().enumerate() {
            let pos = if crate::generated_low_ir::ink2_is_cur_seq_1208_ir(
                seq as u64,
                self.cur_seq as u64,
            ) {
                self.host_pos
            } else {
                self.seq_pos[seq]
            };
            let max_k = max_k.min(self.max_ctx.saturating_sub(pos + 1));
            let stream = self.draft_streams[i];
            unsafe {
                check_cu(
                    (self.ctx.api.cuStreamWaitEvent)(stream, self.draft_ready, 0),
                    "cuStreamWaitEvent(draft)",
                )?;
            }
            let d = self.drafter.as_mut().unwrap();
            d.select_seq(seq)?;
            let dst = (
                x_q8 + (slot * 7 * D) as u64,
                x_sc + (slot * 7 * (D / 64) * 4) as u64,
            );
            let (k, tau) = d.enqueue_draft_front(
                stream,
                self.embed.ptr(),
                self.embed_norm.ptr,
                None,
                tok,
                max_k,
                Some(dst),
            )?;
            if crate::generated_low_ir::ink2_df2_has_rows_1208_ir(k as u64) {
                pending[i] = (k, tau, slot);
                slot += 1;
                unsafe {
                    check_cu(
                        (self.ctx.api.cuEventRecord)(self.draft_front_done[i], stream),
                        "cuEventRecord(draft front)",
                    )?;
                }
            }
        }
        // Phase B: one unembed GEMM over all `7 slot` rows on draft stream 0.
        if crate::generated_low_ir::ink2_df2_has_rows_1208_ir(slot as u64) {
            let s0 = self.draft_streams[0];
            for (i, p) in pending.iter().enumerate() {
                if p.2 != usize::MAX && i != 0 {
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuStreamWaitEvent)(s0, self.draft_front_done[i], 0),
                            "cuStreamWaitEvent(draft front)",
                        )?;
                    }
                }
            }
            let rows = 7 * slot;
            let mut pw = self.unembed_q8.codes_ptr();
            let mut pws = self.unembed_q8.scales64_ptr();
            let mut px = x_q8;
            let mut pxs = x_sc;
            let mut py = base;
            let mut r = VOCAB as i32;
            let mut c = D as i32;
            let mut bi = rows as i32;
            let mut ys = VOCAB as i32;
            let mut sc = 0.0f32;
            let mut args: [*mut c_void; 10] = [
                (&mut pw as *mut _) as *mut c_void,
                (&mut pws as *mut _) as *mut c_void,
                (&mut px as *mut _) as *mut c_void,
                (&mut pxs as *mut _) as *mut c_void,
                (&mut py as *mut _) as *mut c_void,
                (&mut r as *mut _) as *mut c_void,
                (&mut c as *mut _) as *mut c_void,
                (&mut bi as *mut _) as *mut c_void,
                (&mut ys as *mut _) as *mut c_void,
                (&mut sc as *mut _) as *mut c_void,
            ];
            let f = self.fns.q8_dp4a_gemm_b_ms4.unwrap();
            let grid = ((VOCAB as u32).div_ceil(16), (rows as u32).div_ceil(32));
            self.launch(s0, f, grid, 256, &mut args)?;
            unsafe {
                check_cu(
                    (self.ctx.api.cuEventRecord)(self.draft_base_ready, s0),
                    "cuEventRecord(draft base)",
                )?;
            }
        }
        // Phase C: Markov heads on each sequence's stream.
        for (i, &(seq, _, _)) in reqs.iter().enumerate() {
            let (k, tau, sl) = pending[i];
            if sl == usize::MAX {
                continue;
            }
            let stream = self.draft_streams[i];
            if i != 0 {
                unsafe {
                    check_cu(
                        (self.ctx.api.cuStreamWaitEvent)(stream, self.draft_base_ready, 0),
                        "cuStreamWaitEvent(draft base)",
                    )?;
                }
            }
            let d = self.drafter.as_mut().unwrap();
            d.select_seq(seq)?;
            d.enqueue_markov(stream, k, tau, base + (sl * 7 * VOCAB * 4) as u64)?;
        }
        if n > 0 {
            let s0 = self.draft_streams[0];
            for i in 1..n {
                unsafe {
                    check_cu(
                        (self.ctx.api.cuEventRecord)(
                            self.draft_front_done[i],
                            self.draft_streams[i],
                        ),
                        "cuEventRecord(draft_batch_join)",
                    )?;
                    check_cu(
                        (self.ctx.api.cuStreamWaitEvent)(s0, self.draft_front_done[i], 0),
                        "cuStreamWaitEvent(draft_batch_join)",
                    )?;
                }
            }
            self.ctx.sync_stream(s0)?;
        }
        let mut out = Vec::with_capacity(n);
        for (i, &(seq, _, _)) in reqs.iter().enumerate() {
            let (k, tau, sl) = pending[i];
            let d = self.drafter.as_mut().unwrap();
            d.select_seq(seq)?;
            out.push(if sl == usize::MAX {
                Vec::new()
            } else {
                d.finish_draft(k, tau)?
            });
        }
        let cur = self.cur_seq;
        self.drafter.as_mut().unwrap().select_seq(cur)?;
        Ok(out)
    }

    /// DSpark drafts (up to `max_k`) for sequence `seq` after its pending token `next_tok`,
    /// from that sequence's own drafter context. Empty without a drafter (`--spec 0`).
    pub fn draft_for_seq(
        &mut self,
        seq: usize,
        next_tok: u32,
        max_k: usize,
    ) -> Result<Vec<u32>, String> {
        if self.dflash2.is_some() {
            return Ok(self
                .draft_for_seqs(&[(seq, next_tok, max_k)])?
                .pop()
                .unwrap_or_default());
        }
        let Some(d) = self.drafter.as_mut() else {
            return Ok(Vec::new());
        };
        let pos = if seq == self.cur_seq {
            self.host_pos
        } else {
            self.seq_pos[seq]
        };
        let max_k = max_k.min(self.max_ctx.saturating_sub(pos + 1));
        d.select_seq(seq)?;
        let r = d.draft_tokens(
            self.ctx.compute_stream,
            self.embed.ptr(),
            self.embed_norm.ptr,
            self.unembed_q8.ptrs_2(),
            next_tok,
            max_k,
        );
        d.select_seq(self.cur_seq)?;
        r
    }

    /// Benchmark-only: move the decode position to `pos` without prefilling the rows in between.
    /// Those KV rows hold whatever the cache contains (zeros after load), so the logits are not
    /// meaningful, but each decode step reads exactly as many KV rows as a real `pos`-token
    /// context does. Used by `bench` (`LEANSONIC_BENCH_DECODE_AT`) to time long-context decode
    /// without a multi-minute prefill.
    pub fn bench_jump_position(&mut self, pos: usize) -> Result<(), String> {
        if !crate::generated_low_ir::ink2_bench_pos_valid_1208_ir(
            pos as u64,
            self.host_pos as u64,
            self.max_ctx as u64,
        ) {
            return Err(format!(
                "bench_jump_position: {pos} must be in [{}, {})",
                self.host_pos, self.max_ctx
            ));
        }
        self.ctx.bind_current()?;
        self.ctx.sync_compute()?;
        let p = pos as i32;
        unsafe {
            let slot = self.pos_stage_idx.get();
            self.pos_stage_idx.set((slot + 1) & 127);
            let h_pos = (self.h_pos_stage.host_ptr as *mut i32).add(slot * 2);
            *h_pos = p;
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    self.d_pos.ptr,
                    h_pos.cast(),
                    4,
                    self.ctx.compute_stream,
                ),
                "HtoDAsync(bench pos)",
            )?;
        }
        self.ctx.sync_compute()?;
        self.host_pos = pos;
        Ok(())
    }

    /// `O(1)` Rewind of all 48 slots' `short_conv4` histories + `*d_pos` / `host_pos` (`keep < b_len`).
    pub fn rewind_speculative(&mut self, keep: usize, b_len: usize) -> Result<(), String> {
        if crate::generated_low_ir::ink2_need_rewind_1208_ir(keep as u64, b_len as u64) {
            let mut pseq = self.d_conv_seq.ptr;
            let mut phist = self.d_conv_hist_ptrs.ptr + (self.cur_seq * N_SLOT * 4 * 8) as u64;
            let mut ppos = self.d_pos.ptr;
            let mut kp = keep as i32;
            let mut bi = b_len as i32;
            let mut args: [*mut c_void; 5] = [
                (&mut pseq as *mut _) as *mut c_void,
                (&mut phist as *mut _) as *mut c_void,
                (&mut ppos as *mut _) as *mut c_void,
                (&mut kp as *mut _) as *mut c_void,
                (&mut bi as *mut _) as *mut c_void,
            ];
            self.launch(
                self.ctx.compute_stream,
                self.fns.conv_rewind,
                (9, (N_SLOT * 4) as u32),
                256,
                &mut args,
            )?;
            let rewind_n = b_len - keep;
            self.host_pos -= rewind_n;
            if let Some(ref bkv) = self.basin_kv {
                let mut b = bkv.borrow_mut();
                let gp = &mut b.global_eff_pos[self.cur_seq];
                *gp = gp.saturating_sub(rewind_n);
                let mut pg = self.d_global_pos.ptr;
                let mut delta = -(rewind_n as i32);
                let mut g_args: [*mut c_void; 2] = [
                    (&mut pg as *mut _) as *mut c_void,
                    (&mut delta as *mut _) as *mut c_void,
                ];
                self.launch(
                    self.ctx.compute_stream,
                    self.fns.inc_pos_by,
                    (1, 1),
                    32,
                    &mut g_args,
                )?;
            }
        }
        Ok(())
    }

    pub fn set_pattern_extrap(&mut self, enable: bool) {
        self.pattern_extrap = enable;
    }

    /// Unified Greedy Generation Loop (`spec_k == 0` -> CUDA Graph Solo; `spec_k > 0` -> Pattern/DSpark/Suffix + Batch Verify).
    /// Guarantees `0-ULP` lossless greedy token identity (`spec_k == 0` == `spec_k > 0`)!
    pub fn generate_greedy_tokens(
        &mut self,
        first_next: u32,
        n_gen: usize,
        stop_tok: Option<u32>,
        prompt_tokens: &[u32],
        on_token: impl FnMut(u32),
    ) -> Result<(Vec<u32>, u32), String> {
        self.generate_greedy_tokens_with_filter_1685(
            first_next,
            n_gen,
            stop_tok,
            prompt_tokens,
            None,
            on_token,
        )
    }

    /// Issue `#1685`: Unified greedy generation loop (`spec_k == 0` Solo + `spec_k > 0` Speculative)
    /// with optional lazy single-row `ScriptGuard` validator (`0 B` D2H on unhit tokens).
    #[allow(clippy::type_complexity)]
    pub fn generate_greedy_tokens_with_filter_1685(
        &mut self,
        first_next: u32,
        n_gen: usize,
        stop_tok: Option<u32>,
        prompt_tokens: &[u32],
        mut row_filter: Option<
            &mut dyn FnMut(&Inkling2GpuEngine, Option<usize>, u32) -> Result<u32, String>,
        >,
        mut on_token: impl FnMut(u32),
    ) -> Result<(Vec<u32>, u32), String> {
        if !crate::generated_low_ir::ink2_df2_has_rows_1208_ir(n_gen as u64) {
            return Ok((Vec::new(), first_next));
        }

        let mut out_ids = Vec::with_capacity(n_gen);
        let mut cur_tok = if let Some(rf) = row_filter.as_deref_mut() {
            rf(self, None, first_next)?
        } else {
            first_next
        };

        if crate::generated_low_ir::ink2_spec_disabled_1208_ir(self.spec_k as u64) {
            for step in 0..n_gen {
                if Some(cur_tok) == stop_tok {
                    break;
                }
                out_ids.push(cur_tok);
                on_token(cur_tok);
                if stop_tok.is_some() && out_ids.len() >= n_gen {
                    break;
                }
                if step + 1 < n_gen || stop_tok.is_none() {
                    let raw_next = self.forward_greedy_token(cur_tok)?;
                    cur_tok = if let Some(rf) = row_filter.as_deref_mut() {
                        rf(self, None, raw_next)?
                    } else {
                        raw_next
                    };
                }
            }
            return Ok((out_ids, cur_tok));
        }

        // Speculative Decoding (`DSpark` `mtp.safetensors` GPU Drafter or `SuffixDrafter` fallback)
        // Context copy (#177): with the neural drafter loaded, a round whose last
        // `spec_copy_match()` tokens already occurred in the prompt or output proposes the
        // tokens that followed them instead of running the drafter. Verification keeps the
        // output greedy-exact.
        let spilled = self.spilled_expert_layers > 0;
        let has_neural = self.has_neural_drafter();
        let copy_match = if has_neural {
            spec_copy_match()
        } else if spilled {
            std::env::var("LEANSONIC_SPEC_SPILLED_MATCH")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(8)
        } else {
            0
        };
        let mut copy_index = ContextCopyIndex::new(copy_match);
        let track_hist = !has_neural || copy_match > 0 || self.pattern_extrap;
        let mut full_hist: Vec<u32> = if track_hist {
            let mut h = Vec::with_capacity(prompt_tokens.len() + n_gen + 8);
            h.extend_from_slice(prompt_tokens);
            h
        } else {
            Vec::new()
        };

        let mut steps_done = 0usize;
        // Draft pause: after `pause_after` steps in a row without an accepted draft, decode
        // the next `pause_len` tokens without drafting (8, doubling to 64 while drafts keep
        // failing). Drafting a context that rejects everything costs a full drafter pass per
        // token (e.g. 128K: drafter attention over the whole context). The emitted tokens are
        // the greedy tokens either way. `LEANSONIC_SPEC_PAUSE=0` disables the pause.
        let has_hot_pool = self.hot_expert_pool.is_some();
        let eff_spilled = spilled && !has_hot_pool;
        let pause_after: usize = if eff_spilled { 2 } else { 4 };
        let spilled_k_cap: usize = if !spilled {
            usize::MAX
        } else {
            std::env::var("LEANSONIC_SPEC_SPILLED_K")
                .ok()
                .and_then(|v| v.parse().ok())
                .filter(|&k| k >= 1)
                .unwrap_or_else(|| {
                    let spilled_fb = crate::generated_low_ir::ink2_spilled_fallback_1208_ir(
                        self.spilled_expert_layers as u64,
                    );
                    crate::generated_low_ir::ink2_spilled_spec_k_cap_1711_ir(
                        has_hot_pool,
                        has_neural,
                        spilled_fb,
                        self.stage_host_up,
                    ) as usize
                })
        };
        let pause_enabled = std::env::var("LEANSONIC_SPEC_PAUSE").map_or(true, |v| v != "0");
        let (mut zero_streak, mut pause_left, mut pause_len) = (0usize, 0usize, 8usize);
        let (mut wide_sfx_streak, mut wide_sfx_cooldown, mut wide_sfx_backoff) = (0u64, 0u64, 0u64);
        let mut solo_ns_ema: f64 = 0.0;
        let mut spec_ns_ema: f64 = 0.0;
        let mut last_verify_row = None;
        while steps_done < n_gen {
            if Some(cur_tok) == stop_tok {
                break;
            }
            let rem_steps = n_gen - steps_done;
            let short_cap = if self.has_short_decode_regime() && self.host_pos < SHORT_UNSPLIT_CTX {
                SHORT_UNSPLIT_CTX - 1 - self.host_pos
            } else {
                usize::MAX
            };
            let max_draft = self
                .spec_k
                .min(spilled_k_cap)
                .min(rem_steps.saturating_sub(1))
                .min(self.max_ctx.saturating_sub(self.host_pos + 1))
                .min(short_cap);

            let paused = pause_left > 0;
            pause_left = pause_left.saturating_sub(1);
            // Cost pause: time the rounds where a verify can lose to solo decode, i.e. a neural
            // drafter on spilled layers, or the n-gram Suffix drafter on resident layers (no
            // neural drafter: auto released it, or none is loaded). Measured on the 16 GB pack at
            // 24/24, untimed Suffix rounds ran at 1.4–1.9 tok/step on prose / chat, 11% under solo.
            // (Spilled runs without a neural drafter only copy >= 8-token repeats: unchanged.)
            let step_t0 = (pause_enabled && (has_neural == eff_spilled)).then(Instant::now);
            let copy_max_draft = if !eff_spilled && self.spec_k > 0 {
                std::env::var("LEANSONIC_SPEC_COPY_MAX")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(MAX_SPEC_TOKENS - 1)
                    .min(MAX_SPEC_TOKENS - 1)
                    .min(rem_steps.saturating_sub(1))
                    .min(self.max_ctx.saturating_sub(self.host_pos + 1))
                    .min(short_cap)
            } else {
                max_draft
            };
            let rem_ctx = self.max_ctx.saturating_sub(self.host_pos);
            let pat_max_draft = if self.pattern_extrap && !paused && row_filter.is_none() {
                crate::generated_low_ir::ink2_pattern_max_draft_1349_ir(
                    MAX_SPEC_TOKENS as u64,
                    spilled_k_cap as u64,
                    rem_steps as u64,
                    rem_ctx as u64,
                    short_cap as u64,
                    true,
                    false,
                    eff_spilled,
                ) as usize
            } else {
                0
            };
            let pat_drafts = if pat_max_draft > 0 {
                crate::pattern_extrap::extrapolate_pattern_tokens(
                    &full_hist,
                    &[cur_tok],
                    pat_max_draft,
                    VOCAB,
                    true,
                    false,
                    rem_ctx,
                )
                .map(|p| p.tokens)
                .unwrap_or_default()
            } else {
                Vec::new()
            };
            let used_pattern = !pat_drafts.is_empty();
            let mut probed_wide_suffix = false;
            let allow_wide_template = self.pattern_extrap && row_filter.is_none();
            let copied = if used_pattern || copy_max_draft == 0 || paused {
                Vec::new()
            } else {
                let mut tpl_drafts = Vec::new();
                if crate::generated_low_ir::nc_wide_suffix_pre_eligible_1678_ir(
                    allow_wide_template,
                    wide_sfx_cooldown,
                    copy_max_draft as u64,
                ) {
                    let min_direct = if wide_sfx_streak > 0 {
                        crate::generated_spec::NC_WIDE_SUFFIX_POST_MIN_MATCH_1678_SSOT
                    } else {
                        crate::generated_spec::NC_WIDE_SUFFIX_PRE_MIN_MATCH_1678_SSOT
                    };
                    if let Some((toks, eff_m)) =
                        crate::pattern_extrap::extrapolate_gapped_or_min_suffix_with_decimal_1709(
                            &full_hist,
                            &[cur_tok],
                            wide_sfx_streak,
                            min_direct,
                            copy_max_draft,
                            VOCAB,
                            self.decimal_table_1675.as_deref(),
                        )
                    {
                        let cap = crate::generated_low_ir::nc_wide_suffix_draft_cap_1678_ir(
                            wide_sfx_streak,
                            eff_m as u64,
                            copy_max_draft as u64,
                        ) as usize;
                        let take = toks.len().min(cap);
                        if crate::generated_low_ir::nc_wide_suffix_pre_admit_1678_ir(
                            false,
                            wide_sfx_streak,
                            eff_m as u64,
                            take as u64,
                        ) {
                            tpl_drafts = toks[..take].to_vec();
                            probed_wide_suffix = true;
                        }
                    }
                }
                if !tpl_drafts.is_empty() {
                    tpl_drafts
                } else {
                    let direct_cap =
                        copy_max_draft.min(crate::generated_spec::INK2_COPY_DIRECT_MAX_K_1709_SSOT);
                    copy_index.run(&full_hist, cur_tok, direct_cap)
                }
            };
            let drafts = if used_pattern {
                self.spec_pattern_rounds += 1;
                pat_drafts
            } else if max_draft == 0 || paused {
                Vec::new()
            } else if !copied.is_empty() {
                if has_neural {
                    self.spec_copy_rounds += 1;
                }
                copied
            } else if let Some(ref mut d) = self.dflash2 {
                let df2_max_k = crate::generated_low_ir::ink2_df2_effective_max_k_1711_ir(
                    max_draft as u64,
                    spilled,
                    has_hot_pool,
                ) as usize;
                let df2_min_tau_bps = if spilled && has_hot_pool {
                    crate::generated_spec::INK2_SPILLED_POOL_DF2_TAU_BPS_1711_SSOT
                } else {
                    0
                };
                let mut df2_drafts = d.draft_tokens_with_cert_and_tau_floor_1711(
                    self.ctx.compute_stream,
                    self.embed.ptr(),
                    self.embed_norm.ptr,
                    self.unembed_q8.ptrs_3(),
                    self.cert_head.as_ref(),
                    cur_tok,
                    df2_max_k,
                    df2_min_tau_bps,
                )?;
                let cur_drafts = df2_drafts.len();
                if crate::generated_low_ir::nc_wide_suffix_post_eligible_1678_ir(
                    allow_wide_template,
                    wide_sfx_cooldown,
                    cur_drafts as u64,
                    copy_max_draft as u64,
                ) {
                    let rem_budget = copy_max_draft - cur_drafts;
                    let min_direct = if wide_sfx_streak > 0 {
                        crate::generated_spec::NC_WIDE_SUFFIX_POST_MIN_MATCH_1678_SSOT
                    } else {
                        crate::generated_spec::NC_WIDE_SUFFIX_PRE_MIN_MATCH_1678_SSOT
                    };
                    let mut anchor = Vec::with_capacity(1 + cur_drafts);
                    anchor.push(cur_tok);
                    anchor.extend_from_slice(&df2_drafts);
                    if let Some((toks, eff_m)) =
                        crate::pattern_extrap::extrapolate_gapped_or_min_suffix_with_decimal_1709(
                            &full_hist,
                            &anchor,
                            wide_sfx_streak,
                            min_direct,
                            rem_budget,
                            VOCAB,
                            self.decimal_table_1675.as_deref(),
                        )
                    {
                        let total_cap = crate::generated_low_ir::nc_wide_suffix_draft_cap_1678_ir(
                            wide_sfx_streak,
                            eff_m as u64,
                            copy_max_draft as u64,
                        ) as usize;
                        let take = toks.len().min(total_cap.saturating_sub(cur_drafts));
                        if crate::generated_low_ir::nc_wide_suffix_post_admit_1678_ir(
                            false,
                            wide_sfx_streak,
                            eff_m as u64,
                            take as u64,
                        ) {
                            df2_drafts.extend_from_slice(&toks[..take]);
                            probed_wide_suffix = true;
                        }
                    }
                }
                df2_drafts
            } else if let Some(ref mut d) = self.drafter {
                d.draft_tokens(
                    self.ctx.compute_stream,
                    self.embed.ptr(),
                    self.embed_norm.ptr,
                    self.unembed_q8.ptrs_2(),
                    cur_tok,
                    max_draft,
                )?
            } else if spilled {
                // On PCIe-spilled 16 GB GPUs without a neural drafter, `copy_index` (`>= 8`-token
                // rolling hash) already handled high-confidence repeats in O(1); avoid low-order
                // 2/3-gram guesses whose rejected verify batches cost 2.5x PCIe bandwidth.
                Vec::new()
            } else {
                SuffixDrafter::draft_from_history(&full_hist, cur_tok, max_draft)
            };

            if drafts.is_empty() {
                if pause_enabled && has_neural && !paused && max_draft > 0 {
                    zero_streak += 1;
                    if crate::generated_low_ir::ink2_streak_paused_1208_ir(
                        zero_streak as u64,
                        pause_after as u64,
                    ) {
                        pause_left = pause_len;
                        pause_len = (pause_len * 2).min(64);
                        zero_streak = 0;
                    }
                }
                out_ids.push(cur_tok);
                on_token(cur_tok);
                if track_hist {
                    full_hist.push(cur_tok);
                }
                steps_done += 1;
                if stop_tok.is_some()
                    && crate::generated_low_ir::ink2_gen_limit_reached_1208_ir(
                        out_ids.len() as u64,
                        n_gen as u64,
                    )
                {
                    break;
                }
                let solo_t0 = step_t0.map(|_| Instant::now());
                let raw_next = self.forward_greedy_token(cur_tok)?;
                cur_tok = if let Some(rf) = row_filter.as_deref_mut() {
                    rf(self, None, raw_next)?
                } else {
                    raw_next
                };
                if let Some(t0) = solo_t0 {
                    let ns = t0.elapsed().as_nanos() as f64;
                    solo_ns_ema = if solo_ns_ema == 0.0 {
                        ns
                    } else {
                        0.75 * solo_ns_ema + 0.25 * ns
                    };
                }
                last_verify_row = None;
                continue;
            }

            let k_len = drafts.len();
            let b_len = k_len + 1;
            let mut verify_in = Vec::with_capacity(b_len);
            verify_in.push(cur_tok);
            verify_in.extend_from_slice(&drafts);

            let mut preds = self.forward_verify_batch_tokens(&verify_in)?;
            self.spec_verify_steps += 1;
            self.spec_drafted_total += k_len;

            let mut accepted = 0usize;
            loop {
                if let Some(rf) = row_filter.as_deref_mut() {
                    preds[accepted] = rf(self, Some(accepted), preds[accepted])?;
                }
                if accepted < k_len {
                    if stop_tok.is_some() && Some(verify_in[accepted]) == stop_tok {
                        break;
                    }
                    if preds[accepted] == drafts[accepted] {
                        accepted += 1;
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }
            self.spec_accepted_total += accepted;
            if used_pattern || probed_wide_suffix {
                self.spec_pattern_accepted += accepted;
            }
            if allow_wide_template {
                wide_sfx_cooldown = crate::generated_low_ir::nc_wide_suffix_next_cooldown_1678_ir(
                    probed_wide_suffix,
                    accepted as u64,
                    k_len as u64,
                    wide_sfx_cooldown,
                    wide_sfx_backoff,
                );
                wide_sfx_backoff = crate::generated_low_ir::nc_wide_suffix_next_backoff_1678_ir(
                    probed_wide_suffix,
                    accepted as u64,
                    k_len as u64,
                    wide_sfx_backoff,
                );
                wide_sfx_streak = crate::generated_low_ir::nc_wide_suffix_next_streak_1678_ir(
                    probed_wide_suffix,
                    accepted as u64,
                    k_len as u64,
                    wide_sfx_streak,
                );
            }
            let mut slower_than_solo = false;
            if let Some(t0) = step_t0 {
                let ns_per_tok = (t0.elapsed().as_nanos() as f64) / ((accepted + 1) as f64);
                spec_ns_ema = if spec_ns_ema == 0.0 {
                    ns_per_tok
                } else {
                    0.7 * spec_ns_ema + 0.3 * ns_per_tok
                };
                if solo_ns_ema > 0.0 && spec_ns_ema > solo_ns_ema * 1.03 {
                    pause_left = pause_left.max(pause_len);
                    pause_len = (pause_len * 2).min(64);
                    slower_than_solo = true;
                }
            }
            if crate::generated_low_ir::ink2_df2_has_rows_1208_ir(accepted as u64) {
                zero_streak = 0;
                // An accepted draft resets the pause only when drafting is not losing to solo.
                if !slower_than_solo {
                    pause_len = 8;
                }
            } else if pause_enabled {
                zero_streak += 1;
                if crate::generated_low_ir::ink2_streak_paused_1208_ir(
                    zero_streak as u64,
                    pause_after as u64,
                ) {
                    pause_left = pause_len;
                    pause_len = (pause_len * 2).min(64);
                    zero_streak = 0;
                }
            }
            // With a stop policy the scalar path leaves its terminal token
            // unconsumed, both for EOS and for the output-length limit.
            let verified = accepted + 1;
            let hit_stop = Some(verify_in[accepted]) == stop_tok;
            let terminal = stop_tok.is_some() && (hit_stop || verified == rem_steps);
            let keep = verified - usize::from(terminal);
            // A verify round starts with a non-stop token and rem_steps >= 2.
            debug_assert!(keep > 0);
            if crate::generated_low_ir::ink2_need_rewind_1208_ir(keep as u64, b_len as u64) {
                self.rewind_speculative(keep, b_len)?;
            }
            self.enqueue_drafter_context(keep)?;
            self.poll_hot_expert_pool_1711()?;

            let emitted = verified - usize::from(hit_stop);
            for &token in &verify_in[..emitted] {
                out_ids.push(token);
                on_token(token);
                if track_hist {
                    full_hist.push(token);
                }
            }
            last_verify_row = Some(keep - 1);
            steps_done += emitted;
            if terminal {
                cur_tok = verify_in[accepted];
                break;
            }
            cur_tok = preds[accepted];
        }

        // A verify batch writes all rows into d_spec_logits. Preserve the
        // last committed row once so read_last_logits() observes it even
        // after a rejected draft or an EOS exit. Scalar steps write d_logits.
        if let Some(row) = last_verify_row {
            if self
                .cert_head
                .as_ref()
                .is_some_and(|ch| ch.should_dispatch(1))
            {
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                            self.d_act_q8_64.ptr,
                            self.prefill.d_b_act_codes.ptr + (row * D) as u64,
                            D,
                            self.ctx.compute_stream,
                        ),
                        "copy committed speculative act_q8",
                    )?;
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                            self.d_act_sc_64.ptr,
                            self.prefill.d_b_act_scales.ptr + (row * (D / 64) * 4) as u64,
                            (D / 64) * 4,
                            self.ctx.compute_stream,
                        ),
                        "copy committed speculative act_sc",
                    )?;
                }
                self.logits_dirty.set(true);
            } else {
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                            self.d_logits.ptr,
                            self.d_spec_logits.ptr + (row * VOCAB * 4) as u64,
                            VOCAB * 4,
                            self.ctx.compute_stream,
                        ),
                        "copy committed speculative logits",
                    )?;
                }
                self.logits_dirty.set(false);
            }
        }

        Ok((out_ids, cur_tok))
    }

    pub(crate) fn enqueue_copy_n(
        &self,
        stream: CUstream,
        src: CUdeviceptr,
        dst: CUdeviceptr,
        n_floats: usize,
    ) -> Result<(), String> {
        let mut p_src = src;
        let mut p_dst = dst;
        let mut n = n_floats as i32;
        let mut args: [*mut c_void; 3] = [
            (&mut p_src as *mut _) as *mut c_void,
            (&mut p_dst as *mut _) as *mut c_void,
            (&mut n as *mut _) as *mut c_void,
        ];
        let grid_x = (n_floats as u32).div_ceil(256);
        self.launch(stream, self.fns.copy_d, (grid_x, 1), 256, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn enqueue_ctrl_n_b_inner(
        &self,
        stream: CUstream,
        cur_ptr: CUdeviceptr,
        msg_ptr: CUdeviceptr,
        ctrl: &CtrlGpu,
        n_ctrls: u32,
        b_len: usize,
        norm_bf16_ready: bool,
    ) -> Result<(), String> {
        let b_u32 = b_len as u32;
        let mut b_i32 = b_len as i32;
        let mut p_cur = cur_ptr;
        let mut p_msg = msg_ptr;
        let mut p_down = ctrl.down.ptr;
        let mut p_g = self.prefill.d_b_ctrl_g.ptr;
        if let (true, Some(f_norm), Some(f_tc)) = (
            self.tc_bf16 && self.tc_rows(b_len),
            self.fns.ctrl_norm_bf16_b,
            self.fns.bf16_tc_gemm_b,
        ) {
            // Offset past `mlp_hidden` + `router_logits` (`capacity * (D + N_EXP) * 4`) inside `pair_output`
            // so `ctrl_norm_bf16_b` is 100% disjoint even when `cur_ptr == layer_workspace.mlp_hidden`!
            let mut p_bf16 = self.prefill.layer_workspace.pair_output.ptr
                + (self.prefill.capacity * (D + N_EXP) * 4) as u64;
            if !norm_bf16_ready {
                let mut norm_args: [*mut c_void; 3] = [
                    (&mut p_cur as *mut _) as *mut c_void,
                    (&mut p_msg as *mut _) as *mut c_void,
                    (&mut p_bf16 as *mut _) as *mut c_void,
                ];
                self.launch(stream, f_norm, (n_ctrls * b_u32, 1), 256, &mut norm_args)?;
            }
            let mut rows = 64i32;
            let mut cols = (2 * D) as i32;
            let t_blocks = b_u32.div_ceil(64);
            let mut t_blocks_i32 = t_blocks as i32;
            let mut gemm_args: [*mut c_void; 7] = [
                (&mut p_down as *mut _) as *mut c_void,
                (&mut p_bf16 as *mut _) as *mut c_void,
                (&mut p_g as *mut _) as *mut c_void,
                (&mut rows as *mut _) as *mut c_void,
                (&mut cols as *mut _) as *mut c_void,
                (&mut b_i32 as *mut _) as *mut c_void,
                (&mut t_blocks_i32 as *mut _) as *mut c_void,
            ];
            self.launch(stream, f_tc, (1, t_blocks * n_ctrls), 256, &mut gemm_args)?;
        } else {
            let mut args1: [*mut c_void; 5] = [
                (&mut p_cur as *mut _) as *mut c_void,
                (&mut p_msg as *mut _) as *mut c_void,
                (&mut p_down as *mut _) as *mut c_void,
                (&mut p_g as *mut _) as *mut c_void,
                (&mut b_i32 as *mut _) as *mut c_void,
            ];
            // A short batch has too few blocks to amortize an eight-wide tile.
            // Optional symbols also support previously built external cubins.
            let (down, grid) = match (
                self.fns.ctrl_down_r8_t2_b,
                self.fns.ctrl_down_r4_b,
                self.fns.ctrl_down_r8_b,
            ) {
                (Some(f), _, _)
                    if crate::generated_low_ir::ink2_batch_ge64_single_seq_1208_ir(
                        b_len as u64,
                        self.ms_rows.get(),
                    ) =>
                {
                    (f, (8, n_ctrls * b_u32.div_ceil(2)))
                }
                (_, Some(f), _)
                    if crate::generated_low_ir::ink2_ctrl_apply_mid_work_1208_ir(
                        (n_ctrls * b_u32) as u64,
                    ) =>
                {
                    (f, (16, n_ctrls * b_u32))
                }
                (_, _, Some(f))
                    if crate::generated_low_ir::ink2_draft_batch_min_1208_ir(
                        (n_ctrls * b_u32) as u64,
                    ) =>
                {
                    (f, (8, n_ctrls * b_u32))
                }
                _ => (self.fns.ctrl_down_b, (64, n_ctrls * b_u32)),
            };
            self.launch(stream, down, grid, 256, &mut args1)?;
        }

        let mut p_gain = ctrl.gain.ptr;
        let mut p_forget = ctrl.forget.ptr;
        if self.tc_bf16 && self.tc_rows(b_len) {
            if let Some(f_apply_tc) = self.fns.ctrl_apply_tc_b {
                let t_blocks = b_u32.div_ceil(64);
                let mut tb = t_blocks as i32;
                let mut args_tc: [*mut c_void; 7] = [
                    (&mut p_cur as *mut _) as *mut c_void,
                    (&mut p_msg as *mut _) as *mut c_void,
                    (&mut p_g as *mut _) as *mut c_void,
                    (&mut p_gain as *mut _) as *mut c_void,
                    (&mut p_forget as *mut _) as *mut c_void,
                    (&mut b_i32 as *mut _) as *mut c_void,
                    (&mut tb as *mut _) as *mut c_void,
                ];
                return self.launch(
                    stream,
                    f_apply_tc,
                    (72, t_blocks * n_ctrls),
                    256,
                    &mut args_tc,
                );
            }
        }
        let mut args2: [*mut c_void; 6] = [
            (&mut p_cur as *mut _) as *mut c_void,
            (&mut p_msg as *mut _) as *mut c_void,
            (&mut p_g as *mut _) as *mut c_void,
            (&mut p_gain as *mut _) as *mut c_void,
            (&mut p_forget as *mut _) as *mut c_void,
            (&mut b_i32 as *mut _) as *mut c_void,
        ];
        if crate::generated_low_ir::ink2_batch_ge16_single_seq_1208_ir(
            b_len as u64,
            self.ms_rows.get(),
        ) {
            if let Some(f_t8) = self.fns.ctrl_apply_t8_b {
                return self.launch(
                    stream,
                    f_t8,
                    (9, n_ctrls * b_u32.div_ceil(8)),
                    256,
                    &mut args2,
                );
            }
        }
        if let Some(f_coal) = self.fns.ctrl_apply_coalesced_b {
            self.launch(stream, f_coal, (36, n_ctrls * b_u32), 64, &mut args2)
        } else {
            self.launch(
                stream,
                self.fns.ctrl_apply_b,
                (9, n_ctrls * b_u32),
                256,
                &mut args2,
            )
        }
    }

    pub(crate) fn enqueue_rmsnorm_quant_q8_64_b(
        &self,
        stream: CUstream,
        inp_ptr: CUdeviceptr,
        gamma_ptr: CUdeviceptr,
        count: u32,
        b_len: usize,
    ) -> Result<(), String> {
        let mut pin = inp_ptr;
        let mut pg = gamma_ptr;
        let mut pq = self.prefill.d_b_act_codes.ptr;
        let mut ps = self.prefill.d_b_act_scales.ptr;
        let mut b_i32 = b_len as i32;
        let mut args: [*mut c_void; 5] = [
            (&mut pin as *mut _) as *mut c_void,
            (&mut pg as *mut _) as *mut c_void,
            (&mut pq as *mut _) as *mut c_void,
            (&mut ps as *mut _) as *mut c_void,
            (&mut b_i32 as *mut _) as *mut c_void,
        ];
        self.launch(
            stream,
            self.fns.rmsnorm_quant_q8_64_b,
            (b_len as u32, count),
            256,
            &mut args,
        )
    }

    pub(crate) fn enqueue_quant_q8_64_b(
        &self,
        stream: CUstream,
        x_ptr: CUdeviceptr,
        cols: usize,
        b_len: usize,
    ) -> Result<(), String> {
        let mut px = x_ptr;
        let mut pq = self.prefill.d_b_act_codes.ptr;
        let mut ps = self.prefill.d_b_act_scales.ptr;
        let mut c = cols as i32;
        let mut args: [*mut c_void; 4] = [
            (&mut px as *mut _) as *mut c_void,
            (&mut pq as *mut _) as *mut c_void,
            (&mut ps as *mut _) as *mut c_void,
            (&mut c as *mut _) as *mut c_void,
        ];
        self.launch(
            stream,
            self.fns.quant_q8_64_b,
            ((cols / 64) as u32, b_len as u32),
            64,
            &mut args,
        )
    }

    pub(crate) fn enqueue_quant_q8_16_b(
        &self,
        stream: CUstream,
        x_ptr: CUdeviceptr,
        n_vecs: usize,
        cols: usize,
    ) -> Result<(), String> {
        self.enqueue_quant_q8_groups(
            stream,
            x_ptr,
            self.prefill.d_b_act_codes.ptr,
            self.prefill.d_b_act_scales.ptr,
            n_vecs,
            cols,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn enqueue_q8_gemm_slice_at(
        &self,
        stream: CUstream,
        w: &PlanarQ8Gpu,
        row_offset: usize,
        rows: i32,
        act_slot: usize,
        b_len: usize,
        y_ptr: CUdeviceptr,
        y_stride: i32,
        softcap: f32,
    ) -> Result<(), String> {
        self.enqueue_q8_gemm_ptrs(
            stream,
            w.codes.ptr,
            w.scales64.ptr,
            w.cols,
            row_offset,
            rows,
            act_slot,
            b_len,
            y_ptr,
            y_stride,
            softcap,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn enqueue_q8_gemm_ptrs(
        &self,
        stream: CUstream,
        w_codes_ptr: CUdeviceptr,
        w_scales_ptr: CUdeviceptr,
        w_cols: i32,
        row_offset: usize,
        rows: i32,
        act_slot: usize,
        b_len: usize,
        y_ptr: CUdeviceptr,
        y_stride: i32,
        softcap: f32,
    ) -> Result<(), String> {
        let cols = w_cols as usize;
        assert!(
            cols > 0 && cols.is_multiple_of(64),
            "ink2_q8_dp4a_gemm_b requires positive cols divisible by 64, got {cols}"
        );
        let mut pw = w_codes_ptr + (row_offset * cols) as u64;
        let mut pws = w_scales_ptr + (row_offset * (cols / 64) * 4) as u64;
        let mut px = self.prefill.d_b_act_codes.ptr + (act_slot * b_len * cols) as u64;
        let mut pxs = self.prefill.d_b_act_scales.ptr + (act_slot * b_len * (cols / 64) * 4) as u64;
        let mut py = y_ptr;
        let mut r = rows;
        let mut c = w_cols;
        let mut b_i32 = b_len as i32;
        let mut ys = y_stride;
        let mut sc = softcap;
        let mut args: [*mut c_void; 10] = [
            (&mut pw as *mut _) as *mut c_void,
            (&mut pws as *mut _) as *mut c_void,
            (&mut px as *mut _) as *mut c_void,
            (&mut pxs as *mut _) as *mut c_void,
            (&mut py as *mut _) as *mut c_void,
            (&mut r as *mut _) as *mut c_void,
            (&mut c as *mut _) as *mut c_void,
            (&mut b_i32 as *mut _) as *mut c_void,
            (&mut ys as *mut _) as *mut c_void,
            (&mut sc as *mut _) as *mut c_void,
        ];
        if self.tc_q8 && self.tc_rows(b_len) {
            if let Some(f_tc) = self.fns.q8_tc_gemm_b {
                let grid_x = (rows as u32).div_ceil(128);
                let grid_y = (b_len as u32).div_ceil(128);
                return self.launch_smem(stream, f_tc, (grid_x, grid_y), 512, 64_512, &mut args);
            }
        }
        let grid_x = (rows as u32).div_ceil(16);
        if crate::generated_low_ir::ink2_is_spec_batch_1208_ir(b_len as u64)
            && cols <= crate::generated_spec::INK2_DF2_FAST_GEMM_COLS_SSOT
            && self.hot_env.q8_r8_b8
        {
            if crate::generated_low_ir::ink2_shape_eq_1208_ir(
                cols as u64,
                crate::generated_spec::INK2_D_SSOT as u64,
            ) {
                if let Some(f_c2304) = self.fns.q8_gemm_c2304_r8_b8 {
                    let tiles = (rows as u32).div_ceil(8);
                    let gx = crate::generated_low_ir::ink2_q8_c2304_grid_x_1208_ir(
                        rows as u64,
                        tiles as u64,
                    ) as u32;
                    let mut r8_args: [*mut c_void; 9] = [
                        (&mut pw as *mut _) as *mut c_void,
                        (&mut pws as *mut _) as *mut c_void,
                        (&mut px as *mut _) as *mut c_void,
                        (&mut pxs as *mut _) as *mut c_void,
                        (&mut py as *mut _) as *mut c_void,
                        (&mut r as *mut _) as *mut c_void,
                        (&mut b_i32 as *mut _) as *mut c_void,
                        (&mut ys as *mut _) as *mut c_void,
                        (&mut sc as *mut _) as *mut c_void,
                    ];
                    return self.launch(stream, f_c2304, (gx, 1), 256, &mut r8_args);
                }
            } else if crate::generated_low_ir::ink2_shape_eq_1208_ir(
                cols as u64,
                crate::generated_spec::INK2_DF2_FAST_GEMM_COLS_SSOT as u64,
            ) && softcap == 0.0
            {
                if let Some(f_c3072) = self.fns.q8_gemm_c3072_r8_b8 {
                    let gx = (rows as u32).div_ceil(8);
                    let mut r8_args: [*mut c_void; 8] = [
                        (&mut pw as *mut _) as *mut c_void,
                        (&mut pws as *mut _) as *mut c_void,
                        (&mut px as *mut _) as *mut c_void,
                        (&mut pxs as *mut _) as *mut c_void,
                        (&mut py as *mut _) as *mut c_void,
                        (&mut r as *mut _) as *mut c_void,
                        (&mut b_i32 as *mut _) as *mut c_void,
                        (&mut ys as *mut _) as *mut c_void,
                    ];
                    return self.launch(stream, f_c3072, (gx, 1), 256, &mut r8_args);
                }
            }
        }
        if crate::generated_low_ir::ink2_q8_b8_fast_ok_1208_ir(b_len as u64, cols as u64) {
            if let Some(f_b8) = self.fns.q8_dp4a_gemm_b8_fast {
                return self.launch(stream, f_b8, (grid_x, 1), 256, &mut args);
            }
        }
        let grid_y = (b_len as u32).div_ceil(8);
        // #107 / #420: multi-sequence and `9..=16` verify rounds use `ink2_q8_dp4a_gemm_b`
        // arithmetic with 4 or 8 token tiles per block, loading each weight fragment once.
        if crate::generated_low_ir::ink2_q8_verify_row_ok_1208_ir(b_len as u64, self.ms_rows.get())
            && self.ms_gemm_tiles
        {
            let wide = grid_y > 4;
            let f = if wide {
                self.fns.q8_dp4a_gemm_b_ms8
            } else {
                self.fns.q8_dp4a_gemm_b_ms4
            };
            if let Some(f) = f {
                let gy = grid_y.div_ceil(if wide { 8 } else { 4 });
                return self.launch(stream, f, (grid_x, gy), 256, &mut args);
            }
        }
        self.launch(
            stream,
            self.fns.q8_dp4a_gemm_b,
            (grid_x, grid_y),
            256,
            &mut args,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn enqueue_short_conv4_par_b(
        &self,
        stream: CUstream,
        cur_ptr: CUdeviceptr,
        in_stride: i32,
        w_ptr: CUdeviceptr,
        dyn_ptr: CUdeviceptr,
        dyn_f4_stride: i32,
        hist_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        out_stride: i32,
        res_ptr: CUdeviceptr,
        res_stride: i32,
        save_blk_ptr: CUdeviceptr,
        channels: i32,
        b_len: usize,
        has_dyn: i32,
        do_res_add: i32,
    ) -> Result<bool, String> {
        // Multi-sequence rounds keep per-row histories (`ink2_short_conv4_ms`).
        if !self.par_conv
            || !crate::generated_low_ir::ink2_par_conv_eligible_1208_ir(
                b_len as u64,
                self.ms_rows.get(),
            )
        {
            return Ok(false);
        }
        let (Some(f_par), Some(f_commit)) = (
            self.fns.short_conv4_save_par_b,
            self.fns.short_conv4_commit_hist_b,
        ) else {
            return Ok(false);
        };
        let mut p_cur = cur_ptr;
        let mut ins = in_stride;
        let mut p_w = w_ptr;
        let mut p_dyn = dyn_ptr;
        let mut df4 = dyn_f4_stride;
        let mut p_hist = hist_ptr;
        let mut p_out = out_ptr;
        let mut outs = out_stride;
        let mut p_res = res_ptr;
        let mut ress = res_stride;
        let mut p_save = save_blk_ptr;
        let mut ch = channels;
        let mut bi = b_len as i32;
        let mut hd = has_dyn;
        let mut dr = do_res_add;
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
            (&mut p_save as *mut _) as *mut c_void,
            (&mut ch as *mut _) as *mut c_void,
            (&mut bi as *mut _) as *mut c_void,
            (&mut hd as *mut _) as *mut c_void,
            (&mut dr as *mut _) as *mut c_void,
        ];
        let gx = (channels as u32).div_ceil(256);
        let gy = (b_len as u32).div_ceil(32);
        let vec4_ok = ((channels | in_stride | out_stride | res_stride) & 3) == 0
            && ((cur_ptr | out_ptr | res_ptr | save_blk_ptr) & 15) == 0
            && cur_ptr != out_ptr;
        if let Some(f_vec4) = self.fns.short_conv4_save_par_vec4_b.filter(|_| vec4_ok) {
            let gx4 = ((channels as u32) / 4).div_ceil(128);
            self.launch(stream, f_vec4, (gx4, gy), 128, &mut args)?;
        } else {
            self.launch(stream, f_par, (gx, gy), 256, &mut args)?;
        }

        let mut c_args: [*mut c_void; 5] = [
            (&mut p_cur as *mut _) as *mut c_void,
            (&mut ins as *mut _) as *mut c_void,
            (&mut p_hist as *mut _) as *mut c_void,
            (&mut ch as *mut _) as *mut c_void,
            (&mut bi as *mut _) as *mut c_void,
        ];
        self.launch(stream, f_commit, (gx, 1), 256, &mut c_args)?;
        Ok(true)
    }

    /// Row-independent short convolution of a multi-sequence round (#107): row `b` steps the
    /// history of sequence `ms_rows[b].y` (`hist_seq0` + `seq * hist_seq_bytes`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn enqueue_short_conv4_ms(
        &self,
        stream: CUstream,
        cur: CUdeviceptr,
        in_stride: i32,
        w: CUdeviceptr,
        dyn_ptr: CUdeviceptr,
        dyn_f4_stride: i32,
        hist_seq0: CUdeviceptr,
        hist_seq_bytes: u64,
        out: CUdeviceptr,
        out_stride: i32,
        res: CUdeviceptr,
        res_stride: i32,
        save_prev: CUdeviceptr,
        channels: i32,
        b_len: usize,
        has_dyn: i32,
        do_res_add: i32,
        slot_idx: usize,
        kind_off: usize,
    ) -> Result<(), String> {
        let (mut p_cur, mut ins, mut p_w, mut p_dyn, mut df4, mut p_hist) =
            (cur, in_stride, w, dyn_ptr, dyn_f4_stride, hist_seq0);
        let (mut p_out, mut outs, mut p_res, mut ress, mut p_save) =
            (out, out_stride, res, res_stride, save_prev);
        let mut p_rows = self.ms_rows.get();
        let (mut ch, mut hd, mut dr) = (channels, has_dyn, do_res_add);
        let mut hsf = (hist_seq_bytes / 4) as i32;
        let grid = ((channels as u32).div_ceil(256), b_len as u32);
        let xrec_base = self.ms_xrec.get();
        if crate::generated_low_ir::ink2_flag_set_1208_ir(xrec_base) {
            // Verify round: rows read earlier rows of their sequence; histories are committed
            // afterwards (`commit_verify_round`).
            let mut p_j = self.d_ms_j.ptr;
            let mut p_x = xrec_base
                + ((slot_idx * CONV_XREC_SLOT_FLOATS + kind_off * MAX_MS_ROWS) * 4) as u64;
            if crate::generated_low_ir::ink2_flag_set_1208_ir(save_prev) {
                let f = self
                    .fns
                    .short_conv4_save_vms
                    .ok_or("cubin lacks ink2_short_conv4_save_vms")?;
                let mut args: [*mut c_void; 18] = [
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
                    (&mut p_rows as *mut _) as *mut c_void,
                    (&mut p_j as *mut _) as *mut c_void,
                    (&mut p_x as *mut _) as *mut c_void,
                    (&mut ch as *mut _) as *mut c_void,
                    (&mut hd as *mut _) as *mut c_void,
                    (&mut dr as *mut _) as *mut c_void,
                    (&mut hsf as *mut _) as *mut c_void,
                ];
                return self.launch(stream, f, grid, 256, &mut args);
            }
            let f = self
                .fns
                .short_conv4_vms
                .ok_or("cubin lacks ink2_short_conv4_vms")?;
            let mut args: [*mut c_void; 17] = [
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
                (&mut p_rows as *mut _) as *mut c_void,
                (&mut p_j as *mut _) as *mut c_void,
                (&mut p_x as *mut _) as *mut c_void,
                (&mut ch as *mut _) as *mut c_void,
                (&mut hd as *mut _) as *mut c_void,
                (&mut dr as *mut _) as *mut c_void,
                (&mut hsf as *mut _) as *mut c_void,
            ];
            return self.launch(stream, f, grid, 256, &mut args);
        }
        if crate::generated_low_ir::ink2_flag_set_1208_ir(save_prev) {
            let f = self
                .fns
                .short_conv4_save_ms
                .ok_or("cubin lacks ink2_short_conv4_save_ms")?;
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
                (&mut p_rows as *mut _) as *mut c_void,
                (&mut ch as *mut _) as *mut c_void,
                (&mut hd as *mut _) as *mut c_void,
                (&mut dr as *mut _) as *mut c_void,
                (&mut hsf as *mut _) as *mut c_void,
            ];
            self.launch(stream, f, grid, 256, &mut args)
        } else {
            let f = self
                .fns
                .short_conv4_ms
                .ok_or("cubin lacks ink2_short_conv4_ms")?;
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
                (&mut p_rows as *mut _) as *mut c_void,
                (&mut ch as *mut _) as *mut c_void,
                (&mut hd as *mut _) as *mut c_void,
                (&mut dr as *mut _) as *mut c_void,
                (&mut hsf as *mut _) as *mut c_void,
            ];
            self.launch(stream, f, grid, 256, &mut args)
        }
    }
}
