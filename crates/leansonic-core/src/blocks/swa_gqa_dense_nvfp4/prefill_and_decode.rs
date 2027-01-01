//! `SwaGqaDenseNvfp4Engine` prefill, multi-slot batched decode, DFlash-2 verify, and streaming.

use super::*;

impl SwaGqaDenseNvfp4Engine {
    /// Prefills `tokens` into a specific KV slot (`0..self.max_slots`) and returns the greedy next token.
    pub fn prefill_slot(&mut self, slot: usize, tokens: &[u32]) -> Result<u32, String> {
        let _ = self.ctx.bind_current();
        self.deactivate_basin_stage_reuse();
        let res = self.prefill_slot_inner(slot, tokens);
        if res.is_ok() && slot == 0 {
            self.push_recent_tokens(tokens);
        }
        if res.is_err() {
            self.deactivate_basin_stage_reuse();
            if self.use_host_mapped {
                self.basin_stage_k = None;
                self.basin_stage_v = None;
            }
        }
        res
    }

    pub(super) fn prefill_slot_inner(
        &mut self,
        slot: usize,
        tokens: &[u32],
    ) -> Result<u32, String> {
        if !mg_slot_in_bounds_1236_ir(slot as u64, self.max_slots as u64) {
            return Err(format!(
                "prefill_slot: slot {slot} >= max_slots {}",
                self.max_slots
            ));
        }
        if !mg_non_empty_1236_ir(tokens.len() as u64) {
            return Err("prefill_slot: empty prompt".to_string());
        }
        let mut cur_pos = self.slot_pos[slot];
        if !mg_pos_fits_ctx_1236_ir(cur_pos as u64, tokens.len() as u64, self.max_ctx as u64) {
            return Err(format!(
                "prefill_slot: slot {slot} pos {cur_pos} + {} exceeds max_ctx {}",
                tokens.len(),
                self.max_ctx
            ));
        }
        let use_basin_stage = mg_use_basin_stage_1236_ir(
            self.basin_cfg.is_some(),
            cur_pos as u64,
            tokens.len() as u64,
            self.basin_cfg.map_or(0, |c| c.working_set as u64),
        );
        if self.basin_cfg.is_some()
            && !use_basin_stage
            && !mg_pos_fits_ctx_1236_ir(
                self.slot_full_pos[slot] as u64,
                tokens.len() as u64,
                self.gpu_full_cap as u64,
            )
        {
            return Err(format!(
                "prefill_slot: BasinKV slot {slot} full_pos {} + {} exceeds gpu_full_cap {}",
                self.slot_full_pos[slot],
                tokens.len(),
                self.gpu_full_cap
            ));
        }
        if use_basin_stage && self.basin_stage_k.is_none() && self.basin_stage_pool.is_none() {
            let stage_cap = if self.use_host_mapped {
                (cur_pos + tokens.len())
                    .max(self.chunk_cap)
                    .min(self.max_ctx)
            } else {
                self.max_ctx
            };
            let stage_bytes = stage_cap * MG_KV_DIM * 2;
            let total_stage_bytes = MG_FULL_LAYERS * 2 * stage_bytes;
            // Prefer GPU VRAM for `basin_stage` whenever it fits with >=192 MiB headroom (avoids
            // O(L^2) PCIe zero-copy FA2 reads on 16K prefill -> 6x faster!), and seamlessly spill
            // to Host-Mapped pinned DDR when VRAM is tight so 16 GB GPUs never OOM (#1293).
            let headroom: usize = MG_BASIN_STAGE_HEADROOM_BYTES_SSOT;
            let stage_mapped = self
                .ctx
                .mem_info()
                .map(|(f, _)| f < total_stage_bytes + headroom)
                .unwrap_or(self.use_host_mapped);
            self.last_basin_stage_was_gpu = !stage_mapped;
            let slot_stride = self
                .offload_stager
                .as_ref()
                .map_or(0, |s| s.slot_stride_bytes());
            let unified_swiz = self
                .layers
                .get(self.resident_layers)
                .is_some_and(|l| l.has_qkvg_swiz());
            let want_single_pool = self.basin_stage_reuse
                && self.max_slots == 1
                && !stage_mapped
                && !self.use_graph
                && self.offload_stager.is_some()
                && unified_swiz
                && mg_basin_stage_reuse_k_1298_ir(
                    true,
                    total_stage_bytes as u64,
                    slot_stride as u64,
                    self.resident_layers as u64,
                    MG_LAYERS as u64,
                ) > 0;
            if want_single_pool {
                match MgBasinStagePool::alloc_zeroed(&self.ctx, stage_bytes) {
                    Ok(pool) => {
                        self.basin_stage_pool = Some(pool);
                        self.basin_q_last_buf = Some(DeviceBuf::alloc_zeroed(
                            &self.ctx,
                            MG_FULL_LAYERS * MG_HEADS * MG_HEAD_DIM * 4,
                        )?);
                        eprintln!(
                            "[muse-glimmer-basinkv] allocated single-pool GPU prefill staging ({:.2} GiB for stage_cap={}, reuse_eligible=true)",
                            total_stage_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                            stage_cap,
                        );
                    }
                    Err(_) => {
                        // Fall back cleanly to legacy 26-buffer staging if a contiguous block isn't available.
                        let mut sk = Vec::with_capacity(MG_FULL_LAYERS);
                        let mut sv = Vec::with_capacity(MG_FULL_LAYERS);
                        for _ in 0..MG_FULL_LAYERS {
                            sk.push(GpuOrMappedBuf::alloc_zeroed_auto(
                                &self.ctx,
                                stage_bytes,
                                stage_mapped,
                            )?);
                            sv.push(GpuOrMappedBuf::alloc_zeroed_auto(
                                &self.ctx,
                                stage_bytes,
                                stage_mapped,
                            )?);
                        }
                        self.basin_stage_k = Some(sk);
                        self.basin_stage_v = Some(sv);
                        self.basin_q_last_buf = Some(DeviceBuf::alloc_zeroed(
                            &self.ctx,
                            MG_FULL_LAYERS * MG_HEADS * MG_HEAD_DIM * 4,
                        )?);
                    }
                }
            } else {
                let mut sk = Vec::with_capacity(MG_FULL_LAYERS);
                let mut sv = Vec::with_capacity(MG_FULL_LAYERS);
                for _ in 0..MG_FULL_LAYERS {
                    sk.push(GpuOrMappedBuf::alloc_zeroed_auto(
                        &self.ctx,
                        stage_bytes,
                        stage_mapped,
                    )?);
                    sv.push(GpuOrMappedBuf::alloc_zeroed_auto(
                        &self.ctx,
                        stage_bytes,
                        stage_mapped,
                    )?);
                }
                self.basin_stage_k = Some(sk);
                self.basin_stage_v = Some(sv);
                self.basin_q_last_buf = Some(DeviceBuf::alloc_zeroed(
                    &self.ctx,
                    MG_FULL_LAYERS * MG_HEADS * MG_HEAD_DIM * 4,
                )?);
                eprintln!(
                    "[muse-glimmer-basinkv] allocated shared prefill staging ({:.2} GiB for stage_cap={}, host_mapped={})",
                    total_stage_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                    stage_cap,
                    stage_mapped
                );
            }
        } else if use_basin_stage {
            self.last_basin_stage_was_gpu = self.basin_stage_pool.is_some()
                || self
                    .basin_stage_k
                    .as_ref()
                    .is_some_and(|v| v.first().is_some_and(|b| b.vram_bytes() > 0));
        }
        // Issue #1235 / v3.7.0: skip leading overwritten DFlash-2 tap commits for ANY slot!
        let skip_df2_end = if cur_pos == 0
            && self.df2.as_ref().is_some_and(|d| d.slot_ctx_len(slot) == 0)
            && mg_df2_skip_prefill_taps_enabled()
        {
            MuseGlimmerDflash2Gpu::prefill_skip_end(tokens.len(), self.chunk_cap)
        } else {
            0
        };
        let mut off = 0usize;
        while off < tokens.len() {
            let chunk = (tokens.len() - off).min(self.chunk_cap);
            let is_last = off + chunk == tokens.len();
            let skip_df2_chunk = skip_df2_end > 0 && (off + chunk) <= skip_df2_end;
            let ids_i32: Vec<i32> = tokens[off..off + chunk].iter().map(|&t| t as i32).collect();
            let bytes = unsafe {
                core::slice::from_raw_parts(ids_i32.as_ptr().cast::<u8>(), ids_i32.len() * 4)
            };
            self.tok_ids_buf.copy_from_host_bytes_fenced(bytes)?;
            self.record_forward_on_stream_ex2(
                self.ctx.compute_stream,
                chunk,
                cur_pos as i32,
                self.tok_ids_buf.ptr,
                is_last,
                0,
                slot,
                false,
                !skip_df2_chunk,
                use_basin_stage,
                !is_last && !use_basin_stage,
            )?;
            if let Some(mut df2) = self.df2.take() {
                let res = if skip_df2_chunk {
                    df2.advance_ctx_len_slot(slot, chunk);
                    Ok(())
                } else {
                    df2.commit_context_taps_slot(
                        &self.ctx,
                        self.ctx.compute_stream,
                        slot,
                        0,
                        chunk,
                        |s, w, x, y, m, k, bb| self.launch_nvfp4_gemv(s, w, x, y, m, k, bb),
                    )
                };
                self.df2 = Some(df2);
                res?;
            }
            self.ctx.sync_compute()?;
            cur_pos += chunk;
            if self.basin_cfg.is_some() && !use_basin_stage {
                self.slot_full_pos[slot] += chunk;
                if slot == 0 {
                    self.full_pos = self.slot_full_pos[0];
                }
            }
            off += chunk;
        }
        if use_basin_stage {
            let t_b = Instant::now();
            let cfg = self.basin_cfg.unwrap();
            let n_toks = cur_pos;
            let row_elems = MG_KV_DIM;
            let copy_bytes = n_toks * row_elems * 2;
            let q_bytes = MG_FULL_LAYERS * MG_HEADS * MG_HEAD_DIM * 4;
            let mut q_host = vec![0f32; MG_FULL_LAYERS * MG_HEADS * MG_HEAD_DIM];
            unsafe {
                let qb = core::slice::from_raw_parts_mut(q_host.as_mut_ptr().cast::<u8>(), q_bytes);
                self.basin_q_last_buf
                    .as_ref()
                    .unwrap()
                    .copy_to_host_bytes(qb)?;
            }
            let mut hk_all = vec![vec![0u16; n_toks * row_elems]; MG_FULL_LAYERS];
            let mut hv_all = vec![vec![0u16; n_toks * row_elems]; MG_FULL_LAYERS];
            if let Some(ref pool) = self.basin_stage_pool {
                for fi in 0..MG_FULL_LAYERS {
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuMemcpyDtoH_v2)(
                                hk_all[fi].as_mut_ptr().cast(),
                                pool.k_ptrs[fi],
                                copy_bytes,
                            ),
                            "cuMemcpyDtoH(basin_stage_pool_k)",
                        )?;
                        check_cu(
                            (self.ctx.api.cuMemcpyDtoH_v2)(
                                hv_all[fi].as_mut_ptr().cast(),
                                pool.v_ptrs[fi],
                                copy_bytes,
                            ),
                            "cuMemcpyDtoH(basin_stage_pool_v)",
                        )?;
                    }
                }
            } else {
                let sk = self.basin_stage_k.as_ref().unwrap();
                let sv = self.basin_stage_v.as_ref().unwrap();
                for fi in 0..MG_FULL_LAYERS {
                    let kb = unsafe {
                        core::slice::from_raw_parts_mut(
                            hk_all[fi].as_mut_ptr().cast::<u8>(),
                            copy_bytes,
                        )
                    };
                    let vb = unsafe {
                        core::slice::from_raw_parts_mut(
                            hv_all[fi].as_mut_ptr().cast::<u8>(),
                            copy_bytes,
                        )
                    };
                    sk[fi].copy_to_host_bytes(kb)?;
                    sv[fi].copy_to_host_bytes(vb)?;
                }
            }
            // Issue #1298: all 13 layers of K/V are now on host; invalidate K/V views and transfer
            // the single GPU `DeviceBuf` to `pending_reuse` BEFORE CPU compaction so layer-49 H2D
            // (when `k == 3`) overlaps completely with the ~500 ms CPU compaction!
            let pending_reuse = if let Some(pool) = self.basin_stage_pool.take() {
                if self.basin_stage_reuse && self.max_slots == 1 && !self.use_graph {
                    if let Some(ref stager) = self.offload_stager {
                        stager.prepare_basin_reuse(pool.buf, self.resident_layers, &self.layers)?
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };
            let mut out_k_all = vec![vec![0u16; cfg.working_set * row_elems]; MG_FULL_LAYERS];
            let mut out_v_all = vec![vec![0u16; cfg.working_set * row_elems]; MG_FULL_LAYERS];
            let mut eff_lens = [0usize; MG_FULL_LAYERS];
            let mut host_bytes_arr = [0usize; MG_FULL_LAYERS];
            let slot_stores = &mut self.basin_slots[slot];
            let results: Result<(), String> = std::thread::scope(|sc| {
                let mut handles = Vec::with_capacity(MG_FULL_LAYERS);
                for (fi, ((((store, hk), hv), ok), (ov, (eff_ref, hb_ref)))) in slot_stores
                    .iter_mut()
                    .zip(hk_all.iter())
                    .zip(hv_all.iter())
                    .zip(out_k_all.iter_mut())
                    .zip(
                        out_v_all
                            .iter_mut()
                            .zip(eff_lens.iter_mut().zip(host_bytes_arr.iter_mut())),
                    )
                    .enumerate()
                {
                    let q_slice =
                        &q_host[fi * MG_HEADS * MG_HEAD_DIM..(fi + 1) * MG_HEADS * MG_HEAD_DIM];
                    let h = sc.spawn(move || -> Result<(), String> {
                        store.reset();
                        store.append_bf16_rows(hk, hv, n_toks)?;
                        let mut q_avg = vec![vec![0.0f32; MG_HEAD_DIM]; MG_KV_HEADS];
                        let q_per_kv = MG_HEADS / MG_KV_HEADS;
                        let inv_g = 1.0f32 / (q_per_kv as f32);
                        for (kvh, q_dst) in q_avg.iter_mut().enumerate().take(MG_KV_HEADS) {
                            for j in 0..q_per_kv {
                                let qh = kvh * q_per_kv + j;
                                let off_q = qh * MG_HEAD_DIM;
                                for (dst, &src) in
                                    q_dst.iter_mut().zip(&q_slice[off_q..off_q + MG_HEAD_DIM])
                                {
                                    *dst += src * inv_g;
                                }
                            }
                        }
                        let mut sel = Vec::new();
                        store.select_top_k_blocks(&q_avg, n_toks, &mut sel);
                        let eff = store.materialize_working_set_bf16(&sel, n_toks, ok, ov);
                        *eff_ref = eff;
                        *hb_ref = store.host_bytes_used();
                        Ok(())
                    });
                    handles.push(h);
                }
                for h in handles {
                    h.join()
                        .map_err(|_| "basinkv worker panicked".to_string())??;
                }
                Ok(())
            });
            results?;
            let eff_len = eff_lens[0];
            for &el in &eff_lens[1..] {
                if el != eff_len {
                    return Err(format!("BasinKV layer length mismatch: {el} vs {eff_len}"));
                }
            }
            let slot_byte_off = (slot * self.gpu_full_cap * row_elems * 2) as u64;
            let up_bytes = eff_len * row_elems * 2;
            for fi in 0..MG_FULL_LAYERS {
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemcpyHtoD_v2)(
                            self.full_k[fi].ptr + slot_byte_off,
                            out_k_all[fi].as_ptr().cast(),
                            up_bytes,
                        ),
                        "cuMemcpyHtoD(basin_full_k)",
                    )?;
                    check_cu(
                        (self.ctx.api.cuMemcpyHtoD_v2)(
                            self.full_v[fi].ptr + slot_byte_off,
                            out_v_all[fi].as_ptr().cast(),
                            up_bytes,
                        ),
                        "cuMemcpyHtoD(basin_full_v)",
                    )?;
                }
            }
            self.slot_full_pos[slot] = eff_len;
            if slot == 0 {
                self.full_pos = eff_len;
            }
            let host_mib: f64 = host_bytes_arr.iter().sum::<usize>() as f64 / (1024.0 * 1024.0);
            eprintln!(
                "[muse-glimmer-basinkv] slot={slot} compacted {n_toks} -> {eff_len} toks (W={}, host={host_mib:.1} MiB, gpu_slot={:.1} MiB, {:.1} ms)",
                cfg.working_set,
                (MG_FULL_LAYERS * 2 * eff_len * row_elems * 2) as f64 / (1024.0 * 1024.0),
                t_b.elapsed().as_secs_f64() * 1000.0
            );
            if let Some(reuse) = pending_reuse {
                let pk = reuse.pinned_k;
                if let Some(ref mut stager) = self.offload_stager {
                    stager.publish_basin_reuse(reuse);
                    eprintln!(
                        "[muse-glimmer-basinkv] #1298 reclaimed GPU stage for decode: pinned_k={pk} (streaming {}..{}, pinned {}..52, 0 B extra weight alloc)",
                        self.resident_layers,
                        MG_LAYERS - pk,
                        MG_LAYERS - pk,
                    );
                }
            }
            if self.use_host_mapped {
                self.basin_stage_k = None;
                self.basin_stage_v = None;
            }
        }
        self.slot_pos[slot] = cur_pos;
        if slot == 0 {
            self.pos = cur_pos;
            self.written_high_water = self.written_high_water.max(cur_pos);
        }
        let mut meta = [0i32; 2];
        let meta_bytes =
            unsafe { core::slice::from_raw_parts_mut(meta.as_mut_ptr().cast::<u8>(), 8) };
        self.step_meta.copy_to_host_bytes(meta_bytes)?;
        Ok(meta[0] as u32)
    }

    /// Runs one batched greedy decode step across `slots` (`1..=16`), returning each slot's next token.
    pub fn decode_batch_slots(
        &mut self,
        slots: &[usize],
        tok_ids: &[u32],
    ) -> Result<Vec<u32>, String> {
        let _ = self.ctx.bind_current();
        let b = slots.len();
        if !mg_batch_slots_valid_1236_ir(b as u64, tok_ids.len() as u64, self.max_slots as u64) {
            return Err(format!(
                "decode_batch_slots: invalid batch len {b} (toks={}, max_slots={})",
                tok_ids.len(),
                self.max_slots
            ));
        }
        if self.batch_logits_buf.is_none() {
            return Err("decode_batch_slots: call init_slots(n > 1) first".to_string());
        }
        let mut sids = [0i32; 16];
        let mut spos = [0i32; 16];
        let mut sfpos = [0i32; 16];
        let mut tids = [0i32; 16];
        for i in 0..b {
            let s = slots[i];
            if !mg_slot_in_bounds_1236_ir(s as u64, self.max_slots as u64) {
                return Err(format!(
                    "decode_batch_slots: slot {s} >= {}",
                    self.max_slots
                ));
            }
            if !mg_pos_fits_ctx_1236_ir(self.slot_pos[s] as u64, 1, self.max_ctx as u64) {
                return Err(format!(
                    "decode_batch_slots: slot {s} pos {} exceeds max_ctx {}",
                    self.slot_pos[s], self.max_ctx
                ));
            }
            if self.basin_cfg.is_some()
                && !mg_pos_fits_ctx_1236_ir(
                    self.slot_full_pos[s] as u64,
                    1,
                    self.gpu_full_cap as u64,
                )
            {
                return Err(format!(
                    "decode_batch_slots: BasinKV slot {s} full_pos {} exceeds gpu_full_cap {}",
                    self.slot_full_pos[s], self.gpu_full_cap
                ));
            }
            sids[i] = s as i32;
            spos[i] = self.slot_pos[s] as i32;
            sfpos[i] = self.slot_full_pos[s] as i32;
            tids[i] = tok_ids[i] as i32;
        }
        let b_bytes = b * 4;
        unsafe {
            self.batch_slots_buf
                .copy_from_host_bytes_fenced(core::slice::from_raw_parts(
                    sids.as_ptr().cast::<u8>(),
                    b_bytes,
                ))?;
            self.batch_pos_buf
                .copy_from_host_bytes_fenced(core::slice::from_raw_parts(
                    spos.as_ptr().cast::<u8>(),
                    b_bytes,
                ))?;
            if self.basin_cfg.is_some() {
                self.batch_full_pos_buf.copy_from_host_bytes_fenced(
                    core::slice::from_raw_parts(sfpos.as_ptr().cast::<u8>(), b_bytes),
                )?;
            }
            self.tok_ids_buf
                .copy_from_host_bytes_fenced(core::slice::from_raw_parts(
                    tids.as_ptr().cast::<u8>(),
                    b_bytes,
                ))?;
        }
        if self.use_graph {
            if self.batch_graphs.len() <= b {
                self.batch_graphs.resize_with(b + 1, || None);
            }
            if self.batch_graphs[b].is_none() {
                let graph = CapturedGraphExec::capture(&self.ctx, |stream| {
                    self.record_forward_on_stream_ex(
                        stream,
                        b,
                        0,
                        self.tok_ids_buf.ptr,
                        true,
                        0,
                        0,
                        true,
                    )
                })?;
                self.batch_graphs[b] = Some(graph);
            }
            self.batch_graphs[b].as_ref().unwrap().replay()?;
        } else {
            self.record_forward_on_stream_ex(
                self.ctx.compute_stream,
                b,
                0,
                self.tok_ids_buf.ptr,
                true,
                0,
                0,
                true,
            )?;
        }
        self.ctx.sync_compute()?;
        for &s in slots {
            self.slot_pos[s] += 1;
            self.slot_full_pos[s] += 1;
            if s == 0 {
                self.pos = self.slot_pos[0];
                self.full_pos = self.slot_full_pos[0];
            }
        }
        let mut out_i32 = [0i32; 16];
        unsafe {
            self.batch_out_ids_buf
                .copy_to_host_bytes(core::slice::from_raw_parts_mut(
                    out_i32.as_mut_ptr().cast::<u8>(),
                    b_bytes,
                ))?;
        }
        Ok(out_i32[..b].iter().map(|&x| x as u32).collect())
    }

    /// Issue `#1685`: Reads `self.logits_buf` (`[MG_VOCAB] F32`) to host on demand when a Solo /
    /// prefill `ScriptGuard` disallowed candidate hit requires masked reselection.
    pub fn read_slot0_logits_1685(&self) -> Result<Vec<f32>, String> {
        self.ctx.sync_compute()?;
        let mut out = vec![0.0f32; MG_VOCAB];
        self.logits_buf.copy_to_host_f32(&mut out)?;
        Ok(out)
    }

    /// Issue `#1685`: Reads row `batch_row` of `self.batch_logits_buf` (`[MG_VOCAB] F32`) on demand
    /// after `decode_batch_slots` when a slot's greedy candidate hits `ScriptGuard`.
    pub fn read_batch_slot_logits_1685(&self, batch_row: usize) -> Result<Vec<f32>, String> {
        let buf = self
            .batch_logits_buf
            .as_ref()
            .ok_or_else(|| "batch_logits_buf not initialized".to_string())?;
        let off = batch_row
            .checked_mul(MG_VOCAB * 4)
            .ok_or_else(|| "batch_row offset overflow".to_string())?;
        if off + MG_VOCAB * 4 > buf.byte_len {
            return Err(format!(
                "read_batch_slot_logits_1685 row {batch_row} out of bounds"
            ));
        }
        self.ctx.sync_compute()?;
        let mut out = vec![0.0f32; MG_VOCAB];
        buf.copy_to_host_f32_at(off, &mut out)?;
        Ok(out)
    }

    /// Issue `#1685`: Lazily projects `self.norm_buf[row]` (`BF16 [MG_D]`) through `self.lm_head`
    /// into `self.logits_buf` (`F32 [MG_VOCAB]`) and copies it to host ONLY when speculative
    /// verify row `row` produces a `ScriptGuard`-disallowed candidate (`0 B` D2H on unhit cycles).
    pub fn compute_verify_row_logits_1685(&self, row: usize) -> Result<Vec<f32>, String> {
        let norm_off = row * MG_D * 2;
        if norm_off + MG_D * 2 > self.norm_buf.byte_len {
            return Err(format!(
                "compute_verify_row_logits_1685 row {row} out of bounds"
            ));
        }
        self.launch_nvfp4_gemv(
            self.ctx.compute_stream,
            &self.lm_head,
            self.norm_buf.ptr + norm_off as u64,
            self.logits_buf.ptr,
            MG_VOCAB as i32,
            MG_D as i32,
            1,
        )?;
        self.read_slot0_logits_1685()
    }

    /// Returns `(hits, captures, eager_runs, evictions)` for the DFlash-2 drafter CUDA Graph pool (`#1529`).
    pub fn df2_graph_stats(&self) -> Option<(u64, u64, u64, u64)> {
        self.df2.as_ref().map(|d| d.graph_stats())
    }

    /// Toggles DFlash-2 drafter CUDA Graph execution at runtime (used for zero-overhead ABBA testing).
    pub fn set_df2_graph_enabled(&mut self, enabled: bool) {
        if let Some(ref mut d) = self.df2 {
            d.set_graph_enabled(enabled);
        }
    }

    /// Returns true if batched DFlash-2 speculative verification can run on all `slots`.
    pub fn can_decode_batch_df2(&self, slots: &[usize]) -> bool {
        if self.df2.is_none()
            || self.basin_cfg.is_some()
            || self.batch_logits_buf.is_none()
            || slots.is_empty()
            || slots.len() > self.max_slots
            || slots.len() * DF2_BLOCK > self.chunk_cap
        {
            return false;
        }
        slots.iter().all(|&s| {
            mg_slot_in_bounds_1236_ir(s as u64, self.max_slots as u64)
                && mg_pos_fits_ctx_1236_ir(
                    self.slot_pos[s] as u64,
                    DF2_BLOCK as u64,
                    self.max_ctx as u64,
                )
        })
    }

    /// Remaining context headroom (`max_ctx - slot_pos[slot]`) for multi-slot suffix-skip guards (`#1740`).
    #[inline]
    pub fn slot_rem_ctx_1740(&self, slot: usize) -> usize {
        self.slot_pos
            .get(slot)
            .map_or(0, |&p| self.max_ctx.saturating_sub(p))
    }

    /// Runtime toggle for `C = 2` shared 32-row NVFP4 DFlash-2 tree pass (`#1740`, default enabled).
    #[inline]
    pub fn mg_df2_c2_tree_default_enabled_1740() -> bool {
        std::env::var("LEANSONIC_MG_DF2_C2_TREE")
            .map(|v| v.trim() != "0")
            .unwrap_or(true)
    }

    /// Runs one concurrent batched DFlash-2 draft + adaptive block-K target verify cycle (`C = 1..=16`).
    /// Adaptive `verify_k`: `16` for `C <= 4`, `8` for `C = 5..=8`, `4` for `C = 9..=16`, keeping
    /// target verify `B = C * verify_k <= 64`, reading drafter + `lm_head` + `fc` weights ONCE!
    pub fn decode_batch_slots_df2(
        &mut self,
        slots: &[usize],
        anchors: &[u32],
    ) -> Result<Vec<Vec<u32>>, String> {
        self.decode_batch_slots_df2_with_copy_1740(
            slots,
            anchors,
            None,
            Self::mg_df2_c2_tree_default_enabled_1740(),
        )
    }

    /// Issue `#1740` (`basalt#5771`, `TensorFold#12910`): Multi-slot DFlash-2 decode supporting:
    /// - Per-slot suffix-skip neural drafting (`u_miss == 0` skips 5L drafter + `lm_head` completely;
    ///   `1 <= u_miss < n_slots` drafts ONLY missing slots while keeping all `n_slots` in packed verify!),
    /// - `C = 2` shared 32-row (`2 x 16`) tree verification pass + ascending non-clobber KV/tap compaction.
    pub fn decode_batch_slots_df2_with_copy_1740(
        &mut self,
        slots: &[usize],
        anchors: &[u32],
        pre_copied: Option<&[Option<Vec<u32>>]>,
        allow_c2_tree: bool,
    ) -> Result<Vec<Vec<u32>>, String> {
        let _ = self.ctx.bind_current();
        let n_slots = slots.len();
        if !mg_batch_slots_valid_1236_ir(
            n_slots as u64,
            anchors.len() as u64,
            self.max_slots as u64,
        ) {
            return Err(format!(
                "decode_batch_slots_df2: invalid batch len {n_slots}"
            ));
        }
        let verify_k = mg_df2_adaptive_verify_k_v370_ir(n_slots as u64) as usize;
        let n_draft = verify_k - 1;
        let b = n_slots * verify_k; // ALWAYS <= 64!
        let stream = self.ctx.compute_stream;
        let lg_ptr = self
            .batch_logits_buf
            .as_ref()
            .ok_or("batch_logits_buf not initialized")?
            .ptr;

        let mut miss_logical = [0usize; 16];
        let mut miss_slots = [0usize; 16];
        let mut miss_anchors = [0u32; 16];
        let mut u_miss = 0usize;
        let mut host_tok_ids = [0i32; MG_DF2_BATCH_LOGITS_CAP_SSOT];
        for i in 0..n_slots {
            let base = i * verify_k;
            if let Some(hit) = pre_copied
                .and_then(|arr| arr.get(i))
                .and_then(|opt| opt.as_deref())
                .filter(|v| v.len() >= n_draft)
            {
                host_tok_ids[base] = anchors[i] as i32;
                for k in 0..n_draft {
                    host_tok_ids[base + 1 + k] = hit[k] as i32;
                }
            } else {
                miss_logical[u_miss] = i;
                miss_slots[u_miss] = slots[i];
                miss_anchors[u_miss] = anchors[i];
                u_miss += 1;
            }
        }

        let apply_copy_skip = crate::generated_low_ir::mg_df2_apply_copy_skip_batch_1740_ir(
            u_miss as u64,
            n_slots as u64,
            verify_k as u64,
        );
        let c2_tree_active = crate::generated_low_ir::mg_df2_c2_tree_enabled_1740_ir(
            n_slots as u64,
            verify_k as u64,
            self.basin_cfg.is_some(),
            allow_c2_tree && !apply_copy_skip,
        );
        let mut tree_meta_ptr: CUdeviceptr = 0;

        // 1. Zero-draft (`u_miss == 0`), compact partial-miss (`verify_k < 16`), or full `n_slots` draft!
        if apply_copy_skip && u_miss == 0 {
            unsafe {
                self.tok_ids_buf
                    .copy_from_host_bytes_fenced(core::slice::from_raw_parts(
                        host_tok_ids.as_ptr().cast::<u8>(),
                        b * 4,
                    ))?;
            }
        } else if apply_copy_skip {
            unsafe {
                self.tok_ids_buf
                    .copy_from_host_bytes_fenced(core::slice::from_raw_parts(
                        host_tok_ids.as_ptr().cast::<u8>(),
                        b * 4,
                    ))?;
            }
            let mut df2 = self.df2.take().ok_or("DFlash-2 not loaded")?;
            let res: Result<(), String> = (|| {
                if u_miss == 1 && verify_k == DF2_BLOCK {
                    df2.draft_block_slot(
                        &self.ctx,
                        stream,
                        miss_slots[0],
                        miss_anchors[0],
                        self.use_graph,
                        &self.embed_tokens,
                        &self.lm_head,
                        |s, w, x, y, m, k, bb| self.launch_nvfp4_gemv(s, w, x, y, m, k, bb),
                        |s, wg, wu, x, mp, m, k, bb| {
                            self.launch_nvfp4_swiglu(s, wg, wu, x, mp, m, k, bb)
                        },
                        |s, w, x, y, m, k, bb| {
                            self.launch_nvfp4_gemv_unscaled(s, w, x, y, m, k, bb)
                        },
                    )?;
                } else {
                    df2.draft_block_batch(
                        &self.ctx,
                        stream,
                        &miss_slots[..u_miss],
                        &miss_anchors[..u_miss],
                        verify_k,
                        lg_ptr,
                        df2.draft_ids_buf.ptr,
                        false,
                        &self.embed_tokens,
                        &self.lm_head,
                        |s, w, x, y, m, k, bb| self.launch_nvfp4_gemv(s, w, x, y, m, k, bb),
                        |s, wg, wu, x, mp, m, k, bb| {
                            self.launch_nvfp4_swiglu(s, wg, wu, x, mp, m, k, bb)
                        },
                        |s, w, x, y, m, k, bb| {
                            self.launch_nvfp4_gemv_unscaled(s, w, x, y, m, k, bb)
                        },
                    )?;
                }
                for (m, &logical_idx) in miss_logical[..u_miss].iter().enumerate() {
                    let src_off = (m * verify_k * 4) as u64;
                    let dst_off = (logical_idx * verify_k * 4) as u64;
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                self.tok_ids_buf.ptr + dst_off,
                                df2.draft_ids_buf.ptr + src_off,
                                verify_k * 4,
                                stream,
                            ),
                            "cuMemcpyDtoDAsync(batch_df2_partial_miss_1740)",
                        )?;
                    }
                }
                Ok(())
            })();
            self.df2 = Some(df2);
            res?;
        } else {
            let mut df2 = self.df2.take().ok_or("DFlash-2 not loaded")?;
            let res: Result<(), String> = if mg_is_single_row_1236_ir(n_slots as u64) {
                df2.draft_block_slot(
                    &self.ctx,
                    stream,
                    slots[0],
                    anchors[0],
                    self.use_graph,
                    &self.embed_tokens,
                    &self.lm_head,
                    |s, w, x, y, m, k, bb| self.launch_nvfp4_gemv(s, w, x, y, m, k, bb),
                    |s, wg, wu, x, mp, m, k, bb| {
                        self.launch_nvfp4_swiglu(s, wg, wu, x, mp, m, k, bb)
                    },
                    |s, w, x, y, m, k, bb| self.launch_nvfp4_gemv_unscaled(s, w, x, y, m, k, bb),
                )?;
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                            self.tok_ids_buf.ptr,
                            df2.draft_ids_buf.ptr,
                            DF2_BLOCK * 4,
                            stream,
                        ),
                        "cuMemcpyDtoDAsync(batch_df2_c1_draft_ids)",
                    )
                }
            } else {
                if c2_tree_active {
                    tree_meta_ptr = df2.tree_meta_buf.ptr;
                }
                df2.draft_block_batch(
                    &self.ctx,
                    stream,
                    slots,
                    anchors,
                    verify_k,
                    lg_ptr,
                    self.tok_ids_buf.ptr,
                    c2_tree_active,
                    &self.embed_tokens,
                    &self.lm_head,
                    |s, w, x, y, m, k, bb| self.launch_nvfp4_gemv(s, w, x, y, m, k, bb),
                    |s, wg, wu, x, mp, m, k, bb| {
                        self.launch_nvfp4_swiglu(s, wg, wu, x, mp, m, k, bb)
                    },
                    |s, w, x, y, m, k, bb| self.launch_nvfp4_gemv_unscaled(s, w, x, y, m, k, bb),
                )
            };
            self.df2 = Some(df2);
            res?;
        }

        // 2. Upload active slot IDs & positions
        let mut sids = [0i32; 16];
        let mut spos = [0i32; 16];
        for i in 0..n_slots {
            sids[i] = slots[i] as i32;
            spos[i] = self.slot_pos[slots[i]] as i32;
        }
        let s_bytes = n_slots * 4;
        unsafe {
            self.batch_slots_buf
                .copy_from_host_bytes_fenced(core::slice::from_raw_parts(
                    sids.as_ptr().cast::<u8>(),
                    s_bytes,
                ))?;
            self.batch_pos_buf
                .copy_from_host_bytes_fenced(core::slice::from_raw_parts(
                    spos.as_ptr().cast::<u8>(),
                    s_bytes,
                ))?;
        }

        // 2b. Precompute pruned `(splits_full, splits_swa)` ONCE from host `spos` (`#1272`)
        let planned_splits = plan_batched_df2_splitkv_splits(
            self.sm_count,
            verify_k,
            self.basin_cfg.is_some(),
            &spos[..n_slots],
            self.batched_df2_splitkv_mode,
        );
        self.last_batched_df2_splits = planned_splits;

        // 3. Single target forward pass over all `B = n_slots * verify_k <= 64` rows!
        self.record_forward_on_stream_ex3(
            stream,
            b,
            0,
            self.tok_ids_buf.ptr,
            false,
            0,
            0,
            verify_k,
            Some(planned_splits),
            true,
            false,
            false,
            tree_meta_ptr,
        )?;

        // 4. Final RMSNorm (`centered=0`) + SINGLE LM Head + Argmax across all `B <= 64` rows!
        {
            let mut x_ptr = self.h_buf.ptr;
            let mut w_ptr = self.final_norm.ptr;
            let mut y_ptr = self.norm_buf.ptr;
            let mut eps = MG_EPS_NORM;
            let mut centered: i32 = 0;
            let mut params: [*mut c_void; 5] = [
                (&mut x_ptr as *mut CUdeviceptr).cast(),
                (&mut w_ptr as *mut CUdeviceptr).cast(),
                (&mut y_ptr as *mut CUdeviceptr).cast(),
                (&mut eps as *mut f32).cast(),
                (&mut centered as *mut i32).cast(),
            ];
            unsafe {
                check_cu(
                    (self.ctx.api.cuLaunchKernel)(
                        self.fns.rmsnorm,
                        1,
                        b as u32,
                        1,
                        256,
                        1,
                        1,
                        0,
                        stream,
                        params.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "mg_rmsnorm_f32(final_batch_df2)",
                )?;
            }
        }
        let lm_row_scales = self.launch_nvfp4_gemv_unscaled(
            stream,
            &self.lm_head,
            self.norm_buf.ptr,
            lg_ptr,
            MG_VOCAB as i32,
            MG_D as i32,
            b as u32,
        )?;
        self.launch_fused_scale_argmax(
            stream,
            lg_ptr,
            lm_row_scales,
            self.batch_out_ids_buf.ptr,
            b as u32,
        )?;

        // 5. Sync ONCE, exact greedy-accept per slot, and ONE batched tap commit across all C slots!
        self.ctx.sync_compute()?;
        let mut draft_i32 = vec![0i32; b];
        let mut target_i32 = vec![0i32; b];
        unsafe {
            self.tok_ids_buf
                .copy_to_host_bytes(core::slice::from_raw_parts_mut(
                    draft_i32.as_mut_ptr().cast::<u8>(),
                    b * 4,
                ))?;
            self.batch_out_ids_buf
                .copy_to_host_bytes(core::slice::from_raw_parts_mut(
                    target_i32.as_mut_ptr().cast::<u8>(),
                    b * 4,
                ))?;
        }

        let mut tree_parent_i32 = [0i32; MG_DF2_BATCH_LOGITS_CAP_SSOT];
        if c2_tree_active {
            let df2_ref = self.df2.as_ref().ok_or("DFlash-2 not loaded")?;
            unsafe {
                df2_ref
                    .tree_parent_buf
                    .copy_to_host_bytes(core::slice::from_raw_parts_mut(
                        tree_parent_i32.as_mut_ptr().cast::<u8>(),
                        b * 4,
                    ))?;
            }
        }

        let mut accepted_all: Vec<Vec<u32>> = Vec::with_capacity(n_slots);
        let mut commit_row_vecs: Vec<Vec<usize>> = Vec::with_capacity(n_slots);
        let kv_row_bytes = MG_KV_DIM * 2;
        for (i, &s) in slots.iter().enumerate() {
            let base = i * verify_k;
            let pos_before_s = self.slot_pos[s];
            let mut acc = Vec::with_capacity(verify_k);
            let mut acc_rows = Vec::with_capacity(verify_k);
            if c2_tree_active {
                let mut cur_u = 0usize;
                let mut local_us = Vec::with_capacity(verify_k);
                loop {
                    let t_tok = target_i32[base + cur_u] as u32;
                    acc.push(t_tok);
                    acc_rows.push(base + cur_u);
                    local_us.push(cur_u);
                    let mut next_u: Option<usize> = None;
                    for cand_u in (cur_u + 1)..verify_k {
                        if tree_parent_i32[base + cand_u] == (cur_u as i32)
                            && (draft_i32[base + cand_u] as u32) == t_tok
                        {
                            next_u = Some(cand_u);
                            break;
                        }
                    }
                    match next_u {
                        Some(nu) => cur_u = nu,
                        None => break,
                    }
                }
                // Strictly ascending non-clobber KV compaction (`mg_df2_compaction_src_gt_prev_dst_1740`):
                for (r, &u_r) in local_us.iter().enumerate() {
                    if u_r > r {
                        let full_src_off =
                            ((s * self.gpu_full_cap + pos_before_s + u_r) * kv_row_bytes) as u64;
                        let full_dst_off =
                            ((s * self.gpu_full_cap + pos_before_s + r) * kv_row_bytes) as u64;
                        for fi in 0..MG_FULL_LAYERS {
                            unsafe {
                                check_cu(
                                    (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                        self.full_k[fi].ptr + full_dst_off,
                                        self.full_k[fi].ptr + full_src_off,
                                        kv_row_bytes,
                                        stream,
                                    ),
                                    "cuMemcpyDtoDAsync(tree_compact_full_k_1740)",
                                )?;
                                check_cu(
                                    (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                        self.full_v[fi].ptr + full_dst_off,
                                        self.full_v[fi].ptr + full_src_off,
                                        kv_row_bytes,
                                        stream,
                                    ),
                                    "cuMemcpyDtoDAsync(tree_compact_full_v_1740)",
                                )?;
                            }
                        }
                        let swa_src_slot = (pos_before_s + u_r) % self.swa_ring_cap;
                        let swa_dst_slot = (pos_before_s + r) % self.swa_ring_cap;
                        let swa_src_off =
                            ((s * self.swa_ring_cap + swa_src_slot) * kv_row_bytes) as u64;
                        let swa_dst_off =
                            ((s * self.swa_ring_cap + swa_dst_slot) * kv_row_bytes) as u64;
                        for si in 0..MG_SWA_LAYERS {
                            unsafe {
                                check_cu(
                                    (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                        self.swa_k[si].ptr + swa_dst_off,
                                        self.swa_k[si].ptr + swa_src_off,
                                        kv_row_bytes,
                                        stream,
                                    ),
                                    "cuMemcpyDtoDAsync(tree_compact_swa_k_1740)",
                                )?;
                                check_cu(
                                    (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                        self.swa_v[si].ptr + swa_dst_off,
                                        self.swa_v[si].ptr + swa_src_off,
                                        kv_row_bytes,
                                        stream,
                                    ),
                                    "cuMemcpyDtoDAsync(tree_compact_swa_v_1740)",
                                )?;
                            }
                        }
                    }
                }
            } else {
                let mut all_matched = true;
                for k in 0..(verify_k - 1) {
                    let t_tok = target_i32[base + k] as u32;
                    acc.push(t_tok);
                    acc_rows.push(base + k);
                    if t_tok != (draft_i32[base + k + 1] as u32) {
                        all_matched = false;
                        break;
                    }
                }
                if all_matched {
                    acc.push(target_i32[base + verify_k - 1] as u32);
                    acc_rows.push(base + verify_k - 1);
                }
            }
            let n_acc = acc.len();
            self.slot_pos[s] += n_acc;
            self.slot_full_pos[s] += n_acc;
            if s == 0 {
                self.pos = self.slot_pos[0];
                self.full_pos = self.slot_full_pos[0];
                self.written_high_water = self.written_high_water.max(pos_before_s + verify_k);
            }
            commit_row_vecs.push(acc_rows);
            accepted_all.push(acc);
        }
        let commit_refs: Vec<(usize, &[usize])> = slots
            .iter()
            .copied()
            .zip(commit_row_vecs.iter().map(Vec::as_slice))
            .collect();
        let mut df2 = self.df2.take().ok_or("DFlash-2 not loaded")?;
        let commit_res = df2.commit_context_taps_batch_rows_1740(
            &self.ctx,
            stream,
            &commit_refs,
            |st, w, x, y, m, k, bb| self.launch_nvfp4_gemv(st, w, x, y, m, k, bb),
        );
        self.df2 = Some(df2);
        commit_res?;
        Ok(accepted_all)
    }

    /// Prefills `tokens` in chunks of up to `MG_MAX_CHUNK` and returns the greedy next token.
    pub fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<u32, String> {
        self.prefill_slot(0, tokens)
    }

    /// Runs a single teacher-forced / greedy `M = 1` forward step on `tok` (computing full
    /// `MG_VOCAB = 202,048` logits into `self.logits_buf`) and returns the greedy next token (`#1726` `eval-kld`).
    pub fn forward_greedy_token(&mut self, tok: u32) -> Result<u32, String> {
        let _ = self.ctx.bind_current();
        if !mg_pos_fits_ctx_1236_ir(self.pos as u64, 1, self.max_ctx as u64) {
            return Err(format!(
                "forward_greedy_token: pos {} + 1 exceeds max_ctx {}",
                self.pos, self.max_ctx
            ));
        }
        let seed = [tok as i32, self.pos as i32];
        let seed_bytes = unsafe { core::slice::from_raw_parts(seed.as_ptr().cast::<u8>(), 8) };
        self.step_meta.copy_from_host_bytes_fenced(seed_bytes)?;
        if self.basin_cfg.is_some() {
            let fseed = [tok as i32, self.full_pos as i32];
            let fbytes = unsafe { core::slice::from_raw_parts(fseed.as_ptr().cast::<u8>(), 8) };
            self.full_step_meta.copy_from_host_bytes_fenced(fbytes)?;
        }
        if self.use_graph && self.decode_graph.is_none() {
            let graph = CapturedGraphExec::capture(&self.ctx, |stream| {
                self.record_forward_on_stream(stream, 1, -1, 0, true, 1)
            })?;
            self.decode_graph = Some(graph);
        }
        if let Some(ref graph) = self.decode_graph {
            graph.replay()?;
        } else {
            self.record_forward_on_stream(self.ctx.compute_stream, 1, -1, 0, true, 1)?;
        }
        self.ctx.sync_compute()?;
        self.pos += 1;
        self.full_pos += 1;
        self.written_high_water = self.written_high_water.max(self.pos);
        if let Some(p0) = self.slot_pos.first_mut() {
            *p0 = self.pos;
        }
        if let Some(fp0) = self.slot_full_pos.first_mut() {
            *fp0 = self.full_pos;
        }
        let mut meta = [0i32; 2];
        let meta_bytes =
            unsafe { core::slice::from_raw_parts_mut(meta.as_mut_ptr().cast::<u8>(), 8) };
        self.step_meta.copy_to_host_bytes(meta_bytes)?;
        Ok(meta[0] as u32)
    }

    /// Reads the last computed `[MG_VOCAB = 202,048]` `F32` logits vector to host (`#1726` `eval-kld`).
    pub fn read_last_logits(&self) -> Result<Vec<f32>, String> {
        self.read_slot0_logits_1685()
    }

    #[allow(dead_code)]
    pub(super) fn _prefill_tokens_unused(&mut self, tokens: &[u32]) -> Result<u32, String> {
        if !mg_non_empty_1236_ir(tokens.len() as u64) {
            return Err("prefill_tokens: empty prompt".to_string());
        }
        if !mg_pos_fits_ctx_1236_ir(self.pos as u64, tokens.len() as u64, self.max_ctx as u64) {
            return Err(format!(
                "prefill_tokens: pos {} + {} exceeds max_ctx {}",
                self.pos,
                tokens.len(),
                self.max_ctx
            ));
        }
        let mut off = 0usize;
        while off < tokens.len() {
            let chunk = (tokens.len() - off).min(self.chunk_cap);
            let is_last = off + chunk == tokens.len();
            let ids_i32: Vec<i32> = tokens[off..off + chunk].iter().map(|&t| t as i32).collect();
            let bytes = unsafe {
                core::slice::from_raw_parts(ids_i32.as_ptr().cast::<u8>(), ids_i32.len() * 4)
            };
            self.tok_ids_buf.copy_from_host_bytes_fenced(bytes)?;
            self.record_forward_on_stream(
                self.ctx.compute_stream,
                chunk,
                self.pos as i32,
                self.tok_ids_buf.ptr,
                is_last,
                0,
            )?;
            if let Some(mut df2) = self.df2.take() {
                let res = df2.commit_context_taps(
                    &self.ctx,
                    self.ctx.compute_stream,
                    chunk,
                    |s, w, x, y, m, k, bb| self.launch_nvfp4_gemv(s, w, x, y, m, k, bb),
                );
                self.df2 = Some(df2);
                res?;
            }
            self.ctx.sync_compute()?;
            self.pos += chunk;
            off += chunk;
        }
        self.push_recent_tokens(tokens);
        let mut meta = [0i32; 2];
        let meta_bytes =
            unsafe { core::slice::from_raw_parts_mut(meta.as_mut_ptr().cast::<u8>(), 8) };
        self.step_meta.copy_to_host_bytes(meta_bytes)?;
        Ok(meta[0] as u32)
    }

    /// Runs `n_gen` greedy decode steps starting from `first_tok` (produced by `prefill_tokens`).
    /// Uses CUDA Graph capture + replay when `use_graph` is enabled.
    pub fn decode_greedy_n(&mut self, first_tok: u32, n_gen: usize) -> Result<Vec<u32>, String> {
        if !mg_non_empty_1236_ir(n_gen as u64) {
            return Ok(Vec::new());
        }
        if !mg_pos_fits_ctx_1236_ir(self.pos as u64, n_gen as u64, self.max_ctx as u64) {
            return Err(format!(
                "decode_greedy_n: pos {} + {} exceeds max_ctx {}",
                self.pos, n_gen, self.max_ctx
            ));
        }
        let mut out = Vec::with_capacity(n_gen);
        out.push(first_tok);
        if mg_is_single_row_1236_ir(n_gen as u64) {
            return Ok(out);
        }

        // Seed device step_meta = [first_tok, self.pos] (and full_step_meta for BasinKV)
        let seed = [first_tok as i32, self.pos as i32];
        let seed_bytes = unsafe { core::slice::from_raw_parts(seed.as_ptr().cast::<u8>(), 8) };
        self.step_meta.copy_from_host_bytes_fenced(seed_bytes)?;
        if self.basin_cfg.is_some() {
            if !mg_pos_fits_ctx_1236_ir(
                self.full_pos as u64,
                n_gen as u64,
                self.gpu_full_cap as u64,
            ) {
                return Err(format!(
                    "decode_greedy_n: BasinKV full_pos {} + {} exceeds gpu_full_cap {}",
                    self.full_pos, n_gen, self.gpu_full_cap
                ));
            }
            let fseed = [first_tok as i32, self.full_pos as i32];
            let fbytes = unsafe { core::slice::from_raw_parts(fseed.as_ptr().cast::<u8>(), 8) };
            self.full_step_meta.copy_from_host_bytes_fenced(fbytes)?;
        }

        if self.use_graph && self.decode_graph.is_none() {
            let graph = CapturedGraphExec::capture(&self.ctx, |stream| {
                self.record_forward_on_stream(stream, 1, -1, 0, true, 1)
            })?;
            self.decode_graph = Some(graph);
        }

        for _ in 1..n_gen {
            if let Some(ref graph) = self.decode_graph {
                graph.replay()?;
            } else {
                self.record_forward_on_stream(self.ctx.compute_stream, 1, -1, 0, true, 1)?;
            }
            self.ctx.sync_compute()?;
            self.pos += 1;
            self.full_pos += 1;
            self.written_high_water = self.written_high_water.max(self.pos);
            if self.basin_cfg.is_some() {
                let fseed = [0i32, self.full_pos as i32];
                let fbytes = unsafe { core::slice::from_raw_parts(fseed.as_ptr().cast::<u8>(), 8) };
                self.full_step_meta.copy_from_host_bytes_fenced(fbytes)?;
            }
            let mut meta = [0i32; 2];
            let meta_bytes =
                unsafe { core::slice::from_raw_parts_mut(meta.as_mut_ptr().cast::<u8>(), 8) };
            self.step_meta.copy_to_host_bytes(meta_bytes)?;
            out.push(meta[0] as u32);
        }
        Ok(out)
    }

    /// Runs or lazily captures the position-independent solo verify CUDA Graph for bucket
    /// `bucket_idx ∈ 0..6` (`verify_k ∈ {2, 4, 8, 16, 32, 64}`, `#1260` / `#1311` / `#1328`).
    /// Returns `true` if a new graph was captured on this call (so online timing excludes capture overhead).
    pub(super) fn run_or_capture_solo_verify(
        &mut self,
        stream: CUstream,
        bucket_idx: usize,
    ) -> Result<bool, String> {
        let verify_k = mg_wide_verify_bucket_width_1311_ir(bucket_idx as u64) as usize;
        let (lm_tile_cap, lm_logits_ptr) = self.select_solo_verify_lm_head_tile(verify_k);
        let mut captured = false;
        if self.use_graph
            && (self.verify_graphs[bucket_idx].is_none()
                || self.verify_graph_lm_tiles[bucket_idx] != lm_tile_cap)
        {
            let draft_ids_ptr = self.df2.as_ref().unwrap().draft_ids_buf.ptr;
            let target_ids_ptr = self.df2.as_ref().unwrap().target_ids_buf.ptr;
            let graph = CapturedGraphExec::capture(&self.ctx, |gstream| {
                self.record_forward_on_stream(gstream, verify_k, -1, draft_ids_ptr, false, 0)?;
                {
                    let mut xp = self.h_buf.ptr;
                    let mut wp = self.final_norm.ptr;
                    let mut yp = self.norm_buf.ptr;
                    let mut eps = MG_EPS_NORM;
                    let mut centered: i32 = 0;
                    let mut params: [*mut c_void; 5] = [
                        (&mut xp as *mut CUdeviceptr).cast(),
                        (&mut wp as *mut CUdeviceptr).cast(),
                        (&mut yp as *mut CUdeviceptr).cast(),
                        (&mut eps as *mut f32).cast(),
                        (&mut centered as *mut i32).cast(),
                    ];
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuLaunchKernel)(
                                self.fns.rmsnorm,
                                1,
                                verify_k as u32,
                                1,
                                256,
                                1,
                                1,
                                0,
                                gstream,
                                params.as_mut_ptr(),
                                core::ptr::null_mut(),
                            ),
                            "mg_rmsnorm_f32(verify)",
                        )?;
                    }
                }
                let _ = self.record_solo_verify_lm_head_on_stream(
                    gstream,
                    verify_k,
                    lm_tile_cap,
                    lm_logits_ptr,
                    target_ids_ptr,
                )?;
                Ok(())
            })?;
            self.verify_graphs[bucket_idx] = Some(graph);
            self.verify_graph_lm_tiles[bucket_idx] = lm_tile_cap;
            captured = true;
        }

        if let Some(ref graph) = self.verify_graphs[bucket_idx] {
            graph.replay()?;
            self.last_verify_lm_head_calls += verify_k.div_ceil(lm_tile_cap.max(1));
        } else {
            let draft_ids_ptr = self.df2.as_ref().unwrap().draft_ids_buf.ptr;
            let target_ids_ptr = self.df2.as_ref().unwrap().target_ids_buf.ptr;
            self.record_forward_on_stream(stream, verify_k, -1, draft_ids_ptr, false, 0)?;
            {
                let mut xp = self.h_buf.ptr;
                let mut wp = self.final_norm.ptr;
                let mut yp = self.norm_buf.ptr;
                let mut eps = MG_EPS_NORM;
                let mut centered: i32 = 0;
                let mut params: [*mut c_void; 5] = [
                    (&mut xp as *mut CUdeviceptr).cast(),
                    (&mut wp as *mut CUdeviceptr).cast(),
                    (&mut yp as *mut CUdeviceptr).cast(),
                    (&mut eps as *mut f32).cast(),
                    (&mut centered as *mut i32).cast(),
                ];
                unsafe {
                    check_cu(
                        (self.ctx.api.cuLaunchKernel)(
                            self.fns.rmsnorm,
                            1,
                            verify_k as u32,
                            1,
                            256,
                            1,
                            1,
                            0,
                            stream,
                            params.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "mg_rmsnorm_f32(verify)",
                    )?;
                }
            }
            let calls = self.record_solo_verify_lm_head_on_stream(
                stream,
                verify_k,
                lm_tile_cap,
                lm_logits_ptr,
                target_ids_ptr,
            )?;
            self.last_verify_lm_head_calls += calls;
        }
        Ok(captured)
    }

    /// Runs `n_gen` greedy decode tokens using DFlash-2 (`block_size = 16`, adaptive verify `{2,4,8,16}`)
    /// with exact target verification (100% bit-exact greedy parity with `decode_greedy_n`).
    /// Returns `(generated_tokens, accepted_drafts, verify_cycles)`.
    pub fn decode_dflash2_n(
        &mut self,
        first_tok: u32,
        n_gen: usize,
    ) -> Result<(Vec<u32>, usize, usize), String> {
        if self.df2.is_none() {
            return Err("decode_dflash2_n: DFlash-2 assistant not loaded".to_string());
        }
        if n_gen == 0 {
            return Ok((Vec::new(), 0, 0));
        }
        if self.pos + n_gen + DF2_BLOCK >= self.max_ctx {
            return Err(format!(
                "decode_dflash2_n: pos {} + {} + {} exceeds max_ctx {}",
                self.pos, n_gen, DF2_BLOCK, self.max_ctx
            ));
        }
        let mut out = Vec::with_capacity(n_gen);
        out.push(first_tok);
        self.turn_committed_count_1675 = 0;
        self.push_recent_token(first_tok);
        let mut anchor = first_tok;
        let mut total_accepted = 0usize;
        let mut cycles = 0usize;
        let mut prev_used_pattern = false;
        let mut prev_full_accept = false;
        let mut prev_accepted = 0usize;
        let mut suffix_cooldown = 0usize;
        let mut suffix_backoff = 1usize;
        self.last_pattern_skip_cycles = 0;
        self.last_decimal_series_skip_cycles_1675 = 0;
        self.last_hybrid_ext_cycles = 0;

        while out.len() < n_gen {
            cycles += 1;
            let stream = self.ctx.compute_stream;
            let pos_before = self.pos;
            let rem_new = n_gen.saturating_sub(out.len()) + 1;
            let t_cycle = Instant::now();

            // 1. Issue #1311 / #1662 / #1675: Try zero-weight greedy pattern extrapolation / consensus copy / 4-period decimal series + wide verify (`B=16/32/64`),
            //    skipping 5-layer `DFlash-2` drafting completely when Lean 4 `mg_should_skip_next_df2_draft_1311_ir` approves!
            let mut draft_ids = [0i32; MG_WIDE_VERIFY_MAX_B_1311_SSOT];
            let mut draft_probs = [0.0f32; DF2_BLOCK - 1];
            let (
                bucket_idx,
                verify_k,
                used_pattern,
                hybrid_extended,
                have_host_draft_ids,
                read_probs,
            ) = if let Some((b_idx, vk, pat_ids, used_dec)) = self.try_propose_pattern_wide(
                anchor,
                rem_new,
                prev_used_pattern,
                prev_full_accept,
                suffix_cooldown,
                false,
            ) {
                draft_ids = pat_ids;
                let copy_bytes = vk * 4;
                let db = unsafe {
                    core::slice::from_raw_parts(draft_ids.as_ptr().cast::<u8>(), copy_bytes)
                };
                self.df2
                    .as_ref()
                    .unwrap()
                    .draft_ids_buf
                    .copy_from_host_bytes_fenced(db)?;
                self.last_pattern_skip_cycles += 1;
                if used_dec {
                    self.last_decimal_series_skip_cycles_1675 += 1;
                }
                (b_idx, vk, true, false, true, false)
            } else {
                let rp = self.solo_adaptive.should_read_probs(pos_before);
                {
                    let mut df2 = self.df2.take().unwrap();
                    let res = df2.draft_block_fused(
                        &self.ctx,
                        stream,
                        anchor,
                        self.use_graph,
                        &self.embed_tokens,
                        &self.lm_head,
                        |s, w, x, y, m, k, bb| self.launch_nvfp4_gemv(s, w, x, y, m, k, bb),
                        |s, wg, wu, x, mid, m, k, bb| {
                            self.launch_nvfp4_swiglu(s, wg, wu, x, mid, m, k, bb)
                        },
                        |s, wq, wk, wv, x, q, k, v, bb| {
                            self.launch_df2_qkv_b16(s, wq, wk, wv, x, q, k, v, bb)
                        },
                        |s, w, x, y, m, k, bb| {
                            self.launch_nvfp4_gemv_unscaled(s, w, x, y, m, k, bb)
                        },
                    );
                    self.df2 = Some(df2);
                    res?;
                }
                if rp {
                    let pb = unsafe {
                        core::slice::from_raw_parts_mut(
                            draft_probs.as_mut_ptr().cast::<u8>(),
                            (DF2_BLOCK - 1) * 4,
                        )
                    };
                    self.df2
                        .as_ref()
                        .unwrap()
                        .draft_probs_buf
                        .copy_to_host_bytes(pb)?;
                }
                let base_b_idx = self.solo_adaptive.select_bucket(pos_before, &draft_probs);
                let (b_idx, vk, hyb_ext, have_ids) = self.try_extend_df2_hybrid_suffix_1662(
                    base_b_idx,
                    prev_accepted,
                    suffix_cooldown,
                    rem_new,
                    &mut draft_ids,
                )?;
                (b_idx, vk, false, hyb_ext, have_ids, rp)
            };

            // 2-5. Target B = verify_k ∈ {2,4,8,16,32,64} parallel verify + tap capture + final norm + LM Head + argmax
            let pos_meta = [anchor as i32, self.pos as i32];
            let pos_bytes =
                unsafe { core::slice::from_raw_parts(pos_meta.as_ptr().cast::<u8>(), 8) };
            self.step_meta.copy_from_host_bytes_fenced(pos_bytes)?;
            if self.basin_cfg.is_some() {
                if !mg_pos_fits_ctx_1236_ir(
                    self.full_pos as u64,
                    verify_k as u64,
                    self.gpu_full_cap as u64,
                ) {
                    return Err(format!(
                        "decode_dflash2_n: BasinKV full_pos {} + {} exceeds gpu_full_cap {}",
                        self.full_pos, verify_k, self.gpu_full_cap
                    ));
                }
                let fpos_meta = [anchor as i32, self.full_pos as i32];
                let fpos_bytes =
                    unsafe { core::slice::from_raw_parts(fpos_meta.as_ptr().cast::<u8>(), 8) };
                self.full_step_meta
                    .copy_from_host_bytes_fenced(fpos_bytes)?;
            }

            let captured_graph = self.run_or_capture_solo_verify(stream, bucket_idx)?;
            self.ctx.sync_compute()?;
            self.written_high_water = self.written_high_water.max(pos_before + verify_k);
            let cycle_ms = t_cycle.elapsed().as_secs_f64() * 1000.0;

            // 6. Exact greedy acceptance check on host (`verify_k` rows)
            let mut target_ids = [0i32; MG_WIDE_VERIFY_MAX_B_1311_SSOT];
            {
                let df2 = self.df2.as_ref().unwrap();
                let copy_bytes = verify_k * 4;
                if !have_host_draft_ids {
                    let db = unsafe {
                        core::slice::from_raw_parts_mut(
                            draft_ids.as_mut_ptr().cast::<u8>(),
                            copy_bytes,
                        )
                    };
                    df2.draft_ids_buf.copy_to_host_bytes(db)?;
                }
                let tb = unsafe {
                    core::slice::from_raw_parts_mut(
                        target_ids.as_mut_ptr().cast::<u8>(),
                        copy_bytes,
                    )
                };
                df2.target_ids_buf.copy_to_host_bytes(tb)?;
            }

            let mut accepted = 0usize;
            while accepted < verify_k - 1 && target_ids[accepted] == draft_ids[accepted + 1] {
                accepted += 1;
            }
            if read_probs && !hybrid_extended {
                self.solo_adaptive.observe(
                    bucket_idx,
                    pos_before,
                    &draft_probs,
                    accepted,
                    cycle_ms,
                    captured_graph,
                );
            }
            let did_suffix_probe = hybrid_extended || (used_pattern && verify_k >= 32);
            suffix_cooldown = mg_hybrid_next_cooldown_1662_ir(
                did_suffix_probe,
                accepted as u64,
                suffix_cooldown as u64,
                suffix_backoff as u64,
            ) as usize;
            suffix_backoff = mg_hybrid_next_backoff_1662_ir(
                did_suffix_probe,
                accepted as u64,
                suffix_backoff as u64,
            ) as usize;
            prev_accepted = accepted;
            prev_used_pattern = used_pattern;
            prev_full_accept = used_pattern && (accepted == verify_k - 1);
            let committed = accepted + 1; // draft_ids[0..=accepted] are now committed in target KV
            total_accepted += accepted;

            // Append accepted drafts + bonus/correction token
            for i in 0..accepted {
                let tok = draft_ids[i + 1] as u32;
                self.push_recent_token(tok);
                if out.len() < n_gen {
                    out.push(tok);
                }
            }
            let next_anchor = target_ids[accepted] as u32;
            self.push_recent_token(next_anchor);
            if out.len() < n_gen {
                out.push(next_anchor);
            }
            self.pos += committed;
            self.full_pos += committed;
            anchor = next_anchor;

            // 7. Commit the `committed` accepted target tap vectors into assistant KV cache
            if out.len() < n_gen {
                let mut df2 = self.df2.take().unwrap();
                let res = df2.commit_context_taps_fused(
                    &self.ctx,
                    stream,
                    committed,
                    |s, w, x, y, m, k, bb| self.launch_nvfp4_gemv(s, w, x, y, m, k, bb),
                    |s, wu, ws, ws2, x, y, bb| self.launch_df2_kv5l(s, wu, ws, ws2, x, y, bb),
                );
                self.df2 = Some(df2);
                res?;
                self.ctx.sync_compute()?;
            }
        }
        Ok((out, total_accepted, cycles))
    }

    /// Streaming, cancellable, EOS-aware greedy decode for `leansonic -p` and `leansonic serve`.
    /// Calls `on_tok(tok)` for each non-stop generated token in order; returns `(emitted, hit_stop, accepted_drafts, cycles)`.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_streaming<F>(
        &mut self,
        first_tok: u32,
        max_tokens: usize,
        use_dflash2: bool,
        stop_tokens: &[u32],
        cancel: &AtomicBool,
        mut on_tok: F,
    ) -> Result<(usize, bool, usize, usize), String>
    where
        F: FnMut(u32),
    {
        self.decode_streaming_until(
            first_tok,
            max_tokens,
            use_dflash2,
            stop_tokens,
            cancel,
            |tok| {
                on_tok(tok);
                true
            },
        )
    }

    /// Streaming greedy decode whose callback returns `false` to halt cleanly mid-block
    /// (rewinding unconsumed speculative positions so a forced transition sequence like
    /// `<|eom|><|start|>assistant to=user<|message|>` can be injected via `prefill_slot`, `#1275`).
    #[allow(clippy::too_many_arguments)]
    pub fn decode_streaming_until<F>(
        &mut self,
        first_tok: u32,
        max_tokens: usize,
        use_dflash2: bool,
        stop_tokens: &[u32],
        cancel: &AtomicBool,
        on_tok: F,
    ) -> Result<(usize, bool, usize, usize), String>
    where
        F: FnMut(u32) -> bool,
    {
        self.decode_streaming_with_filter_1685(
            first_tok,
            max_tokens,
            use_dflash2,
            stop_tokens,
            cancel,
            None,
            on_tok,
        )
    }

    /// Issue `#1685`: Streaming greedy decode (both Solo CUDA Graph and `DFlash-2` wide speculative
    /// CUDA Graph) with optional lazy single-row `ScriptGuard` validator (`0 B` D2H on unhit tokens).
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn decode_streaming_with_filter_1685<F>(
        &mut self,
        first_tok: u32,
        max_tokens: usize,
        use_dflash2: bool,
        stop_tokens: &[u32],
        cancel: &AtomicBool,
        mut row_filter: Option<&mut dyn FnMut(&Self, Option<usize>, u32) -> Result<u32, String>>,
        mut on_tok: F,
    ) -> Result<(usize, bool, usize, usize), String>
    where
        F: FnMut(u32) -> bool,
    {
        if max_tokens == 0 {
            return Ok((0, false, 0, 0));
        }
        let first_tok = if let Some(rf) = row_filter.as_deref_mut() {
            rf(self, None, first_tok)?
        } else {
            first_tok
        };
        if stop_tokens.contains(&first_tok) {
            return Ok((0, true, 0, 0));
        }
        let keep_going = on_tok(first_tok);
        let mut emitted = 1usize;
        if !keep_going || emitted >= max_tokens || cancel.load(Ordering::Relaxed) {
            return Ok((emitted, false, 0, 0));
        }

        let df2_ready = use_dflash2 && self.df2.is_some();
        if !df2_ready {
            // Solo B=1 CUDA Graph streaming decode
            let seed = [first_tok as i32, self.pos as i32];
            let seed_bytes = unsafe { core::slice::from_raw_parts(seed.as_ptr().cast::<u8>(), 8) };
            self.step_meta.copy_from_host_bytes_fenced(seed_bytes)?;
            if self.basin_cfg.is_some() {
                let fseed = [first_tok as i32, self.full_pos as i32];
                let fbytes = unsafe { core::slice::from_raw_parts(fseed.as_ptr().cast::<u8>(), 8) };
                self.full_step_meta.copy_from_host_bytes_fenced(fbytes)?;
            }
            if self.use_graph && self.decode_graph.is_none() {
                let graph = CapturedGraphExec::capture(&self.ctx, |stream| {
                    self.record_forward_on_stream(stream, 1, -1, 0, true, 1)
                })?;
                self.decode_graph = Some(graph);
            }
            let mut cycles = 0usize;
            while emitted < max_tokens && !cancel.load(Ordering::Relaxed) {
                if !mg_pos_fits_ctx_1236_ir(self.pos as u64, 1, self.max_ctx as u64)
                    || (self.basin_cfg.is_some()
                        && !mg_pos_fits_ctx_1236_ir(
                            self.full_pos as u64,
                            1,
                            self.gpu_full_cap as u64,
                        ))
                {
                    break;
                }
                if let Some(ref graph) = self.decode_graph {
                    graph.replay()?;
                } else {
                    self.record_forward_on_stream(self.ctx.compute_stream, 1, -1, 0, true, 1)?;
                }
                self.ctx.sync_compute()?;
                self.pos += 1;
                self.full_pos += 1;
                self.written_high_water = self.written_high_water.max(self.pos);
                if let Some(p0) = self.slot_pos.first_mut() {
                    *p0 = self.pos;
                }
                if let Some(fp0) = self.slot_full_pos.first_mut() {
                    *fp0 = self.full_pos;
                }
                if self.basin_cfg.is_some() {
                    let fseed = [0i32, self.full_pos as i32];
                    let fbytes =
                        unsafe { core::slice::from_raw_parts(fseed.as_ptr().cast::<u8>(), 8) };
                    self.full_step_meta.copy_from_host_bytes_fenced(fbytes)?;
                }
                cycles += 1;
                let mut meta = [0i32; 2];
                let meta_bytes =
                    unsafe { core::slice::from_raw_parts_mut(meta.as_mut_ptr().cast::<u8>(), 8) };
                self.step_meta.copy_to_host_bytes(meta_bytes)?;
                let raw_tok = meta[0] as u32;
                let tok = if let Some(rf) = row_filter.as_deref_mut() {
                    let chosen = rf(self, None, raw_tok)?;
                    if chosen != raw_tok {
                        let seed = [chosen as i32, self.pos as i32];
                        let sbytes =
                            unsafe { core::slice::from_raw_parts(seed.as_ptr().cast::<u8>(), 8) };
                        self.step_meta.copy_from_host_bytes_fenced(sbytes)?;
                        if self.basin_cfg.is_some() {
                            let fseed = [chosen as i32, self.full_pos as i32];
                            let fbytes = unsafe {
                                core::slice::from_raw_parts(fseed.as_ptr().cast::<u8>(), 8)
                            };
                            self.full_step_meta.copy_from_host_bytes_fenced(fbytes)?;
                        }
                    }
                    chosen
                } else {
                    raw_tok
                };
                if stop_tokens.contains(&tok) {
                    return Ok((emitted, true, 0, cycles));
                }
                let cont = on_tok(tok);
                emitted += 1;
                if !cont {
                    return Ok((emitted, false, 0, cycles));
                }
            }
            return Ok((emitted, false, 0, cycles));
        }

        // DFlash-2 adaptive + greedy pattern wide verify CUDA Graph streaming decode (`{2, 4, 8, 16, 32, 64}`, `#1260` / `#1311`)
        self.turn_committed_count_1675 = 0;
        self.push_recent_token(first_tok);
        let mut anchor = first_tok;
        let mut total_accepted = 0usize;
        let mut cycles = 0usize;
        let mut prev_used_pattern = false;
        let mut prev_full_accept = false;
        let mut prev_accepted = 0usize;
        let mut suffix_cooldown = 0usize;
        let mut suffix_backoff = 1usize;
        self.last_pattern_skip_cycles = 0;
        self.last_decimal_series_skip_cycles_1675 = 0;
        self.last_hybrid_ext_cycles = 0;
        let has_row_filter = row_filter.is_some();
        while emitted < max_tokens && !cancel.load(Ordering::Relaxed) {
            if !mg_pos_fits_ctx_1236_ir(self.pos as u64, DF2_BLOCK as u64, self.max_ctx as u64)
                || (self.basin_cfg.is_some()
                    && !mg_pos_fits_ctx_1236_ir(
                        self.full_pos as u64,
                        DF2_BLOCK as u64,
                        self.gpu_full_cap as u64,
                    ))
            {
                break;
            }
            cycles += 1;
            let stream = self.ctx.compute_stream;
            let pos_before = self.pos;
            let rem_new = max_tokens.saturating_sub(emitted) + 1;
            let t_cycle = Instant::now();

            let mut draft_ids = [0i32; MG_WIDE_VERIFY_MAX_B_1311_SSOT];
            let mut draft_probs = [0.0f32; DF2_BLOCK - 1];
            let (
                bucket_idx,
                verify_k,
                used_pattern,
                hybrid_extended,
                have_host_draft_ids,
                read_probs,
            ) = if let Some((b_idx, vk, pat_ids, used_dec)) = self.try_propose_pattern_wide(
                anchor,
                rem_new,
                prev_used_pattern,
                prev_full_accept,
                suffix_cooldown,
                has_row_filter,
            ) {
                draft_ids = pat_ids;
                let copy_bytes = vk * 4;
                let db = unsafe {
                    core::slice::from_raw_parts(draft_ids.as_ptr().cast::<u8>(), copy_bytes)
                };
                self.df2
                    .as_ref()
                    .unwrap()
                    .draft_ids_buf
                    .copy_from_host_bytes_fenced(db)?;
                self.last_pattern_skip_cycles += 1;
                if used_dec {
                    self.last_decimal_series_skip_cycles_1675 += 1;
                }
                (b_idx, vk, true, false, true, false)
            } else {
                let rp = self.solo_adaptive.should_read_probs(pos_before);
                {
                    let mut df2 = self.df2.take().unwrap();
                    let res = df2.draft_block_fused(
                        &self.ctx,
                        stream,
                        anchor,
                        self.use_graph,
                        &self.embed_tokens,
                        &self.lm_head,
                        |s, w, x, y, m, k, bb| self.launch_nvfp4_gemv(s, w, x, y, m, k, bb),
                        |s, wg, wu, x, mid, m, k, bb| {
                            self.launch_nvfp4_swiglu(s, wg, wu, x, mid, m, k, bb)
                        },
                        |s, wq, wk, wv, x, q, k, v, bb| {
                            self.launch_df2_qkv_b16(s, wq, wk, wv, x, q, k, v, bb)
                        },
                        |s, w, x, y, m, k, bb| {
                            self.launch_nvfp4_gemv_unscaled(s, w, x, y, m, k, bb)
                        },
                    );
                    self.df2 = Some(df2);
                    res?;
                }
                if rp {
                    let pb = unsafe {
                        core::slice::from_raw_parts_mut(
                            draft_probs.as_mut_ptr().cast::<u8>(),
                            (DF2_BLOCK - 1) * 4,
                        )
                    };
                    self.df2
                        .as_ref()
                        .unwrap()
                        .draft_probs_buf
                        .copy_to_host_bytes(pb)?;
                }
                let base_b_idx = self.solo_adaptive.select_bucket(pos_before, &draft_probs);
                let (b_idx, vk, hyb_ext, have_ids) = self.try_extend_df2_hybrid_suffix_1662(
                    base_b_idx,
                    prev_accepted,
                    suffix_cooldown,
                    rem_new,
                    &mut draft_ids,
                )?;
                (b_idx, vk, false, hyb_ext, have_ids, rp)
            };

            let pos_meta = [anchor as i32, self.pos as i32];
            let pos_bytes =
                unsafe { core::slice::from_raw_parts(pos_meta.as_ptr().cast::<u8>(), 8) };
            self.step_meta.copy_from_host_bytes_fenced(pos_bytes)?;
            if self.basin_cfg.is_some() {
                if !mg_pos_fits_ctx_1236_ir(
                    self.full_pos as u64,
                    verify_k as u64,
                    self.gpu_full_cap as u64,
                ) {
                    return Err(format!(
                        "decode_dflash2_n: BasinKV full_pos {} + {} exceeds gpu_full_cap {}",
                        self.full_pos, verify_k, self.gpu_full_cap
                    ));
                }
                let fpos_meta = [anchor as i32, self.full_pos as i32];
                let fpos_bytes =
                    unsafe { core::slice::from_raw_parts(fpos_meta.as_ptr().cast::<u8>(), 8) };
                self.full_step_meta
                    .copy_from_host_bytes_fenced(fpos_bytes)?;
            }

            let captured_graph = self.run_or_capture_solo_verify(stream, bucket_idx)?;
            self.ctx.sync_compute()?;
            self.written_high_water = self.written_high_water.max(pos_before + verify_k);
            let cycle_ms = t_cycle.elapsed().as_secs_f64() * 1000.0;

            let mut target_ids = [0i32; MG_WIDE_VERIFY_MAX_B_1311_SSOT];
            {
                let df2 = self.df2.as_ref().unwrap();
                let copy_bytes = verify_k * 4;
                if !have_host_draft_ids {
                    let db = unsafe {
                        core::slice::from_raw_parts_mut(
                            draft_ids.as_mut_ptr().cast::<u8>(),
                            copy_bytes,
                        )
                    };
                    df2.draft_ids_buf.copy_to_host_bytes(db)?;
                }
                let tb = unsafe {
                    core::slice::from_raw_parts_mut(
                        target_ids.as_mut_ptr().cast::<u8>(),
                        copy_bytes,
                    )
                };
                df2.target_ids_buf.copy_to_host_bytes(tb)?;
            }

            let mut accepted = 0usize;
            loop {
                if let Some(rf) = row_filter.as_deref_mut() {
                    target_ids[accepted] =
                        rf(self, Some(accepted), target_ids[accepted] as u32)? as i32;
                }
                if accepted < verify_k - 1 && target_ids[accepted] == draft_ids[accepted + 1] {
                    accepted += 1;
                } else {
                    break;
                }
            }
            if read_probs && !hybrid_extended {
                self.solo_adaptive.observe(
                    bucket_idx,
                    pos_before,
                    &draft_probs,
                    accepted,
                    cycle_ms,
                    captured_graph,
                );
            }
            let did_suffix_probe = hybrid_extended || (used_pattern && verify_k >= 32);
            suffix_cooldown = mg_hybrid_next_cooldown_1662_ir(
                did_suffix_probe,
                accepted as u64,
                suffix_cooldown as u64,
                suffix_backoff as u64,
            ) as usize;
            suffix_backoff = mg_hybrid_next_backoff_1662_ir(
                did_suffix_probe,
                accepted as u64,
                suffix_backoff as u64,
            ) as usize;
            prev_accepted = accepted;
            prev_used_pattern = used_pattern;
            prev_full_accept = used_pattern && (accepted == verify_k - 1);
            let committed = accepted + 1;
            total_accepted += accepted;

            let mut halted_by_cb = false;
            let mut committed_actual = committed;
            for i in 0..accepted {
                let tok = draft_ids[i + 1] as u32;
                self.push_recent_token(tok);
                if stop_tokens.contains(&tok) {
                    self.pos += i + 1;
                    self.full_pos += i + 1;
                    if let Some(p0) = self.slot_pos.first_mut() {
                        *p0 = self.pos;
                    }
                    if let Some(fp0) = self.slot_full_pos.first_mut() {
                        *fp0 = self.full_pos;
                    }
                    return Ok((emitted, true, total_accepted, cycles));
                }
                if emitted < max_tokens {
                    let cont = on_tok(tok);
                    emitted += 1;
                    if !cont {
                        halted_by_cb = true;
                        committed_actual = i + 1;
                        break;
                    }
                }
            }
            if halted_by_cb {
                // Commit only the `committed_actual` accepted rows so the caller can immediately
                // inject a forced transition sequence at exact `self.pos` (`#1275`).
                self.pos += committed_actual;
                self.full_pos += committed_actual;
                if let Some(p0) = self.slot_pos.first_mut() {
                    *p0 = self.pos;
                }
                if let Some(fp0) = self.slot_full_pos.first_mut() {
                    *fp0 = self.full_pos;
                }
                let mut df2 = self.df2.take().unwrap();
                let res = df2.commit_context_taps_fused(
                    &self.ctx,
                    stream,
                    committed_actual,
                    |s, w, x, y, m, k, bb| self.launch_nvfp4_gemv(s, w, x, y, m, k, bb),
                    |s, wu, ws, ws2, x, y, bb| self.launch_df2_kv5l(s, wu, ws, ws2, x, y, bb),
                );
                self.df2 = Some(df2);
                res?;
                self.ctx.sync_compute()?;
                return Ok((emitted, false, total_accepted, cycles));
            }
            let next_anchor = target_ids[accepted] as u32;
            self.push_recent_token(next_anchor);
            self.pos += committed;
            self.full_pos += committed;
            if let Some(p0) = self.slot_pos.first_mut() {
                *p0 = self.pos;
            }
            if let Some(fp0) = self.slot_full_pos.first_mut() {
                *fp0 = self.full_pos;
            }
            if stop_tokens.contains(&next_anchor) {
                return Ok((emitted, true, total_accepted, cycles));
            }
            if emitted < max_tokens {
                let cont = on_tok(next_anchor);
                emitted += 1;
                if !cont {
                    let mut df2 = self.df2.take().unwrap();
                    let res = df2.commit_context_taps_fused(
                        &self.ctx,
                        stream,
                        committed,
                        |s, w, x, y, m, k, bb| self.launch_nvfp4_gemv(s, w, x, y, m, k, bb),
                        |s, wu, ws, ws2, x, y, bb| self.launch_df2_kv5l(s, wu, ws, ws2, x, y, bb),
                    );
                    self.df2 = Some(df2);
                    res?;
                    self.ctx.sync_compute()?;
                    return Ok((emitted, false, total_accepted, cycles));
                }
            }
            anchor = next_anchor;

            if emitted < max_tokens && !cancel.load(Ordering::Relaxed) {
                let mut df2 = self.df2.take().unwrap();
                let res = df2.commit_context_taps_fused(
                    &self.ctx,
                    stream,
                    committed,
                    |s, w, x, y, m, k, bb| self.launch_nvfp4_gemv(s, w, x, y, m, k, bb),
                    |s, wu, ws, ws2, x, y, bb| self.launch_df2_kv5l(s, wu, ws, ws2, x, y, bb),
                );
                self.df2 = Some(df2);
                res?;
                self.ctx.sync_compute()?;
            }
        }
        Ok((emitted, false, total_accepted, cycles))
    }
}
