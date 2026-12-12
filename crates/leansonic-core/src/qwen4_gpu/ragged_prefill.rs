//! Ragged Multi-Slot Batched Prefill (`C = 2..32`, Issue `#755`):
//! Packs `C` variable-length slot slices into a single zero-padding ragged wave so all 40 layers
//! of Hyper-Connections, QKV/Z/A/B, O-proj, Shared Expert, Grouped MoE, and `lm_head` read weights
//! `1x` instead of `Cx`, while GDN executes in 1 ragged launch per stage with `0` cross-slot
//! contamination.

use super::*;

pub(crate) const RAGGED_META_MAX_SLOTS: usize = 32;
pub(crate) const RAGGED_META_MAX_CHUNKS: usize = 256;
pub(crate) const RAGGED_META_MAX_TILES16: usize = 1024;
pub(crate) const RAGGED_META_OFF_SLOT: usize = 0;
pub(crate) const RAGGED_META_OFF_SLOT_CHUNKS: usize = 512;
pub(crate) const RAGGED_META_OFF_HC_PTRS: usize = 768;
pub(crate) const RAGGED_META_OFF_CHUNK: usize = 1024;
pub(crate) const RAGGED_META_OFF_TILE16: usize = 5120;
pub(crate) const RAGGED_META_TOTAL_BYTES: usize = 32 * 1024;

/// Per-slot descriptor in a ragged multi-slot prefill wave (`Issue #755`), matching CUDA `int4`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub(crate) struct RaggedSlotMeta {
    pub batch_idx: i32,
    pub row0: i32,
    pub len: i32,
    pub pos0: i32,
}

/// Per-slot Chunk-64 range (`chunk0`, `n_chunks`), matching CUDA `int2`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub(crate) struct RaggedSlotChunks {
    pub chunk0: i32,
    pub n_chunks: i32,
}

/// Per-64-token WY chunk or per-16-token conv tile descriptor, matching CUDA `int4`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub(crate) struct RaggedTileMeta {
    pub batch_idx: i32,
    pub global_row0: i32,
    pub tile_len: i32,
    pub local_t0: i32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RaggedPrefillPlan {
    pub slot_ids: Vec<usize>,
    pub slot_meta: Vec<RaggedSlotMeta>,
    pub slot_chunks: Vec<RaggedSlotChunks>,
    pub chunk_meta: Vec<RaggedTileMeta>,
    pub tile16_meta: Vec<RaggedTileMeta>,
    pub total_tokens: usize,
}

/// Build a zero-padding ragged multi-slot prefill plan where every 64-token WY chunk and every
/// 16-token causal-conv tile belongs strictly to one slot (never crossing slot boundaries).
pub(crate) fn build_ragged_prefill_plan(
    segs: &[(usize, usize, usize)],
) -> Result<RaggedPrefillPlan, String> {
    if segs.is_empty() || segs.len() > RAGGED_META_MAX_SLOTS {
        return Err(format!(
            "build_ragged_prefill_plan: invalid slot count {} (expected 1..={})",
            segs.len(),
            RAGGED_META_MAX_SLOTS
        ));
    }
    let mut slot_ids = Vec::with_capacity(segs.len());
    let mut slot_meta = Vec::with_capacity(segs.len());
    let mut slot_chunks = Vec::with_capacity(segs.len());
    let mut chunk_meta = Vec::new();
    let mut tile16_meta = Vec::new();
    let mut row_cursor = 0usize;
    for (batch_idx, &(slot_id, len, pos0)) in segs.iter().enumerate() {
        if len == 0 {
            return Err(format!(
                "build_ragged_prefill_plan: empty slice for slot {slot_id}"
            ));
        }
        if slot_ids.contains(&slot_id) {
            return Err(format!(
                "build_ragged_prefill_plan: duplicate slot {slot_id} in ragged wave"
            ));
        }
        slot_ids.push(slot_id);
        slot_meta.push(RaggedSlotMeta {
            batch_idx: batch_idx as i32,
            row0: row_cursor as i32,
            len: len as i32,
            pos0: pos0 as i32,
        });
        let chunk0 = chunk_meta.len();
        let mut local_t0 = 0usize;
        while local_t0 < len {
            let c_len = (len - local_t0).min(64);
            chunk_meta.push(RaggedTileMeta {
                batch_idx: batch_idx as i32,
                global_row0: (row_cursor + local_t0) as i32,
                tile_len: c_len as i32,
                local_t0: local_t0 as i32,
            });
            local_t0 += c_len;
        }
        slot_chunks.push(RaggedSlotChunks {
            chunk0: chunk0 as i32,
            n_chunks: (chunk_meta.len() - chunk0) as i32,
        });
        let mut t16 = 0usize;
        while t16 < len {
            let t_len = (len - t16).min(16);
            tile16_meta.push(RaggedTileMeta {
                batch_idx: batch_idx as i32,
                global_row0: (row_cursor + t16) as i32,
                tile_len: t_len as i32,
                local_t0: t16 as i32,
            });
            t16 += t_len;
        }
        row_cursor += len;
    }
    if chunk_meta.len() > RAGGED_META_MAX_CHUNKS {
        return Err(format!(
            "build_ragged_prefill_plan: total chunks {} exceeds {}",
            chunk_meta.len(),
            RAGGED_META_MAX_CHUNKS
        ));
    }
    if tile16_meta.len() > RAGGED_META_MAX_TILES16 {
        return Err(format!(
            "build_ragged_prefill_plan: total 16-tiles {} exceeds {}",
            tile16_meta.len(),
            RAGGED_META_MAX_TILES16
        ));
    }
    Ok(RaggedPrefillPlan {
        slot_ids,
        slot_meta,
        slot_chunks,
        chunk_meta,
        tile16_meta,
        total_tokens: row_cursor,
    })
}

pub(super) struct RaggedWaveRuntime<'a> {
    pub plan: &'a RaggedPrefillPlan,
    pub d_slot_ptrs: CUdeviceptr,
    pub d_slot_meta: CUdeviceptr,
    pub d_slot_chunks: CUdeviceptr,
    pub d_hc_ptrs: CUdeviceptr,
    pub d_chunk_meta: CUdeviceptr,
    pub d_tile16_meta: CUdeviceptr,
    pub layer_attn_idx: [usize; Q4_LAYERS],
    pub ple_conv_ptrs: [CUdeviceptr; RAGGED_META_MAX_SLOTS],
    pub qsa_slot_ptrs: Vec<[[CUdeviceptr; 6]; RAGGED_META_MAX_SLOTS]>,
    pub compute_logits: &'a [bool],
    pub any_logits: bool,
}

impl Qwen4GpuEngine {
    /// Per-slot Layer-1 PLE causal conv + ring commit for a ragged wave (`0-ULP` isolated).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prefill_ragged_ple_conv(
        &self,
        rw: &RaggedWaveRuntime<'_>,
        ple: &PleGpu,
        pf_hc: CUdeviceptr,
        pf_ple_key: CUdeviceptr,
        pf_a: CUdeviceptr,
        pf_hc_bf16_mode: bool,
        pf_hc_flag: i32,
    ) -> Result<(), String> {
        let hc_row_bytes = Q4_HC_D * if pf_hc_bf16_mode { 2 } else { 4 };
        for (s, sm) in rw.plan.slot_meta.iter().enumerate() {
            let row0 = sm.row0 as usize;
            let sb = sm.len as usize;
            let mut hc = pf_hc + (row0 * hc_row_bytes) as u64;
            let mut kg = pf_ple_key + (row0 * Q4_HC_D * 4) as u64;
            let mut ic = pf_a + (row0 * 4 * 4) as u64;
            let mut nc = ple.norm_conv.ptr;
            let mut cw = ple.conv_w.ptr;
            let mut ch = rw.ple_conv_ptrs[s];
            let mut sp = sm.pos0;
            let mut zc = self.zero_centered | pf_hc_flag;
            let mut a2: [*mut c_void; 8] = [
                (&mut hc as *mut CUdeviceptr).cast(),
                (&mut kg as *mut CUdeviceptr).cast(),
                (&mut ic as *mut CUdeviceptr).cast(),
                (&mut nc as *mut CUdeviceptr).cast(),
                (&mut cw as *mut CUdeviceptr).cast(),
                (&mut ch as *mut CUdeviceptr).cast(),
                (&mut sp as *mut i32).cast(),
                (&mut zc as *mut i32).cast(),
            ];
            self.launch(self.fns.pf_ple_conv_step2, 32, sb as u32, 256, &mut a2)?;
            let mut bb_s = sm.len;
            let mut a3: [*mut c_void; 4] = [
                (&mut kg as *mut CUdeviceptr).cast(),
                (&mut ch as *mut CUdeviceptr).cast(),
                (&mut sp as *mut i32).cast(),
                (&mut bb_s as *mut i32).cast(),
            ];
            self.launch(self.fns.pf_ple_conv_commit, 32, 1, 256, &mut a3)?;
        }
        Ok(())
    }

    /// Post-Final-HC tail gather (`d_hc` + `x_last`), DFlash 2 per-slot tap commit, and single
    /// batched `lm_head` + argmax/sampling across all `C` slots in the ragged wave.
    pub(super) fn prefill_ragged_tail_and_logits(
        &mut self,
        rw: &RaggedWaveRuntime<'_>,
        pf_hc: CUdeviceptr,
        pf_x: CUdeviceptr,
        pf_qkv: CUdeviceptr,
        pf_hc_bf16_mode: bool,
    ) -> Result<Vec<u32>, String> {
        let c = rw.plan.slot_meta.len();
        if let Some(df2) = &mut self.dflash2 {
            for (s, &sl) in rw.plan.slot_ids.iter().enumerate() {
                df2.select_seq(sl)?;
                df2.commit_tap_range(
                    rw.plan.slot_meta[s].row0 as usize,
                    rw.plan.slot_meta[s].len as usize,
                )?;
            }
            df2.select_seq(0)?;
        }
        let x_last_out: CUdeviceptr = if rw.any_logits { pf_qkv } else { 0 };
        {
            let mut phc = pf_hc;
            let mut px = pf_x;
            let mut dhc = rw.d_hc_ptrs;
            let mut xlo = x_last_out;
            let mut sm = rw.d_slot_meta;
            let mut hb = if pf_hc_bf16_mode { 1i32 } else { 0i32 };
            let mut a_gt: [*mut c_void; 6] = [
                (&mut phc as *mut CUdeviceptr).cast(),
                (&mut px as *mut CUdeviceptr).cast(),
                (&mut dhc as *mut CUdeviceptr).cast(),
                (&mut xlo as *mut CUdeviceptr).cast(),
                (&mut sm as *mut CUdeviceptr).cast(),
                (&mut hb as *mut i32).cast(),
            ];
            self.launch(self.fns.ms_ragged_gather_tail, c as u32, 1, 256, &mut a_gt)?;
        }
        let mut out_toks = vec![0u32; c];
        if rw.any_logits {
            let logits_c = self
                .d_logits_c4
                .as_ref()
                .ok_or("d_logits_c4 not initialized")?
                .ptr;
            let argmax_c = self
                .d_argmax_c4
                .as_ref()
                .ok_or("d_argmax_c4 not initialized")?
                .ptr;
            self.gemv_dense_b8(
                &self.lm_head,
                x_last_out,
                logits_c,
                Q4_VOCAB as i32,
                Q4_D as i32,
                c as i32,
                0,
            )?;
            self.mask_think_open_if_forbidden(logits_c, c)?;
            self.logits_dirty.set(false);
            self.logits_dirty_forbid.set(false);
            if self.sampling_temp > 0.0 && !self.allow_bitset_active {
                for off in (0..c).step_by(16) {
                    let sub = (c - off).min(16);
                    let x_sub = x_last_out + (off * Q4_D * 4) as u64;
                    let lg_sub = logits_c + (off * Q4_VOCAB * 4) as u64;
                    self.enqueue_sample_rows(x_sub, lg_sub, 0, sub, true)?;
                    self.ctx.sync_compute()?;
                    for r in 0..sub {
                        let idx = off + r;
                        if rw.compute_logits[idx] {
                            let end_pos =
                                (rw.plan.slot_meta[idx].pos0 + rw.plan.slot_meta[idx].len) as usize;
                            out_toks[idx] =
                                self.sample_row_from_pinned(r, end_pos.saturating_sub(1));
                        }
                    }
                }
            } else {
                let mut lg = logits_c;
                let mut out = argmax_c;
                let mut a_am: [*mut c_void; 2] = [
                    (&mut lg as *mut CUdeviceptr).cast(),
                    (&mut out as *mut CUdeviceptr).cast(),
                ];
                self.launch(self.fns.argmax_vocab, 1, c as u32, 256, &mut a_am)?;
                let mut raw_ids = [0i32; RAGGED_META_MAX_SLOTS];
                self.ctx.sync_compute()?;
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoH_v2)(
                            raw_ids.as_mut_ptr().cast(),
                            argmax_c,
                            c * 4,
                        ),
                        "cuMemcpyDtoH(ragged_argmax)",
                    )?;
                }
                for idx in 0..c {
                    if rw.compute_logits[idx] {
                        out_toks[idx] = raw_ids[idx] as u32;
                    }
                }
            }
        } else {
            self.ctx.sync_compute()?;
        }
        Ok(out_toks)
    }

    /// Ragged Multi-Slot Batched Prefill (`C = 2..=32`, Issue `#755`):
    /// Packs `C` variable-length slot slices into a single contiguous `[B_tot]` ragged wave so
    /// all 40 layers of Hyper-Connections, QKV/Z/A/B, O-proj, Shared Expert, Grouped MoE, and
    /// `lm_head` read weights `1x` instead of `Cx`, while GDN runs in 1 ragged launch per stage
    /// (`q4_ms_gdn_conv_norm_ragged` / `q4_ms_gdn_wy_ragged_prep[_fp8]` /
    /// `q4_ms_gdn_conv_commit_ragged` / `q4_ms_gdn_wy_ragged_rec[_fp8]`) with `0` cross-slot
    /// contamination. Delegates `C = 1` directly to `prefill_slot_chunk` (`0.00%` overhead).
    pub fn prefill_ragged_slots(
        &mut self,
        reqs: &[(usize, &[u32], bool)],
    ) -> Result<Vec<u32>, String> {
        if reqs.is_empty() {
            return Ok(Vec::new());
        }
        if reqs.len() == 1 {
            let (slot, toks, cl) = reqs[0];
            return Ok(vec![self.prefill_slot_chunk(slot, toks, cl)?]);
        }
        self.wait_pending_gdn_commit()?;
        for (i, &(slot, toks, _)) in reqs.iter().enumerate() {
            if slot >= self.num_slots() {
                return Err(format!(
                    "prefill_ragged_slots: slot {slot} out of range (num_slots={})",
                    self.num_slots()
                ));
            }
            if toks.is_empty() {
                return Err(format!(
                    "prefill_ragged_slots: empty token slice for slot {slot}"
                ));
            }
            if reqs[..i].iter().any(|&(prev, _, _)| prev == slot) {
                return Err(format!(
                    "prefill_ragged_slots: duplicate slot {slot} in single batch"
                ));
            }
            let cur_pos = if slot == 0 {
                self.pos
            } else {
                self.extra_slots[slot - 1].pos
            };
            if cur_pos + toks.len() > self.max_ctx {
                return Err(format!(
                    "ContextLimitReached: slot {slot} pos {} + {} > max_ctx {}",
                    cur_pos,
                    toks.len(),
                    self.max_ctx
                ));
            }
        }

        if self.loop_active() || self.mtp.is_some() || self.ms_decode_scratch.is_none() {
            let mut out = Vec::with_capacity(reqs.len());
            for &(slot, toks, cl) in reqs {
                out.push(self.prefill_slot_chunk(slot, toks, cl)?);
            }
            return Ok(out);
        }

        self.ensure_canonical_ssm_parity()?;
        let hc_bf16_env_allowed =
            std::env::var("LEANSONIC_Q4_PF_HC_BF16").ok().as_deref() != Some("0");
        let compact_16gb = compact_16gb_allowed(
            matches!(self.layers[0].moe, MoeWeightsGpu::Flist { .. }),
            self.all_hc_block_quant(),
            self.use_wy_fp8_prefill,
            hc_bf16_env_allowed,
            false,
        );
        if self
            .pf_scratch
            .as_ref()
            .is_some_and(|pf| pf.is_compact && !compact_16gb)
        {
            self.pf_scratch = None;
        }
        if self.pf_scratch.is_none() {
            self.pf_scratch = Some(Q4PrefillScratch::alloc_with_mode(&self.ctx, compact_16gb)?);
        }

        let (wave_max_b, max_wy_chunks) = {
            let pf = self.pf_scratch.as_ref().unwrap();
            let mut b_cap = pf.max_b;
            let has_non_nvfp4_moe = self
                .layers
                .first()
                .is_some_and(|l| !matches!(l.moe, MoeWeightsGpu::Nvfp4 { .. }));
            if self.is_flist || has_non_nvfp4_moe {
                b_cap = b_cap.min(4096);
            }
            if self.dflash2.is_some() {
                b_cap = b_cap.min(crate::qwen4_dflash2::Q4_DF2_WINDOW);
            }
            let bytes_per_chunk = if self.use_wy_fp8_prefill {
                1_441_920usize
            } else {
                2_359_424usize
            };
            let wy_cap = (pf.moe_down_out.byte_len / bytes_per_chunk).min(RAGGED_META_MAX_CHUNKS);
            (b_cap, wy_cap)
        };

        let mut results = vec![0u32; reqs.len()];
        let mut cursor = 0usize;
        while cursor < reqs.len() {
            let (_, first_toks, _) = reqs[cursor];
            let first_chunks = first_toks.len().div_ceil(64);
            let first_t16 = first_toks.len().div_ceil(16);
            if first_toks.len() > wave_max_b
                || first_chunks > max_wy_chunks
                || first_t16 > RAGGED_META_MAX_TILES16
            {
                let (slot, toks, cl) = reqs[cursor];
                results[cursor] = self.prefill_slot_chunk(slot, toks, cl)?;
                cursor += 1;
                continue;
            }
            let mut end = cursor + 1;
            let mut acc_toks = first_toks.len();
            let mut acc_chunks = first_chunks;
            let mut acc_t16 = first_t16;
            while end < reqs.len() && (end - cursor) < RAGGED_META_MAX_SLOTS {
                let n = reqs[end].1.len();
                let nc = n.div_ceil(64);
                let nt16 = n.div_ceil(16);
                if acc_toks + n > wave_max_b
                    || acc_chunks + nc > max_wy_chunks
                    || acc_t16 + nt16 > RAGGED_META_MAX_TILES16
                {
                    break;
                }
                acc_toks += n;
                acc_chunks += nc;
                acc_t16 += nt16;
                end += 1;
            }
            let wave = &reqs[cursor..end];
            if wave.len() == 1 {
                let (slot, toks, cl) = wave[0];
                results[cursor] = self.prefill_slot_chunk(slot, toks, cl)?;
                cursor = end;
                continue;
            }
            let wave_out = self.run_ragged_prefill_wave(wave)?;
            results[cursor..end].copy_from_slice(&wave_out);
            cursor = end;
        }
        Ok(results)
    }

    fn run_ragged_prefill_wave(
        &mut self,
        wave: &[(usize, &[u32], bool)],
    ) -> Result<Vec<u32>, String> {
        let c = wave.len();
        let mut segs = Vec::with_capacity(c);
        let mut compute_logits = Vec::with_capacity(c);
        let mut any_logits = false;
        let mut tokens_concat = Vec::new();
        for &(slot, toks, cl) in wave {
            let pos0 = if slot == 0 {
                self.pos
            } else {
                self.extra_slots[slot - 1].pos
            };
            segs.push((slot, toks.len(), pos0));
            compute_logits.push(cl);
            any_logits |= cl;
            tokens_concat.extend_from_slice(toks);
            self.observe_tok_slice(toks);
        }
        let plan = build_ragged_prefill_plan(&segs)?;

        // 1. Gather per-slot PLE embeddings + concatenated token IDs into `pf_scratch` pinned buffers.
        {
            let (h_ple_ptr, h_tok_ptr) = {
                let pf = self.pf_scratch.as_ref().unwrap();
                (
                    pf.h_ple_emb[0].host_ptr as *mut f32,
                    pf.h_tok_ids[0].host_ptr as *mut i32,
                )
            };
            let ple_l1 = self.layers[1].ple.as_ref().ok_or("missing L1 PLE")?;
            let m = ple_l1.multipliers;
            let head_sizes = ple_l1.head_sizes;
            let head_offsets = ple_l1.head_offsets;
            let fp8_lut = ple_l1.fp8_lut;
            let shard_views_opt = if ple_l1.ssd_store.is_none() && ple_l1.quant_table.is_none() {
                let views: Vec<&[u8]> = ple_l1
                    .shard_keys
                    .iter()
                    .map(|k| {
                        self.sharded
                            .get(k)
                            .map(|tv| tv.data)
                            .ok_or_else(|| format!("missing {k}"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let is_fp8_ple = self
                    .sharded
                    .get(&ple_l1.shard_keys[0])
                    .is_some_and(|tv| tv.dtype == "F8_E4M3");
                Some((views, is_fp8_ple))
            } else {
                None
            };
            let total_toks = plan.total_tokens;
            let ple_all = unsafe { core::slice::from_raw_parts_mut(h_ple_ptr, total_toks * Q4_D) };
            let tok_all = unsafe { core::slice::from_raw_parts_mut(h_tok_ptr, total_toks) };
            for (s, &(slot, toks, _)) in wave.iter().enumerate() {
                let row0 = plan.slot_meta[s].row0 as usize;
                let cb = toks.len();
                let (init_prev1, init_prev2) = if slot == 0 {
                    (self.ple_prev1, self.ple_prev2)
                } else {
                    let es = &self.extra_slots[slot - 1];
                    (es.ple_prev1, es.ple_prev2)
                };
                let ple_host = &mut ple_all[row0 * Q4_D..(row0 + cb) * Q4_D];
                let tok_host = &mut tok_all[row0..row0 + cb];
                if let Some(ssd_store) = ple_l1.ssd_store.as_ref() {
                    let mut reqs_ssd: Vec<(usize, usize)> = Vec::with_capacity(cb * 16);
                    for (ti, &tok) in toks.iter().enumerate() {
                        let s0 = tok as i64;
                        let s1 = if ti >= 1 {
                            toks[ti - 1] as i64
                        } else {
                            init_prev1
                        };
                        let s2 = if ti >= 2 {
                            toks[ti - 2] as i64
                        } else if ti == 1 {
                            init_prev1
                        } else {
                            init_prev2
                        };
                        for h in 0..16usize {
                            let mixed = if h < 8 {
                                s0.wrapping_mul(m[0]) ^ s1.wrapping_mul(m[1])
                            } else {
                                s0.wrapping_mul(m[0])
                                    ^ s1.wrapping_mul(m[1])
                                    ^ s2.wrapping_mul(m[2])
                            };
                            let gid = mixed.rem_euclid(head_sizes[h]) + head_offsets[h];
                            reqs_ssd.push((
                                (gid / Q4_PLE_SHARD_ROWS) as usize,
                                (gid % Q4_PLE_SHARD_ROWS) as usize,
                            ));
                        }
                    }
                    ssd_store.prewarm_batch_parallel(&reqs_ssd, 8)?;
                    for (ti, &tok) in toks.iter().enumerate() {
                        tok_host[ti] = tok as i32;
                        let dst = &mut ple_host[ti * Q4_D..(ti + 1) * Q4_D];
                        for h in 0..16usize {
                            let (shard_idx, row_idx) = reqs_ssd[ti * 16 + h];
                            ple_l1.read_row_f32(
                                &self.sharded,
                                shard_idx,
                                row_idx,
                                &mut dst[h * 128..(h + 1) * 128],
                            )?;
                        }
                    }
                } else if let Some(qt) = ple_l1.quant_table.as_ref() {
                    for (ti, &tok) in toks.iter().enumerate() {
                        tok_host[ti] = tok as i32;
                        let s0 = tok as i64;
                        let s1 = if ti >= 1 {
                            toks[ti - 1] as i64
                        } else {
                            init_prev1
                        };
                        let s2 = if ti >= 2 {
                            toks[ti - 2] as i64
                        } else if ti == 1 {
                            init_prev1
                        } else {
                            init_prev2
                        };
                        let dst = &mut ple_host[ti * Q4_D..(ti + 1) * Q4_D];
                        for h in 0..16usize {
                            let mixed = if h < 8 {
                                s0.wrapping_mul(m[0]) ^ s1.wrapping_mul(m[1])
                            } else {
                                s0.wrapping_mul(m[0])
                                    ^ s1.wrapping_mul(m[1])
                                    ^ s2.wrapping_mul(m[2])
                            };
                            let gid = mixed.rem_euclid(head_sizes[h]) + head_offsets[h];
                            let shard_idx = (gid / Q4_PLE_SHARD_ROWS) as usize;
                            let row_idx = (gid % Q4_PLE_SHARD_ROWS) as usize;
                            let _ = qt.read_row_f32(
                                shard_idx,
                                row_idx,
                                &mut dst[h * 128..(h + 1) * 128],
                            );
                        }
                    }
                } else if let Some((ref shard_views, is_fp8_ple)) = shard_views_opt {
                    for (ti, &tok) in toks.iter().enumerate() {
                        tok_host[ti] = tok as i32;
                        let s0 = tok as i64;
                        let s1 = if ti >= 1 {
                            toks[ti - 1] as i64
                        } else {
                            init_prev1
                        };
                        let s2 = if ti >= 2 {
                            toks[ti - 2] as i64
                        } else if ti == 1 {
                            init_prev1
                        } else {
                            init_prev2
                        };
                        let dst = &mut ple_host[ti * Q4_D..(ti + 1) * Q4_D];
                        for h in 0..16usize {
                            let mixed = if h < 8 {
                                s0.wrapping_mul(m[0]) ^ s1.wrapping_mul(m[1])
                            } else {
                                s0.wrapping_mul(m[0])
                                    ^ s1.wrapping_mul(m[1])
                                    ^ s2.wrapping_mul(m[2])
                            };
                            let gid = mixed.rem_euclid(head_sizes[h]) + head_offsets[h];
                            let shard_idx = (gid / Q4_PLE_SHARD_ROWS) as usize;
                            let row_idx = (gid % Q4_PLE_SHARD_ROWS) as usize;
                            let raw = shard_views[shard_idx];
                            if is_fp8_ple {
                                let row_u8 = &raw[row_idx * 128..(row_idx + 1) * 128];
                                for j in 0..128 {
                                    dst[h * 128 + j] = fp8_lut[row_u8[j] as usize];
                                }
                            } else {
                                let row_u16 = unsafe {
                                    core::slice::from_raw_parts(
                                        raw.as_ptr().add(row_idx * 128 * 2).cast::<u16>(),
                                        128,
                                    )
                                };
                                for j in 0..128 {
                                    dst[h * 128 + j] = f32::from_bits((row_u16[j] as u32) << 16);
                                }
                            }
                        }
                    }
                }
                let (new_p1, new_p2) = if cb >= 2 {
                    (toks[cb - 1] as i64, toks[cb - 2] as i64)
                } else {
                    (toks[0] as i64, init_prev1)
                };
                if slot == 0 {
                    self.ple_prev1 = new_p1;
                    self.ple_prev2 = new_p2;
                } else {
                    let es = &mut self.extra_slots[slot - 1];
                    es.ple_prev1 = new_p1;
                    es.ple_prev2 = new_p2;
                }
            }
        }

        // 2. Populate per-slot GPU pointer table (`d_slot_ptrs`) + ragged metadata (`d_ragged_meta`).
        let mut layer_attn_idx = [0usize; Q4_LAYERS];
        let mut ple_conv_ptrs = [0u64; RAGGED_META_MAX_SLOTS];
        let mut qsa_slot_ptrs = Vec::with_capacity(10);
        let (d_slot_ptrs, d_ragged_meta) = {
            let ms_scr = self.ms_decode_scratch.as_ref().unwrap();
            let h_ptrs = unsafe {
                core::slice::from_raw_parts_mut(ms_scr.h_slot_ptrs.host_ptr as *mut u64, 121 * 32)
            };
            if let Some(ple) = &self.layers[1].ple {
                for (s, &sl) in plan.slot_ids.iter().enumerate() {
                    let ptr = if sl == 0 {
                        ple.conv_hist4.ptr
                    } else {
                        self.extra_slots[sl - 1].ple_conv_hist4.ptr
                    };
                    h_ptrs[s] = ptr;
                    ple_conv_ptrs[s] = ptr;
                }
            }
            let mut gi_p = 0usize;
            let mut qi_p = 0usize;
            for (l, layer) in self.layers.iter().enumerate() {
                match &layer.attn {
                    AttnLayerGpu::Gdn {
                        conv_state,
                        ssm_state,
                        ..
                    } => {
                        layer_attn_idx[l] = gi_p;
                        let base = (1 + gi_p * 2) * 32;
                        for (s, &sl) in plan.slot_ids.iter().enumerate() {
                            h_ptrs[base + s] = if sl == 0 {
                                conv_state.ptr
                            } else {
                                self.extra_slots[sl - 1].gdn_conv[gi_p].ptr
                            };
                            h_ptrs[base + 32 + s] = if sl == 0 {
                                ssm_state.ptr
                            } else {
                                self.extra_slots[sl - 1].gdn_ssm[gi_p].ptr
                            };
                        }
                        gi_p += 1;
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
                        layer_attn_idx[l] = qi_p;
                        let base = (61 + qi_p * 6) * 32;
                        let mut q_arr = [[0u64; 6]; RAGGED_META_MAX_SLOTS];
                        for (s, &sl) in plan.slot_ids.iter().enumerate() {
                            let ptrs6 = if sl == 0 {
                                [
                                    k_cache.ptr,
                                    v_cache.ptr,
                                    k_scales.as_ref().map(|b| b.ptr).unwrap_or(0),
                                    v_scales.as_ref().map(|b| b.ptr).unwrap_or(0),
                                    idx_raw_k_ring.ptr,
                                    idx_block_k.ptr,
                                ]
                            } else {
                                let es = &self.extra_slots[sl - 1];
                                [
                                    es.qsa_k[qi_p].ptr,
                                    es.qsa_v[qi_p].ptr,
                                    es.qsa_ks[qi_p].as_ref().map(|b| b.ptr).unwrap_or(0),
                                    es.qsa_vs[qi_p].as_ref().map(|b| b.ptr).unwrap_or(0),
                                    es.qsa_idx_ring[qi_p].ptr,
                                    es.qsa_idx_blk[qi_p].ptr,
                                ]
                            };
                            q_arr[s] = ptrs6;
                            h_ptrs[base + s] = ptrs6[0];
                            h_ptrs[base + 32 + s] = ptrs6[1];
                            h_ptrs[base + 64 + s] = ptrs6[2];
                            h_ptrs[base + 96 + s] = ptrs6[3];
                            h_ptrs[base + 128 + s] = ptrs6[4];
                            h_ptrs[base + 160 + s] = ptrs6[5];
                        }
                        qsa_slot_ptrs.push(q_arr);
                        qi_p += 1;
                    }
                }
            }
            unsafe {
                let meta_base = ms_scr.h_ragged_meta.host_ptr;
                core::ptr::copy_nonoverlapping(
                    plan.slot_meta.as_ptr(),
                    meta_base.add(RAGGED_META_OFF_SLOT).cast::<RaggedSlotMeta>(),
                    plan.slot_meta.len(),
                );
                core::ptr::copy_nonoverlapping(
                    plan.slot_chunks.as_ptr(),
                    meta_base
                        .add(RAGGED_META_OFF_SLOT_CHUNKS)
                        .cast::<RaggedSlotChunks>(),
                    plan.slot_chunks.len(),
                );
                let hc_dst = meta_base.add(RAGGED_META_OFF_HC_PTRS).cast::<u64>();
                for (s, &sl) in plan.slot_ids.iter().enumerate() {
                    let hc_ptr = if sl == 0 {
                        self.d_hc.ptr
                    } else {
                        self.extra_slots[sl - 1].d_hc.ptr
                    };
                    *hc_dst.add(s) = hc_ptr;
                }
                core::ptr::copy_nonoverlapping(
                    plan.chunk_meta.as_ptr(),
                    meta_base
                        .add(RAGGED_META_OFF_CHUNK)
                        .cast::<RaggedTileMeta>(),
                    plan.chunk_meta.len(),
                );
                core::ptr::copy_nonoverlapping(
                    plan.tile16_meta.as_ptr(),
                    meta_base
                        .add(RAGGED_META_OFF_TILE16)
                        .cast::<RaggedTileMeta>(),
                    plan.tile16_meta.len(),
                );
                let upload_meta_bytes = RAGGED_META_OFF_TILE16
                    + plan.tile16_meta.len() * core::mem::size_of::<RaggedTileMeta>();
                check_cu(
                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                        ms_scr.d_slot_ptrs.ptr,
                        ms_scr.h_slot_ptrs.host_ptr.cast(),
                        121 * 32 * 8,
                        self.ctx.compute_stream,
                    ),
                    "cuMemcpyHtoDAsync(ragged_slot_ptrs)",
                )?;
                check_cu(
                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                        ms_scr.d_ragged_meta.ptr,
                        ms_scr.h_ragged_meta.host_ptr.cast(),
                        upload_meta_bytes,
                        self.ctx.compute_stream,
                    ),
                    "cuMemcpyHtoDAsync(ragged_meta)",
                )?;
            }
            (ms_scr.d_slot_ptrs.ptr, ms_scr.d_ragged_meta.ptr)
        };

        // 3. Note tokens per slot in DFlash 2 (when enabled).
        if self.dflash2.is_some() {
            let head_ref = self.target_head_ref();
            if let Some(df2) = &mut self.dflash2 {
                for &(slot, toks, _) in wave {
                    df2.select_seq(slot)?;
                    df2.note_tokens(toks, head_ref)?;
                }
                df2.select_seq(0)?;
            }
        }

        // 4. Execute single ragged forward pass across all 40 layers + batched LM head!
        let rw = RaggedWaveRuntime {
            plan: &plan,
            d_slot_ptrs,
            d_slot_meta: d_ragged_meta + RAGGED_META_OFF_SLOT as u64,
            d_slot_chunks: d_ragged_meta + RAGGED_META_OFF_SLOT_CHUNKS as u64,
            d_hc_ptrs: d_ragged_meta + RAGGED_META_OFF_HC_PTRS as u64,
            d_chunk_meta: d_ragged_meta + RAGGED_META_OFF_CHUNK as u64,
            d_tile16_meta: d_ragged_meta + RAGGED_META_OFF_TILE16 as u64,
            layer_attn_idx,
            ple_conv_ptrs,
            qsa_slot_ptrs,
            compute_logits: &compute_logits,
            any_logits,
        };
        let next_toks = self.forward_prefill_impl(&tokens_concat, rw.any_logits, Some(&rw))?;

        // 5. Commit per-slot positions!
        for &(slot, toks, _) in wave {
            if slot == 0 {
                self.pos += toks.len();
            } else {
                self.extra_slots[slot - 1].pos += toks.len();
            }
        }
        Ok(next_toks)
    }
}
