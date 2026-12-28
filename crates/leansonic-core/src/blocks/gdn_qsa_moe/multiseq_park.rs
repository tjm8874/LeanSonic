//! Qwen4 Multi-Slot Snapshot Park / Restore / Streaming NVMe Disk Park (`#668`, `#746`, `#812`, `#846`, `#1403`).

use super::*;
use crate::generated_low_ir as low_ir;

impl Qwen4GpuEngine {
    /// Returns a sound zero-GPU-read lower bound on the serialized byte size of `park_slot_snapshot`
    /// for `slot` (`#688`), counting only mandatory QSA K/V + block-index slices.
    pub fn park_slot_snapshot_lower_bound_bytes(&self, slot: usize) -> Option<usize> {
        let pos = self.slot_pos(slot);
        let qsa_layers = self
            .layers
            .iter()
            .filter(|l| matches!(l.attn, AttnLayerGpu::Qsa { .. }))
            .count();
        crate::sticky_slot::qwen4_park_kv_lower_bound_bytes(pos, qsa_layers, self.kv_mode as u32)
    }

    /// Parks an evicted slot's full `[0..pos)` QSA KV + non-KV state into a Host-RAM
    /// `ParkedPromptSnapshot` for `PromptParkPool` (Issue #668 Track 1).
    pub fn park_slot_snapshot(
        &mut self,
        slot: usize,
        mode: crate::sticky_slot::GdnRestQuantMode,
    ) -> Result<crate::sticky_slot::ParkedPromptSnapshot, String> {
        self.park_slot_snapshot_with_buf(slot, mode, None)
    }

    /// Prepares a cleared pageable host `kv_bytes` buffer for exact-sized D2H capture (`#812`).
    /// Reuses `spare` directly when `exact_bytes <= cap <= exact_bytes + max(exact_bytes/8, 16 MiB)`
    /// (`0` faults) or via `try_reserve_exact(exact_bytes)` on slight growth (`cap < exact_bytes`
    /// with `exact_bytes - cap <= max(cap/4, 16 MiB)`, keeping mapped pages via `mremap` on Linux).
    /// Drops `spare` and falls back to fresh `Vec::new() + try_reserve_exact` on size mismatch.
    pub(crate) fn prepare_reusable_kv_buf(
        spare: Option<Vec<u8>>,
        exact_bytes: usize,
    ) -> Result<(Vec<u8>, bool), String> {
        const MIN_SLACK_BYTES: usize = low_ir::ms_kv_min_slack_bytes_1115_ir() as usize;
        if let Some(mut buf) = spare {
            buf.clear();
            let cap = buf.capacity();
            if low_ir::ms_reusable_kv_buf_direct_ok_1115_ir(
                cap as u64,
                exact_bytes as u64,
                MIN_SLACK_BYTES as u64,
            ) {
                return Ok((buf, true));
            } else if low_ir::ms_reusable_kv_buf_grow_ok_1115_ir(
                cap as u64,
                exact_bytes as u64,
                MIN_SLACK_BYTES as u64,
            ) {
                buf.try_reserve_exact(exact_bytes).map_err(|e| {
                    format!("Q4KVPK01 host buffer grow failed ({exact_bytes} B): {e}")
                })?;
                return Ok((buf, true));
            }
            drop(buf);
        }
        let mut kv_bytes = Vec::new();
        kv_bytes
            .try_reserve_exact(exact_bytes)
            .map_err(|e| format!("Q4KVPK01 host allocation failed ({exact_bytes} B): {e}"))?;
        Ok((kv_bytes, false))
    }

    /// Parks an evicted slot's full `[0..pos)` QSA KV + non-KV state into a Host-RAM
    /// `ParkedPromptSnapshot`, optionally reusing a cleared pageable `kv_bytes` buffer from
    /// `PromptParkPool` (`#812`) and directly D2H-streaming ExactFp32 GDN SSM states into
    /// `Q4RECP01` (`#843`).
    pub fn park_slot_snapshot_with_buf(
        &mut self,
        slot: usize,
        mode: crate::sticky_slot::GdnRestQuantMode,
        spare_kv_buf: Option<Vec<u8>>,
    ) -> Result<crate::sticky_slot::ParkedPromptSnapshot, String> {
        self.park_slot_snapshot_with_buf_strategy(
            slot,
            mode,
            spare_kv_buf,
            super::gdn_qsa::Q4Recp01Fp32Strategy::DirectUninit,
        )
        .map(|(snap, _)| snap)
    }

    /// Strategy-parameterized entry point for `park_slot_snapshot_with_buf` returning separated
    /// `Q4RECP01` capture timings (`#843` ABBA benchmarking and parity audits).
    pub fn park_slot_snapshot_with_buf_strategy(
        &mut self,
        slot: usize,
        mode: crate::sticky_slot::GdnRestQuantMode,
        spare_kv_buf: Option<Vec<u8>>,
        strategy: super::gdn_qsa::Q4Recp01Fp32Strategy,
    ) -> Result<
        (
            crate::sticky_slot::ParkedPromptSnapshot,
            super::gdn_qsa::Q4Recp01CaptureBreakdown,
        ),
        String,
    > {
        if !low_ir::ms_slot_in_bounds_1115_ir(slot as u64, self.num_slots() as u64) {
            return Err(format!("slot {slot} out of range"));
        }
        self.ctx.bind_current()?;
        self.sync_pending_gdn_commit()?;
        self.ctx.sync_compute()?;
        if low_ir::ms_needs_canonical_ssm_parity_1115_ir(self.ssm_parity as u64) {
            self.ensure_canonical_ssm_parity()?;
        }
        if low_ir::ms_slot_is_extra_1115_ir(slot as u64) {
            if let Some(df2) = &mut self.dflash2 {
                let _ = df2.select_seq(slot);
            }
            self.swap_slot_state(slot);
        }
        let res = (|| -> Result<
            (
                crate::sticky_slot::ParkedPromptSnapshot,
                super::gdn_qsa::Q4Recp01CaptureBreakdown,
            ),
            String,
        > {
            let pos = self.pos;
            let row_bytes = low_ir::ms_kv_row_bytes_1115_ir(self.kv_mode as u64) as usize;
            let sc_row_bytes = low_ir::ms_kv_scale_row_bytes_1115_ir(self.kv_mode as u64) as usize;
            let kv_slice_bytes = pos
                .checked_mul(row_bytes)
                .ok_or_else(|| "Q4KVPK01 kv_slice_bytes overflow".to_string())?;
            let sc_slice_bytes = pos
                .checked_mul(sc_row_bytes)
                .ok_or_else(|| "Q4KVPK01 sc_slice_bytes overflow".to_string())?;
            let blk_slice_bytes = (pos >> 2)
                .checked_mul(crate::generated_spec::MS_Q4_IDX_BLOCK_BYTES_1403_SSOT)
                .ok_or_else(|| "Q4KVPK01 blk_slice_bytes overflow".to_string())?;
            let mut qsa_layers = 0usize;
            let mut scale_slices = 0usize;
            for layer in &self.layers {
                if let AttnLayerGpu::Qsa {
                    k_scales, v_scales, ..
                } = &layer.attn
                {
                    qsa_layers += 1;
                    if low_ir::ms_count_pos_1403_ir(sc_slice_bytes as u64) {
                        if k_scales.is_some() {
                            scale_slices += 1;
                        }
                        if v_scales.is_some() {
                            scale_slices += 1;
                        }
                    }
                }
            }
            // Issue #736 / #812: Exact 24 B header + checked payload reservation, reusing a
            // cleared previously-restored `kv_bytes` buffer when size-compatible to eliminate
            // 64K first-touch minor page faults while keeping identical wire bytes.
            let kv_exact_bytes = crate::sticky_slot::qwen4_park_kv_exact_bytes(
                pos,
                qsa_layers,
                scale_slices,
                self.kv_mode as u32,
            )
            .ok_or_else(|| "Q4KVPK01 snapshot byte size overflow".to_string())?;
            let (mut kv_bytes, _reused) =
                Self::prepare_reusable_kv_buf(spare_kv_buf, kv_exact_bytes)?;
            kv_bytes.extend_from_slice(b"Q4KVPK01");
            kv_bytes.extend_from_slice(&(pos as u64).to_le_bytes());
            kv_bytes.extend_from_slice(&(self.kv_mode as u32).to_le_bytes());
            kv_bytes.extend_from_slice(&(qsa_layers as u32).to_le_bytes());
            for layer in &self.layers {
                if let AttnLayerGpu::Qsa {
                    k_cache,
                    v_cache,
                    k_scales,
                    v_scales,
                    idx_block_k,
                    ..
                } = &layer.attn
                {
                    let append_d2h =
                        |dst: &mut Vec<u8>, ptr: CUdeviceptr, len: usize| -> Result<(), String> {
                            append_uninit_exact_with(dst, len, |out_ptr, n| unsafe {
                                // CUDA Driver API guarantee: `cuMemcpyDtoH_v2` to pageable host
                                // memory is synchronous and writes all `n` bytes before returning
                                // `CUDA_SUCCESS`.
                                check_cu(
                                    (self.ctx.api.cuMemcpyDtoH_v2)(out_ptr.cast(), ptr, n),
                                    "cuMemcpyDtoH(q4_park_kv)",
                                )
                            })
                        };
                    append_d2h(&mut kv_bytes, k_cache.ptr, kv_slice_bytes)?;
                    append_d2h(&mut kv_bytes, v_cache.ptr, kv_slice_bytes)?;
                    if low_ir::ms_count_pos_1403_ir(sc_slice_bytes as u64) {
                        if let Some(ks) = k_scales {
                            append_d2h(&mut kv_bytes, ks.ptr, sc_slice_bytes)?;
                        }
                        if let Some(vs) = v_scales {
                            append_d2h(&mut kv_bytes, vs.ptr, sc_slice_bytes)?;
                        }
                    }
                    append_d2h(&mut kv_bytes, idx_block_k.ptr, blk_slice_bytes)?;
                }
            }
            debug_assert_eq!(kv_bytes.len(), kv_exact_bytes);
            let (rec, bd) = self.capture_q4recp01_active_slot(mode, strategy)?;
            Ok((
                crate::sticky_slot::ParkedPromptSnapshot {
                    kv_bytes,
                    recurrent_bytes: rec,
                },
                bd,
            ))
        })();
        if low_ir::ms_slot_is_extra_1115_ir(slot as u64) {
            self.swap_slot_state(slot);
            if let Some(df2) = &mut self.dflash2 {
                let _ = df2.select_seq(0);
            }
        }
        res
    }

    /// Restores a Host-RAM `ParkedPromptSnapshot` into `slot` (`0..num_slots()`, Issue #668 Track 1).
    pub fn restore_slot_snapshot(
        &mut self,
        slot: usize,
        snap: &crate::sticky_slot::ParkedPromptSnapshot,
        mode: crate::sticky_slot::GdnRestQuantMode,
    ) -> Result<usize, String> {
        if !low_ir::ms_slot_in_bounds_1115_ir(slot as u64, self.num_slots() as u64) {
            return Err(format!("slot {slot} out of range"));
        }
        self.reset_slot(slot)?;
        self.ctx.bind_current()?;
        if low_ir::ms_slot_is_extra_1115_ir(slot as u64) {
            if let Some(df2) = &mut self.dflash2 {
                let _ = df2.select_seq(slot);
            }
            self.swap_slot_state(slot);
        }
        let res = (|| -> Result<usize, String> {
            let kv = &snap.kv_bytes;
            let kvpk_hdr = crate::generated_spec::MS_Q4_KVPK_HEADER_BYTES_1403_SSOT;
            if !low_ir::ms_ckpt_read_fits_1403_ir(0, kvpk_hdr as u64, kv.len() as u64)
                || &kv[..8] != b"Q4KVPK01"
            {
                return Err("invalid Q4KVPK01 header".into());
            }
            let pos = u64::from_le_bytes(kv[8..16].try_into().unwrap()) as usize;
            let kv_mode = u32::from_le_bytes(kv[16..20].try_into().unwrap()) as i32;
            let qsa_layers = u32::from_le_bytes(kv[20..24].try_into().unwrap()) as usize;
            if kv_mode < 0
                || !low_ir::ms_ckpt_restore_header_valid_1403_ir(
                    kv_mode as u64,
                    self.kv_mode as u64,
                    pos as u64,
                    self.max_ctx as u64,
                )
            {
                return Err(format!(
                    "Q4KVPK01 mismatch: kv_mode={kv_mode} (cur={}), pos={pos} (max={})",
                    self.kv_mode, self.max_ctx
                ));
            }
            let row_bytes = low_ir::ms_kv_row_bytes_1115_ir(self.kv_mode as u64) as usize;
            let sc_row_bytes = low_ir::ms_kv_scale_row_bytes_1115_ir(self.kv_mode as u64) as usize;
            let kv_slice_bytes = pos * row_bytes;
            let sc_slice_bytes = pos * sc_row_bytes;
            let blk_slice_bytes =
                (pos >> 2) * crate::generated_spec::MS_Q4_IDX_BLOCK_BYTES_1403_SSOT;
            self.ensure_active_slot_kv_rw(0, pos)?;
            let mut cur = kvpk_hdr;
            let mut seen_qsa = 0usize;
            for layer in &self.layers {
                if let AttnLayerGpu::Qsa {
                    k_cache,
                    v_cache,
                    k_scales,
                    v_scales,
                    idx_block_k,
                    ..
                } = &layer.attn
                {
                    let copy_h2d =
                        |ptr: CUdeviceptr, len: usize, c: &mut usize| -> Result<(), String> {
                            if !low_ir::ms_count_pos_1403_ir(len as u64) {
                                return Ok(());
                            }
                            if !low_ir::ms_ckpt_read_fits_1403_ir(
                                *c as u64,
                                len as u64,
                                kv.len() as u64,
                            ) {
                                return Err("Q4KVPK01 truncated".into());
                            }
                            unsafe {
                                check_cu(
                                    (self.ctx.api.cuMemcpyHtoD_v2)(
                                        ptr,
                                        kv[*c..*c + len].as_ptr().cast(),
                                        len,
                                    ),
                                    "cuMemcpyHtoD(q4_restore_kv)",
                                )?;
                            }
                            *c += len;
                            Ok(())
                        };
                    copy_h2d(k_cache.ptr, kv_slice_bytes, &mut cur)?;
                    copy_h2d(v_cache.ptr, kv_slice_bytes, &mut cur)?;
                    if low_ir::ms_count_pos_1403_ir(sc_slice_bytes as u64) {
                        if let Some(ks) = k_scales {
                            copy_h2d(ks.ptr, sc_slice_bytes, &mut cur)?;
                        }
                        if let Some(vs) = v_scales {
                            copy_h2d(vs.ptr, sc_slice_bytes, &mut cur)?;
                        }
                    }
                    copy_h2d(idx_block_k.ptr, blk_slice_bytes, &mut cur)?;
                    if let Some(q8) = self.qsa_idx_q8_1567.as_ref() {
                        let n_blks = blk_slice_bytes / (128 * 2);
                        if n_blks > 0 {
                            let mut ibk_q = idx_block_k.ptr;
                            let mut iq8_q = q8.layers[seen_qsa].ptr;
                            let mut sb_i32 = 0i32;
                            let mut nn_i32 = n_blks as i32;
                            let q_ctas = n_blks.div_ceil(8).min(512) as u32;
                            let mut qa: [*mut c_void; 4] = [
                                (&mut ibk_q as *mut CUdeviceptr).cast(),
                                (&mut iq8_q as *mut CUdeviceptr).cast(),
                                (&mut sb_i32 as *mut i32).cast(),
                                (&mut nn_i32 as *mut i32).cast(),
                            ];
                            self.launch_pdl(
                                self.fns.qsa_quant_idx_q8_blocks_1567,
                                q_ctas,
                                1,
                                256,
                                &mut qa,
                            )?;
                        }
                    }
                    seen_qsa += 1;
                }
            }
            if !low_ir::ms_eq_u64_1403_ir(seen_qsa as u64, qsa_layers as u64) {
                return Err("Q4KVPK01 layer count mismatch".into());
            }

            let rec = &snap.recurrent_bytes;
            let recp_hdr = crate::generated_spec::MS_Q4_RECP_HEADER_BYTES_1403_SSOT;
            if !low_ir::ms_ckpt_read_fits_1403_ir(0, recp_hdr as u64, rec.len() as u64)
                || &rec[..8] != b"Q4RECP01"
            {
                return Err("invalid Q4RECP01 header".into());
            }
            let checked_end =
                |off: usize, len_u64: u64, trailer: usize, what: &str| -> Result<usize, String> {
                    let len = usize::try_from(len_u64)
                        .map_err(|_| format!("Q4RECP01 {what} length overflow"))?;
                    let end = off
                        .checked_add(len)
                        .ok_or_else(|| format!("Q4RECP01 {what} offset overflow"))?;
                    let need = end
                        .checked_add(trailer)
                        .ok_or_else(|| format!("Q4RECP01 {what} trailer overflow"))?;
                    if !low_ir::ms_ckpt_read_fits_1403_ir(0, need as u64, rec.len() as u64) {
                        return Err(format!("Q4RECP01 {what} truncated"));
                    }
                    Ok(end)
                };
            let mut rc = 8usize;
            let ssm_len_u64 = u64::from_le_bytes(rec[rc..rc + 8].try_into().unwrap());
            rc += 8;
            let ssm_end = checked_end(rc, ssm_len_u64, 8, "ssm")?;
            let ssm_blob = &rec[rc..ssm_end];
            rc = ssm_end;
            let conv_bytes_u64 = u64::from_le_bytes(rec[rc..rc + 8].try_into().unwrap());
            rc += 8;
            let conv_end = checked_end(rc, conv_bytes_u64, 8, "conv")?;
            let conv_bytes = conv_end - rc;
            if !conv_bytes.is_multiple_of(4) {
                return Err("Q4RECP01 conv truncated".into());
            }
            let conv_f32: Vec<f32> = rec[rc..conv_end]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            rc = conv_end;
            let extra_len_u64 = u64::from_le_bytes(rec[rc..rc + 8].try_into().unwrap());
            rc += 8;
            let extra_end = checked_end(rc, extra_len_u64, 0, "extra")?;
            let extra = &rec[rc..extra_end];
            rc = extra_end;
            let restored =
                self.restore_active_non_kv_state(ssm_blob, &conv_f32, mode, extra, true)?;
            // Issue #694: Restore optional trailing `Q4DF2R01` DFlash 2 KV ring if present
            // (fail-closed: missing or mismatched ring leaves `lo = restored` safe).
            if let Some(df2) = &mut self.dflash2 {
                if low_ir::ms_ckpt_read_fits_1403_ir(rc as u64, 8, rec.len() as u64) {
                    let ring_len_u64 = u64::from_le_bytes(rec[rc..rc + 8].try_into().unwrap());
                    rc += 8;
                    if let Ok(ring_end) = checked_end(rc, ring_len_u64, 0, "ring") {
                        let _ = df2.restore_cur_seq_ring(restored, &rec[rc..ring_end])?;
                    }
                }
            }
            Ok(restored)
        })();
        if low_ir::ms_slot_is_extra_1115_ir(slot as u64) {
            self.swap_slot_state(slot);
            if let Some(df2) = &mut self.dflash2 {
                let _ = df2.select_seq(0);
            }
        }
        res
    }

    /// Audits DFlash 2 ring `(ctx_end, lo)` alignment against `self.slot_pos(slot)` (`#694`).
    /// On any mismatch (e.g. cancelled chunked prefill reuse or solo prefix switch), fails closed
    /// by clamping `lo = target_pos` so stale ring slots are never referenced.
    pub fn audit_dflash2_slot_alignment(&mut self, slot: usize) -> bool {
        let target_pos = self.slot_pos(slot);
        let Some(df2) = &mut self.dflash2 else {
            return true;
        };
        if low_ir::ms_slot_is_extra_1115_ir(slot as u64) && df2.select_seq(slot).is_err() {
            return false;
        }
        let ok = df2.audit_cur_seq_alignment(target_pos);
        if low_ir::ms_slot_is_extra_1115_ir(slot as u64) {
            let _ = df2.select_seq(0);
        }
        ok
    }

    /// Returns `(ctx_end, lo)` of `slot`'s DFlash 2 KV ring if DFlash 2 is loaded (`#694`).
    pub fn dflash2_slot_ring_state(&mut self, slot: usize) -> Option<(usize, usize)> {
        let df2 = self.dflash2.as_mut()?;
        if low_ir::ms_slot_is_extra_1115_ir(slot as u64) && df2.select_seq(slot).is_err() {
            return None;
        }
        let st = df2.cur_seq_state();
        if low_ir::ms_slot_is_extra_1115_ir(slot as u64) {
            let _ = df2.select_seq(0);
        }
        Some(st)
    }

    /// Streams an evicted slot's full `[0..pos)` QSA KV + non-KV state directly from GPU to
    /// `StreamingDiskParkStore` in `<= 32 MiB` bounded staging chunks (`#846`), avoiding any
    /// multi-GiB Host-RAM snapshot materialization while emitting bit-exact `Q4KVPK01 || Q4RECP01`
    /// wire bytes (`0-ULP` identical to `park_slot_snapshot_with_buf`).
    pub fn stream_park_slot_to_disk(
        &mut self,
        slot: usize,
        mode: crate::sticky_slot::GdnRestQuantMode,
        store: &mut crate::nvme_prefix_cache::StreamingDiskParkStore,
        key: crate::sticky_slot::PromptParkKey,
        tokens: Vec<u32>,
        on_yield: impl FnMut(crate::nvme_prefix_cache::StreamingEvictProgress) -> Result<(), String>,
    ) -> Result<crate::nvme_prefix_cache::StreamingEvictReceipt, String> {
        if !low_ir::ms_slot_in_bounds_1115_ir(slot as u64, self.num_slots() as u64) {
            return Err(format!("slot {slot} out of range"));
        }
        self.ctx.bind_current()?;
        self.sync_pending_gdn_commit()?;
        self.ctx.sync_compute()?;
        if low_ir::ms_needs_canonical_ssm_parity_1115_ir(self.ssm_parity as u64) {
            self.ensure_canonical_ssm_parity()?;
        }
        if low_ir::ms_slot_is_extra_1115_ir(slot as u64) {
            if let Some(df2) = &mut self.dflash2 {
                let _ = df2.select_seq(slot);
            }
            self.swap_slot_state(slot);
        }

        enum StreamSeg {
            Host(Vec<u8>),
            Device { ptr: CUdeviceptr, len: usize },
        }
        impl StreamSeg {
            fn len(&self) -> usize {
                match self {
                    Self::Host(v) => v.len(),
                    Self::Device { len, .. } => *len,
                }
            }
        }

        let res = (|| -> Result<crate::nvme_prefix_cache::StreamingEvictReceipt, String> {
            let pos = self.pos;
            let row_bytes = low_ir::ms_kv_row_bytes_1115_ir(self.kv_mode as u64) as usize;
            let sc_row_bytes = low_ir::ms_kv_scale_row_bytes_1115_ir(self.kv_mode as u64) as usize;
            let kv_slice_bytes = pos
                .checked_mul(row_bytes)
                .ok_or_else(|| "Q4KVPK01 kv_slice_bytes overflow".to_string())?;
            let sc_slice_bytes = pos
                .checked_mul(sc_row_bytes)
                .ok_or_else(|| "Q4KVPK01 sc_slice_bytes overflow".to_string())?;
            let blk_slice_bytes = (pos >> 2)
                .checked_mul(crate::generated_spec::MS_Q4_IDX_BLOCK_BYTES_1403_SSOT)
                .ok_or_else(|| "Q4KVPK01 blk_slice_bytes overflow".to_string())?;

            let mut qsa_layers = 0usize;
            let mut scale_slices = 0usize;
            for layer in &self.layers {
                if let AttnLayerGpu::Qsa {
                    k_scales, v_scales, ..
                } = &layer.attn
                {
                    qsa_layers += 1;
                    if low_ir::ms_count_pos_1403_ir(sc_slice_bytes as u64) {
                        if k_scales.is_some() {
                            scale_slices += 1;
                        }
                        if v_scales.is_some() {
                            scale_slices += 1;
                        }
                    }
                }
            }
            let kv_exact_bytes = crate::sticky_slot::qwen4_park_kv_exact_bytes(
                pos,
                qsa_layers,
                scale_slices,
                self.kv_mode as u32,
            )
            .ok_or_else(|| "Q4KVPK01 snapshot byte size overflow".to_string())?;

            let mut segs: Vec<StreamSeg> = Vec::with_capacity(qsa_layers * 5 + 36);
            let mut kv_hdr =
                Vec::with_capacity(crate::generated_spec::MS_Q4_KVPK_HEADER_BYTES_1403_SSOT);
            kv_hdr.extend_from_slice(b"Q4KVPK01");
            kv_hdr.extend_from_slice(&(pos as u64).to_le_bytes());
            kv_hdr.extend_from_slice(&(self.kv_mode as u32).to_le_bytes());
            kv_hdr.extend_from_slice(&(qsa_layers as u32).to_le_bytes());
            segs.push(StreamSeg::Host(kv_hdr));

            for layer in &self.layers {
                if let AttnLayerGpu::Qsa {
                    k_cache,
                    v_cache,
                    k_scales,
                    v_scales,
                    idx_block_k,
                    ..
                } = &layer.attn
                {
                    if low_ir::ms_count_pos_1403_ir(kv_slice_bytes as u64) {
                        segs.push(StreamSeg::Device {
                            ptr: k_cache.ptr,
                            len: kv_slice_bytes,
                        });
                        segs.push(StreamSeg::Device {
                            ptr: v_cache.ptr,
                            len: kv_slice_bytes,
                        });
                    }
                    if low_ir::ms_count_pos_1403_ir(sc_slice_bytes as u64) {
                        if let Some(ks) = k_scales {
                            segs.push(StreamSeg::Device {
                                ptr: ks.ptr,
                                len: sc_slice_bytes,
                            });
                        }
                        if let Some(vs) = v_scales {
                            segs.push(StreamSeg::Device {
                                ptr: vs.ptr,
                                len: sc_slice_bytes,
                            });
                        }
                    }
                    if low_ir::ms_count_pos_1403_ir(blk_slice_bytes as u64) {
                        segs.push(StreamSeg::Device {
                            ptr: idx_block_k.ptr,
                            len: blk_slice_bytes,
                        });
                    }
                }
            }

            // Build `Q4RECP01` segments without allocating the 60 MiB ExactFp32 `ssm_blob`!
            let (conv_f32, extra) = self.capture_active_conv_and_extra()?;
            let df2_ring_blob = if let Some(df2) = &self.dflash2 {
                df2.snapshot_cur_seq_ring()?
            } else {
                Vec::new()
            };
            let rec_exact_bytes: usize;
            if mode == crate::sticky_slot::GdnRestQuantMode::ExactFp32 {
                let layer_bytes = mode.compressed_bytes(32 * 128, 128);
                let gdn_ptrs: Vec<CUdeviceptr> = self
                    .layers
                    .iter()
                    .filter_map(|l| match &l.attn {
                        AttnLayerGpu::Gdn { ssm_state, .. } => Some(ssm_state.ptr),
                        _ => None,
                    })
                    .collect();
                let ssm_bytes = gdn_ptrs
                    .len()
                    .checked_mul(layer_bytes)
                    .ok_or_else(|| "Q4RECP01 ssm_bytes overflow".to_string())?;
                rec_exact_bytes = crate::sticky_slot::qwen4_park_rec_exact_bytes(
                    ssm_bytes,
                    conv_f32.len(),
                    extra.len(),
                    df2_ring_blob.len(),
                )
                .ok_or_else(|| "Q4RECP01 snapshot byte size overflow".to_string())?;
                let mut rec_hdr = Vec::with_capacity(16);
                rec_hdr.extend_from_slice(b"Q4RECP01");
                rec_hdr.extend_from_slice(&(ssm_bytes as u64).to_le_bytes());
                segs.push(StreamSeg::Host(rec_hdr));
                for ptr in gdn_ptrs {
                    segs.push(StreamSeg::Device {
                        ptr,
                        len: layer_bytes,
                    });
                }
            } else {
                let (ssm_blob, _) = self.park_gdn_states_resting(mode)?;
                rec_exact_bytes = crate::sticky_slot::qwen4_park_rec_exact_bytes(
                    ssm_blob.len(),
                    conv_f32.len(),
                    extra.len(),
                    df2_ring_blob.len(),
                )
                .ok_or_else(|| "Q4RECP01 snapshot byte size overflow".to_string())?;
                let mut rec_hdr = Vec::with_capacity(16);
                rec_hdr.extend_from_slice(b"Q4RECP01");
                rec_hdr.extend_from_slice(&(ssm_blob.len() as u64).to_le_bytes());
                segs.push(StreamSeg::Host(rec_hdr));
                segs.push(StreamSeg::Host(ssm_blob));
            }

            let tail_cap = 16
                + conv_f32.len() * 4
                + extra.len()
                + if df2_ring_blob.is_empty() {
                    0
                } else {
                    8 + df2_ring_blob.len()
                };
            let mut rec_tail = Vec::with_capacity(tail_cap);
            rec_tail.extend_from_slice(&((conv_f32.len() * 4) as u64).to_le_bytes());
            for &v in &conv_f32 {
                rec_tail.extend_from_slice(&v.to_le_bytes());
            }
            rec_tail.extend_from_slice(&(extra.len() as u64).to_le_bytes());
            rec_tail.extend_from_slice(&extra);
            if !df2_ring_blob.is_empty() {
                rec_tail.extend_from_slice(&(df2_ring_blob.len() as u64).to_le_bytes());
                rec_tail.extend_from_slice(&df2_ring_blob);
            }
            segs.push(StreamSeg::Host(rec_tail));

            // Precompute prefix offsets for O(log N) chunk-slice lookups across segments.
            let mut seg_starts = Vec::with_capacity(segs.len());
            let mut cursor = 0usize;
            for seg in &segs {
                seg_starts.push(cursor);
                cursor = cursor
                    .checked_add(seg.len())
                    .ok_or_else(|| "stream_park_slot_to_disk byte offset overflow".to_string())?;
            }
            debug_assert_eq!(cursor, kv_exact_bytes + rec_exact_bytes);

            let pure_prefill_verified = !self.slot_has_decode_tokens(0);
            let api_d2h = self.ctx.api.cuMemcpyDtoH_v2;
            store.stream_park_seekable_byte_stream_with_checkpoints_and_purity(
                key,
                tokens,
                kv_exact_bytes,
                rec_exact_bytes,
                &[],
                pure_prefill_verified,
                |mut stream_off, dst| {
                    let mut dst_off = 0usize;
                    let mut seg_idx = seg_starts
                        .partition_point(|&s| s <= stream_off)
                        .saturating_sub(1);
                    while low_ir::ms_lt_u64_1403_ir(dst_off as u64, dst.len() as u64) {
                        let seg = &segs[seg_idx];
                        let seg_off = stream_off - seg_starts[seg_idx];
                        let avail = seg.len() - seg_off;
                        let take = (dst.len() - dst_off).min(avail);
                        match seg {
                            StreamSeg::Host(buf) => {
                                dst[dst_off..dst_off + take]
                                    .copy_from_slice(&buf[seg_off..seg_off + take]);
                            }
                            StreamSeg::Device { ptr, .. } => unsafe {
                                check_cu(
                                    (api_d2h)(
                                        dst[dst_off..dst_off + take].as_mut_ptr().cast(),
                                        ptr + seg_off as u64,
                                        take,
                                    ),
                                    "cuMemcpyDtoH(q4_stream_disk_park)",
                                )?;
                            },
                        }
                        dst_off += take;
                        stream_off += take;
                        if low_ir::ms_eq_u64_1403_ir((seg_off + take) as u64, seg.len() as u64) {
                            seg_idx += 1;
                        }
                    }
                    Ok(())
                },
                on_yield,
            )
        })();

        if low_ir::ms_slot_is_extra_1115_ir(slot as u64) {
            self.swap_slot_state(slot);
            if let Some(df2) = &mut self.dflash2 {
                let _ = df2.select_seq(0);
            }
        }
        res
    }

    /// Issue `#1617`: Incremental zero-D2H / zero-SHA-256 streamed disk re-park for a slot
    /// previously restored from a verified on-disk snapshot (`prov`).
    ///
    /// Consults Lean 4 `plan_incremental_repark_*_1617_ir` via `store.plan_incremental_repark_1617`:
    /// - When eligible (`imm_kv > 0`), skips GPU->Host D2H DMA and CPU SHA-256 for `[0..imm_kv)`
    ///   per QSA layer (and `[0..imm_qsa>>2)` pooled `idx_block_k`), streaming ONLY `[imm_kv..pos)`
    ///   plus the FULL mutable `Q4RECP01` recurrent tail (`GDN` + `Conv` + `extra` + `DFlash2`).
    /// - When ineligible (missing/corrupt base, cross-salt, dirty slot, truncation, KV mode
    ///   mismatch, or delta-depth compaction limit), falls back transparently to a clean full park.
    #[allow(clippy::too_many_arguments)]
    pub fn stream_park_slot_to_disk_incremental_1617(
        &mut self,
        slot: usize,
        mode: crate::sticky_slot::GdnRestQuantMode,
        store: &mut crate::nvme_prefix_cache::StreamingDiskParkStore,
        key: crate::sticky_slot::PromptParkKey,
        tokens: Vec<u32>,
        prov: Option<&crate::sticky_slot::ParkedSnapshotProvenance>,
        kv_block_tokens: usize,
        slot_clean: bool,
        on_yield: impl FnMut(crate::nvme_prefix_cache::StreamingEvictProgress) -> Result<(), String>,
    ) -> Result<crate::nvme_prefix_cache::StreamingEvictReceipt, String> {
        if !low_ir::ms_slot_in_bounds_1115_ir(slot as u64, self.num_slots() as u64) {
            return Err(format!("slot {slot} out of range"));
        }
        let target_pos = if low_ir::ms_slot_is_extra_1115_ir(slot as u64) {
            self.extra_slots[slot - 1].pos
        } else {
            self.pos
        };
        let plan = store.plan_incremental_repark_1617(
            prov,
            &key,
            target_pos,
            kv_block_tokens,
            self.kv_mode as u32,
            slot_clean,
        );
        if !plan.eligible || plan.imm_kv_tokens == 0 {
            return self.stream_park_slot_to_disk(slot, mode, store, key, tokens, on_yield);
        }

        self.ctx.bind_current()?;
        self.sync_pending_gdn_commit()?;
        self.ctx.sync_compute()?;
        if low_ir::ms_needs_canonical_ssm_parity_1115_ir(self.ssm_parity as u64) {
            self.ensure_canonical_ssm_parity()?;
        }
        if low_ir::ms_slot_is_extra_1115_ir(slot as u64) {
            if let Some(df2) = &mut self.dflash2 {
                let _ = df2.select_seq(slot);
            }
            self.swap_slot_state(slot);
        }

        enum IncStreamSeg {
            Host(Vec<u8>),
            Device { ptr: CUdeviceptr, len: usize },
        }
        impl IncStreamSeg {
            fn len(&self) -> usize {
                match self {
                    Self::Host(v) => v.len(),
                    Self::Device { len, .. } => *len,
                }
            }
        }

        let res = (|| -> Result<crate::nvme_prefix_cache::StreamingEvictReceipt, String> {
            let pos = self.pos;
            let imm_kv = plan.imm_kv_tokens;
            let imm_qsa = plan.imm_qsa_tokens;
            let row_bytes = low_ir::ms_kv_row_bytes_1115_ir(self.kv_mode as u64) as usize;
            let sc_row_bytes = low_ir::ms_kv_scale_row_bytes_1115_ir(self.kv_mode as u64) as usize;
            let idx_blk_bytes = crate::generated_spec::MS_Q4_IDX_BLOCK_BYTES_1403_SSOT;

            let imm_kv_off = imm_kv
                .checked_mul(row_bytes)
                .ok_or_else(|| "Q4KVDT01 imm_kv_off overflow".to_string())?;
            let tail_kv_bytes = pos
                .checked_sub(imm_kv)
                .and_then(|d| d.checked_mul(row_bytes))
                .ok_or_else(|| "Q4KVDT01 tail_kv_bytes overflow".to_string())?;
            let imm_sc_off = imm_kv
                .checked_mul(sc_row_bytes)
                .ok_or_else(|| "Q4KVDT01 imm_sc_off overflow".to_string())?;
            let tail_sc_bytes = pos
                .checked_sub(imm_kv)
                .and_then(|d| d.checked_mul(sc_row_bytes))
                .ok_or_else(|| "Q4KVDT01 tail_sc_bytes overflow".to_string())?;
            let imm_blk_off = (imm_qsa >> 2)
                .checked_mul(idx_blk_bytes)
                .ok_or_else(|| "Q4KVDT01 imm_blk_off overflow".to_string())?;
            let tail_blk_bytes = (pos >> 2)
                .checked_sub(imm_qsa >> 2)
                .and_then(|d| d.checked_mul(idx_blk_bytes))
                .ok_or_else(|| "Q4KVDT01 tail_blk_bytes overflow".to_string())?;

            let mut qsa_layers = 0usize;
            let mut scale_slices = 0usize;
            for layer in &self.layers {
                if let AttnLayerGpu::Qsa {
                    k_scales, v_scales, ..
                } = &layer.attn
                {
                    qsa_layers += 1;
                    if sc_row_bytes > 0 {
                        if k_scales.is_some() {
                            scale_slices += 1;
                        }
                        if v_scales.is_some() {
                            scale_slices += 1;
                        }
                    }
                }
            }
            let full_kv_exact_bytes = crate::sticky_slot::qwen4_park_kv_exact_bytes(
                pos,
                qsa_layers,
                scale_slices,
                self.kv_mode as u32,
            )
            .ok_or_else(|| "Q4KVDT01 full_kv_exact_bytes overflow".to_string())?;

            let mut segs: Vec<IncStreamSeg> = Vec::with_capacity(qsa_layers * 5 + 36);
            let mut dt_hdr =
                Vec::with_capacity(crate::generated_spec::INC_REPARK_DELTA_HEADER_BYTES_1617_SSOT);
            dt_hdr.extend_from_slice(b"Q4KVDT01");
            dt_hdr.extend_from_slice(&(plan.base_tokens as u64).to_le_bytes());
            dt_hdr.extend_from_slice(&(pos as u64).to_le_bytes());
            dt_hdr.extend_from_slice(&(imm_kv as u64).to_le_bytes());
            dt_hdr.extend_from_slice(&(imm_qsa as u64).to_le_bytes());
            dt_hdr.extend_from_slice(&(self.kv_mode as u32).to_le_bytes());
            dt_hdr.extend_from_slice(&(qsa_layers as u32).to_le_bytes());
            segs.push(IncStreamSeg::Host(dt_hdr));

            let mut delta_kv_bytes = crate::generated_spec::INC_REPARK_DELTA_HEADER_BYTES_1617_SSOT;
            for layer in &self.layers {
                if let AttnLayerGpu::Qsa {
                    k_cache,
                    v_cache,
                    k_scales,
                    v_scales,
                    idx_block_k,
                    ..
                } = &layer.attn
                {
                    if tail_kv_bytes > 0 {
                        segs.push(IncStreamSeg::Device {
                            ptr: k_cache.ptr + imm_kv_off as u64,
                            len: tail_kv_bytes,
                        });
                        segs.push(IncStreamSeg::Device {
                            ptr: v_cache.ptr + imm_kv_off as u64,
                            len: tail_kv_bytes,
                        });
                        delta_kv_bytes += tail_kv_bytes * 2;
                    }
                    if tail_sc_bytes > 0 {
                        if let Some(ks) = k_scales {
                            segs.push(IncStreamSeg::Device {
                                ptr: ks.ptr + imm_sc_off as u64,
                                len: tail_sc_bytes,
                            });
                            delta_kv_bytes += tail_sc_bytes;
                        }
                        if let Some(vs) = v_scales {
                            segs.push(IncStreamSeg::Device {
                                ptr: vs.ptr + imm_sc_off as u64,
                                len: tail_sc_bytes,
                            });
                            delta_kv_bytes += tail_sc_bytes;
                        }
                    }
                    if tail_blk_bytes > 0 {
                        segs.push(IncStreamSeg::Device {
                            ptr: idx_block_k.ptr + imm_blk_off as u64,
                            len: tail_blk_bytes,
                        });
                        delta_kv_bytes += tail_blk_bytes;
                    }
                }
            }

            // Unconditional full mutable `Q4RECP01` recurrent tail (`inc_repark_zero_stale_tail_1617`).
            let (conv_f32, extra) = self.capture_active_conv_and_extra()?;
            let df2_ring_blob = if let Some(df2) = &self.dflash2 {
                df2.snapshot_cur_seq_ring()?
            } else {
                Vec::new()
            };
            let rec_exact_bytes: usize;
            if mode == crate::sticky_slot::GdnRestQuantMode::ExactFp32 {
                let layer_bytes = mode.compressed_bytes(32 * 128, 128);
                let gdn_ptrs: Vec<CUdeviceptr> = self
                    .layers
                    .iter()
                    .filter_map(|l| match &l.attn {
                        AttnLayerGpu::Gdn { ssm_state, .. } => Some(ssm_state.ptr),
                        _ => None,
                    })
                    .collect();
                let ssm_bytes = gdn_ptrs
                    .len()
                    .checked_mul(layer_bytes)
                    .ok_or_else(|| "Q4RECP01 ssm_bytes overflow".to_string())?;
                rec_exact_bytes = crate::sticky_slot::qwen4_park_rec_exact_bytes(
                    ssm_bytes,
                    conv_f32.len(),
                    extra.len(),
                    df2_ring_blob.len(),
                )
                .ok_or_else(|| "Q4RECP01 snapshot byte size overflow".to_string())?;
                let mut rec_hdr = Vec::with_capacity(16);
                rec_hdr.extend_from_slice(b"Q4RECP01");
                rec_hdr.extend_from_slice(&(ssm_bytes as u64).to_le_bytes());
                segs.push(IncStreamSeg::Host(rec_hdr));
                for ptr in gdn_ptrs {
                    segs.push(IncStreamSeg::Device {
                        ptr,
                        len: layer_bytes,
                    });
                }
            } else {
                let (ssm_blob, _) = self.park_gdn_states_resting(mode)?;
                rec_exact_bytes = crate::sticky_slot::qwen4_park_rec_exact_bytes(
                    ssm_blob.len(),
                    conv_f32.len(),
                    extra.len(),
                    df2_ring_blob.len(),
                )
                .ok_or_else(|| "Q4RECP01 snapshot byte size overflow".to_string())?;
                let mut rec_hdr = Vec::with_capacity(16);
                rec_hdr.extend_from_slice(b"Q4RECP01");
                rec_hdr.extend_from_slice(&(ssm_blob.len() as u64).to_le_bytes());
                segs.push(IncStreamSeg::Host(rec_hdr));
                segs.push(IncStreamSeg::Host(ssm_blob));
            }
            let tail_cap = 16
                + conv_f32.len() * 4
                + extra.len()
                + if df2_ring_blob.is_empty() {
                    0
                } else {
                    8 + df2_ring_blob.len()
                };
            let mut rec_tail = Vec::with_capacity(tail_cap);
            rec_tail.extend_from_slice(&((conv_f32.len() * 4) as u64).to_le_bytes());
            for &v in &conv_f32 {
                rec_tail.extend_from_slice(&v.to_le_bytes());
            }
            rec_tail.extend_from_slice(&(extra.len() as u64).to_le_bytes());
            rec_tail.extend_from_slice(&extra);
            if !df2_ring_blob.is_empty() {
                rec_tail.extend_from_slice(&(df2_ring_blob.len() as u64).to_le_bytes());
                rec_tail.extend_from_slice(&df2_ring_blob);
            }
            segs.push(IncStreamSeg::Host(rec_tail));

            let mut seg_starts = Vec::with_capacity(segs.len());
            let mut cursor = 0usize;
            for seg in &segs {
                seg_starts.push(cursor);
                cursor = cursor
                    .checked_add(seg.len())
                    .ok_or_else(|| "incremental park offset overflow".to_string())?;
            }
            debug_assert_eq!(cursor, delta_kv_bytes + rec_exact_bytes);

            let skipped_d2h_bytes = full_kv_exact_bytes.saturating_sub(delta_kv_bytes);
            let delta_meta = crate::nvme_prefix_cache::IncrementalDeltaMeta1617 {
                base_session_id: plan.base_session_id,
                base_tokens: plan.base_tokens,
                base_payload_sha256: plan.base_payload_sha256,
                imm_kv_tokens: imm_kv,
                imm_qsa_tokens: imm_qsa,
                kv_mode: self.kv_mode as u32,
                qsa_layers,
                has_scales: scale_slices > 0,
                delta_depth: plan.next_delta_depth,
                full_kv_bytes_len: full_kv_exact_bytes,
                skipped_d2h_bytes,
            };
            let pure_prefill_verified = !self.slot_has_decode_tokens(0);
            let api_d2h = self.ctx.api.cuMemcpyDtoH_v2;
            store.stream_park_incremental_delta_1617(
                key,
                tokens,
                delta_kv_bytes,
                rec_exact_bytes,
                delta_meta,
                pure_prefill_verified,
                |mut stream_off, dst| {
                    let mut dst_off = 0usize;
                    let mut seg_idx = seg_starts
                        .partition_point(|&s| s <= stream_off)
                        .saturating_sub(1);
                    while low_ir::ms_lt_u64_1403_ir(dst_off as u64, dst.len() as u64) {
                        let seg = &segs[seg_idx];
                        let seg_off = stream_off - seg_starts[seg_idx];
                        let avail = seg.len() - seg_off;
                        let take = (dst.len() - dst_off).min(avail);
                        match seg {
                            IncStreamSeg::Host(buf) => {
                                dst[dst_off..dst_off + take]
                                    .copy_from_slice(&buf[seg_off..seg_off + take]);
                            }
                            IncStreamSeg::Device { ptr, .. } => unsafe {
                                check_cu(
                                    (api_d2h)(
                                        dst[dst_off..dst_off + take].as_mut_ptr().cast(),
                                        ptr + seg_off as u64,
                                        take,
                                    ),
                                    "cuMemcpyDtoH(q4_inc_disk_park_1617)",
                                )?;
                            },
                        }
                        dst_off += take;
                        stream_off += take;
                        if low_ir::ms_eq_u64_1403_ir((seg_off + take) as u64, seg.len() as u64) {
                            seg_idx += 1;
                        }
                    }
                    Ok(())
                },
                on_yield,
            )
        })();

        if low_ir::ms_slot_is_extra_1115_ir(slot as u64) {
            self.swap_slot_state(slot);
            if let Some(df2) = &mut self.dflash2 {
                let _ = df2.select_seq(0);
            }
        }
        res
    }
}

/// Appends `len` bytes into `dst`'s pre-reserved spare capacity by invoking `write_fn` directly on
/// the uninitialized tail pointer, advancing `dst.len()` via `set_len` **only** after `write_fn`
/// returns `Ok(())` (Issue `#746`).
///
/// Safety / fail-closed invariants:
/// - `len == 0`: skips without mutating `dst` or calling `write_fn`.
/// - Checked `dst.len().checked_add(len)` guards against `usize` overflow.
/// - Requires `dst.spare_capacity_mut().len() >= len` (no hidden reallocation).
/// - Never creates `&mut [u8]` over uninitialized bytes; passes raw `*mut u8` from `MaybeUninit<u8>`.
/// - On error (including partial writes before `write_fn` returns `Err`), `dst.len()` and existing
///   bytes `dst[..st]` remain unchanged and no uninitialized/partial tail is exposed.
pub(crate) fn append_uninit_exact_with<F>(
    dst: &mut Vec<u8>,
    len: usize,
    write_fn: F,
) -> Result<(), String>
where
    F: FnOnce(*mut u8, usize) -> Result<(), String>,
{
    if !low_ir::ms_count_pos_1403_ir(len as u64) {
        return Ok(());
    }
    let st = dst.len();
    let new_len = st
        .checked_add(len)
        .ok_or_else(|| format!("Q4KVPK01 append length overflow ({st} + {len})"))?;
    let spare = dst.spare_capacity_mut();
    if low_ir::ms_lt_u64_1403_ir(spare.len() as u64, len as u64) {
        return Err(format!(
            "Q4KVPK01 insufficient reserved capacity: need {len} B, spare {} B (len={st}, cap={})",
            spare.len(),
            dst.capacity()
        ));
    }
    let out_ptr = spare.as_mut_ptr().cast::<u8>();
    write_fn(out_ptr, len)?;
    // SAFETY: `spare.len() >= len`, `new_len == st + len <= dst.capacity()`, and `write_fn`
    // returned `Ok(())` after synchronously initializing all `len` bytes starting at `out_ptr`.
    unsafe {
        dst.set_len(new_len);
    }
    Ok(())
}

#[cfg(test)]
#[path = "multiseq_tests.rs"]
pub(crate) mod park_d2h_uninit_tests_746;
