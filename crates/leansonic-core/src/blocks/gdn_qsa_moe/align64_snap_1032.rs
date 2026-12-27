//! Issue `#1032`: Zero-extra-pass GPU-resident 64-aligned `ExactFp32` in-prefill snapshot
//! (`K_64 = ((N - 32) / 64) * 64`) and deterministic `max_b` computation for the Lean-verified
//! `can_reuse_qwen4_prefix_zero_ulp_1032_ir` guard.

use core::ffi::c_void;

use crate::cuda_ffi::{check_cu, CUdeviceptr, DeviceBuf};

use super::*;

/// Issue `#1032`: Zero-extra-pass GPU-resident 64-aligned in-prefill snapshot (`63.9 MiB` VRAM,
/// lazily allocated only when `free_vram >= 512 MiB` and `spilled_layers == 0`). Captures exact
/// `ExactFp32` GDN `ssm_state` (`30 × 2 MiB`) + GDN `conv_state` (`30 × 128 KiB`) + PLE
/// `conv_hist4` (`128 KiB`) at `K_64 = ((N - 32) / 64) * 64` during a single Turn-1 prefill pass.
pub(crate) struct Q4Align64SnapGpu {
    pub(super) ple_conv_hist4: DeviceBuf, // F32 [4, 8192]
    pub(super) gdn_conv: Vec<DeviceBuf>,  // 30 x F32 [4, 8192]
    pub(super) gdn_ssm: Vec<DeviceBuf>,   // 30 x F32 [32, 128, 128]
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Q4Align64SnapMeta {
    pub(super) slot: usize,
    pub(super) pos: usize,
    pub(super) ple_prev1: i64,
    pub(super) ple_prev2: i64,
    pub(super) df2_ctx_end: usize,
    pub(super) df2_lo: usize,
    pub(super) mtp_pos: usize,
}

impl Qwen4GpuEngine {
    /// Returns the active outer prefill chunk cap `max_b` (always a multiple of 64 when `>= 64`,
    /// used by `#1032`'s Lean-verified `can_reuse_qwen4_prefix_zero_ulp_1032_ir` guard).
    pub fn prefill_max_b(&self) -> usize {
        let base_b = if let Some(pf) = self.pf_scratch.as_ref() {
            pf.max_b
        } else {
            let (raw_free, raw_total) = self.ctx.mem_info().unwrap_or((0, 0));
            let budget_bytes = std::env::var("LEANSONIC_VRAM_BUDGET_MIB")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .map(|mib| mib.saturating_mul(1024 * 1024));
            let total_vram = budget_bytes.map_or(raw_total, |b| raw_total.min(b));
            let already_used = raw_total.saturating_sub(raw_free);
            let free_vram =
                budget_bytes.map_or(raw_free, |b| raw_free.min(b.saturating_sub(already_used)));
            let gib = 1024usize * 1024 * 1024;
            let mib = 1024usize * 1024;
            let default_b = if total_vram < 20 * gib {
                if free_vram >= 640 * mib {
                    2048
                } else if free_vram >= 380 * mib {
                    1024
                } else if free_vram >= 240 * mib {
                    512
                } else {
                    256
                }
            } else if free_vram >= 32 * gib {
                Q4_PF_MAX_B_72G
            } else if free_vram >= 28 * gib {
                Q4_PF_MAX_B
            } else if free_vram >= 16 * gib {
                8192
            } else if free_vram >= 10 * gib {
                4096
            } else if free_vram >= 6 * gib {
                2048
            } else {
                1024
            };
            std::env::var("LEANSONIC_Q4_MAX_PF_BATCH")
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .map_or(default_b, |v| v.clamp(16, default_b))
        };
        let mut b_cap = if self.loop_active() {
            base_b.min(crate::loop_adapter::q4::Q4_LOOP_PF_CHUNK_CAP)
        } else {
            base_b
        };
        let has_non_nvfp4_moe = self
            .layers
            .first()
            .is_some_and(|l| !matches!(l.moe, MoeWeightsGpu::Nvfp4 { .. }));
        if self.is_flist || has_non_nvfp4_moe {
            b_cap = b_cap.min(4096);
        }
        b_cap
    }

    /// Lazily allocates the `63.9 MiB` GPU-resident `K_64` snapshot scratch buffer (`#1032`)
    /// when `spilled_layers == 0`, `!loop_active()`, and `>= 512 MiB` VRAM is free.
    pub(super) fn ensure_align64_snap(&mut self) -> Result<bool, String> {
        if self.align64_snap.is_some() {
            return Ok(true);
        }
        if self.spilled_layers > 0 || self.loop_active() {
            return Ok(false);
        }
        let (free_vram, _) = self.ctx.mem_info().unwrap_or((0, 0));
        if free_vram < 512 * 1024 * 1024 {
            return Ok(false);
        }
        let gdn_layers = self
            .layers
            .iter()
            .filter(|l| matches!(l.attn, AttnLayerGpu::Gdn { .. }))
            .count();
        let ple_conv_hist4 = DeviceBuf::alloc_zeroed(&self.ctx, 4 * Q4_HC_D * 4)?;
        let mut gdn_conv = Vec::with_capacity(gdn_layers);
        let mut gdn_ssm = Vec::with_capacity(gdn_layers);
        for _ in 0..gdn_layers {
            gdn_conv.push(DeviceBuf::alloc_zeroed(&self.ctx, 4 * 8192 * 4)?);
            gdn_ssm.push(DeviceBuf::alloc_zeroed(&self.ctx, 32 * 128 * 128 * 4)?);
        }
        self.align64_snap = Some(Q4Align64SnapGpu {
            ple_conv_hist4,
            gdn_conv,
            gdn_ssm,
        });
        Ok(true)
    }

    /// Issue `#1057`: Returns the pending 64-aligned in-prefill snapshot position for `slot`
    /// when `save_slot_aligned64_checkpoint_with_anchor` would capture it, without performing D2H.
    #[inline]
    pub fn pending_aligned64_snap_pos(&self, slot: usize, prompt_len: usize) -> Option<usize> {
        let meta = self.align64_snap_meta?;
        if self.align64_snap.is_some()
            && meta.slot == slot
            && meta.pos >= 64
            && (meta.pos & 63) == 0
            && meta.pos < prompt_len
            && slot < self.num_slots()
        {
            Some(meta.pos)
        } else {
            None
        }
    }

    /// Issue `#1032`: Drains the zero-extra-pass GPU-resident 64-aligned `ExactFp32` snapshot
    /// captured during prefill at `K_64 = ((N - 32) / 64) * 64` into `GdnPromptEndStore`.
    /// Returns `Ok(Some(snap_pos))` when saved, or `Ok(None)` when no fresh aligned snapshot
    /// exists for `slot` (e.g., short prompt `< 512`, unchanged `K_64`, looped adapter, or 16 GB spill).
    pub fn save_slot_aligned64_checkpoint_with_anchor(
        &mut self,
        slot: usize,
        prompt: &[u32],
        store: &mut crate::sticky_slot::GdnPromptEndStore,
        is_anchor: bool,
    ) -> Result<Option<usize>, String> {
        let Some(meta) = self.align64_snap_meta else {
            return Ok(None);
        };
        if meta.slot != slot
            || meta.pos < 64
            || (meta.pos & 63) != 0
            || meta.pos >= prompt.len()
            || slot >= self.num_slots()
        {
            return Ok(None);
        }
        let Some(snap) = self.align64_snap.as_ref() else {
            return Ok(None);
        };
        self.ctx.bind_current()?;
        self.sync_pending_gdn_commit()?;
        self.ctx.sync_compute()?;

        let gdn_layers = snap.gdn_ssm.len();
        let n_rows = gdn_layers * 32 * 128;
        let cols = 128usize;
        let layer_ssm_bytes = 32 * 128 * 128 * 4;
        let mut ssm_blob = vec![0u8; gdn_layers * layer_ssm_bytes];
        for (idx, buf) in snap.gdn_ssm.iter().enumerate() {
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyDtoH_v2)(
                        ssm_blob[idx * layer_ssm_bytes..(idx + 1) * layer_ssm_bytes]
                            .as_mut_ptr()
                            .cast(),
                        buf.ptr,
                        layer_ssm_bytes,
                    ),
                    "cuMemcpyDtoH(align64_snap_ssm)",
                )?;
            }
        }
        let conv_f32_per_layer = 4 * 8192;
        let mut conv_f32 = vec![0.0f32; gdn_layers * conv_f32_per_layer];
        for (idx, buf) in snap.gdn_conv.iter().enumerate() {
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyDtoH_v2)(
                        conv_f32[idx * conv_f32_per_layer..(idx + 1) * conv_f32_per_layer]
                            .as_mut_ptr()
                            .cast(),
                        buf.ptr,
                        conv_f32_per_layer * 4,
                    ),
                    "cuMemcpyDtoH(align64_snap_conv)",
                )?;
            }
        }
        // Pack wire-compatible Q4CKPT01 extra blob (`d_hc` is overwritten by `embed_f32` on
        // prefill resume, and `idx_raw_k_ring` is never read at `meta.pos % 4 == 0`).
        let mut extra = Vec::with_capacity(256 * 1024);
        extra.extend_from_slice(b"Q4CKPT01");
        extra.extend_from_slice(&(meta.pos as u64).to_le_bytes());
        extra.extend_from_slice(&meta.ple_prev1.to_le_bytes());
        extra.extend_from_slice(&meta.ple_prev2.to_le_bytes());
        extra.extend_from_slice(&(meta.df2_ctx_end as u64).to_le_bytes());
        extra.extend_from_slice(&(meta.df2_lo as u64).to_le_bytes());
        extra.extend_from_slice(&(meta.mtp_pos as u64).to_le_bytes());
        extra.extend_from_slice(&(self.d_hc.byte_len as u64).to_le_bytes());
        extra.resize(extra.len() + self.d_hc.byte_len, 0u8);

        let ple_cnt = self.layers.iter().filter(|l| l.ple.is_some()).count() as u32;
        extra.extend_from_slice(&ple_cnt.to_le_bytes());
        for layer in &self.layers {
            if let Some(ple) = &layer.ple {
                let len = ple.conv_hist4.byte_len;
                extra.extend_from_slice(&(len as u64).to_le_bytes());
                let off = extra.len();
                extra.resize(off + len, 0u8);
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoH_v2)(
                            extra[off..off + len].as_mut_ptr().cast(),
                            snap.ple_conv_hist4.ptr,
                            len,
                        ),
                        "cuMemcpyDtoH(align64_snap_ple)",
                    )?;
                }
            }
        }
        let qsa_cnt = self
            .layers
            .iter()
            .filter(|l| matches!(l.attn, AttnLayerGpu::Qsa { .. }))
            .count() as u32;
        extra.extend_from_slice(&qsa_cnt.to_le_bytes());
        for layer in &self.layers {
            if let AttnLayerGpu::Qsa { idx_raw_k_ring, .. } = &layer.attn {
                let len = idx_raw_k_ring.byte_len;
                extra.extend_from_slice(&(len as u64).to_le_bytes());
                extra.resize(extra.len() + len, 0u8);
            }
        }

        let prefix = &prompt[..meta.pos];
        let hash = crate::sticky_slot::prefix_token_hash(prefix);
        let bucket = meta.pos / 512;
        store.save_for_slot_with_anchor(
            slot,
            bucket,
            hash,
            meta.pos,
            crate::sticky_slot::GdnRestQuantMode::ExactFp32,
            ssm_blob,
            conv_f32,
            n_rows,
            cols,
            extra,
            is_anchor,
        );
        self.align64_snap_meta = None;
        Ok(Some(meta.pos))
    }

    /// Issue `#1032`: Launches GDN WY-64 recurrence scan, optionally splitting at `snap_chunks`
    /// (`local_snap / 64`) to capture an async D2D `ExactFp32` `ssm_state` snapshot with zero
    /// extra weight reads and `0-ULP` parity.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_wy_scan_with_align64_snap(
        &self,
        use_wy_fp8: bool,
        gdn_b_flag: i32,
        n_chunks: usize,
        mut wy_u: CUdeviceptr,
        mut wy_w: CUdeviceptr,
        mut wy_qd: CUdeviceptr,
        mut wy_ket: CUdeviceptr,
        mut wy_m: CUdeviceptr,
        mut wy_gend: CUdeviceptr,
        mut ss_ptr: CUdeviceptr,
        mut pf_attn_raw: CUdeviceptr,
        snap_gdn: Option<(usize, CUdeviceptr, CUdeviceptr)>,
    ) -> Result<(), String> {
        let (scan_fn, scan_gx, scan_bx) = if use_wy_fp8 {
            (self.fns.pf_gdn_wy_scan_128cta_chunk64_fp8, 96u32, 192u32)
        } else {
            let packed =
                crate::generated_low_ir::plan_q4_gdn_wy_scan_v310_packed_ir(self.sm_count as u64);
            let gx = (packed & 0xFFFF) as u32;
            let bx = ((packed >> 16) & 0xFFFF) as u32;
            let kid = ((packed >> 32) & 0xFF) as u8;
            let f = if kid == 1 {
                self.fns.pf_gdn_wy_scan_128cta_b128
            } else {
                self.fns.pf_gdn_wy_scan_128cta_chunk64
            };
            (f, gx, bx)
        };
        let mut bb = gdn_b_flag;
        if let Some((local_snap, _, snap_ssm)) =
            snap_gdn.filter(|&(ls, _, _)| ls > 0 && (ls & 63) == 0 && ls / 64 < n_chunks)
        {
            let snap_chunks = local_snap / 64;
            let rem_chunks = n_chunks - snap_chunks;
            let mut nc1 = snap_chunks as i32;
            let mut a_scan1: [*mut c_void; 10] = [
                (&mut wy_u as *mut CUdeviceptr).cast(),
                (&mut wy_w as *mut CUdeviceptr).cast(),
                (&mut wy_qd as *mut CUdeviceptr).cast(),
                (&mut wy_ket as *mut CUdeviceptr).cast(),
                (&mut wy_m as *mut CUdeviceptr).cast(),
                (&mut wy_gend as *mut CUdeviceptr).cast(),
                (&mut bb as *mut i32).cast(),
                (&mut nc1 as *mut i32).cast(),
                (&mut ss_ptr as *mut CUdeviceptr).cast(),
                (&mut pf_attn_raw as *mut CUdeviceptr).cast(),
            ];
            self.launch_pdl(scan_fn, scan_gx, 1, scan_bx, &mut a_scan1)?;
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                        snap_ssm,
                        ss_ptr,
                        32 * 128 * 128 * 4,
                        self.ctx.compute_stream,
                    ),
                    "DtoD(align64_snap_gdn_ssm)",
                )?;
            }
            let off_u = (snap_chunks * 32 * 4096 * 4) as u64;
            let off_f8 = if use_wy_fp8 {
                (snap_chunks * 32 * 2048 * 4) as u64
            } else {
                off_u
            };
            let off_m = if use_wy_fp8 {
                (snap_chunks * 32 * 1024 * 4) as u64
            } else {
                (snap_chunks * 32 * 2048 * 4) as u64
            };
            let off_g = (snap_chunks * 32 * 4) as u64;
            let mut wy_u2 = wy_u + off_u;
            let mut wy_w2 = wy_w + off_f8;
            let mut wy_qd2 = wy_qd + off_f8;
            let mut wy_ket2 = wy_ket + off_f8;
            let mut wy_m2 = wy_m + off_m;
            let mut wy_gend2 = wy_gend + off_g;
            let mut bb_part2 = gdn_b_flag | ((snap_chunks as i32) << 18);
            let mut nc2 = rem_chunks as i32;
            let mut a_scan2: [*mut c_void; 10] = [
                (&mut wy_u2 as *mut CUdeviceptr).cast(),
                (&mut wy_w2 as *mut CUdeviceptr).cast(),
                (&mut wy_qd2 as *mut CUdeviceptr).cast(),
                (&mut wy_ket2 as *mut CUdeviceptr).cast(),
                (&mut wy_m2 as *mut CUdeviceptr).cast(),
                (&mut wy_gend2 as *mut CUdeviceptr).cast(),
                (&mut bb_part2 as *mut i32).cast(),
                (&mut nc2 as *mut i32).cast(),
                (&mut ss_ptr as *mut CUdeviceptr).cast(),
                (&mut pf_attn_raw as *mut CUdeviceptr).cast(),
            ];
            self.launch_pdl(scan_fn, scan_gx, 1, scan_bx, &mut a_scan2)
        } else {
            let mut nc = n_chunks as i32;
            let mut a_scan: [*mut c_void; 10] = [
                (&mut wy_u as *mut CUdeviceptr).cast(),
                (&mut wy_w as *mut CUdeviceptr).cast(),
                (&mut wy_qd as *mut CUdeviceptr).cast(),
                (&mut wy_ket as *mut CUdeviceptr).cast(),
                (&mut wy_m as *mut CUdeviceptr).cast(),
                (&mut wy_gend as *mut CUdeviceptr).cast(),
                (&mut bb as *mut i32).cast(),
                (&mut nc as *mut i32).cast(),
                (&mut ss_ptr as *mut CUdeviceptr).cast(),
                (&mut pf_attn_raw as *mut CUdeviceptr).cast(),
            ];
            self.launch_pdl(scan_fn, scan_gx, 1, scan_bx, &mut a_scan)
        }
    }

    /// Issue `#1085`: Returns `true` when QSA KV slots use CUDA VMM Copy-on-Write lazy physical
    /// granules (`LEANSONIC_VMM_COW_KV != 0`), or `false` when all slot KV buffers are statically
    /// pre-allocated.
    #[inline]
    pub fn vmm_cow_enabled(&self) -> bool {
        self.layers
            .iter()
            .any(|l| matches!(&l.attn, AttnLayerGpu::Qsa { k_cache, .. } if k_cache.is_vmm_cow()))
            || self
                .extra_slots
                .iter()
                .any(|s| s.qsa_k.iter().any(|b| b.is_vmm_cow()))
    }

    /// Issue `#1097`: Exact byte length that [`Self::stream_park_slot_to_disk`] will write for
    /// `slot` under `mode` (`kv_exact_bytes + rec_exact_bytes`, `0 B` GPU allocation, zero D2H).
    /// Returns `None` if `slot` is out of range, `dflash2` is attached (dynamic ring length), or
    /// any size calculation overflows.
    pub fn exact_stream_park_bytes(
        &self,
        slot: usize,
        mode: crate::sticky_slot::GdnRestQuantMode,
    ) -> Option<usize> {
        if slot >= self.num_slots() || self.dflash2.is_some() {
            return None;
        }
        let pos = self.slot_pos(slot);
        let sc_row_bytes = match self.kv_mode {
            2 => 2 * 8 * 2,
            1 => 4,
            _ => 0,
        };
        let sc_slice_bytes = pos.checked_mul(sc_row_bytes)?;
        let mut qsa_layers = 0usize;
        let mut scale_slices = 0usize;
        let mut gdn_layers = 0usize;
        let mut total_conv_f32 = 0usize;
        let mut ple_extra_bytes = 0usize;
        let mut qsa_ring_extra_bytes = 0usize;
        for layer in &self.layers {
            match &layer.attn {
                AttnLayerGpu::Qsa {
                    k_scales,
                    v_scales,
                    idx_raw_k_ring,
                    ..
                } => {
                    qsa_layers += 1;
                    if sc_slice_bytes > 0 {
                        if k_scales.is_some() {
                            scale_slices += 1;
                        }
                        if v_scales.is_some() {
                            scale_slices += 1;
                        }
                    }
                    qsa_ring_extra_bytes = qsa_ring_extra_bytes
                        .checked_add(8)?
                        .checked_add(idx_raw_k_ring.byte_len)?;
                }
                AttnLayerGpu::Gdn { conv_state, .. } => {
                    gdn_layers += 1;
                    total_conv_f32 = total_conv_f32.checked_add(conv_state.byte_len / 4)?;
                }
            }
            if let Some(ple) = &layer.ple {
                ple_extra_bytes = ple_extra_bytes
                    .checked_add(8)?
                    .checked_add(ple.conv_hist4.byte_len)?;
            }
        }
        let kv_exact_bytes = crate::sticky_slot::qwen4_park_kv_exact_bytes(
            pos,
            qsa_layers,
            scale_slices,
            self.kv_mode as u32,
        )?;
        let layer_ssm_bytes = mode.compressed_bytes(32 * 128, 128);
        let ssm_bytes = gdn_layers.checked_mul(layer_ssm_bytes)?;
        // `Q4CKPT01` header (8) + 6*u64 (48) + hc_len(8) + d_hc + ple_cnt(4) + ple + qsa_cnt(4) + qsa_ring
        let extra_len = 8usize
            .checked_add(6 * 8)?
            .checked_add(8)?
            .checked_add(self.d_hc.byte_len)?
            .checked_add(4)?
            .checked_add(ple_extra_bytes)?
            .checked_add(4)?
            .checked_add(qsa_ring_extra_bytes)?;
        let rec_exact_bytes = crate::sticky_slot::qwen4_park_rec_exact_bytes(
            ssm_bytes,
            total_conv_f32,
            extra_len,
            0,
        )?;
        kv_exact_bytes.checked_add(rec_exact_bytes)
    }
}
