//! `SwaGqaDenseNvfp4Engine` slot state snapshots/restores and NVFP4 kernel launch helpers.

use super::*;

impl SwaGqaDenseNvfp4Engine {
    pub fn reset(&mut self) {
        let _ = self.ctx.bind_current();
        self.deactivate_basin_stage_reuse();
        self.pos = 0;
        self.full_pos = 0;
        self.written_high_water = 0;
        self.recent_tokens.clear();
        self.turn_committed_count_1675 = 0;
        self.last_pattern_skip_cycles = 0;
        self.last_decimal_series_skip_cycles_1675 = 0;
        self.last_hybrid_ext_cycles = 0;
        self.last_verify_lm_head_calls = 0;
        if let Some(p0) = self.slot_pos.first_mut() {
            *p0 = 0;
        }
        if let Some(fp0) = self.slot_full_pos.first_mut() {
            *fp0 = 0;
        }
        if let Some(bs) = self.basin_slots.first_mut() {
            for s in bs {
                s.reset();
            }
        }
        if let Some(ref mut df2) = self.df2 {
            df2.reset();
        }
        self.solo_adaptive.reset_prompt_calibration();
        self.recent_tokens.clear();
        self.turn_committed_count_1675 = 0;
    }

    pub fn max_slots(&self) -> usize {
        self.max_slots
    }

    /// Returns `true` iff `close_len` forced reasoning-budget close tokens fit within
    /// `max_ctx`, `max_new` (leaving room for at least 1 resumed token), and BasinKV
    /// `gpu_full_cap` for `slot` (`#1405`, Lean 4 SSOT `mg_budget_close_fits_bounds_1405_ir`).
    pub fn can_inject_budget_close_slot(
        &self,
        slot: usize,
        emitted: usize,
        max_new: usize,
        close_len: usize,
    ) -> bool {
        if !mg_slot_in_bounds_1236_ir(slot as u64, self.slot_pos.len() as u64) {
            return false;
        }
        let cur_pos = self.slot_pos[slot] as u64;
        let basin_full_pos = self.slot_full_pos.get(slot).copied().unwrap_or(0) as u64;
        crate::generated_low_ir::mg_budget_close_fits_bounds_1405_ir(
            cur_pos,
            self.max_ctx as u64,
            emitted as u64,
            max_new as u64,
            close_len as u64,
            self.basin_cfg.is_some(),
            basin_full_pos,
            self.gpu_full_cap as u64,
        )
    }

    pub fn reset_slot(&mut self, slot: usize) {
        let _ = self.ctx.bind_current();
        if slot == 0 {
            self.deactivate_basin_stage_reuse();
        }
        if mg_slot_in_bounds_1236_ir(slot as u64, self.slot_pos.len() as u64) {
            self.slot_pos[slot] = 0;
        }
        if mg_slot_in_bounds_1236_ir(slot as u64, self.slot_full_pos.len() as u64) {
            self.slot_full_pos[slot] = 0;
        }
        if let Some(bs) = self.basin_slots.get_mut(slot) {
            for s in bs {
                s.reset();
            }
        }
        if let Some(ref mut df2) = self.df2 {
            df2.reset_slot(slot);
        }
        if slot == 0 {
            self.pos = 0;
            self.full_pos = 0;
            self.written_high_water = 0;
            self.solo_adaptive.reset_prompt_calibration();
        }
    }

    /// Rewinds slot KV and DFlash-2 positions by `n_drop` tokens (`#1275` mid-block reasoning-budget cut).
    pub fn rollback_slot(&mut self, slot: usize, n_drop: usize) {
        if n_drop == 0 {
            return;
        }
        if mg_slot_in_bounds_1236_ir(slot as u64, self.slot_pos.len() as u64) {
            self.slot_pos[slot] = self.slot_pos[slot].saturating_sub(n_drop);
        }
        if mg_slot_in_bounds_1236_ir(slot as u64, self.slot_full_pos.len() as u64) {
            self.slot_full_pos[slot] = self.slot_full_pos[slot].saturating_sub(n_drop);
        }
        if let Some(ref mut df2) = self.df2 {
            df2.rollback_slot(slot, n_drop);
        }
        if slot == 0 {
            self.pos = self.slot_pos[0];
            self.full_pos = self.slot_full_pos[0];
            let keep = self.recent_tokens.len().saturating_sub(n_drop);
            self.recent_tokens.truncate(keep);
            self.turn_committed_count_1675 = self.turn_committed_count_1675.saturating_sub(n_drop);
        }
    }

    /// Allocates contiguous multi-slot KV caches for `max_slots` (`1..=16`) concurrent requests.
    pub fn init_slots(&mut self, max_slots: usize) -> Result<(), String> {
        let _ = self.ctx.bind_current();
        self.deactivate_basin_stage_reuse();
        let n = mg_batch_max_slots_1236_ir(max_slots as u64) as usize;
        if n == self.max_slots && (n == 1 || self.batch_logits_buf.is_some()) {
            for p in &mut self.slot_pos {
                *p = 0;
            }
            for p in &mut self.slot_full_pos {
                *p = 0;
            }
            self.pos = 0;
            self.full_pos = 0;
            return Ok(());
        }
        self.decode_graph = None;
        self.verify_graphs = [None, None, None, None, None, None];
        self.batch_graphs.clear();
        let full_kv_bytes = n * self.gpu_full_cap * MG_KV_DIM * 2;
        let swa_kv_bytes = n * self.swa_ring_cap * MG_KV_DIM * 2;
        self.full_k.clear();
        self.full_v.clear();
        for _ in 0..MG_FULL_LAYERS {
            self.full_k
                .push(DeviceBuf::alloc_zeroed(&self.ctx, full_kv_bytes)?);
            self.full_v
                .push(DeviceBuf::alloc_zeroed(&self.ctx, full_kv_bytes)?);
        }
        self.swa_k.clear();
        self.swa_v.clear();
        for _ in 0..MG_SWA_LAYERS {
            self.swa_k
                .push(DeviceBuf::alloc_zeroed(&self.ctx, swa_kv_bytes)?);
            self.swa_v
                .push(DeviceBuf::alloc_zeroed(&self.ctx, swa_kv_bytes)?);
        }
        self.batch_logits_buf = if mg_is_batched_mode_1236_ir(n as u64) {
            let logits_rows = (n * DF2_BLOCK).min(MG_DF2_BATCH_LOGITS_CAP_SSOT);
            Some(DeviceBuf::alloc_zeroed(
                &self.ctx,
                logits_rows * MG_VOCAB * 4,
            )?)
        } else {
            None
        };
        if let Some(ref mut df2) = self.df2 {
            df2.init_slots(&self.ctx, n)?;
        }
        self.max_slots = n;
        self.slot_pos = vec![0; n];
        self.slot_full_pos = vec![0; n];
        if let Some(cfg) = self.basin_cfg {
            self.basin_slots = (0..n)
                .map(|_| {
                    (0..MG_FULL_LAYERS)
                        .map(|_| {
                            crate::basin_kv::BasinKvHostSlot::new(cfg, MG_KV_HEADS, MG_HEAD_DIM, 0)
                        })
                        .collect::<Vec<_>>()
                })
                .collect();
        }
        self.pos = 0;
        self.full_pos = 0;
        self.written_high_water = 0;
        eprintln!(
            "[muse-glimmer] initialized {n} concurrent KV slots (kv={:.2} GiB, max_ctx={}, gpu_full_cap={})",
            (MG_FULL_LAYERS * 2 * full_kv_bytes + MG_SWA_LAYERS * 2 * swa_kv_bytes) as f64
                / (1024.0 * 1024.0 * 1024.0),
            self.max_ctx,
            self.gpu_full_cap
        );
        Ok(())
    }

    pub fn pos(&self) -> usize {
        self.pos
    }

    pub fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    pub fn chunk_cap(&self) -> usize {
        self.chunk_cap
    }

    pub fn written_high_water(&self) -> usize {
        self.written_high_water
    }

    pub fn gpu_full_cap(&self) -> usize {
        self.gpu_full_cap
    }

    pub fn swa_ring_cap(&self) -> usize {
        self.swa_ring_cap
    }

    pub fn df2_ctx_len(&self) -> usize {
        self.df2.as_ref().map_or(0, |d| d.ctx_len())
    }

    /// Issue `#1548`: Exclusive monotonic high-water write position on slot-0 DFlash-2 SWA ring.
    pub fn df2_written_high_water(&self) -> usize {
        self.df2
            .as_ref()
            .map_or(0, |d| d.written_high_water_slot0())
    }

    pub fn basin_enabled(&self) -> bool {
        self.basin_cfg.is_some()
    }

    /// Restores slot-0 logical KV & DFlash-2 cursor to a Lean-verified reusable prefix `prefix_len` (`#1278`).
    /// Preserves `written_high_water` monotonically so subsequent turns remain conservatively ring-safe.
    pub fn restore_prefix_pos_slot0(&mut self, prefix_len: usize) {
        let _ = self.ctx.bind_current();
        self.pos = prefix_len;
        self.full_pos = prefix_len;
        if let Some(p0) = self.slot_pos.first_mut() {
            *p0 = prefix_len;
        }
        if let Some(fp0) = self.slot_full_pos.first_mut() {
            *fp0 = prefix_len;
        }
        if let Some(ref mut df2) = self.df2 {
            df2.set_ctx_len_slot0(prefix_len);
        }
        self.solo_adaptive.reset_prompt_calibration();
        self.recent_tokens.clear();
        self.turn_committed_count_1675 = 0;
    }

    /// Issue `#1425`: Capture complete slot-0 BF16 KV state (13 Global layers `[0..pos)` +
    /// 39 SWA rings `[0..min(pos, swa_ring_cap))` + optional 5-layer DFlash-2 KV ring) into
    /// Host RAM with optional `0-ULP` lossless `ExpPack` compression (`+0 B` VRAM).
    pub fn snapshot_slot0_state(
        &self,
        use_exppack: bool,
    ) -> Result<MuseGlimmerParkedState, String> {
        if self.basin_cfg.is_some() {
            return Err("snapshot_slot0_state unsupported when BasinKV is active".to_string());
        }
        let _ = self.ctx.bind_current();
        self.ctx.sync_compute()?;
        let pos = self.pos.min(self.gpu_full_cap);
        let full_plane_bytes = pos * MG_KV_DIM * 2;
        let swa_rows = self.written_high_water.max(pos).min(self.swa_ring_cap);
        let swa_plane_bytes = swa_rows * MG_KV_DIM * 2;
        let (df2_ctx_len, df2_active_rows, df2_raw) = if let Some(ref df2) = self.df2 {
            let (cl, ar, buf) = df2.snapshot_slot0_kv_raw()?;
            (Some(cl), ar, buf)
        } else {
            (None, 0, Vec::new())
        };
        let target_full_bytes = MG_FULL_LAYERS * 2 * full_plane_bytes;
        let target_swa_bytes = MG_SWA_LAYERS * 2 * swa_plane_bytes;
        let raw_bytes = target_full_bytes + target_swa_bytes + df2_raw.len();
        let mut raw = vec![0u8; raw_bytes];
        let mut off = 0usize;
        if full_plane_bytes > 0 {
            for l in 0..MG_FULL_LAYERS {
                self.full_k[l].copy_to_host_bytes(&mut raw[off..off + full_plane_bytes])?;
                off += full_plane_bytes;
                self.full_v[l].copy_to_host_bytes(&mut raw[off..off + full_plane_bytes])?;
                off += full_plane_bytes;
            }
        }
        if swa_plane_bytes > 0 {
            for l in 0..MG_SWA_LAYERS {
                self.swa_k[l].copy_to_host_bytes(&mut raw[off..off + swa_plane_bytes])?;
                off += swa_plane_bytes;
                self.swa_v[l].copy_to_host_bytes(&mut raw[off..off + swa_plane_bytes])?;
                off += swa_plane_bytes;
            }
        }
        if !df2_raw.is_empty() {
            raw[off..off + df2_raw.len()].copy_from_slice(&df2_raw);
        }
        let kv_payload = if use_exppack {
            crate::exppack::exppack_compress_bf16_bytes(&raw)?
        } else {
            raw
        };
        let stored_bytes = kv_payload.len();
        Ok(MuseGlimmerParkedState {
            pos,
            full_pos: self.full_pos.min(self.gpu_full_cap),
            written_high_water: self.written_high_water,
            swa_rows,
            df2_ctx_len,
            df2_active_rows,
            pure_prefill: pos > 0 && pos == self.written_high_water,
            compressed: use_exppack,
            raw_kv_bytes: raw_bytes,
            stored_bytes,
            kv_payload,
        })
    }

    /// Issue `#1582` (`TensorFold#12252`): Pure-prefill-validated slot-0 snapshot governed by
    /// Lean 4 `mg_pure_prefill_park_safe_1582_ir`.
    ///
    /// Guarantees `snap.pos == expected_prompt_len` and `snap.pure_prefill == true` by rejecting
    /// post-decode snapshots whenever SWA or DFlash-2 rings have wrapped past `expected_prompt_len`,
    /// while cleanly slicing pure-prefill prefix rows `[0..expected_prompt_len)` when the rings
    /// remained unwrapped.
    /// Issue `#1651`: Zero-allocation, zero-sync conservative upper-bound estimate (in Host RAM
    /// bytes) of `snapshot_slot0_state_pure_prefill(expected_prompt_len, _)`, used by
    /// `park_with_pinned_budget_fits_1651_ir` to reject oversized parks BEFORE allocating host buffers.
    pub fn estimate_slot0_snapshot_bytes(&self, expected_prompt_len: usize) -> usize {
        if !crate::generated_low_ir::swa_slot0_snap_eligible_1650_ir(
            self.basin_cfg.is_some(),
            expected_prompt_len as u64,
        ) {
            return 0;
        }
        let pos = expected_prompt_len.min(self.gpu_full_cap);
        let full_plane_bytes = pos.saturating_mul(MG_KV_DIM * 2);
        let swa_rows = pos.min(self.swa_ring_cap);
        let swa_plane_bytes = swa_rows.saturating_mul(MG_KV_DIM * 2);
        let target_full_bytes = MG_FULL_LAYERS
            .saturating_mul(2)
            .saturating_mul(full_plane_bytes);
        let target_swa_bytes = MG_SWA_LAYERS
            .saturating_mul(2)
            .saturating_mul(swa_plane_bytes);
        let df2_bytes = if self.df2.is_some() {
            let active_rows = pos.min(dflash2_nvfp4::DF2_SWA_RING);
            dflash2_nvfp4::DF2_LAYERS
                .saturating_mul(2)
                .saturating_mul(active_rows.saturating_mul(dflash2_nvfp4::DF2_KV_DIM * 2))
        } else {
            0
        };
        target_full_bytes
            .saturating_add(target_swa_bytes)
            .saturating_add(df2_bytes)
    }

    pub fn snapshot_slot0_state_pure_prefill(
        &self,
        expected_prompt_len: usize,
        use_exppack: bool,
    ) -> Result<MuseGlimmerParkedState, String> {
        if self.basin_cfg.is_some() {
            return Err(
                "snapshot_slot0_state_pure_prefill unsupported when BasinKV is active".to_string(),
            );
        }
        let has_df2 = self.df2.is_some();
        let df2_hw = self.df2_written_high_water();
        if expected_prompt_len > self.gpu_full_cap
            || !crate::generated_low_ir::mg_pure_prefill_park_safe_1582_ir(
                expected_prompt_len as u64,
                self.pos as u64,
                self.written_high_water as u64,
                self.swa_ring_cap as u64,
                df2_hw as u64,
                dflash2_nvfp4::DF2_SWA_RING as u64,
                has_df2,
            )
        {
            return Err(format!(
                "snapshot_slot0_state_pure_prefill: fail-closed (prompt_len={expected_prompt_len}, pos={}, hw={}, swa_cap={}, df2_hw={df2_hw})",
                self.pos, self.written_high_water, self.swa_ring_cap
            ));
        }
        let _ = self.ctx.bind_current();
        self.ctx.sync_compute()?;
        let pos = expected_prompt_len;
        let full_plane_bytes = pos * MG_KV_DIM * 2;
        let swa_rows = pos.min(self.swa_ring_cap);
        let swa_plane_bytes = swa_rows * MG_KV_DIM * 2;
        let (df2_ctx_len, df2_active_rows, df2_raw) = if let Some(ref df2) = self.df2 {
            let (cl, ar, buf) = df2.snapshot_slot0_kv_raw_at_pos(pos)?;
            (Some(cl), ar, buf)
        } else {
            (None, 0, Vec::new())
        };
        let target_full_bytes = MG_FULL_LAYERS * 2 * full_plane_bytes;
        let target_swa_bytes = MG_SWA_LAYERS * 2 * swa_plane_bytes;
        let raw_bytes = target_full_bytes + target_swa_bytes + df2_raw.len();
        let mut raw = vec![0u8; raw_bytes];
        let mut off = 0usize;
        if full_plane_bytes > 0 {
            for l in 0..MG_FULL_LAYERS {
                self.full_k[l].copy_to_host_bytes(&mut raw[off..off + full_plane_bytes])?;
                off += full_plane_bytes;
                self.full_v[l].copy_to_host_bytes(&mut raw[off..off + full_plane_bytes])?;
                off += full_plane_bytes;
            }
        }
        if swa_plane_bytes > 0 {
            for l in 0..MG_SWA_LAYERS {
                self.swa_k[l].copy_to_host_bytes(&mut raw[off..off + swa_plane_bytes])?;
                off += swa_plane_bytes;
                self.swa_v[l].copy_to_host_bytes(&mut raw[off..off + swa_plane_bytes])?;
                off += swa_plane_bytes;
            }
        }
        if !df2_raw.is_empty() {
            raw[off..off + df2_raw.len()].copy_from_slice(&df2_raw);
        }
        let kv_payload = if use_exppack {
            crate::exppack::exppack_compress_bf16_bytes(&raw)?
        } else {
            raw
        };
        let stored_bytes = kv_payload.len();
        Ok(MuseGlimmerParkedState {
            pos,
            full_pos: pos,
            written_high_water: pos,
            swa_rows,
            df2_ctx_len,
            df2_active_rows,
            pure_prefill: true,
            compressed: use_exppack,
            raw_kv_bytes: raw_bytes,
            stored_bytes,
            kv_payload,
        })
    }

    /// Issue `#1582`: Fail-closed pure-prefill restore enforcing Lean 4
    /// `park_snapshot_pos_invariant_1582_ir(expected_prompt_len, snap.pos, snap.pure_prefill)`.
    pub fn restore_slot0_state_checked(
        &mut self,
        snap: &MuseGlimmerParkedState,
        expected_prompt_len: usize,
    ) -> Result<(), String> {
        if !crate::generated_low_ir::park_snapshot_pos_invariant_1582_ir(
            expected_prompt_len as u64,
            snap.pos as u64,
            snap.pure_prefill,
        ) {
            return Err(format!(
                "restore_slot0_state_checked: fail-closed provenance mismatch (expected_prompt_len={expected_prompt_len}, snap.pos={}, pure_prefill={})",
                snap.pos, snap.pure_prefill
            ));
        }
        self.restore_slot0_state(snap)
    }

    /// Issue `#1425`: Restore a `MuseGlimmerParkedState` (decompressing `ExpPack` with fail-closed
    /// bounds/checksum verification if compressed) into live GPU slot-0 with `100% 0-ULP` fidelity.
    pub fn restore_slot0_state(&mut self, snap: &MuseGlimmerParkedState) -> Result<(), String> {
        if self.basin_cfg.is_some() {
            return Err("restore_slot0_state unsupported when BasinKV is active".to_string());
        }
        if snap.pos > self.gpu_full_cap || snap.swa_rows > self.swa_ring_cap {
            return Err("restore_slot0_state: snapshot exceeds engine capacity".to_string());
        }
        if snap.df2_ctx_len.is_some() != self.df2.is_some() {
            return Err("restore_slot0_state: DFlash-2 presence mismatch".to_string());
        }
        let raw_owned: Vec<u8>;
        let raw: &[u8] = if snap.compressed {
            raw_owned = crate::exppack::exppack_decompress_bf16_bytes(&snap.kv_payload)?;
            &raw_owned
        } else {
            &snap.kv_payload
        };
        let full_plane_bytes = snap.pos * MG_KV_DIM * 2;
        let swa_plane_bytes = snap.swa_rows * MG_KV_DIM * 2;
        let df2_bytes = if snap.df2_ctx_len.is_some() {
            dflash2_nvfp4::DF2_LAYERS * 2 * snap.df2_active_rows * dflash2_nvfp4::DF2_KV_DIM * 2
        } else {
            0
        };
        let expected_raw =
            MG_FULL_LAYERS * 2 * full_plane_bytes + MG_SWA_LAYERS * 2 * swa_plane_bytes + df2_bytes;
        if raw.len() != expected_raw || raw.len() != snap.raw_kv_bytes {
            return Err(format!(
                "restore_slot0_state: decoded bytes {} != expected {expected_raw}",
                raw.len()
            ));
        }
        let _ = self.ctx.bind_current();
        let mut off = 0usize;
        if full_plane_bytes > 0 {
            for l in 0..MG_FULL_LAYERS {
                self.full_k[l].copy_from_host_bytes_fenced(&raw[off..off + full_plane_bytes])?;
                off += full_plane_bytes;
                self.full_v[l].copy_from_host_bytes_fenced(&raw[off..off + full_plane_bytes])?;
                off += full_plane_bytes;
            }
        }
        if swa_plane_bytes > 0 {
            for l in 0..MG_SWA_LAYERS {
                self.swa_k[l].copy_from_host_bytes_fenced(&raw[off..off + swa_plane_bytes])?;
                off += swa_plane_bytes;
                self.swa_v[l].copy_from_host_bytes_fenced(&raw[off..off + swa_plane_bytes])?;
                off += swa_plane_bytes;
            }
        }
        if let (Some(ref mut df2), Some(cl)) = (&mut self.df2, snap.df2_ctx_len) {
            df2.restore_slot0_kv_raw(cl, snap.df2_active_rows, &raw[off..off + df2_bytes])?;
        }
        self.pos = snap.pos;
        self.full_pos = snap.full_pos;
        self.written_high_water = snap.written_high_water;
        if let Some(p0) = self.slot_pos.first_mut() {
            *p0 = snap.pos;
        }
        if let Some(fp0) = self.slot_full_pos.first_mut() {
            *fp0 = snap.full_pos;
        }
        self.solo_adaptive.reset_prompt_calibration();
        self.recent_tokens.clear();
        self.turn_committed_count_1675 = 0;
        self.ctx.sync_compute()
    }

    /// Issue `#1522`: Capture ONLY the 39 SWA layers' active ring window (`win_rows <= 2,176`,
    /// `82.88 MiB` raw, `0 B` Global KV copied, `+0 B` GPU VRAM) + optional 5-layer DFlash-2 KV ring
    /// right after prefill (before decode wraps the SWA ring).
    pub fn snapshot_slot0_swa_only(
        &self,
        prompt_ids: Vec<u32>,
        use_exppack: bool,
    ) -> Result<MuseGlimmerSwaCheckpoint, String> {
        self.snapshot_slot0_swa_with_parent_1549(prompt_ids, use_exppack, None, false)
    }

    /// Issue `#1549`: Capture slot-0 SWA (+ optional DF2) checkpoint with 64-row immutable host
    /// block sharing (`enable_block_share`):
    /// - When `parent_sel` was restored cleanly at `P >= 2,176` (`64 | P`) and the new prompt
    ///   appends `d ∈ {64, 128, 192, 256}` aligned rows (`mg_swa_block_share_eligible_1549_ir`),
    ///   D2H-transfers and compresses ONLY `[P, P + d)` (`3,866,624 B` for `d = 64`, `-97.03%`)
    ///   and shares `[P + d - w, P)` directly via `Arc<Vec<u8>>` with zero parent-object chain.
    /// - When `enable_block_share` is true on a 64-aligned full save (`P >= 2,176`, `64 | P`,
    ///   `win_rows == 2,176`, DF2 aligned if enabled), partitions the full save into `34` target
    ///   and `33` DF2 64-row blocks compressed in ONE flat parallel batch so future children share.
    /// - Otherwise falls back to monolithic `#1522` full save.
    pub fn snapshot_slot0_swa_with_parent_1549(
        &self,
        prompt_ids: Vec<u32>,
        use_exppack: bool,
        parent_sel: Option<&SwaMatchSelection>,
        enable_block_share: bool,
    ) -> Result<MuseGlimmerSwaCheckpoint, String> {
        if self.basin_cfg.is_some() {
            return Err("snapshot_slot0_swa_only unsupported when BasinKV is active".to_string());
        }
        let snap_pos = self.pos;
        if snap_pos < MG_SWA_WINDOW || snap_pos > self.gpu_full_cap || prompt_ids.len() != snap_pos
        {
            return Err(format!(
                "snapshot_slot0_swa_only: invalid snap_pos={snap_pos} (prompt={}, full_cap={})",
                prompt_ids.len(),
                self.gpu_full_cap
            ));
        }
        let win_rows = MuseGlimmerSwaCheckpoint::compute_win_rows(snap_pos, self.swa_ring_cap);
        let row_bytes = MG_KV_DIM * 2;
        const BLK_ROWS: usize = crate::generated_spec::MG_SWA_BLK_ROWS_1581_SSOT;
        const TGT_WIN: usize = crate::generated_spec::MG_SWA_TGT_WIN_1581_SSOT;
        const TGT_BLKS: usize = crate::generated_spec::MG_SWA_TGT_BLKS_1581_SSOT;
        const DF2_WIN: usize = crate::generated_spec::MG_SWA_DF2_WIN_1581_SSOT;
        const DF2_BLKS: usize = crate::generated_spec::MG_SWA_DF2_BLKS_1581_SSOT;
        let df2_row_bytes = dflash2_nvfp4::DF2_KV_DIM * 2;
        let tgt_blk_raw_bytes = MG_SWA_LAYERS * 2 * BLK_ROWS * row_bytes;
        let df2_blk_raw_bytes = dflash2_nvfp4::DF2_LAYERS * 2 * BLK_ROWS * df2_row_bytes;

        // ---- Fast Path A (`#1549`): Incremental 64-row post-branch share with restored parent ----
        if enable_block_share {
            if let Some(sel) = parent_sel {
                let parent = &sel.ckpt;
                let (p_tgt_blks, p_df2_blks) = parent.block_counts();
                let append_len = snap_pos.saturating_sub(parent.snap_pos);
                let new_df2_ctx_len = self.df2.as_ref().map_or(0, |d| d.ctx_len());
                let prompt_prefix_eq = parent.prompt_ids.len() == parent.snap_pos
                    && prompt_ids.len() >= parent.snap_pos
                    && prompt_ids[..parent.snap_pos] == parent.prompt_ids[..];
                if mg_swa_block_share_eligible_1549_ir(
                    parent.snap_pos as u64,
                    sel.lcp as u64,
                    append_len as u64,
                    parent.win_rows as u64,
                    win_rows as u64,
                    parent.swa_ring_cap as u64,
                    self.swa_ring_cap as u64,
                    p_tgt_blks as u64,
                    p_df2_blks as u64,
                    parent.df2_ctx_len.unwrap_or(0) as u64,
                    new_df2_ctx_len as u64,
                    parent.df2_ctx_len.is_some(),
                    self.df2.is_some(),
                    self.basin_cfg.is_some(),
                    parent.compressed == use_exppack,
                    prompt_prefix_eq,
                ) {
                    if let SwaCheckpointStorage::BlockShared {
                        target_blocks: ref parent_t,
                        df2_blocks: ref parent_d,
                    } = parent.storage
                    {
                        let k = mg_swa_block_share_new_blocks_1549_ir(append_len as u64) as usize;
                        let p_pos = parent.snap_pos;
                        let (start_slot, first_rows, second_rows) =
                            MuseGlimmerSwaCheckpoint::physical_ring_spans(
                                snap_pos,
                                append_len,
                                self.swa_ring_cap,
                            );
                        let start_byte = start_slot * row_bytes;
                        let first_bytes = first_rows * row_bytes;
                        let second_bytes = second_rows * row_bytes;
                        let tgt_d2h_bytes = MG_SWA_LAYERS * 2 * append_len * row_bytes;
                        let mut tgt_delta = vec![0u8; tgt_d2h_bytes];
                        let _ = self.ctx.bind_current();
                        self.ctx.sync_compute()?;
                        let mut off = 0usize;
                        for l in 0..MG_SWA_LAYERS {
                            for buf in [&self.swa_k[l], &self.swa_v[l]] {
                                if first_bytes > 0 {
                                    buf.copy_to_host_bytes_at_compute_async(
                                        start_byte,
                                        &mut tgt_delta[off..off + first_bytes],
                                    )?;
                                    off += first_bytes;
                                }
                                if second_bytes > 0 {
                                    buf.copy_to_host_bytes_at_compute_async(
                                        0,
                                        &mut tgt_delta[off..off + second_bytes],
                                    )?;
                                    off += second_bytes;
                                }
                            }
                        }
                        let df2_delta = if let Some(ref df2) = self.df2 {
                            df2.snapshot_slot0_kv_range_raw(p_pos, append_len)?
                        } else {
                            Vec::new()
                        };
                        self.ctx.sync_compute()?;

                        let total_d2h = tgt_d2h_bytes + df2_delta.len();
                        // Reorder `[layer][kv][append_len]` into `k` 64-row blocks.
                        let mut raw_blocks: Vec<Vec<u8>> =
                            Vec::with_capacity(if self.df2.is_some() { 2 * k } else { k });
                        let tgt_plane_stride = append_len * row_bytes;
                        let tgt_blk_plane = BLK_ROWS * row_bytes;
                        for j in 0..k {
                            let mut blk = vec![0u8; tgt_blk_raw_bytes];
                            let mut dst_off = 0usize;
                            for p_idx in 0..(MG_SWA_LAYERS * 2) {
                                let src_off = p_idx * tgt_plane_stride + j * tgt_blk_plane;
                                blk[dst_off..dst_off + tgt_blk_plane]
                                    .copy_from_slice(&tgt_delta[src_off..src_off + tgt_blk_plane]);
                                dst_off += tgt_blk_plane;
                            }
                            raw_blocks.push(blk);
                        }
                        if self.df2.is_some() {
                            let df2_plane_stride = append_len * df2_row_bytes;
                            let df2_blk_plane = BLK_ROWS * df2_row_bytes;
                            for j in 0..k {
                                let mut blk = vec![0u8; df2_blk_raw_bytes];
                                let mut dst_off = 0usize;
                                for p_idx in 0..(dflash2_nvfp4::DF2_LAYERS * 2) {
                                    let src_off = p_idx * df2_plane_stride + j * df2_blk_plane;
                                    blk[dst_off..dst_off + df2_blk_plane].copy_from_slice(
                                        &df2_delta[src_off..src_off + df2_blk_plane],
                                    );
                                    dst_off += df2_blk_plane;
                                }
                                raw_blocks.push(blk);
                            }
                        }

                        let encoded_blocks: Vec<Vec<u8>> = if use_exppack {
                            let refs: Vec<&[u8]> = raw_blocks.iter().map(Vec::as_slice).collect();
                            crate::exppack::exppack_compress_bf16_batch(&refs)?
                        } else {
                            raw_blocks
                        };
                        let mut enc_iter = encoded_blocks.into_iter();
                        let mut child_t: Vec<SwaHostBlock> = Vec::with_capacity(TGT_BLKS);
                        child_t.extend(parent_t[k..TGT_BLKS].iter().cloned());
                        for j in 0..k {
                            let data = enc_iter.next().expect("target encoded block");
                            child_t.push(SwaHostBlock {
                                abs_start: p_pos + j * BLK_ROWS,
                                raw_bytes: tgt_blk_raw_bytes,
                                compressed: use_exppack,
                                data: Arc::new(data),
                            });
                        }
                        let mut child_d: Vec<SwaHostBlock> = Vec::new();
                        if self.df2.is_some() {
                            child_d.reserve(DF2_BLKS);
                            child_d.extend(parent_d[k..DF2_BLKS].iter().cloned());
                            for j in 0..k {
                                let data = enc_iter.next().expect("df2 encoded block");
                                child_d.push(SwaHostBlock {
                                    abs_start: p_pos + j * BLK_ROWS,
                                    raw_bytes: df2_blk_raw_bytes,
                                    compressed: use_exppack,
                                    data: Arc::new(data),
                                });
                            }
                        }
                        let stored_bytes: usize = child_t
                            .iter()
                            .chain(child_d.iter())
                            .map(|b| b.data.len())
                            .sum();
                        let raw_bytes = TGT_BLKS * tgt_blk_raw_bytes
                            + if self.df2.is_some() {
                                DF2_BLKS * df2_blk_raw_bytes
                            } else {
                                0
                            };
                        return Ok(MuseGlimmerSwaCheckpoint {
                            prompt_ids,
                            snap_pos,
                            swa_ring_cap: self.swa_ring_cap,
                            win_rows,
                            df2_ctx_len: self.df2.as_ref().map(|d| d.ctx_len()),
                            df2_active_rows: if self.df2.is_some() { DF2_WIN } else { 0 },
                            compressed: use_exppack,
                            raw_bytes,
                            stored_bytes,
                            storage: SwaCheckpointStorage::BlockShared {
                                target_blocks: child_t,
                                df2_blocks: child_d,
                            },
                            last_save_kv_d2h_bytes: total_d2h,
                            last_save_compress_input_bytes: if use_exppack { total_d2h } else { 0 },
                            verified_cold_first_tok: None,
                        });
                    }
                }
            }
        }

        // ---- Full Window D2H Capture (partitioned into 64-row blocks if aligned & enabled) ----
        let (start_slot, first_rows, second_rows) =
            MuseGlimmerSwaCheckpoint::physical_ring_spans(snap_pos, win_rows, self.swa_ring_cap);
        let first_bytes = first_rows * row_bytes;
        let second_bytes = second_rows * row_bytes;
        let start_byte = start_slot * row_bytes;

        let _ = self.ctx.bind_current();
        self.ctx.sync_compute()?;
        let (df2_ctx_len, df2_active_rows, df2_raw) = if let Some(ref df2) = self.df2 {
            let (cl, ar, buf) = df2.snapshot_slot0_kv_raw()?;
            (Some(cl), ar, buf)
        } else {
            (None, 0, Vec::new())
        };
        let target_swa_bytes = MG_SWA_LAYERS * 2 * win_rows * row_bytes;
        let raw_bytes = target_swa_bytes + df2_raw.len();
        let mut raw = vec![0u8; raw_bytes];
        let mut off = 0usize;
        for l in 0..MG_SWA_LAYERS {
            for buf in [&self.swa_k[l], &self.swa_v[l]] {
                if first_bytes > 0 {
                    buf.copy_to_host_bytes_at_compute_async(
                        start_byte,
                        &mut raw[off..off + first_bytes],
                    )?;
                    off += first_bytes;
                }
                if second_bytes > 0 {
                    buf.copy_to_host_bytes_at_compute_async(0, &mut raw[off..off + second_bytes])?;
                    off += second_bytes;
                }
            }
        }
        self.ctx.sync_compute()?;

        let aligned_block_full = enable_block_share
            && snap_pos >= TGT_WIN
            && snap_pos.is_multiple_of(BLK_ROWS)
            && win_rows == TGT_WIN
            && (df2_ctx_len.is_none()
                || (df2_ctx_len == Some(snap_pos) && df2_active_rows == DF2_WIN));

        if aligned_block_full {
            let n_total_blks = TGT_BLKS + if df2_ctx_len.is_some() { DF2_BLKS } else { 0 };
            let mut raw_blocks: Vec<Vec<u8>> = (0..n_total_blks)
                .map(|i| {
                    if i < TGT_BLKS {
                        vec![0u8; tgt_blk_raw_bytes]
                    } else {
                        vec![0u8; df2_blk_raw_bytes]
                    }
                })
                .collect();
            let tgt_plane_stride = TGT_WIN * row_bytes;
            let tgt_blk_plane = BLK_ROWS * row_bytes;
            let df2_plane_stride = DF2_WIN * df2_row_bytes;
            let df2_blk_plane = BLK_ROWS * df2_row_bytes;
            let raw_ref = raw.as_slice();
            let df2_ref = df2_raw.as_slice();
            let n_threads = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .clamp(2, 16)
                .min(n_total_blks);
            let per_worker = n_total_blks.div_ceil(n_threads);
            std::thread::scope(|s| {
                for (chunk_idx, blk_chunk) in raw_blocks.chunks_mut(per_worker).enumerate() {
                    let base_idx = chunk_idx * per_worker;
                    s.spawn(move || {
                        for (local_i, blk) in blk_chunk.iter_mut().enumerate() {
                            let idx = base_idx + local_i;
                            if idx < TGT_BLKS {
                                let b = idx;
                                let mut dst_off = 0usize;
                                for p_idx in 0..(MG_SWA_LAYERS * 2) {
                                    let src_off = p_idx * tgt_plane_stride + b * tgt_blk_plane;
                                    blk[dst_off..dst_off + tgt_blk_plane].copy_from_slice(
                                        &raw_ref[src_off..src_off + tgt_blk_plane],
                                    );
                                    dst_off += tgt_blk_plane;
                                }
                            } else {
                                let b = idx - TGT_BLKS;
                                let abs_start = snap_pos - DF2_WIN + b * BLK_ROWS;
                                let phys_slot = abs_start % DF2_WIN;
                                let mut dst_off = 0usize;
                                for p_idx in 0..(dflash2_nvfp4::DF2_LAYERS * 2) {
                                    let src_off =
                                        p_idx * df2_plane_stride + phys_slot * df2_row_bytes;
                                    blk[dst_off..dst_off + df2_blk_plane].copy_from_slice(
                                        &df2_ref[src_off..src_off + df2_blk_plane],
                                    );
                                    dst_off += df2_blk_plane;
                                }
                            }
                        }
                    });
                }
            });
            let encoded_blocks: Vec<Vec<u8>> = if use_exppack {
                let refs: Vec<&[u8]> = raw_blocks.iter().map(Vec::as_slice).collect();
                crate::exppack::exppack_compress_bf16_batch(&refs)?
            } else {
                raw_blocks
            };
            let mut enc_iter = encoded_blocks.into_iter();
            let mut target_blocks = Vec::with_capacity(TGT_BLKS);
            for b in 0..TGT_BLKS {
                let data = enc_iter.next().expect("full target block");
                target_blocks.push(SwaHostBlock {
                    abs_start: snap_pos - TGT_WIN + b * BLK_ROWS,
                    raw_bytes: tgt_blk_raw_bytes,
                    compressed: use_exppack,
                    data: Arc::new(data),
                });
            }
            let mut df2_blocks = Vec::new();
            if df2_ctx_len.is_some() {
                df2_blocks.reserve(DF2_BLKS);
                for b in 0..DF2_BLKS {
                    let data = enc_iter.next().expect("full df2 block");
                    df2_blocks.push(SwaHostBlock {
                        abs_start: snap_pos - DF2_WIN + b * BLK_ROWS,
                        raw_bytes: df2_blk_raw_bytes,
                        compressed: use_exppack,
                        data: Arc::new(data),
                    });
                }
            }
            let stored_bytes: usize = target_blocks
                .iter()
                .chain(df2_blocks.iter())
                .map(|b| b.data.len())
                .sum();
            return Ok(MuseGlimmerSwaCheckpoint {
                prompt_ids,
                snap_pos,
                swa_ring_cap: self.swa_ring_cap,
                win_rows,
                df2_ctx_len,
                df2_active_rows,
                compressed: use_exppack,
                raw_bytes,
                stored_bytes,
                storage: SwaCheckpointStorage::BlockShared {
                    target_blocks,
                    df2_blocks,
                },
                last_save_kv_d2h_bytes: raw_bytes,
                last_save_compress_input_bytes: if use_exppack { raw_bytes } else { 0 },
                verified_cold_first_tok: None,
            });
        }

        if !df2_raw.is_empty() {
            raw[off..off + df2_raw.len()].copy_from_slice(&df2_raw);
        }
        let payload_vec = if use_exppack {
            crate::exppack::exppack_compress_bf16_bytes(&raw)?
        } else {
            raw
        };
        let stored_bytes = payload_vec.len();
        Ok(MuseGlimmerSwaCheckpoint {
            prompt_ids,
            snap_pos,
            swa_ring_cap: self.swa_ring_cap,
            win_rows,
            df2_ctx_len,
            df2_active_rows,
            compressed: use_exppack,
            raw_bytes,
            stored_bytes,
            storage: SwaCheckpointStorage::Monolithic(Arc::new(payload_vec)),
            last_save_kv_d2h_bytes: raw_bytes,
            last_save_compress_input_bytes: if use_exppack { raw_bytes } else { 0 },
            verified_cold_first_tok: None,
        })
    }

    /// Issue `#1548`: Zero-H2D, zero-decompression exact-match rewind when BOTH live GPU SWA rings
    /// (target `Ht <= N + Ct - 2048` and DF2 `Hd <= N + 64`) remain non-overlapping after a short
    /// generation. Never lowers monotonic high-water marks `Ht`/`Hd`. Falls back cleanly via `Err`
    /// to `#1536` H2D restore whenever any fail-closed invariant is unmet.
    pub fn restore_slot0_swa_live_exact_1548(
        &mut self,
        ckpt: &MuseGlimmerSwaCheckpoint,
        prompt_ids: &[u32],
        global_valid_prefix: usize,
        max_new: usize,
        is_plain_greedy_eligible: bool,
        live_epoch_valid: bool,
    ) -> Result<u32, String> {
        let first_tok = ckpt.verified_cold_first_tok.ok_or_else(|| {
            "restore_slot0_swa_live_exact_1548: missing verified_cold_first_tok".to_string()
        })?;
        let n = prompt_ids.len();
        if ckpt.prompt_ids.len() != n {
            return Err("restore_slot0_swa_live_exact_1548: prompt length mismatch".to_string());
        }
        let lcp = longest_common_prefix_len(&ckpt.prompt_ids, prompt_ids);
        let verified_n = mg_swa_ckpt_exact_match_plan_1536_ir(
            ckpt.snap_pos as u64,
            n as u64,
            lcp as u64,
            global_valid_prefix as u64,
            self.gpu_full_cap as u64,
            ckpt.swa_ring_cap as u64,
            self.swa_ring_cap as u64,
            ckpt.win_rows as u64,
            ckpt.df2_ctx_len.unwrap_or(0) as u64,
            ckpt.df2_active_rows as u64,
            max_new as u64,
            ckpt.df2_ctx_len.is_some(),
            self.df2.is_some(),
            self.basin_cfg.is_some(),
            true,
            is_plain_greedy_eligible,
        ) as usize;
        let exact_plan_ok = verified_n == n && n > 0;
        let target_hw = self.written_high_water;
        let df2_hw = self.df2_written_high_water();
        if !mg_swa_live_exact_reuse_ok_1548_ir(
            n as u64,
            target_hw as u64,
            df2_hw as u64,
            self.swa_ring_cap as u64,
            live_epoch_valid,
            exact_plan_ok,
            self.df2.is_some(),
            self.basin_cfg.is_some(),
        ) {
            return Err(format!(
                "restore_slot0_swa_live_exact_1548: ring high-water exceeded or epoch invalid (n={n}, ht={target_hw}, hd={df2_hw}, cap={})",
                self.swa_ring_cap
            ));
        }
        let _ = self.ctx.bind_current();
        self.ctx.sync_compute()?;
        // Rewinds pos/full_pos/df2.ctx_len & calibration while preserving Ht/Hd monotonically!
        self.restore_prefix_pos_slot0(n);
        self.push_recent_tokens(prompt_ids);
        let seed = [first_tok as i32, self.pos as i32];
        let seed_bytes = unsafe { core::slice::from_raw_parts(seed.as_ptr().cast::<u8>(), 8) };
        if let Err(err) = self.step_meta.copy_from_host_bytes_fenced(seed_bytes) {
            self.reset();
            return Err(err);
        }
        Ok(first_tok)
    }

    /// Issue `#1536`: Fail-closed exact-match H2D restore of ONLY the 39 SWA rings (+ optional
    /// 5-layer DFlash-2 ring) directly to `N = prompt_ids.len()`, restoring `recent_tokens` tail
    /// (without double-registering the DF2 anchor) and re-seeding `step_meta` for Solo decode.
    /// Skips 1-row tail prefill and `124.125 MiB` redundant D2H/ExpPack recompression.
    /// On any error, resets slot 0 fail-closed so the caller safely falls back to cold prefill.
    pub fn restore_slot0_swa_exact_1536(
        &mut self,
        ckpt: &MuseGlimmerSwaCheckpoint,
        prompt_ids: &[u32],
        global_valid_prefix: usize,
        max_new: usize,
        is_plain_greedy_eligible: bool,
    ) -> Result<u32, String> {
        let first_tok = ckpt.verified_cold_first_tok.ok_or_else(|| {
            "restore_slot0_swa_exact_1536: missing verified_cold_first_tok".to_string()
        })?;
        let n = prompt_ids.len();
        if ckpt.prompt_ids.len() != n {
            return Err(format!(
                "restore_slot0_swa_exact_1536: prompt len {} != ckpt len {}",
                n,
                ckpt.prompt_ids.len()
            ));
        }
        let lcp = longest_common_prefix_len(&ckpt.prompt_ids, prompt_ids);
        let verified_n = mg_swa_ckpt_exact_match_plan_1536_ir(
            ckpt.snap_pos as u64,
            n as u64,
            lcp as u64,
            global_valid_prefix as u64,
            self.gpu_full_cap as u64,
            ckpt.swa_ring_cap as u64,
            self.swa_ring_cap as u64,
            ckpt.win_rows as u64,
            ckpt.df2_ctx_len.unwrap_or(0) as u64,
            ckpt.df2_active_rows as u64,
            max_new as u64,
            ckpt.df2_ctx_len.is_some(),
            self.df2.is_some(),
            self.basin_cfg.is_some(),
            true,
            is_plain_greedy_eligible,
        ) as usize;
        if verified_n == 0 || verified_n != n {
            return Err(format!(
                "restore_slot0_swa_exact_1536: fail-closed Lean guard rejected exact restore (n={n}, lcp={lcp}, global_valid={global_valid_prefix})"
            ));
        }
        let restore_res = self.restore_slot0_swa_payload_unchecked(ckpt, n);
        if let Err(err) = restore_res {
            self.reset();
            return Err(err);
        }
        // Restore `recent_tokens` prompt tail just like `prefill_slot` (do NOT push `first_tok`;
        // `decode_streaming_until` pushes `first_tok` once when entering DF2 so there is zero double anchor).
        self.push_recent_tokens(prompt_ids);
        // Re-seed `step_meta` with `[first_tok, N]` so Solo decode / any `step_meta` consumer sees exact state.
        let seed = [first_tok as i32, self.pos as i32];
        let seed_bytes = unsafe { core::slice::from_raw_parts(seed.as_ptr().cast::<u8>(), 8) };
        if let Err(err) = self.step_meta.copy_from_host_bytes_fenced(seed_bytes) {
            self.reset();
            return Err(err);
        }
        Ok(first_tok)
    }

    pub(super) fn restore_slot0_swa_payload_unchecked(
        &mut self,
        ckpt: &MuseGlimmerSwaCheckpoint,
        target_pos: usize,
    ) -> Result<(), String> {
        let row_bytes = MG_KV_DIM * 2;
        let (start_slot, first_rows, second_rows) = MuseGlimmerSwaCheckpoint::physical_ring_spans(
            ckpt.snap_pos,
            ckpt.win_rows,
            self.swa_ring_cap,
        );
        let first_bytes = first_rows * row_bytes;
        let second_bytes = second_rows * row_bytes;
        let start_byte = start_slot * row_bytes;

        match &ckpt.storage {
            SwaCheckpointStorage::Monolithic(payload) => {
                let raw_owned: Vec<u8>;
                let raw: &[u8] = if ckpt.compressed {
                    raw_owned = crate::exppack::exppack_decompress_bf16_bytes(payload)?;
                    &raw_owned
                } else {
                    payload
                };
                let df2_bytes = if ckpt.df2_ctx_len.is_some() {
                    dflash2_nvfp4::DF2_LAYERS
                        * 2
                        * ckpt.df2_active_rows
                        * dflash2_nvfp4::DF2_KV_DIM
                        * 2
                } else {
                    0
                };
                let expected_raw = MG_SWA_LAYERS * 2 * ckpt.win_rows * row_bytes + df2_bytes;
                if raw.len() != expected_raw || raw.len() != ckpt.raw_bytes {
                    return Err(format!(
                        "restore_slot0_swa_only: payload bytes {} != expected {expected_raw}",
                        raw.len()
                    ));
                }
                let _ = self.ctx.bind_current();
                self.ctx.sync_compute()?;
                let mut off = 0usize;
                for l in 0..MG_SWA_LAYERS {
                    for buf in [&self.swa_k[l], &self.swa_v[l]] {
                        if first_bytes > 0 {
                            buf.copy_from_host_at_compute_async(
                                start_byte,
                                &raw[off..off + first_bytes],
                            )?;
                            off += first_bytes;
                        }
                        if second_bytes > 0 {
                            buf.copy_from_host_at_compute_async(0, &raw[off..off + second_bytes])?;
                            off += second_bytes;
                        }
                    }
                }
                if let (Some(ref mut df2), Some(_)) = (&mut self.df2, ckpt.df2_ctx_len) {
                    df2.restore_slot0_kv_raw(
                        target_pos,
                        ckpt.df2_active_rows,
                        &raw[off..off + df2_bytes],
                    )?;
                }
            }
            SwaCheckpointStorage::BlockShared {
                target_blocks,
                df2_blocks,
            } => {
                const BLK_ROWS: usize = crate::generated_spec::MG_SWA_BLK_ROWS_1581_SSOT;
                const TGT_WIN: usize = crate::generated_spec::MG_SWA_TGT_WIN_1581_SSOT;
                const TGT_BLKS: usize = crate::generated_spec::MG_SWA_TGT_BLKS_1581_SSOT;
                const DF2_WIN: usize = crate::generated_spec::MG_SWA_DF2_WIN_1581_SSOT;
                const DF2_BLKS: usize = crate::generated_spec::MG_SWA_DF2_BLKS_1581_SSOT;
                let df2_row_bytes = dflash2_nvfp4::DF2_KV_DIM * 2;
                let tgt_blk_raw_bytes = MG_SWA_LAYERS * 2 * BLK_ROWS * row_bytes;
                let df2_blk_raw_bytes = dflash2_nvfp4::DF2_LAYERS * 2 * BLK_ROWS * df2_row_bytes;
                if ckpt.win_rows != TGT_WIN
                    || ckpt.snap_pos < TGT_WIN
                    || !ckpt.snap_pos.is_multiple_of(BLK_ROWS)
                    || target_blocks.len() != TGT_BLKS
                {
                    return Err("restore_slot0_swa_only: invalid BlockShared target layout".into());
                }
                let want_df2_blks = if ckpt.df2_ctx_len.is_some() {
                    DF2_BLKS
                } else {
                    0
                };
                if df2_blocks.len() != want_df2_blks {
                    return Err("restore_slot0_swa_only: invalid BlockShared DF2 layout".into());
                }
                for (b, blk) in target_blocks.iter().enumerate() {
                    let exp_start = ckpt.snap_pos - TGT_WIN + b * BLK_ROWS;
                    if blk.abs_start != exp_start
                        || blk.raw_bytes != tgt_blk_raw_bytes
                        || blk.compressed != ckpt.compressed
                    {
                        return Err(format!(
                            "restore_slot0_swa_only: target block {b} metadata mismatch"
                        ));
                    }
                }
                for (b, blk) in df2_blocks.iter().enumerate() {
                    let exp_start = ckpt.snap_pos - DF2_WIN + b * BLK_ROWS;
                    if blk.abs_start != exp_start
                        || blk.raw_bytes != df2_blk_raw_bytes
                        || blk.compressed != ckpt.compressed
                    {
                        return Err(format!(
                            "restore_slot0_swa_only: df2 block {b} metadata mismatch"
                        ));
                    }
                }
                let decoded_owned: Vec<Vec<u8>> = if ckpt.compressed {
                    let refs: Vec<&[u8]> = target_blocks
                        .iter()
                        .chain(df2_blocks.iter())
                        .map(|b| b.data.as_slice())
                        .collect();
                    crate::exppack::exppack_decompress_bf16_batch(&refs)?
                } else {
                    Vec::new()
                };
                let all_slices: Vec<&[u8]> = if ckpt.compressed {
                    decoded_owned.iter().map(Vec::as_slice).collect()
                } else {
                    target_blocks
                        .iter()
                        .chain(df2_blocks.iter())
                        .map(|b| b.data.as_slice())
                        .collect()
                };
                if all_slices.len() != TGT_BLKS + want_df2_blks {
                    return Err("restore_slot0_swa_only: decoded block count mismatch".into());
                }
                for (b, blk_raw) in all_slices[..TGT_BLKS].iter().enumerate() {
                    if blk_raw.len() != tgt_blk_raw_bytes {
                        return Err(format!(
                            "restore_slot0_swa_only: target block {b} decoded len {} != {tgt_blk_raw_bytes}",
                            blk_raw.len()
                        ));
                    }
                }
                // Parallel plane-wise scatter into target chronological `[39*2][2176][512 B]`
                let tgt_plane_stride = TGT_WIN * row_bytes;
                let tgt_blk_plane = BLK_ROWS * row_bytes;
                let n_planes = MG_SWA_LAYERS * 2;
                let mut tgt_raw = vec![0u8; n_planes * tgt_plane_stride];
                let tgt_slices = &all_slices[..TGT_BLKS];
                let n_threads = std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(4)
                    .clamp(2, 16)
                    .min(n_planes);
                let planes_per_worker = n_planes.div_ceil(n_threads);
                std::thread::scope(|s| {
                    for (w_idx, plane_chunk) in tgt_raw
                        .chunks_mut(planes_per_worker * tgt_plane_stride)
                        .enumerate()
                    {
                        let p0 = w_idx * planes_per_worker;
                        s.spawn(move || {
                            let local_planes = plane_chunk.len() / tgt_plane_stride;
                            for lp in 0..local_planes {
                                let p_idx = p0 + lp;
                                let plane_dst = &mut plane_chunk
                                    [lp * tgt_plane_stride..(lp + 1) * tgt_plane_stride];
                                let src_off = p_idx * tgt_blk_plane;
                                for (b, blk_raw) in tgt_slices.iter().enumerate() {
                                    let dst_off = b * tgt_blk_plane;
                                    plane_dst[dst_off..dst_off + tgt_blk_plane].copy_from_slice(
                                        &blk_raw[src_off..src_off + tgt_blk_plane],
                                    );
                                }
                            }
                        });
                    }
                });
                let _ = self.ctx.bind_current();
                self.ctx.sync_compute()?;
                let mut off = 0usize;
                for l in 0..MG_SWA_LAYERS {
                    for buf in [&self.swa_k[l], &self.swa_v[l]] {
                        if first_bytes > 0 {
                            buf.copy_from_host_at_compute_async(
                                start_byte,
                                &tgt_raw[off..off + first_bytes],
                            )?;
                            off += first_bytes;
                        }
                        if second_bytes > 0 {
                            buf.copy_from_host_at_compute_async(
                                0,
                                &tgt_raw[off..off + second_bytes],
                            )?;
                            off += second_bytes;
                        }
                    }
                }
                if let (Some(ref mut df2), Some(_)) = (&mut self.df2, ckpt.df2_ctx_len) {
                    let df2_pairs: Vec<(usize, &[u8])> = df2_blocks
                        .iter()
                        .zip(all_slices[TGT_BLKS..].iter().copied())
                        .map(|(meta, bytes)| (meta.abs_start, bytes))
                        .collect();
                    df2.restore_slot0_kv_from_blocks_raw(target_pos, &df2_pairs)?;
                }
            }
        }
        self.pos = target_pos;
        self.full_pos = target_pos;
        self.written_high_water = target_pos;
        if let Some(p0) = self.slot_pos.first_mut() {
            *p0 = target_pos;
        }
        if let Some(fp0) = self.slot_full_pos.first_mut() {
            *fp0 = target_pos;
        }
        self.solo_adaptive.reset_prompt_calibration();
        self.recent_tokens.clear();
        self.turn_committed_count_1675 = 0;
        self.ctx.sync_compute()
    }

    /// Issue `#1522`: Fail-closed H2D restore of ONLY the 39 SWA rings (+ optional 5-layer DFlash-2
    /// ring clamped to `target_lcp`) leaving GPU Global KV `[0..target_lcp)` completely untouched.
    pub fn restore_slot0_swa_only(
        &mut self,
        ckpt: &MuseGlimmerSwaCheckpoint,
        target_lcp: usize,
        global_valid_prefix: usize,
    ) -> Result<(), String> {
        let verified_lcp = mg_swa_ckpt_match_plan_ir(
            ckpt.snap_pos as u64,
            (target_lcp + 1) as u64,
            target_lcp as u64,
            global_valid_prefix as u64,
            self.gpu_full_cap as u64,
            ckpt.swa_ring_cap as u64,
            self.swa_ring_cap as u64,
            ckpt.win_rows as u64,
            ckpt.df2_ctx_len.unwrap_or(0) as u64,
            ckpt.df2_ctx_len.is_some(),
            self.df2.is_some(),
            self.basin_cfg.is_some(),
        ) as usize;
        if verified_lcp == 0 || verified_lcp != target_lcp {
            return Err(format!(
                "restore_slot0_swa_only: fail-closed Lean guard rejected restore (target_lcp={target_lcp}, global_valid={global_valid_prefix})"
            ));
        }
        self.restore_slot0_swa_payload_unchecked(ckpt, target_lcp)
    }

    #[inline]
    pub(super) fn launch_swizzle_x0_sc(
        &self,
        stream: CUstream,
        k: i32,
        b: u32,
    ) -> Result<(), String> {
        let mut src = self.x0_sc.ptr;
        let mut dst = self.x0_sc_swiz.ptr;
        let mut kb = k / 16;
        let mut b_arg = b as i32;
        let rows_pad = b.div_ceil(128) * 128;
        let cols_pad = ((kb as u32).div_ceil(4)) * 4;
        let total = rows_pad * cols_pad;
        let grid_x = total.div_ceil(256).min(1024);
        let mut params: [*mut c_void; 4] = [
            (&mut src as *mut CUdeviceptr).cast(),
            (&mut dst as *mut CUdeviceptr).cast(),
            (&mut kb as *mut i32).cast(),
            (&mut b_arg as *mut i32).cast(),
        ];
        unsafe {
            check_cu(
                (self.ctx.api.cuLaunchKernel)(
                    self.fns.swizzle_nvfp4_scales,
                    grid_x,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    stream,
                    params.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "mg_swizzle_nvfp4_scales",
            )
        }
    }

    #[inline]
    pub(super) fn launch_scale_rows_f32(
        &self,
        stream: CUstream,
        y_ptr: CUdeviceptr,
        m: i32,
        b: u32,
    ) -> Result<(), String> {
        let mut yp = y_ptr;
        let mut gs = self.x0_gs.ptr;
        let mut m_arg = m;
        let mut b_arg = b as i32;
        let m4 = (m as u32) / 4;
        let grid_x = m4.div_ceil(256);
        let mut params: [*mut c_void; 4] = [
            (&mut yp as *mut CUdeviceptr).cast(),
            (&mut gs as *mut CUdeviceptr).cast(),
            (&mut m_arg as *mut i32).cast(),
            (&mut b_arg as *mut i32).cast(),
        ];
        unsafe {
            check_cu(
                (self.ctx.api.cuLaunchKernel)(
                    self.fns.scale_rows_f32,
                    grid_x,
                    b,
                    1,
                    256,
                    1,
                    1,
                    0,
                    stream,
                    params.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "mg_scale_rows_f32",
            )
        }
    }

    #[inline]
    #[allow(dead_code)]
    pub(super) fn launch_swiglu_scale_f32_to_f16(
        &self,
        stream: CUstream,
        m: i32,
        b: u32,
    ) -> Result<(), String> {
        let mut gp = self.mlp_gu_bf16.ptr;
        let mut up = self.mlp_gu_bf16.ptr + (self.chunk_cap * MG_INTER * 2) as u64;
        let mut gs = self.x0_gs.ptr;
        let mut mp = self.mlp_mid.ptr;
        let mut m_arg = m;
        let mut b_arg = b as i32;
        let m4 = (m as u32) / 4;
        let grid_x = m4.div_ceil(256);
        let mut params: [*mut c_void; 6] = [
            (&mut gp as *mut CUdeviceptr).cast(),
            (&mut up as *mut CUdeviceptr).cast(),
            (&mut gs as *mut CUdeviceptr).cast(),
            (&mut mp as *mut CUdeviceptr).cast(),
            (&mut m_arg as *mut i32).cast(),
            (&mut b_arg as *mut i32).cast(),
        ];
        unsafe {
            check_cu(
                (self.ctx.api.cuLaunchKernel)(
                    self.fns.swiglu_scale_f32_to_f16,
                    grid_x,
                    b,
                    1,
                    256,
                    1,
                    1,
                    0,
                    stream,
                    params.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "mg_swiglu_scale_f32_to_f16",
            )
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_df2_qkv_b16(
        &self,
        stream: CUstream,
        wq: &Nvfp4WeightGpu,
        wk: &Nvfp4WeightGpu,
        wv: &Nvfp4WeightGpu,
        x_ptr: CUdeviceptr,
        q_ptr: CUdeviceptr,
        k_ptr: CUdeviceptr,
        v_ptr: CUdeviceptr,
        b: u32,
    ) -> Result<(), String> {
        let mut xp = x_ptr;
        let mut x0w = self.x0_u8.ptr;
        let mut x0s = self.x0_sc.ptr;
        let mut x0g = self.x0_gs.ptr;
        let mut x1w = self.x1_u8.ptr;
        let mut x1s = self.x1_sc.ptr;
        let mut x1g = self.x1_gs.ptr;
        let mut k_arg = MG_D as i32;
        let mut qparams: [*mut c_void; 8] = [
            (&mut xp as *mut CUdeviceptr).cast(),
            (&mut x0w as *mut CUdeviceptr).cast(),
            (&mut x0s as *mut CUdeviceptr).cast(),
            (&mut x0g as *mut CUdeviceptr).cast(),
            (&mut x1w as *mut CUdeviceptr).cast(),
            (&mut x1s as *mut CUdeviceptr).cast(),
            (&mut x1g as *mut CUdeviceptr).cast(),
            (&mut k_arg as *mut i32).cast(),
        ];
        unsafe {
            check_cu(
                (self.ctx.api.cuLaunchKernel)(
                    self.fns.quant_f16_nvfp4_2term,
                    1,
                    b,
                    1,
                    256,
                    1,
                    1,
                    0,
                    stream,
                    qparams.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "mg_quant_f16_nvfp4_2term(df2_qkv)",
            )?;
        }
        let mut wqw = wq.weight.ptr;
        let mut wqs = wq.scale.ptr;
        let mut qsc2 = wq.scale2;
        let mut wkw = wk.weight.ptr;
        let mut wks = wk.scale.ptr;
        let mut ksc2 = wk.scale2;
        let mut wvw = wv.weight.ptr;
        let mut wvs = wv.scale.ptr;
        let mut vsc2 = wv.scale2;
        let mut qp = q_ptr;
        let mut kp = k_ptr;
        let mut vp = v_ptr;
        let mut b_arg = b as i32;
        let mut params: [*mut c_void; 20] = [
            (&mut wqw as *mut CUdeviceptr).cast(),
            (&mut wqs as *mut CUdeviceptr).cast(),
            (&mut qsc2 as *mut f32).cast(),
            (&mut wkw as *mut CUdeviceptr).cast(),
            (&mut wks as *mut CUdeviceptr).cast(),
            (&mut ksc2 as *mut f32).cast(),
            (&mut wvw as *mut CUdeviceptr).cast(),
            (&mut wvs as *mut CUdeviceptr).cast(),
            (&mut vsc2 as *mut f32).cast(),
            (&mut x0w as *mut CUdeviceptr).cast(),
            (&mut x0s as *mut CUdeviceptr).cast(),
            (&mut x0g as *mut CUdeviceptr).cast(),
            (&mut x1w as *mut CUdeviceptr).cast(),
            (&mut x1s as *mut CUdeviceptr).cast(),
            (&mut x1g as *mut CUdeviceptr).cast(),
            (&mut qp as *mut CUdeviceptr).cast(),
            (&mut kp as *mut CUdeviceptr).cast(),
            (&mut vp as *mut CUdeviceptr).cast(),
            (&mut k_arg as *mut i32).cast(),
            (&mut b_arg as *mut i32).cast(),
        ];
        unsafe {
            check_cu(
                (self.ctx.api.cuLaunchKernel)(
                    self.fns.nvfp4_w4a4_df2_qkv_b16,
                    mg_df2_qkv_grid_x_1256_ir() as u32,
                    b.div_ceil(16),
                    1,
                    128,
                    1,
                    1,
                    0,
                    stream,
                    params.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "mg_nvfp4_w4a4_df2_qkv_b16_f32",
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_df2_kv5l(
        &self,
        stream: CUstream,
        w_u8_ptrs: CUdeviceptr,
        w_sc_ptrs: CUdeviceptr,
        w_sc2s: CUdeviceptr,
        x_ptr: CUdeviceptr,
        y_all_ptr: CUdeviceptr,
        b: u32,
    ) -> Result<(), String> {
        let mut wu = w_u8_ptrs;
        let mut ws = w_sc_ptrs;
        let mut ws2 = w_sc2s;
        let mut xp = x_ptr;
        let mut yp = y_all_ptr;
        let mut k_arg = MG_D as i32;
        if mg_df2_use_kv5l_gemv_1256_ir(b as u64) {
            let mut params: [*mut c_void; 6] = [
                (&mut wu as *mut CUdeviceptr).cast(),
                (&mut ws as *mut CUdeviceptr).cast(),
                (&mut ws2 as *mut CUdeviceptr).cast(),
                (&mut xp as *mut CUdeviceptr).cast(),
                (&mut yp as *mut CUdeviceptr).cast(),
                (&mut k_arg as *mut i32).cast(),
            ];
            return unsafe {
                check_cu(
                    (self.ctx.api.cuLaunchKernel)(
                        self.fns.nvfp4_df2_kv5l_gemv,
                        256,
                        10,
                        1,
                        128,
                        1,
                        1,
                        0,
                        stream,
                        params.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "mg_nvfp4_df2_kv5l_gemv_f32",
                )
            };
        }
        let mut x0w = self.x0_u8.ptr;
        let mut x0s = self.x0_sc.ptr;
        let mut x0g = self.x0_gs.ptr;
        let mut x1w = self.x1_u8.ptr;
        let mut x1s = self.x1_sc.ptr;
        let mut x1g = self.x1_gs.ptr;
        let mut qparams: [*mut c_void; 8] = [
            (&mut xp as *mut CUdeviceptr).cast(),
            (&mut x0w as *mut CUdeviceptr).cast(),
            (&mut x0s as *mut CUdeviceptr).cast(),
            (&mut x0g as *mut CUdeviceptr).cast(),
            (&mut x1w as *mut CUdeviceptr).cast(),
            (&mut x1s as *mut CUdeviceptr).cast(),
            (&mut x1g as *mut CUdeviceptr).cast(),
            (&mut k_arg as *mut i32).cast(),
        ];
        unsafe {
            check_cu(
                (self.ctx.api.cuLaunchKernel)(
                    self.fns.quant_f16_nvfp4_2term,
                    1,
                    b,
                    1,
                    256,
                    1,
                    1,
                    0,
                    stream,
                    qparams.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "mg_quant_f16_nvfp4_2term(df2_kv5l)",
            )?;
        }
        let mut b_arg = b as i32;
        let mut params: [*mut c_void; 12] = [
            (&mut wu as *mut CUdeviceptr).cast(),
            (&mut ws as *mut CUdeviceptr).cast(),
            (&mut ws2 as *mut CUdeviceptr).cast(),
            (&mut x0w as *mut CUdeviceptr).cast(),
            (&mut x0s as *mut CUdeviceptr).cast(),
            (&mut x0g as *mut CUdeviceptr).cast(),
            (&mut x1w as *mut CUdeviceptr).cast(),
            (&mut x1s as *mut CUdeviceptr).cast(),
            (&mut x1g as *mut CUdeviceptr).cast(),
            (&mut yp as *mut CUdeviceptr).cast(),
            (&mut k_arg as *mut i32).cast(),
            (&mut b_arg as *mut i32).cast(),
        ];
        unsafe {
            check_cu(
                (self.ctx.api.cuLaunchKernel)(
                    self.fns.nvfp4_w4a4_df2_kv5l_b16,
                    32,
                    1,
                    10,
                    128,
                    1,
                    1,
                    0,
                    stream,
                    params.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "mg_nvfp4_w4a4_df2_kv5l_b16_f32",
            )
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_nvfp4_gemm_b16_splitk2_view(
        &self,
        stream: CUstream,
        w: Nvfp4WeightView,
        x_ptr: CUdeviceptr,
        y_part_ptr: CUdeviceptr,
        m: i32,
        k: i32,
        b: u32,
    ) -> Result<(), String> {
        let mut xp = x_ptr;
        let mut x0w = self.x0_u8.ptr;
        let mut x0s = self.x0_sc.ptr;
        let mut x0g = self.x0_gs.ptr;
        let mut x1w = self.x1_u8.ptr;
        let mut x1s = self.x1_sc.ptr;
        let mut x1g = self.x1_gs.ptr;
        let mut k_arg = k;
        let mut qparams: [*mut c_void; 8] = [
            (&mut xp as *mut CUdeviceptr).cast(),
            (&mut x0w as *mut CUdeviceptr).cast(),
            (&mut x0s as *mut CUdeviceptr).cast(),
            (&mut x0g as *mut CUdeviceptr).cast(),
            (&mut x1w as *mut CUdeviceptr).cast(),
            (&mut x1s as *mut CUdeviceptr).cast(),
            (&mut x1g as *mut CUdeviceptr).cast(),
            (&mut k_arg as *mut i32).cast(),
        ];
        unsafe {
            check_cu(
                (self.ctx.api.cuLaunchKernel)(
                    self.fns.quant_f16_nvfp4_2term,
                    1,
                    b,
                    1,
                    256,
                    1,
                    1,
                    0,
                    stream,
                    qparams.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "mg_quant_f16_to_nvfp4_2term(splitk2)",
            )?;
        }
        let mut w_ptr = w.weight_ptr;
        let mut s_ptr = w.scale_ptr;
        let mut sc2 = w.scale2;
        let mut yp = y_part_ptr;
        let mut m_arg = m;
        let mut b_arg = b as i32;
        let mut n_splits: i32 = 2;
        let mut is_swiz = w.is_swiz_i32();
        let mut params: [*mut c_void; 15] = [
            (&mut w_ptr as *mut CUdeviceptr).cast(),
            (&mut s_ptr as *mut CUdeviceptr).cast(),
            (&mut sc2 as *mut f32).cast(),
            (&mut x0w as *mut CUdeviceptr).cast(),
            (&mut x0s as *mut CUdeviceptr).cast(),
            (&mut x0g as *mut CUdeviceptr).cast(),
            (&mut x1w as *mut CUdeviceptr).cast(),
            (&mut x1s as *mut CUdeviceptr).cast(),
            (&mut x1g as *mut CUdeviceptr).cast(),
            (&mut yp as *mut CUdeviceptr).cast(),
            (&mut m_arg as *mut i32).cast(),
            (&mut k_arg as *mut i32).cast(),
            (&mut b_arg as *mut i32).cast(),
            (&mut n_splits as *mut i32).cast(),
            (&mut is_swiz as *mut i32).cast(),
        ];
        unsafe {
            check_cu(
                (self.ctx.api.cuLaunchKernel)(
                    self.fns.nvfp4_w4a4_gemm_b16_splitk,
                    (m as u32).div_ceil(32),
                    b.div_ceil(16),
                    2,
                    128,
                    1,
                    1,
                    0,
                    stream,
                    params.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "mg_nvfp4_w4a4_gemm_b16_splitk",
            )
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_nvfp4_gemv_view(
        &self,
        stream: CUstream,
        w: Nvfp4WeightView,
        x_ptr: CUdeviceptr,
        y_ptr: CUdeviceptr,
        m: i32,
        k: i32,
        b: u32,
    ) -> Result<(), String> {
        let _ = self.launch_nvfp4_gemv_inner(stream, w, x_ptr, y_ptr, m, k, b, false)?;
        Ok(())
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_nvfp4_gemv(
        &self,
        stream: CUstream,
        w: &Nvfp4WeightGpu,
        x_ptr: CUdeviceptr,
        y_ptr: CUdeviceptr,
        m: i32,
        k: i32,
        b: u32,
    ) -> Result<(), String> {
        let _ = self.launch_nvfp4_gemv_inner(stream, w.as_view(), x_ptr, y_ptr, m, k, b, false)?;
        Ok(())
    }

    /// Runs NVFP4 GEMV/GEMM and, when cuBLASLt executes with `#1273` fused row-scale enabled,
    /// skips `mg_scale_rows_f32` and returns `Some(self.x0_gs.ptr)` so downstream argmax / top-16
    /// multiplies by `x0_gs[b]` on load in registers (0 B extra VRAM, saves 47–191 MiB/cycle DRAM!).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_nvfp4_gemv_unscaled(
        &self,
        stream: CUstream,
        w: &Nvfp4WeightGpu,
        x_ptr: CUdeviceptr,
        y_ptr: CUdeviceptr,
        m: i32,
        k: i32,
        b: u32,
    ) -> Result<Option<CUdeviceptr>, String> {
        self.launch_nvfp4_gemv_inner(
            stream,
            w.as_view(),
            x_ptr,
            y_ptr,
            m,
            k,
            b,
            mg_fused_scale_argmax_enabled(),
        )
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_fused_scale_argmax(
        &self,
        stream: CUstream,
        logits_ptr: CUdeviceptr,
        row_scales_opt: Option<CUdeviceptr>,
        out_ids_ptr: CUdeviceptr,
        b: u32,
    ) -> Result<(), String> {
        if mg_fused_scale_argmax_batch_ok_1442_ir(mg_fused_scale_argmax_enabled(), b as u64) {
            let tiles = MG_ARGMAX_TILES_SSOT as u32;
            let mut lgp = logits_ptr;
            let mut rsp: CUdeviceptr = row_scales_opt.unwrap_or(0);
            let mut part_v = self.splitkv_m.ptr;
            let mut part_i = self.splitkv_m.ptr + (b as u64) * (tiles as u64) * 4;
            let mut b_arg = b as i32;
            let mut p1: [*mut c_void; 5] = [
                (&mut lgp as *mut CUdeviceptr).cast(),
                (&mut rsp as *mut CUdeviceptr).cast(),
                (&mut part_v as *mut CUdeviceptr).cast(),
                (&mut part_i as *mut CUdeviceptr).cast(),
                (&mut b_arg as *mut i32).cast(),
            ];
            unsafe {
                check_cu(
                    (self.ctx.api.cuLaunchKernel)(
                        self.fns.scale_argmax_part,
                        tiles,
                        b,
                        1,
                        256,
                        1,
                        1,
                        0,
                        stream,
                        p1.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "mg_scale_argmax_part_f32",
                )?;
            }
            let mut outp = out_ids_ptr;
            let mut p2: [*mut c_void; 4] = [
                (&mut part_v as *mut CUdeviceptr).cast(),
                (&mut part_i as *mut CUdeviceptr).cast(),
                (&mut outp as *mut CUdeviceptr).cast(),
                (&mut b_arg as *mut i32).cast(),
            ];
            unsafe {
                check_cu(
                    (self.ctx.api.cuLaunchKernel)(
                        self.fns.scale_argmax_reduce,
                        1,
                        b,
                        1,
                        256,
                        1,
                        1,
                        0,
                        stream,
                        p2.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "mg_scale_argmax_reduce_f32",
                )
            }
        } else {
            if row_scales_opt.is_some() {
                self.launch_scale_rows_f32(stream, logits_ptr, MG_VOCAB as i32, b)?;
            }
            let mut lgp = logits_ptr;
            let mut outp = out_ids_ptr;
            let mut b_arg = b as i32;
            let mut params: [*mut c_void; 3] = [
                (&mut lgp as *mut CUdeviceptr).cast(),
                (&mut outp as *mut CUdeviceptr).cast(),
                (&mut b_arg as *mut i32).cast(),
            ];
            unsafe {
                check_cu(
                    (self.ctx.api.cuLaunchKernel)(
                        self.fns.argmax_batch,
                        1,
                        b,
                        1,
                        512,
                        1,
                        1,
                        0,
                        stream,
                        params.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "mg_argmax_batch_f32",
                )
            }
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_nvfp4_gemv_inner(
        &self,
        stream: CUstream,
        w: Nvfp4WeightView,
        x_ptr: CUdeviceptr,
        y_ptr: CUdeviceptr,
        m: i32,
        k: i32,
        b: u32,
        skip_lt_row_scale: bool,
    ) -> Result<Option<CUdeviceptr>, String> {
        let mut w_ptr = w.weight_ptr;
        let mut s_ptr = w.scale_ptr;
        let mut sc2 = w.scale2;
        let mut xp = x_ptr;
        let mut yp = y_ptr;
        let mut m_arg = m;
        let mut k_arg = k;
        let mut is_swiz = w.is_swiz_i32();
        let grid_x = (m as u32).div_ceil(4);
        if mg_is_single_row_1236_ir(b as u64) {
            if mg_nvfp4_gemv_r4_swiz_eligible_1753_ir(b as u64, is_swiz as u64, m as u64, k as u64)
            {
                let mut params: [*mut c_void; 7] = [
                    (&mut w_ptr as *mut CUdeviceptr).cast(),
                    (&mut s_ptr as *mut CUdeviceptr).cast(),
                    (&mut sc2 as *mut f32).cast(),
                    (&mut xp as *mut CUdeviceptr).cast(),
                    (&mut yp as *mut CUdeviceptr).cast(),
                    (&mut m_arg as *mut i32).cast(),
                    (&mut k_arg as *mut i32).cast(),
                ];
                let r4_grid_x = (m as u32) / 8;
                unsafe {
                    check_cu(
                        (self.ctx.api.cuLaunchKernel)(
                            self.fns.nvfp4_gemv_r4_swiz,
                            r4_grid_x,
                            1,
                            1,
                            64,
                            1,
                            1,
                            0,
                            stream,
                            params.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "mg_nvfp4_gemv_r4_swiz_f32",
                    )?;
                }
            } else {
                let mut params: [*mut c_void; 8] = [
                    (&mut w_ptr as *mut CUdeviceptr).cast(),
                    (&mut s_ptr as *mut CUdeviceptr).cast(),
                    (&mut sc2 as *mut f32).cast(),
                    (&mut xp as *mut CUdeviceptr).cast(),
                    (&mut yp as *mut CUdeviceptr).cast(),
                    (&mut m_arg as *mut i32).cast(),
                    (&mut k_arg as *mut i32).cast(),
                    (&mut is_swiz as *mut i32).cast(),
                ];
                unsafe {
                    check_cu(
                        (self.ctx.api.cuLaunchKernel)(
                            self.fns.nvfp4_gemv,
                            grid_x,
                            1,
                            1,
                            128,
                            1,
                            1,
                            0,
                            stream,
                            params.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "mg_nvfp4_gemv_f32",
                    )?;
                }
            }
            Ok(None)
        } else if mg_use_solo_w4a4_fused_1260_ir(b as u64) {
            // Fast Blackwell cuBLASLt NVFP4 path:
            // - Always for `lm_head` (`M >= 65536`, `B >= 2`): 648 us (1,167 GB/s) & 0-ULP parity across {2,4,8,16}!
            // - For `B >= 32` when `M > 1024`: 2x faster than b64 (skip tiny M<=1024 K/V where cuBLASLt launches <=8 CTAs!)
            let n_lt = mg_lt_pad16_v370_ir(b as u64) as u32;
            if mg_use_lt_lm_head_1260_ir(b as u64, m as u64, k as u64, self.chunk_cap as u64) {
                if let (Some(lt), Some(ws), Some(w_sc_swiz_ptr)) =
                    (&self.cublaslt, &self.lt_ws, w.swiz_ptr)
                {
                    let b_pad128 = b.div_ceil(128) * 128;
                    let mut x0w = self.x0_u8.ptr;
                    let mut x0sw = self.x0_sc_swiz.ptr;
                    let mut x0g = self.x0_gs.ptr;
                    let mut b_arg = b as i32;
                    let mut qparams: [*mut c_void; 6] = [
                        (&mut xp as *mut CUdeviceptr).cast(),
                        (&mut x0w as *mut CUdeviceptr).cast(),
                        (&mut x0sw as *mut CUdeviceptr).cast(),
                        (&mut x0g as *mut CUdeviceptr).cast(),
                        (&mut k_arg as *mut i32).cast(),
                        (&mut b_arg as *mut i32).cast(),
                    ];
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuLaunchKernel)(
                                self.fns.quant_f16_to_nvfp4_swizzle,
                                1,
                                b_pad128,
                                1,
                                256,
                                1,
                                1,
                                0,
                                stream,
                                qparams.as_mut_ptr(),
                                core::ptr::null_mut(),
                            ),
                            "mg_quant_f16_to_nvfp4_swizzle(gemv)",
                        )?;
                    }
                    lt.gemm_nvfp4_f32(
                        stream,
                        w.weight_ptr,
                        w_sc_swiz_ptr,
                        w.scale2,
                        self.x0_u8.ptr,
                        self.x0_sc_swiz.ptr,
                        y_ptr,
                        ws.ptr,
                        m,
                        n_lt as i32,
                        k,
                    )?;
                    if skip_lt_row_scale {
                        return Ok(Some(self.x0_gs.ptr));
                    }
                    self.launch_scale_rows_f32(stream, y_ptr, m, b)?;
                    return Ok(None);
                }
            }
            // Quantize X_f16 [B, K] -> 2-Term NVFP4 and run native sm_120a mxf4nvf4.m16n8k64!
            let mut x0w = self.x0_u8.ptr;
            let mut x0s = self.x0_sc.ptr;
            let mut x0g = self.x0_gs.ptr;
            let need_x1_gemm = !mg_is_w4a4_batch32_1236_ir(b as u64);
            let mut x1w: CUdeviceptr = if need_x1_gemm { self.x1_u8.ptr } else { 0 };
            let mut x1s: CUdeviceptr = if need_x1_gemm { self.x1_sc.ptr } else { 0 };
            let mut x1g: CUdeviceptr = if need_x1_gemm { self.x1_gs.ptr } else { 0 };
            let mut qparams: [*mut c_void; 8] = [
                (&mut xp as *mut CUdeviceptr).cast(),
                (&mut x0w as *mut CUdeviceptr).cast(),
                (&mut x0s as *mut CUdeviceptr).cast(),
                (&mut x0g as *mut CUdeviceptr).cast(),
                (&mut x1w as *mut CUdeviceptr).cast(),
                (&mut x1s as *mut CUdeviceptr).cast(),
                (&mut x1g as *mut CUdeviceptr).cast(),
                (&mut k_arg as *mut i32).cast(),
            ];
            unsafe {
                check_cu(
                    (self.ctx.api.cuLaunchKernel)(
                        self.fns.quant_f16_nvfp4_2term,
                        1,
                        b,
                        1,
                        256,
                        1,
                        1,
                        0,
                        stream,
                        qparams.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "mg_quant_f16_to_nvfp4_2term",
                )?;
            }
            let mut b_arg = b as i32;
            let mut params: [*mut c_void; 14] = [
                (&mut w_ptr as *mut CUdeviceptr).cast(),
                (&mut s_ptr as *mut CUdeviceptr).cast(),
                (&mut sc2 as *mut f32).cast(),
                (&mut x0w as *mut CUdeviceptr).cast(),
                (&mut x0s as *mut CUdeviceptr).cast(),
                (&mut x0g as *mut CUdeviceptr).cast(),
                (&mut x1w as *mut CUdeviceptr).cast(),
                (&mut x1s as *mut CUdeviceptr).cast(),
                (&mut x1g as *mut CUdeviceptr).cast(),
                (&mut yp as *mut CUdeviceptr).cast(),
                (&mut m_arg as *mut i32).cast(),
                (&mut k_arg as *mut i32).cast(),
                (&mut b_arg as *mut i32).cast(),
                (&mut is_swiz as *mut i32).cast(),
            ];
            let (func, gx, gy, block_x, label) = if mg_is_w4a4_batch128_1236_ir(b as u64) {
                (
                    self.fns.nvfp4_w4a4_gemm_b128,
                    b.div_ceil(128),
                    (m as u32).div_ceil(128),
                    256u32,
                    "mg_nvfp4_w4a4_gemm_b128",
                )
            } else if mg_is_w4a4_batch32_1236_ir(b as u64) {
                // L2-resident weight reuse: `BM = 64`, `BN = 64`, `grid.x = B_tiles`, `grid.y = M_tiles`
                (
                    self.fns.nvfp4_w4a4_gemm_b64,
                    b.div_ceil(64),
                    (m as u32).div_ceil(64),
                    256u32,
                    "mg_nvfp4_w4a4_gemm_b64",
                )
            } else {
                (
                    self.fns.nvfp4_w4a4_gemm_b16,
                    (m as u32).div_ceil(32),
                    b.div_ceil(16),
                    128u32,
                    "mg_nvfp4_w4a4_gemm_b16",
                )
            };
            unsafe {
                check_cu(
                    (self.ctx.api.cuLaunchKernel)(
                        func,
                        gx,
                        gy,
                        1,
                        block_x,
                        1,
                        1,
                        0,
                        stream,
                        params.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    label,
                )?;
            }
            Ok(None)
        } else {
            let mut b_arg = b as i32;
            let mut params: [*mut c_void; 9] = [
                (&mut w_ptr as *mut CUdeviceptr).cast(),
                (&mut s_ptr as *mut CUdeviceptr).cast(),
                (&mut sc2 as *mut f32).cast(),
                (&mut xp as *mut CUdeviceptr).cast(),
                (&mut yp as *mut CUdeviceptr).cast(),
                (&mut m_arg as *mut i32).cast(),
                (&mut k_arg as *mut i32).cast(),
                (&mut b_arg as *mut i32).cast(),
                (&mut is_swiz as *mut i32).cast(),
            ];
            let grid_y = b.div_ceil(4);
            unsafe {
                check_cu(
                    (self.ctx.api.cuLaunchKernel)(
                        self.fns.nvfp4_gemm_b8,
                        grid_x,
                        grid_y,
                        1,
                        128,
                        1,
                        1,
                        0,
                        stream,
                        params.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "mg_nvfp4_gemm_b8_f32",
                )?;
            }
            Ok(None)
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_nvfp4_swiglu(
        &self,
        stream: CUstream,
        wg: &Nvfp4WeightGpu,
        wu: &Nvfp4WeightGpu,
        x_ptr: CUdeviceptr,
        mid_ptr: CUdeviceptr,
        m: i32,
        k: i32,
        b: u32,
    ) -> Result<(), String> {
        let mut wg_w = wg.weight.ptr;
        let mut wg_s = wg.scale.ptr;
        let mut wg_s2 = wg.scale2;
        let mut wu_w = wu.weight.ptr;
        let mut wu_s = wu.scale.ptr;
        let mut wu_s2 = wu.scale2;
        let mut xp = x_ptr;
        let mut mp = mid_ptr;
        let mut m_arg = m;
        let mut k_arg = k;
        let mut is_swiz = wg.is_swiz_i32();
        let grid_x = (m as u32).div_ceil(4);
        if mg_is_single_row_1236_ir(b as u64) {
            let mut params: [*mut c_void; 11] = [
                (&mut wg_w as *mut CUdeviceptr).cast(),
                (&mut wg_s as *mut CUdeviceptr).cast(),
                (&mut wg_s2 as *mut f32).cast(),
                (&mut wu_w as *mut CUdeviceptr).cast(),
                (&mut wu_s as *mut CUdeviceptr).cast(),
                (&mut wu_s2 as *mut f32).cast(),
                (&mut xp as *mut CUdeviceptr).cast(),
                (&mut mp as *mut CUdeviceptr).cast(),
                (&mut m_arg as *mut i32).cast(),
                (&mut k_arg as *mut i32).cast(),
                (&mut is_swiz as *mut i32).cast(),
            ];
            unsafe {
                check_cu(
                    (self.ctx.api.cuLaunchKernel)(
                        self.fns.nvfp4_swiglu,
                        grid_x,
                        1,
                        1,
                        128,
                        1,
                        1,
                        0,
                        stream,
                        params.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "mg_nvfp4_swiglu_gemv_f32",
                )
            }
        } else if mg_use_solo_w4a4_fused_1260_ir(b as u64) {
            let n_lt = mg_lt_pad16_v370_ir(b as u64) as u32;
            // At B=16, custom swiglu_b16 (132 us, 1,132 GB/s) beats 2x cuBLASLt (158 us); at B>=32, cuBLASLt (149 us) crushes b64 (222 us)!
            if mg_use_lt_swiglu_v370_ir(b as u64, m as u64, k as u64, self.chunk_cap as u64) {
                if let (Some(lt), Some(ws), Some(wg_sw_ptr), Some(wu_sw_ptr)) =
                    (&self.cublaslt, &self.lt_ws, wg.swiz_ptr(), wu.swiz_ptr())
                {
                    let b_pad128 = b.div_ceil(128) * 128;
                    let mut x0w = self.x0_u8.ptr;
                    let mut x0sw = self.x0_sc_swiz.ptr;
                    let mut x0g = self.x0_gs.ptr;
                    let mut b_arg = b as i32;
                    let mut qparams: [*mut c_void; 6] = [
                        (&mut xp as *mut CUdeviceptr).cast(),
                        (&mut x0w as *mut CUdeviceptr).cast(),
                        (&mut x0sw as *mut CUdeviceptr).cast(),
                        (&mut x0g as *mut CUdeviceptr).cast(),
                        (&mut k_arg as *mut i32).cast(),
                        (&mut b_arg as *mut i32).cast(),
                    ];
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuLaunchKernel)(
                                self.fns.quant_f16_to_nvfp4_swizzle,
                                1,
                                b_pad128,
                                1,
                                256,
                                1,
                                1,
                                0,
                                stream,
                                qparams.as_mut_ptr(),
                                core::ptr::null_mut(),
                            ),
                            "mg_quant_f16_to_nvfp4_swizzle(swiglu)",
                        )?;
                    }
                    let gate_slab = self.mlp_gu_bf16.ptr;
                    let up_slab = self.mlp_gu_bf16.ptr + (self.chunk_cap * MG_INTER * 2) as u64;
                    lt.gemm_nvfp4_bf16(
                        stream,
                        wg.weight.ptr,
                        wg_sw_ptr,
                        wg.scale2,
                        self.x0_u8.ptr,
                        self.x0_sc_swiz.ptr,
                        gate_slab,
                        ws.ptr,
                        m,
                        n_lt as i32,
                        k,
                    )?;
                    lt.gemm_nvfp4_bf16(
                        stream,
                        wu.weight.ptr,
                        wu_sw_ptr,
                        wu.scale2,
                        self.x0_u8.ptr,
                        self.x0_sc_swiz.ptr,
                        up_slab,
                        ws.ptr,
                        m,
                        n_lt as i32,
                        k,
                    )?;
                    let mut gp = gate_slab;
                    let mut up = up_slab;
                    let mut gs = self.x0_gs.ptr;
                    let mut sp: [*mut c_void; 6] = [
                        (&mut gp as *mut CUdeviceptr).cast(),
                        (&mut up as *mut CUdeviceptr).cast(),
                        (&mut gs as *mut CUdeviceptr).cast(),
                        (&mut mp as *mut CUdeviceptr).cast(),
                        (&mut m_arg as *mut i32).cast(),
                        (&mut b_arg as *mut i32).cast(),
                    ];
                    return unsafe {
                        check_cu(
                            (self.ctx.api.cuLaunchKernel)(
                                self.fns.bf16_swiglu_to_f16,
                                ((m as u32) / 8).div_ceil(256),
                                b,
                                1,
                                256,
                                1,
                                1,
                                0,
                                stream,
                                sp.as_mut_ptr(),
                                core::ptr::null_mut(),
                            ),
                            "mg_bf16_swiglu_to_f16",
                        )
                    };
                }
            }
            let mut x0w = self.x0_u8.ptr;
            let mut x0s = self.x0_sc.ptr;
            let mut x0g = self.x0_gs.ptr;
            // Issue #1248: `mg_nvfp4_w4a4_swiglu_{b16,b64,b128}` and cuBLASLt all discard `x1`.
            let mut x1w: CUdeviceptr = 0;
            let mut x1s: CUdeviceptr = 0;
            let mut x1g: CUdeviceptr = 0;
            let mut qparams: [*mut c_void; 8] = [
                (&mut xp as *mut CUdeviceptr).cast(),
                (&mut x0w as *mut CUdeviceptr).cast(),
                (&mut x0s as *mut CUdeviceptr).cast(),
                (&mut x0g as *mut CUdeviceptr).cast(),
                (&mut x1w as *mut CUdeviceptr).cast(),
                (&mut x1s as *mut CUdeviceptr).cast(),
                (&mut x1g as *mut CUdeviceptr).cast(),
                (&mut k_arg as *mut i32).cast(),
            ];
            unsafe {
                check_cu(
                    (self.ctx.api.cuLaunchKernel)(
                        self.fns.quant_f16_nvfp4_2term,
                        1,
                        b,
                        1,
                        256,
                        1,
                        1,
                        0,
                        stream,
                        qparams.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "mg_quant_f16_to_nvfp4_2term(swiglu)",
                )?;
            }
            let mut b_arg = b as i32;
            let mut params: [*mut c_void; 17] = [
                (&mut wg_w as *mut CUdeviceptr).cast(),
                (&mut wg_s as *mut CUdeviceptr).cast(),
                (&mut wg_s2 as *mut f32).cast(),
                (&mut wu_w as *mut CUdeviceptr).cast(),
                (&mut wu_s as *mut CUdeviceptr).cast(),
                (&mut wu_s2 as *mut f32).cast(),
                (&mut x0w as *mut CUdeviceptr).cast(),
                (&mut x0s as *mut CUdeviceptr).cast(),
                (&mut x0g as *mut CUdeviceptr).cast(),
                (&mut x1w as *mut CUdeviceptr).cast(),
                (&mut x1s as *mut CUdeviceptr).cast(),
                (&mut x1g as *mut CUdeviceptr).cast(),
                (&mut mp as *mut CUdeviceptr).cast(),
                (&mut m_arg as *mut i32).cast(),
                (&mut k_arg as *mut i32).cast(),
                (&mut b_arg as *mut i32).cast(),
                (&mut is_swiz as *mut i32).cast(),
            ];
            let (func, gx, gy, block_x, label) = if mg_is_w4a4_batch128_1236_ir(b as u64) {
                (
                    self.fns.nvfp4_w4a4_swiglu_b128,
                    b.div_ceil(128),
                    (m as u32).div_ceil(64),
                    256u32,
                    "mg_nvfp4_w4a4_swiglu_b128",
                )
            } else if mg_is_w4a4_batch32_1236_ir(b as u64) {
                (
                    self.fns.nvfp4_w4a4_swiglu_b64,
                    b.div_ceil(64),
                    (m as u32).div_ceil(64),
                    256u32,
                    "mg_nvfp4_w4a4_swiglu_b64",
                )
            } else {
                (
                    self.fns.nvfp4_w4a4_swiglu_b16,
                    (m as u32).div_ceil(32),
                    b.div_ceil(16),
                    128u32,
                    "mg_nvfp4_w4a4_swiglu_b16",
                )
            };
            unsafe {
                check_cu(
                    (self.ctx.api.cuLaunchKernel)(
                        func,
                        gx,
                        gy,
                        1,
                        block_x,
                        1,
                        1,
                        0,
                        stream,
                        params.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    label,
                )
            }
        } else {
            let mut b_arg = b as i32;
            let mut params: [*mut c_void; 12] = [
                (&mut wg_w as *mut CUdeviceptr).cast(),
                (&mut wg_s as *mut CUdeviceptr).cast(),
                (&mut wg_s2 as *mut f32).cast(),
                (&mut wu_w as *mut CUdeviceptr).cast(),
                (&mut wu_s as *mut CUdeviceptr).cast(),
                (&mut wu_s2 as *mut f32).cast(),
                (&mut xp as *mut CUdeviceptr).cast(),
                (&mut mp as *mut CUdeviceptr).cast(),
                (&mut m_arg as *mut i32).cast(),
                (&mut k_arg as *mut i32).cast(),
                (&mut b_arg as *mut i32).cast(),
                (&mut is_swiz as *mut i32).cast(),
            ];
            unsafe {
                check_cu(
                    (self.ctx.api.cuLaunchKernel)(
                        self.fns.nvfp4_swiglu_b8,
                        grid_x,
                        b.div_ceil(4),
                        1,
                        128,
                        1,
                        1,
                        0,
                        stream,
                        params.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "mg_nvfp4_swiglu_b8_f32",
                )
            }
        }
    }

    pub(crate) fn record_forward_on_stream(
        &self,
        stream: CUstream,
        b: usize,
        pos_base: i32, // >= 0 for prefill/verify chunk, -1 for device step_meta[1]
        tok_ids_ptr_opt: CUdeviceptr,
        run_lm_head: bool,
        advance_meta: i32,
    ) -> Result<(), String> {
        self.record_forward_on_stream_ex(
            stream,
            b,
            pos_base,
            tok_ids_ptr_opt,
            run_lm_head,
            advance_meta,
            0,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_forward_on_stream_ex(
        &self,
        stream: CUstream,
        b: usize,
        pos_base: i32, // >= 0 for prefill/verify chunk, -1 for device step_meta[1]
        tok_ids_ptr_opt: CUdeviceptr,
        run_lm_head: bool,
        advance_meta: i32,
        kv_slot: usize,
        batched_slots: bool,
    ) -> Result<(), String> {
        self.record_forward_on_stream_ex2(
            stream,
            b,
            pos_base,
            tok_ids_ptr_opt,
            run_lm_head,
            advance_meta,
            kv_slot,
            batched_slots,
            true,
            false,
            false,
        )
    }
}
