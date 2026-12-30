//! Issue `#1682`: Multi-Slot (`C = 2..16`) Recurrent GDP, Conv1d & `K`-Loop GQA KV State Pool
//! and `100% 0-ULP` CUDA-Graph Batched Decode for `LoopGdpGqaEngine` (`Dory2GpuEngine`).

use core::ffi::c_void;
use std::collections::HashMap;

use crate::cuda_ffi::{check_cu, CUdeviceptr, CapturedGraphExec, DeviceBuf};
use crate::generated_low_ir::{
    dory2_attn_slot_idx_1423_ir, dory2_gdp_slot_idx_1423_ir, dory2_gqa3_splits_for_tier_1452_ir,
    dory2_multislot_attn_flat_idx_1682_ir, dory2_multislot_clamp_seqs_1682_ir,
    dory2_multislot_ctx_cap_1682_ir, dory2_multislot_gdp_flat_idx_1682_ir,
};
use crate::generated_spec::{
    DORY2_ATTN_HEADS_1423_SSOT, DORY2_ATTN_HEAD_DIM_1423_SSOT, DORY2_ATTN_KV_HEADS_1423_SSOT,
    DORY2_GDP6_CTA_TOTAL_1446_SSOT, DORY2_GDP_V_HEADS_1423_SSOT, DORY2_GQA3_CTA_TOTAL_1446_SSOT,
    DORY2_GQA3_MAX_SPLITS_1452_SSOT, DORY2_INPUT_LAYERS_1423_SSOT, DORY2_MAX_SEQ_SLOTS_1682_SSOT,
    DORY2_PHYS_LAYERS_1423_SSOT, DORY2_Q8_BLOCK_1423_SSOT, DORY2_RECURRENT_LAYERS_1423_SSOT,
    DORY2_TARGET_ATTN_SLOTS_1682_SSOT, DORY2_TARGET_GDP_SLOTS_1682_SSOT,
    DORY2_TOTAL_ATTN_SLOTS_1423_SSOT,
};

use super::{
    rec_cond_slot, Dory2KvMode, Dory2Layer, Dory2Linear, Dory2Mixer, LoopGdpGqaEngine,
    DORY2_CONV_CH, DORY2_CONV_STATE_FLOATS, DORY2_D, DORY2_FFN, DORY2_GDP_STATE_FLOATS,
    DORY2_MAX_VERIFY_B, DORY2_RANK, DORY2_VOCAB,
};

pub(crate) struct Dory2ExtraSlotBank {
    pub(crate) gdp_state: Vec<DeviceBuf>,
    pub(crate) conv_state: Vec<DeviceBuf>,
    pub(crate) k_cache: Vec<DeviceBuf>,
    pub(crate) v_cache: Vec<DeviceBuf>,
}

pub(crate) struct Dory2MultiSlotPool {
    pub(crate) max_slots: usize,
    pub(crate) slot_max_ctx: usize,
    pub(crate) slot_pos: Vec<usize>,
    pub(crate) extra_slots: Vec<Dory2ExtraSlotBank>,
    pub(crate) conv_ptrs_dev: DeviceBuf,
    pub(crate) gdp_ptrs_dev: DeviceBuf,
    pub(crate) k_ptrs_dev: DeviceBuf,
    pub(crate) v_ptrs_dev: DeviceBuf,
    /// Packed `3 × 16` `i32` control block (`192 B`):
    /// `[0..64)`: `tok_ids[0..16]`, `[64..128)`: `slot_ids[0..16]`, `[128..192)`: `slot_pos[0..16]`.
    pub(crate) step_ctrl_dev: DeviceBuf,
    pub(crate) decode_graphs: HashMap<(usize, usize, Dory2KvMode, u8), CapturedGraphExec>,
}

struct SlotZeroSwapGuard<'a> {
    eng: &'a mut LoopGdpGqaEngine,
    slot: usize,
    saved_pos: usize,
    saved_loops: usize,
    saved_kv_mode: Dory2KvMode,
}

impl<'a> SlotZeroSwapGuard<'a> {
    fn enter(
        eng: &'a mut LoopGdpGqaEngine,
        slot: usize,
        num_loops: usize,
        kv_mode: Dory2KvMode,
    ) -> Self {
        let saved_pos = eng.pos;
        let saved_loops = eng.num_loops;
        let saved_kv_mode = eng.kv_mode;
        if slot > 0 {
            if let Some(ref mut pool) = eng.multislot_pool {
                let bank = &mut pool.extra_slots[slot - 1];
                for g in 0..DORY2_TARGET_GDP_SLOTS_1682_SSOT {
                    std::mem::swap(&mut eng.gdp_state[g], &mut bank.gdp_state[g]);
                    std::mem::swap(&mut eng.conv_state[g], &mut bank.conv_state[g]);
                }
                for a in 0..DORY2_TARGET_ATTN_SLOTS_1682_SSOT {
                    std::mem::swap(&mut eng.k_cache[a], &mut bank.k_cache[a]);
                    std::mem::swap(&mut eng.v_cache[a], &mut bank.v_cache[a]);
                }
            }
        }
        eng.num_loops = num_loops;
        eng.kv_mode = kv_mode;
        eng.pos = 0;
        Self {
            eng,
            slot,
            saved_pos,
            saved_loops,
            saved_kv_mode,
        }
    }
}

impl Drop for SlotZeroSwapGuard<'_> {
    fn drop(&mut self) {
        if self.slot > 0 {
            if let Some(ref mut pool) = self.eng.multislot_pool {
                let bank = &mut pool.extra_slots[self.slot - 1];
                for g in 0..DORY2_TARGET_GDP_SLOTS_1682_SSOT {
                    std::mem::swap(&mut self.eng.gdp_state[g], &mut bank.gdp_state[g]);
                    std::mem::swap(&mut self.eng.conv_state[g], &mut bank.conv_state[g]);
                }
                for a in 0..DORY2_TARGET_ATTN_SLOTS_1682_SSOT {
                    std::mem::swap(&mut self.eng.k_cache[a], &mut bank.k_cache[a]);
                    std::mem::swap(&mut self.eng.v_cache[a], &mut bank.v_cache[a]);
                }
            }
        }
        self.eng.pos = self.saved_pos;
        self.eng.num_loops = self.saved_loops;
        self.eng.kv_mode = self.saved_kv_mode;
    }
}

impl LoopGdpGqaEngine {
    #[inline]
    pub fn max_slots(&self) -> usize {
        self.multislot_pool.as_ref().map_or(1, |p| p.max_slots)
    }

    #[inline]
    pub fn slot_max_ctx(&self) -> usize {
        self.multislot_pool
            .as_ref()
            .map_or(self.max_ctx, |p| p.slot_max_ctx)
    }

    #[inline]
    pub fn slot_pos(&self, slot: usize) -> usize {
        match &self.multislot_pool {
            Some(p) => p.slot_pos.get(slot).copied().unwrap_or(0),
            None => {
                if slot == 0 {
                    self.pos
                } else {
                    0
                }
            }
        }
    }

    /// Initializes `seqs` (`1..=16`) independent target recurrent GDP + Conv + `K`-loop GQA KV
    /// sequence slots (Slot `0` reuses `self.{gdp_state,conv_state}[0..56]` and
    /// `self.{k_cache,v_cache}[0..15]`; Slots `1..seqs-1` allocate disjoint device banks bounded
    /// by Lean-verified `dory2_multislot_ctx_cap_1682_ir`).
    pub fn init_slots(&mut self, seqs: usize) -> Result<usize, String> {
        self.ctx.bind_current()?;
        let clamped = dory2_multislot_clamp_seqs_1682_ir(seqs as u64) as usize;
        self.multislot_pool = None;
        if clamped <= 1 {
            return Ok(self.max_ctx);
        }

        let (free_before, _) = self.ctx.mem_info()?;
        let cur_kv_slot0_bytes = (DORY2_TOTAL_ATTN_SLOTS_1423_SSOT
            * self.max_ctx
            * DORY2_ATTN_KV_HEADS_1423_SSOT
            * DORY2_ATTN_HEAD_DIM_1423_SSOT
            * 4) as u64;
        // First estimate cap accounting for any reclaimable Slot-0 KV excess if `self.max_ctx` was 32K.
        let prelim_cap = dory2_multislot_ctx_cap_1682_ir(
            self.max_ctx as u64,
            clamped as u64,
            (free_before as u64).saturating_add(cur_kv_slot0_bytes / 2),
        ) as usize;
        if prelim_cap < self.max_ctx {
            let new_kv_bytes =
                prelim_cap * DORY2_ATTN_KV_HEADS_1423_SSOT * DORY2_ATTN_HEAD_DIM_1423_SSOT * 2;
            self.k_cache.clear();
            self.v_cache.clear();
            for _ in 0..crate::generated_spec::DORY2_TOTAL_ATTN_SLOTS_1423_SSOT {
                self.k_cache
                    .push(DeviceBuf::alloc_zeroed(&self.ctx, new_kv_bytes)?);
                self.v_cache
                    .push(DeviceBuf::alloc_zeroed(&self.ctx, new_kv_bytes)?);
            }
            self.max_ctx = prelim_cap;
            self.solo_graphs.clear();
            self.masked_solo_graphs.clear();
            self.spec_round_graphs.clear();
            self.suffix_verify_graphs.clear();
            self.catchup_graphs.clear();
            self.rollback_graphs.clear();
        }

        let (free_now, total_vram) = self.ctx.mem_info()?;
        let slot_max_ctx =
            dory2_multislot_ctx_cap_1682_ir(self.max_ctx as u64, clamped as u64, free_now as u64)
                as usize;
        if slot_max_ctx < self.max_ctx {
            let new_kv_bytes =
                slot_max_ctx * DORY2_ATTN_KV_HEADS_1423_SSOT * DORY2_ATTN_HEAD_DIM_1423_SSOT * 2;
            self.k_cache.clear();
            self.v_cache.clear();
            for _ in 0..crate::generated_spec::DORY2_TOTAL_ATTN_SLOTS_1423_SSOT {
                self.k_cache
                    .push(DeviceBuf::alloc_zeroed(&self.ctx, new_kv_bytes)?);
                self.v_cache
                    .push(DeviceBuf::alloc_zeroed(&self.ctx, new_kv_bytes)?);
            }
            self.max_ctx = slot_max_ctx;
        }

        if clamped > DORY2_MAX_VERIFY_B {
            self.logits_buf = DeviceBuf::alloc_zeroed(&self.ctx, clamped * DORY2_VOCAB * 4)?;
            self.argmax_vals = DeviceBuf::alloc_zeroed(&self.ctx, clamped * 128 * 4)?;
            self.argmax_ids = DeviceBuf::alloc_zeroed(&self.ctx, clamped * 128 * 4)?;
            self.target_toks_dev = DeviceBuf::alloc_zeroed(&self.ctx, clamped * 4)?;
            self.gqa_part_o = DeviceBuf::alloc_zeroed(
                &self.ctx,
                clamped
                    * DORY2_ATTN_HEADS_1423_SSOT
                    * DORY2_GQA3_MAX_SPLITS_1452_SSOT
                    * DORY2_ATTN_HEAD_DIM_1423_SSOT
                    * 4,
            )?;
            self.gqa_part_ml = DeviceBuf::alloc_zeroed(
                &self.ctx,
                clamped * DORY2_ATTN_HEADS_1423_SSOT * DORY2_GQA3_MAX_SPLITS_1452_SSOT * 2 * 4,
            )?;
        }

        let kv_bytes_per_slot =
            slot_max_ctx * DORY2_ATTN_KV_HEADS_1423_SSOT * DORY2_ATTN_HEAD_DIM_1423_SSOT * 2;
        let mut extra_slots = Vec::with_capacity(clamped - 1);
        for _ in 1..clamped {
            let mut gdp_state = Vec::with_capacity(DORY2_TARGET_GDP_SLOTS_1682_SSOT);
            let mut conv_state = Vec::with_capacity(DORY2_TARGET_GDP_SLOTS_1682_SSOT);
            for _ in 0..DORY2_TARGET_GDP_SLOTS_1682_SSOT {
                gdp_state.push(DeviceBuf::alloc_zeroed(
                    &self.ctx,
                    DORY2_GDP_STATE_FLOATS * 4,
                )?);
                conv_state.push(DeviceBuf::alloc_zeroed(
                    &self.ctx,
                    DORY2_CONV_STATE_FLOATS * 4,
                )?);
            }
            let mut k_cache = Vec::with_capacity(DORY2_TARGET_ATTN_SLOTS_1682_SSOT);
            let mut v_cache = Vec::with_capacity(DORY2_TARGET_ATTN_SLOTS_1682_SSOT);
            for _ in 0..DORY2_TARGET_ATTN_SLOTS_1682_SSOT {
                k_cache.push(DeviceBuf::alloc_zeroed(&self.ctx, kv_bytes_per_slot)?);
                v_cache.push(DeviceBuf::alloc_zeroed(&self.ctx, kv_bytes_per_slot)?);
            }
            extra_slots.push(Dory2ExtraSlotBank {
                gdp_state,
                conv_state,
                k_cache,
                v_cache,
            });
        }

        let mut host_conv_ptrs = vec![0u64; clamped * DORY2_TARGET_GDP_SLOTS_1682_SSOT];
        let mut host_gdp_ptrs = vec![0u64; clamped * DORY2_TARGET_GDP_SLOTS_1682_SSOT];
        let mut host_k_ptrs = vec![0u64; clamped * DORY2_TARGET_ATTN_SLOTS_1682_SSOT];
        let mut host_v_ptrs = vec![0u64; clamped * DORY2_TARGET_ATTN_SLOTS_1682_SSOT];
        for s in 0..clamped {
            for g in 0..DORY2_TARGET_GDP_SLOTS_1682_SSOT {
                let idx = dory2_multislot_gdp_flat_idx_1682_ir(s as u64, g as u64) as usize;
                if s == 0 {
                    host_conv_ptrs[idx] = self.conv_state[g].ptr;
                    host_gdp_ptrs[idx] = self.gdp_state[g].ptr;
                } else {
                    host_conv_ptrs[idx] = extra_slots[s - 1].conv_state[g].ptr;
                    host_gdp_ptrs[idx] = extra_slots[s - 1].gdp_state[g].ptr;
                }
            }
            for a in 0..DORY2_TARGET_ATTN_SLOTS_1682_SSOT {
                let idx = dory2_multislot_attn_flat_idx_1682_ir(s as u64, a as u64) as usize;
                if s == 0 {
                    host_k_ptrs[idx] = self.k_cache[a].ptr;
                    host_v_ptrs[idx] = self.v_cache[a].ptr;
                } else {
                    host_k_ptrs[idx] = extra_slots[s - 1].k_cache[a].ptr;
                    host_v_ptrs[idx] = extra_slots[s - 1].v_cache[a].ptr;
                }
            }
        }

        let upload_u64 = |slice: &[u64]| -> Result<DeviceBuf, String> {
            let buf = DeviceBuf::alloc_zeroed(&self.ctx, slice.len() * 8)?;
            let bytes = unsafe {
                core::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), slice.len() * 8)
            };
            buf.copy_from_host_bytes_fenced(bytes)?;
            Ok(buf)
        };
        let conv_ptrs_dev = upload_u64(&host_conv_ptrs)?;
        let gdp_ptrs_dev = upload_u64(&host_gdp_ptrs)?;
        let k_ptrs_dev = upload_u64(&host_k_ptrs)?;
        let v_ptrs_dev = upload_u64(&host_v_ptrs)?;
        let step_ctrl_dev =
            DeviceBuf::alloc_zeroed(&self.ctx, DORY2_MAX_SEQ_SLOTS_1682_SSOT * 3 * 4)?;

        self.ctx.sync_compute()?;
        let (free_after, _) = self.ctx.mem_info().unwrap_or((0, total_vram));
        eprintln!(
            "[dory2] initialized C={clamped} multi-slot pool (slot_max_ctx={slot_max_ctx}, free={:.2}/{:.2} GiB)",
            free_after as f64 / (1024.0 * 1024.0 * 1024.0),
            total_vram as f64 / (1024.0 * 1024.0 * 1024.0),
        );

        self.multislot_pool = Some(Dory2MultiSlotPool {
            max_slots: clamped,
            slot_max_ctx,
            slot_pos: vec![0; clamped],
            extra_slots,
            conv_ptrs_dev,
            gdp_ptrs_dev,
            k_ptrs_dev,
            v_ptrs_dev,
            step_ctrl_dev,
            decode_graphs: HashMap::new(),
        });
        Ok(slot_max_ctx)
    }

    /// Zeroes only `slot`'s `56` target GDP and `56` target Conv state buffers (`0` cross-slot touch).
    pub fn reset_slot(&mut self, slot: usize) -> Result<(), String> {
        self.ctx.bind_current()?;
        if self.multislot_pool.is_none() {
            if slot != 0 {
                return Err(format!("reset_slot({slot}) called without init_slots"));
            }
            return self.reset();
        }
        let max_slots = self.max_slots();
        if slot >= max_slots {
            return Err(format!("slot {slot} >= max_slots {max_slots}"));
        }
        let stream = self.ctx.compute_stream;
        if slot == 0 {
            for g in 0..DORY2_TARGET_GDP_SLOTS_1682_SSOT {
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemsetD32Async)(
                            self.gdp_state[g].ptr,
                            0,
                            self.gdp_state[g].byte_len / 4,
                            stream,
                        ),
                        "dory2 reset_slot(0) gdp",
                    )?;
                    check_cu(
                        (self.ctx.api.cuMemsetD32Async)(
                            self.conv_state[g].ptr,
                            0,
                            self.conv_state[g].byte_len / 4,
                            stream,
                        ),
                        "dory2 reset_slot(0) conv",
                    )?;
                }
            }
        } else if let Some(ref pool) = self.multislot_pool {
            let bank = &pool.extra_slots[slot - 1];
            for g in 0..DORY2_TARGET_GDP_SLOTS_1682_SSOT {
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemsetD32Async)(
                            bank.gdp_state[g].ptr,
                            0,
                            bank.gdp_state[g].byte_len / 4,
                            stream,
                        ),
                        "dory2 reset_slot gdp",
                    )?;
                    check_cu(
                        (self.ctx.api.cuMemsetD32Async)(
                            bank.conv_state[g].ptr,
                            0,
                            bank.conv_state[g].byte_len / 4,
                            stream,
                        ),
                        "dory2 reset_slot conv",
                    )?;
                }
            }
        }
        self.ctx.sync_compute()?;
        if let Some(ref mut pool) = self.multislot_pool {
            pool.slot_pos[slot] = 0;
        }
        Ok(())
    }

    /// Prefills `prompt_ids` into `slot` using the full `#1452` Spatial Conv1d + WY-GDP +
    /// `BQ=64` TC FA2 prefill pipeline via a zero-copy RAII buffer-handle swap (`100% 0-ULP`
    /// identical to `C = 1` `prefill_tokens(prompt_ids, false)`), preserving all sibling slots!
    pub fn prefill_slot(
        &mut self,
        slot: usize,
        prompt_ids: &[u32],
        num_loops: usize,
        kv_mode: Dory2KvMode,
        need_logits: bool,
    ) -> Result<(u32, Option<Vec<f32>>), String> {
        self.ctx.bind_current()?;
        if prompt_ids.is_empty() {
            return Err("Dory2 prefill_slot: empty prompt".into());
        }
        if prompt_ids.len() >= self.max_ctx {
            return Err(format!(
                "prompt len {} exceeds slot max_ctx {}",
                prompt_ids.len(),
                self.max_ctx
            ));
        }
        let max_slots = self.max_slots();
        if slot >= max_slots {
            return Err(format!(
                "prefill_slot: slot {slot} >= max_slots {max_slots}"
            ));
        }
        self.reset_slot(slot)?;

        let (first_tok, logits_opt) = {
            let guard = SlotZeroSwapGuard::enter(self, slot, num_loops, kv_mode);
            let (tok, _) = guard
                .eng
                .prefill_tail_tokens_with_row6_save_1496(prompt_ids, 0, false, None)?;
            let logits = if need_logits {
                Some(guard.eng.read_logits_row(0)?)
            } else {
                None
            };
            (tok, logits)
        };

        if let Some(ref mut pool) = self.multislot_pool {
            pool.slot_pos[slot] = prompt_ids.len();
        } else {
            self.pos = prompt_ids.len();
        }
        Ok((first_tok, logits_opt))
    }

    /// Reads row `row` (`0..max_slots`) of `self.logits_buf` (`DORY2_VOCAB` FP32 floats) to host.
    pub fn read_logits_row(&self, row: usize) -> Result<Vec<f32>, String> {
        let byte_off = row
            .checked_mul(DORY2_VOCAB * 4)
            .ok_or_else(|| "read_logits_row overflow".to_string())?;
        if byte_off + DORY2_VOCAB * 4 > self.logits_buf.byte_len {
            return Err(format!(
                "read_logits_row({row}) out of bounds (byte_len={})",
                self.logits_buf.byte_len
            ));
        }
        self.ctx.sync_compute()?;
        let mut out = vec![0.0_f32; DORY2_VOCAB];
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoH_v2)(
                    out.as_mut_ptr().cast(),
                    self.logits_buf.ptr + byte_off as u64,
                    DORY2_VOCAB * 4,
                ),
                "dory2 read_logits_row",
            )?;
        }
        Ok(out)
    }

    /// Batched `C = 1..=16` (`b = slots.len()`) 1-token-per-slot decode step sharing every Q8 &
    /// BF16 weight tensor across all `b` active sequence slots (`100% 0-ULP` bit-exact with `C = 1`
    /// `forward_token`, CUDA Graph accelerated!).
    pub fn decode_batch_slots(
        &mut self,
        slots: &[usize],
        toks: &[u32],
        num_loops: usize,
        kv_mode: Dory2KvMode,
    ) -> Result<Vec<u32>, String> {
        self.ctx.bind_current()?;
        let b = slots.len();
        if b == 0 {
            return Ok(Vec::new());
        }
        if b != toks.len() {
            return Err(format!(
                "decode_batch_slots: slots.len()={b} != toks.len()={}",
                toks.len()
            ));
        }
        let max_slots = self.max_slots();
        if b > max_slots || b > DORY2_MAX_SEQ_SLOTS_1682_SSOT {
            return Err(format!(
                "decode_batch_slots: batch {b} > max_slots {max_slots}"
            ));
        }
        if self.multislot_pool.is_none() {
            if b == 1 && slots[0] == 0 {
                self.num_loops = num_loops;
                self.kv_mode = kv_mode;
                return Ok(vec![self.forward_token(toks[0])?]);
            }
            return Err("decode_batch_slots requires init_slots(>= 2)".into());
        }

        let mut ctrl = [0i32; DORY2_MAX_SEQ_SLOTS_1682_SSOT * 3];
        let mut max_tier = 0u8;
        let step_ctrl_ptr = {
            let pool = self.multislot_pool.as_ref().unwrap();
            for i in 0..b {
                let s = slots[i];
                if s >= pool.max_slots {
                    return Err(format!("slot {s} >= max_slots {}", pool.max_slots));
                }
                for &prev in &slots[..i] {
                    if prev == s {
                        return Err(format!("duplicate slot {s} in decode_batch_slots"));
                    }
                }
                let p = pool.slot_pos[s];
                if p + 1 >= self.max_ctx {
                    return Err(format!(
                        "Dory2 slot {s} context limit reached ({p} >= {})",
                        self.max_ctx
                    ));
                }
                max_tier = max_tier.max(Self::gqa_tier_for_pos(p));
                ctrl[i] = toks[i] as i32;
                ctrl[DORY2_MAX_SEQ_SLOTS_1682_SSOT + i] = s as i32;
                ctrl[DORY2_MAX_SEQ_SLOTS_1682_SSOT * 2 + i] = p as i32;
            }
            pool.step_ctrl_dev.ptr
        };

        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    step_ctrl_ptr,
                    ctrl.as_ptr().cast(),
                    core::mem::size_of_val(&ctrl),
                    self.ctx.compute_stream,
                ),
                "dory2 multislot ctrl h2d",
            )?;
        }

        if self.use_cuda_graphs {
            let key = (b, num_loops, kv_mode, max_tier);
            let need_capture = !self
                .multislot_pool
                .as_ref()
                .unwrap()
                .decode_graphs
                .contains_key(&key);
            if need_capture {
                self.ctx.sync_compute()?;
                let g = CapturedGraphExec::capture(&self.ctx, |_stream| {
                    self.record_multislot_step_1682(b, num_loops, kv_mode, max_tier)
                })?;
                self.multislot_pool
                    .as_mut()
                    .unwrap()
                    .decode_graphs
                    .insert(key, g);
            }
            self.multislot_pool
                .as_ref()
                .unwrap()
                .decode_graphs
                .get(&key)
                .unwrap()
                .replay()?;
        } else {
            self.record_multislot_step_1682(b, num_loops, kv_mode, max_tier)?;
        }

        self.ctx.sync_compute()?;
        let mut out_ids = vec![0i32; b];
        let id_bytes =
            unsafe { core::slice::from_raw_parts_mut(out_ids.as_mut_ptr().cast::<u8>(), b * 4) };
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoH_v2)(
                    id_bytes.as_mut_ptr().cast(),
                    self.target_toks_dev.ptr,
                    b * 4,
                ),
                "dory2 multislot argmax d2h",
            )?;
        }
        if let Some(ref mut pool) = self.multislot_pool {
            for &s in slots {
                pool.slot_pos[s] += 1;
            }
        }
        self.logits_valid = true;
        Ok(out_ids.into_iter().map(|i| i as u32).collect())
    }

    fn record_multislot_step_1682(
        &self,
        b: usize,
        num_loops: usize,
        kv_mode: Dory2KvMode,
        max_tier: u8,
    ) -> Result<(), String> {
        let pool = self
            .multislot_pool
            .as_ref()
            .ok_or_else(|| "multislot_pool uninitialized".to_string())?;
        let tok_ptr = pool.step_ctrl_dev.ptr;
        let slot_ids_ptr = pool.step_ctrl_dev.ptr + (DORY2_MAX_SEQ_SLOTS_1682_SSOT * 4) as u64;
        let slot_pos_ptr = pool.step_ctrl_dev.ptr + (DORY2_MAX_SEQ_SLOTS_1682_SSOT * 8) as u64;
        let stream = self.ctx.compute_stream;
        let max_splits = dory2_gqa3_splits_for_tier_1452_ir(max_tier as u64) as i32;

        // 1. Embedding + Input 14 layers (`0..14`)
        match &self.embed {
            Dory2Linear::Q8Split {
                w_i8, w_scale_f16, ..
            } => {
                let mut pw = w_i8.ptr;
                let mut pws = w_scale_f16.ptr;
                let mut pt = tok_ptr;
                let mut po = self.h_in_buf.ptr;
                let mut pb = b as i32;
                let mut pd = DORY2_D as i32;
                let mut args: [*mut c_void; 6] = [
                    (&mut pw as *mut CUdeviceptr).cast(),
                    (&mut pws as *mut CUdeviceptr).cast(),
                    (&mut pt as *mut CUdeviceptr).cast(),
                    (&mut po as *mut CUdeviceptr).cast(),
                    (&mut pb as *mut i32).cast(),
                    (&mut pd as *mut i32).cast(),
                ];
                unsafe {
                    self.launch(
                        self.fns.embed_q8_f32,
                        ((DORY2_D as u32).div_ceil(256), b as u32, 1),
                        (256, 1, 1),
                        &mut args,
                        stream,
                    )?;
                }
            }
            Dory2Linear::Bf16 { w_bf16, .. } => {
                let mut pw = w_bf16.ptr;
                let mut pt = tok_ptr;
                let mut po = self.h_in_buf.ptr;
                let mut pb = b as i32;
                let mut pd = DORY2_D as i32;
                let mut args: [*mut c_void; 5] = [
                    (&mut pw as *mut CUdeviceptr).cast(),
                    (&mut pt as *mut CUdeviceptr).cast(),
                    (&mut po as *mut CUdeviceptr).cast(),
                    (&mut pb as *mut i32).cast(),
                    (&mut pd as *mut i32).cast(),
                ];
                unsafe {
                    self.launch(
                        self.fns.embed_bf16_f32,
                        ((DORY2_D as u32).div_ceil(256), b as u32, 1),
                        (256, 1, 1),
                        &mut args,
                        stream,
                    )?;
                }
            }
        }
        for l in 0..DORY2_INPUT_LAYERS_1423_SSOT {
            self.run_layer_multislot_1682(
                &self.layers[l],
                self.h_in_buf.ptr,
                b,
                slot_ids_ptr,
                slot_pos_ptr,
                max_splits,
                kv_mode,
                0,
                1,
                0,
            )?;
        }

        // 2. Recurrent 24 layers × `num_loops`
        let rec_start = DORY2_INPUT_LAYERS_1423_SSOT;
        let rec_end = rec_start + DORY2_RECURRENT_LAYERS_1423_SSOT;
        for lk in 0..num_loops {
            let cslot = rec_cond_slot(num_loops, lk);
            let off_d = (cslot * DORY2_D * 4) as u64;
            if lk == 0 {
                let mut ph = self.h_in_buf.ptr;
                let mut ps = self.state_s_buf.ptr;
                let mut pxin = self.x_in_buf.ptr;
                let mut px = self.x_buf.ptr;
                let mut tot = (b * DORY2_D) as i32;
                let mut args: [*mut c_void; 5] = [
                    (&mut ph as *mut CUdeviceptr).cast(),
                    (&mut ps as *mut CUdeviceptr).cast(),
                    (&mut pxin as *mut CUdeviceptr).cast(),
                    (&mut px as *mut CUdeviceptr).cast(),
                    (&mut tot as *mut i32).cast(),
                ];
                unsafe {
                    self.launch(
                        self.fns.seam_init_k0_f32,
                        ((tot as u32).div_ceil(256), 1, 1),
                        (256, 1, 1),
                        &mut args,
                        stream,
                    )?;
                }
            } else {
                let mut ps = self.state_s_buf.ptr;
                let mut phin = self.h_in_buf.ptr;
                let mut pxin = self.x_in_buf.ptr;
                let mut penw = self.seams.entry_norm_w.ptr;
                let mut peg = self.seams.ent_gamma_1p.ptr + off_d;
                let mut peb = self.seams.ent_beta.ptr + off_d;
                let mut pem = self.seams.ent_mix.ptr + off_d;
                let mut pz = self.x_buf.ptr;
                let mut pb = b as i32;
                let mut pd = DORY2_D as i32;
                let mut peps = self.rms_eps;
                let mut args: [*mut c_void; 11] = [
                    (&mut ps as *mut CUdeviceptr).cast(),
                    (&mut phin as *mut CUdeviceptr).cast(),
                    (&mut pxin as *mut CUdeviceptr).cast(),
                    (&mut penw as *mut CUdeviceptr).cast(),
                    (&mut peg as *mut CUdeviceptr).cast(),
                    (&mut peb as *mut CUdeviceptr).cast(),
                    (&mut pem as *mut CUdeviceptr).cast(),
                    (&mut pz as *mut CUdeviceptr).cast(),
                    (&mut pb as *mut i32).cast(),
                    (&mut pd as *mut i32).cast(),
                    (&mut peps as *mut f32).cast(),
                ];
                unsafe {
                    self.launch(
                        self.fns.seam_entry_f32,
                        (b as u32, 1, 1),
                        (512, 1, 1),
                        &mut args,
                        stream,
                    )?;
                }
            }

            for l in rec_start..rec_end {
                self.run_layer_multislot_1682(
                    &self.layers[l],
                    self.x_buf.ptr,
                    b,
                    slot_ids_ptr,
                    slot_pos_ptr,
                    max_splits,
                    kv_mode,
                    lk,
                    num_loops,
                    cslot,
                )?;
            }

            // 16× weight-shared `0-ULP` BF16 `state_update_w * x_in + b_upd` + Seam Exit!
            let mut pw = self.seams.state_update_w.ptr;
            let mut pbias = self.seams.state_update_b.ptr;
            let mut px = self.x_in_buf.ptr;
            let mut ps = self.state_s_buf.ptr;
            let mut pr = self.x_buf.ptr;
            let mut pa = self.seams.state_alpha_sp.ptr;
            let mut pex = self.seams.exit_gate.ptr + off_d;
            let mut pb = b as i32;
            let mut pd = DORY2_D as i32;
            let mut args: [*mut c_void; 9] = [
                (&mut pw as *mut CUdeviceptr).cast(),
                (&mut pbias as *mut CUdeviceptr).cast(),
                (&mut px as *mut CUdeviceptr).cast(),
                (&mut ps as *mut CUdeviceptr).cast(),
                (&mut pr as *mut CUdeviceptr).cast(),
                (&mut pa as *mut CUdeviceptr).cast(),
                (&mut pex as *mut CUdeviceptr).cast(),
                (&mut pb as *mut i32).cast(),
                (&mut pd as *mut i32).cast(),
            ];
            unsafe {
                if b == 1 {
                    self.launch(
                        self.fns.bf16_state_update_exit_f32,
                        ((DORY2_D as u32).div_ceil(8), 1, 1),
                        (256, 1, 1),
                        &mut args,
                        stream,
                    )?;
                } else {
                    self.launch(
                        self.fns.bf16_state_update_exit_b16_1682_f32,
                        ((DORY2_D as u32).div_ceil(8), 1, 1),
                        (256, 1, 1),
                        &mut args,
                        stream,
                    )?;
                }
            }
        }

        // 3. Output 14 layers (`38..52`)
        let out_cslot = num_loops - 1;
        for l in rec_end..DORY2_PHYS_LAYERS_1423_SSOT {
            self.run_layer_multislot_1682(
                &self.layers[l],
                self.state_s_buf.ptr,
                b,
                slot_ids_ptr,
                slot_pos_ptr,
                max_splits,
                kv_mode,
                0,
                num_loops,
                out_cslot,
            )?;
        }

        // 4. Final RMSNorm + `0-ULP` weight-shared LM Head + 2-Stage GPU Argmax (`<= 64 B` output)
        let lm_is_q8 = matches!(self.lm_head, Dory2Linear::Q8Split { .. });
        {
            let mut px = self.state_s_buf.ptr;
            let mut pnw = self.output_norm_w.ptr;
            let mut pg: CUdeviceptr = 0;
            let mut pbt: CUdeviceptr = 0;
            let mut po = self.u_buf.ptr;
            let mut pqi = if lm_is_q8 { self.q8_x_i8.ptr } else { 0 };
            let mut pqs = if lm_is_q8 { self.q8_x_scale.ptr } else { 0 };
            let mut pb = b as i32;
            let mut pd = DORY2_D as i32;
            let mut peps = self.rms_eps;
            let mut args: [*mut c_void; 10] = [
                (&mut px as *mut CUdeviceptr).cast(),
                (&mut pnw as *mut CUdeviceptr).cast(),
                (&mut pg as *mut CUdeviceptr).cast(),
                (&mut pbt as *mut CUdeviceptr).cast(),
                (&mut po as *mut CUdeviceptr).cast(),
                (&mut pqi as *mut CUdeviceptr).cast(),
                (&mut pqs as *mut CUdeviceptr).cast(),
                (&mut pb as *mut i32).cast(),
                (&mut pd as *mut i32).cast(),
                (&mut peps as *mut f32).cast(),
            ];
            unsafe {
                self.launch(
                    self.fns.rmsnorm_adaln_q8_f32,
                    (b as u32, 1, 1),
                    (512, 1, 1),
                    &mut args,
                    stream,
                )?;
            }
        }
        self.run_linear_multislot_1682(
            &self.lm_head,
            self.u_buf.ptr,
            self.logits_buf.ptr,
            0,
            b,
            0,
            lm_is_q8,
        )?;
        self.launch_argmax_2stage(b, self.target_toks_dev.ptr)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_linear_multislot_1682(
        &self,
        lin: &Dory2Linear,
        x_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        out_gate_ptr: CUdeviceptr,
        b: usize,
        accum_mode: i32,
        prequantized: bool,
    ) -> Result<(), String> {
        let stream = self.ctx.compute_stream;
        match lin {
            Dory2Linear::Q8Split {
                w_i8,
                w_scale_f16,
                n_out,
                k_in,
                ..
            } => {
                if !prequantized {
                    self.quantize_x(x_ptr, b, *k_in)?;
                }
                let gx = (*n_out as u32).div_ceil(8);
                let mut pw = w_i8.ptr;
                let mut pws = w_scale_f16.ptr;
                let mut px = self.q8_x_i8.ptr;
                let mut pxs = self.q8_x_scale.ptr;
                let mut pg = out_gate_ptr;
                let mut po = out_ptr;
                let mut pn = *n_out as i32;
                let mut pk = *k_in as i32;
                let mut pam = accum_mode;
                if b == 1 {
                    let mut args: [*mut c_void; 9] = [
                        (&mut pw as *mut CUdeviceptr).cast(),
                        (&mut pws as *mut CUdeviceptr).cast(),
                        (&mut px as *mut CUdeviceptr).cast(),
                        (&mut pxs as *mut CUdeviceptr).cast(),
                        (&mut pg as *mut CUdeviceptr).cast(),
                        (&mut po as *mut CUdeviceptr).cast(),
                        (&mut pn as *mut i32).cast(),
                        (&mut pk as *mut i32).cast(),
                        (&mut pam as *mut i32).cast(),
                    ];
                    unsafe {
                        self.launch(
                            self.fns.q8_dp4a_gemv_f32,
                            (gx, 1, 1),
                            (256, 1, 1),
                            &mut args,
                            stream,
                        )
                    }
                } else {
                    let mut pb = b as i32;
                    let mut args: [*mut c_void; 10] = [
                        (&mut pw as *mut CUdeviceptr).cast(),
                        (&mut pws as *mut CUdeviceptr).cast(),
                        (&mut px as *mut CUdeviceptr).cast(),
                        (&mut pxs as *mut CUdeviceptr).cast(),
                        (&mut pg as *mut CUdeviceptr).cast(),
                        (&mut po as *mut CUdeviceptr).cast(),
                        (&mut pb as *mut i32).cast(),
                        (&mut pn as *mut i32).cast(),
                        (&mut pk as *mut i32).cast(),
                        (&mut pam as *mut i32).cast(),
                    ];
                    let f = if b <= DORY2_MAX_VERIFY_B {
                        self.fns.q8_dp4a_gemm_b8_f32
                    } else {
                        self.fns.q8_dp4a_gemm_b16_1682_f32
                    };
                    unsafe { self.launch(f, (gx, 1, 1), (256, 1, 1), &mut args, stream) }
                }
            }
            Dory2Linear::Bf16 {
                w_bf16,
                n_out,
                k_in,
            } => {
                let gx = (*n_out as u32).div_ceil(8);
                let mut pw = w_bf16.ptr;
                let mut pbias: CUdeviceptr = 0;
                let mut px = x_ptr;
                let mut pg = out_gate_ptr;
                let mut po = out_ptr;
                let mut pb = b as i32;
                let mut pn = *n_out as i32;
                let mut pk = *k_in as i32;
                let mut pam = accum_mode;
                let mut args: [*mut c_void; 9] = [
                    (&mut pw as *mut CUdeviceptr).cast(),
                    (&mut pbias as *mut CUdeviceptr).cast(),
                    (&mut px as *mut CUdeviceptr).cast(),
                    (&mut pg as *mut CUdeviceptr).cast(),
                    (&mut po as *mut CUdeviceptr).cast(),
                    (&mut pb as *mut i32).cast(),
                    (&mut pn as *mut i32).cast(),
                    (&mut pk as *mut i32).cast(),
                    (&mut pam as *mut i32).cast(),
                ];
                unsafe {
                    if b == 1 {
                        self.launch(
                            self.fns.bf16_linear_f32,
                            (gx, 1, 1),
                            (256, 1, 1),
                            &mut args,
                            stream,
                        )
                    } else {
                        self.launch(
                            self.fns.bf16_linear_b16_1682_f32,
                            (gx, 1, 1),
                            (256, 1, 1),
                            &mut args,
                            stream,
                        )
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_layer_multislot_1682(
        &self,
        layer: &Dory2Layer,
        x_ptr: CUdeviceptr,
        b: usize,
        slot_ids_ptr: CUdeviceptr,
        slot_pos_ptr: CUdeviceptr,
        max_splits: i32,
        kv_mode: Dory2KvMode,
        loop_k: usize,
        num_loops: usize,
        cond_slot: usize,
    ) -> Result<(), String> {
        let pool = self.multislot_pool.as_ref().unwrap();
        let stream = self.ctx.compute_stream;
        let last_loop = kv_mode == Dory2KvMode::LastLoop;

        let (gamma_ptr, beta_ptr, out_gate_ptr) = if let Some(ref c) = layer.cond {
            let off_d = (cond_slot * DORY2_D * 4) as u64;
            (
                c.gamma_1p.ptr + off_d,
                c.beta.ptr + off_d,
                c.out_gate.ptr + off_d,
            )
        } else {
            (0, 0, 0)
        };
        let fuse_norm_q8 = !self.is_bf16_weights;
        {
            let mut px = x_ptr;
            let mut pnw = layer.norm_w.ptr;
            let mut pg = gamma_ptr;
            let mut pbt = beta_ptr;
            let mut po = self.u_buf.ptr;
            let mut pqi = if fuse_norm_q8 { self.q8_x_i8.ptr } else { 0 };
            let mut pqs = if fuse_norm_q8 { self.q8_x_scale.ptr } else { 0 };
            let mut pb = b as i32;
            let mut pd = DORY2_D as i32;
            let mut peps = self.rms_eps;
            let mut args: [*mut c_void; 10] = [
                (&mut px as *mut CUdeviceptr).cast(),
                (&mut pnw as *mut CUdeviceptr).cast(),
                (&mut pg as *mut CUdeviceptr).cast(),
                (&mut pbt as *mut CUdeviceptr).cast(),
                (&mut po as *mut CUdeviceptr).cast(),
                (&mut pqi as *mut CUdeviceptr).cast(),
                (&mut pqs as *mut CUdeviceptr).cast(),
                (&mut pb as *mut i32).cast(),
                (&mut pd as *mut i32).cast(),
                (&mut peps as *mut f32).cast(),
            ];
            unsafe {
                self.launch(
                    self.fns.rmsnorm_adaln_q8_f32,
                    (b as u32, 1, 1),
                    (512, 1, 1),
                    &mut args,
                    stream,
                )?;
            }
        }

        let mut mixer_u_prequantized = fuse_norm_q8;
        if let Some(ref c) = layer.cond {
            let off_r = (cond_slot * DORY2_RANK * 4) as u64;
            let ad_down_is_q8 = matches!(c.ad_down, Dory2Linear::Q8Split { .. });
            self.run_linear_multislot_1682(
                &c.ad_down,
                self.u_buf.ptr,
                self.ad_mid_buf.ptr,
                c.ad_gate.ptr + off_r,
                b,
                3,
                fuse_norm_q8 && ad_down_is_q8,
            )?;
            let fused_ad_up_q8 = match &c.ad_up {
                Dory2Linear::Q8Split {
                    w_i8,
                    w_scale_f16,
                    n_out,
                    k_in,
                    ..
                } if b == 1 && *n_out == DORY2_D && *k_in == DORY2_RANK => {
                    self.quantize_x(self.ad_mid_buf.ptr, 1, DORY2_RANK)?;
                    let gx = (DORY2_D as u32).div_ceil(8);
                    let mut pw = w_i8.ptr;
                    let mut pws = w_scale_f16.ptr;
                    let mut px = self.q8_x_i8.ptr;
                    let mut pxs = self.q8_x_scale.ptr;
                    let mut pu = self.u_buf.ptr;
                    let mut pqi = self.q8_x_i8.ptr;
                    let mut pqs = self.q8_x_scale.ptr;
                    let mut args: [*mut c_void; 7] = [
                        (&mut pw as *mut CUdeviceptr).cast(),
                        (&mut pws as *mut CUdeviceptr).cast(),
                        (&mut px as *mut CUdeviceptr).cast(),
                        (&mut pxs as *mut CUdeviceptr).cast(),
                        (&mut pu as *mut CUdeviceptr).cast(),
                        (&mut pqi as *mut CUdeviceptr).cast(),
                        (&mut pqs as *mut CUdeviceptr).cast(),
                    ];
                    unsafe {
                        self.launch(
                            self.fns.ad_up_res_q8_f32,
                            (gx, 1, 1),
                            (256, 1, 1),
                            &mut args,
                            stream,
                        )?;
                    }
                    true
                }
                _ => false,
            };
            if fused_ad_up_q8 {
                mixer_u_prequantized = true;
            } else {
                self.run_linear_multislot_1682(
                    &c.ad_up,
                    self.ad_mid_buf.ptr,
                    self.u_buf.ptr,
                    0,
                    b,
                    1,
                    false,
                )?;
                mixer_u_prequantized = false;
            }
        }

        let accum_mode = if layer.cond.is_some() { 2 } else { 1 };

        match &layer.mixer {
            Dory2Mixer::Gdp {
                local_idx,
                q_proj,
                k_proj,
                v_proj,
                z_gate,
                a_proj,
                b_proj,
                o_proj,
                ssm_a,
                ssm_dt_bias,
                ssm_conv1d_w,
                ssm_norm_w,
            } => {
                if !self.is_bf16_weights && !mixer_u_prequantized {
                    self.quantize_x(self.u_buf.ptr, b, DORY2_D)?;
                }
                let fused_gdp6 = match (v_proj, k_proj, q_proj, z_gate, a_proj, b_proj) {
                    (
                        Dory2Linear::Q8Split {
                            w_i8: wv,
                            w_scale_f16: wvs,
                            n_out: 9216,
                            k_in: 3072,
                            ..
                        },
                        Dory2Linear::Q8Split {
                            w_i8: wk,
                            w_scale_f16: wks,
                            n_out: 1536,
                            k_in: 3072,
                            ..
                        },
                        Dory2Linear::Q8Split {
                            w_i8: wq,
                            w_scale_f16: wqs,
                            n_out: 512,
                            k_in: 3072,
                            ..
                        },
                        Dory2Linear::Q8Split {
                            w_i8: wz,
                            w_scale_f16: wzs,
                            n_out: 3072,
                            k_in: 3072,
                            ..
                        },
                        Dory2Linear::Q8Split {
                            w_i8: wa,
                            w_scale_f16: was,
                            n_out: 96,
                            k_in: 3072,
                            ..
                        },
                        Dory2Linear::Q8Split {
                            w_i8: wb,
                            w_scale_f16: wbs,
                            n_out: 288,
                            k_in: 3072,
                            ..
                        },
                    ) => {
                        let mut p_wv = wv.ptr;
                        let mut p_wvs = wvs.ptr;
                        let mut p_ov = self.gdp_v_buf.ptr;
                        let mut p_wk = wk.ptr;
                        let mut p_wks = wks.ptr;
                        let mut p_ok = self.gdp_k_buf.ptr;
                        let mut p_wq = wq.ptr;
                        let mut p_wqs = wqs.ptr;
                        let mut p_oq = self.gdp_q_buf.ptr;
                        let mut p_wz = wz.ptr;
                        let mut p_wzs = wzs.ptr;
                        let mut p_oz = self.gdp_z_buf.ptr;
                        let mut p_wa = wa.ptr;
                        let mut p_was = was.ptr;
                        let mut p_oa = self.gdp_a_buf.ptr;
                        let mut p_wb = wb.ptr;
                        let mut p_wbs = wbs.ptr;
                        let mut p_ob = self.gdp_b_buf.ptr;
                        let mut p_xi = self.q8_x_i8.ptr;
                        let mut p_xs = self.q8_x_scale.ptr;
                        let mut pk = DORY2_D as i32;
                        if b == 1 {
                            let mut args: [*mut c_void; 21] = [
                                (&mut p_wv as *mut CUdeviceptr).cast(),
                                (&mut p_wvs as *mut CUdeviceptr).cast(),
                                (&mut p_ov as *mut CUdeviceptr).cast(),
                                (&mut p_wk as *mut CUdeviceptr).cast(),
                                (&mut p_wks as *mut CUdeviceptr).cast(),
                                (&mut p_ok as *mut CUdeviceptr).cast(),
                                (&mut p_wq as *mut CUdeviceptr).cast(),
                                (&mut p_wqs as *mut CUdeviceptr).cast(),
                                (&mut p_oq as *mut CUdeviceptr).cast(),
                                (&mut p_wz as *mut CUdeviceptr).cast(),
                                (&mut p_wzs as *mut CUdeviceptr).cast(),
                                (&mut p_oz as *mut CUdeviceptr).cast(),
                                (&mut p_wa as *mut CUdeviceptr).cast(),
                                (&mut p_was as *mut CUdeviceptr).cast(),
                                (&mut p_oa as *mut CUdeviceptr).cast(),
                                (&mut p_wb as *mut CUdeviceptr).cast(),
                                (&mut p_wbs as *mut CUdeviceptr).cast(),
                                (&mut p_ob as *mut CUdeviceptr).cast(),
                                (&mut p_xi as *mut CUdeviceptr).cast(),
                                (&mut p_xs as *mut CUdeviceptr).cast(),
                                (&mut pk as *mut i32).cast(),
                            ];
                            unsafe {
                                self.launch(
                                    self.fns.q8_dp4a_gdp6_b1_f32,
                                    (DORY2_GDP6_CTA_TOTAL_1446_SSOT as u32, 1, 1),
                                    (256, 1, 1),
                                    &mut args,
                                    stream,
                                )?;
                            }
                        } else {
                            let mut pb = b as i32;
                            let mut args: [*mut c_void; 22] = [
                                (&mut p_wv as *mut CUdeviceptr).cast(),
                                (&mut p_wvs as *mut CUdeviceptr).cast(),
                                (&mut p_ov as *mut CUdeviceptr).cast(),
                                (&mut p_wk as *mut CUdeviceptr).cast(),
                                (&mut p_wks as *mut CUdeviceptr).cast(),
                                (&mut p_ok as *mut CUdeviceptr).cast(),
                                (&mut p_wq as *mut CUdeviceptr).cast(),
                                (&mut p_wqs as *mut CUdeviceptr).cast(),
                                (&mut p_oq as *mut CUdeviceptr).cast(),
                                (&mut p_wz as *mut CUdeviceptr).cast(),
                                (&mut p_wzs as *mut CUdeviceptr).cast(),
                                (&mut p_oz as *mut CUdeviceptr).cast(),
                                (&mut p_wa as *mut CUdeviceptr).cast(),
                                (&mut p_was as *mut CUdeviceptr).cast(),
                                (&mut p_oa as *mut CUdeviceptr).cast(),
                                (&mut p_wb as *mut CUdeviceptr).cast(),
                                (&mut p_wbs as *mut CUdeviceptr).cast(),
                                (&mut p_ob as *mut CUdeviceptr).cast(),
                                (&mut p_xi as *mut CUdeviceptr).cast(),
                                (&mut p_xs as *mut CUdeviceptr).cast(),
                                (&mut pb as *mut i32).cast(),
                                (&mut pk as *mut i32).cast(),
                            ];
                            let f = if b <= DORY2_MAX_VERIFY_B {
                                self.fns.q8_dp4a_gdp6_b8_f32
                            } else {
                                self.fns.q8_dp4a_gdp6_b16_1682_f32
                            };
                            unsafe {
                                self.launch(
                                    f,
                                    (DORY2_GDP6_CTA_TOTAL_1446_SSOT as u32, 1, 1),
                                    (256, 1, 1),
                                    &mut args,
                                    stream,
                                )?;
                            }
                        }
                        true
                    }
                    _ => false,
                };
                if !fused_gdp6 {
                    self.run_linear_multislot_1682(
                        v_proj,
                        self.u_buf.ptr,
                        self.gdp_v_buf.ptr,
                        0,
                        b,
                        0,
                        true,
                    )?;
                    self.run_linear_multislot_1682(
                        k_proj,
                        self.u_buf.ptr,
                        self.gdp_k_buf.ptr,
                        0,
                        b,
                        0,
                        true,
                    )?;
                    self.run_linear_multislot_1682(
                        q_proj,
                        self.u_buf.ptr,
                        self.gdp_q_buf.ptr,
                        0,
                        b,
                        0,
                        true,
                    )?;
                    self.run_linear_multislot_1682(
                        z_gate,
                        self.u_buf.ptr,
                        self.gdp_z_buf.ptr,
                        0,
                        b,
                        0,
                        true,
                    )?;
                    self.run_linear_multislot_1682(
                        a_proj,
                        self.u_buf.ptr,
                        self.gdp_a_buf.ptr,
                        0,
                        b,
                        0,
                        true,
                    )?;
                    self.run_linear_multislot_1682(
                        b_proj,
                        self.u_buf.ptr,
                        self.gdp_b_buf.ptr,
                        0,
                        b,
                        0,
                        true,
                    )?;
                }

                let gdp_slot = dory2_gdp_slot_idx_1423_ir(
                    false,
                    layer.block_kind,
                    *local_idx as u64,
                    loop_k as u64,
                    num_loops as u64,
                ) as i32;
                {
                    let mut pv = self.gdp_v_buf.ptr;
                    let mut pk = self.gdp_k_buf.ptr;
                    let mut pq = self.gdp_q_buf.ptr;
                    let mut pcw = ssm_conv1d_w.ptr;
                    let mut pcptrs = pool.conv_ptrs_dev.ptr;
                    let mut psids = slot_ids_ptr;
                    let mut pgslot = gdp_slot;
                    let mut pb = b as i32;
                    let mut args: [*mut c_void; 8] = [
                        (&mut pv as *mut CUdeviceptr).cast(),
                        (&mut pk as *mut CUdeviceptr).cast(),
                        (&mut pq as *mut CUdeviceptr).cast(),
                        (&mut pcw as *mut CUdeviceptr).cast(),
                        (&mut pcptrs as *mut CUdeviceptr).cast(),
                        (&mut psids as *mut CUdeviceptr).cast(),
                        (&mut pgslot as *mut i32).cast(),
                        (&mut pb as *mut i32).cast(),
                    ];
                    unsafe {
                        self.launch(
                            self.fns.conv1d_silu_multislot_1682_f32,
                            ((DORY2_CONV_CH as u32).div_ceil(256), b as u32, 1),
                            (256, 1, 1),
                            &mut args,
                            stream,
                        )?;
                    }
                }
                {
                    let mut pq = self.gdp_q_buf.ptr;
                    let mut pk = self.gdp_k_buf.ptr;
                    let mut pv = self.gdp_v_buf.ptr;
                    let mut pa = self.gdp_a_buf.ptr;
                    let mut pb_in = self.gdp_b_buf.ptr;
                    let mut psa = ssm_a.ptr;
                    let mut pdtb = ssm_dt_bias.ptr;
                    let mut pgptrs = pool.gdp_ptrs_dev.ptr;
                    let mut psids = slot_ids_ptr;
                    let mut po = self.y_buf.ptr;
                    let mut pgslot = gdp_slot;
                    let mut pb = b as i32;
                    let mut args: [*mut c_void; 12] = [
                        (&mut pq as *mut CUdeviceptr).cast(),
                        (&mut pk as *mut CUdeviceptr).cast(),
                        (&mut pv as *mut CUdeviceptr).cast(),
                        (&mut pa as *mut CUdeviceptr).cast(),
                        (&mut pb_in as *mut CUdeviceptr).cast(),
                        (&mut psa as *mut CUdeviceptr).cast(),
                        (&mut pdtb as *mut CUdeviceptr).cast(),
                        (&mut pgptrs as *mut CUdeviceptr).cast(),
                        (&mut psids as *mut CUdeviceptr).cast(),
                        (&mut po as *mut CUdeviceptr).cast(),
                        (&mut pgslot as *mut i32).cast(),
                        (&mut pb as *mut i32).cast(),
                    ];
                    let (gdp_fn, gdp_gx) = if self.use_gdp_192cta {
                        (
                            self.fns.gdp_rect_3h_192cta_multislot_1682_f32,
                            (DORY2_GDP_V_HEADS_1423_SSOT * 2) as u32,
                        )
                    } else {
                        (
                            self.fns.gdp_rect_3h_multislot_1682_f32,
                            DORY2_GDP_V_HEADS_1423_SSOT as u32,
                        )
                    };
                    unsafe {
                        self.launch(gdp_fn, (gdp_gx, b as u32, 1), (32, 1, 1), &mut args, stream)?;
                    }
                }

                let o_is_q8 = matches!(o_proj, Dory2Linear::Q8Split { .. });
                {
                    let mut po = self.y_buf.ptr;
                    let mut pz = self.gdp_z_buf.ptr;
                    let mut pw = ssm_norm_w.ptr;
                    let mut pqi = if o_is_q8 { self.q8_x_i8.ptr } else { 0 };
                    let mut pqs = if o_is_q8 { self.q8_x_scale.ptr } else { 0 };
                    let mut pb = b as i32;
                    let mut peps = self.rms_eps;
                    let mut args: [*mut c_void; 7] = [
                        (&mut po as *mut CUdeviceptr).cast(),
                        (&mut pz as *mut CUdeviceptr).cast(),
                        (&mut pw as *mut CUdeviceptr).cast(),
                        (&mut pqi as *mut CUdeviceptr).cast(),
                        (&mut pqs as *mut CUdeviceptr).cast(),
                        (&mut pb as *mut i32).cast(),
                        (&mut peps as *mut f32).cast(),
                    ];
                    unsafe {
                        self.launch(
                            self.fns.gated_group_rms_norm_q8_f32,
                            (8, b as u32, 1),
                            (256, 1, 1),
                            &mut args,
                            stream,
                        )?;
                    }
                }
                self.run_linear_multislot_1682(
                    o_proj,
                    self.y_buf.ptr,
                    x_ptr,
                    out_gate_ptr,
                    b,
                    accum_mode,
                    o_is_q8,
                )?;
            }
            Dory2Mixer::Attn {
                local_idx,
                q_proj,
                k_proj,
                v_proj,
                o_proj,
            } => {
                if !self.is_bf16_weights && !mixer_u_prequantized {
                    self.quantize_x(self.u_buf.ptr, b, DORY2_D)?;
                }
                let fused_gqa3 = match (q_proj, k_proj, v_proj) {
                    (
                        Dory2Linear::Q8Split {
                            w_i8: wq,
                            w_scale_f16: wqs,
                            n_out: 3072,
                            k_in: 3072,
                            ..
                        },
                        Dory2Linear::Q8Split {
                            w_i8: wk,
                            w_scale_f16: wks,
                            n_out: 1024,
                            k_in: 3072,
                            ..
                        },
                        Dory2Linear::Q8Split {
                            w_i8: wv,
                            w_scale_f16: wvs,
                            n_out: 1024,
                            k_in: 3072,
                            ..
                        },
                    ) => {
                        let mut p_wq = wq.ptr;
                        let mut p_wqs = wqs.ptr;
                        let mut p_oq = self.attn_q_buf.ptr;
                        let mut p_wk = wk.ptr;
                        let mut p_wks = wks.ptr;
                        let mut p_ok = self.attn_k_buf.ptr;
                        let mut p_wv = wv.ptr;
                        let mut p_wvs = wvs.ptr;
                        let mut p_ov = self.attn_v_buf.ptr;
                        let mut p_xi = self.q8_x_i8.ptr;
                        let mut p_xs = self.q8_x_scale.ptr;
                        let mut pk = DORY2_D as i32;
                        if b == 1 {
                            let mut args: [*mut c_void; 12] = [
                                (&mut p_wq as *mut CUdeviceptr).cast(),
                                (&mut p_wqs as *mut CUdeviceptr).cast(),
                                (&mut p_oq as *mut CUdeviceptr).cast(),
                                (&mut p_wk as *mut CUdeviceptr).cast(),
                                (&mut p_wks as *mut CUdeviceptr).cast(),
                                (&mut p_ok as *mut CUdeviceptr).cast(),
                                (&mut p_wv as *mut CUdeviceptr).cast(),
                                (&mut p_wvs as *mut CUdeviceptr).cast(),
                                (&mut p_ov as *mut CUdeviceptr).cast(),
                                (&mut p_xi as *mut CUdeviceptr).cast(),
                                (&mut p_xs as *mut CUdeviceptr).cast(),
                                (&mut pk as *mut i32).cast(),
                            ];
                            unsafe {
                                self.launch(
                                    self.fns.q8_dp4a_gqa3_b1_f32,
                                    (DORY2_GQA3_CTA_TOTAL_1446_SSOT as u32, 1, 1),
                                    (256, 1, 1),
                                    &mut args,
                                    stream,
                                )?;
                            }
                        } else {
                            let mut pb = b as i32;
                            let mut args: [*mut c_void; 13] = [
                                (&mut p_wq as *mut CUdeviceptr).cast(),
                                (&mut p_wqs as *mut CUdeviceptr).cast(),
                                (&mut p_oq as *mut CUdeviceptr).cast(),
                                (&mut p_wk as *mut CUdeviceptr).cast(),
                                (&mut p_wks as *mut CUdeviceptr).cast(),
                                (&mut p_ok as *mut CUdeviceptr).cast(),
                                (&mut p_wv as *mut CUdeviceptr).cast(),
                                (&mut p_wvs as *mut CUdeviceptr).cast(),
                                (&mut p_ov as *mut CUdeviceptr).cast(),
                                (&mut p_xi as *mut CUdeviceptr).cast(),
                                (&mut p_xs as *mut CUdeviceptr).cast(),
                                (&mut pb as *mut i32).cast(),
                                (&mut pk as *mut i32).cast(),
                            ];
                            let f = if b <= DORY2_MAX_VERIFY_B {
                                self.fns.q8_dp4a_gqa3_b8_f32
                            } else {
                                self.fns.q8_dp4a_gqa3_b16_1682_f32
                            };
                            unsafe {
                                self.launch(
                                    f,
                                    (DORY2_GQA3_CTA_TOTAL_1446_SSOT as u32, 1, 1),
                                    (256, 1, 1),
                                    &mut args,
                                    stream,
                                )?;
                            }
                        }
                        true
                    }
                    _ => false,
                };
                if !fused_gqa3 {
                    self.run_linear_multislot_1682(
                        q_proj,
                        self.u_buf.ptr,
                        self.attn_q_buf.ptr,
                        0,
                        b,
                        0,
                        true,
                    )?;
                    self.run_linear_multislot_1682(
                        k_proj,
                        self.u_buf.ptr,
                        self.attn_k_buf.ptr,
                        0,
                        b,
                        0,
                        true,
                    )?;
                    self.run_linear_multislot_1682(
                        v_proj,
                        self.u_buf.ptr,
                        self.attn_v_buf.ptr,
                        0,
                        b,
                        0,
                        true,
                    )?;
                }

                let attn_slot = dory2_attn_slot_idx_1423_ir(
                    false,
                    last_loop,
                    layer.block_kind,
                    *local_idx as u64,
                    loop_k as u64,
                    num_loops as u64,
                ) as i32;
                {
                    let mut pk = self.attn_k_buf.ptr;
                    let mut pv = self.attn_v_buf.ptr;
                    let mut pkptrs = pool.k_ptrs_dev.ptr;
                    let mut pvptrs = pool.v_ptrs_dev.ptr;
                    let mut psids = slot_ids_ptr;
                    let mut pspos = slot_pos_ptr;
                    let mut paslot = attn_slot;
                    let mut pb = b as i32;
                    let mut args: [*mut c_void; 8] = [
                        (&mut pk as *mut CUdeviceptr).cast(),
                        (&mut pv as *mut CUdeviceptr).cast(),
                        (&mut pkptrs as *mut CUdeviceptr).cast(),
                        (&mut pvptrs as *mut CUdeviceptr).cast(),
                        (&mut psids as *mut CUdeviceptr).cast(),
                        (&mut pspos as *mut CUdeviceptr).cast(),
                        (&mut paslot as *mut i32).cast(),
                        (&mut pb as *mut i32).cast(),
                    ];
                    unsafe {
                        self.launch(
                            self.fns.kv_write_multislot_1682_bf16,
                            (4, b as u32, 1),
                            (256, 1, 1),
                            &mut args,
                            stream,
                        )?;
                    }
                }
                {
                    let mut pq = self.attn_q_buf.ptr;
                    let mut pkptrs = pool.k_ptrs_dev.ptr;
                    let mut pvptrs = pool.v_ptrs_dev.ptr;
                    let mut ppo = self.gqa_part_o.ptr;
                    let mut ppml = self.gqa_part_ml.ptr;
                    let mut pdo = self.y_buf.ptr;
                    let mut psids = slot_ids_ptr;
                    let mut pspos = slot_pos_ptr;
                    let mut paslot = attn_slot;
                    let mut psp = max_splits;
                    let mut pb = b as i32;
                    let mut args: [*mut c_void; 11] = [
                        (&mut pq as *mut CUdeviceptr).cast(),
                        (&mut pkptrs as *mut CUdeviceptr).cast(),
                        (&mut pvptrs as *mut CUdeviceptr).cast(),
                        (&mut ppo as *mut CUdeviceptr).cast(),
                        (&mut ppml as *mut CUdeviceptr).cast(),
                        (&mut pdo as *mut CUdeviceptr).cast(),
                        (&mut psids as *mut CUdeviceptr).cast(),
                        (&mut pspos as *mut CUdeviceptr).cast(),
                        (&mut paslot as *mut i32).cast(),
                        (&mut psp as *mut i32).cast(),
                        (&mut pb as *mut i32).cast(),
                    ];
                    unsafe {
                        self.launch(
                            self.fns.nope_gqa3_splitkv_u4_multislot_1682_f32,
                            (
                                DORY2_ATTN_KV_HEADS_1423_SSOT as u32,
                                max_splits as u32,
                                b as u32,
                            ),
                            (128, 1, 1),
                            &mut args,
                            stream,
                        )?;
                    }
                }
                if max_splits > 1 {
                    let mut ppo = self.gqa_part_o.ptr;
                    let mut ppml = self.gqa_part_ml.ptr;
                    let mut po = self.y_buf.ptr;
                    let mut psp = max_splits;
                    let mut pb = b as i32;
                    let mut args: [*mut c_void; 5] = [
                        (&mut ppo as *mut CUdeviceptr).cast(),
                        (&mut ppml as *mut CUdeviceptr).cast(),
                        (&mut po as *mut CUdeviceptr).cast(),
                        (&mut psp as *mut i32).cast(),
                        (&mut pb as *mut i32).cast(),
                    ];
                    unsafe {
                        self.launch(
                            self.fns.nope_gqa_splitkv_merge_f32,
                            (DORY2_ATTN_HEADS_1423_SSOT as u32, b as u32, 1),
                            (128, 1, 1),
                            &mut args,
                            stream,
                        )?;
                    }
                }
                self.run_linear_multislot_1682(
                    o_proj,
                    self.y_buf.ptr,
                    x_ptr,
                    out_gate_ptr,
                    b,
                    accum_mode,
                    false,
                )?;
            }
            Dory2Mixer::Mlp { up_proj, down_proj } => {
                self.run_linear_multislot_1682(
                    up_proj,
                    self.u_buf.ptr,
                    self.mlp_mid_buf.ptr,
                    0,
                    b,
                    0,
                    mixer_u_prequantized,
                )?;
                let down_is_q8 = matches!(down_proj, Dory2Linear::Q8Split { .. });
                if down_is_q8 {
                    let n_blks = DORY2_FFN / DORY2_Q8_BLOCK_1423_SSOT;
                    let gx = (n_blks as u32).div_ceil(8);
                    let mut pm = self.mlp_mid_buf.ptr;
                    let mut pqi = self.q8_x_i8.ptr;
                    let mut pqs = self.q8_x_scale.ptr;
                    let mut pb = b as i32;
                    let mut pk = DORY2_FFN as i32;
                    let mut args: [*mut c_void; 5] = [
                        (&mut pm as *mut CUdeviceptr).cast(),
                        (&mut pqi as *mut CUdeviceptr).cast(),
                        (&mut pqs as *mut CUdeviceptr).cast(),
                        (&mut pb as *mut i32).cast(),
                        (&mut pk as *mut i32).cast(),
                    ];
                    unsafe {
                        self.launch(
                            self.fns.relu2_quant_q8_f32,
                            (gx, b as u32, 1),
                            (256, 1, 1),
                            &mut args,
                            stream,
                        )?;
                    }
                } else {
                    let mut pm = self.mlp_mid_buf.ptr;
                    let mut tot = (b * DORY2_FFN) as i32;
                    let mut args: [*mut c_void; 2] = [
                        (&mut pm as *mut CUdeviceptr).cast(),
                        (&mut tot as *mut i32).cast(),
                    ];
                    unsafe {
                        self.launch(
                            self.fns.relu2_f32,
                            ((tot as u32).div_ceil(256), 1, 1),
                            (256, 1, 1),
                            &mut args,
                            stream,
                        )?;
                    }
                }
                self.run_linear_multislot_1682(
                    down_proj,
                    self.mlp_mid_buf.ptr,
                    x_ptr,
                    out_gate_ptr,
                    b,
                    accum_mode,
                    down_is_q8,
                )?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::path::Path;

    use crate::generated_low_ir::{
        dory2_multislot_attn_flat_idx_1682_ir, dory2_multislot_batch_compatible_1682_ir,
        dory2_multislot_clamp_seqs_1682_ir, dory2_multislot_ctx_cap_1682_ir,
        dory2_multislot_defer_long_prefill_1682_ir, dory2_multislot_gdp_flat_idx_1682_ir,
    };
    use crate::generated_spec::{
        DORY2_MAX_SEQ_SLOTS_1682_SSOT, DORY2_MULTISLOT_DEFAULT_CTX_1682_SSOT,
        DORY2_MULTISLOT_MIN_CTX_1682_SSOT, DORY2_TARGET_ATTN_SLOTS_1682_SSOT,
        DORY2_TARGET_GDP_SLOTS_1682_SSOT,
    };

    use super::{Dory2KvMode, LoopGdpGqaEngine};

    #[test]
    fn test_dory2_multislot_ssot_invariants_1682() {
        assert_eq!(dory2_multislot_clamp_seqs_1682_ir(0), 1);
        assert_eq!(dory2_multislot_clamp_seqs_1682_ir(1), 1);
        assert_eq!(dory2_multislot_clamp_seqs_1682_ir(16), 16);
        assert_eq!(dory2_multislot_clamp_seqs_1682_ir(64), 16);

        let mut gdp_set = HashSet::new();
        let mut attn_set = HashSet::new();
        for s in 0..DORY2_MAX_SEQ_SLOTS_1682_SSOT as u64 {
            for g in 0..DORY2_TARGET_GDP_SLOTS_1682_SSOT as u64 {
                let idx = dory2_multislot_gdp_flat_idx_1682_ir(s, g);
                assert!(
                    (idx as usize)
                        < DORY2_MAX_SEQ_SLOTS_1682_SSOT * DORY2_TARGET_GDP_SLOTS_1682_SSOT
                );
                assert!(gdp_set.insert(idx), "duplicate GDP flat index {idx}");
            }
            for a in 0..DORY2_TARGET_ATTN_SLOTS_1682_SSOT as u64 {
                let idx = dory2_multislot_attn_flat_idx_1682_ir(s, a);
                assert!(
                    (idx as usize)
                        < DORY2_MAX_SEQ_SLOTS_1682_SSOT * DORY2_TARGET_ATTN_SLOTS_1682_SSOT
                );
                assert!(attn_set.insert(idx), "duplicate Attn flat index {idx}");
            }
        }

        // 8.5 GiB free VRAM on 16 GB GPU -> full 4,096 ctx across all 16 slots.
        let cap_16gb = dory2_multislot_ctx_cap_1682_ir(
            DORY2_MULTISLOT_DEFAULT_CTX_1682_SSOT as u64,
            16,
            8_589_934_592,
        ) as usize;
        assert_eq!(cap_16gb, DORY2_MULTISLOT_DEFAULT_CTX_1682_SSOT);
        // Tight VRAM clamps smoothly down to >= 512 and multiple of 64.
        let cap_tight = dory2_multislot_ctx_cap_1682_ir(32_768, 16, 3_000_000_000) as usize;
        assert!(cap_tight >= DORY2_MULTISLOT_MIN_CTX_1682_SSOT);
        assert_eq!(cap_tight % 64, 0);

        assert!(dory2_multislot_batch_compatible_1682_ir(4, 4, 0, 0));
        assert!(!dory2_multislot_batch_compatible_1682_ir(4, 2, 0, 0));
        assert!(!dory2_multislot_batch_compatible_1682_ir(0, 0, 0, 0));
        assert!(!dory2_multislot_defer_long_prefill_1682_ir(
            true, false, 2048
        ));
        assert!(!dory2_multislot_defer_long_prefill_1682_ir(true, true, 512));
        assert!(dory2_multislot_defer_long_prefill_1682_ir(true, true, 513));
    }

    #[test]
    fn test_dory2_gpu_c16_multislot_0ulp_parity_and_isolation_1682() {
        let Ok(gguf_path) = std::env::var("DORY2_GGUF_PATH") else {
            return;
        };
        if !Path::new(&gguf_path).exists() {
            return;
        }
        let mut eng =
            LoopGdpGqaEngine::load_from_path(Path::new(&gguf_path), 4096).expect("load dory2");
        eng.set_num_loops(4).expect("set K=4");
        eng.set_kv_mode(Dory2KvMode::PerLoop);

        // 16 distinct prompts including >512-token tier-1 Split-KV prompts alongside short prompts!
        let base_texts = [
            "Explain Blackwell Tensor Core shared memory carveout tiers concisely.",
            "Write a Rust binary search function over a sorted slice.",
            "Compute 37 * 43 step by step.",
            "List four major rivers in Asia and their lengths.",
            "Summarize the WY representation of Householder products.",
            "Give a minimal JSON object with keys host and port.",
            "What is causal depthwise 1D convolution in sequence models?",
            "State Fermat's Little Theorem and a numeric example.",
            "Compare synchronous vs asynchronous CUDA memcpy.",
            "Define deterministic floating-point reduction trees.",
            "Explain prefix caching isolation across multi-tenant HTTP servers.",
            "Write a SQL query counting active sessions per tenant.",
            "Describe speculative decoding acceptance criteria.",
            "Give three properties of orthogonal matrices.",
            "How does online softmax avoid exponential overflow?",
            "Explain why 128-bit vectorized global loads reduce sector waste.",
        ];
        let mut prompts: Vec<Vec<u32>> = Vec::with_capacity(16);
        for (idx, txt) in base_texts.iter().enumerate() {
            let mut body = String::new();
            let reps = if idx % 5 == 0 { 36 } else { 1 }; // idx 0, 5, 10, 15 exceed 512 tokens (Split-KV tier 1!)
            for r in 0..reps {
                body.push_str(&format!("[ctx {idx}:{r}] {txt} "));
            }
            let ids = eng.tokenizer().encode(&body);
            assert!(
                ids.len() < 2048,
                "prompt {idx} len {} must fit 4096",
                ids.len()
            );
            prompts.push(ids);
        }
        assert!(
            prompts[0].len() > 512 && prompts[1].len() < 128,
            "must mix Split-KV >512 and short <128 prompts: len0={}, len1={}",
            prompts[0].len(),
            prompts[1].len()
        );

        let gen_steps = 12usize;
        let mut solo_trajs: Vec<Vec<u32>> = Vec::with_capacity(16);
        for p in &prompts {
            let first = eng.prefill_tokens(p, false).expect("solo prefill");
            let mut seq = vec![first];
            let mut cur = first;
            for _ in 1..gen_steps {
                cur = eng.forward_token(cur).expect("solo forward");
                seq.push(cur);
            }
            solo_trajs.push(seq);
        }

        // Initialize 16 slots and pollute Slot 3 with an unrelated tenant prompt first (`#1616` isolation).
        let cap = eng.init_slots(16).expect("init_slots(16)");
        assert_eq!(cap, 4096);
        let poison_ids = eng
            .tokenizer()
            .encode("CONFIDENTIAL TENANT ALPHA SECRET KEY 998877665544332211");
        let (p_tok, _) = eng
            .prefill_slot(3, &poison_ids, 4, Dory2KvMode::PerLoop, false)
            .expect("poison prefill slot 3");
        let _ = eng
            .decode_batch_slots(&[3], &[p_tok], 4, Dory2KvMode::PerLoop)
            .expect("poison decode slot 3");

        // Interleave prefill and decode: prefill slots 0..8, step them 2 times, THEN prefill slots 8..16
        // while slots 0..8 hold live recurrent/KV state, then step all 16 together!
        let mut batch_trajs: Vec<Vec<u32>> = vec![Vec::new(); 16];
        let mut cur_toks = [0u32; 16];
        for s in 0..8 {
            let (t0, _) = eng
                .prefill_slot(s, &prompts[s], 4, Dory2KvMode::PerLoop, false)
                .expect("prefill_slot 0..8");
            batch_trajs[s].push(t0);
            cur_toks[s] = t0;
        }
        let first_slots: Vec<usize> = (0..8).collect();
        for _ in 0..2 {
            let in_toks: Vec<u32> = (0..8).map(|s| cur_toks[s]).collect();
            let next = eng
                .decode_batch_slots(&first_slots, &in_toks, 4, Dory2KvMode::PerLoop)
                .expect("decode_batch_slots 0..8");
            for s in 0..8 {
                batch_trajs[s].push(next[s]);
                cur_toks[s] = next[s];
            }
        }
        for s in 8..16 {
            let (t0, _) = eng
                .prefill_slot(s, &prompts[s], 4, Dory2KvMode::PerLoop, false)
                .expect("prefill_slot 8..16 mid-flight");
            batch_trajs[s].push(t0);
            cur_toks[s] = t0;
        }
        while batch_trajs.iter().any(|t| t.len() < gen_steps) {
            let mut active_s = Vec::new();
            let mut active_t = Vec::new();
            for s in 0..16 {
                if batch_trajs[s].len() < gen_steps {
                    active_s.push(s);
                    active_t.push(cur_toks[s]);
                }
            }
            let next = eng
                .decode_batch_slots(&active_s, &active_t, 4, Dory2KvMode::PerLoop)
                .expect("decode_batch_slots full/tail");
            for (idx, &s) in active_s.iter().enumerate() {
                batch_trajs[s].push(next[idx]);
                cur_toks[s] = next[idx];
            }
        }

        for s in 0..16 {
            assert_eq!(
                batch_trajs[s],
                solo_trajs[s],
                "C=16 slot {s} (prompt_len={}) diverged from C=1 Solo 0-ULP reference!",
                prompts[s].len()
            );
        }
    }
}
