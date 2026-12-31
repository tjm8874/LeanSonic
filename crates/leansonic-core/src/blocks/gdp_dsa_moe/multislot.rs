//! Issue `#1680`: Multi-Slot (`C = 2..16`) Recurrent GDP + DSA State Pool & `0-ULP` Batched Decode
//! for `Mistral-5-Nano` (`NemoChonk-Nano-95B-A7B`, `NemoChonkGpuEngine`) on `RTX PRO 5000 72 GB`.
//!
//! Governed by `LeanSonic.Proofs.NemoChonkMultiSlotServing1680`:
//! - `nc_per_slot_state_geometry_exact_1680`
//! - `nc_pro5000_72gb_c16_4k_vram_fit_1680`
//! - `nc_sm120_smem_cliffs_b16_1680`
//! - `nc_multislot_gdp_flat_idx_disjoint_1680`
//! - `nc_multislot_dsa_flat_idx_disjoint_1680`
//! - `nc_multislot_ctx_cap_never_exceeds_requested_1680`

use core::ffi::c_void;
use std::collections::HashMap;
use std::sync::Arc;

use crate::cuda_ffi::{
    check_cu, CUdeviceptr, CUstream, CapturedGraphExec, CudaContextHandle, DeviceBuf,
};
use crate::generated_low_ir::{
    nc_cert_head_wide_verify_eligible_1677_ir, nc_dsa_use_topk_1387_ir,
    nc_multislot_clamp_seqs_1680_ir, nc_multislot_ctx_cap_1680_ir,
    nc_multislot_dsa_flat_idx_1680_ir, nc_multislot_gdp_flat_idx_1680_ir,
    nc_small_batch_wshare_1387_ir,
};
use crate::generated_spec::{
    NC_DSA_LAYERS_SSOT, NC_DSA_SPLIT_KV_SSOT, NC_DSA_TOPK_SSOT, NC_GDP_LAYERS_SSOT,
    NC_MAX_SEQ_SLOTS_1680_SSOT, NC_MOE_DEDUP_MAX_GROUPS_B16_1680_SSOT, NC_NUM_BLOCKS_SSOT,
};

use super::{
    FfnGpu, MixerGpu, NcDsaKvLayer, NcExpertStorage, NemoChonkGpuEngine, NC_DIM, NC_DSA_HEADS,
    NC_DSA_HEAD_DIM, NC_DSA_IDX_DIM, NC_DSA_IDX_HEADS, NC_DSA_LAYERS, NC_DSA_SPLIT_KV, NC_DSA_TOPK,
    NC_EPS_RMS, NC_GDP_CONV_CH, NC_GDP_CONV_K, NC_GDP_DK, NC_GDP_DV, NC_GDP_HEADS, NC_GDP_IN_ROWS,
    NC_GDP_LAYERS, NC_GDP_V_TOTAL, NC_HIDDEN_DIM, NC_MOE_EXPERTS, NC_MOE_HIDDEN, NC_MOE_LATENT,
    NC_MOE_TOPK, NC_VOCAB,
};

/// Per-sequence recurrent GDP/Conv (`32` layers) + DSA KV/Indexer (`8` layers) bank for slots `1..max_slots`.
/// Slot `0` reuses the engine's primary buffers (`+0 B` extra VRAM), anchored by
/// `nc_per_slot_state_geometry_exact_1680`.
pub(crate) struct NcExtraSlotBank {
    pub(crate) gdp_conv_states: Vec<DeviceBuf>, // 32 x [16896, 3] F32
    pub(crate) gdp_states: Vec<DeviceBuf>,      // 32 x [24, 64, 128] F32
    pub(crate) dsa_kv: Vec<NcDsaKvLayer>,       // 8 x [slot_max_ctx, ...] INT8 or BF16
}

impl NcExtraSlotBank {
    fn alloc(
        ctx: &Arc<CudaContextHandle>,
        slot_max_ctx: usize,
        kv_int8: bool,
    ) -> Result<Self, String> {
        let conv_bytes = NC_GDP_CONV_CH * (NC_GDP_CONV_K - 1) * 4;
        let state_bytes = NC_GDP_HEADS * NC_GDP_DK * NC_GDP_DV * 4;
        let mut gdp_conv_states = Vec::with_capacity(NC_GDP_LAYERS);
        let mut gdp_states = Vec::with_capacity(NC_GDP_LAYERS);
        for _ in 0..NC_GDP_LAYERS {
            gdp_conv_states.push(DeviceBuf::alloc_zeroed(ctx, conv_bytes)?);
            gdp_states.push(DeviceBuf::alloc_zeroed(ctx, state_bytes)?);
        }
        let mut dsa_kv = Vec::with_capacity(NC_DSA_LAYERS);
        for _ in 0..NC_DSA_LAYERS {
            dsa_kv.push(NcDsaKvLayer::alloc(ctx, slot_max_ctx, kv_int8)?);
        }
        Ok(Self {
            gdp_conv_states,
            gdp_states,
            dsa_kv,
        })
    }
}

/// Copyable snapshot of immutable device pointer tables & multi-slot scratch pointers (`#1680`),
/// allowing `record_multislot_decode_body_1680` to run inside CUDA Graph capture without borrow conflict.
#[derive(Clone, Copy)]
pub(crate) struct NcMultiSlotDevPtrs1680 {
    pub(crate) conv_ptrs: CUdeviceptr,
    pub(crate) gdp_ptrs: CUdeviceptr,
    pub(crate) k_ptrs: CUdeviceptr,
    pub(crate) ks_ptrs: CUdeviceptr,
    pub(crate) v_ptrs: CUdeviceptr,
    pub(crate) vs_ptrs: CUdeviceptr,
    pub(crate) idx_k_ptrs: CUdeviceptr,
    pub(crate) iks_ptrs: CUdeviceptr,
    pub(crate) d_tok_ids: CUdeviceptr,
    pub(crate) d_slot_ids: CUdeviceptr,
    pub(crate) d_slot_pos: CUdeviceptr,
    pub(crate) out_toks: CUdeviceptr,
    pub(crate) dsa_split_o: CUdeviceptr,
    pub(crate) dsa_split_ml: CUdeviceptr,
    pub(crate) topk_b16: CUdeviceptr,
    pub(crate) moe_uniq_ids_b16: CUdeviceptr,
    pub(crate) moe_uniq_packed_b16: CUdeviceptr,
}

/// Multi-slot (`C = 2..16`) state table, device pointer tables, scratch buffers, and `b = 1..16`
/// short-context (`seq_len <= 2048`) CUDA Graph cache (`nc_pro5000_72gb_c16_4k_vram_fit_1680`).
pub(crate) struct NcMultiSlotPool {
    pub(crate) max_slots: usize,
    pub(crate) slot_max_ctx: usize,
    pub(crate) slot_pos: Vec<usize>,
    pub(crate) extra_slots: Vec<NcExtraSlotBank>,
    pub(crate) conv_ptrs_dev: DeviceBuf,
    pub(crate) gdp_ptrs_dev: DeviceBuf,
    pub(crate) k_ptrs_dev: DeviceBuf,
    pub(crate) ks_ptrs_dev: Option<DeviceBuf>,
    pub(crate) v_ptrs_dev: DeviceBuf,
    pub(crate) vs_ptrs_dev: Option<DeviceBuf>,
    pub(crate) idx_k_ptrs_dev: DeviceBuf,
    pub(crate) iks_ptrs_dev: Option<DeviceBuf>,
    /// Packed `[16 * 3]` `i32`: `[tok_ids[0..16], slot_ids[0..16], slot_pos[0..16]]` (`192 B` H2D/step).
    pub(crate) step_ctrl_dev: DeviceBuf,
    pub(crate) out_toks_dev: DeviceBuf,        // [16] U32
    pub(crate) dsa_split_o_b16: DeviceBuf,     // [16, 8, 16, 256] F32 (2 MiB)
    pub(crate) dsa_split_ml_b16: DeviceBuf,    // [16, 8, 16, 2] F32 (16 KiB)
    pub(crate) topk_b16_dev: DeviceBuf,        // [16, 2048] I32 (128 KiB)
    pub(crate) moe_uniq_ids_b16: DeviceBuf,    // [160] I32
    pub(crate) moe_uniq_packed_b16: DeviceBuf, // [160] U32
    pub(crate) decode_graphs: HashMap<usize, CapturedGraphExec>,
}

impl NcMultiSlotPool {
    #[inline]
    fn dev_ptrs(&self) -> NcMultiSlotDevPtrs1680 {
        let ctrl_stride = (NC_MAX_SEQ_SLOTS_1680_SSOT * 4) as u64;
        NcMultiSlotDevPtrs1680 {
            conv_ptrs: self.conv_ptrs_dev.ptr,
            gdp_ptrs: self.gdp_ptrs_dev.ptr,
            k_ptrs: self.k_ptrs_dev.ptr,
            ks_ptrs: self.ks_ptrs_dev.as_ref().map_or(0, |b| b.ptr),
            v_ptrs: self.v_ptrs_dev.ptr,
            vs_ptrs: self.vs_ptrs_dev.as_ref().map_or(0, |b| b.ptr),
            idx_k_ptrs: self.idx_k_ptrs_dev.ptr,
            iks_ptrs: self.iks_ptrs_dev.as_ref().map_or(0, |b| b.ptr),
            d_tok_ids: self.step_ctrl_dev.ptr,
            d_slot_ids: self.step_ctrl_dev.ptr + ctrl_stride,
            d_slot_pos: self.step_ctrl_dev.ptr + 2 * ctrl_stride,
            out_toks: self.out_toks_dev.ptr,
            dsa_split_o: self.dsa_split_o_b16.ptr,
            dsa_split_ml: self.dsa_split_ml_b16.ptr,
            topk_b16: self.topk_b16_dev.ptr,
            moe_uniq_ids_b16: self.moe_uniq_ids_b16.ptr,
            moe_uniq_packed_b16: self.moe_uniq_packed_b16.ptr,
        }
    }
}

/// Panic- & error-safe RAII guard temporarily swapping Slot `slot >= 1`'s GDP/Conv + DSA KV buffers
/// into Slot `0` so `prefill_tokens` (including `#1679` `16K` macro-prefill) runs on any slot with
/// zero duplicate prefill code and immutable `CUdeviceptr` tables upon restoration.
struct Slot0SwapGuard1680<'a> {
    engine: &'a mut NemoChonkGpuEngine,
    slot: usize,
    saved_slot0_pos: usize,
}

impl<'a> Slot0SwapGuard1680<'a> {
    fn enter(engine: &'a mut NemoChonkGpuEngine, slot: usize) -> Self {
        let saved_slot0_pos = engine.pos;
        if slot > 0 {
            let cur_slot_pos = {
                let pool = engine
                    .multislot_pool
                    .as_mut()
                    .expect("multislot_pool checked by caller");
                let bank = &mut pool.extra_slots[slot - 1];
                std::mem::swap(&mut engine.gdp_conv_states, &mut bank.gdp_conv_states);
                std::mem::swap(&mut engine.gdp_states, &mut bank.gdp_states);
                std::mem::swap(&mut engine.dsa_kv, &mut bank.dsa_kv);
                pool.slot_pos[slot]
            };
            engine.pos = cur_slot_pos;
        }
        Self {
            engine,
            slot,
            saved_slot0_pos,
        }
    }
}

impl Drop for Slot0SwapGuard1680<'_> {
    fn drop(&mut self) {
        let new_slot_pos = self.engine.pos;
        if self.slot > 0 {
            if let Some(ref mut pool) = self.engine.multislot_pool {
                let bank = &mut pool.extra_slots[self.slot - 1];
                std::mem::swap(&mut self.engine.gdp_conv_states, &mut bank.gdp_conv_states);
                std::mem::swap(&mut self.engine.gdp_states, &mut bank.gdp_states);
                std::mem::swap(&mut self.engine.dsa_kv, &mut bank.dsa_kv);
                pool.slot_pos[self.slot] = new_slot_pos;
            }
            self.engine.pos = self.saved_slot0_pos;
        } else if let Some(ref mut pool) = self.engine.multislot_pool {
            pool.slot_pos[0] = new_slot_pos;
        }
    }
}

fn upload_u64_table_1680(ctx: &Arc<CudaContextHandle>, vals: &[u64]) -> Result<DeviceBuf, String> {
    let byte_len = vals.len() * 8;
    let buf = DeviceBuf::alloc_zeroed(ctx, byte_len)?;
    let bytes = unsafe { core::slice::from_raw_parts(vals.as_ptr().cast::<u8>(), byte_len) };
    buf.copy_from_host_bytes_fenced(bytes)?;
    Ok(buf)
}

impl NemoChonkGpuEngine {
    /// Configured sequence slot count (`1` when `init_slots` has not enabled multi-slot mode;
    /// governed by `nc_multislot_clamp_seqs_in_range_1680`).
    #[inline]
    pub fn max_slots(&self) -> usize {
        self.multislot_pool.as_ref().map_or(1, |p| p.max_slots)
    }

    /// Current sequence position of `slot` (`0..max_slots()`).
    #[inline]
    pub fn slot_pos(&self, slot: usize) -> usize {
        match self.multislot_pool.as_ref() {
            Some(p) if slot < p.slot_pos.len() => p.slot_pos[slot],
            _ if slot == 0 => self.pos,
            _ => 0,
        }
    }

    /// Initializes up to `C = 16` disjoint recurrent GDP + DSA KV sequence slots (`#1680`),
    /// clamping `seqs` via `nc_multislot_clamp_seqs_1680_ir` and `slot_max_ctx` via
    /// `nc_multislot_ctx_cap_1680_ir` (`nc_multislot_ctx_cap_never_exceeds_requested_1680`).
    pub fn init_slots(&mut self, seqs: usize) -> Result<usize, String> {
        self.bind_cuda_ctx()?;
        self.ctx.sync_compute()?;
        let clamped_seqs = nc_multislot_clamp_seqs_1680_ir(seqs as u64) as usize;
        if clamped_seqs <= 1 {
            self.multislot_pool = None;
            return Ok(1);
        }

        // Ensure canonical Slot-0 SSM parity (`0`) before recording flat GDP pointer table.
        if self.ssm_parity != 0 {
            if let Some(ref mut ckpt) = self.verify_ckpt {
                std::mem::swap(&mut self.gdp_conv_states, &mut ckpt.gdp_conv_alt);
                std::mem::swap(&mut self.gdp_states, &mut ckpt.gdp_states_alt);
            }
            self.ssm_parity = 0;
        }
        self.decode_graph = None;

        let free_vram = self.free_vram_bytes().unwrap_or(0);
        let slot_max_ctx = nc_multislot_ctx_cap_1680_ir(
            self.max_ctx as u64,
            clamped_seqs as u64,
            self.kv_int8,
            free_vram as u64,
        ) as usize;

        // If `slot_max_ctx < self.max_ctx`, shrink Slot 0's DSA KV caches first so all slots
        // share uniform `slot_max_ctx` and free VRAM is reclaimed before allocating extra banks.
        if slot_max_ctx < self.max_ctx {
            self.dsa_kv.clear();
            for _ in 0..NC_DSA_LAYERS {
                self.dsa_kv
                    .push(NcDsaKvLayer::alloc(&self.ctx, slot_max_ctx, self.kv_int8)?);
            }
            self.idx_scores = DeviceBuf::alloc_zeroed(&self.ctx, slot_max_ctx * 4)?;
            self.max_ctx = slot_max_ctx;
        }
        self.reset()?;

        let mut extra_slots = Vec::with_capacity(clamped_seqs - 1);
        for _ in 1..clamped_seqs {
            extra_slots.push(NcExtraSlotBank::alloc(
                &self.ctx,
                slot_max_ctx,
                self.kv_int8,
            )?);
        }

        // Build bijective flat pointer tables (`nc_multislot_gdp_flat_idx_disjoint_1680` &
        // `nc_multislot_dsa_flat_idx_disjoint_1680`).
        let mut conv_ptrs = vec![0u64; clamped_seqs * NC_GDP_LAYERS_SSOT];
        let mut gdp_ptrs = vec![0u64; clamped_seqs * NC_GDP_LAYERS_SSOT];
        for s in 0..clamped_seqs {
            let (c_vec, g_vec) = if s == 0 {
                (&self.gdp_conv_states, &self.gdp_states)
            } else {
                (
                    &extra_slots[s - 1].gdp_conv_states,
                    &extra_slots[s - 1].gdp_states,
                )
            };
            for g in 0..NC_GDP_LAYERS_SSOT {
                let flat = nc_multislot_gdp_flat_idx_1680_ir(s as u64, g as u64) as usize;
                conv_ptrs[flat] = c_vec[g].ptr;
                gdp_ptrs[flat] = g_vec[g].ptr;
            }
        }

        let mut k_ptrs = vec![0u64; clamped_seqs * NC_DSA_LAYERS_SSOT];
        let mut v_ptrs = vec![0u64; clamped_seqs * NC_DSA_LAYERS_SSOT];
        let mut ik_ptrs = vec![0u64; clamped_seqs * NC_DSA_LAYERS_SSOT];
        let mut ks_ptrs = vec![0u64; clamped_seqs * NC_DSA_LAYERS_SSOT];
        let mut vs_ptrs = vec![0u64; clamped_seqs * NC_DSA_LAYERS_SSOT];
        let mut iks_ptrs = vec![0u64; clamped_seqs * NC_DSA_LAYERS_SSOT];
        for s in 0..clamped_seqs {
            let kv_vec = if s == 0 {
                &self.dsa_kv
            } else {
                &extra_slots[s - 1].dsa_kv
            };
            for (d, kv_layer) in kv_vec.iter().enumerate().take(NC_DSA_LAYERS_SSOT) {
                let flat = nc_multislot_dsa_flat_idx_1680_ir(s as u64, d as u64) as usize;
                k_ptrs[flat] = kv_layer.k_cache.ptr;
                v_ptrs[flat] = kv_layer.v_cache.ptr;
                ik_ptrs[flat] = kv_layer.idx_k_cache.ptr;
                if self.kv_int8 {
                    ks_ptrs[flat] = kv_layer.k_scale.as_ref().unwrap().ptr;
                    vs_ptrs[flat] = kv_layer.v_scale.as_ref().unwrap().ptr;
                    iks_ptrs[flat] = kv_layer.idx_k_scale.as_ref().unwrap().ptr;
                }
            }
        }

        let conv_ptrs_dev = upload_u64_table_1680(&self.ctx, &conv_ptrs)?;
        let gdp_ptrs_dev = upload_u64_table_1680(&self.ctx, &gdp_ptrs)?;
        let k_ptrs_dev = upload_u64_table_1680(&self.ctx, &k_ptrs)?;
        let v_ptrs_dev = upload_u64_table_1680(&self.ctx, &v_ptrs)?;
        let idx_k_ptrs_dev = upload_u64_table_1680(&self.ctx, &ik_ptrs)?;
        let (ks_ptrs_dev, vs_ptrs_dev, iks_ptrs_dev) = if self.kv_int8 {
            (
                Some(upload_u64_table_1680(&self.ctx, &ks_ptrs)?),
                Some(upload_u64_table_1680(&self.ctx, &vs_ptrs)?),
                Some(upload_u64_table_1680(&self.ctx, &iks_ptrs)?),
            )
        } else {
            (None, None, None)
        };

        let step_ctrl_dev = DeviceBuf::alloc_zeroed(&self.ctx, NC_MAX_SEQ_SLOTS_1680_SSOT * 3 * 4)?;
        let out_toks_dev = DeviceBuf::alloc_zeroed(&self.ctx, NC_MAX_SEQ_SLOTS_1680_SSOT * 4)?;
        let dsa_split_o_b16 = DeviceBuf::alloc_zeroed(
            &self.ctx,
            NC_MAX_SEQ_SLOTS_1680_SSOT * NC_DSA_SPLIT_KV_SSOT * NC_DSA_HEADS * NC_DSA_HEAD_DIM * 4,
        )?;
        let dsa_split_ml_b16 = DeviceBuf::alloc_zeroed(
            &self.ctx,
            NC_MAX_SEQ_SLOTS_1680_SSOT * NC_DSA_SPLIT_KV_SSOT * NC_DSA_HEADS * 2 * 4,
        )?;
        let topk_b16_dev =
            DeviceBuf::alloc_zeroed(&self.ctx, NC_MAX_SEQ_SLOTS_1680_SSOT * NC_DSA_TOPK_SSOT * 4)?;
        let moe_uniq_ids_b16 =
            DeviceBuf::alloc_zeroed(&self.ctx, NC_MOE_DEDUP_MAX_GROUPS_B16_1680_SSOT * 4)?;
        let moe_uniq_packed_b16 =
            DeviceBuf::alloc_zeroed(&self.ctx, NC_MOE_DEDUP_MAX_GROUPS_B16_1680_SSOT * 4)?;

        let free_after = self.free_vram_bytes().unwrap_or(0);
        eprintln!(
            "[nemochonk-multislot #1680] initialized {} slots x {} ctx (kv_int8={}, free_vram={:.2} GiB)",
            clamped_seqs,
            slot_max_ctx,
            self.kv_int8,
            free_after as f64 / (1024.0 * 1024.0 * 1024.0),
        );

        self.multislot_pool = Some(NcMultiSlotPool {
            max_slots: clamped_seqs,
            slot_max_ctx,
            slot_pos: vec![0; clamped_seqs],
            extra_slots,
            conv_ptrs_dev,
            gdp_ptrs_dev,
            k_ptrs_dev,
            ks_ptrs_dev,
            v_ptrs_dev,
            vs_ptrs_dev,
            idx_k_ptrs_dev,
            iks_ptrs_dev,
            step_ctrl_dev,
            out_toks_dev,
            dsa_split_o_b16,
            dsa_split_ml_b16,
            topk_b16_dev,
            moe_uniq_ids_b16,
            moe_uniq_packed_b16,
            decode_graphs: HashMap::new(),
        });
        Ok(clamped_seqs)
    }

    /// Resets recurrent GDP & causal Conv1d state of `slot` (`0..max_slots()`) to exact zero
    /// (`nc_multislot_gdp_flat_idx_disjoint_1680`) without touching any sibling slot.
    pub fn reset_slot(&mut self, slot: usize) -> Result<(), String> {
        if self.multislot_pool.is_none() {
            if slot == 0 {
                return self.reset();
            }
            return Err(format!("slot {slot} out of range (max_slots=1)"));
        }
        let max_slots = self.max_slots();
        if slot >= max_slots {
            return Err(format!("slot {slot} out of range (max_slots={max_slots})"));
        }
        self.ctx.sync_compute()?;
        self.bump_gpu_state_gen();
        self.logits_valid = false;
        let stream = self.ctx.compute_stream;
        if slot == 0 {
            self.pos = 0;
            for buf in self.gdp_conv_states.iter().chain(self.gdp_states.iter()) {
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemsetD32Async)(buf.ptr, 0, buf.byte_len / 4, stream),
                        "cuMemsetD32Async(slot0_gdp)",
                    )?;
                }
            }
            if let Some(ref mut pool) = self.multislot_pool {
                pool.slot_pos[0] = 0;
            }
        } else if let Some(ref mut pool) = self.multislot_pool {
            pool.slot_pos[slot] = 0;
            let bank = &pool.extra_slots[slot - 1];
            for buf in bank.gdp_conv_states.iter().chain(bank.gdp_states.iter()) {
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemsetD32Async)(buf.ptr, 0, buf.byte_len / 4, stream),
                        "cuMemsetD32Async(extra_slot_gdp)",
                    )?;
                }
            }
        }
        self.ctx.sync_compute()
    }

    /// Prefills `prompt_ids` into `slot` (`0..max_slots()`), reusing `prefill_tokens`
    /// (`#1679` macro-prefill + cuBLASLt BF16/NVFP4 TC) via `Slot0SwapGuard1680` (`0-ULP` exact).
    pub fn prefill_slot(
        &mut self,
        slot: usize,
        prompt_ids: &[u32],
        need_logits: bool,
    ) -> Result<(u32, Option<Vec<f32>>), String> {
        let max_slots = self.max_slots();
        if slot >= max_slots {
            return Err(format!("slot {slot} out of range (max_slots={max_slots})"));
        }
        if prompt_ids.is_empty() {
            return Err("empty prompt".to_string());
        }
        if prompt_ids.len() > self.max_ctx {
            return Err(format!(
                "prompt length {} exceeds slot max_ctx {}",
                prompt_ids.len(),
                self.max_ctx
            ));
        }

        let guard = Slot0SwapGuard1680::enter(self, slot);
        let first_res = guard.engine.prefill_tokens(prompt_ids);
        let logits_res = match (&first_res, need_logits) {
            (Ok(_), true) => {
                if !guard.engine.logits_valid {
                    unsafe {
                        guard.engine.launch_linear_gemv(
                            guard.engine.output_weight.as_ptr(),
                            guard.engine.last_h_norm_bf16.ptr,
                            guard.engine.logits_f32.ptr,
                            NC_VOCAB as i32,
                            NC_DIM as i32,
                            1,
                            0,
                            guard.engine.ctx.compute_stream,
                        )?;
                    }
                    guard.engine.ctx.sync_compute()?;
                    guard.engine.logits_valid = true;
                }
                Some(guard.engine.read_logits())
            }
            _ => None,
        };
        drop(guard);

        let first_tok = first_res?;
        let logits_opt = match logits_res {
            Some(Ok(v)) => Some(v),
            Some(Err(e)) => return Err(e),
            None => None,
        };
        Ok((first_tok, logits_opt))
    }

    /// Projects `self.x_buf[row_idx, 0..3072]` (post-`final_norm_w` BF16 hidden state from the most
    /// recent `decode_batch_slots` call) through `self.output_weight` into `self.logits_f32` on demand
    /// for grammar / tool-choice constrained slots (`+0 B` extra logits VRAM!).
    pub fn compute_row_logits_from_x_buf(&mut self, row_idx: usize) -> Result<Vec<f32>, String> {
        if row_idx >= NC_MAX_SEQ_SLOTS_1680_SSOT {
            return Err(format!("row_idx {row_idx} out of bounds"));
        }
        unsafe {
            self.launch_linear_gemv(
                self.output_weight.as_ptr(),
                self.x_buf.ptr + (row_idx * NC_DIM * 2) as u64,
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

    /// Executes one `0-ULP` batched decode step across `b = slots.len()` (`1 <= b <= 16`) active
    /// distinct sequence slots (`nc_sm120_smem_cliffs_b16_1680`), returning the `b` greedy token IDs
    /// and leaving post-`final_norm_w` BF16 hidden states in `self.x_buf[0..b]` for optional
    /// per-slot constrained logit projection (`compute_row_logits_from_x_buf`).
    pub fn decode_batch_slots(
        &mut self,
        slots: &[usize],
        toks: &[u32],
    ) -> Result<Vec<u32>, String> {
        let b = slots.len();
        if b == 0 || b > NC_MAX_SEQ_SLOTS_1680_SSOT || toks.len() != b {
            return Err(format!(
                "invalid decode_batch_slots batch b={b} (toks={})",
                toks.len()
            ));
        }
        let max_slots = self.max_slots();
        if self.multislot_pool.is_none() {
            if b == 1 && slots[0] == 0 {
                let tok = self.forward_token(toks[0], false)?.unwrap_or(0);
                let _ = tok;
                // Fallback when pool is uninitialized: run standard single-token greedy step.
                // Rewind is unnecessary if we hadn't run; ensure init_slots(seqs) is used for C>=2.
                return Err("decode_batch_slots requires init_slots(seqs >= 2)".to_string());
            }
            return Err("decode_batch_slots requires init_slots(seqs >= 2)".to_string());
        }

        let mut seen_mask = 0u32;
        let mut slot_pos_snap = [0usize; NC_MAX_SEQ_SLOTS_1680_SSOT];
        let mut max_seq_len = 0usize;
        let mut host_ctrl = [0i32; NC_MAX_SEQ_SLOTS_1680_SSOT * 3];
        {
            let pool = self.multislot_pool.as_ref().unwrap();
            for i in 0..b {
                let s = slots[i];
                if s >= max_slots {
                    return Err(format!("slot {s} >= max_slots {max_slots}"));
                }
                if (seen_mask & (1u32 << s)) != 0 {
                    return Err(format!("duplicate slot {s} in decode_batch_slots"));
                }
                seen_mask |= 1u32 << s;
                let p = pool.slot_pos[s];
                if p >= pool.slot_max_ctx {
                    return Err(format!(
                        "slot {s} context {p} exceeded slot_max_ctx {}",
                        pool.slot_max_ctx
                    ));
                }
                slot_pos_snap[i] = p;
                max_seq_len = max_seq_len.max(p + 1);
                host_ctrl[i] = toks[i] as i32;
                host_ctrl[NC_MAX_SEQ_SLOTS_1680_SSOT + i] = s as i32;
                host_ctrl[2 * NC_MAX_SEQ_SLOTS_1680_SSOT + i] = p as i32;
            }
        }

        let ptrs = self.multislot_pool.as_ref().unwrap().dev_ptrs();
        self.bump_gpu_state_gen();
        self.logits_valid = false;

        let stream = self.ctx.compute_stream;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    ptrs.d_tok_ids,
                    host_ctrl.as_ptr().cast(),
                    host_ctrl.len() * 4,
                    stream,
                ),
                "HtoD(step_ctrl_dev_1680)",
            )?;
        }

        let graph_eligible = self.use_graph
            && !self.is_offloaded()
            && !nc_dsa_use_topk_1387_ir(max_seq_len as u64)
            && nc_cert_head_wide_verify_eligible_1677_ir(self.cert_head_enabled, b as u64)
            && self.cert_head.is_some()
            && !self.cert_head_force_overflow;

        if graph_eligible {
            let need_capture = !self
                .multislot_pool
                .as_ref()
                .unwrap()
                .decode_graphs
                .contains_key(&b);
            if need_capture {
                let ctx = Arc::clone(&self.ctx);
                let graph = CapturedGraphExec::capture(&ctx, |cap_stream| {
                    self.record_multislot_decode_body_1680(
                        ptrs,
                        &slots[..b],
                        &slot_pos_snap[..b],
                        max_seq_len,
                        cap_stream,
                    )
                })?;
                self.multislot_pool
                    .as_mut()
                    .unwrap()
                    .decode_graphs
                    .insert(b, graph);
            }
            self.multislot_pool
                .as_ref()
                .unwrap()
                .decode_graphs
                .get(&b)
                .unwrap()
                .replay()?;
        } else {
            self.record_multislot_decode_body_1680(
                ptrs,
                &slots[..b],
                &slot_pos_snap[..b],
                max_seq_len,
                stream,
            )?;
        }

        self.ctx.sync_compute()?;

        // Advance per-slot positions (`Slot 0` also mirrors `self.pos`).
        {
            let pool = self.multislot_pool.as_mut().unwrap();
            for &s in slots {
                pool.slot_pos[s] += 1;
                if s == 0 {
                    self.pos = pool.slot_pos[0];
                }
            }
        }

        let mut out_bytes = [0u8; NC_MAX_SEQ_SLOTS_1680_SSOT * 4];
        self.multislot_pool
            .as_ref()
            .unwrap()
            .out_toks_dev
            .copy_to_host_bytes(&mut out_bytes[..b * 4])?;
        let mut out = Vec::with_capacity(b);
        for i in 0..b {
            let off = i * 4;
            out.push(u32::from_le_bytes([
                out_bytes[off],
                out_bytes[off + 1],
                out_bytes[off + 2],
                out_bytes[off + 3],
            ]));
        }
        Ok(out)
    }

    /// Records all `40` hybrid GDP/DSA + Dense/MoE blocks + `0-ULP` LM Head for `b` active sequence
    /// slots onto `stream` (`nc_sm120_smem_cliffs_b16_1680`).
    fn record_multislot_decode_body_1680(
        &mut self,
        ptrs: NcMultiSlotDevPtrs1680,
        slots: &[usize],
        slot_pos_snap: &[usize],
        max_seq_len: usize,
        stream: CUstream,
    ) -> Result<(), String> {
        let b = slots.len();
        let any_topk = nc_dsa_use_topk_1387_ir(max_seq_len as u64);
        unsafe {
            // 1. Device-driven multi-slot token embedding -> Wide Residual streams [b, 3, 3072]
            {
                let mut p_emb = self.tok_embd.dev_ptr();
                let mut p_ids = ptrs.d_tok_ids;
                let mut p_str = self.streams_buf.ptr;
                let mut pb = b as i32;
                let mut args: [*mut c_void; 4] = [
                    (&mut p_emb as *mut CUdeviceptr).cast(),
                    (&mut p_ids as *mut CUdeviceptr).cast(),
                    (&mut p_str as *mut CUdeviceptr).cast(),
                    (&mut pb as *mut i32).cast(),
                ];
                self.launch(
                    self.fns.embed_wide_init_multislot_1680,
                    ((NC_DIM as u32).div_ceil(256), b as u32, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )?;
            }

            // 1b. Block 0 initial wide stream read + RMSNorm
            {
                let b0 = &self.blocks[0];
                if let FfnGpu::Moe(ref moe0) = b0.ffn {
                    let mut p_str = self.streams_buf.ptr;
                    let mut rw0 = b0.attn_conn.read_w[0];
                    let mut rw1 = b0.attn_conn.read_w[1];
                    let mut rw2 = b0.attn_conn.read_w[2];
                    let mut p_nw = b0.attn_norm_w.ptr;
                    let mut p_o = self.x_buf.ptr;
                    let mut srw0 = moe0.shortcut_read_w[0];
                    let mut srw1 = moe0.shortcut_read_w[1];
                    let mut srw2 = moe0.shortcut_read_w[2];
                    let mut p_snw = moe0.shortcut_norm_w.ptr;
                    let mut p_so = self.shortcut_buf.ptr;
                    let mut eps = NC_EPS_RMS;
                    let mut pb = b as i32;
                    let mut args: [*mut c_void; 13] = [
                        (&mut p_str as *mut CUdeviceptr).cast(),
                        (&mut rw0 as *mut f32).cast(),
                        (&mut rw1 as *mut f32).cast(),
                        (&mut rw2 as *mut f32).cast(),
                        (&mut p_nw as *mut CUdeviceptr).cast(),
                        (&mut p_o as *mut CUdeviceptr).cast(),
                        (&mut srw0 as *mut f32).cast(),
                        (&mut srw1 as *mut f32).cast(),
                        (&mut srw2 as *mut f32).cast(),
                        (&mut p_snw as *mut CUdeviceptr).cast(),
                        (&mut p_so as *mut CUdeviceptr).cast(),
                        (&mut eps as *mut f32).cast(),
                        (&mut pb as *mut i32).cast(),
                    ];
                    self.launch(
                        self.fns.wide_read_rmsnorm_dual,
                        (b as u32, 1, 1),
                        (256, 1, 1),
                        &mut args,
                        stream,
                    )?;
                } else {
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
            }

            // 2. All 40 hybrid blocks
            let n_blocks = self.blocks.len();
            let mut moe_ring_idx = 0usize;
            let lookahead_sched = self
                .offload_rt
                .as_ref()
                .is_some_and(|rt| rt.schedule == super::NcOffloadSchedule::ExactRouterLookahead);
            for bi in 0..n_blocks.min(NC_NUM_BLOCKS_SSOT) {
                let mut lookahead_fired = false;
                if lookahead_sched {
                    if let FfnGpu::Moe(ref moe) = self.blocks[bi].ffn {
                        if super::nc_offload_lookahead_active_1387_ir(
                            lookahead_sched,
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
                        {
                            let mut p_in = self.gdp_in_buf.ptr;
                            let mut p_cw = gdp.conv_w.ptr;
                            let mut p_cst = ptrs.conv_ptrs;
                            let mut p_sids = ptrs.d_slot_ids;
                            let mut p_cout = self.gdp_conv_out.ptr;
                            let mut p_gidx = gdp.gdp_idx as i32;
                            let mut pb = b as i32;
                            let mut args: [*mut c_void; 7] = [
                                (&mut p_in as *mut CUdeviceptr).cast(),
                                (&mut p_cw as *mut CUdeviceptr).cast(),
                                (&mut p_cst as *mut CUdeviceptr).cast(),
                                (&mut p_sids as *mut CUdeviceptr).cast(),
                                (&mut p_cout as *mut CUdeviceptr).cast(),
                                (&mut p_gidx as *mut i32).cast(),
                                (&mut pb as *mut i32).cast(),
                            ];
                            self.launch(
                                self.fns.gdp_conv_silu_multislot_1680,
                                ((NC_GDP_CONV_CH as u32).div_ceil(256), b as u32, 1),
                                (256, 1, 1),
                                &mut args,
                                stream,
                            )?;
                        }
                        {
                            let mut p_cout = self.gdp_conv_out.ptr;
                            let mut p_in = self.gdp_in_buf.ptr;
                            let mut p_na = gdp.neg_exp_a.ptr;
                            let mut p_dtb = gdp.dt_bias.ptr;
                            let mut p_onw = gdp.o_norm_w.ptr;
                            let mut p_gst = ptrs.gdp_ptrs;
                            let mut p_sids = ptrs.d_slot_ids;
                            let mut p_out = self.gdp_out_bf16.ptr;
                            let mut eps = NC_EPS_RMS;
                            let mut p_gidx = gdp.gdp_idx as i32;
                            let mut pb = b as i32;
                            let mut args: [*mut c_void; 11] = [
                                (&mut p_cout as *mut CUdeviceptr).cast(),
                                (&mut p_in as *mut CUdeviceptr).cast(),
                                (&mut p_na as *mut CUdeviceptr).cast(),
                                (&mut p_dtb as *mut CUdeviceptr).cast(),
                                (&mut p_onw as *mut CUdeviceptr).cast(),
                                (&mut p_gst as *mut CUdeviceptr).cast(),
                                (&mut p_sids as *mut CUdeviceptr).cast(),
                                (&mut p_out as *mut CUdeviceptr).cast(),
                                (&mut eps as *mut f32).cast(),
                                (&mut p_gidx as *mut i32).cast(),
                                (&mut pb as *mut i32).cast(),
                            ];
                            self.launch(
                                self.fns.gdp_householder3_multislot_1680,
                                (NC_GDP_HEADS as u32, b as u32, 1),
                                (512, 1, 1),
                                &mut args,
                                stream,
                            )?;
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
                        let dsa_idx = dsa.dsa_idx;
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
                            super::NC_DSA_IDX_DIM as i32,
                            NC_DIM as i32,
                            b as i32,
                            false,
                            stream,
                        )?;
                        if self.kv_int8 {
                            let mut p_qkv = self.dsa_qkv_buf.ptr;
                            let mut p_ikr = self.idx_k_raw.ptr;
                            let mut p_knw = dsa.idx_k_norm_w.ptr;
                            let mut p_knb = dsa.idx_k_norm_b.ptr;
                            let mut p_kc = ptrs.k_ptrs;
                            let mut p_ks = ptrs.ks_ptrs;
                            let mut p_vc = ptrs.v_ptrs;
                            let mut p_vs = ptrs.vs_ptrs;
                            let mut p_ik = ptrs.idx_k_ptrs;
                            let mut p_iks = ptrs.iks_ptrs;
                            let mut p_sids = ptrs.d_slot_ids;
                            let mut p_spos = ptrs.d_slot_pos;
                            let mut p_didx = dsa_idx as i32;
                            let mut pb = b as i32;
                            let mut args: [*mut c_void; 14] = [
                                (&mut p_qkv as *mut CUdeviceptr).cast(),
                                (&mut p_ikr as *mut CUdeviceptr).cast(),
                                (&mut p_knw as *mut CUdeviceptr).cast(),
                                (&mut p_knb as *mut CUdeviceptr).cast(),
                                (&mut p_kc as *mut CUdeviceptr).cast(),
                                (&mut p_ks as *mut CUdeviceptr).cast(),
                                (&mut p_vc as *mut CUdeviceptr).cast(),
                                (&mut p_vs as *mut CUdeviceptr).cast(),
                                (&mut p_ik as *mut CUdeviceptr).cast(),
                                (&mut p_iks as *mut CUdeviceptr).cast(),
                                (&mut p_sids as *mut CUdeviceptr).cast(),
                                (&mut p_spos as *mut CUdeviceptr).cast(),
                                (&mut p_didx as *mut i32).cast(),
                                (&mut pb as *mut i32).cast(),
                            ];
                            self.launch(
                                self.fns.dsa_kv_and_idx_k_store_multislot_int8_1680,
                                (b as u32, 1, 1),
                                (256, 1, 1),
                                &mut args,
                                stream,
                            )?;
                        } else {
                            let mut p_qkv = self.dsa_qkv_buf.ptr;
                            let mut p_ikr = self.idx_k_raw.ptr;
                            let mut p_knw = dsa.idx_k_norm_w.ptr;
                            let mut p_knb = dsa.idx_k_norm_b.ptr;
                            let mut p_kc = ptrs.k_ptrs;
                            let mut p_vc = ptrs.v_ptrs;
                            let mut p_ik = ptrs.idx_k_ptrs;
                            let mut p_sids = ptrs.d_slot_ids;
                            let mut p_spos = ptrs.d_slot_pos;
                            let mut p_didx = dsa_idx as i32;
                            let mut pb = b as i32;
                            let mut args: [*mut c_void; 11] = [
                                (&mut p_qkv as *mut CUdeviceptr).cast(),
                                (&mut p_ikr as *mut CUdeviceptr).cast(),
                                (&mut p_knw as *mut CUdeviceptr).cast(),
                                (&mut p_knb as *mut CUdeviceptr).cast(),
                                (&mut p_kc as *mut CUdeviceptr).cast(),
                                (&mut p_vc as *mut CUdeviceptr).cast(),
                                (&mut p_ik as *mut CUdeviceptr).cast(),
                                (&mut p_sids as *mut CUdeviceptr).cast(),
                                (&mut p_spos as *mut CUdeviceptr).cast(),
                                (&mut p_didx as *mut i32).cast(),
                                (&mut pb as *mut i32).cast(),
                            ];
                            self.launch(
                                self.fns.dsa_kv_and_idx_k_store_multislot_bf16_1680,
                                (b as u32, 1, 1),
                                (256, 1, 1),
                                &mut args,
                                stream,
                            )?;
                        }

                        // Compute per-slot Top-2048 indices for any slot whose `seq_len > 2048`!
                        let topk_all_ptr = if any_topk {
                            let pool = self.multislot_pool.as_ref().unwrap();
                            let mut long_rows = 0usize;
                            for &pos_t in slot_pos_snap.iter().take(b) {
                                if nc_dsa_use_topk_1387_ir((pos_t + 1) as u64) {
                                    long_rows += 1;
                                }
                            }
                            let split_o_byte_len = pool.dsa_split_o_b16.byte_len;
                            let split_o_aligned16 = (ptrs.dsa_split_o & 15) == 0;
                            if crate::generated_low_ir::nc_dsa_ms_rowpar_eligible_1702_ir(
                                self.dsa_ms_idx_mode_1702 as u64,
                                self.kv_int8,
                                self.is_offloaded(),
                                b as u64,
                                long_rows as u64,
                                max_seq_len as u64,
                                split_o_byte_len as u64,
                                split_o_aligned16,
                            ) {
                                // Issue `#1702` Arm B1: `+0 B` VRAM row-parallel independent-KV Pass 1 + Pass 2
                                // borrowing `[Q, W, hist, scores]` (`426,240 B <= 2 MiB`) inside `dsa_split_o_b16`
                                // prior to same-stream `dsa_mqa_decode_split_int8_u4_multislot_1680` full overwrite.
                                let q_base = ptrs.dsa_split_o
                                    + crate::generated_spec::NC_DSA_MS_Q_OFF_BYTES_1702_SSOT;
                                let w_base = ptrs.dsa_split_o
                                    + crate::generated_spec::NC_DSA_MS_W_OFF_BYTES_1702_SSOT;
                                let hist_base = ptrs.dsa_split_o
                                    + crate::generated_spec::NC_DSA_MS_HIST_OFF_BYTES_1702_SSOT;
                                let scores_base = ptrs.dsa_split_o
                                    + crate::generated_spec::NC_DSA_MS_SCORES_OFF_BYTES_1702_SSOT;
                                let q_row_bytes = NC_DSA_IDX_HEADS * NC_DSA_IDX_DIM * 4;
                                let w_row_bytes = NC_DSA_IDX_HEADS * 4;
                                for (t, &pos_t) in slot_pos_snap.iter().enumerate().take(b) {
                                    let seq_t = pos_t + 1;
                                    if nc_dsa_use_topk_1387_ir(seq_t as u64) {
                                        let x_row = self.x_buf.ptr + (t * NC_DIM * 2) as u64;
                                        {
                                            let mut p_x = x_row;
                                            let mut p_w = dsa.idx_q_in_norm_w.ptr;
                                            let mut p_b = dsa.idx_q_in_norm_b.ptr;
                                            let mut p_o = self.idx_q_norm.ptr;
                                            let mut eps = super::NC_EPS_IDX_LN;
                                            let mut args: [*mut c_void; 5] = [
                                                (&mut p_x as *mut CUdeviceptr).cast(),
                                                (&mut p_w as *mut CUdeviceptr).cast(),
                                                (&mut p_b as *mut CUdeviceptr).cast(),
                                                (&mut p_o as *mut CUdeviceptr).cast(),
                                                (&mut eps as *mut f32).cast(),
                                            ];
                                            self.launch(
                                                self.fns.layernorm_3072,
                                                (1, 1, 1),
                                                (256, 1, 1),
                                                &mut args,
                                                stream,
                                            )?;
                                        }
                                        self.launch_linear_gemv(
                                            dsa.idx_wq_b.as_ptr(),
                                            self.idx_q_norm.ptr,
                                            q_base + (t * q_row_bytes) as u64,
                                            (NC_DSA_IDX_HEADS * NC_DSA_IDX_DIM) as i32,
                                            NC_DIM as i32,
                                            1,
                                            0,
                                            stream,
                                        )?;
                                        self.launch_bf16_gemv(
                                            dsa.idx_weights_proj.ptr,
                                            x_row,
                                            w_base + (t * w_row_bytes) as u64,
                                            NC_DSA_IDX_HEADS as i32,
                                            NC_DIM as i32,
                                            1,
                                            0,
                                            stream,
                                        )?;
                                    }
                                }
                                let (d_ptr, n_elems) =
                                    crate::ffi_borrow::checked_memset_d32_ffi_args(
                                        hist_base,
                                        b * 2048,
                                        "memset(dsa_ms_hist_1702)",
                                    )?;
                                check_cu(
                                    (self.ctx.api.cuMemsetD32Async)(d_ptr, 0, n_elems, stream),
                                    "memset(dsa_ms_hist_1702)",
                                )?;
                                let score_stride =
                                    crate::generated_spec::NC_DSA_MS_MAX_CTX_1702_SSOT as i32;
                                let keys_per_cta =
                                    crate::generated_spec::NC_DSA_MS_PASS1_KEYS_PER_CTA_1702_SSOT;
                                let grid_x = (max_seq_len.div_ceil(keys_per_cta)) as u32;
                                {
                                    let mut p_qi = q_base;
                                    let mut p_wi = w_base;
                                    let mut p_ikp = ptrs.idx_k_ptrs;
                                    let mut p_iksp = ptrs.iks_ptrs;
                                    let mut p_sids = ptrs.d_slot_ids;
                                    let mut p_spos = ptrs.d_slot_pos;
                                    let mut p_sc = scores_base;
                                    let mut p_h = hist_base;
                                    let mut p_didx = dsa_idx as i32;
                                    let mut pb = b as i32;
                                    let mut pstr = score_stride;
                                    let mut args: [*mut c_void; 11] = [
                                        (&mut p_qi as *mut CUdeviceptr).cast(),
                                        (&mut p_wi as *mut CUdeviceptr).cast(),
                                        (&mut p_ikp as *mut CUdeviceptr).cast(),
                                        (&mut p_iksp as *mut CUdeviceptr).cast(),
                                        (&mut p_sids as *mut CUdeviceptr).cast(),
                                        (&mut p_spos as *mut CUdeviceptr).cast(),
                                        (&mut p_sc as *mut CUdeviceptr).cast(),
                                        (&mut p_h as *mut CUdeviceptr).cast(),
                                        (&mut p_didx as *mut i32).cast(),
                                        (&mut pb as *mut i32).cast(),
                                        (&mut pstr as *mut i32).cast(),
                                    ];
                                    self.launch(
                                        self.fns.dsa_indexer_scores_hist_multislot_int8_1702,
                                        (grid_x, b as u32, 1),
                                        (
                                            crate::generated_spec::NC_DSA_MS_PASS1_THREADS_1702_SSOT,
                                            1,
                                            1,
                                        ),
                                        &mut args,
                                        stream,
                                    )?;
                                }
                                {
                                    let mut p_sc = scores_base;
                                    let mut p_h = hist_base;
                                    let mut p_spos = ptrs.d_slot_pos;
                                    let mut p_tk = ptrs.topk_b16;
                                    let mut pb = b as i32;
                                    let mut pstr = score_stride;
                                    let mut args: [*mut c_void; 6] = [
                                        (&mut p_sc as *mut CUdeviceptr).cast(),
                                        (&mut p_h as *mut CUdeviceptr).cast(),
                                        (&mut p_spos as *mut CUdeviceptr).cast(),
                                        (&mut p_tk as *mut CUdeviceptr).cast(),
                                        (&mut pb as *mut i32).cast(),
                                        (&mut pstr as *mut i32).cast(),
                                    ];
                                    self.launch(
                                        self.fns.dsa_topk2048_select_multislot_1702,
                                        (b as u32, 1, 1),
                                        (
                                            crate::generated_spec::NC_DSA_MS_PASS2_THREADS_1702_SSOT,
                                            1,
                                            1,
                                        ),
                                        &mut args,
                                        stream,
                                    )?;
                                }
                            } else {
                                let direct_b0 =
                                    crate::generated_low_ir::nc_dsa_ms_direct_topk_b0_1702_ir(
                                        self.dsa_ms_idx_mode_1702 as u64,
                                        self.kv_int8,
                                        b as u64,
                                        long_rows as u64,
                                    );
                                for t in 0..b {
                                    let seq_t = slot_pos_snap[t] + 1;
                                    if nc_dsa_use_topk_1387_ir(seq_t as u64) {
                                        let s = slots[t];
                                        let kv_ref = if s == 0 {
                                            &self.dsa_kv[dsa_idx]
                                        } else {
                                            &pool.extra_slots[s - 1].dsa_kv[dsa_idx]
                                        };
                                        let dst_row_ptr =
                                            ptrs.topk_b16 + (t * NC_DSA_TOPK * 4) as u64;
                                        if direct_b0 {
                                            let _ = self.launch_dsa_indexer_single_to_raw(
                                                kv_ref,
                                                dsa,
                                                self.x_buf.ptr + (t * NC_DIM * 2) as u64,
                                                seq_t,
                                                dst_row_ptr,
                                                stream,
                                            )?;
                                        } else {
                                            let (tk_ptr, _) = self.launch_dsa_indexer_single_raw(
                                                kv_ref,
                                                dsa,
                                                self.x_buf.ptr + (t * NC_DIM * 2) as u64,
                                                seq_t,
                                                stream,
                                            )?;
                                            check_cu(
                                                (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                                    dst_row_ptr,
                                                    tk_ptr,
                                                    NC_DSA_TOPK * 4,
                                                    stream,
                                                ),
                                                "DtoD(topk_b16_row_1680)",
                                            )?;
                                        }
                                    }
                                }
                            }
                            ptrs.topk_b16
                        } else {
                            0
                        };

                        let n_splits = NC_DSA_SPLIT_KV as i32;
                        if self.kv_int8 {
                            let mut p_qkv = self.dsa_qkv_buf.ptr;
                            let mut p_kc = ptrs.k_ptrs;
                            let mut p_ks = ptrs.ks_ptrs;
                            let mut p_vc = ptrs.v_ptrs;
                            let mut p_vs = ptrs.vs_ptrs;
                            let mut p_sids = ptrs.d_slot_ids;
                            let mut p_spos = ptrs.d_slot_pos;
                            let mut p_tk = topk_all_ptr;
                            let mut p_so = ptrs.dsa_split_o;
                            let mut p_sml = ptrs.dsa_split_ml;
                            let mut p_didx = dsa_idx as i32;
                            let mut p_ns = n_splits;
                            let mut pb = b as i32;
                            let mut args: [*mut c_void; 13] = [
                                (&mut p_qkv as *mut CUdeviceptr).cast(),
                                (&mut p_kc as *mut CUdeviceptr).cast(),
                                (&mut p_ks as *mut CUdeviceptr).cast(),
                                (&mut p_vc as *mut CUdeviceptr).cast(),
                                (&mut p_vs as *mut CUdeviceptr).cast(),
                                (&mut p_sids as *mut CUdeviceptr).cast(),
                                (&mut p_spos as *mut CUdeviceptr).cast(),
                                (&mut p_tk as *mut CUdeviceptr).cast(),
                                (&mut p_so as *mut CUdeviceptr).cast(),
                                (&mut p_sml as *mut CUdeviceptr).cast(),
                                (&mut p_didx as *mut i32).cast(),
                                (&mut p_ns as *mut i32).cast(),
                                (&mut pb as *mut i32).cast(),
                            ];
                            self.launch(
                                self.fns.dsa_mqa_decode_split_int8_u4_multislot_1680,
                                (NC_DSA_HEADS as u32, n_splits as u32, b as u32),
                                (256, 1, 1),
                                &mut args,
                                stream,
                            )?;
                        } else {
                            let mut p_qkv = self.dsa_qkv_buf.ptr;
                            let mut p_kc = ptrs.k_ptrs;
                            let mut p_vc = ptrs.v_ptrs;
                            let mut p_sids = ptrs.d_slot_ids;
                            let mut p_spos = ptrs.d_slot_pos;
                            let mut p_tk = topk_all_ptr;
                            let mut p_so = ptrs.dsa_split_o;
                            let mut p_sml = ptrs.dsa_split_ml;
                            let mut p_didx = dsa_idx as i32;
                            let mut p_ns = n_splits;
                            let mut pb = b as i32;
                            let mut args: [*mut c_void; 11] = [
                                (&mut p_qkv as *mut CUdeviceptr).cast(),
                                (&mut p_kc as *mut CUdeviceptr).cast(),
                                (&mut p_vc as *mut CUdeviceptr).cast(),
                                (&mut p_sids as *mut CUdeviceptr).cast(),
                                (&mut p_spos as *mut CUdeviceptr).cast(),
                                (&mut p_tk as *mut CUdeviceptr).cast(),
                                (&mut p_so as *mut CUdeviceptr).cast(),
                                (&mut p_sml as *mut CUdeviceptr).cast(),
                                (&mut p_didx as *mut i32).cast(),
                                (&mut p_ns as *mut i32).cast(),
                                (&mut pb as *mut i32).cast(),
                            ];
                            self.launch(
                                self.fns.dsa_mqa_decode_split_bf16_u4_multislot_1680,
                                (NC_DSA_HEADS as u32, n_splits as u32, b as u32),
                                (256, 1, 1),
                                &mut args,
                                stream,
                            )?;
                        }
                        {
                            let mut p_so = ptrs.dsa_split_o;
                            let mut p_sml = ptrs.dsa_split_ml;
                            let mut p_out = self.dsa_out_bf16.ptr;
                            let mut p_ns = n_splits;
                            let mut pb = b as i32;
                            let mut args: [*mut c_void; 5] = [
                                (&mut p_so as *mut CUdeviceptr).cast(),
                                (&mut p_sml as *mut CUdeviceptr).cast(),
                                (&mut p_out as *mut CUdeviceptr).cast(),
                                (&mut p_ns as *mut i32).cast(),
                                (&mut pb as *mut i32).cast(),
                            ];
                            self.launch(
                                self.fns.dsa_mqa_split_merge_batch,
                                (NC_DSA_HEADS as u32, 1, b as u32),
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

                // FFN sublayer (`None`, `Dense`, or `Moe`)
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
                        } else {
                            // Overlap Shared Expert on `compute_stream` behind CPU cold-expert AVX2 + Dual-Bus PCIe!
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
                        let mut has_cpu_work = false;
                        let mut cpu_accum_dev_ptr: CUdeviceptr = 0;
                        let mut cpu_dedup_ready = false;
                        let mut gpu_uniq_cnt = b * NC_MOE_TOPK;
                        let mut had_blocking_dma = false;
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
                                    // Issue `#1715`: All `1 <= b <= 16` offloaded multi-slot waves route through
                                    // `resolve_hybrid_or_h2d` (`hits + k_pcie <= cap_slots`, excess misses -> AVX2 `NcCpuMoePool`).
                                    let plan =
                                        rt.resolve_hybrid_or_h2d(off, b, ring_slot, stream)?;
                                    had_blocking_dma = plan.had_blocking_dma;
                                    if plan.had_blocking_dma {
                                        if lookahead_fired {
                                            rt.wait_w1_on_compute(stream)?;
                                        } else {
                                            rt.wait_w2_on_compute(stream)?;
                                        }
                                    }
                                    has_cpu_work = plan.has_cpu_work;
                                    cpu_accum_dev_ptr = plan.cpu_accum_dev_ptr;
                                    if super::nc_batch_use_gemv_1387_ir(b as u64) {
                                        cpu_dedup_ready = true;
                                        gpu_uniq_cnt = plan.gpu_uniq_cnt;
                                    }
                                }
                            }
                        }

                        let ids_ptr = if m_is_off {
                            self.offload_rt
                                .as_ref()
                                .map_or(self.moe_top_ids.ptr, |r| r.d_slot_ids.ptr)
                        } else {
                            self.moe_top_ids.ptr
                        };

                        if crate::generated_low_ir::nc_moe_use_group_dedup_b32_1716_ir(b as u64) {
                            // `5 <= b <= 16` (resident & offloaded!): `MAX_GROUP_K = 3` (`24 KiB <= 31,744 B` -> `2 CTAs/SM`)
                            // deduplicated NVFP4 MoE (`#1680` / `#1715` / `#1724`, `100% 0-ULP`).
                            let max_groups = (b * NC_MOE_TOPK) as u32;
                            if !m_is_off {
                                let use_5warp =
                                    crate::generated_low_ir::nc_moe_dedup_5warp_eligible_1724_ir(
                                        self.moe_dedup_5warp_1724,
                                        m_is_off,
                                        b as u64,
                                    );
                                {
                                    let mut p_ids = ids_ptr;
                                    let mut p_uid = ptrs.moe_uniq_ids_b16;
                                    let mut p_upk = ptrs.moe_uniq_packed_b16;
                                    let mut pb = b as i32;
                                    let mut args: [*mut c_void; 4] = [
                                        (&mut p_ids as *mut CUdeviceptr).cast(),
                                        (&mut p_uid as *mut CUdeviceptr).cast(),
                                        (&mut p_upk as *mut CUdeviceptr).cast(),
                                        (&mut pb as *mut i32).cast(),
                                    ];
                                    if use_5warp {
                                        self.launch(
                                            self.fns.moe_group_dedup_b16_5warp_1724,
                                            (1, 1, 1),
                                            (
                                                crate::generated_spec::NC_MOE_DEDUP_5WARP_THREADS_1724_SSOT,
                                                1,
                                                1,
                                            ),
                                            &mut args,
                                            stream,
                                        )?;
                                    } else {
                                        self.launch(
                                            self.fns.moe_group_dedup_b16_1680,
                                            (1, 1, 1),
                                            (32, 1, 1),
                                            &mut args,
                                            stream,
                                        )?;
                                    }
                                }
                                {
                                    let mut p_w1 = m_ptrs.0;
                                    let mut p_s1 = m_ptrs.1;
                                    let mut p_s2 = m_ptrs.2;
                                    let mut p_gd = self.moe_gate_down.ptr;
                                    let mut p_uid = ptrs.moe_uniq_ids_b16;
                                    let mut p_upk = ptrs.moe_uniq_packed_b16;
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
                                        self.fns.moe_nvfp4_w1_dedup_b16_1680,
                                        ((NC_MOE_HIDDEN as u32) / 32, max_groups, 1),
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
                                    let mut p_uid = ptrs.moe_uniq_ids_b16;
                                    let mut p_upk = ptrs.moe_uniq_packed_b16;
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
                                        self.fns.moe_nvfp4_w2_dedup_b16_1680,
                                        ((NC_MOE_LATENT as u32) / 16, max_groups, 1),
                                        (256, 1, 1),
                                        &mut args,
                                        stream,
                                    )?;
                                }
                            } else {
                                {
                                    let mut p_ids = ids_ptr;
                                    let mut p_uid = ptrs.moe_uniq_ids_b16;
                                    let mut p_upk = ptrs.moe_uniq_packed_b16;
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
                                    let mut p_uid = ptrs.moe_uniq_ids_b16;
                                    let mut p_upk = ptrs.moe_uniq_packed_b16;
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
                                if lookahead_fired && had_blocking_dma {
                                    if let Some(ref rt) = self.offload_rt {
                                        rt.wait_w2_on_compute(stream)?;
                                    }
                                }
                                {
                                    let mut p_w2 = m_ptrs.3;
                                    let mut p_s1 = m_ptrs.4;
                                    let mut p_s2 = m_ptrs.5;
                                    let mut p_mid = self.moe_mid_f16.ptr;
                                    let mut p_uid = ptrs.moe_uniq_ids_b16;
                                    let mut p_upk = ptrs.moe_uniq_packed_b16;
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
                            }
                        } else if nc_small_batch_wshare_1387_ir(b as u64) {
                            // `2 <= b <= 4` (resident & offloaded!): deduplicated MoE (`<= 32 KiB` SMEM).
                            let (uid_ptr, umk_ptr, usl_ptr, launch_groups) = if cpu_dedup_ready {
                                let rt = self.offload_rt.as_ref().unwrap();
                                (
                                    rt.d_uniq_ids_ptr(),
                                    rt.d_uniq_mask_ptr(),
                                    rt.d_uniq_slots_ptr(),
                                    gpu_uniq_cnt as u32,
                                )
                            } else {
                                let max_groups = (b * NC_MOE_TOPK) as u32;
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
                                    max_groups,
                                )
                            };
                            if launch_groups > 0 {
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
                                        ((NC_MOE_HIDDEN as u32) / 8, launch_groups, 1),
                                        (128, 1, 1),
                                        &mut args,
                                        stream,
                                    )?;
                                }
                                if lookahead_fired && had_blocking_dma {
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
                                        ((NC_MOE_LATENT as u32) / 8, launch_groups, 1),
                                        (256, 1, 1),
                                        (b as u32) * 8192,
                                        &mut args,
                                        stream,
                                    )?;
                                }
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
                            if lookahead_fired && had_blocking_dma {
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
                                if has_cpu_work {
                                    rt.join_cpu_cold_moe();
                                }
                            }
                        }

                        if has_cpu_work {
                            let mut p_part = self.moe_w2_part_f32.ptr;
                            let mut p_sids = ids_ptr;
                            let mut p_cpu = cpu_accum_dev_ptr;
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

                        // Shared Expert (if not already overlapped via lookahead) + Routed Up-Projection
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

                // Inter-block wide residual write + next-block read (or final readout into `x_buf[0..b]`)
                if super::nc_block_has_next_1387_ir(bi as u64, n_blocks as u64) {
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
                } else {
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
                }
            }

            // 3. `0-ULP` Certified Cauchy-Schwarz LM Head (`1 <= b <= 16`) -> `out_toks_dev[0..b]`!
            if nc_cert_head_wide_verify_eligible_1677_ir(self.cert_head_enabled, b as u64)
                && !self.cert_head_force_overflow
            {
                if let Some(ref ch) = self.cert_head {
                    ch.enqueue_greedy(self.x_buf.ptr, ptrs.out_toks, 0, b, 0, stream)?;
                    return Ok(());
                }
            }

            // Zero-extra-VRAM `0-ULP` full-vocab fallback when `CertHead` is disabled.
            let n_blocks_arg = (NC_VOCAB as u32).div_ceil(1024);
            for r in 0..b {
                self.launch_linear_gemv(
                    self.output_weight.as_ptr(),
                    self.x_buf.ptr + (r * NC_DIM * 2) as u64,
                    self.logits_f32.ptr,
                    NC_VOCAB as i32,
                    NC_DIM as i32,
                    1,
                    0,
                    stream,
                )?;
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
                    let mut p_out = ptrs.out_toks + (r * 4) as u64;
                    let mut p_dp: CUdeviceptr = 0;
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
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use crate::generated_low_ir::{
        nc_moe_use_group_dedup_b16_1680_ir, nc_multislot_clamp_seqs_1680_ir,
        nc_multislot_ctx_cap_1680_ir, nc_multislot_defer_long_prefill_1680_ir,
        nc_multislot_dsa_flat_idx_1680_ir, nc_multislot_gdp_flat_idx_1680_ir,
        nc_nvfp4_use_b16_smem_1680_ir,
    };
    use crate::generated_spec::{
        NC_DSA_LAYERS_SSOT, NC_GDP_LAYERS_SSOT, NC_MAX_SEQ_SLOTS_1680_SSOT,
        NC_MOE_DEDUP_MAX_GROUPS_B16_1680_SSOT, NC_MOE_DEDUP_MAX_GROUP_K_1680_SSOT,
        NC_MOE_W2_DEDUP_B16_SMEM_BYTES_1680_SSOT, NC_MULTISLOT_DEFAULT_CTX_1680_SSOT,
    };

    #[test]
    fn test_nc_multislot_ssot_invariants_1680() {
        assert_eq!(NC_MAX_SEQ_SLOTS_1680_SSOT, 16);
        assert_eq!(NC_MULTISLOT_DEFAULT_CTX_1680_SSOT, 4096);
        assert_eq!(NC_MOE_DEDUP_MAX_GROUP_K_1680_SSOT, 3);
        assert_eq!(NC_MOE_DEDUP_MAX_GROUPS_B16_1680_SSOT, 160);
        assert_eq!(NC_MOE_W2_DEDUP_B16_SMEM_BYTES_1680_SSOT, 24576);

        assert_eq!(nc_multislot_clamp_seqs_1680_ir(0), 1);
        assert_eq!(nc_multislot_clamp_seqs_1680_ir(1), 1);
        assert_eq!(nc_multislot_clamp_seqs_1680_ir(16), 16);
        assert_eq!(nc_multislot_clamp_seqs_1680_ir(64), 16);

        // Bijective flat index checks across all 16 x 32 GDP and 16 x 8 DSA slots.
        for s1 in 0..NC_MAX_SEQ_SLOTS_1680_SSOT as u64 {
            for g1 in 0..NC_GDP_LAYERS_SSOT as u64 {
                let idx1 = nc_multislot_gdp_flat_idx_1680_ir(s1, g1);
                assert!(idx1 < (NC_MAX_SEQ_SLOTS_1680_SSOT * NC_GDP_LAYERS_SSOT) as u64);
                for s2 in 0..NC_MAX_SEQ_SLOTS_1680_SSOT as u64 {
                    for g2 in 0..NC_GDP_LAYERS_SSOT as u64 {
                        if (s1, g1) != (s2, g2) {
                            assert_ne!(idx1, nc_multislot_gdp_flat_idx_1680_ir(s2, g2));
                        }
                    }
                }
            }
            for d1 in 0..NC_DSA_LAYERS_SSOT as u64 {
                let idx1 = nc_multislot_dsa_flat_idx_1680_ir(s1, d1);
                assert!(idx1 < (NC_MAX_SEQ_SLOTS_1680_SSOT * NC_DSA_LAYERS_SSOT) as u64);
                for s2 in 0..NC_MAX_SEQ_SLOTS_1680_SSOT as u64 {
                    for d2 in 0..NC_DSA_LAYERS_SSOT as u64 {
                        if (s1, d1) != (s2, d2) {
                            assert_ne!(idx1, nc_multislot_dsa_flat_idx_1680_ir(s2, d2));
                        }
                    }
                }
            }
        }

        // 20 GiB free VRAM on 72 GB PRO 5000 comfortably admits 16 x 4096 INT8 slots.
        assert_eq!(
            nc_multislot_ctx_cap_1680_ir(4096, 16, true, 20 * 1024 * 1024 * 1024),
            4096
        );
        assert!(!nc_multislot_defer_long_prefill_1680_ir(true, false, 4096));
        assert!(!nc_multislot_defer_long_prefill_1680_ir(true, true, 512));
        assert!(nc_multislot_defer_long_prefill_1680_ir(true, true, 513));

        assert!(!nc_moe_use_group_dedup_b16_1680_ir(false, 4));
        assert!(nc_moe_use_group_dedup_b16_1680_ir(false, 5));
        assert!(nc_moe_use_group_dedup_b16_1680_ir(false, 16));
        assert!(!nc_moe_use_group_dedup_b16_1680_ir(true, 16));

        assert!(!nc_nvfp4_use_b16_smem_1680_ir(4, 3072));
        assert!(nc_nvfp4_use_b16_smem_1680_ir(16, 3072));
        assert!(nc_nvfp4_use_b16_smem_1680_ir(16, 1536));
        assert!(nc_nvfp4_use_b16_smem_1680_ir(16, 768));
        assert!(!nc_nvfp4_use_b16_smem_1680_ir(16, 128));
    }

    /// Physical `RTX PRO 5000 72 GB` test (`NC_MODEL_DIR=/models/canonical/nemochonk-nano-95b-a7b-preview`):
    /// Verifies `16/16` `C = 1 == C = 16` `100% 0-ULP` token parity across diverse prompts,
    /// cross-slot poison/reset isolation, and mid-flight slot replacement.
    #[test]
    fn test_nc_gpu_c16_multislot_0ulp_parity_and_isolation_1680() -> Result<(), String> {
        let Ok(dir_str) = std::env::var("NC_MODEL_DIR") else {
            return Ok(());
        };
        let dir = Path::new(&dir_str);
        if !dir.is_dir() {
            return Ok(());
        }
        std::env::set_var("LEANSONIC_NC_KV_INT8", "1");
        let tok = super::super::tekken::TekkenTokenizer::load_from_dir(dir)
            .map_err(|e| format!("load tekken: {e}"))?;
        let prompts: [&str; 16] = [
            "Write a Rust function that computes greatest common divisor.",
            "Explain Blackwell SM120 shared memory carveout cliffs in 3 bullet points.",
            "Prove by induction that 1 + 2 + ... + n = n(n+1)/2.",
            "Give a concise recipe for Japanese miso soup.",
            "Write a Python binary search implementation over a sorted list.",
            "Summarize how causal 1D convolution works in state-space models.",
            "Translate 'Knowledge is power' into French, German, and Spanish.",
            "List the 8 planets of the solar system in order from the Sun.",
            "Write a SQL query counting active users per country.",
            "Explain why IEEE-754 floating-point addition is not associative.",
            "Give 3 advantages of Rust ownership and borrowing.",
            "Compute 37 * 43 step by step.",
            "Describe how HTTP Server-Sent Events work.",
            "Write a short haiku about snow on cedar trees.",
            "Explain the difference between TCP and UDP.",
            "Give a 4-line JSON object representing a book record.",
        ];
        let gen_steps = 20usize;

        let mut engine = crate::nemochonk_gpu::NemoChonkGpuEngine::load_from_dir(dir, 2048)?;

        // 1. Collect C=1 solo ground-truth token trajectories for all 16 prompts.
        let mut encoded = Vec::with_capacity(16);
        let mut solo_trajs = Vec::with_capacity(16);
        for p in &prompts {
            let ids = tok.encode_chat_prompt(p, "low");
            let first = engine.prefill_tokens(&ids)?;
            let mut seq = vec![first];
            let mut cur = first;
            for _ in 1..gen_steps {
                cur = engine.forward_token(cur, true)?.unwrap_or(0);
                seq.push(cur);
            }
            encoded.push(ids);
            solo_trajs.push(seq);
        }

        // 2. Initialize C=16 multi-slot pool on the exact same engine.
        let n_slots = engine.init_slots(16)?;
        assert_eq!(n_slots, 16);

        // Poison slot 7 with garbage prompt, then reset_slot(7) and verify clean isolation.
        let poison_ids = tok.encode_chat_prompt("POISON NOISE 999999 !@#$%^&*()", "high");
        let _ = engine.prefill_slot(7, &poison_ids, false)?;
        let _ = engine.decode_batch_slots(&[7], &[42])?;
        engine.reset_slot(7)?;

        // 3. Prefill all 16 slots (shuffled order) and run `gen_steps - 1` C=16 batched decode steps.
        let mut batch_trajs: Vec<Vec<u32>> = vec![Vec::new(); 16];
        let order = [7, 0, 15, 3, 12, 1, 9, 4, 14, 2, 11, 6, 8, 5, 13, 10];
        for &s in &order {
            let (first, _) = engine.prefill_slot(s, &encoded[s], false)?;
            assert_eq!(
                first, solo_trajs[s][0],
                "slot {s} prefill first_tok mismatch vs C=1 solo"
            );
            batch_trajs[s].push(first);
        }

        let all_slots: Vec<usize> = (0..16).collect();
        for step in 1..gen_steps {
            let cur_toks: Vec<u32> = (0..16).map(|s| *batch_trajs[s].last().unwrap()).collect();
            let next_toks = engine.decode_batch_slots(&all_slots, &cur_toks)?;
            for ((s, &got), solo) in next_toks.iter().enumerate().zip(solo_trajs.iter()) {
                assert_eq!(
                    got, solo[step],
                    "C=16 vs C=1 0-ULP mismatch at slot={s}, step={step}"
                );
                batch_trajs[s].push(got);
            }
        }

        // 4. Mid-flight slot replacement: reset & re-prefill slot 3 with prompt 0 while other slots continue!
        engine.reset_slot(3)?;
        let (re_first, _) = engine.prefill_slot(3, &encoded[0], false)?;
        assert_eq!(re_first, solo_trajs[0][0]);
        let mut re_cur = re_first;
        for (step, &want) in solo_trajs[0].iter().enumerate().take(8).skip(1) {
            let next =
                engine.decode_batch_slots(&[3, 11], &[re_cur, *batch_trajs[11].last().unwrap()])?;
            assert_eq!(
                next[0], want,
                "mid-flight slot 3 replacement mismatch at step={step}"
            );
            re_cur = next[0];
        }
        Ok(())
    }

    use super::{check_cu, DeviceBuf, NemoChonkGpuEngine};

    fn paired_bootstrap_ci_pct_wave2(a_samples: &[f64], b_samples: &[f64]) -> (f64, f64, f64) {
        let n = a_samples.len().min(b_samples.len());
        assert!(n >= 2);
        let ratios: Vec<f64> = (0..n)
            .map(|i| (b_samples[i] - a_samples[i]) / a_samples[i] * 100.0)
            .collect();
        let mut sorted_r = ratios.clone();
        sorted_r.sort_by(|x, y| x.total_cmp(y));
        let med_pct = sorted_r[n / 2];

        let mut seed = 0x1702_1724_u64;
        let mut next_idx = || -> usize {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 33) as usize) % n
        };
        let n_boot = 10_000usize;
        let mut means = Vec::with_capacity(n_boot);
        for _ in 0..n_boot {
            let mut s = 0.0f64;
            for _ in 0..n {
                s += ratios[next_idx()];
            }
            means.push(s / (n as f64));
        }
        means.sort_by(|x, y| x.total_cmp(y));
        (med_pct, means[250], means[9750])
    }

    struct MultiSlotRecurrentSnap {
        base_pos: Vec<usize>,
        s0_conv: Vec<Vec<u8>>,
        s0_gdp: Vec<Vec<u8>>,
        extra_conv: Vec<Vec<Vec<u8>>>,
        extra_gdp: Vec<Vec<Vec<u8>>>,
    }

    impl MultiSlotRecurrentSnap {
        fn capture(engine: &NemoChonkGpuEngine) -> Result<Self, String> {
            engine.ctx.sync_compute()?;
            let pool = engine.multislot_pool.as_ref().unwrap();
            let base_pos = pool.slot_pos.clone();
            let dump_vec = |bufs: &[DeviceBuf]| -> Result<Vec<Vec<u8>>, String> {
                let mut out = Vec::with_capacity(bufs.len());
                for b in bufs {
                    let mut v = vec![0u8; b.byte_len];
                    b.copy_to_host_bytes(&mut v)?;
                    out.push(v);
                }
                Ok(out)
            };
            let s0_conv = dump_vec(&engine.gdp_conv_states)?;
            let s0_gdp = dump_vec(&engine.gdp_states)?;
            let mut extra_conv = Vec::with_capacity(pool.extra_slots.len());
            let mut extra_gdp = Vec::with_capacity(pool.extra_slots.len());
            for bank in &pool.extra_slots {
                extra_conv.push(dump_vec(&bank.gdp_conv_states)?);
                extra_gdp.push(dump_vec(&bank.gdp_states)?);
            }
            Ok(Self {
                base_pos,
                s0_conv,
                s0_gdp,
                extra_conv,
                extra_gdp,
            })
        }

        fn restore(&self, engine: &mut NemoChonkGpuEngine) -> Result<(), String> {
            engine.ctx.sync_compute()?;
            for (dst, src) in engine.gdp_conv_states.iter().zip(self.s0_conv.iter()) {
                dst.copy_from_host_bytes_fenced(src)?;
            }
            for (dst, src) in engine.gdp_states.iter().zip(self.s0_gdp.iter()) {
                dst.copy_from_host_bytes_fenced(src)?;
            }
            let pool = engine.multislot_pool.as_mut().unwrap();
            for ((bank, c_list), g_list) in pool
                .extra_slots
                .iter()
                .zip(self.extra_conv.iter())
                .zip(self.extra_gdp.iter())
            {
                for (dst, src) in bank.gdp_conv_states.iter().zip(c_list.iter()) {
                    dst.copy_from_host_bytes_fenced(src)?;
                }
                for (dst, src) in bank.gdp_states.iter().zip(g_list.iter()) {
                    dst.copy_from_host_bytes_fenced(src)?;
                }
            }
            pool.slot_pos.copy_from_slice(&self.base_pos);
            engine.pos = self.base_pos[0];
            engine.ctx.sync_compute()
        }
    }

    /// Physical `RTX PRO 5000 72 GB` harness for Issue `#1724`:
    /// Verifies `100% 0-ULP` parity across `B = 5..16` (graph ON/OFF & skewed prompts) and runs
    /// `N = 20` interleaved `ABBA` pairs (`16 x 256` steady decode tokens) with paired bootstrap 95% CI.
    #[test]
    #[ignore]
    fn gpu_1724_nc_multislot_5warp_dedup_0ulp_and_abba() -> Result<(), String> {
        use std::path::Path;
        use std::time::Instant;

        let dir_str = std::env::var("NC_MODEL_DIR")
            .unwrap_or_else(|_| "/models/canonical/nemochonk-nano-95b-a7b-preview".to_string());
        let dir = Path::new(&dir_str);
        std::env::set_var("LEANSONIC_NC_KV_INT8", "1");
        let tok = super::super::tekken::TekkenTokenizer::load_from_dir(dir)
            .map_err(|e| format!("load tekken: {e}"))?;
        let mut engine = crate::nemochonk_gpu::NemoChonkGpuEngine::load_from_dir(dir, 4096)?;
        assert_eq!(engine.init_slots(16)?, 16);

        let prompts: [&str; 16] = [
            "Write a Rust function that computes greatest common divisor with unit tests.",
            "Explain Blackwell SM120 shared memory carveout cliffs in detail.",
            "Prove by mathematical induction that 1 + 2 + ... + n = n(n+1)/2.",
            "Give a detailed recipe and technique guide for traditional miso soup.",
            "Write a Python iterative and recursive binary search implementation.",
            "Summarize how causal 1D convolution works in hybrid state-space models.",
            "Translate 'Knowledge is power' into 10 European and Asian languages.",
            "Describe all 8 planets of the solar system in order from the Sun.",
            "Write a PostgreSQL query counting monthly active users per country.",
            "Explain why IEEE-754 floating-point addition is not associative.",
            "Give 5 concrete systems advantages of Rust ownership and borrowing.",
            "Compute 37 * 43 and 89 * 97 step by step using distributive algebra.",
            "Describe how HTTP Server-Sent Events handle reconnection and backpressure.",
            "Write three seasonal haiku poems about snow on mountain cedar trees.",
            "Explain TCP congestion control versus UDP application-level framing.",
            "Output a valid multi-field JSON schema representing a library book record.",
        ];

        let mut first_toks = [0u32; 16];
        for (s, p) in prompts.iter().enumerate() {
            let ids = tok.encode_chat_prompt(p, "low");
            let (ft, _) = engine.prefill_slot(s, &ids, false)?;
            first_toks[s] = ft;
        }
        let snap = MultiSlotRecurrentSnap::capture(&engine)?;

        // Optional clean-exit single-mode profiling hook for `nsys profile --cuda-graph-trace=node`.
        if let Ok(nsys_mode) = std::env::var("NSYS_ONLY_1724") {
            let use_5w = nsys_mode != "0";
            engine.set_moe_dedup_5warp_1724(use_5w);
            snap.restore(&mut engine)?;
            let all_slots: Vec<usize> = (0..16).collect();
            let mut cur = first_toks.to_vec();
            // 4 warmup steps (captures graph on step 1) + 128 steady graphed steps
            for _ in 0..132 {
                cur = engine.decode_batch_slots(&all_slots, &cur)?;
            }
            engine.ctx.sync_compute()?;
            eprintln!("[#1724 NSYS_ONLY] use_5w={use_5w} done last0={}", cur[0]);
            return Ok(());
        }

        // 1. 0-ULP parity across B = 5..16 (graph ON & graph OFF) + skewed identical inputs!
        for &use_graph in &[true, false] {
            engine.set_use_graph(use_graph);
            for b in [5usize, 7, 9, 12, 15, 16] {
                let slots_b: Vec<usize> = (0..b).collect();
                let mut outs = [Vec::new(), Vec::new()];
                for (arm, &use_5w) in [false, true].iter().enumerate() {
                    engine.set_moe_dedup_5warp_1724(use_5w);
                    snap.restore(&mut engine)?;
                    let mut cur: Vec<u32> = first_toks[..b].to_vec();
                    let mut hist = Vec::with_capacity(8 * b);
                    for _ in 0..8 {
                        cur = engine.decode_batch_slots(&slots_b, &cur)?;
                        hist.extend_from_slice(&cur);
                    }
                    outs[arm] = hist;
                }
                assert_eq!(
                    outs[0], outs[1],
                    "#1724 0-ULP mismatch at B={b} graph={use_graph}"
                );
            }
        }
        engine.set_use_graph(true);
        eprintln!("[#1724 0-ULP] PASS across B=[5,7,9,12,15,16] x graph=[ON,OFF]");

        // 2. N = 20 interleaved ABBA pairs (`16 x 256 = 4,096` steady decode tokens/arm, graph ON)
        let pairs: usize = std::env::var("BENCH_1724_PAIRS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(20);
        let gen_steps = 256usize;
        let all_slots: Vec<usize> = (0..16).collect();

        let mut run_arm = |use_5w: bool| -> Result<(Vec<u32>, f64), String> {
            engine.set_moe_dedup_5warp_1724(use_5w);
            snap.restore(&mut engine)?;
            let mut cur = first_toks.to_vec();
            // Capture/warm CUDA Graph on step 0, then time 255 steady graphed steps (`16 * 255 = 4,080` toks)
            cur = engine.decode_batch_slots(&all_slots, &cur)?;
            engine.ctx.sync_compute()?;
            let mut all_out = Vec::with_capacity(16 * gen_steps);
            all_out.extend_from_slice(&cur);
            let t0 = Instant::now();
            for _ in 1..gen_steps {
                cur = engine.decode_batch_slots(&all_slots, &cur)?;
                all_out.extend_from_slice(&cur);
            }
            engine.ctx.sync_compute()?;
            let dt = t0.elapsed().as_secs_f64();
            let tps = ((16 * (gen_steps - 1)) as f64) / dt;
            Ok((all_out, tps))
        };

        // Warmup both arms + assert 256-step 0-ULP trajectory parity
        let (ref_out, _) = run_arm(false)?;
        let (cand_out, _) = run_arm(true)?;
        assert_eq!(ref_out, cand_out, "#1724 256-step C=16 0-ULP mismatch");

        let mut a_tps = Vec::with_capacity(pairs);
        let mut b_tps = Vec::with_capacity(pairs);
        let mut wins = 0usize;
        for p in 0..pairs {
            let (ra, rb) = if p % 2 == 0 {
                let a = run_arm(false)?;
                let b = run_arm(true)?;
                (a, b)
            } else {
                let b = run_arm(true)?;
                let a = run_arm(false)?;
                (a, b)
            };
            assert_eq!(ra.0, ref_out);
            assert_eq!(rb.0, ref_out);
            if rb.1 > ra.1 {
                wins += 1;
            }
            eprintln!(
                "[#1724 ABBA {:02}/{:02}] A_1warp={:.2} tok/s | B_5warp={:.2} tok/s ({:+.2}%)",
                p + 1,
                pairs,
                ra.1,
                rb.1,
                (rb.1 - ra.1) / ra.1 * 100.0
            );
            a_tps.push(ra.1);
            b_tps.push(rb.1);
        }
        let mut sa = a_tps.clone();
        let mut sb = b_tps.clone();
        sa.sort_by(|x, y| x.total_cmp(y));
        sb.sort_by(|x, y| x.total_cmp(y));
        let (med_pct, ci_lo, ci_hi) = paired_bootstrap_ci_pct_wave2(&a_tps, &b_tps);
        eprintln!(
            "[#1724 SUMMARY] pairs={pairs} A_med={:.2} tok/s -> B_med={:.2} tok/s | paired_med={:+.2}% 95%CI=[{:+.2}%, {:+.2}%] wins={wins}/{pairs} 0-ULP=EXACT",
            sa[pairs / 2],
            sb[pairs / 2],
            med_pct,
            ci_lo,
            ci_hi
        );
        Ok(())
    }

    /// Physical `RTX PRO 5000 72 GB` harness for Issue `#1702`:
    /// Verifies `100% 0-ULP` parity (`Arm A == Arm B0 == Arm B1`) + short-row `0x77777777` poison
    /// non-interference across mixed short/long contexts, and runs `N = 10` interleaved `ABBA` pairs
    /// (`16 x 3,072`-token prompts x `256` steady decode steps) across `A`, `B0`, and `B1`.
    #[test]
    #[ignore]
    fn gpu_1702_nc_multislot_long_ctx_dsa_0ulp_and_abba() -> Result<(), String> {
        use std::path::Path;
        use std::time::Instant;

        let dir_str = std::env::var("NC_MODEL_DIR")
            .unwrap_or_else(|_| "/models/canonical/nemochonk-nano-95b-a7b-preview".to_string());
        let dir = Path::new(&dir_str);
        std::env::set_var("LEANSONIC_NC_KV_INT8", "1");
        let tok = super::super::tekken::TekkenTokenizer::load_from_dir(dir)
            .map_err(|e| format!("load tekken: {e}"))?;
        let mut engine = crate::nemochonk_gpu::NemoChonkGpuEngine::load_from_dir(dir, 4096)?;
        assert_eq!(engine.init_slots(16)?, 16);

        let build_exact_len_prompt = |slot: usize, target_len: usize| -> Vec<u32> {
            let mut text = String::with_capacity(target_len * 5);
            for k in 0..(target_len / 4 + 64) {
                use std::fmt::Write;
                let _ = write!(
                    text,
                    "Stream{slot}_Entry{k}: val={}, chk={}. ",
                    k * 3 + slot,
                    (k * 7 + slot) % 97
                );
            }
            let mut ids = tok.encode_chat_prompt(&text, "low");
            assert!(
                ids.len() >= target_len,
                "encoded prompt {} < target {target_len}",
                ids.len()
            );
            let tail = ids[ids.len() - 4..].to_vec();
            ids.truncate(target_len - 4);
            ids.extend_from_slice(&tail);
            assert_eq!(ids.len(), target_len);
            ids
        };

        // 1. Mixed short + boundary long contexts (`1024, 2047, 2048, 2049, 2305, 3072, 3840, 4096`) 0-ULP + poison check!
        if std::env::var("NSYS_MODE_1702").is_err() {
            let mixed_lens: [usize; 8] = [1023, 2046, 2047, 2048, 2304, 3071, 3839, 4095];
            let mut m_first = [0u32; 8];
            for (s, &len) in mixed_lens.iter().enumerate() {
                let ids = build_exact_len_prompt(s, len);
                let (ft, _) = engine.prefill_slot(s, &ids, false)?;
                m_first[s] = ft;
            }
            let m_snap = MultiSlotRecurrentSnap::capture(&engine)?;
            let slots8: Vec<usize> = (0..8).collect();
            let mut arm_outs: [Vec<u32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
            let mut arm_logits0: [Vec<u32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
            let mut arm_topk: [Vec<i32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
            for mode in 0..=2u8 {
                engine.set_dsa_ms_idx_mode_1702(mode);
                m_snap.restore(&mut engine)?;
                // Poison topk_b16 with 0x77 so short rows (0, 1, 2: decode seq_len <= 2048) must stay 0x77777777 in B1!
                let topk_ptr = engine.multislot_pool.as_ref().unwrap().topk_b16_dev.ptr;
                unsafe {
                    let (dp, ne) = crate::ffi_borrow::checked_memset_d32_ffi_args(
                        topk_ptr,
                        16 * 2048,
                        "memset(poison_topk_1702_test)",
                    )?;
                    check_cu(
                        (engine.ctx.api.cuMemsetD32Async)(
                            dp,
                            0x7777_7777,
                            ne,
                            engine.ctx.compute_stream,
                        ),
                        "memset(poison_topk_1702_test)",
                    )?;
                }
                let next = engine.decode_batch_slots(&slots8, &m_first)?;
                arm_outs[mode as usize] = next;
                let logits = engine.compute_row_logits_from_x_buf(3)?; // row 3 (decode seq_len=2049) full 262K FP32 logits!
                arm_logits0[mode as usize] = logits.into_iter().map(f32::to_bits).collect();
                let mut tk_host = vec![0u8; 8 * 2048 * 4];
                engine
                    .multislot_pool
                    .as_ref()
                    .unwrap()
                    .topk_b16_dev
                    .copy_to_host_bytes(&mut tk_host)?;
                let tk_i32: Vec<i32> = tk_host
                    .chunks_exact(4)
                    .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                arm_topk[mode as usize] = tk_i32;
                if mode == 2 {
                    for short_row in 0..3 {
                        let slice = &tk_host[short_row * 8192..(short_row + 1) * 8192];
                        assert!(
                            slice.iter().all(|&b| b == 0x77),
                            "#1702 B1 modified short-row {short_row} poison sentinel!"
                        );
                    }
                }
            }
            for long_row in 3..8 {
                let s0 = &arm_topk[0][long_row * 2048..(long_row + 1) * 2048];
                let s1 = &arm_topk[1][long_row * 2048..(long_row + 1) * 2048];
                let s2 = &arm_topk[2][long_row * 2048..(long_row + 1) * 2048];
                if s0 != s2 {
                    let diff_idx = s0.iter().zip(s2.iter()).position(|(a, b)| a != b).unwrap();
                    return Err(format!(
                        "#1702 mixed long_row={long_row} topk mismatch at idx={diff_idx}: A={} B0={} B1={} (first8 A={:?} B1={:?})",
                        s0[diff_idx], s1[diff_idx], s2[diff_idx], &s0[..8], &s2[..8]
                    ));
                }
            }
            if arm_logits0[0] != arm_logits0[2] {
                let diff_idx = arm_logits0[0]
                    .iter()
                    .zip(arm_logits0[2].iter())
                    .position(|(a, b)| a != b)
                    .unwrap();
                return Err(format!(
                    "#1702 mixed row 3 262K logits mismatch at vocab={diff_idx}: A=0x{:08x} ({}) B1=0x{:08x} ({}) outs A={:?} B1={:?}",
                    arm_logits0[0][diff_idx],
                    f32::from_bits(arm_logits0[0][diff_idx]),
                    arm_logits0[2][diff_idx],
                    f32::from_bits(arm_logits0[2][diff_idx]),
                    arm_outs[0],
                    arm_outs[2],
                ));
            }
            assert_eq!(arm_outs[0], arm_outs[1], "#1702 mixed A != B0 tokens");
            assert_eq!(arm_outs[0], arm_outs[2], "#1702 mixed A != B1 tokens");
            assert_eq!(
                arm_logits0[0], arm_logits0[1],
                "#1702 mixed A != B0 262K logits 0-ULP"
            );
            assert_eq!(
                arm_logits0[0], arm_logits0[2],
                "#1702 mixed A != B1 262K logits 0-ULP"
            );
            eprintln!(
                "[#1702 MIXED BOUNDARY 0-ULP + 262K LOGITS + SHORT POISON] PASS (A == B0 == B1)"
            );
        }

        // 2. Main C = 16, L = 16 (`16 x 3,072`-token distinct prompts x `256` gen steps)
        for s in 0..16 {
            engine.reset_slot(s)?;
        }
        let mut first16 = [0u32; 16];
        for (s, dst) in first16.iter_mut().enumerate() {
            let ids = build_exact_len_prompt(s, 3072);
            let (ft, _) = engine.prefill_slot(s, &ids, false)?;
            *dst = ft;
        }
        let snap16 = MultiSlotRecurrentSnap::capture(&engine)?;
        let all_slots: Vec<usize> = (0..16).collect();

        if let Ok(nsys_m) = std::env::var("NSYS_MODE_1702") {
            let m: u8 = nsys_m.parse().unwrap_or(0);
            engine.set_dsa_ms_idx_mode_1702(m);
            snap16.restore(&mut engine)?;
            let mut cur = first16.to_vec();
            for _ in 0..32 {
                cur = engine.decode_batch_slots(&all_slots, &cur)?;
            }
            engine.ctx.sync_compute()?;
            eprintln!("[#1702 NSYS_ONLY] mode={m} done last0={}", cur[0]);
            return Ok(());
        }

        let pairs: usize = std::env::var("BENCH_1702_PAIRS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(10);
        let gen_steps = 256usize;

        let mut run_mode = |mode: u8| -> Result<(Vec<u32>, f64), String> {
            engine.set_dsa_ms_idx_mode_1702(mode);
            snap16.restore(&mut engine)?;
            let mut cur = first16.to_vec();
            cur = engine.decode_batch_slots(&all_slots, &cur)?;
            engine.ctx.sync_compute()?;
            let mut all_out = Vec::with_capacity(16 * gen_steps);
            all_out.extend_from_slice(&cur);
            let t0 = Instant::now();
            for _ in 1..gen_steps {
                cur = engine.decode_batch_slots(&all_slots, &cur)?;
                all_out.extend_from_slice(&cur);
            }
            engine.ctx.sync_compute()?;
            let dt = t0.elapsed().as_secs_f64();
            let tps = ((16 * (gen_steps - 1)) as f64) / dt;
            Ok((all_out, tps))
        };

        let (out_a, _) = run_mode(0)?;
        let (out_b0, _) = run_mode(1)?;
        let (out_b1, _) = run_mode(2)?;
        if out_a != out_b1 {
            let diff_idx = out_a
                .iter()
                .zip(out_b1.iter())
                .position(|(a, b)| a != b)
                .unwrap();
            return Err(format!(
                "#1702 256-step L=16 A != B1 at flat_idx={diff_idx} (step={}, slot={}): A={} B0={} B1={}",
                diff_idx / 16,
                diff_idx % 16,
                out_a[diff_idx],
                out_b0[diff_idx],
                out_b1[diff_idx]
            ));
        }
        assert_eq!(out_a, out_b0, "#1702 256-step L=16 A != B0 0-ULP mismatch");
        assert_eq!(out_a, out_b1, "#1702 256-step L=16 A != B1 0-ULP mismatch");
        eprintln!("[#1702 L=16 256-STEP 0-ULP] PASS (A == B0 == B1 across 4,096 tokens)");

        let mut a_tps = Vec::with_capacity(pairs);
        let mut b0_tps = Vec::with_capacity(pairs);
        let mut b1_tps = Vec::with_capacity(pairs);
        let mut wins_b1_vs_a = 0usize;
        let mut wins_b1_vs_b0 = 0usize;
        for p in 0..pairs {
            let (ra, rb0, rb1) = if p % 2 == 0 {
                let a = run_mode(0)?;
                let b0 = run_mode(1)?;
                let b1 = run_mode(2)?;
                (a, b0, b1)
            } else {
                let b1 = run_mode(2)?;
                let b0 = run_mode(1)?;
                let a = run_mode(0)?;
                (a, b0, b1)
            };
            assert_eq!(ra.0, out_a);
            assert_eq!(rb0.0, out_a);
            assert_eq!(rb1.0, out_a);
            if rb1.1 > ra.1 {
                wins_b1_vs_a += 1;
            }
            if rb1.1 > rb0.1 {
                wins_b1_vs_b0 += 1;
            }
            eprintln!(
                "[#1702 ABBA {:02}/{:02}] A={:.2} | B0={:.2} ({:+.2}%) | B1={:.2} ({:+.2}% vs A, {:+.2}% vs B0)",
                p + 1,
                pairs,
                ra.1,
                rb0.1,
                (rb0.1 - ra.1) / ra.1 * 100.0,
                rb1.1,
                (rb1.1 - ra.1) / ra.1 * 100.0,
                (rb1.1 - rb0.1) / rb0.1 * 100.0
            );
            a_tps.push(ra.1);
            b0_tps.push(rb0.1);
            b1_tps.push(rb1.1);
        }
        let mut sa = a_tps.clone();
        let mut sb0 = b0_tps.clone();
        let mut sb1 = b1_tps.clone();
        sa.sort_by(|x, y| x.total_cmp(y));
        sb0.sort_by(|x, y| x.total_cmp(y));
        sb1.sort_by(|x, y| x.total_cmp(y));
        let (med_b0_a, ci_b0_lo, ci_b0_hi) = paired_bootstrap_ci_pct_wave2(&a_tps, &b0_tps);
        let (med_b1_a, ci_b1_lo, ci_b1_hi) = paired_bootstrap_ci_pct_wave2(&a_tps, &b1_tps);
        let (med_b1_b0, ci_10_lo, ci_10_hi) = paired_bootstrap_ci_pct_wave2(&b0_tps, &b1_tps);
        eprintln!(
            "[#1702 SUMMARY] pairs={pairs} A_med={:.2} | B0_med={:.2} ({:+.2}%, CI=[{:+.2}%,{:+.2}%]) | B1_med={:.2} ({:+.2}% vs A CI=[{:+.2}%,{:+.2}%] wins={wins_b1_vs_a}/{pairs}; {:+.2}% vs B0 CI=[{:+.2}%,{:+.2}%] wins={wins_b1_vs_b0}/{pairs})",
            sa[pairs / 2],
            sb0[pairs / 2],
            med_b0_a,
            ci_b0_lo,
            ci_b0_hi,
            sb1[pairs / 2],
            med_b1_a,
            ci_b1_lo,
            ci_b1_hi,
            med_b1_b0,
            ci_10_lo,
            ci_10_hi
        );
        Ok(())
    }

    /// Physical `RTX 5070 Ti 16 GB` harness for Issue `#1716`:
    /// 1) When `LEANSONIC_NC_CPU_COLD_MOE=0`, asserts `100% 0-ULP` batch invariance across
    ///    `B = [2, 4, 8, 12, 16, 24, 32]` (`nc_moe_nvfp4_w1/w2_dedup_b32_1716 == B=1 Solo`).
    /// 2) With default Dual-Bus `LEANSONIC_NC_CPU_COLD_MOE=1`, runs `N = 6` interleaved `ABBA`
    ///    comparing `wide_offload_1716 = false` (`B <= 11` legacy H2D) vs `wide_offload_1716 = true`
    ///    (`B <= 32` Dual-Bus AVX2 + `w1/w2_dedup_b32_1716` + `+0 B` `sync_mtp_kv_from_h_batch_inplace`)
    ///    across `struct` (`1,024` toks), `conv` (`256` toks), and `prose` (`256` toks).
    #[test]
    #[ignore]
    fn gpu_1716_nc_16gb_wide_verify_0ulp_and_abba() -> Result<(), String> {
        use std::path::Path;
        use std::sync::atomic::AtomicBool;
        use std::time::Instant;

        let dir_str = std::env::var("NC_MODEL_DIR")
            .unwrap_or_else(|_| "/models/nemochonk-nano-95b-a7b-preview".to_string());
        let dir = Path::new(&dir_str);
        std::env::set_var("LEANSONIC_NC_KV_INT8", "1");
        let tok = super::super::tekken::TekkenTokenizer::load_from_dir(dir)
            .map_err(|e| format!("load tekken: {e}"))?;
        let max_ctx: usize = std::env::var("BENCH_1716_CTX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(4096);
        let mut eng = NemoChonkGpuEngine::load_from_dir(dir, max_ctx)?;
        let cancel = AtomicBool::new(false);

        let struct_prompt = "Output a JSON array of 100 objects with fields {\"id\": 1..100, \"name\": \"item_<id>\", \"category\": \"alpha\"|\"beta\"|\"gamma\", \"value\": <id*7>, \"active\": true|false, \"tags\": [\"t1\", \"t2\"]}. No markdown, raw JSON only.";
        let conv_prompt = "Explain the trade-offs between pessimistic two-phase locking and multi-version concurrency control in distributed OLTP databases, with concrete failure scenarios.";
        let prose_prompt = "Write a detailed historical essay on the development of ocean navigation from Polynesian wayfinding and medieval astrolabes to John Harrison's marine chronometer.";

        let encode_none = |p: &str| -> Vec<u32> {
            let mut ids = tok.encode_chat_prompt(p, "low");
            ids.push(super::super::tekken::TOK_THINK);
            ids.push(super::super::tekken::TOK_THINK_END);
            ids
        };

        if std::env::var("CHECK_1716_0ULP_ONLY").as_deref() == Ok("1") {
            let seed_ids = encode_none(struct_prompt);
            eng.reset()?;
            let f0 = eng.prefill_tokens_with_mtp(&seed_ids)?;
            let snap = eng.snapshot_prefix_state(&seed_ids)?;
            let mut solo_seq = Vec::with_capacity(33);
            solo_seq.push(f0);
            let mut cur = f0;
            for _ in 0..32 {
                cur = eng.forward_token_greedy_id_only(cur)?;
                solo_seq.push(cur);
            }
            for b in [2usize, 4, 8, 12, 16, 24, 32] {
                eng.restore_prefix_snapshot(&snap)?;
                let preds = eng.verify_tokens_batch(
                    &solo_seq[..b],
                    super::super::mtp::NcRollbackMode::DualSlotReplay,
                )?;
                assert_eq!(
                    &preds[..b],
                    &solo_seq[1..=b],
                    "#1716 B={b} 16GB wide verify 0-ULP mismatch vs Solo"
                );
            }
            eprintln!("[#1716 16GB WIDE VERIFY B=2..32 0-ULP] PASS (100% 0-ULP vs Solo)");
            return Ok(());
        }

        let pairs: usize = std::env::var("BENCH_1716_PAIRS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        for (name, prompt, n_gen) in [
            ("struct", struct_prompt, 1024usize),
            ("conv", conv_prompt, 256usize),
            ("prose", prose_prompt, 256usize),
        ] {
            let ids = encode_none(prompt);
            let mut run_arm = |wide_1716: bool| -> Result<(f64, f64, f64, f64), String> {
                eng.set_wide_offload_1716(wide_1716);
                eng.set_wide_suffix_1678(wide_1716);
                eng.reset()?;
                let first = eng.prefill_tokens_with_mtp(&ids)?;
                let mut out = Vec::with_capacity(n_gen);
                let t0 = Instant::now();
                let (_, _, st) = eng.decode_mtp_streaming(
                    first,
                    n_gen,
                    &[],
                    super::super::mtp::NcRollbackMode::DualSlotReplay,
                    &cancel,
                    |t| out.push(t),
                )?;
                let dt = t0.elapsed().as_secs_f64();
                let tps = (out.len() as f64) / dt;
                let steps = st.verify_steps.max(1) as f64;
                let step_ms = (dt * 1000.0) / steps;
                let acc_len = 1.0 + (st.total_accepted as f64) / steps;
                let acc_pct = if st.total_drafted > 0 {
                    100.0 * (st.total_accepted as f64) / (st.total_drafted as f64)
                } else {
                    0.0
                };
                Ok((tps, step_ms, acc_len, acc_pct))
            };
            // Warmup both arms
            let _ = run_arm(false)?;
            let _ = run_arm(true)?;
            let mut a_tps = Vec::with_capacity(pairs);
            let mut b_tps = Vec::with_capacity(pairs);
            let mut a_step = Vec::with_capacity(pairs);
            let mut b_step = Vec::with_capacity(pairs);
            let (mut a_al, mut b_al, mut b_ap) = (0.0, 0.0, 0.0);
            let mut wins = 0usize;
            for p in 0..pairs {
                let (ra, rb) = if p % 2 == 0 {
                    (run_arm(false)?, run_arm(true)?)
                } else {
                    let rb = run_arm(true)?;
                    let ra = run_arm(false)?;
                    (ra, rb)
                };
                if rb.0 > ra.0 {
                    wins += 1;
                }
                a_tps.push(ra.0);
                b_tps.push(rb.0);
                a_step.push(ra.1);
                b_step.push(rb.1);
                a_al = ra.2;
                b_al = rb.2;
                b_ap = rb.3;
            }
            a_tps.sort_by(|x, y| x.total_cmp(y));
            b_tps.sort_by(|x, y| x.total_cmp(y));
            a_step.sort_by(|x, y| x.total_cmp(y));
            b_step.sort_by(|x, y| x.total_cmp(y));
            let am = a_tps[pairs / 2];
            let bm = b_tps[pairs / 2];
            eprintln!(
                "[#1716 ABBA {name}] A_med={am:.1} tok/s (step={:.2}ms, acc_len={a_al:.2}) -> B_med={bm:.1} tok/s (step={:.2}ms, acc_len={b_al:.2}, acc={b_ap:.1}%) | {:+.1}% wins={wins}/{pairs}",
                a_step[pairs / 2],
                b_step[pairs / 2],
                (bm - am) / am * 100.0
            );
        }
        Ok(())
    }
}
