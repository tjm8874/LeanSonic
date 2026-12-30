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
    nc_batch_use_gemv_1387_ir, nc_cert_head_wide_verify_eligible_1677_ir, nc_dsa_use_topk_1387_ir,
    nc_moe_use_group_dedup_b16_1680_ir, nc_multislot_clamp_seqs_1680_ir,
    nc_multislot_ctx_cap_1680_ir, nc_multislot_dsa_flat_idx_1680_ir,
    nc_multislot_gdp_flat_idx_1680_ir, nc_small_batch_wshare_1387_ir,
};
use crate::generated_spec::{
    NC_DSA_LAYERS_SSOT, NC_DSA_SPLIT_KV_SSOT, NC_DSA_TOPK_SSOT, NC_GDP_LAYERS_SSOT,
    NC_MAX_SEQ_SLOTS_1680_SSOT, NC_MOE_DEDUP_MAX_GROUPS_B16_1680_SSOT, NC_NUM_BLOCKS_SSOT,
};

use super::{
    FfnGpu, MixerGpu, NcDsaKvLayer, NcExpertStorage, NemoChonkGpuEngine, NC_DIM, NC_DSA_HEADS,
    NC_DSA_HEAD_DIM, NC_DSA_LAYERS, NC_DSA_SPLIT_KV, NC_DSA_TOPK, NC_EPS_RMS, NC_GDP_CONV_CH,
    NC_GDP_CONV_K, NC_GDP_DK, NC_GDP_DV, NC_GDP_HEADS, NC_GDP_IN_ROWS, NC_GDP_LAYERS,
    NC_GDP_V_TOTAL, NC_HIDDEN_DIM, NC_MOE_EXPERTS, NC_MOE_HIDDEN, NC_MOE_LATENT, NC_MOE_TOPK,
    NC_VOCAB,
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
            for bi in 0..n_blocks.min(NC_NUM_BLOCKS_SSOT) {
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
                            for t in 0..b {
                                let seq_t = slot_pos_snap[t] + 1;
                                if nc_dsa_use_topk_1387_ir(seq_t as u64) {
                                    let s = slots[t];
                                    let kv_ref = if s == 0 {
                                        &self.dsa_kv[dsa_idx]
                                    } else {
                                        &pool.extra_slots[s - 1].dsa_kv[dsa_idx]
                                    };
                                    let (tk_ptr, _) = self.launch_dsa_indexer_single_raw(
                                        kv_ref,
                                        dsa,
                                        self.x_buf.ptr + (t * NC_DIM * 2) as u64,
                                        seq_t,
                                        stream,
                                    )?;
                                    check_cu(
                                        (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                            ptrs.topk_b16 + (t * NC_DSA_TOPK * 4) as u64,
                                            tk_ptr,
                                            NC_DSA_TOPK * 4,
                                            stream,
                                        ),
                                        "DtoD(topk_b16_row_1680)",
                                    )?;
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

                        let ring_slot = moe_ring_idx;
                        moe_ring_idx += 1;
                        let mut has_cpu_work = false;
                        let mut cpu_accum_dev_ptr: CUdeviceptr = 0;
                        if m_is_off {
                            if let (Some(ref mut rt), FfnGpu::Moe(ref mut moe)) =
                                (&mut self.offload_rt, &mut self.blocks[bi].ffn)
                            {
                                if let NcExpertStorage::Offloaded(ref mut off) = moe.experts {
                                    rt.enqueue_router_dtoh_hybrid_async(
                                        self.moe_top_ids.ptr,
                                        self.moe_top_weights.ptr,
                                        self.moe_gate_down.ptr,
                                        b,
                                        stream,
                                    )?;
                                    if nc_batch_use_gemv_1387_ir(b as u64) {
                                        let plan =
                                            rt.resolve_hybrid_or_h2d(off, b, ring_slot, stream)?;
                                        if plan.had_blocking_dma {
                                            rt.wait_w2_on_compute(stream)?;
                                        }
                                        has_cpu_work = plan.has_cpu_work;
                                        cpu_accum_dev_ptr = plan.cpu_accum_dev_ptr;
                                    } else {
                                        let had_dma = rt.resolve_and_enqueue_h2d(off, b, stream)?;
                                        if had_dma {
                                            rt.wait_w2_on_compute(stream)?;
                                        }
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

                        if nc_moe_use_group_dedup_b16_1680_ir(m_is_off, b as u64) {
                            // `5 <= b <= 16` resident: `MAX_GROUP_K = 3` (`24 KiB <= 31,744 B` -> `2 CTAs/SM`)
                            // deduplicated NVFP4 MoE (`nc_sm120_smem_cliffs_b16_1680`, `100% 0-ULP`).
                            let max_groups = (b * NC_MOE_TOPK) as u32;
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
                                    self.fns.moe_group_dedup_b16_1680,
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
                        } else if !m_is_off && nc_small_batch_wshare_1387_ir(b as u64) {
                            // `2 <= b <= 4` resident: existing deduplicated verify MoE (`<= 32 KiB` SMEM).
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
                            {
                                let mut p_w1 = m_ptrs.0;
                                let mut p_s1 = m_ptrs.1;
                                let mut p_s2 = m_ptrs.2;
                                let mut p_gd = self.moe_gate_down.ptr;
                                let mut p_uid = self.moe_uniq_ids.ptr;
                                let mut p_umk = self.moe_uniq_mask.ptr;
                                let mut p_usl = self.moe_uniq_slots.ptr;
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
                                    ((NC_MOE_HIDDEN as u32) / 8, max_groups, 1),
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
                                let mut p_uid = self.moe_uniq_ids.ptr;
                                let mut p_umk = self.moe_uniq_mask.ptr;
                                let mut p_usl = self.moe_uniq_slots.ptr;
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
                                    ((NC_MOE_LATENT as u32) / 8, max_groups, 1),
                                    (256, 1, 1),
                                    (b as u32) * 8192,
                                    &mut args,
                                    stream,
                                )?;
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

                        // Shared Expert + Routed Up-Projection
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
}
