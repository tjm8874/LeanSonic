//! Phase 2 (`#1270`): Native 3-Token MTP Drafter & `DualSlotReplaySSM` GDP Verify/Rollback
//! for `NemoChonk-Nano-95B-A7B-Preview` (`0-ULP` Bit-Exact Speculative Decoding).
//!
//! Combines the strongest verified mechanisms across `LeanSonic`:
//! - `Qwen4` `Weaver`: `O(1)` dual-slot pointer swap on full accept (`0 µs`, `0 B` commit!)
//! - `Qwen3.8` `ReplaySSM`: `0 B` pre-verify snapshot + compact normalized GDP replay record
//!   (`55.68 KiB`/layer/tok = `7.13 MiB` for `B=4` across 32 layers vs `96 MiB` naive snapshots,
//!   proven `> 14x` VRAM reduction in `nc_gdp_compact_replay_compression_1270`)
//! - `NemoChonk` native 1-layer DSA + Shortcut MoE MTP (`depth = 3`, `B = 4` verify window).

use core::ffi::c_void;
use std::sync::Arc;

use crate::cuda_ffi::{check_cu, CUdeviceptr, CudaContextHandle, DeviceBuf};
use crate::generated_low_ir::nc_gdp_rollback_action_1270_ir;
use crate::generated_spec::{
    NC_GDP_REPLAY_FLOATS_PER_TOK_SSOT, NC_MTP_DEPTH_SSOT, NC_MTP_VERIFY_MAX_B_SSOT,
};
use crate::safetensors::ShardedSafeTensors;

use super::offload::{
    NcExpertStorage, NcOffloadRuntime, NcOffloadedExpertLayer, NC_W1_DATA_STRIDE,
    NC_W1_SCALE_STRIDE, NC_W2_DATA_STRIDE, NC_W2_SCALE_STRIDE,
};
use super::{
    DsaMixerGpu, NemoChonkGpuEngine, NC_DIM, NC_DSA_HEADS, NC_DSA_HEAD_DIM, NC_DSA_IDX_DIM,
    NC_DSA_IDX_HEADS, NC_DSA_SPLIT_KV, NC_DSA_TOPK, NC_EPS_IDX_LN, NC_EPS_RMS, NC_GDP_CONV_CH,
    NC_GDP_DK, NC_GDP_DV, NC_GDP_HEADS, NC_GDP_LAYERS, NC_MOE_EXPERTS, NC_MOE_HIDDEN,
    NC_MOE_LATENT, NC_MOE_TOPK, NC_VOCAB,
};

pub const NC_MTP_DEPTH: usize = NC_MTP_DEPTH_SSOT; // 3
pub const NC_MTP_MAX_B: usize = NC_MTP_VERIFY_MAX_B_SSOT; // 4
pub const NC_GDP_REPLAY_FLOATS: usize = NC_GDP_REPLAY_FLOATS_PER_TOK_SSOT; // 13,920

/// GDP Verify/Rollback Strategy (enables clean `A-B-B-A` measurement on `RTX PRO 5000` / `PRO 4500`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NcRollbackMode {
    /// Arm A (Baseline): pre-verify `30.2 MiB` DtoD snapshot, in-place verify, `30.2 MiB` restore + replay on reject.
    NaiveSnapshot,
    /// Strict low-VRAM `ReplaySSM` (`0 B` alt state buffers, always runs compact replay on commit).
    ReadOnlyReplay,
    /// Arm B (`DualSlotReplaySSM`, `#1270`): `0 B` pre-verify snapshot, writes `state_alt`,
    /// `O(1)` pointer swap on full accept (`0 µs`), `0 B` restore + compact replay on partial reject!
    DualSlotReplay,
}

impl NcRollbackMode {
    pub fn from_env() -> Self {
        match std::env::var("LEANSONIC_NC_ROLLBACK").as_deref() {
            Ok("naive") | Ok("snapshot") => Self::NaiveSnapshot,
            Ok("readonly") | Ok("replay") => Self::ReadOnlyReplay,
            _ => Self::DualSlotReplay,
        }
    }
}

/// Telemetry collected during speculative MTP decoding.
#[derive(Clone, Copy, Debug, Default)]
pub struct NcMtpStats {
    pub verify_steps: u64,
    pub total_drafted: u64,
    pub total_accepted: u64,
    pub full_accepts: u64,
    pub partial_rejects: u64,
    pub swap_commits: u64,
    pub replay_commits: u64,
    pub total_tokens_emitted: u64,
    pub depth_accepts: [u64; 3],
    pub draft_ms: f64,
    pub verify_ms: f64,
    pub commit_ms: f64,
}

impl NcMtpStats {
    pub fn accept_rate_pct(&self) -> f64 {
        if self.total_drafted == 0 {
            0.0
        } else {
            (self.total_accepted as f64) * 100.0 / (self.total_drafted as f64)
        }
    }

    pub fn avg_tokens_per_step(&self) -> f64 {
        if self.verify_steps == 0 {
            1.0
        } else {
            (self.total_tokens_emitted as f64) / (self.verify_steps as f64)
        }
    }
}

/// Compact GDP verify/rollback buffers allocated lazily on first batched verify (`B <= 4`).
pub struct NcGdpVerifyCkpt {
    pub gdp_states_alt: Vec<DeviceBuf>, // 32 x [24, 64, 128] F32 (24.0 MiB total; reused as snap in Naive mode)
    pub gdp_conv_alt: Vec<DeviceBuf>,   // 32 x [16896, 3] F32 (6.19 MiB total)
    pub gdp_replay_bufs: Vec<DeviceBuf>, // 32 x [4, 13920] F32 (7.13 MiB total — 14.1x smaller than 4x24 MiB!)
    pub gdp_conv_replay: Vec<DeviceBuf>, // 32 x [4, 16896] F32 (8.25 MiB total)
    pub h_raw_batch: DeviceBuf,          // [4, 3072] F32 (pre-norm readout for MTP!)
    pub logits_batch_f32: DeviceBuf,     // [4, 262144] F32 (4 MiB)
    pub argmax_vals_b: DeviceBuf,        // [4, 256] F32
    pub argmax_ids_b: DeviceBuf,         // [4, 256] U32
    pub out_toks_b: DeviceBuf,           // [4] U32
    pub last_pos0: usize,
    pub last_b: usize,
    pub last_mode: NcRollbackMode,
}

impl NcGdpVerifyCkpt {
    pub fn alloc(ctx: &Arc<CudaContextHandle>) -> Result<Self, String> {
        let mut gdp_states_alt = Vec::with_capacity(NC_GDP_LAYERS);
        let mut gdp_conv_alt = Vec::with_capacity(NC_GDP_LAYERS);
        let mut gdp_replay_bufs = Vec::with_capacity(NC_GDP_LAYERS);
        let mut gdp_conv_replay = Vec::with_capacity(NC_GDP_LAYERS);
        for _ in 0..NC_GDP_LAYERS {
            gdp_states_alt.push(DeviceBuf::alloc_zeroed(
                ctx,
                NC_GDP_HEADS * NC_GDP_DV * NC_GDP_DK * 4,
            )?);
            gdp_conv_alt.push(DeviceBuf::alloc_zeroed(ctx, NC_GDP_CONV_CH * 3 * 4)?);
            gdp_replay_bufs.push(DeviceBuf::alloc_zeroed(
                ctx,
                NC_MTP_MAX_B * NC_GDP_REPLAY_FLOATS * 4,
            )?);
            gdp_conv_replay.push(DeviceBuf::alloc_zeroed(
                ctx,
                NC_MTP_MAX_B * NC_GDP_CONV_CH * 4,
            )?);
        }
        Ok(Self {
            gdp_states_alt,
            gdp_conv_alt,
            gdp_replay_bufs,
            gdp_conv_replay,
            h_raw_batch: DeviceBuf::alloc_zeroed(ctx, NC_MTP_MAX_B * NC_DIM * 4)?,
            logits_batch_f32: DeviceBuf::alloc_zeroed(ctx, NC_MTP_MAX_B * NC_VOCAB * 4)?,
            argmax_vals_b: DeviceBuf::alloc_zeroed(ctx, NC_MTP_MAX_B * 256 * 4)?,
            argmax_ids_b: DeviceBuf::alloc_zeroed(ctx, NC_MTP_MAX_B * 256 * 4)?,
            out_toks_b: DeviceBuf::alloc_zeroed(ctx, NC_MTP_MAX_B * 4)?,
            last_pos0: 0,
            last_b: 0,
            last_mode: NcRollbackMode::DualSlotReplay,
        })
    }
}

/// Native 1-layer Mistral 5 / NemoChonk MTP module (`mtp_layers.0.*`, `mtp_linear`, `mtp_norm*`).
pub struct NcMtpLayerGpu {
    pub mtp_norm_h: DeviceBuf,      // [3072] BF16
    pub mtp_norm_e: DeviceBuf,      // [3072] BF16
    pub mtp_norm: DeviceBuf,        // [3072] BF16
    pub mtp_linear: DeviceBuf,      // [3072, 6144] BF16
    pub attn_norm_w: DeviceBuf,     // [3072] BF16
    pub(crate) dsa: DsaMixerGpu,    // 1-layer DSA MQA
    pub ffn_norm_w: DeviceBuf,      // [3072] BF16
    pub shortcut_norm_w: DeviceBuf, // [3072] BF16
    pub w_gate_down: DeviceBuf,     // [1280, 3072] BF16
    pub router_biases: DeviceBuf,   // [512] F32
    pub routed_norm_w: DeviceBuf,   // [768] BF16
    pub routed_up_proj: DeviceBuf,  // [3072, 768] BF16
    pub shared_w1: DeviceBuf,       // [4096, 3072] BF16
    pub shared_w2: DeviceBuf,       // [3072, 4096] BF16
    pub experts: NcExpertStorage, // 512 algebraic NVFP4 experts (Resident on 72GB, Offloaded on 32GB!)
    // Own 1-layer DSA KV + Indexer K cache (`1 KiB/tok` KV + `256 B/tok` idx_k)
    pub k_cache: DeviceBuf,     // [max_ctx, 256] BF16
    pub v_cache: DeviceBuf,     // [max_ctx, 256] BF16
    pub idx_k_cache: DeviceBuf, // [max_ctx, 128] BF16
    // Scratch
    pub concat_bf16: DeviceBuf, // [6144] BF16
    pub x_f32: DeviceBuf,       // [3072] F32
    pub e_first: bool,
    pub use_normed_h: bool,
}

impl NcMtpLayerGpu {
    pub fn try_load(
        ctx: &Arc<CudaContextHandle>,
        st: &ShardedSafeTensors,
        max_ctx: usize,
        cache_slots: usize,
    ) -> Result<Option<Self>, String> {
        if st.get("mtp_linear.weight").is_none() || st.get("mtp_layers.0.gate.weight").is_none() {
            return Ok(None);
        }
        let load_dev = |k: &str| -> Result<DeviceBuf, String> {
            DeviceBuf::from_host_bytes(ctx, st.get(k).ok_or_else(|| format!("missing {k}"))?.data)
        };
        let mtp_norm_h = load_dev("mtp_norm_h.weight")?;
        let mtp_norm_e = load_dev("mtp_norm_e.weight")?;
        let mtp_norm = load_dev("mtp_norm.weight")?;
        let mtp_linear = load_dev("mtp_linear.weight")?;
        let attn_norm_w = load_dev("mtp_layers.0.attention_norm.weight")?;

        let wq = st
            .get("mtp_layers.0.attention.wq.weight")
            .ok_or("missing mtp wq")?
            .data;
        let wk = st
            .get("mtp_layers.0.attention.wk.weight")
            .ok_or("missing mtp wk")?
            .data;
        let wv = st
            .get("mtp_layers.0.attention.wv.weight")
            .ok_or("missing mtp wv")?
            .data;
        let mut qkv = Vec::with_capacity(wq.len() + wk.len() + wv.len());
        qkv.extend_from_slice(wq);
        qkv.extend_from_slice(wk);
        qkv.extend_from_slice(wv);
        let dsa = DsaMixerGpu {
            dsa_idx: 0,
            w_qkv: DeviceBuf::from_host_bytes(ctx, &qkv)?,
            wo: load_dev("mtp_layers.0.attention.wo.weight")?,
            idx_wk: load_dev("mtp_layers.0.attention.indexer.wk.weight")?,
            idx_k_norm_w: load_dev("mtp_layers.0.attention.indexer.k_norm.weight")?,
            idx_k_norm_b: load_dev("mtp_layers.0.attention.indexer.k_norm.bias")?,
            idx_q_in_norm_w: load_dev("mtp_layers.0.attention.indexer.q_input_norm.weight")?,
            idx_q_in_norm_b: load_dev("mtp_layers.0.attention.indexer.q_input_norm.bias")?,
            idx_wq_b: load_dev("mtp_layers.0.attention.indexer.wq_b.weight")?,
            idx_weights_proj: load_dev("mtp_layers.0.attention.indexer.weights_proj.weight")?,
        };

        let ffn_norm_w = load_dev("mtp_layers.0.ffn_norm.weight")?;
        let shortcut_norm_w = load_dev("mtp_layers.0.shortcut_moe_pre_norm.weight")?;
        let gate_raw = st
            .get("mtp_layers.0.gate.weight")
            .ok_or("missing mtp gate")?
            .data;
        let down_raw = st
            .get("mtp_layers.0.routed_expert_down_proj.weight")
            .ok_or("missing mtp down_proj")?
            .data;
        let mut gd = Vec::with_capacity(gate_raw.len() + down_raw.len());
        gd.extend_from_slice(gate_raw);
        gd.extend_from_slice(down_raw);
        let w_gate_down = DeviceBuf::from_host_bytes(ctx, &gd)?;
        let router_biases = load_dev("mtp_layers.0.router_biases")?;
        let routed_norm_w = load_dev("mtp_layers.0.routed_expert_norm.weight")?;
        let routed_up_proj = load_dev("mtp_layers.0.routed_expert_up_proj.weight")?;
        let shared_w1 = load_dev("mtp_layers.0.shared_experts.w1.weight")?;
        let shared_w2 = load_dev("mtp_layers.0.shared_experts.w2.weight")?;

        let (w1_d, w1_s, w1_s2, _, _) = super::pack_moe_experts_host_prefix(
            st,
            "mtp_layers.0",
            "w1",
            NC_MOE_HIDDEN,
            NC_MOE_LATENT / 2,
            NC_MOE_LATENT / 32,
        )?;
        let (w2_d, w2_s, w2_s2, _, _) = super::pack_moe_experts_host_prefix(
            st,
            "mtp_layers.0",
            "w2",
            NC_MOE_LATENT,
            NC_MOE_HIDDEN / 2,
            NC_MOE_HIDDEN / 32,
        )?;
        let experts = if cache_slots >= NC_MOE_EXPERTS {
            let s2_w1 = unsafe {
                core::slice::from_raw_parts(w1_s2.as_ptr().cast::<u8>(), w1_s2.len() * 4)
            };
            let s2_w2 = unsafe {
                core::slice::from_raw_parts(w2_s2.as_ptr().cast::<u8>(), w2_s2.len() * 4)
            };
            NcExpertStorage::Resident {
                w1_data: DeviceBuf::from_host_bytes(ctx, &w1_d)?,
                w1_scale: DeviceBuf::from_host_bytes(ctx, &w1_s)?,
                w1_scale2: DeviceBuf::from_host_bytes(ctx, s2_w1)?,
                w2_data: DeviceBuf::from_host_bytes(ctx, &w2_d)?,
                w2_scale: DeviceBuf::from_host_bytes(ctx, &w2_s)?,
                w2_scale2: DeviceBuf::from_host_bytes(ctx, s2_w2)?,
            }
        } else {
            NcExpertStorage::Offloaded(Box::new(NcOffloadedExpertLayer::from_host_packed(
                ctx,
                cache_slots,
                &w1_d,
                &w1_s,
                &w1_s2,
                &w2_d,
                &w2_s,
                &w2_s2,
            )?))
        };

        let _ = (
            NC_W1_DATA_STRIDE,
            NC_W1_SCALE_STRIDE,
            NC_W2_DATA_STRIDE,
            NC_W2_SCALE_STRIDE,
        );
        let e_first = !matches!(
            std::env::var("LEANSONIC_NC_MTP_E_FIRST").as_deref(),
            Ok("0") | Ok("false")
        );
        let use_normed_h = !matches!(
            std::env::var("LEANSONIC_NC_MTP_NORMED_H").as_deref(),
            Ok("0") | Ok("false")
        );

        Ok(Some(Self {
            mtp_norm_h,
            mtp_norm_e,
            mtp_norm,
            mtp_linear,
            attn_norm_w,
            dsa,
            ffn_norm_w,
            shortcut_norm_w,
            w_gate_down,
            router_biases,
            routed_norm_w,
            routed_up_proj,
            shared_w1,
            shared_w2,
            experts,
            k_cache: DeviceBuf::alloc_zeroed(ctx, max_ctx * NC_DSA_HEAD_DIM * 2)?,
            v_cache: DeviceBuf::alloc_zeroed(ctx, max_ctx * NC_DSA_HEAD_DIM * 2)?,
            idx_k_cache: DeviceBuf::alloc_zeroed(ctx, max_ctx * NC_DSA_IDX_DIM * 2)?,
            concat_bf16: DeviceBuf::alloc_zeroed(ctx, NC_DIM * 2 * 2)?,
            x_f32: DeviceBuf::alloc_zeroed(ctx, NC_DIM * 4)?,
            e_first,
            use_normed_h,
        }))
    }
}

impl NemoChonkGpuEngine {
    pub(crate) fn ensure_verify_ckpt(&mut self) -> Result<(), String> {
        if self.verify_ckpt.is_none() {
            self.verify_ckpt = Some(NcGdpVerifyCkpt::alloc(&self.ctx)?);
        }
        Ok(())
    }

    pub fn has_native_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// Runs ONE step of the native NemoChonk MTP layer at KV position `kv_pos`, taking
    /// hidden state `h_f32_ptr` (`[3072]` F32) and candidate token `tok_id`, updating `mtp.x_f32`
    /// in place (for chaining depth `0 -> 1 -> 2`) and returning `argmax(logits)`!
    pub(crate) fn run_mtp_single_step(
        &mut self,
        h_ptr: CUdeviceptr,
        h_is_bf16: bool,
        tok_id: u32,
        kv_pos: usize,
        compute_logits: bool,
    ) -> Result<Option<u32>, String> {
        let mut mtp = self.mtp.take().ok_or("native MTP layer not loaded")?;
        let res = self.run_mtp_single_step_inner(
            &mut mtp,
            h_ptr,
            h_is_bf16,
            tok_id,
            kv_pos,
            compute_logits,
        );
        self.mtp = Some(mtp);
        res
    }

    fn run_mtp_single_step_inner(
        &mut self,
        mtp: &mut NcMtpLayerGpu,
        h_ptr: CUdeviceptr,
        h_is_bf16: bool,
        tok_id: u32,
        kv_pos: usize,
        compute_logits: bool,
    ) -> Result<Option<u32>, String> {
        let stream = self.ctx.compute_stream;
        let seq_len = kv_pos + 1;
        let e_first = i32::from(mtp.e_first);
        let h_bf16_flag = i32::from(h_is_bf16);

        unsafe {
            // 1. Concat [RMSNorm(e, mtp_norm_e), RMSNorm(h, mtp_norm_h)] -> concat_bf16 [6144]
            {
                let mut p_h = h_ptr;
                let mut p_emb = self.tok_embd.ptr;
                let mut tid = tok_id;
                let mut p_nh = mtp.mtp_norm_h.ptr;
                let mut p_ne = mtp.mtp_norm_e.ptr;
                let mut p_out = mtp.concat_bf16.ptr;
                let mut eps = NC_EPS_RMS;
                let mut ef = e_first;
                let mut hb = h_bf16_flag;
                let mut args: [*mut c_void; 9] = [
                    (&mut p_h as *mut CUdeviceptr).cast(),
                    (&mut p_emb as *mut CUdeviceptr).cast(),
                    (&mut tid as *mut u32).cast(),
                    (&mut p_nh as *mut CUdeviceptr).cast(),
                    (&mut p_ne as *mut CUdeviceptr).cast(),
                    (&mut p_out as *mut CUdeviceptr).cast(),
                    (&mut eps as *mut f32).cast(),
                    (&mut ef as *mut i32).cast(),
                    (&mut hb as *mut i32).cast(),
                ];
                self.launch_raw(
                    self.fns.mtp_concat_norm,
                    (1, 1, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )?;
            }
            // 2. x_f32 = mtp_linear @ concat_bf16 ([3072, 6144])
            self.launch_bf16_gemv_raw(
                mtp.mtp_linear.ptr,
                mtp.concat_bf16.ptr,
                mtp.x_f32.ptr,
                NC_DIM as i32,
                (NC_DIM * 2) as i32,
                1,
                0,
                stream,
            )?;
            // 3. Dual RMSNorm of x_f32 -> x_buf (attention_norm) & shortcut_buf (shortcut_moe_pre_norm)
            {
                let mut p_x = mtp.x_f32.ptr;
                let mut p_upd: CUdeviceptr = 0;
                let mut p_na = mtp.attn_norm_w.ptr;
                let mut p_oa = self.x_buf.ptr;
                let mut p_nb = mtp.shortcut_norm_w.ptr;
                let mut p_ob = self.shortcut_buf.ptr;
                let mut eps = NC_EPS_RMS;
                let mut args: [*mut c_void; 7] = [
                    (&mut p_x as *mut CUdeviceptr).cast(),
                    (&mut p_upd as *mut CUdeviceptr).cast(),
                    (&mut p_na as *mut CUdeviceptr).cast(),
                    (&mut p_oa as *mut CUdeviceptr).cast(),
                    (&mut p_nb as *mut CUdeviceptr).cast(),
                    (&mut p_ob as *mut CUdeviceptr).cast(),
                    (&mut eps as *mut f32).cast(),
                ];
                self.launch_raw(
                    self.fns.single_rmsnorm_dual,
                    (1, 1, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )?;
            }

            // 4. Optional Exact Router Lookahead if MTP experts are offloaded!
            let mtp_offloaded = mtp.experts.is_offloaded();
            if mtp_offloaded {
                self.launch_bf16_gemv_raw(
                    mtp.w_gate_down.ptr,
                    self.shortcut_buf.ptr,
                    self.moe_gate_down.ptr,
                    (NC_MOE_EXPERTS + NC_MOE_LATENT) as i32,
                    NC_DIM as i32,
                    1,
                    0,
                    stream,
                )?;
                let mut p_log = self.moe_gate_down.ptr;
                let mut p_rb = mtp.router_biases.ptr;
                let mut p_ids = self.moe_top_ids.ptr;
                let mut p_ws = self.moe_top_weights.ptr;
                let mut args: [*mut c_void; 4] = [
                    (&mut p_log as *mut CUdeviceptr).cast(),
                    (&mut p_rb as *mut CUdeviceptr).cast(),
                    (&mut p_ids as *mut CUdeviceptr).cast(),
                    (&mut p_ws as *mut CUdeviceptr).cast(),
                ];
                self.launch_raw(
                    self.fns.moe_router_topk10,
                    (1, 1, 1),
                    (NC_MOE_EXPERTS as u32, 1, 1),
                    &mut args,
                    stream,
                )?;
                if let Some(ref rt) = self.offload_rt {
                    rt.enqueue_router_dtoh_async(self.moe_top_ids.ptr, 1, stream)?;
                }
            }

            // 5. MTP DSA MQA Attention
            self.launch_bf16_gemv_raw(
                mtp.dsa.w_qkv.ptr,
                self.x_buf.ptr,
                self.dsa_qkv_buf.ptr,
                (NC_DSA_HEADS * NC_DSA_HEAD_DIM + 512) as i32,
                NC_DIM as i32,
                1,
                0,
                stream,
            )?;
            self.launch_bf16_gemv_raw(
                mtp.dsa.idx_wk.ptr,
                self.x_buf.ptr,
                self.idx_k_raw.ptr,
                NC_DSA_IDX_DIM as i32,
                NC_DIM as i32,
                1,
                0,
                stream,
            )?;
            {
                let mut p_qkv = self.dsa_qkv_buf.ptr;
                let mut p_ikr = self.idx_k_raw.ptr;
                let mut p_knw = mtp.dsa.idx_k_norm_w.ptr;
                let mut p_knb = mtp.dsa.idx_k_norm_b.ptr;
                let mut p_kc = mtp.k_cache.ptr;
                let mut p_vc = mtp.v_cache.ptr;
                let mut p_ikc = mtp.idx_k_cache.ptr;
                let mut p_dp: CUdeviceptr = 0;
                let mut p_pos = kv_pos as i32;
                let mut args: [*mut c_void; 9] = [
                    (&mut p_qkv as *mut CUdeviceptr).cast(),
                    (&mut p_ikr as *mut CUdeviceptr).cast(),
                    (&mut p_knw as *mut CUdeviceptr).cast(),
                    (&mut p_knb as *mut CUdeviceptr).cast(),
                    (&mut p_kc as *mut CUdeviceptr).cast(),
                    (&mut p_vc as *mut CUdeviceptr).cast(),
                    (&mut p_ikc as *mut CUdeviceptr).cast(),
                    (&mut p_dp as *mut CUdeviceptr).cast(),
                    (&mut p_pos as *mut i32).cast(),
                ];
                self.launch_raw(
                    self.fns.dsa_kv_and_idx_k_store,
                    (1, 1, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )?;
            }
            let (topk_ptr, n_attend) = if seq_len > NC_DSA_TOPK {
                let mut p_x = self.x_buf.ptr;
                let mut p_w = mtp.dsa.idx_q_in_norm_w.ptr;
                let mut p_b = mtp.dsa.idx_q_in_norm_b.ptr;
                let mut p_o = self.idx_q_norm.ptr;
                let mut eps = NC_EPS_IDX_LN;
                let mut args: [*mut c_void; 5] = [
                    (&mut p_x as *mut CUdeviceptr).cast(),
                    (&mut p_w as *mut CUdeviceptr).cast(),
                    (&mut p_b as *mut CUdeviceptr).cast(),
                    (&mut p_o as *mut CUdeviceptr).cast(),
                    (&mut eps as *mut f32).cast(),
                ];
                self.launch_raw(
                    self.fns.layernorm_3072,
                    (1, 1, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )?;
                self.launch_bf16_gemv_raw(
                    mtp.dsa.idx_wq_b.ptr,
                    self.idx_q_norm.ptr,
                    self.idx_q_buf.ptr,
                    (NC_DSA_IDX_HEADS * NC_DSA_IDX_DIM) as i32,
                    NC_DIM as i32,
                    1,
                    0,
                    stream,
                )?;
                self.launch_bf16_gemv_raw(
                    mtp.dsa.idx_weights_proj.ptr,
                    self.x_buf.ptr,
                    self.idx_w_buf.ptr,
                    NC_DSA_IDX_HEADS as i32,
                    NC_DIM as i32,
                    1,
                    0,
                    stream,
                )?;
                let mut p_qi = self.idx_q_buf.ptr;
                let mut p_wi = self.idx_w_buf.ptr;
                let mut p_ik = mtp.idx_k_cache.ptr;
                let mut p_sc = self.idx_scores.ptr;
                let mut p_sl = seq_len as i32;
                let mut sargs: [*mut c_void; 5] = [
                    (&mut p_qi as *mut CUdeviceptr).cast(),
                    (&mut p_wi as *mut CUdeviceptr).cast(),
                    (&mut p_ik as *mut CUdeviceptr).cast(),
                    (&mut p_sc as *mut CUdeviceptr).cast(),
                    (&mut p_sl as *mut i32).cast(),
                ];
                self.launch_raw(
                    self.fns.dsa_indexer_scores,
                    ((seq_len as u32).div_ceil(8), 1, 1),
                    (256, 1, 1),
                    &mut sargs,
                    stream,
                )?;
                self.ctx.sync_compute()?;
                let mut scores_host = vec![0.0f32; seq_len];
                self.idx_scores.copy_to_host_f32(&mut scores_host)?;
                let mut order: Vec<i32> = (0..seq_len as i32).collect();
                order.select_nth_unstable_by(NC_DSA_TOPK, |&a, &b| {
                    scores_host[b as usize]
                        .total_cmp(&scores_host[a as usize])
                        .then_with(|| a.cmp(&b))
                });
                order.truncate(NC_DSA_TOPK);
                order.sort_unstable();
                let bytes =
                    core::slice::from_raw_parts(order.as_ptr().cast::<u8>(), order.len() * 4);
                self.idx_topk_dev.copy_from_host_bytes_fenced(bytes)?;
                (self.idx_topk_dev.ptr, NC_DSA_TOPK as i32)
            } else {
                (0u64, seq_len as i32)
            };
            {
                let n_splits: i32 = if n_attend >= 256 {
                    NC_DSA_SPLIT_KV as i32
                } else {
                    1
                };
                let mut p_q = self.dsa_qkv_buf.ptr;
                let mut p_kc = mtp.k_cache.ptr;
                let mut p_vc = mtp.v_cache.ptr;
                let mut p_tk = topk_ptr;
                let mut p_o = self.dsa_out_bf16.ptr;
                let mut p_so = self.dsa_split_o.ptr;
                let mut p_sml = self.dsa_split_ml.ptr;
                let mut p_dp: CUdeviceptr = 0;
                let mut p_na = n_attend;
                let mut p_ns = n_splits;
                let mut args: [*mut c_void; 10] = [
                    (&mut p_q as *mut CUdeviceptr).cast(),
                    (&mut p_kc as *mut CUdeviceptr).cast(),
                    (&mut p_vc as *mut CUdeviceptr).cast(),
                    (&mut p_tk as *mut CUdeviceptr).cast(),
                    (&mut p_o as *mut CUdeviceptr).cast(),
                    (&mut p_so as *mut CUdeviceptr).cast(),
                    (&mut p_sml as *mut CUdeviceptr).cast(),
                    (&mut p_dp as *mut CUdeviceptr).cast(),
                    (&mut p_na as *mut i32).cast(),
                    (&mut p_ns as *mut i32).cast(),
                ];
                self.launch_raw(
                    self.fns.dsa_mqa_decode_split,
                    (NC_DSA_HEADS as u32, n_splits as u32, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )?;
                if n_splits > 1 {
                    let mut p_so2 = self.dsa_split_o.ptr;
                    let mut p_sml2 = self.dsa_split_ml.ptr;
                    let mut p_o2 = self.dsa_out_bf16.ptr;
                    let mut p_ns2 = n_splits;
                    let mut margs: [*mut c_void; 4] = [
                        (&mut p_so2 as *mut CUdeviceptr).cast(),
                        (&mut p_sml2 as *mut CUdeviceptr).cast(),
                        (&mut p_o2 as *mut CUdeviceptr).cast(),
                        (&mut p_ns2 as *mut i32).cast(),
                    ];
                    self.launch_raw(
                        self.fns.dsa_mqa_split_merge,
                        (NC_DSA_HEADS as u32, 1, 1),
                        (256, 1, 1),
                        &mut margs,
                        stream,
                    )?;
                }
            }
            self.launch_bf16_gemv_raw(
                mtp.dsa.wo.ptr,
                self.dsa_out_bf16.ptr,
                self.update_buf.ptr,
                NC_DIM as i32,
                (NC_DSA_HEADS * NC_DSA_HEAD_DIM) as i32,
                1,
                0,
                stream,
            )?;
            // 6. Residual add `x_f32 += attn_out` + RMSNorm(ffn_norm) -> x_buf
            {
                let mut p_x = mtp.x_f32.ptr;
                let mut p_upd = self.update_buf.ptr;
                let mut p_na = mtp.ffn_norm_w.ptr;
                let mut p_oa = self.x_buf.ptr;
                let mut p_nb: CUdeviceptr = 0;
                let mut p_ob: CUdeviceptr = 0;
                let mut eps = NC_EPS_RMS;
                let mut args: [*mut c_void; 7] = [
                    (&mut p_x as *mut CUdeviceptr).cast(),
                    (&mut p_upd as *mut CUdeviceptr).cast(),
                    (&mut p_na as *mut CUdeviceptr).cast(),
                    (&mut p_oa as *mut CUdeviceptr).cast(),
                    (&mut p_nb as *mut CUdeviceptr).cast(),
                    (&mut p_ob as *mut CUdeviceptr).cast(),
                    (&mut eps as *mut f32).cast(),
                ];
                self.launch_raw(
                    self.fns.single_rmsnorm_dual,
                    (1, 1, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )?;
            }

            // 7. Shared Expert -> update_buf (overlaps with offloaded H2D if offloaded!)
            self.launch_bf16_gemv_raw(
                mtp.shared_w1.ptr,
                self.x_buf.ptr,
                self.dense_mid_bf16.ptr,
                NC_MOE_HIDDEN as i32,
                NC_DIM as i32,
                1,
                3,
                stream,
            )?;
            self.launch_bf16_gemv_raw(
                mtp.shared_w2.ptr,
                self.dense_mid_bf16.ptr,
                self.update_buf.ptr,
                NC_DIM as i32,
                NC_MOE_HIDDEN as i32,
                1,
                0,
                stream,
            )?;

            // 8. Routed MoE (either Resident or Offloaded with Exact Router Lookahead!)
            let mut mtp_had_dma = false;
            let ids_ptr = if mtp_offloaded {
                if let (Some(ref mut rt), NcExpertStorage::Offloaded(ref mut off)) =
                    (&mut self.offload_rt, &mut mtp.experts)
                {
                    mtp_had_dma = rt.resolve_and_enqueue_h2d(off, 1, stream)?;
                    if mtp_had_dma {
                        rt.wait_w1_on_compute(stream)?;
                    }
                    rt.d_slot_ids.ptr
                } else {
                    self.moe_top_ids.ptr
                }
            } else {
                self.launch_bf16_gemv_raw(
                    mtp.w_gate_down.ptr,
                    self.shortcut_buf.ptr,
                    self.moe_gate_down.ptr,
                    (NC_MOE_EXPERTS + NC_MOE_LATENT) as i32,
                    NC_DIM as i32,
                    1,
                    0,
                    stream,
                )?;
                let mut p_log = self.moe_gate_down.ptr;
                let mut p_rb = mtp.router_biases.ptr;
                let mut p_ids = self.moe_top_ids.ptr;
                let mut p_ws = self.moe_top_weights.ptr;
                let mut args: [*mut c_void; 4] = [
                    (&mut p_log as *mut CUdeviceptr).cast(),
                    (&mut p_rb as *mut CUdeviceptr).cast(),
                    (&mut p_ids as *mut CUdeviceptr).cast(),
                    (&mut p_ws as *mut CUdeviceptr).cast(),
                ];
                self.launch_raw(
                    self.fns.moe_router_topk10,
                    (1, 1, 1),
                    (NC_MOE_EXPERTS as u32, 1, 1),
                    &mut args,
                    stream,
                )?;
                self.moe_top_ids.ptr
            };

            let (w1_d, w1_s, w1_s2, w2_d, w2_s, w2_s2) = mtp.experts.dev_ptrs();
            {
                let mut p_w1 = w1_d;
                let mut p_s1 = w1_s;
                let mut p_s2 = w1_s2;
                let mut p_x = self.moe_gate_down.ptr + (NC_MOE_EXPERTS * 4) as u64;
                let mut p_ids = ids_ptr;
                let mut p_mid = self.moe_mid_f16.ptr;
                let mut args: [*mut c_void; 6] = [
                    (&mut p_w1 as *mut CUdeviceptr).cast(),
                    (&mut p_s1 as *mut CUdeviceptr).cast(),
                    (&mut p_s2 as *mut CUdeviceptr).cast(),
                    (&mut p_x as *mut CUdeviceptr).cast(),
                    (&mut p_ids as *mut CUdeviceptr).cast(),
                    (&mut p_mid as *mut CUdeviceptr).cast(),
                ];
                self.launch_raw(
                    self.fns.moe_nvfp4_w1_clamped_relu2,
                    ((NC_MOE_HIDDEN as u32) / 8, NC_MOE_TOPK as u32, 1),
                    (128, 1, 1),
                    &mut args,
                    stream,
                )?;
            }
            if mtp_offloaded && mtp_had_dma {
                if let Some(ref rt) = self.offload_rt {
                    rt.wait_w2_on_compute(stream)?;
                }
            }
            {
                let mut p_w2 = w2_d;
                let mut p_s1 = w2_s;
                let mut p_s2 = w2_s2;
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
                self.launch_raw(
                    self.fns.moe_nvfp4_w2_part,
                    ((NC_MOE_LATENT as u32) / 8, NC_MOE_TOPK as u32, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )?;
            }
            {
                let mut p_part = self.moe_w2_part_f32.ptr;
                let mut p_nw = mtp.routed_norm_w.ptr;
                let mut p_dst = self.moe_out_lat_bf16.ptr;
                let mut eps = NC_EPS_RMS;
                let mut args: [*mut c_void; 4] = [
                    (&mut p_part as *mut CUdeviceptr).cast(),
                    (&mut p_nw as *mut CUdeviceptr).cast(),
                    (&mut p_dst as *mut CUdeviceptr).cast(),
                    (&mut eps as *mut f32).cast(),
                ];
                self.launch_raw(
                    self.fns.moe_w2_reduce_rmsnorm_768,
                    (1, 1, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )?;
            }
            // Add routed_up_proj into update_buf (`mode = 1`)
            self.launch_bf16_gemv_raw(
                mtp.routed_up_proj.ptr,
                self.moe_out_lat_bf16.ptr,
                self.update_buf.ptr,
                NC_DIM as i32,
                NC_MOE_LATENT as i32,
                1,
                1,
                stream,
            )?;
            // 9. Final residual add `x_f32 += ffn_out` + RMSNorm(mtp_norm) -> x_buf
            {
                let mut p_x = mtp.x_f32.ptr;
                let mut p_upd = self.update_buf.ptr;
                let mut p_na = mtp.mtp_norm.ptr;
                let mut p_oa = self.x_buf.ptr;
                let mut p_nb: CUdeviceptr = 0;
                let mut p_ob: CUdeviceptr = 0;
                let mut eps = NC_EPS_RMS;
                let mut args: [*mut c_void; 7] = [
                    (&mut p_x as *mut CUdeviceptr).cast(),
                    (&mut p_upd as *mut CUdeviceptr).cast(),
                    (&mut p_na as *mut CUdeviceptr).cast(),
                    (&mut p_oa as *mut CUdeviceptr).cast(),
                    (&mut p_nb as *mut CUdeviceptr).cast(),
                    (&mut p_ob as *mut CUdeviceptr).cast(),
                    (&mut eps as *mut f32).cast(),
                ];
                self.launch_raw(
                    self.fns.single_rmsnorm_dual,
                    (1, 1, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )?;
            }

            if !compute_logits {
                return Ok(None);
            }
            // 10. Shared LM head (`output_weight`) + 2-stage deterministic argmax
            self.launch_bf16_gemv_raw(
                self.output_weight.ptr,
                self.x_buf.ptr,
                self.logits_f32.ptr,
                NC_VOCAB as i32,
                NC_DIM as i32,
                1,
                0,
                stream,
            )?;
            let n_blocks_arg = (NC_VOCAB as u32).div_ceil(1024);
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
                self.launch_raw(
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
                let mut p_out = self.out_tok_dev.ptr;
                let mut p_dp: CUdeviceptr = 0;
                let mut pn = n_blocks_arg as i32;
                let mut args: [*mut c_void; 5] = [
                    (&mut p_bv as *mut CUdeviceptr).cast(),
                    (&mut p_bi as *mut CUdeviceptr).cast(),
                    (&mut p_out as *mut CUdeviceptr).cast(),
                    (&mut p_dp as *mut CUdeviceptr).cast(),
                    (&mut pn as *mut i32).cast(),
                ];
                self.launch_raw(
                    self.fns.argmax_stage2,
                    (1, 1, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )?;
            }
        }
        self.ctx.sync_compute()?;
        let mut out_bytes = [0u8; 4];
        self.out_tok_dev.copy_to_host_bytes(&mut out_bytes)?;
        Ok(Some(u32::from_le_bytes(out_bytes)))
    }

    /// Commits or rolls back GDP + conv + KV position after `verify_tokens_batch(&cands, mode)`
    /// (`0 <= accepted_row < B`) using Lean 4 SSOT `nc_gdp_rollback_action_1270_ir` (`0-ULP`!).
    pub fn commit_or_rollback_verify(
        &mut self,
        accepted_row: usize,
        stats: Option<&mut NcMtpStats>,
    ) -> Result<(), String> {
        let (last_pos0, last_b, mode) = {
            let ckpt = self
                .verify_ckpt
                .as_ref()
                .ok_or("commit_or_rollback_verify called before verify_tokens_batch")?;
            (ckpt.last_pos0, ckpt.last_b, ckpt.last_mode)
        };
        if last_b == 0 || accepted_row >= last_b {
            return Err(format!(
                "invalid commit accepted_row={accepted_row} for last_b={last_b}"
            ));
        }
        let k_steps = accepted_row + 1;
        let full_accept = k_steps == last_b;
        let has_alt = mode == NcRollbackMode::DualSlotReplay;
        let action = nc_gdp_rollback_action_1270_ir(accepted_row as u64, last_b as u64, has_alt);
        let stream = self.ctx.compute_stream;

        match mode {
            NcRollbackMode::NaiveSnapshot => {
                // `gdp_states` / `gdp_conv_states` were updated in-place to `pos0 + B`.
                // Full accept: done; partial reject: DtoD restore `30.2 MiB` + compact replay `k_steps`!
                if !full_accept {
                    let ckpt = self.verify_ckpt.as_ref().unwrap();
                    for gi in 0..NC_GDP_LAYERS {
                        unsafe {
                            check_cu(
                                (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                    self.gdp_states[gi].ptr,
                                    ckpt.gdp_states_alt[gi].ptr,
                                    self.gdp_states[gi].byte_len,
                                    stream,
                                ),
                                "DtoD(naive restore gdp_state)",
                            )?;
                            check_cu(
                                (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                    self.gdp_conv_states[gi].ptr,
                                    ckpt.gdp_conv_alt[gi].ptr,
                                    self.gdp_conv_states[gi].byte_len,
                                    stream,
                                ),
                                "DtoD(naive restore gdp_conv)",
                            )?;
                            let mut p_cr = ckpt.gdp_conv_replay[gi].ptr;
                            let mut p_cs = self.gdp_conv_states[gi].ptr;
                            let mut pk = k_steps as i32;
                            let mut cargs: [*mut c_void; 3] = [
                                (&mut p_cr as *mut CUdeviceptr).cast(),
                                (&mut p_cs as *mut CUdeviceptr).cast(),
                                (&mut pk as *mut i32).cast(),
                            ];
                            self.launch_raw(
                                self.fns.gdp_conv_commit_b,
                                ((NC_GDP_CONV_CH as u32).div_ceil(256), 1, 1),
                                (256, 1, 1),
                                &mut cargs,
                                stream,
                            )?;
                            let mut p_rb = ckpt.gdp_replay_bufs[gi].ptr;
                            let mut p_st = self.gdp_states[gi].ptr;
                            let mut pk2 = k_steps as i32;
                            let mut rargs: [*mut c_void; 3] = [
                                (&mut p_rb as *mut CUdeviceptr).cast(),
                                (&mut p_st as *mut CUdeviceptr).cast(),
                                (&mut pk2 as *mut i32).cast(),
                            ];
                            self.launch_raw(
                                self.fns.gdp_replay_commit_r3,
                                (NC_GDP_HEADS as u32, 1, 1),
                                (512, 1, 1),
                                &mut rargs,
                                stream,
                            )?;
                        }
                    }
                    if let Some(st) = stats {
                        st.replay_commits += 1;
                    }
                }
            }
            NcRollbackMode::DualSlotReplay | NcRollbackMode::ReadOnlyReplay => {
                if action == 0 {
                    // O(1) DualSlot pointer swap: 0 B DtoD copy, 0 kernels!
                    let ckpt = self.verify_ckpt.as_mut().unwrap();
                    for gi in 0..NC_GDP_LAYERS {
                        core::mem::swap(&mut self.gdp_states[gi], &mut ckpt.gdp_states_alt[gi]);
                        core::mem::swap(&mut self.gdp_conv_states[gi], &mut ckpt.gdp_conv_alt[gi]);
                    }
                    self.ssm_parity ^= 1;
                    // Invalidate B=1 CUDA Graph since `gdp_states` pointers toggled.
                    self.decode_graph = None;
                    if let Some(st) = stats {
                        st.swap_commits += 1;
                    }
                } else if action == 1 {
                    // `gdp_states` & `gdp_conv_states` are ALREADY untouched at `pos0` (0 B restore!).
                    let ckpt = self.verify_ckpt.as_ref().unwrap();
                    for gi in 0..NC_GDP_LAYERS {
                        unsafe {
                            let mut p_cr = ckpt.gdp_conv_replay[gi].ptr;
                            let mut p_cs = self.gdp_conv_states[gi].ptr;
                            let mut pk = k_steps as i32;
                            let mut cargs: [*mut c_void; 3] = [
                                (&mut p_cr as *mut CUdeviceptr).cast(),
                                (&mut p_cs as *mut CUdeviceptr).cast(),
                                (&mut pk as *mut i32).cast(),
                            ];
                            self.launch_raw(
                                self.fns.gdp_conv_commit_b,
                                ((NC_GDP_CONV_CH as u32).div_ceil(256), 1, 1),
                                (256, 1, 1),
                                &mut cargs,
                                stream,
                            )?;
                            let mut p_rb = ckpt.gdp_replay_bufs[gi].ptr;
                            let mut p_st = self.gdp_states[gi].ptr;
                            let mut pk2 = k_steps as i32;
                            let mut rargs: [*mut c_void; 3] = [
                                (&mut p_rb as *mut CUdeviceptr).cast(),
                                (&mut p_st as *mut CUdeviceptr).cast(),
                                (&mut pk2 as *mut i32).cast(),
                            ];
                            self.launch_raw(
                                self.fns.gdp_replay_commit_r3,
                                (NC_GDP_HEADS as u32, 1, 1),
                                (512, 1, 1),
                                &mut rargs,
                                stream,
                            )?;
                        }
                    }
                    if let Some(st) = stats {
                        st.replay_commits += 1;
                    }
                }
            }
        }
        self.pos = last_pos0 + k_steps;
        let _ = NcOffloadRuntime::reset_telemetry;
        Ok(())
    }
}
