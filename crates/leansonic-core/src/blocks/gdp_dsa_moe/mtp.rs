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
use crate::generated_low_ir::{
    nc_dsa_use_split_kv_1387_ir, nc_dsa_use_topk_1387_ir,
    nc_dual_split_promoted_byte_offset_1319_ir, nc_dual_split_should_split_1319_ir,
    nc_gdp_rollback_action_1270_ir, nc_mtp_cert_head_eligible_1387_ir,
    nc_mtp_chain_draft_out_slot_1421_ir, nc_mtp_skip_logits_1387_ir,
    nc_offload_all_resident_1387_ir, nc_offload_has_gpu_work_1387_ir,
    nc_offload_wait_dma_before_moe_1387_ir, nc_ratio_denom_valid_1387_ir,
    nc_rollback_is_replay_1387_ir, nc_rollback_is_swap_1387_ir, nc_verify_ckpt_needs_grow_1387_ir,
    nc_verify_commit_valid_1387_ir,
};
use crate::generated_spec::{
    NC_GDP_LAYERS_SSOT, NC_GDP_REPLAY_FLOATS_PER_TOK_SSOT, NC_MTP_DEPTH_SSOT,
    NC_MTP_KV_ROWS_1304_SSOT, NC_MTP_KV_ROW_OFFSET_1304_SSOT, NC_MTP_VERIFY_MAX_B_SSOT,
    NC_PATTERN_VERIFY_MAX_B_OFFLOAD_SSOT, NC_PATTERN_VERIFY_MAX_B_RESIDENT_SSOT,
};
use crate::safetensors::ShardedSafeTensors;

use super::dense_quant::{NcDenseQuantMode, NcLinearWeight};
use super::offload::{
    NcExpertStorage, NcMoeResolvePlan, NcOffloadRuntime, NcOffloadedExpertLayer, NC_W1_DATA_STRIDE,
    NC_W1_SCALE_STRIDE, NC_W2_DATA_STRIDE, NC_W2_SCALE_STRIDE,
};
use super::{
    DsaMixerGpu, NcDsaKvLayer, NemoChonkGpuEngine, NC_DIM, NC_DSA_HEADS, NC_DSA_HEAD_DIM,
    NC_DSA_IDX_DIM, NC_DSA_IDX_HEADS, NC_DSA_SPLIT_KV, NC_EPS_RMS, NC_GDP_CONV_CH, NC_GDP_DK,
    NC_GDP_DV, NC_GDP_HEADS, NC_GDP_LAYERS, NC_MOE_EXPERTS, NC_MOE_HIDDEN, NC_MOE_LATENT,
    NC_MOE_TOPK, NC_VOCAB,
};

pub const NC_MTP_DEPTH: usize = NC_MTP_DEPTH_SSOT; // 3
pub const NC_MTP_MAX_B: usize = NC_MTP_VERIFY_MAX_B_SSOT; // 4
pub const NC_PATTERN_MAX_B_RESIDENT: usize = NC_PATTERN_VERIFY_MAX_B_RESIDENT_SSOT; // 32
pub const NC_PATTERN_MAX_B_OFFLOAD: usize = NC_PATTERN_VERIFY_MAX_B_OFFLOAD_SSOT; // 16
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
    /// Issue `#1297`: steps and accepted drafts driven by zero-weight pattern/suffix lookup.
    pub pattern_steps: u64,
    pub pattern_accepted: u64,
}

impl NcMtpStats {
    pub fn accept_rate_pct(&self) -> f64 {
        if !nc_ratio_denom_valid_1387_ir(self.total_drafted) {
            0.0
        } else {
            (self.total_accepted as f64) * 100.0 / (self.total_drafted as f64)
        }
    }

    pub fn avg_tokens_per_step(&self) -> f64 {
        if !nc_ratio_denom_valid_1387_ir(self.verify_steps) {
            1.0
        } else {
            (self.total_tokens_emitted as f64) / (self.verify_steps as f64)
        }
    }
}

/// Compact GDP verify/rollback buffers allocated lazily on first batched verify (`B <= cap_b`).
/// Starts at `cap_b = 4` (`0 B` extra VRAM on normal prompts) and grows on demand up to `32`
/// (`#1297` wide greedy pattern lookup verification).
pub struct NcGdpVerifyCkpt {
    pub cap_b: usize,
    pub gdp_states_alt: Vec<DeviceBuf>, // 32 x [24, 64, 128] F32 (24.0 MiB total; reused as snap in Naive mode)
    pub gdp_conv_alt: Vec<DeviceBuf>,   // 32 x [16896, 3] F32 (6.19 MiB total)
    pub gdp_replay_bufs: Vec<DeviceBuf>, // 32 x [cap_b, 13920] F32
    pub gdp_conv_replay: Vec<DeviceBuf>, // 32 x [cap_b, 16896] F32
    pub h_raw_batch: DeviceBuf,         // [cap_b, 3072] F32 (pre-norm readout for MTP!)
    pub logits_batch_f32: DeviceBuf,    // [cap_b, 262144] F32
    pub argmax_vals_b: DeviceBuf,       // [cap_b, 256] F32
    pub argmax_ids_b: DeviceBuf,        // [cap_b, 256] U32
    pub out_toks_b: DeviceBuf,          // [cap_b] U32
    pub last_pos0: usize,
    pub last_b: usize,
    pub last_mode: NcRollbackMode,
}

impl NcGdpVerifyCkpt {
    pub fn alloc(ctx: &Arc<CudaContextHandle>) -> Result<Self, String> {
        Self::alloc_with_cap(ctx, NC_MTP_MAX_B)
    }

    pub fn alloc_with_cap(ctx: &Arc<CudaContextHandle>, cap_b: usize) -> Result<Self, String> {
        let cap_b = cap_b.max(NC_MTP_MAX_B);
        let mut gdp_states_alt = Vec::with_capacity(NC_GDP_LAYERS);
        let mut gdp_conv_alt = Vec::with_capacity(NC_GDP_LAYERS);
        let mut gdp_replay_bufs = Vec::with_capacity(NC_GDP_LAYERS);
        let mut gdp_conv_replay = Vec::with_capacity(NC_GDP_LAYERS);
        for _ in 0..NC_GDP_LAYERS_SSOT {
            gdp_states_alt.push(DeviceBuf::alloc_zeroed(
                ctx,
                NC_GDP_HEADS * NC_GDP_DV * NC_GDP_DK * 4,
            )?);
            gdp_conv_alt.push(DeviceBuf::alloc_zeroed(ctx, NC_GDP_CONV_CH * 3 * 4)?);
            gdp_replay_bufs.push(DeviceBuf::alloc_zeroed(
                ctx,
                cap_b * NC_GDP_REPLAY_FLOATS * 4,
            )?);
            gdp_conv_replay.push(DeviceBuf::alloc_zeroed(ctx, cap_b * NC_GDP_CONV_CH * 4)?);
        }
        Ok(Self {
            cap_b,
            gdp_states_alt,
            gdp_conv_alt,
            gdp_replay_bufs,
            gdp_conv_replay,
            h_raw_batch: DeviceBuf::alloc_zeroed(ctx, cap_b * NC_DIM * 4)?,
            logits_batch_f32: DeviceBuf::alloc_zeroed(ctx, cap_b * NC_VOCAB * 4)?,
            argmax_vals_b: DeviceBuf::alloc_zeroed(ctx, cap_b * 256 * 4)?,
            argmax_ids_b: DeviceBuf::alloc_zeroed(ctx, cap_b * 256 * 4)?,
            out_toks_b: DeviceBuf::alloc_zeroed(ctx, cap_b * 4)?,
            last_pos0: 0,
            last_b: 0,
            last_mode: NcRollbackMode::DualSlotReplay,
        })
    }

    /// Grows only the `B`-proportional verify scratch buffers to `new_cap` (`#1297`), keeping
    /// the 32-layer `gdp_states_alt` / `gdp_conv_alt` buffers intact.
    pub fn grow_to(&mut self, ctx: &Arc<CudaContextHandle>, new_cap: usize) -> Result<(), String> {
        if !nc_verify_ckpt_needs_grow_1387_ir(new_cap as u64, self.cap_b as u64) {
            return Ok(());
        }
        let mut new_replay = Vec::with_capacity(NC_GDP_LAYERS_SSOT);
        let mut new_conv_replay = Vec::with_capacity(NC_GDP_LAYERS_SSOT);
        for _ in 0..NC_GDP_LAYERS_SSOT {
            new_replay.push(DeviceBuf::alloc_zeroed(
                ctx,
                new_cap * NC_GDP_REPLAY_FLOATS * 4,
            )?);
            new_conv_replay.push(DeviceBuf::alloc_zeroed(ctx, new_cap * NC_GDP_CONV_CH * 4)?);
        }
        self.gdp_replay_bufs = new_replay;
        self.gdp_conv_replay = new_conv_replay;
        self.h_raw_batch = DeviceBuf::alloc_zeroed(ctx, new_cap * NC_DIM * 4)?;
        self.logits_batch_f32 = DeviceBuf::alloc_zeroed(ctx, new_cap * NC_VOCAB * 4)?;
        self.argmax_vals_b = DeviceBuf::alloc_zeroed(ctx, new_cap * 256 * 4)?;
        self.argmax_ids_b = DeviceBuf::alloc_zeroed(ctx, new_cap * 256 * 4)?;
        self.out_toks_b = DeviceBuf::alloc_zeroed(ctx, new_cap * 4)?;
        self.cap_b = new_cap;
        Ok(())
    }
}

/// Native 1-layer Mistral 5 / NemoChonk MTP module (`mtp_layers.0.*`, `mtp_linear`, `mtp_norm*`).
pub struct NcMtpLayerGpu {
    pub mtp_norm_h: DeviceBuf,          // [3072] BF16
    pub mtp_norm_e: DeviceBuf,          // [3072] BF16
    pub mtp_norm: DeviceBuf,            // [3072] BF16
    pub mtp_linear: NcLinearWeight,     // [3072, 6144] BF16 / MXFP8 / NVFP4
    pub attn_norm_w: DeviceBuf,         // [3072] BF16
    pub(crate) dsa: DsaMixerGpu,        // 1-layer DSA MQA
    pub ffn_norm_w: DeviceBuf,          // [3072] BF16
    pub shortcut_norm_w: DeviceBuf,     // [3072] BF16
    pub w_gate_down: DeviceBuf,         // [1280, 3072] BF16
    pub router_biases: DeviceBuf,       // [512] F32
    pub routed_norm_w: DeviceBuf,       // [768] BF16
    pub routed_up_proj: NcLinearWeight, // [3072, 768] BF16 / MXFP8 / NVFP4
    pub shared_w1: NcLinearWeight,      // [4096, 3072] BF16 / MXFP8 / NVFP4
    pub shared_w2: NcLinearWeight,      // [3072, 4096] BF16 / MXFP8 / NVFP4
    pub experts: NcExpertStorage,       // 512 algebraic NVFP4 experts
    // Own 1-layer DSA KV + Indexer K cache (`BF16` or `INT8` 64K!)
    pub(crate) kv: NcDsaKvLayer,
    // Scratch
    pub concat_bf16: DeviceBuf, // [6144] BF16
    pub x_f32: DeviceBuf,       // [3072] F32
    pub e_first: bool,
    pub use_normed_h: bool,
}

impl NcMtpLayerGpu {
    #[allow(clippy::too_many_arguments)]
    pub fn try_load(
        ctx: &Arc<CudaContextHandle>,
        st: &ShardedSafeTensors,
        max_ctx: usize,
        cache_slots: usize,
        max_elastic_slots: usize,
        enable_elastic_vmm: bool,
        dense_quant: NcDenseQuantMode,
        kv_int8: bool,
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
        let mtp_linear = NcLinearWeight::from_bf16_bytes(
            ctx,
            st.get("mtp_linear.weight")
                .ok_or("missing mtp_linear.weight")?
                .data,
            st.get("mtp_linear.qscale_weight").map(|t| t.data),
            NC_DIM,
            NC_DIM * 2,
            dense_quant,
            false,
        )?;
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
        let qkv_qs = match (
            st.get("mtp_layers.0.attention.wq.qscale_weight"),
            st.get("mtp_layers.0.attention.wk.qscale_weight"),
            st.get("mtp_layers.0.attention.wv.qscale_weight"),
        ) {
            (Some(sq), Some(sk), Some(sv)) => {
                let mut v = Vec::with_capacity(sq.data.len() + sk.data.len() + sv.data.len());
                v.extend_from_slice(sq.data);
                v.extend_from_slice(sk.data);
                v.extend_from_slice(sv.data);
                Some(v)
            }
            _ => None,
        };
        let dsa = DsaMixerGpu {
            dsa_idx: 0,
            w_qkv: NcLinearWeight::from_bf16_bytes(
                ctx,
                &qkv,
                qkv_qs.as_deref(),
                NC_DSA_HEADS * NC_DSA_HEAD_DIM + 512,
                NC_DIM,
                dense_quant,
                false,
            )?,
            wo: NcLinearWeight::from_bf16_bytes(
                ctx,
                st.get("mtp_layers.0.attention.wo.weight")
                    .ok_or("missing mtp wo")?
                    .data,
                st.get("mtp_layers.0.attention.wo.qscale_weight")
                    .map(|t| t.data),
                NC_DIM,
                NC_DSA_HEADS * NC_DSA_HEAD_DIM,
                dense_quant,
                false,
            )?,
            idx_wk: load_dev("mtp_layers.0.attention.indexer.wk.weight")?,
            idx_k_norm_w: load_dev("mtp_layers.0.attention.indexer.k_norm.weight")?,
            idx_k_norm_b: load_dev("mtp_layers.0.attention.indexer.k_norm.bias")?,
            idx_q_in_norm_w: load_dev("mtp_layers.0.attention.indexer.q_input_norm.weight")?,
            idx_q_in_norm_b: load_dev("mtp_layers.0.attention.indexer.q_input_norm.bias")?,
            idx_wq_b: NcLinearWeight::from_bf16_bytes(
                ctx,
                st.get("mtp_layers.0.attention.indexer.wq_b.weight")
                    .ok_or("missing mtp idx_wq_b")?
                    .data,
                st.get("mtp_layers.0.attention.indexer.wq_b.qscale_weight")
                    .map(|t| t.data),
                NC_DSA_IDX_HEADS * NC_DSA_IDX_DIM,
                NC_DIM,
                dense_quant,
                false,
            )?,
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
        let routed_up_proj = NcLinearWeight::from_bf16_bytes(
            ctx,
            st.get("mtp_layers.0.routed_expert_up_proj.weight")
                .ok_or("missing mtp routed_up_proj")?
                .data,
            None,
            NC_DIM,
            NC_MOE_LATENT,
            dense_quant,
            false,
        )?;
        let shared_w1 = NcLinearWeight::from_bf16_bytes(
            ctx,
            st.get("mtp_layers.0.shared_experts.w1.weight")
                .ok_or("missing mtp shared_w1")?
                .data,
            st.get("mtp_layers.0.shared_experts.w1.qscale_weight")
                .map(|t| t.data),
            NC_MOE_HIDDEN,
            NC_DIM,
            dense_quant,
            false,
        )?;
        let shared_w2 = NcLinearWeight::from_bf16_bytes(
            ctx,
            st.get("mtp_layers.0.shared_experts.w2.weight")
                .ok_or("missing mtp shared_w2")?
                .data,
            st.get("mtp_layers.0.shared_experts.w2.qscale_weight")
                .map(|t| t.data),
            NC_DIM,
            NC_MOE_HIDDEN,
            dense_quant,
            false,
        )?;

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
        let experts = if nc_offload_all_resident_1387_ir(cache_slots as u64) {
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
            NcExpertStorage::Offloaded(Box::new(NcOffloadedExpertLayer::from_host_packed_elastic(
                ctx,
                cache_slots,
                max_elastic_slots,
                enable_elastic_vmm,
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
            kv: NcDsaKvLayer::alloc(ctx, max_ctx, kv_int8)?,
            concat_bf16: DeviceBuf::alloc_zeroed(ctx, NC_DIM * 2 * 2)?,
            x_f32: DeviceBuf::alloc_zeroed(ctx, NC_DIM * 4)?,
            e_first,
            use_normed_h,
        }))
    }
}

impl NemoChonkGpuEngine {
    pub(crate) fn ensure_verify_ckpt_cap(&mut self, req_b: usize) -> Result<(), String> {
        let cap = req_b.max(NC_MTP_MAX_B);
        if self.verify_ckpt.is_none() {
            self.verify_ckpt = Some(NcGdpVerifyCkpt::alloc_with_cap(&self.ctx, cap)?);
        } else if let Some(ref mut ckpt) = self.verify_ckpt {
            if nc_verify_ckpt_needs_grow_1387_ir(cap as u64, ckpt.cap_b as u64) {
                ckpt.grow_to(&self.ctx, cap)?;
                // Reallocating `verify_ckpt` invalidates captured `verify_graphs` device pointers.
                self.verify_graphs = Default::default();
            }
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
    ) -> Result<Option<(u32, f32)>, String> {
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

    pub(crate) fn run_mtp_single_step_inner(
        &mut self,
        mtp: &mut NcMtpLayerGpu,
        h_ptr: CUdeviceptr,
        h_is_bf16: bool,
        tok_id: u32,
        kv_pos: usize,
        compute_logits: bool,
    ) -> Result<Option<(u32, f32)>, String> {
        let out_tok_ptr = self.out_tok_dev.ptr;
        let has_logits = self.enqueue_mtp_single_step_inner(
            mtp,
            h_ptr,
            h_is_bf16,
            tok_id,
            None,
            out_tok_ptr,
            kv_pos,
            compute_logits,
        )?;
        if !has_logits {
            return Ok(None);
        }
        self.ctx.sync_compute()?;
        let mut out_bytes = [0u8; 4];
        self.out_tok_dev.copy_to_host_bytes(&mut out_bytes)?;
        // Issue #1421 Arm C control (`mtp_gpu_chain_mode == 2`): skips ONLY the `4 B` margin D2H
        // when `mtp_adaptive_tau <= 0.0`, keeping the per-step `sync_compute()` + ID D2H intact.
        let margin = if nc_mtp_cert_head_eligible_1387_ir(
            self.cert_head_active(),
            self.mtp_adaptive_tau <= 0.0,
        ) || (self.mtp_gpu_chain_mode == 2 && self.mtp_adaptive_tau <= 0.0)
        {
            0.0f32
        } else {
            let mut m_bytes = [0u8; 4];
            self.out_margin_dev.copy_to_host_bytes(&mut m_bytes)?;
            f32::from_le_bytes(m_bytes)
        };
        Ok(Some((u32::from_le_bytes(out_bytes), margin)))
    }

    /// Issue `#1421`: Enqueues ONE device-chained native MTP draft step `step_j` (`0..d-1`)
    /// onto `compute_stream` without any host stream synchronization or D2H readback.
    /// Step `0` writes `cur_tok` to `prefill_tok_ids_dev[0]`; step `j` reads `prefill_tok_ids_dev[j]`
    /// (for `j > 0`) and writes its greedy draft token ID to `prefill_tok_ids_dev[j + 1]`.
    pub(crate) fn enqueue_mtp_chain_draft_step(
        &mut self,
        h_ptr: CUdeviceptr,
        h_is_bf16: bool,
        cur_tok: u32,
        step_j: usize,
        kv_pos: usize,
    ) -> Result<(), String> {
        let mut mtp = self.mtp.take().ok_or("native MTP layer not loaded")?;
        let out_slot = nc_mtp_chain_draft_out_slot_1421_ir(step_j as u64);
        let out_tok_ptr = self.prefill_tok_ids_dev.ptr + out_slot * 4;
        let res = self.enqueue_mtp_single_step_inner(
            &mut mtp,
            h_ptr,
            h_is_bf16,
            cur_tok,
            Some(step_j),
            out_tok_ptr,
            kv_pos,
            true,
        );
        self.mtp = Some(mtp);
        res.map(|_| ())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn enqueue_mtp_single_step_inner(
        &mut self,
        mtp: &mut NcMtpLayerGpu,
        h_ptr: CUdeviceptr,
        h_is_bf16: bool,
        tok_id: u32,
        chain_step_j: Option<usize>,
        out_tok_ptr: CUdeviceptr,
        kv_pos: usize,
        compute_logits: bool,
    ) -> Result<bool, String> {
        let stream = self.ctx.compute_stream;
        let seq_len = kv_pos + 1;
        let e_first = i32::from(mtp.e_first);
        let h_bf16_flag = i32::from(h_is_bf16);

        unsafe {
            // 1. Concat [RMSNorm(e, mtp_norm_e), RMSNorm(h, mtp_norm_h)] -> concat_bf16 [6144]
            if let Some(step_j) = chain_step_j {
                let mut p_h = h_ptr;
                let mut p_emb = self.tok_embd.dev_ptr();
                let mut p_ids = self.prefill_tok_ids_dev.ptr;
                let mut tid = tok_id;
                let mut sj = step_j as i32;
                let mut vsz = NC_VOCAB as u32;
                let mut p_nh = mtp.mtp_norm_h.ptr;
                let mut p_ne = mtp.mtp_norm_e.ptr;
                let mut p_out = mtp.concat_bf16.ptr;
                let mut eps = NC_EPS_RMS;
                let mut ef = e_first;
                let mut hb = h_bf16_flag;
                let mut args: [*mut c_void; 12] = [
                    (&mut p_h as *mut CUdeviceptr).cast(),
                    (&mut p_emb as *mut CUdeviceptr).cast(),
                    (&mut p_ids as *mut CUdeviceptr).cast(),
                    (&mut tid as *mut u32).cast(),
                    (&mut sj as *mut i32).cast(),
                    (&mut vsz as *mut u32).cast(),
                    (&mut p_nh as *mut CUdeviceptr).cast(),
                    (&mut p_ne as *mut CUdeviceptr).cast(),
                    (&mut p_out as *mut CUdeviceptr).cast(),
                    (&mut eps as *mut f32).cast(),
                    (&mut ef as *mut i32).cast(),
                    (&mut hb as *mut i32).cast(),
                ];
                self.launch_raw(
                    self.fns.mtp_concat_norm_chain,
                    (1, 1, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )?;
            } else {
                let mut p_h = h_ptr;
                let mut p_emb = self.tok_embd.dev_ptr();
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
            self.launch_linear_gemv_raw(
                mtp.mtp_linear.as_ptr(),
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

            // 4. Optional Exact Router Lookahead if MTP experts are offloaded (skipped on KV-only sync!)
            let mtp_offloaded = mtp.experts.is_offloaded();
            if compute_logits && mtp_offloaded {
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
                    rt.enqueue_router_dtoh_hybrid_async(
                        self.moe_top_ids.ptr,
                        self.moe_top_weights.ptr,
                        self.moe_gate_down.ptr,
                        1,
                        stream,
                    )?;
                }
            }

            // 5. MTP DSA MQA Attention
            // `#1304`: on KV-only history sync (`!compute_logits`), slice trailing 512 K/V rows
            // starting at row 4096 (exact `32 * 128` NVFP4 scale-tile multiple), skipping 4,096
            // unused Q rows (9x less GEMV traffic with 0-ULP identical K/V cache writes)!
            if !compute_logits {
                self.launch_linear_gemv_raw(
                    mtp.dsa
                        .w_qkv
                        .as_ptr()
                        .slice_rows(NC_MTP_KV_ROW_OFFSET_1304_SSOT, NC_DIM),
                    self.x_buf.ptr,
                    self.dsa_qkv_buf.ptr + (NC_MTP_KV_ROW_OFFSET_1304_SSOT * 4) as u64,
                    NC_MTP_KV_ROWS_1304_SSOT as i32,
                    NC_DIM as i32,
                    1,
                    0,
                    stream,
                )?;
            } else {
                self.launch_linear_gemv_raw(
                    mtp.dsa.w_qkv.as_ptr(),
                    self.x_buf.ptr,
                    self.dsa_qkv_buf.ptr,
                    (NC_DSA_HEADS * NC_DSA_HEAD_DIM + 512) as i32,
                    NC_DIM as i32,
                    1,
                    0,
                    stream,
                )?;
            }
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
            self.launch_dsa_kv_store_raw(
                &mtp.kv,
                &mtp.dsa,
                self.dsa_qkv_buf.ptr,
                self.idx_k_raw.ptr,
                0,
                kv_pos,
                1,
                stream,
            )?;
            // KV-only fast path (`!compute_logits`): K/V/idx_K caches are now updated at `kv_pos`;
            // skip DSA attention, router, 10 routed MoE experts, shared FFN, and LM head (~18x faster)!
            if nc_mtp_skip_logits_1387_ir(compute_logits) {
                return Ok(false);
            }
            let (topk_ptr, n_attend) = if nc_dsa_use_topk_1387_ir(seq_len as u64) {
                self.launch_dsa_indexer_single_raw(
                    &mtp.kv,
                    &mtp.dsa,
                    self.x_buf.ptr,
                    seq_len,
                    stream,
                )?
            } else {
                (0u64, seq_len as i32)
            };
            let n_splits: i32 = if nc_dsa_use_split_kv_1387_ir(n_attend.max(0) as u64) {
                NC_DSA_SPLIT_KV as i32
            } else {
                1
            };
            self.launch_dsa_mqa_decode_raw(
                &mtp.kv,
                self.dsa_qkv_buf.ptr,
                topk_ptr,
                self.dsa_out_bf16.ptr,
                0,
                n_attend,
                n_splits,
                stream,
            )?;
            self.launch_linear_gemv_raw(
                mtp.dsa.wo.as_ptr(),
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
            self.launch_linear_gemv_raw(
                mtp.shared_w1.as_ptr(),
                self.x_buf.ptr,
                self.dense_mid_bf16.ptr,
                NC_MOE_HIDDEN as i32,
                NC_DIM as i32,
                1,
                3,
                stream,
            )?;
            self.launch_linear_gemv_raw(
                mtp.shared_w2.as_ptr(),
                self.dense_mid_bf16.ptr,
                self.update_buf.ptr,
                NC_DIM as i32,
                NC_MOE_HIDDEN as i32,
                1,
                0,
                stream,
            )?;

            // 8. Routed MoE (Resident, or Offloaded with Exact Router Lookahead + Hybrid CPU Cold-MoE!)
            let mut mtp_plan = NcMoeResolvePlan {
                had_blocking_dma: false,
                gpu_uniq_cnt: NC_MOE_TOPK,
                gpu_resident_cnt: 0,
                gpu_promoted_cnt: NC_MOE_TOPK,
                has_cpu_work: false,
                cpu_accum_dev_ptr: 0,
            };
            let ids_ptr = if mtp_offloaded {
                if let (Some(ref mut rt), NcExpertStorage::Offloaded(ref mut off)) =
                    (&mut self.offload_rt, &mut mtp.experts)
                {
                    mtp_plan = rt.resolve_hybrid_or_h2d(off, 1, 28, stream)?;
                    let split_resident_first = nc_dual_split_should_split_1319_ir(
                        mtp_plan.had_blocking_dma,
                        true,
                        mtp_plan.gpu_resident_cnt as u64,
                        mtp_plan.gpu_promoted_cnt as u64,
                    );
                    if nc_offload_wait_dma_before_moe_1387_ir(
                        mtp_plan.had_blocking_dma,
                        split_resident_first,
                    ) {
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
            if mtp_offloaded {
                let split_resident_first = nc_dual_split_should_split_1319_ir(
                    mtp_plan.had_blocking_dma,
                    true,
                    mtp_plan.gpu_resident_cnt as u64,
                    mtp_plan.gpu_promoted_cnt as u64,
                );
                if split_resident_first {
                    let rt = self.offload_rt.as_ref().unwrap();
                    let (uid_ptr, umk_ptr, usl_ptr) = (
                        rt.d_uniq_ids_ptr(),
                        rt.d_uniq_mask_ptr(),
                        rt.d_uniq_slots_ptr(),
                    );
                    let h_cnt = mtp_plan.gpu_resident_cnt;
                    let d_cnt = mtp_plan.gpu_promoted_cnt;
                    let off_b = nc_dual_split_promoted_byte_offset_1319_ir(h_cnt as u64);
                    {
                        let mut p_w1 = w1_d;
                        let mut p_s1 = w1_s;
                        let mut p_s2 = w1_s2;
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
                        self.launch_raw(
                            self.fns.moe_nvfp4_w1_dedup_b,
                            ((NC_MOE_HIDDEN as u32) / 8, h_cnt as u32, 1),
                            (128, 1, 1),
                            &mut args,
                            stream,
                        )?;
                    }
                    {
                        let mut p_w2 = w2_d;
                        let mut p_s1 = w2_s;
                        let mut p_s2 = w2_s2;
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
                        self.launch_smem_raw(
                            self.fns.moe_nvfp4_w2_dedup_b,
                            ((NC_MOE_LATENT as u32) / 8, h_cnt as u32, 1),
                            (256, 1, 1),
                            8192,
                            &mut args,
                            stream,
                        )?;
                    }
                    rt.wait_w1_on_compute(stream)?;
                    {
                        let mut p_w1 = w1_d;
                        let mut p_s1 = w1_s;
                        let mut p_s2 = w1_s2;
                        let mut p_gd = self.moe_gate_down.ptr;
                        let mut p_uid = uid_ptr + off_b;
                        let mut p_umk = umk_ptr + off_b;
                        let mut p_usl = usl_ptr + off_b;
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
                        self.launch_raw(
                            self.fns.moe_nvfp4_w1_dedup_b,
                            ((NC_MOE_HIDDEN as u32) / 8, d_cnt as u32, 1),
                            (128, 1, 1),
                            &mut args,
                            stream,
                        )?;
                    }
                    rt.wait_w2_on_compute(stream)?;
                    {
                        let mut p_w2 = w2_d;
                        let mut p_s1 = w2_s;
                        let mut p_s2 = w2_s2;
                        let mut p_mid = self.moe_mid_f16.ptr;
                        let mut p_uid = uid_ptr + off_b;
                        let mut p_umk = umk_ptr + off_b;
                        let mut p_usl = usl_ptr + off_b;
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
                        self.launch_smem_raw(
                            self.fns.moe_nvfp4_w2_dedup_b,
                            ((NC_MOE_LATENT as u32) / 8, d_cnt as u32, 1),
                            (256, 1, 1),
                            8192,
                            &mut args,
                            stream,
                        )?;
                    }
                } else if nc_offload_has_gpu_work_1387_ir(mtp_plan.gpu_uniq_cnt as u64) {
                    let rt = self.offload_rt.as_ref().unwrap();
                    let (uid_ptr, umk_ptr, usl_ptr) = (
                        rt.d_uniq_ids_ptr(),
                        rt.d_uniq_mask_ptr(),
                        rt.d_uniq_slots_ptr(),
                    );
                    {
                        let mut p_w1 = w1_d;
                        let mut p_s1 = w1_s;
                        let mut p_s2 = w1_s2;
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
                        self.launch_raw(
                            self.fns.moe_nvfp4_w1_dedup_b,
                            ((NC_MOE_HIDDEN as u32) / 8, mtp_plan.gpu_uniq_cnt as u32, 1),
                            (128, 1, 1),
                            &mut args,
                            stream,
                        )?;
                    }
                    if mtp_plan.had_blocking_dma {
                        rt.wait_w2_on_compute(stream)?;
                    }
                    {
                        let mut p_w2 = w2_d;
                        let mut p_s1 = w2_s;
                        let mut p_s2 = w2_s2;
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
                        self.launch_smem_raw(
                            self.fns.moe_nvfp4_w2_dedup_b,
                            ((NC_MOE_LATENT as u32) / 8, mtp_plan.gpu_uniq_cnt as u32, 1),
                            (256, 1, 1),
                            8192,
                            &mut args,
                            stream,
                        )?;
                    }
                }
                if let (Some(ref mut rt), NcExpertStorage::Offloaded(ref mut off)) =
                    (&mut self.offload_rt, &mut mtp.experts)
                {
                    rt.enqueue_bg_promote_after_moe(off, stream)?;
                    if mtp_plan.has_cpu_work {
                        rt.join_cpu_cold_moe();
                    }
                }
            } else {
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
            }
            if mtp_plan.has_cpu_work {
                let mut p_part = self.moe_w2_part_f32.ptr;
                let mut p_sids = ids_ptr;
                let mut p_cpu = mtp_plan.cpu_accum_dev_ptr;
                let mut p_nw = mtp.routed_norm_w.ptr;
                let mut p_dst = self.moe_out_lat_bf16.ptr;
                let mut eps = NC_EPS_RMS;
                let mut pb = 1i32;
                let mut args: [*mut c_void; 7] = [
                    (&mut p_part as *mut CUdeviceptr).cast(),
                    (&mut p_sids as *mut CUdeviceptr).cast(),
                    (&mut p_cpu as *mut CUdeviceptr).cast(),
                    (&mut p_nw as *mut CUdeviceptr).cast(),
                    (&mut p_dst as *mut CUdeviceptr).cast(),
                    (&mut eps as *mut f32).cast(),
                    (&mut pb as *mut i32).cast(),
                ];
                self.launch_raw(
                    self.fns.moe_w2_reduce_rmsnorm_768_hybrid_batch,
                    (1, 1, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )?;
            } else {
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
            self.launch_linear_gemv_raw(
                mtp.routed_up_proj.as_ptr(),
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

            if nc_mtp_skip_logits_1387_ir(compute_logits) {
                return Ok(false);
            }
            self.logits_valid = false;
            if chain_step_j.is_none()
                && nc_mtp_cert_head_eligible_1387_ir(
                    self.cert_head_active(),
                    self.mtp_adaptive_tau <= 0.0,
                )
            {
                // Issue #1388: `0-ULP` Cauchy-Schwarz Certified Proxy LM Head for MTP draft step
                // (saves `1.61 GB -> 453 MiB` BF16 / `830 MB -> 453 MiB` MXFP8 LM-head read per draft).
                if let Some(ch) = self.cert_head.as_ref() {
                    ch.enqueue_greedy(self.x_buf.ptr, out_tok_ptr, 0, 1, 0, stream)?;
                }
            } else {
                // 10. Shared LM head (`output_weight`) + 2-stage deterministic argmax + confidence margin
                self.launch_linear_gemv_raw(
                    self.output_weight.as_ptr(),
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
                    let mut p_out = out_tok_ptr;
                    let mut p_m = self.out_margin_dev.ptr;
                    let mut pn = n_blocks_arg as i32;
                    let mut args: [*mut c_void; 5] = [
                        (&mut p_bv as *mut CUdeviceptr).cast(),
                        (&mut p_bi as *mut CUdeviceptr).cast(),
                        (&mut p_out as *mut CUdeviceptr).cast(),
                        (&mut p_m as *mut CUdeviceptr).cast(),
                        (&mut pn as *mut i32).cast(),
                    ];
                    self.launch_raw(
                        self.fns.argmax_stage2_margin,
                        (1, 1, 1),
                        (256, 1, 1),
                        &mut args,
                        stream,
                    )?;
                }
            }
        }
        Ok(true)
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
        if !nc_verify_commit_valid_1387_ir(last_b as u64, accepted_row as u64) {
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
                    for gi in 0..NC_GDP_LAYERS_SSOT {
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
                if nc_rollback_is_swap_1387_ir(action) {
                    // O(1) DualSlot pointer swap: 0 B DtoD copy, 0 kernels!
                    let ckpt = self.verify_ckpt.as_mut().unwrap();
                    for gi in 0..NC_GDP_LAYERS_SSOT {
                        core::mem::swap(&mut self.gdp_states[gi], &mut ckpt.gdp_states_alt[gi]);
                        core::mem::swap(&mut self.gdp_conv_states[gi], &mut ckpt.gdp_conv_alt[gi]);
                    }
                    self.ssm_parity ^= 1;
                    // Invalidate B=1 CUDA Graph since `gdp_states` pointers toggled.
                    self.decode_graph = None;
                    if let Some(st) = stats {
                        st.swap_commits += 1;
                    }
                } else if nc_rollback_is_replay_1387_ir(action) {
                    // `gdp_states` & `gdp_conv_states` are ALREADY untouched at `pos0` (0 B restore!).
                    let ckpt = self.verify_ckpt.as_ref().unwrap();
                    for gi in 0..NC_GDP_LAYERS_SSOT {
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
