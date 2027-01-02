//! Native `Qwen/Qwen4-35B-A3B` Blackwell (`sm_120a` / `sm_121a`) Full-GPU Engine (#482).
//!
//! Architecture (`40` layers = `30` GDN + `10` FullAttn, `D = 2048`, `HC = 4`, `HC_D = 8192`,
//! `HC_LOW = 256`, `256` experts `Top-8`, `moe_inter = 512`, `vocab = 248,320`,
//! Layer-1 PLE/Engram `128` shards × `[1250028, 128]` BF16 in Host RAM):
//! - Native lossless **BF16** dense projections (Backbone, Shared Expert, Embed, LM Head, PLE)
//! - Dual-mode MoE:
//!   - **BF16** (`gate_up_proj [256, 1024, 2048]`, `down_proj [256, 2048, 512]`): exact
//!     ground-truth reference on `RTX PRO 5000 72GB`
//!   - **FLIST v2** (`8.0 bpw` lossless FWHT-128 INT8 / `5.0 bpw` / `3.5 bpw`) governed by
//!     Lean 4 `VramAdmission` + `VramBudgetLedger` with automatic `Vram` / `HostPinned`
//!     placement and `0.000000-ULP` Resident == Spilled parity
//! - **FP16 KV (`20 KiB/tok`)** and **INT8 KV (`10 KiB/tok`)** up to `1M` context on 72 GB.

use core::ffi::c_void;
use std::ffi::CString;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use crate::cuda_ffi::{
    check_cu, compile_cuda_to_ptx_nvrtc, CUdeviceptr, CUevent, CUfunction, CUmodule,
    CapturedGraphExec, CudaContextHandle, DeviceArenaPlan, DeviceBuf, PinnedHostBuf,
    VerifiedCuFunction, DEVICE_ARENA_DEFAULT_ALIGN,
};
use crate::safetensors::ShardedSafeTensors;

pub(crate) mod align64_snap_1032;
pub(crate) mod bcast_884;
use align64_snap_1032::{Q4Align64SnapGpu, Q4Align64SnapMeta};
pub(crate) mod bevy_scheduler;
pub(crate) mod bounded_kv;
pub(crate) mod cert_head;
pub mod cert_rounding;
pub(crate) mod decode;
pub use crate::blocks::dense_quant_block as dense_quant;
pub(crate) mod gdn_qsa;
pub mod launch_registry;
pub(crate) mod mtp;
pub(crate) mod multiseq;
pub(crate) mod multiseq_park;
pub(crate) mod multiseq_verify;
pub(crate) mod ragged_prefill;
pub(crate) mod slot_masks_897;
pub(crate) use ragged_prefill::*;
pub(crate) mod weaver_tree;
pub use bevy_scheduler::BevyStats;
pub use cert_rounding::{Q4CertRoundingStats, Q4_KV_FLAG_INT_BASE2_MAX};
pub use gdn_qsa::{Q4Recp01CaptureBreakdown, Q4Recp01Fp32Strategy};
pub use multiseq_verify::scan_batch_verify_prefix_1601;
pub use weaver_tree::WeaverTreePlan;
pub(crate) mod prefill;
pub(crate) mod spilled;
pub(crate) mod weights;

use spilled::{load_tier_buf, solve_qwen4_moe_residency, TierBuf};
use weights::{load_bf16_vram, load_dense};

use crate::generated_low_ir::{q4_gdn_wy_fp8_allowed_1336_ir, q4_is_qwen4_35b_dims_1336_ir};
use crate::generated_spec as gs;

pub const Q4_D: usize = gs::Q4_D_1336_SSOT;
pub const Q4_HC_D: usize = gs::Q4_HC_D_1336_SSOT;
pub const Q4_HC_LOW: usize = gs::Q4_HC_LOW_1336_SSOT;
pub const Q4_LAYERS: usize = gs::Q4_LAYERS_1336_SSOT;
pub const AGNES31_LAYERS: usize = gs::AGNES31_LAYERS_SSOT;
pub const AGNES31_GDN_LAYERS: usize = gs::AGNES31_GDN_LAYERS_SSOT;
pub const AGNES31_QSA_LAYERS: usize = gs::AGNES31_QSA_LAYERS_SSOT;
pub const Q4_MAX_LAYERS: usize = gs::AGNES31_MAX_LAYERS_SSOT;
pub const Q4_VOCAB: usize = gs::Q4_VOCAB_1336_SSOT;
pub const Q4_EXP: usize = gs::Q4_EXP_1336_SSOT;
pub const Q4_TOP_K: usize = gs::Q4_TOP_K_1336_SSOT;
pub const Q4_MOE_FF: usize = gs::Q4_MOE_FF_1336_SSOT;
pub const Q4_PLE_SHARDS: usize = gs::Q4_PLE_SHARDS_1336_SSOT;
pub const Q4_PLE_SHARD_ROWS: i64 = gs::Q4_PLE_SHARD_ROWS_1336_SSOT;
pub const Q4_PLE_EOS_ID: i64 = gs::Q4_PLE_EOS_ID_1336_SSOT;

// CUDA sources injected by thin Blueprint adapter (`#1555`).

fn json_obj_get<'a>(
    val: &'a crate::config::JsonVal,
    key: &str,
) -> Option<&'a crate::config::JsonVal> {
    match val {
        crate::config::JsonVal::Object(entries) => {
            entries.iter().find(|(k, _)| k == key).map(|(_, v)| v)
        }
        _ => None,
    }
}

fn json_as_str(val: &crate::config::JsonVal) -> Option<&str> {
    match val {
        crate::config::JsonVal::Str(s) => Some(s.as_str()),
        _ => None,
    }
}

fn json_as_u64(val: &crate::config::JsonVal) -> Option<u64> {
    match val {
        crate::config::JsonVal::Int(i) if *i >= 0 => Some(*i as u64),
        _ => None,
    }
}

fn parse_q4_family_config_fields_1769(dir: &Path) -> Option<(String, u64, u64, u64, u64, u64)> {
    let cfg = std::fs::read_to_string(dir.join("config.json")).ok()?;
    let root = crate::config::parse_json(&cfg).ok()?;
    let text_cfg = json_obj_get(&root, "text_config").unwrap_or(&root);
    let model_type = json_obj_get(&root, "model_type")
        .and_then(json_as_str)
        .or_else(|| json_obj_get(text_cfg, "model_type").and_then(json_as_str))?
        .to_string();
    let get_u64 = |k: &str| {
        json_obj_get(text_cfg, k)
            .and_then(json_as_u64)
            .or_else(|| json_obj_get(&root, k).and_then(json_as_u64))
            .unwrap_or(0)
    };
    let hidden_size = get_u64("hidden_size");
    let num_layers = get_u64("num_hidden_layers");
    let num_experts = get_u64("num_experts");
    let ple_arr = json_obj_get(text_cfg, "ple_layer_ids")
        .or_else(|| json_obj_get(&root, "ple_layer_ids"))
        .and_then(|v| match v {
            crate::config::JsonVal::Array(xs) => Some(xs.as_slice()),
            _ => None,
        });
    let (ple_count, ple_0) = match ple_arr {
        Some(xs) => (
            xs.len() as u64,
            xs.first().and_then(json_as_u64).unwrap_or(0),
        ),
        None => (0, 0),
    };
    Some((
        model_type,
        hidden_size,
        num_layers,
        num_experts,
        ple_count,
        ple_0,
    ))
}

/// Returns `true` when `dir/config.json` structurally describes `Agnes-3.1-Flash`
/// (`model_type = agnes_moe` / `qwen4_exp`, `hidden_size = 2048`, `num_hidden_layers = 48`,
/// `num_experts = 256`, `ple_layer_ids = [2]`; Issue `#1769`).
pub fn is_agnes_31_flash_dir(dir: &Path) -> bool {
    let Some((model_type, hidden_size, num_layers, num_experts, ple_count, ple_0)) =
        parse_q4_family_config_fields_1769(dir)
    else {
        return false;
    };
    let is_agnes_mt = model_type == "agnes_moe" || model_type == "qwen4_exp";
    crate::generated_low_ir::agnes31_exact_config_valid_1769_ir(
        is_agnes_mt,
        hidden_size,
        num_layers,
        num_experts,
        ple_count,
        ple_0,
    ) && crate::generated_low_ir::agnes31_is_flash_dims_ir(
        hidden_size,
        num_layers,
        num_experts,
        ple_0,
    )
}

/// Returns `48` for `Agnes-3.1-Flash` (`agnes_moe` / `qwen4_exp`) or `40` for `Qwen4-35B-A3B`.
pub fn detect_q4_family_num_layers(dir: &Path) -> usize {
    if is_agnes_31_flash_dir(dir) {
        AGNES31_LAYERS
    } else {
        Q4_LAYERS
    }
}

/// Returns `true` when `dir/config.json` structurally describes `Qwen/Qwen4-35B-A3B` (`40` layers) OR
/// `Agnes-3.1-Flash` (`agnes_moe` / `qwen4_exp`, `48` layers sharing the exact GDN+QSA+MoE+PLE architecture).
pub fn is_qwen4_35b_dir(dir: &Path) -> bool {
    if is_agnes_31_flash_dir(dir) {
        return true;
    }
    let Some((model_type, hidden_size, num_layers, num_experts, _, _)) =
        parse_q4_family_config_fields_1769(dir)
    else {
        return false;
    };
    model_type == "qwen4_moe" && q4_is_qwen4_35b_dims_1336_ir(hidden_size, num_layers, num_experts)
}

pub use weights::{compute_canonical_weight_layers_from_slices, LayerTensorSlice};

pub(crate) enum DenseWeight {
    Bf16(DeviceBuf),
    Q8 { data: DeviceBuf, scales: DeviceBuf },
    BlockQuant(dense_quant::BlockQuantGpu),
}

impl DenseWeight {
    pub(crate) fn alias_readonly_shared(&mut self) -> Result<Self, String> {
        match self {
            Self::Bf16(b) => Ok(Self::Bf16(b.alias_readonly_shared()?)),
            Self::Q8 { data, scales } => Ok(Self::Q8 {
                data: data.alias_readonly_shared()?,
                scales: scales.alias_readonly_shared()?,
            }),
            Self::BlockQuant(bq) => Ok(Self::BlockQuant(bq.alias_readonly_shared()?)),
        }
    }
}

pub(crate) struct Q4Kernels {
    pub(crate) _module: CUmodule,
    pub(crate) embed_hc4: VerifiedCuFunction,
    pub(crate) bf16_gemv: VerifiedCuFunction,
    pub(crate) bf16_gemv_small: VerifiedCuFunction,
    pub(crate) q8_gemv: VerifiedCuFunction,
    pub(crate) hc_norm4: VerifiedCuFunction,
    #[allow(dead_code)]
    pub(crate) hc_mix4: VerifiedCuFunction,
    pub(crate) ple_gate_conv: VerifiedCuFunction,
    pub(crate) gdn_decode_step: VerifiedCuFunction,
    pub(crate) gdn_decode_step_sm121: VerifiedCuFunction,
    pub(crate) qsa_norm_rope_kv_write: VerifiedCuFunction,
    pub(crate) qsa_attn_decode: VerifiedCuFunction,
    pub(crate) qsa_attn_decode_nvfp4_tc: VerifiedCuFunction,
    pub(crate) qsa_attn_verify_dense_2q: VerifiedCuFunction,
    pub(crate) qsa_attn_reduce: VerifiedCuFunction,
    pub(crate) qsa_attn_reduce_s32_f32: VerifiedCuFunction,
    pub(crate) qsa_attn_reduce_s32_i8: VerifiedCuFunction,
    pub(crate) lm_head_certified_bf16: VerifiedCuFunction,
    pub(crate) lm_head_certified_q8: VerifiedCuFunction,
    pub(crate) moe_router_top8: VerifiedCuFunction,
    pub(crate) moe_bf16_up_swiglu: VerifiedCuFunction,
    pub(crate) moe_bf16_down_reduce: VerifiedCuFunction,
    pub(crate) moe_fp8_up_swiglu: VerifiedCuFunction,
    pub(crate) moe_fp8_down_reduce: VerifiedCuFunction,
    pub(crate) flist_quant_act: VerifiedCuFunction,
    pub(crate) moe_flist_up_swiglu: VerifiedCuFunction,
    pub(crate) moe_flist_down_reduce: VerifiedCuFunction,
    pub(crate) shared_swiglu: VerifiedCuFunction,
    pub(crate) argmax_vocab: VerifiedCuFunction,
    // Phase 2 (v2.4.2) Batched Blackwell Tensor Core Prefill kernels
    pub(crate) pf_embed_hc4: VerifiedCuFunction,
    pub(crate) pf_bf16_gemm_tc: VerifiedCuFunction,
    pub(crate) pf_q8_gemm_tc: VerifiedCuFunction,
    pub(crate) pf_hc_norm4: VerifiedCuFunction,
    #[allow(dead_code)]
    pub(crate) pf_hc_mix4: VerifiedCuFunction,
    pub(crate) pf_ple_gate_conv: VerifiedCuFunction,
    pub(crate) pf_gdn_conv_norm: VerifiedCuFunction,
    pub(crate) pf_gdn_out_norm: VerifiedCuFunction,
    pub(crate) pf_qsa_norm_rope_kv_write: VerifiedCuFunction,
    pub(crate) pf_qsa_flash_attn: VerifiedCuFunction,
    pub(crate) pf_qsa_flash_attn_2q: VerifiedCuFunction,
    pub(crate) pf_qsa_flash_attn_nvfp4: VerifiedCuFunction,
    pub(crate) pf_moe_router_top8: VerifiedCuFunction,
    pub(crate) pf_shared_swiglu: VerifiedCuFunction,
    pub(crate) pf_moe_group_sort: VerifiedCuFunction,
    pub(crate) pf_moe_sort_hist: VerifiedCuFunction,
    pub(crate) pf_moe_sort_scan: VerifiedCuFunction,
    pub(crate) pf_moe_sort_scatter: VerifiedCuFunction,
    pub(crate) _pf_moe_reduce8_shared: VerifiedCuFunction,
    pub(crate) pf_moe_fp8_up_grouped: VerifiedCuFunction,
    pub(crate) pf_moe_fp8_down_grouped: VerifiedCuFunction,
    pub(crate) pf_moe_bf16_up_swiglu: VerifiedCuFunction,
    pub(crate) pf_moe_bf16_down_reduce: VerifiedCuFunction,
    pub(crate) pf_flist_quant_act: VerifiedCuFunction,
    // Phase 3 (v2.4.3) Multi-Slot C = 1..=4 weight-sharing decode GEMV
    pub(crate) bf16_gemv_c4: VerifiedCuFunction,
    pub(crate) bf16_gemv_small_c4: VerifiedCuFunction,
    pub(crate) q8_gemv_c4: VerifiedCuFunction,
    // Issue #491 (v2.5.1) Decode kernel fusion + 8-col Value-tile GDN verify
    pub(crate) bf16_gemv_small_pair: VerifiedCuFunction,
    pub(crate) shared_gate_up_swiglu: VerifiedCuFunction,
    pub(crate) gdn_verify_8col: VerifiedCuFunction,
    // Phase 4 (v2.5.2) Qwen4 built-in MTP drafter kernels
    pub(crate) mtp_rmsnorm: VerifiedCuFunction,
    pub(crate) mtp_fuse_hc: VerifiedCuFunction,
    pub(crate) mtp_embed_f32: VerifiedCuFunction,
    pub(crate) mtp_proxy_top1_prob: VerifiedCuFunction,
    // Phase 5 (v2.5.3) Native ModelOpt NVFP4 MoE kernels
    pub(crate) moe_nvfp4_up_swiglu: VerifiedCuFunction,
    pub(crate) moe_nvfp4_down_reduce: VerifiedCuFunction,
    pub(crate) moe_nvfp4_up_dual_1664: VerifiedCuFunction,
    pub(crate) moe_nvfp4_down_dual_1664: VerifiedCuFunction,
    pub(crate) reuse_plan: VerifiedCuFunction,
    pub(crate) reuse_pair: VerifiedCuFunction,
    pub(crate) reuse_shared: VerifiedCuFunction,
    pub(crate) down_fix6occ: VerifiedCuFunction,
    pub(crate) down_ordered: VerifiedCuFunction,
    pub(crate) hc_norm4_join: VerifiedCuFunction,
    pub(crate) front_short: VerifiedCuFunction,
    pub(crate) front_gdn: VerifiedCuFunction,
    pub(crate) moe_combine: VerifiedCuFunction,
    pub(crate) share_b1: VerifiedCuFunction,
    pub(crate) share_one: VerifiedCuFunction,
    pub(crate) share_unpack: VerifiedCuFunction,
    pub(crate) share_many: VerifiedCuFunction,
    pub(crate) share_input: VerifiedCuFunction,
    pub(crate) share_output: VerifiedCuFunction,
    pub(crate) moe_up_early: VerifiedCuFunction,
    pub(crate) moe_down_only: VerifiedCuFunction,
    pub(crate) pf_moe_nvfp4_up_grouped: VerifiedCuFunction,
    pub(crate) pf_moe_nvfp4_down_grouped: VerifiedCuFunction,
    // Phase 6 (v2.5.4) Blackwell Hardware Tensor Core Roofline Prefill kernels
    pub(crate) pf_f32_to_bf16_vec: VerifiedCuFunction,
    pub(crate) pf_bf16_gemm_tc_128: VerifiedCuFunction,
    pub(crate) pf_bf16_gemm_tc_128x128: VerifiedCuFunction,
    pub(crate) pf_bf16_small_n: VerifiedCuFunction,
    pub(crate) pf_ple_conv_step2: VerifiedCuFunction,
    pub(crate) pf_ple_conv_commit: VerifiedCuFunction,
    pub(crate) pf_gdn_conv_commit: VerifiedCuFunction,
    pub(crate) pf_quant_act_fp8_blk128: VerifiedCuFunction,
    pub(crate) pf_moe_flist_up_grouped_tc: VerifiedCuFunction,
    pub(crate) pf_moe_flist_up_grouped_tc_2m: VerifiedCuFunction,
    pub(crate) pf_moe_flist_down_grouped_tc: VerifiedCuFunction,
    // QSA Sparse Indexer (`indexer_budget = 2048` / Top-512 4-token blocks <= 100 KiB SMEM)
    pub(crate) qsa_idx_prep_decode: VerifiedCuFunction,
    pub(crate) pf_qsa_idx_prep: VerifiedCuFunction,
    pub(crate) pf_qsa_idx_ring_commit: VerifiedCuFunction,
    pub(crate) qsa_score_blocks_decode: VerifiedCuFunction,
    pub(crate) pf_qsa_score_blocks_tc: VerifiedCuFunction,
    pub(crate) pf_qsa_score_blocks_tc_bm128_1696: VerifiedCuFunction,
    #[allow(dead_code)]
    pub(crate) qsa_select_top512_radix: VerifiedCuFunction,
    /// Issue `#1567` (`QsaInt8ExactSelect1567.lean`): Exact `0-ULP` Two-Pass `INT8-g16` Decode QSA Selector.
    pub(crate) qsa_quant_idx_q8_blocks_1567: VerifiedCuFunction,
    pub(crate) qsa_quant_idx_q8_decode_1567: VerifiedCuFunction,
    pub(crate) qsa_q8_sample_floor_1567: VerifiedCuFunction,
    pub(crate) qsa_q8_scan_filter_1567: VerifiedCuFunction,
    pub(crate) qsa_q8_bracket_rescore_emit_1567: VerifiedCuFunction,
    pub(crate) pf_q8_quant_act: VerifiedCuFunction,
    pub(crate) pf_q8_gemm_tc_128: VerifiedCuFunction,
    pub(crate) pf_gdn_wy_prep_chunk64: VerifiedCuFunction,
    pub(crate) pf_gdn_wy_scan_128cta_b128: VerifiedCuFunction,
    pub(crate) pf_hc_up_mix4_tc: VerifiedCuFunction,
    pub(crate) bf16_gemv_b8: VerifiedCuFunction,
    pub(crate) bf16_gemv_small_b8: VerifiedCuFunction,
    pub(crate) bf16_gemv_small_pair_b8: VerifiedCuFunction,
    pub(crate) shared_gate_up_swiglu_b8: VerifiedCuFunction,
    pub(crate) q8_gemv_b8: VerifiedCuFunction,
    pub(crate) vf_moe_fp8_up_grouped: VerifiedCuFunction,
    pub(crate) vf_moe_fp8_down_grouped: VerifiedCuFunction,
    pub(crate) vf_moe_nvfp4_up_grouped: VerifiedCuFunction,
    pub(crate) vf_moe_nvfp4_down_grouped: VerifiedCuFunction,
    pub(crate) vf_moe_flist_up_grouped: VerifiedCuFunction,
    pub(crate) vf_moe_flist_down_grouped: VerifiedCuFunction,
    pub(crate) vf_moe_reduce8_shared: VerifiedCuFunction,
    pub(crate) vf_moe_reduce8_shared_lut: VerifiedCuFunction,
    pub(crate) vf_qsa_idx_prep: VerifiedCuFunction,
    pub(crate) vf_qsa_idx_ring_commit: VerifiedCuFunction,
    pub(crate) vf_qsa_score_blocks: VerifiedCuFunction,
    pub(crate) hc_up_mix4_b8: VerifiedCuFunction,
    pub(crate) mask_logits_allow_bitset: VerifiedCuFunction,
    pub(crate) cert_head_few_allowed_bf16: VerifiedCuFunction,
    // Phase 8 (v2.8.0 / Issue #510) Layer-Selective Planar Block-128 Quantized Dense/Shared/HC Kernels
    pub(crate) pf_fp8_quant_act: VerifiedCuFunction,
    pub(crate) bq_i8_quant_act_w8: VerifiedCuFunction,
    pub(crate) bq_gemv_b8: VerifiedCuFunction,
    pub(crate) bq_gemv_1r_b8: VerifiedCuFunction,
    pub(crate) bq_gemv_multi4_b1: VerifiedCuFunction,
    pub(crate) bq_gemv_multi4_b8: VerifiedCuFunction,
    pub(crate) bq_gemv_small_b8: VerifiedCuFunction,
    pub(crate) bq_shared_gate_up_swiglu_b8: VerifiedCuFunction,
    pub(crate) bq_hc_down_inj_b8: VerifiedCuFunction,
    pub(crate) bq_hc_up_mix4_b8: VerifiedCuFunction,
    pub(crate) vf_fp8_hc_down_inj_b8: VerifiedCuFunction,
    pub(crate) vf_fp8_hc_up_mix4_b8: VerifiedCuFunction,
    pub(crate) vf_fp8_hc_dn_sm9k: VerifiedCuFunction,
    pub(crate) vf_fp8_hc_up_sm7k: VerifiedCuFunction,
    pub(crate) vf_fp8_hc_low_reduce_quant: VerifiedCuFunction,
    pub(crate) vf_fp8_hc_up_mix4_b64: VerifiedCuFunction,
    pub(crate) vf_bq_gemm_tc_m16: VerifiedCuFunction,
    pub(crate) vf_bq_gemm_multi4_tc_m16: VerifiedCuFunction,
    pub(crate) vf_bq_gemm_multi4_tc_b8: VerifiedCuFunction,
    pub(crate) vf_bq_gemm_multi4_tc_bn32_b8: VerifiedCuFunction,
    pub(crate) rb_conv_qsa_all: VerifiedCuFunction,
    pub(crate) rb_gdn_ssm_all: VerifiedCuFunction,
    pub(crate) gdn_rest_quant_i8_vaxis: VerifiedCuFunction,
    pub(crate) gdn_rest_dequant_i8_vaxis: VerifiedCuFunction,
    pub(crate) vf_ple_gate_conv_batch: VerifiedCuFunction,
    pub(crate) sample_top64_part: VerifiedCuFunction,
    pub(crate) sample_top64_exact: VerifiedCuFunction,
    #[allow(dead_code)]
    pub(crate) pf_bq_gemm_tc_128x128: VerifiedCuFunction,
    pub(crate) pf_bq_gemm_tc_64x128: VerifiedCuFunction,
    pub(crate) pf_hc_up_mix4_bq_tc: VerifiedCuFunction,
    // Phase 9 (v2.9.0 / Issue #516) Native SM120a 2-Term `mxf4nvf4.block_scale` MoE Prefill
    pub(crate) pf_quant_nvfp4_2term: VerifiedCuFunction,
    pub(crate) pf_moe_nvfp4_up_mxf4: VerifiedCuFunction,
    pub(crate) pf_moe_nvfp4_down_mxf4: VerifiedCuFunction,
    #[allow(dead_code)]
    pub(crate) vf_moe_nvfp4_up_mxf4_n8: VerifiedCuFunction,
    #[allow(dead_code)]
    pub(crate) vf_moe_nvfp4_down_mxf4_n8: VerifiedCuFunction,
    // Phase 10 (v2.10.0 / Issue #524) Batched Multi-Slot C = 2..=32 Pointer-Table Decode Kernels
    pub(crate) ms_ple_gate_conv: VerifiedCuFunction,
    pub(crate) ms_gdn_decode_step: VerifiedCuFunction,
    pub(crate) ms_qsa_norm_rope_kv_write: VerifiedCuFunction,
    pub(crate) ms_qsa_idx_prep_decode: VerifiedCuFunction,
    pub(crate) ms_qsa_score_blocks_decode: VerifiedCuFunction,
    pub(crate) ms_qsa_attn_decode: VerifiedCuFunction,
    pub(crate) ms_qsa_attn_decode_nvfp4_tc: VerifiedCuFunction,
    pub(crate) ms_qsa_attn_decode_prefix: VerifiedCuFunction,
    // Phase 11 (v2.11.0 / Issue #522) Native Looped-Qwen4-35B-A3B (`T = 2, 3`) Kernels
    pub(crate) loop_fold_branch: VerifiedCuFunction,
    pub(crate) loop_rmsnorm_entry: VerifiedCuFunction,
    pub(crate) loop_rmsnorm: VerifiedCuFunction,
    pub(crate) loop_lowrank_a: VerifiedCuFunction,
    pub(crate) loop_entry_finalize: VerifiedCuFunction,
    pub(crate) loop_mixer_finalize: VerifiedCuFunction,
    // Phase 12 (v2.12.0 / Issue #530) 28K+ tok/s W8A8 Stream-K + W4A4 NVFP4 + PDL Prefill Suite
    pub(crate) pf_unpack_bq_to_i8: VerifiedCuFunction,
    pub(crate) pf_quant_bf16_to_e4m3: VerifiedCuFunction,
    pub(crate) pf_fp8_streamk_gemm: VerifiedCuFunction,
    pub(crate) pf_w8a8_streamk_gemm: VerifiedCuFunction,
    pub(crate) pf_nvfp4_streamk_gemm: VerifiedCuFunction,
    pub(crate) pf_swiglu_quant_nvfp4_512: VerifiedCuFunction,
    pub(crate) pf_shared_gate_up_swiglu_w8a8: VerifiedCuFunction,
    pub(crate) pf_bf16_inproj_ab_tc: VerifiedCuFunction,
    pub(crate) pf_moe_router_top8_shgate: VerifiedCuFunction,
    pub(crate) pf_hc_norm4_fused_inj: VerifiedCuFunction,
    pub(crate) pf_hc_low_reduce4_quant: VerifiedCuFunction,
    pub(crate) pf_hc_up_mix4_w8a8: VerifiedCuFunction,
    pub(crate) pf_hc_up_mix4_fp8: VerifiedCuFunction,
    pub(crate) pf_quant_nvfp4_1term: VerifiedCuFunction,
    pub(crate) pf_moe_nvfp4_up_w4a4_bm64: VerifiedCuFunction,
    pub(crate) pf_moe_nvfp4_down_w4a4_bm64: VerifiedCuFunction,
    pub(crate) pf_moe_nvfp4_up_w4a4_bm64_dual_1664b: VerifiedCuFunction,
    pub(crate) pf_moe_nvfp4_down_w4a4_bm64_dual_1664b: VerifiedCuFunction,
    pub(crate) pf_qsa_flash_attn_2q_sparse: VerifiedCuFunction,
    pub(crate) pf_qsa_flash_attn_2q_sparse_i8: VerifiedCuFunction,
    pub(crate) pf_qsa_flash_attn_2q_sparse_fp4: VerifiedCuFunction,
    pub(crate) pf_qsa_flash_attn_2q_pdl: VerifiedCuFunction,
    pub(crate) pf_qsa_select_top512_fast: VerifiedCuFunction,
    pub(crate) pf_qsa_select_top512_cluster_8: Option<VerifiedCuFunction>,
    pub(crate) pf_qsa_select_top512_cluster_4: Option<VerifiedCuFunction>,
    pub(crate) pf_qsa_select_top512_cluster_2: Option<VerifiedCuFunction>,
    /// Cached `(cap8, cap4, cap2)` max concurrent active clusters (`#1209`).
    pub(crate) qsa_cluster_caps: (u32, u32, u32),
    pub(crate) pf_gdn_wy_prep_vconv_chunk64: VerifiedCuFunction,
    pub(crate) pf_gdn_wy_scan_128cta_chunk64: VerifiedCuFunction,
    pub(crate) pf_gdn_wy_prep_vconv_chunk64_fp8: VerifiedCuFunction,
    pub(crate) pf_gdn_wy_scan_128cta_chunk64_fp8: VerifiedCuFunction,
    pub(crate) pf_gdn_out_norm_vec: VerifiedCuFunction,
    // Phase 13 (Issue #531): Multi-Slot Wide-Batch Speculative Verify & Commit (`C=2..32, B<=256`)
    pub(crate) ms_ple_gate_conv_verify: VerifiedCuFunction,
    pub(crate) ms_ple_gate_conv_commit: VerifiedCuFunction,
    pub(crate) ms_gdn_conv_norm_verify: VerifiedCuFunction,
    pub(crate) ms_gdn_verify_8col: VerifiedCuFunction,
    pub(crate) ms_gdn_conv_commit_all: VerifiedCuFunction,
    pub(crate) ms_gdn_ssm_commit_all: VerifiedCuFunction,
    pub(crate) ms_gdn_ssm_commit_all_persist: VerifiedCuFunction,
    pub(crate) ms_qsa_norm_rope_kv_write_m: VerifiedCuFunction,
    pub(crate) ms_qsa_attn_decode_m: VerifiedCuFunction,
    pub(crate) ms_qsa_attn_decode_m_nvfp4_tc: VerifiedCuFunction,
    pub(crate) ms_qsa_attn_decode_m_prefix: VerifiedCuFunction,
    pub(crate) ms_qsa_attn_decode_m_nvfp4_tc_prefix: VerifiedCuFunction,
    pub(crate) ms_qsa_attn_i8_fused_f32: VerifiedCuFunction,
    pub(crate) ms_qsa_attn_i8_fused_i8: VerifiedCuFunction,
    pub(crate) ms_qsa_attn_verify_dense_2q: VerifiedCuFunction,
    pub(crate) ms_qsa_attn_verify_dense_4q_prefix: VerifiedCuFunction,
    pub(crate) ms_qsa_idx_prep_m: VerifiedCuFunction,
    pub(crate) ms_qsa_idx_ring_commit_all: VerifiedCuFunction,
    pub(crate) ms_qsa_score_blocks_m: VerifiedCuFunction,
    pub(crate) ms_qsa_score_blocks_prefix_m: VerifiedCuFunction,
    // Phase 14 (Issue #755): Ragged Multi-Slot (`C = 2..32`) Batched Prefill & Vectorized WY GDN
    pub(crate) ms_gdn_conv_norm_ragged: VerifiedCuFunction,
    pub(crate) ms_gdn_conv_commit_ragged: VerifiedCuFunction,
    pub(crate) ms_ragged_gather_tail: VerifiedCuFunction,
    pub(crate) ms_gdn_wy_ragged_prep: VerifiedCuFunction,
    pub(crate) ms_gdn_wy_ragged_rec: VerifiedCuFunction,
    pub(crate) ms_gdn_wy_ragged_prep_fp8: VerifiedCuFunction,
    pub(crate) ms_gdn_wy_ragged_rec_fp8: VerifiedCuFunction,
    // Issue #884: Fused Shared-Prefill Recurrent State Broadcast (`0 B` extra VRAM)
    pub(crate) ms_bcast_small_regions_884: VerifiedCuFunction,
    pub(crate) ms_bcast_ssm_regions_884: VerifiedCuFunction,
}

unsafe impl Send for Q4Kernels {}
unsafe impl Send for Qwen4GpuEngine {}

impl Q4Kernels {
    pub(crate) fn compile_from_src(
        ctx: &Arc<CudaContextHandle>,
        src: &str,
    ) -> Result<Self, String> {
        let img = compile_cuda_to_ptx_nvrtc(src, "compute_120")?;
        let mut module: CUmodule = core::ptr::null_mut();
        unsafe {
            check_cu(
                (ctx.api.cuModuleLoadData)(&mut module, img.as_ptr().cast()),
                "cuModuleLoadData(qwen4_sm120)",
            )?;
        }
        let load = |name: &'static str| -> Result<VerifiedCuFunction, String> {
            let decl = launch_registry::lookup_qwen4_kernel_decl(name).ok_or_else(|| {
                format!("unregistered Qwen4 kernel launch declaration for `{name}` (#1040)")
            })?;
            let c = CString::new(name).unwrap();
            let mut f: CUfunction = core::ptr::null_mut();
            unsafe {
                check_cu(
                    (ctx.api.cuModuleGetFunction)(&mut f, module, c.as_ptr()),
                    name,
                )?;
            }
            Ok(VerifiedCuFunction { func: f, decl })
        };
        Ok(Self {
            _module: module,
            embed_hc4: load("q4_embed_hc4")?,
            bf16_gemv: load("q4_bf16_gemv")?,
            bf16_gemv_small: load("q4_bf16_gemv_small")?,
            q8_gemv: load("q4_q8_gemv")?,
            hc_norm4: load("q4_hc_norm4")?,
            hc_mix4: load("q4_hc_mix4")?,
            ple_gate_conv: load("q4_ple_gate_conv")?,
            gdn_decode_step: load("q4_gdn_decode_step")?,
            gdn_decode_step_sm121: load("q4_gdn_decode_step_sm121")?,
            qsa_norm_rope_kv_write: load("q4_qsa_norm_rope_kv_write")?,
            qsa_attn_decode: load("q4_qsa_attn_decode")?,
            qsa_attn_decode_nvfp4_tc: load("q4_qsa_attn_decode_nvfp4_tc")?,
            qsa_attn_verify_dense_2q: load("q4_qsa_attn_verify_dense_2q")?,
            qsa_attn_reduce: load("q4_qsa_attn_reduce")?,
            qsa_attn_reduce_s32_f32: load("q4_qsa_attn_reduce_s32_f32")?,
            qsa_attn_reduce_s32_i8: load("q4_qsa_attn_reduce_s32_i8")?,
            lm_head_certified_bf16: load("q4_lm_head_certified_bf16")?,
            lm_head_certified_q8: load("q4_lm_head_certified_q8")?,
            moe_router_top8: load("q4_moe_router_top8")?,
            moe_bf16_up_swiglu: load("q4_moe_bf16_up_swiglu")?,
            moe_bf16_down_reduce: load("q4_moe_bf16_down_reduce")?,
            moe_fp8_up_swiglu: load("q4_moe_fp8_up_swiglu")?,
            moe_fp8_down_reduce: load("q4_moe_fp8_down_reduce")?,
            flist_quant_act: load("q4_flist_quant_act_fwht128")?,
            moe_flist_up_swiglu: load("q4_moe_flist_up_swiglu")?,
            moe_flist_down_reduce: load("q4_moe_flist_down_reduce")?,
            shared_swiglu: load("q4_shared_swiglu")?,
            argmax_vocab: load("q4_argmax_vocab")?,
            pf_embed_hc4: load("q4_pf_embed_hc4")?,
            pf_bf16_gemm_tc: load("q4_pf_bf16_gemm_tc")?,
            pf_q8_gemm_tc: load("q4_pf_q8_gemm_tc")?,
            pf_hc_norm4: load("q4_pf_hc_norm4")?,
            pf_hc_mix4: load("q4_pf_hc_mix4")?,
            pf_ple_gate_conv: load("q4_pf_ple_gate_conv")?,
            pf_gdn_conv_norm: load("q4_pf_gdn_conv_norm")?,
            pf_gdn_out_norm: load("q4_pf_gdn_out_norm")?,
            pf_qsa_norm_rope_kv_write: load("q4_pf_qsa_norm_rope_kv_write")?,
            pf_qsa_flash_attn: load("q4_pf_qsa_flash_attn")?,
            pf_qsa_flash_attn_2q: {
                let f = load("q4_pf_qsa_flash_attn_2q")?;
                unsafe {
                    let _ = (ctx.api.cuFuncSetAttribute)(f.func, 9, 100);
                }
                f
            },
            pf_qsa_flash_attn_nvfp4: load("q4_pf_qsa_flash_attn_nvfp4")?,
            pf_moe_router_top8: load("q4_pf_moe_router_top8")?,
            pf_shared_swiglu: load("q4_pf_shared_swiglu")?,
            pf_moe_group_sort: load("q4_pf_moe_group_sort")?,
            pf_moe_sort_hist: load("q4_pf_moe_sort_hist")?,
            pf_moe_sort_scan: load("q4_pf_moe_sort_scan")?,
            pf_moe_sort_scatter: load("q4_pf_moe_sort_scatter")?,
            _pf_moe_reduce8_shared: load("q4_pf_moe_reduce8_shared")?,
            pf_moe_fp8_up_grouped: load("q4_pf_moe_fp8_up_grouped")?,
            pf_moe_fp8_down_grouped: load("q4_pf_moe_fp8_down_grouped")?,
            pf_moe_bf16_up_swiglu: load("q4_pf_moe_bf16_up_swiglu")?,
            pf_moe_bf16_down_reduce: load("q4_pf_moe_bf16_down_reduce")?,
            pf_flist_quant_act: load("q4_pf_flist_quant_act_fwht128")?,
            bf16_gemv_c4: load("q4_bf16_gemv_c4")?,
            bf16_gemv_small_c4: load("q4_bf16_gemv_small_c4")?,
            q8_gemv_c4: load("q4_q8_gemv_c4")?,
            bf16_gemv_small_pair: load("q4_bf16_gemv_small_pair")?,
            shared_gate_up_swiglu: load("q4_shared_gate_up_swiglu")?,
            gdn_verify_8col: load("q4_gdn_verify_8col")?,
            mtp_rmsnorm: load("q4_mtp_rmsnorm")?,
            mtp_fuse_hc: load("q4_mtp_fuse_hc")?,
            mtp_embed_f32: load("q4_mtp_embed_f32")?,
            mtp_proxy_top1_prob: load("q4_mtp_proxy_top1_prob")?,
            moe_nvfp4_up_swiglu: load("q4_moe_nvfp4_up_swiglu")?,
            moe_nvfp4_down_reduce: load("q4_moe_nvfp4_down_reduce")?,
            moe_nvfp4_up_dual_1664: load("q4_moe_nvfp4_up_dual_1664")?,
            moe_nvfp4_down_dual_1664: load("q4_moe_nvfp4_down_dual_1664")?,
            reuse_plan: load("q4_reuse_plan")?,
            reuse_pair: load("q4_reuse_pair")?,
            reuse_shared: load("q4_reuse_shared")?,
            down_fix6occ: load("q4_down_fix6occ")?,
            down_ordered: load("q4_down_ordered")?,
            hc_norm4_join: load("q4_hc_norm4_join")?,
            front_short: load("q4_front_short")?,
            front_gdn: load("q4_front_gdn")?,
            moe_combine: load("q4_moe_combine")?,
            share_b1: load("q4_share_b1")?,
            share_one: load("q4_share_one")?,
            share_unpack: load("q4_share_unpack")?,
            share_many: load("q4_share_many")?,
            share_input: load("q4_share_input")?,
            share_output: load("q4_share_output")?,
            moe_up_early: load("q4_moe_up_early")?,
            moe_down_only: load("q4_moe_down_only")?,
            pf_moe_nvfp4_up_grouped: {
                let f = load("q4_pf_moe_nvfp4_up_grouped")?;
                unsafe {
                    let _ = (ctx.api.cuFuncSetAttribute)(f.func, 9, 100);
                }
                f
            },
            pf_moe_nvfp4_down_grouped: load("q4_pf_moe_nvfp4_down_grouped")?,
            pf_f32_to_bf16_vec: load("q4_pf_f32_to_bf16_vec")?,
            pf_bf16_gemm_tc_128: load("q4_pf_bf16_gemm_tc_128")?,
            pf_bf16_gemm_tc_128x128: {
                let f = load("q4_pf_bf16_gemm_tc_128x128")?;
                unsafe {
                    let _ = (ctx.api.cuFuncSetAttribute)(f.func, 9, 100);
                }
                f
            },
            pf_bf16_small_n: load("q4_pf_bf16_small_n")?,
            pf_ple_conv_step2: load("q4_pf_ple_conv_step2")?,
            pf_ple_conv_commit: load("q4_pf_ple_conv_commit")?,
            pf_gdn_conv_commit: load("q4_pf_gdn_conv_commit")?,
            pf_quant_act_fp8_blk128: load("q4_pf_quant_act_fp8_blk128")?,
            pf_moe_flist_up_grouped_tc: load("q4_pf_moe_flist_up_grouped_tc")?,
            pf_moe_flist_up_grouped_tc_2m: load("q4_pf_moe_flist_up_grouped_tc_2m")?,
            pf_moe_flist_down_grouped_tc: load("q4_pf_moe_flist_down_grouped_tc")?,
            qsa_idx_prep_decode: load("q4_qsa_idx_prep_decode")?,
            pf_qsa_idx_prep: load("q4_pf_qsa_idx_prep")?,
            pf_qsa_idx_ring_commit: load("q4_pf_qsa_idx_ring_commit")?,
            qsa_score_blocks_decode: load("q4_qsa_score_blocks_decode")?,
            pf_qsa_score_blocks_tc: load("q4_pf_qsa_score_blocks_tc")?,
            pf_qsa_score_blocks_tc_bm128_1696: load("q4_pf_qsa_score_blocks_tc_bm128_1696")?,
            qsa_select_top512_radix: {
                let f = load("q4_qsa_select_top512_radix")?;
                unsafe {
                    let _ = (ctx.api.cuFuncSetAttribute)(f.func, 8, 40_960);
                }
                f
            },
            qsa_quant_idx_q8_blocks_1567: load("q4_qsa_quant_idx_q8_blocks_1567")?,
            qsa_quant_idx_q8_decode_1567: load("q4_qsa_quant_idx_q8_decode_1567")?,
            qsa_q8_sample_floor_1567: load("q4_qsa_q8_sample_floor_1567")?,
            qsa_q8_scan_filter_1567: load("q4_qsa_q8_scan_filter_1567")?,
            qsa_q8_bracket_rescore_emit_1567: load("q4_qsa_q8_bracket_rescore_emit_1567")?,
            pf_q8_quant_act: load("q4_pf_q8_quant_act")?,
            pf_q8_gemm_tc_128: load("q4_pf_q8_gemm_tc_128")?,
            pf_gdn_wy_prep_chunk64: load("q4_pf_gdn_wy_prep_chunk64")?,
            pf_gdn_wy_scan_128cta_b128: load("q4_pf_gdn_wy_scan_128cta_b128")?,
            pf_hc_up_mix4_tc: load("q4_pf_hc_up_mix4_tc")?,
            bf16_gemv_b8: load("q4_bf16_gemv_b8")?,
            bf16_gemv_small_b8: load("q4_bf16_gemv_small_b8")?,
            bf16_gemv_small_pair_b8: load("q4_bf16_gemv_small_pair_b8")?,
            shared_gate_up_swiglu_b8: load("q4_shared_gate_up_swiglu_b8")?,
            q8_gemv_b8: load("q4_q8_gemv_b8")?,
            vf_moe_fp8_up_grouped: load("q4_vf_moe_fp8_up_grouped")?,
            vf_moe_fp8_down_grouped: load("q4_vf_moe_fp8_down_grouped")?,
            vf_moe_nvfp4_up_grouped: load("q4_vf_moe_nvfp4_up_grouped")?,
            vf_moe_nvfp4_down_grouped: load("q4_vf_moe_nvfp4_down_grouped")?,
            vf_moe_flist_up_grouped: load("q4_vf_moe_flist_up_grouped")?,
            vf_moe_flist_down_grouped: load("q4_vf_moe_flist_down_grouped")?,
            vf_moe_reduce8_shared: load("q4_vf_moe_reduce8_shared")?,
            vf_moe_reduce8_shared_lut: load("q4_vf_moe_reduce8_shared_lut")?,
            vf_qsa_idx_prep: load("q4_vf_qsa_idx_prep")?,
            vf_qsa_idx_ring_commit: load("q4_vf_qsa_idx_ring_commit")?,
            vf_qsa_score_blocks: load("q4_vf_qsa_score_blocks")?,
            hc_up_mix4_b8: load("q4_hc_up_mix4_b8")?,
            mask_logits_allow_bitset: load("q4_mask_logits_allow_bitset")?,
            cert_head_few_allowed_bf16: load("q4_cert_head_few_allowed_bf16")?,
            pf_fp8_quant_act: load("q4_pf_fp8_quant_act")?,
            bq_i8_quant_act_w8: load("q4_bq_i8_quant_act_w8")?,
            bq_gemv_b8: load("q4_bq_gemv_b8")?,
            bq_gemv_1r_b8: load("q4_bq_gemv_1r_b8")?,
            bq_gemv_multi4_b1: load("q4_bq_gemv_multi4_b1")?,
            bq_gemv_multi4_b8: load("q4_bq_gemv_multi4_b8")?,
            bq_gemv_small_b8: load("q4_bq_gemv_small_b8")?,
            bq_shared_gate_up_swiglu_b8: load("q4_bq_shared_gate_up_swiglu_b8")?,
            bq_hc_down_inj_b8: load("q4_bq_hc_down_inj_b8")?,
            bq_hc_up_mix4_b8: load("q4_bq_hc_up_mix4_b8")?,
            vf_fp8_hc_down_inj_b8: load("q4_vf_fp8_hc_down_inj_b8")?,
            vf_fp8_hc_up_mix4_b8: load("q4_vf_fp8_hc_up_mix4_b8")?,
            vf_fp8_hc_dn_sm9k: load("q4_vf_fp8_hc_down_inj_sm9k_b8")?,
            vf_fp8_hc_up_sm7k: load("q4_vf_fp8_hc_up_mix4_sm7k_b8")?,
            vf_fp8_hc_low_reduce_quant: load("q4_vf_fp8_hc_low_reduce_quant")?,
            vf_fp8_hc_up_mix4_b64: load("q4_vf_fp8_hc_up_mix4_b64")?,
            vf_bq_gemm_tc_m16: load("q4_vf_bq_gemm_tc_m16")?,
            vf_bq_gemm_multi4_tc_m16: load("q4_vf_bq_gemm_multi4_tc_m16")?,
            vf_bq_gemm_multi4_tc_b8: load("q4_vf_bq_gemm_multi4_tc_b8")?,
            vf_bq_gemm_multi4_tc_bn32_b8: load("q4_vf_bq_gemm_multi4_tc_bn32_b8")?,
            rb_conv_qsa_all: load("q4_rb_conv_qsa_all")?,
            rb_gdn_ssm_all: load("q4_rb_gdn_ssm_all")?,
            gdn_rest_quant_i8_vaxis: load("q4_gdn_rest_quant_i8_vaxis")?,
            gdn_rest_dequant_i8_vaxis: load("q4_gdn_rest_dequant_i8_vaxis")?,
            vf_ple_gate_conv_batch: load("q4_vf_ple_gate_conv_batch")?,
            sample_top64_part: load("q4_sample_top64_part")?,
            sample_top64_exact: load("q4_sample_top64_exact")?,
            pf_bq_gemm_tc_128x128: {
                let f = load("q4_pf_bq_gemm_tc_128x128")?;
                unsafe {
                    let _ = (ctx.api.cuFuncSetAttribute)(f.func, 9, 100);
                }
                f
            },
            pf_bq_gemm_tc_64x128: load("q4_pf_bq_gemm_tc_64x128")?,
            pf_hc_up_mix4_bq_tc: load("q4_pf_hc_up_mix4_bq_tc")?,
            pf_quant_nvfp4_2term: load("q4_pf_quant_nvfp4_2term")?,
            pf_moe_nvfp4_up_mxf4: load("q4_pf_moe_nvfp4_up_mxf4")?,
            pf_moe_nvfp4_down_mxf4: load("q4_pf_moe_nvfp4_down_mxf4")?,
            vf_moe_nvfp4_up_mxf4_n8: load("q4_vf_moe_nvfp4_up_mxf4_n8")?,
            vf_moe_nvfp4_down_mxf4_n8: load("q4_vf_moe_nvfp4_down_mxf4_n8")?,
            ms_ple_gate_conv: load("q4_ms_ple_gate_conv")?,
            ms_gdn_decode_step: load("q4_ms_gdn_decode_step")?,
            ms_qsa_norm_rope_kv_write: load("q4_ms_qsa_norm_rope_kv_write")?,
            ms_qsa_idx_prep_decode: load("q4_ms_qsa_idx_prep_decode")?,
            ms_qsa_score_blocks_decode: load("q4_ms_qsa_score_blocks_decode")?,
            ms_qsa_attn_decode: load("q4_ms_qsa_attn_decode")?,
            ms_qsa_attn_decode_nvfp4_tc: load("q4_ms_qsa_attn_decode_nvfp4_tc")?,
            ms_qsa_attn_decode_prefix: load("q4_ms_qsa_attn_decode_prefix")?,
            loop_fold_branch: load("q4_loop_fold_branch_f32")?,
            loop_rmsnorm_entry: load("q4_loop_grouped_rmsnorm_entry_f32")?,
            loop_rmsnorm: load("q4_loop_grouped_rmsnorm_f32")?,
            loop_lowrank_a: load("q4_loop_lowrank_a_f32")?,
            loop_entry_finalize: load("q4_loop_entry_finalize_f32")?,
            loop_mixer_finalize: load("q4_loop_mixer_finalize_f32")?,
            pf_unpack_bq_to_i8: load("q4_pf_unpack_bq_to_i8")?,
            pf_quant_bf16_to_e4m3: load("q4_pf_quant_bf16_to_e4m3")?,
            pf_fp8_streamk_gemm: {
                let f = load("q4_pf_fp8_streamk_gemm")?;
                unsafe {
                    let _ = (ctx.api.cuFuncSetAttribute)(f.func, 8, 67_584);
                }
                f
            },
            pf_w8a8_streamk_gemm: {
                let f = load("q4_pf_w8a8_streamk_gemm")?;
                unsafe {
                    let _ = (ctx.api.cuFuncSetAttribute)(f.func, 8, 67_584);
                }
                f
            },
            pf_nvfp4_streamk_gemm: {
                let f = load("q4_pf_nvfp4_streamk_gemm")?;
                unsafe {
                    let _ = (ctx.api.cuFuncSetAttribute)(f.func, 8, 55_296);
                }
                f
            },
            pf_swiglu_quant_nvfp4_512: load("q4_pf_swiglu_quant_nvfp4_512")?,
            pf_shared_gate_up_swiglu_w8a8: {
                let f = load("q4_pf_shared_gate_up_swiglu_w8a8")?;
                unsafe {
                    let _ = (ctx.api.cuFuncSetAttribute)(f.func, 8, 51_712);
                }
                f
            },
            pf_bf16_inproj_ab_tc: load("q4_pf_bf16_inproj_ab_tc")?,
            pf_moe_router_top8_shgate: load("q4_pf_moe_router_top8_shgate")?,
            pf_hc_norm4_fused_inj: load("q4_pf_hc_norm4_fused_inj")?,
            pf_hc_low_reduce4_quant: load("q4_pf_hc_low_reduce4_quant")?,
            pf_hc_up_mix4_w8a8: {
                let f = load("q4_pf_hc_up_mix4_w8a8")?;
                unsafe {
                    let _ = (ctx.api.cuFuncSetAttribute)(f.func, 9, 100);
                }
                f
            },
            pf_hc_up_mix4_fp8: {
                let f = load("q4_pf_hc_up_mix4_fp8")?;
                unsafe {
                    let _ = (ctx.api.cuFuncSetAttribute)(f.func, 9, 100);
                }
                f
            },
            pf_quant_nvfp4_1term: load("q4_pf_quant_nvfp4_1term")?,
            pf_moe_nvfp4_up_w4a4_bm64: {
                let f = load("q4_pf_moe_nvfp4_up_w4a4_bm64")?;
                unsafe {
                    let _ = (ctx.api.cuFuncSetAttribute)(f.func, 8, 55_296);
                }
                f
            },
            pf_moe_nvfp4_down_w4a4_bm64: {
                let f = load("q4_pf_moe_nvfp4_down_w4a4_bm64")?;
                unsafe {
                    let _ = (ctx.api.cuFuncSetAttribute)(f.func, 9, 100);
                }
                f
            },
            pf_moe_nvfp4_up_w4a4_bm64_dual_1664b: {
                let f = load("q4_pf_moe_nvfp4_up_w4a4_bm64_dual_1664b")?;
                unsafe {
                    let _ = (ctx.api.cuFuncSetAttribute)(f.func, 8, 55_296);
                }
                f
            },
            pf_moe_nvfp4_down_w4a4_bm64_dual_1664b: {
                let f = load("q4_pf_moe_nvfp4_down_w4a4_bm64_dual_1664b")?;
                unsafe {
                    let _ = (ctx.api.cuFuncSetAttribute)(f.func, 9, 100);
                }
                f
            },
            pf_qsa_flash_attn_2q_sparse: {
                let f = load("q4_pf_qsa_flash_attn_2q_sparse")?;
                unsafe {
                    let _ = (ctx.api.cuFuncSetAttribute)(f.func, 9, 100);
                }
                f
            },
            pf_qsa_flash_attn_2q_sparse_i8: {
                let f = load("q4_pf_qsa_flash_attn_2q_sparse_i8")?;
                unsafe {
                    let _ = (ctx.api.cuFuncSetAttribute)(f.func, 9, 100);
                }
                f
            },
            pf_qsa_flash_attn_2q_sparse_fp4: {
                let f = load("q4_pf_qsa_flash_attn_2q_sparse_fp4")?;
                unsafe {
                    let _ = (ctx.api.cuFuncSetAttribute)(f.func, 9, 65);
                }
                f
            },
            pf_qsa_flash_attn_2q_pdl: {
                let f = load("q4_pf_qsa_flash_attn_2q_pdl")?;
                unsafe {
                    let _ = (ctx.api.cuFuncSetAttribute)(f.func, 9, 100);
                }
                f
            },
            pf_qsa_select_top512_fast: load("q4_pf_qsa_select_top512_fast")?,
            pf_qsa_select_top512_cluster_8: load("q4_pf_qsa_select_top512_cluster_8").ok(),
            pf_qsa_select_top512_cluster_4: load("q4_pf_qsa_select_top512_cluster_4").ok(),
            pf_qsa_select_top512_cluster_2: load("q4_pf_qsa_select_top512_cluster_2").ok(),
            qsa_cluster_caps: {
                let c8 = load("q4_pf_qsa_select_top512_cluster_8")
                    .ok()
                    .map_or(0, |f| ctx.max_active_clusters(f.func, 8, 256, 0));
                let c4 = load("q4_pf_qsa_select_top512_cluster_4")
                    .ok()
                    .map_or(0, |f| ctx.max_active_clusters(f.func, 4, 256, 0));
                let c2 = load("q4_pf_qsa_select_top512_cluster_2")
                    .ok()
                    .map_or(0, |f| ctx.max_active_clusters(f.func, 2, 256, 0));
                (c8, c4, c2)
            },
            pf_gdn_wy_prep_vconv_chunk64: {
                let f = load("q4_pf_gdn_wy_prep_vconv_chunk64")?;
                unsafe {
                    let _ = (ctx.api.cuFuncSetAttribute)(f.func, 9, 100);
                }
                f
            },
            pf_gdn_wy_prep_vconv_chunk64_fp8: {
                let f = load("q4_pf_gdn_wy_prep_vconv_chunk64_fp8")?;
                unsafe {
                    let _ = (ctx.api.cuFuncSetAttribute)(f.func, 9, 100);
                }
                f
            },
            pf_gdn_wy_scan_128cta_chunk64_fp8: load("q4_pf_gdn_wy_scan_128cta_chunk64_fp8")?,
            pf_gdn_wy_scan_128cta_chunk64: load("q4_pf_gdn_wy_scan_128cta_chunk64")?,
            pf_gdn_out_norm_vec: load("q4_pf_gdn_out_norm_vec")?,
            ms_ple_gate_conv_verify: load("q4_ms_ple_gate_conv_verify")?,
            ms_ple_gate_conv_commit: load("q4_ms_ple_gate_conv_commit")?,
            ms_gdn_conv_norm_verify: load("q4_ms_gdn_conv_norm_verify")?,
            ms_gdn_verify_8col: load("q4_ms_gdn_verify_8col")?,
            ms_gdn_conv_commit_all: load("q4_ms_gdn_conv_commit_all")?,
            ms_gdn_ssm_commit_all: load("q4_ms_gdn_ssm_commit_all")?,
            ms_gdn_ssm_commit_all_persist: load("q4_ms_gdn_ssm_commit_all_persist")?,
            ms_qsa_norm_rope_kv_write_m: load("q4_ms_qsa_norm_rope_kv_write_m")?,
            ms_qsa_attn_decode_m: load("q4_ms_qsa_attn_decode_m")?,
            ms_qsa_attn_decode_m_nvfp4_tc: load("q4_ms_qsa_attn_decode_m_nvfp4_tc")?,
            ms_qsa_attn_decode_m_prefix: load("q4_ms_qsa_attn_decode_m_prefix")?,
            ms_qsa_attn_decode_m_nvfp4_tc_prefix: load("q4_ms_qsa_attn_decode_m_nvfp4_tc_prefix")?,
            ms_qsa_attn_i8_fused_f32: load("q4_ms_qsa_attn_i8_fused_f32")?,
            ms_qsa_attn_i8_fused_i8: load("q4_ms_qsa_attn_i8_fused_i8")?,
            ms_qsa_attn_verify_dense_2q: load("q4_ms_qsa_attn_verify_dense_2q")?,
            ms_qsa_attn_verify_dense_4q_prefix: load("q4_ms_qsa_attn_verify_dense_4q_prefix")?,
            ms_qsa_idx_prep_m: load("q4_ms_qsa_idx_prep_m")?,
            ms_qsa_idx_ring_commit_all: load("q4_ms_qsa_idx_ring_commit_all")?,
            ms_qsa_score_blocks_m: load("q4_ms_qsa_score_blocks_m")?,
            ms_qsa_score_blocks_prefix_m: load("q4_ms_qsa_score_blocks_prefix_m")?,
            ms_gdn_conv_norm_ragged: load("q4_ms_gdn_conv_norm_ragged")?,
            ms_gdn_conv_commit_ragged: load("q4_ms_gdn_conv_commit_ragged")?,
            ms_ragged_gather_tail: load("q4_ms_ragged_gather_tail")?,
            ms_gdn_wy_ragged_prep: {
                let f = load("q4_ms_gdn_wy_ragged_prep")?;
                unsafe {
                    let _ = (ctx.api.cuFuncSetAttribute)(f.func, 9, 100);
                }
                f
            },
            ms_gdn_wy_ragged_rec: load("q4_ms_gdn_wy_ragged_rec")?,
            ms_gdn_wy_ragged_prep_fp8: {
                let f = load("q4_ms_gdn_wy_ragged_prep_fp8")?;
                unsafe {
                    let _ = (ctx.api.cuFuncSetAttribute)(f.func, 9, 100);
                }
                f
            },
            ms_gdn_wy_ragged_rec_fp8: load("q4_ms_gdn_wy_ragged_rec_fp8")?,
            ms_bcast_small_regions_884: load("q4_ms_bcast_small_regions_884")?,
            ms_bcast_ssm_regions_884: load("q4_ms_bcast_ssm_regions_884")?,
        })
    }
}

pub(crate) struct HyperConnGpu {
    pub(crate) hc_norm: DeviceBuf,           // BF16 [8192]
    pub(crate) mix_down: DenseWeight,        // [256, 8192]
    pub(crate) mix_up: DenseWeight,          // [8192, 256]
    pub(crate) block_inj: Option<DeviceBuf>, // BF16 [4, 8192]
}

impl HyperConnGpu {
    pub(crate) fn alias_readonly_shared(&mut self) -> Result<Self, String> {
        let block_inj = match self.block_inj.as_mut() {
            Some(b) => Some(b.alias_readonly_shared()?),
            None => None,
        };
        Ok(Self {
            hc_norm: self.hc_norm.alias_readonly_shared()?,
            mix_down: self.mix_down.alias_readonly_shared()?,
            mix_up: self.mix_up.alias_readonly_shared()?,
            block_inj,
        })
    }
}

pub(crate) struct PleGpu {
    pub(crate) key_proj: DeviceBuf,   // BF16 [8192, 2048]
    pub(crate) value_proj: DeviceBuf, // BF16 [2048, 2048]
    pub(crate) norm_key: DeviceBuf,   // BF16 [8192]
    pub(crate) norm_query: DeviceBuf, // BF16 [8192]
    pub(crate) norm_conv: DeviceBuf,  // BF16 [8192]
    pub(crate) conv_w: DeviceBuf,     // BF16 [8192, 4]
    pub(crate) conv_hist4: DeviceBuf, // F32 [4, 8192]
    pub(crate) multipliers: [i64; 3],
    pub(crate) head_sizes: [i64; 16],
    pub(crate) head_offsets: [i64; 16],
    pub(crate) shard_keys: Vec<String>,
    pub(crate) fp8_lut: [f32; 256],
    pub(crate) ssd_store: Option<crate::engram_ssd::EngramSsdStore>,
    pub(crate) quant_table: Option<crate::ple_quant::PleQuantTable>,
}

impl PleGpu {
    /// Reads one 128-dim Engram (PLE) row into `dst[..128]` (`0-ULP` bit-exact across
    /// RAM `mmap` and `--engram-ssd` `O_DIRECT`, or 4-bit `Q4_0`/`IQ4_NL` when `--ple-quant` is set).
    pub(crate) fn read_row_f32(
        &self,
        sharded: &ShardedSafeTensors,
        shard_idx: usize,
        row_idx: usize,
        dst: &mut [f32],
    ) -> Result<(), String> {
        if let Some(qt) = self.quant_table.as_ref() {
            return qt.read_row_f32(shard_idx, row_idx, dst);
        }
        if let Some(store) = self.ssd_store.as_ref() {
            let mut raw = [0u8; 256];
            let rb = store.row_bytes();
            store.read_row_bytes(shard_idx, row_idx, &mut raw[..rb])?;
            if store.is_fp8(shard_idx) {
                for j in 0..128 {
                    dst[j] = self.fp8_lut[raw[j] as usize];
                }
            } else {
                for j in 0..128 {
                    let u = u16::from_le_bytes([raw[j * 2], raw[j * 2 + 1]]);
                    dst[j] = f32::from_bits((u as u32) << 16);
                }
            }
            return Ok(());
        }
        let key = &self.shard_keys[shard_idx];
        let tv = sharded.get(key).ok_or_else(|| format!("missing {key}"))?;
        if tv.dtype == "F8_E4M3" {
            let row_u8 = &tv.data[row_idx * 128..(row_idx + 1) * 128];
            for j in 0..128 {
                dst[j] = self.fp8_lut[row_u8[j] as usize];
            }
        } else {
            let row_u16 = &tv.as_u16_slice()[row_idx * 128..(row_idx + 1) * 128];
            for j in 0..128 {
                dst[j] = f32::from_bits((row_u16[j] as u32) << 16);
            }
        }
        Ok(())
    }
}

#[allow(clippy::large_enum_variant)]
pub(crate) enum AttnLayerGpu {
    Gdn {
        in_proj_qkv: DenseWeight, // [8192, 2048]
        in_proj_z: DenseWeight,   // [4096, 2048]
        in_proj_a: DeviceBuf,     // BF16 [32, 2048]
        in_proj_b: DeviceBuf,     // BF16 [32, 2048]
        conv_w: DeviceBuf,        // BF16 [8192, 4]
        a_log: DeviceBuf,         // BF16 [32]
        dt_bias: DeviceBuf,       // BF16 [32]
        norm_w: DeviceBuf,        // BF16 [128]
        out_proj: DenseWeight,    // [2048, 4096]
        conv_state: DeviceBuf,    // F32 [3, 8192]
        ssm_state: DeviceBuf,     // F32 [32, 128, 128]
    },
    Qsa {
        q_proj: DenseWeight,                // [8192, 2048]
        k_proj: DenseWeight,                // [512, 2048]
        v_proj: DenseWeight,                // [512, 2048]
        q_norm: DeviceBuf,                  // BF16 [256]
        k_norm: DeviceBuf,                  // BF16 [256]
        o_proj: DenseWeight,                // [2048, 4096]
        k_cache: DeviceBuf,                 // FP16 or INT8 [max_ctx, 2, 256]
        v_cache: DeviceBuf,                 // FP16 or INT8 [max_ctx, 2, 256]
        k_scales: Option<DeviceBuf>,        // FP16 [max_ctx, 2]
        v_scales: Option<DeviceBuf>,        // FP16 [max_ctx, 2]
        index_qk_proj: Option<DenseWeight>, // [640, 2048]
        idx_q_norm: Option<DeviceBuf>,      // BF16 [128]
        idx_k_norm: Option<DeviceBuf>,      // BF16 [128]
        idx_raw_k_ring: DeviceBuf,          // F32 [4, 128]
        idx_block_k: DeviceBuf,             // FP16 [max_ctx / 4 + 16, 128]
    },
}

pub(crate) enum MoeWeightsGpu {
    Bf16 {
        gate_up: TierBuf, // BF16 [256, 1024, 2048]
        down: TierBuf,    // BF16 [256, 2048, 512]
    },
    Fp8 {
        gate_up: TierBuf,    // U8 E4M3 [256, 1024, 2048]
        gate_up_sc: TierBuf, // F32 [256, 8, 16]
        down: TierBuf,       // U8 E4M3 [256, 2048, 512]
        down_sc: TierBuf,    // F32 [256, 16, 4]
    },
    Nvfp4 {
        gate_up: TierBuf,     // U8 E2M1x2 [256, 1024, 1024]
        gate_up_sc: TierBuf,  // U8 E4M3 [256, 1024, 128]
        gate_up_sc2: TierBuf, // F32 [256, 2]
        down: TierBuf,        // U8 E2M1x2 [256, 2048, 256]
        down_sc: TierBuf,     // U8 E4M3 [256, 2048, 32]
        down_sc2: TierBuf,    // F32 [256]
    },
    Flist {
        w13_codes: TierBuf,
        w13_u8_scales: TierBuf,
        w13_row_scales: TierBuf,
        w13_offsets: DeviceBuf,
        w2_codes: TierBuf,
        w2_u8_scales: TierBuf,
        w2_row_scales: TierBuf,
        w2_offsets: DeviceBuf,
        half_bpws: DeviceBuf,
    },
}

pub(crate) struct Q4LayerGpu {
    pub(crate) attn_hc: HyperConnGpu,
    pub(crate) mlp_hc: HyperConnGpu,
    pub(crate) ple: Option<PleGpu>,
    pub(crate) attn: AttnLayerGpu,
    pub(crate) router_gate: DeviceBuf,        // BF16 [256, 2048]
    pub(crate) shared_gate_proj: DenseWeight, // [512, 2048]
    pub(crate) shared_up_proj: DenseWeight,   // [512, 2048]
    pub(crate) shared_down_proj: DenseWeight, // [2048, 512]
    pub(crate) shared_gate: DeviceBuf,        // BF16 [1, 2048]
    pub(crate) moe: MoeWeightsGpu,
}

pub(crate) struct Q4HcPfW8 {
    pub(crate) md_w: DeviceBuf,
    pub(crate) md_sc: DeviceBuf,
    pub(crate) mu_w: DeviceBuf,
    pub(crate) mu_sc: DeviceBuf,
}

impl Q4HcPfW8 {
    pub(crate) fn alias_readonly_shared(&mut self) -> Result<Self, String> {
        Ok(Self {
            md_w: self.md_w.alias_readonly_shared()?,
            md_sc: self.md_sc.alias_readonly_shared()?,
            mu_w: self.mu_w.alias_readonly_shared()?,
            mu_sc: self.mu_sc.alias_readonly_shared()?,
        })
    }
}

pub(crate) struct Q4SharedPfW8 {
    pub(crate) g_w: DeviceBuf,
    pub(crate) g_sc: DeviceBuf,
    pub(crate) u_w: DeviceBuf,
    pub(crate) u_sc: DeviceBuf,
    pub(crate) d_w: DeviceBuf,
    pub(crate) d_sc: DeviceBuf,
}

impl Q4SharedPfW8 {
    pub(crate) fn alias_readonly_shared(&mut self) -> Result<Self, String> {
        Ok(Self {
            g_w: self.g_w.alias_readonly_shared()?,
            g_sc: self.g_sc.alias_readonly_shared()?,
            u_w: self.u_w.alias_readonly_shared()?,
            u_sc: self.u_sc.alias_readonly_shared()?,
            d_w: self.d_w.alias_readonly_shared()?,
            d_sc: self.d_sc.alias_readonly_shared()?,
        })
    }
}

/// Selective Dense NVFP4 prefill mode (`--prefill-dense-nvfp4 <off|auto|1term|2term>`, Issue #630).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillDenseNvfp4Mode {
    Off,
    Auto,
    OneTerm,
    TwoTerm,
}

/// Fail-closed Blackwell `sm_120+` GDN WY FP8 TC prefill gate (#645, #1336 SSOT).
#[inline]
pub(crate) const fn gdn_wy_fp8_allowed(
    compute_cap: Option<(i32, i32)>,
    exact_cross_sku_parity: bool,
    prefill_dense_nvfp4_enabled: bool,
) -> bool {
    let (ok, maj) = match compute_cap {
        Some((m, _)) if m >= 0 => (true, m as u64),
        _ => (false, 0),
    };
    q4_gdn_wy_fp8_allowed_1336_ir(ok, maj, exact_cross_sku_parity, prefill_dense_nvfp4_enabled)
}

impl PrefillDenseNvfp4Mode {
    pub fn from_env() -> Self {
        match std::env::var("LEANSONIC_PREFILL_DENSE_NVFP4")
            .ok()
            .as_deref()
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref()
        {
            Some("1term") | Some("1") => Self::OneTerm,
            Some("2term") | Some("2") => Self::TwoTerm,
            Some("auto") | Some("on") | Some("true") => Self::Auto,
            _ => Self::Off,
        }
    }

    pub fn is_enabled(self) -> bool {
        !matches!(self, Self::Off)
    }
}

pub(crate) struct Q4Nvfp4Mat {
    pub(crate) codes: DeviceBuf,  // [N, K / 2] E2M1 packed u64
    pub(crate) scales: DeviceBuf, // [N, K / 16] UE4M3 packed u32
    pub(crate) gs: DeviceBuf,     // [N] f32 per-row global scale
}

impl Q4Nvfp4Mat {
    pub(crate) fn alias_readonly_shared(&mut self) -> Result<Self, String> {
        Ok(Self {
            codes: self.codes.alias_readonly_shared()?,
            scales: self.scales.alias_readonly_shared()?,
            gs: self.gs.alias_readonly_shared()?,
        })
    }
}

pub(crate) struct Q4LayerPfNvfp4 {
    /// GDN only (`l % 4 != 3`): fused `[in_proj_v (4096); in_proj_z (4096)]` (`[8192, 2048]`).
    /// Protected Q+K (`in_proj_qkv[0..4096]`) is NEVER stored here and remains FP8.
    pub(crate) attn_in_vz: Option<Q4Nvfp4Mat>,
    /// GDN `out_proj` or QSA `o_proj` (`[2048, 4096]`).
    pub(crate) attn_out: Option<Q4Nvfp4Mat>,
    /// Shared Expert fused `[gate_proj (512); up_proj (512)]` (`[1024, 2048]`).
    pub(crate) sh_gu: Option<Q4Nvfp4Mat>,
    /// Shared Expert `down_proj` (`[2048, 512]`).
    pub(crate) sh_d: Option<Q4Nvfp4Mat>,
}

impl Q4LayerPfNvfp4 {
    pub(crate) fn alias_readonly_shared(&mut self) -> Result<Self, String> {
        Ok(Self {
            attn_in_vz: self
                .attn_in_vz
                .as_mut()
                .map(Q4Nvfp4Mat::alias_readonly_shared)
                .transpose()?,
            attn_out: self
                .attn_out
                .as_mut()
                .map(Q4Nvfp4Mat::alias_readonly_shared)
                .transpose()?,
            sh_gu: self
                .sh_gu
                .as_mut()
                .map(Q4Nvfp4Mat::alias_readonly_shared)
                .transpose()?,
            sh_d: self
                .sh_d
                .as_mut()
                .map(Q4Nvfp4Mat::alias_readonly_shared)
                .transpose()?,
        })
    }
}

pub(crate) struct Q4LayerPfW8 {
    pub(crate) is_fp8: bool,
    pub(crate) attn_in_i8: DeviceBuf,
    pub(crate) attn_in_sc: DeviceBuf,
    pub(crate) attn_in_n: (i32, i32, i32, i32),
    pub(crate) attn_out_i8: Option<(DeviceBuf, DeviceBuf)>,
    pub(crate) attn_hc: Option<Q4HcPfW8>,
    pub(crate) mlp_hc: Option<Q4HcPfW8>,
    pub(crate) shared: Option<Q4SharedPfW8>,
}

impl Q4LayerPfW8 {
    pub(crate) fn alias_readonly_shared(&mut self) -> Result<Self, String> {
        let attn_out_i8 = match self.attn_out_i8.as_mut() {
            Some((a, b)) => Some((a.alias_readonly_shared()?, b.alias_readonly_shared()?)),
            None => None,
        };
        Ok(Self {
            is_fp8: self.is_fp8,
            attn_in_i8: self.attn_in_i8.alias_readonly_shared()?,
            attn_in_sc: self.attn_in_sc.alias_readonly_shared()?,
            attn_in_n: self.attn_in_n,
            attn_out_i8,
            attn_hc: self
                .attn_hc
                .as_mut()
                .map(Q4HcPfW8::alias_readonly_shared)
                .transpose()?,
            mlp_hc: self
                .mlp_hc
                .as_mut()
                .map(Q4HcPfW8::alias_readonly_shared)
                .transpose()?,
            shared: self
                .shared
                .as_mut()
                .map(Q4SharedPfW8::alias_readonly_shared)
                .transpose()?,
        })
    }
}

pub(crate) const Q4_PF_MAX_B: usize = gs::Q4_PF_MAX_B_1336_SSOT;
pub(crate) const Q4_PF_MAX_B_72G: usize = gs::Q4_PF_MAX_B_72G_1336_SSOT;

/// Pre-warmed / lazily allocated scratch buffers for Batched Blackwell Tensor Core Prefill
/// Non-owning aligned pointer view into `Q4PrefillScratch::_phase_arena` for strictly
/// lifetime-disjoint prefill phases (L1 PLE / QSA / GDN / MoE, Issue `#716`, `0-ULP`).
#[derive(Clone, Copy)]
pub(crate) struct ArenaSlice {
    pub(crate) ptr: CUdeviceptr,
}

/// (`B <= 4096` on >=12 GiB headroom, `2048` on >=720 MiB on 16 GB via phase-disjoint arena).
pub(crate) struct Q4PrefillScratch {
    pub(crate) max_b: usize,
    pub(crate) is_compact: bool,
    pub(crate) is_nvfp4_compact: bool,
    pub(crate) compact_wy_fp8: bool,
    pub(crate) _phase_arena: DeviceBuf, // 96 KiB/tok shared across disjoint HC / PLE / QSA / GDN / MoE phases
    pub(crate) tok_ids: DeviceBuf,      // I32 [B]
    pub(crate) hc: DeviceBuf,           // F32 [B, 8192] (or BF16 [B, 8192] in compact_16gb mode)
    pub(crate) hc_norm: ArenaSlice,     // F32 [B, 8192] (arena [0..32K/tok], HC phase only)
    pub(crate) hc_low: DeviceBuf,       // F32 [B, 256]
    pub(crate) hc_up: DeviceBuf,        // F32 [B, 8192]
    pub(crate) hc_inj: DeviceBuf,       // F32 [B, 4]
    pub(crate) hc_inj_tmp: DeviceBuf,   // F32 [B, 4]
    pub(crate) x: DeviceBuf,            // F32 [B, 2048]
    pub(crate) x_bf16: DeviceBuf,       // BF16 [B, 8192] (or [B, 2048] in compact_16gb mode)
    pub(crate) x_q8: DeviceBuf, // I8/FP8 [B, 2048] disjoint from `flist_xq` (0 WAR race in HC!)
    pub(crate) x_sc: DeviceBuf, // F32 [B, 16]
    pub(crate) unpack_w_i8: DeviceBuf, // I8 [12288, 2048] (24 MiB on <= 24 GB GPUs; 256 B stub when resident)
    pub(crate) unpack_w_sc: DeviceBuf, // FP16 [12288, 32] (768 KiB on <= 24 GB GPUs)
    pub(crate) branch: DeviceBuf,      // F32 [B, 2048]
    pub(crate) ple_emb: DeviceBuf,     // F32 [B, 2048]
    pub(crate) ple_key: ArenaSlice,    // F32 [B, 8192] (arena [32..64K/tok], L1 PLE only)
    pub(crate) ple_val: ArenaSlice,    // F32 [B, 2048] (arena [64..72K/tok], L1 PLE / MTP only)
    pub(crate) qkv: ArenaSlice,        // F32 [B, 8192] (arena [0..32K/tok], GDN / QSA / L1 PLE)
    pub(crate) qkv_norm: ArenaSlice, // F32 [B, 8192] (arena [32..64K/tok], GDN / QSA idx_proj [32..35.5K])
    pub(crate) z: ArenaSlice,        // F32 [B, 4096] (arena [64..80K/tok], GDN / QSA pf_sel)
    pub(crate) a: DeviceBuf,         // F32 [B, 32]
    pub(crate) b: DeviceBuf,         // F32 [B, 32]
    pub(crate) attn_raw: ArenaSlice, // F32 [B, 4096] (arena [80..96K/tok], GDN / HC / MoE / MTP)
    pub(crate) attn_out: ArenaSlice, // F32 [B, 4096] (arena [0..16K/tok], GDN / QSA after qkv dies)
    pub(crate) q_rot: ArenaSlice, // F32 [B, 4096] (arena [48..64K/tok], QSA only; disjoint from idx_proj [32..35.5K])
    pub(crate) q_gate: ArenaSlice, // F32 [B, 4096] (arena [80..96K/tok], QSA only)
    pub(crate) k_tmp: DeviceBuf,  // F32 [B, 512]
    pub(crate) v_tmp: DeviceBuf,  // F32 [B, 512]
    pub(crate) router_logits: DeviceBuf, // F32 [B, 256]
    pub(crate) top8_ids: DeviceBuf, // I32 [B, 8]
    pub(crate) top8_w: DeviceBuf, // F32 [B, 8]
    pub(crate) exp_offsets: DeviceBuf, // I32 [257]
    pub(crate) exp_tok_idx: DeviceBuf, // I32 [B * 8]
    pub(crate) exp_slot_idx: DeviceBuf, // I32 [B * 8]
    pub(crate) moe_mid: ArenaSlice, // F32 [B, 8, 512] (arena [64..80K/tok], disjoint from qkv [0..32K] & qkv_norm [32..64K])
    pub(crate) moe_down_out: DeviceBuf, // F32 [B, 8, 2048] (0-ULP deterministic reduce buffer)
    pub(crate) flist_xq: DeviceBuf, // I32 [B * 8 * 128] (max(B*512, B*8*128))
    pub(crate) flist_xsc: DeviceBuf, // F32 [B * 8 * 4]
    pub(crate) sh_g: ArenaSlice,    // F32 [B, 512] (arena [32..34K/tok], MoE only)
    pub(crate) sh_u: ArenaSlice,    // F32 [B, 512] (arena [34..36K/tok], MoE only)
    pub(crate) sh_mid: ArenaSlice,  // F32 [B, 512] (arena [36..38K/tok], MoE only)
    pub(crate) sh_out: DeviceBuf,   // F32 [B, 2048] (persists into next layer's fused attn_hc)
    pub(crate) sh_gate: DeviceBuf,  // F32 [B]
    pub(crate) h_ple_emb: [PinnedHostBuf; 2], // Double-buffered Pinned F32 [B, 2048] for overlapped CPU Engram gather + HtoD!
    pub(crate) h_tok_ids: [PinnedHostBuf; 2], // Double-buffered Pinned I32 [B] for async token-ID HtoD!
    pub(crate) h2d_done: [CUevent; 2],
    pub(crate) ctx_ref: Arc<CudaContextHandle>,
    pub(crate) x_bf16_src: core::cell::Cell<CUdeviceptr>,
    pub(crate) x_q8_src: core::cell::Cell<CUdeviceptr>,
    pub(crate) x_quant_fmt: core::cell::Cell<i32>,
    pub(crate) pf_x_q8_fmt: core::cell::Cell<i32>,
}

unsafe impl Send for Q4PrefillScratch {}
unsafe impl Sync for Q4PrefillScratch {}

impl Drop for Q4PrefillScratch {
    fn drop(&mut self) {
        for &ev in &self.h2d_done {
            if !ev.is_null() {
                unsafe {
                    let _ = (self.ctx_ref.api.cuEventDestroy_v2)(ev);
                }
            }
        }
    }
}

pub(crate) struct Q4MsDecodeScratch {
    pub(crate) h_slot_ptrs: PinnedHostBuf, // `[121, 32]` u64 (`30,976 B`)
    pub(crate) d_slot_ptrs: DeviceBuf,     // `[121, 32]` u64 (`30,976 B`)
    pub(crate) h_ragged_meta: PinnedHostBuf, // `32 KiB` packed ragged prefill metadata (Issue #755)
    pub(crate) d_ragged_meta: DeviceBuf,   // `32 KiB` packed ragged prefill metadata (Issue #755)
    pub(crate) d_split_out: DeviceBuf,     // `[split_rows, 32, 16, 256]` F32 (`16` or `32 MiB`)
    pub(crate) d_split_ml: DeviceBuf,      // `[split_rows, 32, 16, 2]` F32 (`128` or `256 KiB`)
    pub(crate) split_rows: usize,
    pub(crate) d_idx_q: DeviceBuf,      // `[32, 4, 128]` F32 (`64 KiB`)
    pub(crate) d_idx_scores: DeviceBuf, // `[32, max_blocks]` F32
    pub(crate) d_sel_blocks: DeviceBuf, // `[32, 512]` I32 (`64 KiB`)
}

unsafe impl Send for Q4MsDecodeScratch {}
unsafe impl Sync for Q4MsDecodeScratch {}

/// Lazily allocated scratch for Multi-Slot (`C = 2..=32`, `B = C * M <= 256`) `0-ULP`
/// speculative verification & 1-launch batched GDN/PLE commit (Issue `#531`).
pub(crate) struct Q4MsVerifySnap {
    pub(crate) ctx: Arc<CudaContextHandle>,
    pub(crate) max_b: usize,               // 256
    pub(crate) gdn_qkv_raw: DeviceBuf,     // [30, max_b, 8192] F32
    pub(crate) gdn_kv_norm: DeviceBuf,     // [30, max_b, 6144] F32
    pub(crate) gdn_a: DeviceBuf,           // [30, max_b, 32] F32
    pub(crate) gdn_b: DeviceBuf,           // [30, max_b, 32] F32
    pub(crate) d_gdn_meta_u64: DeviceBuf,  // [60] u64: [0..30]=a_log ptrs, [30..60]=dt_bias ptrs
    pub(crate) h_slot_meta: PinnedHostBuf, // [64] i32: [0..32]=slot_pos0, [32..64]=commit_keeps
    pub(crate) d_slot_pos0: DeviceBuf,     // [32] i32
    pub(crate) d_commit_keeps: DeviceBuf,  // [32] i32
    pub(crate) ple_key_snap: DeviceBuf, // [max_b, 8192] F32 (Issue #730: disjoint from pf_scratch arena)
    pub(crate) qsa_idx_k_snap: DeviceBuf, // [10, max_b, 128] F32 (Issue #669 Track 2)
    pub(crate) qsa_idx_q_b: DeviceBuf,  // [max_b, 4, 128] F32 (Issue #669 Track 2)
    pub(crate) verify_graphs:
        std::collections::HashMap<(usize, usize, bool, usize, usize, i32), CapturedGraphExec>,
    pub(crate) graph_failed: bool,
    pub(crate) forbid_graph_failed: bool,
    // Issue #648: Auxiliary non-blocking stream & events for async GDN/PLE commit beside DFlash 2.
    pub(crate) commit_stream: crate::cuda_ffi::CUstream,
    pub(crate) ev_verify_done: crate::cuda_ffi::CUevent,
    pub(crate) ev_commit_done: crate::cuda_ffi::CUevent,
    pub(crate) commit_pending: std::cell::Cell<bool>,
}

impl Drop for Q4MsVerifySnap {
    fn drop(&mut self) {
        unsafe {
            if !self.commit_stream.is_null() && self.commit_pending.get() {
                let _ = (self.ctx.api.cuStreamSynchronize)(self.commit_stream);
                self.commit_pending.set(false);
            }
            if !self.ev_verify_done.is_null() {
                let _ = (self.ctx.api.cuEventDestroy_v2)(self.ev_verify_done);
            }
            if !self.ev_commit_done.is_null() {
                let _ = (self.ctx.api.cuEventDestroy_v2)(self.ev_commit_done);
            }
        }
    }
}

unsafe impl Send for Q4MsVerifySnap {}
unsafe impl Sync for Q4MsVerifySnap {}

/// Per-slot mutable recurrent + KV state for Multi-Slot `C = 1..=32` concurrent decoding.
/// Slot 0 lives in the engine's primary layer buffers; slots `1..C` live in `extra_slots`.
pub(crate) struct Q4SlotState {
    pub(crate) pos: usize,
    pub(crate) has_decode_tokens: bool,
    pub(crate) ple_prev1: i64,
    pub(crate) ple_prev2: i64,
    pub(crate) ple_conv_hist4: DeviceBuf,       // F32 [4, 8192]
    pub(crate) gdn_conv: Vec<DeviceBuf>,        // 30 x F32 [4, 8192]
    pub(crate) gdn_ssm: Vec<DeviceBuf>,         // 30 x F32 [32, 128, 128]
    pub(crate) qsa_k: Vec<DeviceBuf>,           // 10 x (FP16 or INT8) [max_ctx, 2, 256]
    pub(crate) qsa_v: Vec<DeviceBuf>,           // 10 x (FP16 or INT8) [max_ctx, 2, 256]
    pub(crate) qsa_ks: Vec<Option<DeviceBuf>>,  // 10 x Option<FP16 [max_ctx, 2]>
    pub(crate) qsa_vs: Vec<Option<DeviceBuf>>,  // 10 x Option<FP16 [max_ctx, 2]>
    pub(crate) qsa_idx_ring: Vec<DeviceBuf>,    // 10 x F32 [4, 128]
    pub(crate) qsa_idx_blk: Vec<DeviceBuf>,     // 10 x FP16 [max_ctx / 4 + 16, 128]
    pub(crate) qsa_idx_q8_1567: Vec<DeviceBuf>, // 10 x INT8-g16 [max_chunks, 10240 B] (empty when <64K)
    pub(crate) mtp_k: Option<DeviceBuf>,        // Optional MTP QSA KV cache per slot (`Issue #498`)
    pub(crate) mtp_v: Option<DeviceBuf>,
    pub(crate) mtp_ks: Option<DeviceBuf>,
    pub(crate) mtp_vs: Option<DeviceBuf>,
    pub(crate) mtp_idx_ring: Option<DeviceBuf>,
    pub(crate) mtp_idx_blk: Option<DeviceBuf>,
    pub(crate) mtp_committed_pos: usize,
    #[allow(dead_code)]
    pub(crate) d_step_meta: DeviceBuf, // I32 [2]: [tok_id, pos]
    pub(crate) d_hc: DeviceBuf, // F32 [8192]: post-L39 hc_hidden for MTP
}

pub(crate) struct QsaIdxQ8State1567 {
    /// 10 QSA layers' `160 B/block` chunk-64 interleaved INT8-g16 indexer buffers in GPU VRAM.
    pub(crate) layers: Vec<DeviceBuf>,
    /// Per-slot metadata `[max_slots, 4]` u32: `{Q_bound_bits, surv_cnt, fallback_flag, F_ord}`.
    pub(crate) d_meta: DeviceBuf,
    /// Per-slot survivor compaction scratch (`16,384` entries × 12 B/entry = 192 KiB/slot).
    pub(crate) d_surv_blk: DeviceBuf,
    pub(crate) d_surv_lo: DeviceBuf,
    pub(crate) d_surv_hi: DeviceBuf,
    /// Single-layer transient GPU staging buffer for `q4_pf_qsa_score_blocks_tc` during prefill
    /// (reused across all 10 QSA layers, released after prefill -> `0 B` steady-state decode VRAM).
    pub(crate) pf_ibk_stage: core::cell::RefCell<Option<DeviceBuf>>,
    pub(crate) max_chunks: usize,
    pub(crate) max_slots: usize,
}

impl QsaIdxQ8State1567 {
    pub(crate) fn alloc(
        ctx: &Arc<CudaContextHandle>,
        max_idx_blocks: usize,
        max_slots: usize,
        num_qsa_layers: usize,
    ) -> Result<Self, String> {
        let max_chunks =
            max_idx_blocks.div_ceil(crate::generated_spec::QSA_DEC_Q8_CHUNK_BLOCKS_1567_SSOT);
        let layer_bytes = max_chunks * crate::generated_spec::QSA_DEC_Q8_CHUNK_BYTES_1567_SSOT;
        let mut layers = Vec::with_capacity(num_qsa_layers);
        for _ in 0..num_qsa_layers {
            layers.push(DeviceBuf::alloc_zeroed(ctx, layer_bytes)?);
        }
        let slots = max_slots.max(1);
        let max_surv = crate::generated_spec::QSA_DEC_Q8_MAX_SURVIVORS_1567_SSOT;
        Ok(Self {
            layers,
            d_meta: DeviceBuf::alloc_zeroed(ctx, slots * 1056 * 4)?,
            d_surv_blk: DeviceBuf::alloc_zeroed(ctx, slots * max_surv * 4)?,
            d_surv_lo: DeviceBuf::alloc_zeroed(ctx, slots * max_surv * 4)?,
            d_surv_hi: DeviceBuf::alloc_zeroed(ctx, slots * max_surv * 4)?,
            pf_ibk_stage: core::cell::RefCell::new(None),
            max_chunks,
            max_slots: slots,
        })
    }

    pub(crate) fn ensure_slots(
        &mut self,
        ctx: &Arc<CudaContextHandle>,
        slots: usize,
    ) -> Result<(), String> {
        if slots <= self.max_slots {
            return Ok(());
        }
        let max_surv = crate::generated_spec::QSA_DEC_Q8_MAX_SURVIVORS_1567_SSOT;
        self.d_meta = DeviceBuf::alloc_zeroed(ctx, slots * 1056 * 4)?;
        self.d_surv_blk = DeviceBuf::alloc_zeroed(ctx, slots * max_surv * 4)?;
        self.d_surv_lo = DeviceBuf::alloc_zeroed(ctx, slots * max_surv * 4)?;
        self.d_surv_hi = DeviceBuf::alloc_zeroed(ctx, slots * max_surv * 4)?;
        self.max_slots = slots;
        Ok(())
    }

    pub(crate) fn ensure_pf_ibk_stage(
        &self,
        ctx: &Arc<CudaContextHandle>,
        need_bytes: usize,
    ) -> Result<CUdeviceptr, String> {
        let mut guard = self.pf_ibk_stage.borrow_mut();
        if guard.as_ref().is_none_or(|b| b.byte_len < need_bytes) {
            *guard = Some(DeviceBuf::alloc_uninit(ctx, need_bytes)?);
        }
        Ok(guard.as_ref().unwrap().ptr)
    }
}

pub struct Qwen4GpuEngine {
    pub ctx: Arc<CudaContextHandle>,
    pub(crate) fns: Q4Kernels,
    pub(crate) sharded: ShardedSafeTensors,
    pub(crate) embed_tokens: TierBuf, // BF16 [248320, 2048]
    pub(crate) final_hc: HyperConnGpu,
    pub(crate) lm_head: DenseWeight, // [248320, 2048]
    pub(crate) inv_freq32: DeviceBuf,
    pub(crate) flist_lut: DeviceBuf,
    pub(crate) layers: Vec<Q4LayerGpu>,
    pub(crate) num_layers: usize,
    pub(crate) num_gdn_layers: usize,
    pub(crate) num_qsa_layers: usize,
    #[allow(dead_code)]
    pub(crate) canonical_weight_layer: Vec<usize>,
    pub unique_weight_layers: usize,
    pub(crate) pf_layer_w8: Vec<Option<Q4LayerPfW8>>,
    pub(crate) pf_layer_nvfp4: Vec<Option<Q4LayerPfNvfp4>>,
    pub(crate) pf_final_hc_w8: Option<(bool, Q4HcPfW8)>,
    #[allow(dead_code)]
    pub(crate) prefill_dense_nvfp4: PrefillDenseNvfp4Mode,
    pub(crate) use_wy_fp8_prefill: bool,
    pub(crate) sm_count: u32,
    pub(crate) l2_cache_bytes: usize,
    pub(crate) use_w4a4_1term_prefill: bool,
    // Scratch buffers
    pub(crate) d_hc: DeviceBuf,            // F32 [8192]
    pub(crate) d_hc_norm: DeviceBuf,       // F32 [8192]
    pub(crate) d_hc_low: DeviceBuf,        // F32 [256]
    pub(crate) d_hc_inj: DeviceBuf,        // F32 [4]
    pub(crate) d_x: DeviceBuf,             // F32 [2048]
    pub(crate) d_branch: DeviceBuf,        // F32 [2048]
    pub(crate) d_ple_emb: DeviceBuf,       // F32 [2048]
    pub(crate) d_ple_key: DeviceBuf,       // F32 [8192]
    pub(crate) d_ple_val: DeviceBuf,       // F32 [2048]
    pub(crate) d_qkv: DeviceBuf,           // F32 [8192]
    pub(crate) d_z: DeviceBuf,             // F32 [4096]
    pub(crate) d_a: DeviceBuf,             // F32 [32]
    pub(crate) d_b: DeviceBuf,             // F32 [32]
    pub(crate) d_attn_out: DeviceBuf,      // F32 [4096]
    pub(crate) d_q_rot: DeviceBuf,         // F32 [4096]
    pub(crate) d_q_gate: DeviceBuf,        // F32 [4096]
    pub(crate) d_qsa_split_out: DeviceBuf, // F32 [32, 16, 256] (512 KiB Flash-Decoding Split-KV)
    pub(crate) d_qsa_split_ml: DeviceBuf,  // F32 [32, 16, 2]
    pub(crate) d_k_tmp: DeviceBuf,         // F32 [512]
    pub(crate) d_v_tmp: DeviceBuf,         // F32 [512]
    pub(crate) d_idx_proj: DeviceBuf,      // F32 [640]
    pub(crate) d_idx_q: DeviceBuf,         // F32 [512]
    pub(crate) d_idx_scores: DeviceBuf,    // F32 [max_ctx / 4 + 16]
    pub(crate) d_sel_blocks: DeviceBuf,    // I32 [512]
    pub(crate) d_router_logits: DeviceBuf, // F32 [256]
    pub(crate) d_top8_ids: DeviceBuf,      // I32 [8]
    pub(crate) d_top8_w: DeviceBuf,        // F32 [8]
    pub(crate) d_moe_mid: DeviceBuf,       // F32 [8, 512]
    #[allow(dead_code)]
    pub(crate) d_solo_exp_offsets: DeviceBuf, // I32 [8192]
    #[allow(dead_code)]
    pub(crate) d_solo_exp_tok: DeviceBuf, // I32 [8]
    #[allow(dead_code)]
    pub(crate) d_solo_exp_slot: DeviceBuf, // I32 [8]
    #[allow(dead_code)]
    pub(crate) d_solo_moe_down_out: DeviceBuf, // F32 [8, 2048]
    pub(crate) d_flist_xq: DeviceBuf,      // I32 [8 * 512]
    pub(crate) d_flist_xsc: DeviceBuf,     // F32 [8 * 16]
    pub(crate) d_sh_g: DeviceBuf,          // F32 [512]
    pub(crate) d_sh_u: DeviceBuf,          // F32 [512]
    pub(crate) d_sh_mid: DeviceBuf,        // F32 [512]
    pub(crate) d_sh_out: DeviceBuf,        // F32 [2048]
    pub(crate) d_sh_gate: DeviceBuf,       // F32 [1]
    pub(crate) d_logits: DeviceBuf,        // F32 [248320]
    pub(crate) d_last_logits_x: DeviceBuf, // F32 [2048] lazy `read_logits()` hidden state (#506)
    pub(crate) logits_dirty: core::cell::Cell<bool>,
    pub(crate) logits_dirty_forbid: core::cell::Cell<bool>,
    pub(crate) logits_dirty_allow_bitset: core::cell::Cell<bool>,
    pub(crate) cert_head: Option<cert_head::Q4CertHeadGpu>,
    pub(crate) qsa_int_base2_max: bool,
    pub(crate) qsa_fused_verify: bool,
    pub(crate) certified_rounding: bool,
    pub(crate) d_cert_round_stats: DeviceBuf,
    pub(crate) d_argmax: DeviceBuf,        // I32 [1]
    pub(crate) d_step_meta: DeviceBuf,     // I32 [2]: [tok_id, pos] for CUDA Graph decode
    pub(crate) h_ple_emb: PinnedHostBuf,   // Pinned host staging for PLE embedding [2048] f32
    pub(crate) h_step_meta: PinnedHostBuf, // Pinned host staging for [tok_id, pos]
    pub(crate) decode_graph_logits: [Option<CapturedGraphExec>; 2],
    pub(crate) decode_graph_nologits: [Option<CapturedGraphExec>; 2],
    pub(crate) decode_prefix_graph: [Option<CapturedGraphExec>; 2],
    pub(crate) graph_capture_failed: bool,
    pub(crate) pf_scratch: Option<Q4PrefillScratch>,
    pub(crate) extra_slots: Vec<Q4SlotState>,
    pub(crate) active_slot: usize,
    pub(crate) d_logits_c4: Option<DeviceBuf>,
    pub(crate) d_argmax_c4: Option<DeviceBuf>,
    pub(crate) ms_decode_scratch: Option<Q4MsDecodeScratch>,
    pub(crate) ms_verify_snap: Option<Q4MsVerifySnap>,
    pub(crate) shared_prefix: Option<multiseq_verify::Q4SharedPrefixState>,
    pub(crate) model_dir: std::path::PathBuf,
    pub(crate) mtp: Option<mtp::Q4MtpDrafter>,
    pub(crate) dflash2: Option<crate::blocks::spec::dflash2_w8_host::DFlash2W8Drafter>,
    pub(crate) verify_snap: Option<mtp::Q4VerifySnap>,
    pub(crate) loop_adapter: Option<crate::loop_adapter::q4::Qwen4LoopAdapterGpu>,
    pub(crate) bkv_fns: Option<bounded_kv::Q4BoundedKvFns>,
    pub(crate) bounded_kv: Option<bounded_kv::Q4BoundedKvRuntime>,
    pub(crate) d_allow_bitset: Option<DeviceBuf>,
    pub(crate) d_logits_dirty_allow_bitset: Option<DeviceBuf>,
    pub(crate) allow_bitset_active: bool,
    pub(crate) slot_masks: slot_masks_897::Q4SlotMaskBank,
    pub(crate) suffix_cursors: crate::spec_curvek::Q4SlotSuffixBank,
    // Runtime state
    pub(crate) zero_centered: i32,
    /// QSA KV cache mode: `0` = FP16, `1` = INT8, `2` = NVFP4 (4-bit E2M1 + per-32 FP16 scale, #543).
    pub(crate) kv_mode: i32,
    pub max_ctx: usize,
    pub pos: usize,
    pub(crate) has_decode_tokens: bool,
    pub(crate) align64_snap: Option<Q4Align64SnapGpu>,
    pub(crate) align64_snap_meta: Option<Q4Align64SnapMeta>,
    pub resident_layers: usize,
    pub spilled_layers: usize,
    pub is_flist: bool,
    pub dense_quant_profile: dense_quant::Q4DenseQuantProfile,
    pub forbid_thinking: bool,
    pub(crate) use_mxf4_moe_prefill: bool,
    pub(crate) use_mxf4_moe_decode: bool,
    /// Issue #765 (Track 1): Dedicated non-blocking stream + fork/join events for overlapping
    /// Shared Expert (`gate_up_swiglu` + `down`) with Routed MoE (`router` + `top8` + `up`)
    /// inside CUDA Graphs (`100% 0-ULP` bit-exact, race-free).
    pub(crate) sh_stream: crate::cuda_ffi::CUstream,
    pub(crate) ev_sh_fork: crate::cuda_ffi::CUevent,
    pub(crate) ev_sh_join: crate::cuda_ffi::CUevent,
    pub(crate) use_sh_overlap: bool,
    pub(crate) ssm_parity: u8,
    pub(crate) decode_sparse_active: bool,
    pub(crate) decode_qsa_cluster_active: bool,
    /// Issue `#1567`: Exact `0-ULP` two-pass `INT8-g16` decode QSA selector state (`Some` when `max_ctx >= 64K` & `!bounded_kv`).
    pub(crate) qsa_idx_q8_1567: Option<QsaIdxQ8State1567>,
    pub(crate) qsa_q8_enabled_1567: bool,
    pub(crate) qsa_q8_delta_scale_1567: f32,
    pub(crate) decode_qsa_q8_active_1567: bool,
    pub(crate) hot_env: weights::Q4HotEnv,
    pub(crate) verify_sparse_active: bool,
    pub(crate) sampling_temp: f32,
    pub(crate) sampling_top_p: f32,
    pub(crate) sampling_top_k: usize,
    pub(crate) cert_head_topk: bool,
    #[cfg(test)]
    pub(crate) force_dense_sample: bool,
    #[cfg(test)]
    pub(crate) exact_cpu_topk_ref: bool,
    pub(crate) sampling_seed: u64,
    pub(crate) d_sample_part: DeviceBuf,
    pub(crate) h_sample_out: PinnedHostBuf,
    pub(crate) last_mtp_q_pmfs: Vec<Vec<(u32, f32)>>,
    pub(crate) has_multilingual_tok: core::cell::Cell<bool>,
    pub tree_spec_enabled: bool,
    pub weaver_tree_enabled: bool,
    /// Issue `#1663`: Linear hybrid `1L MTP + 5L DFlash-2` (`dMTP`) policy (`0` = Off, `1..=3` = Linear modes).
    pub linear_dmtp_mode_1663: u8,
    /// Issue `#1663`: Ultra-high-EMA (`>= 5.00`) structured suffix hijack guard keeping graphed `fast_b8` `B = 8` `DFlash-2`.
    pub ultra_high_ema_decline_suffix_1663: bool,
    pub pctree: weaver_tree::PcTreeConfig,
    pub taps_budget_max: Option<usize>,
    pub tree_spec_tau: Option<f32>,
    pub(crate) adaptive_q6: bool,
    pub(crate) online_spec: Option<mtp::OnlineSpec>,
    pub spec_windows: usize,
    pub mtp_tree_fires: usize,
    pub mtp_tree_rescues: usize,
    pub suffix_copy_streak: u8,
    pub suffix_copy_cooldown: u8,
    pub weaver_rb_free_hits: usize,
    pub weaver_rb_total: usize,
    pub bevy_enabled: bool,
    pub(crate) bevy_cache: std::cell::RefCell<Option<bevy_scheduler::BevyExpertCache>>,
    /// Issue `#1696`: QSA prefill block-scoring mode (`1` = Track 1 BM=32 tile-first ldmatrix.x4, `2` = Track 1+2 BM=128).
    pub qsa_score_mode_1696: u8,
    /// Opt-in per-layer pre-MoE activation & router top-k capture for `collect-calib` (#622).
    /// Always `None` during normal inference (`0%` overhead, `0-ULP` unchanged).
    pub moe_calib_capture: std::cell::RefCell<Option<crate::flist_quant::FlistCalibData>>,
    pub(crate) ple_prev1: i64,
    pub(crate) ple_prev2: i64,
}

impl Drop for Qwen4GpuEngine {
    fn drop(&mut self) {
        // Issue #664 Track 2: Drain any in-flight async GDN/PLE commit on `commit_stream`
        // BEFORE Rust drops `layers` / `extra_slots` DeviceBufs (prevents UAF on drop).
        let _ = self.sync_pending_gdn_commit();
        unsafe {
            if !self.sh_stream.is_null() {
                let _ = (self.ctx.api.cuStreamSynchronize)(self.sh_stream);
            }
            if !self.ev_sh_fork.is_null() {
                let _ = (self.ctx.api.cuEventDestroy_v2)(self.ev_sh_fork);
            }
            if !self.ev_sh_join.is_null() {
                let _ = (self.ctx.api.cuEventDestroy_v2)(self.ev_sh_join);
            }
        }
    }
}

impl Qwen4GpuEngine {
    pub(crate) fn all_hc_block_quant(&self) -> bool {
        !matches!(self.final_hc.mix_down, DenseWeight::Bf16(_))
            && matches!(
                (&self.final_hc.mix_down, &self.final_hc.mix_up),
                (DenseWeight::BlockQuant(_), DenseWeight::BlockQuant(_))
            )
            && self.layers.iter().all(|layer| {
                matches!(
                    (&layer.attn_hc.mix_down, &layer.attn_hc.mix_up),
                    (DenseWeight::BlockQuant(_), DenseWeight::BlockQuant(_))
                ) && matches!(
                    (&layer.mlp_hc.mix_down, &layer.mlp_hc.mix_up),
                    (DenseWeight::BlockQuant(_), DenseWeight::BlockQuant(_))
                )
            })
    }

    pub(crate) fn launch_hc_low_reduce4(
        &self,
        pf_hc_low: CUdeviceptr,
        b: usize,
        is_fp8: bool,
    ) -> Result<(CUdeviceptr, CUdeviceptr), String> {
        let low_q_ptr = pf_hc_low + (4 * b * Q4_HC_LOW * 4) as u64;
        let low_sc_ptr = low_q_ptr + (b * Q4_HC_LOW) as u64;
        let mut hlf_in = pf_hc_low;
        let mut lqo = low_q_ptr;
        let mut lso = low_sc_ptr;
        let mut mv_r = b as i32;
        let mut fp8_f = if is_fp8 { 1i32 } else { 0i32 };
        let mut a_red: [*mut c_void; 5] = [
            (&mut hlf_in as *mut CUdeviceptr).cast(),
            (&mut lqo as *mut CUdeviceptr).cast(),
            (&mut lso as *mut CUdeviceptr).cast(),
            (&mut mv_r as *mut i32).cast(),
            (&mut fp8_f as *mut i32).cast(),
        ];
        self.launch_pdl(
            self.fns.pf_hc_low_reduce4_quant,
            (b as u32).div_ceil(4),
            1,
            256,
            &mut a_red,
        )?;
        Ok((low_q_ptr, low_sc_ptr))
    }
    pub fn bevy_stats(&self) -> Option<BevyStats> {
        self.bevy_cache.borrow().as_ref().map(|bc| bc.stats.clone())
    }

    /// Issue `#1696`: selects QSA prefill block-scoring mode (`1` = BM=32 tile-first ldmatrix.x4, `2` = BM=128 >= 256Q).
    pub fn set_qsa_score_mode_1696(&mut self, mode: u8) {
        self.qsa_score_mode_1696 = mode.clamp(1, 2);
    }

    /// Issue `#1696`: Lean 4 `LowRustIR` tile-first `(q_tiles, k_stripes)` QSA block-scorer dispatcher.
    pub(crate) fn launch_pf_qsa_score_blocks_1696(
        &self,
        sb_cnt: usize,
        max_n_blocks: usize,
        args: &mut [*mut c_void],
    ) -> Result<(), String> {
        let use_bm128 = crate::generated_low_ir::q4_qsa_score_use_bm128_1696_ir(
            self.qsa_score_mode_1696 as u64,
            sb_cnt as u64,
        );
        let gx = crate::generated_low_ir::q4_qsa_score_tile_first_grid_x_1696_ir(
            sb_cnt as u64,
            use_bm128,
        ) as u32;
        let gy = crate::generated_low_ir::q4_qsa_score_tile_first_grid_y_1696_ir(
            max_n_blocks as u64,
            self.sm_count as u64,
            gx as u64,
            use_bm128,
        ) as u32;
        if use_bm128 {
            self.launch_pdl(
                self.fns.pf_qsa_score_blocks_tc_bm128_1696,
                gx,
                gy,
                512,
                args,
            )
        } else {
            self.launch_pdl(self.fns.pf_qsa_score_blocks_tc, gx, gy, 256, args)
        }
    }

    pub fn reset(&mut self) -> Result<(), String> {
        self.reset_impl(false)
    }

    /// Resets ONLY the currently swapped-in slot (`active_slot`) without wiping other slots'
    /// `DFlash 2` `seq_state` rings (`#730` Step 1: prevents `reset_slot(0)` / `prefill_slot(0)`
    /// from clobbering concurrent slots `1..C-1`).
    pub(crate) fn reset_active_slot_only(&mut self) -> Result<(), String> {
        self.reset_impl(true)
    }

    pub(crate) fn reset_impl(&mut self, slot_only: bool) -> Result<(), String> {
        self.ctx.bind_current()?;
        self.sync_pending_gdn_commit()?;
        self.ctx.sync_compute()?;
        if let Some(st) = self.engram_ssd_store() {
            st.cancel_anchor_prefetch();
        }
        self.logits_dirty.set(false);
        self.logits_dirty_forbid.set(false);
        self.logits_dirty_allow_bitset.set(false);
        self.has_multilingual_tok.set(false);
        if let Some(ctrl) = self.online_spec.as_mut() {
            ctrl.reset();
        }
        self.spec_windows = 0;
        self.has_decode_tokens = false;
        if self
            .align64_snap_meta
            .is_some_and(|m| m.slot == self.active_slot)
        {
            self.align64_snap_meta = None;
        }
        self.mtp_tree_fires = 0;
        self.mtp_tree_rescues = 0;
        self.suffix_copy_streak = 0;
        self.suffix_copy_cooldown = 0;
        // Issue #962: `swap_slot_state(slot)` already placed the active slot's cursor into
        // index `0` (mirroring `pos`, `ple_prev*`, and `layers`), so reset must clear index `0`.
        self.suffix_cursors.clear_slot(0);
        let prev_pos = self.pos;
        self.pos = 0;
        self.ple_prev1 = Q4_PLE_EOS_ID;
        self.ple_prev2 = Q4_PLE_EOS_ID;
        if self.ssm_parity != 0 {
            self.swap_ssm_with_verify_snap();
            self.ssm_parity = 0;
        }
        if !slot_only {
            self.shared_prefix = None;
        }
        if let Some(df2) = &mut self.dflash2 {
            if !slot_only && self.active_slot == 0 {
                df2.reset();
            } else {
                df2.reset_cur_seq();
            }
        }
        // Issue #808: Drop shared read-only VMM prefix mappings BEFORE clearing `idx_block_k`
        // so `pos = 0` reset incurs zero CoW copies and never writes to a `PROT_READ` granule.
        // For idle extra slots (`active_slot != 0`), also release private RW granules so unused
        // multi-slot physical VRAM returns immediately to the GPU (critical on 16 GB cards).
        self.reset_vmm_kv_on_active_slot(self.active_slot != 0)?;
        let stream = self.ctx.compute_stream;
        let zero = |ptr: CUdeviceptr, len: usize, tag: &str| -> Result<(), String> {
            unsafe { check_cu((self.ctx.api.cuMemsetD8Async)(ptr, 0, len, stream), tag) }
        };
        for (l, layer) in self.layers.iter_mut().enumerate() {
            if let Some(ple) = &mut layer.ple {
                zero(ple.conv_hist4.ptr, ple.conv_hist4.byte_len, "zero ple")?;
            }
            if let AttnLayerGpu::Gdn {
                conv_state,
                ssm_state,
                ..
            } = &mut layer.attn
            {
                zero(conv_state.ptr, conv_state.byte_len, "zero conv")?;
                zero(ssm_state.ptr, ssm_state.byte_len, "zero ssm")?;
            } else if let AttnLayerGpu::Qsa {
                idx_raw_k_ring,
                idx_block_k,
                ..
            } = &mut layer.attn
            {
                let clear_blks = ((prev_pos >> 2) + 8) * 128 * 2;
                let clear_blk_bytes = clear_blks.min(idx_block_k.byte_len);
                zero(
                    idx_raw_k_ring.ptr,
                    idx_raw_k_ring.byte_len,
                    "zero idx_raw_k_ring",
                )?;
                if clear_blk_bytes > 0 {
                    idx_block_k.zero_rw_range(0, clear_blk_bytes)?;
                }
                if let Some(q8) = self.qsa_idx_q8_1567.as_ref() {
                    let qi = l / 4;
                    if let Some(q8_buf) = q8.layers.get(qi) {
                        let clear_chunks = ((prev_pos >> 2) + 8)
                            .div_ceil(crate::generated_spec::QSA_DEC_Q8_CHUNK_BLOCKS_1567_SSOT);
                        let clear_q8_bytes = (clear_chunks
                            * crate::generated_spec::QSA_DEC_Q8_CHUNK_BYTES_1567_SSOT)
                            .min(q8_buf.byte_len);
                        if clear_q8_bytes > 0 {
                            zero(q8_buf.ptr, clear_q8_bytes, "zero idx_q8_1567")?;
                        }
                    }
                }
            }
        }
        if let Some(ref mut bkv) = self.bounded_kv {
            bkv.reset(&self.ctx)?;
        }
        if let Some(mtp) = &mut self.mtp {
            mtp.committed_pos = 0;
            mtp.pending_toks.clear();
            mtp.ema_acc = 2.1;
            if let Some(ple) = &mut mtp.layer0.ple {
                zero(ple.conv_hist4.ptr, ple.conv_hist4.byte_len, "zero mtp ple")?;
            }
            if let AttnLayerGpu::Qsa {
                k_cache,
                v_cache,
                k_scales,
                v_scales,
                idx_raw_k_ring,
                idx_block_k,
                ..
            } = &mut mtp.layer0.attn
            {
                let clear_rows = (prev_pos + 16).min(self.max_ctx);
                let row_bytes = match self.kv_mode {
                    2 => 2 * 128,
                    1 => 2 * 256,
                    _ => 2 * 256 * 2,
                };
                let scale_row_bytes = match self.kv_mode {
                    2 => 2 * 8 * 2,
                    1 => 2 * 2,
                    _ => 0,
                };
                let clear_kv_bytes = (clear_rows * row_bytes).min(k_cache.byte_len);
                let clear_blk_bytes = (((prev_pos >> 2) + 8) * 128 * 2).min(idx_block_k.byte_len);
                if clear_kv_bytes > 0 {
                    zero(k_cache.ptr, clear_kv_bytes, "zero mtp k_cache")?;
                    zero(v_cache.ptr, clear_kv_bytes, "zero mtp v_cache")?;
                }
                if let (Some(ks), Some(vs)) = (k_scales.as_ref(), v_scales.as_ref()) {
                    let clear_sc = (clear_rows * scale_row_bytes).min(ks.byte_len);
                    if clear_sc > 0 {
                        zero(ks.ptr, clear_sc, "zero mtp k_scales")?;
                        zero(vs.ptr, clear_sc, "zero mtp v_scales")?;
                    }
                }
                zero(
                    idx_raw_k_ring.ptr,
                    idx_raw_k_ring.byte_len,
                    "zero mtp idx_raw_k_ring",
                )?;
                if clear_blk_bytes > 0 {
                    zero(idx_block_k.ptr, clear_blk_bytes, "zero mtp idx_block_k")?;
                }
            }
        }
        if let Some(loop_ad) = &mut self.loop_adapter {
            loop_ad.reset(&self.ctx, prev_pos)?;
        }
        self.ctx.sync_compute()
    }

    /// Issue `#1567`: Toggle exact `0-ULP` two-pass `INT8-g16` decode QSA selector (default `true`
    /// when `max_ctx >= 64K` and `!bounded_kv`), invalidating decode graphs on state change.
    pub fn set_qsa_q8_enabled_1567(&mut self, enabled: bool) {
        if self.qsa_q8_enabled_1567 != enabled {
            self.qsa_q8_enabled_1567 = enabled;
            self.decode_qsa_q8_active_1567 = false;
            self.decode_graph_logits = [None, None];
            self.decode_graph_nologits = [None, None];
            self.decode_prefix_graph = [None, None];
        }
    }

    /// Issue `#1567`: Configure `delta_scale` (`1.0` default; `0.0` ONLY for Gate 5 Red->Green
    /// planted-fault verification of error-bound soundness).
    pub fn set_qsa_q8_delta_scale_1567(&mut self, scale: f32) {
        self.qsa_q8_delta_scale_1567 = scale;
        self.decode_graph_logits = [None, None];
        self.decode_graph_nologits = [None, None];
        self.decode_prefix_graph = [None, None];
    }

    /// Issue `#1567`: Report total GPU VRAM bytes occupied by active QSA indexer keys (`idx_q8` +
    /// non-host-mapped `idx_block_k`), verifying `-37.5%` reduction (`256 -> 160 B/block`) at `>= 64K`.
    pub fn qsa_indexer_vram_bytes_1567(&self) -> (usize, usize) {
        let mut fp16_vram = 0usize;
        for layer in &self.layers {
            if let AttnLayerGpu::Qsa { idx_block_k, .. } = &layer.attn {
                if !idx_block_k.is_host_mapped() {
                    fp16_vram += idx_block_k.byte_len;
                }
            }
        }
        let q8_vram = self
            .qsa_idx_q8_1567
            .as_ref()
            .map_or(0, |q8| q8.layers.iter().map(|b| b.byte_len).sum());
        (fp16_vram, q8_vram)
    }

    /// Issue `#1567`: Direct kernel harness for Gate 3 (`0-ULP` parity across `64K..512K`, ties,
    /// all-equal, zeros, NaN/Inf, multi-slot), Gate 4 (`N>=6` ABBA), and Gate 5 (`delta=0` Red->Green
    /// & 3-tool `compute-sanitizer`) using this engine's compiled `sm_120a`/`sm_121a` module.
    #[allow(clippy::too_many_arguments)]
    pub fn bench_qsa_q8_kernels_1567(
        &self,
        idx_q_ptr: CUdeviceptr,
        ibk_exact_ptr: CUdeviceptr,
        ibk_rescore_ptr: CUdeviceptr,
        iq8_ptr: CUdeviceptr,
        step_meta_ptr: CUdeviceptr,
        scores_ptr: CUdeviceptr,
        meta_ptr: CUdeviceptr,
        surv_blk_ptr: CUdeviceptr,
        surv_lo_ptr: CUdeviceptr,
        surv_hi_ptr: CUdeviceptr,
        sel_exact_ptr: CUdeviceptr,
        sel_q8_ptr: CUdeviceptr,
        n_blocks: usize,
        batch: usize,
        delta_scale: f32,
        quantize_first: bool,
        run_exact: bool,
        run_q8: bool,
    ) -> Result<(), String> {
        let n_chunks = n_blocks.div_ceil(crate::generated_spec::QSA_DEC_Q8_CHUNK_BLOCKS_1567_SSOT);
        if quantize_first {
            let mut ibk = ibk_exact_ptr;
            let mut iq8 = iq8_ptr;
            let mut sb = 0i32;
            let mut nn = n_blocks as i32;
            let q_ctas = n_blocks.div_ceil(8).min(512) as u32;
            let mut qa: [*mut c_void; 4] = [
                (&mut ibk as *mut CUdeviceptr).cast(),
                (&mut iq8 as *mut CUdeviceptr).cast(),
                (&mut sb as *mut i32).cast(),
                (&mut nn as *mut i32).cast(),
            ];
            self.launch_pdl(
                self.fns.qsa_quant_idx_q8_blocks_1567,
                q_ctas,
                1,
                256,
                &mut qa,
            )?;
        }
        if run_exact {
            let score_ctas = n_blocks.div_ceil(8).min(256) as u32;
            let mut iqo = idx_q_ptr;
            let mut ibk = ibk_exact_ptr;
            let mut sm = step_meta_ptr;
            let mut isc = scores_ptr;
            if batch == 1 {
                let mut sa: [*mut c_void; 4] = [
                    (&mut iqo as *mut CUdeviceptr).cast(),
                    (&mut ibk as *mut CUdeviceptr).cast(),
                    (&mut sm as *mut CUdeviceptr).cast(),
                    (&mut isc as *mut CUdeviceptr).cast(),
                ];
                self.launch_pdl(
                    self.fns.qsa_score_blocks_decode,
                    score_ctas,
                    1,
                    256,
                    &mut sa,
                )?;
            } else {
                let mut mstride = n_blocks as i32;
                let mut sa: [*mut c_void; 5] = [
                    (&mut iqo as *mut CUdeviceptr).cast(),
                    (&mut ibk as *mut CUdeviceptr).cast(),
                    (&mut sm as *mut CUdeviceptr).cast(),
                    (&mut mstride as *mut i32).cast(),
                    (&mut isc as *mut CUdeviceptr).cast(),
                ];
                self.launch_pdl(
                    self.fns.ms_qsa_score_blocks_decode,
                    score_ctas,
                    batch as u32,
                    256,
                    &mut sa,
                )?;
            }
            let mut sp_zero = 0i32;
            let mut mstride = n_blocks as i32;
            let mut sb = sel_exact_ptr;
            let mut ra: [*mut c_void; 5] = [
                (&mut isc as *mut CUdeviceptr).cast(),
                (&mut sp_zero as *mut i32).cast(),
                (&mut mstride as *mut i32).cast(),
                (&mut sb as *mut CUdeviceptr).cast(),
                (&mut sm as *mut CUdeviceptr).cast(),
            ];
            self.launch_qsa_select_top512(batch as u32, n_blocks, &mut ra)?;
        }
        if run_q8 {
            let mut iqo = idx_q_ptr;
            let mut iq8_s = if batch == 1 { iq8_ptr } else { 0 };
            let mut iq8_p = if batch == 1 { 0 } else { iq8_ptr };
            let mut ibk_s = if batch == 1 { ibk_rescore_ptr } else { 0 };
            let mut ibk_p = if batch == 1 { 0 } else { ibk_rescore_ptr };
            let mut sm = step_meta_ptr;
            let mut d_scale = delta_scale;
            let mut meta_p = meta_ptr;
            let mut sblk_p = surv_blk_ptr;
            let mut slo_p = surv_lo_ptr;
            let mut shi_p = surv_hi_ptr;
            let mut isc = scores_ptr;
            let mut mstride = n_blocks as i32;
            let mut sb = sel_q8_ptr;
            let mut fa: [*mut c_void; 6] = [
                (&mut iqo as *mut CUdeviceptr).cast(),
                (&mut iq8_s as *mut CUdeviceptr).cast(),
                (&mut iq8_p as *mut CUdeviceptr).cast(),
                (&mut sm as *mut CUdeviceptr).cast(),
                (&mut d_scale as *mut f32).cast(),
                (&mut meta_p as *mut CUdeviceptr).cast(),
            ];
            self.launch_pdl(
                self.fns.qsa_q8_sample_floor_1567,
                16,
                batch as u32,
                256,
                &mut fa,
            )?;
            let scan_ctas = ((self.sm_count as usize).max(16) * 2).min(n_chunks) as u32;
            let mut sca: [*mut c_void; 8] = [
                (&mut iqo as *mut CUdeviceptr).cast(),
                (&mut iq8_s as *mut CUdeviceptr).cast(),
                (&mut iq8_p as *mut CUdeviceptr).cast(),
                (&mut sm as *mut CUdeviceptr).cast(),
                (&mut meta_p as *mut CUdeviceptr).cast(),
                (&mut sblk_p as *mut CUdeviceptr).cast(),
                (&mut slo_p as *mut CUdeviceptr).cast(),
                (&mut shi_p as *mut CUdeviceptr).cast(),
            ];
            self.launch_pdl(
                self.fns.qsa_q8_scan_filter_1567,
                scan_ctas,
                batch as u32,
                256,
                &mut sca,
            )?;
            let mut ba: [*mut c_void; 11] = [
                (&mut iqo as *mut CUdeviceptr).cast(),
                (&mut ibk_s as *mut CUdeviceptr).cast(),
                (&mut ibk_p as *mut CUdeviceptr).cast(),
                (&mut sm as *mut CUdeviceptr).cast(),
                (&mut meta_p as *mut CUdeviceptr).cast(),
                (&mut sblk_p as *mut CUdeviceptr).cast(),
                (&mut slo_p as *mut CUdeviceptr).cast(),
                (&mut shi_p as *mut CUdeviceptr).cast(),
                (&mut isc as *mut CUdeviceptr).cast(),
                (&mut mstride as *mut i32).cast(),
                (&mut sb as *mut CUdeviceptr).cast(),
            ];
            self.launch_pdl(
                self.fns.qsa_q8_bracket_rescore_emit_1567,
                1,
                batch as u32,
                256,
                &mut ba,
            )?;
        }
        Ok(())
    }

    #[inline]
    pub fn loop_active(&self) -> bool {
        self.loop_adapter
            .as_ref()
            .is_some_and(|a| a.active_passes >= 2)
    }

    #[inline]
    pub fn loop_adapter_info(
        &self,
    ) -> Option<(&str, crate::loop_adapter::q4::Qwen4LoopPassesMode, u32)> {
        self.loop_adapter
            .as_ref()
            .map(|a| (a.sha256.as_str(), a.mode, a.active_passes))
    }

    #[inline]
    pub fn active_loop_passes(&self) -> u32 {
        self.loop_adapter.as_ref().map_or(1, |a| a.active_passes)
    }

    pub fn set_loop_passes(&mut self, passes: u32) -> Result<(), String> {
        let Some(ad) = &mut self.loop_adapter else {
            if passes <= 1 {
                return Ok(());
            }
            return Err(format!(
                "loop_passes={passes} requested, but no --loop adapter was loaded"
            ));
        };
        if !(1..=3).contains(&passes) {
            return Err(format!("invalid loop_passes={passes}: expected 1, 2, or 3"));
        }
        if passes > ad.num_passes {
            return Err(format!(
                "loop_passes={passes} exceeds loaded adapter num_passes={}",
                ad.num_passes
            ));
        }
        if ad.active_passes != passes {
            ad.active_passes = passes;
            self.decode_graph_logits = [None, None];
            self.decode_graph_nologits = [None, None];
            self.decode_prefix_graph = [None, None];
        }
        Ok(())
    }

    pub fn set_loop_passes_for_thinking(&mut self, thinking_enabled: bool) -> Result<(), String> {
        let Some((mode, num_passes)) = self.loop_adapter.as_ref().map(|a| (a.mode, a.num_passes))
        else {
            return Ok(());
        };
        let target = mode.resolve(thinking_enabled, num_passes)?;
        self.set_loop_passes(target)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_q4_loop_fold_branch(
        &self,
        hc_ptr: CUdeviceptr,
        br_ptr: CUdeviceptr,
        md_ptr: CUdeviceptr,
        so_ptr: CUdeviceptr,
        sg_ptr: CUdeviceptr,
        ij_ptr: CUdeviceptr,
        flags: i32,
        copy_dst: CUdeviceptr,
        b: usize,
    ) -> Result<(), String> {
        let mut hc = hc_ptr;
        let mut br = br_ptr;
        let mut md = md_ptr;
        let mut so = so_ptr;
        let mut sg = sg_ptr;
        let mut ij = ij_ptr;
        let mut fl = flags;
        let mut cp = copy_dst;
        let mut args: [*mut c_void; 8] = [
            (&mut hc as *mut CUdeviceptr).cast(),
            (&mut br as *mut CUdeviceptr).cast(),
            (&mut md as *mut CUdeviceptr).cast(),
            (&mut so as *mut CUdeviceptr).cast(),
            (&mut sg as *mut CUdeviceptr).cast(),
            (&mut ij as *mut CUdeviceptr).cast(),
            (&mut fl as *mut i32).cast(),
            (&mut cp as *mut CUdeviceptr).cast(),
        ];
        self.launch(self.fns.loop_fold_branch, b as u32, 1, 256, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_q4_loop_entry(
        &self,
        pass_idx: u8,
        hc_ptr: CUdeviceptr,
        anchor_ptr: CUdeviceptr,
        m_prev_ptr: CUdeviceptr,
        cat_ptr: CUdeviceptr,
        s_hat_ptr: CUdeviceptr,
        rms_a_ptr: CUdeviceptr,
        mid_ptr: CUdeviceptr,
        b: usize,
    ) -> Result<(), String> {
        let ad = self.loop_adapter.as_ref().ok_or("missing loop_adapter")?;
        let gates = &ad.pass_gates[(pass_idx - 1) as usize];
        {
            let mut anc = anchor_ptr;
            let mut mp = m_prev_ptr;
            let mut ns = ad.entry.norm_s_eff.ptr;
            let mut na = ad.entry.norm_a_eff.ptr;
            let mut cat = cat_ptr;
            let mut sh = s_hat_ptr;
            let mut ra = rms_a_ptr;
            let mut args: [*mut c_void; 7] = [
                (&mut anc as *mut CUdeviceptr).cast(),
                (&mut mp as *mut CUdeviceptr).cast(),
                (&mut ns as *mut CUdeviceptr).cast(),
                (&mut na as *mut CUdeviceptr).cast(),
                (&mut cat as *mut CUdeviceptr).cast(),
                (&mut sh as *mut CUdeviceptr).cast(),
                (&mut ra as *mut CUdeviceptr).cast(),
            ];
            self.launch(self.fns.loop_rmsnorm_entry, 4, b as u32, 256, &mut args)?;
        }
        {
            let mut xin = cat_ptr;
            let mut wa = ad.entry.entry_a.ptr;
            let mut mo = mid_ptr;
            let mut in_dim: i32 = (Q4_HC_D * 2) as i32;
            let mut args: [*mut c_void; 4] = [
                (&mut xin as *mut CUdeviceptr).cast(),
                (&mut wa as *mut CUdeviceptr).cast(),
                (&mut mo as *mut CUdeviceptr).cast(),
                (&mut in_dim as *mut i32).cast(),
            ];
            self.launch(self.fns.loop_lowrank_a, 128, b as u32, 256, &mut args)?;
        }
        {
            let mut anc = anchor_ptr;
            let mut sh = s_hat_ptr;
            let mut ra = rms_a_ptr;
            let mut mi = mid_ptr;
            let mut wb = ad.entry.entry_b_t.ptr;
            let mut gs = gates.entry_gs.ptr;
            let mut gm = gates.entry_gm.ptr;
            let mut hco = hc_ptr;
            let mut drm: i32 = if ad.delta_rms_match { 1 } else { 0 };
            let mut args: [*mut c_void; 9] = [
                (&mut anc as *mut CUdeviceptr).cast(),
                (&mut sh as *mut CUdeviceptr).cast(),
                (&mut ra as *mut CUdeviceptr).cast(),
                (&mut mi as *mut CUdeviceptr).cast(),
                (&mut wb as *mut CUdeviceptr).cast(),
                (&mut gs as *mut CUdeviceptr).cast(),
                (&mut gm as *mut CUdeviceptr).cast(),
                (&mut hco as *mut CUdeviceptr).cast(),
                (&mut drm as *mut i32).cast(),
            ];
            self.launch(self.fns.loop_entry_finalize, 4, b as u32, 256, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_q4_loop_mixer(
        &self,
        pass_idx: u8,
        mix_slot: usize,
        hc_ptr: CUdeviceptr,
        m_prev_ptr: CUdeviceptr,
        u_ptr: CUdeviceptr,
        mid_ptr: CUdeviceptr,
        copy_dst: CUdeviceptr,
        b: usize,
    ) -> Result<(), String> {
        let ad = self.loop_adapter.as_ref().ok_or("missing loop_adapter")?;
        let mx = &ad.mixers[mix_slot];
        let gates = &ad.pass_gates[(pass_idx - 1) as usize];
        {
            let mut mp = m_prev_ptr;
            let mut nw = mx.norm_w_eff.ptr;
            let mut uo = u_ptr;
            let mut args: [*mut c_void; 3] = [
                (&mut mp as *mut CUdeviceptr).cast(),
                (&mut nw as *mut CUdeviceptr).cast(),
                (&mut uo as *mut CUdeviceptr).cast(),
            ];
            self.launch(self.fns.loop_rmsnorm, 4, b as u32, 256, &mut args)?;
        }
        {
            let mut xin = u_ptr;
            let mut wa = mx.mix_a.ptr;
            let mut mo = mid_ptr;
            let mut in_dim: i32 = Q4_HC_D as i32;
            let mut args: [*mut c_void; 4] = [
                (&mut xin as *mut CUdeviceptr).cast(),
                (&mut wa as *mut CUdeviceptr).cast(),
                (&mut mo as *mut CUdeviceptr).cast(),
                (&mut in_dim as *mut i32).cast(),
            ];
            self.launch(self.fns.loop_lowrank_a, 128, b as u32, 256, &mut args)?;
        }
        {
            let mut hco = hc_ptr;
            let mut mi = mid_ptr;
            let mut wb = mx.mix_b_t.ptr;
            let mut opd = gates.mixer_opd[mix_slot].ptr;
            let mut gam = gates.mixer_gamma[mix_slot].ptr;
            let mut cp = copy_dst;
            let mut drm: i32 = if ad.delta_rms_match { 1 } else { 0 };
            let mut args: [*mut c_void; 7] = [
                (&mut hco as *mut CUdeviceptr).cast(),
                (&mut mi as *mut CUdeviceptr).cast(),
                (&mut wb as *mut CUdeviceptr).cast(),
                (&mut opd as *mut CUdeviceptr).cast(),
                (&mut gam as *mut CUdeviceptr).cast(),
                (&mut cp as *mut CUdeviceptr).cast(),
                (&mut drm as *mut i32).cast(),
            ];
            self.launch(self.fns.loop_mixer_finalize, 4, b as u32, 256, &mut args)
        }
    }

    /// Configure temperature (`0.0` = `0-ULP` greedy), `top_p` nucleus (`0.0..=1.0`), and deterministic `seed`.
    pub fn set_sampling(&mut self, temp: f32, top_p: f32, seed: u64) {
        let eff_temp = if temp.is_finite() && temp > 0.0 {
            temp
        } else {
            0.0
        };
        let eff_top_p = if top_p.is_finite() {
            top_p.clamp(1e-4, 1.0)
        } else {
            1.0
        };
        let mode_changed = (self.sampling_temp > 0.0) != (eff_temp > 0.0);
        self.sampling_temp = eff_temp;
        self.sampling_top_p = eff_top_p;
        self.sampling_seed = seed;
        if let Some(df2) = &mut self.dflash2 {
            df2.sampling_temp = eff_temp;
            df2.sampling_top_p = eff_top_p;
            df2.sampling_seed = seed;
        }
        if mode_changed {
            self.decode_graph_logits = [None, None];
            if let Some(snap) = &mut self.verify_snap {
                snap.clear_graphs();
            }
        }
    }

    /// Configure sampling `top_k` (`1..=64`, Issue `#816`). Clears cached decode/verify CUDA Graphs
    /// when `K` changes so greedy and `(M, K)` Top-K graphs remain strictly isolated.
    pub fn set_sampling_top_k(&mut self, top_k: usize) {
        let eff_k = top_k.clamp(1, cert_head::Q4_CH_TOPK_MAX);
        if self.sampling_top_k != eff_k {
            self.sampling_top_k = eff_k;
            self.decode_graph_logits = [None, None];
            if let Some(snap) = &mut self.verify_snap {
                snap.clear_graphs();
            }
        }
    }

    /// Enable or disable lossless `0-ULP` Top-K Cauchy-Schwarz Certified LM Head (`Issue #816`).
    /// Clears cached decode/verify CUDA Graphs whenever toggled.
    pub fn set_cert_head_topk(&mut self, enabled: bool) {
        if self.cert_head_topk != enabled {
            self.cert_head_topk = enabled;
            self.decode_graph_logits = [None, None];
            if let Some(snap) = &mut self.verify_snap {
                snap.clear_graphs();
            }
        }
    }

    #[inline]
    pub(crate) fn splitmix64_u01(seed: u64, salt: u64) -> f32 {
        let mut z = seed.wrapping_add(salt.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (((z >> 40) & 0xFF_FFFF) as f32) * (1.0 / 16_777_216.0)
    }

    pub(crate) fn enqueue_sample_rows(
        &self,
        x_ptr: CUdeviceptr,
        logits_buf_ptr: CUdeviceptr,
        extra_ids_ptr: CUdeviceptr,
        b: usize,
        logits_ready: bool,
    ) -> Result<(), String> {
        let forbid_id = if self.forbid_thinking {
            crate::qwen_bpe::QWEN_TOK_THINK_OPEN as i32
        } else {
            -1
        };
        #[cfg(test)]
        if self.exact_cpu_topk_ref {
            if !logits_ready {
                self.lm_head_launch(x_ptr, logits_buf_ptr, b as i32)?;
            }
            self.ctx.sync_compute()?;
            let mut lgs = vec![0.0f32; b * Q4_VOCAB];
            let mut extra_h = vec![-1i32; b];
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyDtoH_v2)(
                        lgs.as_mut_ptr().cast(),
                        logits_buf_ptr,
                        b * Q4_VOCAB * 4,
                    ),
                    "DtoH(exact_cpu_topk_ref)",
                )?;
                if extra_ids_ptr != 0 {
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoH_v2)(
                            extra_h.as_mut_ptr().cast(),
                            extra_ids_ptr,
                            b * 4,
                        ),
                        "DtoH(extra_ids_ref)",
                    )?;
                }
            }
            let eff_k = self.sampling_top_k.clamp(1, 64);
            unsafe {
                let ids_base = self.h_sample_out.host_ptr as *mut i32;
                let lg_base = self.h_sample_out.host_ptr.add(16 * 65 * 4).cast::<f32>();
                for r in 0..b {
                    let row_ref = &lgs[r * Q4_VOCAB..(r + 1) * Q4_VOCAB];
                    let mut best: Vec<(f32, i32)> = Vec::with_capacity(eff_k + 1);
                    for (idx, &v) in row_ref.iter().enumerate() {
                        let id = idx as i32;
                        if id == forbid_id || !v.is_finite() {
                            continue;
                        }
                        let val = if v == 0.0 { 0.0f32 } else { v };
                        if best.len() < eff_k
                            || val > best[eff_k - 1].0
                            || (val == best[eff_k - 1].0 && id < best[eff_k - 1].1)
                        {
                            best.push((val, id));
                            best.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                            if best.len() > eff_k {
                                best.truncate(eff_k);
                            }
                        }
                    }
                    for j in 0..64 {
                        let (id, v) = if j < best.len() {
                            (best[j].1, best[j].0)
                        } else {
                            (-1, -1.0e30f32)
                        };
                        core::ptr::write_volatile(ids_base.add(r * 65 + j), id);
                        core::ptr::write_volatile(lg_base.add(r * 65 + j), v);
                    }
                    let ex = extra_h[r];
                    let ex_lg = if ex >= 0 && (ex as usize) < Q4_VOCAB && ex != forbid_id {
                        row_ref[ex as usize]
                    } else {
                        -1.0e30f32
                    };
                    core::ptr::write_volatile(ids_base.add(r * 65 + 64), ex);
                    core::ptr::write_volatile(lg_base.add(r * 65 + 64), ex_lg);
                }
            }
            return Ok(());
        }
        if !logits_ready && self.cert_head_topk && !self.certified_rounding {
            if let (Some(ch), DenseWeight::Bf16(w_buf)) = (&self.cert_head, &self.lm_head) {
                let eff_k = self.sampling_top_k.clamp(1, cert_head::Q4_CH_TOPK_MAX);
                if b > 0 && b <= ch.max_m() {
                    return ch.enqueue_topk(
                        &self.ctx,
                        self.ctx.compute_stream,
                        w_buf.ptr,
                        x_ptr,
                        b,
                        eff_k,
                        extra_ids_ptr,
                        self.h_sample_out.dev_ptr,
                        self.h_sample_out.dev_ptr + (16 * 65 * 4) as u64,
                        65,
                        forbid_id,
                    );
                }
            }
        }
        let (scan_lg_ptr, w_bf16_ptr, exact_lg_ptr) = if logits_ready {
            (logits_buf_ptr, 0u64, logits_buf_ptr)
        } else if {
            #[cfg(test)]
            let forced_dense = self.force_dense_sample;
            #[cfg(not(test))]
            let forced_dense = false;
            !forced_dense && !self.certified_rounding
        } && self.cert_head.is_some()
            && matches!(self.lm_head, DenseWeight::Bf16(_))
        {
            let ch = self.cert_head.as_ref().unwrap();
            let DenseWeight::Bf16(w_buf) = &self.lm_head else {
                unreachable!()
            };
            ch.enqueue_proxy_logits(
                &self.ctx,
                self.ctx.compute_stream,
                true,
                x_ptr,
                b,
                forbid_id,
            )?;
            (ch.d_hat_d_ptr(), w_buf.ptr, 0u64)
        } else {
            self.lm_head_launch(x_ptr, logits_buf_ptr, b as i32)?;
            (logits_buf_ptr, 0u64, logits_buf_ptr)
        };
        let mut lg = scan_lg_ptr;
        let mut po = self.d_sample_part.ptr;
        let mut fb = forbid_id;
        let mut a1: [*mut c_void; 3] = [
            (&mut lg as *mut CUdeviceptr).cast(),
            (&mut po as *mut CUdeviceptr).cast(),
            (&mut fb as *mut i32).cast(),
        ];
        self.launch_pdl(self.fns.sample_top64_part, 64, b as u32, 256, &mut a1)?;

        let mut wb = w_bf16_ptr;
        let mut xf = x_ptr;
        let mut elg = exact_lg_ptr;
        let mut eid = extra_ids_ptr;
        let mut oid = self.h_sample_out.dev_ptr;
        let mut olg = self.h_sample_out.dev_ptr + (16 * 65 * 4) as u64;
        let mut a2: [*mut c_void; 8] = [
            (&mut po as *mut CUdeviceptr).cast(),
            (&mut wb as *mut CUdeviceptr).cast(),
            (&mut xf as *mut CUdeviceptr).cast(),
            (&mut elg as *mut CUdeviceptr).cast(),
            (&mut eid as *mut CUdeviceptr).cast(),
            (&mut fb as *mut i32).cast(),
            (&mut oid as *mut CUdeviceptr).cast(),
            (&mut olg as *mut CUdeviceptr).cast(),
        ];
        self.launch_pdl(self.fns.sample_top64_exact, 1, b as u32, 256, &mut a2)
    }

    #[allow(clippy::type_complexity)]
    pub(crate) fn build_target_pmf_from_pinned(
        &self,
        row: usize,
    ) -> (Vec<(u32, f32)>, Option<(u32, f32)>) {
        let mut raw_pairs: Vec<(u32, f32)> = Vec::with_capacity(65);
        unsafe {
            let ids_base = (self.h_sample_out.host_ptr as *const i32).add(row * 65);
            let lg_base = self
                .h_sample_out
                .host_ptr
                .add(16 * 65 * 4)
                .cast::<f32>()
                .add(row * 65);
            for k in 0..self.sampling_top_k.clamp(1, 64) {
                let id = core::ptr::read_volatile(ids_base.add(k));
                let lg = core::ptr::read_volatile(lg_base.add(k));
                if (0..Q4_VOCAB as i32).contains(&id) && lg > -1.0e29 {
                    raw_pairs.push((id as u32, lg));
                }
            }
            let extra_id = core::ptr::read_volatile(ids_base.add(64));
            let extra_lg = core::ptr::read_volatile(lg_base.add(64));
            if (0..Q4_VOCAB as i32).contains(&extra_id)
                && extra_lg > -1.0e29
                && !raw_pairs.iter().any(|&(tid, _)| tid == extra_id as u32)
            {
                raw_pairs.push((extra_id as u32, extra_lg));
            }
            raw_pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            if raw_pairs.is_empty() {
                return (vec![(0, 1.0)], None);
            }
            let inv_t = (1.0f64 / (self.sampling_temp.max(1e-5) as f64)).min(1e5);
            let max_lg = raw_pairs[0].1 as f64;
            let mut probs: Vec<(u32, f64)> = raw_pairs
                .iter()
                .map(|&(id, lg)| (id, ((lg as f64 - max_lg) * inv_t).exp()))
                .collect();
            let sum_all: f64 = probs.iter().map(|x| x.1).sum();
            if sum_all > 0.0 {
                for p in &mut probs {
                    p.1 /= sum_all;
                }
            }
            let top_p = self.sampling_top_p.clamp(1e-4, 1.0) as f64;
            let mut cum = 0.0f64;
            let mut kept: Vec<(u32, f64)> = Vec::with_capacity(probs.len());
            for (idx, &(id, p)) in probs.iter().enumerate() {
                if idx == 0 || cum < top_p {
                    kept.push((id, p));
                    cum += p;
                } else {
                    break;
                }
            }
            let kept_sum: f64 = kept.iter().map(|x| x.1).sum();
            let out_pmf: Vec<(u32, f32)> = kept
                .into_iter()
                .map(|(id, p)| (id, (p / kept_sum.max(1e-20)) as f32))
                .collect();
            let extra_opt = if (0..Q4_VOCAB as i32).contains(&extra_id) {
                let ep = out_pmf
                    .iter()
                    .find(|&&(tid, _)| tid == extra_id as u32)
                    .map_or(0.0f32, |&(_, p)| p);
                Some((extra_id as u32, ep))
            } else {
                None
            };
            (out_pmf, extra_opt)
        }
    }

    pub(crate) fn sample_row_from_pinned(&self, row: usize, step_pos: usize) -> u32 {
        let (pmf, _) = self.build_target_pmf_from_pinned(row);
        let u = Self::splitmix64_u01(
            self.sampling_seed,
            (step_pos as u64).wrapping_add(0x517C_C1B7),
        );
        let mut run = 0.0f32;
        for (i, &(id, p)) in pmf.iter().enumerate() {
            run += p;
            if u < run || i + 1 == pmf.len() {
                return id;
            }
        }
        pmf[0].0
    }

    /// Toggle `enable_thinking: false` / `reasoning_effort: "off"` thinking-opener suppression (`#497`).
    /// Invalidates cached decode/verify CUDA Graphs whenever the mask state changes so `forbid == false`
    /// remains a 100% `0-ULP` zero-overhead no-op.
    pub fn set_forbid_thinking(&mut self, forbid: bool) {
        self.slot_masks.forbid_thinking[0] = forbid;
        if self.forbid_thinking != forbid {
            self.forbid_thinking = forbid;
            self.decode_graph_logits = [None, None];
            if let Some(snap) = &mut self.verify_snap {
                snap.clear_graphs();
            }
        }
    }

    /// Enable or disable CUDA Graph capture/replay for single-slot decode (e.g. `--no-graph`
    /// during per-layer NVTX `nsys` profiling; `0-ULP` bit-for-bit identical).
    pub fn set_use_graph(&mut self, use_graph: bool) {
        self.graph_capture_failed = !use_graph;
        if !use_graph {
            self.decode_graph_logits = [None, None];
            self.decode_graph_nologits = [None, None];
            self.decode_prefix_graph = [None, None];
            if let Some(snap) = &mut self.verify_snap {
                snap.clear_graphs();
            }
        }
    }

    /// Upload a packed `uint32_t` vocabulary `AllowBitset` (`Grammar` / `tool_choice`, `Issue #498`).
    /// Binds this engine's CUDA primary context to the calling OS thread (`cuCtxSetCurrent`, `#1032`).
    /// Prevents `CUDA_ERROR_INVALID_CONTEXT` (201) when a fresh HTTP worker thread hits a strict
    /// prefix reuse or checkpoint path without calling `reset_slot`.
    #[inline]
    pub fn bind_current(&self) -> Result<(), String> {
        self.ctx.bind_current()
    }

    /// Returns `true` if `slot` has executed at least one decode step (`forward_token` /
    /// `spec_decode_step` / multi-slot decode) since its last reset or checkpoint restore (`#1032`).
    #[inline]
    pub fn slot_has_decode_tokens(&self, slot: usize) -> bool {
        if slot == 0 {
            self.has_decode_tokens
        } else {
            self.extra_slots
                .get(slot - 1)
                .is_none_or(|s| s.has_decode_tokens)
        }
    }

    /// Reuses a persistent `31,040 B` device buffer so dynamic per-token bitset updates preserve
    /// captured CUDA Graphs and incur `0 B` VRAM growth across arbitrarily many decode cycles.
    pub fn set_allow_bitset(&mut self, bitset: &crate::grammar::AllowBitset) -> Result<(), String> {
        self.ctx.bind_current()?;
        if bitset.n_vocab() != Q4_VOCAB {
            return Err(format!(
                "AllowBitset vocab {} != Q4_VOCAB {Q4_VOCAB}",
                bitset.n_vocab()
            ));
        }
        let byte_len = bitset.byte_len();
        if self.d_allow_bitset.is_none() {
            self.d_allow_bitset = Some(DeviceBuf::alloc_zeroed(&self.ctx, byte_len)?);
        }
        if self.d_logits_dirty_allow_bitset.is_none() {
            self.d_logits_dirty_allow_bitset = Some(DeviceBuf::alloc_zeroed(&self.ctx, byte_len)?);
        }
        let dst = self.d_allow_bitset.as_ref().unwrap().ptr;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    dst,
                    bitset.as_u32_slice().as_ptr().cast(),
                    byte_len,
                    self.ctx.compute_stream,
                ),
                "cuMemcpyHtoDAsync(q4_allow_bitset)",
            )?;
        }
        if !self.allow_bitset_active {
            self.allow_bitset_active = true;
            self.decode_graph_logits = [None, None];
            if let Some(snap) = &mut self.verify_snap {
                snap.clear_graphs();
            }
        }
        Ok(())
    }

    /// Disable active `AllowBitset` masking (`0-ULP` no-op restored).
    pub fn clear_allow_bitset(&mut self) {
        if self.allow_bitset_active {
            self.allow_bitset_active = false;
            self.decode_graph_logits = [None, None];
            if let Some(snap) = &mut self.verify_snap {
                snap.clear_graphs();
            }
        }
    }

    /// Apply `forbid_thinking` (`#497`) and/or `AllowBitset` (`Grammar`/`tool_choice`, `#498`) across
    /// `rows` `[rows, Q4_VOCAB]` logit rows (`0-ULP` zero-overhead no-op when both are inactive).
    pub(crate) fn mask_think_open_if_forbidden(
        &self,
        logits_ptr: CUdeviceptr,
        rows: usize,
    ) -> Result<(), String> {
        if self.allow_bitset_active {
            if let Some(ref db) = self.d_allow_bitset {
                let mut lg = logits_ptr;
                let mut aw = db.ptr;
                let mut args: [*mut c_void; 2] = [
                    (&mut lg as *mut CUdeviceptr).cast(),
                    (&mut aw as *mut CUdeviceptr).cast(),
                ];
                self.launch(
                    self.fns.mask_logits_allow_bitset,
                    (Q4_VOCAB / 256) as u32,
                    rows as u32,
                    256,
                    &mut args,
                )?;
            }
        }
        if !self.forbid_thinking {
            return Ok(());
        }
        let neg_inf_src = unsafe { self.h_step_meta.host_ptr.add(8).cast() };
        for r in 0..rows {
            let dst = logits_ptr
                + ((r * Q4_VOCAB + crate::qwen_bpe::QWEN_TOK_THINK_OPEN as usize) * 4) as u64;
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                        dst,
                        neg_inf_src,
                        4,
                        self.ctx.compute_stream,
                    ),
                    "cuMemcpyHtoDAsync(mask_think_open)",
                )?;
            }
        }
        Ok(())
    }

    pub fn launch_pf_embed_hc4_rows_mode(
        &self,
        tok_ids_ptr: CUdeviceptr,
        out_hc_ptr: CUdeviceptr,
        seq_len: usize,
        out_bf16: bool,
    ) -> Result<(), String> {
        let mut off = 0usize;
        let max_gy = crate::generated_spec::CUDA_MAX_GRID_YZ as usize;
        let elem_bytes = if out_bf16 { 2usize } else { 4usize };
        while off < seq_len {
            let step = (seq_len - off).min(max_gy);
            let mut emb = self.embed_tokens.dev_ptr();
            let mut tids = tok_ids_ptr + (off * 4) as u64;
            let mut out = out_hc_ptr + (off * Q4_HC_D * elem_bytes) as u64;
            let mut bb = (step as i32) | if out_bf16 { 0x4000_0000 } else { 0 };
            let mut args: [*mut c_void; 4] = [
                (&mut emb as *mut CUdeviceptr).cast(),
                (&mut tids as *mut CUdeviceptr).cast(),
                (&mut out as *mut CUdeviceptr).cast(),
                (&mut bb as *mut i32).cast(),
            ];
            self.launch(
                self.fns.pf_embed_hc4,
                (Q4_D / 256) as u32,
                step as u32,
                256,
                &mut args,
            )?;
            off += step;
        }
        Ok(())
    }

    /// Chunked Batched Embedding `q4_pf_embed_hc4` obeying `grid.y <= CUDA_MAX_GRID_YZ` (`65,535`,
    /// `Issue #497` / `basalt#1316`) for arbitrarily long `> 64K` (`<= 1M`) sequences.
    pub fn launch_pf_embed_hc4_rows(
        &self,
        tok_ids_ptr: CUdeviceptr,
        out_hc_ptr: CUdeviceptr,
        seq_len: usize,
    ) -> Result<(), String> {
        self.launch_pf_embed_hc4_rows_mode(tok_ids_ptr, out_hc_ptr, seq_len, false)
    }

    #[track_caller]
    pub(crate) fn launch(
        &self,
        func: VerifiedCuFunction,
        gx: u32,
        gy: u32,
        bx: u32,
        args: &mut [*mut c_void],
    ) -> Result<(), String> {
        self.launch_3d(func, gx, gy, 1, bx, args)
    }

    #[track_caller]
    pub(crate) fn launch_pdl(
        &self,
        func: VerifiedCuFunction,
        gx: u32,
        gy: u32,
        bx: u32,
        args: &mut [*mut c_void],
    ) -> Result<(), String> {
        if self.ctx.api.cuLaunchKernelEx.is_some() {
            let contract = func.build_contract((gx, gy, 1), bx, 0, false)?;
            return crate::cuda_ffi::launch_pdl_3d_with_contract(
                &self.ctx,
                self.ctx.compute_stream,
                func.func,
                contract,
                args,
            );
        }
        self.launch_3d(func, gx, gy, 1, bx, args)
    }

    /// Wave-adaptive QSA Top-512 launcher (`#1209`, clean-room `basalt#3248`).
    /// Picks the largest `CL_N ∈ {8, 4, 2}` whose 1-wave active cluster capacity holds `nq`,
    /// falling back to `1-CTA` `q4_pf_qsa_select_top512_fast` when short-context, overloaded,
    /// or missing cluster support.
    #[track_caller]
    pub(crate) fn launch_qsa_select_top512(
        &self,
        nq: u32,
        max_blocks: usize,
        args: &mut [*mut c_void],
    ) -> Result<(), String> {
        let (cap8, cap4, cap2) = self.fns.qsa_cluster_caps;
        let has_ex = self.ctx.api.cuLaunchKernelEx.is_some();
        let cl_n = if has_ex && self.ctx.cluster_launch_supported {
            crate::generated_low_ir::select_qsa_cluster_width_1209_ir(
                nq as u64,
                max_blocks as u64,
                cap8 as u64,
                cap4 as u64,
                cap2 as u64,
                false,
            ) as u32
        } else {
            1
        };
        let cluster_fn = match cl_n {
            8 => self.fns.pf_qsa_select_top512_cluster_8,
            4 => self.fns.pf_qsa_select_top512_cluster_4,
            2 => self.fns.pf_qsa_select_top512_cluster_2,
            _ => None,
        };
        if let Some(f) = cluster_fn {
            return crate::cuda_ffi::launch_pdl_cluster_3d(
                &self.ctx,
                self.ctx.compute_stream,
                f.func,
                (cl_n, nq, 1),
                cl_n,
                256,
                0,
                args,
            );
        }
        self.launch_pdl(self.fns.pf_qsa_select_top512_fast, 1, nq, 256, args)
    }

    #[track_caller]
    pub(crate) fn launch_pdl_3d(
        &self,
        func: VerifiedCuFunction,
        gx: u32,
        gy: u32,
        gz: u32,
        bx: u32,
        args: &mut [*mut c_void],
    ) -> Result<(), String> {
        if self.ctx.api.cuLaunchKernelEx.is_some() {
            let contract = func.build_contract((gx, gy, gz), bx, 0, false)?;
            return crate::cuda_ffi::launch_pdl_3d_with_contract(
                &self.ctx,
                self.ctx.compute_stream,
                func.func,
                contract,
                args,
            );
        }
        self.launch_3d(func, gx, gy, gz, bx, args)
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    #[track_caller]
    pub(crate) fn launch_pdl_dyn(
        &self,
        func: VerifiedCuFunction,
        gx: u32,
        gy: u32,
        bx: u32,
        dyn_smem_bytes: u32,
        opt_in_max_smem: bool,
        args: &mut [*mut c_void],
    ) -> Result<(), String> {
        if self.ctx.api.cuLaunchKernelEx.is_some() {
            let contract = func.build_contract((gx, gy, 1), bx, dyn_smem_bytes, opt_in_max_smem)?;
            return crate::cuda_ffi::launch_pdl_3d_with_contract(
                &self.ctx,
                self.ctx.compute_stream,
                func.func,
                contract,
                args,
            );
        }
        self.launch_dyn(func, gx, gy, bx, dyn_smem_bytes, opt_in_max_smem, args)
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    #[track_caller]
    pub(crate) fn launch_dyn(
        &self,
        func: VerifiedCuFunction,
        gx: u32,
        gy: u32,
        bx: u32,
        dyn_smem_bytes: u32,
        opt_in_max_smem: bool,
        args: &mut [*mut c_void],
    ) -> Result<(), String> {
        let loc = core::panic::Location::caller();
        let _contract = func.build_contract((gx, gy, 1), bx, dyn_smem_bytes, opt_in_max_smem)?;
        unsafe {
            check_cu(
                (self.ctx.api.cuLaunchKernel)(
                    func.func,
                    gx,
                    gy,
                    1,
                    bx,
                    1,
                    1,
                    dyn_smem_bytes,
                    self.ctx.compute_stream,
                    args.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                &format!(
                    "cuLaunchKernel(qwen4_dyn @ {}:{}, gx={gx}, gy={gy}, bx={bx}, smem={dyn_smem_bytes})",
                    loc.file(),
                    loc.line()
                ),
            )
        }
    }

    #[track_caller]
    pub(crate) fn launch_3d(
        &self,
        func: VerifiedCuFunction,
        gx: u32,
        gy: u32,
        gz: u32,
        bx: u32,
        args: &mut [*mut c_void],
    ) -> Result<(), String> {
        let loc = core::panic::Location::caller();
        let _contract = func.build_contract((gx, gy, gz), bx, 0, false)?;
        unsafe {
            check_cu(
                (self.ctx.api.cuLaunchKernel)(
                    func.func,
                    gx,
                    gy,
                    gz,
                    bx,
                    1,
                    1,
                    0,
                    self.ctx.compute_stream,
                    args.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                &format!(
                    "cuLaunchKernel(qwen4 @ {}:{}, gx={gx}, gy={gy}, gz={gz}, bx={bx})",
                    loc.file(),
                    loc.line()
                ),
            )
        }
    }

    pub(crate) fn gemv(
        &self,
        w: CUdeviceptr,
        x: CUdeviceptr,
        y: CUdeviceptr,
        rows: i32,
        cols: i32,
        post_op: i32,
    ) -> Result<(), String> {
        let mut w = w;
        let mut x = x;
        let mut y = y;
        let mut r = rows;
        let mut c = cols;
        let mut po = post_op;
        let mut args: [*mut c_void; 6] = [
            (&mut w as *mut CUdeviceptr).cast(),
            (&mut x as *mut CUdeviceptr).cast(),
            (&mut y as *mut CUdeviceptr).cast(),
            (&mut r as *mut i32).cast(),
            (&mut c as *mut i32).cast(),
            (&mut po as *mut i32).cast(),
        ];
        if rows <= 512 && cols >= 2048 {
            self.launch(self.fns.bf16_gemv_small, rows as u32, 1, 256, &mut args)
        } else {
            self.launch(
                self.fns.bf16_gemv,
                (rows as u32).div_ceil(8),
                1,
                256,
                &mut args,
            )
        }
    }

    pub(crate) fn gemv_dense(
        &self,
        w: &DenseWeight,
        x: CUdeviceptr,
        y: CUdeviceptr,
        rows: i32,
        cols: i32,
        post_op: i32,
    ) -> Result<(), String> {
        match w {
            DenseWeight::Bf16(buf) => self.gemv(buf.ptr, x, y, rows, cols, post_op),
            DenseWeight::Q8 { data, scales } => {
                let mut w_ptr = data.ptr;
                let mut sc_ptr = scales.ptr;
                let mut x = x;
                let mut y = y;
                let mut r = rows;
                let mut c = cols;
                let mut po = post_op;
                let mut args: [*mut c_void; 7] = [
                    (&mut w_ptr as *mut CUdeviceptr).cast(),
                    (&mut sc_ptr as *mut CUdeviceptr).cast(),
                    (&mut x as *mut CUdeviceptr).cast(),
                    (&mut y as *mut CUdeviceptr).cast(),
                    (&mut r as *mut i32).cast(),
                    (&mut c as *mut i32).cast(),
                    (&mut po as *mut i32).cast(),
                ];
                self.launch(
                    self.fns.q8_gemv,
                    (rows as u32).div_ceil(8),
                    1,
                    256,
                    &mut args,
                )
            }
            DenseWeight::BlockQuant(bq) => {
                self.gemv_bq_launch(bq, x, 0, 0, y, rows, cols, 1, post_op)
            }
        }
    }

    #[inline]
    pub(crate) fn observe_tok_slice(&self, toks: &[u32]) {
        if !self.has_multilingual_tok.get() && toks.iter().any(|&t| (100_352..247_936).contains(&t))
        {
            self.has_multilingual_tok.set(true);
        }
    }

    pub(crate) fn run_hc_norm(
        &self,
        hc: &HyperConnGpu,
        branch: CUdeviceptr,
        inj: CUdeviceptr,
    ) -> Result<(), String> {
        let (fuse_q, is_fp8) = match &hc.mix_down {
            DenseWeight::BlockQuant(bq) => (true, bq.fmt == dense_quant::Q4DenseFmt::Fp8),
            _ => (false, false),
        };
        let mut st = self.d_hc.ptr;
        let mut br = branch;
        let mut ij = inj;
        let mut gm = hc.hc_norm.ptr;
        let mut dst = self.d_hc_norm.ptr;
        let mut zc = self.zero_centered | if is_fp8 { 2 } else { 0 };
        let mut xqo = if fuse_q { self.d_flist_xq.ptr } else { 0 };
        let mut xsco = if fuse_q { self.d_flist_xsc.ptr } else { 0 };
        let mut args: [*mut c_void; 8] = [
            (&mut st as *mut CUdeviceptr).cast(),
            (&mut br as *mut CUdeviceptr).cast(),
            (&mut ij as *mut CUdeviceptr).cast(),
            (&mut gm as *mut CUdeviceptr).cast(),
            (&mut dst as *mut CUdeviceptr).cast(),
            (&mut zc as *mut i32).cast(),
            (&mut xqo as *mut CUdeviceptr).cast(),
            (&mut xsco as *mut CUdeviceptr).cast(),
        ];
        self.launch_pdl(self.fns.hc_norm4, 4, 1, 256, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gemv_small_pair(
        &self,
        wa: CUdeviceptr,
        wb: CUdeviceptr,
        x: CUdeviceptr,
        ya: CUdeviceptr,
        yb: CUdeviceptr,
        rows_a: i32,
        rows_b: i32,
        cols: i32,
        post_op_a: i32,
        post_op_b: i32,
    ) -> Result<(), String> {
        let mut wa = wa;
        let mut wb = wb;
        let mut x = x;
        let mut ya = ya;
        let mut yb = yb;
        let mut ra = rows_a;
        let mut rb = rows_b;
        let mut c = cols;
        let mut pa = post_op_a;
        let mut pb = post_op_b;
        let mut args: [*mut c_void; 10] = [
            (&mut wa as *mut CUdeviceptr).cast(),
            (&mut wb as *mut CUdeviceptr).cast(),
            (&mut x as *mut CUdeviceptr).cast(),
            (&mut ya as *mut CUdeviceptr).cast(),
            (&mut yb as *mut CUdeviceptr).cast(),
            (&mut ra as *mut i32).cast(),
            (&mut rb as *mut i32).cast(),
            (&mut c as *mut i32).cast(),
            (&mut pa as *mut i32).cast(),
            (&mut pb as *mut i32).cast(),
        ];
        self.launch_pdl(
            self.fns.bf16_gemv_small_pair,
            (rows_a + rows_b) as u32,
            1,
            256,
            &mut args,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_hc_bq_b(
        &self,
        md: &dense_quant::BlockQuantGpu,
        mu: &dense_quant::BlockQuantGpu,
        block_inj: Option<&DeviceBuf>,
        hc_norm_ptr: CUdeviceptr,
        hc_low_ptr: CUdeviceptr,
        hc_inj_ptr: CUdeviceptr,
        out_x_ptr: CUdeviceptr,
        b: i32,
    ) -> Result<(), String> {
        let want_fmt = if md.fmt == dense_quant::Q4DenseFmt::Fp8 {
            3i32
        } else {
            0i32
        };
        let (xq_pre, xsc_pre) = if hc_norm_ptr == self.d_hc_norm.ptr {
            (self.d_flist_xq.ptr, self.d_flist_xsc.ptr)
        } else if let Some(pf) = self.pf_scratch.as_ref() {
            if pf.x_q8_src.get() == hc_norm_ptr && pf.x_quant_fmt.get() == want_fmt {
                pf.x_q8_src.set(0);
                pf.x_quant_fmt.set(-1);
                (pf.flist_xq.ptr, pf.flist_xsc.ptr)
            } else if md.fmt == dense_quant::Q4DenseFmt::Fp8 {
                let mut xi = hc_norm_ptr;
                let mut xq = pf.flist_xq.ptr;
                let mut xs = pf.flist_xsc.ptr;
                let mut cols = Q4_HC_D as i32;
                let mut qa: [*mut c_void; 4] = [
                    (&mut xi as *mut CUdeviceptr).cast(),
                    (&mut xq as *mut CUdeviceptr).cast(),
                    (&mut xs as *mut CUdeviceptr).cast(),
                    (&mut cols as *mut i32).cast(),
                ];
                self.launch(
                    self.fns.pf_fp8_quant_act,
                    ((Q4_HC_D / 128) as u32).div_ceil(8),
                    b as u32,
                    256,
                    &mut qa,
                )?;
                pf.x_q8_src.set(0);
                pf.x_quant_fmt.set(-1);
                (pf.flist_xq.ptr, pf.flist_xsc.ptr)
            } else if b > 1 {
                let mut xi = hc_norm_ptr;
                let mut xq = pf.flist_xq.ptr;
                let mut xs = pf.flist_xsc.ptr;
                let mut cols = Q4_HC_D as i32;
                let mut qa: [*mut c_void; 4] = [
                    (&mut xi as *mut CUdeviceptr).cast(),
                    (&mut xq as *mut CUdeviceptr).cast(),
                    (&mut xs as *mut CUdeviceptr).cast(),
                    (&mut cols as *mut i32).cast(),
                ];
                self.launch_pdl(
                    self.fns.bq_i8_quant_act_w8,
                    ((Q4_HC_D / 128) as u32).div_ceil(8),
                    b as u32,
                    256,
                    &mut qa,
                )?;
                pf.x_q8_src.set(0);
                pf.x_quant_fmt.set(-1);
                (pf.flist_xq.ptr, pf.flist_xsc.ptr)
            } else {
                (0, 0)
            }
        } else {
            (0, 0)
        };
        let gy = (b as u32).div_ceil(8);
        let gy16 = (b as u32).div_ceil(16);
        let fast_tc_hc = md.fmt == mu.fmt
            && matches!(
                md.fmt,
                dense_quant::Q4DenseFmt::Fp8 | dense_quant::Q4DenseFmt::Q8
            );
        if fast_tc_hc {
            let use_bm64 =
                b >= 32 && hc_norm_ptr != self.d_hc_norm.ptr && self.pf_scratch.is_some();
            let b_flagged = if md.fmt == dense_quant::Q4DenseFmt::Q8 {
                b | 0x4000_0000
            } else {
                b
            };
            let mut wdm = md.main.ptr;
            let mut wds = md.scales_f16.ptr;
            let mut inj = block_inj.map_or(0, |buf| buf.ptr);
            let mut hn = hc_norm_ptr;
            let mut xq = xq_pre;
            let mut xs = xsc_pre;
            let mut hl = hc_low_ptr;
            let mut hi = if inj != 0 { hc_inj_ptr } else { 0 };
            let mut bb = b_flagged;
            let mut a_dn: [*mut c_void; 9] = [
                (&mut wdm as *mut CUdeviceptr).cast(),
                (&mut wds as *mut CUdeviceptr).cast(),
                (&mut inj as *mut CUdeviceptr).cast(),
                (&mut hn as *mut CUdeviceptr).cast(),
                (&mut xq as *mut CUdeviceptr).cast(),
                (&mut xs as *mut CUdeviceptr).cast(),
                (&mut hl as *mut CUdeviceptr).cast(),
                (&mut hi as *mut CUdeviceptr).cast(),
                (&mut bb as *mut i32).cast(),
            ];
            let gx_dn = 256u32 + if inj != 0 && hi != 0 { 16 } else { 0 };
            let f_dn = if b <= 5 {
                self.fns.vf_fp8_hc_dn_sm9k
            } else {
                self.fns.vf_fp8_hc_down_inj_b8
            };
            self.launch_pdl(f_dn, gx_dn, gy16, 128, &mut a_dn)?;

            if use_bm64 {
                // Issue #730: Pre-reduce `hc_low [B, 8, 256]` ONCE into L2-hot `flist_xq`/`flist_xsc`
                // (`256x` less `hc_low` traffic) and launch `BM=64` weight-reuse `mix_up` (`100% 0-ULP`!).
                let pf = self.pf_scratch.as_ref().unwrap();
                let mut hl_q = hc_low_ptr;
                let mut xq_l = pf.flist_xq.ptr;
                let mut xsc_l = pf.flist_xsc.ptr;
                let mut hi_q = if block_inj.is_some() { hc_inj_ptr } else { 0 };
                let mut bb_q = b_flagged;
                let mut a_pre: [*mut c_void; 5] = [
                    (&mut hl_q as *mut CUdeviceptr).cast(),
                    (&mut xq_l as *mut CUdeviceptr).cast(),
                    (&mut xsc_l as *mut CUdeviceptr).cast(),
                    (&mut hi_q as *mut CUdeviceptr).cast(),
                    (&mut bb_q as *mut i32).cast(),
                ];
                self.launch_pdl(
                    self.fns.vf_fp8_hc_low_reduce_quant,
                    b as u32,
                    1,
                    64,
                    &mut a_pre,
                )?;

                let mut wum = mu.main.ptr;
                let mut wus = mu.scales_f16.ptr;
                let mut xq_u = pf.flist_xq.ptr;
                let mut xsc_u = pf.flist_xsc.ptr;
                let mut hn_u = hc_norm_ptr;
                let mut ox = out_x_ptr;
                let mut bb_u = b_flagged;
                let mut a_up: [*mut c_void; 7] = [
                    (&mut wum as *mut CUdeviceptr).cast(),
                    (&mut wus as *mut CUdeviceptr).cast(),
                    (&mut xq_u as *mut CUdeviceptr).cast(),
                    (&mut xsc_u as *mut CUdeviceptr).cast(),
                    (&mut hn_u as *mut CUdeviceptr).cast(),
                    (&mut ox as *mut CUdeviceptr).cast(),
                    (&mut bb_u as *mut i32).cast(),
                ];
                return self.launch_pdl(
                    self.fns.vf_fp8_hc_up_mix4_b64,
                    (Q4_D / 8) as u32,
                    (b as u32).div_ceil(64),
                    128,
                    &mut a_up,
                );
            }

            let mut wum = mu.main.ptr;
            let mut wus = mu.scales_f16.ptr;
            let mut hl_u = hc_low_ptr;
            let mut hn_u = hc_norm_ptr;
            let mut ox = out_x_ptr;
            let mut hi_u = if block_inj.is_some() { hc_inj_ptr } else { 0 };
            let mut bb_u = b_flagged;
            let mut a_up: [*mut c_void; 7] = [
                (&mut wum as *mut CUdeviceptr).cast(),
                (&mut wus as *mut CUdeviceptr).cast(),
                (&mut hl_u as *mut CUdeviceptr).cast(),
                (&mut hn_u as *mut CUdeviceptr).cast(),
                (&mut ox as *mut CUdeviceptr).cast(),
                (&mut hi_u as *mut CUdeviceptr).cast(),
                (&mut bb_u as *mut i32).cast(),
            ];
            return self.launch_pdl(
                if b <= 8 {
                    self.fns.vf_fp8_hc_up_sm7k
                } else {
                    self.fns.vf_fp8_hc_up_mix4_b8
                },
                (Q4_D / 8) as u32,
                gy16,
                128,
                &mut a_up,
            );
        }
        if b > 1 {
            self.gemv_bq_launch(
                md,
                hc_norm_ptr,
                xq_pre,
                xsc_pre,
                hc_low_ptr,
                Q4_HC_LOW as i32,
                Q4_HC_D as i32,
                b,
                1,
            )?;
            let inj = block_inj.map_or(0, |buf| buf.ptr);
            if inj != 0 && hc_inj_ptr != 0 {
                let mut w = inj;
                let mut x = hc_norm_ptr;
                let mut y = hc_inj_ptr;
                let mut r = 4i32;
                let mut c = Q4_HC_D as i32;
                let mut bb = b;
                let mut po = 0i32;
                let mut args: [*mut c_void; 7] = [
                    (&mut w as *mut CUdeviceptr).cast(),
                    (&mut x as *mut CUdeviceptr).cast(),
                    (&mut y as *mut CUdeviceptr).cast(),
                    (&mut r as *mut i32).cast(),
                    (&mut c as *mut i32).cast(),
                    (&mut bb as *mut i32).cast(),
                    (&mut po as *mut i32).cast(),
                ];
                self.launch(self.fns.bf16_gemv_small_b8, 4, gy, 256, &mut args)?;
            }
        } else {
            let mut wdm = md.main.ptr;
            let mut wda = md.aux.as_ref().map_or(0, |buf| buf.ptr);
            let mut wds = md.scales_f16.ptr;
            let mut inj = block_inj.map_or(0, |buf| buf.ptr);
            let mut hn = hc_norm_ptr;
            let mut xq = xq_pre;
            let mut xs = xsc_pre;
            let mut hl = hc_low_ptr;
            let mut hi = if inj != 0 { hc_inj_ptr } else { 0 };
            let mut bb = b;
            let mut fmt_d = md.fmt.as_kernel_fmt().unwrap_or(0);
            let mut a_dn: [*mut c_void; 11] = [
                (&mut wdm as *mut CUdeviceptr).cast(),
                (&mut wda as *mut CUdeviceptr).cast(),
                (&mut wds as *mut CUdeviceptr).cast(),
                (&mut inj as *mut CUdeviceptr).cast(),
                (&mut hn as *mut CUdeviceptr).cast(),
                (&mut xq as *mut CUdeviceptr).cast(),
                (&mut xs as *mut CUdeviceptr).cast(),
                (&mut hl as *mut CUdeviceptr).cast(),
                (&mut hi as *mut CUdeviceptr).cast(),
                (&mut bb as *mut i32).cast(),
                (&mut fmt_d as *mut i32).cast(),
            ];
            let gx_dn = 256u32 + if inj != 0 && hi != 0 { 2 } else { 0 };
            self.launch(self.fns.bq_hc_down_inj_b8, gx_dn, gy, 256, &mut a_dn)?;
        }
        {
            let mut wum = mu.main.ptr;
            let mut wua = mu.aux.as_ref().map_or(0, |buf| buf.ptr);
            let mut wus = mu.scales_f16.ptr;
            let mut hl = hc_low_ptr;
            let mut hn = hc_norm_ptr;
            let mut ox = out_x_ptr;
            let mut bb = b;
            let mut fmt_u = mu.fmt.as_kernel_fmt().unwrap_or(0);
            let mut a_up: [*mut c_void; 8] = [
                (&mut wum as *mut CUdeviceptr).cast(),
                (&mut wua as *mut CUdeviceptr).cast(),
                (&mut wus as *mut CUdeviceptr).cast(),
                (&mut hl as *mut CUdeviceptr).cast(),
                (&mut hn as *mut CUdeviceptr).cast(),
                (&mut ox as *mut CUdeviceptr).cast(),
                (&mut bb as *mut i32).cast(),
                (&mut fmt_u as *mut i32).cast(),
            ];
            self.launch(
                self.fns.bq_hc_up_mix4_b8,
                (Q4_D / 4) as u32,
                gy,
                128,
                &mut a_up,
            )
        }
    }

    #[allow(clippy::too_many_arguments, dead_code)]
    pub(crate) fn run_nvfp4_moe_mxf4_n8(
        &self,
        gate_up: CUdeviceptr,
        gate_up_sc: CUdeviceptr,
        gate_up_sc2: CUdeviceptr,
        down: CUdeviceptr,
        down_sc: CUdeviceptr,
        down_sc2: CUdeviceptr,
        x_ptr: CUdeviceptr,
        top8_ids_ptr: CUdeviceptr,
        top8_w_ptr: CUdeviceptr,
        exp_offsets_ptr: CUdeviceptr,
        exp_tok_ptr: CUdeviceptr,
        exp_slot_ptr: CUdeviceptr,
        mid_buf_ptr: CUdeviceptr,
        scratch_codes_ptr: CUdeviceptr, // >= `6960 * b` B (e.g. `d_qkv` for B=1 or `pf_qkv` for B>1)
        down_part_ptr: CUdeviceptr,
        sh_out_ptr: CUdeviceptr,
        sh_gate_ptr: CUdeviceptr,
        branch_out_ptr: CUdeviceptr,
        b: usize,
    ) -> Result<(), String> {
        let n_pairs = b * Q4_TOP_K;
        let max_units8 = if b == 1 {
            Q4_TOP_K as u32
        } else {
            n_pairs.min(Q4_EXP + (n_pairs >> 3)) as u32
        };
        let x_codes = scratch_codes_ptr;
        let x_sc = x_codes + (2048 * b) as u64;
        let x_gs = x_sc + (256 * b) as u64;
        let mid_codes = x_gs + ((16 * b).max(64)) as u64;
        let mid_sc = mid_codes + (4096 * b) as u64;
        let mid_gs = mid_sc + (512 * b) as u64;
        let (eff_eo, eff_et, eff_es) = if b == 1 {
            (0, top8_ids_ptr, 0)
        } else {
            let mut ids = top8_ids_ptr;
            let mut eo = exp_offsets_ptr;
            let mut et = exp_tok_ptr;
            let mut es = exp_slot_ptr;
            let mut pairs = n_pairs as i32;
            let mut ags: [*mut c_void; 5] = [
                (&mut ids as *mut CUdeviceptr).cast(),
                (&mut eo as *mut CUdeviceptr).cast(),
                (&mut et as *mut CUdeviceptr).cast(),
                (&mut es as *mut CUdeviceptr).cast(),
                (&mut pairs as *mut i32).cast(),
            ];
            self.launch_pdl(self.fns.pf_moe_group_sort, 1, 1, 256, &mut ags)?;
            (exp_offsets_ptr, exp_tok_ptr, exp_slot_ptr)
        };
        {
            let mut sp = x_ptr;
            let mut oc = x_codes;
            let mut os = x_sc;
            let mut og = x_gs;
            let mut nr = b as i32;
            let mut cl = Q4_D as i32;
            let mut bf = 0i32;
            let mut aq: [*mut c_void; 7] = [
                (&mut sp as *mut CUdeviceptr).cast(),
                (&mut oc as *mut CUdeviceptr).cast(),
                (&mut os as *mut CUdeviceptr).cast(),
                (&mut og as *mut CUdeviceptr).cast(),
                (&mut nr as *mut i32).cast(),
                (&mut cl as *mut i32).cast(),
                (&mut bf as *mut i32).cast(),
            ];
            self.launch_pdl(self.fns.pf_quant_nvfp4_2term, b as u32, 1, 128, &mut aq)?;
        }
        if b >= 64 {
            let est_u512 = (n_pairs.div_ceil(512) + Q4_EXP / 2) as u32;
            let up_p_ctas = (est_u512 * 8).min(self.sm_count).max(1);
            let mut gu = gate_up;
            let mut gusc = gate_up_sc;
            let mut gusc2 = gate_up_sc2;
            let mut xc = x_codes;
            let mut xs = x_sc;
            let mut xg = x_gs;
            let mut eo = eff_eo;
            let mut et = eff_et;
            let mut es = eff_es;
            let mut mb = mid_buf_ptr;
            let mut is_2t_up_i32 = 1i32;
            let mut slot_lut_ptr: CUdeviceptr = 0;
            let mut a1: [*mut c_void; 12] = [
                (&mut gu as *mut CUdeviceptr).cast(),
                (&mut gusc as *mut CUdeviceptr).cast(),
                (&mut gusc2 as *mut CUdeviceptr).cast(),
                (&mut xc as *mut CUdeviceptr).cast(),
                (&mut xs as *mut CUdeviceptr).cast(),
                (&mut xg as *mut CUdeviceptr).cast(),
                (&mut eo as *mut CUdeviceptr).cast(),
                (&mut et as *mut CUdeviceptr).cast(),
                (&mut es as *mut CUdeviceptr).cast(),
                (&mut mb as *mut CUdeviceptr).cast(),
                (&mut is_2t_up_i32 as *mut i32).cast(),
                (&mut slot_lut_ptr as *mut CUdeviceptr).cast(),
            ];
            self.launch_pdl_dyn(
                self.fns.pf_moe_nvfp4_up_w4a4_bm64,
                up_p_ctas,
                1,
                512,
                55_296,
                false,
                &mut a1,
            )?;
        } else {
            let mut gu = gate_up;
            let mut gusc = gate_up_sc;
            let mut gusc2 = gate_up_sc2;
            let mut xc = x_codes;
            let mut xs = x_sc;
            let mut xg = x_gs;
            let mut eo = eff_eo;
            let mut et = eff_et;
            let mut es = eff_es;
            let mut mb = mid_buf_ptr;
            let mut slot_lut_ptr: CUdeviceptr = 0;
            let mut a1: [*mut c_void; 11] = [
                (&mut gu as *mut CUdeviceptr).cast(),
                (&mut gusc as *mut CUdeviceptr).cast(),
                (&mut gusc2 as *mut CUdeviceptr).cast(),
                (&mut xc as *mut CUdeviceptr).cast(),
                (&mut xs as *mut CUdeviceptr).cast(),
                (&mut xg as *mut CUdeviceptr).cast(),
                (&mut eo as *mut CUdeviceptr).cast(),
                (&mut et as *mut CUdeviceptr).cast(),
                (&mut es as *mut CUdeviceptr).cast(),
                (&mut mb as *mut CUdeviceptr).cast(),
                (&mut slot_lut_ptr as *mut CUdeviceptr).cast(),
            ];
            self.launch_pdl(
                self.fns.vf_moe_nvfp4_up_mxf4_n8,
                (Q4_MOE_FF / 64) as u32,
                max_units8,
                128,
                &mut a1,
            )?;
        }
        {
            let mut sp = mid_buf_ptr;
            let mut oc = mid_codes;
            let mut os = mid_sc;
            let mut og = mid_gs;
            let mut nr = n_pairs as i32;
            let mut cl = Q4_MOE_FF as i32;
            let mut bf = 1i32;
            let mut aq: [*mut c_void; 7] = [
                (&mut sp as *mut CUdeviceptr).cast(),
                (&mut oc as *mut CUdeviceptr).cast(),
                (&mut os as *mut CUdeviceptr).cast(),
                (&mut og as *mut CUdeviceptr).cast(),
                (&mut nr as *mut i32).cast(),
                (&mut cl as *mut i32).cast(),
                (&mut bf as *mut i32).cast(),
            ];
            self.launch_pdl(
                self.fns.pf_quant_nvfp4_2term,
                (n_pairs as u32).div_ceil(4),
                1,
                128,
                &mut aq,
            )?;
        }
        if b >= 64 {
            let est_u512 = (n_pairs.div_ceil(512) + Q4_EXP / 2) as u32;
            let dn_p_ctas = (est_u512 * 16).min(self.sm_count.saturating_mul(2)).max(1);
            let mut dn = down;
            let mut dnsc = down_sc;
            let mut dnsc2 = down_sc2;
            let mut mc = mid_codes;
            let mut ms = mid_sc;
            let mut mg = mid_gs;
            let mut tw = top8_w_ptr;
            let mut eo = eff_eo;
            let mut et = eff_et;
            let mut es = eff_es;
            let mut bo = down_part_ptr;
            let mut is_2t_dn_i32 = 2i32;
            let mut bsc: CUdeviceptr = 0;
            let mut slot_lut_dn: CUdeviceptr = 0;
            let mut a2: [*mut c_void; crate::generated_spec::Q4_PF_MOE_DOWN_ARGS_1598_SSOT] = [
                (&mut dn as *mut CUdeviceptr).cast(),
                (&mut dnsc as *mut CUdeviceptr).cast(),
                (&mut dnsc2 as *mut CUdeviceptr).cast(),
                (&mut mc as *mut CUdeviceptr).cast(),
                (&mut ms as *mut CUdeviceptr).cast(),
                (&mut mg as *mut CUdeviceptr).cast(),
                (&mut tw as *mut CUdeviceptr).cast(),
                (&mut eo as *mut CUdeviceptr).cast(),
                (&mut et as *mut CUdeviceptr).cast(),
                (&mut es as *mut CUdeviceptr).cast(),
                (&mut bo as *mut CUdeviceptr).cast(),
                (&mut is_2t_dn_i32 as *mut i32).cast(),
                (&mut bsc as *mut CUdeviceptr).cast(),
                (&mut slot_lut_dn as *mut CUdeviceptr).cast(),
            ];
            self.launch_pdl(
                self.fns.pf_moe_nvfp4_down_w4a4_bm64,
                dn_p_ctas,
                1,
                256,
                &mut a2,
            )?;
        } else {
            let mut dn = down;
            let mut dnsc = down_sc;
            let mut mc = mid_codes;
            let mut ms = mid_sc;
            let mut mg = mid_gs;
            let mut eo = eff_eo;
            let mut et = eff_et;
            let mut es = eff_es;
            let mut bp = down_part_ptr;
            let mut slot_lut_ptr: CUdeviceptr = 0;
            let mut a2: [*mut c_void; 10] = [
                (&mut dn as *mut CUdeviceptr).cast(),
                (&mut dnsc as *mut CUdeviceptr).cast(),
                (&mut mc as *mut CUdeviceptr).cast(),
                (&mut ms as *mut CUdeviceptr).cast(),
                (&mut mg as *mut CUdeviceptr).cast(),
                (&mut eo as *mut CUdeviceptr).cast(),
                (&mut et as *mut CUdeviceptr).cast(),
                (&mut es as *mut CUdeviceptr).cast(),
                (&mut bp as *mut CUdeviceptr).cast(),
                (&mut slot_lut_ptr as *mut CUdeviceptr).cast(),
            ];
            self.launch_pdl(
                self.fns.vf_moe_nvfp4_down_mxf4_n8,
                (Q4_D / 64) as u32,
                max_units8,
                128,
                &mut a2,
            )?;
        }
        {
            let mut bp = down_part_ptr;
            let mut tw = top8_w_ptr;
            let mut ti = top8_ids_ptr;
            let mut dsc2 = down_sc2;
            let mut so = sh_out_ptr;
            let mut sg = sh_gate_ptr;
            let mut bo = branch_out_ptr;
            let mut a3: [*mut c_void; 7] = [
                (&mut bp as *mut CUdeviceptr).cast(),
                (&mut tw as *mut CUdeviceptr).cast(),
                (&mut ti as *mut CUdeviceptr).cast(),
                (&mut dsc2 as *mut CUdeviceptr).cast(),
                (&mut so as *mut CUdeviceptr).cast(),
                (&mut sg as *mut CUdeviceptr).cast(),
                (&mut bo as *mut CUdeviceptr).cast(),
            ];
            self.launch_pdl(
                self.fns.vf_moe_reduce8_shared,
                (Q4_D / 256) as u32,
                b as u32,
                256,
                &mut a3,
            )
        }
    }

    pub(crate) fn run_hc_mix(&self, hc: &HyperConnGpu) -> Result<(), String> {
        match (&hc.mix_down, &hc.mix_up) {
            (DenseWeight::Bf16(md_buf), DenseWeight::Bf16(mu_buf)) => {
                if let Some(inj_w) = &hc.block_inj {
                    // Fused mix_down[256] + block_inj[4] in 1 launch (Issue #491 Insight A, -80 launches/tok)
                    self.gemv_small_pair(
                        md_buf.ptr,
                        inj_w.ptr,
                        self.d_hc_norm.ptr,
                        self.d_hc_low.ptr,
                        self.d_hc_inj.ptr,
                        Q4_HC_LOW as i32,
                        4,
                        Q4_HC_D as i32,
                        1,
                        0,
                    )?;
                } else {
                    self.gemv(
                        md_buf.ptr,
                        self.d_hc_norm.ptr,
                        self.d_hc_low.ptr,
                        Q4_HC_LOW as i32,
                        Q4_HC_D as i32,
                        1,
                    )?;
                }
                let mut mu = mu_buf.ptr;
                let mut hl = self.d_hc_low.ptr;
                let mut hn = self.d_hc_norm.ptr;
                let mut out = self.d_x.ptr;
                let mut bb: i32 = 1;
                let mut args: [*mut c_void; 5] = [
                    (&mut mu as *mut CUdeviceptr).cast(),
                    (&mut hl as *mut CUdeviceptr).cast(),
                    (&mut hn as *mut CUdeviceptr).cast(),
                    (&mut out as *mut CUdeviceptr).cast(),
                    (&mut bb as *mut i32).cast(),
                ];
                self.launch(self.fns.hc_up_mix4_b8, (Q4_D / 8) as u32, 1, 256, &mut args)
            }
            (DenseWeight::BlockQuant(md), DenseWeight::BlockQuant(mu)) => self.run_hc_bq_b(
                md,
                mu,
                hc.block_inj.as_ref(),
                self.d_hc_norm.ptr,
                self.d_hc_low.ptr,
                self.d_hc_inj.ptr,
                self.d_x.ptr,
                1,
            ),
            _ => Err("unsupported mixed HyperConnGpu weight types".to_string()),
        }
    }

    pub(crate) fn upload_ple_embedding(&mut self, tok: u32) -> Result<(), String> {
        let s0 = tok as i64;
        let s1 = self.ple_prev1;
        let s2 = self.ple_prev2;
        self.ple_prev2 = self.ple_prev1;
        self.ple_prev1 = s0;

        let ple = self.layers[1].ple.as_ref().ok_or("missing L1 PLE")?;
        let m = ple.multipliers;
        let mut emb_f32 = [0.0f32; Q4_D];
        for h in 0..16usize {
            let mixed = if h < 8 {
                s0.wrapping_mul(m[0]) ^ s1.wrapping_mul(m[1])
            } else {
                s0.wrapping_mul(m[0]) ^ s1.wrapping_mul(m[1]) ^ s2.wrapping_mul(m[2])
            };
            let gid = mixed.rem_euclid(ple.head_sizes[h]) + ple.head_offsets[h];
            let shard_idx = (gid / Q4_PLE_SHARD_ROWS) as usize;
            let row_idx = (gid % Q4_PLE_SHARD_ROWS) as usize;
            ple.read_row_f32(
                &self.sharded,
                shard_idx,
                row_idx,
                &mut emb_f32[h * 128..(h + 1) * 128],
            )?;
        }
        unsafe {
            let dst = core::slice::from_raw_parts_mut(self.h_ple_emb.host_ptr as *mut f32, Q4_D);
            dst.copy_from_slice(&emb_f32);
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    self.d_ple_emb.ptr,
                    self.h_ple_emb.host_ptr.cast(),
                    Q4_D * 4,
                    self.ctx.compute_stream,
                ),
                "cuMemcpyHtoDAsync(ple_emb)",
            )
        }
    }

    /// Copy the latest `f32[248,320]` logits from GPU to host (for `eval-kld` / PPL / parity).
    /// Lazily materializes `d_logits` from `d_last_logits_x` (`0-ULP` exact) when Certified Head
    /// bypassed dense `lm_head` evaluation during intermediate greedy decode/verify steps (`#506`).
    pub fn read_logits(&self) -> Result<Vec<f32>, String> {
        self.ctx.bind_current()?;
        if self.logits_dirty.get() {
            self.lm_head_launch(self.d_last_logits_x.ptr, self.d_logits.ptr, 1)?;
            if self.logits_dirty_allow_bitset.get() {
                if let Some(ref db_snap) = self.d_logits_dirty_allow_bitset {
                    let mut lg = self.d_logits.ptr;
                    let mut aw = db_snap.ptr;
                    let mut args: [*mut c_void; 2] = [
                        (&mut lg as *mut CUdeviceptr).cast(),
                        (&mut aw as *mut CUdeviceptr).cast(),
                    ];
                    self.launch(
                        self.fns.mask_logits_allow_bitset,
                        (Q4_VOCAB / 256) as u32,
                        1,
                        256,
                        &mut args,
                    )?;
                }
            }
            if self.logits_dirty_forbid.get() {
                let neg_inf_src = unsafe { self.h_step_meta.host_ptr.add(8).cast() };
                let dst = self.d_logits.ptr
                    + ((crate::qwen_bpe::QWEN_TOK_THINK_OPEN as usize) * 4) as u64;
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                            dst,
                            neg_inf_src,
                            4,
                            self.ctx.compute_stream,
                        ),
                        "cuMemcpyHtoDAsync(lazy_mask_think_open)",
                    )?;
                }
            }
            self.logits_dirty.set(false);
            self.logits_dirty_forbid.set(false);
            self.logits_dirty_allow_bitset.set(false);
        }
        let mut out = vec![0.0f32; Q4_VOCAB];
        self.ctx.sync_compute()?;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoH_v2)(
                    out.as_mut_ptr().cast(),
                    self.d_logits.ptr,
                    Q4_VOCAB * 4,
                ),
                "cuMemcpyDtoH(qwen4_logits)",
            )?;
        }
        Ok(out)
    }

    /// StateTier (`arXiv:2612.07603`, Issue #554): Park all 30 GDN recurrent states from the
    /// active Running FP32 slot into a compact resting byte buffer (`RestingInt8ValueAxis` =
    /// `16,220,160 B` / `15.47 MiB` vs `62,914,560 B` / `60.0 MiB` FP32 = `-74.22%` / `3.88x`).
    pub fn park_gdn_states_resting(
        &self,
        mode: crate::sticky_slot::GdnRestQuantMode,
    ) -> Result<(Vec<u8>, f64), String> {
        self.ctx.bind_current()?;
        let t0 = std::time::Instant::now();
        let n_rows_per_layer: usize = 32 * 128; // 4096 value rows per GDN layer
        let cols: usize = 128;
        let gdn_layers = self
            .layers
            .iter()
            .filter(|l| matches!(l.attn, AttnLayerGpu::Gdn { .. }))
            .count();
        let layer_bytes = mode.compressed_bytes(n_rows_per_layer, cols);
        let mut out = vec![0u8; gdn_layers * layer_bytes];

        // Ensure all prior compute_stream & async commit_stream GDN updates have completed!
        self.sync_pending_gdn_commit()?;
        self.ctx.sync_compute()?;
        match mode {
            crate::sticky_slot::GdnRestQuantMode::ExactFp32 => {
                let mut idx = 0usize;
                for layer in &self.layers {
                    if let AttnLayerGpu::Gdn { ssm_state, .. } = &layer.attn {
                        unsafe {
                            check_cu(
                                (self.ctx.api.cuMemcpyDtoH_v2)(
                                    out[idx * layer_bytes..(idx + 1) * layer_bytes]
                                        .as_mut_ptr()
                                        .cast(),
                                    ssm_state.ptr,
                                    layer_bytes,
                                ),
                                "cuMemcpyDtoH(gdn_rest_fp32)",
                            )?;
                        }
                        idx += 1;
                    }
                }
            }
            crate::sticky_slot::GdnRestQuantMode::RestingInt8ValueAxis => {
                let q_bytes = n_rows_per_layer * cols; // 524,288 B/layer
                let d_all = DeviceBuf::alloc_zeroed(&self.ctx, gdn_layers * layer_bytes)?;
                let mut idx = 0usize;
                for layer in &self.layers {
                    if let AttnLayerGpu::Gdn { ssm_state, .. } = &layer.attn {
                        let base_ptr = d_all.ptr + (idx * layer_bytes) as u64;
                        let mut src = ssm_state.ptr;
                        let mut dq = base_ptr;
                        let mut dsc = base_ptr + q_bytes as u64;
                        let mut nr = n_rows_per_layer as i32;
                        let mut args: [*mut c_void; 4] = [
                            (&mut src as *mut CUdeviceptr).cast(),
                            (&mut dq as *mut CUdeviceptr).cast(),
                            (&mut dsc as *mut CUdeviceptr).cast(),
                            (&mut nr as *mut i32).cast(),
                        ];
                        self.launch(
                            self.fns.gdn_rest_quant_i8_vaxis,
                            (n_rows_per_layer / 8) as u32,
                            1,
                            256,
                            &mut args,
                        )?;
                        idx += 1;
                    }
                }
                // Wait for all 30 quant kernels on compute_stream BEFORE single contiguous D2H!
                self.ctx.sync_compute()?;
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoH_v2)(
                            out.as_mut_ptr().cast(),
                            d_all.ptr,
                            out.len(),
                        ),
                        "cuMemcpyDtoH(gdn_rest_i8_all)",
                    )?;
                }
            }
        }
        Ok((out, t0.elapsed().as_secs_f64() * 1000.0))
    }

    /// StateTier (`arXiv:2612.07603`, Issue #554): Restore a resting GDN snapshot back into the
    /// exact FP32 Running Slot (`q4_gdn_rest_dequant_i8_vaxis`), returning GPU restore time in ms.
    pub fn restore_gdn_states_resting(
        &self,
        blob: &[u8],
        mode: crate::sticky_slot::GdnRestQuantMode,
    ) -> Result<f64, String> {
        self.ctx.bind_current()?;
        let n_rows_per_layer: usize = 32 * 128;
        let cols: usize = 128;
        let gdn_layers = self
            .layers
            .iter()
            .filter(|l| matches!(l.attn, AttnLayerGpu::Gdn { .. }))
            .count();
        let layer_bytes = mode.compressed_bytes(n_rows_per_layer, cols);
        if blob.len() != gdn_layers * layer_bytes {
            return Err(format!(
                "StateTier restore blob size mismatch: got {}, expected {}",
                blob.len(),
                gdn_layers * layer_bytes
            ));
        }
        self.sync_pending_gdn_commit()?;

        self.ctx.sync_compute()?;
        let t0 = std::time::Instant::now();
        match mode {
            crate::sticky_slot::GdnRestQuantMode::ExactFp32 => {
                let mut idx = 0usize;
                for layer in &self.layers {
                    if let AttnLayerGpu::Gdn { ssm_state, .. } = &layer.attn {
                        unsafe {
                            check_cu(
                                (self.ctx.api.cuMemcpyHtoD_v2)(
                                    ssm_state.ptr,
                                    blob[idx * layer_bytes..(idx + 1) * layer_bytes]
                                        .as_ptr()
                                        .cast(),
                                    layer_bytes,
                                ),
                                "cuMemcpyHtoD(gdn_rest_fp32)",
                            )?;
                        }
                        idx += 1;
                    }
                }
            }
            crate::sticky_slot::GdnRestQuantMode::RestingInt8ValueAxis => {
                let q_bytes = n_rows_per_layer * cols;
                let sc_bytes = n_rows_per_layer * 4;
                // Stage all 30 compressed layers in a single contiguous H2D upload (15.47 MiB)
                // then launch 30 zero-SMEM dequant kernels without any host sync in between!
                let d_all = DeviceBuf::from_host_bytes(&self.ctx, blob)?;
                let mut idx = 0usize;
                for layer in &self.layers {
                    if let AttnLayerGpu::Gdn { ssm_state, .. } = &layer.attn {
                        let base_ptr = d_all.ptr + (idx * layer_bytes) as u64;
                        let mut sq = base_ptr;
                        let mut ssc = base_ptr + q_bytes as u64;
                        let mut dst = ssm_state.ptr;
                        let mut nr = n_rows_per_layer as i32;
                        let mut args: [*mut c_void; 4] = [
                            (&mut sq as *mut CUdeviceptr).cast(),
                            (&mut ssc as *mut CUdeviceptr).cast(),
                            (&mut dst as *mut CUdeviceptr).cast(),
                            (&mut nr as *mut i32).cast(),
                        ];
                        self.launch(
                            self.fns.gdn_rest_dequant_i8_vaxis,
                            (n_rows_per_layer / 8) as u32,
                            1,
                            256,
                            &mut args,
                        )?;
                        let _ = sc_bytes;
                        idx += 1;
                    }
                }
            }
        }
        self.ctx.sync_compute()?;
        Ok(t0.elapsed().as_secs_f64() * 1000.0)
    }

    /// Measure pure on-GPU (VRAM-resident Resting Pool -> Running Slot) dequant restore latency
    /// in milliseconds across all 30 GDN layers (zero PCIe transfer, single sync).
    pub fn bench_gdn_rest_dequant_gpu_ms(&self, repeats: usize) -> Result<f64, String> {
        let n_rows_per_layer: usize = 32 * 128;
        let cols: usize = 128;
        let q_bytes = n_rows_per_layer * cols;
        let sc_bytes = n_rows_per_layer * 4;
        let layer_bytes = q_bytes + sc_bytes;
        let gdn_layers = self
            .layers
            .iter()
            .filter(|l| matches!(l.attn, AttnLayerGpu::Gdn { .. }))
            .count();
        let d_rest = DeviceBuf::alloc_zeroed(&self.ctx, gdn_layers * layer_bytes)?;
        // Warmup + quantize current states into d_rest
        let mut idx = 0usize;
        for layer in &self.layers {
            if let AttnLayerGpu::Gdn { ssm_state, .. } = &layer.attn {
                let base_ptr = d_rest.ptr + (idx * layer_bytes) as u64;
                let mut src = ssm_state.ptr;
                let mut dq = base_ptr;
                let mut dsc = base_ptr + q_bytes as u64;
                let mut nr = n_rows_per_layer as i32;
                let mut args: [*mut c_void; 4] = [
                    (&mut src as *mut CUdeviceptr).cast(),
                    (&mut dq as *mut CUdeviceptr).cast(),
                    (&mut dsc as *mut CUdeviceptr).cast(),
                    (&mut nr as *mut i32).cast(),
                ];
                self.launch(
                    self.fns.gdn_rest_quant_i8_vaxis,
                    (n_rows_per_layer / 8) as u32,
                    1,
                    256,
                    &mut args,
                )?;
                idx += 1;
            }
        }
        self.ctx.sync_compute()?;

        let iters = repeats.max(1);
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            let mut idx = 0usize;
            for layer in &self.layers {
                if let AttnLayerGpu::Gdn { ssm_state, .. } = &layer.attn {
                    let base_ptr = d_rest.ptr + (idx * layer_bytes) as u64;
                    let mut sq = base_ptr;
                    let mut ssc = base_ptr + q_bytes as u64;
                    let mut dst = ssm_state.ptr;
                    let mut nr = n_rows_per_layer as i32;
                    let mut args: [*mut c_void; 4] = [
                        (&mut sq as *mut CUdeviceptr).cast(),
                        (&mut ssc as *mut CUdeviceptr).cast(),
                        (&mut dst as *mut CUdeviceptr).cast(),
                        (&mut nr as *mut i32).cast(),
                    ];
                    self.launch(
                        self.fns.gdn_rest_dequant_i8_vaxis,
                        (n_rows_per_layer / 8) as u32,
                        1,
                        256,
                        &mut args,
                    )?;
                    idx += 1;
                }
            }
        }
        self.ctx.sync_compute()?;
        Ok((t0.elapsed().as_secs_f64() * 1000.0) / (iters as f64))
    }
}

pub(crate) use cert_rounding::{
    check_gemv_bq_prequant_invariant, compact_16gb_allowed, fp8_e4m3_to_f32,
};
