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

mod align64_snap_1032;
mod bcast_884;
use align64_snap_1032::{Q4Align64SnapGpu, Q4Align64SnapMeta};
mod bevy_scheduler;
mod bounded_kv;
pub(crate) mod cert_head;
pub mod cert_rounding;
mod decode;
pub mod dense_quant;
mod gdn_qsa;
pub mod launch_registry;
#[path = "../qwen4_mtp.rs"]
mod mtp;
mod multiseq;
mod multiseq_verify;
mod ragged_prefill;
mod slot_masks_897;
pub(crate) use ragged_prefill::*;
mod weaver_tree;
pub use bevy_scheduler::BevyStats;
pub use cert_rounding::{Q4CertRoundingStats, Q4_KV_FLAG_INT_BASE2_MAX};
pub use gdn_qsa::{Q4Recp01CaptureBreakdown, Q4Recp01Fp32Strategy};
pub use weaver_tree::WeaverTreePlan;
#[cfg(test)]
mod cert_head_topk_816_tests;
#[cfg(test)]
mod engram_ssd_800_tests;
mod prefill;
mod spilled;
#[cfg(test)]
mod tests;
mod weights;

use spilled::{load_tier_buf, solve_qwen4_moe_residency, TierBuf};
use weights::{load_bf16_vram, load_dense};

pub const Q4_D: usize = 2048;
pub const Q4_HC_D: usize = 8192;
pub const Q4_HC_LOW: usize = 256;
pub const Q4_LAYERS: usize = 40;
pub const Q4_VOCAB: usize = 248_320;
pub const Q4_EXP: usize = 256;
pub const Q4_TOP_K: usize = 8;
pub const Q4_MOE_FF: usize = 512;
pub const Q4_PLE_SHARDS: usize = 128;
pub const Q4_PLE_SHARD_ROWS: i64 = 1_250_028;
pub const Q4_PLE_EOS_ID: i64 = 248_044;

const CUDA_QWEN4_SRC: &str = include_str!("../../../../kernels/qwen4_sm120.cu");
const Q4_PART_01_SRC: &str =
    include_str!("../../../../kernels/include/qwen4/01_helpers_and_decode.cuh");
const Q4_PART_02_SRC: &str =
    include_str!("../../../../kernels/include/qwen4/02_prefill_dense_gdn_qsa.cuh");
const Q4_PART_03_SRC: &str =
    include_str!("../../../../kernels/include/qwen4/03_prefill_moe_and_multiseq.cuh");
const Q4_PART_04_SRC: &str =
    include_str!("../../../../kernels/include/qwen4/04_mtp_nvfp4_and_qsa_index.cuh");
const Q4_PART_05_SRC: &str =
    include_str!("../../../../kernels/include/qwen4/05_spec_verify_and_mask.cuh");
const Q4_PART_06_SRC: &str =
    include_str!("../../../../kernels/include/qwen4/06_dense_hc_quant.cuh");
const Q4_PART_07_SRC: &str = include_str!("../../../../kernels/include/qwen4/07_loop_adapter.cuh");
const Q4_PART_08_SRC: &str =
    include_str!("../../../../kernels/include/qwen4/08_prefill_28k_w8a8_w4a4.cuh");
const Q4_PART_09_SRC: &str =
    include_str!("../../../../kernels/include/qwen4/09_bounded_kv_merge.cuh");

/// Inlines `include/qwen4/01..08_*.cuh` + `include/certified_head_sm120.cuh` with exact
/// byte-for-byte SHA-256 identity against the monolithic `qwen4_sm120.cu` kernel suite (`#505`, `#510`, `#522`, `#530`).
pub fn inline_qwen4_cuda(source: &str) -> String {
    let stripped = source
        .replace(
            "// LeanSonic — Qwen/Qwen4-35B-A3B Native Blackwell (sm_120a / sm_121a) Kernel Suite (#482, #505)\n// Split into logical headers (`include/qwen4/01..05_*.cuh`) with SHA-256 byte-exact preprocessing.\n#ifndef __CUDACC_RTC__\n#include \"include/leansonic_verified.cuh\"\n#endif\n",
            "",
        )
        .replace("#include \"include/qwen4/01_helpers_and_decode.cuh\"\n", Q4_PART_01_SRC)
        .replace("#include \"include/qwen4/02_prefill_dense_gdn_qsa.cuh\"\n", Q4_PART_02_SRC)
        .replace("#include \"include/qwen4/03_prefill_moe_and_multiseq.cuh\"\n", Q4_PART_03_SRC)
        .replace("#include \"include/qwen4/04_mtp_nvfp4_and_qsa_index.cuh\"\n", Q4_PART_04_SRC)
        .replace("#include \"include/qwen4/05_spec_verify_and_mask.cuh\"\n", Q4_PART_05_SRC)
        .replace("#include \"include/qwen4/06_dense_hc_quant.cuh\"\n", Q4_PART_06_SRC)
        .replace("#include \"include/qwen4/06_dense_hc_quant.cuh\"", Q4_PART_06_SRC)
        .replace("#include \"include/qwen4/07_loop_adapter.cuh\"\n", Q4_PART_07_SRC)
        .replace("#include \"include/qwen4/07_loop_adapter.cuh\"", Q4_PART_07_SRC)
        .replace("#include \"include/qwen4/08_prefill_28k_w8a8_w4a4.cuh\"\n", Q4_PART_08_SRC)
        .replace("#include \"include/qwen4/08_prefill_28k_w8a8_w4a4.cuh\"", Q4_PART_08_SRC)
        .replace("#include \"include/qwen4/09_bounded_kv_merge.cuh\"\n", Q4_PART_09_SRC)
        .replace("#include \"include/qwen4/09_bounded_kv_merge.cuh\"", Q4_PART_09_SRC)
        .replace("#include \"include/leansonic_verified.cuh\"\n", "");
    crate::certified_head::inline_cuda(&stripped)
}

/// Returns `true` when `dir/config.json` describes `Qwen/Qwen4-35B-A3B`
/// (`model_type = qwen4_moe`, `hidden_size = 2048`, `num_hidden_layers = 40`, `num_experts = 256`).
pub fn is_qwen4_35b_dir(dir: &Path) -> bool {
    let Ok(cfg) = std::fs::read_to_string(dir.join("config.json")) else {
        return false;
    };
    cfg.contains("\"qwen4_moe\"")
        && cfg.contains("\"hidden_size\": 2048")
        && cfg.contains("\"num_hidden_layers\": 40")
        && cfg.contains("\"num_experts\": 256")
}

enum DenseWeight {
    Bf16(DeviceBuf),
    Q8 { data: DeviceBuf, scales: DeviceBuf },
    BlockQuant(dense_quant::BlockQuantGpu),
}

struct Q4Kernels {
    _module: CUmodule,
    embed_hc4: VerifiedCuFunction,
    bf16_gemv: VerifiedCuFunction,
    bf16_gemv_small: VerifiedCuFunction,
    q8_gemv: VerifiedCuFunction,
    hc_norm4: VerifiedCuFunction,
    #[allow(dead_code)]
    hc_mix4: VerifiedCuFunction,
    ple_gate_conv: VerifiedCuFunction,
    gdn_decode_step: VerifiedCuFunction,
    gdn_decode_step_sm121: VerifiedCuFunction,
    qsa_norm_rope_kv_write: VerifiedCuFunction,
    qsa_attn_decode: VerifiedCuFunction,
    qsa_attn_decode_nvfp4_tc: VerifiedCuFunction,
    qsa_attn_verify_dense_2q: VerifiedCuFunction,
    qsa_attn_reduce: VerifiedCuFunction,
    qsa_attn_reduce_s32_f32: VerifiedCuFunction,
    qsa_attn_reduce_s32_i8: VerifiedCuFunction,
    lm_head_certified_bf16: VerifiedCuFunction,
    lm_head_certified_q8: VerifiedCuFunction,
    moe_router_top8: VerifiedCuFunction,
    moe_bf16_up_swiglu: VerifiedCuFunction,
    moe_bf16_down_reduce: VerifiedCuFunction,
    moe_fp8_up_swiglu: VerifiedCuFunction,
    moe_fp8_down_reduce: VerifiedCuFunction,
    flist_quant_act: VerifiedCuFunction,
    moe_flist_up_swiglu: VerifiedCuFunction,
    moe_flist_down_reduce: VerifiedCuFunction,
    shared_swiglu: VerifiedCuFunction,
    argmax_vocab: VerifiedCuFunction,
    // Phase 2 (v2.4.2) Batched Blackwell Tensor Core Prefill kernels
    pf_embed_hc4: VerifiedCuFunction,
    pf_bf16_gemm_tc: VerifiedCuFunction,
    pf_q8_gemm_tc: VerifiedCuFunction,
    pf_hc_norm4: VerifiedCuFunction,
    #[allow(dead_code)]
    pf_hc_mix4: VerifiedCuFunction,
    pf_ple_gate_conv: VerifiedCuFunction,
    pf_gdn_conv_norm: VerifiedCuFunction,
    pf_gdn_out_norm: VerifiedCuFunction,
    pf_qsa_norm_rope_kv_write: VerifiedCuFunction,
    pf_qsa_flash_attn: VerifiedCuFunction,
    pf_qsa_flash_attn_2q: VerifiedCuFunction,
    pf_qsa_flash_attn_nvfp4: VerifiedCuFunction,
    pf_moe_router_top8: VerifiedCuFunction,
    pf_shared_swiglu: VerifiedCuFunction,
    pf_moe_group_sort: VerifiedCuFunction,
    pf_moe_sort_hist: VerifiedCuFunction,
    pf_moe_sort_scan: VerifiedCuFunction,
    pf_moe_sort_scatter: VerifiedCuFunction,
    _pf_moe_reduce8_shared: VerifiedCuFunction,
    pf_moe_fp8_up_grouped: VerifiedCuFunction,
    pf_moe_fp8_down_grouped: VerifiedCuFunction,
    pf_moe_bf16_up_swiglu: VerifiedCuFunction,
    pf_moe_bf16_down_reduce: VerifiedCuFunction,
    pf_flist_quant_act: VerifiedCuFunction,
    // Phase 3 (v2.4.3) Multi-Slot C = 1..=4 weight-sharing decode GEMV
    bf16_gemv_c4: VerifiedCuFunction,
    bf16_gemv_small_c4: VerifiedCuFunction,
    q8_gemv_c4: VerifiedCuFunction,
    // Issue #491 (v2.5.1) Decode kernel fusion + 8-col Value-tile GDN verify
    bf16_gemv_small_pair: VerifiedCuFunction,
    shared_gate_up_swiglu: VerifiedCuFunction,
    gdn_verify_8col: VerifiedCuFunction,
    // Phase 4 (v2.5.2) Qwen4 built-in MTP drafter kernels
    mtp_rmsnorm: VerifiedCuFunction,
    mtp_fuse_hc: VerifiedCuFunction,
    mtp_embed_f32: VerifiedCuFunction,
    mtp_proxy_top1_prob: VerifiedCuFunction,
    // Phase 5 (v2.5.3) Native ModelOpt NVFP4 MoE kernels
    moe_nvfp4_up_swiglu: VerifiedCuFunction,
    moe_nvfp4_down_reduce: VerifiedCuFunction,
    reuse_plan: VerifiedCuFunction,
    reuse_pair: VerifiedCuFunction,
    reuse_shared: VerifiedCuFunction,
    down_fix6occ: VerifiedCuFunction,
    down_ordered: VerifiedCuFunction,
    hc_norm4_join: VerifiedCuFunction,
    front_short: VerifiedCuFunction,
    front_gdn: VerifiedCuFunction,
    moe_combine: VerifiedCuFunction,
    share_b1: VerifiedCuFunction,
    share_one: VerifiedCuFunction,
    share_unpack: VerifiedCuFunction,
    share_many: VerifiedCuFunction,
    share_input: VerifiedCuFunction,
    share_output: VerifiedCuFunction,
    moe_up_early: VerifiedCuFunction,
    moe_down_only: VerifiedCuFunction,
    pf_moe_nvfp4_up_grouped: VerifiedCuFunction,
    pf_moe_nvfp4_down_grouped: VerifiedCuFunction,
    // Phase 6 (v2.5.4) Blackwell Hardware Tensor Core Roofline Prefill kernels
    pf_f32_to_bf16_vec: VerifiedCuFunction,
    pf_bf16_gemm_tc_128: VerifiedCuFunction,
    pf_bf16_gemm_tc_128x128: VerifiedCuFunction,
    pf_bf16_small_n: VerifiedCuFunction,
    pf_ple_conv_step2: VerifiedCuFunction,
    pf_ple_conv_commit: VerifiedCuFunction,
    pf_gdn_conv_commit: VerifiedCuFunction,
    pf_quant_act_fp8_blk128: VerifiedCuFunction,
    pf_moe_flist_up_grouped_tc: VerifiedCuFunction,
    pf_moe_flist_up_grouped_tc_2m: VerifiedCuFunction,
    pf_moe_flist_down_grouped_tc: VerifiedCuFunction,
    // QSA Sparse Indexer (`indexer_budget = 2048` / Top-512 4-token blocks <= 100 KiB SMEM)
    qsa_idx_prep_decode: VerifiedCuFunction,
    pf_qsa_idx_prep: VerifiedCuFunction,
    pf_qsa_idx_ring_commit: VerifiedCuFunction,
    qsa_score_blocks_decode: VerifiedCuFunction,
    pf_qsa_score_blocks_tc: VerifiedCuFunction,
    #[allow(dead_code)]
    qsa_select_top512_radix: VerifiedCuFunction,
    pf_q8_quant_act: VerifiedCuFunction,
    pf_q8_gemm_tc_128: VerifiedCuFunction,
    pf_gdn_wy_prep_chunk64: VerifiedCuFunction,
    pf_gdn_wy_scan_128cta_b128: VerifiedCuFunction,
    pf_hc_up_mix4_tc: VerifiedCuFunction,
    bf16_gemv_b8: VerifiedCuFunction,
    bf16_gemv_small_b8: VerifiedCuFunction,
    bf16_gemv_small_pair_b8: VerifiedCuFunction,
    shared_gate_up_swiglu_b8: VerifiedCuFunction,
    q8_gemv_b8: VerifiedCuFunction,
    vf_moe_fp8_up_grouped: VerifiedCuFunction,
    vf_moe_fp8_down_grouped: VerifiedCuFunction,
    vf_moe_nvfp4_up_grouped: VerifiedCuFunction,
    vf_moe_nvfp4_down_grouped: VerifiedCuFunction,
    vf_moe_flist_up_grouped: VerifiedCuFunction,
    vf_moe_flist_down_grouped: VerifiedCuFunction,
    vf_moe_reduce8_shared: VerifiedCuFunction,
    vf_qsa_idx_prep: VerifiedCuFunction,
    vf_qsa_idx_ring_commit: VerifiedCuFunction,
    vf_qsa_score_blocks: VerifiedCuFunction,
    hc_up_mix4_b8: VerifiedCuFunction,
    mask_logits_allow_bitset: VerifiedCuFunction,
    cert_head_few_allowed_bf16: VerifiedCuFunction,
    // Phase 8 (v2.8.0 / Issue #510) Layer-Selective Planar Block-128 Quantized Dense/Shared/HC Kernels
    pf_fp8_quant_act: VerifiedCuFunction,
    bq_i8_quant_act_w8: VerifiedCuFunction,
    bq_gemv_b8: VerifiedCuFunction,
    bq_gemv_1r_b8: VerifiedCuFunction,
    bq_gemv_multi4_b1: VerifiedCuFunction,
    bq_gemv_multi4_b8: VerifiedCuFunction,
    bq_gemv_small_b8: VerifiedCuFunction,
    bq_shared_gate_up_swiglu_b8: VerifiedCuFunction,
    bq_hc_down_inj_b8: VerifiedCuFunction,
    bq_hc_up_mix4_b8: VerifiedCuFunction,
    vf_fp8_hc_down_inj_b8: VerifiedCuFunction,
    vf_fp8_hc_up_mix4_b8: VerifiedCuFunction,
    vf_fp8_hc_low_reduce_quant: VerifiedCuFunction,
    vf_fp8_hc_up_mix4_b64: VerifiedCuFunction,
    vf_bq_gemm_tc_m16: VerifiedCuFunction,
    vf_bq_gemm_multi4_tc_m16: VerifiedCuFunction,
    vf_bq_gemm_multi4_tc_b8: VerifiedCuFunction,
    vf_bq_gemm_multi4_tc_bn32_b8: VerifiedCuFunction,
    rb_conv_qsa_all: VerifiedCuFunction,
    rb_gdn_ssm_all: VerifiedCuFunction,
    gdn_rest_quant_i8_vaxis: VerifiedCuFunction,
    gdn_rest_dequant_i8_vaxis: VerifiedCuFunction,
    vf_ple_gate_conv_batch: VerifiedCuFunction,
    sample_top64_part: VerifiedCuFunction,
    sample_top64_exact: VerifiedCuFunction,
    #[allow(dead_code)]
    pf_bq_gemm_tc_128x128: VerifiedCuFunction,
    pf_bq_gemm_tc_64x128: VerifiedCuFunction,
    pf_hc_up_mix4_bq_tc: VerifiedCuFunction,
    // Phase 9 (v2.9.0 / Issue #516) Native SM120a 2-Term `mxf4nvf4.block_scale` MoE Prefill
    pf_quant_nvfp4_2term: VerifiedCuFunction,
    pf_moe_nvfp4_up_mxf4: VerifiedCuFunction,
    pf_moe_nvfp4_down_mxf4: VerifiedCuFunction,
    #[allow(dead_code)]
    vf_moe_nvfp4_up_mxf4_n8: VerifiedCuFunction,
    #[allow(dead_code)]
    vf_moe_nvfp4_down_mxf4_n8: VerifiedCuFunction,
    // Phase 10 (v2.10.0 / Issue #524) Batched Multi-Slot C = 2..=32 Pointer-Table Decode Kernels
    ms_ple_gate_conv: VerifiedCuFunction,
    ms_gdn_decode_step: VerifiedCuFunction,
    ms_qsa_norm_rope_kv_write: VerifiedCuFunction,
    ms_qsa_idx_prep_decode: VerifiedCuFunction,
    ms_qsa_score_blocks_decode: VerifiedCuFunction,
    ms_qsa_attn_decode: VerifiedCuFunction,
    ms_qsa_attn_decode_nvfp4_tc: VerifiedCuFunction,
    ms_qsa_attn_decode_prefix: VerifiedCuFunction,
    // Phase 11 (v2.11.0 / Issue #522) Native Looped-Qwen4-35B-A3B (`T = 2, 3`) Kernels
    loop_fold_branch: VerifiedCuFunction,
    loop_rmsnorm_entry: VerifiedCuFunction,
    loop_rmsnorm: VerifiedCuFunction,
    loop_lowrank_a: VerifiedCuFunction,
    loop_entry_finalize: VerifiedCuFunction,
    loop_mixer_finalize: VerifiedCuFunction,
    // Phase 12 (v2.12.0 / Issue #530) 28K+ tok/s W8A8 Stream-K + W4A4 NVFP4 + PDL Prefill Suite
    pf_unpack_bq_to_i8: VerifiedCuFunction,
    pf_quant_bf16_to_e4m3: VerifiedCuFunction,
    pf_fp8_streamk_gemm: VerifiedCuFunction,
    pf_w8a8_streamk_gemm: VerifiedCuFunction,
    pf_nvfp4_streamk_gemm: VerifiedCuFunction,
    pf_swiglu_quant_nvfp4_512: VerifiedCuFunction,
    pf_shared_gate_up_swiglu_w8a8: VerifiedCuFunction,
    pf_bf16_inproj_ab_tc: VerifiedCuFunction,
    pf_moe_router_top8_shgate: VerifiedCuFunction,
    pf_hc_norm4_fused_inj: VerifiedCuFunction,
    pf_hc_low_reduce4_quant: VerifiedCuFunction,
    pf_hc_up_mix4_w8a8: VerifiedCuFunction,
    pf_hc_up_mix4_fp8: VerifiedCuFunction,
    pf_quant_nvfp4_1term: VerifiedCuFunction,
    pf_moe_nvfp4_up_w4a4_bm64: VerifiedCuFunction,
    pf_moe_nvfp4_down_w4a4_bm64: VerifiedCuFunction,
    pf_qsa_flash_attn_2q_sparse: VerifiedCuFunction,
    pf_qsa_flash_attn_2q_sparse_i8: VerifiedCuFunction,
    pf_qsa_flash_attn_2q_sparse_fp4: VerifiedCuFunction,
    pf_qsa_flash_attn_2q_pdl: VerifiedCuFunction,
    pf_qsa_select_top512_fast: VerifiedCuFunction,
    pf_gdn_wy_prep_vconv_chunk64: VerifiedCuFunction,
    pf_gdn_wy_scan_128cta_chunk64: VerifiedCuFunction,
    pf_gdn_wy_prep_vconv_chunk64_fp8: VerifiedCuFunction,
    pf_gdn_wy_scan_128cta_chunk64_fp8: VerifiedCuFunction,
    pf_gdn_out_norm_vec: VerifiedCuFunction,
    // Phase 13 (Issue #531): Multi-Slot Wide-Batch Speculative Verify & Commit (`C=2..32, B<=256`)
    ms_ple_gate_conv_verify: VerifiedCuFunction,
    ms_ple_gate_conv_commit: VerifiedCuFunction,
    ms_gdn_conv_norm_verify: VerifiedCuFunction,
    ms_gdn_verify_8col: VerifiedCuFunction,
    ms_gdn_conv_commit_all: VerifiedCuFunction,
    ms_gdn_ssm_commit_all: VerifiedCuFunction,
    ms_gdn_ssm_commit_all_persist: VerifiedCuFunction,
    ms_qsa_norm_rope_kv_write_m: VerifiedCuFunction,
    ms_qsa_attn_decode_m: VerifiedCuFunction,
    ms_qsa_attn_decode_m_nvfp4_tc: VerifiedCuFunction,
    ms_qsa_attn_decode_m_prefix: VerifiedCuFunction,
    ms_qsa_attn_decode_m_nvfp4_tc_prefix: VerifiedCuFunction,
    ms_qsa_attn_verify_dense_2q: VerifiedCuFunction,
    ms_qsa_attn_verify_dense_4q_prefix: VerifiedCuFunction,
    ms_qsa_idx_prep_m: VerifiedCuFunction,
    ms_qsa_idx_ring_commit_all: VerifiedCuFunction,
    ms_qsa_score_blocks_m: VerifiedCuFunction,
    ms_qsa_score_blocks_prefix_m: VerifiedCuFunction,
    // Phase 14 (Issue #755): Ragged Multi-Slot (`C = 2..32`) Batched Prefill & Vectorized WY GDN
    ms_gdn_conv_norm_ragged: VerifiedCuFunction,
    ms_gdn_conv_commit_ragged: VerifiedCuFunction,
    ms_ragged_gather_tail: VerifiedCuFunction,
    ms_gdn_wy_ragged_prep: VerifiedCuFunction,
    ms_gdn_wy_ragged_rec: VerifiedCuFunction,
    ms_gdn_wy_ragged_prep_fp8: VerifiedCuFunction,
    ms_gdn_wy_ragged_rec_fp8: VerifiedCuFunction,
    // Issue #884: Fused Shared-Prefill Recurrent State Broadcast (`0 B` extra VRAM)
    ms_bcast_small_regions_884: VerifiedCuFunction,
    ms_bcast_ssm_regions_884: VerifiedCuFunction,
}

unsafe impl Send for Q4Kernels {}
unsafe impl Send for Qwen4GpuEngine {}

impl Q4Kernels {
    fn compile(ctx: &Arc<CudaContextHandle>) -> Result<Self, String> {
        let img = compile_cuda_to_ptx_nvrtc(&inline_qwen4_cuda(CUDA_QWEN4_SRC), "compute_120")?;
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
            qsa_select_top512_radix: {
                let f = load("q4_qsa_select_top512_radix")?;
                unsafe {
                    let _ = (ctx.api.cuFuncSetAttribute)(f.func, 8, 40_960);
                }
                f
            },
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

struct HyperConnGpu {
    hc_norm: DeviceBuf,           // BF16 [8192]
    mix_down: DenseWeight,        // [256, 8192]
    mix_up: DenseWeight,          // [8192, 256]
    block_inj: Option<DeviceBuf>, // BF16 [4, 8192]
}

struct PleGpu {
    key_proj: DeviceBuf,   // BF16 [8192, 2048]
    value_proj: DeviceBuf, // BF16 [2048, 2048]
    norm_key: DeviceBuf,   // BF16 [8192]
    norm_query: DeviceBuf, // BF16 [8192]
    norm_conv: DeviceBuf,  // BF16 [8192]
    conv_w: DeviceBuf,     // BF16 [8192, 4]
    conv_hist4: DeviceBuf, // F32 [4, 8192]
    multipliers: [i64; 3],
    head_sizes: [i64; 16],
    head_offsets: [i64; 16],
    shard_keys: Vec<String>,
    fp8_lut: [f32; 256],
    ssd_store: Option<crate::engram_ssd::EngramSsdStore>,
    quant_table: Option<crate::ple_quant::PleQuantTable>,
}

impl PleGpu {
    /// Reads one 128-dim Engram (PLE) row into `dst[..128]` (`0-ULP` bit-exact across
    /// RAM `mmap` and `--engram-ssd` `O_DIRECT`, or 4-bit `Q4_0`/`IQ4_NL` when `--ple-quant` is set).
    pub(super) fn read_row_f32(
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
enum AttnLayerGpu {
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

enum MoeWeightsGpu {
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

struct Q4LayerGpu {
    attn_hc: HyperConnGpu,
    mlp_hc: HyperConnGpu,
    ple: Option<PleGpu>,
    attn: AttnLayerGpu,
    router_gate: DeviceBuf,        // BF16 [256, 2048]
    shared_gate_proj: DenseWeight, // [512, 2048]
    shared_up_proj: DenseWeight,   // [512, 2048]
    shared_down_proj: DenseWeight, // [2048, 512]
    shared_gate: DeviceBuf,        // BF16 [1, 2048]
    moe: MoeWeightsGpu,
}

struct Q4HcPfW8 {
    md_w: DeviceBuf,
    md_sc: DeviceBuf,
    mu_w: DeviceBuf,
    mu_sc: DeviceBuf,
}

struct Q4SharedPfW8 {
    g_w: DeviceBuf,
    g_sc: DeviceBuf,
    u_w: DeviceBuf,
    u_sc: DeviceBuf,
    d_w: DeviceBuf,
    d_sc: DeviceBuf,
}

/// Selective Dense NVFP4 prefill mode (`--prefill-dense-nvfp4 <off|auto|1term|2term>`, Issue #630).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillDenseNvfp4Mode {
    Off,
    Auto,
    OneTerm,
    TwoTerm,
}

/// Fail-closed gate for Blackwell `sm_120+` GDN WY FP8 Tensor Core prefill (#645).
///
/// Requires:
/// 1. Blackwell compute capability (`maj >= 12`, since `q4_mma_m16n8k32_fp8_ue8m0` is SM120+/SM121+ only),
/// 2. `LEANSONIC_EXACT_CROSS_SKU_PARITY != 1` (strict cross-SKU parity forces FP16 WY), and
/// 3. Opt-in `PrefillDenseNvfp4Mode` enabled.
#[inline]
pub(crate) const fn gdn_wy_fp8_allowed(
    compute_cap: Option<(i32, i32)>,
    exact_cross_sku_parity: bool,
    prefill_dense_nvfp4_enabled: bool,
) -> bool {
    let is_blackwell = match compute_cap {
        Some((maj, _)) => maj >= 12,
        None => false,
    };
    is_blackwell && !exact_cross_sku_parity && prefill_dense_nvfp4_enabled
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

struct Q4Nvfp4Mat {
    codes: DeviceBuf,  // [N, K / 2] E2M1 packed u64
    scales: DeviceBuf, // [N, K / 16] UE4M3 packed u32
    gs: DeviceBuf,     // [N] f32 per-row global scale
}

struct Q4LayerPfNvfp4 {
    /// GDN only (`l % 4 != 3`): fused `[in_proj_v (4096); in_proj_z (4096)]` (`[8192, 2048]`).
    /// Protected Q+K (`in_proj_qkv[0..4096]`) is NEVER stored here and remains FP8.
    attn_in_vz: Option<Q4Nvfp4Mat>,
    /// GDN `out_proj` or QSA `o_proj` (`[2048, 4096]`).
    attn_out: Option<Q4Nvfp4Mat>,
    /// Shared Expert fused `[gate_proj (512); up_proj (512)]` (`[1024, 2048]`).
    sh_gu: Option<Q4Nvfp4Mat>,
    /// Shared Expert `down_proj` (`[2048, 512]`).
    sh_d: Option<Q4Nvfp4Mat>,
}

struct Q4LayerPfW8 {
    is_fp8: bool,
    attn_in_i8: DeviceBuf,
    attn_in_sc: DeviceBuf,
    attn_in_n: (i32, i32, i32, i32),
    attn_out_i8: Option<(DeviceBuf, DeviceBuf)>,
    attn_hc: Option<Q4HcPfW8>,
    mlp_hc: Option<Q4HcPfW8>,
    shared: Option<Q4SharedPfW8>,
}

const Q4_PF_MAX_B: usize = 16384;
const Q4_PF_MAX_B_72G: usize = 18432;

/// Pre-warmed / lazily allocated scratch buffers for Batched Blackwell Tensor Core Prefill
/// Non-owning aligned pointer view into `Q4PrefillScratch::_phase_arena` for strictly
/// lifetime-disjoint prefill phases (L1 PLE / QSA / GDN / MoE, Issue `#716`, `0-ULP`).
#[derive(Clone, Copy)]
struct ArenaSlice {
    ptr: CUdeviceptr,
}

/// (`B <= 4096` on >=12 GiB headroom, `2048` on >=720 MiB on 16 GB via phase-disjoint arena).
struct Q4PrefillScratch {
    max_b: usize,
    is_compact: bool,
    is_nvfp4_compact: bool,
    compact_wy_fp8: bool,
    _phase_arena: DeviceBuf, // 96 KiB/tok shared across disjoint HC / PLE / QSA / GDN / MoE phases
    tok_ids: DeviceBuf,      // I32 [B]
    hc: DeviceBuf,           // F32 [B, 8192] (or BF16 [B, 8192] in compact_16gb mode)
    hc_norm: ArenaSlice,     // F32 [B, 8192] (arena [0..32K/tok], HC phase only)
    hc_low: DeviceBuf,       // F32 [B, 256]
    hc_up: DeviceBuf,        // F32 [B, 8192]
    hc_inj: DeviceBuf,       // F32 [B, 4]
    hc_inj_tmp: DeviceBuf,   // F32 [B, 4]
    x: DeviceBuf,            // F32 [B, 2048]
    x_bf16: DeviceBuf,       // BF16 [B, 8192] (or [B, 2048] in compact_16gb mode)
    x_q8: DeviceBuf,         // I8/FP8 [B, 2048] disjoint from `flist_xq` (0 WAR race in HC!)
    x_sc: DeviceBuf,         // F32 [B, 16]
    unpack_w_i8: DeviceBuf,  // I8 [12288, 2048] (24 MiB on <= 24 GB GPUs; 256 B stub when resident)
    unpack_w_sc: DeviceBuf,  // FP16 [12288, 32] (768 KiB on <= 24 GB GPUs)
    branch: DeviceBuf,       // F32 [B, 2048]
    ple_emb: DeviceBuf,      // F32 [B, 2048]
    ple_key: ArenaSlice,     // F32 [B, 8192] (arena [32..64K/tok], L1 PLE only)
    ple_val: ArenaSlice,     // F32 [B, 2048] (arena [64..72K/tok], L1 PLE / MTP only)
    qkv: ArenaSlice,         // F32 [B, 8192] (arena [0..32K/tok], GDN / QSA / L1 PLE)
    qkv_norm: ArenaSlice,    // F32 [B, 8192] (arena [32..64K/tok], GDN / QSA idx_proj [32..35.5K])
    z: ArenaSlice,           // F32 [B, 4096] (arena [64..80K/tok], GDN / QSA pf_sel)
    a: DeviceBuf,            // F32 [B, 32]
    b: DeviceBuf,            // F32 [B, 32]
    attn_raw: ArenaSlice,    // F32 [B, 4096] (arena [80..96K/tok], GDN / HC / MoE / MTP)
    attn_out: ArenaSlice,    // F32 [B, 4096] (arena [0..16K/tok], GDN / QSA after qkv dies)
    q_rot: ArenaSlice, // F32 [B, 4096] (arena [48..64K/tok], QSA only; disjoint from idx_proj [32..35.5K])
    q_gate: ArenaSlice, // F32 [B, 4096] (arena [80..96K/tok], QSA only)
    k_tmp: DeviceBuf,  // F32 [B, 512]
    v_tmp: DeviceBuf,  // F32 [B, 512]
    router_logits: DeviceBuf, // F32 [B, 256]
    top8_ids: DeviceBuf, // I32 [B, 8]
    top8_w: DeviceBuf, // F32 [B, 8]
    exp_offsets: DeviceBuf, // I32 [257]
    exp_tok_idx: DeviceBuf, // I32 [B * 8]
    exp_slot_idx: DeviceBuf, // I32 [B * 8]
    moe_mid: ArenaSlice, // F32 [B, 8, 512] (arena [64..80K/tok], disjoint from qkv [0..32K] & qkv_norm [32..64K])
    moe_down_out: DeviceBuf, // F32 [B, 8, 2048] (0-ULP deterministic reduce buffer)
    flist_xq: DeviceBuf, // I32 [B * 8 * 128] (max(B*512, B*8*128))
    flist_xsc: DeviceBuf, // F32 [B * 8 * 4]
    sh_g: ArenaSlice,    // F32 [B, 512] (arena [32..34K/tok], MoE only)
    sh_u: ArenaSlice,    // F32 [B, 512] (arena [34..36K/tok], MoE only)
    sh_mid: ArenaSlice,  // F32 [B, 512] (arena [36..38K/tok], MoE only)
    sh_out: DeviceBuf,   // F32 [B, 2048] (persists into next layer's fused attn_hc)
    sh_gate: DeviceBuf,  // F32 [B]
    h_ple_emb: [PinnedHostBuf; 2], // Double-buffered Pinned F32 [B, 2048] for overlapped CPU Engram gather + HtoD!
    h_tok_ids: [PinnedHostBuf; 2], // Double-buffered Pinned I32 [B] for async token-ID HtoD!
    h2d_done: [CUevent; 2],
    ctx_ref: Arc<CudaContextHandle>,
    x_bf16_src: core::cell::Cell<CUdeviceptr>,
    x_q8_src: core::cell::Cell<CUdeviceptr>,
    x_quant_fmt: core::cell::Cell<i32>,
    pf_x_q8_fmt: core::cell::Cell<i32>,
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

struct Q4MsDecodeScratch {
    h_slot_ptrs: PinnedHostBuf,   // `[121, 32]` u64 (`30,976 B`)
    d_slot_ptrs: DeviceBuf,       // `[121, 32]` u64 (`30,976 B`)
    h_ragged_meta: PinnedHostBuf, // `32 KiB` packed ragged prefill metadata (Issue #755)
    d_ragged_meta: DeviceBuf,     // `32 KiB` packed ragged prefill metadata (Issue #755)
    d_split_out: DeviceBuf,       // `[split_rows, 32, 16, 256]` F32 (`16` or `32 MiB`)
    d_split_ml: DeviceBuf,        // `[split_rows, 32, 16, 2]` F32 (`128` or `256 KiB`)
    split_rows: usize,
    d_idx_q: DeviceBuf,      // `[32, 4, 128]` F32 (`64 KiB`)
    d_idx_scores: DeviceBuf, // `[32, max_blocks]` F32
    d_sel_blocks: DeviceBuf, // `[32, 512]` I32 (`64 KiB`)
}

unsafe impl Send for Q4MsDecodeScratch {}
unsafe impl Sync for Q4MsDecodeScratch {}

/// Lazily allocated scratch for Multi-Slot (`C = 2..=32`, `B = C * M <= 256`) `0-ULP`
/// speculative verification & 1-launch batched GDN/PLE commit (Issue `#531`).
struct Q4MsVerifySnap {
    ctx: Arc<CudaContextHandle>,
    max_b: usize,               // 256
    gdn_qkv_raw: DeviceBuf,     // [30, max_b, 8192] F32
    gdn_kv_norm: DeviceBuf,     // [30, max_b, 6144] F32
    gdn_a: DeviceBuf,           // [30, max_b, 32] F32
    gdn_b: DeviceBuf,           // [30, max_b, 32] F32
    d_gdn_meta_u64: DeviceBuf,  // [60] u64: [0..30]=a_log ptrs, [30..60]=dt_bias ptrs
    h_slot_meta: PinnedHostBuf, // [64] i32: [0..32]=slot_pos0, [32..64]=commit_keeps
    d_slot_pos0: DeviceBuf,     // [32] i32
    d_commit_keeps: DeviceBuf,  // [32] i32
    ple_key_snap: DeviceBuf,    // [max_b, 8192] F32 (Issue #730: disjoint from pf_scratch arena)
    qsa_idx_k_snap: DeviceBuf,  // [10, max_b, 128] F32 (Issue #669 Track 2)
    qsa_idx_q_b: DeviceBuf,     // [max_b, 4, 128] F32 (Issue #669 Track 2)
    verify_graphs:
        std::collections::HashMap<(usize, usize, bool, usize, usize, i32), CapturedGraphExec>,
    graph_failed: bool,
    forbid_graph_failed: bool,
    // Issue #648: Auxiliary non-blocking stream & events for async GDN/PLE commit beside DFlash 2.
    commit_stream: crate::cuda_ffi::CUstream,
    ev_verify_done: crate::cuda_ffi::CUevent,
    ev_commit_done: crate::cuda_ffi::CUevent,
    commit_pending: std::cell::Cell<bool>,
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
struct Q4SlotState {
    pos: usize,
    has_decode_tokens: bool,
    ple_prev1: i64,
    ple_prev2: i64,
    ple_conv_hist4: DeviceBuf,      // F32 [4, 8192]
    gdn_conv: Vec<DeviceBuf>,       // 30 x F32 [4, 8192]
    gdn_ssm: Vec<DeviceBuf>,        // 30 x F32 [32, 128, 128]
    qsa_k: Vec<DeviceBuf>,          // 10 x (FP16 or INT8) [max_ctx, 2, 256]
    qsa_v: Vec<DeviceBuf>,          // 10 x (FP16 or INT8) [max_ctx, 2, 256]
    qsa_ks: Vec<Option<DeviceBuf>>, // 10 x Option<FP16 [max_ctx, 2]>
    qsa_vs: Vec<Option<DeviceBuf>>, // 10 x Option<FP16 [max_ctx, 2]>
    qsa_idx_ring: Vec<DeviceBuf>,   // 10 x F32 [4, 128]
    qsa_idx_blk: Vec<DeviceBuf>,    // 10 x FP16 [max_ctx / 4 + 16, 128]
    mtp_k: Option<DeviceBuf>,       // Optional MTP QSA KV cache per slot (`Issue #498`)
    mtp_v: Option<DeviceBuf>,
    mtp_ks: Option<DeviceBuf>,
    mtp_vs: Option<DeviceBuf>,
    mtp_idx_ring: Option<DeviceBuf>,
    mtp_idx_blk: Option<DeviceBuf>,
    mtp_committed_pos: usize,
    #[allow(dead_code)]
    d_step_meta: DeviceBuf, // I32 [2]: [tok_id, pos]
    d_hc: DeviceBuf, // F32 [8192]: post-L39 hc_hidden for MTP
}

pub struct Qwen4GpuEngine {
    pub ctx: Arc<CudaContextHandle>,
    fns: Q4Kernels,
    sharded: ShardedSafeTensors,
    embed_tokens: TierBuf, // BF16 [248320, 2048]
    final_hc: HyperConnGpu,
    lm_head: DenseWeight, // [248320, 2048]
    inv_freq32: DeviceBuf,
    flist_lut: DeviceBuf,
    layers: Vec<Q4LayerGpu>,
    pf_layer_w8: Vec<Option<Q4LayerPfW8>>,
    pf_layer_nvfp4: Vec<Option<Q4LayerPfNvfp4>>,
    pf_final_hc_w8: Option<(bool, Q4HcPfW8)>,
    #[allow(dead_code)]
    pub(super) prefill_dense_nvfp4: PrefillDenseNvfp4Mode,
    pub(super) use_wy_fp8_prefill: bool,
    pub(super) sm_count: u32,
    pub(super) l2_cache_bytes: usize,
    pub(super) use_w4a4_1term_prefill: bool,
    // Scratch buffers
    d_hc: DeviceBuf,            // F32 [8192]
    d_hc_norm: DeviceBuf,       // F32 [8192]
    d_hc_low: DeviceBuf,        // F32 [256]
    d_hc_inj: DeviceBuf,        // F32 [4]
    d_x: DeviceBuf,             // F32 [2048]
    d_branch: DeviceBuf,        // F32 [2048]
    d_ple_emb: DeviceBuf,       // F32 [2048]
    d_ple_key: DeviceBuf,       // F32 [8192]
    d_ple_val: DeviceBuf,       // F32 [2048]
    d_qkv: DeviceBuf,           // F32 [8192]
    d_z: DeviceBuf,             // F32 [4096]
    d_a: DeviceBuf,             // F32 [32]
    d_b: DeviceBuf,             // F32 [32]
    d_attn_out: DeviceBuf,      // F32 [4096]
    d_q_rot: DeviceBuf,         // F32 [4096]
    d_q_gate: DeviceBuf,        // F32 [4096]
    d_qsa_split_out: DeviceBuf, // F32 [32, 16, 256] (512 KiB Flash-Decoding Split-KV)
    d_qsa_split_ml: DeviceBuf,  // F32 [32, 16, 2]
    d_k_tmp: DeviceBuf,         // F32 [512]
    d_v_tmp: DeviceBuf,         // F32 [512]
    d_idx_proj: DeviceBuf,      // F32 [640]
    d_idx_q: DeviceBuf,         // F32 [512]
    d_idx_scores: DeviceBuf,    // F32 [max_ctx / 4 + 16]
    d_sel_blocks: DeviceBuf,    // I32 [512]
    d_router_logits: DeviceBuf, // F32 [256]
    d_top8_ids: DeviceBuf,      // I32 [8]
    d_top8_w: DeviceBuf,        // F32 [8]
    d_moe_mid: DeviceBuf,       // F32 [8, 512]
    #[allow(dead_code)]
    d_solo_exp_offsets: DeviceBuf, // I32 [8192]
    #[allow(dead_code)]
    d_solo_exp_tok: DeviceBuf, // I32 [8]
    #[allow(dead_code)]
    d_solo_exp_slot: DeviceBuf, // I32 [8]
    #[allow(dead_code)]
    d_solo_moe_down_out: DeviceBuf, // F32 [8, 2048]
    d_flist_xq: DeviceBuf,      // I32 [8 * 512]
    d_flist_xsc: DeviceBuf,     // F32 [8 * 16]
    d_sh_g: DeviceBuf,          // F32 [512]
    d_sh_u: DeviceBuf,          // F32 [512]
    d_sh_mid: DeviceBuf,        // F32 [512]
    d_sh_out: DeviceBuf,        // F32 [2048]
    d_sh_gate: DeviceBuf,       // F32 [1]
    d_logits: DeviceBuf,        // F32 [248320]
    d_last_logits_x: DeviceBuf, // F32 [2048] lazy `read_logits()` hidden state (#506)
    logits_dirty: core::cell::Cell<bool>,
    logits_dirty_forbid: core::cell::Cell<bool>,
    logits_dirty_allow_bitset: core::cell::Cell<bool>,
    cert_head: Option<cert_head::Q4CertHeadGpu>,
    qsa_int_base2_max: bool,
    certified_rounding: bool,
    d_cert_round_stats: DeviceBuf,
    d_argmax: DeviceBuf,        // I32 [1]
    d_step_meta: DeviceBuf,     // I32 [2]: [tok_id, pos] for CUDA Graph decode
    h_ple_emb: PinnedHostBuf,   // Pinned host staging for PLE embedding [2048] f32
    h_step_meta: PinnedHostBuf, // Pinned host staging for [tok_id, pos]
    decode_graph_logits: [Option<CapturedGraphExec>; 2],
    decode_graph_nologits: [Option<CapturedGraphExec>; 2],
    decode_prefix_graph: [Option<CapturedGraphExec>; 2],
    graph_capture_failed: bool,
    pf_scratch: Option<Q4PrefillScratch>,
    extra_slots: Vec<Q4SlotState>,
    active_slot: usize,
    d_logits_c4: Option<DeviceBuf>,
    d_argmax_c4: Option<DeviceBuf>,
    ms_decode_scratch: Option<Q4MsDecodeScratch>,
    ms_verify_snap: Option<Q4MsVerifySnap>,
    shared_prefix: Option<multiseq_verify::Q4SharedPrefixState>,
    model_dir: std::path::PathBuf,
    mtp: Option<mtp::Q4MtpDrafter>,
    dflash2: Option<crate::qwen4_dflash2::Qwen4DFlash2Drafter>,
    verify_snap: Option<mtp::Q4VerifySnap>,
    pub(super) loop_adapter: Option<crate::qwen4_loop::Qwen4LoopAdapterGpu>,
    bkv_fns: Option<bounded_kv::Q4BoundedKvFns>,
    bounded_kv: Option<bounded_kv::Q4BoundedKvRuntime>,
    d_allow_bitset: Option<DeviceBuf>,
    d_logits_dirty_allow_bitset: Option<DeviceBuf>,
    allow_bitset_active: bool,
    slot_masks: slot_masks_897::Q4SlotMaskBank,
    pub(crate) suffix_cursors: crate::spec_curvek::Q4SlotSuffixBank,
    // Runtime state
    zero_centered: i32,
    /// QSA KV cache mode: `0` = FP16, `1` = INT8, `2` = NVFP4 (4-bit E2M1 + per-32 FP16 scale, #543).
    pub(crate) kv_mode: i32,
    pub max_ctx: usize,
    pub pos: usize,
    pub(super) has_decode_tokens: bool,
    align64_snap: Option<Q4Align64SnapGpu>,
    align64_snap_meta: Option<Q4Align64SnapMeta>,
    pub resident_layers: usize,
    pub spilled_layers: usize,
    pub is_flist: bool,
    pub dense_quant_profile: dense_quant::Q4DenseQuantProfile,
    pub forbid_thinking: bool,
    pub(super) use_mxf4_moe_prefill: bool,
    pub(super) use_mxf4_moe_decode: bool,
    /// Issue #765 (Track 1): Dedicated non-blocking stream + fork/join events for overlapping
    /// Shared Expert (`gate_up_swiglu` + `down`) with Routed MoE (`router` + `top8` + `up`)
    /// inside CUDA Graphs (`100% 0-ULP` bit-exact, race-free).
    pub(super) sh_stream: crate::cuda_ffi::CUstream,
    pub(super) ev_sh_fork: crate::cuda_ffi::CUevent,
    pub(super) ev_sh_join: crate::cuda_ffi::CUevent,
    pub(super) use_sh_overlap: bool,
    pub(super) ssm_parity: u8,
    pub(super) decode_sparse_active: bool,
    pub(super) verify_sparse_active: bool,
    pub(super) sampling_temp: f32,
    pub(super) sampling_top_p: f32,
    pub(super) sampling_top_k: usize,
    pub(super) cert_head_topk: bool,
    #[cfg(test)]
    pub(super) force_dense_sample: bool,
    #[cfg(test)]
    pub(super) exact_cpu_topk_ref: bool,
    pub(super) sampling_seed: u64,
    pub(super) d_sample_part: DeviceBuf,
    pub(super) h_sample_out: PinnedHostBuf,
    pub(super) last_mtp_q_pmfs: Vec<Vec<(u32, f32)>>,
    pub(super) has_multilingual_tok: core::cell::Cell<bool>,
    pub tree_spec_enabled: bool,
    pub weaver_tree_enabled: bool,
    pub pctree: weaver_tree::PcTreeConfig,
    pub taps_budget_max: Option<usize>,
    pub tree_spec_tau: Option<f32>,
    adaptive_q6: bool,
    online_spec: Option<mtp::OnlineSpec>,
    pub spec_windows: usize,
    pub mtp_tree_fires: usize,
    pub mtp_tree_rescues: usize,
    pub suffix_copy_streak: u8,
    pub suffix_copy_cooldown: u8,
    pub weaver_rb_free_hits: usize,
    pub weaver_rb_total: usize,
    pub bevy_enabled: bool,
    pub(super) bevy_cache: std::cell::RefCell<Option<bevy_scheduler::BevyExpertCache>>,
    /// Opt-in per-layer pre-MoE activation & router top-k capture for `collect-calib` (#622).
    /// Always `None` during normal inference (`0%` overhead, `0-ULP` unchanged).
    pub moe_calib_capture: std::cell::RefCell<Option<crate::flist_quant::FlistCalibData>>,
    ple_prev1: i64,
    ple_prev2: i64,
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
    pub(super) fn all_hc_block_quant(&self) -> bool {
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

    pub(super) fn launch_hc_low_reduce4(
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

    pub fn reset(&mut self) -> Result<(), String> {
        self.reset_impl(false)
    }

    /// Resets ONLY the currently swapped-in slot (`active_slot`) without wiping other slots'
    /// `DFlash 2` `seq_state` rings (`#730` Step 1: prevents `reset_slot(0)` / `prefill_slot(0)`
    /// from clobbering concurrent slots `1..C-1`).
    pub(super) fn reset_active_slot_only(&mut self) -> Result<(), String> {
        self.reset_impl(true)
    }

    fn reset_impl(&mut self, slot_only: bool) -> Result<(), String> {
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
        for layer in &mut self.layers {
            if let Some(ple) = &mut layer.ple {
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemsetD8_v2)(
                            ple.conv_hist4.ptr,
                            0,
                            ple.conv_hist4.byte_len,
                        ),
                        "zero ple",
                    )?;
                }
            }
            if let AttnLayerGpu::Gdn {
                conv_state,
                ssm_state,
                ..
            } = &mut layer.attn
            {
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemsetD8_v2)(conv_state.ptr, 0, conv_state.byte_len),
                        "zero conv",
                    )?;
                }
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemsetD8_v2)(ssm_state.ptr, 0, ssm_state.byte_len),
                        "zero ssm",
                    )?;
                }
            } else if let AttnLayerGpu::Qsa {
                idx_raw_k_ring,
                idx_block_k,
                ..
            } = &mut layer.attn
            {
                let clear_blks = ((prev_pos >> 2) + 8) * 128 * 2;
                let clear_blk_bytes = clear_blks.min(idx_block_k.byte_len);
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemsetD8_v2)(
                            idx_raw_k_ring.ptr,
                            0,
                            idx_raw_k_ring.byte_len,
                        ),
                        "zero idx_raw_k_ring",
                    )?;
                }
                if clear_blk_bytes > 0 {
                    idx_block_k.zero_rw_range(0, clear_blk_bytes)?;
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
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemsetD8_v2)(
                            ple.conv_hist4.ptr,
                            0,
                            ple.conv_hist4.byte_len,
                        ),
                        "zero mtp ple",
                    )?;
                }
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
                unsafe {
                    if clear_kv_bytes > 0 {
                        check_cu(
                            (self.ctx.api.cuMemsetD8_v2)(k_cache.ptr, 0, clear_kv_bytes),
                            "zero mtp k_cache",
                        )?;
                        check_cu(
                            (self.ctx.api.cuMemsetD8_v2)(v_cache.ptr, 0, clear_kv_bytes),
                            "zero mtp v_cache",
                        )?;
                    }
                    if let (Some(ks), Some(vs)) = (k_scales.as_ref(), v_scales.as_ref()) {
                        let clear_sc = (clear_rows * scale_row_bytes).min(ks.byte_len);
                        if clear_sc > 0 {
                            check_cu(
                                (self.ctx.api.cuMemsetD8_v2)(ks.ptr, 0, clear_sc),
                                "zero mtp k_scales",
                            )?;
                            check_cu(
                                (self.ctx.api.cuMemsetD8_v2)(vs.ptr, 0, clear_sc),
                                "zero mtp v_scales",
                            )?;
                        }
                    }
                    check_cu(
                        (self.ctx.api.cuMemsetD8_v2)(
                            idx_raw_k_ring.ptr,
                            0,
                            idx_raw_k_ring.byte_len,
                        ),
                        "zero mtp idx_raw_k_ring",
                    )?;
                    if clear_blk_bytes > 0 {
                        check_cu(
                            (self.ctx.api.cuMemsetD8_v2)(idx_block_k.ptr, 0, clear_blk_bytes),
                            "zero mtp idx_block_k",
                        )?;
                    }
                }
            }
        }
        if let Some(loop_ad) = &mut self.loop_adapter {
            loop_ad.reset(&self.ctx, prev_pos)?;
        }
        unsafe {
            check_cu(
                (self.ctx.api.cuStreamSynchronize)(core::ptr::null_mut()),
                "cuStreamSynchronize(default_reset)",
            )?;
        }
        self.ctx.sync_compute()
    }

    #[inline]
    pub fn loop_active(&self) -> bool {
        self.loop_adapter
            .as_ref()
            .is_some_and(|a| a.active_passes >= 2)
    }

    #[inline]
    pub fn loop_adapter_info(&self) -> Option<(&str, crate::qwen4_loop::Qwen4LoopPassesMode, u32)> {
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
    pub(super) fn run_q4_loop_fold_branch(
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
    pub(super) fn run_q4_loop_entry(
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
    pub(super) fn run_q4_loop_mixer(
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
    pub(super) fn splitmix64_u01(seed: u64, salt: u64) -> f32 {
        let mut z = seed.wrapping_add(salt.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (((z >> 40) & 0xFF_FFFF) as f32) * (1.0 / 16_777_216.0)
    }

    pub(super) fn enqueue_sample_rows(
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
    pub(super) fn build_target_pmf_from_pinned(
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

    pub(super) fn sample_row_from_pinned(&self, row: usize, step_pos: usize) -> u32 {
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
    pub(super) fn launch(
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
    pub(super) fn launch_pdl(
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

    #[track_caller]
    pub(super) fn launch_pdl_3d(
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
    pub(super) fn launch_pdl_dyn(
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
    pub(super) fn launch_dyn(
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
    pub(super) fn launch_3d(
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

    pub(super) fn gemv(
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

    fn share_quant_one(
        &self,
        stream: crate::cuda_ffi::CUstream,
        mut x: CUdeviceptr,
        mut cols: i32,
        b: i32,
    ) -> Result<(CUdeviceptr, CUdeviceptr), String> {
        if b != 1 || x == 0 || !matches!(cols, 2048 | 4096) {
            return Err("unsupported shared Q6 activation".into());
        }
        let mut q = self.d_flist_xq.ptr;
        let mut s = self.d_flist_xsc.ptr;
        let mut args: [*mut c_void; 4] = [
            (&mut x as *mut CUdeviceptr).cast(),
            (&mut q as *mut CUdeviceptr).cast(),
            (&mut s as *mut CUdeviceptr).cast(),
            (&mut cols as *mut i32).cast(),
        ];
        self.launch_pdl_on_stream(
            stream,
            self.fns.bq_i8_quant_act_w8,
            cols as u32 / 1024,
            1,
            256,
            &mut args,
        )?;
        Ok((q, s))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn gemv_bq_launch(
        &self,
        bq: &dense_quant::BlockQuantGpu,
        x_f32: CUdeviceptr,
        xq_pre: CUdeviceptr,
        xsc_pre: CUdeviceptr,
        y: CUdeviceptr,
        rows: i32,
        cols: i32,
        b: i32,
        post_op: i32,
    ) -> Result<(), String> {
        let mut wm = bq.main.ptr;
        let mut wa = bq.aux.as_ref().map_or(0, |buf| buf.ptr);
        let mut ws = bq.scales_f16.ptr;
        let mut xf = x_f32;
        let mut xq = xq_pre;
        let mut xs = xsc_pre;
        let mut yo = y;
        let mut r = rows;
        let mut c = cols;
        let mut bb = b;
        let mut fmt = bq.fmt.as_kernel_fmt().unwrap_or(0);
        check_gemv_bq_prequant_invariant(b, fmt, xq_pre, xsc_pre)?;
        let mut po = post_op;
        let mut args: [*mut c_void; 12] = [
            (&mut wm as *mut CUdeviceptr).cast(),
            (&mut wa as *mut CUdeviceptr).cast(),
            (&mut ws as *mut CUdeviceptr).cast(),
            (&mut xf as *mut CUdeviceptr).cast(),
            (&mut xq as *mut CUdeviceptr).cast(),
            (&mut xs as *mut CUdeviceptr).cast(),
            (&mut yo as *mut CUdeviceptr).cast(),
            (&mut r as *mut i32).cast(),
            (&mut c as *mut i32).cast(),
            (&mut bb as *mut i32).cast(),
            (&mut fmt as *mut i32).cast(),
            (&mut po as *mut i32).cast(),
        ];
        if bq.shared_q6 {
            if xq == 0 {
                (xq, xs) = self.share_quant_one(self.ctx.compute_stream, x_f32, cols, b)?;
                args[4] = (&mut xq as *mut CUdeviceptr).cast();
                args[5] = (&mut xs as *mut CUdeviceptr).cast();
            }
            let gy = (b as u32).div_ceil(8);
            if cols == 2048 && post_op == 0 && rows % 32 == 0 {
                return self.launch_pdl_on_stream(
                    self.ctx.compute_stream,
                    self.fns.share_one,
                    rows as u32 / 32,
                    gy,
                    128,
                    &mut args,
                );
            }
            if cols == 4096 && rows == 2048 {
                return self.launch_pdl_on_stream(
                    self.ctx.compute_stream,
                    if gy == 1 {
                        self.fns.share_output
                    } else {
                        self.fns.share_many
                    },
                    256,
                    gy,
                    256,
                    &mut args,
                );
            }
            return Err("unsupported shared Q6 shape".into());
        }
        let pf64_ctas = (rows as u32 / 64).saturating_mul((b as u32).div_ceil(128));
        if b >= 96
            && pf64_ctas >= 32
            && fmt != 3
            && xq_pre != 0
            && post_op == 0
            && (rows & 63) == 0
            && (cols & 127) == 0
        {
            let mut yf = y;
            let mut yb_null: CUdeviceptr = 0;
            let mut mv = b;
            let mut nv = rows;
            let mut kv = cols;
            let mut fv = fmt;
            let mut po_i = post_op;
            let mut tc_args: [*mut c_void; 12] = [
                (&mut wm as *mut CUdeviceptr).cast(),
                (&mut wa as *mut CUdeviceptr).cast(),
                (&mut ws as *mut CUdeviceptr).cast(),
                (&mut xq as *mut CUdeviceptr).cast(),
                (&mut xs as *mut CUdeviceptr).cast(),
                (&mut yf as *mut CUdeviceptr).cast(),
                (&mut yb_null as *mut CUdeviceptr).cast(),
                (&mut mv as *mut i32).cast(),
                (&mut nv as *mut i32).cast(),
                (&mut kv as *mut i32).cast(),
                (&mut fv as *mut i32).cast(),
                (&mut po_i as *mut i32).cast(),
            ];
            return self.launch_pdl(
                self.fns.pf_bq_gemm_tc_64x128,
                (rows as u32) / 64,
                (b as u32).div_ceil(128),
                256,
                &mut tc_args,
            );
        }
        if (b >= 6 || (b >= 2 && (cols >= 4096 || rows >= 2048)))
            && fmt != 3
            && xq_pre != 0
            && (rows & 7) == 0
            && (cols & 127) == 0
        {
            return self.launch_pdl(
                self.fns.vf_bq_gemm_tc_m16,
                (rows as u32) / 8,
                (b as u32).div_ceil(16),
                128,
                &mut args,
            );
        }
        let gy = (b as u32).div_ceil(8);
        if rows <= 640 && cols >= 2048 {
            self.launch_pdl(
                self.fns.bq_gemv_small_b8,
                (rows as u32).div_ceil(2),
                gy,
                256,
                &mut args,
            )
        } else if rows <= 4096 && cols <= 4096 {
            self.launch_pdl(
                self.fns.bq_gemv_1r_b8,
                (rows as u32).div_ceil(8),
                gy,
                256,
                &mut args,
            )
        } else {
            self.launch_pdl(
                self.fns.bq_gemv_b8,
                (rows as u32).div_ceil(16),
                gy,
                256,
                &mut args,
            )
        }
    }

    fn gemv_dense(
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
    pub(super) fn observe_tok_slice(&self, toks: &[u32]) {
        if !self.has_multilingual_tok.get() && toks.iter().any(|&t| (100_352..247_936).contains(&t))
        {
            self.has_multilingual_tok.set(true);
        }
    }

    fn run_hc_norm(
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
    fn gemv_small_pair(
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
    pub(super) fn run_hc_bq_b(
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
            self.launch_pdl(self.fns.vf_fp8_hc_down_inj_b8, gx_dn, gy16, 128, &mut a_dn)?;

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
                self.fns.vf_fp8_hc_up_mix4_b8,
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
    pub(super) fn run_nvfp4_moe_mxf4_n8(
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
            self.launch(self.fns.pf_moe_group_sort, 1, 1, 256, &mut ags)?;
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
            self.launch(self.fns.pf_quant_nvfp4_2term, b as u32, 1, 128, &mut aq)?;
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
                (&mut is_2t_up_i32 as *mut i32).cast(),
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
            let mut a1: [*mut c_void; 10] = [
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
            ];
            self.launch(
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
            let mut a2: [*mut c_void; 13] = [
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
            let mut a2: [*mut c_void; 9] = [
                (&mut dn as *mut CUdeviceptr).cast(),
                (&mut dnsc as *mut CUdeviceptr).cast(),
                (&mut mc as *mut CUdeviceptr).cast(),
                (&mut ms as *mut CUdeviceptr).cast(),
                (&mut mg as *mut CUdeviceptr).cast(),
                (&mut eo as *mut CUdeviceptr).cast(),
                (&mut et as *mut CUdeviceptr).cast(),
                (&mut es as *mut CUdeviceptr).cast(),
                (&mut bp as *mut CUdeviceptr).cast(),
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

    fn run_hc_mix(&self, hc: &HyperConnGpu) -> Result<(), String> {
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

    pub(super) fn upload_ple_embedding(&mut self, tok: u32) -> Result<(), String> {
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
