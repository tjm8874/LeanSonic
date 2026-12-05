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
    CapturedGraphExec, CudaContextHandle, DeviceBuf, PinnedHostBuf,
};
use crate::safetensors::ShardedSafeTensors;

mod cert_head;
mod decode;
pub mod dense_quant;
mod gdn_qsa;
#[path = "../qwen4_mtp.rs"]
mod mtp;
mod multiseq;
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

/// Inlines `include/qwen4/01..06_*.cuh` + `include/certified_head_sm120.cuh` with exact
/// byte-for-byte SHA-256 identity against the monolithic `qwen4_sm120.cu` kernel suite (`#505`, `#510`).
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
    embed_hc4: CUfunction,
    bf16_gemv: CUfunction,
    bf16_gemv_small: CUfunction,
    q8_gemv: CUfunction,
    hc_norm4: CUfunction,
    hc_mix4: CUfunction,
    ple_gate_conv: CUfunction,
    gdn_decode_step: CUfunction,
    qsa_norm_rope_kv_write: CUfunction,
    qsa_attn_decode: CUfunction,
    qsa_attn_reduce: CUfunction,
    moe_router_top8: CUfunction,
    moe_bf16_up_swiglu: CUfunction,
    moe_bf16_down_reduce: CUfunction,
    moe_fp8_up_swiglu: CUfunction,
    moe_fp8_down_reduce: CUfunction,
    flist_quant_act: CUfunction,
    moe_flist_up_swiglu: CUfunction,
    moe_flist_down_reduce: CUfunction,
    shared_swiglu: CUfunction,
    argmax_vocab: CUfunction,
    // Phase 2 (v2.4.2) Batched Blackwell Tensor Core Prefill kernels
    pf_embed_hc4: CUfunction,
    pf_bf16_gemm_tc: CUfunction,
    pf_q8_gemm_tc: CUfunction,
    pf_hc_norm4: CUfunction,
    #[allow(dead_code)]
    pf_hc_mix4: CUfunction,
    pf_ple_gate_conv: CUfunction,
    pf_gdn_conv_norm: CUfunction,
    pf_gdn_out_norm: CUfunction,
    pf_qsa_norm_rope_kv_write: CUfunction,
    pf_qsa_flash_attn: CUfunction,
    pf_moe_router_top8: CUfunction,
    pf_shared_swiglu: CUfunction,
    pf_moe_group_sort: CUfunction,
    _pf_moe_reduce8_shared: CUfunction,
    pf_moe_fp8_up_grouped: CUfunction,
    pf_moe_fp8_down_grouped: CUfunction,
    pf_moe_bf16_up_swiglu: CUfunction,
    pf_moe_bf16_down_reduce: CUfunction,
    pf_flist_quant_act: CUfunction,
    // Phase 3 (v2.4.3) Multi-Slot C = 1..=4 weight-sharing decode GEMV
    bf16_gemv_c4: CUfunction,
    bf16_gemv_small_c4: CUfunction,
    q8_gemv_c4: CUfunction,
    // Issue #491 (v2.5.1) Decode kernel fusion + 8-col Value-tile GDN verify
    bf16_gemv_small_pair: CUfunction,
    shared_gate_up_swiglu: CUfunction,
    gdn_verify_8col: CUfunction,
    // Phase 4 (v2.5.2) Qwen4 built-in MTP drafter kernels
    mtp_rmsnorm: CUfunction,
    mtp_fuse_hc: CUfunction,
    mtp_embed_f32: CUfunction,
    // Phase 5 (v2.5.3) Native ModelOpt NVFP4 MoE kernels
    moe_nvfp4_up_swiglu: CUfunction,
    moe_nvfp4_down_reduce: CUfunction,
    pf_moe_nvfp4_up_grouped: CUfunction,
    pf_moe_nvfp4_down_grouped: CUfunction,
    // Phase 6 (v2.5.4) Blackwell Hardware Tensor Core Roofline Prefill kernels
    pf_f32_to_bf16_vec: CUfunction,
    pf_bf16_gemm_tc_128: CUfunction,
    pf_bf16_gemm_tc_128x128: CUfunction,
    pf_bf16_small_n: CUfunction,
    pf_ple_conv_step2: CUfunction,
    pf_ple_conv_commit: CUfunction,
    pf_gdn_conv_commit: CUfunction,
    pf_quant_act_fp8_blk128: CUfunction,
    pf_moe_flist_up_grouped_tc: CUfunction,
    pf_moe_flist_down_grouped_tc: CUfunction,
    // QSA Sparse Indexer (`indexer_budget = 2048` / Top-512 4-token blocks <= 100 KiB SMEM)
    qsa_idx_prep_decode: CUfunction,
    pf_qsa_idx_prep: CUfunction,
    pf_qsa_idx_ring_commit: CUfunction,
    qsa_score_blocks_decode: CUfunction,
    pf_qsa_score_blocks_tc: CUfunction,
    qsa_select_top512_radix: CUfunction,
    pf_q8_quant_act: CUfunction,
    pf_q8_gemm_tc_128: CUfunction,
    pf_gdn_wy_prep_chunk64: CUfunction,
    pf_gdn_wy_scan_chunk64: CUfunction,
    pf_hc_up_mix4_tc: CUfunction,
    bf16_gemv_b8: CUfunction,
    bf16_gemv_small_b8: CUfunction,
    bf16_gemv_small_pair_b8: CUfunction,
    shared_gate_up_swiglu_b8: CUfunction,
    q8_gemv_b8: CUfunction,
    vf_moe_fp8_up_grouped: CUfunction,
    vf_moe_fp8_down_grouped: CUfunction,
    vf_moe_nvfp4_up_grouped: CUfunction,
    vf_moe_nvfp4_down_grouped: CUfunction,
    vf_moe_flist_up_grouped: CUfunction,
    vf_moe_flist_down_grouped: CUfunction,
    vf_moe_reduce8_shared: CUfunction,
    vf_qsa_idx_prep: CUfunction,
    vf_qsa_idx_ring_commit: CUfunction,
    vf_qsa_score_blocks: CUfunction,
    hc_up_mix4_b8: CUfunction,
    mask_logits_allow_bitset: CUfunction,
    // Phase 8 (v2.8.0 / Issue #510) Layer-Selective Planar Block-128 Quantized Dense/Shared/HC Kernels
    pf_fp8_quant_act: CUfunction,
    bq_i8_quant_act_w8: CUfunction,
    bq_gemv_b8: CUfunction,
    bq_gemv_1r_b8: CUfunction,
    bq_gemv_multi4_b8: CUfunction,
    bq_gemv_small_b8: CUfunction,
    bq_shared_gate_up_swiglu_b8: CUfunction,
    bq_hc_down_inj_b8: CUfunction,
    bq_hc_up_mix4_b8: CUfunction,
    #[allow(dead_code)]
    pf_bq_gemm_tc_128x128: CUfunction,
    pf_bq_gemm_tc_64x128: CUfunction,
    pf_hc_up_mix4_bq_tc: CUfunction,
    // Phase 9 (v2.9.0 / Issue #516) Native SM120a 2-Term `mxf4nvf4.block_scale` MoE Prefill
    pf_quant_nvfp4_2term: CUfunction,
    pf_moe_nvfp4_up_mxf4: CUfunction,
    pf_moe_nvfp4_down_mxf4: CUfunction,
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
        let load = |name: &str| -> Result<CUfunction, String> {
            let c = CString::new(name).unwrap();
            let mut f: CUfunction = core::ptr::null_mut();
            unsafe {
                check_cu(
                    (ctx.api.cuModuleGetFunction)(&mut f, module, c.as_ptr()),
                    name,
                )?;
            }
            Ok(f)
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
            qsa_norm_rope_kv_write: load("q4_qsa_norm_rope_kv_write")?,
            qsa_attn_decode: load("q4_qsa_attn_decode")?,
            qsa_attn_reduce: load("q4_qsa_attn_reduce")?,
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
            pf_moe_router_top8: load("q4_pf_moe_router_top8")?,
            pf_shared_swiglu: load("q4_pf_shared_swiglu")?,
            pf_moe_group_sort: load("q4_pf_moe_group_sort")?,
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
            moe_nvfp4_up_swiglu: load("q4_moe_nvfp4_up_swiglu")?,
            moe_nvfp4_down_reduce: load("q4_moe_nvfp4_down_reduce")?,
            pf_moe_nvfp4_up_grouped: {
                let f = load("q4_pf_moe_nvfp4_up_grouped")?;
                unsafe {
                    let _ = (ctx.api.cuFuncSetAttribute)(f, 9, 100);
                }
                f
            },
            pf_moe_nvfp4_down_grouped: load("q4_pf_moe_nvfp4_down_grouped")?,
            pf_f32_to_bf16_vec: load("q4_pf_f32_to_bf16_vec")?,
            pf_bf16_gemm_tc_128: load("q4_pf_bf16_gemm_tc_128")?,
            pf_bf16_gemm_tc_128x128: {
                let f = load("q4_pf_bf16_gemm_tc_128x128")?;
                unsafe {
                    let _ = (ctx.api.cuFuncSetAttribute)(f, 9, 100);
                }
                f
            },
            pf_bf16_small_n: load("q4_pf_bf16_small_n")?,
            pf_ple_conv_step2: load("q4_pf_ple_conv_step2")?,
            pf_ple_conv_commit: load("q4_pf_ple_conv_commit")?,
            pf_gdn_conv_commit: load("q4_pf_gdn_conv_commit")?,
            pf_quant_act_fp8_blk128: load("q4_pf_quant_act_fp8_blk128")?,
            pf_moe_flist_up_grouped_tc: load("q4_pf_moe_flist_up_grouped_tc")?,
            pf_moe_flist_down_grouped_tc: load("q4_pf_moe_flist_down_grouped_tc")?,
            qsa_idx_prep_decode: load("q4_qsa_idx_prep_decode")?,
            pf_qsa_idx_prep: load("q4_pf_qsa_idx_prep")?,
            pf_qsa_idx_ring_commit: load("q4_pf_qsa_idx_ring_commit")?,
            qsa_score_blocks_decode: load("q4_qsa_score_blocks_decode")?,
            pf_qsa_score_blocks_tc: load("q4_pf_qsa_score_blocks_tc")?,
            qsa_select_top512_radix: load("q4_qsa_select_top512_radix")?,
            pf_q8_quant_act: load("q4_pf_q8_quant_act")?,
            pf_q8_gemm_tc_128: load("q4_pf_q8_gemm_tc_128")?,
            pf_gdn_wy_prep_chunk64: load("q4_pf_gdn_wy_prep_chunk64")?,
            pf_gdn_wy_scan_chunk64: load("q4_pf_gdn_wy_scan_chunk64")?,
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
            pf_fp8_quant_act: load("q4_pf_fp8_quant_act")?,
            bq_i8_quant_act_w8: load("q4_bq_i8_quant_act_w8")?,
            bq_gemv_b8: load("q4_bq_gemv_b8")?,
            bq_gemv_1r_b8: load("q4_bq_gemv_1r_b8")?,
            bq_gemv_multi4_b8: load("q4_bq_gemv_multi4_b8")?,
            bq_gemv_small_b8: load("q4_bq_gemv_small_b8")?,
            bq_shared_gate_up_swiglu_b8: load("q4_bq_shared_gate_up_swiglu_b8")?,
            bq_hc_down_inj_b8: load("q4_bq_hc_down_inj_b8")?,
            bq_hc_up_mix4_b8: load("q4_bq_hc_up_mix4_b8")?,
            pf_bq_gemm_tc_128x128: {
                let f = load("q4_pf_bq_gemm_tc_128x128")?;
                unsafe {
                    let _ = (ctx.api.cuFuncSetAttribute)(f, 9, 100);
                }
                f
            },
            pf_bq_gemm_tc_64x128: load("q4_pf_bq_gemm_tc_64x128")?,
            pf_hc_up_mix4_bq_tc: load("q4_pf_hc_up_mix4_bq_tc")?,
            pf_quant_nvfp4_2term: load("q4_pf_quant_nvfp4_2term")?,
            pf_moe_nvfp4_up_mxf4: load("q4_pf_moe_nvfp4_up_mxf4")?,
            pf_moe_nvfp4_down_mxf4: load("q4_pf_moe_nvfp4_down_mxf4")?,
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

const Q4_PF_MAX_B: usize = 4096;

/// Pre-warmed / lazily allocated scratch buffers for Batched Blackwell Tensor Core Prefill
/// (`B <= 4096` on >=12 GiB headroom, `2048` on >=6 GiB, `1024` on >=20 GiB total, `256` on 16 GB).
struct Q4PrefillScratch {
    max_b: usize,
    tok_ids: DeviceBuf,            // I32 [B]
    hc: DeviceBuf,                 // F32 [B, 8192]
    hc_norm: DeviceBuf,            // F32 [B, 8192]
    hc_low: DeviceBuf,             // F32 [B, 256]
    hc_up: DeviceBuf,              // F32 [B, 8192]
    hc_inj: DeviceBuf,             // F32 [B, 4]
    hc_inj_tmp: DeviceBuf,         // F32 [B, 4]
    x: DeviceBuf,                  // F32 [B, 2048]
    x_bf16: DeviceBuf,             // BF16 [B, 8192] / E4M3 [B*8, 512] staging for TC GEMM & MoE
    branch: DeviceBuf,             // F32 [B, 2048]
    ple_emb: DeviceBuf,            // F32 [B, 2048]
    ple_key: DeviceBuf,            // F32 [B, 8192]
    ple_val: DeviceBuf,            // F32 [B, 2048]
    qkv: DeviceBuf,                // F32 [B, 8192]
    qkv_norm: DeviceBuf,           // F32 [B, 8192]
    z: DeviceBuf,                  // F32 [B, 4096]
    a: DeviceBuf,                  // F32 [B, 32]
    b: DeviceBuf,                  // F32 [B, 32]
    attn_raw: DeviceBuf,           // F32 [B, 4096]
    attn_out: DeviceBuf,           // F32 [B, 4096]
    q_rot: DeviceBuf,              // F32 [B, 4096]
    q_gate: DeviceBuf,             // F32 [B, 4096]
    k_tmp: DeviceBuf,              // F32 [B, 512]
    v_tmp: DeviceBuf,              // F32 [B, 512]
    router_logits: DeviceBuf,      // F32 [B, 256]
    top8_ids: DeviceBuf,           // I32 [B, 8]
    top8_w: DeviceBuf,             // F32 [B, 8]
    exp_offsets: DeviceBuf,        // I32 [257]
    exp_tok_idx: DeviceBuf,        // I32 [B * 8]
    exp_slot_idx: DeviceBuf,       // I32 [B * 8]
    moe_mid: DeviceBuf,            // F32 [B, 8, 512]
    moe_down_out: DeviceBuf,       // F32 [B, 8, 2048] (0-ULP deterministic reduce buffer)
    flist_xq: DeviceBuf,           // I32 [B * 8 * 128] (max(B*512, B*8*128))
    flist_xsc: DeviceBuf,          // F32 [B * 8 * 4]
    sh_g: DeviceBuf,               // F32 [B, 512]
    sh_u: DeviceBuf,               // F32 [B, 512]
    sh_mid: DeviceBuf,             // F32 [B, 512]
    sh_out: DeviceBuf,             // F32 [B, 2048]
    sh_gate: DeviceBuf,            // F32 [B]
    h_ple_emb: [PinnedHostBuf; 2], // Double-buffered Pinned F32 [B, 2048] for overlapped CPU Engram gather + HtoD!
    h_tok_ids: [PinnedHostBuf; 2], // Double-buffered Pinned I32 [B] for async token-ID HtoD!
    h2d_done: [CUevent; 2],
    ctx_ref: Arc<CudaContextHandle>,
    x_bf16_src: core::cell::Cell<CUdeviceptr>,
    x_q8_src: core::cell::Cell<CUdeviceptr>,
    x_quant_fmt: core::cell::Cell<i32>,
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

impl Q4PrefillScratch {
    fn alloc(ctx: &Arc<CudaContextHandle>) -> Result<Self, String> {
        let (free_vram, total_vram) = ctx.mem_info().unwrap_or((0, 0));
        let gib = 1024usize * 1024 * 1024;
        let b = if total_vram < 20 * gib {
            256
        } else if free_vram >= 12 * gib {
            Q4_PF_MAX_B
        } else if free_vram >= 6 * gib {
            2048
        } else {
            1024
        };
        Ok(Self {
            max_b: b,
            tok_ids: DeviceBuf::alloc_zeroed(ctx, b * 4)?,
            hc: DeviceBuf::alloc_zeroed(ctx, b * Q4_HC_D * 4)?,
            hc_norm: DeviceBuf::alloc_zeroed(ctx, b * Q4_HC_D * 4)?,
            hc_low: DeviceBuf::alloc_zeroed(ctx, b * Q4_HC_LOW * 4)?,
            hc_up: DeviceBuf::alloc_zeroed(ctx, 16 * Q4_HC_D * 4)?,
            hc_inj: DeviceBuf::alloc_zeroed(ctx, b * 4 * 4)?,
            hc_inj_tmp: DeviceBuf::alloc_zeroed(ctx, b * 4 * 4)?,
            x: DeviceBuf::alloc_zeroed(ctx, b * Q4_D * 4)?,
            x_bf16: DeviceBuf::alloc_zeroed(ctx, b * Q4_HC_D * 2)?,
            branch: DeviceBuf::alloc_zeroed(ctx, b * Q4_D * 4)?,
            ple_emb: DeviceBuf::alloc_zeroed(ctx, b * Q4_D * 4)?,
            ple_key: DeviceBuf::alloc_zeroed(ctx, b * Q4_HC_D * 4)?,
            ple_val: DeviceBuf::alloc_zeroed(ctx, b * Q4_D * 4)?,
            qkv: DeviceBuf::alloc_zeroed(ctx, b * 8192 * 4)?,
            qkv_norm: DeviceBuf::alloc_zeroed(ctx, b * 8192 * 4)?,
            z: DeviceBuf::alloc_zeroed(ctx, b * 4096 * 4)?,
            a: DeviceBuf::alloc_zeroed(ctx, b * 32 * 4)?,
            b: DeviceBuf::alloc_zeroed(ctx, b * 32 * 4)?,
            attn_raw: DeviceBuf::alloc_zeroed(ctx, b * 4096 * 4)?,
            attn_out: DeviceBuf::alloc_zeroed(ctx, b * 4096 * 4)?,
            q_rot: DeviceBuf::alloc_zeroed(ctx, b * 4096 * 4)?,
            q_gate: DeviceBuf::alloc_zeroed(ctx, b * 4096 * 4)?,
            k_tmp: DeviceBuf::alloc_zeroed(ctx, b * 512 * 4)?,
            v_tmp: DeviceBuf::alloc_zeroed(ctx, b * 512 * 4)?,
            router_logits: DeviceBuf::alloc_zeroed(ctx, b * Q4_EXP * 4)?,
            top8_ids: DeviceBuf::alloc_zeroed(ctx, b * Q4_TOP_K * 4)?,
            top8_w: DeviceBuf::alloc_zeroed(ctx, b * Q4_TOP_K * 4)?,
            exp_offsets: DeviceBuf::alloc_zeroed(ctx, 4096 * 4)?,
            exp_tok_idx: DeviceBuf::alloc_zeroed(ctx, b * Q4_TOP_K * 4)?,
            exp_slot_idx: DeviceBuf::alloc_zeroed(ctx, b * Q4_TOP_K * 4)?,
            moe_mid: DeviceBuf::alloc_zeroed(ctx, b * Q4_TOP_K * Q4_MOE_FF * 4)?,
            moe_down_out: DeviceBuf::alloc_zeroed(ctx, b * Q4_TOP_K * Q4_D * 4)?,
            flist_xq: DeviceBuf::alloc_zeroed(ctx, b * Q4_HC_D.max(Q4_TOP_K * 128 * 4))?,
            flist_xsc: DeviceBuf::alloc_zeroed(ctx, b * (Q4_HC_D / 128).max(Q4_TOP_K * 4) * 4)?,
            sh_g: DeviceBuf::alloc_zeroed(ctx, b * Q4_MOE_FF * 4)?,
            sh_u: DeviceBuf::alloc_zeroed(ctx, b * Q4_MOE_FF * 4)?,
            sh_mid: DeviceBuf::alloc_zeroed(ctx, b * Q4_MOE_FF * 4)?,
            sh_out: DeviceBuf::alloc_zeroed(ctx, b * Q4_D * 4)?,
            sh_gate: DeviceBuf::alloc_zeroed(ctx, b * 4)?,
            h_ple_emb: [
                PinnedHostBuf::alloc_zeroed(ctx, b * Q4_D * 4)?,
                PinnedHostBuf::alloc_zeroed(ctx, b * Q4_D * 4)?,
            ],
            h_tok_ids: [
                PinnedHostBuf::alloc_zeroed(ctx, b * 4)?,
                PinnedHostBuf::alloc_zeroed(ctx, b * 4)?,
            ],
            h2d_done: {
                let mut ev0: CUevent = core::ptr::null_mut();
                let mut ev1: CUevent = core::ptr::null_mut();
                unsafe {
                    check_cu((ctx.api.cuEventCreate)(&mut ev0, 2), "cuEventCreate(pf0)")?;
                    check_cu((ctx.api.cuEventCreate)(&mut ev1, 2), "cuEventCreate(pf1)")?;
                }
                [ev0, ev1]
            },
            ctx_ref: Arc::clone(ctx),
            x_bf16_src: core::cell::Cell::new(0),
            x_q8_src: core::cell::Cell::new(0),
            x_quant_fmt: core::cell::Cell::new(-1),
        })
    }
}

/// Per-slot mutable recurrent + KV state for Multi-Slot `C = 1..=4` concurrent decoding.
/// Slot 0 lives in the engine's primary layer buffers; slots `1..C` live in `extra_slots`.
struct Q4SlotState {
    pos: usize,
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
    d_step_meta: DeviceBuf, // I32 [2]: [tok_id, pos]
    d_hc: DeviceBuf,        // F32 [8192]: post-L39 hc_hidden for MTP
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
    cert_head: Option<cert_head::Q4CertHeadGpu>,
    d_argmax: DeviceBuf,        // I32 [1]
    d_step_meta: DeviceBuf,     // I32 [2]: [tok_id, pos] for CUDA Graph decode
    h_ple_emb: PinnedHostBuf,   // Pinned host staging for PLE embedding [2048] f32
    h_step_meta: PinnedHostBuf, // Pinned host staging for [tok_id, pos]
    decode_graph_logits: Option<CapturedGraphExec>,
    decode_graph_nologits: Option<CapturedGraphExec>,
    graph_capture_failed: bool,
    pf_scratch: Option<Q4PrefillScratch>,
    extra_slots: Vec<Q4SlotState>,
    active_slot: usize,
    d_logits_c4: Option<DeviceBuf>,
    d_argmax_c4: Option<DeviceBuf>,
    model_dir: std::path::PathBuf,
    mtp: Option<mtp::Q4MtpDrafter>,
    dflash2: Option<crate::qwen4_dflash2::Qwen4DFlash2Drafter>,
    verify_snap: Option<mtp::Q4VerifySnap>,
    d_allow_bitset: Option<DeviceBuf>,
    allow_bitset_active: bool,
    // Runtime state
    zero_centered: i32,
    kv_int8: bool,
    pub max_ctx: usize,
    pub pos: usize,
    pub resident_layers: usize,
    pub spilled_layers: usize,
    pub is_flist: bool,
    pub dense_quant_profile: dense_quant::Q4DenseQuantProfile,
    pub forbid_thinking: bool,
    pub(super) use_mxf4_moe_prefill: bool,
    ple_prev1: i64,
    ple_prev2: i64,
}

impl Qwen4GpuEngine {
    pub fn reset(&mut self) -> Result<(), String> {
        self.ctx.bind_current()?;
        self.logits_dirty.set(false);
        self.logits_dirty_forbid.set(false);
        let prev_pos = self.pos;
        self.pos = 0;
        self.ple_prev1 = Q4_PLE_EOS_ID;
        self.ple_prev2 = Q4_PLE_EOS_ID;
        if let Some(df2) = &mut self.dflash2 {
            if self.active_slot == 0 {
                df2.reset();
            } else {
                df2.reset_cur_seq();
            }
        }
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
            } else if let AttnLayerGpu::Qsa { idx_raw_k_ring, .. } = &mut layer.attn {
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
            }
        }
        if let Some(mtp) = &mut self.mtp {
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
                ..
            } = &mut mtp.layer0.attn
            {
                let clear_rows = (prev_pos + 16).min(self.max_ctx);
                let row_bytes = 2 * 256 * if self.kv_int8 { 1 } else { 2 };
                let clear_kv_bytes = (clear_rows * row_bytes).min(k_cache.byte_len);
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
                        let clear_sc = (clear_rows * 4).min(ks.byte_len);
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
                }
            }
        }
        self.ctx.sync_compute()
    }

    /// Toggle `enable_thinking: false` / `reasoning_effort: "off"` thinking-opener suppression (`#497`).
    /// Invalidates cached decode/verify CUDA Graphs whenever the mask state changes so `forbid == false`
    /// remains a 100% `0-ULP` zero-overhead no-op.
    pub fn set_forbid_thinking(&mut self, forbid: bool) {
        if self.forbid_thinking != forbid {
            self.forbid_thinking = forbid;
            self.decode_graph_logits = None;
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
            self.decode_graph_logits = None;
            self.decode_graph_nologits = None;
            if let Some(snap) = &mut self.verify_snap {
                snap.clear_graphs();
            }
        }
    }

    /// Upload a packed `uint32_t` vocabulary `AllowBitset` (`Grammar` / `tool_choice`, `Issue #498`).
    /// Reuses a persistent `31,040 B` device buffer so dynamic per-token bitset updates preserve
    /// captured CUDA Graphs and incur `0 B` VRAM growth across arbitrarily many decode cycles.
    pub fn set_allow_bitset(&mut self, bitset: &crate::grammar::AllowBitset) -> Result<(), String> {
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
            self.decode_graph_logits = None;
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
            self.decode_graph_logits = None;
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

    /// Chunked Batched Embedding `q4_pf_embed_hc4` obeying `grid.y <= CUDA_MAX_GRID_YZ` (`65,535`,
    /// `Issue #497` / `basalt#1316`) for arbitrarily long `> 64K` (`<= 1M`) sequences.
    pub fn launch_pf_embed_hc4_rows(
        &self,
        tok_ids_ptr: CUdeviceptr,
        out_hc_ptr: CUdeviceptr,
        seq_len: usize,
    ) -> Result<(), String> {
        let mut off = 0usize;
        let max_gy = crate::generated_spec::CUDA_MAX_GRID_YZ as usize;
        while off < seq_len {
            let step = (seq_len - off).min(max_gy);
            let mut emb = self.embed_tokens.dev_ptr();
            let mut tids = tok_ids_ptr + (off * 4) as u64;
            let mut out = out_hc_ptr + (off * Q4_HC_D * 4) as u64;
            let mut bb = step as i32;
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

    #[track_caller]
    pub(super) fn launch(
        &self,
        func: CUfunction,
        gx: u32,
        gy: u32,
        bx: u32,
        args: &mut [*mut c_void],
    ) -> Result<(), String> {
        self.launch_3d(func, gx, gy, 1, bx, args)
    }

    #[track_caller]
    pub(super) fn launch_3d(
        &self,
        func: CUfunction,
        gx: u32,
        gy: u32,
        gz: u32,
        bx: u32,
        args: &mut [*mut c_void],
    ) -> Result<(), String> {
        let loc = core::panic::Location::caller();
        let max_yz = crate::generated_spec::CUDA_MAX_GRID_YZ;
        if gy > max_yz || gz > max_yz {
            return Err(format!(
                "CUDA grid.y/z ceiling exceeded at {}:{} (gx={gx}, gy={gy}, gz={gz}, max_yz={max_yz})",
                loc.file(),
                loc.line()
            ));
        }
        unsafe {
            check_cu(
                (self.ctx.api.cuLaunchKernel)(
                    func,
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
        let gy = (b as u32).div_ceil(8);
        if rows <= 640 && cols >= 2048 {
            self.launch(
                self.fns.bq_gemv_small_b8,
                (rows as u32).div_ceil(2),
                gy,
                256,
                &mut args,
            )
        } else if rows <= 4096 && cols <= 4096 {
            self.launch(
                self.fns.bq_gemv_1r_b8,
                (rows as u32).div_ceil(8),
                gy,
                256,
                &mut args,
            )
        } else {
            self.launch(
                self.fns.bq_gemv_b8,
                (rows as u32).div_ceil(16),
                gy,
                256,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn gemv_bq_multi4_launch(
        &self,
        t0: (&dense_quant::BlockQuantGpu, CUdeviceptr, i32),
        t1: (&dense_quant::BlockQuantGpu, CUdeviceptr, i32),
        t2: Option<(&dense_quant::BlockQuantGpu, CUdeviceptr, i32)>,
        t3: Option<(&dense_quant::BlockQuantGpu, CUdeviceptr, i32)>,
        x_f32: CUdeviceptr,
        xq_pre: CUdeviceptr,
        xsc_pre: CUdeviceptr,
        cols: i32,
        b: i32,
    ) -> Result<(), String> {
        let mut wm0 = t0.0.main.ptr;
        let mut wa0 = t0.0.aux.as_ref().map_or(0, |buf| buf.ptr);
        let mut ws0 = t0.0.scales_f16.ptr;
        let mut y0 = t0.1;
        let mut r0 = t0.2;

        let mut wm1 = t1.0.main.ptr;
        let mut wa1 = t1.0.aux.as_ref().map_or(0, |buf| buf.ptr);
        let mut ws1 = t1.0.scales_f16.ptr;
        let mut y1 = t1.1;
        let mut r1 = t1.2;

        let (mut wm2, mut wa2, mut ws2, mut y2, mut r2) = if let Some((bq, y, r)) = t2 {
            (
                bq.main.ptr,
                bq.aux.as_ref().map_or(0, |buf| buf.ptr),
                bq.scales_f16.ptr,
                y,
                r,
            )
        } else {
            (0, 0, 0, 0, 0)
        };
        let (mut wm3, mut wa3, mut ws3, mut y3, mut r3) = if let Some((bq, y, r)) = t3 {
            (
                bq.main.ptr,
                bq.aux.as_ref().map_or(0, |buf| buf.ptr),
                bq.scales_f16.ptr,
                y,
                r,
            )
        } else {
            (0, 0, 0, 0, 0)
        };

        let mut xf = x_f32;
        let mut xq = xq_pre;
        let mut xs = xsc_pre;
        let mut c = cols;
        let mut bb = b;
        let mut fmt = t0.0.fmt.as_kernel_fmt().unwrap_or(0);
        let mut args: [*mut c_void; 26] = [
            (&mut wm0 as *mut CUdeviceptr).cast(),
            (&mut wa0 as *mut CUdeviceptr).cast(),
            (&mut ws0 as *mut CUdeviceptr).cast(),
            (&mut y0 as *mut CUdeviceptr).cast(),
            (&mut r0 as *mut i32).cast(),
            (&mut wm1 as *mut CUdeviceptr).cast(),
            (&mut wa1 as *mut CUdeviceptr).cast(),
            (&mut ws1 as *mut CUdeviceptr).cast(),
            (&mut y1 as *mut CUdeviceptr).cast(),
            (&mut r1 as *mut i32).cast(),
            (&mut wm2 as *mut CUdeviceptr).cast(),
            (&mut wa2 as *mut CUdeviceptr).cast(),
            (&mut ws2 as *mut CUdeviceptr).cast(),
            (&mut y2 as *mut CUdeviceptr).cast(),
            (&mut r2 as *mut i32).cast(),
            (&mut wm3 as *mut CUdeviceptr).cast(),
            (&mut wa3 as *mut CUdeviceptr).cast(),
            (&mut ws3 as *mut CUdeviceptr).cast(),
            (&mut y3 as *mut CUdeviceptr).cast(),
            (&mut r3 as *mut i32).cast(),
            (&mut xf as *mut CUdeviceptr).cast(),
            (&mut xq as *mut CUdeviceptr).cast(),
            (&mut xs as *mut CUdeviceptr).cast(),
            (&mut c as *mut i32).cast(),
            (&mut bb as *mut i32).cast(),
            (&mut fmt as *mut i32).cast(),
        ];
        let tot_rows = (r0 + r1 + r2 + r3) as u32;
        self.launch(
            self.fns.bq_gemv_multi4_b8,
            tot_rows.div_ceil(16),
            (b as u32).div_ceil(8),
            256,
            &mut args,
        )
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

    fn run_hc_norm(
        &self,
        hc: &HyperConnGpu,
        branch: CUdeviceptr,
        inj: CUdeviceptr,
    ) -> Result<(), String> {
        let mut st = self.d_hc.ptr;
        let mut br = branch;
        let mut ij = inj;
        let mut gm = hc.hc_norm.ptr;
        let mut dst = self.d_hc_norm.ptr;
        let mut zc = self.zero_centered;
        let mut args: [*mut c_void; 6] = [
            (&mut st as *mut CUdeviceptr).cast(),
            (&mut br as *mut CUdeviceptr).cast(),
            (&mut ij as *mut CUdeviceptr).cast(),
            (&mut gm as *mut CUdeviceptr).cast(),
            (&mut dst as *mut CUdeviceptr).cast(),
            (&mut zc as *mut i32).cast(),
        ];
        self.launch(self.fns.hc_norm4, 4, 1, 256, &mut args)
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
        self.launch(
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
        let (xq_pre, xsc_pre) = if b > 1 && md.fmt != dense_quant::Q4DenseFmt::Fp8 {
            let pf = self.pf_scratch.as_ref().ok_or("missing pf_scratch")?;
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
        };
        let gy = (b as u32).div_ceil(8);
        {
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
                (Q4_D / 8) as u32,
                gy,
                256,
                &mut a_up,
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
            let key = &ple.shard_keys[shard_idx];
            let tv = self
                .sharded
                .get(key)
                .ok_or_else(|| format!("missing {key}"))?;
            if tv.dtype == "F8_E4M3" {
                let row_u8 = &tv.data[row_idx * 128..(row_idx + 1) * 128];
                for j in 0..128 {
                    emb_f32[h * 128 + j] = ple.fp8_lut[row_u8[j] as usize];
                }
            } else {
                let row_u16 = &tv.as_u16_slice()[row_idx * 128..(row_idx + 1) * 128];
                for j in 0..128 {
                    emb_f32[h * 128 + j] = f32::from_bits((row_u16[j] as u32) << 16);
                }
            }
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
        if self.logits_dirty.get() {
            self.gemv_dense(
                &self.lm_head,
                self.d_last_logits_x.ptr,
                self.d_logits.ptr,
                Q4_VOCAB as i32,
                Q4_D as i32,
                0,
            )?;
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
}

/// Exact OCP FP8 E4M3fn (`1` sign, `4` exp bias=7, `3` mantissa, `0x7F`/`0xFF` NaN -> `0.0`) decode.
#[inline]
pub(super) fn fp8_e4m3_to_f32(b: u8) -> f32 {
    let sign = (b >> 7) as u32;
    let exp = ((b >> 3) & 0xF) as i32;
    let mant = (b & 0x7) as u32;
    if exp == 15 && mant == 7 {
        return 0.0;
    }
    let val = if exp == 0 {
        (mant as f32) * (1.0f32 / 512.0f32)
    } else {
        let f32_exp = ((exp - 7 + 127) as u32) << 23;
        let f32_mant = mant << 20;
        f32::from_bits(f32_exp | f32_mant)
    };
    if sign != 0 {
        -val
    } else {
        val
    }
}

pub(crate) fn check_gemv_bq_prequant_invariant(
    b: i32,
    fmt: i32,
    xq_pre: CUdeviceptr,
    xsc_pre: CUdeviceptr,
) -> Result<(), String> {
    if b > 1 && fmt != 3 && (xq_pre == 0 || xsc_pre == 0) {
        return Err(format!(
            "gemv_bq_launch invariant violated: b={b} > 1 with fmt={fmt} requires pre-quantized xq_pre/xsc_pre"
        ));
    }
    Ok(())
}
