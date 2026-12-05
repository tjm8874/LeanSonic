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
    check_cu, compile_cuda_to_ptx_nvrtc, CUdeviceptr, CUfunction, CUmodule, CapturedGraphExec,
    CudaContextHandle, DeviceBuf, PinnedHostBuf,
};
use crate::flist_quant::build_flist_gauss_i8_lut;
use crate::safetensors::ShardedSafeTensors;
use crate::vram_admission::{self, AdmissionResult, KvMode, ModelFootprint, VramBudgetLedger};

#[path = "qwen4_mtp.rs"]
mod mtp;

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

const CUDA_QWEN4_SRC: &str = include_str!("../../../kernels/qwen4_sm120.cu");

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

enum TierBuf {
    Vram(DeviceBuf),
    HostPinned(PinnedHostBuf),
}

impl TierBuf {
    fn dev_ptr(&self) -> CUdeviceptr {
        match self {
            Self::Vram(b) => b.ptr,
            Self::HostPinned(b) => b.dev_ptr,
        }
    }
}

enum DenseWeight {
    Bf16(DeviceBuf),
    Q8 { data: DeviceBuf, scales: DeviceBuf },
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
    pf_moe_reduce8_shared: CUfunction,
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
    mask_logits_allow_bitset: CUfunction,
}

unsafe impl Send for Q4Kernels {}
unsafe impl Send for Qwen4GpuEngine {}

impl Q4Kernels {
    fn compile(ctx: &Arc<CudaContextHandle>) -> Result<Self, String> {
        let img = compile_cuda_to_ptx_nvrtc(CUDA_QWEN4_SRC, "compute_120")?;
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
            pf_moe_reduce8_shared: load("q4_pf_moe_reduce8_shared")?,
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
            pf_moe_nvfp4_up_grouped: load("q4_pf_moe_nvfp4_up_grouped")?,
            pf_moe_nvfp4_down_grouped: load("q4_pf_moe_nvfp4_down_grouped")?,
            pf_f32_to_bf16_vec: load("q4_pf_f32_to_bf16_vec")?,
            pf_bf16_gemm_tc_128: load("q4_pf_bf16_gemm_tc_128")?,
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
            mask_logits_allow_bitset: load("q4_mask_logits_allow_bitset")?,
        })
    }
}

struct HyperConnGpu {
    hc_norm: DeviceBuf,           // BF16 [8192]
    mix_down: DeviceBuf,          // BF16 [256, 8192]
    mix_up: DeviceBuf,            // BF16 [8192, 256]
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
    tok_ids: DeviceBuf,       // I32 [B]
    hc: DeviceBuf,            // F32 [B, 8192]
    hc_norm: DeviceBuf,       // F32 [B, 8192]
    hc_low: DeviceBuf,        // F32 [B, 256]
    hc_up: DeviceBuf,         // F32 [B, 8192]
    hc_inj: DeviceBuf,        // F32 [B, 4]
    hc_inj_tmp: DeviceBuf,    // F32 [B, 4]
    x: DeviceBuf,             // F32 [B, 2048]
    x_bf16: DeviceBuf,        // BF16 [B, 8192] / E4M3 [B*8, 512] staging for TC GEMM & MoE
    branch: DeviceBuf,        // F32 [B, 2048]
    ple_emb: DeviceBuf,       // F32 [B, 2048]
    ple_key: DeviceBuf,       // F32 [B, 8192]
    ple_val: DeviceBuf,       // F32 [B, 2048]
    qkv: DeviceBuf,           // F32 [B, 8192]
    qkv_norm: DeviceBuf,      // F32 [B, 8192]
    z: DeviceBuf,             // F32 [B, 4096]
    a: DeviceBuf,             // F32 [B, 32]
    b: DeviceBuf,             // F32 [B, 32]
    attn_raw: DeviceBuf,      // F32 [B, 4096]
    attn_out: DeviceBuf,      // F32 [B, 4096]
    q_rot: DeviceBuf,         // F32 [B, 4096]
    q_gate: DeviceBuf,        // F32 [B, 4096]
    k_tmp: DeviceBuf,         // F32 [B, 512]
    v_tmp: DeviceBuf,         // F32 [B, 512]
    router_logits: DeviceBuf, // F32 [B, 256]
    top8_ids: DeviceBuf,      // I32 [B, 8]
    top8_w: DeviceBuf,        // F32 [B, 8]
    exp_offsets: DeviceBuf,   // I32 [257]
    exp_tok_idx: DeviceBuf,   // I32 [B * 8]
    exp_slot_idx: DeviceBuf,  // I32 [B * 8]
    moe_mid: DeviceBuf,       // F32 [B, 8, 512]
    moe_down_out: DeviceBuf,  // F32 [B, 8, 2048] (0-ULP deterministic reduce buffer)
    flist_xq: DeviceBuf,      // I32 [B * 8 * 128] (max(B*512, B*8*128))
    flist_xsc: DeviceBuf,     // F32 [B * 8 * 4]
    sh_g: DeviceBuf,          // F32 [B, 512]
    sh_u: DeviceBuf,          // F32 [B, 512]
    sh_mid: DeviceBuf,        // F32 [B, 512]
    sh_out: DeviceBuf,        // F32 [B, 2048]
    sh_gate: DeviceBuf,       // F32 [B]
    h_ple_emb: PinnedHostBuf, // Pinned F32 [B, 2048] for zero-fault async PLE HtoD!
    x_bf16_src: core::cell::Cell<CUdeviceptr>,
    x_q8_src: core::cell::Cell<CUdeviceptr>,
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
            exp_offsets: DeviceBuf::alloc_zeroed(
                ctx,
                (Q4_EXP + 2 + (b * Q4_TOP_K).div_ceil(64) + Q4_EXP + 16) * 4,
            )?,
            exp_tok_idx: DeviceBuf::alloc_zeroed(ctx, b * Q4_TOP_K * 4)?,
            exp_slot_idx: DeviceBuf::alloc_zeroed(ctx, b * Q4_TOP_K * 4)?,
            moe_mid: DeviceBuf::alloc_zeroed(ctx, b * Q4_TOP_K * Q4_MOE_FF * 4)?,
            moe_down_out: DeviceBuf::alloc_zeroed(ctx, b * Q4_TOP_K * Q4_D * 4)?,
            flist_xq: DeviceBuf::alloc_zeroed(ctx, b * Q4_TOP_K * 128 * 4)?,
            flist_xsc: DeviceBuf::alloc_zeroed(ctx, b * Q4_TOP_K * 4 * 4)?,
            sh_g: DeviceBuf::alloc_zeroed(ctx, b * Q4_MOE_FF * 4)?,
            sh_u: DeviceBuf::alloc_zeroed(ctx, b * Q4_MOE_FF * 4)?,
            sh_mid: DeviceBuf::alloc_zeroed(ctx, b * Q4_MOE_FF * 4)?,
            sh_out: DeviceBuf::alloc_zeroed(ctx, b * Q4_D * 4)?,
            sh_gate: DeviceBuf::alloc_zeroed(ctx, b * 4)?,
            h_ple_emb: PinnedHostBuf::alloc_zeroed(ctx, b * Q4_D * 4)?,
            x_bf16_src: core::cell::Cell::new(0),
            x_q8_src: core::cell::Cell::new(0),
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
    d_hc_up: DeviceBuf,         // F32 [8192]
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
    pub forbid_thinking: bool,
    ple_prev1: i64,
    ple_prev2: i64,
}

fn load_bf16_vram(
    ctx: &Arc<CudaContextHandle>,
    st: &ShardedSafeTensors,
    name: &str,
) -> Result<DeviceBuf, String> {
    let tv = st
        .get(name)
        .ok_or_else(|| format!("missing tensor {name}"))?;
    DeviceBuf::from_host_bytes(ctx, tv.data)
}

fn load_dense(
    ctx: &Arc<CudaContextHandle>,
    st: &ShardedSafeTensors,
    name: &str,
    use_q8: bool,
) -> Result<DenseWeight, String> {
    let tv = st
        .get(name)
        .ok_or_else(|| format!("missing tensor {name}"))?;
    if !use_q8 {
        return Ok(DenseWeight::Bf16(DeviceBuf::from_host_bytes(ctx, tv.data)?));
    }
    let rows = tv.shape[0];
    let cols = tv.shape[1];
    let u16s = tv.as_u16_slice();
    let mut i8_buf = vec![0u8; rows * cols];
    let mut scales = vec![0.0f32; rows];
    for r in 0..rows {
        let row = &u16s[r * cols..(r + 1) * cols];
        let mut amax = 0.0f32;
        for &u in row {
            let v = f32::from_bits((u as u32) << 16).abs();
            if v > amax {
                amax = v;
            }
        }
        let sc = if amax > 1e-12 { amax / 127.0 } else { 1.0 };
        let inv = if amax > 1e-12 { 127.0 / amax } else { 0.0 };
        scales[r] = sc;
        let dst = &mut i8_buf[r * cols..(r + 1) * cols];
        for (j, &u) in row.iter().enumerate() {
            let v = f32::from_bits((u as u32) << 16);
            dst[j] = (v * inv).round().clamp(-127.0, 127.0) as i8 as u8;
        }
    }
    let data = DeviceBuf::from_host_bytes(ctx, &i8_buf)?;
    let sc_bytes = unsafe { core::slice::from_raw_parts(scales.as_ptr().cast(), scales.len() * 4) };
    let scales_dev = DeviceBuf::from_host_bytes(ctx, sc_bytes)?;
    Ok(DenseWeight::Q8 {
        data,
        scales: scales_dev,
    })
}

fn load_tier_buf(
    ctx: &Arc<CudaContextHandle>,
    bytes: &[u8],
    use_vram: bool,
) -> Result<TierBuf, String> {
    if use_vram {
        Ok(TierBuf::Vram(DeviceBuf::from_host_bytes(ctx, bytes)?))
    } else {
        let pb = PinnedHostBuf::alloc_zeroed(ctx, bytes.len())?;
        unsafe {
            core::ptr::copy_nonoverlapping(bytes.as_ptr(), pb.host_ptr, bytes.len());
        }
        Ok(TierBuf::HostPinned(pb))
    }
}

fn load_hc(
    ctx: &Arc<CudaContextHandle>,
    st: &ShardedSafeTensors,
    prefix: &str,
    with_inj: bool,
) -> Result<HyperConnGpu, String> {
    Ok(HyperConnGpu {
        hc_norm: load_bf16_vram(ctx, st, &format!("{prefix}.hc_norm.weight"))?,
        mix_down: load_bf16_vram(ctx, st, &format!("{prefix}.input_mix_weight_down.weight"))?,
        mix_up: load_bf16_vram(ctx, st, &format!("{prefix}.input_mix_weight_up.weight"))?,
        block_inj: if with_inj {
            Some(load_bf16_vram(
                ctx,
                st,
                &format!("{prefix}.block_inject_weight.weight"),
            )?)
        } else {
            None
        },
    })
}

impl Qwen4GpuEngine {
    pub fn load_from_dir(dir: impl AsRef<Path>, max_ctx: usize) -> Result<Self, String> {
        Self::load_from_dir_with_options(dir, max_ctx, None)
    }

    pub(crate) fn load_from_dir_with_options(
        dir: impl AsRef<Path>,
        max_ctx: usize,
        force_q8_dense: Option<bool>,
    ) -> Result<Self, String> {
        let dir = dir.as_ref();
        let t0 = Instant::now();
        let ctx = CudaContextHandle::init(0)?;
        let fns = Q4Kernels::compile(&ctx)?;
        let sharded = ShardedSafeTensors::open_dir(dir)
            .map_err(|e| format!("open_dir {}: {e}", dir.display()))?;

        let kv_int8 = std::env::var("LEANSONIC_KV")
            .map(|v| v.eq_ignore_ascii_case("int8") || v.eq_ignore_ascii_case("fp8"))
            .unwrap_or(false);

        let probe_tv = sharded
            .get("model.language_model.layers.0.attn_hyper_connection.hc_norm.weight")
            .ok_or("missing L0 hc_norm.weight")?;
        let probe_u16 = probe_tv.as_u16_slice();
        let mean_probe: f32 = probe_u16
            .iter()
            .map(|&u| f32::from_bits((u as u32) << 16))
            .sum::<f32>()
            / (probe_u16.len().max(1) as f32);
        let zero_centered = if mean_probe < 0.5 { 1 } else { 0 };

        let is_flist = sharded
            .get("language_model.model.layers.0.mlp.switch_mlp.w13_weight.flist_v1.codes")
            .is_some();
        let is_nvfp4 = !is_flist
            && sharded
                .get("model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_2")
                .is_some();
        let is_fp8 = !is_flist
            && !is_nvfp4
            && sharded
                .get("model.language_model.layers.0.mlp.experts.0.gate_proj.weight")
                .is_some();
        let is_flist_3bpw = is_flist
            && sharded
                .get("language_model.model.layers.0.mlp.switch_mlp.w13_weight.flist_v1.codes")
                .is_some_and(|tv| tv.data.len() < 250_000_000);
        // Auto-enable Q8 dense weights (`-2.14 GiB` VRAM, 2x faster INT8 dp4a/TC dense!) on 16 GB GPUs
        // AND for the `3.0 bpw` FLIST tier (`11.6 GiB` MoE + `2.35 GiB` Q8 dense = `13.95 GiB` base VRAM).
        let (_, total_vram_start) = ctx.mem_info()?;
        let use_q8_dense = force_q8_dense.unwrap_or(
            is_flist && (is_flist_3bpw || total_vram_start <= 20 * (1024 * 1024 * 1024)),
        );

        // Place embed_tokens (~970 MiB) in HostPinned to preserve VRAM for KV & MoE.
        let embed_tv = sharded
            .get("model.language_model.embed_tokens.weight")
            .ok_or("missing embed_tokens.weight")?;
        let embed_tokens = load_tier_buf(&ctx, embed_tv.data, false)?;

        let final_hc = load_hc(
            &ctx,
            &sharded,
            "model.language_model.hyper_connection_mixer",
            false,
        )?;
        let lm_head = load_dense(&ctx, &sharded, "lm_head.weight", use_q8_dense)?;

        let inv_f: Vec<f32> = (0..32)
            .map(|i| 10_000_000.0_f64.powf(-(2.0 * (i as f64)) / 64.0) as f32)
            .collect();
        let inv_freq32 = DeviceBuf::from_host_bytes(&ctx, unsafe {
            core::slice::from_raw_parts(inv_f.as_ptr().cast(), inv_f.len() * 4)
        })?;
        let lut_i8 = build_flist_gauss_i8_lut();
        let flist_lut = DeviceBuf::from_host_bytes(&ctx, unsafe {
            core::slice::from_raw_parts(lut_i8.as_ptr().cast(), 256)
        })?;

        // Estimate per-layer MoE size from L0 and run Lean 4 VramAdmission!
        let l0_moe_bytes = if is_flist {
            let p = "language_model.model.layers.0.mlp.switch_mlp";
            sharded
                .get(&format!("{p}.w13_weight.flist_v1.codes"))
                .map(|v| v.data.len())
                .unwrap_or(0)
                + sharded
                    .get(&format!("{p}.w13_weight.flist_v1.shifts"))
                    .map(|v| v.data.len())
                    .unwrap_or(0)
                + sharded
                    .get(&format!("{p}.w13_weight.flist_v1.scales"))
                    .map(|v| v.data.len())
                    .unwrap_or(0)
                + sharded
                    .get(&format!("{p}.w2_weight.flist_v1.codes"))
                    .map(|v| v.data.len())
                    .unwrap_or(0)
                + sharded
                    .get(&format!("{p}.w2_weight.flist_v1.shifts"))
                    .map(|v| v.data.len())
                    .unwrap_or(0)
                + sharded
                    .get(&format!("{p}.w2_weight.flist_v1.scales"))
                    .map(|v| v.data.len())
                    .unwrap_or(0)
        } else if is_nvfp4 {
            // 256 experts x (1024x1024 + 2048x256) U8 E2M1x2 + (1024x128 + 2048x32) U8 E4M3 + F32 sc2
            Q4_EXP * (2 * Q4_MOE_FF * (Q4_D / 2) + Q4_D * (Q4_MOE_FF / 2))
                + Q4_EXP * (2 * Q4_MOE_FF * (Q4_D / 16) + Q4_D * (Q4_MOE_FF / 16))
                + Q4_EXP * 3 * 4
        } else if is_fp8 {
            // 256 experts x (1024x2048 + 2048x512) U8 E4M3 + F32 128x128 block scales
            Q4_EXP * (2 * Q4_MOE_FF * Q4_D + Q4_D * Q4_MOE_FF) + Q4_EXP * (8 * 16 + 16 * 4) * 4
        } else {
            let p = "model.language_model.layers.0.mlp.experts";
            sharded
                .get(&format!("{p}.gate_up_proj"))
                .map(|v| v.data.len())
                .unwrap_or(0)
                + sharded
                    .get(&format!("{p}.down_proj"))
                    .map(|v| v.data.len())
                    .unwrap_or(0)
        };

        // Load non-MoE layer weights + KV caches first so `free_vram` reflects exact remaining VRAM.
        let mut attn_hcs = Vec::with_capacity(Q4_LAYERS);
        let mut mlp_hcs = Vec::with_capacity(Q4_LAYERS);
        let mut ples = Vec::with_capacity(Q4_LAYERS);
        let mut attns = Vec::with_capacity(Q4_LAYERS);
        let mut routers = Vec::with_capacity(Q4_LAYERS);
        let mut sh_gs = Vec::with_capacity(Q4_LAYERS);
        let mut sh_us = Vec::with_capacity(Q4_LAYERS);
        let mut sh_ds = Vec::with_capacity(Q4_LAYERS);
        let mut sh_gates = Vec::with_capacity(Q4_LAYERS);

        for l in 0..Q4_LAYERS {
            let lp = format!("model.language_model.layers.{l}");
            attn_hcs.push(load_hc(
                &ctx,
                &sharded,
                &format!("{lp}.attn_hyper_connection"),
                true,
            )?);
            mlp_hcs.push(load_hc(
                &ctx,
                &sharded,
                &format!("{lp}.mlp_hyper_connection"),
                true,
            )?);

            if l == 1 {
                let pp = format!("{lp}.ple");
                let mult_v = sharded
                    .require(
                        &format!("{pp}.ple_embedding.layer_multipliers"),
                        "I64",
                        &[3],
                    )
                    .to_i64_vec();
                let sizes_v = sharded
                    .require(
                        &format!("{pp}.ple_embedding.ngram_heads_vocab_sizes"),
                        "I64",
                        &[16],
                    )
                    .to_i64_vec();
                let offs_v = sharded
                    .require(
                        &format!("{pp}.ple_embedding.ngram_heads_offsets"),
                        "I64",
                        &[16],
                    )
                    .to_i64_vec();
                let mut multipliers = [0i64; 3];
                let mut head_sizes = [0i64; 16];
                let mut head_offsets = [0i64; 16];
                multipliers.copy_from_slice(&mult_v);
                head_sizes.copy_from_slice(&sizes_v);
                head_offsets.copy_from_slice(&offs_v);
                let ngram_scale = sharded
                    .get(&format!("{pp}.ple_embedding.ngram_embedding.weight_scale"))
                    .map(|tv| match tv.dtype {
                        "BF16" => {
                            let bits = u16::from_le_bytes([tv.data[0], tv.data[1]]);
                            f32::from_bits((bits as u32) << 16)
                        }
                        "F32" => {
                            f32::from_le_bytes([tv.data[0], tv.data[1], tv.data[2], tv.data[3]])
                        }
                        _ => 1.0f32,
                    })
                    .unwrap_or(1.0f32);
                let shard_keys: Vec<String> = (0..Q4_PLE_SHARDS)
                    .map(|s| {
                        format!(
                            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{s}.weight"
                        )
                    })
                    .collect();
                let mut fp8_lut = [0.0f32; 256];
                for (b, slot) in fp8_lut.iter_mut().enumerate() {
                    *slot = fp8_e4m3_to_f32(b as u8) * ngram_scale;
                }
                ples.push(Some(PleGpu {
                    key_proj: load_bf16_vram(&ctx, &sharded, &format!("{pp}.key_proj.weight"))?,
                    value_proj: load_bf16_vram(&ctx, &sharded, &format!("{pp}.value_proj.weight"))?,
                    norm_key: load_bf16_vram(&ctx, &sharded, &format!("{pp}.norm_key.weight"))?,
                    norm_query: load_bf16_vram(&ctx, &sharded, &format!("{pp}.norm_query.weight"))?,
                    norm_conv: load_bf16_vram(&ctx, &sharded, &format!("{pp}.norm_conv.weight"))?,
                    conv_w: load_bf16_vram(&ctx, &sharded, &format!("{pp}.conv1d.weight"))?,
                    conv_hist4: DeviceBuf::alloc_zeroed(&ctx, 4 * Q4_HC_D * 4)?,
                    multipliers,
                    head_sizes,
                    head_offsets,
                    shard_keys,
                    fp8_lut,
                }));
            } else {
                ples.push(None);
            }

            if l % 4 != 3 {
                let ap = format!("{lp}.linear_attn");
                attns.push(AttnLayerGpu::Gdn {
                    in_proj_qkv: load_dense(
                        &ctx,
                        &sharded,
                        &format!("{ap}.in_proj_qkv.weight"),
                        use_q8_dense,
                    )?,
                    in_proj_z: load_dense(
                        &ctx,
                        &sharded,
                        &format!("{ap}.in_proj_z.weight"),
                        use_q8_dense,
                    )?,
                    in_proj_a: load_bf16_vram(&ctx, &sharded, &format!("{ap}.in_proj_a.weight"))?,
                    in_proj_b: load_bf16_vram(&ctx, &sharded, &format!("{ap}.in_proj_b.weight"))?,
                    conv_w: load_bf16_vram(&ctx, &sharded, &format!("{ap}.conv1d.weight"))?,
                    a_log: load_bf16_vram(&ctx, &sharded, &format!("{ap}.A_log"))?,
                    dt_bias: load_bf16_vram(&ctx, &sharded, &format!("{ap}.dt_bias"))?,
                    norm_w: load_bf16_vram(&ctx, &sharded, &format!("{ap}.norm.weight"))?,
                    out_proj: load_dense(
                        &ctx,
                        &sharded,
                        &format!("{ap}.out_proj.weight"),
                        use_q8_dense,
                    )?,
                    conv_state: DeviceBuf::alloc_zeroed(&ctx, 4 * 8192 * 4)?,
                    ssm_state: DeviceBuf::alloc_zeroed(&ctx, 32 * 128 * 128 * 4)?,
                });
            } else {
                let sp = format!("{lp}.self_attn");
                let kv_elem_bytes = if kv_int8 { 1 } else { 2 };
                let kv_bytes = max_ctx * 2 * 256 * kv_elem_bytes;
                let (k_scales, v_scales) = if kv_int8 {
                    (
                        Some(DeviceBuf::alloc_zeroed(&ctx, max_ctx * 2 * 2)?),
                        Some(DeviceBuf::alloc_zeroed(&ctx, max_ctx * 2 * 2)?),
                    )
                } else {
                    (None, None)
                };
                let idx_proj_name = format!("{sp}.indexer.index_qk_proj.weight");
                let (index_qk_proj, idx_q_norm, idx_k_norm) =
                    if sharded.get(&idx_proj_name).is_some() {
                        (
                            Some(load_dense(&ctx, &sharded, &idx_proj_name, use_q8_dense)?),
                            Some(load_bf16_vram(
                                &ctx,
                                &sharded,
                                &format!("{sp}.indexer.q_layernorm.weight"),
                            )?),
                            Some(load_bf16_vram(
                                &ctx,
                                &sharded,
                                &format!("{sp}.indexer.k_layernorm.weight"),
                            )?),
                        )
                    } else {
                        (None, None, None)
                    };
                let max_idx_blocks = (max_ctx >> 2) + 16;
                attns.push(AttnLayerGpu::Qsa {
                    q_proj: load_dense(
                        &ctx,
                        &sharded,
                        &format!("{sp}.q_proj.weight"),
                        use_q8_dense,
                    )?,
                    k_proj: load_dense(
                        &ctx,
                        &sharded,
                        &format!("{sp}.k_proj.weight"),
                        use_q8_dense,
                    )?,
                    v_proj: load_dense(
                        &ctx,
                        &sharded,
                        &format!("{sp}.v_proj.weight"),
                        use_q8_dense,
                    )?,
                    q_norm: load_bf16_vram(&ctx, &sharded, &format!("{sp}.q_norm.weight"))?,
                    k_norm: load_bf16_vram(&ctx, &sharded, &format!("{sp}.k_norm.weight"))?,
                    o_proj: load_dense(
                        &ctx,
                        &sharded,
                        &format!("{sp}.o_proj.weight"),
                        use_q8_dense,
                    )?,
                    k_cache: DeviceBuf::alloc_zeroed(&ctx, kv_bytes)?,
                    v_cache: DeviceBuf::alloc_zeroed(&ctx, kv_bytes)?,
                    k_scales,
                    v_scales,
                    index_qk_proj,
                    idx_q_norm,
                    idx_k_norm,
                    idx_raw_k_ring: DeviceBuf::alloc_zeroed(&ctx, 4 * 128 * 4)?,
                    idx_block_k: DeviceBuf::alloc_zeroed(&ctx, max_idx_blocks * 128 * 2)?,
                });
            }

            routers.push(load_bf16_vram(
                &ctx,
                &sharded,
                &format!("{lp}.mlp.gate.weight"),
            )?);
            sh_gs.push(load_dense(
                &ctx,
                &sharded,
                &format!("{lp}.mlp.shared_expert.gate_proj.weight"),
                use_q8_dense,
            )?);
            sh_us.push(load_dense(
                &ctx,
                &sharded,
                &format!("{lp}.mlp.shared_expert.up_proj.weight"),
                use_q8_dense,
            )?);
            sh_ds.push(load_dense(
                &ctx,
                &sharded,
                &format!("{lp}.mlp.shared_expert.down_proj.weight"),
                use_q8_dense,
            )?);
            sh_gates.push(load_bf16_vram(
                &ctx,
                &sharded,
                &format!("{lp}.mlp.shared_expert_gate.weight"),
            )?);
        }

        // Solve Lean 4 VramAdmission for the 40 MoE expert layers!
        let (free_vram, total_vram) = ctx.mem_info()?;
        let reserve = 768 * 1024 * 1024;
        let fp = ModelFootprint {
            fixed_weights_bytes: 0,
            expert_layers: Q4_LAYERS,
            bytes_per_expert_layer: l0_moe_bytes,
            unembed_bytes: 0,
            cert_head_proxy_bytes: 0,
            kv_bytes_per_token_fp16: 0,
            kv_bytes_per_token_int8: 0,
            basin_kv_bytes_per_seq: 0,
            peak_scratch_bytes: 0,
            reserve_bytes: reserve,
            is_flist,
        };
        let target_resident = match vram_admission::solve_vram_plan(
            free_vram,
            &fp,
            0,
            1,
            if kv_int8 {
                KvMode::DenseInt8
            } else {
                KvMode::DenseFp16
            },
        ) {
            AdmissionResult::Admitted(p) => p.resident_layers,
            AdmissionResult::Rejected { .. } => 0,
        };
        let mut ledger = VramBudgetLedger::new(free_vram.saturating_sub(reserve));

        let mut layers = Vec::with_capacity(Q4_LAYERS);
        let mut resident_layers = 0usize;
        let mut spilled_layers = 0usize;

        for (
            l,
            (
                (
                    (
                        (((((attn_hc, mlp_hc), ple), attn), router_gate), shared_gate_proj),
                        shared_up_proj,
                    ),
                    shared_down_proj,
                ),
                shared_gate,
            ),
        ) in attn_hcs
            .into_iter()
            .zip(mlp_hcs)
            .zip(ples)
            .zip(attns)
            .zip(routers)
            .zip(sh_gs)
            .zip(sh_us)
            .zip(sh_ds)
            .zip(sh_gates)
            .enumerate()
        {
            let use_vram = resident_layers < target_resident
                && ledger.try_reserve("q4_moe_layer", l0_moe_bytes).is_ok();
            if use_vram {
                resident_layers += 1;
            } else {
                spilled_layers += 1;
            }

            let moe = if is_flist {
                let p = format!("language_model.model.layers.{l}.mlp.switch_mlp");
                let req = |suf: &str| -> Result<&[u8], String> {
                    Ok(sharded
                        .get(&format!("{p}.{suf}"))
                        .ok_or_else(|| format!("missing {p}.{suf}"))?
                        .data)
                };
                MoeWeightsGpu::Flist {
                    w13_codes: load_tier_buf(&ctx, req("w13_weight.flist_v1.codes")?, use_vram)?,
                    w13_u8_scales: load_tier_buf(
                        &ctx,
                        req("w13_weight.flist_v1.shifts")?,
                        use_vram,
                    )?,
                    w13_row_scales: load_tier_buf(
                        &ctx,
                        req("w13_weight.flist_v1.scales")?,
                        use_vram,
                    )?,
                    w13_offsets: DeviceBuf::from_host_bytes(
                        &ctx,
                        req("w13_weight.flist_v1.offsets")?,
                    )?,
                    w2_codes: load_tier_buf(&ctx, req("w2_weight.flist_v1.codes")?, use_vram)?,
                    w2_u8_scales: load_tier_buf(&ctx, req("w2_weight.flist_v1.shifts")?, use_vram)?,
                    w2_row_scales: load_tier_buf(
                        &ctx,
                        req("w2_weight.flist_v1.scales")?,
                        use_vram,
                    )?,
                    w2_offsets: DeviceBuf::from_host_bytes(
                        &ctx,
                        req("w2_weight.flist_v1.offsets")?,
                    )?,
                    half_bpws: DeviceBuf::from_host_bytes(
                        &ctx,
                        req("w13_weight.flist_v1.half_bpw")?,
                    )?,
                }
            } else if is_nvfp4 {
                let mut gu_bytes = vec![0u8; Q4_EXP * 2 * Q4_MOE_FF * (Q4_D / 2)];
                let mut gu_sc = vec![0u8; Q4_EXP * 2 * Q4_MOE_FF * (Q4_D / 16)];
                let mut gu_sc2 = vec![0.0f32; Q4_EXP * 2];
                let mut dn_bytes = vec![0u8; Q4_EXP * Q4_D * (Q4_MOE_FF / 2)];
                let mut dn_sc = vec![0u8; Q4_EXP * Q4_D * (Q4_MOE_FF / 16)];
                let mut dn_sc2 = vec![0.0f32; Q4_EXP];
                for e in 0..Q4_EXP {
                    let ep = format!("model.language_model.layers.{l}.mlp.experts.{e}");
                    let g_w = sharded
                        .get(&format!("{ep}.gate_proj.weight"))
                        .ok_or("missing nvfp4 gate_proj")?
                        .data;
                    let u_w = sharded
                        .get(&format!("{ep}.up_proj.weight"))
                        .ok_or("missing nvfp4 up_proj")?
                        .data;
                    let d_w = sharded
                        .get(&format!("{ep}.down_proj.weight"))
                        .ok_or("missing nvfp4 down_proj")?
                        .data;
                    let g_s = sharded
                        .get(&format!("{ep}.gate_proj.weight_scale"))
                        .ok_or("missing nvfp4 gate_sc")?
                        .data;
                    let u_s = sharded
                        .get(&format!("{ep}.up_proj.weight_scale"))
                        .ok_or("missing nvfp4 up_sc")?
                        .data;
                    let d_s = sharded
                        .get(&format!("{ep}.down_proj.weight_scale"))
                        .ok_or("missing nvfp4 down_sc")?
                        .data;
                    let g_s2 = sharded
                        .get(&format!("{ep}.gate_proj.weight_scale_2"))
                        .ok_or("missing nvfp4 gate_sc2")?
                        .as_f32_slice()[0];
                    let u_s2 = sharded
                        .get(&format!("{ep}.up_proj.weight_scale_2"))
                        .ok_or("missing nvfp4 up_sc2")?
                        .as_f32_slice()[0];
                    let d_s2 = sharded
                        .get(&format!("{ep}.down_proj.weight_scale_2"))
                        .ok_or("missing nvfp4 down_sc2")?
                        .as_f32_slice()[0];
                    let gu_off = e * 2 * Q4_MOE_FF * (Q4_D / 2);
                    gu_bytes[gu_off..gu_off + Q4_MOE_FF * (Q4_D / 2)].copy_from_slice(g_w);
                    gu_bytes[gu_off + Q4_MOE_FF * (Q4_D / 2)..gu_off + 2 * Q4_MOE_FF * (Q4_D / 2)]
                        .copy_from_slice(u_w);
                    let gsc_off = e * 2 * Q4_MOE_FF * (Q4_D / 16);
                    gu_sc[gsc_off..gsc_off + Q4_MOE_FF * (Q4_D / 16)].copy_from_slice(g_s);
                    gu_sc[gsc_off + Q4_MOE_FF * (Q4_D / 16)..gsc_off + 2 * Q4_MOE_FF * (Q4_D / 16)]
                        .copy_from_slice(u_s);
                    gu_sc2[e * 2] = g_s2;
                    gu_sc2[e * 2 + 1] = u_s2;
                    let dn_off = e * Q4_D * (Q4_MOE_FF / 2);
                    dn_bytes[dn_off..dn_off + Q4_D * (Q4_MOE_FF / 2)].copy_from_slice(d_w);
                    let dsc_off = e * Q4_D * (Q4_MOE_FF / 16);
                    dn_sc[dsc_off..dsc_off + Q4_D * (Q4_MOE_FF / 16)].copy_from_slice(d_s);
                    dn_sc2[e] = d_s2;
                }
                let gu_sc2_b = unsafe {
                    core::slice::from_raw_parts(gu_sc2.as_ptr().cast(), gu_sc2.len() * 4)
                };
                let dn_sc2_b = unsafe {
                    core::slice::from_raw_parts(dn_sc2.as_ptr().cast(), dn_sc2.len() * 4)
                };
                MoeWeightsGpu::Nvfp4 {
                    gate_up: load_tier_buf(&ctx, &gu_bytes, use_vram)?,
                    gate_up_sc: load_tier_buf(&ctx, &gu_sc, use_vram)?,
                    gate_up_sc2: load_tier_buf(&ctx, gu_sc2_b, use_vram)?,
                    down: load_tier_buf(&ctx, &dn_bytes, use_vram)?,
                    down_sc: load_tier_buf(&ctx, &dn_sc, use_vram)?,
                    down_sc2: load_tier_buf(&ctx, dn_sc2_b, use_vram)?,
                }
            } else if is_fp8 {
                let mut gu_bytes = vec![0u8; Q4_EXP * 2 * Q4_MOE_FF * Q4_D];
                let mut gu_sc = vec![0.0f32; Q4_EXP * 8 * 16];
                let mut dn_bytes = vec![0u8; Q4_EXP * Q4_D * Q4_MOE_FF];
                let mut dn_sc = vec![0.0f32; Q4_EXP * 16 * 4];
                for e in 0..Q4_EXP {
                    let ep = format!("model.language_model.layers.{l}.mlp.experts.{e}");
                    let g_w = sharded
                        .get(&format!("{ep}.gate_proj.weight"))
                        .ok_or("missing fp8 gate_proj.weight")?
                        .data;
                    let u_w = sharded
                        .get(&format!("{ep}.up_proj.weight"))
                        .ok_or("missing fp8 up_proj.weight")?
                        .data;
                    let d_w = sharded
                        .get(&format!("{ep}.down_proj.weight"))
                        .ok_or("missing fp8 down_proj.weight")?
                        .data;
                    let g_s = sharded
                        .get(&format!("{ep}.gate_proj.weight_scale_inv"))
                        .ok_or("missing fp8 gate_proj.weight_scale_inv")?
                        .as_f32_slice();
                    let u_s = sharded
                        .get(&format!("{ep}.up_proj.weight_scale_inv"))
                        .ok_or("missing fp8 up_proj.weight_scale_inv")?
                        .as_f32_slice();
                    let d_s = sharded
                        .get(&format!("{ep}.down_proj.weight_scale_inv"))
                        .ok_or("missing fp8 down_proj.weight_scale_inv")?
                        .as_f32_slice();
                    let gu_off = e * 2 * Q4_MOE_FF * Q4_D;
                    gu_bytes[gu_off..gu_off + Q4_MOE_FF * Q4_D].copy_from_slice(g_w);
                    gu_bytes[gu_off + Q4_MOE_FF * Q4_D..gu_off + 2 * Q4_MOE_FF * Q4_D]
                        .copy_from_slice(u_w);
                    let gsc_off = e * 8 * 16;
                    gu_sc[gsc_off..gsc_off + 4 * 16].copy_from_slice(g_s);
                    gu_sc[gsc_off + 4 * 16..gsc_off + 8 * 16].copy_from_slice(u_s);
                    let dn_off = e * Q4_D * Q4_MOE_FF;
                    dn_bytes[dn_off..dn_off + Q4_D * Q4_MOE_FF].copy_from_slice(d_w);
                    let dsc_off = e * 16 * 4;
                    dn_sc[dsc_off..dsc_off + 16 * 4].copy_from_slice(d_s);
                }
                let gu_sc_b =
                    unsafe { core::slice::from_raw_parts(gu_sc.as_ptr().cast(), gu_sc.len() * 4) };
                let dn_sc_b =
                    unsafe { core::slice::from_raw_parts(dn_sc.as_ptr().cast(), dn_sc.len() * 4) };
                MoeWeightsGpu::Fp8 {
                    gate_up: load_tier_buf(&ctx, &gu_bytes, use_vram)?,
                    gate_up_sc: load_tier_buf(&ctx, gu_sc_b, use_vram)?,
                    down: load_tier_buf(&ctx, &dn_bytes, use_vram)?,
                    down_sc: load_tier_buf(&ctx, dn_sc_b, use_vram)?,
                }
            } else {
                let p = format!("model.language_model.layers.{l}.mlp.experts");
                let gu = sharded
                    .get(&format!("{p}.gate_up_proj"))
                    .ok_or("missing gate_up_proj")?
                    .data;
                let dn = sharded
                    .get(&format!("{p}.down_proj"))
                    .ok_or("missing down_proj")?
                    .data;
                MoeWeightsGpu::Bf16 {
                    gate_up: load_tier_buf(&ctx, gu, use_vram)?,
                    down: load_tier_buf(&ctx, dn, use_vram)?,
                }
            };

            layers.push(Q4LayerGpu {
                attn_hc,
                mlp_hc,
                ple,
                attn,
                router_gate,
                shared_gate_proj,
                shared_up_proj,
                shared_down_proj,
                shared_gate,
                moe,
            });
        }

        let (free_after, _) = ctx.mem_info()?;
        let used_gib = (total_vram.saturating_sub(free_after)) as f64 / (1u64 << 30) as f64;
        let tot_gib = total_vram as f64 / (1u64 << 30) as f64;
        let mode_str = if is_flist {
            if use_q8_dense {
                "FLIST-v2+Q8Dense"
            } else {
                "FLIST-v2"
            }
        } else if is_nvfp4 {
            "NVFP4"
        } else if is_fp8 {
            "FP8-Official"
        } else {
            "BF16-Ref"
        };
        eprintln!(
            "[Qwen4GpuEngine] Loaded {} (mode={}, kv={}, max_ctx={}, zero_norm={}) on {} in {:.2}s | VRAM {:.2}/{:.2} GiB | MoE: {}/40 VRAM + {}/40 HostPinned",
            dir.display(),
            mode_str,
            if kv_int8 { "INT8" } else { "FP16" },
            max_ctx,
            zero_centered == 1,
            ctx.device_name,
            t0.elapsed().as_secs_f64(),
            used_gib,
            tot_gib,
            resident_layers,
            spilled_layers,
        );

        let pf_scratch = if ctx
            .mem_info()
            .map(|(free, _)| free >= 4usize * 1024 * 1024 * 1024)
            .unwrap_or(false)
        {
            Some(Q4PrefillScratch::alloc(&ctx)?)
        } else {
            None
        };

        let h_step_meta = PinnedHostBuf::alloc_zeroed(&ctx, 16)?;
        unsafe {
            let meta_u32 = core::slice::from_raw_parts_mut(h_step_meta.host_ptr as *mut u32, 4);
            meta_u32[2] = f32::NEG_INFINITY.to_bits();
        }
        Ok(Self {
            d_hc: DeviceBuf::alloc_zeroed(&ctx, Q4_HC_D * 4)?,
            d_hc_norm: DeviceBuf::alloc_zeroed(&ctx, Q4_HC_D * 4)?,
            d_hc_low: DeviceBuf::alloc_zeroed(&ctx, Q4_HC_LOW * 4)?,
            d_hc_up: DeviceBuf::alloc_zeroed(&ctx, Q4_HC_D * 4)?,
            d_hc_inj: DeviceBuf::alloc_zeroed(&ctx, 4 * 4)?,
            d_x: DeviceBuf::alloc_zeroed(&ctx, Q4_D * 4)?,
            d_branch: DeviceBuf::alloc_zeroed(&ctx, Q4_D * 4)?,
            d_ple_emb: DeviceBuf::alloc_zeroed(&ctx, Q4_D * 4)?,
            d_ple_key: DeviceBuf::alloc_zeroed(&ctx, Q4_HC_D * 4)?,
            d_ple_val: DeviceBuf::alloc_zeroed(&ctx, Q4_D * 4)?,
            d_qkv: DeviceBuf::alloc_zeroed(&ctx, 8192 * 4)?,
            d_z: DeviceBuf::alloc_zeroed(&ctx, 4096 * 4)?,
            d_a: DeviceBuf::alloc_zeroed(&ctx, 32 * 4)?,
            d_b: DeviceBuf::alloc_zeroed(&ctx, 32 * 4)?,
            d_attn_out: DeviceBuf::alloc_zeroed(&ctx, 4096 * 4)?,
            d_q_rot: DeviceBuf::alloc_zeroed(&ctx, 4096 * 4)?,
            d_q_gate: DeviceBuf::alloc_zeroed(&ctx, 4096 * 4)?,
            d_qsa_split_out: DeviceBuf::alloc_zeroed(&ctx, 32 * 16 * 256 * 4)?,
            d_qsa_split_ml: DeviceBuf::alloc_zeroed(&ctx, 32 * 16 * 2 * 4)?,
            d_k_tmp: DeviceBuf::alloc_zeroed(&ctx, 512 * 4)?,
            d_v_tmp: DeviceBuf::alloc_zeroed(&ctx, 512 * 4)?,
            d_idx_proj: DeviceBuf::alloc_zeroed(&ctx, 640 * 4)?,
            d_idx_q: DeviceBuf::alloc_zeroed(&ctx, 4 * 128 * 4)?,
            d_idx_scores: DeviceBuf::alloc_zeroed(&ctx, ((max_ctx >> 2) + 16) * 4)?,
            d_sel_blocks: DeviceBuf::alloc_zeroed(&ctx, 512 * 4)?,
            d_router_logits: DeviceBuf::alloc_zeroed(&ctx, Q4_EXP * 4)?,
            d_top8_ids: DeviceBuf::alloc_zeroed(&ctx, Q4_TOP_K * 4)?,
            d_top8_w: DeviceBuf::alloc_zeroed(&ctx, Q4_TOP_K * 4)?,
            d_moe_mid: DeviceBuf::alloc_zeroed(&ctx, Q4_TOP_K * Q4_MOE_FF * 4)?,
            d_flist_xq: DeviceBuf::alloc_zeroed(&ctx, Q4_TOP_K * 512 * 4)?,
            d_flist_xsc: DeviceBuf::alloc_zeroed(&ctx, Q4_TOP_K * 16 * 4)?,
            d_sh_g: DeviceBuf::alloc_zeroed(&ctx, Q4_MOE_FF * 4)?,
            d_sh_u: DeviceBuf::alloc_zeroed(&ctx, Q4_MOE_FF * 4)?,
            d_sh_mid: DeviceBuf::alloc_zeroed(&ctx, Q4_MOE_FF * 4)?,
            d_sh_out: DeviceBuf::alloc_zeroed(&ctx, Q4_D * 4)?,
            d_sh_gate: DeviceBuf::alloc_zeroed(&ctx, 4)?,
            d_logits: DeviceBuf::alloc_zeroed(&ctx, Q4_VOCAB * 4)?,
            d_argmax: DeviceBuf::alloc_zeroed(&ctx, 4)?,
            d_step_meta: DeviceBuf::alloc_zeroed(&ctx, 8)?,
            h_ple_emb: PinnedHostBuf::alloc_zeroed(&ctx, Q4_D * 4)?,
            h_step_meta,
            decode_graph_logits: None,
            decode_graph_nologits: None,
            graph_capture_failed: false,
            pf_scratch,
            extra_slots: Vec::new(),
            active_slot: 0,
            d_logits_c4: None,
            d_argmax_c4: None,
            model_dir: dir.to_path_buf(),
            mtp: None,
            dflash2: None,
            verify_snap: None,
            d_allow_bitset: None,
            allow_bitset_active: false,
            ctx,
            fns,
            sharded,
            embed_tokens,
            final_hc,
            lm_head,
            inv_freq32,
            flist_lut,
            layers,
            zero_centered,
            kv_int8,
            max_ctx,
            pos: 0,
            resident_layers,
            spilled_layers,
            is_flist,
            forbid_thinking: false,
            ple_prev1: Q4_PLE_EOS_ID,
            ple_prev2: Q4_PLE_EOS_ID,
        })
    }

    pub fn reset(&mut self) -> Result<(), String> {
        self.ctx.bind_current()?;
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
                for g in &mut snap.verify_graphs {
                    *g = None;
                }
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
                for g in &mut snap.verify_graphs {
                    *g = None;
                }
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
                for g in &mut snap.verify_graphs {
                    *g = None;
                }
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
    fn launch(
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
    fn launch_3d(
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

    fn gemv(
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

    fn run_hc_mix(&self, hc: &HyperConnGpu) -> Result<(), String> {
        if let Some(inj_w) = &hc.block_inj {
            // Fused mix_down[256] + block_inj[4] in 1 launch (Issue #491 Insight A, -80 launches/tok)
            self.gemv_small_pair(
                hc.mix_down.ptr,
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
                hc.mix_down.ptr,
                self.d_hc_norm.ptr,
                self.d_hc_low.ptr,
                Q4_HC_LOW as i32,
                Q4_HC_D as i32,
                1,
            )?;
        }
        self.gemv(
            hc.mix_up.ptr,
            self.d_hc_low.ptr,
            self.d_hc_up.ptr,
            Q4_HC_D as i32,
            Q4_HC_LOW as i32,
            2,
        )?;
        let mut hn = self.d_hc_norm.ptr;
        let mut up = self.d_hc_up.ptr;
        let mut out = self.d_x.ptr;
        let mut args: [*mut c_void; 3] = [
            (&mut hn as *mut CUdeviceptr).cast(),
            (&mut up as *mut CUdeviceptr).cast(),
            (&mut out as *mut CUdeviceptr).cast(),
        ];
        self.launch(self.fns.hc_mix4, (Q4_D / 256) as u32, 1, 256, &mut args)
    }

    fn upload_ple_embedding(&mut self, tok: u32) -> Result<(), String> {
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

    /// Record all device kernels for one forward step (reading `[tok_id, pos]` from `d_step_meta`).
    /// Safe for both direct execution and `CapturedGraphExec::capture`.
    fn record_forward_token(&self, compute_logits: bool) -> Result<(), String> {
        let mut meta = self.d_step_meta.ptr;

        // 1. Embed -> hc[4, 2048]
        {
            let mut emb = self.embed_tokens.dev_ptr();
            let mut out = self.d_hc.ptr;
            let mut args: [*mut c_void; 3] = [
                (&mut emb as *mut CUdeviceptr).cast(),
                (&mut meta as *mut CUdeviceptr).cast(),
                (&mut out as *mut CUdeviceptr).cast(),
            ];
            self.launch(self.fns.embed_hc4, (Q4_D / 256) as u32, 1, 256, &mut args)?;
        }

        let mut has_prev_branch = false;

        for l in 0..Q4_LAYERS {
            // Attention HC norm (folding previous layer's MoE branch if l > 0)
            let br_ptr = if has_prev_branch {
                self.d_branch.ptr
            } else {
                0
            };
            let ij_ptr = if has_prev_branch {
                self.d_hc_inj.ptr
            } else {
                0
            };
            self.run_hc_norm(&self.layers[l].attn_hc, br_ptr, ij_ptr)?;
            self.run_hc_mix(&self.layers[l].attn_hc)?;
            if let Some(df2) = &self.dflash2 {
                df2.maybe_record_layer_tap(
                    l,
                    false,
                    self.d_hc.ptr,
                    self.d_hc_norm.ptr,
                    self.d_x.ptr,
                    0,
                    1,
                )?;
            }

            // Layer 1 PLE/Engram injection right before attention
            if let Some(ple) = &self.layers[l].ple {
                self.gemv(
                    ple.key_proj.ptr,
                    self.d_ple_emb.ptr,
                    self.d_ple_key.ptr,
                    Q4_HC_D as i32,
                    Q4_D as i32,
                    0,
                )?;
                self.gemv(
                    ple.value_proj.ptr,
                    self.d_ple_emb.ptr,
                    self.d_ple_val.ptr,
                    Q4_D as i32,
                    Q4_D as i32,
                    0,
                )?;
                let mut hc = self.d_hc.ptr;
                let mut kr = self.d_ple_key.ptr;
                let mut vr = self.d_ple_val.ptr;
                let mut nk = ple.norm_key.ptr;
                let mut nq = ple.norm_query.ptr;
                let mut nc = ple.norm_conv.ptr;
                let mut cw = ple.conv_w.ptr;
                let mut ch = ple.conv_hist4.ptr;
                let mut sm = self.d_step_meta.ptr;
                let mut zc = self.zero_centered;
                let mut args: [*mut c_void; 10] = [
                    (&mut hc as *mut CUdeviceptr).cast(),
                    (&mut kr as *mut CUdeviceptr).cast(),
                    (&mut vr as *mut CUdeviceptr).cast(),
                    (&mut nk as *mut CUdeviceptr).cast(),
                    (&mut nq as *mut CUdeviceptr).cast(),
                    (&mut nc as *mut CUdeviceptr).cast(),
                    (&mut cw as *mut CUdeviceptr).cast(),
                    (&mut ch as *mut CUdeviceptr).cast(),
                    (&mut sm as *mut CUdeviceptr).cast(),
                    (&mut zc as *mut i32).cast(),
                ];
                self.launch(self.fns.ple_gate_conv, 4, 1, 256, &mut args)?;
            }

            // Attention block (30 GDN + 10 QSA)
            match &self.layers[l].attn {
                AttnLayerGpu::Gdn {
                    in_proj_qkv,
                    in_proj_z,
                    in_proj_a,
                    in_proj_b,
                    conv_w,
                    a_log,
                    dt_bias,
                    norm_w,
                    out_proj,
                    conv_state,
                    ssm_state,
                } => {
                    self.gemv_dense(
                        in_proj_qkv,
                        self.d_x.ptr,
                        self.d_qkv.ptr,
                        8192,
                        Q4_D as i32,
                        0,
                    )?;
                    self.gemv_dense(in_proj_z, self.d_x.ptr, self.d_z.ptr, 4096, Q4_D as i32, 0)?;
                    // Fused in_proj_a[32] + in_proj_b[32] (Issue #491 Insight B, -30 launches/tok)
                    self.gemv_small_pair(
                        in_proj_a.ptr,
                        in_proj_b.ptr,
                        self.d_x.ptr,
                        self.d_a.ptr,
                        self.d_b.ptr,
                        32,
                        32,
                        Q4_D as i32,
                        0,
                        0,
                    )?;
                    let mut qkv = self.d_qkv.ptr;
                    let mut z = self.d_z.ptr;
                    let mut a = self.d_a.ptr;
                    let mut b = self.d_b.ptr;
                    let mut cw = conv_w.ptr;
                    let mut al = a_log.ptr;
                    let mut db = dt_bias.ptr;
                    let mut nw = norm_w.ptr;
                    let mut cs = conv_state.ptr;
                    let mut ss = ssm_state.ptr;
                    let mut out = self.d_attn_out.ptr;
                    let mut sm = self.d_step_meta.ptr;
                    let mut args: [*mut c_void; 12] = [
                        (&mut qkv as *mut CUdeviceptr).cast(),
                        (&mut z as *mut CUdeviceptr).cast(),
                        (&mut a as *mut CUdeviceptr).cast(),
                        (&mut b as *mut CUdeviceptr).cast(),
                        (&mut cw as *mut CUdeviceptr).cast(),
                        (&mut al as *mut CUdeviceptr).cast(),
                        (&mut db as *mut CUdeviceptr).cast(),
                        (&mut nw as *mut CUdeviceptr).cast(),
                        (&mut cs as *mut CUdeviceptr).cast(),
                        (&mut ss as *mut CUdeviceptr).cast(),
                        (&mut out as *mut CUdeviceptr).cast(),
                        (&mut sm as *mut CUdeviceptr).cast(),
                    ];
                    self.launch(self.fns.gdn_decode_step, 32, 1, 256, &mut args)?;
                    self.gemv_dense(
                        out_proj,
                        self.d_attn_out.ptr,
                        self.d_branch.ptr,
                        Q4_D as i32,
                        4096,
                        0,
                    )?;
                }
                AttnLayerGpu::Qsa {
                    q_proj,
                    k_proj,
                    v_proj,
                    q_norm,
                    k_norm,
                    o_proj,
                    k_cache,
                    v_cache,
                    k_scales,
                    v_scales,
                    index_qk_proj,
                    idx_q_norm,
                    idx_k_norm,
                    idx_raw_k_ring,
                    idx_block_k,
                } => {
                    self.gemv_dense(q_proj, self.d_x.ptr, self.d_qkv.ptr, 8192, Q4_D as i32, 0)?;
                    match (k_proj, v_proj) {
                        (DenseWeight::Bf16(kb), DenseWeight::Bf16(vb)) => {
                            self.gemv_small_pair(
                                kb.ptr,
                                vb.ptr,
                                self.d_x.ptr,
                                self.d_k_tmp.ptr,
                                self.d_v_tmp.ptr,
                                512,
                                512,
                                Q4_D as i32,
                                0,
                                0,
                            )?;
                        }
                        _ => {
                            self.gemv_dense(
                                k_proj,
                                self.d_x.ptr,
                                self.d_k_tmp.ptr,
                                512,
                                Q4_D as i32,
                                0,
                            )?;
                            self.gemv_dense(
                                v_proj,
                                self.d_x.ptr,
                                self.d_v_tmp.ptr,
                                512,
                                Q4_D as i32,
                                0,
                            )?;
                        }
                    }
                    let mut qp = self.d_qkv.ptr;
                    let mut kp = self.d_k_tmp.ptr;
                    let mut vp = self.d_v_tmp.ptr;
                    let mut qn = q_norm.ptr;
                    let mut kn = k_norm.ptr;
                    let mut ifr = self.inv_freq32.ptr;
                    let mut qo = self.d_q_rot.ptr;
                    let mut qg = self.d_q_gate.ptr;
                    let mut kc = k_cache.ptr;
                    let mut vc = v_cache.ptr;
                    let mut ks = k_scales.as_ref().map(|b| b.ptr).unwrap_or(0);
                    let mut vs = v_scales.as_ref().map(|b| b.ptr).unwrap_or(0);
                    let mut sm = self.d_step_meta.ptr;
                    let mut ki8 = if self.kv_int8 { 1i32 } else { 0i32 };
                    let mut zc = self.zero_centered;
                    let mut args: [*mut c_void; 15] = [
                        (&mut qp as *mut CUdeviceptr).cast(),
                        (&mut kp as *mut CUdeviceptr).cast(),
                        (&mut vp as *mut CUdeviceptr).cast(),
                        (&mut qn as *mut CUdeviceptr).cast(),
                        (&mut kn as *mut CUdeviceptr).cast(),
                        (&mut ifr as *mut CUdeviceptr).cast(),
                        (&mut qo as *mut CUdeviceptr).cast(),
                        (&mut qg as *mut CUdeviceptr).cast(),
                        (&mut kc as *mut CUdeviceptr).cast(),
                        (&mut vc as *mut CUdeviceptr).cast(),
                        (&mut ks as *mut CUdeviceptr).cast(),
                        (&mut vs as *mut CUdeviceptr).cast(),
                        (&mut sm as *mut CUdeviceptr).cast(),
                        (&mut ki8 as *mut i32).cast(),
                        (&mut zc as *mut i32).cast(),
                    ];
                    self.launch(self.fns.qsa_norm_rope_kv_write, 18, 1, 256, &mut args)?;
                    let mut sel_ptr: CUdeviceptr = 0;
                    if let (Some(idx_proj), Some(iqn), Some(ikn)) =
                        (index_qk_proj, idx_q_norm, idx_k_norm)
                    {
                        self.gemv_dense(
                            idx_proj,
                            self.d_x.ptr,
                            self.d_idx_proj.ptr,
                            640,
                            Q4_D as i32,
                            0,
                        )?;
                        let mut ip = self.d_idx_proj.ptr;
                        let mut qnw = iqn.ptr;
                        let mut knw = ikn.ptr;
                        let mut iqo = self.d_idx_q.ptr;
                        let mut irk = idx_raw_k_ring.ptr;
                        let mut ibk = idx_block_k.ptr;
                        let mut ia: [*mut c_void; 9] = [
                            (&mut ip as *mut CUdeviceptr).cast(),
                            (&mut qnw as *mut CUdeviceptr).cast(),
                            (&mut knw as *mut CUdeviceptr).cast(),
                            (&mut ifr as *mut CUdeviceptr).cast(),
                            (&mut sm as *mut CUdeviceptr).cast(),
                            (&mut zc as *mut i32).cast(),
                            (&mut iqo as *mut CUdeviceptr).cast(),
                            (&mut irk as *mut CUdeviceptr).cast(),
                            (&mut ibk as *mut CUdeviceptr).cast(),
                        ];
                        self.launch(self.fns.qsa_idx_prep_decode, 5, 1, 128, &mut ia)?;
                        let max_blocks = (self.max_ctx >> 2) + 16;
                        let score_ctas = (max_blocks.div_ceil(8)).min(256) as u32;
                        let mut isc = self.d_idx_scores.ptr;
                        let mut sa: [*mut c_void; 4] = [
                            (&mut iqo as *mut CUdeviceptr).cast(),
                            (&mut ibk as *mut CUdeviceptr).cast(),
                            (&mut sm as *mut CUdeviceptr).cast(),
                            (&mut isc as *mut CUdeviceptr).cast(),
                        ];
                        self.launch(
                            self.fns.qsa_score_blocks_decode,
                            score_ctas,
                            1,
                            256,
                            &mut sa,
                        )?;
                        let mut sp_zero = 0i32;
                        let mut mstride = max_blocks as i32;
                        let mut sb = self.d_sel_blocks.ptr;
                        let mut ra: [*mut c_void; 5] = [
                            (&mut isc as *mut CUdeviceptr).cast(),
                            (&mut sm as *mut CUdeviceptr).cast(),
                            (&mut sp_zero as *mut i32).cast(),
                            (&mut mstride as *mut i32).cast(),
                            (&mut sb as *mut CUdeviceptr).cast(),
                        ];
                        self.launch(self.fns.qsa_select_top512_radix, 1, 1, 256, &mut ra)?;
                        sel_ptr = self.d_sel_blocks.ptr;
                    }
                    let mut so = self.d_qsa_split_out.ptr;
                    let mut sml = self.d_qsa_split_ml.ptr;
                    let mut a2: [*mut c_void; 10] = [
                        (&mut qo as *mut CUdeviceptr).cast(),
                        (&mut kc as *mut CUdeviceptr).cast(),
                        (&mut vc as *mut CUdeviceptr).cast(),
                        (&mut ks as *mut CUdeviceptr).cast(),
                        (&mut vs as *mut CUdeviceptr).cast(),
                        (&mut so as *mut CUdeviceptr).cast(),
                        (&mut sml as *mut CUdeviceptr).cast(),
                        (&mut sm as *mut CUdeviceptr).cast(),
                        (&mut ki8 as *mut i32).cast(),
                        (&mut sel_ptr as *mut CUdeviceptr).cast(),
                    ];
                    self.launch(self.fns.qsa_attn_decode, 2, 32, 256, &mut a2)?;
                    let mut out = self.d_attn_out.ptr;
                    let mut a3: [*mut c_void; 4] = [
                        (&mut so as *mut CUdeviceptr).cast(),
                        (&mut sml as *mut CUdeviceptr).cast(),
                        (&mut qg as *mut CUdeviceptr).cast(),
                        (&mut out as *mut CUdeviceptr).cast(),
                    ];
                    self.launch(self.fns.qsa_attn_reduce, 16, 1, 256, &mut a3)?;
                    self.gemv_dense(
                        o_proj,
                        self.d_attn_out.ptr,
                        self.d_branch.ptr,
                        Q4_D as i32,
                        4096,
                        0,
                    )?;
                }
            }

            // MLP HC norm (folding attention branch) + mix
            self.run_hc_norm(&self.layers[l].mlp_hc, self.d_branch.ptr, self.d_hc_inj.ptr)?;
            self.run_hc_mix(&self.layers[l].mlp_hc)?;
            if let Some(df2) = &self.dflash2 {
                df2.maybe_record_layer_tap(
                    l,
                    true,
                    self.d_hc.ptr,
                    self.d_hc_norm.ptr,
                    self.d_x.ptr,
                    0,
                    1,
                )?;
            }

            // Shared expert + Router Top-8 (fused router+shared_gate & gate+up+swiglu, -120 launches/tok)
            let layer = &self.layers[l];
            self.gemv_small_pair(
                layer.router_gate.ptr,
                layer.shared_gate.ptr,
                self.d_x.ptr,
                self.d_router_logits.ptr,
                self.d_sh_gate.ptr,
                Q4_EXP as i32,
                1,
                Q4_D as i32,
                0,
                0,
            )?;
            {
                let mut rl = self.d_router_logits.ptr;
                let mut ids = self.d_top8_ids.ptr;
                let mut ws = self.d_top8_w.ptr;
                let mut args: [*mut c_void; 3] = [
                    (&mut rl as *mut CUdeviceptr).cast(),
                    (&mut ids as *mut CUdeviceptr).cast(),
                    (&mut ws as *mut CUdeviceptr).cast(),
                ];
                self.launch(self.fns.moe_router_top8, 1, 1, 256, &mut args)?;
            }
            match (&layer.shared_gate_proj, &layer.shared_up_proj) {
                (DenseWeight::Bf16(gb), DenseWeight::Bf16(ub)) => {
                    let mut wg = gb.ptr;
                    let mut wu = ub.ptr;
                    let mut x = self.d_x.ptr;
                    let mut o = self.d_sh_mid.ptr;
                    let mut rows = Q4_MOE_FF as i32;
                    let mut cols = Q4_D as i32;
                    let mut args: [*mut c_void; 6] = [
                        (&mut wg as *mut CUdeviceptr).cast(),
                        (&mut wu as *mut CUdeviceptr).cast(),
                        (&mut x as *mut CUdeviceptr).cast(),
                        (&mut o as *mut CUdeviceptr).cast(),
                        (&mut rows as *mut i32).cast(),
                        (&mut cols as *mut i32).cast(),
                    ];
                    self.launch(
                        self.fns.shared_gate_up_swiglu,
                        Q4_MOE_FF as u32,
                        1,
                        256,
                        &mut args,
                    )?;
                }
                _ => {
                    self.gemv_dense(
                        &layer.shared_gate_proj,
                        self.d_x.ptr,
                        self.d_sh_g.ptr,
                        Q4_MOE_FF as i32,
                        Q4_D as i32,
                        0,
                    )?;
                    self.gemv_dense(
                        &layer.shared_up_proj,
                        self.d_x.ptr,
                        self.d_sh_u.ptr,
                        Q4_MOE_FF as i32,
                        Q4_D as i32,
                        0,
                    )?;
                    let mut g = self.d_sh_g.ptr;
                    let mut u = self.d_sh_u.ptr;
                    let mut o = self.d_sh_mid.ptr;
                    let mut args: [*mut c_void; 3] = [
                        (&mut g as *mut CUdeviceptr).cast(),
                        (&mut u as *mut CUdeviceptr).cast(),
                        (&mut o as *mut CUdeviceptr).cast(),
                    ];
                    self.launch(
                        self.fns.shared_swiglu,
                        (Q4_MOE_FF / 256) as u32,
                        1,
                        256,
                        &mut args,
                    )?;
                }
            }
            self.gemv_dense(
                &layer.shared_down_proj,
                self.d_sh_mid.ptr,
                self.d_sh_out.ptr,
                Q4_D as i32,
                Q4_MOE_FF as i32,
                0,
            )?;

            // Top-8 MoE (BF16 or FLIST v2)
            match &layer.moe {
                MoeWeightsGpu::Bf16 { gate_up, down } => {
                    let mut gu = gate_up.dev_ptr();
                    let mut x = self.d_x.ptr;
                    let mut ids = self.d_top8_ids.ptr;
                    let mut mid = self.d_moe_mid.ptr;
                    let mut a1: [*mut c_void; 4] = [
                        (&mut gu as *mut CUdeviceptr).cast(),
                        (&mut x as *mut CUdeviceptr).cast(),
                        (&mut ids as *mut CUdeviceptr).cast(),
                        (&mut mid as *mut CUdeviceptr).cast(),
                    ];
                    self.launch(
                        self.fns.moe_bf16_up_swiglu,
                        (Q4_MOE_FF / 8) as u32,
                        Q4_TOP_K as u32,
                        256,
                        &mut a1,
                    )?;
                    let mut dn = down.dev_ptr();
                    let mut ws = self.d_top8_w.ptr;
                    let mut so = self.d_sh_out.ptr;
                    let mut sg = self.d_sh_gate.ptr;
                    let mut out = self.d_branch.ptr;
                    let mut a2: [*mut c_void; 7] = [
                        (&mut dn as *mut CUdeviceptr).cast(),
                        (&mut mid as *mut CUdeviceptr).cast(),
                        (&mut ids as *mut CUdeviceptr).cast(),
                        (&mut ws as *mut CUdeviceptr).cast(),
                        (&mut so as *mut CUdeviceptr).cast(),
                        (&mut sg as *mut CUdeviceptr).cast(),
                        (&mut out as *mut CUdeviceptr).cast(),
                    ];
                    self.launch(
                        self.fns.moe_bf16_down_reduce,
                        (Q4_D / 8) as u32,
                        1,
                        256,
                        &mut a2,
                    )?;
                }
                MoeWeightsGpu::Fp8 {
                    gate_up,
                    gate_up_sc,
                    down,
                    down_sc,
                } => {
                    let mut gu = gate_up.dev_ptr();
                    let mut gus = gate_up_sc.dev_ptr();
                    let mut x = self.d_x.ptr;
                    let mut ids = self.d_top8_ids.ptr;
                    let mut mid = self.d_moe_mid.ptr;
                    let mut a1: [*mut c_void; 5] = [
                        (&mut gu as *mut CUdeviceptr).cast(),
                        (&mut gus as *mut CUdeviceptr).cast(),
                        (&mut x as *mut CUdeviceptr).cast(),
                        (&mut ids as *mut CUdeviceptr).cast(),
                        (&mut mid as *mut CUdeviceptr).cast(),
                    ];
                    self.launch(
                        self.fns.moe_fp8_up_swiglu,
                        (Q4_MOE_FF / 8) as u32,
                        Q4_TOP_K as u32,
                        256,
                        &mut a1,
                    )?;
                    let mut dn = down.dev_ptr();
                    let mut dns = down_sc.dev_ptr();
                    let mut ws = self.d_top8_w.ptr;
                    let mut so = self.d_sh_out.ptr;
                    let mut sg = self.d_sh_gate.ptr;
                    let mut out = self.d_branch.ptr;
                    let mut a2: [*mut c_void; 8] = [
                        (&mut dn as *mut CUdeviceptr).cast(),
                        (&mut dns as *mut CUdeviceptr).cast(),
                        (&mut mid as *mut CUdeviceptr).cast(),
                        (&mut ids as *mut CUdeviceptr).cast(),
                        (&mut ws as *mut CUdeviceptr).cast(),
                        (&mut so as *mut CUdeviceptr).cast(),
                        (&mut sg as *mut CUdeviceptr).cast(),
                        (&mut out as *mut CUdeviceptr).cast(),
                    ];
                    self.launch(
                        self.fns.moe_fp8_down_reduce,
                        (Q4_D / 8) as u32,
                        1,
                        256,
                        &mut a2,
                    )?;
                }
                MoeWeightsGpu::Nvfp4 {
                    gate_up,
                    gate_up_sc,
                    gate_up_sc2,
                    down,
                    down_sc,
                    down_sc2,
                } => {
                    let mut gu = gate_up.dev_ptr();
                    let mut gus = gate_up_sc.dev_ptr();
                    let mut gus2 = gate_up_sc2.dev_ptr();
                    let mut x = self.d_x.ptr;
                    let mut ids = self.d_top8_ids.ptr;
                    let mut mid = self.d_moe_mid.ptr;
                    let mut a1: [*mut c_void; 6] = [
                        (&mut gu as *mut CUdeviceptr).cast(),
                        (&mut gus as *mut CUdeviceptr).cast(),
                        (&mut gus2 as *mut CUdeviceptr).cast(),
                        (&mut x as *mut CUdeviceptr).cast(),
                        (&mut ids as *mut CUdeviceptr).cast(),
                        (&mut mid as *mut CUdeviceptr).cast(),
                    ];
                    self.launch(
                        self.fns.moe_nvfp4_up_swiglu,
                        (Q4_MOE_FF / 8) as u32,
                        Q4_TOP_K as u32,
                        256,
                        &mut a1,
                    )?;
                    let mut dn = down.dev_ptr();
                    let mut dns = down_sc.dev_ptr();
                    let mut dns2 = down_sc2.dev_ptr();
                    let mut ws = self.d_top8_w.ptr;
                    let mut so = self.d_sh_out.ptr;
                    let mut sg = self.d_sh_gate.ptr;
                    let mut out = self.d_branch.ptr;
                    let mut a2: [*mut c_void; 9] = [
                        (&mut dn as *mut CUdeviceptr).cast(),
                        (&mut dns as *mut CUdeviceptr).cast(),
                        (&mut dns2 as *mut CUdeviceptr).cast(),
                        (&mut mid as *mut CUdeviceptr).cast(),
                        (&mut ids as *mut CUdeviceptr).cast(),
                        (&mut ws as *mut CUdeviceptr).cast(),
                        (&mut so as *mut CUdeviceptr).cast(),
                        (&mut sg as *mut CUdeviceptr).cast(),
                        (&mut out as *mut CUdeviceptr).cast(),
                    ];
                    self.launch(
                        self.fns.moe_nvfp4_down_reduce,
                        (Q4_D / 8) as u32,
                        1,
                        256,
                        &mut a2,
                    )?;
                }
                MoeWeightsGpu::Flist {
                    w13_codes,
                    w13_u8_scales,
                    w13_row_scales,
                    w13_offsets,
                    w2_codes,
                    w2_u8_scales,
                    w2_row_scales,
                    w2_offsets,
                    half_bpws,
                } => {
                    // FWHT-128 quantize x[2048]
                    {
                        let mut x = self.d_x.ptr;
                        let mut xq = self.d_flist_xq.ptr;
                        let mut xsc = self.d_flist_xsc.ptr;
                        let mut cols = Q4_D as i32;
                        let mut aq: [*mut c_void; 4] = [
                            (&mut x as *mut CUdeviceptr).cast(),
                            (&mut xq as *mut CUdeviceptr).cast(),
                            (&mut xsc as *mut CUdeviceptr).cast(),
                            (&mut cols as *mut i32).cast(),
                        ];
                        self.launch(
                            self.fns.flist_quant_act,
                            (Q4_D / 128) as u32,
                            1,
                            32,
                            &mut aq,
                        )?;
                    }
                    // FLIST Up + Gate + SwiGLU
                    {
                        let mut c13 = w13_codes.dev_ptr();
                        let mut u13 = w13_u8_scales.dev_ptr();
                        let mut r13 = w13_row_scales.dev_ptr();
                        let mut o13 = w13_offsets.ptr;
                        let mut hb = half_bpws.ptr;
                        let mut lut = self.flist_lut.ptr;
                        let mut xq = self.d_flist_xq.ptr;
                        let mut xsc = self.d_flist_xsc.ptr;
                        let mut ids = self.d_top8_ids.ptr;
                        let mut mid = self.d_moe_mid.ptr;
                        let mut au: [*mut c_void; 10] = [
                            (&mut c13 as *mut CUdeviceptr).cast(),
                            (&mut u13 as *mut CUdeviceptr).cast(),
                            (&mut r13 as *mut CUdeviceptr).cast(),
                            (&mut o13 as *mut CUdeviceptr).cast(),
                            (&mut hb as *mut CUdeviceptr).cast(),
                            (&mut lut as *mut CUdeviceptr).cast(),
                            (&mut xq as *mut CUdeviceptr).cast(),
                            (&mut xsc as *mut CUdeviceptr).cast(),
                            (&mut ids as *mut CUdeviceptr).cast(),
                            (&mut mid as *mut CUdeviceptr).cast(),
                        ];
                        self.launch(
                            self.fns.moe_flist_up_swiglu,
                            (Q4_MOE_FF / 16) as u32,
                            Q4_TOP_K as u32,
                            256,
                            &mut au,
                        )?;
                    }
                    // FWHT-128 quantize mid[8, 512]
                    {
                        let mut m = self.d_moe_mid.ptr;
                        let mut mq = self.d_flist_xq.ptr;
                        let mut msc = self.d_flist_xsc.ptr;
                        let mut cols = Q4_MOE_FF as i32;
                        let mut aq: [*mut c_void; 4] = [
                            (&mut m as *mut CUdeviceptr).cast(),
                            (&mut mq as *mut CUdeviceptr).cast(),
                            (&mut msc as *mut CUdeviceptr).cast(),
                            (&mut cols as *mut i32).cast(),
                        ];
                        self.launch(
                            self.fns.flist_quant_act,
                            (Q4_MOE_FF / 128) as u32,
                            Q4_TOP_K as u32,
                            32,
                            &mut aq,
                        )?;
                    }
                    // FLIST Down + Reduce + Shared
                    {
                        let mut c2 = w2_codes.dev_ptr();
                        let mut u2 = w2_u8_scales.dev_ptr();
                        let mut r2 = w2_row_scales.dev_ptr();
                        let mut o2 = w2_offsets.ptr;
                        let mut hb = half_bpws.ptr;
                        let mut lut = self.flist_lut.ptr;
                        let mut mq = self.d_flist_xq.ptr;
                        let mut msc = self.d_flist_xsc.ptr;
                        let mut ids = self.d_top8_ids.ptr;
                        let mut ws = self.d_top8_w.ptr;
                        let mut so = self.d_sh_out.ptr;
                        let mut sg = self.d_sh_gate.ptr;
                        let mut out = self.d_branch.ptr;
                        let mut ad: [*mut c_void; 13] = [
                            (&mut c2 as *mut CUdeviceptr).cast(),
                            (&mut u2 as *mut CUdeviceptr).cast(),
                            (&mut r2 as *mut CUdeviceptr).cast(),
                            (&mut o2 as *mut CUdeviceptr).cast(),
                            (&mut hb as *mut CUdeviceptr).cast(),
                            (&mut lut as *mut CUdeviceptr).cast(),
                            (&mut mq as *mut CUdeviceptr).cast(),
                            (&mut msc as *mut CUdeviceptr).cast(),
                            (&mut ids as *mut CUdeviceptr).cast(),
                            (&mut ws as *mut CUdeviceptr).cast(),
                            (&mut so as *mut CUdeviceptr).cast(),
                            (&mut sg as *mut CUdeviceptr).cast(),
                            (&mut out as *mut CUdeviceptr).cast(),
                        ];
                        self.launch(
                            self.fns.moe_flist_down_reduce,
                            (Q4_D / 8) as u32,
                            1,
                            256,
                            &mut ad,
                        )?;
                    }
                }
            }
            has_prev_branch = true;
        }

        // Final HC fold + mix -> d_x[2048]
        self.run_hc_norm(&self.final_hc, self.d_branch.ptr, self.d_hc_inj.ptr)?;
        self.run_hc_mix(&self.final_hc)?;
        if !compute_logits {
            return Ok(());
        }

        // LM head [248320, 2048] -> logits[248320] + argmax
        self.gemv_dense(
            &self.lm_head,
            self.d_x.ptr,
            self.d_logits.ptr,
            Q4_VOCAB as i32,
            Q4_D as i32,
            0,
        )?;
        self.mask_think_open_if_forbidden(self.d_logits.ptr, 1)?;
        {
            let mut lg = self.d_logits.ptr;
            let mut out = self.d_argmax.ptr;
            let mut args: [*mut c_void; 2] = [
                (&mut lg as *mut CUdeviceptr).cast(),
                (&mut out as *mut CUdeviceptr).cast(),
            ];
            self.launch(self.fns.argmax_vocab, 1, 1, 256, &mut args)?;
        }
        Ok(())
    }

    /// Execute one full forward step for `tok` via CUDA Graph replay, returning the greedy next token ID.
    pub fn forward_token(&mut self, tok: u32, compute_logits: bool) -> Result<u32, String> {
        if self.pos >= self.max_ctx {
            return Err(format!(
                "ContextLimitReached: pos {} >= max_ctx {}",
                self.pos, self.max_ctx
            ));
        }
        self.upload_ple_embedding(tok)?;
        unsafe {
            let meta = core::slice::from_raw_parts_mut(self.h_step_meta.host_ptr as *mut i32, 2);
            meta[0] = tok as i32;
            meta[1] = self.pos as i32;
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    self.d_step_meta.ptr,
                    self.h_step_meta.host_ptr.cast(),
                    8,
                    self.ctx.compute_stream,
                ),
                "cuMemcpyHtoDAsync(step_meta)",
            )?;
        }

        let use_graph = self.active_slot == 0 && !self.graph_capture_failed;
        let need_capture = use_graph
            && if compute_logits {
                self.decode_graph_logits.is_none()
            } else {
                self.decode_graph_nologits.is_none()
            };
        if need_capture {
            self.ctx.sync_compute()?;
            match CapturedGraphExec::capture(&self.ctx, |_| {
                self.record_forward_token(compute_logits)
            }) {
                Ok(graph) => {
                    if compute_logits {
                        self.decode_graph_logits = Some(graph);
                    } else {
                        self.decode_graph_nologits = Some(graph);
                    }
                }
                Err(e) => {
                    eprintln!("[Qwen4GpuEngine] CUDA Graph capture disabled ({e})");
                    self.graph_capture_failed = true;
                }
            }
        }
        if compute_logits {
            if use_graph {
                if let Some(graph) = &self.decode_graph_logits {
                    graph.replay()?;
                } else {
                    self.record_forward_token(true)?;
                }
            } else {
                self.record_forward_token(true)?;
            }
        } else if use_graph {
            if let Some(graph) = &self.decode_graph_nologits {
                graph.replay()?;
            } else {
                self.record_forward_token(false)?;
            }
        } else {
            self.record_forward_token(false)?;
        }

        self.pos += 1;
        if let Some(df2) = &mut self.dflash2 {
            df2.commit_taps(1)?;
        }
        if !compute_logits {
            self.ctx.sync_compute()?;
            return Ok(0);
        }

        let mut next_tok = 0i32;
        self.ctx.sync_compute()?;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoH_v2)(
                    (&mut next_tok as *mut i32).cast(),
                    self.d_argmax.ptr,
                    4,
                ),
                "cuMemcpyDtoH(argmax)",
            )?;
        }
        Ok(next_tok as u32)
    }

    #[allow(clippy::too_many_arguments)]
    fn pf_gemm_bf16_ext(
        &self,
        w: CUdeviceptr,
        x: CUdeviceptr,
        y: CUdeviceptr,
        y_bf16: CUdeviceptr,
        m: i32,
        n: i32,
        k: i32,
        post_op: i32,
    ) -> Result<(), String> {
        if n <= 32 && (k & 7) == 0 && y_bf16 == 0 {
            let xb_cached = self
                .pf_scratch
                .as_ref()
                .filter(|pf| {
                    pf.x_bf16_src.get() == x
                        && (m as usize) * (k as usize) * 2 <= pf.x_bf16.byte_len
                })
                .map_or(0, |pf| pf.x_bf16.ptr);
            let mut w = w;
            let mut x = x;
            let mut xb = xb_cached;
            let mut y = y;
            let mut m = m;
            let mut n = n;
            let mut k = k;
            let mut po = post_op;
            let mut args: [*mut c_void; 8] = [
                (&mut w as *mut CUdeviceptr).cast(),
                (&mut x as *mut CUdeviceptr).cast(),
                (&mut xb as *mut CUdeviceptr).cast(),
                (&mut y as *mut CUdeviceptr).cast(),
                (&mut m as *mut i32).cast(),
                (&mut n as *mut i32).cast(),
                (&mut k as *mut i32).cast(),
                (&mut po as *mut i32).cast(),
            ];
            return self.launch(
                self.fns.pf_bf16_small_n,
                n as u32,
                (m as u32).div_ceil(8),
                256,
                &mut args,
            );
        }
        if m >= 1 && (y_bf16 != 0 || m >= 32) && n >= 128 && (n & 127) == 0 && (k & 31) == 0 {
            if let Some(pf) = self.pf_scratch.as_ref() {
                if (m as usize) * (k as usize) * 2 <= pf.x_bf16.byte_len {
                    if pf.x_bf16_src.get() != x {
                        let mut src = x;
                        let mut dst = pf.x_bf16.ptr;
                        let mut n_f4 = ((m as usize) * (k as usize) / 4) as i32;
                        let mut a_cv: [*mut c_void; 3] = [
                            (&mut src as *mut CUdeviceptr).cast(),
                            (&mut dst as *mut CUdeviceptr).cast(),
                            (&mut n_f4 as *mut i32).cast(),
                        ];
                        self.launch(
                            self.fns.pf_f32_to_bf16_vec,
                            (n_f4 as u32).div_ceil(256),
                            1,
                            256,
                            &mut a_cv,
                        )?;
                        pf.x_bf16_src.set(x);
                    }
                    let mut w = w;
                    let mut xb = pf.x_bf16.ptr;
                    let mut y = y;
                    let mut yb = y_bf16;
                    let mut m = m;
                    let mut n = n;
                    let mut k = k;
                    let mut po = post_op;
                    let mut args: [*mut c_void; 8] = [
                        (&mut w as *mut CUdeviceptr).cast(),
                        (&mut xb as *mut CUdeviceptr).cast(),
                        (&mut y as *mut CUdeviceptr).cast(),
                        (&mut yb as *mut CUdeviceptr).cast(),
                        (&mut m as *mut i32).cast(),
                        (&mut n as *mut i32).cast(),
                        (&mut k as *mut i32).cast(),
                        (&mut po as *mut i32).cast(),
                    ];
                    return self.launch(
                        self.fns.pf_bf16_gemm_tc_128,
                        (n as u32) / 128,
                        (m as u32).div_ceil(64),
                        128,
                        &mut args,
                    );
                }
            }
        }
        let mut w = w;
        let mut x = x;
        let mut y = y;
        let mut m = m;
        let mut n = n;
        let mut k = k;
        let mut po = post_op;
        let mut args: [*mut c_void; 7] = [
            (&mut w as *mut CUdeviceptr).cast(),
            (&mut x as *mut CUdeviceptr).cast(),
            (&mut y as *mut CUdeviceptr).cast(),
            (&mut m as *mut i32).cast(),
            (&mut n as *mut i32).cast(),
            (&mut k as *mut i32).cast(),
            (&mut po as *mut i32).cast(),
        ];
        self.launch(
            self.fns.pf_bf16_gemm_tc,
            (n as u32).div_ceil(64),
            (m as u32).div_ceil(64),
            128,
            &mut args,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn pf_gemm_bf16(
        &self,
        w: CUdeviceptr,
        x: CUdeviceptr,
        y: CUdeviceptr,
        m: i32,
        n: i32,
        k: i32,
        post_op: i32,
    ) -> Result<(), String> {
        self.pf_gemm_bf16_ext(w, x, y, 0, m, n, k, post_op)
    }

    #[allow(clippy::too_many_arguments)]
    fn pf_gemm_dense(
        &self,
        w: &DenseWeight,
        x: CUdeviceptr,
        y: CUdeviceptr,
        m: i32,
        n: i32,
        k: i32,
        post_op: i32,
    ) -> Result<(), String> {
        match w {
            DenseWeight::Bf16(buf) => self.pf_gemm_bf16(buf.ptr, x, y, m, n, k, post_op),
            DenseWeight::Q8 { data, scales } => {
                if m >= 32 && n >= 128 && (n & 127) == 0 && (k & 127) == 0 {
                    if let Some(pf) = self.pf_scratch.as_ref() {
                        let need_q = (m as usize) * (k as usize);
                        let need_sc = (m as usize) * ((k as usize) / 128) * 4;
                        if need_q <= pf.flist_xq.byte_len && need_sc <= pf.flist_xsc.byte_len {
                            if pf.x_q8_src.get() != x {
                                let mut xi = x;
                                let mut xq = pf.flist_xq.ptr;
                                let mut xs = pf.flist_xsc.ptr;
                                let mut cols = k;
                                let mut qa: [*mut c_void; 4] = [
                                    (&mut xi as *mut CUdeviceptr).cast(),
                                    (&mut xq as *mut CUdeviceptr).cast(),
                                    (&mut xs as *mut CUdeviceptr).cast(),
                                    (&mut cols as *mut i32).cast(),
                                ];
                                self.launch(
                                    self.fns.pf_q8_quant_act,
                                    (k as u32) / 128,
                                    m as u32,
                                    32,
                                    &mut qa,
                                )?;
                                pf.x_q8_src.set(x);
                            }
                            let mut wd = data.ptr;
                            let mut ws = scales.ptr;
                            let mut xq = pf.flist_xq.ptr;
                            let mut xs = pf.flist_xsc.ptr;
                            let mut y = y;
                            let mut m = m;
                            let mut n = n;
                            let mut k = k;
                            let mut po = post_op;
                            let mut args: [*mut c_void; 9] = [
                                (&mut wd as *mut CUdeviceptr).cast(),
                                (&mut ws as *mut CUdeviceptr).cast(),
                                (&mut xq as *mut CUdeviceptr).cast(),
                                (&mut xs as *mut CUdeviceptr).cast(),
                                (&mut y as *mut CUdeviceptr).cast(),
                                (&mut m as *mut i32).cast(),
                                (&mut n as *mut i32).cast(),
                                (&mut k as *mut i32).cast(),
                                (&mut po as *mut i32).cast(),
                            ];
                            return self.launch(
                                self.fns.pf_q8_gemm_tc_128,
                                (n as u32) / 128,
                                (m as u32).div_ceil(64),
                                128,
                                &mut args,
                            );
                        }
                    }
                }
                let mut wd = data.ptr;
                let mut ws = scales.ptr;
                let mut x = x;
                let mut y = y;
                let mut m = m;
                let mut n = n;
                let mut k = k;
                let mut po = post_op;
                let mut args: [*mut c_void; 8] = [
                    (&mut wd as *mut CUdeviceptr).cast(),
                    (&mut ws as *mut CUdeviceptr).cast(),
                    (&mut x as *mut CUdeviceptr).cast(),
                    (&mut y as *mut CUdeviceptr).cast(),
                    (&mut m as *mut i32).cast(),
                    (&mut n as *mut i32).cast(),
                    (&mut k as *mut i32).cast(),
                    (&mut po as *mut i32).cast(),
                ];
                self.launch(
                    self.fns.pf_q8_gemm_tc,
                    (n as u32).div_ceil(64),
                    (m as u32).div_ceil(64),
                    128,
                    &mut args,
                )
            }
        }
    }

    /// Batched Blackwell Tensor Core Prefill (`B <= 256` chunks) across all 40 layers.
    /// Amortizes dense weights by `B`, keeps GDN `ssm_state` 100% register-resident across `B`,
    /// and groups Official FP8 MoE experts across tokens. Returns greedy next token when
    /// `compute_last_logits == true`.
    pub fn forward_prefill(
        &mut self,
        tokens: &[u32],
        compute_last_logits: bool,
    ) -> Result<u32, String> {
        if tokens.is_empty() {
            return Err("forward_prefill called with empty token slice".to_string());
        }
        if self.pos + tokens.len() > self.max_ctx {
            return Err(format!(
                "ContextLimitReached: pos {} + {} > max_ctx {}",
                self.pos,
                tokens.len(),
                self.max_ctx
            ));
        }
        if tokens.len() <= 2 {
            let mut next = 0u32;
            for (i, &t) in tokens.iter().enumerate() {
                next = self.forward_token(t, compute_last_logits && i + 1 == tokens.len())?;
            }
            return Ok(next);
        }

        if self.pf_scratch.is_none() {
            self.pf_scratch = Some(Q4PrefillScratch::alloc(&self.ctx)?);
        }

        let max_b = self.pf_scratch.as_ref().unwrap().max_b;
        let total_chunks = tokens.len().div_ceil(max_b);
        let tail_start = tokens
            .len()
            .saturating_sub(crate::qwen4_dflash2::Q4_DF2_WINDOW);
        let mut chunk_tok_off = 0usize;
        let mut last_next = 0u32;

        for (chunk_idx, chunk) in tokens.chunks(max_b).enumerate() {
            let b = chunk.len();
            let b_i32 = b as i32;
            let start_pos = self.pos as i32;
            let is_last_chunk = chunk_idx + 1 == total_chunks;
            let df2_tail = if self.dflash2.is_some() && chunk_tok_off + b > tail_start {
                let r0 = tail_start.saturating_sub(chunk_tok_off);
                Some((r0, b - r0))
            } else {
                None
            };

            // Gather batched PLE embeddings directly into pinned host buffer & advance ple_prev1/2
            let h_ple_ptr = self.pf_scratch.as_ref().unwrap().h_ple_emb.host_ptr as *mut f32;
            let ple_host = unsafe { core::slice::from_raw_parts_mut(h_ple_ptr, b * Q4_D) };
            let ple_l1 = self.layers[1].ple.as_ref().ok_or("missing L1 PLE")?;
            let m = ple_l1.multipliers;
            let head_sizes = ple_l1.head_sizes;
            let head_offsets = ple_l1.head_offsets;
            let fp8_lut = ple_l1.fp8_lut;
            let shard_views: Vec<&[u8]> = ple_l1
                .shard_keys
                .iter()
                .map(|k| {
                    self.sharded
                        .get(k)
                        .map(|tv| tv.data)
                        .ok_or_else(|| format!("missing {k}"))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let is_fp8_ple = self
                .sharded
                .get(&ple_l1.shard_keys[0])
                .is_some_and(|tv| tv.dtype == "F8_E4M3");
            for (ti, &tok) in chunk.iter().enumerate() {
                let s0 = tok as i64;
                let s1 = self.ple_prev1;
                let s2 = self.ple_prev2;
                self.ple_prev2 = self.ple_prev1;
                self.ple_prev1 = s0;
                let dst = &mut ple_host[ti * Q4_D..(ti + 1) * Q4_D];
                for h in 0..16usize {
                    let mixed = if h < 8 {
                        s0.wrapping_mul(m[0]) ^ s1.wrapping_mul(m[1])
                    } else {
                        s0.wrapping_mul(m[0]) ^ s1.wrapping_mul(m[1]) ^ s2.wrapping_mul(m[2])
                    };
                    let gid = mixed.rem_euclid(head_sizes[h]) + head_offsets[h];
                    let shard_idx = (gid / Q4_PLE_SHARD_ROWS) as usize;
                    let row_idx = (gid % Q4_PLE_SHARD_ROWS) as usize;
                    let raw = shard_views[shard_idx];
                    if is_fp8_ple {
                        let row_u8 = &raw[row_idx * 128..(row_idx + 1) * 128];
                        for j in 0..128 {
                            dst[h * 128 + j] = fp8_lut[row_u8[j] as usize];
                        }
                    } else {
                        let row_u16 = unsafe {
                            core::slice::from_raw_parts(
                                raw.as_ptr().add(row_idx * 128 * 2).cast::<u16>(),
                                128,
                            )
                        };
                        for j in 0..128 {
                            dst[h * 128 + j] = f32::from_bits((row_u16[j] as u32) << 16);
                        }
                    }
                }
            }
            let tok_i32: Vec<i32> = chunk.iter().map(|&t| t as i32).collect();

            // Borrow raw device pointers from pf_scratch so we can call &self helpers cleanly
            let pf = self.pf_scratch.as_ref().unwrap();
            pf.x_bf16_src.set(0);
            pf.x_q8_src.set(0);
            let pf_tok_ids = pf.tok_ids.ptr;
            let pf_hc = pf.hc.ptr;
            let pf_hc_norm = pf.hc_norm.ptr;
            let pf_hc_low = pf.hc_low.ptr;
            let pf_hc_inj = pf.hc_inj.ptr;
            let pf_hc_inj_tmp = pf.hc_inj_tmp.ptr;
            let pf_x = pf.x.ptr;
            let pf_x_bf16 = pf.x_bf16.ptr;
            let pf_branch = pf.branch.ptr;
            let pf_ple_emb = pf.ple_emb.ptr;
            let pf_ple_key = pf.ple_key.ptr;
            let pf_ple_val = pf.ple_val.ptr;
            let pf_qkv = pf.qkv.ptr;
            let pf_qkv_norm = pf.qkv_norm.ptr;
            let pf_z = pf.z.ptr;
            let pf_a = pf.a.ptr;
            let pf_b = pf.b.ptr;
            let pf_attn_raw = pf.attn_raw.ptr;
            let pf_attn_out = pf.attn_out.ptr;
            let pf_q_rot = pf.q_rot.ptr;
            let pf_q_gate = pf.q_gate.ptr;
            let pf_k_tmp = pf.k_tmp.ptr;
            let pf_v_tmp = pf.v_tmp.ptr;
            let pf_router_logits = pf.router_logits.ptr;
            let pf_top8_ids = pf.top8_ids.ptr;
            let pf_top8_w = pf.top8_w.ptr;
            let pf_exp_offsets = pf.exp_offsets.ptr;
            let pf_exp_tok_idx = pf.exp_tok_idx.ptr;
            let pf_exp_slot_idx = pf.exp_slot_idx.ptr;
            let pf_moe_mid = pf.moe_mid.ptr;
            let pf_moe_down_out = pf.moe_down_out.ptr;
            let pf_flist_xq = pf.flist_xq.ptr;
            let pf_flist_xsc = pf.flist_xsc.ptr;
            let pf_sh_g = pf.sh_g.ptr;
            let pf_sh_u = pf.sh_u.ptr;
            let pf_sh_mid = pf.sh_mid.ptr;
            let pf_sh_out = pf.sh_out.ptr;
            let pf_sh_gate = pf.sh_gate.ptr;

            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyHtoD_v2)(pf_tok_ids, tok_i32.as_ptr().cast(), b * 4),
                    "cuMemcpyHtoD(pf_tok_ids)",
                )?;
                check_cu(
                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                        pf_ple_emb,
                        h_ple_ptr.cast(),
                        b * Q4_D * 4,
                        self.ctx.compute_stream,
                    ),
                    "cuMemcpyHtoDAsync(pf_ple_emb)",
                )?;
            }

            // 1. Batched Embed -> pf_hc[B, 4, 2048] (`<= CUDA_MAX_GRID_YZ` chunked, `#497`)
            self.launch_pf_embed_hc4_rows(pf_tok_ids, pf_hc, b)?;

            let run_pf_hc = |hc: &HyperConnGpu,
                             br_ptr: CUdeviceptr,
                             ij_ptr: CUdeviceptr|
             -> Result<(), String> {
                let mut st = pf_hc;
                let mut br = br_ptr;
                let mut ij = ij_ptr;
                let mut gm = hc.hc_norm.ptr;
                let mut dst = pf_hc_norm;
                let mut dst_b = pf_x_bf16;
                let mut zc = self.zero_centered;
                let mut a_norm: [*mut c_void; 7] = [
                    (&mut st as *mut CUdeviceptr).cast(),
                    (&mut br as *mut CUdeviceptr).cast(),
                    (&mut ij as *mut CUdeviceptr).cast(),
                    (&mut gm as *mut CUdeviceptr).cast(),
                    (&mut dst as *mut CUdeviceptr).cast(),
                    (&mut dst_b as *mut CUdeviceptr).cast(),
                    (&mut zc as *mut i32).cast(),
                ];
                self.launch(self.fns.pf_hc_norm4, 4, b as u32, 256, &mut a_norm)?;
                if let Some(pf_ref) = self.pf_scratch.as_ref() {
                    pf_ref.x_bf16_src.set(pf_hc_norm);
                }
                // Run `block_inj` first while `pf_x_bf16` holds `pf_hc_norm` (50% BF16 DRAM cut!)
                let (bi_ptr, io_ptr) = if let Some(bi) = &hc.block_inj {
                    self.pf_gemm_bf16(
                        bi.ptr,
                        pf_hc_norm,
                        pf_hc_inj_tmp,
                        b_i32,
                        4,
                        Q4_HC_D as i32,
                        0,
                    )?;
                    (pf_hc_inj_tmp, pf_hc_inj)
                } else {
                    (0, 0)
                };
                // `pf_attn_raw` (`[B, 4096]` f32) is dead during HC -> holds `hc_low_bf16 [B, 256]`!
                let pf_hc_low_bf16 = pf_attn_raw;
                self.pf_gemm_bf16_ext(
                    hc.mix_down.ptr,
                    pf_hc_norm,
                    pf_hc_low,
                    pf_hc_low_bf16,
                    b_i32,
                    Q4_HC_LOW as i32,
                    Q4_HC_D as i32,
                    1,
                )?;
                let mut w_up = hc.mix_up.ptr;
                let mut hl_b = pf_hc_low_bf16;
                let mut hn2 = pf_hc_norm;
                let mut bi2 = bi_ptr;
                let mut xo = pf_x;
                let mut xbo = pf_x_bf16;
                let mut io = io_ptr;
                let mut mm = b_i32;
                let mut a_mix: [*mut c_void; 8] = [
                    (&mut w_up as *mut CUdeviceptr).cast(),
                    (&mut hl_b as *mut CUdeviceptr).cast(),
                    (&mut hn2 as *mut CUdeviceptr).cast(),
                    (&mut bi2 as *mut CUdeviceptr).cast(),
                    (&mut xo as *mut CUdeviceptr).cast(),
                    (&mut xbo as *mut CUdeviceptr).cast(),
                    (&mut io as *mut CUdeviceptr).cast(),
                    (&mut mm as *mut i32).cast(),
                ];
                self.launch(
                    self.fns.pf_hc_up_mix4_tc,
                    (Q4_D / 64) as u32,
                    (b as u32).div_ceil(64),
                    128,
                    &mut a_mix,
                )?;
                if let Some(pf_ref) = self.pf_scratch.as_ref() {
                    pf_ref.x_bf16_src.set(pf_x);
                    pf_ref.x_q8_src.set(0);
                }
                Ok(())
            };

            let mut has_prev_branch = false;

            for l in 0..Q4_LAYERS {
                let br_ptr = if has_prev_branch { pf_branch } else { 0 };
                let ij_ptr = if has_prev_branch { pf_hc_inj } else { 0 };
                run_pf_hc(&self.layers[l].attn_hc, br_ptr, ij_ptr)?;
                if let (Some(df2), Some((src_r0, cap_rows))) = (&self.dflash2, df2_tail) {
                    df2.maybe_record_layer_tap(
                        l, false, pf_hc, pf_hc_norm, pf_x, src_r0, cap_rows,
                    )?;
                }

                // Layer 1 PLE/Engram 2D token-parallel injection (0 WAR race, 45x faster!)
                if let Some(ple) = &self.layers[l].ple {
                    self.pf_gemm_bf16(
                        ple.key_proj.ptr,
                        pf_ple_emb,
                        pf_ple_key,
                        b_i32,
                        Q4_HC_D as i32,
                        Q4_D as i32,
                        0,
                    )?;
                    self.pf_gemm_bf16(
                        ple.value_proj.ptr,
                        pf_ple_emb,
                        pf_ple_val,
                        b_i32,
                        Q4_D as i32,
                        Q4_D as i32,
                        0,
                    )?;
                    {
                        // pf_a (`[B, 32]`) is dead before Attention -> holds `inv_c [B, 4]`!
                        let mut hc = pf_hc;
                        let mut kg = pf_ple_key;
                        let mut vr = pf_ple_val;
                        let mut nk = ple.norm_key.ptr;
                        let mut nq = ple.norm_query.ptr;
                        let mut ic = pf_a;
                        let mut zc = self.zero_centered;
                        let mut a1: [*mut c_void; 7] = [
                            (&mut hc as *mut CUdeviceptr).cast(),
                            (&mut kg as *mut CUdeviceptr).cast(),
                            (&mut vr as *mut CUdeviceptr).cast(),
                            (&mut nk as *mut CUdeviceptr).cast(),
                            (&mut nq as *mut CUdeviceptr).cast(),
                            (&mut ic as *mut CUdeviceptr).cast(),
                            (&mut zc as *mut i32).cast(),
                        ];
                        self.launch(self.fns.pf_ple_gate_conv, 4, b as u32, 256, &mut a1)?;
                    }
                    {
                        let mut hc = pf_hc;
                        let mut kg = pf_ple_key;
                        let mut ic = pf_a;
                        let mut nc = ple.norm_conv.ptr;
                        let mut cw = ple.conv_w.ptr;
                        let mut ch = ple.conv_hist4.ptr;
                        let mut sp = start_pos;
                        let mut zc = self.zero_centered;
                        let mut a2: [*mut c_void; 8] = [
                            (&mut hc as *mut CUdeviceptr).cast(),
                            (&mut kg as *mut CUdeviceptr).cast(),
                            (&mut ic as *mut CUdeviceptr).cast(),
                            (&mut nc as *mut CUdeviceptr).cast(),
                            (&mut cw as *mut CUdeviceptr).cast(),
                            (&mut ch as *mut CUdeviceptr).cast(),
                            (&mut sp as *mut i32).cast(),
                            (&mut zc as *mut i32).cast(),
                        ];
                        self.launch(self.fns.pf_ple_conv_step2, 32, b as u32, 256, &mut a2)?;
                    }
                    {
                        let mut kg = pf_ple_key;
                        let mut ch = ple.conv_hist4.ptr;
                        let mut sp = start_pos;
                        let mut bb = b_i32;
                        let mut a3: [*mut c_void; 4] = [
                            (&mut kg as *mut CUdeviceptr).cast(),
                            (&mut ch as *mut CUdeviceptr).cast(),
                            (&mut sp as *mut i32).cast(),
                            (&mut bb as *mut i32).cast(),
                        ];
                        self.launch(self.fns.pf_ple_conv_commit, 32, 1, 256, &mut a3)?;
                    }
                }

                // Attention (GDN 2D Conv + SMEM-staged 8-col Verify, or QSA Tensor Core FlashAttn)
                match &self.layers[l].attn {
                    AttnLayerGpu::Gdn {
                        in_proj_qkv,
                        in_proj_z,
                        in_proj_a,
                        in_proj_b,
                        conv_w,
                        a_log,
                        dt_bias,
                        norm_w,
                        out_proj,
                        conv_state,
                        ssm_state,
                    } => {
                        self.pf_gemm_dense(in_proj_qkv, pf_x, pf_qkv, b_i32, 8192, Q4_D as i32, 0)?;
                        self.pf_gemm_dense(in_proj_z, pf_x, pf_z, b_i32, 4096, Q4_D as i32, 0)?;
                        self.pf_gemm_bf16(in_proj_a.ptr, pf_x, pf_a, b_i32, 32, Q4_D as i32, 0)?;
                        self.pf_gemm_bf16(in_proj_b.ptr, pf_x, pf_b, b_i32, 32, Q4_D as i32, 0)?;
                        {
                            let mut qi = pf_qkv;
                            let mut cw = conv_w.ptr;
                            let mut cs = conv_state.ptr;
                            let mut qo = pf_qkv_norm;
                            let mut sp = start_pos;
                            let mut bb = b_i32;
                            let mut sm_null: CUdeviceptr = 0;
                            let mut args: [*mut c_void; 7] = [
                                (&mut qi as *mut CUdeviceptr).cast(),
                                (&mut cw as *mut CUdeviceptr).cast(),
                                (&mut cs as *mut CUdeviceptr).cast(),
                                (&mut qo as *mut CUdeviceptr).cast(),
                                (&mut sp as *mut i32).cast(),
                                (&mut bb as *mut i32).cast(),
                                (&mut sm_null as *mut CUdeviceptr).cast(),
                            ];
                            self.launch(self.fns.pf_gdn_conv_norm, 64, b as u32, 128, &mut args)?;
                            let mut a_cm: [*mut c_void; 5] = [
                                (&mut qi as *mut CUdeviceptr).cast(),
                                (&mut cs as *mut CUdeviceptr).cast(),
                                (&mut sp as *mut i32).cast(),
                                (&mut bb as *mut i32).cast(),
                                (&mut sm_null as *mut CUdeviceptr).cast(),
                            ];
                            self.launch(self.fns.pf_gdn_conv_commit, 32, 1, 256, &mut a_cm)?;
                        }
                        if b >= 64 {
                            // Zero-extra-VRAM Chunkwise-64 WY Tensor Core GDN (`pf_moe_down_out` is dead here!)
                            let n_chunks = b.div_ceil(64);
                            let slot64_bytes = (n_chunks * 32 * 4096 * 4) as u64;
                            let slot32_bytes = (n_chunks * 32 * 2048 * 4) as u64;
                            let mut wy_u = pf_moe_down_out;
                            let mut wy_w = wy_u + slot64_bytes;
                            let mut wy_qd = wy_w + slot64_bytes;
                            let mut wy_ket = wy_qd + slot64_bytes;
                            let mut wy_m = wy_ket + slot64_bytes;
                            let mut wy_gend = wy_m + slot32_bytes;
                            let mut qn = pf_qkv_norm;
                            let mut a = pf_a;
                            let mut bp = pf_b;
                            let mut al = a_log.ptr;
                            let mut db = dt_bias.ptr;
                            let mut bb = b_i32;
                            let mut nc = n_chunks as i32;
                            let mut ss = ssm_state.ptr;
                            let mut ro = pf_attn_raw;
                            let mut a_prep: [*mut c_void; 12] = [
                                (&mut qn as *mut CUdeviceptr).cast(),
                                (&mut a as *mut CUdeviceptr).cast(),
                                (&mut bp as *mut CUdeviceptr).cast(),
                                (&mut al as *mut CUdeviceptr).cast(),
                                (&mut db as *mut CUdeviceptr).cast(),
                                (&mut bb as *mut i32).cast(),
                                (&mut wy_u as *mut CUdeviceptr).cast(),
                                (&mut wy_w as *mut CUdeviceptr).cast(),
                                (&mut wy_qd as *mut CUdeviceptr).cast(),
                                (&mut wy_ket as *mut CUdeviceptr).cast(),
                                (&mut wy_m as *mut CUdeviceptr).cast(),
                                (&mut wy_gend as *mut CUdeviceptr).cast(),
                            ];
                            self.launch(
                                self.fns.pf_gdn_wy_prep_chunk64,
                                32,
                                n_chunks as u32,
                                128,
                                &mut a_prep,
                            )?;
                            let mut a_scan: [*mut c_void; 10] = [
                                (&mut wy_u as *mut CUdeviceptr).cast(),
                                (&mut wy_w as *mut CUdeviceptr).cast(),
                                (&mut wy_qd as *mut CUdeviceptr).cast(),
                                (&mut wy_ket as *mut CUdeviceptr).cast(),
                                (&mut wy_m as *mut CUdeviceptr).cast(),
                                (&mut wy_gend as *mut CUdeviceptr).cast(),
                                (&mut bb as *mut i32).cast(),
                                (&mut nc as *mut i32).cast(),
                                (&mut ss as *mut CUdeviceptr).cast(),
                                (&mut ro as *mut CUdeviceptr).cast(),
                            ];
                            self.launch(self.fns.pf_gdn_wy_scan_chunk64, 64, 1, 128, &mut a_scan)?;
                        } else {
                            let mut qn = pf_qkv_norm;
                            let mut a = pf_a;
                            let mut bp = pf_b;
                            let mut al = a_log.ptr;
                            let mut db = dt_bias.ptr;
                            let mut ss = ssm_state.ptr;
                            let mut ro = pf_attn_raw;
                            let mut bb = b_i32;
                            let mut args: [*mut c_void; 8] = [
                                (&mut qn as *mut CUdeviceptr).cast(),
                                (&mut a as *mut CUdeviceptr).cast(),
                                (&mut bp as *mut CUdeviceptr).cast(),
                                (&mut al as *mut CUdeviceptr).cast(),
                                (&mut db as *mut CUdeviceptr).cast(),
                                (&mut ss as *mut CUdeviceptr).cast(),
                                (&mut ro as *mut CUdeviceptr).cast(),
                                (&mut bb as *mut i32).cast(),
                            ];
                            self.launch(self.fns.gdn_verify_8col, 512, 1, 256, &mut args)?;
                        }
                        {
                            let mut ro = pf_attn_raw;
                            let mut z = pf_z;
                            let mut nw = norm_w.ptr;
                            let mut ao = pf_attn_out;
                            let mut args: [*mut c_void; 4] = [
                                (&mut ro as *mut CUdeviceptr).cast(),
                                (&mut z as *mut CUdeviceptr).cast(),
                                (&mut nw as *mut CUdeviceptr).cast(),
                                (&mut ao as *mut CUdeviceptr).cast(),
                            ];
                            self.launch(self.fns.pf_gdn_out_norm, 32, b as u32, 128, &mut args)?;
                        }
                        self.pf_gemm_dense(
                            out_proj,
                            pf_attn_out,
                            pf_branch,
                            b_i32,
                            Q4_D as i32,
                            4096,
                            0,
                        )?;
                    }
                    AttnLayerGpu::Qsa {
                        q_proj,
                        k_proj,
                        v_proj,
                        q_norm,
                        k_norm,
                        o_proj,
                        k_cache,
                        v_cache,
                        k_scales,
                        v_scales,
                        index_qk_proj,
                        idx_q_norm,
                        idx_k_norm,
                        idx_raw_k_ring,
                        idx_block_k,
                    } => {
                        self.pf_gemm_dense(q_proj, pf_x, pf_qkv, b_i32, 8192, Q4_D as i32, 0)?;
                        self.pf_gemm_dense(k_proj, pf_x, pf_k_tmp, b_i32, 512, Q4_D as i32, 0)?;
                        self.pf_gemm_dense(v_proj, pf_x, pf_v_tmp, b_i32, 512, Q4_D as i32, 0)?;
                        let mut qp = pf_qkv;
                        let mut kp = pf_k_tmp;
                        let mut vp = pf_v_tmp;
                        let mut qn = q_norm.ptr;
                        let mut kn = k_norm.ptr;
                        let mut ifr = self.inv_freq32.ptr;
                        let mut qo = pf_q_rot;
                        let mut qg = pf_q_gate;
                        let mut kc = k_cache.ptr;
                        let mut vc = v_cache.ptr;
                        let mut ks = k_scales.as_ref().map(|x| x.ptr).unwrap_or(0);
                        let mut vs = v_scales.as_ref().map(|x| x.ptr).unwrap_or(0);
                        let mut sp = start_pos;
                        let mut bb = b_i32;
                        let mut ki8 = if self.kv_int8 { 1i32 } else { 0i32 };
                        let mut zc = self.zero_centered;
                        let mut args: [*mut c_void; 15] = [
                            (&mut qp as *mut CUdeviceptr).cast(),
                            (&mut kp as *mut CUdeviceptr).cast(),
                            (&mut vp as *mut CUdeviceptr).cast(),
                            (&mut qn as *mut CUdeviceptr).cast(),
                            (&mut kn as *mut CUdeviceptr).cast(),
                            (&mut ifr as *mut CUdeviceptr).cast(),
                            (&mut qo as *mut CUdeviceptr).cast(),
                            (&mut qg as *mut CUdeviceptr).cast(),
                            (&mut kc as *mut CUdeviceptr).cast(),
                            (&mut vc as *mut CUdeviceptr).cast(),
                            (&mut ks as *mut CUdeviceptr).cast(),
                            (&mut vs as *mut CUdeviceptr).cast(),
                            (&mut sp as *mut i32).cast(),
                            (&mut ki8 as *mut i32).cast(),
                            (&mut zc as *mut i32).cast(),
                        ];
                        self.launch(
                            self.fns.pf_qsa_norm_rope_kv_write,
                            18,
                            b as u32,
                            256,
                            &mut args,
                        )?;
                        // Zero-extra-VRAM QSA Sparse Indexer (`pf_qkv_norm`, `pf_z`, `pf_moe_down_out` are dead here!)
                        let mut sel_batch_ptr: CUdeviceptr = 0;
                        if let (Some(idx_proj), Some(iqn), Some(ikn)) =
                            (index_qk_proj, idx_q_norm, idx_k_norm)
                        {
                            let pf_idx_proj = pf_qkv_norm; // [B, 640] f32
                            let pf_idx_q_fp16 = pf_qkv_norm + (b * 640 * 4) as u64; // [B, 4, 128] f16
                            self.pf_gemm_dense(
                                idx_proj,
                                pf_x,
                                pf_idx_proj,
                                b_i32,
                                640,
                                Q4_D as i32,
                                0,
                            )?;
                            {
                                let mut ip = pf_idx_proj;
                                let mut qnw = iqn.ptr;
                                let mut knw = ikn.ptr;
                                let mut irk = idx_raw_k_ring.ptr;
                                let mut iqo = pf_idx_q_fp16;
                                let mut ibk = idx_block_k.ptr;
                                let mut ia: [*mut c_void; 9] = [
                                    (&mut ip as *mut CUdeviceptr).cast(),
                                    (&mut qnw as *mut CUdeviceptr).cast(),
                                    (&mut knw as *mut CUdeviceptr).cast(),
                                    (&mut ifr as *mut CUdeviceptr).cast(),
                                    (&mut irk as *mut CUdeviceptr).cast(),
                                    (&mut sp as *mut i32).cast(),
                                    (&mut zc as *mut i32).cast(),
                                    (&mut iqo as *mut CUdeviceptr).cast(),
                                    (&mut ibk as *mut CUdeviceptr).cast(),
                                ];
                                self.launch(self.fns.pf_qsa_idx_prep, 5, b as u32, 128, &mut ia)?;
                                let mut ca: [*mut c_void; 4] = [
                                    (&mut ip as *mut CUdeviceptr).cast(),
                                    (&mut irk as *mut CUdeviceptr).cast(),
                                    (&mut sp as *mut i32).cast(),
                                    (&mut bb as *mut i32).cast(),
                                ];
                                self.launch(self.fns.pf_qsa_idx_ring_commit, 1, 1, 128, &mut ca)?;
                            }
                            let max_n_blocks = ((start_pos as usize + b) >> 2).max(1);
                            if max_n_blocks > 512 {
                                let pf_sel = pf_z; // [B, 512] i32 inside dead [B, 4096] f32!
                                let pf_scores = pf_moe_down_out; // [B, 16384] f32!
                                let mstride = max_n_blocks.next_multiple_of(32);
                                let sub_cap = ((b * Q4_TOP_K * Q4_D) / mstride).clamp(1, b);
                                let mut t0 = 0usize;
                                while t0 < b {
                                    let sb_cnt = (b - t0).min(sub_cap);
                                    let mut iqo_sub = pf_idx_q_fp16 + (t0 * 4 * 128 * 2) as u64;
                                    let mut ibk = idx_block_k.ptr;
                                    let mut sp_sub = start_pos + t0 as i32;
                                    let mut sb_i32 = sb_cnt as i32;
                                    let mut ms_i32 = mstride as i32;
                                    let mut isc = pf_scores;
                                    let mut sa: [*mut c_void; 6] = [
                                        (&mut iqo_sub as *mut CUdeviceptr).cast(),
                                        (&mut ibk as *mut CUdeviceptr).cast(),
                                        (&mut sp_sub as *mut i32).cast(),
                                        (&mut sb_i32 as *mut i32).cast(),
                                        (&mut ms_i32 as *mut i32).cast(),
                                        (&mut isc as *mut CUdeviceptr).cast(),
                                    ];
                                    self.launch(
                                        self.fns.pf_qsa_score_blocks_tc,
                                        max_n_blocks.div_ceil(32) as u32,
                                        sb_cnt.div_ceil(4) as u32,
                                        128,
                                        &mut sa,
                                    )?;
                                    let mut sm_null: CUdeviceptr = 0;
                                    let mut sel_sub = pf_sel + (t0 * 512 * 4) as u64;
                                    let mut ra: [*mut c_void; 5] = [
                                        (&mut isc as *mut CUdeviceptr).cast(),
                                        (&mut sm_null as *mut CUdeviceptr).cast(),
                                        (&mut sp_sub as *mut i32).cast(),
                                        (&mut ms_i32 as *mut i32).cast(),
                                        (&mut sel_sub as *mut CUdeviceptr).cast(),
                                    ];
                                    self.launch(
                                        self.fns.qsa_select_top512_radix,
                                        1,
                                        sb_cnt as u32,
                                        256,
                                        &mut ra,
                                    )?;
                                    t0 += sb_cnt;
                                }
                                sel_batch_ptr = pf_sel;
                            }
                        }
                        let mut ao = pf_attn_out;
                        let mut a2: [*mut c_void; 11] = [
                            (&mut qo as *mut CUdeviceptr).cast(),
                            (&mut qg as *mut CUdeviceptr).cast(),
                            (&mut kc as *mut CUdeviceptr).cast(),
                            (&mut vc as *mut CUdeviceptr).cast(),
                            (&mut ks as *mut CUdeviceptr).cast(),
                            (&mut vs as *mut CUdeviceptr).cast(),
                            (&mut ao as *mut CUdeviceptr).cast(),
                            (&mut sp as *mut i32).cast(),
                            (&mut bb as *mut i32).cast(),
                            (&mut ki8 as *mut i32).cast(),
                            (&mut sel_batch_ptr as *mut CUdeviceptr).cast(),
                        ];
                        self.launch(
                            self.fns.pf_qsa_flash_attn,
                            2,
                            (b as u32).div_ceil(4),
                            256,
                            &mut a2,
                        )?;
                        self.pf_gemm_dense(
                            o_proj,
                            pf_attn_out,
                            pf_branch,
                            b_i32,
                            Q4_D as i32,
                            4096,
                            0,
                        )?;
                    }
                }

                // MLP HC norm + mix (folding attention branch)
                run_pf_hc(&self.layers[l].mlp_hc, pf_branch, pf_hc_inj)?;
                if let (Some(df2), Some((src_r0, cap_rows))) = (&self.dflash2, df2_tail) {
                    df2.maybe_record_layer_tap(l, true, pf_hc, pf_hc_norm, pf_x, src_r0, cap_rows)?;
                }

                // Batched Router + Shared Expert
                self.pf_gemm_bf16(
                    self.layers[l].router_gate.ptr,
                    pf_x,
                    pf_router_logits,
                    b_i32,
                    Q4_EXP as i32,
                    Q4_D as i32,
                    0,
                )?;
                {
                    let mut rl = pf_router_logits;
                    let mut ti = pf_top8_ids;
                    let mut tw = pf_top8_w;
                    let mut args: [*mut c_void; 3] = [
                        (&mut rl as *mut CUdeviceptr).cast(),
                        (&mut ti as *mut CUdeviceptr).cast(),
                        (&mut tw as *mut CUdeviceptr).cast(),
                    ];
                    self.launch(self.fns.pf_moe_router_top8, b as u32, 1, 256, &mut args)?;
                }

                self.pf_gemm_dense(
                    &self.layers[l].shared_gate_proj,
                    pf_x,
                    pf_sh_g,
                    b_i32,
                    Q4_MOE_FF as i32,
                    Q4_D as i32,
                    0,
                )?;
                self.pf_gemm_dense(
                    &self.layers[l].shared_up_proj,
                    pf_x,
                    pf_sh_u,
                    b_i32,
                    Q4_MOE_FF as i32,
                    Q4_D as i32,
                    0,
                )?;
                {
                    let mut g = pf_sh_g;
                    let mut u = pf_sh_u;
                    let mut o = pf_sh_mid;
                    let mut args: [*mut c_void; 3] = [
                        (&mut g as *mut CUdeviceptr).cast(),
                        (&mut u as *mut CUdeviceptr).cast(),
                        (&mut o as *mut CUdeviceptr).cast(),
                    ];
                    self.launch(self.fns.pf_shared_swiglu, 2, b as u32, 256, &mut args)?;
                }
                self.pf_gemm_dense(
                    &self.layers[l].shared_down_proj,
                    pf_sh_mid,
                    pf_sh_out,
                    b_i32,
                    Q4_D as i32,
                    Q4_MOE_FF as i32,
                    0,
                )?;
                self.pf_gemm_bf16(
                    self.layers[l].shared_gate.ptr,
                    pf_x,
                    pf_sh_gate,
                    b_i32,
                    1,
                    Q4_D as i32,
                    0,
                )?;

                let up_tile_slots = b.div_ceil(8).clamp(16, 256) as u32;
                let down_tile_slots = b.div_ceil(32).clamp(16, 128) as u32;

                // Batched / Grouped Blackwell Tensor Core MoE (Official FP8 / NVFP4 / BF16 / FLIST-v2)
                match &self.layers[l].moe {
                    MoeWeightsGpu::Fp8 {
                        gate_up,
                        gate_up_sc,
                        down,
                        down_sc,
                    } => {
                        {
                            let mut ids = pf_top8_ids;
                            let mut eo = pf_exp_offsets;
                            let mut et = pf_exp_tok_idx;
                            let mut es = pf_exp_slot_idx;
                            let mut pairs = (b * Q4_TOP_K) as i32;
                            let mut args: [*mut c_void; 5] = [
                                (&mut ids as *mut CUdeviceptr).cast(),
                                (&mut eo as *mut CUdeviceptr).cast(),
                                (&mut et as *mut CUdeviceptr).cast(),
                                (&mut es as *mut CUdeviceptr).cast(),
                                (&mut pairs as *mut i32).cast(),
                            ];
                            self.launch(self.fns.pf_moe_group_sort, 1, 1, 256, &mut args)?;
                        }
                        // Quantize `pf_x [B, 2048]` -> `pf_x_bf16 (E4M3) [B, 2048]` + `pf_flist_xsc [B, 16]`
                        if let Some(pf_ref) = self.pf_scratch.as_ref() {
                            pf_ref.x_bf16_src.set(0);
                            pf_ref.x_q8_src.set(0);
                        }
                        {
                            let mut xi = pf_x;
                            let mut xq = pf_x_bf16;
                            let mut xs = pf_flist_xsc;
                            let mut cols = Q4_D as i32;
                            let mut args: [*mut c_void; 4] = [
                                (&mut xi as *mut CUdeviceptr).cast(),
                                (&mut xq as *mut CUdeviceptr).cast(),
                                (&mut xs as *mut CUdeviceptr).cast(),
                                (&mut cols as *mut i32).cast(),
                            ];
                            self.launch(
                                self.fns.pf_quant_act_fp8_blk128,
                                (Q4_D / 128) as u32,
                                b as u32,
                                32,
                                &mut args,
                            )?;
                        }
                        // Native `mxf8f6f4` FP8 Tensor Core Grouped Up+Gate+SwiGLU
                        {
                            let mut gu = gate_up.dev_ptr();
                            let mut gusc = gate_up_sc.dev_ptr();
                            let mut xq = pf_x_bf16;
                            let mut xs = pf_flist_xsc;
                            let mut eo = pf_exp_offsets;
                            let mut et = pf_exp_tok_idx;
                            let mut es = pf_exp_slot_idx;
                            let mut mid = pf_moe_mid;
                            let mut args: [*mut c_void; 8] = [
                                (&mut gu as *mut CUdeviceptr).cast(),
                                (&mut gusc as *mut CUdeviceptr).cast(),
                                (&mut xq as *mut CUdeviceptr).cast(),
                                (&mut xs as *mut CUdeviceptr).cast(),
                                (&mut eo as *mut CUdeviceptr).cast(),
                                (&mut et as *mut CUdeviceptr).cast(),
                                (&mut es as *mut CUdeviceptr).cast(),
                                (&mut mid as *mut CUdeviceptr).cast(),
                            ];
                            self.launch(
                                self.fns.pf_moe_fp8_up_grouped,
                                (Q4_MOE_FF / 64) as u32,
                                up_tile_slots,
                                256,
                                &mut args,
                            )?;
                        }
                        // Quantize `pf_moe_mid [B*8, 512]` -> `pf_x_bf16 (E4M3) [B*8, 512]` + `pf_flist_xsc [B*8, 4]`
                        {
                            let mut mi = pf_moe_mid;
                            let mut mq = pf_x_bf16;
                            let mut ms = pf_flist_xsc;
                            let mut cols = Q4_MOE_FF as i32;
                            let mut args: [*mut c_void; 4] = [
                                (&mut mi as *mut CUdeviceptr).cast(),
                                (&mut mq as *mut CUdeviceptr).cast(),
                                (&mut ms as *mut CUdeviceptr).cast(),
                                (&mut cols as *mut i32).cast(),
                            ];
                            self.launch(
                                self.fns.pf_quant_act_fp8_blk128,
                                (Q4_MOE_FF / 128) as u32,
                                (b * Q4_TOP_K) as u32,
                                32,
                                &mut args,
                            )?;
                        }
                        // Native `mxf8f6f4` FP8 Tensor Core Grouped Down
                        {
                            let mut dn = down.dev_ptr();
                            let mut dnsc = down_sc.dev_ptr();
                            let mut mq = pf_x_bf16;
                            let mut ms = pf_flist_xsc;
                            let mut tw = pf_top8_w;
                            let mut eo = pf_exp_offsets;
                            let mut et = pf_exp_tok_idx;
                            let mut es = pf_exp_slot_idx;
                            let mut bo = pf_moe_down_out;
                            let mut args: [*mut c_void; 9] = [
                                (&mut dn as *mut CUdeviceptr).cast(),
                                (&mut dnsc as *mut CUdeviceptr).cast(),
                                (&mut mq as *mut CUdeviceptr).cast(),
                                (&mut ms as *mut CUdeviceptr).cast(),
                                (&mut tw as *mut CUdeviceptr).cast(),
                                (&mut eo as *mut CUdeviceptr).cast(),
                                (&mut et as *mut CUdeviceptr).cast(),
                                (&mut es as *mut CUdeviceptr).cast(),
                                (&mut bo as *mut CUdeviceptr).cast(),
                            ];
                            self.launch(
                                self.fns.pf_moe_fp8_down_grouped,
                                (Q4_D / 64) as u32,
                                down_tile_slots,
                                256,
                                &mut args,
                            )?;
                        }
                        {
                            let mut md = pf_moe_down_out;
                            let mut so = pf_sh_out;
                            let mut sg = pf_sh_gate;
                            let mut bo = pf_branch;
                            let mut args: [*mut c_void; 4] = [
                                (&mut md as *mut CUdeviceptr).cast(),
                                (&mut so as *mut CUdeviceptr).cast(),
                                (&mut sg as *mut CUdeviceptr).cast(),
                                (&mut bo as *mut CUdeviceptr).cast(),
                            ];
                            self.launch(
                                self.fns.pf_moe_reduce8_shared,
                                (Q4_D / 256) as u32,
                                b as u32,
                                256,
                                &mut args,
                            )?;
                        }
                    }
                    MoeWeightsGpu::Nvfp4 {
                        gate_up,
                        gate_up_sc,
                        gate_up_sc2,
                        down,
                        down_sc,
                        down_sc2,
                    } => {
                        {
                            let mut ids = pf_top8_ids;
                            let mut eo = pf_exp_offsets;
                            let mut et = pf_exp_tok_idx;
                            let mut es = pf_exp_slot_idx;
                            let mut pairs = (b * Q4_TOP_K) as i32;
                            let mut args: [*mut c_void; 5] = [
                                (&mut ids as *mut CUdeviceptr).cast(),
                                (&mut eo as *mut CUdeviceptr).cast(),
                                (&mut et as *mut CUdeviceptr).cast(),
                                (&mut es as *mut CUdeviceptr).cast(),
                                (&mut pairs as *mut i32).cast(),
                            ];
                            self.launch(self.fns.pf_moe_group_sort, 1, 1, 256, &mut args)?;
                        }
                        if self
                            .pf_scratch
                            .as_ref()
                            .is_none_or(|pf_ref| pf_ref.x_bf16_src.get() != pf_x)
                        {
                            let mut src = pf_x;
                            let mut dst = pf_x_bf16;
                            let mut n_f4 = ((b * Q4_D) / 4) as i32;
                            let mut a_cv: [*mut c_void; 3] = [
                                (&mut src as *mut CUdeviceptr).cast(),
                                (&mut dst as *mut CUdeviceptr).cast(),
                                (&mut n_f4 as *mut i32).cast(),
                            ];
                            self.launch(
                                self.fns.pf_f32_to_bf16_vec,
                                (n_f4 as u32).div_ceil(256),
                                1,
                                256,
                                &mut a_cv,
                            )?;
                            if let Some(pf_ref) = self.pf_scratch.as_ref() {
                                pf_ref.x_bf16_src.set(pf_x);
                            }
                        }
                        {
                            let mut gu = gate_up.dev_ptr();
                            let mut gusc = gate_up_sc.dev_ptr();
                            let mut gusc2 = gate_up_sc2.dev_ptr();
                            let mut xb = pf_x_bf16;
                            let mut eo = pf_exp_offsets;
                            let mut et = pf_exp_tok_idx;
                            let mut es = pf_exp_slot_idx;
                            let mut mid = pf_moe_mid;
                            let mut args: [*mut c_void; 8] = [
                                (&mut gu as *mut CUdeviceptr).cast(),
                                (&mut gusc as *mut CUdeviceptr).cast(),
                                (&mut gusc2 as *mut CUdeviceptr).cast(),
                                (&mut xb as *mut CUdeviceptr).cast(),
                                (&mut eo as *mut CUdeviceptr).cast(),
                                (&mut et as *mut CUdeviceptr).cast(),
                                (&mut es as *mut CUdeviceptr).cast(),
                                (&mut mid as *mut CUdeviceptr).cast(),
                            ];
                            self.launch(
                                self.fns.pf_moe_nvfp4_up_grouped,
                                (Q4_MOE_FF / 64) as u32,
                                up_tile_slots,
                                256,
                                &mut args,
                            )?;
                        }
                        {
                            let mut src = pf_moe_mid;
                            let mut dst = pf_x_bf16;
                            let mut n_f4 = ((b * Q4_TOP_K * Q4_MOE_FF) / 4) as i32;
                            let mut a_cv: [*mut c_void; 3] = [
                                (&mut src as *mut CUdeviceptr).cast(),
                                (&mut dst as *mut CUdeviceptr).cast(),
                                (&mut n_f4 as *mut i32).cast(),
                            ];
                            self.launch(
                                self.fns.pf_f32_to_bf16_vec,
                                (n_f4 as u32).div_ceil(256),
                                1,
                                256,
                                &mut a_cv,
                            )?;
                            if let Some(pf_ref) = self.pf_scratch.as_ref() {
                                pf_ref.x_bf16_src.set(pf_moe_mid);
                            }
                        }
                        {
                            let mut dn = down.dev_ptr();
                            let mut dnsc = down_sc.dev_ptr();
                            let mut dnsc2 = down_sc2.dev_ptr();
                            let mut mb = pf_x_bf16;
                            let mut tw = pf_top8_w;
                            let mut eo = pf_exp_offsets;
                            let mut et = pf_exp_tok_idx;
                            let mut es = pf_exp_slot_idx;
                            let mut bo = pf_moe_down_out;
                            let mut args: [*mut c_void; 9] = [
                                (&mut dn as *mut CUdeviceptr).cast(),
                                (&mut dnsc as *mut CUdeviceptr).cast(),
                                (&mut dnsc2 as *mut CUdeviceptr).cast(),
                                (&mut mb as *mut CUdeviceptr).cast(),
                                (&mut tw as *mut CUdeviceptr).cast(),
                                (&mut eo as *mut CUdeviceptr).cast(),
                                (&mut et as *mut CUdeviceptr).cast(),
                                (&mut es as *mut CUdeviceptr).cast(),
                                (&mut bo as *mut CUdeviceptr).cast(),
                            ];
                            self.launch(
                                self.fns.pf_moe_nvfp4_down_grouped,
                                (Q4_D / 64) as u32,
                                down_tile_slots,
                                256,
                                &mut args,
                            )?;
                        }
                        {
                            let mut md = pf_moe_down_out;
                            let mut so = pf_sh_out;
                            let mut sg = pf_sh_gate;
                            let mut bo = pf_branch;
                            let mut args: [*mut c_void; 4] = [
                                (&mut md as *mut CUdeviceptr).cast(),
                                (&mut so as *mut CUdeviceptr).cast(),
                                (&mut sg as *mut CUdeviceptr).cast(),
                                (&mut bo as *mut CUdeviceptr).cast(),
                            ];
                            self.launch(
                                self.fns.pf_moe_reduce8_shared,
                                (Q4_D / 256) as u32,
                                b as u32,
                                256,
                                &mut args,
                            )?;
                        }
                    }
                    MoeWeightsGpu::Bf16 { gate_up, down } => {
                        {
                            let mut gu = gate_up.dev_ptr();
                            let mut x = pf_x;
                            let mut ti = pf_top8_ids;
                            let mut mid = pf_moe_mid;
                            let mut args: [*mut c_void; 4] = [
                                (&mut gu as *mut CUdeviceptr).cast(),
                                (&mut x as *mut CUdeviceptr).cast(),
                                (&mut ti as *mut CUdeviceptr).cast(),
                                (&mut mid as *mut CUdeviceptr).cast(),
                            ];
                            self.launch(
                                self.fns.pf_moe_bf16_up_swiglu,
                                (Q4_MOE_FF / 8) as u32,
                                (b * Q4_TOP_K) as u32,
                                256,
                                &mut args,
                            )?;
                        }
                        {
                            let mut dn = down.dev_ptr();
                            let mut mid = pf_moe_mid;
                            let mut ti = pf_top8_ids;
                            let mut tw = pf_top8_w;
                            let mut so = pf_sh_out;
                            let mut sg = pf_sh_gate;
                            let mut bo = pf_branch;
                            let mut args: [*mut c_void; 7] = [
                                (&mut dn as *mut CUdeviceptr).cast(),
                                (&mut mid as *mut CUdeviceptr).cast(),
                                (&mut ti as *mut CUdeviceptr).cast(),
                                (&mut tw as *mut CUdeviceptr).cast(),
                                (&mut so as *mut CUdeviceptr).cast(),
                                (&mut sg as *mut CUdeviceptr).cast(),
                                (&mut bo as *mut CUdeviceptr).cast(),
                            ];
                            self.launch(
                                self.fns.pf_moe_bf16_down_reduce,
                                (Q4_D / 8) as u32,
                                b as u32,
                                256,
                                &mut args,
                            )?;
                        }
                    }
                    MoeWeightsGpu::Flist {
                        w13_codes,
                        w13_u8_scales,
                        w13_row_scales,
                        w13_offsets,
                        w2_codes,
                        w2_u8_scales,
                        w2_row_scales,
                        w2_offsets,
                        half_bpws,
                    } => {
                        {
                            let mut ids = pf_top8_ids;
                            let mut eo = pf_exp_offsets;
                            let mut et = pf_exp_tok_idx;
                            let mut es = pf_exp_slot_idx;
                            let mut pairs = (b * Q4_TOP_K) as i32;
                            let mut args: [*mut c_void; 5] = [
                                (&mut ids as *mut CUdeviceptr).cast(),
                                (&mut eo as *mut CUdeviceptr).cast(),
                                (&mut et as *mut CUdeviceptr).cast(),
                                (&mut es as *mut CUdeviceptr).cast(),
                                (&mut pairs as *mut i32).cast(),
                            ];
                            self.launch(self.fns.pf_moe_group_sort, 1, 1, 256, &mut args)?;
                        }
                        if let Some(pf_ref) = self.pf_scratch.as_ref() {
                            pf_ref.x_q8_src.set(0);
                        }
                        {
                            let mut x = pf_x;
                            let mut xq = pf_flist_xq;
                            let mut xsc = pf_flist_xsc;
                            let mut cols = Q4_D as i32;
                            let mut args: [*mut c_void; 4] = [
                                (&mut x as *mut CUdeviceptr).cast(),
                                (&mut xq as *mut CUdeviceptr).cast(),
                                (&mut xsc as *mut CUdeviceptr).cast(),
                                (&mut cols as *mut i32).cast(),
                            ];
                            self.launch(
                                self.fns.pf_flist_quant_act,
                                (Q4_D / 128) as u32,
                                b as u32,
                                32,
                                &mut args,
                            )?;
                        }
                        {
                            let mut wc = w13_codes.dev_ptr();
                            let mut wu = w13_u8_scales.dev_ptr();
                            let mut wr = w13_row_scales.dev_ptr();
                            let mut wo = w13_offsets.ptr;
                            let mut hb = half_bpws.ptr;
                            let mut xq = pf_flist_xq;
                            let mut xsc = pf_flist_xsc;
                            let mut lut = self.flist_lut.ptr;
                            let mut eo = pf_exp_offsets;
                            let mut et = pf_exp_tok_idx;
                            let mut es = pf_exp_slot_idx;
                            let mut mid = pf_moe_mid;
                            let mut args: [*mut c_void; 12] = [
                                (&mut wc as *mut CUdeviceptr).cast(),
                                (&mut wu as *mut CUdeviceptr).cast(),
                                (&mut wr as *mut CUdeviceptr).cast(),
                                (&mut wo as *mut CUdeviceptr).cast(),
                                (&mut hb as *mut CUdeviceptr).cast(),
                                (&mut xq as *mut CUdeviceptr).cast(),
                                (&mut xsc as *mut CUdeviceptr).cast(),
                                (&mut lut as *mut CUdeviceptr).cast(),
                                (&mut eo as *mut CUdeviceptr).cast(),
                                (&mut et as *mut CUdeviceptr).cast(),
                                (&mut es as *mut CUdeviceptr).cast(),
                                (&mut mid as *mut CUdeviceptr).cast(),
                            ];
                            self.launch(
                                self.fns.pf_moe_flist_up_grouped_tc,
                                (Q4_MOE_FF / 64) as u32,
                                up_tile_slots,
                                256,
                                &mut args,
                            )?;
                        }
                        {
                            let mut mid = pf_moe_mid;
                            let mut xq = pf_flist_xq;
                            let mut xsc = pf_flist_xsc;
                            let mut cols = Q4_MOE_FF as i32;
                            let mut args: [*mut c_void; 4] = [
                                (&mut mid as *mut CUdeviceptr).cast(),
                                (&mut xq as *mut CUdeviceptr).cast(),
                                (&mut xsc as *mut CUdeviceptr).cast(),
                                (&mut cols as *mut i32).cast(),
                            ];
                            self.launch(
                                self.fns.pf_flist_quant_act,
                                (Q4_MOE_FF / 128) as u32,
                                (b * Q4_TOP_K) as u32,
                                32,
                                &mut args,
                            )?;
                        }
                        {
                            let mut wc = w2_codes.dev_ptr();
                            let mut wu = w2_u8_scales.dev_ptr();
                            let mut wr = w2_row_scales.dev_ptr();
                            let mut wo = w2_offsets.ptr;
                            let mut hb = half_bpws.ptr;
                            let mut mq = pf_flist_xq;
                            let mut msc = pf_flist_xsc;
                            let mut lut = self.flist_lut.ptr;
                            let mut tw = pf_top8_w;
                            let mut eo = pf_exp_offsets;
                            let mut et = pf_exp_tok_idx;
                            let mut es = pf_exp_slot_idx;
                            let mut bo = pf_moe_down_out;
                            let mut args: [*mut c_void; 13] = [
                                (&mut wc as *mut CUdeviceptr).cast(),
                                (&mut wu as *mut CUdeviceptr).cast(),
                                (&mut wr as *mut CUdeviceptr).cast(),
                                (&mut wo as *mut CUdeviceptr).cast(),
                                (&mut hb as *mut CUdeviceptr).cast(),
                                (&mut mq as *mut CUdeviceptr).cast(),
                                (&mut msc as *mut CUdeviceptr).cast(),
                                (&mut lut as *mut CUdeviceptr).cast(),
                                (&mut tw as *mut CUdeviceptr).cast(),
                                (&mut eo as *mut CUdeviceptr).cast(),
                                (&mut et as *mut CUdeviceptr).cast(),
                                (&mut es as *mut CUdeviceptr).cast(),
                                (&mut bo as *mut CUdeviceptr).cast(),
                            ];
                            self.launch(
                                self.fns.pf_moe_flist_down_grouped_tc,
                                (Q4_D / 64) as u32,
                                down_tile_slots,
                                256,
                                &mut args,
                            )?;
                        }
                        {
                            let mut md = pf_moe_down_out;
                            let mut so = pf_sh_out;
                            let mut sg = pf_sh_gate;
                            let mut bo = pf_branch;
                            let mut args: [*mut c_void; 4] = [
                                (&mut md as *mut CUdeviceptr).cast(),
                                (&mut so as *mut CUdeviceptr).cast(),
                                (&mut sg as *mut CUdeviceptr).cast(),
                                (&mut bo as *mut CUdeviceptr).cast(),
                            ];
                            self.launch(
                                self.fns.pf_moe_reduce8_shared,
                                (Q4_D / 256) as u32,
                                b as u32,
                                256,
                                &mut args,
                            )?;
                        }
                    }
                }
                has_prev_branch = true;
            }

            // Final HC norm + mix (folding L39 branch)
            run_pf_hc(&self.final_hc, pf_branch, pf_hc_inj)?;
            self.pos += b;
            chunk_tok_off += b;
            if let Some(df2) = &mut self.dflash2 {
                if let Some((src_r0, cap_rows)) = df2_tail {
                    df2.skip_prefix_positions(src_r0);
                    df2.commit_taps(cap_rows)?;
                } else {
                    df2.skip_prefix_positions(b);
                }
            }

            if is_last_chunk && compute_last_logits {
                // Keep last token's post-L39 `hc_hidden` in `self.d_hc` for MTP drafter!
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                            self.d_hc.ptr,
                            pf_hc + (((b - 1) * Q4_HC_D * 4) as u64),
                            Q4_HC_D * 4,
                            self.ctx.compute_stream,
                        ),
                        "DtoD(pf_last_hc)",
                    )?;
                }
                let last_x_ptr = pf_x + (((b - 1) * Q4_D * 4) as u64);
                self.gemv_dense(
                    &self.lm_head,
                    last_x_ptr,
                    self.d_logits.ptr,
                    Q4_VOCAB as i32,
                    Q4_D as i32,
                    0,
                )?;
                self.mask_think_open_if_forbidden(self.d_logits.ptr, 1)?;
                let mut lg = self.d_logits.ptr;
                let mut out = self.d_argmax.ptr;
                let mut args: [*mut c_void; 2] = [
                    (&mut lg as *mut CUdeviceptr).cast(),
                    (&mut out as *mut CUdeviceptr).cast(),
                ];
                self.launch(self.fns.argmax_vocab, 1, 1, 256, &mut args)?;
                let mut next_tok = 0i32;
                self.ctx.sync_compute()?;
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoH_v2)(
                            (&mut next_tok as *mut i32).cast(),
                            self.d_argmax.ptr,
                            4,
                        ),
                        "cuMemcpyDtoH(pf_argmax)",
                    )?;
                }
                last_next = next_tok as u32;
            } else {
                self.ctx.sync_compute()?;
            }
        }
        Ok(last_next)
    }

    // ========================================================================
    // Phase 3 (v2.4.3): Multi-Slot C = 1..=4 Weight-Sharing Decode (0-ULP == C=1)
    // ========================================================================

    #[allow(clippy::too_many_arguments)]
    fn gemv_c4(
        &self,
        w: CUdeviceptr,
        x: CUdeviceptr,
        y: CUdeviceptr,
        rows: i32,
        cols: i32,
        c_slots: i32,
        post_op: i32,
    ) -> Result<(), String> {
        let mut w = w;
        let mut x = x;
        let mut y = y;
        let mut r = rows;
        let mut c = cols;
        let mut cs = c_slots;
        let mut po = post_op;
        let mut args: [*mut c_void; 7] = [
            (&mut w as *mut CUdeviceptr).cast(),
            (&mut x as *mut CUdeviceptr).cast(),
            (&mut y as *mut CUdeviceptr).cast(),
            (&mut r as *mut i32).cast(),
            (&mut c as *mut i32).cast(),
            (&mut cs as *mut i32).cast(),
            (&mut po as *mut i32).cast(),
        ];
        if rows <= 512 && cols >= 2048 {
            self.launch(self.fns.bf16_gemv_small_c4, rows as u32, 1, 256, &mut args)
        } else {
            self.launch(
                self.fns.bf16_gemv_c4,
                (rows as u32).div_ceil(8),
                1,
                256,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn gemv_dense_c4(
        &self,
        w: &DenseWeight,
        x: CUdeviceptr,
        y: CUdeviceptr,
        rows: i32,
        cols: i32,
        c_slots: i32,
        post_op: i32,
    ) -> Result<(), String> {
        match w {
            DenseWeight::Bf16(buf) => self.gemv_c4(buf.ptr, x, y, rows, cols, c_slots, post_op),
            DenseWeight::Q8 { data, scales } => {
                let mut w_ptr = data.ptr;
                let mut sc_ptr = scales.ptr;
                let mut x = x;
                let mut y = y;
                let mut r = rows;
                let mut c = cols;
                let mut cs = c_slots;
                let mut po = post_op;
                let mut args: [*mut c_void; 8] = [
                    (&mut w_ptr as *mut CUdeviceptr).cast(),
                    (&mut sc_ptr as *mut CUdeviceptr).cast(),
                    (&mut x as *mut CUdeviceptr).cast(),
                    (&mut y as *mut CUdeviceptr).cast(),
                    (&mut r as *mut i32).cast(),
                    (&mut c as *mut i32).cast(),
                    (&mut cs as *mut i32).cast(),
                    (&mut po as *mut i32).cast(),
                ];
                self.launch(
                    self.fns.q8_gemv_c4,
                    (rows as u32).div_ceil(8),
                    1,
                    256,
                    &mut args,
                )
            }
        }
    }

    /// Initialize `n_slots` (`1..=4`) concurrent decode slots (Slot 0 reuses primary buffers;
    /// slots `1..n_slots` allocate isolated GDN/QSA/PLE state buffers).
    pub fn init_slots(&mut self, n_slots: usize) -> Result<(), String> {
        if !(1..=4).contains(&n_slots) {
            return Err(format!("Qwen4 init_slots supports 1..=4, got {n_slots}"));
        }
        let need_extra = n_slots - 1;
        while self.extra_slots.len() < need_extra {
            let mut gdn_conv = Vec::with_capacity(30);
            let mut gdn_ssm = Vec::with_capacity(30);
            let mut qsa_k = Vec::with_capacity(10);
            let mut qsa_v = Vec::with_capacity(10);
            let mut qsa_ks = Vec::with_capacity(10);
            let mut qsa_vs = Vec::with_capacity(10);
            let mut qsa_idx_ring = Vec::with_capacity(10);
            let mut qsa_idx_blk = Vec::with_capacity(10);
            let kv_bytes = self.max_ctx * 2 * 256 * if self.kv_int8 { 1 } else { 2 };
            let max_idx_blocks = (self.max_ctx >> 2) + 16;
            for layer in &self.layers {
                match &layer.attn {
                    AttnLayerGpu::Gdn { .. } => {
                        gdn_conv.push(DeviceBuf::alloc_zeroed(&self.ctx, 4 * 8192 * 4)?);
                        gdn_ssm.push(DeviceBuf::alloc_zeroed(&self.ctx, 32 * 128 * 128 * 4)?);
                    }
                    AttnLayerGpu::Qsa { .. } => {
                        qsa_k.push(DeviceBuf::alloc_zeroed(&self.ctx, kv_bytes)?);
                        qsa_v.push(DeviceBuf::alloc_zeroed(&self.ctx, kv_bytes)?);
                        qsa_idx_ring.push(DeviceBuf::alloc_zeroed(&self.ctx, 4 * 128 * 4)?);
                        qsa_idx_blk.push(DeviceBuf::alloc_zeroed(
                            &self.ctx,
                            max_idx_blocks * 128 * 2,
                        )?);
                        if self.kv_int8 {
                            qsa_ks
                                .push(Some(DeviceBuf::alloc_zeroed(&self.ctx, self.max_ctx * 4)?));
                            qsa_vs
                                .push(Some(DeviceBuf::alloc_zeroed(&self.ctx, self.max_ctx * 4)?));
                        } else {
                            qsa_ks.push(None);
                            qsa_vs.push(None);
                        }
                    }
                }
            }
            self.extra_slots.push(Q4SlotState {
                pos: 0,
                ple_prev1: Q4_PLE_EOS_ID,
                ple_prev2: Q4_PLE_EOS_ID,
                ple_conv_hist4: DeviceBuf::alloc_zeroed(&self.ctx, 4 * 8192 * 4)?,
                gdn_conv,
                gdn_ssm,
                qsa_k,
                qsa_v,
                qsa_ks,
                qsa_vs,
                qsa_idx_ring,
                qsa_idx_blk,
                mtp_k: None,
                mtp_v: None,
                mtp_ks: None,
                mtp_vs: None,
                mtp_idx_ring: None,
                d_step_meta: DeviceBuf::alloc_zeroed(&self.ctx, 8)?,
                d_hc: DeviceBuf::alloc_zeroed(&self.ctx, Q4_HC_D * 4)?,
            });
        }
        if self.mtp.is_some() {
            self.ensure_extra_slots_mtp_kv()?;
        }
        if n_slots > 1 {
            if self.pf_scratch.is_none() {
                self.pf_scratch = Some(Q4PrefillScratch::alloc(&self.ctx)?);
            }
            if self.d_logits_c4.is_none() {
                self.d_logits_c4 = Some(DeviceBuf::alloc_zeroed(&self.ctx, 4 * Q4_VOCAB * 4)?);
            }
            if self.d_argmax_c4.is_none() {
                self.d_argmax_c4 = Some(DeviceBuf::alloc_zeroed(&self.ctx, 4 * 4)?);
            }
        }
        Ok(())
    }

    pub(crate) fn ensure_extra_slots_mtp_kv(&mut self) -> Result<(), String> {
        let kv_bytes = self.max_ctx * 2 * 256 * if self.kv_int8 { 1 } else { 2 };
        for s in &mut self.extra_slots {
            if s.mtp_k.is_none() {
                s.mtp_k = Some(DeviceBuf::alloc_zeroed(&self.ctx, kv_bytes)?);
                s.mtp_v = Some(DeviceBuf::alloc_zeroed(&self.ctx, kv_bytes)?);
                s.mtp_idx_ring = Some(DeviceBuf::alloc_zeroed(&self.ctx, 4 * 128 * 4)?);
                if self.kv_int8 {
                    s.mtp_ks = Some(DeviceBuf::alloc_zeroed(&self.ctx, self.max_ctx * 4)?);
                    s.mtp_vs = Some(DeviceBuf::alloc_zeroed(&self.ctx, self.max_ctx * 4)?);
                }
            }
        }
        Ok(())
    }

    pub fn num_slots(&self) -> usize {
        1 + self.extra_slots.len()
    }

    fn swap_slot_state(&mut self, slot: usize) {
        if slot == 0 {
            return;
        }
        self.active_slot = if self.active_slot == 0 { slot } else { 0 };
        let s = &mut self.extra_slots[slot - 1];
        core::mem::swap(&mut self.pos, &mut s.pos);
        core::mem::swap(&mut self.ple_prev1, &mut s.ple_prev1);
        core::mem::swap(&mut self.ple_prev2, &mut s.ple_prev2);
        core::mem::swap(&mut self.d_hc, &mut s.d_hc);
        let mut gi = 0usize;
        let mut qi = 0usize;
        for layer in &mut self.layers {
            if let Some(ple) = &mut layer.ple {
                core::mem::swap(&mut ple.conv_hist4, &mut s.ple_conv_hist4);
            }
            match &mut layer.attn {
                AttnLayerGpu::Gdn {
                    conv_state,
                    ssm_state,
                    ..
                } => {
                    core::mem::swap(conv_state, &mut s.gdn_conv[gi]);
                    core::mem::swap(ssm_state, &mut s.gdn_ssm[gi]);
                    gi += 1;
                }
                AttnLayerGpu::Qsa {
                    k_cache,
                    v_cache,
                    k_scales,
                    v_scales,
                    idx_raw_k_ring,
                    idx_block_k,
                    ..
                } => {
                    core::mem::swap(k_cache, &mut s.qsa_k[qi]);
                    core::mem::swap(v_cache, &mut s.qsa_v[qi]);
                    core::mem::swap(k_scales, &mut s.qsa_ks[qi]);
                    core::mem::swap(v_scales, &mut s.qsa_vs[qi]);
                    core::mem::swap(idx_raw_k_ring, &mut s.qsa_idx_ring[qi]);
                    core::mem::swap(idx_block_k, &mut s.qsa_idx_blk[qi]);
                    qi += 1;
                }
            }
        }
        if let Some(mtp) = &mut self.mtp {
            if let AttnLayerGpu::Qsa {
                k_cache,
                v_cache,
                k_scales,
                v_scales,
                idx_raw_k_ring,
                ..
            } = &mut mtp.layer0.attn
            {
                if let (Some(mk), Some(mv), Some(mr)) =
                    (s.mtp_k.as_mut(), s.mtp_v.as_mut(), s.mtp_idx_ring.as_mut())
                {
                    core::mem::swap(k_cache, mk);
                    core::mem::swap(v_cache, mv);
                    core::mem::swap(k_scales, &mut s.mtp_ks);
                    core::mem::swap(v_scales, &mut s.mtp_vs);
                    core::mem::swap(idx_raw_k_ring, mr);
                }
            }
        }
    }

    /// Reset slot `slot` (`0..num_slots()`) and run Batched Blackwell TC Prefill on `tokens`.
    pub fn prefill_slot(&mut self, slot: usize, tokens: &[u32]) -> Result<u32, String> {
        if slot >= self.num_slots() {
            return Err(format!(
                "slot {slot} out of range (num_slots={})",
                self.num_slots()
            ));
        }
        if let Some(df2) = &mut self.dflash2 {
            let _ = df2.select_seq(slot);
        }
        self.swap_slot_state(slot);
        let res = self
            .reset()
            .and_then(|_| self.forward_prefill(tokens, true));
        self.swap_slot_state(slot);
        if let Some(df2) = &mut self.dflash2 {
            let _ = df2.select_seq(0);
        }
        res
    }

    /// Weight-sharing Multi-Slot decode step for `C in 1..=4` concurrent slots (`0-ULP == C=1`).
    pub fn forward_batch_decode(&mut self, slot_toks: &[u32]) -> Result<Vec<u32>, String> {
        let slots: Vec<usize> = (0..slot_toks.len()).collect();
        self.forward_batch_decode_slots(&slots, slot_toks)
    }

    /// Weight-sharing Multi-Slot decode step for an arbitrary subset `slots` (`1..=4`, `0-ULP == C=1`),
    /// keeping per-slot `Qwen4DFlash2Drafter` KV rings synchronized when `CurveK` chooses `k* = 0`.
    pub fn forward_batch_decode_slots(
        &mut self,
        slots: &[usize],
        slot_toks: &[u32],
    ) -> Result<Vec<u32>, String> {
        let c = slot_toks.len();
        if c == 0 {
            return Ok(Vec::new());
        }
        if slots.len() != c {
            return Err("forward_batch_decode_slots: slots.len() != slot_toks.len()".into());
        }
        if c == 1 {
            let sl = slots[0];
            if sl == 0 {
                return Ok(vec![self.forward_token(slot_toks[0], true)?]);
            }
            if let Some(df2) = &mut self.dflash2 {
                let _ = df2.select_seq(sl);
            }
            self.swap_slot_state(sl);
            let res = self.forward_token(slot_toks[0], true);
            self.swap_slot_state(sl);
            if let Some(df2) = &mut self.dflash2 {
                let _ = df2.select_seq(0);
            }
            return Ok(vec![res?]);
        }
        if c > 4 || slots.iter().any(|&s| s >= self.num_slots()) {
            return Err(format!(
                "forward_batch_decode_slots: C={c}, num_slots={}",
                self.num_slots()
            ));
        }
        let c_i32 = c as i32;

        // 1. Update per-slot PLE state & upload [C, 2048] PLE embeddings + per-slot step_meta
        let (m, head_sizes, head_offsets, fp8_lut) = {
            let ple = self.layers[1].ple.as_ref().ok_or("missing L1 PLE")?;
            (
                ple.multipliers,
                ple.head_sizes,
                ple.head_offsets,
                ple.fp8_lut,
            )
        };
        let mut ple_host = vec![0.0f32; c * Q4_D];
        let mut meta_ptrs = [0u64; 4];
        for (i, &sl) in slots.iter().enumerate() {
            let tok = slot_toks[i];
            let (s0, s1, s2, cur_pos, mptr) = if sl == 0 {
                let s0 = tok as i64;
                let s1 = self.ple_prev1;
                let s2 = self.ple_prev2;
                self.ple_prev2 = self.ple_prev1;
                self.ple_prev1 = s0;
                let p = self.pos;
                self.pos += 1;
                (s0, s1, s2, p, self.d_step_meta.ptr)
            } else {
                let st = &mut self.extra_slots[sl - 1];
                let s0 = tok as i64;
                let s1 = st.ple_prev1;
                let s2 = st.ple_prev2;
                st.ple_prev2 = st.ple_prev1;
                st.ple_prev1 = s0;
                let p = st.pos;
                st.pos += 1;
                (s0, s1, s2, p, st.d_step_meta.ptr)
            };
            if cur_pos >= self.max_ctx {
                return Err(format!(
                    "slot {sl} pos {cur_pos} >= max_ctx {}",
                    self.max_ctx
                ));
            }
            meta_ptrs[i] = mptr;
            let meta = [tok as i32, cur_pos as i32];
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyHtoD_v2)(mptr, meta.as_ptr().cast(), 8),
                    "cuMemcpyHtoD(slot_meta)",
                )?;
            }
            let dst = &mut ple_host[i * Q4_D..(i + 1) * Q4_D];
            for h in 0..16usize {
                let mixed = if h < 8 {
                    s0.wrapping_mul(m[0]) ^ s1.wrapping_mul(m[1])
                } else {
                    s0.wrapping_mul(m[0]) ^ s1.wrapping_mul(m[1]) ^ s2.wrapping_mul(m[2])
                };
                let gid = mixed.rem_euclid(head_sizes[h]) + head_offsets[h];
                let shard_idx = (gid / Q4_PLE_SHARD_ROWS) as usize;
                let row_idx = (gid % Q4_PLE_SHARD_ROWS) as usize;
                let key = &self.layers[1].ple.as_ref().unwrap().shard_keys[shard_idx];
                let tv = self
                    .sharded
                    .get(key)
                    .ok_or_else(|| format!("missing {key}"))?;
                if tv.dtype == "F8_E4M3" {
                    let row_u8 = &tv.data[row_idx * 128..(row_idx + 1) * 128];
                    for j in 0..128 {
                        dst[h * 128 + j] = fp8_lut[row_u8[j] as usize];
                    }
                } else {
                    let row_u16 = &tv.as_u16_slice()[row_idx * 128..(row_idx + 1) * 128];
                    for j in 0..128 {
                        dst[h * 128 + j] = f32::from_bits((row_u16[j] as u32) << 16);
                    }
                }
            }
        }

        let pf = self.pf_scratch.as_ref().ok_or("init_slots not called")?;
        let pf_hc = pf.hc.ptr;
        let pf_hc_norm = pf.hc_norm.ptr;
        let pf_hc_low = pf.hc_low.ptr;
        let pf_hc_up = pf.hc_up.ptr;
        let pf_hc_inj = pf.hc_inj.ptr;
        let pf_x = pf.x.ptr;
        let pf_branch = pf.branch.ptr;
        let pf_ple_emb = pf.ple_emb.ptr;
        let pf_ple_key = pf.ple_key.ptr;
        let pf_ple_val = pf.ple_val.ptr;
        let pf_qkv = pf.qkv.ptr;
        let pf_z = pf.z.ptr;
        let pf_a = pf.a.ptr;
        let pf_b = pf.b.ptr;
        let pf_attn_out = pf.attn_out.ptr;
        let pf_q_rot = pf.q_rot.ptr;
        let pf_q_gate = pf.q_gate.ptr;
        let pf_k_tmp = pf.k_tmp.ptr;
        let pf_v_tmp = pf.v_tmp.ptr;
        let pf_router_logits = pf.router_logits.ptr;
        let pf_top8_ids = pf.top8_ids.ptr;
        let pf_top8_w = pf.top8_w.ptr;
        let pf_exp_offsets = pf.exp_offsets.ptr;
        let pf_exp_tok_idx = pf.exp_tok_idx.ptr;
        let pf_exp_slot_idx = pf.exp_slot_idx.ptr;
        let pf_moe_mid = pf.moe_mid.ptr;
        let pf_moe_down_out = pf.moe_down_out.ptr;
        let pf_flist_xq = pf.flist_xq.ptr;
        let pf_flist_xsc = pf.flist_xsc.ptr;
        let pf_sh_g = pf.sh_g.ptr;
        let pf_sh_u = pf.sh_u.ptr;
        let pf_sh_mid = pf.sh_mid.ptr;
        let pf_sh_out = pf.sh_out.ptr;
        let pf_sh_gate = pf.sh_gate.ptr;
        let logits_c4 = self.d_logits_c4.as_ref().ok_or("missing d_logits_c4")?.ptr;
        let argmax_c4 = self.d_argmax_c4.as_ref().ok_or("missing d_argmax_c4")?.ptr;

        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyHtoD_v2)(pf_ple_emb, ple_host.as_ptr().cast(), c * Q4_D * 4),
                "cuMemcpyHtoD(c4_ple_emb)",
            )?;
        }

        // 2. Embed each slot into pf_hc[s, 8192]
        for (s, &mptr) in meta_ptrs.iter().enumerate().take(c) {
            let mut emb = self.embed_tokens.dev_ptr();
            let mut meta = mptr;
            let mut out = pf_hc + (s * Q4_HC_D * 4) as u64;
            let mut args: [*mut c_void; 3] = [
                (&mut emb as *mut CUdeviceptr).cast(),
                (&mut meta as *mut CUdeviceptr).cast(),
                (&mut out as *mut CUdeviceptr).cast(),
            ];
            self.launch(self.fns.embed_hc4, (Q4_D / 256) as u32, 1, 256, &mut args)?;
        }

        let run_hc_c4 = |hc: &HyperConnGpu, fold_branch: bool| -> Result<(), String> {
            for s in 0..c {
                let mut st = pf_hc + (s * Q4_HC_D * 4) as u64;
                let mut br = if fold_branch {
                    pf_branch + (s * Q4_D * 4) as u64
                } else {
                    0
                };
                let mut ij = if fold_branch {
                    pf_hc_inj + (s * 4 * 4) as u64
                } else {
                    0
                };
                let mut gm = hc.hc_norm.ptr;
                let mut dst = pf_hc_norm + (s * Q4_HC_D * 4) as u64;
                let mut zc = self.zero_centered;
                let mut a: [*mut c_void; 6] = [
                    (&mut st as *mut CUdeviceptr).cast(),
                    (&mut br as *mut CUdeviceptr).cast(),
                    (&mut ij as *mut CUdeviceptr).cast(),
                    (&mut gm as *mut CUdeviceptr).cast(),
                    (&mut dst as *mut CUdeviceptr).cast(),
                    (&mut zc as *mut i32).cast(),
                ];
                self.launch(self.fns.hc_norm4, 4, 1, 256, &mut a)?;
            }
            self.gemv_c4(
                hc.mix_down.ptr,
                pf_hc_norm,
                pf_hc_low,
                Q4_HC_LOW as i32,
                Q4_HC_D as i32,
                c_i32,
                1,
            )?;
            self.gemv_c4(
                hc.mix_up.ptr,
                pf_hc_low,
                pf_hc_up,
                Q4_HC_D as i32,
                Q4_HC_LOW as i32,
                c_i32,
                2,
            )?;
            if let Some(inj_w) = &hc.block_inj {
                self.gemv_c4(
                    inj_w.ptr,
                    pf_hc_norm,
                    pf_hc_inj,
                    4,
                    Q4_HC_D as i32,
                    c_i32,
                    0,
                )?;
            }
            for s in 0..c {
                let mut hn = pf_hc_norm + (s * Q4_HC_D * 4) as u64;
                let mut up = pf_hc_up + (s * Q4_HC_D * 4) as u64;
                let mut out = pf_x + (s * Q4_D * 4) as u64;
                let mut a: [*mut c_void; 3] = [
                    (&mut hn as *mut CUdeviceptr).cast(),
                    (&mut up as *mut CUdeviceptr).cast(),
                    (&mut out as *mut CUdeviceptr).cast(),
                ];
                self.launch(self.fns.hc_mix4, (Q4_D / 256) as u32, 1, 256, &mut a)?;
            }
            Ok(())
        };

        let max_tile_slots = (c * Q4_TOP_K).min(Q4_EXP) as u32;
        let mut gi = 0usize;
        let mut qi = 0usize;
        for l in 0..Q4_LAYERS {
            run_hc_c4(&self.layers[l].attn_hc, l > 0)?;
            if let Some(df2) = &self.dflash2 {
                df2.maybe_record_layer_tap(l, false, pf_hc, pf_hc_norm, pf_x, 0, c)?;
            }

            // Layer 1 PLE
            if let Some(ple) = &self.layers[l].ple {
                self.gemv_c4(
                    ple.key_proj.ptr,
                    pf_ple_emb,
                    pf_ple_key,
                    Q4_HC_D as i32,
                    Q4_D as i32,
                    c_i32,
                    0,
                )?;
                self.gemv_c4(
                    ple.value_proj.ptr,
                    pf_ple_emb,
                    pf_ple_val,
                    Q4_D as i32,
                    Q4_D as i32,
                    c_i32,
                    0,
                )?;
                for (s, &mptr) in meta_ptrs.iter().enumerate().take(c) {
                    let sl = slots[s];
                    let mut hc = pf_hc + (s * Q4_HC_D * 4) as u64;
                    let mut kr = pf_ple_key + (s * Q4_HC_D * 4) as u64;
                    let mut vr = pf_ple_val + (s * Q4_D * 4) as u64;
                    let mut nk = ple.norm_key.ptr;
                    let mut nq = ple.norm_query.ptr;
                    let mut nc = ple.norm_conv.ptr;
                    let mut cw = ple.conv_w.ptr;
                    let mut ch = if sl == 0 {
                        ple.conv_hist4.ptr
                    } else {
                        self.extra_slots[sl - 1].ple_conv_hist4.ptr
                    };
                    let mut sm = mptr;
                    let mut zc = self.zero_centered;
                    let mut a: [*mut c_void; 10] = [
                        (&mut hc as *mut CUdeviceptr).cast(),
                        (&mut kr as *mut CUdeviceptr).cast(),
                        (&mut vr as *mut CUdeviceptr).cast(),
                        (&mut nk as *mut CUdeviceptr).cast(),
                        (&mut nq as *mut CUdeviceptr).cast(),
                        (&mut nc as *mut CUdeviceptr).cast(),
                        (&mut cw as *mut CUdeviceptr).cast(),
                        (&mut ch as *mut CUdeviceptr).cast(),
                        (&mut sm as *mut CUdeviceptr).cast(),
                        (&mut zc as *mut i32).cast(),
                    ];
                    self.launch(self.fns.ple_gate_conv, 4, 1, 256, &mut a)?;
                }
            }

            // Attention
            match &self.layers[l].attn {
                AttnLayerGpu::Gdn {
                    in_proj_qkv,
                    in_proj_z,
                    in_proj_a,
                    in_proj_b,
                    conv_w,
                    a_log,
                    dt_bias,
                    norm_w,
                    out_proj,
                    conv_state,
                    ssm_state,
                } => {
                    self.gemv_dense_c4(in_proj_qkv, pf_x, pf_qkv, 8192, Q4_D as i32, c_i32, 0)?;
                    self.gemv_dense_c4(in_proj_z, pf_x, pf_z, 4096, Q4_D as i32, c_i32, 0)?;
                    self.gemv_c4(in_proj_a.ptr, pf_x, pf_a, 32, Q4_D as i32, c_i32, 0)?;
                    self.gemv_c4(in_proj_b.ptr, pf_x, pf_b, 32, Q4_D as i32, c_i32, 0)?;
                    for (s, &mptr) in meta_ptrs.iter().enumerate().take(c) {
                        let sl = slots[s];
                        let mut qkv = pf_qkv + (s * 8192 * 4) as u64;
                        let mut z = pf_z + (s * 4096 * 4) as u64;
                        let mut a = pf_a + (s * 32 * 4) as u64;
                        let mut b = pf_b + (s * 32 * 4) as u64;
                        let mut cw = conv_w.ptr;
                        let mut al = a_log.ptr;
                        let mut db = dt_bias.ptr;
                        let mut nw = norm_w.ptr;
                        let mut cs = if sl == 0 {
                            conv_state.ptr
                        } else {
                            self.extra_slots[sl - 1].gdn_conv[gi].ptr
                        };
                        let mut ss = if sl == 0 {
                            ssm_state.ptr
                        } else {
                            self.extra_slots[sl - 1].gdn_ssm[gi].ptr
                        };
                        let mut out = pf_attn_out + (s * 4096 * 4) as u64;
                        let mut sm = mptr;
                        let mut args: [*mut c_void; 12] = [
                            (&mut qkv as *mut CUdeviceptr).cast(),
                            (&mut z as *mut CUdeviceptr).cast(),
                            (&mut a as *mut CUdeviceptr).cast(),
                            (&mut b as *mut CUdeviceptr).cast(),
                            (&mut cw as *mut CUdeviceptr).cast(),
                            (&mut al as *mut CUdeviceptr).cast(),
                            (&mut db as *mut CUdeviceptr).cast(),
                            (&mut nw as *mut CUdeviceptr).cast(),
                            (&mut cs as *mut CUdeviceptr).cast(),
                            (&mut ss as *mut CUdeviceptr).cast(),
                            (&mut out as *mut CUdeviceptr).cast(),
                            (&mut sm as *mut CUdeviceptr).cast(),
                        ];
                        self.launch(self.fns.gdn_decode_step, 32, 1, 256, &mut args)?;
                    }
                    self.gemv_dense_c4(
                        out_proj,
                        pf_attn_out,
                        pf_branch,
                        Q4_D as i32,
                        4096,
                        c_i32,
                        0,
                    )?;
                    gi += 1;
                }
                AttnLayerGpu::Qsa {
                    q_proj,
                    k_proj,
                    v_proj,
                    q_norm,
                    k_norm,
                    o_proj,
                    k_cache,
                    v_cache,
                    k_scales,
                    v_scales,
                    index_qk_proj,
                    idx_q_norm,
                    idx_k_norm,
                    idx_raw_k_ring,
                    idx_block_k,
                } => {
                    self.gemv_dense_c4(q_proj, pf_x, pf_qkv, 8192, Q4_D as i32, c_i32, 0)?;
                    self.gemv_dense_c4(k_proj, pf_x, pf_k_tmp, 512, Q4_D as i32, c_i32, 0)?;
                    self.gemv_dense_c4(v_proj, pf_x, pf_v_tmp, 512, Q4_D as i32, c_i32, 0)?;
                    let pf_idx_c4 = pf_z; // [C, 640] f32 inside dead [B, 4096] f32!
                    if let Some(idx_proj) = index_qk_proj {
                        self.gemv_dense_c4(idx_proj, pf_x, pf_idx_c4, 640, Q4_D as i32, c_i32, 0)?;
                    }
                    for (s, &mptr) in meta_ptrs.iter().enumerate().take(c) {
                        let sl = slots[s];
                        let mut qp = pf_qkv + (s * 8192 * 4) as u64;
                        let mut kp = pf_k_tmp + (s * 512 * 4) as u64;
                        let mut vp = pf_v_tmp + (s * 512 * 4) as u64;
                        let mut qn = q_norm.ptr;
                        let mut kn = k_norm.ptr;
                        let mut ifr = self.inv_freq32.ptr;
                        let mut qo = pf_q_rot + (s * 4096 * 4) as u64;
                        let mut qg = pf_q_gate + (s * 4096 * 4) as u64;
                        let mut kc = if sl == 0 {
                            k_cache.ptr
                        } else {
                            self.extra_slots[sl - 1].qsa_k[qi].ptr
                        };
                        let mut vc = if sl == 0 {
                            v_cache.ptr
                        } else {
                            self.extra_slots[sl - 1].qsa_v[qi].ptr
                        };
                        let mut ks = if sl == 0 {
                            k_scales.as_ref().map(|b| b.ptr).unwrap_or(0)
                        } else {
                            self.extra_slots[sl - 1].qsa_ks[qi]
                                .as_ref()
                                .map(|b| b.ptr)
                                .unwrap_or(0)
                        };
                        let mut vs = if sl == 0 {
                            v_scales.as_ref().map(|b| b.ptr).unwrap_or(0)
                        } else {
                            self.extra_slots[sl - 1].qsa_vs[qi]
                                .as_ref()
                                .map(|b| b.ptr)
                                .unwrap_or(0)
                        };
                        let mut sm = mptr;
                        let mut ki8 = if self.kv_int8 { 1i32 } else { 0i32 };
                        let mut zc = self.zero_centered;
                        let mut args: [*mut c_void; 15] = [
                            (&mut qp as *mut CUdeviceptr).cast(),
                            (&mut kp as *mut CUdeviceptr).cast(),
                            (&mut vp as *mut CUdeviceptr).cast(),
                            (&mut qn as *mut CUdeviceptr).cast(),
                            (&mut kn as *mut CUdeviceptr).cast(),
                            (&mut ifr as *mut CUdeviceptr).cast(),
                            (&mut qo as *mut CUdeviceptr).cast(),
                            (&mut qg as *mut CUdeviceptr).cast(),
                            (&mut kc as *mut CUdeviceptr).cast(),
                            (&mut vc as *mut CUdeviceptr).cast(),
                            (&mut ks as *mut CUdeviceptr).cast(),
                            (&mut vs as *mut CUdeviceptr).cast(),
                            (&mut sm as *mut CUdeviceptr).cast(),
                            (&mut ki8 as *mut i32).cast(),
                            (&mut zc as *mut i32).cast(),
                        ];
                        self.launch(self.fns.qsa_norm_rope_kv_write, 18, 1, 256, &mut args)?;
                        let mut sel_ptr: CUdeviceptr = 0;
                        if let (Some(_), Some(iqn), Some(ikn)) =
                            (index_qk_proj, idx_q_norm, idx_k_norm)
                        {
                            let mut ip = pf_idx_c4 + (s * 640 * 4) as u64;
                            let mut qnw = iqn.ptr;
                            let mut knw = ikn.ptr;
                            let mut iqo = self.d_idx_q.ptr;
                            let mut irk = if sl == 0 {
                                idx_raw_k_ring.ptr
                            } else {
                                self.extra_slots[sl - 1].qsa_idx_ring[qi].ptr
                            };
                            let mut ibk = if sl == 0 {
                                idx_block_k.ptr
                            } else {
                                self.extra_slots[sl - 1].qsa_idx_blk[qi].ptr
                            };
                            let mut ia: [*mut c_void; 9] = [
                                (&mut ip as *mut CUdeviceptr).cast(),
                                (&mut qnw as *mut CUdeviceptr).cast(),
                                (&mut knw as *mut CUdeviceptr).cast(),
                                (&mut ifr as *mut CUdeviceptr).cast(),
                                (&mut sm as *mut CUdeviceptr).cast(),
                                (&mut zc as *mut i32).cast(),
                                (&mut iqo as *mut CUdeviceptr).cast(),
                                (&mut irk as *mut CUdeviceptr).cast(),
                                (&mut ibk as *mut CUdeviceptr).cast(),
                            ];
                            self.launch(self.fns.qsa_idx_prep_decode, 5, 1, 128, &mut ia)?;
                            let max_blocks = (self.max_ctx >> 2) + 16;
                            let score_ctas = (max_blocks.div_ceil(8)).min(256) as u32;
                            let mut isc = self.d_idx_scores.ptr;
                            let mut sa: [*mut c_void; 4] = [
                                (&mut iqo as *mut CUdeviceptr).cast(),
                                (&mut ibk as *mut CUdeviceptr).cast(),
                                (&mut sm as *mut CUdeviceptr).cast(),
                                (&mut isc as *mut CUdeviceptr).cast(),
                            ];
                            self.launch(
                                self.fns.qsa_score_blocks_decode,
                                score_ctas,
                                1,
                                256,
                                &mut sa,
                            )?;
                            let mut sp_zero = 0i32;
                            let mut mstride = max_blocks as i32;
                            let mut sb = self.d_sel_blocks.ptr;
                            let mut ra: [*mut c_void; 5] = [
                                (&mut isc as *mut CUdeviceptr).cast(),
                                (&mut sm as *mut CUdeviceptr).cast(),
                                (&mut sp_zero as *mut i32).cast(),
                                (&mut mstride as *mut i32).cast(),
                                (&mut sb as *mut CUdeviceptr).cast(),
                            ];
                            self.launch(self.fns.qsa_select_top512_radix, 1, 1, 256, &mut ra)?;
                            sel_ptr = self.d_sel_blocks.ptr;
                        }
                        let mut so = self.d_qsa_split_out.ptr;
                        let mut sml = self.d_qsa_split_ml.ptr;
                        let mut a2: [*mut c_void; 10] = [
                            (&mut qo as *mut CUdeviceptr).cast(),
                            (&mut kc as *mut CUdeviceptr).cast(),
                            (&mut vc as *mut CUdeviceptr).cast(),
                            (&mut ks as *mut CUdeviceptr).cast(),
                            (&mut vs as *mut CUdeviceptr).cast(),
                            (&mut so as *mut CUdeviceptr).cast(),
                            (&mut sml as *mut CUdeviceptr).cast(),
                            (&mut sm as *mut CUdeviceptr).cast(),
                            (&mut ki8 as *mut i32).cast(),
                            (&mut sel_ptr as *mut CUdeviceptr).cast(),
                        ];
                        self.launch(self.fns.qsa_attn_decode, 2, 32, 256, &mut a2)?;
                        let mut out = pf_attn_out + (s * 4096 * 4) as u64;
                        let mut a3: [*mut c_void; 4] = [
                            (&mut so as *mut CUdeviceptr).cast(),
                            (&mut sml as *mut CUdeviceptr).cast(),
                            (&mut qg as *mut CUdeviceptr).cast(),
                            (&mut out as *mut CUdeviceptr).cast(),
                        ];
                        self.launch(self.fns.qsa_attn_reduce, 16, 1, 256, &mut a3)?;
                    }
                    self.gemv_dense_c4(
                        o_proj,
                        pf_attn_out,
                        pf_branch,
                        Q4_D as i32,
                        4096,
                        c_i32,
                        0,
                    )?;
                    qi += 1;
                }
            }

            // MLP HC + Router + Shared Expert + Grouped `0-ULP` MoE across `c` slots
            run_hc_c4(&self.layers[l].mlp_hc, true)?;
            if let Some(df2) = &self.dflash2 {
                df2.maybe_record_layer_tap(l, true, pf_hc, pf_hc_norm, pf_x, 0, c)?;
            }
            let layer = &self.layers[l];
            self.gemv_c4(
                layer.router_gate.ptr,
                pf_x,
                pf_router_logits,
                Q4_EXP as i32,
                Q4_D as i32,
                c_i32,
                0,
            )?;
            self.gemv_dense_c4(
                &layer.shared_gate_proj,
                pf_x,
                pf_sh_g,
                Q4_MOE_FF as i32,
                Q4_D as i32,
                c_i32,
                0,
            )?;
            self.gemv_dense_c4(
                &layer.shared_up_proj,
                pf_x,
                pf_sh_u,
                Q4_MOE_FF as i32,
                Q4_D as i32,
                c_i32,
                0,
            )?;
            self.gemv_c4(
                layer.shared_gate.ptr,
                pf_x,
                pf_sh_gate,
                1,
                Q4_D as i32,
                c_i32,
                0,
            )?;
            {
                let mut rl = pf_router_logits;
                let mut ids = pf_top8_ids;
                let mut ws = pf_top8_w;
                let mut ar: [*mut c_void; 3] = [
                    (&mut rl as *mut CUdeviceptr).cast(),
                    (&mut ids as *mut CUdeviceptr).cast(),
                    (&mut ws as *mut CUdeviceptr).cast(),
                ];
                self.launch(self.fns.pf_moe_router_top8, c as u32, 1, 256, &mut ar)?;
                let mut g = pf_sh_g;
                let mut u = pf_sh_u;
                let mut o = pf_sh_mid;
                let mut asw: [*mut c_void; 3] = [
                    (&mut g as *mut CUdeviceptr).cast(),
                    (&mut u as *mut CUdeviceptr).cast(),
                    (&mut o as *mut CUdeviceptr).cast(),
                ];
                self.launch(self.fns.pf_shared_swiglu, 2, c as u32, 256, &mut asw)?;
            }
            self.gemv_dense_c4(
                &layer.shared_down_proj,
                pf_sh_mid,
                pf_sh_out,
                Q4_D as i32,
                Q4_MOE_FF as i32,
                c_i32,
                0,
            )?;

            match &layer.moe {
                MoeWeightsGpu::Fp8 {
                    gate_up,
                    gate_up_sc,
                    down,
                    down_sc,
                } => {
                    {
                        let mut ids = pf_top8_ids;
                        let mut eo = pf_exp_offsets;
                        let mut et = pf_exp_tok_idx;
                        let mut es = pf_exp_slot_idx;
                        let mut pairs = (c * Q4_TOP_K) as i32;
                        let mut ags: [*mut c_void; 5] = [
                            (&mut ids as *mut CUdeviceptr).cast(),
                            (&mut eo as *mut CUdeviceptr).cast(),
                            (&mut et as *mut CUdeviceptr).cast(),
                            (&mut es as *mut CUdeviceptr).cast(),
                            (&mut pairs as *mut i32).cast(),
                        ];
                        self.launch(self.fns.pf_moe_group_sort, 1, 1, 256, &mut ags)?;
                    }
                    {
                        let mut gu = gate_up.dev_ptr();
                        let mut gus = gate_up_sc.dev_ptr();
                        let mut x = pf_x;
                        let mut eo = pf_exp_offsets;
                        let mut et = pf_exp_tok_idx;
                        let mut es = pf_exp_slot_idx;
                        let mut mid = pf_moe_mid;
                        let mut a1: [*mut c_void; 7] = [
                            (&mut gu as *mut CUdeviceptr).cast(),
                            (&mut gus as *mut CUdeviceptr).cast(),
                            (&mut x as *mut CUdeviceptr).cast(),
                            (&mut eo as *mut CUdeviceptr).cast(),
                            (&mut et as *mut CUdeviceptr).cast(),
                            (&mut es as *mut CUdeviceptr).cast(),
                            (&mut mid as *mut CUdeviceptr).cast(),
                        ];
                        self.launch(
                            self.fns.vf_moe_fp8_up_grouped,
                            (Q4_MOE_FF / 8) as u32,
                            max_tile_slots,
                            256,
                            &mut a1,
                        )?;
                    }
                    {
                        let mut dn = down.dev_ptr();
                        let mut dns = down_sc.dev_ptr();
                        let mut mid = pf_moe_mid;
                        let mut eo = pf_exp_offsets;
                        let mut et = pf_exp_tok_idx;
                        let mut es = pf_exp_slot_idx;
                        let mut bp = pf_moe_down_out;
                        let mut a2: [*mut c_void; 7] = [
                            (&mut dn as *mut CUdeviceptr).cast(),
                            (&mut dns as *mut CUdeviceptr).cast(),
                            (&mut mid as *mut CUdeviceptr).cast(),
                            (&mut eo as *mut CUdeviceptr).cast(),
                            (&mut et as *mut CUdeviceptr).cast(),
                            (&mut es as *mut CUdeviceptr).cast(),
                            (&mut bp as *mut CUdeviceptr).cast(),
                        ];
                        self.launch(
                            self.fns.vf_moe_fp8_down_grouped,
                            (Q4_D / 8) as u32,
                            max_tile_slots,
                            256,
                            &mut a2,
                        )?;
                    }
                    {
                        let mut bp = pf_moe_down_out;
                        let mut tw = pf_top8_w;
                        let mut ti = pf_top8_ids;
                        let mut sc2_null: CUdeviceptr = 0;
                        let mut so = pf_sh_out;
                        let mut sg = pf_sh_gate;
                        let mut bo = pf_branch;
                        let mut a3: [*mut c_void; 7] = [
                            (&mut bp as *mut CUdeviceptr).cast(),
                            (&mut tw as *mut CUdeviceptr).cast(),
                            (&mut ti as *mut CUdeviceptr).cast(),
                            (&mut sc2_null as *mut CUdeviceptr).cast(),
                            (&mut so as *mut CUdeviceptr).cast(),
                            (&mut sg as *mut CUdeviceptr).cast(),
                            (&mut bo as *mut CUdeviceptr).cast(),
                        ];
                        self.launch(
                            self.fns.vf_moe_reduce8_shared,
                            (Q4_D / 256) as u32,
                            c as u32,
                            256,
                            &mut a3,
                        )?;
                    }
                }
                MoeWeightsGpu::Nvfp4 {
                    gate_up,
                    gate_up_sc,
                    gate_up_sc2,
                    down,
                    down_sc,
                    down_sc2,
                } => {
                    {
                        let mut ids = pf_top8_ids;
                        let mut eo = pf_exp_offsets;
                        let mut et = pf_exp_tok_idx;
                        let mut es = pf_exp_slot_idx;
                        let mut pairs = (c * Q4_TOP_K) as i32;
                        let mut ags: [*mut c_void; 5] = [
                            (&mut ids as *mut CUdeviceptr).cast(),
                            (&mut eo as *mut CUdeviceptr).cast(),
                            (&mut et as *mut CUdeviceptr).cast(),
                            (&mut es as *mut CUdeviceptr).cast(),
                            (&mut pairs as *mut i32).cast(),
                        ];
                        self.launch(self.fns.pf_moe_group_sort, 1, 1, 256, &mut ags)?;
                    }
                    {
                        let mut gu = gate_up.dev_ptr();
                        let mut gus = gate_up_sc.dev_ptr();
                        let mut gus2 = gate_up_sc2.dev_ptr();
                        let mut x = pf_x;
                        let mut eo = pf_exp_offsets;
                        let mut et = pf_exp_tok_idx;
                        let mut es = pf_exp_slot_idx;
                        let mut mid = pf_moe_mid;
                        let mut a1: [*mut c_void; 8] = [
                            (&mut gu as *mut CUdeviceptr).cast(),
                            (&mut gus as *mut CUdeviceptr).cast(),
                            (&mut gus2 as *mut CUdeviceptr).cast(),
                            (&mut x as *mut CUdeviceptr).cast(),
                            (&mut eo as *mut CUdeviceptr).cast(),
                            (&mut et as *mut CUdeviceptr).cast(),
                            (&mut es as *mut CUdeviceptr).cast(),
                            (&mut mid as *mut CUdeviceptr).cast(),
                        ];
                        self.launch(
                            self.fns.vf_moe_nvfp4_up_grouped,
                            (Q4_MOE_FF / 8) as u32,
                            max_tile_slots,
                            256,
                            &mut a1,
                        )?;
                    }
                    {
                        let mut dn = down.dev_ptr();
                        let mut dns = down_sc.dev_ptr();
                        let mut mid = pf_moe_mid;
                        let mut eo = pf_exp_offsets;
                        let mut et = pf_exp_tok_idx;
                        let mut es = pf_exp_slot_idx;
                        let mut bp = pf_moe_down_out;
                        let mut a2: [*mut c_void; 7] = [
                            (&mut dn as *mut CUdeviceptr).cast(),
                            (&mut dns as *mut CUdeviceptr).cast(),
                            (&mut mid as *mut CUdeviceptr).cast(),
                            (&mut eo as *mut CUdeviceptr).cast(),
                            (&mut et as *mut CUdeviceptr).cast(),
                            (&mut es as *mut CUdeviceptr).cast(),
                            (&mut bp as *mut CUdeviceptr).cast(),
                        ];
                        self.launch(
                            self.fns.vf_moe_nvfp4_down_grouped,
                            (Q4_D / 8) as u32,
                            max_tile_slots,
                            256,
                            &mut a2,
                        )?;
                    }
                    {
                        let mut bp = pf_moe_down_out;
                        let mut tw = pf_top8_w;
                        let mut ti = pf_top8_ids;
                        let mut dsc2 = down_sc2.dev_ptr();
                        let mut so = pf_sh_out;
                        let mut sg = pf_sh_gate;
                        let mut bo = pf_branch;
                        let mut a3: [*mut c_void; 7] = [
                            (&mut bp as *mut CUdeviceptr).cast(),
                            (&mut tw as *mut CUdeviceptr).cast(),
                            (&mut ti as *mut CUdeviceptr).cast(),
                            (&mut dsc2 as *mut CUdeviceptr).cast(),
                            (&mut so as *mut CUdeviceptr).cast(),
                            (&mut sg as *mut CUdeviceptr).cast(),
                            (&mut bo as *mut CUdeviceptr).cast(),
                        ];
                        self.launch(
                            self.fns.vf_moe_reduce8_shared,
                            (Q4_D / 256) as u32,
                            c as u32,
                            256,
                            &mut a3,
                        )?;
                    }
                }
                MoeWeightsGpu::Flist {
                    w13_codes,
                    w13_u8_scales,
                    w13_row_scales,
                    w13_offsets,
                    w2_codes,
                    w2_u8_scales,
                    w2_row_scales,
                    w2_offsets,
                    half_bpws,
                } => {
                    {
                        let mut ids = pf_top8_ids;
                        let mut eo = pf_exp_offsets;
                        let mut et = pf_exp_tok_idx;
                        let mut es = pf_exp_slot_idx;
                        let mut pairs = (c * Q4_TOP_K) as i32;
                        let mut ags: [*mut c_void; 5] = [
                            (&mut ids as *mut CUdeviceptr).cast(),
                            (&mut eo as *mut CUdeviceptr).cast(),
                            (&mut et as *mut CUdeviceptr).cast(),
                            (&mut es as *mut CUdeviceptr).cast(),
                            (&mut pairs as *mut i32).cast(),
                        ];
                        self.launch(self.fns.pf_moe_group_sort, 1, 1, 256, &mut ags)?;
                    }
                    {
                        let mut x = pf_x;
                        let mut xq = pf_flist_xq;
                        let mut xsc = pf_flist_xsc;
                        let mut cols = Q4_D as i32;
                        let mut aq: [*mut c_void; 4] = [
                            (&mut x as *mut CUdeviceptr).cast(),
                            (&mut xq as *mut CUdeviceptr).cast(),
                            (&mut xsc as *mut CUdeviceptr).cast(),
                            (&mut cols as *mut i32).cast(),
                        ];
                        self.launch(
                            self.fns.pf_flist_quant_act,
                            (Q4_D / 128) as u32,
                            c as u32,
                            32,
                            &mut aq,
                        )?;
                    }
                    {
                        let mut wc = w13_codes.dev_ptr();
                        let mut wu = w13_u8_scales.dev_ptr();
                        let mut wr = w13_row_scales.dev_ptr();
                        let mut wo = w13_offsets.ptr;
                        let mut hb = half_bpws.ptr;
                        let mut xq = pf_flist_xq;
                        let mut xsc = pf_flist_xsc;
                        let mut lut = self.flist_lut.ptr;
                        let mut eo = pf_exp_offsets;
                        let mut et = pf_exp_tok_idx;
                        let mut es = pf_exp_slot_idx;
                        let mut mid = pf_moe_mid;
                        let mut a1: [*mut c_void; 12] = [
                            (&mut wc as *mut CUdeviceptr).cast(),
                            (&mut wu as *mut CUdeviceptr).cast(),
                            (&mut wr as *mut CUdeviceptr).cast(),
                            (&mut wo as *mut CUdeviceptr).cast(),
                            (&mut hb as *mut CUdeviceptr).cast(),
                            (&mut xq as *mut CUdeviceptr).cast(),
                            (&mut xsc as *mut CUdeviceptr).cast(),
                            (&mut lut as *mut CUdeviceptr).cast(),
                            (&mut eo as *mut CUdeviceptr).cast(),
                            (&mut et as *mut CUdeviceptr).cast(),
                            (&mut es as *mut CUdeviceptr).cast(),
                            (&mut mid as *mut CUdeviceptr).cast(),
                        ];
                        self.launch(
                            self.fns.vf_moe_flist_up_grouped,
                            (Q4_MOE_FF / 16) as u32,
                            max_tile_slots,
                            256,
                            &mut a1,
                        )?;
                    }
                    {
                        let mut m = pf_moe_mid;
                        let mut mq = pf_flist_xq;
                        let mut msc = pf_flist_xsc;
                        let mut cols = Q4_MOE_FF as i32;
                        let mut aq: [*mut c_void; 4] = [
                            (&mut m as *mut CUdeviceptr).cast(),
                            (&mut mq as *mut CUdeviceptr).cast(),
                            (&mut msc as *mut CUdeviceptr).cast(),
                            (&mut cols as *mut i32).cast(),
                        ];
                        self.launch(
                            self.fns.pf_flist_quant_act,
                            (Q4_MOE_FF / 128) as u32,
                            (c * Q4_TOP_K) as u32,
                            32,
                            &mut aq,
                        )?;
                    }
                    {
                        let mut wc = w2_codes.dev_ptr();
                        let mut wu = w2_u8_scales.dev_ptr();
                        let mut wr = w2_row_scales.dev_ptr();
                        let mut wo = w2_offsets.ptr;
                        let mut hb = half_bpws.ptr;
                        let mut mq = pf_flist_xq;
                        let mut msc = pf_flist_xsc;
                        let mut lut = self.flist_lut.ptr;
                        let mut eo = pf_exp_offsets;
                        let mut et = pf_exp_tok_idx;
                        let mut es = pf_exp_slot_idx;
                        let mut bp = pf_moe_down_out;
                        let mut a2: [*mut c_void; 12] = [
                            (&mut wc as *mut CUdeviceptr).cast(),
                            (&mut wu as *mut CUdeviceptr).cast(),
                            (&mut wr as *mut CUdeviceptr).cast(),
                            (&mut wo as *mut CUdeviceptr).cast(),
                            (&mut hb as *mut CUdeviceptr).cast(),
                            (&mut mq as *mut CUdeviceptr).cast(),
                            (&mut msc as *mut CUdeviceptr).cast(),
                            (&mut lut as *mut CUdeviceptr).cast(),
                            (&mut eo as *mut CUdeviceptr).cast(),
                            (&mut et as *mut CUdeviceptr).cast(),
                            (&mut es as *mut CUdeviceptr).cast(),
                            (&mut bp as *mut CUdeviceptr).cast(),
                        ];
                        self.launch(
                            self.fns.vf_moe_flist_down_grouped,
                            (Q4_D / 64) as u32,
                            max_tile_slots,
                            256,
                            &mut a2,
                        )?;
                    }
                    {
                        let mut bp = pf_moe_down_out;
                        let mut tw = pf_top8_w;
                        let mut ti = pf_top8_ids;
                        let mut sc2_null: CUdeviceptr = 0;
                        let mut so = pf_sh_out;
                        let mut sg = pf_sh_gate;
                        let mut bo = pf_branch;
                        let mut a3: [*mut c_void; 7] = [
                            (&mut bp as *mut CUdeviceptr).cast(),
                            (&mut tw as *mut CUdeviceptr).cast(),
                            (&mut ti as *mut CUdeviceptr).cast(),
                            (&mut sc2_null as *mut CUdeviceptr).cast(),
                            (&mut so as *mut CUdeviceptr).cast(),
                            (&mut sg as *mut CUdeviceptr).cast(),
                            (&mut bo as *mut CUdeviceptr).cast(),
                        ];
                        self.launch(
                            self.fns.vf_moe_reduce8_shared,
                            (Q4_D / 256) as u32,
                            c as u32,
                            256,
                            &mut a3,
                        )?;
                    }
                }
                MoeWeightsGpu::Bf16 { gate_up, down } => {
                    for s in 0..c {
                        let x_s = pf_x + (s * Q4_D * 4) as u64;
                        let ids_s = pf_top8_ids + (s * Q4_TOP_K * 4) as u64;
                        let ws_s = pf_top8_w + (s * Q4_TOP_K * 4) as u64;
                        let mid_s = pf_moe_mid + (s * Q4_TOP_K * Q4_MOE_FF * 4) as u64;
                        let so_s = pf_sh_out + (s * Q4_D * 4) as u64;
                        let sg_s = pf_sh_gate + (s * 4) as u64;
                        let out_s = pf_branch + (s * Q4_D * 4) as u64;
                        let mut gu = gate_up.dev_ptr();
                        let mut x = x_s;
                        let mut ids = ids_s;
                        let mut mid = mid_s;
                        let mut a1: [*mut c_void; 4] = [
                            (&mut gu as *mut CUdeviceptr).cast(),
                            (&mut x as *mut CUdeviceptr).cast(),
                            (&mut ids as *mut CUdeviceptr).cast(),
                            (&mut mid as *mut CUdeviceptr).cast(),
                        ];
                        self.launch(
                            self.fns.moe_bf16_up_swiglu,
                            (Q4_MOE_FF / 8) as u32,
                            Q4_TOP_K as u32,
                            256,
                            &mut a1,
                        )?;
                        let mut dn = down.dev_ptr();
                        let mut ws = ws_s;
                        let mut so = so_s;
                        let mut sg = sg_s;
                        let mut out = out_s;
                        let mut a2: [*mut c_void; 7] = [
                            (&mut dn as *mut CUdeviceptr).cast(),
                            (&mut mid as *mut CUdeviceptr).cast(),
                            (&mut ids as *mut CUdeviceptr).cast(),
                            (&mut ws as *mut CUdeviceptr).cast(),
                            (&mut so as *mut CUdeviceptr).cast(),
                            (&mut sg as *mut CUdeviceptr).cast(),
                            (&mut out as *mut CUdeviceptr).cast(),
                        ];
                        self.launch(
                            self.fns.moe_bf16_down_reduce,
                            (Q4_D / 8) as u32,
                            1,
                            256,
                            &mut a2,
                        )?;
                    }
                }
            }
        }

        // 3. Final HC + Weight-sharing LM Head + Batched Argmax + DFlash2 per-slot tap commit!
        run_hc_c4(&self.final_hc, true)?;
        self.gemv_dense_c4(
            &self.lm_head,
            pf_x,
            logits_c4,
            Q4_VOCAB as i32,
            Q4_D as i32,
            c_i32,
            0,
        )?;
        self.mask_think_open_if_forbidden(logits_c4, c)?;
        {
            let mut lg = logits_c4;
            let mut out = argmax_c4;
            let mut a: [*mut c_void; 2] = [
                (&mut lg as *mut CUdeviceptr).cast(),
                (&mut out as *mut CUdeviceptr).cast(),
            ];
            self.launch(self.fns.argmax_vocab, 1, c as u32, 256, &mut a)?;
        }
        if let Some(df2) = &mut self.dflash2 {
            for (s, &sl) in slots.iter().enumerate() {
                df2.select_seq(sl)?;
                df2.commit_tap_range(s, 1)?;
            }
            df2.select_seq(0)?;
        }
        for (s, &sl) in slots.iter().enumerate() {
            let dst_hc = if sl == 0 {
                self.d_hc.ptr
            } else {
                self.extra_slots[sl - 1].d_hc.ptr
            };
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                        dst_hc,
                        pf_hc + (s * Q4_HC_D * 4) as u64,
                        Q4_HC_D * 4,
                        self.ctx.compute_stream,
                    ),
                    "DtoD(c4_hc_keep)",
                )?;
            }
        }
        let mut next_toks = [0i32; 4];
        self.ctx.sync_compute()?;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoH_v2)(next_toks.as_mut_ptr().cast(), argmax_c4, c * 4),
                "cuMemcpyDtoH(c4_argmax)",
            )?;
        }
        Ok(next_toks[..c].iter().map(|&t| t as u32).collect())
    }

    /// Copy the latest `f32[248,320]` logits from GPU to host (for `eval-kld` / PPL / parity).
    pub fn read_logits(&self) -> Result<Vec<f32>, String> {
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
fn fp8_e4m3_to_f32(b: u8) -> f32 {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp8_e4m3_decode_exact() {
        assert_eq!(fp8_e4m3_to_f32(0x00), 0.0);
        assert_eq!(fp8_e4m3_to_f32(0x80), -0.0);
        assert_eq!(fp8_e4m3_to_f32(0x38), 1.0); // exp=7, mant=0 -> 1.0
        assert_eq!(fp8_e4m3_to_f32(0xB8), -1.0);
        assert_eq!(fp8_e4m3_to_f32(0x7E), 448.0); // max normal E4M3fn
        assert_eq!(fp8_e4m3_to_f32(0xFE), -448.0);
        assert_eq!(fp8_e4m3_to_f32(0x01), 1.0 / 512.0); // min subnormal
        assert_eq!(fp8_e4m3_to_f32(0x7F), 0.0); // NaN -> 0.0
        assert_eq!(fp8_e4m3_to_f32(0xFF), 0.0);
    }

    #[test]
    fn adaptive_prose_gate_hysteresis_and_probe_recovery() {
        let mut gate = crate::qwen4_dflash2::AdaptiveProseGate::new();
        assert_eq!(gate.recommend_k(7), 7);
        // Sustained 0-accept prose span shrinks k: 7 -> 4 -> 2 -> 0 (12-step CUDA-Graph cooldown)
        for _ in 0..12 {
            let k = gate.recommend_k(7);
            if k == 0 {
                break;
            }
            gate.observe(k, 0);
        }
        assert!(gate.ema_acc < 0.65);
        assert_eq!(gate.recommend_k(7), 0);
        // Drain cooldown until periodic 3-token probe fires, then simulate transition to code (`3/3` accept)
        let mut probed = 0usize;
        for _ in 0..16 {
            let k = gate.recommend_k(7);
            if k > 0 {
                probed = k;
                break;
            }
        }
        assert_eq!(probed, 3);
        gate.observe(3, 3);
        gate.observe(3, 3);
        assert_eq!(gate.recommend_k(7), 7);
    }

    #[test]
    fn q4_qsa_select_top512_radix_cuda_graph_0ulp_ties() {
        let Ok(ctx) = CudaContextHandle::init(0) else {
            return;
        };
        let fns = Q4Kernels::compile(&ctx).expect("compile Q4Kernels");
        let n_blocks = 4096usize; // 16,384 tokens / 4 = 4,096 blocks (> 512 sparse regime)
        let pos = (n_blocks * 4 - 1) as i32;
        let mut scores_a = vec![0.0f32; n_blocks];
        for (i, s) in scores_a.iter_mut().enumerate() {
            // Deliberate multi-way float ties across threshold boundary (+0.0, -0.0, 1.5, -2.25)
            *s = match i % 16 {
                0 => 1.5, // 256 blocks strictly above threshold
                1 => {
                    if i < 1024 {
                        0.75
                    } else {
                        0.25
                    }
                }
                2 | 3 => 0.5, // 512 blocks tied right across the k=512 cutoff!
                4 => 0.0,
                5 => -0.0,
                _ => -2.25 - ((i % 7) as f32) * 0.125,
            };
        }
        let scores_b: Vec<f32> = (0..n_blocks).map(|i| ((i * 37) % 997) as f32).collect();

        let scores_bytes =
            unsafe { core::slice::from_raw_parts(scores_a.as_ptr().cast::<u8>(), n_blocks * 4) };
        let scores_b_bytes =
            unsafe { core::slice::from_raw_parts(scores_b.as_ptr().cast::<u8>(), n_blocks * 4) };
        let d_scores = DeviceBuf::from_host_bytes(&ctx, scores_bytes).expect("d_scores");
        let meta = [0i32, pos];
        let meta_bytes = unsafe { core::slice::from_raw_parts(meta.as_ptr().cast::<u8>(), 8) };
        let d_meta = DeviceBuf::from_host_bytes(&ctx, meta_bytes).expect("d_meta");
        let d_sel = DeviceBuf::alloc_zeroed(&ctx, 512 * 4).expect("d_sel");

        let graph = CapturedGraphExec::capture(&ctx, |stream| {
            let mut sc = d_scores.ptr;
            let mut sm = d_meta.ptr;
            let mut sp = 0i32;
            let mut ms = n_blocks as i32;
            let mut out = d_sel.ptr;
            let mut args: [*mut c_void; 5] = [
                (&mut sc as *mut CUdeviceptr).cast(),
                (&mut sm as *mut CUdeviceptr).cast(),
                (&mut sp as *mut i32).cast(),
                (&mut ms as *mut i32).cast(),
                (&mut out as *mut CUdeviceptr).cast(),
            ];
            unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        fns.qsa_select_top512_radix,
                        1,
                        1,
                        1,
                        256,
                        1,
                        1,
                        0,
                        stream,
                        args.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "qsa_select_top512_radix(graph)",
                )
            }
        })
        .expect("capture qsa_select_top512_radix graph");

        // Exact CPU reference: `q4_float_to_ord_u32` descending, smallest block index wins ties,
        // emitted in ascending block-index scan order (`0..n_blocks`).
        let float_to_ord = |x: f32| -> u32 {
            let u = x.to_bits();
            if (u & 0x8000_0000) != 0 {
                !u
            } else {
                u ^ 0x8000_0000
            }
        };
        let mut ranked: Vec<(u32, usize)> = (0..n_blocks)
            .map(|i| (float_to_ord(scores_a[i]), i))
            .collect();
        ranked.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut expected: Vec<i32> = ranked[..512].iter().map(|&(_, i)| i as i32).collect();
        expected.sort_unstable();

        for iter in 0..16 {
            if iter % 2 == 1 {
                unsafe {
                    check_cu(
                        (ctx.api.cuMemcpyHtoD_v2)(
                            d_scores.ptr,
                            scores_b_bytes.as_ptr().cast(),
                            n_blocks * 4,
                        ),
                        "HtoD(scores_b)",
                    )
                    .unwrap();
                }
                graph.replay().unwrap();
                unsafe {
                    check_cu(
                        (ctx.api.cuMemcpyHtoD_v2)(
                            d_scores.ptr,
                            scores_bytes.as_ptr().cast(),
                            n_blocks * 4,
                        ),
                        "HtoD(scores_a)",
                    )
                    .unwrap();
                }
            }
            graph.replay().unwrap();
            ctx.sync_compute().unwrap();
            let mut got = vec![0i32; 512];
            unsafe {
                check_cu(
                    (ctx.api.cuMemcpyDtoH_v2)(got.as_mut_ptr().cast(), d_sel.ptr, 512 * 4),
                    "DtoH(sel)",
                )
                .unwrap();
            }
            assert_eq!(
                got, expected,
                "CUDA Graph replay {iter} diverged from 0-ULP smallest-index Top-512 reference"
            );
        }
    }

    #[test]
    #[ignore = "requires CUDA GPU and Qwen4 3.0bpw model path via Q4_3BPW_DIR"]
    fn verify_16gb_q8_dense_zero_spill() {
        let dir = std::env::var("Q4_3BPW_DIR").expect("set Q4_3BPW_DIR");
        let mut eng = Qwen4GpuEngine::load_from_dir_with_options(&dir, 65536, Some(true))
            .expect("load 3.0bpw with Q8 dense");
        let (free, total) = eng.ctx.mem_info().expect("mem_info");
        let used_gib = (total - free) as f64 / (1024.0 * 1024.0 * 1024.0);
        eprintln!("[Q8-Dense 16GB Verify] VRAM used @ 64K KV: {used_gib:.2} GiB");
        assert!(
            used_gib < 15.5,
            "3.0bpw + Q8 dense @ 64K INT8 KV must fit inside 16GB VRAM (got {used_gib:.2} GiB)"
        );
        // Run 4 forward steps and verify finite logits (also exercises q4_q8_gemv under memcheck)
        let mut tok = 785u32; // "The"
        for _ in 0..4 {
            tok = eng.forward_token(tok, true).expect("forward_token");
        }
        let logits = eng.read_logits().expect("read_logits");
        assert!(logits.iter().all(|v| v.is_finite()), "non-finite logits");
        eprintln!("[Q8-Dense 16GB Verify] PASS (next_tok={tok}, all 248320 logits finite)");
    }

    #[test]
    fn q4_pf_embed_hc4_65537_rows_0ulp_parity() {
        let Ok(ctx) = CudaContextHandle::init(0) else {
            return;
        };
        let Ok(fns) = Q4Kernels::compile(&ctx) else {
            return;
        };
        const ROWS: usize = 65_537; // Strictly > CUDA_MAX_GRID_YZ (65,535), Issue #497 / basalt#1316
        const VOCAB_SYNTH: usize = 256;
        assert!(ROWS > crate::generated_spec::CUDA_MAX_GRID_YZ as usize);

        // Deterministic BF16 embedding table [256, 2048]
        let mut h_emb_u16 = vec![0u16; VOCAB_SYNTH * Q4_D];
        for (idx, dst) in h_emb_u16.iter_mut().enumerate() {
            let val = ((idx as f32 * 0.0137).sin() * 1.75) + ((idx as f32 * 0.0071).cos() * 0.5);
            *dst = (val.to_bits() >> 16) as u16;
        }
        let h_emb_bytes = unsafe {
            core::slice::from_raw_parts(h_emb_u16.as_ptr().cast::<u8>(), h_emb_u16.len() * 2)
        };
        let d_emb = DeviceBuf::from_host_bytes(&ctx, h_emb_bytes).expect("alloc d_emb");

        let h_toks: Vec<i32> = (0..ROWS)
            .map(|r| ((r * 73 + 19) % VOCAB_SYNTH) as i32)
            .collect();
        let h_toks_bytes =
            unsafe { core::slice::from_raw_parts(h_toks.as_ptr().cast::<u8>(), ROWS * 4) };
        let d_toks = DeviceBuf::from_host_bytes(&ctx, h_toks_bytes).expect("alloc d_toks");

        let d_out_big =
            DeviceBuf::alloc_zeroed(&ctx, ROWS * Q4_HC_D * 4).expect("alloc d_out_big (2.0 GiB)");
        let d_out_ref =
            DeviceBuf::alloc_zeroed(&ctx, 1024 * Q4_HC_D * 4).expect("alloc d_out_ref (32 MiB)");

        // 1. Chunked `<= 65,535` launch across `65,537` rows (`65,535` + `2`)
        let max_gy = crate::generated_spec::CUDA_MAX_GRID_YZ as usize;
        let mut off = 0usize;
        while off < ROWS {
            let step = (ROWS - off).min(max_gy);
            let mut emb = d_emb.ptr;
            let mut tids = d_toks.ptr + (off * 4) as u64;
            let mut out = d_out_big.ptr + (off * Q4_HC_D * 4) as u64;
            let mut bb = step as i32;
            let mut a: [*mut c_void; 4] = [
                (&mut emb as *mut CUdeviceptr).cast(),
                (&mut tids as *mut CUdeviceptr).cast(),
                (&mut out as *mut CUdeviceptr).cast(),
                (&mut bb as *mut i32).cast(),
            ];
            unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        fns.pf_embed_hc4,
                        (Q4_D / 256) as u32,
                        step as u32,
                        1,
                        256,
                        1,
                        1,
                        0,
                        ctx.compute_stream,
                        a.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "pf_embed_hc4(chunk65535)",
                )
                .expect("chunk65535 launch");
            }
            off += step;
        }
        ctx.sync_compute().expect("sync big");

        // 2. Compare all 65,537 rows (`0-ULP` bit-for-bit) against 1,024-row reference chunks!
        let mut h_big = vec![0u32; 1024 * Q4_HC_D];
        let mut h_ref = vec![0u32; 1024 * Q4_HC_D];
        let mut cursor = 0usize;
        while cursor < ROWS {
            let step = (ROWS - cursor).min(1024);
            let mut emb = d_emb.ptr;
            let mut tids = d_toks.ptr + (cursor * 4) as u64;
            let mut out = d_out_ref.ptr;
            let mut bb = step as i32;
            let mut a: [*mut c_void; 4] = [
                (&mut emb as *mut CUdeviceptr).cast(),
                (&mut tids as *mut CUdeviceptr).cast(),
                (&mut out as *mut CUdeviceptr).cast(),
                (&mut bb as *mut i32).cast(),
            ];
            unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        fns.pf_embed_hc4,
                        (Q4_D / 256) as u32,
                        step as u32,
                        1,
                        256,
                        1,
                        1,
                        0,
                        ctx.compute_stream,
                        a.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "pf_embed_hc4(ref1024)",
                )
                .expect("ref1024 launch");
            }
            ctx.sync_compute().expect("sync ref");
            let byte_cnt = step * Q4_HC_D * 4;
            unsafe {
                check_cu(
                    (ctx.api.cuMemcpyDtoH_v2)(
                        h_big.as_mut_ptr().cast(),
                        d_out_big.ptr + (cursor * Q4_HC_D * 4) as u64,
                        byte_cnt,
                    ),
                    "DtoH(big)",
                )
                .expect("DtoH big");
                check_cu(
                    (ctx.api.cuMemcpyDtoH_v2)(h_ref.as_mut_ptr().cast(), d_out_ref.ptr, byte_cnt),
                    "DtoH(ref)",
                )
                .expect("DtoH ref");
            }
            let n_words = step * Q4_HC_D;
            assert_eq!(
                &h_big[..n_words],
                &h_ref[..n_words],
                "0-ULP mismatch in q4_pf_embed_hc4 at row window {}..{}",
                cursor,
                cursor + step
            );
            cursor += step;
        }
        eprintln!(
            "[PASS] q4_pf_embed_hc4_65537_rows_0ulp_parity: 65,537 rows (> 65,535 grid.y limit) 0-ULP bit-identical"
        );
    }

    #[test]
    fn q4_mask_logits_allow_bitset_c4_0ulp_parity() {
        let mut bitset = crate::grammar::AllowBitset::new_all(Q4_VOCAB);
        for tid in (0..Q4_VOCAB).step_by(7) {
            bitset.disallow(tid);
        }
        bitset.disallow(crate::qwen_bpe::QWEN_TOK_TOOL_CALL_OPEN as usize);
        bitset.disallow(crate::qwen_bpe::QWEN_TOK_THINK_OPEN as usize);
        assert_eq!(bitset.byte_len(), (Q4_VOCAB / 32) * 4);

        let Ok(ctx) = CudaContextHandle::init(0) else {
            return;
        };
        let fns = Q4Kernels::compile(&ctx).expect("compile qwen4 kernels");
        const ROWS: usize = 4;
        let mut h_logits: Vec<f32> = (0..(ROWS * Q4_VOCAB))
            .map(|i| ((i % 997) as f32) * 0.0125 - 4.0)
            .collect();
        let mut h_ref = h_logits.clone();
        for r in 0..ROWS {
            bitset.apply_to_logits(&mut h_ref[r * Q4_VOCAB..(r + 1) * Q4_VOCAB]);
        }

        let d_logits = DeviceBuf::from_host_bytes(&ctx, unsafe {
            core::slice::from_raw_parts(h_logits.as_ptr().cast(), h_logits.len() * 4)
        })
        .expect("alloc d_logits");
        let d_allow = DeviceBuf::from_host_bytes(&ctx, unsafe {
            core::slice::from_raw_parts(bitset.as_u32_slice().as_ptr().cast(), bitset.byte_len())
        })
        .expect("alloc d_allow");

        let mut lg = d_logits.ptr;
        let mut aw = d_allow.ptr;
        let mut args: [*mut c_void; 2] = [
            (&mut lg as *mut CUdeviceptr).cast(),
            (&mut aw as *mut CUdeviceptr).cast(),
        ];
        unsafe {
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    fns.mask_logits_allow_bitset,
                    (Q4_VOCAB / 256) as u32,
                    ROWS as u32,
                    1,
                    256,
                    1,
                    1,
                    0,
                    ctx.compute_stream,
                    args.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "mask_logits_allow_bitset",
            )
            .expect("launch mask_logits_allow_bitset");
        }
        ctx.sync_compute().expect("sync mask");
        unsafe {
            check_cu(
                (ctx.api.cuMemcpyDtoH_v2)(
                    h_logits.as_mut_ptr().cast(),
                    d_logits.ptr,
                    h_logits.len() * 4,
                ),
                "DtoH(masked_logits)",
            )
            .expect("DtoH masked_logits");
        }
        for (idx, (&g, &r)) in h_logits.iter().zip(&h_ref).enumerate() {
            assert_eq!(
                g.to_bits(),
                r.to_bits(),
                "0-ULP mismatch in q4_mask_logits_allow_bitset at flat index {idx}"
            );
        }
        eprintln!(
            "[PASS] q4_mask_logits_allow_bitset_c4_0ulp_parity: 4 x {Q4_VOCAB} logits 0-ULP bit-identical"
        );
    }
}
