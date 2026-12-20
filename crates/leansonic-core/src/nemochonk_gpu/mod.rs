//! Native `Mistral 5 / NemoChonk-Nano-95B-A7B-Preview` Blackwell (`sm_120a`) On-VRAM GPU Engine.
//!
//! Clean-room implementation governed by `spec/LeanSonic/Proofs/NemoChonk.lean`:
//! - 40 hybrid mixer blocks (`32` GDP `r=3` Householder + `8` DSA NoPE MQA `topk=2048`)
//! - 32 FFN sublayers (`4` Dense + `28` Shortcut Latent MoE `512` experts, `top-10`, `routed_scale=3.16`)
//! - Wide Residual (`3` streams, `max_forget = 0.1`)
//! - Algebraic Half-Rate `MXFP4 (UE8M0)` -> `NVFP4 (UE4M3 + scale2)` packing (`0 B` scale overhead,
//!   verified via `nc_mxfp4_exp_to_e4m3_1270_ir` in `generated_low_ir.rs`)
//! - Fits 100% On-VRAM on `NVIDIA RTX PRO 5000 72 GB Blackwell` (`~54.2 GiB / 71.69 GiB`).

pub mod cublaslt_bf16;
pub mod tekken;

use cublaslt_bf16::CublasLtBf16;

use core::ffi::c_void;
use std::ffi::CString;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use crate::cuda_ffi::{
    check_cu, compile_cuda_to_ptx_nvrtc, CUdeviceptr, CUfunction, CUmodule, CUstream,
    CapturedGraphExec, CudaContextHandle, DeviceBuf,
};
use crate::generated_low_ir::nc_mxfp4_exp_to_e4m3_1270_ir;
use crate::generated_spec::{
    NC_ATTN_HEADS_SSOT, NC_ATTN_HEAD_DIM_SSOT, NC_DENSE_HIDDEN_SSOT, NC_DIM_SSOT,
    NC_DSA_IDX_DIM_SSOT, NC_DSA_IDX_HEADS_SSOT, NC_DSA_LAYERS_SSOT, NC_DSA_TOPK_SSOT,
    NC_EXPERT_HIDDEN_SSOT, NC_EXPERT_LATENT_SSOT, NC_GDP_CONV_K_SSOT, NC_GDP_HEADS_SSOT,
    NC_GDP_HOUSEHOLDER_SSOT, NC_GDP_LAYERS_SSOT, NC_GDP_QK_DIM_SSOT, NC_GDP_V_DIM_SSOT,
    NC_NUM_EXPERTS_SSOT, NC_NUM_RESIDUALS_SSOT, NC_TOP_K_SSOT, NC_VOCAB_SSOT,
};
use crate::safetensors::ShardedSafeTensors;

const CUDA_NC_SRC: &str = include_str!("../../../../kernels/nemochonk_sm120.cu");

pub const NC_DIM: usize = NC_DIM_SSOT;
pub const NC_HIDDEN_DIM: usize = NC_DENSE_HIDDEN_SSOT;
pub const NC_VOCAB: usize = NC_VOCAB_SSOT;
pub const NC_STREAMS: usize = NC_NUM_RESIDUALS_SSOT;
pub const NC_GDP_LAYERS: usize = NC_GDP_LAYERS_SSOT;
pub const NC_DSA_LAYERS: usize = NC_DSA_LAYERS_SSOT;
pub const NC_MOE_LAYERS: usize = 28;
pub const NC_GDP_HEADS: usize = NC_GDP_HEADS_SSOT;
pub const NC_GDP_DK: usize = NC_GDP_QK_DIM_SSOT;
pub const NC_GDP_DV: usize = NC_GDP_V_DIM_SSOT;
pub const NC_GDP_R: usize = NC_GDP_HOUSEHOLDER_SSOT;
pub const NC_GDP_CONV_K: usize = NC_GDP_CONV_K_SSOT;
pub const NC_GDP_CONV_CH: usize = NC_GDP_HEADS * (NC_GDP_DK + NC_GDP_R * (NC_GDP_DK + NC_GDP_DV)); // 16,896
pub const NC_GDP_V_TOTAL: usize = NC_GDP_HEADS * NC_GDP_DV; // 1,536
pub const NC_GDP_IN_ROWS: usize =
    NC_GDP_CONV_CH + NC_GDP_V_TOTAL + NC_GDP_HEADS * NC_GDP_R + NC_GDP_HEADS; // 18,528
pub const NC_DSA_HEADS: usize = NC_ATTN_HEADS_SSOT;
pub const NC_DSA_HEAD_DIM: usize = NC_ATTN_HEAD_DIM_SSOT;
pub const NC_DSA_IDX_HEADS: usize = NC_DSA_IDX_HEADS_SSOT;
pub const NC_DSA_IDX_DIM: usize = NC_DSA_IDX_DIM_SSOT;
pub const NC_DSA_TOPK: usize = NC_DSA_TOPK_SSOT;
pub const NC_MOE_EXPERTS: usize = NC_NUM_EXPERTS_SSOT;
pub const NC_MOE_TOPK: usize = NC_TOP_K_SSOT;
pub const NC_MOE_LATENT: usize = NC_EXPERT_LATENT_SSOT;
pub const NC_MOE_HIDDEN: usize = NC_EXPERT_HIDDEN_SSOT;

const NC_EPS_RMS: f32 = 1.0e-5;
const NC_EPS_IDX_LN: f32 = 1.0e-6;
const NC_WIDE_MAX_FORGET: f32 = 0.1;
const NC_PREFILL_CHUNK: usize = 128;
const NC_DSA_SPLIT_KV: usize = 8;

/// Detects a `Mistral 5 / NemoChonk-Nano-95B` weights directory via `params.json`.
pub fn is_nemochonk_dir(dir: &Path) -> bool {
    if let Ok(cfg) = std::fs::read_to_string(dir.join("params.json")) {
        return cfg.contains("\"hybrid_layer_pattern\"")
            && cfg.contains("\"gdp\"")
            && cfg.contains("\"wide_residual\"");
    }
    false
}

/// Pure algebraic `MXFP4 (UE8M0)` -> `NVFP4 (UE4M3 + scale2)` host converter for one expert matrix.
///
/// Exact algebraic identity proven in `LeanSonic.Proofs.NemoChonk.nc_mxfp4_to_nvfp4_exact_identity_1270`:
///   `2^(e - 127) == decode_ue4m3(nc_mxfp4_exp_to_e4m3_1270_ir(e, e_max)) * 2^(e_max - 135)`
/// whenever `e_max >= 17` and `e_max - 17 <= e <= e_max`.
/// Blocks with `e < e_max - 17` (relative magnitude `< 2^-18` of peak) flush cleanly to `0x00`.
pub fn pack_mxfp4_scales_to_nvfp4_half_rate(
    mxfp4_scales: &[u8],
    out_e4m3: &mut [u8],
) -> (f32, u64, u64) {
    debug_assert_eq!(mxfp4_scales.len(), out_e4m3.len());
    let mut e_max: u8 = 0;
    for &e in mxfp4_scales {
        if e > e_max {
            e_max = e;
        }
    }
    // Guard against degenerate all-zero scale matrices (`e_max < 17`).
    let e_max_eff: u32 = (e_max as u32).clamp(17, 254);
    let scale2 = f32::from_bits((e_max_eff - 8) << 23); // 2^(e_max_eff - 135)
    let mut exact = 0u64;
    let mut clamped_zero = 0u64;
    for (&e, dst) in mxfp4_scales.iter().zip(out_e4m3.iter_mut()) {
        let code = nc_mxfp4_exp_to_e4m3_1270_ir(e as u64, e_max_eff as u64) as u8;
        *dst = code;
        if code != 0 || e == 0 {
            exact += 1;
        } else {
            clamped_zero += 1;
        }
    }
    (scale2, exact, clamped_zero)
}

#[inline]
fn bf16_bytes_to_f32_vec(raw: &[u8]) -> Vec<f32> {
    assert_eq!(raw.len() % 2, 0);
    let mut out = Vec::with_capacity(raw.len() / 2);
    for c in raw.chunks_exact(2) {
        let b = u16::from_le_bytes([c[0], c[1]]);
        out.push(f32::from_bits((b as u32) << 16));
    }
    out
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[derive(Clone, Copy, Debug)]
struct WideConnHost {
    read_w: [f32; 3],
    ret_w: [f32; 3],
    write_w: [f32; 3],
}

fn load_wide_conn(st: &ShardedSafeTensors, prefix: &str) -> Result<WideConnHost, String> {
    let r = bf16_bytes_to_f32_vec(
        st.get(&format!("{prefix}.reader.read_logit"))
            .ok_or_else(|| format!("missing {prefix}.reader.read_logit"))?
            .data,
    );
    let ret = bf16_bytes_to_f32_vec(
        st.get(&format!("{prefix}.writer.discount.retention_logit"))
            .ok_or_else(|| format!("missing {prefix}.writer.discount.retention_logit"))?
            .data,
    );
    let w = bf16_bytes_to_f32_vec(
        st.get(&format!("{prefix}.writer.write_logit"))
            .ok_or_else(|| format!("missing {prefix}.writer.write_logit"))?
            .data,
    );
    if r.len() != 3 || ret.len() != 3 || w.len() != 3 {
        return Err(format!("bad wide_residual len at {prefix}"));
    }
    Ok(WideConnHost {
        read_w: [sigmoid_f32(r[0]), sigmoid_f32(r[1]), sigmoid_f32(r[2])],
        ret_w: [
            1.0 - NC_WIDE_MAX_FORGET * sigmoid_f32(-ret[0]),
            1.0 - NC_WIDE_MAX_FORGET * sigmoid_f32(-ret[1]),
            1.0 - NC_WIDE_MAX_FORGET * sigmoid_f32(-ret[2]),
        ],
        write_w: [
            2.0 * sigmoid_f32(w[0]),
            2.0 * sigmoid_f32(w[1]),
            2.0 * sigmoid_f32(w[2]),
        ],
    })
}

fn load_read_weights(st: &ShardedSafeTensors, key: &str) -> Result<[f32; 3], String> {
    let r = bf16_bytes_to_f32_vec(st.get(key).ok_or_else(|| format!("missing {key}"))?.data);
    if r.len() != 3 {
        return Err(format!("bad read_logit len at {key}: {}", r.len()));
    }
    Ok([sigmoid_f32(r[0]), sigmoid_f32(r[1]), sigmoid_f32(r[2])])
}

/// Reorder a row-major BF16 tensor of shape `[H=24, R=3, sub_rows, cols]` -> `[R=3, H=24, sub_rows, cols]`.
fn reorder_gdp_hr_bf16(
    src: &[u8],
    heads: usize,
    r_steps: usize,
    sub_rows: usize,
    cols: usize,
) -> Vec<u8> {
    let row_bytes = cols * 2;
    let chunk_bytes = sub_rows * row_bytes;
    assert_eq!(src.len(), heads * r_steps * chunk_bytes);
    let mut dst = vec![0u8; src.len()];
    for r in 0..r_steps {
        for h in 0..heads {
            let s_off = (h * r_steps + r) * chunk_bytes;
            let d_off = (r * heads + h) * chunk_bytes;
            dst[d_off..d_off + chunk_bytes].copy_from_slice(&src[s_off..s_off + chunk_bytes]);
        }
    }
    dst
}

struct NcKernelFns {
    _module: CUmodule,
    embed_wide_init: CUfunction,
    wide_read_rmsnorm: CUfunction,
    wide_read_rmsnorm_dual: CUfunction,
    wide_write_and_read_rmsnorm: CUfunction,
    wide_write_and_read_rmsnorm_dual: CUfunction,
    bf16_gemv: CUfunction,
    bf16_gemv_2r: CUfunction,
    gdp_conv_silu_step: CUfunction,
    gdp_householder3_step: CUfunction,
    dsa_kv_and_idx_k_store: CUfunction,
    layernorm_3072: CUfunction,
    dsa_indexer_scores: CUfunction,
    dsa_mqa_decode_split: CUfunction,
    dsa_mqa_split_merge: CUfunction,
    moe_router_topk10: CUfunction,
    moe_nvfp4_w1_clamped_relu2: CUfunction,
    moe_nvfp4_w2_part: CUfunction,
    moe_w2_reduce_rmsnorm_768: CUfunction,
    argmax_stage1: CUfunction,
    argmax_stage2: CUfunction,
    // Batched prefill kernels
    embed_wide_init_batch: CUfunction,
    clamped_relu2_f32_to_bf16: CUfunction,
    gdp_conv_silu_chunk: CUfunction,
    gdp_householder3_chunk: CUfunction,
    dsa_kv_and_idx_k_store_batch: CUfunction,
    dsa_mqa_prefill: CUfunction,
    moe_router_topk10_batch: CUfunction,
    moe_nvfp4_w1_clamped_relu2_batch: CUfunction,
    moe_nvfp4_w2_part_batch: CUfunction,
    moe_w2_reduce_rmsnorm_768_batch: CUfunction,
}

impl NcKernelFns {
    fn compile(ctx: &Arc<CudaContextHandle>) -> Result<Self, String> {
        let img = compile_cuda_to_ptx_nvrtc(CUDA_NC_SRC, "compute_120")?;
        let mut module: CUmodule = core::ptr::null_mut();
        unsafe {
            check_cu(
                (ctx.api.cuModuleLoadData)(&mut module, img.as_ptr().cast()),
                "cuModuleLoadData(nemochonk_sm120)",
            )?;
        }
        let get_fn = |name: &str| -> Result<CUfunction, String> {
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
            embed_wide_init: get_fn("nc_embed_wide_init")?,
            wide_read_rmsnorm: get_fn("nc_wide_read_rmsnorm")?,
            wide_read_rmsnorm_dual: get_fn("nc_wide_read_rmsnorm_dual")?,
            wide_write_and_read_rmsnorm: get_fn("nc_wide_write_and_read_rmsnorm")?,
            wide_write_and_read_rmsnorm_dual: get_fn("nc_wide_write_and_read_rmsnorm_dual")?,
            bf16_gemv: get_fn("nc_bf16_gemv")?,
            bf16_gemv_2r: get_fn("nc_bf16_gemv_2r")?,
            gdp_conv_silu_step: get_fn("nc_gdp_conv_silu_step")?,
            gdp_householder3_step: get_fn("nc_gdp_householder3_step")?,
            dsa_kv_and_idx_k_store: get_fn("nc_dsa_kv_and_idx_k_store")?,
            layernorm_3072: get_fn("nc_layernorm_3072")?,
            dsa_indexer_scores: get_fn("nc_dsa_indexer_scores")?,
            dsa_mqa_decode_split: get_fn("nc_dsa_mqa_decode_split")?,
            dsa_mqa_split_merge: get_fn("nc_dsa_mqa_split_merge")?,
            moe_router_topk10: get_fn("nc_moe_router_topk10")?,
            moe_nvfp4_w1_clamped_relu2: get_fn("nc_moe_nvfp4_w1_clamped_relu2")?,
            moe_nvfp4_w2_part: get_fn("nc_moe_nvfp4_w2_part")?,
            moe_w2_reduce_rmsnorm_768: get_fn("nc_moe_w2_reduce_rmsnorm_768")?,
            argmax_stage1: get_fn("nc_argmax_stage1")?,
            argmax_stage2: get_fn("nc_argmax_stage2")?,
            embed_wide_init_batch: get_fn("nc_embed_wide_init_batch")?,
            clamped_relu2_f32_to_bf16: get_fn("nc_clamped_relu2_f32_to_bf16")?,
            gdp_conv_silu_chunk: get_fn("nc_gdp_conv_silu_chunk")?,
            gdp_householder3_chunk: get_fn("nc_gdp_householder3_chunk")?,
            dsa_kv_and_idx_k_store_batch: get_fn("nc_dsa_kv_and_idx_k_store_batch")?,
            dsa_mqa_prefill: get_fn("nc_dsa_mqa_prefill")?,
            moe_router_topk10_batch: get_fn("nc_moe_router_topk10_batch")?,
            moe_nvfp4_w1_clamped_relu2_batch: get_fn("nc_moe_nvfp4_w1_clamped_relu2_batch")?,
            moe_nvfp4_w2_part_batch: get_fn("nc_moe_nvfp4_w2_part_batch")?,
            moe_w2_reduce_rmsnorm_768_batch: get_fn("nc_moe_w2_reduce_rmsnorm_768_batch")?,
        })
    }
}

struct GdpMixerGpu {
    gdp_idx: usize,
    /// Fused `[wq(3072), wk(9216), wv(4608), wo_gate(1536), w_beta(72), w_decay(24)]` = `[18528, 3072]` BF16
    w_in: DeviceBuf,
    /// Concatenated `[q_conv(3072,4), k_conv(9216,4), v_conv(4608,4)]` = `[16896, 4]` BF16
    conv_w: DeviceBuf,
    neg_exp_a: DeviceBuf, // [24] F32
    dt_bias: DeviceBuf,   // [24] F32
    o_norm_w: DeviceBuf,  // [1536] BF16
    wo: DeviceBuf,        // [3072, 1536] BF16
}

struct DsaMixerGpu {
    dsa_idx: usize,
    /// Fused `[wq(4096), wk(256), wv(256)]` = `[4608, 3072]` BF16
    w_qkv: DeviceBuf,
    wo: DeviceBuf, // [3072, 4096] BF16
    // Lightning Indexer weights
    idx_wk: DeviceBuf,           // [128, 3072] BF16
    idx_k_norm_w: DeviceBuf,     // [128] BF16
    idx_k_norm_b: DeviceBuf,     // [128] BF16
    idx_q_in_norm_w: DeviceBuf,  // [3072] BF16
    idx_q_in_norm_b: DeviceBuf,  // [3072] BF16
    idx_wq_b: DeviceBuf,         // [512, 3072] BF16
    idx_weights_proj: DeviceBuf, // [4, 3072] BF16
}

enum MixerGpu {
    Gdp(GdpMixerGpu),
    Dsa(DsaMixerGpu),
}

struct DenseFfnGpu {
    conn: WideConnHost,
    norm_w: DeviceBuf, // [3072] BF16
    w1: DeviceBuf,     // [12288, 3072] BF16
    w2: DeviceBuf,     // [3072, 12288] BF16
}

struct MoeFfnGpu {
    conn: WideConnHost,
    norm_w: DeviceBuf, // [3072] BF16
    shortcut_read_w: [f32; 3],
    shortcut_norm_w: DeviceBuf, // [3072] BF16
    /// Fused `[gate(512), routed_expert_down_proj(768)]` = `[1280, 3072]` BF16
    w_gate_down: DeviceBuf,
    router_biases: DeviceBuf,  // [512] F32
    routed_norm_w: DeviceBuf,  // [768] BF16
    routed_up_proj: DeviceBuf, // [3072, 768] BF16
    shared_w1: DeviceBuf,      // [4096, 3072] BF16
    shared_w2: DeviceBuf,      // [3072, 4096] BF16
    // Algebraic Half-Rate NVFP4 Routed Experts (`512` contiguous)
    w1_data: DeviceBuf,   // [512, 4096, 384] U8
    w1_scale: DeviceBuf,  // [512, 4096, 24] UE4M3
    w1_scale2: DeviceBuf, // [512] F32
    w2_data: DeviceBuf,   // [512, 768, 2048] U8
    w2_scale: DeviceBuf,  // [512, 768, 128] UE4M3
    w2_scale2: DeviceBuf, // [512] F32
}

#[allow(clippy::large_enum_variant)]
enum FfnGpu {
    None,
    Dense(DenseFfnGpu),
    Moe(MoeFfnGpu),
}

struct NcBlockGpu {
    attn_conn: WideConnHost,
    attn_norm_w: DeviceBuf,
    mixer: MixerGpu,
    ffn: FfnGpu,
}

#[derive(Clone, Debug)]
struct PatternBlock {
    mixer_layer: usize,
    is_gdp: bool,
    ffn_kind: char, // ' ', '-', 'E'
    ffn_layer: usize,
}

fn parse_hybrid_pattern(pattern: &str) -> Result<Vec<PatternBlock>, String> {
    let bytes = pattern.as_bytes();
    let mut blocks = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        let ch = bytes[i] as char;
        let is_gdp = match ch {
            'M' => true,
            '*' => false,
            _ => return Err(format!("unexpected pattern char `{ch}` at {i}")),
        };
        let next = bytes.get(i + 1).copied().map(|b| b as char);
        match next {
            Some('-') => {
                // Dense FFN lives at `layers.{i+1}.*`
                blocks.push(PatternBlock {
                    mixer_layer: i,
                    is_gdp,
                    ffn_kind: '-',
                    ffn_layer: i + 1,
                });
                i += 2;
            }
            Some('E') => {
                // MoE tensors live inside `layers.{i}.*` (the mixer layer index!)
                blocks.push(PatternBlock {
                    mixer_layer: i,
                    is_gdp,
                    ffn_kind: 'E',
                    ffn_layer: i,
                });
                i += 2;
            }
            _ => {
                blocks.push(PatternBlock {
                    mixer_layer: i,
                    is_gdp,
                    ffn_kind: ' ',
                    ffn_layer: i,
                });
                i += 1;
            }
        }
    }
    Ok(blocks)
}

fn pack_moe_experts_layer(
    ctx: &Arc<CudaContextHandle>,
    st: &ShardedSafeTensors,
    layer_idx: usize,
    proj: &str,
    rows: usize,
    packed_cols: usize,
    scale_cols: usize,
) -> Result<(DeviceBuf, DeviceBuf, DeviceBuf, u64, u64), String> {
    let w_stride = rows * packed_cols;
    let s_stride = rows * scale_cols;
    let mut all_w = vec![0u8; NC_MOE_EXPERTS * w_stride];
    let mut all_s = vec![0u8; NC_MOE_EXPERTS * s_stride];
    let mut all_s2 = vec![0.0f32; NC_MOE_EXPERTS];

    // Collect tensor byte slices first (mmap references)
    let mut refs: Vec<(&[u8], &[u8])> = Vec::with_capacity(NC_MOE_EXPERTS);
    for e in 0..NC_MOE_EXPERTS {
        let wk = format!("layers.{layer_idx}.experts.{e}.{proj}.weight");
        let sk = format!("layers.{layer_idx}.experts.{e}.{proj}.weight_scale");
        let w = st.get(&wk).ok_or_else(|| format!("missing {wk}"))?.data;
        let s = st.get(&sk).ok_or_else(|| format!("missing {sk}"))?.data;
        if w.len() != w_stride || s.len() != s_stride {
            return Err(format!(
                "shape mismatch at {wk}: w={} (exp {}), s={} (exp {})",
                w.len(),
                w_stride,
                s.len(),
                s_stride
            ));
        }
        refs.push((w, s));
    }

    let exact_total = AtomicU64::new(0);
    let clamped_total = AtomicU64::new(0);
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8)
        .min(16);
    let chunk_e = NC_MOE_EXPERTS.div_ceil(n_threads);

    std::thread::scope(|scope| {
        let mut w_rem = all_w.as_mut_slice();
        let mut s_rem = all_s.as_mut_slice();
        let mut s2_rem = all_s2.as_mut_slice();
        let mut e_start = 0usize;
        while e_start < NC_MOE_EXPERTS {
            let count = chunk_e.min(NC_MOE_EXPERTS - e_start);
            let (w_part, w_next) = w_rem.split_at_mut(count * w_stride);
            let (s_part, s_next) = s_rem.split_at_mut(count * s_stride);
            let (s2_part, s2_next) = s2_rem.split_at_mut(count);
            w_rem = w_next;
            s_rem = s_next;
            s2_rem = s2_next;
            let slice_refs = &refs[e_start..e_start + count];
            let exact_ref = &exact_total;
            let clamped_ref = &clamped_total;
            scope.spawn(move || {
                let mut ex = 0u64;
                let mut cl = 0u64;
                for i in 0..count {
                    let (w_src, s_src) = slice_refs[i];
                    w_part[i * w_stride..(i + 1) * w_stride].copy_from_slice(w_src);
                    let (s2, e_cnt, c_cnt) = pack_mxfp4_scales_to_nvfp4_half_rate(
                        s_src,
                        &mut s_part[i * s_stride..(i + 1) * s_stride],
                    );
                    s2_part[i] = s2;
                    ex += e_cnt;
                    cl += c_cnt;
                }
                exact_ref.fetch_add(ex, Ordering::Relaxed);
                clamped_ref.fetch_add(cl, Ordering::Relaxed);
            });
            e_start += count;
        }
    });

    let d_w = DeviceBuf::from_host_bytes(ctx, &all_w)?;
    let d_s = DeviceBuf::from_host_bytes(ctx, &all_s)?;
    let s2_bytes =
        unsafe { core::slice::from_raw_parts(all_s2.as_ptr().cast::<u8>(), all_s2.len() * 4) };
    let d_s2 = DeviceBuf::from_host_bytes(ctx, s2_bytes)?;
    Ok((
        d_w,
        d_s,
        d_s2,
        exact_total.load(Ordering::Relaxed),
        clamped_total.load(Ordering::Relaxed),
    ))
}

pub struct NemoChonkGpuEngine {
    ctx: Arc<CudaContextHandle>,
    fns: NcKernelFns,
    max_ctx: usize,
    pos: usize,
    // Root weights
    tok_embd: DeviceBuf,     // [262144, 3072] BF16
    final_norm_w: DeviceBuf, // [3072] BF16
    final_read_w: [f32; 3],
    output_weight: DeviceBuf, // [262144, 3072] BF16
    blocks: Vec<NcBlockGpu>,
    // Recurrent GDP states (32 layers)
    gdp_conv_states: Vec<DeviceBuf>, // each [16896, 3] F32
    gdp_states: Vec<DeviceBuf>,      // each [24, 64, 128] F32 (768 KiB x 32 = 24 MiB exact)
    // DSA KV + Indexer K caches (8 layers)
    dsa_k_caches: Vec<DeviceBuf>,     // each [max_ctx, 256] BF16
    dsa_v_caches: Vec<DeviceBuf>,     // each [max_ctx, 256] BF16
    dsa_idx_k_caches: Vec<DeviceBuf>, // each [max_ctx, 128] BF16
    // Scratch buffers (sized for `NC_PREFILL_CHUNK = 64`; decode uses row 0)
    d_pos_dev: DeviceBuf,           // [1] I32
    prefill_tok_ids_dev: DeviceBuf, // [64] U32
    streams_buf: DeviceBuf,         // [64, 3, 3072] F32
    x_buf: DeviceBuf,               // [64, 3072] BF16
    shortcut_buf: DeviceBuf,        // [64, 3072] BF16
    update_buf: DeviceBuf,          // [64, 3072] F32
    gdp_in_buf: DeviceBuf,          // [64, 18528] F32
    gdp_conv_out: DeviceBuf,        // [64, 16896] F32
    gdp_out_bf16: DeviceBuf,        // [64, 1536] BF16
    dsa_qkv_buf: DeviceBuf,         // [128, 4608] F32
    dsa_out_bf16: DeviceBuf,        // [128, 4096] BF16
    dsa_split_o: DeviceBuf,         // [8, 16, 256] F32
    dsa_split_ml: DeviceBuf,        // [8, 16, 2] F32
    idx_k_raw: DeviceBuf,           // [64, 128] F32
    idx_q_norm: DeviceBuf,          // [3072] BF16
    idx_q_buf: DeviceBuf,           // [512] F32
    idx_w_buf: DeviceBuf,           // [4] F32
    idx_scores: DeviceBuf,          // [max_ctx] F32
    idx_topk_dev: DeviceBuf,        // [2048] I32
    dense_mid_f32: DeviceBuf,       // [64, 12288] F32 (cuBLASLt prefill output)
    dense_mid_bf16: DeviceBuf,      // [64, 12288] BF16
    moe_gate_down: DeviceBuf,       // [64, 1280] F32
    moe_top_ids: DeviceBuf,         // [64, 10] I32
    moe_top_weights: DeviceBuf,     // [64, 10] F32
    moe_mid_f16: DeviceBuf,         // [64, 10, 4096] FP16
    moe_w2_part_f32: DeviceBuf,     // [64, 10, 768] F32
    moe_out_lat_bf16: DeviceBuf,    // [64, 768] BF16
    logits_f32: DeviceBuf,          // [262144] F32
    argmax_vals: DeviceBuf,         // [256] F32
    argmax_ids: DeviceBuf,          // [256] U32
    out_tok_dev: DeviceBuf,         // [1] U32
    // Batched BF16 Tensor Core GEMM backend (`libcublasLt`)
    cublaslt: Option<CublasLtBf16>,
    lt_ws: Option<DeviceBuf>,
    // Full-step CUDA Graph capture for B=1 decode (`pos < NC_DSA_TOPK`)
    use_graph: bool,
    decode_graph: Option<CapturedGraphExec>,
}

unsafe impl Send for NemoChonkGpuEngine {}

impl NemoChonkGpuEngine {
    pub fn load_from_dir(dir: &Path, max_ctx: usize) -> Result<Self, String> {
        let t0 = Instant::now();
        let device_ordinal = std::env::var("LEANSONIC_GPU")
            .ok()
            .and_then(|s| s.parse::<i32>().ok())
            .unwrap_or(0);
        let ctx = CudaContextHandle::init(device_ordinal)?;
        let fns = NcKernelFns::compile(&ctx)?;
        let st = ShardedSafeTensors::open_dir(dir)
            .map_err(|e| format!("ShardedSafeTensors::open_dir: {e}"))?;

        let params_raw = std::fs::read_to_string(dir.join("params.json"))
            .map_err(|e| format!("read params.json: {e}"))?;
        let pat_key = "\"hybrid_layer_pattern\"";
        let pat_start = params_raw
            .find(pat_key)
            .ok_or("params.json missing hybrid_layer_pattern")?
            + pat_key.len();
        let pat_rest = params_raw[pat_start..].trim_start();
        let pat_rest = pat_rest
            .strip_prefix(':')
            .ok_or("bad hybrid_layer_pattern")?
            .trim_start();
        let pat_rest = pat_rest
            .strip_prefix('"')
            .ok_or("bad hybrid_layer_pattern quote")?;
        let pat_end = pat_rest
            .find('"')
            .ok_or("unterminated hybrid_layer_pattern")?;
        let pattern = &pat_rest[..pat_end];
        let plan = parse_hybrid_pattern(pattern)?;

        // Load root weights
        let tok_embd = DeviceBuf::from_host_bytes(
            &ctx,
            st.get("tok_embeddings.weight")
                .ok_or("missing tok_embeddings.weight")?
                .data,
        )?;
        let final_norm_w = DeviceBuf::from_host_bytes(
            &ctx,
            st.get("norm.weight").ok_or("missing norm.weight")?.data,
        )?;
        let final_read_w = load_read_weights(&st, "wide_residual_readout.read_logit")?;
        let output_weight = DeviceBuf::from_host_bytes(
            &ctx,
            st.get("output.weight").ok_or("missing output.weight")?.data,
        )?;

        let mut weight_bytes = tok_embd.byte_len + final_norm_w.byte_len + output_weight.byte_len;
        let mut exact_blocks_total = 0u64;
        let mut clamped_blocks_total = 0u64;
        let mut gdp_count = 0usize;
        let mut dsa_count = 0usize;
        let mut moe_count = 0usize;
        let mut blocks = Vec::with_capacity(plan.len());

        for pb in &plan {
            let ml = pb.mixer_layer;
            let attn_conn = load_wide_conn(&st, &format!("layers.{ml}.attention_connection"))?;
            let attn_norm_w = DeviceBuf::from_host_bytes(
                &ctx,
                st.get(&format!("layers.{ml}.attention_norm.weight"))
                    .ok_or_else(|| format!("missing layers.{ml}.attention_norm.weight"))?
                    .data,
            )?;
            weight_bytes += attn_norm_w.byte_len;

            let mixer = if pb.is_gdp {
                let idx = gdp_count;
                gdp_count += 1;
                let wq = st
                    .get(&format!("layers.{ml}.attention.wq.weight"))
                    .ok_or("missing gdp wq")?
                    .data;
                let wk_raw = st
                    .get(&format!("layers.{ml}.attention.wk.weight"))
                    .ok_or("missing gdp wk")?
                    .data;
                let wv_raw = st
                    .get(&format!("layers.{ml}.attention.wv.weight"))
                    .ok_or("missing gdp wv")?
                    .data;
                let wg = st
                    .get(&format!("layers.{ml}.attention.wo_gate.weight"))
                    .ok_or("missing gdp wo_gate")?
                    .data;
                let wbeta_raw = st
                    .get(&format!("layers.{ml}.attention.w_beta.weight"))
                    .ok_or("missing gdp w_beta")?
                    .data;
                let wdec = st
                    .get(&format!("layers.{ml}.attention.w_decay.weight"))
                    .ok_or("missing gdp w_decay")?
                    .data;

                let wk = reorder_gdp_hr_bf16(wk_raw, NC_GDP_HEADS, NC_GDP_R, NC_GDP_DK, NC_DIM);
                let wv = reorder_gdp_hr_bf16(wv_raw, NC_GDP_HEADS, NC_GDP_R, NC_GDP_DV, NC_DIM);
                let wbeta = reorder_gdp_hr_bf16(wbeta_raw, NC_GDP_HEADS, NC_GDP_R, 1, NC_DIM);

                let mut w_in_host = Vec::with_capacity(NC_GDP_IN_ROWS * NC_DIM * 2);
                w_in_host.extend_from_slice(wq);
                w_in_host.extend_from_slice(&wk);
                w_in_host.extend_from_slice(&wv);
                w_in_host.extend_from_slice(wg);
                w_in_host.extend_from_slice(&wbeta);
                w_in_host.extend_from_slice(wdec);
                let w_in = DeviceBuf::from_host_bytes(&ctx, &w_in_host)?;

                let qc = st
                    .get(&format!("layers.{ml}.attention.q_conv1d.weight"))
                    .ok_or("missing q_conv1d")?
                    .data;
                let kc_raw = st
                    .get(&format!("layers.{ml}.attention.k_conv1d.weight"))
                    .ok_or("missing k_conv1d")?
                    .data;
                let vc_raw = st
                    .get(&format!("layers.{ml}.attention.v_conv1d.weight"))
                    .ok_or("missing v_conv1d")?
                    .data;
                let kc =
                    reorder_gdp_hr_bf16(kc_raw, NC_GDP_HEADS, NC_GDP_R, NC_GDP_DK, NC_GDP_CONV_K);
                let vc =
                    reorder_gdp_hr_bf16(vc_raw, NC_GDP_HEADS, NC_GDP_R, NC_GDP_DV, NC_GDP_CONV_K);
                let mut conv_host = Vec::with_capacity(NC_GDP_CONV_CH * NC_GDP_CONV_K * 2);
                conv_host.extend_from_slice(qc);
                conv_host.extend_from_slice(&kc);
                conv_host.extend_from_slice(&vc);
                let conv_w = DeviceBuf::from_host_bytes(&ctx, &conv_host)?;

                let a_log = bf16_bytes_to_f32_vec(
                    st.get(&format!("layers.{ml}.attention.decay.A_log"))
                        .ok_or("missing A_log")?
                        .data,
                );
                let neg_exp_a_vec: Vec<f32> = a_log.into_iter().map(|v| -v.exp()).collect();
                let dt_bias_vec = bf16_bytes_to_f32_vec(
                    st.get(&format!("layers.{ml}.attention.decay.dt_bias"))
                        .ok_or("missing dt_bias")?
                        .data,
                );
                let neg_exp_a = DeviceBuf::from_host_bytes(&ctx, unsafe {
                    core::slice::from_raw_parts(
                        neg_exp_a_vec.as_ptr().cast::<u8>(),
                        neg_exp_a_vec.len() * 4,
                    )
                })?;
                let dt_bias = DeviceBuf::from_host_bytes(&ctx, unsafe {
                    core::slice::from_raw_parts(
                        dt_bias_vec.as_ptr().cast::<u8>(),
                        dt_bias_vec.len() * 4,
                    )
                })?;
                let o_norm_w = DeviceBuf::from_host_bytes(
                    &ctx,
                    st.get(&format!("layers.{ml}.attention.o_norm.weight"))
                        .ok_or("missing o_norm")?
                        .data,
                )?;
                let wo = DeviceBuf::from_host_bytes(
                    &ctx,
                    st.get(&format!("layers.{ml}.attention.wo.weight"))
                        .ok_or("missing gdp wo")?
                        .data,
                )?;
                weight_bytes += w_in.byte_len
                    + conv_w.byte_len
                    + neg_exp_a.byte_len
                    + dt_bias.byte_len
                    + o_norm_w.byte_len
                    + wo.byte_len;
                MixerGpu::Gdp(GdpMixerGpu {
                    gdp_idx: idx,
                    w_in,
                    conv_w,
                    neg_exp_a,
                    dt_bias,
                    o_norm_w,
                    wo,
                })
            } else {
                let idx = dsa_count;
                dsa_count += 1;
                let wq = st
                    .get(&format!("layers.{ml}.attention.wq.weight"))
                    .ok_or("missing dsa wq")?
                    .data;
                let wk = st
                    .get(&format!("layers.{ml}.attention.wk.weight"))
                    .ok_or("missing dsa wk")?
                    .data;
                let wv = st
                    .get(&format!("layers.{ml}.attention.wv.weight"))
                    .ok_or("missing dsa wv")?
                    .data;
                let mut qkv_host = Vec::with_capacity(wq.len() + wk.len() + wv.len());
                qkv_host.extend_from_slice(wq);
                qkv_host.extend_from_slice(wk);
                qkv_host.extend_from_slice(wv);
                let w_qkv = DeviceBuf::from_host_bytes(&ctx, &qkv_host)?;
                let wo = DeviceBuf::from_host_bytes(
                    &ctx,
                    st.get(&format!("layers.{ml}.attention.wo.weight"))
                        .ok_or("missing dsa wo")?
                        .data,
                )?;
                let idx_wk = DeviceBuf::from_host_bytes(
                    &ctx,
                    st.get(&format!("layers.{ml}.attention.indexer.wk.weight"))
                        .ok_or("missing indexer.wk")?
                        .data,
                )?;
                let idx_k_norm_w = DeviceBuf::from_host_bytes(
                    &ctx,
                    st.get(&format!("layers.{ml}.attention.indexer.k_norm.weight"))
                        .ok_or("missing indexer.k_norm.weight")?
                        .data,
                )?;
                let idx_k_norm_b = DeviceBuf::from_host_bytes(
                    &ctx,
                    st.get(&format!("layers.{ml}.attention.indexer.k_norm.bias"))
                        .ok_or("missing indexer.k_norm.bias")?
                        .data,
                )?;
                let idx_q_in_norm_w = DeviceBuf::from_host_bytes(
                    &ctx,
                    st.get(&format!(
                        "layers.{ml}.attention.indexer.q_input_norm.weight"
                    ))
                    .ok_or("missing indexer.q_input_norm.weight")?
                    .data,
                )?;
                let idx_q_in_norm_b = DeviceBuf::from_host_bytes(
                    &ctx,
                    st.get(&format!("layers.{ml}.attention.indexer.q_input_norm.bias"))
                        .ok_or("missing indexer.q_input_norm.bias")?
                        .data,
                )?;
                let idx_wq_b = DeviceBuf::from_host_bytes(
                    &ctx,
                    st.get(&format!("layers.{ml}.attention.indexer.wq_b.weight"))
                        .ok_or("missing indexer.wq_b")?
                        .data,
                )?;
                let idx_weights_proj = DeviceBuf::from_host_bytes(
                    &ctx,
                    st.get(&format!(
                        "layers.{ml}.attention.indexer.weights_proj.weight"
                    ))
                    .ok_or("missing indexer.weights_proj")?
                    .data,
                )?;
                weight_bytes += w_qkv.byte_len
                    + wo.byte_len
                    + idx_wk.byte_len
                    + idx_k_norm_w.byte_len
                    + idx_k_norm_b.byte_len
                    + idx_q_in_norm_w.byte_len
                    + idx_q_in_norm_b.byte_len
                    + idx_wq_b.byte_len
                    + idx_weights_proj.byte_len;
                MixerGpu::Dsa(DsaMixerGpu {
                    dsa_idx: idx,
                    w_qkv,
                    wo,
                    idx_wk,
                    idx_k_norm_w,
                    idx_k_norm_b,
                    idx_q_in_norm_w,
                    idx_q_in_norm_b,
                    idx_wq_b,
                    idx_weights_proj,
                })
            };

            let ffn = match pb.ffn_kind {
                '-' => {
                    let fl = pb.ffn_layer;
                    let conn = load_wide_conn(&st, &format!("layers.{fl}.ffn_connection"))?;
                    let norm_w = DeviceBuf::from_host_bytes(
                        &ctx,
                        st.get(&format!("layers.{fl}.ffn_norm.weight"))
                            .ok_or("missing dense ffn_norm")?
                            .data,
                    )?;
                    let w1 = DeviceBuf::from_host_bytes(
                        &ctx,
                        st.get(&format!("layers.{fl}.ffn.ffn.w1.weight"))
                            .ok_or("missing dense ffn.ffn.w1")?
                            .data,
                    )?;
                    let w2 = DeviceBuf::from_host_bytes(
                        &ctx,
                        st.get(&format!("layers.{fl}.ffn.ffn.w2.weight"))
                            .ok_or("missing dense ffn.ffn.w2")?
                            .data,
                    )?;
                    weight_bytes += norm_w.byte_len + w1.byte_len + w2.byte_len;
                    FfnGpu::Dense(DenseFfnGpu {
                        conn,
                        norm_w,
                        w1,
                        w2,
                    })
                }
                'E' => {
                    let fl = pb.ffn_layer;
                    moe_count += 1;
                    let conn = load_wide_conn(&st, &format!("layers.{fl}.ffn_connection"))?;
                    let norm_w = DeviceBuf::from_host_bytes(
                        &ctx,
                        st.get(&format!("layers.{fl}.ffn_norm.weight"))
                            .ok_or("missing moe ffn_norm")?
                            .data,
                    )?;
                    let shortcut_read_w = load_read_weights(
                        &st,
                        &format!("layers.{fl}.shortcut_moe_reader.read_logit"),
                    )?;
                    let shortcut_norm_w = DeviceBuf::from_host_bytes(
                        &ctx,
                        st.get(&format!("layers.{fl}.shortcut_moe_pre_norm.weight"))
                            .ok_or("missing shortcut_moe_pre_norm")?
                            .data,
                    )?;
                    let gate_raw = st
                        .get(&format!("layers.{fl}.gate.weight"))
                        .ok_or("missing gate.weight")?
                        .data;
                    let down_raw = st
                        .get(&format!("layers.{fl}.routed_expert_down_proj.weight"))
                        .ok_or("missing routed_expert_down_proj")?
                        .data;
                    let mut gd_host = Vec::with_capacity(gate_raw.len() + down_raw.len());
                    gd_host.extend_from_slice(gate_raw);
                    gd_host.extend_from_slice(down_raw);
                    let w_gate_down = DeviceBuf::from_host_bytes(&ctx, &gd_host)?;
                    let router_biases = DeviceBuf::from_host_bytes(
                        &ctx,
                        st.get(&format!("layers.{fl}.router_biases"))
                            .ok_or("missing router_biases")?
                            .data,
                    )?;
                    let routed_norm_w = DeviceBuf::from_host_bytes(
                        &ctx,
                        st.get(&format!("layers.{fl}.routed_expert_norm.weight"))
                            .ok_or("missing routed_expert_norm")?
                            .data,
                    )?;
                    let routed_up_proj = DeviceBuf::from_host_bytes(
                        &ctx,
                        st.get(&format!("layers.{fl}.routed_expert_up_proj.weight"))
                            .ok_or("missing routed_expert_up_proj")?
                            .data,
                    )?;
                    let shared_w1 = DeviceBuf::from_host_bytes(
                        &ctx,
                        st.get(&format!("layers.{fl}.shared_experts.w1.weight"))
                            .ok_or("missing shared_experts.w1")?
                            .data,
                    )?;
                    let shared_w2 = DeviceBuf::from_host_bytes(
                        &ctx,
                        st.get(&format!("layers.{fl}.shared_experts.w2.weight"))
                            .ok_or("missing shared_experts.w2")?
                            .data,
                    )?;

                    let (w1_data, w1_scale, w1_scale2, ex1, cl1) = pack_moe_experts_layer(
                        &ctx,
                        &st,
                        fl,
                        "w1",
                        NC_MOE_HIDDEN,
                        NC_MOE_LATENT / 2,
                        NC_MOE_LATENT / 32,
                    )?;
                    let (w2_data, w2_scale, w2_scale2, ex2, cl2) = pack_moe_experts_layer(
                        &ctx,
                        &st,
                        fl,
                        "w2",
                        NC_MOE_LATENT,
                        NC_MOE_HIDDEN / 2,
                        NC_MOE_HIDDEN / 32,
                    )?;
                    exact_blocks_total += ex1 + ex2;
                    clamped_blocks_total += cl1 + cl2;

                    weight_bytes += norm_w.byte_len
                        + shortcut_norm_w.byte_len
                        + w_gate_down.byte_len
                        + router_biases.byte_len
                        + routed_norm_w.byte_len
                        + routed_up_proj.byte_len
                        + shared_w1.byte_len
                        + shared_w2.byte_len
                        + w1_data.byte_len
                        + w1_scale.byte_len
                        + w1_scale2.byte_len
                        + w2_data.byte_len
                        + w2_scale.byte_len
                        + w2_scale2.byte_len;
                    FfnGpu::Moe(MoeFfnGpu {
                        conn,
                        norm_w,
                        shortcut_read_w,
                        shortcut_norm_w,
                        w_gate_down,
                        router_biases,
                        routed_norm_w,
                        routed_up_proj,
                        shared_w1,
                        shared_w2,
                        w1_data,
                        w1_scale,
                        w1_scale2,
                        w2_data,
                        w2_scale,
                        w2_scale2,
                    })
                }
                _ => FfnGpu::None,
            };

            blocks.push(NcBlockGpu {
                attn_conn,
                attn_norm_w,
                mixer,
                ffn,
            });
        }

        if gdp_count != NC_GDP_LAYERS || dsa_count != NC_DSA_LAYERS || moe_count != NC_MOE_LAYERS {
            return Err(format!(
                "block count mismatch: gdp={gdp_count} dsa={dsa_count} moe={moe_count}"
            ));
        }

        // Allocate GDP recurrent states (24 MiB exact) + conv1d states (6.2 MiB)
        let mut gdp_conv_states = Vec::with_capacity(NC_GDP_LAYERS);
        let mut gdp_states = Vec::with_capacity(NC_GDP_LAYERS);
        for _ in 0..NC_GDP_LAYERS {
            gdp_conv_states.push(DeviceBuf::alloc_zeroed(&ctx, NC_GDP_CONV_CH * 3 * 4)?);
            gdp_states.push(DeviceBuf::alloc_zeroed(
                &ctx,
                NC_GDP_HEADS * NC_GDP_DV * NC_GDP_DK * 4,
            )?);
        }

        // Allocate DSA KV + Indexer K caches
        let mut dsa_k_caches = Vec::with_capacity(NC_DSA_LAYERS);
        let mut dsa_v_caches = Vec::with_capacity(NC_DSA_LAYERS);
        let mut dsa_idx_k_caches = Vec::with_capacity(NC_DSA_LAYERS);
        for _ in 0..NC_DSA_LAYERS {
            dsa_k_caches.push(DeviceBuf::alloc_zeroed(
                &ctx,
                max_ctx * NC_DSA_HEAD_DIM * 2,
            )?);
            dsa_v_caches.push(DeviceBuf::alloc_zeroed(
                &ctx,
                max_ctx * NC_DSA_HEAD_DIM * 2,
            )?);
            dsa_idx_k_caches.push(DeviceBuf::alloc_zeroed(&ctx, max_ctx * NC_DSA_IDX_DIM * 2)?);
        }

        // Scratch buffers sized for `NC_PREFILL_CHUNK = 64` (~58 MiB total including 32 MiB cuBLASLt ws)
        let c = NC_PREFILL_CHUNK;
        let d_pos_dev = DeviceBuf::alloc_zeroed(&ctx, 4)?;
        let prefill_tok_ids_dev = DeviceBuf::alloc_zeroed(&ctx, c * 4)?;
        let streams_buf = DeviceBuf::alloc_zeroed(&ctx, c * NC_STREAMS * NC_DIM * 4)?;
        let x_buf = DeviceBuf::alloc_zeroed(&ctx, c * NC_DIM * 2)?;
        let shortcut_buf = DeviceBuf::alloc_zeroed(&ctx, c * NC_DIM * 2)?;
        let update_buf = DeviceBuf::alloc_zeroed(&ctx, c * NC_DIM * 4)?;
        let gdp_in_buf = DeviceBuf::alloc_zeroed(&ctx, c * NC_GDP_IN_ROWS * 4)?;
        let gdp_conv_out = DeviceBuf::alloc_zeroed(&ctx, c * NC_GDP_CONV_CH * 4)?;
        let gdp_out_bf16 = DeviceBuf::alloc_zeroed(&ctx, c * NC_GDP_V_TOTAL * 2)?;
        let dsa_qkv_buf =
            DeviceBuf::alloc_zeroed(&ctx, c * (NC_DSA_HEADS * NC_DSA_HEAD_DIM + 512) * 4)?;
        let dsa_out_bf16 = DeviceBuf::alloc_zeroed(&ctx, c * NC_DSA_HEADS * NC_DSA_HEAD_DIM * 2)?;
        let dsa_split_o =
            DeviceBuf::alloc_zeroed(&ctx, NC_DSA_SPLIT_KV * NC_DSA_HEADS * NC_DSA_HEAD_DIM * 4)?;
        let dsa_split_ml = DeviceBuf::alloc_zeroed(&ctx, NC_DSA_SPLIT_KV * NC_DSA_HEADS * 2 * 4)?;
        let idx_k_raw = DeviceBuf::alloc_zeroed(&ctx, c * NC_DSA_IDX_DIM * 4)?;
        let idx_q_norm = DeviceBuf::alloc_zeroed(&ctx, NC_DIM * 2)?;
        let idx_q_buf = DeviceBuf::alloc_zeroed(&ctx, NC_DSA_IDX_HEADS * NC_DSA_IDX_DIM * 4)?;
        let idx_w_buf = DeviceBuf::alloc_zeroed(&ctx, NC_DSA_IDX_HEADS * 4)?;
        let idx_scores = DeviceBuf::alloc_zeroed(&ctx, max_ctx * 4)?;
        let idx_topk_dev = DeviceBuf::alloc_zeroed(&ctx, NC_DSA_TOPK * 4)?;
        let dense_mid_f32 = DeviceBuf::alloc_zeroed(&ctx, c * NC_HIDDEN_DIM * 4)?;
        let dense_mid_bf16 = DeviceBuf::alloc_zeroed(&ctx, c * NC_HIDDEN_DIM * 2)?;
        let moe_gate_down =
            DeviceBuf::alloc_zeroed(&ctx, c * (NC_MOE_EXPERTS + NC_MOE_LATENT) * 4)?;
        let moe_top_ids = DeviceBuf::alloc_zeroed(&ctx, c * NC_MOE_TOPK * 4)?;
        let moe_top_weights = DeviceBuf::alloc_zeroed(&ctx, c * NC_MOE_TOPK * 4)?;
        let moe_mid_f16 = DeviceBuf::alloc_zeroed(&ctx, c * NC_MOE_TOPK * NC_MOE_HIDDEN * 2)?;
        let moe_w2_part_f32 = DeviceBuf::alloc_zeroed(&ctx, c * NC_MOE_TOPK * NC_MOE_LATENT * 4)?;
        let moe_out_lat_bf16 = DeviceBuf::alloc_zeroed(&ctx, c * NC_MOE_LATENT * 2)?;
        let logits_f32 = DeviceBuf::alloc_zeroed(&ctx, NC_VOCAB * 4)?;
        let argmax_vals = DeviceBuf::alloc_zeroed(&ctx, 256 * 4)?;
        let argmax_ids = DeviceBuf::alloc_zeroed(&ctx, 256 * 4)?;
        let out_tok_dev = DeviceBuf::alloc_zeroed(&ctx, 4)?;

        let lt_ws_bytes: usize = 32 * 1024 * 1024;
        let cublaslt = CublasLtBf16::try_load(lt_ws_bytes);
        let lt_ws = if cublaslt.is_some() {
            Some(DeviceBuf::alloc_uninit(&ctx, lt_ws_bytes)?)
        } else {
            None
        };

        let total_blks = (exact_blocks_total + clamped_blocks_total).max(1);
        let exact_pct = (exact_blocks_total as f64) * 100.0 / (total_blks as f64);
        let (free_vram, total_vram) = ctx.mem_info().unwrap_or((0, 0));
        eprintln!(
            "[nemochonk] loaded 40-block (32 GDP + 8 DSA, 28 MoE + 4 Dense) on `{}` in {:.2}s \
             (weights={:.2} GiB, free={:.2}/{:.2} GiB, max_ctx={}, algebraic MXFP4->NVFP4 exact={:.4}% [{}/{}])",
            ctx.device_name,
            t0.elapsed().as_secs_f64(),
            weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            free_vram as f64 / (1024.0 * 1024.0 * 1024.0),
            total_vram as f64 / (1024.0 * 1024.0 * 1024.0),
            max_ctx,
            exact_pct,
            exact_blocks_total,
            total_blks,
        );

        Ok(Self {
            ctx,
            fns,
            max_ctx,
            pos: 0,
            tok_embd,
            final_norm_w,
            final_read_w,
            output_weight,
            blocks,
            gdp_conv_states,
            gdp_states,
            dsa_k_caches,
            dsa_v_caches,
            dsa_idx_k_caches,
            d_pos_dev,
            prefill_tok_ids_dev,
            streams_buf,
            x_buf,
            shortcut_buf,
            update_buf,
            gdp_in_buf,
            gdp_conv_out,
            gdp_out_bf16,
            dsa_qkv_buf,
            dsa_out_bf16,
            dsa_split_o,
            dsa_split_ml,
            idx_k_raw,
            idx_q_norm,
            idx_q_buf,
            idx_w_buf,
            idx_scores,
            idx_topk_dev,
            dense_mid_f32,
            dense_mid_bf16,
            moe_gate_down,
            moe_top_ids,
            moe_top_weights,
            moe_mid_f16,
            moe_w2_part_f32,
            moe_out_lat_bf16,
            logits_f32,
            argmax_vals,
            argmax_ids,
            out_tok_dev,
            cublaslt,
            lt_ws,
            use_graph: true,
            decode_graph: None,
        })
    }

    pub fn set_use_graph(&mut self, use_graph: bool) {
        self.use_graph = use_graph;
        if !use_graph {
            self.decode_graph = None;
        }
    }

    pub fn reset(&mut self) -> Result<(), String> {
        self.pos = 0;
        for buf in self.gdp_conv_states.iter().chain(self.gdp_states.iter()) {
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemsetD8_v2)(buf.ptr, 0, buf.byte_len),
                    "cuMemsetD8_v2(gdp_state)",
                )?;
            }
        }
        self.ctx.sync_compute()
    }

    #[inline]
    unsafe fn launch(
        &self,
        func: CUfunction,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        params: &mut [*mut c_void],
        stream: CUstream,
    ) -> Result<(), String> {
        check_cu(
            (self.ctx.api.cuLaunchKernel)(
                func,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                0,
                stream,
                params.as_mut_ptr(),
                core::ptr::null_mut(),
            ),
            "cuLaunchKernel(nemochonk)",
        )
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_bf16_gemv(
        &self,
        w_ptr: CUdeviceptr,
        x_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        m: i32,
        k: i32,
        b: i32,
        mode: i32,
        stream: CUstream,
    ) -> Result<(), String> {
        // Use 2-row register-sharing GEMV for B=1 large projections (2x less X traffic + 2x weight MLP!).
        if b == 1 && m >= 3072 && (m % 16) == 0 {
            let mut p_w = w_ptr;
            let mut p_x = x_ptr;
            let mut p_o = out_ptr;
            let mut pm = m;
            let mut pk = k;
            let mut pmode = mode;
            let mut args: [*mut c_void; 6] = [
                (&mut p_w as *mut CUdeviceptr).cast(),
                (&mut p_x as *mut CUdeviceptr).cast(),
                (&mut p_o as *mut CUdeviceptr).cast(),
                (&mut pm as *mut i32).cast(),
                (&mut pk as *mut i32).cast(),
                (&mut pmode as *mut i32).cast(),
            ];
            let gx = (m as u32) / 16;
            return self.launch(
                self.fns.bf16_gemv_2r,
                (gx, 1, 1),
                (256, 1, 1),
                &mut args,
                stream,
            );
        }
        let mut p_w = w_ptr;
        let mut p_x = x_ptr;
        let mut p_o = out_ptr;
        let mut pm = m;
        let mut pk = k;
        let mut pb = b;
        let mut pmode = mode;
        let mut args: [*mut c_void; 7] = [
            (&mut p_w as *mut CUdeviceptr).cast(),
            (&mut p_x as *mut CUdeviceptr).cast(),
            (&mut p_o as *mut CUdeviceptr).cast(),
            (&mut pm as *mut i32).cast(),
            (&mut pk as *mut i32).cast(),
            (&mut pb as *mut i32).cast(),
            (&mut pmode as *mut i32).cast(),
        ];
        // Adaptive warps/CTA to eliminate wave quantization on small-M shapes (idx_wk M=128, w_gate_down M=1280).
        let warps_per_cta: u32 = if m <= 256 {
            1
        } else if m <= 1536 {
            4
        } else {
            8
        };
        let gx = (m as u32).div_ceil(warps_per_cta);
        self.launch(
            self.fns.bf16_gemv,
            (gx, b as u32, 1),
            (warps_per_cta * 32, 1, 1),
            &mut args,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_bf16_linear_batch(
        &self,
        w_ptr: CUdeviceptr,
        x_ptr: CUdeviceptr,
        out_f32_ptr: CUdeviceptr,
        m: i32,
        k: i32,
        b: i32,
        accumulate: bool,
        stream: CUstream,
    ) -> Result<(), String> {
        if b >= 4 {
            if let (Some(ref lt), Some(ref ws)) = (&self.cublaslt, &self.lt_ws) {
                return lt.gemm_bf16(
                    w_ptr,
                    x_ptr,
                    out_f32_ptr,
                    m,
                    b,
                    k,
                    true,
                    if accumulate { 1.0 } else { 0.0 },
                    ws.ptr,
                    stream,
                );
            }
        }
        self.launch_bf16_gemv(
            w_ptr,
            x_ptr,
            out_f32_ptr,
            m,
            k,
            b,
            if accumulate { 1 } else { 0 },
            stream,
        )
    }

    unsafe fn launch_wide_write_and_read_batch(
        &self,
        write_conn: WideConnHost,
        read_w: [f32; 3],
        norm_w_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        b: i32,
        stream: CUstream,
    ) -> Result<(), String> {
        let mut p_str = self.streams_buf.ptr;
        let mut p_upd = self.update_buf.ptr;
        let mut r0 = write_conn.ret_w[0];
        let mut r1 = write_conn.ret_w[1];
        let mut r2 = write_conn.ret_w[2];
        let mut w0 = write_conn.write_w[0];
        let mut w1 = write_conn.write_w[1];
        let mut w2 = write_conn.write_w[2];
        let mut rw0 = read_w[0];
        let mut rw1 = read_w[1];
        let mut rw2 = read_w[2];
        let mut p_nw = norm_w_ptr;
        let mut p_o = out_ptr;
        let mut eps = NC_EPS_RMS;
        let mut pb = b;
        let mut args: [*mut c_void; 15] = [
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
            (&mut p_o as *mut CUdeviceptr).cast(),
            (&mut eps as *mut f32).cast(),
            (&mut pb as *mut i32).cast(),
        ];
        self.launch(
            self.fns.wide_write_and_read_rmsnorm,
            (b as u32, 1, 1),
            (256, 1, 1),
            &mut args,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_wide_write_and_read_dual_batch(
        &self,
        write_conn: WideConnHost,
        read_wa: [f32; 3],
        norm_wa_ptr: CUdeviceptr,
        out_a_ptr: CUdeviceptr,
        read_wb: [f32; 3],
        norm_wb_ptr: CUdeviceptr,
        out_b_ptr: CUdeviceptr,
        b: i32,
        stream: CUstream,
    ) -> Result<(), String> {
        let mut p_str = self.streams_buf.ptr;
        let mut p_upd = self.update_buf.ptr;
        let mut r0 = write_conn.ret_w[0];
        let mut r1 = write_conn.ret_w[1];
        let mut r2 = write_conn.ret_w[2];
        let mut w0 = write_conn.write_w[0];
        let mut w1 = write_conn.write_w[1];
        let mut w2 = write_conn.write_w[2];
        let mut rw0a = read_wa[0];
        let mut rw1a = read_wa[1];
        let mut rw2a = read_wa[2];
        let mut p_nwa = norm_wa_ptr;
        let mut p_oa = out_a_ptr;
        let mut rw0b = read_wb[0];
        let mut rw1b = read_wb[1];
        let mut rw2b = read_wb[2];
        let mut p_nwb = norm_wb_ptr;
        let mut p_ob = out_b_ptr;
        let mut eps = NC_EPS_RMS;
        let mut pb = b;
        let mut args: [*mut c_void; 20] = [
            (&mut p_str as *mut CUdeviceptr).cast(),
            (&mut p_upd as *mut CUdeviceptr).cast(),
            (&mut r0 as *mut f32).cast(),
            (&mut r1 as *mut f32).cast(),
            (&mut r2 as *mut f32).cast(),
            (&mut w0 as *mut f32).cast(),
            (&mut w1 as *mut f32).cast(),
            (&mut w2 as *mut f32).cast(),
            (&mut rw0a as *mut f32).cast(),
            (&mut rw1a as *mut f32).cast(),
            (&mut rw2a as *mut f32).cast(),
            (&mut p_nwa as *mut CUdeviceptr).cast(),
            (&mut p_oa as *mut CUdeviceptr).cast(),
            (&mut rw0b as *mut f32).cast(),
            (&mut rw1b as *mut f32).cast(),
            (&mut rw2b as *mut f32).cast(),
            (&mut p_nwb as *mut CUdeviceptr).cast(),
            (&mut p_ob as *mut CUdeviceptr).cast(),
            (&mut eps as *mut f32).cast(),
            (&mut pb as *mut i32).cast(),
        ];
        self.launch(
            self.fns.wide_write_and_read_rmsnorm_dual,
            (b as u32, 1, 1),
            (256, 1, 1),
            &mut args,
            stream,
        )
    }

    unsafe fn launch_wide_write_and_read(
        &self,
        write_conn: WideConnHost,
        read_w: [f32; 3],
        norm_w_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        stream: CUstream,
    ) -> Result<(), String> {
        let mut p_str = self.streams_buf.ptr;
        let mut p_upd = self.update_buf.ptr;
        let mut r0 = write_conn.ret_w[0];
        let mut r1 = write_conn.ret_w[1];
        let mut r2 = write_conn.ret_w[2];
        let mut w0 = write_conn.write_w[0];
        let mut w1 = write_conn.write_w[1];
        let mut w2 = write_conn.write_w[2];
        let mut rw0 = read_w[0];
        let mut rw1 = read_w[1];
        let mut rw2 = read_w[2];
        let mut p_nw = norm_w_ptr;
        let mut p_o = out_ptr;
        let mut eps = NC_EPS_RMS;
        let mut pb = 1i32;
        let mut args: [*mut c_void; 15] = [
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
            (&mut p_o as *mut CUdeviceptr).cast(),
            (&mut eps as *mut f32).cast(),
            (&mut pb as *mut i32).cast(),
        ];
        self.launch(
            self.fns.wide_write_and_read_rmsnorm,
            (1, 1, 1),
            (256, 1, 1),
            &mut args,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_wide_write_and_read_dual(
        &self,
        write_conn: WideConnHost,
        read_wa: [f32; 3],
        norm_wa_ptr: CUdeviceptr,
        out_a_ptr: CUdeviceptr,
        read_wb: [f32; 3],
        norm_wb_ptr: CUdeviceptr,
        out_b_ptr: CUdeviceptr,
        stream: CUstream,
    ) -> Result<(), String> {
        let mut p_str = self.streams_buf.ptr;
        let mut p_upd = self.update_buf.ptr;
        let mut r0 = write_conn.ret_w[0];
        let mut r1 = write_conn.ret_w[1];
        let mut r2 = write_conn.ret_w[2];
        let mut w0 = write_conn.write_w[0];
        let mut w1 = write_conn.write_w[1];
        let mut w2 = write_conn.write_w[2];
        let mut rw0a = read_wa[0];
        let mut rw1a = read_wa[1];
        let mut rw2a = read_wa[2];
        let mut p_nwa = norm_wa_ptr;
        let mut p_oa = out_a_ptr;
        let mut rw0b = read_wb[0];
        let mut rw1b = read_wb[1];
        let mut rw2b = read_wb[2];
        let mut p_nwb = norm_wb_ptr;
        let mut p_ob = out_b_ptr;
        let mut eps = NC_EPS_RMS;
        let mut pb = 1i32;
        let mut args: [*mut c_void; 20] = [
            (&mut p_str as *mut CUdeviceptr).cast(),
            (&mut p_upd as *mut CUdeviceptr).cast(),
            (&mut r0 as *mut f32).cast(),
            (&mut r1 as *mut f32).cast(),
            (&mut r2 as *mut f32).cast(),
            (&mut w0 as *mut f32).cast(),
            (&mut w1 as *mut f32).cast(),
            (&mut w2 as *mut f32).cast(),
            (&mut rw0a as *mut f32).cast(),
            (&mut rw1a as *mut f32).cast(),
            (&mut rw2a as *mut f32).cast(),
            (&mut p_nwa as *mut CUdeviceptr).cast(),
            (&mut p_oa as *mut CUdeviceptr).cast(),
            (&mut rw0b as *mut f32).cast(),
            (&mut rw1b as *mut f32).cast(),
            (&mut rw2b as *mut f32).cast(),
            (&mut p_nwb as *mut CUdeviceptr).cast(),
            (&mut p_ob as *mut CUdeviceptr).cast(),
            (&mut eps as *mut f32).cast(),
            (&mut pb as *mut i32).cast(),
        ];
        self.launch(
            self.fns.wide_write_and_read_rmsnorm_dual,
            (1, 1, 1),
            (256, 1, 1),
            &mut args,
            stream,
        )
    }

    /// Record a full single-token forward pass on `stream`.
    /// When `use_dev_state` is true (CUDA Graph capture mode), reads `tok_id` from `out_tok_dev`
    /// and `pos` from `d_pos_dev`, assumes `pos < NC_DSA_TOPK`, and increments `d_pos_dev` inside
    /// `nc_argmax_stage2` so the captured graph replays across all decode steps with ZERO host copies!
    fn record_single_token_on_stream(
        &self,
        stream: CUstream,
        use_dev_state: bool,
        token_id_imm: u32,
        pos_imm: usize,
        compute_logits: bool,
    ) -> Result<(), String> {
        let seq_len = pos_imm + 1;
        let d_pos_ptr: CUdeviceptr = if use_dev_state { self.d_pos_dev.ptr } else { 0 };
        let d_tok_ptr: CUdeviceptr = if use_dev_state {
            self.out_tok_dev.ptr
        } else {
            0
        };

        unsafe {
            // 1. Embedding -> 3 Wide Residual streams
            {
                let mut p_emb = self.tok_embd.ptr;
                let mut p_dtok = d_tok_ptr;
                let mut tid_val = token_id_imm;
                let mut p_str = self.streams_buf.ptr;
                let mut args: [*mut c_void; 4] = [
                    (&mut p_emb as *mut CUdeviceptr).cast(),
                    (&mut p_dtok as *mut CUdeviceptr).cast(),
                    (&mut tid_val as *mut u32).cast(),
                    (&mut p_str as *mut CUdeviceptr).cast(),
                ];
                self.launch(
                    self.fns.embed_wide_init,
                    ((NC_DIM as u32).div_ceil(256), 1, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )?;
            }

            // 1b. Initial Wide Residual read for block 0 (all subsequent reads are fused with the previous write!)
            {
                let b0 = &self.blocks[0];
                if let FfnGpu::Moe(ref moe) = b0.ffn {
                    let mut p_str = self.streams_buf.ptr;
                    let mut rw0a = b0.attn_conn.read_w[0];
                    let mut rw1a = b0.attn_conn.read_w[1];
                    let mut rw2a = b0.attn_conn.read_w[2];
                    let mut p_nwa = b0.attn_norm_w.ptr;
                    let mut p_oa = self.x_buf.ptr;
                    let mut rw0b = moe.shortcut_read_w[0];
                    let mut rw1b = moe.shortcut_read_w[1];
                    let mut rw2b = moe.shortcut_read_w[2];
                    let mut p_nwb = moe.shortcut_norm_w.ptr;
                    let mut p_ob = self.shortcut_buf.ptr;
                    let mut eps = NC_EPS_RMS;
                    let mut pb = 1i32;
                    let mut args: [*mut c_void; 13] = [
                        (&mut p_str as *mut CUdeviceptr).cast(),
                        (&mut rw0a as *mut f32).cast(),
                        (&mut rw1a as *mut f32).cast(),
                        (&mut rw2a as *mut f32).cast(),
                        (&mut p_nwa as *mut CUdeviceptr).cast(),
                        (&mut p_oa as *mut CUdeviceptr).cast(),
                        (&mut rw0b as *mut f32).cast(),
                        (&mut rw1b as *mut f32).cast(),
                        (&mut rw2b as *mut f32).cast(),
                        (&mut p_nwb as *mut CUdeviceptr).cast(),
                        (&mut p_ob as *mut CUdeviceptr).cast(),
                        (&mut eps as *mut f32).cast(),
                        (&mut pb as *mut i32).cast(),
                    ];
                    self.launch(
                        self.fns.wide_read_rmsnorm_dual,
                        (1, 1, 1),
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
                    let mut pb = 1i32;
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
                        (1, 1, 1),
                        (256, 1, 1),
                        &mut args,
                        stream,
                    )?;
                }
            }

            // 2. All 40 hybrid blocks (every write is FUSED with the next sublayer's read+RMSNorm!)
            let n_blocks = self.blocks.len();
            for bi in 0..n_blocks {
                let blk = &self.blocks[bi];

                // 2a. Mixer: GDP (M) or DSA (*)
                match &blk.mixer {
                    MixerGpu::Gdp(gdp) => {
                        self.launch_bf16_gemv(
                            gdp.w_in.ptr,
                            self.x_buf.ptr,
                            self.gdp_in_buf.ptr,
                            NC_GDP_IN_ROWS as i32,
                            NC_DIM as i32,
                            1,
                            0,
                            stream,
                        )?;
                        {
                            let mut p_raw = self.gdp_in_buf.ptr;
                            let mut p_cw = gdp.conv_w.ptr;
                            let mut p_cs = self.gdp_conv_states[gdp.gdp_idx].ptr;
                            let mut p_co = self.gdp_conv_out.ptr;
                            let mut args: [*mut c_void; 4] = [
                                (&mut p_raw as *mut CUdeviceptr).cast(),
                                (&mut p_cw as *mut CUdeviceptr).cast(),
                                (&mut p_cs as *mut CUdeviceptr).cast(),
                                (&mut p_co as *mut CUdeviceptr).cast(),
                            ];
                            self.launch(
                                self.fns.gdp_conv_silu_step,
                                ((NC_GDP_CONV_CH as u32).div_ceil(256), 1, 1),
                                (256, 1, 1),
                                &mut args,
                                stream,
                            )?;
                        }
                        {
                            let mut p_co = self.gdp_conv_out.ptr;
                            let mut p_gate = self.gdp_in_buf.ptr + (NC_GDP_CONV_CH * 4) as u64;
                            let mut p_beta = p_gate + (NC_GDP_V_TOTAL * 4) as u64;
                            let mut p_dec = p_beta + (NC_GDP_HEADS * NC_GDP_R * 4) as u64;
                            let mut p_nea = gdp.neg_exp_a.ptr;
                            let mut p_dtb = gdp.dt_bias.ptr;
                            let mut p_onw = gdp.o_norm_w.ptr;
                            let mut p_st = self.gdp_states[gdp.gdp_idx].ptr;
                            let mut p_out = self.gdp_out_bf16.ptr;
                            let mut eps = NC_EPS_RMS;
                            let mut args: [*mut c_void; 10] = [
                                (&mut p_co as *mut CUdeviceptr).cast(),
                                (&mut p_gate as *mut CUdeviceptr).cast(),
                                (&mut p_beta as *mut CUdeviceptr).cast(),
                                (&mut p_dec as *mut CUdeviceptr).cast(),
                                (&mut p_nea as *mut CUdeviceptr).cast(),
                                (&mut p_dtb as *mut CUdeviceptr).cast(),
                                (&mut p_onw as *mut CUdeviceptr).cast(),
                                (&mut p_st as *mut CUdeviceptr).cast(),
                                (&mut p_out as *mut CUdeviceptr).cast(),
                                (&mut eps as *mut f32).cast(),
                            ];
                            self.launch(
                                self.fns.gdp_householder3_step,
                                (NC_GDP_HEADS as u32, 1, 1),
                                (512, 1, 1),
                                &mut args,
                                stream,
                            )?;
                        }
                        self.launch_bf16_gemv(
                            gdp.wo.ptr,
                            self.gdp_out_bf16.ptr,
                            self.update_buf.ptr,
                            NC_DIM as i32,
                            NC_GDP_V_TOTAL as i32,
                            1,
                            0,
                            stream,
                        )?;
                    }
                    MixerGpu::Dsa(dsa) => {
                        self.launch_bf16_gemv(
                            dsa.w_qkv.ptr,
                            self.x_buf.ptr,
                            self.dsa_qkv_buf.ptr,
                            (NC_DSA_HEADS * NC_DSA_HEAD_DIM + 512) as i32,
                            NC_DIM as i32,
                            1,
                            0,
                            stream,
                        )?;
                        self.launch_bf16_gemv(
                            dsa.idx_wk.ptr,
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
                            let mut p_knw = dsa.idx_k_norm_w.ptr;
                            let mut p_knb = dsa.idx_k_norm_b.ptr;
                            let mut p_kc = self.dsa_k_caches[dsa.dsa_idx].ptr;
                            let mut p_vc = self.dsa_v_caches[dsa.dsa_idx].ptr;
                            let mut p_ikc = self.dsa_idx_k_caches[dsa.dsa_idx].ptr;
                            let mut p_dp = d_pos_ptr;
                            let mut p_pos = pos_imm as i32;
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
                            self.launch(
                                self.fns.dsa_kv_and_idx_k_store,
                                (1, 1, 1),
                                (256, 1, 1),
                                &mut args,
                                stream,
                            )?;
                        }
                        let (topk_ptr, n_attend) = if !use_dev_state && seq_len > NC_DSA_TOPK {
                            let mut p_x = self.x_buf.ptr;
                            let mut p_w = dsa.idx_q_in_norm_w.ptr;
                            let mut p_b = dsa.idx_q_in_norm_b.ptr;
                            let mut p_o = self.idx_q_norm.ptr;
                            let mut eps = NC_EPS_IDX_LN;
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
                            self.launch_bf16_gemv(
                                dsa.idx_wq_b.ptr,
                                self.idx_q_norm.ptr,
                                self.idx_q_buf.ptr,
                                (NC_DSA_IDX_HEADS * NC_DSA_IDX_DIM) as i32,
                                NC_DIM as i32,
                                1,
                                0,
                                stream,
                            )?;
                            self.launch_bf16_gemv(
                                dsa.idx_weights_proj.ptr,
                                self.x_buf.ptr,
                                self.idx_w_buf.ptr,
                                NC_DSA_IDX_HEADS as i32,
                                NC_DIM as i32,
                                1,
                                0,
                                stream,
                            )?;
                            {
                                let mut p_qi = self.idx_q_buf.ptr;
                                let mut p_wi = self.idx_w_buf.ptr;
                                let mut p_ik = self.dsa_idx_k_caches[dsa.dsa_idx].ptr;
                                let mut p_sc = self.idx_scores.ptr;
                                let mut p_sl = seq_len as i32;
                                let mut args: [*mut c_void; 5] = [
                                    (&mut p_qi as *mut CUdeviceptr).cast(),
                                    (&mut p_wi as *mut CUdeviceptr).cast(),
                                    (&mut p_ik as *mut CUdeviceptr).cast(),
                                    (&mut p_sc as *mut CUdeviceptr).cast(),
                                    (&mut p_sl as *mut i32).cast(),
                                ];
                                self.launch(
                                    self.fns.dsa_indexer_scores,
                                    ((seq_len as u32).div_ceil(8), 1, 1),
                                    (256, 1, 1),
                                    &mut args,
                                    stream,
                                )?;
                            }
                            self.ctx.sync_compute()?;
                            let mut scores_host = vec![0.0f32; seq_len];
                            self.idx_scores.copy_to_host_f32(&mut scores_host)?;
                            let mut order: Vec<i32> = (0..seq_len as i32).collect();
                            order.select_nth_unstable_by(NC_DSA_TOPK, |&a, &b| {
                                let sa = scores_host[a as usize];
                                let sb = scores_host[b as usize];
                                sb.total_cmp(&sa).then_with(|| a.cmp(&b))
                            });
                            order.truncate(NC_DSA_TOPK);
                            order.sort_unstable();
                            let bytes = core::slice::from_raw_parts(
                                order.as_ptr().cast::<u8>(),
                                order.len() * 4,
                            );
                            self.idx_topk_dev.copy_from_host_bytes_fenced(bytes)?;
                            (self.idx_topk_dev.ptr, NC_DSA_TOPK as i32)
                        } else {
                            (0u64, seq_len as i32)
                        };

                        {
                            let n_splits: i32 = if use_dev_state || n_attend >= 256 {
                                NC_DSA_SPLIT_KV as i32
                            } else {
                                1
                            };
                            let mut p_q = self.dsa_qkv_buf.ptr;
                            let mut p_kc = self.dsa_k_caches[dsa.dsa_idx].ptr;
                            let mut p_vc = self.dsa_v_caches[dsa.dsa_idx].ptr;
                            let mut p_tk = topk_ptr;
                            let mut p_o = self.dsa_out_bf16.ptr;
                            let mut p_so = self.dsa_split_o.ptr;
                            let mut p_sml = self.dsa_split_ml.ptr;
                            let mut p_dp = d_pos_ptr;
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
                            self.launch(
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
                                self.launch(
                                    self.fns.dsa_mqa_split_merge,
                                    (NC_DSA_HEADS as u32, 1, 1),
                                    (256, 1, 1),
                                    &mut margs,
                                    stream,
                                )?;
                            }
                        }
                        self.launch_bf16_gemv(
                            dsa.wo.ptr,
                            self.dsa_out_bf16.ptr,
                            self.update_buf.ptr,
                            NC_DIM as i32,
                            (NC_DSA_HEADS * NC_DSA_HEAD_DIM) as i32,
                            1,
                            0,
                            stream,
                        )?;
                    }
                }

                // Helper closure-like transition: write `post_conn` and read the next block (or final readout).
                let post_conn = match &blk.ffn {
                    FfnGpu::None => blk.attn_conn,
                    FfnGpu::Dense(dense) => {
                        // FUSED: attn write + dense FFN read!
                        self.launch_wide_write_and_read(
                            blk.attn_conn,
                            dense.conn.read_w,
                            dense.norm_w.ptr,
                            self.x_buf.ptr,
                            stream,
                        )?;
                        self.launch_bf16_gemv(
                            dense.w1.ptr,
                            self.x_buf.ptr,
                            self.dense_mid_bf16.ptr,
                            NC_HIDDEN_DIM as i32,
                            NC_DIM as i32,
                            1,
                            3,
                            stream,
                        )?;
                        self.launch_bf16_gemv(
                            dense.w2.ptr,
                            self.dense_mid_bf16.ptr,
                            self.update_buf.ptr,
                            NC_DIM as i32,
                            NC_HIDDEN_DIM as i32,
                            1,
                            0,
                            stream,
                        )?;
                        dense.conn
                    }
                    FfnGpu::Moe(moe) => {
                        // FUSED: attn write + MoE shared FFN read!
                        self.launch_wide_write_and_read(
                            blk.attn_conn,
                            moe.conn.read_w,
                            moe.norm_w.ptr,
                            self.x_buf.ptr,
                            stream,
                        )?;
                        // Fused [gate(512), routed_expert_down_proj(768)] on shortcut_buf
                        self.launch_bf16_gemv(
                            moe.w_gate_down.ptr,
                            self.shortcut_buf.ptr,
                            self.moe_gate_down.ptr,
                            (NC_MOE_EXPERTS + NC_MOE_LATENT) as i32,
                            NC_DIM as i32,
                            1,
                            0,
                            stream,
                        )?;
                        // Top-10 NORMALIZED_SIGMOID router
                        {
                            let mut p_log = self.moe_gate_down.ptr;
                            let mut p_rb = moe.router_biases.ptr;
                            let mut p_ids = self.moe_top_ids.ptr;
                            let mut p_ws = self.moe_top_weights.ptr;
                            let mut args: [*mut c_void; 4] = [
                                (&mut p_log as *mut CUdeviceptr).cast(),
                                (&mut p_rb as *mut CUdeviceptr).cast(),
                                (&mut p_ids as *mut CUdeviceptr).cast(),
                                (&mut p_ws as *mut CUdeviceptr).cast(),
                            ];
                            self.launch(
                                self.fns.moe_router_topk10,
                                (1, 1, 1),
                                (NC_MOE_EXPERTS as u32, 1, 1),
                                &mut args,
                                stream,
                            )?;
                        }
                        // Algebraic Half-Rate NVFP4 W1 + Clamped ReLU^2 (converts F32 latent -> FP16 in SMEM!)
                        {
                            let mut p_w1 = moe.w1_data.ptr;
                            let mut p_s1 = moe.w1_scale.ptr;
                            let mut p_s2 = moe.w1_scale2.ptr;
                            let mut p_x = self.moe_gate_down.ptr + (NC_MOE_EXPERTS * 4) as u64;
                            let mut p_ids = self.moe_top_ids.ptr;
                            let mut p_mid = self.moe_mid_f16.ptr;
                            let mut args: [*mut c_void; 6] = [
                                (&mut p_w1 as *mut CUdeviceptr).cast(),
                                (&mut p_s1 as *mut CUdeviceptr).cast(),
                                (&mut p_s2 as *mut CUdeviceptr).cast(),
                                (&mut p_x as *mut CUdeviceptr).cast(),
                                (&mut p_ids as *mut CUdeviceptr).cast(),
                                (&mut p_mid as *mut CUdeviceptr).cast(),
                            ];
                            self.launch(
                                self.fns.moe_nvfp4_w1_clamped_relu2,
                                ((NC_MOE_HIDDEN as u32) / 8, NC_MOE_TOPK as u32, 1),
                                (128, 1, 1),
                                &mut args,
                                stream,
                            )?;
                        }
                        // Expert-sharded NVFP4 W2 (960 CTAs, 8 KiB SMEM mid_f16) -> moe_w2_part_f32 [10, 768]
                        {
                            let mut p_w2 = moe.w2_data.ptr;
                            let mut p_s1 = moe.w2_scale.ptr;
                            let mut p_s2 = moe.w2_scale2.ptr;
                            let mut p_mid = self.moe_mid_f16.ptr;
                            let mut p_ids = self.moe_top_ids.ptr;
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
                                self.fns.moe_nvfp4_w2_part,
                                ((NC_MOE_LATENT as u32) / 8, NC_MOE_TOPK as u32, 1),
                                (256, 1, 1),
                                &mut args,
                                stream,
                            )?;
                        }
                        // Deterministic Top-10 reduce + RMSNorm(768) -> moe_out_lat_bf16
                        {
                            let mut p_part = self.moe_w2_part_f32.ptr;
                            let mut p_nw = moe.routed_norm_w.ptr;
                            let mut p_dst = self.moe_out_lat_bf16.ptr;
                            let mut eps = NC_EPS_RMS;
                            let mut args: [*mut c_void; 4] = [
                                (&mut p_part as *mut CUdeviceptr).cast(),
                                (&mut p_nw as *mut CUdeviceptr).cast(),
                                (&mut p_dst as *mut CUdeviceptr).cast(),
                                (&mut eps as *mut f32).cast(),
                            ];
                            self.launch(
                                self.fns.moe_w2_reduce_rmsnorm_768,
                                (1, 1, 1),
                                (256, 1, 1),
                                &mut args,
                                stream,
                            )?;
                        }
                        // Shared expert: w1 + clamped_relu2 -> dense_mid_bf16, w2 -> update_buf
                        self.launch_bf16_gemv(
                            moe.shared_w1.ptr,
                            self.x_buf.ptr,
                            self.dense_mid_bf16.ptr,
                            NC_MOE_HIDDEN as i32,
                            NC_DIM as i32,
                            1,
                            3,
                            stream,
                        )?;
                        self.launch_bf16_gemv(
                            moe.shared_w2.ptr,
                            self.dense_mid_bf16.ptr,
                            self.update_buf.ptr,
                            NC_DIM as i32,
                            NC_MOE_HIDDEN as i32,
                            1,
                            0,
                            stream,
                        )?;
                        // Add routed_expert_up_proj @ moe_out_lat_bf16 into update_buf (mode = 1)
                        self.launch_bf16_gemv(
                            moe.routed_up_proj.ptr,
                            self.moe_out_lat_bf16.ptr,
                            self.update_buf.ptr,
                            NC_DIM as i32,
                            NC_MOE_LATENT as i32,
                            1,
                            1,
                            stream,
                        )?;
                        moe.conn
                    }
                };

                // FUSED write of `post_conn` + read of NEXT block (or final readout if last block!)
                if bi + 1 < n_blocks {
                    let next_blk = &self.blocks[bi + 1];
                    if let FfnGpu::Moe(ref next_moe) = next_blk.ffn {
                        self.launch_wide_write_and_read_dual(
                            post_conn,
                            next_blk.attn_conn.read_w,
                            next_blk.attn_norm_w.ptr,
                            self.x_buf.ptr,
                            next_moe.shortcut_read_w,
                            next_moe.shortcut_norm_w.ptr,
                            self.shortcut_buf.ptr,
                            stream,
                        )?;
                    } else {
                        self.launch_wide_write_and_read(
                            post_conn,
                            next_blk.attn_conn.read_w,
                            next_blk.attn_norm_w.ptr,
                            self.x_buf.ptr,
                            stream,
                        )?;
                    }
                } else {
                    // Last block: FUSED write + final Wide Residual readout + RMSNorm -> x_buf!
                    self.launch_wide_write_and_read(
                        post_conn,
                        self.final_read_w,
                        self.final_norm_w.ptr,
                        self.x_buf.ptr,
                        stream,
                    )?;
                }
            }

            if !compute_logits {
                return Ok(());
            }

            // 3. FP32 Unembedding LM Head [262144, 3072] -> logits_f32
            self.launch_bf16_gemv(
                self.output_weight.ptr,
                self.x_buf.ptr,
                self.logits_f32.ptr,
                NC_VOCAB as i32,
                NC_DIM as i32,
                1,
                0,
                stream,
            )?;

            // 4. 2-Stage Deterministic Argmax (+ increments d_pos_dev in CUDA Graph mode!)
            let n_blocks_arg = (NC_VOCAB as u32).div_ceil(1024); // 256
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
                let mut p_out = self.out_tok_dev.ptr;
                let mut p_dp = d_pos_ptr;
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
        Ok(())
    }

    /// Execute one token forward pass through all 40 blocks, updating GDP recurrent states and
    /// DSA KV/Indexer caches at `self.pos`. If `compute_logits` is true, runs final readout +
    /// FP32 LM head + deterministic argmax and returns `Some(next_token_id)`.
    pub fn forward_token(
        &mut self,
        token_id: u32,
        compute_logits: bool,
    ) -> Result<Option<u32>, String> {
        if self.pos >= self.max_ctx {
            return Err(format!(
                "context length {} exceeded max_ctx {}",
                self.pos, self.max_ctx
            ));
        }
        self.record_single_token_on_stream(
            self.ctx.compute_stream,
            false,
            token_id,
            self.pos,
            compute_logits,
        )?;
        self.pos += 1;
        if !compute_logits {
            return Ok(None);
        }
        self.ctx.sync_compute()?;
        let mut out_bytes = [0u8; 4];
        self.out_tok_dev.copy_to_host_bytes(&mut out_bytes)?;
        Ok(Some(u32::from_le_bytes(out_bytes)))
    }

    /// Batched prefill chunk (`4 <= chunk.len() <= NC_PREFILL_CHUNK`, `self.pos + chunk.len() <= NC_DSA_TOPK`)
    /// using `libcublasLt` BF16 Tensor Core GEMMs + Register-Resident Chunked GDP + Batched DSA MQA + Batched MoE.
    fn prefill_chunk_batched(
        &mut self,
        chunk: &[u32],
        compute_last_logits: bool,
    ) -> Result<Option<u32>, String> {
        let b = chunk.len();
        debug_assert!((1..=NC_PREFILL_CHUNK).contains(&b));
        let pos0 = self.pos;
        if pos0 + b > self.max_ctx || pos0 + b > NC_DSA_TOPK {
            return Err("prefill_chunk_batched out of bounds".to_string());
        }
        let stream = self.ctx.compute_stream;
        let tok_bytes = unsafe { core::slice::from_raw_parts(chunk.as_ptr().cast::<u8>(), b * 4) };
        self.prefill_tok_ids_dev.copy_from_host_at(0, tok_bytes)?;
        unsafe {
            check_cu(
                (self.ctx.api.cuStreamSynchronize)(core::ptr::null_mut()),
                "sync legacy after prefill tok_ids H2D",
            )?;
        }

        unsafe {
            // 1. Batched Embedding -> Wide Residual streams [B, 3, 3072]
            {
                let mut p_emb = self.tok_embd.ptr;
                let mut p_ids = self.prefill_tok_ids_dev.ptr;
                let mut p_str = self.streams_buf.ptr;
                let mut pb = b as i32;
                let mut args: [*mut c_void; 4] = [
                    (&mut p_emb as *mut CUdeviceptr).cast(),
                    (&mut p_ids as *mut CUdeviceptr).cast(),
                    (&mut p_str as *mut CUdeviceptr).cast(),
                    (&mut pb as *mut i32).cast(),
                ];
                self.launch(
                    self.fns.embed_wide_init_batch,
                    ((NC_DIM as u32).div_ceil(256), b as u32, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )?;
            }

            // 1b. Block 0 initial read
            {
                let b0 = &self.blocks[0];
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

            // 2. All 40 blocks in batched TC + register-resident GDP chunk mode
            let n_blocks = self.blocks.len();
            for bi in 0..n_blocks {
                let blk = &self.blocks[bi];
                match &blk.mixer {
                    MixerGpu::Gdp(gdp) => {
                        self.launch_bf16_linear_batch(
                            gdp.w_in.ptr,
                            self.x_buf.ptr,
                            self.gdp_in_buf.ptr,
                            NC_GDP_IN_ROWS as i32,
                            NC_DIM as i32,
                            b as i32,
                            false,
                            stream,
                        )?;
                        {
                            let mut p_raw = self.gdp_in_buf.ptr;
                            let mut p_cw = gdp.conv_w.ptr;
                            let mut p_cs = self.gdp_conv_states[gdp.gdp_idx].ptr;
                            let mut p_co = self.gdp_conv_out.ptr;
                            let mut pb = b as i32;
                            let mut args: [*mut c_void; 5] = [
                                (&mut p_raw as *mut CUdeviceptr).cast(),
                                (&mut p_cw as *mut CUdeviceptr).cast(),
                                (&mut p_cs as *mut CUdeviceptr).cast(),
                                (&mut p_co as *mut CUdeviceptr).cast(),
                                (&mut pb as *mut i32).cast(),
                            ];
                            self.launch(
                                self.fns.gdp_conv_silu_chunk,
                                ((NC_GDP_CONV_CH as u32).div_ceil(256), 1, 1),
                                (256, 1, 1),
                                &mut args,
                                stream,
                            )?;
                        }
                        {
                            let mut p_co = self.gdp_conv_out.ptr;
                            let mut p_ri = self.gdp_in_buf.ptr;
                            let mut p_nea = gdp.neg_exp_a.ptr;
                            let mut p_dtb = gdp.dt_bias.ptr;
                            let mut p_onw = gdp.o_norm_w.ptr;
                            let mut p_st = self.gdp_states[gdp.gdp_idx].ptr;
                            let mut p_out = self.gdp_out_bf16.ptr;
                            let mut eps = NC_EPS_RMS;
                            let mut pb = b as i32;
                            let mut args: [*mut c_void; 9] = [
                                (&mut p_co as *mut CUdeviceptr).cast(),
                                (&mut p_ri as *mut CUdeviceptr).cast(),
                                (&mut p_nea as *mut CUdeviceptr).cast(),
                                (&mut p_dtb as *mut CUdeviceptr).cast(),
                                (&mut p_onw as *mut CUdeviceptr).cast(),
                                (&mut p_st as *mut CUdeviceptr).cast(),
                                (&mut p_out as *mut CUdeviceptr).cast(),
                                (&mut eps as *mut f32).cast(),
                                (&mut pb as *mut i32).cast(),
                            ];
                            self.launch(
                                self.fns.gdp_householder3_chunk,
                                (NC_GDP_HEADS as u32, 1, 1),
                                (512, 1, 1),
                                &mut args,
                                stream,
                            )?;
                        }
                        self.launch_bf16_linear_batch(
                            gdp.wo.ptr,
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
                        self.launch_bf16_linear_batch(
                            dsa.w_qkv.ptr,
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
                            NC_DSA_IDX_DIM as i32,
                            NC_DIM as i32,
                            b as i32,
                            false,
                            stream,
                        )?;
                        {
                            let mut p_qkv = self.dsa_qkv_buf.ptr;
                            let mut p_ikr = self.idx_k_raw.ptr;
                            let mut p_knw = dsa.idx_k_norm_w.ptr;
                            let mut p_knb = dsa.idx_k_norm_b.ptr;
                            let mut p_kc = self.dsa_k_caches[dsa.dsa_idx].ptr;
                            let mut p_vc = self.dsa_v_caches[dsa.dsa_idx].ptr;
                            let mut p_ikc = self.dsa_idx_k_caches[dsa.dsa_idx].ptr;
                            let mut p_pos0 = pos0 as i32;
                            let mut pb = b as i32;
                            let mut args: [*mut c_void; 9] = [
                                (&mut p_qkv as *mut CUdeviceptr).cast(),
                                (&mut p_ikr as *mut CUdeviceptr).cast(),
                                (&mut p_knw as *mut CUdeviceptr).cast(),
                                (&mut p_knb as *mut CUdeviceptr).cast(),
                                (&mut p_kc as *mut CUdeviceptr).cast(),
                                (&mut p_vc as *mut CUdeviceptr).cast(),
                                (&mut p_ikc as *mut CUdeviceptr).cast(),
                                (&mut p_pos0 as *mut i32).cast(),
                                (&mut pb as *mut i32).cast(),
                            ];
                            self.launch(
                                self.fns.dsa_kv_and_idx_k_store_batch,
                                (b as u32, 1, 1),
                                (256, 1, 1),
                                &mut args,
                                stream,
                            )?;
                        }
                        {
                            let mut p_qkv = self.dsa_qkv_buf.ptr;
                            let mut p_kc = self.dsa_k_caches[dsa.dsa_idx].ptr;
                            let mut p_vc = self.dsa_v_caches[dsa.dsa_idx].ptr;
                            let mut p_o = self.dsa_out_bf16.ptr;
                            let mut p_pos0 = pos0 as i32;
                            let mut pb = b as i32;
                            let mut args: [*mut c_void; 6] = [
                                (&mut p_qkv as *mut CUdeviceptr).cast(),
                                (&mut p_kc as *mut CUdeviceptr).cast(),
                                (&mut p_vc as *mut CUdeviceptr).cast(),
                                (&mut p_o as *mut CUdeviceptr).cast(),
                                (&mut p_pos0 as *mut i32).cast(),
                                (&mut pb as *mut i32).cast(),
                            ];
                            self.launch(
                                self.fns.dsa_mqa_prefill,
                                (NC_DSA_HEADS as u32, b as u32, 1),
                                (256, 1, 1),
                                &mut args,
                                stream,
                            )?;
                        }
                        self.launch_bf16_linear_batch(
                            dsa.wo.ptr,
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

                let post_conn = match &blk.ffn {
                    FfnGpu::None => blk.attn_conn,
                    FfnGpu::Dense(dense) => {
                        self.launch_wide_write_and_read_batch(
                            blk.attn_conn,
                            dense.conn.read_w,
                            dense.norm_w.ptr,
                            self.x_buf.ptr,
                            b as i32,
                            stream,
                        )?;
                        self.launch_bf16_linear_batch(
                            dense.w1.ptr,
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
                        self.launch_bf16_linear_batch(
                            dense.w2.ptr,
                            self.dense_mid_bf16.ptr,
                            self.update_buf.ptr,
                            NC_DIM as i32,
                            NC_HIDDEN_DIM as i32,
                            b as i32,
                            false,
                            stream,
                        )?;
                        dense.conn
                    }
                    FfnGpu::Moe(moe) => {
                        self.launch_wide_write_and_read_batch(
                            blk.attn_conn,
                            moe.conn.read_w,
                            moe.norm_w.ptr,
                            self.x_buf.ptr,
                            b as i32,
                            stream,
                        )?;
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
                        {
                            let mut p_w1 = moe.w1_data.ptr;
                            let mut p_s1 = moe.w1_scale.ptr;
                            let mut p_s2 = moe.w1_scale2.ptr;
                            let mut p_gd = self.moe_gate_down.ptr;
                            let mut p_ids = self.moe_top_ids.ptr;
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
                            let mut p_w2 = moe.w2_data.ptr;
                            let mut p_s1 = moe.w2_scale.ptr;
                            let mut p_s2 = moe.w2_scale2.ptr;
                            let mut p_mid = self.moe_mid_f16.ptr;
                            let mut p_ids = self.moe_top_ids.ptr;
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
                        {
                            let mut p_part = self.moe_w2_part_f32.ptr;
                            let mut p_nw = moe.routed_norm_w.ptr;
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
                        self.launch_bf16_linear_batch(
                            moe.shared_w1.ptr,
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
                        self.launch_bf16_linear_batch(
                            moe.shared_w2.ptr,
                            self.dense_mid_bf16.ptr,
                            self.update_buf.ptr,
                            NC_DIM as i32,
                            NC_MOE_HIDDEN as i32,
                            b as i32,
                            false,
                            stream,
                        )?;
                        self.launch_bf16_linear_batch(
                            moe.routed_up_proj.ptr,
                            self.moe_out_lat_bf16.ptr,
                            self.update_buf.ptr,
                            NC_DIM as i32,
                            NC_MOE_LATENT as i32,
                            b as i32,
                            true,
                            stream,
                        )?;
                        moe.conn
                    }
                };

                if bi + 1 < n_blocks {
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
                    self.launch_wide_write_and_read_batch(
                        post_conn,
                        self.final_read_w,
                        self.final_norm_w.ptr,
                        self.x_buf.ptr,
                        b as i32,
                        stream,
                    )?;
                }
            }

            self.pos += b;
            if !compute_last_logits {
                return Ok(None);
            }

            // 3. LM Head on ONLY the last token row `b - 1` of `x_buf`!
            let last_x_ptr = self.x_buf.ptr + ((b - 1) * NC_DIM * 2) as u64;
            self.launch_bf16_gemv(
                self.output_weight.ptr,
                last_x_ptr,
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
                let mut p_out = self.out_tok_dev.ptr;
                let mut p_dp = 0u64;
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
        self.ctx.sync_compute()?;
        let mut out_bytes = [0u8; 4];
        self.out_tok_dev.copy_to_host_bytes(&mut out_bytes)?;
        Ok(Some(u32::from_le_bytes(out_bytes)))
    }

    pub fn prefill_tokens(&mut self, prompt_ids: &[u32]) -> Result<u32, String> {
        if prompt_ids.is_empty() {
            return Err("empty prompt".to_string());
        }
        self.reset()?;
        let total = prompt_ids.len();
        let mut offset = 0usize;
        while offset < total {
            let rem = total - offset;
            // Use fast cuBLASLt BF16 Tensor Core + register-resident GDP chunked prefill while `pos + chunk <= 2048`.
            let max_fast = NC_DSA_TOPK.saturating_sub(self.pos).min(NC_PREFILL_CHUNK);
            if rem >= 4 && max_fast >= 4 {
                let take = rem.min(max_fast);
                let is_last = offset + take == total;
                let res =
                    self.prefill_chunk_batched(&prompt_ids[offset..offset + take], is_last)?;
                offset += take;
                if is_last {
                    return res.ok_or_else(|| "missing batched prefill first token".to_string());
                }
            } else {
                let is_last = offset + 1 == total;
                let res = self.forward_token(prompt_ids[offset], is_last)?;
                offset += 1;
                if is_last {
                    return res.ok_or_else(|| "missing prefill first token".to_string());
                }
            }
        }
        unreachable!()
    }

    pub fn decode_streaming<F>(
        &mut self,
        first_tok: u32,
        max_tokens: usize,
        stop_tokens: &[u32],
        cancel: &AtomicBool,
        mut on_token: F,
    ) -> Result<(usize, bool), String>
    where
        F: FnMut(u32),
    {
        if max_tokens == 0 {
            return Ok((0, false));
        }
        // Seed device `d_pos_dev` and `out_tok_dev` ONCE before entering CUDA Graph decode loop.
        let mut graph_synced = false;
        if self.use_graph && self.pos < NC_DSA_TOPK {
            self.d_pos_dev
                .copy_from_host_bytes_fenced(&(self.pos as i32).to_le_bytes())?;
            self.out_tok_dev
                .copy_from_host_bytes_fenced(&first_tok.to_le_bytes())?;
            if self.decode_graph.is_none() {
                let graph = CapturedGraphExec::capture(&self.ctx, |stream| {
                    self.record_single_token_on_stream(stream, true, 0, 0, true)
                })?;
                self.decode_graph = Some(graph);
            }
            graph_synced = true;
        }

        let mut cur = first_tok;
        let mut emitted = 0usize;
        for step in 0..max_tokens {
            if cancel.load(Ordering::Relaxed) {
                return Ok((emitted, false));
            }
            if stop_tokens.contains(&cur) {
                return Ok((emitted, true));
            }
            on_token(cur);
            emitted += 1;
            if step + 1 >= max_tokens {
                break;
            }
            if self.use_graph && graph_synced && self.pos < NC_DSA_TOPK {
                if self.pos >= self.max_ctx {
                    return Err(format!(
                        "context length {} exceeded max_ctx {}",
                        self.pos, self.max_ctx
                    ));
                }
                self.decode_graph.as_ref().unwrap().replay()?;
                self.ctx.sync_compute()?;
                self.pos += 1;
                let mut out_bytes = [0u8; 4];
                self.out_tok_dev.copy_to_host_bytes(&mut out_bytes)?;
                cur = u32::from_le_bytes(out_bytes);
            } else {
                cur = self
                    .forward_token(cur, true)?
                    .ok_or_else(|| "missing decode token".to_string())?;
            }
        }
        Ok((emitted, false))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode_ue4m3_cpu(b: u8) -> f32 {
        let exp = ((b >> 3) & 0x0F) as u32;
        let man = (b & 0x07) as u32;
        if exp == 0 {
            (man as f32) / 512.0
        } else {
            f32::from_bits(((exp + 120) << 23) | (man << 20))
        }
    }

    #[test]
    fn algebraic_mxfp4_to_nvfp4_0ulp_exact_across_all_valid_spans() {
        // Test every valid exponent span delta in 0..=17 across representative e_max values.
        for e_max in [115u8, 123, 126, 135, 200] {
            let mut mxfp4 = Vec::new();
            for delta in 0..=17u8 {
                mxfp4.push(e_max - delta);
            }
            let mut nvfp4 = vec![0u8; mxfp4.len()];
            let (scale2, exact, clamped) = pack_mxfp4_scales_to_nvfp4_half_rate(&mxfp4, &mut nvfp4);
            assert_eq!(exact, 18);
            assert_eq!(clamped, 0);
            for (i, &e) in mxfp4.iter().enumerate() {
                let ref_scale = f32::from_bits((e as u32) << 23); // 2^(e - 127)
                let got_scale = decode_ue4m3_cpu(nvfp4[i]) * scale2;
                assert_eq!(
                    ref_scale.to_bits(),
                    got_scale.to_bits(),
                    "0-ULP mismatch at e_max={e_max}, e={e}: ref={ref_scale} got={got_scale}"
                );
            }
        }
    }

    #[test]
    fn parse_real_nemochonk_72_layer_pattern() {
        let pat = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
        let blocks = parse_hybrid_pattern(pat).expect("valid pattern");
        assert_eq!(blocks.len(), 40);
        assert_eq!(blocks.iter().filter(|b| b.is_gdp).count(), 32);
        assert_eq!(blocks.iter().filter(|b| !b.is_gdp).count(), 8);
        assert_eq!(blocks.iter().filter(|b| b.ffn_kind == '-').count(), 4);
        assert_eq!(blocks.iter().filter(|b| b.ffn_kind == 'E').count(), 28);
        assert_eq!(blocks.iter().filter(|b| b.ffn_kind == ' ').count(), 8);
        // Verify exact tensor layer indices for L00/L01 (M-), L04 (M), L05 (*E), L70/L71 (M-)
        assert_eq!(
            (
                blocks[0].mixer_layer,
                blocks[0].ffn_layer,
                blocks[0].ffn_kind
            ),
            (0, 1, '-')
        );
        assert_eq!(
            (
                blocks[2].mixer_layer,
                blocks[2].ffn_layer,
                blocks[2].ffn_kind
            ),
            (4, 4, ' ')
        );
        assert_eq!(
            (
                blocks[3].mixer_layer,
                blocks[3].ffn_layer,
                blocks[3].ffn_kind
            ),
            (5, 5, 'E')
        );
        assert_eq!(
            (
                blocks[39].mixer_layer,
                blocks[39].ffn_layer,
                blocks[39].ffn_kind
            ),
            (70, 71, '-')
        );
    }
}
