//! Native `NVIDIA-Nemotron-Labs-Dory2.0-4B` Blackwell (`sm_120a`/`sm_121a`) Full-GPU Engine (`#1423`).
//!
//! Clean-room implementation governed by `spec/LeanSonic/Proofs/Dory2LoopSpec1423.lean`:
//! - GGUF `Q8_K_XL` (`4.40 GB`, repacked to 16-byte aligned SoA `Q8_0` for full-rate `sm_120a`
//!   `m16n8k32.s8.s8.s32` W8A8 INT8 Tensor Core + vectorized `int4` DP4A GEMV) & `BF16` parity.
//! - Elastic Latent Recurrence `K ∈ {1, 2, 3, 4}` (default `K = 4`), `per_loop` / `last_loop` KV.
//! - Built-in `loop_draft` self-speculative decoding (`0 B` extra weights, `0-ULP` Input-14 sharing,
//!   isolated 1-Loop Draft State Bank, `O(1)` rollback).

use core::ffi::c_void;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use crate::cuda_ffi::{
    check_cu, CUdeviceptr, CUfunction, CUstream, CapturedGraphExec, CudaContextHandle, DeviceBuf,
};
use crate::generated_low_ir::{
    dory2_attn_slot_idx_1423_ir, dory2_draft_direct_hist_enabled_1440_ir,
    dory2_dyn_gamma_can_observe_1490_ir, dory2_fused_catchup_eligible_1478_ir,
    dory2_fused_draft_rollback_row_1478_ir, dory2_gdp_needs_neg_exp_1423_ir,
    dory2_gdp_slot_idx_1423_ir, dory2_gqa3_splits_for_tier_1452_ir,
    dory2_gqa3_tier_for_pos_1452_ir, dory2_hist_write_preserves_row7_1479_ir,
    dory2_hist_write_valid_1440_ir, dory2_logical_layers_1423_ir, dory2_loop_draft_enabled_1423_ir,
    dory2_prefill_use_fp8_1459_ir, dory2_rollback_pos_1423_ir, dory2_select_prefill_chunk_1452_ir,
    dory2_short_suffix_need_query_1519_ir, dory2_short_suffix_scan_eligible_1519_ir,
    dory2_spec_draft_cap_1490_ir, dory2_state_only_skip_layer51_1497_ir,
    dory2_state_only_stop_layer50_gdp_1497_ir, dory2_state_only_tail_mode_1497_ir,
    dory2_suffix_index_needed_1490_ir, dory2_valid_num_loops_1423_ir,
    dory2_wy_hist_conv_off_1518_ir, dory2_wy_hist_eligible_1518_ir, dory2_wy_hist_gdp_off_1518_ir,
    dory2_wy_num_chunks_1452_ir,
};
use crate::generated_spec::{
    DORY2_ADAPTER_RANK_1423_SSOT, DORY2_ATTN_HEADS_1423_SSOT, DORY2_ATTN_HEAD_DIM_1423_SSOT,
    DORY2_ATTN_KV_HEADS_1423_SSOT, DORY2_COND_DIM_1423_SSOT, DORY2_CONV_CHANNELS_1423_SSOT,
    DORY2_CONV_STATE_FLOATS_1465_SSOT, DORY2_DEFAULT_LOOPS_1423_SSOT, DORY2_FFN_1423_SSOT,
    DORY2_GDP6_CTA_TOTAL_1446_SSOT, DORY2_GDP_HOUSEHOLDER_1423_SSOT, DORY2_GDP_K_HEADS_1423_SSOT,
    DORY2_GDP_K_HEAD_DIM_1423_SSOT, DORY2_GDP_V_HEADS_1423_SSOT, DORY2_GDP_V_HEAD_DIM_1423_SSOT,
    DORY2_GQA3_CTA_TOTAL_1446_SSOT, DORY2_GQA3_MAX_SPLITS_1452_SSOT,
    DORY2_GQA_MAX_SPLITS_1447_SSOT, DORY2_HIDDEN_1423_SSOT, DORY2_INPUT_LAYERS_1423_SSOT,
    DORY2_MAX_LOOPS_1423_SSOT, DORY2_MAX_VERIFY_B_1465_SSOT, DORY2_PHYS_LAYERS_1423_SSOT,
    DORY2_Q8_BLOCK_1423_SSOT, DORY2_RECURRENT_LAYERS_1423_SSOT,
    DORY2_SPATIAL_CONV_MIN_BATCH_1452_SSOT, DORY2_SPATIAL_CONV_TILE_T_1452_SSOT,
    DORY2_TC_BM_1447_SSOT, DORY2_TC_BN_1447_SSOT, DORY2_TOTAL_ATTN_SLOTS_1423_SSOT,
    DORY2_TOTAL_GDP_SLOTS_1423_SSOT, DORY2_VOCAB_1423_SSOT,
    DORY2_WY_FLOATS_PER_CHUNK_HEAD_1452_SSOT, DORY2_WY_HIST_ALIGN_1518_SSOT,
    DORY2_WY_HIST_ROWS_1518_SSOT, DORY2_WY_MIN_BATCH_1452_SSOT,
};

pub mod batch_c;
pub mod cublaslt_bf16;
pub(crate) mod kernels;
pub mod multislot;
pub mod prefix_cache;

use cublaslt_bf16::CublasLtBf16;
pub(crate) use kernels::Dory2KernelFns;

pub use crate::copy_drafter::dory_suffix::argmax_excluding_tok_1473;
use crate::copy_drafter::dory_suffix::{Dory2DynamicGamma, Dory2SuffixDrafter};
pub use crate::gguf::is_dory2_gguf;
use crate::gguf::{
    dequant_tensor_to_f32, read_dory2_gguf_header, read_tensor_bytes, repack_q8_0_to_soa,
    Dory2GgufHeader, GGML_TYPE_BF16, GGML_TYPE_Q8_0,
};
pub use crate::gguf_tokenizer::{
    parse_dory2_xml_tool_calls, parse_dory2_xml_tool_calls_for_tools, Dory2Tokenizer,
    DORY2_STOP_TOKENS, DORY2_TOK_BOS, DORY2_TOK_IM_END, DORY2_TOK_IM_START, DORY2_TOK_THINK,
    DORY2_TOK_THINK_END, DORY2_TOK_TOOL_CALL, DORY2_TOK_TOOL_CALL_END,
};
pub use batch_c::{Dory2BatchCStats, Dory2SpecStats};
pub use multislot::Dory2ForkStats1720;
pub use prefix_cache::{
    masked_argmax_dory2_cpu_1454, Dory2Input14Checkpoint, Dory2LiveKvStats, Dory2PrefixCache,
    Dory2PrefixSnapshot,
};

const DORY2_D: usize = DORY2_HIDDEN_1423_SSOT;
const DORY2_FFN: usize = DORY2_FFN_1423_SSOT;
pub(crate) const DORY2_VOCAB: usize = DORY2_VOCAB_1423_SSOT;
const DORY2_COND: usize = DORY2_COND_DIM_1423_SSOT;
const DORY2_RANK: usize = DORY2_ADAPTER_RANK_1423_SSOT;
const DORY2_CONV_CH: usize = DORY2_CONV_CHANNELS_1423_SSOT;
const DORY2_GDP_STATE_FLOATS: usize =
    DORY2_GDP_V_HEADS_1423_SSOT * DORY2_GDP_K_HEAD_DIM_1423_SSOT * DORY2_GDP_V_HEAD_DIM_1423_SSOT;
const DORY2_CONV_STATE_FLOATS: usize = DORY2_CONV_STATE_FLOATS_1465_SSOT;
const DORY2_MAX_VERIFY_B: usize = DORY2_MAX_VERIFY_B_1465_SSOT;

pub use crate::prefix_park_tiered::Dory2KvMode;

pub(super) enum Dory2Linear {
    Q8Split {
        w_i8: DeviceBuf,
        w_scale_f16: DeviceBuf,
        n_out: usize,
        k_in: usize,
        amax: f32,
    },
    Bf16 {
        w_bf16: DeviceBuf,
        n_out: usize,
        k_in: usize,
    },
}

/// Precomputed per-`(K, r)` modulation vectors for a conditioned layer (`layer_idx >= 14`),
/// eliminating 4 GEMVs per visited layer with `0-ULP` mathematical exactness.
struct LayerCondBank {
    /// Stacked `[num_slots, 3072]` FP32 (`1 + W_gamma * c + b_gamma`)
    gamma_1p: DeviceBuf,
    /// Stacked `[num_slots, 3072]` FP32 (`W_beta * c + b_beta`)
    beta: DeviceBuf,
    /// Stacked `[num_slots, 256]` FP32 (`W_ad_gate * c + b_ad_gate`)
    ad_gate: DeviceBuf,
    /// Stacked `[num_slots, 3072]` FP32 (`1 + W_gate * c + b_gate`)
    out_gate: DeviceBuf,
    ad_down: Dory2Linear,
    ad_up: Dory2Linear,
}

#[allow(clippy::large_enum_variant)]
enum Dory2Mixer {
    Gdp {
        local_idx: usize,
        q_proj: Dory2Linear,
        k_proj: Dory2Linear,
        v_proj: Dory2Linear,
        z_gate: Dory2Linear,
        a_proj: Dory2Linear,
        b_proj: Dory2Linear,
        o_proj: Dory2Linear,
        ssm_a: DeviceBuf,
        ssm_dt_bias: DeviceBuf,
        ssm_conv1d_w: DeviceBuf,
        ssm_norm_w: DeviceBuf,
    },
    Attn {
        local_idx: usize,
        q_proj: Dory2Linear,
        k_proj: Dory2Linear,
        v_proj: Dory2Linear,
        o_proj: Dory2Linear,
    },
    Mlp {
        up_proj: Dory2Linear,
        down_proj: Dory2Linear,
    },
}

struct Dory2Layer {
    block_kind: u64, // 0 = Input, 1 = Recurrent, 2 = Output
    norm_w: DeviceBuf,
    cond: Option<LayerCondBank>,
    mixer: Dory2Mixer,
}

struct Dory2GlobalSeams {
    entry_norm_w: DeviceBuf,
    /// 10 precomputed slots `(K=1..4, k=0..K-1)` × `3072` FP32
    ent_gamma_1p: DeviceBuf,
    ent_beta: DeviceBuf,
    ent_mix: DeviceBuf,
    exit_gate: DeviceBuf,
    state_alpha_sp: DeviceBuf,
    state_update_w: DeviceBuf,
    state_update_b: DeviceBuf,
}

pub struct LoopGdpGqaEngine {
    pub(crate) ctx: Arc<CudaContextHandle>,
    fns: Dory2KernelFns,
    tokenizer: Dory2Tokenizer,
    rms_eps: f32,
    max_ctx: usize,
    pub(crate) pos: usize,
    num_loops: usize,
    kv_mode: Dory2KvMode,
    draft_loops: usize,
    is_bf16_weights: bool,
    vram_weight_bytes: usize,

    // Weights
    embed: Dory2Linear,
    output_norm_w: DeviceBuf,
    lm_head: Dory2Linear,
    seams: Dory2GlobalSeams,
    layers: Vec<Dory2Layer>,

    // State banks (`73` GDP + `19` Attn slots, Lean 4 SSOT disjoint)
    gdp_state: Vec<DeviceBuf>,
    conv_state: Vec<DeviceBuf>,
    k_cache: Vec<DeviceBuf>,
    v_cache: Vec<DeviceBuf>,

    // O(1) Speculative Verify / Draft Rollback Snapshots
    /// Target Recurrent+Output GDP step history `[50][B <= 8]` + Input-14 `[6][B <= 8]` + Draft `[17][B <= 8]`
    verify_gdp_hist: Vec<DeviceBuf>, // 73 slots × (DORY2_MAX_VERIFY_B * DORY2_GDP_STATE_FLOATS * 4)
    verify_conv_hist: Vec<DeviceBuf>, // 73 slots × (DORY2_MAX_VERIFY_B * DORY2_CONV_STATE_FLOATS * 4)

    // Reusable activation scratch (all dynamically sized for `prefill_chunk_cap`, `#1452`)
    prefill_chunk_cap: usize,
    effective_prefill_chunk: usize,
    use_wy_gdp: bool,
    use_gqa3_splitkv: bool,
    use_gdp_192cta: bool,
    pub(super) use_fp8_prefill: bool,
    prefill_state: cublaslt_bf16::Dory2PrefillState,
    cublaslt: Option<CublasLtBf16>,
    cublaslt_ws: DeviceBuf,
    fp8_scales: DeviceBuf,
    w_bf16_scratch: DeviceBuf,
    x_bf16_scratch: DeviceBuf,
    wy_gdp_ws: DeviceBuf,
    tok_ids_dev: DeviceBuf,
    x_buf: DeviceBuf,                 // [B, 3072]
    h_in_buf: DeviceBuf,              // [B, 3072]
    state_s_buf: DeviceBuf,           // [B, 3072]
    x_in_buf: DeviceBuf,              // [B, 3072]
    u_buf: DeviceBuf,                 // [B, 3072]
    ad_mid_buf: DeviceBuf,            // [B, 256]
    y_buf: DeviceBuf,                 // [B, 3072]
    mlp_mid_buf: DeviceBuf,           // [B, 12288]
    gdp_v_buf: DeviceBuf,             // [B, 9216]
    gdp_k_buf: DeviceBuf,             // [B, 1536]
    gdp_q_buf: DeviceBuf,             // [B, 512]
    gdp_z_buf: DeviceBuf,             // [B, 3072]
    gdp_a_buf: DeviceBuf,             // [B, 96]
    gdp_b_buf: DeviceBuf,             // [B, 288]
    attn_q_buf: DeviceBuf,            // [B, 3072]
    attn_k_buf: DeviceBuf,            // [B, 1024]
    attn_v_buf: DeviceBuf,            // [B, 1024]
    q8_x_i8: DeviceBuf,               // [B, 12288] int8
    q8_x_scale: DeviceBuf,            // [B, 384] f32
    pub(crate) logits_buf: DeviceBuf, // [DORY2_MAX_VERIFY_B, 131072] f32
    argmax_vals: DeviceBuf,           // [DORY2_MAX_VERIFY_B, 128] f32
    argmax_ids: DeviceBuf,            // [DORY2_MAX_VERIFY_B, 128] i32
    draft_h_in_buf: DeviceBuf, // [DORY2_MAX_VERIFY_B, 3072] f32 (`0-ULP` shared Input-14 output)

    // `#1441` Split-KV scratch & `#1447` CUDA Graph device scalars / caches
    d_pos_dev: DeviceBuf,       // [1] i32
    draft_toks_dev: DeviceBuf,  // [DORY2_MAX_VERIFY_B] i32
    target_toks_dev: DeviceBuf, // [DORY2_MAX_VERIFY_B] i32
    gqa_part_o: DeviceBuf,      // [DORY2_MAX_VERIFY_B, 24, 16, 128] f32
    gqa_part_ml: DeviceBuf,     // [DORY2_MAX_VERIFY_B, 24, 16, 2] f32
    use_cuda_graphs: bool,
    evict_first_1pass: bool,
    evict_first_kv: bool,
    hybrid_suffix_spec: bool,
    dynamic_gamma: bool,
    last_prompt_tokens: Vec<u32>,
    pub(crate) live_kv: prefix_cache::Dory2LiveKvTracker,
    batch_c: batch_c::Dory2BatchCState,
    logits_valid: bool,
    use_gpu_masked_argmax: bool,
    solo_graphs: HashMap<(usize, Dory2KvMode, u8), CapturedGraphExec>,
    masked_solo_graphs: HashMap<(usize, Dory2KvMode, u8), CapturedGraphExec>,
    spec_round_graphs: HashMap<(usize, usize, Dory2KvMode, usize, u8), CapturedGraphExec>,
    suffix_verify_graphs: HashMap<(usize, usize, Dory2KvMode, usize, u8, bool), CapturedGraphExec>,
    catchup_graphs: HashMap<(usize, Dory2KvMode, usize, u8), CapturedGraphExec>,
    rollback_graphs: HashMap<(usize, usize, bool), CapturedGraphExec>,
    pub(crate) multislot_pool: Option<multislot::Dory2MultiSlotPool>,
    pub(crate) use_ms_imma_1714: bool,
    pub(crate) use_ms_json_gpu_1706: bool,
}

// SAFETY: `LoopGdpGqaEngine` owns CUDA device handles (`CUmodule`, `CUfunction`, `DeviceBuf`)
// exclusively; every entry point binds the engine's CUDA context (`self.ctx.bind_current()`)
// and callers serialize access under a `Mutex` (matching `NemoChonkGpuEngine` / `MuseGlimmerGpuEngine`).
unsafe impl Send for LoopGdpGqaEngine {}

#[inline]
fn rec_cond_slot(num_loops: usize, loop_k: usize) -> usize {
    (num_loops * (num_loops - 1)) / 2 + loop_k
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn softplus_f32(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (x.exp()).ln_1p()
    }
}

fn matvec_f32(w: &[f32], x: &[f32], bias: Option<&[f32]>, n_out: usize, k_in: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; n_out];
    for r in 0..n_out {
        let row = &w[r * k_in..(r + 1) * k_in];
        let mut s = 0.0_f64;
        for c in 0..k_in {
            s += (row[c] as f64) * (x[c] as f64);
        }
        if let Some(b) = bias {
            s += b[r] as f64;
        }
        out[r] = s as f32;
    }
    out
}

fn sinusoidal_embed_256(v: f32) -> [f32; DORY2_COND] {
    let mut out = [0.0_f32; DORY2_COND];
    let half = DORY2_COND / 2;
    let ln100 = 100.0_f64.ln();
    for i in 0..half {
        let freq = (-ln100 * (i as f64) / (half as f64)).exp();
        let angle = 100.0_f64 * (v as f64) * freq;
        out[i] = angle.cos() as f32;
        out[half + i] = angle.sin() as f32;
    }
    out
}

fn upload_f32(ctx: &Arc<CudaContextHandle>, data: &[f32]) -> Result<DeviceBuf, String> {
    let buf = DeviceBuf::alloc_zeroed(ctx, core::mem::size_of_val(data))?;
    let bytes = unsafe {
        core::slice::from_raw_parts(data.as_ptr().cast::<u8>(), core::mem::size_of_val(data))
    };
    buf.copy_from_host_bytes(bytes)?;
    Ok(buf)
}

fn upload_linear(
    ctx: &Arc<CudaContextHandle>,
    file: &mut File,
    hdr: &Dory2GgufHeader,
    name: &str,
    expected_k: usize,
    expected_n: usize,
    vram_bytes: &mut usize,
) -> Result<Dory2Linear, String> {
    let info = hdr
        .tensors
        .get(name)
        .ok_or_else(|| format!("missing GGUF tensor `{name}`"))?;
    if info.dims.len() < 2
        || info.dims[0] as usize != expected_k
        || info.dims[1] as usize != expected_n
    {
        return Err(format!(
            "tensor `{name}` dims {:?} != ({expected_k}, {expected_n})",
            info.dims
        ));
    }
    let raw = read_tensor_bytes(file, hdr.data_offset, info)?;
    match info.ggml_type {
        GGML_TYPE_Q8_0 => {
            let (w_i8, w_scale) = repack_q8_0_to_soa(&raw)?;
            let d_i8 = DeviceBuf::alloc_zeroed(ctx, w_i8.len())?;
            let d_s = DeviceBuf::alloc_zeroed(ctx, w_scale.len() * 2)?;
            let b_i8 =
                unsafe { core::slice::from_raw_parts(w_i8.as_ptr().cast::<u8>(), w_i8.len()) };
            let b_s = unsafe {
                core::slice::from_raw_parts(w_scale.as_ptr().cast::<u8>(), w_scale.len() * 2)
            };
            d_i8.copy_from_host_bytes(b_i8)?;
            d_s.copy_from_host_bytes(b_s)?;
            *vram_bytes += d_i8.byte_len + d_s.byte_len;
            let mut max_sc = 0.0_f32;
            for &h in &w_scale {
                let s = crate::gguf::f16_bits_to_f32(h).abs();
                if s > max_sc {
                    max_sc = s;
                }
            }
            Ok(Dory2Linear::Q8Split {
                w_i8: d_i8,
                w_scale_f16: d_s,
                n_out: expected_n,
                k_in: expected_k,
                amax: (max_sc * 127.0_f32).max(1e-6_f32),
            })
        }
        GGML_TYPE_BF16 => {
            let d_bf16 = DeviceBuf::alloc_zeroed(ctx, raw.len())?;
            d_bf16.copy_from_host_bytes(&raw)?;
            *vram_bytes += d_bf16.byte_len;
            Ok(Dory2Linear::Bf16 {
                w_bf16: d_bf16,
                n_out: expected_n,
                k_in: expected_k,
            })
        }
        other => Err(format!("linear `{name}` unsupported ggml_type {other}")),
    }
}

fn load_f32_tensor(file: &mut File, hdr: &Dory2GgufHeader, name: &str) -> Result<Vec<f32>, String> {
    let info = hdr
        .tensors
        .get(name)
        .ok_or_else(|| format!("missing GGUF tensor `{name}`"))?;
    let raw = read_tensor_bytes(file, hdr.data_offset, info)?;
    dequant_tensor_to_f32(&raw, info.ggml_type)
}

impl LoopGdpGqaEngine {
    /// Load `NVIDIA-Nemotron-Labs-Dory2.0-4B` from a GGUF file (`Q8_K_XL.gguf` or `BF16.gguf`)
    /// or directory containing one.
    pub fn load_from_path_with_cuda(
        path: &Path,
        max_ctx: usize,
        cuda_src: &str,
    ) -> Result<Self, String> {
        let gguf_path = if path.is_dir() {
            let q8 = path.join("NVIDIA-Nemotron-Labs-Dory2.0-4B-Q8_K_XL.gguf");
            if q8.is_file() {
                q8
            } else {
                let bf16 = path.join("NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf");
                if bf16.is_file() {
                    bf16
                } else {
                    return Err(format!("no Dory2.0 GGUF found in {}", path.display()));
                }
            }
        } else {
            path.to_path_buf()
        };

        let t_load = Instant::now();
        let hdr = read_dory2_gguf_header(&gguf_path)?;
        if hdr.block_count != DORY2_PHYS_LAYERS_1423_SSOT
            || hdr.hidden_size != DORY2_D
            || hdr.ffn_size != DORY2_FFN
            || hdr.layer_pattern.len() != DORY2_PHYS_LAYERS_1423_SSOT
        {
            return Err(format!(
                "unexpected Dory2 dimensions: blocks={} hidden={} ffn={} pat_len={}",
                hdr.block_count,
                hdr.hidden_size,
                hdr.ffn_size,
                hdr.layer_pattern.len()
            ));
        }

        let ctx = CudaContextHandle::init(0)?;
        let fns = Dory2KernelFns::compile(&ctx, cuda_src)?;
        let tokenizer =
            Dory2Tokenizer::from_gguf_vocab(hdr.vocab_tokens.clone(), hdr.vocab_merges.clone());
        let mut file = File::open(&gguf_path).map_err(|e| e.to_string())?;
        let mut vram_weight_bytes = 0usize;

        // 1. Precompute all 14 condition vectors `c_r(K)` for `K = 1..=4, r = 0..=K`
        let cond_up_w = load_f32_tensor(&mut file, &hdr, "loop_cond_up.weight")?;
        let cond_up_b = load_f32_tensor(&mut file, &hdr, "loop_cond_up.bias")?;
        let cond_dn_w = load_f32_tensor(&mut file, &hdr, "loop_cond_down.weight")?;
        let cond_dn_b = load_f32_tensor(&mut file, &hdr, "loop_cond_down.bias")?;

        let compute_cond = |progress: f32, budget: f32| -> Vec<f32> {
            let p_emb = sinusoidal_embed_256(progress);
            let b_emb = sinusoidal_embed_256(budget);
            let mut inp = [0.0_f32; DORY2_COND * 2];
            inp[..DORY2_COND].copy_from_slice(&p_emb);
            inp[DORY2_COND..].copy_from_slice(&b_emb);
            let mut h = matvec_f32(
                &cond_up_w,
                &inp,
                Some(&cond_up_b),
                DORY2_COND,
                DORY2_COND * 2,
            );
            for v in &mut h {
                *v = silu_f32(*v);
            }
            matvec_f32(&cond_dn_w, &h, Some(&cond_dn_b), DORY2_COND, DORY2_COND)
        };

        // 10 recurrent cond vectors `(K=1..=4, k=0..K)` & 4 output cond vectors `(K=1..=4)`
        let mut rec_conds: Vec<Vec<f32>> = Vec::with_capacity(10);
        let mut out_conds: Vec<Vec<f32>> = Vec::with_capacity(4);
        for k_tot in 1..=DORY2_MAX_LOOPS_1423_SSOT {
            let budget =
                (k_tot.min(DORY2_MAX_LOOPS_1423_SSOT) as f32) / (DORY2_MAX_LOOPS_1423_SSOT as f32);
            for lk in 0..k_tot {
                let progress = ((lk + 1) as f32) / (k_tot as f32);
                rec_conds.push(compute_cond(progress, budget));
            }
            out_conds.push(compute_cond(1.0, budget));
        }

        // 2. Precompute Global Seams (`10` slots × `3072`)
        let entry_norm_w = upload_f32(
            &ctx,
            &load_f32_tensor(&mut file, &hdr, "loop_entry_norm.weight")?,
        )?;
        let eg_w = load_f32_tensor(&mut file, &hdr, "loop_entry_gamma.weight")?;
        let eg_b = load_f32_tensor(&mut file, &hdr, "loop_entry_gamma.bias")?;
        let eb_w = load_f32_tensor(&mut file, &hdr, "loop_entry_beta.weight")?;
        let eb_b = load_f32_tensor(&mut file, &hdr, "loop_entry_beta.bias")?;
        let em_w = load_f32_tensor(&mut file, &hdr, "loop_input_mix.weight")?;
        let em_b = load_f32_tensor(&mut file, &hdr, "loop_input_mix.bias")?;
        let ex_w = load_f32_tensor(&mut file, &hdr, "loop_exit_gate.weight")?;
        let ex_b = load_f32_tensor(&mut file, &hdr, "loop_exit_gate.bias")?;

        let mut ent_gamma_all = Vec::with_capacity(10 * DORY2_D);
        let mut ent_beta_all = Vec::with_capacity(10 * DORY2_D);
        let mut ent_mix_all = Vec::with_capacity(10 * DORY2_D);
        let mut exit_gate_all = Vec::with_capacity(10 * DORY2_D);
        let mut slot_i = 0usize;
        for k_tot in 1..=DORY2_MAX_LOOPS_1423_SSOT {
            for lk in 0..k_tot {
                let c = &rec_conds[slot_i];
                slot_i += 1;
                let mut g = matvec_f32(&eg_w, c, Some(&eg_b), DORY2_D, DORY2_COND);
                for v in &mut g {
                    *v += 1.0;
                }
                let b = matvec_f32(&eb_w, c, Some(&eb_b), DORY2_D, DORY2_COND);
                let m = matvec_f32(&em_w, c, Some(&em_b), DORY2_D, DORY2_COND);
                let mut ex = matvec_f32(&ex_w, c, Some(&ex_b), DORY2_D, DORY2_COND);
                if lk == 0 {
                    for v in &mut ex {
                        *v += 1.0;
                    }
                }
                ent_gamma_all.extend_from_slice(&g);
                ent_beta_all.extend_from_slice(&b);
                ent_mix_all.extend_from_slice(&m);
                exit_gate_all.extend_from_slice(&ex);
            }
        }

        let state_alpha_raw = load_f32_tensor(&mut file, &hdr, "state_alpha.weight")?;
        let state_alpha_sp_vec: Vec<f32> = state_alpha_raw.into_iter().map(softplus_f32).collect();
        let su_info = hdr
            .tensors
            .get("state_update.weight")
            .ok_or("missing state_update.weight")?;
        let su_raw = read_tensor_bytes(&mut file, hdr.data_offset, su_info)?;
        let state_update_w = DeviceBuf::alloc_zeroed(&ctx, su_raw.len())?;
        state_update_w.copy_from_host_bytes(&su_raw)?;
        vram_weight_bytes += state_update_w.byte_len;
        let state_update_b = upload_f32(
            &ctx,
            &load_f32_tensor(&mut file, &hdr, "state_update.bias")?,
        )?;

        let seams = Dory2GlobalSeams {
            entry_norm_w,
            ent_gamma_1p: upload_f32(&ctx, &ent_gamma_all)?,
            ent_beta: upload_f32(&ctx, &ent_beta_all)?,
            ent_mix: upload_f32(&ctx, &ent_mix_all)?,
            exit_gate: upload_f32(&ctx, &exit_gate_all)?,
            state_alpha_sp: upload_f32(&ctx, &state_alpha_sp_vec)?,
            state_update_w,
            state_update_b,
        };
        vram_weight_bytes += seams.ent_gamma_1p.byte_len * 4;

        // 3. Embeddings & LM Head
        let embed = upload_linear(
            &ctx,
            &mut file,
            &hdr,
            "token_embd.weight",
            DORY2_D,
            DORY2_VOCAB,
            &mut vram_weight_bytes,
        )?;
        let is_bf16_weights = matches!(embed, Dory2Linear::Bf16 { .. });
        let output_norm_w = upload_f32(
            &ctx,
            &load_f32_tensor(&mut file, &hdr, "output_norm.weight")?,
        )?;
        let lm_head = upload_linear(
            &ctx,
            &mut file,
            &hdr,
            "output.weight",
            DORY2_D,
            DORY2_VOCAB,
            &mut vram_weight_bytes,
        )?;

        // 4. Load all 52 physical layers & precompute per-layer modulation banks (`layer >= 14`)
        let mut layers = Vec::with_capacity(DORY2_PHYS_LAYERS_1423_SSOT);
        let mut gdp_in_i = 0usize;
        let mut gdp_rec_i = 0usize;
        let mut gdp_out_i = 0usize;
        let mut attn_in_i = 0usize;
        let mut attn_rec_i = 0usize;
        let mut attn_out_i = 0usize;

        let pat_bytes = hdr.layer_pattern.as_bytes();
        for (l, &ch) in pat_bytes.iter().enumerate() {
            let block_kind: u64 = if l < DORY2_INPUT_LAYERS_1423_SSOT {
                0
            } else if l < DORY2_INPUT_LAYERS_1423_SSOT + DORY2_RECURRENT_LAYERS_1423_SSOT {
                1
            } else {
                2
            };
            let norm_w = upload_f32(
                &ctx,
                &load_f32_tensor(&mut file, &hdr, &format!("blk.{l}.attn_norm.weight"))?,
            )?;

            let cond = if block_kind != 0 {
                let c_list = if block_kind == 1 {
                    &rec_conds
                } else {
                    &out_conds
                };
                let gw = load_f32_tensor(&mut file, &hdr, &format!("blk.{l}.loop_gamma.weight"))?;
                let gb = load_f32_tensor(&mut file, &hdr, &format!("blk.{l}.loop_gamma.bias"))?;
                let bw = load_f32_tensor(&mut file, &hdr, &format!("blk.{l}.loop_beta.weight"))?;
                let bb = load_f32_tensor(&mut file, &hdr, &format!("blk.{l}.loop_beta.bias"))?;
                let agw = load_f32_tensor(
                    &mut file,
                    &hdr,
                    &format!("blk.{l}.loop_adapter_gate.weight"),
                )?;
                let agb =
                    load_f32_tensor(&mut file, &hdr, &format!("blk.{l}.loop_adapter_gate.bias"))?;
                let ow = load_f32_tensor(&mut file, &hdr, &format!("blk.{l}.loop_gate.weight"))?;
                let ob = load_f32_tensor(&mut file, &hdr, &format!("blk.{l}.loop_gate.bias"))?;

                let mut g_all = Vec::with_capacity(c_list.len() * DORY2_D);
                let mut b_all = Vec::with_capacity(c_list.len() * DORY2_D);
                let mut ag_all = Vec::with_capacity(c_list.len() * DORY2_RANK);
                let mut og_all = Vec::with_capacity(c_list.len() * DORY2_D);
                for c in c_list {
                    let mut gv = matvec_f32(&gw, c, Some(&gb), DORY2_D, DORY2_COND);
                    for v in &mut gv {
                        *v += 1.0;
                    }
                    let bv = matvec_f32(&bw, c, Some(&bb), DORY2_D, DORY2_COND);
                    let agv = matvec_f32(&agw, c, Some(&agb), DORY2_RANK, DORY2_COND);
                    let mut ogv = matvec_f32(&ow, c, Some(&ob), DORY2_D, DORY2_COND);
                    for v in &mut ogv {
                        *v += 1.0;
                    }
                    g_all.extend_from_slice(&gv);
                    b_all.extend_from_slice(&bv);
                    ag_all.extend_from_slice(&agv);
                    og_all.extend_from_slice(&ogv);
                }
                let ad_down = upload_linear(
                    &ctx,
                    &mut file,
                    &hdr,
                    &format!("blk.{l}.loop_adapter_down.weight"),
                    DORY2_D,
                    DORY2_RANK,
                    &mut vram_weight_bytes,
                )?;
                let ad_up = upload_linear(
                    &ctx,
                    &mut file,
                    &hdr,
                    &format!("blk.{l}.loop_adapter_up.weight"),
                    DORY2_RANK,
                    DORY2_D,
                    &mut vram_weight_bytes,
                )?;
                let bank = LayerCondBank {
                    gamma_1p: upload_f32(&ctx, &g_all)?,
                    beta: upload_f32(&ctx, &b_all)?,
                    ad_gate: upload_f32(&ctx, &ag_all)?,
                    out_gate: upload_f32(&ctx, &og_all)?,
                    ad_down,
                    ad_up,
                };
                vram_weight_bytes += bank.gamma_1p.byte_len
                    + bank.beta.byte_len
                    + bank.ad_gate.byte_len
                    + bank.out_gate.byte_len;
                Some(bank)
            } else {
                None
            };

            let mixer = match ch {
                b'M' => {
                    let local_idx = match block_kind {
                        0 => {
                            let i = gdp_in_i;
                            gdp_in_i += 1;
                            i
                        }
                        1 => {
                            let i = gdp_rec_i;
                            gdp_rec_i += 1;
                            i
                        }
                        _ => {
                            let i = gdp_out_i;
                            gdp_out_i += 1;
                            i
                        }
                    };
                    let mut ssm_a_vec =
                        load_f32_tensor(&mut file, &hdr, &format!("blk.{l}.ssm_a"))?;
                    // Lean 4 SSOT Trap-1 guard: GGUF `ssm_a` already stores `-exp(A_log)`!
                    if dory2_gdp_needs_neg_exp_1423_ir(true) {
                        for v in &mut ssm_a_vec {
                            *v = -v.exp();
                        }
                    }
                    Dory2Mixer::Gdp {
                        local_idx,
                        q_proj: upload_linear(
                            &ctx,
                            &mut file,
                            &hdr,
                            &format!("blk.{l}.attn_q.weight"),
                            DORY2_D,
                            DORY2_GDP_K_HEADS_1423_SSOT * DORY2_GDP_K_HEAD_DIM_1423_SSOT,
                            &mut vram_weight_bytes,
                        )?,
                        k_proj: upload_linear(
                            &ctx,
                            &mut file,
                            &hdr,
                            &format!("blk.{l}.attn_k.weight"),
                            DORY2_D,
                            DORY2_GDP_HOUSEHOLDER_1423_SSOT
                                * DORY2_GDP_K_HEADS_1423_SSOT
                                * DORY2_GDP_K_HEAD_DIM_1423_SSOT,
                            &mut vram_weight_bytes,
                        )?,
                        v_proj: upload_linear(
                            &ctx,
                            &mut file,
                            &hdr,
                            &format!("blk.{l}.attn_v.weight"),
                            DORY2_D,
                            DORY2_GDP_HOUSEHOLDER_1423_SSOT
                                * DORY2_GDP_V_HEADS_1423_SSOT
                                * DORY2_GDP_V_HEAD_DIM_1423_SSOT,
                            &mut vram_weight_bytes,
                        )?,
                        z_gate: upload_linear(
                            &ctx,
                            &mut file,
                            &hdr,
                            &format!("blk.{l}.attn_gate.weight"),
                            DORY2_D,
                            DORY2_D,
                            &mut vram_weight_bytes,
                        )?,
                        a_proj: upload_linear(
                            &ctx,
                            &mut file,
                            &hdr,
                            &format!("blk.{l}.ssm_alpha.weight"),
                            DORY2_D,
                            DORY2_GDP_V_HEADS_1423_SSOT,
                            &mut vram_weight_bytes,
                        )?,
                        b_proj: upload_linear(
                            &ctx,
                            &mut file,
                            &hdr,
                            &format!("blk.{l}.ssm_beta.weight"),
                            DORY2_D,
                            DORY2_GDP_HOUSEHOLDER_1423_SSOT * DORY2_GDP_V_HEADS_1423_SSOT,
                            &mut vram_weight_bytes,
                        )?,
                        o_proj: upload_linear(
                            &ctx,
                            &mut file,
                            &hdr,
                            &format!("blk.{l}.ssm_out.weight"),
                            DORY2_D,
                            DORY2_D,
                            &mut vram_weight_bytes,
                        )?,
                        ssm_a: upload_f32(&ctx, &ssm_a_vec)?,
                        ssm_dt_bias: upload_f32(
                            &ctx,
                            &load_f32_tensor(&mut file, &hdr, &format!("blk.{l}.ssm_dt.bias"))?,
                        )?,
                        ssm_conv1d_w: upload_f32(
                            &ctx,
                            &load_f32_tensor(
                                &mut file,
                                &hdr,
                                &format!("blk.{l}.ssm_conv1d.weight"),
                            )?,
                        )?,
                        ssm_norm_w: upload_f32(
                            &ctx,
                            &load_f32_tensor(&mut file, &hdr, &format!("blk.{l}.ssm_norm.weight"))?,
                        )?,
                    }
                }
                b'*' => {
                    let local_idx = match block_kind {
                        0 => {
                            let i = attn_in_i;
                            attn_in_i += 1;
                            i
                        }
                        1 => {
                            let i = attn_rec_i;
                            attn_rec_i += 1;
                            i
                        }
                        _ => {
                            let i = attn_out_i;
                            attn_out_i += 1;
                            i
                        }
                    };
                    let kv_dim = DORY2_ATTN_KV_HEADS_1423_SSOT * DORY2_ATTN_HEAD_DIM_1423_SSOT;
                    let q_dim = DORY2_ATTN_HEADS_1423_SSOT * DORY2_ATTN_HEAD_DIM_1423_SSOT;
                    Dory2Mixer::Attn {
                        local_idx,
                        q_proj: upload_linear(
                            &ctx,
                            &mut file,
                            &hdr,
                            &format!("blk.{l}.attn_q.weight"),
                            DORY2_D,
                            q_dim,
                            &mut vram_weight_bytes,
                        )?,
                        k_proj: upload_linear(
                            &ctx,
                            &mut file,
                            &hdr,
                            &format!("blk.{l}.attn_k.weight"),
                            DORY2_D,
                            kv_dim,
                            &mut vram_weight_bytes,
                        )?,
                        v_proj: upload_linear(
                            &ctx,
                            &mut file,
                            &hdr,
                            &format!("blk.{l}.attn_v.weight"),
                            DORY2_D,
                            kv_dim,
                            &mut vram_weight_bytes,
                        )?,
                        o_proj: upload_linear(
                            &ctx,
                            &mut file,
                            &hdr,
                            &format!("blk.{l}.attn_output.weight"),
                            q_dim,
                            DORY2_D,
                            &mut vram_weight_bytes,
                        )?,
                    }
                }
                b'-' => Dory2Mixer::Mlp {
                    up_proj: upload_linear(
                        &ctx,
                        &mut file,
                        &hdr,
                        &format!("blk.{l}.ffn_up.weight"),
                        DORY2_D,
                        DORY2_FFN,
                        &mut vram_weight_bytes,
                    )?,
                    down_proj: upload_linear(
                        &ctx,
                        &mut file,
                        &hdr,
                        &format!("blk.{l}.ffn_down.weight"),
                        DORY2_FFN,
                        DORY2_D,
                        &mut vram_weight_bytes,
                    )?,
                },
                other => return Err(format!("unknown layer pattern char `{}`", other as char)),
            };
            layers.push(Dory2Layer {
                block_kind,
                norm_w,
                cond,
                mixer,
            });
        }

        // 5. Allocate state banks (Lean 4 SSOT disjoint: 73 GDP slots, 19 Attn slots)
        let mut gdp_state = Vec::with_capacity(DORY2_TOTAL_GDP_SLOTS_1423_SSOT);
        let mut conv_state = Vec::with_capacity(DORY2_TOTAL_GDP_SLOTS_1423_SSOT);
        let mut verify_gdp_hist = Vec::with_capacity(DORY2_TOTAL_GDP_SLOTS_1423_SSOT);
        let mut verify_conv_hist = Vec::with_capacity(DORY2_TOTAL_GDP_SLOTS_1423_SSOT);
        for _ in 0..DORY2_TOTAL_GDP_SLOTS_1423_SSOT {
            gdp_state.push(DeviceBuf::alloc_zeroed(&ctx, DORY2_GDP_STATE_FLOATS * 4)?);
            conv_state.push(DeviceBuf::alloc_zeroed(&ctx, DORY2_CONV_STATE_FLOATS * 4)?);
            verify_gdp_hist.push(DeviceBuf::alloc_zeroed(
                &ctx,
                DORY2_MAX_VERIFY_B * DORY2_GDP_STATE_FLOATS * 4,
            )?);
            verify_conv_hist.push(DeviceBuf::alloc_zeroed(
                &ctx,
                DORY2_MAX_VERIFY_B * DORY2_CONV_STATE_FLOATS * 4,
            )?);
        }
        let kv_bytes_per_slot =
            max_ctx * DORY2_ATTN_KV_HEADS_1423_SSOT * DORY2_ATTN_HEAD_DIM_1423_SSOT * 2;
        let mut k_cache = Vec::with_capacity(DORY2_TOTAL_ATTN_SLOTS_1423_SSOT);
        let mut v_cache = Vec::with_capacity(DORY2_TOTAL_ATTN_SLOTS_1423_SSOT);
        for _ in 0..DORY2_TOTAL_ATTN_SLOTS_1423_SSOT {
            k_cache.push(DeviceBuf::alloc_zeroed(&ctx, kv_bytes_per_slot)?);
            v_cache.push(DeviceBuf::alloc_zeroed(&ctx, kv_bytes_per_slot)?);
        }

        // 6. Reusable scratch buffers (dynamically sized via Lean 4 SSOT `#1452`)
        let (free_vram_pre, _) = ctx.mem_info().unwrap_or((0, 0));
        let prefill_chunk_cap =
            dory2_select_prefill_chunk_1452_ir(free_vram_pre as u64, max_ctx as u64) as usize;
        let max_wy_chunks = dory2_wy_num_chunks_1452_ir(prefill_chunk_cap as u64) as usize;
        let wy_ws_bytes = max_wy_chunks
            * DORY2_GDP_V_HEADS_1423_SSOT
            * DORY2_WY_FLOATS_PER_CHUNK_HEAD_1452_SSOT
            * 4;
        let cublaslt_ws_bytes = 32 * 1024 * 1024;
        let cublaslt = CublasLtBf16::try_load(cublaslt_ws_bytes);
        let has_lt = cublaslt.is_some();
        let eng = Self {
            prefill_chunk_cap,
            effective_prefill_chunk: prefill_chunk_cap,
            use_wy_gdp: true,
            use_gqa3_splitkv: true,
            use_gdp_192cta: true,
            use_fp8_prefill: {
                let v = std::env::var("DORY2_FP8_PREFILL").ok();
                dory2_prefill_use_fp8_1459_ir(v.is_some(), v.as_deref() == Some("1"))
            },
            prefill_state: cublaslt_bf16::Dory2PrefillState::new(
                std::env::var("DORY2_FP8_MLP_CACHE").ok().as_deref() != Some("0"),
            ),
            cublaslt,
            cublaslt_ws: DeviceBuf::alloc_zeroed(
                &ctx,
                if has_lt { cublaslt_ws_bytes } else { 256 },
            )?,
            fp8_scales: DeviceBuf::alloc_zeroed(&ctx, 16)?,
            w_bf16_scratch: DeviceBuf::alloc_zeroed(
                &ctx,
                if has_lt { DORY2_FFN * DORY2_D * 2 } else { 256 },
            )?,
            x_bf16_scratch: DeviceBuf::alloc_zeroed(
                &ctx,
                if has_lt {
                    prefill_chunk_cap * DORY2_FFN * 2
                } else {
                    256
                },
            )?,
            wy_gdp_ws: DeviceBuf::alloc_zeroed(&ctx, wy_ws_bytes)?,
            tok_ids_dev: DeviceBuf::alloc_zeroed(&ctx, prefill_chunk_cap * 4)?,
            x_buf: DeviceBuf::alloc_zeroed(&ctx, prefill_chunk_cap * DORY2_D * 4)?,
            h_in_buf: DeviceBuf::alloc_zeroed(&ctx, prefill_chunk_cap * DORY2_D * 4)?,
            state_s_buf: DeviceBuf::alloc_zeroed(&ctx, prefill_chunk_cap * DORY2_D * 4)?,
            x_in_buf: DeviceBuf::alloc_zeroed(&ctx, prefill_chunk_cap * DORY2_D * 4)?,
            u_buf: DeviceBuf::alloc_zeroed(&ctx, prefill_chunk_cap * DORY2_D * 4)?,
            ad_mid_buf: DeviceBuf::alloc_zeroed(&ctx, prefill_chunk_cap * DORY2_RANK * 4)?,
            y_buf: DeviceBuf::alloc_zeroed(&ctx, prefill_chunk_cap * DORY2_D * 4)?,
            mlp_mid_buf: DeviceBuf::alloc_zeroed(&ctx, prefill_chunk_cap * DORY2_FFN * 4)?,
            gdp_v_buf: DeviceBuf::alloc_zeroed(&ctx, prefill_chunk_cap * 9216 * 4)?,
            gdp_k_buf: DeviceBuf::alloc_zeroed(&ctx, prefill_chunk_cap * 1536 * 4)?,
            gdp_q_buf: DeviceBuf::alloc_zeroed(&ctx, prefill_chunk_cap * 512 * 4)?,
            gdp_z_buf: DeviceBuf::alloc_zeroed(&ctx, prefill_chunk_cap * DORY2_D * 4)?,
            gdp_a_buf: DeviceBuf::alloc_zeroed(&ctx, prefill_chunk_cap * 96 * 4)?,
            gdp_b_buf: DeviceBuf::alloc_zeroed(&ctx, prefill_chunk_cap * 288 * 4)?,
            attn_q_buf: DeviceBuf::alloc_zeroed(&ctx, prefill_chunk_cap * DORY2_D * 4)?,
            attn_k_buf: DeviceBuf::alloc_zeroed(&ctx, prefill_chunk_cap * 1024 * 4)?,
            attn_v_buf: DeviceBuf::alloc_zeroed(&ctx, prefill_chunk_cap * 1024 * 4)?,
            q8_x_i8: DeviceBuf::alloc_zeroed(&ctx, prefill_chunk_cap * DORY2_FFN)?,
            q8_x_scale: DeviceBuf::alloc_zeroed(
                &ctx,
                prefill_chunk_cap * (DORY2_FFN / DORY2_Q8_BLOCK_1423_SSOT) * 4,
            )?,
            logits_buf: DeviceBuf::alloc_zeroed(&ctx, DORY2_MAX_VERIFY_B * DORY2_VOCAB * 4)?,
            argmax_vals: DeviceBuf::alloc_zeroed(&ctx, DORY2_MAX_VERIFY_B * 128 * 4)?,
            argmax_ids: DeviceBuf::alloc_zeroed(&ctx, DORY2_MAX_VERIFY_B * 128 * 4)?,
            draft_h_in_buf: DeviceBuf::alloc_zeroed(&ctx, DORY2_MAX_VERIFY_B * DORY2_D * 4)?,
            d_pos_dev: DeviceBuf::alloc_zeroed(&ctx, 4)?,
            draft_toks_dev: DeviceBuf::alloc_zeroed(&ctx, DORY2_MAX_VERIFY_B * 4)?,
            target_toks_dev: DeviceBuf::alloc_zeroed(&ctx, DORY2_MAX_VERIFY_B * 4)?,
            gqa_part_o: DeviceBuf::alloc_zeroed(
                &ctx,
                DORY2_MAX_VERIFY_B
                    * DORY2_ATTN_HEADS_1423_SSOT
                    * DORY2_GQA3_MAX_SPLITS_1452_SSOT
                    * DORY2_ATTN_HEAD_DIM_1423_SSOT
                    * 4,
            )?,
            gqa_part_ml: DeviceBuf::alloc_zeroed(
                &ctx,
                DORY2_MAX_VERIFY_B
                    * DORY2_ATTN_HEADS_1423_SSOT
                    * DORY2_GQA3_MAX_SPLITS_1452_SSOT
                    * 2
                    * 4,
            )?,
            use_cuda_graphs: std::env::var("LEANSONIC_DORY2_NO_GRAPH")
                .map(|v| v != "1")
                .unwrap_or(true),
            evict_first_1pass: false,
            evict_first_kv: false,
            hybrid_suffix_spec: true,
            dynamic_gamma: false,
            last_prompt_tokens: Vec::new(),
            live_kv: prefix_cache::Dory2LiveKvTracker::new(),
            batch_c: batch_c::Dory2BatchCState::new(
                layers.len() == DORY2_PHYS_LAYERS_1423_SSOT
                    && matches!(
                        layers[DORY2_PHYS_LAYERS_1423_SSOT - 2].mixer,
                        Dory2Mixer::Gdp { .. }
                    )
                    && matches!(
                        layers[DORY2_PHYS_LAYERS_1423_SSOT - 1].mixer,
                        Dory2Mixer::Mlp { .. }
                    ),
            ),
            logits_valid: false,
            use_gpu_masked_argmax: true,
            solo_graphs: HashMap::new(),
            masked_solo_graphs: HashMap::new(),
            spec_round_graphs: HashMap::new(),
            suffix_verify_graphs: HashMap::new(),
            catchup_graphs: HashMap::new(),
            rollback_graphs: HashMap::new(),
            multislot_pool: None,
            use_ms_imma_1714: std::env::var("LEANSONIC_DORY2_MS_IMMA_1714")
                .map(|v| v != "0" && v != "false")
                .unwrap_or(true),
            use_ms_json_gpu_1706: std::env::var("LEANSONIC_DORY2_MS_JSON_GPU_1706")
                .map(|v| v != "0" && v != "false")
                .unwrap_or(true),
            ctx,
            fns,
            tokenizer,
            rms_eps: hdr.rms_eps,
            max_ctx,
            pos: 0,
            num_loops: if dory2_valid_num_loops_1423_ir(hdr.default_num_loops as u64) {
                hdr.default_num_loops
            } else {
                DORY2_DEFAULT_LOOPS_1423_SSOT
            },
            kv_mode: if hdr.default_last_loop {
                Dory2KvMode::LastLoop
            } else {
                Dory2KvMode::PerLoop
            },
            draft_loops: 1,
            is_bf16_weights,
            vram_weight_bytes,
            embed,
            output_norm_w,
            lm_head,
            seams,
            layers,
            gdp_state,
            conv_state,
            k_cache,
            v_cache,
            verify_gdp_hist,
            verify_conv_hist,
        };
        eng.ctx.sync_compute()?;
        let (free_b, total_b) = eng.ctx.mem_info().unwrap_or((0, 0));
        eprintln!(
            "[dory2] loaded 52-phys ({} logical @ K={}) {} on `{}` in {:.2}s (weights={:.2} GiB, free={:.2}/{:.2} GiB, max_ctx={}, prefill_chunk={}, prefill_mode={}, kv={:?})",
            dory2_logical_layers_1423_ir(eng.num_loops as u64),
            eng.num_loops,
            if eng.is_bf16_weights { "BF16" } else { "Q8_K_XL(SoA-W8A8)" },
            eng.ctx.device_name,
            t_load.elapsed().as_secs_f64(),
            eng.vram_weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            free_b as f64 / (1024.0 * 1024.0 * 1024.0),
            total_b as f64 / (1024.0 * 1024.0 * 1024.0),
            eng.max_ctx,
            eng.prefill_chunk_cap,
            if eng.use_fp8_prefill { "fp8_optin" } else { "bf16" },
            eng.kv_mode,
        );
        Ok(eng)
    }

    pub fn bind_cuda_ctx(&self) -> Result<(), String> {
        self.ctx.bind_current()
    }

    pub fn device_name(&self) -> &str {
        &self.ctx.device_name
    }

    pub fn tokenizer(&self) -> &Dory2Tokenizer {
        &self.tokenizer
    }

    pub fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    #[inline]
    pub fn effective_prefill_chunk(&self) -> usize {
        self.effective_prefill_chunk
    }

    #[inline]
    pub fn is_fp8_prefill_enabled(&self) -> bool {
        self.use_fp8_prefill
    }

    #[inline]
    pub fn is_wy_gdp_enabled(&self) -> bool {
        self.use_wy_gdp
    }

    #[inline]
    pub fn use_ms_imma_1714(&self) -> bool {
        self.use_ms_imma_1714
    }

    pub fn set_use_ms_imma_1714(&mut self, enable: bool) {
        if self.use_ms_imma_1714 != enable {
            self.use_ms_imma_1714 = enable;
            if let Some(ref mut pool) = self.multislot_pool {
                pool.decode_graphs.clear();
            }
        }
    }

    #[inline]
    pub fn use_ms_json_gpu_1706(&self) -> bool {
        self.use_ms_json_gpu_1706
    }

    pub fn set_use_ms_json_gpu_1706(&mut self, enable: bool) {
        self.use_ms_json_gpu_1706 = enable;
    }

    pub fn current_pos(&self) -> usize {
        self.pos
    }

    pub fn num_loops(&self) -> usize {
        self.num_loops
    }

    pub fn kv_mode(&self) -> Dory2KvMode {
        self.kv_mode
    }

    pub fn vram_weight_bytes(&self) -> usize {
        self.vram_weight_bytes
    }

    pub fn free_vram_bytes(&self) -> Result<usize, String> {
        Ok(self.ctx.mem_info()?.0)
    }

    #[inline]
    fn gqa_tier_for_pos(pos: usize) -> u8 {
        dory2_gqa3_tier_for_pos_1452_ir(pos as u64) as u8
    }

    pub fn reset(&mut self) -> Result<(), String> {
        let stream = self.ctx.compute_stream;
        for buf in self.gdp_state.iter().chain(self.conv_state.iter()) {
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemsetD32Async)(buf.ptr, 0, buf.byte_len / 4, stream),
                    "dory2 reset memset",
                )?;
            }
        }
        self.ctx.sync_compute()?;
        self.pos = 0;
        self.live_kv.invalidate();
        self.logits_valid = false;
        Ok(())
    }

    #[inline]
    pub(super) unsafe fn launch(
        &self,
        f: CUfunction,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        args: &mut [*mut c_void],
        stream: CUstream,
    ) -> Result<(), String> {
        check_cu(
            (self.ctx.api.cuLaunchKernel)(
                f,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                0,
                stream,
                args.as_mut_ptr(),
                core::ptr::null_mut(),
            ),
            "dory2 cuLaunchKernel",
        )
    }

    fn quantize_x(&self, x_ptr: CUdeviceptr, b: usize, k: usize) -> Result<(), String> {
        let stream = self.ctx.compute_stream;
        let n_blks = k / DORY2_Q8_BLOCK_1423_SSOT;
        let warps_per_cta = 8u32;
        let gx = (n_blks as u32).div_ceil(warps_per_cta);
        let mut px = x_ptr;
        let mut pi8 = self.q8_x_i8.ptr;
        let mut psc = self.q8_x_scale.ptr;
        let mut pb = b as i32;
        let mut pk = k as i32;
        let mut args: [*mut c_void; 5] = [
            (&mut px as *mut CUdeviceptr).cast(),
            (&mut pi8 as *mut CUdeviceptr).cast(),
            (&mut psc as *mut CUdeviceptr).cast(),
            (&mut pb as *mut i32).cast(),
            (&mut pk as *mut i32).cast(),
        ];
        unsafe {
            self.launch(
                self.fns.quant_x_q8_32,
                (gx, b as u32, 1),
                (256, 1, 1),
                &mut args,
                stream,
            )
        }
    }

    /// Run a linear projection (`Q8_0` SoA or `BF16`). If `prequantized` is true, `self.q8_x_i8/scale`
    /// already holds the quantized `x_ptr` (saves redundant quantization across Q/K/V/Z/A/B sharing `u_buf`!).
    #[allow(clippy::too_many_arguments)]
    fn run_linear(
        &self,
        lin: &Dory2Linear,
        x_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        out_gate_ptr: CUdeviceptr,
        b: usize,
        accum_mode: i32,
        prequantized: bool,
    ) -> Result<(), String> {
        self.run_linear_ex(
            lin,
            x_ptr,
            out_ptr,
            out_gate_ptr,
            b,
            accum_mode,
            prequantized,
            false,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_linear_ex(
        &self,
        lin: &Dory2Linear,
        x_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        out_gate_ptr: CUdeviceptr,
        b: usize,
        accum_mode: i32,
        prequantized: bool,
        relu2_input: bool,
        allow_rec_mlp_cache: bool,
    ) -> Result<(), String> {
        let stream = self.ctx.compute_stream;
        if self.try_run_linear_cublaslt_bf16(
            lin,
            x_ptr,
            out_ptr,
            out_gate_ptr,
            b,
            accum_mode,
            prequantized,
            relu2_input,
            allow_rec_mlp_cache,
        )? {
            return Ok(());
        }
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
                    let gx = (*n_out as u32).div_ceil(8);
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
                            if self.evict_first_1pass && *n_out <= 12_288 && *k_in == DORY2_D {
                                self.fns.q8_dp4a_gemv_evict_f32
                            } else {
                                self.fns.q8_dp4a_gemv_f32
                            },
                            (gx, 1, 1),
                            (256, 1, 1),
                            &mut args,
                            stream,
                        )
                    }
                } else if b <= DORY2_MAX_VERIFY_B {
                    let gx = (*n_out as u32).div_ceil(8);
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
                    unsafe {
                        self.launch(
                            self.fns.q8_dp4a_gemm_b8_f32,
                            (gx, 1, 1),
                            (256, 1, 1),
                            &mut args,
                            stream,
                        )
                    }
                } else if (*k_in & 63) == 0 {
                    let gx = (*n_out as u32).div_ceil(DORY2_TC_BN_1447_SSOT as u32);
                    let gy = (b as u32).div_ceil(DORY2_TC_BM_1447_SSOT as u32);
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
                    unsafe {
                        self.launch(
                            self.fns.w8a8_tc_gemm_bm64_bn128_bk64_f32,
                            (gx, gy, 1),
                            (256, 1, 1),
                            &mut args,
                            stream,
                        )
                    }
                } else {
                    let gx = (*n_out as u32).div_ceil(64);
                    let gy = (b as u32).div_ceil(16);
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
                    unsafe {
                        self.launch(
                            self.fns.w8a8_tc_gemm_f32,
                            (gx, gy, 1),
                            (256, 1, 1),
                            &mut args,
                            stream,
                        )
                    }
                }
            }
            Dory2Linear::Bf16 {
                w_bf16,
                n_out,
                k_in,
            } => {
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
                if b >= 16 && (*k_in & 31) == 0 {
                    unsafe {
                        self.launch(
                            self.fns.bf16_tc_gemm_f32,
                            ((*n_out as u32).div_ceil(64), (b as u32).div_ceil(64), 1),
                            (256, 1, 1),
                            &mut args,
                            stream,
                        )
                    }
                } else {
                    let gx = (*n_out as u32).div_ceil(8);
                    unsafe {
                        self.launch(
                            self.fns.bf16_linear_f32,
                            (gx, b as u32, 1),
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
    fn run_layer(
        &self,
        layer: &Dory2Layer,
        x_ptr: CUdeviceptr,
        b: usize,
        d_pos_ptr: CUdeviceptr,
        pos_offset: i32,
        gqa_tier: u8,
        bank_is_draft: bool,
        loop_k: usize,
        num_loops: usize,
        cond_slot: usize,
        hist_cfg: Option<(usize, usize)>,
        gdp_state_only: bool,
        use_wy_hist: bool,
    ) -> Result<(), String> {
        let stream = self.ctx.compute_stream;
        let last_loop = self.kv_mode == Dory2KvMode::LastLoop;

        // 1. Fused RMSNorm (+ AdaLN) + optional Q8 quantization (`q8_x_i8 / q8_x_scale`)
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
        let use_lt = b >= 128 && self.cublaslt.is_some();
        let fuse_norm_q8 = !self.is_bf16_weights && !use_lt;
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

        // 2. Gated Rank-256 Adapter
        let mut mixer_u_prequantized = if let Some(ref c) = layer.cond {
            let ag_ptr = c.ad_gate.ptr + (cond_slot * DORY2_RANK * 4) as u64;
            self.run_linear(
                &c.ad_down,
                self.u_buf.ptr,
                self.ad_mid_buf.ptr,
                ag_ptr,
                b,
                3,
                fuse_norm_q8,
            )?;
            if let Dory2Linear::Q8Split {
                w_i8,
                w_scale_f16,
                n_out: DORY2_D,
                k_in: DORY2_RANK,
                ..
            } = &c.ad_up
            {
                if b <= DORY2_MAX_VERIFY_B {
                    let mut pw = w_i8.ptr;
                    let mut pws = w_scale_f16.ptr;
                    let mut pam = self.ad_mid_buf.ptr;
                    let mut pu = self.u_buf.ptr;
                    let mut pqi = self.q8_x_i8.ptr;
                    let mut pqs = self.q8_x_scale.ptr;
                    let mut pb = b as i32;
                    let mut args: [*mut c_void; 7] = [
                        (&mut pw as *mut CUdeviceptr).cast(),
                        (&mut pws as *mut CUdeviceptr).cast(),
                        (&mut pam as *mut CUdeviceptr).cast(),
                        (&mut pu as *mut CUdeviceptr).cast(),
                        (&mut pqi as *mut CUdeviceptr).cast(),
                        (&mut pqs as *mut CUdeviceptr).cast(),
                        (&mut pb as *mut i32).cast(),
                    ];
                    unsafe {
                        self.launch(
                            self.fns.ad_up_res_q8_f32,
                            (
                                crate::generated_spec::DORY2_AD_UP_Q8_OUT_BLOCKS_1447V2_SSOT as u32,
                                b as u32,
                                1,
                            ),
                            (256, 1, 1),
                            &mut args,
                            stream,
                        )?;
                    }
                    true
                } else {
                    self.run_linear(
                        &c.ad_up,
                        self.ad_mid_buf.ptr,
                        self.u_buf.ptr,
                        0,
                        b,
                        1,
                        false,
                    )?;
                    false
                }
            } else {
                self.run_linear(
                    &c.ad_up,
                    self.ad_mid_buf.ptr,
                    self.u_buf.ptr,
                    0,
                    b,
                    1,
                    false,
                )?;
                false
            }
        } else {
            fuse_norm_q8
        };

        if use_lt {
            self.prefill_state.invalidate_x_scratch();
            mixer_u_prequantized = true;
        }

        let accum_mode = if layer.cond.is_some() { 2 } else { 1 };

        // 3. Mixer (`M` = 3-Householder GDP, `*` = NoPE GQA, `-` = Squared-ReLU MLP)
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
                // `#1446`: Fused single-launch GDP 6-proj when all 6 weights are Q8Split & B <= 8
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
                    ) if b <= DORY2_MAX_VERIFY_B => {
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
                            unsafe {
                                self.launch(
                                    self.fns.q8_dp4a_gdp6_b8_f32,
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
                    self.run_linear(v_proj, self.u_buf.ptr, self.gdp_v_buf.ptr, 0, b, 0, true)?;
                    self.run_linear(k_proj, self.u_buf.ptr, self.gdp_k_buf.ptr, 0, b, 0, true)?;
                    self.run_linear(q_proj, self.u_buf.ptr, self.gdp_q_buf.ptr, 0, b, 0, true)?;
                    self.run_linear(z_gate, self.u_buf.ptr, self.gdp_z_buf.ptr, 0, b, 0, true)?;
                    self.run_linear(a_proj, self.u_buf.ptr, self.gdp_a_buf.ptr, 0, b, 0, true)?;
                    self.run_linear(b_proj, self.u_buf.ptr, self.gdp_b_buf.ptr, 0, b, 0, true)?;
                }

                let slot = dory2_gdp_slot_idx_1423_ir(
                    bank_is_draft,
                    layer.block_kind,
                    *local_idx as u64,
                    loop_k as u64,
                    num_loops as u64,
                ) as usize;
                // `#1440` + `#1479` + `#1518`: Direct history pointer offset (or idle `wy_gdp_ws` for `g=7` Suffix)
                let (hist_conv_ptr, hist_gdp_ptr, hist_rows) = if let Some((base_row, rows)) =
                    hist_cfg
                {
                    if use_wy_hist {
                        debug_assert_eq!(base_row, 0);
                        debug_assert_eq!(rows, DORY2_WY_HIST_ROWS_1518_SSOT);
                        (
                            self.wy_gdp_ws.ptr + dory2_wy_hist_conv_off_1518_ir(slot as u64, 0),
                            self.wy_gdp_ws.ptr + dory2_wy_hist_gdp_off_1518_ir(slot as u64, 0),
                            rows as i32,
                        )
                    } else {
                        debug_assert!(dory2_hist_write_valid_1440_ir(base_row as u64, rows as u64));
                        debug_assert!(dory2_hist_write_preserves_row7_1479_ir(
                            base_row as u64,
                            rows as u64,
                            self.live_kv.has_row7_resend(),
                        ));
                        let c_off = (base_row * DORY2_CONV_STATE_FLOATS * 4) as u64;
                        let g_off = (base_row * DORY2_GDP_STATE_FLOATS * 4) as u64;
                        (
                            self.verify_conv_hist[slot].ptr + c_off,
                            self.verify_gdp_hist[slot].ptr + g_off,
                            rows as i32,
                        )
                    }
                } else {
                    (0, 0, 0)
                };

                // `#1452` Track 1A/1B: Prefill Spatial Conv1d + Chunk-16 WY TF32 GDP (`B >= 32, no hist`)
                if self.use_wy_gdp && hist_cfg.is_none() && b >= DORY2_WY_MIN_BATCH_1452_SSOT {
                    let conv_out_ptr: CUdeviceptr = if b >= DORY2_SPATIAL_CONV_MIN_BATCH_1452_SSOT {
                        let gy = (b as u32).div_ceil(DORY2_SPATIAL_CONV_TILE_T_1452_SSOT as u32);
                        let mut pv = self.gdp_v_buf.ptr;
                        let mut pk = self.gdp_k_buf.ptr;
                        let mut pq = self.gdp_q_buf.ptr;
                        let mut pcw = ssm_conv1d_w.ptr;
                        let mut pcs = self.conv_state[slot].ptr;
                        let mut pco = self.mlp_mid_buf.ptr;
                        let mut pb = b as i32;
                        let mut args: [*mut c_void; 7] = [
                            (&mut pv as *mut CUdeviceptr).cast(),
                            (&mut pk as *mut CUdeviceptr).cast(),
                            (&mut pq as *mut CUdeviceptr).cast(),
                            (&mut pcw as *mut CUdeviceptr).cast(),
                            (&mut pcs as *mut CUdeviceptr).cast(),
                            (&mut pco as *mut CUdeviceptr).cast(),
                            (&mut pb as *mut i32).cast(),
                        ];
                        unsafe {
                            self.launch(
                                self.fns.conv1d_silu_prefill_f32,
                                ((DORY2_CONV_CH as u32).div_ceil(256), gy, 1),
                                (256, 1, 1),
                                &mut args,
                                stream,
                            )?;
                        }
                        let mut pco2 = self.mlp_mid_buf.ptr;
                        let mut pcs2 = self.conv_state[slot].ptr;
                        let mut pb2 = b as i32;
                        let mut cargs: [*mut c_void; 3] = [
                            (&mut pco2 as *mut CUdeviceptr).cast(),
                            (&mut pcs2 as *mut CUdeviceptr).cast(),
                            (&mut pb2 as *mut i32).cast(),
                        ];
                        unsafe {
                            self.launch(
                                self.fns.conv1d_commit_state_f32,
                                ((DORY2_CONV_CH as u32).div_ceil(256), 1, 1),
                                (256, 1, 1),
                                &mut cargs,
                                stream,
                            )?;
                        }
                        self.mlp_mid_buf.ptr
                    } else {
                        let mut pv = self.gdp_v_buf.ptr;
                        let mut pk = self.gdp_k_buf.ptr;
                        let mut pq = self.gdp_q_buf.ptr;
                        let mut pcw = ssm_conv1d_w.ptr;
                        let mut pcs = self.conv_state[slot].ptr;
                        let mut phc: CUdeviceptr = 0;
                        let mut pb = b as i32;
                        let mut phr = 0i32;
                        let mut args: [*mut c_void; 8] = [
                            (&mut pv as *mut CUdeviceptr).cast(),
                            (&mut pk as *mut CUdeviceptr).cast(),
                            (&mut pq as *mut CUdeviceptr).cast(),
                            (&mut pcw as *mut CUdeviceptr).cast(),
                            (&mut pcs as *mut CUdeviceptr).cast(),
                            (&mut phc as *mut CUdeviceptr).cast(),
                            (&mut pb as *mut i32).cast(),
                            (&mut phr as *mut i32).cast(),
                        ];
                        unsafe {
                            self.launch(
                                self.fns.conv1d_silu_batch_f32,
                                ((DORY2_CONV_CH as u32).div_ceil(256), 1, 1),
                                (256, 1, 1),
                                &mut args,
                                stream,
                            )?;
                        }
                        0
                    };
                    let n_chunks = dory2_wy_num_chunks_1452_ir(b as u64) as usize;
                    let total_ch = n_chunks * DORY2_GDP_V_HEADS_1423_SSOT;
                    let wy_bf16_bytes = total_ch * (48 * 64 + 48 * 32 + 16 * 48) * 2;
                    let wy_g_bytes = total_ch * 16 * 4;
                    let kn_bytes = n_chunks * DORY2_GDP_K_HEADS_1423_SSOT * 48 * 64 * 2;
                    let wy_bf16_ptr = self.wy_gdp_ws.ptr;
                    let wy_g_ptr = wy_bf16_ptr + ((wy_bf16_bytes + 255) & !255) as u64;
                    let kn_ptr = wy_g_ptr + ((wy_g_bytes + 255) & !255) as u64;
                    let qn_ptr = kn_ptr + ((kn_bytes + 255) & !255) as u64;
                    {
                        let mut pco = conv_out_ptr;
                        let mut pq = self.gdp_q_buf.ptr;
                        let mut pk = self.gdp_k_buf.ptr;
                        let mut pkn = kn_ptr;
                        let mut pqn = qn_ptr;
                        let mut pb = b as i32;
                        let mut args: [*mut c_void; 6] = [
                            (&mut pco as *mut CUdeviceptr).cast(),
                            (&mut pq as *mut CUdeviceptr).cast(),
                            (&mut pk as *mut CUdeviceptr).cast(),
                            (&mut pkn as *mut CUdeviceptr).cast(),
                            (&mut pqn as *mut CUdeviceptr).cast(),
                            (&mut pb as *mut i32).cast(),
                        ];
                        unsafe {
                            self.launch(
                                self.fns.gdp_wy_norm_qk_f16,
                                (DORY2_GDP_K_HEADS_1423_SSOT as u32, n_chunks as u32, 1),
                                (128, 1, 1),
                                &mut args,
                                stream,
                            )?;
                        }
                    }
                    {
                        let mut pco = conv_out_ptr;
                        let mut pv = self.gdp_v_buf.ptr;
                        let mut pa = self.gdp_a_buf.ptr;
                        let mut pb_in = self.gdp_b_buf.ptr;
                        let mut psa = ssm_a.ptr;
                        let mut pdtb = ssm_dt_bias.ptr;
                        let mut pkn = kn_ptr;
                        let mut pqn = qn_ptr;
                        let mut pws = wy_bf16_ptr;
                        let mut pwg = wy_g_ptr;
                        let mut pb = b as i32;
                        let mut args: [*mut c_void; 11] = [
                            (&mut pco as *mut CUdeviceptr).cast(),
                            (&mut pv as *mut CUdeviceptr).cast(),
                            (&mut pa as *mut CUdeviceptr).cast(),
                            (&mut pb_in as *mut CUdeviceptr).cast(),
                            (&mut psa as *mut CUdeviceptr).cast(),
                            (&mut pdtb as *mut CUdeviceptr).cast(),
                            (&mut pkn as *mut CUdeviceptr).cast(),
                            (&mut pqn as *mut CUdeviceptr).cast(),
                            (&mut pws as *mut CUdeviceptr).cast(),
                            (&mut pwg as *mut CUdeviceptr).cast(),
                            (&mut pb as *mut i32).cast(),
                        ];
                        unsafe {
                            self.launch(
                                self.fns.gdp_wy_prep_f16_c16,
                                (DORY2_GDP_V_HEADS_1423_SSOT as u32, n_chunks as u32, 1),
                                (128, 1, 1),
                                &mut args,
                                stream,
                            )?;
                        }
                    }
                    {
                        let mut pkn = kn_ptr;
                        let mut pqn = qn_ptr;
                        let mut pws = wy_bf16_ptr;
                        let mut pwg = wy_g_ptr;
                        let mut pst = self.gdp_state[slot].ptr;
                        let mut po = self.y_buf.ptr;
                        let mut pb = b as i32;
                        let mut args: [*mut c_void; 7] = [
                            (&mut pkn as *mut CUdeviceptr).cast(),
                            (&mut pqn as *mut CUdeviceptr).cast(),
                            (&mut pws as *mut CUdeviceptr).cast(),
                            (&mut pwg as *mut CUdeviceptr).cast(),
                            (&mut pst as *mut CUdeviceptr).cast(),
                            (&mut po as *mut CUdeviceptr).cast(),
                            (&mut pb as *mut i32).cast(),
                        ];
                        unsafe {
                            self.launch(
                                self.fns.gdp_wy_scan_f16_c16,
                                (DORY2_GDP_V_HEADS_1423_SSOT as u32, 2, 1),
                                (128, 1, 1),
                                &mut args,
                                stream,
                            )?;
                        }
                    }
                } else {
                    // Conv1d + SiLU + direct history write
                    {
                        let mut pv = self.gdp_v_buf.ptr;
                        let mut pk = self.gdp_k_buf.ptr;
                        let mut pq = self.gdp_q_buf.ptr;
                        let mut pcw = ssm_conv1d_w.ptr;
                        let mut pcs = self.conv_state[slot].ptr;
                        let mut phc = hist_conv_ptr;
                        let mut pb = b as i32;
                        let mut phr = hist_rows;
                        let mut args: [*mut c_void; 8] = [
                            (&mut pv as *mut CUdeviceptr).cast(),
                            (&mut pk as *mut CUdeviceptr).cast(),
                            (&mut pq as *mut CUdeviceptr).cast(),
                            (&mut pcw as *mut CUdeviceptr).cast(),
                            (&mut pcs as *mut CUdeviceptr).cast(),
                            (&mut phc as *mut CUdeviceptr).cast(),
                            (&mut pb as *mut i32).cast(),
                            (&mut phr as *mut i32).cast(),
                        ];
                        unsafe {
                            self.launch(
                                self.fns.conv1d_silu_batch_f32,
                                ((DORY2_CONV_CH as u32).div_ceil(256), 1, 1),
                                (256, 1, 1),
                                &mut args,
                                stream,
                            )?;
                        }
                    }
                    // 3-Householder rectangular GDP (`96`-CTA default or `#1452` Track 3 `192`-CTA candidate)
                    {
                        let mut pq = self.gdp_q_buf.ptr;
                        let mut pk = self.gdp_k_buf.ptr;
                        let mut pv = self.gdp_v_buf.ptr;
                        let mut pa = self.gdp_a_buf.ptr;
                        let mut pb_in = self.gdp_b_buf.ptr;
                        let mut psa = ssm_a.ptr;
                        let mut pdtb = ssm_dt_bias.ptr;
                        let mut pst = self.gdp_state[slot].ptr;
                        let mut phs = hist_gdp_ptr;
                        let mut po = self.y_buf.ptr;
                        let mut pb = b as i32;
                        let mut phr = hist_rows;
                        let mut args: [*mut c_void; 12] = [
                            (&mut pq as *mut CUdeviceptr).cast(),
                            (&mut pk as *mut CUdeviceptr).cast(),
                            (&mut pv as *mut CUdeviceptr).cast(),
                            (&mut pa as *mut CUdeviceptr).cast(),
                            (&mut pb_in as *mut CUdeviceptr).cast(),
                            (&mut psa as *mut CUdeviceptr).cast(),
                            (&mut pdtb as *mut CUdeviceptr).cast(),
                            (&mut pst as *mut CUdeviceptr).cast(),
                            (&mut phs as *mut CUdeviceptr).cast(),
                            (&mut po as *mut CUdeviceptr).cast(),
                            (&mut pb as *mut i32).cast(),
                            (&mut phr as *mut i32).cast(),
                        ];
                        let (gdp_fn, gdp_gx) = if self.use_gdp_192cta {
                            (
                                self.fns.gdp_rect_3h_192cta_f32,
                                (DORY2_GDP_V_HEADS_1423_SSOT * 2) as u32,
                            )
                        } else {
                            (self.fns.gdp_rect_3h_f32, DORY2_GDP_V_HEADS_1423_SSOT as u32)
                        };
                        unsafe {
                            self.launch(gdp_fn, (gdp_gx, 1, 1), (32, 1, 1), &mut args, stream)?;
                        }
                    }
                }
                // Issue `#1497`: State-only early-stop right after Layer 50 GDP state/history write!
                if gdp_state_only {
                    self.prefill_state.invalidate_x_scratch();
                    self.batch_c.on_skip_gdp50_oproj_1497();
                    return Ok(());
                }
                // Fused Inner-gated Group RMSNorm + optional Q8 quant (`!use_lt`)
                let o_is_q8 = matches!(o_proj, Dory2Linear::Q8Split { .. }) && !use_lt;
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
                self.run_linear(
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
                // `#1446`: Fused single-launch GQA 3-proj when all 3 weights are Q8Split & B <= 8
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
                    ) if b <= DORY2_MAX_VERIFY_B => {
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
                            unsafe {
                                self.launch(
                                    self.fns.q8_dp4a_gqa3_b8_f32,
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
                    self.run_linear(q_proj, self.u_buf.ptr, self.attn_q_buf.ptr, 0, b, 0, true)?;
                    self.run_linear(k_proj, self.u_buf.ptr, self.attn_k_buf.ptr, 0, b, 0, true)?;
                    self.run_linear(v_proj, self.u_buf.ptr, self.attn_v_buf.ptr, 0, b, 0, true)?;
                }

                let slot = dory2_attn_slot_idx_1423_ir(
                    bank_is_draft,
                    last_loop,
                    layer.block_kind,
                    *local_idx as u64,
                    loop_k as u64,
                    num_loops as u64,
                ) as usize;
                {
                    let mut pk = self.attn_k_buf.ptr;
                    let mut pv = self.attn_v_buf.ptr;
                    let mut pkc = self.k_cache[slot].ptr;
                    let mut pvc = self.v_cache[slot].ptr;
                    let mut pdp = d_pos_ptr;
                    let mut poff = pos_offset;
                    let mut pb = b as i32;
                    let mut args: [*mut c_void; 7] = [
                        (&mut pk as *mut CUdeviceptr).cast(),
                        (&mut pv as *mut CUdeviceptr).cast(),
                        (&mut pkc as *mut CUdeviceptr).cast(),
                        (&mut pvc as *mut CUdeviceptr).cast(),
                        (&mut pdp as *mut CUdeviceptr).cast(),
                        (&mut poff as *mut i32).cast(),
                        (&mut pb as *mut i32).cast(),
                    ];
                    unsafe {
                        self.launch(
                            self.fns.kv_write_bf16,
                            (4, b as u32, 1),
                            (256, 1, 1),
                            &mut args,
                            stream,
                        )?;
                    }
                }
                // `#1452` Prefill `BQ=64` BF16 TC FA2 (`B >= 16`) vs GQA-3 `uint4` Dynamic Split-KV
                if b >= 16 && d_pos_ptr == 0 {
                    let mut pq = self.attn_q_buf.ptr;
                    let mut pkc = self.k_cache[slot].ptr;
                    let mut pvc = self.v_cache[slot].ptr;
                    let mut po = self.y_buf.ptr;
                    let mut psp = pos_offset;
                    let mut pb = b as i32;
                    let mut args: [*mut c_void; 6] = [
                        (&mut pq as *mut CUdeviceptr).cast(),
                        (&mut pkc as *mut CUdeviceptr).cast(),
                        (&mut pvc as *mut CUdeviceptr).cast(),
                        (&mut po as *mut CUdeviceptr).cast(),
                        (&mut psp as *mut i32).cast(),
                        (&mut pb as *mut i32).cast(),
                    ];
                    unsafe {
                        self.launch(
                            self.fns.nope_gqa_prefill_tc_bq64_f32,
                            (
                                DORY2_ATTN_HEADS_1423_SSOT as u32,
                                (b as u32).div_ceil(64),
                                1,
                            ),
                            (128, 1, 1),
                            &mut args,
                            stream,
                        )?;
                    }
                } else if self.use_gqa3_splitkv && b <= DORY2_MAX_VERIFY_B {
                    let splits = dory2_gqa3_splits_for_tier_1452_ir(gqa_tier as u64) as i32;
                    {
                        let mut pq = self.attn_q_buf.ptr;
                        let mut pkc = self.k_cache[slot].ptr;
                        let mut pvc = self.v_cache[slot].ptr;
                        let mut ppo = self.gqa_part_o.ptr;
                        let mut ppml = self.gqa_part_ml.ptr;
                        let mut pdo = self.y_buf.ptr;
                        let mut pdp = d_pos_ptr;
                        let mut poff = pos_offset;
                        let mut psp = splits;
                        let mut pb = b as i32;
                        let mut args: [*mut c_void; 10] = [
                            (&mut pq as *mut CUdeviceptr).cast(),
                            (&mut pkc as *mut CUdeviceptr).cast(),
                            (&mut pvc as *mut CUdeviceptr).cast(),
                            (&mut ppo as *mut CUdeviceptr).cast(),
                            (&mut ppml as *mut CUdeviceptr).cast(),
                            (&mut pdo as *mut CUdeviceptr).cast(),
                            (&mut pdp as *mut CUdeviceptr).cast(),
                            (&mut poff as *mut i32).cast(),
                            (&mut psp as *mut i32).cast(),
                            (&mut pb as *mut i32).cast(),
                        ];
                        unsafe {
                            self.launch(
                                self.fns.nope_gqa3_splitkv_u4_f32,
                                (
                                    DORY2_ATTN_KV_HEADS_1423_SSOT as u32,
                                    splits as u32,
                                    b as u32,
                                ),
                                (128, 1, 1),
                                &mut args,
                                stream,
                            )?;
                        }
                    }
                    if splits > 1 {
                        let mut ppo = self.gqa_part_o.ptr;
                        let mut ppml = self.gqa_part_ml.ptr;
                        let mut po = self.y_buf.ptr;
                        let mut psp = splits;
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
                } else if gqa_tier > 0 && b <= DORY2_MAX_VERIFY_B {
                    let splits = DORY2_GQA_MAX_SPLITS_1447_SSOT as i32;
                    let chunk_size = if gqa_tier <= 2 { 512i32 } else { 2048i32 };
                    {
                        let mut pq = self.attn_q_buf.ptr;
                        let mut pkc = self.k_cache[slot].ptr;
                        let mut pvc = self.v_cache[slot].ptr;
                        let mut ppo = self.gqa_part_o.ptr;
                        let mut ppml = self.gqa_part_ml.ptr;
                        let mut pdp = d_pos_ptr;
                        let mut poff = pos_offset;
                        let mut psp = splits;
                        let mut pcs = chunk_size;
                        let mut pb = b as i32;
                        let mut args: [*mut c_void; 10] = [
                            (&mut pq as *mut CUdeviceptr).cast(),
                            (&mut pkc as *mut CUdeviceptr).cast(),
                            (&mut pvc as *mut CUdeviceptr).cast(),
                            (&mut ppo as *mut CUdeviceptr).cast(),
                            (&mut ppml as *mut CUdeviceptr).cast(),
                            (&mut pdp as *mut CUdeviceptr).cast(),
                            (&mut poff as *mut i32).cast(),
                            (&mut psp as *mut i32).cast(),
                            (&mut pcs as *mut i32).cast(),
                            (&mut pb as *mut i32).cast(),
                        ];
                        unsafe {
                            self.launch(
                                if self.evict_first_kv {
                                    self.fns.nope_gqa_splitkv_4w_evict_f32
                                } else {
                                    self.fns.nope_gqa_splitkv_4w_f32
                                },
                                (DORY2_ATTN_HEADS_1423_SSOT as u32, splits as u32, b as u32),
                                (128, 1, 1),
                                &mut args,
                                stream,
                            )?;
                        }
                    }
                    {
                        let mut ppo = self.gqa_part_o.ptr;
                        let mut ppml = self.gqa_part_ml.ptr;
                        let mut po = self.y_buf.ptr;
                        let mut psp = splits;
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
                } else {
                    let mut pq = self.attn_q_buf.ptr;
                    let mut pkc = self.k_cache[slot].ptr;
                    let mut pvc = self.v_cache[slot].ptr;
                    let mut po = self.y_buf.ptr;
                    let mut pdp = d_pos_ptr;
                    let mut poff = pos_offset;
                    let mut pb = b as i32;
                    let mut args: [*mut c_void; 7] = [
                        (&mut pq as *mut CUdeviceptr).cast(),
                        (&mut pkc as *mut CUdeviceptr).cast(),
                        (&mut pvc as *mut CUdeviceptr).cast(),
                        (&mut po as *mut CUdeviceptr).cast(),
                        (&mut pdp as *mut CUdeviceptr).cast(),
                        (&mut poff as *mut i32).cast(),
                        (&mut pb as *mut i32).cast(),
                    ];
                    unsafe {
                        self.launch(
                            self.fns.nope_gqa_attn_4w_f32,
                            (DORY2_ATTN_HEADS_1423_SSOT as u32, b as u32, 1),
                            (128, 1, 1),
                            &mut args,
                            stream,
                        )?;
                    }
                }
                self.run_linear(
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
                let is_rec = layer.block_kind == 1;
                self.run_linear_ex(
                    up_proj,
                    self.u_buf.ptr,
                    self.mlp_mid_buf.ptr,
                    0,
                    b,
                    0,
                    mixer_u_prequantized,
                    false,
                    is_rec,
                )?;
                let down_is_q8 = matches!(down_proj, Dory2Linear::Q8Split { .. }) && !use_lt;
                if use_lt {
                    self.prefill_state.invalidate_x_scratch();
                } else if down_is_q8 {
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
                self.run_linear_ex(
                    down_proj,
                    self.mlp_mid_buf.ptr,
                    x_ptr,
                    out_gate_ptr,
                    b,
                    accum_mode,
                    down_is_q8 || use_lt,
                    use_lt,
                    is_rec,
                )?;
            }
        }
        Ok(())
    }

    /// Run Input Block (`layers 0..13`) from device `tok_ids_ptr` directly into `h_dst_ptr`.
    #[allow(clippy::too_many_arguments)]
    fn run_input_block_dev(
        &self,
        tok_ids_ptr: CUdeviceptr,
        h_dst_ptr: CUdeviceptr,
        b: usize,
        d_pos_ptr: CUdeviceptr,
        pos_offset: i32,
        gqa_tier: u8,
        hist_cfg: Option<(usize, usize)>,
    ) -> Result<(), String> {
        self.run_input_block_dev_ex(
            tok_ids_ptr,
            h_dst_ptr,
            b,
            d_pos_ptr,
            pos_offset,
            gqa_tier,
            hist_cfg,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_input_block_dev_ex(
        &self,
        tok_ids_ptr: CUdeviceptr,
        h_dst_ptr: CUdeviceptr,
        b: usize,
        d_pos_ptr: CUdeviceptr,
        pos_offset: i32,
        gqa_tier: u8,
        hist_cfg: Option<(usize, usize)>,
        use_wy_hist: bool,
    ) -> Result<(), String> {
        let stream = self.ctx.compute_stream;
        match &self.embed {
            Dory2Linear::Q8Split {
                w_i8, w_scale_f16, ..
            } => {
                let mut pw = w_i8.ptr;
                let mut pws = w_scale_f16.ptr;
                let mut pt = tok_ids_ptr;
                let mut po = h_dst_ptr;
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
                let mut pt = tok_ids_ptr;
                let mut po = h_dst_ptr;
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
            self.run_layer(
                &self.layers[l],
                h_dst_ptr,
                b,
                d_pos_ptr,
                pos_offset,
                gqa_tier,
                false,
                0,
                1,
                0,
                hist_cfg,
                false,
                use_wy_hist,
            )?;
        }
        Ok(())
    }

    fn run_input_block(
        &self,
        tokens: &[u32],
        h_dst_ptr: CUdeviceptr,
        start_pos: usize,
        gqa_tier: u8,
        hist_cfg: Option<(usize, usize)>,
    ) -> Result<(), String> {
        self.run_input_block_ex(tokens, h_dst_ptr, start_pos, gqa_tier, hist_cfg, false)
    }

    fn run_input_block_ex(
        &self,
        tokens: &[u32],
        h_dst_ptr: CUdeviceptr,
        start_pos: usize,
        gqa_tier: u8,
        hist_cfg: Option<(usize, usize)>,
        use_wy_hist: bool,
    ) -> Result<(), String> {
        let ids_i32: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        let bytes = unsafe {
            core::slice::from_raw_parts(ids_i32.as_ptr().cast::<u8>(), ids_i32.len() * 4)
        };
        // Ensure prior chunk on non-blocking `compute_stream` has consumed `tok_ids_dev`
        // before legacy-stream HtoD overwrites it (`#1452` multi-chunk stream-ordering fix!).
        self.ctx.sync_compute()?;
        self.tok_ids_dev.copy_from_host_bytes_fenced(bytes)?;
        self.run_input_block_dev_ex(
            self.tok_ids_dev.ptr,
            h_dst_ptr,
            tokens.len(),
            0,
            start_pos as i32,
            gqa_tier,
            hist_cfg,
            use_wy_hist,
        )
    }

    /// Run Recurrent (`14..37`, `num_loops` times) + Output (`38..51`) starting from `h_in_ptr`
    /// with full compute (default, protecting `#1484` sparse LM head and all projection callers).
    #[allow(clippy::too_many_arguments)]
    fn run_recurrent_and_output_dev(
        &self,
        h_in_ptr: CUdeviceptr,
        b: usize,
        d_pos_ptr: CUdeviceptr,
        pos_offset: i32,
        gqa_tier: u8,
        bank_is_draft: bool,
        num_loops: usize,
        hist_cfg: Option<(usize, usize)>,
        project_all_rows: bool,
        project_last_row: bool,
    ) -> Result<(), String> {
        self.run_recurrent_and_output_dev_ex(
            h_in_ptr,
            b,
            d_pos_ptr,
            pos_offset,
            gqa_tier,
            bank_is_draft,
            num_loops,
            hist_cfg,
            project_all_rows,
            project_last_row,
            false,
        )
    }

    /// Issue `#1497`: Explicit `state_only` opt-in for Recurrent + Output (`state_only = true`
    /// stops after Layer-50 GDP state write and skips Layer-51 MLP when Lean guard permits).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_recurrent_and_output_dev_ex(
        &self,
        h_in_ptr: CUdeviceptr,
        b: usize,
        d_pos_ptr: CUdeviceptr,
        pos_offset: i32,
        gqa_tier: u8,
        bank_is_draft: bool,
        num_loops: usize,
        hist_cfg: Option<(usize, usize)>,
        project_all_rows: bool,
        project_last_row: bool,
        state_only: bool,
    ) -> Result<(), String> {
        self.run_recurrent_and_output_dev_wy_1518(
            h_in_ptr,
            b,
            d_pos_ptr,
            pos_offset,
            gqa_tier,
            bank_is_draft,
            num_loops,
            hist_cfg,
            project_all_rows,
            project_last_row,
            state_only,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_recurrent_and_output_dev_wy_1518(
        &self,
        h_in_ptr: CUdeviceptr,
        b: usize,
        d_pos_ptr: CUdeviceptr,
        pos_offset: i32,
        gqa_tier: u8,
        bank_is_draft: bool,
        num_loops: usize,
        hist_cfg: Option<(usize, usize)>,
        project_all_rows: bool,
        project_last_row: bool,
        state_only: bool,
        use_wy_hist: bool,
    ) -> Result<(), String> {
        let stream = self.ctx.compute_stream;
        let rec_start = DORY2_INPUT_LAYERS_1423_SSOT;
        let rec_end = rec_start + DORY2_RECURRENT_LAYERS_1423_SSOT;

        for lk in 0..num_loops {
            let cslot = rec_cond_slot(num_loops, lk);
            let off_d = (cslot * DORY2_D * 4) as u64;

            // Zero-copy Seam Entry: lk == 0 fuses `s0=h_in, x_in=2*h_in, x_buf=2*h_in`!
            if lk == 0 {
                let mut ph = h_in_ptr;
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
                let mut phin = h_in_ptr;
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

            // Recurrent 24 layers
            for l in rec_start..rec_end {
                self.run_layer(
                    &self.layers[l],
                    self.x_buf.ptr,
                    b,
                    d_pos_ptr,
                    pos_offset,
                    gqa_tier,
                    bank_is_draft,
                    lk,
                    num_loops,
                    cslot,
                    hist_cfg,
                    false,
                    use_wy_hist,
                )?;
            }

            // State update logits + Seam Exit into `self.state_s_buf`
            if b >= 16 {
                let mut used_lt_upd = false;
                if b >= 128 {
                    if let Some(ref lt) = self.cublaslt {
                        self.convert_f32_to_bf16_scratch(self.x_in_buf.ptr, b * DORY2_D)?;
                        lt.gemm_bf16_f32(
                            self.seams.state_update_w.ptr,
                            self.x_bf16_scratch.ptr,
                            self.y_buf.ptr,
                            b,
                            DORY2_D,
                            DORY2_D,
                            0.0_f32,
                            self.cublaslt_ws.ptr,
                            stream,
                        )?;
                        used_lt_upd = true;
                    }
                }
                if !used_lt_upd {
                    let mut pw = self.seams.state_update_w.ptr;
                    let mut pbias = self.seams.state_update_b.ptr;
                    let mut px = self.x_in_buf.ptr;
                    let mut pg: CUdeviceptr = 0;
                    let mut po = self.y_buf.ptr;
                    let mut pb = b as i32;
                    let mut pn = DORY2_D as i32;
                    let mut pk = DORY2_D as i32;
                    let mut pam = 0i32;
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
                        self.launch(
                            self.fns.bf16_tc_gemm_f32,
                            ((DORY2_D as u32).div_ceil(64), (b as u32).div_ceil(64), 1),
                            (256, 1, 1),
                            &mut args,
                            stream,
                        )?;
                    }
                }
                let mut ps = self.state_s_buf.ptr;
                let mut pr = self.x_buf.ptr;
                let mut pu = self.y_buf.ptr;
                let mut pubias: CUdeviceptr = if used_lt_upd {
                    self.seams.state_update_b.ptr
                } else {
                    0
                };
                let mut pa = self.seams.state_alpha_sp.ptr;
                let mut pex = self.seams.exit_gate.ptr + off_d;
                let mut pb2 = b as i32;
                let mut pd = DORY2_D as i32;
                let mut args2: [*mut c_void; 8] = [
                    (&mut ps as *mut CUdeviceptr).cast(),
                    (&mut pr as *mut CUdeviceptr).cast(),
                    (&mut pu as *mut CUdeviceptr).cast(),
                    (&mut pubias as *mut CUdeviceptr).cast(),
                    (&mut pa as *mut CUdeviceptr).cast(),
                    (&mut pex as *mut CUdeviceptr).cast(),
                    (&mut pb2 as *mut i32).cast(),
                    (&mut pd as *mut i32).cast(),
                ];
                unsafe {
                    self.launch(
                        self.fns.state_update_exit_f32,
                        ((DORY2_D as u32).div_ceil(256), b as u32, 1),
                        (256, 1, 1),
                        &mut args2,
                        stream,
                    )?;
                }
            } else {
                // Fused `W_upd * x_in + b_upd` + `state_update_exit` (`0` `y_buf` roundtrip, `0-ULP`!)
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
                    self.launch(
                        self.fns.bf16_state_update_exit_f32,
                        ((DORY2_D as u32).div_ceil(8), b as u32, 1),
                        (256, 1, 1),
                        &mut args,
                        stream,
                    )?;
                }
            }
        }

        // Output 14 layers (`cond_slot = num_loops - 1`) with Lean-governed `#1497` state-only stop
        let out_cslot = num_loops - 1;
        let eff_1497 = dory2_state_only_tail_mode_1497_ir(
            state_only,
            project_all_rows,
            project_last_row,
            self.batch_c.tail_is_gdp_mlp_1497,
            false,
            self.batch_c.state_only_tail_mode_1497 as u64,
        );
        for l in rec_end..DORY2_PHYS_LAYERS_1423_SSOT {
            if dory2_state_only_skip_layer51_1497_ir(eff_1497, l as u64) {
                self.batch_c.on_skip_mlp51_1497();
                continue;
            }
            let stop_gdp50 = dory2_state_only_stop_layer50_gdp_1497_ir(eff_1497, l as u64);
            self.run_layer(
                &self.layers[l],
                self.state_s_buf.ptr,
                b,
                d_pos_ptr,
                pos_offset,
                gqa_tier,
                bank_is_draft,
                0,
                num_loops,
                out_cslot,
                hist_cfg,
                stop_gdp50,
                use_wy_hist,
            )?;
        }

        if project_all_rows || project_last_row {
            let (src_ptr, rows) = if project_all_rows {
                (self.state_s_buf.ptr, b)
            } else {
                (self.state_s_buf.ptr + ((b - 1) * DORY2_D * 4) as u64, 1)
            };
            let lm_is_q8 = matches!(self.lm_head, Dory2Linear::Q8Split { .. });
            {
                let mut px = src_ptr;
                let mut pnw = self.output_norm_w.ptr;
                let mut pg: CUdeviceptr = 0;
                let mut pbt: CUdeviceptr = 0;
                let mut po = self.u_buf.ptr;
                let mut pqi = if lm_is_q8 { self.q8_x_i8.ptr } else { 0 };
                let mut pqs = if lm_is_q8 { self.q8_x_scale.ptr } else { 0 };
                let mut pb = rows as i32;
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
                        (rows as u32, 1, 1),
                        (512, 1, 1),
                        &mut args,
                        stream,
                    )?;
                }
            }
            self.run_linear(
                &self.lm_head,
                self.u_buf.ptr,
                self.logits_buf.ptr,
                0,
                rows,
                0,
                lm_is_q8,
            )?;
        }
        Ok(())
    }

    fn launch_argmax_2stage(&self, rows: usize, out_tok_ptr: CUdeviceptr) -> Result<(), String> {
        let stream = self.ctx.compute_stream;
        {
            let mut pl = self.logits_buf.ptr;
            let mut pv = self.argmax_vals.ptr;
            let mut pi = self.argmax_ids.ptr;
            let mut pb = rows as i32;
            let mut pvoc = DORY2_VOCAB as i32;
            let mut args: [*mut c_void; 5] = [
                (&mut pl as *mut CUdeviceptr).cast(),
                (&mut pv as *mut CUdeviceptr).cast(),
                (&mut pi as *mut CUdeviceptr).cast(),
                (&mut pb as *mut i32).cast(),
                (&mut pvoc as *mut i32).cast(),
            ];
            unsafe {
                self.launch(
                    self.fns.argmax_stage1_f32,
                    (128, rows as u32, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )?;
            }
        }
        {
            let mut pv = self.argmax_vals.ptr;
            let mut pi = self.argmax_ids.ptr;
            let mut po = out_tok_ptr;
            let mut pb = rows as i32;
            let mut args: [*mut c_void; 4] = [
                (&mut pv as *mut CUdeviceptr).cast(),
                (&mut pi as *mut CUdeviceptr).cast(),
                (&mut po as *mut CUdeviceptr).cast(),
                (&mut pb as *mut i32).cast(),
            ];
            unsafe {
                self.launch(
                    self.fns.argmax_stage2_f32,
                    (1, rows as u32, 1),
                    (128, 1, 1),
                    &mut args,
                    stream,
                )?;
            }
        }
        Ok(())
    }

    #[inline]
    pub(super) fn h2d_i32_async(&self, dst: CUdeviceptr, val: i32) -> Result<(), String> {
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    dst,
                    (&val as *const i32).cast(),
                    4,
                    self.ctx.compute_stream,
                ),
                "dory2 h2d i32 async",
            )
        }
    }

    /// Built-in `loop_draft` self-speculative streaming decode (`0 B` extra weights, `0-ULP`
    /// Input-14 sharing, `#1440` zero-copy direct history write, single-launch CUDA Graph round!).
    pub fn decode_loop_draft_streaming<F>(
        &mut self,
        first_tok: u32,
        max_new: usize,
        gamma: usize,
        stop_tokens: &[u32],
        cancel: &AtomicBool,
        on_token: F,
    ) -> Result<(Vec<u32>, bool, Dory2SpecStats), String>
    where
        F: FnMut(u32),
    {
        self.decode_loop_draft_streaming_with_options_1473(
            first_tok,
            max_new,
            gamma,
            stop_tokens,
            cancel,
            true,
            None,
            on_token,
        )
    }

    /// Issue `#1605`: Single-token target step that optionally synchronizes `draft_loops`
    /// recurrent/KV state in lockstep (`step_boundary_solo_with_draft_sync_1490`) so a forced
    /// `</think>` injection mid-turn preserves `0-ULP` draft alignment for subsequent speculative
    /// answer generation.
    pub fn forward_token_with_draft_sync_1605(
        &mut self,
        tok: u32,
        sync_draft: bool,
        forbidden_tok: Option<u32>,
    ) -> Result<u32, String> {
        let mut stats = Dory2SpecStats::default();
        if sync_draft
            && dory2_loop_draft_enabled_1423_ir(
                self.num_loops as u64,
                self.draft_loops as u64,
                true,
            )
        {
            let p = self.pos;
            let tier = Self::gqa_tier_for_pos(p);
            self.step_boundary_solo_with_draft_sync_1490(
                tok,
                p,
                tier,
                self.draft_loops,
                forbidden_tok,
                &mut stats,
            )
        } else {
            let mut next = self.forward_token(tok)?;
            self.sanitize_target_row_1473(0, &mut next, forbidden_tok, &mut stats)?;
            Ok(next)
        }
    }

    /// Issue `#1473`: Unified `loop_draft` + `Suffix` streaming decode with explicit `allow_spec`
    /// (`--spec 0` stays Solo) and pre-acceptance `forbidden_tok` exclusion across every verify
    /// row (including the final bonus row) and Solo boundary step (`0` extra VRAM, `0` new graphs).
    #[allow(clippy::too_many_arguments)]
    pub fn decode_loop_draft_streaming_with_options_1473<F>(
        &mut self,
        first_tok: u32,
        max_new: usize,
        gamma: usize,
        stop_tokens: &[u32],
        cancel: &AtomicBool,
        allow_spec: bool,
        forbidden_tok: Option<u32>,
        on_token: F,
    ) -> Result<(Vec<u32>, bool, Dory2SpecStats), String>
    where
        F: FnMut(u32),
    {
        self.decode_loop_draft_streaming_with_filter_1685(
            first_tok,
            max_new,
            gamma,
            stop_tokens,
            cancel,
            allow_spec,
            forbidden_tok,
            None,
            on_token,
        )
    }

    /// Issue `#1685`: `loop_draft` + `Suffix` streaming decode with optional lazy single-row
    /// `ScriptGuard` validator (`0 B` D2H on unhit tokens).
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn decode_loop_draft_streaming_with_filter_1685<F>(
        &mut self,
        first_tok: u32,
        max_new: usize,
        gamma: usize,
        stop_tokens: &[u32],
        cancel: &AtomicBool,
        allow_spec: bool,
        forbidden_tok: Option<u32>,
        mut row_filter: Option<&mut dyn FnMut(&Self, usize, u32) -> Result<u32, String>>,
        mut on_token: F,
    ) -> Result<(Vec<u32>, bool, Dory2SpecStats), String>
    where
        F: FnMut(u32),
    {
        let mut stats = Dory2SpecStats::default();
        let mut out = Vec::with_capacity(max_new.min(4096));
        if max_new == 0 {
            return Ok((out, false, stats));
        }

        let gamma = gamma.clamp(1, DORY2_MAX_VERIFY_B - 1);
        let use_spec = allow_spec
            && dory2_loop_draft_enabled_1423_ir(
                self.num_loops as u64,
                self.draft_loops as u64,
                true,
            );

        let mut cur = first_tok;
        if stop_tokens.contains(&cur) {
            return Ok((out, true, stats));
        }
        out.push(cur);
        on_token(cur);
        stats.total_emitted = 1;

        if !use_spec {
            while out.len() < max_new && !cancel.load(Ordering::Relaxed) {
                cur = self.forward_token(cur)?;
                self.sanitize_target_row_1473(0, &mut cur, forbidden_tok, &mut stats)?;
                if let Some(rf) = row_filter.as_deref_mut() {
                    cur = rf(self, 0, cur)?;
                }
                if stop_tokens.contains(&cur) {
                    return Ok((out, true, stats));
                }
                out.push(cur);
                on_token(cur);
                stats.total_emitted += 1;
            }
            return Ok((out, false, stats));
        }

        let row_bytes = DORY2_D * 4;
        let num_loops = self.num_loops;
        let draft_loops = self.draft_loops;
        let direct_hist = dory2_draft_direct_hist_enabled_1440_ir(draft_loops as u64);
        let use_short_suffix_1519 = dory2_short_suffix_scan_eligible_1519_ir(
            self.batch_c.short_suffix_1519_enabled,
            self.batch_c.spec_width_clamp_mode_1490 as u64,
            self.hybrid_suffix_spec,
            use_spec,
            self.last_prompt_tokens.len() as u64,
            max_new as u64,
        );
        let mut suffix_drafter = if !use_short_suffix_1519
            && self.hybrid_suffix_spec
            && (self.batch_c.spec_width_clamp_mode_1490 == 0
                || dory2_suffix_index_needed_1490_ir(max_new.saturating_sub(out.len()) as u64))
        {
            let t_suf = Instant::now();
            let mut sd = Dory2SuffixDrafter::new(&self.last_prompt_tokens);
            sd.push(cur);
            stats.suffix_cpu_ms += t_suf.elapsed().as_secs_f64() * 1000.0;
            Some(sd)
        } else {
            None
        };
        let mut dyn_gamma = Dory2DynamicGamma::new(gamma, self.dynamic_gamma);
        // Issue `#1478`: deferred full-accept 1-row draft catchup `(catchup_pos, tier, src_row)`
        // fused with next round's step-0 draft (`B=2`) whenever eligible; flushed before any exit!
        let mut pending_catchup_1478: Option<(usize, u8, usize)> = None;

        while out.len() < max_new && !cancel.load(Ordering::Relaxed) {
            let rem = max_new - out.len();
            let pos0 = self.pos;
            let tier0 = Self::gqa_tier_for_pos(pos0);
            let max_g_avail = match self.spec_bcap_for_mode_1490(rem) {
                Some(0) => break,
                Some(1) => {
                    if let Some((cpos, ctier, csrc)) = pending_catchup_1478.take() {
                        self.flush_pending_catchup_1478(draft_loops, cpos, ctier, csrc)?;
                    }
                    let mut next_tok = self.step_boundary_solo_with_draft_sync_1490(
                        cur,
                        pos0,
                        tier0,
                        draft_loops,
                        forbidden_tok,
                        &mut stats,
                    )?;
                    if let Some(rf) = row_filter.as_deref_mut() {
                        next_tok = rf(self, 0, next_tok)?;
                    }
                    if stop_tokens.contains(&next_tok) {
                        return Ok((out, true, stats));
                    }
                    out.push(next_tok);
                    on_token(next_tok);
                    stats.total_emitted += 1;
                    if let Some(sd) = suffix_drafter.as_mut() {
                        sd.push(next_tok);
                    }
                    cur = next_tok;
                    continue;
                }
                Some(bcap) => dory2_spec_draft_cap_1490_ir(bcap as u64) as usize,
                None => {
                    let ctx_rem = self.max_ctx.saturating_sub(pos0 + 2);
                    let m = rem.min(ctx_rem).min(DORY2_MAX_VERIFY_B - 1);
                    if m == 0 {
                        break;
                    }
                    m
                }
            };

            // `#1447` Comment B.3 + `#1490` + `#1519`: clamp Suffix & Loop draft BEFORE proposal (`g <= Bcap - 1`).
            let suffix_cands = if use_short_suffix_1519 {
                if dory2_short_suffix_need_query_1519_ir(max_g_avail as u64) {
                    let t_suf = Instant::now();
                    let cands = Dory2SuffixDrafter::propose_two_slice_reverse_1519(
                        &self.last_prompt_tokens,
                        &out,
                        max_g_avail,
                        max_g_avail,
                    );
                    stats.suffix_cpu_ms += t_suf.elapsed().as_secs_f64() * 1000.0;
                    stats.short_suffix_queries_1519 += 1;
                    cands
                } else {
                    Vec::new()
                }
            } else if let Some(sd) = suffix_drafter.as_ref() {
                let t_suf = Instant::now();
                let cands = sd.propose(max_g_avail, max_g_avail);
                stats.suffix_cpu_ms += t_suf.elapsed().as_secs_f64() * 1000.0;
                cands
            } else {
                Vec::new()
            };
            let used_suffix = suffix_cands.len() >= 2;
            let requested_g = dyn_gamma.current();
            let g_this = if used_suffix {
                suffix_cands.len()
            } else {
                requested_g.min(max_g_avail)
            };
            let b_ver = g_this + 1;
            let tier_end = Self::gqa_tier_for_pos(pos0 + g_this);
            // Issue `#1518`: route `g=7` Suffix verify history into idle `wy_gdp_ws` when proven
            // eligible so Row-6 fork checkpoint in `verify_gdp_hist`/`verify_conv_hist` stays intact!
            let use_wy_hist_1518 = tier0 == tier_end
                && direct_hist
                && dory2_wy_hist_eligible_1518_ir(
                    self.batch_c.wy_hist_1518_enabled,
                    num_loops as u64,
                    draft_loops as u64,
                    used_suffix,
                    g_this as u64,
                    0,
                    self.wy_gdp_ws.byte_len as u64,
                    self.wy_gdp_ws
                        .ptr
                        .is_multiple_of(DORY2_WY_HIST_ALIGN_1518_SSOT as u64),
                );
            self.live_kv.on_kv_write_at(pos0);
            if !use_wy_hist_1518 {
                self.live_kv.on_verify_hist_write(0, g_this);
            } else {
                stats.wy_hist_rounds_1518 += 1;
            }
            self.logits_valid = false;

            // Legacy Mode 0 / Mode 1 tier-cross fallback (Mode 2 is formally proven `tier0 == tier_end`).
            if tier0 != tier_end {
                if let Some((cpos, ctier, csrc)) = pending_catchup_1478.take() {
                    self.flush_pending_catchup_1478(draft_loops, cpos, ctier, csrc)?;
                }
                let mut next_tok = self.step_boundary_solo_with_draft_sync_1490(
                    cur,
                    pos0,
                    tier0,
                    draft_loops,
                    forbidden_tok,
                    &mut stats,
                )?;
                if let Some(rf) = row_filter.as_deref_mut() {
                    next_tok = rf(self, 0, next_tok)?;
                }
                if stop_tokens.contains(&next_tok) {
                    return Ok((out, true, stats));
                }
                out.push(next_tok);
                on_token(next_tok);
                stats.total_emitted += 1;
                if let Some(sd) = suffix_drafter.as_mut() {
                    sd.push(next_tok);
                }
                cur = next_tok;
                continue;
            }
            stats.width_hist[g_this.min(7)] += 1;

            let mut draft_toks = [0u32; DORY2_MAX_VERIFY_B];
            let mut target_toks: Vec<u32>;

            // Issue `#1478`: Check if a deferred full-accept catchup can fuse with this round's
            // step-0 draft (`B=2`); otherwise flush it cleanly before proceeding.
            let fused_1478_src = if let Some((cpos, ctier, csrc)) = pending_catchup_1478 {
                if self.use_cuda_graphs
                    && direct_hist
                    && dory2_fused_catchup_eligible_1478_ir(
                        true,
                        self.batch_c.fused_catchup_enabled,
                        used_suffix,
                        g_this as u64,
                        ctier as u64,
                        tier0 as u64,
                        pos0 as u64,
                        cpos as u64,
                        rem as u64,
                    )
                {
                    pending_catchup_1478 = None;
                    Some(csrc)
                } else {
                    pending_catchup_1478 = None;
                    self.flush_pending_catchup_1478(draft_loops, cpos, ctier, csrc)?;
                    None
                }
            } else {
                None
            };
            let round_was_fused_1478 = fused_1478_src.is_some();

            if let Some(prev_src_row) = fused_1478_src {
                // Fused `#1478` draft history writes rows `[0, g_this + 1)` (`#1496` exact range!)
                self.live_kv.on_verify_hist_write(0, g_this + 1);
                let t_rnd = Instant::now();
                let (d_toks, t_toks) = self.replay_fused_catchup_round_1478(
                    num_loops,
                    draft_loops,
                    g_this,
                    tier0,
                    prev_src_row,
                    cur,
                    pos0,
                )?;
                stats.verify_ms += t_rnd.elapsed().as_secs_f64() * 1000.0;
                draft_toks = d_toks;
                target_toks = t_toks;
            } else if used_suffix {
                // Zero-weight batched Suffix Verify: 1x Input-14(B) + 1x Target(B, K) + 1x DraftSync(B, d=1)
                draft_toks[0] = cur;
                for (i, &t) in suffix_cands.iter().enumerate() {
                    draft_toks[i + 1] = t;
                }
                let mut d_i32 = [0i32; DORY2_MAX_VERIFY_B];
                for i in 0..b_ver {
                    d_i32[i] = draft_toks[i] as i32;
                }
                let d_bytes =
                    unsafe { core::slice::from_raw_parts(d_i32.as_ptr().cast::<u8>(), b_ver * 4) };
                if self.use_cuda_graphs && direct_hist {
                    let skey = (
                        num_loops,
                        draft_loops,
                        self.kv_mode,
                        g_this,
                        tier0,
                        use_wy_hist_1518,
                    );
                    if !self.suffix_verify_graphs.contains_key(&skey) {
                        self.ctx.sync_compute()?;
                        let graph = CapturedGraphExec::capture(&self.ctx, |_stream| {
                            self.run_input_block_dev_ex(
                                self.draft_toks_dev.ptr,
                                self.draft_h_in_buf.ptr,
                                b_ver,
                                self.d_pos_dev.ptr,
                                0,
                                tier0,
                                Some((0, g_this)),
                                use_wy_hist_1518,
                            )?;
                            self.run_recurrent_and_output_dev_wy_1518(
                                self.draft_h_in_buf.ptr,
                                b_ver,
                                self.d_pos_dev.ptr,
                                0,
                                tier0,
                                false,
                                num_loops,
                                Some((0, g_this)),
                                true,
                                false,
                                false,
                                use_wy_hist_1518,
                            )?;
                            self.launch_argmax_2stage(b_ver, self.target_toks_dev.ptr)?;
                            self.run_recurrent_and_output_dev_wy_1518(
                                self.draft_h_in_buf.ptr,
                                b_ver,
                                self.d_pos_dev.ptr,
                                0,
                                tier0,
                                true,
                                draft_loops,
                                Some((0, g_this)),
                                false,
                                false,
                                true,
                                use_wy_hist_1518,
                            )
                        })?;
                        self.suffix_verify_graphs.insert(skey, graph);
                    }
                    let t_rnd = Instant::now();
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                self.draft_toks_dev.ptr,
                                d_bytes.as_ptr().cast(),
                                d_bytes.len(),
                                self.ctx.compute_stream,
                            ),
                            "h2d suffix draft_toks",
                        )?;
                    }
                    self.h2d_i32_async(self.d_pos_dev.ptr, pos0 as i32)?;
                    self.suffix_verify_graphs.get(&skey).unwrap().replay()?;
                    self.ctx.sync_compute()?;
                    stats.verify_ms += t_rnd.elapsed().as_secs_f64() * 1000.0;

                    let mut t_i32 = [0i32; DORY2_MAX_VERIFY_B];
                    let t_bytes = unsafe {
                        core::slice::from_raw_parts_mut(t_i32.as_mut_ptr().cast::<u8>(), b_ver * 4)
                    };
                    self.target_toks_dev.copy_to_host_bytes(t_bytes)?;
                    target_toks = t_i32[..b_ver].iter().map(|&x| x as u32).collect();
                } else {
                    let t_rnd = Instant::now();
                    self.run_input_block_ex(
                        &draft_toks[..b_ver],
                        self.draft_h_in_buf.ptr,
                        pos0,
                        tier0,
                        Some((0, g_this)),
                        use_wy_hist_1518,
                    )?;
                    self.run_recurrent_and_output_dev_wy_1518(
                        self.draft_h_in_buf.ptr,
                        b_ver,
                        0,
                        pos0 as i32,
                        tier0,
                        false,
                        num_loops,
                        Some((0, g_this)),
                        true,
                        false,
                        false,
                        use_wy_hist_1518,
                    )?;
                    target_toks = self.argmax_logits_rows(b_ver)?;
                    self.run_recurrent_and_output_dev_wy_1518(
                        self.draft_h_in_buf.ptr,
                        b_ver,
                        0,
                        pos0 as i32,
                        tier0,
                        true,
                        draft_loops,
                        Some((0, g_this)),
                        false,
                        false,
                        true,
                        use_wy_hist_1518,
                    )?;
                    stats.verify_ms += t_rnd.elapsed().as_secs_f64() * 1000.0;
                }
            } else if self.use_cuda_graphs && direct_hist {
                // Full-round single CUDA Graph: Draft(0..g) + Input14(g) + TargetVerify(g+1) + Argmax!
                let key = (num_loops, draft_loops, self.kv_mode, g_this, tier0);
                if !self.spec_round_graphs.contains_key(&key) {
                    self.ctx.sync_compute()?;
                    let graph = CapturedGraphExec::capture(&self.ctx, |_stream| {
                        for step in 0..g_this {
                            let h_dst = self.draft_h_in_buf.ptr + (step * row_bytes) as u64;
                            self.run_input_block_dev(
                                self.draft_toks_dev.ptr + (step * 4) as u64,
                                h_dst,
                                1,
                                self.d_pos_dev.ptr,
                                step as i32,
                                tier0,
                                Some((step, 1)),
                            )?;
                            self.run_recurrent_and_output_dev(
                                h_dst,
                                1,
                                self.d_pos_dev.ptr,
                                step as i32,
                                tier0,
                                true,
                                draft_loops,
                                Some((step, 1)),
                                false,
                                true,
                            )?;
                            self.launch_argmax_2stage(
                                1,
                                self.draft_toks_dev.ptr + ((step + 1) * 4) as u64,
                            )?;
                        }
                        // Last Input-14 row `g_this` (no history needed!)
                        let h_last = self.draft_h_in_buf.ptr + (g_this * row_bytes) as u64;
                        self.run_input_block_dev(
                            self.draft_toks_dev.ptr + (g_this * 4) as u64,
                            h_last,
                            1,
                            self.d_pos_dev.ptr,
                            g_this as i32,
                            tier0,
                            None,
                        )?;
                        // Target verify writes only `g_this` history rows (`0..g_this-1`, `#1440` Opt C!)
                        self.run_recurrent_and_output_dev(
                            self.draft_h_in_buf.ptr,
                            b_ver,
                            self.d_pos_dev.ptr,
                            0,
                            tier0,
                            false,
                            num_loops,
                            Some((0, g_this)),
                            true,
                            false,
                        )?;
                        self.launch_argmax_2stage(b_ver, self.target_toks_dev.ptr)
                    })?;
                    self.spec_round_graphs.insert(key, graph);
                }

                let t_rnd = Instant::now();
                self.h2d_i32_async(self.draft_toks_dev.ptr, cur as i32)?;
                self.h2d_i32_async(self.d_pos_dev.ptr, pos0 as i32)?;
                self.spec_round_graphs.get(&key).unwrap().replay()?;
                self.ctx.sync_compute()?;
                let rnd_ms = t_rnd.elapsed().as_secs_f64() * 1000.0;
                stats.verify_ms += rnd_ms;

                let mut d_i32 = [0i32; DORY2_MAX_VERIFY_B];
                let mut t_i32 = [0i32; DORY2_MAX_VERIFY_B];
                let d_bytes = unsafe {
                    core::slice::from_raw_parts_mut(d_i32.as_mut_ptr().cast::<u8>(), b_ver * 4)
                };
                let t_bytes = unsafe {
                    core::slice::from_raw_parts_mut(t_i32.as_mut_ptr().cast::<u8>(), b_ver * 4)
                };
                self.draft_toks_dev.copy_to_host_bytes(d_bytes)?;
                self.target_toks_dev.copy_to_host_bytes(t_bytes)?;
                for i in 0..b_ver {
                    draft_toks[i] = d_i32[i] as u32;
                }
                target_toks = t_i32[..b_ver].iter().map(|&x| x as u32).collect();
            } else {
                // Eager path with `#1440` zero-copy direct history writes
                let t_d0 = Instant::now();
                draft_toks[0] = cur;
                for step in 0..g_this {
                    let h_dst = self.draft_h_in_buf.ptr + (step * row_bytes) as u64;
                    self.run_input_block(
                        &[draft_toks[step]],
                        h_dst,
                        pos0 + step,
                        tier0,
                        if direct_hist { Some((step, 1)) } else { None },
                    )?;
                    if !direct_hist {
                        let ts = Instant::now();
                        for s in 0..6 {
                            self.save_slot_step(s, step)?;
                        }
                        stats.save_hist_ms += ts.elapsed().as_secs_f64() * 1000.0;
                    }
                    self.run_recurrent_and_output_dev(
                        h_dst,
                        1,
                        0,
                        (pos0 + step) as i32,
                        tier0,
                        true,
                        draft_loops,
                        if direct_hist { Some((step, 1)) } else { None },
                        false,
                        true,
                    )?;
                    if !direct_hist {
                        let ts = Instant::now();
                        for s in 56..DORY2_TOTAL_GDP_SLOTS_1423_SSOT {
                            self.save_slot_step(s, step)?;
                        }
                        stats.save_hist_ms += ts.elapsed().as_secs_f64() * 1000.0;
                    }
                    draft_toks[step + 1] = self.argmax_logits_rows(1)?[0];
                }
                let h_last = self.draft_h_in_buf.ptr + (g_this * row_bytes) as u64;
                self.run_input_block(&[draft_toks[g_this]], h_last, pos0 + g_this, tier0, None)?;
                stats.draft_ms += t_d0.elapsed().as_secs_f64() * 1000.0;

                let t_v0 = Instant::now();
                self.run_recurrent_and_output_dev(
                    self.draft_h_in_buf.ptr,
                    b_ver,
                    0,
                    pos0 as i32,
                    tier0,
                    false,
                    num_loops,
                    Some((0, g_this)),
                    true,
                    false,
                )?;
                target_toks = self.argmax_logits_rows(b_ver)?;
                stats.verify_ms += t_v0.elapsed().as_secs_f64() * 1000.0;
            }

            // Issue `#1473`: Lazily exclude `forbidden_tok` from each target row (including the
            // final bonus row when all `g_this` drafts accept!) BEFORE acceptance comparison so
            // rejected post-mismatch rows never incur D2H and forbidden IDs are never accepted.
            let mut accepted_drafts = 0usize;
            loop {
                self.sanitize_target_row_1473(
                    accepted_drafts,
                    &mut target_toks[accepted_drafts],
                    forbidden_tok,
                    &mut stats,
                )?;
                if let Some(rf) = row_filter.as_deref_mut() {
                    target_toks[accepted_drafts] =
                        rf(self, accepted_drafts, target_toks[accepted_drafts])?;
                }
                if accepted_drafts < g_this
                    && !stop_tokens.contains(&target_toks[accepted_drafts])
                    && target_toks[accepted_drafts] == draft_toks[accepted_drafts + 1]
                {
                    accepted_drafts += 1;
                } else {
                    break;
                }
            }
            let mut emit_count = (accepted_drafts + 1).min(rem);
            for (idx, &tok) in target_toks[..emit_count].iter().enumerate() {
                if stop_tokens.contains(&tok) {
                    emit_count = idx + 1;
                    break;
                }
            }
            stats.verify_rounds += 1;
            stats.total_drafted += g_this;
            stats.total_accepted += accepted_drafts;
            stats.gamma_sum += g_this;
            stats.accept_hist[accepted_drafts.min(7)] += 1;
            if used_suffix {
                stats.suffix_rounds += 1;
                stats.suffix_accepted += accepted_drafts;
            } else if self.batch_c.spec_width_clamp_mode_1490 == 0
                || dory2_dyn_gamma_can_observe_1490_ir(
                    requested_g as u64,
                    g_this as u64,
                    accepted_drafts as u64,
                )
            {
                dyn_gamma.observe(accepted_drafts);
            }

            // Phase 3: O(1) State Rollback or 1-Token Draft Catchup (Suffix full-accept needs NEITHER!)
            let t_r0 = Instant::now();
            let last_step = emit_count - 1;
            let hit_stop_this_round = target_toks[..emit_count]
                .iter()
                .any(|t| stop_tokens.contains(t));
            let rem_after_round = rem.saturating_sub(emit_count);
            if emit_count < b_ver {
                stats.rollback_count += 1;
                if round_was_fused_1478 {
                    let draft_step =
                        dory2_fused_draft_rollback_row_1478_ir(emit_count as u64, true) as usize;
                    self.replay_split_rollback_1478(num_loops, last_step, draft_step)?;
                } else if self.use_cuda_graphs {
                    let rkey = (num_loops, last_step, use_wy_hist_1518);
                    if !self.rollback_graphs.contains_key(&rkey) {
                        self.ctx.sync_compute()?;
                        let g = CapturedGraphExec::capture(&self.ctx, |_stream| {
                            self.restore_all_active_slots_ex(num_loops, last_step, use_wy_hist_1518)
                        })?;
                        self.rollback_graphs.insert(rkey, g);
                    }
                    self.rollback_graphs.get(&rkey).unwrap().replay()?;
                } else {
                    self.restore_all_active_slots_ex(num_loops, last_step, use_wy_hist_1518)?;
                }
            } else if !used_suffix {
                stats.catchup_count += 1;
                let src_row = if round_was_fused_1478 {
                    g_this + 1
                } else {
                    g_this
                };
                if self.batch_c.fused_catchup_enabled
                    && self.use_cuda_graphs
                    && direct_hist
                    && g_this == 4
                    && !hit_stop_this_round
                    && rem_after_round >= 2
                {
                    // Defer 1-row draft catchup to fuse with next round's step-0 draft (`B=2`)!
                    pending_catchup_1478 = Some((pos0 + g_this, tier0, src_row));
                } else {
                    self.flush_pending_catchup_1478(draft_loops, pos0 + g_this, tier0, src_row)?;
                }
            }
            self.pos = dory2_rollback_pos_1423_ir(pos0 as u64, emit_count as u64) as usize;
            stats.rollback_ms += t_r0.elapsed().as_secs_f64() * 1000.0;

            for &tok in &target_toks[..emit_count] {
                if stop_tokens.contains(&tok) {
                    if let Some((cpos, ctier, csrc)) = pending_catchup_1478.take() {
                        self.flush_pending_catchup_1478(draft_loops, cpos, ctier, csrc)?;
                    }
                    if let Some(sd) = suffix_drafter.take() {
                        let t_drop = Instant::now();
                        drop(sd);
                        stats.suffix_cpu_ms += t_drop.elapsed().as_secs_f64() * 1000.0;
                    }
                    return Ok((out, true, stats));
                }
                out.push(tok);
                on_token(tok);
                stats.total_emitted += 1;
                if let Some(sd) = suffix_drafter.as_mut() {
                    let t_suf = Instant::now();
                    sd.push(tok);
                    stats.suffix_cpu_ms += t_suf.elapsed().as_secs_f64() * 1000.0;
                }
                cur = tok;
                if out.len() >= max_new {
                    if let Some((cpos, ctier, csrc)) = pending_catchup_1478.take() {
                        self.flush_pending_catchup_1478(draft_loops, cpos, ctier, csrc)?;
                    }
                    if let Some(sd) = suffix_drafter.take() {
                        let t_drop = Instant::now();
                        drop(sd);
                        stats.suffix_cpu_ms += t_drop.elapsed().as_secs_f64() * 1000.0;
                    }
                    return Ok((out, false, stats));
                }
            }
        }
        if let Some((cpos, ctier, csrc)) = pending_catchup_1478.take() {
            self.flush_pending_catchup_1478(draft_loops, cpos, ctier, csrc)?;
        }
        if let Some(sd) = suffix_drafter.take() {
            let t_drop = Instant::now();
            drop(sd);
            stats.suffix_cpu_ms += t_drop.elapsed().as_secs_f64() * 1000.0;
        }
        Ok((out, false, stats))
    }
}
