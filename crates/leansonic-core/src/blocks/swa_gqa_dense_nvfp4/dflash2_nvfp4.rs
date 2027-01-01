//! `Muse-Glimmer-1.5-30B-NVFP4-assistant` DFlash-2 Drafter (`W4A16_NVFP4`, 5L, `block_size = 16`).

use core::ffi::c_void;
use std::ffi::CString;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use crate::blocks::spec::dflash2::{mg_df2_graph_env_enabled, DFlash2GraphRunner};
use crate::cuda_ffi::{
    check_cu, compile_cuda_to_ptx_nvrtc, CUdeviceptr, CUfunction, CUmodule, CUstream,
    CudaContextHandle, DeviceBuf,
};
use crate::generated_low_ir::{
    mg_batch_max_slots_1236_ir, mg_df2_bf16_splitk_v370_ir, mg_df2_bf16_use_splitk_v370_ir,
    mg_df2_bidir_alloc_rows_v370_ir, mg_df2_bidir_splits_v370_ir,
    mg_df2_can_use_fused_kv5l_1256_ir, mg_df2_max_draft_rows_v370_ir,
    mg_df2_prefill_skip_end_1236_ir, mg_df2_tap_commit_chunk_1662_ir,
    mg_df2_tap_gather_rows_v370_ir, mg_df2_valid_slot_count_v370_ir, mg_is_single_row_1236_ir,
    mg_non_empty_1236_ir, mg_slot_in_bounds_1236_ir,
};
use crate::generated_spec::{
    MG_DF2_BATCH_LOGITS_CAP_SSOT, MG_DF2_BF16_PART_CAP_SSOT, MG_DF2_BLOCK_SSOT, MG_DF2_CHUNKS_SSOT,
    MG_DF2_DYN_DIM_SSOT, MG_DF2_HEADS_SSOT, MG_DF2_HEAD_DIM_SSOT, MG_DF2_KV_DIM_SSOT,
    MG_DF2_KV_HEADS_SSOT, MG_DF2_LAYERS_SSOT, MG_DF2_MASK_TOK_SSOT, MG_DF2_N_DRAFT_SSOT,
    MG_DF2_Q_DIM_SSOT, MG_DF2_RANK_SSOT, MG_DF2_SWA_RING_SSOT, MG_DF2_TARGET_LAYERS_SSOT,
    MG_WIDE_VERIFY_MAX_B_1311_SSOT,
};
use crate::safetensors::ShardedSafeTensors;

use super::{GpuOrMappedBuf, Nvfp4WeightGpu, MG_D, MG_INTER, MG_VOCAB};

pub const DF2_LAYERS: usize = MG_DF2_LAYERS_SSOT;
pub const DF2_HEADS: usize = MG_DF2_HEADS_SSOT;
pub const DF2_KV_HEADS: usize = MG_DF2_KV_HEADS_SSOT;
pub const DF2_HEAD_DIM: usize = MG_DF2_HEAD_DIM_SSOT;
pub const DF2_Q_DIM: usize = MG_DF2_Q_DIM_SSOT; // 4096
pub const DF2_KV_DIM: usize = MG_DF2_KV_DIM_SSOT; // 1024
pub const DF2_BLOCK: usize = MG_DF2_BLOCK_SSOT;
pub const DF2_N_DRAFT: usize = MG_DF2_N_DRAFT_SSOT;
pub const DF2_MASK_TOK: u32 = MG_DF2_MASK_TOK_SSOT;
pub const DF2_SWA_RING: usize = MG_DF2_SWA_RING_SSOT;
pub const DF2_DYN_DIM: usize = MG_DF2_DYN_DIM_SSOT;
pub const DF2_RANK: usize = MG_DF2_RANK_SSOT;
pub const DF2_CHUNKS: usize = MG_DF2_CHUNKS_SSOT;
pub const DF2_TARGET_LAYERS: [usize; DF2_LAYERS] = MG_DF2_TARGET_LAYERS_SSOT;

/// Finds the sibling `*-assistant` directory for a Muse-Glimmer 1.5 model directory.
pub fn find_muse_glimmer_assistant_dir(target_dir: &Path) -> Option<PathBuf> {
    if let Ok(env_dir) = std::env::var("LEANSONIC_DFLASH2_DIR") {
        let p = PathBuf::from(env_dir);
        if p.join("model.safetensors").exists() {
            return Some(p);
        }
    }
    let name = target_dir.file_name()?.to_str()?;
    let sib = target_dir.with_file_name(format!("{name}-assistant"));
    if sib.join("model.safetensors").exists() {
        return Some(sib);
    }
    if let Some(parent) = target_dir.parent() {
        for cand in [
            parent.join("muse-glimmer-1.5-30b-nvfp4-assistant"),
            parent.join("Muse-Glimmer-1.5-30B-NVFP4-assistant"),
            parent
                .join("canonical")
                .join("muse-glimmer-1.5-30b-nvfp4-assistant"),
            parent
                .join("canonical")
                .join("Muse-Glimmer-1.5-30B-NVFP4-assistant"),
        ] {
            if cand.join("model.safetensors").exists() {
                return Some(cand);
            }
        }
    }
    None
}

struct Df2LayerWeightsGpu {
    input_ln: DeviceBuf,
    post_attn_ln: DeviceBuf,
    attn_conv_base: DeviceBuf, // BF16 [2, 2, 6656]
    attn_conv_proj: DeviceBuf, // BF16 [1664, 6656]
    mlp_conv_base: DeviceBuf,  // BF16 [2, 2, 6656]
    mlp_conv_proj: DeviceBuf,  // BF16 [1664, 6656]
    q_norm: DeviceBuf,         // BF16 [128]
    k_norm: DeviceBuf,         // BF16 [128]
    q_proj: Nvfp4WeightGpu,
    k_proj: Nvfp4WeightGpu,
    v_proj: Nvfp4WeightGpu,
    o_proj: Nvfp4WeightGpu,
    mlp_gate: Nvfp4WeightGpu,
    mlp_up: Nvfp4WeightGpu,
    mlp_down: Nvfp4WeightGpu,
}

impl Df2LayerWeightsGpu {
    fn load(
        ctx: &Arc<CudaContextHandle>,
        st: &ShardedSafeTensors,
        l: usize,
        make_swiz: bool,
        unified_swiz: bool,
    ) -> Result<Self, String> {
        let p = format!("layers.{l}");
        let load_bf16 = |name: &str| -> Result<DeviceBuf, String> {
            let tv = st
                .get(name)
                .ok_or_else(|| format!("missing assistant tensor {name}"))?;
            DeviceBuf::from_host_bytes(ctx, tv.data)
        };
        Ok(Self {
            input_ln: load_bf16(&format!("{p}.input_layernorm.weight"))?,
            post_attn_ln: load_bf16(&format!("{p}.post_attention_layernorm.weight"))?,
            attn_conv_base: load_bf16(&format!("{p}.attention_conv.base_kernel"))?,
            attn_conv_proj: load_bf16(&format!("{p}.attention_conv.kernel_projection.weight"))?,
            mlp_conv_base: load_bf16(&format!("{p}.mlp_conv.base_kernel"))?,
            mlp_conv_proj: load_bf16(&format!("{p}.mlp_conv.kernel_projection.weight"))?,
            q_norm: load_bf16(&format!("{p}.self_attn.q_norm.weight"))?,
            k_norm: load_bf16(&format!("{p}.self_attn.k_norm.weight"))?,
            q_proj: Nvfp4WeightGpu::load_with_swiz(
                ctx,
                st,
                &format!("{p}.self_attn.q_proj"),
                make_swiz,
            )?,
            // `k_proj` / `v_proj` (`M = 1024`) never dispatch to cuBLASLt; skip unused `scale_swiz` (-12.5 MiB).
            k_proj: Nvfp4WeightGpu::load_with_swiz(
                ctx,
                st,
                &format!("{p}.self_attn.k_proj"),
                false,
            )?,
            v_proj: Nvfp4WeightGpu::load_with_swiz(
                ctx,
                st,
                &format!("{p}.self_attn.v_proj"),
                false,
            )?,
            o_proj: Nvfp4WeightGpu::load_with_swiz_unified(
                ctx,
                st,
                &format!("{p}.self_attn.o_proj"),
                make_swiz,
                unified_swiz,
            )?,
            mlp_gate: Nvfp4WeightGpu::load_with_swiz_unified(
                ctx,
                st,
                &format!("{p}.mlp.gate_proj"),
                make_swiz,
                unified_swiz,
            )?,
            mlp_up: Nvfp4WeightGpu::load_with_swiz_unified(
                ctx,
                st,
                &format!("{p}.mlp.up_proj"),
                make_swiz,
                unified_swiz,
            )?,
            mlp_down: Nvfp4WeightGpu::load_with_swiz_unified(
                ctx,
                st,
                &format!("{p}.mlp.down_proj"),
                make_swiz,
                unified_swiz,
            )?,
        })
    }

    fn vram_bytes(&self) -> usize {
        self.input_ln.byte_len
            + self.post_attn_ln.byte_len
            + self.attn_conv_base.byte_len
            + self.attn_conv_proj.byte_len
            + self.mlp_conv_base.byte_len
            + self.mlp_conv_proj.byte_len
            + self.q_norm.byte_len
            + self.k_norm.byte_len
            + self.q_proj.vram_bytes()
            + self.k_proj.vram_bytes()
            + self.v_proj.vram_bytes()
            + self.o_proj.vram_bytes()
            + self.mlp_gate.vram_bytes()
            + self.mlp_up.vram_bytes()
            + self.mlp_down.vram_bytes()
    }
}

pub(crate) struct Df2KernelFns {
    _module: CUmodule,
    pub tap_capture_f16: CUfunction,
    pub block_embed_raw: CUfunction,
    pub rmsnorm: CUfunction,
    pub final_norm_pack: CUfunction,
    pub gather_taps_f16: CUfunction,
    pub bf16_gemm_b4: CUfunction,
    pub bf16_gemm_splitk: CUfunction,
    pub bf16_gemm_reduce: CUfunction,
    pub conv2_pre_f16: CUfunction,
    pub conv2_post_res: CUfunction,
    pub ctx_kv_commit: CUfunction,
    pub ctx_kv_commit_5l: CUfunction,
    pub block_qk_prep: CUfunction,
    #[allow(dead_code)]
    pub bidir_attn_f16: CUfunction,
    pub bidir_attn_tc: CUfunction,
    pub bidir_attn_merge: CUfunction,
    pub top16_part: CUfunction,
    pub top16_merge: CUfunction,
    pub select: CUfunction,
    #[allow(dead_code)]
    pub argmax_batch: CUfunction,
}

impl Df2KernelFns {
    fn compile(ctx: &Arc<CudaContextHandle>, cuda_src: &str) -> Result<Self, String> {
        let img = compile_cuda_to_ptx_nvrtc(cuda_src, "compute_120")?;
        let mut module: CUmodule = core::ptr::null_mut();
        unsafe {
            check_cu(
                (ctx.api.cuModuleLoadData)(&mut module, img.as_ptr().cast()),
                "cuModuleLoadData(muse_glimmer_dflash2_sm120)",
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
            tap_capture_f16: get_fn("mg_df2_tap_capture_f16")?,
            block_embed_raw: get_fn("mg_df2_block_embed_raw_nvfp4")?,
            rmsnorm: get_fn("mg_df2_rmsnorm")?,
            final_norm_pack: get_fn("mg_df2_final_norm_pack")?,
            gather_taps_f16: get_fn("mg_df2_gather_taps_f16")?,
            bf16_gemm_b4: get_fn("mg_df2_bf16_gemm_b4")?,
            bf16_gemm_splitk: get_fn("mg_df2_bf16_gemm_splitk")?,
            bf16_gemm_reduce: get_fn("mg_df2_bf16_gemm_reduce")?,
            conv2_pre_f16: get_fn("mg_df2_conv2_pre_f16")?,
            conv2_post_res: get_fn("mg_df2_conv2_post_res")?,
            ctx_kv_commit: get_fn("mg_df2_ctx_kv_commit")?,
            ctx_kv_commit_5l: get_fn("mg_df2_ctx_kv_commit_5l")?,
            block_qk_prep: get_fn("mg_df2_block_qk_prep")?,
            bidir_attn_f16: get_fn("mg_df2_bidir_attn_f16")?,
            bidir_attn_tc: get_fn("mg_df2_bidir_attn_tc")?,
            bidir_attn_merge: get_fn("mg_df2_bidir_attn_merge")?,
            top16_part: get_fn("mg_df2_top16_part")?,
            top16_merge: get_fn("mg_df2_top16_merge")?,
            select: get_fn("mg_df2_select")?,
            argmax_batch: get_fn("mg_df2_argmax_batch")?,
        })
    }
}

pub(crate) struct MuseGlimmerDflash2Gpu {
    pub fns: Df2KernelFns,
    fc: Nvfp4WeightGpu,
    hidden_norm: DeviceBuf,
    norm: DeviceBuf,
    hidden_proj: DeviceBuf,        // BF16 [256, 6656]
    pred_codebook: GpuOrMappedBuf, // BF16 [202048, 256] (VRAM or Host-Mapped #1293, -98.7 MiB)
    succ_codebook: GpuOrMappedBuf, // BF16 [202048, 256] (VRAM or Host-Mapped #1293, -98.7 MiB)
    layers: Vec<Df2LayerWeightsGpu>,
    // 5-layer SWA KV cache [5, 2112, 8, 128] BF16
    kv_k: Vec<DeviceBuf>,
    kv_v: Vec<DeviceBuf>,
    // Scratch buffers
    pub tap_f16: DeviceBuf,         // [MG_MAX_CHUNK, 5 * 6656] FP16
    ctx_f32: DeviceBuf,             // [MG_MAX_CHUNK, 6656] F32
    ctx_f16: DeviceBuf,             // [MG_MAX_CHUNK, 6656] FP16
    ctx_k_tmp: DeviceBuf,           // [MG_MAX_CHUNK, 1024] F32
    ctx_v_tmp: DeviceBuf,           // [MG_MAX_CHUNK, 1024] F32
    df_h: DeviceBuf,                // [16, 6656] F32
    df_z: DeviceBuf,                // [16, 6656] F32
    df_a_f16: DeviceBuf,            // [16, 6656] FP16
    df_dyn: DeviceBuf,              // [16, 1664] F32
    df_q: DeviceBuf,                // [16, 4096] F32
    df_k: DeviceBuf,                // [16, 1024] F32
    df_v: DeviceBuf,                // [16, 1024] F32
    df_attn_f16: DeviceBuf,         // [16, 4096] FP16
    df_bidir_part_o: DeviceBuf,     // [8, 16, 32, 128] F32 (Split-KV TC scratch)
    df_bidir_part_m: DeviceBuf,     // [8, 16, 32] F32
    df_bidir_part_l: DeviceBuf,     // [8, 16, 32] F32
    df_bf16_part: DeviceBuf,        // [13, 16, 1664] F32 (Split-K BF16 GEMM scratch)
    df_branch: DeviceBuf,           // [16, 6656] F32
    df_mlp_mid_f16: DeviceBuf,      // [16, 19968] FP16
    df_g: DeviceBuf,                // [15, 256] F32
    pub verify_logits: DeviceBuf, // [16, 202048] F32 (shared for draft 15-row logits & target 16-row verify)
    top16_part_buf: DeviceBuf,    // [15, 40, 32] F32
    cand_buf: DeviceBuf,          // [15, 32] I32
    pub draft_ids_buf: DeviceBuf, // [16] I32
    pub draft_probs_buf: DeviceBuf, // [15] F32 top-16 softmax draft probs (#1260)
    pub target_ids_buf: DeviceBuf, // [16] I32
    // Batched multi-slot DFlash-2 scratch (`C = 1..16`)
    tap_gather_f16: DeviceBuf,      // [64, 5 * 6656] FP16
    batch_anchors_buf: DeviceBuf,   // [16] I32
    batch_slot_ids_buf: DeviceBuf,  // [16] I32
    batch_ctx_lens_buf: DeviceBuf,  // [16] I32
    commit_src_rows_buf: DeviceBuf, // [64] I32
    commit_slots_buf: DeviceBuf,    // [64] I32
    commit_pos_buf: DeviceBuf,      // [64] I32
    pub tree_meta_buf: DeviceBuf,   // [64] U32 `(anc_mask << 16) | depth` (#1740)
    pub tree_parent_buf: DeviceBuf, // [64] I32 `parent_idx` (#1740)
    pub ctx_len: usize,
    /// Issue `#1548`: Monotonic exclusive write high-water mark for slot-0 DFlash-2 SWA KV ring
    /// (updated ONLY on actual KV commits; never lowered by `set_ctx_len_slot0` or `rollback_slot`).
    written_high_water_slot0: usize,
    max_slots: usize,
    kv_slot_bytes: usize,
    slot_ctx_len: Vec<usize>,
    kv5l_w_u8: DeviceBuf,
    kv5l_w_sc: DeviceBuf,
    kv5l_w_sc2: DeviceBuf,
    kv5l_knorm: DeviceBuf,
    kv5l_kcache: DeviceBuf,
    kv5l_vcache: DeviceBuf,
    /// Issue `#1529` Milestone A: Reusable CUDA Graph pool for single-slot DFlash-2 draft
    /// (`key = use_fused_qkv`, `+0 B` extra VRAM via `batch_{anchors,slot_ids,ctx_lens}_buf`).
    draft_graph: Option<DFlash2GraphRunner<bool>>,
}

impl MuseGlimmerDflash2Gpu {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        ctx: &Arc<CudaContextHandle>,
        dir: &Path,
        chunk_cap: usize,
        max_slots: usize,
        make_swiz: bool,
        unified_swiz: bool,
        host_mapped_codebooks: bool,
        cuda_src: &str,
    ) -> Result<Self, String> {
        let t0 = Instant::now();
        let fns = Df2KernelFns::compile(ctx, cuda_src)?;
        let st = ShardedSafeTensors::open_dir(dir)
            .map_err(|e| format!("open assistant safetensors: {e}"))?;
        let load_bf16 = |name: &str| -> Result<DeviceBuf, String> {
            let tv = st
                .get(name)
                .ok_or_else(|| format!("missing assistant tensor {name}"))?;
            DeviceBuf::from_host_bytes(ctx, tv.data)
        };
        let load_bf16_auto = |name: &str, mapped: bool| -> Result<GpuOrMappedBuf, String> {
            let tv = st
                .get(name)
                .ok_or_else(|| format!("missing assistant tensor {name}"))?;
            GpuOrMappedBuf::from_host_bytes_auto(ctx, tv.data, mapped)
        };
        let fc = Nvfp4WeightGpu::load_with_swiz_unified(ctx, &st, "fc", make_swiz, unified_swiz)?;
        let hidden_norm = load_bf16("hidden_norm.weight")?;
        let norm = load_bf16("norm.weight")?;
        let hidden_proj = load_bf16("candidate_selector.hidden_projection.weight")?;
        let pred_codebook = load_bf16_auto(
            "candidate_selector.predecessor_codebook",
            host_mapped_codebooks,
        )?;
        let succ_codebook = load_bf16_auto(
            "candidate_selector.successor_codebook",
            host_mapped_codebooks,
        )?;

        let mut layers = Vec::with_capacity(DF2_LAYERS);
        for l in 0..DF2_LAYERS {
            layers.push(Df2LayerWeightsGpu::load(
                ctx,
                &st,
                l,
                make_swiz,
                unified_swiz,
            )?);
        }

        let n_slots = mg_batch_max_slots_1236_ir(max_slots as u64) as usize;
        let kv_slot_bytes = DF2_SWA_RING * DF2_KV_DIM * 2;
        let kv_bytes = n_slots * kv_slot_bytes;
        let mut kv_k = Vec::with_capacity(DF2_LAYERS);
        let mut kv_v = Vec::with_capacity(DF2_LAYERS);
        for _ in 0..DF2_LAYERS {
            kv_k.push(DeviceBuf::alloc_zeroed(ctx, kv_bytes)?);
            kv_v.push(DeviceBuf::alloc_zeroed(ctx, kv_bytes)?);
        }

        let max_df_rows = n_slots * DF2_BLOCK;
        let max_draft_rows = mg_df2_max_draft_rows_v370_ir(n_slots as u64) as usize;
        let bidir_rows = mg_df2_bidir_alloc_rows_v370_ir(n_slots as u64) as usize;
        let tap_f16 = DeviceBuf::alloc_zeroed(ctx, chunk_cap * DF2_LAYERS * MG_D * 2)?;
        let ctx_f32 = DeviceBuf::alloc_zeroed(ctx, chunk_cap * MG_D * 4)?;
        let ctx_f16 = DeviceBuf::alloc_zeroed(ctx, chunk_cap * MG_D * 2)?;
        let ctx_k_tmp = DeviceBuf::alloc_zeroed(ctx, chunk_cap * DF2_KV_DIM * 4)?;
        let ctx_v_tmp = DeviceBuf::alloc_zeroed(ctx, chunk_cap * DF2_KV_DIM * 4)?;
        let df_h = DeviceBuf::alloc_zeroed(ctx, max_df_rows * MG_D * 4)?;
        let df_z = DeviceBuf::alloc_zeroed(ctx, max_df_rows * MG_D * 4)?;
        let df_a_f16 = DeviceBuf::alloc_zeroed(ctx, max_df_rows * MG_D * 2)?;
        let df_dyn = DeviceBuf::alloc_zeroed(ctx, max_df_rows * DF2_DYN_DIM * 4)?;
        let df_q = DeviceBuf::alloc_zeroed(ctx, max_df_rows * DF2_Q_DIM * 4)?;
        let df_k = DeviceBuf::alloc_zeroed(ctx, max_df_rows * DF2_KV_DIM * 4)?;
        let df_v = DeviceBuf::alloc_zeroed(ctx, max_df_rows * DF2_KV_DIM * 4)?;
        let df_attn_f16 = DeviceBuf::alloc_zeroed(ctx, max_df_rows * DF2_Q_DIM * 2)?;
        let df_bidir_part_o = DeviceBuf::alloc_zeroed(ctx, bidir_rows * DF2_Q_DIM * 4)?;
        let df_bidir_part_m = DeviceBuf::alloc_zeroed(ctx, bidir_rows * DF2_HEADS * 4)?;
        let df_bidir_part_l = DeviceBuf::alloc_zeroed(ctx, bidir_rows * DF2_HEADS * 4)?;
        let df_bf16_part = DeviceBuf::alloc_zeroed(ctx, MG_DF2_BF16_PART_CAP_SSOT * 4)?;
        let df_branch = DeviceBuf::alloc_zeroed(ctx, max_df_rows * MG_D * 4)?;
        let df_mlp_mid_f16 = DeviceBuf::alloc_zeroed(ctx, max_df_rows * MG_INTER * 2)?;
        let df_g = DeviceBuf::alloc_zeroed(ctx, max_draft_rows * DF2_RANK * 4)?;
        let verify_logits = DeviceBuf::alloc_zeroed(ctx, DF2_BLOCK * MG_VOCAB * 4)?;
        let top16_part_buf = DeviceBuf::alloc_zeroed(ctx, max_draft_rows * DF2_CHUNKS * 32 * 4)?;
        let cand_buf = DeviceBuf::alloc_zeroed(ctx, max_draft_rows * 32 * 4)?;
        let draft_ids_buf = DeviceBuf::alloc_zeroed(ctx, MG_WIDE_VERIFY_MAX_B_1311_SSOT * 4)?;
        let draft_probs_buf = DeviceBuf::alloc_zeroed(ctx, DF2_N_DRAFT * 4)?;
        let target_ids_buf = DeviceBuf::alloc_zeroed(ctx, MG_WIDE_VERIFY_MAX_B_1311_SSOT * 4)?;
        let tap_gather_rows = mg_df2_tap_gather_rows_v370_ir(n_slots as u64) as usize;
        let tap_gather_f16 = DeviceBuf::alloc_zeroed(ctx, tap_gather_rows * DF2_LAYERS * MG_D * 2)?;
        let batch_anchors_buf = DeviceBuf::alloc_zeroed(ctx, DF2_BLOCK * 4)?;
        let batch_slot_ids_buf = DeviceBuf::alloc_zeroed(ctx, DF2_BLOCK * 4)?;
        let batch_ctx_lens_buf = DeviceBuf::alloc_zeroed(ctx, DF2_BLOCK * 4)?;
        let commit_src_rows_buf = DeviceBuf::alloc_zeroed(ctx, MG_DF2_BATCH_LOGITS_CAP_SSOT * 4)?;
        let commit_slots_buf = DeviceBuf::alloc_zeroed(ctx, MG_DF2_BATCH_LOGITS_CAP_SSOT * 4)?;
        let commit_pos_buf = DeviceBuf::alloc_zeroed(ctx, MG_DF2_BATCH_LOGITS_CAP_SSOT * 4)?;
        let tree_meta_buf = DeviceBuf::alloc_zeroed(ctx, MG_DF2_BATCH_LOGITS_CAP_SSOT * 4)?;
        let tree_parent_buf = DeviceBuf::alloc_zeroed(ctx, MG_DF2_BATCH_LOGITS_CAP_SSOT * 4)?;
        let mut w_u8_arr = [0u64; 10];
        let mut w_sc_arr = [0u64; 10];
        let mut w_sc2_arr = [0f32; 10];
        let mut kn_arr = [0u64; 5];
        let mut kc_arr = [0u64; 5];
        let mut vc_arr = [0u64; 5];
        for l in 0..DF2_LAYERS {
            w_u8_arr[2 * l] = layers[l].k_proj.weight.ptr;
            w_u8_arr[2 * l + 1] = layers[l].v_proj.weight.ptr;
            w_sc_arr[2 * l] = layers[l].k_proj.scale.ptr;
            w_sc_arr[2 * l + 1] = layers[l].v_proj.scale.ptr;
            w_sc2_arr[2 * l] = layers[l].k_proj.scale2;
            w_sc2_arr[2 * l + 1] = layers[l].v_proj.scale2;
            kn_arr[l] = layers[l].k_norm.ptr;
            kc_arr[l] = kv_k[l].ptr;
            vc_arr[l] = kv_v[l].ptr;
        }
        let kv5l_w_u8 = DeviceBuf::from_host_bytes(ctx, unsafe {
            core::slice::from_raw_parts(w_u8_arr.as_ptr().cast(), 80)
        })?;
        let kv5l_w_sc = DeviceBuf::from_host_bytes(ctx, unsafe {
            core::slice::from_raw_parts(w_sc_arr.as_ptr().cast(), 80)
        })?;
        let kv5l_w_sc2 = DeviceBuf::from_host_bytes(ctx, unsafe {
            core::slice::from_raw_parts(w_sc2_arr.as_ptr().cast(), 40)
        })?;
        let kv5l_knorm = DeviceBuf::from_host_bytes(ctx, unsafe {
            core::slice::from_raw_parts(kn_arr.as_ptr().cast(), 40)
        })?;
        let kv5l_kcache = DeviceBuf::from_host_bytes(ctx, unsafe {
            core::slice::from_raw_parts(kc_arr.as_ptr().cast(), 40)
        })?;
        let kv5l_vcache = DeviceBuf::from_host_bytes(ctx, unsafe {
            core::slice::from_raw_parts(vc_arr.as_ptr().cast(), 40)
        })?;

        let df2_weight_vram = fc.vram_bytes()
            + hidden_norm.byte_len
            + norm.byte_len
            + hidden_proj.byte_len
            + pred_codebook.vram_bytes()
            + succ_codebook.vram_bytes()
            + layers.iter().map(|lw| lw.vram_bytes()).sum::<usize>();
        eprintln!(
            "[muse-glimmer-df2] loaded 5L DFlash-2 assistant in {:.2}s (block=16, weights_vram={:.2} GiB, unified_swiz={}, mapped_codebooks={}, targets={:?})",
            t0.elapsed().as_secs_f64(),
            df2_weight_vram as f64 / (1024.0 * 1024.0 * 1024.0),
            unified_swiz,
            host_mapped_codebooks,
            DF2_TARGET_LAYERS
        );

        Ok(Self {
            fns,
            fc,
            hidden_norm,
            norm,
            hidden_proj,
            pred_codebook,
            succ_codebook,
            layers,
            kv_k,
            kv_v,
            tap_f16,
            ctx_f32,
            ctx_f16,
            ctx_k_tmp,
            ctx_v_tmp,
            df_h,
            df_z,
            df_a_f16,
            df_dyn,
            df_q,
            df_k,
            df_v,
            df_attn_f16,
            df_bidir_part_o,
            df_bidir_part_m,
            df_bidir_part_l,
            df_bf16_part,
            df_branch,
            df_mlp_mid_f16,
            df_g,
            verify_logits,
            top16_part_buf,
            cand_buf,
            draft_ids_buf,
            draft_probs_buf,
            target_ids_buf,
            tap_gather_f16,
            batch_anchors_buf,
            batch_slot_ids_buf,
            batch_ctx_lens_buf,
            commit_src_rows_buf,
            commit_slots_buf,
            commit_pos_buf,
            tree_meta_buf,
            tree_parent_buf,
            ctx_len: 0,
            written_high_water_slot0: 0,
            max_slots: n_slots,
            kv_slot_bytes,
            slot_ctx_len: vec![0; n_slots],
            kv5l_w_u8,
            kv5l_w_sc,
            kv5l_w_sc2,
            kv5l_knorm,
            kv5l_kcache,
            kv5l_vcache,
            draft_graph: Some(DFlash2GraphRunner::new(4, mg_df2_graph_env_enabled())),
        })
    }

    #[inline]
    pub fn graph_stats(&self) -> (u64, u64, u64, u64) {
        self.draft_graph
            .as_ref()
            .map_or((0, 0, 0, 0), DFlash2GraphRunner::stats)
    }

    #[inline]
    pub fn set_graph_enabled(&mut self, enabled: bool) {
        if let Some(ref mut g) = self.draft_graph {
            g.set_enabled(enabled);
        }
    }

    pub fn init_slots(
        &mut self,
        ctx: &Arc<CudaContextHandle>,
        max_slots: usize,
    ) -> Result<(), String> {
        let n = mg_batch_max_slots_1236_ir(max_slots as u64) as usize;
        if n == self.max_slots {
            for p in &mut self.slot_ctx_len {
                *p = 0;
            }
            self.ctx_len = 0;
            self.written_high_water_slot0 = 0;
            return Ok(());
        }
        if let Some(ref mut g) = self.draft_graph {
            g.invalidate_all(Some(ctx.as_ref()))?;
        }
        let kv_bytes = n * self.kv_slot_bytes;
        self.kv_k.clear();
        self.kv_v.clear();
        let mut kc_arr = [0u64; DF2_LAYERS];
        let mut vc_arr = [0u64; DF2_LAYERS];
        for l in 0..DF2_LAYERS {
            let kb = DeviceBuf::alloc_zeroed(ctx, kv_bytes)?;
            let vb = DeviceBuf::alloc_zeroed(ctx, kv_bytes)?;
            kc_arr[l] = kb.ptr;
            vc_arr[l] = vb.ptr;
            self.kv_k.push(kb);
            self.kv_v.push(vb);
        }
        self.kv5l_kcache = DeviceBuf::from_host_bytes(ctx, unsafe {
            core::slice::from_raw_parts(kc_arr.as_ptr().cast(), DF2_LAYERS * 8)
        })?;
        self.kv5l_vcache = DeviceBuf::from_host_bytes(ctx, unsafe {
            core::slice::from_raw_parts(vc_arr.as_ptr().cast(), DF2_LAYERS * 8)
        })?;
        let max_df_rows = n * DF2_BLOCK;
        let max_draft_rows = mg_df2_max_draft_rows_v370_ir(n as u64) as usize;
        let bidir_rows = mg_df2_bidir_alloc_rows_v370_ir(n as u64) as usize;
        self.df_h = DeviceBuf::alloc_zeroed(ctx, max_df_rows * MG_D * 4)?;
        self.df_z = DeviceBuf::alloc_zeroed(ctx, max_df_rows * MG_D * 4)?;
        self.df_a_f16 = DeviceBuf::alloc_zeroed(ctx, max_df_rows * MG_D * 2)?;
        self.df_dyn = DeviceBuf::alloc_zeroed(ctx, max_df_rows * DF2_DYN_DIM * 4)?;
        self.df_q = DeviceBuf::alloc_zeroed(ctx, max_df_rows * DF2_Q_DIM * 4)?;
        self.df_k = DeviceBuf::alloc_zeroed(ctx, max_df_rows * DF2_KV_DIM * 4)?;
        self.df_v = DeviceBuf::alloc_zeroed(ctx, max_df_rows * DF2_KV_DIM * 4)?;
        self.df_attn_f16 = DeviceBuf::alloc_zeroed(ctx, max_df_rows * DF2_Q_DIM * 2)?;
        self.df_bidir_part_o = DeviceBuf::alloc_zeroed(ctx, bidir_rows * DF2_Q_DIM * 4)?;
        self.df_bidir_part_m = DeviceBuf::alloc_zeroed(ctx, bidir_rows * DF2_HEADS * 4)?;
        self.df_bidir_part_l = DeviceBuf::alloc_zeroed(ctx, bidir_rows * DF2_HEADS * 4)?;
        self.df_branch = DeviceBuf::alloc_zeroed(ctx, max_df_rows * MG_D * 4)?;
        self.df_mlp_mid_f16 = DeviceBuf::alloc_zeroed(ctx, max_df_rows * MG_INTER * 2)?;
        self.df_g = DeviceBuf::alloc_zeroed(ctx, max_draft_rows * DF2_RANK * 4)?;
        self.top16_part_buf = DeviceBuf::alloc_zeroed(ctx, max_draft_rows * DF2_CHUNKS * 32 * 4)?;
        self.cand_buf = DeviceBuf::alloc_zeroed(ctx, max_draft_rows * 32 * 4)?;
        let tap_gather_rows = mg_df2_tap_gather_rows_v370_ir(n as u64) as usize;
        self.tap_gather_f16 =
            DeviceBuf::alloc_zeroed(ctx, tap_gather_rows * DF2_LAYERS * MG_D * 2)?;
        self.max_slots = n;
        self.slot_ctx_len = vec![0; n];
        self.ctx_len = 0;
        self.written_high_water_slot0 = 0;
        Ok(())
    }

    pub fn reset(&mut self) {
        self.ctx_len = 0;
        self.written_high_water_slot0 = 0;
        if let Some(p0) = self.slot_ctx_len.first_mut() {
            *p0 = 0;
        }
    }

    pub fn reset_slot(&mut self, slot: usize) {
        if mg_slot_in_bounds_1236_ir(slot as u64, self.slot_ctx_len.len() as u64) {
            self.slot_ctx_len[slot] = 0;
        }
        if slot == 0 {
            self.ctx_len = 0;
            self.written_high_water_slot0 = 0;
        }
    }

    #[allow(dead_code)]
    pub fn ctx_len(&self) -> usize {
        self.ctx_len
    }

    /// Issue `#1548`: Exclusive monotonic high-water position actually committed to slot-0 DF2 ring.
    pub fn written_high_water_slot0(&self) -> usize {
        self.written_high_water_slot0
    }

    pub fn slot_ctx_len(&self, slot: usize) -> usize {
        if mg_slot_in_bounds_1236_ir(slot as u64, self.slot_ctx_len.len() as u64) {
            self.slot_ctx_len[slot]
        } else {
            0
        }
    }

    /// Advances logical context position without writing overwritten SWA ring slots (`#1235`).
    #[allow(dead_code)]
    pub fn advance_ctx_len(&mut self, n_tok: usize) {
        self.advance_ctx_len_slot(0, n_tok);
    }

    pub fn advance_ctx_len_slot(&mut self, slot: usize, n_tok: usize) {
        if mg_slot_in_bounds_1236_ir(slot as u64, self.slot_ctx_len.len() as u64) {
            self.slot_ctx_len[slot] += n_tok;
        }
        if slot == 0 {
            self.ctx_len = self.slot_ctx_len[0];
        }
    }

    /// Restores slot-0 logical context position to a verified reusable prefix length (`#1278`).
    pub fn set_ctx_len_slot0(&mut self, p: usize) {
        if let Some(p0) = self.slot_ctx_len.first_mut() {
            *p0 = p;
        }
        self.ctx_len = p;
    }

    /// Issue `#1425`: Capture slot-0 5-layer DFlash-2 SWA BF16 KV ring into a contiguous Host-RAM
    /// byte buffer (`[5][2][active_rows, 1024] BF16`).
    pub(crate) fn snapshot_slot0_kv_raw(&self) -> Result<(usize, usize, Vec<u8>), String> {
        self.snapshot_slot0_kv_raw_at_pos(self.ctx_len)
    }

    /// Issue `#1582`: Capture slot-0 5-layer DFlash-2 SWA BF16 KV ring strictly at `target_pos`
    /// (`active_rows = target_pos.min(DF2_SWA_RING)`), used after Lean `mg_pure_prefill_park_safe_1582_ir`
    /// proves rows `[0..target_pos)` are uncontaminated by subsequent decode tokens.
    pub(crate) fn snapshot_slot0_kv_raw_at_pos(
        &self,
        target_pos: usize,
    ) -> Result<(usize, usize, Vec<u8>), String> {
        let active_rows = target_pos.min(DF2_SWA_RING);
        let plane_bytes = active_rows * DF2_KV_DIM * 2;
        let mut raw = vec![0u8; DF2_LAYERS * 2 * plane_bytes];
        if plane_bytes > 0 {
            let mut off = 0usize;
            for l in 0..DF2_LAYERS {
                self.kv_k[l].copy_to_host_bytes(&mut raw[off..off + plane_bytes])?;
                off += plane_bytes;
                self.kv_v[l].copy_to_host_bytes(&mut raw[off..off + plane_bytes])?;
                off += plane_bytes;
            }
        }
        Ok((target_pos, active_rows, raw))
    }

    /// Issue `#1425`: Restore slot-0 5-layer DFlash-2 SWA BF16 KV ring from a raw Host-RAM buffer.
    pub(crate) fn restore_slot0_kv_raw(
        &mut self,
        ctx_len: usize,
        active_rows: usize,
        raw: &[u8],
    ) -> Result<(), String> {
        let plane_bytes = active_rows * DF2_KV_DIM * 2;
        if active_rows > DF2_SWA_RING || raw.len() != DF2_LAYERS * 2 * plane_bytes {
            return Err("mg_df2 restore_slot0_kv_raw: length mismatch".to_string());
        }
        if plane_bytes > 0 {
            let mut off = 0usize;
            for l in 0..DF2_LAYERS {
                self.kv_k[l].copy_from_host_bytes_fenced(&raw[off..off + plane_bytes])?;
                off += plane_bytes;
                self.kv_v[l].copy_from_host_bytes_fenced(&raw[off..off + plane_bytes])?;
                off += plane_bytes;
            }
        }
        self.set_ctx_len_slot0(ctx_len);
        self.written_high_water_slot0 = ctx_len;
        Ok(())
    }

    /// Issue `#1549`: Capture ONLY `[abs_start, abs_start + n_rows)` from slot-0 5-layer DFlash-2
    /// SWA BF16 KV ring into a contiguous Host-RAM buffer (`[5][2][n_rows, 1024] BF16`), using at
    /// most 2 wrap-aware async D2H spans per layer/K/V (`n_rows * 20,480 B`).
    pub(crate) fn snapshot_slot0_kv_range_raw(
        &self,
        abs_start: usize,
        n_rows: usize,
    ) -> Result<Vec<u8>, String> {
        if n_rows == 0 || n_rows > DF2_SWA_RING {
            return Err(format!(
                "mg_df2 snapshot_slot0_kv_range_raw: invalid n_rows={n_rows}"
            ));
        }
        let row_bytes = DF2_KV_DIM * 2;
        let start_slot = abs_start % DF2_SWA_RING;
        let first_rows = (DF2_SWA_RING - start_slot).min(n_rows);
        let second_rows = n_rows - first_rows;
        let start_byte = start_slot * row_bytes;
        let first_bytes = first_rows * row_bytes;
        let second_bytes = second_rows * row_bytes;
        let mut raw = vec![0u8; DF2_LAYERS * 2 * n_rows * row_bytes];
        let mut off = 0usize;
        for l in 0..DF2_LAYERS {
            for buf in [&self.kv_k[l], &self.kv_v[l]] {
                if first_bytes > 0 {
                    buf.copy_to_host_bytes_at_compute_async(
                        start_byte,
                        &mut raw[off..off + first_bytes],
                    )?;
                    off += first_bytes;
                }
                if second_bytes > 0 {
                    buf.copy_to_host_bytes_at_compute_async(0, &mut raw[off..off + second_bytes])?;
                    off += second_bytes;
                }
            }
        }
        Ok(raw)
    }

    /// Issue `#1549`: Reconstruct physical `[0..2112)` slot-0 DF2 ring order (`abs_pos % 2112`)
    /// from 33 64-row block slices `(abs_start, &[u8])` in parallel and upload H2D.
    pub(crate) fn restore_slot0_kv_from_blocks_raw(
        &mut self,
        ctx_len: usize,
        blocks: &[(usize, &[u8])],
    ) -> Result<(), String> {
        const BLOCK_ROWS: usize = crate::generated_spec::MG_DF2_SWA_BLOCK_ROWS_1633_SSOT;
        const NUM_BLOCKS: usize = crate::generated_spec::MG_DF2_SWA_NUM_BLOCKS_1633_SSOT;
        if blocks.len() != NUM_BLOCKS {
            return Err(format!(
                "mg_df2 restore_slot0_kv_from_blocks_raw: expected {NUM_BLOCKS} blocks, got {}",
                blocks.len()
            ));
        }
        let row_bytes = DF2_KV_DIM * 2;
        let plane_bytes = DF2_SWA_RING * row_bytes;
        let blk_plane_bytes = BLOCK_ROWS * row_bytes;
        let expected_blk_bytes = DF2_LAYERS * 2 * blk_plane_bytes;
        let mut seen_slot = [false; NUM_BLOCKS];
        let mut slot_map: Vec<(usize, &[u8])> = Vec::with_capacity(NUM_BLOCKS);
        for &(abs_start, blk_raw) in blocks {
            if !abs_start.is_multiple_of(BLOCK_ROWS) || blk_raw.len() != expected_blk_bytes {
                return Err(format!(
                    "mg_df2 restore_slot0_kv_from_blocks_raw: bad block abs_start={abs_start} len={}",
                    blk_raw.len()
                ));
            }
            let phys_slot = abs_start % DF2_SWA_RING;
            let phys_idx = phys_slot / BLOCK_ROWS;
            if phys_idx >= NUM_BLOCKS || seen_slot[phys_idx] {
                return Err(format!(
                    "mg_df2 restore_slot0_kv_from_blocks_raw: duplicate/oob phys_slot={phys_slot}"
                ));
            }
            seen_slot[phys_idx] = true;
            slot_map.push((phys_slot * row_bytes, blk_raw));
        }
        let n_planes = DF2_LAYERS * 2;
        let mut raw = vec![0u8; n_planes * plane_bytes];
        let map_ref = slot_map.as_slice();
        std::thread::scope(|s| {
            for (p_idx, plane_dst) in raw.chunks_mut(plane_bytes).enumerate() {
                s.spawn(move || {
                    let src_off = p_idx * blk_plane_bytes;
                    for &(dst_row_off, blk_raw) in map_ref {
                        plane_dst[dst_row_off..dst_row_off + blk_plane_bytes]
                            .copy_from_slice(&blk_raw[src_off..src_off + blk_plane_bytes]);
                    }
                });
            }
        });
        self.restore_slot0_kv_raw(ctx_len, DF2_SWA_RING, &raw)
    }

    /// Rewinds a slot's logical DFlash-2 context cursor by `n_drop` tokens (`#1275` mid-block budget cut).
    pub fn rollback_slot(&mut self, slot: usize, n_drop: usize) {
        if mg_slot_in_bounds_1236_ir(slot as u64, self.slot_ctx_len.len() as u64) {
            self.slot_ctx_len[slot] = self.slot_ctx_len[slot].saturating_sub(n_drop);
        }
        if slot == 0 {
            self.ctx_len = self.slot_ctx_len[0];
        }
    }

    /// Pure SSOT helper (`#1235`/`#1236`, `mg_df2_prefill_skip_preserves_last_write`): returns
    /// `S = floor(max(prompt_len - DF2_SWA_RING, 0) / chunk_cap) * chunk_cap`.
    pub fn prefill_skip_end(prompt_len: usize, chunk_cap: usize) -> usize {
        mg_df2_prefill_skip_end_1236_ir(prompt_len as u64, chunk_cap as u64) as usize
    }

    /// Projects `n_tok` captured target tap vectors (`tap_f16[0..n_tok, 5*6656]`) through
    /// `fc + hidden_norm` and commits their K/V into all 5 assistant layers starting at `self.ctx_len`
    /// using single-quantization 5-layer K/V GEMV/TC (`#1256`).
    #[allow(clippy::too_many_arguments)]
    pub fn commit_context_taps_fused<F, FKV>(
        &mut self,
        ctx: &Arc<CudaContextHandle>,
        stream: CUstream,
        n_tok: usize,
        mut launch_nvfp4: F,
        mut launch_kv5l: FKV,
    ) -> Result<(), String>
    where
        F: FnMut(
            CUstream,
            &Nvfp4WeightGpu,
            CUdeviceptr,
            CUdeviceptr,
            i32,
            i32,
            u32,
        ) -> Result<(), String>,
        FKV: FnMut(
            CUstream,
            CUdeviceptr,
            CUdeviceptr,
            CUdeviceptr,
            CUdeviceptr,
            CUdeviceptr,
            u32,
        ) -> Result<(), String>,
    {
        if !mg_non_empty_1236_ir(n_tok as u64) {
            return Ok(());
        }
        // Issue `#1662`: Slice wide `B = 32..64` accepted tap commits (`n_tok > 16`) into
        // `<= 16`-row fused `kv5l` chunks so assistant context KV stays 100% `0-ULP` identical
        // to `B = 16` verification while staying on the fast fused 5-layer `kv5l` kernel!
        let mut tap_off = 0usize;
        let mut rem = n_tok;
        while rem > 0 {
            let chunk = mg_df2_tap_commit_chunk_1662_ir(rem as u64) as usize;
            if !mg_df2_can_use_fused_kv5l_1256_ir(chunk as u64, self.ctx_f32.byte_len as u64) {
                self.commit_context_taps_slot(ctx, stream, 0, tap_off, chunk, &mut launch_nvfp4)?;
            } else {
                let b_u32 = chunk as u32;
                let tap_src = self.tap_f16.ptr + (tap_off * DF2_LAYERS * MG_D * 2) as u64;
                launch_nvfp4(
                    stream,
                    &self.fc,
                    tap_src,
                    self.ctx_f32.ptr,
                    MG_D as i32,
                    (DF2_LAYERS * MG_D) as i32,
                    b_u32,
                )?;
                {
                    let mut xp = self.ctx_f32.ptr;
                    let mut wp = self.hidden_norm.ptr;
                    let mut yf32: CUdeviceptr = 0;
                    let mut yf16 = self.ctx_f16.ptr;
                    let mut params: [*mut c_void; 4] = [
                        (&mut xp as *mut CUdeviceptr).cast(),
                        (&mut wp as *mut CUdeviceptr).cast(),
                        (&mut yf32 as *mut CUdeviceptr).cast(),
                        (&mut yf16 as *mut CUdeviceptr).cast(),
                    ];
                    unsafe {
                        check_cu(
                            (ctx.api.cuLaunchKernel)(
                                self.fns.rmsnorm,
                                1,
                                b_u32,
                                1,
                                256,
                                1,
                                1,
                                0,
                                stream,
                                params.as_mut_ptr(),
                                core::ptr::null_mut(),
                            ),
                            "mg_df2_rmsnorm(hidden_norm_1256)",
                        )?;
                    }
                }
                // Reuse ctx_f32 (at least 64*6656*4 = 1.7 MB >= 10*16*1024*4 = 655 KB)
                launch_kv5l(
                    stream,
                    self.kv5l_w_u8.ptr,
                    self.kv5l_w_sc.ptr,
                    self.kv5l_w_sc2.ptr,
                    self.ctx_f16.ptr,
                    self.ctx_f32.ptr,
                    b_u32,
                )?;
                {
                    let mut kv_all = self.ctx_f32.ptr;
                    let mut knp = self.kv5l_knorm.ptr;
                    let mut kcp = self.kv5l_kcache.ptr;
                    let mut vcp = self.kv5l_vcache.ptr;
                    let mut slot_off: u64 = 0;
                    let mut b_arg = b_u32 as i32;
                    let mut pb = self.slot_ctx_len[0] as i32;
                    let mut params: [*mut c_void; 7] = [
                        (&mut kv_all as *mut CUdeviceptr).cast(),
                        (&mut knp as *mut CUdeviceptr).cast(),
                        (&mut kcp as *mut CUdeviceptr).cast(),
                        (&mut vcp as *mut CUdeviceptr).cast(),
                        (&mut slot_off as *mut u64).cast(),
                        (&mut b_arg as *mut i32).cast(),
                        (&mut pb as *mut i32).cast(),
                    ];
                    unsafe {
                        check_cu(
                            (ctx.api.cuLaunchKernel)(
                                self.fns.ctx_kv_commit_5l,
                                DF2_KV_HEADS as u32,
                                b_u32,
                                DF2_LAYERS as u32,
                                64,
                                1,
                                1,
                                0,
                                stream,
                                params.as_mut_ptr(),
                                core::ptr::null_mut(),
                            ),
                            "mg_df2_ctx_kv_commit_5l",
                        )?;
                    }
                }
                self.slot_ctx_len[0] += chunk;
                self.ctx_len = self.slot_ctx_len[0];
                self.written_high_water_slot0 = self.written_high_water_slot0.max(self.ctx_len);
            }
            tap_off += chunk;
            rem -= chunk;
        }
        Ok(())
    }

    pub fn commit_context_taps<F>(
        &mut self,
        ctx: &Arc<CudaContextHandle>,
        stream: CUstream,
        n_tok: usize,
        launch_nvfp4: F,
    ) -> Result<(), String>
    where
        F: FnMut(
            CUstream,
            &Nvfp4WeightGpu,
            CUdeviceptr,
            CUdeviceptr,
            i32,
            i32,
            u32,
        ) -> Result<(), String>,
    {
        self.commit_context_taps_slot(ctx, stream, 0, 0, n_tok, launch_nvfp4)
    }

    /// Multi-slot version: commits `n_tok` taps starting at `tap_row_off` into `slot`'s DFlash-2 KV ring.
    #[allow(clippy::too_many_arguments)]
    pub fn commit_context_taps_slot<F>(
        &mut self,
        ctx: &Arc<CudaContextHandle>,
        stream: CUstream,
        slot: usize,
        tap_row_off: usize,
        n_tok: usize,
        mut launch_nvfp4: F,
    ) -> Result<(), String>
    where
        F: FnMut(
            CUstream,
            &Nvfp4WeightGpu,
            CUdeviceptr,
            CUdeviceptr,
            i32,
            i32,
            u32,
        ) -> Result<(), String>,
    {
        if !mg_non_empty_1236_ir(n_tok as u64) {
            return Ok(());
        }
        let b_u32 = n_tok as u32;
        let tap_src = self.tap_f16.ptr + (tap_row_off * DF2_LAYERS * MG_D * 2) as u64;
        // 1. fc: [n_tok, 33280] FP16 -> ctx_f32 [n_tok, 6656] F32
        launch_nvfp4(
            stream,
            &self.fc,
            tap_src,
            self.ctx_f32.ptr,
            MG_D as i32,
            (DF2_LAYERS * MG_D) as i32,
            b_u32,
        )?;
        // 2. hidden_norm -> ctx_f16 [n_tok, 6656] FP16
        {
            let mut xp = self.ctx_f32.ptr;
            let mut wp = self.hidden_norm.ptr;
            let mut yf32: CUdeviceptr = 0;
            let mut yf16 = self.ctx_f16.ptr;
            let mut params: [*mut c_void; 4] = [
                (&mut xp as *mut CUdeviceptr).cast(),
                (&mut wp as *mut CUdeviceptr).cast(),
                (&mut yf32 as *mut CUdeviceptr).cast(),
                (&mut yf16 as *mut CUdeviceptr).cast(),
            ];
            unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        self.fns.rmsnorm,
                        1,
                        b_u32,
                        1,
                        256,
                        1,
                        1,
                        0,
                        stream,
                        params.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "mg_df2_rmsnorm(hidden_norm)",
                )?;
            }
        }
        // 3. For each of 5 assistant layers, project K/V and commit into `slot`'s SWA ring
        let pos_base = self.slot_ctx_len[slot] as i32;
        let kv_off = (slot * self.kv_slot_bytes) as u64;
        for (l, lw) in self.layers.iter().enumerate() {
            launch_nvfp4(
                stream,
                &lw.k_proj,
                self.ctx_f16.ptr,
                self.ctx_k_tmp.ptr,
                DF2_KV_DIM as i32,
                MG_D as i32,
                b_u32,
            )?;
            launch_nvfp4(
                stream,
                &lw.v_proj,
                self.ctx_f16.ptr,
                self.ctx_v_tmp.ptr,
                DF2_KV_DIM as i32,
                MG_D as i32,
                b_u32,
            )?;
            let mut kp = self.ctx_k_tmp.ptr;
            let mut vp = self.ctx_v_tmp.ptr;
            let mut knp = lw.k_norm.ptr;
            let mut kcp = self.kv_k[l].ptr + kv_off;
            let mut vcp = self.kv_v[l].ptr + kv_off;
            let mut pb = pos_base;
            let mut null_sids: CUdeviceptr = 0;
            let mut null_pos: CUdeviceptr = 0;
            let mut params: [*mut c_void; 8] = [
                (&mut kp as *mut CUdeviceptr).cast(),
                (&mut vp as *mut CUdeviceptr).cast(),
                (&mut knp as *mut CUdeviceptr).cast(),
                (&mut kcp as *mut CUdeviceptr).cast(),
                (&mut vcp as *mut CUdeviceptr).cast(),
                (&mut pb as *mut i32).cast(),
                (&mut null_sids as *mut CUdeviceptr).cast(),
                (&mut null_pos as *mut CUdeviceptr).cast(),
            ];
            unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        self.fns.ctx_kv_commit,
                        DF2_KV_HEADS as u32,
                        b_u32,
                        1,
                        64,
                        1,
                        1,
                        0,
                        stream,
                        params.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "mg_df2_ctx_kv_commit",
                )?;
            }
        }
        self.slot_ctx_len[slot] += n_tok;
        if slot == 0 {
            self.ctx_len = self.slot_ctx_len[0];
            self.written_high_water_slot0 = self.written_high_water_slot0.max(self.ctx_len);
        }
        Ok(())
    }

    /// Batched multi-slot tap commit: gathers all accepted taps across `C` slots into ONE contiguous
    /// batch (`<= 64` rows) and runs `fc + hidden_norm + 5*(k_proj + v_proj)` ONCE!
    #[allow(dead_code, clippy::too_many_arguments)]
    pub fn commit_context_taps_batch<F>(
        &mut self,
        ctx: &Arc<CudaContextHandle>,
        stream: CUstream,
        items: &[(usize, usize, usize)], // (slot, tap_row_off, n_acc)
        launch_nvfp4: F,
    ) -> Result<(), String>
    where
        F: FnMut(
            CUstream,
            &Nvfp4WeightGpu,
            CUdeviceptr,
            CUdeviceptr,
            i32,
            i32,
            u32,
        ) -> Result<(), String>,
    {
        if mg_is_single_row_1236_ir(items.len() as u64) {
            let (s, off, n) = items[0];
            return self.commit_context_taps_slot(ctx, stream, s, off, n, launch_nvfp4);
        }
        let mut src_rows = [0i32; MG_DF2_BATCH_LOGITS_CAP_SSOT];
        let mut dst_slots = [0i32; MG_DF2_BATCH_LOGITS_CAP_SSOT];
        let mut dst_pos = [0i32; MG_DF2_BATCH_LOGITS_CAP_SSOT];
        let mut total = 0usize;
        for &(s, row_off, n_acc) in items {
            let base_p = self.slot_ctx_len[s];
            for k in 0..n_acc {
                src_rows[total] = (row_off + k) as i32;
                dst_slots[total] = s as i32;
                dst_pos[total] = (base_p + k) as i32;
                total += 1;
            }
            self.slot_ctx_len[s] += n_acc;
            if s == 0 {
                self.ctx_len = self.slot_ctx_len[0];
                if n_acc > 0 {
                    self.written_high_water_slot0 = self.written_high_water_slot0.max(self.ctx_len);
                }
            }
        }
        self.commit_context_taps_gathered(
            ctx,
            stream,
            &src_rows,
            &dst_slots,
            &dst_pos,
            total,
            launch_nvfp4,
        )
    }

    /// Batched multi-slot tap commit accepting explicit accepted row indices per slot (`Issue #1740`),
    /// supporting non-contiguous tree paths `[base + u_0, ..., base + u_{m-1}]` with zero extra tap copy.
    #[allow(clippy::too_many_arguments)]
    pub fn commit_context_taps_batch_rows_1740<F>(
        &mut self,
        ctx: &Arc<CudaContextHandle>,
        stream: CUstream,
        items: &[(usize, &[usize])],
        launch_nvfp4: F,
    ) -> Result<(), String>
    where
        F: FnMut(
            CUstream,
            &Nvfp4WeightGpu,
            CUdeviceptr,
            CUdeviceptr,
            i32,
            i32,
            u32,
        ) -> Result<(), String>,
    {
        if items.len() == 1 {
            let (s, rows) = items[0];
            if rows.is_empty() {
                return Ok(());
            }
            if rows.windows(2).all(|w| w[1] == w[0] + 1) {
                return self.commit_context_taps_slot(
                    ctx,
                    stream,
                    s,
                    rows[0],
                    rows.len(),
                    launch_nvfp4,
                );
            }
        }
        let mut src_rows = [0i32; MG_DF2_BATCH_LOGITS_CAP_SSOT];
        let mut dst_slots = [0i32; MG_DF2_BATCH_LOGITS_CAP_SSOT];
        let mut dst_pos = [0i32; MG_DF2_BATCH_LOGITS_CAP_SSOT];
        let mut total = 0usize;
        for &(s, rows) in items {
            let base_p = self.slot_ctx_len[s];
            for (k, &row) in rows.iter().enumerate() {
                src_rows[total] = row as i32;
                dst_slots[total] = s as i32;
                dst_pos[total] = (base_p + k) as i32;
                total += 1;
            }
            self.slot_ctx_len[s] += rows.len();
            if s == 0 {
                self.ctx_len = self.slot_ctx_len[0];
                if !rows.is_empty() {
                    self.written_high_water_slot0 = self.written_high_water_slot0.max(self.ctx_len);
                }
            }
        }
        self.commit_context_taps_gathered(
            ctx,
            stream,
            &src_rows,
            &dst_slots,
            &dst_pos,
            total,
            launch_nvfp4,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn commit_context_taps_gathered<F>(
        &mut self,
        ctx: &Arc<CudaContextHandle>,
        stream: CUstream,
        src_rows: &[i32; MG_DF2_BATCH_LOGITS_CAP_SSOT],
        dst_slots: &[i32; MG_DF2_BATCH_LOGITS_CAP_SSOT],
        dst_pos: &[i32; MG_DF2_BATCH_LOGITS_CAP_SSOT],
        total: usize,
        mut launch_nvfp4: F,
    ) -> Result<(), String>
    where
        F: FnMut(
            CUstream,
            &Nvfp4WeightGpu,
            CUdeviceptr,
            CUdeviceptr,
            i32,
            i32,
            u32,
        ) -> Result<(), String>,
    {
        if !mg_non_empty_1236_ir(total as u64) {
            return Ok(());
        }
        let t_bytes = total * 4;
        unsafe {
            self.commit_src_rows_buf
                .copy_from_host_bytes_fenced(core::slice::from_raw_parts(
                    src_rows.as_ptr().cast::<u8>(),
                    t_bytes,
                ))?;
            self.commit_slots_buf
                .copy_from_host_bytes_fenced(core::slice::from_raw_parts(
                    dst_slots.as_ptr().cast::<u8>(),
                    t_bytes,
                ))?;
            self.commit_pos_buf
                .copy_from_host_bytes_fenced(core::slice::from_raw_parts(
                    dst_pos.as_ptr().cast::<u8>(),
                    t_bytes,
                ))?;
        }
        let b_u32 = total as u32;
        // 0. Gather accepted taps contiguously into `tap_gather_f16`
        {
            let mut src = self.tap_f16.ptr;
            let mut dst = self.tap_gather_f16.ptr;
            let mut rows = self.commit_src_rows_buf.ptr;
            let mut gparams: [*mut c_void; 3] = [
                (&mut src as *mut CUdeviceptr).cast(),
                (&mut dst as *mut CUdeviceptr).cast(),
                (&mut rows as *mut CUdeviceptr).cast(),
            ];
            let k_u4 = ((DF2_LAYERS * MG_D) / 8) as u32;
            unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        self.fns.gather_taps_f16,
                        k_u4.div_ceil(256),
                        b_u32,
                        1,
                        256,
                        1,
                        1,
                        0,
                        stream,
                        gparams.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "mg_df2_gather_taps_f16",
                )?;
            }
        }
        // 1. fc ONCE for all `total` accepted rows!
        launch_nvfp4(
            stream,
            &self.fc,
            self.tap_gather_f16.ptr,
            self.ctx_f32.ptr,
            MG_D as i32,
            (DF2_LAYERS * MG_D) as i32,
            b_u32,
        )?;
        // 2. hidden_norm ONCE
        {
            let mut xp = self.ctx_f32.ptr;
            let mut wp = self.hidden_norm.ptr;
            let mut yf32: CUdeviceptr = 0;
            let mut yf16 = self.ctx_f16.ptr;
            let mut params: [*mut c_void; 4] = [
                (&mut xp as *mut CUdeviceptr).cast(),
                (&mut wp as *mut CUdeviceptr).cast(),
                (&mut yf32 as *mut CUdeviceptr).cast(),
                (&mut yf16 as *mut CUdeviceptr).cast(),
            ];
            unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        self.fns.rmsnorm,
                        1,
                        b_u32,
                        1,
                        256,
                        1,
                        1,
                        0,
                        stream,
                        params.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "mg_df2_rmsnorm(hidden_norm_batch)",
                )?;
            }
        }
        // 3. 5 layers K/V ONCE + scattered commit into per-slot SWA rings!
        for (l, lw) in self.layers.iter().enumerate() {
            launch_nvfp4(
                stream,
                &lw.k_proj,
                self.ctx_f16.ptr,
                self.ctx_k_tmp.ptr,
                DF2_KV_DIM as i32,
                MG_D as i32,
                b_u32,
            )?;
            launch_nvfp4(
                stream,
                &lw.v_proj,
                self.ctx_f16.ptr,
                self.ctx_v_tmp.ptr,
                DF2_KV_DIM as i32,
                MG_D as i32,
                b_u32,
            )?;
            let mut kp = self.ctx_k_tmp.ptr;
            let mut vp = self.ctx_v_tmp.ptr;
            let mut knp = lw.k_norm.ptr;
            let mut kcp = self.kv_k[l].ptr;
            let mut vcp = self.kv_v[l].ptr;
            let mut pb: i32 = 0;
            let mut sids = self.commit_slots_buf.ptr;
            let mut plist = self.commit_pos_buf.ptr;
            let mut params: [*mut c_void; 8] = [
                (&mut kp as *mut CUdeviceptr).cast(),
                (&mut vp as *mut CUdeviceptr).cast(),
                (&mut knp as *mut CUdeviceptr).cast(),
                (&mut kcp as *mut CUdeviceptr).cast(),
                (&mut vcp as *mut CUdeviceptr).cast(),
                (&mut pb as *mut i32).cast(),
                (&mut sids as *mut CUdeviceptr).cast(),
                (&mut plist as *mut CUdeviceptr).cast(),
            ];
            unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        self.fns.ctx_kv_commit,
                        DF2_KV_HEADS as u32,
                        b_u32,
                        1,
                        64,
                        1,
                        1,
                        0,
                        stream,
                        params.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "mg_df2_ctx_kv_commit(batch)",
                )?;
            }
        }
        Ok(())
    }

    /// Runs the 5-layer DFlash-2 draft block for `[anchor_tok, mask × 15]` and populates
    /// `self.draft_ids_buf` with `[anchor_tok, draft_1, ..., draft_15]`.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_block_fused<F1, F2, FQKV, FLM>(
        &mut self,
        ctx: &Arc<CudaContextHandle>,
        stream: CUstream,
        anchor_tok: u32,
        allow_graph: bool,
        target_embed: &Nvfp4WeightGpu,
        target_lm_head: &Nvfp4WeightGpu,
        launch_nvfp4: F1,
        launch_swiglu: F2,
        launch_qkv: FQKV,
        launch_lm_head: FLM,
    ) -> Result<(), String>
    where
        F1: FnMut(
            CUstream,
            &Nvfp4WeightGpu,
            CUdeviceptr,
            CUdeviceptr,
            i32,
            i32,
            u32,
        ) -> Result<(), String>,
        F2: FnMut(
            CUstream,
            &Nvfp4WeightGpu,
            &Nvfp4WeightGpu,
            CUdeviceptr,
            CUdeviceptr,
            i32,
            i32,
            u32,
        ) -> Result<(), String>,
        FQKV: FnMut(
            CUstream,
            &Nvfp4WeightGpu,
            &Nvfp4WeightGpu,
            &Nvfp4WeightGpu,
            CUdeviceptr,
            CUdeviceptr,
            CUdeviceptr,
            CUdeviceptr,
            u32,
        ) -> Result<(), String>,
        FLM: FnMut(
            CUstream,
            &Nvfp4WeightGpu,
            CUdeviceptr,
            CUdeviceptr,
            i32,
            i32,
            u32,
        ) -> Result<Option<CUdeviceptr>, String>,
    {
        self.draft_block_slot_inner(
            ctx,
            stream,
            0,
            anchor_tok,
            allow_graph,
            target_embed,
            target_lm_head,
            launch_nvfp4,
            launch_swiglu,
            Some(launch_qkv),
            launch_lm_head,
        )
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    pub fn draft_block<F1, F2, FLM>(
        &mut self,
        ctx: &Arc<CudaContextHandle>,
        stream: CUstream,
        anchor_tok: u32,
        target_embed: &Nvfp4WeightGpu,
        target_lm_head: &Nvfp4WeightGpu,
        launch_nvfp4: F1,
        launch_swiglu: F2,
        launch_lm_head: FLM,
    ) -> Result<(), String>
    where
        F1: FnMut(
            CUstream,
            &Nvfp4WeightGpu,
            CUdeviceptr,
            CUdeviceptr,
            i32,
            i32,
            u32,
        ) -> Result<(), String>,
        F2: FnMut(
            CUstream,
            &Nvfp4WeightGpu,
            &Nvfp4WeightGpu,
            CUdeviceptr,
            CUdeviceptr,
            i32,
            i32,
            u32,
        ) -> Result<(), String>,
        FLM: FnMut(
            CUstream,
            &Nvfp4WeightGpu,
            CUdeviceptr,
            CUdeviceptr,
            i32,
            i32,
            u32,
        ) -> Result<Option<CUdeviceptr>, String>,
    {
        self.draft_block_slot(
            ctx,
            stream,
            0,
            anchor_tok,
            true,
            target_embed,
            target_lm_head,
            launch_nvfp4,
            launch_swiglu,
            launch_lm_head,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draft_block_slot<F1, F2, FLM>(
        &mut self,
        ctx: &Arc<CudaContextHandle>,
        stream: CUstream,
        slot: usize,
        anchor_tok: u32,
        allow_graph: bool,
        target_embed: &Nvfp4WeightGpu,
        target_lm_head: &Nvfp4WeightGpu,
        launch_nvfp4: F1,
        launch_swiglu: F2,
        launch_lm_head: FLM,
    ) -> Result<(), String>
    where
        F1: FnMut(
            CUstream,
            &Nvfp4WeightGpu,
            CUdeviceptr,
            CUdeviceptr,
            i32,
            i32,
            u32,
        ) -> Result<(), String>,
        F2: FnMut(
            CUstream,
            &Nvfp4WeightGpu,
            &Nvfp4WeightGpu,
            CUdeviceptr,
            CUdeviceptr,
            i32,
            i32,
            u32,
        ) -> Result<(), String>,
        FLM: FnMut(
            CUstream,
            &Nvfp4WeightGpu,
            CUdeviceptr,
            CUdeviceptr,
            i32,
            i32,
            u32,
        ) -> Result<Option<CUdeviceptr>, String>,
    {
        type NoQkv = fn(
            CUstream,
            &Nvfp4WeightGpu,
            &Nvfp4WeightGpu,
            &Nvfp4WeightGpu,
            CUdeviceptr,
            CUdeviceptr,
            CUdeviceptr,
            CUdeviceptr,
            u32,
        ) -> Result<(), String>;
        self.draft_block_slot_inner::<F1, F2, NoQkv, FLM>(
            ctx,
            stream,
            slot,
            anchor_tok,
            allow_graph,
            target_embed,
            target_lm_head,
            launch_nvfp4,
            launch_swiglu,
            None,
            launch_lm_head,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn draft_block_slot_inner<F1, F2, FQKV, FLM>(
        &mut self,
        ctx: &Arc<CudaContextHandle>,
        stream: CUstream,
        slot: usize,
        anchor_tok: u32,
        allow_graph: bool,
        target_embed: &Nvfp4WeightGpu,
        target_lm_head: &Nvfp4WeightGpu,
        launch_nvfp4: F1,
        launch_swiglu: F2,
        launch_qkv_opt: Option<FQKV>,
        launch_lm_head: FLM,
    ) -> Result<(), String>
    where
        F1: FnMut(
            CUstream,
            &Nvfp4WeightGpu,
            CUdeviceptr,
            CUdeviceptr,
            i32,
            i32,
            u32,
        ) -> Result<(), String>,
        F2: FnMut(
            CUstream,
            &Nvfp4WeightGpu,
            &Nvfp4WeightGpu,
            CUdeviceptr,
            CUdeviceptr,
            i32,
            i32,
            u32,
        ) -> Result<(), String>,
        FQKV: FnMut(
            CUstream,
            &Nvfp4WeightGpu,
            &Nvfp4WeightGpu,
            &Nvfp4WeightGpu,
            CUdeviceptr,
            CUdeviceptr,
            CUdeviceptr,
            CUdeviceptr,
            u32,
        ) -> Result<(), String>,
        FLM: FnMut(
            CUstream,
            &Nvfp4WeightGpu,
            CUdeviceptr,
            CUdeviceptr,
            i32,
            i32,
            u32,
        ) -> Result<Option<CUdeviceptr>, String>,
    {
        let use_graph = allow_graph
            && stream == ctx.compute_stream
            && self
                .draft_graph
                .as_ref()
                .is_some_and(DFlash2GraphRunner::is_enabled);
        if use_graph {
            let ctx_len_i32 = self.slot_ctx_len[slot] as i32;
            DFlash2GraphRunner::<bool>::stage_slot_meta_async(
                ctx,
                stream,
                self.batch_anchors_buf.ptr,
                self.batch_slot_ids_buf.ptr,
                self.batch_ctx_lens_buf.ptr,
                anchor_tok as i32,
                slot as i32,
                ctx_len_i32,
            )?;
            let graph_key = launch_qkv_opt.is_some();
            let mut runner = self
                .draft_graph
                .take()
                .ok_or("DFlash2GraphRunner missing")?;
            let res = runner.run_or_capture(ctx, graph_key, true, |gstream| {
                self.record_draft_block_slot_kernels(
                    ctx,
                    gstream,
                    slot,
                    anchor_tok,
                    true,
                    target_embed,
                    target_lm_head,
                    launch_nvfp4,
                    launch_swiglu,
                    launch_qkv_opt,
                    launch_lm_head,
                )
            });
            self.draft_graph = Some(runner);
            res.map(|_| ())
        } else {
            self.record_draft_block_slot_kernels(
                ctx,
                stream,
                slot,
                anchor_tok,
                false,
                target_embed,
                target_lm_head,
                launch_nvfp4,
                launch_swiglu,
                launch_qkv_opt,
                launch_lm_head,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn record_draft_block_slot_kernels<F1, F2, FQKV, FLM>(
        &self,
        ctx: &Arc<CudaContextHandle>,
        stream: CUstream,
        slot: usize,
        anchor_tok: u32,
        use_indirect_meta: bool,
        target_embed: &Nvfp4WeightGpu,
        target_lm_head: &Nvfp4WeightGpu,
        mut launch_nvfp4: F1,
        mut launch_swiglu: F2,
        mut launch_qkv_opt: Option<FQKV>,
        mut launch_lm_head: FLM,
    ) -> Result<(), String>
    where
        F1: FnMut(
            CUstream,
            &Nvfp4WeightGpu,
            CUdeviceptr,
            CUdeviceptr,
            i32,
            i32,
            u32,
        ) -> Result<(), String>,
        F2: FnMut(
            CUstream,
            &Nvfp4WeightGpu,
            &Nvfp4WeightGpu,
            CUdeviceptr,
            CUdeviceptr,
            i32,
            i32,
            u32,
        ) -> Result<(), String>,
        FQKV: FnMut(
            CUstream,
            &Nvfp4WeightGpu,
            &Nvfp4WeightGpu,
            &Nvfp4WeightGpu,
            CUdeviceptr,
            CUdeviceptr,
            CUdeviceptr,
            CUdeviceptr,
            u32,
        ) -> Result<(), String>,
        FLM: FnMut(
            CUstream,
            &Nvfp4WeightGpu,
            CUdeviceptr,
            CUdeviceptr,
            i32,
            i32,
            u32,
        ) -> Result<Option<CUdeviceptr>, String>,
    {
        let b_u32 = DF2_BLOCK as u32;
        // 1. Raw (un-normalized) target embedding for [anchor, mask x 15]
        {
            let mut wp = target_embed.weight.ptr;
            let mut sp = target_embed.scale.ptr;
            let mut sc2 = target_embed.scale2;
            let mut anc = if use_indirect_meta {
                0
            } else {
                anchor_tok as i32
            };
            let mut msk = DF2_MASK_TOK as i32;
            let mut hp = self.df_h.ptr;
            let mut anc_opt: CUdeviceptr = if use_indirect_meta {
                self.batch_anchors_buf.ptr
            } else {
                0
            };
            let mut params: [*mut c_void; 7] = [
                (&mut wp as *mut CUdeviceptr).cast(),
                (&mut sp as *mut CUdeviceptr).cast(),
                (&mut sc2 as *mut f32).cast(),
                (&mut anc as *mut i32).cast(),
                (&mut msk as *mut i32).cast(),
                (&mut hp as *mut CUdeviceptr).cast(),
                (&mut anc_opt as *mut CUdeviceptr).cast(),
            ];
            unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        self.fns.block_embed_raw,
                        1,
                        b_u32,
                        1,
                        256,
                        1,
                        1,
                        0,
                        stream,
                        params.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "mg_df2_block_embed_raw_nvfp4",
                )?;
            }
        }

        let ctx_len_i32 = self.slot_ctx_len[slot] as i32;
        let kv_off = (slot * self.kv_slot_bytes) as u64;
        for (l, lw) in self.layers.iter().enumerate() {
            // 2a. input_layernorm -> df_z (F32)
            {
                let mut xp = self.df_h.ptr;
                let mut wp = lw.input_ln.ptr;
                let mut yf32 = self.df_z.ptr;
                let mut yf16: CUdeviceptr = 0;
                let mut params: [*mut c_void; 4] = [
                    (&mut xp as *mut CUdeviceptr).cast(),
                    (&mut wp as *mut CUdeviceptr).cast(),
                    (&mut yf32 as *mut CUdeviceptr).cast(),
                    (&mut yf16 as *mut CUdeviceptr).cast(),
                ];
                unsafe {
                    check_cu(
                        (ctx.api.cuLaunchKernel)(
                            self.fns.rmsnorm,
                            1,
                            b_u32,
                            1,
                            256,
                            1,
                            1,
                            0,
                            stream,
                            params.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "mg_df2_rmsnorm(input)",
                    )?;
                }
            }
            // 2b. attention_conv.kernel_projection: [16, 6656] -> df_dyn [16, 1664]
            self.launch_bf16_gemm(
                ctx,
                stream,
                lw.attn_conv_proj.ptr,
                self.df_z.ptr,
                self.df_dyn.ptr,
                DF2_DYN_DIM as i32,
                MG_D as i32,
                DF2_BLOCK as i32,
            )?;
            // 2c. pre-conv -> df_a_f16 [16, 6656]
            self.launch_conv_pre(
                ctx,
                stream,
                self.df_z.ptr,
                self.df_dyn.ptr,
                lw.attn_conv_base.ptr,
                self.df_a_f16.ptr,
            )?;
            // 2d. Q, K, V projections (single-quantization fused 192-CTA W4A4 QKV when supplied, `#1256`)
            if let Some(ref mut fqkv) = launch_qkv_opt {
                fqkv(
                    stream,
                    &lw.q_proj,
                    &lw.k_proj,
                    &lw.v_proj,
                    self.df_a_f16.ptr,
                    self.df_q.ptr,
                    self.df_k.ptr,
                    self.df_v.ptr,
                    b_u32,
                )?;
            } else {
                launch_nvfp4(
                    stream,
                    &lw.q_proj,
                    self.df_a_f16.ptr,
                    self.df_q.ptr,
                    DF2_Q_DIM as i32,
                    MG_D as i32,
                    b_u32,
                )?;
                launch_nvfp4(
                    stream,
                    &lw.k_proj,
                    self.df_a_f16.ptr,
                    self.df_k.ptr,
                    DF2_KV_DIM as i32,
                    MG_D as i32,
                    b_u32,
                )?;
                launch_nvfp4(
                    stream,
                    &lw.v_proj,
                    self.df_a_f16.ptr,
                    self.df_v.ptr,
                    DF2_KV_DIM as i32,
                    MG_D as i32,
                    b_u32,
                )?;
            }
            // 2e. Q/K norm + RoPE at `ctx_len + b`
            {
                let mut qp = self.df_q.ptr;
                let mut kp = self.df_k.ptr;
                let mut qnp = lw.q_norm.ptr;
                let mut knp = lw.k_norm.ptr;
                let mut pb = if use_indirect_meta { 0 } else { ctx_len_i32 };
                let mut pb_opt: CUdeviceptr = if use_indirect_meta {
                    self.batch_ctx_lens_buf.ptr
                } else {
                    0
                };
                let mut params: [*mut c_void; 6] = [
                    (&mut qp as *mut CUdeviceptr).cast(),
                    (&mut kp as *mut CUdeviceptr).cast(),
                    (&mut qnp as *mut CUdeviceptr).cast(),
                    (&mut knp as *mut CUdeviceptr).cast(),
                    (&mut pb as *mut i32).cast(),
                    (&mut pb_opt as *mut CUdeviceptr).cast(),
                ];
                unsafe {
                    check_cu(
                        (ctx.api.cuLaunchKernel)(
                            self.fns.block_qk_prep,
                            (DF2_HEADS + DF2_KV_HEADS) as u32,
                            b_u32,
                            1,
                            64,
                            1,
                            1,
                            0,
                            stream,
                            params.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "mg_df2_block_qk_prep",
                    )?;
                }
            }
            // 2f. Bidirectional SWA GQA-4 Tensor Core Split-KV attention -> df_attn_f16
            {
                let mut qp = self.df_q.ptr;
                let mut kcp = if use_indirect_meta {
                    self.kv_k[l].ptr
                } else {
                    self.kv_k[l].ptr + kv_off
                };
                let mut vcp = if use_indirect_meta {
                    self.kv_v[l].ptr
                } else {
                    self.kv_v[l].ptr + kv_off
                };
                let mut kbp = self.df_k.ptr;
                let mut vbp = self.df_v.ptr;
                let mut po = self.df_bidir_part_o.ptr;
                let mut pm = self.df_bidir_part_m.ptr;
                let mut pl = self.df_bidir_part_l.ptr;
                let mut cl = if use_indirect_meta { 0 } else { ctx_len_i32 };
                let mut splits = mg_df2_bidir_splits_v370_ir(1) as i32;
                let mut sids_opt: CUdeviceptr = if use_indirect_meta {
                    self.batch_slot_ids_buf.ptr
                } else {
                    0
                };
                let mut cls_opt: CUdeviceptr = if use_indirect_meta {
                    self.batch_ctx_lens_buf.ptr
                } else {
                    0
                };
                let mut n_slots_arg: i32 = 1;
                let mut part_params: [*mut c_void; 13] = [
                    (&mut qp as *mut CUdeviceptr).cast(),
                    (&mut kcp as *mut CUdeviceptr).cast(),
                    (&mut vcp as *mut CUdeviceptr).cast(),
                    (&mut kbp as *mut CUdeviceptr).cast(),
                    (&mut vbp as *mut CUdeviceptr).cast(),
                    (&mut po as *mut CUdeviceptr).cast(),
                    (&mut pm as *mut CUdeviceptr).cast(),
                    (&mut pl as *mut CUdeviceptr).cast(),
                    (&mut cl as *mut i32).cast(),
                    (&mut splits as *mut i32).cast(),
                    (&mut sids_opt as *mut CUdeviceptr).cast(),
                    (&mut cls_opt as *mut CUdeviceptr).cast(),
                    (&mut n_slots_arg as *mut i32).cast(),
                ];
                unsafe {
                    check_cu(
                        (ctx.api.cuLaunchKernel)(
                            self.fns.bidir_attn_tc,
                            DF2_KV_HEADS as u32,
                            splits as u32,
                            1,
                            128,
                            1,
                            1,
                            0,
                            stream,
                            part_params.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "mg_df2_bidir_attn_tc",
                    )?;
                }
                let mut op = self.df_attn_f16.ptr;
                let mut tot_b: i32 = DF2_BLOCK as i32;
                let mut merge_params: [*mut c_void; 6] = [
                    (&mut po as *mut CUdeviceptr).cast(),
                    (&mut pm as *mut CUdeviceptr).cast(),
                    (&mut pl as *mut CUdeviceptr).cast(),
                    (&mut op as *mut CUdeviceptr).cast(),
                    (&mut splits as *mut i32).cast(),
                    (&mut tot_b as *mut i32).cast(),
                ];
                unsafe {
                    check_cu(
                        (ctx.api.cuLaunchKernel)(
                            self.fns.bidir_attn_merge,
                            DF2_HEADS as u32,
                            b_u32,
                            1,
                            128,
                            1,
                            1,
                            0,
                            stream,
                            merge_params.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "mg_df2_bidir_attn_merge",
                    )?;
                }
            }
            // 2g. o_proj -> post-conv residual into df_h
            launch_nvfp4(
                stream,
                &lw.o_proj,
                self.df_attn_f16.ptr,
                self.df_branch.ptr,
                MG_D as i32,
                DF2_Q_DIM as i32,
                b_u32,
            )?;
            self.launch_conv_post(
                ctx,
                stream,
                self.df_branch.ptr,
                self.df_dyn.ptr,
                lw.attn_conv_base.ptr,
                self.df_h.ptr,
            )?;

            // 2h. post_attention_layernorm -> df_z
            {
                let mut xp = self.df_h.ptr;
                let mut wp = lw.post_attn_ln.ptr;
                let mut yf32 = self.df_z.ptr;
                let mut yf16: CUdeviceptr = 0;
                let mut params: [*mut c_void; 4] = [
                    (&mut xp as *mut CUdeviceptr).cast(),
                    (&mut wp as *mut CUdeviceptr).cast(),
                    (&mut yf32 as *mut CUdeviceptr).cast(),
                    (&mut yf16 as *mut CUdeviceptr).cast(),
                ];
                unsafe {
                    check_cu(
                        (ctx.api.cuLaunchKernel)(
                            self.fns.rmsnorm,
                            1,
                            b_u32,
                            1,
                            256,
                            1,
                            1,
                            0,
                            stream,
                            params.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "mg_df2_rmsnorm(post_attn)",
                    )?;
                }
            }
            // 2i. mlp_conv -> SwiGLU -> down_proj -> post-conv residual
            self.launch_bf16_gemm(
                ctx,
                stream,
                lw.mlp_conv_proj.ptr,
                self.df_z.ptr,
                self.df_dyn.ptr,
                DF2_DYN_DIM as i32,
                MG_D as i32,
                DF2_BLOCK as i32,
            )?;
            self.launch_conv_pre(
                ctx,
                stream,
                self.df_z.ptr,
                self.df_dyn.ptr,
                lw.mlp_conv_base.ptr,
                self.df_a_f16.ptr,
            )?;
            launch_swiglu(
                stream,
                &lw.mlp_gate,
                &lw.mlp_up,
                self.df_a_f16.ptr,
                self.df_mlp_mid_f16.ptr,
                MG_INTER as i32,
                MG_D as i32,
                b_u32,
            )?;
            launch_nvfp4(
                stream,
                &lw.mlp_down,
                self.df_mlp_mid_f16.ptr,
                self.df_branch.ptr,
                MG_D as i32,
                MG_INTER as i32,
                b_u32,
            )?;
            self.launch_conv_post(
                ctx,
                stream,
                self.df_branch.ptr,
                self.df_dyn.ptr,
                lw.mlp_conv_base.ptr,
                self.df_h.ptr,
            )?;
        }

        // 3. Final norm on rows 1..15 -> both df_z (F32 for hidden_proj) and df_a_f16 (FP16 for lm_head)
        {
            let mut xp = self.df_h.ptr + (MG_D * 4) as u64; // skip row 0 (anchor)
            let mut wp = self.norm.ptr;
            let mut yf32 = self.df_z.ptr;
            let mut yf16 = self.df_a_f16.ptr;
            let mut params: [*mut c_void; 4] = [
                (&mut xp as *mut CUdeviceptr).cast(),
                (&mut wp as *mut CUdeviceptr).cast(),
                (&mut yf32 as *mut CUdeviceptr).cast(),
                (&mut yf16 as *mut CUdeviceptr).cast(),
            ];
            unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        self.fns.rmsnorm,
                        1,
                        DF2_N_DRAFT as u32,
                        1,
                        256,
                        1,
                        1,
                        0,
                        stream,
                        params.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "mg_df2_rmsnorm(final)",
                )?;
            }
        }

        // 4. Target LM Head on 15 draft rows -> verify_logits[0..15, 202048]
        //    When cuBLASLt ran unscaled (#1273), `row_scales` holds `x0_gs` (untouched by BF16 hidden_proj)
        //    and is fused directly into `mg_df2_top16_part`, eliminating `mg_scale_rows_f32`!
        let lm_row_scales = launch_lm_head(
            stream,
            target_lm_head,
            self.df_a_f16.ptr,
            self.verify_logits.ptr,
            MG_VOCAB as i32,
            MG_D as i32,
            DF2_N_DRAFT as u32,
        )?;

        // 5. candidate_selector.hidden_projection: df_z [15, 6656] -> df_g [15, 256]
        self.launch_bf16_gemm(
            ctx,
            stream,
            self.hidden_proj.ptr,
            self.df_z.ptr,
            self.df_g.ptr,
            DF2_RANK as i32,
            MG_D as i32,
            DF2_N_DRAFT as i32,
        )?;

        // 6. Top-16 part + merge (with optional fused row scale from #1273)
        {
            let mut lgp = self.verify_logits.ptr;
            let mut pp = self.top16_part_buf.ptr;
            let mut rsp: CUdeviceptr = lm_row_scales.unwrap_or(0);
            let mut params: [*mut c_void; 3] = [
                (&mut lgp as *mut CUdeviceptr).cast(),
                (&mut pp as *mut CUdeviceptr).cast(),
                (&mut rsp as *mut CUdeviceptr).cast(),
            ];
            unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        self.fns.top16_part,
                        DF2_N_DRAFT as u32,
                        DF2_CHUNKS as u32,
                        1,
                        256,
                        1,
                        1,
                        0,
                        stream,
                        params.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "mg_df2_top16_part",
                )?;
            }
        }
        {
            let mut pp = self.top16_part_buf.ptr;
            let mut cp = self.cand_buf.ptr;
            let mut params: [*mut c_void; 2] = [
                (&mut pp as *mut CUdeviceptr).cast(),
                (&mut cp as *mut CUdeviceptr).cast(),
            ];
            unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        self.fns.top16_merge,
                        DF2_N_DRAFT as u32,
                        1,
                        1,
                        32,
                        1,
                        1,
                        0,
                        stream,
                        params.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "mg_df2_top16_merge",
                )?;
            }
        }

        // 7. Bilinear candidate selector -> draft_ids_buf[0..16]
        {
            let mut anc = if use_indirect_meta {
                0
            } else {
                anchor_tok as i32
            };
            let mut cp = self.cand_buf.ptr;
            let mut gp = self.df_g.ptr;
            let mut prp = self.pred_codebook.ptr;
            let mut sup = self.succ_codebook.ptr;
            let mut dp = self.draft_ids_buf.ptr;
            let mut anc_opt: CUdeviceptr = if use_indirect_meta {
                self.batch_anchors_buf.ptr
            } else {
                0
            };
            let mut n_draft_arg: i32 = DF2_N_DRAFT as i32;
            let mut probs_ptr: CUdeviceptr = self.draft_probs_buf.ptr;
            let mut null_tmeta: CUdeviceptr = 0;
            let mut null_tpar: CUdeviceptr = 0;
            let mut en_tree: i32 = 0;
            let mut params: [*mut c_void; 12] = [
                (&mut anc as *mut i32).cast(),
                (&mut cp as *mut CUdeviceptr).cast(),
                (&mut gp as *mut CUdeviceptr).cast(),
                (&mut prp as *mut CUdeviceptr).cast(),
                (&mut sup as *mut CUdeviceptr).cast(),
                (&mut dp as *mut CUdeviceptr).cast(),
                (&mut anc_opt as *mut CUdeviceptr).cast(),
                (&mut n_draft_arg as *mut i32).cast(),
                (&mut probs_ptr as *mut CUdeviceptr).cast(),
                (&mut null_tmeta as *mut CUdeviceptr).cast(),
                (&mut null_tpar as *mut CUdeviceptr).cast(),
                (&mut en_tree as *mut i32).cast(),
            ];
            unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        self.fns.select,
                        1,
                        1,
                        1,
                        512,
                        1,
                        1,
                        0,
                        stream,
                        params.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "mg_df2_select",
                )?;
            }
        }
        Ok(())
    }

    /// Batched multi-slot 5L DFlash-2 drafter: reads all 5 drafter layers & `lm_head` ONCE
    /// across all `C = slots.len()` active slots (`B_df = C * 16`), writing `C * verify_k`
    /// drafted token IDs (`[anchor_i, d1..d_{verify_k-1}]`) directly into `out_tok_ids_ptr`!
    #[allow(clippy::too_many_arguments)]
    pub fn draft_block_batch<F1, F2, FLM>(
        &self,
        ctx: &Arc<CudaContextHandle>,
        stream: CUstream,
        slots: &[usize],
        anchors: &[u32],
        verify_k: usize,
        logits_scratch_ptr: CUdeviceptr, // >= C * (verify_k - 1) * MG_VOCAB * 4
        out_tok_ids_ptr: CUdeviceptr,    // >= C * verify_k * 4
        enable_tree: bool,
        target_embed: &Nvfp4WeightGpu,
        target_lm_head: &Nvfp4WeightGpu,
        mut launch_nvfp4: F1,
        mut launch_swiglu: F2,
        mut launch_lm_head: FLM,
    ) -> Result<(), String>
    where
        F1: FnMut(
            CUstream,
            &Nvfp4WeightGpu,
            CUdeviceptr,
            CUdeviceptr,
            i32,
            i32,
            u32,
        ) -> Result<(), String>,
        F2: FnMut(
            CUstream,
            &Nvfp4WeightGpu,
            &Nvfp4WeightGpu,
            CUdeviceptr,
            CUdeviceptr,
            i32,
            i32,
            u32,
        ) -> Result<(), String>,
        FLM: FnMut(
            CUstream,
            &Nvfp4WeightGpu,
            CUdeviceptr,
            CUdeviceptr,
            i32,
            i32,
            u32,
        ) -> Result<Option<CUdeviceptr>, String>,
    {
        let n_slots = slots.len();
        if !mg_df2_valid_slot_count_v370_ir(n_slots as u64, self.max_slots as u64) {
            return Err(format!("draft_block_batch: invalid n_slots={n_slots}"));
        }
        let n_draft = verify_k - 1; // 15 (C<=4), 7 (C<=8), or 3 (C<=16)
        let b_df = (n_slots * DF2_BLOCK) as u32;
        let n_draft_tot = (n_slots * n_draft) as u32;

        let mut anc_arr = [0i32; DF2_BLOCK];
        let mut sids_arr = [0i32; DF2_BLOCK];
        let mut cl_arr = [0i32; DF2_BLOCK];
        for i in 0..n_slots {
            anc_arr[i] = anchors[i] as i32;
            sids_arr[i] = slots[i] as i32;
            cl_arr[i] = self.slot_ctx_len[slots[i]] as i32;
        }
        let s_bytes = n_slots * 4;
        unsafe {
            self.batch_anchors_buf
                .copy_from_host_bytes_fenced(core::slice::from_raw_parts(
                    anc_arr.as_ptr().cast::<u8>(),
                    s_bytes,
                ))?;
            self.batch_slot_ids_buf
                .copy_from_host_bytes_fenced(core::slice::from_raw_parts(
                    sids_arr.as_ptr().cast::<u8>(),
                    s_bytes,
                ))?;
            self.batch_ctx_lens_buf
                .copy_from_host_bytes_fenced(core::slice::from_raw_parts(
                    cl_arr.as_ptr().cast::<u8>(),
                    s_bytes,
                ))?;
        }

        // 1. Raw target embedding for all `n_slots * 16` rows
        {
            let mut wp = target_embed.weight.ptr;
            let mut sp = target_embed.scale.ptr;
            let mut sc2 = target_embed.scale2;
            let mut anc: i32 = 0;
            let mut msk = DF2_MASK_TOK as i32;
            let mut hp = self.df_h.ptr;
            let mut anc_ptr = self.batch_anchors_buf.ptr;
            let mut params: [*mut c_void; 7] = [
                (&mut wp as *mut CUdeviceptr).cast(),
                (&mut sp as *mut CUdeviceptr).cast(),
                (&mut sc2 as *mut f32).cast(),
                (&mut anc as *mut i32).cast(),
                (&mut msk as *mut i32).cast(),
                (&mut hp as *mut CUdeviceptr).cast(),
                (&mut anc_ptr as *mut CUdeviceptr).cast(),
            ];
            unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        self.fns.block_embed_raw,
                        1,
                        b_df,
                        1,
                        256,
                        1,
                        1,
                        0,
                        stream,
                        params.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "mg_df2_block_embed_raw_nvfp4(batch)",
                )?;
            }
        }

        // 2. 5 drafter layers — reading all 5 layers' weights ONCE across all C slots!
        let bidir_splits = mg_df2_bidir_splits_v370_ir(n_slots as u64) as i32;
        for (l, lw) in self.layers.iter().enumerate() {
            {
                let mut xp = self.df_h.ptr;
                let mut wp = lw.input_ln.ptr;
                let mut yf32 = self.df_z.ptr;
                let mut yf16: CUdeviceptr = 0;
                let mut params: [*mut c_void; 4] = [
                    (&mut xp as *mut CUdeviceptr).cast(),
                    (&mut wp as *mut CUdeviceptr).cast(),
                    (&mut yf32 as *mut CUdeviceptr).cast(),
                    (&mut yf16 as *mut CUdeviceptr).cast(),
                ];
                unsafe {
                    check_cu(
                        (ctx.api.cuLaunchKernel)(
                            self.fns.rmsnorm,
                            1,
                            b_df,
                            1,
                            256,
                            1,
                            1,
                            0,
                            stream,
                            params.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "mg_df2_rmsnorm(input_batch)",
                    )?;
                }
            }
            self.launch_bf16_gemm(
                ctx,
                stream,
                lw.attn_conv_proj.ptr,
                self.df_z.ptr,
                self.df_dyn.ptr,
                DF2_DYN_DIM as i32,
                MG_D as i32,
                b_df as i32,
            )?;
            self.launch_conv_pre_b(
                ctx,
                stream,
                self.df_z.ptr,
                self.df_dyn.ptr,
                lw.attn_conv_base.ptr,
                self.df_a_f16.ptr,
                b_df,
            )?;
            launch_nvfp4(
                stream,
                &lw.q_proj,
                self.df_a_f16.ptr,
                self.df_q.ptr,
                DF2_Q_DIM as i32,
                MG_D as i32,
                b_df,
            )?;
            launch_nvfp4(
                stream,
                &lw.k_proj,
                self.df_a_f16.ptr,
                self.df_k.ptr,
                DF2_KV_DIM as i32,
                MG_D as i32,
                b_df,
            )?;
            launch_nvfp4(
                stream,
                &lw.v_proj,
                self.df_a_f16.ptr,
                self.df_v.ptr,
                DF2_KV_DIM as i32,
                MG_D as i32,
                b_df,
            )?;
            {
                let mut qp = self.df_q.ptr;
                let mut kp = self.df_k.ptr;
                let mut qnp = lw.q_norm.ptr;
                let mut knp = lw.k_norm.ptr;
                let mut pb: i32 = 0;
                let mut pbs = self.batch_ctx_lens_buf.ptr;
                let mut params: [*mut c_void; 6] = [
                    (&mut qp as *mut CUdeviceptr).cast(),
                    (&mut kp as *mut CUdeviceptr).cast(),
                    (&mut qnp as *mut CUdeviceptr).cast(),
                    (&mut knp as *mut CUdeviceptr).cast(),
                    (&mut pb as *mut i32).cast(),
                    (&mut pbs as *mut CUdeviceptr).cast(),
                ];
                unsafe {
                    check_cu(
                        (ctx.api.cuLaunchKernel)(
                            self.fns.block_qk_prep,
                            (DF2_HEADS + DF2_KV_HEADS) as u32,
                            b_df,
                            1,
                            64,
                            1,
                            1,
                            0,
                            stream,
                            params.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "mg_df2_block_qk_prep(batch)",
                    )?;
                }
            }
            {
                let mut qp = self.df_q.ptr;
                let mut kcp = self.kv_k[l].ptr;
                let mut vcp = self.kv_v[l].ptr;
                let mut kbp = self.df_k.ptr;
                let mut vbp = self.df_v.ptr;
                let mut po = self.df_bidir_part_o.ptr;
                let mut pm = self.df_bidir_part_m.ptr;
                let mut pl = self.df_bidir_part_l.ptr;
                let mut cl: i32 = 0;
                let mut splits = bidir_splits;
                let mut sids = self.batch_slot_ids_buf.ptr;
                let mut cls = self.batch_ctx_lens_buf.ptr;
                let mut ns_arg = n_slots as i32;
                let mut part_params: [*mut c_void; 13] = [
                    (&mut qp as *mut CUdeviceptr).cast(),
                    (&mut kcp as *mut CUdeviceptr).cast(),
                    (&mut vcp as *mut CUdeviceptr).cast(),
                    (&mut kbp as *mut CUdeviceptr).cast(),
                    (&mut vbp as *mut CUdeviceptr).cast(),
                    (&mut po as *mut CUdeviceptr).cast(),
                    (&mut pm as *mut CUdeviceptr).cast(),
                    (&mut pl as *mut CUdeviceptr).cast(),
                    (&mut cl as *mut i32).cast(),
                    (&mut splits as *mut i32).cast(),
                    (&mut sids as *mut CUdeviceptr).cast(),
                    (&mut cls as *mut CUdeviceptr).cast(),
                    (&mut ns_arg as *mut i32).cast(),
                ];
                unsafe {
                    check_cu(
                        (ctx.api.cuLaunchKernel)(
                            self.fns.bidir_attn_tc,
                            DF2_KV_HEADS as u32,
                            splits as u32,
                            n_slots as u32,
                            128,
                            1,
                            1,
                            0,
                            stream,
                            part_params.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "mg_df2_bidir_attn_tc(batch)",
                    )?;
                }
                let mut op = self.df_attn_f16.ptr;
                let mut tot_b = b_df as i32;
                let mut merge_params: [*mut c_void; 6] = [
                    (&mut po as *mut CUdeviceptr).cast(),
                    (&mut pm as *mut CUdeviceptr).cast(),
                    (&mut pl as *mut CUdeviceptr).cast(),
                    (&mut op as *mut CUdeviceptr).cast(),
                    (&mut splits as *mut i32).cast(),
                    (&mut tot_b as *mut i32).cast(),
                ];
                unsafe {
                    check_cu(
                        (ctx.api.cuLaunchKernel)(
                            self.fns.bidir_attn_merge,
                            DF2_HEADS as u32,
                            b_df,
                            1,
                            128,
                            1,
                            1,
                            0,
                            stream,
                            merge_params.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "mg_df2_bidir_attn_merge(batch)",
                    )?;
                }
            }
            launch_nvfp4(
                stream,
                &lw.o_proj,
                self.df_attn_f16.ptr,
                self.df_branch.ptr,
                MG_D as i32,
                DF2_Q_DIM as i32,
                b_df,
            )?;
            self.launch_conv_post_b(
                ctx,
                stream,
                self.df_branch.ptr,
                self.df_dyn.ptr,
                lw.attn_conv_base.ptr,
                self.df_h.ptr,
                b_df,
            )?;
            {
                let mut xp = self.df_h.ptr;
                let mut wp = lw.post_attn_ln.ptr;
                let mut yf32 = self.df_z.ptr;
                let mut yf16: CUdeviceptr = 0;
                let mut params: [*mut c_void; 4] = [
                    (&mut xp as *mut CUdeviceptr).cast(),
                    (&mut wp as *mut CUdeviceptr).cast(),
                    (&mut yf32 as *mut CUdeviceptr).cast(),
                    (&mut yf16 as *mut CUdeviceptr).cast(),
                ];
                unsafe {
                    check_cu(
                        (ctx.api.cuLaunchKernel)(
                            self.fns.rmsnorm,
                            1,
                            b_df,
                            1,
                            256,
                            1,
                            1,
                            0,
                            stream,
                            params.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "mg_df2_rmsnorm(post_attn_batch)",
                    )?;
                }
            }
            self.launch_bf16_gemm(
                ctx,
                stream,
                lw.mlp_conv_proj.ptr,
                self.df_z.ptr,
                self.df_dyn.ptr,
                DF2_DYN_DIM as i32,
                MG_D as i32,
                b_df as i32,
            )?;
            self.launch_conv_pre_b(
                ctx,
                stream,
                self.df_z.ptr,
                self.df_dyn.ptr,
                lw.mlp_conv_base.ptr,
                self.df_a_f16.ptr,
                b_df,
            )?;
            launch_swiglu(
                stream,
                &lw.mlp_gate,
                &lw.mlp_up,
                self.df_a_f16.ptr,
                self.df_mlp_mid_f16.ptr,
                MG_INTER as i32,
                MG_D as i32,
                b_df,
            )?;
            launch_nvfp4(
                stream,
                &lw.mlp_down,
                self.df_mlp_mid_f16.ptr,
                self.df_branch.ptr,
                MG_D as i32,
                MG_INTER as i32,
                b_df,
            )?;
            self.launch_conv_post_b(
                ctx,
                stream,
                self.df_branch.ptr,
                self.df_dyn.ptr,
                lw.mlp_conv_base.ptr,
                self.df_h.ptr,
                b_df,
            )?;
        }

        // 3. Final norm + pack ONLY the `n_draft = verify_k - 1` draft rows per slot (`<= 60` rows!)
        {
            let mut xp = self.df_h.ptr;
            let mut wp = self.norm.ptr;
            let mut yf32 = self.df_z.ptr;
            let mut yf16 = self.df_a_f16.ptr;
            let mut nd = n_draft as i32;
            let mut params: [*mut c_void; 5] = [
                (&mut xp as *mut CUdeviceptr).cast(),
                (&mut wp as *mut CUdeviceptr).cast(),
                (&mut yf32 as *mut CUdeviceptr).cast(),
                (&mut yf16 as *mut CUdeviceptr).cast(),
                (&mut nd as *mut i32).cast(),
            ];
            unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        self.fns.final_norm_pack,
                        1,
                        n_draft_tot,
                        1,
                        256,
                        1,
                        1,
                        0,
                        stream,
                        params.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "mg_df2_final_norm_pack",
                )?;
            }
        }

        // 4. Target LM Head ONCE across all `n_draft_tot <= 60` rows!
        let lm_row_scales = launch_lm_head(
            stream,
            target_lm_head,
            self.df_a_f16.ptr,
            logits_scratch_ptr,
            MG_VOCAB as i32,
            MG_D as i32,
            n_draft_tot,
        )?;

        // 5. hidden_projection ONCE
        self.launch_bf16_gemm(
            ctx,
            stream,
            self.hidden_proj.ptr,
            self.df_z.ptr,
            self.df_g.ptr,
            DF2_RANK as i32,
            MG_D as i32,
            n_draft_tot as i32,
        )?;

        // 6. Top-16 part + merge across all `n_draft_tot` rows (with fused row scale from #1273)
        {
            let mut lgp = logits_scratch_ptr;
            let mut pp = self.top16_part_buf.ptr;
            let mut rsp: CUdeviceptr = lm_row_scales.unwrap_or(0);
            let mut params: [*mut c_void; 3] = [
                (&mut lgp as *mut CUdeviceptr).cast(),
                (&mut pp as *mut CUdeviceptr).cast(),
                (&mut rsp as *mut CUdeviceptr).cast(),
            ];
            unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        self.fns.top16_part,
                        n_draft_tot,
                        DF2_CHUNKS as u32,
                        1,
                        256,
                        1,
                        1,
                        0,
                        stream,
                        params.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "mg_df2_top16_part(batch)",
                )?;
            }
        }
        {
            let mut pp = self.top16_part_buf.ptr;
            let mut cp = self.cand_buf.ptr;
            let mut params: [*mut c_void; 2] = [
                (&mut pp as *mut CUdeviceptr).cast(),
                (&mut cp as *mut CUdeviceptr).cast(),
            ];
            unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        self.fns.top16_merge,
                        n_draft_tot,
                        1,
                        1,
                        32,
                        1,
                        1,
                        0,
                        stream,
                        params.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "mg_df2_top16_merge(batch)",
                )?;
            }
        }

        // 7. Bilinear candidate selector (1 CTA per slot!) -> writes directly into `out_tok_ids_ptr`!
        {
            let mut anc: i32 = 0;
            let mut cp = self.cand_buf.ptr;
            let mut gp = self.df_g.ptr;
            let mut prp = self.pred_codebook.ptr;
            let mut sup = self.succ_codebook.ptr;
            let mut dp = out_tok_ids_ptr;
            let mut anc_ptr = self.batch_anchors_buf.ptr;
            let mut nd = n_draft as i32;
            let mut null_probs: CUdeviceptr = 0;
            let mut tmeta_ptr: CUdeviceptr = self.tree_meta_buf.ptr;
            let mut tpar_ptr: CUdeviceptr = self.tree_parent_buf.ptr;
            let mut en_tree: i32 = i32::from(enable_tree);
            let mut params: [*mut c_void; 12] = [
                (&mut anc as *mut i32).cast(),
                (&mut cp as *mut CUdeviceptr).cast(),
                (&mut gp as *mut CUdeviceptr).cast(),
                (&mut prp as *mut CUdeviceptr).cast(),
                (&mut sup as *mut CUdeviceptr).cast(),
                (&mut dp as *mut CUdeviceptr).cast(),
                (&mut anc_ptr as *mut CUdeviceptr).cast(),
                (&mut nd as *mut i32).cast(),
                (&mut null_probs as *mut CUdeviceptr).cast(),
                (&mut tmeta_ptr as *mut CUdeviceptr).cast(),
                (&mut tpar_ptr as *mut CUdeviceptr).cast(),
                (&mut en_tree as *mut i32).cast(),
            ];
            unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        self.fns.select,
                        n_slots as u32,
                        1,
                        1,
                        512,
                        1,
                        1,
                        0,
                        stream,
                        params.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "mg_df2_select(batch)",
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_bf16_gemm(
        &self,
        ctx: &Arc<CudaContextHandle>,
        stream: CUstream,
        w_ptr: CUdeviceptr,
        x_ptr: CUdeviceptr,
        y_ptr: CUdeviceptr,
        m: i32,
        k: i32,
        b: i32,
    ) -> Result<(), String> {
        let mut wp = w_ptr;
        let mut xp = x_ptr;
        let mut yp = y_ptr;
        let mut ma = m;
        let mut ka = k;
        let mut ba = b;
        // Split-K double-buffered bank-conflict-free BF16 GEMM (`cp.async.cg` + 2-stage SMEM):
        // Uses `mg_df2_bf16_gemm_splitk` for ALL `b` when `K % 64 == 0`:
        // - `split_k > 1` writes partials to `df_bf16_part` (cap `MG_DF2_BF16_PART_CAP_SSOT` = 346,112 f32) + reduce;
        // - `split_k == 1` writes directly to `y_ptr` with ZERO reduce launch (3x faster than `b4`!).
        let use_splitk_kernel = mg_df2_bf16_use_splitk_v370_ir(k as u64);
        let split_k = mg_df2_bf16_splitk_v370_ir(m as u64, k as u64, b as u64) as i32;
        if use_splitk_kernel {
            let mut out_p = if !mg_is_single_row_1236_ir(split_k as u64) {
                self.df_bf16_part.ptr
            } else {
                yp
            };
            let mut sk = split_k;
            let mut params: [*mut c_void; 7] = [
                (&mut wp as *mut CUdeviceptr).cast(),
                (&mut xp as *mut CUdeviceptr).cast(),
                (&mut out_p as *mut CUdeviceptr).cast(),
                (&mut ma as *mut i32).cast(),
                (&mut ka as *mut i32).cast(),
                (&mut ba as *mut i32).cast(),
                (&mut sk as *mut i32).cast(),
            ];
            unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        self.fns.bf16_gemm_splitk,
                        (m as u32).div_ceil(32),
                        (b as u32).div_ceil(16),
                        split_k as u32,
                        128,
                        1,
                        1,
                        0,
                        stream,
                        params.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "mg_df2_bf16_gemm_splitk",
                )?;
            }
            if mg_is_single_row_1236_ir(split_k as u64) {
                return Ok(());
            }
            let mut part = self.df_bf16_part.ptr;
            let mut red_params: [*mut c_void; 5] = [
                (&mut part as *mut CUdeviceptr).cast(),
                (&mut yp as *mut CUdeviceptr).cast(),
                (&mut ma as *mut i32).cast(),
                (&mut ba as *mut i32).cast(),
                (&mut sk as *mut i32).cast(),
            ];
            return unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        self.fns.bf16_gemm_reduce,
                        (m as u32).div_ceil(256),
                        b as u32,
                        1,
                        256,
                        1,
                        1,
                        0,
                        stream,
                        red_params.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "mg_df2_bf16_gemm_reduce",
                )
            };
        }
        let mut params: [*mut c_void; 6] = [
            (&mut wp as *mut CUdeviceptr).cast(),
            (&mut xp as *mut CUdeviceptr).cast(),
            (&mut yp as *mut CUdeviceptr).cast(),
            (&mut ma as *mut i32).cast(),
            (&mut ka as *mut i32).cast(),
            (&mut ba as *mut i32).cast(),
        ];
        unsafe {
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    self.fns.bf16_gemm_b4,
                    (m as u32).div_ceil(32),
                    (b as u32).div_ceil(16),
                    1,
                    128,
                    1,
                    1,
                    0,
                    stream,
                    params.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "mg_df2_bf16_gemm_b4",
            )
        }
    }

    fn launch_conv_pre(
        &self,
        ctx: &Arc<CudaContextHandle>,
        stream: CUstream,
        z_ptr: CUdeviceptr,
        dyn_ptr: CUdeviceptr,
        base_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
    ) -> Result<(), String> {
        self.launch_conv_pre_b(
            ctx,
            stream,
            z_ptr,
            dyn_ptr,
            base_ptr,
            out_ptr,
            DF2_BLOCK as u32,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_conv_pre_b(
        &self,
        ctx: &Arc<CudaContextHandle>,
        stream: CUstream,
        z_ptr: CUdeviceptr,
        dyn_ptr: CUdeviceptr,
        base_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        b_rows: u32,
    ) -> Result<(), String> {
        let mut zp = z_ptr;
        let mut dp = dyn_ptr;
        let mut bp = base_ptr;
        let mut op = out_ptr;
        let mut params: [*mut c_void; 4] = [
            (&mut zp as *mut CUdeviceptr).cast(),
            (&mut dp as *mut CUdeviceptr).cast(),
            (&mut bp as *mut CUdeviceptr).cast(),
            (&mut op as *mut CUdeviceptr).cast(),
        ];
        unsafe {
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    self.fns.conv2_pre_f16,
                    (MG_D as u32).div_ceil(256),
                    b_rows,
                    1,
                    256,
                    1,
                    1,
                    0,
                    stream,
                    params.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "mg_df2_conv2_pre_f16",
            )
        }
    }

    fn launch_conv_post(
        &self,
        ctx: &Arc<CudaContextHandle>,
        stream: CUstream,
        z_ptr: CUdeviceptr,
        dyn_ptr: CUdeviceptr,
        base_ptr: CUdeviceptr,
        x_ptr: CUdeviceptr,
    ) -> Result<(), String> {
        self.launch_conv_post_b(
            ctx,
            stream,
            z_ptr,
            dyn_ptr,
            base_ptr,
            x_ptr,
            DF2_BLOCK as u32,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_conv_post_b(
        &self,
        ctx: &Arc<CudaContextHandle>,
        stream: CUstream,
        z_ptr: CUdeviceptr,
        dyn_ptr: CUdeviceptr,
        base_ptr: CUdeviceptr,
        x_ptr: CUdeviceptr,
        b_rows: u32,
    ) -> Result<(), String> {
        let mut zp = z_ptr;
        let mut dp = dyn_ptr;
        let mut bp = base_ptr;
        let mut xp = x_ptr;
        let mut params: [*mut c_void; 4] = [
            (&mut zp as *mut CUdeviceptr).cast(),
            (&mut dp as *mut CUdeviceptr).cast(),
            (&mut bp as *mut CUdeviceptr).cast(),
            (&mut xp as *mut CUdeviceptr).cast(),
        ];
        unsafe {
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    self.fns.conv2_post_res,
                    (MG_D as u32).div_ceil(256),
                    b_rows,
                    1,
                    256,
                    1,
                    1,
                    0,
                    stream,
                    params.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "mg_df2_conv2_post_res",
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn df2_prefill_skip_preserves_every_last_ring_write_1235() {
        let cbs: Vec<usize> = (64..=1024).step_by(64).collect();
        let mut lens = vec![
            1, 16, 165, 512, 1024, 2047, 2048, 2049, 2111, 2112, 2113, 3135, 3136, 3137, 16_384,
            65_536, 131_072,
        ];
        for k in [1usize, 2, 3, 4, 8, 16] {
            for cb in [64usize, 512, 1024] {
                let base = k * cb;
                lens.push(base.saturating_sub(1));
                lens.push(base);
                lens.push(base + 1);
                let b2 = DF2_SWA_RING + base;
                lens.push(b2.saturating_sub(1));
                lens.push(b2);
                lens.push(b2 + 1);
            }
        }
        lens.sort_unstable();
        lens.dedup();
        assert_eq!(
            MuseGlimmerDflash2Gpu::prefill_skip_end(16_384, 1024),
            13_312
        );
        assert_eq!(
            MuseGlimmerDflash2Gpu::prefill_skip_end(65_536, 1024),
            62_464
        );
        assert_eq!(MuseGlimmerDflash2Gpu::prefill_skip_end(2112, 1024), 0);
        assert_eq!(MuseGlimmerDflash2Gpu::prefill_skip_end(2113, 1024), 0);
        assert_eq!(MuseGlimmerDflash2Gpu::prefill_skip_end(165, 1024), 0);
        for &cb in &cbs {
            for &len in &lens {
                let skip = MuseGlimmerDflash2Gpu::prefill_skip_end(len, cb);
                assert_eq!(skip % cb, 0);
                assert!(skip <= len);
                if len <= DF2_SWA_RING {
                    assert_eq!(skip, 0);
                }
                let mut ref_last = [-1isize; DF2_SWA_RING];
                let mut opt_last = [-1isize; DF2_SWA_RING];
                let mut off = 0usize;
                while off < len {
                    let chunk = (len - off).min(cb);
                    for p in off..off + chunk {
                        ref_last[p % DF2_SWA_RING] = p as isize;
                    }
                    if !(skip > 0 && off + chunk <= skip) {
                        for p in off..off + chunk {
                            opt_last[p % DF2_SWA_RING] = p as isize;
                        }
                    }
                    off += chunk;
                }
                assert_eq!(
                    ref_last, opt_last,
                    "mismatch for len={len} cb={cb} skip={skip}"
                );
            }
        }
    }
}
