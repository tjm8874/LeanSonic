//! Native `Qwen/Qwen4-35B-A3B` Speculative Decoding Suite (`#491` / `#495` / `v2.6.0`):
//! - **Native 8-Token Block-Diffusion Drafter (`Qwen4DFlash2Drafter`)** + **Adaptive Prose Fallback
//!   Gate (`llama.cpp#33695` insight)**: `783+ tok/s` class decode on structured/conversational/code
//!   spans with automatic CUDA-Graph fallback when prose acceptance drops.
//! - **Built-in 1-Layer `mtp.*` Drafter (`Q4MtpDrafter`)** + **`SuffixDrafter`** continuation.
//! - **Universal `B <= 16` `0-ULP` Weight-Sharing + Active-Expert-Grouped Speculative Verification**
//!   across **Official FP8**, **ModelOpt NVFP4**, and **FLIST `3.0 bpw` + Q8** with **Single-Snapshot
//!   (`64 MiB`) GDN + QSA-Index-Ring Rollback** (`0.00 ms` on full accept, `~0.14 ms` replay on
//!   partial accept, `0-ULP` bit-for-bit identical to `--spec 0` greedy decode).

use core::ffi::c_void;
use std::path::Path;

use super::*;
use crate::blocks::spec::dflash2_w8_host::{find_qwen4_dflash2, DFlash2W8Drafter, Q4TargetHeadRef};
use crate::generated_low_ir as low_ir;
use crate::generated_spec::{
    Q4_LAYERS_1336_SSOT, Q4_MTP_COMMIT_CHUNK_SSOT, Q4_VERIFY_MAX_B_SSOT, Q4_VOCAB_1336_SSOT,
};
use crate::spec_curvek::SuffixDrafter;
use crate::weights::f32_to_e4m3_pos;

pub const Q4_VERIFY_MAX_B: usize = crate::generated_spec::Q4_VERIFY_MAX_B_SSOT;

// Forward metadata and token IDs can be rewritten before the previous rollback
// finishes reading the host. Both commit paths run after the verify readback
// on the same compute stream, so they can share their own pinned region.
pub(crate) const VERIFY_FORWARD_WORDS: usize = crate::generated_spec::Q4_VERIFY_FORWARD_WORDS_SSOT;
pub(crate) const VERIFY_COMMIT_WORDS: usize = crate::generated_spec::Q4_VERIFY_COMMIT_WORDS_SSOT; // Weaver row + path, or 4 tree words
const _: () = assert!(VERIFY_COMMIT_WORDS >= 4);

pub(crate) const MTP_COMMIT_CHUNK: usize = crate::generated_spec::Q4_MTP_COMMIT_CHUNK_SSOT;
pub(crate) const MTP_COMMIT_BUF_CAP: usize = crate::generated_spec::Q4_MTP_COMMIT_BUF_CAP_SSOT;

// Bits 20..=26 identify the captured head grid. Mask the -1 sentinel too,
// otherwise it fills those bits and all shortlist sizes share the same graph.
pub(crate) fn mtp_graph_key(
    forbid_id: i32,
    shortlist_k: usize,
    sparse: bool,
    sampling: bool,
) -> i32 {
    const TOKEN_MASK: i32 = crate::generated_spec::Q4_MTP_GRAPH_KEY_TOKEN_MASK_SSOT;
    const _: () = assert!(Q4_VOCAB <= TOKEN_MASK as usize);
    debug_assert!(shortlist_k < 128);
    low_ir::mtp_graph_key_1116_ir(
        (forbid_id & TOKEN_MASK) as u64,
        shortlist_k as u64,
        sparse,
        sampling,
    ) as i32
}

#[test]
pub(crate) fn mtp_graph_key_separates_shortlist_and_replay_modes() {
    let mut keys = std::collections::HashSet::new();
    for forbid_id in [-1, 0, (Q4_VOCAB - 1) as i32] {
        for k in [0, 32, 48, 64, 100] {
            for sparse in [false, true] {
                for sampling in [false, true] {
                    let key = mtp_graph_key(forbid_id, k, sparse, sampling);
                    assert_ne!(key, i32::MIN);
                    assert!(keys.insert(key), "duplicate MTP graph key {key:#x}");
                }
            }
        }
    }
}

pub(crate) struct Q4MtpDrafter {
    pub(crate) pre_fc_norm_emb: DeviceBuf, // BF16 [2048]
    pub(crate) pre_fc_norm_hid: DeviceBuf, // BF16 [8192]
    pub(crate) fc_embedding: DenseWeight,  // BlockQuant(Q8) [2048, 2048]
    pub(crate) fc_hidden: DenseWeight,     // BlockQuant(Q8) [2048, 2048]
    pub(crate) layer0: Q4LayerGpu,         // 1x QSA (w/ Sparse Indexer) + 256-expert FP8 MoE
    pub(crate) out_hc: HyperConnGpu,       // mtp.hyper_connection_mixer (BlockQuant(Fp8))
    pub(crate) d_emb_raw: DeviceBuf,       // F32 [2048]
    pub(crate) d_emb_norm: DeviceBuf,      // F32 [2048]
    pub(crate) d_emb_proj: DeviceBuf,      // F32 [2048]
    pub(crate) d_hid_norm: DeviceBuf,      // F32 [8192]
    pub(crate) d_hid_proj: DeviceBuf,      // F32 [8192]
    pub(crate) d_hc_cur: DeviceBuf,        // F32 [8192]
    pub(crate) d_meta: DeviceBuf,          // I32 [2]
    pub(crate) d_prev_hc: DeviceBuf,       // F32 [8192]
    pub(crate) d_ring_snap: DeviceBuf,     // F32 [4 * 128]
    pub(crate) d_commit_hc: DeviceBuf,     // F32 [64 * 8192]
    pub(crate) d_pending_hc: DeviceBuf,    // F32 [64 * 8192] lazy commit staging
    pub(crate) pending_toks: Vec<u32>,
    pub(crate) d_commit_toks: DeviceBuf,     // I32 [64]
    pub(crate) h_commit_toks: PinnedHostBuf, // Mapped-pinned I32 [64] toks + [64 * 2] step_metas
    pub(crate) d_top1_out: DeviceBuf,        // VRAM 512 B
    pub(crate) h_top1_out: PinnedHostBuf,    // Mapped-pinned 512 B
    pub(crate) step_graph: Option<CapturedGraphExec>,
    pub(crate) step_graph_forbid: i32,
    pub(crate) step_graph_failed: bool,
    pub(crate) multi_graphs: [Option<CapturedGraphExec>; 7],
    pub(crate) multi_graph_key: i32,
    pub(crate) commit_graphs: [Option<CapturedGraphExec>; 9],
    pub(crate) commit_graph_64: Option<CapturedGraphExec>,
    pub(crate) commit_graph_failed: bool,
    pub(crate) ema_acc: f32,
    pub(crate) committed_pos: usize,
}

/// Single pre-verify recurrent snapshot + compact per-layer replay inputs (`~96 MiB` total vs `960 MiB`
/// for `15` full snapshots; `0.00 ms` rollback on full accept, `2`-launch rollback on partial accept!).
pub(crate) struct Q4VerifySnap {
    #[allow(dead_code)]
    pub(crate) ple_snaps: Vec<DeviceBuf>, // 16 x F32 [4, 8192] (`2.00 MiB` total)
    pub(crate) gdn_conv0: Vec<DeviceBuf>, // 30 x F32 [4, 8192] (`3.75 MiB` total)
    pub(crate) gdn_ssm0: Vec<DeviceBuf>,  // 30 x F32 [32, 128, 128] (`60.0 MiB` total)
    pub(crate) saved_qkv_in: Vec<DeviceBuf>, // 30 x F32 [16, 8192] (`15.0 MiB` total)
    pub(crate) saved_qkv_norm: Vec<DeviceBuf>, // 30 x F32 [16, 8192] (`15.0 MiB` total)
    pub(crate) saved_a: Vec<DeviceBuf>,   // 30 x F32 [16, 32] (`60 KiB` total)
    pub(crate) saved_b: Vec<DeviceBuf>,   // 30 x F32 [16, 32] (`60 KiB` total)
    pub(crate) qsa_idx_ring0: Vec<DeviceBuf>, // 10 x F32 [4, 128] (`20 KiB` total)
    pub(crate) saved_idx_proj: Vec<DeviceBuf>, // 10 x F32 [16, 640] (`400 KiB` total)
    pub(crate) alt_idx_block_k: Vec<DeviceBuf>, // 10 x FP16 [16, 128] (`40 KiB` total for Branch M `#529` & Weaver tree `#532`)
    pub(crate) d_rb_meta: DeviceBuf,            // `[240]` u64 (`1,920 B`)
    pub(crate) d_rb_gdn: [DeviceBuf; 2],        // Per-parity `[30 * 6]` u64 (`1,440 B` x 2)
    pub(crate) h_meta_toks: PinnedHostBuf,      // Disjoint forward and commit upload regions.
    pub(crate) h_preds_pinned: PinnedHostBuf, // Pinned `[16]` I32 argmax download (`64 B`, 0 sync DtoH!)
    pub(crate) d_metas_packed: DeviceBuf, // Contiguous `[128]` I32 (`512 B`: `[16, 2]` + `[split_parent..last_row]` + `[tree_mode, parent, anc_lo, anc_hi, win_path, fork_slots]`)
    pub(crate) d_qsa_split_out_b: DeviceBuf, // `[16, 32, 16, 256]` F32 (`8.0 MiB`)
    pub(crate) d_qsa_split_ml_b: DeviceBuf, // `[16, 32, 16, 2]` F32 (`64 KiB`)
    pub(crate) d_idx_q_b: DeviceBuf,      // `[16, 4, 128]` F32 (`32 KiB`)
    pub(crate) d_idx_scores_b: DeviceBuf, // `[16, max_blocks]` F32
    pub(crate) d_sel_blocks_b: DeviceBuf, // `[16, 512]` I32 (`32 KiB`)
    pub(crate) verify_graphs: [Vec<Option<CapturedGraphExec>>; 2], // Per-parity, per-bucket `b in 2..=16` captured verify graphs (slot 0)
    pub(crate) verify_prefix_graphs: [Vec<Option<CapturedGraphExec>>; 2], // Per-parity, per-bucket resident prefix graphs (`0..resident_layers`) for spilled 16 GB tier (`#768`)
    pub(crate) verify_prefix_graph_captures: u64, // Total `verify_prefix_graphs` captures (`#958` re-capture guard)
    pub(crate) rollback_graphs: [Vec<Option<CapturedGraphExec>>; 2], // Per-parity, per-`k_keep in 1..=15` captured GDN/QSA/PLE rollback graphs (slot 0)
}

impl Q4VerifySnap {
    pub(crate) fn clear_graphs(&mut self) {
        for p in 0..2 {
            for g in &mut self.verify_graphs[p] {
                *g = None;
            }
            for g in &mut self.verify_prefix_graphs[p] {
                *g = None;
            }
            for g in &mut self.rollback_graphs[p] {
                *g = None;
            }
        }
    }
    pub(crate) fn alloc(
        ctx: &Arc<CudaContextHandle>,
        layers: &[Q4LayerGpu],
        max_ctx: usize,
    ) -> Result<Self, String> {
        let mut ple_snaps = Vec::with_capacity(Q4_VERIFY_MAX_B_SSOT);
        for _ in 0..Q4_VERIFY_MAX_B_SSOT {
            ple_snaps.push(DeviceBuf::alloc_zeroed(ctx, 4 * Q4_HC_D * 4)?);
        }
        let mut gdn_conv0 = Vec::with_capacity(30);
        let mut gdn_ssm0 = Vec::with_capacity(30);
        let mut saved_qkv_in = Vec::with_capacity(30);
        let mut saved_qkv_norm = Vec::with_capacity(30);
        let mut saved_a = Vec::with_capacity(30);
        let mut saved_b = Vec::with_capacity(30);
        let mut qsa_idx_ring0 = Vec::with_capacity(10);
        let mut saved_idx_proj = Vec::with_capacity(10);
        let mut alt_idx_block_k = Vec::with_capacity(10);
        let mut rb_meta_host = vec![0u64; 180 + 10 * 6];
        let mut rb_gdn0_host = vec![0u64; 30 * 6];
        let mut rb_gdn1_host = vec![0u64; 30 * 6];
        let mut gi = 0usize;
        let mut qi = 0usize;
        for l in layers.iter().take(Q4_LAYERS_1336_SSOT) {
            match &l.attn {
                AttnLayerGpu::Gdn {
                    a_log,
                    dt_bias,
                    conv_state,
                    ssm_state,
                    ..
                } => {
                    let c0 = DeviceBuf::alloc_zeroed(ctx, 4 * 8192 * 4)?;
                    let s0 = DeviceBuf::alloc_zeroed(ctx, 32 * 128 * 128 * 4)?;
                    let qin = DeviceBuf::alloc_zeroed(ctx, Q4_VERIFY_MAX_B * 8192 * 4)?;
                    let qnm = DeviceBuf::alloc_zeroed(ctx, Q4_VERIFY_MAX_B * 8192 * 4)?;
                    let sa = DeviceBuf::alloc_zeroed(ctx, Q4_VERIFY_MAX_B * 32 * 4)?;
                    let sb = DeviceBuf::alloc_zeroed(ctx, Q4_VERIFY_MAX_B * 32 * 4)?;
                    rb_meta_host[gi * 4] = qin.ptr;
                    rb_meta_host[gi * 4 + 1] = c0.ptr;
                    rb_meta_host[gi * 4 + 2] = conv_state.ptr;
                    let base6 = gi * 6;
                    rb_gdn0_host[base6] = qnm.ptr;
                    rb_gdn0_host[base6 + 1] = sa.ptr;
                    rb_gdn0_host[base6 + 2] = sb.ptr;
                    rb_gdn0_host[base6 + 3] = a_log.ptr;
                    rb_gdn0_host[base6 + 4] = dt_bias.ptr;
                    rb_gdn0_host[base6 + 5] = ssm_state.ptr;
                    rb_gdn1_host[base6..base6 + 5].copy_from_slice(&rb_gdn0_host[base6..base6 + 5]);
                    rb_gdn1_host[base6 + 5] = s0.ptr;
                    gdn_conv0.push(c0);
                    gdn_ssm0.push(s0);
                    saved_qkv_in.push(qin);
                    saved_qkv_norm.push(qnm);
                    saved_a.push(sa);
                    saved_b.push(sb);
                    gi += 1;
                }
                AttnLayerGpu::Qsa {
                    k_cache,
                    v_cache,
                    k_scales,
                    v_scales,
                    index_qk_proj,
                    idx_raw_k_ring,
                    idx_block_k,
                    ..
                } => {
                    let r0 = DeviceBuf::alloc_zeroed(ctx, 4 * 128 * 4)?;
                    let ip = DeviceBuf::alloc_zeroed(ctx, Q4_VERIFY_MAX_B * 640 * 4)?;
                    let ab = DeviceBuf::alloc_zeroed(ctx, Q4_VERIFY_MAX_B * 128 * 2)?;
                    rb_meta_host[(30 + qi) * 4] = ip.ptr;
                    rb_meta_host[(30 + qi) * 4 + 1] = r0.ptr;
                    rb_meta_host[(30 + qi) * 4 + 2] = low_ir::q4_vf_select_u64_1366_ir(
                        index_qk_proj.is_some(),
                        idx_raw_k_ring.ptr,
                        0,
                    );
                    rb_meta_host[(30 + qi) * 4 + 3] = match k_scales.as_ref() {
                        None => 0u64,
                        Some(_) if k_cache.byte_len == max_ctx * 2 * 128 => 2u64,
                        Some(_) => 1u64,
                    };
                    let qbase = 180 + qi * 6;
                    rb_meta_host[qbase] = k_cache.ptr;
                    rb_meta_host[qbase + 1] = v_cache.ptr;
                    rb_meta_host[qbase + 2] = k_scales.as_ref().map_or(0, |b| b.ptr);
                    rb_meta_host[qbase + 3] = v_scales.as_ref().map_or(0, |b| b.ptr);
                    rb_meta_host[qbase + 4] = low_ir::q4_vf_select_u64_1366_ir(
                        index_qk_proj.is_some(),
                        idx_block_k.ptr,
                        0,
                    );
                    rb_meta_host[qbase + 5] = ab.ptr;
                    qsa_idx_ring0.push(r0);
                    saved_idx_proj.push(ip);
                    alt_idx_block_k.push(ab);
                    qi += 1;
                }
            }
        }
        rb_meta_host[40 * 4 + 2] = layers
            .get(1)
            .and_then(|l| l.ple.as_ref())
            .map_or(0, |p| p.conv_hist4.ptr);
        for (si, ps) in ple_snaps.iter().take(Q4_VERIFY_MAX_B_SSOT).enumerate() {
            rb_meta_host[41 * 4 + si] = ps.ptr;
        }
        let u64_bytes = |v: &[u64]| -> &[u8] {
            unsafe { core::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 8) }
        };
        let d_rb_meta = DeviceBuf::from_host_bytes(ctx, u64_bytes(&rb_meta_host))?;
        let d_rb_gdn = [
            DeviceBuf::from_host_bytes(ctx, u64_bytes(&rb_gdn0_host))?,
            DeviceBuf::from_host_bytes(ctx, u64_bytes(&rb_gdn1_host))?,
        ];
        // The next verify may overwrite the forward metadata before the asynchronous
        // rollback transfer consumes its four words. Keep disjoint pinned regions.
        let h_meta_toks =
            PinnedHostBuf::alloc_zeroed(ctx, (VERIFY_FORWARD_WORDS + VERIFY_COMMIT_WORDS) * 4)?;
        let h_preds_pinned = PinnedHostBuf::alloc_zeroed(ctx, Q4_VERIFY_MAX_B * 4)?;
        let d_metas_packed = DeviceBuf::alloc_zeroed(ctx, 128 * 4)?;
        let max_blocks = (max_ctx >> 2) + 16;
        let d_qsa_split_out_b = DeviceBuf::alloc_zeroed(ctx, Q4_VERIFY_MAX_B * 32 * 16 * 256 * 4)?;
        let d_qsa_split_ml_b = DeviceBuf::alloc_zeroed(ctx, Q4_VERIFY_MAX_B * 32 * 16 * 2 * 4)?;
        let d_idx_q_b = DeviceBuf::alloc_zeroed(ctx, Q4_VERIFY_MAX_B * 4 * 128 * 4)?;
        let d_idx_scores_b = DeviceBuf::alloc_zeroed(ctx, Q4_VERIFY_MAX_B * max_blocks * 4)?;
        let d_sel_blocks_b = DeviceBuf::alloc_zeroed(ctx, Q4_VERIFY_MAX_B * 512 * 4)?;
        let verify_graphs = core::array::from_fn(|_| {
            let mut v = Vec::with_capacity(Q4_VERIFY_MAX_B_SSOT + 1);
            for _ in 0..=Q4_VERIFY_MAX_B_SSOT {
                v.push(None);
            }
            v
        });
        let verify_prefix_graphs = core::array::from_fn(|_| {
            let mut v = Vec::with_capacity(Q4_VERIFY_MAX_B_SSOT + 1);
            for _ in 0..=Q4_VERIFY_MAX_B_SSOT {
                v.push(None);
            }
            v
        });
        let rollback_graphs = core::array::from_fn(|_| {
            let mut v = Vec::with_capacity(Q4_VERIFY_MAX_B_SSOT);
            for _ in 0..Q4_VERIFY_MAX_B_SSOT {
                v.push(None);
            }
            v
        });
        Ok(Self {
            ple_snaps,
            gdn_conv0,
            gdn_ssm0,
            saved_qkv_in,
            saved_qkv_norm,
            saved_a,
            saved_b,
            qsa_idx_ring0,
            saved_idx_proj,
            alt_idx_block_k,
            d_rb_meta,
            d_rb_gdn,
            h_meta_toks,
            h_preds_pinned,
            d_metas_packed,
            d_qsa_split_out_b,
            d_qsa_split_ml_b,
            d_idx_q_b,
            d_idx_scores_b,
            d_sel_blocks_b,
            verify_graphs,
            verify_prefix_graphs,
            verify_prefix_graph_captures: 0,
            rollback_graphs,
        })
    }
}

#[inline]
pub(crate) fn f32_to_e2m1_nib(v: f32) -> u8 {
    let sgn = if v < 0.0 { 8u8 } else { 0u8 };
    let a = v.abs();
    let m = if a <= 0.25 {
        0u8
    } else if a < 0.75 {
        1u8
    } else if a <= 1.25 {
        2u8
    } else if a < 1.75 {
        3u8
    } else if a <= 2.5 {
        4u8
    } else if a < 3.5 {
        5u8
    } else if a <= 5.0 {
        6u8
    } else {
        7u8
    };
    sgn | m
}

pub(crate) fn quant_f32_row_slice_nvfp4(
    rows: usize,
    cols: usize,
    mut read_elem: impl FnMut(usize, usize) -> f32,
    out_u8: &mut [u8],
    out_sc: &mut [u8],
) -> f32 {
    let mut amax = 0.0f32;
    for r in 0..rows {
        for c in 0..cols {
            let av = read_elem(r, c).abs();
            if av > amax {
                amax = av;
            }
        }
    }
    let sc2 = if amax > 1e-12 {
        amax / (448.0 * 6.0)
    } else {
        1.0
    };
    let inv_sc2 = 1.0 / sc2;
    let blks = cols / 16;
    for r in 0..rows {
        for b in 0..blks {
            let mut g = [0.0f32; 16];
            let mut gmax = 0.0f32;
            for (j, slot) in g.iter_mut().enumerate() {
                let v = read_elem(r, b * 16 + j);
                *slot = v;
                let av = v.abs();
                if av > gmax {
                    gmax = av;
                }
            }
            let s_e4m3 = f32_to_e4m3_pos(((gmax * inv_sc2) / 6.0).min(448.0));
            out_sc[r * blks + b] = s_e4m3;
            let s_dec = fp8_e4m3_to_f32(s_e4m3) * sc2;
            let inv_tot = if s_dec > 1e-30 { 1.0 / s_dec } else { 0.0 };
            let dst = &mut out_u8[(r * cols / 2) + b * 8..][..8];
            for p in 0..8 {
                let n0 = f32_to_e2m1_nib(g[p * 2] * inv_tot);
                let n1 = f32_to_e2m1_nib(g[p * 2 + 1] * inv_tot);
                dst[p] = n0 | (n1 << 4);
            }
        }
    }
    sc2
}

impl Qwen4GpuEngine {
    pub(crate) fn target_head_ref(&self) -> Q4TargetHeadRef {
        match &self.lm_head {
            DenseWeight::Bf16(buf) => Q4TargetHeadRef::Bf16 { ptr: buf.ptr },
            DenseWeight::Q8 { data, scales } => Q4TargetHeadRef::Q8Row {
                data: data.ptr,
                scales: scales.ptr,
            },
            DenseWeight::BlockQuant(_) => unreachable!("lm_head is never BlockQuant"),
        }
    }

    /// Auto-discovers or loads an explicit `Qwen4-35B-A3B-Dflash2` drafter (`#495` Insight A).
    pub fn load_dflash2_with_cuda(
        &mut self,
        explicit_path: Option<&Path>,
        df2_cuda_src: &str,
    ) -> Result<bool, String> {
        if explicit_path == Some(Path::new("none")) {
            return Ok(false);
        }
        if self.dflash2.is_some() {
            return Ok(true);
        }
        let Some(st_path) = find_qwen4_dflash2(&self.model_dir, explicit_path) else {
            return Ok(false);
        };
        let t0 = Instant::now();
        let head_ref = self.target_head_ref();
        let n_seqs = self.num_slots().max(1);
        let has_cert_head = self.cert_head.is_some();
        let mut df2 = DFlash2W8Drafter::load_from_file_with_src(
            &self.ctx,
            &st_path,
            head_ref,
            n_seqs,
            has_cert_head,
            df2_cuda_src,
        )?;
        df2.sampling_temp = self.sampling_temp;
        df2.sampling_top_p = self.sampling_top_p;
        df2.sampling_seed = self.sampling_seed;
        let eff_spilled_df2 = low_ir::q4_eff_spilled_layers_for_spec_1664_ir(
            self.spilled_layers as u64,
            self.is_dual_lut_capable_1664(),
        );
        if self.bevy_cache.borrow().is_some() {
            self.release_bevy_cache_and_graphs_1664()?;
        }
        df2.curvek =
            crate::spec_curvek::CurveKController::for_qwen4_dflash2(n_seqs, eff_spilled_df2 > 0);
        df2.curvek.probe_interval = 4;
        if !self.dense_quant_profile.is_all_bf16() && eff_spilled_df2 == 0 {
            if matches!(self.layers[0].moe, MoeWeightsGpu::Nvfp4 { .. }) {
                df2.curvek.cost.solo_verify_ms = 4.82;
                df2.curvek.cost.draft_base_ms = 0.65;
                df2.curvek.cost.draft_per_tok_ms = 0.004;
                df2.curvek.cost.moe_solo_frac = 0.155;
            } else {
                df2.curvek.cost.solo_verify_ms = 5.18;
                df2.curvek.cost.draft_base_ms = 0.68;
                df2.curvek.cost.draft_per_tok_ms = 0.004;
                df2.curvek.cost.moe_solo_frac = 0.16;
            }
        }
        // Invalidate any pre-existing CUDA Graph so `record_forward_token` captures `q4_df2_tap_extract`!
        self.decode_graph_logits = [None, None];
        self.decode_graph_nologits = [None, None];
        self.decode_prefix_graph = [None, None];
        if let Some(vs) = &mut self.verify_snap {
            vs.clear_graphs();
        }
        self.dflash2 = Some(df2);
        // Issue `#742` Track 3 (Tessera `#2889`): Eagerly pre-allocate High-`M` suffix verify
        // scratch & snapshot buckets (`M = 16..161` bounded by `min(suffix_max + 1, chunk_cap, max_ctx, 256)`)
        // when ample free VRAM is available, eliminating first-jump `cuMemAlloc` stalls (`0-ULP`).
        let _ = self.warmup_high_m_suffix_buckets(160);
        eprintln!(
            "[Qwen4DFlash2] Loaded 5-layer block-diffusion drafter ({}) in {:.2}s",
            st_path.display(),
            t0.elapsed().as_secs_f64()
        );
        Ok(true)
    }

    /// Issue `#742` Track 3 (Tessera `#2889`): Eagerly pre-allocates verify scratch & snapshot
    /// buffers for High-`M` suffix verify buckets (`M = 16..=min(suffix_max + 1, chunk_cap, max_ctx, 256)`)
    /// without mutating model state (`pos`, KV cache, GDN states untouched -> `100% 0-ULP`).
    /// Skips pre-allocation automatically on tight VRAM (`free < 2 GiB` or spilled MoE) so 16 GB cards stay OOM-safe.
    pub fn warmup_high_m_suffix_buckets(
        &mut self,
        suffix_max: usize,
    ) -> Result<Vec<usize>, String> {
        if self.spilled_layers > 0 {
            return Ok(Vec::new());
        }
        let (free_vram, total_vram) = self.ctx.mem_info()?;
        if !low_ir::mtp_warmup_eligible_1116_ir(self.spilled_layers as u64, free_vram as u64) {
            return Ok(Vec::new());
        }
        let upper = low_ir::mtp_warmup_upper_1116_ir(
            suffix_max as u64,
            total_vram as u64,
            self.max_ctx as u64,
        ) as usize;
        let buckets: Vec<usize> = [15usize, 32, 64, 96, 128, 160]
            .into_iter()
            .map(|s| s + 1)
            .filter(|&b| b <= upper)
            .collect();
        if buckets.is_empty() {
            return Ok(Vec::new());
        }
        self.ensure_verify_pf_scratch_1660(upper.max(32))?;
        let need_logits_bytes = Q4_VERIFY_MAX_B * Q4_VOCAB * 4;
        if self
            .d_logits_c4
            .as_ref()
            .is_none_or(|buf| buf.byte_len < need_logits_bytes)
        {
            self.d_logits_c4 = Some(DeviceBuf::alloc_zeroed(&self.ctx, need_logits_bytes)?);
        }
        let need_argmax_bytes = Q4_VERIFY_MAX_B * 4;
        if self
            .d_argmax_c4
            .as_ref()
            .is_none_or(|buf| buf.byte_len < need_argmax_bytes)
        {
            self.d_argmax_c4 = Some(DeviceBuf::alloc_zeroed(&self.ctx, need_argmax_bytes)?);
        }
        if self.verify_snap.is_none() {
            self.verify_snap = Some(Q4VerifySnap::alloc(&self.ctx, &self.layers, self.max_ctx)?);
        }
        self.ctx.sync_compute()?;
        Ok(buckets)
    }

    pub fn has_dflash2(&self) -> bool {
        self.dflash2.is_some()
    }

    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    pub fn set_dflash2_tap_mode(&mut self, tap_mode: i32) {
        if let Some(df2) = &mut self.dflash2 {
            df2.tap_mode = tap_mode;
            self.decode_graph_logits = [None, None];
            self.decode_graph_nologits = [None, None];
            if let Some(vs) = &mut self.verify_snap {
                vs.clear_graphs();
            }
        }
    }

    pub fn set_dflash2_curvek(&mut self, use_curvek: bool, fixed_k: bool) {
        if let Some(df2) = &mut self.dflash2 {
            df2.use_curvek = use_curvek;
            df2.fixed_k = fixed_k;
        }
    }

    pub fn dflash2_curvek_summary(&self) -> Option<String> {
        self.dflash2
            .as_ref()
            .filter(|df2| df2.use_curvek)
            .map(|df2| df2.curvek.format_bucket_summary())
    }

    /// Load built-in `mtp.*` 1-layer drafter if present in the checkpoint (supports both native
    /// `F8_E4M3` and `BF16` `mtp.layers.0.mlp.experts.*`).
    pub fn load_mtp(&mut self) -> Result<bool, String> {
        if self.mtp.is_some() {
            return Ok(true);
        }
        if self.sharded.get("mtp.fc_embedding.weight").is_none() {
            return Ok(false);
        }
        let t0 = Instant::now();
        let ctx = &self.ctx;
        let st = &self.sharded;
        let mut mtp_pool = crate::cuda_ffi::DeviceArenaPool::new(ctx);
        let load_mtp_bq = |pool: &mut crate::cuda_ffi::DeviceArenaPool,
                           name: &str,
                           fmt: dense_quant::Q4DenseFmt|
         -> Result<DenseWeight, String> {
            let tv = st
                .get(name)
                .ok_or_else(|| format!("missing tensor {name}"))?;
            if tv.dtype == "BF16" && tv.shape.len() == 2 && (tv.shape[1] & 127) == 0 {
                let q = dense_quant::quantize_bf16_matrix(
                    tv.as_u16_slice(),
                    tv.shape[0],
                    tv.shape[1],
                    fmt,
                )?;
                return Ok(DenseWeight::BlockQuant(
                    dense_quant::BlockQuantGpu::from_host_in_pool(pool, &q)?,
                ));
            }
            load_dense(pool, st, name, false)
        };
        let load_hc = |pool: &mut crate::cuda_ffi::DeviceArenaPool,
                       prefix: &str,
                       with_inj: bool|
         -> Result<HyperConnGpu, String> {
            Ok(HyperConnGpu {
                hc_norm: load_bf16_vram(pool, st, &format!("{prefix}.hc_norm.weight"))?,
                mix_down: load_mtp_bq(
                    pool,
                    &format!("{prefix}.input_mix_weight_down.weight"),
                    dense_quant::Q4DenseFmt::Q8,
                )?,
                mix_up: load_mtp_bq(
                    pool,
                    &format!("{prefix}.input_mix_weight_up.weight"),
                    dense_quant::Q4DenseFmt::Q8,
                )?,
                block_inj: if with_inj {
                    Some(load_bf16_vram(
                        pool,
                        st,
                        &format!("{prefix}.block_inject_weight.weight"),
                    )?)
                } else {
                    None
                },
            })
        };

        let kv_bytes = match self.kv_mode {
            2 => self.max_ctx * 2 * 128,
            1 => self.max_ctx * 2 * 256,
            _ => self.max_ctx * 2 * 256 * 2,
        };
        let (k_scales, v_scales) = match self.kv_mode {
            2 => (
                Some(mtp_pool.alloc_zeroed(self.max_ctx * 2 * 8 * 2)?),
                Some(mtp_pool.alloc_zeroed(self.max_ctx * 2 * 8 * 2)?),
            ),
            1 => (
                Some(mtp_pool.alloc_zeroed(self.max_ctx * 4)?),
                Some(mtp_pool.alloc_zeroed(self.max_ctx * 4)?),
            ),
            _ => (None, None),
        };
        let sp = "mtp.layers.0.self_attn";
        let max_idx_blocks = (self.max_ctx >> 2) + 16;
        let idx_proj_name = format!("{sp}.indexer.index_qk_proj.weight");
        let (index_qk_proj, idx_q_norm, idx_k_norm) = if st.get(&idx_proj_name).is_some() {
            (
                Some(load_mtp_bq(
                    &mut mtp_pool,
                    &idx_proj_name,
                    dense_quant::Q4DenseFmt::Q8,
                )?),
                Some(load_bf16_vram(
                    &mut mtp_pool,
                    st,
                    &format!("{sp}.indexer.q_layernorm.weight"),
                )?),
                Some(load_bf16_vram(
                    &mut mtp_pool,
                    st,
                    &format!("{sp}.indexer.k_layernorm.weight"),
                )?),
            )
        } else {
            (None, None, None)
        };
        let attn = AttnLayerGpu::Qsa {
            q_proj: load_mtp_bq(
                &mut mtp_pool,
                &format!("{sp}.q_proj.weight"),
                dense_quant::Q4DenseFmt::Q8,
            )?,
            k_proj: load_mtp_bq(
                &mut mtp_pool,
                &format!("{sp}.k_proj.weight"),
                dense_quant::Q4DenseFmt::Q8,
            )?,
            v_proj: load_mtp_bq(
                &mut mtp_pool,
                &format!("{sp}.v_proj.weight"),
                dense_quant::Q4DenseFmt::Q8,
            )?,
            q_norm: load_bf16_vram(&mut mtp_pool, st, &format!("{sp}.q_norm.weight"))?,
            k_norm: load_bf16_vram(&mut mtp_pool, st, &format!("{sp}.k_norm.weight"))?,
            o_proj: load_mtp_bq(
                &mut mtp_pool,
                &format!("{sp}.o_proj.weight"),
                dense_quant::Q4DenseFmt::Q8,
            )?,
            k_cache: mtp_pool.alloc_zeroed(kv_bytes)?,
            v_cache: mtp_pool.alloc_zeroed(kv_bytes)?,
            k_scales,
            v_scales,
            index_qk_proj,
            idx_q_norm,
            idx_k_norm,
            idx_raw_k_ring: mtp_pool.alloc_zeroed(4 * 128 * 4)?,
            idx_block_k: mtp_pool.alloc_zeroed(max_idx_blocks * 128 * 2)?,
        };

        let gu_exp_u8 = 2 * Q4_MOE_FF * (Q4_D / 2);
        let gu_exp_sc = 2 * Q4_MOE_FF * (Q4_D / 16);
        let dn_exp_u8 = Q4_D * (Q4_MOE_FF / 2);
        let dn_exp_sc = Q4_D * (Q4_MOE_FF / 16);
        let mut gu_bytes = vec![0u8; Q4_EXP * gu_exp_u8];
        let mut gu_sc = vec![0u8; Q4_EXP * gu_exp_sc];
        let mut gu_sc2 = vec![0.0f32; Q4_EXP * 2];
        let mut dn_bytes = vec![0u8; Q4_EXP * dn_exp_u8];
        let mut dn_sc = vec![0u8; Q4_EXP * dn_exp_sc];
        let mut dn_sc2 = vec![0.0f32; Q4_EXP];
        let mut fp8_tbl = [0.0f32; 256];
        for (i, slot) in fp8_tbl.iter_mut().enumerate() {
            *slot = fp8_e4m3_to_f32(i as u8);
        }
        if let Some(exp0_tv) = st.get("mtp.layers.0.mlp.experts.0.gate_proj.weight") {
            let is_fp8_mtp = exp0_tv.dtype == "F8_E4M3";
            let is_bf16_mtp = exp0_tv.dtype == "BF16";
            if !is_fp8_mtp && !is_bf16_mtp {
                return Ok(false);
            }
            let n_workers = 8usize;
            let chunk_e = Q4_EXP / n_workers;
            std::thread::scope(|scope| -> Result<(), String> {
                let mut handles = Vec::with_capacity(n_workers);
                let mut rem_gu = gu_bytes.as_mut_slice();
                let mut rem_gsc = gu_sc.as_mut_slice();
                let mut rem_gsc2 = gu_sc2.as_mut_slice();
                let mut rem_dn = dn_bytes.as_mut_slice();
                let mut rem_dsc = dn_sc.as_mut_slice();
                let mut rem_dsc2 = dn_sc2.as_mut_slice();
                for w in 0..n_workers {
                    let e_beg = w * chunk_e;
                    let (c_gu, r_gu) = rem_gu.split_at_mut(chunk_e * gu_exp_u8);
                    let (c_gsc, r_gsc) = rem_gsc.split_at_mut(chunk_e * gu_exp_sc);
                    let (c_gsc2, r_gsc2) = rem_gsc2.split_at_mut(chunk_e * 2);
                    let (c_dn, r_dn) = rem_dn.split_at_mut(chunk_e * dn_exp_u8);
                    let (c_dsc, r_dsc) = rem_dsc.split_at_mut(chunk_e * dn_exp_sc);
                    let (c_dsc2, r_dsc2) = rem_dsc2.split_at_mut(chunk_e);
                    rem_gu = r_gu;
                    rem_gsc = r_gsc;
                    rem_gsc2 = r_gsc2;
                    rem_dn = r_dn;
                    rem_dsc = r_dsc;
                    rem_dsc2 = r_dsc2;
                    handles.push(scope.spawn(move || -> Result<(), String> {
                        for le in 0..chunk_e {
                            let e = e_beg + le;
                            let ep = format!("mtp.layers.0.mlp.experts.{e}");
                            let g_tv = st
                                .get(&format!("{ep}.gate_proj.weight"))
                                .ok_or("missing mtp gate_proj")?;
                            let u_tv = st
                                .get(&format!("{ep}.up_proj.weight"))
                                .ok_or("missing mtp up_proj")?;
                            let d_tv = st
                                .get(&format!("{ep}.down_proj.weight"))
                                .ok_or("missing mtp down_proj")?;
                            let gu_o = le * gu_exp_u8;
                            let gs_o = le * gu_exp_sc;
                            let dn_o = le * dn_exp_u8;
                            let ds_o = le * dn_exp_sc;
                            let half_u8 = Q4_MOE_FF * (Q4_D / 2);
                            let half_sc = Q4_MOE_FF * (Q4_D / 16);
                            if is_fp8_mtp {
                                let g_s = st
                                    .get(&format!("{ep}.gate_proj.weight_scale_inv"))
                                    .ok_or("missing mtp gate_sc")?
                                    .as_f32_slice();
                                let u_s = st
                                    .get(&format!("{ep}.up_proj.weight_scale_inv"))
                                    .ok_or("missing mtp up_sc")?
                                    .as_f32_slice();
                                let d_s = st
                                    .get(&format!("{ep}.down_proj.weight_scale_inv"))
                                    .ok_or("missing mtp down_sc")?
                                    .as_f32_slice();
                                let gd = g_tv.data;
                                let ud = u_tv.data;
                                let dd = d_tv.data;
                                c_gsc2[le * 2] = quant_f32_row_slice_nvfp4(
                                    Q4_MOE_FF,
                                    Q4_D,
                                    |r, c| {
                                        fp8_tbl[gd[r * Q4_D + c] as usize]
                                            * g_s[(r >> 7) * 16 + (c >> 7)]
                                    },
                                    &mut c_gu[gu_o..gu_o + half_u8],
                                    &mut c_gsc[gs_o..gs_o + half_sc],
                                );
                                c_gsc2[le * 2 + 1] = quant_f32_row_slice_nvfp4(
                                    Q4_MOE_FF,
                                    Q4_D,
                                    |r, c| {
                                        fp8_tbl[ud[r * Q4_D + c] as usize]
                                            * u_s[(r >> 7) * 16 + (c >> 7)]
                                    },
                                    &mut c_gu[gu_o + half_u8..gu_o + gu_exp_u8],
                                    &mut c_gsc[gs_o + half_sc..gs_o + gu_exp_sc],
                                );
                                c_dsc2[le] = quant_f32_row_slice_nvfp4(
                                    Q4_D,
                                    Q4_MOE_FF,
                                    |r, c| {
                                        fp8_tbl[dd[r * Q4_MOE_FF + c] as usize]
                                            * d_s[(r >> 7) * 4 + (c >> 7)]
                                    },
                                    &mut c_dn[dn_o..dn_o + dn_exp_u8],
                                    &mut c_dsc[ds_o..ds_o + dn_exp_sc],
                                );
                            } else {
                                let g_u16 = g_tv.as_u16_slice();
                                let u_u16 = u_tv.as_u16_slice();
                                let d_u16 = d_tv.as_u16_slice();
                                c_gsc2[le * 2] = quant_f32_row_slice_nvfp4(
                                    Q4_MOE_FF,
                                    Q4_D,
                                    |r, c| f32::from_bits((g_u16[r * Q4_D + c] as u32) << 16),
                                    &mut c_gu[gu_o..gu_o + half_u8],
                                    &mut c_gsc[gs_o..gs_o + half_sc],
                                );
                                c_gsc2[le * 2 + 1] = quant_f32_row_slice_nvfp4(
                                    Q4_MOE_FF,
                                    Q4_D,
                                    |r, c| f32::from_bits((u_u16[r * Q4_D + c] as u32) << 16),
                                    &mut c_gu[gu_o + half_u8..gu_o + gu_exp_u8],
                                    &mut c_gsc[gs_o + half_sc..gs_o + gu_exp_sc],
                                );
                                c_dsc2[le] = quant_f32_row_slice_nvfp4(
                                    Q4_D,
                                    Q4_MOE_FF,
                                    |r, c| f32::from_bits((d_u16[r * Q4_MOE_FF + c] as u32) << 16),
                                    &mut c_dn[dn_o..dn_o + dn_exp_u8],
                                    &mut c_dsc[ds_o..ds_o + dn_exp_sc],
                                );
                            }
                        }
                        Ok(())
                    }));
                }
                for h in handles {
                    h.join()
                        .map_err(|_| "MTP quant worker panicked".to_string())??;
                }
                Ok(())
            })?;
        } else if let (Some(gu_tv), Some(dn_tv)) = (
            st.get("mtp.layers.0.mlp.experts.gate_up_proj"),
            st.get("mtp.layers.0.mlp.experts.down_proj"),
        ) {
            if gu_tv.dtype != "BF16" || dn_tv.dtype != "BF16" {
                return Ok(false);
            }
            let gu_u16 = gu_tv.as_u16_slice();
            let dn_u16 = dn_tv.as_u16_slice();
            let exp_gu_elems = 2 * Q4_MOE_FF * Q4_D;
            let exp_dn_elems = Q4_D * Q4_MOE_FF;
            if gu_u16.len() != Q4_EXP * exp_gu_elems || dn_u16.len() != Q4_EXP * exp_dn_elems {
                return Err("unexpected stacked BF16 MTP expert shape".into());
            }
            let half_u8 = Q4_MOE_FF * (Q4_D / 2);
            let half_sc = Q4_MOE_FF * (Q4_D / 16);
            let n_workers = 8usize;
            let chunk_e = Q4_EXP / n_workers;
            std::thread::scope(|scope| {
                let mut rem_gu = gu_bytes.as_mut_slice();
                let mut rem_gsc = gu_sc.as_mut_slice();
                let mut rem_gsc2 = gu_sc2.as_mut_slice();
                let mut rem_dn = dn_bytes.as_mut_slice();
                let mut rem_dsc = dn_sc.as_mut_slice();
                let mut rem_dsc2 = dn_sc2.as_mut_slice();
                for w in 0..n_workers {
                    let e_beg = w * chunk_e;
                    let (c_gu, r_gu) = rem_gu.split_at_mut(chunk_e * gu_exp_u8);
                    let (c_gsc, r_gsc) = rem_gsc.split_at_mut(chunk_e * gu_exp_sc);
                    let (c_gsc2, r_gsc2) = rem_gsc2.split_at_mut(chunk_e * 2);
                    let (c_dn, r_dn) = rem_dn.split_at_mut(chunk_e * dn_exp_u8);
                    let (c_dsc, r_dsc) = rem_dsc.split_at_mut(chunk_e * dn_exp_sc);
                    let (c_dsc2, r_dsc2) = rem_dsc2.split_at_mut(chunk_e);
                    rem_gu = r_gu;
                    rem_gsc = r_gsc;
                    rem_gsc2 = r_gsc2;
                    rem_dn = r_dn;
                    rem_dsc = r_dsc;
                    rem_dsc2 = r_dsc2;
                    scope.spawn(move || {
                        for le in 0..chunk_e {
                            let e = e_beg + le;
                            let g_base = e * exp_gu_elems;
                            let u_base = g_base + Q4_MOE_FF * Q4_D;
                            let d_base = e * exp_dn_elems;
                            let gu_o = le * gu_exp_u8;
                            let gs_o = le * gu_exp_sc;
                            let dn_o = le * dn_exp_u8;
                            let ds_o = le * dn_exp_sc;
                            c_gsc2[le * 2] = quant_f32_row_slice_nvfp4(
                                Q4_MOE_FF,
                                Q4_D,
                                |r, c| f32::from_bits((gu_u16[g_base + r * Q4_D + c] as u32) << 16),
                                &mut c_gu[gu_o..gu_o + half_u8],
                                &mut c_gsc[gs_o..gs_o + half_sc],
                            );
                            c_gsc2[le * 2 + 1] = quant_f32_row_slice_nvfp4(
                                Q4_MOE_FF,
                                Q4_D,
                                |r, c| f32::from_bits((gu_u16[u_base + r * Q4_D + c] as u32) << 16),
                                &mut c_gu[gu_o + half_u8..gu_o + gu_exp_u8],
                                &mut c_gsc[gs_o + half_sc..gs_o + gu_exp_sc],
                            );
                            c_dsc2[le] = quant_f32_row_slice_nvfp4(
                                Q4_D,
                                Q4_MOE_FF,
                                |r, c| {
                                    f32::from_bits(
                                        (dn_u16[d_base + r * Q4_MOE_FF + c] as u32) << 16,
                                    )
                                },
                                &mut c_dn[dn_o..dn_o + dn_exp_u8],
                                &mut c_dsc[ds_o..ds_o + dn_exp_sc],
                            );
                        }
                    });
                }
            });
        } else {
            return Ok(false);
        }
        let gu_sc2_b =
            unsafe { core::slice::from_raw_parts(gu_sc2.as_ptr().cast(), gu_sc2.len() * 4) };
        let dn_sc2_b =
            unsafe { core::slice::from_raw_parts(dn_sc2.as_ptr().cast(), dn_sc2.len() * 4) };
        let moe = MoeWeightsGpu::Nvfp4 {
            gate_up: TierBuf::Vram(DeviceBuf::from_host_bytes(ctx, &gu_bytes)?),
            gate_up_sc: TierBuf::Vram(DeviceBuf::from_host_bytes(ctx, &gu_sc)?),
            gate_up_sc2: TierBuf::Vram(mtp_pool.from_host_bytes(gu_sc2_b)?),
            down: TierBuf::Vram(DeviceBuf::from_host_bytes(ctx, &dn_bytes)?),
            down_sc: TierBuf::Vram(DeviceBuf::from_host_bytes(ctx, &dn_sc)?),
            down_sc2: TierBuf::Vram(mtp_pool.from_host_bytes(dn_sc2_b)?),
        };

        let layer0 = Q4LayerGpu {
            attn_hc: load_hc(&mut mtp_pool, "mtp.layers.0.attn_hyper_connection", true)?,
            mlp_hc: load_hc(&mut mtp_pool, "mtp.layers.0.mlp_hyper_connection", true)?,
            ple: None,
            attn,
            router_gate: load_bf16_vram(&mut mtp_pool, st, "mtp.layers.0.mlp.gate.weight")?,
            shared_gate_proj: load_mtp_bq(
                &mut mtp_pool,
                "mtp.layers.0.mlp.shared_expert.gate_proj.weight",
                dense_quant::Q4DenseFmt::Q8,
            )?,
            shared_up_proj: load_mtp_bq(
                &mut mtp_pool,
                "mtp.layers.0.mlp.shared_expert.up_proj.weight",
                dense_quant::Q4DenseFmt::Q8,
            )?,
            shared_down_proj: load_mtp_bq(
                &mut mtp_pool,
                "mtp.layers.0.mlp.shared_expert.down_proj.weight",
                dense_quant::Q4DenseFmt::Q8,
            )?,
            shared_gate: load_bf16_vram(
                &mut mtp_pool,
                st,
                "mtp.layers.0.mlp.shared_expert_gate.weight",
            )?,
            moe,
        };

        let drafter = Q4MtpDrafter {
            pre_fc_norm_emb: load_bf16_vram(&mut mtp_pool, st, "mtp.pre_fc_norm_embedding.weight")?,
            pre_fc_norm_hid: load_bf16_vram(&mut mtp_pool, st, "mtp.pre_fc_norm_hidden.weight")?,
            fc_embedding: load_mtp_bq(
                &mut mtp_pool,
                "mtp.fc_embedding.weight",
                dense_quant::Q4DenseFmt::Q8,
            )?,
            fc_hidden: load_mtp_bq(
                &mut mtp_pool,
                "mtp.fc_hidden.weight",
                dense_quant::Q4DenseFmt::Q8,
            )?,
            layer0,
            out_hc: load_hc(&mut mtp_pool, "mtp.hyper_connection_mixer", false)?,
            d_emb_raw: mtp_pool.alloc_zeroed(Q4_D * 4)?,
            d_emb_norm: mtp_pool.alloc_zeroed(Q4_D * 4)?,
            d_emb_proj: mtp_pool.alloc_zeroed(Q4_D * 4)?,
            d_hid_norm: mtp_pool.alloc_zeroed(Q4_HC_D * 4)?,
            d_hid_proj: mtp_pool.alloc_zeroed(Q4_HC_D * 4)?,
            d_hc_cur: mtp_pool.alloc_zeroed(Q4_HC_D * 4)?,
            d_meta: mtp_pool.alloc_zeroed(8)?,
            d_prev_hc: mtp_pool.alloc_zeroed(Q4_HC_D * 4)?,
            d_ring_snap: mtp_pool.alloc_zeroed(4 * 128 * 4)?,
            d_commit_hc: mtp_pool.alloc_zeroed(MTP_COMMIT_CHUNK * Q4_HC_D * 4)?,
            d_pending_hc: mtp_pool.alloc_zeroed(MTP_COMMIT_CHUNK * Q4_HC_D * 4)?,
            pending_toks: Vec::with_capacity(MTP_COMMIT_CHUNK),
            d_commit_toks: mtp_pool.alloc_zeroed((self.max_ctx + 256) * 4)?,
            h_commit_toks: PinnedHostBuf::alloc_zeroed(ctx, (self.max_ctx + 256) * 4)?,
            d_top1_out: mtp_pool.alloc_zeroed(512)?,
            h_top1_out: PinnedHostBuf::alloc_zeroed(ctx, 512)?,
            step_graph: None,
            step_graph_forbid: i32::MIN,
            step_graph_failed: false,
            multi_graphs: core::array::from_fn(|_| None),
            multi_graph_key: i32::MIN,
            commit_graphs: core::array::from_fn(|_| None),
            commit_graph_64: None,
            commit_graph_failed: false,
            ema_acc: 2.1,
            committed_pos: 0,
        };
        self.mtp = Some(drafter);
        self.ensure_extra_slots_mtp_kv()?;
        eprintln!(
            "[Qwen4MtpDrafter] Loaded native 1-layer NVFP4 MTP head in {:.2}s",
            t0.elapsed().as_secs_f64()
        );
        Ok(true)
    }

    /// Draft up to `max_k` (`<= 7`) candidate tokens in 1 parallel block-diffusion step via DFlash2.
    pub fn draft_dflash2(&mut self, cur_tok: u32, max_k: usize) -> Result<Vec<u32>, String> {
        self.draft_dflash2_with_step0(cur_tok, max_k)
            .map(|(v, _, _, _)| v)
    }

    pub(crate) fn draft_dflash2_with_step0(
        &mut self,
        cur_tok: u32,
        max_k: usize,
    ) -> Result<crate::blocks::spec::dflash2_w8_host::Df2DraftOut, String> {
        let head_ref = self.target_head_ref();
        let embed_ptr = self.embed_tokens.dev_ptr();
        let cert_ref = self.cert_head.as_ref();
        let use_shortlist = !self.has_multilingual_tok.get();
        let Some(df2) = &mut self.dflash2 else {
            return Ok((Vec::new(), None, None, None));
        };
        df2.draft_tokens_with_step0(embed_ptr, head_ref, cert_ref, cur_tok, max_k, use_shortlist)
    }

    /// Enqueue `DFlash2` + optional teacher-forced `MTP(k_mtp)` on `compute_stream` before a single
    /// CPU-GPU sync (`#529`), eliminating sequential inter-drafter drain bubbles on creative prose.
    pub(crate) fn draft_dflash2_and_mtp_pipelined(
        &mut self,
        cur_tok: u32,
        max_k_df2: usize,
        k_mtp: usize,
    ) -> Result<(crate::blocks::spec::dflash2_w8_host::Df2DraftOut, Vec<u32>), String> {
        let k_mtp = k_mtp.min(2);
        if !low_ir::q4_mtp_ctx_admit_1366_ir(
            self.pos.saturating_sub(1) as u64,
            k_mtp as u64,
            self.max_ctx as u64,
        ) || self.mtp.is_none()
            || self.pos == 0
            || self.sampling_temp > 0.0
            || self.active_slot != 0
            || self.graph_capture_failed
            || self.allow_bitset_active
            || self.cert_head.is_none()
        {
            return Ok((
                self.draft_dflash2_with_step0(cur_tok, max_k_df2)?,
                Vec::new(),
            ));
        }
        self.ensure_verify_pf_scratch_1660(32)?;
        let base_pos = self.pos - 1;
        if !low_ir::q4_mtp_ctx_admit_1366_ir(base_pos as u64, k_mtp as u64, self.max_ctx as u64)
            || self.mtp.as_ref().unwrap().step_graph_failed
        {
            return Ok((
                self.draft_dflash2_with_step0(cur_tok, max_k_df2)?,
                Vec::new(),
            ));
        }
        let forbid_id = low_ir::q4_vf_select_u64_1366_ir(
            self.forbid_thinking,
            crate::qwen_bpe::QWEN_TOK_THINK_OPEN as u64,
            (-1i32) as u32 as u64,
        ) as u32 as i32;
        let shortlist_k = low_ir::mtp_shortlist_k_1116_ir(
            self.adaptive_q6,
            self.sampling_temp == 0.,
            self.has_multilingual_tok.get(),
            base_pos as u64,
        ) as usize;
        let want_mtp_sparse = low_ir::mtp_want_sparse_1116_ir(base_pos as u64);
        if low_ir::q4_mtp_sparse_stale_1366_ir(self.decode_sparse_active, want_mtp_sparse) {
            self.decode_sparse_active = want_mtp_sparse;
            self.decode_graph_logits = [None, None];
            self.decode_graph_nologits = [None, None];
        }
        let graph_key = mtp_graph_key(forbid_id, shortlist_k, want_mtp_sparse, false);
        if low_ir::q4_mtp_graph_key_stale_1366_ir(
            self.mtp.as_ref().unwrap().multi_graph_key as u32 as u64,
            graph_key as u32 as u64,
        ) {
            let mtp = self.mtp.as_mut().unwrap();
            mtp.multi_graphs = core::array::from_fn(|_| None);
            mtp.multi_graph_key = graph_key;
        }
        let (idx_ring_ptr, d_ring_snap_ptr, h_top1_dev_ptr, h_top1_ptr) = {
            let mtp = self.mtp.as_ref().unwrap();
            let ring_ptr = match &mtp.layer0.attn {
                AttnLayerGpu::Qsa { idx_raw_k_ring, .. } => idx_raw_k_ring.ptr,
                _ => 0,
            };
            (
                ring_ptr,
                mtp.d_ring_snap.ptr,
                mtp.h_top1_out.dev_ptr,
                mtp.h_top1_out.host_ptr,
            )
        };
        if self.mtp.as_ref().unwrap().multi_graphs[k_mtp].is_none() {
            self.ctx.sync_compute()?;
            match CapturedGraphExec::capture(&self.ctx, |_| {
                for s in 0..k_mtp.min(Q4_VERIFY_MAX_B_SSOT) {
                    let m_p = h_top1_dev_ptr + 160 + (s * 8) as u64;
                    let id_p = h_top1_dev_ptr + 160 + ((s + 1) * 8) as u64;
                    let pr_p = h_top1_dev_ptr + 64 + (s * 4) as u64;
                    self.record_mtp_draft_step(m_p, id_p, pr_p, forbid_id, shortlist_k)?;
                    if low_ir::q4_mtp_idx_ring_step0_1366_ir(s as u64, idx_ring_ptr) {
                        unsafe {
                            check_cu(
                                (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                    d_ring_snap_ptr,
                                    idx_ring_ptr,
                                    4 * 128 * 4,
                                    self.ctx.compute_stream,
                                ),
                                "DtoD(mtp_ring_snap_pipe)",
                            )?;
                        }
                    }
                }
                Ok(())
            }) {
                Ok(g) => {
                    self.mtp.as_mut().unwrap().multi_graphs[k_mtp] = Some(g);
                }
                Err(_) => {
                    self.mtp.as_mut().unwrap().step_graph_failed = true;
                    return Ok((
                        self.draft_dflash2_with_step0(cur_tok, max_k_df2)?,
                        Vec::new(),
                    ));
                }
            }
        }
        // Ensure any commit_graph needed by flush_mtp_pending is pre-captured BEFORE DFlash2 enqueues
        // (avoids calling sync_compute inside flush_mtp_pending after DFlash2 has already launched).
        let pend_n = self.mtp.as_ref().unwrap().pending_toks.len();
        if low_ir::q4_mtp_commit_graph_eligible_1366_ir(pend_n as u64) {
            let has_cg = if low_ir::q4_mtp_commit_is_small_bucket_1366_ir(pend_n as u64) {
                self.mtp.as_ref().unwrap().commit_graphs[pend_n].is_some()
            } else {
                self.mtp.as_ref().unwrap().commit_graph_64.is_some()
            };
            if !has_cg {
                self.flush_mtp_pending()?;
            }
        }
        let n_df2 = {
            let _nvtx = crate::nvtx_range!("Qwen4::Spec::DFlash2_Draft");
            let head_ref = self.target_head_ref();
            let embed_ptr = self.embed_tokens.dev_ptr();
            let cert_ref = self.cert_head.as_ref();
            let use_shortlist = !self.has_multilingual_tok.get();
            let Some(df2) = &mut self.dflash2 else {
                return Ok(((Vec::new(), None, None, None), Vec::new()));
            };
            df2.enqueue_draft_nosync(
                embed_ptr,
                head_ref,
                cert_ref,
                cur_tok,
                max_k_df2,
                use_shortlist,
            )?
        };
        {
            let _nvtx = crate::nvtx_range!("Qwen4::Spec::MTP_TreeBranch");
            self.flush_mtp_pending()?;
            let d_hc_cur_ptr = self.mtp.as_ref().unwrap().d_hc_cur.ptr;
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                        d_hc_cur_ptr,
                        self.d_hc.ptr,
                        Q4_HC_D * 4,
                        self.ctx.compute_stream,
                    ),
                    "DtoD(mtp_hc_init_pipe)",
                )?;
                let h_meta = h_top1_ptr.add(160) as *mut i32;
                core::ptr::write_volatile(h_meta, cur_tok as i32);
                core::ptr::write_volatile(h_meta.add(1), base_pos as i32);
                for s in 1..=k_mtp.min(Q4_VERIFY_MAX_B_SSOT) {
                    core::ptr::write_volatile(h_meta.add(s * 2 + 1), (base_pos + s) as i32);
                }
            }
            if let Some(g) = self
                .mtp
                .as_ref()
                .and_then(|m| m.multi_graphs[k_mtp].as_ref())
            {
                g.replay()?;
            }
            if let Some(mtp) = &mut self.mtp {
                mtp.committed_pos = base_pos + 1;
            }
        }
        self.ctx.sync_compute()?;
        let df2_out = match &mut self.dflash2 {
            Some(df2) => df2.read_draft_out_after_sync(n_df2),
            None => (Vec::new(), None, None, None),
        };
        let mut mtp_drafts = Vec::with_capacity(k_mtp);
        let mut cum_prob = 1.0f32;
        for s in 0..k_mtp.min(Q4_VERIFY_MAX_B_SSOT) {
            let (best_id, p_top1) = unsafe {
                let h_meta = h_top1_ptr.add(160) as *const i32;
                let h_pr = h_top1_ptr.add(64) as *const f32;
                (
                    core::ptr::read_volatile(h_meta.add((s + 1) * 2)),
                    core::ptr::read_volatile(h_pr.add(s)),
                )
            };
            if !low_ir::q4_mtp_tok_in_vocab_1366_ir(best_id >= 0, best_id.max(0) as u64) {
                break;
            }
            if !low_ir::df2_nonzero_len_1153_ir(s as u64) && p_top1 < 0.08 {
                break;
            }
            if low_ir::df2_nonzero_len_1153_ir(s as u64)
                && (p_top1 < 0.14 || cum_prob * p_top1 < 0.06)
            {
                break;
            }
            mtp_drafts.push(best_id as u32);
            cum_prob *= p_top1;
        }
        Ok((df2_out, mtp_drafts))
    }

    /// Issue `#1663`: Single-sync device-chained `1L NVFP4 MTP` (`t_1`) -> `5L DFlash-2` (`[d_2..d_K]`)
    /// linear hybrid `dMTP` drafter (`+0` extra CUDA Graphs, `+0 B` VRAM, `0` intermediate CPU-GPU sync).
    pub(crate) fn draft_linear_dmtp_1663(
        &mut self,
        cur_tok: u32,
        max_k_df2: usize,
        dmtp_mode: u8,
    ) -> Result<Option<Vec<u32>>, String> {
        if self.mtp.is_none()
            || self.dflash2.is_none()
            || self.pos == 0
            || self.sampling_temp > 0.0
            || self.active_slot != 0
            || self.graph_capture_failed
            || self.allow_bitset_active
            || self.cert_head.is_none()
        {
            return Ok(None);
        }
        self.ensure_verify_pf_scratch_1660(32)?;
        let base_pos = self.pos - 1;
        if !low_ir::q4_mtp_ctx_admit_1366_ir(base_pos as u64, 1, self.max_ctx as u64)
            || self.mtp.as_ref().unwrap().step_graph_failed
        {
            return Ok(None);
        }
        let forbid_id = low_ir::q4_vf_select_u64_1366_ir(
            self.forbid_thinking,
            crate::qwen_bpe::QWEN_TOK_THINK_OPEN as u64,
            (-1i32) as u32 as u64,
        ) as u32 as i32;
        let shortlist_k = low_ir::mtp_shortlist_k_1116_ir(
            self.adaptive_q6,
            true,
            self.has_multilingual_tok.get(),
            base_pos as u64,
        ) as usize;
        let want_mtp_sparse = low_ir::mtp_want_sparse_1116_ir(base_pos as u64);
        if low_ir::q4_mtp_sparse_stale_1366_ir(self.decode_sparse_active, want_mtp_sparse) {
            self.decode_sparse_active = want_mtp_sparse;
            self.decode_graph_logits = [None, None];
            self.decode_graph_nologits = [None, None];
        }
        let graph_key = mtp_graph_key(forbid_id, shortlist_k, want_mtp_sparse, false);
        if low_ir::q4_mtp_graph_key_stale_1366_ir(
            self.mtp.as_ref().unwrap().multi_graph_key as u32 as u64,
            graph_key as u32 as u64,
        ) {
            let mtp = self.mtp.as_mut().unwrap();
            mtp.multi_graphs = core::array::from_fn(|_| None);
            mtp.multi_graph_key = graph_key;
        }
        let (idx_ring_ptr, d_ring_snap_ptr, h_top1_dev_ptr, h_top1_ptr) = {
            let mtp = self.mtp.as_ref().unwrap();
            let ring_ptr = match &mtp.layer0.attn {
                AttnLayerGpu::Qsa { idx_raw_k_ring, .. } => idx_raw_k_ring.ptr,
                _ => 0,
            };
            (
                ring_ptr,
                mtp.d_ring_snap.ptr,
                mtp.h_top1_out.dev_ptr,
                mtp.h_top1_out.host_ptr,
            )
        };
        if self.mtp.as_ref().unwrap().multi_graphs[1].is_none() {
            self.ctx.sync_compute()?;
            match CapturedGraphExec::capture(&self.ctx, |_| {
                let m_p = h_top1_dev_ptr + 160;
                let id_p = h_top1_dev_ptr + 168;
                let pr_p = h_top1_dev_ptr + 64;
                self.record_mtp_draft_step(m_p, id_p, pr_p, forbid_id, shortlist_k)?;
                if low_ir::q4_mtp_idx_ring_step0_1366_ir(0, idx_ring_ptr) {
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                d_ring_snap_ptr,
                                idx_ring_ptr,
                                4 * 128 * 4,
                                self.ctx.compute_stream,
                            ),
                            "DtoD(mtp_ring_snap_dmtp1663)",
                        )?;
                    }
                }
                Ok(())
            }) {
                Ok(g) => {
                    self.mtp.as_mut().unwrap().multi_graphs[1] = Some(g);
                }
                Err(_) => {
                    self.mtp.as_mut().unwrap().step_graph_failed = true;
                    return Ok(None);
                }
            }
        }
        // Pre-warm `DFlash-2` `mask_row` + CUDA Graph if not yet captured before streaming MTP -> DF2.
        if !self
            .dflash2
            .as_ref()
            .unwrap()
            .is_graph_warmed_1663(max_k_df2)
        {
            let _ = self.draft_dflash2_with_step0(cur_tok, max_k_df2)?;
        }
        // 1. Flush any pending MTP KV commits and replay 1-step `MTP` CUDA Graph on `compute_stream`.
        self.flush_mtp_pending()?;
        let d_hc_cur_ptr = self.mtp.as_ref().unwrap().d_hc_cur.ptr;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                    d_hc_cur_ptr,
                    self.d_hc.ptr,
                    Q4_HC_D * 4,
                    self.ctx.compute_stream,
                ),
                "DtoD(mtp_hc_init_dmtp1663)",
            )?;
            let h_meta = h_top1_ptr.add(160) as *mut i32;
            core::ptr::write_volatile(h_meta, cur_tok as i32);
            core::ptr::write_volatile(h_meta.add(1), base_pos as i32);
            core::ptr::write_volatile(h_meta.add(3), (base_pos + 1) as i32);
        }
        if let Some(g) = self.mtp.as_ref().and_then(|m| m.multi_graphs[1].as_ref()) {
            g.replay()?;
        }
        if let Some(mtp) = &mut self.mtp {
            mtp.committed_pos = base_pos + 1;
        }
        // 2. Zero-sync device handoff (`t1_id`, `t1_prob`) from `MTP` output into `DFlash-2` `step_meta[273..275]`.
        let (dst_t1_dev, dst_p1_dev) = self.dflash2.as_ref().unwrap().dmtp_handoff_dev_ptrs_1663();
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                    dst_t1_dev,
                    h_top1_dev_ptr + 168,
                    4,
                    self.ctx.compute_stream,
                ),
                "DtoD(dmtp1663_t1_id)",
            )?;
            check_cu(
                (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                    dst_p1_dev,
                    h_top1_dev_ptr + 64,
                    4,
                    self.ctx.compute_stream,
                ),
                "DtoD(dmtp1663_t1_prob)",
            )?;
        }
        let pin_tau =
            (crate::generated_spec::Q4_LINEAR_DMTP_PIN_TAU_MILLI_1663_SSOT as f32) * 0.001f32;
        let head_ref = self.target_head_ref();
        let embed_ptr = self.embed_tokens.dev_ptr();
        let cert_ref = self.cert_head.as_ref();
        let use_shortlist = !self.has_multilingual_tok.get();
        let n_df2 = self
            .dflash2
            .as_mut()
            .unwrap()
            .enqueue_draft_nosync_dmtp_1663(
                embed_ptr,
                head_ref,
                cert_ref,
                cur_tok,
                max_k_df2,
                use_shortlist,
                dmtp_mode,
                pin_tau,
            )?;
        // 3. Single CPU-GPU sync after BOTH `1L MTP` and `5L DFlash-2` finish!
        self.ctx.sync_compute()?;
        let (mtp_t1, mtp_p1) = unsafe {
            let h_meta = h_top1_ptr.add(160) as *const i32;
            let h_pr = h_top1_ptr.add(64) as *const f32;
            (
                core::ptr::read_volatile(h_meta.add(2)),
                core::ptr::read_volatile(h_pr),
            )
        };
        let drafts = self
            .dflash2
            .as_mut()
            .unwrap()
            .read_linear_dmtp_drafts_1663(n_df2, mtp_t1, mtp_p1, max_k_df2);
        Ok(Some(drafts))
    }

    pub(crate) fn flush_mtp_pending(&mut self) -> Result<(), String> {
        let (toks, start_pos, pending_ptr) = {
            let Some(mtp) = self.mtp.as_mut() else {
                return Ok(());
            };
            if mtp.pending_toks.is_empty() {
                return Ok(());
            }
            (
                core::mem::take(&mut mtp.pending_toks),
                mtp.committed_pos,
                mtp.d_pending_hc.ptr,
            )
        };
        self.commit_mtp_kv_batch(pending_ptr, &toks, start_pos)
    }

    pub(crate) fn enqueue_mtp_pending(
        &mut self,
        hc_src_ptr: CUdeviceptr,
        toks: &[u32],
    ) -> Result<(), String> {
        if toks.is_empty() || self.mtp.is_none() {
            return Ok(());
        }
        if low_ir::ms_slot_is_extra_1115_ir(self.active_slot as u64) {
            let start_pos = self.mtp.as_ref().unwrap().committed_pos;
            return self.commit_mtp_kv_batch(hc_src_ptr, toks, start_pos);
        }
        if low_ir::mtp_pending_needs_flush_1116_ir(
            self.mtp.as_ref().unwrap().pending_toks.len() as u64,
            toks.len() as u64,
        ) {
            self.ensure_verify_pf_scratch_1660(MTP_COMMIT_CHUNK)?;
            self.flush_mtp_pending()?;
        }
        let mtp = self.mtp.as_mut().unwrap();
        let mut rem = toks;
        let mut cur_src = hc_src_ptr;
        while !rem.is_empty() {
            let space = MTP_COMMIT_CHUNK - mtp.pending_toks.len();
            let take = rem.len().min(space);
            let dst = mtp.d_pending_hc.ptr + (mtp.pending_toks.len() * Q4_HC_D * 4) as u64;
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                        dst,
                        cur_src,
                        take * Q4_HC_D * 4,
                        self.ctx.compute_stream,
                    ),
                    "DtoD(mtp_pending_hc)",
                )?;
            }
            mtp.pending_toks.extend_from_slice(&rem[..take]);
            rem = &rem[take..];
            cur_src += (take * Q4_HC_D * 4) as u64;
            if !rem.is_empty() {
                self.ensure_verify_pf_scratch_1660(MTP_COMMIT_CHUNK)?;
                self.flush_mtp_pending()?;
                return self.enqueue_mtp_pending(cur_src, rem);
            }
        }
        Ok(())
    }

    pub(crate) fn record_mtp_commit_step(
        &self,
        hc_sub: CUdeviceptr,
        toks_ptr: CUdeviceptr,
        metas_ptr: CUdeviceptr,
        m: usize,
    ) -> Result<(), String> {
        let pf = self.pf_scratch.as_ref().unwrap();
        let pf_ple_val = pf.ple_val.ptr;
        let pf_sh_out = pf.sh_out.ptr;
        let pf_branch = pf.branch.ptr;
        let pf_hc_norm = pf.hc_norm.ptr;
        let pf_hc_low = pf.hc_low.ptr;
        let pf_qkv = pf.qkv.ptr;
        let pf_qkv_norm = pf.qkv_norm.ptr;
        let pf_attn_raw = pf.attn_raw.ptr;
        let pf_k_tmp = pf.k_tmp.ptr;
        let pf_v_tmp = pf.v_tmp.ptr;
        let pf_flist_xq = pf.flist_xq.ptr;
        let pf_flist_xsc = pf.flist_xsc.ptr;
        pf.x_q8_src.set(0);
        pf.x_bf16_src.set(0);
        pf.x_quant_fmt.set(-1);

        let mtp = self.mtp.as_ref().unwrap();
        {
            let mut emb = self.embed_tokens.dev_ptr();
            let mut tid_zero = 0i32;
            let mut tids = toks_ptr;
            let mut out = pf_ple_val;
            let mut a: [*mut c_void; 4] = [
                (&mut emb as *mut CUdeviceptr).cast(),
                (&mut tid_zero as *mut i32).cast(),
                (&mut tids as *mut CUdeviceptr).cast(),
                (&mut out as *mut CUdeviceptr).cast(),
            ];
            self.launch_pdl(
                self.fns.mtp_embed_f32,
                (Q4_D / 256) as u32,
                m as u32,
                256,
                &mut a,
            )?;
        }
        {
            let mut xi = pf_ple_val;
            let mut gm = mtp.pre_fc_norm_emb.ptr;
            let mut yo = pf_sh_out;
            let mut dim = Q4_D as i32;
            let mut zc = self.zero_centered;
            let mut a: [*mut c_void; 5] = [
                (&mut xi as *mut CUdeviceptr).cast(),
                (&mut gm as *mut CUdeviceptr).cast(),
                (&mut yo as *mut CUdeviceptr).cast(),
                (&mut dim as *mut i32).cast(),
                (&mut zc as *mut i32).cast(),
            ];
            self.launch_pdl(self.fns.mtp_rmsnorm, 1, m as u32, 256, &mut a)?;
        }
        pf.x_q8_src.set(0);
        self.gemv_dense_b8(
            &mtp.fc_embedding,
            pf_sh_out,
            pf_branch,
            Q4_D as i32,
            Q4_D as i32,
            m as i32,
            0,
        )?;
        {
            let mut xi = hc_sub;
            let mut gm = mtp.pre_fc_norm_hid.ptr;
            let mut yo = pf_hc_norm;
            let mut dim = Q4_HC_D as i32;
            let mut zc = self.zero_centered;
            let mut a: [*mut c_void; 5] = [
                (&mut xi as *mut CUdeviceptr).cast(),
                (&mut gm as *mut CUdeviceptr).cast(),
                (&mut yo as *mut CUdeviceptr).cast(),
                (&mut dim as *mut i32).cast(),
                (&mut zc as *mut i32).cast(),
            ];
            self.launch_pdl(self.fns.mtp_rmsnorm, 1, m as u32, 256, &mut a)?;
        }
        pf.x_q8_src.set(0);
        if low_ir::q4_mtp_commit_use_fused_4x_1366_ir(m as u64) {
            self.gemv_dense_b8(
                &mtp.fc_hidden,
                pf_hc_norm,
                pf_qkv,
                Q4_D as i32,
                Q4_D as i32,
                (4 * m) as i32,
                0,
            )?;
        } else {
            self.pf_gemm_dense(
                &mtp.fc_hidden,
                pf_hc_norm,
                pf_qkv,
                (4 * m) as i32,
                Q4_D as i32,
                Q4_D as i32,
                0,
            )?;
        }
        {
            let mut hp = pf_qkv;
            let mut ep = pf_branch;
            let mut ho = mtp.d_commit_hc.ptr;
            let mut a: [*mut c_void; 3] = [
                (&mut hp as *mut CUdeviceptr).cast(),
                (&mut ep as *mut CUdeviceptr).cast(),
                (&mut ho as *mut CUdeviceptr).cast(),
            ];
            self.launch_pdl(
                self.fns.mtp_fuse_hc,
                (Q4_D / 256) as u32,
                (4 * m) as u32,
                256,
                &mut a,
            )?;
        }
        {
            let hc = &mtp.layer0.attn_hc;
            let (fuse_q, is_fp8) = match &hc.mix_down {
                DenseWeight::BlockQuant(bq) => (true, bq.fmt == dense_quant::Q4DenseFmt::Fp8),
                _ => (false, false),
            };
            let mut st = mtp.d_commit_hc.ptr;
            let mut br_null: CUdeviceptr = 0;
            let mut ij_null: CUdeviceptr = 0;
            let mut gm = hc.hc_norm.ptr;
            let mut dst = pf_hc_norm;
            let mut zc = self.zero_centered | low_ir::q4_vf_hc_fp8_bit_1366_ir(is_fp8) as i32;
            let mut xqo = low_ir::q4_vf_select_u64_1366_ir(fuse_q, pf_flist_xq, 0);
            let mut xsco = low_ir::q4_vf_select_u64_1366_ir(fuse_q, pf_flist_xsc, 0);
            let mut a_norm: [*mut c_void; 8] = [
                (&mut st as *mut CUdeviceptr).cast(),
                (&mut br_null as *mut CUdeviceptr).cast(),
                (&mut ij_null as *mut CUdeviceptr).cast(),
                (&mut gm as *mut CUdeviceptr).cast(),
                (&mut dst as *mut CUdeviceptr).cast(),
                (&mut zc as *mut i32).cast(),
                (&mut xqo as *mut CUdeviceptr).cast(),
                (&mut xsco as *mut CUdeviceptr).cast(),
            ];
            self.launch_pdl(self.fns.hc_norm4, 4, m as u32, 256, &mut a_norm)?;
            pf.x_q8_src
                .set(low_ir::q4_vf_select_u64_1366_ir(fuse_q, pf_hc_norm, 0));
            pf.x_quant_fmt.set(low_ir::q4_vf_select_u64_1366_ir(
                fuse_q,
                low_ir::q4_vf_hc_quant_fmt_1366_ir(is_fp8),
                (-1i32) as u32 as u64,
            ) as u32 as i32);
            match (&hc.mix_down, &hc.mix_up) {
                (DenseWeight::BlockQuant(md), DenseWeight::BlockQuant(mu)) => {
                    self.run_hc_bq_b(
                        md,
                        mu,
                        None,
                        pf_hc_norm,
                        pf_hc_low,
                        0,
                        pf_attn_raw,
                        m as i32,
                    )?;
                }
                (DenseWeight::Bf16(md_buf), DenseWeight::Bf16(mu_buf)) => {
                    self.gemv_b8(
                        md_buf.ptr,
                        pf_hc_norm,
                        pf_hc_low,
                        Q4_HC_LOW as i32,
                        Q4_HC_D as i32,
                        m as i32,
                        1,
                    )?;
                    let mut mu = mu_buf.ptr;
                    let mut hl = pf_hc_low;
                    let mut hn = pf_hc_norm;
                    let mut out = pf_attn_raw;
                    let mut bb = m as i32;
                    let mut a_mix: [*mut c_void; 5] = [
                        (&mut mu as *mut CUdeviceptr).cast(),
                        (&mut hl as *mut CUdeviceptr).cast(),
                        (&mut hn as *mut CUdeviceptr).cast(),
                        (&mut out as *mut CUdeviceptr).cast(),
                        (&mut bb as *mut i32).cast(),
                    ];
                    self.launch(
                        self.fns.hc_up_mix4_b8,
                        (Q4_D / 8) as u32,
                        (m as u32).div_ceil(8),
                        256,
                        &mut a_mix,
                    )?;
                }
                _ => return Err("unsupported MTP HyperConnGpu weights".into()),
            }
            pf.x_q8_src.set(0);
            pf.x_quant_fmt.set(-1);
        }
        if let AttnLayerGpu::Qsa {
            k_proj,
            v_proj,
            q_norm,
            k_norm,
            k_cache,
            v_cache,
            k_scales,
            v_scales,
            index_qk_proj,
            idx_q_norm,
            idx_k_norm,
            idx_raw_k_ring,
            idx_block_k,
            ..
        } = &mtp.layer0.attn
        {
            let mut idx_done = false;
            match (k_proj, v_proj) {
                (DenseWeight::BlockQuant(bq_k), DenseWeight::BlockQuant(bq_v))
                    if bq_k.fmt == bq_v.fmt =>
                {
                    let t2_idx = match index_qk_proj {
                        Some(DenseWeight::BlockQuant(bq_idx)) if bq_idx.fmt == bq_k.fmt => {
                            idx_done = true;
                            Some((bq_idx, pf_qkv_norm, 640))
                        }
                        _ => None,
                    };
                    let (xq_p, xs_p) = if low_ir::q4_vf_bq_non_fp8_batch_1366_ir(
                        m as u64,
                        bq_k.fmt == dense_quant::Q4DenseFmt::Fp8,
                    ) {
                        self.ensure_verify_xq_i8(pf_attn_raw, Q4_D as i32, m as i32)?
                    } else {
                        (0, 0)
                    };
                    self.gemv_bq_multi4_launch(
                        (bq_k, pf_k_tmp, 512),
                        (bq_v, pf_v_tmp, 512),
                        t2_idx,
                        None,
                        pf_attn_raw,
                        xq_p,
                        xs_p,
                        Q4_D as i32,
                        m as i32,
                    )?;
                }
                _ => {
                    self.gemv_dense_b8(
                        k_proj,
                        pf_attn_raw,
                        pf_k_tmp,
                        512,
                        Q4_D as i32,
                        m as i32,
                        0,
                    )?;
                    self.gemv_dense_b8(
                        v_proj,
                        pf_attn_raw,
                        pf_v_tmp,
                        512,
                        Q4_D as i32,
                        m as i32,
                        0,
                    )?;
                }
            }
            if let Some(idx_proj) = index_qk_proj {
                if !idx_done {
                    self.gemv_dense_b8(
                        idx_proj,
                        pf_attn_raw,
                        pf_qkv_norm,
                        640,
                        Q4_D as i32,
                        m as i32,
                        0,
                    )?;
                }
            }
            {
                let mut qp_null: CUdeviceptr = 0;
                let mut kp = pf_k_tmp;
                let mut vp = pf_v_tmp;
                let mut qn = q_norm.ptr;
                let mut kn = k_norm.ptr;
                let mut ifr = self.inv_freq32.ptr;
                let mut qo_null: CUdeviceptr = 0;
                let mut qg_null: CUdeviceptr = 0;
                let mut kc = k_cache.ptr;
                let mut vc = v_cache.ptr;
                let mut ks = k_scales.as_ref().map_or(0, |b| b.ptr);
                let mut vs = v_scales.as_ref().map_or(0, |b| b.ptr);
                let mut sm = metas_ptr;
                let mut ki8 = self.kv_mode;
                let mut zc = self.zero_centered;
                let mut a_kv: [*mut c_void; 15] = [
                    (&mut qp_null as *mut CUdeviceptr).cast(),
                    (&mut kp as *mut CUdeviceptr).cast(),
                    (&mut vp as *mut CUdeviceptr).cast(),
                    (&mut qn as *mut CUdeviceptr).cast(),
                    (&mut kn as *mut CUdeviceptr).cast(),
                    (&mut ifr as *mut CUdeviceptr).cast(),
                    (&mut qo_null as *mut CUdeviceptr).cast(),
                    (&mut qg_null as *mut CUdeviceptr).cast(),
                    (&mut kc as *mut CUdeviceptr).cast(),
                    (&mut vc as *mut CUdeviceptr).cast(),
                    (&mut ks as *mut CUdeviceptr).cast(),
                    (&mut vs as *mut CUdeviceptr).cast(),
                    (&mut sm as *mut CUdeviceptr).cast(),
                    (&mut ki8 as *mut i32).cast(),
                    (&mut zc as *mut i32).cast(),
                ];
                self.launch_pdl(self.fns.qsa_norm_rope_kv_write, 2, m as u32, 256, &mut a_kv)?;
            }
            if let (Some(_), Some(iqn), Some(ikn)) = (index_qk_proj, idx_q_norm, idx_k_norm) {
                let mut ip = pf_qkv_norm;
                let mut qnw = iqn.ptr;
                let mut knw = ikn.ptr;
                let mut ifr = self.inv_freq32.ptr;
                let mut irk = idx_raw_k_ring.ptr;
                let mut sm = metas_ptr;
                let mut zc = self.zero_centered;
                let mut iqo_null: CUdeviceptr = 0;
                let mut ibk = idx_block_k.ptr;
                let mut alt_null: CUdeviceptr = 0;
                let mut ia: [*mut c_void; 10] = [
                    (&mut ip as *mut CUdeviceptr).cast(),
                    (&mut qnw as *mut CUdeviceptr).cast(),
                    (&mut knw as *mut CUdeviceptr).cast(),
                    (&mut ifr as *mut CUdeviceptr).cast(),
                    (&mut irk as *mut CUdeviceptr).cast(),
                    (&mut sm as *mut CUdeviceptr).cast(),
                    (&mut zc as *mut i32).cast(),
                    (&mut iqo_null as *mut CUdeviceptr).cast(),
                    (&mut ibk as *mut CUdeviceptr).cast(),
                    (&mut alt_null as *mut CUdeviceptr).cast(),
                ];
                self.launch_pdl(self.fns.vf_qsa_idx_prep, 5, m as u32, 128, &mut ia)?;
                let mut bb = m as i32;
                let mut snap_null: CUdeviceptr = 0;
                let mut ca: [*mut c_void; 5] = [
                    (&mut ip as *mut CUdeviceptr).cast(),
                    (&mut irk as *mut CUdeviceptr).cast(),
                    (&mut sm as *mut CUdeviceptr).cast(),
                    (&mut bb as *mut i32).cast(),
                    (&mut snap_null as *mut CUdeviceptr).cast(),
                ];
                self.launch_pdl(self.fns.vf_qsa_idx_ring_commit, 1, 1, 128, &mut ca)?;
            }
        }
        pf.x_q8_src.set(0);
        pf.x_bf16_src.set(0);
        pf.x_quant_fmt.set(-1);
        Ok(())
    }

    /// Teacher-forced KV-only MTP state commit (`#524`): advances `mtp.layer0.attn`'s QSA KV cache
    /// and sparse indexer (`idx_raw_k_ring` + `idx_block_k`) across `(hc_l39[0..n], next_toks[0..n])`
    /// at MTP positions `start_pos .. start_pos + n`, skipping `q_proj`, `qsa_attn`, `o_proj`, and `MoE`!
    pub(crate) fn commit_mtp_kv_batch(
        &mut self,
        hc_l39_ptr: CUdeviceptr,
        next_toks: &[u32],
        start_pos: usize,
    ) -> Result<(), String> {
        if !low_ir::df2_nonzero_len_1153_ir(next_toks.len() as u64) || self.mtp.is_none() {
            return Ok(());
        }
        self.ensure_verify_pf_scratch_1660(MTP_COMMIT_CHUNK)?;
        let n_tot = next_toks.len().min(self.max_ctx.saturating_sub(start_pos));
        let (pending_hc_ptr, h_host_ptr, h_dev_ptr, can_graph_commit) = {
            let mtp = self.mtp.as_ref().unwrap();
            (
                mtp.d_pending_hc.ptr,
                mtp.h_commit_toks.host_ptr,
                mtp.h_commit_toks.dev_ptr,
                low_ir::q4_mtp_commit_graph_eligible_1366_ir(n_tot as u64)
                    && self.active_slot == 0
                    && !self.graph_capture_failed
                    && !mtp.commit_graph_failed
                    && hc_l39_ptr == mtp.d_pending_hc.ptr,
            )
        };
        if can_graph_commit {
            let toks_dev = h_dev_ptr;
            let metas_dev = h_dev_ptr + (MTP_COMMIT_CHUNK * 4) as u64;
            unsafe {
                let h_i32 = h_host_ptr as *mut i32;
                for (i, &t) in next_toks[..n_tot.min(Q4_MTP_COMMIT_CHUNK_SSOT)]
                    .iter()
                    .enumerate()
                {
                    core::ptr::write_volatile(h_i32.add(i), t as i32);
                    core::ptr::write_volatile(h_i32.add(MTP_COMMIT_CHUNK + i * 2), t as i32);
                    core::ptr::write_volatile(
                        h_i32.add(MTP_COMMIT_CHUNK + i * 2 + 1),
                        (start_pos + i) as i32,
                    );
                }
            }
            let need_cap = if low_ir::q4_mtp_commit_is_small_bucket_1366_ir(n_tot as u64) {
                self.mtp.as_ref().unwrap().commit_graphs[n_tot].is_none()
            } else {
                self.mtp.as_ref().unwrap().commit_graph_64.is_none()
            };
            if need_cap {
                self.ctx.sync_compute()?;
                match CapturedGraphExec::capture(&self.ctx, |_| {
                    self.record_mtp_commit_step(pending_hc_ptr, toks_dev, metas_dev, n_tot)
                }) {
                    Ok(g) => {
                        let mtp = self.mtp.as_mut().unwrap();
                        if low_ir::q4_mtp_commit_is_small_bucket_1366_ir(n_tot as u64) {
                            mtp.commit_graphs[n_tot] = Some(g);
                        } else {
                            mtp.commit_graph_64 = Some(g);
                        }
                    }
                    Err(_) => {
                        self.mtp.as_mut().unwrap().commit_graph_failed = true;
                    }
                }
            }
            if let Some(g) = self
                .mtp
                .as_ref()
                .filter(|m| !m.commit_graph_failed)
                .and_then(|m| {
                    if low_ir::q4_mtp_commit_is_small_bucket_1366_ir(n_tot as u64) {
                        m.commit_graphs[n_tot].as_ref()
                    } else {
                        m.commit_graph_64.as_ref()
                    }
                })
            {
                g.replay()?;
                if let Some(mtp) = &mut self.mtp {
                    mtp.committed_pos = start_pos + n_tot;
                }
                return Ok(());
            }
        }
        let mut off = 0usize;
        while low_ir::q4_mtp_commit_has_more_1366_ir(off as u64, n_tot as u64) {
            let chunk_n = (n_tot - off).min(MTP_COMMIT_BUF_CAP);
            let slot_off = 256 + start_pos + off;
            let d_toks_base = {
                let mtp = self.mtp.as_ref().unwrap();
                unsafe {
                    let h_base = (mtp.h_commit_toks.host_ptr as *mut i32).add(slot_off);
                    let h_toks = core::slice::from_raw_parts_mut(h_base, chunk_n);
                    for (i, &t) in next_toks[off..off + chunk_n].iter().enumerate() {
                        h_toks[i] = t as i32;
                    }
                    let d_dst = mtp.d_commit_toks.ptr + (slot_off * 4) as u64;
                    check_cu(
                        (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                            d_dst,
                            h_base.cast(),
                            chunk_n * 4,
                            self.ctx.compute_stream,
                        ),
                        "HtoDAsync(mtp_commit_toks)",
                    )?;
                    d_dst
                }
            };
            let mut sub_off = 0usize;
            while low_ir::q4_mtp_commit_has_more_1366_ir(sub_off as u64, chunk_n as u64) {
                let m = (chunk_n - sub_off)
                    .min(MTP_COMMIT_CHUNK)
                    .min(self.max_ctx.saturating_sub(start_pos + off + sub_off));
                if !low_ir::df2_nonzero_len_1153_ir(m as u64) {
                    break;
                }
                let sub_pos = (start_pos + off + sub_off) as i32;
                let hc_sub = hc_l39_ptr + ((off + sub_off) * Q4_HC_D * 4) as u64;
                let pf = self.pf_scratch.as_ref().unwrap();
                let pf_ple_val = pf.ple_val.ptr;
                let pf_sh_out = pf.sh_out.ptr;
                let pf_branch = pf.branch.ptr;
                let pf_hc_norm = pf.hc_norm.ptr;
                let pf_hc_low = pf.hc_low.ptr;
                let pf_qkv = pf.qkv.ptr;
                let pf_qkv_norm = pf.qkv_norm.ptr;
                let pf_attn_raw = pf.attn_raw.ptr;
                let pf_k_tmp = pf.k_tmp.ptr;
                let pf_v_tmp = pf.v_tmp.ptr;
                let pf_flist_xq = pf.flist_xq.ptr;
                let pf_flist_xsc = pf.flist_xsc.ptr;
                pf.x_q8_src.set(0);
                pf.x_bf16_src.set(0);
                pf.x_quant_fmt.set(-1);

                let mtp = self.mtp.as_ref().unwrap();
                {
                    let mut emb = self.embed_tokens.dev_ptr();
                    let mut tid_zero = 0i32;
                    let mut tids = d_toks_base + (sub_off * 4) as u64;
                    let mut out = pf_ple_val;
                    let mut a: [*mut c_void; 4] = [
                        (&mut emb as *mut CUdeviceptr).cast(),
                        (&mut tid_zero as *mut i32).cast(),
                        (&mut tids as *mut CUdeviceptr).cast(),
                        (&mut out as *mut CUdeviceptr).cast(),
                    ];
                    self.launch(
                        self.fns.mtp_embed_f32,
                        (Q4_D / 256) as u32,
                        m as u32,
                        256,
                        &mut a,
                    )?;
                }
                {
                    let mut xi = pf_ple_val;
                    let mut gm = mtp.pre_fc_norm_emb.ptr;
                    let mut yo = pf_sh_out;
                    let mut dim = Q4_D as i32;
                    let mut zc = self.zero_centered;
                    let mut a: [*mut c_void; 5] = [
                        (&mut xi as *mut CUdeviceptr).cast(),
                        (&mut gm as *mut CUdeviceptr).cast(),
                        (&mut yo as *mut CUdeviceptr).cast(),
                        (&mut dim as *mut i32).cast(),
                        (&mut zc as *mut i32).cast(),
                    ];
                    self.launch(self.fns.mtp_rmsnorm, 1, m as u32, 256, &mut a)?;
                }
                pf.x_q8_src.set(0);
                if low_ir::q4_mtp_commit_use_fused_1366_ir(m as u64) {
                    self.gemv_dense_b8(
                        &mtp.fc_embedding,
                        pf_sh_out,
                        pf_branch,
                        Q4_D as i32,
                        Q4_D as i32,
                        m as i32,
                        0,
                    )?;
                } else {
                    self.pf_gemm_dense(
                        &mtp.fc_embedding,
                        pf_sh_out,
                        pf_branch,
                        m as i32,
                        Q4_D as i32,
                        Q4_D as i32,
                        0,
                    )?;
                }

                {
                    let mut xi = hc_sub;
                    let mut gm = mtp.pre_fc_norm_hid.ptr;
                    let mut yo = pf_hc_norm;
                    let mut dim = Q4_HC_D as i32;
                    let mut zc = self.zero_centered;
                    let mut a: [*mut c_void; 5] = [
                        (&mut xi as *mut CUdeviceptr).cast(),
                        (&mut gm as *mut CUdeviceptr).cast(),
                        (&mut yo as *mut CUdeviceptr).cast(),
                        (&mut dim as *mut i32).cast(),
                        (&mut zc as *mut i32).cast(),
                    ];
                    self.launch(self.fns.mtp_rmsnorm, 1, m as u32, 256, &mut a)?;
                }
                pf.x_q8_src.set(0);
                if low_ir::q4_mtp_commit_use_fused_1366_ir(m as u64) {
                    self.gemv_dense_b8(
                        &mtp.fc_hidden,
                        pf_hc_norm,
                        pf_qkv,
                        Q4_D as i32,
                        Q4_D as i32,
                        (4 * m) as i32,
                        0,
                    )?;
                } else {
                    self.pf_gemm_dense(
                        &mtp.fc_hidden,
                        pf_hc_norm,
                        pf_qkv,
                        (4 * m) as i32,
                        Q4_D as i32,
                        Q4_D as i32,
                        0,
                    )?;
                }
                {
                    let mut hp = pf_qkv;
                    let mut ep = pf_branch;
                    let mut ho = mtp.d_commit_hc.ptr;
                    let mut a: [*mut c_void; 3] = [
                        (&mut hp as *mut CUdeviceptr).cast(),
                        (&mut ep as *mut CUdeviceptr).cast(),
                        (&mut ho as *mut CUdeviceptr).cast(),
                    ];
                    self.launch(
                        self.fns.mtp_fuse_hc,
                        (Q4_D / 256) as u32,
                        (4 * m) as u32,
                        256,
                        &mut a,
                    )?;
                }

                // attn_hc -> x_mtp in `pf_attn_raw` (leaves `pf.hc` and `pf.x` untouched!)
                {
                    let hc = &mtp.layer0.attn_hc;
                    let (fuse_q, is_fp8) = match &hc.mix_down {
                        DenseWeight::BlockQuant(bq) => {
                            (true, bq.fmt == dense_quant::Q4DenseFmt::Fp8)
                        }
                        _ => (false, false),
                    };
                    let mut st = mtp.d_commit_hc.ptr;
                    let mut br_null: CUdeviceptr = 0;
                    let mut ij_null: CUdeviceptr = 0;
                    let mut gm = hc.hc_norm.ptr;
                    let mut dst = pf_hc_norm;
                    let mut zc =
                        self.zero_centered | low_ir::q4_vf_hc_fp8_bit_1366_ir(is_fp8) as i32;
                    let mut xqo = low_ir::q4_vf_select_u64_1366_ir(fuse_q, pf_flist_xq, 0);
                    let mut xsco = low_ir::q4_vf_select_u64_1366_ir(fuse_q, pf_flist_xsc, 0);
                    let mut a_norm: [*mut c_void; 8] = [
                        (&mut st as *mut CUdeviceptr).cast(),
                        (&mut br_null as *mut CUdeviceptr).cast(),
                        (&mut ij_null as *mut CUdeviceptr).cast(),
                        (&mut gm as *mut CUdeviceptr).cast(),
                        (&mut dst as *mut CUdeviceptr).cast(),
                        (&mut zc as *mut i32).cast(),
                        (&mut xqo as *mut CUdeviceptr).cast(),
                        (&mut xsco as *mut CUdeviceptr).cast(),
                    ];
                    self.launch_pdl(self.fns.hc_norm4, 4, m as u32, 256, &mut a_norm)?;
                    pf.x_q8_src
                        .set(low_ir::q4_vf_select_u64_1366_ir(fuse_q, pf_hc_norm, 0));
                    pf.x_quant_fmt.set(low_ir::q4_vf_select_u64_1366_ir(
                        fuse_q,
                        low_ir::q4_vf_hc_quant_fmt_1366_ir(is_fp8),
                        (-1i32) as u32 as u64,
                    ) as u32 as i32);
                    match (&hc.mix_down, &hc.mix_up) {
                        (DenseWeight::BlockQuant(md), DenseWeight::BlockQuant(mu)) => {
                            self.run_hc_bq_b(
                                md,
                                mu,
                                None,
                                pf_hc_norm,
                                pf_hc_low,
                                0,
                                pf_attn_raw,
                                m as i32,
                            )?;
                        }
                        (DenseWeight::Bf16(md_buf), DenseWeight::Bf16(mu_buf)) => {
                            self.gemv_b8(
                                md_buf.ptr,
                                pf_hc_norm,
                                pf_hc_low,
                                Q4_HC_LOW as i32,
                                Q4_HC_D as i32,
                                m as i32,
                                1,
                            )?;
                            let mut mu = mu_buf.ptr;
                            let mut hl = pf_hc_low;
                            let mut hn = pf_hc_norm;
                            let mut out = pf_attn_raw;
                            let mut bb = m as i32;
                            let mut a_mix: [*mut c_void; 5] = [
                                (&mut mu as *mut CUdeviceptr).cast(),
                                (&mut hl as *mut CUdeviceptr).cast(),
                                (&mut hn as *mut CUdeviceptr).cast(),
                                (&mut out as *mut CUdeviceptr).cast(),
                                (&mut bb as *mut i32).cast(),
                            ];
                            self.launch(
                                self.fns.hc_up_mix4_b8,
                                (Q4_D / 8) as u32,
                                (m as u32).div_ceil(8),
                                256,
                                &mut a_mix,
                            )?;
                        }
                        _ => return Err("unsupported MTP HyperConnGpu weights".into()),
                    }
                    pf.x_q8_src.set(0);
                    pf.x_quant_fmt.set(-1);
                }

                if let AttnLayerGpu::Qsa {
                    k_proj,
                    v_proj,
                    q_norm,
                    k_norm,
                    k_cache,
                    v_cache,
                    k_scales,
                    v_scales,
                    index_qk_proj,
                    idx_q_norm,
                    idx_k_norm,
                    idx_raw_k_ring,
                    idx_block_k,
                    ..
                } = &mtp.layer0.attn
                {
                    let mut idx_done = false;
                    match (k_proj, v_proj) {
                        (DenseWeight::BlockQuant(bq_k), DenseWeight::BlockQuant(bq_v))
                            if bq_k.fmt == bq_v.fmt =>
                        {
                            let t2_idx = match index_qk_proj {
                                Some(DenseWeight::BlockQuant(bq_idx)) if bq_idx.fmt == bq_k.fmt => {
                                    idx_done = true;
                                    Some((bq_idx, pf_qkv_norm, 640))
                                }
                                _ => None,
                            };
                            let (xq_p, xs_p) = if low_ir::q4_vf_bq_non_fp8_batch_1366_ir(
                                m as u64,
                                bq_k.fmt == dense_quant::Q4DenseFmt::Fp8,
                            ) {
                                self.ensure_verify_xq_i8(pf_attn_raw, Q4_D as i32, m as i32)?
                            } else {
                                (0, 0)
                            };
                            self.gemv_bq_multi4_launch(
                                (bq_k, pf_k_tmp, 512),
                                (bq_v, pf_v_tmp, 512),
                                t2_idx,
                                None,
                                pf_attn_raw,
                                xq_p,
                                xs_p,
                                Q4_D as i32,
                                m as i32,
                            )?;
                        }
                        _ => {
                            self.pf_gemm_dense(
                                k_proj,
                                pf_attn_raw,
                                pf_k_tmp,
                                m as i32,
                                512,
                                Q4_D as i32,
                                0,
                            )?;
                            self.pf_gemm_dense(
                                v_proj,
                                pf_attn_raw,
                                pf_v_tmp,
                                m as i32,
                                512,
                                Q4_D as i32,
                                0,
                            )?;
                        }
                    }
                    if let Some(idx_proj) = index_qk_proj {
                        if !idx_done {
                            self.pf_gemm_dense(
                                idx_proj,
                                pf_attn_raw,
                                pf_qkv_norm,
                                m as i32,
                                640,
                                Q4_D as i32,
                                0,
                            )?;
                        }
                    }
                    {
                        let mut qp_null: CUdeviceptr = 0;
                        let mut kp = pf_k_tmp;
                        let mut vp = pf_v_tmp;
                        let mut qn = q_norm.ptr;
                        let mut kn = k_norm.ptr;
                        let mut ifr = self.inv_freq32.ptr;
                        let mut qo_null: CUdeviceptr = 0;
                        let mut qg_null: CUdeviceptr = 0;
                        let mut kc = k_cache.ptr;
                        let mut vc = v_cache.ptr;
                        let mut ks = k_scales.as_ref().map_or(0, |b| b.ptr);
                        let mut vs = v_scales.as_ref().map_or(0, |b| b.ptr);
                        let mut sp = sub_pos;
                        let mut ki8 = self.kv_mode;
                        let mut zc = self.zero_centered;
                        let mut a_kv: [*mut c_void; 15] = [
                            (&mut qp_null as *mut CUdeviceptr).cast(),
                            (&mut kp as *mut CUdeviceptr).cast(),
                            (&mut vp as *mut CUdeviceptr).cast(),
                            (&mut qn as *mut CUdeviceptr).cast(),
                            (&mut kn as *mut CUdeviceptr).cast(),
                            (&mut ifr as *mut CUdeviceptr).cast(),
                            (&mut qo_null as *mut CUdeviceptr).cast(),
                            (&mut qg_null as *mut CUdeviceptr).cast(),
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
                            2,
                            m as u32,
                            256,
                            &mut a_kv,
                        )?;
                    }
                    if let (Some(_), Some(iqn), Some(ikn)) = (index_qk_proj, idx_q_norm, idx_k_norm)
                    {
                        let mut ip = pf_qkv_norm;
                        let mut qnw = iqn.ptr;
                        let mut knw = ikn.ptr;
                        let mut ifr = self.inv_freq32.ptr;
                        let mut irk = idx_raw_k_ring.ptr;
                        let mut sp = sub_pos;
                        let mut zc = self.zero_centered;
                        let mut iqo_null: CUdeviceptr = 0;
                        let mut ibk = idx_block_k.ptr;
                        let mut ia: [*mut c_void; 9] = [
                            (&mut ip as *mut CUdeviceptr).cast(),
                            (&mut qnw as *mut CUdeviceptr).cast(),
                            (&mut knw as *mut CUdeviceptr).cast(),
                            (&mut ifr as *mut CUdeviceptr).cast(),
                            (&mut irk as *mut CUdeviceptr).cast(),
                            (&mut sp as *mut i32).cast(),
                            (&mut zc as *mut i32).cast(),
                            (&mut iqo_null as *mut CUdeviceptr).cast(),
                            (&mut ibk as *mut CUdeviceptr).cast(),
                        ];
                        self.launch(self.fns.pf_qsa_idx_prep, 5, m as u32, 128, &mut ia)?;
                        let mut bb = m as i32;
                        let mut ca: [*mut c_void; 4] = [
                            (&mut ip as *mut CUdeviceptr).cast(),
                            (&mut irk as *mut CUdeviceptr).cast(),
                            (&mut sp as *mut i32).cast(),
                            (&mut bb as *mut i32).cast(),
                        ];
                        self.launch(self.fns.pf_qsa_idx_ring_commit, 1, 1, 128, &mut ca)?;
                    }
                }

                pf.x_q8_src.set(0);
                pf.x_bf16_src.set(0);
                pf.x_quant_fmt.set(-1);
                sub_off += m;
            }
            off += chunk_n;
        }
        if let Some(mtp) = &mut self.mtp {
            mtp.committed_pos = start_pos + off;
        }
        Ok(())
    }

    /// Record one CUDA-Graph-safe MTP draft step (`meta_ptr` -> `mtp.layer0` -> `NVFP4` proxy top-1 + prob).
    pub(crate) fn record_mtp_draft_step(
        &self,
        meta_ptr: CUdeviceptr,
        out_id_ptr: CUdeviceptr,
        out_prob_ptr: CUdeviceptr,
        forbid_id: i32,
        shortlist_k: usize,
    ) -> Result<(), String> {
        if let Some(pf) = &self.pf_scratch {
            pf.x_q8_src.set(0);
            pf.x_bf16_src.set(0);
            pf.x_quant_fmt.set(-1);
        }
        let mtp = self.mtp.as_ref().ok_or("missing MTP drafter")?;
        {
            let mut emb = self.embed_tokens.dev_ptr();
            let mut tid_zero = 0i32;
            let mut tids = meta_ptr;
            let mut out = mtp.d_emb_raw.ptr;
            let mut a: [*mut c_void; 4] = [
                (&mut emb as *mut CUdeviceptr).cast(),
                (&mut tid_zero as *mut i32).cast(),
                (&mut tids as *mut CUdeviceptr).cast(),
                (&mut out as *mut CUdeviceptr).cast(),
            ];
            self.launch_pdl(self.fns.mtp_embed_f32, (Q4_D / 256) as u32, 1, 256, &mut a)?;
        }
        {
            let mut xi = mtp.d_emb_raw.ptr;
            let mut gm = mtp.pre_fc_norm_emb.ptr;
            let mut yo = mtp.d_emb_norm.ptr;
            let mut dim = Q4_D as i32;
            let mut zc = self.zero_centered;
            let mut a: [*mut c_void; 5] = [
                (&mut xi as *mut CUdeviceptr).cast(),
                (&mut gm as *mut CUdeviceptr).cast(),
                (&mut yo as *mut CUdeviceptr).cast(),
                (&mut dim as *mut i32).cast(),
                (&mut zc as *mut i32).cast(),
            ];
            self.launch_pdl(self.fns.mtp_rmsnorm, 1, 1, 256, &mut a)?;
        }
        self.gemv_dense(
            &mtp.fc_embedding,
            mtp.d_emb_norm.ptr,
            mtp.d_emb_proj.ptr,
            Q4_D as i32,
            Q4_D as i32,
            0,
        )?;

        {
            let mut xi = mtp.d_hc_cur.ptr;
            let mut gm = mtp.pre_fc_norm_hid.ptr;
            let mut yo = mtp.d_hid_norm.ptr;
            let mut dim = Q4_HC_D as i32;
            let mut zc = self.zero_centered;
            let mut a: [*mut c_void; 5] = [
                (&mut xi as *mut CUdeviceptr).cast(),
                (&mut gm as *mut CUdeviceptr).cast(),
                (&mut yo as *mut CUdeviceptr).cast(),
                (&mut dim as *mut i32).cast(),
                (&mut zc as *mut i32).cast(),
            ];
            self.launch_pdl(self.fns.mtp_rmsnorm, 1, 1, 256, &mut a)?;
        }
        self.gemv_dense_b8(
            &mtp.fc_hidden,
            mtp.d_hid_norm.ptr,
            mtp.d_hid_proj.ptr,
            Q4_D as i32,
            Q4_D as i32,
            4,
            0,
        )?;
        if let Some(pf) = &self.pf_scratch {
            pf.x_q8_src.set(0);
            pf.x_quant_fmt.set(-1);
        }
        {
            let mut hp = mtp.d_hid_proj.ptr;
            let mut ep = mtp.d_emb_proj.ptr;
            let mut ho = mtp.d_hc_cur.ptr;
            let mut a: [*mut c_void; 3] = [
                (&mut hp as *mut CUdeviceptr).cast(),
                (&mut ep as *mut CUdeviceptr).cast(),
                (&mut ho as *mut CUdeviceptr).cast(),
            ];
            self.launch_pdl(self.fns.mtp_fuse_hc, (Q4_D / 256) as u32, 4, 256, &mut a)?;
        }

        let run_mtp_hc = |hc: &HyperConnGpu, fold: bool| -> Result<(), String> {
            let (fuse_q, is_fp8) = match &hc.mix_down {
                DenseWeight::BlockQuant(bq) => (true, bq.fmt == dense_quant::Q4DenseFmt::Fp8),
                _ => (false, false),
            };
            let mut st = mtp.d_hc_cur.ptr;
            let mut br = low_ir::q4_vf_select_u64_1366_ir(fold, self.d_branch.ptr, 0);
            let mut ij = low_ir::q4_vf_select_u64_1366_ir(fold, self.d_hc_inj.ptr, 0);
            let mut gm = hc.hc_norm.ptr;
            let mut dst = self.d_hc_norm.ptr;
            let mut zc = self.zero_centered | low_ir::q4_vf_hc_fp8_bit_1366_ir(is_fp8) as i32;
            let mut xqo = low_ir::q4_vf_select_u64_1366_ir(fuse_q, self.d_flist_xq.ptr, 0);
            let mut xsco = low_ir::q4_vf_select_u64_1366_ir(fuse_q, self.d_flist_xsc.ptr, 0);
            let mut a: [*mut c_void; 8] = [
                (&mut st as *mut CUdeviceptr).cast(),
                (&mut br as *mut CUdeviceptr).cast(),
                (&mut ij as *mut CUdeviceptr).cast(),
                (&mut gm as *mut CUdeviceptr).cast(),
                (&mut dst as *mut CUdeviceptr).cast(),
                (&mut zc as *mut i32).cast(),
                (&mut xqo as *mut CUdeviceptr).cast(),
                (&mut xsco as *mut CUdeviceptr).cast(),
            ];
            self.launch_pdl(self.fns.hc_norm4, 4, 1, 256, &mut a)?;
            self.run_hc_mix(hc)
        };

        run_mtp_hc(&mtp.layer0.attn_hc, false)?;
        if let AttnLayerGpu::Qsa {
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
        } = &mtp.layer0.attn
        {
            let mut idx_already_computed = false;
            match (q_proj, k_proj, v_proj) {
                (
                    DenseWeight::BlockQuant(bq_q),
                    DenseWeight::BlockQuant(bq_k),
                    DenseWeight::BlockQuant(bq_v),
                ) if bq_q.fmt == bq_k.fmt && bq_q.fmt == bq_v.fmt => {
                    let t3_idx = match index_qk_proj {
                        Some(DenseWeight::BlockQuant(bq_idx)) if bq_idx.fmt == bq_q.fmt => {
                            idx_already_computed = true;
                            Some((bq_idx, self.d_idx_proj.ptr, 640))
                        }
                        _ => None,
                    };
                    self.gemv_bq_multi4_launch(
                        (bq_q, self.d_qkv.ptr, 8192),
                        (bq_k, self.d_k_tmp.ptr, 512),
                        Some((bq_v, self.d_v_tmp.ptr, 512)),
                        t3_idx,
                        self.d_x.ptr,
                        0,
                        0,
                        Q4_D as i32,
                        1,
                    )?;
                }
                _ => {
                    self.gemv_dense(q_proj, self.d_x.ptr, self.d_qkv.ptr, 8192, Q4_D as i32, 0)?;
                    self.gemv_dense(k_proj, self.d_x.ptr, self.d_k_tmp.ptr, 512, Q4_D as i32, 0)?;
                    self.gemv_dense(v_proj, self.d_x.ptr, self.d_v_tmp.ptr, 512, Q4_D as i32, 0)?;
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
            let mut sm = meta_ptr;
            let mut ki8 = self.kv_mode;
            let mut zc = self.zero_centered;
            let mut a1: [*mut c_void; 15] = [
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
            self.launch_pdl(self.fns.qsa_norm_rope_kv_write, 18, 1, 256, &mut a1)?;
            let mut sel_ptr: CUdeviceptr = 0;
            if let (Some(idx_proj), Some(iqn), Some(ikn)) = (index_qk_proj, idx_q_norm, idx_k_norm)
            {
                if !idx_already_computed {
                    self.gemv_dense(
                        idx_proj,
                        self.d_x.ptr,
                        self.d_idx_proj.ptr,
                        640,
                        Q4_D as i32,
                        0,
                    )?;
                }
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
                self.launch_pdl(self.fns.qsa_idx_prep_decode, 5, 1, 128, &mut ia)?;
                if self.decode_sparse_active {
                    let max_blocks = (self.max_ctx >> 2) + 16;
                    let score_ctas = (max_blocks.div_ceil(8)).min(256) as u32;
                    let mut isc = self.d_idx_scores.ptr;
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
                    let mut sp_zero = 0i32;
                    let mut mstride = max_blocks as i32;
                    let mut sb = self.d_sel_blocks.ptr;
                    let mut ra: [*mut c_void; 5] = [
                        (&mut isc as *mut CUdeviceptr).cast(),
                        (&mut sp_zero as *mut i32).cast(),
                        (&mut mstride as *mut i32).cast(),
                        (&mut sb as *mut CUdeviceptr).cast(),
                        (&mut sm as *mut CUdeviceptr).cast(),
                    ];
                    self.launch_pdl(self.fns.pf_qsa_select_top512_fast, 1, 1, 256, &mut ra)?;
                    sel_ptr = self.d_sel_blocks.ptr;
                }
            }
            let mut so = self.d_qsa_split_out.ptr;
            let mut sml = self.d_qsa_split_ml.ptr;
            let mut ki8_attn = self.qsa_kv_flags();
            let mut a2: [*mut c_void; 10] = [
                (&mut qo as *mut CUdeviceptr).cast(),
                (&mut kc as *mut CUdeviceptr).cast(),
                (&mut vc as *mut CUdeviceptr).cast(),
                (&mut ks as *mut CUdeviceptr).cast(),
                (&mut vs as *mut CUdeviceptr).cast(),
                (&mut so as *mut CUdeviceptr).cast(),
                (&mut sml as *mut CUdeviceptr).cast(),
                (&mut sm as *mut CUdeviceptr).cast(),
                (&mut ki8_attn as *mut i32).cast(),
                (&mut sel_ptr as *mut CUdeviceptr).cast(),
            ];
            if low_ir::q4_vf_qsa_sparse_nvfp4_1366_ir(sel_ptr != 0, self.use_qsa_nvfp4_tc_decode())
            {
                self.launch_pdl(self.fns.qsa_attn_decode_nvfp4_tc, 2, 32, 128, &mut a2)?;
            } else {
                self.launch_pdl(self.fns.qsa_attn_decode, 2, 32, 256, &mut a2)?;
            }
            let fuse_o_i8 = matches!(
                o_proj,
                DenseWeight::BlockQuant(dense_quant::BlockQuantGpu {
                    fmt: dense_quant::Q4DenseFmt::Q8
                        | dense_quant::Q4DenseFmt::Q6
                        | dense_quant::Q4DenseFmt::Q4,
                    ..
                })
            );
            let mut out = self.d_attn_out.ptr;
            let mut oq = low_ir::q4_vf_select_u64_1366_ir(fuse_o_i8, self.d_flist_xq.ptr, 0);
            let mut osc = low_ir::q4_vf_select_u64_1366_ir(fuse_o_i8, self.d_flist_xsc.ptr, 0);
            let mut r_flags = self.qsa_reduce_flags(32);
            let mut a3: [*mut c_void; 7] = [
                (&mut so as *mut CUdeviceptr).cast(),
                (&mut sml as *mut CUdeviceptr).cast(),
                (&mut qg as *mut CUdeviceptr).cast(),
                (&mut out as *mut CUdeviceptr).cast(),
                (&mut oq as *mut CUdeviceptr).cast(),
                (&mut osc as *mut CUdeviceptr).cast(),
                (&mut r_flags as *mut i32).cast(),
            ];
            self.launch_pdl(self.qsa_reduce_s32_fn(fuse_o_i8), 16, 1, 256, &mut a3)?;
            if let DenseWeight::BlockQuant(bq_o) = o_proj {
                let xq_p = low_ir::q4_vf_select_u64_1366_ir(fuse_o_i8, self.d_flist_xq.ptr, 0);
                let xs_p = low_ir::q4_vf_select_u64_1366_ir(fuse_o_i8, self.d_flist_xsc.ptr, 0);
                self.gemv_bq_launch(
                    bq_o,
                    self.d_attn_out.ptr,
                    xq_p,
                    xs_p,
                    self.d_branch.ptr,
                    Q4_D as i32,
                    4096,
                    1,
                    0,
                )?;
            } else {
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

        run_mtp_hc(&mtp.layer0.mlp_hc, true)?;
        self.gemv_small_pair(
            mtp.layer0.router_gate.ptr,
            mtp.layer0.shared_gate.ptr,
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
            let mut a: [*mut c_void; 3] = [
                (&mut rl as *mut CUdeviceptr).cast(),
                (&mut ids as *mut CUdeviceptr).cast(),
                (&mut ws as *mut CUdeviceptr).cast(),
            ];
            self.launch_pdl(self.fns.moe_router_top8, 1, 1, 256, &mut a)?;
        }
        match (&mtp.layer0.shared_gate_proj, &mtp.layer0.shared_up_proj) {
            (DenseWeight::BlockQuant(gb), DenseWeight::BlockQuant(ub)) if gb.fmt == ub.fmt => {
                let mut wgm = gb.main.ptr;
                let mut wga = gb.aux.as_ref().map_or(0, |buf| buf.ptr);
                let mut wgs = gb.scales_f16.ptr;
                let mut wum = ub.main.ptr;
                let mut wua = ub.aux.as_ref().map_or(0, |buf| buf.ptr);
                let mut wus = ub.scales_f16.ptr;
                let mut xf = self.d_x.ptr;
                let mut xq_null: CUdeviceptr = 0;
                let mut xs_null: CUdeviceptr = 0;
                let mut o = self.d_sh_mid.ptr;
                let mut rows = Q4_MOE_FF as i32;
                let mut cols = Q4_D as i32;
                let mut bb = 1i32;
                let mut fmt = gb.fmt.as_kernel_fmt().unwrap_or(0);
                let mut a: [*mut c_void; 14] = [
                    (&mut wgm as *mut CUdeviceptr).cast(),
                    (&mut wga as *mut CUdeviceptr).cast(),
                    (&mut wgs as *mut CUdeviceptr).cast(),
                    (&mut wum as *mut CUdeviceptr).cast(),
                    (&mut wua as *mut CUdeviceptr).cast(),
                    (&mut wus as *mut CUdeviceptr).cast(),
                    (&mut xf as *mut CUdeviceptr).cast(),
                    (&mut xq_null as *mut CUdeviceptr).cast(),
                    (&mut xs_null as *mut CUdeviceptr).cast(),
                    (&mut o as *mut CUdeviceptr).cast(),
                    (&mut rows as *mut i32).cast(),
                    (&mut cols as *mut i32).cast(),
                    (&mut bb as *mut i32).cast(),
                    (&mut fmt as *mut i32).cast(),
                ];
                self.launch_pdl(
                    self.fns.bq_shared_gate_up_swiglu_b8,
                    (Q4_MOE_FF / 2) as u32,
                    1,
                    256,
                    &mut a,
                )?;
            }
            (DenseWeight::Bf16(gb), DenseWeight::Bf16(ub)) => {
                let mut wg = gb.ptr;
                let mut wu = ub.ptr;
                let mut x = self.d_x.ptr;
                let mut o = self.d_sh_mid.ptr;
                let mut rows = Q4_MOE_FF as i32;
                let mut cols = Q4_D as i32;
                let mut a: [*mut c_void; 6] = [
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
                    &mut a,
                )?;
            }
            _ => return Err("unsupported MTP shared_expert weights".into()),
        }
        self.gemv_dense(
            &mtp.layer0.shared_down_proj,
            self.d_sh_mid.ptr,
            self.d_sh_out.ptr,
            Q4_D as i32,
            Q4_MOE_FF as i32,
            0,
        )?;
        match &mtp.layer0.moe {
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
                self.launch_pdl(
                    self.fns.moe_nvfp4_up_swiglu,
                    (Q4_MOE_FF / 16) as u32,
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
                self.launch_pdl(
                    self.fns.moe_nvfp4_down_reduce,
                    (Q4_D / 16) as u32,
                    1,
                    128,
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
            _ => return Err("unsupported MTP MoE weight format".into()),
        }

        run_mtp_hc(&mtp.out_hc, true)?;
        if low_ir::q4_vf_cert_head_eligible_1366_ir(
            self.allow_bitset_active,
            self.cert_head.is_some(),
            1,
        ) {
            if let Some(ch) = &self.cert_head {
                if low_ir::q4_vf_cert_head_eligible_1366_ir(
                    self.allow_bitset_active,
                    true,
                    shortlist_k as u64,
                ) {
                    ch.enqueue_proxy_logits_shortlist_k(
                        &self.ctx,
                        self.ctx.compute_stream,
                        true,
                        self.d_x.ptr,
                        1,
                        forbid_id,
                        shortlist_k,
                    )?;
                } else {
                    ch.enqueue_proxy_logits(
                        &self.ctx,
                        self.ctx.compute_stream,
                        true,
                        self.d_x.ptr,
                        1,
                        forbid_id,
                    )?;
                }
                let mode_flag = low_ir::mtp_shortlist_mode_flag_1116_ir(shortlist_k as u64) as i32;
                let emit_flag = low_ir::mtp_emit_flag_1116_ir(self.sampling_temp > 0.0) as i32;
                let flags = mode_flag | emit_flag;
                let mut lg = ch.d_hat_d_ptr();
                let mut fb = low_ir::q4_vf_select_u64_1366_ir(
                    flags != 0,
                    low_ir::q4_vf_select_u64_1366_ir(
                        forbid_id < 0,
                        (flags | 0x07FF_FFFFi32) as u32 as u64,
                        (flags | (forbid_id & 0x07FF_FFFF)) as u32 as u64,
                    ),
                    forbid_id as u32 as u64,
                ) as u32 as i32;
                let mut oid = out_id_ptr;
                let mut op = out_prob_ptr;
                let mut ap: [*mut c_void; 4] = [
                    (&mut lg as *mut CUdeviceptr).cast(),
                    (&mut fb as *mut i32).cast(),
                    (&mut oid as *mut CUdeviceptr).cast(),
                    (&mut op as *mut CUdeviceptr).cast(),
                ];
                let top1_bx = low_ir::q4_mtp_top1_block_x_1366_ir(emit_flag as u32 as u64) as u32;
                return self.launch_pdl(self.fns.mtp_proxy_top1_prob, 1, 1, top1_bx, &mut ap);
            }
        }
        self.lm_head_launch(self.d_x.ptr, self.d_logits.ptr, 1)?;
        self.mask_think_open_if_forbidden(self.d_logits.ptr, 1)?;
        let mut lg = self.d_logits.ptr;
        let mut out = self.d_argmax.ptr;
        let mut a: [*mut c_void; 2] = [
            (&mut lg as *mut CUdeviceptr).cast(),
            (&mut out as *mut CUdeviceptr).cast(),
        ];
        self.launch(self.fns.argmax_vocab, 1, 1, 256, &mut a)
    }

    /// Draft up to `k` (`1..=7`) speculative tokens from `(self.d_hc, cur_tok, self.pos)` using Qwen4's
    /// CUDA-graphed teacher-forced 1-layer FP8 MTP head + `NVFP4` proxy confidence gating (`#524`).
    pub fn draft_mtp(&mut self, cur_tok: u32, k: usize) -> Result<Vec<u32>, String> {
        self.draft_mtp_with_scores(cur_tok, k, None, 0.)
    }

    pub(crate) fn draft_mtp_with_scores(
        &mut self,
        cur_tok: u32,
        k: usize,
        mut scores: Option<&mut [f32; 7]>,
        cutoff: f32,
    ) -> Result<Vec<u32>, String> {
        let k = k.min(7);
        if !low_ir::df2_nonzero_len_1153_ir(k as u64)
            || self.mtp.is_none()
            || !low_ir::df2_nonzero_len_1153_ir(self.pos as u64)
        {
            return Ok(Vec::new());
        }
        self.ensure_verify_pf_scratch_1660(32)?;
        self.flush_mtp_pending()?;
        let mut drafts = Vec::with_capacity(k);
        let mut tok = cur_tok;
        let base_pos = self.pos - 1;
        let mut cum_prob = 1.0f32;
        let forbid_id = low_ir::q4_vf_select_u64_1366_ir(
            self.forbid_thinking,
            crate::qwen_bpe::QWEN_TOK_THINK_OPEN as u64,
            u32::MAX as u64,
        ) as u32 as i32;
        let env_step_tau = self.hot_env.mtp_step_tau_override;
        let env_cum_tau = self.hot_env.mtp_cum_tau_override;
        let (ema_acc, idx_ring_ptr, d_ring_snap_ptr, h_top1_dev_ptr, h_top1_ptr) = {
            let mtp = self.mtp.as_ref().unwrap();
            let ring_ptr = match &mtp.layer0.attn {
                AttnLayerGpu::Qsa { idx_raw_k_ring, .. } => idx_raw_k_ring.ptr,
                _ => 0,
            };
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                        mtp.d_hc_cur.ptr,
                        self.d_hc.ptr,
                        Q4_HC_D * 4,
                        self.ctx.compute_stream,
                    ),
                    "DtoD(mtp_hc_init)",
                )?;
            }
            let _ = mtp.d_meta.ptr;
            let _ = mtp.d_top1_out.ptr;
            (
                mtp.ema_acc,
                ring_ptr,
                mtp.d_ring_snap.ptr,
                mtp.h_top1_out.dev_ptr,
                mtp.h_top1_out.host_ptr,
            )
        };
        let shortlist_k = low_ir::mtp_shortlist_k_1116_ir(
            self.adaptive_q6,
            self.sampling_temp == 0.,
            self.has_multilingual_tok.get(),
            base_pos as u64,
        ) as usize;
        let want_mtp_sparse = low_ir::mtp_want_sparse_1116_ir(base_pos as u64);
        if low_ir::q4_mtp_sparse_stale_1366_ir(self.decode_sparse_active, want_mtp_sparse) {
            self.decode_sparse_active = want_mtp_sparse;
            self.decode_graph_logits = [None, None];
            self.decode_graph_nologits = [None, None];
        }
        self.last_mtp_q_pmfs.clear();
        let is_sampling = self.sampling_temp > 0.0;
        let graph_key = mtp_graph_key(forbid_id, shortlist_k, want_mtp_sparse, is_sampling);
        let (step0_tau, step_tau, cum_tau) = match (env_step_tau, env_cum_tau) {
            (Some(st), Some(ct)) => (st, st, ct),
            _ if is_sampling && ema_acc >= 1.85 => (0.18f32, 0.24f32, 0.12f32),
            _ if is_sampling => (0.22f32, 0.34f32, 0.22f32),
            _ if ema_acc >= 1.95 => (0.16f32, 0.26f32, 0.14f32),
            _ if ema_acc >= 1.40 => (0.22f32, 0.34f32, 0.22f32),
            _ if ema_acc >= 0.98 => (0.24f32, 0.38f32, 0.26f32),
            _ => (0.26f32, 0.42f32, 0.30f32),
        };

        let (step0_tau, step_tau, cum_tau) = if scores.is_some() {
            (0., 0., 0.)
        } else {
            (step0_tau, step_tau, cum_tau)
        };
        let can_multi = !is_sampling
            && self.active_slot == 0
            && !self.graph_capture_failed
            && !self.allow_bitset_active
            && self.cert_head.is_some()
            && !self.mtp.as_ref().unwrap().step_graph_failed
            && base_pos + k < self.max_ctx;
        if can_multi {
            let ema_milli = low_ir::q4_vf_select_u64_1366_ir(
                ema_acc.is_finite() && ema_acc > 0.0,
                (ema_acc.max(0.0) * 1000.0).floor() as u64,
                0,
            );
            let n_init =
                low_ir::q4_mtp_draft_n_init_1366_ir(scores.is_some(), ema_milli, k as u64) as usize;
            if low_ir::df2_nonzero_len_1153_ir(n_init as u64) {
                unsafe {
                    let h_meta = h_top1_ptr.add(160) as *mut i32;
                    core::ptr::write_volatile(h_meta, tok as i32);
                    core::ptr::write_volatile(h_meta.add(1), base_pos as i32);
                    for s in 1..=n_init.min(Q4_VERIFY_MAX_B_SSOT) {
                        core::ptr::write_volatile(h_meta.add(s * 2 + 1), (base_pos + s) as i32);
                    }
                }
                if low_ir::q4_mtp_graph_key_stale_1366_ir(
                    self.mtp.as_ref().unwrap().multi_graph_key as u32 as u64,
                    graph_key as u32 as u64,
                ) {
                    let mtp = self.mtp.as_mut().unwrap();
                    mtp.multi_graphs = core::array::from_fn(|_| None);
                    mtp.multi_graph_key = graph_key;
                }
                if self.mtp.as_ref().unwrap().multi_graphs[n_init].is_none() {
                    self.ctx.sync_compute()?;
                    match CapturedGraphExec::capture(&self.ctx, |_| {
                        for s in 0..n_init.min(Q4_VERIFY_MAX_B_SSOT) {
                            let m_p = h_top1_dev_ptr + 160 + (s * 8) as u64;
                            let id_p = h_top1_dev_ptr + 160 + ((s + 1) * 8) as u64;
                            let pr_p = h_top1_dev_ptr + 64 + (s * 4) as u64;
                            self.record_mtp_draft_step(m_p, id_p, pr_p, forbid_id, shortlist_k)?;
                            if low_ir::q4_mtp_idx_ring_step0_1366_ir(s as u64, idx_ring_ptr) {
                                unsafe {
                                    check_cu(
                                        (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                            d_ring_snap_ptr,
                                            idx_ring_ptr,
                                            4 * 128 * 4,
                                            self.ctx.compute_stream,
                                        ),
                                        "DtoD(mtp_ring_snap_multi)",
                                    )?;
                                }
                            }
                        }
                        Ok(())
                    }) {
                        Ok(g) => {
                            self.mtp.as_mut().unwrap().multi_graphs[n_init] = Some(g);
                        }
                        Err(_) => {
                            self.mtp.as_mut().unwrap().step_graph_failed = true;
                        }
                    }
                }
                if let Some(g) = self
                    .mtp
                    .as_ref()
                    .filter(|m| !m.step_graph_failed)
                    .and_then(|m| m.multi_graphs[n_init].as_ref())
                {
                    g.replay()?;
                    if let Some(mtp) = &mut self.mtp {
                        mtp.committed_pos = base_pos + 1;
                    }
                    self.ctx.sync_compute()?;
                    let mut stopped = false;
                    for s in 0..n_init.min(Q4_VERIFY_MAX_B_SSOT) {
                        let (best_id, p_top1) = unsafe {
                            let h_meta = h_top1_ptr.add(160) as *const i32;
                            let h_pr = h_top1_ptr.add(64) as *const f32;
                            (
                                core::ptr::read_volatile(h_meta.add((s + 1) * 2)),
                                core::ptr::read_volatile(h_pr.add(s)),
                            )
                        };
                        if !low_ir::df2_nonzero_len_1153_ir(s as u64) && p_top1 < step0_tau {
                            return Ok(Vec::new());
                        }
                        if low_ir::df2_nonzero_len_1153_ir(s as u64)
                            && (p_top1 < step_tau || cum_prob * p_top1 < cum_tau)
                        {
                            stopped = true;
                            break;
                        }
                        tok = best_id as u32;
                        drafts.push(tok);
                        if let Some(p) = scores.as_deref_mut() {
                            p[drafts.len() - 1] = p_top1;
                        }
                        cum_prob *= p_top1;
                        if low_ir::q4_mtp_step_has_more_1366_ir(s as u64, k as u64)
                            && (p_top1 < step_tau || cum_prob < cum_tau)
                        {
                            stopped = true;
                            break;
                        }
                    }
                    if stopped
                        || (scores.is_some() && cum_prob < cutoff)
                        || !low_ir::q4_mtp_commit_has_more_1366_ir(n_init as u64, k as u64)
                        || (low_ir::q4_mtp_ext_wide_init_1366_ir(n_init as u64) && cum_prob < 0.36)
                    {
                        return Ok(drafts);
                    }
                    // Optional tail step(s) `n_init .. k` (extends to `k <= 7` on high-confidence JSON/code boilerplate!)
                    let ext_step_tau = if low_ir::q4_mtp_ext_wide_init_1366_ir(n_init as u64) {
                        step_tau.max(0.42)
                    } else {
                        step_tau
                    };
                    let ext_cum_tau = if low_ir::q4_mtp_ext_wide_init_1366_ir(n_init as u64) {
                        cum_tau.max(0.22)
                    } else {
                        cum_tau
                    };
                    for step in n_init..k.min(Q4_VERIFY_MAX_B_SSOT) {
                        let mtp_pos = base_pos + step;
                        let m_p = h_top1_dev_ptr + 160;
                        let id_p = h_top1_dev_ptr;
                        let pr_p = h_top1_dev_ptr + 64;
                        unsafe {
                            let h_meta = h_top1_ptr.add(160) as *mut i32;
                            core::ptr::write_volatile(h_meta, tok as i32);
                            core::ptr::write_volatile(h_meta.add(1), mtp_pos as i32);
                        }
                        let need_cap = self.mtp.as_ref().unwrap().step_graph.is_none()
                            || self.mtp.as_ref().unwrap().step_graph_forbid != graph_key;
                        if need_cap {
                            self.ctx.sync_compute()?;
                            if let Ok(sg) = CapturedGraphExec::capture(&self.ctx, |_| {
                                self.record_mtp_draft_step(m_p, id_p, pr_p, forbid_id, shortlist_k)
                            }) {
                                let mtp = self.mtp.as_mut().unwrap();
                                mtp.step_graph = Some(sg);
                                mtp.step_graph_forbid = graph_key;
                            } else {
                                self.mtp.as_mut().unwrap().step_graph_failed = true;
                            }
                        }
                        if let Some(sg) = self
                            .mtp
                            .as_ref()
                            .filter(|m| !m.step_graph_failed)
                            .and_then(|m| m.step_graph.as_ref())
                        {
                            sg.replay()?;
                        } else {
                            self.record_mtp_draft_step(m_p, id_p, pr_p, forbid_id, shortlist_k)?;
                        }
                        self.ctx.sync_compute()?;
                        let (best_id, p_top1) = unsafe {
                            (
                                core::ptr::read_volatile(h_top1_ptr as *const i32),
                                core::ptr::read_volatile(h_top1_ptr.add(64) as *const f32),
                            )
                        };
                        if p_top1 < ext_step_tau || cum_prob * p_top1 < ext_cum_tau {
                            break;
                        }
                        tok = best_id as u32;
                        drafts.push(tok);
                        if let Some(p) = scores.as_deref_mut() {
                            p[drafts.len() - 1] = p_top1;
                        }
                        cum_prob *= p_top1;
                        if low_ir::q4_mtp_step_has_more_1366_ir(step as u64, k as u64)
                            && (p_top1 < ext_step_tau || cum_prob < ext_cum_tau)
                        {
                            break;
                        }
                    }
                    return Ok(drafts);
                }
            }
        }

        for step in 0..k.min(Q4_VERIFY_MAX_B_SSOT) {
            let mtp_pos = base_pos + step;
            if !low_ir::q4_mtp_commit_has_more_1366_ir(mtp_pos as u64, self.max_ctx as u64) {
                break;
            }
            let meta_ptr = h_top1_dev_ptr + 160;
            let out_id_ptr = h_top1_dev_ptr;
            let out_prob_ptr = h_top1_dev_ptr + 64;
            unsafe {
                let h_meta = h_top1_ptr.add(160) as *mut i32;
                core::ptr::write_volatile(h_meta, tok as i32);
                core::ptr::write_volatile(h_meta.add(1), mtp_pos as i32);
            }

            let can_graph = self.active_slot == 0
                && !self.graph_capture_failed
                && !self.allow_bitset_active
                && self.cert_head.is_some()
                && !self.mtp.as_ref().unwrap().step_graph_failed;
            if can_graph {
                let need_cap = self.mtp.as_ref().unwrap().step_graph.is_none()
                    || self.mtp.as_ref().unwrap().step_graph_forbid != graph_key;
                if need_cap {
                    self.ctx.sync_compute()?;
                    match CapturedGraphExec::capture(&self.ctx, |_| {
                        self.record_mtp_draft_step(
                            meta_ptr,
                            out_id_ptr,
                            out_prob_ptr,
                            forbid_id,
                            shortlist_k,
                        )
                    }) {
                        Ok(g) => {
                            let mtp = self.mtp.as_mut().unwrap();
                            mtp.step_graph = Some(g);
                            mtp.step_graph_forbid = graph_key;
                        }
                        Err(_) => {
                            self.mtp.as_mut().unwrap().step_graph_failed = true;
                        }
                    }
                }
            }
            if let Some(g) = self
                .mtp
                .as_ref()
                .filter(|_| can_graph)
                .and_then(|m| m.step_graph.as_ref())
            {
                g.replay()?;
            } else {
                self.record_mtp_draft_step(
                    meta_ptr,
                    out_id_ptr,
                    out_prob_ptr,
                    forbid_id,
                    shortlist_k,
                )?;
            }

            if !low_ir::df2_nonzero_len_1153_ir(step as u64) {
                if low_ir::q4_mtp_idx_ring_step0_1366_ir(step as u64, idx_ring_ptr) {
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                d_ring_snap_ptr,
                                idx_ring_ptr,
                                4 * 128 * 4,
                                self.ctx.compute_stream,
                            ),
                            "DtoD(mtp_ring_snap)",
                        )?;
                    }
                }
                if let Some(mtp) = &mut self.mtp {
                    mtp.committed_pos = base_pos + 1;
                }
            }

            if low_ir::q4_vf_cert_head_eligible_1366_ir(
                self.allow_bitset_active,
                self.cert_head.is_some(),
                1,
            ) {
                self.ctx.sync_compute()?;
                if is_sampling {
                    let mut raw_cands: Vec<(u32, f32)> = Vec::with_capacity(
                        crate::generated_spec::Q4_MTP_SAMPLING_TOP_CANDS_1366_SSOT,
                    );
                    let (gm, tot_s) = unsafe {
                        let id_p = h_top1_ptr as *const i32;
                        let lg_p = h_top1_ptr.add(64) as *const f32;
                        for c in 0..crate::generated_spec::Q4_MTP_SAMPLING_TOP_CANDS_1366_SSOT {
                            let cid = core::ptr::read_volatile(id_p.add(c));
                            let clg = core::ptr::read_volatile(lg_p.add(c));
                            if low_ir::q4_mtp_tok_in_vocab_1366_ir(cid >= 0, cid.max(0) as u64)
                                && clg > -1.0e29
                            {
                                raw_cands.push((cid as u32, clg));
                            }
                        }
                        (
                            core::ptr::read_volatile(lg_p.add(16)),
                            core::ptr::read_volatile(lg_p.add(17)).max(1.0),
                        )
                    };
                    if !low_ir::df2_nonzero_len_1153_ir(raw_cands.len() as u64) {
                        break;
                    }
                    let p_top1_cal = ((raw_cands[0].1 - gm).min(0.0)).exp() / tot_s;
                    if !low_ir::df2_nonzero_len_1153_ir(step as u64) && p_top1_cal < step0_tau {
                        return Ok(Vec::new());
                    }
                    let inv_t = (1.0f64 / (self.sampling_temp.max(1e-5) as f64)).min(1e5);
                    let max_lg = raw_cands[0].1 as f64;
                    let mut probs: Vec<(u32, f64)> = raw_cands
                        .iter()
                        .map(|&(id, lg)| (id, ((lg as f64 - max_lg) * inv_t).exp()))
                        .collect();
                    let sum_all: f64 = probs.iter().map(|x| x.1).sum();
                    if sum_all > 0.0 {
                        for p in probs
                            .iter_mut()
                            .take(crate::generated_spec::Q4_MTP_SAMPLING_TOP_CANDS_1366_SSOT)
                        {
                            p.1 /= sum_all;
                        }
                    }
                    let top_p = self.sampling_top_p.clamp(1e-4, 1.0) as f64;
                    let mut cum = 0.0f64;
                    let mut kept: Vec<(u32, f64)> = Vec::with_capacity(probs.len());
                    for (idx, &(id, p)) in probs
                        .iter()
                        .take(crate::generated_spec::Q4_MTP_SAMPLING_TOP_CANDS_1366_SSOT)
                        .enumerate()
                    {
                        if !low_ir::df2_nonzero_len_1153_ir(idx as u64) || cum < top_p {
                            kept.push((id, p));
                            cum += p;
                        } else {
                            break;
                        }
                    }
                    let kept_sum: f64 = kept.iter().map(|x| x.1).sum();
                    let q_pmf: Vec<(u32, f32)> = kept
                        .into_iter()
                        .map(|(id, p)| (id, (p / kept_sum.max(1e-20)) as f32))
                        .collect();
                    let u = Self::splitmix64_u01(
                        self.sampling_seed,
                        ((mtp_pos + 1) as u64).wrapping_mul(0xD1B5_4A32),
                    );
                    let mut run = 0.0f32;
                    let mut chosen = q_pmf[0];
                    for (idx, &pair) in q_pmf
                        .iter()
                        .take(crate::generated_spec::Q4_MTP_SAMPLING_TOP_CANDS_1366_SSOT)
                        .enumerate()
                    {
                        run += pair.1;
                        if low_ir::q4_verify_pmf_pick_1366_ir(
                            u < run,
                            idx as u64,
                            q_pmf.len() as u64,
                        ) {
                            chosen = pair;
                            break;
                        }
                    }
                    tok = chosen.0;
                    drafts.push(tok);
                    let chosen_conf = chosen.1.min(p_top1_cal.max(0.15));
                    self.last_mtp_q_pmfs.push(q_pmf);
                    cum_prob *= chosen_conf;
                    if low_ir::q4_mtp_step_has_more_1366_ir(step as u64, k as u64)
                        && (chosen_conf < step_tau || cum_prob < cum_tau)
                    {
                        break;
                    }
                    continue;
                }
                let (best_id, p_top1) = unsafe {
                    let id = core::ptr::read_volatile(h_top1_ptr as *const i32);
                    let p = core::ptr::read_volatile(h_top1_ptr.add(64) as *const f32);
                    (id, p)
                };
                if !low_ir::df2_nonzero_len_1153_ir(step as u64) && p_top1 < step0_tau {
                    return Ok(Vec::new());
                }
                tok = best_id as u32;
                drafts.push(tok);
                if let Some(p) = scores.as_deref_mut() {
                    p[drafts.len() - 1] = p_top1;
                }
                cum_prob *= p_top1;
                if low_ir::q4_mtp_step_has_more_1366_ir(step as u64, k as u64)
                    && (p_top1 < step_tau || cum_prob < cum_tau)
                {
                    break;
                }
                continue;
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
                    "DtoH(mtp_argmax)",
                )?;
            }
            tok = next_tok as u32;
            drafts.push(tok);
        }
        Ok(drafts)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gemv_b8(
        &self,
        w: CUdeviceptr,
        x: CUdeviceptr,
        y: CUdeviceptr,
        rows: i32,
        cols: i32,
        b: i32,
        post_op: i32,
    ) -> Result<(), String> {
        let mut w = w;
        let mut x = x;
        let mut y = y;
        let mut r = rows;
        let mut c = cols;
        let mut bb = b;
        let mut po = post_op;
        let mut args: [*mut c_void; 7] = [
            (&mut w as *mut CUdeviceptr).cast(),
            (&mut x as *mut CUdeviceptr).cast(),
            (&mut y as *mut CUdeviceptr).cast(),
            (&mut r as *mut i32).cast(),
            (&mut c as *mut i32).cast(),
            (&mut bb as *mut i32).cast(),
            (&mut po as *mut i32).cast(),
        ];
        let gy = (b as u32).div_ceil(8);
        if rows <= 512 && cols >= 2048 {
            self.launch(self.fns.bf16_gemv_small_b8, rows as u32, gy, 256, &mut args)
        } else {
            self.launch(
                self.fns.bf16_gemv_b8,
                (rows as u32).div_ceil(16),
                gy,
                256,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gemv_small_pair_b8(
        &self,
        wa: CUdeviceptr,
        wb: CUdeviceptr,
        x: CUdeviceptr,
        ya: CUdeviceptr,
        yb: CUdeviceptr,
        rows_a: i32,
        rows_b: i32,
        cols: i32,
        b: i32,
        post_op_a: i32,
        post_op_b: i32,
    ) -> Result<(), String> {
        self.gemv_small_pair_b8_ext(
            wa, wb, x, ya, yb, rows_a, rows_b, cols, b, post_op_a, post_op_b, 0, 0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gemv_small_pair_b8_ext(
        &self,
        wa: CUdeviceptr,
        wb: CUdeviceptr,
        x: CUdeviceptr,
        ya: CUdeviceptr,
        yb: CUdeviceptr,
        rows_a: i32,
        rows_b: i32,
        cols: i32,
        b: i32,
        post_op_a: i32,
        post_op_b: i32,
        xq_out: CUdeviceptr,
        xsc_out: CUdeviceptr,
    ) -> Result<(), String> {
        let mut wa = wa;
        let mut wb = wb;
        let mut x = x;
        let mut ya = ya;
        let mut yb = yb;
        let mut ra = rows_a;
        let mut rb = rows_b;
        let mut c = cols;
        let use_r4m16 = cols == 2048 && b >= 16;
        let mut bb = if use_r4m16 { b | 0x4000_0000 } else { b };
        let mut pa = post_op_a;
        let mut pb = post_op_b;
        let mut xqo = xq_out;
        let mut xso = xsc_out;
        let mut args: [*mut c_void; 13] = [
            (&mut wa as *mut CUdeviceptr).cast(),
            (&mut wb as *mut CUdeviceptr).cast(),
            (&mut x as *mut CUdeviceptr).cast(),
            (&mut ya as *mut CUdeviceptr).cast(),
            (&mut yb as *mut CUdeviceptr).cast(),
            (&mut ra as *mut i32).cast(),
            (&mut rb as *mut i32).cast(),
            (&mut c as *mut i32).cast(),
            (&mut bb as *mut i32).cast(),
            (&mut pa as *mut i32).cast(),
            (&mut pb as *mut i32).cast(),
            (&mut xqo as *mut CUdeviceptr).cast(),
            (&mut xso as *mut CUdeviceptr).cast(),
        ];
        let mut gx = if use_r4m16 {
            ((rows_a + rows_b) as u32).div_ceil(4)
        } else {
            ((rows_a + rows_b) as u32).div_ceil(2)
        };
        if xq_out != 0 && xsc_out != 0 {
            gx = gx.max((cols as u32) >> 7);
        }
        let gy = if use_r4m16 {
            (b as u32).div_ceil(16)
        } else {
            (b as u32).div_ceil(8)
        };
        self.launch_pdl(self.fns.bf16_gemv_small_pair_b8, gx, gy, 256, &mut args)
    }

    pub(crate) fn ensure_verify_xq_i8(
        &self,
        x: CUdeviceptr,
        cols: i32,
        b: i32,
    ) -> Result<(CUdeviceptr, CUdeviceptr), String> {
        self.verify_xq_on(self.ctx.compute_stream, x, cols, b)
    }

    pub(crate) fn verify_xq_on(
        &self,
        stream: crate::cuda_ffi::CUstream,
        x: CUdeviceptr,
        cols: i32,
        b: i32,
    ) -> Result<(CUdeviceptr, CUdeviceptr), String> {
        let pf = self.pf_scratch.as_ref().ok_or("missing pf_scratch")?;
        if pf.x_q8_src.get() != x || pf.x_quant_fmt.get() != 0 {
            let mut xi = x;
            let mut xq = pf.flist_xq.ptr;
            let mut xs = pf.flist_xsc.ptr;
            let mut c = cols;
            let mut qa: [*mut c_void; 4] = [
                (&mut xi as *mut CUdeviceptr).cast(),
                (&mut xq as *mut CUdeviceptr).cast(),
                (&mut xs as *mut CUdeviceptr).cast(),
                (&mut c as *mut i32).cast(),
            ];
            self.launch_pdl_on_stream(
                stream,
                self.fns.bq_i8_quant_act_w8,
                ((cols as u32) / 128).div_ceil(8),
                b as u32,
                256,
                &mut qa,
            )?;
            pf.x_q8_src.set(x);
            pf.x_quant_fmt.set(0);
        }
        Ok((pf.flist_xq.ptr, pf.flist_xsc.ptr))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gemv_dense_b8(
        &self,
        w: &DenseWeight,
        x: CUdeviceptr,
        y: CUdeviceptr,
        rows: i32,
        cols: i32,
        b: i32,
        post_op: i32,
    ) -> Result<(), String> {
        match w {
            DenseWeight::Bf16(buf) => self.gemv_b8(buf.ptr, x, y, rows, cols, b, post_op),
            DenseWeight::Q8 { data, scales } => {
                let (mut xq, mut xs) = self.ensure_verify_xq_i8(x, cols, b)?;
                let mut wd = data.ptr;
                let mut ws = scales.ptr;
                let mut y = y;
                let mut r = rows;
                let mut c = cols;
                let mut bb = b;
                let mut po = post_op;
                let mut args: [*mut c_void; 9] = [
                    (&mut wd as *mut CUdeviceptr).cast(),
                    (&mut ws as *mut CUdeviceptr).cast(),
                    (&mut xq as *mut CUdeviceptr).cast(),
                    (&mut xs as *mut CUdeviceptr).cast(),
                    (&mut y as *mut CUdeviceptr).cast(),
                    (&mut r as *mut i32).cast(),
                    (&mut c as *mut i32).cast(),
                    (&mut bb as *mut i32).cast(),
                    (&mut po as *mut i32).cast(),
                ];
                self.launch(
                    self.fns.q8_gemv_b8,
                    (rows as u32).div_ceil(16),
                    (b as u32).div_ceil(8),
                    256,
                    &mut args,
                )
            }
            DenseWeight::BlockQuant(bq) => {
                // Issue #651: only use scalar `bq_gemv_1r_b8` for small batches (`b < 32`);
                // at `b >= 32` (C >= 4), route `shared_down_proj` (`2048 x 512`) to TC GEMM!
                if b > 1
                    && b < 32
                    && cols <= 512
                    && rows <= 2048
                    && bq.fmt != dense_quant::Q4DenseFmt::Fp8
                {
                    let mut wm = bq.main.ptr;
                    let mut wa = bq.aux.as_ref().map_or(0, |buf| buf.ptr);
                    let mut ws = bq.scales_f16.ptr;
                    let mut xf = x;
                    let mut xq_null: CUdeviceptr = 0;
                    let mut xs_null: CUdeviceptr = 0;
                    let mut yo = y;
                    let mut r = rows;
                    let mut c = cols;
                    let mut bb = b;
                    let mut fmt = bq.fmt.as_kernel_fmt().unwrap_or(0);
                    let mut po = post_op;
                    let mut args: [*mut c_void; 12] = [
                        (&mut wm as *mut CUdeviceptr).cast(),
                        (&mut wa as *mut CUdeviceptr).cast(),
                        (&mut ws as *mut CUdeviceptr).cast(),
                        (&mut xf as *mut CUdeviceptr).cast(),
                        (&mut xq_null as *mut CUdeviceptr).cast(),
                        (&mut xs_null as *mut CUdeviceptr).cast(),
                        (&mut yo as *mut CUdeviceptr).cast(),
                        (&mut r as *mut i32).cast(),
                        (&mut c as *mut i32).cast(),
                        (&mut bb as *mut i32).cast(),
                        (&mut fmt as *mut i32).cast(),
                        (&mut po as *mut i32).cast(),
                    ];
                    return self.launch_pdl(
                        self.fns.bq_gemv_1r_b8,
                        (rows as u32).div_ceil(8),
                        (b as u32).div_ceil(8),
                        256,
                        &mut args,
                    );
                }
                let (xq_pre, xsc_pre) = if b > 1 && bq.fmt != dense_quant::Q4DenseFmt::Fp8 {
                    self.ensure_verify_xq_i8(x, cols, b)?
                } else {
                    (0, 0)
                };
                self.gemv_bq_launch(bq, x, xq_pre, xsc_pre, y, rows, cols, b, post_op)
            }
        }
    }

    /// Universal `B = 1 + drafts.len()` (`<= 16`) `0-ULP` Weight-Sharing + Active-Expert-Grouped
    /// Speculative Verification across Official FP8, ModelOpt NVFP4, and FLIST `3.0 bpw` + Q8.
    pub fn verify_spec_tokens(
        &mut self,
        cur_tok: u32,
        drafts: &[u32],
    ) -> Result<(Vec<u32>, usize), String> {
        self.verify_spec_tree_tokens(cur_tok, drafts, 0, 1 + drafts.len())
            .map(|(em, acc, _)| (em, acc))
    }

    /// Universal `B <= 16` Single-Tile 2-Branch Tree Speculative Verification (`#529`, `0-ULP == Solo`):
    /// Packs `[Root(0)..=Trunk(split_parent), D(split_parent+1..split_m), M(split_m..b)]` into one pass
    /// (`split_m >= b` reduces to standard linear-chain verification) and returns `(emitted, acc, win_branch_m)`.
    pub fn verify_spec_tree_tokens(
        &mut self,
        cur_tok: u32,
        drafts: &[u32],
        split_parent: usize,
        split_m: usize,
    ) -> Result<(Vec<u32>, usize, bool), String> {
        self.verify_spec_tree_tokens_impl(
            cur_tok,
            drafts,
            split_parent,
            split_m,
            GuidedVerifyInput::None,
        )
    }

    /// Returns total `verify_prefix_graphs` captures recorded on this engine (`#958` telemetry).
    #[inline]
    pub fn verify_prefix_graph_capture_count(&self) -> u64 {
        self.verify_snap
            .as_ref()
            .map_or(0, |vs| vs.verify_prefix_graph_captures)
    }

    /// Guided multi-span speculative verification (`#942`, `#958`, `kindlingai/tessera#3325`):
    /// verifies a `ForcedDraftPlan` (`plan.tokens` + `plan.is_forced`) in a single batched
    /// target forward pass (`B = 1 + plan.len()`) with per-row `CompiledGrammar` masking on
    /// non-forced rows (`0-ULP` identical to grammar-masked `--spec 0`), skipping mask + argmax
    /// on deterministically forced rows (`forced_token_unique_equivalence`), overlapping CPU
    /// row-mask construction with the already-captured 40-layer body CUDA Graph (`#958`), and
    /// advancing `grammar` only across the committed `emitted` tokens.
    pub fn verify_spec_tokens_guided(
        &mut self,
        cur_tok: u32,
        plan: &crate::grammar::ForcedDraftPlan,
        grammar: &mut crate::grammar::CompiledGrammar,
    ) -> Result<(Vec<u32>, usize), String> {
        let d_len = low_ir::mtp_verify_clamp_dlen_1116_ir(plan.tokens.len() as u64) as usize;
        if d_len == 0 || self.pos + 1 + d_len > self.max_ctx {
            let bs = grammar.allow_bitset().clone();
            self.set_allow_bitset(&bs)?;
            let t = self.forward_token(cur_tok, true)?;
            grammar.advance_token(t);
            return Ok((vec![t], 0));
        }
        let b = 1 + d_len;
        if self.d_allow_bitset.is_none() {
            self.d_allow_bitset = Some(DeviceBuf::alloc_zeroed(
                &self.ctx,
                Q4_VOCAB.div_ceil(32) * 4,
            )?);
        }
        if self.d_logits_dirty_allow_bitset.is_none() {
            self.d_logits_dirty_allow_bitset = Some(DeviceBuf::alloc_zeroed(
                &self.ctx,
                Q4_VOCAB.div_ceil(32) * 4,
            )?);
        }
        let (emitted, acc, _) = if self.slot_masks.guided_verify_overlap_mode_958 == 0 {
            let prepared = build_guided_row_masks_958(plan, d_len, grammar);
            self.verify_spec_tree_tokens_impl(
                cur_tok,
                &plan.tokens[..d_len],
                0,
                b,
                GuidedVerifyInput::Prepared(prepared),
            )?
        } else {
            self.verify_spec_tree_tokens_impl(
                cur_tok,
                &plan.tokens[..d_len],
                0,
                b,
                GuidedVerifyInput::Deferred { plan, grammar },
            )?
        };
        for &t in &emitted {
            grammar.advance_token(t);
        }
        Ok((emitted, acc))
    }

    /// Fail-closed Lean 4 SSOT boundary guard (`#1366`): rejects `k_keep > draft_len`
    /// or `pos + k_keep > max_ctx` before advancing KV/MTP/DFlash2 commit cursors.
    #[inline]
    pub(crate) fn checked_verify_k_keep_1366(
        k_keep: usize,
        draft_len: usize,
        pos: usize,
        max_ctx: usize,
    ) -> Result<usize, String> {
        if !low_ir::q4_verify_k_keep_valid_1366_ir(
            k_keep as u64,
            draft_len as u64,
            pos as u64,
            max_ctx as u64,
        ) {
            return Err(format!(
                "verify k_keep={k_keep} violates Lean SSOT bounds (draft_len={draft_len}, pos={pos}, max_ctx={max_ctx})"
            ));
        }
        Ok(k_keep)
    }

    pub(crate) fn verify_spec_tree_tokens_impl(
        &mut self,
        cur_tok: u32,
        drafts: &[u32],
        split_parent: usize,
        split_m: usize,
        guided: GuidedVerifyInput<'_>,
    ) -> Result<(Vec<u32>, usize, bool), String> {
        // Order solo reads after asynchronous batched GDN and PLE writes.
        self.wait_pending_gdn_commit()?;
        if !low_ir::df2_nonzero_len_1153_ir(drafts.len() as u64) {
            let t = self.forward_token(cur_tok, true)?;
            return Ok((vec![t], 0, false));
        }
        let d_len = low_ir::mtp_verify_clamp_dlen_1116_ir(drafts.len() as u64) as usize;
        let b = 1 + d_len;
        if !low_ir::q4_verify_k_keep_valid_1366_ir(
            b as u64,
            b as u64,
            self.pos as u64,
            self.max_ctx as u64,
        ) {
            let t = self.forward_token(cur_tok, true)?;
            return Ok((vec![t], 0, false));
        }
        self.ensure_active_slot_kv_rw(self.pos, self.pos + b)?;
        let is_guided = !matches!(guided, GuidedVerifyInput::None);
        let is_tree = low_ir::q4_verify_tree_valid_1366_ir(
            is_guided,
            self.sampling_temp != 0.0,
            self.allow_bitset_active,
            self.active_slot as u64,
            split_parent as u64,
            split_m as u64,
            b as u64,
        );
        let eff_parent = low_ir::q4_vf_select_u64_1366_ir(is_tree, split_parent as u64, 0) as usize;
        let eff_split_m =
            low_ir::q4_vf_select_u64_1366_ir(is_tree, split_m as u64, b as u64) as usize;
        self.ensure_verify_pf_scratch_1660(b.max(32))?;
        let need_logits_bytes = Q4_VERIFY_MAX_B * Q4_VOCAB * 4;
        if self
            .d_logits_c4
            .as_ref()
            .is_none_or(|buf| buf.byte_len < need_logits_bytes)
        {
            self.d_logits_c4 = Some(DeviceBuf::alloc_zeroed(&self.ctx, need_logits_bytes)?);
        }
        let need_argmax_bytes = Q4_VERIFY_MAX_B * 4;
        if self
            .d_argmax_c4
            .as_ref()
            .is_none_or(|buf| buf.byte_len < need_argmax_bytes)
        {
            self.d_argmax_c4 = Some(DeviceBuf::alloc_zeroed(&self.ctx, need_argmax_bytes)?);
        }
        if self.verify_snap.is_none() {
            self.verify_snap = Some(Q4VerifySnap::alloc(&self.ctx, &self.layers, self.max_ctx)?);
        }

        let mut toks = [0u32; Q4_VERIFY_MAX_B];
        toks[0] = cur_tok;
        toks[1..b].copy_from_slice(&drafts[..d_len]);
        let base_pos = self.pos;
        if low_ir::q4_verify_mtp_needs_sync_1366_ir(self.mtp.is_some(), base_pos as u64) {
            let need_cur_commit = self
                .mtp
                .as_ref()
                .is_some_and(|mtp| mtp.committed_pos + mtp.pending_toks.len() < base_pos);
            if need_cur_commit {
                let d_hc_ptr = self.d_hc.ptr;
                self.enqueue_mtp_pending(d_hc_ptr, &[cur_tok])?;
            } else if let Some(mtp) = &self.mtp {
                if !low_ir::df2_nonzero_len_1153_ir(mtp.pending_toks.len() as u64) {
                    if let AttnLayerGpu::Qsa { idx_raw_k_ring, .. } = &mtp.layer0.attn {
                        unsafe {
                            check_cu(
                                (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                    idx_raw_k_ring.ptr,
                                    mtp.d_ring_snap.ptr,
                                    idx_raw_k_ring.byte_len,
                                    self.ctx.compute_stream,
                                ),
                                "DtoD(restore_mtp_ring)",
                            )?;
                        }
                    }
                }
            }
        }
        let mut ple_hist_states = [(0i64, 0i64); Q4_VERIFY_MAX_B];

        // 1. Gather sequential/branched PLE embeddings into pinned host buffer & upload per-step meta
        let (m, head_sizes, head_offsets, fp8_lut) = {
            let ple = self.layers[1].ple.as_ref().ok_or("missing L1 PLE")?;
            (
                ple.multipliers,
                ple.head_sizes,
                ple.head_offsets,
                ple.fp8_lut,
            )
        };
        let h_ple_ptr = self.pf_scratch.as_ref().unwrap().h_ple_emb[0].host_ptr as *mut f32;
        let ple_host = unsafe { core::slice::from_raw_parts_mut(h_ple_ptr, b * Q4_D) };
        let h_mt_ptr = self.verify_snap.as_ref().unwrap().h_meta_toks.host_ptr as *mut i32;
        let d_metas_base = self.verify_snap.as_ref().unwrap().d_metas_packed.ptr;
        let h_mt_slice = unsafe { core::slice::from_raw_parts_mut(h_mt_ptr, VERIFY_FORWARD_WORDS) };
        let has_ssd = self.layers[1]
            .ple
            .as_ref()
            .and_then(|p| p.ssd_store.as_ref())
            .is_some();
        let mut ssd_reqs = [(0usize, 0usize); Q4_VERIFY_MAX_B * 16];
        for t in 0..b.min(Q4_VERIFY_MAX_B_SSOT) {
            if low_ir::q4_verify_tree_fork_at_split_1366_ir(is_tree, t as u64, eff_split_m as u64) {
                let (fp1, fp2) = ple_hist_states[eff_parent];
                self.ple_prev1 = fp1;
                self.ple_prev2 = fp2;
            }
            let s0 = toks[t] as i64;
            let s1 = self.ple_prev1;
            let s2 = self.ple_prev2;
            self.ple_prev2 = self.ple_prev1;
            self.ple_prev1 = s0;
            ple_hist_states[t] = (self.ple_prev1, self.ple_prev2);

            let rope_pos = low_ir::q4_verify_rope_pos_1366_ir(
                base_pos as u64,
                t as u64,
                eff_parent as u64,
                eff_split_m as u64,
            ) as usize;
            h_mt_slice[t * 2] = toks[t] as i32;
            h_mt_slice[t * 2 + 1] = rope_pos as i32;
            h_mt_slice[128 + t] = toks[t] as i32;

            if has_ssd {
                for h in 0..16usize {
                    let mixed = if low_ir::q4_verify_anchor_primary_1366_ir(h as u64) {
                        s0.wrapping_mul(m[0]) ^ s1.wrapping_mul(m[1])
                    } else {
                        s0.wrapping_mul(m[0]) ^ s1.wrapping_mul(m[1]) ^ s2.wrapping_mul(m[2])
                    };
                    let gid = mixed.rem_euclid(head_sizes[h]) + head_offsets[h];
                    ssd_reqs[t * 16 + h] = (
                        (gid / Q4_PLE_SHARD_ROWS) as usize,
                        (gid % Q4_PLE_SHARD_ROWS) as usize,
                    );
                }
            } else {
                let dst = &mut ple_host[t * Q4_D..(t + 1) * Q4_D];
                for h in 0..16usize {
                    let mixed = if low_ir::q4_verify_anchor_primary_1366_ir(h as u64) {
                        s0.wrapping_mul(m[0]) ^ s1.wrapping_mul(m[1])
                    } else {
                        s0.wrapping_mul(m[0]) ^ s1.wrapping_mul(m[1]) ^ s2.wrapping_mul(m[2])
                    };
                    let gid = mixed.rem_euclid(head_sizes[h]) + head_offsets[h];
                    let shard_idx = (gid / Q4_PLE_SHARD_ROWS) as usize;
                    let row_idx = (gid % Q4_PLE_SHARD_ROWS) as usize;
                    let _ = fp8_lut;
                    self.layers[1].ple.as_ref().unwrap().read_row_f32(
                        &self.sharded,
                        shard_idx,
                        row_idx,
                        &mut dst[h * 128..(h + 1) * 128],
                    )?;
                }
            }
        }
        if has_ssd {
            if let Some(ssd) = self.layers[1]
                .ple
                .as_ref()
                .and_then(|p| p.ssd_store.as_ref())
            {
                ssd.gather_verify_window_with_anchor_f32(
                    &ssd_reqs[..b * 16],
                    &fp8_lut,
                    &mut ple_host[..b * Q4_D],
                )?;
            }
        }

        let pf = self.pf_scratch.as_ref().unwrap();
        let pf_tok_ids = pf.tok_ids.ptr;
        let pf_hc = pf.hc.ptr;
        let pf_ple_emb = pf.ple_emb.ptr;
        let logits_b = self.d_logits_c4.as_ref().unwrap().ptr;
        let _argmax_b = self.d_argmax_c4.as_ref().unwrap().ptr;

        h_mt_slice[32] = eff_parent as i32;
        h_mt_slice[33] = eff_split_m as i32;
        h_mt_slice[34] = 0;
        h_mt_slice[35] = 0;
        h_mt_slice[36] = 0; // tree_mode = 0 (legacy linear / #529 2-branch)
        h_mt_slice[128 + b] = -1;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    d_metas_base,
                    h_mt_ptr.cast(),
                    40 * 4,
                    self.ctx.compute_stream,
                ),
                "HtoDAsync(verify_metas_packed)",
            )?;
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    pf_tok_ids,
                    h_mt_ptr.add(128).cast(),
                    (b + 1) * 4,
                    self.ctx.compute_stream,
                ),
                "HtoDAsync(verify_tok_ids)",
            )?;
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    pf_ple_emb,
                    h_ple_ptr.cast(),
                    b * Q4_D * 4,
                    self.ctx.compute_stream,
                ),
                "HtoDAsync(verify_ple_emb)",
            )?;
        }

        // Capture/replay per-bucket CUDA Graph on slot 0 when 100% VRAM-resident (`~2.2 ms/win` saved!)
        let want_vf_sparse = low_ir::q4_verify_want_sparse_1366_ir(base_pos as u64, b as u64);
        if low_ir::q4_mtp_sparse_stale_1366_ir(self.verify_sparse_active, want_vf_sparse) {
            self.verify_sparse_active = want_vf_sparse;
            if let Some(vs) = &mut self.verify_snap {
                vs.clear_graphs();
            }
        }
        let dual_lut_on = self.ensure_dual_lut_step_1664(b)?;
        let use_graph = low_ir::q4_dual_lut_graph_allowed_1664_ir(
            self.active_slot as u64,
            self.spilled_layers as u64,
            dual_lut_on,
            self.graph_capture_failed,
            b as u64,
        ) && {
            #[cfg(test)]
            {
                !self.exact_cpu_topk_ref
            }
            #[cfg(not(test))]
            {
                true
            }
        };
        let use_prefix_graph = !use_graph
            && self.active_slot == 0
            && self.spilled_layers > 0
            && self.bevy_enabled
            && self.resident_layers > 0
            && !self.graph_capture_failed;
        let use_guided_body_graph =
            is_guided && (use_graph || use_prefix_graph) && self.resident_layers > 0;
        let par = self.ssm_parity as usize;
        let mut had_existing_prefix_graph = false;
        if use_prefix_graph || use_guided_body_graph {
            let has_pg = self
                .verify_snap
                .as_ref()
                .and_then(|vs| vs.verify_prefix_graphs[par].get(b).and_then(|g| g.as_ref()))
                .is_some();
            had_existing_prefix_graph = has_pg;
            if !has_pg {
                self.ctx.sync_compute()?;
                match CapturedGraphExec::capture(&self.ctx, |_| {
                    self.record_verify_forward_range(b, 0, self.resident_layers, true, false)
                }) {
                    Ok(g) => {
                        let vs = self.verify_snap.as_mut().unwrap();
                        vs.verify_prefix_graphs[par][b] = Some(g);
                        vs.verify_prefix_graph_captures += 1;
                    }
                    Err(e) => {
                        eprintln!(
                            "[Qwen4GpuEngine] Verify Prefix CUDA Graph capture disabled for b={b} ({e})"
                        );
                        self.graph_capture_failed = true;
                    }
                }
            }
        }
        if use_graph && !is_guided {
            let has_g = self
                .verify_snap
                .as_ref()
                .and_then(|vs| vs.verify_graphs[par].get(b).and_then(|g| g.as_ref()))
                .is_some();
            if !has_g {
                self.ctx.sync_compute()?;
                match CapturedGraphExec::capture(&self.ctx, |_| self.record_verify_forward(b)) {
                    Ok(g) => {
                        self.verify_snap.as_mut().unwrap().verify_graphs[par][b] = Some(g);
                    }
                    Err(e) => {
                        eprintln!(
                            "[Qwen4GpuEngine] Verify CUDA Graph capture disabled for b={b} ({e})"
                        );
                        self.graph_capture_failed = true;
                    }
                }
            }
        }
        // Issue #958: overlap same-window CPU row-mask construction ONLY on existing 40/40 VRAM-resident
        // single-slot CUDA Graph replay (`can_overlap_guided_verify_958`); first capture, capture failure,
        // spill (`spilled_layers > 0`), `slot != 0`, and post-2048 graph-clear re-capture stay in original order.
        let can_overlap_958 = can_overlap_guided_verify_958(
            use_graph,
            use_guided_body_graph,
            had_existing_prefix_graph,
            self.slot_masks.guided_verify_overlap_mode_958 == 2,
        );
        // `guided_resolved` stays alive strictly past `self.ctx.sync_compute()` (and on error paths
        // we explicitly sync before returning) so in-flight H2D transfers never read freed host buffers.
        let mut guided_resolved: Option<GuidedRowMasks> = None;
        let guided_used_cert_head = if is_guided {
            let has_pg = use_guided_body_graph
                && self
                    .verify_snap
                    .as_ref()
                    .and_then(|vs| vs.verify_prefix_graphs[par].get(b).and_then(|x| x.as_ref()))
                    .is_some();
            if has_pg {
                if can_overlap_958 {
                    if let Err(e) = self
                        .verify_snap
                        .as_ref()
                        .and_then(|vs| vs.verify_prefix_graphs[par].get(b).and_then(|x| x.as_ref()))
                        .unwrap()
                        .replay()
                    {
                        let _ = self.ctx.sync_compute();
                        return Err(e);
                    }
                    guided_resolved = Some(materialize_guided_row_masks_958(guided, d_len));
                    let row_masks = &guided_resolved.as_ref().unwrap().row_masks;
                    match self.record_verify_forward_range_with_head(
                        b,
                        self.resident_layers,
                        Q4_LAYERS,
                        false,
                        true,
                        Some(row_masks),
                    ) {
                        Ok(used_cert) => used_cert,
                        Err(e) => {
                            let _ = self.ctx.sync_compute();
                            return Err(e);
                        }
                    }
                } else {
                    guided_resolved = Some(materialize_guided_row_masks_958(guided, d_len));
                    self.verify_snap
                        .as_ref()
                        .and_then(|vs| vs.verify_prefix_graphs[par].get(b).and_then(|x| x.as_ref()))
                        .unwrap()
                        .replay()?;
                    let row_masks = &guided_resolved.as_ref().unwrap().row_masks;
                    match self.record_verify_forward_range_with_head(
                        b,
                        self.resident_layers,
                        Q4_LAYERS,
                        false,
                        true,
                        Some(row_masks),
                    ) {
                        Ok(used_cert) => used_cert,
                        Err(e) => {
                            let _ = self.ctx.sync_compute();
                            return Err(e);
                        }
                    }
                }
            } else {
                guided_resolved = Some(materialize_guided_row_masks_958(guided, d_len));
                let row_masks = &guided_resolved.as_ref().unwrap().row_masks;
                match self.record_verify_forward_range_with_head(
                    b,
                    0,
                    Q4_LAYERS,
                    true,
                    true,
                    Some(row_masks),
                ) {
                    Ok(used_cert) => used_cert,
                    Err(e) => {
                        let _ = self.ctx.sync_compute();
                        return Err(e);
                    }
                }
            }
        } else if use_prefix_graph {
            if let Some(g) = self
                .verify_snap
                .as_ref()
                .and_then(|vs| vs.verify_prefix_graphs[par].get(b).and_then(|x| x.as_ref()))
            {
                g.replay()?;
                self.record_verify_forward_range(b, self.resident_layers, Q4_LAYERS, false, true)?;
            } else {
                self.record_verify_forward(b)?;
            }
            false
        } else if use_graph {
            if let Some(g) = self
                .verify_snap
                .as_ref()
                .and_then(|vs| vs.verify_graphs[par].get(b).and_then(|x| x.as_ref()))
            {
                g.replay()?;
            } else {
                self.record_verify_forward(b)?;
            }
            false
        } else {
            self.record_verify_forward(b)?;
            false
        };
        if let Some(df2) = &mut self.dflash2 {
            if df2.aux_overlap_c1_eligible(b) {
                df2.mark_aux_precomputed_c1(b);
            }
        }
        if dual_lut_on {
            self.enqueue_dual_lut_window_ids_dtoh_1664()?;
        }

        self.ctx.sync_compute()?;
        let (emitted, acc, win_m, last_row) = if !is_guided
            && self.sampling_temp > 0.0
            && !self.allow_bitset_active
        {
            // Exact Lossless Speculative Rejection Sampling (Leviathan et al. 2023 / Chen et al. 2023):
            // Preserves 100% exact target `softmax(logits / temp)` + `top_p` distribution (`0` bias!).
            let mut em = Vec::with_capacity(b);
            let mut acc_cnt = 0usize;
            for (t, &x_draft) in drafts
                .iter()
                .enumerate()
                .take(d_len.min(Q4_VERIFY_MAX_B_SSOT))
            {
                let (p_pmf, extra_opt) = self.build_target_pmf_from_pinned(t);
                let p_x = p_pmf
                    .iter()
                    .find(|&&(tid, _)| tid == x_draft)
                    .map(|&(_, p)| p)
                    .or_else(|| extra_opt.filter(|&(tid, _)| tid == x_draft).map(|(_, p)| p))
                    .unwrap_or(0.0);
                let q_pmf_opt: Option<&[(u32, f32)]> = if let Some(df2) = &self.dflash2 {
                    df2.last_q_pmfs.get(t).map(Vec::as_slice)
                } else if self.mtp.is_some() {
                    self.last_mtp_q_pmfs.get(t).map(Vec::as_slice)
                } else {
                    None
                };
                let q_x = q_pmf_opt
                    .and_then(|qp| qp.iter().find(|&&(tid, _)| tid == x_draft).map(|&(_, p)| p))
                    .unwrap_or(1.0)
                    .max(1e-12);
                let accept_prob = if q_pmf_opt.is_none() {
                    p_x.min(1.0)
                } else {
                    (p_x / q_x).min(1.0)
                };
                let u_acc = Self::splitmix64_u01(
                    self.sampling_seed,
                    ((base_pos + t) as u64).wrapping_mul(0xA24B_AED4),
                );
                if u_acc < accept_prob {
                    em.push(x_draft);
                    acc_cnt += 1;
                } else {
                    let mut resid: Vec<(u32, f32)> = Vec::with_capacity(p_pmf.len());
                    let mut r_sum = 0.0f32;
                    for &(ytok, py) in &p_pmf {
                        let qy = if let Some(qp) = q_pmf_opt {
                            qp.iter()
                                .find(|&&(tid, _)| tid == ytok)
                                .map_or(0.0, |&(_, p)| p)
                        } else if ytok == x_draft {
                            1.0
                        } else {
                            0.0
                        };
                        let diff = (py - qy).max(0.0);
                        if diff > 0.0 {
                            resid.push((ytok, diff));
                            r_sum += diff;
                        }
                    }
                    let bonus = if r_sum > 1e-12 {
                        let u_res = Self::splitmix64_u01(
                            self.sampling_seed,
                            ((base_pos + t) as u64).wrapping_mul(0x9FB2_1C65),
                        );
                        let target = u_res * r_sum;
                        let mut run = 0.0f32;
                        let mut pick = resid[0].0;
                        for (ri, &(ytok, w)) in resid.iter().enumerate() {
                            run += w;
                            if low_ir::q4_verify_pmf_pick_1366_ir(
                                target < run,
                                ri as u64,
                                resid.len() as u64,
                            ) {
                                pick = ytok;
                                break;
                            }
                        }
                        pick
                    } else {
                        self.sample_row_from_pinned(t, base_pos + t)
                    };
                    em.push(bonus);
                    break;
                }
            }
            if low_ir::q4_verify_full_linear_accept_1366_ir(false, acc_cnt as u64, d_len as u64) {
                let bonus = self.sample_row_from_pinned(d_len, base_pos + d_len);
                em.push(bonus);
            }
            (em, acc_cnt, false, acc_cnt)
        } else {
            let mut preds_i32 = [0i32; Q4_VERIFY_MAX_B];
            unsafe {
                let hp = self.verify_snap.as_ref().unwrap().h_preds_pinned.host_ptr as *const i32;
                for (i, slot) in preds_i32
                    .iter_mut()
                    .take(b.min(Q4_VERIFY_MAX_B_SSOT))
                    .enumerate()
                {
                    *slot = core::ptr::read_volatile(hp.add(i));
                }
            }
            if let Some(resolved) = &guided_resolved {
                for (i, fopt) in resolved
                    .forced_toks
                    .iter()
                    .enumerate()
                    .take(b.min(Q4_VERIFY_MAX_B_SSOT))
                {
                    if let Some(ftok) = fopt {
                        preds_i32[i] = *ftok as i32;
                    }
                }
            }
            if !is_tree {
                let mut acc_cnt = 0usize;
                while low_ir::q4_verify_acc_match_1366_ir(
                    acc_cnt as u64,
                    d_len as u64,
                    acc_cnt < d_len && preds_i32[acc_cnt] as u32 == drafts[acc_cnt],
                ) {
                    acc_cnt += 1;
                }
                let k_keep = acc_cnt + 1;
                let em: Vec<u32> = preds_i32[..k_keep].iter().map(|&x| x as u32).collect();
                (em, acc_cnt, false, acc_cnt)
            } else {
                let mut trunk_acc = 0usize;
                while low_ir::q4_verify_acc_match_1366_ir(
                    trunk_acc as u64,
                    eff_parent as u64,
                    trunk_acc < eff_parent && preds_i32[trunk_acc] as u32 == toks[trunk_acc + 1],
                ) {
                    trunk_acc += 1;
                }
                if low_ir::q4_mtp_commit_has_more_1366_ir(trunk_acc as u64, eff_parent as u64) {
                    let em: Vec<u32> = preds_i32[..=trunk_acc].iter().map(|&x| x as u32).collect();
                    (em, trunk_acc, false, trunk_acc)
                } else {
                    let fork_pred = preds_i32[eff_parent] as u32;
                    if !low_ir::q4_mtp_graph_key_stale_1366_ir(
                        fork_pred as u64,
                        toks[eff_parent + 1] as u64,
                    ) {
                        let mut r = eff_parent + 1;
                        while low_ir::q4_verify_branch_match_1366_ir(
                            r as u64,
                            eff_split_m as u64,
                            r + 1 < eff_split_m && preds_i32[r] as u32 == toks[r + 1],
                        ) {
                            r += 1;
                        }
                        let em: Vec<u32> = preds_i32[..=r].iter().map(|&x| x as u32).collect();
                        (em, r, false, r)
                    } else if !low_ir::q4_mtp_graph_key_stale_1366_ir(
                        fork_pred as u64,
                        toks[eff_split_m] as u64,
                    ) {
                        let mut r = eff_split_m;
                        while low_ir::q4_verify_branch_match_1366_ir(
                            r as u64,
                            b as u64,
                            r + 1 < b && preds_i32[r] as u32 == toks[r + 1],
                        ) {
                            r += 1;
                        }
                        let acc_m = (r - eff_split_m) + 1;
                        let acc_cnt = eff_parent + acc_m;
                        let mut em: Vec<u32> = Vec::with_capacity(acc_cnt + 1);
                        for &x in preds_i32[..=eff_parent].iter().take(Q4_VERIFY_MAX_B_SSOT) {
                            em.push(x as u32);
                        }
                        for &x in preds_i32[eff_split_m..=r].iter().take(Q4_VERIFY_MAX_B_SSOT) {
                            em.push(x as u32);
                        }
                        (em, acc_cnt, true, r)
                    } else {
                        let em: Vec<u32> =
                            preds_i32[..=eff_parent].iter().map(|&x| x as u32).collect();
                        (em, eff_parent, false, eff_parent)
                    }
                }
            }
        };
        let k_keep = Self::checked_verify_k_keep_1366(acc + 1, b, base_pos, self.max_ctx)?;
        let row_of = |j: usize| -> usize {
            low_ir::q4_verify_tree_row_of_1366_ir(
                win_m,
                j as u64,
                eff_parent as u64,
                eff_split_m as u64,
            ) as usize
        };
        self.observe_tok_slice(&emitted);
        self.pos = base_pos + k_keep;
        let (p1, p2) = ple_hist_states[last_row];
        self.ple_prev1 = p1;
        self.ple_prev2 = p2;

        // Commit ONLY the `k_keep = acc + 1` accepted target positions into DFlash2's KV ring,
        // and copy the last accepted token's logits into `self.d_logits` for `read_logits()`.
        if self.dflash2.is_some() {
            let mut kept_toks = [0u32; Q4_VERIFY_MAX_B];
            for (j, slot) in kept_toks
                .iter_mut()
                .take(k_keep.min(Q4_VERIFY_MAX_B_SSOT))
                .enumerate()
            {
                *slot = toks[row_of(j)];
            }
            let head_ref = self.target_head_ref();
            if let Some(df2) = &mut self.dflash2 {
                df2.note_tokens(&kept_toks[..k_keep], head_ref)?;
                if win_m {
                    let acc_m = k_keep - (eff_parent + 1);
                    df2.compact_branch_taps(eff_parent + 1, eff_split_m, acc_m)?;
                }
                df2.commit_taps(k_keep)?;
            }
        }
        if low_ir::q4_verify_mtp_needs_sync_1366_ir(self.mtp.is_some(), acc as u64) {
            if low_ir::q4_verify_mtp_branch_commit_split_1366_ir(
                win_m,
                acc as u64,
                eff_parent as u64,
            ) {
                let n_trunk = eff_parent + 1;
                self.enqueue_mtp_pending(pf_hc, &emitted[..n_trunk])?;
                self.enqueue_mtp_pending(
                    pf_hc + (eff_split_m * Q4_HC_D * 4) as u64,
                    &emitted[n_trunk..acc],
                )?;
            } else {
                self.enqueue_mtp_pending(pf_hc, &emitted[..acc])?;
            }
        }
        let pf_x = self.pf_scratch.as_ref().unwrap().x.ptr;
        // Single-source-of-truth `used_cert_head` (`#953`): guided path receives the exact boolean
        // returned by `record_verify_forward_range_with_head` (so `non_forced == 3` can never drift!).
        let used_cert_head = if is_guided {
            guided_used_cert_head
        } else {
            !self.allow_bitset_active
                && !self.certified_rounding
                && (self.sampling_temp > 0.0
                    || (self.cert_head.is_some() && matches!(self.lm_head, DenseWeight::Bf16(_))))
        };
        let mut dirty_allow_bitset = false;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                    self.d_hc.ptr,
                    pf_hc + (last_row * Q4_HC_D * 4) as u64,
                    Q4_HC_D * 4,
                    self.ctx.compute_stream,
                ),
                "DtoD(verify_hc_keep)",
            )?;
            if used_cert_head {
                check_cu(
                    (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                        self.d_last_logits_x.ptr,
                        pf_x + (last_row * Q4_D * 4) as u64,
                        Q4_D * 4,
                        self.ctx.compute_stream,
                    ),
                    "DtoD(verify_last_x_keep)",
                )?;
                if is_guided {
                    let row_bs: Option<crate::grammar::AllowBitset> = guided_resolved
                        .as_ref()
                        .and_then(|g| g.row_masks.get(last_row))
                        .and_then(|m| m.clone())
                        .or_else(|| {
                            guided_resolved
                                .as_ref()
                                .and_then(|g| g.forced_toks.get(last_row))
                                .and_then(|&f| f)
                                .map(|ftok| {
                                    let mut bs = crate::grammar::AllowBitset::new_empty(Q4_VOCAB);
                                    bs.allow(ftok as usize);
                                    bs
                                })
                        });
                    if let (Some(bs), Some(db_snap)) = (row_bs, &self.d_logits_dirty_allow_bitset) {
                        check_cu(
                            (self.ctx.api.cuMemcpyHtoD_v2)(
                                db_snap.ptr,
                                bs.as_u32_slice().as_ptr().cast(),
                                bs.byte_len(),
                            ),
                            "cuMemcpyHtoD(guided_logits_dirty_allow_bitset)",
                        )?;
                        dirty_allow_bitset = true;
                    }
                }
            } else {
                check_cu(
                    (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                        self.d_logits.ptr,
                        logits_b + (last_row * Q4_VOCAB * 4) as u64,
                        Q4_VOCAB * 4,
                        self.ctx.compute_stream,
                    ),
                    "DtoD(verify_logits_keep)",
                )?;
                // If dense guided verify committed a uniquely forced row (whose row skipped
                // `mask_logits_allow_bitset`), apply its 1-bit `AllowBitset` + `forbid_thinking`
                // so `read_logits()` matches masked dense logits 0-ULP across the entire vocab!
                if is_guided
                    && guided_resolved
                        .as_ref()
                        .and_then(|g| g.row_masks.get(last_row))
                        .is_some_and(Option::is_none)
                {
                    if let (Some(ftok), Some(db_snap)) = (
                        guided_resolved
                            .as_ref()
                            .and_then(|g| g.forced_toks.get(last_row))
                            .and_then(|&f| f),
                        &self.d_logits_dirty_allow_bitset,
                    ) {
                        let mut bs = crate::grammar::AllowBitset::new_empty(Q4_VOCAB);
                        bs.allow(ftok as usize);
                        check_cu(
                            (self.ctx.api.cuMemcpyHtoD_v2)(
                                db_snap.ptr,
                                bs.as_u32_slice().as_ptr().cast(),
                                bs.byte_len(),
                            ),
                            "cuMemcpyHtoD(guided_dense_forced_bitset)",
                        )?;
                        let mut lg = self.d_logits.ptr;
                        let mut aw = db_snap.ptr;
                        let mut m_args: [*mut c_void; 2] = [
                            (&mut lg as *mut CUdeviceptr).cast(),
                            (&mut aw as *mut CUdeviceptr).cast(),
                        ];
                        self.launch(
                            self.fns.mask_logits_allow_bitset,
                            (Q4_VOCAB / 256) as u32,
                            1,
                            256,
                            &mut m_args,
                        )?;
                        if self.forbid_thinking {
                            let neg_inf_src = self.h_step_meta.host_ptr.add(8).cast();
                            let dst = self.d_logits.ptr
                                + (crate::qwen_bpe::QWEN_TOK_THINK_OPEN as usize * 4) as u64;
                            check_cu(
                                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                    dst,
                                    neg_inf_src,
                                    4,
                                    self.ctx.compute_stream,
                                ),
                                "cuMemcpyHtoDAsync(guided_dense_forced_forbid)",
                            )?;
                        }
                    }
                }
            }
        }
        self.logits_dirty.set(used_cert_head);
        self.logits_dirty_forbid
            .set(used_cert_head && self.forbid_thinking);
        self.logits_dirty_allow_bitset.set(dirty_allow_bitset);
        if dual_lut_on {
            let n_acc_rows =
                low_ir::q4_accepted_verify_rows_1664_ir(is_tree, acc as u64, b as u64) as usize;
            self.step_dual_lut_hot_promotion_1664(n_acc_rows)?;
        }

        // Zero-Copy Dual-Parity Verify State Commit/Rollback (`0 B` SSM DtoD on BOTH full & partial accept!):
        // - `record_verify_forward` keeps `ssm_state` untouched (`P_par`) and writes speculative post-`b` SSM state into `gdn_ssm0` (`P_{1-par}`).
        // - On linear full accept (`!is_tree && acc == d_len` on slot 0): O(1) CPU pointer swap `ssm_state <-> gdn_ssm0` + `ssm_parity ^= 1` (`0 B` GDDR7 copied, `0` launches!).
        // - On partial / 2-branch tree accept: upload 16B `[eff_parent, eff_split_m, win_m, last_row]` and replay `rollback_graphs[par][k_keep]` (`0` graph re-captures!).
        let use_state_graph = low_ir::q4_dual_lut_graph_allowed_1664_ir(
            self.active_slot as u64,
            self.spilled_layers as u64,
            dual_lut_on,
            self.graph_capture_failed,
            b as u64,
        );
        if low_ir::q4_verify_full_linear_accept_1366_ir(is_tree, acc as u64, d_len as u64) {
            if low_ir::q4_verify_is_slot0_1366_ir(self.active_slot as u64) {
                self.swap_ssm_with_verify_snap();
                self.ssm_parity ^= 1;
            } else {
                self.record_commit_verify_ssm()?;
            }
        } else {
            unsafe {
                let h_rb = h_mt_ptr.add(VERIFY_FORWARD_WORDS);
                core::ptr::write_volatile(h_rb, eff_parent as i32);
                core::ptr::write_volatile(h_rb.add(1), eff_split_m as i32);
                core::ptr::write_volatile(h_rb.add(2), i32::from(win_m));
                core::ptr::write_volatile(h_rb.add(3), last_row as i32);
                check_cu(
                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                        d_metas_base + 32 * 4,
                        h_rb.cast(),
                        16,
                        self.ctx.compute_stream,
                    ),
                    "HtoDAsync(verify_rb_tree_meta)",
                )?;
            }
            let par = self.ssm_parity as usize;
            if use_state_graph {
                let has_rg = self
                    .verify_snap
                    .as_ref()
                    .and_then(|vs| vs.rollback_graphs[par].get(k_keep).and_then(|g| g.as_ref()))
                    .is_some();
                if !has_rg {
                    self.ctx.sync_compute()?;
                    match CapturedGraphExec::capture(&self.ctx, |_| {
                        self.record_verify_rollback(k_keep)
                    }) {
                        Ok(g) => {
                            self.verify_snap.as_mut().unwrap().rollback_graphs[par][k_keep] =
                                Some(g);
                        }
                        Err(e) => {
                            eprintln!(
                                "[Qwen4GpuEngine] Rollback CUDA Graph capture disabled for k_keep={k_keep} ({e})"
                            );
                            self.graph_capture_failed = true;
                        }
                    }
                }
            }
            if use_state_graph {
                if let Some(rg) = self
                    .verify_snap
                    .as_ref()
                    .and_then(|vs| vs.rollback_graphs[par].get(k_keep).and_then(|x| x.as_ref()))
                {
                    rg.replay()?;
                } else {
                    self.record_verify_rollback(k_keep)?;
                }
            } else {
                self.record_verify_rollback(k_keep)?;
            }
        }
        Ok((emitted, acc, win_m))
    }

    pub(crate) fn swap_ssm_with_verify_snap(&mut self) {
        let Some(vsnap) = self.verify_snap.as_mut() else {
            return;
        };
        let mut g_idx = 0usize;
        for l in &mut self.layers {
            if let AttnLayerGpu::Gdn { ssm_state, .. } = &mut l.attn {
                core::mem::swap(ssm_state, &mut vsnap.gdn_ssm0[g_idx]);
                g_idx += 1;
            }
        }
    }

    pub(crate) fn ensure_canonical_ssm_parity(&mut self) -> Result<(), String> {
        if low_ir::ms_needs_canonical_ssm_parity_1115_ir(self.ssm_parity as u64) {
            self.swap_ssm_with_verify_snap();
            self.record_commit_verify_ssm()?;
            self.ssm_parity = 0;
        }
        Ok(())
    }

    pub(crate) fn record_commit_verify_ssm(&self) -> Result<(), String> {
        let vsnap = self.verify_snap.as_ref().unwrap();
        let mut g_idx = 0usize;
        for l in &self.layers {
            if let AttnLayerGpu::Gdn { ssm_state, .. } = &l.attn {
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                            ssm_state.ptr,
                            vsnap.gdn_ssm0[g_idx].ptr,
                            ssm_state.byte_len,
                            self.ctx.compute_stream,
                        ),
                        "DtoD(commit_gdn_ssm0)",
                    )?;
                }
                g_idx += 1;
            }
        }
        Ok(())
    }

    /// Position-independent (`d_metas_packed` device-resident) GDN/QSA/PLE state rollback for `k_keep = acc + 1` (`1..=15`).
    pub(crate) fn record_verify_rollback(&self, k_keep: usize) -> Result<(), String> {
        let acc = k_keep - 1;
        let k_keep_i32 = k_keep as i32;
        let vsnap = self.verify_snap.as_ref().unwrap();
        let d_metas_base = vsnap.d_metas_packed.ptr;
        if !low_ir::ms_slot_is_extra_1115_ir(self.active_slot as u64) {
            let par = self.ssm_parity as usize;
            let mut rbm = vsnap.d_rb_meta.ptr;
            let mut sm = d_metas_base;
            let mut kk = k_keep_i32;
            let mut a_cq: [*mut c_void; 3] = [
                (&mut rbm as *mut CUdeviceptr).cast(),
                (&mut sm as *mut CUdeviceptr).cast(),
                (&mut kk as *mut i32).cast(),
            ];
            self.launch(self.fns.rb_conv_qsa_all, 32, 41, 256, &mut a_cq)?;

            let mut rbg = vsnap.d_rb_gdn[par].ptr;
            let mut sm2 = d_metas_base;
            let mut a_ssm: [*mut c_void; 3] = [
                (&mut rbg as *mut CUdeviceptr).cast(),
                (&mut sm2 as *mut CUdeviceptr).cast(),
                (&mut kk as *mut i32).cast(),
            ];
            return self.launch(self.fns.rb_gdn_ssm_all, 64, 30, 256, &mut a_ssm);
        }
        if let Some(ple) = &self.layers[1].ple {
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                        ple.conv_hist4.ptr,
                        vsnap.ple_snaps[acc].ptr,
                        ple.conv_hist4.byte_len,
                        self.ctx.compute_stream,
                    ),
                    "DtoD(restore_ple)",
                )?;
            }
        }
        let mut g_idx = 0usize;
        let mut q_idx = 0usize;
        for l in &self.layers {
            match &l.attn {
                AttnLayerGpu::Gdn {
                    a_log,
                    dt_bias,
                    conv_state,
                    ssm_state,
                    ..
                } => {
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                conv_state.ptr,
                                vsnap.gdn_conv0[g_idx].ptr,
                                conv_state.byte_len,
                                self.ctx.compute_stream,
                            ),
                            "DtoD(restore_gdn_conv0)",
                        )?;
                    }
                    let mut qi_ptr = vsnap.saved_qkv_in[g_idx].ptr;
                    let mut cs = conv_state.ptr;
                    let mut sp_unused = 0i32;
                    let mut kk = k_keep_i32;
                    let mut sm = d_metas_base;
                    let mut snap_null: CUdeviceptr = 0;
                    let mut acc_cm: [*mut c_void; 6] = [
                        (&mut qi_ptr as *mut CUdeviceptr).cast(),
                        (&mut cs as *mut CUdeviceptr).cast(),
                        (&mut sp_unused as *mut i32).cast(),
                        (&mut kk as *mut i32).cast(),
                        (&mut sm as *mut CUdeviceptr).cast(),
                        (&mut snap_null as *mut CUdeviceptr).cast(),
                    ];
                    self.launch(self.fns.pf_gdn_conv_commit, 32, 1, 256, &mut acc_cm)?;
                    let mut qn = vsnap.saved_qkv_norm[g_idx].ptr;
                    let mut ar = vsnap.saved_a[g_idx].ptr;
                    let mut br = vsnap.saved_b[g_idx].ptr;
                    let mut al = a_log.ptr;
                    let mut db = dt_bias.ptr;
                    let mut ss_in_null: CUdeviceptr = 0;
                    let mut ss = ssm_state.ptr;
                    let mut ro_null: CUdeviceptr = 0;
                    let mut sm_null: CUdeviceptr = 0;
                    let mut av: [*mut c_void; 10] = [
                        (&mut qn as *mut CUdeviceptr).cast(),
                        (&mut ar as *mut CUdeviceptr).cast(),
                        (&mut br as *mut CUdeviceptr).cast(),
                        (&mut al as *mut CUdeviceptr).cast(),
                        (&mut db as *mut CUdeviceptr).cast(),
                        (&mut ss_in_null as *mut CUdeviceptr).cast(),
                        (&mut ss as *mut CUdeviceptr).cast(),
                        (&mut ro_null as *mut CUdeviceptr).cast(),
                        (&mut kk as *mut i32).cast(),
                        (&mut sm_null as *mut CUdeviceptr).cast(),
                    ];
                    self.launch(self.fns.gdn_verify_8col, 256, 1, 256, &mut av)?;
                    g_idx += 1;
                }
                AttnLayerGpu::Qsa {
                    index_qk_proj,
                    idx_raw_k_ring,
                    ..
                } => {
                    if index_qk_proj.is_some() {
                        unsafe {
                            check_cu(
                                (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                    idx_raw_k_ring.ptr,
                                    vsnap.qsa_idx_ring0[q_idx].ptr,
                                    idx_raw_k_ring.byte_len,
                                    self.ctx.compute_stream,
                                ),
                                "DtoD(restore_qsa_ring0)",
                            )?;
                        }
                        let mut ip = vsnap.saved_idx_proj[q_idx].ptr;
                        let mut irk = idx_raw_k_ring.ptr;
                        let mut sm = d_metas_base;
                        let mut kk = k_keep_i32;
                        let mut snap_null: CUdeviceptr = 0;
                        let mut arc: [*mut c_void; 5] = [
                            (&mut ip as *mut CUdeviceptr).cast(),
                            (&mut irk as *mut CUdeviceptr).cast(),
                            (&mut sm as *mut CUdeviceptr).cast(),
                            (&mut kk as *mut i32).cast(),
                            (&mut snap_null as *mut CUdeviceptr).cast(),
                        ];
                        self.launch(self.fns.vf_qsa_idx_ring_commit, 1, 1, 128, &mut arc)?;
                    }
                    q_idx += 1;
                }
            }
        }
        Ok(())
    }

    /// Position-independent 40-layer speculative forward verification pass (`b` tokens),
    /// safe for per-bucket CUDA Graph capture (`b in {2, 3, 5, 8, ...}`).
    pub(crate) fn record_verify_forward(&self, b: usize) -> Result<(), String> {
        self.record_verify_forward_range(b, 0, Q4_LAYERS, true, true)
    }

    pub(crate) fn record_verify_forward_range(
        &self,
        b: usize,
        l_start: usize,
        l_end: usize,
        include_embed: bool,
        include_tail: bool,
    ) -> Result<(), String> {
        let _ = self.record_verify_forward_range_with_head(
            b,
            l_start,
            l_end,
            include_embed,
            include_tail,
            None,
        )?;
        Ok(())
    }

    /// Returns `Ok(true)` iff the guided head bypassed dense `lm_head_launch` into `logits_b`
    /// (`non_forced == 0` or `CertHead` masked path), so callers preserve `d_last_logits_x` +
    /// `d_logits_dirty_allow_bitset` with zero threshold drift (`#953`).
    pub(crate) fn record_verify_forward_range_with_head(
        &self,
        b: usize,
        l_start: usize,
        l_end: usize,
        include_embed: bool,
        include_tail: bool,
        guided_row_masks: Option<&[Option<crate::grammar::AllowBitset>]>,
    ) -> Result<bool, String> {
        let pf = self.pf_scratch.as_ref().unwrap();
        pf.x_q8_src.set(0);
        let pf_tok_ids = pf.tok_ids.ptr;
        let pf_hc = pf.hc.ptr;
        let pf_hc_norm = pf.hc_norm.ptr;
        let pf_hc_low = pf.hc_low.ptr;
        let pf_hc_inj = pf.hc_inj.ptr;
        let pf_x = pf.x.ptr;
        let pf_branch = pf.branch.ptr;
        let pf_ple_emb = pf.ple_emb.ptr;
        let pf_ple_key = pf.ple_key.ptr;
        let pf_ple_val = pf.ple_val.ptr;
        let pf_qkv = pf.qkv.ptr;
        let pf_qkv_norm = pf.qkv_norm.ptr;
        let pf_z = pf.z.ptr;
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
        let logits_b = self.d_logits_c4.as_ref().unwrap().ptr;
        let argmax_b = self.verify_snap.as_ref().unwrap().h_preds_pinned.dev_ptr;
        let d_metas_base = self.verify_snap.as_ref().unwrap().d_metas_packed.ptr;
        let b_i32 = b as i32;

        if include_embed {
            self.launch_pf_embed_hc4_rows(pf_tok_ids, pf_hc, b)?;
        }

        // Shape-only dispatch: captured graphs are cached by verify width and parity.
        // Process-constant so a cached graph cannot change its dispatch on replay.
        let wide_cache =
            low_ir::mtp_wide_cache_1116_ir(self.l2_cache_bytes as u64, self.adaptive_q6);
        let fast_b8 = low_ir::mtp_fast_b8_1116_ir(self.use_sh_overlap, wide_cache, b as u64);
        let parallel_idx = fast_b8 && !self.verify_sparse_active;
        let mut pending_join = false;
        let run_hc_b = |hc: &HyperConnGpu, fold: bool, join: bool| -> Result<(), String> {
            let (fuse_q, is_fp8) = match &hc.mix_down {
                DenseWeight::BlockQuant(bq) => (true, bq.fmt == dense_quant::Q4DenseFmt::Fp8),
                _ => (false, false),
            };
            let mut st = pf_hc;
            let mut br = low_ir::q4_vf_select_u64_1366_ir(fold, pf_branch, 0);
            let mut ij = low_ir::q4_vf_select_u64_1366_ir(fold, pf_hc_inj, 0);
            let mut gm = hc.hc_norm.ptr;
            let mut dst = pf_hc_norm;
            let mut zc = self.zero_centered | low_ir::q4_vf_hc_fp8_bit_1366_ir(is_fp8) as i32;
            let mut xqo = low_ir::q4_vf_select_u64_1366_ir(fuse_q, pf_flist_xq, 0);
            let mut xsco = low_ir::q4_vf_select_u64_1366_ir(fuse_q, pf_flist_xsc, 0);
            let mut a_norm: [*mut c_void; 8] = [
                (&mut st as *mut CUdeviceptr).cast(),
                (&mut br as *mut CUdeviceptr).cast(),
                (&mut ij as *mut CUdeviceptr).cast(),
                (&mut gm as *mut CUdeviceptr).cast(),
                (&mut dst as *mut CUdeviceptr).cast(),
                (&mut zc as *mut i32).cast(),
                (&mut xqo as *mut CUdeviceptr).cast(),
                (&mut xsco as *mut CUdeviceptr).cast(),
            ];
            if join {
                debug_assert!(fold);
                let mut sh = pf_sh_out;
                let mut sg = pf_sh_gate;
                let mut args = [std::ptr::null_mut(); 10];
                args[..8].copy_from_slice(&a_norm);
                args[8] = (&mut sh as *mut CUdeviceptr).cast();
                args[9] = (&mut sg as *mut CUdeviceptr).cast();
                self.launch_pdl(self.fns.hc_norm4_join, 4, b as u32, 256, &mut args)?;
            } else {
                self.launch_pdl(self.fns.hc_norm4, 4, b as u32, 256, &mut a_norm)?;
            }
            if let Some(pf_ref) = self.pf_scratch.as_ref() {
                pf_ref
                    .x_q8_src
                    .set(low_ir::q4_vf_select_u64_1366_ir(fuse_q, pf_hc_norm, 0));
                pf_ref.x_quant_fmt.set(low_ir::q4_vf_select_u64_1366_ir(
                    fuse_q,
                    low_ir::q4_vf_hc_quant_fmt_1366_ir(is_fp8),
                    (-1i32) as u32 as u64,
                ) as u32 as i32);
            }
            match (&hc.mix_down, &hc.mix_up) {
                (DenseWeight::Bf16(md_buf), DenseWeight::Bf16(mu_buf)) => {
                    if let Some(inj_w) = &hc.block_inj {
                        self.gemv_small_pair_b8(
                            md_buf.ptr,
                            inj_w.ptr,
                            pf_hc_norm,
                            pf_hc_low,
                            pf_hc_inj,
                            Q4_HC_LOW as i32,
                            4,
                            Q4_HC_D as i32,
                            b_i32,
                            1,
                            0,
                        )?;
                    } else {
                        self.gemv_b8(
                            md_buf.ptr,
                            pf_hc_norm,
                            pf_hc_low,
                            Q4_HC_LOW as i32,
                            Q4_HC_D as i32,
                            b_i32,
                            1,
                        )?;
                    }
                    let mut mu = mu_buf.ptr;
                    let mut hl = pf_hc_low;
                    let mut hn = pf_hc_norm;
                    let mut out = pf_x;
                    let mut bb = b_i32;
                    let mut a_mix: [*mut c_void; 5] = [
                        (&mut mu as *mut CUdeviceptr).cast(),
                        (&mut hl as *mut CUdeviceptr).cast(),
                        (&mut hn as *mut CUdeviceptr).cast(),
                        (&mut out as *mut CUdeviceptr).cast(),
                        (&mut bb as *mut i32).cast(),
                    ];
                    self.launch(
                        self.fns.hc_up_mix4_b8,
                        (Q4_D / 8) as u32,
                        (b as u32).div_ceil(8),
                        256,
                        &mut a_mix,
                    )?;
                }
                (DenseWeight::BlockQuant(md), DenseWeight::BlockQuant(mu)) => {
                    self.run_hc_bq_b(
                        md,
                        mu,
                        hc.block_inj.as_ref(),
                        pf_hc_norm,
                        pf_hc_low,
                        low_ir::q4_vf_select_u64_1366_ir(hc.block_inj.is_some(), pf_hc_inj, 0),
                        pf_x,
                        b_i32,
                    )?;
                }
                _ => return Err("unsupported mixed HyperConnGpu weights in verify".into()),
            }
            if let Some(pf_ref) = self.pf_scratch.as_ref() {
                pf_ref.x_q8_src.set(0);
                pf_ref.x_quant_fmt.set(-1);
            }
            Ok(())
        };

        let vsnap = self.verify_snap.as_ref().unwrap();
        let max_tile_slots = (b * Q4_TOP_K).min(Q4_EXP) as u32;
        let mut gi = (0..l_start)
            .filter(|&i| matches!(self.layers[i].attn, AttnLayerGpu::Gdn { .. }))
            .count();
        let mut qi = (0..l_start)
            .filter(|&i| matches!(self.layers[i].attn, AttnLayerGpu::Qsa { .. }))
            .count();
        let mut df2_aux_forked = false;

        for l in l_start..l_end.min(Q4_LAYERS_1336_SSOT) {
            let fold_here = l > 0 && self.layers[l].ple.is_some();
            if fold_here {
                self.fold_before_ple(pf_hc, pf_branch, 0, 0, 0, pf_hc_inj, 0, b as i32)?;
            }
            if let Some(ple) = &self.layers[l].ple {
                self.gemv_b8(
                    ple.key_proj.ptr,
                    pf_ple_emb,
                    pf_ple_key,
                    Q4_HC_D as i32,
                    Q4_D as i32,
                    b_i32,
                    0,
                )?;
                self.gemv_b8(
                    ple.value_proj.ptr,
                    pf_ple_emb,
                    pf_ple_val,
                    Q4_D as i32,
                    Q4_D as i32,
                    b_i32,
                    0,
                )?;
                {
                    let mut hc = pf_hc;
                    let mut kr = pf_ple_key;
                    let mut vr = pf_ple_val;
                    let mut nk = ple.norm_key.ptr;
                    let mut nq = ple.norm_query.ptr;
                    let mut nc = ple.norm_conv.ptr;
                    let mut cw = ple.conv_w.ptr;
                    let mut ch = ple.conv_hist4.ptr;
                    let mut rbm = vsnap.d_rb_meta.ptr;
                    let mut sm = d_metas_base;
                    let mut bb = b_i32;
                    let mut zc = self.zero_centered;
                    let mut a_ple: [*mut c_void; 12] = [
                        (&mut hc as *mut CUdeviceptr).cast(),
                        (&mut kr as *mut CUdeviceptr).cast(),
                        (&mut vr as *mut CUdeviceptr).cast(),
                        (&mut nk as *mut CUdeviceptr).cast(),
                        (&mut nq as *mut CUdeviceptr).cast(),
                        (&mut nc as *mut CUdeviceptr).cast(),
                        (&mut cw as *mut CUdeviceptr).cast(),
                        (&mut ch as *mut CUdeviceptr).cast(),
                        (&mut rbm as *mut CUdeviceptr).cast(),
                        (&mut sm as *mut CUdeviceptr).cast(),
                        (&mut bb as *mut i32).cast(),
                        (&mut zc as *mut i32).cast(),
                    ];
                    self.launch_pdl(self.fns.vf_ple_gate_conv_batch, 4, 1, 256, &mut a_ple)?;
                }
            }

            run_hc_b(&self.layers[l].attn_hc, l > 0 && !fold_here, pending_join)?;
            pending_join = false;
            if let Some(df2) = &self.dflash2 {
                df2.maybe_record_layer_tap(l, false, pf_hc, pf_hc_norm, pf_x, 0, b)?;
                if df2.maybe_fork_aux_c1(l, false, b)? {
                    df2_aux_forked = true;
                }
            }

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
                    let qkv_save = vsnap.saved_qkv_in[gi].ptr;
                    let a_save = vsnap.saved_a[gi].ptr;
                    let b_save = vsnap.saved_b[gi].ptr;
                    let _ = pf_qkv;
                    let fuse_in_i8 = b > 1
                        && matches!(
                            in_proj_qkv,
                            DenseWeight::Q8 { .. }
                                | DenseWeight::BlockQuant(dense_quant::BlockQuantGpu {
                                    fmt: dense_quant::Q4DenseFmt::Q8
                                        | dense_quant::Q4DenseFmt::Q6
                                        | dense_quant::Q4DenseFmt::Q4,
                                    ..
                                })
                        );
                    self.gemv_small_pair_b8_ext(
                        in_proj_a.ptr,
                        in_proj_b.ptr,
                        pf_x,
                        a_save,
                        b_save,
                        32,
                        32,
                        Q4_D as i32,
                        b_i32,
                        0,
                        0,
                        low_ir::q4_vf_select_u64_1366_ir(fuse_in_i8, pf_flist_xq, 0),
                        low_ir::q4_vf_select_u64_1366_ir(fuse_in_i8, pf_flist_xsc, 0),
                    )?;
                    if fuse_in_i8 {
                        if let Some(pf_ref) = self.pf_scratch.as_ref() {
                            pf_ref.x_q8_src.set(pf_x);
                            pf_ref.x_quant_fmt.set(0);
                        }
                    }
                    match (in_proj_qkv, in_proj_z) {
                        (DenseWeight::BlockQuant(bq_qkv), DenseWeight::BlockQuant(bq_z))
                            if bq_qkv.fmt == bq_z.fmt =>
                        {
                            let (xq_p, xs_p) = if low_ir::q4_vf_bq_non_fp8_batch_1366_ir(
                                b as u64,
                                bq_qkv.fmt == dense_quant::Q4DenseFmt::Fp8,
                            ) {
                                self.ensure_verify_xq_i8(pf_x, Q4_D as i32, b_i32)?
                            } else {
                                (0, 0)
                            };
                            self.gemv_bq_multi4_launch(
                                (bq_qkv, qkv_save, 8192),
                                (bq_z, pf_z, 4096),
                                None,
                                None,
                                pf_x,
                                xq_p,
                                xs_p,
                                Q4_D as i32,
                                b_i32,
                            )?;
                        }
                        _ => {
                            self.gemv_dense_b8(
                                in_proj_qkv,
                                pf_x,
                                qkv_save,
                                8192,
                                Q4_D as i32,
                                b_i32,
                                0,
                            )?;
                            self.gemv_dense_b8(in_proj_z, pf_x, pf_z, 4096, Q4_D as i32, b_i32, 0)?;
                        }
                    }
                    // 2D token-parallel Conv1d+L2Norm + fused pre-commit `gdn_conv0` snapshot + 512-CTA 8-Col GDN Verify!
                    let qkv_norm_save = vsnap.saved_qkv_norm[gi].ptr;
                    let _ = pf_qkv_norm;
                    {
                        let mut qi_ptr = qkv_save;
                        let mut cw = conv_w.ptr;
                        let mut cs = conv_state.ptr;
                        let mut qo = qkv_norm_save;
                        let mut sp_unused = 0i32;
                        let mut bb = b_i32;
                        let mut sm = d_metas_base;
                        let mut csnap = vsnap.gdn_conv0[gi].ptr;
                        let mut ac: [*mut c_void; 8] = [
                            (&mut qi_ptr as *mut CUdeviceptr).cast(),
                            (&mut cw as *mut CUdeviceptr).cast(),
                            (&mut cs as *mut CUdeviceptr).cast(),
                            (&mut qo as *mut CUdeviceptr).cast(),
                            (&mut sp_unused as *mut i32).cast(),
                            (&mut bb as *mut i32).cast(),
                            (&mut sm as *mut CUdeviceptr).cast(),
                            (&mut csnap as *mut CUdeviceptr).cast(),
                        ];
                        self.launch_pdl(self.fns.pf_gdn_conv_norm, 64, 1, 128, &mut ac)?;
                    }
                    {
                        let mut qn = qkv_norm_save;
                        let mut ar = a_save;
                        let mut br = b_save;
                        let mut al = a_log.ptr;
                        let mut db = dt_bias.ptr;
                        let mut ss_in = ssm_state.ptr;
                        let mut ss_out = vsnap.gdn_ssm0[gi].ptr;
                        let mut ro = pf_attn_raw;
                        let mut bb = b_i32;
                        let mut sm = d_metas_base;
                        let mut av: [*mut c_void; 10] = [
                            (&mut qn as *mut CUdeviceptr).cast(),
                            (&mut ar as *mut CUdeviceptr).cast(),
                            (&mut br as *mut CUdeviceptr).cast(),
                            (&mut al as *mut CUdeviceptr).cast(),
                            (&mut db as *mut CUdeviceptr).cast(),
                            (&mut ss_in as *mut CUdeviceptr).cast(),
                            (&mut ss_out as *mut CUdeviceptr).cast(),
                            (&mut ro as *mut CUdeviceptr).cast(),
                            (&mut bb as *mut i32).cast(),
                            (&mut sm as *mut CUdeviceptr).cast(),
                        ];

                        self.launch_pdl(
                            if fast_b8 {
                                self.fns.front_gdn
                            } else {
                                self.fns.gdn_verify_8col
                            },
                            256,
                            1,
                            256,
                            &mut av,
                        )?;
                    }
                    {
                        let mut ro = pf_attn_raw;
                        let mut zi = pf_z;
                        let mut nw = norm_w.ptr;
                        let mut ao = pf_attn_out;
                        let fuse_i8 = b > 1
                            && matches!(
                                out_proj,
                                DenseWeight::Q8 { .. }
                                    | DenseWeight::BlockQuant(dense_quant::BlockQuantGpu {
                                        fmt: dense_quant::Q4DenseFmt::Q8
                                            | dense_quant::Q4DenseFmt::Q6
                                            | dense_quant::Q4DenseFmt::Q4,
                                        ..
                                    })
                            );
                        let mut aob_null: CUdeviceptr = 0;
                        let mut oq = low_ir::q4_vf_select_u64_1366_ir(fuse_i8, pf_flist_xq, 0);
                        let mut osc = low_ir::q4_vf_select_u64_1366_ir(fuse_i8, pf_flist_xsc, 0);
                        let mut qf =
                            low_ir::q4_vf_select_u64_1366_ir(fuse_i8, 0, (-1i32) as u32 as u64)
                                as u32 as i32;
                        let mut an: [*mut c_void; 8] = [
                            (&mut ro as *mut CUdeviceptr).cast(),
                            (&mut zi as *mut CUdeviceptr).cast(),
                            (&mut nw as *mut CUdeviceptr).cast(),
                            (&mut ao as *mut CUdeviceptr).cast(),
                            (&mut aob_null as *mut CUdeviceptr).cast(),
                            (&mut oq as *mut CUdeviceptr).cast(),
                            (&mut osc as *mut CUdeviceptr).cast(),
                            (&mut qf as *mut i32).cast(),
                        ];
                        self.launch_pdl(self.fns.pf_gdn_out_norm, 32, b as u32, 128, &mut an)?;
                        if let Some(pf_ref) = self.pf_scratch.as_ref() {
                            pf_ref.x_q8_src.set(low_ir::q4_vf_select_u64_1366_ir(
                                fuse_i8,
                                pf_attn_out,
                                0,
                            ));
                            pf_ref.x_quant_fmt.set(low_ir::q4_vf_select_u64_1366_ir(
                                fuse_i8,
                                0,
                                (-1i32) as u32 as u64,
                            ) as u32 as i32);
                        }
                    }
                    self.gemv_dense_b8(
                        out_proj,
                        pf_attn_out,
                        pf_branch,
                        Q4_D as i32,
                        4096,
                        b_i32,
                        0,
                    )?;
                    if let Some(pf_ref) = self.pf_scratch.as_ref() {
                        pf_ref.x_q8_src.set(0);
                        pf_ref.x_quant_fmt.set(-1);
                    }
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
                    let idx_save = vsnap.saved_idx_proj[qi].ptr;
                    let mut idx_already_computed = false;
                    match (q_proj, k_proj, v_proj) {
                        (
                            DenseWeight::BlockQuant(bq_q),
                            DenseWeight::BlockQuant(bq_k),
                            DenseWeight::BlockQuant(bq_v),
                        ) if bq_q.fmt == bq_k.fmt && bq_q.fmt == bq_v.fmt => {
                            let t3_idx = match index_qk_proj {
                                Some(DenseWeight::BlockQuant(bq_idx)) if bq_idx.fmt == bq_q.fmt => {
                                    idx_already_computed = true;
                                    Some((bq_idx, idx_save, 640))
                                }
                                _ => None,
                            };
                            let (xq_p, xs_p) = if low_ir::q4_vf_bq_non_fp8_batch_1366_ir(
                                b as u64,
                                bq_q.fmt == dense_quant::Q4DenseFmt::Fp8,
                            ) {
                                self.ensure_verify_xq_i8(pf_x, Q4_D as i32, b_i32)?
                            } else {
                                (0, 0)
                            };
                            self.gemv_bq_multi4_launch(
                                (bq_q, pf_qkv, 8192),
                                (bq_k, pf_k_tmp, 512),
                                Some((bq_v, pf_v_tmp, 512)),
                                t3_idx,
                                pf_x,
                                xq_p,
                                xs_p,
                                Q4_D as i32,
                                b_i32,
                            )?;
                        }
                        _ => {
                            self.gemv_dense_b8(q_proj, pf_x, pf_qkv, 8192, Q4_D as i32, b_i32, 0)?;
                            match (k_proj, v_proj) {
                                (DenseWeight::Bf16(kb), DenseWeight::Bf16(vb)) => {
                                    self.gemv_small_pair_b8(
                                        kb.ptr,
                                        vb.ptr,
                                        pf_x,
                                        pf_k_tmp,
                                        pf_v_tmp,
                                        512,
                                        512,
                                        Q4_D as i32,
                                        b_i32,
                                        0,
                                        0,
                                    )?;
                                }
                                _ => {
                                    self.gemv_dense_b8(
                                        k_proj,
                                        pf_x,
                                        pf_k_tmp,
                                        512,
                                        Q4_D as i32,
                                        b_i32,
                                        0,
                                    )?;
                                    self.gemv_dense_b8(
                                        v_proj,
                                        pf_x,
                                        pf_v_tmp,
                                        512,
                                        Q4_D as i32,
                                        b_i32,
                                        0,
                                    )?;
                                }
                            }
                        }
                    }
                    if let Some(idx_proj) = index_qk_proj {
                        if !idx_already_computed {
                            self.gemv_dense_b8(
                                idx_proj,
                                pf_x,
                                idx_save,
                                640,
                                Q4_D as i32,
                                b_i32,
                                0,
                            )?;
                        }
                    }
                    // 1. Batched Q/K RMSNorm + Partial RoPE + KV Write across all `b` tokens (`1` launch instead of `b`!)
                    {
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
                        let mut sm = d_metas_base;
                        let mut ki8 = self.kv_mode;
                        let mut zc = self.zero_centered;
                        let mut a1: [*mut c_void; 15] = [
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
                        self.launch_pdl(
                            self.fns.qsa_norm_rope_kv_write,
                            18,
                            b as u32,
                            256,
                            &mut a1,
                        )?;
                    }
                    // 2. Batched Position-Independent QSA Sparse Indexer (`4` launches instead of `3 * b` = `24`!)
                    let mut split_idx = false;
                    let mut sel_batch_ptr: CUdeviceptr = 0;
                    if let (Some(_), Some(iqn), Some(ikn)) = (index_qk_proj, idx_q_norm, idx_k_norm)
                    {
                        let max_blocks = (self.max_ctx >> 2) + 16;
                        let score_ctas = (max_blocks.div_ceil(8)).min(256) as u32;
                        let mut ip = idx_save;
                        let mut qnw = iqn.ptr;
                        let mut knw = ikn.ptr;
                        let mut ifr = self.inv_freq32.ptr;
                        let mut irk = idx_raw_k_ring.ptr;
                        let mut sm = d_metas_base;
                        let mut zc = self.zero_centered;
                        let mut iqo = vsnap.d_idx_q_b.ptr;
                        let mut ibk = idx_block_k.ptr;
                        let mut alt_ibk = vsnap.alt_idx_block_k[qi].ptr;
                        let mut ia: [*mut c_void; 10] = [
                            (&mut ip as *mut CUdeviceptr).cast(),
                            (&mut qnw as *mut CUdeviceptr).cast(),
                            (&mut knw as *mut CUdeviceptr).cast(),
                            (&mut ifr as *mut CUdeviceptr).cast(),
                            (&mut irk as *mut CUdeviceptr).cast(),
                            (&mut sm as *mut CUdeviceptr).cast(),
                            (&mut zc as *mut i32).cast(),
                            (&mut iqo as *mut CUdeviceptr).cast(),
                            (&mut ibk as *mut CUdeviceptr).cast(),
                            (&mut alt_ibk as *mut CUdeviceptr).cast(),
                        ];
                        if parallel_idx {
                            self.sh_fork()?;
                            split_idx = true;
                            self.launch_pdl_on_stream(
                                self.sh_stream,
                                self.fns.vf_qsa_idx_prep,
                                5,
                                b as u32,
                                128,
                                &mut ia,
                            )?;
                        } else {
                            self.launch_pdl(self.fns.vf_qsa_idx_prep, 5, b as u32, 128, &mut ia)?;
                        }

                        let mut bb = b_i32;
                        let mut rsnap = vsnap.qsa_idx_ring0[qi].ptr;
                        let mut ca: [*mut c_void; 5] = [
                            (&mut ip as *mut CUdeviceptr).cast(),
                            (&mut irk as *mut CUdeviceptr).cast(),
                            (&mut sm as *mut CUdeviceptr).cast(),
                            (&mut bb as *mut i32).cast(),
                            (&mut rsnap as *mut CUdeviceptr).cast(),
                        ];
                        if split_idx {
                            self.launch_pdl_on_stream(
                                self.sh_stream,
                                self.fns.vf_qsa_idx_ring_commit,
                                1,
                                1,
                                128,
                                &mut ca,
                            )?;
                            self.sh_record_join()?;
                        } else {
                            self.launch_pdl(self.fns.vf_qsa_idx_ring_commit, 1, 1, 128, &mut ca)?;
                        }

                        if self.verify_sparse_active {
                            let mut mstride = max_blocks as i32;
                            let mut isc = vsnap.d_idx_scores_b.ptr;
                            let mut b_tot = b as i32;
                            let mut sa: [*mut c_void; 7] = [
                                (&mut iqo as *mut CUdeviceptr).cast(),
                                (&mut ibk as *mut CUdeviceptr).cast(),
                                (&mut sm as *mut CUdeviceptr).cast(),
                                (&mut mstride as *mut i32).cast(),
                                (&mut isc as *mut CUdeviceptr).cast(),
                                (&mut alt_ibk as *mut CUdeviceptr).cast(),
                                (&mut b_tot as *mut i32).cast(),
                            ];
                            self.launch_pdl(
                                self.fns.vf_qsa_score_blocks,
                                score_ctas,
                                b.div_ceil(8) as u32,
                                256,
                                &mut sa,
                            )?;

                            let mut sp_zero = 0i32;
                            let mut sb = vsnap.d_sel_blocks_b.ptr;
                            let mut ra: [*mut c_void; 5] = [
                                (&mut isc as *mut CUdeviceptr).cast(),
                                (&mut sp_zero as *mut i32).cast(),
                                (&mut mstride as *mut i32).cast(),
                                (&mut sb as *mut CUdeviceptr).cast(),
                                (&mut sm as *mut CUdeviceptr).cast(),
                            ];
                            self.launch_qsa_select_top512(b as u32, max_blocks, &mut ra)?;
                            sel_batch_ptr = vsnap.d_sel_blocks_b.ptr;
                        }
                    }
                    // 3. Batched QSA Split-KV Decode + Reduce across all `b` tokens (`2` launches instead of `2 * b`!)
                    {
                        let mut qo = pf_q_rot;
                        let mut kc = k_cache.ptr;
                        let mut vc = v_cache.ptr;
                        let mut ks = k_scales.as_ref().map(|x| x.ptr).unwrap_or(0);
                        let mut vs = v_scales.as_ref().map(|x| x.ptr).unwrap_or(0);
                        let mut so = vsnap.d_qsa_split_out_b.ptr;
                        let mut sml = vsnap.d_qsa_split_ml_b.ptr;
                        let mut sm = d_metas_base;
                        let mut ki8 = self.qsa_kv_flags();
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
                            (&mut sel_batch_ptr as *mut CUdeviceptr).cast(),
                        ];
                        if low_ir::q4_vf_qsa_sparse_nvfp4_1366_ir(
                            self.verify_sparse_active,
                            self.use_qsa_nvfp4_tc_decode(),
                        ) {
                            self.launch_pdl_3d(
                                self.fns.qsa_attn_decode_nvfp4_tc,
                                2,
                                32,
                                b as u32,
                                128,
                                &mut a2,
                            )?;
                        } else if low_ir::q4_vf_qsa_dense_pair_1366_ir(
                            self.verify_sparse_active,
                            b as u64,
                        ) {
                            self.launch_pdl_3d(
                                if low_ir::q4_vf_qsa_fast_b8_i8_1366_ir(fast_b8, ki8 as u32 as u64)
                                {
                                    self.fns.front_short
                                } else {
                                    self.fns.qsa_attn_verify_dense_2q
                                },
                                2,
                                32,
                                (b / 2) as u32,
                                256,
                                &mut a2[..9],
                            )?;
                        } else {
                            self.launch_pdl_3d(
                                self.fns.qsa_attn_decode,
                                2,
                                32,
                                b as u32,
                                256,
                                &mut a2,
                            )?;
                        }
                        let fuse_o_i8 = b > 1
                            && matches!(
                                o_proj,
                                DenseWeight::Q8 { .. }
                                    | DenseWeight::BlockQuant(dense_quant::BlockQuantGpu {
                                        fmt: dense_quant::Q4DenseFmt::Q8
                                            | dense_quant::Q4DenseFmt::Q6
                                            | dense_quant::Q4DenseFmt::Q4,
                                        ..
                                    })
                            );
                        let mut qg = pf_q_gate;
                        let mut out = pf_attn_out;
                        let mut oq = low_ir::q4_vf_select_u64_1366_ir(fuse_o_i8, pf_flist_xq, 0);
                        let mut osc = low_ir::q4_vf_select_u64_1366_ir(fuse_o_i8, pf_flist_xsc, 0);
                        let mut r_flags = self.qsa_reduce_flags(32);
                        let mut a3: [*mut c_void; 7] = [
                            (&mut so as *mut CUdeviceptr).cast(),
                            (&mut sml as *mut CUdeviceptr).cast(),
                            (&mut qg as *mut CUdeviceptr).cast(),
                            (&mut out as *mut CUdeviceptr).cast(),
                            (&mut oq as *mut CUdeviceptr).cast(),
                            (&mut osc as *mut CUdeviceptr).cast(),
                            (&mut r_flags as *mut i32).cast(),
                        ];
                        self.launch_pdl(
                            self.qsa_reduce_s32_fn(fuse_o_i8),
                            16,
                            b as u32,
                            256,
                            &mut a3,
                        )?;
                        if let Some(pf_ref) = self.pf_scratch.as_ref() {
                            pf_ref.x_q8_src.set(low_ir::q4_vf_select_u64_1366_ir(
                                fuse_o_i8,
                                pf_attn_out,
                                0,
                            ));
                            pf_ref.x_quant_fmt.set(low_ir::q4_vf_select_u64_1366_ir(
                                fuse_o_i8,
                                0,
                                (-1i32) as u32 as u64,
                            ) as u32 as i32);
                        }
                    }
                    self.gemv_dense_b8(
                        o_proj,
                        pf_attn_out,
                        pf_branch,
                        Q4_D as i32,
                        4096,
                        b_i32,
                        0,
                    )?;
                    if let Some(pf_ref) = self.pf_scratch.as_ref() {
                        pf_ref.x_q8_src.set(0);
                        pf_ref.x_quant_fmt.set(-1);
                    }
                    if split_idx {
                        self.sh_wait_join()?;
                    }
                    qi += 1;
                }
            }

            run_hc_b(&self.layers[l].mlp_hc, true, false)?;
            if let Some(df2) = &self.dflash2 {
                df2.maybe_record_layer_tap(l, true, pf_hc, pf_hc_norm, pf_x, 0, b)?;
                if df2.maybe_fork_aux_c1(l, true, b)? {
                    df2_aux_forked = true;
                }
            }
            let layer = &self.layers[l];
            let dual_lut_on = !layer.moe.is_resident()
                && matches!(&layer.moe, MoeWeightsGpu::Nvfp4 { .. })
                && self.dual_lut_active_now_1664(b);
            let layer_top8_ids_ptr = if dual_lut_on {
                self.dual_lut_layer_ids_ptr_1664(l).unwrap_or(pf_top8_ids)
            } else {
                pf_top8_ids
            };
            let sh_overlap_b8 = self.use_sh_overlap
                && b <= 16
                && !self.use_mxf4_moe_decode
                && matches!(&layer.moe, MoeWeightsGpu::Nvfp4 { gate_up, .. } if gate_up.is_vram())
                && matches!(
                    (&layer.shared_gate_proj, &layer.shared_up_proj, &layer.shared_down_proj),
                    (
                        DenseWeight::BlockQuant(gb),
                        DenseWeight::BlockQuant(ub),
                        DenseWeight::BlockQuant(_),
                    ) if gb.fmt == ub.fmt
                );
            let early_shared =
                low_ir::mtp_early_shared_1116_ir(sh_overlap_b8, wide_cache, b as u64);
            let paired =
                low_ir::mtp_paired_1116_ir(sh_overlap_b8, fast_b8, self.adaptive_q6, b as u64);
            // Send the shared projections first. The router reads the same unmodified
            // activation and must not write into the side stream's quantization scratch.
            let launch_route = || -> Result<(), String> {
                self.gemv_small_pair_b8(
                    layer.router_gate.ptr,
                    layer.shared_gate.ptr,
                    pf_x,
                    pf_router_logits,
                    pf_sh_gate,
                    Q4_EXP as i32,
                    1,
                    Q4_D as i32,
                    b_i32,
                    0,
                    0,
                )?;
                {
                    let fuse_r_i8 = !early_shared
                        && b > 1
                        && matches!(
                            &layer.shared_gate_proj,
                            DenseWeight::Q8 { .. }
                                | DenseWeight::BlockQuant(dense_quant::BlockQuantGpu {
                                    fmt: dense_quant::Q4DenseFmt::Q8
                                        | dense_quant::Q4DenseFmt::Q6
                                        | dense_quant::Q4DenseFmt::Q4,
                                    ..
                                })
                        );
                    let mut rl = pf_router_logits;
                    let mut ids = layer_top8_ids_ptr;
                    let mut ws = pf_top8_w;
                    let mut xf = low_ir::q4_vf_select_u64_1366_ir(fuse_r_i8, pf_x, 0);
                    let mut xq = low_ir::q4_vf_select_u64_1366_ir(fuse_r_i8, pf_flist_xq, 0);
                    let mut xs = low_ir::q4_vf_select_u64_1366_ir(fuse_r_i8, pf_flist_xsc, 0);
                    let mut ar: [*mut c_void; 6] = [
                        (&mut rl as *mut CUdeviceptr).cast(),
                        (&mut ids as *mut CUdeviceptr).cast(),
                        (&mut ws as *mut CUdeviceptr).cast(),
                        (&mut xf as *mut CUdeviceptr).cast(),
                        (&mut xq as *mut CUdeviceptr).cast(),
                        (&mut xs as *mut CUdeviceptr).cast(),
                    ];
                    self.launch_pdl(self.fns.pf_moe_router_top8, b as u32, 1, 256, &mut ar)?;
                    if fuse_r_i8 {
                        if let Some(pf_ref) = self.pf_scratch.as_ref() {
                            pf_ref.x_q8_src.set(pf_x);
                            pf_ref.x_quant_fmt.set(0);
                        }
                    }
                    if !dual_lut_on
                        && !layer.moe.is_resident()
                        && matches!(&layer.moe, MoeWeightsGpu::Nvfp4 { .. })
                    {
                        self.prefetch_bevy_router_async(l, pf_top8_ids, b)?;
                    }
                }
                Ok(())
            };
            if !early_shared {
                launch_route()?;
            }
            let mut sh_forked = false;
            match (&layer.shared_gate_proj, &layer.shared_up_proj) {
                (DenseWeight::Bf16(gb), DenseWeight::Bf16(ub)) => {
                    let mut wg = gb.ptr;
                    let mut wu = ub.ptr;
                    let mut x = pf_x;
                    let mut o = pf_sh_mid;
                    let mut rows = Q4_MOE_FF as i32;
                    let mut cols = Q4_D as i32;
                    let mut bb = b_i32;
                    let mut asw: [*mut c_void; 7] = [
                        (&mut wg as *mut CUdeviceptr).cast(),
                        (&mut wu as *mut CUdeviceptr).cast(),
                        (&mut x as *mut CUdeviceptr).cast(),
                        (&mut o as *mut CUdeviceptr).cast(),
                        (&mut rows as *mut i32).cast(),
                        (&mut cols as *mut i32).cast(),
                        (&mut bb as *mut i32).cast(),
                    ];
                    self.launch(
                        self.fns.shared_gate_up_swiglu_b8,
                        Q4_MOE_FF as u32,
                        (b as u32).div_ceil(8),
                        256,
                        &mut asw,
                    )?;
                }
                (DenseWeight::BlockQuant(gb), DenseWeight::BlockQuant(ub)) if gb.fmt == ub.fmt => {
                    let quant_side = paired && gb.fmt != dense_quant::Q4DenseFmt::Fp8;
                    if quant_side {
                        self.sh_fork()?;
                    }
                    let (mut xq, mut xs) = if low_ir::q4_vf_bq_non_fp8_batch_1366_ir(
                        b as u64,
                        gb.fmt == dense_quant::Q4DenseFmt::Fp8,
                    ) {
                        let stream = if quant_side {
                            self.sh_stream
                        } else {
                            self.ctx.compute_stream
                        };
                        self.verify_xq_on(stream, pf_x, Q4_D as i32, b_i32)?
                    } else {
                        (0, 0)
                    };
                    let sh_exec_stream = if sh_overlap_b8 {
                        if !quant_side {
                            self.sh_fork()?;
                        }
                        sh_forked = true;
                        self.sh_stream
                    } else {
                        self.ctx.compute_stream
                    };
                    let mut wgm = gb.main.ptr;
                    let mut wga = gb.aux.as_ref().map_or(0, |buf| buf.ptr);
                    let mut wgs = gb.scales_f16.ptr;
                    let mut wum = ub.main.ptr;
                    let mut wua = ub.aux.as_ref().map_or(0, |buf| buf.ptr);
                    let mut wus = ub.scales_f16.ptr;
                    let mut xf = pf_x;
                    let mut o = pf_sh_mid;
                    let mut rows = Q4_MOE_FF as i32;
                    let mut cols = Q4_D as i32;
                    let mut bb = b_i32;
                    let mut fmt = gb.fmt.as_kernel_fmt().unwrap_or(0);
                    let mut asw: [*mut c_void; 14] = [
                        (&mut wgm as *mut CUdeviceptr).cast(),
                        (&mut wga as *mut CUdeviceptr).cast(),
                        (&mut wgs as *mut CUdeviceptr).cast(),
                        (&mut wum as *mut CUdeviceptr).cast(),
                        (&mut wua as *mut CUdeviceptr).cast(),
                        (&mut wus as *mut CUdeviceptr).cast(),
                        (&mut xf as *mut CUdeviceptr).cast(),
                        (&mut xq as *mut CUdeviceptr).cast(),
                        (&mut xs as *mut CUdeviceptr).cast(),
                        (&mut o as *mut CUdeviceptr).cast(),
                        (&mut rows as *mut i32).cast(),
                        (&mut cols as *mut i32).cast(),
                        (&mut bb as *mut i32).cast(),
                        (&mut fmt as *mut i32).cast(),
                    ];
                    self.launch_pdl_on_stream(
                        sh_exec_stream,
                        self.fns.bq_shared_gate_up_swiglu_b8,
                        (Q4_MOE_FF / 2) as u32,
                        (b as u32).div_ceil(8),
                        256,
                        &mut asw,
                    )?;
                }
                _ => {
                    self.gemv_dense_b8(
                        &layer.shared_gate_proj,
                        pf_x,
                        pf_sh_g,
                        Q4_MOE_FF as i32,
                        Q4_D as i32,
                        b_i32,
                        0,
                    )?;
                    self.gemv_dense_b8(
                        &layer.shared_up_proj,
                        pf_x,
                        pf_sh_u,
                        Q4_MOE_FF as i32,
                        Q4_D as i32,
                        b_i32,
                        0,
                    )?;
                    let mut g = pf_sh_g;
                    let mut u = pf_sh_u;
                    let mut o = pf_sh_mid;
                    let mut ob_null: CUdeviceptr = 0;
                    let mut oq_null: CUdeviceptr = 0;
                    let mut osc_null: CUdeviceptr = 0;
                    let mut qf = -1i32;
                    let mut asw: [*mut c_void; 7] = [
                        (&mut g as *mut CUdeviceptr).cast(),
                        (&mut u as *mut CUdeviceptr).cast(),
                        (&mut o as *mut CUdeviceptr).cast(),
                        (&mut ob_null as *mut CUdeviceptr).cast(),
                        (&mut oq_null as *mut CUdeviceptr).cast(),
                        (&mut osc_null as *mut CUdeviceptr).cast(),
                        (&mut qf as *mut i32).cast(),
                    ];
                    self.launch(self.fns.pf_shared_swiglu, 1, b as u32, 128, &mut asw)?;
                }
            }
            if let Some(pf_ref) = self.pf_scratch.as_ref() {
                pf_ref.x_q8_src.set(0);
            }
            if sh_forked {
                if let DenseWeight::BlockQuant(bq) = &layer.shared_down_proj {
                    let mut wm = bq.main.ptr;
                    let mut wa = bq.aux.as_ref().map_or(0, |buf| buf.ptr);
                    let mut ws = bq.scales_f16.ptr;
                    let mut xf = pf_sh_mid;
                    let mut xq_null: CUdeviceptr = 0;
                    let mut xs_null: CUdeviceptr = 0;
                    let mut yo = pf_sh_out;
                    let mut r = Q4_D as i32;
                    let mut c = Q4_MOE_FF as i32;
                    let mut bb = b_i32;
                    let mut fmt = bq.fmt.as_kernel_fmt().unwrap_or(0);
                    let mut po = 0i32;
                    let mut args: [*mut c_void; 12] = [
                        (&mut wm as *mut CUdeviceptr).cast(),
                        (&mut wa as *mut CUdeviceptr).cast(),
                        (&mut ws as *mut CUdeviceptr).cast(),
                        (&mut xf as *mut CUdeviceptr).cast(),
                        (&mut xq_null as *mut CUdeviceptr).cast(),
                        (&mut xs_null as *mut CUdeviceptr).cast(),
                        (&mut yo as *mut CUdeviceptr).cast(),
                        (&mut r as *mut i32).cast(),
                        (&mut c as *mut i32).cast(),
                        (&mut bb as *mut i32).cast(),
                        (&mut fmt as *mut i32).cast(),
                        (&mut po as *mut i32).cast(),
                    ];
                    let special = low_ir::q4_vf_sh_down_special_1366_ir(
                        fast_b8,
                        paired,
                        bq.fmt == dense_quant::Q4DenseFmt::Fp8,
                    );
                    self.launch_pdl_on_stream(
                        self.sh_stream,
                        if special {
                            self.fns.reuse_shared
                        } else {
                            self.fns.bq_gemv_1r_b8
                        },
                        low_ir::q4_vf_select_u64_1366_ir(
                            special,
                            self.sm_count as u64,
                            (Q4_D as u32).div_ceil(8) as u64,
                        ) as u32,
                        (b as u32).div_ceil(8),
                        256,
                        &mut args,
                    )?;
                    self.sh_record_join()?;
                }
            } else {
                self.gemv_dense_b8(
                    &layer.shared_down_proj,
                    pf_sh_mid,
                    pf_sh_out,
                    Q4_D as i32,
                    Q4_MOE_FF as i32,
                    b_i32,
                    0,
                )?;
            }

            // Active-Expert-Grouped `0-ULP` Verify MoE (`Fp8`, `Nvfp4`, `Flist`, `Bf16`)
            if early_shared {
                launch_route()?;
            }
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
                        let mut pairs = (b * Q4_TOP_K) as i32;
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
                            b as u32,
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
                    let used_dual_lut = if dual_lut_on && !gate_up.is_vram() {
                        self.launch_dual_lut_nvfp4_moe_1664(
                            l,
                            pf_x,
                            layer_top8_ids_ptr,
                            pf_top8_w,
                            pf_moe_mid,
                            pf_sh_out,
                            pf_sh_gate,
                            pf_branch,
                            b,
                            false,
                        )?;
                        true
                    } else {
                        false
                    };
                    let used_bevy = !used_dual_lut
                        && !gate_up.is_vram()
                        && self.run_spilled_nvfp4_moe_bevy(
                            l,
                            pf_x,
                            pf_top8_ids,
                            pf_top8_w,
                            pf_exp_offsets,
                            pf_exp_tok_idx,
                            pf_exp_slot_idx,
                            pf_moe_mid,
                            pf_qkv,
                            pf_moe_down_out,
                            pf_sh_out,
                            pf_sh_gate,
                            pf_branch,
                            b,
                        )?;
                    if used_dual_lut || used_bevy {
                        // Handled via Bevy Per-Expert VRAM cache + bulk PCIe 5.0 H2D DMA (`#703`, `0-ULP`).
                    } else if self.use_mxf4_moe_decode {
                        self.run_nvfp4_moe_mxf4_n8(
                            gate_up.dev_ptr(),
                            gate_up_sc.dev_ptr(),
                            gate_up_sc2.dev_ptr(),
                            down.dev_ptr(),
                            down_sc.dev_ptr(),
                            down_sc2.dev_ptr(),
                            pf_x,
                            pf_top8_ids,
                            pf_top8_w,
                            pf_exp_offsets,
                            pf_exp_tok_idx,
                            pf_exp_slot_idx,
                            pf_moe_mid,
                            pf_qkv,
                            pf_moe_down_out,
                            pf_sh_out,
                            pf_sh_gate,
                            pf_branch,
                            b,
                        )?;
                    } else if b <= low_ir::mtp_direct_moe_max_b_1116_ir(wide_cache) as usize {
                        let split = early_shared && sh_forked;
                        // The 64 entries fit in the existing expert-offset buffer, unused
                        // by this direct path. Only equal expert IDs share a weight load.
                        if paired {
                            let mut ids = pf_top8_ids;
                            let mut table = pf_exp_offsets;
                            let mut live =
                                low_ir::mtp_reuse_plan_live_1116_ir(b as u64, Q4_TOP_K as u64)
                                    as i32;
                            let mut args: [*mut c_void; 3] = [
                                (&mut ids as *mut CUdeviceptr).cast(),
                                (&mut table as *mut CUdeviceptr).cast(),
                                (&mut live as *mut i32).cast(),
                            ];
                            self.launch_pdl(self.fns.reuse_plan, 1, 1, 64, &mut args)?;
                        }
                        {
                            let mut gu = gate_up.dev_ptr();
                            let mut gus = gate_up_sc.dev_ptr();
                            let mut gus2 = gate_up_sc2.dev_ptr();
                            let mut x = pf_x;
                            let mut ids = low_ir::q4_vf_select_u64_1366_ir(
                                paired,
                                pf_exp_offsets,
                                pf_top8_ids,
                            );
                            let mut mid = pf_moe_mid;
                            let mut a1: [*mut c_void; 6] = [
                                (&mut gu as *mut CUdeviceptr).cast(),
                                (&mut gus as *mut CUdeviceptr).cast(),
                                (&mut gus2 as *mut CUdeviceptr).cast(),
                                (&mut x as *mut CUdeviceptr).cast(),
                                (&mut ids as *mut CUdeviceptr).cast(),
                                (&mut mid as *mut CUdeviceptr).cast(),
                            ];
                            let kernel = if paired {
                                self.fns.reuse_pair
                            } else if split {
                                self.fns.moe_up_early
                            } else {
                                self.fns.moe_nvfp4_up_swiglu
                            };
                            self.launch_pdl(
                                kernel,
                                (Q4_MOE_FF / 16) as u32,
                                (b * Q4_TOP_K) as u32,
                                256,
                                &mut a1,
                            )?;
                        }
                        {
                            let mut dn = down.dev_ptr();
                            let mut dns = down_sc.dev_ptr();
                            let mut dns2 = down_sc2.dev_ptr();
                            let mut mid = pf_moe_mid;
                            let mut ids = pf_top8_ids;
                            let mut ws = pf_top8_w;
                            let mut so = pf_sh_out;
                            let mut sg = pf_sh_gate;
                            let mut bo = pf_branch;
                            let mut a2: [*mut c_void; 9] = [
                                (&mut dn as *mut CUdeviceptr).cast(),
                                (&mut dns as *mut CUdeviceptr).cast(),
                                (&mut dns2 as *mut CUdeviceptr).cast(),
                                (&mut mid as *mut CUdeviceptr).cast(),
                                (&mut ids as *mut CUdeviceptr).cast(),
                                (&mut ws as *mut CUdeviceptr).cast(),
                                (&mut so as *mut CUdeviceptr).cast(),
                                (&mut sg as *mut CUdeviceptr).cast(),
                                (&mut bo as *mut CUdeviceptr).cast(),
                            ];
                            if low_ir::q4_vf_sh_wait_before_down_1366_ir(sh_forked, split) {
                                self.sh_wait_join()?;
                            }
                            if paired {
                                let mut parts = pf_moe_down_out;
                                let mut plan = pf_exp_offsets;
                                let mut args = [
                                    a2[0],
                                    a2[1],
                                    a2[3],
                                    (&mut plan as *mut CUdeviceptr).cast(),
                                    (&mut parts as *mut CUdeviceptr).cast(),
                                ];
                                self.launch_pdl(
                                    self.fns.down_fix6occ,
                                    32,
                                    (b * Q4_TOP_K) as u32,
                                    128,
                                    &mut args,
                                )?;
                                // Scatter by original route rank before the deterministic sum.
                                let mut ordered = [args[4], a2[4], a2[5], a2[2], a2[8]];
                                self.launch_pdl(
                                    self.fns.down_ordered,
                                    4,
                                    b as u32,
                                    128,
                                    &mut ordered,
                                )?;
                            } else {
                                self.launch_pdl(
                                    if split {
                                        self.fns.moe_down_only
                                    } else {
                                        self.fns.moe_nvfp4_down_reduce
                                    },
                                    (Q4_D / 16) as u32,
                                    b as u32,
                                    128,
                                    &mut a2,
                                )?;
                            }
                            if split {
                                self.sh_wait_join()?;
                                if low_ir::q4_vf_moe_next_layer_join_1366_ir(
                                    l as u64,
                                    l_end as u64,
                                    l + 1 < l_end && self.layers[l + 1].ple.is_some(),
                                ) {
                                    pending_join = true;
                                } else {
                                    let mut add: [*mut c_void; 3] = [
                                        (&mut so as *mut CUdeviceptr).cast(),
                                        (&mut sg as *mut CUdeviceptr).cast(),
                                        (&mut bo as *mut CUdeviceptr).cast(),
                                    ];
                                    self.launch_pdl(
                                        self.fns.moe_combine,
                                        (Q4_D / 512) as u32,
                                        b as u32,
                                        128,
                                        &mut add,
                                    )?;
                                }
                            }
                        }
                    } else {
                        {
                            let mut ids = pf_top8_ids;
                            let mut eo = pf_exp_offsets;
                            let mut et = pf_exp_tok_idx;
                            let mut es = pf_exp_slot_idx;
                            let mut pairs = (b * Q4_TOP_K) as i32;
                            let mut ags: [*mut c_void; 5] = [
                                (&mut ids as *mut CUdeviceptr).cast(),
                                (&mut eo as *mut CUdeviceptr).cast(),
                                (&mut et as *mut CUdeviceptr).cast(),
                                (&mut es as *mut CUdeviceptr).cast(),
                                (&mut pairs as *mut i32).cast(),
                            ];
                            self.launch_pdl(self.fns.pf_moe_group_sort, 1, 1, 256, &mut ags)?;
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
                                (Q4_D / 32) as u32,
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
                            if sh_forked {
                                self.sh_wait_join()?;
                            }
                            self.launch_pdl(
                                self.fns.vf_moe_reduce8_shared,
                                (Q4_D / 256) as u32,
                                b as u32,
                                256,
                                &mut a3,
                            )?;
                        }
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
                    if let Some(pf_ref) = self.pf_scratch.as_ref() {
                        pf_ref.x_q8_src.set(0);
                    }
                    {
                        let mut ids = pf_top8_ids;
                        let mut eo = pf_exp_offsets;
                        let mut et = pf_exp_tok_idx;
                        let mut es = pf_exp_slot_idx;
                        let mut pairs = (b * Q4_TOP_K) as i32;
                        let mut ags: [*mut c_void; 5] = [
                            (&mut ids as *mut CUdeviceptr).cast(),
                            (&mut eo as *mut CUdeviceptr).cast(),
                            (&mut et as *mut CUdeviceptr).cast(),
                            (&mut es as *mut CUdeviceptr).cast(),
                            (&mut pairs as *mut i32).cast(),
                        ];
                        self.launch_pdl(self.fns.pf_moe_group_sort, 1, 1, 256, &mut ags)?;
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
                        self.launch_pdl(
                            self.fns.pf_flist_quant_act,
                            (Q4_D / 128) as u32,
                            b as u32,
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
                        self.launch_pdl(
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
                        self.launch_pdl(
                            self.fns.pf_flist_quant_act,
                            (Q4_MOE_FF / 128) as u32,
                            (b * Q4_TOP_K) as u32,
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
                        self.launch_pdl(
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
                            b as u32,
                            256,
                            &mut a3,
                        )?;
                    }
                }
                MoeWeightsGpu::Bf16 { gate_up, down } => {
                    for t in 0..b.min(Q4_VERIFY_MAX_B_SSOT) {
                        let mut gu = gate_up.dev_ptr();
                        let mut x = pf_x + (t * Q4_D * 4) as u64;
                        let mut ids = pf_top8_ids + (t * Q4_TOP_K * 4) as u64;
                        let mut mid = pf_moe_mid + (t * Q4_TOP_K * Q4_MOE_FF * 4) as u64;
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
                        let mut ws = pf_top8_w + (t * Q4_TOP_K * 4) as u64;
                        let mut so = pf_sh_out + (t * Q4_D * 4) as u64;
                        let mut sg = pf_sh_gate + (t * 4) as u64;
                        let mut out = pf_branch + (t * Q4_D * 4) as u64;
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

        if !include_tail {
            if df2_aux_forked {
                if let Some(df2) = &self.dflash2 {
                    df2.join_aux_stream()?;
                }
            }
            return Ok(false);
        }
        // Final HC + Certified `NVFP4` Proxy / Weight-Sharing LM Head + Argmax / Sampling -> Mapped Pinned Host (`0` DtoH!)
        run_hc_b(&self.final_hc, true, pending_join)?;
        let finish_aux = |used_cert: bool| -> Result<bool, String> {
            if df2_aux_forked {
                if let Some(df2) = &self.dflash2 {
                    df2.join_aux_stream()?;
                }
            }
            Ok(used_cert)
        };
        if let Some(row_masks) = guided_row_masks {
            let non_forced = row_masks.iter().filter(|m| m.is_some()).count();
            if !low_ir::df2_nonzero_len_1153_ir(non_forced as u64) {
                return finish_aux(true);
            }
            let db = self
                .d_allow_bitset
                .as_ref()
                .ok_or("guided verify missing d_allow_bitset")?;
            let forbid_id = low_ir::q4_vf_select_u64_1366_ir(
                self.forbid_thinking,
                crate::qwen_bpe::QWEN_TOK_THINK_OPEN as u64,
                (-1i32) as u32 as u64,
            ) as u32 as i32;
            // Issue #969: When all non-forced rows in a resident greedy BF16-head verify window
            // (`b <= 8`) have 2..=64 allowed token IDs, evaluate only those exact BF16 rows in 1
            // zero-alloc kernel launch (`0-ULP` FMA order, `finish_aux(true)` for #953 `read_logits`).
            if low_ir::q4_verify_guided_few_allowed_ok_1366_ir(
                self.sampling_temp == 0.0,
                self.certified_rounding,
                self.spilled_layers as u64,
                b as u64,
                self.slot_masks.guided_few_allowed_mode_969 as u64,
            ) {
                if let DenseWeight::Bf16(w_buf) = &self.lm_head {
                    if let Some((mut plan, n_rows)) = build_guided_few_allowed_plan_969(
                        row_masks,
                        b,
                        forbid_id,
                        GUIDED_FEW_ALLOWED_MAX_T_969,
                    ) {
                        let mut w_ptr = w_buf.ptr;
                        let mut x_ptr = pf_x;
                        let mut am_ptr = argmax_b;
                        let mut f_args: [*mut c_void; 4] = [
                            (&mut w_ptr as *mut CUdeviceptr).cast(),
                            (&mut x_ptr as *mut CUdeviceptr).cast(),
                            (&mut am_ptr as *mut CUdeviceptr).cast(),
                            (&mut plan as *mut Q4FewAllowedPlan969).cast(),
                        ];
                        self.launch(
                            self.fns.cert_head_few_allowed_bf16,
                            n_rows as u32,
                            1,
                            256,
                            &mut f_args,
                        )?;
                        return finish_aux(true);
                    }
                }
            }
            // Issue #1019: When all `b` rows (`2 <= b <= 8`, including bonus row) share the exact
            // same wide `AllowBitset` (and `> 1` allowed after `forbid_id`), upload the common
            // bitset ONCE to `d_allow_bitset` and evaluate all `b` rows in one multi-row masked
            // `CertHead` launch (`0 B` extra VRAM, `finish_aux(true)` for `#953` `read_logits`).
            if low_ir::q4_verify_guided_ident_ok_1366_ir(
                self.sampling_temp == 0.0,
                self.certified_rounding,
                self.spilled_layers as u64,
                self.slot_masks.guided_identical_window_mode_1019 as u64,
            ) {
                if let (Some(ch), DenseWeight::Bf16(w_buf)) = (&self.cert_head, &self.lm_head) {
                    if let Some(common_bs) = match_guided_identical_window_mask_1019(
                        row_masks,
                        b,
                        forbid_id,
                        self.slot_masks.guided_identical_window_mode_1019,
                    ) {
                        unsafe {
                            check_cu(
                                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                    db.ptr,
                                    common_bs.as_u32_slice().as_ptr().cast(),
                                    common_bs.byte_len(),
                                    self.ctx.compute_stream,
                                ),
                                "cuMemcpyHtoDAsync(guided_identical_window_bitset_1019)",
                            )?;
                        }
                        ch.enqueue_greedy_masked(
                            &self.ctx,
                            self.ctx.compute_stream,
                            w_buf.ptr,
                            pf_x,
                            b,
                            argmax_b,
                            db.ptr,
                            forbid_id,
                        )?;
                        return finish_aux(true);
                    }
                }
            }
            if guided_verify_uses_cert_head_953(
                non_forced,
                self.certified_rounding,
                self.cert_head.is_some(),
                matches!(self.lm_head, DenseWeight::Bf16(_)),
            ) {
                if let (Some(ch), DenseWeight::Bf16(w_buf)) = (&self.cert_head, &self.lm_head) {
                    for (j, m_opt) in row_masks
                        .iter()
                        .enumerate()
                        .take(b.min(Q4_VERIFY_MAX_B_SSOT))
                    {
                        if let Some(bs) = m_opt {
                            unsafe {
                                check_cu(
                                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                        db.ptr,
                                        bs.as_u32_slice().as_ptr().cast(),
                                        bs.byte_len(),
                                        self.ctx.compute_stream,
                                    ),
                                    "cuMemcpyHtoDAsync(guided_row_bitset)",
                                )?;
                            }
                            ch.enqueue_greedy_masked(
                                &self.ctx,
                                self.ctx.compute_stream,
                                w_buf.ptr,
                                pf_x + (j * Q4_D * 4) as u64,
                                1,
                                argmax_b + (j * 4) as u64,
                                db.ptr,
                                forbid_id,
                            )?;
                        }
                    }
                    return finish_aux(true);
                }
            }
            self.lm_head_launch(pf_x, logits_b, b_i32)?;
            for (j, m_opt) in row_masks
                .iter()
                .enumerate()
                .take(b.min(Q4_VERIFY_MAX_B_SSOT))
            {
                if let Some(bs) = m_opt {
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                db.ptr,
                                bs.as_u32_slice().as_ptr().cast(),
                                bs.byte_len(),
                                self.ctx.compute_stream,
                            ),
                            "cuMemcpyHtoDAsync(guided_row_bitset_dense)",
                        )?;
                    }
                    let mut row_lg = logits_b + (j * Q4_VOCAB * 4) as u64;
                    let mut aw = db.ptr;
                    let mut m_args: [*mut c_void; 2] = [
                        (&mut row_lg as *mut CUdeviceptr).cast(),
                        (&mut aw as *mut CUdeviceptr).cast(),
                    ];
                    self.launch(
                        self.fns.mask_logits_allow_bitset,
                        (Q4_VOCAB / 256) as u32,
                        1,
                        256,
                        &mut m_args,
                    )?;
                    if self.forbid_thinking {
                        let neg_inf_src = unsafe { self.h_step_meta.host_ptr.add(8).cast() };
                        let dst =
                            row_lg + (crate::qwen_bpe::QWEN_TOK_THINK_OPEN as usize * 4) as u64;
                        unsafe {
                            check_cu(
                                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                    dst,
                                    neg_inf_src,
                                    4,
                                    self.ctx.compute_stream,
                                ),
                                "cuMemcpyHtoDAsync(guided_forbid_think)",
                            )?;
                        }
                    }
                    let mut out_j = argmax_b + (j * 4) as u64;
                    let mut a_args: [*mut c_void; 2] = [
                        (&mut row_lg as *mut CUdeviceptr).cast(),
                        (&mut out_j as *mut CUdeviceptr).cast(),
                    ];
                    self.launch(self.fns.argmax_vocab, 1, 1, 256, &mut a_args)?;
                }
            }
            return finish_aux(false);
        }
        if !self.allow_bitset_active && self.sampling_temp > 0.0 {
            self.enqueue_sample_rows(pf_x, logits_b, pf_tok_ids + 4, b, false)?;
            return finish_aux(true);
        }
        if !self.allow_bitset_active && !self.certified_rounding {
            if let (Some(ch), DenseWeight::Bf16(w_buf)) = (&self.cert_head, &self.lm_head) {
                let forbid_id = low_ir::q4_vf_select_u64_1366_ir(
                    self.forbid_thinking,
                    crate::qwen_bpe::QWEN_TOK_THINK_OPEN as u64,
                    u32::MAX as u64,
                ) as u32 as i32;
                ch.enqueue_greedy(
                    &self.ctx,
                    self.ctx.compute_stream,
                    w_buf.ptr,
                    pf_x,
                    b,
                    argmax_b,
                    forbid_id,
                )?;
                return finish_aux(true);
            }
        }
        self.lm_head_launch(pf_x, logits_b, b_i32)?;
        self.mask_think_open_if_forbidden(logits_b, b)?;
        let mut lg = logits_b;
        let mut out = argmax_b;
        let mut a: [*mut c_void; 2] = [
            (&mut lg as *mut CUdeviceptr).cast(),
            (&mut out as *mut CUdeviceptr).cast(),
        ];
        self.launch(self.fns.argmax_vocab, 1, b as u32, 256, &mut a)?;
        finish_aux(false)
    }

    /// Hybrid `Qwen4DFlash2Drafter` (with `CurveK` `#496` / `AdaptiveProseGate` `#495`) +
    /// `Qwen4MtpDrafter` + `SuffixDrafter` speculative decode step (`0-ULP == --spec 0` Solo).
    /// Returns `(emitted_tokens, drafted, accepted, used_suffix)`.
    pub fn spec_decode_step(
        &mut self,
        history: &[u32],
        cur_tok: u32,
        max_k: usize,
    ) -> Result<(Vec<u32>, usize, usize, bool), String> {
        self.ctx.bind_current()?;
        self.has_decode_tokens = true;
        // Order solo reads after asynchronous batched GDN and PLE writes.
        self.wait_pending_gdn_commit()?;
        let cap = max_k.min(Q4_VERIFY_MAX_B - 1);
        if !low_ir::df2_nonzero_len_1153_ir(cap as u64) {
            let t = self.forward_token(cur_tok, true)?;
            return Ok((vec![t], 0, 0, false));
        }

        self.spec_windows += 1;

        // 0. Adaptive Copy-Paste (Suffix) Fast-Path (`#788`, `#841`):
        //    Skips GPU drafting (`~0.005 ms` vs `~0.68 ms`) and bursts up to `B = 16` (`15` drafts)
        //    on verified verbatim spans (code_edit / multiturn_refactor / rag_extract), while
        //    gating via `min_match >= 8`, divergence truncation, and reject cooldown so novel
        //    prose/chat stay neutral at `0-ULP`.
        let greedy =
            self.sampling_temp == 0.0 && !self.allow_bitset_active && self.active_slot == 0;
        let adaptive_greedy = greedy && self.dflash2.as_ref().is_some_and(|df| !df.fixed_k);

        let suffix_burst_on = self.hot_env.suffix_burst_enabled;
        let exact_copy = if suffix_burst_on && self.dflash2.is_some() {
            if low_ir::df2_nonzero_len_1153_ir(self.suffix_copy_cooldown as u64) {
                self.suffix_copy_cooldown -= 1;
                self.suffix_cursors.clear_slot(0);
                Vec::new()
            } else {
                let min_m =
                    low_ir::q4_suffix_min_match_1366_ir(self.suffix_copy_streak as u64) as usize;
                let max_burst = effective_suffix_burst_cap_774(cap, self.max_ctx, self.pos);
                let (match_len, burst) = copy_adaptive_burst_912(
                    &mut self.suffix_cursors,
                    0,
                    history,
                    cur_tok,
                    min_m,
                    max_burst,
                );
                // Preserve long-range verbatim copies and successful cursor runs.
                let distance = self
                    .suffix_cursors
                    .get(0)
                    .and_then(|c| c.anchored_n.checked_sub(c.src_pos))
                    .unwrap_or(usize::MAX);
                let (df2_suf_wins, df2_suf_ema_milli) =
                    self.dflash2.as_ref().map_or((0u64, 0u64), |d| {
                        let em = low_ir::q4_vf_select_u64_1366_ir(
                            d.gate.ema_acc.is_finite() && d.gate.ema_acc > 0.0,
                            (d.gate.ema_acc.max(0.0) * 1000.0).floor() as u64,
                            0,
                        );
                        (d.gate.windows, em)
                    });
                if crate::generated_low_ir::dflash2_decline_suffix_ir(
                    adaptive_greedy && self.dflash2.as_ref().is_some_and(|d| d.gate.ema_acc >= 3.1),
                    match_len as u64,
                    burst.len() as u64,
                    self.suffix_copy_streak as u64,
                    distance as u64,
                ) || crate::generated_low_ir::q4_df2_ultra_high_ema_decline_suffix_1663_ir(
                    self.ultra_high_ema_decline_suffix_1663 && adaptive_greedy,
                    df2_suf_wins,
                    df2_suf_ema_milli,
                    match_len as u64,
                    self.suffix_copy_streak as u64,
                ) {
                    self.suffix_cursors.clear_slot(0);
                    Vec::new()
                } else if low_ir::q4_suffix_streak_good_1366_ir(burst.len() as u64) {
                    burst
                } else {
                    Vec::new()
                }
            }
        } else {
            let mut copy = select_exact_copy_draft(
                history,
                cur_tok,
                self.pos,
                cap,
                self.dflash2.is_some(),
                self.mtp.as_ref().map(|m| m.ema_acc),
            );
            // Issue #1297: greedy Repeat / Periodic-Cycle / Constant-Step / Periodic-Step fallback
            // when exact copy misses (strictly bypassed on sampling / grammar / cooldown).
            if !low_ir::df2_nonzero_len_1153_ir(copy.len() as u64)
                && !low_ir::df2_nonzero_len_1153_ir(self.suffix_copy_cooldown as u64)
                && crate::pattern_extrap::pattern_extrap_env_enabled()
            {
                let rem_ctx = self.max_ctx.saturating_sub(self.pos);
                if let Some(prop) = crate::pattern_extrap::extrapolate_pattern_tokens(
                    history,
                    &[cur_tok],
                    cap,
                    Q4_VOCAB,
                    true,
                    false,
                    rem_ctx,
                ) {
                    if low_ir::q4_suffix_burst_valid_1366_ir(prop.tokens.len() as u64, cap as u64) {
                        copy = prop.tokens;
                    }
                }
            }
            copy
        };
        if low_ir::df2_nonzero_len_1153_ir(exact_copy.len() as u64) {
            let d = exact_copy.len();
            let (emitted, acc) = {
                let _nvtx = crate::nvtx_range!("Qwen4::Spec::Verify_Copy_B{}", 1 + d);
                self.verify_spec_tokens(cur_tok, &exact_copy)?
            };
            if low_ir::q4_suffix_streak_good_1366_ir(acc as u64) {
                self.suffix_copy_streak = self.suffix_copy_streak.saturating_add(1).min(8);
            } else if low_ir::q4_suffix_streak_reset_1366_ir(acc as u64) {
                self.suffix_copy_streak = 0;
                self.suffix_copy_cooldown = 4;
                self.suffix_cursors.clear_slot(0);
            } else {
                self.suffix_copy_streak = 0;
                if low_ir::q4_verify_tree_incomplete_1366_ir(acc as u64, d as u64) {
                    self.suffix_cursors.clear_slot(0);
                }
            }
            if let Some(mtp) = &mut self.mtp {
                mtp.ema_acc = 0.85 * mtp.ema_acc + 0.15 * (acc as f32);
            }
            return Ok((emitted, d, acc, true));
        }

        // Keep the existing exact-copy fast path ahead of timed drafting.
        if self.linear_dmtp_mode_1663 == 0
            && adaptive_greedy
            && self.adaptive_q6
            && self.weaver_tree_enabled
            && self.tree_spec_enabled
            && self.tree_spec_tau.is_none()
            && !self.pctree.enabled
            && self.taps_budget_max.is_none()
            && self.mtp.is_some()
            && low_ir::q4_mtp_ctx_admit_1366_ir(self.pos as u64, 8, self.max_ctx as u64)
            && self.ctx.api.cuEventElapsedTime.is_some()
        {
            let mut ctrl = self
                .online_spec
                .take()
                .unwrap_or_else(|| OnlineSpec::new(self.ctx.clone()));
            let cfg = ctrl.feed.choose();
            ctrl.mark(0)?;
            let (_, _, a, c) = self.draft_dflash2_with_step0(cur_tok, cfg.k.min(cap))?;
            let d = self.dflash2.as_ref().unwrap().last_raw_marginals.clone();
            let side = a.into_iter().chain(c).collect::<Vec<_>>();
            let Some(&(_, p)) = d.first() else {
                return Err("missing DFlash2 candidate".to_string());
            };

            let call = p < cfg.mt;
            if call {
                ctrl.mark(1)?;
            }
            let mut pm = [0.; 7];
            let m = if call {
                let p_milli = low_ir::q4_vf_select_u64_1366_ir(
                    p.is_finite() && p > 0.0,
                    (p.max(0.0) * 1000.0).floor() as u64,
                    0,
                );
                let depth = low_ir::q4_mtp_draft_depth_from_prob_1366_ir(p_milli) as usize;
                self.draft_mtp_with_scores(cur_tok, depth.min(cap), Some(&mut pm), cfg.mc)?
            } else {
                Vec::new()
            };
            if call {
                ctrl.mark(2)?;
            }
            let mp = m.into_iter().zip(pm).collect::<Vec<_>>();
            let chains = [d, side, mp];
            let (tokens, parents, depth, lens) = select_tree(
                cur_tok,
                &chains,
                [cfg.dc, cfg.ac, cfg.mc],
                cap,
                cfg.width.min(cap + 1),
            );
            let n = tokens.len() - 1;
            let main = depth[n];
            let branch = n > main;
            let (em, acc) = if !low_ir::df2_nonzero_len_1153_ir(n as u64) {
                (vec![self.forward_token(cur_tok, true)?], 0)
            } else if !branch {
                self.verify_spec_tokens(cur_tok, &tokens[1..])?
            } else {
                let tree = crate::blocks::gdn_qsa_moe::WeaverTreePlan::pack_plan(
                    tokens,
                    parents,
                    depth,
                    n - main,
                )
                .ok_or_else(|| "unsupported route tree".to_owned())?;
                self.mtp_tree_fires += 1;
                let (e, h, rescued, _) = self.verify_weaver_tree_tokens(&tree)?;
                if rescued {
                    self.mtp_tree_rescues += 1;
                }
                (e, h)
            };
            ctrl.mark(3)?;
            let h = [0, 1, 2].map(|j| {
                chains[j]
                    .iter()
                    .take(lens[j])
                    .zip(&em)
                    .take_while(|((id, _), s)| id == *s)
                    .count()
            });
            debug_assert_eq!(h.into_iter().max().unwrap(), acc);
            let unique = route_unique(&chains, lens);
            let us = ctrl.elapsed(0, 3)?;
            let mt = if call { ctrl.elapsed(1, 2)? } else { 0. };
            ctrl.feed.update(n, h, unique, call, lens[1] > 0, us, mt);
            self.online_spec = Some(ctrl);
            return Ok((em, n, acc, false));
        }

        // 1. Native Qwen4 DFlash2 8-token block-diffusion drafter:
        //    Evaluates all 8 block positions in parallel and truncates dynamically per window via calibrated
        //    step/cumulative softmax confidence (`step_tau` / `tau`, falling back to Solo when `d_df2 == 0`!).
        if self.dflash2.is_some() {
            let slot = self.active_slot;
            let eff_spilled_spec = low_ir::q4_eff_spilled_layers_for_spec_1664_ir(
                self.spilled_layers as u64,
                self.is_dual_lut_capable_1664(),
            );
            let k_rec = if let Some(df2) = &mut self.dflash2 {
                let ema_milli = low_ir::q4_vf_select_u64_1366_ir(
                    df2.gate.ema_acc.is_finite() && df2.gate.ema_acc > 0.0,
                    (df2.gate.ema_acc.max(0.0) * 1000.0).floor() as u64,
                    0,
                );
                match low_ir::q4_spec_df2_k_mode_1366_ir(
                    df2.fixed_k,
                    eff_spilled_spec,
                    df2.gate.windows,
                    self.sampling_temp > 0.0,
                    ema_milli,
                ) {
                    1 => df2.gate.recommend_k(cap.min(3)),
                    2 => cap.min(3),
                    3 => cap.min(4),
                    _ => cap.min(7),
                }
            } else {
                cap.min(7)
            };
            if !low_ir::df2_nonzero_len_1153_ir(k_rec as u64) {
                let was_warm_solo = eff_spilled_spec > 0
                    || self.active_slot != 0
                    || self.graph_capture_failed
                    || self.decode_graph_logits[self.ssm_parity as usize].is_some();
                let t_step = Instant::now();
                let t = self.forward_token(cur_tok, true)?;
                if was_warm_solo {
                    let step_ms = t_step.elapsed().as_secs_f64() * 1000.0;
                    if let Some(df2) = &mut self.dflash2 {
                        df2.curvek.cost.observe_step_ms(1, 0, step_ms);
                    }
                }
                return Ok((vec![t], 0, 0, false));
            }
            let t_step = Instant::now();
            let (df2_wins, df2_ema) = self
                .dflash2
                .as_ref()
                .map_or((0u64, 0.0f32), |d| (d.gate.windows, d.gate.ema_acc));
            let df2_ema_milli_admit = low_ir::q4_vf_select_u64_1366_ir(
                df2_ema.is_finite() && df2_ema > 0.0,
                (df2_ema.max(0.0) * 1000.0).floor() as u64,
                0,
            );
            if low_ir::q4_linear_dmtp_admit_1663_ir(
                self.linear_dmtp_mode_1663 as u64,
                self.mtp.is_some(),
                true,
                greedy,
                self.pos as u64,
                k_rec as u64,
                df2_wins,
                df2_ema_milli_admit,
            ) {
                if let Some(mut dmtp_drafts) =
                    self.draft_linear_dmtp_1663(cur_tok, k_rec, self.linear_dmtp_mode_1663)?
                {
                    self.mtp_tree_fires += 1;
                    if low_ir::q4_verify_adaptive_cap_ok_1366_ir(adaptive_greedy, cap as u64) {
                        let raw = &self.dflash2.as_ref().unwrap().last_raw_marginals;
                        adjust_json_draft(cur_tok, history, &mut dmtp_drafts, raw);
                    }
                    if low_ir::df2_nonzero_len_1153_ir(dmtp_drafts.len() as u64) {
                        let d_tot = dmtp_drafts.len().min(cap);
                        let b_ver = (1 + d_tot).min(Q4_VERIFY_MAX_B);
                        let was_warm = self.spilled_layers > 0
                            || self.graph_capture_failed
                            || self
                                .verify_snap
                                .as_ref()
                                .and_then(|vs| {
                                    vs.verify_graphs[self.ssm_parity as usize]
                                        .get(b_ver)
                                        .and_then(|g| g.as_ref())
                                })
                                .is_some();
                        let (emitted, acc) = {
                            let _nvtx =
                                crate::nvtx_range!("Qwen4::Spec::Verify_LinearDmtp_B{}", b_ver);
                            self.verify_spec_tokens(cur_tok, &dmtp_drafts[..d_tot])?
                        };
                        if acc > 0 {
                            self.mtp_tree_rescues += 1;
                        }
                        if let Some(mtp) = &mut self.mtp {
                            mtp.ema_acc = 0.85 * mtp.ema_acc + 0.15 * (acc as f32);
                        }
                        let step_ms = (low_ir::q4_vf_select_u64_1366_ir(was_warm, 1, 0) as f64)
                            * (t_step.elapsed().as_secs_f64() * 1000.0);
                        if let Some(df2) = &mut self.dflash2 {
                            df2.gate.observe(d_tot, acc);
                            df2.curvek
                                .observe_batch_step(&[(slot, d_tot, acc)], d_tot, step_ms);
                        }
                        return Ok((emitted, d_tot, acc, false));
                    }
                }
            }
            let tree_elig = self.linear_dmtp_mode_1663 == 0
                && self.tree_spec_enabled
                && self.sampling_temp == 0.0
                && !self.allow_bitset_active
                && self.active_slot == 0
                && (self.tree_spec_tau.is_some() || !(df2_wins >= 4 && df2_ema >= 3.10));
            let pipe_mtp = false;
            // Issue #898: When `--engram-ssd` is active, launch async NVMe prefetch of the 16
            // anchor (`t = 0`) PLE rows for `(cur_tok, ple_prev1, ple_prev2)` BEFORE GPU `DFlash2`
            // drafting so anchor I/O overlaps with the `~0.68 ms` draft forward!
            if let Some(ple) = self.layers[1].ple.as_ref() {
                if let Some(ssd) = ple.ssd_store.as_ref() {
                    let s0 = cur_tok as i64;
                    let s1 = self.ple_prev1;
                    let s2 = self.ple_prev2;
                    let m = ple.multipliers;
                    let mut anchor_reqs = [(0usize, 0usize); 16];
                    for (h, slot_req) in anchor_reqs.iter_mut().enumerate() {
                        let mixed = if low_ir::q4_verify_anchor_primary_1366_ir(h as u64) {
                            s0.wrapping_mul(m[0]) ^ s1.wrapping_mul(m[1])
                        } else {
                            s0.wrapping_mul(m[0]) ^ s1.wrapping_mul(m[1]) ^ s2.wrapping_mul(m[2])
                        };
                        let gid = mixed.rem_euclid(ple.head_sizes[h]) + ple.head_offsets[h];
                        *slot_req = (
                            (gid / Q4_PLE_SHARD_ROWS) as usize,
                            (gid % Q4_PLE_SHARD_ROWS) as usize,
                        );
                    }
                    let _ = ssd.begin_anchor_prefetch(&anchor_reqs);
                }
            }
            let ((df2_drafts, raw_step0, alt_step0, alt_step1), mut mtp_drafts) = if pipe_mtp {
                self.mtp_tree_fires += 1;
                self.draft_dflash2_and_mtp_pipelined(cur_tok, k_rec, cap.min(2))?
            } else {
                let _nvtx = crate::nvtx_range!("Qwen4::Spec::DFlash2_Draft");
                (self.draft_dflash2_with_step0(cur_tok, k_rec)?, Vec::new())
            };
            let mut df2_drafts = df2_drafts;
            if low_ir::q4_verify_adaptive_cap_ok_1366_ir(adaptive_greedy, cap as u64) {
                let raw = &self.dflash2.as_ref().unwrap().last_raw_marginals;
                adjust_json_draft(cur_tok, history, &mut df2_drafts, raw);
            }
            let d_df2 = df2_drafts.len();
            let p_d1 = raw_step0.map_or(0.0, |(_, cf)| cf);
            let tree_tau = if self.pctree.enabled {
                self.tree_spec_tau
                    .unwrap_or_else(|| self.pctree.branch_tau())
            } else {
                self.tree_spec_tau.unwrap_or(0.55f32)
            };
            let alt0_strong = self.pctree.enabled && alt_step0.is_some_and(|(_, cf)| cf >= 0.26);
            let can_tree = tree_elig && (p_d1 < tree_tau || alt0_strong);
            // A shifted runner-up chain is an alternative source, like a suffix.
            // Keep it out of the controller's primary-chain acceptance statistics.
            if adaptive_greedy && can_tree && d_df2 == 0 && cap >= 2 {
                if let (Some((alt, p)), Some((next, _)), Some(df)) =
                    (alt_step0, alt_step1, self.dflash2.as_ref())
                {
                    let raw = &df.last_raw_marginals;
                    if p >= 0.30
                        && raw.len() >= 3
                        && raw[0].0 != alt
                        && raw[1].0 == alt
                        && raw[2].0 == next
                    {
                        let count = cap.min(3).min(raw.len() - 1);
                        let proposal: Vec<u32> = raw[1..=count].iter().map(|p| p.0).collect();
                        let (tokens, accepted) = self.verify_spec_tokens(cur_tok, &proposal)?;
                        return Ok((tokens, count, accepted, false));
                    }
                }
            }

            // Fire teacher-forced MTP ONLY when DFlash2 step-0 confidence is ultra-low (`d_df2 == 0`
            // or `p_d1 < 0.22`); on `0.22 <= p_d1 < tree_tau` windows, graft DFlash2's FREE `0.000 ms`
            // `alt_step0` / `alt_step1` runner-ups + context suffix continuations (`#529`, `#532`).
            if can_tree
                && self.mtp.is_some()
                && (!low_ir::df2_nonzero_len_1153_ir(d_df2 as u64) || p_d1 < 0.22)
                && low_ir::q4_vf_bq_non_fp8_batch_1366_ir(cap as u64, false)
            {
                self.mtp_tree_fires += 1;
                let k_mtp = low_ir::q4_vf_select_u64_1366_ir(
                    !low_ir::df2_nonzero_len_1153_ir(d_df2 as u64),
                    cap.min(2) as u64,
                    1,
                ) as usize;
                mtp_drafts = {
                    let _nvtx = crate::nvtx_range!("Qwen4::Spec::MTP_TreeBranch");
                    self.draft_mtp(cur_tok, k_mtp)?
                };
            }

            if can_tree {
                // Keep verify batch `b <= 6` on low/mid-EMA windows so all 40 MoE layers stay on the
                // 2-launch direct PDL NVFP4 GEMV path (`b <= 6` vs 4-launch grouped MoE at `b >= 7`)!
                let df2_ema_milli = low_ir::q4_vf_select_u64_1366_ir(
                    df2_ema.is_finite() && df2_ema > 0.0,
                    (df2_ema.max(0.0) * 1000.0).floor() as u64,
                    0,
                );
                let default_tree_b =
                    low_ir::q4_spec_tree_max_b_1366_ir(df2_ema_milli, cap as u64) as usize;
                let tree_max_b = if self.pctree.enabled {
                    self.pctree
                        .max_b_override
                        .unwrap_or(default_tree_b)
                        .min(cap + 1)
                } else {
                    default_tree_b
                };

                // `#532` / `#533` / `#804` Weaver Rollback-Free Multi-Branch Tree + TAPS / PCTree:
                if self.weaver_tree_enabled {
                    let built_plan = if self.pctree.enabled {
                        let t_pc = std::time::Instant::now();
                        let raw_m: Vec<(u32, f32)> = self
                            .dflash2
                            .as_ref()
                            .map(|d| d.last_raw_marginals.clone())
                            .unwrap_or_default();
                        let plan = crate::blocks::gdn_qsa_moe::WeaverTreePlan::build_pctree(
                            cur_tok,
                            &raw_m,
                            alt_step0,
                            alt_step1,
                            &mtp_drafts,
                            history,
                            tree_max_b,
                            cap,
                            tree_tau,
                            self.pctree.max_depth as usize,
                        );
                        self.pctree.build_us_sum += t_pc.elapsed().as_secs_f64() * 1e6;
                        if plan.is_none() {
                            self.pctree.fallback_windows += 1;
                        }
                        plan
                    } else if let Some(taps_max_b) = self.taps_budget_max {
                        let cost = self
                            .dflash2
                            .as_ref()
                            .map(|d| d.curvek.cost.clone())
                            .unwrap_or_else(|| {
                                crate::spec_curvek::CurveKCostModel::qwen4_dflash2(
                                    eff_spilled_spec > 0,
                                )
                            });
                        crate::blocks::gdn_qsa_moe::WeaverTreePlan::build_taps_pruned(
                            cur_tok,
                            &df2_drafts,
                            p_d1,
                            alt_step0,
                            alt_step1,
                            &mtp_drafts,
                            history,
                            &cost,
                            taps_max_b.min(cap + 1),
                            cap,
                        )
                        .map(|(p, _bk)| p)
                    } else {
                        crate::blocks::gdn_qsa_moe::WeaverTreePlan::build_rollback_free(
                            cur_tok,
                            &df2_drafts,
                            p_d1,
                            alt_step0,
                            alt_step1,
                            &mtp_drafts,
                            history,
                            tree_max_b,
                            cap,
                        )
                    };
                    if let Some(plan) = built_plan {
                        let b_ver = plan.tokens.len();
                        let d_tot = b_ver - 1;
                        let was_warm = self.spilled_layers > 0
                            || self.graph_capture_failed
                            || self
                                .verify_snap
                                .as_ref()
                                .and_then(|vs| {
                                    vs.verify_graphs[self.ssm_parity as usize]
                                        .get(b_ver)
                                        .and_then(|g| g.as_ref())
                                })
                                .is_some();
                        if !low_ir::df2_nonzero_len_1153_ir(mtp_drafts.len() as u64) {
                            self.mtp_tree_fires += 1;
                        }
                        let (emitted, acc, rescued_alt, _rb_free) = {
                            let _nvtx = crate::nvtx_range!("Qwen4::Spec::Weaver_Tree_B{}", b_ver);
                            self.verify_weaver_tree_tokens(&plan)?
                        };
                        if self.pctree.enabled {
                            self.pctree.windows += 1;
                            self.pctree.tree_drafted += d_tot;
                            self.pctree.tree_accepted += acc;
                        }
                        if rescued_alt {
                            self.mtp_tree_rescues += 1;
                        }
                        let step_ms = (low_ir::q4_vf_select_u64_1366_ir(was_warm, 1, 0) as f64)
                            * (t_step.elapsed().as_secs_f64() * 1000.0);
                        if let Some(df2) = &mut self.dflash2 {
                            let acc_df2 = low_ir::q4_vf_select_u64_1366_ir(
                                rescued_alt,
                                0,
                                acc.min(d_df2) as u64,
                            ) as usize;
                            df2.gate.observe(d_df2, acc_df2);
                            df2.curvek.observe_batch_step(
                                &[(slot, d_df2, acc_df2)],
                                d_df2,
                                step_ms,
                            );
                        }
                        return Ok((emitted, d_tot, acc, false));
                    }
                }

                if low_ir::df2_nonzero_len_1153_ir(mtp_drafts.len() as u64) {
                    if !low_ir::df2_nonzero_len_1153_ir(d_df2 as u64) {
                        let mtp_cap = mtp_drafts.len().min(tree_max_b.saturating_sub(1)).min(cap);
                        let mtp_sub = &mtp_drafts[..mtp_cap];
                        let (tree_drafts, sp_par, sp_m) = match raw_step0 {
                            Some((raw_d1, cf0))
                                if cf0 >= 0.08
                                    && low_ir::df2_nonzero_len_1153_ir(mtp_sub.len() as u64)
                                    && raw_d1 != mtp_sub[0]
                                    && 1 + mtp_sub.len() < tree_max_b
                                    && mtp_sub.len() < cap =>
                            {
                                let mut td = Vec::with_capacity(1 + mtp_sub.len());
                                td.push(raw_d1);
                                td.extend_from_slice(mtp_sub);
                                (td, 0usize, 2usize)
                            }
                            _ => (mtp_sub.to_vec(), 0usize, 1 + mtp_sub.len()),
                        };
                        if low_ir::df2_nonzero_len_1153_ir(tree_drafts.len() as u64) {
                            let d_tot = tree_drafts.len();
                            let b_ver = (1 + d_tot).min(Q4_VERIFY_MAX_B);
                            let was_warm = self.spilled_layers > 0
                                || self.graph_capture_failed
                                || self
                                    .verify_snap
                                    .as_ref()
                                    .and_then(|vs| {
                                        vs.verify_graphs[self.ssm_parity as usize]
                                            .get(b_ver)
                                            .and_then(|g| g.as_ref())
                                    })
                                    .is_some();
                            let (emitted, acc, win_m) = {
                                let _nvtx =
                                    crate::nvtx_range!("Qwen4::Spec::Verify_Tree_B{}", b_ver);
                                self.verify_spec_tree_tokens(cur_tok, &tree_drafts, sp_par, sp_m)?
                            };
                            if low_ir::q4_spec_tree_rescue_counted_1366_ir(
                                sp_m as u64,
                                b_ver as u64,
                                win_m,
                                acc as u64,
                            ) {
                                self.mtp_tree_rescues += 1;
                            }
                            if let Some(mtp) = &mut self.mtp {
                                mtp.ema_acc = 0.85 * mtp.ema_acc + 0.15 * (acc as f32);
                            }
                            let step_ms = (low_ir::q4_vf_select_u64_1366_ir(was_warm, 1, 0) as f64)
                                * (t_step.elapsed().as_secs_f64() * 1000.0);
                            if let Some(df2) = &mut self.dflash2 {
                                let acc_df2 = low_ir::q4_vf_select_u64_1366_ir(
                                    sp_m < b_ver && !win_m,
                                    acc.min(1) as u64,
                                    0,
                                ) as usize;
                                df2.gate.observe(0, acc_df2);
                                df2.curvek.observe_batch_step(&[(slot, 0, 0)], 0, step_ms);
                            }
                            return Ok((emitted, d_tot, acc, false));
                        }
                    } else {
                        let shared_p = df2_drafts
                            .iter()
                            .zip(mtp_drafts.iter())
                            .take_while(|(a, b)| a == b)
                            .count();
                        match low_ir::q4_spec_shared_prefix_split_1366_ir(
                            shared_p as u64,
                            mtp_drafts.len() as u64,
                            d_df2 as u64,
                        ) {
                            1 => {
                                let d_tot =
                                    mtp_drafts.len().min(tree_max_b.saturating_sub(1)).min(cap);
                                // Also try grafting zero-cost `alt_step0` at root if 1 slot remains in `tree_max_b`!
                                if let Some((alt_tok, alt_cf)) = alt_step0 {
                                    if alt_cf >= 0.10
                                        && low_ir::q4_mtp_graph_key_stale_1366_ir(
                                            alt_tok as u64,
                                            mtp_drafts[0] as u64,
                                        )
                                        && low_ir::df2_nonzero_len_1153_ir(d_tot as u64)
                                        && low_ir::q4_mtp_step_has_more_1366_ir(
                                            d_tot as u64,
                                            tree_max_b as u64,
                                        )
                                        && low_ir::q4_mtp_commit_has_more_1366_ir(
                                            d_tot as u64,
                                            cap as u64,
                                        )
                                    {
                                        let mut tree_drafts = Vec::with_capacity(1 + d_tot);
                                        tree_drafts.push(alt_tok);
                                        tree_drafts.extend_from_slice(&mtp_drafts[..d_tot]);
                                        let b_ver = (1 + tree_drafts.len()).min(Q4_VERIFY_MAX_B);
                                        let was_warm = self.spilled_layers > 0
                                            || self.graph_capture_failed
                                            || self
                                                .verify_snap
                                                .as_ref()
                                                .and_then(|vs| {
                                                    vs.verify_graphs[self.ssm_parity as usize]
                                                        .get(b_ver)
                                                        .and_then(|g| g.as_ref())
                                                })
                                                .is_some();
                                        let (emitted, acc, win_m) = {
                                            let _nvtx = crate::nvtx_range!(
                                                "Qwen4::Spec::Verify_Tree_B{}",
                                                b_ver
                                            );
                                            self.verify_spec_tree_tokens(
                                                cur_tok,
                                                &tree_drafts,
                                                0,
                                                2,
                                            )?
                                        };
                                        if (!win_m && low_ir::df2_nonzero_len_1153_ir(acc as u64))
                                            || (win_m
                                                && low_ir::q4_mtp_commit_has_more_1366_ir(
                                                    d_df2 as u64,
                                                    acc as u64,
                                                ))
                                        {
                                            self.mtp_tree_rescues += 1;
                                        }
                                        if let Some(mtp) = &mut self.mtp {
                                            let m_obs = low_ir::q4_vf_select_u64_1366_ir(
                                                win_m, acc as u64, 0,
                                            )
                                                as f32;
                                            mtp.ema_acc = 0.85 * mtp.ema_acc + 0.15 * m_obs;
                                        }
                                        let step_ms =
                                            (low_ir::q4_vf_select_u64_1366_ir(was_warm, 1, 0)
                                                as f64)
                                                * (t_step.elapsed().as_secs_f64() * 1000.0);
                                        if let Some(df2) = &mut self.dflash2 {
                                            let acc_df2 = low_ir::q4_vf_select_u64_1366_ir(
                                                win_m,
                                                acc.min(d_df2) as u64,
                                                0,
                                            )
                                                as usize;
                                            df2.gate.observe(d_df2, acc_df2);
                                            df2.curvek.observe_batch_step(
                                                &[(slot, d_df2, acc_df2)],
                                                d_df2,
                                                step_ms,
                                            );
                                        }
                                        return Ok((emitted, tree_drafts.len(), acc, false));
                                    }
                                }
                                let b_ver = (1 + d_tot).min(Q4_VERIFY_MAX_B);
                                let was_warm = self.spilled_layers > 0
                                    || self.graph_capture_failed
                                    || self
                                        .verify_snap
                                        .as_ref()
                                        .and_then(|vs| {
                                            vs.verify_graphs[self.ssm_parity as usize]
                                                .get(b_ver)
                                                .and_then(|g| g.as_ref())
                                        })
                                        .is_some();
                                let (emitted, acc) = {
                                    let _nvtx =
                                        crate::nvtx_range!("Qwen4::Spec::Verify_B{}", b_ver);
                                    self.verify_spec_tokens(cur_tok, &mtp_drafts[..d_tot])?
                                };
                                if low_ir::q4_mtp_commit_has_more_1366_ir(d_df2 as u64, acc as u64)
                                {
                                    self.mtp_tree_rescues += 1;
                                }
                                if let Some(mtp) = &mut self.mtp {
                                    mtp.ema_acc = 0.85 * mtp.ema_acc + 0.15 * (acc as f32);
                                }
                                let step_ms = (low_ir::q4_vf_select_u64_1366_ir(was_warm, 1, 0)
                                    as f64)
                                    * (t_step.elapsed().as_secs_f64() * 1000.0);
                                if let Some(df2) = &mut self.dflash2 {
                                    let acc_df2 = acc.min(d_df2);
                                    df2.gate.observe(d_df2, acc_df2);
                                    df2.curvek.observe_batch_step(
                                        &[(slot, d_df2, acc_df2)],
                                        d_df2,
                                        step_ms,
                                    );
                                }
                                return Ok((emitted, d_tot, acc, false));
                            }
                            2 => {
                                let m_rem = &mtp_drafts[shared_p..];
                                let max_d_len = tree_max_b
                                    .saturating_sub(1 + m_rem.len())
                                    .max(shared_p + 1)
                                    .min(d_df2)
                                    .min(cap.saturating_sub(m_rem.len()));
                                if low_ir::q4_mtp_commit_has_more_1366_ir(
                                    shared_p as u64,
                                    max_d_len as u64,
                                ) && low_ir::q4_verify_k_keep_valid_1366_ir(
                                    m_rem.len() as u64,
                                    cap as u64,
                                    max_d_len as u64,
                                    cap as u64,
                                ) {
                                    let mut tree_drafts =
                                        Vec::with_capacity(max_d_len + m_rem.len());
                                    tree_drafts.extend_from_slice(&df2_drafts[..max_d_len]);
                                    tree_drafts.extend_from_slice(m_rem);
                                    let sp_m = 1 + max_d_len;
                                    let d_tot = tree_drafts.len();
                                    let b_ver = (1 + d_tot).min(Q4_VERIFY_MAX_B);
                                    let was_warm = self.spilled_layers > 0
                                        || self.graph_capture_failed
                                        || self
                                            .verify_snap
                                            .as_ref()
                                            .and_then(|vs| {
                                                vs.verify_graphs[self.ssm_parity as usize]
                                                    .get(b_ver)
                                                    .and_then(|g| g.as_ref())
                                            })
                                            .is_some();
                                    let (emitted, acc, win_m) = {
                                        let _nvtx = crate::nvtx_range!(
                                            "Qwen4::Spec::Verify_Tree_B{}",
                                            b_ver
                                        );
                                        self.verify_spec_tree_tokens(
                                            cur_tok,
                                            &tree_drafts,
                                            shared_p,
                                            sp_m,
                                        )?
                                    };
                                    if win_m {
                                        self.mtp_tree_rescues += 1;
                                    }
                                    if let Some(mtp) = &mut self.mtp {
                                        let m_obs = low_ir::q4_vf_select_u64_1366_ir(
                                            win_m,
                                            acc as u64,
                                            shared_p as u64,
                                        )
                                            as f32;
                                        mtp.ema_acc = 0.85 * mtp.ema_acc + 0.15 * m_obs;
                                    }
                                    let step_ms = (low_ir::q4_vf_select_u64_1366_ir(was_warm, 1, 0)
                                        as f64)
                                        * (t_step.elapsed().as_secs_f64() * 1000.0);
                                    if let Some(df2) = &mut self.dflash2 {
                                        let acc_df2 = low_ir::q4_vf_select_u64_1366_ir(
                                            win_m,
                                            shared_p as u64,
                                            acc.min(max_d_len) as u64,
                                        )
                                            as usize;
                                        df2.gate.observe(max_d_len, acc_df2);
                                        df2.curvek.observe_batch_step(
                                            &[(slot, max_d_len, acc_df2)],
                                            max_d_len,
                                            step_ms,
                                        );
                                    }
                                    return Ok((emitted, d_tot, acc, false));
                                }
                            }
                            _ => {}
                        }
                    }
                }

                // Zero-draft-cost `DFlash2` step-0 runner-up (`alt_step0`) sibling branch (`0.000 ms`
                // extra draft latency!) when MTP was skipped or agreed completely with `DFlash2`.
                if low_ir::df2_nonzero_len_1153_ir(d_df2 as u64) && p_d1 < tree_tau {
                    if let Some((alt_tok, alt_cf)) = alt_step0 {
                        let max_d_for_alt = tree_max_b
                            .saturating_sub(2)
                            .min(d_df2)
                            .min(cap.saturating_sub(1));
                        if alt_cf >= 0.10
                            && low_ir::q4_mtp_graph_key_stale_1366_ir(
                                alt_tok as u64,
                                df2_drafts[0] as u64,
                            )
                            && low_ir::df2_nonzero_len_1153_ir(max_d_for_alt as u64)
                        {
                            if !pipe_mtp
                                && !low_ir::df2_nonzero_len_1153_ir(mtp_drafts.len() as u64)
                            {
                                self.mtp_tree_fires += 1;
                            }
                            let mut tree_drafts = Vec::with_capacity(max_d_for_alt + 1);
                            tree_drafts.extend_from_slice(&df2_drafts[..max_d_for_alt]);
                            tree_drafts.push(alt_tok);
                            let sp_m = 1 + max_d_for_alt;
                            let d_tot = tree_drafts.len();
                            let b_ver = (1 + d_tot).min(Q4_VERIFY_MAX_B);
                            let was_warm = self.spilled_layers > 0
                                || self.graph_capture_failed
                                || self
                                    .verify_snap
                                    .as_ref()
                                    .and_then(|vs| {
                                        vs.verify_graphs[self.ssm_parity as usize]
                                            .get(b_ver)
                                            .and_then(|g| g.as_ref())
                                    })
                                    .is_some();
                            let (emitted, acc, win_m) = {
                                let _nvtx =
                                    crate::nvtx_range!("Qwen4::Spec::Verify_Tree_B{}", b_ver);
                                self.verify_spec_tree_tokens(cur_tok, &tree_drafts, 0, sp_m)?
                            };
                            if win_m {
                                self.mtp_tree_rescues += 1;
                            }
                            let step_ms = (low_ir::q4_vf_select_u64_1366_ir(was_warm, 1, 0) as f64)
                                * (t_step.elapsed().as_secs_f64() * 1000.0);
                            if let Some(df2) = &mut self.dflash2 {
                                let acc_df2 = low_ir::q4_vf_select_u64_1366_ir(
                                    win_m,
                                    0,
                                    acc.min(max_d_for_alt) as u64,
                                ) as usize;
                                df2.gate.observe(max_d_for_alt, acc_df2);
                                df2.curvek.observe_batch_step(
                                    &[(slot, max_d_for_alt, acc_df2)],
                                    max_d_for_alt,
                                    step_ms,
                                );
                            }
                            return Ok((emitted, d_tot, acc, false));
                        }
                    }
                }
            }
            if low_ir::df2_nonzero_len_1153_ir(d_df2 as u64) {
                let d_tot = df2_drafts.len();
                let b_ver = (1 + d_tot).min(Q4_VERIFY_MAX_B);
                let was_warm = self.spilled_layers > 0
                    || self.active_slot != 0
                    || self.graph_capture_failed
                    || self
                        .verify_snap
                        .as_ref()
                        .and_then(|vs| {
                            vs.verify_graphs[self.ssm_parity as usize]
                                .get(b_ver)
                                .and_then(|g| g.as_ref())
                        })
                        .is_some();
                let (emitted, acc) = {
                    let _nvtx = crate::nvtx_range!("Qwen4::Spec::Verify_B{}", b_ver);
                    self.verify_spec_tokens(cur_tok, &df2_drafts)?
                };
                let step_ms = (low_ir::q4_vf_select_u64_1366_ir(was_warm, 1, 0) as f64)
                    * (t_step.elapsed().as_secs_f64() * 1000.0);
                if let Some(df2) = &mut self.dflash2 {
                    let acc_df2 = acc.min(d_df2);
                    df2.gate.observe(d_df2, acc_df2);
                    df2.curvek
                        .observe_batch_step(&[(slot, d_df2, acc_df2)], d_df2, step_ms);
                }
                return Ok((emitted, d_tot, acc, false));
            }
            let t = self.forward_token(cur_tok, true)?;
            let step_ms = t_step.elapsed().as_secs_f64() * 1000.0;
            if let Some(df2) = &mut self.dflash2 {
                df2.gate.observe(0, 0);
                df2.curvek.observe_batch_step(&[(slot, 0, 0)], 0, step_ms);
            }
            return Ok((vec![t], 0, 0, false));
        }

        // 2. Teacher-forced 1-layer NVFP4 MTP Drafter (`k <= 3` single-sync `B <= 4` neural + `B <= 8` hybrid suffix) when loaded (`#524`)
        let mtp_neural_cap =
            low_ir::q4_spec_mtp_neural_cap_1366_ir(self.pos as u64, cap as u64) as usize;
        let mtp_max_k = match self.mtp.as_ref().map(|m| m.ema_acc) {
            Some(a) if a >= 1.95 => mtp_neural_cap,
            Some(a) if a >= 1.40 => cap.min(3),
            Some(a) if a >= 0.98 => cap.min(3),
            Some(_) => cap.min(2),
            None => mtp_neural_cap,
        };
        let mut mtp_drafts = {
            let _nvtx = crate::nvtx_range!("Qwen4::Spec::MTP_Draft");
            self.draft_mtp(cur_tok, mtp_max_k)?
        };
        if low_ir::df2_nonzero_len_1153_ir(mtp_drafts.len() as u64) {
            let d_neural = mtp_drafts.len();
            let max_hybrid = cap.min(7);
            let mut used_hybrid_suf = false;
            if self.sampling_temp == 0.0
                && low_ir::df2_nonzero_len_1153_ir(d_neural as u64)
                && low_ir::q4_mtp_commit_has_more_1366_ir(d_neural as u64, max_hybrid as u64)
                && self.mtp.as_ref().is_some_and(|m| m.ema_acc >= 2.10)
            {
                let h_tail_start = history.len().saturating_sub(4080);
                let h_slice = &history[h_tail_start..];
                let mut stack_hist = [0u32; 4096];
                let n_base = h_slice.len();
                stack_hist[..n_base].copy_from_slice(h_slice);
                stack_hist[n_base] = cur_tok;
                let extra = d_neural - 1;
                stack_hist[n_base + 1..n_base + 1 + extra].copy_from_slice(&mtp_drafts[..extra]);
                let ext_slice = &stack_hist[..n_base + 1 + extra];
                let last_d = mtp_drafts[d_neural - 1];
                let min_hyb = low_ir::q4_spec_mtp_hybrid_min_1366_ir(d_neural as u64) as usize;
                let tail_copy = SuffixDrafter::copy_consensus(
                    ext_slice,
                    last_d,
                    min_hyb,
                    (cap.min(5)).saturating_sub(d_neural),
                    cap.saturating_sub(d_neural),
                );
                if low_ir::q4_vf_bq_non_fp8_batch_1366_ir(tail_copy.len() as u64, false) {
                    mtp_drafts.extend_from_slice(&tail_copy);
                    used_hybrid_suf = true;
                }
            }
            let d = mtp_drafts.len();
            let (emitted, acc) = {
                let _nvtx = crate::nvtx_range!("Qwen4::Spec::Verify_B{}", 1 + d);
                self.verify_spec_tokens(cur_tok, &mtp_drafts)?
            };
            if let Some(mtp) = &mut self.mtp {
                let obs = (acc as f32)
                    + (low_ir::q4_vf_select_u64_1366_ir(
                        acc == d && d >= 2,
                        125,
                        low_ir::q4_vf_select_u64_1366_ir(used_hybrid_suf && acc >= d_neural, 75, 0),
                    ) as f32)
                        * 0.01;
                mtp.ema_acc = 0.80 * mtp.ema_acc + 0.20 * obs;
            }
            return Ok((emitted, d, acc, used_hybrid_suf));
        }
        if let Some(mtp) = &mut self.mtp {
            mtp.ema_acc = (0.90 * mtp.ema_acc + 0.10 * 0.85).max(0.85);
        }

        // 3. Suffix fallback when neither DFlash2 nor MTP produced drafts, or single-token CUDA Graph decode
        if self.mtp.is_none() {
            let suf = SuffixDrafter::draft_long_context(history, cur_tok, cap);
            if low_ir::df2_nonzero_len_1153_ir(suf.len() as u64) {
                let d = suf.len();
                let (emitted, acc) = self.verify_spec_tokens(cur_tok, &suf)?;
                return Ok((emitted, d, acc, true));
            }
        }
        let t = self.forward_token(cur_tok, true)?;
        Ok((vec![t], 0, 0, false))
    }

    /// Expose single-window DFlash2 drafting for `#942` guided speculative parity/ABBA benchmarks.
    pub fn draft_dflash2_tokens_for_test(
        &mut self,
        cur_tok: u32,
        k: usize,
    ) -> Result<Vec<u32>, String> {
        let (drafts, _, _, _) = self.draft_dflash2_with_step0(cur_tok, k)?;
        Ok(drafts)
    }

    /// Guided speculative decode step with multi-span forced-continuation cursor alignment
    /// (`#942`, `kindlingai/tessera#3325`).
    ///
    /// - Drafts candidate tokens with `DFlash 2` / `MTP` / `Suffix`, aligns the draft cursor
    ///   across deterministic forced spans via `CompiledGrammar::walk_forced_spec_drafts`,
    ///   and verifies the entire mixed forced + draft window in ONE batched target pass
    ///   (`0-ULP` identical to grammar-masked `--spec 0`).
    /// - Strictly excludes `is_forced` tokens from `DFlash 2` `gate` / `CurveK` / `DraftPolicy`
    ///   acceptance counters (`walk_forced_drafts_excludes_forced_from_spec_accepted_942`).
    ///
    /// Returns `(emitted_tokens, non_forced_drafted, non_forced_accepted, forced_accepted)`.
    pub fn spec_decode_step_guided(
        &mut self,
        history: &[u32],
        cur_tok: u32,
        max_k: usize,
        grammar: &mut crate::grammar::CompiledGrammar,
    ) -> Result<(Vec<u32>, usize, usize, usize), String> {
        self.ctx.bind_current()?;
        self.has_decode_tokens = true;
        // Order solo reads after asynchronous batched GDN and PLE writes.
        self.wait_pending_gdn_commit()?;
        let cap = max_k.min(Q4_VERIFY_MAX_B - 1).min(7);
        if !low_ir::df2_nonzero_len_1153_ir(cap as u64) {
            let bs = grammar.allow_bitset().clone();
            self.set_allow_bitset(&bs)?;
            let t = self.forward_token(cur_tok, true)?;
            grammar.advance_token(t);
            return Ok((vec![t], 0, 0, 0));
        }

        self.spec_windows += 1;
        let t_step = Instant::now();
        let slot = self.active_slot;

        // 1. Obtain raw speculative drafts from active drafter (`DFlash 2` / `MTP` / `Suffix`).
        let mut used_df2 = false;
        let raw_drafts: Vec<u32> = if self.dflash2.is_some() {
            used_df2 = true;
            let k_rec = cap.min(7);
            let (df2_drafts, _, _, _) = self.draft_dflash2_with_step0(cur_tok, k_rec)?;
            df2_drafts
        } else if self.mtp.is_some() {
            self.draft_mtp(cur_tok, cap.min(3))?
        } else {
            SuffixDrafter::draft_long_context(history, cur_tok, cap)
        };

        // 2. Align draft cursor across multiple deterministic forced spans (non-mutating lookahead).
        let plan = grammar.walk_forced_spec_drafts(&raw_drafts, cap);
        if !low_ir::df2_nonzero_len_1153_ir(plan.len() as u64) {
            let bs = grammar.allow_bitset().clone();
            self.set_allow_bitset(&bs)?;
            let t = self.forward_token(cur_tok, true)?;
            grammar.advance_token(t);
            if used_df2 {
                let step_ms = t_step.elapsed().as_secs_f64() * 1000.0;
                if let Some(df2) = &mut self.dflash2 {
                    df2.gate.observe(0, 0);
                    df2.curvek.observe_batch_step(&[(slot, 0, 0)], 0, step_ms);
                }
            }
            return Ok((vec![t], 0, 0, 0));
        }

        // 3. Batch-verify the mixed forced + draft window at `100% 0-ULP` and commit!
        let (emitted, acc) = self.verify_spec_tokens_guided(cur_tok, &plan, grammar)?;
        let non_forced_drafted = plan.count_non_forced_drafted();
        let non_forced_acc = plan.count_non_forced_accepted(acc);
        let forced_acc = acc.saturating_sub(non_forced_acc);
        if used_df2 {
            let step_ms = t_step.elapsed().as_secs_f64() * 1000.0;
            if let Some(df2) = &mut self.dflash2 {
                df2.gate.observe(non_forced_drafted, non_forced_acc);
                df2.curvek.observe_batch_step(
                    &[(slot, non_forced_drafted, non_forced_acc)],
                    non_forced_drafted,
                    step_ms,
                );
            }
        }
        Ok((emitted, non_forced_drafted, non_forced_acc, forced_acc))
    }

    /// Enables or disables `#912` stateful `SuffixCursor` continuation (default `true`; toggleable for ABBA).
    pub fn set_suffix_cursor_enabled(&mut self, enabled: bool) {
        self.suffix_cursors.enabled = enabled;
        if !enabled {
            self.suffix_cursors.clear_all();
        }
    }

    /// Multi-Slot wrapper around `spec_decode_step` for slot `slot` (`0..num_slots()`),
    /// preserving per-slot GDN/QSA/PLE/DFlash2 state isolation.
    pub fn spec_decode_slot(
        &mut self,
        slot: usize,
        history: &[u32],
        cur_tok: u32,
        max_k: usize,
    ) -> Result<(Vec<u32>, usize, usize, bool), String> {
        if !low_ir::ms_slot_in_bounds_1115_ir(slot as u64, self.num_slots() as u64) {
            return Err(format!(
                "slot {slot} out of range (num_slots={})",
                self.num_slots()
            ));
        }
        // Order solo reads after asynchronous batched GDN and PLE writes.
        self.wait_pending_gdn_commit()?;
        self.materialize_and_detach_slot_shared_prefix(slot)?;
        if let Some(df2) = &mut self.dflash2 {
            let _ = df2.select_seq(slot);
        }
        self.swap_slot_state(slot);
        let res = self.spec_decode_step(history, cur_tok, max_k);
        self.swap_slot_state(slot);
        if let Some(df2) = &mut self.dflash2 {
            let _ = df2.select_seq(0);
        }
        res
    }
}

/// Window-consistent `SuffixDrafter` bypass threshold (`Issue #788`, proved in
/// `SpecVerify.lean::suffix_fill_threshold_reachable_788`):
/// for verify window `W = 1 + cap`, requires `min(cap, 8)` verbatim proposals to replace a
/// GPU drafter launch (`W = 8 / cap = 7 => 7`, `W >= 9 => 8`, `1 <= cap <= 7 => cap`).
#[inline]
pub const fn suffix_fill_threshold(cap: usize) -> usize {
    low_ir::mtp_suffix_fill_threshold_1116_ir(cap as u64) as usize
}

/// Pure exact-copy `SuffixDrafter` pre-draft selector (`Issue #788`), factored out of
/// `spec_decode_step` for deterministic CPU verification.
pub(crate) fn select_exact_copy_draft(
    history: &[u32],
    cur_tok: u32,
    pos: usize,
    cap: usize,
    has_dflash2: bool,
    mtp_ema_acc: Option<f32>,
) -> Vec<u32> {
    if !low_ir::df2_nonzero_len_1153_ir(cap as u64) {
        return Vec::new();
    }
    if has_dflash2 {
        if low_ir::mtp_pos_ge_df2_window_1116_ir(pos as u64) {
            let c = SuffixDrafter::copy_consensus(history, cur_tok, 10, cap, cap);
            if !low_ir::q4_mtp_commit_has_more_1366_ir(c.len() as u64, 4) {
                c
            } else {
                Vec::new()
            }
        } else {
            let c = SuffixDrafter::copy_run(history, cur_tok, 64, cap);
            if !low_ir::q4_mtp_commit_has_more_1366_ir(
                c.len() as u64,
                low_ir::mtp_suffix_fill_threshold_1116_ir(cap as u64),
            ) {
                c
            } else {
                Vec::new()
            }
        }
    } else if let Some(ema_acc) = mtp_ema_acc {
        if ema_acc >= 2.15 && low_ir::q4_mtp_commit_has_more_1366_ir(pos as u64, 2048) {
            let c = SuffixDrafter::copy_consensus(history, cur_tok, 4, cap.min(5), cap);
            if !low_ir::q4_mtp_commit_has_more_1366_ir(c.len() as u64, 3) {
                c
            } else {
                Vec::new()
            }
        } else {
            let c = SuffixDrafter::copy_consensus(history, cur_tok, 8, cap.min(7), cap);
            if !low_ir::q4_mtp_commit_has_more_1366_ir(c.len() as u64, 4) {
                c
            } else {
                Vec::new()
            }
        }
    } else {
        let c = SuffixDrafter::copy_run(history, cur_tok, 16, cap);
        if !low_ir::q4_mtp_commit_has_more_1366_ir(
            c.len() as u64,
            low_ir::mtp_suffix_fill_threshold_1116_ir(cap as u64),
        ) {
            c
        } else {
            Vec::new()
        }
    }
}

/// Multi-slot high-confidence `SuffixDrafter` bypass (`Issue #788`):
/// returns `Some(per_slot_drafts)` only when EVERY active slot in the batch satisfies
/// `copy_run(min_match = 64, k)` with `len >= suffix_fill_threshold(k)` (for `pos < 2048`)
/// or `copy_consensus(min_match = 10, k, k)` with `len >= 4.min(k)` (for `pos >= 2048`).
/// Fails closed (`None`) on the very first non-matching slot so normal prompts pay ~0 overhead.
pub(crate) fn try_batch_suffix_drafts(
    histories: &[&[u32]],
    cur_toks: &[u32],
    slot_positions: &[usize],
    k: usize,
) -> Option<Vec<Vec<u32>>> {
    if !low_ir::mtp_batch_suffix_args_valid_1116_ir(
        k as u64,
        histories.len() as u64,
        cur_toks.len() as u64,
        slot_positions.len() as u64,
    ) {
        return None;
    }
    let thresh = suffix_fill_threshold(k);
    let long_thresh = low_ir::mtp_batch_suffix_long_thresh_1116_ir(k as u64) as usize;
    let mut out = Vec::with_capacity(histories.len());
    for i in 0..histories.len() {
        let c = if low_ir::mtp_pos_ge_df2_window_1116_ir(slot_positions[i] as u64) {
            let v = SuffixDrafter::copy_consensus(histories[i], cur_toks[i], 10, k, k);
            if v.len() >= long_thresh {
                v
            } else {
                return None;
            }
        } else {
            let v = SuffixDrafter::copy_run(histories[i], cur_toks[i], 64, k);
            if v.len() >= thresh {
                v
            } else {
                return None;
            }
        };
        out.push(c);
    }
    Some(out)
}

/// Adaptive copy-paste suffix matcher (`#841`, TensorFold / SuffixDecoding adaptation).
/// Searches strictly within the intra-request `history + [next_tok]` buffer (last 32K tokens)
/// for the longest exact suffix match (`>= min_match`), truncates at divergence when tied
/// multiple occurrences exist, and returns `(best_match_len, continuation_tokens)` sized via
/// [`SuffixDrafter::adaptive_burst_k`]. Returns `(0, Vec::new())` immediately on novel prose/chat.
pub(crate) const fn effective_suffix_burst_cap_774(
    cap: usize,
    max_ctx: usize,
    pos: usize,
) -> usize {
    crate::generated_low_ir::q4_effective_suffix_burst_cap_r2_ir(
        cap as u64,
        max_ctx as u64,
        pos as u64,
    ) as usize
}

#[cfg(test)]
pub(crate) fn copy_adaptive_burst_841(
    history: &[u32],
    next_tok: u32,
    min_match: usize,
    max_burst_k: usize,
) -> (usize, Vec<u32>) {
    let (m, out, _anchor) =
        copy_adaptive_burst_841_with_anchor(history, next_tok, min_match, max_burst_k, false);
    (m, out)
}

/// Internal anchor-returning variant of [`copy_adaptive_burst_841`] (`#912`):
/// returns `(best_match_len, continuation_tokens, Some(best_end))` so callers can arm the
/// O(1) stateful [`crate::spec_curvek::Q4SlotSuffixBank`] cursor. When `allow_full_history`
/// is true (`> 32K` long-context fallback on cursor miss), searches the entire prefix once to
/// anchor early-prompt spans so subsequent rounds follow in O(1) without scanning.
pub(crate) fn copy_adaptive_burst_841_with_anchor(
    history: &[u32],
    next_tok: u32,
    min_match: usize,
    max_burst_k: usize,
    allow_full_history: bool,
) -> (usize, Vec<u32>, Option<usize>) {
    let n = history.len() + 1;
    if !low_ir::mtp_adaptive_burst_args_valid_1116_ir(
        min_match as u64,
        max_burst_k as u64,
        n as u64,
    ) {
        return (0, Vec::new(), None);
    }
    let at = |i: usize| if i + 1 == n { next_tok } else { history[i] };
    let prev1 = at(n - 2);
    let scan_win =
        low_ir::q4_vf_select_u64_1366_ir(allow_full_history, usize::MAX as u64, 32_768) as usize;
    let min_end = n.saturating_sub(1).saturating_sub(scan_win).max(min_match);

    let mut hits = [(0usize, 0usize); 6];
    let mut n_hits = 0usize;
    for end in (min_end..n).rev() {
        // Fast 2-token pre-filter eliminates >99.9% of positions in 2 loads.
        if at(end - 1) != next_tok || at(end - 2) != prev1 {
            continue;
        }
        if !(3..=min_match).all(|j| at(end - j) == at(n - j)) {
            continue;
        }
        let mut m = min_match;
        while low_ir::q4_suffix_match_can_extend_1366_ir(m as u64, end as u64, n as u64)
            && at(end - m - 1) == at(n - m - 1)
        {
            m += 1;
        }
        hits[n_hits] = (end, m);
        n_hits += 1;
        if !low_ir::q4_mtp_commit_has_more_1366_ir(n_hits as u64, hits.len() as u64) {
            break;
        }
    }
    if !low_ir::df2_nonzero_len_1153_ir(n_hits as u64) {
        return (0, Vec::new(), None);
    }
    let mut best_idx = 0usize;
    for i in 1..n_hits {
        if low_ir::q4_mtp_commit_has_more_1366_ir(hits[best_idx].1 as u64, hits[i].1 as u64) {
            best_idx = i;
        }
    }
    let (best_end, best_m) = hits[best_idx];
    let target_k = SuffixDrafter::adaptive_burst_k(best_m, min_match, max_burst_k, 1, 1);
    if !low_ir::df2_nonzero_len_1153_ir(target_k as u64) {
        return (0, Vec::new(), None);
    }

    let cont = |end: usize, off: usize| -> u32 {
        let span = n - end;
        at(end + (off % span))
    };

    let mut second_m = 0usize;
    let mut max_agree_tied = 0usize;
    if low_ir::df2_nonzero_len_1153_ir(n_hits.saturating_sub(1) as u64) {
        for (i, &(other_end, other_m)) in hits[..n_hits].iter().enumerate() {
            if !low_ir::q4_mtp_graph_key_stale_1366_ir(i as u64, best_idx as u64) {
                continue;
            }
            if low_ir::q4_mtp_commit_has_more_1366_ir(second_m as u64, other_m as u64) {
                second_m = other_m;
            }
            if low_ir::q4_suffix_near_tie_1366_ir(other_m as u64, best_m as u64) {
                let ag = (0..target_k)
                    .take_while(|&k| cont(best_end, k) == cont(other_end, k))
                    .count();
                max_agree_tied = max_agree_tied.max(ag);
            }
        }
    }
    let take_len = low_ir::q4_suffix_disambig_take_1366_ir(
        n_hits as u64,
        best_m as u64,
        second_m as u64,
        max_agree_tied as u64,
        target_k as u64,
    ) as usize;
    if !low_ir::df2_nonzero_len_1153_ir(take_len as u64) {
        return (best_m, Vec::new(), None);
    }

    let mut out = Vec::with_capacity(take_len);
    for i in 0..take_len {
        out.push(cont(best_end, i));
    }
    (best_m, out, Some(best_end))
}

/// Stateful O(1) source-cursor wrapper over [`copy_adaptive_burst_841_with_anchor`] (`#912`):
/// 1. Attempts `bank.peek_continuation(slot, history, next_tok, max_burst_k)` in `O(delta)`.
///    On hit, stays locked onto the original source block (immune to later duplicate n-grams and
///    `> 32K` scan-window limits) and advances the cursor.
/// 2. On miss, resets the cursor and runs `copy_adaptive_burst_841_with_anchor` (with full-history
///    search when `bank.enabled && history.len() >= 32_768` so early blocks in `64K–256K` prompts
///    anchor once and then continue in O(1)).
pub(crate) fn copy_adaptive_burst_912(
    bank: &mut crate::spec_curvek::Q4SlotSuffixBank,
    slot: usize,
    history: &[u32],
    next_tok: u32,
    min_match: usize,
    max_burst_k: usize,
) -> (usize, Vec<u32>) {
    let n = history.len() + 1;
    if let Some((new_src, new_m, draft)) =
        bank.peek_continuation(slot, history, next_tok, max_burst_k)
    {
        let target_k = SuffixDrafter::adaptive_burst_k(new_m, min_match, max_burst_k, 1, 1);
        let take = target_k.min(draft.len());
        if take > 0 {
            bank.arm(slot, new_src, new_m, n);
            return (new_m, draft[..take].to_vec());
        }
    }
    bank.clear_slot(slot);
    let allow_full =
        low_ir::mtp_adaptive_burst_allow_full_1116_ir(bank.enabled, history.len() as u64);
    let (m, out, anchor) =
        copy_adaptive_burst_841_with_anchor(history, next_tok, min_match, max_burst_k, allow_full);
    if !out.is_empty() {
        if let Some(end_pos) = anchor {
            bank.arm(slot, end_pos, m, n);
        }
    }
    (m, out)
}

/// Stateful multi-slot variant of [`try_batch_suffix_overlay_841`] (`#912`):
/// maintains an isolated O(1) source cursor per physical slot `slots[i]`.
pub(crate) fn try_batch_suffix_overlay_912(
    bank: &mut crate::spec_curvek::Q4SlotSuffixBank,
    slots: &[usize],
    histories: &[&[u32]],
    cur_toks: &[u32],
    k: usize,
    max_c: usize,
) -> (bool, Vec<Option<Vec<u32>>>) {
    let c = histories.len();
    if !low_ir::mtp_batch_overlay_args_valid_1116_ir(
        k as u64,
        c as u64,
        max_c as u64,
        cur_toks.len() as u64,
        slots.len() as u64,
    ) {
        return (false, Vec::new());
    }
    let min_keep = low_ir::mtp_batch_suffix_long_thresh_1116_ir(k as u64) as usize;
    let mut per_slot: Vec<Option<Vec<u32>>> = Vec::with_capacity(c);
    let mut all_matched = true;
    let mut any_matched = false;
    for i in 0..c {
        let (_m, v) = copy_adaptive_burst_912(bank, slots[i], histories[i], cur_toks[i], 8, k);
        if v.len() >= min_keep {
            any_matched = true;
            per_slot.push(Some(v));
        } else {
            all_matched = false;
            per_slot.push(None);
        }
    }
    if !any_matched {
        return (false, Vec::new());
    }
    (all_matched, per_slot)
}

/// Adaptive per-slot multi-batch copy-paste suffix selector (`#841`):
/// - Returns `(all_matched, per_slot_options)` when `histories.len() <= max_c`.
/// - When `all_matched == true`, caller skips `DFlash 2` completely (0 ms GPU draft cost).
/// - When `all_matched == false` but some slots matched (`>= 4` verbatim tokens), caller runs
///   `DFlash 2` once and overlays the exact copy-paste tokens onto matching slots (0 extra verify columns!).
#[cfg(test)]
pub(crate) fn try_batch_suffix_overlay_841(
    histories: &[&[u32]],
    cur_toks: &[u32],
    k: usize,
    max_c: usize,
) -> (bool, Vec<Option<Vec<u32>>>) {
    let c = histories.len();
    if k == 0 || c == 0 || c > max_c || c != cur_toks.len() {
        return (false, Vec::new());
    }
    let min_keep = 4usize.min(k);
    let mut per_slot: Vec<Option<Vec<u32>>> = Vec::with_capacity(c);
    let mut all_matched = true;
    let mut any_matched = false;
    for i in 0..c {
        let (_m, v) = copy_adaptive_burst_841(histories[i], cur_toks[i], 8, k);
        if v.len() >= min_keep {
            any_matched = true;
            per_slot.push(Some(v));
        } else {
            all_matched = false;
            per_slot.push(None);
        }
    }
    if !any_matched {
        return (false, Vec::new());
    }
    (all_matched, per_slot)
}

/// Per-row grammar masks + uniquely forced token IDs for one guided verify window (`#958`).
pub(crate) struct GuidedRowMasks {
    pub(crate) row_masks: Vec<Option<crate::grammar::AllowBitset>>,
    pub(crate) forced_toks: Vec<Option<u32>>,
}

/// Explicit guided verify payload (`#958`): keeps `is_guided = true` unambiguous even before
/// deferred row masks are materialized behind an already-captured 40-layer body CUDA Graph.
pub(crate) enum GuidedVerifyInput<'a> {
    None,
    Prepared(GuidedRowMasks),
    Deferred {
        plan: &'a crate::grammar::ForcedDraftPlan,
        grammar: &'a mut crate::grammar::CompiledGrammar,
    },
}

/// Pure-state-semantics row-mask builder for one guided verify window (`#958`):
/// - Clones `grammar`'s logical state into a temporary `sim` (never advances `grammar` itself).
/// - Populates `grammar`'s state->bitset LRU cache as its only side effect.
/// - Depends strictly on `(plan, d_len, grammar)` — completely independent of target 40-layer body outputs.
/// - Preserves `#952` `hUnique` (`count_allowed() == 1`) checks on every forced draft row and the bonus row.
pub(crate) fn build_guided_row_masks_958(
    plan: &crate::grammar::ForcedDraftPlan,
    d_len: usize,
    grammar: &mut crate::grammar::CompiledGrammar,
) -> GuidedRowMasks {
    let b = 1 + d_len;
    let mut sim = grammar.clone_state_snapshot();
    let mut row_masks: Vec<Option<crate::grammar::AllowBitset>> = Vec::with_capacity(b);
    let mut forced_toks: Vec<Option<u32>> = Vec::with_capacity(b);
    for j in 0..b.min(Q4_VERIFY_MAX_B_SSOT) {
        match low_ir::mtp_guided_row_kind_1116_ir(
            j as u64,
            d_len as u64,
            j < d_len && plan.is_forced[j],
        ) {
            0 => {
                // Guard `#952`: only bypass masking when `hUnique` (`count_allowed() == 1` with
                // exact token `plan.tokens[j]`) actually holds; otherwise fail closed to masked argmax!
                if sim.unique_allowed_token_in_state(sim.state(), sim.is_awaiting_control_opener())
                    == Some(plan.tokens[j])
                {
                    row_masks.push(None);
                    forced_toks.push(Some(plan.tokens[j]));
                } else {
                    row_masks.push(Some(
                        grammar
                            .allow_bitset_for_state(sim.state(), sim.is_awaiting_control_opener())
                            .clone(),
                    ));
                    forced_toks.push(None);
                }
                sim.advance_token(plan.tokens[j]);
            }
            1 => {
                // Bonus row (`#952`): force ONLY when `count_allowed() == 1` (`hUnique`)!
                if let Some(f_bonus) =
                    sim.unique_allowed_token_in_state(sim.state(), sim.is_awaiting_control_opener())
                {
                    row_masks.push(None);
                    forced_toks.push(Some(f_bonus));
                } else {
                    row_masks.push(Some(
                        grammar
                            .allow_bitset_for_state(sim.state(), sim.is_awaiting_control_opener())
                            .clone(),
                    ));
                    forced_toks.push(None);
                }
            }
            _ => {
                row_masks.push(Some(
                    grammar
                        .allow_bitset_for_state(sim.state(), sim.is_awaiting_control_opener())
                        .clone(),
                ));
                forced_toks.push(None);
                sim.advance_token(plan.tokens[j]);
            }
        }
    }
    GuidedRowMasks {
        row_masks,
        forced_toks,
    }
}

#[inline]
pub(crate) fn materialize_guided_row_masks_958(
    guided: GuidedVerifyInput<'_>,
    d_len: usize,
) -> GuidedRowMasks {
    match guided {
        GuidedVerifyInput::Prepared(p) => p,
        GuidedVerifyInput::Deferred { plan, grammar } => {
            build_guided_row_masks_958(plan, d_len, grammar)
        }
        GuidedVerifyInput::None => unreachable!("materialize called on unguided input"),
    }
}

/// Gate predicate matching Lean 4 `canOverlapGuidedVerify958` (`spec/LeanSonic/Proofs/GrammarBitset.lean`).
#[inline]
pub(crate) fn can_overlap_guided_verify_958(
    use_graph: bool,
    use_guided_body_graph: bool,
    had_existing_prefix_graph: bool,
    overlap_mode_enabled: bool,
) -> bool {
    low_ir::mtp_can_overlap_guided_verify_1116_ir(
        use_graph,
        use_guided_body_graph,
        had_existing_prefix_graph,
        overlap_mode_enabled,
    )
}

/// Single-source-of-truth decision for whether guided verify uses `CertHead` masked greedy
/// (skipping dense `lm_head_launch` into `logits_b` -> requiring `logits_dirty = true` +
/// `d_logits_dirty_allow_bitset` snapshot for `read_logits()` parity, `#953`).
#[inline]
pub(crate) fn guided_verify_uses_cert_head_953(
    non_forced: usize,
    certified_rounding: bool,
    has_cert_head: bool,
    is_bf16_lm_head: bool,
) -> bool {
    low_ir::mtp_guided_uses_cert_head_1116_ir(
        non_forced as u64,
        certified_rounding,
        has_cert_head,
        is_bf16_lm_head,
    )
}

/// Maximum allowed token IDs per non-forced row for `#969` direct sparse BF16 LM-head evaluation.
pub(crate) const GUIDED_FEW_ALLOWED_MAX_T_969: usize =
    crate::generated_spec::Q4_GUIDED_FEW_ALLOWED_MAX_T_969_SSOT;

/// By-value CUDA kernel parameter struct matching `Q4FewAllowedPlan969` in
/// `kernels/include/qwen4/05_spec_verify_and_mask.cuh` (exact `2,076 B`, `align 4`, `0` padding).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Q4FewAllowedPlan969 {
    pub(crate) ids: [u32; 512],
    pub(crate) row_off: [u16; 9],
    pub(crate) row_idx: [u8; 8],
    pub(crate) _pad: [u8; 2],
}

/// Extract ascending eligible token IDs (excluding `forbid_id`) for every non-forced row in a
/// guided verify window (`b <= 8`, `#969`).
/// Returns `Some((plan, n_rows))` **iff** `n_rows >= 1` AND **every** non-forced row has
/// `2 <= count <= max_per_row`; otherwise returns `None` (fail closed to existing head path).
pub(crate) fn build_guided_few_allowed_plan_969(
    row_masks: &[Option<crate::grammar::AllowBitset>],
    b: usize,
    forbid_id: i32,
    max_per_row: usize,
) -> Option<(Q4FewAllowedPlan969, usize)> {
    if !low_ir::mtp_few_allowed_header_ok_1116_ir(b as u64, max_per_row as u64) {
        return None;
    }
    let mut plan = Q4FewAllowedPlan969 {
        ids: [0u32; 512],
        row_off: [0u16; 9],
        row_idx: [0u8; 8],
        _pad: [0u8; 2],
    };
    let mut n_rows = 0usize;
    let mut cursor = 0usize;
    for (j, m_opt) in row_masks
        .iter()
        .enumerate()
        .take(b.min(Q4_VERIFY_MAX_B_SSOT))
    {
        let Some(bs) = m_opt else { continue };
        let start = cursor;
        let words = bs.as_u32_slice();
        let n_vocab = bs.n_vocab();
        let mut count = 0usize;
        for (wi, &word) in words
            .iter()
            .take(Q4_VOCAB_1336_SSOT.div_ceil(32))
            .enumerate()
        {
            let mut w = word;
            while low_ir::df2_nonzero_len_1153_ir(w as u64) {
                let bit = w.trailing_zeros() as usize;
                w &= w - 1;
                let tid = (wi << 5) + bit;
                if !low_ir::q4_mtp_commit_has_more_1366_ir(tid as u64, n_vocab as u64) {
                    break;
                }
                if forbid_id >= 0 && low_ir::df2_dims_match_1153_ir(tid as u64, forbid_id as u64) {
                    continue;
                }
                count += 1;
                if low_ir::mtp_few_allowed_overflow_1116_ir(
                    count as u64,
                    max_per_row as u64,
                    cursor as u64,
                ) {
                    return None;
                }
                plan.ids[cursor] = tid as u32;
                cursor += 1;
            }
        }
        if low_ir::q4_mtp_commit_has_more_1366_ir(count as u64, 2) {
            return None;
        }
        plan.row_idx[n_rows] = j as u8;
        plan.row_off[n_rows] = start as u16;
        n_rows += 1;
        plan.row_off[n_rows] = cursor as u16;
    }
    if !low_ir::df2_nonzero_len_1153_ir(n_rows as u64) {
        None
    } else {
        Some((plan, n_rows))
    }
}

/// Check whether a guided verify window (`2 <= b <= 8`) has ALL `b` rows (including bonus row)
/// non-forced (`Some(bs)`), vocabulary length `Q4_VOCAB`, bit-identical `as_u32_slice()`,
/// and strictly more than 1 eligible token after excluding `forbid_id` (`#1019`).
/// `mode`: `0` = off (Arm A), `1` = `2..=3` (Arm B), `2` = `4..=8` (Arm C), `3` = `2..=8` (Arm D).
pub(crate) fn match_guided_identical_window_mask_1019(
    row_masks: &[Option<crate::grammar::AllowBitset>],
    b: usize,
    forbid_id: i32,
    mode: u8,
) -> Option<&crate::grammar::AllowBitset> {
    if !low_ir::mtp_identical_window_width_ok_1116_ir(mode as u64, b as u64) || row_masks.len() != b
    {
        return None;
    }
    let first = row_masks[0].as_ref()?;
    let expected_words = Q4_VOCAB_1336_SSOT / 32;
    if first.n_vocab() != Q4_VOCAB_1336_SSOT || first.as_u32_slice().len() != expected_words {
        return None;
    }
    let first_words = first.as_u32_slice();
    let mut elig = 0u32;
    for (wi, &word) in first_words.iter().take(Q4_VOCAB_1336_SSOT / 32).enumerate() {
        let mut w = word;
        if low_ir::q4_mtp_tok_in_vocab_1366_ir(forbid_id >= 0, forbid_id.max(0) as u64) {
            let fid = forbid_id as usize;
            if low_ir::df2_dims_match_1153_ir((fid >> 5) as u64, wi as u64) {
                w &= !(1u32 << (fid & 31));
            }
        }
        if low_ir::df2_nonzero_len_1153_ir(w as u64) {
            elig += w.count_ones();
            if !low_ir::q4_mtp_commit_has_more_1366_ir(elig as u64, 2) {
                break;
            }
        }
    }
    if low_ir::q4_mtp_commit_has_more_1366_ir(elig as u64, 2) {
        return None;
    }
    for m_opt in &row_masks[1..b.min(Q4_VERIFY_MAX_B_SSOT)] {
        let bs = m_opt.as_ref()?;
        if bs.n_vocab() != Q4_VOCAB_1336_SSOT || bs.as_u32_slice() != first_words {
            return None;
        }
    }
    Some(first)
}

#[cfg(test)]
pub(crate) mod tests_788 {
    use super::*;

    fn make_verbatim_repeat(span_len: usize, tail_len: usize) -> (Vec<u32>, u32, Vec<u32>) {
        // Unique ascending block of `span_len + tail_len` tokens, followed by a separator,
        // then a second copy of the first `span_len` tokens whose final token is `cur_tok`.
        let block: Vec<u32> = (1000u32..(1000 + (span_len + tail_len) as u32)).collect();
        let mut hist = Vec::with_capacity(block.len() + 1 + span_len);
        hist.extend_from_slice(&block);
        hist.push(999_999);
        hist.extend_from_slice(&block[..span_len - 1]);
        let cur_tok = block[span_len - 1];
        let expected_tail = block[span_len..span_len + tail_len].to_vec();
        (hist, cur_tok, expected_tail)
    }

    #[test]
    fn suffix_fill_threshold_w8_triggers_on_64_token_verbatim_run_788() {
        assert_eq!(suffix_fill_threshold(7), 7);
        assert_eq!(suffix_fill_threshold(8), 8);
        assert_eq!(suffix_fill_threshold(15), 8);
        assert_eq!(suffix_fill_threshold(4), 4);

        let (hist, cur_tok, expected) = make_verbatim_repeat(64, 15);
        // W = 8 (spec_k = 7, cap = 7) with DFlash2 active and pos < 2048:
        // Pre-fix `c.len() >= 8` returned empty (RED); post-fix `>= suffix_fill_threshold(7)`
        // returns all 7 verbatim proposals (GREEN).
        let got_w8 = select_exact_copy_draft(&hist, cur_tok, 256, 7, true, None);
        assert_eq!(
            got_w8,
            expected[..7].to_vec(),
            "W=8 (cap=7) must trigger SuffixDrafter bypass on 64-tok verbatim run"
        );

        // W = 16 (cap = 15) still triggers with all 15 proposals:
        let got_w16 = select_exact_copy_draft(&hist, cur_tok, 256, 15, true, None);
        assert_eq!(got_w16, expected);

        // No-drafter fallback (`min_match = 16`, `cap = 7`) also triggers at W = 8:
        let (hist16, cur16, exp16) = make_verbatim_repeat(16, 7);
        let got_nodraft = select_exact_copy_draft(&hist16, cur16, 128, 7, false, None);
        assert_eq!(got_nodraft, exp16);

        // Non-repeating normal prose/conv has 0 false triggers:
        let normal: Vec<u32> = (10u32..300u32).collect();
        assert!(select_exact_copy_draft(&normal, 300, 290, 7, true, None).is_empty());

        // Multi-slot batch bypass fires when all slots match, and fails closed if any slot misses:
        let hists_all = [hist.as_slice(), hist.as_slice()];
        let curs_all = [cur_tok, cur_tok];
        let pos_all = [256usize, 512usize];
        let batch_ok = try_batch_suffix_drafts(&hists_all, &curs_all, &pos_all, 7)
            .expect("all-matching batch must bypass DFlash2");
        assert_eq!(batch_ok.len(), 2);
        assert_eq!(batch_ok[0], expected[..7].to_vec());
        assert_eq!(batch_ok[1], expected[..7].to_vec());

        let hists_mixed = [hist.as_slice(), normal.as_slice()];
        let curs_mixed = [cur_tok, 300];
        assert!(try_batch_suffix_drafts(&hists_mixed, &curs_mixed, &pos_all, 7).is_none());
    }

    #[test]
    fn adaptive_copy_paste_suffix_burst_and_batch_overlay_841() {
        // 1. Adaptive burst width scales monotonically with match length and respects verify cap & C gate
        assert_eq!(SuffixDrafter::adaptive_burst_k(5, 8, 15, 1, 8), 0);
        assert_eq!(SuffixDrafter::adaptive_burst_k(8, 8, 15, 1, 8), 8);
        assert_eq!(SuffixDrafter::adaptive_burst_k(12, 8, 15, 1, 8), 12);
        assert_eq!(SuffixDrafter::adaptive_burst_k(16, 8, 15, 1, 8), 15);
        assert_eq!(SuffixDrafter::adaptive_burst_k(32, 8, 15, 1, 8), 15);
        assert_eq!(SuffixDrafter::adaptive_burst_k(32, 8, 15, 9, 8), 0);

        // 2. 10-token verbatim match bursts 8 tokens; 20-token verbatim match bursts full 15 tokens (B=16)
        let (h10, c10, e10) = make_verbatim_repeat(10, 15);
        let (m10, d10) = copy_adaptive_burst_841(&h10, c10, 8, 15);
        assert_eq!(m10, 10);
        assert_eq!(d10, e10[..8]);

        let (h20, c20, e20) = make_verbatim_repeat(20, 15);
        let (m20, d20) = copy_adaptive_burst_841(&h20, c20, 8, 15);
        assert_eq!(m20, 20);
        assert_eq!(d20, e20);

        // 3. Novel non-repeating prose returns empty with zero false triggers
        let prose: Vec<u32> = (100u32..500u32).collect();
        let (mp, dp) = copy_adaptive_burst_841(&prose, 500, 8, 15);
        assert_eq!(mp, 0);
        assert!(dp.is_empty());

        // 4. Multi-slot overlay: all-match skips DFlash2; mixed batch overlays only matching slots;
        //    concurrency > max_c returns (false, empty) cleanly!
        let (all_hit, ov_all) = try_batch_suffix_overlay_841(&[&h20, &h10], &[c20, c10], 7, 8);
        assert!(all_hit);
        assert_eq!(ov_all[0].as_deref(), Some(&e20[..7]));
        assert_eq!(ov_all[1].as_deref(), Some(&e10[..7]));

        let (all_mix, ov_mix) = try_batch_suffix_overlay_841(&[&h20, &prose], &[c20, 500], 7, 8);
        assert!(!all_mix);
        assert_eq!(ov_mix[0].as_deref(), Some(&e20[..7]));
        assert!(ov_mix[1].is_none());

        let (gated_hit, gated_ov) = try_batch_suffix_overlay_841(&[&h20, &h10], &[c20, c10], 7, 1);
        assert!(!gated_hit);
        assert!(gated_ov.is_empty());
    }

    #[test]
    fn red_green_774_suffix_burst_respects_caller_cap_and_never_overshoots_rem() {
        // Issue #774 Surprise Audit catch:
        // Previously, `spec_decode_step` clamped `max_burst` only to `(Q4_VERIFY_MAX_B - 1)` and
        // `max_ctx - pos - 1`, ignoring the caller's `max_k` (`rem - 1`). When `rem <= 15` on a
        // repeating prompt, `copy_adaptive_burst_841` emitted up to 16 tokens, overshooting `gen`,
        // advancing `gpu.pos` past the returned token slice, and failing `multiseq` 0-ULP logits parity.
        let (h20, c20, e20) = make_verbatim_repeat(20, 15);
        for rem in 1usize..=16 {
            let max_k = rem - 1;
            let burst_cap = effective_suffix_burst_cap_774(max_k, 8192, 188);
            assert!(
                burst_cap <= max_k,
                "burst_cap ({burst_cap}) must never exceed caller max_k ({max_k}) for rem={rem}"
            );
            let (_m, draft) = copy_adaptive_burst_841(&h20, c20, 8, burst_cap);
            assert!(
                draft.len() <= max_k,
                "suffix burst drafted {} tokens > max_k={max_k} (would overshoot rem={rem})",
                draft.len()
            );
            if max_k >= 8 {
                assert_eq!(draft, e20[..max_k.min(15)]);
            }
        }
        // Context-boundary clamp still holds
        assert_eq!(effective_suffix_burst_cap_774(15, 200, 195), 4);
        assert_eq!(effective_suffix_burst_cap_774(15, 200, 199), 0);
    }

    /// Real Red->Green test for Issue `#912` (`Q4SlotSuffixBank` stateful O(1) cursor):
    /// 1. Duplicate 8-gram `X` in early Block A vs later Block B: stateless `copy_adaptive_burst_841`
    ///    sees a tied divergence (`0` tokens) or jumps to B, while `copy_adaptive_burst_912` stays
    ///    locked onto Block A (`100%` continuation).
    /// 2. `> 32K` (`40,000`-token) long-context early-prompt recall: stateless 32K window misses
    ///    completely (`0` tokens), while `copy_adaptive_burst_912` anchors once and continues in O(1)!
    /// 3. Per-slot isolation in `try_batch_suffix_overlay_912` + idempotent `peek_continuation`.
    #[test]
    fn q4_stateful_suffix_cursor_duplicate_ngram_and_long_ctx_40k_912() {
        use crate::spec_curvek::Q4SlotSuffixBank;

        // Part 1: > 32K (40,000-token) early prompt block recall + O(1) continuation
        let block_a: Vec<u32> = (10_000..10_048).collect();
        let mut hist = Vec::with_capacity(40_100);
        hist.extend_from_slice(&block_a);
        // 40,000 distinct filler tokens push `block_a` strictly outside the 32K scan window.
        for i in 0..40_000u32 {
            hist.push(100_000 + i);
        }
        // Start copying the first 12 tokens of `block_a`.
        hist.extend_from_slice(&block_a[..11]);
        let cur0 = block_a[11];

        // Red baseline (stateless 32K window): returns empty because `block_a` is > 32K back!
        let (_, stateless_draft) = copy_adaptive_burst_841(&hist, cur0, 8, 15);
        assert!(
            stateless_draft.is_empty(),
            "stateless 32K window cannot reach 40K-back block"
        );

        // Green (`#912` stateful cursor): anchors at `block_a[12]` and continues in O(1)!
        let mut bank = Q4SlotSuffixBank::new();
        let (_, d0) = copy_adaptive_burst_912(&mut bank, 0, &hist, cur0, 8, 15);
        assert_eq!(
            d0,
            block_a[12..24],
            "first anchor must capture Block A continuation"
        );
        assert!(bank.get(0).is_some());

        // Advance history by 8 accepted tokens and check idempotent O(1) continuation.
        hist.push(cur0);
        hist.extend_from_slice(&block_a[12..19]);
        let cur1 = block_a[19];
        let p1 = bank
            .peek_continuation(0, &hist, cur1, 15)
            .expect("O(1) peek hit");
        let p2 = bank
            .peek_continuation(0, &hist, cur1, 15)
            .expect("idempotent peek");
        assert_eq!(p1, p2, "peek_continuation must be strictly idempotent");
        let (_, d1) = copy_adaptive_burst_912(&mut bank, 0, &hist, cur1, 8, 15);
        assert_eq!(
            d1,
            block_a[20..35],
            "O(1) continuation must draft next 15 tokens verbatim"
        );

        // Part 2: Duplicate 8-gram jump resistance (Block A vs later Block B)
        let prefix_a: Vec<u32> = (1_000..1_012).collect();
        let shared_x: Vec<u32> = (5_000..5_008).collect();
        let cont_a: Vec<u32> = (2_000..2_016).collect();
        let prefix_b: Vec<u32> = (3_000..3_012).collect();
        let cont_b: Vec<u32> = (4_000..4_016).collect();
        let mut h_dup = Vec::new();
        h_dup.extend_from_slice(&prefix_a);
        h_dup.extend_from_slice(&shared_x);
        h_dup.extend_from_slice(&cont_a);
        h_dup.push(999_991);
        h_dup.extend_from_slice(&prefix_b);
        h_dup.extend_from_slice(&shared_x);
        h_dup.extend_from_slice(&cont_b);
        h_dup.push(999_992);
        h_dup.extend_from_slice(&prefix_a[..11]);
        let c_dup0 = prefix_a[11];

        let mut bank2 = Q4SlotSuffixBank::new();
        let (_, bd0) = copy_adaptive_burst_912(&mut bank2, 1, &h_dup, c_dup0, 8, 8);
        assert_eq!(bd0, shared_x);
        // Commit `shared_x` and verify cursor stays locked in Block A (`cont_a`), never Block B!
        h_dup.push(c_dup0);
        h_dup.extend_from_slice(&shared_x[..7]);
        let c_dup1 = shared_x[7];
        let (_, bd1) = copy_adaptive_burst_912(&mut bank2, 1, &h_dup, c_dup1, 8, 8);
        assert_eq!(bd1, cont_a[..8]);
        assert!(
            bank2.get(0).is_none(),
            "slot 1 cursor must not bleed into slot 0"
        );
    }

    #[test]
    fn red_green_953_guided_cert_head_threshold_and_three_non_forced_rows() {
        use crate::grammar::{CompiledGrammar, GrammarState, JsonSchema};
        // Exact #953 CPU repro: 2 normal rows + 1 bonus row = 3 non-forced rows!
        let schema = JsonSchema::from_json_str(r#"{"type":"string"}"#).unwrap();
        let mut g = CompiledGrammar::new(
            GrammarState::from_json_schema(schema),
            vec![b"\"".to_vec(), b"a".to_vec(), b"b".to_vec(), vec![]],
            vec![3],
            8,
        );
        assert!(g.advance_token(0));
        let p = g.walk_forced_spec_drafts(&[1, 2], 2);
        assert_eq!(p.is_forced, vec![false, false]);
        for &t in &p.tokens {
            assert!(g.advance_token(t));
        }
        assert!(g.unique_forced_span().is_empty());
        // Single-source-of-truth threshold: non_forced = 0, 1, 2, 3 all use CertHead (`logits_dirty = true`);
        // non_forced = 4 uses dense `lm_head_launch` (`logits_dirty = false`); certified_rounding forces dense!
        for nf in 0..=3 {
            assert!(
                guided_verify_uses_cert_head_953(nf, false, true, true),
                "nf={nf} must mark used_cert_head=true (#953)"
            );
        }
        assert!(!guided_verify_uses_cert_head_953(4, false, true, true));
        assert!(!guided_verify_uses_cert_head_953(3, true, true, true));
        assert!(guided_verify_uses_cert_head_953(0, true, false, false));
    }

    #[test]
    fn guided_row_masks_958_helper_and_overlap_gate_safety() {
        use crate::grammar::{CompiledGrammar, GrammarState, JsonSchema};
        // Overlap gate fires ONLY when all 4 invariants hold (existing 40/40 resident Graph hit + mode=2):
        assert!(can_overlap_guided_verify_958(true, true, true, true));
        assert!(!can_overlap_guided_verify_958(false, true, true, true)); // spill / slot!=0 / graph_failed
        assert!(!can_overlap_guided_verify_958(true, false, true, true)); // unguided / 0 resident
        assert!(!can_overlap_guided_verify_958(true, true, false, true)); // first capture / post-2048 clear
        assert!(!can_overlap_guided_verify_958(true, true, true, false)); // mode 0/1

        // Pure-state-semantics check: `build_guided_row_masks_958` does NOT advance `grammar` logical state
        // and produces bit-identical `(row_masks, forced_toks)` across repeated calls (Arm A == Arm B == Arm C)!
        let schema = JsonSchema::from_json_str(
            r#"{"type":"object","properties":{"a":{"type":"string"}},"required":["a"],"additionalProperties":false}"#,
        )
        .unwrap();
        let vocab = vec![
            b"{\"a\": \"".to_vec(),
            b"hi".to_vec(),
            b"\"}".to_vec(),
            vec![],
        ];
        let mut g_a = CompiledGrammar::new(
            GrammarState::from_json_schema(schema.clone()),
            vocab.clone(),
            vec![3],
            16,
        );
        let mut g_c =
            CompiledGrammar::new(GrammarState::from_json_schema(schema), vocab, vec![3], 16);
        let plan = g_a.walk_forced_spec_drafts(&[0, 1, 2, 3], 4);
        assert!(!plan.is_empty());
        let state_before = g_c.state().clone();
        let m_a = build_guided_row_masks_958(&plan, plan.tokens.len(), &mut g_a);
        let m_c = build_guided_row_masks_958(&plan, plan.tokens.len(), &mut g_c);
        assert_eq!(
            g_c.state(),
            &state_before,
            "build_guided_row_masks_958 must not advance logical grammar state"
        );
        assert_eq!(m_a.forced_toks, m_c.forced_toks);
        assert_eq!(m_a.row_masks.len(), m_c.row_masks.len());
        for (ra, rc) in m_a.row_masks.iter().zip(m_c.row_masks.iter()) {
            assert_eq!(
                ra.as_ref().map(|b| b.as_u32_slice()),
                rc.as_ref().map(|b| b.as_u32_slice())
            );
        }
    }

    #[test]
    fn guided_few_allowed_plan_extraction_and_abi_969() {
        use crate::grammar::AllowBitset;

        // 1. Exact C ABI layout matching `Q4FewAllowedPlan969` in `05_spec_verify_and_mask.cuh`
        assert_eq!(core::mem::size_of::<Q4FewAllowedPlan969>(), 2076);
        assert_eq!(core::mem::align_of::<Q4FewAllowedPlan969>(), 4);
        assert_eq!(core::mem::offset_of!(Q4FewAllowedPlan969, ids), 0);
        assert_eq!(core::mem::offset_of!(Q4FewAllowedPlan969, row_off), 2048);
        assert_eq!(core::mem::offset_of!(Q4FewAllowedPlan969, row_idx), 2066);

        let make_bs = |ids: &[usize]| {
            let mut bs = AllowBitset::new_empty(Q4_VOCAB);
            for &id in ids {
                bs.allow(id);
            }
            bs
        };

        // 2. Boundary counts: 0 -> None, 1 -> None, 2 -> Some, 64 -> Some, 65 -> None
        assert!(build_guided_few_allowed_plan_969(&[Some(make_bs(&[]))], 1, -1, 64).is_none());
        assert!(build_guided_few_allowed_plan_969(&[Some(make_bs(&[42]))], 1, -1, 64).is_none());
        let (p2, n2) =
            build_guided_few_allowed_plan_969(&[Some(make_bs(&[1000, 7]))], 1, -1, 64).unwrap();
        assert_eq!(n2, 1);
        assert_eq!(p2.row_idx[0], 0);
        assert_eq!(&p2.ids[0..2], &[7, 1000]); // strictly ascending!

        // 3. forbid_id reduces count 2 -> 1 -> MUST fail closed to None
        assert!(
            build_guided_few_allowed_plan_969(&[Some(make_bs(&[7, 1000]))], 1, 7, 64).is_none()
        );
        // forbid_id reduces count 3 -> 2 -> Some with forbid_id omitted
        let (pf, nf) =
            build_guided_few_allowed_plan_969(&[Some(make_bs(&[7, 1000, 248_000]))], 1, 1000, 64)
                .unwrap();
        assert_eq!(nf, 1);
        assert_eq!(&pf.ids[0..2], &[7, 248_000]);

        // 4. Exact T=64 passes, T+1=65 rejects, mixed forced (None) + non-forced preserves original row_idx
        let ids64: Vec<usize> = (0..64).map(|k| k * 37 + 3).collect();
        let ids65: Vec<usize> = (0..65).map(|k| k * 37 + 3).collect();
        let masks_ok = vec![
            None,
            Some(make_bs(&ids64)),
            None,
            Some(make_bs(&[5, 9, 13])),
        ];
        let (pm, nm) = build_guided_few_allowed_plan_969(&masks_ok, 4, -1, 64).unwrap();
        assert_eq!(nm, 2);
        assert_eq!(pm.row_idx[0], 1);
        assert_eq!(pm.row_idx[1], 3);
        assert_eq!((pm.row_off[0], pm.row_off[1], pm.row_off[2]), (0, 64, 67));
        assert_eq!(&pm.ids[64..67], &[5, 9, 13]);

        let masks_over = vec![Some(make_bs(&[5, 9])), Some(make_bs(&ids65))];
        assert!(build_guided_few_allowed_plan_969(&masks_over, 2, -1, 64).is_none());

        // 5. All-forced (`n_rows == 0`) or `b > 8` fails closed to None
        assert!(build_guided_few_allowed_plan_969(&[None, None], 2, -1, 64).is_none());
        let nine = vec![Some(make_bs(&[1, 2])); 9];
        assert!(build_guided_few_allowed_plan_969(&nine, 9, -1, 64).is_none());
    }

    #[test]
    fn guided_identical_window_mask_matcher_1019() {
        use crate::grammar::AllowBitset;

        let mut base = AllowBitset::new_empty(Q4_VOCAB);
        for id in [0usize, 17, 1023, 123_456, Q4_VOCAB - 1] {
            base.allow(id);
        }
        // 1. All 7 widths `b = 2..=8` match under mode 3 (Arm D), split cleanly between B (2..=3) & C (4..=8)
        for b in 2..=8 {
            let rows = vec![Some(base.clone()); b];
            assert!(match_guided_identical_window_mask_1019(&rows, b, -1, 0).is_none());
            assert_eq!(
                match_guided_identical_window_mask_1019(&rows, b, -1, 1).is_some(),
                (2..=3).contains(&b)
            );
            assert_eq!(
                match_guided_identical_window_mask_1019(&rows, b, -1, 2).is_some(),
                (4..=8).contains(&b)
            );
            assert!(match_guided_identical_window_mask_1019(&rows, b, -1, 3).is_some());
        }
        // b = 1 and b = 9 rejected
        assert!(match_guided_identical_window_mask_1019(&[Some(base.clone())], 1, -1, 3).is_none());
        let rows9 = vec![Some(base.clone()); 9];
        assert!(match_guided_identical_window_mask_1019(&rows9, 9, -1, 3).is_none());

        // 2. Single-bit difference in ANY row (including bonus row) MUST reject
        for b in [2usize, 4, 8] {
            for flip_row in 1..b {
                for bit_id in [0usize, 31, 32, 123_455, Q4_VOCAB - 2, Q4_VOCAB - 1] {
                    let mut rows = vec![Some(base.clone()); b];
                    let mut mod_bs = base.clone();
                    if mod_bs.is_allowed(bit_id) {
                        mod_bs.disallow(bit_id);
                    } else {
                        mod_bs.allow(bit_id);
                    }
                    rows[flip_row] = Some(mod_bs);
                    assert!(
                        match_guided_identical_window_mask_1019(&rows, b, -1, 3).is_none(),
                        "1-bit diff at row={flip_row} bit={bit_id} must reject"
                    );
                }
            }
            // Mixed forced row (`None`) at ANY position MUST reject
            for none_row in 0..b {
                let mut rows = vec![Some(base.clone()); b];
                rows[none_row] = None;
                assert!(match_guided_identical_window_mask_1019(&rows, b, -1, 3).is_none());
            }
        }

        // 3. Empty set, 1 allowed, and 2 allowed with 1 forbidden -> MUST reject
        let empty = AllowBitset::new_empty(Q4_VOCAB);
        assert!(match_guided_identical_window_mask_1019(
            &[Some(empty.clone()), Some(empty)],
            2,
            -1,
            3
        )
        .is_none());
        let mut one = AllowBitset::new_empty(Q4_VOCAB);
        one.allow(42);
        assert!(
            match_guided_identical_window_mask_1019(&[Some(one.clone()), Some(one)], 2, -1, 3)
                .is_none()
        );
        let mut two = AllowBitset::new_empty(Q4_VOCAB);
        two.allow(42);
        two.allow(99);
        assert!(match_guided_identical_window_mask_1019(
            &[Some(two.clone()), Some(two.clone())],
            2,
            42,
            3
        )
        .is_none());
        assert!(match_guided_identical_window_mask_1019(
            &[Some(two.clone()), Some(two)],
            2,
            100,
            3
        )
        .is_some());
    }
}

// Qwen4 tokenizer punctuation only. Repair a whitespace split after an opening
// array, or combine two punctuation pieces after a confident prefix. These
// are *drafts*: no token enters the history without target verification.
pub(crate) fn adjust_json_draft(
    cur: u32,
    history: &[u32],
    draft: &mut Vec<u32>,
    raw: &[(u32, f32)],
) {
    const ARRAY: u32 = crate::generated_spec::Q4_JSON_TOK_ARRAY_SSOT; // [
    const NEWLINE: u32 = crate::generated_spec::Q4_JSON_TOK_NEWLINE_SSOT;
    const SPACE: u32 = crate::generated_spec::Q4_JSON_TOK_SPACE_SSOT;
    const QUOTE_AFTER_SPACE: u32 = crate::generated_spec::Q4_JSON_TOK_QUOTE_AFTER_SPACE_SSOT;
    const KEY_AFTER_SPACE: u32 = crate::generated_spec::Q4_JSON_TOK_KEY_AFTER_SPACE_SSOT; // ' {"'
    const KEY_OPEN: u32 = crate::generated_spec::Q4_JSON_TOK_KEY_OPEN_SSOT; // '{"'
    const KEY_END: u32 = crate::generated_spec::Q4_JSON_TOK_KEY_END_SSOT; // '":'
    if cur == ARRAY && raw.len() >= 5 && raw[0].0 == NEWLINE && raw[0].1 >= 0.5 {
        let key = if raw[1].0 == SPACE && raw[2].0 == QUOTE_AFTER_SPACE {
            Some(3)
        } else if raw[1].0 == KEY_OPEN {
            Some(2)
        } else {
            None
        };
        if let Some(k) = key {
            if raw[k].1 > 0.70 && raw[k + 1].0 == KEY_END {
                draft.clear();
                draft.extend([NEWLINE, SPACE, KEY_AFTER_SPACE, raw[k].0, KEY_END]);
                return;
            }
        }
    }
    if !low_ir::mtp_json_compact_eligible_1116_ir(draft.len() as u64, raw.len() as u64) {
        return;
    }
    let Some(j) =
        (3..draft.len() - 1).find(|&j| raw[j].1 < 0.70 && raw[..j].iter().all(|p| p.1 > 0.95))
    else {
        return;
    };
    // A compact JSON record boundary can be a single token. Only propose the
    // compact form if the recent prefix has no space-prefixed delimiters.
    if draft[j] == 2069
        && draft[j + 1] == KEY_AFTER_SPACE
        && !history[history.len().saturating_sub(24)..]
            .iter()
            .any(|&t| matches!(t, QUOTE_AFTER_SPACE | KEY_AFTER_SPACE | 313 | 498))
    {
        draft[j] = 35607; // '},{"'
        draft.remove(j + 1);
    }
}

#[cfg(test)]
pub(crate) mod draft_spacing_tests {
    use super::adjust_json_draft;
    #[test]
    fn indentation_keeps_the_predicted_key_and_limits_width() {
        let mut draft = vec![198, 220];
        adjust_json_draft(
            58,
            &[],
            &mut draft,
            &[(198, 0.8), (220, 0.8), (328, 0.4), (42, 0.9), (763, 0.6)],
        );
        assert_eq!(draft, [198, 220, 5046, 42, 763]);
        let mut d = vec![198, 4754, 7];
        adjust_json_draft(
            58,
            &[],
            &mut d,
            &[(198, 0.8), (4754, 0.7), (7, 0.9), (763, 0.8), (123, 0.5)],
        );
        assert_eq!(d, [198, 220, 5046, 7, 763]);
    }
    #[test]
    fn preserve_spacing_unless_compact_and_confident() {
        let raw = [
            (13, 0.99),
            (14, 0.99),
            (15, 0.98),
            (2069, 0.65),
            (5046, 0.7),
            (25, 0.99),
        ];
        let mut d: Vec<_> = raw.iter().map(|p| p.0).collect();
        let orig = d.clone();
        adjust_json_draft(2, &[328], &mut d, &raw);
        assert_eq!(d, orig);
        adjust_json_draft(2, &[], &mut d, &raw[..3]);
        assert_eq!(d, orig);
        adjust_json_draft(2, &[], &mut d, &raw);
        assert_eq!(d, [13, 14, 15, 35607, 25]);
    }
}

// The engine owns one set of events. Its request reset clears only the feedback.
pub(crate) struct OnlineSpec {
    pub(crate) feed: Feedback,
    pub(crate) events: [usize; 4],
    pub(crate) ctx: std::sync::Arc<CudaContextHandle>,
}
impl OnlineSpec {
    pub(crate) fn new(ctx: std::sync::Arc<CudaContextHandle>) -> Self {
        Self {
            feed: Feedback::default(),
            events: [0; 4],
            ctx,
        }
    }
    pub(crate) fn reset(&mut self) {
        self.feed = Feedback::default();
    }
    pub(crate) fn mark(&mut self, i: usize) -> Result<(), String> {
        unsafe {
            if self.events[i] == 0 {
                let mut ev = std::ptr::null_mut();
                check_cu(
                    (self.ctx.api.cuEventCreate)(&mut ev, 0),
                    "spec timing create",
                )?;
                self.events[i] = ev as usize;
            }
            check_cu(
                (self.ctx.api.cuEventRecord)(
                    self.events[i] as *mut c_void,
                    self.ctx.compute_stream,
                ),
                "spec timing record",
            )?;
        }
        Ok(())
    }
    pub(crate) fn elapsed(&self, a: usize, b: usize) -> Result<f32, String> {
        let mut ms = 0.;
        unsafe {
            check_cu(
                (self.ctx.api.cuEventSynchronize)(self.events[b] as *mut c_void),
                "spec timing wait",
            )?;
            let elapsed = self
                .ctx
                .api
                .cuEventElapsedTime
                .ok_or_else(|| "CUDA event timing unavailable".to_owned())?;
            check_cu(
                elapsed(
                    &mut ms,
                    self.events[a] as *mut c_void,
                    self.events[b] as *mut c_void,
                ),
                "spec timing elapsed",
            )?;
        }
        Ok(ms * 1000.)
    }
}
impl Drop for OnlineSpec {
    fn drop(&mut self) {
        for &ev in &self.events {
            if ev != 0 {
                unsafe {
                    let _ = (self.ctx.api.cuEventDestroy_v2)(ev as *mut c_void);
                }
            }
        }
    }
}
// All times in microseconds. A new controller is constructed for each request.
#[derive(Clone, Copy)]
pub(crate) struct Feedback {
    pub(crate) steps: f32,
    pub(crate) us: f32,
    pub(crate) tokens: f32,
    pub(crate) rows: f32,
    pub(crate) accepts: f32,
    pub(crate) cost: f32,
    pub(crate) m: f32,
    pub(crate) a: f32,
    pub(crate) idle: usize,
}
impl Default for Feedback {
    fn default() -> Self {
        Self {
            steps: 6.,
            us: 7. * 6800.,
            tokens: 15.,
            rows: 18.,
            accepts: 9.,
            cost: 510.,
            m: 2500.,
            a: 600.,
            idle: 0,
        }
    }
}
#[derive(Clone, Copy)]
pub(crate) struct Action {
    // Call MTP below mt. dc/ac/mc gate cumulative mass on the primary,
    // alternate and MTP chains, respectively. Width includes the anchor.
    pub(crate) mt: f32,
    pub(crate) dc: f32,
    pub(crate) ac: f32,
    pub(crate) mc: f32,
    pub(crate) width: usize,
    pub(crate) k: usize,
}
impl Feedback {
    pub(crate) fn choose(&self) -> Action {
        let cold = self.m < 0.;
        let hit = self.accepts / self.rows.max(1.);
        let width = low_ir::mtp_feedback_width_1116_ir(cold, hit < 0.35, hit <= 0.56) as usize;
        let mut dc: f32 = if cold {
            0.44
        } else if hit < 0.44 {
            0.25
        } else {
            0.34
        };
        let mut ac: f32 = if self.a < 0. {
            0.36
        } else if cold {
            0.24
        } else {
            0.18
        };
        let mut mc: f32 = if cold { 0.30 } else { 0.26 };
        let mut mt: f32 = if low_ir::mtp_feedback_backoff_active_1116_ir(cold, self.idle as u64) {
            0.
        } else {
            0.8
        };
        // Amortized fixed cost in microseconds per emitted token.
        let tax = 5000. * self.steps / self.tokens;
        if (2650.0..2900.0).contains(&tax) && hit >= 0.42 {
            dc = dc.min(0.22);
            mt = mt.max(0.60);
            ac = ac.min(0.20);
            mc = mc.min(0.18);
        }
        if tax < 2650. && hit >= 0.54 {
            dc = 0.40;
            mt = mt.max(0.15);
            ac = 0.28;
            mc = 0.26;
        }
        Action {
            mt,
            dc,
            ac,
            mc,
            width,
            k: 7,
        }
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn update(
        &mut self,
        n: usize,
        h: [usize; 3],
        unique: [usize; 3],
        call: bool,
        side: bool,
        us: f32,
        mtp: f32,
    ) {
        let span = 3.0;
        // Avoid changing a decision on small timing differences.
        let rate = ((self.us / self.tokens) / 500.).round() * 500.;
        let price = (self.cost / 250.).round().max(1.) * 250.;
        let mtp = if call {
            (mtp.clamp(200., 900.) / 200.).round() * 200.
        } else {
            0.
        };
        let acc = *h.iter().max().unwrap();
        // Credit only the extra accepted prefix. Charge only nonshared rows.
        let value = |j: usize| {
            let extra = low_ir::mtp_feedback_extra_acc_1116_ir(
                h[j] as u64,
                h[(j + 1) % 3] as u64,
                h[(j + 2) % 3] as u64,
            ) as usize;
            (extra as f32) * rate - price * (unique[j] as f32)
        };
        if call {
            self.m =
                (self.m * (1. - 1. / span) + value(2) - mtp.clamp(80., 900.)).clamp(-3200., 7500.);
        }
        self.idle = low_ir::mtp_feedback_next_idle_1116_ir(call, self.idle as u64) as usize;
        if side {
            self.a = (self.a * 0.91 + value(1)).clamp(-3500., 5600.);
        }
        let keep = 0.93;
        self.steps = self.steps * keep + 1.;
        self.us = self.us * keep + us.clamp(3800., 11000.);
        self.tokens = self.tokens * keep + (acc + 1) as f32;
        self.rows = self.rows * keep + n as f32;
        self.accepts = self.accepts * keep + acc as f32;
        if low_ir::mtp_feedback_cost_sample_ok_1116_ir(n as u64) {
            let sample = ((us - mtp - 5800.) / (n - 1) as f32).clamp(300., 800.);
            self.cost = self.cost * 0.94 + sample * 0.06;
        }
    }
}
pub(crate) fn route_unique(chains: &[Vec<(u32, f32)>; 3], lens: [usize; 3]) -> [usize; 3] {
    std::array::from_fn(|j| {
        let common = (0..3)
            .filter(|&k| j != k)
            .map(|k| {
                chains[j]
                    .iter()
                    .zip(&chains[k])
                    .take(lens[k])
                    .take_while(|(a, b)| a.0 == b.0)
                    .count()
            })
            .max()
            .unwrap_or(0);
        low_ir::mtp_route_unique_len_1116_ir(lens[j] as u64, common as u64) as usize
    })
}
// Insert shared prefixes only once. The highest-scoring route is emitted last.
#[derive(Default)]
pub(crate) struct SelectNode {
    pub(crate) tok: u32,
    pub(crate) children: Vec<usize>,
}
pub(crate) fn select_dfs(
    nodes: &[SelectNode],
    node: usize,
    from: i32,
    level: usize,
    out: &mut Vec<u32>,
    parent: &mut [i32; Q4_VERIFY_MAX_B],
    depth: &mut [usize; Q4_VERIFY_MAX_B],
) {
    let idx = out.len();
    parent[idx] = from;
    depth[idx] = level;
    out.push(nodes[node].tok);
    for &c in nodes[node].children.iter().rev() {
        select_dfs(nodes, c, idx as i32, level + 1, out, parent, depth);
    }
}
pub(crate) fn select_tree(
    root: u32,
    chains: &[Vec<(u32, f32)>; 3],
    cutoff: [f32; 3],
    cap: usize,
    width: usize,
) -> (
    Vec<u32>,
    [i32; Q4_VERIFY_MAX_B],
    [usize; Q4_VERIFY_MAX_B],
    [usize; 3],
) {
    let width = low_ir::mtp_select_tree_clamp_width_1116_ir(width as u64) as usize;
    let mut nodes = Vec::with_capacity(width);
    nodes.push(SelectNode {
        tok: root,
        children: Vec::new(),
    });
    let mut opts = Vec::with_capacity(16);
    for (h, chain) in chains.iter().enumerate() {
        let same_first = chains[2]
            .first()
            .zip(chains[0].first())
            .is_some_and(|(m, d)| m.0 == d.0);
        if low_ir::mtp_select_tree_skip_alt_1116_ir(h as u64, same_first, same_first) {
            continue;
        }
        let mut prob = 1.0;
        for (j, &(tok, cf)) in chain.iter().take(cap).enumerate() {
            if !cf.is_finite() {
                break;
            }
            prob *= cf.clamp(0., 1.);
            let cutoff = if low_ir::mtp_select_tree_use_min_cutoff_1116_ir(h as u64, j as u64) {
                cutoff[h].min(0.26)
            } else {
                cutoff[h]
            };
            if prob < cutoff {
                break;
            }
            opts.push((prob, h, j, tok));
        }
    }
    opts.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut cursor = [0usize; 3];
    let mut lens = [0usize; 3];
    for (_, h, j, tok) in opts {
        let prev = cursor[h];
        let idx = if let Some(&old) = nodes[prev]
            .children
            .iter()
            .find(|&&ix| nodes[ix].tok == tok)
        {
            old
        } else {
            if !low_ir::mtp_select_tree_can_add_node_1116_ir(nodes.len() as u64, width as u64) {
                break;
            }
            let new = nodes.len();
            nodes.push(SelectNode {
                tok,
                children: Vec::new(),
            });
            nodes[prev].children.push(new);
            new
        };
        lens[h] = j + 1;
        cursor[h] = idx;
    }
    let mut tokens = Vec::with_capacity(nodes.len());
    let mut parent = [-1; Q4_VERIFY_MAX_B];
    let mut depth = [0usize; Q4_VERIFY_MAX_B];
    select_dfs(&nodes, 0, -1, 0, &mut tokens, &mut parent, &mut depth);
    (tokens, parent, depth, lens)
}

#[test]
pub(crate) fn adaptive_q6_deduplicates_prefixes_and_bounds_tree_width() {
    let chains = [
        vec![(1, 0.7), (2, 0.8), (3, 0.7)],
        vec![(4, 0.4)],
        vec![(1, 0.9), (5, 0.5)],
    ];
    let (t, p, d, l) = select_tree(9, &chains, [0.1; 3], 7, 8);
    assert_eq!(l, [3, 0, 2]);
    assert_eq!(route_unique(&chains, l), [2, 0, 1]);
    assert_eq!(t.iter().filter(|&&id| id == 1).count(), 1);
    assert!(WeaverTreePlan::pack_plan(t, p, d, 1).is_some());
    for w in 1..=8 {
        let (t, _, d, _) = select_tree(9, &chains, [0.1; 3], 2, w);
        assert!(t.len() <= w && d.iter().all(|&x| x <= 2));
    }
    let invalid = [vec![(1, f32::NAN)], vec![], vec![]];
    assert_eq!(select_tree(9, &invalid, [0.; 3], 7, 8).0, vec![9]);
}
#[test]
pub(crate) fn adaptive_q6_backs_off_then_retries_unprofitable_mtp() {
    let mut feed = Feedback::default();
    for _ in 0..6 {
        feed.update(6, [0; 3], [2; 3], true, true, 8000., 800.);
    }
    assert_eq!(feed.choose().mt, 0.);
    assert_eq!(feed.choose().width, 4);
    for _ in 0..7 {
        feed.update(3, [0; 3], [1, 2, 0], false, true, 6000., 0.);
    }
    assert!(feed.choose().mt > 0.);
}

#[cfg(test)]
#[test]
pub(crate) fn test_1366_checked_verify_k_keep_fail_closed() {
    assert_eq!(
        Qwen4GpuEngine::checked_verify_k_keep_1366(0, 8, 0, 4096).unwrap(),
        0
    );
    assert_eq!(
        Qwen4GpuEngine::checked_verify_k_keep_1366(1, 1, 0, 4096).unwrap(),
        1
    );
    assert_eq!(
        Qwen4GpuEngine::checked_verify_k_keep_1366(8, 8, 4088, 4096).unwrap(),
        8
    );
    assert!(
        Qwen4GpuEngine::checked_verify_k_keep_1366(9, 8, 0, 4096).is_err(),
        "k_keep > draft_len must fail closed"
    );
    assert!(
        Qwen4GpuEngine::checked_verify_k_keep_1366(8, 8, 4089, 4096).is_err(),
        "pos + k_keep > max_ctx must fail closed"
    );
}
