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
use crate::generated_spec::{Q4_MTP_COMMIT_CHUNK_SSOT, Q4_VERIFY_MAX_B_SSOT, Q4_VOCAB_1336_SSOT};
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
        let n_layers = layers.len();
        let n_gdn = layers
            .iter()
            .filter(|l| matches!(l.attn, AttnLayerGpu::Gdn { .. }))
            .count();
        let n_qsa = n_layers.saturating_sub(n_gdn);
        let rb_meta_len = low_ir::gdn_qsa_rb_meta_len_ir(n_layers as u64, n_qsa as u64) as usize;
        let mut gdn_conv0 = Vec::with_capacity(n_gdn);
        let mut gdn_ssm0 = Vec::with_capacity(n_gdn);
        let mut saved_qkv_in = Vec::with_capacity(n_gdn);
        let mut saved_qkv_norm = Vec::with_capacity(n_gdn);
        let mut saved_a = Vec::with_capacity(n_gdn);
        let mut saved_b = Vec::with_capacity(n_gdn);
        let mut qsa_idx_ring0 = Vec::with_capacity(n_qsa);
        let mut saved_idx_proj = Vec::with_capacity(n_qsa);
        let mut alt_idx_block_k = Vec::with_capacity(n_qsa);
        let mut rb_meta_host = vec![0u64; rb_meta_len];
        let mut rb_gdn0_host = vec![0u64; n_gdn * 6];
        let mut rb_gdn1_host = vec![0u64; n_gdn * 6];
        let mut gi = 0usize;
        let mut qi = 0usize;
        for l in layers.iter() {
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
                    rb_meta_host[(n_gdn + qi) * 4] = ip.ptr;
                    rb_meta_host[(n_gdn + qi) * 4 + 1] = r0.ptr;
                    rb_meta_host[(n_gdn + qi) * 4 + 2] = low_ir::q4_vf_select_u64_1366_ir(
                        index_qk_proj.is_some(),
                        idx_raw_k_ring.ptr,
                        0,
                    );
                    rb_meta_host[(n_gdn + qi) * 4 + 3] = match k_scales.as_ref() {
                        None => 0u64,
                        Some(_) if k_cache.byte_len == max_ctx * 2 * 128 => 2u64,
                        Some(_) => 1u64,
                    };
                    let q_ent = |j: u64| {
                        low_ir::gdn_qsa_rb_meta_qsa_entry_1771_ir(n_layers as u64, qi as u64, j)
                            as usize
                    };
                    rb_meta_host[q_ent(0)] = k_cache.ptr;
                    rb_meta_host[q_ent(1)] = v_cache.ptr;
                    rb_meta_host[q_ent(2)] = k_scales.as_ref().map_or(0, |b| b.ptr);
                    rb_meta_host[q_ent(3)] = v_scales.as_ref().map_or(0, |b| b.ptr);
                    rb_meta_host[q_ent(4)] = low_ir::q4_vf_select_u64_1366_ir(
                        index_qk_proj.is_some(),
                        idx_block_k.ptr,
                        0,
                    );
                    rb_meta_host[q_ent(5)] = ab.ptr;
                    qsa_idx_ring0.push(r0);
                    saved_idx_proj.push(ip);
                    alt_idx_block_k.push(ab);
                    qi += 1;
                }
            }
        }
        rb_meta_host[n_layers * 4 + 2] = layers
            .get(1)
            .and_then(|l| l.ple.as_ref())
            .map_or(0, |p| p.conv_hist4.ptr);
        for (si, ps) in ple_snaps.iter().take(Q4_VERIFY_MAX_B_SSOT).enumerate() {
            rb_meta_host[(n_layers + 1) * 4 + si] = ps.ptr;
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
        let mut metas_init = [0i32; 128];
        metas_init[120] = n_gdn as i32;
        metas_init[121] = n_layers as i32;
        let metas_init_bytes: &[u8] =
            unsafe { core::slice::from_raw_parts(metas_init.as_ptr().cast::<u8>(), 128 * 4) };
        let d_metas_packed = DeviceBuf::from_host_bytes(ctx, metas_init_bytes)?;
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
        if explicit_path.is_none() && self.num_layers != Q4_LAYERS {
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
        self.retain_or_release_bevy_cache_on_drafter_load_1664b()?;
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
}

#[path = "mtp_spec_step.rs"]
pub(crate) mod mtp_spec_step;
pub(crate) use mtp_spec_step::*;
#[path = "mtp_verify.rs"]
pub(crate) mod mtp_verify;
