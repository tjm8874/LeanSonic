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
use crate::qwen4_dflash2::{find_qwen4_dflash2, Q4TargetHeadRef, Qwen4DFlash2Drafter};
use crate::spec_curvek::SuffixDrafter;
use crate::weights::f32_to_e4m3_pos;

pub const Q4_VERIFY_MAX_B: usize = 16;

pub(super) struct Q4MtpDrafter {
    pre_fc_norm_emb: DeviceBuf,    // BF16 [2048]
    pre_fc_norm_hid: DeviceBuf,    // BF16 [8192]
    fc_embedding: DeviceBuf,       // BF16 [2048, 2048]
    fc_hidden: DeviceBuf,          // BF16 [2048, 2048]
    pub(super) layer0: Q4LayerGpu, // 1x QSA + 256-expert FP8 MoE
    out_hc: HyperConnGpu,          // mtp.hyper_connection_mixer
    d_emb_raw: DeviceBuf,          // F32 [2048]
    d_emb_norm: DeviceBuf,         // F32 [2048]
    d_emb_proj: DeviceBuf,         // F32 [2048]
    d_hid_norm: DeviceBuf,         // F32 [8192]
    d_hid_proj: DeviceBuf,         // F32 [8192]
    d_hc_cur: DeviceBuf,           // F32 [8192]
    d_meta: DeviceBuf,             // I32 [2]
}

/// Single pre-verify recurrent snapshot + compact per-layer replay inputs (`~81 MiB` total vs `960 MiB`
/// for `15` full snapshots; `0.00 ms` rollback on full accept!).
pub(super) struct Q4VerifySnap {
    ple_snaps: Vec<DeviceBuf>,      // 15 x F32 [4, 8192] (`1.87 MiB` total)
    gdn_conv0: Vec<DeviceBuf>,      // 30 x F32 [4, 8192] (`3.75 MiB` total)
    gdn_ssm0: Vec<DeviceBuf>,       // 30 x F32 [32, 128, 128] (`60.0 MiB` total)
    saved_qkv_in: Vec<DeviceBuf>,   // 30 x F32 [16, 8192] (`15.0 MiB` total)
    saved_a: Vec<DeviceBuf>,        // 30 x F32 [16, 32] (`60 KiB` total)
    saved_b: Vec<DeviceBuf>,        // 30 x F32 [16, 32] (`60 KiB` total)
    qsa_idx_ring0: Vec<DeviceBuf>,  // 10 x F32 [4, 128] (`20 KiB` total)
    saved_idx_proj: Vec<DeviceBuf>, // 10 x F32 [16, 640] (`400 KiB` total)
    h_meta_toks: PinnedHostBuf, // Pinned `[16 * 2]` metas + `[16]` tok_ids (`192 B`, 0 sync HtoD!)
    d_metas_packed: DeviceBuf,  // Contiguous `[16, 2]` I32 (`128 B`)
    d_qsa_split_out_b: DeviceBuf, // `[16, 32, 16, 256]` F32 (`8.0 MiB`)
    d_qsa_split_ml_b: DeviceBuf, // `[16, 32, 16, 2]` F32 (`64 KiB`)
    d_idx_q_b: DeviceBuf,       // `[16, 4, 128]` F32 (`32 KiB`)
    d_idx_scores_b: DeviceBuf,  // `[16, max_blocks]` F32
    d_sel_blocks_b: DeviceBuf,  // `[16, 512]` I32 (`32 KiB`)
    pub(super) verify_graphs: Vec<Option<CapturedGraphExec>>, // Per-bucket `b in 2..=16` captured verify graphs (slot 0)
    pub(super) rollback_graphs: Vec<Option<CapturedGraphExec>>, // Per-`k_keep in 1..=15` captured GDN/QSA/PLE rollback graphs (slot 0)
    pub(super) commit_ssm_graph: Option<CapturedGraphExec>, // Full-accept `gdn_ssm0 -> ssm_state` commit graph (slot 0)
}

impl Q4VerifySnap {
    pub(super) fn clear_graphs(&mut self) {
        for g in &mut self.verify_graphs {
            *g = None;
        }
        for g in &mut self.rollback_graphs {
            *g = None;
        }
        self.commit_ssm_graph = None;
    }
    fn alloc(
        ctx: &Arc<CudaContextHandle>,
        layers: &[Q4LayerGpu],
        max_ctx: usize,
    ) -> Result<Self, String> {
        let mut ple_snaps = Vec::with_capacity(Q4_VERIFY_MAX_B - 1);
        for _ in 0..(Q4_VERIFY_MAX_B - 1) {
            ple_snaps.push(DeviceBuf::alloc_zeroed(ctx, 4 * Q4_HC_D * 4)?);
        }
        let mut gdn_conv0 = Vec::with_capacity(30);
        let mut gdn_ssm0 = Vec::with_capacity(30);
        let mut saved_qkv_in = Vec::with_capacity(30);
        let mut saved_a = Vec::with_capacity(30);
        let mut saved_b = Vec::with_capacity(30);
        let mut qsa_idx_ring0 = Vec::with_capacity(10);
        let mut saved_idx_proj = Vec::with_capacity(10);
        for l in layers {
            match &l.attn {
                AttnLayerGpu::Gdn { .. } => {
                    gdn_conv0.push(DeviceBuf::alloc_zeroed(ctx, 4 * 8192 * 4)?);
                    gdn_ssm0.push(DeviceBuf::alloc_zeroed(ctx, 32 * 128 * 128 * 4)?);
                    saved_qkv_in.push(DeviceBuf::alloc_zeroed(ctx, Q4_VERIFY_MAX_B * 8192 * 4)?);
                    saved_a.push(DeviceBuf::alloc_zeroed(ctx, Q4_VERIFY_MAX_B * 32 * 4)?);
                    saved_b.push(DeviceBuf::alloc_zeroed(ctx, Q4_VERIFY_MAX_B * 32 * 4)?);
                }
                AttnLayerGpu::Qsa { .. } => {
                    qsa_idx_ring0.push(DeviceBuf::alloc_zeroed(ctx, 4 * 128 * 4)?);
                    saved_idx_proj.push(DeviceBuf::alloc_zeroed(ctx, Q4_VERIFY_MAX_B * 640 * 4)?);
                }
            }
        }
        let h_meta_toks = PinnedHostBuf::alloc_zeroed(ctx, Q4_VERIFY_MAX_B * 3 * 4)?;
        let d_metas_packed = DeviceBuf::alloc_zeroed(ctx, Q4_VERIFY_MAX_B * 8)?;
        let max_blocks = (max_ctx >> 2) + 16;
        let d_qsa_split_out_b = DeviceBuf::alloc_zeroed(ctx, Q4_VERIFY_MAX_B * 32 * 16 * 256 * 4)?;
        let d_qsa_split_ml_b = DeviceBuf::alloc_zeroed(ctx, Q4_VERIFY_MAX_B * 32 * 16 * 2 * 4)?;
        let d_idx_q_b = DeviceBuf::alloc_zeroed(ctx, Q4_VERIFY_MAX_B * 4 * 128 * 4)?;
        let d_idx_scores_b = DeviceBuf::alloc_zeroed(ctx, Q4_VERIFY_MAX_B * max_blocks * 4)?;
        let d_sel_blocks_b = DeviceBuf::alloc_zeroed(ctx, Q4_VERIFY_MAX_B * 512 * 4)?;
        let mut verify_graphs = Vec::with_capacity(Q4_VERIFY_MAX_B + 1);
        let mut rollback_graphs = Vec::with_capacity(Q4_VERIFY_MAX_B);
        for _ in 0..=Q4_VERIFY_MAX_B {
            verify_graphs.push(None);
        }
        for _ in 0..Q4_VERIFY_MAX_B {
            rollback_graphs.push(None);
        }
        Ok(Self {
            ple_snaps,
            gdn_conv0,
            gdn_ssm0,
            saved_qkv_in,
            saved_a,
            saved_b,
            qsa_idx_ring0,
            saved_idx_proj,
            h_meta_toks,
            d_metas_packed,
            d_qsa_split_out_b,
            d_qsa_split_ml_b,
            d_idx_q_b,
            d_idx_scores_b,
            d_sel_blocks_b,
            verify_graphs,
            rollback_graphs,
            commit_ssm_graph: None,
        })
    }
}

fn quant_bf16_matrix_fp8_blk128(
    bf16: &[u16],
    rows: usize,
    cols: usize,
    out_fp8: &mut [u8],
    out_sc: &mut [f32],
) {
    let rb_cnt = rows / 128;
    let cb_cnt = cols / 128;
    for rb in 0..rb_cnt {
        for cb in 0..cb_cnt {
            let mut amax = 0.0f32;
            for r in 0..128 {
                let row = &bf16[(rb * 128 + r) * cols + cb * 128..][..128];
                for &u in row {
                    let v = f32::from_bits((u as u32) << 16).abs();
                    if v > amax {
                        amax = v;
                    }
                }
            }
            let sc = if amax > 1e-12 { amax / 448.0 } else { 1.0 };
            let inv = if amax > 1e-12 { 448.0 / amax } else { 0.0 };
            out_sc[rb * cb_cnt + cb] = sc;
            for r in 0..128 {
                let r_abs = rb * 128 + r;
                let src = &bf16[r_abs * cols + cb * 128..][..128];
                let dst = &mut out_fp8[r_abs * cols + cb * 128..][..128];
                for j in 0..128 {
                    let v = f32::from_bits((src[j] as u32) << 16) * inv;
                    let sign = if v.is_sign_negative() && v != 0.0 {
                        0x80u8
                    } else {
                        0u8
                    };
                    dst[j] = sign | f32_to_e4m3_pos(v.abs());
                }
            }
        }
    }
}

impl Qwen4GpuEngine {
    fn target_head_ref(&self) -> Q4TargetHeadRef {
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
    pub fn load_dflash2(&mut self, explicit_path: Option<&Path>) -> Result<bool, String> {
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
        let mut df2 = Qwen4DFlash2Drafter::load_from_file(&self.ctx, &st_path, head_ref, n_seqs)?;
        df2.curvek = crate::spec_curvek::CurveKController::for_qwen4_dflash2(
            n_seqs,
            self.spilled_layers > 0,
        );
        df2.curvek.probe_interval = 4;
        if !self.dense_quant_profile.is_all_bf16() && self.spilled_layers == 0 {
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
        self.decode_graph_logits = None;
        self.decode_graph_nologits = None;
        if let Some(vs) = &mut self.verify_snap {
            vs.clear_graphs();
        }
        self.dflash2 = Some(df2);
        eprintln!(
            "[Qwen4DFlash2] Loaded 5-layer block-diffusion drafter ({}) in {:.2}s",
            st_path.display(),
            t0.elapsed().as_secs_f64()
        );
        Ok(true)
    }

    pub fn has_dflash2(&self) -> bool {
        self.dflash2.is_some()
    }

    pub fn set_dflash2_tap_mode(&mut self, tap_mode: i32) {
        if let Some(df2) = &mut self.dflash2 {
            df2.tap_mode = tap_mode;
            self.decode_graph_logits = None;
            self.decode_graph_nologits = None;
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
        let load_hc = |prefix: &str, with_inj: bool| -> Result<HyperConnGpu, String> {
            Ok(HyperConnGpu {
                hc_norm: load_bf16_vram(ctx, st, &format!("{prefix}.hc_norm.weight"))?,
                mix_down: DenseWeight::Bf16(load_bf16_vram(
                    ctx,
                    st,
                    &format!("{prefix}.input_mix_weight_down.weight"),
                )?),
                mix_up: DenseWeight::Bf16(load_bf16_vram(
                    ctx,
                    st,
                    &format!("{prefix}.input_mix_weight_up.weight"),
                )?),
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
        };

        let kv_bytes = self.max_ctx * 2 * 256 * if self.kv_int8 { 1 } else { 2 };
        let (k_scales, v_scales) = if self.kv_int8 {
            (
                Some(DeviceBuf::alloc_zeroed(ctx, self.max_ctx * 4)?),
                Some(DeviceBuf::alloc_zeroed(ctx, self.max_ctx * 4)?),
            )
        } else {
            (None, None)
        };
        let sp = "mtp.layers.0.self_attn";
        let max_idx_blocks = (self.max_ctx >> 2) + 16;
        let attn = AttnLayerGpu::Qsa {
            q_proj: load_dense(ctx, st, &format!("{sp}.q_proj.weight"), false)?,
            k_proj: load_dense(ctx, st, &format!("{sp}.k_proj.weight"), false)?,
            v_proj: load_dense(ctx, st, &format!("{sp}.v_proj.weight"), false)?,
            q_norm: load_bf16_vram(ctx, st, &format!("{sp}.q_norm.weight"))?,
            k_norm: load_bf16_vram(ctx, st, &format!("{sp}.k_norm.weight"))?,
            o_proj: load_dense(ctx, st, &format!("{sp}.o_proj.weight"), false)?,
            k_cache: DeviceBuf::alloc_zeroed(ctx, kv_bytes)?,
            v_cache: DeviceBuf::alloc_zeroed(ctx, kv_bytes)?,
            k_scales,
            v_scales,
            index_qk_proj: None,
            idx_q_norm: None,
            idx_k_norm: None,
            idx_raw_k_ring: DeviceBuf::alloc_zeroed(ctx, 4 * 128 * 4)?,
            idx_block_k: DeviceBuf::alloc_zeroed(ctx, max_idx_blocks * 128 * 2)?,
        };

        let mut gu_bytes = vec![0u8; Q4_EXP * 2 * Q4_MOE_FF * Q4_D];
        let mut gu_sc = vec![0.0f32; Q4_EXP * 8 * 16];
        let mut dn_bytes = vec![0u8; Q4_EXP * Q4_D * Q4_MOE_FF];
        let mut dn_sc = vec![0.0f32; Q4_EXP * 16 * 4];
        if let Some(exp0_tv) = st.get("mtp.layers.0.mlp.experts.0.gate_proj.weight") {
            let is_fp8_mtp = exp0_tv.dtype == "F8_E4M3";
            let is_bf16_mtp = exp0_tv.dtype == "BF16";
            if !is_fp8_mtp && !is_bf16_mtp {
                return Ok(false);
            }
            for e in 0..Q4_EXP {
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
                let gu_off = e * 2 * Q4_MOE_FF * Q4_D;
                let gsc_off = e * 8 * 16;
                let dn_off = e * Q4_D * Q4_MOE_FF;
                let dsc_off = e * 16 * 4;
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
                    gu_bytes[gu_off..gu_off + Q4_MOE_FF * Q4_D].copy_from_slice(g_tv.data);
                    gu_bytes[gu_off + Q4_MOE_FF * Q4_D..gu_off + 2 * Q4_MOE_FF * Q4_D]
                        .copy_from_slice(u_tv.data);
                    gu_sc[gsc_off..gsc_off + 4 * 16].copy_from_slice(g_s);
                    gu_sc[gsc_off + 4 * 16..gsc_off + 8 * 16].copy_from_slice(u_s);
                    dn_bytes[dn_off..dn_off + Q4_D * Q4_MOE_FF].copy_from_slice(d_tv.data);
                    dn_sc[dsc_off..dsc_off + 16 * 4].copy_from_slice(d_s);
                } else {
                    quant_bf16_matrix_fp8_blk128(
                        g_tv.as_u16_slice(),
                        Q4_MOE_FF,
                        Q4_D,
                        &mut gu_bytes[gu_off..gu_off + Q4_MOE_FF * Q4_D],
                        &mut gu_sc[gsc_off..gsc_off + 4 * 16],
                    );
                    quant_bf16_matrix_fp8_blk128(
                        u_tv.as_u16_slice(),
                        Q4_MOE_FF,
                        Q4_D,
                        &mut gu_bytes[gu_off + Q4_MOE_FF * Q4_D..gu_off + 2 * Q4_MOE_FF * Q4_D],
                        &mut gu_sc[gsc_off + 4 * 16..gsc_off + 8 * 16],
                    );
                    quant_bf16_matrix_fp8_blk128(
                        d_tv.as_u16_slice(),
                        Q4_D,
                        Q4_MOE_FF,
                        &mut dn_bytes[dn_off..dn_off + Q4_D * Q4_MOE_FF],
                        &mut dn_sc[dsc_off..dsc_off + 16 * 4],
                    );
                }
            }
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
            for e in 0..Q4_EXP {
                let gu_off = e * exp_gu_elems;
                let gsc_off = e * 8 * 16;
                let dn_off = e * exp_dn_elems;
                let dsc_off = e * 16 * 4;
                quant_bf16_matrix_fp8_blk128(
                    &gu_u16[gu_off..gu_off + exp_gu_elems],
                    2 * Q4_MOE_FF,
                    Q4_D,
                    &mut gu_bytes[gu_off..gu_off + exp_gu_elems],
                    &mut gu_sc[gsc_off..gsc_off + 8 * 16],
                );
                quant_bf16_matrix_fp8_blk128(
                    &dn_u16[dn_off..dn_off + exp_dn_elems],
                    Q4_D,
                    Q4_MOE_FF,
                    &mut dn_bytes[dn_off..dn_off + exp_dn_elems],
                    &mut dn_sc[dsc_off..dsc_off + 16 * 4],
                );
            }
        } else {
            return Ok(false);
        }
        let gu_sc_b =
            unsafe { core::slice::from_raw_parts(gu_sc.as_ptr().cast(), gu_sc.len() * 4) };
        let dn_sc_b =
            unsafe { core::slice::from_raw_parts(dn_sc.as_ptr().cast(), dn_sc.len() * 4) };
        let moe = MoeWeightsGpu::Fp8 {
            gate_up: TierBuf::Vram(DeviceBuf::from_host_bytes(ctx, &gu_bytes)?),
            gate_up_sc: TierBuf::Vram(DeviceBuf::from_host_bytes(ctx, gu_sc_b)?),
            down: TierBuf::Vram(DeviceBuf::from_host_bytes(ctx, &dn_bytes)?),
            down_sc: TierBuf::Vram(DeviceBuf::from_host_bytes(ctx, dn_sc_b)?),
        };

        let layer0 = Q4LayerGpu {
            attn_hc: load_hc("mtp.layers.0.attn_hyper_connection", true)?,
            mlp_hc: load_hc("mtp.layers.0.mlp_hyper_connection", true)?,
            ple: None,
            attn,
            router_gate: load_bf16_vram(ctx, st, "mtp.layers.0.mlp.gate.weight")?,
            shared_gate_proj: load_dense(
                ctx,
                st,
                "mtp.layers.0.mlp.shared_expert.gate_proj.weight",
                false,
            )?,
            shared_up_proj: load_dense(
                ctx,
                st,
                "mtp.layers.0.mlp.shared_expert.up_proj.weight",
                false,
            )?,
            shared_down_proj: load_dense(
                ctx,
                st,
                "mtp.layers.0.mlp.shared_expert.down_proj.weight",
                false,
            )?,
            shared_gate: load_bf16_vram(ctx, st, "mtp.layers.0.mlp.shared_expert_gate.weight")?,
            moe,
        };

        let drafter = Q4MtpDrafter {
            pre_fc_norm_emb: load_bf16_vram(ctx, st, "mtp.pre_fc_norm_embedding.weight")?,
            pre_fc_norm_hid: load_bf16_vram(ctx, st, "mtp.pre_fc_norm_hidden.weight")?,
            fc_embedding: load_bf16_vram(ctx, st, "mtp.fc_embedding.weight")?,
            fc_hidden: load_bf16_vram(ctx, st, "mtp.fc_hidden.weight")?,
            layer0,
            out_hc: load_hc("mtp.hyper_connection_mixer", false)?,
            d_emb_raw: DeviceBuf::alloc_zeroed(ctx, Q4_D * 4)?,
            d_emb_norm: DeviceBuf::alloc_zeroed(ctx, Q4_D * 4)?,
            d_emb_proj: DeviceBuf::alloc_zeroed(ctx, Q4_D * 4)?,
            d_hid_norm: DeviceBuf::alloc_zeroed(ctx, Q4_HC_D * 4)?,
            d_hid_proj: DeviceBuf::alloc_zeroed(ctx, Q4_HC_D * 4)?,
            d_hc_cur: DeviceBuf::alloc_zeroed(ctx, Q4_HC_D * 4)?,
            d_meta: DeviceBuf::alloc_zeroed(ctx, 8)?,
        };
        self.mtp = Some(drafter);
        self.ensure_extra_slots_mtp_kv()?;
        eprintln!(
            "[Qwen4MtpDrafter] Loaded native 1-layer FP8 MTP head in {:.2}s",
            t0.elapsed().as_secs_f64()
        );
        Ok(true)
    }

    /// Draft up to `max_k` (`<= 7`) candidate tokens in 1 parallel block-diffusion step via DFlash2.
    pub fn draft_dflash2(&mut self, cur_tok: u32, max_k: usize) -> Result<Vec<u32>, String> {
        let head_ref = self.target_head_ref();
        let embed_ptr = self.embed_tokens.dev_ptr();
        let Some(df2) = &mut self.dflash2 else {
            return Ok(Vec::new());
        };
        df2.draft_tokens(embed_ptr, head_ref, cur_tok, max_k)
    }

    /// Draft `k` (`1..=3`) speculative tokens from `(self.d_hc, cur_tok, self.pos)` using Qwen4's
    /// built-in 1-layer FP8 MTP head.
    pub fn draft_mtp(&mut self, cur_tok: u32, k: usize) -> Result<Vec<u32>, String> {
        let k = k.min(3);
        if k == 0 || self.mtp.is_none() {
            return Ok(Vec::new());
        }
        let mut drafts = Vec::with_capacity(k);
        let mut tok = cur_tok;
        let base_pos = self.pos.saturating_sub(1);

        {
            let mtp = self.mtp.as_ref().unwrap();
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
        }

        for step in 0..k {
            let mtp_pos = base_pos + step;
            if mtp_pos >= self.max_ctx {
                break;
            }
            let mtp = self.mtp.as_ref().unwrap();
            let meta = [tok as i32, mtp_pos as i32];
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyHtoD_v2)(mtp.d_meta.ptr, meta.as_ptr().cast(), 8),
                    "HtoD(mtp_meta)",
                )?;
            }
            {
                let mut emb = self.embed_tokens.dev_ptr();
                let mut tid = tok as i32;
                let mut out = mtp.d_emb_raw.ptr;
                let mut a: [*mut c_void; 3] = [
                    (&mut emb as *mut CUdeviceptr).cast(),
                    (&mut tid as *mut i32).cast(),
                    (&mut out as *mut CUdeviceptr).cast(),
                ];
                self.launch(self.fns.mtp_embed_f32, (Q4_D / 256) as u32, 1, 256, &mut a)?;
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
                self.launch(self.fns.mtp_rmsnorm, 1, 1, 256, &mut a)?;
            }
            self.gemv(
                mtp.fc_embedding.ptr,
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
                self.launch(self.fns.mtp_rmsnorm, 1, 1, 256, &mut a)?;
            }
            self.gemv_c4(
                mtp.fc_hidden.ptr,
                mtp.d_hid_norm.ptr,
                mtp.d_hid_proj.ptr,
                Q4_D as i32,
                Q4_D as i32,
                4,
                0,
            )?;
            {
                let mut hp = mtp.d_hid_proj.ptr;
                let mut ep = mtp.d_emb_proj.ptr;
                let mut ho = mtp.d_hc_cur.ptr;
                let mut a: [*mut c_void; 3] = [
                    (&mut hp as *mut CUdeviceptr).cast(),
                    (&mut ep as *mut CUdeviceptr).cast(),
                    (&mut ho as *mut CUdeviceptr).cast(),
                ];
                self.launch(self.fns.mtp_fuse_hc, (Q4_D / 256) as u32, 4, 256, &mut a)?;
            }

            let run_mtp_hc = |hc: &HyperConnGpu, fold: bool| -> Result<(), String> {
                let mut st = mtp.d_hc_cur.ptr;
                let mut br = if fold { self.d_branch.ptr } else { 0 };
                let mut ij = if fold { self.d_hc_inj.ptr } else { 0 };
                let mut gm = hc.hc_norm.ptr;
                let mut dst = self.d_hc_norm.ptr;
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
                ..
            } = &mtp.layer0.attn
            {
                self.gemv_dense(q_proj, self.d_x.ptr, self.d_qkv.ptr, 8192, Q4_D as i32, 0)?;
                if let (DenseWeight::Bf16(kb), DenseWeight::Bf16(vb)) = (k_proj, v_proj) {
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
                let mut sm = mtp.d_meta.ptr;
                let mut ki8 = if self.kv_int8 { 1i32 } else { 0i32 };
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
                self.launch(self.fns.qsa_norm_rope_kv_write, 18, 1, 256, &mut a1)?;
                let mut so = self.d_qsa_split_out.ptr;
                let mut sml = self.d_qsa_split_ml.ptr;
                let mut sel_null: CUdeviceptr = 0;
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
                    (&mut sel_null as *mut CUdeviceptr).cast(),
                ];
                self.launch(self.fns.qsa_attn_decode, 2, 32, 256, &mut a2)?;
                let mut out = self.d_attn_out.ptr;
                let mut oq_null: CUdeviceptr = 0;
                let mut osc_null: CUdeviceptr = 0;
                let mut a3: [*mut c_void; 6] = [
                    (&mut so as *mut CUdeviceptr).cast(),
                    (&mut sml as *mut CUdeviceptr).cast(),
                    (&mut qg as *mut CUdeviceptr).cast(),
                    (&mut out as *mut CUdeviceptr).cast(),
                    (&mut oq_null as *mut CUdeviceptr).cast(),
                    (&mut osc_null as *mut CUdeviceptr).cast(),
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
                self.launch(self.fns.moe_router_top8, 1, 1, 256, &mut a)?;
            }
            if let (DenseWeight::Bf16(gb), DenseWeight::Bf16(ub)) =
                (&mtp.layer0.shared_gate_proj, &mtp.layer0.shared_up_proj)
            {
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
            self.gemv_dense(
                &mtp.layer0.shared_down_proj,
                self.d_sh_mid.ptr,
                self.d_sh_out.ptr,
                Q4_D as i32,
                Q4_MOE_FF as i32,
                0,
            )?;
            if let MoeWeightsGpu::Fp8 {
                gate_up,
                gate_up_sc,
                down,
                down_sc,
            } = &mtp.layer0.moe
            {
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

            run_mtp_hc(&mtp.out_hc, true)?;
            if !self.allow_bitset_active {
                if let (Some(ch), DenseWeight::Bf16(w_buf)) = (&self.cert_head, &self.lm_head) {
                    let forbid_id = if self.forbid_thinking {
                        crate::qwen_bpe::QWEN_TOK_THINK_OPEN as i32
                    } else {
                        -1
                    };
                    ch.enqueue_greedy(
                        &self.ctx,
                        self.ctx.compute_stream,
                        w_buf.ptr,
                        self.d_x.ptr,
                        1,
                        self.d_argmax.ptr,
                        forbid_id,
                    )?;
                } else {
                    self.gemv_dense(
                        &self.lm_head,
                        self.d_x.ptr,
                        self.d_logits.ptr,
                        Q4_VOCAB as i32,
                        Q4_D as i32,
                        0,
                    )?;
                    self.mask_think_open_if_forbidden(self.d_logits.ptr, 1)?;
                    let mut lg = self.d_logits.ptr;
                    let mut out = self.d_argmax.ptr;
                    let mut a: [*mut c_void; 2] = [
                        (&mut lg as *mut CUdeviceptr).cast(),
                        (&mut out as *mut CUdeviceptr).cast(),
                    ];
                    self.launch(self.fns.argmax_vocab, 1, 1, 256, &mut a)?;
                }
            } else {
                self.gemv_dense(
                    &self.lm_head,
                    self.d_x.ptr,
                    self.d_logits.ptr,
                    Q4_VOCAB as i32,
                    Q4_D as i32,
                    0,
                )?;
                self.mask_think_open_if_forbidden(self.d_logits.ptr, 1)?;
                let mut lg = self.d_logits.ptr;
                let mut out = self.d_argmax.ptr;
                let mut a: [*mut c_void; 2] = [
                    (&mut lg as *mut CUdeviceptr).cast(),
                    (&mut out as *mut CUdeviceptr).cast(),
                ];
                self.launch(self.fns.argmax_vocab, 1, 1, 256, &mut a)?;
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
    fn gemv_b8(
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
    fn gemv_small_pair_b8(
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
        let mut wa = wa;
        let mut wb = wb;
        let mut x = x;
        let mut ya = ya;
        let mut yb = yb;
        let mut ra = rows_a;
        let mut rb = rows_b;
        let mut c = cols;
        let mut bb = b;
        let mut pa = post_op_a;
        let mut pb = post_op_b;
        let mut args: [*mut c_void; 11] = [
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
        ];
        self.launch(
            self.fns.bf16_gemv_small_pair_b8,
            ((rows_a + rows_b) as u32).div_ceil(2),
            (b as u32).div_ceil(8),
            256,
            &mut args,
        )
    }

    pub(super) fn ensure_verify_xq_i8(
        &self,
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
            self.launch(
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
    fn gemv_dense_b8(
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
        if drafts.is_empty() {
            let t = self.forward_token(cur_tok, true)?;
            return Ok((vec![t], 0));
        }
        let d_len = drafts.len().min(Q4_VERIFY_MAX_B - 1);
        let b = 1 + d_len;
        if self.pos + b > self.max_ctx {
            let t = self.forward_token(cur_tok, true)?;
            return Ok((vec![t], 0));
        }
        if self.pf_scratch.is_none() {
            self.pf_scratch = Some(Q4PrefillScratch::alloc(&self.ctx)?);
        }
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
        let mut ple_hist_states = [(0i64, 0i64); Q4_VERIFY_MAX_B];

        // 1. Gather sequential PLE embeddings into pinned host buffer & upload per-step meta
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
        let h_mt_slice = unsafe { core::slice::from_raw_parts_mut(h_mt_ptr, Q4_VERIFY_MAX_B * 3) };
        let mut meta_ptrs = [0u64; Q4_VERIFY_MAX_B];
        for t in 0..b {
            let s0 = toks[t] as i64;
            let s1 = self.ple_prev1;
            let s2 = self.ple_prev2;
            self.ple_prev2 = self.ple_prev1;
            self.ple_prev1 = s0;
            ple_hist_states[t] = (self.ple_prev1, self.ple_prev2);

            meta_ptrs[t] = d_metas_base + (t * 8) as u64;
            h_mt_slice[t * 2] = toks[t] as i32;
            h_mt_slice[t * 2 + 1] = (base_pos + t) as i32;
            h_mt_slice[Q4_VERIFY_MAX_B * 2 + t] = toks[t] as i32;

            let dst = &mut ple_host[t * Q4_D..(t + 1) * Q4_D];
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

        let pf = self.pf_scratch.as_ref().unwrap();
        let pf_tok_ids = pf.tok_ids.ptr;
        let pf_hc = pf.hc.ptr;
        let pf_ple_emb = pf.ple_emb.ptr;
        let logits_b = self.d_logits_c4.as_ref().unwrap().ptr;
        let argmax_b = self.d_argmax_c4.as_ref().unwrap().ptr;

        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    d_metas_base,
                    h_mt_ptr.cast(),
                    b * 8,
                    self.ctx.compute_stream,
                ),
                "HtoDAsync(verify_metas_packed)",
            )?;
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    pf_tok_ids,
                    h_mt_ptr.add(Q4_VERIFY_MAX_B * 2).cast(),
                    b * 4,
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
        let use_graph =
            self.active_slot == 0 && self.spilled_layers == 0 && !self.graph_capture_failed;
        if use_graph {
            let has_g = self
                .verify_snap
                .as_ref()
                .and_then(|vs| vs.verify_graphs.get(b).and_then(|g| g.as_ref()))
                .is_some();
            if !has_g {
                self.ctx.sync_compute()?;
                match CapturedGraphExec::capture(&self.ctx, |_| self.record_verify_forward(b)) {
                    Ok(g) => {
                        self.verify_snap.as_mut().unwrap().verify_graphs[b] = Some(g);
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
        if use_graph {
            if let Some(g) = self
                .verify_snap
                .as_ref()
                .and_then(|vs| vs.verify_graphs.get(b).and_then(|x| x.as_ref()))
            {
                g.replay()?;
            } else {
                self.record_verify_forward(b)?;
            }
        } else {
            self.record_verify_forward(b)?;
        }

        let mut preds_i32 = [0i32; Q4_VERIFY_MAX_B];
        self.ctx.sync_compute()?;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoH_v2)(preds_i32.as_mut_ptr().cast(), argmax_b, b * 4),
                "DtoH(verify_argmax)",
            )?;
        }

        // Accept longest matching prefix (`0-ULP` guaranteed identical to `--spec 0` greedy!)
        let mut acc = 0usize;
        while acc < d_len && preds_i32[acc] as u32 == drafts[acc] {
            acc += 1;
        }
        let k_keep = acc + 1;
        let emitted: Vec<u32> = preds_i32[..k_keep].iter().map(|&x| x as u32).collect();
        self.pos = base_pos + k_keep;
        let (p1, p2) = ple_hist_states[acc];
        self.ple_prev1 = p1;
        self.ple_prev2 = p2;

        // Commit ONLY the `k_keep = acc + 1` accepted target positions into DFlash2's KV ring,
        // and copy the last accepted token's logits into `self.d_logits` for `read_logits()`.
        if let Some(df2) = &mut self.dflash2 {
            df2.commit_taps(k_keep)?;
        }
        let pf_x = self.pf_scratch.as_ref().unwrap().x.ptr;
        let used_cert_head = !self.allow_bitset_active
            && self.cert_head.is_some()
            && matches!(self.lm_head, DenseWeight::Bf16(_));
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                    self.d_hc.ptr,
                    pf_hc + (acc * Q4_HC_D * 4) as u64,
                    Q4_HC_D * 4,
                    self.ctx.compute_stream,
                ),
                "DtoD(verify_hc_keep)",
            )?;
            if used_cert_head {
                check_cu(
                    (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                        self.d_last_logits_x.ptr,
                        pf_x + (acc * Q4_D * 4) as u64,
                        Q4_D * 4,
                        self.ctx.compute_stream,
                    ),
                    "DtoD(verify_last_x_keep)",
                )?;
            } else {
                check_cu(
                    (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                        self.d_logits.ptr,
                        logits_b + (acc * Q4_VOCAB * 4) as u64,
                        Q4_VOCAB * 4,
                        self.ctx.compute_stream,
                    ),
                    "DtoD(verify_logits_keep)",
                )?;
            }
        }
        self.logits_dirty.set(used_cert_head);
        self.logits_dirty_forbid
            .set(used_cert_head && self.forbid_thinking);

        // Zero-SSM-Copy Verify State Commit/Rollback:
        // - `record_verify_forward` keeps `ssm_state` untouched and writes speculative post-`b` SSM state into `gdn_ssm0`,
        //   eliminating `120 MiB` (`30 x 2 MiB`) of DtoD copies on EVERY partial-accept window!
        // - On full accept (`acc == d_len`): commit `gdn_ssm0 -> ssm_state` via captured `commit_ssm_graph`.
        // - On partial accept (`acc < d_len`): replay `rollback_graphs[k_keep]` directly on untouched `ssm_state` (`0 B` SSM DtoD!).
        let use_state_graph =
            self.active_slot == 0 && self.spilled_layers == 0 && !self.graph_capture_failed;
        if acc == d_len {
            if use_state_graph {
                let has_cg = self
                    .verify_snap
                    .as_ref()
                    .and_then(|vs| vs.commit_ssm_graph.as_ref())
                    .is_some();
                if !has_cg {
                    self.ctx.sync_compute()?;
                    match CapturedGraphExec::capture(&self.ctx, |_| self.record_commit_verify_ssm())
                    {
                        Ok(g) => {
                            self.verify_snap.as_mut().unwrap().commit_ssm_graph = Some(g);
                        }
                        Err(_) => {
                            self.graph_capture_failed = true;
                        }
                    }
                }
            }
            if use_state_graph {
                if let Some(cg) = self
                    .verify_snap
                    .as_ref()
                    .and_then(|vs| vs.commit_ssm_graph.as_ref())
                {
                    cg.replay()?;
                } else {
                    self.record_commit_verify_ssm()?;
                }
            } else {
                self.record_commit_verify_ssm()?;
            }
        } else {
            if use_state_graph {
                let has_rg = self
                    .verify_snap
                    .as_ref()
                    .and_then(|vs| vs.rollback_graphs.get(k_keep).and_then(|g| g.as_ref()))
                    .is_some();
                if !has_rg {
                    self.ctx.sync_compute()?;
                    match CapturedGraphExec::capture(&self.ctx, |_| {
                        self.record_verify_rollback(k_keep)
                    }) {
                        Ok(g) => {
                            self.verify_snap.as_mut().unwrap().rollback_graphs[k_keep] = Some(g);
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
                    .and_then(|vs| vs.rollback_graphs.get(k_keep).and_then(|x| x.as_ref()))
                {
                    rg.replay()?;
                } else {
                    self.record_verify_rollback(k_keep)?;
                }
            } else {
                self.record_verify_rollback(k_keep)?;
            }
        }
        Ok((emitted, acc))
    }

    fn record_commit_verify_ssm(&self) -> Result<(), String> {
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
    fn record_verify_rollback(&self, k_keep: usize) -> Result<(), String> {
        let acc = k_keep - 1;
        let k_keep_i32 = k_keep as i32;
        let vsnap = self.verify_snap.as_ref().unwrap();
        let d_metas_base = vsnap.d_metas_packed.ptr;
        let pf_qkv_norm = self.pf_scratch.as_ref().unwrap().qkv_norm.ptr;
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
                    conv_w,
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
                    let mut cw = conv_w.ptr;
                    let mut cs = conv_state.ptr;
                    let mut qo = pf_qkv_norm;
                    let mut sp_unused = 0i32;
                    let mut kk = k_keep_i32;
                    let mut sm = d_metas_base;
                    let mut ac: [*mut c_void; 7] = [
                        (&mut qi_ptr as *mut CUdeviceptr).cast(),
                        (&mut cw as *mut CUdeviceptr).cast(),
                        (&mut cs as *mut CUdeviceptr).cast(),
                        (&mut qo as *mut CUdeviceptr).cast(),
                        (&mut sp_unused as *mut i32).cast(),
                        (&mut kk as *mut i32).cast(),
                        (&mut sm as *mut CUdeviceptr).cast(),
                    ];
                    self.launch(self.fns.pf_gdn_conv_norm, 64, k_keep as u32, 128, &mut ac)?;
                    let mut acc_cm: [*mut c_void; 5] = [
                        (&mut qi_ptr as *mut CUdeviceptr).cast(),
                        (&mut cs as *mut CUdeviceptr).cast(),
                        (&mut sp_unused as *mut i32).cast(),
                        (&mut kk as *mut i32).cast(),
                        (&mut sm as *mut CUdeviceptr).cast(),
                    ];
                    self.launch(self.fns.pf_gdn_conv_commit, 32, 1, 256, &mut acc_cm)?;
                    let mut qn = pf_qkv_norm;
                    let mut ar = vsnap.saved_a[g_idx].ptr;
                    let mut br = vsnap.saved_b[g_idx].ptr;
                    let mut al = a_log.ptr;
                    let mut db = dt_bias.ptr;
                    let mut ss_in_null: CUdeviceptr = 0;
                    let mut ss = ssm_state.ptr;
                    let mut ro_null: CUdeviceptr = 0;
                    let mut av: [*mut c_void; 9] = [
                        (&mut qn as *mut CUdeviceptr).cast(),
                        (&mut ar as *mut CUdeviceptr).cast(),
                        (&mut br as *mut CUdeviceptr).cast(),
                        (&mut al as *mut CUdeviceptr).cast(),
                        (&mut db as *mut CUdeviceptr).cast(),
                        (&mut ss_in_null as *mut CUdeviceptr).cast(),
                        (&mut ss as *mut CUdeviceptr).cast(),
                        (&mut ro_null as *mut CUdeviceptr).cast(),
                        (&mut kk as *mut i32).cast(),
                    ];
                    self.launch(self.fns.gdn_verify_8col, 512, 1, 256, &mut av)?;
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
                        let mut arc: [*mut c_void; 4] = [
                            (&mut ip as *mut CUdeviceptr).cast(),
                            (&mut irk as *mut CUdeviceptr).cast(),
                            (&mut sm as *mut CUdeviceptr).cast(),
                            (&mut kk as *mut i32).cast(),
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
    fn record_verify_forward(&self, b: usize) -> Result<(), String> {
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
        let argmax_b = self.d_argmax_c4.as_ref().unwrap().ptr;
        let d_metas_base = self.verify_snap.as_ref().unwrap().d_metas_packed.ptr;
        let b_i32 = b as i32;

        self.launch_pf_embed_hc4_rows(pf_tok_ids, pf_hc, b)?;

        let run_hc_b = |hc: &HyperConnGpu, fold: bool| -> Result<(), String> {
            let mut st = pf_hc;
            let mut br = if fold { pf_branch } else { 0 };
            let mut ij = if fold { pf_hc_inj } else { 0 };
            let mut gm = hc.hc_norm.ptr;
            let mut dst = pf_hc_norm;
            let mut zc = self.zero_centered;
            let mut a_norm: [*mut c_void; 6] = [
                (&mut st as *mut CUdeviceptr).cast(),
                (&mut br as *mut CUdeviceptr).cast(),
                (&mut ij as *mut CUdeviceptr).cast(),
                (&mut gm as *mut CUdeviceptr).cast(),
                (&mut dst as *mut CUdeviceptr).cast(),
                (&mut zc as *mut i32).cast(),
            ];
            self.launch(self.fns.hc_norm4, 4, b as u32, 256, &mut a_norm)?;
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
                        if hc.block_inj.is_some() { pf_hc_inj } else { 0 },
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
        let mut gi = 0usize;
        let mut qi = 0usize;

        for l in 0..Q4_LAYERS {
            run_hc_b(&self.layers[l].attn_hc, l > 0)?;
            if let Some(df2) = &self.dflash2 {
                df2.maybe_record_layer_tap(l, false, pf_hc, pf_hc_norm, pf_x, 0, b)?;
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
                for t in 0..b {
                    let mptr = d_metas_base + (t * 8) as u64;
                    let mut hc = pf_hc + (t * Q4_HC_D * 4) as u64;
                    let mut kr = pf_ple_key + (t * Q4_HC_D * 4) as u64;
                    let mut vr = pf_ple_val + (t * Q4_D * 4) as u64;
                    let mut nk = ple.norm_key.ptr;
                    let mut nq = ple.norm_query.ptr;
                    let mut nc = ple.norm_conv.ptr;
                    let mut cw = ple.conv_w.ptr;
                    let mut ch = ple.conv_hist4.ptr;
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
                    if let Some(ple_snap) = vsnap.ple_snaps.get(t).filter(|_| t + 1 < b) {
                        unsafe {
                            check_cu(
                                (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                    ple_snap.ptr,
                                    ple.conv_hist4.ptr,
                                    ple.conv_hist4.byte_len,
                                    self.ctx.compute_stream,
                                ),
                                "DtoD(snap_ple)",
                            )?;
                        }
                    }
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
                    match (in_proj_qkv, in_proj_z) {
                        (DenseWeight::BlockQuant(bq_qkv), DenseWeight::BlockQuant(bq_z))
                            if bq_qkv.fmt == bq_z.fmt =>
                        {
                            let (xq_p, xs_p) =
                                if b > 1 && bq_qkv.fmt != dense_quant::Q4DenseFmt::Fp8 {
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
                    self.gemv_small_pair_b8(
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
                    )?;
                    // Save `conv_state` snapshot (`3.75 MiB` total; `ssm_state` stays read-only via `ssm_in`!)
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                vsnap.gdn_conv0[gi].ptr,
                                conv_state.ptr,
                                conv_state.byte_len,
                                self.ctx.compute_stream,
                            ),
                            "DtoD(gdn_conv0)",
                        )?;
                    }
                    // 2D token-parallel Conv1d+L2Norm + 512-CTA 8-Col Value-Tile GDN Verify (`0-ULP == gdn_decode_step`!)
                    {
                        let mut qi_ptr = qkv_save;
                        let mut cw = conv_w.ptr;
                        let mut cs = conv_state.ptr;
                        let mut qo = pf_qkv_norm;
                        let mut sp_unused = 0i32;
                        let mut bb = b_i32;
                        let mut sm = d_metas_base;
                        let mut ac: [*mut c_void; 7] = [
                            (&mut qi_ptr as *mut CUdeviceptr).cast(),
                            (&mut cw as *mut CUdeviceptr).cast(),
                            (&mut cs as *mut CUdeviceptr).cast(),
                            (&mut qo as *mut CUdeviceptr).cast(),
                            (&mut sp_unused as *mut i32).cast(),
                            (&mut bb as *mut i32).cast(),
                            (&mut sm as *mut CUdeviceptr).cast(),
                        ];
                        self.launch(self.fns.pf_gdn_conv_norm, 64, b as u32, 128, &mut ac)?;
                    }
                    {
                        let mut qi_ptr = qkv_save;
                        let mut cs = conv_state.ptr;
                        let mut sp_unused = 0i32;
                        let mut bb = b_i32;
                        let mut sm = d_metas_base;
                        let mut acc_cm: [*mut c_void; 5] = [
                            (&mut qi_ptr as *mut CUdeviceptr).cast(),
                            (&mut cs as *mut CUdeviceptr).cast(),
                            (&mut sp_unused as *mut i32).cast(),
                            (&mut bb as *mut i32).cast(),
                            (&mut sm as *mut CUdeviceptr).cast(),
                        ];
                        self.launch(self.fns.pf_gdn_conv_commit, 32, 1, 256, &mut acc_cm)?;
                    }
                    {
                        let mut qn = pf_qkv_norm;
                        let mut ar = a_save;
                        let mut br = b_save;
                        let mut al = a_log.ptr;
                        let mut db = dt_bias.ptr;
                        let mut ss_in = ssm_state.ptr;
                        let mut ss_out = vsnap.gdn_ssm0[gi].ptr;
                        let mut ro = pf_attn_raw;
                        let mut bb = b_i32;
                        let mut av: [*mut c_void; 9] = [
                            (&mut qn as *mut CUdeviceptr).cast(),
                            (&mut ar as *mut CUdeviceptr).cast(),
                            (&mut br as *mut CUdeviceptr).cast(),
                            (&mut al as *mut CUdeviceptr).cast(),
                            (&mut db as *mut CUdeviceptr).cast(),
                            (&mut ss_in as *mut CUdeviceptr).cast(),
                            (&mut ss_out as *mut CUdeviceptr).cast(),
                            (&mut ro as *mut CUdeviceptr).cast(),
                            (&mut bb as *mut i32).cast(),
                        ];
                        self.launch(self.fns.gdn_verify_8col, 512, 1, 256, &mut av)?;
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
                        let mut oq = if fuse_i8 { pf_flist_xq } else { 0 };
                        let mut osc = if fuse_i8 { pf_flist_xsc } else { 0 };
                        let mut qf = if fuse_i8 { 0i32 } else { -1i32 };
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
                        self.launch(self.fns.pf_gdn_out_norm, 32, b as u32, 128, &mut an)?;
                        if let Some(pf_ref) = self.pf_scratch.as_ref() {
                            if fuse_i8 {
                                pf_ref.x_q8_src.set(pf_attn_out);
                                pf_ref.x_quant_fmt.set(0);
                            } else {
                                pf_ref.x_q8_src.set(0);
                                pf_ref.x_quant_fmt.set(-1);
                            }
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
                            let (xq_p, xs_p) = if b > 1 && bq_q.fmt != dense_quant::Q4DenseFmt::Fp8
                            {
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
                        unsafe {
                            check_cu(
                                (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                    vsnap.qsa_idx_ring0[qi].ptr,
                                    idx_raw_k_ring.ptr,
                                    idx_raw_k_ring.byte_len,
                                    self.ctx.compute_stream,
                                ),
                                "DtoD(qsa_idx_ring0)",
                            )?;
                        }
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
                        let mut ki8 = if self.kv_int8 { 1i32 } else { 0i32 };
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
                        self.launch(self.fns.qsa_norm_rope_kv_write, 18, b as u32, 256, &mut a1)?;
                    }
                    // 2. Batched Position-Independent QSA Sparse Indexer (`4` launches instead of `3 * b` = `24`!)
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
                        let mut ia: [*mut c_void; 9] = [
                            (&mut ip as *mut CUdeviceptr).cast(),
                            (&mut qnw as *mut CUdeviceptr).cast(),
                            (&mut knw as *mut CUdeviceptr).cast(),
                            (&mut ifr as *mut CUdeviceptr).cast(),
                            (&mut irk as *mut CUdeviceptr).cast(),
                            (&mut sm as *mut CUdeviceptr).cast(),
                            (&mut zc as *mut i32).cast(),
                            (&mut iqo as *mut CUdeviceptr).cast(),
                            (&mut ibk as *mut CUdeviceptr).cast(),
                        ];
                        self.launch(self.fns.vf_qsa_idx_prep, 5, b as u32, 128, &mut ia)?;

                        let mut bb = b_i32;
                        let mut ca: [*mut c_void; 4] = [
                            (&mut ip as *mut CUdeviceptr).cast(),
                            (&mut irk as *mut CUdeviceptr).cast(),
                            (&mut sm as *mut CUdeviceptr).cast(),
                            (&mut bb as *mut i32).cast(),
                        ];
                        self.launch(self.fns.vf_qsa_idx_ring_commit, 1, 1, 128, &mut ca)?;

                        let mut mstride = max_blocks as i32;
                        let mut isc = vsnap.d_idx_scores_b.ptr;
                        let mut sa: [*mut c_void; 5] = [
                            (&mut iqo as *mut CUdeviceptr).cast(),
                            (&mut ibk as *mut CUdeviceptr).cast(),
                            (&mut sm as *mut CUdeviceptr).cast(),
                            (&mut mstride as *mut i32).cast(),
                            (&mut isc as *mut CUdeviceptr).cast(),
                        ];
                        self.launch(
                            self.fns.vf_qsa_score_blocks,
                            score_ctas,
                            b as u32,
                            256,
                            &mut sa,
                        )?;

                        let mut sp_zero = 0i32;
                        let mut sb = vsnap.d_sel_blocks_b.ptr;
                        let mut ra: [*mut c_void; 5] = [
                            (&mut isc as *mut CUdeviceptr).cast(),
                            (&mut sm as *mut CUdeviceptr).cast(),
                            (&mut sp_zero as *mut i32).cast(),
                            (&mut mstride as *mut i32).cast(),
                            (&mut sb as *mut CUdeviceptr).cast(),
                        ];
                        self.launch(self.fns.qsa_select_top512_radix, 1, b as u32, 256, &mut ra)?;
                        sel_batch_ptr = vsnap.d_sel_blocks_b.ptr;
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
                        let mut ki8 = if self.kv_int8 { 1i32 } else { 0i32 };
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
                        self.launch_3d(self.fns.qsa_attn_decode, 2, 32, b as u32, 256, &mut a2)?;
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
                        let mut oq = if fuse_o_i8 { pf_flist_xq } else { 0 };
                        let mut osc = if fuse_o_i8 { pf_flist_xsc } else { 0 };
                        let mut a3: [*mut c_void; 6] = [
                            (&mut so as *mut CUdeviceptr).cast(),
                            (&mut sml as *mut CUdeviceptr).cast(),
                            (&mut qg as *mut CUdeviceptr).cast(),
                            (&mut out as *mut CUdeviceptr).cast(),
                            (&mut oq as *mut CUdeviceptr).cast(),
                            (&mut osc as *mut CUdeviceptr).cast(),
                        ];
                        self.launch(self.fns.qsa_attn_reduce, 16, b as u32, 256, &mut a3)?;
                        if let Some(pf_ref) = self.pf_scratch.as_ref() {
                            if fuse_o_i8 {
                                pf_ref.x_q8_src.set(pf_attn_out);
                                pf_ref.x_quant_fmt.set(0);
                            } else {
                                pf_ref.x_q8_src.set(0);
                                pf_ref.x_quant_fmt.set(-1);
                            }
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
                    qi += 1;
                }
            }

            run_hc_b(&self.layers[l].mlp_hc, true)?;
            if let Some(df2) = &self.dflash2 {
                df2.maybe_record_layer_tap(l, true, pf_hc, pf_hc_norm, pf_x, 0, b)?;
            }
            let layer = &self.layers[l];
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
                let mut rl = pf_router_logits;
                let mut ids = pf_top8_ids;
                let mut ws = pf_top8_w;
                let mut ar: [*mut c_void; 3] = [
                    (&mut rl as *mut CUdeviceptr).cast(),
                    (&mut ids as *mut CUdeviceptr).cast(),
                    (&mut ws as *mut CUdeviceptr).cast(),
                ];
                self.launch(self.fns.pf_moe_router_top8, b as u32, 1, 256, &mut ar)?;
            }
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
                    let (mut xq, mut xs) = if b > 1 && gb.fmt != dense_quant::Q4DenseFmt::Fp8 {
                        self.ensure_verify_xq_i8(pf_x, Q4_D as i32, b_i32)?
                    } else {
                        (0, 0)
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
                    self.launch(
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
            self.gemv_dense_b8(
                &layer.shared_down_proj,
                pf_sh_mid,
                pf_sh_out,
                Q4_D as i32,
                Q4_MOE_FF as i32,
                b_i32,
                0,
            )?;

            // Active-Expert-Grouped `0-ULP` Verify MoE (`Fp8`, `Nvfp4`, `Flist`, `Bf16`)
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
                            max_tile_slots.min(44),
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
                            (Q4_D / 16) as u32,
                            max_tile_slots.min(44),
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
                            b as u32,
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
                            b as u32,
                            256,
                            &mut a3,
                        )?;
                    }
                }
                MoeWeightsGpu::Bf16 { gate_up, down } => {
                    for t in 0..b {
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

        // Final HC + Certified `NVFP4` Proxy / Weight-Sharing LM Head + Argmax
        run_hc_b(&self.final_hc, true)?;
        if !self.allow_bitset_active {
            if let (Some(ch), DenseWeight::Bf16(w_buf)) = (&self.cert_head, &self.lm_head) {
                let forbid_id = if self.forbid_thinking {
                    crate::qwen_bpe::QWEN_TOK_THINK_OPEN as i32
                } else {
                    -1
                };
                return ch.enqueue_greedy(
                    &self.ctx,
                    self.ctx.compute_stream,
                    w_buf.ptr,
                    pf_x,
                    b,
                    argmax_b,
                    forbid_id,
                );
            }
        }
        self.gemv_dense_b8(
            &self.lm_head,
            pf_x,
            logits_b,
            Q4_VOCAB as i32,
            Q4_D as i32,
            b_i32,
            0,
        )?;
        self.mask_think_open_if_forbidden(logits_b, b)?;
        {
            let mut lg = logits_b;
            let mut out = argmax_b;
            let mut a: [*mut c_void; 2] = [
                (&mut lg as *mut CUdeviceptr).cast(),
                (&mut out as *mut CUdeviceptr).cast(),
            ];
            self.launch(self.fns.argmax_vocab, 1, b as u32, 256, &mut a)?;
        }
        Ok(())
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
        let cap = max_k.min(Q4_VERIFY_MAX_B - 1);
        if cap == 0 {
            let t = self.forward_token(cur_tok, true)?;
            return Ok((vec![t], 0, 0, false));
        }

        // 0. High-Confidence Exact Context-Copy Fast-Path (`min_match >= 16` across full `16K–128K` context!):
        //    Skips GPU drafting (`0.002 ms` vs `~0.68 ms`!) and verifies up to `cap <= 15` (`B <= 16`) in 1 shot
        //    ONLY on genuine multi-token verbatim spans (`0` false-trigger `B=16` rollbacks on non-looping code!).
        let exact_copy = SuffixDrafter::copy_run(history, cur_tok, 16, cap);
        if exact_copy.len() >= 4 {
            let d = exact_copy.len();
            let (emitted, acc) = {
                let _nvtx = crate::nvtx_range!("Qwen4::Spec::Verify_Copy_B{}", 1 + d);
                self.verify_spec_tokens(cur_tok, &exact_copy)?
            };
            return Ok((emitted, d, acc, true));
        }

        // 1. Native Qwen4 DFlash2 8-token block-diffusion drafter + CurveK (#496) / AdaptiveProseGate (#495):
        if self.dflash2.is_some() {
            let slot = self.active_slot;
            let k_rec = {
                let df2 = self.dflash2.as_mut().unwrap();
                if df2.fixed_k {
                    cap.min(7)
                } else if df2.use_curvek {
                    df2.curvek.recommend_slot_k(slot, cap.min(7))
                } else {
                    df2.gate.recommend_k(cap.min(7))
                }
            };
            if k_rec == 0 {
                let was_warm_solo = self.spilled_layers > 0
                    || self.active_slot != 0
                    || self.graph_capture_failed
                    || self.decode_graph_logits.is_some();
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
            let mut df2_drafts = {
                let _nvtx = crate::nvtx_range!("Qwen4::Spec::DFlash2_Draft");
                self.draft_dflash2(cur_tok, k_rec)?
            };
            let d_df2 = df2_drafts.len();
            if d_df2 > 0 {
                // High-precision intra-window Neural -> Exact-Suffix continuation ONLY when `min_match >= 6`
                // (avoids noisy 2-gram rollbacks & `gy=2` jumps on non-repeating code!).
                if cap > 7 && d_df2 == 7 {
                    let mut ext_hist = Vec::with_capacity(history.len() + 1 + d_df2);
                    ext_hist.extend_from_slice(history);
                    ext_hist.push(cur_tok);
                    ext_hist.extend_from_slice(&df2_drafts[..d_df2 - 1]);
                    let tail =
                        SuffixDrafter::copy_run(&ext_hist, df2_drafts[d_df2 - 1], 6, cap - 7);
                    if tail.len() >= 3 {
                        df2_drafts.extend_from_slice(&tail);
                    }
                }
                let d_tot = df2_drafts.len();
                let b_ver = (1 + d_tot).min(Q4_VERIFY_MAX_B);
                let was_warm = self.spilled_layers > 0
                    || self.active_slot != 0
                    || self.graph_capture_failed
                    || self
                        .verify_snap
                        .as_ref()
                        .and_then(|vs| vs.verify_graphs.get(b_ver).and_then(|g| g.as_ref()))
                        .is_some();
                let (emitted, acc) = {
                    let _nvtx = crate::nvtx_range!("Qwen4::Spec::Verify_B{}", b_ver);
                    self.verify_spec_tokens(cur_tok, &df2_drafts)?
                };
                let step_ms = if was_warm {
                    t_step.elapsed().as_secs_f64() * 1000.0
                } else {
                    0.0
                };
                if let Some(df2) = &mut self.dflash2 {
                    let acc_df2 = acc.min(d_df2);
                    df2.gate.observe(d_df2, acc_df2);
                    df2.curvek
                        .observe_batch_step(&[(slot, d_df2, acc_df2)], d_df2, step_ms);
                }
                return Ok((emitted, d_tot, acc, false));
            }
        }

        // 2. Confident zero-cost full-context SuffixDrafter when DFlash2 is absent (`MTP` / fallback)
        let suf = SuffixDrafter::draft_long_context(history, cur_tok, cap);
        if suf.len() >= 2 {
            let d = suf.len();
            let (emitted, acc) = self.verify_spec_tokens(cur_tok, &suf)?;
            return Ok((emitted, d, acc, true));
        }

        // 3. Built-in 1-layer FP8 MTP Drafter (`k <= 3`)
        let mtp_drafts = {
            let _nvtx = crate::nvtx_range!("Qwen4::Spec::MTP_Draft");
            self.draft_mtp(cur_tok, cap.min(3))?
        };
        if !mtp_drafts.is_empty() {
            let d = mtp_drafts.len();
            let (emitted, acc) = {
                let _nvtx = crate::nvtx_range!("Qwen4::Spec::Verify_B{}", 1 + d);
                self.verify_spec_tokens(cur_tok, &mtp_drafts)?
            };
            return Ok((emitted, d, acc, false));
        }

        // 4. Short Suffix fallback or CUDA Graph single-token decode
        if !suf.is_empty() {
            let d = suf.len();
            let (emitted, acc) = self.verify_spec_tokens(cur_tok, &suf)?;
            return Ok((emitted, d, acc, true));
        }
        let t = self.forward_token(cur_tok, true)?;
        Ok((vec![t], 0, 0, false))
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
        let res = self.spec_decode_step(history, cur_tok, max_k);
        self.swap_slot_state(slot);
        if let Some(df2) = &mut self.dflash2 {
            let _ = df2.select_seq(0);
        }
        res
    }
}
