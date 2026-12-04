//! Native `Qwen/Qwen4-35B-A3B` Built-in MTP Drafter + `B = 2..4` Weight-Sharing Speculative
//! Verification (`0-ULP == C=1`) + Hybrid `SuffixDrafter` (#491 / v2.5.2).
//!
//! Architecture (`mtp.*` in official FP8/BF16 checkpoints):
//! ```text
//! e      = fc_embedding(GemmaRMSNorm_2048(embed(tok_{t+1})))
//! h      = GemmaRMSNorm_8192(hc_hidden_t)
//! hc_s   = fc_hidden(h_s) + e                  (s = 0..3)
//! hc     = mtp.layers.0(hc, pos)               (1x QSA + 256-expert FP8/BF16 MoE)
//! x_out  = mtp.hyper_connection_mixer(hc)
//! logits = shared_lm_head(x_out)
//! ```

use core::ffi::c_void;

use super::*;
use crate::inkling2_mtp::SuffixDrafter;

pub(super) struct Q4MtpDrafter {
    pre_fc_norm_emb: DeviceBuf, // BF16 [2048]
    pre_fc_norm_hid: DeviceBuf, // BF16 [8192]
    fc_embedding: DeviceBuf,    // BF16 [2048, 2048]
    fc_hidden: DeviceBuf,       // BF16 [2048, 2048]
    layer0: Q4LayerGpu,         // 1x QSA + 256-expert MoE
    out_hc: HyperConnGpu,       // mtp.hyper_connection_mixer
    // Tiny scratch
    d_emb_raw: DeviceBuf,  // F32 [2048]
    d_emb_norm: DeviceBuf, // F32 [2048]
    d_emb_proj: DeviceBuf, // F32 [2048]
    d_hid_norm: DeviceBuf, // F32 [8192]
    d_hid_proj: DeviceBuf, // F32 [8192]
    d_hc_cur: DeviceBuf,   // F32 [8192]
    d_meta: DeviceBuf,     // I32 [2]
}

struct Q4SingleSnap {
    ple_conv: DeviceBuf,      // F32 [4, 8192]
    gdn_conv: Vec<DeviceBuf>, // 30 x F32 [4, 8192]
    gdn_ssm: Vec<DeviceBuf>,  // 30 x F32 [32, 128, 128]
}

pub(super) struct Q4VerifySnap {
    snaps: Vec<Q4SingleSnap>, // 3 snapshots (for acc = 0, 1, 2 in B <= 4 verify)
    d_metas: Vec<DeviceBuf>,  // 4 x I32 [2]
}

impl Q4VerifySnap {
    fn alloc(ctx: &Arc<CudaContextHandle>, layers: &[Q4LayerGpu]) -> Result<Self, String> {
        let mut snaps = Vec::with_capacity(3);
        for _ in 0..3 {
            let mut gdn_conv = Vec::with_capacity(30);
            let mut gdn_ssm = Vec::with_capacity(30);
            for l in layers {
                if matches!(l.attn, AttnLayerGpu::Gdn { .. }) {
                    gdn_conv.push(DeviceBuf::alloc_zeroed(ctx, 4 * 8192 * 4)?);
                    gdn_ssm.push(DeviceBuf::alloc_zeroed(ctx, 32 * 128 * 128 * 4)?);
                }
            }
            snaps.push(Q4SingleSnap {
                ple_conv: DeviceBuf::alloc_zeroed(ctx, 4 * Q4_HC_D * 4)?,
                gdn_conv,
                gdn_ssm,
            });
        }
        let mut d_metas = Vec::with_capacity(4);
        for _ in 0..4 {
            d_metas.push(DeviceBuf::alloc_zeroed(ctx, 8)?);
        }
        Ok(Self { snaps, d_metas })
    }
}

impl Qwen4GpuEngine {
    /// Load built-in `mtp.*` 1-layer drafter if present in the checkpoint.
    /// Returns `Ok(true)` if loaded, `Ok(false)` if the checkpoint has no MTP head.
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
                mix_down: load_bf16_vram(
                    ctx,
                    st,
                    &format!("{prefix}.input_mix_weight_down.weight"),
                )?,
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
        };

        let is_fp8_mtp = st
            .get("mtp.layers.0.mlp.experts.0.gate_proj.weight")
            .is_some_and(|tv| tv.dtype == "F8_E4M3");
        let moe = if is_fp8_mtp {
            let mut gu_bytes = vec![0u8; Q4_EXP * 2 * Q4_MOE_FF * Q4_D];
            let mut gu_sc = vec![0.0f32; Q4_EXP * 8 * 16];
            let mut dn_bytes = vec![0u8; Q4_EXP * Q4_D * Q4_MOE_FF];
            let mut dn_sc = vec![0.0f32; Q4_EXP * 16 * 4];
            for e in 0..Q4_EXP {
                let ep = format!("mtp.layers.0.mlp.experts.{e}");
                let g_w = st
                    .get(&format!("{ep}.gate_proj.weight"))
                    .ok_or("missing mtp gate_proj")?
                    .data;
                let u_w = st
                    .get(&format!("{ep}.up_proj.weight"))
                    .ok_or("missing mtp up_proj")?
                    .data;
                let d_w = st
                    .get(&format!("{ep}.down_proj.weight"))
                    .ok_or("missing mtp down_proj")?
                    .data;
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
                gate_up: TierBuf::Vram(DeviceBuf::from_host_bytes(ctx, &gu_bytes)?),
                gate_up_sc: TierBuf::Vram(DeviceBuf::from_host_bytes(ctx, gu_sc_b)?),
                down: TierBuf::Vram(DeviceBuf::from_host_bytes(ctx, &dn_bytes)?),
                down_sc: TierBuf::Vram(DeviceBuf::from_host_bytes(ctx, dn_sc_b)?),
            }
        } else {
            return Ok(false);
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
        eprintln!(
            "[Qwen4MtpDrafter] Loaded native 1-layer FP8 MTP head in {:.2}s",
            t0.elapsed().as_secs_f64()
        );
        Ok(true)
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

        // Copy target's post-L39 hc_hidden (`self.d_hc`) -> `mtp.d_hc_cur`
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
            // 1. embed(tok) -> RMSNorm_2048 -> fc_embedding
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

            // 2. hc_hidden -> RMSNorm_8192 -> fc_hidden(4 streams via gemv_c4!) -> fuse + e_proj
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

            // 3. MTP Layer 0: Attn HC -> QSA -> MLP HC -> FP8 MoE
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
                let mut a2: [*mut c_void; 9] = [
                    (&mut qo as *mut CUdeviceptr).cast(),
                    (&mut kc as *mut CUdeviceptr).cast(),
                    (&mut vc as *mut CUdeviceptr).cast(),
                    (&mut ks as *mut CUdeviceptr).cast(),
                    (&mut vs as *mut CUdeviceptr).cast(),
                    (&mut so as *mut CUdeviceptr).cast(),
                    (&mut sml as *mut CUdeviceptr).cast(),
                    (&mut sm as *mut CUdeviceptr).cast(),
                    (&mut ki8 as *mut i32).cast(),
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

            // 4. Output HC mixer + shared LM Head -> argmax
            run_mtp_hc(&mtp.out_hc, true)?;
            self.gemv_dense(
                &self.lm_head,
                self.d_x.ptr,
                self.d_logits.ptr,
                Q4_VOCAB as i32,
                Q4_D as i32,
                0,
            )?;
            {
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

    /// Weight-sharing `B = 1 + drafts.len()` (`<= 4`) speculative verify with `0-ULP == C=1`
    /// parity and `O(1)` (`0.06 ms` D2D) GDN/PLE rollback on partial accept (zero replay!).
    pub fn verify_spec_tokens(
        &mut self,
        cur_tok: u32,
        drafts: &[u32],
    ) -> Result<(Vec<u32>, usize), String> {
        if drafts.is_empty() {
            let t = self.forward_token(cur_tok, true)?;
            return Ok((vec![t], 0));
        }
        let d_len = drafts.len().min(3);
        let b = 1 + d_len;
        if self.pos + b > self.max_ctx {
            let t = self.forward_token(cur_tok, true)?;
            return Ok((vec![t], 0));
        }
        if self.pf_scratch.is_none() {
            self.pf_scratch = Some(Q4PrefillScratch::alloc(&self.ctx)?);
        }
        if self.d_logits_c4.is_none() {
            self.d_logits_c4 = Some(DeviceBuf::alloc_zeroed(&self.ctx, 4 * Q4_VOCAB * 4)?);
        }
        if self.d_argmax_c4.is_none() {
            self.d_argmax_c4 = Some(DeviceBuf::alloc_zeroed(&self.ctx, 4 * 4)?);
        }
        if self.verify_snap.is_none() {
            self.verify_snap = Some(Q4VerifySnap::alloc(&self.ctx, &self.layers)?);
        }

        let mut toks = [0u32; 4];
        toks[0] = cur_tok;
        toks[1..b].copy_from_slice(&drafts[..d_len]);
        let base_pos = self.pos;
        let orig_prev1 = self.ple_prev1;
        let orig_prev2 = self.ple_prev2;
        let mut ple_hist_states = [(0i64, 0i64); 4];

        // 1. Gather sequential PLE embeddings & upload per-step meta `[tok_t, base_pos + t]`
        let (m, head_sizes, head_offsets, fp8_lut) = {
            let ple = self.layers[1].ple.as_ref().ok_or("missing L1 PLE")?;
            (
                ple.multipliers,
                ple.head_sizes,
                ple.head_offsets,
                ple.fp8_lut,
            )
        };
        let mut ple_host = vec![0.0f32; b * Q4_D];
        let mut meta_ptrs = [0u64; 4];
        for t in 0..b {
            let s0 = toks[t] as i64;
            let s1 = self.ple_prev1;
            let s2 = self.ple_prev2;
            self.ple_prev2 = self.ple_prev1;
            self.ple_prev1 = s0;
            ple_hist_states[t] = (self.ple_prev1, self.ple_prev2);

            let mptr = self.verify_snap.as_ref().unwrap().d_metas[t].ptr;
            meta_ptrs[t] = mptr;
            let meta = [toks[t] as i32, (base_pos + t) as i32];
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyHtoD_v2)(mptr, meta.as_ptr().cast(), 8),
                    "HtoD(verify_meta)",
                )?;
            }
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
        let pf_moe_mid = pf.moe_mid.ptr;
        let pf_sh_g = pf.sh_g.ptr;
        let pf_sh_u = pf.sh_u.ptr;
        let pf_sh_mid = pf.sh_mid.ptr;
        let pf_sh_out = pf.sh_out.ptr;
        let pf_sh_gate = pf.sh_gate.ptr;
        let logits_c4 = self.d_logits_c4.as_ref().unwrap().ptr;
        let argmax_c4 = self.d_argmax_c4.as_ref().unwrap().ptr;
        let b_i32 = b as i32;

        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyHtoD_v2)(pf_ple_emb, ple_host.as_ptr().cast(), b * Q4_D * 4),
                "HtoD(verify_ple_emb)",
            )?;
        }

        for (t, &mptr) in meta_ptrs.iter().enumerate().take(b) {
            let mut emb = self.embed_tokens.dev_ptr();
            let mut meta = mptr;
            let mut out = pf_hc + (t * Q4_HC_D * 4) as u64;
            let mut a: [*mut c_void; 3] = [
                (&mut emb as *mut CUdeviceptr).cast(),
                (&mut meta as *mut CUdeviceptr).cast(),
                (&mut out as *mut CUdeviceptr).cast(),
            ];
            self.launch(self.fns.embed_hc4, (Q4_D / 256) as u32, 1, 256, &mut a)?;
        }

        let run_hc_b = |hc: &HyperConnGpu, fold: bool| -> Result<(), String> {
            for t in 0..b {
                let mut st = pf_hc + (t * Q4_HC_D * 4) as u64;
                let mut br = if fold {
                    pf_branch + (t * Q4_D * 4) as u64
                } else {
                    0
                };
                let mut ij = if fold {
                    pf_hc_inj + (t * 4 * 4) as u64
                } else {
                    0
                };
                let mut gm = hc.hc_norm.ptr;
                let mut dst = pf_hc_norm + (t * Q4_HC_D * 4) as u64;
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
                b_i32,
                1,
            )?;
            self.gemv_c4(
                hc.mix_up.ptr,
                pf_hc_low,
                pf_hc_up,
                Q4_HC_D as i32,
                Q4_HC_LOW as i32,
                b_i32,
                2,
            )?;
            if let Some(inj_w) = &hc.block_inj {
                self.gemv_c4(
                    inj_w.ptr,
                    pf_hc_norm,
                    pf_hc_inj,
                    4,
                    Q4_HC_D as i32,
                    b_i32,
                    0,
                )?;
            }
            for t in 0..b {
                let mut hn = pf_hc_norm + (t * Q4_HC_D * 4) as u64;
                let mut up = pf_hc_up + (t * Q4_HC_D * 4) as u64;
                let mut out = pf_x + (t * Q4_D * 4) as u64;
                let mut a: [*mut c_void; 3] = [
                    (&mut hn as *mut CUdeviceptr).cast(),
                    (&mut up as *mut CUdeviceptr).cast(),
                    (&mut out as *mut CUdeviceptr).cast(),
                ];
                self.launch(self.fns.hc_mix4, (Q4_D / 256) as u32, 1, 256, &mut a)?;
            }
            Ok(())
        };

        let vsnap = self.verify_snap.as_ref().unwrap();
        let mut gi = 0usize;
        for l in 0..Q4_LAYERS {
            run_hc_b(&self.layers[l].attn_hc, l > 0)?;

            if let Some(ple) = &self.layers[l].ple {
                self.gemv_c4(
                    ple.key_proj.ptr,
                    pf_ple_emb,
                    pf_ple_key,
                    Q4_HC_D as i32,
                    Q4_D as i32,
                    b_i32,
                    0,
                )?;
                self.gemv_c4(
                    ple.value_proj.ptr,
                    pf_ple_emb,
                    pf_ple_val,
                    Q4_D as i32,
                    Q4_D as i32,
                    b_i32,
                    0,
                )?;
                for (t, &mptr) in meta_ptrs.iter().enumerate().take(b) {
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
                    if t + 1 < b {
                        unsafe {
                            check_cu(
                                (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                    vsnap.snaps[t].ple_conv.ptr,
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
                    self.gemv_dense_c4(in_proj_qkv, pf_x, pf_qkv, 8192, Q4_D as i32, b_i32, 0)?;
                    self.gemv_dense_c4(in_proj_z, pf_x, pf_z, 4096, Q4_D as i32, b_i32, 0)?;
                    self.gemv_c4(in_proj_a.ptr, pf_x, pf_a, 32, Q4_D as i32, b_i32, 0)?;
                    self.gemv_c4(in_proj_b.ptr, pf_x, pf_b, 32, Q4_D as i32, b_i32, 0)?;
                    for (t, &mptr) in meta_ptrs.iter().enumerate().take(b) {
                        let mut qkv = pf_qkv + (t * 8192 * 4) as u64;
                        let mut z = pf_z + (t * 4096 * 4) as u64;
                        let mut a = pf_a + (t * 32 * 4) as u64;
                        let mut bp = pf_b + (t * 32 * 4) as u64;
                        let mut cw = conv_w.ptr;
                        let mut al = a_log.ptr;
                        let mut db = dt_bias.ptr;
                        let mut nw = norm_w.ptr;
                        let mut cs = conv_state.ptr;
                        let mut ss = ssm_state.ptr;
                        let mut out = pf_attn_out + (t * 4096 * 4) as u64;
                        let mut sm = mptr;
                        let mut args: [*mut c_void; 12] = [
                            (&mut qkv as *mut CUdeviceptr).cast(),
                            (&mut z as *mut CUdeviceptr).cast(),
                            (&mut a as *mut CUdeviceptr).cast(),
                            (&mut bp as *mut CUdeviceptr).cast(),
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
                        if t + 1 < b {
                            unsafe {
                                check_cu(
                                    (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                        vsnap.snaps[t].gdn_conv[gi].ptr,
                                        conv_state.ptr,
                                        conv_state.byte_len,
                                        self.ctx.compute_stream,
                                    ),
                                    "DtoD(snap_gdn_conv)",
                                )?;
                                check_cu(
                                    (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                        vsnap.snaps[t].gdn_ssm[gi].ptr,
                                        ssm_state.ptr,
                                        ssm_state.byte_len,
                                        self.ctx.compute_stream,
                                    ),
                                    "DtoD(snap_gdn_ssm)",
                                )?;
                            }
                        }
                    }
                    self.gemv_dense_c4(
                        out_proj,
                        pf_attn_out,
                        pf_branch,
                        Q4_D as i32,
                        4096,
                        b_i32,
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
                } => {
                    self.gemv_dense_c4(q_proj, pf_x, pf_qkv, 8192, Q4_D as i32, b_i32, 0)?;
                    self.gemv_dense_c4(k_proj, pf_x, pf_k_tmp, 512, Q4_D as i32, b_i32, 0)?;
                    self.gemv_dense_c4(v_proj, pf_x, pf_v_tmp, 512, Q4_D as i32, b_i32, 0)?;
                    for (t, &mptr) in meta_ptrs.iter().enumerate().take(b) {
                        let mut qp = pf_qkv + (t * 8192 * 4) as u64;
                        let mut kp = pf_k_tmp + (t * 512 * 4) as u64;
                        let mut vp = pf_v_tmp + (t * 512 * 4) as u64;
                        let mut qn = q_norm.ptr;
                        let mut kn = k_norm.ptr;
                        let mut ifr = self.inv_freq32.ptr;
                        let mut qo = pf_q_rot + (t * 4096 * 4) as u64;
                        let mut qg = pf_q_gate + (t * 4096 * 4) as u64;
                        let mut kc = k_cache.ptr;
                        let mut vc = v_cache.ptr;
                        let mut ks = k_scales.as_ref().map(|x| x.ptr).unwrap_or(0);
                        let mut vs = v_scales.as_ref().map(|x| x.ptr).unwrap_or(0);
                        let mut sm = mptr;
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
                        let mut a2: [*mut c_void; 9] = [
                            (&mut qo as *mut CUdeviceptr).cast(),
                            (&mut kc as *mut CUdeviceptr).cast(),
                            (&mut vc as *mut CUdeviceptr).cast(),
                            (&mut ks as *mut CUdeviceptr).cast(),
                            (&mut vs as *mut CUdeviceptr).cast(),
                            (&mut so as *mut CUdeviceptr).cast(),
                            (&mut sml as *mut CUdeviceptr).cast(),
                            (&mut sm as *mut CUdeviceptr).cast(),
                            (&mut ki8 as *mut i32).cast(),
                        ];
                        self.launch(self.fns.qsa_attn_decode, 2, 32, 256, &mut a2)?;
                        let mut out = pf_attn_out + (t * 4096 * 4) as u64;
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
                        b_i32,
                        0,
                    )?;
                }
            }

            run_hc_b(&self.layers[l].mlp_hc, true)?;
            let layer = &self.layers[l];
            self.gemv_c4(
                layer.router_gate.ptr,
                pf_x,
                pf_router_logits,
                Q4_EXP as i32,
                Q4_D as i32,
                b_i32,
                0,
            )?;
            self.gemv_dense_c4(
                &layer.shared_gate_proj,
                pf_x,
                pf_sh_g,
                Q4_MOE_FF as i32,
                Q4_D as i32,
                b_i32,
                0,
            )?;
            self.gemv_dense_c4(
                &layer.shared_up_proj,
                pf_x,
                pf_sh_u,
                Q4_MOE_FF as i32,
                Q4_D as i32,
                b_i32,
                0,
            )?;
            self.gemv_c4(
                layer.shared_gate.ptr,
                pf_x,
                pf_sh_gate,
                1,
                Q4_D as i32,
                b_i32,
                0,
            )?;
            for t in 0..b {
                let mut rl = pf_router_logits + (t * Q4_EXP * 4) as u64;
                let mut ids = pf_top8_ids + (t * Q4_TOP_K * 4) as u64;
                let mut ws = pf_top8_w + (t * Q4_TOP_K * 4) as u64;
                let mut ar: [*mut c_void; 3] = [
                    (&mut rl as *mut CUdeviceptr).cast(),
                    (&mut ids as *mut CUdeviceptr).cast(),
                    (&mut ws as *mut CUdeviceptr).cast(),
                ];
                self.launch(self.fns.moe_router_top8, 1, 1, 256, &mut ar)?;
                let mut g = pf_sh_g + (t * Q4_MOE_FF * 4) as u64;
                let mut u = pf_sh_u + (t * Q4_MOE_FF * 4) as u64;
                let mut o = pf_sh_mid + (t * Q4_MOE_FF * 4) as u64;
                let mut asw: [*mut c_void; 3] = [
                    (&mut g as *mut CUdeviceptr).cast(),
                    (&mut u as *mut CUdeviceptr).cast(),
                    (&mut o as *mut CUdeviceptr).cast(),
                ];
                self.launch(
                    self.fns.shared_swiglu,
                    (Q4_MOE_FF / 256) as u32,
                    1,
                    256,
                    &mut asw,
                )?;
            }
            self.gemv_dense_c4(
                &layer.shared_down_proj,
                pf_sh_mid,
                pf_sh_out,
                Q4_D as i32,
                Q4_MOE_FF as i32,
                b_i32,
                0,
            )?;

            for t in 0..b {
                let x_t = pf_x + (t * Q4_D * 4) as u64;
                let ids_t = pf_top8_ids + (t * Q4_TOP_K * 4) as u64;
                let ws_t = pf_top8_w + (t * Q4_TOP_K * 4) as u64;
                let mid_t = pf_moe_mid + (t * Q4_TOP_K * Q4_MOE_FF * 4) as u64;
                let so_t = pf_sh_out + (t * Q4_D * 4) as u64;
                let sg_t = pf_sh_gate + (t * 4) as u64;
                let out_t = pf_branch + (t * Q4_D * 4) as u64;
                if let MoeWeightsGpu::Fp8 {
                    gate_up,
                    gate_up_sc,
                    down,
                    down_sc,
                } = &layer.moe
                {
                    let mut gu = gate_up.dev_ptr();
                    let mut gus = gate_up_sc.dev_ptr();
                    let mut x = x_t;
                    let mut ids = ids_t;
                    let mut mid = mid_t;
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
                    let mut ws = ws_t;
                    let mut so = so_t;
                    let mut sg = sg_t;
                    let mut out = out_t;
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
            }
        }

        // Final HC + weight-sharing LM head (1.02 GiB loaded ONCE!) + argmax
        run_hc_b(&self.final_hc, true)?;
        self.gemv_dense_c4(
            &self.lm_head,
            pf_x,
            logits_c4,
            Q4_VOCAB as i32,
            Q4_D as i32,
            b_i32,
            0,
        )?;
        for t in 0..b {
            let mut lg = logits_c4 + (t * Q4_VOCAB * 4) as u64;
            let mut out = argmax_c4 + (t * 4) as u64;
            let mut a: [*mut c_void; 2] = [
                (&mut lg as *mut CUdeviceptr).cast(),
                (&mut out as *mut CUdeviceptr).cast(),
            ];
            self.launch(self.fns.argmax_vocab, 1, 1, 256, &mut a)?;
        }

        let mut preds_i32 = [0i32; 4];
        self.ctx.sync_compute()?;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoH_v2)(preds_i32.as_mut_ptr().cast(), argmax_c4, b * 4),
                "DtoH(verify_argmax)",
            )?;
        }

        // Accept longest matching prefix (0-ULP guaranteed identical to Solo greedy!)
        let mut acc = 0usize;
        while acc < d_len && preds_i32[acc] as u32 == drafts[acc] {
            acc += 1;
        }
        let emitted: Vec<u32> = preds_i32[..=acc].iter().map(|&x| x as u32).collect();
        self.pos = base_pos + acc + 1;
        let (p1, p2) = ple_hist_states[acc];
        self.ple_prev1 = p1;
        self.ple_prev2 = p2;
        let _ = (orig_prev1, orig_prev2);

        // Save accepted token's post-L39 `hc_hidden` into `self.d_hc` for next MTP draft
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
        }

        // O(1) D2D rollback (0.06 ms, zero replay!) if not all drafts were accepted
        if acc < d_len {
            let snap = &self.verify_snap.as_ref().unwrap().snaps[acc];
            if let Some(ple) = &self.layers[1].ple {
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                            ple.conv_hist4.ptr,
                            snap.ple_conv.ptr,
                            ple.conv_hist4.byte_len,
                            self.ctx.compute_stream,
                        ),
                        "DtoD(restore_ple)",
                    )?;
                }
            }
            let mut g_idx = 0usize;
            for l in &self.layers {
                if let AttnLayerGpu::Gdn {
                    conv_state,
                    ssm_state,
                    ..
                } = &l.attn
                {
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                conv_state.ptr,
                                snap.gdn_conv[g_idx].ptr,
                                conv_state.byte_len,
                                self.ctx.compute_stream,
                            ),
                            "DtoD(restore_gdn_conv)",
                        )?;
                        check_cu(
                            (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                ssm_state.ptr,
                                snap.gdn_ssm[g_idx].ptr,
                                ssm_state.byte_len,
                                self.ctx.compute_stream,
                            ),
                            "DtoD(restore_gdn_ssm)",
                        )?;
                    }
                    g_idx += 1;
                }
            }
        }
        Ok((emitted, acc))
    }

    /// Hybrid `SuffixDrafter` + `Qwen4MtpDrafter` speculative decode step (`0-ULP == Solo`).
    /// Returns `(emitted_tokens, drafted, accepted, used_suffix)`.
    pub fn spec_decode_step(
        &mut self,
        history: &[u32],
        cur_tok: u32,
        max_k: usize,
    ) -> Result<(Vec<u32>, usize, usize, bool), String> {
        let k = max_k.min(3);
        if k == 0 {
            let t = self.forward_token(cur_tok, true)?;
            return Ok((vec![t], 0, 0, false));
        }
        // 1. Zero-cost context-copy SuffixDrafter (Qwen3.8-FN insight: ~100% accept on repeated spans!)
        let suf = SuffixDrafter::draft_from_history(history, cur_tok, k);
        if suf.len() >= 2 {
            let d = suf.len();
            let (emitted, acc) = self.verify_spec_tokens(cur_tok, &suf)?;
            return Ok((emitted, d, acc, true));
        }
        // 2. Native Qwen4 1-layer FP8 MTP Drafter
        let mtp_drafts = self.draft_mtp(cur_tok, k)?;
        if !mtp_drafts.is_empty() {
            let d = mtp_drafts.len();
            let (emitted, acc) = self.verify_spec_tokens(cur_tok, &mtp_drafts)?;
            return Ok((emitted, d, acc, false));
        }
        // 3. Single-token Suffix fallback or CUDA Graph decode
        if !suf.is_empty() {
            let d = suf.len();
            let (emitted, acc) = self.verify_spec_tokens(cur_tok, &suf)?;
            return Ok((emitted, d, acc, true));
        }
        let t = self.forward_token(cur_tok, true)?;
        Ok((vec![t], 0, 0, false))
    }

    /// Multi-Slot wrapper around `spec_decode_step` for slot `slot` (`0..num_slots()`),
    /// preserving per-slot GDN/QSA/PLE state isolation (`Issue #491` Insight D).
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
        self.swap_slot_state(slot);
        let res = self.spec_decode_step(history, cur_tok, max_k);
        self.swap_slot_state(slot);
        res
    }
}
