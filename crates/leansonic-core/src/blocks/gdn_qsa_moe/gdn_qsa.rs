//! `Qwen4-35B-A3B` Hybrid Gated DeltaNet (`30` layers) & QSA Sparse/Full Attention (`10` layers) (`#482`, `#505`).
use core::ffi::c_void;

use crate::cuda_ffi::CUdeviceptr;

use super::*;

impl Qwen4GpuEngine {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn pf_launch_moe_group_sort(
        &self,
        top8_ids: CUdeviceptr,
        exp_offsets: CUdeviceptr,
        exp_tok_idx: CUdeviceptr,
        exp_slot_idx: CUdeviceptr,
        scratch_part_cnt: CUdeviceptr,
        b: usize,
    ) -> Result<(), String> {
        let mut ids = top8_ids;
        let mut eo = exp_offsets;
        let mut et = exp_tok_idx;
        let mut es = exp_slot_idx;
        let pairs_u = b.saturating_mul(Q4_TOP_K);
        if !crate::generated_low_ir::q4_grid_yz_valid_1336_ir(pairs_u.div_ceil(256).max(1) as u64) {
            return Err(format!(
                "pf_launch_moe_group_sort: invalid pair grid for b={b}"
            ));
        }
        let mut pairs = pairs_u as i32;
        if b >= 512 && scratch_part_cnt != 0 {
            let mut pc = scratch_part_cnt;
            let mut nc = 64i32;
            let mut ah: [*mut c_void; 3] = [
                (&mut ids as *mut CUdeviceptr).cast(),
                (&mut pc as *mut CUdeviceptr).cast(),
                (&mut pairs as *mut i32).cast(),
            ];
            self.launch_pdl(self.fns.pf_moe_sort_hist, 64, 1, 256, &mut ah)?;
            let mut ascan: [*mut c_void; 4] = [
                (&mut pc as *mut CUdeviceptr).cast(),
                (&mut eo as *mut CUdeviceptr).cast(),
                (&mut pairs as *mut i32).cast(),
                (&mut nc as *mut i32).cast(),
            ];
            self.launch_pdl(self.fns.pf_moe_sort_scan, 1, 1, 256, &mut ascan)?;
            let mut asc: [*mut c_void; 6] = [
                (&mut ids as *mut CUdeviceptr).cast(),
                (&mut pc as *mut CUdeviceptr).cast(),
                (&mut eo as *mut CUdeviceptr).cast(),
                (&mut et as *mut CUdeviceptr).cast(),
                (&mut es as *mut CUdeviceptr).cast(),
                (&mut pairs as *mut i32).cast(),
            ];
            self.launch_pdl(self.fns.pf_moe_sort_scatter, 64, 1, 256, &mut asc)
        } else {
            let mut args: [*mut c_void; 5] = [
                (&mut ids as *mut CUdeviceptr).cast(),
                (&mut eo as *mut CUdeviceptr).cast(),
                (&mut et as *mut CUdeviceptr).cast(),
                (&mut es as *mut CUdeviceptr).cast(),
                (&mut pairs as *mut i32).cast(),
            ];
            self.launch_pdl(self.fns.pf_moe_group_sort, 1, 1, 256, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn pf_launch_nvfp4_streamk(
        &self,
        w: &Q4Nvfp4Mat,
        x_codes: CUdeviceptr,
        x_sc: CUdeviceptr,
        x_gs: CUdeviceptr,
        y0: CUdeviceptr,
        y1: CUdeviceptr,
        m: i32,
        k: i32,
        n0: i32,
        y0_stride: i32,
        y0_col_off: i32,
        n1: i32,
        post_op: i32,
    ) -> Result<(), String> {
        let n_tot = n0.saturating_add(n1);
        if m <= 0 || n_tot <= 0 {
            return Err(format!(
                "plan_q4_nvfp4_streamk_packed_ir rejected non-positive dims (m={m}, n0={n0}, n1={n1})"
            ));
        }
        let packed = crate::generated_low_ir::plan_q4_nvfp4_streamk_packed_ir(
            m as u64,
            n_tot as u64,
            self.sm_count as u64,
        );
        if packed == 0 {
            return Err(format!(
                "plan_q4_nvfp4_streamk_packed_ir rejected invalid launch (m={m}, n_tot={n_tot}, sm_count={})",
                self.sm_count
            ));
        }
        let gx = (packed & 0xFFFF) as u32;
        let bx = ((packed >> 16) & 0xFFFF) as u32;
        let dyn_smem = ((packed >> 32) & 0xFFFF) as u32;
        debug_assert_eq!((packed >> 48) & 1, 1, "NVFP4 Stream-K requires SMEM opt-in");
        let mut wc = w.codes.ptr;
        let mut ws = w.scales.ptr;
        let mut wg = w.gs.ptr;
        let mut xc = x_codes;
        let mut xs = x_sc;
        let mut xg = x_gs;
        let mut p0 = y0;
        let mut p1 = y1;
        let mut mv = m;
        let mut kv = k;
        let mut d0 = n0;
        let mut ys = y0_stride;
        let mut yc = y0_col_off;
        let mut d1 = n1;
        let mut po = post_op;
        let mut args: [*mut c_void; 15] = [
            (&mut wc as *mut CUdeviceptr).cast(),
            (&mut ws as *mut CUdeviceptr).cast(),
            (&mut wg as *mut CUdeviceptr).cast(),
            (&mut xc as *mut CUdeviceptr).cast(),
            (&mut xs as *mut CUdeviceptr).cast(),
            (&mut xg as *mut CUdeviceptr).cast(),
            (&mut p0 as *mut CUdeviceptr).cast(),
            (&mut p1 as *mut CUdeviceptr).cast(),
            (&mut mv as *mut i32).cast(),
            (&mut kv as *mut i32).cast(),
            (&mut d0 as *mut i32).cast(),
            (&mut ys as *mut i32).cast(),
            (&mut yc as *mut i32).cast(),
            (&mut d1 as *mut i32).cast(),
            (&mut po as *mut i32).cast(),
        ];
        let opt_in_max_smem = ((packed >> 48) & 1) != 0;
        self.launch_pdl_dyn(
            self.fns.pf_nvfp4_streamk_gemm,
            gx,
            1,
            bx,
            dyn_smem,
            opt_in_max_smem,
            &mut args,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn pf_launch_quant_nvfp4_1term(
        &self,
        src: CUdeviceptr,
        out_codes: CUdeviceptr,
        out_sc: CUdeviceptr,
        out_gs: CUdeviceptr,
        n_rows: usize,
        cols: usize,
        is_bf16: bool,
    ) -> Result<(), String> {
        let mut sp = src;
        let mut oc = out_codes;
        let mut os = out_sc;
        let mut og = out_gs;
        let mut nr = n_rows as i32;
        let mut cl = cols as i32;
        let mut bf = if is_bf16 { 1i32 } else { 0i32 };
        let mut args: [*mut c_void; 7] = [
            (&mut sp as *mut CUdeviceptr).cast(),
            (&mut oc as *mut CUdeviceptr).cast(),
            (&mut os as *mut CUdeviceptr).cast(),
            (&mut og as *mut CUdeviceptr).cast(),
            (&mut nr as *mut i32).cast(),
            (&mut cl as *mut i32).cast(),
            (&mut bf as *mut i32).cast(),
        ];
        let gx = if is_bf16 && cols == 512 {
            n_rows.div_ceil(4) as u32
        } else {
            n_rows as u32
        };
        self.launch_pdl(self.fns.pf_quant_nvfp4_1term, gx, 1, 128, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn pf_try_shared_nvfp4(
        &self,
        l: usize,
        b: usize,
        pf_x: CUdeviceptr,
        pf_x_bf16: CUdeviceptr,
        pf_qkv: CUdeviceptr,
        pf_sh_g: CUdeviceptr,
        pf_sh_u: CUdeviceptr,
        pf_flist_xq: CUdeviceptr,
        pf_flist_xsc: CUdeviceptr,
        pf_sh_out: CUdeviceptr,
        emit_sh_bf16: bool,
    ) -> Result<bool, String> {
        let Some((sh_gu, sh_d)) = self.pf_layer_nvfp4[l]
            .as_ref()
            .and_then(|nv| nv.sh_gu.as_ref().zip(nv.sh_d.as_ref()))
            .filter(|_| b >= 32 && self.use_w4a4_1term_prefill)
        else {
            return Ok(false);
        };
        let b_i32 = b as i32;
        let (x_codes, x_sc, x_gs) = (
            pf_qkv,
            pf_qkv + (1024 * b) as u64,
            pf_qkv + (1152 * b) as u64,
        );
        let quant_bf16 = self
            .pf_scratch
            .as_ref()
            .is_some_and(|pf_ref| pf_ref.x_bf16_src.get() == pf_x);
        self.pf_launch_quant_nvfp4_1term(
            if quant_bf16 { pf_x_bf16 } else { pf_x },
            x_codes,
            x_sc,
            x_gs,
            b,
            Q4_D,
            quant_bf16,
        )?;
        self.pf_launch_nvfp4_streamk(
            sh_gu,
            x_codes,
            x_sc,
            x_gs,
            pf_sh_g,
            pf_sh_u,
            b_i32,
            Q4_D as i32,
            Q4_MOE_FF as i32,
            Q4_MOE_FF as i32,
            0,
            Q4_MOE_FF as i32,
            0,
        )?;
        let mid_codes = pf_flist_xq;
        let mid_sc = pf_flist_xq + (b * (Q4_MOE_FF / 2)) as u64;
        let mid_gs = pf_flist_xsc;
        let mut sg_p = pf_sh_g;
        let mut su_p = pf_sh_u;
        let mut mc = mid_codes;
        let mut ms = mid_sc;
        let mut mg = mid_gs;
        let mut nr = b_i32;
        let mut a_sw: [*mut c_void; 6] = [
            (&mut sg_p as *mut CUdeviceptr).cast(),
            (&mut su_p as *mut CUdeviceptr).cast(),
            (&mut mc as *mut CUdeviceptr).cast(),
            (&mut ms as *mut CUdeviceptr).cast(),
            (&mut mg as *mut CUdeviceptr).cast(),
            (&mut nr as *mut i32).cast(),
        ];
        self.launch_pdl(
            self.fns.pf_swiglu_quant_nvfp4_512,
            (b as u32).div_ceil(4),
            1,
            128,
            &mut a_sw,
        )?;
        self.pf_launch_nvfp4_streamk(
            sh_d,
            mid_codes,
            mid_sc,
            mid_gs,
            pf_sh_out,
            0,
            b_i32,
            Q4_MOE_FF as i32,
            Q4_D as i32,
            Q4_D as i32,
            0,
            0,
            if emit_sh_bf16 { 0x200 } else { 0 },
        )?;
        Ok(true)
    }
    #[inline]
    pub(crate) fn step_attn_layer_decode(&self, l: usize, pass_idx: u8) -> Result<(), String> {
        let _nvtx = match &self.layers[l].attn {
            AttnLayerGpu::Gdn { .. } => crate::nvtx_range!("Qwen4::Decode::L{:02}::GDN", l),
            AttnLayerGpu::Qsa { .. } => crate::nvtx_range!("Qwen4::Decode::L{:02}::QSA", l),
        };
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
                match (in_proj_qkv, in_proj_z) {
                    (DenseWeight::BlockQuant(bq_qkv), DenseWeight::BlockQuant(bq_z))
                        if bq_qkv.fmt == bq_z.fmt =>
                    {
                        self.gemv_bq_multi4_launch(
                            (bq_qkv, self.d_qkv.ptr, 8192),
                            (bq_z, self.d_z.ptr, 4096),
                            None,
                            None,
                            self.d_x.ptr,
                            0,
                            0,
                            Q4_D as i32,
                            1,
                        )?;
                    }
                    _ => {
                        self.gemv_dense(
                            in_proj_qkv,
                            self.d_x.ptr,
                            self.d_qkv.ptr,
                            8192,
                            Q4_D as i32,
                            0,
                        )?;
                        self.gemv_dense(
                            in_proj_z,
                            self.d_x.ptr,
                            self.d_z.ptr,
                            4096,
                            Q4_D as i32,
                            0,
                        )?;
                    }
                }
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
                let fuse_out_i8 = matches!(
                    out_proj,
                    DenseWeight::BlockQuant(dense_quant::BlockQuantGpu {
                        fmt: dense_quant::Q4DenseFmt::Q8
                            | dense_quant::Q4DenseFmt::Q6
                            | dense_quant::Q4DenseFmt::Q4,
                        ..
                    })
                );
                let mut qkv = self.d_qkv.ptr;
                let mut z = self.d_z.ptr;
                let mut a = self.d_a.ptr;
                let mut b = self.d_b.ptr;
                let mut cw = conv_w.ptr;
                let mut al = a_log.ptr;
                let mut db = dt_bias.ptr;
                let mut nw = norm_w.ptr;
                let (mut cs, mut ss) = if pass_idx == 0 {
                    (conv_state.ptr, ssm_state.ptr)
                } else {
                    match &self.loop_adapter.as_ref().unwrap().extra_passes[(pass_idx - 1) as usize]
                        .core_states[l - crate::loop_adapter::q4::Q4_LOOP_CORE_START]
                    {
                        crate::loop_adapter::q4::Q4LoopCoreStateGpu::Gdn {
                            conv_state: ecs,
                            ssm_state: ess,
                        } => (ecs.ptr, ess.ptr),
                        _ => unreachable!("expected GDN loop state"),
                    }
                };
                let mut out = self.d_attn_out.ptr;
                let mut sm = self.d_step_meta.ptr;
                let mut oq = if fuse_out_i8 { self.d_flist_xq.ptr } else { 0 };
                let mut osc = if fuse_out_i8 { self.d_flist_xsc.ptr } else { 0 };
                let mut args: [*mut c_void; 14] = [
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
                    (&mut oq as *mut CUdeviceptr).cast(),
                    (&mut osc as *mut CUdeviceptr).cast(),
                ];
                if self.ctx.compute_capability() == Some((12, 1)) {
                    self.launch(self.fns.gdn_decode_step_sm121, 32, 1, 64, &mut args)?;
                } else {
                    self.launch(self.fns.gdn_decode_step, 32, 1, 1024, &mut args)?;
                }
                if let DenseWeight::BlockQuant(bq_out) = out_proj {
                    let (xq_p, xs_p) = if fuse_out_i8 {
                        (self.d_flist_xq.ptr, self.d_flist_xsc.ptr)
                    } else {
                        (0, 0)
                    };
                    self.gemv_bq_launch(
                        bq_out,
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
                        out_proj,
                        self.d_attn_out.ptr,
                        self.d_branch.ptr,
                        Q4_D as i32,
                        4096,
                        0,
                    )?;
                }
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
                        self.gemv_dense(
                            q_proj,
                            self.d_x.ptr,
                            self.d_qkv.ptr,
                            8192,
                            Q4_D as i32,
                            0,
                        )?;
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
                let (mut kc, mut vc, mut ks, mut vs, mut irk, mut ibk) = if pass_idx == 0 {
                    (
                        k_cache.ptr,
                        v_cache.ptr,
                        k_scales.as_ref().map(|b| b.ptr).unwrap_or(0),
                        v_scales.as_ref().map(|b| b.ptr).unwrap_or(0),
                        idx_raw_k_ring.ptr,
                        idx_block_k.ptr,
                    )
                } else {
                    match &self.loop_adapter.as_ref().unwrap().extra_passes[(pass_idx - 1) as usize]
                        .core_states[l - crate::loop_adapter::q4::Q4_LOOP_CORE_START]
                    {
                        crate::loop_adapter::q4::Q4LoopCoreStateGpu::Qsa {
                            k_cache: ekc,
                            v_cache: evc,
                            k_scales: eks,
                            v_scales: evs,
                            idx_raw_k_ring: eirk,
                            idx_block_k: eibk,
                        } => (
                            ekc.ptr,
                            evc.ptr,
                            eks.as_ref().map(|b| b.ptr).unwrap_or(0),
                            evs.as_ref().map(|b| b.ptr).unwrap_or(0),
                            eirk.ptr,
                            eibk.ptr,
                        ),
                        _ => unreachable!("expected QSA loop state"),
                    }
                };
                let mut sm = if let Some(ref bkv) = self.bounded_kv {
                    bkv.d_qsa_step_meta.ptr
                } else {
                    self.d_step_meta.ptr
                };
                let mut ki8 = self.kv_mode;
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
                self.launch_pdl(self.fns.qsa_norm_rope_kv_write, 18, 1, 256, &mut args)?;
                let mut sel_ptr: CUdeviceptr = 0;
                if self.bounded_kv.is_none() {
                    if let (Some(idx_proj), Some(iqn), Some(ikn)) =
                        (index_qk_proj, idx_q_norm, idx_k_norm)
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
                        let qi_1567 = l / 4;
                        if let Some(q8) = self.qsa_idx_q8_1567.as_ref() {
                            let mut iq8 = q8.layers[qi_1567].ptr;
                            let mut null_p: CUdeviceptr = 0;
                            let mut qa: [*mut c_void; 5] = [
                                (&mut ibk as *mut CUdeviceptr).cast(),
                                (&mut iq8 as *mut CUdeviceptr).cast(),
                                (&mut null_p as *mut CUdeviceptr).cast(),
                                (&mut null_p as *mut CUdeviceptr).cast(),
                                (&mut sm as *mut CUdeviceptr).cast(),
                            ];
                            self.launch_pdl(
                                self.fns.qsa_quant_idx_q8_decode_1567,
                                1,
                                1,
                                32,
                                &mut qa,
                            )?;
                        }
                        if self.decode_sparse_active {
                            let max_blocks = (self.max_ctx >> 2) + 16;
                            if self.decode_qsa_q8_active_1567 {
                                if let Some(q8) = self.qsa_idx_q8_1567.as_ref() {
                                    let mut iq8 = q8.layers[qi_1567].ptr;
                                    let mut null_p: CUdeviceptr = 0;
                                    let mut d_scale = self.qsa_q8_delta_scale_1567;
                                    let mut meta_p = q8.d_meta.ptr;
                                    let mut sblk_p = q8.d_surv_blk.ptr;
                                    let mut slo_p = q8.d_surv_lo.ptr;
                                    let mut shi_p = q8.d_surv_hi.ptr;
                                    let mut isc = self.d_idx_scores.ptr;
                                    let mut mstride = max_blocks as i32;
                                    let mut sb = self.d_sel_blocks.ptr;
                                    let mut fa: [*mut c_void; 6] = [
                                        (&mut iqo as *mut CUdeviceptr).cast(),
                                        (&mut iq8 as *mut CUdeviceptr).cast(),
                                        (&mut null_p as *mut CUdeviceptr).cast(),
                                        (&mut sm as *mut CUdeviceptr).cast(),
                                        (&mut d_scale as *mut f32).cast(),
                                        (&mut meta_p as *mut CUdeviceptr).cast(),
                                    ];
                                    self.launch_pdl(
                                        self.fns.qsa_q8_sample_floor_1567,
                                        16,
                                        1,
                                        256,
                                        &mut fa,
                                    )?;
                                    let scan_ctas = ((self.sm_count as usize).max(16) * 2)
                                        .min(q8.max_chunks)
                                        as u32;
                                    let mut sca: [*mut c_void; 8] = [
                                        (&mut iqo as *mut CUdeviceptr).cast(),
                                        (&mut iq8 as *mut CUdeviceptr).cast(),
                                        (&mut null_p as *mut CUdeviceptr).cast(),
                                        (&mut sm as *mut CUdeviceptr).cast(),
                                        (&mut meta_p as *mut CUdeviceptr).cast(),
                                        (&mut sblk_p as *mut CUdeviceptr).cast(),
                                        (&mut slo_p as *mut CUdeviceptr).cast(),
                                        (&mut shi_p as *mut CUdeviceptr).cast(),
                                    ];
                                    self.launch_pdl(
                                        self.fns.qsa_q8_scan_filter_1567,
                                        scan_ctas,
                                        1,
                                        256,
                                        &mut sca,
                                    )?;
                                    let mut ba: [*mut c_void; 11] = [
                                        (&mut iqo as *mut CUdeviceptr).cast(),
                                        (&mut ibk as *mut CUdeviceptr).cast(),
                                        (&mut null_p as *mut CUdeviceptr).cast(),
                                        (&mut sm as *mut CUdeviceptr).cast(),
                                        (&mut meta_p as *mut CUdeviceptr).cast(),
                                        (&mut sblk_p as *mut CUdeviceptr).cast(),
                                        (&mut slo_p as *mut CUdeviceptr).cast(),
                                        (&mut shi_p as *mut CUdeviceptr).cast(),
                                        (&mut isc as *mut CUdeviceptr).cast(),
                                        (&mut mstride as *mut i32).cast(),
                                        (&mut sb as *mut CUdeviceptr).cast(),
                                    ];
                                    self.launch_pdl(
                                        self.fns.qsa_q8_bracket_rescore_emit_1567,
                                        1,
                                        1,
                                        256,
                                        &mut ba,
                                    )?;
                                    sel_ptr = self.d_sel_blocks.ptr;
                                }
                            }
                            if sel_ptr == 0 {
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
                                if self.decode_qsa_cluster_active {
                                    self.launch_qsa_select_top512(1, max_blocks, &mut ra)?;
                                } else {
                                    self.launch_pdl(
                                        self.fns.pf_qsa_select_top512_fast,
                                        1,
                                        1,
                                        256,
                                        &mut ra,
                                    )?;
                                }
                                sel_ptr = self.d_sel_blocks.ptr;
                            }
                        }
                    }
                }
                let mut so = self.d_qsa_split_out.ptr;
                let mut sml = self.d_qsa_split_ml.ptr;
                let mut ki8_attn = self.qsa_kv_flags();
                if !self
                    .try_launch_bkv_qsa_decode_bias(l, qo, kc, vc, ks, vs, so, sml, sm, ki8_attn)?
                {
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
                    if sel_ptr != 0 && self.use_qsa_nvfp4_tc_decode() {
                        self.launch_pdl(self.fns.qsa_attn_decode_nvfp4_tc, 2, 32, 128, &mut a2)?;
                    } else {
                        self.launch_pdl(self.fns.qsa_attn_decode, 2, 32, 256, &mut a2)?;
                    }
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
                let mut oq = if fuse_o_i8 { self.d_flist_xq.ptr } else { 0 };
                let mut osc = if fuse_o_i8 { self.d_flist_xsc.ptr } else { 0 };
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
                    let (xq_p, xs_p) = if fuse_o_i8 {
                        (self.d_flist_xq.ptr, self.d_flist_xsc.ptr)
                    } else {
                        (0, 0)
                    };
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
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prefill_attn_layer_chunk(
        &self,
        l: usize,
        pass_idx: u8,
        b: usize,
        b_i32: i32,
        start_pos: i32,
        pf_x: CUdeviceptr,
        pf_qkv: CUdeviceptr,
        pf_qkv_norm: CUdeviceptr,
        pf_z: CUdeviceptr,
        pf_a: CUdeviceptr,
        pf_b: CUdeviceptr,
        pf_attn_raw: CUdeviceptr,
        pf_attn_out: CUdeviceptr,
        pf_q_rot: CUdeviceptr,
        pf_q_gate: CUdeviceptr,
        pf_k_tmp: CUdeviceptr,
        pf_v_tmp: CUdeviceptr,
        pf_moe_down_out: CUdeviceptr,
        pf_branch: CUdeviceptr,
        want_branch_bf16: bool,
        ragged: Option<&RaggedWaveRuntime<'_>>,
        snap_gdn: Option<(usize, CUdeviceptr, CUdeviceptr)>,
    ) -> Result<bool, String> {
        let _nvtx = match &self.layers[l].attn {
            AttnLayerGpu::Gdn { .. } => crate::nvtx_range!("Qwen4::Prefill::L{:02}::GDN", l),
            AttnLayerGpu::Qsa { .. } => crate::nvtx_range!("Qwen4::Prefill::L{:02}::QSA", l),
        };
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
                let wy_chunk_bytes: usize = if self.use_wy_fp8_prefill {
                    1_441_920
                } else {
                    2_359_424
                };
                let can_wy_gdn = b >= 32
                    && self.pf_scratch.as_ref().is_some_and(|pf| {
                        b.div_ceil(64).saturating_mul(wy_chunk_bytes) <= pf.moe_down_out.byte_len
                    });
                let want_gdn_bf16 = (ragged.is_some() || can_wy_gdn)
                    && pass_idx == 0
                    && self.loop_adapter.is_none()
                    && !matches!(out_proj, DenseWeight::Bf16(_))
                    && self.hot_env.pf_gdn_bf16;
                let gdn_in_bf16_flag = if want_gdn_bf16 { 0x200 } else { 0 };
                let used_fused_gdn_in = if let (Some(w8), Some(pf_ref)) = (
                    self.pf_layer_w8[l].as_ref(),
                    self.pf_scratch.as_ref().filter(|_| b >= 32),
                ) {
                    let req_fmt = if w8.is_fp8 { 3 } else { 0 };
                    if pf_ref.pf_x_q8_fmt.get() == req_fmt {
                        if let Some(vz_nv) = self.pf_layer_nvfp4[l]
                            .as_ref()
                            .and_then(|nv| nv.attn_in_vz.as_ref())
                            .filter(|_| w8.is_fp8)
                        {
                            // Protected Q+K (`N=4096`) stays FP8 (`0x400` = row stride 8192);
                            // V (`4096`) + Z (`4096`) run on `mxf4nvf4` NVFP4 (`4,096 FLOP/SM/clk`)!
                            self.pf_launch_w8a8_streamk(
                                w8.attn_in_i8.ptr,
                                w8.attn_in_sc.ptr,
                                pf_ref.x_q8.ptr,
                                pf_ref.x_sc.ptr,
                                pf_qkv,
                                0,
                                0,
                                0,
                                b_i32,
                                Q4_D as i32,
                                4096,
                                0,
                                0,
                                0,
                                1,
                                0x100 | gdn_in_bf16_flag | 0x400,
                            )?;
                            let quant_bf16 = pf_ref.x_bf16_src.get() == pf_x;
                            let x_codes = pf_ref.flist_xq.ptr;
                            let x_sc = pf_ref.flist_xq.ptr + (b * (Q4_D / 2)) as u64;
                            let x_gs = pf_ref.flist_xsc.ptr;
                            self.pf_launch_quant_nvfp4_1term(
                                if quant_bf16 { pf_ref.x_bf16.ptr } else { pf_x },
                                x_codes,
                                x_sc,
                                x_gs,
                                b,
                                Q4_D,
                                quant_bf16,
                            )?;
                            self.pf_launch_nvfp4_streamk(
                                vz_nv,
                                x_codes,
                                x_sc,
                                x_gs,
                                pf_qkv,
                                pf_z,
                                b_i32,
                                Q4_D as i32,
                                4096,
                                8192,
                                4096,
                                4096,
                                gdn_in_bf16_flag,
                            )?;
                        } else {
                            self.pf_launch_w8a8_streamk(
                                w8.attn_in_i8.ptr,
                                w8.attn_in_sc.ptr,
                                pf_ref.x_q8.ptr,
                                pf_ref.x_sc.ptr,
                                pf_qkv,
                                pf_z,
                                0,
                                0,
                                b_i32,
                                Q4_D as i32,
                                8192,
                                4096,
                                0,
                                0,
                                1,
                                (if w8.is_fp8 { 0x100 } else { 0 }) | gdn_in_bf16_flag,
                            )?;
                        }
                        true
                    } else {
                        false
                    }
                } else {
                    match (
                        in_proj_qkv,
                        in_proj_z,
                        self.pf_scratch
                            .as_ref()
                            .filter(|pf_ref| b >= 32 && pf_ref.pf_x_q8_fmt.get() == 0),
                    ) {
                        (
                            DenseWeight::BlockQuant(bq_qkv),
                            DenseWeight::BlockQuant(bq_z),
                            Some(pf_ref),
                        ) if bq_qkv.fmt != dense_quant::Q4DenseFmt::Fp8
                            && bq_z.fmt != dense_quant::Q4DenseFmt::Fp8 =>
                        {
                            self.pf_unpack_bq_scratch(
                                bq_qkv,
                                pf_ref.unpack_w_i8.ptr,
                                pf_ref.unpack_w_sc.ptr,
                                8192,
                                Q4_D,
                            )?;
                            self.pf_unpack_bq_scratch(
                                bq_z,
                                pf_ref.unpack_w_i8.ptr + (8192 * Q4_D) as u64,
                                pf_ref.unpack_w_sc.ptr + (8192 * 16 * 2) as u64,
                                4096,
                                Q4_D,
                            )?;
                            self.pf_launch_w8a8_streamk(
                                pf_ref.unpack_w_i8.ptr,
                                pf_ref.unpack_w_sc.ptr,
                                pf_ref.x_q8.ptr,
                                pf_ref.x_sc.ptr,
                                pf_qkv,
                                pf_z,
                                0,
                                0,
                                b_i32,
                                Q4_D as i32,
                                8192,
                                4096,
                                0,
                                0,
                                1,
                                gdn_in_bf16_flag,
                            )?;
                            true
                        }
                        _ => false,
                    }
                };
                let gdn_bf16_io = want_gdn_bf16 && used_fused_gdn_in;
                let gdn_b_flag = if gdn_bf16_io {
                    b_i32 | 0x4000_0000
                } else {
                    b_i32
                };
                if !used_fused_gdn_in {
                    self.pf_gemm_dense(in_proj_qkv, pf_x, pf_qkv, b_i32, 8192, Q4_D as i32, 0)?;
                    self.pf_gemm_dense(in_proj_z, pf_x, pf_z, b_i32, 4096, Q4_D as i32, 0)?;
                }
                if let Some(pf_ref) = self
                    .pf_scratch
                    .as_ref()
                    .filter(|pf_ref| b >= 32 && pf_ref.x_bf16_src.get() == pf_x)
                {
                    let mut wa = in_proj_a.ptr;
                    let mut wb = in_proj_b.ptr;
                    let mut xb = pf_ref.x_bf16.ptr;
                    let mut ya = pf_a;
                    let mut yb = pf_b;
                    let mut mv = b_i32;
                    let mut a_ab: [*mut c_void; 6] = [
                        (&mut wa as *mut CUdeviceptr).cast(),
                        (&mut wb as *mut CUdeviceptr).cast(),
                        (&mut xb as *mut CUdeviceptr).cast(),
                        (&mut ya as *mut CUdeviceptr).cast(),
                        (&mut yb as *mut CUdeviceptr).cast(),
                        (&mut mv as *mut i32).cast(),
                    ];
                    self.launch_pdl(
                        self.fns.pf_bf16_inproj_ab_tc,
                        1,
                        (b as u32).div_ceil(64),
                        128,
                        &mut a_ab,
                    )?;
                } else {
                    self.pf_gemm_bf16(in_proj_a.ptr, pf_x, pf_a, b_i32, 32, Q4_D as i32, 0)?;
                    self.pf_gemm_bf16(in_proj_b.ptr, pf_x, pf_b, b_i32, 32, Q4_D as i32, 0)?;
                }
                let (cs_ptr, ss_ptr) = if pass_idx == 0 {
                    (conv_state.ptr, ssm_state.ptr)
                } else {
                    match &self.loop_adapter.as_ref().unwrap().extra_passes[(pass_idx - 1) as usize]
                        .core_states[l - crate::loop_adapter::q4::Q4_LOOP_CORE_START]
                    {
                        crate::loop_adapter::q4::Q4LoopCoreStateGpu::Gdn {
                            conv_state: ecs,
                            ssm_state: ess,
                        } => (ecs.ptr, ess.ptr),
                        _ => unreachable!("expected GDN loop state"),
                    }
                };
                if let Some(rw) = ragged {
                    let gi = rw.layer_attn_idx[l];
                    let g_conv_ptrs = rw.d_slot_ptrs + ((1 + gi * 2) * 32 * 8) as u64;
                    let g_ssm_ptrs = rw.d_slot_ptrs + ((2 + gi * 2) * 32 * 8) as u64;
                    let gdn_flags = if gdn_bf16_io { 0x4000_0000i32 } else { 0i32 };
                    let c_slots = rw.plan.slot_meta.len() as u32;
                    let n_chunks = rw.plan.chunk_meta.len();
                    let n_tiles16 = rw.plan.tile16_meta.len() as u32;
                    {
                        let mut qi = pf_qkv;
                        let mut cw = conv_w.ptr;
                        let mut cp = g_conv_ptrs;
                        let mut qo = pf_qkv_norm;
                        let mut sm = rw.d_slot_meta;
                        let mut tm = rw.d_tile16_meta;
                        let mut fl = gdn_flags;
                        let mut args: [*mut c_void; 7] = [
                            (&mut qi as *mut CUdeviceptr).cast(),
                            (&mut cw as *mut CUdeviceptr).cast(),
                            (&mut cp as *mut CUdeviceptr).cast(),
                            (&mut qo as *mut CUdeviceptr).cast(),
                            (&mut sm as *mut CUdeviceptr).cast(),
                            (&mut tm as *mut CUdeviceptr).cast(),
                            (&mut fl as *mut i32).cast(),
                        ];
                        self.launch_pdl(
                            self.fns.ms_gdn_conv_norm_ragged,
                            32,
                            n_tiles16,
                            128,
                            &mut args,
                        )?;
                    }
                    let use_wy_fp8 = self.use_wy_fp8_prefill;
                    let slot_u_bytes = (n_chunks * 32 * 4096 * 4) as u64;
                    let slot_f8_bytes = if use_wy_fp8 {
                        (n_chunks * 32 * 2048 * 4) as u64
                    } else {
                        slot_u_bytes
                    };
                    let slot_m_bytes = if use_wy_fp8 {
                        (n_chunks * 32 * 1024 * 4) as u64
                    } else {
                        (n_chunks * 32 * 2048 * 4) as u64
                    };
                    let mut wy_u = pf_moe_down_out;
                    let mut wy_w = wy_u + slot_u_bytes;
                    let mut wy_qd = wy_w + slot_f8_bytes;
                    let mut wy_ket = wy_qd + slot_f8_bytes;
                    let mut wy_m = wy_ket + slot_f8_bytes;
                    let mut wy_gend = wy_m + slot_m_bytes;
                    {
                        let mut qn = pf_qkv_norm;
                        let mut qr = pf_qkv;
                        let mut cw = conv_w.ptr;
                        let mut cp = g_conv_ptrs;
                        let mut sm = rw.d_slot_meta;
                        let mut cm = rw.d_chunk_meta;
                        let mut a = pf_a;
                        let mut bp = pf_b;
                        let mut al = a_log.ptr;
                        let mut db = dt_bias.ptr;
                        let mut fl = gdn_flags;
                        let mut a_prep: [*mut c_void; 17] = [
                            (&mut qn as *mut CUdeviceptr).cast(),
                            (&mut qr as *mut CUdeviceptr).cast(),
                            (&mut cw as *mut CUdeviceptr).cast(),
                            (&mut cp as *mut CUdeviceptr).cast(),
                            (&mut sm as *mut CUdeviceptr).cast(),
                            (&mut cm as *mut CUdeviceptr).cast(),
                            (&mut a as *mut CUdeviceptr).cast(),
                            (&mut bp as *mut CUdeviceptr).cast(),
                            (&mut al as *mut CUdeviceptr).cast(),
                            (&mut db as *mut CUdeviceptr).cast(),
                            (&mut fl as *mut i32).cast(),
                            (&mut wy_u as *mut CUdeviceptr).cast(),
                            (&mut wy_w as *mut CUdeviceptr).cast(),
                            (&mut wy_qd as *mut CUdeviceptr).cast(),
                            (&mut wy_ket as *mut CUdeviceptr).cast(),
                            (&mut wy_m as *mut CUdeviceptr).cast(),
                            (&mut wy_gend as *mut CUdeviceptr).cast(),
                        ];
                        self.launch_pdl(
                            if use_wy_fp8 {
                                self.fns.ms_gdn_wy_ragged_prep_fp8
                            } else {
                                self.fns.ms_gdn_wy_ragged_prep
                            },
                            32,
                            n_chunks as u32,
                            128,
                            &mut a_prep,
                        )?;
                    }
                    {
                        let mut qi = pf_qkv;
                        let mut cp = g_conv_ptrs;
                        let mut sm = rw.d_slot_meta;
                        let mut fl = gdn_flags;
                        let mut a_cm: [*mut c_void; 4] = [
                            (&mut qi as *mut CUdeviceptr).cast(),
                            (&mut cp as *mut CUdeviceptr).cast(),
                            (&mut sm as *mut CUdeviceptr).cast(),
                            (&mut fl as *mut i32).cast(),
                        ];
                        self.launch(
                            self.fns.ms_gdn_conv_commit_ragged,
                            32,
                            c_slots,
                            256,
                            &mut a_cm,
                        )?;
                    }
                    {
                        let mut fl = gdn_flags;
                        let mut sp_ptrs = g_ssm_ptrs;
                        let mut sm = rw.d_slot_meta;
                        let mut sc = rw.d_slot_chunks;
                        let mut cm = rw.d_chunk_meta;
                        let mut ro = pf_attn_raw;
                        let mut a_rec: [*mut c_void; 12] = [
                            (&mut wy_u as *mut CUdeviceptr).cast(),
                            (&mut wy_w as *mut CUdeviceptr).cast(),
                            (&mut wy_qd as *mut CUdeviceptr).cast(),
                            (&mut wy_ket as *mut CUdeviceptr).cast(),
                            (&mut wy_m as *mut CUdeviceptr).cast(),
                            (&mut wy_gend as *mut CUdeviceptr).cast(),
                            (&mut fl as *mut i32).cast(),
                            (&mut sp_ptrs as *mut CUdeviceptr).cast(),
                            (&mut sm as *mut CUdeviceptr).cast(),
                            (&mut sc as *mut CUdeviceptr).cast(),
                            (&mut cm as *mut CUdeviceptr).cast(),
                            (&mut ro as *mut CUdeviceptr).cast(),
                        ];
                        self.launch_pdl(
                            if use_wy_fp8 {
                                self.fns.ms_gdn_wy_ragged_rec_fp8
                            } else {
                                self.fns.ms_gdn_wy_ragged_rec
                            },
                            96,
                            c_slots,
                            192,
                            &mut a_rec,
                        )?;
                    }
                } else if can_wy_gdn {
                    // Zero-Copy Chunkwise-64 WY GDN (`#530` Pillar 5):
                    // 1) `pf_gdn_conv_norm` runs `32` Q/K blocks ONLY (`-50%` CTAs & `-4.0 GB` V DRAM round-trip!)
                    // 2) `pf_gdn_wy_prep_vconv_chunk64` fuses 4-tap V-conv + SiLU from `pf_qkv` + pre-commit `conv_state`
                    // 3) `pf_gdn_conv_commit` commits trailing 3 slots of all 8192 channels into `conv_state`
                    // 4) `pf_gdn_wy_scan_128cta_chunk64` uses all `110` SMs (`Grid = 128`, `2 CTAs/SM`, `0-ULP` exact!)
                    {
                        let mut qi = pf_qkv;
                        let mut cw = conv_w.ptr;
                        let mut cs = cs_ptr;
                        let mut qo = pf_qkv_norm;
                        let mut sp = start_pos;
                        let mut bb = gdn_b_flag;
                        let mut sm_null: CUdeviceptr = 0;
                        let mut snap_null: CUdeviceptr = 0;
                        let mut args: [*mut c_void; 8] = [
                            (&mut qi as *mut CUdeviceptr).cast(),
                            (&mut cw as *mut CUdeviceptr).cast(),
                            (&mut cs as *mut CUdeviceptr).cast(),
                            (&mut qo as *mut CUdeviceptr).cast(),
                            (&mut sp as *mut i32).cast(),
                            (&mut bb as *mut i32).cast(),
                            (&mut sm_null as *mut CUdeviceptr).cast(),
                            (&mut snap_null as *mut CUdeviceptr).cast(),
                        ];
                        self.launch_pdl(
                            self.fns.pf_gdn_conv_norm,
                            32,
                            (b as u32).div_ceil(16),
                            128,
                            &mut args,
                        )?;
                    }
                    let n_chunks = b.div_ceil(64);
                    let use_wy_fp8 = self.use_wy_fp8_prefill;
                    let slot_u_bytes = (n_chunks * 32 * 4096 * 4) as u64; // 8 KiB/tok (64x128 FP16)
                    let slot_f8_bytes = if use_wy_fp8 {
                        (n_chunks * 32 * 2048 * 4) as u64 // 4 KiB/tok (64x128 E4M3)
                    } else {
                        slot_u_bytes
                    };
                    let slot_m_bytes = if use_wy_fp8 {
                        (n_chunks * 32 * 1024 * 4) as u64 // 2 KiB/tok (64x64 E4M3)
                    } else {
                        (n_chunks * 32 * 2048 * 4) as u64
                    };
                    let mut wy_u = pf_moe_down_out;
                    let mut wy_w = wy_u + slot_u_bytes;
                    let mut wy_qd = wy_w + slot_f8_bytes;
                    let mut wy_ket = wy_qd + slot_f8_bytes;
                    let mut wy_m = wy_ket + slot_f8_bytes;
                    let mut wy_gend = wy_m + slot_m_bytes;
                    let mut qn = pf_qkv_norm;
                    let mut qr = pf_qkv;
                    let mut cw = conv_w.ptr;
                    let mut cs = cs_ptr;
                    let mut sp = start_pos;
                    let mut a = pf_a;
                    let mut bp = pf_b;
                    let mut al = a_log.ptr;
                    let mut db = dt_bias.ptr;
                    let mut bb = gdn_b_flag;
                    let mut a_prep: [*mut c_void; 16] = [
                        (&mut qn as *mut CUdeviceptr).cast(),
                        (&mut qr as *mut CUdeviceptr).cast(),
                        (&mut cw as *mut CUdeviceptr).cast(),
                        (&mut cs as *mut CUdeviceptr).cast(),
                        (&mut sp as *mut i32).cast(),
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
                    let use_wy_fp8 = self.use_wy_fp8_prefill;
                    self.launch_pdl(
                        if use_wy_fp8 {
                            self.fns.pf_gdn_wy_prep_vconv_chunk64_fp8
                        } else {
                            self.fns.pf_gdn_wy_prep_vconv_chunk64
                        },
                        32,
                        n_chunks as u32,
                        128,
                        &mut a_prep,
                    )?;
                    let _ = self.fns.pf_gdn_wy_prep_chunk64;
                    if let Some((local_snap, snap_conv, _)) = snap_gdn {
                        let mut qi = pf_qkv;
                        let mut cs_snap = snap_conv;
                        let mut sp2 = start_pos;
                        let mut bb_snap =
                            (local_snap as i32) | if gdn_bf16_io { 0x4000_0000 } else { 0 };
                        let mut sm_null: CUdeviceptr = 0;
                        let mut snap_null: CUdeviceptr = 0;
                        let mut a_cm_snap: [*mut c_void; 6] = [
                            (&mut qi as *mut CUdeviceptr).cast(),
                            (&mut cs_snap as *mut CUdeviceptr).cast(),
                            (&mut sp2 as *mut i32).cast(),
                            (&mut bb_snap as *mut i32).cast(),
                            (&mut sm_null as *mut CUdeviceptr).cast(),
                            (&mut snap_null as *mut CUdeviceptr).cast(),
                        ];
                        self.launch(self.fns.pf_gdn_conv_commit, 32, 1, 256, &mut a_cm_snap)?;
                    }
                    {
                        let mut qi = pf_qkv;
                        let mut cs2 = cs_ptr;
                        let mut sp2 = start_pos;
                        let mut bb2 = gdn_b_flag;
                        let mut sm_null: CUdeviceptr = 0;
                        let mut snap_null: CUdeviceptr = 0;
                        let mut a_cm: [*mut c_void; 6] = [
                            (&mut qi as *mut CUdeviceptr).cast(),
                            (&mut cs2 as *mut CUdeviceptr).cast(),
                            (&mut sp2 as *mut i32).cast(),
                            (&mut bb2 as *mut i32).cast(),
                            (&mut sm_null as *mut CUdeviceptr).cast(),
                            (&mut snap_null as *mut CUdeviceptr).cast(),
                        ];
                        self.launch(self.fns.pf_gdn_conv_commit, 32, 1, 256, &mut a_cm)?;
                    }
                    self.launch_wy_scan_with_align64_snap(
                        use_wy_fp8,
                        gdn_b_flag,
                        n_chunks,
                        wy_u,
                        wy_w,
                        wy_qd,
                        wy_ket,
                        wy_m,
                        wy_gend,
                        ss_ptr,
                        pf_attn_raw,
                        snap_gdn,
                    )?;
                } else {
                    {
                        let mut qi = pf_qkv;
                        let mut cw = conv_w.ptr;
                        let mut cs = cs_ptr;
                        let mut qo = pf_qkv_norm;
                        let mut sp = start_pos;
                        let mut bb = b_i32;
                        let mut sm_null: CUdeviceptr = 0;
                        let mut snap_null: CUdeviceptr = 0;
                        let mut args: [*mut c_void; 8] = [
                            (&mut qi as *mut CUdeviceptr).cast(),
                            (&mut cw as *mut CUdeviceptr).cast(),
                            (&mut cs as *mut CUdeviceptr).cast(),
                            (&mut qo as *mut CUdeviceptr).cast(),
                            (&mut sp as *mut i32).cast(),
                            (&mut bb as *mut i32).cast(),
                            (&mut sm_null as *mut CUdeviceptr).cast(),
                            (&mut snap_null as *mut CUdeviceptr).cast(),
                        ];
                        self.launch(self.fns.pf_gdn_conv_norm, 64, b as u32, 128, &mut args)?;
                        let mut snap_null: CUdeviceptr = 0;
                        let mut a_cm: [*mut c_void; 6] = [
                            (&mut qi as *mut CUdeviceptr).cast(),
                            (&mut cs as *mut CUdeviceptr).cast(),
                            (&mut sp as *mut i32).cast(),
                            (&mut bb as *mut i32).cast(),
                            (&mut sm_null as *mut CUdeviceptr).cast(),
                            (&mut snap_null as *mut CUdeviceptr).cast(),
                        ];
                        self.launch(self.fns.pf_gdn_conv_commit, 32, 1, 256, &mut a_cm)?;
                    }
                    let mut qn = pf_qkv_norm;
                    let mut a = pf_a;
                    let mut bp = pf_b;
                    let mut al = a_log.ptr;
                    let mut db = dt_bias.ptr;
                    let mut ss_in_null: CUdeviceptr = 0;
                    let mut ss = ss_ptr;
                    let mut ro = pf_attn_raw;
                    let mut bb = b_i32;
                    let mut sm_null: CUdeviceptr = 0;
                    let mut args: [*mut c_void; 10] = [
                        (&mut qn as *mut CUdeviceptr).cast(),
                        (&mut a as *mut CUdeviceptr).cast(),
                        (&mut bp as *mut CUdeviceptr).cast(),
                        (&mut al as *mut CUdeviceptr).cast(),
                        (&mut db as *mut CUdeviceptr).cast(),
                        (&mut ss_in_null as *mut CUdeviceptr).cast(),
                        (&mut ss as *mut CUdeviceptr).cast(),
                        (&mut ro as *mut CUdeviceptr).cast(),
                        (&mut bb as *mut i32).cast(),
                        (&mut sm_null as *mut CUdeviceptr).cast(),
                    ];
                    self.launch(self.fns.gdn_verify_8col, 256, 1, 256, &mut args)?;
                }
                match (
                    out_proj,
                    self.pf_scratch
                        .as_ref()
                        .filter(|pf| b * 4096 * 2 <= pf.x_bf16.byte_len),
                ) {
                    (DenseWeight::Bf16(op_buf), Some(pf_ref)) => {
                        let mut ro = pf_attn_raw;
                        let mut z = pf_z;
                        let mut nw = norm_w.ptr;
                        let mut ao_null: CUdeviceptr = 0;
                        let mut aob = pf_ref.x_bf16.ptr;
                        let mut oq_null: CUdeviceptr = 0;
                        let mut osc_null: CUdeviceptr = 0;
                        let mut qf = -1i32;
                        let mut args: [*mut c_void; 8] = [
                            (&mut ro as *mut CUdeviceptr).cast(),
                            (&mut z as *mut CUdeviceptr).cast(),
                            (&mut nw as *mut CUdeviceptr).cast(),
                            (&mut ao_null as *mut CUdeviceptr).cast(),
                            (&mut aob as *mut CUdeviceptr).cast(),
                            (&mut oq_null as *mut CUdeviceptr).cast(),
                            (&mut osc_null as *mut CUdeviceptr).cast(),
                            (&mut qf as *mut i32).cast(),
                        ];
                        self.launch(self.fns.pf_gdn_out_norm, 32, b as u32, 128, &mut args)?;
                        pf_ref.x_bf16_src.set(0);
                        self.pf_gemm_bf16_from_xb(
                            op_buf.ptr,
                            pf_ref.x_bf16.ptr,
                            pf_branch,
                            0,
                            b_i32,
                            Q4_D as i32,
                            4096,
                            0,
                        )?;
                    }
                    _ => {
                        if let (Some(out_nv), Some(pf_ref)) = (
                            self.pf_layer_nvfp4[l]
                                .as_ref()
                                .and_then(|nv| nv.attn_out.as_ref()),
                            self.pf_scratch
                                .as_ref()
                                .filter(|pf_ref| b >= 32 && b * 4096 * 2 <= pf_ref.x_bf16.byte_len),
                        ) {
                            let mut ro = pf_attn_raw;
                            let mut z = pf_z;
                            let mut nw = norm_w.ptr;
                            let mut ao_null: CUdeviceptr = 0;
                            let mut aob = pf_ref.x_bf16.ptr;
                            let mut oq_null: CUdeviceptr = 0;
                            let mut osc_null: CUdeviceptr = 0;
                            let mut qf = if gdn_bf16_io { 0x100i32 } else { -1i32 };
                            let mut args: [*mut c_void; 8] = [
                                (&mut ro as *mut CUdeviceptr).cast(),
                                (&mut z as *mut CUdeviceptr).cast(),
                                (&mut nw as *mut CUdeviceptr).cast(),
                                (&mut ao_null as *mut CUdeviceptr).cast(),
                                (&mut aob as *mut CUdeviceptr).cast(),
                                (&mut oq_null as *mut CUdeviceptr).cast(),
                                (&mut osc_null as *mut CUdeviceptr).cast(),
                                (&mut qf as *mut i32).cast(),
                            ];
                            self.launch_pdl(
                                self.fns.pf_gdn_out_norm_vec,
                                4,
                                b as u32,
                                256,
                                &mut args,
                            )?;
                            pf_ref.x_bf16_src.set(0);
                            let x_codes = pf_ref.flist_xq.ptr;
                            let x_sc = pf_ref.flist_xq.ptr + (b * 2048) as u64;
                            let x_gs = pf_ref.flist_xsc.ptr;
                            self.pf_launch_quant_nvfp4_1term(
                                pf_ref.x_bf16.ptr,
                                x_codes,
                                x_sc,
                                x_gs,
                                b,
                                4096,
                                true,
                            )?;
                            self.pf_launch_nvfp4_streamk(
                                out_nv,
                                x_codes,
                                x_sc,
                                x_gs,
                                pf_branch,
                                0,
                                b_i32,
                                4096,
                                Q4_D as i32,
                                Q4_D as i32,
                                0,
                                0,
                                if want_branch_bf16 { 0x200 } else { 0 },
                            )?;
                            return Ok(want_branch_bf16);
                        }
                        let pf_out_plane = self.pf_layer_w8[l]
                            .as_ref()
                            .and_then(|w| w.attn_out_i8.as_ref().map(|p| (w.is_fp8, p)));
                        let op_qfmt = if let Some((is_fp8_o, _)) = pf_out_plane {
                            if is_fp8_o {
                                3i32
                            } else {
                                0i32
                            }
                        } else {
                            match out_proj {
                                DenseWeight::BlockQuant(bq) => {
                                    if bq.fmt == dense_quant::Q4DenseFmt::Fp8 {
                                        3i32
                                    } else {
                                        0i32
                                    }
                                }
                                DenseWeight::Q8 { .. } => 0i32,
                                DenseWeight::Bf16(_) => -1i32,
                            }
                        };
                        let (can_fuse_op_q, oq_ptr, osc_ptr) = self
                            .pf_scratch
                            .as_ref()
                            .filter(|pf_ref| {
                                op_qfmt >= 0
                                    && b >= 32
                                    && b * 4096 <= pf_ref.flist_xq.byte_len
                                    && b * 32 * 4 <= pf_ref.flist_xsc.byte_len
                            })
                            .map_or((false, 0, 0), |pf_ref| {
                                (true, pf_ref.flist_xq.ptr, pf_ref.flist_xsc.ptr)
                            });
                        let mut ro = pf_attn_raw;
                        let mut z = pf_z;
                        let mut nw = norm_w.ptr;
                        let mut ao = if can_fuse_op_q { 0 } else { pf_attn_out };
                        let mut aob_null: CUdeviceptr = 0;
                        let mut oq = oq_ptr;
                        let mut osc = osc_ptr;
                        let mut qf_raw = if can_fuse_op_q { op_qfmt } else { -1 };
                        let mut qf = if gdn_bf16_io {
                            0x100 + (qf_raw + 1)
                        } else {
                            qf_raw
                        };
                        let _ = &mut qf_raw;
                        let mut args: [*mut c_void; 8] = [
                            (&mut ro as *mut CUdeviceptr).cast(),
                            (&mut z as *mut CUdeviceptr).cast(),
                            (&mut nw as *mut CUdeviceptr).cast(),
                            (&mut ao as *mut CUdeviceptr).cast(),
                            (&mut aob_null as *mut CUdeviceptr).cast(),
                            (&mut oq as *mut CUdeviceptr).cast(),
                            (&mut osc as *mut CUdeviceptr).cast(),
                            (&mut qf as *mut i32).cast(),
                        ];
                        self.launch_pdl(self.fns.pf_gdn_out_norm_vec, 4, b as u32, 256, &mut args)?;
                        let _ = self.fns.pf_gdn_out_norm;
                        if can_fuse_op_q {
                            if let Some((is_fp8_o, (oi, os))) = pf_out_plane {
                                self.pf_launch_w8a8_streamk(
                                    oi.ptr,
                                    os.ptr,
                                    oq_ptr,
                                    osc_ptr,
                                    pf_branch,
                                    0,
                                    0,
                                    0,
                                    b_i32,
                                    4096,
                                    Q4_D as i32,
                                    0,
                                    0,
                                    0,
                                    1,
                                    (if is_fp8_o { 0x100 } else { 0 })
                                        | (if want_branch_bf16 { 0x200 } else { 0 }),
                                )?;
                                return Ok(want_branch_bf16);
                            }
                        }
                        if let Some(pf_ref) = self.pf_scratch.as_ref() {
                            if can_fuse_op_q {
                                pf_ref.x_q8_src.set(pf_attn_out);
                                pf_ref.x_quant_fmt.set(op_qfmt);
                            } else {
                                pf_ref.x_q8_src.set(0);
                                pf_ref.x_quant_fmt.set(-1);
                            }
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
                }
                Ok(false)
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
                let pf_idx_proj = pf_qkv_norm;
                let mut idx_already_projected = false;
                let used_fused_qsa_in = if let (Some(w8), Some(pf_ref)) = (
                    self.pf_layer_w8[l].as_ref(),
                    self.pf_scratch.as_ref().filter(|_| b >= 32),
                ) {
                    let req_fmt = if w8.is_fp8 { 3 } else { 0 };
                    if pf_ref.pf_x_q8_fmt.get() == req_fmt {
                        let n3 = w8.attn_in_n.3;
                        idx_already_projected = n3 > 0;
                        self.pf_launch_w8a8_streamk(
                            w8.attn_in_i8.ptr,
                            w8.attn_in_sc.ptr,
                            pf_ref.x_q8.ptr,
                            pf_ref.x_sc.ptr,
                            pf_qkv,
                            pf_k_tmp,
                            pf_v_tmp,
                            if n3 > 0 { pf_idx_proj } else { 0 },
                            b_i32,
                            Q4_D as i32,
                            8192,
                            512,
                            512,
                            n3,
                            1,
                            if w8.is_fp8 { 0x100 } else { 0 },
                        )?;
                        true
                    } else {
                        false
                    }
                } else {
                    match (
                        q_proj,
                        k_proj,
                        v_proj,
                        self.pf_scratch
                            .as_ref()
                            .filter(|pf_ref| b >= 32 && pf_ref.pf_x_q8_fmt.get() == 0),
                    ) {
                        (
                            DenseWeight::BlockQuant(bq_q),
                            DenseWeight::BlockQuant(bq_k),
                            DenseWeight::BlockQuant(bq_v),
                            Some(pf_ref),
                        ) if bq_q.fmt != dense_quant::Q4DenseFmt::Fp8
                            && bq_k.fmt != dense_quant::Q4DenseFmt::Fp8
                            && bq_v.fmt != dense_quant::Q4DenseFmt::Fp8 =>
                        {
                            self.pf_unpack_bq_scratch(
                                bq_q,
                                pf_ref.unpack_w_i8.ptr,
                                pf_ref.unpack_w_sc.ptr,
                                8192,
                                Q4_D,
                            )?;
                            self.pf_unpack_bq_scratch(
                                bq_k,
                                pf_ref.unpack_w_i8.ptr + (8192 * Q4_D) as u64,
                                pf_ref.unpack_w_sc.ptr + (8192 * 16 * 2) as u64,
                                512,
                                Q4_D,
                            )?;
                            self.pf_unpack_bq_scratch(
                                bq_v,
                                pf_ref.unpack_w_i8.ptr + (8704 * Q4_D) as u64,
                                pf_ref.unpack_w_sc.ptr + (8704 * 16 * 2) as u64,
                                512,
                                Q4_D,
                            )?;
                            let n3 = match index_qk_proj {
                                Some(DenseWeight::BlockQuant(bqi))
                                    if bqi.fmt != dense_quant::Q4DenseFmt::Fp8 =>
                                {
                                    self.pf_unpack_bq_scratch(
                                        bqi,
                                        pf_ref.unpack_w_i8.ptr + (9216 * Q4_D) as u64,
                                        pf_ref.unpack_w_sc.ptr + (9216 * 16 * 2) as u64,
                                        640,
                                        Q4_D,
                                    )?;
                                    640
                                }
                                _ => 0,
                            };
                            idx_already_projected = n3 > 0;
                            self.pf_launch_w8a8_streamk(
                                pf_ref.unpack_w_i8.ptr,
                                pf_ref.unpack_w_sc.ptr,
                                pf_ref.x_q8.ptr,
                                pf_ref.x_sc.ptr,
                                pf_qkv,
                                pf_k_tmp,
                                pf_v_tmp,
                                if n3 > 0 { pf_idx_proj } else { 0 },
                                b_i32,
                                Q4_D as i32,
                                8192,
                                512,
                                512,
                                n3,
                                1,
                                0,
                            )?;
                            true
                        }
                        _ => false,
                    }
                };
                if !used_fused_qsa_in {
                    self.pf_gemm_dense(q_proj, pf_x, pf_qkv, b_i32, 8192, Q4_D as i32, 0)?;
                    self.pf_gemm_dense(k_proj, pf_x, pf_k_tmp, b_i32, 512, Q4_D as i32, 0)?;
                    self.pf_gemm_dense(v_proj, pf_x, pf_v_tmp, b_i32, 512, Q4_D as i32, 0)?;
                }
                if let Some(rw) = ragged {
                    let qi = rw.layer_attn_idx[l];
                    let pf_idx_q_fp16 = pf_qkv_norm + (b * 640 * 4) as u64;
                    if let Some(idx_proj) = index_qk_proj {
                        if !idx_already_projected {
                            self.pf_gemm_dense(
                                idx_proj,
                                pf_x,
                                pf_idx_proj,
                                b_i32,
                                640,
                                Q4_D as i32,
                                0,
                            )?;
                        }
                    }
                    let is_bf16_o = matches!(o_proj, DenseWeight::Bf16(_))
                        && self
                            .pf_scratch
                            .as_ref()
                            .is_some_and(|pf| b * 4096 * 2 <= pf.x_bf16.byte_len);
                    let pf_o_plane = self.pf_layer_w8[l]
                        .as_ref()
                        .and_then(|w| w.attn_out_i8.as_ref().map(|p| (w.is_fp8, p)));
                    let o_qfmt = if let Some((is_fp8_o, _)) = pf_o_plane {
                        if is_fp8_o {
                            3i32
                        } else {
                            0i32
                        }
                    } else {
                        match o_proj {
                            DenseWeight::BlockQuant(bq) => {
                                if bq.fmt == dense_quant::Q4DenseFmt::Fp8 {
                                    3i32
                                } else {
                                    0i32
                                }
                            }
                            DenseWeight::Q8 { .. } => 0i32,
                            DenseWeight::Bf16(_) => -1i32,
                        }
                    };
                    // Issue #1058 + #1032: Align NVFP4 QSA TC prefill threshold (`>= 32`) with
                    // single-slot `gdn_qsa.rs` and Lean 4 `#1032` (`qwen4WyPrefillMinBatch1032 = 32`)
                    // so `32..511`-token cached/single-flight suffixes match cold solo at `0-ULP`.
                    let nvfp4_ragged_use_tc = rw.plan.slot_meta.iter().all(|sm| sm.len >= 32);
                    let (can_fuse_o_q, oq_base, osc_base) = if is_bf16_o {
                        (false, 0, 0)
                    } else {
                        self.pf_scratch
                            .as_ref()
                            .filter(|pf_ref| {
                                (self.kv_mode != 2 || nvfp4_ragged_use_tc)
                                    && o_qfmt >= 0
                                    && b >= 32
                                    && b * 4096 <= pf_ref.flist_xq.byte_len
                                    && b * 32 * 4 <= pf_ref.flist_xsc.byte_len
                            })
                            .map_or((false, 0, 0), |pf_ref| {
                                (true, pf_ref.flist_xq.ptr, pf_ref.flist_xsc.ptr)
                            })
                    };
                    let pf_o_nv = self.pf_layer_nvfp4[l]
                        .as_ref()
                        .and_then(|nv| nv.attn_out.as_ref());
                    let x_bf16_bytes = self
                        .pf_scratch
                        .as_ref()
                        .map_or(0u64, |pf_ref| pf_ref.x_bf16.byte_len as u64);
                    let use_o_nv = crate::generated_low_ir::q4_qsa_use_o_nv_1442_ir(
                        is_bf16_o,
                        pf_o_nv.is_some(),
                        self.kv_mode as u64,
                        nvfp4_ragged_use_tc,
                        b as u64,
                        x_bf16_bytes,
                    );
                    let sm_major = self
                        .ctx
                        .compute_capability()
                        .map_or(0u64, |(maj, _)| maj as u64);
                    let use_fp4_tc = crate::generated_low_ir::q4_qsa_fp4_tc_eligible_1442_ir(
                        self.kv_mode as u64,
                        sm_major,
                        self.hot_env.qsa_fp4_tc,
                    );
                    let mut qn = q_norm.ptr;
                    let mut kn = k_norm.ptr;
                    let mut ifr = self.inv_freq32.ptr;
                    let mut ki8 = self.kv_mode;
                    let mut ki8_attn = self.qsa_kv_flags();
                    let mut zc = self.zero_centered;
                    for (s, sm) in rw.plan.slot_meta.iter().enumerate() {
                        let row0 = sm.row0 as usize;
                        let sb = sm.len as usize;
                        let mut sb_i32 = sm.len;
                        let mut s_pos = sm.pos0;
                        let [mut kc, mut vc, mut ks, mut vs, irk_ptr, ibk_ptr] =
                            rw.qsa_slot_ptrs[qi][s];
                        let mut qp = pf_qkv + (row0 * 8192 * 4) as u64;
                        let mut kp = pf_k_tmp + (row0 * 512 * 4) as u64;
                        let mut vp = pf_v_tmp + (row0 * 512 * 4) as u64;
                        let mut qo = pf_q_rot + (row0 * 4096 * 4) as u64;
                        let mut qg = pf_q_gate + (row0 * 4096 * 4) as u64;
                        {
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
                                (&mut s_pos as *mut i32).cast(),
                                (&mut ki8 as *mut i32).cast(),
                                (&mut zc as *mut i32).cast(),
                            ];
                            self.launch_pdl(
                                self.fns.pf_qsa_norm_rope_kv_write,
                                1,
                                sb as u32,
                                256,
                                &mut args,
                            )?;
                        }
                        let mut sel_slot_ptr: CUdeviceptr = 0;
                        if let (Some(_), Some(iqn), Some(ikn)) =
                            (index_qk_proj, idx_q_norm, idx_k_norm)
                        {
                            let mut ip = pf_idx_proj + (row0 * 640 * 4) as u64;
                            let mut iqo = pf_idx_q_fp16 + (row0 * 4 * 128 * 2) as u64;
                            let mut qnw = iqn.ptr;
                            let mut knw = ikn.ptr;
                            let mut irk = irk_ptr;
                            let mut ibk = ibk_ptr;
                            let mut ia: [*mut c_void; 9] = [
                                (&mut ip as *mut CUdeviceptr).cast(),
                                (&mut qnw as *mut CUdeviceptr).cast(),
                                (&mut knw as *mut CUdeviceptr).cast(),
                                (&mut ifr as *mut CUdeviceptr).cast(),
                                (&mut irk as *mut CUdeviceptr).cast(),
                                (&mut s_pos as *mut i32).cast(),
                                (&mut zc as *mut i32).cast(),
                                (&mut iqo as *mut CUdeviceptr).cast(),
                                (&mut ibk as *mut CUdeviceptr).cast(),
                            ];
                            self.launch_pdl(self.fns.pf_qsa_idx_prep, 5, sb as u32, 128, &mut ia)?;
                            let mut ca: [*mut c_void; 4] = [
                                (&mut ip as *mut CUdeviceptr).cast(),
                                (&mut irk as *mut CUdeviceptr).cast(),
                                (&mut s_pos as *mut i32).cast(),
                                (&mut sb_i32 as *mut i32).cast(),
                            ];
                            self.launch(self.fns.pf_qsa_idx_ring_commit, 1, 1, 128, &mut ca)?;
                            if let Some(q8) = self.qsa_idx_q8_1567.as_ref() {
                                let start_blk = (s_pos as usize) >> 2;
                                let end_blk = (s_pos as usize + sb) >> 2;
                                if end_blk > start_blk {
                                    let n_new = end_blk - start_blk;
                                    let mut ibk_q = ibk;
                                    let mut iq8_q = q8.layers[l / 4].ptr;
                                    let mut sb_i32 = start_blk as i32;
                                    let mut nn_i32 = n_new as i32;
                                    let q_ctas = n_new.div_ceil(8).min(512) as u32;
                                    let mut qa: [*mut c_void; 4] = [
                                        (&mut ibk_q as *mut CUdeviceptr).cast(),
                                        (&mut iq8_q as *mut CUdeviceptr).cast(),
                                        (&mut sb_i32 as *mut i32).cast(),
                                        (&mut nn_i32 as *mut i32).cast(),
                                    ];
                                    self.launch_pdl(
                                        self.fns.qsa_quant_idx_q8_blocks_1567,
                                        q_ctas,
                                        1,
                                        256,
                                        &mut qa,
                                    )?;
                                }
                            }
                            let max_n_blocks = ((s_pos as usize + sb) >> 2).max(1);
                            if max_n_blocks > 512 {
                                let pf_sel = pf_z;
                                let pf_scores = pf_moe_down_out;
                                let mstride = max_n_blocks.next_multiple_of(32);
                                let l2_sub_cap = ((self.l2_cache_bytes / 2).max(8 * 1024 * 1024)
                                    / (mstride * 4))
                                    .max(32);
                                let md_f32_cap = self
                                    .pf_scratch
                                    .as_ref()
                                    .map_or(b * Q4_TOP_K * Q4_D, |pf| pf.moe_down_out.byte_len / 4);
                                let sub_cap = (md_f32_cap / mstride).min(l2_sub_cap).clamp(1, sb);
                                let mut t0 = 0usize;
                                while t0 < sb {
                                    let sb_cnt = (sb - t0).min(sub_cap);
                                    let mut iqo_sub = iqo + (t0 * 4 * 128 * 2) as u64;
                                    let mut ibk2 = ibk_ptr;
                                    let mut sp_sub = s_pos + t0 as i32;
                                    let mut sb_sub = sb_cnt as i32;
                                    let mut ms_i32 = mstride as i32;
                                    let mut isc = pf_scores;
                                    let mut sa: [*mut c_void; 6] = [
                                        (&mut iqo_sub as *mut CUdeviceptr).cast(),
                                        (&mut ibk2 as *mut CUdeviceptr).cast(),
                                        (&mut sp_sub as *mut i32).cast(),
                                        (&mut sb_sub as *mut i32).cast(),
                                        (&mut ms_i32 as *mut i32).cast(),
                                        (&mut isc as *mut CUdeviceptr).cast(),
                                    ];
                                    let score_gy = sb_cnt.div_ceil(32);
                                    let wave_ctas = (self.sm_count as usize).max(16) * 3;
                                    let score_gx = max_n_blocks
                                        .div_ceil(32)
                                        .min((wave_ctas / score_gy).max(1));
                                    self.launch_pdl(
                                        self.fns.pf_qsa_score_blocks_tc,
                                        score_gx as u32,
                                        score_gy as u32,
                                        256,
                                        &mut sa,
                                    )?;
                                    let mut sel_sub = pf_sel + (t0 * 512 * 4) as u64;
                                    let mut sm_null: CUdeviceptr = 0;
                                    let mut ra: [*mut c_void; 5] = [
                                        (&mut isc as *mut CUdeviceptr).cast(),
                                        (&mut sp_sub as *mut i32).cast(),
                                        (&mut ms_i32 as *mut i32).cast(),
                                        (&mut sel_sub as *mut CUdeviceptr).cast(),
                                        (&mut sm_null as *mut CUdeviceptr).cast(),
                                    ];
                                    self.launch_qsa_select_top512(
                                        sb_cnt as u32,
                                        max_n_blocks,
                                        &mut ra,
                                    )?;
                                    t0 += sb_cnt;
                                }
                                sel_slot_ptr = pf_sel;
                            }
                        }
                        if is_bf16_o {
                            let aob = self.pf_scratch.as_ref().unwrap().x_bf16.ptr
                                + (row0 * 4096 * 2) as u64;
                            self.launch_bf16_qsa_flash_attn_931(
                                qo,
                                qg,
                                kc,
                                vc,
                                ks,
                                vs,
                                aob,
                                s_pos,
                                sb_i32,
                                ki8_attn,
                                sel_slot_ptr,
                            )?;
                        } else if can_fuse_o_q || use_o_nv {
                            let mut ao_null: CUdeviceptr = 0;
                            let aob_slot = if use_o_nv {
                                self.pf_scratch.as_ref().unwrap().x_bf16.ptr
                                    + (row0 * 4096 * 2) as u64
                            } else {
                                0
                            };
                            let oq_slot = if use_o_nv {
                                0
                            } else {
                                oq_base + (row0 * 1024 * 4) as u64
                            };
                            let osc_slot = if use_o_nv {
                                0
                            } else {
                                osc_base + (row0 * 32 * 4) as u64
                            };
                            let mut qf = if use_o_nv { -1 } else { o_qfmt };
                            if sel_slot_ptr == 0 {
                                let mut aob = aob_slot;
                                let mut oq = oq_slot;
                                let mut osc = osc_slot;
                                let mut a2: [*mut c_void; 15] = [
                                    (&mut qo as *mut CUdeviceptr).cast(),
                                    (&mut qg as *mut CUdeviceptr).cast(),
                                    (&mut kc as *mut CUdeviceptr).cast(),
                                    (&mut vc as *mut CUdeviceptr).cast(),
                                    (&mut ks as *mut CUdeviceptr).cast(),
                                    (&mut vs as *mut CUdeviceptr).cast(),
                                    (&mut ao_null as *mut CUdeviceptr).cast(),
                                    (&mut aob as *mut CUdeviceptr).cast(),
                                    (&mut oq as *mut CUdeviceptr).cast(),
                                    (&mut osc as *mut CUdeviceptr).cast(),
                                    (&mut qf as *mut i32).cast(),
                                    (&mut s_pos as *mut i32).cast(),
                                    (&mut sb_i32 as *mut i32).cast(),
                                    (&mut ki8_attn as *mut i32).cast(),
                                    (&mut sel_slot_ptr as *mut CUdeviceptr).cast(),
                                ];
                                if use_fp4_tc {
                                    self.launch_pdl(
                                        self.fns.pf_qsa_flash_attn_2q_sparse_fp4,
                                        2,
                                        (sb as u32).div_ceil(2),
                                        128,
                                        &mut a2,
                                    )?;
                                } else {
                                    self.launch_pdl(
                                        self.fns.pf_qsa_flash_attn_2q_pdl,
                                        2,
                                        (sb as u32).div_ceil(4),
                                        256,
                                        &mut a2,
                                    )?;
                                }
                            } else {
                                let dense_b = (2048 - s_pos).clamp(0, sb_i32) as usize;
                                if dense_b > 0 {
                                    let mut aob_d = aob_slot;
                                    let mut oq_d = oq_slot;
                                    let mut osc_d = osc_slot;
                                    let mut bb_d = dense_b as i32;
                                    let mut sel_null: CUdeviceptr = 0;
                                    let mut a_dense: [*mut c_void; 15] = [
                                        (&mut qo as *mut CUdeviceptr).cast(),
                                        (&mut qg as *mut CUdeviceptr).cast(),
                                        (&mut kc as *mut CUdeviceptr).cast(),
                                        (&mut vc as *mut CUdeviceptr).cast(),
                                        (&mut ks as *mut CUdeviceptr).cast(),
                                        (&mut vs as *mut CUdeviceptr).cast(),
                                        (&mut ao_null as *mut CUdeviceptr).cast(),
                                        (&mut aob_d as *mut CUdeviceptr).cast(),
                                        (&mut oq_d as *mut CUdeviceptr).cast(),
                                        (&mut osc_d as *mut CUdeviceptr).cast(),
                                        (&mut qf as *mut i32).cast(),
                                        (&mut s_pos as *mut i32).cast(),
                                        (&mut bb_d as *mut i32).cast(),
                                        (&mut ki8_attn as *mut i32).cast(),
                                        (&mut sel_null as *mut CUdeviceptr).cast(),
                                    ];
                                    if use_fp4_tc {
                                        self.launch_pdl(
                                            self.fns.pf_qsa_flash_attn_2q_sparse_fp4,
                                            2,
                                            (dense_b as u32).div_ceil(2),
                                            128,
                                            &mut a_dense,
                                        )?;
                                    } else {
                                        self.launch_pdl(
                                            self.fns.pf_qsa_flash_attn_2q_pdl,
                                            2,
                                            (dense_b as u32).div_ceil(4),
                                            256,
                                            &mut a_dense,
                                        )?;
                                    }
                                }
                                if sb > dense_b {
                                    let sparse_b = sb - dense_b;
                                    let mut qo_s = qo + (dense_b * 4096 * 4) as u64;
                                    let mut qg_s = qg + (dense_b * 4096 * 4) as u64;
                                    let mut aob_s = if use_o_nv {
                                        aob_slot + (dense_b * 4096 * 2) as u64
                                    } else {
                                        0
                                    };
                                    let mut oq_s = if use_o_nv {
                                        0
                                    } else {
                                        oq_slot + (dense_b * 1024 * 4) as u64
                                    };
                                    let mut osc_s = if use_o_nv {
                                        0
                                    } else {
                                        osc_slot + (dense_b * 32 * 4) as u64
                                    };
                                    let mut sp_s = s_pos + dense_b as i32;
                                    let mut bb_s = sparse_b as i32;
                                    let mut sel_s = sel_slot_ptr + (dense_b * 512 * 4) as u64;
                                    let mut a_sparse: [*mut c_void; 15] = [
                                        (&mut qo_s as *mut CUdeviceptr).cast(),
                                        (&mut qg_s as *mut CUdeviceptr).cast(),
                                        (&mut kc as *mut CUdeviceptr).cast(),
                                        (&mut vc as *mut CUdeviceptr).cast(),
                                        (&mut ks as *mut CUdeviceptr).cast(),
                                        (&mut vs as *mut CUdeviceptr).cast(),
                                        (&mut ao_null as *mut CUdeviceptr).cast(),
                                        (&mut aob_s as *mut CUdeviceptr).cast(),
                                        (&mut oq_s as *mut CUdeviceptr).cast(),
                                        (&mut osc_s as *mut CUdeviceptr).cast(),
                                        (&mut qf as *mut i32).cast(),
                                        (&mut sp_s as *mut i32).cast(),
                                        (&mut bb_s as *mut i32).cast(),
                                        (&mut ki8_attn as *mut i32).cast(),
                                        (&mut sel_s as *mut CUdeviceptr).cast(),
                                    ];
                                    self.launch_pdl(
                                        if self.kv_mode == 1 {
                                            self.fns.pf_qsa_flash_attn_2q_sparse_i8
                                        } else if use_fp4_tc {
                                            self.fns.pf_qsa_flash_attn_2q_sparse_fp4
                                        } else {
                                            self.fns.pf_qsa_flash_attn_2q_sparse
                                        },
                                        2,
                                        (sparse_b as u32).div_ceil(2),
                                        128,
                                        &mut a_sparse,
                                    )?;
                                }
                            }
                        } else {
                            let mut ao = pf_attn_out + (row0 * 4096 * 4) as u64;
                            let mut aob_null: CUdeviceptr = 0;
                            let mut a2: [*mut c_void; 12] = [
                                (&mut qo as *mut CUdeviceptr).cast(),
                                (&mut qg as *mut CUdeviceptr).cast(),
                                (&mut kc as *mut CUdeviceptr).cast(),
                                (&mut vc as *mut CUdeviceptr).cast(),
                                (&mut ks as *mut CUdeviceptr).cast(),
                                (&mut vs as *mut CUdeviceptr).cast(),
                                (&mut ao as *mut CUdeviceptr).cast(),
                                (&mut aob_null as *mut CUdeviceptr).cast(),
                                (&mut s_pos as *mut i32).cast(),
                                (&mut sb_i32 as *mut i32).cast(),
                                (&mut ki8_attn as *mut i32).cast(),
                                (&mut sel_slot_ptr as *mut CUdeviceptr).cast(),
                            ];
                            if self.kv_mode == 2 {
                                self.launch(
                                    self.fns.pf_qsa_flash_attn_nvfp4,
                                    2,
                                    sb as u32,
                                    256,
                                    &mut a2,
                                )?;
                            } else if sel_slot_ptr != 0 && s_pos >= 4096 {
                                self.launch(
                                    self.fns.pf_qsa_flash_attn_2q,
                                    2,
                                    (sb as u32).div_ceil(2),
                                    128,
                                    &mut a2,
                                )?;
                            } else {
                                self.launch(
                                    self.fns.pf_qsa_flash_attn,
                                    2,
                                    (sb as u32).div_ceil(4),
                                    256,
                                    &mut a2,
                                )?;
                            }
                        }
                    }
                    // Single batched `o_proj` across all `B_tot` rows (`1x` weight read)!
                    if let (true, DenseWeight::Bf16(op_buf), Some(pf_ref)) =
                        (is_bf16_o, o_proj, self.pf_scratch.as_ref())
                    {
                        pf_ref.x_bf16_src.set(0);
                        self.pf_gemm_bf16_from_xb(
                            op_buf.ptr,
                            pf_ref.x_bf16.ptr,
                            pf_branch,
                            0,
                            b_i32,
                            Q4_D as i32,
                            4096,
                            0,
                        )?;
                        return Ok(false);
                    }
                    if let (true, Some(out_nv), Some(pf_ref)) =
                        (use_o_nv, pf_o_nv, self.pf_scratch.as_ref())
                    {
                        pf_ref.x_bf16_src.set(0);
                        let x_codes = pf_ref.flist_xq.ptr;
                        let x_sc = pf_ref.flist_xq.ptr + (b * 2048) as u64;
                        let x_gs = pf_ref.flist_xsc.ptr;
                        self.pf_launch_quant_nvfp4_1term(
                            pf_ref.x_bf16.ptr,
                            x_codes,
                            x_sc,
                            x_gs,
                            b,
                            4096,
                            true,
                        )?;
                        self.pf_launch_nvfp4_streamk(
                            out_nv,
                            x_codes,
                            x_sc,
                            x_gs,
                            pf_branch,
                            0,
                            b_i32,
                            4096,
                            Q4_D as i32,
                            Q4_D as i32,
                            0,
                            0,
                            if want_branch_bf16 { 0x200 } else { 0 },
                        )?;
                        return Ok(want_branch_bf16);
                    }
                    if can_fuse_o_q {
                        if let Some((is_fp8_o, (oi, os))) = pf_o_plane {
                            self.pf_launch_w8a8_streamk(
                                oi.ptr,
                                os.ptr,
                                oq_base,
                                osc_base,
                                pf_branch,
                                0,
                                0,
                                0,
                                b_i32,
                                4096,
                                Q4_D as i32,
                                0,
                                0,
                                0,
                                1,
                                (if is_fp8_o { 0x100 } else { 0 })
                                    | (if want_branch_bf16 { 0x200 } else { 0 }),
                            )?;
                            return Ok(want_branch_bf16);
                        }
                        if let Some(pf_ref) = self.pf_scratch.as_ref() {
                            pf_ref.x_q8_src.set(pf_attn_out);
                            pf_ref.x_quant_fmt.set(o_qfmt);
                        }
                        self.pf_gemm_dense(
                            o_proj,
                            pf_attn_out,
                            pf_branch,
                            b_i32,
                            Q4_D as i32,
                            4096,
                            0,
                        )?;
                        return Ok(false);
                    }
                    if let Some(pf_ref) = self.pf_scratch.as_ref() {
                        pf_ref.x_q8_src.set(0);
                        pf_ref.x_quant_fmt.set(-1);
                    }
                    self.pf_gemm_dense(
                        o_proj,
                        pf_attn_out,
                        pf_branch,
                        b_i32,
                        Q4_D as i32,
                        4096,
                        0,
                    )?;
                    return Ok(false);
                }
                let mut qp = pf_qkv;
                let mut kp = pf_k_tmp;
                let mut vp = pf_v_tmp;
                let mut qn = q_norm.ptr;
                let mut kn = k_norm.ptr;
                let mut ifr = self.inv_freq32.ptr;
                let mut qo = pf_q_rot;
                let mut qg = pf_q_gate;
                let (mut kc, mut vc, mut ks, mut vs, irk_ptr, ibk_ptr) = if pass_idx == 0 {
                    (
                        k_cache.ptr,
                        v_cache.ptr,
                        k_scales.as_ref().map(|x| x.ptr).unwrap_or(0),
                        v_scales.as_ref().map(|x| x.ptr).unwrap_or(0),
                        idx_raw_k_ring.ptr,
                        idx_block_k.ptr,
                    )
                } else {
                    match &self.loop_adapter.as_ref().unwrap().extra_passes[(pass_idx - 1) as usize]
                        .core_states[l - crate::loop_adapter::q4::Q4_LOOP_CORE_START]
                    {
                        crate::loop_adapter::q4::Q4LoopCoreStateGpu::Qsa {
                            k_cache: ekc,
                            v_cache: evc,
                            k_scales: eks,
                            v_scales: evs,
                            idx_raw_k_ring: eirk,
                            idx_block_k: eibk,
                        } => (
                            ekc.ptr,
                            evc.ptr,
                            eks.as_ref().map(|x| x.ptr).unwrap_or(0),
                            evs.as_ref().map(|x| x.ptr).unwrap_or(0),
                            eirk.ptr,
                            eibk.ptr,
                        ),
                        _ => unreachable!("expected QSA loop state"),
                    }
                };
                let mut sp = if let Some(ref bkv) = self.bounded_kv {
                    bkv.eff_pos as i32
                } else {
                    start_pos
                };
                let mut bb = b_i32;
                let mut ki8 = self.kv_mode;
                let mut ki8_attn = self.qsa_kv_flags();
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
                self.launch_pdl(
                    self.fns.pf_qsa_norm_rope_kv_write,
                    1,
                    b as u32,
                    256,
                    &mut args,
                )?;
                if self.try_launch_bkv_qsa_prefill_bias(
                    l,
                    qo,
                    qg,
                    kc,
                    vc,
                    ks,
                    vs,
                    pf_attn_out,
                    sp,
                    bb,
                    ki8,
                    b,
                )? {
                    self.pf_gemm_dense(
                        o_proj,
                        pf_attn_out,
                        pf_branch,
                        b_i32,
                        Q4_D as i32,
                        4096,
                        0,
                    )?;
                    return Ok(false);
                }
                // Zero-extra-VRAM QSA Sparse Indexer (`pf_qkv_norm`, `pf_z`, `pf_moe_down_out` are dead here!)
                let mut sel_batch_ptr: CUdeviceptr = 0;
                if let (Some(idx_proj), Some(iqn), Some(ikn)) =
                    (index_qk_proj, idx_q_norm, idx_k_norm)
                {
                    let pf_idx_q_fp16 = pf_qkv_norm + (b * 640 * 4) as u64; // [B, 4, 128] f16
                    if !idx_already_projected {
                        self.pf_gemm_dense(
                            idx_proj,
                            pf_x,
                            pf_idx_proj,
                            b_i32,
                            640,
                            Q4_D as i32,
                            0,
                        )?;
                    }
                    {
                        let mut ip = pf_idx_proj;
                        let mut qnw = iqn.ptr;
                        let mut knw = ikn.ptr;
                        let mut irk = irk_ptr;
                        let mut iqo = pf_idx_q_fp16;
                        let mut ibk = ibk_ptr;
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
                        self.launch_pdl(self.fns.pf_qsa_idx_prep, 5, b as u32, 128, &mut ia)?;
                        let mut ca: [*mut c_void; 4] = [
                            (&mut ip as *mut CUdeviceptr).cast(),
                            (&mut irk as *mut CUdeviceptr).cast(),
                            (&mut sp as *mut i32).cast(),
                            (&mut bb as *mut i32).cast(),
                        ];
                        self.launch(self.fns.pf_qsa_idx_ring_commit, 1, 1, 128, &mut ca)?;
                        if let Some(q8) = self.qsa_idx_q8_1567.as_ref() {
                            let start_blk = (start_pos as usize) >> 2;
                            let end_blk = (start_pos as usize + b) >> 2;
                            if end_blk > start_blk {
                                let n_new = end_blk - start_blk;
                                let mut ibk_q = ibk_ptr;
                                let mut iq8_q = q8.layers[l / 4].ptr;
                                let mut sb_i32 = start_blk as i32;
                                let mut nn_i32 = n_new as i32;
                                let q_ctas = n_new.div_ceil(8).min(512) as u32;
                                let mut qa: [*mut c_void; 4] = [
                                    (&mut ibk_q as *mut CUdeviceptr).cast(),
                                    (&mut iq8_q as *mut CUdeviceptr).cast(),
                                    (&mut sb_i32 as *mut i32).cast(),
                                    (&mut nn_i32 as *mut i32).cast(),
                                ];
                                self.launch_pdl(
                                    self.fns.qsa_quant_idx_q8_blocks_1567,
                                    q_ctas,
                                    1,
                                    256,
                                    &mut qa,
                                )?;
                            }
                        }
                    }
                    let max_n_blocks = ((start_pos as usize + b) >> 2).max(1);
                    if max_n_blocks > 512 {
                        let pf_sel = pf_z; // [B, 512] i32 inside dead [B, 4096] f32!
                        let pf_scores = pf_moe_down_out; // [B, 16384] f32!
                                                         // Issue `#1567`: When `idx_block_k` is `DEVICEMAP` host-mapped (`-37.5%`
                                                         // decode VRAM), stage this layer's active `[0..max_n_blocks)` ONCE into
                                                         // the single reusable 1-layer GPU buffer (`cuMemcpyDtoDAsync_v2` DMA) so
                                                         // `q4_pf_qsa_score_blocks_tc` runs at 100% GDDR7 speed with 0 allocs/syncs.
                        let score_ibk_ptr = if idx_block_k.is_host_mapped() {
                            if let Some(q8) = self.qsa_idx_q8_1567.as_ref() {
                                let stg_bytes = max_n_blocks * 128 * 2;
                                let p = q8.ensure_pf_ibk_stage(&self.ctx, stg_bytes)?;
                                unsafe {
                                    check_cu(
                                        (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                            p,
                                            ibk_ptr,
                                            stg_bytes,
                                            self.ctx.compute_stream,
                                        ),
                                        "cuMemcpyDtoDAsync(pf_ibk_stage_1567)",
                                    )?;
                                }
                                p
                            } else {
                                ibk_ptr
                            }
                        } else {
                            ibk_ptr
                        };
                        let mstride = max_n_blocks.next_multiple_of(32);
                        // Keep `pf_scores` sub-batch inside 50% of L2 cache so `pf_qsa_select_top512_fast` hits 100% in L2 (`0` GDDR7 round-trip at 64K!)
                        let l2_sub_cap = ((self.l2_cache_bytes / 2).max(8 * 1024 * 1024)
                            / (mstride * 4))
                            .max(32);
                        let md_f32_cap = self
                            .pf_scratch
                            .as_ref()
                            .map_or(b * Q4_TOP_K * Q4_D, |pf| pf.moe_down_out.byte_len / 4);
                        let sub_cap = (md_f32_cap / mstride).min(l2_sub_cap).clamp(1, b);
                        let mut t0 = 0usize;
                        while t0 < b {
                            let sb_cnt = (b - t0).min(sub_cap);
                            let mut iqo_sub = pf_idx_q_fp16 + (t0 * 4 * 128 * 2) as u64;
                            let mut ibk = score_ibk_ptr;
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
                            // Issue #748 Track 2: `BM = 32` Register-Q persistent `q4_pf_qsa_score_blocks_tc`:
                            // fit cleanly inside `3 CTAs/SM` waves (`SHARED: 17.4 KiB -> 3 CTAs/SM`) while
                            // looping `blk_base += gx * 32` to cut `idx_q_fp16` traffic `20x-39x` and
                            // `idx_block_k_fp16` traffic `2x` with zero wave-quantization tail (`0-ULP`!).
                            let score_gy = sb_cnt.div_ceil(32);
                            let wave_ctas = (self.sm_count as usize).max(16) * 3;
                            let score_gx =
                                max_n_blocks.div_ceil(32).min((wave_ctas / score_gy).max(1));
                            self.launch_pdl(
                                self.fns.pf_qsa_score_blocks_tc,
                                score_gx as u32,
                                score_gy as u32,
                                256,
                                &mut sa,
                            )?;
                            let mut sel_sub = pf_sel + (t0 * 512 * 4) as u64;
                            let mut sm_null: CUdeviceptr = 0;
                            let mut ra: [*mut c_void; 5] = [
                                (&mut isc as *mut CUdeviceptr).cast(),
                                (&mut sp_sub as *mut i32).cast(),
                                (&mut ms_i32 as *mut i32).cast(),
                                (&mut sel_sub as *mut CUdeviceptr).cast(),
                                (&mut sm_null as *mut CUdeviceptr).cast(),
                            ];
                            self.launch_qsa_select_top512(sb_cnt as u32, max_n_blocks, &mut ra)?;
                            t0 += sb_cnt;
                        }
                        sel_batch_ptr = pf_sel;
                    }
                }
                match (
                    o_proj,
                    self.pf_scratch
                        .as_ref()
                        .filter(|pf| b * 4096 * 2 <= pf.x_bf16.byte_len),
                ) {
                    (DenseWeight::Bf16(op_buf), Some(pf_ref)) => {
                        self.launch_bf16_qsa_flash_attn_931(
                            qo,
                            qg,
                            kc,
                            vc,
                            ks,
                            vs,
                            pf_ref.x_bf16.ptr,
                            sp,
                            bb,
                            ki8_attn,
                            sel_batch_ptr,
                        )?;
                        pf_ref.x_bf16_src.set(0);
                        self.pf_gemm_bf16_from_xb(
                            op_buf.ptr,
                            pf_ref.x_bf16.ptr,
                            pf_branch,
                            0,
                            b_i32,
                            Q4_D as i32,
                            4096,
                            0,
                        )?;
                    }
                    _ => {
                        let pf_o_plane = self.pf_layer_w8[l]
                            .as_ref()
                            .and_then(|w| w.attn_out_i8.as_ref().map(|p| (w.is_fp8, p)));
                        let o_qfmt = if let Some((is_fp8_o, _)) = pf_o_plane {
                            if is_fp8_o {
                                3i32
                            } else {
                                0i32
                            }
                        } else {
                            match o_proj {
                                DenseWeight::BlockQuant(bq) => {
                                    if bq.fmt == dense_quant::Q4DenseFmt::Fp8 {
                                        3i32
                                    } else {
                                        0i32
                                    }
                                }
                                DenseWeight::Q8 { .. } => 0i32,
                                DenseWeight::Bf16(_) => -1i32,
                            }
                        };
                        let (can_fuse_o_q, oq_ptr, osc_ptr) = self
                            .pf_scratch
                            .as_ref()
                            .filter(|pf_ref| {
                                o_qfmt >= 0
                                    && b >= 32
                                    && b * 4096 <= pf_ref.flist_xq.byte_len
                                    && b * 32 * 4 <= pf_ref.flist_xsc.byte_len
                            })
                            .map_or((false, 0, 0), |pf_ref| {
                                (true, pf_ref.flist_xq.ptr, pf_ref.flist_xsc.ptr)
                            });
                        let pf_o_nv = self.pf_layer_nvfp4[l]
                            .as_ref()
                            .and_then(|nv| nv.attn_out.as_ref());
                        let x_bf16_bytes = self
                            .pf_scratch
                            .as_ref()
                            .map_or(0u64, |pf_ref| pf_ref.x_bf16.byte_len as u64);
                        let use_o_nv = crate::generated_low_ir::q4_qsa_use_o_nv_1442_ir(
                            false,
                            pf_o_nv.is_some(),
                            self.kv_mode as u64,
                            true,
                            b as u64,
                            x_bf16_bytes,
                        );
                        if can_fuse_o_q || use_o_nv {
                            let mut ao_null: CUdeviceptr = 0;
                            let mut aob_null: CUdeviceptr = if use_o_nv {
                                self.pf_scratch.as_ref().unwrap().x_bf16.ptr
                            } else {
                                0
                            };
                            let mut qf = if use_o_nv { -1 } else { o_qfmt };
                            let sm_major = self
                                .ctx
                                .compute_capability()
                                .map_or(0u64, |(maj, _)| maj as u64);
                            let use_fp4_tc =
                                crate::generated_low_ir::q4_qsa_fp4_tc_eligible_1442_ir(
                                    self.kv_mode as u64,
                                    sm_major,
                                    self.hot_env.qsa_fp4_tc,
                                );
                            if sel_batch_ptr == 0 {
                                let mut oq = if use_o_nv { 0 } else { oq_ptr };
                                let mut osc = if use_o_nv { 0 } else { osc_ptr };
                                let mut a2: [*mut c_void; 15] = [
                                    (&mut qo as *mut CUdeviceptr).cast(),
                                    (&mut qg as *mut CUdeviceptr).cast(),
                                    (&mut kc as *mut CUdeviceptr).cast(),
                                    (&mut vc as *mut CUdeviceptr).cast(),
                                    (&mut ks as *mut CUdeviceptr).cast(),
                                    (&mut vs as *mut CUdeviceptr).cast(),
                                    (&mut ao_null as *mut CUdeviceptr).cast(),
                                    (&mut aob_null as *mut CUdeviceptr).cast(),
                                    (&mut oq as *mut CUdeviceptr).cast(),
                                    (&mut osc as *mut CUdeviceptr).cast(),
                                    (&mut qf as *mut i32).cast(),
                                    (&mut sp as *mut i32).cast(),
                                    (&mut bb as *mut i32).cast(),
                                    (&mut ki8_attn as *mut i32).cast(),
                                    (&mut sel_batch_ptr as *mut CUdeviceptr).cast(),
                                ];
                                if use_fp4_tc {
                                    self.launch_pdl(
                                        self.fns.pf_qsa_flash_attn_2q_sparse_fp4,
                                        2,
                                        (b as u32).div_ceil(2),
                                        128,
                                        &mut a2,
                                    )?;
                                } else {
                                    self.launch_pdl(
                                        self.fns.pf_qsa_flash_attn_2q_pdl,
                                        2,
                                        (b as u32).div_ceil(4),
                                        256,
                                        &mut a2,
                                    )?;
                                }
                            } else {
                                let dense_b = (2048 - start_pos).clamp(0, b_i32) as usize;
                                if dense_b > 0 {
                                    let mut oq_d = if use_o_nv { 0 } else { oq_ptr };
                                    let mut osc_d = if use_o_nv { 0 } else { osc_ptr };
                                    let mut bb_d = dense_b as i32;
                                    let mut sel_null: CUdeviceptr = 0;
                                    let mut a_dense: [*mut c_void; 15] = [
                                        (&mut qo as *mut CUdeviceptr).cast(),
                                        (&mut qg as *mut CUdeviceptr).cast(),
                                        (&mut kc as *mut CUdeviceptr).cast(),
                                        (&mut vc as *mut CUdeviceptr).cast(),
                                        (&mut ks as *mut CUdeviceptr).cast(),
                                        (&mut vs as *mut CUdeviceptr).cast(),
                                        (&mut ao_null as *mut CUdeviceptr).cast(),
                                        (&mut aob_null as *mut CUdeviceptr).cast(),
                                        (&mut oq_d as *mut CUdeviceptr).cast(),
                                        (&mut osc_d as *mut CUdeviceptr).cast(),
                                        (&mut qf as *mut i32).cast(),
                                        (&mut sp as *mut i32).cast(),
                                        (&mut bb_d as *mut i32).cast(),
                                        (&mut ki8_attn as *mut i32).cast(),
                                        (&mut sel_null as *mut CUdeviceptr).cast(),
                                    ];
                                    if use_fp4_tc {
                                        self.launch_pdl(
                                            self.fns.pf_qsa_flash_attn_2q_sparse_fp4,
                                            2,
                                            (dense_b as u32).div_ceil(2),
                                            128,
                                            &mut a_dense,
                                        )?;
                                    } else {
                                        self.launch_pdl(
                                            self.fns.pf_qsa_flash_attn_2q_pdl,
                                            2,
                                            (dense_b as u32).div_ceil(4),
                                            256,
                                            &mut a_dense,
                                        )?;
                                    }
                                }
                                if b > dense_b {
                                    let sparse_b = b - dense_b;
                                    let mut qo_s = qo + (dense_b * 4096 * 4) as u64;
                                    let mut qg_s = qg + (dense_b * 4096 * 4) as u64;
                                    let mut aob_s = if use_o_nv {
                                        aob_null + (dense_b * 4096 * 2) as u64
                                    } else {
                                        0
                                    };
                                    let mut oq_s = if use_o_nv {
                                        0
                                    } else {
                                        oq_ptr + (dense_b * 1024 * 4) as u64
                                    };
                                    let mut osc_s = if use_o_nv {
                                        0
                                    } else {
                                        osc_ptr + (dense_b * 32 * 4) as u64
                                    };
                                    let mut sp_s = start_pos + dense_b as i32;
                                    let mut bb_s = sparse_b as i32;
                                    let mut sel_s = sel_batch_ptr + (dense_b * 512 * 4) as u64;
                                    let mut a_sparse: [*mut c_void; 15] = [
                                        (&mut qo_s as *mut CUdeviceptr).cast(),
                                        (&mut qg_s as *mut CUdeviceptr).cast(),
                                        (&mut kc as *mut CUdeviceptr).cast(),
                                        (&mut vc as *mut CUdeviceptr).cast(),
                                        (&mut ks as *mut CUdeviceptr).cast(),
                                        (&mut vs as *mut CUdeviceptr).cast(),
                                        (&mut ao_null as *mut CUdeviceptr).cast(),
                                        (&mut aob_s as *mut CUdeviceptr).cast(),
                                        (&mut oq_s as *mut CUdeviceptr).cast(),
                                        (&mut osc_s as *mut CUdeviceptr).cast(),
                                        (&mut qf as *mut i32).cast(),
                                        (&mut sp_s as *mut i32).cast(),
                                        (&mut bb_s as *mut i32).cast(),
                                        (&mut ki8_attn as *mut i32).cast(),
                                        (&mut sel_s as *mut CUdeviceptr).cast(),
                                    ];
                                    self.launch_pdl(
                                        if self.kv_mode == 1 {
                                            self.fns.pf_qsa_flash_attn_2q_sparse_i8
                                        } else if use_fp4_tc {
                                            self.fns.pf_qsa_flash_attn_2q_sparse_fp4
                                        } else {
                                            self.fns.pf_qsa_flash_attn_2q_sparse
                                        },
                                        2,
                                        (sparse_b as u32).div_ceil(2),
                                        128,
                                        &mut a_sparse,
                                    )?;
                                }
                            }
                            if let (true, Some(out_nv), Some(pf_ref)) =
                                (use_o_nv, pf_o_nv, self.pf_scratch.as_ref())
                            {
                                pf_ref.x_bf16_src.set(0);
                                let x_codes = pf_ref.flist_xq.ptr;
                                let x_sc = pf_ref.flist_xq.ptr + (b * 2048) as u64;
                                let x_gs = pf_ref.flist_xsc.ptr;
                                self.pf_launch_quant_nvfp4_1term(
                                    pf_ref.x_bf16.ptr,
                                    x_codes,
                                    x_sc,
                                    x_gs,
                                    b,
                                    4096,
                                    true,
                                )?;
                                self.pf_launch_nvfp4_streamk(
                                    out_nv,
                                    x_codes,
                                    x_sc,
                                    x_gs,
                                    pf_branch,
                                    0,
                                    b_i32,
                                    4096,
                                    Q4_D as i32,
                                    Q4_D as i32,
                                    0,
                                    0,
                                    if want_branch_bf16 { 0x200 } else { 0 },
                                )?;
                                return Ok(want_branch_bf16);
                            }
                            if let Some((is_fp8_o, (oi, os))) = pf_o_plane {
                                self.pf_launch_w8a8_streamk(
                                    oi.ptr,
                                    os.ptr,
                                    oq_ptr,
                                    osc_ptr,
                                    pf_branch,
                                    0,
                                    0,
                                    0,
                                    b_i32,
                                    4096,
                                    Q4_D as i32,
                                    0,
                                    0,
                                    0,
                                    1,
                                    (if is_fp8_o { 0x100 } else { 0 })
                                        | (if want_branch_bf16 { 0x200 } else { 0 }),
                                )?;
                                return Ok(want_branch_bf16);
                            }
                            if let Some(pf_ref) = self.pf_scratch.as_ref() {
                                pf_ref.x_q8_src.set(pf_attn_out);
                                pf_ref.x_quant_fmt.set(o_qfmt);
                            }
                            self.pf_gemm_dense(
                                o_proj,
                                pf_attn_out,
                                pf_branch,
                                b_i32,
                                Q4_D as i32,
                                4096,
                                0,
                            )?;
                            return Ok(false);
                        }
                        let mut ao = pf_attn_out;
                        let mut aob_null: CUdeviceptr = 0;
                        let mut a2: [*mut c_void; 12] = [
                            (&mut qo as *mut CUdeviceptr).cast(),
                            (&mut qg as *mut CUdeviceptr).cast(),
                            (&mut kc as *mut CUdeviceptr).cast(),
                            (&mut vc as *mut CUdeviceptr).cast(),
                            (&mut ks as *mut CUdeviceptr).cast(),
                            (&mut vs as *mut CUdeviceptr).cast(),
                            (&mut ao as *mut CUdeviceptr).cast(),
                            (&mut aob_null as *mut CUdeviceptr).cast(),
                            (&mut sp as *mut i32).cast(),
                            (&mut bb as *mut i32).cast(),
                            (&mut ki8_attn as *mut i32).cast(),
                            (&mut sel_batch_ptr as *mut CUdeviceptr).cast(),
                        ];
                        if self.kv_mode == 2 {
                            self.launch(
                                self.fns.pf_qsa_flash_attn_nvfp4,
                                2,
                                b as u32,
                                256,
                                &mut a2,
                            )?;
                        } else if sel_batch_ptr != 0 && start_pos >= 4096 {
                            self.launch(
                                self.fns.pf_qsa_flash_attn_2q,
                                2,
                                (b as u32).div_ceil(2),
                                128,
                                &mut a2,
                            )?;
                        } else {
                            self.launch(
                                self.fns.pf_qsa_flash_attn,
                                2,
                                (b as u32).div_ceil(4),
                                256,
                                &mut a2,
                            )?;
                        }
                        if let Some(pf_ref) = self.pf_scratch.as_ref() {
                            pf_ref.x_q8_src.set(0);
                            pf_ref.x_quant_fmt.set(-1);
                        }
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
                Ok(false)
            }
        }
    }

    /// Issue `#840`: Computes per-layer SHA-256 digests of all 30 GDN layers' exact FP32
    /// `ssm_state` (`[32, 128, 128] f32` = `2 MiB/layer`) on `slot` (`0..num_slots()`).
    /// Zero overhead during normal inference (read-only audit helper).
    pub fn gdn_ssm_layer_sha256s(&mut self, slot: usize) -> Result<Vec<String>, String> {
        if slot >= self.num_slots() {
            return Err(format!("gdn_ssm_layer_sha256s: slot {slot} out of range"));
        }
        self.ctx.bind_current()?;
        self.sync_pending_gdn_commit()?;
        self.ctx.sync_compute()?;
        if self.ssm_parity != 0 {
            self.ensure_canonical_ssm_parity()?;
        }
        let mut host_buf = vec![0u8; 32 * 128 * 128 * 4];
        let mut hashes = Vec::with_capacity(30);
        if slot == 0 {
            for layer in &self.layers {
                if let AttnLayerGpu::Gdn { ssm_state, .. } = &layer.attn {
                    if ssm_state.byte_len != host_buf.len() {
                        return Err(format!(
                            "unexpected GDN ssm_state byte_len {} != {}",
                            ssm_state.byte_len,
                            host_buf.len()
                        ));
                    }
                    ssm_state.copy_to_host_bytes(&mut host_buf)?;
                    hashes.push(crate::sha256::sha256_hex(&host_buf));
                }
            }
        } else {
            let es = &self.extra_slots[slot - 1];
            for ssm_state in &es.gdn_ssm {
                if ssm_state.byte_len != host_buf.len() {
                    return Err(format!(
                        "unexpected extra_slot GDN ssm_state byte_len {} != {}",
                        ssm_state.byte_len,
                        host_buf.len()
                    ));
                }
                ssm_state.copy_to_host_bytes(&mut host_buf)?;
                hashes.push(crate::sha256::sha256_hex(&host_buf));
            }
        }
        Ok(hashes)
    }

    /// Issue `#840` experimental-only helper: rounds active Slot 0's 30 FP32 GDN `ssm_state`
    /// buffers in-place via IEEE-754 BF16 round-to-nearest-even (`f32 -> bf16 -> f32`) to
    /// quantify long-context (`16K / 64K`) drift vs Exact FP32. NEVER called in production paths.
    pub fn quantize_active_gdn_ssm_bf16_for_840_exp(&mut self) -> Result<f64, String> {
        self.ctx.bind_current()?;
        self.sync_pending_gdn_commit()?;
        self.ctx.sync_compute()?;
        if self.ssm_parity != 0 {
            self.ensure_canonical_ssm_parity()?;
        }
        let mut vals = vec![0.0f32; 32 * 128 * 128];
        let mut max_rel_l2 = 0.0f64;
        for layer in &self.layers {
            if let AttnLayerGpu::Gdn { ssm_state, .. } = &layer.attn {
                ssm_state.copy_to_host_f32(&mut vals)?;
                let mut err_sq = 0.0f64;
                let mut ref_sq = 0.0f64;
                for v in &mut vals {
                    let orig = *v;
                    let bits = orig.to_bits();
                    let lsb = (bits >> 16) & 1;
                    let rounded = bits.wrapping_add(0x7fff + lsb) & 0xffff_0000;
                    let q = f32::from_bits(rounded);
                    let d = (orig as f64) - (q as f64);
                    err_sq += d * d;
                    ref_sq += (orig as f64) * (orig as f64);
                    *v = q;
                }
                let rel_l2 = if ref_sq > 0.0 {
                    (err_sq / ref_sq).sqrt()
                } else {
                    0.0
                };
                if rel_l2 > max_rel_l2 {
                    max_rel_l2 = rel_l2;
                }
                let raw = unsafe {
                    core::slice::from_raw_parts(vals.as_ptr().cast::<u8>(), vals.len() * 4)
                };
                ssm_state.copy_from_host_bytes_fenced(raw)?;
            }
        }
        Ok(max_rel_l2)
    }

    /// Captures all non-SSM active recurrent metadata (`conv_f32` and `Q4CKPT01` extra blob)
    /// for the currently active slot 0 without touching or allocating `ssm_state` (`#843`).
    pub(crate) fn capture_active_conv_and_extra(&self) -> Result<(Vec<f32>, Vec<u8>), String> {
        let mut total_conv_f32 = 0usize;
        for layer in &self.layers {
            if let AttnLayerGpu::Gdn { conv_state, .. } = &layer.attn {
                total_conv_f32 += conv_state.byte_len / 4;
            }
        }
        let mut conv_f32 = vec![0.0f32; total_conv_f32];
        let mut conv_off = 0usize;
        for layer in &self.layers {
            if let AttnLayerGpu::Gdn { conv_state, .. } = &layer.attn {
                let n = conv_state.byte_len / 4;
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoH_v2)(
                            conv_f32[conv_off..conv_off + n].as_mut_ptr().cast(),
                            conv_state.ptr,
                            conv_state.byte_len,
                        ),
                        "cuMemcpyDtoH(q4_ckpt_gdn_conv)",
                    )?;
                }
                conv_off += n;
            }
        }

        let (df2_ctx_end, df2_lo) = self
            .dflash2
            .as_ref()
            .map_or((0usize, 0usize), |d| d.cur_seq_state());
        let mtp_pos = self.mtp.as_ref().map_or(0usize, |m| m.committed_pos);

        let mut extra = Vec::with_capacity(200 * 1024);
        extra.extend_from_slice(b"Q4CKPT01");
        extra.extend_from_slice(&(self.pos as u64).to_le_bytes());
        extra.extend_from_slice(&self.ple_prev1.to_le_bytes());
        extra.extend_from_slice(&self.ple_prev2.to_le_bytes());
        extra.extend_from_slice(&(df2_ctx_end as u64).to_le_bytes());
        extra.extend_from_slice(&(df2_lo as u64).to_le_bytes());
        extra.extend_from_slice(&(mtp_pos as u64).to_le_bytes());

        let hc_len = self.d_hc.byte_len;
        extra.extend_from_slice(&(hc_len as u64).to_le_bytes());
        let hc_start = extra.len();
        extra.resize(hc_start + hc_len, 0);
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoH_v2)(
                    extra[hc_start..].as_mut_ptr().cast(),
                    self.d_hc.ptr,
                    hc_len,
                ),
                "cuMemcpyDtoH(q4_ckpt_d_hc)",
            )?;
        }

        let ple_cnt = self.layers.iter().filter(|l| l.ple.is_some()).count() as u32;
        extra.extend_from_slice(&ple_cnt.to_le_bytes());
        for layer in &self.layers {
            if let Some(ple) = &layer.ple {
                let len = ple.conv_hist4.byte_len;
                extra.extend_from_slice(&(len as u64).to_le_bytes());
                let st = extra.len();
                extra.resize(st + len, 0);
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoH_v2)(
                            extra[st..].as_mut_ptr().cast(),
                            ple.conv_hist4.ptr,
                            len,
                        ),
                        "cuMemcpyDtoH(q4_ckpt_ple_hist)",
                    )?;
                }
            }
        }

        let qsa_cnt = self
            .layers
            .iter()
            .filter(|l| matches!(l.attn, AttnLayerGpu::Qsa { .. }))
            .count() as u32;
        extra.extend_from_slice(&qsa_cnt.to_le_bytes());
        for layer in &self.layers {
            if let AttnLayerGpu::Qsa { idx_raw_k_ring, .. } = &layer.attn {
                let len = idx_raw_k_ring.byte_len;
                extra.extend_from_slice(&(len as u64).to_le_bytes());
                let st = extra.len();
                extra.resize(st + len, 0);
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoH_v2)(
                            extra[st..].as_mut_ptr().cast(),
                            idx_raw_k_ring.ptr,
                            len,
                        ),
                        "cuMemcpyDtoH(q4_ckpt_qsa_ring)",
                    )?;
                }
            }
        }
        Ok((conv_f32, extra))
    }

    /// Assembles a `Q4RECP01` recurrent buffer for active slot 0 (`#843`).
    ///
    /// For `GdnRestQuantMode::ExactFp32`, `DirectZeroed` / `DirectUninit` stream each GDN layer's
    /// FP32 `ssm_state` directly into `rec[16 + idx * layer_bytes .. 16 + (idx + 1) * layer_bytes]`
    /// via synchronous `cuMemcpyDtoH_v2`, eliminating the temporary 60 MiB `ssm_blob` allocation
    /// and host-to-host `memcpy` while preserving exact `Q4RECP01` wire bytes.
    pub(crate) fn capture_q4recp01_active_slot(
        &self,
        mode: crate::sticky_slot::GdnRestQuantMode,
        strategy: Q4Recp01Fp32Strategy,
    ) -> Result<(Vec<u8>, Q4Recp01CaptureBreakdown), String> {
        let mut bd = Q4Recp01CaptureBreakdown::default();
        if mode != crate::sticky_slot::GdnRestQuantMode::ExactFp32
            || strategy == Q4Recp01Fp32Strategy::LegacyTempCopy
        {
            let t_cap = std::time::Instant::now();
            let (ssm_blob, conv_f32, _nr, _cols, extra) = self.capture_active_non_kv_state(mode)?;
            bd.d2h_ms = t_cap.elapsed().as_secs_f64() * 1000.0;
            let df2_ring_blob = if let Some(df2) = &self.dflash2 {
                df2.snapshot_cur_seq_ring()?
            } else {
                Vec::new()
            };
            let rec_exact_bytes = crate::sticky_slot::qwen4_park_rec_exact_bytes(
                ssm_blob.len(),
                conv_f32.len(),
                extra.len(),
                df2_ring_blob.len(),
            )
            .ok_or_else(|| "Q4RECP01 snapshot byte size overflow".to_string())?;
            let t_alloc = std::time::Instant::now();
            let mut rec = Vec::new();
            rec.try_reserve_exact(rec_exact_bytes).map_err(|e| {
                format!("Q4RECP01 host allocation failed ({rec_exact_bytes} B): {e}")
            })?;
            bd.alloc_ms = t_alloc.elapsed().as_secs_f64() * 1000.0;
            let t_pack = std::time::Instant::now();
            rec.extend_from_slice(b"Q4RECP01");
            rec.extend_from_slice(&(ssm_blob.len() as u64).to_le_bytes());
            rec.extend_from_slice(&ssm_blob);
            rec.extend_from_slice(&((conv_f32.len() * 4) as u64).to_le_bytes());
            for &v in &conv_f32 {
                rec.extend_from_slice(&v.to_le_bytes());
            }
            rec.extend_from_slice(&(extra.len() as u64).to_le_bytes());
            rec.extend_from_slice(&extra);
            if !df2_ring_blob.is_empty() {
                rec.extend_from_slice(&(df2_ring_blob.len() as u64).to_le_bytes());
                rec.extend_from_slice(&df2_ring_blob);
            }
            bd.host_pack_ms = t_pack.elapsed().as_secs_f64() * 1000.0;
            debug_assert_eq!(rec.len(), rec_exact_bytes);
            return Ok((rec, bd));
        }

        // ExactFp32 direct D2H into final `Q4RECP01` buffer (`#843`).
        // Preserve exact sync order from `park_gdn_states_resting`.
        self.sync_pending_gdn_commit()?;
        self.ctx.sync_compute()?;

        let n_rows_per_layer: usize = 32 * 128;
        let cols: usize = 128;
        let layer_bytes = mode.compressed_bytes(n_rows_per_layer, cols);
        let gdn_ptrs: Vec<CUdeviceptr> = self
            .layers
            .iter()
            .filter_map(|l| match &l.attn {
                AttnLayerGpu::Gdn { ssm_state, .. } => Some(ssm_state.ptr),
                _ => None,
            })
            .collect();
        let (conv_f32, extra) = self.capture_active_conv_and_extra()?;
        let df2_ring_blob = if let Some(df2) = &self.dflash2 {
            df2.snapshot_cur_seq_ring()?
        } else {
            Vec::new()
        };
        let zero_init = strategy == Q4Recp01Fp32Strategy::DirectZeroed;
        let (rec, inner_bd) = assemble_q4recp01_direct_with(
            gdn_ptrs.len(),
            layer_bytes,
            &conv_f32,
            &extra,
            &df2_ring_blob,
            zero_init,
            |idx, dst_ptr, n| unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyDtoH_v2)(dst_ptr.cast(), gdn_ptrs[idx], n),
                    "cuMemcpyDtoH(gdn_rest_fp32_direct)",
                )
            },
        )?;
        Ok((rec, inner_bd))
    }
}

/// Strategy for assembling the `ExactFp32` SSM payload inside `Q4RECP01` (`#843`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Q4Recp01Fp32Strategy {
    /// Legacy path: allocate 60 MiB temporary `ssm_blob`, D2H into it, then `extend_from_slice`.
    LegacyTempCopy,
    /// Direct D2H into zero-initialized `rec[16..16+ssm_bytes]` (0 temporary 60 MiB Vec).
    DirectZeroed,
    /// Direct D2H into reserved uninitialized spare capacity via `append_uninit_exact_with`
    /// (0 temporary 60 MiB Vec, 0 redundant 60 MiB `memset`, fail-closed `set_len` only on `Ok`).
    DirectUninit,
}

/// Separated timing breakdown for `Q4RECP01` host capture (`#843`).
#[derive(Debug, Clone, Copy, Default)]
pub struct Q4Recp01CaptureBreakdown {
    pub alloc_ms: f64,
    pub d2h_ms: f64,
    pub host_pack_ms: f64,
}

/// Pure host-side `Q4RECP01` direct-write assembler (`#843`).
///
/// Reserves the exact checked byte length (`qwen4_park_rec_exact_bytes`), writes magic + SSM
/// length, invokes `write_layer(idx, dst_ptr, layer_bytes)` directly into `rec[16..16+ssm_bytes]`
/// for every GDN layer, and appends `conv_f32`, `extra`, and optional `df2_ring_blob`.
/// On any layer error, returns `Err` without publishing uninitialized bytes.
pub(crate) fn assemble_q4recp01_direct_with<F>(
    gdn_layers: usize,
    layer_bytes: usize,
    conv_f32: &[f32],
    extra: &[u8],
    df2_ring_blob: &[u8],
    zero_init: bool,
    mut write_layer: F,
) -> Result<(Vec<u8>, Q4Recp01CaptureBreakdown), String>
where
    F: FnMut(usize, *mut u8, usize) -> Result<(), String>,
{
    let mut bd = Q4Recp01CaptureBreakdown::default();
    let ssm_bytes = gdn_layers
        .checked_mul(layer_bytes)
        .ok_or_else(|| "Q4RECP01 ssm_bytes overflow".to_string())?;
    let rec_exact_bytes = crate::sticky_slot::qwen4_park_rec_exact_bytes(
        ssm_bytes,
        conv_f32.len(),
        extra.len(),
        df2_ring_blob.len(),
    )
    .ok_or_else(|| "Q4RECP01 snapshot byte size overflow".to_string())?;

    let t_alloc = std::time::Instant::now();
    let mut rec = Vec::new();
    rec.try_reserve_exact(rec_exact_bytes)
        .map_err(|e| format!("Q4RECP01 host allocation failed ({rec_exact_bytes} B): {e}"))?;
    rec.extend_from_slice(b"Q4RECP01");
    rec.extend_from_slice(&(ssm_bytes as u64).to_le_bytes());

    if zero_init {
        let ssm_start = rec.len();
        rec.resize(ssm_start + ssm_bytes, 0u8);
        bd.alloc_ms = t_alloc.elapsed().as_secs_f64() * 1000.0;
        let t_d2h = std::time::Instant::now();
        for idx in 0..gdn_layers {
            let off = ssm_start + idx * layer_bytes;
            write_layer(idx, rec[off..off + layer_bytes].as_mut_ptr(), layer_bytes)?;
        }
        bd.d2h_ms = t_d2h.elapsed().as_secs_f64() * 1000.0;
    } else {
        bd.alloc_ms = t_alloc.elapsed().as_secs_f64() * 1000.0;
        let t_d2h = std::time::Instant::now();
        super::multiseq::append_uninit_exact_with(&mut rec, ssm_bytes, |out_ptr, _| {
            for idx in 0..gdn_layers {
                // SAFETY: `append_uninit_exact_with` verified `spare.len() >= ssm_bytes` and
                // `ssm_bytes == gdn_layers * layer_bytes`, so `out_ptr.add(idx * layer_bytes)`
                // points to `layer_bytes` writable bytes within the reserved spare capacity.
                let dst = unsafe { out_ptr.add(idx * layer_bytes) };
                write_layer(idx, dst, layer_bytes)?;
            }
            Ok(())
        })?;
        bd.d2h_ms = t_d2h.elapsed().as_secs_f64() * 1000.0;
    }

    let t_pack = std::time::Instant::now();
    rec.extend_from_slice(&((conv_f32.len() * 4) as u64).to_le_bytes());
    for &v in conv_f32 {
        rec.extend_from_slice(&v.to_le_bytes());
    }
    rec.extend_from_slice(&(extra.len() as u64).to_le_bytes());
    rec.extend_from_slice(extra);
    if !df2_ring_blob.is_empty() {
        rec.extend_from_slice(&(df2_ring_blob.len() as u64).to_le_bytes());
        rec.extend_from_slice(df2_ring_blob);
    }
    bd.host_pack_ms = t_pack.elapsed().as_secs_f64() * 1000.0;
    debug_assert_eq!(rec.len(), rec_exact_bytes);
    Ok((rec, bd))
}
