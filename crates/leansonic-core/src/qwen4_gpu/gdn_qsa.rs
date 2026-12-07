//! `Qwen4-35B-A3B` Hybrid Gated DeltaNet (`30` layers) & QSA Sparse/Full Attention (`10` layers) (`#482`, `#505`).
use core::ffi::c_void;

use crate::cuda_ffi::CUdeviceptr;

use super::*;

impl Qwen4GpuEngine {
    #[inline]
    pub(super) fn step_attn_layer_decode(&self, l: usize, pass_idx: u8) -> Result<(), String> {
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
                        .core_states[l - crate::qwen4_loop::Q4_LOOP_CORE_START]
                    {
                        crate::qwen4_loop::Q4LoopCoreStateGpu::Gdn {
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
                self.launch(self.fns.gdn_decode_step, 32, 1, 1024, &mut args)?;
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
                        .core_states[l - crate::qwen4_loop::Q4_LOOP_CORE_START]
                    {
                        crate::qwen4_loop::Q4LoopCoreStateGpu::Qsa {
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
                    self.launch(self.fns.qsa_idx_prep_decode, 5, 1, 128, &mut ia)?;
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
                let mut a3: [*mut c_void; 6] = [
                    (&mut so as *mut CUdeviceptr).cast(),
                    (&mut sml as *mut CUdeviceptr).cast(),
                    (&mut qg as *mut CUdeviceptr).cast(),
                    (&mut out as *mut CUdeviceptr).cast(),
                    (&mut oq as *mut CUdeviceptr).cast(),
                    (&mut osc as *mut CUdeviceptr).cast(),
                ];
                self.launch(self.fns.qsa_attn_reduce, 16, 1, 256, &mut a3)?;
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
    pub(super) fn prefill_attn_layer_chunk(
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
    ) -> Result<(), String> {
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
                self.pf_gemm_dense(in_proj_qkv, pf_x, pf_qkv, b_i32, 8192, Q4_D as i32, 0)?;
                self.pf_gemm_dense(in_proj_z, pf_x, pf_z, b_i32, 4096, Q4_D as i32, 0)?;
                self.pf_gemm_bf16(in_proj_a.ptr, pf_x, pf_a, b_i32, 32, Q4_D as i32, 0)?;
                self.pf_gemm_bf16(in_proj_b.ptr, pf_x, pf_b, b_i32, 32, Q4_D as i32, 0)?;
                let (cs_ptr, ss_ptr) = if pass_idx == 0 {
                    (conv_state.ptr, ssm_state.ptr)
                } else {
                    match &self.loop_adapter.as_ref().unwrap().extra_passes[(pass_idx - 1) as usize]
                        .core_states[l - crate::qwen4_loop::Q4_LOOP_CORE_START]
                    {
                        crate::qwen4_loop::Q4LoopCoreStateGpu::Gdn {
                            conv_state: ecs,
                            ssm_state: ess,
                        } => (ecs.ptr, ess.ptr),
                        _ => unreachable!("expected GDN loop state"),
                    }
                };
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
                    let mut ss = ss_ptr;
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
                    self.launch(self.fns.gdn_verify_8col, 512, 1, 256, &mut args)?;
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
                        let op_qfmt = match out_proj {
                            DenseWeight::BlockQuant(bq) => {
                                if bq.fmt == dense_quant::Q4DenseFmt::Fp8 {
                                    3i32
                                } else {
                                    0i32
                                }
                            }
                            DenseWeight::Q8 { .. } => 0i32,
                            DenseWeight::Bf16(_) => -1i32,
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
                        let mut qf = if can_fuse_op_q { op_qfmt } else { -1 };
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
                        self.launch(self.fns.pf_gdn_out_norm, 32, b as u32, 128, &mut args)?;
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
                        .core_states[l - crate::qwen4_loop::Q4_LOOP_CORE_START]
                    {
                        crate::qwen4_loop::Q4LoopCoreStateGpu::Qsa {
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
                    self.pf_gemm_dense(idx_proj, pf_x, pf_idx_proj, b_i32, 640, Q4_D as i32, 0)?;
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
                            let mut ibk = ibk_ptr;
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
                                sb_cnt.div_ceil(16) as u32,
                                256,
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
                            let max_sub_blocks = ((start_pos as usize + t0 + sb_cnt) >> 2) + 1;
                            let dyn_smem: u32 = if max_sub_blocks > 8192 { 40_960 } else { 0 };
                            self.launch_dyn(
                                self.fns.qsa_select_top512_radix,
                                1,
                                sb_cnt as u32,
                                256,
                                dyn_smem,
                                &mut ra,
                            )?;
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
                        let mut ao_null: CUdeviceptr = 0;
                        let mut aob = pf_ref.x_bf16.ptr;
                        let mut a2: [*mut c_void; 12] = [
                            (&mut qo as *mut CUdeviceptr).cast(),
                            (&mut qg as *mut CUdeviceptr).cast(),
                            (&mut kc as *mut CUdeviceptr).cast(),
                            (&mut vc as *mut CUdeviceptr).cast(),
                            (&mut ks as *mut CUdeviceptr).cast(),
                            (&mut vs as *mut CUdeviceptr).cast(),
                            (&mut ao_null as *mut CUdeviceptr).cast(),
                            (&mut aob as *mut CUdeviceptr).cast(),
                            (&mut sp as *mut i32).cast(),
                            (&mut bb as *mut i32).cast(),
                            (&mut ki8 as *mut i32).cast(),
                            (&mut sel_batch_ptr as *mut CUdeviceptr).cast(),
                        ];
                        if sel_batch_ptr != 0 && start_pos >= 4096 {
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
                            (&mut ki8 as *mut i32).cast(),
                            (&mut sel_batch_ptr as *mut CUdeviceptr).cast(),
                        ];
                        if sel_batch_ptr != 0 && start_pos >= 4096 {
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
            }
        }
        Ok(())
    }
}
