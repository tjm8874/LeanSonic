//! `Qwen4-35B-A3B` Batched Blackwell Tensor Core Prefill Suite (`#482`, `#505`).
use core::ffi::c_void;

use crate::cuda_ffi::{check_cu, CUdeviceptr};

use super::*;

impl Qwen4GpuEngine {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn pf_gemm_bf16_from_xb(
        &self,
        w: CUdeviceptr,
        xb: CUdeviceptr,
        y: CUdeviceptr,
        y_bf16: CUdeviceptr,
        m: i32,
        n: i32,
        k: i32,
        post_op: i32,
    ) -> Result<(), String> {
        let mut w = w;
        let mut xb = xb;
        let mut y = y;
        let mut yb = y_bf16;
        let mut m_v = m;
        let mut n_v = n;
        let mut k_v = k;
        let mut po = post_op;
        let mut args: [*mut c_void; 8] = [
            (&mut w as *mut CUdeviceptr).cast(),
            (&mut xb as *mut CUdeviceptr).cast(),
            (&mut y as *mut CUdeviceptr).cast(),
            (&mut yb as *mut CUdeviceptr).cast(),
            (&mut m_v as *mut i32).cast(),
            (&mut n_v as *mut i32).cast(),
            (&mut k_v as *mut i32).cast(),
            (&mut po as *mut i32).cast(),
        ];
        let gx = (n as u32) / 128;
        let gy128 = (m as u32).div_ceil(128);
        if m >= 96 && gx * gy128 >= 110 {
            self.launch(self.fns.pf_bf16_gemm_tc_128x128, gx, gy128, 256, &mut args)
        } else {
            self.launch(
                self.fns.pf_bf16_gemm_tc_128,
                gx,
                (m as u32).div_ceil(64),
                128,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn pf_gemm_bf16_ext(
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
            // Preserve exact FP32 `x` dot product on `n == 1` (`shared_gate`) for 0-ULP parity!
            let xb_cached = if n == 1 {
                0
            } else {
                self.pf_scratch
                    .as_ref()
                    .filter(|pf| {
                        pf.x_bf16_src.get() == x
                            && (m as usize) * (k as usize) * 2 <= pf.x_bf16.byte_len
                    })
                    .map_or(0, |pf| pf.x_bf16.ptr)
            };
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
                (n as u32).div_ceil(8),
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
                    return self.pf_gemm_bf16_from_xb(
                        w,
                        pf.x_bf16.ptr,
                        y,
                        y_bf16,
                        m,
                        n,
                        k,
                        post_op,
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
    pub(super) fn pf_gemm_bf16(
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
    pub(super) fn pf_gemm_dense(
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
                            if pf.x_q8_src.get() != x || pf.x_quant_fmt.get() != 0 {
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
                                pf.x_quant_fmt.set(0);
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
            DenseWeight::BlockQuant(bq) => {
                let pf = self.pf_scratch.as_ref().ok_or("missing pf_scratch")?;
                let k_fmt = bq.fmt.as_kernel_fmt().unwrap_or(0);
                let act_tag = if k_fmt == 3 { 3 } else { 0 };
                let need_q = (m as usize) * (k as usize);
                let need_sc = (m as usize) * ((k as usize) / 128) * 4;
                if need_q <= pf.flist_xq.byte_len
                    && need_sc <= pf.flist_xsc.byte_len
                    && m >= 32
                    && n >= 64
                    && (n & 63) == 0
                    && (k & 127) == 0
                {
                    if pf.x_q8_src.get() != x || pf.x_quant_fmt.get() != act_tag {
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
                        if act_tag == 3 {
                            self.launch(
                                self.fns.pf_fp8_quant_act,
                                ((k as u32) / 128).div_ceil(8),
                                m as u32,
                                256,
                                &mut qa,
                            )?;
                        } else {
                            self.launch(
                                self.fns.bq_i8_quant_act_w8,
                                ((k as u32) / 128).div_ceil(8),
                                m as u32,
                                256,
                                &mut qa,
                            )?;
                        }
                        pf.x_q8_src.set(x);
                        pf.x_quant_fmt.set(act_tag);
                    }
                    let mut wm = bq.main.ptr;
                    let mut wa = bq.aux.as_ref().map_or(0, |buf| buf.ptr);
                    let mut ws = bq.scales_f16.ptr;
                    let mut xq = pf.flist_xq.ptr;
                    let mut xs = pf.flist_xsc.ptr;
                    let mut yf = y;
                    let mut yb_null: CUdeviceptr = 0;
                    let mut mv = m;
                    let mut nv = n;
                    let mut kv = k;
                    let mut fv = k_fmt;
                    let mut po = post_op;
                    let mut args: [*mut c_void; 12] = [
                        (&mut wm as *mut CUdeviceptr).cast(),
                        (&mut wa as *mut CUdeviceptr).cast(),
                        (&mut ws as *mut CUdeviceptr).cast(),
                        (&mut xq as *mut CUdeviceptr).cast(),
                        (&mut xs as *mut CUdeviceptr).cast(),
                        (&mut yf as *mut CUdeviceptr).cast(),
                        (&mut yb_null as *mut CUdeviceptr).cast(),
                        (&mut mv as *mut i32).cast(),
                        (&mut nv as *mut i32).cast(),
                        (&mut kv as *mut i32).cast(),
                        (&mut fv as *mut i32).cast(),
                        (&mut po as *mut i32).cast(),
                    ];
                    let gy128 = (m as u32).div_ceil(128);
                    let _ = self.fns.pf_bq_gemm_tc_128x128;
                    // 2-Stage `cp.async.wait_group 1` double-buffered `BM=128, BN=64` (`24.75 KiB` SMEM inside `64 KiB` carveout)!
                    self.launch(
                        self.fns.pf_bq_gemm_tc_64x128,
                        (n as u32) / 64,
                        gy128,
                        256,
                        &mut args,
                    )
                } else if m > 1
                    && act_tag != 3
                    && need_q <= pf.flist_xq.byte_len
                    && need_sc <= pf.flist_xsc.byte_len
                {
                    if pf.x_q8_src.get() != x || pf.x_quant_fmt.get() != 0 {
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
                            self.fns.bq_i8_quant_act_w8,
                            ((k as u32) / 128).div_ceil(8),
                            m as u32,
                            256,
                            &mut qa,
                        )?;
                        pf.x_q8_src.set(x);
                        pf.x_quant_fmt.set(0);
                    }
                    self.gemv_bq_launch(
                        bq,
                        x,
                        pf.flist_xq.ptr,
                        pf.flist_xsc.ptr,
                        y,
                        n,
                        k,
                        m,
                        post_op,
                    )
                } else {
                    self.gemv_bq_launch(bq, x, 0, 0, y, n, k, m, post_op)
                }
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
        let _nvtx_pf = crate::nvtx_range!("Qwen4::Prefill");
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
        self.ensure_canonical_ssm_parity()?;
        self.observe_tok_slice(tokens);

        if self.pf_scratch.is_none() {
            self.pf_scratch = Some(Q4PrefillScratch::alloc(&self.ctx)?);
        }

        if self.dflash2.is_some() {
            let head_ref = self.target_head_ref();
            if let Some(df2) = &mut self.dflash2 {
                df2.note_tokens(tokens, head_ref)?;
            }
        }

        let loop_on = self.loop_active();
        let active_passes = self.active_loop_passes();
        let max_b = {
            let base_b = self.pf_scratch.as_ref().unwrap().max_b;
            if loop_on {
                base_b.min(crate::qwen4_loop::Q4_LOOP_PF_CHUNK_CAP)
            } else {
                base_b
            }
        };
        if loop_on {
            let ctx_arc = Arc::clone(&self.ctx);
            if let Some(ad) = &mut self.loop_adapter {
                ad.ensure_prefill_scratch(&ctx_arc, max_b)?;
            }
        }
        let chunks: Vec<&[u32]> = tokens.chunks(max_b).collect();
        let total_chunks = chunks.len();
        let tail_start = tokens
            .len()
            .saturating_sub(crate::qwen4_dflash2::Q4_DF2_WINDOW);
        let mut chunk_tok_off = 0usize;
        let mut last_next = 0u32;

        let gather_ple_slot = |sharded: &crate::safetensors::ShardedSafeTensors,
                               ple_l1: &PleGpu,
                               ple_prev1: &mut i64,
                               ple_prev2: &mut i64,
                               h_ple_ptr: *mut f32,
                               h_tok_ptr: *mut i32,
                               chunk_slice: &[u32]|
         -> Result<(), String> {
            let cb = chunk_slice.len();
            let ple_host = unsafe { core::slice::from_raw_parts_mut(h_ple_ptr, cb * Q4_D) };
            let tok_host = unsafe { core::slice::from_raw_parts_mut(h_tok_ptr, cb) };
            let m = ple_l1.multipliers;
            let head_sizes = ple_l1.head_sizes;
            let head_offsets = ple_l1.head_offsets;
            let fp8_lut = ple_l1.fp8_lut;
            let shard_views: Vec<&[u8]> = ple_l1
                .shard_keys
                .iter()
                .map(|k| {
                    sharded
                        .get(k)
                        .map(|tv| tv.data)
                        .ok_or_else(|| format!("missing {k}"))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let is_fp8_ple = sharded
                .get(&ple_l1.shard_keys[0])
                .is_some_and(|tv| tv.dtype == "F8_E4M3");
            for (ti, &tok) in chunk_slice.iter().enumerate() {
                tok_host[ti] = tok as i32;
                let s0 = tok as i64;
                let s1 = *ple_prev1;
                let s2 = *ple_prev2;
                *ple_prev2 = *ple_prev1;
                *ple_prev1 = s0;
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
            Ok(())
        };

        // Prime slot 0 before entering the pipelined GPU chunk loop
        {
            let ple_l1 = self.layers[1].ple.as_ref().ok_or("missing L1 PLE")?;
            let pf0 = self.pf_scratch.as_ref().unwrap();
            gather_ple_slot(
                &self.sharded,
                ple_l1,
                &mut self.ple_prev1,
                &mut self.ple_prev2,
                pf0.h_ple_emb[0].host_ptr as *mut f32,
                pf0.h_tok_ids[0].host_ptr as *mut i32,
                chunks[0],
            )?;
        }

        for (chunk_idx, &chunk) in chunks.iter().enumerate() {
            let b = chunk.len();
            let b_i32 = b as i32;
            let start_pos = self.pos as i32;
            let is_last_chunk = chunk_idx + 1 == total_chunks;
            let buf_idx = chunk_idx & 1;
            let df2_tail = if self.dflash2.is_some() && chunk_tok_off + b > tail_start {
                let r0 = tail_start.saturating_sub(chunk_tok_off);
                Some((r0, b - r0))
            } else {
                None
            };

            // Borrow raw device pointers from pf_scratch so we can call &self helpers cleanly
            let pf = self.pf_scratch.as_ref().unwrap();
            pf.x_bf16_src.set(0);
            pf.x_q8_src.set(0);
            pf.x_quant_fmt.set(-1);
            let h_ple_cur = pf.h_ple_emb[buf_idx].host_ptr;
            let h_tok_cur = pf.h_tok_ids[buf_idx].host_ptr;
            let h2d_ev_cur = pf.h2d_done[buf_idx];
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
                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                        pf_tok_ids,
                        h_tok_cur.cast(),
                        b * 4,
                        self.ctx.compute_stream,
                    ),
                    "cuMemcpyHtoDAsync(pf_tok_ids)",
                )?;
                check_cu(
                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                        pf_ple_emb,
                        h_ple_cur.cast(),
                        b * Q4_D * 4,
                        self.ctx.compute_stream,
                    ),
                    "cuMemcpyHtoDAsync(pf_ple_emb)",
                )?;
                check_cu(
                    (self.ctx.api.cuEventRecord)(h2d_ev_cur, self.ctx.compute_stream),
                    "cuEventRecord(pf_h2d_done)",
                )?;
            }

            // 1. Batched Embed -> pf_hc[B, 4, 2048] (`<= CUDA_MAX_GRID_YZ` chunked, `#497`)
            self.launch_pf_embed_hc4_rows(pf_tok_ids, pf_hc, b)?;

            let run_pf_hc = |hc: &HyperConnGpu,
                             br_ptr: CUdeviceptr,
                             md_ptr: CUdeviceptr,
                             so_ptr: CUdeviceptr,
                             sg_ptr: CUdeviceptr,
                             ij_ptr: CUdeviceptr|
             -> Result<(), String> {
                let need_bf16 =
                    matches!(hc.mix_down, DenseWeight::Bf16(_)) || hc.block_inj.is_some();
                let hc_qfmt = match &hc.mix_down {
                    DenseWeight::BlockQuant(bq) => {
                        if bq.fmt == dense_quant::Q4DenseFmt::Fp8 {
                            3i32
                        } else {
                            0i32
                        }
                    }
                    _ => -1i32,
                };
                let can_fuse_hc_q = hc_qfmt >= 0
                    && self.pf_scratch.as_ref().is_some_and(|pf_ref| {
                        b * Q4_HC_D <= pf_ref.flist_xq.byte_len
                            && b * (Q4_HC_D / 128) * 4 <= pf_ref.flist_xsc.byte_len
                    });
                let use_bf16_hn_only = b >= 32
                    && can_fuse_hc_q
                    && (df2_tail.is_none()
                        || self
                            .dflash2
                            .as_ref()
                            .is_none_or(|d| !matches!(d.tap_mode.rem_euclid(10), 2 | 3 | 6)));
                let md_is_bf16 = md_ptr != 0
                    && self.use_mxf4_moe_prefill
                    && matches!(self.layers[0].moe, MoeWeightsGpu::Nvfp4 { .. });
                let mut st = pf_hc;
                let mut br = br_ptr;
                let mut md = md_ptr;
                let mut so = so_ptr;
                let mut sg = sg_ptr;
                let mut ij = ij_ptr;
                let mut gm = hc.hc_norm.ptr;
                let mut dst = if use_bf16_hn_only { 0 } else { pf_hc_norm };
                let mut dst_b = if use_bf16_hn_only {
                    pf_hc_norm
                } else if need_bf16 {
                    pf_x_bf16
                } else {
                    0
                };
                let mut dst_q = if can_fuse_hc_q { pf_flist_xq } else { 0 };
                let mut dst_sc = if can_fuse_hc_q { pf_flist_xsc } else { 0 };
                let mut qf = if can_fuse_hc_q { hc_qfmt } else { -1 };
                let mut zc = self.zero_centered | if md_is_bf16 { 0x100 } else { 0 };
                let mut a_norm: [*mut c_void; 13] = [
                    (&mut st as *mut CUdeviceptr).cast(),
                    (&mut br as *mut CUdeviceptr).cast(),
                    (&mut md as *mut CUdeviceptr).cast(),
                    (&mut so as *mut CUdeviceptr).cast(),
                    (&mut sg as *mut CUdeviceptr).cast(),
                    (&mut ij as *mut CUdeviceptr).cast(),
                    (&mut gm as *mut CUdeviceptr).cast(),
                    (&mut dst as *mut CUdeviceptr).cast(),
                    (&mut dst_b as *mut CUdeviceptr).cast(),
                    (&mut dst_q as *mut CUdeviceptr).cast(),
                    (&mut dst_sc as *mut CUdeviceptr).cast(),
                    (&mut qf as *mut i32).cast(),
                    (&mut zc as *mut i32).cast(),
                ];
                self.launch(self.fns.pf_hc_norm4, b as u32, 1, 256, &mut a_norm)?;
                if let Some(pf_ref) = self.pf_scratch.as_ref() {
                    pf_ref.x_bf16_src.set(if !use_bf16_hn_only && need_bf16 {
                        pf_hc_norm
                    } else {
                        0
                    });
                    if can_fuse_hc_q {
                        pf_ref.x_q8_src.set(pf_hc_norm);
                        pf_ref.x_quant_fmt.set(hc_qfmt);
                    } else {
                        pf_ref.x_q8_src.set(0);
                        pf_ref.x_quant_fmt.set(-1);
                    }
                }
                // Run `block_inj` first while `pf_hc_norm` (BF16) or `pf_x_bf16` holds `hc_normed`!
                let (bi_ptr, io_ptr) = if let Some(bi) = &hc.block_inj {
                    if use_bf16_hn_only {
                        let mut w = bi.ptr;
                        let mut x_null: CUdeviceptr = 0;
                        let mut xb = pf_hc_norm;
                        let mut y = pf_hc_inj_tmp;
                        let mut m = b_i32;
                        let mut n = 4i32;
                        let mut k = Q4_HC_D as i32;
                        let mut po = 0i32;
                        let mut args: [*mut c_void; 8] = [
                            (&mut w as *mut CUdeviceptr).cast(),
                            (&mut x_null as *mut CUdeviceptr).cast(),
                            (&mut xb as *mut CUdeviceptr).cast(),
                            (&mut y as *mut CUdeviceptr).cast(),
                            (&mut m as *mut i32).cast(),
                            (&mut n as *mut i32).cast(),
                            (&mut k as *mut i32).cast(),
                            (&mut po as *mut i32).cast(),
                        ];
                        self.launch(
                            self.fns.pf_bf16_small_n,
                            1,
                            (b as u32).div_ceil(8),
                            256,
                            &mut args,
                        )?;
                    } else {
                        self.pf_gemm_bf16(
                            bi.ptr,
                            pf_hc_norm,
                            pf_hc_inj_tmp,
                            b_i32,
                            4,
                            Q4_HC_D as i32,
                            0,
                        )?;
                    }
                    (pf_hc_inj_tmp, pf_hc_inj)
                } else {
                    (0, 0)
                };
                match (&hc.mix_down, &hc.mix_up) {
                    (DenseWeight::Bf16(md_buf), DenseWeight::Bf16(mu_buf)) => {
                        // `pf_attn_raw` (`[B, 4096]` f32) is dead during HC -> holds `hc_low_bf16 [B, 256]`
                        let pf_hc_low_bf16 = pf_attn_raw;
                        let _ = pf_hc_low;
                        self.pf_gemm_bf16_ext(
                            md_buf.ptr,
                            pf_hc_norm,
                            0,
                            pf_hc_low_bf16,
                            b_i32,
                            Q4_HC_LOW as i32,
                            Q4_HC_D as i32,
                            1,
                        )?;
                        let mut w_up = mu_buf.ptr;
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
                    }
                    (DenseWeight::BlockQuant(_), DenseWeight::BlockQuant(mu_bq)) => {
                        self.pf_gemm_dense(
                            &hc.mix_down,
                            pf_hc_norm,
                            pf_hc_low,
                            b_i32,
                            Q4_HC_LOW as i32,
                            Q4_HC_D as i32,
                            1,
                        )?;
                        let mut wum = mu_bq.main.ptr;
                        let mut wua = mu_bq.aux.as_ref().map_or(0, |buf| buf.ptr);
                        let mut wus = mu_bq.scales_f16.ptr;
                        let mut hlf = pf_hc_low;
                        let mut hn2 = pf_hc_norm;
                        let mut bi2 = bi_ptr;
                        let mut xo = pf_x;
                        let mut xbo = pf_x_bf16;
                        let mut io = io_ptr;
                        let mut mm = b_i32;
                        let mut fv = mu_bq.fmt.as_kernel_fmt().unwrap_or(0)
                            | if use_bf16_hn_only { 0x100 } else { 0 };
                        let mut a_mix: [*mut c_void; 11] = [
                            (&mut wum as *mut CUdeviceptr).cast(),
                            (&mut wua as *mut CUdeviceptr).cast(),
                            (&mut wus as *mut CUdeviceptr).cast(),
                            (&mut hlf as *mut CUdeviceptr).cast(),
                            (&mut hn2 as *mut CUdeviceptr).cast(),
                            (&mut bi2 as *mut CUdeviceptr).cast(),
                            (&mut xo as *mut CUdeviceptr).cast(),
                            (&mut xbo as *mut CUdeviceptr).cast(),
                            (&mut io as *mut CUdeviceptr).cast(),
                            (&mut mm as *mut i32).cast(),
                            (&mut fv as *mut i32).cast(),
                        ];
                        self.launch(
                            self.fns.pf_hc_up_mix4_bq_tc,
                            (Q4_D / 64) as u32,
                            (b as u32).div_ceil(64),
                            128,
                            &mut a_mix,
                        )?;
                    }
                    _ => return Err("unsupported mixed HyperConnGpu weights in prefill".into()),
                }
                if let Some(pf_ref) = self.pf_scratch.as_ref() {
                    pf_ref.x_bf16_src.set(pf_x);
                    pf_ref.x_q8_src.set(0);
                    pf_ref.x_quant_fmt.set(-1);
                }
                Ok(())
            };

            let mut has_prev_branch = false;
            let mut prev_moe_fused = false;
            let schedule =
                crate::qwen4_loop::build_q4_loop_schedule(if loop_on { active_passes } else { 1 });
            let (lp_anchor, lp_m_prev, lp_cat, lp_s_hat, lp_rms_a, lp_u, lp_mid128) = if loop_on {
                let ps = self
                    .loop_adapter
                    .as_ref()
                    .and_then(|a| a.prefill_scratch.as_ref())
                    .ok_or("missing loop prefill_scratch")?;
                (
                    ps.anchor.ptr,
                    ps.m_prev.ptr,
                    ps.cat.ptr,
                    ps.s_hat.ptr,
                    ps.rms_a.ptr,
                    ps.u.ptr,
                    ps.mid128.ptr,
                )
            } else {
                (0, 0, 0, 0, 0, 0, 0)
            };

            for step in &schedule {
                let l = step.physical_layer;
                let p = step.pass_idx;
                if loop_on && p >= 1 && l == crate::qwen4_loop::Q4_LOOP_CORE_START {
                    self.run_q4_loop_entry(
                        p, pf_hc, lp_anchor, lp_m_prev, lp_cat, lp_s_hat, lp_rms_a, lp_mid128, b,
                    )?;
                }
                {
                    let _nvtx_hc = crate::nvtx_range!("Qwen4::Prefill::L{:02}::HC_Attn", l);
                    let (br_ptr, md_ptr, so_ptr, sg_ptr) = if prev_moe_fused {
                        (0, pf_moe_down_out, pf_sh_out, pf_sh_gate)
                    } else if has_prev_branch {
                        (pf_branch, 0, 0, 0)
                    } else {
                        (0, 0, 0, 0)
                    };
                    let ij_ptr = if has_prev_branch { pf_hc_inj } else { 0 };
                    run_pf_hc(
                        &self.layers[l].attn_hc,
                        br_ptr,
                        md_ptr,
                        so_ptr,
                        sg_ptr,
                        ij_ptr,
                    )?;
                    if p == 0 {
                        if let (Some(df2), Some((src_r0, cap_rows))) = (&self.dflash2, df2_tail) {
                            df2.maybe_record_layer_tap(
                                l, false, pf_hc, pf_hc_norm, pf_x, src_r0, cap_rows,
                            )?;
                        }
                    }
                }

                // Layer 1 PLE/Engram 2D token-parallel injection (0 WAR race, 45x faster!)
                if let Some(ple) = &self.layers[l].ple {
                    let _nvtx_ple = crate::nvtx_range!("Qwen4::Prefill::L{:02}::Engram_PLE", l);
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

                self.prefill_attn_layer_chunk(
                    l,
                    p,
                    b,
                    b_i32,
                    start_pos,
                    pf_x,
                    pf_qkv,
                    pf_qkv_norm,
                    pf_z,
                    pf_a,
                    pf_b,
                    pf_attn_raw,
                    pf_attn_out,
                    pf_q_rot,
                    pf_q_gate,
                    pf_k_tmp,
                    pf_v_tmp,
                    pf_moe_down_out,
                    pf_branch,
                )?;

                // MLP HC norm + mix (folding attention branch)
                {
                    let _nvtx_hc = crate::nvtx_range!("Qwen4::Prefill::L{:02}::HC_MLP", l);
                    run_pf_hc(&self.layers[l].mlp_hc, pf_branch, 0, 0, 0, pf_hc_inj)?;
                    if p == 0 {
                        if let (Some(df2), Some((src_r0, cap_rows))) = (&self.dflash2, df2_tail) {
                            df2.maybe_record_layer_tap(
                                l, true, pf_hc, pf_hc_norm, pf_x, src_r0, cap_rows,
                            )?;
                        }
                    }
                }

                let moe_tier = if self.layers[l].moe.is_resident() {
                    "Resident"
                } else {
                    "Spilled"
                };
                let _nvtx_moe = crate::nvtx_range!("Qwen4::Prefill::L{:02}::MoE::{}", l, moe_tier);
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
                    let fuse_r_i8 = b > 1
                        && matches!(
                            &self.layers[l].shared_gate_proj,
                            DenseWeight::Q8 { .. }
                                | DenseWeight::BlockQuant(dense_quant::BlockQuantGpu {
                                    fmt: dense_quant::Q4DenseFmt::Q8
                                        | dense_quant::Q4DenseFmt::Q6
                                        | dense_quant::Q4DenseFmt::Q4,
                                    ..
                                })
                        );
                    let mut rl = pf_router_logits;
                    let mut ti = pf_top8_ids;
                    let mut tw = pf_top8_w;
                    let mut xf = if fuse_r_i8 { pf_x } else { 0 };
                    let mut xq = if fuse_r_i8 { pf_flist_xq } else { 0 };
                    let mut xs = if fuse_r_i8 { pf_flist_xsc } else { 0 };
                    let mut args: [*mut c_void; 6] = [
                        (&mut rl as *mut CUdeviceptr).cast(),
                        (&mut ti as *mut CUdeviceptr).cast(),
                        (&mut tw as *mut CUdeviceptr).cast(),
                        (&mut xf as *mut CUdeviceptr).cast(),
                        (&mut xq as *mut CUdeviceptr).cast(),
                        (&mut xs as *mut CUdeviceptr).cast(),
                    ];
                    self.launch(self.fns.pf_moe_router_top8, b as u32, 1, 256, &mut args)?;
                    if fuse_r_i8 {
                        if let Some(pf_ref) = self.pf_scratch.as_ref() {
                            pf_ref.x_q8_src.set(pf_x);
                            pf_ref.x_quant_fmt.set(0);
                        }
                    }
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
                match &self.layers[l].shared_down_proj {
                    DenseWeight::Bf16(sh_dn_buf) => {
                        // Write `sh_mid` BF16 directly into dead `pf_attn_raw`, keeping `pf_x_bf16` (`== pf_x`) intact!
                        let mut g = pf_sh_g;
                        let mut u = pf_sh_u;
                        let mut o_null: CUdeviceptr = 0;
                        let mut ob = pf_attn_raw;
                        let mut oq_null: CUdeviceptr = 0;
                        let mut osc_null: CUdeviceptr = 0;
                        let mut qf = -1i32;
                        let mut args: [*mut c_void; 7] = [
                            (&mut g as *mut CUdeviceptr).cast(),
                            (&mut u as *mut CUdeviceptr).cast(),
                            (&mut o_null as *mut CUdeviceptr).cast(),
                            (&mut ob as *mut CUdeviceptr).cast(),
                            (&mut oq_null as *mut CUdeviceptr).cast(),
                            (&mut osc_null as *mut CUdeviceptr).cast(),
                            (&mut qf as *mut i32).cast(),
                        ];
                        self.launch(self.fns.pf_shared_swiglu, 1, b as u32, 128, &mut args)?;
                        self.pf_gemm_bf16_from_xb(
                            sh_dn_buf.ptr,
                            pf_attn_raw,
                            pf_sh_out,
                            0,
                            b_i32,
                            Q4_D as i32,
                            Q4_MOE_FF as i32,
                            0,
                        )?;
                    }
                    sh_dn_other => {
                        let sh_qfmt = match sh_dn_other {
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
                        let can_fuse_sh_q = sh_qfmt >= 0 && b >= 32;
                        let mut g = pf_sh_g;
                        let mut u = pf_sh_u;
                        let mut o = if can_fuse_sh_q { 0 } else { pf_sh_mid };
                        let mut ob_null: CUdeviceptr = 0;
                        let mut oq = if can_fuse_sh_q { pf_flist_xq } else { 0 };
                        let mut osc = if can_fuse_sh_q { pf_flist_xsc } else { 0 };
                        let mut qf = if can_fuse_sh_q { sh_qfmt } else { -1 };
                        let mut args: [*mut c_void; 7] = [
                            (&mut g as *mut CUdeviceptr).cast(),
                            (&mut u as *mut CUdeviceptr).cast(),
                            (&mut o as *mut CUdeviceptr).cast(),
                            (&mut ob_null as *mut CUdeviceptr).cast(),
                            (&mut oq as *mut CUdeviceptr).cast(),
                            (&mut osc as *mut CUdeviceptr).cast(),
                            (&mut qf as *mut i32).cast(),
                        ];
                        self.launch(self.fns.pf_shared_swiglu, 1, b as u32, 128, &mut args)?;
                        if let Some(pf_ref) = self.pf_scratch.as_ref() {
                            if can_fuse_sh_q {
                                pf_ref.x_q8_src.set(pf_sh_mid);
                                pf_ref.x_quant_fmt.set(sh_qfmt);
                            } else {
                                pf_ref.x_q8_src.set(0);
                                pf_ref.x_quant_fmt.set(-1);
                            }
                        }
                        self.pf_gemm_dense(
                            sh_dn_other,
                            pf_sh_mid,
                            pf_sh_out,
                            b_i32,
                            Q4_D as i32,
                            Q4_MOE_FF as i32,
                            0,
                        )?;
                    }
                }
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
                let nvfp4_max_u128 = ((b * Q4_TOP_K).div_ceil(128) + Q4_EXP).min(768) as u32;
                let nvfp4_up_slots = nvfp4_max_u128;
                let nvfp4_down_slots = nvfp4_max_u128;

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
                        prev_moe_fused = true;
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
                        if self.use_mxf4_moe_prefill {
                            // Dead `pf_qkv` (`32,768 * b` B) holds `x_codes` (`2048 * b`) + `x_sc` (`256 * b`) + `x_gs` (`4 * b`).
                            // Dead `pf_qkv_norm` (`32,768 * b` B) holds `mid_codes` (`4096 * b`) + `mid_sc` (`512 * b`) + `mid_gs` (`32 * b`).
                            let x_codes = pf_qkv;
                            let x_sc = pf_qkv + (2048 * b) as u64;
                            let x_gs = pf_qkv + (2304 * b) as u64;
                            let mid_codes = pf_qkv_norm;
                            let mid_sc = pf_qkv_norm + (4096 * b) as u64;
                            let mid_gs = pf_qkv_norm + (4608 * b) as u64;
                            {
                                let mut sp = pf_x;
                                let mut oc = x_codes;
                                let mut os = x_sc;
                                let mut og = x_gs;
                                let mut nr = b as i32;
                                let mut cl = Q4_D as i32;
                                let mut bf = 0i32;
                                let mut args: [*mut c_void; 7] = [
                                    (&mut sp as *mut CUdeviceptr).cast(),
                                    (&mut oc as *mut CUdeviceptr).cast(),
                                    (&mut os as *mut CUdeviceptr).cast(),
                                    (&mut og as *mut CUdeviceptr).cast(),
                                    (&mut nr as *mut i32).cast(),
                                    (&mut cl as *mut i32).cast(),
                                    (&mut bf as *mut i32).cast(),
                                ];
                                self.launch(
                                    self.fns.pf_quant_nvfp4_2term,
                                    b as u32,
                                    1,
                                    128,
                                    &mut args,
                                )?;
                            }
                            {
                                let mut gu = gate_up.dev_ptr();
                                let mut gusc = gate_up_sc.dev_ptr();
                                let mut gusc2 = gate_up_sc2.dev_ptr();
                                let mut xc = x_codes;
                                let mut xs = x_sc;
                                let mut xg = x_gs;
                                let mut eo = pf_exp_offsets;
                                let mut et = pf_exp_tok_idx;
                                let mut es = pf_exp_slot_idx;
                                let mut mb = pf_moe_mid;
                                let mut args: [*mut c_void; 10] = [
                                    (&mut gu as *mut CUdeviceptr).cast(),
                                    (&mut gusc as *mut CUdeviceptr).cast(),
                                    (&mut gusc2 as *mut CUdeviceptr).cast(),
                                    (&mut xc as *mut CUdeviceptr).cast(),
                                    (&mut xs as *mut CUdeviceptr).cast(),
                                    (&mut xg as *mut CUdeviceptr).cast(),
                                    (&mut eo as *mut CUdeviceptr).cast(),
                                    (&mut et as *mut CUdeviceptr).cast(),
                                    (&mut es as *mut CUdeviceptr).cast(),
                                    (&mut mb as *mut CUdeviceptr).cast(),
                                ];
                                self.launch(
                                    self.fns.pf_moe_nvfp4_up_mxf4,
                                    (Q4_MOE_FF / 64) as u32,
                                    nvfp4_up_slots,
                                    256,
                                    &mut args,
                                )?;
                            }
                            {
                                let n_pairs = (b * Q4_TOP_K) as i32;
                                let mut sp = pf_moe_mid;
                                let mut oc = mid_codes;
                                let mut os = mid_sc;
                                let mut og = mid_gs;
                                let mut nr = n_pairs;
                                let mut cl = Q4_MOE_FF as i32;
                                let mut bf = 1i32;
                                let mut args: [*mut c_void; 7] = [
                                    (&mut sp as *mut CUdeviceptr).cast(),
                                    (&mut oc as *mut CUdeviceptr).cast(),
                                    (&mut os as *mut CUdeviceptr).cast(),
                                    (&mut og as *mut CUdeviceptr).cast(),
                                    (&mut nr as *mut i32).cast(),
                                    (&mut cl as *mut i32).cast(),
                                    (&mut bf as *mut i32).cast(),
                                ];
                                self.launch(
                                    self.fns.pf_quant_nvfp4_2term,
                                    (n_pairs as u32).div_ceil(4),
                                    1,
                                    128,
                                    &mut args,
                                )?;
                            }
                            {
                                let mut dn = down.dev_ptr();
                                let mut dnsc = down_sc.dev_ptr();
                                let mut dnsc2 = down_sc2.dev_ptr();
                                let mut mc = mid_codes;
                                let mut ms = mid_sc;
                                let mut mg = mid_gs;
                                let mut tw = pf_top8_w;
                                let mut eo = pf_exp_offsets;
                                let mut et = pf_exp_tok_idx;
                                let mut es = pf_exp_slot_idx;
                                let mut bo = pf_moe_down_out;
                                let mut args: [*mut c_void; 11] = [
                                    (&mut dn as *mut CUdeviceptr).cast(),
                                    (&mut dnsc as *mut CUdeviceptr).cast(),
                                    (&mut dnsc2 as *mut CUdeviceptr).cast(),
                                    (&mut mc as *mut CUdeviceptr).cast(),
                                    (&mut ms as *mut CUdeviceptr).cast(),
                                    (&mut mg as *mut CUdeviceptr).cast(),
                                    (&mut tw as *mut CUdeviceptr).cast(),
                                    (&mut eo as *mut CUdeviceptr).cast(),
                                    (&mut et as *mut CUdeviceptr).cast(),
                                    (&mut es as *mut CUdeviceptr).cast(),
                                    (&mut bo as *mut CUdeviceptr).cast(),
                                ];
                                self.launch(
                                    self.fns.pf_moe_nvfp4_down_mxf4,
                                    (Q4_D / 64) as u32,
                                    nvfp4_down_slots,
                                    256,
                                    &mut args,
                                )?;
                            }
                        } else {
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
                                // `up_grouped` writes `mid_bf16` directly into `pf_moe_mid` (no overlap with `pf_x_bf16`!)
                                let mut gu = gate_up.dev_ptr();
                                let mut gusc = gate_up_sc.dev_ptr();
                                let mut gusc2 = gate_up_sc2.dev_ptr();
                                let mut xb = pf_x_bf16;
                                let mut eo = pf_exp_offsets;
                                let mut et = pf_exp_tok_idx;
                                let mut es = pf_exp_slot_idx;
                                let mut mb = pf_moe_mid;
                                let mut args: [*mut c_void; 8] = [
                                    (&mut gu as *mut CUdeviceptr).cast(),
                                    (&mut gusc as *mut CUdeviceptr).cast(),
                                    (&mut gusc2 as *mut CUdeviceptr).cast(),
                                    (&mut xb as *mut CUdeviceptr).cast(),
                                    (&mut eo as *mut CUdeviceptr).cast(),
                                    (&mut et as *mut CUdeviceptr).cast(),
                                    (&mut es as *mut CUdeviceptr).cast(),
                                    (&mut mb as *mut CUdeviceptr).cast(),
                                ];
                                self.launch(
                                    self.fns.pf_moe_nvfp4_up_grouped,
                                    (Q4_MOE_FF / 64) as u32,
                                    nvfp4_up_slots,
                                    256,
                                    &mut args,
                                )?;
                            }
                            {
                                let mut dn = down.dev_ptr();
                                let mut dnsc = down_sc.dev_ptr();
                                let mut dnsc2 = down_sc2.dev_ptr();
                                let mut mb = pf_moe_mid;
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
                                    nvfp4_down_slots,
                                    256,
                                    &mut args,
                                )?;
                            }
                        }
                        prev_moe_fused = true;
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
                        prev_moe_fused = false;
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
                        prev_moe_fused = true;
                    }
                }
                has_prev_branch = true;
                if loop_on {
                    let md_bf16_flag = if prev_moe_fused
                        && self.use_mxf4_moe_prefill
                        && matches!(self.layers[0].moe, MoeWeightsGpu::Nvfp4 { .. })
                    {
                        0x100i32
                    } else {
                        0i32
                    };
                    let (f_br, f_md, f_so, f_sg) = if prev_moe_fused {
                        (0, pf_moe_down_out, pf_sh_out, pf_sh_gate)
                    } else {
                        (pf_branch, 0, 0, 0)
                    };
                    if p == 0 && l + 1 == crate::qwen4_loop::Q4_LOOP_CORE_START {
                        self.run_q4_loop_fold_branch(
                            pf_hc,
                            f_br,
                            f_md,
                            f_so,
                            f_sg,
                            pf_hc_inj,
                            md_bf16_flag,
                            lp_anchor,
                            b,
                        )?;
                        has_prev_branch = false;
                        prev_moe_fused = false;
                    } else if p == 0 && l + 1 == crate::qwen4_loop::Q4_LOOP_CORE_END {
                        self.run_q4_loop_fold_branch(
                            pf_hc,
                            f_br,
                            f_md,
                            f_so,
                            f_sg,
                            pf_hc_inj,
                            md_bf16_flag,
                            lp_m_prev,
                            b,
                        )?;
                        has_prev_branch = false;
                        prev_moe_fused = false;
                    } else if p >= 1 {
                        if let Some(mix_slot) = crate::qwen4_loop::q4_mixer_slot_index(l) {
                            self.run_q4_loop_fold_branch(
                                pf_hc,
                                f_br,
                                f_md,
                                f_so,
                                f_sg,
                                pf_hc_inj,
                                md_bf16_flag,
                                0,
                                b,
                            )?;
                            let copy_dst = if l + 1 == crate::qwen4_loop::Q4_LOOP_CORE_END {
                                lp_m_prev
                            } else {
                                0
                            };
                            self.run_q4_loop_mixer(
                                p, mix_slot, pf_hc, lp_m_prev, lp_u, lp_mid128, copy_dst, b,
                            )?;
                            has_prev_branch = false;
                            prev_moe_fused = false;
                        }
                    }
                }
            }

            // Final HC norm + mix (folding L39 branch)
            let (f_br, f_md, f_so, f_sg) = if prev_moe_fused {
                (0, pf_moe_down_out, pf_sh_out, pf_sh_gate)
            } else {
                (pf_branch, 0, 0, 0)
            };
            run_pf_hc(&self.final_hc, f_br, f_md, f_so, f_sg, pf_hc_inj)?;
            let chunk_start_pos = start_pos as usize;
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
            if self.mtp.is_some() && chunk_start_pos + 1 < tokens.len() {
                let m_mtp = (tokens.len() - 1 - chunk_start_pos).min(b);
                self.commit_mtp_kv_batch(
                    pf_hc,
                    &tokens[chunk_start_pos + 1..chunk_start_pos + 1 + m_mtp],
                    chunk_start_pos,
                )?;
            }

            if !is_last_chunk {
                // While the GPU executes `chunk_idx` asynchronously on `compute_stream`,
                // gather `chunks[chunk_idx + 1]`'s PLE embeddings + token IDs into the alternate pinned slot!
                let nxt_idx = chunk_idx + 1;
                let nxt_buf = nxt_idx & 1;
                let pf_nxt = self.pf_scratch.as_ref().unwrap();
                if nxt_idx >= 2 {
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuEventSynchronize)(pf_nxt.h2d_done[nxt_buf]),
                            "cuEventSynchronize(pf_h2d_done)",
                        )?;
                    }
                }
                let h_ple_nxt = pf_nxt.h_ple_emb[nxt_buf].host_ptr as *mut f32;
                let h_tok_nxt = pf_nxt.h_tok_ids[nxt_buf].host_ptr as *mut i32;
                let ple_l1 = self.layers[1].ple.as_ref().ok_or("missing L1 PLE")?;
                gather_ple_slot(
                    &self.sharded,
                    ple_l1,
                    &mut self.ple_prev1,
                    &mut self.ple_prev2,
                    h_ple_nxt,
                    h_tok_nxt,
                    chunks[nxt_idx],
                )?;
            } else if compute_last_logits {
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
                self.logits_dirty.set(false);
                self.logits_dirty_forbid.set(false);
                if self.sampling_temp > 0.0 && !self.allow_bitset_active {
                    self.enqueue_sample_rows(last_x_ptr, self.d_logits.ptr, 0, 1, true)?;
                    self.ctx.sync_compute()?;
                    last_next = self.sample_row_from_pinned(0, self.pos - 1);
                } else {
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
                }
            } else {
                self.ctx.sync_compute()?;
            }
        }
        Ok(last_next)
    }
}
