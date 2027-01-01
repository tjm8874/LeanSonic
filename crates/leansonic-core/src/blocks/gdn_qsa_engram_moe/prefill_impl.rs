//! Qwen3.8 GPU batched prefill and chunked attention execution.

use super::*;

impl Qwen38GpuEngine {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_q4_gemm_b8_mode(
        &self,
        stream: CUstream,
        lin: &Q4LinearGpu,
        x_batch_ptr: CUdeviceptr,
        y_batch_ptr: CUdeviceptr,
        b_count: usize,
        post_mode: i32,
        exact_0ulp: bool,
    ) -> Result<(), String> {
        if b_count == 1 {
            return self.launch_q4_gemv(stream, lin, x_batch_ptr, y_batch_ptr, post_mode);
        }
        let (mut w_p, mut sc_p, mut bi_p, mut x_p, mut y_p) =
            (lin.w.ptr, lin.sc.ptr, lin.bi.ptr, x_batch_ptr, y_batch_ptr);
        let (mut rows, mut cols, mut bc, mut mode) =
            (lin.rows, lin.cols, b_count as i32, post_mode);
        if cols == (Q38_D as i32) && b_count == 2 {
            let grid_x = (rows as u32).div_ceil(32);
            let mut p = kargs![w_p, sc_p, bi_p, x_p, y_p, rows, bc, mode];
            return self.launch_kern(
                stream,
                self.fns.q4_gemv_2560_b2,
                (grid_x, 1),
                512,
                &mut p,
                "q38_q4_gemv_2560_b2",
            );
        }
        if b_count == 2 {
            let grid_x = (rows as u32).div_ceil(8);
            let mut p = kargs![w_p, sc_p, bi_p, x_p, y_p, rows, cols, mode];
            return self.launch_kern(
                stream,
                self.fns.q4_gemv_b2,
                (grid_x, 1),
                256,
                &mut p,
                "q38_q4_gemv_b2",
            );
        }
        let tc_min_b: usize = self.hot_env.tc_b8_min_b;
        if !exact_0ulp && b_count >= tc_min_b && (cols & 31) == 0 {
            if let Some(f_tc) = self.fns.q4_gemm_b8_tc_bf16 {
                let grid_x = (rows as u32).div_ceil(32);
                let grid_y = (b_count as u32).div_ceil(16);
                let mut p = kargs![w_p, sc_p, bi_p, x_p, y_p, rows, cols, bc, mode];
                return self.launch_kern(
                    stream,
                    f_tc,
                    (grid_x, grid_y),
                    256,
                    &mut p,
                    "q38_q4_gemm_b8_tc_bf16",
                );
            }
        }
        if cols == (Q38_D as i32) && b_count <= 4 {
            let grid_x = (rows as u32).div_ceil(32);
            let mut p = kargs![w_p, sc_p, bi_p, x_p, y_p, rows, bc, mode];
            return self.launch_kern(
                stream,
                self.fns.q4_gemv_2560_b4,
                (grid_x, 1),
                512,
                &mut p,
                "q38_q4_gemv_2560_b4",
            );
        }
        if exact_0ulp && (cols & 63) == 0 {
            if let Some(ms) = self.fns.multislot_1713.as_ref() {
                let grid_x = (rows as u32).div_ceil(32);
                let grid_y = (b_count as u32)
                    .div_ceil(crate::generated_spec::Q38_MAX_CONCURRENT_SLOTS_1713_SSOT as u32);
                let mut p = kargs![w_p, sc_p, bi_p, x_p, y_p, rows, cols, bc, mode];
                return self.launch_kern(
                    stream,
                    ms.q4_gemm_b16_0ulp,
                    (grid_x, grid_y),
                    512,
                    &mut p,
                    "q38_q4_gemm_b16_0ulp_1713",
                );
            }
        }
        if !exact_0ulp {
            if let Some(f_hw) = self.fns.q4_gemm_b9_hw {
                let grid_x = (rows as u32).div_ceil(16);
                let grid_y = (b_count as u32).div_ceil(9);
                let mut p = kargs![w_p, sc_p, bi_p, x_p, y_p, rows, cols, bc, mode];
                return self.launch_kern(
                    stream,
                    f_hw,
                    (grid_x, grid_y),
                    256,
                    &mut p,
                    "q38_q4_gemm_b9_hw",
                );
            }
        }
        let grid_x = (rows as u32).div_ceil(32);
        let grid_y = (b_count as u32).div_ceil(9);
        let mut p = kargs![w_p, sc_p, bi_p, x_p, y_p, rows, cols, bc, mode];
        self.launch_kern(
            stream,
            self.fns.q4_gemm_b8,
            (grid_x, grid_y),
            512,
            &mut p,
            "q38_q4_gemm_b8",
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_hc_pre_batch(
        &self,
        stream: CUstream,
        hc: &HyperConnGpu,
        bb: &Qwen38BatchBuffers,
        b_count: usize,
        refresh_norm: bool,
        prepacked_hc: bool,
        need_f32: bool,
        need_i8: bool,
    ) -> Result<(), String> {
        if let Some(kernels) = self.fns.gr_prefill.filter(|_| bb.alias_wide) {
            return self.launch_prefill_gr(
                stream,
                hc,
                bb,
                b_count,
                refresh_norm,
                prepacked_hc,
                need_f32,
                need_i8,
                kernels,
            );
        }
        let b_u32 = b_count as u32;
        let (mut hc_in, mut gam, mut normed) =
            (bb.d_b_hc.ptr, hc.hc_norm.ptr, bb.d_b_hc_normed.ptr);
        if !prepacked_hc {
            let mut p_norm = kargs![hc_in, gam, normed];
            self.launch_kern(
                stream,
                self.fns.hc_norm4_batch,
                (4, b_u32),
                256,
                &mut p_norm,
                "q38_hc_norm4_batch",
            )?;
        }

        self.launch_hc_projections_mode(
            stream,
            hc,
            normed,
            bb.hc_low_ptr(),
            bb.d_b_hc_inj4.ptr,
            bb.mixed_ptr(b_count),
            b_count,
            false,
        )
    }

    pub(crate) fn launch_hc_pre_batch_0ulp_1713(
        &self,
        stream: CUstream,
        hc: &HyperConnGpu,
        bb: &Qwen38BatchBuffers,
        b_count: usize,
        prepacked_hc: bool,
    ) -> Result<(), String> {
        let b_u32 = b_count as u32;
        let (mut hc_in, mut gam, mut normed) =
            (bb.d_b_hc.ptr, hc.hc_norm.ptr, bb.d_b_hc_normed.ptr);
        if !prepacked_hc {
            let mut p_norm = kargs![hc_in, gam, normed];
            self.launch_kern(
                stream,
                self.fns.hc_norm4_batch,
                (4, b_u32),
                256,
                &mut p_norm,
                "q38_hc_norm4_batch",
            )?;
        }
        self.launch_hc_projections_mode(
            stream,
            hc,
            normed,
            bb.hc_low_ptr(),
            bb.d_b_hc_inj4.ptr,
            bb.mixed_ptr(b_count),
            b_count,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_hc_projections(
        &self,
        stream: CUstream,
        hc: &HyperConnGpu,
        normed: CUdeviceptr,
        low_p: CUdeviceptr,
        inj4_p: CUdeviceptr,
        mixed: CUdeviceptr,
        b_count: usize,
    ) -> Result<(), String> {
        self.launch_hc_projections_mode(stream, hc, normed, low_p, inj4_p, mixed, b_count, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_hc_projections_mode(
        &self,
        stream: CUstream,
        hc: &HyperConnGpu,
        mut normed: CUdeviceptr,
        mut low_p: CUdeviceptr,
        mut inj4_p: CUdeviceptr,
        mut mixed: CUdeviceptr,
        b_count: usize,
        exact_0ulp_1713: bool,
    ) -> Result<(), String> {
        let b_u32 = b_count as u32;
        let mut bc = b_count as i32;
        let (down, up, inject) = match &hc.projections {
            HyperProjections::Q4 { down, up, inject } => (down, up, inject),
            HyperProjections::Q8 {
                down_weights,
                down_scales,
                up_weights,
                up_scales,
                rows,
                down_kernel,
                up_kernel,
            } => {
                let (mut dw, mut ds, mut nr) = (down_weights.ptr, down_scales.ptr, *rows);
                let mut args = kargs![dw, ds, normed, low_p, inj4_p, nr];
                self.launch_kern(
                    stream,
                    *down_kernel,
                    ((nr as u32).div_ceil(8), b_u32),
                    256,
                    &mut args,
                    "q38_hc_q8_down_inject",
                )?;
                let (mut uw, mut us) = (up_weights.ptr, up_scales.ptr);
                let mut args = kargs![uw, us, low_p, normed, mixed];
                return self.launch_kern(
                    stream,
                    *up_kernel,
                    ((Q38_D as u32).div_ceil(8), b_u32),
                    256,
                    &mut args,
                    "q38_hc_q8_up_mix",
                );
            }
        };
        let (mut dw_p, mut dsc_p, mut dbi_p) = (down.w.ptr, down.sc.ptr, down.bi.ptr);
        let (mut iw_p, mut isc_p, mut ibi_p, mut has_inj) = if let Some(inj) = inject {
            (inj.w.ptr, inj.sc.ptr, inj.bi.ptr, 1i32)
        } else {
            (0u64, 0u64, 0u64, 0i32)
        };
        if b_count == 1 {
            let mut p_di =
                kargs![dw_p, dsc_p, dbi_p, iw_p, isc_p, ibi_p, normed, low_p, inj4_p, has_inj];
            if let Some(gk) = &self.fns.gdn_wy {
                let grid_di = if has_inj == 1 { 162u32 } else { 160u32 };
                self.launch_kern(
                    stream,
                    gk.hc_down_fast,
                    (grid_di, 1),
                    320,
                    &mut p_di,
                    "q38_hc_down_inj_10k_fast",
                )?;
            } else {
                let grid_di = if has_inj == 1 { 81u32 } else { 80u32 };
                self.launch_kern(
                    stream,
                    self.fns.hc_down_inj_10k,
                    (grid_di, 1),
                    256,
                    &mut p_di,
                    "q38_hc_down_inj_10k",
                )?;
            }
            let (mut uw_p, mut usc_p, mut ubi_p) = (up.w.ptr, up.sc.ptr, up.bi.ptr);
            let mut p_um = kargs![uw_p, usc_p, ubi_p, low_p, normed, mixed];
            return self.launch_kern(
                stream,
                self.fns.hc_up_mix4,
                (320, 1),
                256,
                &mut p_um,
                "q38_hc_up_mix4",
            );
        }
        if b_count == 2 {
            let grid_di = if has_inj == 1 { 81u32 } else { 80u32 };
            let mut p_di =
                kargs![dw_p, dsc_p, dbi_p, iw_p, isc_p, ibi_p, normed, low_p, inj4_p, has_inj];
            self.launch_kern(
                stream,
                self.fns.hc_down_inj_10k_b2,
                (grid_di, 1),
                256,
                &mut p_di,
                "q38_hc_down_inj_10k_b2",
            )?;
            let (mut uw_p, mut usc_p, mut ubi_p) = (up.w.ptr, up.sc.ptr, up.bi.ptr);
            let mut p_um = kargs![uw_p, usc_p, ubi_p, low_p, normed, mixed];
            return self.launch_kern(
                stream,
                self.fns.hc_up_mix4_b2,
                (320, 1),
                256,
                &mut p_um,
                "q38_hc_up_mix4_b2",
            );
        }
        if b_count <= 4 {
            // `B = 3, 4`: rows in pairs with the `81`-CTA `b2` kernel (plus one scalar row for
            // `B = 3`) instead of the `41`-CTA `b4` kernel. On RTX PRO 5000 a whole verify drops
            // from 11.66 to 10.75 ms (`B = 3`) and 13.47 to 12.40 ms (`B = 4`). Both kernels
            // match the scalar decode kernel bit for bit.
            let grid_di = if has_inj == 1 { 81u32 } else { 80u32 };
            for r0 in (0..b_count).step_by(2) {
                let (mut nx, mut lo, mut i4) = (
                    normed + (r0 * Q38_HC_D * 4) as u64,
                    low_p + (r0 * 320 * 4) as u64,
                    inj4_p + (r0 * 4 * 4) as u64,
                );
                let mut p_di = kargs![dw_p, dsc_p, dbi_p, iw_p, isc_p, ibi_p, nx, lo, i4, has_inj];
                if r0 + 1 < b_count {
                    self.launch_kern(
                        stream,
                        self.fns.hc_down_inj_10k_b2,
                        (grid_di, 1),
                        256,
                        &mut p_di,
                        "q38_hc_down_inj_10k_b2",
                    )?;
                } else if let Some(gk) = &self.fns.gdn_wy {
                    let grid_fast = if has_inj == 1 { 162u32 } else { 160u32 };
                    self.launch_kern(
                        stream,
                        gk.hc_down_fast,
                        (grid_fast, 1),
                        320,
                        &mut p_di,
                        "q38_hc_down_inj_10k_fast",
                    )?;
                } else {
                    self.launch_kern(
                        stream,
                        self.fns.hc_down_inj_10k,
                        (grid_di, 1),
                        256,
                        &mut p_di,
                        "q38_hc_down_inj_10k",
                    )?;
                }
            }
        } else if let (true, true, Some(ms)) = (
            exact_0ulp_1713,
            b_count >= 5,
            self.fns.multislot_1713.as_ref(),
        ) {
            let grid_di = if has_inj == 1 { 41u32 } else { 40u32 };
            let grid_b16 =
                b_u32.div_ceil(crate::generated_spec::Q38_MAX_CONCURRENT_SLOTS_1713_SSOT as u32);
            let mut p_di =
                kargs![dw_p, dsc_p, dbi_p, iw_p, isc_p, ibi_p, normed, low_p, inj4_p, bc, has_inj];
            self.launch_kern(
                stream,
                ms.hc_down_inj_10k_b16_0ulp,
                (grid_di, grid_b16),
                256,
                &mut p_di,
                "q38_hc_down_inj_10k_b16_0ulp_1713",
            )?;
        } else if let (true, Some(f_b9)) = (b_count >= 5, self.fns.hc_down_inj_10k_b9) {
            let grid_di = if has_inj == 1 { 41u32 } else { 40u32 };
            let grid_b5 = b_u32.div_ceil(5);
            let mut p_di =
                kargs![dw_p, dsc_p, dbi_p, iw_p, isc_p, ibi_p, normed, low_p, inj4_p, bc, has_inj];
            self.launch_kern(
                stream,
                f_b9,
                (grid_di, grid_b5),
                256,
                &mut p_di,
                "q38_hc_down_inj_10k_b9",
            )?;
        } else {
            let grid_di = if has_inj == 1 { 41u32 } else { 40u32 };
            let grid_b4 = b_u32.div_ceil(4);
            let mut p_di =
                kargs![dw_p, dsc_p, dbi_p, iw_p, isc_p, ibi_p, normed, low_p, inj4_p, bc, has_inj];
            self.launch_kern(
                stream,
                self.fns.hc_down_inj_10k_b4,
                (grid_di, grid_b4),
                256,
                &mut p_di,
                "q38_hc_down_inj_10k_b4",
            )?;
        }

        let (mut uw_p, mut usc_p, mut ubi_p) = (up.w.ptr, up.sc.ptr, up.bi.ptr);
        if let (true, true, Some(ms)) = (
            exact_0ulp_1713,
            b_count >= 5,
            self.fns.multislot_1713.as_ref(),
        ) {
            let grid_b16 =
                b_u32.div_ceil(crate::generated_spec::Q38_MAX_CONCURRENT_SLOTS_1713_SSOT as u32);
            let mut p_um = kargs![uw_p, usc_p, ubi_p, low_p, normed, mixed, bc];
            return self.launch_kern(
                stream,
                ms.hc_up_mix4_b16_0ulp,
                (320, grid_b16),
                256,
                &mut p_um,
                "q38_hc_up_mix4_b16_0ulp_1713",
            );
        }
        if let Some(f_up9) = self.fns.hc_up_mix4_b9 {
            let grid_b9 = b_u32.div_ceil(9);
            let mut p_um = kargs![uw_p, usc_p, ubi_p, low_p, normed, mixed, bc];
            return self.launch_kern(
                stream,
                f_up9,
                (320, grid_b9),
                256,
                &mut p_um,
                "q38_hc_up_mix4_b9",
            );
        }
        let grid_b8 = b_u32.div_ceil(8);
        let mut p_um = kargs![uw_p, usc_p, ubi_p, low_p, normed, mixed, bc];
        self.launch_kern(
            stream,
            self.fns.hc_up_mix4_b8,
            (320, grid_b8),
            256,
            &mut p_um,
            "q38_hc_up_mix4_b8",
        )
    }

    pub(crate) fn launch_hc_post_batch(
        &self,
        stream: CUstream,
        bb: &Qwen38BatchBuffers,
        b_count: usize,
        next_gamma: Option<CUdeviceptr>,
    ) -> Result<bool, String> {
        let (mut hc_io, mut br, mut inj4) = (
            bb.d_b_hc.ptr,
            bb.branch_out_ptr(b_count),
            bb.d_b_hc_inj4.ptr,
        );
        if let Some(k) = self.fns.gr_prefill.filter(|_| bb.alias_wide) {
            let mut rs = self.wide_prefill.as_ref().unwrap().rs.ptr;
            if let Some(gk) = self.fns.gdn_wy.as_ref() {
                let do_pack = b_count >= prefill::WEIGHT_TILE_MIN_ROWS && next_gamma.is_some();
                let do_i8 = do_pack
                    && b_count >= prefill::I8_TILE_MIN_ROWS
                    && bb.has_packed_mixed()
                    && !self.hot_env.no_hc_i8;
                let mut gam = next_gamma.unwrap_or(0);
                let mut pk = if do_pack {
                    bb.pack_input_dst_ptr(hc_io)
                } else {
                    0
                };
                let (mut pi8, mut psc, mut psc_st) =
                    if do_i8 { bb.gr_hc_i8_ptrs() } else { (0, 0, 0) };
                let mut args = kargs![hc_io, br, inj4, rs, gam, pk, pi8, psc, psc_st];
                let grid_x = if b_count >= 1024 { 1 } else { 4 };
                self.launch_kern(
                    stream,
                    gk.gr_write_norm_pack,
                    (grid_x, b_count as u32),
                    320,
                    &mut args,
                    "q38_gr_write_norm_pack_batch",
                )?;
                return Ok(do_pack);
            }
            let mut args = kargs![hc_io, br, inj4, rs];
            self.launch_kern(
                stream,
                k.write,
                (4, b_count as u32),
                256,
                &mut args,
                "q38_gr_write_norm_rs_batch",
            )?;
            return Ok(false);
        }
        if let Some(mut gam) = next_gamma {
            let mut normed = bb.d_b_hc_normed.ptr;
            let mut p = kargs![hc_io, br, inj4, gam, normed];
            self.launch_kern(
                stream,
                self.fns.hc_inject4_norm4_batch,
                (4, b_count as u32),
                256,
                &mut p,
                "q38_hc_inject4_norm4_batch",
            )?;
            return Ok(true);
        }
        let mut p = kargs![hc_io, br, inj4];
        self.launch_kern(
            stream,
            self.fns.hc_inject4_vec_batch,
            (3, b_count as u32),
            256,
            &mut p,
            "q38_hc_inject4_vec_batch",
        )?;
        Ok(false)
    }

    pub(crate) fn enqueue_batch_48_layers(
        &self,
        stream: CUstream,
        bb: &Qwen38BatchBuffers,
        ckpt: Option<&Qwen38VerifyRowCkpt>,
        b_count: usize,
        early_stop_final_mlp: bool,
    ) -> Result<(), String> {
        let b_u32 = b_count as u32;
        let mut bc = b_count as i32;
        let is_small_verify = b_count <= Q38_MAX_VERIFY_BATCH;
        let wide_ple_inline = bb.alias_wide && bb.d_b_ple_emb.byte_len == 0;
        if let Some(eg) = self.engram_gpu.as_ref().filter(|_| !wide_ple_inline) {
            unsafe {
                check_cu(
                    (self.ctx.api.cuEventRecord)(eg.fork_event, stream),
                    "cuEventRecord(ple_fork batch)",
                )?;
                check_cu(
                    (self.ctx.api.cuStreamWaitEvent)(eg.ple_stream, eg.fork_event, 0),
                    "cuStreamWaitEvent(ple_fork batch)",
                )?;
            }
            eg.launch_gather(
                eg.ple_stream,
                self.pdl,
                false,
                eg.d_b_trigrams.ptr,
                b_count,
                bb.ple_emb_ptr(b_count),
            )?;
            unsafe {
                check_cu(
                    (self.ctx.api.cuEventRecord)(self.ple_ready_event, eg.ple_stream),
                    "cuEventRecord(ple_ready batch)",
                )?;
            }
        }
        {
            let max_gy = crate::generated_spec::CUDA_MAX_GRID_YZ as usize;
            let mut off = 0usize;
            while off < b_count {
                let step = (b_count - off).min(max_gy);
                let (mut ew, mut esc, mut ebi, mut tin, mut dhc) = (
                    self.embed.w.dev_ptr,
                    self.embed.sc.dev_ptr,
                    self.embed.bias_ptr(),
                    bb.d_b_tokens.ptr + (off * 4) as u64,
                    bb.d_b_hc.ptr + (off * Q38_HC_D * 4) as u64,
                );
                let mut p = kargs![ew, esc, ebi, tin, dhc];
                self.launch_kern(
                    stream,
                    self.fns.embed_init_hc4_batch,
                    (10, step as u32),
                    256,
                    &mut p,
                    "q38_embed_init_hc4_batch",
                )?;
                off += step;
            }
        }

        let mut gdn_p0_idx = 0usize;
        let mut gdn_p1_idx = 36usize;
        let mut hc_prepacked = false;
        let loop_on = self.loop_active();
        let schedule = crate::loop_adapter::q38::build_loop_schedule(if loop_on { 2 } else { 1 });

        for (sched_pos, step) in schedule.iter().enumerate() {
            let l_idx = step.physical_layer;
            let layer = &self.layers[l_idx];
            let mut force_refresh_attn = false;

            if loop_on {
                let adapter = self.loop_adapter.as_ref().unwrap();
                if step.step_idx == crate::loop_adapter::q38::Q38_LOOP_CORE_START {
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                adapter.d_anchor.ptr,
                                bb.d_b_hc.ptr,
                                b_count * Q38_HC_D * 4,
                                stream,
                            ),
                            "save loop anchor (batch)",
                        )?;
                    }
                    force_refresh_attn = true;
                } else if step.step_idx == crate::loop_adapter::q38::Q38_LOOP_CORE_END {
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                adapter.d_m_prev.ptr,
                                bb.d_b_hc.ptr,
                                b_count * Q38_HC_D * 4,
                                stream,
                            ),
                            "save loop m_prev (batch)",
                        )?;
                    }
                    self.launch_loop_workspace_entry(stream, b_count, bb.d_b_hc.ptr)?;
                    force_refresh_attn = true;
                }
                if step.is_core_pass1 {
                    let core_i = l_idx - crate::loop_adapter::q38::Q38_LOOP_CORE_START;
                    self.launch_loop_mixer(stream, core_i, b_count, bb.d_b_hc.ptr)?;
                    force_refresh_attn = true;
                }
            }

            let active_lora = if loop_on {
                let adapter = self.loop_adapter.as_ref().unwrap();
                if step.is_core_pass1 {
                    Some(&adapter.core_loras[l_idx - crate::loop_adapter::q38::Q38_LOOP_CORE_START])
                } else {
                    step.coda_idx.map(|c| &adapter.coda_loras[c])
                }
            } else {
                None
            };

            if !step.is_core_pass1 {
                if let Some(ple) = &layer.ple {
                    if bb.alias_wide {
                        if !wide_ple_inline && self.engram_gpu.is_some() {
                            unsafe {
                                check_cu(
                                    (self.ctx.api.cuStreamWaitEvent)(
                                        stream,
                                        self.ple_ready_event,
                                        0,
                                    ),
                                    "cuStreamWaitEvent(ple_ready batch)",
                                )?;
                            }
                        }
                        let sub_cap = bb.wide_ple_sub_cap();
                        let wp = self.wide_prefill.as_ref().unwrap();
                        let mut sub_pos_p = wp.sub_pos.ptr;
                        unsafe {
                            check_cu(
                                (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                    sub_pos_p,
                                    self.d_pos.ptr,
                                    4,
                                    stream,
                                ),
                                "init wide PLE sub_pos",
                            )?;
                        }
                        let (mut nk, mut nq, mut nc, mut cw, mut h9) = (
                            ple.norm_key.ptr,
                            ple.norm_query.ptr,
                            ple.norm_conv.ptr,
                            ple.conv_w4.ptr,
                            ple.hist9.ptr,
                        );
                        let mut next_h9 = wp.ple_history.ptr;
                        let ple_kv_ptr = bb.ple_kv_ptr();
                        for s_off in (0..b_count).step_by(sub_cap) {
                            let s_len = (b_count - s_off).min(sub_cap);
                            let s_u32 = s_len as u32;
                            let mut s_bc = s_len as i32;
                            let ple_emb_sub = if wide_ple_inline {
                                let dst = bb.ple_emb_ptr(s_len);
                                if let Some(eg) = self.engram_gpu.as_ref() {
                                    eg.launch_gather(
                                        stream,
                                        self.pdl,
                                        false,
                                        eg.d_b_trigrams.ptr + (s_off * 16) as u64,
                                        s_len,
                                        dst,
                                    )?;
                                } else if let Some((emb_host, _)) = wp.host_staging.as_ref() {
                                    unsafe {
                                        check_cu(
                                            (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                                dst,
                                                emb_host.host_ptr.add(s_off * Q38_D * 4).cast(),
                                                s_len * Q38_D * 4,
                                                stream,
                                            ),
                                            "HtoD(wide inline ple_emb)",
                                        )?;
                                    }
                                }
                                dst
                            } else {
                                bb.ple_emb_ptr(b_count) + (s_off * Q38_D * 4) as u64
                            };
                            if b_count >= prefill::WEIGHT_TILE_MIN_ROWS {
                                let xp_ple = self.pack_prefill_input_to(
                                    stream,
                                    ple_emb_sub,
                                    bb.ple_emb_pack_ptr(),
                                    s_len * Q38_D,
                                    0,
                                    0,
                                )?;
                                self.project_packed(
                                    stream,
                                    bb,
                                    ple.kv_proj.planes(),
                                    xp_ple,
                                    ple_kv_ptr,
                                    (Q38_HC_D + Q38_D, Q38_D, s_len),
                                    false,
                                )?;
                            } else {
                                self.launch_dense_projection(
                                    stream,
                                    &ple.kv_proj,
                                    ple_emb_sub,
                                    ple_kv_ptr,
                                    s_len,
                                )?;
                            }
                            let mut hc_sub = bb.d_b_hc.ptr + (s_off * Q38_HC_D * 4) as u64;
                            let mut kv_b = ple_kv_ptr;
                            if let Some(gk) = self.fns.gdn_wy.as_ref() {
                                let slab_bytes = ((sub_cap * Q38_HC_D * 4 + 255) & !255) as u64;
                                let mut gv_tmp = bb.ple_gv_tmp_ptr(s_len);
                                let mut gvn_tmp = gv_tmp + slab_bytes;
                                let mut p_prep = kargs![hc_sub, kv_b, nk, nq, nc, gv_tmp, gvn_tmp];
                                self.launch_kern(
                                    stream,
                                    gk.ple_prep_wide,
                                    (4, s_u32),
                                    256,
                                    &mut p_prep,
                                    "q38_ple_prep_wide",
                                )?;
                                let mut p_conv = kargs![
                                    hc_sub, gv_tmp, gvn_tmp, cw, h9, next_h9, sub_pos_p, s_bc
                                ];
                                self.launch_kern(
                                    stream,
                                    gk.ple_conv_wide,
                                    (40, s_u32.div_ceil(8)),
                                    256,
                                    &mut p_conv,
                                    "q38_ple_conv_wide",
                                )?;
                                unsafe {
                                    check_cu(
                                        (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                            h9,
                                            next_h9,
                                            9 * Q38_HC_D * 4,
                                            stream,
                                        ),
                                        "update wide PLE conv history",
                                    )?;
                                }
                            } else {
                                let mut p_ple =
                                    kargs![hc_sub, kv_b, nk, nq, nc, cw, h9, sub_pos_p, s_bc];
                                self.launch_kern(
                                    stream,
                                    self.fns.ple_inject_seq_b,
                                    (4, 1),
                                    256,
                                    &mut p_ple,
                                    "q38_ple_inject_seq_b",
                                )?;
                            }
                            if s_off + s_len < b_count {
                                let mut p_add = kargs![sub_pos_p, s_bc];
                                self.launch_kern(
                                    stream,
                                    self.fns.add_pos,
                                    (1, 1),
                                    1,
                                    &mut p_add,
                                    "q38_add_pos",
                                )?;
                            }
                        }
                    } else {
                        let ple_emb = bb.ple_emb_ptr(b_count);
                        if self.engram_gpu.is_some() {
                            unsafe {
                                check_cu(
                                    (self.ctx.api.cuStreamWaitEvent)(
                                        stream,
                                        self.ple_ready_event,
                                        0,
                                    ),
                                    "cuStreamWaitEvent(ple_ready batch)",
                                )?;
                            }
                        }
                        let ple_kv_ptr = bb.ple_kv_ptr();
                        self.launch_dense_projection(
                            stream,
                            &ple.kv_proj,
                            ple_emb,
                            ple_kv_ptr,
                            b_count,
                        )?;
                        let (mut hc_io, mut kv_b) = (bb.d_b_hc.ptr, ple_kv_ptr);
                        let (mut nk, mut nq, mut nc, mut cw, mut h9, mut pos_p) = (
                            ple.norm_key.ptr,
                            ple.norm_query.ptr,
                            ple.norm_conv.ptr,
                            ple.conv_w4.ptr,
                            ple.hist9.ptr,
                            self.d_pos.ptr,
                        );
                        if is_small_verify {
                            let mut p_ckpt: CUdeviceptr = ckpt
                                .filter(|_| b_count >= 2)
                                .map(|c| c.ple_hist9_rows.dev_ptr())
                                .unwrap_or(0);
                            let mut p_ple =
                                kargs![hc_io, kv_b, nk, nq, nc, cw, h9, p_ckpt, pos_p, bc];
                            self.launch_kern(
                                stream,
                                self.fns.ple_inject_ckpt_b8,
                                (4, 1),
                                256,
                                &mut p_ple,
                                "q38_ple_inject_ckpt_b8",
                            )?;
                        } else {
                            let mut p_ple = kargs![hc_io, kv_b, nk, nq, nc, cw, h9, pos_p, bc];
                            self.launch_kern(
                                stream,
                                self.fns.ple_inject_seq_b,
                                (4, 1),
                                256,
                                &mut p_ple,
                                "q38_ple_inject_seq_b",
                            )?;
                        }
                    }
                }
            }

            let refresh_attn = step.step_idx == 0
                || (!step.is_core_pass1 && layer.ple.is_some())
                || force_refresh_attn;
            self.launch_hc_pre_batch(
                stream,
                &layer.attn_hc,
                bb,
                b_count,
                refresh_attn,
                hc_prepacked && !refresh_attn,
                active_lora.is_some(),
                !Self::use_mxfp8_dense_prefill(),
            )?;

            match &layer.attn {
                AttentionBranchGpu::Gdn {
                    in_all,
                    out_proj,
                    conv_w4,
                    a_log,
                    dt_bias,
                    norm_w,
                    conv_hist3,
                    state_f32,
                } => {
                    let (conv_hist3, state_f32) = if step.is_core_pass1 {
                        let core_i = l_idx - crate::loop_adapter::q38::Q38_LOOP_CORE_START;
                        let p1g = self.loop_adapter.as_ref().unwrap().pass1_gdn[core_i]
                            .as_ref()
                            .unwrap();
                        (&p1g.conv_hist3, &p1g.state_f32)
                    } else {
                        (conv_hist3, state_f32)
                    };
                    let gdn_idx = if step.is_core_pass1 {
                        let i = gdn_p1_idx;
                        gdn_p1_idx += 1;
                        i
                    } else {
                        let i = gdn_p0_idx;
                        gdn_p0_idx += 1;
                        i
                    };
                    if bb.alias_wide {
                        let sub_cap = bb.wide_gdn_sub_cap();
                        let gin_ptr = bb.gdn_in_ptr();
                        let qkv_c_base = bb.qkv_conv_ptr(sub_cap);
                        let next_ch3 = self.wide_prefill.as_ref().unwrap().conv_history.ptr;
                        let use_wy_cfg = !self.hot_env.no_gdn_wy;
                        for s_off in (0..b_count).step_by(sub_cap) {
                            let s_len = (b_count - s_off).min(sub_cap);
                            let s_u32 = s_len as u32;
                            let mut s_bc = s_len as i32;
                            if b_count >= prefill::I8_TILE_MIN_ROWS && self.fns.gdn_wy.is_some() {
                                // `Q, K, V, Z` (`16,384` rows) in `581.8 TOP/s` Block-32 `INT8`;
                                // `B[48], A[48]` recurrence decay/beta gates (`96` rows) in FP16!
                                let (w, sc, bi) = in_all.planes();
                                let bits: u64 = if bi == 0 { 8 } else { 4 };
                                let elem_off = (16_384 * Q38_D) as u64;
                                let xp_in =
                                    bb.packed_mixed_ptr(b_count) + (s_off * Q38_D * 2) as u64;
                                let x_in_q = if Self::use_mxfp8_dense_prefill() {
                                    self.quant_prefill_i8_to(
                                        stream,
                                        0,
                                        xp_in,
                                        s_len,
                                        Q38_D,
                                        (s_len + 3) & !3,
                                        bb.mixed_i8_base_ptr(),
                                    )?
                                } else {
                                    bb.mixed_i8_slice_ptrs(s_off)
                                };
                                self.project_packed_i8_strided(
                                    stream,
                                    bb,
                                    (w, sc, bi),
                                    x_in_q,
                                    gin_ptr,
                                    (16_384, Q38_D, s_len),
                                    16_480,
                                )?;
                                self.project_packed_strided(
                                    stream,
                                    bb,
                                    (
                                        w + elem_off * bits / 8,
                                        sc + elem_off / 32 * 2,
                                        if bi == 0 { 0 } else { bi + elem_off / 32 * 2 },
                                    ),
                                    xp_in,
                                    gin_ptr + (16_384 * 4) as u64,
                                    (96, Q38_D, s_len),
                                    16_480,
                                    false,
                                )?;
                            } else if b_count >= prefill::WEIGHT_TILE_MIN_ROWS {
                                let xp_in =
                                    bb.packed_mixed_ptr(b_count) + (s_off * Q38_D * 2) as u64;
                                self.project_packed(
                                    stream,
                                    bb,
                                    in_all.planes(),
                                    xp_in,
                                    gin_ptr,
                                    (16_480, Q38_D, s_len),
                                    false,
                                )?;
                            } else {
                                self.launch_dense_projection(
                                    stream,
                                    in_all,
                                    bb.mixed_ptr(b_count) + (s_off * Q38_D * 4) as u64,
                                    gin_ptr,
                                    s_len,
                                )?;
                            }
                            if let Some(loras) = active_lora {
                                self.launch_loop_gdn_in_loras(
                                    stream,
                                    loras,
                                    bb.mixed_ptr(b_count) + (s_off * Q38_D * 4) as u64,
                                    gin_ptr,
                                    s_len,
                                )?;
                            }
                            let (mut gin, mut cw, mut ch3, mut qkv_c, mut next) =
                                (gin_ptr, conv_w4.ptr, conv_hist3.ptr, qkv_c_base, next_ch3);
                            let mut args = kargs![gin, cw, ch3, qkv_c, next, s_bc];
                            self.launch_kern(
                                stream,
                                self.fns.wide_conv.unwrap(),
                                (40, s_u32.div_ceil(8)),
                                256,
                                &mut args,
                                "q38_gdn_conv_silu_wide",
                            )?;
                            unsafe {
                                check_cu(
                                    (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                        ch3,
                                        next,
                                        3 * Q38_HC_D * 4,
                                        stream,
                                    ),
                                    "update wide GDN convolution history",
                                )?;
                            }
                            let use_wy = use_wy_cfg && s_len >= 16;
                            let launched_wy =
                                if let Some(gk) = self.fns.gdn_wy.as_ref().filter(|_| use_wy) {
                                    self.launch_gdn_wy_prefill(
                                        stream, gk, bb, s_len, gin_ptr, qkv_c_base, a_log, dt_bias,
                                        norm_w, state_f32,
                                    )?
                                } else {
                                    false
                                };
                            let mut gout = bb.gdn_out_ptr(s_len, launched_wy);
                            if !launched_wy {
                                let (mut al, mut dtb, mut nw, mut sig_gate, mut st_p) = (
                                    a_log.ptr,
                                    dt_bias.ptr,
                                    norm_w.ptr,
                                    self.use_gdn_sigmoid_gate,
                                    state_f32.ptr,
                                );
                                let mut p_rec =
                                    kargs![qkv_c, gin, al, dtb, nw, sig_gate, s_bc, st_p, gout];
                                self.launch_kern(
                                    stream,
                                    self.fns.gdn_recurrent_step_seq_b,
                                    (48, 1),
                                    128,
                                    &mut p_rec,
                                    "q38_gdn_recurrent_step_seq_b",
                                )?;
                            }
                            let out_dst = bb.branch_out_ptr(b_count) + (s_off * Q38_D * 4) as u64;
                            if b_count >= prefill::I8_TILE_MIN_ROWS
                                && self.fns.gdn_wy.is_some()
                                && !self.hot_env.no_gdnout_i8
                            {
                                let gout_i8 = self.quant_prefill_i8_to(
                                    stream,
                                    gout,
                                    0,
                                    s_len,
                                    6_144,
                                    (s_len + 3) & !3,
                                    bb.work_base_ptr(),
                                )?;
                                self.project_packed_i8(
                                    stream,
                                    bb,
                                    out_proj.planes(),
                                    gout_i8,
                                    out_dst,
                                    (Q38_D, 6_144, s_len),
                                )?;
                            } else if b_count >= prefill::WEIGHT_TILE_MIN_ROWS {
                                let xp_out =
                                    self.pack_prefill_input(stream, bb, gout, s_len * 6_144, 0, 0)?;
                                self.project_packed(
                                    stream,
                                    bb,
                                    out_proj.planes(),
                                    xp_out,
                                    out_dst,
                                    (Q38_D, 6_144, s_len),
                                    false,
                                )?;
                            } else {
                                self.launch_dense_projection(
                                    stream, out_proj, gout, out_dst, s_len,
                                )?;
                            }
                            if let Some(l) = active_lora.and_then(|al| al.gdn_out_proj.as_ref()) {
                                self.launch_loop_lora_add(
                                    stream,
                                    l,
                                    gout,
                                    6_144,
                                    out_dst,
                                    Q38_D as i32,
                                    0,
                                    s_len,
                                    0,
                                    0,
                                    0,
                                )?;
                            }
                        }
                    } else {
                        let gin_ptr = bb.gdn_in_ptr();
                        self.launch_dense_projection(
                            stream,
                            in_all,
                            bb.mixed_ptr(b_count),
                            gin_ptr,
                            b_count,
                        )?;
                        if let Some(loras) = active_lora {
                            self.launch_loop_gdn_in_loras(
                                stream,
                                loras,
                                bb.mixed_ptr(b_count),
                                gin_ptr,
                                b_count,
                            )?;
                        }
                        let (mut gin, mut cw, mut ch3, mut qkv_c) = (
                            gin_ptr,
                            conv_w4.ptr,
                            conv_hist3.ptr,
                            bb.qkv_conv_ptr(b_count),
                        );
                        let (mut al, mut dtb, mut nw, mut sig_gate, mut st_p) = (
                            a_log.ptr,
                            dt_bias.ptr,
                            norm_w.ptr,
                            self.use_gdn_sigmoid_gate,
                            state_f32.ptr,
                        );
                        let gdn_out_dev_ptr = if is_small_verify {
                            let mut gout = bb.gdn_out_ptr(b_count, false);
                            let use_replay_ssm = self.replay_ssm && b_count >= 2 && ckpt.is_some();
                            let use_dualslot_ssm =
                                self.dualslot_ssm_active() && b_count >= 2 && ckpt.is_some();
                            let (mut c_ckpt, mut rep_ckpt, mut alt_p) =
                                if let Some(c) = ckpt.filter(|_| b_count >= 2) {
                                    if !self.replay_ssm && !use_dualslot_ssm {
                                        unsafe {
                                            c.gdn_state_snap[gdn_idx].copy_from_dev_async(
                                                &self.ctx,
                                                state_f32.ptr,
                                                state_f32.byte_len,
                                                stream,
                                                "snapshot verify gdn.state_f32",
                                            )?;
                                        }
                                    }
                                    let alt_ptr = if use_dualslot_ssm {
                                        c.gdn_state_snap[gdn_idx].dev_ptr()
                                    } else {
                                        0
                                    };
                                    (
                                        c.gdn_conv_rows[gdn_idx].dev_ptr(),
                                        c.gdn_replay_rows[gdn_idx].dev_ptr(),
                                        alt_ptr,
                                    )
                                } else {
                                    (0, 0, 0)
                                };
                            let mut p_conv = kargs![gin, cw, ch3, c_ckpt, qkv_c, bc];
                            self.launch_kern(
                                stream,
                                self.fns.gdn_conv_silu_ckpt_b8,
                                (40, 1),
                                256,
                                &mut p_conv,
                                "q38_gdn_conv_silu_ckpt_b8",
                            )?;
                            if let Some(gk) = &self.fns.gdn_wy {
                                if use_dualslot_ssm {
                                    let mut p_ds = kargs![
                                        qkv_c, gin, al, dtb, nw, sig_gate, bc, st_p, alt_p,
                                        rep_ckpt, gout
                                    ];
                                    self.launch_kern(
                                        stream,
                                        gk.step_dualslot_r32.unwrap(),
                                        (48, 1),
                                        512,
                                        &mut p_ds,
                                        "q38_gdn_recurrent_step_dualslot_b8_r32",
                                    )?;
                                } else {
                                    let mut p_rec = kargs![
                                        qkv_c, gin, al, dtb, nw, sig_gate, bc, st_p, rep_ckpt, gout
                                    ];
                                    let (rec_fn, rec_name) = if use_replay_ssm {
                                        (
                                            gk.step_replay_ssm_r32,
                                            "q38_gdn_recurrent_step_replay_ssm_b8_r32",
                                        )
                                    } else {
                                        (gk.step_ckpt_r32, "q38_gdn_recurrent_step_ckpt_b8_r32")
                                    };
                                    self.launch_kern(
                                        stream,
                                        rec_fn,
                                        (48, 1),
                                        512,
                                        &mut p_rec,
                                        rec_name,
                                    )?;
                                }
                            } else {
                                let mut zero_ckpt = 0u64;
                                let mut p_rec_legacy = kargs![
                                    qkv_c, gin, al, dtb, nw, sig_gate, bc, st_p, zero_ckpt, gout
                                ];
                                self.launch_kern(
                                    stream,
                                    self.fns.gdn_recurrent_step_ckpt_b8,
                                    (48, 1),
                                    128,
                                    &mut p_rec_legacy,
                                    "q38_gdn_recurrent_step_ckpt_b8",
                                )?;
                            }
                            gout
                        } else {
                            let mut p_conv = kargs![gin, cw, ch3, qkv_c, bc];
                            self.launch_kern(
                                stream,
                                self.fns.gdn_conv_silu_seq_b,
                                (40, 1),
                                256,
                                &mut p_conv,
                                "q38_gdn_conv_silu_seq_b",
                            )?;
                            let use_wy = b_count >= 16 && !self.hot_env.no_gdn_wy;
                            let launched_wy =
                                if let Some(gk) = self.fns.gdn_wy.as_ref().filter(|_| use_wy) {
                                    self.launch_gdn_wy_prefill(
                                        stream, gk, bb, b_count, gin_ptr, qkv_c, a_log, dt_bias,
                                        norm_w, state_f32,
                                    )?
                                } else {
                                    false
                                };
                            let mut gout = bb.gdn_out_ptr(b_count, launched_wy);
                            if !launched_wy {
                                let mut p_rec =
                                    kargs![qkv_c, gin, al, dtb, nw, sig_gate, bc, st_p, gout];
                                self.launch_kern(
                                    stream,
                                    self.fns.gdn_recurrent_step_seq_b,
                                    (48, 1),
                                    128,
                                    &mut p_rec,
                                    "q38_gdn_recurrent_step_seq_b",
                                )?;
                            }
                            gout
                        };
                        self.launch_dense_projection(
                            stream,
                            out_proj,
                            gdn_out_dev_ptr,
                            bb.branch_out_ptr(b_count),
                            b_count,
                        )?;
                        if let Some(l) = active_lora.and_then(|al| al.gdn_out_proj.as_ref()) {
                            self.launch_loop_lora_add(
                                stream,
                                l,
                                gdn_out_dev_ptr,
                                6_144,
                                bb.branch_out_ptr(b_count),
                                Q38_D as i32,
                                0,
                                b_count,
                                0,
                                0,
                                0,
                            )?;
                        }
                    }
                }
                AttentionBranchGpu::Qsa {
                    qkv_idx,
                    o_proj,
                    q_norm_w,
                    k_norm_w,
                    idx_q_norm_w,
                    idx_k_norm_w,
                    k_cache_fp16,
                    v_cache_fp16,
                    k_scales_f16,
                    v_scales_f16,
                    idx_raw_k_cache,
                    idx_block_k_cache,
                } => {
                    let (
                        k_cache_fp16,
                        v_cache_fp16,
                        k_scales_f16,
                        v_scales_f16,
                        idx_raw_k_cache,
                        idx_block_k_cache,
                    ) = if step.is_core_pass1 {
                        let core_i = l_idx - crate::loop_adapter::q38::Q38_LOOP_CORE_START;
                        let p1q = self.loop_adapter.as_ref().unwrap().pass1_qsa[core_i]
                            .as_ref()
                            .unwrap();
                        (
                            &p1q.k_cache_fp16,
                            &p1q.v_cache_fp16,
                            &p1q.k_scales_f16,
                            &p1q.v_scales_f16,
                            &p1q.idx_raw_k_cache,
                            &p1q.idx_block_k_cache,
                        )
                    } else {
                        (
                            k_cache_fp16,
                            v_cache_fp16,
                            k_scales_f16,
                            v_scales_f16,
                            idx_raw_k_cache,
                            idx_block_k_cache,
                        )
                    };
                    if bb.alias_wide {
                        let sub_cap = bb.wide_sub_cap();
                        let mut sub_pos_p = self.wide_prefill.as_ref().unwrap().sub_pos.ptr;
                        unsafe {
                            check_cu(
                                (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                    sub_pos_p,
                                    self.d_pos.ptr,
                                    4,
                                    stream,
                                ),
                                "init wide QSA sub_pos",
                            )?;
                        }
                        let qsa_proj_ptr = bb.gdn_in_ptr();
                        for s_off in (0..b_count).step_by(sub_cap) {
                            let s_len = (b_count - s_off).min(sub_cap);
                            let s_u32 = s_len as u32;
                            if b_count >= prefill::I8_TILE_MIN_ROWS
                                && self.fns.gdn_wy.is_some()
                                && !self.hot_env.no_qsa_i8
                            {
                                // `Q + Q_gate + K + V` (`13,312` rows) in Group-64 `INT8`;
                                // `idx_q + idx_k` (`640` rows) in FP16 for exact sparse block selection!
                                let (w, sc, bi) = qkv_idx.planes();
                                let bits: u64 = if bi == 0 { 8 } else { 4 };
                                let elem_off = (13_312 * Q38_D) as u64;
                                let xp_in =
                                    bb.packed_mixed_ptr(b_count) + (s_off * Q38_D * 2) as u64;
                                let x_in_q = if Self::use_mxfp8_dense_prefill() {
                                    self.quant_prefill_i8_to(
                                        stream,
                                        0,
                                        xp_in,
                                        s_len,
                                        Q38_D,
                                        (s_len + 3) & !3,
                                        bb.mixed_i8_base_ptr(),
                                    )?
                                } else {
                                    bb.mixed_i8_slice_ptrs(s_off)
                                };
                                self.project_packed_i8_strided(
                                    stream,
                                    bb,
                                    (w, sc, bi),
                                    x_in_q,
                                    qsa_proj_ptr,
                                    (13_312, Q38_D, s_len),
                                    13_952,
                                )?;
                                self.project_packed_strided(
                                    stream,
                                    bb,
                                    (
                                        w + elem_off * bits / 8,
                                        sc + elem_off / 32 * 2,
                                        if bi == 0 { 0 } else { bi + elem_off / 32 * 2 },
                                    ),
                                    xp_in,
                                    qsa_proj_ptr + (13_312 * 4) as u64,
                                    (640, Q38_D, s_len),
                                    13_952,
                                    false,
                                )?;
                            } else if b_count >= prefill::WEIGHT_TILE_MIN_ROWS {
                                let xp_in =
                                    bb.packed_mixed_ptr(b_count) + (s_off * Q38_D * 2) as u64;
                                self.project_packed(
                                    stream,
                                    bb,
                                    qkv_idx.planes(),
                                    xp_in,
                                    qsa_proj_ptr,
                                    (13_952, Q38_D, s_len),
                                    false,
                                )?;
                            } else {
                                self.launch_dense_projection(
                                    stream,
                                    qkv_idx,
                                    bb.mixed_ptr(b_count) + (s_off * Q38_D * 4) as u64,
                                    qsa_proj_ptr,
                                    s_len,
                                )?;
                            }
                            if let Some(loras) = active_lora {
                                self.launch_loop_qsa_in_loras(
                                    stream,
                                    loras,
                                    bb.mixed_ptr(b_count) + (s_off * Q38_D * 4) as u64,
                                    qsa_proj_ptr,
                                    s_len,
                                )?;
                            }
                            let cur_pos_orig = self.host_pos + s_off;
                            let eff_pos_base = if let Some(ref bkv) = self.basin_kv {
                                let w_target = bkv.borrow().cfg.working_set;
                                let ep = cur_pos_orig.min(w_target);
                                let ep_i32 = ep as i32;
                                unsafe {
                                    check_cu(
                                        (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                            sub_pos_p,
                                            (&ep_i32 as *const i32).cast(),
                                            4,
                                            stream,
                                        ),
                                        "HtoD(wide QSA basin sub_pos)",
                                    )?;
                                }
                                ep
                            } else {
                                cur_pos_orig
                            };
                            if let Some(qk) = &self.fns.qsa_fast {
                                self.launch_qsa_batch_fast(
                                    stream,
                                    qk,
                                    bb,
                                    step.state_slot,
                                    s_len,
                                    sub_pos_p,
                                    eff_pos_base,
                                    cur_pos_orig,
                                    true,
                                    q_norm_w,
                                    k_norm_w,
                                    idx_q_norm_w,
                                    idx_k_norm_w,
                                    k_cache_fp16,
                                    v_cache_fp16,
                                    k_scales_f16.as_ref(),
                                    v_scales_f16.as_ref(),
                                    idx_raw_k_cache,
                                    idx_block_k_cache,
                                )?;
                            } else {
                                let (mut qp, mut qnw, mut knw, mut iqnw, mut invf, mut pos_p) = (
                                    qsa_proj_ptr,
                                    q_norm_w.ptr,
                                    k_norm_w.ptr,
                                    idx_q_norm_w.ptr,
                                    self.inv_freq32.ptr,
                                    sub_pos_p,
                                );
                                let (mut qrot, mut qgate, mut iq, mut sc_b, mut mask_b) =
                                    bb.qsa_ptrs(s_len);
                                let (mut kc, mut vc, mut irk) =
                                    (k_cache_fp16.ptr, v_cache_fp16.ptr, idx_raw_k_cache.ptr);
                                let mut p_prep = kargs![
                                    qp, qnw, knw, iqnw, invf, pos_p, qrot, qgate, kc, vc, iq, irk
                                ];
                                self.launch_kern(
                                    stream,
                                    self.fns.qsa_prep_batch,
                                    (31, s_u32),
                                    256,
                                    &mut p_prep,
                                    "q38_qsa_prep_batch",
                                )?;
                                let (mut iknw, mut ibk) = (idx_k_norm_w.ptr, idx_block_k_cache.ptr);
                                let mut p_blk = kargs![irk, iknw, invf, pos_p, ibk];
                                self.launch_kern(
                                    stream,
                                    self.fns.qsa_build_blocks_batch,
                                    (s_u32, 1),
                                    128,
                                    &mut p_blk,
                                    "q38_qsa_build_blocks_batch",
                                )?;
                                let max_seq_in_chunk = self.host_pos + s_off + s_len;
                                let max_blocks = (max_seq_in_chunk / 4) as u32;
                                let mut mstride = bb.mask_stride as i32;
                                if max_blocks > 512 {
                                    let grid_sb = max_blocks.div_ceil(8);
                                    let mut p_sc = kargs![iq, ibk, pos_p, mstride, sc_b];
                                    let mut p_sel = kargs![sc_b, pos_p, mstride, mask_b];
                                    self.launch_kern(
                                        stream,
                                        self.fns.qsa_score_blocks_batch,
                                        (grid_sb, s_u32),
                                        256,
                                        &mut p_sc,
                                        "q38_qsa_score_blocks_batch",
                                    )?;
                                    self.launch_kern(
                                        stream,
                                        self.fns.qsa_select_top512_batch,
                                        (1, s_u32),
                                        256,
                                        &mut p_sel,
                                        "q38_qsa_select_top512_batch",
                                    )?;
                                }
                                let mut aout = bb.qsa_out_ptr();
                                let mut p_attn =
                                    kargs![qrot, qgate, kc, vc, mask_b, pos_p, mstride, aout];
                                let (attn_fn, attn_name) =
                                    if crate::generated_low_ir::q38_qsa_prefetch_u4_1347_ir(
                                        self.hot_env.qsa_prefetch_u4,
                                        self.fns.qsa_attn_batch_u4.is_some(),
                                    ) {
                                        (
                                            self.fns.qsa_attn_batch_u4.unwrap(),
                                            "q38_qsa_attn_batch_u4",
                                        )
                                    } else {
                                        (self.fns.qsa_attn_batch, "q38_qsa_attn_batch")
                                    };
                                self.launch_kern(
                                    stream,
                                    attn_fn,
                                    (24, s_u32),
                                    256,
                                    &mut p_attn,
                                    attn_name,
                                )?;
                            }
                            let aout_ptr = bb.qsa_out_ptr();
                            let out_dst = bb.branch_out_ptr(b_count) + (s_off * Q38_D * 4) as u64;
                            if b_count >= prefill::I8_TILE_MIN_ROWS
                                && self.fns.gdn_wy.is_some()
                                && !self.hot_env.no_oproj_i8
                            {
                                let aout_i8 = self.quant_prefill_i8_to(
                                    stream,
                                    aout_ptr,
                                    0,
                                    s_len,
                                    6_144,
                                    (s_len + 3) & !3,
                                    bb.work_base_ptr(),
                                )?;
                                self.project_packed_i8(
                                    stream,
                                    bb,
                                    o_proj.planes(),
                                    aout_i8,
                                    out_dst,
                                    (Q38_D, 6_144, s_len),
                                )?;
                            } else if b_count >= prefill::WEIGHT_TILE_MIN_ROWS {
                                let xp_o = self.pack_prefill_input(
                                    stream,
                                    bb,
                                    aout_ptr,
                                    s_len * 6_144,
                                    0,
                                    0,
                                )?;
                                self.project_packed(
                                    stream,
                                    bb,
                                    o_proj.planes(),
                                    xp_o,
                                    out_dst,
                                    (Q38_D, 6_144, s_len),
                                    false,
                                )?;
                            } else {
                                self.launch_dense_projection(
                                    stream, o_proj, aout_ptr, out_dst, s_len,
                                )?;
                            }
                            if let Some(l) = active_lora.and_then(|al| al.qsa_o.as_ref()) {
                                self.launch_loop_lora_add(
                                    stream,
                                    l,
                                    aout_ptr,
                                    6_144,
                                    out_dst,
                                    Q38_D as i32,
                                    0,
                                    s_len,
                                    0,
                                    0,
                                    0,
                                )?;
                            }
                            if s_off + s_len < b_count {
                                let mut s_bc = s_len as i32;
                                let mut p_add = kargs![sub_pos_p, s_bc];
                                self.launch_kern(
                                    stream,
                                    self.fns.add_pos,
                                    (1, 1),
                                    1,
                                    &mut p_add,
                                    "q38_add_pos",
                                )?;
                            }
                        }
                    } else {
                        let qsa_proj_ptr = bb.gdn_in_ptr();
                        self.launch_dense_projection(
                            stream,
                            qkv_idx,
                            bb.mixed_ptr(b_count),
                            qsa_proj_ptr,
                            b_count,
                        )?;
                        if let Some(loras) = active_lora {
                            self.launch_loop_qsa_in_loras(
                                stream,
                                loras,
                                bb.mixed_ptr(b_count),
                                qsa_proj_ptr,
                                b_count,
                            )?;
                        }
                        let is_prefill_tail = ckpt.is_none();
                        let (qsa_pos_dev, eff_pos_base) = if let Some(ref bkv) = self.basin_kv {
                            let ep = if is_prefill_tail {
                                let w_target = bkv.borrow().cfg.working_set;
                                let ep = self.host_pos.min(w_target);
                                let ep_i32 = ep as i32;
                                unsafe {
                                    check_cu(
                                        (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                            self.d_global_pos.ptr,
                                            (&ep_i32 as *const i32).cast(),
                                            4,
                                            stream,
                                        ),
                                        "HtoD(QSA basin tail pos)",
                                    )?;
                                }
                                ep
                            } else {
                                bkv.borrow().global_eff_pos
                            };
                            (self.d_global_pos.ptr, ep)
                        } else {
                            (self.d_pos.ptr, self.host_pos)
                        };
                        if let Some(qk) = &self.fns.qsa_fast {
                            self.launch_qsa_batch_fast(
                                stream,
                                qk,
                                bb,
                                step.state_slot,
                                b_count,
                                qsa_pos_dev,
                                eff_pos_base,
                                self.host_pos,
                                is_prefill_tail,
                                q_norm_w,
                                k_norm_w,
                                idx_q_norm_w,
                                idx_k_norm_w,
                                k_cache_fp16,
                                v_cache_fp16,
                                k_scales_f16.as_ref(),
                                v_scales_f16.as_ref(),
                                idx_raw_k_cache,
                                idx_block_k_cache,
                            )?;
                        } else {
                            let (mut qp, mut qnw, mut knw, mut iqnw, mut invf, mut pos_p) = (
                                qsa_proj_ptr,
                                q_norm_w.ptr,
                                k_norm_w.ptr,
                                idx_q_norm_w.ptr,
                                self.inv_freq32.ptr,
                                self.d_pos.ptr,
                            );
                            let (mut qrot, mut qgate, mut kc, mut vc, mut iq, mut irk) = (
                                bb.d_b_q_rot.ptr,
                                bb.d_b_q_gate.ptr,
                                k_cache_fp16.ptr,
                                v_cache_fp16.ptr,
                                bb.d_b_idx_q.ptr,
                                idx_raw_k_cache.ptr,
                            );
                            let mut p_prep = kargs![
                                qp, qnw, knw, iqnw, invf, pos_p, qrot, qgate, kc, vc, iq, irk
                            ];
                            self.launch_kern(
                                stream,
                                self.fns.qsa_prep_batch,
                                (31, b_u32),
                                256,
                                &mut p_prep,
                                "q38_qsa_prep_batch",
                            )?;

                            let (mut iknw, mut ibk) = (idx_k_norm_w.ptr, idx_block_k_cache.ptr);
                            let mut p_blk = kargs![irk, iknw, invf, pos_p, ibk];
                            self.launch_kern(
                                stream,
                                self.fns.qsa_build_blocks_batch,
                                (b_u32, 1),
                                128,
                                &mut p_blk,
                                "q38_qsa_build_blocks_batch",
                            )?;

                            let max_seq_in_chunk = self.host_pos + b_count;
                            let max_blocks = (max_seq_in_chunk / 4) as u32;
                            let mut mstride = bb.mask_stride as i32;
                            let (mut sc_b, mut mask_b) =
                                (bb.d_b_qsa_scores.ptr, bb.d_b_qsa_mask.ptr);
                            if max_blocks > 512 {
                                let grid_sb = max_blocks.div_ceil(8);
                                let mut p_sc = kargs![iq, ibk, pos_p, mstride, sc_b];
                                let mut p_sel = kargs![sc_b, pos_p, mstride, mask_b];
                                self.launch_kern(
                                    stream,
                                    self.fns.qsa_score_blocks_batch,
                                    (grid_sb, b_u32),
                                    256,
                                    &mut p_sc,
                                    "q38_qsa_score_blocks_batch",
                                )?;
                                self.launch_kern(
                                    stream,
                                    self.fns.qsa_select_top512_batch,
                                    (1, b_u32),
                                    256,
                                    &mut p_sel,
                                    "q38_qsa_select_top512_batch",
                                )?;
                            }

                            let mut aout = bb.qsa_out_ptr();
                            let mut p_attn =
                                kargs![qrot, qgate, kc, vc, mask_b, pos_p, mstride, aout];
                            let (attn_fn, attn_name) =
                                if crate::generated_low_ir::q38_qsa_prefetch_u4_1347_ir(
                                    self.hot_env.qsa_prefetch_u4,
                                    self.fns.qsa_attn_batch_u4.is_some(),
                                ) {
                                    (self.fns.qsa_attn_batch_u4.unwrap(), "q38_qsa_attn_batch_u4")
                                } else {
                                    (self.fns.qsa_attn_batch, "q38_qsa_attn_batch")
                                };
                            self.launch_kern(
                                stream,
                                attn_fn,
                                (24, b_u32),
                                256,
                                &mut p_attn,
                                attn_name,
                            )?;
                        }
                        self.launch_dense_projection(
                            stream,
                            o_proj,
                            bb.qsa_out_ptr(),
                            bb.branch_out_ptr(b_count),
                            b_count,
                        )?;
                        if let Some(l) = active_lora.and_then(|al| al.qsa_o.as_ref()) {
                            self.launch_loop_lora_add(
                                stream,
                                l,
                                bb.qsa_out_ptr(),
                                6_144,
                                bb.branch_out_ptr(b_count),
                                Q38_D as i32,
                                0,
                                b_count,
                                0,
                                0,
                                0,
                            )?;
                        }
                    }
                }
            }

            // Issue `#1348` (`#1262` cross-model rollout): on non-final `prefill_tokens` chunks
            // (`NoLogitsEarlyStop`) when DMTP taps and loop adapter are inactive, break right after
            // L47 QSA attention/KV write (0-ULP exact, skips L47 512-expert MoE + shared MLP + HC).
            if self.hot_env.prefill_early_stop
                && crate::generated_low_ir::q38_prefill_skip_final_mlp_1348_ir(
                    l_idx as u64,
                    early_stop_final_mlp,
                    self.dmtp_taps.as_ref().is_some_and(|h| h.enabled),
                    loop_on,
                )
            {
                break;
            }

            let mlp_packed =
                self.launch_hc_post_batch(stream, bb, b_count, Some(layer.mlp_hc.hc_norm.ptr))?;
            self.launch_hc_pre_batch(
                stream,
                &layer.mlp_hc,
                bb,
                b_count,
                false,
                mlp_packed,
                self.flist_fns.is_some() || active_lora.is_some(),
                !Self::use_mxfp8_dense_prefill() || self.flist_fns.is_none(),
            )?;

            let (mut rw, mut mx, mut rlog, mut sids, mut swts) = (
                layer.router_bf16.ptr,
                bb.mixed_ptr(b_count),
                bb.router_logits_ptr(),
                bb.d_b_sel_ids10.ptr,
                bb.d_b_sel_wts11.ptr,
            );
            if bb.alias_wide && b_count >= prefill::WEIGHT_TILE_MIN_ROWS {
                let xp = if bb.has_packed_mixed() {
                    bb.packed_mixed_ptr(b_count)
                } else {
                    self.pack_prefill_input(stream, bb, mx, b_count * Q38_D, 0, 0)?
                };
                self.project_packed(
                    stream,
                    bb,
                    (rw, 0, 0),
                    xp,
                    rlog,
                    (Q38_EXP, Q38_D, b_count),
                    false,
                )?;
            } else if let Some(tc) = self.fns.prefill_router.filter(|_| bb.alias_wide) {
                let mut args = kargs![rw, mx, rlog, bc];
                self.launch_kern(
                    stream,
                    tc,
                    (8, b_u32.div_ceil(32)),
                    128,
                    &mut args,
                    "q38_prefill_router_tc",
                )?;
            } else if b_count == 1 {
                let mut p_rt = kargs![rw, mx, rlog];
                self.launch_kern(
                    stream,
                    self.fns.bf16_router_512,
                    (64, 1),
                    256,
                    &mut p_rt,
                    "q38_bf16_router_512",
                )?;
            } else if let Some(f_b9) = self
                .fns
                .bf16_router_512_b9
                .filter(|_| (2..=9).contains(&b_count) && self.hot_env.router_b9)
            {
                let mut p_rt = kargs![rw, mx, rlog, bc];
                self.launch_kern(
                    stream,
                    f_b9,
                    (64, b_u32.div_ceil(9)),
                    256,
                    &mut p_rt,
                    "q38_bf16_router_512_b9",
                )?;
            } else if let Some(f_regx) = self
                .fns
                .bf16_router_512_regx
                .filter(|_| b_u32 >= 4 && self.hot_env.router_regx)
            {
                let mut p_rt = kargs![rw, mx, rlog, bc];
                self.launch_kern(
                    stream,
                    f_regx,
                    (4, b_u32),
                    256,
                    &mut p_rt,
                    "q38_bf16_router_512_regx",
                )?;
            } else {
                let mut p_rt = kargs![rw, mx, rlog, bc];
                self.launch_kern(
                    stream,
                    self.fns.bf16_router_512_b4,
                    (64, b_u32.div_ceil(4)),
                    256,
                    &mut p_rt,
                    "q38_bf16_router_512_b4",
                )?;
            }
            if let Some(loras) = active_lora {
                self.launch_loop_lora_add(
                    stream,
                    &loras.mlp_gate,
                    mx,
                    Q38_D as i32,
                    rlog,
                    Q38_EXP as i32,
                    0,
                    b_count,
                    0,
                    0,
                    0,
                )?;
            }
            let mut p_tk = kargs![rlog, sids, swts];
            self.launch_kern(
                stream,
                self.fns.softmax_topk10_batch,
                (1, b_u32),
                256,
                &mut p_tk,
                "q38_softmax_topk10_batch",
            )?;

            if let SwitchMlpTier::FlistVram { w13, w2 } = &layer.switch_mlp {
                self.run_flist_moe_batch_mode(
                    stream,
                    bb,
                    layer,
                    w13,
                    w2,
                    mx,
                    sids,
                    swts,
                    bb.branch_out_ptr(b_count),
                    b_count,
                    active_lora,
                    false,
                )?;
            } else {
                let (
                    [mut gw_p, mut glo_p, mut ghi_p, mut uw_p, mut ulo_p, mut uhi_p, mut dw_p, mut dlo_p, mut dhi_p],
                    z24_bases,
                ) = layer
                    .switch_mlp
                    .z24_parts()
                    .ok_or("batched MoE requires Z24 Vram/Mixed/HostPinned tiers")?;
                let mut up_bases = z24_bases.up_packed_m1;
                let mut dn_bases = z24_bases.down_packed_m1;
                let (mut sh_gu_w, mut sh_gu_sc, mut sh_gu_bi) = layer.sh_gu_gate.planes();
                let (mut sh_dw, mut sh_dsc, mut sh_dbi) = layer.sh_down.planes();
                let (mut act11, mut mout) = (bb.moe_act11_ptr(), bb.branch_out_ptr(b_count));

                if is_small_verify {
                    if let Some(gk) = self.fns.gdn_wy.as_ref().filter(|_| b_count >= 2) {
                        let (mut eoff, mut epairs, mut eact, mut dpart) = (
                            bb.d_b_exp_offsets.ptr,
                            bb.d_b_exp_pairs.ptr,
                            bb.active_experts_ptr(),
                            bb.d_b_down_part.ptr,
                        );
                        let grid_act_y = 10 * b_u32 + 1;
                        let mut p_plan = kargs![sids, bc, eoff, epairs, eact];
                        self.launch_kern(
                            stream,
                            gk.moe_build_active_b8,
                            (1, 1),
                            512,
                            &mut p_plan,
                            "q38_moe_build_active_b8",
                        )?;

                        let mut p_up = kargs![
                            gw_p, glo_p, ghi_p, uw_p, ulo_p, uhi_p, up_bases, sh_gu_w, sh_gu_sc,
                            sh_gu_bi, mx, eoff, epairs, eact, bc, swts, act11
                        ];
                        let up81_smem = (b_count.min(4) * 80 * 9 * 16) as u32;
                        self.launch_kern_smem(
                            stream,
                            gk.moe_verify_up81,
                            (80, grid_act_y),
                            512,
                            up81_smem,
                            &mut p_up,
                            "q38_moe_verify_grouped_z24_up81",
                        )?;

                        let mut p_dn = kargs![
                            dw_p, dlo_p, dhi_p, dn_bases, sh_dw, sh_dsc, sh_dbi, act11, eoff,
                            epairs, eact, swts, bc, dpart
                        ];
                        let down81_smem = (b_count.min(8) * 20 * 9 * 16) as u32;
                        self.launch_kern_smem(
                            stream,
                            gk.moe_verify_down81,
                            (40, grid_act_y),
                            256,
                            down81_smem,
                            &mut p_dn,
                            "q38_moe_verify_grouped_z24_down81",
                        )?;

                        let mut p_cmb = kargs![dpart, mout];
                        self.launch_kern(
                            stream,
                            self.fns.moe_combine11_batch,
                            (10, b_u32),
                            256,
                            &mut p_cmb,
                            "q38_moe_combine11_batch",
                        )?;
                    } else {
                        let mut p_up = kargs![
                            gw_p, glo_p, ghi_p, uw_p, ulo_p, uhi_p, up_bases, sh_gu_w, sh_gu_sc,
                            sh_gu_bi, mx, sids, swts, act11
                        ];
                        self.launch_kern(
                            stream,
                            self.fns.moe_up_swiglu11_z24_bn,
                            (160, 11 * b_u32),
                            256,
                            &mut p_up,
                            "q38_moe_up_swiglu11_z24_bn",
                        )?;

                        let mut p_dn = kargs![
                            dw_p, dlo_p, dhi_p, dn_bases, sh_dw, sh_dsc, sh_dbi, act11, sids, swts,
                            mout
                        ];
                        self.launch_kern(
                            stream,
                            self.fns.moe_down_combine11_z24_bn,
                            (80, b_u32),
                            256,
                            &mut p_dn,
                            "q38_moe_down_combine11_z24_bn",
                        )?;
                    }
                } else {
                    let (mut eoff, mut epairs) = (bb.d_b_exp_offsets.ptr, bb.d_b_exp_pairs.ptr);
                    let mut p_plan = kargs![sids, bc, eoff, epairs];
                    self.launch_kern(
                        stream,
                        if bb.alias_wide || b_count > Q38_MAX_BATCH {
                            self.fns.wide_plan.unwrap()
                        } else {
                            self.fns.moe_build_plan_b64
                        },
                        (1, 1),
                        512,
                        &mut p_plan,
                        "q38_moe_build_plan_b64",
                    )?;

                    if let Some(gk) = self.fns.gdn_wy.as_ref().filter(|_| bb.alias_wide) {
                        let mut xp_mixed =
                            if b_count >= prefill::WEIGHT_TILE_MIN_ROWS && bb.has_packed_mixed() {
                                bb.packed_mixed_ptr(b_count)
                            } else {
                                self.pack_prefill_input_to(
                                    stream,
                                    mx,
                                    bb.packed_mixed_ptr(b_count),
                                    b_count * Q38_D,
                                    0,
                                    0,
                                )?
                            };

                        // 1. Dense shared expert (`sh_gu_gate` + SwiGLU/scalar + `sh_down` -> `mout`)
                        let mut sh_gu_out = bb.sh_gu_out_ptr(b_count);
                        if b_count >= prefill::I8_TILE_MIN_ROWS {
                            let x_sh_q = if Self::use_mxfp8_dense_prefill() {
                                self.quant_prefill_i8_to(
                                    stream,
                                    0,
                                    xp_mixed,
                                    b_count,
                                    Q38_D,
                                    (b_count + 3) & !3,
                                    bb.sh_act_fp16_ptr(),
                                )?
                            } else {
                                bb.mixed_i8_slice_ptrs(0)
                            };
                            self.project_packed_i8(
                                stream,
                                bb,
                                (sh_gu_w, sh_gu_sc, sh_gu_bi),
                                x_sh_q,
                                sh_gu_out,
                                (2 * Q38_MOE_FF + 1, Q38_D, b_count),
                            )?;
                        } else {
                            self.project_packed(
                                stream,
                                bb,
                                (sh_gu_w, sh_gu_sc, sh_gu_bi),
                                xp_mixed,
                                sh_gu_out,
                                (2 * Q38_MOE_FF + 1, Q38_D, b_count),
                                false,
                            )?;
                        }
                        let mut sh_act_fp16 = bb.sh_act_fp16_ptr();
                        let mut p_sh_sw = kargs![sh_gu_out, bc, sh_act_fp16, swts];
                        self.launch_kern(
                            stream,
                            gk.moe_sh_swiglu_pack,
                            ((b_u32 * 320).div_ceil(256), 1),
                            256,
                            &mut p_sh_sw,
                            "q38_moe_sh_swiglu_pack",
                        )?;
                        if b_count >= prefill::I8_TILE_MIN_ROWS {
                            let sh_i8_pair = self.quant_prefill_i8_to(
                                stream,
                                0,
                                sh_act_fp16,
                                b_count,
                                Q38_MOE_FF,
                                (b_count + 3) & !3,
                                bb.work_base_ptr(),
                            )?;
                            self.project_packed_i8(
                                stream,
                                bb,
                                (sh_dw, sh_dsc, sh_dbi),
                                sh_i8_pair,
                                mout,
                                (Q38_D, Q38_MOE_FF, b_count),
                            )?;
                        } else {
                            self.project_packed(
                                stream,
                                bb,
                                (sh_dw, sh_dsc, sh_dbi),
                                sh_act_fp16,
                                mout,
                                (Q38_D, Q38_MOE_FF, b_count),
                                false,
                            )?;
                        }

                        // 2. Routed experts:
                        //    - Spilled (`Mixed` / `HostPinned`, Track 2 #314): split into Resident `tile64` +
                        //      single-PCIe-read `R_spill = 64` `spilled` items + VRAM staging for `cnt > 64` cold experts!
                        //    - Resident (`Vram`): `INT8 x Z24` `tile96` (`b >= 1024`) or `tile64` (`b < 1024`).
                        if let Some((mut src_ptr_table, mut hot_lo, mut hot_hi)) =
                            layer.switch_mlp.spilled_info()
                        {
                            let hybrid_ran = if let Some(cold_host_ptrs) =
                                layer.switch_mlp.spilled_host_ptrs()
                            {
                                self.try_run_hybrid_spilled_moe_i8g32(
                                    stream,
                                    bb,
                                    gk,
                                    cold_host_ptrs,
                                    b_count,
                                    xp_mixed,
                                    eoff,
                                    epairs,
                                    swts,
                                    mout,
                                    src_ptr_table,
                                    up_bases,
                                    dn_bases,
                                )?
                            } else {
                                false
                            };
                            if !hybrid_ran {
                                let n_slices: i32 = self
                                    .hot_env
                                    .moe_down_slices
                                    .unwrap_or(if b_count >= 2048 { 4 } else { 2 });
                                let dpart_cols = Q38_D / (n_slices as usize);
                                let (mut stage_vram_base, mut max_stage) =
                                    bb.spilled_stage_region(b_count, dpart_cols);
                                let mut max_res_tiles = (512 + (10 * b_u32).div_ceil(64))
                                    .min(bb.wide_items_cap() as u32)
                                    as i32;
                                let mut max_spilled_items = bb.wide_spilled_items_cap() as i32;
                                let mut res_tiles_ptr = bb.wide_tiles_ptr();
                                let mut spilled_items_ptr = bb.wide_spilled_items_ptr();
                                let mut override_ptrs = bb.wide_override_ptrs_ptr();
                                let mut stage_list_ptr = bb.wide_stage_list_ptr();
                                let mut counts3_ptr = bb.wide_counts3_ptr();

                                let mut p_sp_plan = kargs![
                                    eoff,
                                    src_ptr_table,
                                    hot_lo,
                                    hot_hi,
                                    max_res_tiles,
                                    max_spilled_items,
                                    max_stage,
                                    stage_vram_base,
                                    override_ptrs,
                                    res_tiles_ptr,
                                    spilled_items_ptr,
                                    stage_list_ptr,
                                    counts3_ptr
                                ];
                                self.launch_kern(
                                    stream,
                                    gk.moe_build_spilled_plan_wide,
                                    (1, 1),
                                    512,
                                    &mut p_sp_plan,
                                    "q38_moe_build_spilled_plan_wide",
                                )?;

                                if max_stage > 0 {
                                    let mut p_stg = kargs![
                                        src_ptr_table,
                                        gw_p,
                                        glo_p,
                                        ghi_p,
                                        uw_p,
                                        ulo_p,
                                        uhi_p,
                                        dw_p,
                                        dlo_p,
                                        dhi_p,
                                        stage_list_ptr,
                                        counts3_ptr,
                                        stage_vram_base
                                    ];
                                    self.launch_kern(
                                        stream,
                                        gk.moe_stage_spilled_experts,
                                        (713, max_stage as u32),
                                        256,
                                        &mut p_stg,
                                        "q38_moe_stage_spilled_experts",
                                    )?;
                                }

                                let has_res_or_stage = hot_hi > hot_lo || max_stage > 0;
                                let mut act10_fp16 = bb.moe_act11_ptr();
                                let mut ovr_gate = override_ptrs;
                                let mut ovr_up = override_ptrs + (Q38_EXP * 8) as u64;
                                let mut ovr_down = override_ptrs + (2 * Q38_EXP * 8) as u64;
                                let mut zero_u64 = 0u64;

                                if has_res_or_stage {
                                    let mut p_up_res = kargs![
                                        ovr_gate,
                                        zero_u64,
                                        zero_u64,
                                        ovr_up,
                                        zero_u64,
                                        zero_u64,
                                        up_bases,
                                        xp_mixed,
                                        res_tiles_ptr,
                                        epairs,
                                        act10_fp16
                                    ];
                                    self.launch_kern(
                                        stream,
                                        gk.moe_prefill_up_tile64,
                                        (20, max_res_tiles as u32),
                                        128,
                                        &mut p_up_res,
                                        "q38_moe_prefill_tc_z24_up_tile64",
                                    )?;
                                }

                                let mut p_up_sp = kargs![
                                    gw_p,
                                    glo_p,
                                    ghi_p,
                                    uw_p,
                                    ulo_p,
                                    uhi_p,
                                    up_bases,
                                    xp_mixed,
                                    spilled_items_ptr,
                                    counts3_ptr,
                                    epairs,
                                    act10_fp16
                                ];
                                self.launch_kern(
                                    stream,
                                    gk.moe_prefill_up_spilled,
                                    (20, max_spilled_items as u32),
                                    128,
                                    &mut p_up_sp,
                                    "q38_moe_prefill_tc_z24_up_spilled",
                                )?;

                                let mut dpart10 = bb.down_part10_ptr(b_count);
                                let mut slice_stride = dpart_cols as i32;
                                let mut slice_cols4 = slice_stride / 4;
                                let blk32_per_slice = slice_stride / 32;
                                for sl in 0..n_slices {
                                    let mut col_blk_off = sl * blk32_per_slice;
                                    let mut col4_off = sl * slice_cols4;
                                    if has_res_or_stage {
                                        let mut p_dn_res = kargs![
                                            ovr_down,
                                            zero_u64,
                                            zero_u64,
                                            dn_bases,
                                            act10_fp16,
                                            res_tiles_ptr,
                                            epairs,
                                            swts,
                                            col_blk_off,
                                            slice_stride,
                                            dpart10
                                        ];
                                        self.launch_kern(
                                            stream,
                                            gk.moe_prefill_down_tile64,
                                            (blk32_per_slice as u32, max_res_tiles as u32),
                                            128,
                                            &mut p_dn_res,
                                            "q38_moe_prefill_tc_z24_down_tile64",
                                        )?;
                                    }

                                    let mut p_dn_sp = kargs![
                                        dw_p,
                                        dlo_p,
                                        dhi_p,
                                        dn_bases,
                                        act10_fp16,
                                        spilled_items_ptr,
                                        counts3_ptr,
                                        epairs,
                                        swts,
                                        col_blk_off,
                                        slice_stride,
                                        dpart10
                                    ];
                                    self.launch_kern(
                                        stream,
                                        gk.moe_prefill_down_spilled,
                                        (blk32_per_slice as u32, max_spilled_items as u32),
                                        128,
                                        &mut p_dn_sp,
                                        "q38_moe_prefill_tc_z24_down_spilled",
                                    )?;

                                    let mut p_cmb =
                                        kargs![dpart10, swts, mout, col4_off, slice_cols4];
                                    self.launch_kern(
                                        stream,
                                        gk.moe_combine10_sh,
                                        ((slice_cols4 as u32).div_ceil(256), b_u32),
                                        256,
                                        &mut p_cmb,
                                        "q38_moe_combine10_sh_batch",
                                    )?;
                                }
                            }
                        } else {
                            let moe_i8_min_rows = self.hot_env.moe_i8_min_rows;
                            let use_i8_tile96 = b_count >= moe_i8_min_rows
                                && b_count >= prefill::I8_TILE_MIN_ROWS
                                && !self.hot_env.no_moe_i8;
                            let mut tile_tokens: i32 = if use_i8_tile96 { 112 } else { 64 };
                            let mut tiles_ptr = bb.wide_tiles_ptr();
                            let mut max_tiles =
                                (512 + (10 * b_u32).div_ceil(tile_tokens as u32)) as i32;
                            let mut p_tiles = kargs![eoff, tile_tokens, max_tiles, tiles_ptr];
                            self.launch_kern(
                                stream,
                                gk.moe_build_tiles_wide,
                                (1, 1),
                                512,
                                &mut p_tiles,
                                "q38_moe_build_tiles_wide",
                            )?;

                            if use_i8_tile96 {
                                let (mut x_i8, mut x_sc, mut x_sc_st) = bb.mixed_i8_slice_ptrs(0);
                                let (mut act10_i8, mut act10_sc, mut dpart10) =
                                    bb.moe_routed_i8_ptrs();
                                let mut p_up = kargs![
                                    gw_p, glo_p, ghi_p, uw_p, ulo_p, uhi_p, up_bases, x_i8, x_sc,
                                    x_sc_st, tiles_ptr, epairs, act10_i8, act10_sc
                                ];
                                self.launch_kern_smem(
                                    stream,
                                    gk.moe_prefill_i8_up_tile96,
                                    (5, max_tiles as u32),
                                    512,
                                    50_944,
                                    &mut p_up,
                                    "q38_moe_prefill_i8_z24_up_tile96",
                                )?;

                                // Quarter (`640` cols = `50 MiB` FP16 inside `96 MiB` L2 at `b=4096`) or half (`1,280` cols) slices
                                let n_slices: i32 = self
                                    .hot_env
                                    .moe_down_slices
                                    .unwrap_or(if b_count >= 2048 { 4 } else { 2 });
                                let mut slice_stride = (Q38_D as i32) / n_slices;
                                let mut slice_cols4 = slice_stride / 4;
                                let blk128_per_slice = slice_stride / 128;
                                for sl in 0..n_slices {
                                    let mut col_blk128_off = sl * blk128_per_slice;
                                    let mut col4_off = sl * slice_cols4;
                                    let mut p_dn = kargs![
                                        dw_p,
                                        dlo_p,
                                        dhi_p,
                                        dn_bases,
                                        act10_i8,
                                        act10_sc,
                                        tiles_ptr,
                                        epairs,
                                        swts,
                                        col_blk128_off,
                                        slice_stride,
                                        dpart10
                                    ];
                                    self.launch_kern(
                                        stream,
                                        gk.moe_prefill_i8_down_tile96,
                                        (blk128_per_slice as u32, max_tiles as u32),
                                        512,
                                        &mut p_dn,
                                        "q38_moe_prefill_i8_z24_down_tile96",
                                    )?;

                                    let mut p_cmb =
                                        kargs![dpart10, swts, mout, col4_off, slice_cols4];
                                    self.launch_kern(
                                        stream,
                                        gk.moe_combine10_sh,
                                        ((slice_cols4 as u32).div_ceil(256), b_u32),
                                        256,
                                        &mut p_cmb,
                                        "q38_moe_combine10_sh_batch",
                                    )?;
                                }
                            } else {
                                let mut act10_fp16 = bb.moe_act11_ptr();
                                let mut p_up = kargs![
                                    gw_p, glo_p, ghi_p, uw_p, ulo_p, uhi_p, up_bases, xp_mixed,
                                    tiles_ptr, epairs, act10_fp16
                                ];
                                self.launch_kern(
                                    stream,
                                    gk.moe_prefill_up_tile64,
                                    (20, max_tiles as u32),
                                    128,
                                    &mut p_up,
                                    "q38_moe_prefill_tc_z24_up_tile64",
                                )?;

                                let mut dpart10 = bb.down_part10_ptr(b_count);
                                let mut half_stride = (Q38_D / 2) as i32;
                                let mut half_cols4 = (Q38_D / 8) as i32;
                                for half in 0..2i32 {
                                    let mut col_blk_off = half * 40;
                                    let mut col4_off = half * half_cols4;
                                    let mut p_dn = kargs![
                                        dw_p,
                                        dlo_p,
                                        dhi_p,
                                        dn_bases,
                                        act10_fp16,
                                        tiles_ptr,
                                        epairs,
                                        swts,
                                        col_blk_off,
                                        half_stride,
                                        dpart10
                                    ];
                                    self.launch_kern(
                                        stream,
                                        gk.moe_prefill_down_tile64,
                                        (40, max_tiles as u32),
                                        128,
                                        &mut p_dn,
                                        "q38_moe_prefill_tc_z24_down_tile64",
                                    )?;

                                    let mut p_cmb =
                                        kargs![dpart10, swts, mout, col4_off, half_cols4];
                                    self.launch_kern(
                                        stream,
                                        gk.moe_combine10_sh,
                                        (2, b_u32),
                                        256,
                                        &mut p_cmb,
                                        "q38_moe_combine10_sh_batch",
                                    )?;
                                }
                            }
                        }
                    } else {
                        let mut dpart = bb.d_b_down_part.ptr;
                        let mut up_input =
                            self.prefill_moe_input(stream, bb, mx, b_count, Q38_D)?;
                        if let (Some(build_items), Some(tc_up), Some(tc_dn)) = (
                            self.fns.wide_items,
                            self.fns.prefill_up_items,
                            self.fns.prefill_down_items,
                        ) {
                            if bb.alias_wide {
                                let r_tc = if b_count * 10 >= 512 * 32 { 32 } else { 16 };
                                let mut items_ptr = bb.wide_tiles_ptr();
                                let mut item_cnt_ptr = bb.wide_counts3_ptr();
                                let mut max_items =
                                    (512 + (10 * b_count).div_ceil(r_tc) + b_count.div_ceil(r_tc))
                                        .min(bb.wide_items_cap())
                                        as i32;
                                let mut p_it = kargs![eoff, bc, max_items, items_ptr, item_cnt_ptr];
                                self.launch_kern(
                                    stream,
                                    build_items,
                                    (1, 1),
                                    512,
                                    &mut p_it,
                                    "q38_moe_build_items_wide",
                                )?;
                                let mut p_up_it = kargs![
                                    gw_p,
                                    glo_p,
                                    ghi_p,
                                    uw_p,
                                    ulo_p,
                                    uhi_p,
                                    up_bases,
                                    sh_gu_w,
                                    sh_gu_sc,
                                    sh_gu_bi,
                                    up_input,
                                    items_ptr,
                                    item_cnt_ptr,
                                    epairs,
                                    swts,
                                    act11
                                ];
                                self.launch_kern(
                                    stream,
                                    tc_up,
                                    (20, max_items as u32),
                                    128,
                                    &mut p_up_it,
                                    "q38_moe_prefill_tc_z24_up_items",
                                )?;
                                let mut down_input = self.prefill_moe_input(
                                    stream,
                                    bb,
                                    act11,
                                    b_count,
                                    (Q38_TOP_K + 1) * Q38_MOE_FF,
                                )?;
                                let mut p_dn_it = kargs![
                                    dw_p,
                                    dlo_p,
                                    dhi_p,
                                    dn_bases,
                                    sh_dw,
                                    sh_dsc,
                                    sh_dbi,
                                    down_input,
                                    items_ptr,
                                    item_cnt_ptr,
                                    epairs,
                                    swts,
                                    dpart
                                ];
                                self.launch_kern(
                                    stream,
                                    tc_dn,
                                    (80, max_items as u32),
                                    128,
                                    &mut p_dn_it,
                                    "q38_moe_prefill_tc_z24_down_items",
                                )?;
                            } else {
                                let mut p_up = kargs![
                                    gw_p, glo_p, ghi_p, uw_p, ulo_p, uhi_p, up_bases, sh_gu_w,
                                    sh_gu_sc, sh_gu_bi, up_input, eoff, epairs, bc, swts, act11
                                ];
                                self.launch_kern(
                                    stream,
                                    self.fns.moe_up_grouped_z24,
                                    (80, 513),
                                    512,
                                    &mut p_up,
                                    "q38_moe_up_grouped_z24",
                                )?;
                                let mut down_input = self.prefill_moe_input(
                                    stream,
                                    bb,
                                    act11,
                                    b_count,
                                    (Q38_TOP_K + 1) * Q38_MOE_FF,
                                )?;
                                let mut p_dn = kargs![
                                    dw_p, dlo_p, dhi_p, dn_bases, sh_dw, sh_dsc, sh_dbi,
                                    down_input, eoff, epairs, swts, bc, dpart
                                ];
                                self.launch_kern(
                                    stream,
                                    self.fns.moe_down_grouped_z24,
                                    (40, 513),
                                    256,
                                    &mut p_dn,
                                    "q38_moe_down_grouped_z24",
                                )?;
                            }
                        } else {
                            let mut p_up = kargs![
                                gw_p, glo_p, ghi_p, uw_p, ulo_p, uhi_p, up_bases, sh_gu_w,
                                sh_gu_sc, sh_gu_bi, up_input, eoff, epairs, bc, swts, act11
                            ];
                            if let Some(tc) = self.fns.prefill_up.filter(|_| bb.alias_wide) {
                                self.launch_kern(
                                    stream,
                                    tc,
                                    (20, 512 + b_u32.div_ceil(16)),
                                    128,
                                    &mut p_up,
                                    "q38_moe_prefill_tc_z24_up",
                                )?;
                            } else {
                                self.launch_kern(
                                    stream,
                                    self.fns.moe_up_grouped_z24,
                                    (80, 513),
                                    512,
                                    &mut p_up,
                                    "q38_moe_up_grouped_z24",
                                )?;
                            }

                            let mut down_input = self.prefill_moe_input(
                                stream,
                                bb,
                                act11,
                                b_count,
                                (Q38_TOP_K + 1) * Q38_MOE_FF,
                            )?;
                            let mut p_dn = kargs![
                                dw_p, dlo_p, dhi_p, dn_bases, sh_dw, sh_dsc, sh_dbi, down_input,
                                eoff, epairs, swts, bc, dpart
                            ];
                            if let Some(tc) = self.fns.prefill_down.filter(|_| bb.alias_wide) {
                                self.launch_kern(
                                    stream,
                                    tc,
                                    (80, 512 + b_u32.div_ceil(16)),
                                    128,
                                    &mut p_dn,
                                    "q38_moe_prefill_tc_z24_down",
                                )?;
                            } else {
                                self.launch_kern(
                                    stream,
                                    self.fns.moe_down_grouped_z24,
                                    (40, 513),
                                    256,
                                    &mut p_dn,
                                    "q38_moe_down_grouped_z24",
                                )?;
                            }
                        }

                        let mut p_cmb = kargs![dpart, mout];
                        self.launch_kern(
                            stream,
                            self.fns.moe_combine11_batch,
                            (10, b_u32),
                            256,
                            &mut p_cmb,
                            "q38_moe_combine11_batch",
                        )?;
                    }
                }
            }

            let next_attn_gamma = schedule
                .get(sched_pos + 1)
                .filter(|ns| {
                    !(loop_on
                        && (ns.step_idx == crate::loop_adapter::q38::Q38_LOOP_CORE_START
                            || ns.step_idx == crate::loop_adapter::q38::Q38_LOOP_CORE_END
                            || ns.is_core_pass1))
                })
                .and_then(|ns| self.layers.get(ns.physical_layer))
                .filter(|nl| nl.ple.is_none())
                .map(|nl| nl.attn_hc.hc_norm.ptr);
            hc_prepacked = self.launch_hc_post_batch(stream, bb, b_count, next_attn_gamma)?;
            if !step.is_core_pass1 {
                if let Some(ref hook) = self.dmtp_taps {
                    let skip = hook.prefill_skip;
                    let take = hook.prefill_take.unwrap_or(b_count);
                    if hook.enabled && take > 0 && skip + take <= b_count && take <= hook.cap_rows {
                        if let Some(tap_slot) = super::dmtp_drafter::Q38_DMTP_TAP_LAYERS
                            .iter()
                            .position(|&tl| tl == l_idx)
                        {
                            let row_hc_bytes = (4 * Q38_D * 4) as u64;
                            let mut hc4 = bb.d_b_hc.ptr + (skip as u64) * row_hc_bytes;
                            let mut dst = hook.d_taps.ptr;
                            let mut ts = tap_slot as i32;
                            let mut rows = take as i32;
                            let mut p_tap = kargs![hc4, dst, ts, rows];
                            self.launch_kern(
                                stream,
                                hook.fn_tap,
                                (10, take as u32),
                                256,
                                &mut p_tap,
                                "q38_dmtp_tap_hc4_mean",
                            )?;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
