//! `NemoChonkGpuEngine` single-token stream recording and resident/offloaded decode.

use super::*;

impl NemoChonkGpuEngine {
    /// Issue `#1404`: Toggle chunk-parallel 0-ULP Exact Top-2048 Pass 2 (`seq_len > 16384`, `B <= 8`).
    pub fn set_dsa_par_topk_enabled(&mut self, enabled: bool) {
        self.dsa_par_topk_enabled = enabled;
    }

    /// Issue `#1404`: Unified Pass-2 Top-2048 dispatch routing long contexts (`seq_len > 16384`, `B <= 8`)
    /// through DSMEM-free, CUDA-Graph-safe chunk-parallel (`chunk=4096`) exact selection, and shorter
    /// contexts directly through single-CTA `nc_dsa_topk2048_select_batch`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn launch_dsa_topk2048_dispatch_raw(
        &self,
        scores_ptr: CUdeviceptr,
        hist_ptr: CUdeviceptr,
        topk_ptr: CUdeviceptr,
        pos0: usize,
        b: usize,
        score_stride: usize,
        stream: CUstream,
    ) -> Result<(), String> {
        let max_seq_len = pos0.saturating_add(b);
        if nc_dsa_par_topk_eligible_1404_ir(
            self.dsa_par_topk_enabled,
            max_seq_len as u64,
            b as u64,
            score_stride as u64,
        ) {
            let n_chunks = nc_dsa_par_topk_n_chunks_1404_ir(max_seq_len as u64) as u32;
            let thresh_ptr = self.idx_par_topk_scratch.ptr;
            let counts_ptr = thresh_ptr + NC_DSA_PAR_TOPK_THRESH_BYTES_1404_SSOT as u64;
            {
                let mut p_h = hist_ptr;
                let mut p_th = thresh_ptr;
                let mut pb = b as i32;
                let mut args: [*mut c_void; 3] = [
                    (&mut p_h as *mut CUdeviceptr).cast(),
                    (&mut p_th as *mut CUdeviceptr).cast(),
                    (&mut pb as *mut i32).cast(),
                ];
                self.launch(
                    self.fns.dsa_topk2048_find_thresh_batch,
                    (b as u32, 1, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )?;
            }
            {
                let mut p_sc = scores_ptr;
                let mut p_th = thresh_ptr;
                let mut p_cc = counts_ptr;
                let mut p_p0 = pos0 as i32;
                let mut pb = b as i32;
                let mut pstr = score_stride as i32;
                let mut args: [*mut c_void; 6] = [
                    (&mut p_sc as *mut CUdeviceptr).cast(),
                    (&mut p_th as *mut CUdeviceptr).cast(),
                    (&mut p_cc as *mut CUdeviceptr).cast(),
                    (&mut p_p0 as *mut i32).cast(),
                    (&mut pb as *mut i32).cast(),
                    (&mut pstr as *mut i32).cast(),
                ];
                self.launch(
                    self.fns.dsa_topk2048_par_count_batch,
                    (n_chunks, b as u32, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )?;
            }
            {
                let mut p_sc = scores_ptr;
                let mut p_th = thresh_ptr;
                let mut p_cc = counts_ptr;
                let mut p_tk = topk_ptr;
                let mut p_p0 = pos0 as i32;
                let mut pb = b as i32;
                let mut pstr = score_stride as i32;
                let mut args: [*mut c_void; 7] = [
                    (&mut p_sc as *mut CUdeviceptr).cast(),
                    (&mut p_th as *mut CUdeviceptr).cast(),
                    (&mut p_cc as *mut CUdeviceptr).cast(),
                    (&mut p_tk as *mut CUdeviceptr).cast(),
                    (&mut p_p0 as *mut i32).cast(),
                    (&mut pb as *mut i32).cast(),
                    (&mut pstr as *mut i32).cast(),
                ];
                return self.launch(
                    self.fns.dsa_topk2048_par_scatter_batch,
                    (n_chunks, b as u32, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                );
            }
        }
        let mut p_sc = scores_ptr;
        let mut p_h = hist_ptr;
        let mut p_tk = topk_ptr;
        let mut p_p0 = pos0 as i32;
        let mut pb = b as i32;
        let mut pstr = score_stride as i32;
        let mut args: [*mut c_void; 6] = [
            (&mut p_sc as *mut CUdeviceptr).cast(),
            (&mut p_h as *mut CUdeviceptr).cast(),
            (&mut p_tk as *mut CUdeviceptr).cast(),
            (&mut p_p0 as *mut i32).cast(),
            (&mut pb as *mut i32).cast(),
            (&mut pstr as *mut i32).cast(),
        ];
        self.launch(
            self.fns.dsa_topk2048_select_batch,
            (b as u32, 1, 1),
            (256, 1, 1),
            &mut args,
            stream,
        )
    }

    /// Issue `#1364` / `#1404`: Batched Pass-2 deterministic Top-2048 launch across all `B` verify rows.
    pub(crate) unsafe fn launch_dsa_indexer_pass2_batch_raw(
        &self,
        sc: &NcMacroPrefillScratch,
        pos0: usize,
        b: usize,
        stream: CUstream,
    ) -> Result<(), String> {
        self.launch_dsa_topk2048_dispatch_raw(
            sc.idx_scores_sub.ptr,
            sc.idx_hist_sub.ptr,
            sc.idx_topk_sub.ptr,
            pos0,
            b,
            sc.max_ctx_alloc,
            stream,
        )
    }

    /// Issue `#1292` / `#1346` / `#1404`: Per-row Pass 2 deterministic Top-2048 selection into `dst_topk`.
    pub(crate) unsafe fn launch_dsa_indexer_pass2_row_to_raw(
        &self,
        sc: &NcMacroPrefillScratch,
        pos_row: usize,
        row_idx: usize,
        dst_topk: CUdeviceptr,
        stream: CUstream,
    ) -> Result<(CUdeviceptr, i32), String> {
        let p_sc = sc.idx_scores_sub.ptr + (row_idx * sc.max_ctx_alloc * 4) as u64;
        let p_h = sc.idx_hist_sub.ptr + (row_idx * NC_VERIFY_IDX_HIST_BINS_1292_SSOT * 4) as u64;
        self.launch_dsa_topk2048_dispatch_raw(
            p_sc,
            p_h,
            dst_topk,
            pos_row,
            1,
            sc.max_ctx_alloc,
            stream,
        )?;
        Ok((dst_topk, NC_DSA_TOPK as i32))
    }

    /// Issue `#1292`: Per-row Pass 2 Top-2048 selection into `self.idx_topk_dev`.
    pub(crate) unsafe fn launch_dsa_indexer_pass2_row_raw(
        &self,
        sc: &NcMacroPrefillScratch,
        pos_row: usize,
        row_idx: usize,
        stream: CUstream,
    ) -> Result<(CUdeviceptr, i32), String> {
        self.launch_dsa_indexer_pass2_row_to_raw(
            sc,
            pos_row,
            row_idx,
            self.idx_topk_dev.ptr,
            stream,
        )
    }

    /// Issue `#1346` / `#1339`: Batched B-row Split-KV INT8 MQA (`u4`) + merge (`0 B` extra VRAM).
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn launch_dsa_mqa_decode_batch_raw(
        &self,
        kv: &NcDsaKvLayer,
        qkv_ptr: CUdeviceptr,
        topk_sub_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        split_o_ptr: CUdeviceptr,
        split_ml_ptr: CUdeviceptr,
        n_attend: i32,
        n_splits: i32,
        b: usize,
        stream: CUstream,
    ) -> Result<(), String> {
        let mut p_q = qkv_ptr;
        let mut p_kc = kv.k_cache.ptr;
        let mut p_ks = kv.k_scale.as_ref().unwrap().ptr;
        let mut p_vc = kv.v_cache.ptr;
        let mut p_vs = kv.v_scale.as_ref().unwrap().ptr;
        let mut p_tk = topk_sub_ptr;
        let mut p_so = split_o_ptr;
        let mut p_sml = split_ml_ptr;
        let mut p_na = n_attend;
        let mut p_ns = n_splits;
        let mut p_b = b as i32;
        let mut args: [*mut c_void; 11] = [
            (&mut p_q as *mut CUdeviceptr).cast(),
            (&mut p_kc as *mut CUdeviceptr).cast(),
            (&mut p_ks as *mut CUdeviceptr).cast(),
            (&mut p_vc as *mut CUdeviceptr).cast(),
            (&mut p_vs as *mut CUdeviceptr).cast(),
            (&mut p_tk as *mut CUdeviceptr).cast(),
            (&mut p_so as *mut CUdeviceptr).cast(),
            (&mut p_sml as *mut CUdeviceptr).cast(),
            (&mut p_na as *mut i32).cast(),
            (&mut p_ns as *mut i32).cast(),
            (&mut p_b as *mut i32).cast(),
        ];
        self.launch(
            self.fns.dsa_mqa_decode_split_int8_u4_batch,
            (NC_DSA_HEADS as u32, n_splits as u32, b as u32),
            (256, 1, 1),
            &mut args,
            stream,
        )?;
        let mut p_so2 = split_o_ptr;
        let mut p_sml2 = split_ml_ptr;
        let mut p_o2 = out_ptr;
        let mut p_ns2 = n_splits;
        let mut p_b2 = b as i32;
        let mut margs: [*mut c_void; 5] = [
            (&mut p_so2 as *mut CUdeviceptr).cast(),
            (&mut p_sml2 as *mut CUdeviceptr).cast(),
            (&mut p_o2 as *mut CUdeviceptr).cast(),
            (&mut p_ns2 as *mut i32).cast(),
            (&mut p_b2 as *mut i32).cast(),
        ];
        self.launch(
            self.fns.dsa_mqa_split_merge_batch,
            (NC_DSA_HEADS as u32, 1, b as u32),
            (256, 1, 1),
            &mut margs,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn launch_dsa_mqa_decode_raw(
        &self,
        kv: &NcDsaKvLayer,
        q_ptr: CUdeviceptr,
        topk_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        d_pos_ptr: CUdeviceptr,
        n_attend: i32,
        n_splits: i32,
        stream: CUstream,
    ) -> Result<(), String> {
        if kv.is_int8() {
            let mut p_q = q_ptr;
            let mut p_kc = kv.k_cache.ptr;
            let mut p_ks = kv.k_scale.as_ref().unwrap().ptr;
            let mut p_vc = kv.v_cache.ptr;
            let mut p_vs = kv.v_scale.as_ref().unwrap().ptr;
            let mut p_tk = topk_ptr;
            let mut p_o = out_ptr;
            let mut p_so = self.dsa_split_o.ptr;
            let mut p_sml = self.dsa_split_ml.ptr;
            let mut p_dp = d_pos_ptr;
            let mut p_na = n_attend;
            let mut p_ns = n_splits;
            let mut args: [*mut c_void; 12] = [
                (&mut p_q as *mut CUdeviceptr).cast(),
                (&mut p_kc as *mut CUdeviceptr).cast(),
                (&mut p_ks as *mut CUdeviceptr).cast(),
                (&mut p_vc as *mut CUdeviceptr).cast(),
                (&mut p_vs as *mut CUdeviceptr).cast(),
                (&mut p_tk as *mut CUdeviceptr).cast(),
                (&mut p_o as *mut CUdeviceptr).cast(),
                (&mut p_so as *mut CUdeviceptr).cast(),
                (&mut p_sml as *mut CUdeviceptr).cast(),
                (&mut p_dp as *mut CUdeviceptr).cast(),
                (&mut p_na as *mut i32).cast(),
                (&mut p_ns as *mut i32).cast(),
            ];
            let use_u4 =
                nc_dsa_mqa_use_prefetch_u4_1331_ir(self.mqa_prefetch_u4, n_splits.max(0) as u64);
            let mqa_fn = if use_u4 {
                self.fns.dsa_mqa_decode_split_int8_u4
            } else {
                self.fns.dsa_mqa_decode_split_int8
            };
            self.launch(
                mqa_fn,
                (NC_DSA_HEADS as u32, n_splits as u32, 1),
                (256, 1, 1),
                &mut args,
                stream,
            )?;
        } else {
            let mut p_q = q_ptr;
            let mut p_kc = kv.k_cache.ptr;
            let mut p_vc = kv.v_cache.ptr;
            let mut p_tk = topk_ptr;
            let mut p_o = out_ptr;
            let mut p_so = self.dsa_split_o.ptr;
            let mut p_sml = self.dsa_split_ml.ptr;
            let mut p_dp = d_pos_ptr;
            let mut p_na = n_attend;
            let mut p_ns = n_splits;
            let mut args: [*mut c_void; 10] = [
                (&mut p_q as *mut CUdeviceptr).cast(),
                (&mut p_kc as *mut CUdeviceptr).cast(),
                (&mut p_vc as *mut CUdeviceptr).cast(),
                (&mut p_tk as *mut CUdeviceptr).cast(),
                (&mut p_o as *mut CUdeviceptr).cast(),
                (&mut p_so as *mut CUdeviceptr).cast(),
                (&mut p_sml as *mut CUdeviceptr).cast(),
                (&mut p_dp as *mut CUdeviceptr).cast(),
                (&mut p_na as *mut i32).cast(),
                (&mut p_ns as *mut i32).cast(),
            ];
            let use_u4 =
                nc_dsa_mqa_use_prefetch_u4_1331_ir(self.mqa_prefetch_u4, n_splits.max(0) as u64);
            let mqa_fn = if use_u4 {
                self.fns.dsa_mqa_decode_split_u4
            } else {
                self.fns.dsa_mqa_decode_split
            };
            self.launch(
                mqa_fn,
                (NC_DSA_HEADS as u32, n_splits as u32, 1),
                (256, 1, 1),
                &mut args,
                stream,
            )?;
        }
        if nc_dsa_mqa_needs_reduce_1387_ir(n_splits.max(0) as u64) {
            let mut p_so2 = self.dsa_split_o.ptr;
            let mut p_sml2 = self.dsa_split_ml.ptr;
            let mut p_o2 = out_ptr;
            let mut p_ns2 = n_splits;
            let mut margs: [*mut c_void; 4] = [
                (&mut p_so2 as *mut CUdeviceptr).cast(),
                (&mut p_sml2 as *mut CUdeviceptr).cast(),
                (&mut p_o2 as *mut CUdeviceptr).cast(),
                (&mut p_ns2 as *mut i32).cast(),
            ];
            self.launch(
                self.fns.dsa_mqa_split_merge,
                (NC_DSA_HEADS as u32, 1, 1),
                (256, 1, 1),
                &mut margs,
                stream,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn launch_linear_gemv_raw(
        &self,
        w: NcLinearPtr,
        x_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        m: i32,
        k: i32,
        b: i32,
        mode: i32,
        stream: CUstream,
    ) -> Result<(), String> {
        self.launch_linear_gemv(w, x_ptr, out_ptr, m, k, b, mode, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn launch_linear_gemv(
        &self,
        w: NcLinearPtr,
        x_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        m: i32,
        k: i32,
        b: i32,
        mode: i32,
        stream: CUstream,
    ) -> Result<(), String> {
        match w {
            NcLinearPtr::Bf16(w_ptr) => {
                self.launch_bf16_gemv(w_ptr, x_ptr, out_ptr, m, k, b, mode, stream)
            }
            NcLinearPtr::Mxfp8 { data, scale } => {
                let mut p_d = data;
                let mut p_s = scale;
                let mut p_x = x_ptr;
                let mut p_o = out_ptr;
                let mut pm = m;
                let mut pk = k;
                let mut pb = b;
                let mut pmode = mode;
                let mut args: [*mut c_void; 8] = [
                    (&mut p_d as *mut CUdeviceptr).cast(),
                    (&mut p_s as *mut CUdeviceptr).cast(),
                    (&mut p_x as *mut CUdeviceptr).cast(),
                    (&mut p_o as *mut CUdeviceptr).cast(),
                    (&mut pm as *mut i32).cast(),
                    (&mut pk as *mut i32).cast(),
                    (&mut pb as *mut i32).cast(),
                    (&mut pmode as *mut i32).cast(),
                ];
                let warps_per_cta = nc_gemv_warps_per_cta_1387_ir(m.max(0) as u64) as u32;
                let gx = (m as u32).div_ceil(warps_per_cta);
                self.launch(
                    self.fns.mxfp8_gemv_batch_wshare,
                    (gx, 1, 1),
                    (warps_per_cta * 32, 1, 1),
                    &mut args,
                    stream,
                )
            }
            NcLinearPtr::Nvfp4 {
                data,
                scale,
                scale2,
            } => {
                if nc_nvfp4_gemv_m1_fast_1387_ir(b.max(0) as u64, m.max(0) as u64, k.max(0) as u64)
                {
                    let mut p_d = data;
                    let mut p_s = scale;
                    let mut p_s2 = scale2;
                    let mut p_x = x_ptr;
                    let mut p_o = out_ptr;
                    let mut pm = m;
                    let mut pk = k;
                    let mut pmode = mode;
                    let mut args: [*mut c_void; 8] = [
                        (&mut p_d as *mut CUdeviceptr).cast(),
                        (&mut p_s as *mut CUdeviceptr).cast(),
                        (&mut p_s2 as *mut CUdeviceptr).cast(),
                        (&mut p_x as *mut CUdeviceptr).cast(),
                        (&mut p_o as *mut CUdeviceptr).cast(),
                        (&mut pm as *mut i32).cast(),
                        (&mut pk as *mut i32).cast(),
                        (&mut pmode as *mut i32).cast(),
                    ];
                    return self.launch(
                        self.fns.nvfp4_gemv_2r,
                        ((m as u32) / 16, 1, 1),
                        (256, 1, 1),
                        &mut args,
                        stream,
                    );
                }
                if nc_nvfp4_gemv_small_batch_1387_ir(
                    b.max(0) as u64,
                    m.max(0) as u64,
                    k.max(0) as u64,
                ) {
                    let mut p_d = data;
                    let mut p_s = scale;
                    let mut p_s2 = scale2;
                    let mut p_x = x_ptr;
                    let mut p_o = out_ptr;
                    let mut pm = m;
                    let mut pk = k;
                    let mut pb = b;
                    let mut pmode = mode;
                    let mut args: [*mut c_void; 9] = [
                        (&mut p_d as *mut CUdeviceptr).cast(),
                        (&mut p_s as *mut CUdeviceptr).cast(),
                        (&mut p_s2 as *mut CUdeviceptr).cast(),
                        (&mut p_x as *mut CUdeviceptr).cast(),
                        (&mut p_o as *mut CUdeviceptr).cast(),
                        (&mut pm as *mut i32).cast(),
                        (&mut pk as *mut i32).cast(),
                        (&mut pb as *mut i32).cast(),
                        (&mut pmode as *mut i32).cast(),
                    ];
                    let smem = (b as u32) * (k as u32) * 2;
                    return self.launch_smem(
                        self.fns.nvfp4_gemv_batch_2r,
                        ((m as u32) / 16, 1, 1),
                        (256, 1, 1),
                        smem,
                        &mut args,
                        stream,
                    );
                }
                if nc_nvfp4_use_b16_smem_1680_ir(b.max(0) as u64, k.max(0) as u64) {
                    let mut p_d = data;
                    let mut p_s = scale;
                    let mut p_s2 = scale2;
                    let mut p_x = x_ptr;
                    let mut p_o = out_ptr;
                    let mut pm = m;
                    let mut pk = k;
                    let mut pb = b;
                    let mut pmode = mode;
                    let mut args: [*mut c_void; 9] = [
                        (&mut p_d as *mut CUdeviceptr).cast(),
                        (&mut p_s as *mut CUdeviceptr).cast(),
                        (&mut p_s2 as *mut CUdeviceptr).cast(),
                        (&mut p_x as *mut CUdeviceptr).cast(),
                        (&mut p_o as *mut CUdeviceptr).cast(),
                        (&mut pm as *mut i32).cast(),
                        (&mut pk as *mut i32).cast(),
                        (&mut pb as *mut i32).cast(),
                        (&mut pmode as *mut i32).cast(),
                    ];
                    return self.launch(
                        self.fns.nvfp4_gemv_b16_1680,
                        ((m as u32).div_ceil(16), 1, 1),
                        (256, 1, 1),
                        &mut args,
                        stream,
                    );
                }
                let mut p_d = data;
                let mut p_s = scale;
                let mut p_s2 = scale2;
                let mut p_x = x_ptr;
                let mut p_o = out_ptr;
                let mut pm = m;
                let mut pk = k;
                let mut pb = b;
                let mut pmode = mode;
                let mut args: [*mut c_void; 9] = [
                    (&mut p_d as *mut CUdeviceptr).cast(),
                    (&mut p_s as *mut CUdeviceptr).cast(),
                    (&mut p_s2 as *mut CUdeviceptr).cast(),
                    (&mut p_x as *mut CUdeviceptr).cast(),
                    (&mut p_o as *mut CUdeviceptr).cast(),
                    (&mut pm as *mut i32).cast(),
                    (&mut pk as *mut i32).cast(),
                    (&mut pb as *mut i32).cast(),
                    (&mut pmode as *mut i32).cast(),
                ];
                let warps_per_cta = nc_gemv_warps_per_cta_1387_ir(m.max(0) as u64) as u32;
                let gx = (m as u32).div_ceil(warps_per_cta);
                self.launch(
                    self.fns.nvfp4_gemv_batch_wshare,
                    (gx, 1, 1),
                    (warps_per_cta * 32, 1, 1),
                    &mut args,
                    stream,
                )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn launch_linear_batch(
        &self,
        w: NcLinearPtr,
        x_ptr: CUdeviceptr,
        out_f32_ptr: CUdeviceptr,
        m: i32,
        k: i32,
        b: i32,
        accumulate: bool,
        stream: CUstream,
    ) -> Result<(), String> {
        if nc_batch_use_gemv_1387_ir(b.max(0) as u64) {
            return self.launch_linear_gemv(
                w,
                x_ptr,
                out_f32_ptr,
                m,
                k,
                b,
                if accumulate { 1 } else { 0 },
                stream,
            );
        }
        match w {
            NcLinearPtr::Bf16(w_ptr) => self.launch_bf16_linear_batch(
                w_ptr,
                x_ptr,
                out_f32_ptr,
                m,
                k,
                b,
                accumulate,
                stream,
            ),
            NcLinearPtr::Mxfp8 { data, scale } => {
                if nc_bf16_batch_use_lt_wide_1677_ir(b.max(0) as u64) {
                    if let Some(ref scr) = self.dequant_bf16_scratch {
                        if nc_dequant_scratch_fits_1677_ir(
                            scr.byte_len as u64,
                            m.max(0) as u64,
                            k.max(0) as u64,
                        ) {
                            let mut p_d = data;
                            let mut p_s = scale;
                            let mut p_o = scr.ptr;
                            let mut pm = m;
                            let mut pk = k;
                            let mut args: [*mut c_void; 5] = [
                                (&mut p_d as *mut CUdeviceptr).cast(),
                                (&mut p_s as *mut CUdeviceptr).cast(),
                                (&mut p_o as *mut CUdeviceptr).cast(),
                                (&mut pm as *mut i32).cast(),
                                (&mut pk as *mut i32).cast(),
                            ];
                            let pairs = ((m as u64) * (k as u64)) / 2;
                            self.launch(
                                self.fns.dequant_mxfp8_to_bf16,
                                (pairs.div_ceil(256) as u32, 1, 1),
                                (256, 1, 1),
                                &mut args,
                                stream,
                            )?;
                            return self.launch_bf16_linear_batch(
                                scr.ptr,
                                x_ptr,
                                out_f32_ptr,
                                m,
                                k,
                                b,
                                accumulate,
                                stream,
                            );
                        }
                    }
                }
                // Issue #1677: When `dequant_bf16_scratch` is omitted (`Nvfp4TrunkFp8Head`) or
                // `[m, k]` exceeds scratch (`output_weight` 1.50 GiB > 108.56 MiB), slice safely
                // into `<= 4`-row `mxfp8_gemv_batch_wshare` sub-batches (`0` OOB, `+0 B` VRAM).
                let mut off = 0i32;
                let mode = if accumulate { 1 } else { 0 };
                while nc_cursor_has_more_1387_ir(off.max(0) as u64, b.max(0) as u64) {
                    let take = nc_linear_gemv_chunk_rows_1677_ir(off.max(0) as u64, b.max(0) as u64)
                        as i32;
                    self.launch_linear_gemv(
                        w,
                        x_ptr + (off as u64) * (k as u64) * 2,
                        out_f32_ptr + (off as u64) * (m as u64) * 4,
                        m,
                        k,
                        take,
                        mode,
                        stream,
                    )?;
                    off += take;
                }
                Ok(())
            }
            NcLinearPtr::Nvfp4 {
                data,
                scale,
                scale2,
            } => {
                if nc_bf16_batch_use_lt_wide_1677_ir(b.max(0) as u64) {
                    if let Some(ref scr) = self.dequant_bf16_scratch {
                        if nc_dequant_scratch_fits_1677_ir(
                            scr.byte_len as u64,
                            m.max(0) as u64,
                            k.max(0) as u64,
                        ) {
                            let mut p_d = data;
                            let mut p_s = scale;
                            let mut p_s2 = scale2;
                            let mut p_o = scr.ptr;
                            let mut pm = m;
                            let mut pk = k;
                            let mut args: [*mut c_void; 6] = [
                                (&mut p_d as *mut CUdeviceptr).cast(),
                                (&mut p_s as *mut CUdeviceptr).cast(),
                                (&mut p_s2 as *mut CUdeviceptr).cast(),
                                (&mut p_o as *mut CUdeviceptr).cast(),
                                (&mut pm as *mut i32).cast(),
                                (&mut pk as *mut i32).cast(),
                            ];
                            let pairs = ((m as u64) * (k as u64)) / 2;
                            self.launch(
                                self.fns.dequant_nvfp4_to_bf16,
                                (pairs.div_ceil(256) as u32, 1, 1),
                                (256, 1, 1),
                                &mut args,
                                stream,
                            )?;
                            return self.launch_bf16_linear_batch(
                                scr.ptr,
                                x_ptr,
                                out_f32_ptr,
                                m,
                                k,
                                b,
                                accumulate,
                                stream,
                            );
                        }
                    }
                }
                // Slice into `<= 4`-row fast NVFP4 GEMV batches when `dequant_bf16_scratch` is omitted
                // (frees +108.56 MiB VRAM for `b_macro = 16384` single-pass 16K prefill on 32 GB GPUs!).
                // Issue #1344: When `M=262144, K=3072, mode=0, B>=8` and `nvfp4_lmhead_8r_mode > 0`,
                // process full 8-row tiles via 24 KiB K-split kernel and handle remainder `0..7` below.
                let mut off = 0i32;
                let mode = if accumulate { 1 } else { 0 };
                let lmhead_8r = nc_nvfp4_lmhead_8r_eligible_1344_ir(
                    true,
                    true,
                    self.nvfp4_lmhead_8r_mode > 0,
                    m as u64,
                    k as u64,
                    b as u64,
                    mode as u64,
                );
                // Issue #1680 (`nc_sm120_smem_cliffs_b16_1680`): For `5 <= B <= 16` and `256`-aligned `K`,
                // run `16 KiB` (`3 CTAs/SM`) 2-row/warp (`16` rows/CTA) conflict-free SMEM + software-pipelined
                // `__ldcs` NVFP4 GEMV in ONE launch (`4x` less GDDR7 weight traffic, `100% 0-ULP` bit-exact!).
                if !lmhead_8r && nc_nvfp4_use_b16_smem_1680_ir(b.max(0) as u64, k.max(0) as u64) {
                    let mut p_d = data;
                    let mut p_s = scale;
                    let mut p_s2 = scale2;
                    let mut p_x = x_ptr;
                    let mut p_o = out_f32_ptr;
                    let mut pm = m;
                    let mut pk = k;
                    let mut pb = b;
                    let mut pmode = mode;
                    let mut args: [*mut c_void; 9] = [
                        (&mut p_d as *mut CUdeviceptr).cast(),
                        (&mut p_s as *mut CUdeviceptr).cast(),
                        (&mut p_s2 as *mut CUdeviceptr).cast(),
                        (&mut p_x as *mut CUdeviceptr).cast(),
                        (&mut p_o as *mut CUdeviceptr).cast(),
                        (&mut pm as *mut i32).cast(),
                        (&mut pk as *mut i32).cast(),
                        (&mut pb as *mut i32).cast(),
                        (&mut pmode as *mut i32).cast(),
                    ];
                    return self.launch(
                        self.fns.nvfp4_gemv_b16_1680,
                        ((m as u32).div_ceil(16), 1, 1),
                        (256, 1, 1),
                        &mut args,
                        stream,
                    );
                }
                if lmhead_8r {
                    let func = if self.nvfp4_lmhead_8r_mode == 2 {
                        self.fns.nvfp4_gemv_lmhead_8r_ksplit_xor
                    } else {
                        self.fns.nvfp4_gemv_lmhead_8r_ksplit
                    };
                    let gx = (m as u32).div_ceil(16);
                    while nc_nvfp4_batch_has8_1387_ir(b.max(0) as u64, off.max(0) as u64) {
                        let mut p_d = data;
                        let mut p_s = scale;
                        let mut p_s2 = scale2;
                        let mut p_x = x_ptr + (off as u64) * (k as u64) * 2;
                        let mut p_o = out_f32_ptr + (off as u64) * (m as u64) * 4;
                        let mut pm = m;
                        let mut args: [*mut c_void; 6] = [
                            (&mut p_d as *mut CUdeviceptr).cast(),
                            (&mut p_s as *mut CUdeviceptr).cast(),
                            (&mut p_s2 as *mut CUdeviceptr).cast(),
                            (&mut p_x as *mut CUdeviceptr).cast(),
                            (&mut p_o as *mut CUdeviceptr).cast(),
                            (&mut pm as *mut i32).cast(),
                        ];
                        self.launch_smem(func, (gx, 1, 1), (256, 1, 1), 24_576, &mut args, stream)?;
                        off += 8;
                    }
                }
                while nc_cursor_has_more_1387_ir(off.max(0) as u64, b.max(0) as u64) {
                    let take = nc_linear_gemv_chunk_rows_1677_ir(off.max(0) as u64, b.max(0) as u64)
                        as i32;
                    self.launch_linear_gemv(
                        w,
                        x_ptr + (off as u64) * (k as u64) * 2,
                        out_f32_ptr + (off as u64) * (m as u64) * 4,
                        m,
                        k,
                        take,
                        mode,
                        stream,
                    )?;
                    off += take;
                }
                Ok(())
            }
        }
    }

    pub(crate) unsafe fn launch_wide_write_and_read_batch(
        &self,
        write_conn: WideConnHost,
        read_w: [f32; 3],
        norm_w_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        b: i32,
        stream: CUstream,
    ) -> Result<(), String> {
        let mut p_str = self.streams_buf.ptr;
        let mut p_upd = self.update_buf.ptr;
        let mut r0 = write_conn.ret_w[0];
        let mut r1 = write_conn.ret_w[1];
        let mut r2 = write_conn.ret_w[2];
        let mut w0 = write_conn.write_w[0];
        let mut w1 = write_conn.write_w[1];
        let mut w2 = write_conn.write_w[2];
        let mut rw0 = read_w[0];
        let mut rw1 = read_w[1];
        let mut rw2 = read_w[2];
        let mut p_nw = norm_w_ptr;
        let mut p_o = out_ptr;
        let mut eps = NC_EPS_RMS;
        let mut pb = b;
        let mut args: [*mut c_void; 15] = [
            (&mut p_str as *mut CUdeviceptr).cast(),
            (&mut p_upd as *mut CUdeviceptr).cast(),
            (&mut r0 as *mut f32).cast(),
            (&mut r1 as *mut f32).cast(),
            (&mut r2 as *mut f32).cast(),
            (&mut w0 as *mut f32).cast(),
            (&mut w1 as *mut f32).cast(),
            (&mut w2 as *mut f32).cast(),
            (&mut rw0 as *mut f32).cast(),
            (&mut rw1 as *mut f32).cast(),
            (&mut rw2 as *mut f32).cast(),
            (&mut p_nw as *mut CUdeviceptr).cast(),
            (&mut p_o as *mut CUdeviceptr).cast(),
            (&mut eps as *mut f32).cast(),
            (&mut pb as *mut i32).cast(),
        ];
        self.launch(
            self.fns.wide_write_and_read_rmsnorm,
            (b as u32, 1, 1),
            (256, 1, 1),
            &mut args,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn launch_wide_write_and_read_dual_batch(
        &self,
        write_conn: WideConnHost,
        read_wa: [f32; 3],
        norm_wa_ptr: CUdeviceptr,
        out_a_ptr: CUdeviceptr,
        read_wb: [f32; 3],
        norm_wb_ptr: CUdeviceptr,
        out_b_ptr: CUdeviceptr,
        b: i32,
        stream: CUstream,
    ) -> Result<(), String> {
        let mut p_str = self.streams_buf.ptr;
        let mut p_upd = self.update_buf.ptr;
        let mut r0 = write_conn.ret_w[0];
        let mut r1 = write_conn.ret_w[1];
        let mut r2 = write_conn.ret_w[2];
        let mut w0 = write_conn.write_w[0];
        let mut w1 = write_conn.write_w[1];
        let mut w2 = write_conn.write_w[2];
        let mut rw0a = read_wa[0];
        let mut rw1a = read_wa[1];
        let mut rw2a = read_wa[2];
        let mut p_nwa = norm_wa_ptr;
        let mut p_oa = out_a_ptr;
        let mut rw0b = read_wb[0];
        let mut rw1b = read_wb[1];
        let mut rw2b = read_wb[2];
        let mut p_nwb = norm_wb_ptr;
        let mut p_ob = out_b_ptr;
        let mut eps = NC_EPS_RMS;
        let mut pb = b;
        let mut args: [*mut c_void; 20] = [
            (&mut p_str as *mut CUdeviceptr).cast(),
            (&mut p_upd as *mut CUdeviceptr).cast(),
            (&mut r0 as *mut f32).cast(),
            (&mut r1 as *mut f32).cast(),
            (&mut r2 as *mut f32).cast(),
            (&mut w0 as *mut f32).cast(),
            (&mut w1 as *mut f32).cast(),
            (&mut w2 as *mut f32).cast(),
            (&mut rw0a as *mut f32).cast(),
            (&mut rw1a as *mut f32).cast(),
            (&mut rw2a as *mut f32).cast(),
            (&mut p_nwa as *mut CUdeviceptr).cast(),
            (&mut p_oa as *mut CUdeviceptr).cast(),
            (&mut rw0b as *mut f32).cast(),
            (&mut rw1b as *mut f32).cast(),
            (&mut rw2b as *mut f32).cast(),
            (&mut p_nwb as *mut CUdeviceptr).cast(),
            (&mut p_ob as *mut CUdeviceptr).cast(),
            (&mut eps as *mut f32).cast(),
            (&mut pb as *mut i32).cast(),
        ];
        self.launch(
            self.fns.wide_write_and_read_rmsnorm_dual,
            (b as u32, 1, 1),
            (256, 1, 1),
            &mut args,
            stream,
        )
    }

    pub(crate) unsafe fn launch_wide_write_and_read(
        &self,
        write_conn: WideConnHost,
        read_w: [f32; 3],
        norm_w_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        stream: CUstream,
    ) -> Result<(), String> {
        let mut p_str = self.streams_buf.ptr;
        let mut p_upd = self.update_buf.ptr;
        let mut r0 = write_conn.ret_w[0];
        let mut r1 = write_conn.ret_w[1];
        let mut r2 = write_conn.ret_w[2];
        let mut w0 = write_conn.write_w[0];
        let mut w1 = write_conn.write_w[1];
        let mut w2 = write_conn.write_w[2];
        let mut rw0 = read_w[0];
        let mut rw1 = read_w[1];
        let mut rw2 = read_w[2];
        let mut p_nw = norm_w_ptr;
        let mut p_o = out_ptr;
        let mut eps = NC_EPS_RMS;
        let mut pb = 1i32;
        let mut args: [*mut c_void; 15] = [
            (&mut p_str as *mut CUdeviceptr).cast(),
            (&mut p_upd as *mut CUdeviceptr).cast(),
            (&mut r0 as *mut f32).cast(),
            (&mut r1 as *mut f32).cast(),
            (&mut r2 as *mut f32).cast(),
            (&mut w0 as *mut f32).cast(),
            (&mut w1 as *mut f32).cast(),
            (&mut w2 as *mut f32).cast(),
            (&mut rw0 as *mut f32).cast(),
            (&mut rw1 as *mut f32).cast(),
            (&mut rw2 as *mut f32).cast(),
            (&mut p_nw as *mut CUdeviceptr).cast(),
            (&mut p_o as *mut CUdeviceptr).cast(),
            (&mut eps as *mut f32).cast(),
            (&mut pb as *mut i32).cast(),
        ];
        self.launch(
            self.fns.wide_write_and_read_rmsnorm,
            (1, 1, 1),
            (256, 1, 1),
            &mut args,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn launch_wide_write_and_read_dual(
        &self,
        write_conn: WideConnHost,
        read_wa: [f32; 3],
        norm_wa_ptr: CUdeviceptr,
        out_a_ptr: CUdeviceptr,
        read_wb: [f32; 3],
        norm_wb_ptr: CUdeviceptr,
        out_b_ptr: CUdeviceptr,
        stream: CUstream,
    ) -> Result<(), String> {
        let mut p_str = self.streams_buf.ptr;
        let mut p_upd = self.update_buf.ptr;
        let mut r0 = write_conn.ret_w[0];
        let mut r1 = write_conn.ret_w[1];
        let mut r2 = write_conn.ret_w[2];
        let mut w0 = write_conn.write_w[0];
        let mut w1 = write_conn.write_w[1];
        let mut w2 = write_conn.write_w[2];
        let mut rw0a = read_wa[0];
        let mut rw1a = read_wa[1];
        let mut rw2a = read_wa[2];
        let mut p_nwa = norm_wa_ptr;
        let mut p_oa = out_a_ptr;
        let mut rw0b = read_wb[0];
        let mut rw1b = read_wb[1];
        let mut rw2b = read_wb[2];
        let mut p_nwb = norm_wb_ptr;
        let mut p_ob = out_b_ptr;
        let mut eps = NC_EPS_RMS;
        let mut pb = 1i32;
        let mut args: [*mut c_void; 20] = [
            (&mut p_str as *mut CUdeviceptr).cast(),
            (&mut p_upd as *mut CUdeviceptr).cast(),
            (&mut r0 as *mut f32).cast(),
            (&mut r1 as *mut f32).cast(),
            (&mut r2 as *mut f32).cast(),
            (&mut w0 as *mut f32).cast(),
            (&mut w1 as *mut f32).cast(),
            (&mut w2 as *mut f32).cast(),
            (&mut rw0a as *mut f32).cast(),
            (&mut rw1a as *mut f32).cast(),
            (&mut rw2a as *mut f32).cast(),
            (&mut p_nwa as *mut CUdeviceptr).cast(),
            (&mut p_oa as *mut CUdeviceptr).cast(),
            (&mut rw0b as *mut f32).cast(),
            (&mut rw1b as *mut f32).cast(),
            (&mut rw2b as *mut f32).cast(),
            (&mut p_nwb as *mut CUdeviceptr).cast(),
            (&mut p_ob as *mut CUdeviceptr).cast(),
            (&mut eps as *mut f32).cast(),
            (&mut pb as *mut i32).cast(),
        ];
        self.launch(
            self.fns.wide_write_and_read_rmsnorm_dual,
            (1, 1, 1),
            (256, 1, 1),
            &mut args,
            stream,
        )
    }

    /// Record a full single-token forward pass on `stream`.
    /// When `use_dev_state` is true (CUDA Graph capture mode), reads `tok_id` from `out_tok_dev`
    /// and `pos` from `d_pos_dev`, assumes `pos < NC_DSA_TOPK`, and increments `d_pos_dev` inside
    /// `nc_argmax_stage2` / `CertHead` so the captured graph replays across all decode steps with ZERO host copies!
    /// Returns `Ok(true)` iff the `0-ULP` Certified Proxy LM Head (`CertHead`) executed.
    pub(crate) fn record_single_token_on_stream(
        &self,
        stream: CUstream,
        use_dev_state: bool,
        token_id_imm: u32,
        pos_imm: usize,
        proj_mode: NcOutputProjMode,
    ) -> Result<bool, String> {
        let seq_len = pos_imm + 1;
        let d_pos_ptr: CUdeviceptr = if use_dev_state { self.d_pos_dev.ptr } else { 0 };
        let d_tok_ptr: CUdeviceptr = if use_dev_state {
            self.out_tok_dev.ptr
        } else {
            0
        };

        unsafe {
            // 1. Embedding -> 3 Wide Residual streams
            {
                let mut p_emb = self.tok_embd.dev_ptr();
                let mut p_dtok = d_tok_ptr;
                let mut tid_val = token_id_imm;
                let mut p_str = self.streams_buf.ptr;
                let mut args: [*mut c_void; 4] = [
                    (&mut p_emb as *mut CUdeviceptr).cast(),
                    (&mut p_dtok as *mut CUdeviceptr).cast(),
                    (&mut tid_val as *mut u32).cast(),
                    (&mut p_str as *mut CUdeviceptr).cast(),
                ];
                self.launch(
                    self.fns.embed_wide_init,
                    ((NC_DIM as u32).div_ceil(256), 1, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )?;
            }

            // 1b. Initial Wide Residual read for block 0 (all subsequent reads are fused with the previous write!)
            {
                let b0 = &self.blocks[0];
                if let FfnGpu::Moe(ref moe) = b0.ffn {
                    let mut p_str = self.streams_buf.ptr;
                    let mut rw0a = b0.attn_conn.read_w[0];
                    let mut rw1a = b0.attn_conn.read_w[1];
                    let mut rw2a = b0.attn_conn.read_w[2];
                    let mut p_nwa = b0.attn_norm_w.ptr;
                    let mut p_oa = self.x_buf.ptr;
                    let mut rw0b = moe.shortcut_read_w[0];
                    let mut rw1b = moe.shortcut_read_w[1];
                    let mut rw2b = moe.shortcut_read_w[2];
                    let mut p_nwb = moe.shortcut_norm_w.ptr;
                    let mut p_ob = self.shortcut_buf.ptr;
                    let mut eps = NC_EPS_RMS;
                    let mut pb = 1i32;
                    let mut args: [*mut c_void; 13] = [
                        (&mut p_str as *mut CUdeviceptr).cast(),
                        (&mut rw0a as *mut f32).cast(),
                        (&mut rw1a as *mut f32).cast(),
                        (&mut rw2a as *mut f32).cast(),
                        (&mut p_nwa as *mut CUdeviceptr).cast(),
                        (&mut p_oa as *mut CUdeviceptr).cast(),
                        (&mut rw0b as *mut f32).cast(),
                        (&mut rw1b as *mut f32).cast(),
                        (&mut rw2b as *mut f32).cast(),
                        (&mut p_nwb as *mut CUdeviceptr).cast(),
                        (&mut p_ob as *mut CUdeviceptr).cast(),
                        (&mut eps as *mut f32).cast(),
                        (&mut pb as *mut i32).cast(),
                    ];
                    self.launch(
                        self.fns.wide_read_rmsnorm_dual,
                        (1, 1, 1),
                        (256, 1, 1),
                        &mut args,
                        stream,
                    )?;
                } else {
                    let mut p_str = self.streams_buf.ptr;
                    let mut rw0 = b0.attn_conn.read_w[0];
                    let mut rw1 = b0.attn_conn.read_w[1];
                    let mut rw2 = b0.attn_conn.read_w[2];
                    let mut p_nw = b0.attn_norm_w.ptr;
                    let mut p_o = self.x_buf.ptr;
                    let mut eps = NC_EPS_RMS;
                    let mut pb = 1i32;
                    let mut args: [*mut c_void; 8] = [
                        (&mut p_str as *mut CUdeviceptr).cast(),
                        (&mut rw0 as *mut f32).cast(),
                        (&mut rw1 as *mut f32).cast(),
                        (&mut rw2 as *mut f32).cast(),
                        (&mut p_nw as *mut CUdeviceptr).cast(),
                        (&mut p_o as *mut CUdeviceptr).cast(),
                        (&mut eps as *mut f32).cast(),
                        (&mut pb as *mut i32).cast(),
                    ];
                    self.launch(
                        self.fns.wide_read_rmsnorm,
                        (1, 1, 1),
                        (256, 1, 1),
                        &mut args,
                        stream,
                    )?;
                }
            }

            // 2. All 40 hybrid blocks (every write is FUSED with the next sublayer's read+RMSNorm!)
            let n_blocks = self.blocks.len().min(NC_NUM_BLOCKS_SSOT);
            for bi in 0..n_blocks.min(NC_NUM_BLOCKS_SSOT) {
                let blk = &self.blocks[bi];

                // 2a. Mixer: GDP (M) or DSA (*)
                match &blk.mixer {
                    MixerGpu::Gdp(gdp) => {
                        self.launch_linear_gemv(
                            gdp.w_in.as_ptr(),
                            self.x_buf.ptr,
                            self.gdp_in_buf.ptr,
                            NC_GDP_IN_ROWS as i32,
                            NC_DIM as i32,
                            1,
                            0,
                            stream,
                        )?;
                        {
                            let mut p_raw = self.gdp_in_buf.ptr;
                            let mut p_cw = gdp.conv_w.ptr;
                            let mut p_cs = self.gdp_conv_states[gdp.gdp_idx].ptr;
                            let mut p_co = self.gdp_conv_out.ptr;
                            let mut args: [*mut c_void; 4] = [
                                (&mut p_raw as *mut CUdeviceptr).cast(),
                                (&mut p_cw as *mut CUdeviceptr).cast(),
                                (&mut p_cs as *mut CUdeviceptr).cast(),
                                (&mut p_co as *mut CUdeviceptr).cast(),
                            ];
                            self.launch(
                                self.fns.gdp_conv_silu_step,
                                ((NC_GDP_CONV_CH as u32).div_ceil(256), 1, 1),
                                (256, 1, 1),
                                &mut args,
                                stream,
                            )?;
                        }
                        {
                            let mut p_co = self.gdp_conv_out.ptr;
                            let mut p_gate = self.gdp_in_buf.ptr + (NC_GDP_CONV_CH * 4) as u64;
                            let mut p_beta = p_gate + (NC_GDP_V_TOTAL * 4) as u64;
                            let mut p_dec = p_beta + (NC_GDP_HEADS * NC_GDP_R * 4) as u64;
                            let mut p_nea = gdp.neg_exp_a.ptr;
                            let mut p_dtb = gdp.dt_bias.ptr;
                            let mut p_onw = gdp.o_norm_w.ptr;
                            let mut p_st = self.gdp_states[gdp.gdp_idx].ptr;
                            let mut p_out = self.gdp_out_bf16.ptr;
                            let mut eps = NC_EPS_RMS;
                            let mut args: [*mut c_void; 10] = [
                                (&mut p_co as *mut CUdeviceptr).cast(),
                                (&mut p_gate as *mut CUdeviceptr).cast(),
                                (&mut p_beta as *mut CUdeviceptr).cast(),
                                (&mut p_dec as *mut CUdeviceptr).cast(),
                                (&mut p_nea as *mut CUdeviceptr).cast(),
                                (&mut p_dtb as *mut CUdeviceptr).cast(),
                                (&mut p_onw as *mut CUdeviceptr).cast(),
                                (&mut p_st as *mut CUdeviceptr).cast(),
                                (&mut p_out as *mut CUdeviceptr).cast(),
                                (&mut eps as *mut f32).cast(),
                            ];
                            self.launch(
                                self.fns.gdp_householder3_step,
                                (NC_GDP_HEADS as u32, 1, 1),
                                (512, 1, 1),
                                &mut args,
                                stream,
                            )?;
                        }
                        self.launch_linear_gemv(
                            gdp.wo.as_ptr(),
                            self.gdp_out_bf16.ptr,
                            self.update_buf.ptr,
                            NC_DIM as i32,
                            NC_GDP_V_TOTAL as i32,
                            1,
                            0,
                            stream,
                        )?;
                    }
                    MixerGpu::Dsa(dsa) => {
                        self.launch_linear_gemv(
                            dsa.w_qkv.as_ptr(),
                            self.x_buf.ptr,
                            self.dsa_qkv_buf.ptr,
                            (NC_DSA_HEADS * NC_DSA_HEAD_DIM + 512) as i32,
                            NC_DIM as i32,
                            1,
                            0,
                            stream,
                        )?;
                        self.launch_bf16_gemv(
                            dsa.idx_wk.ptr,
                            self.x_buf.ptr,
                            self.idx_k_raw.ptr,
                            NC_DSA_IDX_DIM as i32,
                            NC_DIM as i32,
                            1,
                            0,
                            stream,
                        )?;
                        self.launch_dsa_kv_store_raw(
                            &self.dsa_kv[dsa.dsa_idx],
                            dsa,
                            self.dsa_qkv_buf.ptr,
                            self.idx_k_raw.ptr,
                            d_pos_ptr,
                            pos_imm,
                            1,
                            stream,
                        )?;
                        let (topk_ptr, n_attend) =
                            if !use_dev_state && nc_dsa_use_topk_1387_ir(seq_len as u64) {
                                self.launch_dsa_indexer_single_decode_raw(
                                    &self.dsa_kv[dsa.dsa_idx],
                                    dsa,
                                    self.x_buf.ptr,
                                    seq_len,
                                    stream,
                                )?
                            } else {
                                (0u64, seq_len as i32)
                            };
                        let n_splits: i32 = if use_dev_state
                            || nc_dsa_use_split_kv_1387_ir(n_attend.max(0) as u64)
                        {
                            NC_DSA_SPLIT_KV as i32
                        } else {
                            1
                        };
                        self.launch_dsa_mqa_decode_raw(
                            &self.dsa_kv[dsa.dsa_idx],
                            self.dsa_qkv_buf.ptr,
                            topk_ptr,
                            self.dsa_out_bf16.ptr,
                            d_pos_ptr,
                            if use_dev_state { 0 } else { n_attend },
                            n_splits,
                            stream,
                        )?;
                        self.launch_linear_gemv(
                            dsa.wo.as_ptr(),
                            self.dsa_out_bf16.ptr,
                            self.update_buf.ptr,
                            NC_DIM as i32,
                            (NC_DSA_HEADS * NC_DSA_HEAD_DIM) as i32,
                            1,
                            0,
                            stream,
                        )?;
                    }
                }

                // Helper closure-like transition: write `post_conn` and read the next block (or final readout).
                let post_conn = match &blk.ffn {
                    FfnGpu::None => blk.attn_conn,
                    FfnGpu::Dense(dense) => {
                        // FUSED: attn write + dense FFN read!
                        self.launch_wide_write_and_read(
                            blk.attn_conn,
                            dense.conn.read_w,
                            dense.norm_w.ptr,
                            self.x_buf.ptr,
                            stream,
                        )?;
                        self.launch_linear_gemv(
                            dense.w1.as_ptr(),
                            self.x_buf.ptr,
                            self.dense_mid_bf16.ptr,
                            NC_HIDDEN_DIM as i32,
                            NC_DIM as i32,
                            1,
                            3,
                            stream,
                        )?;
                        self.launch_linear_gemv(
                            dense.w2.as_ptr(),
                            self.dense_mid_bf16.ptr,
                            self.update_buf.ptr,
                            NC_DIM as i32,
                            NC_HIDDEN_DIM as i32,
                            1,
                            0,
                            stream,
                        )?;
                        dense.conn
                    }
                    FfnGpu::Moe(moe) => {
                        // FUSED: attn write + MoE shared FFN read!
                        self.launch_wide_write_and_read(
                            blk.attn_conn,
                            moe.conn.read_w,
                            moe.norm_w.ptr,
                            self.x_buf.ptr,
                            stream,
                        )?;
                        // Fused [gate(512), routed_expert_down_proj(768)] on shortcut_buf
                        self.launch_bf16_gemv(
                            moe.w_gate_down.ptr,
                            self.shortcut_buf.ptr,
                            self.moe_gate_down.ptr,
                            (NC_MOE_EXPERTS + NC_MOE_LATENT) as i32,
                            NC_DIM as i32,
                            1,
                            0,
                            stream,
                        )?;
                        // Top-10 NORMALIZED_SIGMOID router
                        {
                            let mut p_log = self.moe_gate_down.ptr;
                            let mut p_rb = moe.router_biases.ptr;
                            let mut p_ids = self.moe_top_ids.ptr;
                            let mut p_ws = self.moe_top_weights.ptr;
                            let mut args: [*mut c_void; 4] = [
                                (&mut p_log as *mut CUdeviceptr).cast(),
                                (&mut p_rb as *mut CUdeviceptr).cast(),
                                (&mut p_ids as *mut CUdeviceptr).cast(),
                                (&mut p_ws as *mut CUdeviceptr).cast(),
                            ];
                            self.launch(
                                self.fns.moe_router_topk10,
                                (1, 1, 1),
                                (NC_MOE_EXPERTS as u32, 1, 1),
                                &mut args,
                                stream,
                            )?;
                        }
                        // Algebraic Half-Rate NVFP4 W1 + Clamped ReLU^2 (converts F32 latent -> FP16 in SMEM!)
                        let (w1_d, w1_s, w1_s2, w2_d, w2_s, w2_s2) = moe.experts.dev_ptrs();
                        {
                            let mut p_w1 = w1_d;
                            let mut p_s1 = w1_s;
                            let mut p_s2 = w1_s2;
                            let mut p_x = self.moe_gate_down.ptr + (NC_MOE_EXPERTS * 4) as u64;
                            let mut p_ids = self.moe_top_ids.ptr;
                            let mut p_mid = self.moe_mid_f16.ptr;
                            let mut args: [*mut c_void; 6] = [
                                (&mut p_w1 as *mut CUdeviceptr).cast(),
                                (&mut p_s1 as *mut CUdeviceptr).cast(),
                                (&mut p_s2 as *mut CUdeviceptr).cast(),
                                (&mut p_x as *mut CUdeviceptr).cast(),
                                (&mut p_ids as *mut CUdeviceptr).cast(),
                                (&mut p_mid as *mut CUdeviceptr).cast(),
                            ];
                            self.launch(
                                self.fns.moe_nvfp4_w1_clamped_relu2,
                                ((NC_MOE_HIDDEN as u32) / 8, NC_MOE_TOPK as u32, 1),
                                (128, 1, 1),
                                &mut args,
                                stream,
                            )?;
                        }
                        // Expert-sharded NVFP4 W2 (960 CTAs, 8 KiB SMEM mid_f16) -> moe_w2_part_f32 [10, 768]
                        {
                            let mut p_w2 = w2_d;
                            let mut p_s1 = w2_s;
                            let mut p_s2 = w2_s2;
                            let mut p_mid = self.moe_mid_f16.ptr;
                            let mut p_ids = self.moe_top_ids.ptr;
                            let mut p_ws = self.moe_top_weights.ptr;
                            let mut p_part = self.moe_w2_part_f32.ptr;
                            let mut args: [*mut c_void; 7] = [
                                (&mut p_w2 as *mut CUdeviceptr).cast(),
                                (&mut p_s1 as *mut CUdeviceptr).cast(),
                                (&mut p_s2 as *mut CUdeviceptr).cast(),
                                (&mut p_mid as *mut CUdeviceptr).cast(),
                                (&mut p_ids as *mut CUdeviceptr).cast(),
                                (&mut p_ws as *mut CUdeviceptr).cast(),
                                (&mut p_part as *mut CUdeviceptr).cast(),
                            ];
                            self.launch(
                                self.fns.moe_nvfp4_w2_part,
                                ((NC_MOE_LATENT as u32) / 8, NC_MOE_TOPK as u32, 1),
                                (256, 1, 1),
                                &mut args,
                                stream,
                            )?;
                        }
                        // Deterministic Top-10 reduce + RMSNorm(768) -> moe_out_lat_bf16
                        {
                            let mut p_part = self.moe_w2_part_f32.ptr;
                            let mut p_nw = moe.routed_norm_w.ptr;
                            let mut p_dst = self.moe_out_lat_bf16.ptr;
                            let mut eps = NC_EPS_RMS;
                            let mut args: [*mut c_void; 4] = [
                                (&mut p_part as *mut CUdeviceptr).cast(),
                                (&mut p_nw as *mut CUdeviceptr).cast(),
                                (&mut p_dst as *mut CUdeviceptr).cast(),
                                (&mut eps as *mut f32).cast(),
                            ];
                            self.launch(
                                self.fns.moe_w2_reduce_rmsnorm_768,
                                (1, 1, 1),
                                (256, 1, 1),
                                &mut args,
                                stream,
                            )?;
                        }
                        // Shared expert: w1 + clamped_relu2 -> dense_mid_bf16, w2 -> update_buf
                        self.launch_linear_gemv(
                            moe.shared_w1.as_ptr(),
                            self.x_buf.ptr,
                            self.dense_mid_bf16.ptr,
                            NC_MOE_HIDDEN as i32,
                            NC_DIM as i32,
                            1,
                            3,
                            stream,
                        )?;
                        self.launch_linear_gemv(
                            moe.shared_w2.as_ptr(),
                            self.dense_mid_bf16.ptr,
                            self.update_buf.ptr,
                            NC_DIM as i32,
                            NC_MOE_HIDDEN as i32,
                            1,
                            0,
                            stream,
                        )?;
                        // Add routed_expert_up_proj @ moe_out_lat_bf16 into update_buf (mode = 1)
                        self.launch_linear_gemv(
                            moe.routed_up_proj.as_ptr(),
                            self.moe_out_lat_bf16.ptr,
                            self.update_buf.ptr,
                            NC_DIM as i32,
                            NC_MOE_LATENT as i32,
                            1,
                            1,
                            stream,
                        )?;
                        moe.conn
                    }
                };

                // FUSED write of `post_conn` + read of NEXT block (or final readout if last block!)
                if nc_block_has_next_1387_ir(bi as u64, n_blocks as u64) {
                    let next_blk = &self.blocks[bi + 1];
                    if let FfnGpu::Moe(ref next_moe) = next_blk.ffn {
                        self.launch_wide_write_and_read_dual(
                            post_conn,
                            next_blk.attn_conn.read_w,
                            next_blk.attn_norm_w.ptr,
                            self.x_buf.ptr,
                            next_moe.shortcut_read_w,
                            next_moe.shortcut_norm_w.ptr,
                            self.shortcut_buf.ptr,
                            stream,
                        )?;
                    } else {
                        self.launch_wide_write_and_read(
                            post_conn,
                            next_blk.attn_conn.read_w,
                            next_blk.attn_norm_w.ptr,
                            self.x_buf.ptr,
                            stream,
                        )?;
                    }
                } else {
                    // Last block: FUSED write + final Wide Residual readout + RMSNorm -> x_buf + last_h_raw_f32!
                    let mut p_str = self.streams_buf.ptr;
                    let mut p_upd = self.update_buf.ptr;
                    let mut r0 = post_conn.ret_w[0];
                    let mut r1 = post_conn.ret_w[1];
                    let mut r2 = post_conn.ret_w[2];
                    let mut w0 = post_conn.write_w[0];
                    let mut w1 = post_conn.write_w[1];
                    let mut w2 = post_conn.write_w[2];
                    let mut rw0 = self.final_read_w[0];
                    let mut rw1 = self.final_read_w[1];
                    let mut rw2 = self.final_read_w[2];
                    let mut p_nw = self.final_norm_w.ptr;
                    let mut p_hr = self.last_h_raw_f32.ptr;
                    let mut p_o = self.x_buf.ptr;
                    let mut eps = NC_EPS_RMS;
                    let mut pb = 1i32;
                    let mut args: [*mut c_void; 16] = [
                        (&mut p_str as *mut CUdeviceptr).cast(),
                        (&mut p_upd as *mut CUdeviceptr).cast(),
                        (&mut r0 as *mut f32).cast(),
                        (&mut r1 as *mut f32).cast(),
                        (&mut r2 as *mut f32).cast(),
                        (&mut w0 as *mut f32).cast(),
                        (&mut w1 as *mut f32).cast(),
                        (&mut w2 as *mut f32).cast(),
                        (&mut rw0 as *mut f32).cast(),
                        (&mut rw1 as *mut f32).cast(),
                        (&mut rw2 as *mut f32).cast(),
                        (&mut p_nw as *mut CUdeviceptr).cast(),
                        (&mut p_hr as *mut CUdeviceptr).cast(),
                        (&mut p_o as *mut CUdeviceptr).cast(),
                        (&mut eps as *mut f32).cast(),
                        (&mut pb as *mut i32).cast(),
                    ];
                    self.launch(
                        self.fns.wide_write_read_final_with_h,
                        (1, 1, 1),
                        (256, 1, 1),
                        &mut args,
                        stream,
                    )?;
                }
            }

            if nc_mtp_skip_logits_1387_ir(proj_mode != NcOutputProjMode::None) {
                return Ok(false);
            }

            // Issue #1388 / #1398: 0-ULP Certified Proxy LM Head (`3.53x` less DRAM vs BF16)
            // decoupled from `use_dev_state` so BOTH Graph (`pos < 2048`) AND host-stepped long-context
            // `GreedyIdOnly` decode (`pos >= 2048` / `--no-graph`, preserving DSA Top-2048 indexer!)
            // use `CertHead` while `FullLogits` consumers always execute full-vocab GEMV.
            if nc_cert_head_single_token_eligible_1398_ir(
                !self.is_offloaded(),
                self.cert_head_enabled,
                proj_mode.to_u64(),
                use_dev_state,
                self.cert_head_non_graph_enabled,
            ) {
                if let Some(ref ch) = self.cert_head {
                    let ch_d_pos = if nc_cert_head_uses_dev_pos_1398_ir(use_dev_state) {
                        d_pos_ptr
                    } else {
                        0
                    };
                    let fm = if self.cert_head_force_overflow {
                        NC_CERT_HEAD_FAULT_FORCE_OVERFLOW_1398_SSOT
                    } else {
                        0
                    };
                    ch.enqueue_greedy(
                        self.x_buf.ptr,
                        self.out_tok_dev.ptr,
                        ch_d_pos,
                        1,
                        fm,
                        stream,
                    )?;
                    return Ok(true);
                }
            }

            // 3. FP32 Unembedding LM Head [262144, 3072] -> logits_f32
            self.launch_linear_gemv(
                self.output_weight.as_ptr(),
                self.x_buf.ptr,
                self.logits_f32.ptr,
                NC_VOCAB as i32,
                NC_DIM as i32,
                1,
                0,
                stream,
            )?;

            // 4. 2-Stage Deterministic Argmax (+ increments d_pos_dev in CUDA Graph mode!)
            let n_blocks_arg = (NC_VOCAB as u32).div_ceil(1024); // 256
            {
                let mut p_l = self.logits_f32.ptr;
                let mut p_bv = self.argmax_vals.ptr;
                let mut p_bi = self.argmax_ids.ptr;
                let mut pv = NC_VOCAB as i32;
                let mut args: [*mut c_void; 4] = [
                    (&mut p_l as *mut CUdeviceptr).cast(),
                    (&mut p_bv as *mut CUdeviceptr).cast(),
                    (&mut p_bi as *mut CUdeviceptr).cast(),
                    (&mut pv as *mut i32).cast(),
                ];
                self.launch(
                    self.fns.argmax_stage1,
                    (n_blocks_arg, 1, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )?;
            }
            {
                let mut p_bv = self.argmax_vals.ptr;
                let mut p_bi = self.argmax_ids.ptr;
                let mut p_out = self.out_tok_dev.ptr;
                let mut p_dp = d_pos_ptr;
                let mut pn = n_blocks_arg as i32;
                let mut args: [*mut c_void; 5] = [
                    (&mut p_bv as *mut CUdeviceptr).cast(),
                    (&mut p_bi as *mut CUdeviceptr).cast(),
                    (&mut p_out as *mut CUdeviceptr).cast(),
                    (&mut p_dp as *mut CUdeviceptr).cast(),
                    (&mut pn as *mut i32).cast(),
                ];
                self.launch(
                    self.fns.argmax_stage2,
                    (1, 1, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )?;
            }
        }
        Ok(false)
    }

    /// Execute one token forward pass through all 40 blocks, updating GDP recurrent states and
    /// DSA KV/Indexer caches at `self.pos`. If `compute_logits` is true, runs final readout +
    /// full-vocab FP32 LM head + deterministic argmax and returns `Some(next_token_id)` with
    /// `self.logits_valid = true`.
    pub fn forward_token(
        &mut self,
        token_id: u32,
        compute_logits: bool,
    ) -> Result<Option<u32>, String> {
        if !nc_decode_pos_valid_1387_ir(self.pos as u64, self.max_ctx as u64) {
            return Err(format!(
                "context length {} exceeded max_ctx {}",
                self.pos, self.max_ctx
            ));
        }
        if self.is_offloaded() {
            return self.forward_token_offloaded(token_id, compute_logits);
        }
        let proj_mode = if compute_logits {
            NcOutputProjMode::FullLogits
        } else {
            NcOutputProjMode::None
        };
        let used_ch = self.record_single_token_on_stream(
            self.ctx.compute_stream,
            false,
            token_id,
            self.pos,
            proj_mode,
        )?;
        self.bump_gpu_state_gen();
        self.pos += 1;
        self.logits_valid = nc_logits_valid_after_single_step_1398_ir(proj_mode.to_u64(), used_ch);
        if nc_mtp_skip_logits_1387_ir(compute_logits) {
            return Ok(None);
        }
        self.diag_full_vocab_steps += 1;
        self.ctx.sync_compute()?;
        let mut out_bytes = [0u8; 4];
        self.out_tok_dev.copy_to_host_bytes(&mut out_bytes)?;
        Ok(Some(u32::from_le_bytes(out_bytes)))
    }

    /// Issue `#1398`: Internal single-token forward pass for greedy ID-only consumers
    /// (`decode_streaming` outside CUDA Graph and `decode_mtp_streaming` solo fallback).
    /// Keeps `use_dev_state = false` (preserving long-context DSA Top-2048 indexer) while
    /// allowing resident `CertHead` with `d_pos_dev_ptr = 0`, host `self.pos += 1`, and
    /// fail-closed `self.logits_valid = false`.
    pub(crate) fn forward_token_greedy_id_only(&mut self, token_id: u32) -> Result<u32, String> {
        if !nc_decode_pos_valid_1387_ir(self.pos as u64, self.max_ctx as u64) {
            return Err(format!(
                "context length {} exceeded max_ctx {}",
                self.pos, self.max_ctx
            ));
        }
        if self.is_offloaded() {
            let tok = self
                .forward_token_offloaded(token_id, true)?
                .ok_or_else(|| "missing offloaded decode token".to_string())?;
            self.logits_valid = nc_logits_valid_after_single_step_1398_ir(
                NcOutputProjMode::GreedyIdOnly.to_u64(),
                false,
            );
            return Ok(tok);
        }
        let proj_mode = NcOutputProjMode::GreedyIdOnly;
        let used_ch = self.record_single_token_on_stream(
            self.ctx.compute_stream,
            false,
            token_id,
            self.pos,
            proj_mode,
        )?;
        self.bump_gpu_state_gen();
        self.pos += 1;
        self.logits_valid = nc_logits_valid_after_single_step_1398_ir(proj_mode.to_u64(), used_ch);
        if used_ch {
            self.diag_non_graph_cert_head_steps += 1;
        } else {
            self.diag_full_vocab_steps += 1;
        }
        self.ctx.sync_compute()?;
        let mut out_bytes = [0u8; 4];
        self.out_tok_dev.copy_to_host_bytes(&mut out_bytes)?;
        Ok(u32::from_le_bytes(out_bytes))
    }

    /// Single-token forward pass for 24–32 GB Offloaded MoE (`RTX PRO 4500 32GB`), supporting
    /// clean `A-B-B-A` comparison between:
    /// - `NcOffloadSchedule::SerialPostMixer` (Arm A: Mixer -> Router -> H2D stall -> Routed -> Shared)
    /// - `NcOffloadSchedule::ExactRouterLookahead` (Arm B: Early Exact Router on pre-mixer `shortcut_buf`
    ///   BEFORE Mixer -> async D2H 40 B -> overlap Clock-LFU + split `w1`/`w2` `h2d_stream` DMA
    ///   behind BOTH GDP/DSA Mixer AND Shared Expert — `100% 0-ULP` bit-exact with `72 GB` On-VRAM!).
    pub(crate) fn forward_token_offloaded(
        &mut self,
        token_id: u32,
        compute_logits: bool,
    ) -> Result<Option<u32>, String> {
        let stream = self.ctx.compute_stream;
        let pos_imm = self.pos;
        let seq_len = pos_imm + 1;
        let schedule = self
            .offload_rt
            .as_ref()
            .map(|r| r.schedule)
            .unwrap_or(NcOffloadSchedule::ExactRouterLookahead);
        let lookahead = schedule == NcOffloadSchedule::ExactRouterLookahead;

        unsafe {
            // 1. Embedding -> 3 Wide Residual streams
            {
                let mut p_emb = self.tok_embd.dev_ptr();
                let mut p_dtok: CUdeviceptr = 0;
                let mut tid_val = token_id;
                let mut p_str = self.streams_buf.ptr;
                let mut args: [*mut c_void; 4] = [
                    (&mut p_emb as *mut CUdeviceptr).cast(),
                    (&mut p_dtok as *mut CUdeviceptr).cast(),
                    (&mut tid_val as *mut u32).cast(),
                    (&mut p_str as *mut CUdeviceptr).cast(),
                ];
                self.launch(
                    self.fns.embed_wide_init,
                    ((NC_DIM as u32).div_ceil(256), 1, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )?;
            }
            // 1b. Block 0 initial read
            {
                let b0 = &self.blocks[0];
                let mut p_str = self.streams_buf.ptr;
                let mut rw0 = b0.attn_conn.read_w[0];
                let mut rw1 = b0.attn_conn.read_w[1];
                let mut rw2 = b0.attn_conn.read_w[2];
                let mut p_nw = b0.attn_norm_w.ptr;
                let mut p_o = self.x_buf.ptr;
                let mut eps = NC_EPS_RMS;
                let mut pb = 1i32;
                let mut args: [*mut c_void; 8] = [
                    (&mut p_str as *mut CUdeviceptr).cast(),
                    (&mut rw0 as *mut f32).cast(),
                    (&mut rw1 as *mut f32).cast(),
                    (&mut rw2 as *mut f32).cast(),
                    (&mut p_nw as *mut CUdeviceptr).cast(),
                    (&mut p_o as *mut CUdeviceptr).cast(),
                    (&mut eps as *mut f32).cast(),
                    (&mut pb as *mut i32).cast(),
                ];
                self.launch(
                    self.fns.wide_read_rmsnorm,
                    (1, 1, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )?;
            }

            let n_blocks = self.blocks.len().min(NC_NUM_BLOCKS_SSOT);
            let mut moe_ring_idx = 0usize;
            for bi in 0..n_blocks.min(NC_NUM_BLOCKS_SSOT) {
                // Arm B (`ExactRouterLookahead`): fire Exact MoE Router BEFORE GDP/DSA mixer!
                // `shortcut_buf` is ALREADY populated from block `bi - 1` (zero data dependency!).
                let mut lookahead_fired = false;
                if lookahead {
                    if let FfnGpu::Moe(ref moe) = self.blocks[bi].ffn {
                        if nc_offload_lookahead_active_1387_ir(
                            lookahead,
                            moe.experts.is_offloaded(),
                        ) {
                            self.launch_bf16_gemv(
                                moe.w_gate_down.ptr,
                                self.shortcut_buf.ptr,
                                self.moe_gate_down.ptr,
                                (NC_MOE_EXPERTS + NC_MOE_LATENT) as i32,
                                NC_DIM as i32,
                                1,
                                0,
                                stream,
                            )?;
                            {
                                let mut p_log = self.moe_gate_down.ptr;
                                let mut p_rb = moe.router_biases.ptr;
                                let mut p_ids = self.moe_top_ids.ptr;
                                let mut p_ws = self.moe_top_weights.ptr;
                                let mut args: [*mut c_void; 4] = [
                                    (&mut p_log as *mut CUdeviceptr).cast(),
                                    (&mut p_rb as *mut CUdeviceptr).cast(),
                                    (&mut p_ids as *mut CUdeviceptr).cast(),
                                    (&mut p_ws as *mut CUdeviceptr).cast(),
                                ];
                                self.launch(
                                    self.fns.moe_router_topk10,
                                    (1, 1, 1),
                                    (NC_MOE_EXPERTS as u32, 1, 1),
                                    &mut args,
                                    stream,
                                )?;
                            }
                            if let Some(ref rt) = self.offload_rt {
                                rt.enqueue_router_dtoh_hybrid_async(
                                    self.moe_top_ids.ptr,
                                    self.moe_top_weights.ptr,
                                    self.moe_gate_down.ptr,
                                    1,
                                    stream,
                                )?;
                            }
                            lookahead_fired = true;
                        }
                    }
                }

                // 2a. Mixer: GDP (M) or DSA (*) — runs on `compute_stream` while router D2H lands!
                match &self.blocks[bi].mixer {
                    MixerGpu::Gdp(gdp) => {
                        self.launch_linear_gemv(
                            gdp.w_in.as_ptr(),
                            self.x_buf.ptr,
                            self.gdp_in_buf.ptr,
                            NC_GDP_IN_ROWS as i32,
                            NC_DIM as i32,
                            1,
                            0,
                            stream,
                        )?;
                        {
                            let mut p_raw = self.gdp_in_buf.ptr;
                            let mut p_cw = gdp.conv_w.ptr;
                            let mut p_cs = self.gdp_conv_states[gdp.gdp_idx].ptr;
                            let mut p_co = self.gdp_conv_out.ptr;
                            let mut args: [*mut c_void; 4] = [
                                (&mut p_raw as *mut CUdeviceptr).cast(),
                                (&mut p_cw as *mut CUdeviceptr).cast(),
                                (&mut p_cs as *mut CUdeviceptr).cast(),
                                (&mut p_co as *mut CUdeviceptr).cast(),
                            ];
                            self.launch(
                                self.fns.gdp_conv_silu_step,
                                ((NC_GDP_CONV_CH as u32).div_ceil(256), 1, 1),
                                (256, 1, 1),
                                &mut args,
                                stream,
                            )?;
                        }
                        {
                            let mut p_co = self.gdp_conv_out.ptr;
                            let mut p_gate = self.gdp_in_buf.ptr + (NC_GDP_CONV_CH * 4) as u64;
                            let mut p_beta = p_gate + (NC_GDP_V_TOTAL * 4) as u64;
                            let mut p_dec = p_beta + (NC_GDP_HEADS * NC_GDP_R * 4) as u64;
                            let mut p_nea = gdp.neg_exp_a.ptr;
                            let mut p_dtb = gdp.dt_bias.ptr;
                            let mut p_onw = gdp.o_norm_w.ptr;
                            let mut p_st = self.gdp_states[gdp.gdp_idx].ptr;
                            let mut p_out = self.gdp_out_bf16.ptr;
                            let mut eps = NC_EPS_RMS;
                            let mut args: [*mut c_void; 10] = [
                                (&mut p_co as *mut CUdeviceptr).cast(),
                                (&mut p_gate as *mut CUdeviceptr).cast(),
                                (&mut p_beta as *mut CUdeviceptr).cast(),
                                (&mut p_dec as *mut CUdeviceptr).cast(),
                                (&mut p_nea as *mut CUdeviceptr).cast(),
                                (&mut p_dtb as *mut CUdeviceptr).cast(),
                                (&mut p_onw as *mut CUdeviceptr).cast(),
                                (&mut p_st as *mut CUdeviceptr).cast(),
                                (&mut p_out as *mut CUdeviceptr).cast(),
                                (&mut eps as *mut f32).cast(),
                            ];
                            self.launch(
                                self.fns.gdp_householder3_step,
                                (NC_GDP_HEADS as u32, 1, 1),
                                (512, 1, 1),
                                &mut args,
                                stream,
                            )?;
                        }
                        self.launch_linear_gemv(
                            gdp.wo.as_ptr(),
                            self.gdp_out_bf16.ptr,
                            self.update_buf.ptr,
                            NC_DIM as i32,
                            NC_GDP_V_TOTAL as i32,
                            1,
                            0,
                            stream,
                        )?;
                    }
                    MixerGpu::Dsa(dsa) => {
                        self.launch_linear_gemv(
                            dsa.w_qkv.as_ptr(),
                            self.x_buf.ptr,
                            self.dsa_qkv_buf.ptr,
                            (NC_DSA_HEADS * NC_DSA_HEAD_DIM + 512) as i32,
                            NC_DIM as i32,
                            1,
                            0,
                            stream,
                        )?;
                        self.launch_bf16_gemv(
                            dsa.idx_wk.ptr,
                            self.x_buf.ptr,
                            self.idx_k_raw.ptr,
                            NC_DSA_IDX_DIM as i32,
                            NC_DIM as i32,
                            1,
                            0,
                            stream,
                        )?;
                        self.launch_dsa_kv_store_raw(
                            &self.dsa_kv[dsa.dsa_idx],
                            dsa,
                            self.dsa_qkv_buf.ptr,
                            self.idx_k_raw.ptr,
                            0,
                            pos_imm,
                            1,
                            stream,
                        )?;
                        let (topk_ptr, n_attend) = if nc_dsa_use_topk_1387_ir(seq_len as u64) {
                            self.launch_dsa_indexer_single_decode_raw(
                                &self.dsa_kv[dsa.dsa_idx],
                                dsa,
                                self.x_buf.ptr,
                                seq_len,
                                stream,
                            )?
                        } else {
                            (0u64, seq_len as i32)
                        };
                        self.launch_dsa_mqa_decode_raw(
                            &self.dsa_kv[dsa.dsa_idx],
                            self.dsa_qkv_buf.ptr,
                            topk_ptr,
                            self.dsa_out_bf16.ptr,
                            0,
                            n_attend,
                            NC_DSA_SPLIT_KV as i32,
                            stream,
                        )?;
                        self.launch_linear_gemv(
                            dsa.wo.as_ptr(),
                            self.dsa_out_bf16.ptr,
                            self.update_buf.ptr,
                            NC_DIM as i32,
                            (NC_DSA_HEADS * NC_DSA_HEAD_DIM) as i32,
                            1,
                            0,
                            stream,
                        )?;
                    }
                }

                // 2b. FFN (None / Dense / Offloaded Shortcut MoE)
                let attn_conn = self.blocks[bi].attn_conn;
                let post_conn = match self.blocks[bi].ffn {
                    FfnGpu::None => attn_conn,
                    FfnGpu::Dense(ref dense) => {
                        let d_conn = dense.conn;
                        let nw = dense.norm_w.ptr;
                        let w1 = dense.w1.as_ptr();
                        let w2 = dense.w2.as_ptr();
                        self.launch_wide_write_and_read(
                            attn_conn,
                            d_conn.read_w,
                            nw,
                            self.x_buf.ptr,
                            stream,
                        )?;
                        self.launch_linear_gemv(
                            w1,
                            self.x_buf.ptr,
                            self.dense_mid_bf16.ptr,
                            NC_HIDDEN_DIM as i32,
                            NC_DIM as i32,
                            1,
                            3,
                            stream,
                        )?;
                        self.launch_linear_gemv(
                            w2,
                            self.dense_mid_bf16.ptr,
                            self.update_buf.ptr,
                            NC_DIM as i32,
                            NC_HIDDEN_DIM as i32,
                            1,
                            0,
                            stream,
                        )?;
                        d_conn
                    }
                    FfnGpu::Moe(_) => {
                        let (m_conn, m_norm_w, m_w_gd, m_rb, m_rnw, m_rup, m_sw1, m_sw2, m_ptrs) =
                            if let FfnGpu::Moe(ref moe) = self.blocks[bi].ffn {
                                (
                                    moe.conn,
                                    moe.norm_w.ptr,
                                    moe.w_gate_down.ptr,
                                    moe.router_biases.ptr,
                                    moe.routed_norm_w.ptr,
                                    moe.routed_up_proj.as_ptr(),
                                    moe.shared_w1.as_ptr(),
                                    moe.shared_w2.as_ptr(),
                                    moe.experts.dev_ptrs(),
                                )
                            } else {
                                unreachable!()
                            };

                        // Fused attn write + MoE shared FFN read!
                        self.launch_wide_write_and_read(
                            attn_conn,
                            m_conn.read_w,
                            m_norm_w,
                            self.x_buf.ptr,
                            stream,
                        )?;

                        if lookahead_fired {
                            // Arm B (`ExactRouterLookahead`): enqueue Shared Expert IMMEDIATELY on
                            // `compute_stream` BEFORE waiting on H2D so DMA overlaps BOTH Mixer + Shared!
                            self.launch_linear_gemv(
                                m_sw1,
                                self.x_buf.ptr,
                                self.dense_mid_bf16.ptr,
                                NC_MOE_HIDDEN as i32,
                                NC_DIM as i32,
                                1,
                                3,
                                stream,
                            )?;
                            self.launch_linear_gemv(
                                m_sw2,
                                self.dense_mid_bf16.ptr,
                                self.update_buf.ptr,
                                NC_DIM as i32,
                                NC_MOE_HIDDEN as i32,
                                1,
                                0,
                                stream,
                            )?;
                            // Resolve Clock-LFU / Hybrid CPU cold-MoE & overlap with GPU!
                            let ring_slot = moe_ring_idx;
                            moe_ring_idx += 1;
                            let mut plan = NcMoeResolvePlan {
                                had_blocking_dma: false,
                                gpu_uniq_cnt: NC_MOE_TOPK,
                                gpu_resident_cnt: 0,
                                gpu_promoted_cnt: NC_MOE_TOPK,
                                has_cpu_work: false,
                                cpu_accum_dev_ptr: 0,
                            };
                            if let (Some(ref mut rt), FfnGpu::Moe(ref mut moe)) =
                                (&mut self.offload_rt, &mut self.blocks[bi].ffn)
                            {
                                if let NcExpertStorage::Offloaded(ref mut off) = moe.experts {
                                    plan = rt.resolve_hybrid_or_h2d(off, 1, ring_slot, stream)?;
                                }
                            }
                            let split_resident_first = nc_dual_split_should_split_1319_ir(
                                plan.had_blocking_dma,
                                true,
                                plan.gpu_resident_cnt as u64,
                                plan.gpu_promoted_cnt as u64,
                            );
                            if nc_offload_wait_dma_before_moe_1387_ir(
                                plan.had_blocking_dma,
                                split_resident_first,
                            ) {
                                if let Some(ref rt) = self.offload_rt {
                                    rt.wait_w1_on_compute(stream)?;
                                }
                            }
                            let (ids_ptr, uid_ptr, umk_ptr, usl_ptr) = self
                                .offload_rt
                                .as_ref()
                                .map(|r| {
                                    (
                                        r.d_slot_ids.ptr,
                                        r.d_uniq_ids_ptr(),
                                        r.d_uniq_mask_ptr(),
                                        r.d_uniq_slots_ptr(),
                                    )
                                })
                                .unwrap_or((
                                    self.moe_top_ids.ptr,
                                    self.moe_uniq_ids.ptr,
                                    self.moe_uniq_mask.ptr,
                                    self.moe_uniq_slots.ptr,
                                ));
                            if split_resident_first {
                                // `#1319`: Run already-resident experts (W1 -> W2) immediately while PCIe H2D is in flight!
                                let h_cnt = plan.gpu_resident_cnt;
                                let d_cnt = plan.gpu_promoted_cnt;
                                let off_b =
                                    nc_dual_split_promoted_byte_offset_1319_ir(h_cnt as u64);
                                {
                                    let mut p_w1 = m_ptrs.0;
                                    let mut p_s1 = m_ptrs.1;
                                    let mut p_s2 = m_ptrs.2;
                                    let mut p_gd = self.moe_gate_down.ptr;
                                    let mut p_uid = uid_ptr;
                                    let mut p_umk = umk_ptr;
                                    let mut p_usl = usl_ptr;
                                    let mut p_mid = self.moe_mid_f16.ptr;
                                    let mut args: [*mut c_void; 8] = [
                                        (&mut p_w1 as *mut CUdeviceptr).cast(),
                                        (&mut p_s1 as *mut CUdeviceptr).cast(),
                                        (&mut p_s2 as *mut CUdeviceptr).cast(),
                                        (&mut p_gd as *mut CUdeviceptr).cast(),
                                        (&mut p_uid as *mut CUdeviceptr).cast(),
                                        (&mut p_umk as *mut CUdeviceptr).cast(),
                                        (&mut p_usl as *mut CUdeviceptr).cast(),
                                        (&mut p_mid as *mut CUdeviceptr).cast(),
                                    ];
                                    self.launch(
                                        self.fns.moe_nvfp4_w1_dedup_b,
                                        ((NC_MOE_HIDDEN as u32) / 8, h_cnt as u32, 1),
                                        (128, 1, 1),
                                        &mut args,
                                        stream,
                                    )?;
                                }
                                {
                                    let mut p_w2 = m_ptrs.3;
                                    let mut p_s1 = m_ptrs.4;
                                    let mut p_s2 = m_ptrs.5;
                                    let mut p_mid = self.moe_mid_f16.ptr;
                                    let mut p_uid = uid_ptr;
                                    let mut p_umk = umk_ptr;
                                    let mut p_usl = usl_ptr;
                                    let mut p_ws = self.moe_top_weights.ptr;
                                    let mut p_part = self.moe_w2_part_f32.ptr;
                                    let mut args: [*mut c_void; 9] = [
                                        (&mut p_w2 as *mut CUdeviceptr).cast(),
                                        (&mut p_s1 as *mut CUdeviceptr).cast(),
                                        (&mut p_s2 as *mut CUdeviceptr).cast(),
                                        (&mut p_mid as *mut CUdeviceptr).cast(),
                                        (&mut p_uid as *mut CUdeviceptr).cast(),
                                        (&mut p_umk as *mut CUdeviceptr).cast(),
                                        (&mut p_usl as *mut CUdeviceptr).cast(),
                                        (&mut p_ws as *mut CUdeviceptr).cast(),
                                        (&mut p_part as *mut CUdeviceptr).cast(),
                                    ];
                                    self.launch_smem(
                                        self.fns.moe_nvfp4_w2_dedup_b,
                                        ((NC_MOE_LATENT as u32) / 8, h_cnt as u32, 1),
                                        (256, 1, 1),
                                        8192,
                                        &mut args,
                                        stream,
                                    )?;
                                }
                                if let Some(ref rt) = self.offload_rt {
                                    rt.wait_w1_on_compute(stream)?;
                                }
                                {
                                    let mut p_w1 = m_ptrs.0;
                                    let mut p_s1 = m_ptrs.1;
                                    let mut p_s2 = m_ptrs.2;
                                    let mut p_gd = self.moe_gate_down.ptr;
                                    let mut p_uid = uid_ptr + off_b;
                                    let mut p_umk = umk_ptr + off_b;
                                    let mut p_usl = usl_ptr + off_b;
                                    let mut p_mid = self.moe_mid_f16.ptr;
                                    let mut args: [*mut c_void; 8] = [
                                        (&mut p_w1 as *mut CUdeviceptr).cast(),
                                        (&mut p_s1 as *mut CUdeviceptr).cast(),
                                        (&mut p_s2 as *mut CUdeviceptr).cast(),
                                        (&mut p_gd as *mut CUdeviceptr).cast(),
                                        (&mut p_uid as *mut CUdeviceptr).cast(),
                                        (&mut p_umk as *mut CUdeviceptr).cast(),
                                        (&mut p_usl as *mut CUdeviceptr).cast(),
                                        (&mut p_mid as *mut CUdeviceptr).cast(),
                                    ];
                                    self.launch(
                                        self.fns.moe_nvfp4_w1_dedup_b,
                                        ((NC_MOE_HIDDEN as u32) / 8, d_cnt as u32, 1),
                                        (128, 1, 1),
                                        &mut args,
                                        stream,
                                    )?;
                                }
                                if let Some(ref rt) = self.offload_rt {
                                    rt.wait_w2_on_compute(stream)?;
                                }
                                {
                                    let mut p_w2 = m_ptrs.3;
                                    let mut p_s1 = m_ptrs.4;
                                    let mut p_s2 = m_ptrs.5;
                                    let mut p_mid = self.moe_mid_f16.ptr;
                                    let mut p_uid = uid_ptr + off_b;
                                    let mut p_umk = umk_ptr + off_b;
                                    let mut p_usl = usl_ptr + off_b;
                                    let mut p_ws = self.moe_top_weights.ptr;
                                    let mut p_part = self.moe_w2_part_f32.ptr;
                                    let mut args: [*mut c_void; 9] = [
                                        (&mut p_w2 as *mut CUdeviceptr).cast(),
                                        (&mut p_s1 as *mut CUdeviceptr).cast(),
                                        (&mut p_s2 as *mut CUdeviceptr).cast(),
                                        (&mut p_mid as *mut CUdeviceptr).cast(),
                                        (&mut p_uid as *mut CUdeviceptr).cast(),
                                        (&mut p_umk as *mut CUdeviceptr).cast(),
                                        (&mut p_usl as *mut CUdeviceptr).cast(),
                                        (&mut p_ws as *mut CUdeviceptr).cast(),
                                        (&mut p_part as *mut CUdeviceptr).cast(),
                                    ];
                                    self.launch_smem(
                                        self.fns.moe_nvfp4_w2_dedup_b,
                                        ((NC_MOE_LATENT as u32) / 8, d_cnt as u32, 1),
                                        (256, 1, 1),
                                        8192,
                                        &mut args,
                                        stream,
                                    )?;
                                }
                            } else if nc_offload_has_gpu_work_1387_ir(plan.gpu_uniq_cnt as u64) {
                                // Routed W1 (overlaps with CPU cold-expert spin-pool OR remaining W2 H2D!)
                                {
                                    let mut p_w1 = m_ptrs.0;
                                    let mut p_s1 = m_ptrs.1;
                                    let mut p_s2 = m_ptrs.2;
                                    let mut p_gd = self.moe_gate_down.ptr;
                                    let mut p_uid = uid_ptr;
                                    let mut p_umk = umk_ptr;
                                    let mut p_usl = usl_ptr;
                                    let mut p_mid = self.moe_mid_f16.ptr;
                                    let mut args: [*mut c_void; 8] = [
                                        (&mut p_w1 as *mut CUdeviceptr).cast(),
                                        (&mut p_s1 as *mut CUdeviceptr).cast(),
                                        (&mut p_s2 as *mut CUdeviceptr).cast(),
                                        (&mut p_gd as *mut CUdeviceptr).cast(),
                                        (&mut p_uid as *mut CUdeviceptr).cast(),
                                        (&mut p_umk as *mut CUdeviceptr).cast(),
                                        (&mut p_usl as *mut CUdeviceptr).cast(),
                                        (&mut p_mid as *mut CUdeviceptr).cast(),
                                    ];
                                    self.launch(
                                        self.fns.moe_nvfp4_w1_dedup_b,
                                        ((NC_MOE_HIDDEN as u32) / 8, plan.gpu_uniq_cnt as u32, 1),
                                        (128, 1, 1),
                                        &mut args,
                                        stream,
                                    )?;
                                }
                                if nc_offload_wait_dma_before_moe_1387_ir(
                                    plan.had_blocking_dma,
                                    false,
                                ) {
                                    if let Some(ref rt) = self.offload_rt {
                                        rt.wait_w2_on_compute(stream)?;
                                    }
                                }
                                {
                                    let mut p_w2 = m_ptrs.3;
                                    let mut p_s1 = m_ptrs.4;
                                    let mut p_s2 = m_ptrs.5;
                                    let mut p_mid = self.moe_mid_f16.ptr;
                                    let mut p_uid = uid_ptr;
                                    let mut p_umk = umk_ptr;
                                    let mut p_usl = usl_ptr;
                                    let mut p_ws = self.moe_top_weights.ptr;
                                    let mut p_part = self.moe_w2_part_f32.ptr;
                                    let mut args: [*mut c_void; 9] = [
                                        (&mut p_w2 as *mut CUdeviceptr).cast(),
                                        (&mut p_s1 as *mut CUdeviceptr).cast(),
                                        (&mut p_s2 as *mut CUdeviceptr).cast(),
                                        (&mut p_mid as *mut CUdeviceptr).cast(),
                                        (&mut p_uid as *mut CUdeviceptr).cast(),
                                        (&mut p_umk as *mut CUdeviceptr).cast(),
                                        (&mut p_usl as *mut CUdeviceptr).cast(),
                                        (&mut p_ws as *mut CUdeviceptr).cast(),
                                        (&mut p_part as *mut CUdeviceptr).cast(),
                                    ];
                                    self.launch_smem(
                                        self.fns.moe_nvfp4_w2_dedup_b,
                                        ((NC_MOE_LATENT as u32) / 8, plan.gpu_uniq_cnt as u32, 1),
                                        (256, 1, 1),
                                        8192,
                                        &mut args,
                                        stream,
                                    )?;
                                }
                            }
                            if let (Some(ref mut rt), FfnGpu::Moe(ref mut moe)) =
                                (&mut self.offload_rt, &mut self.blocks[bi].ffn)
                            {
                                if let NcExpertStorage::Offloaded(ref mut off) = moe.experts {
                                    rt.enqueue_bg_promote_after_moe(off, stream)?;
                                }
                                if plan.has_cpu_work {
                                    rt.join_cpu_cold_moe();
                                }
                            }
                            if plan.has_cpu_work {
                                let mut p_part = self.moe_w2_part_f32.ptr;
                                let mut p_sids = ids_ptr;
                                let mut p_cpu = plan.cpu_accum_dev_ptr;
                                let mut p_nw = m_rnw;
                                let mut p_dst = self.moe_out_lat_bf16.ptr;
                                let mut eps = NC_EPS_RMS;
                                let mut pb = 1i32;
                                let mut args: [*mut c_void; 7] = [
                                    (&mut p_part as *mut CUdeviceptr).cast(),
                                    (&mut p_sids as *mut CUdeviceptr).cast(),
                                    (&mut p_cpu as *mut CUdeviceptr).cast(),
                                    (&mut p_nw as *mut CUdeviceptr).cast(),
                                    (&mut p_dst as *mut CUdeviceptr).cast(),
                                    (&mut eps as *mut f32).cast(),
                                    (&mut pb as *mut i32).cast(),
                                ];
                                self.launch(
                                    self.fns.moe_w2_reduce_rmsnorm_768_hybrid_batch,
                                    (1, 1, 1),
                                    (256, 1, 1),
                                    &mut args,
                                    stream,
                                )?;
                            } else {
                                let mut p_part = self.moe_w2_part_f32.ptr;
                                let mut p_nw = m_rnw;
                                let mut p_dst = self.moe_out_lat_bf16.ptr;
                                let mut eps = NC_EPS_RMS;
                                let mut args: [*mut c_void; 4] = [
                                    (&mut p_part as *mut CUdeviceptr).cast(),
                                    (&mut p_nw as *mut CUdeviceptr).cast(),
                                    (&mut p_dst as *mut CUdeviceptr).cast(),
                                    (&mut eps as *mut f32).cast(),
                                ];
                                self.launch(
                                    self.fns.moe_w2_reduce_rmsnorm_768,
                                    (1, 1, 1),
                                    (256, 1, 1),
                                    &mut args,
                                    stream,
                                )?;
                            }
                            self.launch_linear_gemv(
                                m_rup,
                                self.moe_out_lat_bf16.ptr,
                                self.update_buf.ptr,
                                NC_DIM as i32,
                                NC_MOE_LATENT as i32,
                                1,
                                1,
                                stream,
                            )?;
                        } else {
                            // Arm A (`SerialPostMixer` Baseline): post-mixer router -> sync H2D stall -> routed -> shared!
                            self.launch_bf16_gemv(
                                m_w_gd,
                                self.shortcut_buf.ptr,
                                self.moe_gate_down.ptr,
                                (NC_MOE_EXPERTS + NC_MOE_LATENT) as i32,
                                NC_DIM as i32,
                                1,
                                0,
                                stream,
                            )?;
                            {
                                let mut p_log = self.moe_gate_down.ptr;
                                let mut p_rb = m_rb;
                                let mut p_ids = self.moe_top_ids.ptr;
                                let mut p_ws = self.moe_top_weights.ptr;
                                let mut args: [*mut c_void; 4] = [
                                    (&mut p_log as *mut CUdeviceptr).cast(),
                                    (&mut p_rb as *mut CUdeviceptr).cast(),
                                    (&mut p_ids as *mut CUdeviceptr).cast(),
                                    (&mut p_ws as *mut CUdeviceptr).cast(),
                                ];
                                self.launch(
                                    self.fns.moe_router_topk10,
                                    (1, 1, 1),
                                    (NC_MOE_EXPERTS as u32, 1, 1),
                                    &mut args,
                                    stream,
                                )?;
                            }
                            if let (Some(ref mut rt), FfnGpu::Moe(ref mut moe)) =
                                (&mut self.offload_rt, &mut self.blocks[bi].ffn)
                            {
                                if let NcExpertStorage::Offloaded(ref mut off) = moe.experts {
                                    rt.enqueue_router_dtoh_async(self.moe_top_ids.ptr, 1, stream)?;
                                    if rt.resolve_and_enqueue_h2d(off, 1, stream)? {
                                        // Serial baseline waits for full H2D before routed compute
                                        rt.wait_w2_on_compute(stream)?;
                                    }
                                }
                            }
                            let ids_ptr = self
                                .offload_rt
                                .as_ref()
                                .map(|r| r.d_slot_ids.ptr)
                                .unwrap_or(self.moe_top_ids.ptr);
                            {
                                let mut p_w1 = m_ptrs.0;
                                let mut p_s1 = m_ptrs.1;
                                let mut p_s2 = m_ptrs.2;
                                let mut p_x = self.moe_gate_down.ptr + (NC_MOE_EXPERTS * 4) as u64;
                                let mut p_ids = ids_ptr;
                                let mut p_mid = self.moe_mid_f16.ptr;
                                let mut args: [*mut c_void; 6] = [
                                    (&mut p_w1 as *mut CUdeviceptr).cast(),
                                    (&mut p_s1 as *mut CUdeviceptr).cast(),
                                    (&mut p_s2 as *mut CUdeviceptr).cast(),
                                    (&mut p_x as *mut CUdeviceptr).cast(),
                                    (&mut p_ids as *mut CUdeviceptr).cast(),
                                    (&mut p_mid as *mut CUdeviceptr).cast(),
                                ];
                                self.launch(
                                    self.fns.moe_nvfp4_w1_clamped_relu2,
                                    ((NC_MOE_HIDDEN as u32) / 8, NC_MOE_TOPK as u32, 1),
                                    (128, 1, 1),
                                    &mut args,
                                    stream,
                                )?;
                            }
                            {
                                let mut p_w2 = m_ptrs.3;
                                let mut p_s1 = m_ptrs.4;
                                let mut p_s2 = m_ptrs.5;
                                let mut p_mid = self.moe_mid_f16.ptr;
                                let mut p_ids = ids_ptr;
                                let mut p_ws = self.moe_top_weights.ptr;
                                let mut p_part = self.moe_w2_part_f32.ptr;
                                let mut args: [*mut c_void; 7] = [
                                    (&mut p_w2 as *mut CUdeviceptr).cast(),
                                    (&mut p_s1 as *mut CUdeviceptr).cast(),
                                    (&mut p_s2 as *mut CUdeviceptr).cast(),
                                    (&mut p_mid as *mut CUdeviceptr).cast(),
                                    (&mut p_ids as *mut CUdeviceptr).cast(),
                                    (&mut p_ws as *mut CUdeviceptr).cast(),
                                    (&mut p_part as *mut CUdeviceptr).cast(),
                                ];
                                self.launch(
                                    self.fns.moe_nvfp4_w2_part,
                                    ((NC_MOE_LATENT as u32) / 8, NC_MOE_TOPK as u32, 1),
                                    (256, 1, 1),
                                    &mut args,
                                    stream,
                                )?;
                            }
                            {
                                let mut p_part = self.moe_w2_part_f32.ptr;
                                let mut p_nw = m_rnw;
                                let mut p_dst = self.moe_out_lat_bf16.ptr;
                                let mut eps = NC_EPS_RMS;
                                let mut args: [*mut c_void; 4] = [
                                    (&mut p_part as *mut CUdeviceptr).cast(),
                                    (&mut p_nw as *mut CUdeviceptr).cast(),
                                    (&mut p_dst as *mut CUdeviceptr).cast(),
                                    (&mut eps as *mut f32).cast(),
                                ];
                                self.launch(
                                    self.fns.moe_w2_reduce_rmsnorm_768,
                                    (1, 1, 1),
                                    (256, 1, 1),
                                    &mut args,
                                    stream,
                                )?;
                            }
                            self.launch_linear_gemv(
                                m_sw1,
                                self.x_buf.ptr,
                                self.dense_mid_bf16.ptr,
                                NC_MOE_HIDDEN as i32,
                                NC_DIM as i32,
                                1,
                                3,
                                stream,
                            )?;
                            self.launch_linear_gemv(
                                m_sw2,
                                self.dense_mid_bf16.ptr,
                                self.update_buf.ptr,
                                NC_DIM as i32,
                                NC_MOE_HIDDEN as i32,
                                1,
                                0,
                                stream,
                            )?;
                            self.launch_linear_gemv(
                                m_rup,
                                self.moe_out_lat_bf16.ptr,
                                self.update_buf.ptr,
                                NC_DIM as i32,
                                NC_MOE_LATENT as i32,
                                1,
                                1,
                                stream,
                            )?;
                        }
                        m_conn
                    }
                };

                // 2c. Fused write + next block read (or final readout with h_raw)
                if nc_block_has_next_1387_ir(bi as u64, n_blocks as u64) {
                    let next_blk = &self.blocks[bi + 1];
                    if let FfnGpu::Moe(ref next_moe) = next_blk.ffn {
                        self.launch_wide_write_and_read_dual(
                            post_conn,
                            next_blk.attn_conn.read_w,
                            next_blk.attn_norm_w.ptr,
                            self.x_buf.ptr,
                            next_moe.shortcut_read_w,
                            next_moe.shortcut_norm_w.ptr,
                            self.shortcut_buf.ptr,
                            stream,
                        )?;
                    } else {
                        self.launch_wide_write_and_read(
                            post_conn,
                            next_blk.attn_conn.read_w,
                            next_blk.attn_norm_w.ptr,
                            self.x_buf.ptr,
                            stream,
                        )?;
                    }
                } else {
                    let mut p_str = self.streams_buf.ptr;
                    let mut p_upd = self.update_buf.ptr;
                    let mut r0 = post_conn.ret_w[0];
                    let mut r1 = post_conn.ret_w[1];
                    let mut r2 = post_conn.ret_w[2];
                    let mut w0 = post_conn.write_w[0];
                    let mut w1 = post_conn.write_w[1];
                    let mut w2 = post_conn.write_w[2];
                    let mut rw0 = self.final_read_w[0];
                    let mut rw1 = self.final_read_w[1];
                    let mut rw2 = self.final_read_w[2];
                    let mut p_nw = self.final_norm_w.ptr;
                    let mut p_hr = self.last_h_raw_f32.ptr;
                    let mut p_o = self.x_buf.ptr;
                    let mut eps = NC_EPS_RMS;
                    let mut pb = 1i32;
                    let mut args: [*mut c_void; 16] = [
                        (&mut p_str as *mut CUdeviceptr).cast(),
                        (&mut p_upd as *mut CUdeviceptr).cast(),
                        (&mut r0 as *mut f32).cast(),
                        (&mut r1 as *mut f32).cast(),
                        (&mut r2 as *mut f32).cast(),
                        (&mut w0 as *mut f32).cast(),
                        (&mut w1 as *mut f32).cast(),
                        (&mut w2 as *mut f32).cast(),
                        (&mut rw0 as *mut f32).cast(),
                        (&mut rw1 as *mut f32).cast(),
                        (&mut rw2 as *mut f32).cast(),
                        (&mut p_nw as *mut CUdeviceptr).cast(),
                        (&mut p_hr as *mut CUdeviceptr).cast(),
                        (&mut p_o as *mut CUdeviceptr).cast(),
                        (&mut eps as *mut f32).cast(),
                        (&mut pb as *mut i32).cast(),
                    ];
                    self.launch(
                        self.fns.wide_write_read_final_with_h,
                        (1, 1, 1),
                        (256, 1, 1),
                        &mut args,
                        stream,
                    )?;
                }
            }

            self.bump_gpu_state_gen();
            self.pos += 1;
            if !compute_logits {
                self.logits_valid = false;
                return Ok(None);
            }
            self.launch_linear_gemv(
                self.output_weight.as_ptr(),
                self.x_buf.ptr,
                self.logits_f32.ptr,
                NC_VOCAB as i32,
                NC_DIM as i32,
                1,
                0,
                stream,
            )?;
            let n_blocks_arg = (NC_VOCAB as u32).div_ceil(1024);
            {
                let mut p_l = self.logits_f32.ptr;
                let mut p_bv = self.argmax_vals.ptr;
                let mut p_bi = self.argmax_ids.ptr;
                let mut pv = NC_VOCAB as i32;
                let mut args: [*mut c_void; 4] = [
                    (&mut p_l as *mut CUdeviceptr).cast(),
                    (&mut p_bv as *mut CUdeviceptr).cast(),
                    (&mut p_bi as *mut CUdeviceptr).cast(),
                    (&mut pv as *mut i32).cast(),
                ];
                self.launch(
                    self.fns.argmax_stage1,
                    (n_blocks_arg, 1, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )?;
            }
            {
                let mut p_bv = self.argmax_vals.ptr;
                let mut p_bi = self.argmax_ids.ptr;
                let mut p_out = self.out_tok_dev.ptr;
                let mut p_dp: CUdeviceptr = 0;
                let mut pn = n_blocks_arg as i32;
                let mut args: [*mut c_void; 5] = [
                    (&mut p_bv as *mut CUdeviceptr).cast(),
                    (&mut p_bi as *mut CUdeviceptr).cast(),
                    (&mut p_out as *mut CUdeviceptr).cast(),
                    (&mut p_dp as *mut CUdeviceptr).cast(),
                    (&mut pn as *mut i32).cast(),
                ];
                self.launch(
                    self.fns.argmax_stage2,
                    (1, 1, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )?;
            }
        }
        self.ctx.sync_compute()?;
        self.logits_valid = true;
        self.diag_full_vocab_steps += 1;
        let mut out_bytes = [0u8; 4];
        self.out_tok_dev.copy_to_host_bytes(&mut out_bytes)?;
        Ok(Some(u32::from_le_bytes(out_bytes)))
    }
}
