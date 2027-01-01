//! `SwaGqaDenseNvfp4Engine` 52-layer NVFP4 SWA/Global stream recording pipeline.

use super::*;

impl SwaGqaDenseNvfp4Engine {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_forward_on_stream_ex2(
        &self,
        stream: CUstream,
        b: usize,
        pos_base: i32, // >= 0 for prefill/verify chunk, -1 for device step_meta[1]
        tok_ids_ptr_opt: CUdeviceptr,
        run_lm_head: bool,
        advance_meta: i32,
        kv_slot: usize,
        batched_slots: bool,
        capture_df2_taps: bool,
        use_basin_stage: bool,
        prefill_kv_only: bool,
    ) -> Result<(), String> {
        self.record_forward_on_stream_ex3(
            stream,
            b,
            pos_base,
            tok_ids_ptr_opt,
            run_lm_head,
            advance_meta,
            kv_slot,
            if batched_slots { 1 } else { 0 },
            None,
            capture_df2_taps,
            use_basin_stage,
            prefill_kv_only,
            0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_forward_on_stream_ex3(
        &self,
        stream: CUstream,
        b: usize,
        pos_base: i32, // >= 0 for prefill/verify chunk, -1 for device step_meta[1]
        tok_ids_ptr_opt: CUdeviceptr,
        run_lm_head: bool,
        advance_meta: i32,
        kv_slot: usize,
        batched_block: usize, // 0 = single-slot, 1 = batched 1-tok/slot, 4/8/16 = batched DF2 verify
        batched_df2_splits: Option<(usize, usize)>, // `#1272`: precomputed `(splits_full, splits_swa)`
        capture_df2_taps: bool,
        use_basin_stage: bool,
        prefill_kv_only: bool,
        tree_meta_ptr_opt: CUdeviceptr,
    ) -> Result<(), String> {
        let batched_slots = batched_block > 0;
        let b_u32 = b as u32;
        // 1. Embed + weightless RMSNorm
        if let Some(ref alt) = self.alt_linear {
            if alt.has_native_head() {
                alt.record_native_embed_on_stream(
                    stream,
                    b,
                    self.step_meta.ptr,
                    tok_ids_ptr_opt,
                    self.h_buf.ptr,
                )?;
            } else {
                let mut w_ptr = self.embed_tokens.weight.ptr;
                let mut s_ptr = self.embed_tokens.scale.ptr;
                let mut sc2 = self.embed_tokens.scale2;
                let mut sm_ptr = self.step_meta.ptr;
                let mut tids_ptr: CUdeviceptr = tok_ids_ptr_opt;
                let mut h_ptr = self.h_buf.ptr;
                let mut params: [*mut c_void; 6] = [
                    (&mut w_ptr as *mut CUdeviceptr).cast(),
                    (&mut s_ptr as *mut CUdeviceptr).cast(),
                    (&mut sc2 as *mut f32).cast(),
                    (&mut sm_ptr as *mut CUdeviceptr).cast(),
                    (&mut tids_ptr as *mut CUdeviceptr).cast(),
                    (&mut h_ptr as *mut CUdeviceptr).cast(),
                ];
                unsafe {
                    check_cu(
                        (self.ctx.api.cuLaunchKernel)(
                            self.fns.embed_norm,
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
                        "mg_embed_norm_nvfp4",
                    )?;
                }
            }
        } else {
            let mut w_ptr = self.embed_tokens.weight.ptr;
            let mut s_ptr = self.embed_tokens.scale.ptr;
            let mut sc2 = self.embed_tokens.scale2;
            let mut sm_ptr = self.step_meta.ptr;
            let mut tids_ptr: CUdeviceptr = tok_ids_ptr_opt;
            let mut h_ptr = self.h_buf.ptr;
            let mut params: [*mut c_void; 6] = [
                (&mut w_ptr as *mut CUdeviceptr).cast(),
                (&mut s_ptr as *mut CUdeviceptr).cast(),
                (&mut sc2 as *mut f32).cast(),
                (&mut sm_ptr as *mut CUdeviceptr).cast(),
                (&mut tids_ptr as *mut CUdeviceptr).cast(),
                (&mut h_ptr as *mut CUdeviceptr).cast(),
            ];
            unsafe {
                check_cu(
                    (self.ctx.api.cuLaunchKernel)(
                        self.fns.embed_norm,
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
                    "mg_embed_norm_nvfp4",
                )?;
            }
        }

        // 2. 52 Dense Transformer Layers
        // Optimal Blackwell hybrid NVFP4 dispatch (cold-DRAM SOL verified):
        // - `B == 16` (`C=1` verify16): custom 2-term `b16` kernels hit 86-93% DRAM SOL (1,049-1,132 GB/s)
        //   and preserve full 2-term `avg_step`, while `lm_head` uses cuBLASLt (648 us = 1,167 GB/s)!
        // - `B = 32..64` (batched DF2 `C=2..16`): fused `qkvg_m32_b64` (288 CTAs, ~35 us vs 90 us 4x cuBLASLt!)
        //   + cuBLASLt for O_proj, Gate/Up (BF16), Down, and LMHead!
        // - `B >= 128` (prefill): full cuBLASLt for all projections including Q/K/V/G!
        let b_lt = mg_lt_pad16_v370_ir(b as u64) as u32;
        let use_lt = self.alt_linear.is_none()
            && mg_use_lt_forward_v370_ir(
                batched_slots,
                batched_block as u64,
                b as u64,
                self.chunk_cap as u64,
            )
            && self.cublaslt.is_some()
            && self.lt_ws.is_some()
            && self.layers[0].has_qkvg_swiz();
        let use_lt_qkvg = use_lt;
        let use_fused_norm_quant = mg_use_solo_w4a4_fused_1260_ir(b as u64);
        let solo_fused_norm_f16 = mg_is_single_row_1236_ir(b as u64)
            && self.alt_linear.is_none()
            && !use_fused_norm_quant;
        let mut solo_norm_ready = false;
        let solo_b16_exact = mg_solo_verify_b16_exact_1662_ir(
            batched_slots,
            pos_base < 0,
            b as u64,
            self.chunk_cap as u64,
        );
        let b_pad128 = b_u32.div_ceil(128) * 128;
        let qkvg_dim = MG_FUSED_QKVG_DIM_SSOT;
        let q_buf_ptr = self.qkvg_buf.ptr;
        let (k_buf_ptr, v_buf_ptr, gate_buf_ptr, qkvg_stride) = if use_lt_qkvg {
            (
                self.qkvg_buf.ptr + (MG_Q_DIM * 4) as u64,
                self.qkvg_buf.ptr + ((MG_Q_DIM + MG_KV_DIM) * 4) as u64,
                self.qkvg_buf.ptr + ((MG_Q_DIM + 2 * MG_KV_DIM) * 4) as u64,
                qkvg_dim as i32,
            )
        } else {
            (
                self.qkvg_buf.ptr + (self.chunk_cap * MG_Q_DIM * 4) as u64,
                self.qkvg_buf.ptr + (self.chunk_cap * (MG_Q_DIM + MG_KV_DIM) * 4) as u64,
                self.qkvg_buf.ptr + (self.chunk_cap * (MG_Q_DIM + 2 * MG_KV_DIM) * 4) as u64,
                0i32,
            )
        };

        // Plan A (#1293) + #1298: prime both async double-buffer staging slots before layer 0 so
        // PCIe H2D of the first 2 streaming offloaded layers (`R, R+1 < stream_end`) overlaps
        // completely with resident layers `0..R-1`. Pinned trailing layers (`stream_end..52`)
        // are NEVER re-transferred!
        let pinned_k = self.offload_stager.as_ref().map_or(0, |s| s.pinned_k());
        let stream_end =
            mg_basin_stage_stream_end_1298_ir(MG_LAYERS as u64, pinned_k as u64) as usize;
        if let Some(ref stager) = self.offload_stager {
            for k in 0..MG_OFFLOAD_STAGING_SLOTS_SSOT {
                let pre_l = self.resident_layers + k;
                if pre_l < stream_end {
                    if let Some(MgLayerWeightLoc::Offloaded(off)) = self.layers.get(pre_l) {
                        let slot = mg_offload_stage_slot_1293_ir(
                            pre_l as u64,
                            self.resident_layers as u64,
                        ) as usize;
                        stager.prefetch(off, slot)?;
                    }
                }
            }
        }

        for l in 0..MG_LAYERS {
            let layer_mode = mg_basin_stage_layer_mode_1298_ir(
                l as u64,
                self.resident_layers as u64,
                MG_LAYERS as u64,
                pinned_k as u64,
            );
            let (lw_opt, offload_slot) = if self.alt_linear.is_some() {
                (None, None)
            } else {
                match &self.layers[l] {
                    MgLayerWeightLoc::Resident(res) => (Some(res.as_view()), None),
                    MgLayerWeightLoc::Offloaded(off) => {
                        let stager = self
                            .offload_stager
                            .as_ref()
                            .ok_or("offload_stager missing for offloaded layer")?;
                        if layer_mode == 2 {
                            let base = stager.pinned_layer_ptr(l, stream)?;
                            (Some(off.view_in_stage(base)), None)
                        } else {
                            let slot = mg_offload_stage_slot_1293_ir(
                                l as u64,
                                self.resident_layers as u64,
                            ) as usize;
                            stager.wait_ready(stream, slot)?;
                            (
                                Some(off.view_in_stage(stager.active_stage_ptr(slot))),
                                Some(slot),
                            )
                        }
                    }
                }
            };
            // 2a + 2b. input_layernorm (CenteredRMSNorm) + Q, K, V, Gate projections
            if let Some(ref alt) = self.alt_linear {
                alt.record_qkvg_on_stream(
                    stream,
                    l,
                    b,
                    self.h_buf.ptr,
                    q_buf_ptr,
                    k_buf_ptr,
                    v_buf_ptr,
                    gate_buf_ptr,
                )?;
            } else if use_fused_norm_quant {
                let lw = lw_opt.unwrap();
                let mut x0w = self.x0_u8.ptr;
                let mut x0s = self.x0_sc.ptr;
                let mut x0g = self.x0_gs.ptr;
                // Issue #1248 / #1662: solo verify `B <= 32` keeps exact 2-term `x0 + x1` (`0-ULP == B=16`).
                let need_x1_qkvg = solo_b16_exact || !mg_is_w4a4_batch32_1236_ir(b as u64);
                let mut x1w: CUdeviceptr = if need_x1_qkvg { self.x1_u8.ptr } else { 0 };
                let mut x1s: CUdeviceptr = if need_x1_qkvg { self.x1_sc.ptr } else { 0 };
                let mut x1g: CUdeviceptr = if need_x1_qkvg { self.x1_gs.ptr } else { 0 };
                // Layer 0 runs input_ln + quant (+ swizzle if cuBLASLt); layers 1..51 reuse
                // the fused output produced by layer (l-1)'s `mg_post_norm_res_add_prenorm_quant`.
                if l == 0 {
                    let mut x_ptr = self.h_buf.ptr;
                    let mut w_ptr = lw.input_ln;
                    let mut eps = MG_EPS_NORM;
                    let mut qparams: [*mut c_void; 9] = [
                        (&mut x_ptr as *mut CUdeviceptr).cast(),
                        (&mut w_ptr as *mut CUdeviceptr).cast(),
                        (&mut eps as *mut f32).cast(),
                        (&mut x0w as *mut CUdeviceptr).cast(),
                        (&mut x0s as *mut CUdeviceptr).cast(),
                        (&mut x0g as *mut CUdeviceptr).cast(),
                        (&mut x1w as *mut CUdeviceptr).cast(),
                        (&mut x1s as *mut CUdeviceptr).cast(),
                        (&mut x1g as *mut CUdeviceptr).cast(),
                    ];
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuLaunchKernel)(
                                self.fns.rmsnorm_quant_2term,
                                1,
                                b_u32,
                                1,
                                256,
                                1,
                                1,
                                0,
                                stream,
                                qparams.as_mut_ptr(),
                                core::ptr::null_mut(),
                            ),
                            "mg_rmsnorm_quant_2term(input)",
                        )?;
                    }
                    if use_lt_qkvg {
                        self.launch_swizzle_x0_sc(stream, MG_D as i32, b_u32)?;
                    }
                }
                let mut wq_w = lw.qkvg_w_ptr(0);
                let mut wq_s = lw.qkvg_sc_ptr(0);
                let mut q_s2 = lw.qkvg_s2[0];
                let mut wk_w = lw.qkvg_w_ptr(1);
                let mut wk_s = lw.qkvg_sc_ptr(1);
                let mut k_s2 = lw.qkvg_s2[1];
                let mut wv_w = lw.qkvg_w_ptr(2);
                let mut wv_s = lw.qkvg_sc_ptr(2);
                let mut v_s2 = lw.qkvg_s2[2];
                let mut wg_w = lw.qkvg_w_ptr(3);
                let mut wg_s = lw.qkvg_sc_ptr(3);
                let mut g_s2 = lw.qkvg_s2[3];
                let mut qp = q_buf_ptr;
                let mut kp = k_buf_ptr;
                let mut vp = v_buf_ptr;
                let mut gp = gate_buf_ptr;
                let mut b_arg = b_u32 as i32;
                let mut qkvg_swiz = lw.qkvg_is_swiz;
                let mut params: [*mut c_void; 24] = [
                    (&mut wq_w as *mut CUdeviceptr).cast(),
                    (&mut wq_s as *mut CUdeviceptr).cast(),
                    (&mut q_s2 as *mut f32).cast(),
                    (&mut wk_w as *mut CUdeviceptr).cast(),
                    (&mut wk_s as *mut CUdeviceptr).cast(),
                    (&mut k_s2 as *mut f32).cast(),
                    (&mut wv_w as *mut CUdeviceptr).cast(),
                    (&mut wv_s as *mut CUdeviceptr).cast(),
                    (&mut v_s2 as *mut f32).cast(),
                    (&mut wg_w as *mut CUdeviceptr).cast(),
                    (&mut wg_s as *mut CUdeviceptr).cast(),
                    (&mut g_s2 as *mut f32).cast(),
                    (&mut x0w as *mut CUdeviceptr).cast(),
                    (&mut x0s as *mut CUdeviceptr).cast(),
                    (&mut x0g as *mut CUdeviceptr).cast(),
                    (&mut x1w as *mut CUdeviceptr).cast(),
                    (&mut x1s as *mut CUdeviceptr).cast(),
                    (&mut x1g as *mut CUdeviceptr).cast(),
                    (&mut qp as *mut CUdeviceptr).cast(),
                    (&mut kp as *mut CUdeviceptr).cast(),
                    (&mut vp as *mut CUdeviceptr).cast(),
                    (&mut gp as *mut CUdeviceptr).cast(),
                    (&mut b_arg as *mut i32).cast(),
                    (&mut qkvg_swiz as *mut i32).cast(),
                ];
                if use_lt_qkvg {
                    // Single fused QKVG (8704 x 6656) cuBLASLt NVFP4 GEMM: 35.2 us vs 90.2 us (4 calls)!
                    // Per-projection `scale2` & `x0_gs` are absorbed downstream in QK-norm/RoPE and Gate!
                    let lt = self.cublaslt.as_ref().unwrap();
                    let ws = self.lt_ws.as_ref().unwrap();
                    let qkvg_sw_ptr = lw.qkvg_swiz.unwrap();
                    lt.gemm_nvfp4_f32(
                        stream,
                        lw.qkvg_w,
                        qkvg_sw_ptr,
                        1.0f32,
                        self.x0_u8.ptr,
                        self.x0_sc_swiz.ptr,
                        self.qkvg_buf.ptr,
                        ws.ptr,
                        qkvg_dim as i32,
                        b_lt as i32,
                        MG_D as i32,
                    )?;
                    // Row scaling by `x0_gs * s2` is fused downstream into `mg_qk_norm_rope_kv_write`
                    // (Q, K, V) and `mg_gqa16_flash_attn_prefill_tc` / `mg_gqa16_splitkv_merge` (Gate)!
                } else if !solo_b16_exact
                    && mg_is_w4a4_batch32_1236_ir(b as u64)
                    && !mg_is_w4a4_batch128_1236_ir(b as u64)
                {
                    // BM=32, BN=64 (272 CTAs across 110 SMs): avoids wave cliff and 4x cuBLASLt K/V stall!
                    let qkvg_total = MG_FUSED_QKVG_DIM_SSOT as u32;
                    let mut m32_params: [*mut c_void; 21] = [
                        (&mut wq_w as *mut CUdeviceptr).cast(),
                        (&mut wq_s as *mut CUdeviceptr).cast(),
                        (&mut q_s2 as *mut f32).cast(),
                        (&mut wk_w as *mut CUdeviceptr).cast(),
                        (&mut wk_s as *mut CUdeviceptr).cast(),
                        (&mut k_s2 as *mut f32).cast(),
                        (&mut wv_w as *mut CUdeviceptr).cast(),
                        (&mut wv_s as *mut CUdeviceptr).cast(),
                        (&mut v_s2 as *mut f32).cast(),
                        (&mut wg_w as *mut CUdeviceptr).cast(),
                        (&mut wg_s as *mut CUdeviceptr).cast(),
                        (&mut g_s2 as *mut f32).cast(),
                        (&mut x0w as *mut CUdeviceptr).cast(),
                        (&mut x0s as *mut CUdeviceptr).cast(),
                        (&mut x0g as *mut CUdeviceptr).cast(),
                        (&mut qp as *mut CUdeviceptr).cast(),
                        (&mut kp as *mut CUdeviceptr).cast(),
                        (&mut vp as *mut CUdeviceptr).cast(),
                        (&mut gp as *mut CUdeviceptr).cast(),
                        (&mut b_arg as *mut i32).cast(),
                        (&mut qkvg_swiz as *mut i32).cast(),
                    ];
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuLaunchKernel)(
                                self.fns.nvfp4_w4a4_qkvg_m32_b64,
                                b_u32.div_ceil(64),
                                qkvg_total.div_ceil(32),
                                1,
                                128,
                                1,
                                1,
                                0,
                                stream,
                                m32_params.as_mut_ptr(),
                                core::ptr::null_mut(),
                            ),
                            "mg_nvfp4_w4a4_qkvg_m32_b64",
                        )?;
                    }
                } else {
                    let qkvg_total = (MG_Q_DIM + 2 * MG_KV_DIM + MG_Q_DIM) as u32;
                    let (func, gx, gy, block_x, label) = if mg_is_w4a4_batch128_1236_ir(b as u64) {
                        (
                            self.fns.nvfp4_w4a4_qkvg_b128,
                            b_u32.div_ceil(128),
                            qkvg_total.div_ceil(128),
                            256u32,
                            "mg_nvfp4_w4a4_qkvg_b128",
                        )
                    } else if !solo_b16_exact && mg_is_w4a4_batch32_1236_ir(b as u64) {
                        (
                            self.fns.nvfp4_w4a4_qkvg_b64,
                            b_u32.div_ceil(64),
                            qkvg_total.div_ceil(64),
                            256u32,
                            "mg_nvfp4_w4a4_qkvg_b64",
                        )
                    } else {
                        (
                            self.fns.nvfp4_w4a4_qkvg_b16,
                            qkvg_total.div_ceil(32),
                            b_u32.div_ceil(16),
                            128u32,
                            "mg_nvfp4_w4a4_qkvg_b16",
                        )
                    };
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuLaunchKernel)(
                                func,
                                gx,
                                gy,
                                1,
                                block_x,
                                1,
                                1,
                                0,
                                stream,
                                params.as_mut_ptr(),
                                core::ptr::null_mut(),
                            ),
                            label,
                        )?;
                    }
                }
            } else {
                let lw = lw_opt.unwrap();
                if !(solo_fused_norm_f16 && solo_norm_ready) {
                    let mut x_ptr = self.h_buf.ptr;
                    let mut w_ptr = lw.input_ln;
                    let mut y_ptr = self.norm_buf.ptr;
                    let mut eps = MG_EPS_NORM;
                    let mut centered: i32 = 1;
                    let mut params: [*mut c_void; 5] = [
                        (&mut x_ptr as *mut CUdeviceptr).cast(),
                        (&mut w_ptr as *mut CUdeviceptr).cast(),
                        (&mut y_ptr as *mut CUdeviceptr).cast(),
                        (&mut eps as *mut f32).cast(),
                        (&mut centered as *mut i32).cast(),
                    ];
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuLaunchKernel)(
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
                            "mg_rmsnorm_f32(input)",
                        )?;
                    }
                }
                solo_norm_ready = false;
                if mg_is_single_row_1236_ir(b as u64) {
                    let mut wq_w = lw.qkvg_w_ptr(0);
                    let mut wq_s = lw.qkvg_sc_ptr(0);
                    let mut q_s2 = lw.qkvg_s2[0];
                    let mut wk_w = lw.qkvg_w_ptr(1);
                    let mut wk_s = lw.qkvg_sc_ptr(1);
                    let mut k_s2 = lw.qkvg_s2[1];
                    let mut wv_w = lw.qkvg_w_ptr(2);
                    let mut wv_s = lw.qkvg_sc_ptr(2);
                    let mut v_s2 = lw.qkvg_s2[2];
                    let mut wg_w = lw.qkvg_w_ptr(3);
                    let mut wg_s = lw.qkvg_sc_ptr(3);
                    let mut g_s2 = lw.qkvg_s2[3];
                    let mut xp = self.norm_buf.ptr;
                    let mut qp = q_buf_ptr;
                    let mut kp = k_buf_ptr;
                    let mut vp = v_buf_ptr;
                    let mut gp = gate_buf_ptr;
                    let mut qkvg_swiz = lw.qkvg_is_swiz;
                    let mut params: [*mut c_void; 18] = [
                        (&mut wq_w as *mut CUdeviceptr).cast(),
                        (&mut wq_s as *mut CUdeviceptr).cast(),
                        (&mut q_s2 as *mut f32).cast(),
                        (&mut wk_w as *mut CUdeviceptr).cast(),
                        (&mut wk_s as *mut CUdeviceptr).cast(),
                        (&mut k_s2 as *mut f32).cast(),
                        (&mut wv_w as *mut CUdeviceptr).cast(),
                        (&mut wv_s as *mut CUdeviceptr).cast(),
                        (&mut v_s2 as *mut f32).cast(),
                        (&mut wg_w as *mut CUdeviceptr).cast(),
                        (&mut wg_s as *mut CUdeviceptr).cast(),
                        (&mut g_s2 as *mut f32).cast(),
                        (&mut xp as *mut CUdeviceptr).cast(),
                        (&mut qp as *mut CUdeviceptr).cast(),
                        (&mut kp as *mut CUdeviceptr).cast(),
                        (&mut vp as *mut CUdeviceptr).cast(),
                        (&mut gp as *mut CUdeviceptr).cast(),
                        (&mut qkvg_swiz as *mut i32).cast(),
                    ];
                    let qkvg_grid_x = ((MG_Q_DIM + 2 * MG_KV_DIM + MG_Q_DIM) as u32).div_ceil(4);
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuLaunchKernel)(
                                self.fns.nvfp4_qkvg_gemv,
                                qkvg_grid_x,
                                1,
                                1,
                                128,
                                1,
                                1,
                                0,
                                stream,
                                params.as_mut_ptr(),
                                core::ptr::null_mut(),
                            ),
                            "mg_nvfp4_qkvg_gemv_f32",
                        )?;
                    }
                } else {
                    // b = 2..3 non-fused path: launch `mg_nvfp4_gemm_b8_f32` directly on Q, K, V, Gate views
                    let specs = [
                        (0usize, q_buf_ptr, MG_Q_DIM as i32),
                        (1usize, k_buf_ptr, MG_KV_DIM as i32),
                        (2usize, v_buf_ptr, MG_KV_DIM as i32),
                        (3usize, gate_buf_ptr, MG_Q_DIM as i32),
                    ];
                    for (idx, y_p, m_dim) in specs {
                        let mut wp = lw.qkvg_w_ptr(idx);
                        let mut sp = lw.qkvg_sc_ptr(idx);
                        let mut s2 = lw.qkvg_s2[idx];
                        let mut xp = self.norm_buf.ptr;
                        let mut yp = y_p;
                        let mut ma = m_dim;
                        let mut ka = MG_D as i32;
                        let mut ba = b_u32 as i32;
                        let mut qkvg_swiz = lw.qkvg_is_swiz;
                        let mut p: [*mut c_void; 9] = [
                            (&mut wp as *mut CUdeviceptr).cast(),
                            (&mut sp as *mut CUdeviceptr).cast(),
                            (&mut s2 as *mut f32).cast(),
                            (&mut xp as *mut CUdeviceptr).cast(),
                            (&mut yp as *mut CUdeviceptr).cast(),
                            (&mut ma as *mut i32).cast(),
                            (&mut ka as *mut i32).cast(),
                            (&mut ba as *mut i32).cast(),
                            (&mut qkvg_swiz as *mut i32).cast(),
                        ];
                        unsafe {
                            check_cu(
                                (self.ctx.api.cuLaunchKernel)(
                                    self.fns.nvfp4_gemm_b8,
                                    (m_dim as u32).div_ceil(4),
                                    b_u32.div_ceil(4),
                                    1,
                                    128,
                                    1,
                                    1,
                                    0,
                                    stream,
                                    p.as_mut_ptr(),
                                    core::ptr::null_mut(),
                                ),
                                "mg_nvfp4_gemm_b8_f32(qkvg)",
                            )?;
                        }
                    }
                }
            }

            let is_full = mg_is_full_attn(l);
            let is_sliding: i32 = if is_full { 0 } else { 1 };
            let use_compacted_full = is_full && self.basin_cfg.is_some() && !use_basin_stage;
            let (kc_ptr, vc_ptr, cache_cap) = if is_full {
                let fi = mg_full_attn_index(l);
                if use_basin_stage {
                    if let Some(ref pool) = self.basin_stage_pool {
                        let stage_cap = (pool.slice_bytes / (MG_KV_DIM * 2)) as i32;
                        (pool.k_ptrs[fi], pool.v_ptrs[fi], stage_cap)
                    } else {
                        let sk = self
                            .basin_stage_k
                            .as_ref()
                            .ok_or("basin_stage_k not allocated")?;
                        let sv = self
                            .basin_stage_v
                            .as_ref()
                            .ok_or("basin_stage_v not allocated")?;
                        let stage_cap = (sk[fi].byte_len / (MG_KV_DIM * 2)) as i32;
                        (sk[fi].ptr, sv[fi].ptr, stage_cap)
                    }
                } else {
                    let off = if batched_slots {
                        0u64
                    } else {
                        (kv_slot * self.gpu_full_cap * MG_KV_DIM * 2) as u64
                    };
                    (
                        self.full_k[fi].ptr + off,
                        self.full_v[fi].ptr + off,
                        self.gpu_full_cap as i32,
                    )
                }
            } else {
                let si = mg_sliding_attn_index(l);
                let off = if batched_slots {
                    0u64
                } else {
                    (kv_slot * self.swa_ring_cap * MG_KV_DIM * 2) as u64
                };
                (
                    self.swa_k[si].ptr + off,
                    self.swa_v[si].ptr + off,
                    self.swa_ring_cap as i32,
                )
            };
            let layer_sm_ptr = if use_compacted_full {
                self.full_step_meta.ptr
            } else {
                self.step_meta.ptr
            };
            let layer_batch_pos_ptr = if use_compacted_full {
                self.batch_full_pos_buf.ptr
            } else {
                self.batch_pos_buf.ptr
            };
            let layer_pos_base = if use_compacted_full && pos_base >= 0 {
                self.slot_full_pos[kv_slot] as i32
            } else {
                pos_base
            };

            // 2c. QK-RMSNorm + RoPE (sliding only) + BF16 KV cache write
            let mut qkvg_rs = qkvg_stride;
            let mut qs2 = if use_lt_qkvg {
                lw_opt.unwrap().qkvg_s2[0]
            } else {
                1.0f32
            };
            let mut ks2 = if use_lt_qkvg {
                lw_opt.unwrap().qkvg_s2[1]
            } else {
                1.0f32
            };
            let mut vs2 = if use_lt_qkvg {
                lw_opt.unwrap().qkvg_s2[2]
            } else {
                1.0f32
            };
            let mut gs2 = if use_lt_qkvg {
                lw_opt.unwrap().qkvg_s2[3]
            } else {
                1.0f32
            };
            if batched_slots {
                let mut q_ptr = q_buf_ptr;
                let mut k_ptr = k_buf_ptr;
                let mut v_ptr = v_buf_ptr;
                let mut kc = kc_ptr;
                let mut vc = vc_ptr;
                let mut sids = self.batch_slots_buf.ptr;
                let mut spos = layer_batch_pos_ptr;
                let mut is_sl = is_sliding;
                let mut cap = cache_cap;
                let mut blk_sz = batched_block as i32;
                let mut in_gs: CUdeviceptr = if use_lt_qkvg { self.x0_gs.ptr } else { 0 };
                let mut tmeta_opt: CUdeviceptr = tree_meta_ptr_opt;
                let mut params: [*mut c_void; 16] = [
                    (&mut q_ptr as *mut CUdeviceptr).cast(),
                    (&mut k_ptr as *mut CUdeviceptr).cast(),
                    (&mut v_ptr as *mut CUdeviceptr).cast(),
                    (&mut kc as *mut CUdeviceptr).cast(),
                    (&mut vc as *mut CUdeviceptr).cast(),
                    (&mut sids as *mut CUdeviceptr).cast(),
                    (&mut spos as *mut CUdeviceptr).cast(),
                    (&mut is_sl as *mut i32).cast(),
                    (&mut cap as *mut i32).cast(),
                    (&mut blk_sz as *mut i32).cast(),
                    (&mut in_gs as *mut CUdeviceptr).cast(),
                    (&mut qkvg_rs as *mut i32).cast(),
                    (&mut qs2 as *mut f32).cast(),
                    (&mut ks2 as *mut f32).cast(),
                    (&mut vs2 as *mut f32).cast(),
                    (&mut tmeta_opt as *mut CUdeviceptr).cast(),
                ];
                unsafe {
                    check_cu(
                        (self.ctx.api.cuLaunchKernel)(
                            self.fns.qk_norm_rope_kv_batched,
                            (MG_HEADS + MG_KV_HEADS) as u32,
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
                        "mg_qk_norm_rope_kv_write_batched",
                    )?;
                }
            } else {
                let mut q_ptr = q_buf_ptr;
                let mut k_ptr = k_buf_ptr;
                let mut v_ptr = v_buf_ptr;
                let mut kc = kc_ptr;
                let mut vc = vc_ptr;
                let mut sm_ptr = layer_sm_ptr;
                let mut pb = layer_pos_base;
                let mut is_sl = is_sliding;
                let mut cap = cache_cap;
                let mut in_gs: CUdeviceptr = if use_lt_qkvg { self.x0_gs.ptr } else { 0 };
                let mut params: [*mut c_void; 14] = [
                    (&mut q_ptr as *mut CUdeviceptr).cast(),
                    (&mut k_ptr as *mut CUdeviceptr).cast(),
                    (&mut v_ptr as *mut CUdeviceptr).cast(),
                    (&mut kc as *mut CUdeviceptr).cast(),
                    (&mut vc as *mut CUdeviceptr).cast(),
                    (&mut sm_ptr as *mut CUdeviceptr).cast(),
                    (&mut pb as *mut i32).cast(),
                    (&mut is_sl as *mut i32).cast(),
                    (&mut cap as *mut i32).cast(),
                    (&mut in_gs as *mut CUdeviceptr).cast(),
                    (&mut qkvg_rs as *mut i32).cast(),
                    (&mut qs2 as *mut f32).cast(),
                    (&mut ks2 as *mut f32).cast(),
                    (&mut vs2 as *mut f32).cast(),
                ];
                unsafe {
                    check_cu(
                        (self.ctx.api.cuLaunchKernel)(
                            self.fns.qk_norm_rope_kv,
                            (MG_HEADS + MG_KV_HEADS) as u32,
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
                        "mg_qk_norm_rope_kv_write",
                    )?;
                }
            }
            if use_basin_stage && run_lm_head && is_full {
                if let Some(ref ql_buf) = self.basin_q_last_buf {
                    let fi = mg_full_attn_index(l);
                    let row_bytes = MG_HEADS * MG_HEAD_DIM * 4;
                    let q_step_bytes = if qkvg_stride > 0 {
                        qkvg_dim * 4
                    } else {
                        row_bytes
                    };
                    let src = q_buf_ptr + ((b - 1) * q_step_bytes) as u64;
                    let dst = ql_buf.ptr + (fi * row_bytes) as u64;
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuMemcpyDtoDAsync_v2)(dst, src, row_bytes, stream),
                            "mg_basin_capture_q_last",
                        )?;
                    }
                }
            }

            if mg_prefill_stop_after_last_kv_1262_ir(
                prefill_kv_only,
                run_lm_head,
                batched_slots,
                use_basin_stage,
                l as u64,
            ) {
                // Issue #1262: non-final prefill chunk has written all 52 layers' K/V and all
                // DFlash-2 taps (1,13,25,37,49); Layer-51 Global Attention + o_proj + FFN have no reader.
                if let (Some(stager), Some(slot)) = (self.offload_stager.as_ref(), offload_slot) {
                    stager.mark_done(stream, slot)?;
                }
                break;
            }

            // 2d. GQA Attention + sigmoid(gate)
            if batched_block > 1 {
                // Multi-slot batched DFlash-2 adaptive block-K verify (`K in {4, 8, 16}`, `B = n_slots * K <= 64`)!
                let n_slots = b / batched_block;
                let y_blocks =
                    mg_df2_verify_y_blocks_v370_ir(n_slots as u64, batched_block as u64) as usize;
                let mut q_ptr = q_buf_ptr;
                let mut g_ptr = gate_buf_ptr;
                let mut kc = kc_ptr;
                let mut vc = vc_ptr;
                let mut out_ptr = self.attn_buf.ptr;
                let mut sm_ptr = layer_sm_ptr;
                let mut pb: i32 = 0;
                let mut is_sl = is_sliding;
                let mut cap = cache_cap;
                let mut b_arg = b_u32 as i32;
                let b_splits = match batched_df2_splits {
                    Some((full_s, swa_s)) => {
                        if is_full {
                            full_s
                        } else {
                            swa_s
                        }
                    }
                    None => mg_df2_splitkv_base_splits_1272_ir(
                        self.sm_count as u64,
                        y_blocks as u64,
                        b as u64,
                        is_full,
                    ) as usize,
                };
                let mut splits: i32 = b_splits as i32;
                let mut po = self.splitkv_o.ptr;
                let mut pm = self.splitkv_m.ptr;
                let mut pl = self.splitkv_l.ptr;
                let mut sids = self.batch_slots_buf.ptr;
                let mut spos = layer_batch_pos_ptr;
                let mut blk_sz = batched_block as i32;
                let mut tmeta_opt: CUdeviceptr = tree_meta_ptr_opt;
                let mut part_params: [*mut c_void; 17] = [
                    (&mut q_ptr as *mut CUdeviceptr).cast(),
                    (&mut kc as *mut CUdeviceptr).cast(),
                    (&mut vc as *mut CUdeviceptr).cast(),
                    (&mut po as *mut CUdeviceptr).cast(),
                    (&mut pm as *mut CUdeviceptr).cast(),
                    (&mut pl as *mut CUdeviceptr).cast(),
                    (&mut sm_ptr as *mut CUdeviceptr).cast(),
                    (&mut pb as *mut i32).cast(),
                    (&mut is_sl as *mut i32).cast(),
                    (&mut cap as *mut i32).cast(),
                    (&mut b_arg as *mut i32).cast(),
                    (&mut splits as *mut i32).cast(),
                    (&mut sids as *mut CUdeviceptr).cast(),
                    (&mut spos as *mut CUdeviceptr).cast(),
                    (&mut blk_sz as *mut i32).cast(),
                    (&mut qkvg_rs as *mut i32).cast(),
                    (&mut tmeta_opt as *mut CUdeviceptr).cast(),
                ];
                let part_y_blocks = if tree_meta_ptr_opt != 0 {
                    n_slots * 4
                } else {
                    y_blocks
                };
                unsafe {
                    check_cu(
                        (self.ctx.api.cuLaunchKernel)(
                            self.fns.gqa16_splitkv_part_tc,
                            MG_KV_HEADS as u32,
                            part_y_blocks as u32,
                            splits as u32,
                            256,
                            1,
                            1,
                            0,
                            stream,
                            part_params.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "mg_gqa16_splitkv_part_tc(batched_df2)",
                    )?;
                }
                let mut gate_gs: CUdeviceptr = if use_lt_qkvg { self.x0_gs.ptr } else { 0 };
                let mut merge_params: [*mut c_void; 10] = [
                    (&mut po as *mut CUdeviceptr).cast(),
                    (&mut pm as *mut CUdeviceptr).cast(),
                    (&mut pl as *mut CUdeviceptr).cast(),
                    (&mut g_ptr as *mut CUdeviceptr).cast(),
                    (&mut out_ptr as *mut CUdeviceptr).cast(),
                    (&mut b_arg as *mut i32).cast(),
                    (&mut splits as *mut i32).cast(),
                    (&mut gate_gs as *mut CUdeviceptr).cast(),
                    (&mut qkvg_rs as *mut i32).cast(),
                    (&mut gs2 as *mut f32).cast(),
                ];
                unsafe {
                    check_cu(
                        (self.ctx.api.cuLaunchKernel)(
                            self.fns.gqa16_splitkv_merge,
                            MG_HEADS as u32,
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
                        "mg_gqa16_splitkv_merge(batched_df2)",
                    )?;
                }
            } else if batched_slots {
                let mut q_ptr = q_buf_ptr;
                let mut g_ptr = gate_buf_ptr;
                let mut kc = kc_ptr;
                let mut vc = vc_ptr;
                let mut out_ptr = self.attn_buf.ptr;
                let mut sids = self.batch_slots_buf.ptr;
                let mut spos = layer_batch_pos_ptr;
                let mut is_sl = is_sliding;
                let mut cap = cache_cap;
                // Wave-adaptive batched GQA-16 Tensor Core Split-KV (`#1241`):
                // 2 base CTAs per slot (`kv_h = 0,1`), target ~2-3 CTAs/SM across all 82/110 SMs
                // for BOTH Global and SWA layers (`mg_gqa16_batched_splitkv_part_tc`).
                let base_ctas = MG_KV_HEADS * b;
                let max_swa_tiles = MG_SWA_WINDOW.div_ceil(64);
                let b_splits = if is_full {
                    (self.sm_count * 2).div_ceil(base_ctas).clamp(1, 64)
                } else {
                    (self.sm_count * 2)
                        .div_ceil(base_ctas)
                        .clamp(1, max_swa_tiles.min(64))
                };
                if mg_is_batched_mode_1236_ir(b_splits as u64) {
                    let mut po = self.splitkv_o.ptr;
                    let mut pm = self.splitkv_m.ptr;
                    let mut pl = self.splitkv_l.ptr;
                    let mut b_arg = b_u32 as i32;
                    let mut splits_arg = b_splits as i32;
                    let mut part_params: [*mut c_void; 12] = [
                        (&mut q_ptr as *mut CUdeviceptr).cast(),
                        (&mut kc as *mut CUdeviceptr).cast(),
                        (&mut vc as *mut CUdeviceptr).cast(),
                        (&mut po as *mut CUdeviceptr).cast(),
                        (&mut pm as *mut CUdeviceptr).cast(),
                        (&mut pl as *mut CUdeviceptr).cast(),
                        (&mut sids as *mut CUdeviceptr).cast(),
                        (&mut spos as *mut CUdeviceptr).cast(),
                        (&mut is_sl as *mut i32).cast(),
                        (&mut cap as *mut i32).cast(),
                        (&mut b_arg as *mut i32).cast(),
                        (&mut splits_arg as *mut i32).cast(),
                    ];
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuLaunchKernel)(
                                self.fns.gqa16_batched_splitkv_part_tc,
                                MG_KV_HEADS as u32,
                                b_u32,
                                b_splits as u32,
                                128,
                                1,
                                1,
                                0,
                                stream,
                                part_params.as_mut_ptr(),
                                core::ptr::null_mut(),
                            ),
                            "mg_gqa16_batched_splitkv_part_tc",
                        )?;
                    }
                    let mut gate_gs: CUdeviceptr = 0;
                    let mut zero_stride: i32 = 0;
                    let mut one_s2: f32 = 1.0f32;
                    let mut merge_params: [*mut c_void; 10] = [
                        (&mut po as *mut CUdeviceptr).cast(),
                        (&mut pm as *mut CUdeviceptr).cast(),
                        (&mut pl as *mut CUdeviceptr).cast(),
                        (&mut g_ptr as *mut CUdeviceptr).cast(),
                        (&mut out_ptr as *mut CUdeviceptr).cast(),
                        (&mut b_arg as *mut i32).cast(),
                        (&mut splits_arg as *mut i32).cast(),
                        (&mut gate_gs as *mut CUdeviceptr).cast(),
                        (&mut zero_stride as *mut i32).cast(),
                        (&mut one_s2 as *mut f32).cast(),
                    ];
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuLaunchKernel)(
                                self.fns.gqa16_splitkv_merge,
                                MG_HEADS as u32,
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
                            "mg_gqa16_splitkv_merge(batched)",
                        )?;
                    }
                } else {
                    let mut params: [*mut c_void; 9] = [
                        (&mut q_ptr as *mut CUdeviceptr).cast(),
                        (&mut g_ptr as *mut CUdeviceptr).cast(),
                        (&mut kc as *mut CUdeviceptr).cast(),
                        (&mut vc as *mut CUdeviceptr).cast(),
                        (&mut out_ptr as *mut CUdeviceptr).cast(),
                        (&mut sids as *mut CUdeviceptr).cast(),
                        (&mut spos as *mut CUdeviceptr).cast(),
                        (&mut is_sl as *mut i32).cast(),
                        (&mut cap as *mut i32).cast(),
                    ];
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuLaunchKernel)(
                                self.fns.gqa_attn_gate_batched,
                                4,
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
                            "mg_gqa_attn_gate_batched",
                        )?;
                    }
                }
            } else {
                let mut q_ptr = q_buf_ptr;
                let mut g_ptr = gate_buf_ptr;
                let mut kc = kc_ptr;
                let mut vc = vc_ptr;
                let mut out_ptr = self.attn_buf.ptr;
                let mut sm_ptr = layer_sm_ptr;
                let mut pb = layer_pos_base;
                let mut is_sl = is_sliding;
                let mut cap = cache_cap;
                let mut params: [*mut c_void; 9] = [
                    (&mut q_ptr as *mut CUdeviceptr).cast(),
                    (&mut g_ptr as *mut CUdeviceptr).cast(),
                    (&mut kc as *mut CUdeviceptr).cast(),
                    (&mut vc as *mut CUdeviceptr).cast(),
                    (&mut out_ptr as *mut CUdeviceptr).cast(),
                    (&mut sm_ptr as *mut CUdeviceptr).cast(),
                    (&mut pb as *mut i32).cast(),
                    (&mut is_sl as *mut i32).cast(),
                    (&mut cap as *mut i32).cast(),
                ];
                let solo_splits_1342 = mg_solo_splitkv_splits_1342_ir(
                    b as u64,
                    is_full,
                    pos_base < 0,
                    self.splitkv_splits as u64,
                    self.solo_splitkv_wide,
                );
                if solo_splits_1342 > 0 {
                    // Wave-adaptive Split-KV GQA-16 Tensor Core FlashAttention-2 (#1241, v3.7.0, #1342):
                    // Handles B=1 (Global + SWA) and Solo/Wide Verify B ∈ {2,4,8,16,32,64} within
                    // the existing 1024-row splitkv_{o,m,l} scratch (+0 B VRAM, proven in Lean 4).
                    let mut b_arg = b_u32 as i32;
                    let mut splits: i32 = solo_splits_1342 as i32;
                    let mut po = self.splitkv_o.ptr;
                    let mut pm = self.splitkv_m.ptr;
                    let mut pl = self.splitkv_l.ptr;
                    let mut null_sids: CUdeviceptr = 0;
                    let mut null_spos: CUdeviceptr = 0;
                    let mut blk_sz: i32 = 0;
                    let mut null_tmeta: CUdeviceptr = 0;
                    let mut part_params: [*mut c_void; 17] = [
                        (&mut q_ptr as *mut CUdeviceptr).cast(),
                        (&mut kc as *mut CUdeviceptr).cast(),
                        (&mut vc as *mut CUdeviceptr).cast(),
                        (&mut po as *mut CUdeviceptr).cast(),
                        (&mut pm as *mut CUdeviceptr).cast(),
                        (&mut pl as *mut CUdeviceptr).cast(),
                        (&mut sm_ptr as *mut CUdeviceptr).cast(),
                        (&mut pb as *mut i32).cast(),
                        (&mut is_sl as *mut i32).cast(),
                        (&mut cap as *mut i32).cast(),
                        (&mut b_arg as *mut i32).cast(),
                        (&mut splits as *mut i32).cast(),
                        (&mut null_sids as *mut CUdeviceptr).cast(),
                        (&mut null_spos as *mut CUdeviceptr).cast(),
                        (&mut blk_sz as *mut i32).cast(),
                        (&mut qkvg_rs as *mut i32).cast(),
                        (&mut null_tmeta as *mut CUdeviceptr).cast(),
                    ];
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuLaunchKernel)(
                                self.fns.gqa16_splitkv_part_tc,
                                MG_KV_HEADS as u32,
                                b_u32.div_ceil(8),
                                splits as u32,
                                256,
                                1,
                                1,
                                0,
                                stream,
                                part_params.as_mut_ptr(),
                                core::ptr::null_mut(),
                            ),
                            "mg_gqa16_splitkv_part_tc",
                        )?;
                    }
                    let mut gate_gs: CUdeviceptr = if use_lt_qkvg { self.x0_gs.ptr } else { 0 };
                    let mut merge_params: [*mut c_void; 10] = [
                        (&mut po as *mut CUdeviceptr).cast(),
                        (&mut pm as *mut CUdeviceptr).cast(),
                        (&mut pl as *mut CUdeviceptr).cast(),
                        (&mut g_ptr as *mut CUdeviceptr).cast(),
                        (&mut out_ptr as *mut CUdeviceptr).cast(),
                        (&mut b_arg as *mut i32).cast(),
                        (&mut splits as *mut i32).cast(),
                        (&mut gate_gs as *mut CUdeviceptr).cast(),
                        (&mut qkvg_rs as *mut i32).cast(),
                        (&mut gs2 as *mut f32).cast(),
                    ];
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuLaunchKernel)(
                                self.fns.gqa16_splitkv_merge,
                                MG_HEADS as u32,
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
                            "mg_gqa16_splitkv_merge",
                        )?;
                    }
                } else if mg_is_w4a4_batch64_1236_ir(b as u64) {
                    let mut b_arg = b_u32 as i32;
                    let mut gate_gs: CUdeviceptr = if use_lt_qkvg { self.x0_gs.ptr } else { 0 };
                    let mut tc_params: [*mut c_void; 13] = [
                        (&mut q_ptr as *mut CUdeviceptr).cast(),
                        (&mut g_ptr as *mut CUdeviceptr).cast(),
                        (&mut kc as *mut CUdeviceptr).cast(),
                        (&mut vc as *mut CUdeviceptr).cast(),
                        (&mut out_ptr as *mut CUdeviceptr).cast(),
                        (&mut sm_ptr as *mut CUdeviceptr).cast(),
                        (&mut pb as *mut i32).cast(),
                        (&mut is_sl as *mut i32).cast(),
                        (&mut cap as *mut i32).cast(),
                        (&mut b_arg as *mut i32).cast(),
                        (&mut gate_gs as *mut CUdeviceptr).cast(),
                        (&mut qkvg_rs as *mut i32).cast(),
                        (&mut gs2 as *mut f32).cast(),
                    ];
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuLaunchKernel)(
                                self.fns.gqa16_flash_attn_prefill_tc,
                                MG_KV_HEADS as u32,
                                b_u32.div_ceil(4),
                                1,
                                128,
                                1,
                                1,
                                0,
                                stream,
                                tc_params.as_mut_ptr(),
                                core::ptr::null_mut(),
                            ),
                            "mg_gqa16_flash_attn_prefill_tc",
                        )?;
                    }
                } else if mg_is_w4a4_batch16_1236_ir(b as u64) {
                    let mut b_arg = b_u32 as i32;
                    let mut tc_params: [*mut c_void; 10] = [
                        (&mut q_ptr as *mut CUdeviceptr).cast(),
                        (&mut g_ptr as *mut CUdeviceptr).cast(),
                        (&mut kc as *mut CUdeviceptr).cast(),
                        (&mut vc as *mut CUdeviceptr).cast(),
                        (&mut out_ptr as *mut CUdeviceptr).cast(),
                        (&mut sm_ptr as *mut CUdeviceptr).cast(),
                        (&mut pb as *mut i32).cast(),
                        (&mut is_sl as *mut i32).cast(),
                        (&mut cap as *mut i32).cast(),
                        (&mut b_arg as *mut i32).cast(),
                    ];
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuLaunchKernel)(
                                self.fns.gqa_flash_attn_tc,
                                MG_HEADS as u32,
                                b_u32.div_ceil(16),
                                1,
                                128,
                                1,
                                1,
                                0,
                                stream,
                                tc_params.as_mut_ptr(),
                                core::ptr::null_mut(),
                            ),
                            "mg_gqa_flash_attn_tc",
                        )?;
                    }
                } else if mg_is_w4a4_batch4_1236_ir(b as u64) {
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuLaunchKernel)(
                                self.fns.gqa_attn_gate_gqa16,
                                4,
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
                            "mg_gqa_attn_gate_gqa16",
                        )?;
                    }
                } else {
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuLaunchKernel)(
                                self.fns.gqa_attn_gate,
                                MG_HEADS as u32,
                                b_u32,
                                1,
                                128,
                                1,
                                1,
                                0,
                                stream,
                                params.as_mut_ptr(),
                                core::ptr::null_mut(),
                            ),
                            "mg_gqa_attn_gate_f32",
                        )?;
                    }
                }
            }

            // 2e. o_proj -> post_attention_layernorm (eps=1e-8) + residual add (+ fused pre_ff_ln + quant!)
            if let Some(ref alt) = self.alt_linear {
                alt.record_o_proj_and_post_attn_on_stream(
                    stream,
                    l,
                    b,
                    self.attn_buf.ptr,
                    self.branch_buf.ptr,
                    self.h_buf.ptr,
                )?;
                alt.record_mlp_and_post_ff_on_stream(
                    stream,
                    l,
                    b,
                    self.branch_buf.ptr,
                    self.h_buf.ptr,
                )?;
            } else {
                let lw = lw_opt.unwrap();
                let use_b16_splitk2 = (use_fused_norm_quant && !use_lt && solo_b16_exact)
                    || mg_use_b16_splitk2_v370_ir(
                        use_fused_norm_quant,
                        use_lt,
                        b as u64,
                        self.chunk_cap as u64,
                    );
                if use_lt {
                    let lt = self.cublaslt.as_ref().unwrap();
                    let ws = self.lt_ws.as_ref().unwrap();
                    let o_sw_ptr = lw.o_proj.swiz_ptr.unwrap();
                    let mut xp = self.attn_buf.ptr;
                    let mut x0w = self.x0_u8.ptr;
                    let mut x0sw = self.x0_sc_swiz.ptr;
                    let mut x0g = self.x0_gs.ptr;
                    let mut k_arg = MG_Q_DIM as i32;
                    let mut b_arg = b_u32 as i32;
                    let mut qparams: [*mut c_void; 6] = [
                        (&mut xp as *mut CUdeviceptr).cast(),
                        (&mut x0w as *mut CUdeviceptr).cast(),
                        (&mut x0sw as *mut CUdeviceptr).cast(),
                        (&mut x0g as *mut CUdeviceptr).cast(),
                        (&mut k_arg as *mut i32).cast(),
                        (&mut b_arg as *mut i32).cast(),
                    ];
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuLaunchKernel)(
                                self.fns.quant_f16_to_nvfp4_swizzle,
                                1,
                                b_pad128,
                                1,
                                256,
                                1,
                                1,
                                0,
                                stream,
                                qparams.as_mut_ptr(),
                                core::ptr::null_mut(),
                            ),
                            "mg_quant_f16_to_nvfp4_swizzle(o_proj)",
                        )?;
                    }
                    lt.gemm_nvfp4_f32(
                        stream,
                        lw.o_proj.weight_ptr,
                        o_sw_ptr,
                        lw.o_proj.scale2,
                        self.x0_u8.ptr,
                        self.x0_sc_swiz.ptr,
                        self.branch_buf.ptr,
                        ws.ptr,
                        MG_D as i32,
                        b_lt as i32,
                        MG_Q_DIM as i32,
                    )?;
                } else if use_b16_splitk2 {
                    self.launch_nvfp4_gemm_b16_splitk2_view(
                        stream,
                        lw.o_proj,
                        self.attn_buf.ptr,
                        self.branch_buf.ptr,
                        MG_D as i32,
                        MG_Q_DIM as i32,
                        b_u32,
                    )?;
                } else {
                    self.launch_nvfp4_gemv_view(
                        stream,
                        lw.o_proj,
                        self.attn_buf.ptr,
                        self.branch_buf.ptr,
                        MG_D as i32,
                        MG_Q_DIM as i32,
                        b_u32,
                    )?;
                }
                if use_fused_norm_quant {
                    // Fuses post_attn_ln(branch * in_gs) + res_add + pre_ff_ln + NVFP4 quant (+ direct swizzle)!
                    let mut br_ptr = self.branch_buf.ptr;
                    let mut in_gs: CUdeviceptr = if use_lt { self.x0_gs.ptr } else { 0 };
                    let mut post_w = lw.post_attn_ln;
                    let mut post_eps = MG_EPS_POST_NORM;
                    let mut res_ptr = self.h_buf.ptr;
                    let mut pre_w = lw.pre_ff_ln;
                    let mut pre_eps = MG_EPS_NORM;
                    let mut x0w = self.x0_u8.ptr;
                    let mut x0s: CUdeviceptr = if use_lt { 0 } else { self.x0_sc.ptr };
                    let mut x0sw: CUdeviceptr = if use_lt { self.x0_sc_swiz.ptr } else { 0 };
                    let mut x0g = self.x0_gs.ptr;
                    let mut x1w: CUdeviceptr = 0;
                    let mut x1s: CUdeviceptr = 0;
                    let mut x1g: CUdeviceptr = 0;
                    let mut b_arg = b_u32 as i32;
                    let mut n_splits: i32 = if use_b16_splitk2 { 2 } else { 1 };
                    let mut params: [*mut c_void; 16] = [
                        (&mut br_ptr as *mut CUdeviceptr).cast(),
                        (&mut in_gs as *mut CUdeviceptr).cast(),
                        (&mut post_w as *mut CUdeviceptr).cast(),
                        (&mut post_eps as *mut f32).cast(),
                        (&mut res_ptr as *mut CUdeviceptr).cast(),
                        (&mut pre_w as *mut CUdeviceptr).cast(),
                        (&mut pre_eps as *mut f32).cast(),
                        (&mut x0w as *mut CUdeviceptr).cast(),
                        (&mut x0s as *mut CUdeviceptr).cast(),
                        (&mut x0sw as *mut CUdeviceptr).cast(),
                        (&mut x0g as *mut CUdeviceptr).cast(),
                        (&mut x1w as *mut CUdeviceptr).cast(),
                        (&mut x1s as *mut CUdeviceptr).cast(),
                        (&mut x1g as *mut CUdeviceptr).cast(),
                        (&mut b_arg as *mut i32).cast(),
                        (&mut n_splits as *mut i32).cast(),
                    ];
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuLaunchKernel)(
                                self.fns.post_norm_res_add_prenorm_quant,
                                1,
                                if use_lt { b_pad128 } else { b_u32 },
                                1,
                                256,
                                1,
                                1,
                                0,
                                stream,
                                params.as_mut_ptr(),
                                core::ptr::null_mut(),
                            ),
                            "mg_post_norm_res_add_prenorm_quant(attn->ff)",
                        )?;
                    }
                } else if solo_fused_norm_f16 {
                    let mut br_ptr = self.branch_buf.ptr;
                    let mut w_post = lw.post_attn_ln;
                    let mut post_eps = MG_EPS_POST_NORM;
                    let mut res_ptr = self.h_buf.ptr;
                    let mut w_pre = lw.pre_ff_ln;
                    let mut pre_eps = MG_EPS_NORM;
                    let mut pre_centered: i32 = 1;
                    let mut y_ptr = self.norm_buf.ptr;
                    let mut params: [*mut c_void; 8] = [
                        (&mut br_ptr as *mut CUdeviceptr).cast(),
                        (&mut w_post as *mut CUdeviceptr).cast(),
                        (&mut post_eps as *mut f32).cast(),
                        (&mut res_ptr as *mut CUdeviceptr).cast(),
                        (&mut w_pre as *mut CUdeviceptr).cast(),
                        (&mut pre_eps as *mut f32).cast(),
                        (&mut pre_centered as *mut i32).cast(),
                        (&mut y_ptr as *mut CUdeviceptr).cast(),
                    ];
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuLaunchKernel)(
                                self.fns.post_norm_res_add_prenorm_f16,
                                1,
                                b_u32,
                                1,
                                1024,
                                1,
                                1,
                                0,
                                stream,
                                params.as_mut_ptr(),
                                core::ptr::null_mut(),
                            ),
                            "mg_post_norm_res_add_prenorm_f16(attn->ff)",
                        )?;
                    }
                    solo_norm_ready = true;
                } else {
                    let mut br_ptr = self.branch_buf.ptr;
                    let mut w_ptr = lw.post_attn_ln;
                    let mut res_ptr = self.h_buf.ptr;
                    let mut eps = MG_EPS_POST_NORM;
                    let mut params: [*mut c_void; 4] = [
                        (&mut br_ptr as *mut CUdeviceptr).cast(),
                        (&mut w_ptr as *mut CUdeviceptr).cast(),
                        (&mut res_ptr as *mut CUdeviceptr).cast(),
                        (&mut eps as *mut f32).cast(),
                    ];
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuLaunchKernel)(
                                self.fns.post_norm_res_add,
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
                            "mg_post_norm_res_add_f32(attn)",
                        )?;
                    }
                }

                // 2f + 2g. pre_feedforward_layernorm + Fused SwiGLU -> down_proj
                if use_fused_norm_quant {
                    if use_lt {
                        let lt = self.cublaslt.as_ref().unwrap();
                        let ws = self.lt_ws.as_ref().unwrap();
                        let gu_sw_ptr = lw.mlp_gu_swiz.unwrap();
                        let wd_sw_ptr = lw.mlp_down.swiz_ptr.unwrap();
                        // Single fused Gate+Up (39936 x 6656) BF16 cuBLASLt NVFP4 GEMM (134 us = 1,115 GB/s; >1.0 PFLOPS prefill!)
                        // -> fused SMEM SwiGLU + NVFP4 Quant + Swizzle -> direct cuBLASLt Down!
                        lt.gemm_nvfp4_bf16(
                            stream,
                            lw.mlp_gu_w,
                            gu_sw_ptr,
                            1.0f32,
                            self.x0_u8.ptr,
                            self.x0_sc_swiz.ptr,
                            self.mlp_gu_bf16.ptr,
                            ws.ptr,
                            MG_FUSED_GATE_UP_DIM_SSOT as i32,
                            b_lt as i32,
                            MG_D as i32,
                        )?;
                        {
                            let mut gup = self.mlp_gu_bf16.ptr;
                            let mut in_gs = self.x0_gs.ptr;
                            let mut g_s2 = lw.mlp_gu_s2[0];
                            let mut u_s2 = lw.mlp_gu_s2[1];
                            let mut x0w = self.x0_u8.ptr;
                            let mut x0sw = self.x0_sc_swiz.ptr;
                            let mut out_gs = self.x0_gs.ptr;
                            let mut b_arg = b_u32 as i32;
                            let mut sp: [*mut c_void; 8] = [
                                (&mut gup as *mut CUdeviceptr).cast(),
                                (&mut in_gs as *mut CUdeviceptr).cast(),
                                (&mut g_s2 as *mut f32).cast(),
                                (&mut u_s2 as *mut f32).cast(),
                                (&mut x0w as *mut CUdeviceptr).cast(),
                                (&mut x0sw as *mut CUdeviceptr).cast(),
                                (&mut out_gs as *mut CUdeviceptr).cast(),
                                (&mut b_arg as *mut i32).cast(),
                            ];
                            unsafe {
                                check_cu(
                                    (self.ctx.api.cuLaunchKernel)(
                                        self.fns.swiglu_quant_swizzle_nvfp4,
                                        1,
                                        b_pad128,
                                        1,
                                        512,
                                        1,
                                        1,
                                        0,
                                        stream,
                                        sp.as_mut_ptr(),
                                        core::ptr::null_mut(),
                                    ),
                                    "mg_swiglu_quant_swizzle_nvfp4",
                                )?;
                            }
                        }
                        lt.gemm_nvfp4_f32(
                            stream,
                            lw.mlp_down.weight_ptr,
                            wd_sw_ptr,
                            lw.mlp_down.scale2,
                            self.x0_u8.ptr,
                            self.x0_sc_swiz.ptr,
                            self.branch_buf.ptr,
                            ws.ptr,
                            MG_D as i32,
                            b_lt as i32,
                            MG_INTER as i32,
                        )?;
                    } else {
                        let mut wg_w = lw.mlp_gu_w_ptr(0);
                        let mut wg_s = lw.mlp_gu_sc_ptr(0);
                        let mut wg_s2 = lw.mlp_gu_s2[0];
                        let mut wu_w = lw.mlp_gu_w_ptr(1);
                        let mut wu_s = lw.mlp_gu_sc_ptr(1);
                        let mut wu_s2 = lw.mlp_gu_s2[1];
                        let mut x0w = self.x0_u8.ptr;
                        let mut x0s = self.x0_sc.ptr;
                        let mut x0g = self.x0_gs.ptr;
                        let mut x1w: CUdeviceptr = 0;
                        let mut x1s: CUdeviceptr = 0;
                        let mut x1g: CUdeviceptr = 0;
                        let mut mp = self.mlp_mid.ptr;
                        let mut m_arg = MG_INTER as i32;
                        let mut k_arg = MG_D as i32;
                        let mut b_arg = b_u32 as i32;
                        let mut gu_swiz = lw.mlp_gu_is_swiz;
                        let mut params: [*mut c_void; 17] = [
                            (&mut wg_w as *mut CUdeviceptr).cast(),
                            (&mut wg_s as *mut CUdeviceptr).cast(),
                            (&mut wg_s2 as *mut f32).cast(),
                            (&mut wu_w as *mut CUdeviceptr).cast(),
                            (&mut wu_s as *mut CUdeviceptr).cast(),
                            (&mut wu_s2 as *mut f32).cast(),
                            (&mut x0w as *mut CUdeviceptr).cast(),
                            (&mut x0s as *mut CUdeviceptr).cast(),
                            (&mut x0g as *mut CUdeviceptr).cast(),
                            (&mut x1w as *mut CUdeviceptr).cast(),
                            (&mut x1s as *mut CUdeviceptr).cast(),
                            (&mut x1g as *mut CUdeviceptr).cast(),
                            (&mut mp as *mut CUdeviceptr).cast(),
                            (&mut m_arg as *mut i32).cast(),
                            (&mut k_arg as *mut i32).cast(),
                            (&mut b_arg as *mut i32).cast(),
                            (&mut gu_swiz as *mut i32).cast(),
                        ];
                        let (func, gx, gy, block_x, label) =
                            if mg_is_w4a4_batch128_1236_ir(b as u64) {
                                (
                                    self.fns.nvfp4_w4a4_swiglu_b128,
                                    b_u32.div_ceil(128),
                                    (MG_INTER as u32).div_ceil(64),
                                    256u32,
                                    "mg_nvfp4_w4a4_swiglu_b128",
                                )
                            } else if !solo_b16_exact && mg_is_w4a4_batch32_1236_ir(b as u64) {
                                (
                                    self.fns.nvfp4_w4a4_swiglu_b64,
                                    b_u32.div_ceil(64),
                                    (MG_INTER as u32).div_ceil(64),
                                    256u32,
                                    "mg_nvfp4_w4a4_swiglu_b64",
                                )
                            } else {
                                (
                                    self.fns.nvfp4_w4a4_swiglu_b16,
                                    (MG_INTER as u32).div_ceil(32),
                                    b_u32.div_ceil(16),
                                    128u32,
                                    "mg_nvfp4_w4a4_swiglu_b16",
                                )
                            };
                        unsafe {
                            check_cu(
                                (self.ctx.api.cuLaunchKernel)(
                                    func,
                                    gx,
                                    gy,
                                    1,
                                    block_x,
                                    1,
                                    1,
                                    0,
                                    stream,
                                    params.as_mut_ptr(),
                                    core::ptr::null_mut(),
                                ),
                                label,
                            )?;
                        }
                        if use_b16_splitk2 {
                            self.launch_nvfp4_gemm_b16_splitk2_view(
                                stream,
                                lw.mlp_down,
                                self.mlp_mid.ptr,
                                self.branch_buf.ptr,
                                MG_D as i32,
                                MG_INTER as i32,
                                b_u32,
                            )?;
                        } else {
                            self.launch_nvfp4_gemv_view(
                                stream,
                                lw.mlp_down,
                                self.mlp_mid.ptr,
                                self.branch_buf.ptr,
                                MG_D as i32,
                                MG_INTER as i32,
                                b_u32,
                            )?;
                        }
                    }
                } else {
                    if !(solo_fused_norm_f16 && solo_norm_ready) {
                        let mut x_ptr = self.h_buf.ptr;
                        let mut w_ptr = lw.pre_ff_ln;
                        let mut y_ptr = self.norm_buf.ptr;
                        let mut eps = MG_EPS_NORM;
                        let mut centered: i32 = 1;
                        let mut params: [*mut c_void; 5] = [
                            (&mut x_ptr as *mut CUdeviceptr).cast(),
                            (&mut w_ptr as *mut CUdeviceptr).cast(),
                            (&mut y_ptr as *mut CUdeviceptr).cast(),
                            (&mut eps as *mut f32).cast(),
                            (&mut centered as *mut i32).cast(),
                        ];
                        unsafe {
                            check_cu(
                                (self.ctx.api.cuLaunchKernel)(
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
                                "mg_rmsnorm_f32(pre_ff)",
                            )?;
                        }
                    }
                    solo_norm_ready = false;
                    {
                        let mut wg_w = lw.mlp_gu_w_ptr(0);
                        let mut wg_s = lw.mlp_gu_sc_ptr(0);
                        let mut wg_s2 = lw.mlp_gu_s2[0];
                        let mut wu_w = lw.mlp_gu_w_ptr(1);
                        let mut wu_s = lw.mlp_gu_sc_ptr(1);
                        let mut wu_s2 = lw.mlp_gu_s2[1];
                        let mut xp = self.norm_buf.ptr;
                        let mut mp = self.mlp_mid.ptr;
                        let mut ma = MG_INTER as i32;
                        let mut ka = MG_D as i32;
                        let mut gu_swiz = lw.mlp_gu_is_swiz;
                        if mg_is_single_row_1236_ir(b as u64) {
                            let mut p: [*mut c_void; 11] = [
                                (&mut wg_w as *mut CUdeviceptr).cast(),
                                (&mut wg_s as *mut CUdeviceptr).cast(),
                                (&mut wg_s2 as *mut f32).cast(),
                                (&mut wu_w as *mut CUdeviceptr).cast(),
                                (&mut wu_s as *mut CUdeviceptr).cast(),
                                (&mut wu_s2 as *mut f32).cast(),
                                (&mut xp as *mut CUdeviceptr).cast(),
                                (&mut mp as *mut CUdeviceptr).cast(),
                                (&mut ma as *mut i32).cast(),
                                (&mut ka as *mut i32).cast(),
                                (&mut gu_swiz as *mut i32).cast(),
                            ];
                            unsafe {
                                check_cu(
                                    (self.ctx.api.cuLaunchKernel)(
                                        self.fns.nvfp4_swiglu,
                                        (MG_INTER as u32).div_ceil(4),
                                        1,
                                        1,
                                        128,
                                        1,
                                        1,
                                        0,
                                        stream,
                                        p.as_mut_ptr(),
                                        core::ptr::null_mut(),
                                    ),
                                    "mg_nvfp4_swiglu_gemv_f32",
                                )?;
                            }
                        } else {
                            let mut ba = b_u32 as i32;
                            let mut p: [*mut c_void; 12] = [
                                (&mut wg_w as *mut CUdeviceptr).cast(),
                                (&mut wg_s as *mut CUdeviceptr).cast(),
                                (&mut wg_s2 as *mut f32).cast(),
                                (&mut wu_w as *mut CUdeviceptr).cast(),
                                (&mut wu_s as *mut CUdeviceptr).cast(),
                                (&mut wu_s2 as *mut f32).cast(),
                                (&mut xp as *mut CUdeviceptr).cast(),
                                (&mut mp as *mut CUdeviceptr).cast(),
                                (&mut ma as *mut i32).cast(),
                                (&mut ka as *mut i32).cast(),
                                (&mut ba as *mut i32).cast(),
                                (&mut gu_swiz as *mut i32).cast(),
                            ];
                            unsafe {
                                check_cu(
                                    (self.ctx.api.cuLaunchKernel)(
                                        self.fns.nvfp4_swiglu_b8,
                                        (MG_INTER as u32).div_ceil(4),
                                        b_u32.div_ceil(4),
                                        1,
                                        128,
                                        1,
                                        1,
                                        0,
                                        stream,
                                        p.as_mut_ptr(),
                                        core::ptr::null_mut(),
                                    ),
                                    "mg_nvfp4_swiglu_b8_f32",
                                )?;
                            }
                        }
                    }
                    self.launch_nvfp4_gemv_view(
                        stream,
                        lw.mlp_down,
                        self.mlp_mid.ptr,
                        self.branch_buf.ptr,
                        MG_D as i32,
                        MG_INTER as i32,
                        b_u32,
                    )?;
                }

                // 2h. post_feedforward_layernorm (eps=1e-8) + residual add (+ fused next-layer input_ln + quant!)
                if use_fused_norm_quant {
                    let has_next = l + 1 < MG_LAYERS;
                    let need_x1_next =
                        has_next && (solo_b16_exact || !mg_is_w4a4_batch32_1236_ir(b as u64));
                    let mut br_ptr = self.branch_buf.ptr;
                    let mut in_gs: CUdeviceptr = if use_lt { self.x0_gs.ptr } else { 0 };
                    let mut post_w = lw.post_ff_ln;
                    let mut post_eps = MG_EPS_POST_NORM;
                    let mut res_ptr = self.h_buf.ptr;
                    let mut pre_w: CUdeviceptr = if has_next {
                        self.layers[l + 1].input_ln_ptr()
                    } else {
                        0
                    };
                    let mut pre_eps = MG_EPS_NORM;
                    let mut x0w = self.x0_u8.ptr;
                    let mut x0s: CUdeviceptr = if has_next && !use_lt_qkvg {
                        self.x0_sc.ptr
                    } else {
                        0
                    };
                    let mut x0sw: CUdeviceptr = if has_next && use_lt_qkvg {
                        self.x0_sc_swiz.ptr
                    } else {
                        0
                    };
                    let mut x0g = self.x0_gs.ptr;
                    let mut x1w: CUdeviceptr = if need_x1_next { self.x1_u8.ptr } else { 0 };
                    let mut x1s: CUdeviceptr = if need_x1_next { self.x1_sc.ptr } else { 0 };
                    let mut x1g: CUdeviceptr = if need_x1_next { self.x1_gs.ptr } else { 0 };
                    let mut b_arg = b_u32 as i32;
                    let mut n_splits: i32 = if use_b16_splitk2 { 2 } else { 1 };
                    let mut params: [*mut c_void; 16] = [
                        (&mut br_ptr as *mut CUdeviceptr).cast(),
                        (&mut in_gs as *mut CUdeviceptr).cast(),
                        (&mut post_w as *mut CUdeviceptr).cast(),
                        (&mut post_eps as *mut f32).cast(),
                        (&mut res_ptr as *mut CUdeviceptr).cast(),
                        (&mut pre_w as *mut CUdeviceptr).cast(),
                        (&mut pre_eps as *mut f32).cast(),
                        (&mut x0w as *mut CUdeviceptr).cast(),
                        (&mut x0s as *mut CUdeviceptr).cast(),
                        (&mut x0sw as *mut CUdeviceptr).cast(),
                        (&mut x0g as *mut CUdeviceptr).cast(),
                        (&mut x1w as *mut CUdeviceptr).cast(),
                        (&mut x1s as *mut CUdeviceptr).cast(),
                        (&mut x1g as *mut CUdeviceptr).cast(),
                        (&mut b_arg as *mut i32).cast(),
                        (&mut n_splits as *mut i32).cast(),
                    ];
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuLaunchKernel)(
                                self.fns.post_norm_res_add_prenorm_quant,
                                1,
                                if has_next && use_lt_qkvg {
                                    b_pad128
                                } else {
                                    b_u32
                                },
                                1,
                                256,
                                1,
                                1,
                                0,
                                stream,
                                params.as_mut_ptr(),
                                core::ptr::null_mut(),
                            ),
                            "mg_post_norm_res_add_prenorm_quant(ff->next)",
                        )?;
                    }
                } else if solo_fused_norm_f16
                    && ((l + 1 < MG_LAYERS
                        && matches!(self.layers[l + 1], MgLayerWeightLoc::Resident(_)))
                        || (l + 1 == MG_LAYERS && run_lm_head))
                {
                    let (mut w_pre, mut pre_centered) = if l + 1 < MG_LAYERS {
                        (self.layers[l + 1].input_ln_ptr(), 1i32)
                    } else {
                        (self.final_norm.ptr, 0i32)
                    };
                    let mut br_ptr = self.branch_buf.ptr;
                    let mut w_post = lw.post_ff_ln;
                    let mut post_eps = MG_EPS_POST_NORM;
                    let mut res_ptr = self.h_buf.ptr;
                    let mut pre_eps = MG_EPS_NORM;
                    let mut y_ptr = self.norm_buf.ptr;
                    let mut params: [*mut c_void; 8] = [
                        (&mut br_ptr as *mut CUdeviceptr).cast(),
                        (&mut w_post as *mut CUdeviceptr).cast(),
                        (&mut post_eps as *mut f32).cast(),
                        (&mut res_ptr as *mut CUdeviceptr).cast(),
                        (&mut w_pre as *mut CUdeviceptr).cast(),
                        (&mut pre_eps as *mut f32).cast(),
                        (&mut pre_centered as *mut i32).cast(),
                        (&mut y_ptr as *mut CUdeviceptr).cast(),
                    ];
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuLaunchKernel)(
                                self.fns.post_norm_res_add_prenorm_f16,
                                1,
                                b_u32,
                                1,
                                1024,
                                1,
                                1,
                                0,
                                stream,
                                params.as_mut_ptr(),
                                core::ptr::null_mut(),
                            ),
                            "mg_post_norm_res_add_prenorm_f16(ff->next)",
                        )?;
                    }
                    solo_norm_ready = true;
                } else {
                    let mut br_ptr = self.branch_buf.ptr;
                    let mut w_ptr = lw.post_ff_ln;
                    let mut res_ptr = self.h_buf.ptr;
                    let mut eps = MG_EPS_POST_NORM;
                    let mut params: [*mut c_void; 4] = [
                        (&mut br_ptr as *mut CUdeviceptr).cast(),
                        (&mut w_ptr as *mut CUdeviceptr).cast(),
                        (&mut res_ptr as *mut CUdeviceptr).cast(),
                        (&mut eps as *mut f32).cast(),
                    ];
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuLaunchKernel)(
                                self.fns.post_norm_res_add,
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
                            "mg_post_norm_res_add_f32(ff)",
                        )?;
                    }
                }
            }

            // 2i. DFlash-2 tap capture on target layers [1, 13, 25, 37, 49]
            if capture_df2_taps && mg_is_df2_target_layer_1236_ir(l as u64) {
                if let Some(ref df2) = self.df2 {
                    if let Some(slot) = DF2_TARGET_LAYERS.iter().position(|&tl| tl == l) {
                        let mut hp = self.h_buf.ptr;
                        let mut tp = df2.tap_f16.ptr;
                        let mut sl = slot as i32;
                        let mut params: [*mut c_void; 3] = [
                            (&mut hp as *mut CUdeviceptr).cast(),
                            (&mut tp as *mut CUdeviceptr).cast(),
                            (&mut sl as *mut i32).cast(),
                        ];
                        unsafe {
                            check_cu(
                                (self.ctx.api.cuLaunchKernel)(
                                    df2.fns.tap_capture_f16,
                                    (MG_D as u32).div_ceil(256),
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
                                "mg_df2_tap_capture_f16",
                            )?;
                        }
                    }
                }
            }

            // Plan A (#1293) + #1298: signal staging slot reuse and enqueue async H2D of layer
            // `l + 2` strictly while `l + 2 < stream_end` (never overwrite pinned trailing layers!).
            if let (Some(stager), Some(slot)) = (self.offload_stager.as_ref(), offload_slot) {
                stager.mark_done(stream, slot)?;
                let next_l = l + MG_OFFLOAD_STAGING_SLOTS_SSOT;
                if next_l < stream_end {
                    if let Some(MgLayerWeightLoc::Offloaded(next_off)) = self.layers.get(next_l) {
                        stager.prefetch(next_off, slot)?;
                    }
                }
            }
        }

        if run_lm_head && batched_slots {
            // Batched Final RMSNorm + LM Head + Argmax across all C slots
            let lg_buf = self
                .batch_logits_buf
                .as_ref()
                .ok_or("batch_logits_buf not initialized (call init_slots)")?;
            {
                let mut x_ptr = self.h_buf.ptr;
                let mut w_ptr = self.final_norm.ptr;
                let mut y_ptr = self.norm_buf.ptr;
                let mut centered: i32 = 0;
                let mut eps = MG_EPS_NORM;
                let mut params: [*mut c_void; 5] = [
                    (&mut x_ptr as *mut CUdeviceptr).cast(),
                    (&mut w_ptr as *mut CUdeviceptr).cast(),
                    (&mut y_ptr as *mut CUdeviceptr).cast(),
                    (&mut eps as *mut f32).cast(),
                    (&mut centered as *mut i32).cast(),
                ];
                unsafe {
                    check_cu(
                        (self.ctx.api.cuLaunchKernel)(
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
                        "mg_rmsnorm_f32(final_batch)",
                    )?;
                }
            }
            let lm_row_scales = if mg_is_w4a4_batch4_1236_ir(b as u64) {
                // Strict monotonicity of `softcap(z) = 20 * tanh(m * z / 20)` preserves greedy argmax
                // exactness on raw `mxf4nvf4` Tensor Core dot products (`#1241` / `#1237` / `#1273`).
                self.launch_nvfp4_gemv_unscaled(
                    stream,
                    &self.lm_head,
                    self.norm_buf.ptr,
                    lg_buf.ptr,
                    MG_VOCAB as i32,
                    MG_D as i32,
                    b_u32,
                )?
            } else {
                let mut w_ptr = self.lm_head.weight.ptr;
                let mut s_ptr = self.lm_head.scale.ptr;
                let mut sc2 = self.lm_head.scale2;
                let mut x_ptr = self.norm_buf.ptr;
                let mut lg_ptr = lg_buf.ptr;
                let mut b_arg = b_u32 as i32;
                let mut lm_swiz = self.lm_head.is_swiz_i32();
                let mut params: [*mut c_void; 7] = [
                    (&mut w_ptr as *mut CUdeviceptr).cast(),
                    (&mut s_ptr as *mut CUdeviceptr).cast(),
                    (&mut sc2 as *mut f32).cast(),
                    (&mut x_ptr as *mut CUdeviceptr).cast(),
                    (&mut lg_ptr as *mut CUdeviceptr).cast(),
                    (&mut b_arg as *mut i32).cast(),
                    (&mut lm_swiz as *mut i32).cast(),
                ];
                let grid_x = (MG_VOCAB as u32).div_ceil(4);
                unsafe {
                    check_cu(
                        (self.ctx.api.cuLaunchKernel)(
                            self.fns.lm_head_softcap_batch,
                            grid_x,
                            1,
                            1,
                            128,
                            1,
                            1,
                            0,
                            stream,
                            params.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "mg_nvfp4_lm_head_softcap_batch_f32",
                    )?;
                }
                None
            };
            self.launch_fused_scale_argmax(
                stream,
                lg_buf.ptr,
                lm_row_scales,
                self.batch_out_ids_buf.ptr,
                b_u32,
            )?;
        } else if run_lm_head {
            // 3. Final standard RMSNorm (`centered = 0`, `eps = 1e-5`) on the LAST row `(b - 1)`
            let last_row_off = ((b - 1) * MG_D * 4) as u64;
            if let Some(ref alt) = self.alt_linear {
                if alt.has_native_head() {
                    alt.record_native_lm_head_last_row_on_stream(
                        stream,
                        self.h_buf.ptr + last_row_off,
                        self.final_norm.ptr,
                        self.logits_buf.ptr,
                    )?;
                } else {
                    {
                        let mut x_ptr = self.h_buf.ptr + last_row_off;
                        let mut w_ptr = self.final_norm.ptr;
                        let mut y_ptr = self.norm_buf.ptr;
                        let mut eps = MG_EPS_NORM;
                        let mut centered: i32 = 0;
                        let mut params: [*mut c_void; 5] = [
                            (&mut x_ptr as *mut CUdeviceptr).cast(),
                            (&mut w_ptr as *mut CUdeviceptr).cast(),
                            (&mut y_ptr as *mut CUdeviceptr).cast(),
                            (&mut eps as *mut f32).cast(),
                            (&mut centered as *mut i32).cast(),
                        ];
                        unsafe {
                            check_cu(
                                (self.ctx.api.cuLaunchKernel)(
                                    self.fns.rmsnorm,
                                    1,
                                    1,
                                    1,
                                    256,
                                    1,
                                    1,
                                    0,
                                    stream,
                                    params.as_mut_ptr(),
                                    core::ptr::null_mut(),
                                ),
                                "mg_rmsnorm_f32(final)",
                            )?;
                        }
                    }
                    {
                        let mut w_ptr = self.lm_head.weight.ptr;
                        let mut s_ptr = self.lm_head.scale.ptr;
                        let mut sc2 = self.lm_head.scale2;
                        let mut x_ptr = self.norm_buf.ptr;
                        let mut lg_ptr = self.logits_buf.ptr;
                        let mut lm_swiz = self.lm_head.is_swiz_i32();
                        let mut params: [*mut c_void; 6] = [
                            (&mut w_ptr as *mut CUdeviceptr).cast(),
                            (&mut s_ptr as *mut CUdeviceptr).cast(),
                            (&mut sc2 as *mut f32).cast(),
                            (&mut x_ptr as *mut CUdeviceptr).cast(),
                            (&mut lg_ptr as *mut CUdeviceptr).cast(),
                            (&mut lm_swiz as *mut i32).cast(),
                        ];
                        let grid_x = (MG_VOCAB as u32).div_ceil(4);
                        unsafe {
                            check_cu(
                                (self.ctx.api.cuLaunchKernel)(
                                    self.fns.lm_head_softcap,
                                    grid_x,
                                    1,
                                    1,
                                    128,
                                    1,
                                    1,
                                    0,
                                    stream,
                                    params.as_mut_ptr(),
                                    core::ptr::null_mut(),
                                ),
                                "mg_nvfp4_lm_head_softcap_f32",
                            )?;
                        }
                    }
                }
            } else {
                if !(solo_fused_norm_f16 && solo_norm_ready) {
                    let mut x_ptr = self.h_buf.ptr + last_row_off;
                    let mut w_ptr = self.final_norm.ptr;
                    let mut y_ptr = self.norm_buf.ptr;
                    let mut eps = MG_EPS_NORM;
                    let mut centered: i32 = 0;
                    let mut params: [*mut c_void; 5] = [
                        (&mut x_ptr as *mut CUdeviceptr).cast(),
                        (&mut w_ptr as *mut CUdeviceptr).cast(),
                        (&mut y_ptr as *mut CUdeviceptr).cast(),
                        (&mut eps as *mut f32).cast(),
                        (&mut centered as *mut i32).cast(),
                    ];
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuLaunchKernel)(
                                self.fns.rmsnorm,
                                1,
                                1,
                                1,
                                256,
                                1,
                                1,
                                0,
                                stream,
                                params.as_mut_ptr(),
                                core::ptr::null_mut(),
                            ),
                            "mg_rmsnorm_f32(final)",
                        )?;
                    }
                }

                // 4. LM Head + output_multiplier + tanh softcap(20.0)
                {
                    let mut w_ptr = self.lm_head.weight.ptr;
                    let mut s_ptr = self.lm_head.scale.ptr;
                    let mut sc2 = self.lm_head.scale2;
                    let mut x_ptr = self.norm_buf.ptr;
                    let mut lg_ptr = self.logits_buf.ptr;
                    let mut lm_swiz = self.lm_head.is_swiz_i32();
                    let mut params: [*mut c_void; 6] = [
                        (&mut w_ptr as *mut CUdeviceptr).cast(),
                        (&mut s_ptr as *mut CUdeviceptr).cast(),
                        (&mut sc2 as *mut f32).cast(),
                        (&mut x_ptr as *mut CUdeviceptr).cast(),
                        (&mut lg_ptr as *mut CUdeviceptr).cast(),
                        (&mut lm_swiz as *mut i32).cast(),
                    ];
                    let grid_x = (MG_VOCAB as u32).div_ceil(4);
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuLaunchKernel)(
                                self.fns.lm_head_softcap,
                                grid_x,
                                1,
                                1,
                                128,
                                1,
                                1,
                                0,
                                stream,
                                params.as_mut_ptr(),
                                core::ptr::null_mut(),
                            ),
                            "mg_nvfp4_lm_head_softcap_f32",
                        )?;
                    }
                }
            }

            // 5. Argmax -> step_meta[0] (and optional pos++)
            {
                let mut lg_ptr = self.logits_buf.ptr;
                let mut sm_ptr = self.step_meta.ptr;
                let mut adv = advance_meta;
                let mut params: [*mut c_void; 3] = [
                    (&mut lg_ptr as *mut CUdeviceptr).cast(),
                    (&mut sm_ptr as *mut CUdeviceptr).cast(),
                    (&mut adv as *mut i32).cast(),
                ];
                unsafe {
                    check_cu(
                        (self.ctx.api.cuLaunchKernel)(
                            self.fns.argmax_step,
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
                        "mg_argmax_step_f32",
                    )?;
                }
            }
        }
        Ok(())
    }
}
