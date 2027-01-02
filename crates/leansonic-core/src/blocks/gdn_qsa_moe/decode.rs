//! `Qwen4-35B-A3B` Single-Stream Decode & 40-Layer CUDA Graph Capture/Replay (`#482`, `#505`).
use core::ffi::c_void;

use crate::cuda_ffi::{check_cu, CUdeviceptr};

use super::*;

impl Qwen4GpuEngine {
    #[track_caller]
    pub(crate) fn launch_on_stream(
        &self,
        stream: crate::cuda_ffi::CUstream,
        func: crate::cuda_ffi::VerifiedCuFunction,
        gx: u32,
        gy: u32,
        bx: u32,
        args: &mut [*mut c_void],
    ) -> Result<(), String> {
        let loc = core::panic::Location::caller();
        let _contract = func.build_contract((gx, gy, 1), bx, 0, false)?;
        unsafe {
            check_cu(
                (self.ctx.api.cuLaunchKernel)(
                    func.func,
                    gx,
                    gy,
                    1,
                    bx,
                    1,
                    1,
                    0,
                    stream,
                    args.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                &format!(
                    "cuLaunchKernel(qwen4_stream @ {}:{}, gx={gx}, gy={gy}, bx={bx})",
                    loc.file(),
                    loc.line()
                ),
            )
        }
    }

    #[track_caller]
    pub(crate) fn launch_pdl_on_stream(
        &self,
        stream: crate::cuda_ffi::CUstream,
        func: crate::cuda_ffi::VerifiedCuFunction,
        gx: u32,
        gy: u32,
        bx: u32,
        args: &mut [*mut c_void],
    ) -> Result<(), String> {
        if self.ctx.api.cuLaunchKernelEx.is_some() {
            let contract = func.build_contract((gx, gy, 1), bx, 0, false)?;
            return crate::cuda_ffi::launch_pdl_3d_with_contract(
                &self.ctx, stream, func.func, contract, args,
            );
        }
        self.launch_on_stream(stream, func, gx, gy, bx, args)
    }

    /// Issue #765 (Track 1): Record `ev_sh_fork` on `compute_stream` and wait on `sh_stream`
    /// (CUDA Graph capture-safe fork for parallel Shared Expert execution).
    #[inline]
    pub(crate) fn sh_fork(&self) -> Result<(), String> {
        unsafe {
            check_cu(
                (self.ctx.api.cuEventRecord)(self.ev_sh_fork, self.ctx.compute_stream),
                "cuEventRecord(ev_sh_fork)",
            )?;
            check_cu(
                (self.ctx.api.cuStreamWaitEvent)(self.sh_stream, self.ev_sh_fork, 0),
                "cuStreamWaitEvent(sh_stream, ev_sh_fork)",
            )
        }
    }

    /// Issue #765 (Track 1): Record `ev_sh_join` on `sh_stream` after `shared_down_proj`.
    #[inline]
    pub(crate) fn sh_record_join(&self) -> Result<(), String> {
        unsafe {
            check_cu(
                (self.ctx.api.cuEventRecord)(self.ev_sh_join, self.sh_stream),
                "cuEventRecord(ev_sh_join)",
            )
        }
    }

    /// Issue #765 (Track 1): Join `sh_stream` back onto `compute_stream` before MoE down epilogue.
    #[inline]
    pub(crate) fn sh_wait_join(&self) -> Result<(), String> {
        unsafe {
            check_cu(
                (self.ctx.api.cuStreamWaitEvent)(self.ctx.compute_stream, self.ev_sh_join, 0),
                "cuStreamWaitEvent(compute_stream, ev_sh_join)",
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gemv_dense_on_stream(
        &self,
        stream: crate::cuda_ffi::CUstream,
        w: &DenseWeight,
        x: CUdeviceptr,
        y: CUdeviceptr,
        rows: i32,
        cols: i32,
        post_op: i32,
    ) -> Result<(), String> {
        match w {
            DenseWeight::Bf16(buf) => {
                let mut w_ptr = buf.ptr;
                let mut x = x;
                let mut y = y;
                let mut r = rows;
                let mut c = cols;
                let mut po = post_op;
                let mut args: [*mut c_void; 6] = [
                    (&mut w_ptr as *mut CUdeviceptr).cast(),
                    (&mut x as *mut CUdeviceptr).cast(),
                    (&mut y as *mut CUdeviceptr).cast(),
                    (&mut r as *mut i32).cast(),
                    (&mut c as *mut i32).cast(),
                    (&mut po as *mut i32).cast(),
                ];
                if rows <= 512 && cols >= 2048 {
                    self.launch_on_stream(
                        stream,
                        self.fns.bf16_gemv_small,
                        rows as u32,
                        1,
                        256,
                        &mut args,
                    )
                } else {
                    self.launch_on_stream(
                        stream,
                        self.fns.bf16_gemv,
                        (rows as u32).div_ceil(8),
                        1,
                        256,
                        &mut args,
                    )
                }
            }
            DenseWeight::Q8 { data, scales } => {
                let mut w_ptr = data.ptr;
                let mut sc_ptr = scales.ptr;
                let mut x = x;
                let mut y = y;
                let mut r = rows;
                let mut c = cols;
                let mut po = post_op;
                let mut args: [*mut c_void; 7] = [
                    (&mut w_ptr as *mut CUdeviceptr).cast(),
                    (&mut sc_ptr as *mut CUdeviceptr).cast(),
                    (&mut x as *mut CUdeviceptr).cast(),
                    (&mut y as *mut CUdeviceptr).cast(),
                    (&mut r as *mut i32).cast(),
                    (&mut c as *mut i32).cast(),
                    (&mut po as *mut i32).cast(),
                ];
                self.launch_on_stream(
                    stream,
                    self.fns.q8_gemv,
                    (rows as u32).div_ceil(8),
                    1,
                    256,
                    &mut args,
                )
            }
            DenseWeight::BlockQuant(bq) => {
                let mut wm = bq.main.ptr;
                let mut wa = bq.aux.as_ref().map_or(0, |buf| buf.ptr);
                let mut ws = bq.scales_f16.ptr;
                let mut xf = x;
                let mut xq = 0u64;
                let mut xs = 0u64;
                let mut yo = y;
                let mut r = rows;
                let mut c = cols;
                let mut bb = 1i32;
                let mut fmt = bq.fmt.as_kernel_fmt().unwrap_or(0);
                let mut po = post_op;
                let mut args: [*mut c_void; 12] = [
                    (&mut wm as *mut CUdeviceptr).cast(),
                    (&mut wa as *mut CUdeviceptr).cast(),
                    (&mut ws as *mut CUdeviceptr).cast(),
                    (&mut xf as *mut CUdeviceptr).cast(),
                    (&mut xq as *mut CUdeviceptr).cast(),
                    (&mut xs as *mut CUdeviceptr).cast(),
                    (&mut yo as *mut CUdeviceptr).cast(),
                    (&mut r as *mut i32).cast(),
                    (&mut c as *mut i32).cast(),
                    (&mut bb as *mut i32).cast(),
                    (&mut fmt as *mut i32).cast(),
                    (&mut po as *mut i32).cast(),
                ];
                if bq.shared_q6 {
                    return self
                        .launch_shared_q6(stream, x, xq, xs, rows, cols, 1, post_op, &mut args);
                }
                if rows <= 640 && cols >= 2048 {
                    self.launch_pdl_on_stream(
                        stream,
                        self.fns.bq_gemv_small_b8,
                        (rows as u32).div_ceil(2),
                        1,
                        256,
                        &mut args,
                    )
                } else if rows <= 4096 && cols <= 4096 {
                    self.launch_pdl_on_stream(
                        stream,
                        self.fns.bq_gemv_1r_b8,
                        (rows as u32).div_ceil(8),
                        1,
                        256,
                        &mut args,
                    )
                } else {
                    self.launch_pdl_on_stream(
                        stream,
                        self.fns.bq_gemv_b8,
                        (rows as u32).div_ceil(16),
                        1,
                        256,
                        &mut args,
                    )
                }
            }
        }
    }

    pub(crate) fn record_forward_token(&self, compute_logits: bool) -> Result<(), String> {
        self.record_forward_token_range(0, self.num_layers, true, true, compute_logits)
    }

    pub(crate) fn record_forward_token_range(
        &self,
        l_start: usize,
        l_end: usize,
        include_embed: bool,
        include_tail: bool,
        compute_logits: bool,
    ) -> Result<(), String> {
        let mut meta = self.d_step_meta.ptr;

        // 1. Embed -> hc[4, 2048]
        if include_embed {
            let mut emb = self.embed_tokens.dev_ptr();
            let mut out = self.d_hc.ptr;
            let mut args: [*mut c_void; 3] = [
                (&mut emb as *mut CUdeviceptr).cast(),
                (&mut meta as *mut CUdeviceptr).cast(),
                (&mut out as *mut CUdeviceptr).cast(),
            ];
            self.launch(self.fns.embed_hc4, (Q4_D / 256) as u32, 1, 256, &mut args)?;
        }

        let mut has_prev_branch = !include_embed;
        let loop_on = self.loop_active();
        let schedule = if loop_on {
            crate::loop_adapter::q4::build_q4_loop_schedule(self.active_loop_passes())
        } else if self.num_layers == Q4_LAYERS {
            crate::loop_adapter::q4::build_q4_loop_schedule(1)
        } else {
            crate::loop_adapter::q4::build_q4_linear_schedule(self.num_layers)
        };

        for step in &schedule {
            let l = step.physical_layer;
            if !loop_on && (l < l_start || l >= l_end) {
                continue;
            }
            let p = step.pass_idx;
            if loop_on && p >= 1 && l == crate::loop_adapter::q4::Q4_LOOP_CORE_START {
                let ds = &self.loop_adapter.as_ref().unwrap().decode_scratch;
                self.run_q4_loop_entry(
                    p,
                    self.d_hc.ptr,
                    ds.anchor.ptr,
                    ds.m_prev.ptr,
                    ds.cat.ptr,
                    ds.s_hat.ptr,
                    ds.rms_a.ptr,
                    ds.mid128.ptr,
                    1,
                )?;
            }

            let fold_here = has_prev_branch && self.layers[l].ple.is_some();
            if fold_here {
                self.fold_before_ple(
                    self.d_hc.ptr,
                    self.d_branch.ptr,
                    0,
                    0,
                    0,
                    self.d_hc_inj.ptr,
                    0,
                    1,
                )?;
            }
            // Layer 1 PLE/Engram injection right before attention
            if let Some(ple) = &self.layers[l].ple {
                let _nvtx_ple = crate::nvtx_range!("Qwen4::Decode::L{:02}::Engram_PLE", l);
                self.gemv(
                    ple.key_proj.ptr,
                    self.d_ple_emb.ptr,
                    self.d_ple_key.ptr,
                    Q4_HC_D as i32,
                    Q4_D as i32,
                    0,
                )?;
                self.gemv(
                    ple.value_proj.ptr,
                    self.d_ple_emb.ptr,
                    self.d_ple_val.ptr,
                    Q4_D as i32,
                    Q4_D as i32,
                    0,
                )?;
                let mut hc = self.d_hc.ptr;
                let mut kr = self.d_ple_key.ptr;
                let mut vr = self.d_ple_val.ptr;
                let mut nk = ple.norm_key.ptr;
                let mut nq = ple.norm_query.ptr;
                let mut nc = ple.norm_conv.ptr;
                let mut cw = ple.conv_w.ptr;
                let mut ch = ple.conv_hist4.ptr;
                let mut sm = self.d_step_meta.ptr;
                let mut zc = self.zero_centered;
                let mut args: [*mut c_void; 10] = [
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
                self.launch(self.fns.ple_gate_conv, 4, 1, 256, &mut args)?;
            }

            // Attention HC norm (folding previous layer's MoE branch if l > 0)
            {
                let _nvtx_hc = crate::nvtx_range!("Qwen4::Decode::L{:02}::HC_Attn", l);
                let br_ptr = if has_prev_branch && !fold_here {
                    self.d_branch.ptr
                } else {
                    0
                };
                let ij_ptr = if has_prev_branch && !fold_here {
                    self.d_hc_inj.ptr
                } else {
                    0
                };
                self.run_hc_norm(&self.layers[l].attn_hc, br_ptr, ij_ptr)?;
                self.run_hc_mix(&self.layers[l].attn_hc)?;
                if p == 0 {
                    if let Some(df2) = &self.dflash2 {
                        df2.maybe_record_layer_tap(
                            l,
                            false,
                            self.d_hc.ptr,
                            self.d_hc_norm.ptr,
                            self.d_x.ptr,
                            0,
                            1,
                        )?;
                    }
                }
            }

            self.step_attn_layer_decode(l, p)?;

            // MLP HC norm (folding attention branch) + mix
            {
                let _nvtx_hc = crate::nvtx_range!("Qwen4::Decode::L{:02}::HC_MLP", l);
                self.run_hc_norm(&self.layers[l].mlp_hc, self.d_branch.ptr, self.d_hc_inj.ptr)?;
                self.run_hc_mix(&self.layers[l].mlp_hc)?;
                if p == 0 {
                    if let Some(df2) = &self.dflash2 {
                        df2.maybe_record_layer_tap(
                            l,
                            true,
                            self.d_hc.ptr,
                            self.d_hc_norm.ptr,
                            self.d_x.ptr,
                            0,
                            1,
                        )?;
                    }
                }
            }

            // Shared expert + Router Top-8 (Issue #765 Track 1: dual-stream Shared-Expert overlap
            // with Routed MoE `router` + `top8` + `up`, joined before `down_reduce` epilogue, `0-ULP`).
            let layer = &self.layers[l];
            let dual_lut_on = !layer.moe.is_resident()
                && matches!(&layer.moe, MoeWeightsGpu::Nvfp4 { .. })
                && self.dual_lut_active_now_1664(1);
            let layer_top8_ids_ptr = if dual_lut_on {
                self.dual_lut_layer_ids_ptr_1664(l)
                    .unwrap_or(self.d_top8_ids.ptr)
            } else {
                self.d_top8_ids.ptr
            };
            let moe_tier = if layer.moe.is_resident() {
                "Resident"
            } else {
                "Spilled"
            };
            let _nvtx_moe = crate::nvtx_range!("Qwen4::Decode::L{:02}::MoE::{}", l, moe_tier);
            let sh_overlap = self.use_sh_overlap
                && (layer.moe.is_resident() || dual_lut_on)
                && !self.use_mxf4_moe_decode
                && self.moe_calib_capture.borrow().is_none();
            let sh_exec_stream = if sh_overlap {
                self.sh_fork()?;
                self.sh_stream
            } else {
                self.ctx.compute_stream
            };
            if !sh_overlap {
                self.gemv_small_pair(
                    layer.router_gate.ptr,
                    layer.shared_gate.ptr,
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
                    let mut ids = layer_top8_ids_ptr;
                    let mut ws = self.d_top8_w.ptr;
                    let mut args: [*mut c_void; 3] = [
                        (&mut rl as *mut CUdeviceptr).cast(),
                        (&mut ids as *mut CUdeviceptr).cast(),
                        (&mut ws as *mut CUdeviceptr).cast(),
                    ];
                    self.launch_pdl(self.fns.moe_router_top8, 1, 1, 256, &mut args)?;
                }
                // Issue `#768` Track 2: For spilled NVFP4 layers, overlap async router DtoH
                // with Shared Expert compute so `BevyRunaheadCache` begins PCIe H2D early!
                if !dual_lut_on
                    && !layer.moe.is_resident()
                    && matches!(&layer.moe, MoeWeightsGpu::Nvfp4 { .. })
                {
                    self.prefetch_bevy_router_async(l, layer_top8_ids_ptr, 1)?;
                }
            }
            match (&layer.shared_gate_proj, &layer.shared_up_proj) {
                (DenseWeight::Bf16(gb), DenseWeight::Bf16(ub)) => {
                    let mut wg = gb.ptr;
                    let mut wu = ub.ptr;
                    let mut x = self.d_x.ptr;
                    let mut o = self.d_sh_mid.ptr;
                    let mut rows = Q4_MOE_FF as i32;
                    let mut cols = Q4_D as i32;
                    let mut args: [*mut c_void; 6] = [
                        (&mut wg as *mut CUdeviceptr).cast(),
                        (&mut wu as *mut CUdeviceptr).cast(),
                        (&mut x as *mut CUdeviceptr).cast(),
                        (&mut o as *mut CUdeviceptr).cast(),
                        (&mut rows as *mut i32).cast(),
                        (&mut cols as *mut i32).cast(),
                    ];
                    self.launch_on_stream(
                        sh_exec_stream,
                        self.fns.shared_gate_up_swiglu,
                        Q4_MOE_FF as u32,
                        1,
                        256,
                        &mut args,
                    )?;
                }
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
                    let mut args: [*mut c_void; 14] = [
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
                    self.launch_on_stream(
                        sh_exec_stream,
                        self.fns.bq_shared_gate_up_swiglu_b8,
                        (Q4_MOE_FF / 2) as u32,
                        1,
                        256,
                        &mut args,
                    )?;
                }
                _ => {
                    self.gemv_dense_on_stream(
                        sh_exec_stream,
                        &layer.shared_gate_proj,
                        self.d_x.ptr,
                        self.d_sh_g.ptr,
                        Q4_MOE_FF as i32,
                        Q4_D as i32,
                        0,
                    )?;
                    self.gemv_dense_on_stream(
                        sh_exec_stream,
                        &layer.shared_up_proj,
                        self.d_x.ptr,
                        self.d_sh_u.ptr,
                        Q4_MOE_FF as i32,
                        Q4_D as i32,
                        0,
                    )?;
                    let mut g = self.d_sh_g.ptr;
                    let mut u = self.d_sh_u.ptr;
                    let mut o = self.d_sh_mid.ptr;
                    let mut args: [*mut c_void; 3] = [
                        (&mut g as *mut CUdeviceptr).cast(),
                        (&mut u as *mut CUdeviceptr).cast(),
                        (&mut o as *mut CUdeviceptr).cast(),
                    ];
                    self.launch_on_stream(
                        sh_exec_stream,
                        self.fns.shared_swiglu,
                        (Q4_MOE_FF / 256) as u32,
                        1,
                        256,
                        &mut args,
                    )?;
                }
            }
            self.gemv_dense_on_stream(
                sh_exec_stream,
                &layer.shared_down_proj,
                self.d_sh_mid.ptr,
                self.d_sh_out.ptr,
                Q4_D as i32,
                Q4_MOE_FF as i32,
                0,
            )?;
            if sh_overlap {
                self.sh_record_join()?;
                self.gemv_small_pair(
                    layer.router_gate.ptr,
                    layer.shared_gate.ptr,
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
                    let mut ids = layer_top8_ids_ptr;
                    let mut ws = self.d_top8_w.ptr;
                    let mut args: [*mut c_void; 3] = [
                        (&mut rl as *mut CUdeviceptr).cast(),
                        (&mut ids as *mut CUdeviceptr).cast(),
                        (&mut ws as *mut CUdeviceptr).cast(),
                    ];
                    self.launch_pdl(self.fns.moe_router_top8, 1, 1, 256, &mut args)?;
                }
                // Issue `#768` Track 2: For spilled NVFP4 layers, overlap async router DtoH
                // with Shared Expert compute so `BevyRunaheadCache` begins PCIe H2D early!
                if !dual_lut_on
                    && !layer.moe.is_resident()
                    && matches!(&layer.moe, MoeWeightsGpu::Nvfp4 { .. })
                {
                    self.prefetch_bevy_router_async(l, layer_top8_ids_ptr, 1)?;
                }
            }

            // Top-8 MoE (BF16 or FLIST v2)
            match &layer.moe {
                MoeWeightsGpu::Bf16 { gate_up, down } => {
                    let mut gu = gate_up.dev_ptr();
                    let mut x = self.d_x.ptr;
                    let mut ids = self.d_top8_ids.ptr;
                    let mut mid = self.d_moe_mid.ptr;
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
                    let mut ws = self.d_top8_w.ptr;
                    let mut so = self.d_sh_out.ptr;
                    let mut sg = self.d_sh_gate.ptr;
                    let mut out = self.d_branch.ptr;
                    let mut a2: [*mut c_void; 7] = [
                        (&mut dn as *mut CUdeviceptr).cast(),
                        (&mut mid as *mut CUdeviceptr).cast(),
                        (&mut ids as *mut CUdeviceptr).cast(),
                        (&mut ws as *mut CUdeviceptr).cast(),
                        (&mut so as *mut CUdeviceptr).cast(),
                        (&mut sg as *mut CUdeviceptr).cast(),
                        (&mut out as *mut CUdeviceptr).cast(),
                    ];
                    if sh_overlap {
                        self.sh_wait_join()?;
                    }
                    self.launch(
                        self.fns.moe_bf16_down_reduce,
                        (Q4_D / 8) as u32,
                        1,
                        256,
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
                    if sh_overlap {
                        self.sh_wait_join()?;
                    }
                    self.launch(
                        self.fns.moe_fp8_down_reduce,
                        (Q4_D / 8) as u32,
                        1,
                        256,
                        &mut a2,
                    )?;
                }
                MoeWeightsGpu::Nvfp4 {
                    gate_up,
                    gate_up_sc,
                    gate_up_sc2,
                    down,
                    down_sc,
                    down_sc2,
                } => {
                    if dual_lut_on && !gate_up.is_vram() {
                        self.launch_dual_lut_nvfp4_moe_1664(
                            l,
                            self.d_x.ptr,
                            layer_top8_ids_ptr,
                            self.d_top8_w.ptr,
                            self.d_moe_mid.ptr,
                            self.d_sh_out.ptr,
                            self.d_sh_gate.ptr,
                            self.d_branch.ptr,
                            1,
                            sh_overlap,
                        )?;
                    } else {
                        let used_bevy = !gate_up.is_vram()
                            && self.run_spilled_nvfp4_moe_bevy(
                                l,
                                self.d_x.ptr,
                                self.d_top8_ids.ptr,
                                self.d_top8_w.ptr,
                                self.d_solo_exp_offsets.ptr,
                                self.d_solo_exp_tok.ptr,
                                self.d_solo_exp_slot.ptr,
                                self.d_moe_mid.ptr,
                                self.d_qkv.ptr,
                                self.d_solo_moe_down_out.ptr,
                                self.d_sh_out.ptr,
                                self.d_sh_gate.ptr,
                                self.d_branch.ptr,
                                1,
                            )?;
                        if used_bevy {
                            // Handled via Bevy Per-Expert VRAM cache + bulk PCIe 5.0 H2D DMA (`#703`, `0-ULP`).
                        } else if self.use_mxf4_moe_decode {
                            self.run_nvfp4_moe_mxf4_n8(
                                gate_up.dev_ptr(),
                                gate_up_sc.dev_ptr(),
                                gate_up_sc2.dev_ptr(),
                                down.dev_ptr(),
                                down_sc.dev_ptr(),
                                down_sc2.dev_ptr(),
                                self.d_x.ptr,
                                self.d_top8_ids.ptr,
                                self.d_top8_w.ptr,
                                self.d_solo_exp_offsets.ptr,
                                self.d_solo_exp_tok.ptr,
                                self.d_solo_exp_slot.ptr,
                                self.d_moe_mid.ptr,
                                self.d_qkv.ptr,
                                self.d_solo_moe_down_out.ptr,
                                self.d_sh_out.ptr,
                                self.d_sh_gate.ptr,
                                self.d_branch.ptr,
                                1,
                            )?;
                        } else {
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
                            if sh_overlap {
                                self.sh_wait_join()?;
                            }
                            self.launch_pdl(
                                self.fns.moe_nvfp4_down_reduce,
                                (Q4_D / 16) as u32,
                                1,
                                128,
                                &mut a2,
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
                    // FWHT-128 quantize x[2048]
                    {
                        let mut x = self.d_x.ptr;
                        let mut xq = self.d_flist_xq.ptr;
                        let mut xsc = self.d_flist_xsc.ptr;
                        let mut cols = Q4_D as i32;
                        let mut aq: [*mut c_void; 4] = [
                            (&mut x as *mut CUdeviceptr).cast(),
                            (&mut xq as *mut CUdeviceptr).cast(),
                            (&mut xsc as *mut CUdeviceptr).cast(),
                            (&mut cols as *mut i32).cast(),
                        ];
                        self.launch_pdl(
                            self.fns.flist_quant_act,
                            (Q4_D / 128) as u32,
                            1,
                            32,
                            &mut aq,
                        )?;
                    }
                    // FLIST Up + Gate + SwiGLU
                    {
                        let mut c13 = w13_codes.dev_ptr();
                        let mut u13 = w13_u8_scales.dev_ptr();
                        let mut r13 = w13_row_scales.dev_ptr();
                        let mut o13 = w13_offsets.ptr;
                        let mut hb = half_bpws.ptr;
                        let mut lut = self.flist_lut.ptr;
                        let mut xq = self.d_flist_xq.ptr;
                        let mut xsc = self.d_flist_xsc.ptr;
                        let mut ids = self.d_top8_ids.ptr;
                        let mut mid = self.d_moe_mid.ptr;
                        let mut au: [*mut c_void; 10] = [
                            (&mut c13 as *mut CUdeviceptr).cast(),
                            (&mut u13 as *mut CUdeviceptr).cast(),
                            (&mut r13 as *mut CUdeviceptr).cast(),
                            (&mut o13 as *mut CUdeviceptr).cast(),
                            (&mut hb as *mut CUdeviceptr).cast(),
                            (&mut lut as *mut CUdeviceptr).cast(),
                            (&mut xq as *mut CUdeviceptr).cast(),
                            (&mut xsc as *mut CUdeviceptr).cast(),
                            (&mut ids as *mut CUdeviceptr).cast(),
                            (&mut mid as *mut CUdeviceptr).cast(),
                        ];
                        self.launch_pdl(
                            self.fns.moe_flist_up_swiglu,
                            (Q4_MOE_FF / 4) as u32,
                            Q4_TOP_K as u32,
                            256,
                            &mut au,
                        )?;
                    }
                    // FWHT-128 quantize mid[8, 512]
                    {
                        let mut m = self.d_moe_mid.ptr;
                        let mut mq = self.d_flist_xq.ptr;
                        let mut msc = self.d_flist_xsc.ptr;
                        let mut cols = Q4_MOE_FF as i32;
                        let mut aq: [*mut c_void; 4] = [
                            (&mut m as *mut CUdeviceptr).cast(),
                            (&mut mq as *mut CUdeviceptr).cast(),
                            (&mut msc as *mut CUdeviceptr).cast(),
                            (&mut cols as *mut i32).cast(),
                        ];
                        self.launch_pdl(
                            self.fns.flist_quant_act,
                            (Q4_MOE_FF / 128) as u32,
                            Q4_TOP_K as u32,
                            32,
                            &mut aq,
                        )?;
                    }
                    // FLIST Down + Reduce + Shared
                    {
                        let mut c2 = w2_codes.dev_ptr();
                        let mut u2 = w2_u8_scales.dev_ptr();
                        let mut r2 = w2_row_scales.dev_ptr();
                        let mut o2 = w2_offsets.ptr;
                        let mut hb = half_bpws.ptr;
                        let mut lut = self.flist_lut.ptr;
                        let mut mq = self.d_flist_xq.ptr;
                        let mut msc = self.d_flist_xsc.ptr;
                        let mut ids = self.d_top8_ids.ptr;
                        let mut ws = self.d_top8_w.ptr;
                        let mut so = self.d_sh_out.ptr;
                        let mut sg = self.d_sh_gate.ptr;
                        let mut out = self.d_branch.ptr;
                        let mut ad: [*mut c_void; 13] = [
                            (&mut c2 as *mut CUdeviceptr).cast(),
                            (&mut u2 as *mut CUdeviceptr).cast(),
                            (&mut r2 as *mut CUdeviceptr).cast(),
                            (&mut o2 as *mut CUdeviceptr).cast(),
                            (&mut hb as *mut CUdeviceptr).cast(),
                            (&mut lut as *mut CUdeviceptr).cast(),
                            (&mut mq as *mut CUdeviceptr).cast(),
                            (&mut msc as *mut CUdeviceptr).cast(),
                            (&mut ids as *mut CUdeviceptr).cast(),
                            (&mut ws as *mut CUdeviceptr).cast(),
                            (&mut so as *mut CUdeviceptr).cast(),
                            (&mut sg as *mut CUdeviceptr).cast(),
                            (&mut out as *mut CUdeviceptr).cast(),
                        ];
                        if sh_overlap {
                            self.sh_wait_join()?;
                        }
                        self.launch_pdl(
                            self.fns.moe_flist_down_reduce,
                            (Q4_D / 2) as u32,
                            1,
                            256,
                            &mut ad,
                        )?;
                    }
                }
            }
            has_prev_branch = true;
            if loop_on {
                let ds = &self.loop_adapter.as_ref().unwrap().decode_scratch;
                if p == 0 && l + 1 == crate::loop_adapter::q4::Q4_LOOP_CORE_START {
                    self.run_q4_loop_fold_branch(
                        self.d_hc.ptr,
                        self.d_branch.ptr,
                        0,
                        0,
                        0,
                        self.d_hc_inj.ptr,
                        0,
                        ds.anchor.ptr,
                        1,
                    )?;
                    has_prev_branch = false;
                } else if p == 0 && l + 1 == crate::loop_adapter::q4::Q4_LOOP_CORE_END {
                    self.run_q4_loop_fold_branch(
                        self.d_hc.ptr,
                        self.d_branch.ptr,
                        0,
                        0,
                        0,
                        self.d_hc_inj.ptr,
                        0,
                        ds.m_prev.ptr,
                        1,
                    )?;
                    has_prev_branch = false;
                } else if p >= 1 {
                    if let Some(mix_slot) = crate::loop_adapter::q4::q4_mixer_slot_index(l) {
                        self.run_q4_loop_fold_branch(
                            self.d_hc.ptr,
                            self.d_branch.ptr,
                            0,
                            0,
                            0,
                            self.d_hc_inj.ptr,
                            0,
                            0,
                            1,
                        )?;
                        let copy_dst = if l + 1 == crate::loop_adapter::q4::Q4_LOOP_CORE_END {
                            ds.m_prev.ptr
                        } else {
                            0
                        };
                        self.run_q4_loop_mixer(
                            p,
                            mix_slot,
                            self.d_hc.ptr,
                            ds.m_prev.ptr,
                            ds.u.ptr,
                            ds.mid128.ptr,
                            copy_dst,
                            1,
                        )?;
                        has_prev_branch = false;
                    }
                }
            }
        }

        if !include_tail {
            return Ok(());
        }
        // Final HC fold + mix -> d_x[2048]
        self.run_hc_norm(&self.final_hc, self.d_branch.ptr, self.d_hc_inj.ptr)?;
        self.run_hc_mix(&self.final_hc)?;
        if !compute_logits {
            return Ok(());
        }

        // LM head [248320, 2048] -> greedy argmax or exact Top-64 sampling (`#506` / `#524`)
        if !self.allow_bitset_active && self.sampling_temp > 0.0 {
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                        self.d_last_logits_x.ptr,
                        self.d_x.ptr,
                        Q4_D * 4,
                        self.ctx.compute_stream,
                    ),
                    "DtoD(last_logits_x)",
                )?;
            }
            return self.enqueue_sample_rows(self.d_x.ptr, self.d_logits.ptr, 0, 1, false);
        }
        if !self.certified_rounding && self.sampling_temp <= 0.0 {
            if let (Some(ch), DenseWeight::Bf16(w_buf)) = (&self.cert_head, &self.lm_head) {
                let forbid_id = if self.forbid_thinking {
                    crate::qwen_bpe::QWEN_TOK_THINK_OPEN as i32
                } else {
                    -1
                };
                if !self.allow_bitset_active {
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                self.d_last_logits_x.ptr,
                                self.d_x.ptr,
                                Q4_D * 4,
                                self.ctx.compute_stream,
                            ),
                            "DtoD(last_logits_x)",
                        )?;
                    }
                    return ch.enqueue_greedy(
                        &self.ctx,
                        self.ctx.compute_stream,
                        w_buf.ptr,
                        self.d_x.ptr,
                        1,
                        self.d_argmax.ptr,
                        forbid_id,
                    );
                } else if let (Some(db), Some(db_snap)) =
                    (&self.d_allow_bitset, &self.d_logits_dirty_allow_bitset)
                {
                    // Issue #806: snapshot `d_allow_bitset` alongside `d_last_logits_x` inside
                    // CUDA Graph replay so lazy `read_logits()` always restores the exact mask
                    // active at generation time even after later mask updates/clears.
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                self.d_last_logits_x.ptr,
                                self.d_x.ptr,
                                Q4_D * 4,
                                self.ctx.compute_stream,
                            ),
                            "DtoD(last_logits_x)",
                        )?;
                        check_cu(
                            (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                db_snap.ptr,
                                db.ptr,
                                Q4_VOCAB / 8,
                                self.ctx.compute_stream,
                            ),
                            "DtoD(logits_dirty_allow_bitset)",
                        )?;
                    }
                    return ch.enqueue_greedy_masked(
                        &self.ctx,
                        self.ctx.compute_stream,
                        w_buf.ptr,
                        self.d_x.ptr,
                        1,
                        self.d_argmax.ptr,
                        db.ptr,
                        forbid_id,
                    );
                }
            }
        }
        self.lm_head_launch(self.d_x.ptr, self.d_logits.ptr, 1)?;
        self.mask_think_open_if_forbidden(self.d_logits.ptr, 1)?;
        {
            let mut lg = self.d_logits.ptr;
            let mut out = self.d_argmax.ptr;
            let mut args: [*mut c_void; 2] = [
                (&mut lg as *mut CUdeviceptr).cast(),
                (&mut out as *mut CUdeviceptr).cast(),
            ];
            self.launch(self.fns.argmax_vocab, 1, 1, 256, &mut args)?;
        }
        Ok(())
    }

    /// Execute one full forward step for `tok` via CUDA Graph replay, returning the greedy next token ID.
    pub fn forward_token(&mut self, tok: u32, compute_logits: bool) -> Result<u32, String> {
        let _nvtx_step = crate::nvtx_range!("Qwen4::Decode::Step");
        self.ctx.bind_current()?;
        self.wait_pending_gdn_commit()?;
        if self.pos >= self.max_ctx {
            return Err(format!(
                "ContextLimitReached: pos {} >= max_ctx {}",
                self.pos, self.max_ctx
            ));
        }
        if self.bounded_kv.is_none() {
            self.ensure_active_slot_kv_rw(self.pos, self.pos + 1)?;
        } else {
            self.compact_bounded_kv_if_full()?;
        }
        self.observe_tok_slice(&[tok]);
        let need_eager_mtp = if let Some(mtp) = &self.mtp {
            self.pos >= 1 && mtp.committed_pos + mtp.pending_toks.len() < self.pos
        } else {
            false
        };
        let mtp_prev_hc_ptr = if need_eager_mtp && self.active_slot != 0 {
            let mtp = self.mtp.as_ref().unwrap();
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                        mtp.d_prev_hc.ptr,
                        self.d_hc.ptr,
                        Q4_HC_D * 4,
                        self.ctx.compute_stream,
                    ),
                    "DtoD(mtp_prev_hc)",
                )?;
            }
            mtp.d_prev_hc.ptr
        } else {
            if need_eager_mtp {
                let hc_ptr = self.d_hc.ptr;
                self.enqueue_mtp_pending(hc_ptr, &[tok])?;
            }
            0
        };
        {
            let _nvtx_eng = crate::nvtx_range!("Qwen4::Decode::Engram_HtoD");
            self.upload_ple_embedding(tok)?;
        }
        unsafe {
            let meta = core::slice::from_raw_parts_mut(self.h_step_meta.host_ptr as *mut i32, 2);
            meta[0] = tok as i32;
            meta[1] = self.pos as i32;
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    self.d_step_meta.ptr,
                    self.h_step_meta.host_ptr.cast(),
                    8,
                    self.ctx.compute_stream,
                ),
                "cuMemcpyHtoDAsync(step_meta)",
            )?;
        }

        self.sync_bkv_qsa_step_meta(tok)?;
        let want_sparse = self.bounded_kv.is_none() && self.pos >= 2048;
        let want_qsa_cluster = want_sparse && self.pos >= 24_576;
        let want_qsa_q8_1567 = crate::generated_low_ir::qsa_dec_q8_eligible_1567_ir(
            ((self.pos + 1) >> 2) as u64,
            self.bounded_kv.is_some(),
            false,
        ) && self.qsa_q8_enabled_1567
            && self.qsa_idx_q8_1567.is_some();
        if self.decode_sparse_active != want_sparse
            || self.decode_qsa_cluster_active != want_qsa_cluster
            || self.decode_qsa_q8_active_1567 != want_qsa_q8_1567
        {
            self.decode_sparse_active = want_sparse;
            self.decode_qsa_cluster_active = want_qsa_cluster;
            self.decode_qsa_q8_active_1567 = want_qsa_q8_1567;
            self.decode_graph_logits = [None, None];
            self.decode_graph_nologits = [None, None];
            self.decode_prefix_graph = [None, None];
        }
        let dual_lut_on = self.ensure_dual_lut_step_1664(1)?;
        let eff_spilled_graph = if self.bevy_enabled {
            self.spilled_layers as u64
        } else {
            0
        };
        let use_graph = crate::generated_low_ir::q4_dual_lut_graph_allowed_1664_ir(
            self.active_slot as u64,
            eff_spilled_graph,
            dual_lut_on,
            self.graph_capture_failed,
            1,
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
            && !self.graph_capture_failed
            && self.spilled_layers > 0
            && self.bevy_enabled
            && self.resident_layers > 0
            && !self.loop_active();
        let par = self.ssm_parity as usize;
        if use_prefix_graph && self.decode_prefix_graph[par].is_none() {
            self.ctx.sync_compute()?;
            match CapturedGraphExec::capture(&self.ctx, |_| {
                self.record_forward_token_range(0, self.resident_layers, true, false, false)
            }) {
                Ok(graph) => {
                    self.decode_prefix_graph[par] = Some(graph);
                }
                Err(e) => {
                    eprintln!("[Qwen4GpuEngine] Prefix CUDA Graph capture disabled ({e})");
                    self.graph_capture_failed = true;
                }
            }
        }
        let need_capture = use_graph
            && if compute_logits {
                self.decode_graph_logits[par].is_none()
            } else {
                self.decode_graph_nologits[par].is_none()
            };
        if need_capture {
            self.ctx.sync_compute()?;
            match CapturedGraphExec::capture(&self.ctx, |_| {
                self.record_forward_token(compute_logits)
            }) {
                Ok(graph) => {
                    if compute_logits {
                        self.decode_graph_logits[par] = Some(graph);
                    } else {
                        self.decode_graph_nologits[par] = Some(graph);
                    }
                }
                Err(e) => {
                    eprintln!("[Qwen4GpuEngine] CUDA Graph capture disabled ({e})");
                    self.graph_capture_failed = true;
                }
            }
        }
        if use_prefix_graph {
            if let Some(graph) = &self.decode_prefix_graph[par] {
                let _nvtx_gr = crate::nvtx_range!("Qwen4::Decode::ResidentPrefixGraphReplay");
                graph.replay()?;
                self.record_forward_token_range(
                    self.resident_layers,
                    self.num_layers,
                    false,
                    true,
                    compute_logits,
                )?;
            } else {
                self.record_forward_token(compute_logits)?;
            }
        } else if compute_logits {
            if use_graph {
                if let Some(graph) = &self.decode_graph_logits[par] {
                    let _nvtx_gr = crate::nvtx_range!("Qwen4::Decode::CudaGraphReplay");
                    graph.replay()?;
                } else {
                    self.record_forward_token(true)?;
                }
            } else {
                self.record_forward_token(true)?;
            }
        } else if use_graph {
            if let Some(graph) = &self.decode_graph_nologits[par] {
                let _nvtx_gr = crate::nvtx_range!("Qwen4::Decode::CudaGraphReplay");
                graph.replay()?;
            } else {
                self.record_forward_token(false)?;
            }
        } else {
            self.record_forward_token(false)?;
        }

        self.pos += 1;
        self.has_decode_tokens = true;
        if let Some(ref mut bkv) = self.bounded_kv {
            bkv.eff_pos += 1;
        }
        self.compact_bounded_kv_if_full()?;
        if mtp_prev_hc_ptr != 0 {
            self.commit_mtp_kv_batch(mtp_prev_hc_ptr, &[tok], self.pos - 2)?;
        }
        if self.dflash2.is_some() {
            let head_ref = self.target_head_ref();
            if let Some(df2) = &mut self.dflash2 {
                df2.note_tokens(&[tok], head_ref)?;
                df2.commit_taps(1)?;
            }
        }
        if !compute_logits {
            if dual_lut_on {
                self.enqueue_dual_lut_window_ids_dtoh_1664()?;
            }
            self.ctx.sync_compute()?;
            if dual_lut_on {
                self.step_dual_lut_hot_promotion_1664(1)?;
            }
            return Ok(0);
        }

        let used_masked_cert_head = self.allow_bitset_active
            && !self.certified_rounding
            && self.sampling_temp <= 0.0
            && self.cert_head.is_some()
            && matches!(self.lm_head, DenseWeight::Bf16(_))
            && self.d_allow_bitset.is_some()
            && self.d_logits_dirty_allow_bitset.is_some();
        let used_cert_head = used_masked_cert_head
            || (!self.allow_bitset_active
                && !self.certified_rounding
                && (self.sampling_temp > 0.0
                    || (self.cert_head.is_some() && matches!(self.lm_head, DenseWeight::Bf16(_)))));
        self.logits_dirty.set(used_cert_head);
        self.logits_dirty_forbid
            .set(used_cert_head && self.forbid_thinking);
        self.logits_dirty_allow_bitset.set(used_masked_cert_head);

        if self.sampling_temp > 0.0 && !self.allow_bitset_active {
            if dual_lut_on {
                self.enqueue_dual_lut_window_ids_dtoh_1664()?;
            }
            self.ctx.sync_compute()?;
            if dual_lut_on {
                self.step_dual_lut_hot_promotion_1664(1)?;
            }
            let sampled = self.sample_row_from_pinned(0, self.pos - 1);
            self.observe_tok_slice(&[sampled]);
            return Ok(sampled);
        }

        let mut next_tok = 0i32;
        if dual_lut_on {
            self.enqueue_dual_lut_window_ids_dtoh_1664()?;
        }
        self.ctx.sync_compute()?;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoH_v2)(
                    (&mut next_tok as *mut i32).cast(),
                    self.d_argmax.ptr,
                    4,
                ),
                "cuMemcpyDtoH(argmax)",
            )?;
        }
        if dual_lut_on {
            self.step_dual_lut_hot_promotion_1664(1)?;
        }
        Ok(next_tok as u32)
    }

    /// Lean v3.2.0 `LowRustIR`-controlled Multi-4 Block-Quant launcher (`plan_q4_bq_multi4_v320_packed_ir`).
    /// Dispatches `B=1` Zero-SMEM (`kid=1`, `120 KiB` L1), `B<=8` `BN32+db` on `<96` SMs (`kid=2`, `96 KiB` L1),
    /// and `B<=8` `BN64+db` on `>=96` SMs (`kid=3`, `64 KiB` L1), eliminating SM120 `64 -> 100 KiB` SMEM cliffs (`0-ULP`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gemv_bq_multi4_launch(
        &self,
        t0: (&dense_quant::BlockQuantGpu, CUdeviceptr, i32),
        t1: (&dense_quant::BlockQuantGpu, CUdeviceptr, i32),
        t2: Option<(&dense_quant::BlockQuantGpu, CUdeviceptr, i32)>,
        t3: Option<(&dense_quant::BlockQuantGpu, CUdeviceptr, i32)>,
        x_f32: CUdeviceptr,
        xq_pre: CUdeviceptr,
        xsc_pre: CUdeviceptr,
        cols: i32,
        b: i32,
    ) -> Result<(), String> {
        let mut wm0 = t0.0.main.ptr;
        let mut wa0 = t0.0.aux.as_ref().map_or(0, |buf| buf.ptr);
        let mut ws0 = t0.0.scales_f16.ptr;
        let mut y0 = t0.1;
        let mut r0 = t0.2;

        let mut wm1 = t1.0.main.ptr;
        let mut wa1 = t1.0.aux.as_ref().map_or(0, |buf| buf.ptr);
        let mut ws1 = t1.0.scales_f16.ptr;
        let mut y1 = t1.1;
        let mut r1 = t1.2;

        let (mut wm2, mut wa2, mut ws2, mut y2, mut r2) = if let Some((bq, y, r)) = t2 {
            (
                bq.main.ptr,
                bq.aux.as_ref().map_or(0, |buf| buf.ptr),
                bq.scales_f16.ptr,
                y,
                r,
            )
        } else {
            (0, 0, 0, 0, 0)
        };
        let (mut wm3, mut wa3, mut ws3, mut y3, mut r3) = if let Some((bq, y, r)) = t3 {
            (
                bq.main.ptr,
                bq.aux.as_ref().map_or(0, |buf| buf.ptr),
                bq.scales_f16.ptr,
                y,
                r,
            )
        } else {
            (0, 0, 0, 0, 0)
        };

        let mut xf = x_f32;
        let mut xq = xq_pre;
        let mut xs = xsc_pre;
        let mut c = cols;
        let mut bb = b;
        let mut fmt = t0.0.fmt.as_kernel_fmt().unwrap_or(0);
        let mut args: [*mut c_void; 26] = [
            (&mut wm0 as *mut CUdeviceptr).cast(),
            (&mut wa0 as *mut CUdeviceptr).cast(),
            (&mut ws0 as *mut CUdeviceptr).cast(),
            (&mut y0 as *mut CUdeviceptr).cast(),
            (&mut r0 as *mut i32).cast(),
            (&mut wm1 as *mut CUdeviceptr).cast(),
            (&mut wa1 as *mut CUdeviceptr).cast(),
            (&mut ws1 as *mut CUdeviceptr).cast(),
            (&mut y1 as *mut CUdeviceptr).cast(),
            (&mut r1 as *mut i32).cast(),
            (&mut wm2 as *mut CUdeviceptr).cast(),
            (&mut wa2 as *mut CUdeviceptr).cast(),
            (&mut ws2 as *mut CUdeviceptr).cast(),
            (&mut y2 as *mut CUdeviceptr).cast(),
            (&mut r2 as *mut i32).cast(),
            (&mut wm3 as *mut CUdeviceptr).cast(),
            (&mut wa3 as *mut CUdeviceptr).cast(),
            (&mut ws3 as *mut CUdeviceptr).cast(),
            (&mut y3 as *mut CUdeviceptr).cast(),
            (&mut r3 as *mut i32).cast(),
            (&mut xf as *mut CUdeviceptr).cast(),
            (&mut xq as *mut CUdeviceptr).cast(),
            (&mut xs as *mut CUdeviceptr).cast(),
            (&mut c as *mut i32).cast(),
            (&mut bb as *mut i32).cast(),
            (&mut fmt as *mut i32).cast(),
        ];
        let tot_rows = (r0 + r1 + r2 + r3) as u32;
        let rows_aligned8 = u64::from(((r0 | r1 | r2 | r3) & 7) == 0);
        let sm_count = self.sm_count as u64;
        let plan = crate::generated_low_ir::plan_q4_bq_multi4_v320_packed_ir(
            tot_rows as u64,
            cols.max(0) as u64,
            b.max(0) as u64,
            u64::from(xq_pre != 0),
            fmt.max(0) as u64,
            rows_aligned8,
            sm_count,
        );
        let gx = (plan & 0xFFFF) as u32;
        let bx = ((plan >> 16) & 0xFFFF) as u32;
        let kid = (plan >> 32) & 0xFF;
        if t0.0.shared_q6
            || t1.0.shared_q6
            || t2.is_some_and(|a| a.0.shared_q6)
            || t3.is_some_and(|a| a.0.shared_q6)
        {
            if !t0.0.shared_q6
                || !t1.0.shared_q6
                || t2.is_some_and(|a| !a.0.shared_q6)
                || t3.is_some_and(|a| !a.0.shared_q6)
                || cols != 2048
                || !tot_rows.is_multiple_of(32)
            {
                return Err("mixed shared Q6 group".into());
            }
            if b == 1 && xq_pre == 0 {
                return self.launch_pdl(self.fns.share_b1, tot_rows / 32, 1, 128, &mut args);
            }
            if b > 8 {
                for (a, y, n) in [Some(t0), Some(t1), t2, t3].into_iter().flatten() {
                    self.gemv_bq_launch(a, x_f32, xq_pre, xsc_pre, y, n, cols, b, 0)?;
                }
                return Ok(());
            }
            if xq_pre == 0 {
                (xq, xs) = self.share_quant_one(self.ctx.compute_stream, x_f32, cols, b)?;
                args[21] = (&mut xq as *mut CUdeviceptr).cast();
                args[22] = (&mut xs as *mut CUdeviceptr).cast();
            }
            return self.launch_pdl(self.fns.share_input, tot_rows / 32, 1, 128, &mut args);
        }
        match kid {
            1 => return self.launch_pdl(self.fns.bq_gemv_multi4_b1, gx, 1, bx, &mut args),
            2 => {
                return self.launch_pdl(
                    self.fns.vf_bq_gemm_multi4_tc_bn32_b8,
                    gx,
                    1,
                    bx,
                    &mut args,
                );
            }
            3 => return self.launch_pdl(self.fns.vf_bq_gemm_multi4_tc_b8, gx, 1, bx, &mut args),
            _ => {}
        }
        if b >= 96
            && fmt != 3
            && xq_pre != 0
            && ((r0 | r1 | r2 | r3) & 63) == 0
            && (cols & 127) == 0
        {
            self.gemv_bq_launch(t0.0, x_f32, xq_pre, xsc_pre, t0.1, t0.2, cols, b, 0)?;
            self.gemv_bq_launch(t1.0, x_f32, xq_pre, xsc_pre, t1.1, t1.2, cols, b, 0)?;
            if let Some((bq2, y2p, r2v)) = t2 {
                self.gemv_bq_launch(bq2, x_f32, xq_pre, xsc_pre, y2p, r2v, cols, b, 0)?;
            }
            if let Some((bq3, y3p, r3v)) = t3 {
                self.gemv_bq_launch(bq3, x_f32, xq_pre, xsc_pre, y3p, r3v, cols, b, 0)?;
            }
            return Ok(());
        }
        if b >= 6 && fmt != 3 && xq_pre != 0 && ((r0 | r1 | r2 | r3) & 31) == 0 && (cols & 127) == 0
        {
            return self.launch(
                self.fns.vf_bq_gemm_multi4_tc_m16,
                tot_rows / 32,
                (b as u32).div_ceil(16),
                256,
                &mut args,
            );
        }
        self.launch_pdl(
            self.fns.bq_gemv_multi4_b8,
            tot_rows.div_ceil(16),
            (b as u32).div_ceil(8),
            256,
            &mut args,
        )
    }
}

impl Qwen4GpuEngine {
    pub(crate) fn validate_decode_slots(&self, n_slots: usize) -> Result<(), String> {
        if self.adaptive_q6 && n_slots > 1 {
            return Err("adaptive Q6 supports one decode slot".into());
        }
        if !(1..=32).contains(&n_slots) {
            return Err(format!("Qwen4 init_slots supports 1..=32, got {n_slots}"));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_shared_q6(
        &self,
        stream: crate::cuda_ffi::CUstream,
        x_f32: CUdeviceptr,
        mut xq: CUdeviceptr,
        mut xs: CUdeviceptr,
        rows: i32,
        cols: i32,
        b: i32,
        post_op: i32,
        args: &mut [*mut c_void; 12],
    ) -> Result<(), String> {
        if xq == 0 {
            (xq, xs) = self.share_quant_one(stream, x_f32, cols, b)?;
        }
        args[4] = (&mut xq as *mut CUdeviceptr).cast();
        args[5] = (&mut xs as *mut CUdeviceptr).cast();
        let gy = (b as u32).div_ceil(8);
        if cols == 2048 && post_op == 0 && rows % 32 == 0 {
            return self.launch_pdl_on_stream(
                stream,
                self.fns.share_one,
                rows as u32 / 32,
                gy,
                128,
                args,
            );
        }
        if cols == 4096 && rows == 2048 {
            return self.launch_pdl_on_stream(
                stream,
                if gy == 1 {
                    self.fns.share_output
                } else {
                    self.fns.share_many
                },
                256,
                gy,
                256,
                args,
            );
        }
        Err("unsupported shared Q6 shape".into())
    }

    pub(crate) fn share_quant_one(
        &self,
        stream: crate::cuda_ffi::CUstream,
        mut x: CUdeviceptr,
        mut cols: i32,
        b: i32,
    ) -> Result<(CUdeviceptr, CUdeviceptr), String> {
        if b != 1 || x == 0 || !matches!(cols, 2048 | 4096) {
            return Err("unsupported shared Q6 activation".into());
        }
        let mut q = self.d_flist_xq.ptr;
        let mut s = self.d_flist_xsc.ptr;
        let mut args: [*mut c_void; 4] = [
            (&mut x as *mut CUdeviceptr).cast(),
            (&mut q as *mut CUdeviceptr).cast(),
            (&mut s as *mut CUdeviceptr).cast(),
            (&mut cols as *mut i32).cast(),
        ];
        self.launch_pdl_on_stream(
            stream,
            self.fns.bq_i8_quant_act_w8,
            cols as u32 / 1024,
            1,
            256,
            &mut args,
        )?;
        Ok((q, s))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gemv_bq_launch(
        &self,
        bq: &dense_quant::BlockQuantGpu,
        x_f32: CUdeviceptr,
        xq_pre: CUdeviceptr,
        xsc_pre: CUdeviceptr,
        y: CUdeviceptr,
        rows: i32,
        cols: i32,
        b: i32,
        post_op: i32,
    ) -> Result<(), String> {
        let mut wm = bq.main.ptr;
        let mut wa = bq.aux.as_ref().map_or(0, |buf| buf.ptr);
        let mut ws = bq.scales_f16.ptr;
        let mut xf = x_f32;
        let mut xq = xq_pre;
        let mut xs = xsc_pre;
        let mut yo = y;
        let mut r = rows;
        let mut c = cols;
        let mut bb = b;
        let mut fmt = bq.fmt.as_kernel_fmt().unwrap_or(0);
        check_gemv_bq_prequant_invariant(b, fmt, xq_pre, xsc_pre)?;
        let mut po = post_op;
        let mut args: [*mut c_void; 12] = [
            (&mut wm as *mut CUdeviceptr).cast(),
            (&mut wa as *mut CUdeviceptr).cast(),
            (&mut ws as *mut CUdeviceptr).cast(),
            (&mut xf as *mut CUdeviceptr).cast(),
            (&mut xq as *mut CUdeviceptr).cast(),
            (&mut xs as *mut CUdeviceptr).cast(),
            (&mut yo as *mut CUdeviceptr).cast(),
            (&mut r as *mut i32).cast(),
            (&mut c as *mut i32).cast(),
            (&mut bb as *mut i32).cast(),
            (&mut fmt as *mut i32).cast(),
            (&mut po as *mut i32).cast(),
        ];
        if bq.shared_q6 {
            return self.launch_shared_q6(
                self.ctx.compute_stream,
                x_f32,
                xq,
                xs,
                rows,
                cols,
                b,
                post_op,
                &mut args,
            );
        }
        let pf64_ctas = (rows as u32 / 64).saturating_mul((b as u32).div_ceil(128));
        if b >= 96
            && pf64_ctas >= 32
            && fmt != 3
            && xq_pre != 0
            && post_op == 0
            && (rows & 63) == 0
            && (cols & 127) == 0
        {
            let mut yf = y;
            let mut yb_null: CUdeviceptr = 0;
            let mut mv = b;
            let mut nv = rows;
            let mut kv = cols;
            let mut fv = fmt;
            let mut po_i = post_op;
            let mut tc_args: [*mut c_void; 12] = [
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
                (&mut po_i as *mut i32).cast(),
            ];
            return self.launch_pdl(
                self.fns.pf_bq_gemm_tc_64x128,
                (rows as u32) / 64,
                (b as u32).div_ceil(128),
                256,
                &mut tc_args,
            );
        }
        if (b >= 6 || (b >= 2 && (cols >= 4096 || rows >= 2048)))
            && fmt != 3
            && xq_pre != 0
            && (rows & 7) == 0
            && (cols & 127) == 0
        {
            return self.launch_pdl(
                self.fns.vf_bq_gemm_tc_m16,
                (rows as u32) / 8,
                (b as u32).div_ceil(16),
                128,
                &mut args,
            );
        }
        let gy = (b as u32).div_ceil(8);
        if rows <= 640 && cols >= 2048 {
            self.launch_pdl(
                self.fns.bq_gemv_small_b8,
                (rows as u32).div_ceil(2),
                gy,
                256,
                &mut args,
            )
        } else if rows <= 4096 && cols <= 4096 {
            self.launch_pdl(
                self.fns.bq_gemv_1r_b8,
                (rows as u32).div_ceil(8),
                gy,
                256,
                &mut args,
            )
        } else {
            self.launch_pdl(
                self.fns.bq_gemv_b8,
                (rows as u32).div_ceil(16),
                gy,
                256,
                &mut args,
            )
        }
    }
}
