//! `Qwen4-35B-A3B` Single-Stream Decode & 40-Layer CUDA Graph Capture/Replay (`#482`, `#505`).
use core::ffi::c_void;

use crate::cuda_ffi::{check_cu, CUdeviceptr};

use super::*;

impl Qwen4GpuEngine {
    pub(super) fn record_forward_token(&self, compute_logits: bool) -> Result<(), String> {
        let mut meta = self.d_step_meta.ptr;

        // 1. Embed -> hc[4, 2048]
        {
            let mut emb = self.embed_tokens.dev_ptr();
            let mut out = self.d_hc.ptr;
            let mut args: [*mut c_void; 3] = [
                (&mut emb as *mut CUdeviceptr).cast(),
                (&mut meta as *mut CUdeviceptr).cast(),
                (&mut out as *mut CUdeviceptr).cast(),
            ];
            self.launch(self.fns.embed_hc4, (Q4_D / 256) as u32, 1, 256, &mut args)?;
        }

        let mut has_prev_branch = false;

        for l in 0..Q4_LAYERS {
            // Attention HC norm (folding previous layer's MoE branch if l > 0)
            {
                let _nvtx_hc = crate::nvtx_range!("Qwen4::Decode::L{:02}::HC_Attn", l);
                let br_ptr = if has_prev_branch {
                    self.d_branch.ptr
                } else {
                    0
                };
                let ij_ptr = if has_prev_branch {
                    self.d_hc_inj.ptr
                } else {
                    0
                };
                self.run_hc_norm(&self.layers[l].attn_hc, br_ptr, ij_ptr)?;
                self.run_hc_mix(&self.layers[l].attn_hc)?;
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

            self.step_attn_layer_decode(l)?;

            // MLP HC norm (folding attention branch) + mix
            {
                let _nvtx_hc = crate::nvtx_range!("Qwen4::Decode::L{:02}::HC_MLP", l);
                self.run_hc_norm(&self.layers[l].mlp_hc, self.d_branch.ptr, self.d_hc_inj.ptr)?;
                self.run_hc_mix(&self.layers[l].mlp_hc)?;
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

            // Shared expert + Router Top-8 (fused router+shared_gate & gate+up+swiglu, -120 launches/tok)
            let layer = &self.layers[l];
            let moe_tier = if layer.moe.is_resident() {
                "Resident"
            } else {
                "Spilled"
            };
            let _nvtx_moe = crate::nvtx_range!("Qwen4::Decode::L{:02}::MoE::{}", l, moe_tier);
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
                let mut ids = self.d_top8_ids.ptr;
                let mut ws = self.d_top8_w.ptr;
                let mut args: [*mut c_void; 3] = [
                    (&mut rl as *mut CUdeviceptr).cast(),
                    (&mut ids as *mut CUdeviceptr).cast(),
                    (&mut ws as *mut CUdeviceptr).cast(),
                ];
                self.launch(self.fns.moe_router_top8, 1, 1, 256, &mut args)?;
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
                    self.launch(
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
                    self.launch(
                        self.fns.bq_shared_gate_up_swiglu_b8,
                        (Q4_MOE_FF / 2) as u32,
                        1,
                        256,
                        &mut args,
                    )?;
                }
                _ => {
                    self.gemv_dense(
                        &layer.shared_gate_proj,
                        self.d_x.ptr,
                        self.d_sh_g.ptr,
                        Q4_MOE_FF as i32,
                        Q4_D as i32,
                        0,
                    )?;
                    self.gemv_dense(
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
                    self.launch(
                        self.fns.shared_swiglu,
                        (Q4_MOE_FF / 256) as u32,
                        1,
                        256,
                        &mut args,
                    )?;
                }
            }
            self.gemv_dense(
                &layer.shared_down_proj,
                self.d_sh_mid.ptr,
                self.d_sh_out.ptr,
                Q4_D as i32,
                Q4_MOE_FF as i32,
                0,
            )?;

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
                    self.launch(
                        self.fns.moe_nvfp4_up_swiglu,
                        (Q4_MOE_FF / 8) as u32,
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
                    self.launch(
                        self.fns.moe_nvfp4_down_reduce,
                        (Q4_D / 8) as u32,
                        1,
                        256,
                        &mut a2,
                    )?;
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
                        self.launch(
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
                        self.launch(
                            self.fns.moe_flist_up_swiglu,
                            (Q4_MOE_FF / 16) as u32,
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
                        self.launch(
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
                        self.launch(
                            self.fns.moe_flist_down_reduce,
                            (Q4_D / 8) as u32,
                            1,
                            256,
                            &mut ad,
                        )?;
                    }
                }
            }
            has_prev_branch = true;
        }

        // Final HC fold + mix -> d_x[2048]
        self.run_hc_norm(&self.final_hc, self.d_branch.ptr, self.d_hc_inj.ptr)?;
        self.run_hc_mix(&self.final_hc)?;
        if !compute_logits {
            return Ok(());
        }

        // LM head [248320, 2048] -> greedy argmax (`0-ULP` Certified Head fast path when active, `#506`)
        if !self.allow_bitset_active {
            if let (Some(ch), DenseWeight::Bf16(w_buf)) = (&self.cert_head, &self.lm_head) {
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
                let forbid_id = if self.forbid_thinking {
                    crate::qwen_bpe::QWEN_TOK_THINK_OPEN as i32
                } else {
                    -1
                };
                return ch.enqueue_greedy(
                    &self.ctx,
                    self.ctx.compute_stream,
                    w_buf.ptr,
                    self.d_x.ptr,
                    1,
                    self.d_argmax.ptr,
                    forbid_id,
                );
            }
        }
        self.gemv_dense(
            &self.lm_head,
            self.d_x.ptr,
            self.d_logits.ptr,
            Q4_VOCAB as i32,
            Q4_D as i32,
            0,
        )?;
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
        if self.pos >= self.max_ctx {
            return Err(format!(
                "ContextLimitReached: pos {} >= max_ctx {}",
                self.pos, self.max_ctx
            ));
        }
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

        let use_graph = self.active_slot == 0 && !self.graph_capture_failed;
        let need_capture = use_graph
            && if compute_logits {
                self.decode_graph_logits.is_none()
            } else {
                self.decode_graph_nologits.is_none()
            };
        if need_capture {
            self.ctx.sync_compute()?;
            match CapturedGraphExec::capture(&self.ctx, |_| {
                self.record_forward_token(compute_logits)
            }) {
                Ok(graph) => {
                    if compute_logits {
                        self.decode_graph_logits = Some(graph);
                    } else {
                        self.decode_graph_nologits = Some(graph);
                    }
                }
                Err(e) => {
                    eprintln!("[Qwen4GpuEngine] CUDA Graph capture disabled ({e})");
                    self.graph_capture_failed = true;
                }
            }
        }
        if compute_logits {
            if use_graph {
                if let Some(graph) = &self.decode_graph_logits {
                    let _nvtx_gr = crate::nvtx_range!("Qwen4::Decode::CudaGraphReplay");
                    graph.replay()?;
                } else {
                    self.record_forward_token(true)?;
                }
            } else {
                self.record_forward_token(true)?;
            }
        } else if use_graph {
            if let Some(graph) = &self.decode_graph_nologits {
                let _nvtx_gr = crate::nvtx_range!("Qwen4::Decode::CudaGraphReplay");
                graph.replay()?;
            } else {
                self.record_forward_token(false)?;
            }
        } else {
            self.record_forward_token(false)?;
        }

        self.pos += 1;
        if let Some(df2) = &mut self.dflash2 {
            df2.commit_taps(1)?;
        }
        if !compute_logits {
            self.ctx.sync_compute()?;
            return Ok(0);
        }

        let used_cert_head = !self.allow_bitset_active
            && self.cert_head.is_some()
            && matches!(self.lm_head, DenseWeight::Bf16(_));
        self.logits_dirty.set(used_cert_head);
        self.logits_dirty_forbid
            .set(used_cert_head && self.forbid_thinking);

        let mut next_tok = 0i32;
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
        Ok(next_tok as u32)
    }
}
