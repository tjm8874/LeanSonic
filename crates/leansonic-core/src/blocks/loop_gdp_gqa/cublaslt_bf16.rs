//! `LoopGdpGqaEngine` bindings delegating `CublasLtBf16` to `crate::cublaslt_bf16_fp8` (`#1527` Phase 2).
#![allow(unused_imports)]
pub use crate::cublaslt_bf16_fp8::*;
use crate::cuda_ffi::{CUdeviceptr, DeviceBuf};
use crate::generated_low_ir::*;
use crate::generated_spec::*;
use core::ffi::c_void;
use std::collections::HashMap;

impl super::LoopGdpGqaEngine {
    pub fn use_fp8_prefill(&self) -> bool {
        self.use_fp8_prefill
    }

    pub fn set_use_fp8_mlp_cache(&mut self, enable: bool) {
        self.prefill_state.use_fp8_mlp_cache.set(enable);
        if !enable {
            self.prefill_state.clear_mlp_cache();
        }
    }

    pub fn clear_fp8_mlp_cache(&self) {
        self.prefill_state.clear_mlp_cache();
    }

    pub fn rec_mlp_fp8_cache_bytes(&self) -> usize {
        self.prefill_state.mlp_cache_bytes()
    }

    pub fn rec_mlp_fp8_cache_entries(&self) -> usize {
        self.prefill_state.mlp_cache_entries()
    }

    pub fn set_fp8_mlp_vram_budget_override(&self, budget: Option<usize>) {
        self.prefill_state.vram_budget_override.set(budget);
    }

    pub fn set_fp8_fault_mode(&self, mode: Fp8FaultMode) {
        self.prefill_state.fp8_fault_mode.set(mode);
        if let Some(ref lt) = self.cublaslt {
            lt.clear_fp8_plans();
        }
    }

    pub fn reset_prefill_stats(&self) {
        self.prefill_state.stats.set(Dory2PrefillStats::default());
    }

    pub fn prefill_stats(&self) -> Dory2PrefillStats {
        self.prefill_state.stats.get()
    }

    pub fn poison_x_scratch_bytes(&self, byte_val: u8) -> Result<(), String> {
        let word = u32::from_ne_bytes([byte_val; 4]);
        let words = self.x_bf16_scratch.byte_len / 4;
        unsafe {
            crate::cuda_ffi::check_cu(
                (self.ctx.api.cuMemsetD32Async)(
                    self.x_bf16_scratch.ptr,
                    word,
                    words,
                    self.ctx.compute_stream,
                ),
                "poison_x_scratch_bytes",
            )
        }
    }

    fn ensure_x_scratch_format(
        &self,
        src_ptr: CUdeviceptr,
        elems: usize,
        relu2_mode: bool,
        req_fmt: u64,
    ) -> Result<(), String> {
        let cur = self.prefill_state.x_scratch.get();
        let cur_gen = self.prefill_state.x_gen.get();
        if dory2_shared_input_cache_hit_1457_ir(
            cur.fmt,
            req_fmt,
            cur.src_ptr,
            src_ptr,
            cur.elems as u64,
            elems as u64,
            cur.relu2,
            relu2_mode,
            cur.gen,
            cur_gen,
        ) {
            return Ok(());
        }
        let mut st = self.prefill_state.stats.get();
        if req_fmt == DORY2_SCRATCH_FMT_FP8_1457_SSOT {
            self.convert_f32_to_fp8_scratch(src_ptr, elems, relu2_mode)?;
            st.fp8_x_convs += 1;
        } else if relu2_mode {
            self.convert_relu2_to_bf16_scratch(src_ptr, elems)?;
            st.bf16_x_convs += 1;
        } else {
            self.convert_f32_to_bf16_scratch(src_ptr, elems)?;
            st.bf16_x_convs += 1;
        }
        self.prefill_state.stats.set(st);
        self.prefill_state.x_scratch.set(SharedInputScratchState {
            fmt: req_fmt,
            src_ptr,
            elems,
            relu2: relu2_mode,
            gen: cur_gen,
        });
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_dequant_q8_to_fp8(
        &self,
        w_i8_ptr: CUdeviceptr,
        w_scale_f16_ptr: CUdeviceptr,
        dst_fp8_ptr: CUdeviceptr,
        dst_scale_ptr: CUdeviceptr,
        n_out: usize,
        k_in: usize,
        amax: f32,
    ) -> Result<(), String> {
        let octets = (n_out * k_in) >> 3;
        let ws = (amax / 448.0_f32).max(1e-12_f32);
        let inv_ws = 1.0_f32 / ws;
        let mut pwi = w_i8_ptr;
        let mut pws = w_scale_f16_ptr;
        let mut pwf = dst_fp8_ptr;
        let mut pdws = dst_scale_ptr;
        let mut pinv = inv_ws;
        let mut psc = ws;
        let mut poct = octets as i32;
        let mut args: [*mut c_void; 7] = [
            (&mut pwi as *mut CUdeviceptr).cast(),
            (&mut pws as *mut CUdeviceptr).cast(),
            (&mut pwf as *mut CUdeviceptr).cast(),
            (&mut pdws as *mut CUdeviceptr).cast(),
            (&mut pinv as *mut f32).cast(),
            (&mut psc as *mut f32).cast(),
            (&mut poct as *mut i32).cast(),
        ];
        unsafe {
            self.launch(
                self.fns.dequant_q8_to_fp8,
                ((octets as u32).div_ceil(256), 1, 1),
                (256, 1, 1),
                &mut args,
                self.ctx.compute_stream,
            )?;
        }
        let mut st = self.prefill_state.stats.get();
        st.fp8_w_convs += 1;
        self.prefill_state.stats.set(st);
        Ok(())
    }

    fn resolve_fp8_weight_ptrs(
        &self,
        w_i8_ptr: CUdeviceptr,
        w_scale_f16_ptr: CUdeviceptr,
        n_out: usize,
        k_in: usize,
        amax: f32,
        allow_rec_mlp_cache: bool,
    ) -> Result<(CUdeviceptr, CUdeviceptr), String> {
        let mat_bytes = n_out * k_in;
        if allow_rec_mlp_cache && mat_bytes == DORY2_REC_MLP_MATRIX_BYTES_1458_SSOT {
            let key = RecMlpWeightKey {
                w_i8_ptr,
                w_scale_ptr: w_scale_f16_ptr,
                n_out,
                k_in,
            };
            {
                let pool_ref = self.prefill_state.rec_mlp_pool.borrow();
                if let Some(pool) = pool_ref.as_ref() {
                    if let Some(&(wp, sp)) = pool.slots.get(&key) {
                        let mut st = self.prefill_state.stats.get();
                        st.fp8_w_cache_hits += 1;
                        self.prefill_state.stats.set(st);
                        return Ok((wp, sp));
                    }
                }
            }
            let free_vram = self
                .prefill_state
                .vram_budget_override
                .get()
                .unwrap_or_else(|| self.ctx.mem_info().map_or(0, |(free, _)| free));
            let needed = if self.prefill_state.rec_mlp_pool.borrow().is_some() {
                0
            } else {
                DORY2_REC_MLP_TOTAL_E4M3_BYTES_1458_SSOT + DORY2_REC_MLP_SCALE_POOL_BYTES_1458_SSOT
            };
            let total_toks = self.prefill_state.cur_prefill_total_tokens.get();
            if dory2_rec_mlp_fp8_cache_admit_1458_ir(
                self.prefill_state.use_fp8_mlp_cache.get(),
                self.use_fp8_prefill,
                !self.is_bf16_weights,
                self.num_loops as u64,
                total_toks as u64,
                self.effective_prefill_chunk as u64,
                free_vram as u64,
                needed as u64,
            ) {
                let mut pool_opt = self.prefill_state.rec_mlp_pool.borrow_mut();
                if pool_opt.is_none() {
                    let e4m3_pool = DeviceBuf::alloc_zeroed(
                        &self.ctx,
                        DORY2_REC_MLP_TOTAL_E4M3_BYTES_1458_SSOT,
                    )?;
                    let scale_pool = DeviceBuf::alloc_zeroed(
                        &self.ctx,
                        DORY2_REC_MLP_SCALE_POOL_BYTES_1458_SSOT,
                    )?;
                    *pool_opt = Some(RecMlpFp8Pool {
                        e4m3_pool,
                        scale_pool,
                        slots: HashMap::with_capacity(DORY2_REC_MLP_MATRIX_COUNT_1458_SSOT),
                    });
                }
                if let Some(pool) = pool_opt.as_mut() {
                    let idx = pool.slots.len();
                    if idx < DORY2_REC_MLP_MATRIX_COUNT_1458_SSOT {
                        let wp = pool.e4m3_pool.ptr
                            + (idx * DORY2_REC_MLP_MATRIX_BYTES_1458_SSOT) as u64;
                        let sp = pool.scale_pool.ptr + (idx * 4) as u64;
                        self.launch_dequant_q8_to_fp8(
                            w_i8_ptr,
                            w_scale_f16_ptr,
                            wp,
                            sp,
                            n_out,
                            k_in,
                            amax,
                        )?;
                        pool.slots.insert(key, (wp, sp));
                        return Ok((wp, sp));
                    }
                }
            }
        }
        let d_w_scale = self.fp8_scales.ptr + 8;
        self.launch_dequant_q8_to_fp8(
            w_i8_ptr,
            w_scale_f16_ptr,
            self.w_bf16_scratch.ptr,
            d_w_scale,
            n_out,
            k_in,
            amax,
        )?;
        Ok((self.w_bf16_scratch.ptr, d_w_scale))
    }

    /// `#1452` / `#1457` / `#1458` / `#1459`: Blackwell `cuBLASLt` BF16 (default) & opt-in FP8
    /// Prefill GEMM (`B >= 128`). Pre-resolves FP8 plan BEFORE any X or W conversion, guarantees
    /// typed shared-input scratch coherence, and checks all scale/matmul statuses fail-closed.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_run_linear_cublaslt_bf16(
        &self,
        lin: &super::Dory2Linear,
        x_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        out_gate_ptr: CUdeviceptr,
        b: usize,
        accum_mode: i32,
        shared_input: bool,
        relu2_input: bool,
        allow_rec_mlp_cache: bool,
    ) -> Result<bool, String> {
        if b < 128 {
            return Ok(false);
        }
        let Some(ref lt) = self.cublaslt else {
            return Ok(false);
        };
        let stream = self.ctx.compute_stream;
        let max_w_elems = super::DORY2_FFN * super::DORY2_D;
        let fault = self.prefill_state.fp8_fault_mode.get();

        // 1. Pre-plan FP8 E4M3 path (`#1457`) BEFORE converting X or W!
        if let super::Dory2Linear::Q8Split {
            w_i8,
            w_scale_f16,
            n_out,
            k_in,
            amax,
        } = lin
        {
            if dory2_fp8_shape_eligible_1457_ir(
                self.use_fp8_prefill,
                b as u64,
                *n_out as u64,
                *k_in as u64,
                max_w_elems as u64,
                DORY2_FP8_MIN_DIM_1452_SSOT as u64,
                shared_input,
            ) {
                if lt.has_fp8_plan(*n_out, b, *k_in, fault)? {
                    let d_x_scale = self.fp8_scales.ptr + 4;
                    if shared_input || relu2_input {
                        self.ensure_x_scratch_format(
                            x_ptr,
                            b * *k_in,
                            relu2_input,
                            DORY2_SCRATCH_FMT_FP8_1457_SSOT,
                        )?;
                    } else {
                        self.prefill_state.invalidate_x_scratch();
                        self.ensure_x_scratch_format(
                            x_ptr,
                            b * *k_in,
                            false,
                            DORY2_SCRATCH_FMT_FP8_1457_SSOT,
                        )?;
                    }
                    let (w_fp8_ptr, d_w_scale) = self.resolve_fp8_weight_ptrs(
                        w_i8.ptr,
                        w_scale_f16.ptr,
                        *n_out,
                        *k_in,
                        *amax,
                        allow_rec_mlp_cache,
                    )?;
                    let (dst_ptr, beta) = match accum_mode {
                        0 => (out_ptr, 0.0_f32),
                        1 => (out_ptr, 1.0_f32),
                        2 => (self.u_buf.ptr, 0.0_f32),
                        _ => (out_ptr, 0.0_f32),
                    };
                    lt.gemm_fp8_f32_checked(
                        w_fp8_ptr,
                        self.x_bf16_scratch.ptr,
                        d_w_scale,
                        d_x_scale,
                        dst_ptr,
                        b,
                        *n_out,
                        *k_in,
                        beta,
                        self.cublaslt_ws.ptr,
                        stream,
                        fault,
                    )?;
                    if accum_mode == 2 || accum_mode == 3 {
                        self.launch_gated_accum(
                            out_ptr,
                            dst_ptr,
                            out_gate_ptr,
                            b,
                            *n_out,
                            accum_mode,
                        )?;
                    }
                    return Ok(true);
                } else {
                    let mut st = self.prefill_state.stats.get();
                    st.fp8_plan_fallbacks += 1;
                    self.prefill_state.stats.set(st);
                }
            }
        }

        // 2. Default BF16 Tensor Core path (also exact fallback when FP8 plan is absent).
        let (w_bf16_ptr, n_out, k_in) = match lin {
            super::Dory2Linear::Q8Split {
                w_i8,
                w_scale_f16,
                n_out,
                k_in,
                ..
            } if (*n_out * *k_in) <= max_w_elems && ((*n_out * *k_in) & 7) == 0 => {
                let octets = (*n_out * *k_in) >> 3;
                let mut pwi = w_i8.ptr;
                let mut pws = w_scale_f16.ptr;
                let mut pwb = self.w_bf16_scratch.ptr;
                let mut poct = octets as i32;
                let mut args: [*mut c_void; 4] = [
                    (&mut pwi as *mut CUdeviceptr).cast(),
                    (&mut pws as *mut CUdeviceptr).cast(),
                    (&mut pwb as *mut CUdeviceptr).cast(),
                    (&mut poct as *mut i32).cast(),
                ];
                unsafe {
                    self.launch(
                        self.fns.dequant_q8_to_bf16,
                        ((octets as u32).div_ceil(256), 1, 1),
                        (256, 1, 1),
                        &mut args,
                        stream,
                    )?;
                }
                let mut st = self.prefill_state.stats.get();
                st.bf16_w_convs += 1;
                self.prefill_state.stats.set(st);
                (self.w_bf16_scratch.ptr, *n_out, *k_in)
            }
            super::Dory2Linear::Bf16 {
                w_bf16,
                n_out,
                k_in,
            } if (*n_out * *k_in) <= max_w_elems => (w_bf16.ptr, *n_out, *k_in),
            _ => return Ok(false),
        };
        if shared_input || relu2_input {
            self.ensure_x_scratch_format(
                x_ptr,
                b * k_in,
                relu2_input,
                DORY2_SCRATCH_FMT_BF16_1457_SSOT,
            )?;
        } else {
            self.prefill_state.invalidate_x_scratch();
            self.ensure_x_scratch_format(x_ptr, b * k_in, false, DORY2_SCRATCH_FMT_BF16_1457_SSOT)?;
        }
        let (dst_ptr, beta) = match accum_mode {
            0 => (out_ptr, 0.0_f32),
            1 => (out_ptr, 1.0_f32),
            2 => (self.u_buf.ptr, 0.0_f32),
            _ => (out_ptr, 0.0_f32),
        };
        lt.gemm_bf16_f32(
            w_bf16_ptr,
            self.x_bf16_scratch.ptr,
            dst_ptr,
            b,
            n_out,
            k_in,
            beta,
            self.cublaslt_ws.ptr,
            stream,
        )?;
        if accum_mode == 2 || accum_mode == 3 {
            self.launch_gated_accum(out_ptr, dst_ptr, out_gate_ptr, b, n_out, accum_mode)?;
        }
        Ok(true)
    }

    fn launch_gated_accum(
        &self,
        out_ptr: CUdeviceptr,
        dst_ptr: CUdeviceptr,
        out_gate_ptr: CUdeviceptr,
        b: usize,
        n_out: usize,
        accum_mode: i32,
    ) -> Result<(), String> {
        let mut pd = out_ptr;
        let mut ps = dst_ptr;
        let mut pg = out_gate_ptr;
        let mut pb = b as i32;
        let mut pn = n_out as i32;
        let mut padd = if accum_mode == 2 { 1i32 } else { 0i32 };
        let mut args: [*mut c_void; 6] = [
            (&mut pd as *mut CUdeviceptr).cast(),
            (&mut ps as *mut CUdeviceptr).cast(),
            (&mut pg as *mut CUdeviceptr).cast(),
            (&mut pb as *mut i32).cast(),
            (&mut pn as *mut i32).cast(),
            (&mut padd as *mut i32).cast(),
        ];
        unsafe {
            self.launch(
                self.fns.gated_accum_f32,
                (((n_out >> 2) as u32).div_ceil(256), b as u32, 1),
                (256, 1, 1),
                &mut args,
                self.ctx.compute_stream,
            )
        }
    }

    pub(super) fn convert_f32_to_fp8_scratch(
        &self,
        src_ptr: CUdeviceptr,
        elems: usize,
        relu2_mode: bool,
    ) -> Result<(), String> {
        let stream = self.ctx.compute_stream;
        let d_amax = self.fp8_scales.ptr;
        let d_x_scale = self.fp8_scales.ptr + 4;
        unsafe {
            crate::cuda_ffi::check_cu(
                (self.ctx.api.cuMemsetD32Async)(d_amax, 0, 1, stream),
                "fp8 amax zero",
            )?;
        }
        let quads = elems >> 2;
        let mut px = src_ptr;
        let mut pa = d_amax;
        let mut pq = quads as i32;
        let mut pr = if relu2_mode { 1i32 } else { 0i32 };
        let mut args1: [*mut c_void; 4] = [
            (&mut px as *mut CUdeviceptr).cast(),
            (&mut pa as *mut CUdeviceptr).cast(),
            (&mut pq as *mut i32).cast(),
            (&mut pr as *mut i32).cast(),
        ];
        unsafe {
            self.launch(
                self.fns.f32_amax_f32,
                (((quads as u32).div_ceil(256)).min(256), 1, 1),
                (256, 1, 1),
                &mut args1,
                stream,
            )?;
        }
        let mut px2 = src_ptr;
        let mut pdst = self.x_bf16_scratch.ptr;
        let mut pa2 = d_amax;
        let mut pxs = d_x_scale;
        let mut pq2 = quads as i32;
        let mut pr2 = if relu2_mode { 1i32 } else { 0i32 };
        let mut args2: [*mut c_void; 6] = [
            (&mut px2 as *mut CUdeviceptr).cast(),
            (&mut pdst as *mut CUdeviceptr).cast(),
            (&mut pa2 as *mut CUdeviceptr).cast(),
            (&mut pxs as *mut CUdeviceptr).cast(),
            (&mut pq2 as *mut i32).cast(),
            (&mut pr2 as *mut i32).cast(),
        ];
        unsafe {
            self.launch(
                self.fns.f32_to_fp8_vec,
                ((quads as u32).div_ceil(256), 1, 1),
                (256, 1, 1),
                &mut args2,
                stream,
            )
        }
    }

    pub(super) fn convert_f32_to_bf16_scratch(
        &self,
        src_ptr: CUdeviceptr,
        elems: usize,
    ) -> Result<(), String> {
        let quads = elems >> 2;
        let mut px = src_ptr;
        let mut pdst = self.x_bf16_scratch.ptr;
        let mut pq = quads as i32;
        let mut args: [*mut c_void; 3] = [
            (&mut px as *mut CUdeviceptr).cast(),
            (&mut pdst as *mut CUdeviceptr).cast(),
            (&mut pq as *mut i32).cast(),
        ];
        unsafe {
            self.launch(
                self.fns.f32_to_bf16_vec,
                ((quads as u32).div_ceil(256), 1, 1),
                (256, 1, 1),
                &mut args,
                self.ctx.compute_stream,
            )
        }
    }

    pub(super) fn convert_relu2_to_bf16_scratch(
        &self,
        src_ptr: CUdeviceptr,
        elems: usize,
    ) -> Result<(), String> {
        let quads = elems >> 2;
        let mut px = src_ptr;
        let mut pdst = self.x_bf16_scratch.ptr;
        let mut pq = quads as i32;
        let mut args: [*mut c_void; 3] = [
            (&mut px as *mut CUdeviceptr).cast(),
            (&mut pdst as *mut CUdeviceptr).cast(),
            (&mut pq as *mut i32).cast(),
        ];
        unsafe {
            self.launch(
                self.fns.relu2_to_bf16_vec,
                ((quads as u32).div_ceil(256), 1, 1),
                (256, 1, 1),
                &mut args,
                self.ctx.compute_stream,
            )
        }
    }

    /// Prefill only `tail_tokens` starting at `start_offset` (used by `Dory2PrefixCache` partial hits).
    pub fn prefill_tail_tokens(
        &mut self,
        tail_tokens: &[u32],
        start_offset: usize,
        sync_draft_bank: bool,
    ) -> Result<u32, String> {
        let (tok, _) = self.prefill_tail_tokens_with_row6_save_1496(
            tail_tokens,
            start_offset,
            sync_draft_bank,
            None,
        )?;
        Ok(tok)
    }

    /// Issue `#1496` + `#1497`: Tail prefill with optional same-stream GPU Row-6 checkpoint save
    /// at chunk boundary `row6_save_at_abs_pos` (`+0 B` VRAM) and state-only early-stop at Layer 50
    /// GDP for non-final target chunks & all draft chunks.
    pub(super) fn prefill_tail_tokens_with_row6_save_1496(
        &mut self,
        tail_tokens: &[u32],
        start_offset: usize,
        sync_draft_bank: bool,
        row6_save_at_abs_pos: Option<usize>,
    ) -> Result<(u32, bool), String> {
        let (tok, row6_ok, _) = self.prefill_tail_tokens_ex_1720(
            tail_tokens,
            start_offset,
            sync_draft_bank,
            row6_save_at_abs_pos,
            None,
            None,
        )?;
        Ok((tok, row6_ok))
    }

    /// Issue `#1720`: Extended tail prefill supporting:
    /// - `total_tokens_override` so resumed follower tails (`[P..total_len)`) preserve full-prompt
    ///   `cur_prefill_total_tokens` decisions (`#1458`), and
    /// - `fork_dtod_at_abs_pos = Some((fork_abs_pos, dest_extra_idx))` to duplicate all `56` target
    ///   `gdp_state`/`conv_state` buffers and `[0..fork_abs_pos)` of all `15` target `k_cache`/`v_cache`
    ///   buffers on `compute_stream` right after non-terminal chunk `[0..fork_abs_pos)` completes
    ///   and strictly before chunk `[fork_abs_pos..)` overwrites recurrent state.
    pub(super) fn prefill_tail_tokens_ex_1720(
        &mut self,
        tail_tokens: &[u32],
        start_offset: usize,
        sync_draft_bank: bool,
        row6_save_at_abs_pos: Option<usize>,
        total_tokens_override: Option<usize>,
        fork_dtod_at_abs_pos: Option<(usize, usize)>,
    ) -> Result<(u32, bool, bool), String> {
        if tail_tokens.is_empty() {
            return Err("Dory2 prefill_tail_tokens: empty tail".into());
        }
        if start_offset + tail_tokens.len() >= self.max_ctx {
            return Err(format!(
                "prompt len {} exceeds max_ctx {}",
                start_offset + tail_tokens.len(),
                self.max_ctx
            ));
        }
        self.live_kv.on_kv_write_at(start_offset);
        self.prefill_state.invalidate_x_scratch();
        self.prefill_state
            .set_total_tokens(total_tokens_override.unwrap_or(tail_tokens.len()));
        let mut row6_saved_ok = false;
        let mut fork_copied_ok = false;
        let mut chunks_executed = 0u64;
        let mut offset = 0usize;
        while offset < tail_tokens.len() {
            let chunk = (tail_tokens.len() - offset).min(self.effective_prefill_chunk);
            let is_last = offset + chunk == tail_tokens.len();
            let abs_pos = start_offset + offset;
            let tier = if chunk >= 16 {
                0
            } else {
                Self::gqa_tier_for_pos(abs_pos)
            };
            self.run_input_block(
                &tail_tokens[offset..offset + chunk],
                self.h_in_buf.ptr,
                abs_pos,
                tier,
                None,
            )?;
            self.run_recurrent_and_output_dev_ex(
                self.h_in_buf.ptr,
                chunk,
                0,
                abs_pos as i32,
                tier,
                false,
                self.num_loops,
                None,
                false,
                is_last,
                !is_last,
            )?;
            chunks_executed += 1;
            self.batch_c.prefill_target_layer_calls += (14 + self.num_loops * 24 + 14) as u64;
            if sync_draft_bank
                && crate::generated_low_ir::dory2_loop_draft_enabled_1423_ir(
                    self.num_loops as u64,
                    self.draft_loops as u64,
                    true,
                )
            {
                self.run_recurrent_and_output_dev_ex(
                    self.h_in_buf.ptr,
                    chunk,
                    0,
                    abs_pos as i32,
                    tier,
                    true,
                    self.draft_loops,
                    None,
                    false,
                    false,
                    true,
                )?;
                self.batch_c.prefill_draft_layer_calls += (self.draft_loops * 24 + 14) as u64;
            }
            if !is_last {
                if let Some((fork_pos, dest_extra_idx)) = fork_dtod_at_abs_pos {
                    if abs_pos == 0 && abs_pos + chunk == fork_pos {
                        fork_copied_ok =
                            self.copy_chunk_boundary_to_extra_slot_1720(dest_extra_idx, fork_pos)?;
                    }
                }
            }
            if row6_save_at_abs_pos == Some(abs_pos + chunk) {
                if self.live_kv.take_inject_row6_save_error_1496() {
                    row6_saved_ok = false;
                } else {
                    self.save_all_active_slots(
                        self.num_loops,
                        crate::generated_spec::DORY2_LONG_FORK_ROW_IDX_1496_SSOT,
                    )?;
                    row6_saved_ok = true;
                }
            }
            offset += chunk;
        }
        if let Some(ref mut pool) = self.multislot_pool {
            pool.fork_stats_1720.actual_chunks_executed += chunks_executed;
            pool.fork_stats_1720.actual_tokens_prefilled += tail_tokens.len() as u64;
        }
        self.prefill_state.set_total_tokens(0);
        self.pos = start_offset + tail_tokens.len();
        self.logits_valid = true;
        Ok((
            self.argmax_logits_rows(1)?[0],
            row6_saved_ok,
            fork_copied_ok,
        ))
    }

    /// Prefill prompt tokens into Target (and Draft 1-loop bank if `sync_draft_bank` is true)
    /// and return the greedy first generated token.
    pub fn prefill_tokens(&mut self, tokens: &[u32], sync_draft_bank: bool) -> Result<u32, String> {
        let (tok, _) = self.prefill_tokens_with_row6_save_1496(tokens, sync_draft_bank, None)?;
        Ok(tok)
    }

    /// Issue `#1496`: Full cold prefill with optional same-stream Row-6 chunk-boundary save.
    pub(super) fn prefill_tokens_with_row6_save_1496(
        &mut self,
        tokens: &[u32],
        sync_draft_bank: bool,
        row6_save_at_abs_pos: Option<usize>,
    ) -> Result<(u32, bool), String> {
        if tokens.is_empty() {
            return Err("Dory2 prefill_tokens: empty prompt".into());
        }
        if tokens.len() >= self.max_ctx {
            return Err(format!(
                "prompt len {} exceeds max_ctx {}",
                tokens.len(),
                self.max_ctx
            ));
        }
        self.reset()?;
        self.last_prompt_tokens = tokens.to_vec();
        self.prefill_tail_tokens_with_row6_save_1496(
            tokens,
            0,
            sync_draft_bank,
            row6_save_at_abs_pos,
        )
    }
}
