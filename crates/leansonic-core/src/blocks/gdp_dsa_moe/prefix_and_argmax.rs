//! `NemoChonkGpuEngine` grammar/sparse-tile argmax, prefix park/restore, and delta prefill.

use super::*;

impl NemoChonkGpuEngine {
    pub fn reset(&mut self) -> Result<(), String> {
        self.ctx.sync_compute()?;
        self.bump_gpu_state_gen();
        self.pos = 0;
        self.mtp_kv_pos = 0;
        self.logits_valid = false;
        self.pending_mtp_h.clear();
        self.pending_mtp_toks.clear();
        self.prompt_history.clear();
        for buf in self.gdp_conv_states.iter().chain(self.gdp_states.iter()) {
            unsafe {
                if buf.byte_len % 4 == 0 {
                    check_cu(
                        (self.ctx.api.cuMemsetD32Async)(
                            buf.ptr,
                            0,
                            buf.byte_len / 4,
                            self.ctx.compute_stream,
                        ),
                        "cuMemsetD32Async(gdp_state)",
                    )?;
                } else {
                    check_cu(
                        (self.ctx.api.cuMemsetD8Async)(
                            buf.ptr,
                            0,
                            buf.byte_len,
                            self.ctx.compute_stream,
                        ),
                        "cuMemsetD8Async(gdp_state)",
                    )?;
                }
            }
        }
        self.ctx.sync_compute()
    }

    /// Current KV/GDP sequence length (`#1353`).
    pub fn current_pos(&self) -> usize {
        self.pos
    }

    /// Configured maximum context length (`#1353`).
    pub fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    /// Bind the engine's CUDA context to the calling OS thread (`#1353` HTTP worker threads).
    pub fn bind_cuda_ctx(&self) -> Result<(), String> {
        self.ctx.bind_current()
    }

    /// Physical CUDA device label (`#1353`).
    pub fn device_name(&self) -> &str {
        &self.ctx.device_name
    }

    /// Copy current FP32 logits `[NC_VOCAB]` to host (`#1353` `CompiledGrammar` masking).
    pub fn read_logits(&self) -> Result<Vec<f32>, String> {
        if !self.logits_valid {
            return Err(
                "logits_f32 invalid after ID-only/non-logits step; call forward_token(_, true) or prefill first"
                    .to_string(),
            );
        }
        let mut out = vec![0.0_f32; NC_VOCAB];
        let bytes =
            unsafe { core::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), NC_VOCAB * 4) };
        self.logits_f32.copy_to_host_bytes(bytes)?;
        Ok(out)
    }

    /// Copy the existing 256 per-1024-token block max FP32 values (`1,024 B`, zero heap alloc,
    /// `+0 B` VRAM) produced by `nc_argmax_stage1` to host (`#1368` FTZ-safe grammar short-circuit).
    pub fn read_argmax_block_vals(
        &self,
        dst: &mut [f32; crate::generated_spec::NC_ARGMAX_BLOCKS_1368_SSOT],
    ) -> Result<(), String> {
        if !self.logits_valid {
            return Err(
                "argmax_vals invalid after ID-only/non-logits step; call forward_token(_, true) or prefill first"
                    .to_string(),
            );
        }
        self.argmax_vals.copy_to_host_f32(dst)
    }

    /// Issue `#1381`: Zero-allocation GPU masked argmax for rejected grammar steps (`+0 B` VRAM).
    ///
    /// Borrows the leading `32 KiB` of `dsa_qkv_buf` for the packed `AllowBitset` (`8,192 × u32`)
    /// and the leading `2 KiB` of `dsa_out_bf16` for per-CTA `uint64_t` sortable max keys (`256 × u64`).
    /// Reads `logits_f32` strictly read-only (`0`-bit mutation) using FTZ-immune integer rank keys
    /// matching CPU ascending `val > best_val` scan (ties -> smallest ID, empty -> `eos_id`).
    ///
    /// Returns `Ok(None)` if Lean 4 SSOT eligibility (`nc_grammar_gpu_masked_eligible_1381_ir`) does
    /// not hold (caller safely falls back to `read_logits()`). Otherwise returns
    /// `Ok(Some((chosen_id, h2d_bytes, d2h_bytes, h2d_ns, gpu_ns, d2h_ns, cpu_ns)))`.
    #[allow(clippy::type_complexity)]
    pub fn grammar_masked_argmax_u64(
        &self,
        allow_words: &[u32],
        eos_id: u32,
    ) -> Result<Option<(u32, u64, u64, u64, u64, u64, u64)>, String> {
        use crate::generated_low_ir::{
            nc_grammar_decode_u64_key_1381_ir, nc_grammar_gpu_masked_eligible_1381_ir,
        };
        use crate::generated_spec::{
            NC_ARGMAX_BLOCKS_1368_SSOT, NC_GRAMMAR_MASK_BYTES_1381_SSOT,
            NC_GRAMMAR_PARTIAL_BYTES_1381_SSOT,
        };
        use std::time::Instant;

        if !self.logits_valid {
            return Err(
                "logits_f32 invalid after ID-only/non-logits step; call forward_token(_, true) or prefill first"
                    .to_string(),
            );
        }
        if !nc_grammar_gpu_masked_eligible_1381_ir(
            NC_VOCAB as u64,
            allow_words.len() as u64,
            self.dsa_qkv_buf.byte_len as u64,
            self.dsa_out_bf16.byte_len as u64,
            self.dsa_qkv_buf.ptr % 8,
            self.dsa_out_bf16.ptr % 8,
        ) {
            return Ok(None);
        }

        // Ensure prior forward pass using `dsa_qkv_buf` / `dsa_out_bf16` has fully retired before
        // overwriting scratch with the 32 KiB allow-bitset (eliminates any WAW race).
        self.ctx.sync_compute()?;
        let t0 = Instant::now();
        let mask_bytes: &[u8] = unsafe {
            core::slice::from_raw_parts(
                allow_words.as_ptr().cast::<u8>(),
                NC_GRAMMAR_MASK_BYTES_1381_SSOT,
            )
        };
        self.dsa_qkv_buf.copy_from_host_bytes_fenced(mask_bytes)?;
        let t1 = Instant::now();

        let mut p_logits = self.logits_f32.ptr;
        let mut p_mask = self.dsa_qkv_buf.ptr;
        let mut p_out = self.dsa_out_bf16.ptr;
        let mut pv = NC_VOCAB as i32;
        let mut args: [*mut c_void; 4] = [
            (&mut p_logits as *mut CUdeviceptr).cast(),
            (&mut p_mask as *mut CUdeviceptr).cast(),
            (&mut p_out as *mut CUdeviceptr).cast(),
            (&mut pv as *mut i32).cast(),
        ];
        unsafe {
            self.launch(
                self.fns.grammar_masked_argmax_stage1,
                (NC_ARGMAX_BLOCKS_1368_SSOT as u32, 1, 1),
                (256, 1, 1),
                &mut args,
                self.ctx.compute_stream,
            )?;
        }
        self.ctx.sync_compute()?;
        let t2 = Instant::now();

        let mut block_keys = [0u64; NC_ARGMAX_BLOCKS_1368_SSOT];
        let out_bytes: &mut [u8] = unsafe {
            core::slice::from_raw_parts_mut(
                block_keys.as_mut_ptr().cast::<u8>(),
                NC_GRAMMAR_PARTIAL_BYTES_1381_SSOT,
            )
        };
        self.dsa_out_bf16.copy_to_host_bytes(out_bytes)?;
        let t3 = Instant::now();

        let best_key = block_keys.into_iter().max().unwrap_or(0);
        let chosen = nc_grammar_decode_u64_key_1381_ir(best_key, eos_id as u64) as u32;
        let t4 = Instant::now();

        Ok(Some((
            chosen,
            NC_GRAMMAR_MASK_BYTES_1381_SSOT as u64,
            NC_GRAMMAR_PARTIAL_BYTES_1381_SSOT as u64,
            (t1 - t0).as_nanos() as u64,
            (t2 - t1).as_nanos() as u64,
            (t3 - t2).as_nanos() as u64,
            (t4 - t3).as_nanos() as u64,
        )))
    }

    /// Issue `#1406`: Grammar-mask-aware 2-row NVFP4 LM Head GEMV + `#1381` integer-key masked
    /// argmax (`+0 B` VRAM, `0-ULP` on every allowed row, keeps `self.logits_valid = false`).
    ///
    /// Caller MUST have already called `forward_token(cur, false)` so `self.x_buf` holds the final
    /// RMSNorm'd hidden state and `self.logits_valid == false`. Copies the `32 KiB` `allow_words`
    /// ONCE into `dsa_qkv_buf` after retiring the forward pass, launches `nc_nvfp4_gemv_2r_masked`
    /// followed immediately by `nc_grammar_masked_argmax_stage1` on `compute_stream`, reads back
    /// only `2 KiB` (`256 × u64`), and decodes the winning token ID via Lean 4 SSOT.
    ///
    /// Returns `(chosen_id, h2d_bytes, d2h_bytes, h2d_ns, gpu_ns, d2h_ns, cpu_ns)`.
    #[allow(clippy::type_complexity)]
    pub fn grammar_masked_nvfp4_lmhead_argmax_u64(
        &self,
        allow_words: &[u32],
        eos_id: u32,
        force_all_warps: bool,
    ) -> Result<(u32, u64, u64, u64, u64, u64, u64), String> {
        use crate::generated_low_ir::{
            nc_grammar_decode_u64_key_1381_ir, nc_grammar_gpu_masked_eligible_1381_ir,
        };
        use crate::generated_spec::{
            NC_ARGMAX_BLOCKS_1368_SSOT, NC_GRAMMAR_MASK_BYTES_1381_SSOT,
            NC_GRAMMAR_PARTIAL_BYTES_1381_SSOT, NC_NVFP4_MASKED_GEMV_NUM_CTAS_1406_SSOT,
        };
        use std::time::Instant;

        let NcLinearPtr::Nvfp4 {
            data,
            scale,
            scale2,
        } = self.output_weight.as_ptr()
        else {
            return Err(
                "grammar_masked_nvfp4_lmhead_argmax_u64 requires effective output_weight=nvfp4"
                    .to_string(),
            );
        };
        if !nc_grammar_gpu_masked_eligible_1381_ir(
            NC_VOCAB as u64,
            allow_words.len() as u64,
            self.dsa_qkv_buf.byte_len as u64,
            self.dsa_out_bf16.byte_len as u64,
            self.dsa_qkv_buf.ptr % 8,
            self.dsa_out_bf16.ptr % 8,
        ) {
            return Err(
                "grammar_masked_nvfp4_lmhead_argmax_u64 scratch/mask contract failed".into(),
            );
        }

        self.ctx.sync_compute()?;
        let t0 = Instant::now();
        let mask_bytes: &[u8] = unsafe {
            core::slice::from_raw_parts(
                allow_words.as_ptr().cast::<u8>(),
                NC_GRAMMAR_MASK_BYTES_1381_SSOT,
            )
        };
        self.dsa_qkv_buf.copy_from_host_bytes_fenced(mask_bytes)?;
        let t1 = Instant::now();

        let mut p_d = data;
        let mut p_s = scale;
        let mut p_s2 = scale2;
        let mut p_x = self.x_buf.ptr;
        let mut p_mask = self.dsa_qkv_buf.ptr;
        let mut p_logits = self.logits_f32.ptr;
        let mut pm = NC_VOCAB as i32;
        let mut pk = NC_DIM as i32;
        let mut p_force: i32 = if force_all_warps { 1 } else { 0 };
        let mut gemv_args: [*mut c_void; 9] = [
            (&mut p_d as *mut CUdeviceptr).cast(),
            (&mut p_s as *mut CUdeviceptr).cast(),
            (&mut p_s2 as *mut CUdeviceptr).cast(),
            (&mut p_x as *mut CUdeviceptr).cast(),
            (&mut p_mask as *mut CUdeviceptr).cast(),
            (&mut p_logits as *mut CUdeviceptr).cast(),
            (&mut pm as *mut i32).cast(),
            (&mut pk as *mut i32).cast(),
            (&mut p_force as *mut i32).cast(),
        ];
        unsafe {
            self.launch(
                self.fns.nvfp4_gemv_2r_masked,
                (NC_NVFP4_MASKED_GEMV_NUM_CTAS_1406_SSOT as u32, 1, 1),
                (256, 1, 1),
                &mut gemv_args,
                self.ctx.compute_stream,
            )?;
        }

        let mut p_logits2 = self.logits_f32.ptr;
        let mut p_mask2 = self.dsa_qkv_buf.ptr;
        let mut p_out = self.dsa_out_bf16.ptr;
        let mut pv = NC_VOCAB as i32;
        let mut arg_args: [*mut c_void; 4] = [
            (&mut p_logits2 as *mut CUdeviceptr).cast(),
            (&mut p_mask2 as *mut CUdeviceptr).cast(),
            (&mut p_out as *mut CUdeviceptr).cast(),
            (&mut pv as *mut i32).cast(),
        ];
        unsafe {
            self.launch(
                self.fns.grammar_masked_argmax_stage1,
                (NC_ARGMAX_BLOCKS_1368_SSOT as u32, 1, 1),
                (256, 1, 1),
                &mut arg_args,
                self.ctx.compute_stream,
            )?;
        }
        self.ctx.sync_compute()?;
        let t2 = Instant::now();

        let mut block_keys = [0u64; NC_ARGMAX_BLOCKS_1368_SSOT];
        let out_bytes: &mut [u8] = unsafe {
            core::slice::from_raw_parts_mut(
                block_keys.as_mut_ptr().cast::<u8>(),
                NC_GRAMMAR_PARTIAL_BYTES_1381_SSOT,
            )
        };
        self.dsa_out_bf16.copy_to_host_bytes(out_bytes)?;
        let t3 = Instant::now();

        let best_key = block_keys.into_iter().max().unwrap_or(0);
        let chosen = nc_grammar_decode_u64_key_1381_ir(best_key, eos_id as u64) as u32;
        let t4 = Instant::now();

        Ok((
            chosen,
            NC_GRAMMAR_MASK_BYTES_1381_SSOT as u64,
            NC_GRAMMAR_PARTIAL_BYTES_1381_SSOT as u64,
            (t1 - t0).as_nanos() as u64,
            (t2 - t1).as_nanos() as u64,
            (t3 - t2).as_nanos() as u64,
            (t4 - t3).as_nanos() as u64,
        ))
    }

    /// Issue `#1422`: Fail-closed eligibility check for the 128 B sparse-tile fused NVFP4
    /// projection + `u64` rank-key argmax kernel (`1 <= T <= 32`, `!force_all_warps`, exact count
    /// consistency `built_tiles == 16384 - empty_ctas`, effective `output_weight=nvfp4`).
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn nvfp4_sparse_tile_eligible(
        &self,
        allow_words_len: usize,
        active_pairs: usize,
        empty_ctas: usize,
        built_tiles: usize,
        enabled: bool,
        base_1406_enabled: bool,
        normal_visible_step: bool,
        force_all_warps: bool,
    ) -> bool {
        let base_ok =
            self.nvfp4_masked_lmhead_eligible(allow_words_len, active_pairs, base_1406_enabled);
        crate::generated_low_ir::nc_sparse_tile_eligible_1422_ir(
            enabled,
            base_ok,
            normal_visible_step,
            force_all_warps,
            self.is_output_weight_nvfp4(),
            NC_VOCAB as u64,
            allow_words_len as u64,
            empty_ctas as u64,
            built_tiles as u64,
            self.dsa_out_bf16.byte_len as u64,
            self.dsa_out_bf16.ptr % 8,
        )
    }

    /// Issue `#1513` Arm C: Dedicated Lean-verified fail-closed eligibility check and direct
    /// `O(1)` 1-tile `NcSparseTileArg1422` encoding for `ToolChoiceEnforcer` `mode 2/4` forced
    /// single-token steps (`0` bitset words allocated, `1` tile, `1` pair, `16,383` empty CTAs,
    /// `8 B` D2H key; never spoofs grammar `normal_visible_step`).
    #[inline]
    pub fn tool_force_single_tile_1513(
        &self,
        enabled: bool,
        forcing_active: bool,
        step_mode: u64,
        single_tok: Option<usize>,
        conflict_forbid_think: bool,
    ) -> Option<(NcSparseTileArg1422, u32)> {
        use crate::generated_low_ir::{
            nc_sparse_tile_pack_1422_ir, nc_tool_force_single_tile_eligible_1513_ir,
        };
        let tok_id = single_tok.unwrap_or(NC_VOCAB);
        if !nc_tool_force_single_tile_eligible_1513_ir(
            enabled,
            forcing_active,
            step_mode,
            single_tok.is_some(),
            tok_id as u64,
            NC_VOCAB as u64,
            conflict_forbid_think,
            self.is_output_weight_nvfp4(),
            self.dsa_out_bf16.byte_len as u64,
            self.dsa_out_bf16.ptr % 8,
        ) {
            return None;
        }
        let mut arg = NcSparseTileArg1422::default();
        let tile_id = (tok_id >> 4) as u64;
        let lane_mask = 1u64 << (tok_id & 15);
        arg.packed[0] = nc_sparse_tile_pack_1422_ir(tile_id, lane_mask) as u32;
        Some((arg, tok_id as u32))
    }

    /// Issue `#1422`: Single-kernel fused sparse-tile NVFP4 LM Head projection + FTZ-immune `u64`
    /// rank-key argmax (`+0 B` device VRAM, `0 B` explicit mask H2D, `<= 256 B` D2H, `logits_valid = false`).
    ///
    /// Caller MUST have already enqueued `forward_token(cur, false)` on `compute_stream` (producing
    /// `self.x_buf` and retiring the last layer's `dsa_out_bf16` strictly earlier on `compute_stream`).
    /// Passing `sync_before_launch = false` avoids a pre-launch host stall, letting CPU sparse-tile
    /// table construction overlap with the 40-block forward pass.
    ///
    /// Returns `(chosen_id, d2h_bytes, launch_and_wait_ns, d2h_ns, cpu_ns, gpu_event_ns)`.
    #[allow(clippy::type_complexity)]
    pub fn grammar_sparse_tile_nvfp4_lmhead_argmax_u64(
        &self,
        tiles: &NcSparseTileArg1422,
        tile_count: usize,
        eos_id: u32,
        sync_before_launch: bool,
        measure_gpu_event: bool,
    ) -> Result<(u32, u64, u64, u64, u64, u64), String> {
        use crate::generated_low_ir::{
            nc_grammar_decode_u64_key_1381_ir, nc_sparse_tile_d2h_bytes_1422_ir,
        };
        use crate::generated_spec::NC_SPARSE_TILE_MAX_TILES_1422_SSOT;
        use std::time::Instant;

        let NcLinearPtr::Nvfp4 {
            data,
            scale,
            scale2,
        } = self.output_weight.as_ptr()
        else {
            return Err(
                "grammar_sparse_tile_nvfp4_lmhead_argmax_u64 requires effective output_weight=nvfp4"
                    .to_string(),
            );
        };
        if tile_count == 0 || tile_count > NC_SPARSE_TILE_MAX_TILES_1422_SSOT {
            return Err(format!(
                "grammar_sparse_tile_nvfp4_lmhead_argmax_u64 invalid tile_count={tile_count}"
            ));
        }
        let d2h_bytes = nc_sparse_tile_d2h_bytes_1422_ir(tile_count as u64) as usize;
        if d2h_bytes > self.dsa_out_bf16.byte_len || !self.dsa_out_bf16.ptr.is_multiple_of(8) {
            return Err("grammar_sparse_tile_nvfp4_lmhead_argmax_u64 out buffer invalid".into());
        }
        if sync_before_launch {
            self.ctx.sync_compute()?;
        }

        let mut ev0: CUevent = core::ptr::null_mut();
        let mut ev1: CUevent = core::ptr::null_mut();
        if measure_gpu_event {
            unsafe {
                check_cu((self.ctx.api.cuEventCreate)(&mut ev0, 0), "1422 ev0")?;
                check_cu((self.ctx.api.cuEventCreate)(&mut ev1, 0), "1422 ev1")?;
            }
        }

        let t0 = Instant::now();
        let mut p_d = data;
        let mut p_s = scale;
        let mut p_s2 = scale2;
        let mut p_x = self.x_buf.ptr;
        let mut tiles_arg = *tiles;
        let mut p_out = self.dsa_out_bf16.ptr;
        let mut p_dbg: CUdeviceptr = 0;
        let mut pm = NC_VOCAB as i32;
        let mut pk = NC_DIM as i32;
        let mut args: [*mut c_void; 9] = [
            (&mut p_d as *mut CUdeviceptr).cast(),
            (&mut p_s as *mut CUdeviceptr).cast(),
            (&mut p_s2 as *mut CUdeviceptr).cast(),
            (&mut p_x as *mut CUdeviceptr).cast(),
            (&mut tiles_arg as *mut NcSparseTileArg1422).cast(),
            (&mut p_out as *mut CUdeviceptr).cast(),
            (&mut p_dbg as *mut CUdeviceptr).cast(),
            (&mut pm as *mut i32).cast(),
            (&mut pk as *mut i32).cast(),
        ];
        unsafe {
            if measure_gpu_event {
                check_cu(
                    (self.ctx.api.cuEventRecord)(ev0, self.ctx.compute_stream),
                    "1422 rec ev0",
                )?;
            }
            self.launch(
                self.fns.nvfp4_gemv_2r_sparse_tile_argmax_1422,
                (tile_count as u32, 1, 1),
                (256, 1, 1),
                &mut args,
                self.ctx.compute_stream,
            )?;
            if measure_gpu_event {
                check_cu(
                    (self.ctx.api.cuEventRecord)(ev1, self.ctx.compute_stream),
                    "1422 rec ev1",
                )?;
            }
        }
        self.ctx.sync_compute()?;
        let t1 = Instant::now();

        let gpu_event_ns = if measure_gpu_event {
            let mut ms: f32 = 0.0;
            unsafe {
                let res = (self.ctx.api.cuEventElapsedTime.unwrap())(&mut ms, ev0, ev1);
                let _ = (self.ctx.api.cuEventDestroy_v2)(ev0);
                let _ = (self.ctx.api.cuEventDestroy_v2)(ev1);
                check_cu(res, "1422 elapsed")?;
            }
            (ms.max(0.0) as f64 * 1e6) as u64
        } else {
            0
        };

        let mut tile_keys = [0u64; NC_SPARSE_TILE_MAX_TILES_1422_SSOT];
        let out_bytes: &mut [u8] = unsafe {
            core::slice::from_raw_parts_mut(tile_keys.as_mut_ptr().cast::<u8>(), d2h_bytes)
        };
        self.dsa_out_bf16.copy_to_host_bytes(out_bytes)?;
        let t2 = Instant::now();

        let best_key = tile_keys[..tile_count].iter().copied().max().unwrap_or(0);
        let chosen = nc_grammar_decode_u64_key_1381_ir(best_key, eos_id as u64) as u32;
        let t3 = Instant::now();

        Ok((
            chosen,
            d2h_bytes as u64,
            (t1 - t0).as_nanos() as u64,
            (t2 - t1).as_nanos() as u64,
            (t3 - t2).as_nanos() as u64,
            gpu_event_ns,
        ))
    }

    /// Issue `#1422`: Out-of-timing step verification against full `nc_nvfp4_gemv_2r` on the exact
    /// same `self.x_buf`. Verifies:
    /// 1. Production call (`debug_logits_out = 0`) leaves poisoned `logits_f32` (`+Inf`) 100% untouched
    ///    and ignores stale `0xFFFF_FFFF_FFFF_FFFF` poison in `dsa_out_bf16[T..64]`.
    /// 2. Debug call (`debug_logits_out = self.logits_f32.ptr`) matches full `nc_nvfp4_gemv_2r` FP32
    ///    raw bits `0-ULP` on EVERY allowed row, leaves every skipped pair untouched `+Inf`, matches
    ///    EVERY per-tile `u64` partial key `0-bit`, and matches CPU ascending scan winning token ID!
    pub fn debug_verify_nvfp4_sparse_tile_from_current_x(
        &self,
        allow_words: &[u32],
        eos_id: u32,
    ) -> Result<(u32, usize, usize), String> {
        use crate::generated_low_ir::nc_sparse_tile_d2h_bytes_1422_ir;
        use crate::generated_spec::NC_SPARSE_TILE_MAX_TILES_1422_SSOT;

        let NcLinearPtr::Nvfp4 {
            data,
            scale,
            scale2,
        } = self.output_weight.as_ptr()
        else {
            return Err("requires nvfp4 output_weight".to_string());
        };
        let (tile_arg, tile_count) = build_sparse_tile_table_1422(allow_words)
            .ok_or_else(|| "debug_verify_nvfp4_sparse_tile called with T==0 or T>32".to_string())?;

        // 1. Full reference projection from `self.x_buf`
        self.ctx.sync_compute()?;
        unsafe {
            self.launch_linear_gemv(
                self.output_weight.as_ptr(),
                self.x_buf.ptr,
                self.logits_f32.ptr,
                NC_VOCAB as i32,
                NC_DIM as i32,
                1,
                0,
                self.ctx.compute_stream,
            )?;
        }
        self.ctx.sync_compute()?;
        let mut ref_logits = vec![0.0_f32; NC_VOCAB];
        self.logits_f32.copy_to_host_f32(&mut ref_logits)?;

        // 2. Poison `logits_f32` with `+Inf` and `dsa_out_bf16[0..64]` with `0xFFFF_FFFF_FFFF_FFFF`
        let poison_inf = vec![f32::INFINITY; NC_VOCAB];
        let poison_bytes: &[u8] =
            unsafe { core::slice::from_raw_parts(poison_inf.as_ptr().cast::<u8>(), NC_VOCAB * 4) };
        self.logits_f32.copy_from_host_bytes_fenced(poison_bytes)?;
        let poison_keys = [u64::MAX; 64];
        let poison_key_bytes: &[u8] =
            unsafe { core::slice::from_raw_parts(poison_keys.as_ptr().cast::<u8>(), 64 * 8) };
        self.dsa_out_bf16
            .copy_from_host_bytes_fenced(poison_key_bytes)?;

        // 3. Production call (`debug_logits_out = 0`): must return exact ID, leave `logits_f32` untouched,
        //    and leave `dsa_out_bf16[tile_count..64]` poisoned!
        let (prod_id, ..) = self.grammar_sparse_tile_nvfp4_lmhead_argmax_u64(
            &tile_arg, tile_count, eos_id, true, false,
        )?;
        let mut prod_logits = vec![0.0_f32; NC_VOCAB];
        self.logits_f32.copy_to_host_f32(&mut prod_logits)?;
        if prod_logits
            .iter()
            .any(|v| v.to_bits() != f32::INFINITY.to_bits())
        {
            return Err("production #1422 kernel mutated logits_f32!".to_string());
        }
        let mut out_keys_64 = [0u64; 64];
        let out_keys_bytes: &mut [u8] = unsafe {
            core::slice::from_raw_parts_mut(out_keys_64.as_mut_ptr().cast::<u8>(), 64 * 8)
        };
        self.dsa_out_bf16.copy_to_host_bytes(out_keys_bytes)?;
        if out_keys_64[tile_count..64].iter().any(|&k| k != u64::MAX) {
            return Err("production #1422 kernel wrote past out_tile_keys[0..T]!".to_string());
        }

        // 4. Debug-output call (`debug_logits_out = self.logits_f32.ptr`) to verify raw FP32 bits
        self.dsa_out_bf16
            .copy_from_host_bytes_fenced(poison_key_bytes)?;
        let mut p_d = data;
        let mut p_s = scale;
        let mut p_s2 = scale2;
        let mut p_x = self.x_buf.ptr;
        let mut tiles_arg = tile_arg;
        let mut p_out = self.dsa_out_bf16.ptr;
        let mut p_dbg = self.logits_f32.ptr;
        let mut pm = NC_VOCAB as i32;
        let mut pk = NC_DIM as i32;
        let mut args: [*mut c_void; 9] = [
            (&mut p_d as *mut CUdeviceptr).cast(),
            (&mut p_s as *mut CUdeviceptr).cast(),
            (&mut p_s2 as *mut CUdeviceptr).cast(),
            (&mut p_x as *mut CUdeviceptr).cast(),
            (&mut tiles_arg as *mut NcSparseTileArg1422).cast(),
            (&mut p_out as *mut CUdeviceptr).cast(),
            (&mut p_dbg as *mut CUdeviceptr).cast(),
            (&mut pm as *mut i32).cast(),
            (&mut pk as *mut i32).cast(),
        ];
        unsafe {
            self.launch(
                self.fns.nvfp4_gemv_2r_sparse_tile_argmax_1422,
                (tile_count as u32, 1, 1),
                (256, 1, 1),
                &mut args,
                self.ctx.compute_stream,
            )?;
        }
        self.ctx.sync_compute()?;
        let mut dbg_logits = vec![0.0_f32; NC_VOCAB];
        self.logits_f32.copy_to_host_f32(&mut dbg_logits)?;
        let mut dbg_keys = [0u64; NC_SPARSE_TILE_MAX_TILES_1422_SSOT];
        let d2h_bytes = nc_sparse_tile_d2h_bytes_1422_ir(tile_count as u64) as usize;
        let dbg_key_bytes: &mut [u8] = unsafe {
            core::slice::from_raw_parts_mut(dbg_keys.as_mut_ptr().cast::<u8>(), d2h_bytes)
        };
        self.dsa_out_bf16.copy_to_host_bytes(dbg_key_bytes)?;

        // 5. Compare every allowed row's FP32 raw bits, every tile's partial key, and CPU winning ID
        let mut cpu_best_id = eos_id;
        let mut cpu_best_val = f32::NEG_INFINITY;
        let mut allowed_checked = 0usize;
        for ti in 0..tile_count {
            let entry = tile_arg.packed[ti];
            let tile_id = (entry >> 16) as usize;
            let h16 = entry & 0xFFFFu32;
            let mut expected_tile_key = 0u64;
            for bit in 0..16usize {
                if ((h16 >> bit) & 1) != 0 {
                    let row = tile_id * 16 + bit;
                    let r = ref_logits[row];
                    let g = dbg_logits[row];
                    if g.to_bits() != r.to_bits() {
                        return Err(format!(
                            "sparse-tile #1422 row {row} FP32 bit mismatch: got=0x{:08x} ref=0x{:08x}",
                            g.to_bits(),
                            r.to_bits()
                        ));
                    }
                    let k = nc_grammar_f32_to_u64_key_cpu_1422(r, row as u32);
                    if k > expected_tile_key {
                        expected_tile_key = k;
                    }
                    allowed_checked += 1;
                    if r > cpu_best_val {
                        cpu_best_val = r;
                        cpu_best_id = row as u32;
                    }
                }
            }
            if dbg_keys[ti] != expected_tile_key || out_keys_64[ti] != expected_tile_key {
                return Err(format!(
                    "sparse-tile #1422 tile {ti} (tile_id={tile_id}) key mismatch: prod=0x{:016x} dbg=0x{:016x} ref=0x{:016x}",
                    out_keys_64[ti], dbg_keys[ti], expected_tile_key
                ));
            }
        }
        if prod_id != cpu_best_id {
            return Err(format!(
                "sparse-tile #1422 chosen token mismatch: gpu={prod_id} cpu_ref={cpu_best_id}"
            ));
        }
        Ok((prod_id, tile_count, allowed_checked))
    }

    /// Issue `#1406`: Out-of-timing step verification against full `nc_nvfp4_gemv_2r` on the
    /// exact same `self.x_buf`, poisoning every row of `logits_f32` with `+Inf` before running
    /// `nc_nvfp4_gemv_2r_masked` + `#1381` argmax. Verifies:
    /// 1. Every allowed row has `0-ULP` bit-exact FP32 parity with full `nc_nvfp4_gemv_2r`.
    /// 2. Every row in a completely forbidden 2-row pair remains untouched `+Inf`.
    /// 3. GPU masked chosen ID equals CPU ascending scan over full logits (`0` mismatch).
    /// 4. Leaves `self.logits_valid` unchanged (`false`).
    pub fn debug_verify_nvfp4_masked_gemv_from_current_x(
        &self,
        allow_words: &[u32],
        eos_id: u32,
    ) -> Result<(u32, usize), String> {
        let NcLinearPtr::Nvfp4 { .. } = self.output_weight.as_ptr() else {
            return Err("requires nvfp4 output_weight".to_string());
        };
        // 1. Full reference projection from `self.x_buf`
        self.ctx.sync_compute()?;
        unsafe {
            self.launch_linear_gemv(
                self.output_weight.as_ptr(),
                self.x_buf.ptr,
                self.logits_f32.ptr,
                NC_VOCAB as i32,
                NC_DIM as i32,
                1,
                0,
                self.ctx.compute_stream,
            )?;
        }
        self.ctx.sync_compute()?;
        let mut ref_logits = vec![0.0_f32; NC_VOCAB];
        self.logits_f32.copy_to_host_f32(&mut ref_logits)?;

        // 2. Poison ALL 262,144 rows with `+Inf` (`0x7F80_0000`) so untouched forbidden rows stay +Inf
        let poison_inf = vec![f32::INFINITY; NC_VOCAB];
        let poison_bytes: &[u8] =
            unsafe { core::slice::from_raw_parts(poison_inf.as_ptr().cast::<u8>(), NC_VOCAB * 4) };
        self.logits_f32.copy_from_host_bytes_fenced(poison_bytes)?;

        // 3. Run masked NVFP4 GEMV + #1381 argmax
        let (gpu_id, ..) =
            self.grammar_masked_nvfp4_lmhead_argmax_u64(allow_words, eos_id, false)?;
        let mut masked_logits = vec![0.0_f32; NC_VOCAB];
        self.logits_f32.copy_to_host_f32(&mut masked_logits)?;

        // 4. Verify bit-exact parity on every allowed row, untouched +Inf on skipped pairs, and CPU argmax
        let mut cpu_best_id = eos_id;
        let mut cpu_best_val = f32::NEG_INFINITY;
        let mut allowed_checked = 0usize;
        for (pair_idx, (&r0, &r1)) in ref_logits
            .chunks_exact(2)
            .map(|c| (&c[0], &c[1]))
            .enumerate()
        {
            let row0 = pair_idx * 2;
            let row1 = row0 + 1;
            let w = allow_words[row0 >> 5];
            let a0 = ((w >> (row0 & 31)) & 1) != 0;
            let a1 = ((w >> (row1 & 31)) & 1) != 0;
            if a0 || a1 {
                if masked_logits[row0].to_bits() != r0.to_bits() {
                    return Err(format!(
                        "row {row0} bit mismatch: masked=0x{:08x} ref=0x{:08x}",
                        masked_logits[row0].to_bits(),
                        r0.to_bits()
                    ));
                }
                if masked_logits[row1].to_bits() != r1.to_bits() {
                    return Err(format!(
                        "row {row1} bit mismatch: masked=0x{:08x} ref=0x{:08x}",
                        masked_logits[row1].to_bits(),
                        r1.to_bits()
                    ));
                }
                if a0 {
                    allowed_checked += 1;
                    if r0 > cpu_best_val {
                        cpu_best_val = r0;
                        cpu_best_id = row0 as u32;
                    }
                }
                if a1 {
                    allowed_checked += 1;
                    if r1 > cpu_best_val {
                        cpu_best_val = r1;
                        cpu_best_id = row1 as u32;
                    }
                }
            } else if masked_logits[row0].to_bits() != f32::INFINITY.to_bits()
                || masked_logits[row1].to_bits() != f32::INFINITY.to_bits()
            {
                return Err(format!(
                    "skipped pair ({row0},{row1}) was overwritten (0x{:08x}, 0x{:08x})",
                    masked_logits[row0].to_bits(),
                    masked_logits[row1].to_bits()
                ));
            }
        }
        if gpu_id != cpu_best_id {
            return Err(format!(
                "chosen token mismatch: gpu={gpu_id} cpu_ref={cpu_best_id}"
            ));
        }
        Ok((gpu_id, allowed_checked))
    }

    /// Snapshot the 32-layer GDP recurrent state (~24.6 MiB host RAM, `+0 B` VRAM) for
    /// `0-ULP` multi-turn `C=1` Prefix Reuse (`#1353`) while retaining the 8-layer DSA KV cache in VRAM.
    pub fn snapshot_prefix_state(
        &self,
        prefix_tokens: &[u32],
    ) -> Result<NemoChonkPrefixSnapshot, String> {
        self.ctx.sync_compute()?;
        let mut gdp_states = Vec::with_capacity(self.gdp_states.len());
        for b in self.gdp_states.iter().take(NC_GDP_LAYERS_SSOT) {
            let mut v = vec![0u8; b.byte_len];
            b.copy_to_host_bytes(&mut v)?;
            gdp_states.push(v);
        }
        let mut gdp_conv = Vec::with_capacity(self.gdp_conv_states.len());
        for b in self.gdp_conv_states.iter().take(NC_GDP_LAYERS_SSOT) {
            let mut v = vec![0u8; b.byte_len];
            b.copy_to_host_bytes(&mut v)?;
            gdp_conv.push(v);
        }
        let mut last_h_raw = vec![0u8; self.last_h_raw_f32.byte_len];
        self.last_h_raw_f32.copy_to_host_bytes(&mut last_h_raw)?;
        let mut last_h_norm = vec![0u8; self.last_h_norm_bf16.byte_len];
        self.last_h_norm_bf16.copy_to_host_bytes(&mut last_h_norm)?;
        Ok(NemoChonkPrefixSnapshot {
            tokens: prefix_tokens.to_vec(),
            pos: self.pos,
            mtp_kv_pos: self.mtp_kv_pos,
            prompt_history: self.prompt_history.clone(),
            gdp_states,
            gdp_conv,
            last_h_raw,
            last_h_norm,
        })
    }

    /// Restore a host `NemoChonkPrefixSnapshot` (`31,672,320 B` = `30.205 MiB`) into the active GDP
    /// buffers without altering `self.ssm_parity` (preserving `DualSlotReplaySSM` graph coherence, `#1353`).
    pub fn restore_prefix_snapshot(
        &mut self,
        snap: &NemoChonkPrefixSnapshot,
    ) -> Result<(), String> {
        self.bump_gpu_state_gen();
        self.pos = snap.pos;
        self.mtp_kv_pos = snap.mtp_kv_pos;
        self.logits_valid = false;
        self.pending_mtp_h.clear();
        self.pending_mtp_toks.clear();
        self.prompt_history.clone_from(&snap.prompt_history);
        for (b, v) in self
            .gdp_states
            .iter()
            .zip(&snap.gdp_states)
            .take(NC_GDP_LAYERS_SSOT)
        {
            b.copy_from_host_bytes_fenced(v)?;
        }
        for (b, v) in self
            .gdp_conv_states
            .iter()
            .zip(&snap.gdp_conv)
            .take(NC_GDP_LAYERS_SSOT)
        {
            b.copy_from_host_bytes_fenced(v)?;
        }
        self.last_h_raw_f32
            .copy_from_host_bytes_fenced(&snap.last_h_raw)?;
        self.last_h_norm_bf16
            .copy_from_host_bytes_fenced(&snap.last_h_norm)?;
        self.ctx.sync_compute()
    }

    /// Issue `#1425`: Capture complete multi-session Host-RAM state (32L GDP + 8L DSA KV +
    /// optional MTP KV) with `ExpPack` `0-ULP` BF16 compression when `!self.kv_int8 && use_exppack`.
    /// Issue `#1651`: Zero-allocation, zero-sync conservative upper-bound estimate (in Host RAM
    /// bytes) of `snapshot_full_session_state`, used by `park_with_pinned_budget_fits_1651_ir`
    /// to reject oversized parks BEFORE allocating host snapshot buffers.
    pub fn estimate_full_session_snapshot_bytes(&self) -> usize {
        let gdp_bytes: usize = self
            .gdp_states
            .iter()
            .take(NC_GDP_LAYERS_SSOT)
            .map(|b| b.byte_len)
            .sum::<usize>()
            .saturating_add(
                self.gdp_conv_states
                    .iter()
                    .take(NC_GDP_LAYERS_SSOT)
                    .map(|b| b.byte_len)
                    .sum::<usize>(),
            )
            .saturating_add(self.last_h_raw_f32.byte_len)
            .saturating_add(self.last_h_norm_bf16.byte_len);
        let pos = crate::generated_low_ir::gdp_dsa_kv_pos_clamped_1650_ir(
            self.pos as u64,
            self.max_ctx as u64,
        ) as usize;
        let elem_bytes =
            crate::generated_low_ir::gdp_dsa_kv_elem_bytes_1650_ir(self.kv_int8) as usize;
        let dsa_layer_bytes = pos
            .saturating_mul(NC_DSA_HEAD_DIM * 2 + NC_DSA_IDX_DIM)
            .saturating_mul(elem_bytes);
        let mtp_pos = crate::generated_low_ir::gdp_dsa_mtp_active_pos_1650_ir(
            self.mtp.is_some(),
            self.mtp_kv_pos as u64,
            self.max_ctx as u64,
        ) as usize;
        let mtp_layer_bytes = mtp_pos
            .saturating_mul(NC_DSA_HEAD_DIM * 2 + NC_DSA_IDX_DIM)
            .saturating_mul(elem_bytes);
        let raw_kv_bytes = NC_DSA_LAYERS_SSOT
            .saturating_mul(dsa_layer_bytes)
            .saturating_add(mtp_layer_bytes);
        let scale_bytes = if self.kv_int8 {
            let sc_bytes = pos.saturating_mul(4);
            let mtp_sc_bytes = mtp_pos.saturating_mul(4);
            NC_DSA_LAYERS_SSOT
                .saturating_mul(3)
                .saturating_mul(sc_bytes)
                .saturating_add(if self.mtp.is_some() {
                    3usize.saturating_mul(mtp_sc_bytes)
                } else {
                    0
                })
        } else {
            0
        };
        gdp_bytes
            .saturating_add(raw_kv_bytes)
            .saturating_add(scale_bytes)
    }

    pub fn snapshot_full_session_state(
        &self,
        prefix_tokens: &[u32],
        use_exppack: bool,
    ) -> Result<NemoChonkFullSessionSnapshot, String> {
        let gdp = self.snapshot_prefix_state(prefix_tokens)?;
        let pos = crate::generated_low_ir::gdp_dsa_kv_pos_clamped_1650_ir(
            self.pos as u64,
            self.max_ctx as u64,
        ) as usize;
        let elem_bytes =
            crate::generated_low_ir::gdp_dsa_kv_elem_bytes_1650_ir(self.kv_int8) as usize;
        let k_bytes = pos * NC_DSA_HEAD_DIM * elem_bytes;
        let v_bytes = pos * NC_DSA_HEAD_DIM * elem_bytes;
        let idx_bytes = pos * NC_DSA_IDX_DIM * elem_bytes;
        let dsa_layer_bytes = k_bytes + v_bytes + idx_bytes;

        let mtp_pos = crate::generated_low_ir::gdp_dsa_mtp_active_pos_1650_ir(
            self.mtp.is_some(),
            self.mtp_kv_pos as u64,
            self.max_ctx as u64,
        ) as usize;
        let mtp_k_bytes = mtp_pos * NC_DSA_HEAD_DIM * elem_bytes;
        let mtp_v_bytes = mtp_pos * NC_DSA_HEAD_DIM * elem_bytes;
        let mtp_idx_bytes = mtp_pos * NC_DSA_IDX_DIM * elem_bytes;
        let mtp_layer_bytes = mtp_k_bytes + mtp_v_bytes + mtp_idx_bytes;

        let raw_kv_bytes = NC_DSA_LAYERS_SSOT * dsa_layer_bytes + mtp_layer_bytes;
        let mut raw_kv = vec![0u8; raw_kv_bytes];
        let mut off = 0usize;
        for kv in self.dsa_kv.iter().take(NC_DSA_LAYERS_SSOT) {
            if crate::generated_low_ir::gdn_qsa_weight_plane_has_bytes_1650_ir(k_bytes as u64) {
                kv.k_cache
                    .copy_to_host_bytes(&mut raw_kv[off..off + k_bytes])?;
                off += k_bytes;
                kv.v_cache
                    .copy_to_host_bytes(&mut raw_kv[off..off + v_bytes])?;
                off += v_bytes;
                kv.idx_k_cache
                    .copy_to_host_bytes(&mut raw_kv[off..off + idx_bytes])?;
                off += idx_bytes;
            }
        }
        if let Some(ref mtp) = self.mtp {
            if mtp_k_bytes > 0 {
                mtp.kv
                    .k_cache
                    .copy_to_host_bytes(&mut raw_kv[off..off + mtp_k_bytes])?;
                off += mtp_k_bytes;
                mtp.kv
                    .v_cache
                    .copy_to_host_bytes(&mut raw_kv[off..off + mtp_v_bytes])?;
                off += mtp_v_bytes;
                mtp.kv
                    .idx_k_cache
                    .copy_to_host_bytes(&mut raw_kv[off..off + mtp_idx_bytes])?;
            }
        }

        let mut kv_scales_raw = Vec::new();
        if self.kv_int8 {
            let sc_bytes = pos * 4;
            let mtp_sc_bytes = mtp_pos * 4;
            let total_sc = NC_DSA_LAYERS_SSOT * 3 * sc_bytes
                + if self.mtp.is_some() {
                    3 * mtp_sc_bytes
                } else {
                    0
                };
            kv_scales_raw.resize(total_sc, 0u8);
            let mut soff = 0usize;
            for kv in self.dsa_kv.iter().take(NC_DSA_LAYERS_SSOT) {
                if sc_bytes > 0 {
                    for sbuf in [&kv.k_scale, &kv.v_scale, &kv.idx_k_scale] {
                        if let Some(ref sb) = sbuf {
                            sb.copy_to_host_bytes(&mut kv_scales_raw[soff..soff + sc_bytes])?;
                        }
                        soff += sc_bytes;
                    }
                }
            }
            if let Some(ref mtp) = self.mtp {
                if mtp_sc_bytes > 0 {
                    for sbuf in [&mtp.kv.k_scale, &mtp.kv.v_scale, &mtp.kv.idx_k_scale] {
                        if let Some(ref sb) = sbuf {
                            sb.copy_to_host_bytes(&mut kv_scales_raw[soff..soff + mtp_sc_bytes])?;
                        }
                        soff += mtp_sc_bytes;
                    }
                }
            }
        }

        let kv_compressed =
            crate::generated_low_ir::gdp_dsa_kv_compress_enabled_1650_ir(self.kv_int8, use_exppack);
        let kv_payload = if kv_compressed {
            crate::exppack::exppack_compress_bf16_bytes(&raw_kv)?
        } else {
            raw_kv
        };
        let gdp_bytes: usize = gdp.gdp_states.iter().map(|v| v.len()).sum::<usize>()
            + gdp.gdp_conv.iter().map(|v| v.len()).sum::<usize>()
            + gdp.last_h_raw.len()
            + gdp.last_h_norm.len();
        let stored_bytes = gdp_bytes + kv_payload.len() + kv_scales_raw.len();
        Ok(NemoChonkFullSessionSnapshot {
            gdp,
            kv_int8: self.kv_int8,
            kv_compressed,
            has_mtp_kv: self.mtp.is_some(),
            raw_kv_bytes,
            stored_bytes,
            kv_payload,
            kv_scales_raw,
        })
    }

    /// Issue `#1425`: Restore a `NemoChonkFullSessionSnapshot` into active GPU GDP + DSA KV + MTP KV
    /// buffers with fail-closed `ExpPack` decompression and `100% 0-ULP` fidelity.
    pub fn restore_full_session_state(
        &mut self,
        snap: &NemoChonkFullSessionSnapshot,
    ) -> Result<(), String> {
        if snap.kv_int8 != self.kv_int8 {
            return Err("nc restore_full_session_state: kv_int8 mode mismatch".to_string());
        }
        if snap.gdp.pos > self.max_ctx || snap.gdp.mtp_kv_pos > self.max_ctx {
            return Err("nc restore_full_session_state: snapshot exceeds max_ctx".to_string());
        }
        if snap.has_mtp_kv != self.mtp.is_some() {
            return Err("nc restore_full_session_state: MTP presence mismatch".to_string());
        }
        self.bump_gpu_state_gen();
        let raw_owned: Vec<u8>;
        let raw_kv: &[u8] = if snap.kv_compressed {
            raw_owned = crate::exppack::exppack_decompress_bf16_bytes(&snap.kv_payload)?;
            &raw_owned
        } else {
            &snap.kv_payload
        };
        if raw_kv.len() != snap.raw_kv_bytes {
            return Err(format!(
                "nc restore_full_session_state: decoded KV len {} != {}",
                raw_kv.len(),
                snap.raw_kv_bytes
            ));
        }

        // Restore GDP + conv + metadata first
        self.restore_prefix_snapshot(&snap.gdp)?;

        let pos = snap.gdp.pos;
        let mtp_pos = if self.mtp.is_some() {
            snap.gdp.mtp_kv_pos
        } else {
            0
        };
        let elem_bytes = if self.kv_int8 { 1usize } else { 2usize };
        let k_bytes = pos * NC_DSA_HEAD_DIM * elem_bytes;
        let v_bytes = pos * NC_DSA_HEAD_DIM * elem_bytes;
        let idx_bytes = pos * NC_DSA_IDX_DIM * elem_bytes;
        let mut off = 0usize;
        for kv in self.dsa_kv.iter().take(NC_DSA_LAYERS_SSOT) {
            if k_bytes > 0 {
                kv.k_cache
                    .copy_from_host_bytes_fenced(&raw_kv[off..off + k_bytes])?;
                off += k_bytes;
                kv.v_cache
                    .copy_from_host_bytes_fenced(&raw_kv[off..off + v_bytes])?;
                off += v_bytes;
                kv.idx_k_cache
                    .copy_from_host_bytes_fenced(&raw_kv[off..off + idx_bytes])?;
                off += idx_bytes;
            }
        }
        if let Some(ref mtp) = self.mtp {
            let mk = mtp_pos * NC_DSA_HEAD_DIM * elem_bytes;
            let mv = mtp_pos * NC_DSA_HEAD_DIM * elem_bytes;
            let mi = mtp_pos * NC_DSA_IDX_DIM * elem_bytes;
            if mk > 0 {
                mtp.kv
                    .k_cache
                    .copy_from_host_bytes_fenced(&raw_kv[off..off + mk])?;
                off += mk;
                mtp.kv
                    .v_cache
                    .copy_from_host_bytes_fenced(&raw_kv[off..off + mv])?;
                off += mv;
                mtp.kv
                    .idx_k_cache
                    .copy_from_host_bytes_fenced(&raw_kv[off..off + mi])?;
            }
        }
        if self.kv_int8 {
            let sc_bytes = pos * 4;
            let mtp_sc_bytes = mtp_pos * 4;
            let mut soff = 0usize;
            for kv in self.dsa_kv.iter().take(NC_DSA_LAYERS_SSOT) {
                if sc_bytes > 0 {
                    for sbuf in [&kv.k_scale, &kv.v_scale, &kv.idx_k_scale] {
                        if let Some(ref sb) = sbuf {
                            sb.copy_from_host_bytes_fenced(
                                &snap.kv_scales_raw[soff..soff + sc_bytes],
                            )?;
                        }
                        soff += sc_bytes;
                    }
                }
            }
            if let Some(ref mtp) = self.mtp {
                if mtp_sc_bytes > 0 {
                    for sbuf in [&mtp.kv.k_scale, &mtp.kv.v_scale, &mtp.kv.idx_k_scale] {
                        if let Some(ref sb) = sbuf {
                            sb.copy_from_host_bytes_fenced(
                                &snap.kv_scales_raw[soff..soff + mtp_sc_bytes],
                            )?;
                        }
                        soff += mtp_sc_bytes;
                    }
                }
            }
        }
        self.ctx.sync_compute()
    }

    /// Issue `#1385`: Validate current live 66 GPU region byte lengths against Lean 4 SSOT
    /// (`nc_prefix_region_len_1385_ir`) and collect `(dev_ptr, offset, len)` dynamically
    /// (safe across `DualSlotReplay` pointer swaps; never touches `self.ssm_parity`).
    pub(crate) fn collect_prefix_66_regions(
        &self,
        pinned_bytes: usize,
    ) -> Result<
        [(CUdeviceptr, usize, usize); crate::generated_spec::NC_PREFIX_REGION_COUNT_1385_SSOT],
        String,
    > {
        use crate::generated_low_ir::{
            nc_prefix_batch_eligible_1385_ir, nc_prefix_region_len_1385_ir,
            nc_prefix_region_offset_1385_ir,
        };
        use crate::generated_spec::{
            NC_PREFIX_REGION_COUNT_1385_SSOT, NC_PREFIX_TOTAL_BYTES_1385_SSOT,
        };
        let total: usize = self.gdp_states.iter().map(|b| b.byte_len).sum::<usize>()
            + self
                .gdp_conv_states
                .iter()
                .map(|b| b.byte_len)
                .sum::<usize>()
            + self.last_h_raw_f32.byte_len
            + self.last_h_norm_bf16.byte_len;
        if !nc_prefix_batch_eligible_1385_ir(
            self.gdp_states.len() as u64,
            self.gdp_conv_states.len() as u64,
            pinned_bytes as u64,
            total as u64,
        ) {
            return Err(format!(
                "#1385 prefix layout ineligible: gdp={} conv={} total={} (expected {}) pinned={}",
                self.gdp_states.len(),
                self.gdp_conv_states.len(),
                total,
                NC_PREFIX_TOTAL_BYTES_1385_SSOT,
                pinned_bytes
            ));
        }
        let mut out = [(0u64, 0usize, 0usize); NC_PREFIX_REGION_COUNT_1385_SSOT];
        for (i, b) in self.gdp_states.iter().enumerate() {
            let len = nc_prefix_region_len_1385_ir(i as u64) as usize;
            let off = nc_prefix_region_offset_1385_ir(i as u64) as usize;
            if b.byte_len != len {
                return Err(format!("gdp_states[{i}] byte_len {} != {len}", b.byte_len));
            }
            out[i] = (b.ptr, off, len);
        }
        for (i, b) in self.gdp_conv_states.iter().enumerate() {
            let idx = 32 + i;
            let len = nc_prefix_region_len_1385_ir(idx as u64) as usize;
            let off = nc_prefix_region_offset_1385_ir(idx as u64) as usize;
            if b.byte_len != len {
                return Err(format!(
                    "gdp_conv_states[{i}] byte_len {} != {len}",
                    b.byte_len
                ));
            }
            out[idx] = (b.ptr, off, len);
        }
        let len64 = nc_prefix_region_len_1385_ir(64) as usize;
        let off64 = nc_prefix_region_offset_1385_ir(64) as usize;
        if self.last_h_raw_f32.byte_len != len64 {
            return Err(format!(
                "last_h_raw_f32 byte_len {} != {len64}",
                self.last_h_raw_f32.byte_len
            ));
        }
        out[64] = (self.last_h_raw_f32.ptr, off64, len64);
        let len65 = nc_prefix_region_len_1385_ir(65) as usize;
        let off65 = nc_prefix_region_offset_1385_ir(65) as usize;
        if self.last_h_norm_bf16.byte_len != len65 {
            return Err(format!(
                "last_h_norm_bf16 byte_len {} != {len65}",
                self.last_h_norm_bf16.byte_len
            ));
        }
        out[65] = (self.last_h_norm_bf16.ptr, off65, len65);
        Ok(out)
    }

    /// Issue `#1385`: Snapshot 66 prefix regions (`31,672,320 B`, `+0 B` VRAM) into a reusable
    /// `NemoChonkPinnedPrefixSlot` using Arm B (`PinnedAsync`) or Arm C (`PinnedBatch`).
    ///
    /// Invalidates `slot` before issuing DMA and republishes metadata ONLY after stream sync succeeds.
    pub fn snapshot_prefix_into_slot(
        &self,
        slot: &mut NemoChonkPinnedPrefixSlot,
        prefix_tokens: &[u32],
        requested_mode: NcPrefixCopyMode,
        record_gpu_events: bool,
    ) -> Result<NcPrefixTransferTiming, String> {
        use crate::cuda_ffi::CUmemcpyAttributes;
        use crate::generated_spec::{
            NC_PREFIX_REGION_COUNT_1385_SSOT, NC_PREFIX_TOTAL_BYTES_1385_SSOT,
        };
        use std::time::Instant;

        let t_total = Instant::now();
        // Hide prior generation before overwriting the single reusable pinned buffer!
        slot.invalidate();

        let mut first_pin_ns = 0u64;
        if slot.buf.is_none() {
            let tp = Instant::now();
            let pinned = PinnedHostBuf::alloc_uninit(&self.ctx, NC_PREFIX_TOTAL_BYTES_1385_SSOT)?;
            first_pin_ns = tp.elapsed().as_nanos() as u64;
            slot.buf = Some(pinned);
        }

        let pinned_bytes = slot.buf.as_ref().unwrap().byte_len;
        let regions = self.collect_prefix_66_regions(pinned_bytes)?;

        // Resolve Arm C -> Arm B before issuing if driver lacks `cuMemcpyBatchAsync(_v2)`.
        let effective_mode = match requested_mode {
            NcPrefixCopyMode::PinnedBatch if self.ctx.has_memcpy_batch_async() => {
                NcPrefixCopyMode::PinnedBatch
            }
            NcPrefixCopyMode::PinnedBatch | NcPrefixCopyMode::PinnedAsync => {
                NcPrefixCopyMode::PinnedAsync
            }
            NcPrefixCopyMode::LegacySync => {
                return Err(
                    "snapshot_prefix_into_slot called with LegacySync; use snapshot_prefix_state"
                        .to_string(),
                );
            }
        };

        // Preserve producer completion boundary on compute_stream (and any prior aux work).
        let stream = self.ctx.compute_stream;
        let mut ev0: CUevent = core::ptr::null_mut();
        let mut ev1: CUevent = core::ptr::null_mut();
        let have_events = record_gpu_events
            && unsafe {
                (self.ctx.api.cuEventCreate)(&mut ev0, 0) == CUDA_SUCCESS
                    && (self.ctx.api.cuEventCreate)(&mut ev1, 0) == CUDA_SUCCESS
            };
        if have_events {
            unsafe {
                let _ = (self.ctx.api.cuEventRecord)(ev0, stream);
            }
        }

        let t_issue = Instant::now();
        let pinned = slot.buf.as_mut().unwrap();
        let issue_res: Result<(), String> = match effective_mode {
            NcPrefixCopyMode::PinnedBatch => {
                let host_base = pinned.host_ptr as u64;
                let mut dsts = [0u64; NC_PREFIX_REGION_COUNT_1385_SSOT];
                let mut srcs = [0u64; NC_PREFIX_REGION_COUNT_1385_SSOT];
                let mut sizes = [0usize; NC_PREFIX_REGION_COUNT_1385_SSOT];
                for i in 0..NC_PREFIX_REGION_COUNT_1385_SSOT {
                    let (dev_ptr, off, len) = regions[i];
                    dsts[i] = host_base + off as u64;
                    srcs[i] = dev_ptr;
                    sizes[i] = len;
                }
                let mut attrs = CUmemcpyAttributes::stream_ordered();
                self.ctx
                    .memcpy_batch_async_compute(&mut dsts, &mut srcs, &mut sizes, &mut attrs)
            }
            NcPrefixCopyMode::PinnedAsync => {
                let mut r: Result<(), String> = Ok(());
                for (i, b) in self.gdp_states.iter().enumerate().take(NC_GDP_LAYERS_SSOT) {
                    let (_, off, len) = regions[i];
                    if let Err(e) = b.copy_to_pinned_compute_async(pinned, off, len) {
                        r = Err(e);
                        break;
                    }
                }
                if r.is_ok() {
                    for (i, b) in self
                        .gdp_conv_states
                        .iter()
                        .enumerate()
                        .take(NC_GDP_LAYERS_SSOT)
                    {
                        let (_, off, len) = regions[32 + i];
                        if let Err(e) = b.copy_to_pinned_compute_async(pinned, off, len) {
                            r = Err(e);
                            break;
                        }
                    }
                }
                if r.is_ok() {
                    let (_, off, len) = regions[64];
                    r = self
                        .last_h_raw_f32
                        .copy_to_pinned_compute_async(pinned, off, len);
                }
                if r.is_ok() {
                    let (_, off, len) = regions[65];
                    r = self
                        .last_h_norm_bf16
                        .copy_to_pinned_compute_async(pinned, off, len);
                }
                r
            }
            NcPrefixCopyMode::LegacySync => unreachable!(),
        };
        let issue_ns = t_issue.elapsed().as_nanos() as u64;

        if have_events {
            unsafe {
                let _ = (self.ctx.api.cuEventRecord)(ev1, stream);
            }
        }
        let t_wait = Instant::now();
        // Always drain stream even on partial issue failure so pinned buffer is never accessed after err!
        let sync_res = self.ctx.sync_compute();
        let wait_ns = t_wait.elapsed().as_nanos() as u64;

        let mut gpu_event_ns = 0u64;
        if have_events {
            if let Some(elapsed_fn) = self.ctx.api.cuEventElapsedTime {
                let mut ms = 0.0_f32;
                if unsafe { elapsed_fn(&mut ms, ev0, ev1) } == CUDA_SUCCESS && ms >= 0.0 {
                    gpu_event_ns = (ms as f64 * 1_000_000.0) as u64;
                }
            }
            unsafe {
                let _ = (self.ctx.api.cuEventDestroy_v2)(ev0);
                let _ = (self.ctx.api.cuEventDestroy_v2)(ev1);
            }
        }

        issue_res?;
        sync_res?;

        // Publish metadata atomically ONLY after all 66 regions landed cleanly in pinned host RAM.
        slot.tokens = prefix_tokens.to_vec();
        slot.pos = self.pos;
        slot.mtp_kv_pos = self.mtp_kv_pos;
        slot.prompt_history = self.prompt_history.clone();
        slot.last_mode = Some(effective_mode);
        slot.valid = true;
        slot.bind_live_gpu(
            self.gpu_state_gen,
            self.ssm_parity,
            self.gdp_buffer_ptr_digest(),
        );

        Ok(NcPrefixTransferTiming {
            first_pin_ns,
            issue_ns,
            wait_ns,
            total_ns: t_total.elapsed().as_nanos() as u64,
            gpu_event_ns,
            mode_used: Some(effective_mode),
        })
    }

    /// Issue `#1385`: Restore 66 prefix regions (`31,672,320 B`, `+0 B` VRAM) from a valid
    /// `NemoChonkPinnedPrefixSlot` into active GPU GDP buffers using Arm B (`PinnedAsync`) or
    /// Arm C (`PinnedBatch`). Never overwrites `self.ssm_parity` (`DualSlotReplay` safe).
    pub fn restore_prefix_from_slot(
        &mut self,
        slot: &NemoChonkPinnedPrefixSlot,
        requested_mode: NcPrefixCopyMode,
        record_gpu_events: bool,
    ) -> Result<NcPrefixTransferTiming, String> {
        use crate::cuda_ffi::CUmemcpyAttributes;
        use crate::generated_spec::NC_PREFIX_REGION_COUNT_1385_SSOT;
        use std::time::Instant;

        let t_total = Instant::now();
        if !slot.valid {
            return Err("#1385 restore_prefix_from_slot called on invalid slot".to_string());
        }
        let pinned = slot
            .buf
            .as_ref()
            .ok_or_else(|| "#1385 restore_prefix_from_slot missing pinned buffer".to_string())?;
        let regions = self.collect_prefix_66_regions(pinned.byte_len)?;

        let effective_mode = match requested_mode {
            NcPrefixCopyMode::PinnedBatch if self.ctx.has_memcpy_batch_async() => {
                NcPrefixCopyMode::PinnedBatch
            }
            NcPrefixCopyMode::PinnedBatch | NcPrefixCopyMode::PinnedAsync => {
                NcPrefixCopyMode::PinnedAsync
            }
            NcPrefixCopyMode::LegacySync => {
                return Err(
                    "restore_prefix_from_slot called with LegacySync; use restore_prefix_snapshot"
                        .to_string(),
                );
            }
        };

        self.logits_valid = false;
        self.bump_gpu_state_gen();
        let stream = self.ctx.compute_stream;
        let mut ev0: CUevent = core::ptr::null_mut();
        let mut ev1: CUevent = core::ptr::null_mut();
        let have_events = record_gpu_events
            && unsafe {
                (self.ctx.api.cuEventCreate)(&mut ev0, 0) == CUDA_SUCCESS
                    && (self.ctx.api.cuEventCreate)(&mut ev1, 0) == CUDA_SUCCESS
            };
        if have_events {
            unsafe {
                let _ = (self.ctx.api.cuEventRecord)(ev0, stream);
            }
        }

        let t_issue = Instant::now();
        let issue_res: Result<(), String> = match effective_mode {
            NcPrefixCopyMode::PinnedBatch => {
                let host_base = pinned.host_ptr as u64;
                let mut dsts = [0u64; NC_PREFIX_REGION_COUNT_1385_SSOT];
                let mut srcs = [0u64; NC_PREFIX_REGION_COUNT_1385_SSOT];
                let mut sizes = [0usize; NC_PREFIX_REGION_COUNT_1385_SSOT];
                for i in 0..NC_PREFIX_REGION_COUNT_1385_SSOT {
                    let (dev_ptr, off, len) = regions[i];
                    dsts[i] = dev_ptr;
                    srcs[i] = host_base + off as u64;
                    sizes[i] = len;
                }
                let mut attrs = CUmemcpyAttributes::stream_ordered();
                self.ctx
                    .memcpy_batch_async_compute(&mut dsts, &mut srcs, &mut sizes, &mut attrs)
            }
            NcPrefixCopyMode::PinnedAsync => {
                let mut r: Result<(), String> = Ok(());
                for (i, b) in self.gdp_states.iter().enumerate().take(NC_GDP_LAYERS_SSOT) {
                    let (_, off, len) = regions[i];
                    if let Err(e) = b.copy_from_pinned_compute_async(pinned, off, len) {
                        r = Err(e);
                        break;
                    }
                }
                if r.is_ok() {
                    for (i, b) in self
                        .gdp_conv_states
                        .iter()
                        .enumerate()
                        .take(NC_GDP_LAYERS_SSOT)
                    {
                        let (_, off, len) = regions[32 + i];
                        if let Err(e) = b.copy_from_pinned_compute_async(pinned, off, len) {
                            r = Err(e);
                            break;
                        }
                    }
                }
                if r.is_ok() {
                    let (_, off, len) = regions[64];
                    r = self
                        .last_h_raw_f32
                        .copy_from_pinned_compute_async(pinned, off, len);
                }
                if r.is_ok() {
                    let (_, off, len) = regions[65];
                    r = self
                        .last_h_norm_bf16
                        .copy_from_pinned_compute_async(pinned, off, len);
                }
                r
            }
            NcPrefixCopyMode::LegacySync => unreachable!(),
        };
        let issue_ns = t_issue.elapsed().as_nanos() as u64;

        if have_events {
            unsafe {
                let _ = (self.ctx.api.cuEventRecord)(ev1, stream);
            }
        }
        let t_wait = Instant::now();
        let sync_res = self.ctx.sync_compute();
        let wait_ns = t_wait.elapsed().as_nanos() as u64;

        let mut gpu_event_ns = 0u64;
        if have_events {
            if let Some(elapsed_fn) = self.ctx.api.cuEventElapsedTime {
                let mut ms = 0.0_f32;
                if unsafe { elapsed_fn(&mut ms, ev0, ev1) } == CUDA_SUCCESS && ms >= 0.0 {
                    gpu_event_ns = (ms as f64 * 1_000_000.0) as u64;
                }
            }
            unsafe {
                let _ = (self.ctx.api.cuEventDestroy_v2)(ev0);
                let _ = (self.ctx.api.cuEventDestroy_v2)(ev1);
            }
        }

        issue_res?;
        sync_res?;

        // Commit engine position & clear pending MTP queues ONLY after all 66 H2D copies landed!
        self.pos = slot.pos;
        self.mtp_kv_pos = slot.mtp_kv_pos;
        self.pending_mtp_h.clear();
        self.pending_mtp_toks.clear();
        self.prompt_history.clone_from(&slot.prompt_history);

        Ok(NcPrefixTransferTiming {
            first_pin_ns: 0,
            issue_ns,
            wait_ns,
            total_ns: t_total.elapsed().as_nanos() as u64,
            gpu_event_ns,
            mode_used: Some(effective_mode),
        })
    }

    /// Issue `#1353`: Prefill `delta_ids` starting at current `self.pos` (preserving prior DSA KV
    /// & GDP state for `0-ULP` multi-turn prefix reuse!). Bridges the boundary MTP KV slot
    /// `(last_h[pos-1], delta_ids[0])` when `sync_mtp_kv` is enabled.
    pub fn prefill_delta_tokens(
        &mut self,
        delta_ids: &[u32],
        sync_mtp_kv: bool,
    ) -> Result<u32, String> {
        if !nc_tekken_text_nonempty_1387_ir(delta_ids.len() as u64) {
            return Err("empty delta prompt".to_string());
        }
        self.bump_gpu_state_gen();
        let use_mtp = sync_mtp_kv
            && self.has_native_mtp()
            && nc_mtp_can_speculate(self.pos + delta_ids.len(), self.max_ctx, self.kv_int8);
        // Bridge the previous prefix's final hidden state into MTP KV slot `pos - 1`
        if nc_mtp_bridge_kv_ready_1387_ir(use_mtp, self.pos as u64, self.mtp_kv_pos as u64) {
            let use_normed_h = self.mtp.as_ref().is_some_and(|m| m.use_normed_h);
            let h_p = if use_normed_h {
                self.last_h_norm_bf16.ptr
            } else {
                self.last_h_raw_f32.ptr
            };
            let _ =
                self.run_mtp_single_step(h_p, use_normed_h, delta_ids[0], self.pos - 1, false)?;
            self.mtp_kv_pos = self.pos;
        }
        let disable_macro = matches!(
            std::env::var("LEANSONIC_NC_PREFILL_MACRO").as_deref(),
            Ok("0") | Ok("false")
        );
        let force_macro = std::env::var("LEANSONIC_NC_PREFILL_MACRO").is_ok();
        if nc_prefill_use_macro_1387_ir(
            disable_macro,
            force_macro,
            delta_ids.len() as u64,
            (self.pos + delta_ids.len()) as u64,
        ) {
            return self.prefill_macro_chunked_from_pos(delta_ids, use_mtp);
        }
        self.prompt_history.extend_from_slice(delta_ids);
        let use_normed_h = self.mtp.as_ref().is_some_and(|m| m.use_normed_h);
        let total = delta_ids.len();
        let mut offset = 0usize;
        let chunk_cap = if self.is_offloaded() {
            (self.cache_slots_per_layer / NC_MOE_TOPK).clamp(NC_MTP_MAX_B, NC_PREFILL_CHUNK)
        } else {
            NC_PREFILL_CHUNK
        };
        while nc_cursor_has_more_1387_ir(offset as u64, total as u64) {
            let rem = total - offset;
            let max_fast = NC_DSA_TOPK_SSOT.saturating_sub(self.pos).min(chunk_cap);
            let pos0 = self.pos;
            if nc_fast_prefill_chunk_eligible_1387_ir(rem as u64, max_fast as u64) {
                let take = rem.min(max_fast);
                let is_last = offset + take == total;
                let res = self.prefill_chunk_batched(&delta_ids[offset..offset + take], is_last)?;
                if use_mtp {
                    for i in 0..take.min(NC_PREFILL_CHUNK_SSOT) {
                        let next_idx = offset + i + 1;
                        if nc_cursor_has_more_1387_ir(next_idx as u64, total as u64) {
                            let h_p = if use_normed_h {
                                self.prefill_h_norm_bf16.ptr + (i * NC_DIM * 2) as u64
                            } else {
                                self.prefill_h_raw_f32.ptr + (i * NC_DIM * 4) as u64
                            };
                            let _ = self.run_mtp_single_step(
                                h_p,
                                use_normed_h,
                                delta_ids[next_idx],
                                pos0 + i,
                                false,
                            )?;
                            self.mtp_kv_pos = pos0 + i + 1;
                        }
                    }
                }
                offset += take;
                if nc_prefill_is_last_chunk_1387_ir(offset as u64, total as u64) {
                    return res
                        .ok_or_else(|| "missing batched delta prefill first token".to_string());
                }
            } else {
                let is_last = nc_prefill_is_last_chunk_1387_ir((offset + 1) as u64, total as u64);
                let res = self.forward_token(delta_ids[offset], is_last)?;
                if use_mtp && nc_cursor_has_more_1387_ir((offset + 1) as u64, total as u64) {
                    let h_p = if use_normed_h {
                        self.x_buf.ptr
                    } else {
                        self.last_h_raw_f32.ptr
                    };
                    let _ = self.run_mtp_single_step(
                        h_p,
                        use_normed_h,
                        delta_ids[offset + 1],
                        pos0,
                        false,
                    )?;
                    self.mtp_kv_pos = pos0 + 1;
                }
                offset += 1;
                if nc_prefill_is_last_chunk_1387_ir(offset as u64, total as u64) {
                    return res.ok_or_else(|| "missing delta prefill first token".to_string());
                }
            }
        }
        unreachable!()
    }

    #[inline]
    pub(crate) unsafe fn launch_smem(
        &self,
        func: CUfunction,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        smem_bytes: u32,
        params: &mut [*mut c_void],
        stream: CUstream,
    ) -> Result<(), String> {
        check_cu(
            (self.ctx.api.cuLaunchKernel)(
                func,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                smem_bytes,
                stream,
                params.as_mut_ptr(),
                core::ptr::null_mut(),
            ),
            "cuLaunchKernel(nemochonk)",
        )
    }

    #[inline]
    pub(crate) unsafe fn launch(
        &self,
        func: CUfunction,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        params: &mut [*mut c_void],
        stream: CUstream,
    ) -> Result<(), String> {
        self.launch_smem(func, grid, block, 0, params, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn launch_bf16_gemv(
        &self,
        w_ptr: CUdeviceptr,
        x_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        m: i32,
        k: i32,
        b: i32,
        mode: i32,
        stream: CUstream,
    ) -> Result<(), String> {
        // Use 2-row register-sharing GEMV for B=1 large projections (2x less X traffic + 2x weight MLP!).
        if nc_bf16_gemv_m1_fast_1387_ir(b.max(0) as u64, m.max(0) as u64) {
            let mut p_w = w_ptr;
            let mut p_x = x_ptr;
            let mut p_o = out_ptr;
            let mut pm = m;
            let mut pk = k;
            let mut pmode = mode;
            let mut args: [*mut c_void; 6] = [
                (&mut p_w as *mut CUdeviceptr).cast(),
                (&mut p_x as *mut CUdeviceptr).cast(),
                (&mut p_o as *mut CUdeviceptr).cast(),
                (&mut pm as *mut i32).cast(),
                (&mut pk as *mut i32).cast(),
                (&mut pmode as *mut i32).cast(),
            ];
            let gx = (m as u32) / 16;
            return self.launch(
                self.fns.bf16_gemv_2r,
                (gx, 1, 1),
                (256, 1, 1),
                &mut args,
                stream,
            );
        }
        // Single-read weight-sharing GEMV for `2 <= B <= 4` speculative verify: loads every weight
        // ONCE from GDDR7 (`4x` less DRAM traffic than `nc_bf16_gemv` at B=4, 100% 0-ULP identical!).
        if nc_small_batch_wshare_1387_ir(b.max(0) as u64) {
            let mut p_w = w_ptr;
            let mut p_x = x_ptr;
            let mut p_o = out_ptr;
            let mut pm = m;
            let mut pk = k;
            let mut pb = b;
            let mut pmode = mode;
            let mut args: [*mut c_void; 7] = [
                (&mut p_w as *mut CUdeviceptr).cast(),
                (&mut p_x as *mut CUdeviceptr).cast(),
                (&mut p_o as *mut CUdeviceptr).cast(),
                (&mut pm as *mut i32).cast(),
                (&mut pk as *mut i32).cast(),
                (&mut pb as *mut i32).cast(),
                (&mut pmode as *mut i32).cast(),
            ];
            let warps_per_cta = nc_gemv_warps_per_cta_1387_ir(m.max(0) as u64) as u32;
            let gx = (m as u32).div_ceil(warps_per_cta);
            return self.launch(
                self.fns.bf16_gemv_batch_wshare,
                (gx, 1, 1),
                (warps_per_cta * 32, 1, 1),
                &mut args,
                stream,
            );
        }
        // Issue #1680 (`nc_sm120_smem_cliffs_b16_1680`): `5 <= B <= 16` conflict-free `8 KiB` SMEM
        // + pre-barrier `__ldcs` BF16 GEMV (`16x` less GDDR7 router/indexer weight traffic, `0-ULP`!).
        if nc_nvfp4_use_b16_smem_1680_ir(b.max(0) as u64, k.max(0) as u64) {
            let mut p_w = w_ptr;
            let mut p_x = x_ptr;
            let mut p_o = out_ptr;
            let mut pm = m;
            let mut pk = k;
            let mut pb = b;
            let mut pmode = mode;
            let mut args: [*mut c_void; 7] = [
                (&mut p_w as *mut CUdeviceptr).cast(),
                (&mut p_x as *mut CUdeviceptr).cast(),
                (&mut p_o as *mut CUdeviceptr).cast(),
                (&mut pm as *mut i32).cast(),
                (&mut pk as *mut i32).cast(),
                (&mut pb as *mut i32).cast(),
                (&mut pmode as *mut i32).cast(),
            ];
            return self.launch(
                self.fns.bf16_gemv_b16_1680,
                ((m as u32).div_ceil(8), 1, 1),
                (256, 1, 1),
                &mut args,
                stream,
            );
        }
        let mut p_w = w_ptr;
        let mut p_x = x_ptr;
        let mut p_o = out_ptr;
        let mut pm = m;
        let mut pk = k;
        let mut pb = b;
        let mut pmode = mode;
        let mut args: [*mut c_void; 7] = [
            (&mut p_w as *mut CUdeviceptr).cast(),
            (&mut p_x as *mut CUdeviceptr).cast(),
            (&mut p_o as *mut CUdeviceptr).cast(),
            (&mut pm as *mut i32).cast(),
            (&mut pk as *mut i32).cast(),
            (&mut pb as *mut i32).cast(),
            (&mut pmode as *mut i32).cast(),
        ];
        // Adaptive warps/CTA to eliminate wave quantization on small-M shapes (idx_wk M=128, w_gate_down M=1280).
        let warps_per_cta = nc_gemv_warps_per_cta_1387_ir(m.max(0) as u64) as u32;
        let gx = (m as u32).div_ceil(warps_per_cta);
        self.launch(
            self.fns.bf16_gemv,
            (gx, b as u32, 1),
            (warps_per_cta * 32, 1, 1),
            &mut args,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn launch_bf16_linear_batch(
        &self,
        w_ptr: CUdeviceptr,
        x_ptr: CUdeviceptr,
        out_f32_ptr: CUdeviceptr,
        m: i32,
        k: i32,
        b: i32,
        accumulate: bool,
        stream: CUstream,
    ) -> Result<(), String> {
        // Use cuBLASLt BF16 Tensor Cores for wide prefill (`b > 32`); for `1 <= b <= 32` speculative
        // verify (`#1677`) use `nc_bf16_gemv` so accumulation order is 100% 0-ULP bit-identical to B=1 solo!
        if nc_bf16_batch_use_lt_wide_1677_ir(b.max(0) as u64) {
            if let (Some(ref lt), Some(ref ws)) = (&self.cublaslt, &self.lt_ws) {
                return lt.gemm_bf16(
                    w_ptr,
                    x_ptr,
                    out_f32_ptr,
                    m,
                    b,
                    k,
                    true,
                    if accumulate { 1.0 } else { 0.0 },
                    ws.ptr,
                    stream,
                );
            }
        }
        self.launch_bf16_gemv(
            w_ptr,
            x_ptr,
            out_f32_ptr,
            m,
            k,
            b,
            if accumulate { 1 } else { 0 },
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(crate) unsafe fn launch_bf16_linear_batch_raw(
        &self,
        w_ptr: CUdeviceptr,
        x_ptr: CUdeviceptr,
        out_f32_ptr: CUdeviceptr,
        m: i32,
        k: i32,
        b: i32,
        accumulate: bool,
        stream: CUstream,
    ) -> Result<(), String> {
        self.launch_bf16_linear_batch(w_ptr, x_ptr, out_f32_ptr, m, k, b, accumulate, stream)
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(crate) unsafe fn launch_linear_batch_raw(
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
        self.launch_linear_batch(w, x_ptr, out_f32_ptr, m, k, b, accumulate, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn launch_dsa_kv_store_raw(
        &self,
        kv: &NcDsaKvLayer,
        dsa: &DsaMixerGpu,
        qkv_ptr: CUdeviceptr,
        idx_k_ptr: CUdeviceptr,
        d_pos_ptr: CUdeviceptr,
        pos0: usize,
        b: usize,
        stream: CUstream,
    ) -> Result<(), String> {
        if kv.is_int8() {
            let mut p_qkv = qkv_ptr;
            let mut p_ikr = idx_k_ptr;
            let mut p_knw = dsa.idx_k_norm_w.ptr;
            let mut p_knb = dsa.idx_k_norm_b.ptr;
            let mut p_kc = kv.k_cache.ptr;
            let mut p_ks = kv.k_scale.as_ref().unwrap().ptr;
            let mut p_vc = kv.v_cache.ptr;
            let mut p_vs = kv.v_scale.as_ref().unwrap().ptr;
            let mut p_ik = kv.idx_k_cache.ptr;
            let mut p_iks = kv.idx_k_scale.as_ref().unwrap().ptr;
            let mut p_dp = d_pos_ptr;
            let mut p_pos0 = pos0 as i32;
            let mut pb = b as i32;
            let mut args: [*mut c_void; 13] = [
                (&mut p_qkv as *mut CUdeviceptr).cast(),
                (&mut p_ikr as *mut CUdeviceptr).cast(),
                (&mut p_knw as *mut CUdeviceptr).cast(),
                (&mut p_knb as *mut CUdeviceptr).cast(),
                (&mut p_kc as *mut CUdeviceptr).cast(),
                (&mut p_ks as *mut CUdeviceptr).cast(),
                (&mut p_vc as *mut CUdeviceptr).cast(),
                (&mut p_vs as *mut CUdeviceptr).cast(),
                (&mut p_ik as *mut CUdeviceptr).cast(),
                (&mut p_iks as *mut CUdeviceptr).cast(),
                (&mut p_dp as *mut CUdeviceptr).cast(),
                (&mut p_pos0 as *mut i32).cast(),
                (&mut pb as *mut i32).cast(),
            ];
            return self.launch(
                self.fns.dsa_kv_and_idx_k_store_batch_int8,
                (b as u32, 1, 1),
                (256, 1, 1),
                &mut args,
                stream,
            );
        }
        if nc_dsa_kv_store_single_1387_ir(b as u64) {
            let mut p_qkv = qkv_ptr;
            let mut p_ikr = idx_k_ptr;
            let mut p_knw = dsa.idx_k_norm_w.ptr;
            let mut p_knb = dsa.idx_k_norm_b.ptr;
            let mut p_kc = kv.k_cache.ptr;
            let mut p_vc = kv.v_cache.ptr;
            let mut p_ikc = kv.idx_k_cache.ptr;
            let mut p_dp = d_pos_ptr;
            let mut p_pos = pos0 as i32;
            let mut args: [*mut c_void; 9] = [
                (&mut p_qkv as *mut CUdeviceptr).cast(),
                (&mut p_ikr as *mut CUdeviceptr).cast(),
                (&mut p_knw as *mut CUdeviceptr).cast(),
                (&mut p_knb as *mut CUdeviceptr).cast(),
                (&mut p_kc as *mut CUdeviceptr).cast(),
                (&mut p_vc as *mut CUdeviceptr).cast(),
                (&mut p_ikc as *mut CUdeviceptr).cast(),
                (&mut p_dp as *mut CUdeviceptr).cast(),
                (&mut p_pos as *mut i32).cast(),
            ];
            self.launch(
                self.fns.dsa_kv_and_idx_k_store,
                (1, 1, 1),
                (256, 1, 1),
                &mut args,
                stream,
            )
        } else {
            let mut p_qkv = qkv_ptr;
            let mut p_ikr = idx_k_ptr;
            let mut p_knw = dsa.idx_k_norm_w.ptr;
            let mut p_knb = dsa.idx_k_norm_b.ptr;
            let mut p_kc = kv.k_cache.ptr;
            let mut p_vc = kv.v_cache.ptr;
            let mut p_ikc = kv.idx_k_cache.ptr;
            let mut p_dp = d_pos_ptr;
            let mut p_pos0 = pos0 as i32;
            let mut pb = b as i32;
            let mut args: [*mut c_void; 10] = [
                (&mut p_qkv as *mut CUdeviceptr).cast(),
                (&mut p_ikr as *mut CUdeviceptr).cast(),
                (&mut p_knw as *mut CUdeviceptr).cast(),
                (&mut p_knb as *mut CUdeviceptr).cast(),
                (&mut p_kc as *mut CUdeviceptr).cast(),
                (&mut p_vc as *mut CUdeviceptr).cast(),
                (&mut p_ikc as *mut CUdeviceptr).cast(),
                (&mut p_dp as *mut CUdeviceptr).cast(),
                (&mut p_pos0 as *mut i32).cast(),
                (&mut pb as *mut i32).cast(),
            ];
            self.launch(
                self.fns.dsa_kv_and_idx_k_store_batch,
                (b as u32, 1, 1),
                (256, 1, 1),
                &mut args,
                stream,
            )
        }
    }

    /// Runtime toggle for Issue `#1416` 16-key x 4-head single-row INT8 DSA Pass 1 (ABBA harness).
    pub fn set_dsa_pass1_single_16x4_enabled(&mut self, enabled: bool) {
        self.dsa_pass1_single_16x4_enabled = enabled;
    }

    pub(crate) unsafe fn launch_dsa_indexer_single_decode_raw(
        &self,
        kv: &NcDsaKvLayer,
        dsa: &DsaMixerGpu,
        x_ptr: CUdeviceptr,
        seq_len: usize,
        stream: CUstream,
    ) -> Result<(CUdeviceptr, i32), String> {
        self.launch_dsa_indexer_single_impl(
            kv,
            dsa,
            x_ptr,
            seq_len,
            true,
            self.idx_topk_dev.ptr,
            stream,
        )
    }

    pub(crate) unsafe fn launch_dsa_indexer_single_raw(
        &self,
        kv: &NcDsaKvLayer,
        dsa: &DsaMixerGpu,
        x_ptr: CUdeviceptr,
        seq_len: usize,
        stream: CUstream,
    ) -> Result<(CUdeviceptr, i32), String> {
        self.launch_dsa_indexer_single_impl(
            kv,
            dsa,
            x_ptr,
            seq_len,
            false,
            self.idx_topk_dev.ptr,
            stream,
        )
    }

    /// Issue `#1702` Arm B0: runs single-row INT8 DSA indexer directly into caller-supplied
    /// `dst_topk_ptr` (`topk_b16 + t * 8192`), eliminating per-row `8,192 B` D2D copy!
    pub(crate) unsafe fn launch_dsa_indexer_single_to_raw(
        &self,
        kv: &NcDsaKvLayer,
        dsa: &DsaMixerGpu,
        x_ptr: CUdeviceptr,
        seq_len: usize,
        dst_topk_ptr: CUdeviceptr,
        stream: CUstream,
    ) -> Result<(CUdeviceptr, i32), String> {
        self.launch_dsa_indexer_single_impl(kv, dsa, x_ptr, seq_len, false, dst_topk_ptr, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn launch_dsa_indexer_single_impl(
        &self,
        kv: &NcDsaKvLayer,
        dsa: &DsaMixerGpu,
        x_ptr: CUdeviceptr,
        seq_len: usize,
        is_single_decode: bool,
        dst_topk_ptr: CUdeviceptr,
        stream: CUstream,
    ) -> Result<(CUdeviceptr, i32), String> {
        {
            let mut p_x = x_ptr;
            let mut p_w = dsa.idx_q_in_norm_w.ptr;
            let mut p_b = dsa.idx_q_in_norm_b.ptr;
            let mut p_o = self.idx_q_norm.ptr;
            let mut eps = NC_EPS_IDX_LN;
            let mut args: [*mut c_void; 5] = [
                (&mut p_x as *mut CUdeviceptr).cast(),
                (&mut p_w as *mut CUdeviceptr).cast(),
                (&mut p_b as *mut CUdeviceptr).cast(),
                (&mut p_o as *mut CUdeviceptr).cast(),
                (&mut eps as *mut f32).cast(),
            ];
            self.launch(
                self.fns.layernorm_3072,
                (1, 1, 1),
                (256, 1, 1),
                &mut args,
                stream,
            )?;
        }
        self.launch_linear_gemv(
            dsa.idx_wq_b.as_ptr(),
            self.idx_q_norm.ptr,
            self.idx_q_buf.ptr,
            (NC_DSA_IDX_HEADS * NC_DSA_IDX_DIM) as i32,
            NC_DIM as i32,
            1,
            0,
            stream,
        )?;
        self.launch_bf16_gemv(
            dsa.idx_weights_proj.ptr,
            x_ptr,
            self.idx_w_buf.ptr,
            NC_DSA_IDX_HEADS as i32,
            NC_DIM as i32,
            1,
            0,
            stream,
        )?;
        if kv.is_int8() {
            // 0-host-sync GPU 2-Pass 11-bit Radix Top-2048!
            check_cu(
                (self.ctx.api.cuMemsetD32Async)(self.idx_hist_single.ptr, 0, 2048, stream),
                "memset(idx_hist_single)",
            )?;
            let pos0 = (seq_len - 1) as i32;
            if nc_dsa_pass1_single_16x4_eligible_1416_ir(
                self.dsa_pass1_single_16x4_enabled,
                is_single_decode,
                kv.is_int8(),
                seq_len as u64,
                self.max_ctx as u64,
            ) {
                let mut p_qi = self.idx_q_buf.ptr;
                let mut p_wi = self.idx_w_buf.ptr;
                let mut p_ik = kv.idx_k_cache.ptr;
                let mut p_iks = kv.idx_k_scale.as_ref().unwrap().ptr;
                let mut p_sc = self.idx_scores.ptr;
                let mut p_h = self.idx_hist_single.ptr;
                let mut p_sl = seq_len as i32;
                let mut args: [*mut c_void; 7] = [
                    (&mut p_qi as *mut CUdeviceptr).cast(),
                    (&mut p_wi as *mut CUdeviceptr).cast(),
                    (&mut p_ik as *mut CUdeviceptr).cast(),
                    (&mut p_iks as *mut CUdeviceptr).cast(),
                    (&mut p_sc as *mut CUdeviceptr).cast(),
                    (&mut p_h as *mut CUdeviceptr).cast(),
                    (&mut p_sl as *mut i32).cast(),
                ];
                let tile_part = crate::tile_partition::TilePartition2D::new(
                    1,
                    seq_len,
                    1,
                    crate::generated_spec::NC_DSA_PASS1_SINGLE_16X4_KEYS_PER_CTA_1416_SSOT,
                    self.max_ctx,
                )
                .map_err(|e| format!("nc_dsa_pass1_16x4 TilePartition2D invalid: {e:?}"))?;
                let grid_x = tile_part.grid_c as u32;
                debug_assert_eq!(
                    grid_x,
                    nc_dsa_pass1_single_16x4_grid_x_1416_ir(seq_len as u64) as u32
                );
                self.launch(
                    self.fns.dsa_indexer_scores_hist_single_16x4_int8,
                    (grid_x, 1, 1),
                    (NC_DSA_PASS1_SINGLE_16X4_THREADS_1416_SSOT as u32, 1, 1),
                    &mut args,
                    stream,
                )?;
            } else {
                let mut p_qi = self.idx_q_buf.ptr;
                let mut p_wi = self.idx_w_buf.ptr;
                let mut p_ik = kv.idx_k_cache.ptr;
                let mut p_iks = kv.idx_k_scale.as_ref().unwrap().ptr;
                let mut p_sc = self.idx_scores.ptr;
                let mut p_h = self.idx_hist_single.ptr;
                let mut p_p0 = pos0;
                let mut pb = 1i32;
                let mut pstr = self.max_ctx as i32;
                let mut args: [*mut c_void; 9] = [
                    (&mut p_qi as *mut CUdeviceptr).cast(),
                    (&mut p_wi as *mut CUdeviceptr).cast(),
                    (&mut p_ik as *mut CUdeviceptr).cast(),
                    (&mut p_iks as *mut CUdeviceptr).cast(),
                    (&mut p_sc as *mut CUdeviceptr).cast(),
                    (&mut p_h as *mut CUdeviceptr).cast(),
                    (&mut p_p0 as *mut i32).cast(),
                    (&mut pb as *mut i32).cast(),
                    (&mut pstr as *mut i32).cast(),
                ];
                self.launch(
                    self.fns.dsa_indexer_scores_hist_batch_int8,
                    ((seq_len as u32).div_ceil(256), 1, 1),
                    (128, 1, 1),
                    &mut args,
                    stream,
                )?;
            }
            self.launch_dsa_topk2048_dispatch_raw(
                self.idx_scores.ptr,
                self.idx_hist_single.ptr,
                dst_topk_ptr,
                pos0 as usize,
                1,
                self.max_ctx,
                stream,
            )?;
            return Ok((dst_topk_ptr, NC_DSA_TOPK as i32));
        }

        // BF16 exact host sort fallback
        {
            let mut p_qi = self.idx_q_buf.ptr;
            let mut p_wi = self.idx_w_buf.ptr;
            let mut p_ik = kv.idx_k_cache.ptr;
            let mut p_sc = self.idx_scores.ptr;
            let mut p_sl = seq_len as i32;
            let mut args: [*mut c_void; 5] = [
                (&mut p_qi as *mut CUdeviceptr).cast(),
                (&mut p_wi as *mut CUdeviceptr).cast(),
                (&mut p_ik as *mut CUdeviceptr).cast(),
                (&mut p_sc as *mut CUdeviceptr).cast(),
                (&mut p_sl as *mut i32).cast(),
            ];
            self.launch(
                self.fns.dsa_indexer_scores,
                ((seq_len as u32).div_ceil(8), 1, 1),
                (256, 1, 1),
                &mut args,
                stream,
            )?;
        }
        self.ctx.sync_compute()?;
        let mut scores_host = vec![0.0f32; seq_len];
        self.idx_scores.copy_to_host_f32(&mut scores_host)?;
        let mut order: Vec<i32> = (0..seq_len as i32).collect();
        order.select_nth_unstable_by(NC_DSA_TOPK, |&a, &b| {
            scores_host[b as usize]
                .total_cmp(&scores_host[a as usize])
                .then_with(|| a.cmp(&b))
        });
        order.truncate(NC_DSA_TOPK);
        order.sort_unstable();
        let bytes = core::slice::from_raw_parts(order.as_ptr().cast::<u8>(), order.len() * 4);
        self.idx_topk_dev.copy_from_host_bytes_fenced(bytes)?;
        Ok((self.idx_topk_dev.ptr, NC_DSA_TOPK as i32))
    }

    /// Issue `#1292`: Shared INT8 DSA Lightning Indexer Pass 1 across `B ∈ [2, 4]` verify rows
    /// (`P >= 2048`). Runs the exact single-row LayerNorm + Q/weight GEMVs into borrowed idle
    /// `NcMacroPrefillScratch` rows `0..B` (`0 B` extra VRAM), then launches
    /// `nc_dsa_indexer_scores_hist_batch_int8` ONCE to share all INT8 index key reads across `B` rows.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn launch_dsa_indexer_verify_batch_pass1_raw(
        &self,
        kv: &NcDsaKvLayer,
        dsa: &DsaMixerGpu,
        sc: &NcMacroPrefillScratch,
        x_base: CUdeviceptr,
        pos0: usize,
        b: usize,
        stream: CUstream,
    ) -> Result<(), String> {
        let q_row_bytes = NC_DSA_IDX_HEADS * NC_DSA_IDX_DIM * 4;
        let w_row_bytes = NC_DSA_IDX_HEADS * 4;
        for t in 0..b {
            let x_row = x_base + (t * NC_DIM * 2) as u64;
            {
                let mut p_x = x_row;
                let mut p_w = dsa.idx_q_in_norm_w.ptr;
                let mut p_b = dsa.idx_q_in_norm_b.ptr;
                let mut p_o = self.idx_q_norm.ptr;
                let mut eps = NC_EPS_IDX_LN;
                let mut args: [*mut c_void; 5] = [
                    (&mut p_x as *mut CUdeviceptr).cast(),
                    (&mut p_w as *mut CUdeviceptr).cast(),
                    (&mut p_b as *mut CUdeviceptr).cast(),
                    (&mut p_o as *mut CUdeviceptr).cast(),
                    (&mut eps as *mut f32).cast(),
                ];
                self.launch(
                    self.fns.layernorm_3072,
                    (1, 1, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )?;
            }
            self.launch_linear_gemv(
                dsa.idx_wq_b.as_ptr(),
                self.idx_q_norm.ptr,
                sc.idx_q_sub.ptr + (t * q_row_bytes) as u64,
                (NC_DSA_IDX_HEADS * NC_DSA_IDX_DIM) as i32,
                NC_DIM as i32,
                1,
                0,
                stream,
            )?;
            self.launch_bf16_gemv(
                dsa.idx_weights_proj.ptr,
                x_row,
                sc.idx_w_sub.ptr + (t * w_row_bytes) as u64,
                NC_DSA_IDX_HEADS as i32,
                NC_DIM as i32,
                1,
                0,
                stream,
            )?;
        }
        check_cu(
            (self.ctx.api.cuMemsetD32Async)(
                sc.idx_hist_sub.ptr,
                0,
                b * NC_VERIFY_IDX_HIST_BINS_1292_SSOT,
                stream,
            ),
            "memset(idx_hist_sub_verify)",
        )?;
        let grid_x = nc_dsa_verify_idx_share_grid_x_1292_ir(pos0 as u64, b as u64) as u32;
        let mut p_qi = sc.idx_q_sub.ptr;
        let mut p_wi = sc.idx_w_sub.ptr;
        let mut p_ik = kv.idx_k_cache.ptr;
        let mut p_iks = kv.idx_k_scale.as_ref().unwrap().ptr;
        let mut p_sc = sc.idx_scores_sub.ptr;
        let mut p_h = sc.idx_hist_sub.ptr;
        let mut p_p0 = pos0 as i32;
        let mut pb = b as i32;
        let mut pstr = sc.max_ctx_alloc as i32;
        let mut args: [*mut c_void; 9] = [
            (&mut p_qi as *mut CUdeviceptr).cast(),
            (&mut p_wi as *mut CUdeviceptr).cast(),
            (&mut p_ik as *mut CUdeviceptr).cast(),
            (&mut p_iks as *mut CUdeviceptr).cast(),
            (&mut p_sc as *mut CUdeviceptr).cast(),
            (&mut p_h as *mut CUdeviceptr).cast(),
            (&mut p_p0 as *mut i32).cast(),
            (&mut pb as *mut i32).cast(),
            (&mut pstr as *mut i32).cast(),
        ];
        self.launch(
            self.fns.dsa_indexer_scores_hist_batch_int8,
            (grid_x, 1, 1),
            (128, 1, 1),
            &mut args,
            stream,
        )
    }
}
