//! `LoopGdpGqaEngine` Batch C CUDA hooks delegating stats & Lean IR tests to `crate::batch_spec_stats` (`#1527` Phase 2).
#![allow(unused_imports)]
use super::prefix_cache::{dory2_f32_to_order_key_cpu_1454, masked_argmax_dory2_cpu_1454};
use super::*;
pub use crate::batch_spec_stats::*;
use crate::copy_drafter::dory_suffix::argmax_excluding_tok_1473;
use crate::cuda_ffi::{check_cu, CUdeviceptr, CapturedGraphExec};
use crate::generated_low_ir::*;
use crate::generated_spec::*;
use crate::grammar::{AllowBitset, CompiledGrammar};
use core::ffi::c_void;
use std::cell::Cell;
use std::time::Instant;

impl LoopGdpGqaEngine {
    pub fn set_fused_catchup_enabled_1478(&mut self, enabled: bool) {
        self.batch_c.fused_catchup_enabled = enabled;
    }

    pub fn set_sparse_lmhead_enabled_1484(&mut self, enabled: bool) {
        self.batch_c.sparse_lmhead_enabled = enabled;
    }

    pub fn set_grammar_batch_enabled_1480(&mut self, enabled: bool) {
        self.batch_c.grammar_batch_enabled = enabled;
    }

    /// Issue `#1508`: Toggle union-masked batched Q8 LM-head weight skip for ABBA benchmarking.
    pub fn set_sparse_batch_lmhead_enabled_1508(&mut self, enabled: bool) {
        self.batch_c.sparse_batch_lmhead_enabled_1508 = enabled;
    }

    /// Issue `#1490`: Configure speculative width clamping (`0 = legacy A`, `1 = B rem+ctx`, `2 = C rem+ctx+tier`).
    pub fn set_spec_width_clamp_mode_1490(&mut self, mode: u8) {
        self.batch_c.spec_width_clamp_mode_1490 = mode.min(2);
    }

    /// Issue `#1491`: Read cumulative `(target_layer_calls, draft_layer_calls)` executed in prefill.
    pub fn prefill_layer_call_counts_1491(&self) -> (u64, u64) {
        (
            self.batch_c.prefill_target_layer_calls,
            self.batch_c.prefill_draft_layer_calls,
        )
    }

    /// Issue `#1491`: Reset prefill `(target, draft)` layer call counters.
    pub fn reset_prefill_layer_call_counts_1491(&mut self) {
        self.batch_c.prefill_target_layer_calls = 0;
        self.batch_c.prefill_draft_layer_calls = 0;
    }

    /// Issue `#1497`: Configure state-only tail early-stop (`0 = full A`, `1 = skip MLP51 B`, `2 = stop at GDP50 C`).
    /// Clears affected captured graphs (`suffix_verify_graphs`, `catchup_graphs`) on mode change!
    pub fn set_state_only_tail_mode_1497(&mut self, mode: u8) {
        let m = mode.min(2);
        if self.batch_c.state_only_tail_mode_1497 != m {
            self.batch_c.state_only_tail_mode_1497 = m;
            self.suffix_verify_graphs.clear();
            self.catchup_graphs.clear();
        }
    }

    /// Issue `#1497`: Read `(skipped_gdp50_oproj_calls, skipped_mlp51_calls)` counters.
    pub fn state_only_skip_counts_1497(&self) -> (u64, u64) {
        (
            self.batch_c.skipped_gdp50_oproj_calls_1497.get(),
            self.batch_c.skipped_mlp51_calls_1497.get(),
        )
    }

    /// Issue `#1497`: Reset state-only tail skip counters.
    pub fn reset_state_only_skip_counts_1497(&mut self) {
        self.batch_c.skipped_gdp50_oproj_calls_1497.set(0);
        self.batch_c.skipped_mlp51_calls_1497.set(0);
    }

    /// Issue `#1518`: Toggle routing width-7 Suffix verify history into idle `wy_gdp_ws`
    /// (preserving GPU Row-6 fork checkpoint; default ON).
    pub fn set_wy_hist_enabled_1518(&mut self, enabled: bool) {
        self.batch_c.wy_hist_1518_enabled = enabled;
    }

    /// Issue `#1518`: Query whether width-7 Suffix WY-workspace history routing is enabled.
    pub fn wy_hist_enabled_1518(&self) -> bool {
        self.batch_c.wy_hist_1518_enabled
    }

    /// Issue `#1519`: Toggle 2-slice reverse top-16 Suffix scan for `P > 16,384` & `max_new 4..8`
    /// (default ON).
    pub fn set_short_suffix_enabled_1519(&mut self, enabled: bool) {
        self.batch_c.short_suffix_1519_enabled = enabled;
    }

    /// Issue `#1519`: Query whether short-generation 2-slice reverse Suffix scan is enabled.
    pub fn short_suffix_enabled_1519(&self) -> bool {
        self.batch_c.short_suffix_1519_enabled
    }

    /// Issue `#1514`: Select NamedFunction forced-prefix batch verification mode
    /// (`0` = Arm A Solo, `1` = Arm B `verify_grammar_batch_1480`, `2` = Arm C Shifted Single-Row Q8).
    pub fn set_named_tool_batch_mode_1514(&mut self, mode: u8) {
        self.batch_c.named_tool_batch_mode_1514 = mode.min(2);
    }

    /// Issue `#1514`: Read `(rounds, emitted_tokens)` telemetry for NamedFunction batch verification.
    pub fn named_tool_batch_stats_1514(&self) -> (u64, u64) {
        (
            self.batch_c.named_tool_batch_rounds_1514,
            self.batch_c.named_tool_batch_tokens_1514,
        )
    }

    /// Issue `#1514`: Reset NamedFunction batch telemetry counters.
    pub fn reset_named_tool_batch_stats_1514(&mut self) {
        self.batch_c.named_tool_batch_rounds_1514 = 0;
        self.batch_c.named_tool_batch_tokens_1514 = 0;
    }

    pub fn set_evict_first_mode(&mut self, one_pass_weights: bool, streaming_kv: bool) {
        if self.evict_first_1pass != one_pass_weights || self.evict_first_kv != streaming_kv {
            self.evict_first_1pass = one_pass_weights;
            self.evict_first_kv = streaming_kv;
            self.solo_graphs.clear();
            self.masked_solo_graphs.clear();
            self.spec_round_graphs.clear();
            self.suffix_verify_graphs.clear();
            self.catchup_graphs.clear();
        }
    }

    pub fn set_hybrid_spec_mode(&mut self, suffix_drafter: bool, dynamic_gamma: bool) {
        self.hybrid_suffix_spec = suffix_drafter;
        self.dynamic_gamma = dynamic_gamma;
    }

    pub fn set_use_fp8_prefill(&mut self, use_fp8: bool) {
        if self.use_fp8_prefill != use_fp8 {
            self.live_kv.invalidate_long_cache_config_change();
        }
        self.use_fp8_prefill = use_fp8;
        if !use_fp8 {
            self.prefill_state.clear_mlp_cache();
        }
    }

    pub fn prefill_chunk_cap(&self) -> usize {
        self.prefill_chunk_cap
    }

    /// `#1452`: Control Prefill WY-GDP and chunk size (`<= prefill_chunk_cap`) for ABBA & parity testing.
    pub fn set_prefill_opt_mode(&mut self, use_wy_gdp: bool, chunk_override: Option<usize>) {
        let new_chunk = match chunk_override {
            Some(c) => c.clamp(64, self.prefill_chunk_cap),
            None => self.prefill_chunk_cap,
        };
        if self.use_wy_gdp != use_wy_gdp || self.effective_prefill_chunk != new_chunk {
            self.live_kv.invalidate_long_cache_config_change();
        }
        self.use_wy_gdp = use_wy_gdp;
        self.effective_prefill_chunk = new_chunk;
    }

    pub fn set_num_loops(&mut self, k: usize) -> Result<(), String> {
        if !dory2_valid_num_loops_1423_ir(k as u64) {
            return Err(format!("invalid Dory2 num_loops={k} (must be 1..=4)"));
        }
        if self.num_loops != k {
            self.live_kv.invalidate();
            self.logits_valid = false;
        }
        self.num_loops = k;
        Ok(())
    }

    pub fn set_kv_mode(&mut self, mode: Dory2KvMode) {
        if self.kv_mode != mode {
            self.live_kv.invalidate();
            self.logits_valid = false;
        }
        self.kv_mode = mode;
    }

    pub fn set_draft_loops(&mut self, d: usize) -> Result<(), String> {
        if d == 0 || d > DORY2_MAX_LOOPS_1423_SSOT {
            return Err(format!("invalid Dory2 draft_loops={d}"));
        }
        if self.draft_loops != d {
            self.live_kv.invalidate();
            self.logits_valid = false;
        }
        self.draft_loops = d;
        Ok(())
    }

    pub fn set_use_cuda_graphs(&mut self, enable: bool) {
        self.use_cuda_graphs = enable;
    }

    /// `#1452`: Control GQA-3 `uint4` Dynamic Split-KV and `192`-CTA GDP candidate for ABBA & parity testing.
    pub fn set_decode_opt_mode(&mut self, use_gqa3_splitkv: bool, use_gdp_192cta: bool) {
        if self.use_gqa3_splitkv != use_gqa3_splitkv || self.use_gdp_192cta != use_gdp_192cta {
            self.use_gqa3_splitkv = use_gqa3_splitkv;
            self.use_gdp_192cta = use_gdp_192cta;
            self.solo_graphs.clear();
            self.masked_solo_graphs.clear();
            self.spec_round_graphs.clear();
            self.suffix_verify_graphs.clear();
            self.catchup_graphs.clear();
        }
    }

    /// Issue `#1490`: Compute Lean-governed `Bcap` for active clamp mode (`None` in legacy Mode 0).
    #[inline]
    pub(super) fn spec_bcap_for_mode_1490(&self, rem: usize) -> Option<usize> {
        match self.batch_c.spec_width_clamp_mode_1490 {
            0 => None,
            1 => Some(dory2_spec_bcap_no_tier_1490_ir(
                rem as u64,
                self.pos as u64,
                self.max_ctx as u64,
            ) as usize),
            _ => Some(
                dory2_spec_bcap_1490_ir(rem as u64, self.pos as u64, self.max_ctx as u64) as usize,
            ),
        }
    }

    /// Issue `#1490`: Execute a 1-token boundary Solo step (`Bcap == 1` or legacy tier-cross)
    /// with `#1473` forbidden-ID exclusion and headless `d`-loop draft bank state sync so the
    /// draft bank never lags behind Target.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn step_boundary_solo_with_draft_sync_1490(
        &mut self,
        cur: u32,
        pos0: usize,
        tier0: u8,
        draft_loops: usize,
        forbidden_tok: Option<u32>,
        stats: &mut Dory2SpecStats,
    ) -> Result<u32, String> {
        let t_step = std::time::Instant::now();
        let mut next_tok = self.forward_token(cur)?;
        self.sanitize_target_row_1473(0, &mut next_tok, forbidden_tok, stats)?;
        self.run_recurrent_and_output_dev_ex(
            self.h_in_buf.ptr,
            1,
            0,
            pos0 as i32,
            tier0,
            true,
            draft_loops,
            None,
            false,
            false,
            true,
        )?;
        stats.verify_ms += t_step.elapsed().as_secs_f64() * 1000.0;
        stats.boundary_solo_steps += 1;
        stats.width_hist[0] += 1;
        Ok(next_tok)
    }

    pub fn batch_c_stats(&self) -> Dory2BatchCStats {
        Dory2BatchCStats {
            fused_catchup_rounds: self.batch_c.fused_catchup_rounds,
            sparse_lmhead_steps: self.batch_c.sparse_lmhead_steps,
            grammar_batch_rounds: self.batch_c.grammar_batch_rounds,
            grammar_batch_accepted: self.batch_c.grammar_batch_accepted,
        }
    }

    pub fn reset_batch_c_stats(&mut self) {
        self.batch_c.fused_catchup_rounds = 0;
        self.batch_c.sparse_lmhead_steps = 0;
        self.batch_c.grammar_batch_rounds = 0;
        self.batch_c.grammar_batch_accepted = 0;
    }

    // ========================================================================
    // Issue `#1478`: Split Rollback & Fused `B=2` Catchup + Next Step-0 Graph
    // ========================================================================

    /// Roll back Input-14 + Target slots to `target_step` and Draft slots to `draft_step` (`#1478`).
    pub(super) fn restore_all_active_slots_split_1478(
        &self,
        num_loops: usize,
        target_step: usize,
        draft_step: usize,
    ) -> Result<(), String> {
        for s in 0..6 {
            self.restore_slot_step(s, target_step)?;
        }
        let target_end = 6 + num_loops * 11 + 6;
        for s in 6..target_end {
            self.restore_slot_step(s, target_step)?;
        }
        for s in 56..DORY2_TOTAL_GDP_SLOTS_1423_SSOT {
            self.restore_slot_step(s, draft_step)?;
        }
        Ok(())
    }

    /// Replay (or capture) a fused `B=2` draft catchup + next round's step-0..g draft + target
    /// verify CUDA Graph (`#1478`), saving 38 full draft layer weight reads per full-accept round!
    #[allow(clippy::too_many_arguments)]
    pub(super) fn replay_fused_catchup_round_1478(
        &mut self,
        num_loops: usize,
        draft_loops: usize,
        g_this: usize,
        tier0: u8,
        prev_src_row: usize,
        cur: u32,
        pos0: usize,
    ) -> Result<([u32; 8], Vec<u32>), String> {
        let b_ver = g_this + 1;
        let row_bytes = DORY2_HIDDEN_1423_SSOT * 4;
        let key = (
            num_loops,
            draft_loops,
            self.kv_mode,
            g_this,
            tier0,
            prev_src_row,
        );
        if !self.batch_c.fused_spec_round_graphs.contains_key(&key) {
            self.ctx.sync_compute()?;
            let graph = CapturedGraphExec::capture(&self.ctx, |stream| {
                // 1. Copy deferred last Input-14 row (`prev_src_row` ∈ {4, 5}) -> row 0 (`12 KiB`)
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                            self.draft_h_in_buf.ptr,
                            self.draft_h_in_buf.ptr + (prev_src_row * row_bytes) as u64,
                            row_bytes,
                            stream,
                        ),
                        "dory2_1478_copy_deferred_h_in",
                    )?;
                }
                // 2. Step 0 Input-14 writes into row 1 (`pos0`, hist row 0)
                let h_row1 = self.draft_h_in_buf.ptr + row_bytes as u64;
                self.run_input_block_dev(
                    self.draft_toks_dev.ptr,
                    h_row1,
                    1,
                    self.d_pos_dev.ptr,
                    0,
                    tier0,
                    Some((0, 1)),
                )?;
                // 3. Fused `B=2` Draft over rows [0, 1] at `pos0 - 1`, hist (0, 2), project_last_row!
                self.run_recurrent_and_output_dev(
                    self.draft_h_in_buf.ptr,
                    2,
                    self.d_pos_dev.ptr,
                    -1,
                    tier0,
                    true,
                    draft_loops,
                    Some((0, 2)),
                    false,
                    true,
                )?;
                self.launch_argmax_2stage(1, self.draft_toks_dev.ptr + 4)?;

                // 4. Remaining draft steps `1..g_this` (Input-14 -> row step+1, Draft hist -> step+1)
                for step in 1..g_this {
                    let h_dst = self.draft_h_in_buf.ptr + ((step + 1) * row_bytes) as u64;
                    self.run_input_block_dev(
                        self.draft_toks_dev.ptr + (step * 4) as u64,
                        h_dst,
                        1,
                        self.d_pos_dev.ptr,
                        step as i32,
                        tier0,
                        Some((step, 1)),
                    )?;
                    self.run_recurrent_and_output_dev(
                        h_dst,
                        1,
                        self.d_pos_dev.ptr,
                        step as i32,
                        tier0,
                        true,
                        draft_loops,
                        Some((step + 1, 1)),
                        false,
                        true,
                    )?;
                    self.launch_argmax_2stage(
                        1,
                        self.draft_toks_dev.ptr + ((step + 1) * 4) as u64,
                    )?;
                }
                // 5. Final Input-14 row `g_this` -> row `g_this + 1` (row 5)
                let h_last = self.draft_h_in_buf.ptr + ((g_this + 1) * row_bytes) as u64;
                self.run_input_block_dev(
                    self.draft_toks_dev.ptr + (g_this * 4) as u64,
                    h_last,
                    1,
                    self.d_pos_dev.ptr,
                    g_this as i32,
                    tier0,
                    None,
                )?;
                // 6. Target verify `B = g_this + 1` over rows `1..=g_this+1` (`hist = (0, g_this)`)
                self.run_recurrent_and_output_dev(
                    h_row1,
                    b_ver,
                    self.d_pos_dev.ptr,
                    0,
                    tier0,
                    false,
                    num_loops,
                    Some((0, g_this)),
                    true,
                    false,
                )?;
                self.launch_argmax_2stage(b_ver, self.target_toks_dev.ptr)
            })?;
            self.batch_c.fused_spec_round_graphs.insert(key, graph);
        }

        self.h2d_i32_async(self.draft_toks_dev.ptr, cur as i32)?;
        self.h2d_i32_async(self.d_pos_dev.ptr, pos0 as i32)?;
        self.batch_c
            .fused_spec_round_graphs
            .get(&key)
            .unwrap()
            .replay()?;
        self.ctx.sync_compute()?;
        self.batch_c.fused_catchup_rounds += 1;

        let mut d_i32 = [0i32; 8];
        let mut t_i32 = [0i32; 8];
        let d_bytes =
            unsafe { core::slice::from_raw_parts_mut(d_i32.as_mut_ptr().cast::<u8>(), b_ver * 4) };
        let t_bytes =
            unsafe { core::slice::from_raw_parts_mut(t_i32.as_mut_ptr().cast::<u8>(), b_ver * 4) };
        self.draft_toks_dev.copy_to_host_bytes(d_bytes)?;
        self.target_toks_dev.copy_to_host_bytes(t_bytes)?;
        let mut draft_toks = [0u32; 8];
        for i in 0..b_ver {
            draft_toks[i] = d_i32[i] as u32;
        }
        let target_toks = t_i32[..b_ver].iter().map(|&x| x as u32).collect();
        Ok((draft_toks, target_toks))
    }

    /// Flush a deferred 1-row draft catchup (`#1478`) whenever the next round cannot fuse
    /// (Suffix, tier change, stop, cancel, or loop exit) so draft state is always exact.
    pub(super) fn flush_pending_catchup_1478(
        &mut self,
        draft_loops: usize,
        cpos: usize,
        ctier: u8,
        csrc_row: usize,
    ) -> Result<(), String> {
        let row_bytes = DORY2_HIDDEN_1423_SSOT * 4;
        if self.use_cuda_graphs {
            let ckey = (draft_loops, self.kv_mode, csrc_row, ctier);
            if !self.catchup_graphs.contains_key(&ckey) {
                self.ctx.sync_compute()?;
                let g = CapturedGraphExec::capture(&self.ctx, |_stream| {
                    self.run_recurrent_and_output_dev_ex(
                        self.draft_h_in_buf.ptr + (csrc_row * row_bytes) as u64,
                        1,
                        self.d_pos_dev.ptr,
                        0,
                        ctier,
                        true,
                        draft_loops,
                        None,
                        false,
                        false,
                        true,
                    )
                })?;
                self.catchup_graphs.insert(ckey, g);
            }
            self.h2d_i32_async(self.d_pos_dev.ptr, cpos as i32)?;
            self.catchup_graphs.get(&ckey).unwrap().replay()?;
        } else {
            self.run_recurrent_and_output_dev_ex(
                self.draft_h_in_buf.ptr + (csrc_row * row_bytes) as u64,
                1,
                0,
                cpos as i32,
                ctier,
                true,
                draft_loops,
                None,
                false,
                false,
                true,
            )?;
        }
        Ok(())
    }

    pub(super) fn replay_split_rollback_1478(
        &mut self,
        num_loops: usize,
        target_step: usize,
        draft_step: usize,
    ) -> Result<(), String> {
        if self.use_cuda_graphs {
            let rkey = (num_loops, target_step, draft_step);
            if !self.batch_c.split_rollback_graphs.contains_key(&rkey) {
                self.ctx.sync_compute()?;
                let g = CapturedGraphExec::capture(&self.ctx, |_stream| {
                    self.restore_all_active_slots_split_1478(num_loops, target_step, draft_step)
                })?;
                self.batch_c.split_rollback_graphs.insert(rkey, g);
            }
            self.batch_c
                .split_rollback_graphs
                .get(&rkey)
                .unwrap()
                .replay()?;
        } else {
            self.restore_all_active_slots_split_1478(num_loops, target_step, draft_step)?;
        }
        Ok(())
    }

    // ========================================================================
    // Issue `#1484`: Direct Sparse Masked Q8_0 LM Head + 1,024-CTA Argmax
    // ========================================================================

    fn launch_sparse_masked_lmhead_argmax_1484(
        &self,
        out_tok_dev: CUdeviceptr,
        fallback_tok_id: u32,
    ) -> Result<(), String> {
        let Dory2Linear::Q8Split {
            ref w_i8,
            ref w_scale_f16,
            k_in,
            ..
        } = self.lm_head
        else {
            return Err("launch_sparse_masked_lmhead_argmax_1484 requires Q8Split lm_head".into());
        };
        let stream = self.ctx.compute_stream;
        // 1. Final RMSNorm + Q8 quantization of `state_s_buf[0]` -> `(q8_x_i8, q8_x_scale)`
        {
            let mut px = self.state_s_buf.ptr;
            let mut pnw = self.output_norm_w.ptr;
            let mut pg: CUdeviceptr = 0;
            let mut pbt: CUdeviceptr = 0;
            let mut po = self.u_buf.ptr;
            let mut pqi = self.q8_x_i8.ptr;
            let mut pqs = self.q8_x_scale.ptr;
            let mut pb: i32 = 1;
            let mut pd: i32 = DORY2_HIDDEN_1423_SSOT as i32;
            let mut peps = self.rms_eps;
            let mut args: [*mut c_void; 10] = [
                (&mut px as *mut CUdeviceptr).cast(),
                (&mut pnw as *mut CUdeviceptr).cast(),
                (&mut pg as *mut CUdeviceptr).cast(),
                (&mut pbt as *mut CUdeviceptr).cast(),
                (&mut po as *mut CUdeviceptr).cast(),
                (&mut pqi as *mut CUdeviceptr).cast(),
                (&mut pqs as *mut CUdeviceptr).cast(),
                (&mut pb as *mut i32).cast(),
                (&mut pd as *mut i32).cast(),
                (&mut peps as *mut f32).cast(),
            ];
            unsafe {
                self.launch(
                    self.fns.rmsnorm_adaln_q8_f32,
                    (1, 1, 1),
                    (512, 1, 1),
                    &mut args,
                    stream,
                )?;
            }
        }
        // 2. Stage 1: 1,024 CTAs × 8 warps evaluating ONLY allowed rows (exact DP4A 0-ULP!)
        let mask_ptr = self.logits_buf.ptr + DORY2_MASK_ROW1_BYTE_OFFSET_1454_SSOT as u64;
        {
            let mut pw = w_i8.ptr;
            let mut pws = w_scale_f16.ptr;
            let mut pxi = self.q8_x_i8.ptr;
            let mut pxs = self.q8_x_scale.ptr;
            let mut pm = mask_ptr;
            let mut pok = self.argmax_vals.ptr;
            let mut poi = self.argmax_ids.ptr;
            let mut pk = k_in as i32;
            let mut args: [*mut c_void; 8] = [
                (&mut pw as *mut CUdeviceptr).cast(),
                (&mut pws as *mut CUdeviceptr).cast(),
                (&mut pxi as *mut CUdeviceptr).cast(),
                (&mut pxs as *mut CUdeviceptr).cast(),
                (&mut pm as *mut CUdeviceptr).cast(),
                (&mut pok as *mut CUdeviceptr).cast(),
                (&mut poi as *mut CUdeviceptr).cast(),
                (&mut pk as *mut i32).cast(),
            ];
            unsafe {
                self.launch(
                    self.fns.q8_dp4a_masked_lmhead_argmax_stage1_1484,
                    (DORY2_SPARSE_LMHEAD_CTAS_1484_SSOT as u32, 1, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )?;
            }
        }
        // 3. Stage 2: reduce all 1,024 (key, id) pairs -> 4-byte token ID
        {
            let mut pik = self.argmax_vals.ptr;
            let mut pii = self.argmax_ids.ptr;
            let mut pout = out_tok_dev;
            let mut pfb = fallback_tok_id as i32;
            let mut args: [*mut c_void; 4] = [
                (&mut pik as *mut CUdeviceptr).cast(),
                (&mut pii as *mut CUdeviceptr).cast(),
                (&mut pout as *mut CUdeviceptr).cast(),
                (&mut pfb as *mut i32).cast(),
            ];
            unsafe {
                self.launch(
                    self.fns.argmax_masked_stage2_1024_1484,
                    (1, 1, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )?;
            }
        }
        Ok(())
    }

    /// Single-token Solo step (`B = 1`) using `#1484` direct sparse masked Q8 LM head + 1,024-CTA
    /// argmax when `allow.count_allowed() <= 4,096` on `Q8Split`, falling back seamlessly to
    /// `#1454` `forward_token_masked_1454` on dense masks or BF16 weights (`0-ULP`, `+0 B` VRAM).
    pub fn forward_token_sparse_masked_1484(
        &mut self,
        tok: u32,
        allow: &AllowBitset,
    ) -> Result<u32, String> {
        let is_q8 = matches!(self.lm_head, Dory2Linear::Q8Split { .. });
        let allowed_cnt = allow.count_allowed();
        if !self.use_gpu_masked_argmax
            || !dory2_sparse_lmhead_eligible_1484_ir(
                allowed_cnt as u64,
                DORY2_VOCAB_1423_SSOT as u64,
                allow.as_u32_slice().len() as u64,
                is_q8,
                self.batch_c.sparse_lmhead_enabled,
            )
        {
            return self.forward_token_masked_1454(tok, allow);
        }
        if self.pos + 1 >= self.max_ctx {
            return Err("Dory2 context limit reached".into());
        }
        let p = self.pos;
        self.live_kv.on_kv_write_at(p);
        let tier = Self::gqa_tier_for_pos(p);
        let mask_ptr = self.logits_buf.ptr + DORY2_MASK_ROW1_BYTE_OFFSET_1454_SSOT as u64;
        let words = allow.as_u32_slice();
        let mask_bytes =
            unsafe { core::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 4) };
        let stream = self.ctx.compute_stream;
        if self.use_cuda_graphs {
            let key = (self.num_loops, self.kv_mode, tier);
            if !self.batch_c.sparse_masked_solo_graphs.contains_key(&key) {
                self.ctx.sync_compute()?;
                let nl = self.num_loops;
                let graph = CapturedGraphExec::capture(&self.ctx, |_stream| {
                    self.run_input_block_dev(
                        self.tok_ids_dev.ptr,
                        self.h_in_buf.ptr,
                        1,
                        self.d_pos_dev.ptr,
                        0,
                        tier,
                        None,
                    )?;
                    self.run_recurrent_and_output_dev(
                        self.h_in_buf.ptr,
                        1,
                        self.d_pos_dev.ptr,
                        0,
                        tier,
                        false,
                        nl,
                        None,
                        false,
                        false,
                    )?;
                    self.launch_sparse_masked_lmhead_argmax_1484(
                        self.target_toks_dev.ptr,
                        DORY2_TOK_IM_END,
                    )
                })?;
                self.batch_c.sparse_masked_solo_graphs.insert(key, graph);
            }
            self.h2d_i32_async(self.tok_ids_dev.ptr, tok as i32)?;
            self.h2d_i32_async(self.d_pos_dev.ptr, p as i32)?;
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                        mask_ptr,
                        mask_bytes.as_ptr().cast(),
                        mask_bytes.len(),
                        stream,
                    ),
                    "upload allow mask #1484",
                )?;
            }
            self.batch_c
                .sparse_masked_solo_graphs
                .get(&key)
                .unwrap()
                .replay()?;
        } else {
            self.run_input_block(&[tok], self.h_in_buf.ptr, p, tier, None)?;
            self.run_recurrent_and_output_dev(
                self.h_in_buf.ptr,
                1,
                0,
                p as i32,
                tier,
                false,
                self.num_loops,
                None,
                false,
                false,
            )?;
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                        mask_ptr,
                        mask_bytes.as_ptr().cast(),
                        mask_bytes.len(),
                        stream,
                    ),
                    "upload allow mask #1484 eager",
                )?;
            }
            self.launch_sparse_masked_lmhead_argmax_1484(
                self.target_toks_dev.ptr,
                DORY2_TOK_IM_END,
            )?;
        }
        self.ctx.sync_compute()?;
        let mut out_id = [0i32; 1];
        let out_bytes =
            unsafe { core::slice::from_raw_parts_mut(out_id.as_mut_ptr().cast::<u8>(), 4) };
        self.target_toks_dev.copy_to_host_bytes(out_bytes)?;
        self.pos = p + 1;
        // Full vocab logits were NOT materialized — mark `logits_valid = false` fail-closed!
        self.logits_valid = false;
        self.batch_c.sparse_lmhead_steps += 1;
        Ok(out_id[0] as u32)
    }

    // ========================================================================
    // Solo Forward & Fail-Closed Logits Accessors (`#1484` `logits_valid` guard)
    // ========================================================================

    pub(super) fn argmax_logits_rows(&self, rows: usize) -> Result<Vec<u32>, String> {
        self.launch_argmax_2stage(rows, self.target_toks_dev.ptr)?;
        self.ctx.sync_compute()?;
        let mut ids = vec![0i32; rows];
        let id_bytes = unsafe {
            core::slice::from_raw_parts_mut(ids.as_mut_ptr().cast::<u8>(), ids.len() * 4)
        };
        self.target_toks_dev.copy_to_host_bytes(id_bytes)?;
        Ok(ids.into_iter().map(|i| i as u32).collect())
    }

    /// Reads full-vocab row-0 logits from GPU `logits_buf`.
    /// Fail-closed (`#1484`): refuses to return stale logits after sparse LM head / batch verify
    /// steps until the next full-vocab projection restores `self.logits_valid = true`.
    pub fn read_last_logits(&self) -> Result<Vec<f32>, String> {
        if !self.logits_valid {
            return Err(
                "read_last_logits: GPU logits_buf invalidated (sparse LM head / non-materialized step)"
                    .into(),
            );
        }
        self.ctx.sync_compute()?;
        let mut out = vec![0.0_f32; DORY2_VOCAB];
        self.logits_buf.copy_to_host_f32(&mut out)?;
        Ok(out)
    }

    /// Single-token Solo forward step (`B = 1`) at `self.pos` (CUDA Graph accelerated!).
    pub fn forward_token(&mut self, tok: u32) -> Result<u32, String> {
        if !dory2_ctx_pos_in_bounds_1465_ir(self.pos as u64, 2, self.max_ctx as u64) {
            return Err("Dory2 context limit reached".into());
        }
        let p = self.pos;
        self.live_kv.on_kv_write_at(p);
        let tier = Self::gqa_tier_for_pos(p);
        if self.use_cuda_graphs {
            let key = (self.num_loops, self.kv_mode, tier);
            if !self.solo_graphs.contains_key(&key) {
                self.ctx.sync_compute()?;
                let nl = self.num_loops;
                let graph = CapturedGraphExec::capture(&self.ctx, |_stream| {
                    self.run_input_block_dev(
                        self.tok_ids_dev.ptr,
                        self.h_in_buf.ptr,
                        1,
                        self.d_pos_dev.ptr,
                        0,
                        tier,
                        None,
                    )?;
                    self.run_recurrent_and_output_dev(
                        self.h_in_buf.ptr,
                        1,
                        self.d_pos_dev.ptr,
                        0,
                        tier,
                        false,
                        nl,
                        None,
                        false,
                        true,
                    )?;
                    self.launch_argmax_2stage(1, self.target_toks_dev.ptr)
                })?;
                self.solo_graphs.insert(key, graph);
            }
            self.h2d_i32_async(self.tok_ids_dev.ptr, tok as i32)?;
            self.h2d_i32_async(self.d_pos_dev.ptr, p as i32)?;
            self.solo_graphs.get(&key).unwrap().replay()?;
            self.ctx.sync_compute()?;
            let mut out_id = [0i32; 1];
            let bytes =
                unsafe { core::slice::from_raw_parts_mut(out_id.as_mut_ptr().cast::<u8>(), 4) };
            self.target_toks_dev.copy_to_host_bytes(bytes)?;
            self.pos = p + 1;
            self.logits_valid = true;
            return Ok(out_id[0] as u32);
        }

        self.run_input_block(&[tok], self.h_in_buf.ptr, p, tier, None)?;
        self.run_recurrent_and_output_dev(
            self.h_in_buf.ptr,
            1,
            0,
            p as i32,
            tier,
            false,
            self.num_loops,
            None,
            false,
            true,
        )?;
        self.pos = p + 1;
        self.logits_valid = true;
        Ok(self.argmax_logits_rows(1)?[0])
    }

    // ========================================================================
    // Issue `#1480`: Grammar-Proposed Multi-Token Batch (`g = 2..6`) Verify
    // ========================================================================

    /// Roll back ONLY Input-14 (`0..6`) and Target (`6..target_end`) slots to `step` (`#1480`),
    /// leaving unused draft bank slots untouched.
    fn restore_input_and_target_slots_1480(
        &self,
        num_loops: usize,
        step: usize,
    ) -> Result<(), String> {
        for s in 0..6 {
            self.restore_slot_step(s, step)?;
        }
        let target_end = 6 + num_loops * 11 + 6;
        for s in 6..target_end {
            self.restore_slot_step(s, step)?;
        }
        Ok(())
    }

    fn launch_sparse_batch_lmhead_argmax_1508(
        &self,
        b: usize,
        masks_base: CUdeviceptr,
        out_tok_ids_dev: CUdeviceptr,
        fallback_tok_id: u32,
    ) -> Result<(), String> {
        let Dory2Linear::Q8Split {
            ref w_i8,
            ref w_scale_f16,
            k_in,
            ..
        } = self.lm_head
        else {
            return Err("launch_sparse_batch_lmhead_argmax_1508 requires Q8Split lm_head".into());
        };
        let stream = self.ctx.compute_stream;
        // 1. Final RMSNorm + Q8 activation quantization for all `b` rows (`state_s_buf[0..b]`).
        {
            let mut px = self.state_s_buf.ptr;
            let mut pnw = self.output_norm_w.ptr;
            let mut pg: CUdeviceptr = 0;
            let mut pbt: CUdeviceptr = 0;
            let mut po = self.u_buf.ptr;
            let mut pqi = self.q8_x_i8.ptr;
            let mut pqs = self.q8_x_scale.ptr;
            let mut pb = b as i32;
            let mut pd = DORY2_HIDDEN_1423_SSOT as i32;
            let mut peps = self.rms_eps;
            let mut args: [*mut c_void; 10] = [
                (&mut px as *mut CUdeviceptr).cast(),
                (&mut pnw as *mut CUdeviceptr).cast(),
                (&mut pg as *mut CUdeviceptr).cast(),
                (&mut pbt as *mut CUdeviceptr).cast(),
                (&mut po as *mut CUdeviceptr).cast(),
                (&mut pqi as *mut CUdeviceptr).cast(),
                (&mut pqs as *mut CUdeviceptr).cast(),
                (&mut pb as *mut i32).cast(),
                (&mut pd as *mut i32).cast(),
                (&mut peps as *mut f32).cast(),
            ];
            unsafe {
                self.launch(
                    self.fns.rmsnorm_adaln_q8_f32,
                    (b as u32, 1, 1),
                    (512, 1, 1),
                    &mut args,
                    stream,
                )?;
            }
        }
        // 2. Stage 1: Fused 1,024-CTA union-masked batched Q8_0 DP4A LM head + per-CTA argmax!
        //    Partial `(keys, ids)` (`<= 7 * 1024 * 4 = 28 KiB` each) reuse `logits_buf[0..64 KiB)`,
        //    strictly disjoint from Row-7 masks at offset `3,670,016 B` (`+0 B` VRAM).
        let stage1_keys = self.logits_buf.ptr;
        let stage1_ids = self.logits_buf.ptr + (DORY2_SPARSE_LMHEAD_CTAS_1484_SSOT * 8 * 4) as u64;
        {
            let mut pw = w_i8.ptr;
            let mut pws = w_scale_f16.ptr;
            let mut pxi = self.q8_x_i8.ptr;
            let mut pxs = self.q8_x_scale.ptr;
            let mut pm = masks_base;
            let mut pok = stage1_keys;
            let mut poi = stage1_ids;
            let mut pb = b as i32;
            let mut pk = k_in as i32;
            let mut pmw = DORY2_ALLOW_MASK_WORDS_1454_SSOT as i32;
            let mut args: [*mut c_void; 10] = [
                (&mut pw as *mut CUdeviceptr).cast(),
                (&mut pws as *mut CUdeviceptr).cast(),
                (&mut pxi as *mut CUdeviceptr).cast(),
                (&mut pxs as *mut CUdeviceptr).cast(),
                (&mut pm as *mut CUdeviceptr).cast(),
                (&mut pok as *mut CUdeviceptr).cast(),
                (&mut poi as *mut CUdeviceptr).cast(),
                (&mut pb as *mut i32).cast(),
                (&mut pk as *mut i32).cast(),
                (&mut pmw as *mut i32).cast(),
            ];
            unsafe {
                self.launch(
                    self.fns.q8_dp4a_masked_batch_lmhead_argmax_stage1_1508,
                    (DORY2_SPARSE_LMHEAD_CTAS_1484_SSOT as u32, 1, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )?;
            }
        }
        // 3. Stage 2: Reduce 1,024 partial `(key, id)` pairs per row `b` -> `out_tok_ids_dev[0..b]`
        {
            let mut pik = stage1_keys;
            let mut pii = stage1_ids;
            let mut pout = out_tok_ids_dev;
            let mut pfb = fallback_tok_id as i32;
            let mut args: [*mut c_void; 4] = [
                (&mut pik as *mut CUdeviceptr).cast(),
                (&mut pii as *mut CUdeviceptr).cast(),
                (&mut pout as *mut CUdeviceptr).cast(),
                (&mut pfb as *mut i32).cast(),
            ];
            unsafe {
                self.launch(
                    self.fns.argmax_masked_batch_stage2_1024_1508,
                    (b as u32, 1, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )?;
            }
        }
        Ok(())
    }

    fn launch_masked_argmax_batch_1480(
        &self,
        b: usize,
        out_tok_ids_dev: CUdeviceptr,
        fallback_tok_id: u32,
    ) -> Result<(), String> {
        let stream = self.ctx.compute_stream;
        let masks_ptr = self.logits_buf.ptr + DORY2_GRAMMAR_BATCH_MASK_ROW7_OFFSET_1480_SSOT as u64;
        {
            let mut pl = self.logits_buf.ptr;
            let mut pm = masks_ptr;
            let mut pok = self.argmax_vals.ptr;
            let mut poi = self.argmax_ids.ptr;
            let mut pv = DORY2_VOCAB_1423_SSOT as i32;
            let mut pmw = DORY2_ALLOW_MASK_WORDS_1454_SSOT as i32;
            let mut args: [*mut c_void; 6] = [
                (&mut pl as *mut CUdeviceptr).cast(),
                (&mut pm as *mut CUdeviceptr).cast(),
                (&mut pok as *mut CUdeviceptr).cast(),
                (&mut poi as *mut CUdeviceptr).cast(),
                (&mut pv as *mut i32).cast(),
                (&mut pmw as *mut i32).cast(),
            ];
            unsafe {
                self.launch(
                    self.fns.argmax_masked_batch_stage1_1480,
                    (DORY2_ARGMAX_STAGE1_BLOCKS_1454_SSOT as u32, b as u32, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )?;
            }
        }
        {
            let mut pik = self.argmax_vals.ptr;
            let mut pii = self.argmax_ids.ptr;
            let mut pout = out_tok_ids_dev;
            let mut pfb = fallback_tok_id as i32;
            let mut args: [*mut c_void; 4] = [
                (&mut pik as *mut CUdeviceptr).cast(),
                (&mut pii as *mut CUdeviceptr).cast(),
                (&mut pout as *mut CUdeviceptr).cast(),
                (&mut pfb as *mut i32).cast(),
            ];
            unsafe {
                self.launch(
                    self.fns.argmax_masked_batch_stage2_1480,
                    (b as u32, 1, 1),
                    (128, 1, 1),
                    &mut args,
                    stream,
                )?;
            }
        }
        Ok(())
    }

    /// Propose up to `2..=6` grammar-guided draft tokens from a clone of `cg` (never mutating `cg`!),
    /// building per-row `AllowBitset`s for `[row0..row_g]` (`B = g + 1 <= 7`) (`#1480`).
    pub fn propose_grammar_draft_window_1480(
        cg: &CompiledGrammar,
        max_drafts: usize,
        suppress_tool_call_tok: bool,
    ) -> (Vec<u32>, Vec<AllowBitset>) {
        let cap = max_drafts.min(DORY2_GRAMMAR_BATCH_MAX_DRAFT_1480_SSOT);
        if cap < 2 {
            return (Vec::new(), Vec::new());
        }
        // Step 1: obtain proposed token IDs on an isolated lightweight clone
        let mut prop_clone = cg.clone_state_snapshot();
        let raw_cands = prop_clone.forced_continuation();
        if raw_cands.len() < 2 {
            return (Vec::new(), Vec::new());
        }
        let mut drafts = Vec::with_capacity(cap);
        let mut masks = Vec::with_capacity(cap + 1);
        // Step 2: replay on a fresh clone, capturing the AllowBitset BEFORE each candidate + bonus!
        let mut replay_clone = cg.clone_state_snapshot();
        for &cand in raw_cands.iter().take(cap) {
            if suppress_tool_call_tok && cand == DORY2_TOK_TOOL_CALL {
                break;
            }
            let mut bs = replay_clone.allow_bitset().clone();
            if suppress_tool_call_tok {
                bs.disallow(DORY2_TOK_TOOL_CALL as usize);
            }
            if !bs.is_allowed(cand as usize) {
                break;
            }
            if !replay_clone.advance_token(cand) {
                break;
            }
            masks.push(bs);
            drafts.push(cand);
        }
        if drafts.len() < 2 {
            return (Vec::new(), Vec::new());
        }
        let mut bonus_bs = replay_clone.allow_bitset().clone();
        if suppress_tool_call_tok {
            bonus_bs.disallow(DORY2_TOK_TOOL_CALL as usize);
        }
        masks.push(bonus_bs);
        (drafts, masks)
    }

    /// Verify a grammar-proposed batch `[cur, d1, ..., dg]` (`g ∈ 2..=6`, `B = g + 1 <= 7`) in
    /// ONE Target pass with per-row GPU masked argmax (`#1480`, `+0 B` VRAM, `0-ULP` vs Solo!).
    ///
    /// Returns `Ok(emitted_next_tokens)` containing `accepted + 1` verified tokens (`1..=g+1`):
    /// `target_toks[0..=accepted]` where `target_toks[i] == drafts[i]` for `0 <= i < accepted`.
    /// On mismatch (`accepted < g`), rolls back Input-14 & Target GDP/Conv slots to history row
    /// `accepted` and advances `self.pos` by `accepted + 1`.
    pub fn verify_grammar_batch_1480(
        &mut self,
        cur: u32,
        drafts: &[u32],
        row_masks: &[AllowBitset],
        rem: usize,
    ) -> Result<Option<Vec<u32>>, String> {
        let g = drafts.len();
        let b = g + 1;
        if row_masks.len() != b {
            return Ok(None);
        }
        let pos0 = self.pos;
        let tier0 = Self::gqa_tier_for_pos(pos0);
        let tier_end = Self::gqa_tier_for_pos(pos0 + g);
        let is_q8 = matches!(self.lm_head, Dory2Linear::Q8Split { .. });
        if !self.use_gpu_masked_argmax
            || !dory2_grammar_batch_eligible_1480_ir(
                g as u64,
                rem as u64,
                pos0 as u64,
                self.max_ctx as u64,
                tier0 as u64,
                tier_end as u64,
                is_q8,
                self.batch_c.grammar_batch_enabled,
            )
        {
            return Ok(None);
        }
        self.live_kv.on_kv_write_at(pos0);
        self.live_kv.on_verify_hist_write(0, g);
        self.logits_valid = false;

        // Upload `B` input tokens `[cur, d1..dg]` and `B × 16 KiB` masks to Row 7 of `logits_buf`
        let mut in_toks_i32 = [0i32; 7];
        in_toks_i32[0] = cur as i32;
        for (i, &d) in drafts.iter().enumerate() {
            in_toks_i32[i + 1] = d as i32;
        }
        let tok_bytes =
            unsafe { core::slice::from_raw_parts(in_toks_i32.as_ptr().cast::<u8>(), b * 4) };
        let stream = self.ctx.compute_stream;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    self.draft_toks_dev.ptr,
                    tok_bytes.as_ptr().cast(),
                    tok_bytes.len(),
                    stream,
                ),
                "dory2_1480 upload batch tokens",
            )?;
        }
        let masks_base =
            self.logits_buf.ptr + DORY2_GRAMMAR_BATCH_MASK_ROW7_OFFSET_1480_SSOT as u64;
        for (row, bs) in row_masks.iter().enumerate() {
            let words = bs.as_u32_slice();
            if words.len() != DORY2_ALLOW_MASK_WORDS_1454_SSOT {
                return Err("dory2_1480: invalid AllowBitset word count".into());
            }
            let mb = unsafe {
                core::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 4)
            };
            let dst = masks_base + (row * DORY2_GRAMMAR_BATCH_MASK_STRIDE_1480_SSOT) as u64;
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(dst, mb.as_ptr().cast(), mb.len(), stream),
                    "dory2_1480 upload row mask",
                )?;
            }
        }

        let use_sparse_batch_1508 = dory2_sparse_batch_lmhead_eligible_1508_ir(
            b as u64,
            is_q8,
            self.batch_c.sparse_batch_lmhead_enabled_1508,
        );
        if self.use_cuda_graphs {
            let key = (
                self.num_loops,
                self.kv_mode,
                g,
                tier0,
                use_sparse_batch_1508,
            );
            if !self.batch_c.grammar_batch_verify_graphs.contains_key(&key) {
                self.ctx.sync_compute()?;
                let nl = self.num_loops;
                let graph = CapturedGraphExec::capture(&self.ctx, |_stream| {
                    self.run_input_block_dev(
                        self.draft_toks_dev.ptr,
                        self.draft_h_in_buf.ptr,
                        b,
                        self.d_pos_dev.ptr,
                        0,
                        tier0,
                        Some((0, g)),
                    )?;
                    self.run_recurrent_and_output_dev(
                        self.draft_h_in_buf.ptr,
                        b,
                        self.d_pos_dev.ptr,
                        0,
                        tier0,
                        false,
                        nl,
                        Some((0, g)),
                        !use_sparse_batch_1508,
                        false,
                    )?;
                    if use_sparse_batch_1508 {
                        self.launch_sparse_batch_lmhead_argmax_1508(
                            b,
                            masks_base,
                            self.target_toks_dev.ptr,
                            DORY2_TOK_IM_END,
                        )
                    } else {
                        self.launch_masked_argmax_batch_1480(
                            b,
                            self.target_toks_dev.ptr,
                            DORY2_TOK_IM_END,
                        )
                    }
                })?;
                self.batch_c.grammar_batch_verify_graphs.insert(key, graph);
            }
            self.h2d_i32_async(self.d_pos_dev.ptr, pos0 as i32)?;
            self.batch_c
                .grammar_batch_verify_graphs
                .get(&key)
                .unwrap()
                .replay()?;
        } else {
            let mut in_toks_u32 = Vec::with_capacity(b);
            in_toks_u32.push(cur);
            in_toks_u32.extend_from_slice(drafts);
            self.run_input_block(
                &in_toks_u32,
                self.draft_h_in_buf.ptr,
                pos0,
                tier0,
                Some((0, g)),
            )?;
            self.run_recurrent_and_output_dev(
                self.draft_h_in_buf.ptr,
                b,
                0,
                pos0 as i32,
                tier0,
                false,
                self.num_loops,
                Some((0, g)),
                !use_sparse_batch_1508,
                false,
            )?;
            if use_sparse_batch_1508 {
                self.launch_sparse_batch_lmhead_argmax_1508(
                    b,
                    masks_base,
                    self.target_toks_dev.ptr,
                    DORY2_TOK_IM_END,
                )?;
            } else {
                self.launch_masked_argmax_batch_1480(
                    b,
                    self.target_toks_dev.ptr,
                    DORY2_TOK_IM_END,
                )?;
            }
        }
        self.ctx.sync_compute()?;

        let mut t_i32 = [0i32; 7];
        let t_bytes =
            unsafe { core::slice::from_raw_parts_mut(t_i32.as_mut_ptr().cast::<u8>(), b * 4) };
        self.target_toks_dev.copy_to_host_bytes(t_bytes)?;

        let mut accepted = 0usize;
        while accepted < g && (t_i32[accepted] as u32) == drafts[accepted] {
            accepted += 1;
        }
        let emit_count = accepted + 1; // guaranteed <= rem by Lean guard!
        if accepted < g {
            // Roll back Input-14 & Target slots to history row `accepted` (state after `cur + drafts[0..accepted]`)
            if self.use_cuda_graphs {
                let rkey = (self.num_loops, accepted);
                if !self.batch_c.target_only_rollback_graphs.contains_key(&rkey) {
                    self.ctx.sync_compute()?;
                    let nl = self.num_loops;
                    let g_rb = CapturedGraphExec::capture(&self.ctx, |_stream| {
                        self.restore_input_and_target_slots_1480(nl, accepted)
                    })?;
                    self.batch_c.target_only_rollback_graphs.insert(rkey, g_rb);
                }
                self.batch_c
                    .target_only_rollback_graphs
                    .get(&rkey)
                    .unwrap()
                    .replay()?;
            } else {
                self.restore_input_and_target_slots_1480(self.num_loops, accepted)?;
            }
            self.ctx.sync_compute()?;
        }
        self.pos = pos0 + emit_count;
        if use_sparse_batch_1508 {
            self.logits_valid = false;
        }
        self.batch_c.grammar_batch_rounds += 1;
        self.batch_c.grammar_batch_accepted += accepted as u64;
        let emitted: Vec<u32> = t_i32[..emit_count].iter().map(|&x| x as u32).collect();
        Ok(Some(emitted))
    }

    fn launch_named_single_batch_lmhead_1514(
        &self,
        b: usize,
        out_tok_ids_dev: CUdeviceptr,
        fallback_tok_id: u32,
    ) -> Result<(), String> {
        let (w_i8, w_scale_f16, k_in) = match &self.lm_head {
            Dory2Linear::Q8Split {
                w_i8,
                w_scale_f16,
                k_in,
                ..
            } => (w_i8, w_scale_f16, *k_in),
            _ => return Err("launch_named_single_batch_lmhead_1514 requires Q8Split".to_string()),
        };
        let stream = self.ctx.compute_stream;
        // 1. Final RMSNorm + Q8 activation quantization for all `b` rows (`state_s_buf[0..b]`).
        {
            let mut px = self.state_s_buf.ptr;
            let mut pnw = self.output_norm_w.ptr;
            let mut pg: CUdeviceptr = 0;
            let mut pbt: CUdeviceptr = 0;
            let mut po = self.u_buf.ptr;
            let mut pqi = self.q8_x_i8.ptr;
            let mut pqs = self.q8_x_scale.ptr;
            let mut pb = b as i32;
            let mut pd = DORY2_HIDDEN_1423_SSOT as i32;
            let mut peps = self.rms_eps;
            let mut args: [*mut c_void; 10] = [
                (&mut px as *mut CUdeviceptr).cast(),
                (&mut pnw as *mut CUdeviceptr).cast(),
                (&mut pg as *mut CUdeviceptr).cast(),
                (&mut pbt as *mut CUdeviceptr).cast(),
                (&mut po as *mut CUdeviceptr).cast(),
                (&mut pqi as *mut CUdeviceptr).cast(),
                (&mut pqs as *mut CUdeviceptr).cast(),
                (&mut pb as *mut i32).cast(),
                (&mut pd as *mut i32).cast(),
                (&mut peps as *mut f32).cast(),
            ];
            unsafe {
                self.launch(
                    self.fns.rmsnorm_adaln_q8_f32,
                    (b as u32, 1, 1),
                    (512, 1, 1),
                    &mut args,
                    stream,
                )?;
            }
        }
        // 2. Single-row Q8_0 DP4A verifier (`B` warps total): row `j` reads `draft_toks_dev[j + 1]`.
        {
            let mut pw = w_i8.ptr;
            let mut pws = w_scale_f16.ptr;
            let mut pxi = self.q8_x_i8.ptr;
            let mut pxs = self.q8_x_scale.ptr;
            let mut pdr = self.draft_toks_dev.ptr;
            let mut pout = out_tok_ids_dev;
            let mut pk = k_in as i32;
            let mut pv = DORY2_VOCAB_1423_SSOT as i32;
            let mut pfb = fallback_tok_id as i32;
            let mut args: [*mut c_void; 9] = [
                (&mut pw as *mut CUdeviceptr).cast(),
                (&mut pws as *mut CUdeviceptr).cast(),
                (&mut pxi as *mut CUdeviceptr).cast(),
                (&mut pxs as *mut CUdeviceptr).cast(),
                (&mut pdr as *mut CUdeviceptr).cast(),
                (&mut pout as *mut CUdeviceptr).cast(),
                (&mut pk as *mut i32).cast(),
                (&mut pv as *mut i32).cast(),
                (&mut pfb as *mut i32).cast(),
            ];
            unsafe {
                self.launch(
                    self.fns.q8_dp4a_named_single_batch_1514,
                    (b as u32, 1, 1),
                    (32, 1, 1),
                    &mut args,
                    stream,
                )?;
            }
        }
        Ok(())
    }

    /// Issue `#1514`: NamedFunction forced-prefix batch verification (`3 <= B <= 7`, `+0 B` VRAM).
    /// Shares the existing 8-slot `draft_toks_dev` as `[cur, f_1, ..., f_B]`, feeding `[0..B)` into
    /// Input-14 + Target (`K=4`) and projecting ONLY row `j`'s unique allowed ID `f_{j+1}` via
    /// 1 warp/row Q8 DP4A (Arm C, mode 2) or delegating to `#1480` (Arm B, mode 1).
    #[allow(clippy::too_many_arguments)]
    pub fn verify_named_tool_batch_1514(
        &mut self,
        cur: u32,
        step_mode: u64,
        forced_slice: &[usize],
        rem_out: usize,
        spec_enabled: bool,
        suppress_tool_call_tok: bool,
        forbid_think_ids: &[usize],
        think_end_id: Option<usize>,
    ) -> Result<Option<Vec<u32>>, String> {
        let mode = self.batch_c.named_tool_batch_mode_1514;
        if mode == 0 {
            return Ok(None);
        }
        let b =
            dory2_named_tool_batch_len_1514_ir(forced_slice.len() as u64, rem_out as u64) as usize;
        if b < 3 || b > forced_slice.len() || b > rem_out {
            return Ok(None);
        }
        let g = b - 1;
        let all_ids_valid = forced_slice[..b].iter().all(|&id| {
            id < DORY2_VOCAB
                && !dory2_tok_is_stop_1465_ir(id as u64)
                && !forbid_think_ids.contains(&id)
                && think_end_id != Some(id)
                && (!suppress_tool_call_tok || id != DORY2_TOK_TOOL_CALL as usize)
        });
        let pos0 = self.pos;
        let tier0 = Self::gqa_tier_for_pos(pos0);
        let tier_end = Self::gqa_tier_for_pos(pos0 + g);
        let is_q8 = matches!(self.lm_head, Dory2Linear::Q8Split { .. });
        if !self.use_gpu_masked_argmax
            || !dory2_named_tool_batch_eligible_1514_ir(
                true,
                step_mode,
                b as u64,
                self.num_loops as u64,
                spec_enabled,
                all_ids_valid,
                is_q8,
                pos0 as u64,
                self.max_ctx as u64,
                tier0 as u64,
                tier_end as u64,
            )
            || !dory2_grammar_batch_eligible_1480_ir(
                g as u64,
                rem_out as u64,
                pos0 as u64,
                self.max_ctx as u64,
                tier0 as u64,
                tier_end as u64,
                is_q8,
                self.batch_c.grammar_batch_enabled,
            )
        {
            return Ok(None);
        }

        // Arm B comparison path (`mode == 1`): delegate to existing `#1480` with B single-ID masks.
        if mode == 1 {
            let drafts: Vec<u32> = forced_slice[..g].iter().map(|&id| id as u32).collect();
            let mut masks = Vec::with_capacity(b);
            for &id in &forced_slice[..b] {
                let mut bs = AllowBitset::new_empty(DORY2_VOCAB);
                bs.allow(id);
                masks.push(bs);
            }
            let res = self.verify_grammar_batch_1480(cur, &drafts, &masks, rem_out)?;
            if let Some(ref em) = res {
                self.batch_c.named_tool_batch_rounds_1514 += 1;
                self.batch_c.named_tool_batch_tokens_1514 += em.len() as u64;
            }
            return Ok(res);
        }

        // Arm C (`mode == 2`): Share existing 8-slot `draft_toks_dev` as `[cur, f_1, ..., f_B]`
        // (`<= 32 B` H2D, `0 B` mask H2D) and evaluate ONLY 1 Q8 row per position!
        self.live_kv.on_kv_write_at(pos0);
        self.live_kv.on_verify_hist_write(0, g);
        self.logits_valid = false;

        let mut shifted_i32 = [0i32; 8];
        shifted_i32[0] = cur as i32;
        for j in 0..b {
            shifted_i32[j + 1] = forced_slice[j] as i32;
        }
        let s_bytes =
            unsafe { core::slice::from_raw_parts(shifted_i32.as_ptr().cast::<u8>(), (b + 1) * 4) };
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    self.draft_toks_dev.ptr,
                    s_bytes.as_ptr().cast(),
                    s_bytes.len(),
                    self.ctx.compute_stream,
                ),
                "h2d named tool shifted draft_toks_1514",
            )?;
        }

        if self.use_cuda_graphs {
            let key = (self.num_loops, self.kv_mode, b, tier0);
            if !self.batch_c.named_tool_batch_graphs_1514.contains_key(&key) {
                self.ctx.sync_compute()?;
                let nl = self.num_loops;
                let graph = CapturedGraphExec::capture(&self.ctx, |_stream| {
                    self.run_input_block_dev(
                        self.draft_toks_dev.ptr,
                        self.draft_h_in_buf.ptr,
                        b,
                        self.d_pos_dev.ptr,
                        0,
                        tier0,
                        Some((0, g)),
                    )?;
                    self.run_recurrent_and_output_dev(
                        self.draft_h_in_buf.ptr,
                        b,
                        self.d_pos_dev.ptr,
                        0,
                        tier0,
                        false,
                        nl,
                        Some((0, g)),
                        false,
                        false,
                    )?;
                    self.launch_named_single_batch_lmhead_1514(
                        b,
                        self.target_toks_dev.ptr,
                        DORY2_TOK_IM_END,
                    )
                })?;
                self.batch_c.named_tool_batch_graphs_1514.insert(key, graph);
            }
            self.h2d_i32_async(self.d_pos_dev.ptr, pos0 as i32)?;
            self.batch_c
                .named_tool_batch_graphs_1514
                .get(&key)
                .unwrap()
                .replay()?;
        } else {
            self.run_input_block_dev(
                self.draft_toks_dev.ptr,
                self.draft_h_in_buf.ptr,
                b,
                0,
                pos0 as i32,
                tier0,
                Some((0, g)),
            )?;
            self.run_recurrent_and_output_dev(
                self.draft_h_in_buf.ptr,
                b,
                0,
                pos0 as i32,
                tier0,
                false,
                self.num_loops,
                Some((0, g)),
                false,
                false,
            )?;
            self.launch_named_single_batch_lmhead_1514(
                b,
                self.target_toks_dev.ptr,
                DORY2_TOK_IM_END,
            )?;
        }
        self.ctx.sync_compute()?;

        let mut t_i32 = [0i32; 7];
        let t_bytes =
            unsafe { core::slice::from_raw_parts_mut(t_i32.as_mut_ptr().cast::<u8>(), b * 4) };
        self.target_toks_dev.copy_to_host_bytes(t_bytes)?;

        let mut accepted = 0usize;
        while accepted < g && (t_i32[accepted] as u32) == (forced_slice[accepted] as u32) {
            accepted += 1;
        }
        let emit_count = accepted + 1;
        if accepted < g {
            if self.use_cuda_graphs {
                let rkey = (self.num_loops, accepted);
                if !self.batch_c.target_only_rollback_graphs.contains_key(&rkey) {
                    self.ctx.sync_compute()?;
                    let nl = self.num_loops;
                    let g_rb = CapturedGraphExec::capture(&self.ctx, |_stream| {
                        self.restore_input_and_target_slots_1480(nl, accepted)
                    })?;
                    self.batch_c.target_only_rollback_graphs.insert(rkey, g_rb);
                }
                self.batch_c
                    .target_only_rollback_graphs
                    .get(&rkey)
                    .unwrap()
                    .replay()?;
            } else {
                self.restore_input_and_target_slots_1480(self.num_loops, accepted)?;
            }
            self.ctx.sync_compute()?;
        }
        self.pos = pos0 + emit_count;
        self.logits_valid = false;
        self.batch_c.named_tool_batch_rounds_1514 += 1;
        self.batch_c.named_tool_batch_tokens_1514 += emit_count as u64;
        let emitted: Vec<u32> = t_i32[..emit_count].iter().map(|&x| x as u32).collect();
        Ok(Some(emitted))
    }
}
