//! Dory2.0-4B Batch C Deep Blackwell GPU Optimizations (`#1478`, `#1480`, `#1484`).
//!
//! All state, CUDA Graph caches, and methods live here so `dory2_gpu/mod.rs` remains
//! strictly within the 150 KiB modularity ceiling (`+0 B` extra resident GPU VRAM):
//! 1. **Issue `#1478`**: Full-accept `B=2` fused draft catchup + next step-0 draft
//!    (`38` draft layers read once instead of twice; split rollback `emit_count` vs `emit_count-1`).
//! 2. **Issue `#1484`**: Direct sparse Q8_0 DP4A LM head + 1,024-CTA even/odd bitmask argmax
//!    (skips forbidden vocab weights; reuses pre-allocated `1,024`-element `argmax_vals`/`argmax_ids`).
//! 3. **Issue `#1480`**: Grammar-proposed multi-token batch (`g = 2..6`, `B <= 7`) + per-row
//!    masked Target verify (reuses unused Row `7` of `logits_buf` for `<= 7 × 16 KiB` masks).

use core::ffi::c_void;
use std::collections::HashMap;

use crate::cuda_ffi::{check_cu, CUdeviceptr, CapturedGraphExec};
use crate::generated_low_ir::{
    dory2_ctx_pos_in_bounds_1465_ir, dory2_grammar_batch_eligible_1480_ir,
    dory2_sparse_lmhead_eligible_1484_ir,
};
use crate::generated_spec::{
    DORY2_ALLOW_MASK_WORDS_1454_SSOT, DORY2_ARGMAX_STAGE1_BLOCKS_1454_SSOT,
    DORY2_GRAMMAR_BATCH_MASK_ROW7_OFFSET_1480_SSOT, DORY2_GRAMMAR_BATCH_MASK_STRIDE_1480_SSOT,
    DORY2_GRAMMAR_BATCH_MAX_DRAFT_1480_SSOT, DORY2_HIDDEN_1423_SSOT,
    DORY2_MASK_ROW1_BYTE_OFFSET_1454_SSOT, DORY2_SPARSE_LMHEAD_CTAS_1484_SSOT,
    DORY2_TOTAL_GDP_SLOTS_1423_SSOT, DORY2_VOCAB_1423_SSOT,
};
use crate::grammar::{AllowBitset, CompiledGrammar};

use super::{
    Dory2GpuEngine, Dory2KvMode, Dory2Linear, DORY2_TOK_IM_END, DORY2_TOK_TOOL_CALL, DORY2_VOCAB,
};

/// Graph caches & feature toggles for Batch C (`#1478`, `#1480`, `#1484`).
pub(super) struct Dory2BatchCState {
    pub(super) fused_catchup_enabled: bool,
    pub(super) sparse_lmhead_enabled: bool,
    pub(super) grammar_batch_enabled: bool,
    pub(super) fused_catchup_rounds: u64,
    pub(super) sparse_lmhead_steps: u64,
    pub(super) grammar_batch_rounds: u64,
    pub(super) grammar_batch_accepted: u64,
    pub(super) fused_spec_round_graphs:
        HashMap<(usize, usize, Dory2KvMode, usize, u8, usize), CapturedGraphExec>,
    pub(super) split_rollback_graphs: HashMap<(usize, usize, usize), CapturedGraphExec>,
    pub(super) sparse_masked_solo_graphs: HashMap<(usize, Dory2KvMode, u8), CapturedGraphExec>,
    pub(super) grammar_batch_verify_graphs:
        HashMap<(usize, Dory2KvMode, usize, u8), CapturedGraphExec>,
    pub(super) target_only_rollback_graphs: HashMap<(usize, usize), CapturedGraphExec>,
}

impl Dory2BatchCState {
    pub(super) fn new() -> Self {
        Self {
            fused_catchup_enabled: true,
            sparse_lmhead_enabled: true,
            grammar_batch_enabled: true,
            fused_catchup_rounds: 0,
            sparse_lmhead_steps: 0,
            grammar_batch_rounds: 0,
            grammar_batch_accepted: 0,
            fused_spec_round_graphs: HashMap::new(),
            split_rollback_graphs: HashMap::new(),
            sparse_masked_solo_graphs: HashMap::new(),
            grammar_batch_verify_graphs: HashMap::new(),
            target_only_rollback_graphs: HashMap::new(),
        }
    }
}

/// Telemetry counters for Batch C (`#1478`, `#1480`, `#1484`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Dory2BatchCStats {
    pub fused_catchup_rounds: u64,
    pub sparse_lmhead_steps: u64,
    pub grammar_batch_rounds: u64,
    pub grammar_batch_accepted: u64,
}

impl Dory2GpuEngine {
    pub fn set_fused_catchup_enabled_1478(&mut self, enabled: bool) {
        self.batch_c.fused_catchup_enabled = enabled;
    }

    pub fn set_sparse_lmhead_enabled_1484(&mut self, enabled: bool) {
        self.batch_c.sparse_lmhead_enabled = enabled;
    }

    pub fn set_grammar_batch_enabled_1480(&mut self, enabled: bool) {
        self.batch_c.grammar_batch_enabled = enabled;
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
                    self.run_recurrent_and_output_dev(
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
                    )
                })?;
                self.catchup_graphs.insert(ckey, g);
            }
            self.h2d_i32_async(self.d_pos_dev.ptr, cpos as i32)?;
            self.catchup_graphs.get(&ckey).unwrap().replay()?;
        } else {
            self.run_recurrent_and_output_dev(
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

        if self.use_cuda_graphs {
            let key = (self.num_loops, self.kv_mode, g, tier0);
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
                        true,
                        false,
                    )?;
                    self.launch_masked_argmax_batch_1480(
                        b,
                        self.target_toks_dev.ptr,
                        DORY2_TOK_IM_END,
                    )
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
                true,
                false,
            )?;
            self.launch_masked_argmax_batch_1480(b, self.target_toks_dev.ptr, DORY2_TOK_IM_END)?;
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
        self.batch_c.grammar_batch_rounds += 1;
        self.batch_c.grammar_batch_accepted += accepted as u64;
        let emitted: Vec<u32> = t_i32[..emit_count].iter().map(|&x| x as u32).collect();
        Ok(Some(emitted))
    }
}

#[cfg(test)]
mod tests {
    use crate::generated_low_ir::{
        dory2_fused_catchup_eligible_1478_ir, dory2_fused_draft_rollback_row_1478_ir,
        dory2_grammar_batch_eligible_1480_ir, dory2_hist_write_preserves_row7_1479_ir,
        dory2_sparse_lmhead_eligible_1484_ir,
    };
    use crate::generated_spec::{
        DORY2_ALLOW_MASK_WORDS_1454_SSOT, DORY2_GRAMMAR_BATCH_MASK_ROW7_OFFSET_1480_SSOT,
        DORY2_GRAMMAR_BATCH_MASK_STRIDE_1480_SSOT, DORY2_SPARSE_LMHEAD_MAX_ALLOWED_1484_SSOT,
        DORY2_VOCAB_1423_SSOT,
    };

    /// Real Red->Green Gate 5 test for Batch C (`#1478`, `#1480`, `#1484`):
    /// - `#1478`: fused catchup eligibility, split rollback offset (`emit_count` vs `emit_count-1`),
    ///   and `#1479` Row-7 preservation across all fused draft steps.
    /// - `#1484`: 1,024-CTA × 8-warp even/odd bitmask partition bijection over all 131,072 vocab IDs.
    /// - `#1480`: Row-7 mask disjointness from `B <= 7` logit rows and eligibility boundaries.
    #[test]
    fn red_green_1478_1480_1484_batch_c_ssot_invariants() {
        // 1. `#1478` fused catchup & split rollback
        assert!(dory2_fused_catchup_eligible_1478_ir(
            true, true, false, 4, 1, 1, 105, 104, 10
        ));
        assert!(!dory2_fused_catchup_eligible_1478_ir(
            true, true, true, 4, 1, 1, 105, 104, 10
        )); // Suffix excluded
        assert!(!dory2_fused_catchup_eligible_1478_ir(
            true, true, false, 4, 0, 1, 513, 512, 10
        )); // Tier boundary excluded
        for e in 1u64..=4 {
            assert_eq!(dory2_fused_draft_rollback_row_1478_ir(e, true), e);
            assert_eq!(dory2_fused_draft_rollback_row_1478_ir(e, false), e - 1);
        }
        for step in 0u64..4 {
            let base = if step == 0 { 0 } else { step + 1 };
            let rows = if step == 0 { 2 } else { 1 };
            assert!(dory2_hist_write_preserves_row7_1479_ir(base, rows, true));
        }

        // 2. `#1484` 1,024-CTA × 8-warp even/odd partition exact bijection over all 131,072 vocab IDs!
        let mut seen = vec![false; DORY2_VOCAB_1423_SSOT];
        let mut count = 0usize;
        for cta in 0usize..1024 {
            for warp in 0usize..8 {
                let word_idx = cta + ((warp >> 1) << 10);
                let mut m = 0x5555_5555u32 << (warp & 1);
                while m != 0 {
                    let bit = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let row = (word_idx << 5) + bit;
                    assert!(!seen[row], "duplicate vocab row {row}");
                    seen[row] = true;
                    count += 1;
                }
            }
        }
        assert_eq!(count, DORY2_VOCAB_1423_SSOT);
        assert!(dory2_sparse_lmhead_eligible_1484_ir(
            DORY2_SPARSE_LMHEAD_MAX_ALLOWED_1484_SSOT as u64,
            DORY2_VOCAB_1423_SSOT as u64,
            DORY2_ALLOW_MASK_WORDS_1454_SSOT as u64,
            true,
            true,
        ));
        assert!(!dory2_sparse_lmhead_eligible_1484_ir(
            (DORY2_SPARSE_LMHEAD_MAX_ALLOWED_1484_SSOT + 1) as u64,
            DORY2_VOCAB_1423_SSOT as u64,
            DORY2_ALLOW_MASK_WORDS_1454_SSOT as u64,
            true,
            true,
        ));

        // 3. `#1480` Row-7 mask layout disjointness & eligibility
        const {
            assert!(
                7 * DORY2_VOCAB_1423_SSOT * 4 <= DORY2_GRAMMAR_BATCH_MASK_ROW7_OFFSET_1480_SSOT
            );
            assert!(
                DORY2_GRAMMAR_BATCH_MASK_ROW7_OFFSET_1480_SSOT
                    + 7 * DORY2_GRAMMAR_BATCH_MASK_STRIDE_1480_SSOT
                    <= 8 * DORY2_VOCAB_1423_SSOT * 4
            );
        }
        assert!(dory2_grammar_batch_eligible_1480_ir(
            2, 10, 100, 8192, 0, 0, true, true
        ));
        assert!(!dory2_grammar_batch_eligible_1480_ir(
            1, 10, 100, 8192, 0, 0, true, true
        )); // g < 2 rejected
        assert!(!dory2_grammar_batch_eligible_1480_ir(
            7, 10, 100, 8192, 0, 0, true, true
        )); // g > 6 rejected
        assert!(!dory2_grammar_batch_eligible_1480_ir(
            4, 10, 510, 8192, 0, 1, true, true
        )); // tier cross rejected
    }
}
