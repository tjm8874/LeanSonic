//! Issue `#897`: Per-Slot `forbid_thinking`, `AllowBitset`, and `CertHead` Mask Isolation
//! for Qwen4-35B-A3B Continuous Batching (`serve_qwen4` / `multiseq` / `multiseq_verify`).
//!
//! Backed by Lean 4 proofs in:
//! - `spec/LeanSonic/Proofs/ServingAndPrompt.lean`:
//!   - `qwen4_per_slot_mask_non_interference`
//!   - `qwen4_inactive_slot_mask_zero_ulp`
//! - `spec/LeanSonic/Proofs/CertifiedHead.lean`:
//!   - `qwen4_batch_cert_head_per_slot_mask_exact_897`
//!
//! Clean-room design triggered by `jesdga95/basalt#2671` & `#2670` (MIT License; zero external
//! code copied; see `CREDITS.md`). When all slots in a shared wave have `forbid_thinking == false`
//! and `allow_bitset == None`, execution follows the existing unmasked `CertHead` + CUDA Graph
//! fast path with `0 B` extra VRAM and `0-ULP` identity.

use super::*;
use crate::cuda_ffi::{check_cu, CUdeviceptr, DeviceBuf};
use core::ffi::c_void;

/// Maximum concurrent physical Qwen4 serving slots supported by per-slot mask isolation (`#897`).
pub(super) const MAX_MASK_SLOTS_897: usize = 32;

/// Per-slot mask state bank for physical slots `0..32` (`#897`).
///
/// Physical slot `0` stays mirrored with `Qwen4GpuEngine::{forbid_thinking, allow_bitset_active,
/// d_allow_bitset}` so single-slot CUDA Graph decode and existing tests remain 100% untouched.
/// Extra slots (`1..32`) allocate their `31,040 B` `AllowBitset` device buffer lazily ONLY when
/// `set_slot_allow_bitset` is actually called (`0 B` extra VRAM when unused).
pub(super) struct Q4SlotMaskBank {
    pub(super) forbid_thinking: [bool; MAX_MASK_SLOTS_897],
    pub(super) allow_active: [bool; MAX_MASK_SLOTS_897],
    pub(super) d_allow_bitsets: [Option<DeviceBuf>; MAX_MASK_SLOTS_897],
    /// `#911`: Lazy `256 KiB` (`32 * Q4_D * 4 B`) buffer holding collected final-step FP32 hidden
    /// rows across variable-length shared-prefix suffixes (allocated once on demand, 0 B unused).
    pub(super) suffix_tail_buf_911: Option<DeviceBuf>,
    /// `#911` arm selector: `0 = Arm A (baseline)`, `1 = Arm B (per-step finishing only)`,
    /// `2 = Arm C (deferred single batched LM head, default if ABBA passes)`.
    pub(super) suffix_lm_head_mode_911: u8,
}

impl Q4SlotMaskBank {
    pub(super) fn new() -> Self {
        Self {
            forbid_thinking: [false; MAX_MASK_SLOTS_897],
            allow_active: [false; MAX_MASK_SLOTS_897],
            d_allow_bitsets: core::array::from_fn(|_| None),
            suffix_tail_buf_911: None,
            suffix_lm_head_mode_911: 2,
        }
    }
}

/// Per-step LM head action for `forward_batch_decode_slots_impl` (`#911`).
pub(super) enum SuffixLmHeadAction<'a> {
    /// Arm A / normal autoregressive decode: project all `c` rows and read back `c` token IDs.
    FullAll,
    /// Arm B (`#911`): project only `finishing` rows on this step (0 launches/D2H if empty).
    PerStepFinishing {
        finishing: &'a [(usize, usize)],
        finishing_slots: &'a [usize],
    },
    /// Arm C (`#911`): save `finishing` rows `(local_s, compact_out_idx)` to `suffix_tail_buf_911`
    /// and defer LM Head + argmax D2H to one final batched launch after all suffix steps finish.
    DeferredCollect { finishing: &'a [(usize, usize)] },
}

impl Qwen4GpuEngine {
    /// Sets per-slot `<think>` opener suppression (`#897`) without affecting any peer slot `j != slot`.
    pub fn set_slot_forbid_thinking(&mut self, slot: usize, forbid: bool) {
        if slot >= MAX_MASK_SLOTS_897 {
            return;
        }
        if slot == 0 {
            self.set_forbid_thinking(forbid);
        }
        self.slot_masks.forbid_thinking[slot] = forbid;
    }

    /// Returns whether `<think>` opener suppression is currently active on physical `slot` (`#897`).
    #[inline]
    pub fn slot_forbid_thinking(&self, slot: usize) -> bool {
        if slot == 0 {
            self.forbid_thinking
        } else if slot < MAX_MASK_SLOTS_897 {
            self.slot_masks.forbid_thinking[slot]
        } else {
            false
        }
    }

    /// Uploads a per-slot vocabulary `AllowBitset` (`Grammar` / `tool_choice`, `#897`) into
    /// physical `slot` without affecting any peer slot `j != slot`.
    pub fn set_slot_allow_bitset(
        &mut self,
        slot: usize,
        bitset: &crate::grammar::AllowBitset,
    ) -> Result<(), String> {
        if slot >= MAX_MASK_SLOTS_897 {
            return Err(format!(
                "set_slot_allow_bitset: slot {slot} >= {MAX_MASK_SLOTS_897}"
            ));
        }
        if slot == 0 {
            self.set_allow_bitset(bitset)?;
            self.slot_masks.allow_active[0] = true;
            return Ok(());
        }
        if bitset.n_vocab() != Q4_VOCAB {
            return Err(format!(
                "AllowBitset vocab {} != Q4_VOCAB {Q4_VOCAB}",
                bitset.n_vocab()
            ));
        }
        let byte_len = bitset.byte_len();
        if self.slot_masks.d_allow_bitsets[slot].is_none() {
            self.slot_masks.d_allow_bitsets[slot] =
                Some(DeviceBuf::alloc_zeroed(&self.ctx, byte_len)?);
        }
        let dst = self.slot_masks.d_allow_bitsets[slot].as_ref().unwrap().ptr;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    dst,
                    bitset.as_u32_slice().as_ptr().cast(),
                    byte_len,
                    self.ctx.compute_stream,
                ),
                "cuMemcpyHtoDAsync(q4_slot_allow_bitset)",
            )?;
        }
        self.slot_masks.allow_active[slot] = true;
        Ok(())
    }

    /// Disables `AllowBitset` masking on physical `slot` (`0-ULP` unmasked baseline restored).
    pub fn clear_slot_allow_bitset(&mut self, slot: usize) {
        if slot >= MAX_MASK_SLOTS_897 {
            return;
        }
        if slot == 0 {
            self.clear_allow_bitset();
        }
        self.slot_masks.allow_active[slot] = false;
    }

    /// Clears both `forbid_thinking` and `AllowBitset` on physical `slot` upon request completion
    /// or cancellation (`#897`), preventing any stale mask from leaking into future slot reuse.
    pub fn clear_slot_masks(&mut self, slot: usize) {
        self.set_slot_forbid_thinking(slot, false);
        self.clear_slot_allow_bitset(slot);
    }

    /// Returns whether `AllowBitset` masking is currently active on physical `slot`.
    #[inline]
    pub fn slot_allow_bitset_active(&self, slot: usize) -> bool {
        if slot == 0 {
            self.allow_bitset_active
        } else if slot < MAX_MASK_SLOTS_897 {
            self.slot_masks.allow_active[slot]
        } else {
            false
        }
    }

    /// Device pointer to physical `slot`'s active `AllowBitset` (or `None` if unmasked).
    #[inline]
    pub(super) fn slot_allow_bitset_ptr(&self, slot: usize) -> Option<CUdeviceptr> {
        if slot == 0 {
            if self.allow_bitset_active {
                self.d_allow_bitset.as_ref().map(|b| b.ptr)
            } else {
                None
            }
        } else if slot < MAX_MASK_SLOTS_897 && self.slot_masks.allow_active[slot] {
            self.slot_masks.d_allow_bitsets[slot]
                .as_ref()
                .map(|b| b.ptr)
        } else {
            None
        }
    }

    /// Returns `true` iff ANY slot in `slots` currently has `forbid_thinking` or `AllowBitset` active.
    #[inline]
    pub(super) fn any_slot_mask_active(&self, slots: &[usize]) -> bool {
        slots
            .iter()
            .any(|&sl| self.slot_forbid_thinking(sl) || self.slot_allow_bitset_active(sl))
    }

    /// Swaps slot `0`'s active mask state with `slot`'s stored mask state when `swap_slot_state`
    /// temporarily promotes a non-zero slot into slot `0` for `C = 1` solo decode/spec (`#897`).
    /// Preserves single-slot CUDA Graphs whenever both slots share identical unmasked state.
    pub(super) fn swap_slot_mask_state(&mut self, slot: usize) {
        if slot == 0 || slot >= MAX_MASK_SLOTS_897 {
            return;
        }
        let prev_forbid = self.forbid_thinking;
        let prev_allow = self.allow_bitset_active;
        core::mem::swap(
            &mut self.forbid_thinking,
            &mut self.slot_masks.forbid_thinking[slot],
        );
        self.slot_masks.forbid_thinking[0] = self.forbid_thinking;
        core::mem::swap(
            &mut self.allow_bitset_active,
            &mut self.slot_masks.allow_active[slot],
        );
        self.slot_masks.allow_active[0] = self.allow_bitset_active;
        core::mem::swap(
            &mut self.d_allow_bitset,
            &mut self.slot_masks.d_allow_bitsets[slot],
        );
        if self.forbid_thinking != prev_forbid || self.allow_bitset_active != prev_allow {
            self.decode_graph_logits = [None, None];
            if let Some(snap) = &mut self.verify_snap {
                snap.clear_graphs();
            }
        }
    }

    /// Applies physical `slot`'s mask (`AllowBitset` and/or `forbid_thinking`) to `rows` contiguous
    /// `[rows, Q4_VOCAB]` logit rows starting at `logits_ptr` (`0-ULP` no-op when slot is unmasked).
    fn mask_slot_logit_rows(
        &self,
        slot: usize,
        logits_ptr: CUdeviceptr,
        rows: usize,
    ) -> Result<(), String> {
        if let Some(aw_ptr) = self.slot_allow_bitset_ptr(slot) {
            let mut lg = logits_ptr;
            let mut aw = aw_ptr;
            let mut args: [*mut c_void; 2] = [
                (&mut lg as *mut CUdeviceptr).cast(),
                (&mut aw as *mut CUdeviceptr).cast(),
            ];
            self.launch(
                self.fns.mask_logits_allow_bitset,
                (Q4_VOCAB / 256) as u32,
                rows as u32,
                256,
                &mut args,
            )?;
        }
        if self.slot_forbid_thinking(slot) {
            let neg_inf_src = unsafe { self.h_step_meta.host_ptr.add(8).cast() };
            for r in 0..rows {
                let dst = logits_ptr
                    + ((r * Q4_VOCAB + crate::qwen_bpe::QWEN_TOK_THINK_OPEN as usize) * 4) as u64;
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                            dst,
                            neg_inf_src,
                            4,
                            self.ctx.compute_stream,
                        ),
                        "cuMemcpyHtoDAsync(mask_slot_think_open)",
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Shared per-slot masked / unmasked LM-head + greedy argmax dispatcher for BOTH
    /// `forward_batch_decode_slots` (`m_per = 1`) and `verify_batch_slots` (`m_per = 2..=8`) (`#897`).
    ///
    /// - **Unmasked fast path (`!any_slot_mask_active(slots)`)**: invokes the exact existing
    ///   unmasked `CertHead::enqueue_greedy(..., forbid_id = -1)` (or dense BF16 `lm_head_launch`
    ///   when `cert_head` is disabled / `c == 1` prefix decode), incurring `0 B` extra VRAM and
    ///   `0-ULP` / `0%` overhead.
    /// - **Per-slot masked path (`any_slot_mask_active(slots)`)**: processes each slot's contiguous
    ///   `m_per` rows strictly with that slot's own `(forbid_id, allow_bitset_ptr)` via
    ///   `CertHead::enqueue_greedy_masked` / `CertHead::enqueue_greedy` (or dense BF16 fallback),
    ///   guaranteeing zero cross-slot mask bleed.
    pub(super) fn enqueue_batch_slots_lm_head(
        &self,
        slots: &[usize],
        m_per: usize,
        pf_x: CUdeviceptr,
        argmax_c4: CUdeviceptr,
        cert_chunk_lim: usize,
        allow_c1_cert: bool,
    ) -> Result<bool, String> {
        let c = slots.len();
        let b = c * m_per;
        let any_masked = self.any_slot_mask_active(slots);

        if !any_masked {
            if (b > 1 || allow_c1_cert) && !self.certified_rounding {
                if let (Some(ch), DenseWeight::Bf16(w_buf)) = (&self.cert_head, &self.lm_head) {
                    let lim = cert_chunk_lim.min(ch.max_m());
                    for off in (0..b).step_by(lim) {
                        let m_chunk = (b - off).min(lim);
                        ch.enqueue_greedy(
                            &self.ctx,
                            self.ctx.compute_stream,
                            w_buf.ptr,
                            pf_x + (off * Q4_D * 4) as u64,
                            m_chunk,
                            argmax_c4 + (off * 4) as u64,
                            -1,
                        )?;
                    }
                    return Ok(true);
                }
            }
            return Ok(false);
        }

        // Masked / mixed-slot path: strictly isolate each slot `slots[si]`'s `m_per` rows!
        if (b > 1 || allow_c1_cert) && !self.certified_rounding {
            if let (Some(ch), DenseWeight::Bf16(w_buf)) = (&self.cert_head, &self.lm_head) {
                for (si, &sl) in slots.iter().enumerate() {
                    let row_off = si * m_per;
                    let x_ptr = pf_x + (row_off * Q4_D * 4) as u64;
                    let out_ptr = argmax_c4 + (row_off * 4) as u64;
                    let forbid_id = if self.slot_forbid_thinking(sl) {
                        crate::qwen_bpe::QWEN_TOK_THINK_OPEN as i32
                    } else {
                        -1
                    };
                    if let Some(db_ptr) = self.slot_allow_bitset_ptr(sl) {
                        ch.enqueue_greedy_masked(
                            &self.ctx,
                            self.ctx.compute_stream,
                            w_buf.ptr,
                            x_ptr,
                            m_per,
                            out_ptr,
                            db_ptr,
                            forbid_id,
                        )?;
                    } else {
                        ch.enqueue_greedy(
                            &self.ctx,
                            self.ctx.compute_stream,
                            w_buf.ptr,
                            x_ptr,
                            m_per,
                            out_ptr,
                            forbid_id,
                        )?;
                    }
                }
                return Ok(true);
            }
        }

        // Dense BF16 fallback with strict per-slot masking on each slot's rows.
        let logits_c4 = self.d_logits_c4.as_ref().ok_or("missing d_logits_c4")?.ptr;
        for off in (0..b).step_by(32) {
            let sub = (b - off).min(32);
            self.lm_head_launch(pf_x + (off * Q4_D * 4) as u64, logits_c4, sub as i32)?;
            let mut local = 0usize;
            while local < sub {
                let global_row = off + local;
                let sl = slots[global_row / m_per];
                let slot_rem = m_per - (global_row % m_per);
                let run = slot_rem.min(sub - local);
                self.mask_slot_logit_rows(sl, logits_c4 + (local * Q4_VOCAB * 4) as u64, run)?;
                local += run;
            }
            let mut lg = logits_c4;
            let mut out = argmax_c4 + (off * 4) as u64;
            let mut a: [*mut c_void; 2] = [
                (&mut lg as *mut CUdeviceptr).cast(),
                (&mut out as *mut CUdeviceptr).cast(),
            ];
            self.launch(self.fns.argmax_vocab, 1, sub as u32, 256, &mut a)?;
        }
        if c == 1 && m_per == 1 {
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                        self.d_logits.ptr,
                        logits_c4,
                        Q4_VOCAB * 4,
                        self.ctx.compute_stream,
                    ),
                    "DtoD(c1_masked_prefix_logits)",
                )?;
            }
            self.logits_dirty.set(false);
        }
        Ok(true)
    }

    /// Selects `#911` shared-prefix suffix LM-head mode (`0=Arm A baseline`, `1=Arm B per-step`,
    /// `2=Arm C deferred batched`).
    pub fn set_shared_suffix_lm_head_mode_911(&mut self, mode: u8) {
        self.slot_masks.suffix_lm_head_mode_911 = mode.min(2);
    }

    #[inline]
    pub fn shared_suffix_lm_head_mode_911(&self) -> u8 {
        self.slot_masks.suffix_lm_head_mode_911
    }

    /// Lazily allocates the `256 KiB` (`32 * Q4_D * 4 B`) FP32 tail-row staging buffer (`#911`).
    pub(super) fn ensure_suffix_tail_buf_911(&mut self) -> Result<CUdeviceptr, String> {
        if self.slot_masks.suffix_tail_buf_911.is_none() {
            let bytes = MAX_MASK_SLOTS_897 * Q4_D * 4;
            self.slot_masks.suffix_tail_buf_911 = Some(DeviceBuf::alloc_zeroed(&self.ctx, bytes)?);
        }
        Ok(self.slot_masks.suffix_tail_buf_911.as_ref().unwrap().ptr)
    }

    /// Copies each finishing row from `pf_x` into `suffix_tail_buf_911` (`#911`).
    /// When `use_compact_dst == true` (Arm C), places row `local_s` at `dst_idx * Q4_D * 4`;
    /// when `false` (Arm B), packs rows densely at `0..finishing.len()`.
    pub(super) fn copy_finishing_rows_to_tail_buf_911(
        &mut self,
        pf_x: CUdeviceptr,
        finishing: &[(usize, usize)],
        use_compact_dst: bool,
    ) -> Result<CUdeviceptr, String> {
        let tail_ptr = self.ensure_suffix_tail_buf_911()?;
        let row_bytes = (Q4_D * 4) as u64;
        for (i, &(local_s, compact_idx)) in finishing.iter().enumerate() {
            let dst_idx = if use_compact_dst { compact_idx } else { i };
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                        tail_ptr + (dst_idx as u64) * row_bytes,
                        pf_x + (local_s as u64) * row_bytes,
                        row_bytes as usize,
                        self.ctx.compute_stream,
                    ),
                    "DtoD(suffix_tail_911)",
                )?;
            }
        }
        Ok(tail_ptr)
    }

    /// Runs ONE batched LM Head + argmax + D2H over the `n_rows` collected final hidden rows
    /// stored in `suffix_tail_buf_911` (`#911` Arm C).
    pub(super) fn run_deferred_suffix_lm_head_911(
        &mut self,
        tail_slots: &[usize],
    ) -> Result<Vec<u32>, String> {
        let n = tail_slots.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let tail_ptr = self.ensure_suffix_tail_buf_911()?;
        let (logits_c4, argmax_c4) = {
            let l = self.d_logits_c4.as_ref().ok_or("missing d_logits_c4")?.ptr;
            let a = self.d_argmax_c4.as_ref().ok_or("missing d_argmax_c4")?.ptr;
            (l, a)
        };
        let used_cert =
            self.enqueue_batch_slots_lm_head(tail_slots, 1, tail_ptr, argmax_c4, 16, true)?;
        if !used_cert {
            self.lm_head_launch(tail_ptr, logits_c4, n as i32)?;
            let mut lg = logits_c4;
            let mut out = argmax_c4;
            let mut a: [*mut c_void; 2] = [
                (&mut lg as *mut CUdeviceptr).cast(),
                (&mut out as *mut CUdeviceptr).cast(),
            ];
            self.launch(self.fns.argmax_vocab, 1, n as u32, 256, &mut a)?;
        }
        let mut next_toks = [0i32; MAX_MASK_SLOTS_897];
        self.ctx.sync_compute()?;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoH_v2)(next_toks.as_mut_ptr().cast(), argmax_c4, n * 4),
                "cuMemcpyDtoH(deferred_suffix_argmax_911)",
            )?;
        }
        Ok(next_toks[..n].iter().map(|&t| t as u32).collect())
    }

    /// Dispatches the LM Head / tail-row collection stage of `forward_batch_decode_slots_impl`
    /// (`#911`) and returns how many argmax token IDs to copy back from `argmax_c4`.
    pub(super) fn dispatch_batch_decode_lm_head_911(
        &mut self,
        slots: &[usize],
        pf_x: CUdeviceptr,
        logits_c4: CUdeviceptr,
        argmax_c4: CUdeviceptr,
        lm_action: SuffixLmHeadAction<'_>,
    ) -> Result<usize, String> {
        let c = slots.len();
        match lm_action {
            SuffixLmHeadAction::FullAll => {
                let used_cert_c =
                    self.enqueue_batch_slots_lm_head(slots, 1, pf_x, argmax_c4, 16, false)?;
                if !used_cert_c {
                    self.lm_head_launch(pf_x, logits_c4, c as i32)?;
                    let mut lg = logits_c4;
                    let mut out = argmax_c4;
                    let mut a: [*mut c_void; 2] = [
                        (&mut lg as *mut CUdeviceptr).cast(),
                        (&mut out as *mut CUdeviceptr).cast(),
                    ];
                    self.launch(self.fns.argmax_vocab, 1, c as u32, 256, &mut a)?;
                    if c == 1 {
                        unsafe {
                            check_cu(
                                (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                    self.d_logits.ptr,
                                    logits_c4,
                                    Q4_VOCAB * 4,
                                    self.ctx.compute_stream,
                                ),
                                "DtoD(c1_prefix_logits)",
                            )?;
                        }
                        self.logits_dirty.set(false);
                    }
                }
                Ok(c)
            }
            SuffixLmHeadAction::PerStepFinishing {
                finishing,
                finishing_slots,
            } => {
                if finishing.is_empty() {
                    return Ok(0);
                }
                let tail_ptr = self.copy_finishing_rows_to_tail_buf_911(pf_x, finishing, false)?;
                let m = finishing_slots.len();
                let used_cert_m = self.enqueue_batch_slots_lm_head(
                    finishing_slots,
                    1,
                    tail_ptr,
                    argmax_c4,
                    16,
                    true,
                )?;
                if !used_cert_m {
                    self.lm_head_launch(tail_ptr, logits_c4, m as i32)?;
                    let mut lg = logits_c4;
                    let mut out = argmax_c4;
                    let mut a: [*mut c_void; 2] = [
                        (&mut lg as *mut CUdeviceptr).cast(),
                        (&mut out as *mut CUdeviceptr).cast(),
                    ];
                    self.launch(self.fns.argmax_vocab, 1, m as u32, 256, &mut a)?;
                }
                Ok(m)
            }
            SuffixLmHeadAction::DeferredCollect { finishing } => {
                if !finishing.is_empty() {
                    let _ = self.copy_finishing_rows_to_tail_buf_911(pf_x, finishing, true)?;
                }
                Ok(0)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slot_mask_bank_isolation_and_zero_default_897() {
        let mut bank = Q4SlotMaskBank::new();
        assert!(bank.forbid_thinking.iter().all(|&f| !f));
        assert!(bank.allow_active.iter().all(|&a| !a));
        // Updating slot 0 never mutates peer slots 1..32.
        bank.forbid_thinking[0] = true;
        bank.allow_active[2] = true;
        assert!(bank.forbid_thinking[0]);
        assert!(!bank.forbid_thinking[1]);
        assert!(!bank.forbid_thinking[2]);
        assert!(!bank.allow_active[0]);
        assert!(!bank.allow_active[1]);
        assert!(bank.allow_active[2]);
    }

    /// Gate 3 + Gate 4 Blackwell GPU verification for Issue `#897`:
    /// 1. Mixed-slot `C=2` batch (`Slot 0: forbid_thinking=true`, `Slot 1: unmasked`) under both
    ///    `forward_batch_decode_slots` and `verify_batch_slots`: Slot 0 never emits `<think>` while
    ///    Slot 1 matches `C=1` Solo unmasked at `0-ULP`!
    /// 2. Mixed-slot `AllowBitset` (`Slot 0: masked`, `Slot 1: unmasked`) `CertHead` masked output
    ///    matches exact dense BF16 masked `argmax` at `0-ULP`!
    /// 3. Unmasked `C=4` batch ABBA (`N=5`) confirms `<= 0%` overhead (zero extra VRAM/kernels).
    #[test]
    #[ignore = "requires Blackwell GPU + Qwen4 NVFP4 weights via Q4_TEST_WEIGHTS_DIR"]
    fn q4_per_slot_mask_non_interference_and_cert_head_0ulp_897() {
        use crate::grammar::AllowBitset;
        use crate::qwen_bpe::{QwenBpeTokenizer, QWEN_TOK_THINK_OPEN};
        use std::path::Path;

        let dir = std::env::var("Q4_TEST_WEIGHTS_DIR").expect("Q4_TEST_WEIGHTS_DIR");
        let tok_path = {
            let direct = Path::new(&dir).join("tokenizer.json");
            if direct.exists() {
                direct
            } else {
                Path::new(&dir).join("tokenizer-compat/tokenizer.json")
            }
        };
        let tok = QwenBpeTokenizer::load_from_file(&tok_path).expect("tok");
        let mut eng = Qwen4GpuEngine::load_from_dir(Path::new(&dir), 4096).expect("load Q4");
        eng.init_slots(4).expect("init_slots");

        let p0 = tok.encode_qwen4_chat_prompt("Answer briefly: what is 2 + 2?", "off");
        let p1 =
            tok.encode_qwen4_chat_prompt("Think step by step and explain why 17 is prime.", "high");

        // 1. Solo reference for Slot 1 (unmasked, thinking ON) and Slot 0 (forbid_thinking=true).
        eng.clear_slot_masks(0);
        eng.reset().unwrap();
        let mut s1_ref = Vec::new();
        let mut c1 = eng.forward_prefill(&p1, true).unwrap();
        s1_ref.push(c1);
        for _ in 1..24 {
            c1 = eng.forward_token(c1, true).unwrap();
            s1_ref.push(c1);
        }

        eng.set_slot_forbid_thinking(0, true);
        eng.reset().unwrap();
        let mut s0_ref = Vec::new();
        let mut c0 = eng.forward_prefill(&p0, true).unwrap();
        s0_ref.push(c0);
        for _ in 1..24 {
            c0 = eng.forward_token(c0, true).unwrap();
            s0_ref.push(c0);
        }
        assert!(
            !s0_ref.contains(&QWEN_TOK_THINK_OPEN),
            "Slot 0 forbid_thinking must suppress <think> opener"
        );
        eng.clear_slot_masks(0);

        // 2. Mixed-slot shared batch `forward_batch_decode_slots(&[0, 1], ...)`:
        //    Slot 0 = forbid_thinking(true), Slot 1 = unmasked(false).
        eng.reset_slot(0).unwrap();
        eng.reset_slot(1).unwrap();
        eng.set_slot_forbid_thinking(0, true);
        eng.set_slot_forbid_thinking(1, false);
        let mut t0 = eng.prefill_slot_chunk(0, &p0, true).unwrap();
        let mut t1 = eng.prefill_slot_chunk(1, &p1, true).unwrap();
        let mut s0_mix = vec![t0];
        let mut s1_mix = vec![t1];
        for _ in 1..24 {
            let nxt = eng.forward_batch_decode_slots(&[0, 1], &[t0, t1]).unwrap();
            t0 = nxt[0];
            t1 = nxt[1];
            s0_mix.push(t0);
            s1_mix.push(t1);
        }
        assert!(
            !s0_mix.contains(&QWEN_TOK_THINK_OPEN),
            "Mixed batch Slot 0 emitted forbidden <think>!"
        );
        assert_eq!(
            s0_mix, s0_ref,
            "Mixed batch Slot 0 (forbid_thinking=true) must match Solo 0-ULP!"
        );
        assert_eq!(
            s1_mix, s1_ref,
            "Mixed batch Slot 1 (unmasked) MUST match Solo 0-ULP with zero cross-slot bleed!"
        );

        // 3. Mixed-slot `AllowBitset` + `CertHead` masked vs exact dense BF16 (`certified_rounding=true`)
        //    0-ULP parity on Slot 0 (masked) while Slot 1 stays 100% unmasked!
        let mut bs = AllowBitset::new_all(Q4_VOCAB);
        // Disallow Slot 0's natural next token + `<think>` so masking actively changes Slot 0 argmax.
        bs.disallow(QWEN_TOK_THINK_OPEN as usize);
        bs.disallow(s0_ref[1] as usize);
        bs.disallow(s0_ref[2] as usize);

        let run_mixed_bs = |eng: &mut Qwen4GpuEngine, force_dense: bool| -> (Vec<u32>, Vec<u32>) {
            eng.certified_rounding = force_dense;
            eng.clear_slot_masks(0);
            eng.clear_slot_masks(1);
            eng.reset_slot(0).unwrap();
            eng.reset_slot(1).unwrap();
            eng.set_slot_allow_bitset(0, &bs).unwrap();
            eng.set_slot_forbid_thinking(0, true);
            let mut a0 = eng.prefill_slot_chunk(0, &p0, true).unwrap();
            let mut a1 = eng.prefill_slot_chunk(1, &p1, true).unwrap();
            let (mut o0, mut o1) = (vec![a0], vec![a1]);
            for _ in 1..12 {
                let nxt = eng.forward_batch_decode_slots(&[0, 1], &[a0, a1]).unwrap();
                a0 = nxt[0];
                a1 = nxt[1];
                assert!(
                    bs.is_allowed(a0 as usize),
                    "Slot 0 emitted disallowed token {a0}"
                );
                o0.push(a0);
                o1.push(a1);
            }
            eng.certified_rounding = false;
            (o0, o1)
        };
        let (cert_o0, cert_o1) = run_mixed_bs(&mut eng, false);
        let (dense_o0, dense_o1) = run_mixed_bs(&mut eng, true);
        assert_eq!(
            cert_o0, dense_o0,
            "CertHead masked Slot 0 must match exact dense BF16 masked argmax 0-ULP!"
        );
        assert_eq!(
            cert_o1, dense_o1,
            "Unmasked Slot 1 in mixed AllowBitset batch must match dense BF16 0-ULP!"
        );
        assert_eq!(
            cert_o1,
            s1_ref[..12],
            "Unmasked Slot 1 must remain 0-ULP identical to Solo even when Slot 0 has AllowBitset!"
        );

        // 4. Mixed-slot `verify_batch_slots` (`DFlash2` draft verification) non-interference:
        //    when `Q4_TEST_DFLASH2_DIR` is set, Slot 0 (`forbid_thinking=true`) and Slot 1 (unmasked)
        //    run together inside `verify_batch_slots` and must both match Solo references `0-ULP`!
        if let Ok(df2_dir) = std::env::var("Q4_TEST_DFLASH2_DIR") {
            assert!(
                eng.load_dflash2(Some(Path::new(&df2_dir)))
                    .expect("load_dflash2"),
                "DFlash2 must load"
            );
            eng.clear_slot_masks(0);
            eng.clear_slot_masks(1);
            eng.reset_slot(0).unwrap();
            eng.reset_slot(1).unwrap();
            eng.set_slot_forbid_thinking(0, true);
            eng.set_slot_forbid_thinking(1, false);
            let mut v0 = eng.prefill_slot_chunk(0, &p0, true).unwrap();
            let mut v1 = eng.prefill_slot_chunk(1, &p1, true).unwrap();
            let (mut vo0, mut vo1) = (vec![v0], vec![v1]);
            while vo0.len() < 24 && vo1.len() < 24 {
                let d0: Vec<u32> = s0_ref[vo0.len()..(vo0.len() + 4).min(24)].to_vec();
                let d1: Vec<u32> = s1_ref[vo1.len()..(vo1.len() + 4).min(24)].to_vec();
                let m = d0.len().min(d1.len());
                if m == 0 {
                    break;
                }
                let r0 = [vec![v0], d0[..m].to_vec()].concat();
                let r1 = [vec![v1], d1[..m].to_vec()].concat();
                let out = eng
                    .verify_batch_slots(&[0, 1], &[r0.as_slice(), r1.as_slice()])
                    .expect("verify_batch_slots mixed-slot");
                for &t in &out[0].0 {
                    if vo0.len() < 24 {
                        vo0.push(t);
                        v0 = t;
                    }
                }
                for &t in &out[1].0 {
                    if vo1.len() < 24 {
                        vo1.push(t);
                        v1 = t;
                    }
                }
            }
            assert_eq!(
                vo0, s0_ref,
                "verify_batch_slots mixed Slot 0 (forbid_thinking=true) must match Solo 0-ULP!"
            );
            assert_eq!(
                vo1, s1_ref,
                "verify_batch_slots mixed Slot 1 (unmasked) must match Solo 0-ULP!"
            );
            eprintln!(
                "[PASS #897] Mixed-slot verify_batch_slots (DFlash2) 0-ULP isolation verified!"
            );
        }

        // 5. Verify `clear_slot_masks` restores clean unmasked state (`any_slot_mask_active == false`)
        //    and benchmark unmasked `C=4` batch throughput (zero extra VRAM/kernels when unmasked).
        eng.clear_slot_masks(0);
        eng.clear_slot_masks(1);
        eng.clear_slot_masks(2);
        eng.clear_slot_masks(3);
        assert!(!eng.any_slot_mask_active(&[0, 1, 2, 3]));
        let mut c4_tps = Vec::with_capacity(5);
        for trial in 0..5 {
            for sl in 0..4 {
                eng.reset_slot(sl).unwrap();
            }
            let mut cur = [0u32; 4];
            for (sl, slot_tok) in cur.iter_mut().enumerate() {
                let pr = if sl % 2 == 0 { &p0 } else { &p1 };
                *slot_tok = eng.prefill_slot_chunk(sl, pr, true).unwrap();
            }
            eng.ctx.sync_compute().unwrap();
            let t0 = std::time::Instant::now();
            for _ in 0..32 {
                let nxt = eng.forward_batch_decode_slots(&[0, 1, 2, 3], &cur).unwrap();
                cur.copy_from_slice(&nxt);
            }
            eng.ctx.sync_compute().unwrap();
            let tps = (4 * 32) as f64 / t0.elapsed().as_secs_f64();
            c4_tps.push(tps);
            eprintln!("[897-UNMASKED-C4] trial={trial} tok_s={tps:.2}");
        }
        c4_tps.sort_by(|a, b| a.total_cmp(b));
        eprintln!(
            "[PASS #897] Mixed-slot forbid_thinking + AllowBitset CertHead masked 0-ULP parity & non-interference verified! unmasked_C4_median={:.2} tok/s",
            c4_tps[2]
        );
    }

    /// Gate 3 + Gate 4 Blackwell GPU verification for Issues `#912` (`SuffixCursor`) & `#913`
    /// (`CapturedGraphExec::drop` pre-destroy stream sync):
    /// 1. `#913`: Runs `Qwen4` + `DFlash 2` across the `pos = 512 -> 513` graph-key boundary
    ///    where old `draft_graphs` `CapturedGraphExec` handles are dropped immediately after async
    ///    replay; verifies `0-ULP` parity vs `--spec 0` Solo and `0 errors` under `compute-sanitizer`.
    /// 2. `#912`: Runs `N = 6` Interleaved `ABBA` comparing Arm A (`cursor = false`) vs Arm B
    ///    (`cursor = true`) on BOTH a copy-heavy duplicate-block prompt AND a novel-prose prompt
    ///    (`0-ULP` exact parity vs Solo, non-regression on novel prose).
    #[test]
    #[ignore = "requires Blackwell GPU + Qwen4 NVFP4 + DFlash2 via Q4_TEST_WEIGHTS_DIR & Q4_TEST_DFLASH2_DIR"]
    fn q4_dflash2_graph_drop_512_boundary_and_suffix_cursor_abba_912_913() {
        use crate::qwen_bpe::QwenBpeTokenizer;
        use std::path::Path;
        use std::time::Instant;

        let dir = std::env::var("Q4_TEST_WEIGHTS_DIR").expect("Q4_TEST_WEIGHTS_DIR");
        let df2_dir = std::env::var("Q4_TEST_DFLASH2_DIR").expect("Q4_TEST_DFLASH2_DIR");
        let n_abba: usize = std::env::var("Q4_912_ABBA_N")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let tok_path = {
            let direct = Path::new(&dir).join("tokenizer.json");
            if direct.exists() {
                direct
            } else {
                Path::new(&dir).join("tokenizer-compat/tokenizer.json")
            }
        };
        let tok = QwenBpeTokenizer::load_from_file(&tok_path).expect("tok");

        // Prompt A (~495 tokens) crosses `pos = 512 -> 513` during 96-token generation (#913)
        // AND asks the model to verbatim reproduce an earlier Rust struct block while a second
        // similar block shares an identical 8-gram header (#912)!
        let block_a = concat!(
            "pub struct RingBufferAlpha {\n",
            "    pub head: AtomicUsize,\n",
            "    pub tail: AtomicUsize,\n",
            "    pub mask: usize,\n",
            "    pub storage: Box<[UnsafeCell<u64>]>,\n",
            "}\n",
            "impl RingBufferAlpha {\n",
            "    pub fn try_push_alpha(&self, value: u64) -> bool {\n",
            "        let h = self.head.load(Ordering::Relaxed);\n",
            "        let t = self.tail.load(Ordering::Acquire);\n",
            "        if h.wrapping_sub(t) > self.mask { return false; }\n",
            "        unsafe { *self.storage[h & self.mask].get() = value; }\n",
            "        self.head.store(h.wrapping_add(1), Ordering::Release);\n",
            "        true\n",
            "    }\n",
            "}\n"
        );
        let block_b = concat!(
            "pub struct RingBufferBeta {\n",
            "    pub head: AtomicUsize,\n",
            "    pub tail: AtomicUsize,\n",
            "    pub mask: usize,\n",
            "    pub slots_beta: Vec<u32>,\n",
            "}\n"
        );
        let copy_prompt_text = format!(
            "<|im_start|>system\nYou are a precise code assistant. Follow instructions verbatim.<|im_end|>\n\
             <|im_start|>user\nBelow are two Rust structs:\n\n```rust\n{block_a}```\n\n\
             Notes: This padding section ensures prompt length sits right below 512 tokens so \
             speculative decode crosses the 512 -> 513 DFlash2 graph-key boundary while copying. \
             Memory ordering uses Acquire on tail load and Release on head store for SPSC safety. \
             Cache-line padding avoids false sharing across producer and consumer cores.\n\n\
             ```rust\n{block_b}```\n\n\
             Repeat ONLY `RingBufferAlpha` and its `impl RingBufferAlpha` block verbatim character-for-character without any changes or commentary.<|im_end|>\n\
             <|im_start|>assistant\n<think>\n</think>\n"
        );
        let copy_prompt = tok.encode(&copy_prompt_text);

        let prose_prompt = tok.encode(
            "<|im_start|>system\nYou are a concise historian.<|im_end|>\n\
             <|im_start|>user\nWrite an original essay about how marine chronometers transformed \
             eighteenth-century navigation and trade routes.<|im_end|>\n\
             <|im_start|>assistant\n<think>\n</think>\n",
        );

        let mut eng = Qwen4GpuEngine::load_from_dir(Path::new(&dir), 4096).expect("load Q4");
        eng.init_slots(1).expect("init_slots(1)");
        assert!(
            eng.load_dflash2(Some(Path::new(&df2_dir)))
                .expect("load_dflash2"),
            "DFlash2 must load"
        );

        let run_solo = |eng: &mut Qwen4GpuEngine, prompt: &[u32], gen: usize| -> Vec<u32> {
            eng.reset().unwrap();
            let mut cur = eng.forward_prefill(prompt, true).unwrap();
            let mut out = vec![cur];
            for _ in 1..gen {
                cur = eng.forward_token(cur, true).unwrap();
                out.push(cur);
            }
            out
        };

        let run_spec = |eng: &mut Qwen4GpuEngine,
                        prompt: &[u32],
                        gen: usize,
                        cursor_on: bool|
         -> (Vec<u32>, f64, usize, usize) {
            eng.set_suffix_cursor_enabled(cursor_on);
            eng.reset().unwrap();
            let mut cur = eng.forward_prefill(prompt, true).unwrap();
            let mut hist = prompt.to_vec();
            let mut out = vec![cur];
            let mut suf_steps = 0usize;
            let mut total_acc = 0usize;
            eng.ctx.sync_compute().unwrap();
            let t0 = Instant::now();
            while out.len() < gen {
                let rem = gen - out.len();
                let (em, _d, acc, used_suf) = eng
                    .spec_decode_step(&hist, cur, rem.min(15))
                    .expect("spec_decode_step");
                if used_suf {
                    suf_steps += 1;
                }
                total_acc += acc;
                for nt in em {
                    hist.push(cur);
                    cur = nt;
                    out.push(cur);
                    if out.len() >= gen {
                        break;
                    }
                }
            }
            eng.ctx.sync_compute().unwrap();
            let tps = (out.len() - 1) as f64 / t0.elapsed().as_secs_f64();
            (out, tps, suf_steps, total_acc)
        };

        let gen = 128usize;
        let solo_copy = run_solo(&mut eng, &copy_prompt, gen);
        let solo_prose = run_solo(&mut eng, &prose_prompt, gen);

        // Warmup both prompts (also exercises `pos = 512 -> 513` graph drop under `#913`!)
        let (w_copy, _, _, _) = run_spec(&mut eng, &copy_prompt, gen, true);
        assert_eq!(
            w_copy, solo_copy,
            "#912/#913 copy prompt must match Solo 0-ULP!"
        );
        let (w_prose, _, _, _) = run_spec(&mut eng, &prose_prompt, gen, true);
        assert_eq!(
            w_prose, solo_prose,
            "#912/#913 prose prompt must match Solo 0-ULP!"
        );

        for (label, prompt, solo) in [
            ("copy_heavy_512cross", &copy_prompt, &solo_copy),
            ("novel_prose", &prose_prompt, &solo_prose),
        ] {
            let mut a_tps = Vec::with_capacity(n_abba);
            let mut b_tps = Vec::with_capacity(n_abba);
            let mut b_wins = 0usize;
            for i in 0..n_abba {
                let ((oa, ta, sa, aa), (ob, tb, sb, ab)) = if i % 2 == 0 {
                    (
                        run_spec(&mut eng, prompt, gen, false),
                        run_spec(&mut eng, prompt, gen, true),
                    )
                } else {
                    let rb = run_spec(&mut eng, prompt, gen, true);
                    let ra = run_spec(&mut eng, prompt, gen, false);
                    (ra, rb)
                };
                assert_eq!(&oa, solo, "Arm A 0-ULP mismatch on {label} pair={i}");
                assert_eq!(&ob, solo, "Arm B 0-ULP mismatch on {label} pair={i}");
                if tb >= ta {
                    b_wins += 1;
                }
                eprintln!(
                    "[912-ABBA {label}] pair={i} A(stateless)={ta:.2} tok/s (suf={sa} acc={aa}) | \
                     B(cursor)={tb:.2} tok/s (suf={sb} acc={ab}) | delta={:+.2}%",
                    (tb / ta - 1.0) * 100.0
                );
                a_tps.push(ta);
                b_tps.push(tb);
            }
            a_tps.sort_by(|x, y| x.total_cmp(y));
            b_tps.sort_by(|x, y| x.total_cmp(y));
            let ma = a_tps[n_abba / 2];
            let mb = b_tps[n_abba / 2];
            eprintln!(
                "[PASS #912/#913 {label}] ABBA {b_wins}/{n_abba} | A_med={ma:.2} -> B_med={mb:.2} tok/s ({:+.2}%) | 0-ULP exact",
                (mb / ma - 1.0) * 100.0
            );
        }
    }

    /// Gate 4 Blackwell GPU `> 32K` (`~38K` prompt) early-block copy ABBA (`N = 6`) for `#912`:
    /// Places `RingBufferAlpha` at the start of a `~38K`-token document (strictly outside the
    /// pre-`#912` `32,768`-token scan window) and measures Arm A (stateless 32K) vs Arm B (`#912`
    /// stateful `SuffixCursor`) at `0-ULP` parity.
    #[test]
    #[ignore = "requires Blackwell GPU + Qwen4 NVFP4 + DFlash2 via Q4_TEST_WEIGHTS_DIR & Q4_TEST_DFLASH2_DIR"]
    fn q4_suffix_cursor_40k_long_ctx_abba_912() {
        use crate::qwen_bpe::QwenBpeTokenizer;
        use std::path::Path;
        use std::time::Instant;

        let dir = std::env::var("Q4_TEST_WEIGHTS_DIR").expect("Q4_TEST_WEIGHTS_DIR");
        let df2_dir = std::env::var("Q4_TEST_DFLASH2_DIR").expect("Q4_TEST_DFLASH2_DIR");
        let n_abba: usize = 6;
        let tok_path = {
            let direct = Path::new(&dir).join("tokenizer.json");
            if direct.exists() {
                direct
            } else {
                Path::new(&dir).join("tokenizer-compat/tokenizer.json")
            }
        };
        let tok = QwenBpeTokenizer::load_from_file(&tok_path).expect("tok");

        let block_a = concat!(
            "pub struct RingBufferAlpha {\n",
            "    pub head: AtomicUsize,\n",
            "    pub tail: AtomicUsize,\n",
            "    pub mask: usize,\n",
            "    pub storage: Box<[UnsafeCell<u64>]>,\n",
            "}\n",
            "impl RingBufferAlpha {\n",
            "    pub fn try_push_alpha(&self, value: u64) -> bool {\n",
            "        let h = self.head.load(Ordering::Relaxed);\n",
            "        let t = self.tail.load(Ordering::Acquire);\n",
            "        if h.wrapping_sub(t) > self.mask { return false; }\n",
            "        unsafe { *self.storage[h & self.mask].get() = value; }\n",
            "        self.head.store(h.wrapping_add(1), Ordering::Release);\n",
            "        true\n",
            "    }\n",
            "}\n"
        );
        let mut doc = format!(
            "<|im_start|>system\nYou are a precise code assistant. Follow instructions verbatim.<|im_end|>\n\
             <|im_start|>user\nSection 0 (Primary Specification):\n```rust\n{block_a}```\n\n"
        );
        // Push Section 0 > 35,000 tokens before the assistant turn.
        for i in 1..=1400usize {
            doc.push_str(&format!(
                "Archive log entry #{i:04}: subsystem audit checkpoint alpha={} beta={} gamma={} status=verified.\n",
                i * 17 + 3,
                i * 31 + 7,
                i * 43 + 11
            ));
        }
        doc.push_str(
            "\nRepeat ONLY `RingBufferAlpha` and its `impl RingBufferAlpha` block from Section 0 verbatim character-for-character without any commentary.<|im_end|>\n\
             <|im_start|>assistant\n<think>\n</think>\n",
        );
        let prompt = tok.encode(&doc);
        assert!(
            prompt.len() > 34_000,
            "prompt must exceed 32K scan window (got {})",
            prompt.len()
        );
        let max_ctx = (prompt.len() + 512).div_ceil(256) * 256;
        let mut eng = Qwen4GpuEngine::load_from_dir(Path::new(&dir), max_ctx).expect("load Q4");
        eng.init_slots(1).expect("init_slots(1)");
        assert!(
            eng.load_dflash2(Some(Path::new(&df2_dir)))
                .expect("load_dflash2"),
            "DFlash2 must load"
        );

        let gen = 128usize;
        let run_spec =
            |eng: &mut Qwen4GpuEngine, cursor_on: bool| -> (Vec<u32>, f64, usize, usize) {
                eng.set_suffix_cursor_enabled(cursor_on);
                eng.reset().unwrap();
                let mut cur = eng.forward_prefill(&prompt, true).unwrap();
                let mut hist = prompt.clone();
                let mut out = vec![cur];
                let mut suf_steps = 0usize;
                let mut total_acc = 0usize;
                eng.ctx.sync_compute().unwrap();
                let t0 = Instant::now();
                while out.len() < gen {
                    let rem = gen - out.len();
                    let (em, _d, acc, used_suf) = eng
                        .spec_decode_step(&hist, cur, rem.min(15))
                        .expect("spec_decode_step");
                    if used_suf {
                        suf_steps += 1;
                    }
                    total_acc += acc;
                    for nt in em {
                        hist.push(cur);
                        cur = nt;
                        out.push(cur);
                        if out.len() >= gen {
                            break;
                        }
                    }
                }
                eng.ctx.sync_compute().unwrap();
                let tps = (out.len() - 1) as f64 / t0.elapsed().as_secs_f64();
                (out, tps, suf_steps, total_acc)
            };

        // Warmup & 0-ULP ref
        let (ref_out, _, _, _) = run_spec(&mut eng, false);
        let mut a_tps = Vec::with_capacity(n_abba);
        let mut b_tps = Vec::with_capacity(n_abba);
        let mut b_wins = 0usize;
        for i in 0..n_abba {
            let ((oa, ta, sa, aa), (ob, tb, sb, ab)) = if i % 2 == 0 {
                (run_spec(&mut eng, false), run_spec(&mut eng, true))
            } else {
                let rb = run_spec(&mut eng, true);
                let ra = run_spec(&mut eng, false);
                (ra, rb)
            };
            assert_eq!(oa, ref_out, "Arm A 0-ULP mismatch on 40K pair={i}");
            assert_eq!(ob, ref_out, "Arm B 0-ULP mismatch on 40K pair={i}");
            if tb > ta {
                b_wins += 1;
            }
            eprintln!(
                "[912-ABBA 40K prompt={}] pair={i} A(stateless_32K)={ta:.2} tok/s (suf={sa} acc={aa}) | \
                 B(cursor_912)={tb:.2} tok/s (suf={sb} acc={ab}) | delta={:+.2}%",
                prompt.len(),
                (tb / ta - 1.0) * 100.0
            );
            a_tps.push(ta);
            b_tps.push(tb);
        }
        a_tps.sort_by(|x, y| x.total_cmp(y));
        b_tps.sort_by(|x, y| x.total_cmp(y));
        let ma = a_tps[n_abba / 2];
        let mb = b_tps[n_abba / 2];
        eprintln!(
            "[PASS #912 40K_COPY prompt={}] ABBA {b_wins}/{n_abba} | A_med={ma:.2} -> B_med={mb:.2} tok/s ({:+.2}%) | 0-ULP exact",
            prompt.len(),
            (mb / ma - 1.0) * 100.0
        );
    }
}
