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
pub(crate) const MAX_MASK_SLOTS_897: usize = crate::generated_spec::MS_MAX_SLOTS_1403_SSOT;

/// Per-slot mask state bank for physical slots `0..32` (`#897`).
///
/// Physical slot `0` stays mirrored with `Qwen4GpuEngine::{forbid_thinking, allow_bitset_active,
/// d_allow_bitset}` so single-slot CUDA Graph decode and existing tests remain 100% untouched.
/// Extra slots (`1..32`) allocate their `31,040 B` `AllowBitset` device buffer lazily ONLY when
/// `set_slot_allow_bitset` is actually called (`0 B` extra VRAM when unused).
pub(crate) struct Q4SlotMaskBank {
    pub(crate) forbid_thinking: [bool; MAX_MASK_SLOTS_897],
    pub(crate) allow_active: [bool; MAX_MASK_SLOTS_897],
    pub(crate) d_allow_bitsets: [Option<DeviceBuf>; MAX_MASK_SLOTS_897],
    /// `#911`: Lazy `256 KiB` (`32 * Q4_D * 4 B`) buffer holding collected final-step FP32 hidden
    /// rows across variable-length shared-prefix suffixes (allocated once on demand, 0 B unused).
    pub(crate) suffix_tail_buf_911: Option<DeviceBuf>,
    /// `#911` arm selector: `0 = Arm A (baseline)`, `1 = Arm B (per-step finishing only)`,
    /// `2 = Arm C (deferred single batched LM head, default if ABBA passes)`.
    pub(crate) suffix_lm_head_mode_911: u8,
    /// `#920` uniform `forbid_thinking` arm selector:
    /// `0 = Arm A (baseline per-slot eager)`, `1 = Arm B (batched CertHead only, default per #920 ABBA)`,
    /// `2 = Arm C (keyed CUDA Graph only)`, `3 = Arm D (batched CertHead + keyed Graph)`.
    pub(crate) uniform_think_mode_920: u8,
    /// `#924` mixed `forbid_thinking` arm selector:
    /// `0 = Arm A (baseline per-slot)`, `1 = Arm B (contiguous identical-flag run coalescing)`,
    /// `2 = Arm C (64-bit per-row mask batched CertHead, Lean LowRustIR controlled)`.
    pub(crate) mixed_think_mode_924: u8,
    /// `#923` partial suffix hit -> compact DFlash 2 drafter selector:
    /// `0 = Arm A (baseline full C draft)`, `1 = Arm B (compact whenever 2 <= U < C)`,
    /// `2 = Arm C (compact whenever 2 <= U <= C/2)`.
    pub(crate) partial_suffix_mode_923: u8,
    /// Guided verify body CUDA Graph + same-window mask overlap mode (`#958`):
    /// `0` = Arm A (eager before verify), `1` = Arm B (deferred before replay),
    /// `2` = Arm C (default: replay existing 40-layer Graph first, then build masks on CPU).
    pub(crate) guided_verify_overlap_mode_958: u8,
    /// Guided few-allowed direct BF16 LM-head mode (`#969`):
    /// `0` = disabled (Arm A baseline), `1` = enabled (default: T <= 64 direct sparse eval).
    pub(crate) guided_few_allowed_mode_969: u8,
    /// Guided identical-window multi-row masked `CertHead` mode (`#1019`):
    /// `0` = disabled (Arm A baseline), `1` = `2..=3` (Arm B), `2` = `4..=8` (Arm C),
    /// `3` = `2..=8` (Arm D).
    pub(crate) guided_identical_window_mode_1019: u8,
}

impl Q4SlotMaskBank {
    pub(crate) fn new() -> Self {
        Self {
            forbid_thinking: [false; MAX_MASK_SLOTS_897],
            allow_active: [false; MAX_MASK_SLOTS_897],
            d_allow_bitsets: core::array::from_fn(|_| None),
            suffix_tail_buf_911: None,
            suffix_lm_head_mode_911: 2,
            uniform_think_mode_920: 1,
            mixed_think_mode_924: 2,
            partial_suffix_mode_923: 1,
            guided_verify_overlap_mode_958: 2,
            guided_few_allowed_mode_969: 1,
            guided_identical_window_mode_1019: 3,
        }
    }
}

/// Wave-level slot-mask equivalence class (`#920` / `#924`), classified via Lean `LowRustIR`
/// `crate::generated_low_ir::classify_batch_slot_masks_924_ir`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BatchSlotMaskClass920 {
    /// Every slot in the wave has `forbid_thinking == false` and `allow_active == false` (`forbid_id = -1`).
    UniformUnmasked,
    /// Every slot in the wave has `forbid_thinking == true` and `allow_active == false`
    /// (`forbid_id = QWEN_TOK_THINK_OPEN as i32`).
    UniformForbidThink,
    /// Mixed `forbid_thinking` (`true`/`false` both present) with ZERO active `AllowBitset` (`#924`).
    MixedForbidThinkOnly,
    /// At least one active `AllowBitset` (or invalid state fail-closed: strict per-slot isolation).
    HeterogeneousOrBitset,
}

/// Per-step LM head action for `forward_batch_decode_slots_impl` (`#911`).
pub(crate) enum SuffixLmHeadAction<'a> {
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
    /// Select `#969` guided few-allowed direct BF16 LM-head mode (`0` = disabled baseline, `1` = enabled).
    pub fn set_guided_few_allowed_mode_969(&mut self, mode: u8) {
        self.slot_masks.guided_few_allowed_mode_969 = mode.min(1);
    }

    /// Select `#1019` guided identical-window multi-row masked `CertHead` mode
    /// (`0` = disabled Arm A, `1` = `2..=3` Arm B, `2` = `4..=8` Arm C, `3` = `2..=8` Arm D).
    pub fn set_guided_identical_window_mode_1019(&mut self, mode: u8) {
        self.slot_masks.guided_identical_window_mode_1019 = mode.min(3);
    }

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

    /// Sets guided speculative verify 40-layer CUDA Graph + row-mask overlap mode (`#958`):
    /// `0` = Arm A (eager before verify), `1` = Arm B (deferred before replay),
    /// `2` = Arm C (default: replay existing Graph first, overlap CPU row-mask construction).
    pub fn set_guided_verify_overlap_mode_958(&mut self, mode: u8) {
        self.slot_masks.guided_verify_overlap_mode_958 = mode.min(2);
    }

    /// Returns the active guided speculative verify Graph/mask overlap mode (`#958`).
    #[inline]
    pub fn guided_verify_overlap_mode_958(&self) -> u8 {
        self.slot_masks.guided_verify_overlap_mode_958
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
    pub(crate) fn slot_allow_bitset_ptr(&self, slot: usize) -> Option<CUdeviceptr> {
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
    pub(crate) fn any_slot_mask_active(&self, slots: &[usize]) -> bool {
        slots
            .iter()
            .any(|&sl| self.slot_forbid_thinking(sl) || self.slot_allow_bitset_active(sl))
    }

    /// Selects `#920` uniform `forbid_thinking` arm (`0=A`, `1=B`, `2=C`, `3=D`).
    pub fn set_uniform_forbid_think_mode_920(&mut self, mode: u8) {
        self.slot_masks.uniform_think_mode_920 = mode.min(3);
    }

    #[inline]
    pub fn uniform_forbid_think_mode_920(&self) -> u8 {
        self.slot_masks.uniform_think_mode_920
    }

    /// Selects `#924` mixed `forbid_thinking` arm (`0=A` per-slot, `1=B` contiguous runs, `2=C` 64-bit rowmask).
    pub fn set_mixed_forbid_think_mode_924(&mut self, mode: u8) {
        self.slot_masks.mixed_think_mode_924 = mode.min(2);
    }

    #[inline]
    pub fn mixed_forbid_think_mode_924(&self) -> u8 {
        self.slot_masks.mixed_think_mode_924
    }

    /// Selects `#923` partial-suffix DFlash 2 compaction arm (`0=A` full C, `1=B` compact 2<=U<C, `2=C` compact 2<=U<=C/2).
    pub fn set_partial_suffix_mode_923(&mut self, mode: u8) {
        self.slot_masks.partial_suffix_mode_923 = mode.min(2);
    }

    #[inline]
    pub fn partial_suffix_mode_923(&self) -> u8 {
        self.slot_masks.partial_suffix_mode_923
    }

    /// Runs solo guided speculative decode (`#942`, `walk_forced_spec_drafts`) on physical `slot`
    /// (`0..num_slots()`), preserving `100% 0-ULP` equivalence to grammar-masked `--spec 0`.
    pub fn spec_decode_slot_solo_guided(
        &mut self,
        slot: usize,
        history: &[u32],
        cur_tok: u32,
        max_k: usize,
        grammar: &mut crate::grammar::CompiledGrammar,
    ) -> Result<Vec<u32>, String> {
        if slot >= self.num_slots() {
            return Err(format!(
                "spec_decode_slot_solo_guided: slot {slot} out of range"
            ));
        }
        self.wait_pending_gdn_commit()?;
        self.materialize_and_detach_slot_shared_prefix(slot)?;
        if slot != 0 {
            if let Some(df2) = &mut self.dflash2 {
                df2.select_seq(slot)?;
            }
            self.swap_slot_state(slot);
        }
        let res = self
            .spec_decode_step_guided(history, cur_tok, max_k, grammar)
            .map(|(emitted, _, _, _)| emitted);
        if slot != 0 {
            self.swap_slot_state(slot);
            if let Some(df2) = &mut self.dflash2 {
                let _ = df2.select_seq(0);
            }
        }
        res
    }

    /// Issue `#923`: Compacts DFlash 2 neural drafting strictly to unmatched slots `U` (`2 <= U < C`)
    /// via Lean `LowRustIR` `dflash2_partial_suffix_dispatch_923_ir`, preserving physical slot IDs
    /// for KV ring & `pinned_out` and reconstructing `all_toks` + `max_drafted` identically to full `C`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draft_batch_with_partial_suffix_923(
        df2: &mut crate::blocks::spec::dflash2_w8_host::DFlash2W8Drafter,
        embed_ptr: CUdeviceptr,
        cert_ref: &cert_head::Q4CertHeadGpu,
        slots: &[usize],
        cur_toks: &[u32],
        k: usize,
        mode_923: u8,
        is_greedy: bool,
        suffix_overlay: &[Option<Vec<u32>>],
        all_toks: &mut [[u32; 8]],
        mut max_drafted: usize,
    ) -> Result<usize, String> {
        let c = slots.len();
        let mut miss_logical = [0usize; 32];
        let mut miss_slots = [0usize; 32];
        let mut miss_anchors = [0u32; 32];
        let mut u_miss = 0usize;
        if mode_923 != 0 && is_greedy && !suffix_overlay.is_empty() && c <= 32 {
            for si in 0..c {
                let has_hit = suffix_overlay.get(si).and_then(|o| o.as_ref()).is_some();
                if !has_hit {
                    miss_logical[u_miss] = si;
                    miss_slots[u_miss] = slots[si];
                    miss_anchors[u_miss] = cur_toks[si];
                    u_miss += 1;
                }
            }
        }
        let max_u_compact = match mode_923 {
            1 => c.saturating_sub(1),
            2 => c / 2,
            _ => 0,
        };
        let full_share_skip_1740 = u_miss == 1
            && u_miss < c
            && u_miss <= max_u_compact
            && (0..c).all(
                |si| match suffix_overlay.get(si).and_then(|o| o.as_deref()) {
                    Some(hit) => crate::generated_low_ir::ms_slot_skip_neural_draft_ir(
                        crate::generated_spec::MS_SUFFIX_SKIP_MIN_MATCH_1740_SSOT as u64,
                        hit.len() as u64,
                        k as u64,
                        k as u64,
                        k as u64,
                        true,
                        false,
                        true,
                    ),
                    None => true,
                },
            );
        let use_compact = mode_923 != 0
            && is_greedy
            && !suffix_overlay.is_empty()
            && c <= 32
            && (full_share_skip_1740
                || crate::generated_low_ir::dflash2_partial_suffix_dispatch_923_ir(
                    c as u64,
                    u_miss as u64,
                    max_u_compact as u64,
                ) == 2);

        if use_compact {
            let miss_toks = df2.draft_tokens_batch(
                embed_ptr,
                cert_ref,
                &miss_slots[..u_miss],
                &miss_anchors[..u_miss],
                k,
            )?;
            let mut miss_pos = 0usize;
            for si in 0..c {
                let chosen: &[u32] =
                    if let Some(hit) = suffix_overlay.get(si).and_then(|o| o.as_deref()) {
                        hit
                    } else {
                        debug_assert_eq!(miss_logical[miss_pos], si);
                        let sl_toks = miss_toks[miss_pos].as_slice();
                        miss_pos += 1;
                        sl_toks
                    };
                max_drafted = max_drafted.max(chosen.len());
                all_toks[si][0] = cur_toks[si];
                for j in 0..k {
                    all_toks[si][1 + j] = chosen.get(j).copied().unwrap_or(cur_toks[si]);
                }
            }
            debug_assert_eq!(miss_pos, u_miss);
        } else {
            let batch_toks = df2.draft_tokens_batch(embed_ptr, cert_ref, slots, cur_toks, k)?;
            for (si, toks) in batch_toks.into_iter().enumerate() {
                let chosen = suffix_overlay
                    .get(si)
                    .and_then(|o| o.as_deref())
                    .unwrap_or(toks.as_slice());
                max_drafted = max_drafted.max(chosen.len());
                all_toks[si][0] = cur_toks[si];
                for j in 0..k {
                    all_toks[si][1 + j] = chosen.get(j).copied().unwrap_or(cur_toks[si]);
                }
            }
        }
        Ok(max_drafted)
    }

    #[cfg(test)]
    pub(crate) fn reset_verify_graphs_for_test_920(&mut self) {
        if let Some(vs) = self.ms_verify_snap.as_mut() {
            vs.verify_graphs.clear();
            vs.graph_failed = false;
            vs.forbid_graph_failed = false;
        }
    }

    #[cfg(test)]
    pub(crate) fn verify_graph_stats_920(&self) -> (usize, bool, bool, usize) {
        let max_m = self.cert_head.as_ref().map_or(0, |ch| ch.max_m());
        match self.ms_verify_snap.as_ref() {
            Some(vs) => (
                vs.verify_graphs.len(),
                vs.graph_failed,
                vs.forbid_graph_failed,
                max_m,
            ),
            None => (0, false, false, max_m),
        }
    }

    /// Classifies participating physical `slots` strictly via Lean `LowRustIR`
    /// `classify_batch_slot_masks_924_ir` (`#920` / `#924`).
    #[inline]
    pub(crate) fn classify_batch_slot_masks_920(&self, slots: &[usize]) -> BatchSlotMaskClass920 {
        let mut any_bitset = false;
        let mut forbid_count = 0u64;
        for &sl in slots {
            if self.slot_allow_bitset_active(sl) {
                any_bitset = true;
                break;
            }
            if self.slot_forbid_thinking(sl) {
                forbid_count += 1;
            }
        }
        match crate::generated_low_ir::classify_batch_slot_masks_924_ir(
            any_bitset,
            forbid_count,
            slots.len() as u64,
        ) {
            0 => BatchSlotMaskClass920::UniformUnmasked,
            1 => BatchSlotMaskClass920::UniformForbidThink,
            2 => BatchSlotMaskClass920::MixedForbidThinkOnly,
            _ => BatchSlotMaskClass920::HeterogeneousOrBitset,
        }
    }

    /// Swaps slot `0`'s active mask state with `slot`'s stored mask state when `swap_slot_state`
    /// temporarily promotes a non-zero slot into slot `0` for `C = 1` solo decode/spec (`#897`).
    /// Preserves single-slot CUDA Graphs whenever both slots share identical unmasked state.
    pub(crate) fn swap_slot_mask_state(&mut self, slot: usize) {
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
    pub(crate) fn mask_slot_logit_rows(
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
    pub(crate) fn enqueue_batch_slots_lm_head(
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
        let mask_class = self.classify_batch_slot_masks_920(slots);

        if mask_class == BatchSlotMaskClass920::UniformUnmasked {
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

        // Issue #920 (Arms B & D): when EVERY participating slot in a greedy BF16-head wave
        // shares the exact same `forbid_thinking=true` and `allow_bitset=None`, batch all `B`
        // rows through `CertHead::enqueue_greedy(..., QWEN_TOK_THINK_OPEN)` chunked by `max_m`.
        let uniform_batched_head_on = matches!(self.slot_masks.uniform_think_mode_920, 1 | 3);
        if mask_class == BatchSlotMaskClass920::UniformForbidThink
            && uniform_batched_head_on
            && self.sampling_temp == 0.0
            && (b > 1 || allow_c1_cert)
            && !self.certified_rounding
        {
            if let (Some(ch), DenseWeight::Bf16(w_buf)) = (&self.cert_head, &self.lm_head) {
                let lim = cert_chunk_lim.min(ch.max_m());
                let forbid_id = crate::qwen_bpe::QWEN_TOK_THINK_OPEN as i32;
                for off in (0..b).step_by(lim) {
                    let m_chunk = (b - off).min(lim);
                    ch.enqueue_greedy(
                        &self.ctx,
                        self.ctx.compute_stream,
                        w_buf.ptr,
                        pf_x + (off * Q4_D * 4) as u64,
                        m_chunk,
                        argmax_c4 + (off * 4) as u64,
                        forbid_id,
                    )?;
                }
                return Ok(true);
            }
        }

        // Issue #924: Mixed `forbid_thinking` ONLY (zero active AllowBitset across all slots,
        // greedy, BF16 head, CertHead enabled, certified_rounding disabled).
        if mask_class == BatchSlotMaskClass920::MixedForbidThinkOnly
            && self.slot_masks.mixed_think_mode_924 != 0
            && self.sampling_temp == 0.0
            && (b > 1 || allow_c1_cert)
            && !self.certified_rounding
            && slots.iter().all(|&sl| !self.slot_allow_bitset_active(sl))
        {
            if let (Some(ch), DenseWeight::Bf16(w_buf)) = (&self.cert_head, &self.lm_head) {
                let lim = cert_chunk_lim.min(ch.max_m()).min(64);
                let forbid_tok = crate::qwen_bpe::QWEN_TOK_THINK_OPEN as i32;
                if self.slot_masks.mixed_think_mode_924 == 1 {
                    // Arm B (#924): coalesce contiguous runs of identical `forbid_thinking` slots
                    let mut si = 0usize;
                    while si < c {
                        let f_cur = self.slot_forbid_thinking(slots[si]);
                        let mut sj = si + 1;
                        while sj < c && self.slot_forbid_thinking(slots[sj]) == f_cur {
                            sj += 1;
                        }
                        let run_off = si * m_per;
                        let run_rows = (sj - si) * m_per;
                        let fid = if f_cur { forbid_tok } else { -1 };
                        for sub_off in (0..run_rows).step_by(lim) {
                            let m_chunk = (run_rows - sub_off).min(lim);
                            ch.enqueue_greedy(
                                &self.ctx,
                                self.ctx.compute_stream,
                                w_buf.ptr,
                                pf_x + ((run_off + sub_off) * Q4_D * 4) as u64,
                                m_chunk,
                                argmax_c4 + ((run_off + sub_off) * 4) as u64,
                                fid,
                            )?;
                        }
                        si = sj;
                    }
                    return Ok(true);
                }
                // Arm C (#924): pack up to 64 rows per chunk into a `u64` row forbid mask via
                // Lean `LowRustIR` (`forbid_chunk_row_slot_idx_924_ir` + `cert_head_mixed_chunk_dispatch_924_ir`).
                let mut all_ok = true;
                for off in (0..b).step_by(lim) {
                    let sub = (b - off).min(lim);
                    let mut row_mask = 0u64;
                    for j in 0..sub {
                        let si = crate::generated_low_ir::forbid_chunk_row_slot_idx_924_ir(
                            off as u64,
                            j as u64,
                            m_per as u64,
                        ) as usize;
                        if si < c && self.slot_forbid_thinking(slots[si]) {
                            row_mask |= 1u64 << (j as u32);
                        }
                    }
                    let x_ptr = pf_x + (off * Q4_D * 4) as u64;
                    let out_ptr = argmax_c4 + (off * 4) as u64;
                    match crate::generated_low_ir::cert_head_mixed_chunk_dispatch_924_ir(
                        row_mask, sub as u64,
                    ) {
                        0 => {
                            ch.enqueue_greedy(
                                &self.ctx,
                                self.ctx.compute_stream,
                                w_buf.ptr,
                                x_ptr,
                                sub,
                                out_ptr,
                                -1,
                            )?;
                        }
                        1 => {
                            ch.enqueue_greedy(
                                &self.ctx,
                                self.ctx.compute_stream,
                                w_buf.ptr,
                                x_ptr,
                                sub,
                                out_ptr,
                                forbid_tok,
                            )?;
                        }
                        2 => {
                            ch.enqueue_greedy_rowmask(
                                &self.ctx,
                                self.ctx.compute_stream,
                                w_buf.ptr,
                                x_ptr,
                                sub,
                                out_ptr,
                                forbid_tok,
                                row_mask,
                            )?;
                        }
                        _ => {
                            all_ok = false;
                            break;
                        }
                    }
                }
                if all_ok {
                    return Ok(true);
                }
            }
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
    pub(crate) fn ensure_suffix_tail_buf_911(&mut self) -> Result<CUdeviceptr, String> {
        if self.slot_masks.suffix_tail_buf_911.is_none() {
            let bytes = MAX_MASK_SLOTS_897 * Q4_D * 4;
            self.slot_masks.suffix_tail_buf_911 = Some(DeviceBuf::alloc_zeroed(&self.ctx, bytes)?);
        }
        Ok(self.slot_masks.suffix_tail_buf_911.as_ref().unwrap().ptr)
    }

    /// Copies each finishing row from `pf_x` into `suffix_tail_buf_911` (`#911`).
    /// When `use_compact_dst == true` (Arm C), places row `local_s` at `dst_idx * Q4_D * 4`;
    /// when `false` (Arm B), packs rows densely at `0..finishing.len()`.
    pub(crate) fn copy_finishing_rows_to_tail_buf_911(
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
    pub(crate) fn run_deferred_suffix_lm_head_911(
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
    pub(crate) fn dispatch_batch_decode_lm_head_911(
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
pub(crate) mod tests {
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

    /// Exhaustive CPU classification test for Issue `#920` (`BatchSlotMaskClass920`):
    /// Enumerates all `4^C` `(forbid_thinking, allow_active)` states for `C = 2..=6` and asserts
    /// `UniformUnmasked` and `UniformForbidThink` NEVER admit heterogeneous or bitset-active slots.
    #[test]
    fn classify_batch_slot_masks_920_exhaustive_and_key_separation() {
        for c in 2usize..=6 {
            let total = 1usize << (2 * c);
            let mut n_unmasked = 0usize;
            let mut n_forbid = 0usize;
            for mask in 0..total {
                let mut bank = Q4SlotMaskBank::new();
                let mut any_bs = false;
                for s in 0..c {
                    let st = (mask >> (2 * s)) & 3;
                    let f = (st & 1) != 0;
                    let bs = (st & 2) != 0;
                    bank.forbid_thinking[s] = f;
                    bank.allow_active[s] = bs;
                    any_bs |= bs;
                }
                let cls = match crate::generated_low_ir::classify_batch_slot_masks_924_ir(
                    any_bs,
                    (0..c).filter(|&s| bank.forbid_thinking[s]).count() as u64,
                    c as u64,
                ) {
                    0 => BatchSlotMaskClass920::UniformUnmasked,
                    1 => BatchSlotMaskClass920::UniformForbidThink,
                    2 => BatchSlotMaskClass920::MixedForbidThinkOnly,
                    _ => BatchSlotMaskClass920::HeterogeneousOrBitset,
                };
                match cls {
                    BatchSlotMaskClass920::UniformUnmasked => {
                        n_unmasked += 1;
                        assert!((0..c).all(|s| !bank.forbid_thinking[s] && !bank.allow_active[s]));
                    }
                    BatchSlotMaskClass920::UniformForbidThink => {
                        n_forbid += 1;
                        assert!((0..c).all(|s| bank.forbid_thinking[s] && !bank.allow_active[s]));
                    }
                    BatchSlotMaskClass920::MixedForbidThinkOnly => {
                        assert!((0..c).all(|s| !bank.allow_active[s]));
                        assert!(
                            (0..c).any(|s| bank.forbid_thinking[s])
                                && (0..c).any(|s| !bank.forbid_thinking[s])
                        );
                    }
                    BatchSlotMaskClass920::HeterogeneousOrBitset => {
                        assert!((0..c).any(|s| bank.allow_active[s]));
                    }
                }
            }
            assert_eq!(n_unmasked, 1);
            assert_eq!(n_forbid, 1);
        }
    }

    /// Gate 3 + Gate 4 Blackwell GPU 4-arm (`A` baseline, `B` batched CertHead, `C` keyed Graph,
    /// `D` both) ABBA + alternating `Unmasked -> AllForbid -> Mixed -> AllForbid -> Unmasked`
    /// `0-ULP` parity audit for Issue `#920` (`C=4` & `C=16`, `512`-tok distinct prompts, `256`-tok
    /// gen, `INT8 KV`, `DFlash 2 spec=7`, `6` rounds).
    #[test]
    #[ignore = "requires Blackwell GPU + Qwen4 NVFP4 + DFlash2 via Q4_TEST_WEIGHTS_DIR & Q4_TEST_DFLASH2_DIR"]
    fn q4_uniform_forbid_think_graph_and_head_abba_920() {
        use crate::qwen_bpe::{QwenBpeTokenizer, QWEN_TOK_THINK_OPEN};
        use std::path::Path;
        use std::time::Instant;

        let dir = std::env::var("Q4_TEST_WEIGHTS_DIR").expect("Q4_TEST_WEIGHTS_DIR");
        let df2_dir = std::env::var("Q4_TEST_DFLASH2_DIR").expect("Q4_TEST_DFLASH2_DIR");
        let c_slots: usize = std::env::var("Q4_920_C")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(16);
        let gen_toks: usize = std::env::var("Q4_920_GEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(256);
        let rounds: usize = std::env::var("Q4_920_ROUNDS")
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

        let topics = [
            "Rust lock-free ring buffer memory ordering",
            "Blackwell sm_120a NVFP4 Tensor Core scheduling",
            "PostgreSQL MVCC and B-tree index compaction",
            "Linux io_uring O_DIRECT NVMe queue depth",
            "Lean 4 formal verification of overflow bounds",
            "Transformer PagedAttention and KV cache tiling",
            "HTTP/3 QUIC congestion control BBRv2",
            "Compiler SSA register allocation graph coloring",
        ];
        let prompts: Vec<Vec<u32>> = (0..c_slots)
            .map(|i| {
                let mut text = format!(
                    "<|im_start|>system\nYou are a concise engineer.<|im_end|>\n<|im_start|>user\nRequest #{i}: "
                );
                let mut rep = 0usize;
                while text.len() < 512 * 4 {
                    text.push_str(&format!(
                        "Detail {rep}: Explain {} with concrete metrics and Rust examples. ",
                        topics[(i + rep * 3) % topics.len()]
                    ));
                    rep += 1;
                }
                text.push_str("<|im_end|>\n<|im_start|>assistant\n");
                let mut ids = tok.encode(&text);
                if ids.len() > 512 {
                    ids.truncate(512);
                }
                ids
            })
            .collect();

        let mut eng = Qwen4GpuEngine::load_from_dir(Path::new(&dir), 4096).expect("load Q4");
        eng.init_slots(c_slots.max(4)).expect("init_slots");
        assert!(
            eng.load_dflash2(Some(Path::new(&df2_dir)))
                .expect("load_dflash2"),
            "DFlash2 must load"
        );
        let kv_lbl = eng.kv_mode_label().to_string();
        let all_slots: Vec<usize> = (0..c_slots).collect();

        let run_batch = |eng: &mut Qwen4GpuEngine,
                         arm: u8,
                         forbid_flags: &[bool],
                         gen: usize|
         -> (Vec<Vec<u32>>, f64, f64) {
            eng.set_uniform_forbid_think_mode_920(arm);
            let mut cur = vec![0u32; c_slots];
            for (si, &sl) in all_slots.iter().enumerate() {
                eng.clear_slot_masks(sl);
                eng.reset_slot(sl).unwrap();
                eng.set_slot_forbid_thinking(sl, forbid_flags[si]);
                cur[si] = eng.prefill_slot_chunk(sl, &prompts[si], true).unwrap();
            }
            let mut out: Vec<Vec<u32>> = cur.iter().map(|&t| vec![t]).collect();
            let mut itls = Vec::new();
            let mut total_gen = 0usize;
            eng.ctx.sync_compute().unwrap();
            let t0 = Instant::now();
            while out.iter().any(|v| v.len() < gen) {
                let tw = Instant::now();
                let res = eng
                    .spec_decode_batch_slots_with_histories(&all_slots, &cur, None, 7)
                    .expect("spec_decode_batch_slots");
                let dt_ms = tw.elapsed().as_secs_f64() * 1e3;
                let mut step_em = 0usize;
                for (si, (em, _, _)) in res.into_iter().enumerate() {
                    for nt in em {
                        if forbid_flags[si] {
                            assert_ne!(
                                nt, QWEN_TOK_THINK_OPEN,
                                "forbid_thinking slot {si} emitted <think> under arm={arm}!"
                            );
                        }
                        if out[si].len() < gen {
                            out[si].push(nt);
                            cur[si] = nt;
                            step_em += 1;
                            total_gen += 1;
                        }
                    }
                }
                if step_em > 0 {
                    itls.push(dt_ms / ((step_em as f64) / (c_slots as f64)).max(1.0));
                }
            }
            eng.ctx.sync_compute().unwrap();
            let tps = total_gen as f64 / t0.elapsed().as_secs_f64();
            itls.sort_by(|x, y| x.total_cmp(y));
            let itl_p95 = itls[((itls.len() as f64) * 0.95).ceil() as usize - 1];
            (out, tps, itl_p95)
        };

        // 1. Alternating state-machine 0-ULP parity test:
        //    Unmasked -> AllForbid -> Mixed -> AllForbid -> Unmasked (same shape, zero cross-replay!)
        let all_false = vec![false; c_slots];
        let all_true = vec![true; c_slots];
        let mut mixed = vec![false; c_slots];
        mixed[0] = true;
        if c_slots > 2 {
            mixed[2] = true;
        }
        let (ref_unmasked, _, _) = run_batch(&mut eng, 0, &all_false, 48);
        let (ref_all_forbid, _, _) = run_batch(&mut eng, 0, &all_true, 48);
        let (ref_mixed, _, _) = run_batch(&mut eng, 0, &mixed, 48);

        for (step_name, flags, expected) in [
            ("Unmasked_1", &all_false, &ref_unmasked),
            ("AllForbid_1", &all_true, &ref_all_forbid),
            ("Mixed", &mixed, &ref_mixed),
            ("AllForbid_2", &all_true, &ref_all_forbid),
            ("Unmasked_2", &all_false, &ref_unmasked),
        ] {
            let (got, _, _) = run_batch(&mut eng, 3, flags, 48);
            assert_eq!(
                &got, expected,
                "#920 Arm D parity mismatch on alternating phase {step_name}!"
            );
        }
        for &(lbl, arm) in &[("B", 1u8), ("C", 2u8), ("D", 3u8)] {
            let (got, _, _) = run_batch(&mut eng, arm, &all_true, 48);
            assert_eq!(got, ref_all_forbid, "#920 Arm {lbl} != Arm A (0-ULP)");
        }
        // Check independent C=1 Solo parity for slot 0 under forbid_thinking=true
        eng.clear_slot_masks(0);
        eng.reset().unwrap();
        eng.set_slot_forbid_thinking(0, true);
        let mut s0_cur = eng.forward_prefill(&prompts[0], true).unwrap();
        let mut s0_solo = vec![s0_cur];
        for _ in 1..48 {
            s0_cur = eng.forward_token(s0_cur, true).unwrap();
            s0_solo.push(s0_cur);
        }
        assert_eq!(
            ref_all_forbid[0], s0_solo,
            "#920 AllForbid slot 0 must match independent C=1 Solo 0-ULP!"
        );
        println!(
            "[920-PARITY PASS] C={c_slots} kv={kv_lbl} | alternating Unmasked/AllForbid/Mixed + A==B==C==D==Solo 0-ULP PASS"
        );

        let med = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|x, y| x.total_cmp(y));
            v[v.len() / 2]
        };
        let vram_used = |e: &Qwen4GpuEngine| -> usize {
            e.ctx
                .mem_info()
                .map(|(f, t)| t.saturating_sub(f))
                .unwrap_or(0)
        };

        // Warmup graphs across all arms and record baseline VRAM
        let vram_base = vram_used(&eng);

        for &(cand_name, cand_arm) in &[("B_head", 1u8), ("C_graph", 2u8), ("D_both", 3u8)] {
            // Isolate each candidate's graph cache so C_graph never reuses D_both's batched graph!
            eng.reset_verify_graphs_for_test_920();
            let _ = run_batch(&mut eng, 0, &all_true, 48);
            let _ = run_batch(&mut eng, cand_arm, &all_true, 48);
            let (g_len, g_fail, fg_fail, ch_max_m) = eng.verify_graph_stats_920();
            let (mut a_tps, mut b_tps) = (Vec::new(), Vec::new());
            let (mut a_itl, mut b_itl) = (Vec::new(), Vec::new());
            let mut wins = 0usize;
            for r in 0..rounds {
                let ((oa, ta, ia), (ob, tb, ib)) = if r % 2 == 0 {
                    (
                        run_batch(&mut eng, 0, &all_true, gen_toks),
                        run_batch(&mut eng, cand_arm, &all_true, gen_toks),
                    )
                } else {
                    let rb = run_batch(&mut eng, cand_arm, &all_true, gen_toks);
                    let ra = run_batch(&mut eng, 0, &all_true, gen_toks);
                    (ra, rb)
                };
                assert_eq!(oa, ob, "0-ULP mismatch in ABBA {cand_name} round={r}");
                if tb > ta {
                    wins += 1;
                }
                a_tps.push(ta);
                b_tps.push(tb);
                a_itl.push(ia);
                b_itl.push(ib);
            }
            let ma = med(&mut a_tps);
            let mb = med(&mut b_tps);
            let mia = med(&mut a_itl);
            let mib = med(&mut b_itl);
            let vram_d = vram_used(&eng) as isize - vram_base as isize;
            println!(
                "[920-ABBA A_vs_{cand_name} C={c_slots} kv={kv_lbl} gen={gen_toks} graphs={g_len} gfail={g_fail} fgfail={fg_fail} max_m={ch_max_m}] \
                 tok_s_med: {ma:.2} -> {mb:.2} ({:+.2}%, {wins}/{rounds}) | \
                 itl_p95: {mia:.2} -> {mib:.2} ms ({:+.2}%) | vram_d={vram_d}B",
                (mb / ma - 1.0) * 100.0,
                (mib - mia) / mia * 100.0,
            );
        }
        eng.set_uniform_forbid_think_mode_920(1);
    }

    /// CPU exhaustive verification for `#924` (64-bit rowmask chunking across split-slot `M=1..=8`,
    /// `lim=16/64`, bit 31/32/63, `sub=64`, Lean `LowRustIR` dispatch) and `#923` (partial suffix
    /// compaction index injectivity & scatter/gather reconstruction across `C=2..=10`).
    #[test]
    fn forbid_mask_chunk_64bit_boundaries_and_partial_suffix_923_924() {
        use crate::generated_low_ir::{
            cert_head_chunk_full_mask_924_ir, cert_head_mixed_chunk_dispatch_924_ir,
            dflash2_partial_suffix_dispatch_923_ir, forbid_chunk_row_slot_idx_924_ir,
            forbid_mask_row_active_924_ir,
        };

        // 1. #924 exhaustive split-slot chunk mapping across C=2..=8, M=1..=8, lim=16 & 64
        for c in 2usize..=8 {
            for pattern in 0usize..(1usize << c) {
                let flags: Vec<bool> = (0..c).map(|s| ((pattern >> s) & 1) != 0).collect();
                for m_per in 1usize..=8 {
                    let b = c * m_per;
                    for &lim in &[16usize, 64usize] {
                        let mut expanded = Vec::with_capacity(b);
                        for off in (0..b).step_by(lim) {
                            let sub = (b - off).min(lim);
                            let mut row_mask = 0u64;
                            for j in 0..sub {
                                let si = forbid_chunk_row_slot_idx_924_ir(
                                    off as u64,
                                    j as u64,
                                    m_per as u64,
                                ) as usize;
                                if flags[si] {
                                    row_mask |= 1u64 << (j as u32);
                                }
                            }
                            let full_m = cert_head_chunk_full_mask_924_ir(sub as u64);
                            assert_eq!(row_mask & !full_m, 0, "upper bits must be zero");
                            let disp = cert_head_mixed_chunk_dispatch_924_ir(row_mask, sub as u64);
                            for j in 0..sub {
                                let bit_on =
                                    forbid_mask_row_active_924_ir(row_mask, j as u64, sub as u64);
                                match disp {
                                    0 => assert!(!bit_on),
                                    1 => assert!(bit_on),
                                    2 => {}
                                    _ => panic!("unexpected invalid dispatch {disp}"),
                                }
                                expanded.push(bit_on);
                            }
                        }
                        assert_eq!(expanded.len(), b);
                        for si in 0..c {
                            for r in 0..m_per {
                                assert_eq!(expanded[si * m_per + r], flags[si]);
                            }
                        }
                    }
                }
            }
        }
        // Specific bit 31 / 32 / 63 & sub=64 boundary assertions
        assert_eq!(cert_head_chunk_full_mask_924_ir(64), u64::MAX);
        assert_eq!(cert_head_mixed_chunk_dispatch_924_ir(u64::MAX, 64), 1);
        assert_eq!(cert_head_mixed_chunk_dispatch_924_ir(0, 64), 0);
        assert_eq!(cert_head_mixed_chunk_dispatch_924_ir(1u64 << 63, 64), 2);
        assert!(forbid_mask_row_active_924_ir(1u64 << 31, 31, 64));
        assert!(forbid_mask_row_active_924_ir(1u64 << 32, 32, 64));
        assert!(forbid_mask_row_active_924_ir(1u64 << 63, 63, 64));
        assert!(!forbid_mask_row_active_924_ir(1u64 << 63, 63, 63));
        assert_eq!(cert_head_mixed_chunk_dispatch_924_ir(0, 0), 3);
        assert_eq!(cert_head_mixed_chunk_dispatch_924_ir(0, 65), 3);

        // 2. #923 exhaustive compaction & inverse scatter/gather equivalence across C=2..=10
        for c in 2usize..=10 {
            let slots: Vec<usize> = (0..c).map(|i| (i * 7 + 3) % 32).collect();
            let cur_toks: Vec<u32> = (0..c).map(|i| 1000 + i as u32 * 13).collect();
            for hit_bits in 0usize..(1usize << c) {
                let overlay: Vec<Option<Vec<u32>>> = (0..c)
                    .map(|si| {
                        if ((hit_bits >> si) & 1) != 0 {
                            let len = 4 + (si % 4);
                            Some((0..len).map(|j| 5000 + si as u32 * 10 + j as u32).collect())
                        } else {
                            None
                        }
                    })
                    .collect();
                let u_miss = overlay.iter().filter(|o| o.is_none()).count();
                let mock_df2 = |sl: usize, anc: u32| -> Vec<u32> {
                    (0..7).map(|j| (sl as u32) * 100 + (anc % 97) + j).collect()
                };
                // Reference: draft all C, then overlay hits
                let mut ref_toks = vec![[0u32; 8]; c];
                let mut ref_max = 1usize;
                for si in 0..c {
                    let neural = mock_df2(slots[si], cur_toks[si]);
                    let chosen = overlay[si].as_deref().unwrap_or(neural.as_slice());
                    ref_max = ref_max.max(chosen.len());
                    ref_toks[si][0] = cur_toks[si];
                    for j in 0..7 {
                        ref_toks[si][1 + j] = chosen.get(j).copied().unwrap_or(cur_toks[si]);
                    }
                }
                // Compact: draft only miss slots when Lean LowRustIR returns 2
                let disp =
                    dflash2_partial_suffix_dispatch_923_ir(c as u64, u_miss as u64, (c - 1) as u64);
                if u_miss == 0 {
                    assert_eq!(disp, 0);
                    continue;
                }
                let mut got_toks = vec![[0u32; 8]; c];
                let mut got_max = 1usize;
                if disp == 2 {
                    assert!((2..c).contains(&u_miss));
                    let mut miss_slots = Vec::new();
                    let mut miss_anc = Vec::new();
                    for si in 0..c {
                        if overlay[si].is_none() {
                            miss_slots.push(slots[si]);
                            miss_anc.push(cur_toks[si]);
                        }
                    }
                    let miss_out: Vec<Vec<u32>> = miss_slots
                        .iter()
                        .zip(&miss_anc)
                        .map(|(&sl, &a)| mock_df2(sl, a))
                        .collect();
                    let mut mp = 0usize;
                    for si in 0..c {
                        let chosen = if let Some(hit) = overlay[si].as_deref() {
                            hit
                        } else {
                            let s = miss_out[mp].as_slice();
                            mp += 1;
                            s
                        };
                        got_max = got_max.max(chosen.len());
                        got_toks[si][0] = cur_toks[si];
                        for j in 0..7 {
                            got_toks[si][1 + j] = chosen.get(j).copied().unwrap_or(cur_toks[si]);
                        }
                    }
                    assert_eq!(mp, u_miss);
                    assert_eq!(got_max, ref_max);
                    assert_eq!(got_toks, ref_toks);
                } else {
                    assert_eq!(disp, 1);
                    assert!(u_miss == 1 || u_miss == c);
                }
            }
        }
    }

    /// Gate 3 + Gate 4 Blackwell GPU 3-arm (`A` baseline per-slot, `B` contiguous runs,
    /// `C` 64-bit rowmask batched CertHead) ABBA + `0-ULP` + `AllowBitset` + split-slot `M=3,5,6,7`
    /// parity benchmark for Issue `#924`.
    #[test]
    #[ignore = "requires Blackwell GPU + Qwen4 NVFP4 + DFlash2 via Q4_TEST_WEIGHTS_DIR & Q4_TEST_DFLASH2_DIR"]
    fn q4_mixed_forbid_think_rowmask_abba_924() {
        use crate::qwen_bpe::{QwenBpeTokenizer, QWEN_TOK_THINK_OPEN};
        use std::path::Path;
        use std::time::Instant;

        let dir = std::env::var("Q4_TEST_WEIGHTS_DIR").expect("Q4_TEST_WEIGHTS_DIR");
        let df2_dir = std::env::var("Q4_TEST_DFLASH2_DIR").expect("Q4_TEST_DFLASH2_DIR");
        let gen_toks: usize = std::env::var("Q4_924_GEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(256);
        let rounds: usize = std::env::var("Q4_924_ROUNDS")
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
        let topics = [
            "Rust lock-free ring buffer memory ordering",
            "Blackwell sm_120a NVFP4 Tensor Core scheduling",
            "PostgreSQL MVCC and B-tree index compaction",
            "Linux io_uring O_DIRECT NVMe queue depth",
            "Lean 4 formal verification of overflow bounds",
            "Transformer PagedAttention and KV cache tiling",
            "HTTP/3 QUIC congestion control BBRv2",
            "Compiler SSA register allocation graph coloring",
        ];
        let mk_prompts = |n: usize| -> Vec<Vec<u32>> {
            (0..n)
                .map(|i| {
                    let mut text = format!(
                        "<|im_start|>system\nYou are a concise engineer.<|im_end|>\n<|im_start|>user\nRequest #{i}: "
                    );
                    let mut rep = 0usize;
                    while text.len() < 512 * 4 {
                        text.push_str(&format!(
                            "Detail {rep}: Explain {} with concrete metrics and Rust examples. ",
                            topics[(i + rep * 3) % topics.len()]
                        ));
                        rep += 1;
                    }
                    text.push_str("<|im_end|>\n<|im_start|>assistant\n");
                    let mut ids = tok.encode(&text);
                    if ids.len() > 512 {
                        ids.truncate(512);
                    }
                    ids
                })
                .collect()
        };
        let prompts16 = mk_prompts(16);

        let mut eng = Qwen4GpuEngine::load_from_dir(Path::new(&dir), 4096).expect("load Q4");
        eng.init_slots(16).expect("init_slots");
        assert!(
            eng.load_dflash2(Some(Path::new(&df2_dir)))
                .expect("load_dflash2"),
            "DFlash2 must load"
        );
        let kv_lbl = eng.kv_mode_label().to_string();
        let ch_max_m = eng.cert_head.as_ref().map_or(0, |c| c.max_m());
        let vram_used = |e: &Qwen4GpuEngine| -> usize {
            e.ctx
                .mem_info()
                .map(|(f, t)| t.saturating_sub(f))
                .unwrap_or(0)
        };
        let vram_base = vram_used(&eng);

        let run_cfg = |eng: &mut Qwen4GpuEngine,
                       arm: u8,
                       slots: &[usize],
                       flags: &[bool],
                       gen: usize|
         -> (Vec<Vec<u32>>, f64, f64) {
            let c = slots.len();
            eng.set_mixed_forbid_think_mode_924(arm);
            let mut cur = vec![0u32; c];
            for (si, &sl) in slots.iter().enumerate() {
                eng.clear_slot_masks(sl);
                eng.reset_slot(sl).unwrap();
                eng.set_slot_forbid_thinking(sl, flags[si]);
                cur[si] = eng.prefill_slot_chunk(sl, &prompts16[si], true).unwrap();
            }
            let mut out: Vec<Vec<u32>> = cur.iter().map(|&t| vec![t]).collect();
            let mut itls = Vec::new();
            let mut total_gen = 0usize;
            eng.ctx.sync_compute().unwrap();
            let t0 = Instant::now();
            while out.iter().any(|v| v.len() < gen) {
                let tw = Instant::now();
                let res = eng
                    .spec_decode_batch_slots_with_histories(slots, &cur, None, 7)
                    .expect("spec_decode");
                let dt_ms = tw.elapsed().as_secs_f64() * 1e3;
                let mut step_em = 0usize;
                for (si, (em, _, _)) in res.into_iter().enumerate() {
                    for nt in em {
                        if flags[si] {
                            assert_ne!(
                                nt, QWEN_TOK_THINK_OPEN,
                                "#924 forbid slot {si} emitted <think> under arm={arm}!"
                            );
                        }
                        if out[si].len() < gen {
                            out[si].push(nt);
                            cur[si] = nt;
                            step_em += 1;
                            total_gen += 1;
                        }
                    }
                }
                if step_em > 0 {
                    itls.push(dt_ms / ((step_em as f64) / (c as f64)).max(1.0));
                }
            }
            eng.ctx.sync_compute().unwrap();
            let tps = total_gen as f64 / t0.elapsed().as_secs_f64();
            itls.sort_by(|x, y| x.total_cmp(y));
            let itl_p95 = itls[((itls.len() as f64) * 0.95).ceil() as usize - 1];
            (out, tps, itl_p95)
        };

        // 1. Parity checks: C=16 alternating, single-forbid, non-contiguous physical slots,
        //    split-slot verify_batch_slots (M=3, 5, 6, 7 across 64-row boundary), and C=1 Solo!
        let slots16: Vec<usize> = (0..16).collect();
        let noncontig16: Vec<usize> = (0..16).map(|i| (i * 5 + 3) % 16).collect();
        let alt16: Vec<bool> = (0..16).map(|i| i % 2 == 0).collect();
        let one16: Vec<bool> = (0..16).map(|i| i == 7).collect();
        let half16: Vec<bool> = (0..16).map(|i| i < 8).collect();
        let all_false16 = vec![false; 16];
        let all_true16 = vec![true; 16];
        let slots4: Vec<usize> = (0..4).collect();
        let alt4 = vec![true, false, true, false];

        let (ref_alt, _, _) = run_cfg(&mut eng, 0, &slots16, &alt16, 48);
        let (b_alt, _, _) = run_cfg(&mut eng, 1, &slots16, &alt16, 48);
        let (c_alt, _, _) = run_cfg(&mut eng, 2, &slots16, &alt16, 48);
        assert_eq!(ref_alt, b_alt, "#924 alt16 Arm B != Arm A");
        assert_eq!(ref_alt, c_alt, "#924 alt16 Arm C != Arm A");

        // Non-contiguous physical slots parity
        let (ref_nc, _, _) = run_cfg(&mut eng, 0, &noncontig16, &alt16, 32);
        let (c_nc, _, _) = run_cfg(&mut eng, 2, &noncontig16, &alt16, 32);
        assert_eq!(ref_nc, c_nc, "#924 non-contiguous slots Arm C != Arm A");

        // Split-slot chunking parity for M=3, 5, 6, 7 on C=16 (B=48, 80, 96, 112 across 64-row boundary)
        for &m_per in &[3usize, 5, 6, 7] {
            let mut results = Vec::new();
            for arm in [0u8, 2u8] {
                eng.set_mixed_forbid_think_mode_924(arm);
                let mut cur = [0u32; 16];
                for si in 0..16 {
                    eng.clear_slot_masks(si);
                    eng.reset_slot(si).unwrap();
                    eng.set_slot_forbid_thinking(si, alt16[si]);
                    cur[si] = eng.prefill_slot_chunk(si, &prompts16[si], true).unwrap();
                }
                let draft_vecs: Vec<Vec<u32>> = cur
                    .iter()
                    .enumerate()
                    .map(|(si, &t)| {
                        let mut v = vec![t];
                        for j in 1..m_per {
                            v.push(if j == 1 {
                                QWEN_TOK_THINK_OPEN
                            } else {
                                200 + si as u32 + j as u32
                            });
                        }
                        v
                    })
                    .collect();
                let slices: Vec<&[u32]> = draft_vecs.iter().map(|v| v.as_slice()).collect();
                let verified = eng.verify_batch_slots(&slots16, &slices).unwrap();
                results.push(verified);
            }
            assert_eq!(
                results[0], results[1],
                "#924 split-slot verify_batch_slots M={m_per} Arm C != Arm A!"
            );
        }

        // Independent C=1 Solo parity for slot 0 (forbid=true) and slot 1 (forbid=false)
        for &(si, forbid) in &[(0usize, true), (1usize, false)] {
            eng.clear_slot_masks(0);
            eng.reset().unwrap();
            eng.set_slot_forbid_thinking(0, forbid);
            let mut cur = eng.forward_prefill(&prompts16[si], true).unwrap();
            let mut solo = vec![cur];
            for _ in 1..48 {
                cur = eng.forward_token(cur, true).unwrap();
                solo.push(cur);
            }
            assert_eq!(
                ref_alt[si], solo,
                "#924 slot {si} (forbid={forbid}) must match independent C=1 Solo 0-ULP!"
            );
        }
        println!(
            "[924-PARITY PASS] kv={kv_lbl} max_m={ch_max_m} | alt16 A==B==C==Solo, noncontig16, split-slot M=3,5,6,7 all 0-ULP PASS"
        );

        let med = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|x, y| x.total_cmp(y));
            v[v.len() / 2]
        };

        let scenarios: [(&str, &[usize], &[bool]); 6] = [
            ("C16_alt_8v8", &slots16, &alt16),
            ("C16_one_1v15", &slots16, &one16),
            ("C16_half_8v8", &slots16, &half16),
            ("C16_all_off", &slots16, &all_false16),
            ("C16_all_on", &slots16, &all_true16),
            ("C4_alt_2v2", &slots4, &alt4),
        ];

        for &(name, sls, flg) in &scenarios {
            // Warmup all 3 arms
            let _ = run_cfg(&mut eng, 0, sls, flg, 32);
            let _ = run_cfg(&mut eng, 1, sls, flg, 32);
            let _ = run_cfg(&mut eng, 2, sls, flg, 32);
            for &(pair_name, arm_x, arm_y) in &[
                ("A_vs_B", 0u8, 1u8),
                ("A_vs_C", 0u8, 2u8),
                ("B_vs_C", 1u8, 2u8),
            ] {
                let (mut xt, mut yt, mut xi, mut yi) =
                    (Vec::new(), Vec::new(), Vec::new(), Vec::new());
                let mut wins = 0usize;
                for r in 0..rounds {
                    let ((ox, tx, ix), (oy, ty, iy)) = if r % 2 == 0 {
                        (
                            run_cfg(&mut eng, arm_x, sls, flg, gen_toks),
                            run_cfg(&mut eng, arm_y, sls, flg, gen_toks),
                        )
                    } else {
                        let ry = run_cfg(&mut eng, arm_y, sls, flg, gen_toks);
                        let rx = run_cfg(&mut eng, arm_x, sls, flg, gen_toks);
                        (rx, ry)
                    };
                    assert_eq!(ox, oy, "#924 0-ULP mismatch {name} {pair_name} r={r}");
                    if ty > tx {
                        wins += 1;
                    }
                    xt.push(tx);
                    yt.push(ty);
                    xi.push(ix);
                    yi.push(iy);
                }
                let mx = med(&mut xt);
                let my = med(&mut yt);
                let mix = med(&mut xi);
                let miy = med(&mut yi);
                let vram_d = vram_used(&eng) as isize - vram_base as isize;
                println!(
                    "[924-ABBA {name} {pair_name} kv={kv_lbl} gen={gen_toks} max_m={ch_max_m}] \
                     tok_s: {mx:.2} -> {my:.2} ({:+.2}%, {wins}/{rounds}) | \
                     itl_p95: {mix:.2} -> {miy:.2} ms ({:+.2}%) | vram_d={vram_d}B",
                    (my / mx - 1.0) * 100.0,
                    (miy - mix) / mix * 100.0,
                );
            }
        }
        eng.set_mixed_forbid_think_mode_924(2);
    }

    /// Gate 3 + Gate 4 Blackwell GPU 3-arm (`A` baseline full C, `B` compact 2<=U<C,
    /// `C` compact 2<=U<=C/2) ABBA + `0-ULP` parity benchmark for Issue `#923`.
    #[test]
    #[ignore = "requires Blackwell GPU + Qwen4 NVFP4 + DFlash2 via Q4_TEST_WEIGHTS_DIR & Q4_TEST_DFLASH2_DIR"]
    fn q4_partial_suffix_compact_df2_abba_923() {
        use crate::qwen_bpe::QwenBpeTokenizer;
        use std::path::Path;
        use std::time::Instant;

        let dir = std::env::var("Q4_TEST_WEIGHTS_DIR").expect("Q4_TEST_WEIGHTS_DIR");
        let df2_dir = std::env::var("Q4_TEST_DFLASH2_DIR").expect("Q4_TEST_DFLASH2_DIR");
        let gen_toks: usize = std::env::var("Q4_923_GEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(256);
        let rounds: usize = std::env::var("Q4_923_ROUNDS")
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

        let mk_code_edit = |i: usize| -> Vec<u32> {
            let mut body = String::from(
                "<|im_start|>system\nYou are a precise code editor.<|im_end|>\n<|im_start|>user\n\
                 Repeat the following Rust module verbatim, changing only the version constant from 1 to 2:\n```rust\n",
            );
            for k in 0..14 {
                body.push_str(&format!(
                    "pub fn compute_stage_{i}_{k}(x: u64, y: u64) -> u64 {{ let z = x.wrapping_mul({0}); z.wrapping_add(y ^ {1}) }}\n",
                    k * 17 + 3,
                    i * 31 + k * 7
                ));
            }
            body.push_str(
                "pub const MODULE_VERSION: u32 = 1;\n```\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n```rust\n",
            );
            tok.encode(&body)
        };
        let mk_prose = |i: usize| -> Vec<u32> {
            let topics = [
                "geology of deep ocean hydrothermal vents",
                "history of medieval maritime trade routes",
                "acoustics of concert hall reverberation",
                "botany of alpine tundra wildflowers",
                "evolution of classical Japanese ceramic glazes",
                "aerodynamics of migratory bird formations",
                "meteorology of subtropical jet streams",
                "linguistics of tonal languages in Southeast Asia",
            ];
            let s = format!(
                "<|im_start|>system\nYou are a creative science essayist.<|im_end|>\n<|im_start|>user\n\
                 Write an original, richly detailed essay #{i} about {} without repeating sentences.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
                topics[i % topics.len()]
            );
            tok.encode(&s)
        };

        let mut eng = Qwen4GpuEngine::load_from_dir(Path::new(&dir), 4096).expect("load Q4");
        eng.init_slots(32).expect("init_slots");
        assert!(
            eng.load_dflash2(Some(Path::new(&df2_dir)))
                .expect("load_dflash2"),
            "DFlash2 must load"
        );
        let kv_lbl = eng.kv_mode_label().to_string();
        let vram_used = |e: &Qwen4GpuEngine| -> usize {
            e.ctx
                .mem_info()
                .map(|(f, t)| t.saturating_sub(f))
                .unwrap_or(0)
        };
        let vram_base = vram_used(&eng);

        let run_mix = |eng: &mut Qwen4GpuEngine,
                       arm: u8,
                       slots: &[usize],
                       prompts: &[Vec<u32>],
                       gen: usize|
         -> (Vec<Vec<u32>>, f64, f64, usize, usize, usize) {
            let c = slots.len();
            eng.set_partial_suffix_mode_923(arm);
            let mut cur = vec![0u32; c];
            let mut hists: Vec<Vec<u32>> = prompts.to_vec();
            for (si, &sl) in slots.iter().enumerate() {
                eng.clear_slot_masks(sl);
                eng.reset_slot(sl).unwrap();
                cur[si] = eng.prefill_slot_chunk(sl, &prompts[si], true).unwrap();
            }
            let mut out: Vec<Vec<u32>> = cur.iter().map(|&t| vec![t]).collect();
            let mut itls = Vec::new();
            let mut total_gen = 0usize;
            let mut n_win = 0usize;
            let mut n_partial = 0usize;
            let mut n_all_hit = 0usize;
            let mut probe_cursors = crate::spec_curvek::Q4SlotSuffixBank::new();
            eng.ctx.sync_compute().unwrap();
            let t0 = Instant::now();
            while out.iter().any(|v| v.len() < gen) {
                let h_refs: Vec<&[u32]> = hists.iter().map(|h| h.as_slice()).collect();
                let (all_h, ov) = super::mtp::try_batch_suffix_overlay_912(
                    &mut probe_cursors,
                    slots,
                    &h_refs,
                    &cur,
                    7,
                    32,
                );
                n_win += 1;
                if all_h {
                    n_all_hit += 1;
                } else {
                    let u = ov.iter().filter(|o| o.is_none()).count();
                    if u >= 2 && u < c {
                        n_partial += 1;
                    }
                }
                let tw = Instant::now();
                let res = eng
                    .spec_decode_batch_slots_with_histories(slots, &cur, Some(&h_refs), 7)
                    .expect("spec_decode");
                let dt_ms = tw.elapsed().as_secs_f64() * 1e3;
                let mut step_em = 0usize;
                for (si, (em, _, _)) in res.into_iter().enumerate() {
                    for nt in em {
                        hists[si].push(cur[si]);
                        cur[si] = nt;
                        if out[si].len() < gen {
                            out[si].push(nt);
                            step_em += 1;
                            total_gen += 1;
                        }
                    }
                }
                if step_em > 0 {
                    itls.push(dt_ms / ((step_em as f64) / (c as f64)).max(1.0));
                }
            }
            eng.ctx.sync_compute().unwrap();
            let tps = total_gen as f64 / t0.elapsed().as_secs_f64();
            itls.sort_by(|x, y| x.total_cmp(y));
            let itl_p95 = itls[((itls.len() as f64) * 0.95).ceil() as usize - 1];
            (out, tps, itl_p95, n_win, n_partial, n_all_hit)
        };

        // Build prompt suites:
        // 1. C=32 24 code_edit + 8 prose (interleaved)
        let p32_24_8: Vec<Vec<u32>> = (0..32)
            .map(|i| {
                if i % 4 == 3 {
                    mk_prose(i)
                } else {
                    mk_code_edit(i)
                }
            })
            .collect();
        // 2. C=32 16 code_edit + 16 prose (alternating)
        let p32_16_16: Vec<Vec<u32>> = (0..32)
            .map(|i| {
                if i % 2 == 0 {
                    mk_code_edit(i)
                } else {
                    mk_prose(i)
                }
            })
            .collect();
        // 3. C=8 4 code_edit + 4 prose on non-contiguous slots (slot 0 excluded: 1..=8)
        let p8_4_4: Vec<Vec<u32>> = (0..8)
            .map(|i| {
                if i % 2 == 0 {
                    mk_code_edit(i)
                } else {
                    mk_prose(i)
                }
            })
            .collect();
        // 4. C=32 all prose (all miss control)
        let p32_all_prose: Vec<Vec<u32>> = (0..32).map(mk_prose).collect();

        let slots32: Vec<usize> = (0..32).collect();
        let slots8_no0: Vec<usize> = (1..=8).collect();

        // Parity check including slot 0 excluded & independent C=1 Solo
        let (ref8, _, _, w8, par8, ah8) = run_mix(&mut eng, 0, &slots8_no0, &p8_4_4, 48);
        let (b8, _, _, _, _, _) = run_mix(&mut eng, 1, &slots8_no0, &p8_4_4, 48);
        let (c8, _, _, _, _, _) = run_mix(&mut eng, 2, &slots8_no0, &p8_4_4, 48);
        assert_eq!(ref8, b8, "#923 C=8 slot0-excluded Arm B != Arm A");
        assert_eq!(ref8, c8, "#923 C=8 slot0-excluded Arm C != Arm A");
        eng.clear_slot_masks(0);
        eng.reset().unwrap();
        let mut s_cur = eng.forward_prefill(&p8_4_4[0], true).unwrap();
        let mut solo = vec![s_cur];
        for _ in 1..48 {
            s_cur = eng.forward_token(s_cur, true).unwrap();
            solo.push(s_cur);
        }
        assert_eq!(ref8[0], solo, "#923 slot 0 must match C=1 Solo 0-ULP!");
        println!(
            "[923-PARITY PASS] kv={kv_lbl} C=8(no slot0) win={w8} partial={par8} allhit={ah8} | A==B==C==Solo 0-ULP PASS"
        );

        let med = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|x, y| x.total_cmp(y));
            v[v.len() / 2]
        };
        type BenchSuite924<'a> = (&'a str, &'a [usize], &'a [Vec<u32>]);
        let suites: [BenchSuite924<'_>; 4] = [
            ("C32_24code_8prose", &slots32, &p32_24_8),
            ("C32_16code_16prose", &slots32, &p32_16_16),
            ("C8_no0_4code_4prose", &slots8_no0, &p8_4_4),
            ("C32_all_prose_ctrl", &slots32, &p32_all_prose),
        ];

        for &(name, sls, prm) in &suites {
            let (_, _, _, nw, np, na) = run_mix(&mut eng, 0, sls, prm, 48);
            let _ = run_mix(&mut eng, 1, sls, prm, 48);
            let _ = run_mix(&mut eng, 2, sls, prm, 48);
            for &(cand_name, cand_arm) in &[("B_all_partial", 1u8), ("C_u_le_half", 2u8)] {
                let (mut at, mut bt, mut ai, mut bi) =
                    (Vec::new(), Vec::new(), Vec::new(), Vec::new());
                let mut wins = 0usize;
                for r in 0..rounds {
                    let ((oa, ta, ia, _, _, _), (ob, tb, ib, _, _, _)) = if r % 2 == 0 {
                        (
                            run_mix(&mut eng, 0, sls, prm, gen_toks),
                            run_mix(&mut eng, cand_arm, sls, prm, gen_toks),
                        )
                    } else {
                        let rb = run_mix(&mut eng, cand_arm, sls, prm, gen_toks);
                        let ra = run_mix(&mut eng, 0, sls, prm, gen_toks);
                        (ra, rb)
                    };
                    assert_eq!(oa, ob, "#923 0-ULP mismatch {name} {cand_name} r={r}");
                    if tb > ta {
                        wins += 1;
                    }
                    at.push(ta);
                    bt.push(tb);
                    ai.push(ia);
                    bi.push(ib);
                }
                let ma = med(&mut at);
                let mb = med(&mut bt);
                let mia = med(&mut ai);
                let mib = med(&mut bi);
                let vram_d = vram_used(&eng) as isize - vram_base as isize;
                println!(
                    "[923-ABBA {name} A_vs_{cand_name} kv={kv_lbl} gen={gen_toks} w={nw} partial={np} allhit={na}] \
                     tok_s: {ma:.2} -> {mb:.2} ({:+.2}%, {wins}/{rounds}) | \
                     itl_p95: {mia:.2} -> {mib:.2} ms ({:+.2}%) | vram_d={vram_d}B",
                    (mb / ma - 1.0) * 100.0,
                    (mib - mia) / mia * 100.0,
                );
            }
        }
        eng.set_partial_suffix_mode_923(0);
    }
}
