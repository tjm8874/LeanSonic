//! Verified `blocks/mixer/gdn` — Gated DeltaNet (`GDN`) Block (`#1529` Milestone A).
//!
//! Unifies GDN recurrent state sizing, Conv1D history ring layout, speculative checkpoint/replay
//! sizing, and slot reset/rollback invariants shared across `Qwen4-35B-A3B` (`32` heads) and
//! `Qwen3.8-Flash-Next` (`48` heads).

use crate::blocks::{BlockStateKind, BlockStateLayout, BlockStateOps, PdlEdge, QuantFormat};

/// Compile-time / blueprint specification of a Gated DeltaNet (`GDN`) layer block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdnBlockSpec {
    pub hidden_dim: usize,
    pub num_heads: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    pub conv_kernel: usize,
    pub conv_channels: usize,
    pub max_verify_batch: usize,
    pub weight_format: QuantFormat,
    pub pdl_edge: PdlEdge,
}

impl GdnBlockSpec {
    /// Canonical `Qwen4-35B-A3B` GDN specification (`32` heads x `128 x 128`, `conv4`).
    pub const fn qwen4() -> Self {
        Self {
            hidden_dim: 2048,
            num_heads: 32,
            key_dim: 128,
            value_dim: 128,
            conv_kernel: 4,
            conv_channels: 8192,
            max_verify_batch: 16,
            weight_format: QuantFormat::Nvfp4,
            pdl_edge: PdlEdge::WaitAndTrigger,
        }
    }

    /// Canonical `Qwen3.8-Flash-Next` GDN specification (`48` heads x `128 x 128`, `conv4`).
    pub const fn qwen38() -> Self {
        Self {
            hidden_dim: 2560,
            num_heads: 48,
            key_dim: 128,
            value_dim: 128,
            conv_kernel: 4,
            conv_channels: 10_240,
            max_verify_batch: 8,
            weight_format: QuantFormat::Flist,
            pdl_edge: PdlEdge::WaitAndTrigger,
        }
    }

    /// Recurrent state matrix bytes per slot (`num_heads * key_dim * value_dim * 4` FP32).
    #[inline]
    pub const fn ssm_state_bytes(&self) -> usize {
        crate::generated_low_ir::gdn_ssm_state_bytes_1615_ir(
            self.num_heads as u64,
            self.key_dim as u64,
            self.value_dim as u64,
        ) as usize
    }

    /// Depthwise Conv1D rolling history bytes per slot (`(conv_kernel - 1) * conv_channels * 4`).
    #[inline]
    pub const fn conv_state_bytes(&self) -> usize {
        crate::generated_low_ir::gdn_conv_state_bytes_1615_ir(
            self.conv_kernel as u64,
            self.conv_channels as u64,
        ) as usize
    }

    /// Per-slot total persistent state bytes (SSM matrix + Conv1D history).
    #[inline]
    pub const fn per_slot_state_bytes(&self) -> usize {
        self.ssm_state_bytes() + self.conv_state_bytes()
    }

    /// Speculative checkpoint replay scratch bytes per step (`(k + v + beta + decay)` per head).
    #[inline]
    pub const fn replay_step_bytes(&self) -> usize {
        // Per head: key_dim + value_dim + 2 scalars (beta, alpha), FP32
        crate::generated_low_ir::gdn_replay_step_bytes_1615_ir(
            self.num_heads as u64,
            self.key_dim as u64,
            self.value_dim as u64,
        ) as usize
    }

    /// Blackwell physical contract layout for `GdnBlockSpec`.
    #[inline]
    pub const fn layout(&self) -> BlockStateLayout {
        BlockStateLayout {
            state_kind: BlockStateKind::RecurrentGdn,
            per_slot_bytes: self.per_slot_state_bytes(),
            rollback_reversible: true,
            // Single-read register-cached GDN uses <= 16 KiB SMEM (< 31,744 B 2-CTA cliff).
            smem_bytes: 16_384,
            max_grid_y: self.max_verify_batch,
        }
    }
}

/// Slot-indexed runtime state metadata for a `GdnBlock`.
#[derive(Debug, Clone)]
pub struct GdnBlock {
    spec: GdnBlockSpec,
    max_slots: usize,
    slot_pos: Vec<usize>,
    checkpoint_pos: Vec<usize>,
}

impl GdnBlock {
    pub fn new(spec: GdnBlockSpec, max_slots: usize) -> Result<Self, String> {
        if crate::generated_low_ir::audit29_u64_eq_1615_ir(max_slots as u64, 0) {
            return Err("GdnBlock::new: max_slots must be > 0".to_string());
        }
        if !spec.layout().respects_blackwell_cliffs() {
            return Err("GdnBlock::new: spec violates Blackwell SMEM/grid cliff".to_string());
        }
        Ok(Self {
            spec,
            max_slots,
            slot_pos: vec![0; max_slots],
            checkpoint_pos: vec![0; max_slots],
        })
    }

    #[inline]
    pub const fn spec(&self) -> GdnBlockSpec {
        self.spec
    }

    /// Advances `slot` by `n_tokens` after a committed prefill/decode step.
    pub fn advance_slot(&mut self, slot: usize, n_tokens: usize) -> Result<usize, String> {
        if !crate::generated_low_ir::audit29_u64_lt_1615_ir(slot as u64, self.max_slots as u64) {
            return Err(format!(
                "GdnBlock::advance_slot: slot {slot} >= max_slots {}",
                self.max_slots
            ));
        }
        self.slot_pos[slot] = self.slot_pos[slot].saturating_add(n_tokens);
        self.checkpoint_pos[slot] = self.slot_pos[slot];
        Ok(self.slot_pos[slot])
    }

    /// Marks the pre-verify checkpoint position for `slot` so speculative verification can
    /// replay exact accepted tokens (`0-ULP` reversible rollback).
    pub fn begin_spec_verify(&mut self, slot: usize, verify_k: usize) -> Result<usize, String> {
        if !crate::generated_low_ir::audit29_u64_lt_1615_ir(slot as u64, self.max_slots as u64) {
            return Err(format!(
                "GdnBlock::begin_spec_verify: slot {slot} >= max_slots {}",
                self.max_slots
            ));
        }
        if crate::generated_low_ir::audit29_u64_eq_1615_ir(verify_k as u64, 0)
            || !crate::generated_low_ir::audit29_u64_le_1615_ir(
                verify_k as u64,
                self.spec.max_verify_batch as u64,
            )
        {
            return Err(format!(
                "GdnBlock::begin_spec_verify: verify_k {verify_k} out of 1..={}",
                self.spec.max_verify_batch
            ));
        }
        self.checkpoint_pos[slot] = self.slot_pos[slot];
        self.slot_pos[slot] = self.slot_pos[slot].saturating_add(verify_k);
        Ok(self.checkpoint_pos[slot])
    }
}

impl BlockStateOps for GdnBlock {
    #[inline]
    fn state_layout(&self) -> BlockStateLayout {
        self.spec.layout()
    }

    #[inline]
    fn max_slots(&self) -> usize {
        self.max_slots
    }

    #[inline]
    fn slot_pos(&self, slot: usize) -> usize {
        self.slot_pos.get(slot).copied().unwrap_or(0)
    }

    fn reset_slot(&mut self, slot: usize) -> Result<(), String> {
        if !crate::generated_low_ir::audit29_u64_lt_1615_ir(slot as u64, self.max_slots as u64) {
            return Err(format!(
                "GdnBlock::reset_slot: slot {slot} >= max_slots {}",
                self.max_slots
            ));
        }
        self.slot_pos[slot] = 0;
        self.checkpoint_pos[slot] = 0;
        Ok(())
    }

    fn rollback_slot(&mut self, slot: usize, n_drop: usize) -> Result<usize, String> {
        if !crate::generated_low_ir::audit29_u64_lt_1615_ir(slot as u64, self.max_slots as u64) {
            return Err(format!(
                "GdnBlock::rollback_slot: slot {slot} >= max_slots {}",
                self.max_slots
            ));
        }
        let cur = self.slot_pos[slot];
        if !crate::generated_low_ir::audit29_u64_le_1615_ir(n_drop as u64, cur as u64) {
            return Err(format!(
                "GdnBlock::rollback_slot: n_drop {n_drop} > slot_pos {cur}"
            ));
        }
        self.slot_pos[slot] = cur - n_drop;
        self.checkpoint_pos[slot] = self.slot_pos[slot];
        Ok(self.slot_pos[slot])
    }

    #[inline]
    fn snapshot_bytes(&self, slot: usize) -> usize {
        if slot < self.max_slots {
            self.spec.per_slot_state_bytes()
        } else {
            0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gdn_presets_match_qwen4_and_qwen38_geometry() {
        let q4 = GdnBlockSpec::qwen4();
        let q38 = GdnBlockSpec::qwen38();
        assert_eq!(q4.ssm_state_bytes(), 32 * 128 * 128 * 4);
        assert_eq!(q4.conv_state_bytes(), 3 * 8192 * 4);
        assert_eq!(q38.ssm_state_bytes(), 48 * 128 * 128 * 4);
        assert_eq!(q38.conv_state_bytes(), 3 * 10_240 * 4);
        assert!(q4.layout().respects_blackwell_cliffs());
        assert!(q38.layout().respects_blackwell_cliffs());
    }

    #[test]
    fn gdn_block_spec_verify_rollback_is_reversible() {
        let mut blk = GdnBlock::new(GdnBlockSpec::qwen4(), 4).unwrap();
        assert_eq!(blk.advance_slot(1, 64).unwrap(), 64);
        assert_eq!(blk.begin_spec_verify(1, 8).unwrap(), 64);
        assert_eq!(blk.slot_pos(1), 72);
        // Accept 3 of 8 drafted tokens -> rollback 5
        assert_eq!(blk.rollback_slot(1, 5).unwrap(), 67);
        assert_eq!(blk.slot_pos(1), 67);
        assert!(blk.rollback_slot(1, 68).is_err());
        blk.reset_slot(1).unwrap();
        assert_eq!(blk.slot_pos(1), 0);
    }
}
