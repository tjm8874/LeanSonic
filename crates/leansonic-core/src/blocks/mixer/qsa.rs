//! Verified `blocks/mixer/qsa` — Query-Sparse Attention (`QSA`) Block (`#1529` Milestone A).
//!
//! Unifies QSA sparse block indexer geometry, Top-K selection budgets, INT8 / NVFP4 / BF16
//! KV cache layout sizing, and slot lifecycle shared across `Qwen4-35B-A3B` and
//! `Qwen3.8-Flash-Next`.

use crate::blocks::{BlockStateKind, BlockStateLayout, BlockStateOps, PdlEdge, QuantFormat};

/// KV cache quantization mode for a `QsaBlock`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QsaKvQuantMode {
    /// Group-32 affine INT8 (2 bytes/elem scale+min overhead per 32 dims).
    Int8Group32,
    /// Group-64 symmetric INT8 (1 FP32 scale per 64 dims).
    Int8Group64,
    /// Blackwell NVFP4 (`E2M1` + `UE4M3` block-16 scales).
    Nvfp4,
    /// Uncompressed BF16.
    Bf16,
}

impl QsaKvQuantMode {
    /// Bytes stored per token per KV head (both K and V combined, including scales).
    #[inline]
    pub const fn kv_bytes_per_token_head(self, head_dim: usize) -> usize {
        match self {
            // K + V: 1 byte/elem + 4 bytes (fp16 min + fp16 scale) per 32 elems
            Self::Int8Group32 => 2 * (head_dim + (head_dim / 32) * 4),
            // K + V: 1 byte/elem + 4 bytes (f32 scale) per 64 elems
            Self::Int8Group64 => 2 * (head_dim + (head_dim / 64) * 4),
            // K + V: 0.5 byte/elem + 1 byte scale per 16 elems
            Self::Nvfp4 => 2 * ((head_dim / 2) + (head_dim / 16)),
            // K + V: 2 bytes/elem
            Self::Bf16 => 2 * (head_dim * 2),
        }
    }

    #[inline]
    pub const fn to_quant_format(self) -> QuantFormat {
        match self {
            Self::Int8Group32 => QuantFormat::Int8Group32,
            Self::Int8Group64 => QuantFormat::Int8Group64,
            Self::Nvfp4 => QuantFormat::Nvfp4,
            Self::Bf16 => QuantFormat::Bf16,
        }
    }
}

/// Compile-time / blueprint specification of a Query-Sparse Attention (`QSA`) layer block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QsaBlockSpec {
    pub hidden_dim: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub block_tokens: usize,
    pub top_k_blocks: usize,
    pub max_ctx: usize,
    pub kv_mode: QsaKvQuantMode,
    pub pdl_edge: PdlEdge,
}

impl QsaBlockSpec {
    /// Canonical `Qwen4-35B-A3B` QSA specification (`16` Q / `2` KV heads, `D_h=256`, Top-512).
    pub const fn qwen4(max_ctx: usize, kv_mode: QsaKvQuantMode) -> Self {
        Self {
            hidden_dim: 2048,
            num_q_heads: 16,
            num_kv_heads: 2,
            head_dim: 256,
            idx_heads: 4,
            idx_dim: 128,
            block_tokens: 4,
            top_k_blocks: 512,
            max_ctx,
            kv_mode,
            pdl_edge: PdlEdge::WaitAndTrigger,
        }
    }

    /// Canonical `Qwen3.8-Flash-Next` QSA specification (`24` Q / `2` KV heads, `D_h=256`, Top-512).
    pub const fn qwen38(max_ctx: usize, kv_mode: QsaKvQuantMode) -> Self {
        Self {
            hidden_dim: 2560,
            num_q_heads: 24,
            num_kv_heads: 2,
            head_dim: 256,
            idx_heads: 4,
            idx_dim: 128,
            block_tokens: 4,
            top_k_blocks: 512,
            max_ctx,
            kv_mode,
            pdl_edge: PdlEdge::WaitAndTrigger,
        }
    }

    /// Number of complete index blocks strictly available at `pos` (`(pos + 1) / block_tokens`).
    #[inline]
    pub const fn num_blocks_for_pos(&self, pos: usize) -> usize {
        match (pos + 1).checked_div(self.block_tokens) {
            Some(n) => n,
            None => 0,
        }
    }

    /// Effective selected block count (`min(num_blocks, top_k_blocks)`).
    #[inline]
    pub const fn selected_blocks_for_pos(&self, pos: usize) -> usize {
        let n = self.num_blocks_for_pos(pos);
        crate::generated_low_ir::qsa_selected_blocks_for_pos_1615_ir(
            n as u64,
            self.top_k_blocks as u64,
        ) as usize
    }

    /// Per-token KV cache + raw/pooled indexer key bytes per slot.
    #[inline]
    pub const fn bytes_per_token(&self) -> usize {
        let kv = self.num_kv_heads * self.kv_mode.kv_bytes_per_token_head(self.head_dim);
        // Raw indexer key (`idx_dim * 4` FP32) + amortized pooled block key (`idx_dim * 4 / block_tokens`)
        let idx_raw = self.idx_dim * 4;
        let idx_blk = match (self.idx_dim * 4).checked_div(self.block_tokens) {
            Some(n) => n,
            None => 0,
        };
        kv + idx_raw + idx_blk
    }

    /// Total KV + indexer bytes for one slot up to `max_ctx`.
    #[inline]
    pub const fn per_slot_state_bytes(&self) -> usize {
        self.max_ctx.saturating_mul(self.bytes_per_token())
    }

    #[inline]
    pub const fn layout(&self) -> BlockStateLayout {
        BlockStateLayout {
            state_kind: BlockStateKind::KvFull,
            per_slot_bytes: self.per_slot_state_bytes(),
            rollback_reversible: true,
            // Split-KV decode path stays within 31,744 B (2 CTAs/SM L1-preserving cliff).
            smem_bytes: 24_576,
            max_grid_y: 66,
        }
    }
}

/// Slot-indexed runtime state metadata for a `QsaBlock`.
#[derive(Debug, Clone)]
pub struct QsaBlock {
    spec: QsaBlockSpec,
    max_slots: usize,
    slot_pos: Vec<usize>,
}

impl QsaBlock {
    pub fn new(spec: QsaBlockSpec, max_slots: usize) -> Result<Self, String> {
        if crate::generated_low_ir::audit29_u64_eq_1615_ir(max_slots as u64, 0) {
            return Err("QsaBlock::new: max_slots must be > 0".to_string());
        }
        if crate::generated_low_ir::audit29_u64_eq_1615_ir(spec.num_kv_heads as u64, 0)
            || !spec.num_q_heads.is_multiple_of(spec.num_kv_heads)
        {
            return Err(
                "QsaBlock::new: num_q_heads must be a positive multiple of num_kv_heads"
                    .to_string(),
            );
        }
        Ok(Self {
            spec,
            max_slots,
            slot_pos: vec![0; max_slots],
        })
    }

    #[inline]
    pub const fn spec(&self) -> QsaBlockSpec {
        self.spec
    }

    pub fn commit_tokens(&mut self, slot: usize, n_tokens: usize) -> Result<usize, String> {
        if !crate::generated_low_ir::audit29_u64_lt_1615_ir(slot as u64, self.max_slots as u64) {
            return Err(format!(
                "QsaBlock::commit_tokens: slot {slot} >= max_slots {}",
                self.max_slots
            ));
        }
        let next = self.slot_pos[slot].saturating_add(n_tokens);
        if !crate::generated_low_ir::audit29_u64_le_1615_ir(next as u64, self.spec.max_ctx as u64) {
            return Err(format!(
                "QsaBlock::commit_tokens: next pos {next} exceeds max_ctx {}",
                self.spec.max_ctx
            ));
        }
        self.slot_pos[slot] = next;
        Ok(next)
    }
}

impl BlockStateOps for QsaBlock {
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
                "QsaBlock::reset_slot: slot {slot} >= max_slots {}",
                self.max_slots
            ));
        }
        self.slot_pos[slot] = 0;
        Ok(())
    }

    fn rollback_slot(&mut self, slot: usize, n_drop: usize) -> Result<usize, String> {
        if !crate::generated_low_ir::audit29_u64_lt_1615_ir(slot as u64, self.max_slots as u64) {
            return Err(format!(
                "QsaBlock::rollback_slot: slot {slot} >= max_slots {}",
                self.max_slots
            ));
        }
        let cur = self.slot_pos[slot];
        if !crate::generated_low_ir::audit29_u64_le_1615_ir(n_drop as u64, cur as u64) {
            return Err(format!(
                "QsaBlock::rollback_slot: n_drop {n_drop} > slot_pos {cur}"
            ));
        }
        self.slot_pos[slot] = cur - n_drop;
        Ok(self.slot_pos[slot])
    }

    #[inline]
    fn snapshot_bytes(&self, slot: usize) -> usize {
        if slot < self.max_slots {
            self.slot_pos[slot].saturating_mul(self.spec.bytes_per_token())
        } else {
            0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qsa_presets_and_topk_budget() {
        let q4 = QsaBlockSpec::qwen4(32_768, QsaKvQuantMode::Int8Group32);
        let q38 = QsaBlockSpec::qwen38(65_536, QsaKvQuantMode::Int8Group32);
        assert_eq!(q4.num_blocks_for_pos(15), 4);
        assert_eq!(q4.selected_blocks_for_pos(15), 4);
        assert_eq!(q38.selected_blocks_for_pos(4095), 512);
        assert!(q4.layout().respects_blackwell_cliffs());
        assert!(q38.layout().respects_blackwell_cliffs());
        assert!(
            QsaKvQuantMode::Nvfp4.kv_bytes_per_token_head(256)
                < QsaKvQuantMode::Int8Group32.kv_bytes_per_token_head(256)
        );
    }

    #[test]
    fn qsa_block_commit_rollback_and_snapshot_bytes() {
        let spec = QsaBlockSpec::qwen38(1024, QsaKvQuantMode::Int8Group32);
        let mut blk = QsaBlock::new(spec, 2).unwrap();
        blk.commit_tokens(0, 128).unwrap();
        assert_eq!(blk.snapshot_bytes(0), 128 * spec.bytes_per_token());
        assert_eq!(blk.rollback_slot(0, 8).unwrap(), 120);
        assert_eq!(blk.snapshot_bytes(0), 120 * spec.bytes_per_token());
        assert!(blk.commit_tokens(0, 1000).is_err());
    }
}
