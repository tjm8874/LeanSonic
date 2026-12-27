//! Verified `blocks/mixer/dsa` — Sparse MQA Indexer Attention (`DSA`, `#1529` Milestone B).
//! Used by `Mistral-5-Nano (NemoChonk)` (`Top-2048` sparse indexer MQA).

use crate::blocks::{BlockStateKind, BlockStateLayout, BlockStateOps, PdlEdge, QuantFormat};
use crate::generated_low_ir::blueprint_rollback_pos_1529_ir;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DsaBlockSpec {
    pub hidden_dim: usize,
    pub num_q_heads: usize,
    pub head_dim: usize,
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub top_k_tokens: usize,
    pub max_ctx: usize,
    pub kv_format: QuantFormat,
    pub pdl_edge: PdlEdge,
}

impl DsaBlockSpec {
    pub const fn nemochonk(max_ctx: usize) -> Self {
        Self {
            hidden_dim: crate::generated_spec::BLUEPRINT_NC_HIDDEN_DIM_1555_SSOT,
            num_q_heads: 32,
            head_dim: 128,
            idx_heads: 32,
            idx_dim: 128,
            top_k_tokens: 2048,
            max_ctx,
            kv_format: QuantFormat::Int8Group64,
            pdl_edge: PdlEdge::WaitAndTrigger,
        }
    }

    #[inline]
    pub const fn bytes_per_token(&self) -> usize {
        // MQA (1 KV head) + indexer key
        2 * self.head_dim * 2 + self.idx_dim * 2
    }

    #[inline]
    pub const fn layout(&self) -> BlockStateLayout {
        BlockStateLayout {
            state_kind: BlockStateKind::KvFull,
            per_slot_bytes: self.max_ctx.saturating_mul(self.bytes_per_token()),
            rollback_reversible: true,
            smem_bytes: 31_744,
            max_grid_y: 64,
        }
    }
}

#[derive(Debug, Clone)]
pub struct DsaBlock {
    spec: DsaBlockSpec,
    max_slots: usize,
    slot_pos: Vec<usize>,
}

impl DsaBlock {
    pub fn new(spec: DsaBlockSpec, max_slots: usize) -> Result<Self, String> {
        if max_slots == 0 {
            return Err("DsaBlock::new: max_slots must be > 0".to_string());
        }
        Ok(Self {
            spec,
            max_slots,
            slot_pos: vec![0; max_slots],
        })
    }

    #[inline]
    pub const fn spec(&self) -> DsaBlockSpec {
        self.spec
    }
}

impl BlockStateOps for DsaBlock {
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
        if slot >= self.max_slots {
            return Err(format!("DsaBlock: slot {slot} >= {}", self.max_slots));
        }
        self.slot_pos[slot] = 0;
        Ok(())
    }
    fn rollback_slot(&mut self, slot: usize, n_drop: usize) -> Result<usize, String> {
        if slot >= self.max_slots {
            return Err(format!("DsaBlock: slot {slot} >= {}", self.max_slots));
        }
        let cur = self.slot_pos[slot];
        if n_drop > cur {
            return Err(format!("DsaBlock: n_drop {n_drop} > pos {cur}"));
        }
        self.slot_pos[slot] = blueprint_rollback_pos_1529_ir(cur as u64, n_drop as u64) as usize;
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
