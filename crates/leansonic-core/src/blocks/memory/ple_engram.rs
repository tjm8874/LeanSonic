//! Verified `blocks/memory/ple_engram` — Parametric Lookup / Engram Conv Block (`#1529` Milestone B).

use crate::blocks::{BlockStateKind, BlockStateLayout, BlockStateOps, QuantFormat};
use crate::generated_low_ir::blueprint_rollback_pos_1529_ir;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PleEngramSpec {
    pub hidden_dim: usize,
    pub num_shards: usize,
    pub conv_kernel: usize,
    pub storage_format: QuantFormat,
}

impl PleEngramSpec {
    pub const fn qwen4() -> Self {
        Self {
            hidden_dim: 2048,
            num_shards: 128,
            conv_kernel: 4,
            storage_format: QuantFormat::Bf16,
        }
    }

    pub const fn qwen38() -> Self {
        Self {
            hidden_dim: crate::generated_spec::BLUEPRINT_Q38_HIDDEN_DIM_1555_SSOT,
            num_shards: 128,
            conv_kernel: 4,
            storage_format: QuantFormat::Bf16,
        }
    }

    #[inline]
    pub const fn per_slot_state_bytes(&self) -> usize {
        self.conv_kernel.saturating_sub(1) * self.hidden_dim * 4
    }

    #[inline]
    pub const fn layout(&self) -> BlockStateLayout {
        BlockStateLayout {
            state_kind: BlockStateKind::PleConv,
            per_slot_bytes: self.per_slot_state_bytes(),
            rollback_reversible: true,
            smem_bytes: 16_384,
            max_grid_y: 64,
        }
    }
}

#[derive(Debug, Clone)]
pub struct PleEngramBlock {
    spec: PleEngramSpec,
    max_slots: usize,
    slot_pos: Vec<usize>,
}

impl PleEngramBlock {
    pub fn new(spec: PleEngramSpec, max_slots: usize) -> Result<Self, String> {
        if max_slots == 0 {
            return Err("PleEngramBlock::new: max_slots must be > 0".to_string());
        }
        Ok(Self {
            spec,
            max_slots,
            slot_pos: vec![0; max_slots],
        })
    }

    #[inline]
    pub const fn spec(&self) -> PleEngramSpec {
        self.spec
    }
}

impl BlockStateOps for PleEngramBlock {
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
            return Err(format!("PleEngramBlock: slot {slot} >= {}", self.max_slots));
        }
        self.slot_pos[slot] = 0;
        Ok(())
    }
    fn rollback_slot(&mut self, slot: usize, n_drop: usize) -> Result<usize, String> {
        if slot >= self.max_slots {
            return Err(format!("PleEngramBlock: slot {slot} >= {}", self.max_slots));
        }
        let cur = self.slot_pos[slot];
        if n_drop > cur {
            return Err(format!("PleEngramBlock: n_drop {n_drop} > pos {cur}"));
        }
        self.slot_pos[slot] = blueprint_rollback_pos_1529_ir(cur as u64, n_drop as u64) as usize;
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
