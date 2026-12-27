//! Verified `blocks/spec/mtp` — Native Multi-Token Prediction (`MTP`) / Loop-Draft Block
//! (`#1529` Milestone B).

use crate::blocks::{BlockStateKind, BlockStateLayout, BlockStateOps, QuantFormat};
use crate::generated_low_ir::blueprint_rollback_pos_1529_ir;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MtpBlockSpec {
    pub hidden_dim: usize,
    pub max_depth: usize,
    pub uses_loop_draft: bool,
    pub weight_format: QuantFormat,
}

impl MtpBlockSpec {
    pub const fn dory2_loop_draft() -> Self {
        Self {
            hidden_dim: 2560,
            max_depth: 8,
            uses_loop_draft: true,
            weight_format: QuantFormat::Q8_0,
        }
    }

    pub const fn nemochonk_mtp() -> Self {
        Self {
            hidden_dim: 4096,
            max_depth: 4,
            uses_loop_draft: false,
            weight_format: QuantFormat::Nvfp4,
        }
    }

    #[inline]
    pub const fn layout(&self) -> BlockStateLayout {
        BlockStateLayout {
            state_kind: BlockStateKind::None,
            per_slot_bytes: 0,
            rollback_reversible: true,
            smem_bytes: 16_384,
            max_grid_y: self.max_depth,
        }
    }
}

#[derive(Debug, Clone)]
pub struct MtpBlock {
    spec: MtpBlockSpec,
    max_slots: usize,
    slot_pos: Vec<usize>,
}

impl MtpBlock {
    pub fn new(spec: MtpBlockSpec, max_slots: usize) -> Result<Self, String> {
        if max_slots == 0 {
            return Err("MtpBlock::new: max_slots must be > 0".to_string());
        }
        Ok(Self {
            spec,
            max_slots,
            slot_pos: vec![0; max_slots],
        })
    }

    #[inline]
    pub const fn spec(&self) -> MtpBlockSpec {
        self.spec
    }
}

impl BlockStateOps for MtpBlock {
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
            return Err(format!("MtpBlock: slot {slot} >= {}", self.max_slots));
        }
        self.slot_pos[slot] = 0;
        Ok(())
    }
    fn rollback_slot(&mut self, slot: usize, n_drop: usize) -> Result<usize, String> {
        if slot >= self.max_slots {
            return Err(format!("MtpBlock: slot {slot} >= {}", self.max_slots));
        }
        let cur = self.slot_pos[slot];
        if n_drop > cur {
            return Err(format!("MtpBlock: n_drop {n_drop} > pos {cur}"));
        }
        self.slot_pos[slot] = blueprint_rollback_pos_1529_ir(cur as u64, n_drop as u64) as usize;
        Ok(self.slot_pos[slot])
    }
    #[inline]
    fn snapshot_bytes(&self, _slot: usize) -> usize {
        0
    }
}
