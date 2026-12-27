//! Verified `blocks/mixer/gdp` — Gated DeltaProduct (`GDP`, rank `r=3`) Block (`#1529` Milestone B).
//! Shared across `Mistral-5-Nano (NemoChonk)` and `Dory2.0-4B`.

use crate::blocks::{BlockStateKind, BlockStateLayout, BlockStateOps, PdlEdge, QuantFormat};
use crate::generated_low_ir::blueprint_rollback_pos_1529_ir;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdpBlockSpec {
    pub hidden_dim: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub rank: usize,
    pub conv_kernel: usize,
    pub conv_channels: usize,
    pub weight_format: QuantFormat,
    pub pdl_edge: PdlEdge,
}

impl GdpBlockSpec {
    /// Canonical `Dory2.0-4B` GDP `r=3` specification (`24` heads x `128x128`, `conv4`).
    pub const fn dory2() -> Self {
        Self {
            hidden_dim: 2560,
            num_heads: 24,
            head_dim: 128,
            rank: 3,
            conv_kernel: 4,
            conv_channels: 24 * 128 * 3,
            weight_format: QuantFormat::Q8_0,
            pdl_edge: PdlEdge::WaitAndTrigger,
        }
    }

    /// Canonical `Mistral-5-Nano (NemoChonk)` GDP `r=3` specification (`32` heads x `128x128`).
    pub const fn nemochonk() -> Self {
        Self {
            hidden_dim: crate::generated_spec::BLUEPRINT_NC_HIDDEN_DIM_1555_SSOT,
            num_heads: 32,
            head_dim: 128,
            rank: 3,
            conv_kernel: 4,
            conv_channels: 32 * 128 * 3,
            weight_format: QuantFormat::Nvfp4,
            pdl_edge: PdlEdge::WaitAndTrigger,
        }
    }

    #[inline]
    pub const fn ssm_state_bytes(&self) -> usize {
        self.num_heads * self.head_dim * self.head_dim * 4
    }

    #[inline]
    pub const fn conv_state_bytes(&self) -> usize {
        self.conv_kernel.saturating_sub(1) * self.conv_channels * 4
    }

    #[inline]
    pub const fn per_slot_state_bytes(&self) -> usize {
        self.ssm_state_bytes() + self.conv_state_bytes()
    }

    #[inline]
    pub const fn layout(&self) -> BlockStateLayout {
        BlockStateLayout {
            state_kind: BlockStateKind::RecurrentGdp,
            per_slot_bytes: self.per_slot_state_bytes(),
            rollback_reversible: true,
            smem_bytes: 24_576,
            max_grid_y: 64,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GdpBlock {
    spec: GdpBlockSpec,
    max_slots: usize,
    slot_pos: Vec<usize>,
}

impl GdpBlock {
    pub fn new(spec: GdpBlockSpec, max_slots: usize) -> Result<Self, String> {
        if max_slots == 0 {
            return Err("GdpBlock::new: max_slots must be > 0".to_string());
        }
        Ok(Self {
            spec,
            max_slots,
            slot_pos: vec![0; max_slots],
        })
    }

    #[inline]
    pub const fn spec(&self) -> GdpBlockSpec {
        self.spec
    }

    pub fn advance_slot(&mut self, slot: usize, n_tokens: usize) -> Result<usize, String> {
        if slot >= self.max_slots {
            return Err(format!("GdpBlock: slot {slot} >= {}", self.max_slots));
        }
        self.slot_pos[slot] = self.slot_pos[slot].saturating_add(n_tokens);
        Ok(self.slot_pos[slot])
    }
}

impl BlockStateOps for GdpBlock {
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
            return Err(format!("GdpBlock: slot {slot} >= {}", self.max_slots));
        }
        self.slot_pos[slot] = 0;
        Ok(())
    }
    fn rollback_slot(&mut self, slot: usize, n_drop: usize) -> Result<usize, String> {
        if slot >= self.max_slots {
            return Err(format!("GdpBlock: slot {slot} >= {}", self.max_slots));
        }
        let cur = self.slot_pos[slot];
        if n_drop > cur {
            return Err(format!("GdpBlock: n_drop {n_drop} > pos {cur}"));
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
