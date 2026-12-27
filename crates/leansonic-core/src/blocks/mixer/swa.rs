//! Verified `blocks/mixer/swa` — Sliding-Window Attention (`SWA`) Ring Block (`#1529` Milestone B).
//! Shared across `Inkling-2-Mini` and `Muse-Glimmer-1.5` (`39` SWA layers, `W=2048`).

use crate::blocks::{BlockStateKind, BlockStateLayout, BlockStateOps, PdlEdge, QuantFormat};
use crate::generated_low_ir::blueprint_rollback_pos_1529_ir;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SwaBlockSpec {
    pub hidden_dim: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub window_size: usize,
    pub ring_cap: usize,
    pub kv_elem_bytes: usize,
    pub weight_format: QuantFormat,
    pub pdl_edge: PdlEdge,
}

impl SwaBlockSpec {
    /// Canonical `Muse-Glimmer-1.5` SWA specification (`52` Q / `8` KV, `D_h=128`, `W=2048`).
    pub const fn muse_glimmer() -> Self {
        Self {
            hidden_dim: 6656,
            num_q_heads: 52,
            num_kv_heads: 8,
            head_dim: 128,
            window_size: 2048,
            ring_cap: 2048,
            kv_elem_bytes: 2, // BF16
            weight_format: QuantFormat::Nvfp4,
            pdl_edge: PdlEdge::WaitAndTrigger,
        }
    }

    /// Canonical `Inkling-2-Mini` SWA specification.
    pub const fn inkling2(window_size: usize) -> Self {
        Self {
            hidden_dim: 2304,
            num_q_heads: 32,
            num_kv_heads: 8,
            head_dim: 128,
            window_size,
            ring_cap: window_size,
            kv_elem_bytes: 2,
            weight_format: QuantFormat::Nvfp4,
            pdl_edge: PdlEdge::WaitAndTrigger,
        }
    }

    #[inline]
    pub const fn bytes_per_token(&self) -> usize {
        2 * self.num_kv_heads * self.head_dim * self.kv_elem_bytes
    }

    #[inline]
    pub const fn per_slot_state_bytes(&self) -> usize {
        self.ring_cap.saturating_mul(self.bytes_per_token())
    }

    #[inline]
    pub const fn window_start(&self, pos: usize) -> usize {
        (pos + 1).saturating_sub(self.window_size)
    }

    #[inline]
    pub const fn layout(&self) -> BlockStateLayout {
        BlockStateLayout {
            state_kind: BlockStateKind::KvSwaRing,
            per_slot_bytes: self.per_slot_state_bytes(),
            rollback_reversible: true,
            smem_bytes: 31_744,
            max_grid_y: 64,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SwaBlock {
    spec: SwaBlockSpec,
    max_slots: usize,
    slot_pos: Vec<usize>,
}

impl SwaBlock {
    pub fn new(spec: SwaBlockSpec, max_slots: usize) -> Result<Self, String> {
        if max_slots == 0 {
            return Err("SwaBlock::new: max_slots must be > 0".to_string());
        }
        Ok(Self {
            spec,
            max_slots,
            slot_pos: vec![0; max_slots],
        })
    }

    #[inline]
    pub const fn spec(&self) -> SwaBlockSpec {
        self.spec
    }

    pub fn commit_tokens(&mut self, slot: usize, n_tokens: usize) -> Result<usize, String> {
        if slot >= self.max_slots {
            return Err(format!("SwaBlock: slot {slot} >= {}", self.max_slots));
        }
        self.slot_pos[slot] = self.slot_pos[slot].saturating_add(n_tokens);
        Ok(self.slot_pos[slot])
    }
}

impl BlockStateOps for SwaBlock {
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
            return Err(format!("SwaBlock: slot {slot} >= {}", self.max_slots));
        }
        self.slot_pos[slot] = 0;
        Ok(())
    }
    fn rollback_slot(&mut self, slot: usize, n_drop: usize) -> Result<usize, String> {
        if slot >= self.max_slots {
            return Err(format!("SwaBlock: slot {slot} >= {}", self.max_slots));
        }
        let cur = self.slot_pos[slot];
        if n_drop > cur {
            return Err(format!("SwaBlock: n_drop {n_drop} > pos {cur}"));
        }
        self.slot_pos[slot] = blueprint_rollback_pos_1529_ir(cur as u64, n_drop as u64) as usize;
        Ok(self.slot_pos[slot])
    }
    #[inline]
    fn snapshot_bytes(&self, slot: usize) -> usize {
        if slot < self.max_slots {
            self.slot_pos[slot]
                .min(self.spec.ring_cap)
                .saturating_mul(self.spec.bytes_per_token())
        } else {
            0
        }
    }
}
