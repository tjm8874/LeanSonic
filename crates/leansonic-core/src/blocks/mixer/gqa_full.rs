//! Verified `blocks/mixer/gqa_full` — Full-Context GQA Attention Block (`#1529` Milestone B).
//! Shared across `Inkling-2-Mini`, `Muse-Glimmer-1.5` (`13` NoPE Global layers), and `Dory2.0-4B`.

use crate::blocks::{BlockStateKind, BlockStateLayout, BlockStateOps, PdlEdge, QuantFormat};
use crate::generated_low_ir::blueprint_rollback_pos_1529_ir;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GqaFullBlockSpec {
    pub hidden_dim: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub max_ctx: usize,
    pub uses_rope: bool,
    pub kv_elem_bytes: usize,
    pub weight_format: QuantFormat,
    pub pdl_edge: PdlEdge,
}

impl GqaFullBlockSpec {
    /// Canonical `Muse-Glimmer-1.5` Global NoPE GQA specification (`52` Q / `8` KV, `D_h=128`).
    pub const fn muse_glimmer(max_ctx: usize) -> Self {
        Self {
            hidden_dim: 6656,
            num_q_heads: 52,
            num_kv_heads: 8,
            head_dim: 128,
            max_ctx,
            uses_rope: false,
            kv_elem_bytes: 2,
            weight_format: QuantFormat::Nvfp4,
            pdl_edge: PdlEdge::WaitAndTrigger,
        }
    }

    /// Canonical `Dory2.0-4B` Global GQA specification (`20` Q / `4` KV, `D_h=128`).
    pub const fn dory2(max_ctx: usize) -> Self {
        Self {
            hidden_dim: 2560,
            num_q_heads: 20,
            num_kv_heads: 4,
            head_dim: 128,
            max_ctx,
            uses_rope: true,
            kv_elem_bytes: 2,
            weight_format: QuantFormat::Q8_0,
            pdl_edge: PdlEdge::WaitAndTrigger,
        }
    }

    /// Canonical `Inkling-2-Mini` Global NoPE GQA specification (`16` Q / `8` KV, `D_h=128`).
    pub const fn inkling2(max_ctx: usize) -> Self {
        Self {
            hidden_dim: crate::generated_spec::BLUEPRINT_INK2_HIDDEN_DIM_1555_SSOT,
            num_q_heads: 16,
            num_kv_heads: 8,
            head_dim: 128,
            max_ctx,
            uses_rope: false,
            kv_elem_bytes: 2,
            weight_format: QuantFormat::W8A8,
            pdl_edge: PdlEdge::WaitAndTrigger,
        }
    }

    #[inline]
    pub const fn bytes_per_token(&self) -> usize {
        2 * self.num_kv_heads * self.head_dim * self.kv_elem_bytes
    }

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
            smem_bytes: 31_744,
            max_grid_y: 64,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GqaFullBlock {
    spec: GqaFullBlockSpec,
    max_slots: usize,
    slot_pos: Vec<usize>,
}

impl GqaFullBlock {
    pub fn new(spec: GqaFullBlockSpec, max_slots: usize) -> Result<Self, String> {
        if max_slots == 0 {
            return Err("GqaFullBlock::new: max_slots must be > 0".to_string());
        }
        Ok(Self {
            spec,
            max_slots,
            slot_pos: vec![0; max_slots],
        })
    }

    #[inline]
    pub const fn spec(&self) -> GqaFullBlockSpec {
        self.spec
    }

    pub fn commit_tokens(&mut self, slot: usize, n_tokens: usize) -> Result<usize, String> {
        if slot >= self.max_slots {
            return Err(format!("GqaFullBlock: slot {slot} >= {}", self.max_slots));
        }
        let next = self.slot_pos[slot].saturating_add(n_tokens);
        if next > self.spec.max_ctx {
            return Err(format!(
                "GqaFullBlock: next pos {next} > max_ctx {}",
                self.spec.max_ctx
            ));
        }
        self.slot_pos[slot] = next;
        Ok(next)
    }
}

impl BlockStateOps for GqaFullBlock {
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
            return Err(format!("GqaFullBlock: slot {slot} >= {}", self.max_slots));
        }
        self.slot_pos[slot] = 0;
        Ok(())
    }
    fn rollback_slot(&mut self, slot: usize, n_drop: usize) -> Result<usize, String> {
        if slot >= self.max_slots {
            return Err(format!("GqaFullBlock: slot {slot} >= {}", self.max_slots));
        }
        let cur = self.slot_pos[slot];
        if n_drop > cur {
            return Err(format!("GqaFullBlock: n_drop {n_drop} > pos {cur}"));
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
