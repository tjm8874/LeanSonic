//! Verified `blocks/ffn/routed_moe` — Routed Mixture-of-Experts FFN Block (`#1529` Milestone B).

use crate::blocks::{BlockStateKind, BlockStateLayout, PdlEdge, QuantFormat};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RoutedMoeSpec {
    pub hidden_dim: usize,
    pub moe_inter_dim: usize,
    pub num_experts: usize,
    pub top_k: usize,
    pub has_shared_expert: bool,
    pub weight_format: QuantFormat,
    pub pdl_edge: PdlEdge,
}

impl RoutedMoeSpec {
    pub const fn qwen4() -> Self {
        Self {
            hidden_dim: 2048,
            moe_inter_dim: 512,
            num_experts: 256,
            top_k: 8,
            has_shared_expert: true,
            weight_format: QuantFormat::Nvfp4,
            pdl_edge: PdlEdge::WaitAndTrigger,
        }
    }

    pub const fn nemochonk() -> Self {
        Self {
            hidden_dim: crate::generated_spec::BLUEPRINT_NC_HIDDEN_DIM_1555_SSOT,
            moe_inter_dim: 1024,
            num_experts: 512,
            top_k: 8,
            has_shared_expert: true,
            weight_format: QuantFormat::Nvfp4,
            pdl_edge: PdlEdge::WaitAndTrigger,
        }
    }

    pub const fn qwen38() -> Self {
        Self {
            hidden_dim: crate::generated_spec::BLUEPRINT_Q38_HIDDEN_DIM_1555_SSOT,
            moe_inter_dim: 768,
            num_experts: 512,
            top_k: 10,
            has_shared_expert: true,
            weight_format: QuantFormat::Flist,
            pdl_edge: PdlEdge::WaitAndTrigger,
        }
    }

    pub const fn inkling2() -> Self {
        Self {
            hidden_dim: crate::generated_spec::BLUEPRINT_INK2_HIDDEN_DIM_1555_SSOT,
            moe_inter_dim: 768,
            num_experts: 128,
            top_k: 8,
            has_shared_expert: true,
            weight_format: QuantFormat::W8A8,
            pdl_edge: PdlEdge::WaitAndTrigger,
        }
    }

    #[inline]
    pub const fn layout(&self) -> BlockStateLayout {
        BlockStateLayout {
            state_kind: BlockStateKind::None,
            per_slot_bytes: 0,
            rollback_reversible: true,
            smem_bytes: 31_744,
            max_grid_y: 64,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RoutedMoeBlock {
    pub spec: RoutedMoeSpec,
}
