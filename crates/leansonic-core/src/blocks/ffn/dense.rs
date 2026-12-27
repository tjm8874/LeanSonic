//! Verified `blocks/ffn/dense` — Dense SwiGLU / ReLU^2 FFN Block (`#1529` Milestone B).
//! Shared across `Muse-Glimmer-1.5` (SwiGLU NVFP4) and `Dory2.0-4B` (ReLU^2 Q8_0).

use crate::blocks::{BlockStateKind, BlockStateLayout, PdlEdge, QuantFormat};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DenseActivation {
    SwiGlu,
    ReluSquared,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DenseFfnSpec {
    pub hidden_dim: usize,
    pub inter_dim: usize,
    pub activation: DenseActivation,
    pub weight_format: QuantFormat,
    pub pdl_edge: PdlEdge,
}

impl DenseFfnSpec {
    pub const fn muse_glimmer() -> Self {
        Self {
            hidden_dim: 6656,
            inter_dim: 19_968,
            activation: DenseActivation::SwiGlu,
            weight_format: QuantFormat::Nvfp4,
            pdl_edge: PdlEdge::WaitAndTrigger,
        }
    }

    pub const fn dory2() -> Self {
        Self {
            hidden_dim: 2560,
            inter_dim: 8960,
            activation: DenseActivation::ReluSquared,
            weight_format: QuantFormat::Q8_0,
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
pub struct DenseFfnBlock {
    pub spec: DenseFfnSpec,
}
