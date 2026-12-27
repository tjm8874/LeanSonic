//! Verified `blocks/head/certified_head` — Cauchy-Schwarz Certified LM Head (`#1529` Milestone B).

use crate::blocks::{BlockStateKind, BlockStateLayout, QuantFormat};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CertifiedHeadSpec {
    pub hidden_dim: usize,
    pub vocab_size: usize,
    pub weight_format: QuantFormat,
    pub use_cauchy_schwarz_cert: bool,
}

impl CertifiedHeadSpec {
    pub const fn muse_glimmer() -> Self {
        Self {
            hidden_dim: 6656,
            vocab_size: 202_752,
            weight_format: QuantFormat::Nvfp4,
            use_cauchy_schwarz_cert: true,
        }
    }

    #[inline]
    pub const fn layout(&self) -> BlockStateLayout {
        BlockStateLayout {
            state_kind: BlockStateKind::None,
            per_slot_bytes: 0,
            rollback_reversible: true,
            smem_bytes: 16_384,
            max_grid_y: 64,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CertifiedHeadBlock {
    pub spec: CertifiedHeadSpec,
}
