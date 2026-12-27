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

    pub const fn qwen4() -> Self {
        Self {
            hidden_dim: crate::generated_spec::BLUEPRINT_Q4_HIDDEN_DIM_1555_SSOT,
            vocab_size: crate::generated_spec::BLUEPRINT_Q4_VOCAB_1555_SSOT,
            weight_format: QuantFormat::Bf16,
            use_cauchy_schwarz_cert: true,
        }
    }

    pub const fn qwen38() -> Self {
        Self {
            hidden_dim: crate::generated_spec::BLUEPRINT_Q38_HIDDEN_DIM_1555_SSOT,
            vocab_size: crate::generated_spec::BLUEPRINT_Q38_VOCAB_1555_SSOT,
            weight_format: QuantFormat::Flist,
            use_cauchy_schwarz_cert: true,
        }
    }

    pub const fn inkling2() -> Self {
        Self {
            hidden_dim: crate::generated_spec::BLUEPRINT_INK2_HIDDEN_DIM_1555_SSOT,
            vocab_size: crate::generated_spec::BLUEPRINT_INK2_VOCAB_1555_SSOT,
            weight_format: QuantFormat::W8A8,
            use_cauchy_schwarz_cert: true,
        }
    }

    pub const fn nemochonk() -> Self {
        Self {
            hidden_dim: crate::generated_spec::BLUEPRINT_NC_HIDDEN_DIM_1555_SSOT,
            vocab_size: crate::generated_spec::BLUEPRINT_NC_VOCAB_1555_SSOT,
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
