//! Language Model Head Blocks (`#1529` Milestone B).

pub mod certified_head;
pub mod nc_cert_head;
pub mod sparse_masked;

use crate::blocks::BlockStateLayout;

pub use certified_head::{
    Bf16TcCertHeadGpu, Bf16TcShortlistResult, CertHeadProxyMode, CertifiedHeadBlock,
    CertifiedHeadSpec,
};
pub use sparse_masked::{SparseMaskedHeadBlock, SparseMaskedHeadSpec};

/// Zero-cost static-dispatch enum over all verified LM head blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeadBlock {
    CertifiedHead(CertifiedHeadBlock),
    SparseMasked(SparseMaskedHeadBlock),
}

impl HeadBlock {
    #[inline]
    pub const fn hidden_dim(&self) -> usize {
        match self {
            Self::CertifiedHead(b) => b.spec.hidden_dim,
            Self::SparseMasked(b) => b.spec.hidden_dim,
        }
    }

    #[inline]
    pub const fn vocab_size(&self) -> usize {
        match self {
            Self::CertifiedHead(b) => b.spec.vocab_size,
            Self::SparseMasked(b) => b.spec.vocab_size,
        }
    }

    #[inline]
    pub const fn state_layout(&self) -> BlockStateLayout {
        match self {
            Self::CertifiedHead(b) => b.spec.layout(),
            Self::SparseMasked(b) => b.spec.layout(),
        }
    }
}
