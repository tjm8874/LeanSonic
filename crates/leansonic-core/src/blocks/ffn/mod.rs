//! Feed-Forward Network Blocks (`#1529` Milestone B).

pub mod dense;
pub mod routed_moe;

use crate::blocks::BlockStateLayout;

pub use dense::{DenseActivation, DenseFfnBlock, DenseFfnSpec};
pub use routed_moe::{RoutedMoeBlock, RoutedMoeSpec};

/// Zero-cost static-dispatch enum over all verified FFN blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FfnBlock {
    Dense(DenseFfnBlock),
    RoutedMoe(RoutedMoeBlock),
}

impl FfnBlock {
    #[inline]
    pub const fn state_layout(&self) -> BlockStateLayout {
        match self {
            Self::Dense(b) => b.spec.layout(),
            Self::RoutedMoe(b) => b.spec.layout(),
        }
    }

    #[inline]
    pub const fn hidden_dim(&self) -> usize {
        match self {
            Self::Dense(b) => b.spec.hidden_dim,
            Self::RoutedMoe(b) => b.spec.hidden_dim,
        }
    }
}
