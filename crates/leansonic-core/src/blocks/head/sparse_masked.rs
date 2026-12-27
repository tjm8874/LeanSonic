//! Verified `blocks/head/sparse_masked` — Sparse-Tile Grammar-Masked LM Head (`#1529` Milestone B).
//! Used by `Dory2.0-4B` (`131,072` vocab, `Q8_0` sparse tile + batched named-tool argmax).

use crate::blocks::{BlockStateKind, BlockStateLayout, QuantFormat};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SparseMaskedHeadSpec {
    pub hidden_dim: usize,
    pub vocab_size: usize,
    pub tile_rows: usize,
    pub weight_format: QuantFormat,
}

impl SparseMaskedHeadSpec {
    pub const fn dory2() -> Self {
        Self {
            hidden_dim: 2560,
            vocab_size: 131_072,
            tile_rows: 16,
            weight_format: QuantFormat::Q8_0,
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
pub struct SparseMaskedHeadBlock {
    pub spec: SparseMaskedHeadSpec,
}
