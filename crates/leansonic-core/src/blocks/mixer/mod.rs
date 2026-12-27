//! Sequence Mixer Blocks (`#1529`).
//!
//! Milestone A pilot blocks:
//! - `gdn`: Gated DeltaNet recurrent/chunkwise-WY linear attention (`Qwen4`, `Qwen3.8`)
//! - `qsa`: Query-Sparse Attention with INT8 KV & Top-K block indexer (`Qwen4`, `Qwen3.8`)

pub mod gdn;
pub mod qsa;

use crate::blocks::{BlockStateLayout, BlockStateOps};

pub use gdn::{GdnBlock, GdnBlockSpec};
pub use qsa::{QsaBlock, QsaBlockSpec, QsaKvQuantMode};

/// Zero-cost static-dispatch enum over all verified sequence mixer blocks.
pub enum MixerBlock {
    Gdn(GdnBlock),
    Qsa(QsaBlock),
}

impl BlockStateOps for MixerBlock {
    #[inline]
    fn state_layout(&self) -> BlockStateLayout {
        match self {
            Self::Gdn(b) => b.state_layout(),
            Self::Qsa(b) => b.state_layout(),
        }
    }

    #[inline]
    fn max_slots(&self) -> usize {
        match self {
            Self::Gdn(b) => b.max_slots(),
            Self::Qsa(b) => b.max_slots(),
        }
    }

    #[inline]
    fn slot_pos(&self, slot: usize) -> usize {
        match self {
            Self::Gdn(b) => b.slot_pos(slot),
            Self::Qsa(b) => b.slot_pos(slot),
        }
    }

    #[inline]
    fn reset_slot(&mut self, slot: usize) -> Result<(), String> {
        match self {
            Self::Gdn(b) => b.reset_slot(slot),
            Self::Qsa(b) => b.reset_slot(slot),
        }
    }

    #[inline]
    fn rollback_slot(&mut self, slot: usize, n_drop: usize) -> Result<usize, String> {
        match self {
            Self::Gdn(b) => b.rollback_slot(slot, n_drop),
            Self::Qsa(b) => b.rollback_slot(slot, n_drop),
        }
    }

    #[inline]
    fn snapshot_bytes(&self, slot: usize) -> usize {
        match self {
            Self::Gdn(b) => b.snapshot_bytes(slot),
            Self::Qsa(b) => b.snapshot_bytes(slot),
        }
    }
}
