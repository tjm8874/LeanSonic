//! Sequence Mixer Blocks (`#1529`).
//!
//! All 6 verified Blackwell sequence mixers under zero-cost static-dispatch enum `MixerBlock`:
//! - `gdn`: Gated DeltaNet (`Qwen4`, `Qwen3.8`)
//! - `gdp`: Gated DeltaProduct `r=3` (`NemoChonk`, `Dory2`)
//! - `qsa`: Query-Sparse Attention (`Qwen4`, `Qwen3.8`)
//! - `dsa`: Sparse MQA Indexer Attention (`NemoChonk`)
//! - `swa`: Sliding-Window Attention (`Inkling-2`, `Muse-Glimmer`)
//! - `gqa_full`: Full-Context GQA (`Inkling-2`, `Muse-Glimmer`, `Dory2`)

pub mod dsa;
pub mod gdn;
pub mod gdp;
pub mod gqa_full;
pub mod qsa;
pub mod swa;

use crate::blocks::{BlockStateLayout, BlockStateOps};

pub use dsa::{DsaBlock, DsaBlockSpec};
pub use gdn::{GdnBlock, GdnBlockSpec};
pub use gdp::{GdpBlock, GdpBlockSpec};
pub use gqa_full::{GqaFullBlock, GqaFullBlockSpec};
pub use qsa::{QsaBlock, QsaBlockSpec, QsaKvQuantMode};
pub use swa::{SwaBlock, SwaBlockSpec};

/// Zero-cost static-dispatch enum over all verified sequence mixer blocks.
pub enum MixerBlock {
    Gdn(GdnBlock),
    Gdp(GdpBlock),
    Qsa(QsaBlock),
    Dsa(DsaBlock),
    Swa(SwaBlock),
    GqaFull(GqaFullBlock),
}

impl MixerBlock {
    /// Model hidden dimension enforced by this sequence mixer block (`#1570`).
    #[inline]
    pub const fn hidden_dim(&self) -> usize {
        match self {
            Self::Gdn(b) => b.spec().hidden_dim,
            Self::Gdp(b) => b.spec().hidden_dim,
            Self::Qsa(b) => b.spec().hidden_dim,
            Self::Dsa(b) => b.spec().hidden_dim,
            Self::Swa(b) => b.spec().hidden_dim,
            Self::GqaFull(b) => b.spec().hidden_dim,
        }
    }
}

impl BlockStateOps for MixerBlock {
    #[inline]
    fn state_layout(&self) -> BlockStateLayout {
        match self {
            Self::Gdn(b) => b.state_layout(),
            Self::Gdp(b) => b.state_layout(),
            Self::Qsa(b) => b.state_layout(),
            Self::Dsa(b) => b.state_layout(),
            Self::Swa(b) => b.state_layout(),
            Self::GqaFull(b) => b.state_layout(),
        }
    }

    #[inline]
    fn max_slots(&self) -> usize {
        match self {
            Self::Gdn(b) => b.max_slots(),
            Self::Gdp(b) => b.max_slots(),
            Self::Qsa(b) => b.max_slots(),
            Self::Dsa(b) => b.max_slots(),
            Self::Swa(b) => b.max_slots(),
            Self::GqaFull(b) => b.max_slots(),
        }
    }

    #[inline]
    fn slot_pos(&self, slot: usize) -> usize {
        match self {
            Self::Gdn(b) => b.slot_pos(slot),
            Self::Gdp(b) => b.slot_pos(slot),
            Self::Qsa(b) => b.slot_pos(slot),
            Self::Dsa(b) => b.slot_pos(slot),
            Self::Swa(b) => b.slot_pos(slot),
            Self::GqaFull(b) => b.slot_pos(slot),
        }
    }

    #[inline]
    fn reset_slot(&mut self, slot: usize) -> Result<(), String> {
        match self {
            Self::Gdn(b) => b.reset_slot(slot),
            Self::Gdp(b) => b.reset_slot(slot),
            Self::Qsa(b) => b.reset_slot(slot),
            Self::Dsa(b) => b.reset_slot(slot),
            Self::Swa(b) => b.reset_slot(slot),
            Self::GqaFull(b) => b.reset_slot(slot),
        }
    }

    #[inline]
    fn rollback_slot(&mut self, slot: usize, n_drop: usize) -> Result<usize, String> {
        match self {
            Self::Gdn(b) => b.rollback_slot(slot, n_drop),
            Self::Gdp(b) => b.rollback_slot(slot, n_drop),
            Self::Qsa(b) => b.rollback_slot(slot, n_drop),
            Self::Dsa(b) => b.rollback_slot(slot, n_drop),
            Self::Swa(b) => b.rollback_slot(slot, n_drop),
            Self::GqaFull(b) => b.rollback_slot(slot, n_drop),
        }
    }

    #[inline]
    fn snapshot_bytes(&self, slot: usize) -> usize {
        match self {
            Self::Gdn(b) => b.snapshot_bytes(slot),
            Self::Gdp(b) => b.snapshot_bytes(slot),
            Self::Qsa(b) => b.snapshot_bytes(slot),
            Self::Dsa(b) => b.snapshot_bytes(slot),
            Self::Swa(b) => b.snapshot_bytes(slot),
            Self::GqaFull(b) => b.snapshot_bytes(slot),
        }
    }
}
