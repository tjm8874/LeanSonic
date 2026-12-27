//! Speculative Drafter Blocks (`#1529`).

pub mod dflash2;
pub mod mtp;

use crate::blocks::{BlockStateLayout, BlockStateOps};

pub use dflash2::{DFlash2Block, DFlash2BlockSpec, DFlash2GraphRunner};
pub use mtp::{MtpBlock, MtpBlockSpec};

/// Zero-cost static-dispatch enum over all verified speculative drafter blocks.
pub enum SpecBlock {
    DFlash2(DFlash2Block),
    Mtp(MtpBlock),
}

impl BlockStateOps for SpecBlock {
    #[inline]
    fn state_layout(&self) -> BlockStateLayout {
        match self {
            Self::DFlash2(b) => b.state_layout(),
            Self::Mtp(b) => b.state_layout(),
        }
    }

    #[inline]
    fn max_slots(&self) -> usize {
        match self {
            Self::DFlash2(b) => b.max_slots(),
            Self::Mtp(b) => b.max_slots(),
        }
    }

    #[inline]
    fn slot_pos(&self, slot: usize) -> usize {
        match self {
            Self::DFlash2(b) => b.slot_pos(slot),
            Self::Mtp(b) => b.slot_pos(slot),
        }
    }

    #[inline]
    fn reset_slot(&mut self, slot: usize) -> Result<(), String> {
        match self {
            Self::DFlash2(b) => b.reset_slot(slot),
            Self::Mtp(b) => b.reset_slot(slot),
        }
    }

    #[inline]
    fn rollback_slot(&mut self, slot: usize, n_drop: usize) -> Result<usize, String> {
        match self {
            Self::DFlash2(b) => b.rollback_slot(slot, n_drop),
            Self::Mtp(b) => b.rollback_slot(slot, n_drop),
        }
    }

    #[inline]
    fn snapshot_bytes(&self, slot: usize) -> usize {
        match self {
            Self::DFlash2(b) => b.snapshot_bytes(slot),
            Self::Mtp(b) => b.snapshot_bytes(slot),
        }
    }
}
