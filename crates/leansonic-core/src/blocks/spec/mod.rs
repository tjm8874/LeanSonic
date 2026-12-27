//! Speculative Drafter Blocks (`#1529`, `#1554` Wave 2A).

pub mod dflash2;
pub mod dflash2_compact_host;
pub mod dflash2_w8_host;
pub mod dmtp_host;
pub mod dspark_host;
pub mod mtp;
pub mod mtp_host;

use crate::blocks::{BlockStateLayout, BlockStateOps};

pub use dflash2::{DFlash2Block, DFlash2BlockSpec, DFlash2GraphRunner, Df2SharedCertHead};
pub use mtp::{
    Group32Ref, MtpBlock, MtpBlockSpec, Q4Ref, SpecStats, SpecTargetModel, SpecVerifyRunner,
};

/// Zero-cost static-dispatch enum over all verified speculative drafter blocks.
pub enum SpecBlock {
    DFlash2(DFlash2Block),
    Mtp(MtpBlock),
}

impl SpecBlock {
    /// Model hidden dimension enforced by this speculative drafter block (`#1570`).
    #[inline]
    pub const fn hidden_dim(&self) -> usize {
        match self {
            Self::DFlash2(b) => b.spec().hidden_dim,
            Self::Mtp(b) => b.spec().hidden_dim,
        }
    }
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
