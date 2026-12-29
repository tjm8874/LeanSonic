//! Memory / Parametric Lookup Embedding (`PLE` / Engram) Blocks (`#1529` Milestone B).

pub mod bounded_kv;
pub mod ple_engram;
pub mod tiered_engram;

use crate::blocks::{BlockStateLayout, BlockStateOps};

pub use bounded_kv::{BoundedKvMode, BoundedKvSharedBuffers, BoundedMergeFrame};
pub use ple_engram::{PleEngramBlock, PleEngramSpec};

/// Zero-cost static-dispatch enum over optional memory blocks.
#[derive(Debug, Clone)]
pub enum MemoryBlock {
    None,
    PleEngram(PleEngramBlock),
}

impl MemoryBlock {
    #[inline]
    pub const fn hidden_dim(&self) -> Option<usize> {
        match self {
            Self::None => None,
            Self::PleEngram(b) => Some(b.spec().hidden_dim),
        }
    }

    #[inline]
    pub fn state_layout(&self) -> Option<BlockStateLayout> {
        match self {
            Self::None => None,
            Self::PleEngram(b) => Some(b.state_layout()),
        }
    }

    #[inline]
    pub fn reset_slot(&mut self, slot: usize) -> Result<(), String> {
        match self {
            Self::None => Ok(()),
            Self::PleEngram(b) => b.reset_slot(slot),
        }
    }

    #[inline]
    pub fn rollback_slot(&mut self, slot: usize, n_drop: usize) -> Result<usize, String> {
        match self {
            Self::None => Ok(0),
            Self::PleEngram(b) => b.rollback_slot(slot, n_drop),
        }
    }

    #[inline]
    pub fn snapshot_bytes(&self, slot: usize) -> usize {
        match self {
            Self::None => 0,
            Self::PleEngram(b) => b.snapshot_bytes(slot),
        }
    }
}
