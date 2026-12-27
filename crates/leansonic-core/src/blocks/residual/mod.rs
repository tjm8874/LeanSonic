//! Residual Stream & Recurrent Loop Topology Blocks (`#1529` Milestone B).

pub mod hc;
pub mod recurrent_loop;
pub mod wide_res;

pub use hc::{HcResidualBlock, HcResidualSpec};
pub use recurrent_loop::{RecurrentLoopBlock, RecurrentLoopSpec};
pub use wide_res::{WideResBlock, WideResSpec};

/// Zero-cost static-dispatch enum over all verified residual / loop topologies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResidualBlock {
    Standard,
    HyperConnection(HcResidualBlock),
    WideRes(WideResBlock),
    RecurrentLoop(RecurrentLoopBlock),
}

impl ResidualBlock {
    #[inline]
    pub const fn stream_count(&self) -> usize {
        match self {
            Self::Standard | Self::RecurrentLoop(_) => 1,
            Self::HyperConnection(b) => b.spec.streams,
            Self::WideRes(b) => b.spec.streams,
        }
    }
}
