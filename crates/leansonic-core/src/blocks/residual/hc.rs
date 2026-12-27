//! Verified `blocks/residual/hc` — Hyper-Connection Multi-Stream Residual (`#1529` Milestone B).

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HcResidualSpec {
    pub hidden_dim: usize,
    pub streams: usize,
    pub rank: usize,
}

impl HcResidualSpec {
    pub const fn qwen4() -> Self {
        Self {
            hidden_dim: 2048,
            streams: 4,
            rank: 128,
        }
    }

    pub const fn qwen38() -> Self {
        Self {
            hidden_dim: 2560,
            streams: 4,
            rank: 320,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HcResidualBlock {
    pub spec: HcResidualSpec,
}
