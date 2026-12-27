//! Verified `blocks/residual/wide_res` — Wide Multi-Stream Residual (`#1529` Milestone B).

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WideResSpec {
    pub hidden_dim: usize,
    pub streams: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WideResBlock {
    pub spec: WideResSpec,
}
