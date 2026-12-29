//! Thin `Qwen3.8` re-export of shared [`crate::blocks::memory::tiered_engram`] (`#1650`).
pub use crate::blocks::memory::tiered_engram::*;

pub const CUDA_ENGRAM_SRC: &str = include_str!("../../../kernels/qwen38_engram_sm120.cu");
