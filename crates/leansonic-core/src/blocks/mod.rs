//! Issue `#1529`: Composable Verified Model-Block Architecture.
//!
//! Zero-cost static-dispatch building blocks (`MixerBlock`, `SpecBlock`, and Milestone B
//! `FfnBlock` / `ResidualBlock` / `MemoryBlock` / `HeadBlock`) with typed PDL/Epilogue fusion
//! hooks (`PreNormInput`, `PostNormOutput`, `PdlEdge`) and unified state lifecycle
//! (`BlockStateOps`, `BlockGraphHooks`).
//!
//! **Absolute Performance Invariant**:
//! - Zero `dyn Trait` virtual dispatch on hot paths; all runtime dispatch uses static `enum`
//!   monomorphization (`+0 ns`, `+0 B` VRAM) and preserves full CUDA Graph capture.

pub mod dense_quant_block;
pub mod ffn;
pub mod gdn_qsa_engram_moe;
pub mod gdn_qsa_moe;
pub mod gdp_dsa_moe;
pub mod head;
pub mod loop_gdp_gqa;
pub mod memory;
pub mod mixer;
pub mod residual;
pub mod spec;
pub mod swa_gqa_dense_nvfp4;
pub mod swa_gqa_routed_moe;

use crate::cuda_ffi::{CUdeviceptr, CUstream};
use crate::generated_spec::{
    BLUEPRINT_CUDA_MAX_GRID_Y_1529_SSOT, BLUEPRINT_SM120_SMEM_2CTA_1529_SSOT,
    BLUEPRINT_SM120_SMEM_64K_1529_SSOT,
};

pub use ffn::FfnBlock;
pub use head::HeadBlock;
pub use memory::MemoryBlock;
pub use mixer::MixerBlock;
pub use residual::ResidualBlock;
pub use spec::SpecBlock;

/// Quantization / storage format carried across block boundaries (mirrors Lean 4 `QuantFmt`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QuantFormat {
    Bf16,
    Fp16,
    Fp32,
    W8A8,
    Mxfp8,
    Nvfp4,
    Flist,
    Int8Group32,
    Int8Group64,
    Q8_0,
}

/// State slot classification owned by a stateful block (mirrors Lean 4 `StateKind`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BlockStateKind {
    None,
    KvFull,
    KvSwaRing,
    RecurrentGdn,
    RecurrentGdp,
    PleConv,
    DrafterRing,
}

/// Typed Blackwell Programmatic Dependent Launch (`PDL`) synchronization edge between
/// adjacent fused blocks (`#1529` Section 2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PdlEdge {
    /// No PDL wait/trigger on this boundary (legacy / eager boundary).
    None,
    /// Block waits on upstream `griddepcontrol.wait` before reading activation input.
    WaitOnly,
    /// Block emits `griddepcontrol.launch_dependents` once outputs are ready.
    TriggerOnly,
    /// Full pipelined interior block: waits on upstream and triggers downstream.
    WaitAndTrigger,
}

/// Typed pre-norm input descriptor allowing adjacent blocks to preserve fused
/// `RMSNorm + QKV + Quant` or `RMSNorm + MoE Router` boundaries without extra launches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PreNormInput {
    pub hidden_ptr: CUdeviceptr,
    pub normed_ptr: Option<CUdeviceptr>,
    pub quant_codes_ptr: Option<CUdeviceptr>,
    pub quant_scales_ptr: Option<CUdeviceptr>,
    pub hidden_dim: usize,
    pub batch_rows: usize,
    pub format: QuantFormat,
    pub pdl_in: PdlEdge,
}

/// Typed post-norm / epilogue output descriptor preserving fused residual-add and
/// shared-expert epilogue boundaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PostNormOutput {
    pub out_ptr: CUdeviceptr,
    pub residual_ptr: Option<CUdeviceptr>,
    pub fuse_residual_add: bool,
    pub out_dim: usize,
    pub batch_rows: usize,
    pub format: QuantFormat,
    pub pdl_out: PdlEdge,
}

/// Blackwell physical contract & VRAM budget summary exported by every verified block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockStateLayout {
    pub state_kind: BlockStateKind,
    pub per_slot_bytes: usize,
    pub rollback_reversible: bool,
    pub smem_bytes: usize,
    pub max_grid_y: usize,
}

impl BlockStateLayout {
    /// Blackwell `sm_120` 2-CTA/SM L1-preserving SMEM ceiling (`31,744 B`, Lean SSOT).
    pub const SM120_SMEM_2CTA_MAX: usize = BLUEPRINT_SM120_SMEM_2CTA_1529_SSOT;
    /// Blackwell `sm_120` 64 KiB carveout SMEM ceiling (`65,536 B`, Lean SSOT).
    pub const SM120_SMEM_64K_MAX: usize = BLUEPRINT_SM120_SMEM_64K_1529_SSOT;
    /// CUDA hardware `gridDim.y` upper bound (`65,535`, Lean SSOT).
    pub const CUDA_MAX_GRID_Y: usize = BLUEPRINT_CUDA_MAX_GRID_Y_1529_SSOT;

    /// Total state bytes across `max_slots` concurrent sequence slots.
    #[inline]
    pub const fn total_bytes(&self, max_slots: usize) -> usize {
        self.per_slot_bytes.saturating_mul(max_slots)
    }

    /// Returns `true` iff this block respects Blackwell SMEM carveout and `grid.y` bounds.
    #[inline]
    pub const fn respects_blackwell_cliffs(&self) -> bool {
        self.smem_bytes <= Self::SM120_SMEM_64K_MAX && self.max_grid_y <= Self::CUDA_MAX_GRID_Y
    }
}

/// Unified state lifecycle protocol implemented by every stateful block (`gdn`, `qsa`, `dflash2`,
/// and Milestone B `gdp`, `dsa`, `swa`, `gqa_full`, `ple_engram`).
///
/// Dispatched statically via concrete types or `enum` match — never via `dyn BlockStateOps`
/// on GPU decode/verify hot paths.
pub trait BlockStateOps {
    /// Returns the block's static physical layout & state footprint.
    fn state_layout(&self) -> BlockStateLayout;

    /// Number of active slots managed by this block instance.
    fn max_slots(&self) -> usize;

    /// Current logical sequence length / position of `slot`.
    fn slot_pos(&self, slot: usize) -> usize;

    /// Resets `slot` back to position `0` (non-blocking stream contract `#1521`).
    fn reset_slot(&mut self, slot: usize) -> Result<(), String>;

    /// Rolls `slot` back by `n_drop` tokens (`0-ULP` reversible for speculative verify / cancel).
    fn rollback_slot(&mut self, slot: usize, n_drop: usize) -> Result<usize, String>;

    /// Snapshot byte size required to serialize `slot`'s live state into `UnifiedPrefixParkPool`.
    fn snapshot_bytes(&self, slot: usize) -> usize;
}

/// CUDA Graph capture hooks implemented by blocks that participate in `GraphCachePool`.
pub trait BlockGraphHooks {
    /// Returns `true` iff this block's decode/draft path is safe to capture inside a CUDA Graph.
    fn supports_cuda_graph(&self) -> bool;

    /// Invalidates any internally cached CUDA Graphs with `#913` pre-drop synchronization.
    fn invalidate_graphs(&mut self, stream: Option<CUstream>) -> Result<(), String>;
}

/// Lean 4 SSOT `#1668` loop-step & SWA ring-window safety helpers shared across composable blocks.
impl BlockStateLayout {
    #[inline]
    pub fn loop_step_in_bounds(step: usize, limit: usize) -> bool {
        crate::generated_low_ir::block_loop_idx_lt_1668_ir(step as u64, limit as u64)
    }

    #[inline]
    pub fn swa_slot_in_bounds(pos: usize, window_cap: usize) -> bool {
        crate::generated_low_ir::swa_ring_slot_in_bounds_1668_ir(pos as u64, window_cap as u64)
    }

    #[inline]
    pub fn swa_rewind_fits_window(target_pos: usize, cur_pos: usize, window_cap: usize) -> bool {
        crate::generated_low_ir::swa_rewind_within_window_1668_ir(
            target_pos as u64,
            cur_pos as u64,
            window_cap as u64,
        )
    }
}
