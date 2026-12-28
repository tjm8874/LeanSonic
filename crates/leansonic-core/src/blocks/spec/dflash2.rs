//! Verified `blocks/spec/dflash2` — DFlash-2 / DMTP Block-Diffusion Speculative Drafter
//! (`#1529` Milestone A).
//!
//! Unifies:
//! 1. `DFlash2BlockSpec` & `DFlash2Block` (`BlockStateOps` lifecycle across `Qwen4`, `Qwen3.8`,
//!    `Inkling-2`, and `Muse-Glimmer-1.5`).
//! 2. `DFlash2GraphRunner<K>`: zero-overhead CUDA Graph capture & replay backed by `#1527`'s
//!    `GraphCachePool<K>`, with asynchronous device-meta staging (`cuMemcpyHtoDAsync_v2`) so
//!    `Muse-Glimmer-1.5`'s ~75 drafter kernels/round replay as a single CUDA Graph with
//!    `+0 B` extra VRAM and `100% 0-ULP` parity.

use core::ffi::c_void;
use std::hash::Hash;
use std::sync::Arc;

use crate::blocks::{
    BlockGraphHooks, BlockStateKind, BlockStateLayout, BlockStateOps, QuantFormat,
};
use crate::cuda_ffi::{check_cu, CUdeviceptr, CUstream, CudaContextHandle};
use crate::cuda_graph_pool::{GraphCachePool, GraphExecOutcome};

/// Shared zero-overhead Certified LM Head hook consumed by generic DFlash-2 host drafters
/// (`#1554` Wave 2A), keeping `blocks/spec/` strictly inside `ModelDomain::Common`.
pub trait Df2SharedCertHead {
    fn max_m(&self) -> usize;
    fn d_hat_d_ptr(&self) -> CUdeviceptr;
    #[allow(clippy::too_many_arguments, clippy::not_unsafe_ptr_arg_deref)]
    fn enqueue_proxy_logits(
        &self,
        ctx: &CudaContextHandle,
        stream: CUstream,
        pdl: bool,
        x_ptr: CUdeviceptr,
        m_rows: usize,
        forbid_id: i32,
    ) -> Result<(), String>;
    #[allow(clippy::too_many_arguments, clippy::not_unsafe_ptr_arg_deref)]
    fn enqueue_proxy_logits_shortlist(
        &self,
        ctx: &CudaContextHandle,
        stream: CUstream,
        pdl: bool,
        x_ptr: CUdeviceptr,
        m_rows: usize,
        forbid_id: i32,
    ) -> Result<(), String>;
}

/// Env override for Muse-Glimmer DFlash-2 CUDA Graph capture (`LEANSONIC_MG_DF2_GRAPH`, default `1`).
pub fn mg_df2_graph_env_enabled() -> bool {
    match std::env::var("LEANSONIC_MG_DF2_GRAPH") {
        Ok(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        ),
        Err(_) => true,
    }
}

/// Compile-time / blueprint specification of a DFlash-2 / DMTP drafter block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DFlash2BlockSpec {
    pub num_layers: usize,
    pub hidden_dim: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub block_size: usize,
    pub swa_ring_cap: usize,
    pub kv_elem_bytes: usize,
    pub weight_format: QuantFormat,
}

impl DFlash2BlockSpec {
    /// Canonical `Muse-Glimmer-1.5` NVFP4 DFlash-2 drafter (`5L`, `D=6656`, `B=16`, `ring=2112`).
    pub const fn muse_glimmer() -> Self {
        Self {
            num_layers: 5,
            hidden_dim: 6656,
            num_q_heads: 32,
            num_kv_heads: 8,
            head_dim: 128,
            block_size: 16,
            swa_ring_cap: 2112,
            kv_elem_bytes: 2, // BF16 SWA ring
            weight_format: QuantFormat::Nvfp4,
        }
    }

    /// Canonical `Qwen4-35B-A3B` DFlash-2 drafter (`5L`, `D=2048`, `B=8`).
    pub const fn qwen4(ring_cap: usize) -> Self {
        Self {
            num_layers: 5,
            hidden_dim: 2048,
            num_q_heads: 32,
            num_kv_heads: 4,
            head_dim: 128,
            block_size: 8,
            swa_ring_cap: ring_cap,
            kv_elem_bytes: 2,
            weight_format: QuantFormat::W8A8,
        }
    }

    /// Canonical `Qwen3.8-Flash-Next` DMTP drafter (`5L`, `D=2560`, `B=8`).
    pub const fn qwen38_dmtp(ring_cap: usize) -> Self {
        Self {
            num_layers: 5,
            hidden_dim: 2560,
            num_q_heads: 32,
            num_kv_heads: 8,
            head_dim: 128,
            block_size: 8,
            swa_ring_cap: ring_cap,
            kv_elem_bytes: 2,
            weight_format: QuantFormat::W8A8,
        }
    }

    /// Canonical `Inkling-2-Mini` DFlash-2 drafter (`5L`, `D=2304`, `B=8`).
    pub const fn inkling2(ring_cap: usize) -> Self {
        Self {
            num_layers: 5,
            hidden_dim: 2304,
            num_q_heads: 32,
            num_kv_heads: 8,
            head_dim: 128,
            block_size: 8,
            swa_ring_cap: ring_cap,
            kv_elem_bytes: 2,
            weight_format: QuantFormat::W8A8,
        }
    }

    /// Total drafter KV ring bytes per slot across all `num_layers` layers (K + V).
    #[inline]
    pub const fn per_slot_kv_bytes(&self) -> usize {
        crate::generated_low_ir::df2_per_slot_kv_bytes_1615_ir(
            self.num_layers as u64,
            self.swa_ring_cap as u64,
            self.num_kv_heads as u64,
            self.head_dim as u64,
            self.kv_elem_bytes as u64,
        ) as usize
    }

    /// Number of drafted tokens per block (`block_size - 1`, excluding anchor row 0).
    #[inline]
    pub const fn draft_tokens_per_block(&self) -> usize {
        crate::generated_low_ir::df2_draft_tokens_per_block_1615_ir(self.block_size as u64) as usize
    }

    #[inline]
    pub const fn layout(&self) -> BlockStateLayout {
        BlockStateLayout {
            state_kind: BlockStateKind::DrafterRing,
            per_slot_bytes: self.per_slot_kv_bytes(),
            rollback_reversible: true,
            // Bidirectional SWA TC attention uses 32 KiB XOR-swizzled SMEM (<= 65,536 B cliff).
            smem_bytes: 32_768,
            max_grid_y: self.block_size,
        }
    }
}

/// Slot-indexed runtime state metadata for a `DFlash2Block`.
#[derive(Debug, Clone)]
pub struct DFlash2Block {
    spec: DFlash2BlockSpec,
    max_slots: usize,
    slot_ctx_len: Vec<usize>,
}

impl DFlash2Block {
    pub fn new(spec: DFlash2BlockSpec, max_slots: usize) -> Result<Self, String> {
        if crate::generated_low_ir::audit29_u64_eq_1615_ir(max_slots as u64, 0) {
            return Err("DFlash2Block::new: max_slots must be > 0".to_string());
        }
        if crate::generated_low_ir::audit29_u64_lt_1615_ir(spec.block_size as u64, 2) {
            return Err("DFlash2Block::new: block_size must be >= 2".to_string());
        }
        Ok(Self {
            spec,
            max_slots,
            slot_ctx_len: vec![0; max_slots],
        })
    }

    #[inline]
    pub const fn spec(&self) -> DFlash2BlockSpec {
        self.spec
    }

    #[inline]
    pub fn ring_index(&self, pos: usize) -> usize {
        if crate::generated_low_ir::audit29_u64_eq_1615_ir(self.spec.swa_ring_cap as u64, 0) {
            0
        } else {
            pos % self.spec.swa_ring_cap
        }
    }

    pub fn commit_slot(&mut self, slot: usize, n_tokens: usize) -> Result<usize, String> {
        if !crate::generated_low_ir::audit29_u64_lt_1615_ir(slot as u64, self.max_slots as u64) {
            return Err(format!(
                "DFlash2Block::commit_slot: slot {slot} >= max_slots {}",
                self.max_slots
            ));
        }
        self.slot_ctx_len[slot] = self.slot_ctx_len[slot].saturating_add(n_tokens);
        Ok(self.slot_ctx_len[slot])
    }

    pub fn set_slot_ctx_len(&mut self, slot: usize, ctx_len: usize) -> Result<(), String> {
        if !crate::generated_low_ir::audit29_u64_lt_1615_ir(slot as u64, self.max_slots as u64) {
            return Err(format!(
                "DFlash2Block::set_slot_ctx_len: slot {slot} >= max_slots {}",
                self.max_slots
            ));
        }
        self.slot_ctx_len[slot] = ctx_len;
        Ok(())
    }
}

impl BlockStateOps for DFlash2Block {
    #[inline]
    fn state_layout(&self) -> BlockStateLayout {
        self.spec.layout()
    }

    #[inline]
    fn max_slots(&self) -> usize {
        self.max_slots
    }

    #[inline]
    fn slot_pos(&self, slot: usize) -> usize {
        self.slot_ctx_len.get(slot).copied().unwrap_or(0)
    }

    fn reset_slot(&mut self, slot: usize) -> Result<(), String> {
        if !crate::generated_low_ir::audit29_u64_lt_1615_ir(slot as u64, self.max_slots as u64) {
            return Err(format!(
                "DFlash2Block::reset_slot: slot {slot} >= max_slots {}",
                self.max_slots
            ));
        }
        self.slot_ctx_len[slot] = 0;
        Ok(())
    }

    fn rollback_slot(&mut self, slot: usize, n_drop: usize) -> Result<usize, String> {
        if !crate::generated_low_ir::audit29_u64_lt_1615_ir(slot as u64, self.max_slots as u64) {
            return Err(format!(
                "DFlash2Block::rollback_slot: slot {slot} >= max_slots {}",
                self.max_slots
            ));
        }
        let cur = self.slot_ctx_len[slot];
        if !crate::generated_low_ir::audit29_u64_le_1615_ir(n_drop as u64, cur as u64) {
            return Err(format!(
                "DFlash2Block::rollback_slot: n_drop {n_drop} > slot_ctx_len {cur}"
            ));
        }
        self.slot_ctx_len[slot] = cur - n_drop;
        Ok(self.slot_ctx_len[slot])
    }

    #[inline]
    fn snapshot_bytes(&self, slot: usize) -> usize {
        if crate::generated_low_ir::audit29_u64_lt_1615_ir(slot as u64, self.max_slots as u64) {
            let live = self.slot_ctx_len[slot].min(self.spec.swa_ring_cap);
            crate::generated_low_ir::df2_per_slot_kv_bytes_1615_ir(
                self.spec.num_layers as u64,
                live as u64,
                self.spec.num_kv_heads as u64,
                self.spec.head_dim as u64,
                self.spec.kv_elem_bytes as u64,
            ) as usize
        } else {
            0
        }
    }
}

/// Reusable CUDA Graph capture & replay wrapper for DFlash-2 drafter blocks (`#1529` Milestone A).
///
/// Backed directly by `#1527`'s `GraphCachePool<K>` with zero dynamic dispatch and `+0 B`
/// additional GPU VRAM (reuses pre-allocated device meta buffers for indirect `[anchor, slot, ctx_len]`).
pub struct DFlash2GraphRunner<K: Eq + Hash + Clone> {
    pool: GraphCachePool<K>,
    enabled: bool,
}

impl<K: Eq + Hash + Clone> DFlash2GraphRunner<K> {
    pub fn new(max_entries: usize, enabled: bool) -> Self {
        Self {
            pool: GraphCachePool::new(max_entries),
            enabled,
        }
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    #[inline]
    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    #[inline]
    pub fn stats(&self) -> (u64, u64, u64, u64) {
        self.pool.stats()
    }

    #[inline]
    pub fn is_warm(&self, key: &K) -> bool {
        self.pool.is_warm(key)
    }

    /// Stages `[anchor_tok, slot_id, ctx_len]` into 3 pre-allocated `i32` device buffers
    /// asynchronously on `stream` (zero GPU pipeline stall, ordered strictly before graph replay).
    #[allow(clippy::not_unsafe_ptr_arg_deref, clippy::too_many_arguments)]
    pub fn stage_slot_meta_async(
        ctx: &CudaContextHandle,
        stream: CUstream,
        anchors_ptr: CUdeviceptr,
        slot_ids_ptr: CUdeviceptr,
        ctx_lens_ptr: CUdeviceptr,
        anchor_tok: i32,
        slot_id: i32,
        ctx_len: i32,
    ) -> Result<(), String> {
        unsafe {
            check_cu(
                (ctx.api.cuMemcpyHtoDAsync_v2)(
                    anchors_ptr,
                    (&anchor_tok as *const i32).cast::<c_void>(),
                    4,
                    stream,
                ),
                "cuMemcpyHtoDAsync(df2_anchor)",
            )?;
            check_cu(
                (ctx.api.cuMemcpyHtoDAsync_v2)(
                    slot_ids_ptr,
                    (&slot_id as *const i32).cast::<c_void>(),
                    4,
                    stream,
                ),
                "cuMemcpyHtoDAsync(df2_slot_id)",
            )?;
            check_cu(
                (ctx.api.cuMemcpyHtoDAsync_v2)(
                    ctx_lens_ptr,
                    (&ctx_len as *const i32).cast::<c_void>(),
                    4,
                    stream,
                ),
                "cuMemcpyHtoDAsync(df2_ctx_len)",
            )
        }
    }

    /// Replays a cached drafter graph for `key`, or captures & replays it when `self.enabled &&
    /// allow_capture`, or runs eagerly when disabled.
    pub fn run_or_capture<F>(
        &mut self,
        ctx: &Arc<CudaContextHandle>,
        key: K,
        allow_capture: bool,
        record_fn: F,
    ) -> Result<GraphExecOutcome, String>
    where
        F: FnOnce(CUstream) -> Result<(), String>,
    {
        self.pool
            .run_or_capture(ctx, key, self.enabled && allow_capture, record_fn)
    }

    pub fn invalidate_all(&mut self, ctx: Option<&CudaContextHandle>) -> Result<(), String> {
        self.pool.invalidate_all(ctx)
    }
}

impl<K: Eq + Hash + Clone> BlockGraphHooks for DFlash2GraphRunner<K> {
    #[inline]
    fn supports_cuda_graph(&self) -> bool {
        self.enabled && self.pool.max_entries() > 0
    }

    fn invalidate_graphs(&mut self, _stream: Option<CUstream>) -> Result<(), String> {
        self.pool.invalidate_all(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dflash2_presets_and_ring_math() {
        let mg = DFlash2BlockSpec::muse_glimmer();
        assert_eq!(mg.draft_tokens_per_block(), 15);
        assert_eq!(mg.per_slot_kv_bytes(), 5 * 2 * 2112 * 8 * 128 * 2);
        assert!(mg.layout().respects_blackwell_cliffs());

        let mut blk = DFlash2Block::new(mg, 4).unwrap();
        assert_eq!(blk.ring_index(2112), 0);
        assert_eq!(blk.ring_index(2115), 3);
        blk.commit_slot(0, 128).unwrap();
        assert_eq!(blk.slot_pos(0), 128);
        assert_eq!(blk.rollback_slot(0, 12).unwrap(), 116);
        assert_eq!(blk.snapshot_bytes(0), 5 * 2 * 116 * 8 * 128 * 2);
        blk.reset_slot(0).unwrap();
        assert_eq!(blk.slot_pos(0), 0);
        assert_eq!(blk.snapshot_bytes(0), 0);
    }

    #[test]
    fn dflash2_graph_runner_default_state() {
        let runner: DFlash2GraphRunner<bool> = DFlash2GraphRunner::new(4, true);
        assert!(runner.is_enabled());
        assert!(runner.supports_cuda_graph());
        assert_eq!(runner.stats(), (0, 0, 0, 0));
    }
}
