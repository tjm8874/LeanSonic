//! Unified Verified `blocks/memory/bounded_kv` — Shared `S + M + W + H` Cosine KV Merging
//! Host Block over `kernels/include/common/bounded_kv_merge.cuh` (`#1555` Wave 2B Phase 1).
//!
//! Re-exports the Lean-verified `BoundedMergeFrame` / `BoundedKvMode` primitives from
//! `crate::bounded_kv_merge` and provides shared GPU multiplicity/bias/scratch buffer allocation
//! (`BoundedKvSharedBuffers`) reused across `Qwen4` (`QSA`) and `Inkling-2-Mini` (`Global GQA`).

use std::sync::Arc;

pub use crate::bounded_kv_merge::*;
use crate::cuda_ffi::{CudaContextHandle, DeviceBuf};

/// Shared GPU-resident buffers for fixed-frame (`S + M + W + H`) multiplicity-weighted cosine KV
/// merging across `num_layers` attention layers with `num_kv_heads` heads of dimension `head_dim`.
pub struct BoundedKvSharedBuffers {
    pub frame: BoundedMergeFrame,
    pub phys_cap: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    /// Per-layer multiplicity `w_j` (`[phys_cap, num_kv_heads]` FP32, initialized to `1.0`).
    pub slot_weight: Vec<DeviceBuf>,
    /// Per-layer attention logit bias `ln(w_j)` (`[phys_cap, num_kv_heads]` FP32, initialized to `0.0`).
    pub slot_bias: Vec<DeviceBuf>,
    /// Shared scratch for cosine matching: `[num_kv_heads, M, head_dim]` FP32.
    pub d_sum_k_unit: DeviceBuf,
    /// Shared scratch for evicted token assignments: `[num_kv_heads, H]` I32.
    pub d_best_j: DeviceBuf,
    /// Shared overlap-safe shift staging buffers: `[num_kv_heads, W, head_dim]` FP32.
    pub d_stage_k: DeviceBuf,
    pub d_stage_v: DeviceBuf,
}

impl BoundedKvSharedBuffers {
    /// Allocates and initializes the shared bounded-KV weight/bias/scratch buffers (`+0 B` when disabled).
    pub fn alloc(
        ctx: &Arc<CudaContextHandle>,
        frame: BoundedMergeFrame,
        phys_cap: usize,
        num_layers: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Result<Self, String> {
        frame.validate()?;
        let min_phys = frame
            .checked_phys_cap()
            .ok_or_else(|| format!("BoundedKvSharedBuffers: frame {frame:?} phys_cap overflow"))?;
        if phys_cap < min_phys || phys_cap > i32::MAX as usize {
            return Err(format!(
                "BoundedKvSharedBuffers: invalid phys_cap={phys_cap} (expected [{min_phys}..={}])",
                i32::MAX
            ));
        }
        let meta_elems = phys_cap
            .checked_mul(num_kv_heads)
            .ok_or("BoundedKvSharedBuffers: meta_elems overflow")?;
        let meta_bytes = BoundedMergeFrame::checked_alloc_bytes(phys_cap, num_kv_heads, 1, 4)
            .ok_or("BoundedKvSharedBuffers: meta_bytes overflow")?;
        let sum_bytes =
            BoundedMergeFrame::checked_alloc_bytes(frame.summary_slots, num_kv_heads, head_dim, 4)
                .ok_or("BoundedKvSharedBuffers: d_sum_k_unit overflow")?;
        let best_j_bytes =
            BoundedMergeFrame::checked_alloc_bytes(frame.headroom, num_kv_heads, 1, 4)
                .ok_or("BoundedKvSharedBuffers: d_best_j overflow")?;
        let stage_bytes =
            BoundedMergeFrame::checked_alloc_bytes(frame.recent_window, num_kv_heads, head_dim, 4)
                .ok_or("BoundedKvSharedBuffers: d_stage overflow")?;

        let ones = vec![1.0f32; meta_elems];
        let ones_bytes =
            unsafe { core::slice::from_raw_parts(ones.as_ptr().cast::<u8>(), meta_bytes) };
        let mut slot_weight = Vec::with_capacity(num_layers);
        let mut slot_bias = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            slot_weight.push(DeviceBuf::from_host_bytes(ctx, ones_bytes)?);
            slot_bias.push(DeviceBuf::alloc_zeroed(ctx, meta_bytes)?);
        }
        Ok(Self {
            frame,
            phys_cap,
            num_kv_heads,
            head_dim,
            slot_weight,
            slot_bias,
            d_sum_k_unit: DeviceBuf::alloc_zeroed(ctx, sum_bytes)?,
            d_best_j: DeviceBuf::alloc_zeroed(ctx, best_j_bytes)?,
            d_stage_k: DeviceBuf::alloc_zeroed(ctx, stage_bytes)?,
            d_stage_v: DeviceBuf::alloc_zeroed(ctx, stage_bytes)?,
        })
    }

    #[inline]
    pub fn total_vram_bytes(&self) -> usize {
        let per_layer: usize = self
            .slot_weight
            .iter()
            .chain(self.slot_bias.iter())
            .map(|b| b.byte_len)
            .sum();
        per_layer
            + self.d_sum_k_unit.byte_len
            + self.d_best_j.byte_len
            + self.d_stage_k.byte_len
            + self.d_stage_v.byte_len
    }
}
