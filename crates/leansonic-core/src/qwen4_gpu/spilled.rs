//! `Qwen4-35B-A3B` VRAM Resident vs HostPinned Spilled Tier Management (`#482`, `#505`).
use std::sync::Arc;

use crate::cuda_ffi::{CUdeviceptr, CudaContextHandle, DeviceBuf, PinnedHostBuf};
use crate::vram_admission::{self, AdmissionResult, KvMode, ModelFootprint};

use super::{MoeWeightsGpu, Q4_LAYERS};

pub(super) enum TierBuf {
    Vram(DeviceBuf),
    HostPinned(PinnedHostBuf),
}

impl TierBuf {
    #[inline]
    pub(super) fn dev_ptr(&self) -> CUdeviceptr {
        match self {
            Self::Vram(b) => b.ptr,
            Self::HostPinned(b) => b.dev_ptr,
        }
    }

    #[inline]
    pub(super) fn is_vram(&self) -> bool {
        matches!(self, Self::Vram(_))
    }
}

impl MoeWeightsGpu {
    /// Returns `true` when this layer's routed MoE expert weights reside in GDDR7 VRAM.
    #[inline]
    pub(super) fn is_resident(&self) -> bool {
        match self {
            Self::Bf16 { gate_up, .. }
            | Self::Fp8 { gate_up, .. }
            | Self::Nvfp4 { gate_up, .. } => gate_up.is_vram(),
            Self::Flist { w13_codes, .. } => w13_codes.is_vram(),
        }
    }
}

pub(super) fn load_tier_buf(
    ctx: &Arc<CudaContextHandle>,
    bytes: &[u8],
    use_vram: bool,
) -> Result<TierBuf, String> {
    if use_vram {
        Ok(TierBuf::Vram(DeviceBuf::from_host_bytes(ctx, bytes)?))
    } else {
        let pb = PinnedHostBuf::alloc_zeroed(ctx, bytes.len())?;
        unsafe {
            core::ptr::copy_nonoverlapping(bytes.as_ptr(), pb.host_ptr, bytes.len());
        }
        Ok(TierBuf::HostPinned(pb))
    }
}

pub(super) fn solve_qwen4_moe_residency(
    free_vram: usize,
    reserve_bytes: usize,
    l0_moe_bytes: usize,
    is_flist: bool,
    kv_mode: i32,
) -> usize {
    let fp = ModelFootprint {
        fixed_weights_bytes: 0,
        expert_layers: Q4_LAYERS,
        bytes_per_expert_layer: l0_moe_bytes,
        unembed_bytes: 0,
        cert_head_proxy_bytes: 0,
        kv_bytes_per_token_fp16: 20_480,
        kv_bytes_per_token_int8: 10_320,
        kv_bytes_per_token_nvfp4: crate::basin_kv::Nvfp4QsaBasinStore::BYTES_PER_TOKEN_Q4,
        basin_kv_bytes_per_seq: crate::basin_kv::Nvfp4QsaBasinStore::HOT_BASIN_BYTES_PER_SEQ_Q4,
        peak_scratch_bytes: 0,
        reserve_bytes,
        is_flist,
    };
    match vram_admission::solve_vram_plan(
        free_vram,
        &fp,
        0,
        1,
        match kv_mode {
            2 => KvMode::DenseNvfp4,
            1 => KvMode::DenseInt8,
            _ => KvMode::DenseFp16,
        },
    ) {
        AdmissionResult::Admitted(p) => p.resident_layers,
        AdmissionResult::Rejected { .. } | AdmissionResult::UnsupportedKvMode(_) => 0,
    }
}
