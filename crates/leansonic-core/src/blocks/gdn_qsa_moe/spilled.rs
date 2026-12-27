//! `Qwen4-35B-A3B` VRAM Resident vs HostPinned Spilled Tier Management (`#482`, `#505`).
use std::sync::Arc;

use crate::cuda_ffi::{
    check_cu, CUdeviceptr, CUevent, CudaContextHandle, DeviceArenaPlan, DeviceBuf, PinnedHostBuf,
    DEVICE_ARENA_DEFAULT_ALIGN,
};
use crate::vram_admission::{self, AdmissionResult, KvMode, ModelFootprint};

use super::{MoeWeightsGpu, Q4_LAYERS};

pub(crate) enum TierBuf {
    Vram(DeviceBuf),
    HostPinned(PinnedHostBuf),
}

impl TierBuf {
    #[inline]
    pub(crate) fn dev_ptr(&self) -> CUdeviceptr {
        match self {
            Self::Vram(b) => b.ptr,
            Self::HostPinned(b) => b.dev_ptr,
        }
    }

    #[inline]
    pub(crate) fn is_vram(&self) -> bool {
        matches!(self, Self::Vram(_))
    }
}

impl MoeWeightsGpu {
    /// Returns `true` when this layer's routed MoE expert weights reside in GDDR7 VRAM.
    #[inline]
    pub(crate) fn is_resident(&self) -> bool {
        match self {
            Self::Bf16 { gate_up, .. }
            | Self::Fp8 { gate_up, .. }
            | Self::Nvfp4 { gate_up, .. } => gate_up.is_vram(),
            Self::Flist { w13_codes, .. } => w13_codes.is_vram(),
        }
    }
}

pub(crate) fn load_tier_buf(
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

pub(crate) fn solve_qwen4_moe_residency(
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

/// Issue `#768` Track 1: Phase-disjoint async PCIe bulk DMA layer stager for spilled `NVFP4` MoE
/// layers during prefill (`432.003 MiB` = `288 MiB` `gate_up` + `144 MiB` `down`, 100% `0-ULP`).
/// Overlaps `L(l+1).gate_up` H2D on `ctx.h2d_stream` behind `MoE Down(l) + Dense/GDN/QSA(l+1)` and
/// `L(l+1).down` H2D behind `Dense/GDN/QSA(l+1) + MoE Up(l+1)` using a strict acyclic 2-slot event
/// DAG (`ev_gu_ready/free`, `ev_dn_ready/free`), then drops at prefill exit (`0 B` decode VRAM).
pub(crate) struct Q4SpilledPrefillStager {
    pub(crate) ctx: Arc<CudaContextHandle>,
    pub(crate) gu: DeviceBuf,
    pub(crate) gu_sc: DeviceBuf,
    pub(crate) gu_sc2: DeviceBuf,
    pub(crate) dn: DeviceBuf,
    pub(crate) dn_sc: DeviceBuf,
    pub(crate) dn_sc2: DeviceBuf,
    pub(crate) ev_gu_ready: [CUevent; 2],
    pub(crate) ev_gu_free: [CUevent; 2],
    pub(crate) ev_dn_ready: [CUevent; 2],
    pub(crate) ev_dn_free: [CUevent; 2],
    pub(crate) last_gu_slot: Option<usize>,
    pub(crate) last_dn_slot: Option<usize>,
}

pub(crate) const Q4_NVFP4_LAYER_GU_BYTES: usize =
    crate::generated_spec::Q4_NVFP4_LAYER_GU_BYTES_1581_SSOT; // 256 MiB
pub(crate) const Q4_NVFP4_LAYER_GUSC_BYTES: usize =
    crate::generated_spec::Q4_NVFP4_LAYER_GUSC_BYTES_1581_SSOT; // 32 MiB
pub(crate) const Q4_NVFP4_LAYER_GUSC2_BYTES: usize =
    crate::generated_spec::Q4_NVFP4_LAYER_GUSC2_BYTES_1581_SSOT; // 2 KiB
pub(crate) const Q4_NVFP4_LAYER_DN_BYTES: usize =
    crate::generated_spec::Q4_NVFP4_LAYER_DN_BYTES_1581_SSOT; // 128 MiB
pub(crate) const Q4_NVFP4_LAYER_DNSC_BYTES: usize =
    crate::generated_spec::Q4_NVFP4_LAYER_DNSC_BYTES_1581_SSOT; // 16 MiB
pub(crate) const Q4_NVFP4_LAYER_DNSC2_BYTES: usize =
    crate::generated_spec::Q4_NVFP4_LAYER_DNSC2_BYTES_1581_SSOT; // 1 KiB
pub(crate) const Q4_PF_STAGE_MIN_FREE_BYTES: usize =
    crate::generated_spec::Q4_PF_STAGE_MIN_FREE_BYTES_1581_SSOT;

impl Drop for Q4SpilledPrefillStager {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.ctx.api.cuStreamSynchronize)(self.ctx.h2d_stream);
            let _ = (self.ctx.api.cuStreamSynchronize)(self.ctx.compute_stream);
            for ev in self
                .ev_gu_ready
                .into_iter()
                .chain(self.ev_gu_free)
                .chain(self.ev_dn_ready)
                .chain(self.ev_dn_free)
            {
                if !ev.is_null() {
                    let _ = (self.ctx.api.cuEventDestroy_v2)(ev);
                }
            }
        }
    }
}

impl Q4SpilledPrefillStager {
    pub(crate) fn try_alloc(ctx: &Arc<CudaContextHandle>) -> Result<Option<Self>, String> {
        if std::env::var("LEANSONIC_Q4_PF_STAGE").ok().as_deref() == Some("0") {
            return Ok(None);
        }
        let (raw_free, raw_total) = ctx.mem_info().unwrap_or((0, 0));
        let budget_bytes = std::env::var("LEANSONIC_VRAM_BUDGET_MIB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map(|mib| mib.saturating_mul(1024 * 1024));
        let already_used = raw_total.saturating_sub(raw_free);
        let free_vram =
            budget_bytes.map_or(raw_free, |b| raw_free.min(b.saturating_sub(already_used)));
        if free_vram < Q4_PF_STAGE_MIN_FREE_BYTES {
            return Ok(None);
        }
        let mut plan = DeviceArenaPlan::new(DEVICE_ARENA_DEFAULT_ALIGN)?;
        let id_gu = plan.reserve(Q4_NVFP4_LAYER_GU_BYTES)?;
        let id_gusc = plan.reserve(Q4_NVFP4_LAYER_GUSC_BYTES)?;
        let id_gusc2 = plan.reserve(Q4_NVFP4_LAYER_GUSC2_BYTES)?;
        let id_dn = plan.reserve(Q4_NVFP4_LAYER_DN_BYTES)?;
        let id_dnsc = plan.reserve(Q4_NVFP4_LAYER_DNSC_BYTES)?;
        let id_dnsc2 = plan.reserve(Q4_NVFP4_LAYER_DNSC2_BYTES)?;
        let mut arena = plan.build_uninit(ctx)?;
        let make_ev = || -> Result<CUevent, String> {
            let mut ev: CUevent = core::ptr::null_mut();
            unsafe {
                check_cu(
                    (ctx.api.cuEventCreate)(&mut ev, 0x02 /* CU_EVENT_DISABLE_TIMING */),
                    "cuEventCreate(pf_stage)",
                )?;
            }
            Ok(ev)
        };
        Ok(Some(Self {
            ctx: Arc::clone(ctx),
            gu: arena.take(id_gu),
            gu_sc: arena.take(id_gusc),
            gu_sc2: arena.take(id_gusc2),
            dn: arena.take(id_dn),
            dn_sc: arena.take(id_dnsc),
            dn_sc2: arena.take(id_dnsc2),
            ev_gu_ready: [make_ev()?, make_ev()?],
            ev_gu_free: [make_ev()?, make_ev()?],
            ev_dn_ready: [make_ev()?, make_ev()?],
            ev_dn_free: [make_ev()?, make_ev()?],
            last_gu_slot: None,
            last_dn_slot: None,
        }))
    }

    pub(crate) fn enqueue_gu(&mut self, moe: &MoeWeightsGpu, slot: usize) -> Result<(), String> {
        let (h_gu, h_gusc, h_gusc2) = match moe {
            MoeWeightsGpu::Nvfp4 {
                gate_up: TierBuf::HostPinned(gu),
                gate_up_sc: TierBuf::HostPinned(gusc),
                gate_up_sc2: TierBuf::HostPinned(gusc2),
                ..
            } => (gu.host_ptr, gusc.host_ptr, gusc2.host_ptr),
            _ => return Ok(()),
        };
        unsafe {
            if let Some(prev) = self.last_gu_slot {
                check_cu(
                    (self.ctx.api.cuStreamWaitEvent)(self.ctx.h2d_stream, self.ev_gu_free[prev], 0),
                    "cuStreamWaitEvent(h2d, ev_gu_free)",
                )?;
            }
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    self.gu.ptr,
                    h_gu.cast(),
                    Q4_NVFP4_LAYER_GU_BYTES,
                    self.ctx.h2d_stream,
                ),
                "HtoDAsync(pf_stage_gu)",
            )?;
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    self.gu_sc.ptr,
                    h_gusc.cast(),
                    Q4_NVFP4_LAYER_GUSC_BYTES,
                    self.ctx.h2d_stream,
                ),
                "HtoDAsync(pf_stage_gu_sc)",
            )?;
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    self.gu_sc2.ptr,
                    h_gusc2.cast(),
                    Q4_NVFP4_LAYER_GUSC2_BYTES,
                    self.ctx.h2d_stream,
                ),
                "HtoDAsync(pf_stage_gu_sc2)",
            )?;
            check_cu(
                (self.ctx.api.cuEventRecord)(self.ev_gu_ready[slot], self.ctx.h2d_stream),
                "cuEventRecord(ev_gu_ready)",
            )?;
        }
        self.last_gu_slot = Some(slot);
        Ok(())
    }

    pub(crate) fn enqueue_dn(&mut self, moe: &MoeWeightsGpu, slot: usize) -> Result<(), String> {
        let (h_dn, h_dnsc, h_dnsc2) = match moe {
            MoeWeightsGpu::Nvfp4 {
                down: TierBuf::HostPinned(dn),
                down_sc: TierBuf::HostPinned(dnsc),
                down_sc2: TierBuf::HostPinned(dnsc2),
                ..
            } => (dn.host_ptr, dnsc.host_ptr, dnsc2.host_ptr),
            _ => return Ok(()),
        };
        unsafe {
            if let Some(prev) = self.last_dn_slot {
                check_cu(
                    (self.ctx.api.cuStreamWaitEvent)(self.ctx.h2d_stream, self.ev_dn_free[prev], 0),
                    "cuStreamWaitEvent(h2d, ev_dn_free)",
                )?;
            }
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    self.dn.ptr,
                    h_dn.cast(),
                    Q4_NVFP4_LAYER_DN_BYTES,
                    self.ctx.h2d_stream,
                ),
                "HtoDAsync(pf_stage_dn)",
            )?;
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    self.dn_sc.ptr,
                    h_dnsc.cast(),
                    Q4_NVFP4_LAYER_DNSC_BYTES,
                    self.ctx.h2d_stream,
                ),
                "HtoDAsync(pf_stage_dn_sc)",
            )?;
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    self.dn_sc2.ptr,
                    h_dnsc2.cast(),
                    Q4_NVFP4_LAYER_DNSC2_BYTES,
                    self.ctx.h2d_stream,
                ),
                "HtoDAsync(pf_stage_dn_sc2)",
            )?;
            check_cu(
                (self.ctx.api.cuEventRecord)(self.ev_dn_ready[slot], self.ctx.h2d_stream),
                "cuEventRecord(ev_dn_ready)",
            )?;
        }
        self.last_dn_slot = Some(slot);
        Ok(())
    }

    pub(crate) fn wait_gu_ready(&self, slot: usize) -> Result<(), String> {
        unsafe {
            check_cu(
                (self.ctx.api.cuStreamWaitEvent)(
                    self.ctx.compute_stream,
                    self.ev_gu_ready[slot],
                    0,
                ),
                "cuStreamWaitEvent(compute, ev_gu_ready)",
            )
        }
    }

    pub(crate) fn record_gu_free(&self, slot: usize) -> Result<(), String> {
        unsafe {
            check_cu(
                (self.ctx.api.cuEventRecord)(self.ev_gu_free[slot], self.ctx.compute_stream),
                "cuEventRecord(ev_gu_free)",
            )
        }
    }

    pub(crate) fn wait_dn_ready(&self, slot: usize) -> Result<(), String> {
        unsafe {
            check_cu(
                (self.ctx.api.cuStreamWaitEvent)(
                    self.ctx.compute_stream,
                    self.ev_dn_ready[slot],
                    0,
                ),
                "cuStreamWaitEvent(compute, ev_dn_ready)",
            )
        }
    }

    pub(crate) fn record_dn_free(&self, slot: usize) -> Result<(), String> {
        unsafe {
            check_cu(
                (self.ctx.api.cuEventRecord)(self.ev_dn_free[slot], self.ctx.compute_stream),
                "cuEventRecord(ev_dn_free)",
            )
        }
    }
}
