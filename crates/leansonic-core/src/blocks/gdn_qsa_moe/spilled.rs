//! `Qwen4-35B-A3B` VRAM Resident vs HostPinned Spilled Tier Management (`#482`, `#505`).
use std::sync::Arc;

use crate::bevy_cache::{
    DualPfPlan1664B, DualPoolDevicePtrs1664B, Q4_NVFP4_DNSC2_STRIDE, Q4_NVFP4_DNSC_STRIDE,
    Q4_NVFP4_DN_STRIDE, Q4_NVFP4_GUSC2_STRIDE, Q4_NVFP4_GUSC_STRIDE, Q4_NVFP4_GU_STRIDE,
};
use crate::cuda_ffi::{
    check_cu, CUdeviceptr, CUevent, CudaContextHandle, DeviceArenaPlan, DeviceBuf, PinnedHostBuf,
    DEVICE_ARENA_DEFAULT_ALIGN,
};
use crate::vram_admission::{self, AdmissionResult, KvMode, ModelFootprint};

use super::MoeWeightsGpu;

pub(crate) enum TierBuf {
    Vram(DeviceBuf),
    HostPinned(Arc<PinnedHostBuf>),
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

    pub(crate) fn alias_readonly_shared(&mut self) -> Result<Self, String> {
        match self {
            Self::Vram(b) => Ok(Self::Vram(b.alias_readonly_shared()?)),
            Self::HostPinned(b) => Ok(Self::HostPinned(Arc::clone(b))),
        }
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

    /// Creates a zero-copy `Arc`-backed read-only alias to all routed MoE expert weight buffers (`#1773`).
    pub(crate) fn alias_readonly_shared(&mut self) -> Result<Self, String> {
        match self {
            Self::Bf16 { gate_up, down } => Ok(Self::Bf16 {
                gate_up: gate_up.alias_readonly_shared()?,
                down: down.alias_readonly_shared()?,
            }),
            Self::Fp8 {
                gate_up,
                gate_up_sc,
                down,
                down_sc,
            } => Ok(Self::Fp8 {
                gate_up: gate_up.alias_readonly_shared()?,
                gate_up_sc: gate_up_sc.alias_readonly_shared()?,
                down: down.alias_readonly_shared()?,
                down_sc: down_sc.alias_readonly_shared()?,
            }),
            Self::Nvfp4 {
                gate_up,
                gate_up_sc,
                gate_up_sc2,
                down,
                down_sc,
                down_sc2,
            } => Ok(Self::Nvfp4 {
                gate_up: gate_up.alias_readonly_shared()?,
                gate_up_sc: gate_up_sc.alias_readonly_shared()?,
                gate_up_sc2: gate_up_sc2.alias_readonly_shared()?,
                down: down.alias_readonly_shared()?,
                down_sc: down_sc.alias_readonly_shared()?,
                down_sc2: down_sc2.alias_readonly_shared()?,
            }),
            Self::Flist {
                w13_codes,
                w13_u8_scales,
                w13_row_scales,
                w13_offsets,
                w2_codes,
                w2_u8_scales,
                w2_row_scales,
                w2_offsets,
                half_bpws,
            } => Ok(Self::Flist {
                w13_codes: w13_codes.alias_readonly_shared()?,
                w13_u8_scales: w13_u8_scales.alias_readonly_shared()?,
                w13_row_scales: w13_row_scales.alias_readonly_shared()?,
                w13_offsets: w13_offsets.alias_readonly_shared()?,
                w2_codes: w2_codes.alias_readonly_shared()?,
                w2_u8_scales: w2_u8_scales.alias_readonly_shared()?,
                w2_row_scales: w2_row_scales.alias_readonly_shared()?,
                w2_offsets: w2_offsets.alias_readonly_shared()?,
                half_bpws: half_bpws.alias_readonly_shared()?,
            }),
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
        Ok(TierBuf::HostPinned(Arc::new(pb)))
    }
}

pub(crate) fn solve_qwen4_moe_residency(
    free_vram: usize,
    reserve_bytes: usize,
    l0_moe_bytes: usize,
    is_flist: bool,
    kv_mode: i32,
    expert_layers: usize,
) -> usize {
    let qsa_layers = expert_layers / 4;
    let fp = ModelFootprint {
        fixed_weights_bytes: 0,
        expert_layers,
        bytes_per_expert_layer: l0_moe_bytes,
        unembed_bytes: 0,
        cert_head_proxy_bytes: 0,
        kv_bytes_per_token_fp16: qsa_layers * 2048,
        kv_bytes_per_token_int8: qsa_layers * 1032,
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
    pub(crate) d_pf_dual_lut: Option<DeviceBuf>,
    pub(crate) dual_plan: Option<(DualPfPlan1664B, DualPoolDevicePtrs1664B)>,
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
            d_pf_dual_lut: None,
            dual_plan: None,
            ev_gu_ready: [make_ev()?, make_ev()?],
            ev_gu_free: [make_ev()?, make_ev()?],
            ev_dn_ready: [make_ev()?, make_ev()?],
            ev_dn_free: [make_ev()?, make_ev()?],
            last_gu_slot: None,
            last_dn_slot: None,
        }))
    }

    /// Issue `#1664` Phase B: right-sized partial cold-expert PCIe stager (`max_cold_per_layer`
    /// slots instead of `256`, e.g. `136` slots = `229.5 MiB` vs `432 MiB`) paired with a single
    /// `40 KiB` 40-layer device LUT (`>= 0` -> resident `UnifiedExpertPool`; `< 0` -> stager).
    pub(crate) fn try_alloc_dual_1664b(
        ctx: &Arc<CudaContextHandle>,
        plan: DualPfPlan1664B,
        pool_ptrs: DualPoolDevicePtrs1664B,
    ) -> Result<Option<Self>, String> {
        if std::env::var("LEANSONIC_Q4_PF_STAGE").ok().as_deref() == Some("0") {
            return Ok(None);
        }
        let stage_slots = plan.max_cold_per_layer.max(1);
        let gu_b = stage_slots * Q4_NVFP4_GU_STRIDE;
        let gusc_b = stage_slots * Q4_NVFP4_GUSC_STRIDE;
        let gusc2_b = stage_slots * Q4_NVFP4_GUSC2_STRIDE;
        let dn_b = stage_slots * Q4_NVFP4_DN_STRIDE;
        let dnsc_b = stage_slots * Q4_NVFP4_DNSC_STRIDE;
        let dnsc2_b = stage_slots * Q4_NVFP4_DNSC2_STRIDE;
        let needed_bytes = gu_b + gusc_b + gusc2_b + dn_b + dnsc_b + dnsc2_b + (48 << 20);
        let (raw_free, raw_total) = ctx.mem_info().unwrap_or((0, 0));
        let budget_bytes = std::env::var("LEANSONIC_VRAM_BUDGET_MIB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map(|mib| mib.saturating_mul(1024 * 1024));
        let already_used = raw_total.saturating_sub(raw_free);
        let free_vram =
            budget_bytes.map_or(raw_free, |b| raw_free.min(b.saturating_sub(already_used)));
        if free_vram < needed_bytes {
            return Ok(None);
        }
        let mut arena_plan = DeviceArenaPlan::new(DEVICE_ARENA_DEFAULT_ALIGN)?;
        let id_gu = arena_plan.reserve(gu_b)?;
        let id_gusc = arena_plan.reserve(gusc_b)?;
        let id_gusc2 = arena_plan.reserve(gusc2_b)?;
        let id_dn = arena_plan.reserve(dn_b)?;
        let id_dnsc = arena_plan.reserve(dnsc_b)?;
        let id_dnsc2 = arena_plan.reserve(dnsc2_b)?;
        let mut arena = arena_plan.build_uninit(ctx)?;
        let lut_bytes: &[u8] = unsafe {
            core::slice::from_raw_parts(
                plan.lut_all.as_ptr().cast::<u8>(),
                plan.lut_all.len() * core::mem::size_of::<i32>(),
            )
        };
        let d_lut = DeviceBuf::from_host_bytes(ctx, lut_bytes)?;
        let make_ev = || -> Result<CUevent, String> {
            let mut ev: CUevent = core::ptr::null_mut();
            unsafe {
                check_cu(
                    (ctx.api.cuEventCreate)(&mut ev, 0x02 /* CU_EVENT_DISABLE_TIMING */),
                    "cuEventCreate(pf_stage_dual_1664b)",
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
            d_pf_dual_lut: Some(d_lut),
            dual_plan: Some((plan, pool_ptrs)),
            ev_gu_ready: [make_ev()?, make_ev()?],
            ev_gu_free: [make_ev()?, make_ev()?],
            ev_dn_ready: [make_ev()?, make_ev()?],
            ev_dn_free: [make_ev()?, make_ev()?],
            last_gu_slot: None,
            last_dn_slot: None,
        }))
    }

    #[inline]
    pub(crate) fn dual_layer_ptrs(
        &self,
        layer_idx: usize,
    ) -> Option<(DualPoolDevicePtrs1664B, CUdeviceptr)> {
        let (_, pool_ptrs) = self.dual_plan.as_ref()?;
        let d_lut = self.d_pf_dual_lut.as_ref()?;
        Some((
            *pool_ptrs,
            d_lut.ptr + (layer_idx * crate::bevy_cache::Q4_NUM_EXPERTS * 4) as u64,
        ))
    }

    pub(crate) fn enqueue_gu(
        &mut self,
        layer_idx: usize,
        moe: &MoeWeightsGpu,
        slot: usize,
    ) -> Result<(), String> {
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
            if let Some((plan, _)) = self.dual_plan.as_ref() {
                for run in &plan.cold_runs[layer_idx] {
                    let hs = run.host_start as usize;
                    let ss = run.stage_start as usize;
                    let cnt = run.count as usize;
                    check_cu(
                        (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                            self.gu.ptr + (ss * Q4_NVFP4_GU_STRIDE) as u64,
                            h_gu.add(hs * Q4_NVFP4_GU_STRIDE).cast(),
                            cnt * Q4_NVFP4_GU_STRIDE,
                            self.ctx.h2d_stream,
                        ),
                        "HtoDAsync(pf_stage_dual_gu)",
                    )?;
                    check_cu(
                        (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                            self.gu_sc.ptr + (ss * Q4_NVFP4_GUSC_STRIDE) as u64,
                            h_gusc.add(hs * Q4_NVFP4_GUSC_STRIDE).cast(),
                            cnt * Q4_NVFP4_GUSC_STRIDE,
                            self.ctx.h2d_stream,
                        ),
                        "HtoDAsync(pf_stage_dual_gu_sc)",
                    )?;
                    check_cu(
                        (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                            self.gu_sc2.ptr + (ss * Q4_NVFP4_GUSC2_STRIDE) as u64,
                            h_gusc2.add(hs * Q4_NVFP4_GUSC2_STRIDE).cast(),
                            cnt * Q4_NVFP4_GUSC2_STRIDE,
                            self.ctx.h2d_stream,
                        ),
                        "HtoDAsync(pf_stage_dual_gu_sc2)",
                    )?;
                }
            } else {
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
            }
            check_cu(
                (self.ctx.api.cuEventRecord)(self.ev_gu_ready[slot], self.ctx.h2d_stream),
                "cuEventRecord(ev_gu_ready)",
            )?;
        }
        self.last_gu_slot = Some(slot);
        Ok(())
    }

    pub(crate) fn enqueue_dn(
        &mut self,
        layer_idx: usize,
        moe: &MoeWeightsGpu,
        slot: usize,
    ) -> Result<(), String> {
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
            if let Some((plan, _)) = self.dual_plan.as_ref() {
                for run in &plan.cold_runs[layer_idx] {
                    let hs = run.host_start as usize;
                    let ss = run.stage_start as usize;
                    let cnt = run.count as usize;
                    check_cu(
                        (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                            self.dn.ptr + (ss * Q4_NVFP4_DN_STRIDE) as u64,
                            h_dn.add(hs * Q4_NVFP4_DN_STRIDE).cast(),
                            cnt * Q4_NVFP4_DN_STRIDE,
                            self.ctx.h2d_stream,
                        ),
                        "HtoDAsync(pf_stage_dual_dn)",
                    )?;
                    check_cu(
                        (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                            self.dn_sc.ptr + (ss * Q4_NVFP4_DNSC_STRIDE) as u64,
                            h_dnsc.add(hs * Q4_NVFP4_DNSC_STRIDE).cast(),
                            cnt * Q4_NVFP4_DNSC_STRIDE,
                            self.ctx.h2d_stream,
                        ),
                        "HtoDAsync(pf_stage_dual_dn_sc)",
                    )?;
                    check_cu(
                        (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                            self.dn_sc2.ptr + (ss * Q4_NVFP4_DNSC2_STRIDE) as u64,
                            h_dnsc2.add(hs * Q4_NVFP4_DNSC2_STRIDE).cast(),
                            cnt * Q4_NVFP4_DNSC2_STRIDE,
                            self.ctx.h2d_stream,
                        ),
                        "HtoDAsync(pf_stage_dual_dn_sc2)",
                    )?;
                }
            } else {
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
            }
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
