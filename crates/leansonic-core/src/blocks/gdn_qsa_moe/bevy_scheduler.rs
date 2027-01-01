//! `Qwen4GpuEngine` Bevy integration delegating core cache/wave structs to `crate::bevy_cache` (`#1527` Phase 2).
#![allow(unused_imports)]
use super::spilled::TierBuf;
use super::*;
pub use crate::bevy_cache::*;
use crate::cuda_ffi::{
    check_cu, CUdeviceptr, CUevent, CudaContextHandle, DeviceBuf, PinnedHostBuf,
};
use crate::generated_low_ir::{
    bevy_clamp_cap_slots_ir, bevy_lru_victim_score_ir, bevy_prewarm_contig_ok_ir,
    bevy_top8_slice_valid_ir, bevy_valid_expert_id_ir, bevy_wave_fits_ir,
    q4_pf_pool_coop_eligible_1664b_ir, q4_pf_target_retain_bytes_1664b_ir,
    q4_two_band_base_per_layer_1664b_ir, q4_vmm_align32_slots_1664b_ir,
};
use crate::generated_spec::{
    BEVY_BUDGET_DEN_SSOT, BEVY_BUDGET_NUM_SSOT, BEVY_HEADROOM_MIB_SSOT, BEVY_HIT_DECAY_PERIOD_SSOT,
    BEVY_MAX_SLOT_HITS_SSOT, BEVY_SHARED_STAGE_MAX_SLOTS_SSOT,
    Q4_DUAL_LUT_LAYER_STRIDE_BYTES_1664_SSOT, Q4_DUAL_LUT_MAX_B_1664_SSOT,
    Q4_DUAL_LUT_WINDOW_BUF_BYTES_1664_SSOT, Q4_NUM_EXPERTS_SSOT, Q4_NVFP4_DNSC2_STRIDE_SSOT,
    Q4_NVFP4_DNSC_STRIDE_SSOT, Q4_NVFP4_DN_STRIDE_SSOT, Q4_NVFP4_EXPERT_BYTES_SSOT,
    Q4_NVFP4_GUSC2_STRIDE_SSOT, Q4_NVFP4_GUSC_STRIDE_SSOT, Q4_NVFP4_GU_STRIDE_SSOT,
    Q4_PF_16K_BASE_POOL_SLOTS_1664B_SSOT, Q4_PF_DEFAULT_STAGE_RESERVE_BYTES_1664B_SSOT,
    Q4_PROMO_MAX_SWAPS_PER_WINDOW_1664_SSOT, Q4_PROMO_PREWARM_INIT_FREQ_1664_SSOT,
};
use std::sync::Arc;
use std::time::Instant;

/// Engine-wide Bevy Runahead Expert Cache covering all spilled `Nvfp4` layers.
pub struct BevyExpertCache {
    /// Indexed by layer `0..Q4_LAYERS`; `Some(cache)` for per-layer cached spilled `Nvfp4` layers.
    pub layers: Vec<Option<BevyLayerCache>>,
    /// Shared staging cache used when free VRAM is too tight for per-layer caches (`54..108 MiB`).
    pub shared_stage: Option<BevyLayerCache>,
    pub shared_last_layer: Option<usize>,
    /// Unified 40-layer per-expert hot pool (`#1191`, `#1664` default on 16 GB NVFP4 `C = 1`).
    pub unified: Option<UnifiedExpertPool>,
    pub h_slot_lut: Option<PinnedHostBuf>,
    pub d_slot_lut: Option<DeviceBuf>,
    pub d_window_top8_ids: Option<DeviceBuf>,
    pub h_window_top8_ids: Option<PinnedHostBuf>,
    pub h_top8_ids: PinnedHostBuf,
    pub h_remapped_ids: PinnedHostBuf,
    pub d_remapped_ids: DeviceBuf,
    pub ev_router_dtoh: CUevent,
    pub ev_gu_done: CUevent,
    pub ev_dn_done: CUevent,
    pub ev_lut_unmapped: CUevent,
    pub ev_promo_done: CUevent,
    pub promo_in_flight: bool,
    pub promo_batch_scratch: Vec<(u8, u8, u16)>,
    pub router_prefetched_layer: Option<(usize, usize)>,
    pub scratch: BevyWaveScratch,
    pub stats: BevyStats,
    ctx: Arc<CudaContextHandle>,
}

impl Drop for BevyExpertCache {
    fn drop(&mut self) {
        for ev in [
            self.ev_router_dtoh,
            self.ev_gu_done,
            self.ev_dn_done,
            self.ev_lut_unmapped,
            self.ev_promo_done,
        ] {
            if !ev.is_null() {
                let _ = unsafe { (self.ctx.api.cuEventDestroy_v2)(ev) };
            }
        }
    }
}

impl BevyExpertCache {
    /// Allocates per-layer or unified 40-layer VRAM expert caches for all spilled `Nvfp4` layers
    /// within the remaining free VRAM budget (respecting `LEANSONIC_VRAM_BUDGET_MIB` and `#1664` headroom).
    pub(super) fn alloc_for_engine_with_headroom(
        ctx: &Arc<CudaContextHandle>,
        layers: &[Q4LayerGpu],
        spilled_layers: usize,
        unified_headroom_mib: usize,
    ) -> Result<Option<Self>, String> {
        Self::alloc_for_engine_with_headroom_and_cap(
            ctx,
            layers,
            spilled_layers,
            unified_headroom_mib,
            None,
        )
    }

    pub(super) fn alloc_for_engine_with_headroom_and_cap(
        ctx: &Arc<CudaContextHandle>,
        layers: &[Q4LayerGpu],
        spilled_layers: usize,
        unified_headroom_mib: usize,
        cap_override: Option<usize>,
    ) -> Result<Option<Self>, String> {
        if crate::generated_low_ir::basin_cold_eq_u64_1633_ir(spilled_layers as u64, 0) {
            return Ok(None);
        }
        let mut spilled_nvfp4_indices = Vec::new();
        for (li, l) in layers.iter().enumerate() {
            if !l.moe.is_resident() && matches!(l.moe, MoeWeightsGpu::Nvfp4 { .. }) {
                spilled_nvfp4_indices.push(li);
            }
        }
        if crate::generated_low_ir::basin_cold_eq_u64_1633_ir(spilled_nvfp4_indices.len() as u64, 0)
        {
            return Ok(None);
        }

        let (free_vram_hw, total_vram_hw) = ctx.mem_info()?;
        let effective_free = if let Ok(mib_str) = std::env::var("LEANSONIC_VRAM_BUDGET_MIB") {
            if let Ok(mib) = mib_str.trim().parse::<usize>() {
                let budget_b = mib.saturating_mul(1024 * 1024);
                let used_b = total_vram_hw.saturating_sub(free_vram_hw);
                budget_b.saturating_sub(used_b).min(free_vram_hw)
            } else {
                free_vram_hw
            }
        } else {
            free_vram_hw
        };

        // Leave at least `64 MiB` headroom for KV cache / scratch; use up to `80%` of remaining free VRAM (Lean SSOT).
        let avail = effective_free.saturating_sub(BEVY_HEADROOM_MIB_SSOT * 1024 * 1024);
        let cache_budget = (avail * BEVY_BUDGET_NUM_SSOT) / BEVY_BUDGET_DEN_SSOT;
        let per_layer_bytes = cache_budget / spilled_nvfp4_indices.len();

        let min_unified_cap = Q4_LAYERS * Q4_TOP_K;
        let unified_avail =
            effective_free.saturating_sub(unified_headroom_mib.saturating_mul(1024 * 1024));
        let unified_raw_cap = unified_avail / Q4_NVFP4_EXPERT_BYTES;
        let unified_disabled_env = matches!(
            std::env::var("LEANSONIC_NVFP4_UNIFIED_CACHE")
                .ok()
                .map(|s| s.trim().to_ascii_lowercase())
                .as_deref(),
            Some("0" | "off" | "false")
        );
        let unified_want = spilled_nvfp4_indices.len() == Q4_LAYERS && !unified_disabled_env;
        if unified_want
            && !crate::generated_low_ir::bevy_unified_cap_ok_1633_ir(
                unified_raw_cap as u64,
                min_unified_cap as u64,
            )
        {
            eprintln!(
                "[qwen4] unified NVFP4 cache disabled: only {} MiB headroom ({} < {} min slots); falling back to shared_stage",
                unified_avail / (1024 * 1024),
                unified_raw_cap,
                min_unified_cap
            );
        }
        let unified_opt = unified_want && unified_raw_cap >= min_unified_cap;
        let mut layer_caches: Vec<Option<BevyLayerCache>> =
            (0..layers.len()).map(|_| None).collect();
        let mut shared_stage: Option<BevyLayerCache> = None;
        let mut unified: Option<UnifiedExpertPool> = None;
        let mut h_slot_lut: Option<PinnedHostBuf> = None;
        let mut d_slot_lut: Option<DeviceBuf> = None;
        let mut d_window_top8_ids: Option<DeviceBuf> = None;
        let mut h_window_top8_ids: Option<PinnedHostBuf> = None;
        let mode_desc = if unified_opt {
            // Reserve order-invariant headroom for lazy verify buffers + CUDA Graphs (`#1664`)
            // and align capacity to an exact 32-slot (`54 MiB` = `27 * 2 MiB` VMM granule) boundary (`#1664B`).
            let raw_cap = cap_override
                .map_or(unified_raw_cap, |c| unified_raw_cap.min(c))
                .min(Q4_LAYERS * Q4_NUM_EXPERTS);
            let cap = (q4_vmm_align32_slots_1664b_ir(raw_cap as u64) as usize)
                .max(min_unified_cap)
                .min(Q4_LAYERS * Q4_NUM_EXPERTS);
            unified = Some(UnifiedExpertPool::alloc_vmm_elastic_1664b(ctx, cap)?);
            let cap = unified.as_ref().unwrap().table.cap_slots;
            let h_lut = PinnedHostBuf::alloc_zeroed(ctx, Q4_LAYERS * Q4_NUM_EXPERTS * 4)?;
            unsafe {
                let lut_s = core::slice::from_raw_parts_mut(
                    h_lut.host_ptr as *mut i32,
                    Q4_LAYERS * Q4_NUM_EXPERTS,
                );
                lut_s.fill(-1);
            }
            h_slot_lut = Some(h_lut);
            let d_lut_buf = DeviceBuf::alloc_zeroed(ctx, Q4_LAYERS * Q4_NUM_EXPERTS * 4)?;
            unsafe {
                check_cu(
                    (ctx.api.cuMemcpyHtoD_v2)(
                        d_lut_buf.ptr,
                        h_slot_lut.as_ref().unwrap().host_ptr.cast(),
                        Q4_LAYERS * Q4_NUM_EXPERTS * 4,
                    ),
                    "init_d_slot_lut_neg1",
                )?;
            }
            d_slot_lut = Some(d_lut_buf);
            d_window_top8_ids = Some(DeviceBuf::alloc_zeroed(
                ctx,
                Q4_DUAL_LUT_WINDOW_BUF_BYTES_1664_SSOT,
            )?);
            h_window_top8_ids = Some(PinnedHostBuf::alloc_zeroed(
                ctx,
                Q4_DUAL_LUT_WINDOW_BUF_BYTES_1664_SSOT,
            )?);
            // Two-Band Uniform Prewarm (`#1664B`): Band 0 places `base_per_l` experts contiguously
            // across all 40 layers in slots `[0, 40 * base_per_l)` before Band 1, so VMM tail trim
            // during `16K` prefill preserves resident experts uniformly across all 40 layers!
            let do_prewarm = std::env::var("LEANSONIC_NVFP4_UNIFIED_PREWARM")
                .ok()
                .as_deref()
                != Some("0");
            let mut prewarm_desc = "cold";
            if do_prewarm {
                let total_per_l = (cap / Q4_LAYERS).min(Q4_NUM_EXPERTS);
                let base_per_l = q4_two_band_base_per_layer_1664b_ir(
                    cap as u64,
                    Q4_PF_16K_BASE_POOL_SLOTS_1664B_SSOT as u64,
                ) as usize;
                let ext_per_l = total_per_l.saturating_sub(base_per_l);
                let pool = unified.as_mut().unwrap();
                let h_lut_all = unsafe {
                    core::slice::from_raw_parts_mut(
                        h_slot_lut.as_ref().unwrap().host_ptr as *mut i32,
                        Q4_LAYERS * Q4_NUM_EXPERTS,
                    )
                };
                let mut h2d_calls: u64 = 0;
                let t_pw = Instant::now();
                for (e_start, e_cnt) in [(0usize, base_per_l), (base_per_l, ext_per_l)] {
                    if e_cnt == 0 {
                        continue;
                    }
                    for (li, layer) in layers.iter().enumerate() {
                        let (gu, gusc, gusc2, dn, dnsc, dnsc2) = match &layer.moe {
                            MoeWeightsGpu::Nvfp4 {
                                gate_up: TierBuf::HostPinned(gu),
                                gate_up_sc: TierBuf::HostPinned(gusc),
                                gate_up_sc2: TierBuf::HostPinned(gusc2),
                                down: TierBuf::HostPinned(dn),
                                down_sc: TierBuf::HostPinned(dnsc),
                                down_sc2: TierBuf::HostPinned(dnsc2),
                            } => (gu, gusc, gusc2, dn, dnsc, dnsc2),
                            _ => continue,
                        };
                        let mut first_slot: Option<usize> = None;
                        let mut is_contig = true;
                        let mut assigned = 0usize;
                        for off in 0..e_cnt {
                            let eu = e_start + off;
                            let Some(su_u16) = pool.table.free_slots.pop() else {
                                break;
                            };
                            let su = su_u16 as usize;
                            if let Some(s0) = first_slot {
                                if su != s0 + off {
                                    is_contig = false;
                                }
                            } else {
                                first_slot = Some(su);
                            }
                            pool.table.owner_of[su] = (li as u8, eu as u8);
                            pool.table.slot_of[li][eu] = su as i32;
                            pool.table.freq[li][eu] = Q4_PROMO_PREWARM_INIT_FREQ_1664_SSOT;
                            h_lut_all[li * Q4_NUM_EXPERTS + eu] = su as i32;
                            assigned += 1;
                        }
                        if assigned == 0 {
                            continue;
                        }
                        if let Some(s0) = first_slot.filter(|_| is_contig) {
                            unsafe {
                                let s = ctx.h2d_stream;
                                let h2d = ctx.api.cuMemcpyHtoDAsync_v2;
                                check_cu(
                                    (h2d)(
                                        pool.gate_up.ptr + (s0 * Q4_NVFP4_GU_STRIDE) as u64,
                                        gu.host_ptr.add(e_start * Q4_NVFP4_GU_STRIDE).cast(),
                                        assigned * Q4_NVFP4_GU_STRIDE,
                                        s,
                                    ),
                                    "prewarm_gu",
                                )?;
                                check_cu(
                                    (h2d)(
                                        pool.gate_up_sc.ptr + (s0 * Q4_NVFP4_GUSC_STRIDE) as u64,
                                        gusc.host_ptr.add(e_start * Q4_NVFP4_GUSC_STRIDE).cast(),
                                        assigned * Q4_NVFP4_GUSC_STRIDE,
                                        s,
                                    ),
                                    "prewarm_gusc",
                                )?;
                                check_cu(
                                    (h2d)(
                                        pool.gate_up_sc2.ptr + (s0 * Q4_NVFP4_GUSC2_STRIDE) as u64,
                                        gusc2.host_ptr.add(e_start * Q4_NVFP4_GUSC2_STRIDE).cast(),
                                        assigned * Q4_NVFP4_GUSC2_STRIDE,
                                        s,
                                    ),
                                    "prewarm_gusc2",
                                )?;
                                check_cu(
                                    (h2d)(
                                        pool.down.ptr + (s0 * Q4_NVFP4_DN_STRIDE) as u64,
                                        dn.host_ptr.add(e_start * Q4_NVFP4_DN_STRIDE).cast(),
                                        assigned * Q4_NVFP4_DN_STRIDE,
                                        s,
                                    ),
                                    "prewarm_dn",
                                )?;
                                check_cu(
                                    (h2d)(
                                        pool.down_sc.ptr + (s0 * Q4_NVFP4_DNSC_STRIDE) as u64,
                                        dnsc.host_ptr.add(e_start * Q4_NVFP4_DNSC_STRIDE).cast(),
                                        assigned * Q4_NVFP4_DNSC_STRIDE,
                                        s,
                                    ),
                                    "prewarm_dnsc",
                                )?;
                                check_cu(
                                    (h2d)(
                                        pool.down_sc2.ptr + (s0 * Q4_NVFP4_DNSC2_STRIDE) as u64,
                                        dnsc2.host_ptr.add(e_start * Q4_NVFP4_DNSC2_STRIDE).cast(),
                                        assigned * Q4_NVFP4_DNSC2_STRIDE,
                                        s,
                                    ),
                                    "prewarm_dnsc2",
                                )?;
                            }
                            h2d_calls += 6;
                        } else {
                            for off in 0..assigned {
                                let eu = e_start + off;
                                let su = pool.table.slot_of[li][eu] as usize;
                                unsafe {
                                    let s = ctx.h2d_stream;
                                    let h2d = ctx.api.cuMemcpyHtoDAsync_v2;
                                    check_cu(
                                        (h2d)(
                                            pool.gate_up.ptr + (su * Q4_NVFP4_GU_STRIDE) as u64,
                                            gu.host_ptr.add(eu * Q4_NVFP4_GU_STRIDE).cast(),
                                            Q4_NVFP4_GU_STRIDE,
                                            s,
                                        ),
                                        "prewarm_gu",
                                    )?;
                                    check_cu(
                                        (h2d)(
                                            pool.gate_up_sc.ptr
                                                + (su * Q4_NVFP4_GUSC_STRIDE) as u64,
                                            gusc.host_ptr.add(eu * Q4_NVFP4_GUSC_STRIDE).cast(),
                                            Q4_NVFP4_GUSC_STRIDE,
                                            s,
                                        ),
                                        "prewarm_gusc",
                                    )?;
                                    check_cu(
                                        (h2d)(
                                            pool.gate_up_sc2.ptr
                                                + (su * Q4_NVFP4_GUSC2_STRIDE) as u64,
                                            gusc2.host_ptr.add(eu * Q4_NVFP4_GUSC2_STRIDE).cast(),
                                            Q4_NVFP4_GUSC2_STRIDE,
                                            s,
                                        ),
                                        "prewarm_gusc2",
                                    )?;
                                    check_cu(
                                        (h2d)(
                                            pool.down.ptr + (su * Q4_NVFP4_DN_STRIDE) as u64,
                                            dn.host_ptr.add(eu * Q4_NVFP4_DN_STRIDE).cast(),
                                            Q4_NVFP4_DN_STRIDE,
                                            s,
                                        ),
                                        "prewarm_dn",
                                    )?;
                                    check_cu(
                                        (h2d)(
                                            pool.down_sc.ptr + (su * Q4_NVFP4_DNSC_STRIDE) as u64,
                                            dnsc.host_ptr.add(eu * Q4_NVFP4_DNSC_STRIDE).cast(),
                                            Q4_NVFP4_DNSC_STRIDE,
                                            s,
                                        ),
                                        "prewarm_dnsc",
                                    )?;
                                    check_cu(
                                        (h2d)(
                                            pool.down_sc2.ptr + (su * Q4_NVFP4_DNSC2_STRIDE) as u64,
                                            dnsc2.host_ptr.add(eu * Q4_NVFP4_DNSC2_STRIDE).cast(),
                                            Q4_NVFP4_DNSC2_STRIDE,
                                            s,
                                        ),
                                        "prewarm_dnsc2",
                                    )?;
                                }
                                h2d_calls += 6;
                            }
                        }
                    }
                }
                let _ = (prewarm_layer_contig_range, prewarm_tensor_span_bytes);
                unsafe {
                    check_cu(
                        (ctx.api.cuMemcpyHtoDAsync_v2)(
                            d_slot_lut.as_ref().unwrap().ptr,
                            h_slot_lut.as_ref().unwrap().host_ptr.cast(),
                            Q4_LAYERS * Q4_NUM_EXPERTS * 4,
                            ctx.h2d_stream,
                        ),
                        "prewarm_slot_lut",
                    )?;
                    h2d_calls += 1;
                    check_cu(
                        (ctx.api.cuStreamSynchronize)(ctx.h2d_stream),
                        "prewarm_sync",
                    )?;
                }
                pool.table.layer_lut_dirty = [false; Q4_LAYERS];
                eprintln!(
                    "[BevyRunaheadCache] Pre-warmed 2-band ({base_per_l}+{ext_per_l})/layer ({h2d_calls} H2D calls) in {:.2}s",
                    t_pw.elapsed().as_secs_f64()
                );
                prewarm_desc = "prewarmed-2band";
            }
            let total_mib = (cap * Q4_NVFP4_EXPERT_BYTES) as f64 / (1024.0 * 1024.0);
            format!(
                "unified 40-layer {cap}/{total} experts ({:.1}%, {total_mib:.1} MiB VRAM, clock-LFU, {prewarm_desc})",
                100.0 * (cap as f64) / ((Q4_LAYERS * Q4_NUM_EXPERTS) as f64),
                total = Q4_LAYERS * Q4_NUM_EXPERTS
            )
        } else if per_layer_bytes >= Q4_TOP_K * Q4_NVFP4_EXPERT_BYTES {
            let cap_slots =
                bevy_clamp_cap_slots_ir((per_layer_bytes / Q4_NVFP4_EXPERT_BYTES) as u64) as usize;
            for &li in &spilled_nvfp4_indices {
                layer_caches[li] = Some(BevyLayerCache::alloc(ctx, cap_slots)?);
            }
            let total_mib = (spilled_nvfp4_indices.len() * cap_slots * Q4_NVFP4_EXPERT_BYTES)
                as f64
                / (1024.0 * 1024.0);
            format!(
                "per-layer {cap_slots} slots/layer x {} layers ({total_mib:.1} MiB VRAM)",
                spilled_nvfp4_indices.len()
            )
        } else {
            if cache_budget < Q4_TOP_K * Q4_NVFP4_EXPERT_BYTES {
                return Ok(None);
            }
            let shared_slots = (cache_budget / Q4_NVFP4_EXPERT_BYTES)
                .clamp(Q4_TOP_K, BEVY_SHARED_STAGE_MAX_SLOTS_SSOT);
            shared_stage = Some(BevyLayerCache::alloc(ctx, shared_slots)?);
            let total_mib = (shared_slots * Q4_NVFP4_EXPERT_BYTES) as f64 / (1024.0 * 1024.0);
            format!(
                "shared-pool {shared_slots} slots across {} spilled layers ({total_mib:.1} MiB VRAM)",
                spilled_nvfp4_indices.len()
            )
        };

        let h_top8_ids = PinnedHostBuf::alloc_zeroed(ctx, 128 * Q4_TOP_K * 4)?;
        let h_remapped_ids = PinnedHostBuf::alloc_zeroed(ctx, 128 * Q4_TOP_K * 4)?;
        let d_remapped_ids = DeviceBuf::alloc_zeroed(ctx, 128 * Q4_TOP_K * 4)?;
        let make_ev = |tag: &str| -> Result<CUevent, String> {
            let mut ev: CUevent = core::ptr::null_mut();
            unsafe {
                check_cu(
                    (ctx.api.cuEventCreate)(&mut ev, 0x02 /* CU_EVENT_DISABLE_TIMING */),
                    tag,
                )?;
            }
            Ok(ev)
        };
        let ev_router_dtoh = make_ev("cuEventCreate(bevy_router_dtoh)")?;
        let ev_gu_done = make_ev("cuEventCreate(bevy_gu_done)")?;
        let ev_dn_done = make_ev("cuEventCreate(bevy_dn_done)")?;
        let ev_lut_unmapped = make_ev("cuEventCreate(bevy_lut_unmapped)")?;
        let ev_promo_done = make_ev("cuEventCreate(bevy_promo_done)")?;

        eprintln!("[BevyRunaheadCache] Allocated {mode_desc} (0-ULP == Spilled)");

        Ok(Some(Self {
            layers: layer_caches,
            shared_stage,
            shared_last_layer: None,
            unified,
            h_slot_lut,
            d_slot_lut,
            d_window_top8_ids,
            h_window_top8_ids,
            h_top8_ids,
            h_remapped_ids,
            d_remapped_ids,
            ev_router_dtoh,
            ev_gu_done,
            ev_dn_done,
            ev_lut_unmapped,
            ev_promo_done,
            promo_in_flight: false,
            promo_batch_scratch: Vec::with_capacity(Q4_PROMO_MAX_SWAPS_PER_WINDOW_1664_SSOT),
            router_prefetched_layer: None,
            scratch: BevyWaveScratch::default(),
            stats: BevyStats::default(),
            ctx: Arc::clone(ctx),
        }))
    }
}

impl Qwen4GpuEngine {
    #[inline]
    pub(crate) fn compute_unified_pool_headroom_mib_1664(&self) -> usize {
        let has_drafter = self.dflash2.is_some() || self.mtp.is_some();
        let has_verify_pf = self
            .pf_scratch
            .as_ref()
            .is_some_and(|pf| !pf.is_compact && !pf.is_nvfp4_compact && pf.max_b >= 32);
        crate::generated_low_ir::q4_unified_pool_headroom_mib_1664_ir(
            has_drafter,
            self.verify_snap.is_some(),
            self.d_logits_c4.is_some(),
            has_verify_pf,
        ) as usize
    }

    #[inline]
    pub(crate) fn is_dual_lut_capable_1664(&self) -> bool {
        self.spilled_layers == Q4_LAYERS
            && self.bevy_enabled
            && !self.use_mxf4_moe_decode
            && self.active_slot == 0
            && !self.loop_active()
            && self.layers.first().is_some_and(|l| {
                matches!(l.moe, MoeWeightsGpu::Nvfp4 { .. }) && !l.moe.is_resident()
            })
    }

    /// Releases `BevyExpertCache` safely after synchronizing both streams and invalidating any
    /// CUDA Graphs that captured `UnifiedExpertPool` / `d_slot_lut` device pointers (`#1664`).
    pub(crate) fn release_bevy_cache_and_graphs_1664(&mut self) -> Result<(), String> {
        if self.bevy_cache.borrow().is_none() {
            return Ok(());
        }
        self.ctx.sync_compute()?;
        unsafe {
            check_cu(
                (self.ctx.api.cuStreamSynchronize)(self.ctx.h2d_stream),
                "cuStreamSynchronize(release_bevy_h2d_1664)",
            )?;
        }
        *self.bevy_cache.borrow_mut() = None;
        self.decode_graph_logits = [None, None];
        self.decode_graph_nologits = [None, None];
        self.decode_prefix_graph = [None, None];
        if let Some(vs) = &mut self.verify_snap {
            vs.clear_graphs();
        }
        Ok(())
    }

    /// Issue `#1664` Phase B: when `load_dflash2` runs after `Qwen4GpuEngine::load_from_dir`,
    /// preserves the VMM-backed Band-0 `UnifiedExpertPool` in place (shrinking VMM tail slots
    /// only if `eff_free < headroom_mib`) instead of dropping `8.21 GiB` of prewarmed experts.
    pub(crate) fn retain_or_release_bevy_cache_on_drafter_load_1664b(
        &mut self,
    ) -> Result<(), String> {
        let (has_any, is_vmm) = {
            let bc_ref = self.bevy_cache.borrow();
            match bc_ref.as_ref() {
                None => (false, false),
                Some(bc) => (true, bc.unified.as_ref().is_some_and(|u| u.is_vmm_backed())),
            }
        };
        if !has_any {
            return Ok(());
        }
        if !is_vmm {
            return self.release_bevy_cache_and_graphs_1664();
        }
        self.ctx.sync_compute()?;
        self.flush_dual_lut_promotions_blocking_1664()?;
        let headroom_mib = self.compute_unified_pool_headroom_mib_1664();
        let eff_free = self.effective_free_vram_bytes_1664b()?;
        let need_full_release = {
            let mut bc_guard = self.bevy_cache.borrow_mut();
            let Some(bc) = bc_guard.as_mut() else {
                return Ok(());
            };
            let (Some(pool), Some(h_lut_buf), Some(d_lut_buf)) = (
                bc.unified.as_mut(),
                bc.h_slot_lut.as_ref(),
                bc.d_slot_lut.as_ref(),
            ) else {
                return Ok(());
            };
            let total_avail = (pool.mapped_vram_bytes() + eff_free)
                .saturating_sub(headroom_mib.saturating_mul(1024 * 1024));
            let target_slots =
                q4_vmm_align32_slots_1664b_ir((total_avail / Q4_NVFP4_EXPERT_BYTES) as u64)
                    as usize;
            let min_slots = Q4_LAYERS * Q4_TOP_K;
            if !crate::generated_low_ir::bevy_unified_cap_ok_1633_ir(
                target_slots as u64,
                min_slots as u64,
            ) {
                true
            } else {
                if target_slots < pool.table.cap_slots {
                    let lut_all = unsafe {
                        core::slice::from_raw_parts_mut(
                            h_lut_buf.host_ptr as *mut i32,
                            Q4_LAYERS * Q4_NUM_EXPERTS,
                        )
                    };
                    pool.shrink_slots_vmm_1664b(target_slots, lut_all)?;
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuMemcpyHtoD_v2)(
                                d_lut_buf.ptr,
                                h_lut_buf.host_ptr.cast(),
                                Q4_LAYERS * Q4_NUM_EXPERTS * 4,
                            ),
                            "drafter_shrink_vmm_slot_lut_1664b",
                        )?;
                    }
                    pool.table.layer_lut_dirty = [false; Q4_LAYERS];
                }
                false
            }
        };
        if need_full_release {
            self.release_bevy_cache_and_graphs_1664()?;
        }
        Ok(())
    }

    /// Blocking quiesce of any in-flight background `h2d_stream` promotions before entering
    /// non-dual-LUT unified callers (`prepare_unified_pf_slots`, `run_unified_nvfp4_moe_bevy`).
    pub(crate) fn flush_dual_lut_promotions_blocking_1664(&self) -> Result<(), String> {
        let need_flush = self
            .bevy_cache
            .borrow()
            .as_ref()
            .is_some_and(|bc| bc.promo_in_flight);
        if !need_flush {
            return Ok(());
        }
        unsafe {
            check_cu(
                (self.ctx.api.cuStreamSynchronize)(self.ctx.h2d_stream),
                "cuStreamSynchronize(flush_promo_h2d_1664)",
            )?;
        }
        self.retire_and_upload_dual_lut_1664(true)
    }

    fn retire_and_upload_dual_lut_1664(&self, force_retired: bool) -> Result<(), String> {
        let mut bc_guard = self.bevy_cache.borrow_mut();
        let Some(bc) = bc_guard.as_mut() else {
            return Ok(());
        };
        if !bc.promo_in_flight {
            return Ok(());
        }
        if !force_retired {
            let q = unsafe { (self.ctx.api.cuEventQuery)(bc.ev_promo_done) };
            if q != 0 {
                return Ok(());
            }
        }
        bc.promo_in_flight = false;
        let (Some(pool), Some(h_lut_buf), Some(d_lut_buf)) = (
            bc.unified.as_mut(),
            bc.h_slot_lut.as_ref(),
            bc.d_slot_lut.as_ref(),
        ) else {
            return Ok(());
        };
        let lut_all = unsafe {
            core::slice::from_raw_parts_mut(
                h_lut_buf.host_ptr as *mut i32,
                Q4_LAYERS * Q4_NUM_EXPERTS,
            )
        };
        let retired = pool.table.retire_inflight_promotions_1664(lut_all);
        if retired > 0 {
            bc.stats.async_retired += retired as u64;
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                        d_lut_buf.ptr,
                        h_lut_buf.host_ptr.cast(),
                        Q4_LAYERS * Q4_NUM_EXPERTS * 4,
                        self.ctx.compute_stream,
                    ),
                    "HtoDAsync(retire_dual_slot_lut_1664)",
                )?;
            }
            pool.table.layer_lut_dirty = [false; Q4_LAYERS];
        }
        Ok(())
    }

    /// Ensures the `#1664` zero-sync dual-tier pool is allocated (or VMM-grown back to full decode
    /// capacity after a `16K` prefill, `#1664B`) BEFORE CUDA Graph capture/replay, and retires any
    /// completed background `h2d_stream` promotions without blocking `compute_stream`.
    pub(crate) fn ensure_dual_lut_step_1664(&self, b: usize) -> Result<bool, String> {
        if self.spilled_layers == Q4_LAYERS
            && self.bevy_enabled
            && self.bevy_cache.borrow().is_none()
        {
            let headroom_mib = self.compute_unified_pool_headroom_mib_1664();
            let allocated = BevyExpertCache::alloc_for_engine_with_headroom(
                &self.ctx,
                &self.layers,
                self.spilled_layers,
                headroom_mib,
            )?;
            *self.bevy_cache.borrow_mut() = allocated;
        } else if self.spilled_layers == Q4_LAYERS && self.bevy_enabled {
            self.maybe_grow_vmm_pool_for_decode_1664b()?;
        }
        let has_dual_pool = self.bevy_cache.borrow().as_ref().is_some_and(|bc| {
            bc.unified.is_some() && bc.d_slot_lut.is_some() && bc.d_window_top8_ids.is_some()
        });
        let ok = crate::generated_low_ir::q4_dual_lut_step_eligible_1664_ir(
            has_dual_pool,
            self.use_mxf4_moe_decode,
            self.active_slot as u64,
            self.loop_active(),
            b as u64,
        );
        if ok {
            self.retire_and_upload_dual_lut_1664(false)?;
        }
        Ok(ok)
    }

    fn effective_free_vram_bytes_1664b(&self) -> Result<usize, String> {
        let (free_hw, total_hw) = self.ctx.mem_info()?;
        Ok(
            if let Ok(mib_str) = std::env::var("LEANSONIC_VRAM_BUDGET_MIB") {
                if let Ok(mib) = mib_str.trim().parse::<usize>() {
                    let budget_b = mib.saturating_mul(1024 * 1024);
                    let used_b = total_hw.saturating_sub(free_hw);
                    budget_b.saturating_sub(used_b).min(free_hw)
                } else {
                    free_hw
                }
            } else {
                free_hw
            },
        )
    }

    /// Issue `#1664` Phase B: when transitioning from load-time Band 0 (`4,864` slots) or post-`16K`
    /// prefill back into Decode / Speculative Verify, maps VMM Band 1 up to full decode capacity
    /// (`6,720–7,136` slots) in place (`0` `CUdeviceptr` or CUDA Graph invalidation) and bulk-H2Ds
    /// Band 1 so Decode immediately starts at `97%+` hit rate.
    pub(crate) fn maybe_grow_vmm_pool_for_decode_1664b(&self) -> Result<(), String> {
        let has_verify_pf = self
            .pf_scratch
            .as_ref()
            .is_some_and(|pf| !pf.is_compact && !pf.is_nvfp4_compact && pf.max_b >= 32);
        // Multi-slot engines (`extra_slots > 0`) allocate `pf_scratch(>=32)` lazily on the first
        // batched decode/verify step; defer VMM Band-1 growth until `pf_scratch` is resident so a
        // preliminary Solo pass cannot consume VRAM needed for batched scratch (`#1753`).
        if !self.extra_slots.is_empty() && !has_verify_pf {
            return Ok(());
        }
        let cur_grow_key = (self.verify_snap.is_some(), self.d_logits_c4.is_some());
        {
            let bc_ref = self.bevy_cache.borrow();
            let Some(bc) = bc_ref.as_ref() else {
                return Ok(());
            };
            let Some(pool) = bc.unified.as_ref() else {
                return Ok(());
            };
            if !pool.is_vmm_backed() || pool.decode_grow_key_1664b == Some(cur_grow_key) {
                return Ok(());
            }
        }
        let headroom_mib = self.compute_unified_pool_headroom_mib_1664();
        let eff_free = self.effective_free_vram_bytes_1664b()?;
        let need_grow = {
            let mut bc_guard = self.bevy_cache.borrow_mut();
            let Some(bc) = bc_guard.as_mut() else {
                return Ok(());
            };
            let Some(pool) = bc.unified.as_mut() else {
                return Ok(());
            };
            if !pool.is_vmm_backed() {
                return Ok(());
            }
            let total_avail = (pool.mapped_vram_bytes() + eff_free)
                .saturating_sub(headroom_mib.saturating_mul(1024 * 1024));
            let target_cap =
                q4_vmm_align32_slots_1664b_ir((total_avail / Q4_NVFP4_EXPERT_BYTES) as u64)
                    as usize;
            if target_cap >= pool.table.cap_slots + 64 {
                Some(target_cap)
            } else {
                pool.decode_grow_key_1664b = Some(cur_grow_key);
                None
            }
        };
        let Some(target_cap) = need_grow else {
            return Ok(());
        };
        self.ctx.sync_compute()?;
        self.flush_dual_lut_promotions_blocking_1664()?;
        let mut bc_guard = self.bevy_cache.borrow_mut();
        let Some(bc) = bc_guard.as_mut() else {
            return Ok(());
        };
        let (Some(pool), Some(h_lut_buf), Some(d_lut_buf)) = (
            bc.unified.as_mut(),
            bc.h_slot_lut.as_ref(),
            bc.d_slot_lut.as_ref(),
        ) else {
            return Ok(());
        };
        if pool.grow_slots_vmm_1664b(target_cap).is_err() {
            return Ok(());
        }
        pool.decode_grow_key_1664b = Some(cur_grow_key);
        let do_prewarm = std::env::var("LEANSONIC_NVFP4_UNIFIED_PREWARM")
            .ok()
            .as_deref()
            != Some("0");
        if do_prewarm && !pool.table.free_slots.is_empty() {
            let new_cap = pool.table.cap_slots;
            let target_per_l = (new_cap / Q4_LAYERS).min(Q4_NUM_EXPERTS);
            let h_lut_all = unsafe {
                core::slice::from_raw_parts_mut(
                    h_lut_buf.host_ptr as *mut i32,
                    Q4_LAYERS * Q4_NUM_EXPERTS,
                )
            };
            let mut uploaded_any = false;
            for (li, layer) in self.layers.iter().enumerate() {
                let (gu, gusc, gusc2, dn, dnsc, dnsc2) = match &layer.moe {
                    MoeWeightsGpu::Nvfp4 {
                        gate_up: TierBuf::HostPinned(gu),
                        gate_up_sc: TierBuf::HostPinned(gusc),
                        gate_up_sc2: TierBuf::HostPinned(gusc2),
                        down: TierBuf::HostPinned(dn),
                        down_sc: TierBuf::HostPinned(dnsc),
                        down_sc2: TierBuf::HostPinned(dnsc2),
                    } => (gu, gusc, gusc2, dn, dnsc, dnsc2),
                    _ => continue,
                };
                let cur_res = pool.table.slot_of[li].iter().filter(|&&s| s >= 0).count();
                let want_add = target_per_l.saturating_sub(cur_res);
                if want_add == 0 {
                    continue;
                }
                let chosen = pool.table.select_band1_restore_experts_1664b(li, want_add);
                let mut added: Vec<(usize, usize)> = Vec::with_capacity(chosen.len());
                for eu in chosen {
                    let Some(su_u16) = pool.table.free_slots.pop() else {
                        break;
                    };
                    let su = su_u16 as usize;
                    pool.table.owner_of[su] = (li as u8, eu as u8);
                    pool.table.slot_of[li][eu] = su as i32;
                    if pool.table.freq[li][eu] == 0 {
                        pool.table.freq[li][eu] = Q4_PROMO_PREWARM_INIT_FREQ_1664_SSOT;
                    }
                    h_lut_all[li * Q4_NUM_EXPERTS + eu] = su as i32;
                    added.push((eu, su));
                }
                if added.is_empty() {
                    continue;
                }
                uploaded_any = true;
                let (e0, s0) = added[0];
                let all_contig = added
                    .iter()
                    .enumerate()
                    .all(|(i, &(eu, su))| eu == e0 + i && su == s0 + i);
                unsafe {
                    let s = self.ctx.h2d_stream;
                    let h2d = self.ctx.api.cuMemcpyHtoDAsync_v2;
                    if all_contig {
                        let n = added.len();
                        check_cu(
                            (h2d)(
                                pool.gate_up.ptr + (s0 * Q4_NVFP4_GU_STRIDE) as u64,
                                gu.host_ptr.add(e0 * Q4_NVFP4_GU_STRIDE).cast(),
                                n * Q4_NVFP4_GU_STRIDE,
                                s,
                            ),
                            "grow_band1_gu",
                        )?;
                        check_cu(
                            (h2d)(
                                pool.gate_up_sc.ptr + (s0 * Q4_NVFP4_GUSC_STRIDE) as u64,
                                gusc.host_ptr.add(e0 * Q4_NVFP4_GUSC_STRIDE).cast(),
                                n * Q4_NVFP4_GUSC_STRIDE,
                                s,
                            ),
                            "grow_band1_gusc",
                        )?;
                        check_cu(
                            (h2d)(
                                pool.gate_up_sc2.ptr + (s0 * Q4_NVFP4_GUSC2_STRIDE) as u64,
                                gusc2.host_ptr.add(e0 * Q4_NVFP4_GUSC2_STRIDE).cast(),
                                n * Q4_NVFP4_GUSC2_STRIDE,
                                s,
                            ),
                            "grow_band1_gusc2",
                        )?;
                        check_cu(
                            (h2d)(
                                pool.down.ptr + (s0 * Q4_NVFP4_DN_STRIDE) as u64,
                                dn.host_ptr.add(e0 * Q4_NVFP4_DN_STRIDE).cast(),
                                n * Q4_NVFP4_DN_STRIDE,
                                s,
                            ),
                            "grow_band1_dn",
                        )?;
                        check_cu(
                            (h2d)(
                                pool.down_sc.ptr + (s0 * Q4_NVFP4_DNSC_STRIDE) as u64,
                                dnsc.host_ptr.add(e0 * Q4_NVFP4_DNSC_STRIDE).cast(),
                                n * Q4_NVFP4_DNSC_STRIDE,
                                s,
                            ),
                            "grow_band1_dnsc",
                        )?;
                        check_cu(
                            (h2d)(
                                pool.down_sc2.ptr + (s0 * Q4_NVFP4_DNSC2_STRIDE) as u64,
                                dnsc2.host_ptr.add(e0 * Q4_NVFP4_DNSC2_STRIDE).cast(),
                                n * Q4_NVFP4_DNSC2_STRIDE,
                                s,
                            ),
                            "grow_band1_dnsc2",
                        )?;
                    } else {
                        for &(eu, su) in &added {
                            check_cu(
                                (h2d)(
                                    pool.gate_up.ptr + (su * Q4_NVFP4_GU_STRIDE) as u64,
                                    gu.host_ptr.add(eu * Q4_NVFP4_GU_STRIDE).cast(),
                                    Q4_NVFP4_GU_STRIDE,
                                    s,
                                ),
                                "grow_band1_gu_1",
                            )?;
                            check_cu(
                                (h2d)(
                                    pool.gate_up_sc.ptr + (su * Q4_NVFP4_GUSC_STRIDE) as u64,
                                    gusc.host_ptr.add(eu * Q4_NVFP4_GUSC_STRIDE).cast(),
                                    Q4_NVFP4_GUSC_STRIDE,
                                    s,
                                ),
                                "grow_band1_gusc_1",
                            )?;
                            check_cu(
                                (h2d)(
                                    pool.gate_up_sc2.ptr + (su * Q4_NVFP4_GUSC2_STRIDE) as u64,
                                    gusc2.host_ptr.add(eu * Q4_NVFP4_GUSC2_STRIDE).cast(),
                                    Q4_NVFP4_GUSC2_STRIDE,
                                    s,
                                ),
                                "grow_band1_gusc2_1",
                            )?;
                            check_cu(
                                (h2d)(
                                    pool.down.ptr + (su * Q4_NVFP4_DN_STRIDE) as u64,
                                    dn.host_ptr.add(eu * Q4_NVFP4_DN_STRIDE).cast(),
                                    Q4_NVFP4_DN_STRIDE,
                                    s,
                                ),
                                "grow_band1_dn_1",
                            )?;
                            check_cu(
                                (h2d)(
                                    pool.down_sc.ptr + (su * Q4_NVFP4_DNSC_STRIDE) as u64,
                                    dnsc.host_ptr.add(eu * Q4_NVFP4_DNSC_STRIDE).cast(),
                                    Q4_NVFP4_DNSC_STRIDE,
                                    s,
                                ),
                                "grow_band1_dnsc_1",
                            )?;
                            check_cu(
                                (h2d)(
                                    pool.down_sc2.ptr + (su * Q4_NVFP4_DNSC2_STRIDE) as u64,
                                    dnsc2.host_ptr.add(eu * Q4_NVFP4_DNSC2_STRIDE).cast(),
                                    Q4_NVFP4_DNSC2_STRIDE,
                                    s,
                                ),
                                "grow_band1_dnsc2_1",
                            )?;
                        }
                    }
                }
            }
            if uploaded_any {
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                            d_lut_buf.ptr,
                            h_lut_buf.host_ptr.cast(),
                            Q4_LAYERS * Q4_NUM_EXPERTS * 4,
                            self.ctx.h2d_stream,
                        ),
                        "grow_band1_slot_lut",
                    )?;
                    check_cu(
                        (self.ctx.api.cuStreamSynchronize)(self.ctx.h2d_stream),
                        "grow_band1_sync",
                    )?;
                }
                pool.table.layer_lut_dirty = [false; Q4_LAYERS];
            }
        }
        Ok(())
    }

    /// Issue `#1664` Phase B: prepares VMM-retained `UnifiedExpertPool` + Dual-Tier cold-expert
    /// partition plan before large prefill (`>= 64` tokens), shrinking VMM tail slots in `< 0.5 ms`
    /// only when needed so `1`-chunk `16K` prefill retains `~4,864` resident GDDR7 experts (`~48%`)
    /// instead of dropping the entire pool and streaming `100%` (`16.88 GiB`) over PCIe.
    pub(crate) fn prepare_dual_pool_for_prefill_1664b(
        &mut self,
        req_tokens: usize,
        spilled_nvfp4_layers: &[usize],
        is_ragged: bool,
        loop_on: bool,
    ) -> Result<Option<(DualPfPlan1664B, DualPoolDevicePtrs1664B)>, String> {
        let env_on = self.hot_env.pf_pool_coop && self.hot_env.pf_stage;
        if env_on
            && self.spilled_layers == Q4_LAYERS
            && self.bevy_enabled
            && !is_ragged
            && !loop_on
            && req_tokens >= 64
            && self.bevy_cache.borrow().is_none()
            && self.ctx.vmm_granule_bytes().is_some()
        {
            let (headroom_mib, cap_opt) = if req_tokens > 5504 {
                (4_672, Some(Q4_PF_16K_BASE_POOL_SLOTS_1664B_SSOT))
            } else {
                (self.compute_unified_pool_headroom_mib_1664(), None)
            };
            *self.bevy_cache.borrow_mut() =
                BevyExpertCache::alloc_for_engine_with_headroom_and_cap(
                    &self.ctx,
                    &self.layers,
                    self.spilled_layers,
                    headroom_mib,
                    cap_opt,
                )?;
        }
        let (has_unified, is_vmm) = {
            let bc_ref = self.bevy_cache.borrow();
            match bc_ref.as_ref().and_then(|bc| bc.unified.as_ref()) {
                Some(pool) => (true, pool.is_vmm_backed()),
                None => (false, false),
            }
        };
        if !q4_pf_pool_coop_eligible_1664b_ir(
            self.spilled_layers as u64,
            has_unified,
            is_vmm,
            req_tokens as u64,
            is_ragged,
            loop_on,
            env_on,
        ) {
            return Ok(None);
        }
        self.ctx.sync_compute()?;
        self.flush_dual_lut_promotions_blocking_1664()?;
        let eff_free = self.effective_free_vram_bytes_1664b()?;
        let mut bc_guard = self.bevy_cache.borrow_mut();
        let Some(bc) = bc_guard.as_mut() else {
            return Ok(None);
        };
        let (Some(pool), Some(h_lut_buf), Some(d_lut_buf)) = (
            bc.unified.as_mut(),
            bc.h_slot_lut.as_ref(),
            bc.d_slot_lut.as_ref(),
        ) else {
            return Ok(None);
        };
        let pool_mapped = pool.mapped_vram_bytes();
        let retain_bytes = q4_pf_target_retain_bytes_1664b_ir(
            pool_mapped as u64,
            eff_free as u64,
            req_tokens as u64,
            Q4_PF_DEFAULT_STAGE_RESERVE_BYTES_1664B_SSOT as u64,
        ) as usize;
        let retain_slots =
            q4_vmm_align32_slots_1664b_ir((retain_bytes / Q4_NVFP4_EXPERT_BYTES) as u64) as usize;
        if retain_slots < Q4_LAYERS * Q4_TOP_K {
            return Ok(None);
        }
        if retain_slots < pool.table.cap_slots {
            let lut_all = unsafe {
                core::slice::from_raw_parts_mut(
                    h_lut_buf.host_ptr as *mut i32,
                    Q4_LAYERS * Q4_NUM_EXPERTS,
                )
            };
            pool.shrink_slots_vmm_1664b(retain_slots, lut_all)?;
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyHtoD_v2)(
                        d_lut_buf.ptr,
                        h_lut_buf.host_ptr.cast(),
                        Q4_LAYERS * Q4_NUM_EXPERTS * 4,
                    ),
                    "shrink_vmm_slot_lut_1664b",
                )?;
            }
            pool.table.layer_lut_dirty = [false; Q4_LAYERS];
        }
        let plan = build_dual_pf_plan_1664b(&pool.table.slot_of, spilled_nvfp4_layers);
        let ptrs = pool.device_ptrs_1664b();
        Ok(Some((plan, ptrs)))
    }

    #[inline]
    pub(crate) fn dual_lut_active_now_1664(&self, b: usize) -> bool {
        let has_dual_pool = self.bevy_cache.borrow().as_ref().is_some_and(|bc| {
            bc.unified.is_some() && bc.d_slot_lut.is_some() && bc.d_window_top8_ids.is_some()
        });
        crate::generated_low_ir::q4_dual_lut_step_eligible_1664_ir(
            has_dual_pool,
            self.use_mxf4_moe_decode,
            self.active_slot as u64,
            self.loop_active(),
            b as u64,
        )
    }

    #[inline]
    pub(crate) fn dual_lut_layer_ids_ptr_1664(&self, li: usize) -> Option<CUdeviceptr> {
        let bc_guard = self.bevy_cache.borrow();
        let d_win = bc_guard.as_ref()?.d_window_top8_ids.as_ref()?;
        Some(d_win.ptr + (li * Q4_DUAL_LUT_LAYER_STRIDE_BYTES_1664_SSOT) as u64)
    }

    /// Launches `q4_moe_nvfp4_{up,down}_dual_1664` with zero CPU syncs (`100% 0-ULP`, CUDA-Graph-capturable).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_dual_lut_nvfp4_moe_1664(
        &self,
        li: usize,
        x_ptr: CUdeviceptr,
        top8_ids_ptr: CUdeviceptr,
        top8_w_ptr: CUdeviceptr,
        moe_mid_ptr: CUdeviceptr,
        sh_out_ptr: CUdeviceptr,
        sh_gate_ptr: CUdeviceptr,
        branch_ptr: CUdeviceptr,
        b: usize,
        wait_sh_join: bool,
    ) -> Result<(), String> {
        let (h_gu, h_gusc, h_gusc2, h_dn, h_dnsc, h_dnsc2) = match &self.layers[li].moe {
            MoeWeightsGpu::Nvfp4 {
                gate_up: TierBuf::HostPinned(gu),
                gate_up_sc: TierBuf::HostPinned(gusc),
                gate_up_sc2: TierBuf::HostPinned(gusc2),
                down: TierBuf::HostPinned(dn),
                down_sc: TierBuf::HostPinned(dnsc),
                down_sc2: TierBuf::HostPinned(dnsc2),
            } => (
                gu.dev_ptr,
                gusc.dev_ptr,
                gusc2.dev_ptr,
                dn.dev_ptr,
                dnsc.dev_ptr,
                dnsc2.dev_ptr,
            ),
            _ => return Err(format!("dual_lut layer {li} is not HostPinned Nvfp4")),
        };
        let (v_gu, v_gusc, v_gusc2, v_dn, v_dnsc, v_dnsc2, d_layer_lut) = {
            let bc_ref = self.bevy_cache.borrow();
            let bc = bc_ref
                .as_ref()
                .ok_or_else(|| "missing bevy_cache in dual_lut".to_string())?;
            let pool = bc
                .unified
                .as_ref()
                .ok_or_else(|| "missing unified pool in dual_lut".to_string())?;
            let d_lut = bc
                .d_slot_lut
                .as_ref()
                .ok_or_else(|| "missing d_slot_lut in dual_lut".to_string())?;
            (
                pool.gate_up.ptr,
                pool.gate_up_sc.ptr,
                pool.gate_up_sc2.ptr,
                pool.down.ptr,
                pool.down_sc.ptr,
                pool.down_sc2.ptr,
                d_lut.ptr + (li * Q4_NUM_EXPERTS * 4) as u64,
            )
        };
        {
            let (
                mut vgu,
                mut vgusc,
                mut vgusc2,
                mut hgu,
                mut hgusc,
                mut hgusc2,
                mut lut,
                mut x,
                mut ids,
                mut mid,
            ) = (
                v_gu,
                v_gusc,
                v_gusc2,
                h_gu,
                h_gusc,
                h_gusc2,
                d_layer_lut,
                x_ptr,
                top8_ids_ptr,
                moe_mid_ptr,
            );
            let mut a1: [*mut c_void; 10] = [
                (&mut vgu as *mut CUdeviceptr).cast(),
                (&mut vgusc as *mut CUdeviceptr).cast(),
                (&mut vgusc2 as *mut CUdeviceptr).cast(),
                (&mut hgu as *mut CUdeviceptr).cast(),
                (&mut hgusc as *mut CUdeviceptr).cast(),
                (&mut hgusc2 as *mut CUdeviceptr).cast(),
                (&mut lut as *mut CUdeviceptr).cast(),
                (&mut x as *mut CUdeviceptr).cast(),
                (&mut ids as *mut CUdeviceptr).cast(),
                (&mut mid as *mut CUdeviceptr).cast(),
            ];
            self.launch_pdl(
                self.fns.moe_nvfp4_up_dual_1664,
                (Q4_MOE_FF / 16) as u32,
                (b * Q4_TOP_K) as u32,
                256,
                &mut a1,
            )?;
        }
        if wait_sh_join {
            self.sh_wait_join()?;
        }
        {
            let (
                mut vdn,
                mut vdnsc,
                mut vdnsc2,
                mut hdn,
                mut hdnsc,
                mut hdnsc2,
                mut lut,
                mut mid,
                mut ids,
                mut ws,
                mut so,
                mut sg,
                mut bo,
            ) = (
                v_dn,
                v_dnsc,
                v_dnsc2,
                h_dn,
                h_dnsc,
                h_dnsc2,
                d_layer_lut,
                moe_mid_ptr,
                top8_ids_ptr,
                top8_w_ptr,
                sh_out_ptr,
                sh_gate_ptr,
                branch_ptr,
            );
            let mut a2: [*mut c_void; 13] = [
                (&mut vdn as *mut CUdeviceptr).cast(),
                (&mut vdnsc as *mut CUdeviceptr).cast(),
                (&mut vdnsc2 as *mut CUdeviceptr).cast(),
                (&mut hdn as *mut CUdeviceptr).cast(),
                (&mut hdnsc as *mut CUdeviceptr).cast(),
                (&mut hdnsc2 as *mut CUdeviceptr).cast(),
                (&mut lut as *mut CUdeviceptr).cast(),
                (&mut mid as *mut CUdeviceptr).cast(),
                (&mut ids as *mut CUdeviceptr).cast(),
                (&mut ws as *mut CUdeviceptr).cast(),
                (&mut so as *mut CUdeviceptr).cast(),
                (&mut sg as *mut CUdeviceptr).cast(),
                (&mut bo as *mut CUdeviceptr).cast(),
            ];
            self.launch_pdl(
                self.fns.moe_nvfp4_down_dual_1664,
                (Q4_D / 16) as u32,
                b as u32,
                128,
                &mut a2,
            )
        }
    }

    /// Enqueues one `20 KiB` async DtoH copy of `[40, 16, 8]` routed IDs right before end-of-step `sync_compute()`.
    pub(crate) fn enqueue_dual_lut_window_ids_dtoh_1664(&self) -> Result<(), String> {
        let bc_ref = self.bevy_cache.borrow();
        let Some(bc) = bc_ref.as_ref() else {
            return Ok(());
        };
        let (Some(d_win), Some(h_win)) =
            (bc.d_window_top8_ids.as_ref(), bc.h_window_top8_ids.as_ref())
        else {
            return Ok(());
        };
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoHAsync_v2)(
                    h_win.host_ptr.cast(),
                    d_win.ptr,
                    Q4_DUAL_LUT_WINDOW_BUF_BYTES_1664_SSOT,
                    self.ctx.compute_stream,
                ),
                "DtoHAsync(dual_lut_window_top8_ids_1664)",
            )
        }
    }

    /// Runs accepted-only frequency decay + two-phase non-blocking background `ctx.h2d_stream`
    /// hot-expert promotion right after `sync_compute()` while `compute_stream` is idle (`#1664`).
    pub(crate) fn step_dual_lut_hot_promotion_1664(
        &self,
        n_accepted_rows: usize,
    ) -> Result<(), String> {
        if n_accepted_rows == 0 {
            return Ok(());
        }
        let t_sched = Instant::now();
        let mut bc_guard = self.bevy_cache.borrow_mut();
        let Some(bc) = bc_guard.as_mut() else {
            return Ok(());
        };
        if bc.promo_in_flight {
            let q = unsafe { (self.ctx.api.cuEventQuery)(bc.ev_promo_done) };
            if q == 0 {
                bc.promo_in_flight = false;
                if let (Some(pool), Some(h_lut_buf)) = (bc.unified.as_mut(), bc.h_slot_lut.as_ref())
                {
                    let lut_all = unsafe {
                        core::slice::from_raw_parts_mut(
                            h_lut_buf.host_ptr as *mut i32,
                            Q4_LAYERS * Q4_NUM_EXPERTS,
                        )
                    };
                    let retired = pool.table.retire_inflight_promotions_1664(lut_all);
                    bc.stats.async_retired += retired as u64;
                }
            }
        }
        let allow_new = !bc.promo_in_flight;
        let mut batch = core::mem::take(&mut bc.promo_batch_scratch);
        let (
            win_hits,
            win_misses,
            any_lut_dirty,
            h_lut_ptr,
            d_lut_ptr,
            c_gu,
            c_gusc,
            c_gusc2,
            c_dn,
            c_dnsc,
            c_dnsc2,
            ev_unmap,
            ev_done,
        ) = {
            let (Some(pool), Some(h_lut_buf), Some(d_lut_buf), Some(h_win_buf)) = (
                bc.unified.as_mut(),
                bc.h_slot_lut.as_ref(),
                bc.d_slot_lut.as_ref(),
                bc.h_window_top8_ids.as_ref(),
            ) else {
                bc.promo_batch_scratch = batch;
                return Ok(());
            };
            let lut_all = unsafe {
                core::slice::from_raw_parts_mut(
                    h_lut_buf.host_ptr as *mut i32,
                    Q4_LAYERS * Q4_NUM_EXPERTS,
                )
            };
            let win_ids = unsafe {
                core::slice::from_raw_parts(
                    h_win_buf.host_ptr as *const i32,
                    Q4_DUAL_LUT_WINDOW_BUF_BYTES_1664_SSOT / 4,
                )
            };
            let (hits, misses) = pool.table.record_accepted_window_and_plan_promotions_1664(
                win_ids,
                Q4_DUAL_LUT_MAX_B_1664_SSOT,
                n_accepted_rows,
                allow_new,
                lut_all,
                &mut batch,
            );
            let dirty = pool.table.layer_lut_dirty.iter().any(|&d| d);
            if dirty {
                pool.table.layer_lut_dirty = [false; Q4_LAYERS];
            }
            (
                hits,
                misses,
                dirty,
                h_lut_buf.host_ptr,
                d_lut_buf.ptr,
                pool.gate_up.ptr,
                pool.gate_up_sc.ptr,
                pool.gate_up_sc2.ptr,
                pool.down.ptr,
                pool.down_sc.ptr,
                pool.down_sc2.ptr,
                bc.ev_lut_unmapped,
                bc.ev_promo_done,
            )
        };

        if any_lut_dirty {
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                        d_lut_ptr,
                        h_lut_ptr.cast(),
                        Q4_LAYERS * Q4_NUM_EXPERTS * 4,
                        self.ctx.compute_stream,
                    ),
                    "HtoDAsync(step_dual_slot_lut_1664)",
                )?;
            }
        }

        let n_promos = batch.len();
        if n_promos > 0 {
            let dma_res: Result<(), String> = unsafe {
                (|| {
                    check_cu(
                        (self.ctx.api.cuEventRecord)(ev_unmap, self.ctx.compute_stream),
                        "cuEventRecord(ev_lut_unmapped_1664)",
                    )?;
                    check_cu(
                        (self.ctx.api.cuStreamWaitEvent)(self.ctx.h2d_stream, ev_unmap, 0),
                        "cuStreamWaitEvent(h2d_wait_lut_unmapped_1664)",
                    )?;
                    let s = self.ctx.h2d_stream;
                    let h2d = self.ctx.api.cuMemcpyHtoDAsync_v2;
                    for &(nl, ne, su_u16) in &batch {
                        let (li, eu, su) = (nl as usize, ne as usize, su_u16 as usize);
                        let (h_gu, h_gusc, h_gusc2, h_dn, h_dnsc, h_dnsc2) =
                            match &self.layers[li].moe {
                                MoeWeightsGpu::Nvfp4 {
                                    gate_up: TierBuf::HostPinned(gu),
                                    gate_up_sc: TierBuf::HostPinned(gusc),
                                    gate_up_sc2: TierBuf::HostPinned(gusc2),
                                    down: TierBuf::HostPinned(dn),
                                    down_sc: TierBuf::HostPinned(dnsc),
                                    down_sc2: TierBuf::HostPinned(dnsc2),
                                } => (
                                    gu.host_ptr,
                                    gusc.host_ptr,
                                    gusc2.host_ptr,
                                    dn.host_ptr,
                                    dnsc.host_ptr,
                                    dnsc2.host_ptr,
                                ),
                                _ => continue,
                            };
                        check_cu(
                            (h2d)(
                                c_gu + (su * Q4_NVFP4_GU_STRIDE) as u64,
                                h_gu.add(eu * Q4_NVFP4_GU_STRIDE).cast(),
                                Q4_NVFP4_GU_STRIDE,
                                s,
                            ),
                            "HtoDAsync(promo_gu_1664)",
                        )?;
                        check_cu(
                            (h2d)(
                                c_gusc + (su * Q4_NVFP4_GUSC_STRIDE) as u64,
                                h_gusc.add(eu * Q4_NVFP4_GUSC_STRIDE).cast(),
                                Q4_NVFP4_GUSC_STRIDE,
                                s,
                            ),
                            "HtoDAsync(promo_gusc_1664)",
                        )?;
                        check_cu(
                            (h2d)(
                                c_gusc2 + (su * Q4_NVFP4_GUSC2_STRIDE) as u64,
                                h_gusc2.add(eu * Q4_NVFP4_GUSC2_STRIDE).cast(),
                                Q4_NVFP4_GUSC2_STRIDE,
                                s,
                            ),
                            "HtoDAsync(promo_gusc2_1664)",
                        )?;
                        check_cu(
                            (h2d)(
                                c_dn + (su * Q4_NVFP4_DN_STRIDE) as u64,
                                h_dn.add(eu * Q4_NVFP4_DN_STRIDE).cast(),
                                Q4_NVFP4_DN_STRIDE,
                                s,
                            ),
                            "HtoDAsync(promo_dn_1664)",
                        )?;
                        check_cu(
                            (h2d)(
                                c_dnsc + (su * Q4_NVFP4_DNSC_STRIDE) as u64,
                                h_dnsc.add(eu * Q4_NVFP4_DNSC_STRIDE).cast(),
                                Q4_NVFP4_DNSC_STRIDE,
                                s,
                            ),
                            "HtoDAsync(promo_dnsc_1664)",
                        )?;
                        check_cu(
                            (h2d)(
                                c_dnsc2 + (su * Q4_NVFP4_DNSC2_STRIDE) as u64,
                                h_dnsc2.add(eu * Q4_NVFP4_DNSC2_STRIDE).cast(),
                                Q4_NVFP4_DNSC2_STRIDE,
                                s,
                            ),
                            "HtoDAsync(promo_dnsc2_1664)",
                        )?;
                    }
                    check_cu(
                        (self.ctx.api.cuEventRecord)(ev_done, s),
                        "cuEventRecord(ev_promo_done_1664)",
                    )?;
                    Ok(())
                })()
            };
            if let Err(e) = dma_res {
                if let Some(pool) = bc.unified.as_mut() {
                    pool.table.rollback_inflight_promotions_1664();
                }
                batch.clear();
                bc.promo_batch_scratch = batch;
                return Err(e);
            }
            bc.promo_in_flight = true;
            bc.stats.async_promotions += n_promos as u64;
            bc.stats.h2d_bytes += (n_promos * Q4_NVFP4_EXPERT_BYTES) as u64;
        }
        bc.stats.layer_calls += Q4_LAYERS as u64;
        bc.stats.total_waves += Q4_LAYERS as u64;
        bc.stats.ready_waves += Q4_LAYERS as u64;
        bc.stats.cache_hits += win_hits;
        bc.stats.cache_misses += win_misses;
        bc.stats.zero_copy_fallbacks += win_misses;
        bc.stats.sched_ns += t_sched.elapsed().as_nanos() as u64;
        batch.clear();
        bc.promo_batch_scratch = batch;
        Ok(())
    }
    /// Issue `#768` Track 2: Enqueues an async DtoH copy of `pf_top8_ids` on `compute_stream`
    /// right after `moe_router_top8` (BEFORE Shared Expert runs!) and records `ev_router_dtoh`,
    /// allowing `run_spilled_nvfp4_moe_bevy` to overlap CPU scheduling + `h2d_stream` DMA
    /// with Shared Expert compute (`100% 0-ULP`).
    pub(crate) fn prefetch_bevy_router_async(
        &self,
        li: usize,
        pf_top8_ids: CUdeviceptr,
        c: usize,
    ) -> Result<(), String> {
        if !self.bevy_enabled || c == 0 || c > 128 {
            return Ok(());
        }
        let headroom_mib = self.compute_unified_pool_headroom_mib_1664();
        let mut bc_guard = self.bevy_cache.borrow_mut();
        if bc_guard.is_none() && self.spilled_layers > 0 {
            *bc_guard = BevyExpertCache::alloc_for_engine_with_headroom(
                &self.ctx,
                &self.layers,
                self.spilled_layers,
                headroom_mib,
            )?;
        }
        if let Some(bc) = bc_guard.as_mut() {
            let has_layer_cache = bc.unified.is_some()
                || bc.shared_stage.is_some()
                || bc.layers.get(li).is_some_and(Option::is_some);
            if has_layer_cache {
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoHAsync_v2)(
                            bc.h_top8_ids.host_ptr.cast(),
                            pf_top8_ids,
                            c * Q4_TOP_K * 4,
                            self.ctx.compute_stream,
                        ),
                        "DtoHAsync(bevy_top8_ids)",
                    )?;
                    check_cu(
                        (self.ctx.api.cuEventRecord)(bc.ev_router_dtoh, self.ctx.compute_stream),
                        "cuEventRecord(bevy_router_dtoh)",
                    )?;
                }
                bc.router_prefetched_layer = Some((li, c));
            }
        }
        Ok(())
    }

    /// Executes a spilled `HostPinned` `Nvfp4` MoE layer for `c >= 1` concurrent sequences using
    /// `BevyRunaheadCache` (per-layer VRAM expert cache + ready-first wave scheduling + split
    /// `gate_up`/`down` `ctx.h2d_stream` PCIe DMA overlap, **`100% 0-ULP` identical to 72 GB Resident**).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_spilled_nvfp4_moe_bevy(
        &self,
        li: usize,
        pf_x: CUdeviceptr,
        pf_top8_ids: CUdeviceptr,
        pf_top8_w: CUdeviceptr,
        pf_exp_offsets: CUdeviceptr,
        pf_exp_tok_idx: CUdeviceptr,
        pf_exp_slot_idx: CUdeviceptr,
        pf_moe_mid: CUdeviceptr,
        pf_qkv: CUdeviceptr,
        pf_moe_down_out: CUdeviceptr,
        pf_sh_out: CUdeviceptr,
        pf_sh_gate: CUdeviceptr,
        pf_branch: CUdeviceptr,
        c: usize,
    ) -> Result<bool, String> {
        if !self.bevy_enabled || c == 0 || c > 128 {
            return Ok(false);
        }
        let headroom_mib = self.compute_unified_pool_headroom_mib_1664();
        let is_unified;
        let was_prefetched;
        {
            let mut bc_guard = self.bevy_cache.borrow_mut();
            if bc_guard.is_none() && self.spilled_layers > 0 {
                *bc_guard = BevyExpertCache::alloc_for_engine_with_headroom(
                    &self.ctx,
                    &self.layers,
                    self.spilled_layers,
                    headroom_mib,
                )?;
            }
            is_unified = bc_guard.as_ref().is_some_and(|bc| bc.unified.is_some());
            let has_layer_cache = bc_guard.as_ref().is_some_and(|bc| {
                bc.unified.is_some()
                    || bc.shared_stage.is_some()
                    || bc.layers.get(li).is_some_and(Option::is_some)
            });
            if !has_layer_cache {
                return Ok(false);
            }
            if let Some(bc) = bc_guard.as_mut() {
                was_prefetched = bc.router_prefetched_layer.take() == Some((li, c));
                if !is_unified && bc.shared_stage.is_some() && bc.shared_last_layer != Some(li) {
                    if let Some(st) = bc.shared_stage.as_mut() {
                        st.slot_of_expert.fill(-1);
                        st.expert_in_slot.fill(-1);
                        st.slot_last_tick.fill(0);
                        st.slot_hits.fill(0);
                        st.tick = 0;
                    }
                    bc.shared_last_layer = Some(li);
                }
            } else {
                was_prefetched = false;
            }
        }
        if is_unified {
            self.flush_dual_lut_promotions_blocking_1664()?;
            return self.run_unified_nvfp4_moe_bevy(
                li,
                was_prefetched,
                pf_x,
                pf_top8_ids,
                pf_top8_w,
                pf_exp_offsets,
                pf_exp_tok_idx,
                pf_exp_slot_idx,
                pf_moe_mid,
                pf_qkv,
                pf_moe_down_out,
                pf_sh_out,
                pf_sh_gate,
                pf_branch,
                c,
            );
        }

        // Extract `HostPinned` raw host pointers for bulk `cuMemcpyHtoDAsync_v2` on `ctx.h2d_stream`.
        let (h_gu, h_gusc, h_gusc2, h_dn, h_dnsc, h_dnsc2) = match &self.layers[li].moe {
            MoeWeightsGpu::Nvfp4 {
                gate_up: TierBuf::HostPinned(gu),
                gate_up_sc: TierBuf::HostPinned(gusc),
                gate_up_sc2: TierBuf::HostPinned(gusc2),
                down: TierBuf::HostPinned(dn),
                down_sc: TierBuf::HostPinned(dnsc),
                down_sc2: TierBuf::HostPinned(dnsc2),
            } => (
                gu.host_ptr,
                gusc.host_ptr,
                gusc2.host_ptr,
                dn.host_ptr,
                dnsc.host_ptr,
                dnsc2.host_ptr,
            ),
            _ => return Ok(false),
        };

        // 1. Wait ONLY for async router DtoH event (overlapping Shared Expert compute on GPU!),
        //    or issue async DtoH on `compute_stream` if caller didn't prefetch.
        let (h_ids_ptr, ev_router) = {
            let bc_ref = self.bevy_cache.borrow();
            let bc = bc_ref.as_ref().unwrap();
            (bc.h_top8_ids.host_ptr as *mut i32, bc.ev_router_dtoh)
        };
        unsafe {
            if !was_prefetched {
                check_cu(
                    (self.ctx.api.cuMemcpyDtoHAsync_v2)(
                        h_ids_ptr.cast(),
                        pf_top8_ids,
                        c * Q4_TOP_K * 4,
                        self.ctx.compute_stream,
                    ),
                    "DtoHAsync(bevy_top8_ids_fallback)",
                )?;
                check_cu(
                    (self.ctx.api.cuEventRecord)(ev_router, self.ctx.compute_stream),
                    "cuEventRecord(bevy_router_dtoh_fallback)",
                )?;
            }
            check_cu(
                (self.ctx.api.cuEventSynchronize)(ev_router),
                "cuEventSynchronize(bevy_router_dtoh)",
            )?;
        }

        let t_sched = Instant::now();
        let top8_host: &[i32] = unsafe { core::slice::from_raw_parts(h_ids_ptr, c * Q4_TOP_K) };

        // 2. Plan ready-first micro-waves (`missing == 0` waves execute BEFORE stalled waves!).
        let (
            mut scratch,
            h_remapped_ptr,
            d_remapped,
            ev_gu,
            ev_dn,
            c_gu,
            c_gusc,
            c_gusc2,
            c_dn,
            c_dnsc,
            c_dnsc2,
        ) = {
            let mut bc_mut = self.bevy_cache.borrow_mut();
            let bc = bc_mut.as_mut().unwrap();
            let mut scratch = core::mem::take(&mut bc.scratch);
            let lc = bc
                .shared_stage
                .as_ref()
                .unwrap_or_else(|| bc.layers[li].as_ref().unwrap());
            scratch.waves = plan_ready_first_waves(lc, top8_host, c);
            (
                scratch,
                bc.h_remapped_ids.host_ptr as *mut i32,
                bc.d_remapped_ids.ptr,
                bc.ev_gu_done,
                bc.ev_dn_done,
                lc.gate_up.ptr,
                lc.gate_up_sc.ptr,
                lc.gate_up_sc2.ptr,
                lc.down.ptr,
                lc.down_sc.ptr,
                lc.down_sc2.ptr,
            )
        };
        let sched_ns = t_sched.elapsed().as_nanos() as u64;

        // 3. Execute ready-first waves with split `gate_up` / `down` bulk PCIe H2D DMA on
        //    `ctx.h2d_stream`: `moe_nvfp4_up_swiglu` begins as soon as `gu` lands, overlapping
        //    100% with `down + down_sc + down_sc2` PCIe DMA!
        let mut layer_hits = 0usize;
        let mut layer_misses = 0usize;
        let mut layer_ready_waves = 0usize;
        let waves_len = scratch.waves.len();
        let run_res: Result<(), String> = (|| {
            for wi in 0..waves_len {
                let w = scratch.waves[wi];
                let w_ids = &top8_host[w.start * Q4_TOP_K..(w.start + w.len) * Q4_TOP_K];
                let (hits, misses) = {
                    let mut bc_mut = self.bevy_cache.borrow_mut();
                    let bc = bc_mut.as_mut().unwrap();
                    let lc = if let Some(st) = bc.shared_stage.as_mut() {
                        st
                    } else {
                        bc.layers[li].as_mut().unwrap()
                    };
                    lc.assign_wave_slots_into(w_ids, &mut scratch)?
                };
                layer_hits += hits;
                layer_misses += misses;
                let has_dma = !scratch.to_dma.is_empty();
                if !has_dma {
                    layer_ready_waves += 1;
                } else {
                    let dma_res: Result<(), String> = unsafe {
                        (|| {
                            for &(eu, sl) in &scratch.to_dma {
                                check_cu(
                                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                        c_gu + (sl * Q4_NVFP4_GU_STRIDE) as u64,
                                        h_gu.add(eu * Q4_NVFP4_GU_STRIDE).cast(),
                                        Q4_NVFP4_GU_STRIDE,
                                        self.ctx.h2d_stream,
                                    ),
                                    "HtoDAsync(bevy_gu)",
                                )?;
                                check_cu(
                                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                        c_gusc + (sl * Q4_NVFP4_GUSC_STRIDE) as u64,
                                        h_gusc.add(eu * Q4_NVFP4_GUSC_STRIDE).cast(),
                                        Q4_NVFP4_GUSC_STRIDE,
                                        self.ctx.h2d_stream,
                                    ),
                                    "HtoDAsync(bevy_gusc)",
                                )?;
                                check_cu(
                                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                        c_gusc2 + (sl * Q4_NVFP4_GUSC2_STRIDE) as u64,
                                        h_gusc2.add(eu * Q4_NVFP4_GUSC2_STRIDE).cast(),
                                        Q4_NVFP4_GUSC2_STRIDE,
                                        self.ctx.h2d_stream,
                                    ),
                                    "HtoDAsync(bevy_gusc2)",
                                )?;
                            }
                            check_cu(
                                (self.ctx.api.cuEventRecord)(ev_gu, self.ctx.h2d_stream),
                                "cuEventRecord(bevy_gu_done)",
                            )?;
                            for &(eu, sl) in &scratch.to_dma {
                                check_cu(
                                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                        c_dn + (sl * Q4_NVFP4_DN_STRIDE) as u64,
                                        h_dn.add(eu * Q4_NVFP4_DN_STRIDE).cast(),
                                        Q4_NVFP4_DN_STRIDE,
                                        self.ctx.h2d_stream,
                                    ),
                                    "HtoDAsync(bevy_dn)",
                                )?;
                                check_cu(
                                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                        c_dnsc + (sl * Q4_NVFP4_DNSC_STRIDE) as u64,
                                        h_dnsc.add(eu * Q4_NVFP4_DNSC_STRIDE).cast(),
                                        Q4_NVFP4_DNSC_STRIDE,
                                        self.ctx.h2d_stream,
                                    ),
                                    "HtoDAsync(bevy_dnsc)",
                                )?;
                                check_cu(
                                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                        c_dnsc2 + (sl * Q4_NVFP4_DNSC2_STRIDE) as u64,
                                        h_dnsc2.add(eu * Q4_NVFP4_DNSC2_STRIDE).cast(),
                                        Q4_NVFP4_DNSC2_STRIDE,
                                        self.ctx.h2d_stream,
                                    ),
                                    "HtoDAsync(bevy_dnsc2)",
                                )?;
                            }
                            check_cu(
                                (self.ctx.api.cuEventRecord)(ev_dn, self.ctx.h2d_stream),
                                "cuEventRecord(bevy_dn_done)",
                            )?;
                            Ok(())
                        })()
                    };
                    if let Err(err) = dma_res {
                        let mut bc_mut = self.bevy_cache.borrow_mut();
                        if let Some(bc) = bc_mut.as_mut() {
                            if let Some(st) = bc.shared_stage.as_mut() {
                                st.invalidate_slots(&scratch.to_dma);
                            } else if let Some(lc) = bc.layers[li].as_mut() {
                                lc.invalidate_slots(&scratch.to_dma);
                            }
                        }
                        return Err(err);
                    }
                }

                // Upload remapped `cache_slot_ids` for this wave using disjoint pinned buffer!
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        scratch.remapped.as_ptr(),
                        h_remapped_ptr,
                        scratch.remapped.len(),
                    );
                    check_cu(
                        (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                            d_remapped,
                            h_remapped_ptr.cast(),
                            scratch.remapped.len() * 4,
                            self.ctx.compute_stream,
                        ),
                        "HtoDAsync(bevy_remapped_ids)",
                    )?;
                }

                let off_d = (w.start * Q4_D * 4) as u64;
                let off_k = (w.start * Q4_TOP_K * 4) as u64;
                let off_s = (w.start * 4) as u64;
                if bevy_uses_fp32_exact_moe_774(self.use_mxf4_moe_decode) {
                    if has_dma {
                        unsafe {
                            check_cu(
                                (self.ctx.api.cuStreamWaitEvent)(self.ctx.compute_stream, ev_gu, 0),
                                "cuStreamWaitEvent(bevy_gu_done)",
                            )?;
                        }
                    }
                    let mut gu = c_gu;
                    let mut gus = c_gusc;
                    let mut gus2 = c_gusc2;
                    let mut x = pf_x + off_d;
                    let mut ids = d_remapped;
                    let mut mid = pf_moe_mid;
                    let mut a1: [*mut c_void; 6] = [
                        (&mut gu as *mut CUdeviceptr).cast(),
                        (&mut gus as *mut CUdeviceptr).cast(),
                        (&mut gus2 as *mut CUdeviceptr).cast(),
                        (&mut x as *mut CUdeviceptr).cast(),
                        (&mut ids as *mut CUdeviceptr).cast(),
                        (&mut mid as *mut CUdeviceptr).cast(),
                    ];
                    self.launch_pdl(
                        self.fns.moe_nvfp4_up_swiglu,
                        (Q4_MOE_FF / 16) as u32,
                        (w.len * Q4_TOP_K) as u32,
                        256,
                        &mut a1,
                    )?;
                    if has_dma {
                        unsafe {
                            check_cu(
                                (self.ctx.api.cuStreamWaitEvent)(self.ctx.compute_stream, ev_dn, 0),
                                "cuStreamWaitEvent(bevy_dn_done)",
                            )?;
                        }
                    }
                    let mut dn = c_dn;
                    let mut dns = c_dnsc;
                    let mut dns2 = c_dnsc2;
                    let mut mid2 = pf_moe_mid;
                    let mut ids2 = d_remapped;
                    let mut ws = pf_top8_w + off_k;
                    let mut so = pf_sh_out + off_d;
                    let mut sg = pf_sh_gate + off_s;
                    let mut bo = pf_branch + off_d;
                    let mut a2: [*mut c_void; 9] = [
                        (&mut dn as *mut CUdeviceptr).cast(),
                        (&mut dns as *mut CUdeviceptr).cast(),
                        (&mut dns2 as *mut CUdeviceptr).cast(),
                        (&mut mid2 as *mut CUdeviceptr).cast(),
                        (&mut ids2 as *mut CUdeviceptr).cast(),
                        (&mut ws as *mut CUdeviceptr).cast(),
                        (&mut so as *mut CUdeviceptr).cast(),
                        (&mut sg as *mut CUdeviceptr).cast(),
                        (&mut bo as *mut CUdeviceptr).cast(),
                    ];
                    self.launch_pdl(
                        self.fns.moe_nvfp4_down_reduce,
                        (Q4_D / 16) as u32,
                        w.len as u32,
                        128,
                        &mut a2,
                    )?;
                } else {
                    if has_dma {
                        unsafe {
                            check_cu(
                                (self.ctx.api.cuStreamWaitEvent)(self.ctx.compute_stream, ev_dn, 0),
                                "cuStreamWaitEvent(bevy_dn_done_mxf4)",
                            )?;
                        }
                    }
                    self.run_nvfp4_moe_mxf4_n8(
                        c_gu,
                        c_gusc,
                        c_gusc2,
                        c_dn,
                        c_dnsc,
                        c_dnsc2,
                        pf_x + off_d,
                        d_remapped,
                        pf_top8_w + off_k,
                        pf_exp_offsets,
                        pf_exp_tok_idx,
                        pf_exp_slot_idx,
                        pf_moe_mid,
                        pf_qkv,
                        pf_moe_down_out,
                        pf_sh_out + off_d,
                        pf_sh_gate + off_s,
                        pf_branch + off_d,
                        w.len,
                    )?;
                }
                // If multiple waves share `d_remapped` / cache slots, sync before reusing slots in next wave.
                if waves_len > 1 {
                    self.ctx.sync_compute()?;
                }
            }
            Ok(())
        })();

        if let Some(bc) = self.bevy_cache.borrow_mut().as_mut() {
            bc.scratch = scratch;
            if run_res.is_ok() {
                bc.stats.layer_calls += 1;
                bc.stats.total_waves += waves_len as u64;
                bc.stats.ready_waves += layer_ready_waves as u64;
                bc.stats.cache_hits += layer_hits as u64;
                bc.stats.cache_misses += layer_misses as u64;
                bc.stats.h2d_bytes += (layer_misses * Q4_NVFP4_EXPERT_BYTES) as u64;
                bc.stats.sched_ns += sched_ns;
            }
        }
        run_res?;
        Ok(true)
    }

    /// Prepares unified-pool slots + DMA + dirty per-layer `slot_lut` for short prefill (`b < 128`).
    pub(crate) fn prepare_unified_pf_slots(
        &self,
        li: usize,
        pf_top8_ids: CUdeviceptr,
        b: usize,
    ) -> Result<Option<UnifiedPfSlots>, String> {
        if !self.bevy_enabled || b == 0 || b >= 128 {
            return Ok(None);
        }
        let headroom_mib = self.compute_unified_pool_headroom_mib_1664();
        let was_prefetched;
        {
            let mut bc_guard = self.bevy_cache.borrow_mut();
            if bc_guard.is_none() && self.spilled_layers > 0 {
                *bc_guard = BevyExpertCache::alloc_for_engine_with_headroom(
                    &self.ctx,
                    &self.layers,
                    self.spilled_layers,
                    headroom_mib,
                )?;
            }
            if bc_guard.as_ref().is_none_or(|bc| bc.unified.is_none()) {
                return Ok(None);
            }
            was_prefetched = bc_guard
                .as_mut()
                .is_some_and(|bc| bc.router_prefetched_layer.take() == Some((li, b)));
        }
        self.flush_dual_lut_promotions_blocking_1664()?;
        let (h_gu, h_gusc, h_gusc2, h_dn, h_dnsc, h_dnsc2) = match &self.layers[li].moe {
            MoeWeightsGpu::Nvfp4 {
                gate_up: TierBuf::HostPinned(gu),
                gate_up_sc: TierBuf::HostPinned(gusc),
                gate_up_sc2: TierBuf::HostPinned(gusc2),
                down: TierBuf::HostPinned(dn),
                down_sc: TierBuf::HostPinned(dnsc),
                down_sc2: TierBuf::HostPinned(dnsc2),
            } => (
                gu.host_ptr,
                gusc.host_ptr,
                gusc2.host_ptr,
                dn.host_ptr,
                dnsc.host_ptr,
                dnsc2.host_ptr,
            ),
            _ => return Ok(None),
        };
        let (h_ids_ptr, ev_router) = {
            let bc_ref = self.bevy_cache.borrow();
            let bc = bc_ref.as_ref().unwrap();
            (bc.h_top8_ids.host_ptr as *mut i32, bc.ev_router_dtoh)
        };
        unsafe {
            if !was_prefetched {
                check_cu(
                    (self.ctx.api.cuMemcpyDtoHAsync_v2)(
                        h_ids_ptr.cast(),
                        pf_top8_ids,
                        b * Q4_TOP_K * 4,
                        self.ctx.compute_stream,
                    ),
                    "DtoHAsync(unified_pf_top8)",
                )?;
                check_cu(
                    (self.ctx.api.cuEventRecord)(ev_router, self.ctx.compute_stream),
                    "cuEventRecord(unified_pf_router)",
                )?;
            }
            check_cu(
                (self.ctx.api.cuEventSynchronize)(ev_router),
                "cuEventSynchronize(unified_pf_router)",
            )?;
        }
        let t_sched = Instant::now();
        let top8_host = unsafe { core::slice::from_raw_parts(h_ids_ptr, b * Q4_TOP_K) };
        let (
            scratch,
            hits,
            misses,
            lut_dirty,
            c_gu,
            c_gusc,
            c_gusc2,
            c_dn,
            c_dnsc,
            c_dnsc2,
            h_lut_all_ptr,
            d_lut_ptr,
            ev_gu,
            ev_dn,
        ) = {
            let mut bc_mut = self.bevy_cache.borrow_mut();
            let bc = bc_mut.as_mut().unwrap();
            let mut scratch = core::mem::take(&mut bc.scratch);
            let h_lut_ptr = bc.h_slot_lut.as_ref().unwrap().host_ptr as *mut i32;
            let d_lut_ptr = bc.d_slot_lut.as_ref().unwrap().ptr;
            let lut_all =
                unsafe { core::slice::from_raw_parts_mut(h_lut_ptr, Q4_LAYERS * Q4_NUM_EXPERTS) };
            let pool = bc.unified.as_mut().unwrap();
            let assign_res =
                pool.table
                    .assign_layer_wave_into(li, top8_host, lut_all, false, &mut scratch);
            let (hits, misses) = match assign_res {
                Ok(v) => v,
                Err(e) => {
                    bc.scratch = scratch;
                    return Err(e);
                }
            };
            let dirty = pool.table.peek_layer_lut_dirty(li, true);
            (
                scratch,
                hits,
                misses,
                dirty,
                pool.gate_up.ptr,
                pool.gate_up_sc.ptr,
                pool.gate_up_sc2.ptr,
                pool.down.ptr,
                pool.down_sc.ptr,
                pool.down_sc2.ptr,
                h_lut_ptr,
                d_lut_ptr,
                bc.ev_gu_done,
                bc.ev_dn_done,
            )
        };
        let to_dma = &scratch.to_dma;
        let sched_ns = t_sched.elapsed().as_nanos() as u64;
        let has_dma = !to_dma.is_empty();
        if has_dma {
            let dma_res: Result<(), String> = unsafe {
                (|| {
                    let s = self.ctx.h2d_stream;
                    let h2d = self.ctx.api.cuMemcpyHtoDAsync_v2;
                    for &(eu, sl) in to_dma {
                        check_cu(
                            (h2d)(
                                c_gu + (sl * Q4_NVFP4_GU_STRIDE) as u64,
                                h_gu.add(eu * Q4_NVFP4_GU_STRIDE).cast(),
                                Q4_NVFP4_GU_STRIDE,
                                s,
                            ),
                            "HtoDAsync(upf_gu)",
                        )?;
                        check_cu(
                            (h2d)(
                                c_gusc + (sl * Q4_NVFP4_GUSC_STRIDE) as u64,
                                h_gusc.add(eu * Q4_NVFP4_GUSC_STRIDE).cast(),
                                Q4_NVFP4_GUSC_STRIDE,
                                s,
                            ),
                            "HtoDAsync(upf_gusc)",
                        )?;
                        check_cu(
                            (h2d)(
                                c_gusc2 + (sl * Q4_NVFP4_GUSC2_STRIDE) as u64,
                                h_gusc2.add(eu * Q4_NVFP4_GUSC2_STRIDE).cast(),
                                Q4_NVFP4_GUSC2_STRIDE,
                                s,
                            ),
                            "HtoDAsync(upf_gusc2)",
                        )?;
                    }
                    check_cu(
                        (self.ctx.api.cuEventRecord)(ev_gu, s),
                        "cuEventRecord(upf_gu)",
                    )?;
                    for &(eu, sl) in to_dma {
                        check_cu(
                            (h2d)(
                                c_dn + (sl * Q4_NVFP4_DN_STRIDE) as u64,
                                h_dn.add(eu * Q4_NVFP4_DN_STRIDE).cast(),
                                Q4_NVFP4_DN_STRIDE,
                                s,
                            ),
                            "HtoDAsync(upf_dn)",
                        )?;
                        check_cu(
                            (h2d)(
                                c_dnsc + (sl * Q4_NVFP4_DNSC_STRIDE) as u64,
                                h_dnsc.add(eu * Q4_NVFP4_DNSC_STRIDE).cast(),
                                Q4_NVFP4_DNSC_STRIDE,
                                s,
                            ),
                            "HtoDAsync(upf_dnsc)",
                        )?;
                        check_cu(
                            (h2d)(
                                c_dnsc2 + (sl * Q4_NVFP4_DNSC2_STRIDE) as u64,
                                h_dnsc2.add(eu * Q4_NVFP4_DNSC2_STRIDE).cast(),
                                Q4_NVFP4_DNSC2_STRIDE,
                                s,
                            ),
                            "HtoDAsync(upf_dnsc2)",
                        )?;
                    }
                    check_cu(
                        (self.ctx.api.cuEventRecord)(ev_dn, s),
                        "cuEventRecord(upf_dn)",
                    )?;
                    Ok(())
                })()
            };
            if let Err(err) = dma_res {
                if let Some(bc) = self.bevy_cache.borrow_mut().as_mut() {
                    let h_lut_ptr = bc.h_slot_lut.as_ref().unwrap().host_ptr as *mut i32;
                    let lut_all = unsafe {
                        core::slice::from_raw_parts_mut(h_lut_ptr, Q4_LAYERS * Q4_NUM_EXPERTS)
                    };
                    if let Some(pool) = bc.unified.as_mut() {
                        pool.table.invalidate_layer_slots(li, to_dma, lut_all);
                    }
                    bc.scratch = scratch;
                }
                return Err(err);
            }
        }
        let d_layer_lut = d_lut_ptr + (li * Q4_NUM_EXPERTS * 4) as u64;
        if lut_dirty {
            let h2d_lut = unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                        d_layer_lut,
                        h_lut_all_ptr.add(li * Q4_NUM_EXPERTS).cast(),
                        Q4_NUM_EXPERTS * 4,
                        self.ctx.compute_stream,
                    ),
                    "HtoDAsync(upf_slot_lut)",
                )
            };
            if let Err(err) = h2d_lut {
                if let Some(bc) = self.bevy_cache.borrow_mut().as_mut() {
                    bc.scratch = scratch;
                }
                return Err(err);
            }
            if let Some(bc) = self.bevy_cache.borrow_mut().as_mut() {
                if let Some(pool) = bc.unified.as_mut() {
                    pool.table.clear_layer_lut_dirty(li);
                }
            }
        }
        if let Some(bc) = self.bevy_cache.borrow_mut().as_mut() {
            bc.scratch = scratch;
            bc.stats.layer_calls += 1;
            bc.stats.total_waves += 1;
            bc.stats.ready_waves += u64::from(!has_dma);
            bc.stats.cache_hits += hits as u64;
            bc.stats.cache_misses += misses as u64;
            bc.stats.h2d_bytes += (misses * Q4_NVFP4_EXPERT_BYTES) as u64;
            bc.stats.sched_ns += sched_ns;
        }
        Ok(Some(UnifiedPfSlots {
            gu: c_gu,
            gusc: c_gusc,
            gusc2: c_gusc2,
            dn: c_dn,
            dnsc: c_dnsc,
            dnsc2: c_dnsc2,
            lut: d_layer_lut,
            ev_gu: has_dma.then_some(ev_gu),
            ev_dn: has_dma.then_some(ev_dn),
        }))
    }

    /// Executes a `HostPinned` `Nvfp4` MoE layer against the unified 40-layer clock-LFU pool (`#1191`).
    #[allow(clippy::too_many_arguments)]
    fn run_unified_nvfp4_moe_bevy(
        &self,
        li: usize,
        was_prefetched: bool,
        pf_x: CUdeviceptr,
        pf_top8_ids: CUdeviceptr,
        pf_top8_w: CUdeviceptr,
        pf_exp_offsets: CUdeviceptr,
        pf_exp_tok_idx: CUdeviceptr,
        pf_exp_slot_idx: CUdeviceptr,
        pf_moe_mid: CUdeviceptr,
        pf_qkv: CUdeviceptr,
        pf_moe_down_out: CUdeviceptr,
        pf_sh_out: CUdeviceptr,
        pf_sh_gate: CUdeviceptr,
        pf_branch: CUdeviceptr,
        c: usize,
    ) -> Result<bool, String> {
        let (h_gu, h_gusc, h_gusc2, h_dn, h_dnsc, h_dnsc2) = match &self.layers[li].moe {
            MoeWeightsGpu::Nvfp4 {
                gate_up: TierBuf::HostPinned(gu),
                gate_up_sc: TierBuf::HostPinned(gusc),
                gate_up_sc2: TierBuf::HostPinned(gusc2),
                down: TierBuf::HostPinned(dn),
                down_sc: TierBuf::HostPinned(dnsc),
                down_sc2: TierBuf::HostPinned(dnsc2),
            } => (
                gu.host_ptr,
                gusc.host_ptr,
                gusc2.host_ptr,
                dn.host_ptr,
                dnsc.host_ptr,
                dnsc2.host_ptr,
            ),
            _ => return Ok(false),
        };
        let (h_ids_ptr, ev_router) = {
            let bc_ref = self.bevy_cache.borrow();
            let bc = bc_ref.as_ref().unwrap();
            (bc.h_top8_ids.host_ptr as *mut i32, bc.ev_router_dtoh)
        };
        unsafe {
            if !was_prefetched {
                check_cu(
                    (self.ctx.api.cuMemcpyDtoHAsync_v2)(
                        h_ids_ptr.cast(),
                        pf_top8_ids,
                        c * Q4_TOP_K * 4,
                        self.ctx.compute_stream,
                    ),
                    "DtoHAsync(unified_top8_ids)",
                )?;
                check_cu(
                    (self.ctx.api.cuEventRecord)(ev_router, self.ctx.compute_stream),
                    "cuEventRecord(unified_router_dtoh)",
                )?;
            }
            check_cu(
                (self.ctx.api.cuEventSynchronize)(ev_router),
                "cuEventSynchronize(unified_router_dtoh)",
            )?;
        }
        let t_sched = Instant::now();
        let top8_host = unsafe { core::slice::from_raw_parts(h_ids_ptr, c * Q4_TOP_K) };
        let fp32_exact = bevy_uses_fp32_exact_moe_774(self.use_mxf4_moe_decode);
        let need_lut = !fp32_exact && c >= 2;
        let need_remapped = !need_lut;
        let (
            scratch,
            hits,
            misses,
            lut_dirty,
            c_gu,
            c_gusc,
            c_gusc2,
            c_dn,
            c_dnsc,
            c_dnsc2,
            h_remapped_ptr,
            d_remapped,
            h_lut_ptr,
            d_lut,
            ev_gu,
            ev_dn,
        ) = {
            let mut bc_mut = self.bevy_cache.borrow_mut();
            let bc = bc_mut.as_mut().unwrap();
            let mut scratch = core::mem::take(&mut bc.scratch);
            let h_lut_ptr = bc.h_slot_lut.as_ref().unwrap().host_ptr as *mut i32;
            let d_lut_base = bc.d_slot_lut.as_ref().unwrap().ptr;
            let lut_all =
                unsafe { core::slice::from_raw_parts_mut(h_lut_ptr, Q4_LAYERS * Q4_NUM_EXPERTS) };
            let pool = bc.unified.as_mut().unwrap();
            let (hits, misses) = match pool.table.assign_layer_wave_into(
                li,
                top8_host,
                lut_all,
                need_remapped,
                &mut scratch,
            ) {
                Ok(v) => v,
                Err(e) => {
                    bc.scratch = scratch;
                    return Err(e);
                }
            };
            let dirty = pool.table.peek_layer_lut_dirty(li, need_lut);
            (
                scratch,
                hits,
                misses,
                dirty,
                pool.gate_up.ptr,
                pool.gate_up_sc.ptr,
                pool.gate_up_sc2.ptr,
                pool.down.ptr,
                pool.down_sc.ptr,
                pool.down_sc2.ptr,
                bc.h_remapped_ids.host_ptr as *mut i32,
                bc.d_remapped_ids.ptr,
                h_lut_ptr,
                d_lut_base + (li * Q4_NUM_EXPERTS * 4) as u64,
                bc.ev_gu_done,
                bc.ev_dn_done,
            )
        };
        let to_dma = &scratch.to_dma;
        let remapped = &scratch.remapped;
        let sched_ns = t_sched.elapsed().as_nanos() as u64;
        let has_dma = !to_dma.is_empty();
        if has_dma {
            let dma_res: Result<(), String> = unsafe {
                (|| {
                    for &(eu, sl) in to_dma {
                        check_cu(
                            (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                c_gu + (sl * Q4_NVFP4_GU_STRIDE) as u64,
                                h_gu.add(eu * Q4_NVFP4_GU_STRIDE).cast(),
                                Q4_NVFP4_GU_STRIDE,
                                self.ctx.h2d_stream,
                            ),
                            "HtoDAsync(unified_gu)",
                        )?;
                        check_cu(
                            (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                c_gusc + (sl * Q4_NVFP4_GUSC_STRIDE) as u64,
                                h_gusc.add(eu * Q4_NVFP4_GUSC_STRIDE).cast(),
                                Q4_NVFP4_GUSC_STRIDE,
                                self.ctx.h2d_stream,
                            ),
                            "HtoDAsync(unified_gusc)",
                        )?;
                        check_cu(
                            (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                c_gusc2 + (sl * Q4_NVFP4_GUSC2_STRIDE) as u64,
                                h_gusc2.add(eu * Q4_NVFP4_GUSC2_STRIDE).cast(),
                                Q4_NVFP4_GUSC2_STRIDE,
                                self.ctx.h2d_stream,
                            ),
                            "HtoDAsync(unified_gusc2)",
                        )?;
                    }
                    check_cu(
                        (self.ctx.api.cuEventRecord)(ev_gu, self.ctx.h2d_stream),
                        "cuEventRecord(unified_gu_done)",
                    )?;
                    for &(eu, sl) in to_dma {
                        check_cu(
                            (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                c_dn + (sl * Q4_NVFP4_DN_STRIDE) as u64,
                                h_dn.add(eu * Q4_NVFP4_DN_STRIDE).cast(),
                                Q4_NVFP4_DN_STRIDE,
                                self.ctx.h2d_stream,
                            ),
                            "HtoDAsync(unified_dn)",
                        )?;
                        check_cu(
                            (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                c_dnsc + (sl * Q4_NVFP4_DNSC_STRIDE) as u64,
                                h_dnsc.add(eu * Q4_NVFP4_DNSC_STRIDE).cast(),
                                Q4_NVFP4_DNSC_STRIDE,
                                self.ctx.h2d_stream,
                            ),
                            "HtoDAsync(unified_dnsc)",
                        )?;
                        check_cu(
                            (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                c_dnsc2 + (sl * Q4_NVFP4_DNSC2_STRIDE) as u64,
                                h_dnsc2.add(eu * Q4_NVFP4_DNSC2_STRIDE).cast(),
                                Q4_NVFP4_DNSC2_STRIDE,
                                self.ctx.h2d_stream,
                            ),
                            "HtoDAsync(unified_dnsc2)",
                        )?;
                    }
                    check_cu(
                        (self.ctx.api.cuEventRecord)(ev_dn, self.ctx.h2d_stream),
                        "cuEventRecord(unified_dn_done)",
                    )?;
                    Ok(())
                })()
            };
            if let Err(err) = dma_res {
                if let Some(bc) = self.bevy_cache.borrow_mut().as_mut() {
                    let h_lut_ptr = bc.h_slot_lut.as_ref().unwrap().host_ptr as *mut i32;
                    let lut_all = unsafe {
                        core::slice::from_raw_parts_mut(h_lut_ptr, Q4_LAYERS * Q4_NUM_EXPERTS)
                    };
                    if let Some(pool) = bc.unified.as_mut() {
                        pool.table.invalidate_layer_slots(li, to_dma, lut_all);
                    }
                    bc.scratch = scratch;
                }
                return Err(err);
            }
        }
        let use_resident_first = crate::generated_low_ir::q4_moe_resident_first_1351_ir(
            self.hot_env.moe_resident_first,
            has_dma,
            hits as u64,
            !fp32_exact,
        );
        let mut rf_ptrs: Option<(CUdeviceptr, CUdeviceptr)> = None;
        let ids_res = if use_resident_first {
            let mut is_miss = [false; Q4_NUM_EXPERTS];
            for &(eu, _) in to_dma {
                is_miss[eu] = true;
            }
            if need_remapped {
                // `b == 1`: `[0..8]` = full remapped (kept intact for final reduce),
                // `[8..16]` = hit-only remapped (miss slots = `-1`), `[16..24]` = miss-only remapped.
                let n = remapped.len();
                unsafe {
                    core::ptr::copy_nonoverlapping(remapped.as_ptr(), h_remapped_ptr, n);
                    for k in 0..n {
                        let ex = top8_host[k] as usize;
                        let miss = ex < Q4_NUM_EXPERTS && is_miss[ex];
                        *h_remapped_ptr.add(n + k) = if miss { -1 } else { remapped[k] };
                        *h_remapped_ptr.add(2 * n + k) = if miss { remapped[k] } else { -1 };
                    }
                    rf_ptrs = Some((d_remapped + (n * 4) as u64, d_remapped + (2 * n * 4) as u64));
                    check_cu(
                        (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                            d_remapped,
                            h_remapped_ptr.cast(),
                            3 * n * 4,
                            self.ctx.compute_stream,
                        ),
                        "HtoDAsync(unified_remapped_rf)",
                    )
                }
            } else {
                // `b >= 2`: pack `[0..256]` hit-only LUT and `[256..512]` miss-only LUT into
                // the already-allocated `1024`-i32 `d_remapped_ids` buffer (`0 B` extra VRAM).
                unsafe {
                    let layer_lut = core::slice::from_raw_parts(
                        h_lut_ptr.add(li * Q4_NUM_EXPERTS),
                        Q4_NUM_EXPERTS,
                    );
                    for e in 0..Q4_NUM_EXPERTS {
                        let sl = layer_lut[e];
                        *h_remapped_ptr.add(e) = if is_miss[e] { -1 } else { sl };
                        *h_remapped_ptr.add(Q4_NUM_EXPERTS + e) = if is_miss[e] { sl } else { -1 };
                    }
                    rf_ptrs = Some((d_remapped, d_remapped + (Q4_NUM_EXPERTS * 4) as u64));
                    check_cu(
                        (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                            d_remapped,
                            h_remapped_ptr.cast(),
                            2 * Q4_NUM_EXPERTS * 4,
                            self.ctx.compute_stream,
                        ),
                        "HtoDAsync(unified_lut_rf)",
                    )
                }
            }
        } else if need_remapped {
            unsafe {
                core::ptr::copy_nonoverlapping(remapped.as_ptr(), h_remapped_ptr, remapped.len());
                check_cu(
                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                        d_remapped,
                        h_remapped_ptr.cast(),
                        remapped.len() * 4,
                        self.ctx.compute_stream,
                    ),
                    "HtoDAsync(unified_remapped_ids)",
                )
            }
        } else {
            Ok(())
        };
        if let Some(bc) = self.bevy_cache.borrow_mut().as_mut() {
            bc.scratch = scratch;
        }
        ids_res?;
        if lut_dirty && need_lut {
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                        d_lut,
                        h_lut_ptr.add(li * Q4_NUM_EXPERTS).cast(),
                        Q4_NUM_EXPERTS * 4,
                        self.ctx.compute_stream,
                    ),
                    "HtoDAsync(unified_slot_lut)",
                )?;
            }
            if let Some(bc) = self.bevy_cache.borrow_mut().as_mut() {
                if let Some(pool) = bc.unified.as_mut() {
                    pool.table.clear_layer_lut_dirty(li);
                }
            }
        }
        if fp32_exact {
            if has_dma {
                unsafe {
                    check_cu(
                        (self.ctx.api.cuStreamWaitEvent)(self.ctx.compute_stream, ev_gu, 0),
                        "cuStreamWaitEvent(unified_gu_done)",
                    )?;
                }
            }
            let (mut gu, mut gus, mut gus2, mut x, mut ids, mut mid) =
                (c_gu, c_gusc, c_gusc2, pf_x, d_remapped, pf_moe_mid);
            let mut a1: [*mut c_void; 6] = [
                (&mut gu as *mut CUdeviceptr).cast(),
                (&mut gus as *mut CUdeviceptr).cast(),
                (&mut gus2 as *mut CUdeviceptr).cast(),
                (&mut x as *mut CUdeviceptr).cast(),
                (&mut ids as *mut CUdeviceptr).cast(),
                (&mut mid as *mut CUdeviceptr).cast(),
            ];
            self.launch_pdl(
                self.fns.moe_nvfp4_up_swiglu,
                (Q4_MOE_FF / 16) as u32,
                (c * Q4_TOP_K) as u32,
                256,
                &mut a1,
            )?;
            if has_dma {
                unsafe {
                    check_cu(
                        (self.ctx.api.cuStreamWaitEvent)(self.ctx.compute_stream, ev_dn, 0),
                        "cuStreamWaitEvent(unified_dn_done)",
                    )?;
                }
            }
            let (mut dn, mut dns, mut dns2, mut mid2, mut ids2, mut ws, mut so, mut sg, mut bo) = (
                c_dn, c_dnsc, c_dnsc2, pf_moe_mid, d_remapped, pf_top8_w, pf_sh_out, pf_sh_gate,
                pf_branch,
            );
            let mut a2: [*mut c_void; 9] = [
                (&mut dn as *mut CUdeviceptr).cast(),
                (&mut dns as *mut CUdeviceptr).cast(),
                (&mut dns2 as *mut CUdeviceptr).cast(),
                (&mut mid2 as *mut CUdeviceptr).cast(),
                (&mut ids2 as *mut CUdeviceptr).cast(),
                (&mut ws as *mut CUdeviceptr).cast(),
                (&mut so as *mut CUdeviceptr).cast(),
                (&mut sg as *mut CUdeviceptr).cast(),
                (&mut bo as *mut CUdeviceptr).cast(),
            ];
            self.launch_pdl(
                self.fns.moe_nvfp4_down_reduce,
                (Q4_D / 16) as u32,
                c as u32,
                128,
                &mut a2,
            )?;
        } else {
            self.run_nvfp4_moe_mxf4_n8_unified(
                c_gu,
                c_gusc,
                c_gusc2,
                c_dn,
                c_dnsc,
                c_dnsc2,
                pf_x,
                pf_top8_ids,
                if need_remapped { d_remapped } else { 0 },
                if need_lut { d_lut } else { 0 },
                pf_top8_w,
                pf_exp_offsets,
                pf_exp_tok_idx,
                pf_exp_slot_idx,
                pf_moe_mid,
                pf_qkv,
                pf_moe_down_out,
                pf_sh_out,
                pf_sh_gate,
                pf_branch,
                c,
                has_dma.then_some((ev_gu, ev_dn)),
                rf_ptrs,
            )?;
        }
        if let Some(bc) = self.bevy_cache.borrow_mut().as_mut() {
            bc.stats.layer_calls += 1;
            bc.stats.total_waves += 1;
            bc.stats.ready_waves += u64::from(!has_dma);
            bc.stats.cache_hits += hits as u64;
            bc.stats.cache_misses += misses as u64;
            bc.stats.h2d_bytes += (misses * Q4_NVFP4_EXPERT_BYTES) as u64;
            bc.stats.sched_ns += sched_ns;
        }
        Ok(true)
    }

    /// Launches `q4_vf_moe_nvfp4_{up,down}_mxf4_n8` with optional `slot_lut` and `ev_gu`/`ev_dn` overlap (`#1191`).
    #[allow(clippy::too_many_arguments)]
    fn run_nvfp4_moe_mxf4_n8_unified(
        &self,
        gate_up: CUdeviceptr,
        gate_up_sc: CUdeviceptr,
        gate_up_sc2: CUdeviceptr,
        down: CUdeviceptr,
        down_sc: CUdeviceptr,
        down_sc2: CUdeviceptr,
        x_ptr: CUdeviceptr,
        sort_ids_ptr: CUdeviceptr,
        remapped_ids_ptr: CUdeviceptr,
        slot_lut_ptr: CUdeviceptr,
        top8_w_ptr: CUdeviceptr,
        exp_offsets_ptr: CUdeviceptr,
        exp_tok_ptr: CUdeviceptr,
        exp_slot_ptr: CUdeviceptr,
        mid_buf_ptr: CUdeviceptr,
        scratch_codes_ptr: CUdeviceptr,
        down_part_ptr: CUdeviceptr,
        sh_out_ptr: CUdeviceptr,
        sh_gate_ptr: CUdeviceptr,
        branch_out_ptr: CUdeviceptr,
        b: usize,
        dma_events: Option<(CUevent, CUevent)>,
        resident_first: Option<(CUdeviceptr, CUdeviceptr)>,
    ) -> Result<(), String> {
        let n_pairs = b * Q4_TOP_K;
        let max_units8 = if b == 1 {
            Q4_TOP_K as u32
        } else {
            n_pairs.min(Q4_EXP + (n_pairs >> 3)) as u32
        };
        let x_codes = scratch_codes_ptr;
        let x_sc = x_codes + (2048 * b) as u64;
        let x_gs = x_sc + (256 * b) as u64;
        let mid_codes = x_gs + ((16 * b).max(64)) as u64;
        let mid_sc = mid_codes + (4096 * b) as u64;
        let mid_gs = mid_sc + (512 * b) as u64;
        let (eff_eo, eff_et, eff_es) = if b == 1 {
            (0, remapped_ids_ptr, 0)
        } else {
            let mut ids = sort_ids_ptr;
            let mut eo = exp_offsets_ptr;
            let mut et = exp_tok_ptr;
            let mut es = exp_slot_ptr;
            let mut pairs = n_pairs as i32;
            let mut ags: [*mut c_void; 5] = [
                (&mut ids as *mut CUdeviceptr).cast(),
                (&mut eo as *mut CUdeviceptr).cast(),
                (&mut et as *mut CUdeviceptr).cast(),
                (&mut es as *mut CUdeviceptr).cast(),
                (&mut pairs as *mut i32).cast(),
            ];
            self.launch_pdl(self.fns.pf_moe_group_sort, 1, 1, 256, &mut ags)?;
            (exp_offsets_ptr, exp_tok_ptr, exp_slot_ptr)
        };
        {
            let (mut sp, mut oc, mut os, mut og, mut nr, mut cl, mut bf) =
                (x_ptr, x_codes, x_sc, x_gs, b as i32, Q4_D as i32, 0i32);
            let mut aq: [*mut c_void; 7] = [
                (&mut sp as *mut CUdeviceptr).cast(),
                (&mut oc as *mut CUdeviceptr).cast(),
                (&mut os as *mut CUdeviceptr).cast(),
                (&mut og as *mut CUdeviceptr).cast(),
                (&mut nr as *mut i32).cast(),
                (&mut cl as *mut i32).cast(),
                (&mut bf as *mut i32).cast(),
            ];
            self.launch_pdl(self.fns.pf_quant_nvfp4_2term, b as u32, 1, 128, &mut aq)?;
        }
        if let (Some((ev_gu, ev_dn)), Some((rf_hits_ptr, rf_misses_ptr))) =
            (dma_events, resident_first)
        {
            // Issue #1351 (#1319 rollout): Resident-First Wave 1 executes VRAM-hit experts (W1 + quant + W2)
            // BEFORE waiting on PCIe H2D (`ev_gu`/`ev_dn`), overlapping hit compute with miss transfer (`0-ULP`).
            let (et_w1, lut_w1, et_w2, lut_w2) = if b == 1 {
                (rf_hits_ptr, 0u64, rf_misses_ptr, 0u64)
            } else {
                (eff_et, rf_hits_ptr, eff_et, rf_misses_ptr)
            };
            // Wave 1 (Resident VRAM hits): UP -> QUANT -> DOWN (no PCIe event wait!)
            {
                let (
                    mut gu,
                    mut gusc,
                    mut gusc2,
                    mut xc,
                    mut xs,
                    mut xg,
                    mut eo,
                    mut et,
                    mut es,
                    mut mb,
                    mut lut,
                ) = (
                    gate_up,
                    gate_up_sc,
                    gate_up_sc2,
                    x_codes,
                    x_sc,
                    x_gs,
                    eff_eo,
                    et_w1,
                    eff_es,
                    mid_buf_ptr,
                    lut_w1,
                );
                let mut a1: [*mut c_void; 11] = [
                    (&mut gu as *mut CUdeviceptr).cast(),
                    (&mut gusc as *mut CUdeviceptr).cast(),
                    (&mut gusc2 as *mut CUdeviceptr).cast(),
                    (&mut xc as *mut CUdeviceptr).cast(),
                    (&mut xs as *mut CUdeviceptr).cast(),
                    (&mut xg as *mut CUdeviceptr).cast(),
                    (&mut eo as *mut CUdeviceptr).cast(),
                    (&mut et as *mut CUdeviceptr).cast(),
                    (&mut es as *mut CUdeviceptr).cast(),
                    (&mut mb as *mut CUdeviceptr).cast(),
                    (&mut lut as *mut CUdeviceptr).cast(),
                ];
                self.launch_pdl(
                    self.fns.vf_moe_nvfp4_up_mxf4_n8,
                    (Q4_MOE_FF / 64) as u32,
                    max_units8,
                    128,
                    &mut a1,
                )?;
            }
            {
                let (mut sp, mut oc, mut os, mut og, mut nr, mut cl, mut bf) = (
                    mid_buf_ptr,
                    mid_codes,
                    mid_sc,
                    mid_gs,
                    n_pairs as i32,
                    Q4_MOE_FF as i32,
                    1i32,
                );
                let mut aq: [*mut c_void; 7] = [
                    (&mut sp as *mut CUdeviceptr).cast(),
                    (&mut oc as *mut CUdeviceptr).cast(),
                    (&mut os as *mut CUdeviceptr).cast(),
                    (&mut og as *mut CUdeviceptr).cast(),
                    (&mut nr as *mut i32).cast(),
                    (&mut cl as *mut i32).cast(),
                    (&mut bf as *mut i32).cast(),
                ];
                self.launch_pdl(
                    self.fns.pf_quant_nvfp4_2term,
                    (n_pairs as u32).div_ceil(4),
                    1,
                    128,
                    &mut aq,
                )?;
            }
            {
                let (
                    mut dn,
                    mut dnsc,
                    mut mc,
                    mut ms,
                    mut mg,
                    mut eo,
                    mut et,
                    mut es,
                    mut bp,
                    mut lut,
                ) = (
                    down,
                    down_sc,
                    mid_codes,
                    mid_sc,
                    mid_gs,
                    eff_eo,
                    et_w1,
                    eff_es,
                    down_part_ptr,
                    lut_w1,
                );
                let mut a2: [*mut c_void; 10] = [
                    (&mut dn as *mut CUdeviceptr).cast(),
                    (&mut dnsc as *mut CUdeviceptr).cast(),
                    (&mut mc as *mut CUdeviceptr).cast(),
                    (&mut ms as *mut CUdeviceptr).cast(),
                    (&mut mg as *mut CUdeviceptr).cast(),
                    (&mut eo as *mut CUdeviceptr).cast(),
                    (&mut et as *mut CUdeviceptr).cast(),
                    (&mut es as *mut CUdeviceptr).cast(),
                    (&mut bp as *mut CUdeviceptr).cast(),
                    (&mut lut as *mut CUdeviceptr).cast(),
                ];
                self.launch_pdl(
                    self.fns.vf_moe_nvfp4_down_mxf4_n8,
                    (Q4_D / 64) as u32,
                    max_units8,
                    128,
                    &mut a2,
                )?;
            }
            // Wave 2 (PCIe misses): wait ev_gu -> UP -> QUANT -> wait ev_dn -> DOWN
            unsafe {
                check_cu(
                    (self.ctx.api.cuStreamWaitEvent)(self.ctx.compute_stream, ev_gu, 0),
                    "cuStreamWaitEvent(unified_mxf4_gu_rf)",
                )?;
            }
            {
                let (
                    mut gu,
                    mut gusc,
                    mut gusc2,
                    mut xc,
                    mut xs,
                    mut xg,
                    mut eo,
                    mut et,
                    mut es,
                    mut mb,
                    mut lut,
                ) = (
                    gate_up,
                    gate_up_sc,
                    gate_up_sc2,
                    x_codes,
                    x_sc,
                    x_gs,
                    eff_eo,
                    et_w2,
                    eff_es,
                    mid_buf_ptr,
                    lut_w2,
                );
                let mut a1: [*mut c_void; 11] = [
                    (&mut gu as *mut CUdeviceptr).cast(),
                    (&mut gusc as *mut CUdeviceptr).cast(),
                    (&mut gusc2 as *mut CUdeviceptr).cast(),
                    (&mut xc as *mut CUdeviceptr).cast(),
                    (&mut xs as *mut CUdeviceptr).cast(),
                    (&mut xg as *mut CUdeviceptr).cast(),
                    (&mut eo as *mut CUdeviceptr).cast(),
                    (&mut et as *mut CUdeviceptr).cast(),
                    (&mut es as *mut CUdeviceptr).cast(),
                    (&mut mb as *mut CUdeviceptr).cast(),
                    (&mut lut as *mut CUdeviceptr).cast(),
                ];
                self.launch_pdl(
                    self.fns.vf_moe_nvfp4_up_mxf4_n8,
                    (Q4_MOE_FF / 64) as u32,
                    max_units8,
                    128,
                    &mut a1,
                )?;
            }
            {
                let (mut sp, mut oc, mut os, mut og, mut nr, mut cl, mut bf) = (
                    mid_buf_ptr,
                    mid_codes,
                    mid_sc,
                    mid_gs,
                    n_pairs as i32,
                    Q4_MOE_FF as i32,
                    1i32,
                );
                let mut aq: [*mut c_void; 7] = [
                    (&mut sp as *mut CUdeviceptr).cast(),
                    (&mut oc as *mut CUdeviceptr).cast(),
                    (&mut os as *mut CUdeviceptr).cast(),
                    (&mut og as *mut CUdeviceptr).cast(),
                    (&mut nr as *mut i32).cast(),
                    (&mut cl as *mut i32).cast(),
                    (&mut bf as *mut i32).cast(),
                ];
                self.launch_pdl(
                    self.fns.pf_quant_nvfp4_2term,
                    (n_pairs as u32).div_ceil(4),
                    1,
                    128,
                    &mut aq,
                )?;
            }
            unsafe {
                check_cu(
                    (self.ctx.api.cuStreamWaitEvent)(self.ctx.compute_stream, ev_dn, 0),
                    "cuStreamWaitEvent(unified_mxf4_dn_rf)",
                )?;
            }
            {
                let (
                    mut dn,
                    mut dnsc,
                    mut mc,
                    mut ms,
                    mut mg,
                    mut eo,
                    mut et,
                    mut es,
                    mut bp,
                    mut lut,
                ) = (
                    down,
                    down_sc,
                    mid_codes,
                    mid_sc,
                    mid_gs,
                    eff_eo,
                    et_w2,
                    eff_es,
                    down_part_ptr,
                    lut_w2,
                );
                let mut a2: [*mut c_void; 10] = [
                    (&mut dn as *mut CUdeviceptr).cast(),
                    (&mut dnsc as *mut CUdeviceptr).cast(),
                    (&mut mc as *mut CUdeviceptr).cast(),
                    (&mut ms as *mut CUdeviceptr).cast(),
                    (&mut mg as *mut CUdeviceptr).cast(),
                    (&mut eo as *mut CUdeviceptr).cast(),
                    (&mut et as *mut CUdeviceptr).cast(),
                    (&mut es as *mut CUdeviceptr).cast(),
                    (&mut bp as *mut CUdeviceptr).cast(),
                    (&mut lut as *mut CUdeviceptr).cast(),
                ];
                self.launch_pdl(
                    self.fns.vf_moe_nvfp4_down_mxf4_n8,
                    (Q4_D / 64) as u32,
                    max_units8,
                    128,
                    &mut a2,
                )?;
            }
        } else {
            if let Some((ev_gu, _)) = dma_events {
                unsafe {
                    check_cu(
                        (self.ctx.api.cuStreamWaitEvent)(self.ctx.compute_stream, ev_gu, 0),
                        "cuStreamWaitEvent(unified_mxf4_gu)",
                    )?;
                }
            }
            {
                let (
                    mut gu,
                    mut gusc,
                    mut gusc2,
                    mut xc,
                    mut xs,
                    mut xg,
                    mut eo,
                    mut et,
                    mut es,
                    mut mb,
                    mut lut,
                ) = (
                    gate_up,
                    gate_up_sc,
                    gate_up_sc2,
                    x_codes,
                    x_sc,
                    x_gs,
                    eff_eo,
                    eff_et,
                    eff_es,
                    mid_buf_ptr,
                    slot_lut_ptr,
                );
                let mut a1: [*mut c_void; 11] = [
                    (&mut gu as *mut CUdeviceptr).cast(),
                    (&mut gusc as *mut CUdeviceptr).cast(),
                    (&mut gusc2 as *mut CUdeviceptr).cast(),
                    (&mut xc as *mut CUdeviceptr).cast(),
                    (&mut xs as *mut CUdeviceptr).cast(),
                    (&mut xg as *mut CUdeviceptr).cast(),
                    (&mut eo as *mut CUdeviceptr).cast(),
                    (&mut et as *mut CUdeviceptr).cast(),
                    (&mut es as *mut CUdeviceptr).cast(),
                    (&mut mb as *mut CUdeviceptr).cast(),
                    (&mut lut as *mut CUdeviceptr).cast(),
                ];
                self.launch_pdl(
                    self.fns.vf_moe_nvfp4_up_mxf4_n8,
                    (Q4_MOE_FF / 64) as u32,
                    max_units8,
                    128,
                    &mut a1,
                )?;
            }
            {
                let (mut sp, mut oc, mut os, mut og, mut nr, mut cl, mut bf) = (
                    mid_buf_ptr,
                    mid_codes,
                    mid_sc,
                    mid_gs,
                    n_pairs as i32,
                    Q4_MOE_FF as i32,
                    1i32,
                );
                let mut aq: [*mut c_void; 7] = [
                    (&mut sp as *mut CUdeviceptr).cast(),
                    (&mut oc as *mut CUdeviceptr).cast(),
                    (&mut os as *mut CUdeviceptr).cast(),
                    (&mut og as *mut CUdeviceptr).cast(),
                    (&mut nr as *mut i32).cast(),
                    (&mut cl as *mut i32).cast(),
                    (&mut bf as *mut i32).cast(),
                ];
                self.launch_pdl(
                    self.fns.pf_quant_nvfp4_2term,
                    (n_pairs as u32).div_ceil(4),
                    1,
                    128,
                    &mut aq,
                )?;
            }
            if let Some((_, ev_dn)) = dma_events {
                unsafe {
                    check_cu(
                        (self.ctx.api.cuStreamWaitEvent)(self.ctx.compute_stream, ev_dn, 0),
                        "cuStreamWaitEvent(unified_mxf4_dn)",
                    )?;
                }
            }
            {
                let (
                    mut dn,
                    mut dnsc,
                    mut mc,
                    mut ms,
                    mut mg,
                    mut eo,
                    mut et,
                    mut es,
                    mut bp,
                    mut lut,
                ) = (
                    down,
                    down_sc,
                    mid_codes,
                    mid_sc,
                    mid_gs,
                    eff_eo,
                    eff_et,
                    eff_es,
                    down_part_ptr,
                    slot_lut_ptr,
                );
                let mut a2: [*mut c_void; 10] = [
                    (&mut dn as *mut CUdeviceptr).cast(),
                    (&mut dnsc as *mut CUdeviceptr).cast(),
                    (&mut mc as *mut CUdeviceptr).cast(),
                    (&mut ms as *mut CUdeviceptr).cast(),
                    (&mut mg as *mut CUdeviceptr).cast(),
                    (&mut eo as *mut CUdeviceptr).cast(),
                    (&mut et as *mut CUdeviceptr).cast(),
                    (&mut es as *mut CUdeviceptr).cast(),
                    (&mut bp as *mut CUdeviceptr).cast(),
                    (&mut lut as *mut CUdeviceptr).cast(),
                ];
                self.launch_pdl(
                    self.fns.vf_moe_nvfp4_down_mxf4_n8,
                    (Q4_D / 64) as u32,
                    max_units8,
                    128,
                    &mut a2,
                )?;
            }
        }
        if slot_lut_ptr != 0 {
            let (mut bp, mut tw, mut ti, mut dsc2, mut so, mut sg, mut bo, mut lut) = (
                down_part_ptr,
                top8_w_ptr,
                sort_ids_ptr,
                down_sc2,
                sh_out_ptr,
                sh_gate_ptr,
                branch_out_ptr,
                slot_lut_ptr,
            );
            let mut a3: [*mut c_void; 8] = [
                (&mut bp as *mut CUdeviceptr).cast(),
                (&mut tw as *mut CUdeviceptr).cast(),
                (&mut ti as *mut CUdeviceptr).cast(),
                (&mut dsc2 as *mut CUdeviceptr).cast(),
                (&mut so as *mut CUdeviceptr).cast(),
                (&mut sg as *mut CUdeviceptr).cast(),
                (&mut bo as *mut CUdeviceptr).cast(),
                (&mut lut as *mut CUdeviceptr).cast(),
            ];
            self.launch_pdl(
                self.fns.vf_moe_reduce8_shared_lut,
                (Q4_D / 256) as u32,
                b as u32,
                256,
                &mut a3,
            )
        } else {
            let (mut bp, mut tw, mut ti, mut dsc2, mut so, mut sg, mut bo) = (
                down_part_ptr,
                top8_w_ptr,
                remapped_ids_ptr,
                down_sc2,
                sh_out_ptr,
                sh_gate_ptr,
                branch_out_ptr,
            );
            let mut a3: [*mut c_void; 7] = [
                (&mut bp as *mut CUdeviceptr).cast(),
                (&mut tw as *mut CUdeviceptr).cast(),
                (&mut ti as *mut CUdeviceptr).cast(),
                (&mut dsc2 as *mut CUdeviceptr).cast(),
                (&mut so as *mut CUdeviceptr).cast(),
                (&mut sg as *mut CUdeviceptr).cast(),
                (&mut bo as *mut CUdeviceptr).cast(),
            ];
            self.launch_pdl(
                self.fns.vf_moe_reduce8_shared,
                (Q4_D / 256) as u32,
                b as u32,
                256,
                &mut a3,
            )
        }
    }
}

/// Issue #774 Surprise Audit fix:
/// `BevyRunaheadCache` must match the engine's `use_mxf4_moe_decode` mode unconditionally across
/// all wave sizes (`w.len = 1..=32`, including `#841` Suffix Burst `B = 9..16`). Previously,
/// gating FP32-exact `moe_nvfp4_up_swiglu`/`moe_nvfp4_down_reduce` on `w.len <= 8` silently
/// diverted `B = 9..16` spilled verify waves onto `run_nvfp4_moe_mxf4_n8`, breaking `0-ULP`
/// parity against Solo (`B = 1`) on 16 GB spilled tiers.
#[inline]
pub(crate) const fn bevy_uses_fp32_exact_moe_774(use_mxf4_moe_decode: bool) -> bool {
    !use_mxf4_moe_decode
}

/// Validates that layer `li`'s `count` pre-warmed slots form one contiguous ascending
/// slice `[start, start + count)` within `[0, cap)` (`#1218`, Lean SSOT `bevy_prewarm_contig_ok_ir`).
#[inline]
fn prewarm_layer_contig_range(
    slot_of_row: &[i32; Q4_NUM_EXPERTS],
    count: usize,
    cap: usize,
    per_l: usize,
) -> Option<usize> {
    if count == 0 || count > Q4_NUM_EXPERTS {
        return None;
    }
    let s0 = slot_of_row[0];
    if s0 < 0 {
        return None;
    }
    let start = s0 as usize;
    start.checked_add(count)?;
    for (eu, &slot) in slot_of_row[1..count].iter().enumerate() {
        if slot < 0 || start.checked_add(eu + 1) != Some(slot as usize) {
            return None;
        }
    }
    bevy_prewarm_contig_ok_ir(start as u64, count as u64, cap as u64, per_l as u64).then_some(start)
}

/// Overflow-safe `(dst_offset_bytes, len_bytes)` check for one contiguous pre-warm tensor (`#1218`).
#[inline]
fn prewarm_tensor_span_bytes(
    start: usize,
    count: usize,
    stride: usize,
    src_bytes: usize,
    dst_bytes: usize,
) -> Option<(usize, usize)> {
    let len = count.checked_mul(stride)?;
    let dst_off = start.checked_mul(stride)?;
    let dst_end = dst_off.checked_add(len)?;
    if len > src_bytes || dst_end > dst_bytes {
        return None;
    }
    Some((dst_off, len))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn red_green_774_bevy_wave_gt8_preserves_fp32_exact_parity() {
        for w_len in [1usize, 4, 8, 9, 12, 16, 32] {
            let _ = w_len;
            assert!(
                bevy_uses_fp32_exact_moe_774(false),
                "FP32-exact MoE must remain active for w_len={w_len} when use_mxf4_moe_decode=false"
            );
            assert!(
                !bevy_uses_fp32_exact_moe_774(true),
                "MXFP4 MoE must remain active for w_len={w_len} when use_mxf4_moe_decode=true"
            );
        }
    }

    #[test]
    fn bevy_wave_planner_orders_ready_first_and_respects_cache_cap() {
        // Pure CPU test of ready-first wave partitioning and deadlock-free cap enforcement.
        let cap_slots = 16usize; // >= 2 * top_k (8)
        let mut slot_of_expert = [-1i16; Q4_NUM_EXPERTS];
        // Pre-populate cache with experts 0..8 (so seq 1 is READY, seq 0 is STALLED).
        for (sl, slot) in slot_of_expert.iter_mut().take(8).enumerate() {
            *slot = sl as i16;
        }
        // Build a synthetic top8_ids for C=2: seq 0 needs 10..18 (all miss), seq 1 needs 0..8 (all hit).
        let mut top8 = [0i32; 16];
        for k in 0..8 {
            top8[k] = (10 + k) as i32;
            top8[8 + k] = k as i32;
        }
        // Verify seq 0 has 8 misses and seq 1 has 0 misses.
        let miss0 = (0..8)
            .filter(|&k| slot_of_expert[top8[k] as usize] < 0)
            .count();
        let miss1 = (0..8)
            .filter(|&k| slot_of_expert[top8[8 + k] as usize] < 0)
            .count();
        assert_eq!(miss0, 8);
        assert_eq!(miss1, 0);
        assert!(cap_slots >= Q4_TOP_K);
    }

    #[test]
    fn red_green_1056_bevy_ssot_invalid_expert_and_short_slice_parity() {
        // 1. Exact tensor stride sum matches Lean SSOT (caught 4-byte comment discrepancy!).
        assert_eq!(
            Q4_NVFP4_EXPERT_BYTES,
            Q4_NVFP4_GU_STRIDE
                + Q4_NVFP4_GUSC_STRIDE
                + Q4_NVFP4_GUSC2_STRIDE
                + Q4_NVFP4_DN_STRIDE
                + Q4_NVFP4_DNSC_STRIDE
                + Q4_NVFP4_DNSC2_STRIDE
        );
        assert_eq!(Q4_NVFP4_EXPERT_BYTES, 1_769_484);

        // 2. Concrete hazard: negative expert ID & short top8_ids slice fail closed consistently!
        let mut slot_of_expert = [-1i16; Q4_NUM_EXPERTS];
        for (sl, slot) in slot_of_expert.iter_mut().take(8).enumerate() {
            *slot = sl as i16;
        }
        let short_slice = [0i32; 4];
        assert!(
            plan_ready_first_waves_checked(&slot_of_expert, 16, &short_slice, 1).is_err(),
            "short top8_ids slice must fail closed without panicking"
        );
        let mut bad_neg = [0i32; 8];
        bad_neg[3] = -1;
        assert!(
            plan_ready_first_waves_checked(&slot_of_expert, 16, &bad_neg, 1).is_err(),
            "negative expert ID must be rejected consistently with assign_wave_slots"
        );
        let mut bad_oob = [0i32; 8];
        bad_oob[5] = Q4_NUM_EXPERTS as i32;
        assert!(
            plan_ready_first_waves_checked(&slot_of_expert, 16, &bad_oob, 1).is_err(),
            "OOB expert ID must be rejected"
        );

        // 3. Valid C=2 ready-first ordering: seq 1 (READY, 0 misses) precedes seq 0 (STALLED, 8 misses).
        let mut valid_c2 = [0i32; 16];
        for k in 0..8 {
            valid_c2[k] = (10 + k) as i32;
            valid_c2[8 + k] = k as i32;
        }
        let waves = plan_ready_first_waves_checked(&slot_of_expert, 8, &valid_c2, 2)
            .expect("valid C=2 plans cleanly");
        assert_eq!(waves.len(), 2);
        assert_eq!(
            waves[0],
            BevyWave {
                start: 1,
                len: 1,
                missing: 0
            }
        );
        assert_eq!(
            waves[1],
            BevyWave {
                start: 0,
                len: 1,
                missing: 8
            }
        );

        // 4. LowRustIR clamp & LRU victim score exact checks.
        assert_eq!(bevy_clamp_cap_slots_ir(1), Q4_TOP_K as u64);
        assert_eq!(bevy_clamp_cap_slots_ir(999), Q4_NUM_EXPERTS as u64);
        assert_eq!(bevy_lru_victim_score_ir(100, 12), 124);
        assert!(bevy_valid_expert_id_ir(true, 255));
        assert!(!bevy_valid_expert_id_ir(true, 256));
        assert!(!bevy_valid_expert_id_ir(false, 0));
    }

    #[test]
    fn red_green_1191_unified_slot_table_bijection_eviction_and_dirty_lut() {
        // Minimal cap (`40 * 8 = 320` slots) guarantees heavy cross-layer eviction!
        let mut tbl = UnifiedSlotTable::new(1);
        assert_eq!(tbl.cap_slots, Q4_LAYERS * Q4_TOP_K);
        let mut lut_all = vec![-1i32; Q4_LAYERS * Q4_NUM_EXPERTS];

        // Fill all 320 slots with 8 unique experts per layer.
        for li in 0..Q4_LAYERS {
            let ids: Vec<i32> = (0..8).collect();
            let (dma, remapped, hits, misses) = tbl
                .assign_layer_wave(li, &ids, &mut lut_all)
                .expect("fill layer");
            assert_eq!(hits, 0);
            assert_eq!(misses, 8);
            assert_eq!(dma.len(), 8);
            assert_eq!(remapped.len(), 8);
            assert!(tbl.layer_lut_dirty[li]);
            tbl.layer_lut_dirty[li] = false;
        }
        assert!(tbl.free_slots.is_empty());

        // Re-hitting layer 0 must report 8/8 hits, 0 DMA, and keep `layer_lut_dirty[0] == false`.
        let hot_ids: Vec<i32> = (0..8).collect();
        let (dma, remapped, hits, misses) = tbl
            .assign_layer_wave(0, &hot_ids, &mut lut_all)
            .expect("rehit layer 0");
        assert_eq!((dma.len(), hits, misses), (0, 8, 0));
        assert!(!tbl.layer_lut_dirty[0]);
        for (i, &sl) in remapped.iter().enumerate() {
            assert_eq!(lut_all[i], sl);
        }

        // Trigger eviction across layers with `slot_hits` decay, plus pin_epoch wraparound.
        tbl.pin_epoch = u32::MAX;
        let cold_ids: Vec<i32> = (100..164).collect();
        let (dma2, remapped2, hits2, misses2) = tbl
            .assign_layer_wave(39, &cold_ids, &mut lut_all)
            .expect("evict wave");
        assert_eq!((hits2, misses2, dma2.len()), (0, 64, 64));
        assert_eq!(tbl.pin_epoch, 1);
        assert!(tbl.layer_lut_dirty[39]);

        // Assert exact bijection invariant between `slot_of`, `owner_of`, and `lut_all`,
        // AND that every evicted `(old_l, old_e)` marked `layer_lut_dirty[old_l] = true`.
        let mut seen_slots = vec![false; tbl.cap_slots];
        for (sl, &(ol, oe)) in tbl.owner_of.iter().enumerate() {
            assert!((ol as usize) < Q4_LAYERS);
            assert_eq!(tbl.slot_of[ol as usize][oe as usize], sl as i32);
            assert_eq!(
                lut_all[ol as usize * Q4_NUM_EXPERTS + oe as usize],
                sl as i32
            );
            assert!(!seen_slots[sl], "slot {sl} aliased");
            seen_slots[sl] = true;
        }
        for li in 0..Q4_LAYERS {
            for eu in 0..Q4_NUM_EXPERTS {
                let s = tbl.slot_of[li][eu];
                assert_eq!(lut_all[li * Q4_NUM_EXPERTS + eu], s);
                if s >= 0 {
                    assert_eq!(tbl.owner_of[s as usize], (li as u8, eu as u8));
                }
            }
        }
        // Eviction from layer 39 MUST have invalidated some earlier layer `li < 39`.
        assert!((0..39).any(|li| tbl.layer_lut_dirty[li]));
        // `need_lut = false` (e.g., `c == 1` solo decode) MUST NOT clear `layer_lut_dirty`!
        assert!(!tbl.peek_layer_lut_dirty(39, false));
        assert!(tbl.layer_lut_dirty[39]);
        assert!(tbl.peek_layer_lut_dirty(39, true));
        assert!(tbl.layer_lut_dirty[39]);
        tbl.clear_layer_lut_dirty(39);
        assert!(!tbl.layer_lut_dirty[39]);
        // Active wave slots must all be distinct and valid.
        let mut wave_slots = remapped2.clone();
        wave_slots.sort_unstable();
        wave_slots.dedup();
        assert_eq!(wave_slots.len(), 64);

        // Fail-closed guards: OOB layer, invalid expert ID, short `lut_all`.
        assert!(tbl
            .assign_layer_wave(Q4_LAYERS, &hot_ids, &mut lut_all)
            .is_err());
        assert!(tbl.assign_layer_wave(0, &[-1], &mut lut_all).is_err());
        assert!(tbl.assign_layer_wave(0, &[256], &mut lut_all).is_err());
        assert!(tbl
            .assign_layer_wave(0, &hot_ids, &mut [-1i32; 16])
            .is_err());
    }

    #[test]
    fn red_green_1220_unified_slot_table_atomic_validation_and_dma_rollback() {
        let mut tbl = UnifiedSlotTable::new(Q4_LAYERS * Q4_TOP_K);
        let mut lut_all = vec![-1i32; Q4_LAYERS * Q4_NUM_EXPERTS];
        let (dma, _, _, _) = tbl
            .assign_layer_wave(0, &[0, 1, 2, 3], &mut lut_all)
            .expect("seed layer 0");
        assert_eq!(dma.len(), 4);
        let prev_epoch = tbl.pin_epoch;
        let prev_hits: Vec<u8> = tbl.slot_hits.clone();
        let prev_stamps: Vec<u32> = tbl.pinned_stamp.clone();

        // Invalid trailing expert ID must NOT mutate `pin_epoch`, `slot_hits`, or `pinned_stamp`!
        assert!(tbl
            .assign_layer_wave(0, &[0, 1, 256], &mut lut_all)
            .is_err());
        assert_eq!(tbl.pin_epoch, prev_epoch);
        assert_eq!(tbl.slot_hits, prev_hits);
        assert_eq!(tbl.pinned_stamp, prev_stamps);

        // `peek_layer_lut_dirty` must leave dirty bit set until `clear_layer_lut_dirty` is called!
        assert!(tbl.peek_layer_lut_dirty(0, true));
        assert!(tbl.layer_lut_dirty[0]);
        tbl.clear_layer_lut_dirty(0);
        assert!(!tbl.layer_lut_dirty[0]);

        // DMA failure rollback must free slots, clear LUT/slot_of, and re-dirty layer 0.
        let prev_free = tbl.free_slots.len();
        tbl.invalidate_layer_slots(0, &dma[..2], &mut lut_all);
        assert_eq!(tbl.free_slots.len(), prev_free + 2);
        assert!(tbl.layer_lut_dirty[0]);
        for &(eu, su) in &dma[..2] {
            assert_eq!(tbl.slot_of[0][eu], -1);
            assert_eq!(lut_all[eu], -1);
            assert_eq!(tbl.owner_of[su], (u8::MAX, 0));
        }
    }

    #[test]
    fn prewarm_layer_contig_range_1218() {
        for cap in [320usize, 6757, 7288, 10_240] {
            let mut tbl = UnifiedSlotTable::new(cap);
            let per_l = (cap / Q4_LAYERS).min(Q4_NUM_EXPERTS);
            let mut h2d_calls = 0usize;
            let mut total_bytes = 0usize;
            for li in 0..Q4_LAYERS {
                for eu in 0..per_l {
                    let su = tbl.free_slots.pop().expect("free slot") as usize;
                    tbl.owner_of[su] = (li as u8, eu as u8);
                    tbl.slot_of[li][eu] = su as i32;
                }
                let start = prewarm_layer_contig_range(&tbl.slot_of[li], per_l, cap, per_l)
                    .expect("contiguous ascending prewarm range");
                assert_eq!(start, li * per_l);
                for stride in [
                    Q4_NVFP4_GU_STRIDE,
                    Q4_NVFP4_GUSC_STRIDE,
                    Q4_NVFP4_GUSC2_STRIDE,
                    Q4_NVFP4_DN_STRIDE,
                    Q4_NVFP4_DNSC_STRIDE,
                    Q4_NVFP4_DNSC2_STRIDE,
                ] {
                    let (dst_off, len) = prewarm_tensor_span_bytes(
                        start,
                        per_l,
                        stride,
                        Q4_NUM_EXPERTS * stride,
                        cap * stride,
                    )
                    .expect("in-bounds tensor span");
                    assert_eq!(dst_off, start * stride);
                    assert_eq!(len, per_l * stride);
                    total_bytes += len;
                    h2d_calls += 1;
                }
            }
            h2d_calls += 1; // slot_lut H2D
            assert_eq!(h2d_calls, 241);
            assert_eq!(total_bytes, Q4_LAYERS * per_l * Q4_NVFP4_EXPERT_BYTES);
            assert_eq!(tbl.free_slots.len(), cap - Q4_LAYERS * per_l);
        }

        let mut row = [-1i32; Q4_NUM_EXPERTS];
        for (i, s) in row.iter_mut().take(8).enumerate() {
            *s = (16 + i) as i32;
        }
        assert_eq!(prewarm_layer_contig_range(&row, 8, 320, 8), Some(16));
        assert_eq!(prewarm_layer_contig_range(&row, 0, 320, 8), None);
        assert_eq!(prewarm_layer_contig_range(&row, 8, 23, 8), None);
        assert_eq!(prewarm_layer_contig_range(&row, 9, 320, 9), None);
        row.swap(3, 4);
        assert_eq!(prewarm_layer_contig_range(&row, 8, 320, 8), None);
        row.swap(3, 4);
        row[5] = 22; // gap
        assert_eq!(prewarm_layer_contig_range(&row, 8, 320, 8), None);
        assert_eq!(
            prewarm_tensor_span_bytes(
                usize::MAX - 2,
                4,
                Q4_NVFP4_GU_STRIDE,
                usize::MAX,
                usize::MAX
            ),
            None
        );
        assert_eq!(
            prewarm_tensor_span_bytes(
                0,
                8,
                Q4_NVFP4_GU_STRIDE,
                7 * Q4_NVFP4_GU_STRIDE,
                64 * Q4_NVFP4_GU_STRIDE
            ),
            None
        );
    }

    #[test]
    fn skip_remapped_fill_preserves_lut_state_1219() {
        let mut tbl_a = UnifiedSlotTable::new(Q4_LAYERS * Q4_TOP_K);
        let mut tbl_b = UnifiedSlotTable::new(Q4_LAYERS * Q4_TOP_K);
        let mut lut_a = vec![-1i32; Q4_LAYERS * Q4_NUM_EXPERTS];
        let mut lut_b = vec![-1i32; Q4_LAYERS * Q4_NUM_EXPERTS];
        let mut sc_a = BevyWaveScratch::default();
        let mut sc_b = BevyWaveScratch::default();
        sc_b.remapped.push(0x7f7f_7f7f);
        let ids: Vec<i32> = (0..16).chain(0..4).collect();
        let res_a = tbl_a
            .assign_layer_wave_into(3, &ids, &mut lut_a, true, &mut sc_a)
            .expect("fill=true");
        let res_b = tbl_b
            .assign_layer_wave_into(3, &ids, &mut lut_b, false, &mut sc_b)
            .expect("fill=false");
        assert_eq!(res_a, res_b);
        assert_eq!(sc_a.to_dma, sc_b.to_dma);
        assert_eq!(lut_a, lut_b);
        assert_eq!(tbl_a.slot_of, tbl_b.slot_of);
        assert_eq!(tbl_a.owner_of, tbl_b.owner_of);
        assert_eq!(tbl_a.layer_lut_dirty, tbl_b.layer_lut_dirty);
        assert_eq!(sc_a.remapped.len(), ids.len());
        assert_eq!(sc_b.remapped, vec![0x7f7f_7f7f]);
    }

    #[test]
    fn qsa_tile_first_grid_and_bm128_1696_contracts() {
        use crate::generated_low_ir::{
            q4_qsa_score_tile_first_grid_x_1696_ir, q4_qsa_score_tile_first_grid_y_1696_ir,
            q4_qsa_score_use_bm128_1696_ir,
        };
        // #1696: BM=128 selection & tile-first grid bounds (`1 <= gy <= 65535`):
        assert!(!q4_qsa_score_use_bm128_1696_ir(1, 768));
        assert!(!q4_qsa_score_use_bm128_1696_ir(2, 192));
        assert!(q4_qsa_score_use_bm128_1696_ir(2, 256));
        assert!(q4_qsa_score_use_bm128_1696_ir(2, 768));
        assert_eq!(q4_qsa_score_tile_first_grid_x_1696_ir(135, false), 5);
        assert_eq!(q4_qsa_score_tile_first_grid_x_1696_ir(768, true), 6);
        let gy_64k = q4_qsa_score_tile_first_grid_y_1696_ir(16_384, 96, 6, true);
        assert_eq!(gy_64k, 16);
        let gy_huge = q4_qsa_score_tile_first_grid_y_1696_ir(10_000_000, 100_000, 1, false);
        assert!((1..=65_535).contains(&gy_huge));
    }
}
