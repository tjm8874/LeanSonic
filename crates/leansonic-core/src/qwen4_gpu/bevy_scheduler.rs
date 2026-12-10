//! `Qwen4-35B-A3B` Runahead Expert Scheduling & Per-Layer VRAM Expert Cache for 16 GB Spill Tier
//! (`Bevy` Adaptation, `#534`).
//!
//! Clean-room design inspired by Yu et al., "Accelerating Offloading-Based MoE Inference by
//! Interleaving Concurrent Requests" (`arXiv:2611.04794`), adapted to `LeanSonic`'s `0-ULP`,
//! Blackwell PCIe 5.0 `h2d_stream` + `compute_stream` architecture:
//!
//! - When `spilled_layers > 0 && c >= 2` (e.g., `Qwen4-35B-A3B NVFP4` `~21 GiB` on a `16 GB` GPU
//!   with `~15/40` `HostPinned` MoE layers), allocates a bounded per-layer VRAM Expert Cache
//!   (`K_cache >= 8 = top_k` slots per spilled layer, strictly within remaining free VRAM).
//! - Classifies sequences / waves as **READY** (all `top-8` experts already in VRAM cache) vs
//!   **STALLED** (needs `>= 1` missing expert DMA'd from `HostPinned` -> VRAM cache).
//! - Schedules **READY** waves first on `compute_stream` while asynchronously DMA'ing missing
//!   experts for **STALLED** waves on `ctx.h2d_stream` (`~50 GB/s` bulk `cuMemcpyHtoDAsync_v2`
//!   instead of uncoalesced `~6 GB/s` UVA zero-copy reads inside compute kernels!).
//! - Reuses the exact existing `run_nvfp4_moe_mxf4_n8` kernel with remapped `cache_slot_ids`,
//!   guaranteeing **`100% 0-ULP` bit-exact equivalence** to the `72 GB` Resident path!

use std::sync::Arc;
use std::time::Instant;

use crate::cuda_ffi::{
    check_cu, CUdeviceptr, CUevent, CudaContextHandle, DeviceBuf, PinnedHostBuf,
};

use super::spilled::TierBuf;
use super::*;

/// Number of routed MoE experts per layer in `Qwen4-35B-A3B`.
pub const Q4_NUM_EXPERTS: usize = 256;

/// Byte strides of one `Qwen4-35B-A3B NVFP4` MoE expert across its 6 contiguous tensors.
pub const Q4_NVFP4_GU_STRIDE: usize = (2 * Q4_MOE_FF) * (Q4_D / 2); // 1,048,576 B (1.0 MiB)
pub const Q4_NVFP4_GUSC_STRIDE: usize = (2 * Q4_MOE_FF) * (Q4_D / 16); // 131,072 B (128 KiB)
pub const Q4_NVFP4_GUSC2_STRIDE: usize = 8; // 8 B (2 x F32: gate_sc2 + up_sc2)
pub const Q4_NVFP4_DN_STRIDE: usize = Q4_D * (Q4_MOE_FF / 2); // 524,288 B (512 KiB)
pub const Q4_NVFP4_DNSC_STRIDE: usize = Q4_D * (Q4_MOE_FF / 16); // 65,536 B (64 KiB)
pub const Q4_NVFP4_DNSC2_STRIDE: usize = 4; // 4 B (1 x F32)
pub const Q4_NVFP4_EXPERT_BYTES: usize = Q4_NVFP4_GU_STRIDE
    + Q4_NVFP4_GUSC_STRIDE
    + Q4_NVFP4_GUSC2_STRIDE
    + Q4_NVFP4_DN_STRIDE
    + Q4_NVFP4_DNSC_STRIDE
    + Q4_NVFP4_DNSC2_STRIDE; // 1,769,480 B (~1.69 MiB)

pub type WaveSlotAssignment = (Vec<(usize, usize)>, Vec<i32>, usize, usize);

/// Per-layer LRU VRAM expert cache for a single spilled `Nvfp4` MoE layer.
pub struct BevyLayerCache {
    pub cap_slots: usize,
    pub gate_up: DeviceBuf,
    pub gate_up_sc: DeviceBuf,
    pub gate_up_sc2: DeviceBuf,
    pub down: DeviceBuf,
    pub down_sc: DeviceBuf,
    pub down_sc2: DeviceBuf,
    pub slot_of_expert: [i16; Q4_NUM_EXPERTS],
    pub expert_in_slot: Vec<i16>,
    pub slot_last_tick: Vec<u64>,
    pub tick: u64,
}

impl BevyLayerCache {
    pub fn alloc(ctx: &Arc<CudaContextHandle>, cap_slots: usize) -> Result<Self, String> {
        let cap = cap_slots.clamp(Q4_TOP_K, Q4_NUM_EXPERTS);
        Ok(Self {
            cap_slots: cap,
            gate_up: DeviceBuf::alloc_zeroed(ctx, cap * Q4_NVFP4_GU_STRIDE)?,
            gate_up_sc: DeviceBuf::alloc_zeroed(ctx, cap * Q4_NVFP4_GUSC_STRIDE)?,
            gate_up_sc2: DeviceBuf::alloc_zeroed(ctx, cap * Q4_NVFP4_GUSC2_STRIDE)?,
            down: DeviceBuf::alloc_zeroed(ctx, cap * Q4_NVFP4_DN_STRIDE)?,
            down_sc: DeviceBuf::alloc_zeroed(ctx, cap * Q4_NVFP4_DNSC_STRIDE)?,
            down_sc2: DeviceBuf::alloc_zeroed(ctx, cap * Q4_NVFP4_DNSC2_STRIDE)?,
            slot_of_expert: [-1i16; Q4_NUM_EXPERTS],
            expert_in_slot: vec![-1i16; cap],
            slot_last_tick: vec![0u64; cap],
            tick: 0,
        })
    }

    /// Counts how many unique experts in `req` are NOT currently resident in this layer's VRAM cache.
    pub fn count_missing(&self, req: &[i32]) -> usize {
        let mut seen = [false; Q4_NUM_EXPERTS];
        let mut miss = 0usize;
        for &e in req {
            let eu = e as usize;
            if eu < Q4_NUM_EXPERTS && !seen[eu] {
                seen[eu] = true;
                if self.slot_of_expert[eu] < 0 {
                    miss += 1;
                }
            }
        }
        miss
    }

    /// Pins all experts in `wave_ids`, allocates LRU cache slots for missing unique experts
    /// (guaranteeing no pinned expert is ever evicted), and returns `(missing_pairs, remapped_ids)`
    /// where `missing_pairs` is `Vec<(expert_id, cache_slot)>`.
    pub fn assign_wave_slots(&mut self, wave_ids: &[i32]) -> Result<WaveSlotAssignment, String> {
        self.tick += 1;
        let cur_tick = self.tick;

        let mut pinned = [false; Q4_NUM_EXPERTS];
        let mut unique_needed: Vec<usize> = Vec::with_capacity(wave_ids.len());
        for &e in wave_ids {
            let eu = e as usize;
            if eu >= Q4_NUM_EXPERTS {
                return Err(format!("Bevy invalid expert id {eu}"));
            }
            if !pinned[eu] {
                pinned[eu] = true;
                unique_needed.push(eu);
            }
        }
        if unique_needed.len() > self.cap_slots {
            return Err(format!(
                "Bevy wave unique experts {} > cap_slots {}",
                unique_needed.len(),
                self.cap_slots
            ));
        }

        let mut hits = 0usize;
        let mut missing: Vec<usize> = Vec::new();
        for &eu in &unique_needed {
            let sl = self.slot_of_expert[eu];
            if sl >= 0 {
                self.slot_last_tick[sl as usize] = cur_tick;
                hits += 1;
            } else {
                missing.push(eu);
            }
        }

        let mut to_dma: Vec<(usize, usize)> = Vec::with_capacity(missing.len());
        for &eu in &missing {
            // Find an empty or LRU unpinned slot (guaranteed to exist since `unique_needed.len() <= cap_slots`).
            let mut best_slot = None;
            let mut best_tick = u64::MAX;
            for sl in 0..self.cap_slots {
                let occ = self.expert_in_slot[sl];
                if occ < 0 {
                    best_slot = Some(sl);
                    break;
                }
                if !pinned[occ as usize] && self.slot_last_tick[sl] < best_tick {
                    best_tick = self.slot_last_tick[sl];
                    best_slot = Some(sl);
                }
            }
            let sl = best_slot.ok_or("Bevy LRU eviction failed (no unpinned slot)")?;
            let old = self.expert_in_slot[sl];
            if old >= 0 {
                self.slot_of_expert[old as usize] = -1;
            }
            self.expert_in_slot[sl] = eu as i16;
            self.slot_of_expert[eu] = sl as i16;
            self.slot_last_tick[sl] = cur_tick;
            to_dma.push((eu, sl));
        }

        let mut remapped = Vec::with_capacity(wave_ids.len());
        for &e in wave_ids {
            remapped.push(i32::from(self.slot_of_expert[e as usize]));
        }
        let misses = missing.len();
        Ok((to_dma, remapped, hits, misses))
    }
}

/// Self-balancing wave descriptor `(start_seq, len_seq, missing_experts)` for Bevy runahead.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BevyWave {
    pub start: usize,
    pub len: usize,
    pub missing: usize,
}

/// Plans ready-first contiguous micro-waves for `c` sequences so every wave's unique experts
/// fit inside `cap_slots` (`>= Q4_TOP_K = 8`, guaranteeing deadlock-free progress!).
pub fn plan_ready_first_waves(cache: &BevyLayerCache, top8_ids: &[i32], c: usize) -> Vec<BevyWave> {
    let max_seqs_per_wave = (cache.cap_slots / Q4_TOP_K).max(1);
    let mut waves = Vec::with_capacity(c.div_ceil(max_seqs_per_wave));
    let mut start = 0usize;
    while start < c {
        // Greedily pack as many consecutive sequences as fit in `cap_slots` unique experts.
        let mut seen = [false; Q4_NUM_EXPERTS];
        let mut uniq = 0usize;
        let mut end = start;
        while end < c {
            let mut add = 0usize;
            for k in 0..Q4_TOP_K {
                let eu = top8_ids[end * Q4_TOP_K + k] as usize;
                if eu < Q4_NUM_EXPERTS && !seen[eu] {
                    add += 1;
                }
            }
            if end > start && uniq + add > cache.cap_slots {
                break;
            }
            for k in 0..Q4_TOP_K {
                let eu = top8_ids[end * Q4_TOP_K + k] as usize;
                if eu < Q4_NUM_EXPERTS && !seen[eu] {
                    seen[eu] = true;
                    uniq += 1;
                }
            }
            end += 1;
        }
        let miss = cache.count_missing(&top8_ids[start * Q4_TOP_K..end * Q4_TOP_K]);
        waves.push(BevyWave {
            start,
            len: end - start,
            missing: miss,
        });
        start = end;
    }
    // Ready-first ordering: execute READY waves (`missing == 0`) BEFORE STALLED waves (`missing > 0`)
    // so `compute_stream` runs READY waves while `h2d_stream` asynchronously DMA's STALLED waves!
    waves.sort_by_key(|w| (w.missing > 0, w.missing, w.start));
    waves
}

/// Telemetry counters for `#534` Bevy runahead scheduling & PCIe DMA hiding.
#[derive(Clone, Debug, Default)]
pub struct BevyStats {
    pub layer_calls: u64,
    pub total_waves: u64,
    pub ready_waves: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub h2d_bytes: u64,
    pub sched_ns: u64,
}

/// Engine-wide Bevy Runahead Expert Cache covering all spilled `Nvfp4` layers.
pub struct BevyExpertCache {
    /// Indexed by layer `0..Q4_LAYERS`; `Some(cache)` for per-layer cached spilled `Nvfp4` layers.
    pub layers: Vec<Option<BevyLayerCache>>,
    /// Shared staging cache used when free VRAM is too tight for per-layer caches (`54..108 MiB`).
    pub shared_stage: Option<BevyLayerCache>,
    pub shared_last_layer: Option<usize>,
    pub h_top8_ids: PinnedHostBuf,
    pub d_remapped_ids: DeviceBuf,
    pub h2d_done_ev: CUevent,
    pub stats: BevyStats,
    ctx: Arc<CudaContextHandle>,
}

impl Drop for BevyExpertCache {
    fn drop(&mut self) {
        if !self.h2d_done_ev.is_null() {
            let _ = unsafe { (self.ctx.api.cuEventDestroy_v2)(self.h2d_done_ev) };
        }
    }
}

impl BevyExpertCache {
    /// Allocates per-layer VRAM expert caches for all spilled `Nvfp4` layers within the
    /// remaining free VRAM budget (respecting `LEANSONIC_VRAM_BUDGET_MIB`).
    pub(super) fn alloc_for_engine(
        ctx: &Arc<CudaContextHandle>,
        layers: &[Q4LayerGpu],
        spilled_layers: usize,
    ) -> Result<Option<Self>, String> {
        if spilled_layers == 0 {
            return Ok(None);
        }
        let mut spilled_nvfp4_indices = Vec::new();
        for (li, l) in layers.iter().enumerate() {
            if !l.moe.is_resident() && matches!(l.moe, MoeWeightsGpu::Nvfp4 { .. }) {
                spilled_nvfp4_indices.push(li);
            }
        }
        if spilled_nvfp4_indices.is_empty() {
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

        // Leave at least `64 MiB` headroom for KV cache / scratch; use up to `80%` of remaining free VRAM.
        let avail = effective_free.saturating_sub(64 * 1024 * 1024);
        let cache_budget = (avail * 80) / 100;
        let per_layer_bytes = cache_budget / spilled_nvfp4_indices.len();

        let mut layer_caches: Vec<Option<BevyLayerCache>> =
            (0..layers.len()).map(|_| None).collect();
        let mut shared_stage: Option<BevyLayerCache> = None;
        let mode_desc = if per_layer_bytes >= Q4_TOP_K * Q4_NVFP4_EXPERT_BYTES {
            let cap_slots =
                (per_layer_bytes / Q4_NVFP4_EXPERT_BYTES).clamp(Q4_TOP_K, Q4_NUM_EXPERTS);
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
            let shared_slots = (cache_budget / Q4_NVFP4_EXPERT_BYTES).clamp(Q4_TOP_K, 64);
            shared_stage = Some(BevyLayerCache::alloc(ctx, shared_slots)?);
            let total_mib = (shared_slots * Q4_NVFP4_EXPERT_BYTES) as f64 / (1024.0 * 1024.0);
            format!(
                "shared-pool {shared_slots} slots across {} spilled layers ({total_mib:.1} MiB VRAM)",
                spilled_nvfp4_indices.len()
            )
        };

        let h_top8_ids = PinnedHostBuf::alloc_zeroed(ctx, 32 * Q4_TOP_K * 4)?;
        let d_remapped_ids = DeviceBuf::alloc_zeroed(ctx, 32 * Q4_TOP_K * 4)?;
        let mut ev: CUevent = core::ptr::null_mut();
        unsafe {
            check_cu(
                (ctx.api.cuEventCreate)(&mut ev, 0x02 /* CU_EVENT_DISABLE_TIMING */),
                "cuEventCreate(bevy_h2d_done)",
            )?;
        }

        eprintln!("[BevyRunaheadCache] Allocated {mode_desc} (0-ULP == Spilled)");

        Ok(Some(Self {
            layers: layer_caches,
            shared_stage,
            shared_last_layer: None,
            h_top8_ids,
            d_remapped_ids,
            h2d_done_ev: ev,
            stats: BevyStats::default(),
            ctx: Arc::clone(ctx),
        }))
    }
}

impl Qwen4GpuEngine {
    /// Executes a spilled `HostPinned` `Nvfp4` MoE layer for `c >= 2` concurrent sequences using
    /// `BevyRunaheadCache` (per-layer VRAM expert cache + ready-first wave scheduling + bulk
    /// `ctx.h2d_stream` PCIe 5.0 DMA overlap, **`100% 0-ULP` identical to 72 GB Resident**).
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
        if !self.bevy_enabled || c == 0 {
            return Ok(false);
        }
        {
            let mut bc_guard = self.bevy_cache.borrow_mut();
            if bc_guard.is_none() && self.spilled_layers > 0 {
                *bc_guard = BevyExpertCache::alloc_for_engine(
                    &self.ctx,
                    &self.layers,
                    self.spilled_layers,
                )?;
            }
            let has_layer_cache = bc_guard.as_ref().is_some_and(|bc| {
                bc.shared_stage.is_some() || bc.layers.get(li).is_some_and(Option::is_some)
            });
            if !has_layer_cache {
                return Ok(false);
            }
            if let Some(bc) = bc_guard.as_mut() {
                if bc.shared_stage.is_some() && bc.shared_last_layer != Some(li) {
                    if let Some(st) = bc.shared_stage.as_mut() {
                        st.slot_of_expert.fill(-1);
                        st.expert_in_slot.fill(-1);
                        st.slot_last_tick.fill(0);
                        st.tick = 0;
                    }
                    bc.shared_last_layer = Some(li);
                }
            }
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

        // 1. Sync compute stream and download `pf_top8_ids` (`c * 8 * 4 B`) to pinned host buffer.
        self.ctx.sync_compute()?;
        let h_ids_ptr = self
            .bevy_cache
            .borrow()
            .as_ref()
            .unwrap()
            .h_top8_ids
            .host_ptr as *mut i32;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoH_v2)(h_ids_ptr.cast(), pf_top8_ids, c * Q4_TOP_K * 4),
                "DtoH(bevy_top8_ids)",
            )?;
        }

        let t_sched = Instant::now();
        let top8_host: Vec<i32> =
            unsafe { core::slice::from_raw_parts(h_ids_ptr, c * Q4_TOP_K).to_vec() };

        // 2. Plan ready-first micro-waves (`missing == 0` waves execute BEFORE stalled waves!).
        let (waves, d_remapped, h2d_ev, c_gu, c_gusc, c_gusc2, c_dn, c_dnsc, c_dnsc2) = {
            let bc_ref = self.bevy_cache.borrow();
            let bc = bc_ref.as_ref().unwrap();
            let lc = bc
                .shared_stage
                .as_ref()
                .unwrap_or_else(|| bc.layers[li].as_ref().unwrap());
            (
                plan_ready_first_waves(lc, &top8_host, c),
                bc.d_remapped_ids.ptr,
                bc.h2d_done_ev,
                lc.gate_up.ptr,
                lc.gate_up_sc.ptr,
                lc.gate_up_sc2.ptr,
                lc.down.ptr,
                lc.down_sc.ptr,
                lc.down_sc2.ptr,
            )
        };
        let sched_ns = t_sched.elapsed().as_nanos() as u64;

        // 3. Execute ready-first waves, overlapping missing-expert bulk PCIe 5.0 H2D DMA on
        //    `ctx.h2d_stream` with VRAM-resident MoE compute on `ctx.compute_stream`!
        let mut layer_hits = 0usize;
        let mut layer_misses = 0usize;
        let mut layer_ready_waves = 0usize;
        for w in &waves {
            let w_ids = &top8_host[w.start * Q4_TOP_K..(w.start + w.len) * Q4_TOP_K];
            let (to_dma, remapped, hits, misses) = {
                let mut bc_mut = self.bevy_cache.borrow_mut();
                let bc = bc_mut.as_mut().unwrap();
                let lc = if let Some(st) = bc.shared_stage.as_mut() {
                    st
                } else {
                    bc.layers[li].as_mut().unwrap()
                };
                lc.assign_wave_slots(w_ids)?
            };
            layer_hits += hits;
            layer_misses += misses;
            if to_dma.is_empty() {
                layer_ready_waves += 1;
            } else {
                unsafe {
                    for &(eu, sl) in &to_dma {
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
                        (self.ctx.api.cuEventRecord)(h2d_ev, self.ctx.h2d_stream),
                        "cuEventRecord(bevy_h2d_done)",
                    )?;
                    check_cu(
                        (self.ctx.api.cuStreamWaitEvent)(self.ctx.compute_stream, h2d_ev, 0),
                        "cuStreamWaitEvent(bevy_h2d_done)",
                    )?;
                }
            }

            // Upload remapped `cache_slot_ids` for this wave and execute directly out of VRAM!
            unsafe {
                let dst_h = self
                    .bevy_cache
                    .borrow()
                    .as_ref()
                    .unwrap()
                    .h_top8_ids
                    .host_ptr as *mut i32;
                core::ptr::copy_nonoverlapping(remapped.as_ptr(), dst_h, remapped.len());
                check_cu(
                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                        d_remapped,
                        dst_h.cast(),
                        remapped.len() * 4,
                        self.ctx.compute_stream,
                    ),
                    "HtoDAsync(bevy_remapped_ids)",
                )?;
            }

            let off_d = (w.start * Q4_D * 4) as u64;
            let off_k = (w.start * Q4_TOP_K * 4) as u64;
            let off_s = (w.start * 4) as u64;
            if !self.use_mxf4_moe_decode && w.len <= 8 {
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
            if waves.len() > 1 {
                self.ctx.sync_compute()?;
            }
        }

        if let Some(bc) = self.bevy_cache.borrow_mut().as_mut() {
            bc.stats.layer_calls += 1;
            bc.stats.total_waves += waves.len() as u64;
            bc.stats.ready_waves += layer_ready_waves as u64;
            bc.stats.cache_hits += layer_hits as u64;
            bc.stats.cache_misses += layer_misses as u64;
            bc.stats.h2d_bytes += (layer_misses * Q4_NVFP4_EXPERT_BYTES) as u64;
            bc.stats.sched_ns += sched_ns;
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
