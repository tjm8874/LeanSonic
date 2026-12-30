#![allow(unused_imports)]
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
use crate::generated_low_ir::{
    bevy_clamp_cap_slots_ir, bevy_lru_victim_score_ir, bevy_prewarm_contig_ok_ir,
    bevy_top8_slice_valid_ir, bevy_valid_expert_id_ir, bevy_wave_fits_ir,
    q4_promo_beats_victim_1664_ir, q4_promo_decay_freq_1664_ir, q4_promo_hit_freq_1664_ir,
};
use crate::generated_spec::{
    BEVY_BUDGET_DEN_SSOT, BEVY_BUDGET_NUM_SSOT, BEVY_HEADROOM_MIB_SSOT, BEVY_HIT_DECAY_PERIOD_SSOT,
    BEVY_MAX_SLOT_HITS_SSOT, BEVY_SHARED_STAGE_MAX_SLOTS_SSOT,
    Q4_DUAL_LUT_LAYER_STRIDE_BYTES_1664_SSOT, Q4_DUAL_LUT_MAX_B_1664_SSOT,
    Q4_DUAL_LUT_WINDOW_BUF_BYTES_1664_SSOT, Q4_NUM_EXPERTS_SSOT, Q4_NVFP4_DNSC2_STRIDE_SSOT,
    Q4_NVFP4_DNSC_STRIDE_SSOT, Q4_NVFP4_DN_STRIDE_SSOT, Q4_NVFP4_EXPERT_BYTES_SSOT,
    Q4_NVFP4_GUSC2_STRIDE_SSOT, Q4_NVFP4_GUSC_STRIDE_SSOT, Q4_NVFP4_GU_STRIDE_SSOT,
    Q4_PROMO_MAX_SWAPS_PER_WINDOW_1664_SSOT, Q4_PROMO_PREWARM_INIT_FREQ_1664_SSOT,
    Q4_SLOT_FREE_OWNER_1664_SSOT, Q4_SLOT_IN_FLIGHT_OWNER_1664_SSOT,
};

const Q4_LAYERS: usize = crate::generated_spec::Q4_LAYERS_1336_SSOT;
const Q4_TOP_K: usize = crate::generated_spec::Q4_TOP_K_SSOT;

/// Number of routed MoE experts per layer in `Qwen4-35B-A3B` (Lean SSOT).
pub const Q4_NUM_EXPERTS: usize = Q4_NUM_EXPERTS_SSOT;

/// Byte strides of one `Qwen4-35B-A3B NVFP4` MoE expert across its 6 contiguous tensors (Lean SSOT).
pub const Q4_NVFP4_GU_STRIDE: usize = Q4_NVFP4_GU_STRIDE_SSOT; // 1,048,576 B (1.0 MiB)
pub const Q4_NVFP4_GUSC_STRIDE: usize = Q4_NVFP4_GUSC_STRIDE_SSOT; // 131,072 B (128 KiB)
pub const Q4_NVFP4_GUSC2_STRIDE: usize = Q4_NVFP4_GUSC2_STRIDE_SSOT; // 8 B (2 x F32)
pub const Q4_NVFP4_DN_STRIDE: usize = Q4_NVFP4_DN_STRIDE_SSOT; // 524,288 B (512 KiB)
pub const Q4_NVFP4_DNSC_STRIDE: usize = Q4_NVFP4_DNSC_STRIDE_SSOT; // 65,536 B (64 KiB)
pub const Q4_NVFP4_DNSC2_STRIDE: usize = Q4_NVFP4_DNSC2_STRIDE_SSOT; // 4 B (1 x F32)
pub const Q4_NVFP4_EXPERT_BYTES: usize = Q4_NVFP4_EXPERT_BYTES_SSOT; // 1,769,484 B (~1.69 MiB)

#[cfg(test)]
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
    pub slot_hits: Vec<u16>,
    pub tick: u64,
}

impl BevyLayerCache {
    pub fn alloc(ctx: &Arc<CudaContextHandle>, cap_slots: usize) -> Result<Self, String> {
        let cap = bevy_clamp_cap_slots_ir(cap_slots as u64) as usize;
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
            slot_hits: vec![0u16; cap],
            tick: 0,
        })
    }

    /// Counts how many unique experts in `req` are NOT currently resident in this layer's VRAM cache.
    pub fn count_missing(&self, req: &[i32]) -> usize {
        let mut seen = [false; Q4_NUM_EXPERTS];
        let mut miss = 0usize;
        for &e in req {
            if bevy_valid_expert_id_ir(e >= 0, e as u64) {
                let eu = e as usize;
                if !seen[eu] {
                    seen[eu] = true;
                    if self.slot_of_expert[eu] < 0 {
                        miss += 1;
                    }
                }
            }
        }
        miss
    }
}

/// Reusable scratch buffers for Bevy wave planning and slot assignment (`#1222`).
#[derive(Clone, Debug, Default)]
pub struct BevyWaveScratch {
    pub unique_needed: Vec<usize>,
    pub missing: Vec<usize>,
    pub to_dma: Vec<(usize, usize)>,
    pub remapped: Vec<i32>,
    pub waves: Vec<BevyWave>,
}

impl BevyLayerCache {
    /// Zero-alloc variant of [`Self::assign_wave_slots`] reusing `scratch` (`#1222`).
    pub fn assign_wave_slots_into(
        &mut self,
        wave_ids: &[i32],
        scratch: &mut BevyWaveScratch,
    ) -> Result<(usize, usize), String> {
        self.tick += 1;
        let cur_tick = self.tick;

        let mut pinned = [false; Q4_NUM_EXPERTS];
        scratch.unique_needed.clear();
        for &e in wave_ids {
            if !bevy_valid_expert_id_ir(e >= 0, e as u64) {
                return Err(format!("Bevy invalid expert id {e}"));
            }
            let eu = e as usize;
            if !pinned[eu] {
                pinned[eu] = true;
                scratch.unique_needed.push(eu);
            }
        }
        if !bevy_wave_fits_ir(scratch.unique_needed.len() as u64, 0, self.cap_slots as u64) {
            return Err(format!(
                "Bevy wave unique experts {} > cap_slots {}",
                scratch.unique_needed.len(),
                self.cap_slots
            ));
        }

        if cur_tick.is_multiple_of(BEVY_HIT_DECAY_PERIOD_SSOT) {
            for h in &mut self.slot_hits {
                *h >>= 1;
            }
        }
        let mut hits = 0usize;
        scratch.missing.clear();
        for &eu in &scratch.unique_needed {
            let sl = self.slot_of_expert[eu];
            if sl >= 0 {
                let su = sl as usize;
                self.slot_last_tick[su] = cur_tick;
                self.slot_hits[su] = self.slot_hits[su]
                    .saturating_add(1)
                    .min(BEVY_MAX_SLOT_HITS_SSOT);
                hits += 1;
            } else {
                scratch.missing.push(eu);
            }
        }

        scratch.to_dma.clear();
        for &eu in &scratch.missing {
            let mut best_slot = None;
            let mut best_score = u64::MAX;
            for sl in 0..self.cap_slots {
                let occ = self.expert_in_slot[sl];
                if occ < 0 {
                    best_slot = Some(sl);
                    break;
                }
                if !pinned[occ as usize] {
                    let score = bevy_lru_victim_score_ir(
                        self.slot_last_tick[sl],
                        self.slot_hits[sl] as u64,
                    );
                    if score < best_score {
                        best_score = score;
                        best_slot = Some(sl);
                    }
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
            self.slot_hits[sl] = 1;
            scratch.to_dma.push((eu, sl));
        }

        scratch.remapped.clear();
        for &e in wave_ids {
            scratch
                .remapped
                .push(i32::from(self.slot_of_expert[e as usize]));
        }
        Ok((hits, scratch.missing.len()))
    }

    /// Invalidates slots whose H2D DMA failed so subsequent waves never treat stale bytes as hits (`#1220`).
    pub fn invalidate_slots(&mut self, to_dma: &[(usize, usize)]) {
        for &(eu, sl) in to_dma {
            if sl < self.cap_slots && self.expert_in_slot[sl] == eu as i16 {
                self.expert_in_slot[sl] = -1;
                self.slot_hits[sl] = 0;
            }
            if eu < Q4_NUM_EXPERTS && self.slot_of_expert[eu] == sl as i16 {
                self.slot_of_expert[eu] = -1;
            }
        }
    }
}

/// Self-balancing wave descriptor `(start_seq, len_seq, missing_experts)` for Bevy runahead.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BevyWave {
    pub start: usize,
    pub len: usize,
    pub missing: usize,
}

/// Fail-closed ready-first micro-wave planner (`#1056`): validates `top8_ids.len() >= c * Q4_TOP_K`
/// and every expert ID in `[0, Q4_NUM_EXPERTS)` via Lean 4 `LowRustIR` (consistent with
/// [`BevyLayerCache::assign_wave_slots`]) before packing waves within `cap_slots`.
pub fn plan_ready_first_waves_checked(
    slot_of_expert: &[i16; Q4_NUM_EXPERTS],
    cap_slots: usize,
    top8_ids: &[i32],
    c: usize,
) -> Result<Vec<BevyWave>, String> {
    if !bevy_top8_slice_valid_ir(top8_ids.len() as u64, c as u64) {
        return Err(format!(
            "Bevy top8_ids len {} < c * Q4_TOP_K ({})",
            top8_ids.len(),
            c.saturating_mul(Q4_TOP_K)
        ));
    }
    let eff_cap = bevy_clamp_cap_slots_ir(cap_slots as u64) as usize;
    for &e in &top8_ids[..c * Q4_TOP_K] {
        if !bevy_valid_expert_id_ir(e >= 0, e as u64) {
            return Err(format!("Bevy invalid expert id {e}"));
        }
    }
    let max_seqs_per_wave = (eff_cap / Q4_TOP_K).max(1);
    let mut waves = Vec::with_capacity(c.div_ceil(max_seqs_per_wave));
    let mut start = 0usize;
    while start < c {
        let mut seen = [false; Q4_NUM_EXPERTS];
        let mut uniq = 0usize;
        let mut end = start;
        while end < c {
            let mut add = 0usize;
            for k in 0..Q4_TOP_K {
                let eu = top8_ids[end * Q4_TOP_K + k] as usize;
                if !seen[eu] {
                    add += 1;
                }
            }
            if end > start && !bevy_wave_fits_ir(uniq as u64, add as u64, eff_cap as u64) {
                break;
            }
            for k in 0..Q4_TOP_K {
                let eu = top8_ids[end * Q4_TOP_K + k] as usize;
                if !seen[eu] {
                    seen[eu] = true;
                    uniq += 1;
                }
            }
            end += 1;
        }
        let mut miss_seen = [false; Q4_NUM_EXPERTS];
        let mut miss = 0usize;
        for &e in &top8_ids[start * Q4_TOP_K..end * Q4_TOP_K] {
            let eu = e as usize;
            if !miss_seen[eu] {
                miss_seen[eu] = true;
                if slot_of_expert[eu] < 0 {
                    miss += 1;
                }
            }
        }
        waves.push(BevyWave {
            start,
            len: end - start,
            missing: miss,
        });
        start = end;
    }
    waves.sort_by_key(|w| (w.missing > 0, w.missing, w.start));
    Ok(waves)
}

/// Plans ready-first contiguous micro-waves for `c` sequences so every wave's unique experts
/// fit inside `cap_slots` (`>= Q4_TOP_K = 8`, guaranteeing deadlock-free progress!).
pub fn plan_ready_first_waves(cache: &BevyLayerCache, top8_ids: &[i32], c: usize) -> Vec<BevyWave> {
    if !bevy_top8_slice_valid_ir(top8_ids.len() as u64, c as u64) {
        return Vec::new();
    }
    if let Ok(waves) =
        plan_ready_first_waves_checked(&cache.slot_of_expert, cache.cap_slots, top8_ids, c)
    {
        return waves;
    }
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
                let e = top8_ids[end * Q4_TOP_K + k];
                if bevy_valid_expert_id_ir(e >= 0, e as u64) && !seen[e as usize] {
                    add += 1;
                }
            }
            if end > start && !bevy_wave_fits_ir(uniq as u64, add as u64, cache.cap_slots as u64) {
                break;
            }
            for k in 0..Q4_TOP_K {
                let e = top8_ids[end * Q4_TOP_K + k];
                if bevy_valid_expert_id_ir(e >= 0, e as u64) && !seen[e as usize] {
                    seen[e as usize] = true;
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

/// Telemetry counters for `#534` Bevy runahead scheduling & `#1664` async hot-expert promotion.
#[derive(Clone, Debug, Default)]
pub struct BevyStats {
    pub layer_calls: u64,
    pub total_waves: u64,
    pub ready_waves: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub h2d_bytes: u64,
    pub sched_ns: u64,
    pub async_promotions: u64,
    pub async_retired: u64,
    pub zero_copy_fallbacks: u64,
}

/// Pure CPU slot-index state machine for the unified 40-layer clock-LFU expert pool (`#1191`, `#1664`).
pub struct UnifiedSlotTable {
    pub cap_slots: usize,
    pub slot_of: Vec<[i32; Q4_NUM_EXPERTS]>,
    pub owner_of: Vec<(u8, u8)>,
    pub slot_hits: Vec<u8>,
    pub pinned_stamp: Vec<u32>,
    pub free_slots: Vec<u16>,
    pub layer_lut_dirty: [bool; Q4_LAYERS],
    pub clock_hand: usize,
    pub pin_epoch: u32,
    pub freq: Vec<[u16; Q4_NUM_EXPERTS]>,
    pub in_flight_promos: Vec<(u8, u8, u16)>,
}

impl UnifiedSlotTable {
    pub fn new(cap_slots: usize) -> Self {
        let cap = cap_slots.clamp(Q4_LAYERS * Q4_TOP_K, Q4_LAYERS * Q4_NUM_EXPERTS);
        Self {
            cap_slots: cap,
            slot_of: vec![[-1i32; Q4_NUM_EXPERTS]; Q4_LAYERS],
            owner_of: vec![(Q4_SLOT_FREE_OWNER_1664_SSOT, 0u8); cap],
            slot_hits: vec![0u8; cap],
            pinned_stamp: vec![0u32; cap],
            free_slots: (0..cap as u16).rev().collect(),
            layer_lut_dirty: [true; Q4_LAYERS],
            clock_hand: 0,
            pin_epoch: 0,
            freq: vec![[0u16; Q4_NUM_EXPERTS]; Q4_LAYERS],
            in_flight_promos: Vec::with_capacity(Q4_PROMO_MAX_SWAPS_PER_WINDOW_1664_SSOT),
        }
    }

    /// Returns whether layer `li`'s LUT requires upload when `need_lut` is true without clearing it (`#1220`).
    #[inline]
    pub fn peek_layer_lut_dirty(&self, li: usize, need_lut: bool) -> bool {
        need_lut && self.layer_lut_dirty[li]
    }

    /// Clears `layer_lut_dirty[li]` only after the H2D LUT upload succeeds (`#1220`).
    #[inline]
    pub fn clear_layer_lut_dirty(&mut self, li: usize) {
        self.layer_lut_dirty[li] = false;
    }

    /// Invalidates slots whose H2D DMA failed and marks `layer_lut_dirty[li]` true (`#1220`).
    pub fn invalidate_layer_slots(
        &mut self,
        li: usize,
        to_dma: &[(usize, usize)],
        lut_all: &mut [i32],
    ) {
        for &(eu, su) in to_dma {
            if su < self.cap_slots && self.owner_of[su] == (li as u8, eu as u8) {
                self.owner_of[su] = (u8::MAX, 0u8);
                self.slot_hits[su] = 0;
                self.pinned_stamp[su] = 0;
                self.free_slots.push(su as u16);
            }
            if li < Q4_LAYERS && eu < Q4_NUM_EXPERTS && self.slot_of[li][eu] == su as i32 {
                self.slot_of[li][eu] = -1;
                if let Some(cell) = lut_all.get_mut(li * Q4_NUM_EXPERTS + eu) {
                    *cell = -1;
                }
            }
        }
        if li < Q4_LAYERS {
            self.layer_lut_dirty[li] = true;
        }
    }

    /// Zero-alloc variant of [`Self::assign_layer_wave`] reusing `scratch` (`#1222`).
    /// Pass `fill_remapped = false` when GPU kernels resolve slots via `slot_lut` (`#1219`).
    pub fn assign_layer_wave_into(
        &mut self,
        li: usize,
        top8_ids: &[i32],
        lut_all: &mut [i32],
        fill_remapped: bool,
        scratch: &mut BevyWaveScratch,
    ) -> Result<(usize, usize), String> {
        if li >= Q4_LAYERS {
            return Err(format!("UnifiedExpertPool layer {li} >= {Q4_LAYERS}"));
        }
        if lut_all.len() < Q4_LAYERS * Q4_NUM_EXPERTS {
            return Err(format!(
                "UnifiedExpertPool lut_all len {} < {}",
                lut_all.len(),
                Q4_LAYERS * Q4_NUM_EXPERTS
            ));
        }
        // Validate every expert ID before mutating `pin_epoch`, `pinned_stamp`, or `slot_hits` (`#1220`).
        for &e in top8_ids {
            if !bevy_valid_expert_id_ir(e >= 0, e as u64) {
                return Err(format!("UnifiedExpertPool invalid expert id {e}"));
            }
        }
        self.pin_epoch = self.pin_epoch.wrapping_add(1);
        if self.pin_epoch == 0 {
            self.pinned_stamp.fill(0);
            self.pin_epoch = 1;
        }
        let epoch = self.pin_epoch;
        let mut seen = [false; Q4_NUM_EXPERTS];
        let mut hits = 0usize;
        scratch.missing.clear();
        for &e in top8_ids {
            let eu = e as usize;
            if seen[eu] {
                continue;
            }
            seen[eu] = true;
            let sl = self.slot_of[li][eu];
            if sl >= 0 {
                let su = sl as usize;
                self.pinned_stamp[su] = epoch;
                self.slot_hits[su] = self.slot_hits[su].saturating_add(1).min(3);
                hits += 1;
            } else {
                scratch.missing.push(eu);
            }
        }
        scratch.to_dma.clear();
        let cap = self.cap_slots;
        for &eu in &scratch.missing {
            let su = if let Some(s) = self.free_slots.pop() {
                s as usize
            } else {
                let mut chosen = None;
                // Guaranteed termination: `unique <= 256 < cap` and `slot_hits <= 3`.
                for _ in 0..(cap * 5) {
                    let s = self.clock_hand;
                    self.clock_hand += 1;
                    if self.clock_hand == cap {
                        self.clock_hand = 0;
                    }
                    if self.pinned_stamp[s] == epoch
                        || self.owner_of[s].0 == Q4_SLOT_IN_FLIGHT_OWNER_1664_SSOT
                    {
                        continue;
                    }
                    if self.slot_hits[s] > 0 {
                        self.slot_hits[s] -= 1;
                    } else {
                        chosen = Some(s);
                        break;
                    }
                }
                chosen.ok_or("UnifiedExpertPool clock eviction failed")?
            };
            let (old_l, old_e) = self.owner_of[su];
            if (old_l as usize) < Q4_LAYERS {
                self.slot_of[old_l as usize][old_e as usize] = -1;
                lut_all[old_l as usize * Q4_NUM_EXPERTS + old_e as usize] = -1;
                self.layer_lut_dirty[old_l as usize] = true;
            }
            self.owner_of[su] = (li as u8, eu as u8);
            self.slot_of[li][eu] = su as i32;
            lut_all[li * Q4_NUM_EXPERTS + eu] = su as i32;
            self.layer_lut_dirty[li] = true;
            self.pinned_stamp[su] = epoch;
            self.slot_hits[su] = 1;
            scratch.to_dma.push((eu, su));
        }
        if fill_remapped {
            let base = li * Q4_NUM_EXPERTS;
            scratch.remapped.clear();
            for &e in top8_ids {
                scratch.remapped.push(lut_all[base + e as usize]);
            }
        }
        Ok((hits, scratch.to_dma.len()))
    }

    /// Issue `#1664` Phase A (Phase 2 Retire): publishes completed background `ctx.h2d_stream`
    /// promotions into `slot_of` / `lut_all` after `cuEventQuery(ev_promo_done) == CUDA_SUCCESS`.
    pub fn retire_inflight_promotions_1664(&mut self, lut_all: &mut [i32]) -> usize {
        if self.in_flight_promos.is_empty() || lut_all.len() < Q4_LAYERS * Q4_NUM_EXPERTS {
            return 0;
        }
        let mut retired = 0usize;
        for (nl, ne, su_u16) in self.in_flight_promos.drain(..) {
            let (li, eu, su) = (nl as usize, ne as usize, su_u16 as usize);
            if li < Q4_LAYERS
                && eu < Q4_NUM_EXPERTS
                && su < self.cap_slots
                && self.owner_of[su].0 == Q4_SLOT_IN_FLIGHT_OWNER_1664_SSOT
                && self.slot_of[li][eu] < 0
            {
                self.owner_of[su] = (nl, ne);
                self.slot_of[li][eu] = su as i32;
                lut_all[li * Q4_NUM_EXPERTS + eu] = su as i32;
                self.slot_hits[su] = 2;
                self.layer_lut_dirty[li] = true;
                retired += 1;
            }
        }
        retired
    }

    /// Fail-closed rollback if background H2D DMA submission fails: returns in-flight slots to `free_slots`.
    pub fn rollback_inflight_promotions_1664(&mut self) {
        for (_, _, su_u16) in self.in_flight_promos.drain(..) {
            let su = su_u16 as usize;
            if su < self.cap_slots && self.owner_of[su].0 == Q4_SLOT_IN_FLIGHT_OWNER_1664_SSOT {
                self.owner_of[su] = (Q4_SLOT_FREE_OWNER_1664_SSOT, 0);
                self.slot_hits[su] = 0;
                self.pinned_stamp[su] = 0;
                self.free_slots.push(su_u16);
            }
        }
    }

    /// Issue `#1664` Phase A: updates `0.85x`-decayed frequencies ONLY over accepted rows
    /// `0..n_accepted_rows` (ignoring rejected draft rows!) and plans up to `N_swap <= 16`
    /// two-phase non-aliasing victim unmaps for background `ctx.h2d_stream` promotion.
    pub fn record_accepted_window_and_plan_promotions_1664(
        &mut self,
        window_top8_all: &[i32],
        b_stride: usize,
        n_accepted_rows: usize,
        allow_new_batch: bool,
        lut_all: &mut [i32],
        out_batch: &mut Vec<(u8, u8, u16)>,
    ) -> (u64, u64) {
        out_batch.clear();
        let rows = n_accepted_rows.min(b_stride);
        if rows == 0
            || lut_all.len() < Q4_LAYERS * Q4_NUM_EXPERTS
            || window_top8_all.len() < Q4_LAYERS * b_stride * Q4_TOP_K
        {
            return (0, 0);
        }
        self.pin_epoch = self.pin_epoch.wrapping_add(1);
        if self.pin_epoch == 0 {
            self.pinned_stamp.fill(0);
            self.pin_epoch = 1;
        }
        let epoch = self.pin_epoch;

        for layer_freq in &mut self.freq {
            for f in layer_freq.iter_mut() {
                *f = q4_promo_decay_freq_1664_ir(*f as u64) as u16;
            }
        }

        let mut win_hits = 0u64;
        let mut win_misses = 0u64;
        let mut missing_cands: Vec<(u16, u8, u8)> = Vec::new();
        let layer_words = b_stride * Q4_TOP_K;
        let active_words = rows * Q4_TOP_K;

        for li in 0..Q4_LAYERS {
            let mut counts = [0u16; Q4_NUM_EXPERTS];
            let mut touched: [u8; 128] = [0; 128];
            let mut n_touched = 0usize;
            let slice = &window_top8_all[li * layer_words..li * layer_words + active_words];
            for &e in slice {
                if bevy_valid_expert_id_ir(e >= 0, e as u64) {
                    let eu = e as usize;
                    if counts[eu] == 0 && n_touched < touched.len() {
                        touched[n_touched] = eu as u8;
                        n_touched += 1;
                    }
                    counts[eu] = counts[eu].saturating_add(1);
                }
            }
            for &eu_u8 in &touched[..n_touched] {
                let eu = eu_u8 as usize;
                let cnt = counts[eu];
                let new_f = q4_promo_hit_freq_1664_ir(self.freq[li][eu] as u64, cnt as u64) as u16;
                self.freq[li][eu] = new_f;
                let sl = self.slot_of[li][eu];
                if sl >= 0 {
                    let su = sl as usize;
                    self.pinned_stamp[su] = epoch;
                    self.slot_hits[su] = self.slot_hits[su].saturating_add(1).min(3);
                    win_hits += 1;
                } else {
                    win_misses += 1;
                    if allow_new_batch
                        && self.in_flight_promos.is_empty()
                        && !self
                            .in_flight_promos
                            .iter()
                            .any(|&(pl, pe, _)| pl == li as u8 && pe == eu_u8)
                    {
                        missing_cands.push((new_f, li as u8, eu_u8));
                    }
                }
            }
        }

        if !allow_new_batch || !self.in_flight_promos.is_empty() || missing_cands.is_empty() {
            return (win_hits, win_misses);
        }

        missing_cands
            .sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        let cap = self.cap_slots;
        let probe_span = cap.min(64);
        for &(cand_freq, nl, ne) in missing_cands
            .iter()
            .take(Q4_PROMO_MAX_SWAPS_PER_WINDOW_1664_SSOT)
        {
            if let Some(s_free) = self.free_slots.pop() {
                let su = s_free as usize;
                self.owner_of[su] = (Q4_SLOT_IN_FLIGHT_OWNER_1664_SSOT, 0);
                self.pinned_stamp[su] = epoch;
                self.in_flight_promos.push((nl, ne, s_free));
                out_batch.push((nl, ne, s_free));
                continue;
            }
            let mut best_slot: Option<(usize, u16)> = None;
            let mut eligible_checked = 0usize;
            for _ in 0..cap {
                let s = self.clock_hand;
                self.clock_hand += 1;
                if self.clock_hand >= cap {
                    self.clock_hand = 0;
                }
                if self.pinned_stamp[s] == epoch {
                    continue;
                }
                let (ol, oe) = self.owner_of[s];
                if (ol as usize) >= Q4_LAYERS {
                    continue;
                }
                let vf = self.freq[ol as usize][oe as usize];
                if best_slot.is_none_or(|(_, bvf)| vf < bvf) {
                    best_slot = Some((s, vf));
                    if vf == 0 {
                        break;
                    }
                }
                eligible_checked += 1;
                if eligible_checked >= probe_span {
                    break;
                }
            }
            let Some((su, victim_freq)) = best_slot else {
                break;
            };
            if !q4_promo_beats_victim_1664_ir(cand_freq as u64, victim_freq as u64) {
                break;
            }
            let (old_l, old_e) = self.owner_of[su];
            if (old_l as usize) < Q4_LAYERS {
                self.slot_of[old_l as usize][old_e as usize] = -1;
                lut_all[old_l as usize * Q4_NUM_EXPERTS + old_e as usize] = -1;
                self.layer_lut_dirty[old_l as usize] = true;
            }
            self.owner_of[su] = (Q4_SLOT_IN_FLIGHT_OWNER_1664_SSOT, 0);
            self.pinned_stamp[su] = epoch;
            self.in_flight_promos.push((nl, ne, su as u16));
            out_batch.push((nl, ne, su as u16));
        }
        (win_hits, win_misses)
    }

    #[cfg(test)]
    pub fn assign_layer_wave(
        &mut self,
        li: usize,
        top8_ids: &[i32],
        lut_all: &mut [i32],
    ) -> Result<WaveSlotAssignment, String> {
        let mut scratch = BevyWaveScratch::default();
        let (hits, misses) =
            self.assign_layer_wave_into(li, top8_ids, lut_all, true, &mut scratch)?;
        Ok((scratch.to_dma, scratch.remapped, hits, misses))
    }
}

/// Unified 40-layer per-expert VRAM cache pool with O(1) clock-LFU eviction (`#1191`).
/// Avoids hoarding dead cold experts in fixed whole-layer VRAM assignments on 16 GB GPUs while
/// keeping `100% 0-ULP` parity via `d_slot_lut` (for `b >= 2` grouped MXFP4 / prefill) and
/// `d_remapped_ids` (for `b == 1` solo and FP32-exact MoE paths).
pub struct UnifiedExpertPool {
    pub gate_up: DeviceBuf,
    pub gate_up_sc: DeviceBuf,
    pub gate_up_sc2: DeviceBuf,
    pub down: DeviceBuf,
    pub down_sc: DeviceBuf,
    pub down_sc2: DeviceBuf,
    pub table: UnifiedSlotTable,
}

impl UnifiedExpertPool {
    pub fn alloc(ctx: &Arc<CudaContextHandle>, cap_slots: usize) -> Result<Self, String> {
        let table = UnifiedSlotTable::new(cap_slots);
        let cap = table.cap_slots;
        Ok(Self {
            gate_up: DeviceBuf::alloc_zeroed(ctx, cap * Q4_NVFP4_GU_STRIDE)?,
            gate_up_sc: DeviceBuf::alloc_zeroed(ctx, cap * Q4_NVFP4_GUSC_STRIDE)?,
            gate_up_sc2: DeviceBuf::alloc_zeroed(ctx, cap * Q4_NVFP4_GUSC2_STRIDE)?,
            down: DeviceBuf::alloc_zeroed(ctx, cap * Q4_NVFP4_DN_STRIDE)?,
            down_sc: DeviceBuf::alloc_zeroed(ctx, cap * Q4_NVFP4_DNSC_STRIDE)?,
            down_sc2: DeviceBuf::alloc_zeroed(ctx, cap * Q4_NVFP4_DNSC2_STRIDE)?,
            table,
        })
    }
}

/// Handle returned by [`Qwen4GpuEngine::prepare_unified_pf_slots`] for zero-extra-code `0-ULP`
/// short prefill (`b < 128`) against the unified 40-layer NVFP4 cache (`#1191`).
#[derive(Clone, Copy)]
pub struct UnifiedPfSlots {
    pub gu: CUdeviceptr,
    pub gusc: CUdeviceptr,
    pub gusc2: CUdeviceptr,
    pub dn: CUdeviceptr,
    pub dnsc: CUdeviceptr,
    pub dnsc2: CUdeviceptr,
    pub lut: CUdeviceptr,
    pub ev_gu: Option<CUevent>,
    pub ev_dn: Option<CUevent>,
}

impl UnifiedPfSlots {
    pub fn wait_gu(&self, ctx: &CudaContextHandle) -> Result<(), String> {
        if let Some(ev) = self.ev_gu {
            unsafe {
                check_cu(
                    (ctx.api.cuStreamWaitEvent)(ctx.compute_stream, ev, 0),
                    "cuStreamWaitEvent(unified_pf_gu)",
                )?;
            }
        }
        Ok(())
    }

    pub fn wait_dn(&self, ctx: &CudaContextHandle) -> Result<(), String> {
        if let Some(ev) = self.ev_dn {
            unsafe {
                check_cu(
                    (ctx.api.cuStreamWaitEvent)(ctx.compute_stream, ev, 0),
                    "cuStreamWaitEvent(unified_pf_dn)",
                )?;
            }
        }
        Ok(())
    }
}
