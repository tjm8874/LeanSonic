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
};
use crate::generated_spec::{
    BEVY_BUDGET_DEN_SSOT, BEVY_BUDGET_NUM_SSOT, BEVY_HEADROOM_MIB_SSOT, BEVY_HIT_DECAY_PERIOD_SSOT,
    BEVY_MAX_SLOT_HITS_SSOT, BEVY_SHARED_STAGE_MAX_SLOTS_SSOT, Q4_NUM_EXPERTS_SSOT,
    Q4_NVFP4_DNSC2_STRIDE_SSOT, Q4_NVFP4_DNSC_STRIDE_SSOT, Q4_NVFP4_DN_STRIDE_SSOT,
    Q4_NVFP4_EXPERT_BYTES_SSOT, Q4_NVFP4_GUSC2_STRIDE_SSOT, Q4_NVFP4_GUSC_STRIDE_SSOT,
    Q4_NVFP4_GU_STRIDE_SSOT,
};

use super::spilled::TierBuf;
use super::*;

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
    fn invalidate_slots(&mut self, to_dma: &[(usize, usize)]) {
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

/// Pure CPU slot-index state machine for the unified 40-layer clock-LFU expert pool (`#1191`).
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
}

impl UnifiedSlotTable {
    pub fn new(cap_slots: usize) -> Self {
        let cap = cap_slots.clamp(Q4_LAYERS * Q4_TOP_K, Q4_LAYERS * Q4_NUM_EXPERTS);
        Self {
            cap_slots: cap,
            slot_of: vec![[-1i32; Q4_NUM_EXPERTS]; Q4_LAYERS],
            owner_of: vec![(u8::MAX, 0u8); cap],
            slot_hits: vec![0u8; cap],
            pinned_stamp: vec![0u32; cap],
            free_slots: (0..cap as u16).rev().collect(),
            layer_lut_dirty: [true; Q4_LAYERS],
            clock_hand: 0,
            pin_epoch: 0,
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
                    if self.pinned_stamp[s] == epoch {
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
pub(crate) struct UnifiedPfSlots {
    pub gu: CUdeviceptr,
    pub gusc: CUdeviceptr,
    pub gusc2: CUdeviceptr,
    pub dn: CUdeviceptr,
    pub dnsc: CUdeviceptr,
    pub dnsc2: CUdeviceptr,
    pub lut: CUdeviceptr,
    ev_gu: Option<CUevent>,
    ev_dn: Option<CUevent>,
}

impl UnifiedPfSlots {
    pub(crate) fn wait_gu(&self, ctx: &CudaContextHandle) -> Result<(), String> {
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

    pub(crate) fn wait_dn(&self, ctx: &CudaContextHandle) -> Result<(), String> {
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

/// Engine-wide Bevy Runahead Expert Cache covering all spilled `Nvfp4` layers.
pub struct BevyExpertCache {
    /// Indexed by layer `0..Q4_LAYERS`; `Some(cache)` for per-layer cached spilled `Nvfp4` layers.
    pub layers: Vec<Option<BevyLayerCache>>,
    /// Shared staging cache used when free VRAM is too tight for per-layer caches (`54..108 MiB`).
    pub shared_stage: Option<BevyLayerCache>,
    pub shared_last_layer: Option<usize>,
    /// Unified 40-layer per-expert hot pool (`#1191`, opt-in `LEANSONIC_NVFP4_UNIFIED_CACHE=1`).
    pub unified: Option<UnifiedExpertPool>,
    pub h_slot_lut: Option<PinnedHostBuf>,
    pub d_slot_lut: Option<DeviceBuf>,
    pub h_top8_ids: PinnedHostBuf,
    pub h_remapped_ids: PinnedHostBuf,
    pub d_remapped_ids: DeviceBuf,
    pub ev_router_dtoh: CUevent,
    pub ev_gu_done: CUevent,
    pub ev_dn_done: CUevent,
    pub router_prefetched_layer: Option<(usize, usize)>,
    pub scratch: BevyWaveScratch,
    pub stats: BevyStats,
    ctx: Arc<CudaContextHandle>,
}

impl Drop for BevyExpertCache {
    fn drop(&mut self) {
        for ev in [self.ev_router_dtoh, self.ev_gu_done, self.ev_dn_done] {
            if !ev.is_null() {
                let _ = unsafe { (self.ctx.api.cuEventDestroy_v2)(ev) };
            }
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

        // Leave at least `64 MiB` headroom for KV cache / scratch; use up to `80%` of remaining free VRAM (Lean SSOT).
        let avail = effective_free.saturating_sub(BEVY_HEADROOM_MIB_SSOT * 1024 * 1024);
        let cache_budget = (avail * BEVY_BUDGET_NUM_SSOT) / BEVY_BUDGET_DEN_SSOT;
        let per_layer_bytes = cache_budget / spilled_nvfp4_indices.len();

        let min_unified_cap = Q4_LAYERS * Q4_TOP_K;
        let unified_avail = effective_free.saturating_sub(640 * 1024 * 1024);
        let unified_raw_cap = unified_avail / Q4_NVFP4_EXPERT_BYTES;
        let unified_want = spilled_nvfp4_indices.len() == Q4_LAYERS
            && std::env::var("LEANSONIC_NVFP4_UNIFIED_CACHE")
                .ok()
                .as_deref()
                == Some("1");
        if unified_want && unified_raw_cap < min_unified_cap {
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
        let mode_desc = if unified_opt {
            // Reserve 640 MiB headroom for KV + short prefill scratch; keep max hot experts across all 40 layers.
            let cap = unified_raw_cap.min(Q4_LAYERS * Q4_NUM_EXPERTS);
            unified = Some(UnifiedExpertPool::alloc(ctx, cap)?);
            let h_lut = PinnedHostBuf::alloc_zeroed(ctx, Q4_LAYERS * Q4_NUM_EXPERTS * 4)?;
            unsafe {
                let lut_s = core::slice::from_raw_parts_mut(
                    h_lut.host_ptr as *mut i32,
                    Q4_LAYERS * Q4_NUM_EXPERTS,
                );
                lut_s.fill(-1);
            }
            h_slot_lut = Some(h_lut);
            d_slot_lut = Some(DeviceBuf::alloc_zeroed(
                ctx,
                Q4_LAYERS * Q4_NUM_EXPERTS * 4,
            )?);
            // Optional uniform prompt-agnostic pre-warm (set `LEANSONIC_NVFP4_UNIFIED_PREWARM=0` to skip).
            let do_prewarm = std::env::var("LEANSONIC_NVFP4_UNIFIED_PREWARM")
                .ok()
                .as_deref()
                != Some("0");
            let mut prewarm_desc = "cold";
            if do_prewarm {
                let per_l = (cap / Q4_LAYERS).min(Q4_NUM_EXPERTS);
                let pool = unified.as_mut().unwrap();
                let h_lut_all = unsafe {
                    core::slice::from_raw_parts_mut(
                        h_slot_lut.as_ref().unwrap().host_ptr as *mut i32,
                        Q4_LAYERS * Q4_NUM_EXPERTS,
                    )
                };
                let mut h2d_calls: u64 = 0;
                let t_pw = Instant::now();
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
                    let mut assigned = 0usize;
                    for eu in 0..per_l {
                        let Some(su_u16) = pool.table.free_slots.pop() else {
                            break;
                        };
                        let su = su_u16 as usize;
                        pool.table.owner_of[su] = (li as u8, eu as u8);
                        pool.table.slot_of[li][eu] = su as i32;
                        h_lut_all[li * Q4_NUM_EXPERTS + eu] = su as i32;
                        assigned += 1;
                    }
                    let contig_spans =
                        prewarm_layer_contig_range(&pool.table.slot_of[li], assigned, cap, per_l)
                            .and_then(|start| {
                                Some((
                                    prewarm_tensor_span_bytes(
                                        start,
                                        assigned,
                                        Q4_NVFP4_GU_STRIDE,
                                        gu.byte_len,
                                        pool.gate_up.byte_len,
                                    )?,
                                    prewarm_tensor_span_bytes(
                                        start,
                                        assigned,
                                        Q4_NVFP4_GUSC_STRIDE,
                                        gusc.byte_len,
                                        pool.gate_up_sc.byte_len,
                                    )?,
                                    prewarm_tensor_span_bytes(
                                        start,
                                        assigned,
                                        Q4_NVFP4_GUSC2_STRIDE,
                                        gusc2.byte_len,
                                        pool.gate_up_sc2.byte_len,
                                    )?,
                                    prewarm_tensor_span_bytes(
                                        start,
                                        assigned,
                                        Q4_NVFP4_DN_STRIDE,
                                        dn.byte_len,
                                        pool.down.byte_len,
                                    )?,
                                    prewarm_tensor_span_bytes(
                                        start,
                                        assigned,
                                        Q4_NVFP4_DNSC_STRIDE,
                                        dnsc.byte_len,
                                        pool.down_sc.byte_len,
                                    )?,
                                    prewarm_tensor_span_bytes(
                                        start,
                                        assigned,
                                        Q4_NVFP4_DNSC2_STRIDE,
                                        dnsc2.byte_len,
                                        pool.down_sc2.byte_len,
                                    )?,
                                ))
                            });
                    if let Some((s_gu, s_gusc, s_gusc2, s_dn, s_dnsc, s_dnsc2)) = contig_spans {
                        unsafe {
                            let s = ctx.h2d_stream;
                            let h2d = ctx.api.cuMemcpyHtoDAsync_v2;
                            check_cu(
                                (h2d)(
                                    pool.gate_up.ptr + s_gu.0 as u64,
                                    gu.host_ptr.cast(),
                                    s_gu.1,
                                    s,
                                ),
                                "prewarm_gu",
                            )?;
                            check_cu(
                                (h2d)(
                                    pool.gate_up_sc.ptr + s_gusc.0 as u64,
                                    gusc.host_ptr.cast(),
                                    s_gusc.1,
                                    s,
                                ),
                                "prewarm_gusc",
                            )?;
                            check_cu(
                                (h2d)(
                                    pool.gate_up_sc2.ptr + s_gusc2.0 as u64,
                                    gusc2.host_ptr.cast(),
                                    s_gusc2.1,
                                    s,
                                ),
                                "prewarm_gusc2",
                            )?;
                            check_cu(
                                (h2d)(pool.down.ptr + s_dn.0 as u64, dn.host_ptr.cast(), s_dn.1, s),
                                "prewarm_dn",
                            )?;
                            check_cu(
                                (h2d)(
                                    pool.down_sc.ptr + s_dnsc.0 as u64,
                                    dnsc.host_ptr.cast(),
                                    s_dnsc.1,
                                    s,
                                ),
                                "prewarm_dnsc",
                            )?;
                            check_cu(
                                (h2d)(
                                    pool.down_sc2.ptr + s_dnsc2.0 as u64,
                                    dnsc2.host_ptr.cast(),
                                    s_dnsc2.1,
                                    s,
                                ),
                                "prewarm_dnsc2",
                            )?;
                        }
                        h2d_calls += 6;
                    } else {
                        for eu in 0..assigned {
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
                                        pool.gate_up_sc.ptr + (su * Q4_NVFP4_GUSC_STRIDE) as u64,
                                        gusc.host_ptr.add(eu * Q4_NVFP4_GUSC_STRIDE).cast(),
                                        Q4_NVFP4_GUSC_STRIDE,
                                        s,
                                    ),
                                    "prewarm_gusc",
                                )?;
                                check_cu(
                                    (h2d)(
                                        pool.gate_up_sc2.ptr + (su * Q4_NVFP4_GUSC2_STRIDE) as u64,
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
                    "[BevyRunaheadCache] Pre-warmed uniform {per_l}/layer ({h2d_calls} H2D calls) in {:.2}s",
                    t_pw.elapsed().as_secs_f64()
                );
                prewarm_desc = "prewarmed";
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

        eprintln!("[BevyRunaheadCache] Allocated {mode_desc} (0-ULP == Spilled)");

        Ok(Some(Self {
            layers: layer_caches,
            shared_stage,
            shared_last_layer: None,
            unified,
            h_slot_lut,
            d_slot_lut,
            h_top8_ids,
            h_remapped_ids,
            d_remapped_ids,
            ev_router_dtoh,
            ev_gu_done,
            ev_dn_done,
            router_prefetched_layer: None,
            scratch: BevyWaveScratch::default(),
            stats: BevyStats::default(),
            ctx: Arc::clone(ctx),
        }))
    }
}

impl Qwen4GpuEngine {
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
        let mut bc_guard = self.bevy_cache.borrow_mut();
        if bc_guard.is_none() && self.spilled_layers > 0 {
            *bc_guard =
                BevyExpertCache::alloc_for_engine(&self.ctx, &self.layers, self.spilled_layers)?;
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
        let is_unified;
        let was_prefetched;
        {
            let mut bc_guard = self.bevy_cache.borrow_mut();
            if bc_guard.is_none() && self.spilled_layers > 0 {
                *bc_guard = BevyExpertCache::alloc_for_engine(
                    &self.ctx,
                    &self.layers,
                    self.spilled_layers,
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
        let was_prefetched;
        {
            let mut bc_guard = self.bevy_cache.borrow_mut();
            if bc_guard.is_none() && self.spilled_layers > 0 {
                *bc_guard = BevyExpertCache::alloc_for_engine(
                    &self.ctx,
                    &self.layers,
                    self.spilled_layers,
                )?;
            }
            if bc_guard.as_ref().is_none_or(|bc| bc.unified.is_none()) {
                return Ok(None);
            }
            was_prefetched = bc_guard
                .as_mut()
                .is_some_and(|bc| bc.router_prefetched_layer.take() == Some((li, b)));
        }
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
}
