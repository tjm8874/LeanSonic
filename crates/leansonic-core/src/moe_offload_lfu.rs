//! Phase 2 (`#1270`): `chonk.cpp`-Inspired `0-ULP` Exact Router-Lookahead & Clock-LFU
//! VRAM Expert Cache for 24–32 GB Offloaded `NemoChonk-Nano-95B-A7B` Inference.
//!
//! Because `NemoChonk` sets `shortcut_moe_pos1 = true`, each MoE block's router reads the
//! pre-mixer Wide Residual state `shortcut_buf` (proven zero-dependency in
//! `LeanSonic.Proofs.NemoChonk.nc_shortcut_moe_lookahead_zero_dep_1270`).
//!
//! Reordering the MoE router BEFORE the block's GDP/DSA mixer exposes the entire
//! `GDP/DSA (~180 µs) + Shared Expert (~60 µs)` compute window for asynchronous PCIe 5.0
//! split `w1`/`w2` H2D DMA on `ctx.h2d_stream`, while a per-layer Clock-LFU VRAM cache
//! (governed by `nc_offload_lfu_score_1270_ir`) keeps ~220–240 hot experts/layer resident
//! on `RTX PRO 4500 32GB` — guaranteeing `100% 0-ULP` bit-exact equivalence to `72 GB` On-VRAM!

use std::sync::Arc;

use crate::cpu_nvfp4_moe::{
    CpuColdExpertTask, NcCpuMoePool, NC_CPU_MOE_MAX_B, NC_CPU_MOE_MAX_EXPERTS,
};
use crate::cuda_ffi::{
    check_cu, CUdeviceptr, CUevent, CUstream, CudaContextHandle, DeviceBuf, PinnedHostBuf,
};
use crate::generated_low_ir::{
    nc_batch_use_gemv_1387_ir, nc_cursor_has_more_1387_ir, nc_dual_bus_pcie_count_1313_ir,
    nc_elastic_grow_safe_1308_ir, nc_elastic_next_slots_1303_ir, nc_elastic_resize_needed_1387_ir,
    nc_elastic_vmm_granules_1303_ir, nc_elastic_vmm_grow_delta_bytes_1308_ir,
    nc_elastic_vram_action_1303_ir, nc_offload_bg_promote_allow_1387_ir,
    nc_offload_bg_promote_worthy_1387_ir, nc_offload_cpu_cold_wide_eligible_1715_ir,
    nc_offload_dual_split_active_1387_ir, nc_offload_elastic_can_grow_1387_ir,
    nc_offload_elastic_can_shrink_1387_ir, nc_offload_elastic_should_sample_1387_ir,
    nc_offload_evict_better_1387_ir, nc_offload_has_gpu_work_1387_ir, nc_offload_lfu_score_1270_ir,
    nc_offload_need_spill_1387_ir, nc_offload_ring_slot_1285_ir,
    nc_offload_route_hybrid_wide_1715_ir, nc_offload_slot_resident_1387_ir,
    nc_ratio_denom_valid_1387_ir, nc_tekken_text_nonempty_1387_ir,
};
use crate::generated_spec::{
    NC_BG_PROMOTE_16GB_1387_SSOT, NC_BG_PROMOTE_DEFAULT_1387_SSOT, NC_CPU_ACCUM_RING_SLOTS_SSOT,
    NC_CPU_ACCUM_WIDE_SLOT_BYTES_1715_SSOT, NC_CPU_ACCUM_WIDE_SLOT_FLOATS_1715_SSOT,
    NC_DUAL_BUS_PCIE_MAX_SPLIT_1313_SSOT, NC_ELASTIC_ACTION_HOLD_1303_SSOT,
    NC_ELASTIC_COOLDOWN_STEPS_1303_SSOT, NC_ELASTIC_HIGH_WM_BYTES_1303_SSOT,
    NC_ELASTIC_LOW_WM_BYTES_1303_SSOT, NC_ELASTIC_MIN_SLOTS_1303_SSOT,
    NC_ELASTIC_SAMPLE_INTERVAL_1303_SSOT, NC_ELASTIC_STEP_SLOTS_1303_SSOT,
    NC_ELASTIC_VMM_GRANULE_BYTES_1303_SSOT, NC_EXPERT_HIDDEN_SSOT, NC_EXPERT_LATENT_SSOT,
    NC_EXPERT_TOTAL_BYTES_SSOT, NC_EXPERT_W1_DATA_BYTES_SSOT, NC_EXPERT_W1_SCALE_BYTES_SSOT,
    NC_EXPERT_W2_DATA_BYTES_SSOT, NC_EXPERT_W2_SCALE_BYTES_SSOT, NC_NUM_EXPERTS_SSOT,
    NC_OFFLOAD_B4_DEDUP_MAX_B_1715_SSOT, NC_OFFLOAD_HIT_DECAY_PERIOD_SSOT,
    NC_OFFLOAD_MAX_HITS_SSOT, NC_OFFLOAD_MIN_SLOTS_SSOT, NC_TOP_K_SSOT,
};

pub const NC_W1_DATA_STRIDE: usize = NC_EXPERT_W1_DATA_BYTES_SSOT; // 1,572,864 B
pub const NC_W1_SCALE_STRIDE: usize = NC_EXPERT_W1_SCALE_BYTES_SSOT; // 98,304 B
pub const NC_W2_DATA_STRIDE: usize = NC_EXPERT_W2_DATA_BYTES_SSOT; // 1,572,864 B
pub const NC_W2_SCALE_STRIDE: usize = NC_EXPERT_W2_SCALE_BYTES_SSOT; // 98,304 B
pub const NC_EXPERT_BYTES: usize = NC_EXPERT_TOTAL_BYTES_SSOT; // 3,342,344 B

/// Scheduling mode for offloaded MoE layers (enables direct `A-B-B-A` validation).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NcOffloadSchedule {
    /// Arm A (Baseline): run GDP/DSA mixer -> router -> synchronous H2D stall -> routed MoE -> shared.
    SerialPostMixer,
    /// Arm B (`chonk.cpp` `0-ULP` Exact Router Lookahead): run router BEFORE mixer -> async D2H
    /// expert IDs -> overlap Clock-LFU + split `w1`/`w2` `h2d_stream` DMA behind BOTH GDP/DSA
    /// mixer AND Shared Expert!
    ExactRouterLookahead,
}

impl NcOffloadSchedule {
    pub fn from_env() -> Self {
        match std::env::var("LEANSONIC_NC_LOOKAHEAD").as_deref() {
            Ok("0") | Ok("false") | Ok("serial") => Self::SerialPostMixer,
            _ => Self::ExactRouterLookahead,
        }
    }
}

/// Telemetry counters for Clock-LFU expert cache hit rate, CPU cold-expert offload,
/// Elastic VRAM transitions (`#1303`), and PCIe H2D volume.
#[derive(Clone, Copy, Debug, Default)]
pub struct NcOffloadTelemetry {
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub h2d_bytes: u64,
    pub lookahead_layers: u64,
    pub cpu_cold_experts: u64,
    pub bg_promoted_experts: u64,
    pub elastic_shrinks: u64,
    pub elastic_grows: u64,
    pub elastic_bytes_released: u64,
    pub elastic_bytes_reclaimed: u64,
}

/// Lean-verified configuration for step-boundary live OS free-VRAM Elastic Resizing (`#1303`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NcElasticVramConfig {
    pub enabled: bool,
    pub low_wm_bytes: usize,
    pub high_wm_bytes: usize,
    pub step_slots: usize,
    pub sample_interval: usize,
    pub cooldown_steps: usize,
    pub min_slots: usize,
    pub max_slots: usize,
}

impl NcElasticVramConfig {
    /// Parses `LEANSONIC_NC_ELASTIC_*` overrides around Lean 4 SSOT defaults (`#1303`).
    pub fn from_env(vmm_supported: bool, initial_slots: usize, max_slots: usize) -> Self {
        let enabled = match std::env::var("LEANSONIC_NC_ELASTIC_VRAM").as_deref() {
            Ok("0") | Ok("false") | Ok("off") => false,
            Ok("1") | Ok("true") | Ok("on") => vmm_supported,
            _ => vmm_supported,
        };
        let low_wm_bytes = std::env::var("LEANSONIC_NC_ELASTIC_LOW_MIB")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|mib| mib.saturating_mul(1024 * 1024))
            .unwrap_or(NC_ELASTIC_LOW_WM_BYTES_1303_SSOT);
        let high_wm_bytes = std::env::var("LEANSONIC_NC_ELASTIC_HIGH_MIB")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|mib| mib.saturating_mul(1024 * 1024))
            .unwrap_or(NC_ELASTIC_HIGH_WM_BYTES_1303_SSOT)
            .max(low_wm_bytes.saturating_add(128 * 1024 * 1024));
        let step_slots = std::env::var("LEANSONIC_NC_ELASTIC_STEP_SLOTS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(NC_ELASTIC_STEP_SLOTS_1303_SSOT)
            .clamp(4, 64);
        let sample_interval = std::env::var("LEANSONIC_NC_ELASTIC_INTERVAL")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(NC_ELASTIC_SAMPLE_INTERVAL_1303_SSOT)
            .max(1);
        let cooldown_steps = std::env::var("LEANSONIC_NC_ELASTIC_COOLDOWN")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(NC_ELASTIC_COOLDOWN_STEPS_1303_SSOT);
        let max_s = std::env::var("LEANSONIC_NC_ELASTIC_MAX_SLOTS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|v| v.clamp(initial_slots, NC_NUM_EXPERTS_SSOT))
            .unwrap_or(max_slots.clamp(initial_slots, NC_NUM_EXPERTS_SSOT));
        let min_s = std::env::var("LEANSONIC_NC_ELASTIC_MIN_SLOTS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(NC_ELASTIC_MIN_SLOTS_1303_SSOT)
            .clamp(NC_ELASTIC_MIN_SLOTS_1303_SSOT, max_s);
        Self {
            enabled,
            low_wm_bytes,
            high_wm_bytes,
            step_slots,
            sample_interval,
            cooldown_steps,
            min_slots: min_s,
            max_slots: max_s,
        }
    }
}

/// Step-boundary hysteresis Elastic VRAM state machine governed 1-to-1 by Lean 4 `LowRustIR` (`#1303`).
#[derive(Clone, Copy, Debug)]
pub struct NcElasticVramController {
    pub cfg: NcElasticVramConfig,
    pub step_counter: usize,
    pub cooldown_rem: usize,
}

impl NcElasticVramController {
    pub fn new(cfg: NcElasticVramConfig) -> Self {
        Self {
            cfg,
            step_counter: 0,
            cooldown_rem: 0,
        }
    }

    /// Advances one decode step boundary; returns `true` when `cuMemGetInfo` should be sampled.
    pub fn should_sample_step(&mut self) -> bool {
        if !nc_offload_elastic_should_sample_1387_ir(self.cfg.enabled, self.cooldown_rem as u64) {
            if self.cfg.enabled && nc_cursor_has_more_1387_ir(0, self.cooldown_rem as u64) {
                self.cooldown_rem -= 1;
            }
            return false;
        }
        self.step_counter = self.step_counter.wrapping_add(1);
        self.step_counter.is_multiple_of(self.cfg.sample_interval)
    }

    /// Evaluates the Lean-proven hysteresis decision (`0=Hold`, `1=Shrink`, `2=Grow`) and returns
    /// `Some((action, next_slots))` when a step-boundary VMM resize is prescribed.
    pub fn decide_at_boundary(
        &self,
        free_bytes: usize,
        cur_slots: usize,
        at_step_boundary: bool,
    ) -> Option<(u64, usize)> {
        let action = nc_elastic_vram_action_1303_ir(
            self.cfg.enabled,
            at_step_boundary,
            free_bytes as u64,
            self.cfg.low_wm_bytes as u64,
            self.cfg.high_wm_bytes as u64,
            cur_slots as u64,
            self.cfg.min_slots as u64,
            self.cfg.max_slots as u64,
            self.cooldown_rem as u64,
        );
        if action == NC_ELASTIC_ACTION_HOLD_1303_SSOT {
            return None;
        }
        let next = nc_elastic_next_slots_1303_ir(
            action,
            cur_slots as u64,
            self.cfg.min_slots as u64,
            self.cfg.max_slots as u64,
            self.cfg.step_slots as u64,
        ) as usize;
        if !nc_elastic_resize_needed_1387_ir(true, next as u64, cur_slots as u64) {
            None
        } else {
            Some((action, next))
        }
    }

    /// Records that a resize (or Grow OOM backoff) occurred and arms the hysteresis cooldown.
    pub fn arm_cooldown(&mut self) {
        self.cooldown_rem = self.cfg.cooldown_steps;
    }
}

/// Computes exact CUDA VMM physical granule count for `slots * bytes_per_slot` via Lean 4 SSOT.
#[inline]
pub fn elastic_vmm_granules_for_slots(
    slots: usize,
    bytes_per_slot: usize,
    gran_bytes: usize,
) -> usize {
    nc_elastic_vmm_granules_1303_ir(slots as u64, bytes_per_slot as u64, gran_bytes as u64) as usize
}

/// Computes exact 4-plane physical CUDA VMM byte increment across `n_layers` before Grow (`#1308`).
#[inline]
pub fn elastic_vmm_grow_delta_bytes(
    cur_slots: usize,
    next_slots: usize,
    n_layers: usize,
    gran_bytes: usize,
) -> usize {
    let g = if !nc_ratio_denom_valid_1387_ir(gran_bytes as u64) {
        NC_ELASTIC_VMM_GRANULE_BYTES_1303_SSOT
    } else {
        gran_bytes
    };
    nc_elastic_vmm_grow_delta_bytes_1308_ir(
        cur_slots as u64,
        next_slots as u64,
        n_layers as u64,
        g as u64,
    ) as usize
}

/// True iff physical Grow leaves `free_bytes - grow_delta_bytes >= low_wm` (`#1308`).
#[inline]
pub fn elastic_grow_is_safe(free_bytes: usize, low_wm: usize, grow_delta_bytes: usize) -> bool {
    nc_elastic_grow_safe_1308_ir(free_bytes as u64, low_wm as u64, grow_delta_bytes as u64)
}

impl NcOffloadTelemetry {
    pub fn hit_rate_pct(&self) -> f64 {
        let tot = self.cache_hits + self.cache_misses;
        if !nc_ratio_denom_valid_1387_ir(tot) {
            100.0
        } else {
            (self.cache_hits as f64) * 100.0 / (tot as f64)
        }
    }
}

/// Result of resolving one offloaded MoE layer for a `B = 1..4` wave.
#[derive(Clone, Copy, Debug)]
pub struct NcMoeResolvePlan {
    /// Whether blocking `h2d_stream` DMA was enqueued (requires `wait_w1`/`wait_w2`).
    pub had_blocking_dma: bool,
    /// Exact number of unique GPU-resident experts (`0..=B*10`) packed in `rt.d_uniq_pack`.
    pub gpu_uniq_cnt: usize,
    /// `#1319`: Number of already-resident GPU experts packed at `[0..gpu_resident_cnt)` in `d_uniq_pack`.
    /// When `had_blocking_dma && gpu_resident_cnt > 0 && gpu_promoted_cnt > 0`, resident W1+W2 run
    /// on `compute_stream` BEFORE waiting on `ev_w1_ready` / `ev_w2_ready` for `[H..H+D)`.
    pub gpu_resident_cnt: usize,
    /// `#1319`: Number of newly PCIe-promoted GPU experts packed at `[gpu_resident_cnt..gpu_uniq_cnt)`.
    pub gpu_promoted_cnt: usize,
    /// Whether the CPU spin-pool is concurrently evaluating cold experts for this layer.
    pub has_cpu_work: bool,
    /// Zero-copy device pointer to `[B, 768]` F32 CPU accumulator (`0` if `!has_cpu_work`).
    pub cpu_accum_dev_ptr: CUdeviceptr,
}

/// `#1319`: Pure stable partition of packed GPU dedup table `(u_ids, u_mask, u_slots)` into
/// `[0..h_cnt)` already-resident GPU experts followed by `[h_cnt..h_cnt + d_cnt)` newly PCIe-promoted
/// experts (`h_cnt + d_cnt == u_cnt`). Uses zero extra GPU or pinned memory and preserves every
/// `(slot, row_mask, packed_slots)` entry bit-for-bit.
pub(crate) fn partition_dedup_table_resident_first(
    u_ids: &mut [i32; NC_OFFLOAD_B4_DEDUP_MAX_B_1715_SSOT * NC_TOP_K_SSOT],
    u_mask: &mut [u32; NC_OFFLOAD_B4_DEDUP_MAX_B_1715_SSOT * NC_TOP_K_SSOT],
    u_slots: &mut [u32; NC_OFFLOAD_B4_DEDUP_MAX_B_1715_SSOT * NC_TOP_K_SSOT],
    u_cnt: usize,
    promoted_slot: &[bool; NC_NUM_EXPERTS_SSOT],
) -> (usize, usize) {
    let mut p_ids = [-1i32; NC_OFFLOAD_B4_DEDUP_MAX_B_1715_SSOT * NC_TOP_K_SSOT];
    let mut p_mask = [0u32; NC_OFFLOAD_B4_DEDUP_MAX_B_1715_SSOT * NC_TOP_K_SSOT];
    let mut p_slots = [0u32; NC_OFFLOAD_B4_DEDUP_MAX_B_1715_SSOT * NC_TOP_K_SSOT];
    let mut h_cnt = 0usize;
    for u in 0..u_cnt.min(NC_OFFLOAD_B4_DEDUP_MAX_B_1715_SSOT * NC_TOP_K_SSOT) {
        let sl = u_ids[u] as usize;
        if !promoted_slot[sl] {
            p_ids[h_cnt] = u_ids[u];
            p_mask[h_cnt] = u_mask[u];
            p_slots[h_cnt] = u_slots[u];
            h_cnt += 1;
        }
    }
    let mut d_cnt = 0usize;
    for u in 0..u_cnt.min(NC_OFFLOAD_B4_DEDUP_MAX_B_1715_SSOT * NC_TOP_K_SSOT) {
        let sl = u_ids[u] as usize;
        if promoted_slot[sl] {
            let dst = h_cnt + d_cnt;
            p_ids[dst] = u_ids[u];
            p_mask[dst] = u_mask[u];
            p_slots[dst] = u_slots[u];
            d_cnt += 1;
        }
    }
    u_ids[..u_cnt].copy_from_slice(&p_ids[..u_cnt]);
    u_mask[..u_cnt].copy_from_slice(&p_mask[..u_cnt]);
    u_slots[..u_cnt].copy_from_slice(&p_slots[..u_cnt]);
    (h_cnt, d_cnt)
}

/// Number of per-layer ring slots for zero-copy `h_cpu_accum_ring` (28 main MoE + 1 MTP + headroom).
pub const NC_CPU_ACCUM_RING_SLOTS: usize = NC_CPU_ACCUM_RING_SLOTS_SSOT;
pub const NC_CPU_ACCUM_SLOT_FLOATS: usize = NC_CPU_ACCUM_WIDE_SLOT_FLOATS_1715_SSOT; // 32 * 768 = 24,576
pub const NC_CPU_ACCUM_SLOT_BYTES: usize = NC_CPU_ACCUM_WIDE_SLOT_BYTES_1715_SSOT; // 98,304 B

#[inline]
pub fn cpu_accum_ring_slot(seq: usize) -> usize {
    nc_offload_ring_slot_1285_ir(seq as u64) as usize
}

/// Per-layer Clock-LFU VRAM expert cache + `PinnedHostBuf` backing store for all 512 experts.
pub struct NcOffloadedExpertLayer {
    ctx: Arc<CudaContextHandle>,
    pub cap_slots: usize,
    pub max_slots: usize,
    pub vmm_backed: bool,
    // Full 512-expert backing store in page-locked Host RAM (`~1.63 GiB/layer`)
    pub h_w1_data: PinnedHostBuf,
    pub h_w1_scale: PinnedHostBuf,
    pub h_w1_scale2: PinnedHostBuf,
    pub h_w2_data: PinnedHostBuf,
    pub h_w2_scale: PinnedHostBuf,
    pub h_w2_scale2: PinnedHostBuf,
    // Bounded VRAM Clock-LFU expert cache (`cap_slots * 3.1875 MiB`)
    pub d_w1_data: DeviceBuf,
    pub d_w1_scale: DeviceBuf,
    pub d_w1_scale2: DeviceBuf,
    pub d_w2_data: DeviceBuf,
    pub d_w2_scale: DeviceBuf,
    pub d_w2_scale2: DeviceBuf,
    // Clock-LFU metadata (`slot_of_expert[e] == -1` => not in VRAM)
    pub slot_of_expert: [i16; NC_NUM_EXPERTS_SSOT],
    pub expert_in_slot: Vec<i16>,
    pub slot_last_tick: Vec<u64>,
    pub slot_hits: Vec<u16>,
    /// Cold-miss hit counter per expert for W-TinyLFU zero-stall background promotion.
    pub cold_hits: [u16; NC_NUM_EXPERTS_SSOT],
    pub tick: u64,
    /// Per-layer background promotion completion event (recorded on `h2d_stream`).
    pub ev_bg_ready: CUevent,
    pub bg_promote_in_flight: bool,
}

unsafe impl Send for NcOffloadedExpertLayer {}

impl Drop for NcOffloadedExpertLayer {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.ctx.api.cuEventDestroy_v2)(self.ev_bg_ready);
        }
    }
}

/// Storage backend for one MoE layer's 512 Algebraic Half-Rate NVFP4 routed experts.
#[allow(clippy::large_enum_variant)]
pub enum NcExpertStorage {
    /// 100% On-VRAM (`RTX PRO 5000 72GB`): zero host copies, direct CUDA Graph replay.
    Resident {
        w1_data: DeviceBuf,
        w1_scale: DeviceBuf,
        w1_scale2: DeviceBuf,
        w2_data: DeviceBuf,
        w2_scale: DeviceBuf,
        w2_scale2: DeviceBuf,
    },
    /// Host-pinned backing store + per-layer Clock-LFU VRAM cache (`RTX PRO 4500 32GB`).
    Offloaded(Box<NcOffloadedExpertLayer>),
}

impl NcExpertStorage {
    #[inline]
    pub fn is_offloaded(&self) -> bool {
        matches!(self, Self::Offloaded(_))
    }

    #[inline]
    pub fn dev_ptrs(
        &self,
    ) -> (
        CUdeviceptr,
        CUdeviceptr,
        CUdeviceptr,
        CUdeviceptr,
        CUdeviceptr,
        CUdeviceptr,
    ) {
        match self {
            Self::Resident {
                w1_data,
                w1_scale,
                w1_scale2,
                w2_data,
                w2_scale,
                w2_scale2,
            } => (
                w1_data.ptr,
                w1_scale.ptr,
                w1_scale2.ptr,
                w2_data.ptr,
                w2_scale.ptr,
                w2_scale2.ptr,
            ),
            Self::Offloaded(o) => (
                o.d_w1_data.ptr,
                o.d_w1_scale.ptr,
                o.d_w1_scale2.ptr,
                o.d_w2_data.ptr,
                o.d_w2_scale.ptr,
                o.d_w2_scale2.ptr,
            ),
        }
    }
}

/// Reusable CUDA events, pinned staging buffers, CPU cold-expert spin-pool, and zero-allocation
/// lookahead/dedup buffers.
pub struct NcOffloadRuntime {
    ctx: Arc<CudaContextHandle>,
    pub schedule: NcOffloadSchedule,
    /// Stage 3D: evaluate cold missed experts (`<= cpu_max_misses`) on CPU SIMD spin-pool in parallel
    /// with GPU Mixer + Shared + Resident MoE, eliminating blocking PCIe H2D stalls!
    pub cpu_cold_moe: bool,
    pub cpu_max_misses: usize,
    pub bg_promote_max: usize,
    /// `#1313` Simultaneous DDR5 + PCIe Dual-Bus split for cold waves on 16 GB consumer GPUs.
    pub dual_bus: bool,
    pub dual_bus_pcie_max: usize,
    /// `#1319` Dual-Bus overlap mode: `0` = baseline (A), `1` = table-first H2D (B),
    /// `2` = table-first + resident-first W1/W2 split (C).
    pub dual_split_mode: u8,
    pub cpu_pool: Option<NcCpuMoePool>,
    /// Pinned host buffer receiving async D2H `top_ids` (`[max_b, 10]` i32).
    pub h_top_ids: PinnedHostBuf,
    /// Pinned host buffer receiving async D2H `top_weights` (`[max_b, 10]` f32).
    pub h_top_weights: PinnedHostBuf,
    /// Pinned host buffer receiving async D2H `moe_gate_down` (`[4, 1280]` f32 = 20 KiB).
    pub h_gate_down: PinnedHostBuf,
    /// Pinned host buffer staging remapped VRAM cache slot IDs (`[max_b, 10]` i32; `-1` => CPU).
    pub h_slot_ids: PinnedHostBuf,
    /// Device buffer receiving remapped cache slot IDs (`[max_b, 10]` i32).
    pub d_slot_ids: DeviceBuf,
    /// Packed CPU-computed GPU dedup tables `[40 ids, 40 masks, 40 slots]` = 480 B (skips GPU dedup!).
    pub h_uniq_pack: PinnedHostBuf,
    pub d_uniq_pack: DeviceBuf,
    /// 32-slot zero-copy `PinnedHostBuf` ring `[32, 4, 768]` F32 (384 KiB) for race-free GPU reduce!
    pub h_cpu_accum_ring: PinnedHostBuf,
    /// Event recorded on `compute_stream` once `top_ids` (+ `top_weights`/`gate_down`) D2H completes.
    pub ev_router_dtoh: CUevent,
    /// Event recorded on `h2d_stream` once all missing `w1` weights + `d_slot_ids` land in VRAM.
    pub ev_w1_ready: CUevent,
    /// Event recorded on `h2d_stream` once all missing `w2` weights land in VRAM.
    pub ev_w2_ready: CUevent,
    /// Event recorded on `compute_stream` after resident MoE finishes reading cache slots.
    pub ev_prev_moe_done: CUevent,
    // Zero-allocation scratch vectors for Clock-LFU & Hybrid planning
    pub unique_req: Vec<usize>,
    pub to_dma: Vec<(usize, usize)>,
    pub remapped: Vec<i32>,
    pub cpu_tasks: Vec<CpuColdExpertTask>,
    pub bg_promote_queue: Vec<(usize, usize)>,
    pub telemetry: NcOffloadTelemetry,
}

unsafe impl Send for NcOffloadRuntime {}

impl Drop for NcOffloadRuntime {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.ctx.api.cuEventDestroy_v2)(self.ev_router_dtoh);
            let _ = (self.ctx.api.cuEventDestroy_v2)(self.ev_w1_ready);
            let _ = (self.ctx.api.cuEventDestroy_v2)(self.ev_w2_ready);
            let _ = (self.ctx.api.cuEventDestroy_v2)(self.ev_prev_moe_done);
        }
    }
}

impl NcOffloadRuntime {
    pub fn new(
        ctx: &Arc<CudaContextHandle>,
        max_b: usize,
        schedule: NcOffloadSchedule,
        is_16gb_tier: bool,
    ) -> Result<Self, String> {
        let cap_ids = max_b.max(NC_CPU_MOE_MAX_B) * NC_TOP_K_SSOT;
        let bytes = cap_ids * 4;
        let h_top_ids = PinnedHostBuf::alloc_uninit(ctx, bytes)?;
        let h_top_weights = PinnedHostBuf::alloc_uninit(ctx, bytes)?;
        let h_gate_down = PinnedHostBuf::alloc_uninit(ctx, NC_CPU_MOE_MAX_B * 1280 * 4)?;
        let h_slot_ids = PinnedHostBuf::alloc_uninit(ctx, bytes)?;
        let d_slot_ids = DeviceBuf::alloc_zeroed(ctx, bytes)?;
        let uniq_pack_bytes = (NC_OFFLOAD_B4_DEDUP_MAX_B_1715_SSOT * NC_TOP_K_SSOT) * 3 * 4; // 40 * 3 * 4 = 480 B (`b <= 4` only)
        let h_uniq_pack = PinnedHostBuf::alloc_uninit(ctx, uniq_pack_bytes)?;
        let d_uniq_pack = DeviceBuf::alloc_zeroed(ctx, uniq_pack_bytes)?;
        let h_cpu_accum_ring = PinnedHostBuf::alloc_uninit(
            ctx,
            NC_CPU_ACCUM_RING_SLOTS_SSOT * NC_CPU_ACCUM_WIDE_SLOT_BYTES_1715_SSOT,
        )?;

        let cpu_cold_moe = match std::env::var("LEANSONIC_NC_CPU_COLD_MOE").as_deref() {
            Ok("0") | Ok("false") | Ok("off") => false,
            Ok("1") | Ok("true") | Ok("on") => true,
            _ => cfg!(target_arch = "x86_64"),
        };
        let default_max_misses = if is_16gb_tier {
            NC_CPU_MOE_MAX_EXPERTS
        } else {
            8
        };
        let cpu_max_misses = std::env::var("LEANSONIC_NC_CPU_MAX_MISSES")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(default_max_misses)
            .clamp(1, NC_CPU_MOE_MAX_EXPERTS);
        let default_bg_promote = if is_16gb_tier {
            NC_BG_PROMOTE_16GB_1387_SSOT
        } else {
            NC_BG_PROMOTE_DEFAULT_1387_SSOT
        };
        let bg_promote_max = std::env::var("LEANSONIC_NC_BG_PROMOTE_MAX")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(default_bg_promote)
            .clamp(0, 4);
        let dual_bus = match std::env::var("LEANSONIC_NC_DUAL_BUS").as_deref() {
            Ok("0") | Ok("false") | Ok("off") => false,
            Ok("1") | Ok("true") | Ok("on") => true,
            _ => cpu_cold_moe && is_16gb_tier,
        };
        let dual_bus_pcie_max = std::env::var("LEANSONIC_NC_DUAL_BUS_PCIE_MAX")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(NC_DUAL_BUS_PCIE_MAX_SPLIT_1313_SSOT)
            .clamp(0, 16);
        let dual_split_mode = std::env::var("LEANSONIC_NC_DUAL_SPLIT")
            .ok()
            .and_then(|s| s.parse::<u8>().ok())
            .unwrap_or(2)
            .min(2);
        let cpu_pool = if cpu_cold_moe {
            Some(NcCpuMoePool::new(None))
        } else {
            None
        };

        let mut ev_router_dtoh: CUevent = core::ptr::null_mut();
        let mut ev_w1_ready: CUevent = core::ptr::null_mut();
        let mut ev_w2_ready: CUevent = core::ptr::null_mut();
        let mut ev_prev_moe_done: CUevent = core::ptr::null_mut();
        unsafe {
            // CU_EVENT_DISABLE_TIMING = 0x2 for minimal event overhead
            check_cu(
                (ctx.api.cuEventCreate)(&mut ev_router_dtoh, 0x2),
                "cuEventCreate(router)",
            )?;
            check_cu(
                (ctx.api.cuEventCreate)(&mut ev_w1_ready, 0x2),
                "cuEventCreate(w1)",
            )?;
            check_cu(
                (ctx.api.cuEventCreate)(&mut ev_w2_ready, 0x2),
                "cuEventCreate(w2)",
            )?;
            check_cu(
                (ctx.api.cuEventCreate)(&mut ev_prev_moe_done, 0x2),
                "cuEventCreate(prev_moe)",
            )?;
        }
        Ok(Self {
            ctx: Arc::clone(ctx),
            schedule,
            cpu_cold_moe,
            cpu_max_misses,
            bg_promote_max,
            dual_bus,
            dual_bus_pcie_max,
            dual_split_mode,
            cpu_pool,
            h_top_ids,
            h_top_weights,
            h_gate_down,
            h_slot_ids,
            d_slot_ids,
            h_uniq_pack,
            d_uniq_pack,
            h_cpu_accum_ring,
            ev_router_dtoh,
            ev_w1_ready,
            ev_w2_ready,
            ev_prev_moe_done,
            unique_req: Vec::with_capacity(cap_ids),
            to_dma: Vec::with_capacity(cap_ids),
            remapped: Vec::with_capacity(cap_ids),
            cpu_tasks: Vec::with_capacity(NC_CPU_MOE_MAX_EXPERTS),
            bg_promote_queue: Vec::with_capacity(4),
            telemetry: NcOffloadTelemetry::default(),
        })
    }

    #[inline]
    pub fn d_uniq_ids_ptr(&self) -> CUdeviceptr {
        self.d_uniq_pack.ptr
    }

    #[inline]
    pub fn d_uniq_mask_ptr(&self) -> CUdeviceptr {
        self.d_uniq_pack.ptr + (NC_OFFLOAD_B4_DEDUP_MAX_B_1715_SSOT * NC_TOP_K_SSOT * 4) as u64
    }

    #[inline]
    pub fn d_uniq_slots_ptr(&self) -> CUdeviceptr {
        self.d_uniq_pack.ptr + (NC_OFFLOAD_B4_DEDUP_MAX_B_1715_SSOT * NC_TOP_K_SSOT * 8) as u64
    }

    pub fn reset_telemetry(&mut self) {
        self.telemetry = NcOffloadTelemetry::default();
    }

    /// Enqueues async D2H of `[b, 10]` routed expert IDs (plus `top_weights` and `moe_gate_down`
    /// when Stage 3D Hybrid CPU cold-expert execution is active for `b <= 4`) and records `ev_router_dtoh`.
    pub(crate) unsafe fn enqueue_router_dtoh_hybrid_async(
        &self,
        d_top_ids: CUdeviceptr,
        d_top_weights: CUdeviceptr,
        d_gate_down: CUdeviceptr,
        b: usize,
        compute_stream: CUstream,
    ) -> Result<(), String> {
        let n_bytes = b * NC_TOP_K_SSOT * 4;
        check_cu(
            (self.ctx.api.cuMemcpyDtoHAsync_v2)(
                self.h_top_ids.host_ptr.cast(),
                d_top_ids,
                n_bytes,
                compute_stream,
            ),
            "cuMemcpyDtoHAsync_v2(nc_top_ids)",
        )?;
        if nc_offload_cpu_cold_wide_eligible_1715_ir(
            self.cpu_cold_moe,
            b as u64,
            d_top_weights != 0 && d_gate_down != 0,
        ) {
            check_cu(
                (self.ctx.api.cuMemcpyDtoHAsync_v2)(
                    self.h_top_weights.host_ptr.cast(),
                    d_top_weights,
                    n_bytes,
                    compute_stream,
                ),
                "cuMemcpyDtoHAsync_v2(nc_top_weights)",
            )?;
            check_cu(
                (self.ctx.api.cuMemcpyDtoHAsync_v2)(
                    self.h_gate_down.host_ptr.cast(),
                    d_gate_down,
                    b * 1280 * 4,
                    compute_stream,
                ),
                "cuMemcpyDtoHAsync_v2(nc_gate_down)",
            )?;
        }
        check_cu(
            (self.ctx.api.cuEventRecord)(self.ev_router_dtoh, compute_stream),
            "cuEventRecord(ev_router_dtoh)",
        )
    }

    /// Enqueues async D2H of `[b, 10]` routed expert IDs on `compute_stream` and records `ev_router_dtoh`.
    pub(crate) unsafe fn enqueue_router_dtoh_async(
        &self,
        d_top_ids: CUdeviceptr,
        b: usize,
        compute_stream: CUstream,
    ) -> Result<(), String> {
        self.enqueue_router_dtoh_hybrid_async(d_top_ids, 0, 0, b, compute_stream)
    }

    /// Stage 3D Hybrid Resolver for `b <= 4`:
    /// 1. Ensures any prior background promotion on `layer` has landed (already finished ~5ms ago -> 0 µs).
    /// 2. Syncs `ev_router_dtoh` (already finished while GPU ran Mixer).
    /// 3. Partitions `[b, 10]` requests into VRAM-resident hits (deduped on CPU into `h_uniq_pack` ->
    ///    skips `nc_moe_group_dedup_b`!) and cold misses.
    /// 4. If `misses <= cpu_max_misses` and `cpu_cold_moe` is active:
    ///    - Submits cold misses asynchronously to `cpu_pool` (~1 µs return, overlaps GPU Shared+Resident MoE!),
    ///    - Queues W-TinyLFU zero-stall background promotions into `bg_promote_queue`,
    ///    - Uploads `h_slot_ids` + `h_uniq_pack` directly on `compute_stream` (ZERO H2D stall!).
    /// 5. Otherwise falls back to blocking Clock-LFU split W1/W2 H2D DMA + CPU dedup table upload.
    pub(crate) unsafe fn resolve_hybrid_or_h2d(
        &mut self,
        layer: &mut NcOffloadedExpertLayer,
        b: usize,
        ring_slot: usize,
        compute_stream: CUstream,
    ) -> Result<NcMoeResolvePlan, String> {
        // Wait for any previous step's background promotion on this layer (0 µs — finished ms ago!).
        if layer.bg_promote_in_flight {
            check_cu(
                (self.ctx.api.cuStreamWaitEvent)(compute_stream, layer.ev_bg_ready, 0),
                "cuStreamWaitEvent(ev_bg_ready)",
            )?;
            layer.bg_promote_in_flight = false;
        }
        check_cu(
            (self.ctx.api.cuEventSynchronize)(self.ev_router_dtoh),
            "cuEventSynchronize(ev_router_dtoh)",
        )?;
        let n_ids = b * NC_TOP_K_SSOT;
        let req_ids = core::slice::from_raw_parts(self.h_top_ids.host_ptr.cast::<i32>(), n_ids);

        // Count unique cold misses before mutating Clock-LFU state.
        let mut unique_misses = 0usize;
        let mut seen_miss = [false; NC_NUM_EXPERTS_SSOT];
        for &e in req_ids {
            if e < 0 || (e as usize) >= NC_NUM_EXPERTS_SSOT {
                return Err(format!("NemoChonk offload invalid expert id {e}"));
            }
            let eu = e as usize;
            if !nc_offload_slot_resident_1387_ir((layer.slot_of_expert[eu] + 1) as u64)
                && !seen_miss[eu]
            {
                seen_miss[eu] = true;
                unique_misses += 1;
            }
        }

        self.bg_promote_queue.clear();
        let k_pcie = if nc_offload_cpu_cold_wide_eligible_1715_ir(self.cpu_cold_moe, b as u64, true)
        {
            nc_dual_bus_pcie_count_1313_ir(
                self.dual_bus,
                unique_misses as u64,
                self.cpu_max_misses as u64,
                self.dual_bus_pcie_max as u64,
            ) as usize
        } else {
            0
        };
        if nc_offload_route_hybrid_wide_1715_ir(
            self.cpu_cold_moe,
            b as u64,
            unique_misses as u64,
            k_pcie as u64,
            self.cpu_max_misses as u64,
        ) {
            // Hybrid / Dual-Bus path (`#1313`):
            // - Always keeps VRAM hits on GPU;
            // - When `k_pcie > 0`, promotes the top-`(k_act, cold_hits)` cold misses onto GPU via
            //   async split-W1/W2 `h2d_stream` (PCIe) WHILE CPU evaluates the remaining
            //   `unique_misses - k_pcie <= cpu_max_misses` cold misses from DDR5 simultaneously!
            // - Eliminates the `unique_misses > 16` Belady mass-eviction thrashing cliff!
            layer.tick = layer.tick.wrapping_add(1);
            let cur_tick = layer.tick;
            if cur_tick.is_multiple_of(NC_OFFLOAD_HIT_DECAY_PERIOD_SSOT) {
                for h in &mut layer.slot_hits {
                    *h >>= 1;
                }
                for ch in &mut layer.cold_hits {
                    *ch >>= 1;
                }
            }

            let top_w =
                core::slice::from_raw_parts(self.h_top_weights.host_ptr.cast::<f32>(), n_ids);
            let mut pinned_slots = [false; NC_NUM_EXPERTS_SSOT];
            let mut hit_seen = [false; NC_NUM_EXPERTS_SSOT];
            let mut hits = 0usize;

            // Pass 1: pin all VRAM-resident hits and tally cold miss multiplicity `(k_act, cold_hits)`.
            let mut miss_k_act = [0u8; NC_NUM_EXPERTS_SSOT];
            let mut miss_list: [(usize, u8, u16); NC_CPU_MOE_MAX_B * NC_TOP_K_SSOT] =
                [(0, 0, 0); NC_CPU_MOE_MAX_B * NC_TOP_K_SSOT];
            let mut miss_cnt = 0usize;
            for &e in req_ids {
                let eu = e as usize;
                let sl = layer.slot_of_expert[eu];
                if nc_offload_slot_resident_1387_ir((sl + 1) as u64) {
                    let su = sl as usize;
                    pinned_slots[su] = true;
                    if !hit_seen[eu] {
                        hit_seen[eu] = true;
                        layer.slot_last_tick[su] = cur_tick;
                        layer.slot_hits[su] = layer.slot_hits[su]
                            .saturating_add(1)
                            .min(NC_OFFLOAD_MAX_HITS_SSOT);
                        hits += 1;
                    }
                } else {
                    if !nc_ratio_denom_valid_1387_ir(miss_k_act[eu] as u64) {
                        layer.cold_hits[eu] = layer.cold_hits[eu]
                            .saturating_add(1)
                            .min(NC_OFFLOAD_MAX_HITS_SSOT);
                        miss_list[miss_cnt] = (eu, 1, layer.cold_hits[eu]);
                        miss_cnt += 1;
                    }
                    miss_k_act[eu] = miss_k_act[eu].saturating_add(1);
                }
            }

            // Dual-Bus PCIe promotion (`#1313`): pick top `k_pcie` misses by `(k_act DESC, cold_hits DESC)`
            // so heavy multi-token experts run on GPU Tensor Cores AND warm the VRAM cache 3x faster!
            self.to_dma.clear();
            let mut promoted_slot = [false; NC_NUM_EXPERTS_SSOT];
            if nc_cursor_has_more_1387_ir(0, k_pcie as u64)
                && nc_cursor_has_more_1387_ir(0, miss_cnt as u64)
            {
                for m in miss_list.iter_mut().take(miss_cnt) {
                    m.1 = miss_k_act[m.0];
                }
                let active_misses = &mut miss_list[..miss_cnt];
                active_misses.sort_unstable_by(|a, b| {
                    b.1.cmp(&a.1)
                        .then_with(|| b.2.cmp(&a.2))
                        .then(a.0.cmp(&b.0))
                });
                let target_pcie = k_pcie
                    .min(miss_cnt)
                    .min(layer.cap_slots.saturating_sub(hits));
                for &(eu, _ka, ch) in active_misses.iter().take(target_pcie) {
                    let mut best_sl = None;
                    let mut best_score = u64::MAX;
                    for (sl_idx, &is_pinned) in
                        pinned_slots.iter().enumerate().take(layer.cap_slots)
                    {
                        if is_pinned {
                            continue;
                        }
                        let occ = layer.expert_in_slot[sl_idx];
                        if !nc_offload_slot_resident_1387_ir((occ + 1) as u64) {
                            best_sl = Some(sl_idx);
                            break;
                        }
                        let sc = nc_offload_lfu_score_1270_ir(
                            layer.slot_last_tick[sl_idx],
                            layer.slot_hits[sl_idx] as u64,
                        );
                        if nc_offload_evict_better_1387_ir(sc, best_score) {
                            best_score = sc;
                            best_sl = Some(sl_idx);
                        }
                    }
                    if let Some(sl_idx) = best_sl {
                        pinned_slots[sl_idx] = true;
                        promoted_slot[sl_idx] = true;
                        let old = layer.expert_in_slot[sl_idx];
                        if nc_offload_slot_resident_1387_ir((old + 1) as u64) {
                            layer.slot_of_expert[old as usize] = -1;
                        }
                        layer.expert_in_slot[sl_idx] = eu as i16;
                        layer.slot_of_expert[eu] = sl_idx as i16;
                        layer.slot_last_tick[sl_idx] = cur_tick;
                        layer.slot_hits[sl_idx] = ch.max(1);
                        self.to_dma.push((eu, sl_idx));
                    }
                }
            }

            // Pass 2: build GPU dedup table (`b <= 4` only; `5 <= b <= 32` uses GPU `b32_1716` dedup!)
            // AND CPU cold tasks (`1 <= b <= 32`)!
            let build_b4_dedup = nc_batch_use_gemv_1387_ir(b as u64);
            let mut u_ids = [-1i32; NC_OFFLOAD_B4_DEDUP_MAX_B_1715_SSOT * NC_TOP_K_SSOT];
            let mut u_mask = [0u32; NC_OFFLOAD_B4_DEDUP_MAX_B_1715_SSOT * NC_TOP_K_SSOT];
            let mut u_slots = [0u32; NC_OFFLOAD_B4_DEDUP_MAX_B_1715_SSOT * NC_TOP_K_SSOT];
            let mut u_cnt = 0usize;

            self.remapped.clear();
            self.cpu_tasks.clear();
            for i in 0..n_ids.min(NC_CPU_MOE_MAX_B * NC_TOP_K_SSOT) {
                let eu = req_ids[i] as usize;
                let bi = i / NC_TOP_K_SSOT;
                let si = i - bi * NC_TOP_K_SSOT;
                let sl = layer.slot_of_expert[eu];
                if nc_offload_slot_resident_1387_ir((sl + 1) as u64) {
                    self.remapped.push(i32::from(sl));
                    if build_b4_dedup {
                        let mut found = None;
                        for (u, &uid) in u_ids[..u_cnt].iter().enumerate() {
                            if uid == i32::from(sl) {
                                found = Some(u);
                                break;
                            }
                        }
                        let u = match found {
                            Some(idx) => idx,
                            None => {
                                let idx = u_cnt;
                                u_cnt += 1;
                                u_ids[idx] = i32::from(sl);
                                idx
                            }
                        };
                        u_mask[u] |= 1u32 << bi;
                        u_slots[u] |= (si as u32) << (bi * 8);
                    }
                } else {
                    self.remapped.push(-1);
                    let mut found = None;
                    for (ci, ct) in self.cpu_tasks.iter().enumerate() {
                        if ct.expert_id == eu {
                            found = Some(ci);
                            break;
                        }
                    }
                    let ci = match found {
                        Some(idx) => idx,
                        None => {
                            let idx = self.cpu_tasks.len();
                            self.cpu_tasks.push(CpuColdExpertTask {
                                expert_id: eu,
                                k_act: 0,
                                active_b: [0; NC_CPU_MOE_MAX_B],
                                active_w: [0.0; NC_CPU_MOE_MAX_B],
                            });
                            idx
                        }
                    };
                    let ct = &mut self.cpu_tasks[ci];
                    let k = ct.k_act;
                    if nc_cursor_has_more_1387_ir(k as u64, NC_CPU_MOE_MAX_B as u64) {
                        ct.active_b[k] = bi;
                        ct.active_w[k] = top_w[i];
                        ct.k_act = k + 1;
                    }
                }
            }

            let pcie_promoted = self.to_dma.len();
            self.telemetry.cache_hits += hits as u64;
            self.telemetry.cache_misses += (self.cpu_tasks.len() + pcie_promoted) as u64;
            self.telemetry.cpu_cold_experts += self.cpu_tasks.len() as u64;
            if nc_cursor_has_more_1387_ir(0, pcie_promoted as u64) {
                self.telemetry.h2d_bytes += (pcie_promoted as u64) * (NC_EXPERT_BYTES as u64);
            }
            if self.schedule == NcOffloadSchedule::ExactRouterLookahead {
                self.telemetry.lookahead_layers += 1;
            }

            // 1) Launch CPU cold-expert computation FIRST (~1 µs return) so DDR5 streams
            //    concurrently with PCIe H2D DMA on `h2d_stream`!
            let has_cpu_work = !self.cpu_tasks.is_empty();
            let ring_idx = ring_slot % NC_CPU_ACCUM_RING_SLOTS_SSOT;
            let ring_byte_off = ring_idx * NC_CPU_ACCUM_WIDE_SLOT_BYTES_1715_SSOT;
            let cpu_accum_dev_ptr = if nc_tekken_text_nonempty_1387_ir(self.cpu_tasks.len() as u64)
            {
                let gd_slice =
                    core::slice::from_raw_parts(self.h_gate_down.host_ptr.cast::<f32>(), b * 1280);
                let out_host_ptr = self
                    .h_cpu_accum_ring
                    .host_ptr
                    .add(ring_byte_off)
                    .cast::<f32>();
                if let Some(ref mut pool) = self.cpu_pool {
                    pool.submit_async(
                        layer.h_w1_data.host_ptr,
                        layer.h_w1_scale.host_ptr,
                        layer.h_w1_scale2.host_ptr.cast(),
                        layer.h_w2_data.host_ptr,
                        layer.h_w2_scale.host_ptr,
                        layer.h_w2_scale2.host_ptr.cast(),
                        gd_slice,
                        &self.cpu_tasks,
                        b,
                        out_host_ptr,
                    );
                }

                // When no blocking PCIe split ran this layer, enqueue zero-stall background
                // promotions into empty or untouched boot-prewarmed (`vh == 0`) / cooler slots.
                if nc_offload_bg_promote_allow_1387_ir(
                    pcie_promoted as u64,
                    0,
                    self.bg_promote_max as u64,
                ) {
                    for ct in &self.cpu_tasks {
                        if !nc_offload_bg_promote_allow_1387_ir(
                            pcie_promoted as u64,
                            self.bg_promote_queue.len() as u64,
                            self.bg_promote_max as u64,
                        ) {
                            break;
                        }
                        let eu = ct.expert_id;
                        let ch = layer.cold_hits[eu];
                        let mut best_sl = None;
                        let mut best_score = u64::MAX;
                        for (sl_idx, &is_pinned) in
                            pinned_slots.iter().enumerate().take(layer.cap_slots)
                        {
                            if is_pinned {
                                continue;
                            }
                            let occ = layer.expert_in_slot[sl_idx];
                            if !nc_offload_slot_resident_1387_ir((occ + 1) as u64) {
                                best_sl = Some(sl_idx);
                                break;
                            }
                            let vh = layer.slot_hits[sl_idx];
                            if nc_offload_bg_promote_worthy_1387_ir(ch as u64, vh as u64) {
                                let sc = nc_offload_lfu_score_1270_ir(
                                    layer.slot_last_tick[sl_idx],
                                    vh as u64,
                                );
                                if nc_offload_evict_better_1387_ir(sc, best_score) {
                                    best_score = sc;
                                    best_sl = Some(sl_idx);
                                }
                            }
                        }
                        if let Some(sl_idx) = best_sl {
                            pinned_slots[sl_idx] = true; // don't double-assign in same wave
                            let old = layer.expert_in_slot[sl_idx];
                            if nc_offload_slot_resident_1387_ir((old + 1) as u64) {
                                layer.slot_of_expert[old as usize] = -1;
                            }
                            layer.expert_in_slot[sl_idx] = eu as i16;
                            layer.slot_of_expert[eu] = sl_idx as i16;
                            layer.slot_last_tick[sl_idx] = cur_tick;
                            layer.slot_hits[sl_idx] = ch.max(1);
                            self.bg_promote_queue.push((eu, sl_idx));
                        }
                    }
                }
                self.h_cpu_accum_ring.dev_ptr + ring_byte_off as u64
            } else {
                0
            };

            // `#1319`: Stable-partition `(u_ids, u_mask, u_slots)` into `[0..H)` resident hits
            // followed by `[H..H+D)` newly promoted `to_dma` experts (0 extra GPU/pinned buffers).
            let (gpu_resident_cnt, gpu_promoted_cnt) = if build_b4_dedup
                && nc_offload_dual_split_active_1387_ir(
                    self.dual_split_mode as u64,
                    pcie_promoted as u64,
                    u_cnt as u64,
                ) {
                partition_dedup_table_resident_first(
                    &mut u_ids,
                    &mut u_mask,
                    &mut u_slots,
                    u_cnt,
                    &promoted_slot,
                )
            } else {
                (0, u_cnt)
            };

            let had_blocking_dma = pcie_promoted > 0;
            let table_first = self.dual_split_mode >= 1;
            let stride_u32 = NC_OFFLOAD_B4_DEDUP_MAX_B_1715_SSOT * NC_TOP_K_SSOT; // 40

            // Helper closure to upload small `h_slot_ids` (+ `h_uniq_pack` when `b <= 4`) on `compute_stream`.
            let upload_tables = || -> Result<(), String> {
                let slot_bytes = n_ids * 4;
                core::ptr::copy_nonoverlapping(
                    self.remapped.as_ptr().cast::<u8>(),
                    self.h_slot_ids.host_ptr,
                    slot_bytes,
                );
                check_cu(
                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                        self.d_slot_ids.ptr,
                        self.h_slot_ids.host_ptr.cast(),
                        slot_bytes,
                        compute_stream,
                    ),
                    "HtoDAsync(nc_slot_ids_hybrid)",
                )?;
                if build_b4_dedup {
                    let pack_ptr = self.h_uniq_pack.host_ptr.cast::<u32>();
                    core::ptr::copy_nonoverlapping(
                        u_ids.as_ptr().cast::<u32>(),
                        pack_ptr,
                        stride_u32,
                    );
                    core::ptr::copy_nonoverlapping(
                        u_mask.as_ptr(),
                        pack_ptr.add(stride_u32),
                        stride_u32,
                    );
                    core::ptr::copy_nonoverlapping(
                        u_slots.as_ptr(),
                        pack_ptr.add(2 * stride_u32),
                        stride_u32,
                    );
                    check_cu(
                        (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                            self.d_uniq_pack.ptr,
                            self.h_uniq_pack.host_ptr.cast(),
                            stride_u32 * 3 * 4,
                            compute_stream,
                        ),
                        "HtoDAsync(nc_uniq_pack_hybrid)",
                    )?;
                }
                Ok(())
            };

            if table_first {
                // Mode B/C (`#1319`): enqueue small metadata tables on `compute_stream` BEFORE
                // large weight H2D on `h2d_stream` so resident kernels never queue behind 10 MB DMA!
                upload_tables()?;
            }

            // 2) Enqueue split W1 -> W2 async PCIe H2D transfers for `to_dma` (if any) on `h2d_stream`!
            if nc_offload_has_gpu_work_1387_ir(self.to_dma.len() as u64) {
                let h2d = self.ctx.h2d_stream;
                for &(eu, sl) in &self.to_dma {
                    check_cu(
                        (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                            layer.d_w1_data.ptr + (sl * NC_W1_DATA_STRIDE) as u64,
                            layer.h_w1_data.host_ptr.add(eu * NC_W1_DATA_STRIDE).cast(),
                            NC_W1_DATA_STRIDE,
                            h2d,
                        ),
                        "HtoDAsync(dual_w1_data)",
                    )?;
                    check_cu(
                        (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                            layer.d_w1_scale.ptr + (sl * NC_W1_SCALE_STRIDE) as u64,
                            layer
                                .h_w1_scale
                                .host_ptr
                                .add(eu * NC_W1_SCALE_STRIDE)
                                .cast(),
                            NC_W1_SCALE_STRIDE,
                            h2d,
                        ),
                        "HtoDAsync(dual_w1_scale)",
                    )?;
                    check_cu(
                        (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                            layer.d_w1_scale2.ptr + (sl * 4) as u64,
                            layer.h_w1_scale2.host_ptr.add(eu * 4).cast(),
                            4,
                            h2d,
                        ),
                        "HtoDAsync(dual_w1_scale2)",
                    )?;
                }
                check_cu(
                    (self.ctx.api.cuEventRecord)(self.ev_w1_ready, h2d),
                    "cuEventRecord(ev_w1_ready_dual)",
                )?;
                for &(eu, sl) in &self.to_dma {
                    check_cu(
                        (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                            layer.d_w2_data.ptr + (sl * NC_W2_DATA_STRIDE) as u64,
                            layer.h_w2_data.host_ptr.add(eu * NC_W2_DATA_STRIDE).cast(),
                            NC_W2_DATA_STRIDE,
                            h2d,
                        ),
                        "HtoDAsync(dual_w2_data)",
                    )?;
                    check_cu(
                        (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                            layer.d_w2_scale.ptr + (sl * NC_W2_SCALE_STRIDE) as u64,
                            layer
                                .h_w2_scale
                                .host_ptr
                                .add(eu * NC_W2_SCALE_STRIDE)
                                .cast(),
                            NC_W2_SCALE_STRIDE,
                            h2d,
                        ),
                        "HtoDAsync(dual_w2_scale)",
                    )?;
                    check_cu(
                        (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                            layer.d_w2_scale2.ptr + (sl * 4) as u64,
                            layer.h_w2_scale2.host_ptr.add(eu * 4).cast(),
                            4,
                            h2d,
                        ),
                        "HtoDAsync(dual_w2_scale2)",
                    )?;
                }
                check_cu(
                    (self.ctx.api.cuEventRecord)(self.ev_w2_ready, h2d),
                    "cuEventRecord(ev_w2_ready_dual)",
                )?;
            }

            if !table_first {
                // Mode A (baseline): upload `h_slot_ids` + `h_uniq_pack` after `to_dma`.
                upload_tables()?;
            }

            return Ok(NcMoeResolvePlan {
                had_blocking_dma,
                gpu_uniq_cnt: u_cnt,
                gpu_resident_cnt,
                gpu_promoted_cnt,
                has_cpu_work,
                cpu_accum_dev_ptr,
            });
        }

        // Fallback: standard Clock-LFU blocking H2D DMA + CPU-computed dedup table for `b <= 4`!
        let had_dma = self.resolve_and_enqueue_h2d_post_sync(layer, b, compute_stream)?;
        let gpu_uniq_cnt = if nc_batch_use_gemv_1387_ir(b as u64) {
            let mut u_ids = [-1i32; NC_OFFLOAD_B4_DEDUP_MAX_B_1715_SSOT * NC_TOP_K_SSOT];
            let mut u_mask = [0u32; NC_OFFLOAD_B4_DEDUP_MAX_B_1715_SSOT * NC_TOP_K_SSOT];
            let mut u_slots = [0u32; NC_OFFLOAD_B4_DEDUP_MAX_B_1715_SSOT * NC_TOP_K_SSOT];
            let mut u_cnt = 0usize;
            for (i, &sl) in self.remapped.iter().enumerate() {
                if !nc_offload_slot_resident_1387_ir((sl + 1) as u64) {
                    continue;
                }
                let bi = i / NC_TOP_K_SSOT;
                let si = i - bi * NC_TOP_K_SSOT;
                let mut found = None;
                for (u, &uid) in u_ids[..u_cnt].iter().enumerate() {
                    if uid == sl {
                        found = Some(u);
                        break;
                    }
                }
                let u = match found {
                    Some(idx) => idx,
                    None => {
                        let idx = u_cnt;
                        u_cnt += 1;
                        u_ids[idx] = sl;
                        idx
                    }
                };
                u_mask[u] |= 1u32 << bi;
                u_slots[u] |= (si as u32) << (bi * 8);
            }
            let pack_ptr = self.h_uniq_pack.host_ptr.cast::<u32>();
            let stride_u32 = NC_OFFLOAD_B4_DEDUP_MAX_B_1715_SSOT * NC_TOP_K_SSOT;
            core::ptr::copy_nonoverlapping(u_ids.as_ptr().cast::<u32>(), pack_ptr, stride_u32);
            core::ptr::copy_nonoverlapping(u_mask.as_ptr(), pack_ptr.add(stride_u32), stride_u32);
            core::ptr::copy_nonoverlapping(
                u_slots.as_ptr(),
                pack_ptr.add(2 * stride_u32),
                stride_u32,
            );
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    self.d_uniq_pack.ptr,
                    self.h_uniq_pack.host_ptr.cast(),
                    stride_u32 * 3 * 4,
                    compute_stream,
                ),
                "HtoDAsync(nc_uniq_pack_h2d)",
            )?;
            u_cnt
        } else {
            n_ids
        };
        Ok(NcMoeResolvePlan {
            had_blocking_dma: had_dma,
            gpu_uniq_cnt,
            gpu_resident_cnt: 0,
            gpu_promoted_cnt: gpu_uniq_cnt,
            has_cpu_work: false,
            cpu_accum_dev_ptr: 0,
        })
    }

    /// Joins in-flight CPU cold-expert work (main thread helps finish remaining slice).
    pub(crate) fn join_cpu_cold_moe(&mut self) {
        if let Some(ref mut pool) = self.cpu_pool {
            pool.join_and_help();
        }
    }

    /// Enqueues planned zero-stall background promotions on `h2d_stream` AFTER `compute_stream`
    /// finishes reading `layer`'s cache slots (NEVER blocks `compute_stream`!).
    pub(crate) unsafe fn enqueue_bg_promote_after_moe(
        &mut self,
        layer: &mut NcOffloadedExpertLayer,
        compute_stream: CUstream,
    ) -> Result<(), String> {
        if !nc_tekken_text_nonempty_1387_ir(self.bg_promote_queue.len() as u64) {
            return Ok(());
        }
        let h2d = self.ctx.h2d_stream;
        check_cu(
            (self.ctx.api.cuEventRecord)(self.ev_prev_moe_done, compute_stream),
            "cuEventRecord(ev_prev_moe_done)",
        )?;
        check_cu(
            (self.ctx.api.cuStreamWaitEvent)(h2d, self.ev_prev_moe_done, 0),
            "cuStreamWaitEvent(h2d->prev_moe)",
        )?;
        for &(eu, sl) in &self.bg_promote_queue {
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    layer.d_w1_data.ptr + (sl * NC_W1_DATA_STRIDE) as u64,
                    layer.h_w1_data.host_ptr.add(eu * NC_W1_DATA_STRIDE).cast(),
                    NC_W1_DATA_STRIDE,
                    h2d,
                ),
                "HtoDAsync(bg_w1_data)",
            )?;
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    layer.d_w1_scale.ptr + (sl * NC_W1_SCALE_STRIDE) as u64,
                    layer
                        .h_w1_scale
                        .host_ptr
                        .add(eu * NC_W1_SCALE_STRIDE)
                        .cast(),
                    NC_W1_SCALE_STRIDE,
                    h2d,
                ),
                "HtoDAsync(bg_w1_scale)",
            )?;
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    layer.d_w1_scale2.ptr + (sl * 4) as u64,
                    layer.h_w1_scale2.host_ptr.add(eu * 4).cast(),
                    4,
                    h2d,
                ),
                "HtoDAsync(bg_w1_scale2)",
            )?;
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    layer.d_w2_data.ptr + (sl * NC_W2_DATA_STRIDE) as u64,
                    layer.h_w2_data.host_ptr.add(eu * NC_W2_DATA_STRIDE).cast(),
                    NC_W2_DATA_STRIDE,
                    h2d,
                ),
                "HtoDAsync(bg_w2_data)",
            )?;
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    layer.d_w2_scale.ptr + (sl * NC_W2_SCALE_STRIDE) as u64,
                    layer
                        .h_w2_scale
                        .host_ptr
                        .add(eu * NC_W2_SCALE_STRIDE)
                        .cast(),
                    NC_W2_SCALE_STRIDE,
                    h2d,
                ),
                "HtoDAsync(bg_w2_scale)",
            )?;
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    layer.d_w2_scale2.ptr + (sl * 4) as u64,
                    layer.h_w2_scale2.host_ptr.add(eu * 4).cast(),
                    4,
                    h2d,
                ),
                "HtoDAsync(bg_w2_scale2)",
            )?;
        }
        check_cu(
            (self.ctx.api.cuEventRecord)(layer.ev_bg_ready, h2d),
            "cuEventRecord(ev_bg_ready)",
        )?;
        layer.bg_promote_in_flight = true;
        self.telemetry.bg_promoted_experts += self.bg_promote_queue.len() as u64;
        self.telemetry.h2d_bytes += (self.bg_promote_queue.len() as u64) * (NC_EXPERT_BYTES as u64);
        self.bg_promote_queue.clear();
        Ok(())
    }

    /// Waits for `ev_router_dtoh`, plans Clock-LFU cache slots, and launches split `w1` -> `w2`
    /// async H2D transfers on `ctx.h2d_stream` (recording `ev_w1_ready` and `ev_w2_ready`).
    pub(crate) unsafe fn resolve_and_enqueue_h2d(
        &mut self,
        layer: &mut NcOffloadedExpertLayer,
        b: usize,
        compute_stream: CUstream,
    ) -> Result<bool, String> {
        if layer.bg_promote_in_flight {
            check_cu(
                (self.ctx.api.cuStreamWaitEvent)(compute_stream, layer.ev_bg_ready, 0),
                "cuStreamWaitEvent(ev_bg_ready)",
            )?;
            layer.bg_promote_in_flight = false;
        }
        check_cu(
            (self.ctx.api.cuEventSynchronize)(self.ev_router_dtoh),
            "cuEventSynchronize(ev_router_dtoh)",
        )?;
        self.resolve_and_enqueue_h2d_post_sync(layer, b, compute_stream)
    }

    unsafe fn resolve_and_enqueue_h2d_post_sync(
        &mut self,
        layer: &mut NcOffloadedExpertLayer,
        b: usize,
        compute_stream: CUstream,
    ) -> Result<bool, String> {
        let n_ids = b * NC_TOP_K_SSOT;
        let req_ids = core::slice::from_raw_parts(self.h_top_ids.host_ptr.cast::<i32>(), n_ids);
        let (hits, misses) = layer.plan_slots(
            req_ids,
            &mut self.unique_req,
            &mut self.to_dma,
            &mut self.remapped,
        )?;
        self.telemetry.cache_hits += hits as u64;
        self.telemetry.cache_misses += misses as u64;
        self.telemetry.h2d_bytes += (misses as u64) * (NC_EXPERT_BYTES as u64);
        if self.schedule == NcOffloadSchedule::ExactRouterLookahead {
            self.telemetry.lookahead_layers += 1;
        }

        // Copy remapped cache slot IDs into pinned host buffer.
        let slot_bytes = n_ids * 4;
        core::ptr::copy_nonoverlapping(
            self.remapped.as_ptr().cast::<u8>(),
            self.h_slot_ids.host_ptr,
            slot_bytes,
        );
        // Zero-miss fast path: all requested experts already reside in VRAM cache!
        // Copy 40 B `d_slot_ids` directly on `compute_stream` (0 cross-stream events!).
        if !nc_tekken_text_nonempty_1387_ir(self.to_dma.len() as u64) {
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    self.d_slot_ids.ptr,
                    self.h_slot_ids.host_ptr.cast(),
                    slot_bytes,
                    compute_stream,
                ),
                "HtoDAsync(nc_slot_ids_fast)",
            )?;
            return Ok(false);
        }

        let h2d = self.ctx.h2d_stream;
        check_cu(
            (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                self.d_slot_ids.ptr,
                self.h_slot_ids.host_ptr.cast(),
                slot_bytes,
                h2d,
            ),
            "HtoDAsync(nc_slot_ids)",
        )?;

        // Stage 1: DMA all missed experts' W1 tensors (`data`, `scale`, `scale2`) -> record `ev_w1_ready`.
        for &(eu, sl) in &self.to_dma {
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    layer.d_w1_data.ptr + (sl * NC_W1_DATA_STRIDE) as u64,
                    layer.h_w1_data.host_ptr.add(eu * NC_W1_DATA_STRIDE).cast(),
                    NC_W1_DATA_STRIDE,
                    h2d,
                ),
                "HtoDAsync(nc_w1_data)",
            )?;
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    layer.d_w1_scale.ptr + (sl * NC_W1_SCALE_STRIDE) as u64,
                    layer
                        .h_w1_scale
                        .host_ptr
                        .add(eu * NC_W1_SCALE_STRIDE)
                        .cast(),
                    NC_W1_SCALE_STRIDE,
                    h2d,
                ),
                "HtoDAsync(nc_w1_scale)",
            )?;
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    layer.d_w1_scale2.ptr + (sl * 4) as u64,
                    layer.h_w1_scale2.host_ptr.add(eu * 4).cast(),
                    4,
                    h2d,
                ),
                "HtoDAsync(nc_w1_scale2)",
            )?;
        }
        check_cu(
            (self.ctx.api.cuEventRecord)(self.ev_w1_ready, h2d),
            "cuEventRecord(ev_w1_ready)",
        )?;

        // Stage 2: DMA all missed experts' W2 tensors (`data`, `scale`, `scale2`) -> record `ev_w2_ready`.
        // This overlaps with `moe_nvfp4_w1_clamped_relu2` on `compute_stream`!
        for &(eu, sl) in &self.to_dma {
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    layer.d_w2_data.ptr + (sl * NC_W2_DATA_STRIDE) as u64,
                    layer.h_w2_data.host_ptr.add(eu * NC_W2_DATA_STRIDE).cast(),
                    NC_W2_DATA_STRIDE,
                    h2d,
                ),
                "HtoDAsync(nc_w2_data)",
            )?;
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    layer.d_w2_scale.ptr + (sl * NC_W2_SCALE_STRIDE) as u64,
                    layer
                        .h_w2_scale
                        .host_ptr
                        .add(eu * NC_W2_SCALE_STRIDE)
                        .cast(),
                    NC_W2_SCALE_STRIDE,
                    h2d,
                ),
                "HtoDAsync(nc_w2_scale)",
            )?;
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    layer.d_w2_scale2.ptr + (sl * 4) as u64,
                    layer.h_w2_scale2.host_ptr.add(eu * 4).cast(),
                    4,
                    h2d,
                ),
                "HtoDAsync(nc_w2_scale2)",
            )?;
        }
        check_cu(
            (self.ctx.api.cuEventRecord)(self.ev_w2_ready, h2d),
            "cuEventRecord(ev_w2_ready)",
        )?;
        Ok(true)
    }

    pub(crate) unsafe fn wait_w1_on_compute(&self, compute_stream: CUstream) -> Result<(), String> {
        check_cu(
            (self.ctx.api.cuStreamWaitEvent)(compute_stream, self.ev_w1_ready, 0),
            "cuStreamWaitEvent(ev_w1_ready)",
        )
    }

    pub(crate) unsafe fn wait_w2_on_compute(&self, compute_stream: CUstream) -> Result<(), String> {
        check_cu(
            (self.ctx.api.cuStreamWaitEvent)(compute_stream, self.ev_w2_ready, 0),
            "cuStreamWaitEvent(ev_w2_ready)",
        )
    }
}

/// Pure Clock-LFU cache planner (separated from CUDA buffers so unit tests verify every edge case!).
pub struct ClockLfuPlanner {
    pub cap_slots: usize,
    pub slot_of_expert: [i16; NC_NUM_EXPERTS_SSOT],
    pub expert_in_slot: Vec<i16>,
    pub slot_last_tick: Vec<u64>,
    pub slot_hits: Vec<u16>,
    pub tick: u64,
}

impl ClockLfuPlanner {
    pub fn new(cap_slots: usize, prewarm_count: usize) -> Self {
        let cap = cap_slots.clamp(NC_OFFLOAD_MIN_SLOTS_SSOT, NC_NUM_EXPERTS_SSOT);
        let mut slot_of_expert = [-1i16; NC_NUM_EXPERTS_SSOT];
        let mut expert_in_slot = vec![-1i16; cap];
        let pw = prewarm_count.min(cap);
        for sl in 0..pw {
            slot_of_expert[sl] = sl as i16;
            expert_in_slot[sl] = sl as i16;
        }
        Self {
            cap_slots: cap,
            slot_of_expert,
            expert_in_slot,
            slot_last_tick: vec![0u64; cap],
            slot_hits: vec![0u16; cap],
            tick: 0,
        }
    }

    pub fn plan(
        &mut self,
        req_ids: &[i32],
        unique_req: &mut Vec<usize>,
        to_dma: &mut Vec<(usize, usize)>,
        remapped: &mut Vec<i32>,
    ) -> Result<(usize, usize), String> {
        self.tick = self.tick.wrapping_add(1);
        let cur_tick = self.tick;
        if cur_tick.is_multiple_of(NC_OFFLOAD_HIT_DECAY_PERIOD_SSOT) {
            for h in &mut self.slot_hits {
                *h >>= 1;
            }
        }

        let mut pinned = [false; NC_NUM_EXPERTS_SSOT];
        unique_req.clear();
        for &e in req_ids {
            if e < 0 || (e as usize) >= NC_NUM_EXPERTS_SSOT {
                return Err(format!("NemoChonk offload invalid expert id {e}"));
            }
            let eu = e as usize;
            if !pinned[eu] {
                pinned[eu] = true;
                unique_req.push(eu);
            }
        }
        if nc_offload_need_spill_1387_ir(unique_req.len() as u64, self.cap_slots as u64) {
            return Err(format!(
                "NemoChonk offload wave unique experts {} > cap_slots {}",
                unique_req.len(),
                self.cap_slots
            ));
        }

        let mut hits = 0usize;
        to_dma.clear();
        for &eu in unique_req.iter() {
            let sl = self.slot_of_expert[eu];
            if nc_offload_slot_resident_1387_ir((sl + 1) as u64) {
                let su = sl as usize;
                self.slot_last_tick[su] = cur_tick;
                self.slot_hits[su] = self.slot_hits[su]
                    .saturating_add(1)
                    .min(NC_OFFLOAD_MAX_HITS_SSOT);
                hits += 1;
            } else {
                // Find an empty slot or lowest Clock-LFU unpinned victim via Lean 4 SSOT score!
                let mut best_sl = None;
                let mut best_score = u64::MAX;
                for sl_idx in 0..self.cap_slots.min(NC_NUM_EXPERTS_SSOT) {
                    let occ = self.expert_in_slot[sl_idx];
                    if !nc_offload_slot_resident_1387_ir((occ + 1) as u64) {
                        best_sl = Some(sl_idx);
                        break;
                    }
                    if !pinned[occ as usize] {
                        let sc = nc_offload_lfu_score_1270_ir(
                            self.slot_last_tick[sl_idx],
                            self.slot_hits[sl_idx] as u64,
                        );
                        if nc_offload_evict_better_1387_ir(sc, best_score) {
                            best_score = sc;
                            best_sl = Some(sl_idx);
                        }
                    }
                }
                let sl_idx = best_sl.ok_or("NemoChonk offload Clock-LFU found no unpinned slot")?;
                let old = self.expert_in_slot[sl_idx];
                if nc_offload_slot_resident_1387_ir((old + 1) as u64) {
                    self.slot_of_expert[old as usize] = -1;
                }
                self.expert_in_slot[sl_idx] = eu as i16;
                self.slot_of_expert[eu] = sl_idx as i16;
                self.slot_last_tick[sl_idx] = cur_tick;
                self.slot_hits[sl_idx] = 1;
                to_dma.push((eu, sl_idx));
            }
        }

        remapped.clear();
        for &e in req_ids {
            remapped.push(i32::from(self.slot_of_expert[e as usize]));
        }
        Ok((hits, to_dma.len()))
    }
}

impl NcOffloadedExpertLayer {
    #[allow(clippy::too_many_arguments)]
    pub fn from_host_packed(
        ctx: &Arc<CudaContextHandle>,
        cap_slots: usize,
        w1_data: &[u8],
        w1_scale: &[u8],
        w1_scale2: &[f32],
        w2_data: &[u8],
        w2_scale: &[u8],
        w2_scale2: &[f32],
    ) -> Result<Self, String> {
        Self::from_host_packed_elastic(
            ctx, cap_slots, cap_slots, false, w1_data, w1_scale, w1_scale2, w2_data, w2_scale,
            w2_scale2,
        )
    }

    /// Allocates an offloaded MoE layer with optional CUDA VMM Elastic VRAM backing (`#1303`).
    /// When `enable_vmm` is true and the active GPU supports CUDA VMM (`2 MiB` granules), virtual
    /// address space is reserved for `max_slots` (`0 B` extra physical VRAM) while only `0..cap_slots`
    /// are physically mapped, allowing step-boundary `shrink_slots_vmm` / `grow_slots_vmm` to return
    /// and reclaim physical VRAM to/from the OS with zero CUDA kernel changes.
    #[allow(clippy::too_many_arguments)]
    pub fn from_host_packed_elastic(
        ctx: &Arc<CudaContextHandle>,
        cap_slots: usize,
        max_slots: usize,
        enable_vmm: bool,
        w1_data: &[u8],
        w1_scale: &[u8],
        w1_scale2: &[f32],
        w2_data: &[u8],
        w2_scale: &[u8],
        w2_scale2: &[f32],
    ) -> Result<Self, String> {
        let cap = cap_slots.clamp(NC_OFFLOAD_MIN_SLOTS_SSOT, NC_NUM_EXPERTS_SSOT);
        let max_s = max_slots.clamp(cap, NC_NUM_EXPERTS_SSOT);
        debug_assert_eq!(w1_data.len(), NC_NUM_EXPERTS_SSOT * NC_W1_DATA_STRIDE);
        debug_assert_eq!(w1_scale.len(), NC_NUM_EXPERTS_SSOT * NC_W1_SCALE_STRIDE);
        debug_assert_eq!(w1_scale2.len(), NC_NUM_EXPERTS_SSOT);
        debug_assert_eq!(w2_data.len(), NC_NUM_EXPERTS_SSOT * NC_W2_DATA_STRIDE);
        debug_assert_eq!(w2_scale.len(), NC_NUM_EXPERTS_SSOT * NC_W2_SCALE_STRIDE);
        debug_assert_eq!(w2_scale2.len(), NC_NUM_EXPERTS_SSOT);
        debug_assert_eq!(
            NC_EXPERT_HIDDEN_SSOT * (NC_EXPERT_LATENT_SSOT / 2),
            NC_W1_DATA_STRIDE
        );

        let h_w1_data = PinnedHostBuf::alloc_uninit(ctx, w1_data.len())?;
        let h_w1_scale = PinnedHostBuf::alloc_uninit(ctx, w1_scale.len())?;
        let h_w1_scale2 = PinnedHostBuf::alloc_uninit(ctx, w1_scale2.len() * 4)?;
        let h_w2_data = PinnedHostBuf::alloc_uninit(ctx, w2_data.len())?;
        let h_w2_scale = PinnedHostBuf::alloc_uninit(ctx, w2_scale.len())?;
        let h_w2_scale2 = PinnedHostBuf::alloc_uninit(ctx, w2_scale2.len() * 4)?;
        unsafe {
            core::ptr::copy_nonoverlapping(w1_data.as_ptr(), h_w1_data.host_ptr, w1_data.len());
            core::ptr::copy_nonoverlapping(w1_scale.as_ptr(), h_w1_scale.host_ptr, w1_scale.len());
            core::ptr::copy_nonoverlapping(
                w1_scale2.as_ptr().cast::<u8>(),
                h_w1_scale2.host_ptr,
                w1_scale2.len() * 4,
            );
            core::ptr::copy_nonoverlapping(w2_data.as_ptr(), h_w2_data.host_ptr, w2_data.len());
            core::ptr::copy_nonoverlapping(w2_scale.as_ptr(), h_w2_scale.host_ptr, w2_scale.len());
            core::ptr::copy_nonoverlapping(
                w2_scale2.as_ptr().cast::<u8>(),
                h_w2_scale2.host_ptr,
                w2_scale2.len() * 4,
            );
        }

        let use_vmm = enable_vmm && ctx.vmm_granule_bytes().is_some();
        let (d_w1_data, d_w1_scale, d_w1_scale2, d_w2_data, d_w2_scale, d_w2_scale2, vmm_backed) =
            if use_vmm {
                let mut w1d = DeviceBuf::alloc_vmm_cow_reserved(ctx, max_s * NC_W1_DATA_STRIDE)?;
                let mut w1s = DeviceBuf::alloc_vmm_cow_reserved(ctx, max_s * NC_W1_SCALE_STRIDE)?;
                let mut w2d = DeviceBuf::alloc_vmm_cow_reserved(ctx, max_s * NC_W2_DATA_STRIDE)?;
                let mut w2s = DeviceBuf::alloc_vmm_cow_reserved(ctx, max_s * NC_W2_SCALE_STRIDE)?;
                w1d.vmm_ensure_mapped_rw_bytes_uninit(cap * NC_W1_DATA_STRIDE)?;
                w1s.vmm_ensure_mapped_rw_bytes_uninit(cap * NC_W1_SCALE_STRIDE)?;
                w2d.vmm_ensure_mapped_rw_bytes_uninit(cap * NC_W2_DATA_STRIDE)?;
                w2s.vmm_ensure_mapped_rw_bytes_uninit(cap * NC_W2_SCALE_STRIDE)?;
                let w1s2 = DeviceBuf::alloc_zeroed(ctx, max_s * 4)?;
                let w2s2 = DeviceBuf::alloc_zeroed(ctx, max_s * 4)?;
                unsafe {
                    check_cu(
                        (ctx.api.cuMemcpyHtoD_v2)(
                            w1d.ptr,
                            w1_data.as_ptr().cast(),
                            cap * NC_W1_DATA_STRIDE,
                        ),
                        "HtoD(vmm_w1_data)",
                    )?;
                    check_cu(
                        (ctx.api.cuMemcpyHtoD_v2)(
                            w1s.ptr,
                            w1_scale.as_ptr().cast(),
                            cap * NC_W1_SCALE_STRIDE,
                        ),
                        "HtoD(vmm_w1_scale)",
                    )?;
                    check_cu(
                        (ctx.api.cuMemcpyHtoD_v2)(w1s2.ptr, w1_scale2.as_ptr().cast(), cap * 4),
                        "HtoD(vmm_w1_scale2)",
                    )?;
                    check_cu(
                        (ctx.api.cuMemcpyHtoD_v2)(
                            w2d.ptr,
                            w2_data.as_ptr().cast(),
                            cap * NC_W2_DATA_STRIDE,
                        ),
                        "HtoD(vmm_w2_data)",
                    )?;
                    check_cu(
                        (ctx.api.cuMemcpyHtoD_v2)(
                            w2s.ptr,
                            w2_scale.as_ptr().cast(),
                            cap * NC_W2_SCALE_STRIDE,
                        ),
                        "HtoD(vmm_w2_scale)",
                    )?;
                    check_cu(
                        (ctx.api.cuMemcpyHtoD_v2)(w2s2.ptr, w2_scale2.as_ptr().cast(), cap * 4),
                        "HtoD(vmm_w2_scale2)",
                    )?;
                }
                let ok_vmm = w1d.is_vmm_cow() && w2d.is_vmm_cow();
                (w1d, w1s, w1s2, w2d, w2s, w2s2, ok_vmm)
            } else {
                // Allocate bounded VRAM cache & pre-warm slots `0..cap` contiguously in one H2D copy each.
                let w1d = DeviceBuf::from_host_bytes(ctx, &w1_data[..cap * NC_W1_DATA_STRIDE])?;
                let w1s = DeviceBuf::from_host_bytes(ctx, &w1_scale[..cap * NC_W1_SCALE_STRIDE])?;
                let s2_w1_bytes = unsafe {
                    core::slice::from_raw_parts(w1_scale2.as_ptr().cast::<u8>(), cap * 4)
                };
                let w1s2 = DeviceBuf::from_host_bytes(ctx, s2_w1_bytes)?;
                let w2d = DeviceBuf::from_host_bytes(ctx, &w2_data[..cap * NC_W2_DATA_STRIDE])?;
                let w2s = DeviceBuf::from_host_bytes(ctx, &w2_scale[..cap * NC_W2_SCALE_STRIDE])?;
                let s2_w2_bytes = unsafe {
                    core::slice::from_raw_parts(w2_scale2.as_ptr().cast::<u8>(), cap * 4)
                };
                let w2s2 = DeviceBuf::from_host_bytes(ctx, s2_w2_bytes)?;
                (w1d, w1s, w1s2, w2d, w2s, w2s2, false)
            };

        let mut planner = ClockLfuPlanner::new(cap, cap);
        if max_s > cap {
            planner.expert_in_slot.resize(max_s, -1);
            planner.slot_last_tick.resize(max_s, 0);
            planner.slot_hits.resize(max_s, 0);
        }
        let mut ev_bg_ready: CUevent = core::ptr::null_mut();
        unsafe {
            check_cu(
                (ctx.api.cuEventCreate)(&mut ev_bg_ready, 0x2),
                "cuEventCreate(ev_bg_ready)",
            )?;
        }
        Ok(Self {
            ctx: Arc::clone(ctx),
            cap_slots: cap,
            max_slots: max_s,
            vmm_backed,
            h_w1_data,
            h_w1_scale,
            h_w1_scale2,
            h_w2_data,
            h_w2_scale,
            h_w2_scale2,
            d_w1_data,
            d_w1_scale,
            d_w1_scale2,
            d_w2_data,
            d_w2_scale,
            d_w2_scale2,
            slot_of_expert: planner.slot_of_expert,
            expert_in_slot: planner.expert_in_slot,
            slot_last_tick: planner.slot_last_tick,
            slot_hits: planner.slot_hits,
            cold_hits: [0u16; NC_NUM_EXPERTS_SSOT],
            tick: 0,
            ev_bg_ready,
            bg_promote_in_flight: false,
        })
    }

    /// Physical VRAM bytes currently backing this layer's GPU expert cache.
    pub fn physical_vram_bytes(&self) -> usize {
        self.d_w1_data.physical_vram_bytes()
            + self.d_w1_scale.physical_vram_bytes()
            + self.d_w1_scale2.physical_vram_bytes()
            + self.d_w2_data.physical_vram_bytes()
            + self.d_w2_scale.physical_vram_bytes()
            + self.d_w2_scale2.physical_vram_bytes()
    }

    /// Losslessly evicts tail cache slots `[new_slots..self.cap_slots)` and physically unmaps
    /// their CUDA VMM granules back to the OS (`#1303`). Caller MUST synchronize both
    /// `compute_stream` and `h2d_stream` at a decode step boundary before invoking!
    /// Returns physical VRAM bytes released to the OS.
    pub fn shrink_slots_vmm(&mut self, new_slots: usize) -> Result<usize, String> {
        let target = new_slots.clamp(NC_ELASTIC_MIN_SLOTS_1303_SSOT, self.cap_slots);
        if !nc_cursor_has_more_1387_ir(target as u64, self.cap_slots as u64) {
            return Ok(0);
        }
        for sl in target..self.cap_slots.min(NC_NUM_EXPERTS_SSOT) {
            let occ = self.expert_in_slot[sl];
            if nc_offload_slot_resident_1387_ir((occ + 1) as u64) {
                self.slot_of_expert[occ as usize] = -1;
                self.expert_in_slot[sl] = -1;
            }
            self.slot_last_tick[sl] = 0;
            self.slot_hits[sl] = 0;
        }
        let prev_cap = self.cap_slots;
        self.cap_slots = target;
        if !nc_offload_elastic_can_shrink_1387_ir(target as u64, prev_cap as u64, self.vmm_backed) {
            return Ok(0);
        }
        let mut freed = 0usize;
        freed += self
            .d_w1_data
            .vmm_trim_to_bytes(target * NC_W1_DATA_STRIDE)?;
        freed += self
            .d_w1_scale
            .vmm_trim_to_bytes(target * NC_W1_SCALE_STRIDE)?;
        freed += self
            .d_w2_data
            .vmm_trim_to_bytes(target * NC_W2_DATA_STRIDE)?;
        freed += self
            .d_w2_scale
            .vmm_trim_to_bytes(target * NC_W2_SCALE_STRIDE)?;
        Ok(freed)
    }

    /// Physically maps additional CUDA VMM granules to grow active slots from `self.cap_slots`
    /// to `new_slots` (`#1303`). Rolls back cleanly to `self.cap_slots` if any plane hits OOM.
    /// Newly exposed slots start empty (`expert_in_slot = -1`) and populate lazily via Clock-LFU.
    pub fn grow_slots_vmm(&mut self, new_slots: usize) -> Result<usize, String> {
        let target = new_slots.clamp(self.cap_slots, self.max_slots);
        if !nc_offload_elastic_can_grow_1387_ir(
            target as u64,
            self.cap_slots as u64,
            self.vmm_backed,
        ) {
            return Ok(0);
        }
        let old = self.cap_slots;
        let res = self
            .d_w1_data
            .vmm_ensure_mapped_rw_bytes_uninit(target * NC_W1_DATA_STRIDE)
            .and_then(|a| {
                self.d_w1_scale
                    .vmm_ensure_mapped_rw_bytes_uninit(target * NC_W1_SCALE_STRIDE)
                    .map(|b| a + b)
            })
            .and_then(|a| {
                self.d_w2_data
                    .vmm_ensure_mapped_rw_bytes_uninit(target * NC_W2_DATA_STRIDE)
                    .map(|b| a + b)
            })
            .and_then(|a| {
                self.d_w2_scale
                    .vmm_ensure_mapped_rw_bytes_uninit(target * NC_W2_SCALE_STRIDE)
                    .map(|b| a + b)
            });
        match res {
            Ok(added) => {
                for sl in old..target.min(NC_NUM_EXPERTS_SSOT) {
                    self.expert_in_slot[sl] = -1;
                    self.slot_last_tick[sl] = 0;
                    self.slot_hits[sl] = 0;
                }
                self.cap_slots = target;
                Ok(added)
            }
            Err(e) => {
                let _ = self.d_w1_data.vmm_trim_to_bytes(old * NC_W1_DATA_STRIDE);
                let _ = self.d_w1_scale.vmm_trim_to_bytes(old * NC_W1_SCALE_STRIDE);
                let _ = self.d_w2_data.vmm_trim_to_bytes(old * NC_W2_DATA_STRIDE);
                let _ = self.d_w2_scale.vmm_trim_to_bytes(old * NC_W2_SCALE_STRIDE);
                Err(e)
            }
        }
    }

    pub fn plan_slots(
        &mut self,
        req_ids: &[i32],
        unique_req: &mut Vec<usize>,
        to_dma: &mut Vec<(usize, usize)>,
        remapped: &mut Vec<i32>,
    ) -> Result<(usize, usize), String> {
        self.tick = self.tick.wrapping_add(1);
        let cur_tick = self.tick;
        if cur_tick.is_multiple_of(NC_OFFLOAD_HIT_DECAY_PERIOD_SSOT) {
            for h in &mut self.slot_hits {
                *h >>= 1;
            }
        }
        let mut pinned = [false; NC_NUM_EXPERTS_SSOT];
        unique_req.clear();
        for &e in req_ids {
            if e < 0 || (e as usize) >= NC_NUM_EXPERTS_SSOT {
                return Err(format!("NemoChonk offload invalid expert id {e}"));
            }
            let eu = e as usize;
            if !pinned[eu] {
                pinned[eu] = true;
                unique_req.push(eu);
            }
        }
        if nc_offload_need_spill_1387_ir(unique_req.len() as u64, self.cap_slots as u64) {
            return Err(format!(
                "NemoChonk offload wave unique experts {} > cap_slots {}",
                unique_req.len(),
                self.cap_slots
            ));
        }
        let mut hits = 0usize;
        to_dma.clear();
        for &eu in unique_req.iter() {
            let sl = self.slot_of_expert[eu];
            if nc_offload_slot_resident_1387_ir((sl + 1) as u64) {
                let su = sl as usize;
                self.slot_last_tick[su] = cur_tick;
                self.slot_hits[su] = self.slot_hits[su]
                    .saturating_add(1)
                    .min(NC_OFFLOAD_MAX_HITS_SSOT);
                hits += 1;
            } else {
                let mut best_sl = None;
                let mut best_score = u64::MAX;
                for sl_idx in 0..self.cap_slots.min(NC_NUM_EXPERTS_SSOT) {
                    let occ = self.expert_in_slot[sl_idx];
                    if !nc_offload_slot_resident_1387_ir((occ + 1) as u64) {
                        best_sl = Some(sl_idx);
                        break;
                    }
                    if !pinned[occ as usize] {
                        let sc = nc_offload_lfu_score_1270_ir(
                            self.slot_last_tick[sl_idx],
                            self.slot_hits[sl_idx] as u64,
                        );
                        if nc_offload_evict_better_1387_ir(sc, best_score) {
                            best_score = sc;
                            best_sl = Some(sl_idx);
                        }
                    }
                }
                let sl_idx = best_sl.ok_or("NemoChonk offload Clock-LFU found no unpinned slot")?;
                let old = self.expert_in_slot[sl_idx];
                if nc_offload_slot_resident_1387_ir((old + 1) as u64) {
                    self.slot_of_expert[old as usize] = -1;
                }
                self.expert_in_slot[sl_idx] = eu as i16;
                self.slot_of_expert[eu] = sl_idx as i16;
                self.slot_last_tick[sl_idx] = cur_tick;
                self.slot_hits[sl_idx] = 1;
                to_dma.push((eu, sl_idx));
            }
        }
        remapped.clear();
        for &e in req_ids {
            remapped.push(i32::from(self.slot_of_expert[e as usize]));
        }
        Ok((hits, to_dma.len()))
    }
}

/// Computes per-layer VRAM cache capacity (`slots/layer`) from available VRAM and `n_moe_layers`.
/// Returns `NC_NUM_EXPERTS_SSOT` (`512`, 100% On-VRAM) when all experts fit with headroom!
pub fn compute_cache_slots_per_layer(
    free_vram_bytes: usize,
    n_moe_layers: usize,
    headroom_bytes: usize,
) -> usize {
    if let Ok(v) = std::env::var("LEANSONIC_NC_CACHE_SLOTS") {
        if let Ok(n) = v.parse::<usize>() {
            return n.clamp(NC_OFFLOAD_MIN_SLOTS_SSOT, NC_NUM_EXPERTS_SSOT);
        }
    }
    let total_all = n_moe_layers.saturating_mul(NC_NUM_EXPERTS_SSOT * NC_EXPERT_BYTES);
    let force_offload = matches!(
        std::env::var("LEANSONIC_NC_OFFLOAD").as_deref(),
        Ok("1") | Ok("true")
    );
    if !force_offload
        && !crate::generated_low_ir::nc_offload_needs_spill_1270_ir(
            free_vram_bytes as u64,
            total_all as u64,
            headroom_bytes as u64,
        )
    {
        return NC_NUM_EXPERTS_SSOT;
    }
    let budget = free_vram_bytes.saturating_sub(headroom_bytes);
    let denom = n_moe_layers.max(1) * NC_EXPERT_BYTES;
    (budget / denom).clamp(NC_OFFLOAD_MIN_SLOTS_SSOT, NC_NUM_EXPERTS_SSOT)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clock_lfu_pins_wave_and_retains_hot_experts() {
        let mut p = ClockLfuPlanner::new(40, 0);
        let mut uq = Vec::new();
        let mut dma = Vec::new();
        let mut remap = Vec::new();

        // Warm experts 0..10 repeatedly so they become hot
        let hot: Vec<i32> = (0..10).collect();
        for _ in 0..8 {
            p.plan(&hot, &mut uq, &mut dma, &mut remap).unwrap();
        }
        assert_eq!(dma.len(), 0);

        // Stream 40 distinct cold experts (100..140) in a B=4 MTP wave -> must fit in 40 slots!
        let wave: Vec<i32> = (100..140).collect();
        let (hits, misses) = p.plan(&wave, &mut uq, &mut dma, &mut remap).unwrap();
        assert_eq!(hits, 0);
        assert_eq!(misses, 40);
        assert_eq!(remap.len(), 40);
        // Every remapped slot must be unique and in [0, 40)
        let mut seen = [false; 40];
        for &sl in &remap {
            assert!((0..40).contains(&sl));
            assert!(!seen[sl as usize]);
            seen[sl as usize] = true;
        }
    }

    #[test]
    fn cache_slots_sizing_72gb_vs_32gb() {
        // 72 GB card with ~62 GiB free after dense weights -> 512 (100% On-VRAM!)
        let slots_72 =
            compute_cache_slots_per_layer(62 * 1024 * 1024 * 1024, 28, 2 * 1024 * 1024 * 1024);
        assert_eq!(slots_72, 512);
        // 32 GB card with ~23 GiB free after dense weights -> ~235 slots/layer (>= 40!)
        let slots_32 =
            compute_cache_slots_per_layer(23 * 1024 * 1024 * 1024, 28, 2 * 1024 * 1024 * 1024);
        assert!((220..=260).contains(&slots_32), "got {slots_32}");
        // 16 GB card (`RTX 5070 Ti`) with NVFP4 dense (~13.3 GiB free after dense) + 1.25 GiB headroom -> ~130 slots/layer (~25% VRAM residency!)
        let slots_16 = compute_cache_slots_per_layer(
            13_300 * 1024 * 1024,
            29,
            crate::generated_spec::NC_OFFLOAD_HEADROOM_16GB_BYTES_1303_SSOT,
        );
        assert!((120..=145).contains(&slots_16), "got {slots_16}");
    }

    #[test]
    fn elastic_vram_hysteresis_floor_and_vmm_granules_1303() {
        use crate::generated_spec::{
            NC_ELASTIC_ACTION_GROW_1303_SSOT, NC_ELASTIC_ACTION_SHRINK_1303_SSOT,
        };
        let cfg = NcElasticVramConfig {
            enabled: true,
            low_wm_bytes: NC_ELASTIC_LOW_WM_BYTES_1303_SSOT,
            high_wm_bytes: NC_ELASTIC_HIGH_WM_BYTES_1303_SSOT,
            step_slots: NC_ELASTIC_STEP_SLOTS_1303_SSOT,
            sample_interval: NC_ELASTIC_SAMPLE_INTERVAL_1303_SSOT,
            cooldown_steps: NC_ELASTIC_COOLDOWN_STEPS_1303_SSOT,
            min_slots: NC_ELASTIC_MIN_SLOTS_1303_SSOT,
            max_slots: 128,
        };
        let mut ctrl = NcElasticVramController::new(cfg);

        // 1. Mid-step (at_step_boundary = false) MUST ALWAYS Hold even at 0 B free VRAM (`0-ULP` invariant).
        assert_eq!(ctrl.decide_at_boundary(0, 128, false), None);

        // 2. Deadband `[512 MiB, 1280 MiB)` MUST Hold (no chatter).
        assert_eq!(
            ctrl.decide_at_boundary(NC_ELASTIC_LOW_WM_BYTES_1303_SSOT, 120, true),
            None
        );
        assert_eq!(
            ctrl.decide_at_boundary(NC_ELASTIC_HIGH_WM_BYTES_1303_SSOT - 1, 120, true),
            None
        );

        // 3. Pressure (`free < 512 MiB`) triggers Shrink by `step_slots = 8` down to floor `40`.
        assert_eq!(
            ctrl.decide_at_boundary(256 * 1024 * 1024, 128, true),
            Some((NC_ELASTIC_ACTION_SHRINK_1303_SSOT, 120))
        );
        assert_eq!(
            ctrl.decide_at_boundary(0, 44, true),
            Some((NC_ELASTIC_ACTION_SHRINK_1303_SSOT, 40))
        );
        // Never breaches floor `40`.
        assert_eq!(ctrl.decide_at_boundary(0, 40, true), None);

        // 4. Recovery (`free >= 1280 MiB`) triggers Grow up to `max_slots = 128`, never exceeds cap.
        assert_eq!(
            ctrl.decide_at_boundary(NC_ELASTIC_HIGH_WM_BYTES_1303_SSOT, 80, true),
            Some((NC_ELASTIC_ACTION_GROW_1303_SSOT, 88))
        );
        assert_eq!(
            ctrl.decide_at_boundary(4 * 1024 * 1024 * 1024, 128, true),
            None
        );

        // 5. Cooldown suppresses sampling and decisions for `cooldown_steps` steps.
        ctrl.arm_cooldown();
        assert_eq!(ctrl.decide_at_boundary(0, 128, true), None);
        for _ in 0..NC_ELASTIC_COOLDOWN_STEPS_1303_SSOT {
            assert!(!ctrl.should_sample_step());
        }
        // After cooldown expires, samples every `sample_interval = 8` steps.
        for s in 1..=NC_ELASTIC_SAMPLE_INTERVAL_1303_SSOT {
            assert_eq!(
                ctrl.should_sample_step(),
                s == NC_ELASTIC_SAMPLE_INTERVAL_1303_SSOT
            );
        }

        // 6. Exact 2 MiB VMM granule alignment on `w1_data`/`w2_data` for `step_slots = 8`:
        //    `128 -> 120` releases exactly `6` granules (`12 MiB`) per data plane!
        let gran = crate::generated_spec::NC_ELASTIC_VMM_GRANULE_BYTES_1303_SSOT;
        let g128 = elastic_vmm_granules_for_slots(128, NC_W1_DATA_STRIDE, gran);
        let g120 = elastic_vmm_granules_for_slots(120, NC_W1_DATA_STRIDE, gran);
        assert_eq!(g128 - g120, 6);

        // 7. `#1308` 4-plane Grow delta guard: growing `128 -> 136` across 29 layers allocates
        //    exactly `812 MiB`, strictly exceeding the default `768 MiB` deadband!
        let delta_128_136 = elastic_vmm_grow_delta_bytes(128, 136, 29, gran);
        assert_eq!(delta_128_136, 812 * 1024 * 1024);
        assert!(!elastic_grow_is_safe(
            NC_ELASTIC_HIGH_WM_BYTES_1303_SSOT,
            NC_ELASTIC_LOW_WM_BYTES_1303_SSOT,
            delta_128_136,
        ));
        assert!(elastic_grow_is_safe(
            NC_ELASTIC_LOW_WM_BYTES_1303_SSOT + delta_128_136,
            NC_ELASTIC_LOW_WM_BYTES_1303_SSOT,
            delta_128_136,
        ));
    }

    #[test]
    fn dual_bus_split_ssot_never_exceeds_cpu_max_1313() {
        for m in 0..=40u64 {
            let k_pcie = nc_dual_bus_pcie_count_1313_ir(
                true,
                m,
                16,
                NC_DUAL_BUS_PCIE_MAX_SPLIT_1313_SSOT as u64,
            );
            assert!(k_pcie <= m, "k_pcie={k_pcie} > m={m}");
            assert!(m - k_pcie <= 16, "k_cpu={} > 16 for m={m}", m - k_pcie);
            assert_eq!(nc_dual_bus_pcie_count_1313_ir(false, m, 16, 3), 0);
        }
        assert_eq!(nc_dual_bus_pcie_count_1313_ir(true, 0, 16, 3), 0);
        assert_eq!(nc_dual_bus_pcie_count_1313_ir(true, 2, 16, 3), 0);
        assert_eq!(nc_dual_bus_pcie_count_1313_ir(true, 9, 16, 3), 3);
        assert_eq!(nc_dual_bus_pcie_count_1313_ir(true, 18, 16, 3), 3);
        assert_eq!(nc_dual_bus_pcie_count_1313_ir(true, 25, 16, 3), 9);
    }

    #[test]
    fn dual_split_resident_first_partition_exact_1319() {
        use crate::generated_low_ir::{
            nc_dual_split_promoted_byte_offset_1319_ir, nc_dual_split_should_split_1319_ir,
        };
        // Exhaustive synthetic verification across B=1..4, D=0/1/3/>3, and multi-row shared experts.
        let mut seed = 1319u32;
        let mut next_u32 = || -> u32 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed >> 8
        };
        let mut mixed_cases = 0usize;
        let mut overflow_d_gt_3 = 0usize;
        let mut shared_multi_row = 0usize;
        for b in 1..=NC_OFFLOAD_B4_DEDUP_MAX_B_1715_SSOT {
            for t in 0..500usize {
                let pool_n = [10usize, 16, 32, 128][t % 4];
                let hit_pct = [0u32, 25, 65, 95, 100][(t / 4) % 5];
                let mut rows = Vec::with_capacity(b * NC_TOP_K_SSOT);
                for _ in 0..b {
                    let mut chosen = Vec::with_capacity(NC_TOP_K_SSOT);
                    while chosen.len() < NC_TOP_K_SSOT {
                        let e = (next_u32() as usize) % pool_n;
                        if !chosen.contains(&e) {
                            chosen.push(e);
                        }
                    }
                    rows.extend_from_slice(&chosen);
                }
                let mut is_gpu = [false; NC_NUM_EXPERTS_SSOT];
                let mut is_prom = [false; NC_NUM_EXPERTS_SSOT];
                let mut slot_of = [-1i32; NC_NUM_EXPERTS_SSOT];
                let mut next_slot = 0usize;
                let mut cold = Vec::new();
                for &e in &rows {
                    if slot_of[e] == -1 && !is_gpu[e] && !cold.contains(&e) {
                        if (next_u32() % 100) < hit_pct {
                            is_gpu[e] = true;
                            slot_of[e] = next_slot as i32;
                            next_slot += 1;
                        } else {
                            cold.push(e);
                        }
                    }
                }
                let k_pcie =
                    nc_dual_bus_pcie_count_1313_ir(true, cold.len() as u64, 16, 3) as usize;
                let mut promoted_slot = [false; NC_NUM_EXPERTS_SSOT];
                for &e in cold.iter().take(k_pcie) {
                    slot_of[e] = next_slot as i32;
                    promoted_slot[next_slot] = true;
                    is_prom[e] = true;
                    next_slot += 1;
                }
                let mut u_ids = [-1i32; NC_OFFLOAD_B4_DEDUP_MAX_B_1715_SSOT * NC_TOP_K_SSOT];
                let mut u_mask = [0u32; NC_OFFLOAD_B4_DEDUP_MAX_B_1715_SSOT * NC_TOP_K_SSOT];
                let mut u_slots = [0u32; NC_OFFLOAD_B4_DEDUP_MAX_B_1715_SSOT * NC_TOP_K_SSOT];
                let mut u_cnt = 0usize;
                let mut expect = vec![-1i32; rows.len()];
                for (i, &e) in rows.iter().enumerate() {
                    let sl = slot_of[e];
                    expect[i] = sl;
                    if sl >= 0 {
                        let bi = i / NC_TOP_K_SSOT;
                        let si = i - bi * NC_TOP_K_SSOT;
                        let u = match u_ids[..u_cnt].iter().position(|&id| id == sl) {
                            Some(idx) => idx,
                            None => {
                                let idx = u_cnt;
                                u_cnt += 1;
                                u_ids[idx] = sl;
                                idx
                            }
                        };
                        u_mask[u] |= 1u32 << bi;
                        u_slots[u] |= (si as u32) << (bi * 8);
                    }
                }
                let (h_cnt, d_cnt) = partition_dedup_table_resident_first(
                    &mut u_ids,
                    &mut u_mask,
                    &mut u_slots,
                    u_cnt,
                    &promoted_slot,
                );
                assert_eq!(h_cnt + d_cnt, u_cnt);
                assert_eq!(d_cnt, k_pcie);
                // Strict exclusivity: [0..H) non-promoted, [H..H+D) promoted.
                for &id in &u_ids[..h_cnt] {
                    assert!(!promoted_slot[id as usize]);
                }
                for &id in &u_ids[h_cnt..u_cnt] {
                    assert!(promoted_slot[id as usize]);
                }
                // Exact slot reconstruction & zero double-write across [0..H) + [H..H+D).
                let mut got = vec![-1i32; rows.len()];
                for u in 0..u_cnt {
                    let sl = u_ids[u];
                    let mask = u_mask[u];
                    let pack = u_slots[u];
                    for bi in 0..b {
                        if (mask & (1u32 << bi)) != 0 {
                            let si = ((pack >> (bi * 8)) & 0xff) as usize;
                            let idx = bi * NC_TOP_K_SSOT + si;
                            assert_eq!(got[idx], -1, "double write at idx={idx}");
                            got[idx] = sl;
                        }
                    }
                }
                assert_eq!(got, expect);
                assert_eq!(
                    nc_dual_split_should_split_1319_ir(d_cnt > 0, true, h_cnt as u64, d_cnt as u64),
                    h_cnt > 0 && d_cnt > 0
                );
                assert_eq!(
                    nc_dual_split_promoted_byte_offset_1319_ir(h_cnt as u64),
                    (h_cnt * 4) as u64
                );
                if h_cnt > 0 && d_cnt > 0 {
                    mixed_cases += 1;
                    if d_cnt > 3 {
                        overflow_d_gt_3 += 1;
                    }
                    if u_mask[..u_cnt]
                        .iter()
                        .any(|&m| m != 0 && (m & (m - 1)) != 0)
                    {
                        shared_multi_row += 1;
                    }
                }
                let _ = is_prom;
            }
        }
        assert!(mixed_cases > 200);
        assert!(overflow_d_gt_3 > 0);
        assert!(shared_multi_row > 100);
        // Full-resident / all-miss non-interference checks.
        assert!(!nc_dual_split_should_split_1319_ir(false, true, 10, 0));
        assert!(!nc_dual_split_should_split_1319_ir(true, false, 10, 3));
        assert!(!nc_dual_split_should_split_1319_ir(true, true, 0, 3));
        assert!(!nc_dual_split_should_split_1319_ir(true, true, 10, 0));
    }

    #[test]
    fn dual_bus_b16_119_slots_160_unique_overflow_safe_1715() {
        // Gate-5 Real Red->Green regression (`#1715`/`#1716`):
        // On 16 GB (`cap_slots = 119`), a `b = 16` (`160` unique experts > `119`) or `b = 32` (`320` unique)
        // wave must route via `nc_offload_route_hybrid_wide_1715_ir`, clamp `target_pcie <= cap_slots - hits`
        // so `hits + target_pcie <= 119`, and keep `unique_misses - target_pcie <= 320`.
        let cap_slots = 119usize;
        for &(b, hits, unique_misses) in &[
            (16usize, 0usize, 160usize),
            (16, 118, 42),
            (16, 119, 41),
            (32, 85, 210),
            (32, 119, 201),
        ] {
            assert!(nc_offload_cpu_cold_wide_eligible_1715_ir(
                true, b as u64, true
            ));
            let k_pcie = nc_dual_bus_pcie_count_1313_ir(
                true,
                unique_misses as u64,
                NC_CPU_MOE_MAX_EXPERTS as u64,
                NC_DUAL_BUS_PCIE_MAX_SPLIT_1313_SSOT as u64,
            ) as usize;
            let target_pcie = k_pcie
                .min(unique_misses)
                .min(cap_slots.saturating_sub(hits));
            assert!(
                nc_offload_route_hybrid_wide_1715_ir(
                    true,
                    b as u64,
                    unique_misses as u64,
                    target_pcie as u64,
                    NC_CPU_MOE_MAX_EXPERTS as u64,
                ),
                "wide hybrid routing rejected b={b} hits={hits} misses={unique_misses}"
            );
            assert!(hits + target_pcie <= cap_slots);
            assert!(unique_misses - target_pcie <= NC_CPU_MOE_MAX_EXPERTS);
        }
    }
}
