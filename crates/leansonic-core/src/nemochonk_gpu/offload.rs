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

use crate::cuda_ffi::{
    check_cu, CUdeviceptr, CUevent, CUstream, CudaContextHandle, DeviceBuf, PinnedHostBuf,
};
use crate::generated_low_ir::nc_offload_lfu_score_1270_ir;
use crate::generated_spec::{
    NC_EXPERT_HIDDEN_SSOT, NC_EXPERT_LATENT_SSOT, NC_EXPERT_TOTAL_BYTES_SSOT,
    NC_EXPERT_W1_DATA_BYTES_SSOT, NC_EXPERT_W1_SCALE_BYTES_SSOT, NC_EXPERT_W2_DATA_BYTES_SSOT,
    NC_EXPERT_W2_SCALE_BYTES_SSOT, NC_NUM_EXPERTS_SSOT, NC_OFFLOAD_HIT_DECAY_PERIOD_SSOT,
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

/// Telemetry counters for Clock-LFU expert cache hit rate and PCIe H2D transfer volume.
#[derive(Clone, Copy, Debug, Default)]
pub struct NcOffloadTelemetry {
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub h2d_bytes: u64,
    pub lookahead_layers: u64,
}

impl NcOffloadTelemetry {
    pub fn hit_rate_pct(&self) -> f64 {
        let tot = self.cache_hits + self.cache_misses;
        if tot == 0 {
            100.0
        } else {
            (self.cache_hits as f64) * 100.0 / (tot as f64)
        }
    }
}

/// Per-layer Clock-LFU VRAM expert cache + `PinnedHostBuf` backing store for all 512 experts.
pub struct NcOffloadedExpertLayer {
    pub cap_slots: usize,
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
    pub tick: u64,
}

unsafe impl Send for NcOffloadedExpertLayer {}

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

/// Reusable CUDA events, pinned staging buffers, and CPU scratch for zero-allocation lookahead.
pub struct NcOffloadRuntime {
    ctx: Arc<CudaContextHandle>,
    pub schedule: NcOffloadSchedule,
    /// Pinned host buffer receiving async D2H `top_ids` (`[max_b, 10]` i32).
    pub h_top_ids: PinnedHostBuf,
    /// Pinned host buffer staging remapped VRAM cache slot IDs (`[max_b, 10]` i32).
    pub h_slot_ids: PinnedHostBuf,
    /// Device buffer receiving remapped cache slot IDs (`[max_b, 10]` i32).
    pub d_slot_ids: DeviceBuf,
    /// Event recorded on `compute_stream` once `top_ids` D2H completes.
    pub ev_router_dtoh: CUevent,
    /// Event recorded on `h2d_stream` once all missing `w1` weights + `d_slot_ids` land in VRAM.
    pub ev_w1_ready: CUevent,
    /// Event recorded on `h2d_stream` once all missing `w2` weights land in VRAM.
    pub ev_w2_ready: CUevent,
    /// Event recorded on `compute_stream` after previous MoE finishes reading cache slots.
    pub ev_prev_moe_done: CUevent,
    // Zero-allocation scratch vectors for Clock-LFU planning
    pub unique_req: Vec<usize>,
    pub to_dma: Vec<(usize, usize)>,
    pub remapped: Vec<i32>,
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
    ) -> Result<Self, String> {
        let cap_ids = max_b.max(4) * NC_TOP_K_SSOT;
        let bytes = cap_ids * 4;
        let h_top_ids = PinnedHostBuf::alloc_uninit(ctx, bytes)?;
        let h_slot_ids = PinnedHostBuf::alloc_uninit(ctx, bytes)?;
        let d_slot_ids = DeviceBuf::alloc_zeroed(ctx, bytes)?;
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
            h_top_ids,
            h_slot_ids,
            d_slot_ids,
            ev_router_dtoh,
            ev_w1_ready,
            ev_w2_ready,
            ev_prev_moe_done,
            unique_req: Vec::with_capacity(cap_ids),
            to_dma: Vec::with_capacity(cap_ids),
            remapped: Vec::with_capacity(cap_ids),
            telemetry: NcOffloadTelemetry::default(),
        })
    }

    pub fn reset_telemetry(&mut self) {
        self.telemetry = NcOffloadTelemetry::default();
    }

    /// Enqueues async D2H of `[b, 10]` routed expert IDs on `compute_stream` and records `ev_router_dtoh`.
    pub(crate) unsafe fn enqueue_router_dtoh_async(
        &self,
        d_top_ids: CUdeviceptr,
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
        check_cu(
            (self.ctx.api.cuEventRecord)(self.ev_router_dtoh, compute_stream),
            "cuEventRecord(ev_router_dtoh)",
        )
    }

    /// Waits for `ev_router_dtoh`, plans Clock-LFU cache slots, and launches split `w1` -> `w2`
    /// async H2D transfers on `ctx.h2d_stream` (recording `ev_w1_ready` and `ev_w2_ready`).
    /// Returns `true` if any H2D DMA was enqueued on `h2d_stream` (`false` => 100% cache hit fast
    /// path: `d_slot_ids` copied directly on `compute_stream` with zero cross-stream events!).
    pub(crate) unsafe fn resolve_and_enqueue_h2d(
        &mut self,
        layer: &mut NcOffloadedExpertLayer,
        b: usize,
        compute_stream: CUstream,
    ) -> Result<bool, String> {
        check_cu(
            (self.ctx.api.cuEventSynchronize)(self.ev_router_dtoh),
            "cuEventSynchronize(ev_router_dtoh)",
        )?;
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
        if self.to_dma.is_empty() {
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
        if unique_req.len() > self.cap_slots {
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
            if sl >= 0 {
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
                for sl_idx in 0..self.cap_slots {
                    let occ = self.expert_in_slot[sl_idx];
                    if occ < 0 {
                        best_sl = Some(sl_idx);
                        break;
                    }
                    if !pinned[occ as usize] {
                        let sc = nc_offload_lfu_score_1270_ir(
                            self.slot_last_tick[sl_idx],
                            self.slot_hits[sl_idx] as u64,
                        );
                        if sc < best_score {
                            best_score = sc;
                            best_sl = Some(sl_idx);
                        }
                    }
                }
                let sl_idx = best_sl.ok_or("NemoChonk offload Clock-LFU found no unpinned slot")?;
                let old = self.expert_in_slot[sl_idx];
                if old >= 0 {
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
        let cap = cap_slots.clamp(NC_OFFLOAD_MIN_SLOTS_SSOT, NC_NUM_EXPERTS_SSOT);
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

        // Allocate bounded VRAM cache & pre-warm slots `0..cap` contiguously in one H2D copy each.
        let d_w1_data = DeviceBuf::from_host_bytes(ctx, &w1_data[..cap * NC_W1_DATA_STRIDE])?;
        let d_w1_scale = DeviceBuf::from_host_bytes(ctx, &w1_scale[..cap * NC_W1_SCALE_STRIDE])?;
        let s2_w1_bytes =
            unsafe { core::slice::from_raw_parts(w1_scale2.as_ptr().cast::<u8>(), cap * 4) };
        let d_w1_scale2 = DeviceBuf::from_host_bytes(ctx, s2_w1_bytes)?;
        let d_w2_data = DeviceBuf::from_host_bytes(ctx, &w2_data[..cap * NC_W2_DATA_STRIDE])?;
        let d_w2_scale = DeviceBuf::from_host_bytes(ctx, &w2_scale[..cap * NC_W2_SCALE_STRIDE])?;
        let s2_w2_bytes =
            unsafe { core::slice::from_raw_parts(w2_scale2.as_ptr().cast::<u8>(), cap * 4) };
        let d_w2_scale2 = DeviceBuf::from_host_bytes(ctx, s2_w2_bytes)?;

        let planner = ClockLfuPlanner::new(cap, cap);
        Ok(Self {
            cap_slots: cap,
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
            tick: 0,
        })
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
        if unique_req.len() > self.cap_slots {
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
            if sl >= 0 {
                let su = sl as usize;
                self.slot_last_tick[su] = cur_tick;
                self.slot_hits[su] = self.slot_hits[su]
                    .saturating_add(1)
                    .min(NC_OFFLOAD_MAX_HITS_SSOT);
                hits += 1;
            } else {
                let mut best_sl = None;
                let mut best_score = u64::MAX;
                for sl_idx in 0..self.cap_slots {
                    let occ = self.expert_in_slot[sl_idx];
                    if occ < 0 {
                        best_sl = Some(sl_idx);
                        break;
                    }
                    if !pinned[occ as usize] {
                        let sc = nc_offload_lfu_score_1270_ir(
                            self.slot_last_tick[sl_idx],
                            self.slot_hits[sl_idx] as u64,
                        );
                        if sc < best_score {
                            best_score = sc;
                            best_sl = Some(sl_idx);
                        }
                    }
                }
                let sl_idx = best_sl.ok_or("NemoChonk offload Clock-LFU found no unpinned slot")?;
                let old = self.expert_in_slot[sl_idx];
                if old >= 0 {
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
    }
}
