//! Issue #338: 4-Way `0-ULP` (`AVX-512 == AVX2 == Scalar == Blackwell`)
//! Async 2-Stage PCIe DMA Ring + Host CPU AVX-512/AVX2 Hybrid Spilled MoE Prefill.
//!
//! Backed by constructive Lean 4 proofs in `spec/LeanSonic/Proofs/CpuAvxMoe.lean`:
//! - `four_way_dot_0ulp_eq`, `hybrid_expert_partition_disjoint_complete`,
//!   `hybrid_split_invariant_0ulp`, `async_dma_2stage_ring_hazard_free`,
//!   `hybrid_pcie_cpu_split_strictly_beats_single_tier`.

use super::*;
use crate::cpu_avx_moe::{
    CpuDecodeExpertJob, CpuExpertJob, CpuIsaTier, CpuMoePool, CpuPrefetchExpert, MAX_POOL_WARM,
    Z24_RECORD_BYTES,
};

pub(crate) const EXPERT_TOTAL_BYTES: usize = crate::generated_spec::Q38_EXPERT_TOTAL_BYTES_SSOT; // 2,918,400 B

#[inline]
pub(crate) fn align256(n: usize) -> usize {
    (n + 255) & !255
}

pub(crate) struct HybridSpilledWorkspace {
    pub(crate) cap_rows: usize,
    pub(crate) isa_tier: CpuIsaTier,
    pub(crate) cpu_share: f64,
    pub(crate) pool: CpuMoePool,
    pub(crate) h_eoff: PinnedHostBuf,
    pub(crate) h_epairs: PinnedHostBuf,
    pub(crate) h_wts11: PinnedHostBuf,
    pub(crate) h_x_i8: PinnedHostBuf,
    pub(crate) h_x_sc: PinnedHostBuf,
    pub(crate) h_x_sum: PinnedHostBuf,
    pub(crate) h_cpu_out: PinnedHostBuf,
    pub(crate) h_cpu_slot10: PinnedHostBuf,
    pub(crate) h_res_tiles: PinnedHostBuf,
    pub(crate) h_dma_ptrs: [PinnedHostBuf; 2],
    pub(crate) h_dma_tiles: [PinnedHostBuf; 2],
    pub(crate) d_res_tiles: DeviceBuf,
    pub(crate) d_dma_ptrs: [DeviceBuf; 2],
    pub(crate) d_dma_tiles: [DeviceBuf; 2],
    pub(crate) dma_ready: [CUevent; 2],
    pub(crate) dma_done: [CUevent; 2],
    pub(crate) ctx: Arc<CudaContextHandle>,
}

impl Drop for HybridSpilledWorkspace {
    fn drop(&mut self) {
        unsafe {
            for e in self.dma_ready.into_iter().chain(self.dma_done) {
                if !e.is_null() {
                    let _ = (self.ctx.api.cuEventDestroy_v2)(e);
                }
            }
        }
    }
}

impl HybridSpilledWorkspace {
    pub(crate) fn alloc(ctx: &Arc<CudaContextHandle>, cap_rows: usize) -> Result<Self, String> {
        let isa_tier = CpuIsaTier::detect();
        let num_workers = std::env::var("LEANSONIC_CPU_MOE_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(|n| n.get().saturating_sub(1).clamp(1, 12))
                    .unwrap_or(4)
            });

        // Probe real H2D PCIe bandwidth on a 4 MiB pinned buffer to pick optimal `cpu_share`
        let cpu_share = if let Ok(v) = std::env::var("LEANSONIC_HYBRID_CPU_SHARE") {
            v.parse::<f64>().unwrap_or(0.45).clamp(0.0, 1.0)
        } else {
            let probe_bytes = 4 * 1024 * 1024;
            let h_probe = PinnedHostBuf::alloc_uninit(ctx, probe_bytes)?;
            let d_probe = DeviceBuf::alloc_uninit(ctx, probe_bytes)?;
            let t0 = Instant::now();
            unsafe {
                for _ in 0..4 {
                    check_cu(
                        (ctx.api.cuMemcpyHtoDAsync_v2)(
                            d_probe.ptr,
                            h_probe.host_ptr.cast(),
                            probe_bytes,
                            ctx.h2d_stream,
                        ),
                        "HtoD(pcie probe)",
                    )?;
                }
            }
            ctx.sync_stream(ctx.h2d_stream)?;
            let dt = t0.elapsed().as_secs_f64().max(1e-6);
            let pcie_gbs = (4.0 * probe_bytes as f64) / dt / 1e9;
            // Roofline proportional split: Gen5/4 x16 (~25-29 GB/s) -> 0.60, Gen4 x4 (~7 GB/s) -> 0.78
            if pcie_gbs < 14.0 {
                0.78
            } else {
                0.60
            }
        };

        let max_tiles = 512 + (Q38_TOP_K * cap_rows).div_ceil(64) + 16;
        let tiles_bytes = max_tiles * 16;
        let ptr_tbl_bytes = 3 * Q38_EXP * 8;

        let mk_ev = || -> Result<CUevent, String> {
            let mut ev: CUevent = core::ptr::null_mut();
            unsafe {
                check_cu(
                    (ctx.api.cuEventCreate)(&mut ev, 2 /* CU_EVENT_DISABLE_TIMING */),
                    "cuEventCreate(hybrid dma)",
                )?;
            }
            Ok(ev)
        };

        let dma_ready = [mk_ev()?, mk_ev()?];
        let dma_done = [mk_ev()?, mk_ev()?];

        Ok(Self {
            cap_rows,
            isa_tier,
            cpu_share,
            pool: CpuMoePool::new(num_workers),
            h_eoff: PinnedHostBuf::alloc_uninit(ctx, (Q38_EXP + 1) * 4)?,
            h_epairs: PinnedHostBuf::alloc_uninit(ctx, cap_rows * Q38_TOP_K * 4)?,
            h_wts11: PinnedHostBuf::alloc_uninit(ctx, cap_rows * (Q38_TOP_K + 1) * 4)?,
            h_x_i8: PinnedHostBuf::alloc_uninit(ctx, cap_rows * Q38_D)?,
            h_x_sc: PinnedHostBuf::alloc_uninit(ctx, cap_rows * (Q38_D / 32) * 4)?,
            h_x_sum: PinnedHostBuf::alloc_uninit(ctx, cap_rows * (Q38_D / 32) * 4)?,
            h_cpu_out: PinnedHostBuf::alloc_uninit(ctx, cap_rows * Q38_TOP_K * Q38_D * 2)?,
            h_cpu_slot10: PinnedHostBuf::alloc_uninit(ctx, cap_rows * Q38_TOP_K * 4)?,
            h_res_tiles: PinnedHostBuf::alloc_uninit(ctx, tiles_bytes)?,
            h_dma_ptrs: [
                PinnedHostBuf::alloc_uninit(ctx, ptr_tbl_bytes)?,
                PinnedHostBuf::alloc_uninit(ctx, ptr_tbl_bytes)?,
            ],
            h_dma_tiles: [
                PinnedHostBuf::alloc_uninit(ctx, tiles_bytes)?,
                PinnedHostBuf::alloc_uninit(ctx, tiles_bytes)?,
            ],
            d_res_tiles: DeviceBuf::alloc_uninit(ctx, tiles_bytes)?,
            d_dma_ptrs: [
                DeviceBuf::alloc_uninit(ctx, ptr_tbl_bytes)?,
                DeviceBuf::alloc_uninit(ctx, ptr_tbl_bytes)?,
            ],
            d_dma_tiles: [
                DeviceBuf::alloc_uninit(ctx, tiles_bytes)?,
                DeviceBuf::alloc_uninit(ctx, tiles_bytes)?,
            ],
            dma_ready,
            dma_done,
            ctx: Arc::clone(ctx),
        })
    }
}

impl Qwen38GpuEngine {
    /// Execute a spilled `Mixed` MoE layer using 4-Way `0-ULP` (`AVX-512 == AVX2 == Scalar == Blackwell`)
    /// Group-32 `S8 × U8 → S32` with 3-way overlap:
    ///   1) Hot VRAM experts on `compute_stream`
    ///   2) Cold GPU-assigned experts via 2-stage Async PCIe DMA ring (`ple_stream` -> `compute_stream`)
    ///   3) Cold CPU-assigned experts via multi-threaded `AVX-512 VNNI / AVX2` worker pool
    ///
    /// Returns `Ok(true)` if executed, or `Ok(false)` to fall back to Track 2 if scratch is too tight.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_run_hybrid_spilled_moe_i8g32(
        &self,
        stream: CUstream,
        bb: &Qwen38BatchBuffers,
        gk: &gdn_wy::GdnWyKernels,
        cold_host_ptrs: &[(u64, u64, u64); Q38_EXP],
        b_count: usize,
        xp_mixed: u64,
        eoff: u64,
        epairs: u64,
        swts: u64,
        mout: u64,
        src_ptr_table: u64,
        up_bases: u32,
        dn_bases: u32,
    ) -> Result<bool, String> {
        if self.hot_env.hybrid_spilled_disabled || b_count < 128 {
            return Ok(false);
        }

        let work_base = bb.work_base_ptr();
        let avail = bb.d_b_down_part.byte_len.saturating_sub(bb.wide_work_off());
        let wide_cap_rows = bb.wide_cap_rows;

        // Partition `bb.work_base_ptr()` for Group-32 INT8 + full `2,560`-col `dpart10` + 2-stage DMA ring
        let x_i8_b = align256(b_count * Q38_D);
        let x_sc_b = align256(b_count * (Q38_D / 32) * 4);
        let x_sum_b = align256(b_count * (Q38_D / 32) * 4);
        let act_i8_b = align256(b_count * Q38_TOP_K * Q38_MOE_FF);
        let act_sc_b = align256(b_count * Q38_TOP_K * (Q38_MOE_FF / 32) * 4);
        let act_sum_b = align256(b_count * Q38_TOP_K * (Q38_MOE_FF / 32) * 4);
        let dpart_b = align256(b_count * Q38_TOP_K * Q38_D * 2);

        let fixed_used = x_i8_b + x_sc_b + x_sum_b + act_i8_b + act_sc_b + act_sum_b + dpart_b;
        let dma_free = avail.saturating_sub(fixed_used);
        let ring_k = (dma_free / (2 * EXPERT_TOTAL_BYTES)).min(4);
        if ring_k == 0 {
            return Ok(false);
        }

        let mut d_x_i8 = work_base;
        let mut d_x_sc = d_x_i8 + x_i8_b as u64;
        let mut d_x_sum = d_x_sc + x_sc_b as u64;
        let mut d_act_i8 = d_x_sum + x_sum_b as u64;
        let mut d_act_sc = d_act_i8 + act_i8_b as u64;
        let mut d_act_sum = d_act_sc + act_sc_b as u64;
        let mut d_dpart10 = d_act_sum + act_sum_b as u64;
        let dma_stage_bytes = ring_k * EXPERT_TOTAL_BYTES;
        let dma_stage_base = [
            d_dpart10 + dpart_b as u64,
            d_dpart10 + (dpart_b + dma_stage_bytes) as u64,
        ];

        // Lazily initialize pinned host workspace
        {
            let mut slot = self.hybrid_spilled.borrow_mut();
            let need_alloc = slot.as_ref().is_none_or(|w| w.cap_rows < wide_cap_rows);
            if need_alloc {
                *slot = Some(HybridSpilledWorkspace::alloc(&self.ctx, wide_cap_rows)?);
            }
        }

        // Step A: Quantize `xp_mixed` -> Group-32 INT8 `(d_x_i8, d_x_sc, d_x_sum)` on `compute_stream`
        let mut xp_in = xp_mixed;
        let mut p_q = kargs![xp_in, d_x_i8, d_x_sc, d_x_sum];
        self.launch_kern(
            stream,
            gk.quantize_x_g32_i8,
            (10, b_count as u32),
            256,
            &mut p_q,
            "q38_quantize_x_g32_i8",
        )?;

        // Step B: D2H routing metadata + quantized activations to pinned host buffers
        let copy_stream = self.ctx.h2d_stream;
        let mut ws_guard = self.hybrid_spilled.borrow_mut();
        let ws = ws_guard.as_mut().unwrap();
        let eoff_bytes = (Q38_EXP + 1) * 4;
        let epairs_bytes = b_count * Q38_TOP_K * 4;
        let wts_bytes = b_count * (Q38_TOP_K + 1) * 4;
        let xi8_bytes = b_count * Q38_D;
        let xsc_bytes = b_count * (Q38_D / 32) * 4;
        self.ctx.sync_stream(stream)?;
        unsafe {
            let d2h = self.ctx.api.cuMemcpyDtoH_v2;
            check_cu(
                d2h(ws.h_eoff.host_ptr.cast(), eoff, eoff_bytes),
                "DtoH(eoff)",
            )?;
            check_cu(
                d2h(ws.h_epairs.host_ptr.cast(), epairs, epairs_bytes),
                "DtoH(epairs)",
            )?;
            check_cu(
                d2h(ws.h_wts11.host_ptr.cast(), swts, wts_bytes),
                "DtoH(wts11)",
            )?;
            check_cu(
                d2h(ws.h_x_i8.host_ptr.cast(), d_x_i8, xi8_bytes),
                "DtoH(x_i8)",
            )?;
            check_cu(
                d2h(ws.h_x_sc.host_ptr.cast(), d_x_sc, xsc_bytes),
                "DtoH(x_sc)",
            )?;
            check_cu(
                d2h(ws.h_x_sum.host_ptr.cast(), d_x_sum, xsc_bytes),
                "DtoH(x_sum)",
            )?;
        }

        // Step C: Build 3-way disjoint-complete expert partition (VRAM / AsyncDMA-GPU / CPU-AVX)
        let eoff_h: &[i32] =
            unsafe { core::slice::from_raw_parts(ws.h_eoff.host_ptr.cast(), Q38_EXP + 1) };
        let epairs_h: &[i32] = unsafe {
            core::slice::from_raw_parts(ws.h_epairs.host_ptr.cast(), b_count * Q38_TOP_K)
        };
        let wts11_h: &[f32] = unsafe {
            core::slice::from_raw_parts(ws.h_wts11.host_ptr.cast(), b_count * (Q38_TOP_K + 1))
        };
        let x_i8_h: &[i8] =
            unsafe { core::slice::from_raw_parts(ws.h_x_i8.host_ptr.cast(), b_count * Q38_D) };
        let x_sc_h: &[f32] = unsafe {
            core::slice::from_raw_parts(ws.h_x_sc.host_ptr.cast(), b_count * (Q38_D / 32))
        };
        let x_sum_h: &[i32] = unsafe {
            core::slice::from_raw_parts(ws.h_x_sum.host_ptr.cast(), b_count * (Q38_D / 32))
        };

        let mut res_tiles: Vec<[i32; 4]> = Vec::with_capacity(512);
        let mut cold_active: Vec<(usize, usize, usize)> = Vec::with_capacity(512); // (ex, start, end)
        for ex in 0..Q38_EXP {
            let st = eoff_h[ex] as usize;
            let en = eoff_h[ex + 1] as usize;
            if st >= en {
                continue;
            }
            if cold_host_ptrs[ex].0 == 0 {
                // Hot VRAM expert
                let mut pos = st;
                while pos < en {
                    let nxt = (pos + 64).min(en);
                    res_tiles.push([ex as i32, pos as i32, nxt as i32, 0]);
                    pos = nxt;
                }
            } else {
                cold_active.push((ex, st, en));
            }
        }
        // Sort cold experts by descending routed rows: heavy experts -> Async DMA GPU, light experts -> CPU AVX!
        cold_active.sort_unstable_by_key(|a| std::cmp::Reverse(a.2 - a.1));
        let n_cold = cold_active.len();
        let share_bps = (ws.cpu_share * 10_000.0).round().clamp(0.0, 10_000.0) as u64;
        let n_cpu =
            crate::generated_low_ir::q38_hybrid_cpu_expert_split_ir(n_cold as u64, share_bps, true)
                as usize;
        let n_dma = n_cold - n_cpu;
        let dma_experts = &cold_active[..n_dma];
        let cpu_experts = &cold_active[n_dma..];

        let mut cpu_jobs: Vec<CpuExpertJob> = Vec::with_capacity(cpu_experts.len());
        let mut total_cpu_slots = 0usize;
        for &(ex, st, en) in cpu_experts {
            let (gp, up, dp) = cold_host_ptrs[ex];
            cpu_jobs.push(CpuExpertJob {
                gate_ptr: gp as *const u8,
                up_ptr: up as *const u8,
                down_ptr: dp as *const u8,
                start: st,
                end: en,
                compact_off: total_cpu_slots,
            });
            total_cpu_slots += en - st;
        }

        // Launch Hot VRAM experts IMMEDIATELY on `compute_stream`
        let mut zero_u64 = 0u64;
        let mut up_b = up_bases;
        let mut dn_b = dn_bases;
        let mut ep_dev = epairs;
        let mut wts_dev = swts;
        let mut col_blk0 = 0i32;
        let mut out_stride = Q38_D as i32;

        if !res_tiles.is_empty() {
            let n_rt = res_tiles.len();
            let rt_bytes = n_rt * 16;
            unsafe {
                core::ptr::copy_nonoverlapping(
                    res_tiles.as_ptr().cast::<u8>(),
                    ws.h_res_tiles.host_ptr,
                    rt_bytes,
                );
                check_cu(
                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                        ws.d_res_tiles.ptr,
                        ws.h_res_tiles.host_ptr.cast(),
                        rt_bytes,
                        stream,
                    ),
                    "HtoD(res_tiles)",
                )?;
            }
            let mut r_gate = src_ptr_table;
            let mut r_up = src_ptr_table + (Q38_EXP * 8) as u64;
            let mut r_down = src_ptr_table + (2 * Q38_EXP * 8) as u64;
            let mut r_tiles = ws.d_res_tiles.ptr;
            let mut p_up = kargs![
                r_gate, zero_u64, zero_u64, r_up, zero_u64, zero_u64, up_b, d_x_i8, d_x_sc,
                d_x_sum, r_tiles, ep_dev, d_act_i8, d_act_sc, d_act_sum
            ];
            let mut p_dn = kargs![
                r_down, zero_u64, zero_u64, dn_b, d_act_i8, d_act_sc, d_act_sum, r_tiles, ep_dev,
                wts_dev, col_blk0, out_stride, d_dpart10
            ];
            unsafe {
                check_cu(
                    (self.ctx.api.cuLaunchKernel)(
                        gk.moe_prefill_i8g32_up_tile64,
                        20,
                        n_rt as u32,
                        1,
                        128,
                        1,
                        1,
                        0,
                        stream,
                        p_up.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "launch(i8g32_up_res)",
                )?;
                check_cu(
                    (self.ctx.api.cuLaunchKernel)(
                        gk.moe_prefill_i8g32_down_tile64,
                        80,
                        n_rt as u32,
                        1,
                        128,
                        1,
                        1,
                        0,
                        stream,
                        p_dn.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "launch(i8g32_down_res)",
                )?;
            }
        }

        // Step D: TRUE 3-WAY PARALLEL OVERLAP — Host CPU AVX workers || Async 2-Stage PCIe DMA || GPU IMMA!
        let isa_tier = ws.isa_tier;
        let cpu_out_hptr = ws.h_cpu_out.host_ptr as usize;
        let cpu_slot10_hptr = ws.h_cpu_slot10.host_ptr as usize;
        let dma_ready = ws.dma_ready;
        let dma_done = ws.dma_done;
        let api = &self.ctx.api;

        // Pre-record `dma_done[0..2]` as already complete before step 0
        unsafe {
            check_cu(
                (api.cuEventRecord)(dma_done[0], stream),
                "cuEventRecord(dma_done0)",
            )?;
            check_cu(
                (api.cuEventRecord)(dma_done[1], stream),
                "cuEventRecord(dma_done1)",
            )?;
        }

        let mut dma_err: Result<(), String> = Ok(());
        let cpu_up_b = up_bases;
        let cpu_dn_b = dn_bases;
        let pool_ref = &mut ws.pool;
        let h_dma_ptrs = &ws.h_dma_ptrs;
        let h_dma_tiles = &ws.h_dma_tiles;
        let d_dma_ptrs = &ws.d_dma_ptrs;
        let d_dma_tiles = &ws.d_dma_tiles;
        std::thread::scope(|scope| {
            let cpu_handle = scope.spawn(|| {
                pool_ref.run_prefill_experts_0ulp(
                    isa_tier,
                    &cpu_jobs,
                    cpu_up_b,
                    cpu_dn_b,
                    epairs_h,
                    x_i8_h,
                    x_sc_h,
                    x_sum_h,
                    wts11_h,
                    cpu_out_hptr,
                    cpu_slot10_hptr,
                );
            });

            // Main thread drives the 2-stage Async PCIe DMA ring concurrently with CPU workers!
            for (step, chunk) in dma_experts.chunks(ring_k).enumerate() {
                let slot = crate::generated_low_ir::q38_hybrid_ring_slot_ir(step as u64) as usize;
                let stage_base = dma_stage_base[slot];
                let ptr_host = unsafe {
                    core::slice::from_raw_parts_mut(
                        h_dma_ptrs[slot].host_ptr.cast::<u64>(),
                        3 * Q38_EXP,
                    )
                };
                let mut batch_tiles: Vec<[i32; 4]> = Vec::with_capacity(chunk.len() * 2);

                // Wait until `compute_stream` is done with `slot` BEFORE host CPU mutates `h_dma_ptrs[slot]` / `h_dma_tiles[slot]`!
                if let Err(e) = unsafe {
                    check_cu(
                        (api.cuEventSynchronize)(dma_done[slot]),
                        "cuEventSynchronize(dma_done)",
                    )
                } {
                    dma_err = Err(e);
                    break;
                }

                for (bi, &(ex, st, en)) in chunk.iter().enumerate() {
                    let (gp_h, up_h, dp_h) = cold_host_ptrs[ex];
                    let dst_g = stage_base + (bi * EXPERT_TOTAL_BYTES) as u64;
                    let dst_u = dst_g + Z24_RECORD_BYTES as u64;
                    let dst_d = dst_u + Z24_RECORD_BYTES as u64;
                    ptr_host[ex] = dst_g;
                    ptr_host[Q38_EXP + ex] = dst_u;
                    ptr_host[2 * Q38_EXP + ex] = dst_d;
                    unsafe {
                        if let Err(e) = check_cu(
                            (api.cuMemcpyHtoDAsync_v2)(
                                dst_g,
                                gp_h as *const _,
                                Z24_RECORD_BYTES,
                                copy_stream,
                            ),
                            "HtoD(dma_g)",
                        )
                        .and_then(|_| {
                            check_cu(
                                (api.cuMemcpyHtoDAsync_v2)(
                                    dst_u,
                                    up_h as *const _,
                                    Z24_RECORD_BYTES,
                                    copy_stream,
                                ),
                                "HtoD(dma_u)",
                            )
                        })
                        .and_then(|_| {
                            check_cu(
                                (api.cuMemcpyHtoDAsync_v2)(
                                    dst_d,
                                    dp_h as *const _,
                                    Z24_RECORD_BYTES,
                                    copy_stream,
                                ),
                                "HtoD(dma_d)",
                            )
                        }) {
                            dma_err = Err(e);
                            break;
                        }
                    }
                    let mut pos = st;
                    while pos < en {
                        let nxt = (pos + 64).min(en);
                        batch_tiles.push([ex as i32, pos as i32, nxt as i32, 0]);
                        pos = nxt;
                    }
                }
                if dma_err.is_err() || batch_tiles.is_empty() {
                    break;
                }

                let n_bt = batch_tiles.len();
                let bt_bytes = n_bt * 16;
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        batch_tiles.as_ptr().cast::<u8>(),
                        h_dma_tiles[slot].host_ptr,
                        bt_bytes,
                    );
                    if let Err(e) = check_cu(
                        (api.cuMemcpyHtoDAsync_v2)(
                            d_dma_ptrs[slot].ptr,
                            h_dma_ptrs[slot].host_ptr.cast(),
                            3 * Q38_EXP * 8,
                            copy_stream,
                        ),
                        "HtoD(dma_ptrs)",
                    )
                    .and_then(|_| {
                        check_cu(
                            (api.cuMemcpyHtoDAsync_v2)(
                                d_dma_tiles[slot].ptr,
                                h_dma_tiles[slot].host_ptr.cast(),
                                bt_bytes,
                                copy_stream,
                            ),
                            "HtoD(dma_tiles)",
                        )
                    })
                    .and_then(|_| {
                        check_cu(
                            (api.cuEventRecord)(dma_ready[slot], copy_stream),
                            "cuEventRecord(dma_ready)",
                        )
                    })
                    .and_then(|_| {
                        check_cu(
                            (api.cuStreamWaitEvent)(stream, dma_ready[slot], 0),
                            "cuStreamWaitEvent(compute<-dma_ready)",
                        )
                    }) {
                        dma_err = Err(e);
                        break;
                    }
                }

                let mut d_g = d_dma_ptrs[slot].ptr;
                let mut d_u = d_g + (Q38_EXP * 8) as u64;
                let mut d_d = d_g + (2 * Q38_EXP * 8) as u64;
                let mut d_t = d_dma_tiles[slot].ptr;
                let mut p_up = kargs![
                    d_g, zero_u64, zero_u64, d_u, zero_u64, zero_u64, up_b, d_x_i8, d_x_sc,
                    d_x_sum, d_t, ep_dev, d_act_i8, d_act_sc, d_act_sum
                ];
                let mut p_dn = kargs![
                    d_d, zero_u64, zero_u64, dn_b, d_act_i8, d_act_sc, d_act_sum, d_t, ep_dev,
                    wts_dev, col_blk0, out_stride, d_dpart10
                ];
                unsafe {
                    if let Err(e) = check_cu(
                        (api.cuLaunchKernel)(
                            gk.moe_prefill_i8g32_up_tile64,
                            20,
                            n_bt as u32,
                            1,
                            128,
                            1,
                            1,
                            0,
                            stream,
                            p_up.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "launch(i8g32_up_dma)",
                    )
                    .and_then(|_| {
                        check_cu(
                            (api.cuLaunchKernel)(
                                gk.moe_prefill_i8g32_down_tile64,
                                80,
                                n_bt as u32,
                                1,
                                128,
                                1,
                                1,
                                0,
                                stream,
                                p_dn.as_mut_ptr(),
                                core::ptr::null_mut(),
                            ),
                            "launch(i8g32_down_dma)",
                        )
                    })
                    .and_then(|_| {
                        check_cu(
                            (api.cuEventRecord)(dma_done[slot], stream),
                            "cuEventRecord(dma_done)",
                        )
                    }) {
                        dma_err = Err(e);
                        break;
                    }
                }
            }

            let _ = cpu_handle.join();
        });
        dma_err?;

        // Step E: Scatter CPU-computed compact FP16 slots directly from DEVICEMAP pinned host RAM
        // into `d_dpart10`, then run single-pass `q38_moe_combine10_sh_batch` (`0` extra VRAM!).
        if total_cpu_slots > 0 {
            let mut src_c = ws.h_cpu_out.dev_ptr;
            let mut slot_ids = ws.h_cpu_slot10.dev_ptr;
            let mut p_sc = kargs![src_c, slot_ids, d_dpart10];
            unsafe {
                check_cu(
                    (self.ctx.api.cuLaunchKernel)(
                        gk.scatter_dpart10_f16,
                        total_cpu_slots as u32,
                        1,
                        1,
                        320,
                        1,
                        1,
                        0,
                        stream,
                        p_sc.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "launch(q38_scatter_dpart10_f16)",
                )?;
            }
        }

        let mut col4_off = 0i32;
        let mut cols4 = (Q38_D / 4) as i32;
        let mut mout_dev = mout;
        let mut p_cmb = kargs![d_dpart10, wts_dev, mout_dev, col4_off, cols4];
        unsafe {
            check_cu(
                (self.ctx.api.cuLaunchKernel)(
                    gk.moe_combine10_sh,
                    (cols4 as u32).div_ceil(256),
                    b_count as u32,
                    1,
                    256,
                    1,
                    1,
                    0,
                    stream,
                    p_cmb.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "launch(q38_moe_combine10_sh_batch)",
            )?;
        }

        Ok(true)
    }
}

/// Zero-GPU-sync online inter-layer cold-expert predictor (`Issue #354`).
/// Tracks per-layer recent cold experts + 2-slot `(layer, ex_l) -> ex_{l+1}` co-activation
/// transitions in `O(1)` (`< 1 µs`) to select the top `pool_warm` next-layer cold experts.
pub(crate) struct InterLayerExpertPredictor {
    pub(crate) pool_warm: usize,
    pub(crate) recent_cold: [[u16; Q38_TOP_K]; Q38_LAYERS],
    pub(crate) recent_len: [u8; Q38_LAYERS],
    // Compact 2-entry saturating transition table: for each (layer, ex_prev), top-2 next-layer cold experts
    pub(crate) trans_ex: Vec<[u16; 2]>,
    pub(crate) trans_cnt: Vec<[u16; 2]>,
    pub(crate) prev_layer_sel: [u16; Q38_TOP_K],
    pub(crate) prev_layer_idx: usize,
}

impl InterLayerExpertPredictor {
    pub(crate) fn new() -> Self {
        let pool_warm = std::env::var("LEANSONIC_POOL_WARM")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(0)
            .min(MAX_POOL_WARM);
        Self {
            pool_warm,
            recent_cold: [[0; Q38_TOP_K]; Q38_LAYERS],
            recent_len: [0; Q38_LAYERS],
            trans_ex: vec![[u16::MAX; 2]; Q38_LAYERS * Q38_EXP],
            trans_cnt: vec![[0; 2]; Q38_LAYERS * Q38_EXP],
            prev_layer_sel: [0; Q38_TOP_K],
            prev_layer_idx: usize::MAX,
        }
    }

    #[inline]
    pub(crate) fn observe_and_predict(
        &mut self,
        layer_idx: usize,
        sel_ids: &[i32],
        cpu_experts: &[usize],
        next_cold_host_ptrs: Option<&[(u64, u64, u64); Q38_EXP]>,
        out: &mut [CpuPrefetchExpert; MAX_POOL_WARM],
    ) -> usize {
        if self.pool_warm == 0 || layer_idx >= Q38_LAYERS {
            return 0;
        }
        // 1. Update transition table from previous layer -> current layer's CPU cold experts
        if self.prev_layer_idx < Q38_LAYERS
            && self.prev_layer_idx + 1 == layer_idx
            && !cpu_experts.is_empty()
        {
            let top_cur = cpu_experts[0] as u16;
            let row_base = self.prev_layer_idx * Q38_EXP;
            for &pe in &self.prev_layer_sel {
                let idx = row_base + (pe as usize);
                if self.trans_ex[idx][0] == top_cur {
                    self.trans_cnt[idx][0] = self.trans_cnt[idx][0].saturating_add(1);
                } else if self.trans_ex[idx][1] == top_cur {
                    self.trans_cnt[idx][1] = self.trans_cnt[idx][1].saturating_add(1);
                    if self.trans_cnt[idx][1] > self.trans_cnt[idx][0] {
                        self.trans_ex[idx].swap(0, 1);
                        self.trans_cnt[idx].swap(0, 1);
                    }
                } else if self.trans_cnt[idx][1] <= 1 {
                    self.trans_ex[idx][1] = top_cur;
                    self.trans_cnt[idx][1] = 1;
                } else {
                    self.trans_cnt[idx][1] -= 1;
                }
            }
        }
        // Record current layer's recent cold experts and full sel_ids
        let rlen = cpu_experts.len().min(Q38_TOP_K);
        for (i, &ex) in cpu_experts.iter().take(rlen).enumerate() {
            self.recent_cold[layer_idx][i] = ex as u16;
        }
        self.recent_len[layer_idx] = rlen as u8;
        for (i, &id) in sel_ids.iter().take(Q38_TOP_K).enumerate() {
            self.prev_layer_sel[i] = (id as usize).min(Q38_EXP - 1) as u16;
        }
        self.prev_layer_idx = layer_idx;

        // 2. Predict top `pool_warm` cold experts for `layer_idx + 1`
        let next_layer = layer_idx + 1;
        let Some(next_ptrs) = next_cold_host_ptrs else {
            return 0;
        };
        if next_layer >= Q38_LAYERS {
            return 0;
        }
        let mut cands: [(u16, u32); 24] = [(0, 0); 24];
        let mut n_cands = 0usize;
        let mut add_cand = |ex: u16, score: u32| {
            let ex_u = ex as usize;
            if ex_u >= Q38_EXP || next_ptrs[ex_u].0 == 0 {
                return;
            }
            for c in cands.iter_mut().take(n_cands) {
                if c.0 == ex {
                    c.1 = c.1.saturating_add(score);
                    return;
                }
            }
            if n_cands < cands.len() {
                cands[n_cands] = (ex, score);
                n_cands += 1;
            }
        };

        // Score from online inter-layer transition table
        let row_base = layer_idx * Q38_EXP;
        for &pe in &self.prev_layer_sel {
            let idx = row_base + (pe as usize);
            for s in 0..2 {
                let ex = self.trans_ex[idx][s];
                let cnt = self.trans_cnt[idx][s] as u32;
                if ex != u16::MAX && cnt > 0 {
                    add_cand(ex, cnt * 2);
                }
            }
        }
        // Score from next layer's previous-token temporal locality
        let nr = self.recent_len[next_layer] as usize;
        for &ex in self.recent_cold[next_layer].iter().take(nr) {
            add_cand(ex, 3);
        }

        // Select top `pool_warm` candidates by descending score
        let want = self.pool_warm.min(n_cands);
        for i in 0..want {
            let mut best = i;
            for j in (i + 1)..n_cands {
                if cands[j].1 > cands[best].1 {
                    best = j;
                }
            }
            cands.swap(i, best);
            let ex = cands[i].0 as usize;
            let (gp, up, dp) = next_ptrs[ex];
            out[i] = CpuPrefetchExpert {
                gate_ptr: gp as usize,
                up_ptr: up as usize,
                down_ptr: dp as usize,
            };
        }
        want
    }
}

/// Persistent workspace for `B = 1` 5-Way `0-ULP` Hybrid CPU (DDR5) + GPU (PCIe) Spilled MoE Decode
/// (`Issue #344`, `Issue #354`). Total footprint is ~110 KiB VRAM + ~60 KiB pinned host RAM.
pub(crate) struct HybridDecodeB1Workspace {
    pub(crate) isa_tier: CpuIsaTier,
    pub(crate) decode_cpu_share: f64,
    pub(crate) pool: CpuMoePool,
    pub(crate) predictor: InterLayerExpertPredictor,
    pub(crate) d_x_i8: DeviceBuf,
    pub(crate) d_x_sc: DeviceBuf,
    pub(crate) d_x_sum: DeviceBuf,
    pub(crate) d_sel_ids10_gpu: DeviceBuf,
    pub(crate) d_act10_f32: DeviceBuf,
    pub(crate) d_act10_i8: DeviceBuf,
    pub(crate) d_act10_sc: DeviceBuf,
    pub(crate) d_act10_sum: DeviceBuf,
    pub(crate) d_dpart10_f16: DeviceBuf,
    pub(crate) d_sh_gu_out: DeviceBuf,
    pub(crate) d_sh_act_f32: DeviceBuf,
    pub(crate) h_sel_ids10: PinnedHostBuf,
    pub(crate) h_sel_ids10_gpu: PinnedHostBuf,
    pub(crate) h_sel_wts11: PinnedHostBuf,
    pub(crate) h_x_i8: PinnedHostBuf,
    pub(crate) h_x_sc: PinnedHostBuf,
    pub(crate) h_x_sum: PinnedHostBuf,
    pub(crate) h_cpu_out: PinnedHostBuf,
    pub(crate) h_cpu_slot10: PinnedHostBuf,
}

impl HybridDecodeB1Workspace {
    pub(crate) fn alloc(ctx: &Arc<CudaContextHandle>) -> Result<Self, String> {
        let isa_tier = CpuIsaTier::detect();
        let num_workers = std::env::var("LEANSONIC_CPU_MOE_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(|n| n.get().saturating_sub(1).clamp(1, 16))
                    .unwrap_or(4)
            });

        let decode_cpu_share = if let Ok(v) = std::env::var("LEANSONIC_HYBRID_DECODE_CPU_SHARE") {
            v.parse::<f64>().unwrap_or(0.65).clamp(0.0, 1.0)
        } else {
            let probe_bytes = 4 * 1024 * 1024;
            let h_probe = PinnedHostBuf::alloc_uninit(ctx, probe_bytes)?;
            let d_probe = DeviceBuf::alloc_uninit(ctx, probe_bytes)?;
            let t0 = Instant::now();
            unsafe {
                for _ in 0..4 {
                    check_cu(
                        (ctx.api.cuMemcpyHtoDAsync_v2)(
                            d_probe.ptr,
                            h_probe.host_ptr.cast(),
                            probe_bytes,
                            ctx.h2d_stream,
                        ),
                        "HtoD(decode pcie probe)",
                    )?;
                }
            }
            ctx.sync_stream(ctx.h2d_stream)?;
            let dt = t0.elapsed().as_secs_f64().max(1e-6);
            let pcie_gbs = (4.0 * probe_bytes as f64) / dt / 1e9;
            // Roofline proportional split for B=1 decode:
            // Gen4 x4 eGPU (~7 GB/s) -> 0.85 (8-9/10 CPU), Gen4/5 x16 (~25-29 GB/s) -> 0.75 (7-8/10 CPU)
            if pcie_gbs < 14.0 {
                0.85
            } else {
                0.75
            }
        };

        Ok(Self {
            isa_tier,
            decode_cpu_share,
            pool: CpuMoePool::new(num_workers),
            predictor: InterLayerExpertPredictor::new(),
            d_x_i8: DeviceBuf::alloc_uninit(ctx, Q38_D)?,
            d_x_sc: DeviceBuf::alloc_uninit(ctx, (Q38_D / 32) * 4)?,
            d_x_sum: DeviceBuf::alloc_uninit(ctx, (Q38_D / 32) * 4)?,
            d_sel_ids10_gpu: DeviceBuf::alloc_uninit(ctx, 2 * Q38_TOP_K * 4)?,
            d_act10_f32: DeviceBuf::alloc_uninit(ctx, Q38_TOP_K * Q38_MOE_FF * 4)?,
            d_act10_i8: DeviceBuf::alloc_uninit(ctx, Q38_TOP_K * Q38_MOE_FF)?,
            d_act10_sc: DeviceBuf::alloc_uninit(ctx, Q38_TOP_K * (Q38_MOE_FF / 32) * 4)?,
            d_act10_sum: DeviceBuf::alloc_uninit(ctx, Q38_TOP_K * (Q38_MOE_FF / 32) * 4)?,
            d_dpart10_f16: DeviceBuf::alloc_uninit(ctx, Q38_TOP_K * Q38_D * 2)?,
            d_sh_gu_out: DeviceBuf::alloc_uninit(ctx, (2 * Q38_MOE_FF + 1) * 4)?,
            d_sh_act_f32: DeviceBuf::alloc_uninit(ctx, Q38_MOE_FF * 4)?,
            h_sel_ids10: PinnedHostBuf::alloc_uninit(ctx, Q38_TOP_K * 4)?,
            h_sel_ids10_gpu: PinnedHostBuf::alloc_uninit(ctx, 2 * Q38_TOP_K * 4)?,
            h_sel_wts11: PinnedHostBuf::alloc_uninit(ctx, (Q38_TOP_K + 1) * 4)?,
            h_x_i8: PinnedHostBuf::alloc_uninit(ctx, Q38_D)?,
            h_x_sc: PinnedHostBuf::alloc_uninit(ctx, (Q38_D / 32) * 4)?,
            h_x_sum: PinnedHostBuf::alloc_uninit(ctx, (Q38_D / 32) * 4)?,
            h_cpu_out: PinnedHostBuf::alloc_uninit(ctx, Q38_TOP_K * Q38_D * 2)?,
            h_cpu_slot10: PinnedHostBuf::alloc_uninit(ctx, Q38_TOP_K * 4)?,
        })
    }
}

impl Qwen38GpuEngine {
    #[inline]
    pub(crate) fn hybrid_decode_b1_enabled(&self) -> bool {
        self.mixed_expert_layers > 0
            && self.fns.gdn_wy.is_some()
            && !self.hot_env.hybrid_decode_disabled
    }

    /// Execute a `B = 1` spilled `Mixed` MoE decode layer using 5-Way `0-ULP`
    /// (`AVX-512 VNNI == AVX-VNNI == AVX2+FMA == Scalar == Blackwell dp4a`)
    /// Hybrid CPU (DDR5) + GPU (VRAM + PCIe) execution (`Issue #344`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_run_hybrid_spilled_decode_b1(
        &self,
        stream: CUstream,
        layer_idx: usize,
        layer: &Qwen38LayerGpu,
        gk: &gdn_wy::GdnWyKernels,
        z24_ptrs: [u64; 9],
        up_bases: u32,
        dn_bases: u32,
        cold_host_ptrs: &[(u64, u64, u64); Q38_EXP],
        next_cold_host_ptrs: Option<&[(u64, u64, u64); Q38_EXP]>,
        mx: u64,
        sids: u64,
        swts: u64,
        mout: u64,
    ) -> Result<bool, String> {
        if !self.hybrid_decode_b1_enabled() {
            return Ok(false);
        }

        // Lazily initialize tiny (~170 KiB) B=1 hybrid workspace + persistent spin-then-park pool
        {
            let mut slot = self.hybrid_decode_b1.borrow_mut();
            if slot.is_none() {
                *slot = Some(HybridDecodeB1Workspace::alloc(&self.ctx)?);
            }
        }
        let mut ws_guard = self.hybrid_decode_b1.borrow_mut();
        let ws = ws_guard.as_mut().unwrap();

        // Step 1: Quantize `mx` [2560] FP32 -> Group-32 INT8 `(d_x_i8, d_x_sc, d_x_sum)` on GPU
        let mut mx_in = mx;
        let mut d_x_i8 = ws.d_x_i8.ptr;
        let mut d_x_sc = ws.d_x_sc.ptr;
        let mut d_x_sum = ws.d_x_sum.ptr;
        let mut p_q = kargs![mx_in, d_x_i8, d_x_sc, d_x_sum];
        self.launch_kern(
            stream,
            gk.quantize_x_f32_g32_i8,
            (10, 1),
            256,
            &mut p_q,
            "q38_quantize_x_f32_g32_i8",
        )?;

        // Sync `stream`, then D2H `3,284 B` (routing IDs/weights + quantized x)
        self.ctx.sync_stream(stream)?;
        unsafe {
            let d2h = self.ctx.api.cuMemcpyDtoH_v2;
            check_cu(
                d2h(ws.h_sel_ids10.host_ptr.cast(), sids, Q38_TOP_K * 4),
                "DtoH(sel_ids10)",
            )?;
            check_cu(
                d2h(ws.h_sel_wts11.host_ptr.cast(), swts, (Q38_TOP_K + 1) * 4),
                "DtoH(sel_wts11)",
            )?;
            check_cu(
                d2h(ws.h_x_i8.host_ptr.cast(), d_x_i8, Q38_D),
                "DtoH(x_i8_b1)",
            )?;
            check_cu(
                d2h(ws.h_x_sc.host_ptr.cast(), d_x_sc, (Q38_D / 32) * 4),
                "DtoH(x_sc_b1)",
            )?;
            check_cu(
                d2h(ws.h_x_sum.host_ptr.cast(), d_x_sum, (Q38_D / 32) * 4),
                "DtoH(x_sum_b1)",
            )?;
        }

        // Step 2: Partition the 10 active slots into Hot-VRAM (GPU), Cold-GPU (PCIe), and Cold-CPU (DDR5)
        let sel_ids: &[i32] =
            unsafe { core::slice::from_raw_parts(ws.h_sel_ids10.host_ptr.cast(), Q38_TOP_K) };
        let sel_wts: &[f32] =
            unsafe { core::slice::from_raw_parts(ws.h_sel_wts11.host_ptr.cast(), Q38_TOP_K + 1) };
        let sel_ids_gpu_h: &mut [i32] = unsafe {
            core::slice::from_raw_parts_mut(ws.h_sel_ids10_gpu.host_ptr.cast(), 2 * Q38_TOP_K)
        };

        let mut cold_slots: [(usize, usize); Q38_TOP_K] = [(0, 0); Q38_TOP_K];
        let mut n_cold = 0usize;
        let mut n_vram_gpu = 0usize;
        for k in 0..Q38_TOP_K {
            let ex = sel_ids[k] as usize;
            if cold_host_ptrs[ex].0 == 0 {
                sel_ids_gpu_h[k] = ex as i32;
                sel_ids_gpu_h[Q38_TOP_K + k] = -1;
                n_vram_gpu += 1;
            } else {
                sel_ids_gpu_h[k] = -1;
                sel_ids_gpu_h[Q38_TOP_K + k] = -1;
                cold_slots[n_cold] = (k, ex);
                n_cold += 1;
            }
        }
        let share_bps = (ws.decode_cpu_share * 10_000.0)
            .round()
            .clamp(0.0, 10_000.0) as u64;
        let n_cpu =
            crate::generated_low_ir::q38_hybrid_cpu_expert_split_ir(n_cold as u64, share_bps, true)
                as usize;
        let mut cpu_jobs: [CpuDecodeExpertJob; Q38_TOP_K] = [CpuDecodeExpertJob {
            gate_ptr: core::ptr::null(),
            up_ptr: core::ptr::null(),
            down_ptr: core::ptr::null(),
            slot10: 0,
            w_rt: 0.0,
        }; Q38_TOP_K];
        let mut cpu_ex_ids: [usize; Q38_TOP_K] = [0; Q38_TOP_K];
        let mut n_pcie_gpu = 0usize;
        for i in 0..n_cold {
            let (k, ex) = cold_slots[i];
            if i < n_cpu {
                cpu_ex_ids[i] = ex;
                let (gp, up, dp) = cold_host_ptrs[ex];
                cpu_jobs[i] = CpuDecodeExpertJob {
                    gate_ptr: gp as *const u8,
                    up_ptr: up as *const u8,
                    down_ptr: dp as *const u8,
                    slot10: k,
                    w_rt: sel_wts[k],
                };
            } else {
                sel_ids_gpu_h[Q38_TOP_K + k] = ex as i32;
                n_pcie_gpu += 1;
            }
        }
        let n_gpu = n_vram_gpu + n_pcie_gpu;
        let split_resident_first = crate::generated_low_ir::q38_decode_resident_first_1351_ir(
            self.hot_env.moe_resident_first,
            n_vram_gpu as u64,
            n_pcie_gpu as u64,
        );
        if !split_resident_first {
            // Merge PCIe-cold GPU slots into wave 0 `[0..10]` for single-wave launch.
            for k in 0..Q38_TOP_K {
                if sel_ids_gpu_h[Q38_TOP_K + k] >= 0 {
                    sel_ids_gpu_h[k] = sel_ids_gpu_h[Q38_TOP_K + k];
                }
            }
        }

        // Step 3: Enqueue GPU work (Shared Expert + GPU-assigned routed slots) asynchronously!
        let d_sids_gpu = ws.d_sel_ids10_gpu.ptr;
        if n_gpu > 0 {
            let copy_bytes = if split_resident_first {
                2 * Q38_TOP_K * 4
            } else {
                Q38_TOP_K * 4
            };
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                        d_sids_gpu,
                        ws.h_sel_ids10_gpu.host_ptr.cast(),
                        copy_bytes,
                        stream,
                    ),
                    "HtoD(sel_ids10_gpu)",
                )?;
            }
        }

        // Shared expert: `sh_gu_gate` -> `q38_moe_sh_swiglu_f32` -> `sh_down` into `mout`
        let (mut sh_gu_w, mut sh_gu_sc, mut sh_gu_bi) = layer.sh_gu_gate.planes();
        let (mut sh_dw, mut sh_dsc, mut sh_dbi) = layer.sh_down.planes();
        let mut d_sh_gu = ws.d_sh_gu_out.ptr;
        let mut d_sh_act = ws.d_sh_act_f32.ptr;
        let mut swts_p = swts;
        let mut mout_p = mout;
        let mut sh_gu_rows = (2 * Q38_MOE_FF + 1) as i32;
        let mut sh_dn_rows = Q38_D as i32;
        let mut sh_dn_cols = Q38_MOE_FF as i32;
        let mut mode0 = 0i32;
        let mut p_sh_gu = kargs![sh_gu_w, sh_gu_sc, sh_gu_bi, mx_in, d_sh_gu, sh_gu_rows, mode0];
        self.launch_kern(
            stream,
            gk.q4_gemv_2560_r2,
            ((sh_gu_rows as u32).div_ceil(16), 1),
            256,
            &mut p_sh_gu,
            "q38_q4_gemv_2560_r2(sh_gu)",
        )?;
        let mut p_sh_sw = kargs![d_sh_gu, d_sh_act, swts_p];
        self.launch_kern(
            stream,
            gk.moe_sh_swiglu_f32,
            (3, 1),
            256,
            &mut p_sh_sw,
            "q38_moe_sh_swiglu_f32",
        )?;
        let mut p_sh_dn =
            kargs![sh_dw, sh_dsc, sh_dbi, d_sh_act, mout_p, sh_dn_rows, sh_dn_cols, mode0];
        self.launch_kern(
            stream,
            self.fns.q4_gemv,
            ((sh_dn_rows as u32).div_ceil(8), 1),
            256,
            &mut p_sh_dn,
            "q38_q4_gemv(sh_down)",
        )?;

        let mut d_dpart10 = ws.d_dpart10_f16.ptr;
        if n_gpu > 0 {
            let [mut gw_p, mut glo_p, mut ghi_p, mut uw_p, mut ulo_p, mut uhi_p, mut dw_p, mut dlo_p, mut dhi_p] =
                z24_ptrs;
            let mut up_b = up_bases;
            let mut dn_b = dn_bases;
            let mut d_act10_f32 = ws.d_act10_f32.ptr;
            let mut d_act10_i8 = ws.d_act10_i8.ptr;
            let mut d_act10_sc = ws.d_act10_sc.ptr;
            let mut d_act10_sum = ws.d_act10_sum.ptr;

            // Issue #1351 (#1319 rollout): When both VRAM-resident and PCIe-cold GPU experts exist,
            // launch Wave 1 (VRAM-resident hits) before Wave 2 (PCIe-cold GPU experts) so VRAM hits
            // never stall behind PCIe reads (`0-ULP` identical per-slot `d_dpart10[k]` writes).
            let wave_ptrs: [u64; 2] = [d_sids_gpu, d_sids_gpu + (Q38_TOP_K * 4) as u64];
            let n_waves = if split_resident_first { 2 } else { 1 };
            for &wave_sids in &wave_ptrs[..n_waves] {
                let mut d_sids_wave = wave_sids;
                let mut p_up = kargs![
                    gw_p,
                    glo_p,
                    ghi_p,
                    uw_p,
                    ulo_p,
                    uhi_p,
                    up_b,
                    d_x_i8,
                    d_x_sc,
                    d_x_sum,
                    d_sids_wave,
                    d_act10_f32
                ];
                self.launch_kern(
                    stream,
                    gk.moe_decode_i8g32_up,
                    (80, Q38_TOP_K as u32),
                    256,
                    &mut p_up,
                    "q38_moe_decode_i8g32_z24_up",
                )?;

                let mut p_qa = kargs![
                    d_act10_f32,
                    d_sids_wave,
                    d_act10_i8,
                    d_act10_sc,
                    d_act10_sum
                ];
                self.launch_kern(
                    stream,
                    gk.quantize_act10_g32_i8,
                    (Q38_TOP_K as u32, 1),
                    256,
                    &mut p_qa,
                    "q38_quantize_act10_g32_i8",
                )?;

                let mut p_dn = kargs![
                    dw_p,
                    dlo_p,
                    dhi_p,
                    dn_b,
                    d_act10_i8,
                    d_act10_sc,
                    d_act10_sum,
                    d_sids_wave,
                    swts_p,
                    d_dpart10
                ];
                self.launch_kern(
                    stream,
                    gk.moe_decode_i8g32_down,
                    (320, Q38_TOP_K as u32),
                    256,
                    &mut p_dn,
                    "q38_moe_decode_i8g32_z24_down",
                )?;
            }
        }

        // Step 4: Execute CPU-assigned cold experts in parallel on DDR5 (OVERLAPPED with Step 3 GPU!)
        if n_cpu > 0 {
            let x_i8_h: &[i8] =
                unsafe { core::slice::from_raw_parts(ws.h_x_i8.host_ptr.cast(), Q38_D) };
            let x_sc_h: &[f32] =
                unsafe { core::slice::from_raw_parts(ws.h_x_sc.host_ptr.cast(), Q38_D / 32) };
            let x_sum_h: &[i32] =
                unsafe { core::slice::from_raw_parts(ws.h_x_sum.host_ptr.cast(), Q38_D / 32) };
            let tier = ws.isa_tier;
            let out_f16 = ws.h_cpu_out.host_ptr as *mut u16;
            let out_slot10 = ws.h_cpu_slot10.host_ptr as *mut i32;
            unsafe {
                ws.pool.run_decode_b1_experts_0ulp(
                    tier,
                    &cpu_jobs[..n_cpu],
                    up_bases,
                    dn_bases,
                    x_i8_h,
                    x_sc_h,
                    x_sum_h,
                    out_f16,
                    out_slot10,
                );
            }

            // Step 5a: Scatter CPU-computed FP16 slots from DEVICEMAP pinned RAM into `d_dpart10`
            let mut src_c = ws.h_cpu_out.dev_ptr;
            let mut slot_ids = ws.h_cpu_slot10.dev_ptr;
            let mut p_sc = kargs![src_c, slot_ids, d_dpart10];
            self.launch_kern(
                stream,
                gk.scatter_dpart10_f16,
                (n_cpu as u32, 1),
                320,
                &mut p_sc,
                "q38_scatter_dpart10_f16",
            )?;
        }

        // Step 5b: Fixed `k = 0..9` order combine + weighted shared expert (`0-ULP` cpu_share-invariant!)
        let mut col4_off = 0i32;
        let mut cols4 = (Q38_D / 4) as i32;
        let mut mout_dev = mout;
        let mut p_cmb = kargs![d_dpart10, swts_p, mout_dev, col4_off, cols4];
        self.launch_kern(
            stream,
            gk.moe_combine10_sh,
            ((cols4 as u32).div_ceil(256), 1),
            256,
            &mut p_cmb,
            "q38_moe_combine10_sh_batch",
        )?;

        // Step 6 (Issue #354): Arm read-only next-layer CPU L2/L3 cache prefetching (`pool-warm`)
        // during the inter-layer GPU GDN/QSA window (immediate 4 KiB Doorbell abort, 0-ULP invariant!)
        let mut pf_targets = [CpuPrefetchExpert {
            gate_ptr: 0,
            up_ptr: 0,
            down_ptr: 0,
        }; MAX_POOL_WARM];
        let n_pf = ws.predictor.observe_and_predict(
            layer_idx,
            sel_ids,
            &cpu_ex_ids[..n_cpu],
            next_cold_host_ptrs,
            &mut pf_targets,
        );
        if n_pf > 0 {
            ws.pool.arm_prefetch(&pf_targets[..n_pf]);
        }

        Ok(true)
    }
}
