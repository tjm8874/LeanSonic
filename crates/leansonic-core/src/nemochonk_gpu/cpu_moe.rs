//! Stage 3D: Hybrid GPU+CPU Cold-Expert Execution for `NemoChonk-Nano-95B-A7B` on 24–32 GB GPUs.
//!
//! When an offloaded MoE layer hits 1..=8 cold experts in `PinnedHostBuf` RAM, PCIe H2D DMA of
//! `3.34 MB/expert` takes `~128 µs/expert` (`~256–512 µs` for 2–4 misses), stalling GPU decode.
//! Meanwhile, the GPU's `Mixer (GDP/DSA) + Shared Expert + Resident Dedup MoE` provides a `~200 µs`
//! compute window!
//!
//! This module maintains a persistent low-latency multi-threaded spin-pool (`NcCpuMoePool`) that
//! evaluates cold NVFP4 experts directly from page-locked Host RAM (`h_w1_data` / `h_w2_data`)
//! using runtime-dispatched **AVX-512** (`_mm_shuffle_epi8` E2M1 nibble LUT + 16-wide FMA +
//! `u128` ReLU² zero-block skipping on W2) with a portable scalar fallback, writing the accumulated
//! `[B, 768]` F32 result directly into a zero-copy `PinnedHostBuf` (`dev_ptr`) folded by
//! `nc_moe_w2_reduce_rmsnorm_768_hybrid_batch`!

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use super::offload::{
    NC_W1_DATA_STRIDE, NC_W1_SCALE_STRIDE, NC_W2_DATA_STRIDE, NC_W2_SCALE_STRIDE,
};
use crate::generated_low_ir::nc_cpu_moe_batch_valid_1285_ir;
use crate::generated_spec::{
    NC_CPU_MOE_MAX_B_SSOT, NC_CPU_MOE_MAX_EXPERTS_SSOT, NC_EXPERT_HIDDEN_SSOT,
    NC_EXPERT_LATENT_SSOT, NC_TOP_K_SSOT,
};

pub const NC_CPU_MOE_MAX_B: usize = NC_CPU_MOE_MAX_B_SSOT;
pub const NC_CPU_MOE_MAX_EXPERTS: usize = NC_CPU_MOE_MAX_EXPERTS_SSOT;

#[inline]
pub fn cpu_moe_batch_in_bounds(b: usize, n_exps: usize) -> bool {
    nc_cpu_moe_batch_valid_1285_ir(b as u64, n_exps as u64)
}

/// `E2M1` 4-bit nibble lookup table (exact `f32` values).
const E2M1_F32_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Exact `UE4M3` byte -> `f32` lookup table matching `nc_ue4m3_to_f32` in `nemochonk_sm120.cu`.
const fn build_ue4m3_lut() -> [f32; 256] {
    let mut lut = [0.0f32; 256];
    let mut b = 0usize;
    while b < 256 {
        let e = ((b >> 3) & 0x0F) as u32;
        let m = (b & 0x07) as u32;
        let bits: u32 = if e == 0 {
            if m == 0 {
                0
            } else {
                // Subnormal: (m / 8) * 2^-6 = m * 2^-9
                // Normalize m in 1..=7
                if m >= 4 {
                    // 4..7: 1.(m-4)/4 * 2^-7 -> exp = 127 - 7 = 120
                    (120u32 << 23) | ((m - 4) << 21)
                } else if m >= 2 {
                    // 2..3: 1.(m-2)/2 * 2^-8 -> exp = 127 - 8 = 119
                    (119u32 << 23) | ((m - 2) << 22)
                } else {
                    // 1: 1.0 * 2^-9 -> exp = 127 - 9 = 118
                    118u32 << 23
                }
            }
        } else {
            ((e + 120u32) << 23) | (m << 20)
        };
        lut[b] = f32::from_bits(bits);
        b += 1;
    }
    lut
}

static UE4M3_LUT: [f32; 256] = build_ue4m3_lut();

#[inline(always)]
fn f32_to_bf16_round_f32(x: f32) -> f32 {
    let bits = x.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb) & 0xFFFF_0000;
    f32::from_bits(rounded)
}

#[inline(always)]
fn clamped_relu2_16(x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    let c = f32_to_bf16_round_f32(16.0 * (x * 0.0625).tanh());
    c * c
}

/// One deduplicated cold expert task (shared across 1..=4 speculative tokens!).
#[derive(Clone, Copy, Debug, Default)]
pub struct CpuColdExpertTask {
    pub expert_id: usize,
    pub k_act: usize,
    pub active_b: [usize; NC_CPU_MOE_MAX_B],
    pub active_w: [f32; NC_CPU_MOE_MAX_B],
}

/// Immutable descriptor for one in-flight CPU cold-expert batch job.
/// Safety: Pointers stay valid until `join_and_help()` returns (and backing `PinnedHostBuf`s
/// live inside `NcOffloadedExpertLayer` / `NcOffloadRuntime` for the lifetime of the engine).
#[derive(Clone, Copy)]
struct CpuMoeJob {
    w1_data: *const u8,
    w1_scale: *const u8,
    w1_scale2: *const f32,
    w2_data: *const u8,
    w2_scale: *const u8,
    w2_scale2: *const f32,
    out_accum: *mut f32, // [b, 768] F32 in PinnedHostBuf
    b: usize,
    n_experts: usize,
    tasks: [CpuColdExpertTask; NC_CPU_MOE_MAX_EXPERTS],
    /// Deinterleaved even/odd latent inputs `[b][384]` F32 for AVX-512 zero-shuffle dot products!
    x_even: [[f32; NC_EXPERT_LATENT_SSOT / 2]; NC_CPU_MOE_MAX_B],
    x_odd: [[f32; NC_EXPERT_LATENT_SSOT / 2]; NC_CPU_MOE_MAX_B],
}

unsafe impl Send for CpuMoeJob {}
unsafe impl Sync for CpuMoeJob {}

impl Default for CpuMoeJob {
    fn default() -> Self {
        Self {
            w1_data: core::ptr::null(),
            w1_scale: core::ptr::null(),
            w1_scale2: core::ptr::null(),
            w2_data: core::ptr::null(),
            w2_scale: core::ptr::null(),
            w2_scale2: core::ptr::null(),
            out_accum: core::ptr::null_mut(),
            b: 0,
            n_experts: 0,
            tasks: [CpuColdExpertTask::default(); NC_CPU_MOE_MAX_EXPERTS],
            x_even: [[0.0; NC_EXPERT_LATENT_SSOT / 2]; NC_CPU_MOE_MAX_B],
            x_odd: [[0.0; NC_EXPERT_LATENT_SSOT / 2]; NC_CPU_MOE_MAX_B],
        }
    }
}

/// Shared scratch per worker/job (allocated once when the pool starts -> zero heap allocs per layer!).
struct PoolShared {
    n_threads: usize, // total threads including main (1..=16)
    use_avx512: bool,
    use_avx2: bool,
    epoch: AtomicU64,
    phase1_done: AtomicUsize,
    phase2_done: AtomicUsize,
    shutdown: AtomicBool,
    wake_mu: Mutex<u64>,
    wake_cv: Condvar,
    /// Active job descriptor (written by main thread BEFORE `epoch.fetch_add(1, Release)`).
    job: std::cell::UnsafeCell<CpuMoeJob>,
    /// Intermediate `mid` activations `[max_experts][max_b][4096]` split into even/odd `[2048]`
    /// so W2 AVX-512 dot products also need ZERO shuffles!
    mid_even: std::cell::UnsafeCell<Vec<f32>>,
    mid_odd: std::cell::UnsafeCell<Vec<f32>>,
    /// Per-(expert, 32-elem block) non-zero bitmask (`128` blocks -> `u128`!) for W2 ReLU² sparsity skip!
    mid_nz_mask: [AtomicU64; NC_CPU_MOE_MAX_EXPERTS * 2], // 2x u64 = 128 bits per expert
    /// Per-expert W2 partial outputs `[max_experts][max_b][768]` (reduced lock-free in Phase 2 tail).
    part_out: std::cell::UnsafeCell<Vec<f32>>,
}

unsafe impl Send for PoolShared {}
unsafe impl Sync for PoolShared {}

/// Persistent low-latency spin-pool for overlapping CPU cold-expert execution with GPU compute.
pub struct NcCpuMoePool {
    shared: Arc<PoolShared>,
    workers: Vec<JoinHandle<()>>,
    in_flight: bool,
    last_epoch: u64,
    pub total_cold_experts: u64,
    pub total_w2_blocks_total: u64,
    pub total_w2_blocks_nonzero: u64,
}

impl Drop for NcCpuMoePool {
    fn drop(&mut self) {
        if self.in_flight {
            self.join_and_help();
        }
        self.shared.shutdown.store(true, Ordering::Release);
        {
            let mut g = self.shared.wake_mu.lock().unwrap();
            *g = g.wrapping_add(1);
            self.shared.wake_cv.notify_all();
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

impl NcCpuMoePool {
    pub fn new(n_threads_opt: Option<usize>) -> Self {
        let avail = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        #[cfg(target_arch = "x86_64")]
        let use_avx512 = is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx512 = false;

        #[cfg(target_arch = "x86_64")]
        let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;

        let default_threads = if let Ok(v) = std::env::var("LEANSONIC_NC_CPU_THREADS") {
            v.parse::<usize>().unwrap_or(avail.min(16))
        } else if !use_avx512 && use_avx2 {
            // Hybrid/consumer AVX2 CPUs (e.g. 12th–14th gen Intel Core): use all logical threads
            // up to 16 so both P-cores and E-cores saturate DDR5 bandwidth (`#1303`, +14–18% on 16 GB).
            avail.clamp(4, 16)
        } else {
            // Prefer physical cores (<= 12 on 12c/24t AVX-512 CPUs) to avoid SMT cache thrash.
            (avail / 2).clamp(4, 12).min(avail)
        };
        let n_threads = n_threads_opt.unwrap_or(default_threads).clamp(1, 16);

        let mid_half_len = NC_CPU_MOE_MAX_EXPERTS * NC_CPU_MOE_MAX_B * (NC_EXPERT_HIDDEN_SSOT / 2);
        let part_len = NC_CPU_MOE_MAX_EXPERTS * NC_CPU_MOE_MAX_B * NC_EXPERT_LATENT_SSOT;
        let mid_nz_mask: [AtomicU64; NC_CPU_MOE_MAX_EXPERTS * 2] =
            core::array::from_fn(|_| AtomicU64::new(0));

        let shared = Arc::new(PoolShared {
            n_threads,
            use_avx512,
            use_avx2,
            epoch: AtomicU64::new(0),
            phase1_done: AtomicUsize::new(0),
            phase2_done: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            wake_mu: Mutex::new(0),
            wake_cv: Condvar::new(),
            job: std::cell::UnsafeCell::new(CpuMoeJob::default()),
            mid_even: std::cell::UnsafeCell::new(vec![0.0f32; mid_half_len]),
            mid_odd: std::cell::UnsafeCell::new(vec![0.0f32; mid_half_len]),
            mid_nz_mask,
            part_out: std::cell::UnsafeCell::new(vec![0.0f32; part_len]),
        });

        let mut workers = Vec::with_capacity(n_threads.saturating_sub(1));
        for tid in 1..n_threads {
            let sh = Arc::clone(&shared);
            workers.push(thread::spawn(move || worker_loop(sh, tid)));
        }

        Self {
            shared,
            workers,
            in_flight: false,
            last_epoch: 0,
            total_cold_experts: 0,
            total_w2_blocks_total: 0,
            total_w2_blocks_nonzero: 0,
        }
    }

    pub fn n_threads(&self) -> usize {
        self.shared.n_threads
    }

    pub fn uses_avx512(&self) -> bool {
        self.shared.use_avx512
    }

    pub fn uses_avx2(&self) -> bool {
        self.shared.use_avx2
    }

    pub fn simd_label(&self) -> &'static str {
        if self.shared.use_avx512 {
            "avx512"
        } else if self.shared.use_avx2 {
            "avx2"
        } else {
            "scalar"
        }
    }

    /// Submits a cold-expert batch asynchronously to the worker threads and returns IMMEDIATELY
    /// (~1 µs) so the main thread can keep launching GPU Shared + Resident MoE kernels in parallel!
    ///
    /// # Safety
    /// All backing weight pointers and `out_accum` (`[b, 768]` F32) must remain valid until
    /// `join_and_help()` returns.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn submit_async(
        &mut self,
        w1_data: *const u8,
        w1_scale: *const u8,
        w1_scale2: *const f32,
        w2_data: *const u8,
        w2_scale: *const u8,
        w2_scale2: *const f32,
        gate_down_f32: &[f32], // [b, 1280] F32 (cols 512..1280 = latent_in!)
        tasks: &[CpuColdExpertTask],
        b: usize,
        out_accum: *mut f32, // [b, 768] F32
    ) {
        debug_assert!(!self.in_flight);
        debug_assert!((1..=NC_CPU_MOE_MAX_B).contains(&b));
        debug_assert!(!tasks.is_empty() && tasks.len() <= NC_CPU_MOE_MAX_EXPERTS);

        let job = &mut *self.shared.job.get();
        job.w1_data = w1_data;
        job.w1_scale = w1_scale;
        job.w1_scale2 = w1_scale2;
        job.w2_data = w2_data;
        job.w2_scale = w2_scale;
        job.w2_scale2 = w2_scale2;
        job.out_accum = out_accum;
        job.b = b;
        job.n_experts = tasks.len();
        for (i, t) in tasks.iter().enumerate() {
            job.tasks[i] = *t;
            self.shared.mid_nz_mask[i * 2].store(0, Ordering::Relaxed);
            self.shared.mid_nz_mask[i * 2 + 1].store(0, Ordering::Relaxed);
        }
        // Deinterleave latent_in [b, 768] -> x_even/x_odd [b, 384] once (~0.3 µs).
        for bi in 0..b {
            let src = &gate_down_f32[bi * 1280 + 512..bi * 1280 + 512 + NC_EXPERT_LATENT_SSOT];
            for j in 0..(NC_EXPERT_LATENT_SSOT / 2) {
                job.x_even[bi][j] = src[j * 2];
                job.x_odd[bi][j] = src[j * 2 + 1];
            }
        }

        self.shared.phase1_done.store(0, Ordering::Relaxed);
        self.shared.phase2_done.store(0, Ordering::Relaxed);
        self.total_cold_experts += tasks.len() as u64;
        self.in_flight = true;

        let next_ep = self.last_epoch.wrapping_add(1);
        self.last_epoch = next_ep;
        self.shared.epoch.store(next_ep, Ordering::Release);

        // Wake any sleeping workers (fast no-op if they are already spinning!).
        if self.shared.n_threads > 1 {
            if let Ok(mut g) = self.shared.wake_mu.try_lock() {
                *g = next_ep;
                self.shared.wake_cv.notify_all();
            } else {
                let mut g = self.shared.wake_mu.lock().unwrap();
                *g = next_ep;
                self.shared.wake_cv.notify_all();
            }
        }
    }

    /// Main thread joins as thread `0`, executes its slice of Phase 1 (W1) and Phase 2 (W2),
    /// waits for all workers to finish, and reduces `part_out -> out_accum` (`[b, 768]`).
    pub fn join_and_help(&mut self) {
        if !self.in_flight {
            return;
        }
        unsafe {
            run_worker_slice(&self.shared, 0);
        }
        // Wait for all workers to complete Phase 2.
        let n_t = self.shared.n_threads;
        while self.shared.phase2_done.load(Ordering::Acquire) < n_t {
            core::hint::spin_loop();
        }
        // Reduce `part_out[0..n_experts][0..b][0..768]` -> `out_accum[0..b][0..768]`.
        unsafe {
            let job = &*self.shared.job.get();
            let part = &*self.shared.part_out.get();
            let out = core::slice::from_raw_parts_mut(job.out_accum, job.b * NC_EXPERT_LATENT_SSOT);
            out.fill(0.0);
            for ei in 0..job.n_experts {
                let task = &job.tasks[ei];
                let e_base = ei * NC_CPU_MOE_MAX_B * NC_EXPERT_LATENT_SSOT;
                for k in 0..task.k_act {
                    let b_idx = task.active_b[k];
                    let src = &part[e_base + k * NC_EXPERT_LATENT_SSOT
                        ..e_base + (k + 1) * NC_EXPERT_LATENT_SSOT];
                    let dst = &mut out
                        [b_idx * NC_EXPERT_LATENT_SSOT..(b_idx + 1) * NC_EXPERT_LATENT_SSOT];
                    for d in 0..NC_EXPERT_LATENT_SSOT {
                        dst[d] += src[d];
                    }
                }
                let lo = self.shared.mid_nz_mask[ei * 2].load(Ordering::Relaxed);
                let hi = self.shared.mid_nz_mask[ei * 2 + 1].load(Ordering::Relaxed);
                self.total_w2_blocks_total += 128;
                self.total_w2_blocks_nonzero += (lo.count_ones() + hi.count_ones()) as u64;
            }
        }
        self.in_flight = false;
    }
}

fn worker_loop(shared: Arc<PoolShared>, tid: usize) {
    let mut seen_epoch = 0u64;
    loop {
        // Hot spin for ~150 µs between consecutive MoE layers so wakeup latency is < 0.2 µs!
        let mut spins = 0u32;
        loop {
            let cur = shared.epoch.load(Ordering::Acquire);
            if cur != seen_epoch {
                seen_epoch = cur;
                break;
            }
            if shared.shutdown.load(Ordering::Acquire) {
                return;
            }
            spins += 1;
            if spins > 25_000 {
                let mut g = shared.wake_mu.lock().unwrap();
                while shared.epoch.load(Ordering::Acquire) == seen_epoch
                    && !shared.shutdown.load(Ordering::Acquire)
                {
                    g = shared.wake_cv.wait(g).unwrap();
                }
                if shared.shutdown.load(Ordering::Acquire) {
                    return;
                }
                seen_epoch = shared.epoch.load(Ordering::Acquire);
                break;
            }
            core::hint::spin_loop();
        }
        unsafe {
            run_worker_slice(&shared, tid);
        }
    }
}

unsafe fn run_worker_slice(shared: &PoolShared, tid: usize) {
    let job = &*shared.job.get();
    let n_t = shared.n_threads;

    // ------------------------------------------------------------------------
    // Phase 1: W1 [4096, 768] + clamped_relu2_16 -> mid_even/mid_odd + u128 nz_mask
    // Partition 4096 rows in 32-row aligned blocks (= 128 blocks) so each thread owns
    // disjoint W2 blocks and updates `mid_nz_mask` cleanly!
    // ------------------------------------------------------------------------
    let total_w1_blocks = job.n_experts * 128; // 128 blocks of 32 rows per expert
    let blk_start = (total_w1_blocks * tid) / n_t;
    let blk_end = (total_w1_blocks * (tid + 1)) / n_t;

    let mid_even = &mut *shared.mid_even.get();
    let mid_odd = &mut *shared.mid_odd.get();

    let mut cur_ei = usize::MAX;
    let mut nz_lo = 0u64;
    let mut nz_hi = 0u64;

    for gblk in blk_start..blk_end {
        let ei = gblk / 128;
        let blk = gblk - ei * 128; // 0..127 (each block = 32 output rows of W1)
        if ei != cur_ei {
            if cur_ei != usize::MAX {
                if nz_lo != 0 {
                    shared.mid_nz_mask[cur_ei * 2].fetch_or(nz_lo, Ordering::Relaxed);
                }
                if nz_hi != 0 {
                    shared.mid_nz_mask[cur_ei * 2 + 1].fetch_or(nz_hi, Ordering::Relaxed);
                }
            }
            cur_ei = ei;
            nz_lo = 0;
            nz_hi = 0;
        }
        let task = &job.tasks[ei];
        let eid = task.expert_id;
        let s2 = *job.w1_scale2.add(eid);
        let row0 = blk * 32;
        let mut any_nz = false;

        for r_off in 0..32 {
            let row = row0 + r_off;
            let row_idx = eid * NC_EXPERT_HIDDEN_SSOT + row;
            let w_row = job.w1_data.add(row_idx * 384);
            let s_row = job.w1_scale.add(row_idx * 24);
            let mut acc = [0.0f32; NC_CPU_MOE_MAX_B];

            #[cfg(target_arch = "x86_64")]
            if shared.use_avx512 {
                dot_nvfp4_row_avx512_768(w_row, s_row, job, task, &mut acc);
            } else if shared.use_avx2 {
                dot_nvfp4_row_avx2_768(w_row, s_row, job, task, &mut acc);
            } else {
                dot_nvfp4_row_scalar_768(w_row, s_row, job, task, &mut acc);
            }
            #[cfg(not(target_arch = "x86_64"))]
            dot_nvfp4_row_scalar_768(w_row, s_row, job, task, &mut acc);

            let half_idx = row >> 1;
            let is_odd = (row & 1) != 0;
            for (k, &acc_k) in acc.iter().enumerate().take(task.k_act) {
                let v = clamped_relu2_16(acc_k * s2);
                if v != 0.0 {
                    any_nz = true;
                }
                let idx = (ei * NC_CPU_MOE_MAX_B + k) * (NC_EXPERT_HIDDEN_SSOT / 2) + half_idx;
                if is_odd {
                    *mid_odd.as_mut_ptr().add(idx) = v;
                } else {
                    *mid_even.as_mut_ptr().add(idx) = v;
                }
            }
        }
        if any_nz {
            if blk < 64 {
                nz_lo |= 1u64 << blk;
            } else {
                nz_hi |= 1u64 << (blk - 64);
            }
        }
    }
    if cur_ei != usize::MAX {
        if nz_lo != 0 {
            shared.mid_nz_mask[cur_ei * 2].fetch_or(nz_lo, Ordering::Relaxed);
        }
        if nz_hi != 0 {
            shared.mid_nz_mask[cur_ei * 2 + 1].fetch_or(nz_hi, Ordering::Relaxed);
        }
    }

    // Barrier between Phase 1 (W1) and Phase 2 (W2).
    shared.phase1_done.fetch_add(1, Ordering::AcqRel);
    while shared.phase1_done.load(Ordering::Acquire) < n_t {
        core::hint::spin_loop();
    }

    // ------------------------------------------------------------------------
    // Phase 2: W2 [768, 4096] with u128 ReLU² block sparsity skipping!
    // ------------------------------------------------------------------------
    let total_w2_rows = job.n_experts * NC_EXPERT_LATENT_SSOT;
    let r_start = (total_w2_rows * tid) / n_t;
    let r_end = (total_w2_rows * (tid + 1)) / n_t;

    let part_out = &mut *shared.part_out.get();
    let mid_even_ro = &*shared.mid_even.get();
    let mid_odd_ro = &*shared.mid_odd.get();

    for gr in r_start..r_end {
        let ei = gr / NC_EXPERT_LATENT_SSOT;
        let row = gr - ei * NC_EXPERT_LATENT_SSOT;
        let task = &job.tasks[ei];
        let eid = task.expert_id;
        let s2 = *job.w2_scale2.add(eid);
        let nz_lo_e = shared.mid_nz_mask[ei * 2].load(Ordering::Relaxed);
        let nz_hi_e = shared.mid_nz_mask[ei * 2 + 1].load(Ordering::Relaxed);

        let row_idx = eid * NC_EXPERT_LATENT_SSOT + row;
        let w_row = job.w2_data.add(row_idx * 2048);
        let s_row = job.w2_scale.add(row_idx * 128);
        let mut acc = [0.0f32; NC_CPU_MOE_MAX_B];

        if (nz_lo_e | nz_hi_e) != 0 {
            #[cfg(target_arch = "x86_64")]
            if shared.use_avx512 {
                dot_nvfp4_row_avx512_4096_sparse(
                    w_row,
                    s_row,
                    mid_even_ro,
                    mid_odd_ro,
                    ei,
                    task.k_act,
                    nz_lo_e,
                    nz_hi_e,
                    &mut acc,
                );
            } else if shared.use_avx2 {
                dot_nvfp4_row_avx2_4096_sparse(
                    w_row,
                    s_row,
                    mid_even_ro,
                    mid_odd_ro,
                    ei,
                    task.k_act,
                    nz_lo_e,
                    nz_hi_e,
                    &mut acc,
                );
            } else {
                dot_nvfp4_row_scalar_4096_sparse(
                    w_row,
                    s_row,
                    mid_even_ro,
                    mid_odd_ro,
                    ei,
                    task.k_act,
                    nz_lo_e,
                    nz_hi_e,
                    &mut acc,
                );
            }
            #[cfg(not(target_arch = "x86_64"))]
            dot_nvfp4_row_scalar_4096_sparse(
                w_row,
                s_row,
                mid_even_ro,
                mid_odd_ro,
                ei,
                task.k_act,
                nz_lo_e,
                nz_hi_e,
                &mut acc,
            );
        }

        for (k, &acc_k) in acc.iter().enumerate().take(task.k_act) {
            let idx = (ei * NC_CPU_MOE_MAX_B + k) * NC_EXPERT_LATENT_SSOT + row;
            *part_out.as_mut_ptr().add(idx) = acc_k * (task.active_w[k] * s2);
        }
    }

    shared.phase2_done.fetch_add(1, Ordering::Release);
}

#[inline]
unsafe fn dot_nvfp4_row_scalar_768(
    w_row: *const u8,
    s_row: *const u8,
    job: &CpuMoeJob,
    task: &CpuColdExpertTask,
    acc: &mut [f32; NC_CPU_MOE_MAX_B],
) {
    for blk in 0..24 {
        let sc = UE4M3_LUT[*s_row.add(blk) as usize];
        let wp = w_row.add(blk * 16);
        let x0 = blk * 16;
        let mut bacc = [0.0f32; NC_CPU_MOE_MAX_B];
        for j in 0..16 {
            let byte = *wp.add(j);
            let w_ev = E2M1_F32_LUT[(byte & 0x0F) as usize];
            let w_od = E2M1_F32_LUT[(byte >> 4) as usize];
            for (k, bacc_k) in bacc.iter_mut().enumerate().take(task.k_act) {
                let bi = task.active_b[k];
                *bacc_k += w_ev * job.x_even[bi][x0 + j] + w_od * job.x_odd[bi][x0 + j];
            }
        }
        for k in 0..task.k_act {
            acc[k] += bacc[k] * sc;
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn dot_nvfp4_row_scalar_4096_sparse(
    w_row: *const u8,
    s_row: *const u8,
    mid_even: &[f32],
    mid_odd: &[f32],
    ei: usize,
    k_act: usize,
    nz_lo: u64,
    nz_hi: u64,
    acc: &mut [f32; NC_CPU_MOE_MAX_B],
) {
    let base_e = ei * NC_CPU_MOE_MAX_B * (NC_EXPERT_HIDDEN_SSOT / 2);
    for half in 0..2 {
        let mut mask = if half == 0 { nz_lo } else { nz_hi };
        let blk_base = half * 64;
        while mask != 0 {
            let tz = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let blk = blk_base + tz;
            let sc = UE4M3_LUT[*s_row.add(blk) as usize];
            let wp = w_row.add(blk * 16);
            let x0 = blk * 16;
            let mut bacc = [0.0f32; NC_CPU_MOE_MAX_B];
            for j in 0..16 {
                let byte = *wp.add(j);
                let w_ev = E2M1_F32_LUT[(byte & 0x0F) as usize];
                let w_od = E2M1_F32_LUT[(byte >> 4) as usize];
                for (k, bacc_k) in bacc.iter_mut().enumerate().take(k_act) {
                    let off = base_e + k * (NC_EXPERT_HIDDEN_SSOT / 2) + x0 + j;
                    *bacc_k +=
                        w_ev * *mid_even.get_unchecked(off) + w_od * *mid_odd.get_unchecked(off);
                }
            }
            for k in 0..k_act {
                acc[k] += bacc[k] * sc;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
unsafe fn dot_nvfp4_row_avx512_768(
    w_row: *const u8,
    s_row: *const u8,
    job: &CpuMoeJob,
    task: &CpuColdExpertTask,
    acc: &mut [f32; NC_CPU_MOE_MAX_B],
) {
    use core::arch::x86_64::*;
    // 2x E2M1 exact signed i8 LUT: {0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12}
    let lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    let mask_lo = _mm_set1_epi8(0x0F);

    let mut vacc = [_mm512_setzero_ps(); NC_CPU_MOE_MAX_B];
    let k_act = task.k_act;
    let b0 = task.active_b[0];
    let b1 = task.active_b[1];
    let b2 = task.active_b[2];
    let b3 = task.active_b[3];

    for blk in 0..24 {
        let sc = _mm512_set1_ps(UE4M3_LUT[*s_row.add(blk) as usize] * 0.5);
        let raw = _mm_loadu_si128(w_row.add(blk * 16).cast());
        let lo_nib = _mm_and_si128(raw, mask_lo);
        let hi_nib = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo);
        let w_ev = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, lo_nib)));
        let w_od = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, hi_nib)));
        let x0 = blk * 16;

        let p0 = _mm512_fmadd_ps(
            w_ev,
            _mm512_loadu_ps(job.x_even[b0].as_ptr().add(x0)),
            _mm512_mul_ps(w_od, _mm512_loadu_ps(job.x_odd[b0].as_ptr().add(x0))),
        );
        vacc[0] = _mm512_fmadd_ps(p0, sc, vacc[0]);
        if k_act >= 2 {
            let p1 = _mm512_fmadd_ps(
                w_ev,
                _mm512_loadu_ps(job.x_even[b1].as_ptr().add(x0)),
                _mm512_mul_ps(w_od, _mm512_loadu_ps(job.x_odd[b1].as_ptr().add(x0))),
            );
            vacc[1] = _mm512_fmadd_ps(p1, sc, vacc[1]);
        }
        if k_act >= 3 {
            let p2 = _mm512_fmadd_ps(
                w_ev,
                _mm512_loadu_ps(job.x_even[b2].as_ptr().add(x0)),
                _mm512_mul_ps(w_od, _mm512_loadu_ps(job.x_odd[b2].as_ptr().add(x0))),
            );
            vacc[2] = _mm512_fmadd_ps(p2, sc, vacc[2]);
        }
        if k_act >= 4 {
            let p3 = _mm512_fmadd_ps(
                w_ev,
                _mm512_loadu_ps(job.x_even[b3].as_ptr().add(x0)),
                _mm512_mul_ps(w_od, _mm512_loadu_ps(job.x_odd[b3].as_ptr().add(x0))),
            );
            vacc[3] = _mm512_fmadd_ps(p3, sc, vacc[3]);
        }
    }
    for k in 0..k_act {
        acc[k] = _mm512_reduce_add_ps(vacc[k]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn dot_nvfp4_row_avx512_4096_sparse(
    w_row: *const u8,
    s_row: *const u8,
    mid_even: &[f32],
    mid_odd: &[f32],
    ei: usize,
    k_act: usize,
    nz_lo: u64,
    nz_hi: u64,
    acc: &mut [f32; NC_CPU_MOE_MAX_B],
) {
    use core::arch::x86_64::*;
    let lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    let mask_lo = _mm_set1_epi8(0x0F);

    let mut vacc = [_mm512_setzero_ps(); NC_CPU_MOE_MAX_B];
    let stride = NC_EXPERT_HIDDEN_SSOT / 2;
    let base_e = ei * NC_CPU_MOE_MAX_B * stride;
    let me_ptr = mid_even.as_ptr().add(base_e);
    let mo_ptr = mid_odd.as_ptr().add(base_e);

    for half in 0..2 {
        let mut mask = if half == 0 { nz_lo } else { nz_hi };
        let blk_base = half * 64;
        while mask != 0 {
            let tz = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let blk = blk_base + tz;
            let sc = _mm512_set1_ps(UE4M3_LUT[*s_row.add(blk) as usize] * 0.5);
            let raw = _mm_loadu_si128(w_row.add(blk * 16).cast());
            let lo_nib = _mm_and_si128(raw, mask_lo);
            let hi_nib = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo);
            let w_ev = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, lo_nib)));
            let w_od = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, hi_nib)));
            let x0 = blk * 16;

            let p0 = _mm512_fmadd_ps(
                w_ev,
                _mm512_loadu_ps(me_ptr.add(x0)),
                _mm512_mul_ps(w_od, _mm512_loadu_ps(mo_ptr.add(x0))),
            );
            vacc[0] = _mm512_fmadd_ps(p0, sc, vacc[0]);
            if k_act >= 2 {
                let p1 = _mm512_fmadd_ps(
                    w_ev,
                    _mm512_loadu_ps(me_ptr.add(stride + x0)),
                    _mm512_mul_ps(w_od, _mm512_loadu_ps(mo_ptr.add(stride + x0))),
                );
                vacc[1] = _mm512_fmadd_ps(p1, sc, vacc[1]);
            }
            if k_act >= 3 {
                let p2 = _mm512_fmadd_ps(
                    w_ev,
                    _mm512_loadu_ps(me_ptr.add(2 * stride + x0)),
                    _mm512_mul_ps(w_od, _mm512_loadu_ps(mo_ptr.add(2 * stride + x0))),
                );
                vacc[2] = _mm512_fmadd_ps(p2, sc, vacc[2]);
            }
            if k_act >= 4 {
                let p3 = _mm512_fmadd_ps(
                    w_ev,
                    _mm512_loadu_ps(me_ptr.add(3 * stride + x0)),
                    _mm512_mul_ps(w_od, _mm512_loadu_ps(mo_ptr.add(3 * stride + x0))),
                );
                vacc[3] = _mm512_fmadd_ps(p3, sc, vacc[3]);
            }
        }
    }
    for k in 0..k_act {
        acc[k] = _mm512_reduce_add_ps(vacc[k]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn avx2_hsum256_ps(v: core::arch::x86_64::__m256) -> f32 {
    use core::arch::x86_64::*;
    let hi = _mm256_extractf128_ps::<1>(v);
    let lo = _mm256_castps256_ps128(v);
    let s4 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(s4);
    let s2 = _mm_add_ps(s4, shuf);
    let s1 = _mm_add_ss(s2, _mm_movehl_ps(shuf, s2));
    _mm_cvtss_f32(s1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_nvfp4_row_avx2_768(
    w_row: *const u8,
    s_row: *const u8,
    job: &CpuMoeJob,
    task: &CpuColdExpertTask,
    acc: &mut [f32; NC_CPU_MOE_MAX_B],
) {
    use core::arch::x86_64::*;
    // 2x E2M1 exact signed i8 LUT (identical to AVX-512 path, scaled by 0.5 in `sc`).
    let lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    let mask_lo = _mm_set1_epi8(0x0F);

    let mut vacc = [_mm256_setzero_ps(); NC_CPU_MOE_MAX_B];
    let k_act = task.k_act;
    let b0 = task.active_b[0];
    let b1 = task.active_b[1];
    let b2 = task.active_b[2];
    let b3 = task.active_b[3];

    for blk in 0..24 {
        let sc = _mm256_set1_ps(UE4M3_LUT[*s_row.add(blk) as usize] * 0.5);
        let raw = _mm_loadu_si128(w_row.add(blk * 16).cast());
        let ev_i8 = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mask_lo));
        let od_i8 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo));

        let w_ev_lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(ev_i8));
        let w_od_lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(od_i8));
        let w_ev_hi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(ev_i8)));
        let w_od_hi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(od_i8)));
        let x0 = blk * 16;

        let p0_lo = _mm256_fmadd_ps(
            w_ev_lo,
            _mm256_loadu_ps(job.x_even[b0].as_ptr().add(x0)),
            _mm256_mul_ps(w_od_lo, _mm256_loadu_ps(job.x_odd[b0].as_ptr().add(x0))),
        );
        let p0_hi = _mm256_fmadd_ps(
            w_ev_hi,
            _mm256_loadu_ps(job.x_even[b0].as_ptr().add(x0 + 8)),
            _mm256_mul_ps(w_od_hi, _mm256_loadu_ps(job.x_odd[b0].as_ptr().add(x0 + 8))),
        );
        vacc[0] = _mm256_fmadd_ps(_mm256_add_ps(p0_lo, p0_hi), sc, vacc[0]);

        if k_act >= 2 {
            let p1_lo = _mm256_fmadd_ps(
                w_ev_lo,
                _mm256_loadu_ps(job.x_even[b1].as_ptr().add(x0)),
                _mm256_mul_ps(w_od_lo, _mm256_loadu_ps(job.x_odd[b1].as_ptr().add(x0))),
            );
            let p1_hi = _mm256_fmadd_ps(
                w_ev_hi,
                _mm256_loadu_ps(job.x_even[b1].as_ptr().add(x0 + 8)),
                _mm256_mul_ps(w_od_hi, _mm256_loadu_ps(job.x_odd[b1].as_ptr().add(x0 + 8))),
            );
            vacc[1] = _mm256_fmadd_ps(_mm256_add_ps(p1_lo, p1_hi), sc, vacc[1]);
        }
        if k_act >= 3 {
            let p2_lo = _mm256_fmadd_ps(
                w_ev_lo,
                _mm256_loadu_ps(job.x_even[b2].as_ptr().add(x0)),
                _mm256_mul_ps(w_od_lo, _mm256_loadu_ps(job.x_odd[b2].as_ptr().add(x0))),
            );
            let p2_hi = _mm256_fmadd_ps(
                w_ev_hi,
                _mm256_loadu_ps(job.x_even[b2].as_ptr().add(x0 + 8)),
                _mm256_mul_ps(w_od_hi, _mm256_loadu_ps(job.x_odd[b2].as_ptr().add(x0 + 8))),
            );
            vacc[2] = _mm256_fmadd_ps(_mm256_add_ps(p2_lo, p2_hi), sc, vacc[2]);
        }
        if k_act >= 4 {
            let p3_lo = _mm256_fmadd_ps(
                w_ev_lo,
                _mm256_loadu_ps(job.x_even[b3].as_ptr().add(x0)),
                _mm256_mul_ps(w_od_lo, _mm256_loadu_ps(job.x_odd[b3].as_ptr().add(x0))),
            );
            let p3_hi = _mm256_fmadd_ps(
                w_ev_hi,
                _mm256_loadu_ps(job.x_even[b3].as_ptr().add(x0 + 8)),
                _mm256_mul_ps(w_od_hi, _mm256_loadu_ps(job.x_odd[b3].as_ptr().add(x0 + 8))),
            );
            vacc[3] = _mm256_fmadd_ps(_mm256_add_ps(p3_lo, p3_hi), sc, vacc[3]);
        }
    }
    for k in 0..k_act {
        acc[k] = avx2_hsum256_ps(vacc[k]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn dot_nvfp4_row_avx2_4096_sparse(
    w_row: *const u8,
    s_row: *const u8,
    mid_even: &[f32],
    mid_odd: &[f32],
    ei: usize,
    k_act: usize,
    nz_lo: u64,
    nz_hi: u64,
    acc: &mut [f32; NC_CPU_MOE_MAX_B],
) {
    use core::arch::x86_64::*;
    let lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    let mask_lo = _mm_set1_epi8(0x0F);

    let mut vacc = [_mm256_setzero_ps(); NC_CPU_MOE_MAX_B];
    let stride = NC_EXPERT_HIDDEN_SSOT / 2;
    let base_e = ei * NC_CPU_MOE_MAX_B * stride;
    let me_ptr = mid_even.as_ptr().add(base_e);
    let mo_ptr = mid_odd.as_ptr().add(base_e);

    for half in 0..2 {
        let mut mask = if half == 0 { nz_lo } else { nz_hi };
        let blk_base = half * 64;
        while mask != 0 {
            let tz = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let blk = blk_base + tz;
            let sc = _mm256_set1_ps(UE4M3_LUT[*s_row.add(blk) as usize] * 0.5);
            let raw = _mm_loadu_si128(w_row.add(blk * 16).cast());
            let ev_i8 = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mask_lo));
            let od_i8 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo));

            let w_ev_lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(ev_i8));
            let w_od_lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(od_i8));
            let w_ev_hi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(ev_i8)));
            let w_od_hi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(od_i8)));
            let x0 = blk * 16;

            let p0_lo = _mm256_fmadd_ps(
                w_ev_lo,
                _mm256_loadu_ps(me_ptr.add(x0)),
                _mm256_mul_ps(w_od_lo, _mm256_loadu_ps(mo_ptr.add(x0))),
            );
            let p0_hi = _mm256_fmadd_ps(
                w_ev_hi,
                _mm256_loadu_ps(me_ptr.add(x0 + 8)),
                _mm256_mul_ps(w_od_hi, _mm256_loadu_ps(mo_ptr.add(x0 + 8))),
            );
            vacc[0] = _mm256_fmadd_ps(_mm256_add_ps(p0_lo, p0_hi), sc, vacc[0]);

            if k_act >= 2 {
                let p1_lo = _mm256_fmadd_ps(
                    w_ev_lo,
                    _mm256_loadu_ps(me_ptr.add(stride + x0)),
                    _mm256_mul_ps(w_od_lo, _mm256_loadu_ps(mo_ptr.add(stride + x0))),
                );
                let p1_hi = _mm256_fmadd_ps(
                    w_ev_hi,
                    _mm256_loadu_ps(me_ptr.add(stride + x0 + 8)),
                    _mm256_mul_ps(w_od_hi, _mm256_loadu_ps(mo_ptr.add(stride + x0 + 8))),
                );
                vacc[1] = _mm256_fmadd_ps(_mm256_add_ps(p1_lo, p1_hi), sc, vacc[1]);
            }
            if k_act >= 3 {
                let p2_lo = _mm256_fmadd_ps(
                    w_ev_lo,
                    _mm256_loadu_ps(me_ptr.add(2 * stride + x0)),
                    _mm256_mul_ps(w_od_lo, _mm256_loadu_ps(mo_ptr.add(2 * stride + x0))),
                );
                let p2_hi = _mm256_fmadd_ps(
                    w_ev_hi,
                    _mm256_loadu_ps(me_ptr.add(2 * stride + x0 + 8)),
                    _mm256_mul_ps(w_od_hi, _mm256_loadu_ps(mo_ptr.add(2 * stride + x0 + 8))),
                );
                vacc[2] = _mm256_fmadd_ps(_mm256_add_ps(p2_lo, p2_hi), sc, vacc[2]);
            }
            if k_act >= 4 {
                let p3_lo = _mm256_fmadd_ps(
                    w_ev_lo,
                    _mm256_loadu_ps(me_ptr.add(3 * stride + x0)),
                    _mm256_mul_ps(w_od_lo, _mm256_loadu_ps(mo_ptr.add(3 * stride + x0))),
                );
                let p3_hi = _mm256_fmadd_ps(
                    w_ev_hi,
                    _mm256_loadu_ps(me_ptr.add(3 * stride + x0 + 8)),
                    _mm256_mul_ps(w_od_hi, _mm256_loadu_ps(mo_ptr.add(3 * stride + x0 + 8))),
                );
                vacc[3] = _mm256_fmadd_ps(_mm256_add_ps(p3_lo, p3_hi), sc, vacc[3]);
            }
        }
    }
    for k in 0..k_act {
        acc[k] = avx2_hsum256_ps(vacc[k]);
    }
}

/// Suppresses unused-constant warnings when compiling tests/features cleanly.
#[allow(dead_code)]
pub(crate) const fn _stride_sanity() -> usize {
    NC_W1_DATA_STRIDE + NC_W1_SCALE_STRIDE + NC_W2_DATA_STRIDE + NC_W2_SCALE_STRIDE + NC_TOP_K_SSOT
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_cold_moe_pool_matches_exact_reference() {
        // Construct 2 synthetic experts and 2 tokens sharing expert 1 + token 0 using expert 0.
        let n_exp = 2usize;
        let mut w1_data = vec![0u8; n_exp * NC_W1_DATA_STRIDE];
        let mut w1_scale = vec![0x38u8; n_exp * NC_W1_SCALE_STRIDE]; // UE4M3 0x38 = 1.0
        let w1_scale2 = [0.25f32, 0.5f32];
        let mut w2_data = vec![0u8; n_exp * NC_W2_DATA_STRIDE];
        let mut w2_scale = vec![0x38u8; n_exp * NC_W2_SCALE_STRIDE];
        let w2_scale2 = [0.125f32, 0.375f32];

        for (i, b) in w1_data.iter_mut().enumerate() {
            let lo = ((i * 7 + 3) % 16) as u8;
            let hi = ((i * 11 + 5) % 16) as u8;
            *b = lo | (hi << 4);
        }
        for (i, b) in w2_data.iter_mut().enumerate() {
            let lo = ((i * 5 + 1) % 16) as u8;
            let hi = ((i * 13 + 2) % 16) as u8;
            *b = lo | (hi << 4);
        }
        // Vary scales too
        for (i, s) in w1_scale.iter_mut().enumerate() {
            *s = [0x30u8, 0x38, 0x40, 0x3C][i % 4];
        }
        for (i, s) in w2_scale.iter_mut().enumerate() {
            *s = [0x34u8, 0x38, 0x3C, 0x40][i % 4];
        }

        let b = 2usize;
        let mut gate_down = vec![0.0f32; b * 1280];
        for bi in 0..b {
            for d in 0..NC_EXPERT_LATENT_SSOT {
                gate_down[bi * 1280 + 512 + d] = (((bi * 101 + d * 17) % 29) as f32 - 14.0) * 0.05;
            }
        }

        let tasks = [
            CpuColdExpertTask {
                expert_id: 0,
                k_act: 1,
                active_b: [0, 0, 0, 0],
                active_w: [0.6, 0.0, 0.0, 0.0],
            },
            CpuColdExpertTask {
                expert_id: 1,
                k_act: 2,
                active_b: [0, 1, 0, 0],
                active_w: [0.4, 0.75, 0.0, 0.0],
            },
        ];

        // Reference direct calculation
        let mut expected = vec![0.0f32; b * NC_EXPERT_LATENT_SSOT];
        for task in &tasks {
            let eid = task.expert_id;
            for k in 0..task.k_act {
                let bi = task.active_b[k];
                let x = &gate_down[bi * 1280 + 512..bi * 1280 + 512 + NC_EXPERT_LATENT_SSOT];
                let mut mid = vec![0.0f32; NC_EXPERT_HIDDEN_SSOT];
                for (r, mid_r) in mid.iter_mut().enumerate().take(NC_EXPERT_HIDDEN_SSOT) {
                    let row_idx = eid * NC_EXPERT_HIDDEN_SSOT + r;
                    let mut sum = 0.0f32;
                    for blk in 0..24 {
                        let sc = UE4M3_LUT[w1_scale[row_idx * 24 + blk] as usize];
                        let mut bs = 0.0f32;
                        for j in 0..16 {
                            let byte = w1_data[row_idx * 384 + blk * 16 + j];
                            bs += E2M1_F32_LUT[(byte & 0x0F) as usize] * x[blk * 32 + j * 2]
                                + E2M1_F32_LUT[(byte >> 4) as usize] * x[blk * 32 + j * 2 + 1];
                        }
                        sum += bs * sc;
                    }
                    *mid_r = clamped_relu2_16(sum * w1_scale2[eid]);
                }
                for r in 0..NC_EXPERT_LATENT_SSOT {
                    let row_idx = eid * NC_EXPERT_LATENT_SSOT + r;
                    let mut sum = 0.0f32;
                    for blk in 0..128 {
                        let sc = UE4M3_LUT[w2_scale[row_idx * 128 + blk] as usize];
                        let mut bs = 0.0f32;
                        for j in 0..16 {
                            let byte = w2_data[row_idx * 2048 + blk * 16 + j];
                            bs += E2M1_F32_LUT[(byte & 0x0F) as usize] * mid[blk * 32 + j * 2]
                                + E2M1_F32_LUT[(byte >> 4) as usize] * mid[blk * 32 + j * 2 + 1];
                        }
                        sum += bs * sc;
                    }
                    expected[bi * NC_EXPERT_LATENT_SSOT + r] +=
                        sum * (task.active_w[k] * w2_scale2[eid]);
                }
            }
        }

        let mut pool = NcCpuMoePool::new(Some(4));
        let mut actual = vec![0.0f32; b * NC_EXPERT_LATENT_SSOT];
        unsafe {
            pool.submit_async(
                w1_data.as_ptr(),
                w1_scale.as_ptr(),
                w1_scale2.as_ptr(),
                w2_data.as_ptr(),
                w2_scale.as_ptr(),
                w2_scale2.as_ptr(),
                &gate_down,
                &tasks,
                b,
                actual.as_mut_ptr(),
            );
        }
        pool.join_and_help();

        let mut max_err = 0.0f32;
        for (a, e) in actual.iter().zip(expected.iter()) {
            let err = (a - e).abs();
            if err > max_err {
                max_err = err;
            }
        }
        assert!(
            max_err < 1e-3,
            "CPU cold-MoE mismatch: max_err={max_err} (avx512={})",
            pool.uses_avx512()
        );
    }
}
