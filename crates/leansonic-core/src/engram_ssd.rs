//! Engram (PLE) NVMe SSD Direct Streaming (`--engram-ssd`, Issue #563, v2.19.0).
//!
//! Keeps 20–38 GiB Engram / PLE n-gram tables pinned on NVMe SSD without polluting the Linux OS
//! page cache, freeing 20–38 GiB of Host RAM on 32–64 GB consumer systems paired with 16 GB GPUs.
//!
//! Backed by Lean 4 formal proofs in `spec/LeanSonic/Proofs/EngramPrefetch.lean`:
//! - `engram_odirect_alignment_and_containment`: 4 KiB sector-aligned `O_DIRECT` offset & length
//!   strictly contain `[off, off + len)` and never overrun EOF.
//! - `engram_ssd_bounded_ram_conservation`: resident host memory is strictly bounded by
//!   `cache_budget_bytes + inflight_scratch_bytes`, independent of total table size.
//!
//! Guarantees `0-ULP` bit-exact equivalence with RAM-resident `mmap` Engram across both hot-cache
//! hits and `O_DIRECT` SSD misses.

use std::alloc::{alloc, dealloc, Layout};
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io;
use std::os::unix::fs::FileExt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

/// Canonical 4 KiB NVMe / Linux `O_DIRECT` sector alignment.
pub const O_DIRECT_ALIGN: usize = 4096;

/// Default bounded hot-row cache budget in MiB (`--engram-ssd-cache-mib`, default `256 MiB`).
pub const DEFAULT_ENGRAM_SSD_CACHE_MIB: usize = 256;

/// Default persistent worker count for window-parallel verify gather (`#800`).
pub const DEFAULT_VERIFY_PARALLEL_WORKERS: usize = 8;

/// Default minimum unique misses in a verify window before dispatching to the persistent worker
/// pool (`#800`); smaller miss counts stay synchronous on a reusable 4 KiB-aligned bounce buffer.
pub const DEFAULT_VERIFY_PARALLEL_THRESHOLD: usize = 8;

/// Maximum logical PLE row references in a single `verify_batch_slots` window (`32 * 8 * 16`).
pub const MAX_VERIFY_WINDOW_REFS: usize = 4096;

/// Execution mode for `verify_batch_slots` Engram SSD gather (`#800` A/B/C evaluation).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SsdVerifyGatherMode {
    /// Arm A: legacy per-row serial `read_row_bytes`.
    Serial,
    /// Arm B: legacy `prewarm_batch_parallel` followed by per-row `read_row_bytes`.
    PrewarmParallel,
    /// Arm C: single-pass window-parallel gather with persistent workers & direct destination scatter.
    WindowParallel,
}

/// Per-window telemetry snapshot for `#800` empirical profiling & ABBA evaluation.
#[derive(Debug, Clone, Copy, Default)]
pub struct VerifyGatherWindowStats {
    pub logical_refs: usize,
    pub hits: usize,
    pub unique_misses: usize,
    pub io_ops: usize,
    pub io_bytes: u64,
    pub gather_ns: u64,
}

/// Configuration for `--engram-ssd` / `LEANSONIC_ENGRAM_SSD` and optional external
/// `--engram-ssd-source <dir>` / `LEANSONIC_ENGRAM_SSD_SOURCE` (`#563`, `#838`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngramSsdConfig {
    pub enabled: bool,
    pub cache_mib: usize,
    pub io_threads: usize,
    pub source_dir: Option<PathBuf>,
}

impl EngramSsdConfig {
    pub fn from_env() -> Self {
        let enabled = std::env::var("LEANSONIC_ENGRAM_SSD").ok().is_some_and(|v| {
            let s = v.trim();
            s == "1" || s.eq_ignore_ascii_case("true") || s.eq_ignore_ascii_case("on")
        });
        let cache_mib = std::env::var("LEANSONIC_ENGRAM_SSD_CACHE_MIB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_ENGRAM_SSD_CACHE_MIB)
            .clamp(1, 16_384);
        let source_dir = std::env::var("LEANSONIC_ENGRAM_SSD_SOURCE")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);
        Self {
            enabled,
            cache_mib,
            io_threads: 8,
            source_dir,
        }
    }
}

/// Fail-closed validation of Engram SSD shard descriptors (`#838`, mirrored in
/// `EngramPrefetch.lean::engram_external_source_shape_match_fail_closed_838`).
///
/// Guarantees:
/// - Exact shard count (`specs.len() == expected_shards`, `> 0`)
/// - Each shard has valid `(is_fp8, row_bytes)` (`(true, 128)` for FP8 E4M3 or `(false, 256)` for BF16)
/// - Uniform `row_bytes` and `is_fp8` across all shards
/// - Exact byte length `tensor_byte_len == expected_rows_per_shard * row_bytes` (zero truncation/OOB)
pub fn validate_engram_shard_specs(
    specs: &[EngramShardSpec],
    expected_shards: usize,
    expected_rows_per_shard: usize,
) -> Result<(), String> {
    if expected_shards == 0 || specs.len() != expected_shards {
        return Err(format!(
            "Engram SSD shard count mismatch: got {}, expected {}",
            specs.len(),
            expected_shards
        ));
    }
    let first_fp8 = specs[0].is_fp8;
    let first_rb = specs[0].row_bytes;
    for (idx, sp) in specs.iter().enumerate() {
        let expected_rb = if sp.is_fp8 { 128usize } else { 256usize };
        if sp.row_bytes != expected_rb {
            return Err(format!(
                "Engram SSD shard {idx} invalid row_bytes={} for is_fp8={} (expected {})",
                sp.row_bytes, sp.is_fp8, expected_rb
            ));
        }
        if sp.is_fp8 != first_fp8 || sp.row_bytes != first_rb {
            return Err(format!(
                "Engram SSD shard {idx} mixed format (is_fp8={}, row_bytes={}) != shard 0 (is_fp8={}, row_bytes={})",
                sp.is_fp8, sp.row_bytes, first_fp8, first_rb
            ));
        }
        let expected_bytes = (expected_rows_per_shard as u64).saturating_mul(sp.row_bytes as u64);
        if sp.tensor_byte_len != expected_bytes {
            return Err(format!(
                "Engram SSD shard {idx} byte length {} != expected {} ({} rows * {} B)",
                sp.tensor_byte_len, expected_bytes, expected_rows_per_shard, sp.row_bytes
            ));
        }
    }
    Ok(())
}

/// Pure 4 KiB alignment helper mirroring `EngramPrefetch.oDirectAlignDown4K` & `oDirectAlignLen4K`.
#[inline]
pub const fn align_4k_range(off: u64, len: usize) -> (u64, usize, usize) {
    let a = O_DIRECT_ALIGN as u64;
    let aligned_off = (off / a) * a;
    let delta = (off - aligned_off) as usize;
    let aligned_len = (delta + len).div_ceil(O_DIRECT_ALIGN) * O_DIRECT_ALIGN;
    (aligned_off, aligned_len, delta)
}

/// RAII 4 KiB-aligned bounce buffer for Linux `O_DIRECT` `pread` (zero leaks, zero external crates).
struct AlignedBuf4K {
    ptr: *mut u8,
    layout: Layout,
}

impl AlignedBuf4K {
    fn new(len: usize) -> io::Result<Self> {
        let sz = len.max(O_DIRECT_ALIGN).div_ceil(O_DIRECT_ALIGN) * O_DIRECT_ALIGN;
        let layout = Layout::from_size_align(sz, O_DIRECT_ALIGN)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        let ptr = unsafe { alloc(layout) };
        if ptr.is_null() {
            return Err(io::Error::new(
                io::ErrorKind::OutOfMemory,
                "AlignedBuf4K allocation failed",
            ));
        }
        Ok(Self { ptr, layout })
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.layout.size()) }
    }
}

impl Drop for AlignedBuf4K {
    fn drop(&mut self) {
        unsafe { dealloc(self.ptr, self.layout) };
    }
}

/// Descriptor for one safetensors Engram shard on NVMe SSD.
#[derive(Debug, Clone)]
pub struct EngramShardSpec {
    pub path: PathBuf,
    pub tensor_file_offset: u64,
    pub tensor_byte_len: u64,
    pub row_bytes: usize,
    pub is_fp8: bool,
}

struct OpenShardFile {
    file: File,
    odirect: bool,
    #[allow(dead_code)]
    file_len: u64,
}

#[cfg(target_os = "linux")]
extern "C" {
    fn posix_fadvise(
        fd: std::os::raw::c_int,
        offset: i64,
        len: i64,
        advice: std::os::raw::c_int,
    ) -> std::os::raw::c_int;
}

fn open_shard_direct_or_fallback(path: &PathBuf) -> io::Result<OpenShardFile> {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::OpenOptionsExt;
        #[cfg(target_arch = "aarch64")]
        const O_DIRECT_FLAG: i32 = 0x10000;
        #[cfg(not(target_arch = "aarch64"))]
        const O_DIRECT_FLAG: i32 = 0x4000;

        if let Ok(file) = OpenOptions::new()
            .read(true)
            .custom_flags(O_DIRECT_FLAG)
            .open(path)
        {
            let file_len = file.metadata()?.len();
            // Probe a single 4 KiB aligned read to confirm filesystem supports O_DIRECT
            if file_len >= O_DIRECT_ALIGN as u64 {
                if let Ok(mut probe) = AlignedBuf4K::new(O_DIRECT_ALIGN) {
                    if file.read_at(probe.as_mut_slice(), 0).is_ok() {
                        return Ok(OpenShardFile {
                            file,
                            odirect: true,
                            file_len,
                        });
                    }
                }
            } else {
                return Ok(OpenShardFile {
                    file,
                    odirect: true,
                    file_len,
                });
            }
        }
    }
    let file = OpenOptions::new().read(true).open(path)?;
    let file_len = file.metadata()?.len();
    Ok(OpenShardFile {
        file,
        odirect: false,
        file_len,
    })
}

/// One stripe of the 16-way sharded bounded CLOCK/FIFO-eviction hot-row cache.
struct CacheStripe {
    max_entries: usize,
    row_bytes: usize,
    map: HashMap<u64, usize>,
    keys: Vec<u64>,
    data: Vec<u8>,
    ref_bits: Vec<u8>,
    hand: usize,
}

impl CacheStripe {
    fn new(max_entries: usize, row_bytes: usize) -> Self {
        let cap = max_entries.max(1);
        Self {
            max_entries: cap,
            row_bytes,
            map: HashMap::with_capacity(cap),
            keys: Vec::with_capacity(cap),
            data: Vec::with_capacity(cap.saturating_mul(row_bytes)),
            ref_bits: Vec::with_capacity(cap),
            hand: 0,
        }
    }

    #[inline]
    fn get_into(&mut self, key: u64, dst: &mut [u8]) -> bool {
        if let Some(&slot) = self.map.get(&key) {
            self.ref_bits[slot] = 1;
            let base = slot * self.row_bytes;
            dst.copy_from_slice(&self.data[base..base + self.row_bytes]);
            true
        } else {
            false
        }
    }

    #[inline]
    fn insert(&mut self, key: u64, src: &[u8]) {
        if let Some(&slot) = self.map.get(&key) {
            self.ref_bits[slot] = 1;
            let base = slot * self.row_bytes;
            self.data[base..base + self.row_bytes].copy_from_slice(src);
            return;
        }
        if self.keys.len() < self.max_entries {
            let slot = self.keys.len();
            self.keys.push(key);
            self.ref_bits.push(1);
            self.data.extend_from_slice(src);
            self.map.insert(key, slot);
            return;
        }
        // Bounded CLOCK eviction (O(1) amortized, strictly preserves `keys.len() <= max_entries`)
        loop {
            let slot = self.hand;
            self.hand = (self.hand + 1) % self.max_entries;
            if self.ref_bits[slot] == 0 {
                let old_key = self.keys[slot];
                self.map.remove(&old_key);
                self.keys[slot] = key;
                self.ref_bits[slot] = 1;
                let base = slot * self.row_bytes;
                self.data[base..base + self.row_bytes].copy_from_slice(src);
                self.map.insert(key, slot);
                return;
            }
            self.ref_bits[slot] = 0;
        }
    }

    #[inline]
    fn used_data_bytes(&self) -> usize {
        self.data.len()
    }
}

/// Bounded NVMe SSD `O_DIRECT` + 16-stripe CLOCK hot-row cache store for Engram (PLE) tables.
struct SsdIoContext {
    files: Vec<OpenShardFile>,
    shard_to_file: Vec<usize>,
    shards: Vec<EngramShardSpec>,
    row_bytes: usize,
}

impl SsdIoContext {
    /// Reads one `(shard_idx, row_idx)` into `dst` using reusable `aligned_buf` when `O_DIRECT`
    /// is active. Returns the actual number of I/O bytes read from disk.
    fn read_row_into(
        &self,
        shard_idx: usize,
        row_idx: usize,
        dst: &mut [u8],
        aligned_buf: Option<&mut AlignedBuf4K>,
    ) -> Result<usize, String> {
        let sp = self
            .shards
            .get(shard_idx)
            .ok_or_else(|| format!("Engram SSD shard_idx {shard_idx} out of bounds"))?;
        let rel_off = (row_idx as u64)
            .checked_mul(self.row_bytes as u64)
            .ok_or("Engram SSD row offset overflow")?;
        if rel_off
            .checked_add(self.row_bytes as u64)
            .is_none_or(|end| end > sp.tensor_byte_len)
        {
            return Err(format!(
                "Engram SSD row {row_idx} out of bounds for shard {shard_idx}"
            ));
        }
        let abs_off = sp.tensor_file_offset + rel_off;
        let f = &self.files[self.shard_to_file[shard_idx]];

        if f.odirect {
            let (aligned_off, aligned_len, delta) = align_4k_range(abs_off, self.row_bytes);
            let mut owned_fallback: Option<AlignedBuf4K>;
            let buf_slice: &mut [u8] = match aligned_buf {
                Some(b) if b.layout.size() >= aligned_len => &mut b.as_mut_slice()[..aligned_len],
                _ => {
                    owned_fallback = Some(
                        AlignedBuf4K::new(aligned_len).map_err(|e| format!("AlignedBuf4K: {e}"))?,
                    );
                    &mut owned_fallback.as_mut().unwrap().as_mut_slice()[..aligned_len]
                }
            };
            let n = f.file.read_at(buf_slice, aligned_off).map_err(|e| {
                format!("O_DIRECT pread(off={aligned_off}, len={aligned_len}): {e}")
            })?;
            if n < delta + self.row_bytes {
                return Err(format!(
                    "short O_DIRECT pread: got {n}, need {}",
                    delta + self.row_bytes
                ));
            }
            dst.copy_from_slice(&buf_slice[delta..delta + self.row_bytes]);
            Ok(aligned_len)
        } else {
            f.file
                .read_exact_at(dst, abs_off)
                .map_err(|e| format!("pread(off={abs_off}): {e}"))?;
            #[cfg(target_os = "linux")]
            {
                use std::os::unix::io::AsRawFd;
                const POSIX_FADV_DONTNEED: i32 = 4;
                let (aligned_off, aligned_len, _) = align_4k_range(abs_off, self.row_bytes);
                let end = (aligned_off + aligned_len as u64).min(f.file_len);
                let adv_len = end.saturating_sub(aligned_off) as i64;
                if adv_len > 0 {
                    unsafe {
                        let _ = posix_fadvise(
                            f.file.as_raw_fd(),
                            aligned_off as i64,
                            adv_len,
                            POSIX_FADV_DONTNEED,
                        );
                    }
                }
            }
            Ok(self.row_bytes)
        }
    }
}

struct PoolBatchState {
    generation: u64,
    shutdown: bool,
    jobs_ptr: usize,
    order_ptr: usize,
    out_ptr: usize,
    n_jobs: usize,
    active_workers: usize,
    done_workers: usize,
    first_err: Option<String>,
    io_bytes_total: u64,
}

struct PoolShared {
    io: Arc<SsdIoContext>,
    mu: Mutex<PoolBatchState>,
    cv_start: Condvar,
    cv_done: Condvar,
    next_idx: AtomicUsize,
    abort: AtomicBool,
}

/// Persistent NVMe `O_DIRECT` `pread` worker pool (`#800`): each worker retains one reusable
/// 8 KiB 4 KiB-aligned bounce buffer (`0` per-miss `posix_memalign`/`free` and `0` per-window
/// `thread::spawn`).
struct SsdWorkerPool {
    shared: Arc<PoolShared>,
    threads: Vec<JoinHandle<()>>,
    n_workers: usize,
}

impl SsdWorkerPool {
    fn new(io: Arc<SsdIoContext>, n_workers: usize) -> Result<Self, String> {
        let n_workers = n_workers.clamp(1, 8);
        let shared = Arc::new(PoolShared {
            io,
            mu: Mutex::new(PoolBatchState {
                generation: 0,
                shutdown: false,
                jobs_ptr: 0,
                order_ptr: 0,
                out_ptr: 0,
                n_jobs: 0,
                active_workers: 0,
                done_workers: 0,
                first_err: None,
                io_bytes_total: 0,
            }),
            cv_start: Condvar::new(),
            cv_done: Condvar::new(),
            next_idx: AtomicUsize::new(0),
            abort: AtomicBool::new(false),
        });

        let mut threads = Vec::with_capacity(n_workers);
        for wid in 0..n_workers {
            let sh = Arc::clone(&shared);
            let h = thread::Builder::new()
                .name(format!("engram-ssd-io-{wid}"))
                .spawn(move || {
                    let mut aligned_buf = AlignedBuf4K::new(O_DIRECT_ALIGN * 2).ok();
                    let row_bytes = sh.io.row_bytes;
                    let mut seen_gen = 0u64;
                    loop {
                        let (jobs_ptr, order_ptr, out_ptr, n_jobs) = {
                            let mut st = sh.mu.lock().unwrap();
                            while !st.shutdown && st.generation == seen_gen {
                                st = sh.cv_start.wait(st).unwrap();
                            }
                            if st.shutdown {
                                break;
                            }
                            seen_gen = st.generation;
                            if wid >= st.active_workers {
                                continue;
                            }
                            (st.jobs_ptr, st.order_ptr, st.out_ptr, st.n_jobs)
                        };

                        let mut local_bytes = 0u64;
                        let mut local_err: Option<String> = None;
                        // SAFETY: Caller keeps `jobs`, `order`, and `out` pinned until
                        // `done_workers == active_workers`. Each worker fetches a unique `k`,
                        // `order` is a permutation of `0..n_jobs`, so `miss_idx` slices in `out`
                        // are strictly pairwise disjoint (`engram_verify_window_parallel_bounds_800`).
                        let jobs = unsafe {
                            std::slice::from_raw_parts(jobs_ptr as *const (usize, usize), n_jobs)
                        };
                        let order = unsafe {
                            std::slice::from_raw_parts(order_ptr as *const usize, n_jobs)
                        };
                        loop {
                            if sh.abort.load(Ordering::Relaxed) {
                                break;
                            }
                            let k = sh.next_idx.fetch_add(1, Ordering::Relaxed);
                            if k >= n_jobs {
                                break;
                            }
                            let miss_idx = order[k];
                            let (shard_idx, row_idx) = jobs[miss_idx];
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (out_ptr as *mut u8).add(miss_idx * row_bytes),
                                    row_bytes,
                                )
                            };
                            match sh
                                .io
                                .read_row_into(shard_idx, row_idx, dst, aligned_buf.as_mut())
                            {
                                Ok(nb) => local_bytes += nb as u64,
                                Err(e) => {
                                    sh.abort.store(true, Ordering::Relaxed);
                                    local_err = Some(e);
                                    break;
                                }
                            }
                        }

                        let mut st = sh.mu.lock().unwrap();
                        st.io_bytes_total += local_bytes;
                        if let Some(e) = local_err {
                            if st.first_err.is_none() {
                                st.first_err = Some(e);
                            }
                        }
                        st.done_workers += 1;
                        if st.done_workers == st.active_workers {
                            sh.cv_done.notify_one();
                        }
                    }
                })
                .map_err(|e| format!("spawn engram-ssd worker {wid}: {e}"))?;
            threads.push(h);
        }

        Ok(Self {
            shared,
            threads,
            n_workers,
        })
    }

    fn execute(
        &self,
        jobs: &[(usize, usize)],
        order: &[usize],
        out: &mut [u8],
    ) -> Result<u64, String> {
        let n_jobs = jobs.len();
        if n_jobs == 0 {
            return Ok(0);
        }
        debug_assert_eq!(order.len(), n_jobs);
        debug_assert_eq!(out.len(), n_jobs * self.shared.io.row_bytes);

        let active = self.n_workers.min(n_jobs);
        self.shared.next_idx.store(0, Ordering::Relaxed);
        self.shared.abort.store(false, Ordering::Relaxed);

        let mut st = self.shared.mu.lock().unwrap();
        st.generation = st.generation.wrapping_add(1);
        st.jobs_ptr = jobs.as_ptr() as usize;
        st.order_ptr = order.as_ptr() as usize;
        st.out_ptr = out.as_mut_ptr() as usize;
        st.n_jobs = n_jobs;
        st.active_workers = active;
        st.done_workers = 0;
        st.first_err = None;
        st.io_bytes_total = 0;
        self.shared.cv_start.notify_all();

        // Always drain all active workers before returning Ok or Err (fail-closed barrier).
        while st.done_workers < st.active_workers {
            st = self.shared.cv_done.wait(st).unwrap();
        }
        st.jobs_ptr = 0;
        st.order_ptr = 0;
        st.out_ptr = 0;
        st.n_jobs = 0;
        let bytes = st.io_bytes_total;
        if let Some(err) = st.first_err.take() {
            return Err(err);
        }
        Ok(bytes)
    }
}

impl Drop for SsdWorkerPool {
    fn drop(&mut self) {
        {
            let mut st = self.shared.mu.lock().unwrap();
            st.shutdown = true;
            self.shared.cv_start.notify_all();
        }
        for h in self.threads.drain(..) {
            let _ = h.join();
        }
    }
}

/// Reusable host scratch for window-parallel verify gather (`<= ~1.2 MiB` bounded, zero growth).
struct VerifyGatherScratch {
    raw_buf: Vec<u8>,
    unique_misses: Vec<(usize, usize)>,
    io_order: Vec<usize>,
    miss_head: Vec<u16>,
    dest_next: Vec<u16>,
    miss_map: HashMap<u64, u16>,
    sync_buf: Option<AlignedBuf4K>,
}

// SAFETY: `sync_buf` is exclusively owned inside `Mutex<VerifyGatherScratch>` and never aliased.
unsafe impl Send for VerifyGatherScratch {}

impl VerifyGatherScratch {
    fn new() -> Self {
        Self {
            raw_buf: Vec::new(),
            unique_misses: Vec::new(),
            io_order: Vec::new(),
            miss_head: Vec::new(),
            dest_next: Vec::new(),
            miss_map: HashMap::new(),
            sync_buf: AlignedBuf4K::new(O_DIRECT_ALIGN * 2).ok(),
        }
    }
}

pub struct EngramSsdStore {
    io: Arc<SsdIoContext>,
    stripes: Vec<Mutex<CacheStripe>>,
    cache_budget_bytes: usize,
    pool: Mutex<Option<SsdWorkerPool>>,
    verify_scratch: Mutex<VerifyGatherScratch>,
    verify_mode: Mutex<(SsdVerifyGatherMode, usize, usize)>,
    verify_telemetry: Mutex<Option<Vec<VerifyGatherWindowStats>>>,
    pub hits: AtomicU64,
    pub misses: AtomicU64,
}

impl EngramSsdStore {
    pub fn open(shards: Vec<EngramShardSpec>, cache_mib: usize) -> Result<Self, String> {
        if shards.is_empty() {
            return Err("EngramSsdStore requires at least one shard".to_string());
        }
        let row_bytes = shards[0].row_bytes;
        if row_bytes == 0 {
            return Err("EngramSsdStore row_bytes must be > 0".to_string());
        }
        let mut path_to_file: HashMap<PathBuf, usize> = HashMap::new();
        let mut files: Vec<OpenShardFile> = Vec::new();
        let mut shard_to_file = Vec::with_capacity(shards.len());
        for s in &shards {
            if s.row_bytes != row_bytes {
                return Err(format!(
                    "EngramSsdStore mixed row_bytes: {} vs {row_bytes}",
                    s.row_bytes
                ));
            }
            let fidx = if let Some(&existing) = path_to_file.get(&s.path) {
                existing
            } else {
                let opened = open_shard_direct_or_fallback(&s.path)
                    .map_err(|e| format!("open Engram SSD shard {}: {e}", s.path.display()))?;
                let idx = files.len();
                files.push(opened);
                path_to_file.insert(s.path.clone(), idx);
                idx
            };
            shard_to_file.push(fidx);
        }

        const NUM_STRIPES: usize = 16;
        let cache_budget_bytes = cache_mib.max(1) * 1024 * 1024;
        let total_entries = (cache_budget_bytes / row_bytes).max(NUM_STRIPES);
        let per_stripe = (total_entries / NUM_STRIPES).max(1);
        let stripes = (0..NUM_STRIPES)
            .map(|_| Mutex::new(CacheStripe::new(per_stripe, row_bytes)))
            .collect();

        let io = Arc::new(SsdIoContext {
            files,
            shard_to_file,
            shards,
            row_bytes,
        });

        Ok(Self {
            io,
            stripes,
            cache_budget_bytes,
            pool: Mutex::new(None),
            verify_scratch: Mutex::new(VerifyGatherScratch::new()),
            verify_mode: Mutex::new((
                SsdVerifyGatherMode::WindowParallel,
                DEFAULT_VERIFY_PARALLEL_WORKERS,
                DEFAULT_VERIFY_PARALLEL_THRESHOLD,
            )),
            verify_telemetry: Mutex::new(None),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        })
    }

    #[inline]
    pub fn any_odirect_active(&self) -> bool {
        self.io.files.iter().any(|f| f.odirect)
    }

    #[inline]
    pub fn row_bytes(&self) -> usize {
        self.io.row_bytes
    }

    #[inline]
    pub fn cache_budget_bytes(&self) -> usize {
        self.cache_budget_bytes
    }

    #[inline]
    pub fn is_fp8(&self, shard_idx: usize) -> bool {
        self.io.shards[shard_idx].is_fp8
    }

    /// Configures verify gather mode, persistent worker count (`1..=8`), and parallel threshold
    /// (for `#800` A/B/C evaluation and tuning).
    pub fn set_verify_gather_config(
        &self,
        mode: SsdVerifyGatherMode,
        workers: usize,
        threshold: usize,
    ) {
        let w = workers.clamp(1, 8);
        let mut cfg = self.verify_mode.lock().unwrap();
        let workers_changed = cfg.1 != w;
        *cfg = (mode, w, threshold.max(1));
        drop(cfg);
        if workers_changed {
            // Recreate worker pool lazily with the requested worker count.
            *self.pool.lock().unwrap() = None;
        }
    }

    /// Resets the CLOCK hot-row cache and hit/miss counters (used to match initial cache state
    /// across interleaved ABBA trials).
    pub fn clear_cache(&self) {
        for s in &self.stripes {
            let mut st = s.lock().unwrap();
            st.map.clear();
            st.keys.clear();
            st.data.clear();
            st.ref_bits.clear();
            st.hand = 0;
        }
        self.hits.store(0, Ordering::Relaxed);
        self.misses.store(0, Ordering::Relaxed);
    }

    /// Enables or disables per-window verify gather telemetry recording (`None` = 0 overhead).
    pub fn set_verify_telemetry(&self, enabled: bool) {
        let mut t = self.verify_telemetry.lock().unwrap();
        *t = if enabled { Some(Vec::new()) } else { None };
    }

    /// Drains all recorded per-window verify gather telemetry snapshots.
    pub fn take_verify_telemetry(&self) -> Vec<VerifyGatherWindowStats> {
        let mut t = self.verify_telemetry.lock().unwrap();
        match t.as_mut() {
            Some(v) => std::mem::take(v),
            None => Vec::new(),
        }
    }

    #[inline]
    fn record_verify_stats(&self, st: VerifyGatherWindowStats) -> VerifyGatherWindowStats {
        let mut guard = self.verify_telemetry.lock().unwrap();
        if let Some(v) = guard.as_mut() {
            v.push(st);
        }
        st
    }

    pub fn resident_cache_bytes(&self) -> usize {
        self.stripes
            .iter()
            .map(|m| m.lock().unwrap().used_data_bytes())
            .sum()
    }

    pub fn hit_rate(&self) -> f64 {
        let h = self.hits.load(Ordering::Relaxed);
        let m = self.misses.load(Ordering::Relaxed);
        let tot = h + m;
        if tot == 0 {
            0.0
        } else {
            (h as f64) / (tot as f64)
        }
    }

    #[inline]
    fn cache_key(shard_idx: usize, row_idx: usize) -> u64 {
        ((shard_idx as u64) << 40) | (row_idx as u64)
    }

    #[inline]
    fn stripe_idx(key: u64) -> usize {
        (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 60) as usize & 15
    }

    fn read_row_from_disk(
        &self,
        shard_idx: usize,
        row_idx: usize,
        dst: &mut [u8],
    ) -> Result<(), String> {
        self.io.read_row_into(shard_idx, row_idx, dst, None)?;
        Ok(())
    }

    /// Reads exact `row_bytes` for `(shard_idx, row_idx)` into `dst` (hot cache hit -> `<1 us`,
    /// miss -> `O_DIRECT` 4 KiB-aligned `pread` + cache insert). `0-ULP` identical to `mmap`.
    pub fn read_row_bytes(
        &self,
        shard_idx: usize,
        row_idx: usize,
        dst: &mut [u8],
    ) -> Result<(), String> {
        debug_assert_eq!(dst.len(), self.io.row_bytes);
        let key = Self::cache_key(shard_idx, row_idx);
        let sidx = Self::stripe_idx(key);
        if self.stripes[sidx].lock().unwrap().get_into(key, dst) {
            self.hits.fetch_add(1, Ordering::Relaxed);
            return Ok(());
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        self.read_row_from_disk(shard_idx, row_idx, dst)?;
        self.stripes[sidx].lock().unwrap().insert(key, dst);
        Ok(())
    }

    #[inline]
    fn decode_raw_to_f32(
        &self,
        shard_idx: usize,
        raw: &[u8],
        fp8_lut: &[f32; 256],
        dst: &mut [f32],
    ) {
        if self.io.shards[shard_idx].is_fp8 {
            for j in 0..128 {
                dst[j] = fp8_lut[raw[j] as usize];
            }
        } else {
            for j in 0..128 {
                let u = u16::from_le_bytes([raw[j * 2], raw[j * 2 + 1]]);
                dst[j] = f32::from_bits((u as u32) << 16);
            }
        }
    }

    /// Window-parallel Engram SSD gather for `verify_batch_slots` (`#800`, `reqs.len() <= 4096`).
    ///
    /// - Resolves cache hits immediately into `ple_host[ref_id * 128 .. (ref_id + 1) * 128]`.
    /// - Deduplicates misses by `(shard_idx, row_idx)` while tracking all destination `ref_id`s.
    /// - Issues `O_DIRECT` `pread`s without holding any stripe lock (synchronous reusable buffer
    ///   below `threshold`, persistent worker pool at/above `threshold`, offset-sorted for NVMe).
    /// - Fail-closed: if ANY read fails, drains all workers and returns `Err` BEFORE mutating
    ///   CLOCK or scattering missed rows.
    /// - On full success, updates CLOCK in original discovery order and decodes each unique miss
    ///   row once via `fp8_lut`/BF16 shift into every destination (`0-ULP` identical to serial).
    pub fn gather_verify_window_f32(
        &self,
        reqs: &[(usize, usize)],
        fp8_lut: &[f32; 256],
        ple_host: &mut [f32],
    ) -> Result<VerifyGatherWindowStats, String> {
        let n_refs = reqs.len();
        if n_refs > MAX_VERIFY_WINDOW_REFS {
            return Err(format!(
                "gather_verify_window_f32: n_refs={n_refs} > MAX_VERIFY_WINDOW_REFS ({MAX_VERIFY_WINDOW_REFS})"
            ));
        }
        if ple_host.len() < n_refs * 128 {
            return Err(format!(
                "gather_verify_window_f32: ple_host len {} < {}",
                ple_host.len(),
                n_refs * 128
            ));
        }

        let t0 = std::time::Instant::now();
        let (mode, workers, threshold) = *self.verify_mode.lock().unwrap();
        let rb = self.io.row_bytes;

        match mode {
            SsdVerifyGatherMode::Serial => {
                let mut raw = [0u8; 256];
                let mut hits = 0usize;
                let mut misses = 0usize;
                let mut io_bytes = 0u64;
                for (ref_id, &(shard_idx, row_idx)) in reqs.iter().enumerate() {
                    let key = Self::cache_key(shard_idx, row_idx);
                    let sidx = Self::stripe_idx(key);
                    if self.stripes[sidx]
                        .lock()
                        .unwrap()
                        .get_into(key, &mut raw[..rb])
                    {
                        self.hits.fetch_add(1, Ordering::Relaxed);
                        hits += 1;
                    } else {
                        self.misses.fetch_add(1, Ordering::Relaxed);
                        misses += 1;
                        let nb = self
                            .io
                            .read_row_into(shard_idx, row_idx, &mut raw[..rb], None)?;
                        io_bytes += nb as u64;
                        self.stripes[sidx].lock().unwrap().insert(key, &raw[..rb]);
                    }
                    self.decode_raw_to_f32(
                        shard_idx,
                        &raw[..rb],
                        fp8_lut,
                        &mut ple_host[ref_id * 128..(ref_id + 1) * 128],
                    );
                }
                return Ok(self.record_verify_stats(VerifyGatherWindowStats {
                    logical_refs: n_refs,
                    hits,
                    unique_misses: misses,
                    io_ops: misses,
                    io_bytes,
                    gather_ns: t0.elapsed().as_nanos() as u64,
                }));
            }
            SsdVerifyGatherMode::PrewarmParallel => {
                let before_misses = self.misses.load(Ordering::Relaxed);
                self.prewarm_batch_parallel(reqs, workers)?;
                let prewarm_misses = (self.misses.load(Ordering::Relaxed) - before_misses) as usize;
                let mut raw = [0u8; 256];
                let mut late_misses = 0usize;
                for (ref_id, &(shard_idx, row_idx)) in reqs.iter().enumerate() {
                    let key = Self::cache_key(shard_idx, row_idx);
                    let sidx = Self::stripe_idx(key);
                    if self.stripes[sidx]
                        .lock()
                        .unwrap()
                        .get_into(key, &mut raw[..rb])
                    {
                        self.hits.fetch_add(1, Ordering::Relaxed);
                    } else {
                        self.misses.fetch_add(1, Ordering::Relaxed);
                        late_misses += 1;
                        self.io
                            .read_row_into(shard_idx, row_idx, &mut raw[..rb], None)?;
                        self.stripes[sidx].lock().unwrap().insert(key, &raw[..rb]);
                    }
                    self.decode_raw_to_f32(
                        shard_idx,
                        &raw[..rb],
                        fp8_lut,
                        &mut ple_host[ref_id * 128..(ref_id + 1) * 128],
                    );
                }
                let total_io = prewarm_misses + late_misses;
                return Ok(self.record_verify_stats(VerifyGatherWindowStats {
                    logical_refs: n_refs,
                    hits: n_refs.saturating_sub(total_io),
                    unique_misses: total_io,
                    io_ops: total_io,
                    io_bytes: (total_io as u64) * (O_DIRECT_ALIGN as u64),
                    gather_ns: t0.elapsed().as_nanos() as u64,
                }));
            }
            SsdVerifyGatherMode::WindowParallel => {}
        }

        // Arm C: Single-pass window-parallel gather with reusable scratch & persistent worker pool.
        let mut sc = self.verify_scratch.lock().unwrap();
        sc.unique_misses.clear();
        sc.miss_head.clear();
        sc.miss_map.clear();
        sc.dest_next.resize(n_refs, u16::MAX);

        let mut raw_hit = [0u8; 256];
        let mut immediate_hits = 0usize;
        let mut dup_miss_refs = 0usize;

        for (ref_id, &(shard_idx, row_idx)) in reqs.iter().enumerate() {
            if shard_idx >= self.io.shards.len() {
                return Err(format!("Engram SSD shard_idx {shard_idx} out of bounds"));
            }
            let key = Self::cache_key(shard_idx, row_idx);
            if let Some(&m_idx) = sc.miss_map.get(&key) {
                let mi = m_idx as usize;
                sc.dest_next[ref_id] = sc.miss_head[mi];
                sc.miss_head[mi] = ref_id as u16;
                dup_miss_refs += 1;
                continue;
            }
            let sidx = Self::stripe_idx(key);
            if self.stripes[sidx]
                .lock()
                .unwrap()
                .get_into(key, &mut raw_hit[..rb])
            {
                immediate_hits += 1;
                self.decode_raw_to_f32(
                    shard_idx,
                    &raw_hit[..rb],
                    fp8_lut,
                    &mut ple_host[ref_id * 128..(ref_id + 1) * 128],
                );
            } else {
                let mi = sc.unique_misses.len() as u16;
                sc.unique_misses.push((shard_idx, row_idx));
                sc.miss_head.push(ref_id as u16);
                sc.dest_next[ref_id] = u16::MAX;
                sc.miss_map.insert(key, mi);
            }
        }

        let n_misses = sc.unique_misses.len();
        if n_misses == 0 {
            self.hits
                .fetch_add(immediate_hits as u64, Ordering::Relaxed);
            return Ok(self.record_verify_stats(VerifyGatherWindowStats {
                logical_refs: n_refs,
                hits: immediate_hits,
                unique_misses: 0,
                io_ops: 0,
                io_bytes: 0,
                gather_ns: t0.elapsed().as_nanos() as u64,
            }));
        }

        let need_raw = n_misses * rb;
        if sc.raw_buf.len() < need_raw {
            sc.raw_buf.resize(need_raw, 0);
        }

        // Split mutable borrows cleanly so no stripe lock is held during NVMe I/O.
        let VerifyGatherScratch {
            raw_buf,
            unique_misses,
            io_order,
            miss_head,
            dest_next,
            sync_buf,
            ..
        } = &mut *sc;

        let io_bytes: u64 = if n_misses < threshold || workers <= 1 {
            let mut tot = 0u64;
            for (mi, &(shard_idx, row_idx)) in unique_misses.iter().enumerate() {
                let dst = &mut raw_buf[mi * rb..(mi + 1) * rb];
                tot += self
                    .io
                    .read_row_into(shard_idx, row_idx, dst, sync_buf.as_mut())?
                    as u64;
            }
            tot
        } else {
            io_order.clear();
            io_order.extend(0..n_misses);
            let io_ref = &self.io;
            io_order.sort_unstable_by_key(|&mi| {
                let (s, r) = unique_misses[mi];
                let fidx = io_ref.shard_to_file[s];
                let off = io_ref.shards[s].tensor_file_offset + (r as u64) * (rb as u64);
                (fidx, off)
            });

            let mut pool_guard = self.pool.lock().unwrap();
            if pool_guard.is_none() {
                *pool_guard = Some(SsdWorkerPool::new(Arc::clone(&self.io), workers)?);
            }
            pool_guard.as_ref().unwrap().execute(
                unique_misses,
                io_order,
                &mut raw_buf[..need_raw],
            )?
        };

        // All disk reads succeeded: commit to CLOCK in exact original discovery order and scatter.
        self.hits
            .fetch_add((immediate_hits + dup_miss_refs) as u64, Ordering::Relaxed);
        self.misses.fetch_add(n_misses as u64, Ordering::Relaxed);

        let mut decoded = [0.0f32; 128];
        for (mi, &(shard_idx, row_idx)) in unique_misses.iter().enumerate() {
            let raw_slice = &raw_buf[mi * rb..(mi + 1) * rb];
            let key = Self::cache_key(shard_idx, row_idx);
            let sidx = Self::stripe_idx(key);
            self.stripes[sidx].lock().unwrap().insert(key, raw_slice);

            self.decode_raw_to_f32(shard_idx, raw_slice, fp8_lut, &mut decoded);
            let mut cur = miss_head[mi];
            while cur != u16::MAX {
                let ref_id = cur as usize;
                ple_host[ref_id * 128..(ref_id + 1) * 128].copy_from_slice(&decoded);
                cur = dest_next[ref_id];
            }
        }

        Ok(self.record_verify_stats(VerifyGatherWindowStats {
            logical_refs: n_refs,
            hits: immediate_hits + dup_miss_refs,
            unique_misses: n_misses,
            io_ops: n_misses,
            io_bytes,
            gather_ns: t0.elapsed().as_nanos() as u64,
        }))
    }

    /// Deduplicates, sorts by `(file_id, file_offset)`, and pre-warms a batch of `(shard_idx, row_idx)`
    /// requests in parallel using `O_DIRECT` `pread` so NVMe queue depth is saturated during Prefill!
    pub fn prewarm_batch_parallel(
        &self,
        reqs: &[(usize, usize)],
        n_threads: usize,
    ) -> Result<(), String> {
        if reqs.is_empty() {
            return Ok(());
        }
        // Filter to cache misses, deduplicate, and sort by (file_idx, file_offset) for sequential NVMe I/O
        let mut misses: Vec<(usize, u64, usize, usize)> = Vec::new();
        for &(shard_idx, row_idx) in reqs {
            let key = Self::cache_key(shard_idx, row_idx);
            let sidx = Self::stripe_idx(key);
            if !self.stripes[sidx].lock().unwrap().map.contains_key(&key) {
                let fidx = self.io.shard_to_file[shard_idx];
                let abs_off = self.io.shards[shard_idx].tensor_file_offset
                    + (row_idx as u64) * (self.io.row_bytes as u64);
                misses.push((fidx, abs_off, shard_idx, row_idx));
            }
        }
        if misses.is_empty() {
            return Ok(());
        }
        misses.sort_unstable_by_key(|&(fidx, off, _, _)| (fidx, off));
        misses.dedup_by_key(|x| (x.2, x.3));

        let workers = n_threads.clamp(1, 16).min(misses.len());
        let chunk_sz = misses.len().div_ceil(workers);
        let first_err: Mutex<Option<String>> = Mutex::new(None);
        let err_ref = &first_err;
        std::thread::scope(|s| {
            for chunk in misses.chunks(chunk_sz) {
                s.spawn(move || {
                    let mut tmp = vec![0u8; self.io.row_bytes];
                    let mut abuf = AlignedBuf4K::new(O_DIRECT_ALIGN * 2).ok();
                    for &(_, _, shard_idx, row_idx) in chunk {
                        if err_ref.lock().unwrap().is_some() {
                            return;
                        }
                        match self
                            .io
                            .read_row_into(shard_idx, row_idx, &mut tmp, abuf.as_mut())
                        {
                            Ok(_) => {
                                let key = Self::cache_key(shard_idx, row_idx);
                                let sidx = Self::stripe_idx(key);
                                self.stripes[sidx].lock().unwrap().insert(key, &tmp);
                                self.misses.fetch_add(1, Ordering::Relaxed);
                            }
                            Err(e) => {
                                *err_ref.lock().unwrap() = Some(e);
                                return;
                            }
                        }
                    }
                });
            }
        });
        if let Some(e) = first_err.into_inner().unwrap() {
            return Err(e);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn align_4k_range_contains_arbitrary_unaligned_row_and_is_4k_multiple() {
        for off in [0u64, 1, 127, 128, 4095, 4096, 4097, 8190, 123_456] {
            for len in [128usize, 256, 512, 4096] {
                let (a_off, a_len, delta) = align_4k_range(off, len);
                assert_eq!(a_off % 4096, 0);
                assert_eq!(a_len % 4096, 0);
                assert!(a_off <= off);
                assert_eq!(a_off + delta as u64, off);
                assert!(off + len as u64 <= a_off + a_len as u64);
            }
        }
    }

    #[test]
    fn engram_ssd_mock_file_0ulp_exact_and_bounded_cache_conservation() {
        let tmp_dir =
            std::env::temp_dir().join(format!("leansonic_engram_ssd_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&tmp_dir);
        let fpath = tmp_dir.join("mock_engram_shard.bin");

        // 4 KiB-padded mock shard with an intentionally unaligned tensor header offset (73 bytes)
        let header_off = 73u64;
        let row_bytes = 128usize;
        let n_rows = 2048usize; // 256 KiB table
        let total_len = ((header_off as usize + n_rows * row_bytes).div_ceil(4096)) * 4096;
        let mut raw = vec![0u8; total_len];
        for r in 0..n_rows {
            let base = header_off as usize + r * row_bytes;
            for j in 0..row_bytes {
                raw[base + j] = ((r * 31 + j * 17 + 5) & 0xFF) as u8;
            }
        }
        {
            let mut f = File::create(&fpath).unwrap();
            f.write_all(&raw).unwrap();
            f.sync_all().unwrap();
        }

        let spec = EngramShardSpec {
            path: fpath.clone(),
            tensor_file_offset: header_off,
            tensor_byte_len: (n_rows * row_bytes) as u64,
            row_bytes,
            is_fp8: true,
        };
        // 1 MiB budget (minimum); test parallel prewarm + hit/miss 0-ULP parity
        let store = EngramSsdStore::open(vec![spec], 1).unwrap();
        let reqs: Vec<(usize, usize)> = (0..n_rows).step_by(3).map(|r| (0, r)).collect();
        store.prewarm_batch_parallel(&reqs, 4).unwrap();

        let mut buf = vec![0u8; row_bytes];
        for r in 0..n_rows {
            store.read_row_bytes(0, r, &mut buf).unwrap();
            let base = header_off as usize + r * row_bytes;
            assert_eq!(
                &buf[..],
                &raw[base..base + row_bytes],
                "0-ULP mismatch at row {r}"
            );
        }
        assert!(store.hits.load(Ordering::Relaxed) > 0);
        assert!(
            store.resident_cache_bytes() <= store.cache_budget_bytes(),
            "resident cache {} exceeded budget {}",
            store.resident_cache_bytes(),
            store.cache_budget_bytes()
        );

        let _ = std::fs::remove_file(&fpath);
        let _ = std::fs::remove_dir(&tmp_dir);
    }

    #[test]
    fn verify_window_parallel_gather_0ulp_dups_cross4k_evict_and_fail_closed_800() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "leansonic_engram_ssd_800_test_{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&tmp_dir);
        let fpath_fp8 = tmp_dir.join("mock_engram_fp8.bin");
        let fpath_bf16 = tmp_dir.join("mock_engram_bf16.bin");

        // Header offset 4032 guarantees rows straddle 4 KiB O_DIRECT sector boundaries!
        let header_off = 4032u64;
        let n_rows = 2048usize;
        let mut lut = [0.0f32; 256];
        for (i, slot) in lut.iter_mut().enumerate() {
            *slot = ((i as f32) - 128.0) * 0.03125;
        }

        // 1. FP8 shard (128 B/row) & BF16 shard (256 B/row)
        let write_mock = |path: &PathBuf, row_bytes: usize, seed: usize| {
            let total_len = ((header_off as usize + n_rows * row_bytes).div_ceil(4096)) * 4096;
            let mut raw = vec![0u8; total_len];
            for r in 0..n_rows {
                let base = header_off as usize + r * row_bytes;
                for j in 0..row_bytes {
                    raw[base + j] = ((r * 37 + j * 13 + seed) & 0xFF) as u8;
                }
            }
            let mut f = File::create(path).unwrap();
            f.write_all(&raw).unwrap();
            f.sync_all().unwrap();
        };
        write_mock(&fpath_fp8, 128, 7);
        write_mock(&fpath_bf16, 256, 19);

        for (fpath, row_bytes, is_fp8) in [(&fpath_fp8, 128usize, true), (&fpath_bf16, 256, false)]
        {
            let spec = EngramShardSpec {
                path: fpath.clone(),
                tensor_file_offset: header_off,
                tensor_byte_len: (n_rows * row_bytes) as u64,
                row_bytes,
                is_fp8,
            };
            let store = EngramSsdStore::open(vec![spec], 1).unwrap();

            // Window with heavy duplicates, cross-4K rows (row 0 straddles 4096!), and > threshold misses
            let mut reqs: Vec<(usize, usize)> = Vec::with_capacity(1024);
            for i in 0..1024usize {
                let r = match i % 5 {
                    0 => 0,             // straddles 4 KiB sector boundary
                    1 => (i * 7) % 512, // repeated misses
                    2 => 31,            // cross-4K boundary for 128B & 256B
                    _ => (i * 19 + 3) % n_rows,
                };
                reqs.push((0, r));
            }

            let mut out_a = vec![f32::NAN; reqs.len() * 128];
            let mut out_b = vec![f32::NAN; reqs.len() * 128];
            let mut out_c = vec![f32::NAN; reqs.len() * 128];

            // Arm A: Serial
            store.clear_cache();
            store.set_verify_gather_config(SsdVerifyGatherMode::Serial, 4, 8);
            let st_a = store
                .gather_verify_window_f32(&reqs, &lut, &mut out_a)
                .unwrap();

            // Arm B: PrewarmParallel
            store.clear_cache();
            store.set_verify_gather_config(SsdVerifyGatherMode::PrewarmParallel, 4, 8);
            let _ = store
                .gather_verify_window_f32(&reqs, &lut, &mut out_b)
                .unwrap();

            // Arm C: WindowParallel (cold all-miss + duplicates)
            store.clear_cache();
            store.set_verify_gather_config(SsdVerifyGatherMode::WindowParallel, 4, 8);
            let st_c = store
                .gather_verify_window_f32(&reqs, &lut, &mut out_c)
                .unwrap();

            assert_eq!(st_a.unique_misses, st_c.unique_misses);
            assert_eq!(
                out_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                out_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "Arm B 0-ULP mismatch"
            );
            assert_eq!(
                out_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                out_c.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "Arm C cold 0-ULP mismatch"
            );

            // Second call on identical reqs: 100% warm hit fast path!
            let mut out_hit = vec![f32::NAN; reqs.len() * 128];
            let st_hit = store
                .gather_verify_window_f32(&reqs, &lut, &mut out_hit)
                .unwrap();
            assert_eq!(st_hit.unique_misses, 0);
            assert_eq!(st_hit.io_ops, 0);
            assert_eq!(st_hit.hits, reqs.len());
            assert_eq!(
                out_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                out_hit.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "Arm C warm-hit 0-ULP mismatch"
            );

            // Fail-closed test: inject one out-of-bounds row in a cold parallel batch -> MUST fail
            // cleanly after draining workers, with 0 cache inserts and untouched sentinel miss slots!
            store.clear_cache();
            let mut bad_reqs: Vec<(usize, usize)> = (0..32).map(|r| (0, r)).collect();
            bad_reqs[17] = (0, n_rows + 5); // out of bounds
            let mut out_bad = vec![-999.0f32; bad_reqs.len() * 128];
            let err = store.gather_verify_window_f32(&bad_reqs, &lut, &mut out_bad);
            assert!(err.is_err(), "OOB row must fail closed");
            assert_eq!(
                store.resident_cache_bytes(),
                0,
                "failed parallel batch must NOT mutate CLOCK cache"
            );
            assert!(
                out_bad
                    .iter()
                    .all(|&v| v.to_bits() == (-999.0f32).to_bits()),
                "failed cold batch must NOT scatter partial miss rows"
            );
        }

        let _ = std::fs::remove_file(&fpath_fp8);
        let _ = std::fs::remove_file(&fpath_bf16);
        let _ = std::fs::remove_dir(&tmp_dir);
    }

    #[test]
    fn engram_ssd_bf16_external_source_validation_and_sector_alignment_838() {
        let mk = |is_fp8: bool, rb: usize, len: u64| EngramShardSpec {
            path: PathBuf::from("shard.safetensors"),
            tensor_file_offset: 4096,
            tensor_byte_len: len,
            row_bytes: rb,
            is_fp8,
        };
        // Valid 2-shard BF16 (256 B/row) & FP8 (128 B/row)
        let bf16_ok = vec![mk(false, 256, 100 * 256), mk(false, 256, 100 * 256)];
        assert!(validate_engram_shard_specs(&bf16_ok, 2, 100).is_ok());
        let fp8_ok = vec![mk(true, 128, 100 * 128), mk(true, 128, 100 * 128)];
        assert!(validate_engram_shard_specs(&fp8_ok, 2, 100).is_ok());

        // Fail-closed: wrong shard count, mixed dtype, mismatched row_bytes, truncated len
        assert!(validate_engram_shard_specs(&bf16_ok, 3, 100).is_err());
        let mixed = vec![mk(false, 256, 100 * 256), mk(true, 128, 100 * 128)];
        assert!(validate_engram_shard_specs(&mixed, 2, 100).is_err());
        let bad_rb = vec![mk(false, 128, 100 * 128), mk(false, 128, 100 * 128)];
        assert!(validate_engram_shard_specs(&bad_rb, 2, 100).is_err());
        let truncated = vec![mk(false, 256, 99 * 256), mk(false, 256, 100 * 256)];
        assert!(validate_engram_shard_specs(&truncated, 2, 100).is_err());

        // 256-byte-aligned BF16 row offset always lands inside a single 4 KiB O_DIRECT sector
        for row in 0u64..32 {
            let off = 4096 + row * 256;
            let (aoff, alen, delta) = align_4k_range(off, 256);
            assert_eq!(aoff % 4096, 0);
            assert_eq!(alen, 4096);
            assert!(delta + 256 <= 4096);
        }
    }
}
