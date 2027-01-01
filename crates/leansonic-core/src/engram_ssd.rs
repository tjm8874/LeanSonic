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

/// Canonical 4 KiB NVMe / Linux `O_DIRECT` sector alignment (`EngramPrefetch.lean` SSOT).
pub const O_DIRECT_ALIGN: usize = crate::generated_spec::ENGRAM_O_DIRECT_ALIGN_SSOT;

/// Default bounded hot-row cache budget in MiB (`--engram-ssd-cache-mib`, default `256 MiB`, Lean SSOT).
pub const DEFAULT_ENGRAM_SSD_CACHE_MIB: usize =
    crate::generated_spec::ENGRAM_SSD_DEFAULT_CACHE_MIB_SSOT;

/// Default persistent worker count for window-parallel verify gather (`#800`, Lean SSOT).
pub const DEFAULT_VERIFY_PARALLEL_WORKERS: usize =
    crate::generated_spec::ENGRAM_VERIFY_DEFAULT_WORKERS_SSOT;

/// Default minimum unique misses in a verify window before dispatching to the persistent worker
/// pool (`#800`, Lean SSOT); smaller miss counts stay synchronous on a reusable 4 KiB-aligned bounce buffer.
pub const DEFAULT_VERIFY_PARALLEL_THRESHOLD: usize =
    crate::generated_spec::ENGRAM_VERIFY_PARALLEL_THRESHOLD_SSOT;

/// Maximum logical PLE row references in a single `verify_batch_slots` window (`32 * 8 * 16`, Lean SSOT).
pub const MAX_VERIFY_WINDOW_REFS: usize = crate::generated_spec::ENGRAM_VERIFY_MAX_WINDOW_REFS_SSOT;

/// Execution mode for `verify_batch_slots` Engram SSD gather (`#800` / `#834` A/B/C evaluation).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SsdVerifyGatherMode {
    /// Arm A (#800): legacy per-row serial `read_row_bytes`.
    Serial,
    /// Arm B (#800): legacy `prewarm_batch_parallel` followed by per-row `read_row_bytes`.
    PrewarmParallel,
    /// Arm C (#800) / Arm A/B (#834): single-pass window-parallel gather with persistent sync `pread` workers.
    WindowParallel,
    /// Arm C (#834): bounded single-ring Linux `io_uring` async `O_DIRECT` gather (fallback to `WindowParallel`).
    IoUring,
}

/// Maximum persistent sync `pread` workers allowed for `#834` Arm B comparison (default remains `8`, Lean SSOT).
pub const MAX_VERIFY_PARALLEL_WORKERS: usize =
    crate::generated_spec::ENGRAM_VERIFY_MAX_WORKERS_SSOT;

/// Maximum bounded in-flight queue depth for `#834` Linux `io_uring` gather (`64 × 8 KiB = 512 KiB`, Lean SSOT).
pub const MAX_VERIFY_IOURING_QD: usize = crate::generated_spec::ENGRAM_VERIFY_MAX_IOURING_QD_SSOT;

/// Default bounded `io_uring` queue depth on Linux `O_DIRECT` (`#834`, `+10.4%` at `C=32`, `-67%` p95, Lean SSOT).
pub const DEFAULT_VERIFY_IOURING_QD: usize =
    crate::generated_spec::ENGRAM_VERIFY_DEFAULT_IOURING_QD_SSOT;

/// Per-window telemetry snapshot for `#800` / `#834` empirical profiling & ABBA evaluation.
#[derive(Debug, Clone, Copy, Default)]
pub struct VerifyGatherWindowStats {
    pub logical_refs: usize,
    pub hits: usize,
    pub unique_misses: usize,
    pub io_ops: usize,
    pub io_bytes: u64,
    pub gather_ns: u64,
    pub peak_in_flight: usize,
    pub used_iouring: bool,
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

/// Validates an explicit `--engram-ssd-source` / `LEANSONIC_ENGRAM_SSD_SOURCE` string against
/// the Lean 4 `ConfigSchema.optPath` rule (`s.length > 0`, matching `config.rs::validate_domain`,
/// Issue `#850`). Rejects empty strings fail-closed instead of silently falling back to base
/// weights, and preserves non-empty strings verbatim (including whitespace) so schema and runtime
/// handling are identical.
pub fn validate_engram_ssd_source_value(raw: &str) -> Result<PathBuf, String> {
    if raw.is_empty() {
        return Err(
            "invalid empty path for `--engram-ssd-source` / `LEANSONIC_ENGRAM_SSD_SOURCE` (omit the option to use base model shards)"
                .to_string(),
        );
    }
    Ok(PathBuf::from(raw))
}

impl EngramSsdConfig {
    /// Parses `EngramSsdConfig` from explicit optional env values with fail-closed validation on
    /// an explicitly set empty `LEANSONIC_ENGRAM_SSD_SOURCE` (`#850`).
    pub fn from_env_values(
        enabled_env: Option<&str>,
        cache_mib_env: Option<&str>,
        source_env: Option<&str>,
    ) -> Result<Self, String> {
        let enabled = enabled_env.is_some_and(|v| {
            let s = v.trim();
            s == "1" || s.eq_ignore_ascii_case("true") || s.eq_ignore_ascii_case("on")
        });
        let cache_mib_raw = cache_mib_env
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_ENGRAM_SSD_CACHE_MIB);
        let cache_mib =
            crate::generated_low_ir::engram_clamp_cache_mib_r2_ir(cache_mib_raw as u64) as usize;
        let source_dir = match source_env {
            None => None,
            Some(raw) => Some(validate_engram_ssd_source_value(raw)?),
        };
        Ok(Self {
            enabled,
            cache_mib,
            io_threads: crate::generated_spec::ENGRAM_SSD_DEFAULT_IO_THREADS_SSOT,
            source_dir,
        })
    }

    /// Fail-closed environment reader (`#850`): distinguishes unset `LEANSONIC_ENGRAM_SSD_SOURCE`
    /// (`Ok(source_dir: None)`) from explicitly empty `""` (`Err(...)`) and preserves non-empty
    /// strings verbatim to match `ConfigSchema.optPath`.
    pub fn from_env_checked() -> Result<Self, String> {
        let en = std::env::var("LEANSONIC_ENGRAM_SSD").ok();
        let cm = std::env::var("LEANSONIC_ENGRAM_SSD_CACHE_MIB").ok();
        let src = std::env::var("LEANSONIC_ENGRAM_SSD_SOURCE").ok();
        Self::from_env_values(en.as_deref(), cm.as_deref(), src.as_deref())
    }

    pub fn from_env() -> Self {
        let en = std::env::var("LEANSONIC_ENGRAM_SSD").ok();
        let cm = std::env::var("LEANSONIC_ENGRAM_SSD_CACHE_MIB").ok();
        let src = std::env::var("LEANSONIC_ENGRAM_SSD_SOURCE").ok();
        let enabled = en.as_deref().is_some_and(|v| {
            let s = v.trim();
            s == "1" || s.eq_ignore_ascii_case("true") || s.eq_ignore_ascii_case("on")
        });
        let cache_mib_raw = cm
            .as_deref()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_ENGRAM_SSD_CACHE_MIB);
        let cache_mib =
            crate::generated_low_ir::engram_clamp_cache_mib_r2_ir(cache_mib_raw as u64) as usize;
        let source_dir = src.filter(|s| !s.is_empty()).map(PathBuf::from);
        Self {
            enabled,
            cache_mib,
            io_threads: crate::generated_spec::ENGRAM_SSD_DEFAULT_IO_THREADS_SSOT,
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
    if !crate::generated_low_ir::engram_work_count_in_range_1481_ir(
        expected_shards as u64,
        usize::MAX as u64,
    ) || specs.len() != expected_shards
    {
        return Err(format!(
            "Engram SSD shard count mismatch: got {}, expected {}",
            specs.len(),
            expected_shards
        ));
    }
    let first_fp8 = specs[0].is_fp8;
    let first_rb = specs[0].row_bytes;
    for (idx, sp) in specs.iter().enumerate() {
        let expected_rb =
            crate::generated_low_ir::engram_shard_expected_row_bytes_r2_ir(sp.is_fp8) as usize;
        if !crate::generated_low_ir::engram_row_bytes_valid_r2_ir(sp.row_bytes as u64)
            || sp.row_bytes != expected_rb
        {
            return Err(format!(
                "Engram SSD shard {idx} invalid row_bytes={} for is_fp8={} (expected {})",
                sp.row_bytes, sp.is_fp8, expected_rb
            ));
        }
        if !crate::generated_low_ir::engram_row_bytes_valid_r2_ir(first_rb as u64)
            || sp.is_fp8 != first_fp8
            || sp.row_bytes != first_rb
        {
            return Err(format!(
                "Engram SSD shard {idx} mixed format (is_fp8={}, row_bytes={}) != shard 0 (is_fp8={}, row_bytes={})",
                sp.is_fp8, sp.row_bytes, first_fp8, first_rb
            ));
        }
        let expected_bytes = (expected_rows_per_shard as u64).saturating_mul(sp.row_bytes as u64);
        if !crate::generated_low_ir::engram_work_count_in_range_1481_ir(
            sp.tensor_byte_len,
            expected_bytes,
        ) || sp.tensor_byte_len != expected_bytes
        {
            return Err(format!(
                "Engram SSD shard {idx} byte length {} != expected {} ({} rows * {} B)",
                sp.tensor_byte_len, expected_bytes, expected_rows_per_shard, sp.row_bytes
            ));
        }
    }
    Ok(())
}

/// Pure 4 KiB alignment helper delegated to Lean 4 `LowRustIR` (`EngramPrefetch.oDirectAlignDown4K` & `oDirectAlignLen4K`).
#[inline]
pub const fn align_4k_range(off: u64, len: usize) -> (u64, usize, usize) {
    let aligned_off = crate::generated_low_ir::engram_odirect_align_down_4k_r2_ir(off);
    let delta = off.saturating_sub(aligned_off) as usize;
    let aligned_len =
        crate::generated_low_ir::engram_odirect_align_len_4k_r2_ir(off, len as u64) as usize;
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
        if !self.ptr.is_null() {
            unsafe { dealloc(self.ptr, self.layout) };
        }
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
        const O_DIRECT_FLAG: i32 = crate::generated_spec::ENGRAM_O_DIRECT_FLAG_AARCH64_1481_SSOT;
        #[cfg(not(target_arch = "aarch64"))]
        const O_DIRECT_FLAG: i32 = crate::generated_spec::ENGRAM_O_DIRECT_FLAG_X86_64_1481_SSOT;

        if let Ok(file) = OpenOptions::new()
            .read(true)
            .custom_flags(O_DIRECT_FLAG)
            .open(path)
        {
            let file_len = file.metadata()?.len();
            // Probe a single 4 KiB aligned read to confirm filesystem supports O_DIRECT
            if crate::generated_low_ir::engram_work_count_in_range_1481_ir(
                crate::generated_spec::ENGRAM_O_DIRECT_ALIGN_SSOT as u64,
                file_len,
            ) {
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
        if crate::generated_low_ir::engram_ring_bounds_valid_1481_ir(
            self.keys.len() as u64,
            self.max_entries as u64,
            0,
            MAX_VERIFY_IOURING_QD as u64,
        ) {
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
            if !crate::generated_low_ir::engram_work_count_in_range_1481_ir(
                self.ref_bits[slot] as u64,
                u8::MAX as u64,
            ) {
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
            if !crate::generated_low_ir::engram_work_count_in_range_1481_ir(
                (delta + self.row_bytes) as u64,
                n as u64,
            ) {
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
                const POSIX_FADV_DONTNEED: i32 =
                    crate::generated_spec::ENGRAM_POSIX_FADV_DONTNEED_1481_SSOT;
                let (aligned_off, aligned_len, _) = align_4k_range(abs_off, self.row_bytes);
                let end = (aligned_off + aligned_len as u64).min(f.file_len);
                let adv_len = end.saturating_sub(aligned_off) as i64;
                if crate::generated_low_ir::engram_work_count_in_range_1481_ir(
                    adv_len as u64,
                    i64::MAX as u64,
                ) {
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
        let n_workers = n_workers.clamp(1, MAX_VERIFY_PARALLEL_WORKERS);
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
                            if !crate::generated_low_ir::engram_ring_bounds_valid_1481_ir(
                                wid as u64,
                                st.active_workers as u64,
                                0,
                                MAX_VERIFY_IOURING_QD as u64,
                            ) {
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
                            if !crate::generated_low_ir::engram_ring_bounds_valid_1481_ir(
                                k as u64,
                                n_jobs as u64,
                                0,
                                MAX_VERIFY_IOURING_QD as u64,
                            ) {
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

    /// Launches a non-blocking worker-pool batch (`#898`). Caller MUST keep `jobs`, `order`, and
    /// `out` pinned at stable addresses until [`Self::finish_async`] returns.
    unsafe fn start_async(&self, jobs: &[(usize, usize)], order: &[usize], out: &mut [u8]) {
        let n_jobs = jobs.len();
        debug_assert!(n_jobs > 0);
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
    }

    /// Fail-closed drain barrier matching [`Self::start_async`] (`#898`).
    fn finish_async(&self) -> Result<u64, String> {
        let mut st = self.shared.mu.lock().unwrap();
        while st.done_workers < st.active_workers {
            st = self.shared.cv_done.wait(st).unwrap();
        }
        st.jobs_ptr = 0;
        st.order_ptr = 0;
        st.out_ptr = 0;
        st.n_jobs = 0;
        st.active_workers = 0;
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

/// Encodes `(gen, slot, miss_idx)` into a 64-bit `io_uring` `user_data` cookie (`#834`,
/// delegated to Lean 4 `LowRustIR` `engram_iouring_user_data_r2_ir`).
#[inline]
pub const fn encode_iouring_user_data(gen: u32, slot: u16, miss_idx: u16) -> u64 {
    crate::generated_low_ir::engram_iouring_user_data_r2_ir(
        gen as u64,
        slot as u64,
        miss_idx as u64,
    )
}

#[inline]
pub const fn decode_iouring_user_data(cookie: u64) -> (u32, u16, u16) {
    (
        crate::generated_low_ir::engram_iouring_decode_gen_r2_ir(cookie) as u32,
        crate::generated_low_ir::engram_iouring_decode_slot_r2_ir(cookie) as u16,
        crate::generated_low_ir::engram_iouring_decode_miss_r2_ir(cookie) as u16,
    )
}

#[cfg(target_os = "linux")]
mod linux_iouring {
    use super::*;
    use core::ffi::{c_int, c_long, c_void};
    use std::os::unix::io::AsRawFd;
    use std::sync::atomic::{AtomicU32, Ordering};

    // Linux asm-generic & x86_64/aarch64 syscall numbers for io_uring (kernel >= 5.1, Lean SSOT #1481).
    const SYS_IO_URING_SETUP: c_long =
        crate::generated_spec::ENGRAM_SYS_IO_URING_SETUP_1481_SSOT as c_long;
    const SYS_IO_URING_ENTER: c_long =
        crate::generated_spec::ENGRAM_SYS_IO_URING_ENTER_1481_SSOT as c_long;

    const IORING_OP_READ: u8 = crate::generated_spec::ENGRAM_IORING_OP_READ_1481_SSOT;
    const IORING_ENTER_GETEVENTS: u32 =
        crate::generated_spec::ENGRAM_IORING_ENTER_GETEVENTS_1481_SSOT;
    const IORING_OFF_SQ_RING: i64 = crate::generated_spec::ENGRAM_IORING_OFF_SQ_RING_1481_SSOT;
    const IORING_OFF_CQ_RING: i64 = crate::generated_spec::ENGRAM_IORING_OFF_CQ_RING_1481_SSOT;
    const IORING_OFF_SQES: i64 = crate::generated_spec::ENGRAM_IORING_OFF_SQES_1481_SSOT;
    const IORING_FEAT_SINGLE_MMAP: u32 =
        crate::generated_spec::ENGRAM_IORING_FEAT_SINGLE_MMAP_1481_SSOT;
    const IORING_SETUP_COOP_TASKRUN: u32 =
        crate::generated_spec::ENGRAM_IORING_SETUP_COOP_TASKRUN_1481_SSOT;

    const PROT_READ: c_int = crate::generated_spec::ENGRAM_PROT_READ_1481_SSOT as c_int;
    const PROT_WRITE: c_int = crate::generated_spec::ENGRAM_PROT_WRITE_1481_SSOT as c_int;
    const MAP_SHARED: c_int = crate::generated_spec::ENGRAM_MAP_SHARED_1481_SSOT as c_int;
    const MAP_POPULATE: c_int = crate::generated_spec::ENGRAM_MAP_POPULATE_1481_SSOT as c_int;
    const MAP_FAILED: *mut c_void =
        crate::generated_spec::ENGRAM_MAP_FAILED_SENTINEL_1481_SSOT as usize as *mut c_void;
    const EINTR: i32 = crate::generated_spec::ENGRAM_ERRNO_EINTR_1481_SSOT;
    const EAGAIN: i32 = crate::generated_spec::ENGRAM_ERRNO_EAGAIN_1481_SSOT;
    const EBUSY: i32 = crate::generated_spec::ENGRAM_ERRNO_EBUSY_1481_SSOT;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub(super) struct IoSqringOffsets {
        pub head: u32,
        pub tail: u32,
        pub ring_mask: u32,
        pub ring_entries: u32,
        pub flags: u32,
        pub dropped: u32,
        pub array: u32,
        pub resv1: u32,
        pub user_addr: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub(super) struct IoCqringOffsets {
        pub head: u32,
        pub tail: u32,
        pub ring_mask: u32,
        pub ring_entries: u32,
        pub overflow: u32,
        pub cqes: u32,
        pub flags: u32,
        pub resv1: u32,
        pub user_addr: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub(super) struct IoUringParams {
        pub sq_entries: u32,
        pub cq_entries: u32,
        pub flags: u32,
        pub sq_thread_cpu: u32,
        pub sq_thread_idle: u32,
        pub features: u32,
        pub wq_fd: u32,
        pub resv: [u32; 3],
        pub sq_off: IoSqringOffsets,
        pub cq_off: IoCqringOffsets,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub(super) struct IoUringSqe {
        pub opcode: u8,
        pub flags: u8,
        pub ioprio: u16,
        pub fd: i32,
        pub off: u64,
        pub addr: u64,
        pub len: u32,
        pub rw_flags: u32,
        pub user_data: u64,
        pub buf_index: u16,
        pub personality: u16,
        pub splice_fd_in: i32,
        pub pad2: [u64; 2],
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub(super) struct IoUringCqe {
        pub user_data: u64,
        pub res: i32,
        pub flags: u32,
    }

    extern "C" {
        fn syscall(num: c_long, ...) -> c_long;
        fn mmap(
            addr: *mut c_void,
            length: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, length: usize) -> c_int;
        fn close(fd: c_int) -> c_int;
    }

    #[derive(Clone, Copy, Default)]
    struct InflightSlot {
        in_use: bool,
        miss_idx: u16,
        delta: usize,
        aligned_len: usize,
    }

    /// Bounded single-ring Linux `io_uring` `O_DIRECT` gather engine (`#834`, zero external crates).
    pub(super) struct SsdIoUringEngine {
        ring_fd: c_int,
        sq_ring_ptr: *mut u8,
        sq_ring_len: usize,
        cq_ring_ptr: *mut u8,
        cq_ring_len: usize,
        single_mmap: bool,
        sqes_ptr: *mut IoUringSqe,
        sqes_len: usize,
        sq_off: IoSqringOffsets,
        cq_off: IoCqringOffsets,
        sq_mask: u32,
        cq_mask: u32,
        qd: usize,
        bounce_pool: AlignedBuf4K,
        slots: Vec<InflightSlot>,
        free_stack: Vec<u16>,
        generation: u32,
        /// Issue `#849`: Once a fatal non-retryable `io_uring_enter` failure leaves ring submission
        /// state indeterminate, poison and retire the ring permanently so it is never reused.
        poisoned: bool,
        /// Number of accepted-in-flight SQEs that remained un-reaped if draining itself failed
        /// fatally; if `> 0`, `Drop` intentionally keeps `bounce_pool` alive so kernel DMA never
        /// touches freed memory.
        unreaped_on_poison: usize,
    }

    // SAFETY: Exclusively accessed under `Mutex<Option<SsdIoUringEngine>>` (no `SINGLE_ISSUER`
    // flag is set, so any OS thread holding the mutex may submit/reap safely).
    unsafe impl Send for SsdIoUringEngine {}

    impl SsdIoUringEngine {
        const SLOT_BYTES: usize = crate::generated_spec::ENGRAM_IOURING_SLOT_BYTES_SSOT; // 8 KiB handles any 4 KiB-straddling <= 256 B row

        pub(super) fn new(qd: usize) -> Result<Self, String> {
            let qd = qd.clamp(1, MAX_VERIFY_IOURING_QD);
            let req_entries = (qd * 2).next_power_of_two().clamp(16, 256) as u32;

            let mut params = IoUringParams {
                flags: IORING_SETUP_COOP_TASKRUN,
                ..Default::default()
            };
            let mut ring_fd = unsafe {
                syscall(
                    SYS_IO_URING_SETUP,
                    req_entries as c_long,
                    &mut params as *mut IoUringParams,
                ) as c_int
            };
            if ring_fd < 0 {
                // Retry with flags=0 for kernels without COOP_TASKRUN.
                params = IoUringParams::default();
                ring_fd = unsafe {
                    syscall(
                        SYS_IO_URING_SETUP,
                        req_entries as c_long,
                        &mut params as *mut IoUringParams,
                    ) as c_int
                };
            }
            if ring_fd < 0 {
                return Err(format!(
                    "io_uring_setup failed: {}",
                    io::Error::last_os_error()
                ));
            }

            let mut sq_ring_len = params.sq_off.array as usize
                + (params.sq_entries as usize) * core::mem::size_of::<u32>();
            let cq_ring_len = params.cq_off.cqes as usize
                + (params.cq_entries as usize) * core::mem::size_of::<IoUringCqe>();
            let single_mmap = (params.features & IORING_FEAT_SINGLE_MMAP) != 0;
            if single_mmap && cq_ring_len > sq_ring_len {
                sq_ring_len = cq_ring_len;
            }
            let sqes_len = (params.sq_entries as usize) * core::mem::size_of::<IoUringSqe>();

            let sq_ring_raw = unsafe {
                mmap(
                    core::ptr::null_mut(),
                    sq_ring_len,
                    PROT_READ | PROT_WRITE,
                    MAP_SHARED | MAP_POPULATE,
                    ring_fd,
                    IORING_OFF_SQ_RING,
                )
            };
            if sq_ring_raw == MAP_FAILED {
                unsafe {
                    let _ = close(ring_fd);
                }
                return Err(format!(
                    "mmap SQ ring failed: {}",
                    io::Error::last_os_error()
                ));
            }
            let cq_ring_raw = if single_mmap {
                sq_ring_raw
            } else {
                let p = unsafe {
                    mmap(
                        core::ptr::null_mut(),
                        cq_ring_len,
                        PROT_READ | PROT_WRITE,
                        MAP_SHARED | MAP_POPULATE,
                        ring_fd,
                        IORING_OFF_CQ_RING,
                    )
                };
                if p == MAP_FAILED {
                    unsafe {
                        let _ = munmap(sq_ring_raw, sq_ring_len);
                        let _ = close(ring_fd);
                    }
                    return Err(format!(
                        "mmap CQ ring failed: {}",
                        io::Error::last_os_error()
                    ));
                }
                p
            };
            let sqes_raw = unsafe {
                mmap(
                    core::ptr::null_mut(),
                    sqes_len,
                    PROT_READ | PROT_WRITE,
                    MAP_SHARED | MAP_POPULATE,
                    ring_fd,
                    IORING_OFF_SQES,
                )
            };
            if sqes_raw == MAP_FAILED {
                unsafe {
                    if !single_mmap {
                        let _ = munmap(cq_ring_raw, cq_ring_len);
                    }
                    let _ = munmap(sq_ring_raw, sq_ring_len);
                    let _ = close(ring_fd);
                }
                return Err(format!("mmap SQEs failed: {}", io::Error::last_os_error()));
            }

            let bounce_pool = AlignedBuf4K::new(qd * Self::SLOT_BYTES).map_err(|e| {
                unsafe {
                    let _ = munmap(sqes_raw, sqes_len);
                    if !single_mmap {
                        let _ = munmap(cq_ring_raw, cq_ring_len);
                    }
                    let _ = munmap(sq_ring_raw, sq_ring_len);
                    let _ = close(ring_fd);
                }
                format!("io_uring AlignedBuf4K({qd} * 8KiB): {e}")
            })?;

            let sq_mask = unsafe {
                *(sq_ring_raw
                    .cast::<u8>()
                    .add(params.sq_off.ring_mask as usize) as *const u32)
            };
            let cq_mask = unsafe {
                *(cq_ring_raw
                    .cast::<u8>()
                    .add(params.cq_off.ring_mask as usize) as *const u32)
            };

            let free_stack = (0..qd as u16).rev().collect();
            Ok(Self {
                ring_fd,
                sq_ring_ptr: sq_ring_raw.cast(),
                sq_ring_len,
                cq_ring_ptr: cq_ring_raw.cast(),
                cq_ring_len,
                single_mmap,
                sqes_ptr: sqes_raw.cast(),
                sqes_len,
                sq_off: params.sq_off,
                cq_off: params.cq_off,
                sq_mask,
                cq_mask,
                qd,
                bounce_pool,
                slots: vec![InflightSlot::default(); qd],
                free_stack,
                generation: 0,
                poisoned: false,
                unreaped_on_poison: 0,
            })
        }

        #[inline]
        pub(super) fn qd(&self) -> usize {
            self.qd
        }

        #[inline]
        pub(super) fn is_poisoned(&self) -> bool {
            self.poisoned
        }

        #[inline]
        fn sq_tail_atomic(&self) -> &AtomicU32 {
            unsafe { &*(self.sq_ring_ptr.add(self.sq_off.tail as usize) as *const AtomicU32) }
        }

        #[inline]
        fn cq_head_atomic(&self) -> &AtomicU32 {
            unsafe { &*(self.cq_ring_ptr.add(self.cq_off.head as usize) as *const AtomicU32) }
        }

        #[inline]
        fn cq_tail_atomic(&self) -> &AtomicU32 {
            unsafe { &*(self.cq_ring_ptr.add(self.cq_off.tail as usize) as *const AtomicU32) }
        }

        #[inline]
        fn sq_array_ptr(&self) -> *mut u32 {
            unsafe { self.sq_ring_ptr.add(self.sq_off.array as usize) as *mut u32 }
        }

        #[inline]
        fn cqes_ptr(&self) -> *const IoUringCqe {
            unsafe { self.cq_ring_ptr.add(self.cq_off.cqes as usize) as *const IoUringCqe }
        }

        fn reap_ready(
            &mut self,
            cur_gen: u32,
            rb: usize,
            out: &mut [u8],
            in_flight: &mut usize,
            io_bytes_total: &mut u64,
            first_err: &mut Option<String>,
        ) -> usize {
            let mut reaped = 0usize;
            let mut head = self.cq_head_atomic().load(Ordering::Relaxed);
            let tail = self.cq_tail_atomic().load(Ordering::Acquire);
            while head != tail {
                let cqe = unsafe { *self.cqes_ptr().add((head & self.cq_mask) as usize) };
                head = head.wrapping_add(1);
                reaped += 1;

                let (c_gen, slot_u16, miss_u16) = decode_iouring_user_data(cqe.user_data);
                let slot_idx = slot_u16 as usize;
                let miss_idx = miss_u16 as usize;
                if c_gen != cur_gen
                    || !crate::generated_low_ir::engram_ring_bounds_valid_1481_ir(
                        slot_idx as u64,
                        self.qd as u64,
                        *in_flight as u64,
                        self.qd as u64,
                    )
                    || !self.slots[slot_idx].in_use
                {
                    if first_err.is_none() {
                        *first_err = Some(format!(
                            "io_uring CQE tag mismatch: gen={c_gen} (expected {cur_gen}) slot={slot_idx}"
                        ));
                    }
                    continue;
                }
                let meta = self.slots[slot_idx];
                self.slots[slot_idx].in_use = false;
                self.free_stack.push(slot_u16);
                *in_flight = in_flight.saturating_sub(1);

                if meta.miss_idx != miss_u16 {
                    if first_err.is_none() {
                        *first_err = Some(format!(
                            "io_uring CQE miss_idx mismatch: got {miss_u16}, expected {}",
                            meta.miss_idx
                        ));
                    }
                    continue;
                }
                if first_err.is_some() {
                    continue;
                }
                if cqe.res < 0 {
                    *first_err = Some(format!(
                        "io_uring O_DIRECT read error errno={} (miss_idx={miss_idx})",
                        -cqe.res
                    ));
                    continue;
                }
                let got = cqe.res as usize;
                if !crate::generated_low_ir::engram_work_count_in_range_1481_ir(
                    (meta.delta + rb) as u64,
                    got as u64,
                ) {
                    *first_err = Some(format!(
                        "short io_uring O_DIRECT read: got {got}, need {} (miss_idx={miss_idx})",
                        meta.delta + rb
                    ));
                    continue;
                }
                let src = unsafe {
                    core::slice::from_raw_parts(
                        self.bounce_pool
                            .ptr
                            .add(slot_idx * Self::SLOT_BYTES + meta.delta),
                        rb,
                    )
                };
                let dst = &mut out[miss_idx * rb..(miss_idx + 1) * rb];
                dst.copy_from_slice(src);
                *io_bytes_total += meta.aligned_len as u64;
            }
            if crate::generated_low_ir::engram_work_count_in_range_1481_ir(reaped as u64, u64::MAX)
            {
                self.cq_head_atomic().store(head, Ordering::Release);
            }
            reaped
        }

        /// Executes one verify-window miss batch over a single bounded `io_uring` ring (`#834`, `#849`).
        /// Returns `(io_bytes_total, peak_in_flight)`.
        ///
        /// Issue `#849` invariant (`engram_iouring_submit_failure_drain_termination_849`):
        /// strictly separates `queued` (written to SQ ring, not yet accepted by kernel) from
        /// `accepted_in_flight` (accepted by `io_uring_enter` and awaiting CQE). On any fatal
        /// non-retryable `io_uring_enter` failure, unsubmitted SQEs are excluded from the CQE
        /// wait count, ONLY `accepted_in_flight` completions are drained, and the ring is marked
        /// `poisoned = true` so it is retired and never reused.
        pub(super) fn execute(
            &mut self,
            io_ctx: &SsdIoContext,
            jobs: &[(usize, usize)],
            order: &[usize],
            out: &mut [u8],
        ) -> Result<(u64, usize), String> {
            if self.poisoned {
                return Err("io_uring ring is poisoned and cannot be reused".to_string());
            }
            let n_jobs = jobs.len();
            if !crate::generated_low_ir::engram_work_count_in_range_1481_ir(
                n_jobs as u64,
                MAX_VERIFY_WINDOW_REFS as u64,
            ) && n_jobs == 0
            {
                return Ok((0, 0));
            }
            let rb = io_ctx.row_bytes;
            debug_assert_eq!(order.len(), n_jobs);
            debug_assert_eq!(out.len(), n_jobs * rb);

            self.generation = self.generation.wrapping_add(1);
            if !crate::generated_low_ir::engram_work_count_in_range_1481_ir(
                self.generation as u64,
                u32::MAX as u64,
            ) {
                self.generation = 1;
            }
            let cur_gen = self.generation;

            let mut next_ord = 0usize;
            let mut accepted_in_flight = 0usize;
            let mut peak_in_flight = 0usize;
            let mut io_bytes_total = 0u64;
            let mut first_err: Option<String> = None;

            while (first_err.is_none()
                && crate::generated_low_ir::engram_ring_bounds_valid_1481_ir(
                    next_ord as u64,
                    n_jobs as u64,
                    accepted_in_flight as u64,
                    self.qd as u64,
                ))
                || crate::generated_low_ir::engram_work_count_in_range_1481_ir(
                    accepted_in_flight as u64,
                    self.qd as u64,
                )
            {
                let mut sq_tail = self.sq_tail_atomic().load(Ordering::Relaxed);
                let mut queued: u32 = 0;

                while first_err.is_none()
                    && crate::generated_low_ir::engram_ring_bounds_valid_1481_ir(
                        next_ord as u64,
                        n_jobs as u64,
                        accepted_in_flight as u64,
                        self.qd as u64,
                    )
                    && !self.free_stack.is_empty()
                {
                    let miss_idx = order[next_ord];
                    next_ord += 1;
                    let (shard_idx, row_idx) = jobs[miss_idx];
                    let Some(sp) = io_ctx.shards.get(shard_idx) else {
                        first_err = Some(format!("Engram SSD shard_idx {shard_idx} out of bounds"));
                        break;
                    };
                    let Some(rel_off) = (row_idx as u64).checked_mul(rb as u64) else {
                        first_err = Some("Engram SSD row offset overflow".to_string());
                        break;
                    };
                    if rel_off
                        .checked_add(rb as u64)
                        .is_none_or(|end| end > sp.tensor_byte_len)
                    {
                        first_err = Some(format!(
                            "Engram SSD row {row_idx} out of bounds for shard {shard_idx}"
                        ));
                        break;
                    }
                    let abs_off = sp.tensor_file_offset + rel_off;
                    let (aligned_off, aligned_len, delta) = align_4k_range(abs_off, rb);
                    if !crate::generated_low_ir::engram_work_count_in_range_1481_ir(
                        aligned_len as u64,
                        Self::SLOT_BYTES as u64,
                    ) {
                        first_err = Some(format!(
                            "io_uring bounce slot overflow: aligned_len={aligned_len} > {}",
                            Self::SLOT_BYTES
                        ));
                        break;
                    }

                    let slot_u16 = self.free_stack.pop().unwrap();
                    let slot_idx = slot_u16 as usize;
                    let f = &io_ctx.files[io_ctx.shard_to_file[shard_idx]];
                    let buf_addr =
                        unsafe { self.bounce_pool.ptr.add(slot_idx * Self::SLOT_BYTES) as u64 };
                    let cookie = encode_iouring_user_data(cur_gen, slot_u16, miss_idx as u16);

                    let sq_idx = sq_tail & self.sq_mask;
                    unsafe {
                        let sqe = &mut *self.sqes_ptr.add(sq_idx as usize);
                        *sqe = IoUringSqe {
                            opcode: IORING_OP_READ,
                            flags: 0,
                            ioprio: 0,
                            fd: f.file.as_raw_fd(),
                            off: aligned_off,
                            addr: buf_addr,
                            len: aligned_len as u32,
                            rw_flags: 0,
                            user_data: cookie,
                            buf_index: 0,
                            personality: 0,
                            splice_fd_in: 0,
                            pad2: [0; 2],
                        };
                        *self.sq_array_ptr().add(sq_idx as usize) = sq_idx;
                    }
                    sq_tail = sq_tail.wrapping_add(1);
                    queued += 1;

                    self.slots[slot_idx] = InflightSlot {
                        in_use: true,
                        miss_idx: miss_idx as u16,
                        delta,
                        aligned_len,
                    };
                }

                if crate::generated_low_ir::engram_work_count_in_range_1481_ir(
                    queued as u64,
                    self.qd as u64,
                ) {
                    self.sq_tail_atomic().store(sq_tail, Ordering::Release);
                }

                if !crate::generated_low_ir::engram_work_count_in_range_1481_ir(
                    (accepted_in_flight + queued as usize) as u64,
                    (self.qd * 2) as u64,
                ) {
                    break;
                }

                // Submit queued SQEs and reap ONLY accepted completions (`#849`).
                let mut rem_submit = queued;
                let mut fatal_enter_err = false;
                loop {
                    let want_min_complete: u32 = if first_err.is_some() {
                        accepted_in_flight.min(u32::MAX as usize) as u32
                    } else if crate::generated_low_ir::engram_work_count_in_range_1481_ir(
                        (rem_submit as usize + accepted_in_flight) as u64,
                        (self.qd * 2) as u64,
                    ) {
                        1
                    } else {
                        0
                    };
                    if !crate::generated_low_ir::engram_work_count_in_range_1481_ir(
                        (rem_submit + want_min_complete) as u64,
                        (self.qd * 3) as u64,
                    ) {
                        break;
                    }
                    let flags = if crate::generated_low_ir::engram_work_count_in_range_1481_ir(
                        want_min_complete as u64,
                        u32::MAX as u64,
                    ) {
                        IORING_ENTER_GETEVENTS
                    } else {
                        0
                    };
                    let ret = unsafe {
                        syscall(
                            SYS_IO_URING_ENTER,
                            self.ring_fd as c_long,
                            rem_submit as c_long,
                            want_min_complete as c_long,
                            flags as c_long,
                            core::ptr::null::<c_void>(),
                            0usize as c_long,
                        )
                    };
                    if ret >= 0 {
                        let submitted = (ret as u32).min(rem_submit);
                        rem_submit -= submitted;
                        accepted_in_flight += submitted as usize;
                        if accepted_in_flight > peak_in_flight {
                            peak_in_flight = accepted_in_flight;
                        }
                        let _ = self.reap_ready(
                            cur_gen,
                            rb,
                            out,
                            &mut accepted_in_flight,
                            &mut io_bytes_total,
                            &mut first_err,
                        );
                        if rem_submit == 0 {
                            break;
                        }
                        continue;
                    }
                    let err = io::Error::last_os_error();
                    let raw = err.raw_os_error().unwrap_or(0);
                    if crate::generated_low_ir::engram_errno_retryable_1481_ir(raw as u64)
                        && raw == EINTR
                    {
                        continue;
                    }
                    if crate::generated_low_ir::engram_errno_retryable_1481_ir(raw as u64)
                        && (raw == EBUSY || raw == EAGAIN)
                    {
                        let _ = self.reap_ready(
                            cur_gen,
                            rb,
                            out,
                            &mut accepted_in_flight,
                            &mut io_bytes_total,
                            &mut first_err,
                        );
                        if !crate::generated_low_ir::engram_work_count_in_range_1481_ir(
                            (accepted_in_flight + rem_submit as usize) as u64,
                            (self.qd * 2) as u64,
                        ) {
                            break;
                        }
                        continue;
                    }
                    // Fatal non-retryable enter error (`#849`):
                    // 1. Poison ring permanently (indeterminate SQ ring tail / unsubmitted slots).
                    // 2. Exclude unsubmitted `rem_submit` from wait set (never produces CQEs).
                    // 3. Reap ready CQEs and drain ONLY `accepted_in_flight` completions.
                    self.poisoned = true;
                    if first_err.is_none() {
                        first_err = Some(format!("io_uring_enter failed: {err}"));
                    }
                    let _ = self.reap_ready(
                        cur_gen,
                        rb,
                        out,
                        &mut accepted_in_flight,
                        &mut io_bytes_total,
                        &mut first_err,
                    );
                    fatal_enter_err = true;
                    break;
                }

                // If a fatal submit error occurred while `accepted_in_flight > 0`, perform a
                // bounded drain-only pass (`to_submit = 0`) for ONLY the accepted completions.
                if fatal_enter_err {
                    while accepted_in_flight > 0 {
                        let want = accepted_in_flight.min(u32::MAX as usize) as u32;
                        let ret = unsafe {
                            syscall(
                                SYS_IO_URING_ENTER,
                                self.ring_fd as c_long,
                                0 as c_long,
                                want as c_long,
                                IORING_ENTER_GETEVENTS as c_long,
                                core::ptr::null::<c_void>(),
                                0usize as c_long,
                            )
                        };
                        let _ = self.reap_ready(
                            cur_gen,
                            rb,
                            out,
                            &mut accepted_in_flight,
                            &mut io_bytes_total,
                            &mut first_err,
                        );
                        if ret < 0 {
                            let raw = io::Error::last_os_error().raw_os_error().unwrap_or(0);
                            if crate::generated_low_ir::engram_errno_retryable_1481_ir(raw as u64)
                                && (raw == EINTR || raw == EBUSY || raw == EAGAIN)
                            {
                                continue;
                            }
                            self.unreaped_on_poison = accepted_in_flight;
                            break;
                        }
                    }
                    break;
                }
            }

            if let Some(err) = first_err {
                return Err(err);
            }
            Ok((io_bytes_total, peak_in_flight))
        }
    }

    impl Drop for SsdIoUringEngine {
        fn drop(&mut self) {
            // If draining already-accepted kernel I/Os failed fatally, keep the bounce pool
            // allocation alive rather than freeing memory the kernel could still write into.
            if self.unreaped_on_poison > 0 {
                self.bounce_pool.ptr = core::ptr::null_mut();
            }
            unsafe {
                let _ = munmap(self.sqes_ptr.cast(), self.sqes_len);
                if !self.single_mmap {
                    let _ = munmap(self.cq_ring_ptr.cast(), self.cq_ring_len);
                }
                let _ = munmap(self.sq_ring_ptr.cast(), self.sq_ring_len);
                let _ = close(self.ring_fd);
            }
        }
    }
}

/// Platform-independent submit/drain outcome mirroring `SsdIoUringEngine::execute`
/// (`#849`, proven in `EngramPrefetch.lean::engram_iouring_submit_failure_drain_termination_849`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IoUringSubmitDrainOutcome {
    pub accepted_total: usize,
    pub reaped_total: usize,
    pub unsubmitted_total: usize,
    pub ring_poisoned: bool,
    pub commit_allowed: bool,
    pub err: Option<String>,
}

/// Executes the exact `#849` `(queued, accepted_in_flight, reaped)` submit-and-drain state
/// machine against injectable `enter_fn(to_submit, min_complete)` and `reap_fn()`.
pub fn simulate_iouring_submit_drain<FEnter, FReap>(
    queued: usize,
    mut enter_fn: FEnter,
    mut reap_fn: FReap,
) -> IoUringSubmitDrainOutcome
where
    FEnter: FnMut(usize, usize) -> Result<usize, i32>,
    FReap: FnMut() -> usize,
{
    let mut rem_submit = queued;
    let mut accepted_total = 0usize;
    let mut accepted_in_flight = 0usize;
    let mut reaped_total = 0usize;
    let mut ring_poisoned = false;
    let mut first_err: Option<String> = None;

    const SIM_EINTR: i32 = crate::generated_spec::ENGRAM_ERRNO_EINTR_1481_SSOT;
    const SIM_EAGAIN: i32 = crate::generated_spec::ENGRAM_ERRNO_EAGAIN_1481_SSOT;
    const SIM_EBUSY: i32 = crate::generated_spec::ENGRAM_ERRNO_EBUSY_1481_SSOT;

    loop {
        let want_min_complete = if first_err.is_some() {
            accepted_in_flight
        } else if crate::generated_low_ir::engram_work_count_in_range_1481_ir(
            (rem_submit + accepted_in_flight) as u64,
            u64::MAX,
        ) {
            1
        } else {
            0
        };
        if !crate::generated_low_ir::engram_work_count_in_range_1481_ir(
            (rem_submit + want_min_complete) as u64,
            u64::MAX,
        ) {
            break;
        }
        match enter_fn(rem_submit, want_min_complete) {
            Ok(submitted_raw) => {
                let submitted = submitted_raw.min(rem_submit);
                rem_submit -= submitted;
                accepted_total += submitted;
                accepted_in_flight += submitted;
                let r = reap_fn().min(accepted_in_flight);
                accepted_in_flight -= r;
                reaped_total += r;
                if !crate::generated_low_ir::engram_work_count_in_range_1481_ir(
                    (rem_submit + accepted_in_flight) as u64,
                    u64::MAX,
                ) {
                    break;
                }
            }
            Err(errno)
                if crate::generated_low_ir::engram_errno_retryable_1481_ir(errno as u64)
                    && errno == SIM_EINTR =>
            {
                continue
            }
            Err(errno)
                if crate::generated_low_ir::engram_errno_retryable_1481_ir(errno as u64)
                    && (errno == SIM_EAGAIN || errno == SIM_EBUSY) =>
            {
                let r = reap_fn().min(accepted_in_flight);
                accepted_in_flight -= r;
                reaped_total += r;
                if !crate::generated_low_ir::engram_work_count_in_range_1481_ir(
                    (rem_submit + accepted_in_flight) as u64,
                    u64::MAX,
                ) {
                    break;
                }
            }
            Err(errno) => {
                ring_poisoned = true;
                first_err = Some(format!("io_uring_enter failed: errno={errno}"));
                let r = reap_fn().min(accepted_in_flight);
                accepted_in_flight -= r;
                reaped_total += r;
                break;
            }
        }
    }

    if ring_poisoned {
        while crate::generated_low_ir::engram_work_count_in_range_1481_ir(
            accepted_in_flight as u64,
            u64::MAX,
        ) {
            match enter_fn(0, accepted_in_flight) {
                Ok(_) => {
                    let r = reap_fn().min(accepted_in_flight);
                    accepted_in_flight -= r;
                    reaped_total += r;
                }
                Err(errno)
                    if crate::generated_low_ir::engram_errno_retryable_1481_ir(errno as u64) =>
                {
                    let r = reap_fn().min(accepted_in_flight);
                    accepted_in_flight -= r;
                    reaped_total += r;
                }
                Err(_) => break,
            }
        }
    }

    let unsubmitted_total = queued.saturating_sub(accepted_total);
    let commit_allowed = !ring_poisoned
        && first_err.is_none()
        && crate::generated_low_ir::engram_iouring_commit_allowed_r2_ir(
            accepted_total as u64,
            queued as u64,
            reaped_total as u64,
            queued as u64,
        );
    IoUringSubmitDrainOutcome {
        accepted_total,
        reaped_total,
        unsubmitted_total,
        ring_poisoned,
        commit_allowed,
        err: first_err,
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

/// Heap-pinned async state for overlapping Solo `DFlash2` GPU drafting with the 16-row
/// anchor (`t = 0`) NVMe `O_DIRECT` PLE gather (`#898`).
struct AnchorPrefetchBuf {
    _epoch: u64,
    reqs: [(usize, usize); 16],
    unique_misses: Vec<(usize, usize)>,
    io_order: Vec<usize>,
    miss_raw: Vec<u8>,
    hit_raw: [[u8; 256]; 16],
    hit_mask: u16,
    miss_slot: [u8; 16],
    in_flight: bool,
}

pub struct EngramSsdStore {
    io: Arc<SsdIoContext>,
    stripes: Vec<Mutex<CacheStripe>>,
    cache_budget_bytes: usize,
    pool: Mutex<Option<SsdWorkerPool>>,
    anchor_pool: Mutex<Option<SsdWorkerPool>>,
    anchor_prefetch: Mutex<Option<Box<AnchorPrefetchBuf>>>,
    anchor_prefetch_enabled: AtomicBool,
    anchor_epoch: AtomicU64,
    #[cfg(target_os = "linux")]
    uring: Mutex<Option<linux_iouring::SsdIoUringEngine>>,
    #[cfg(target_os = "linux")]
    uring_disabled: AtomicBool,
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
        let first_fp8 = shards[0].is_fp8;
        let row_bytes = shards[0].row_bytes;
        // Validate every shard's format-specific expected row_bytes (Lean 4 LowRustIR SSOT)
        // and uniform `(is_fp8, row_bytes)` BEFORE opening any shard file (`#1061`).
        for (idx, s) in shards.iter().enumerate() {
            let expected_rb =
                crate::generated_low_ir::engram_shard_expected_row_bytes_r2_ir(s.is_fp8) as usize;
            if !crate::generated_low_ir::engram_row_bytes_valid_r2_ir(s.row_bytes as u64)
                || s.row_bytes != expected_rb
            {
                return Err(format!(
                    "EngramSsdStore shard {idx} invalid row_bytes={} for is_fp8={} (expected {expected_rb})",
                    s.row_bytes, s.is_fp8
                ));
            }
            if s.is_fp8 != first_fp8 || s.row_bytes != row_bytes {
                return Err(format!(
                    "EngramSsdStore shard {idx} mixed format (is_fp8={}, row_bytes={}) != shard 0 (is_fp8={}, row_bytes={})",
                    s.is_fp8, s.row_bytes, first_fp8, row_bytes
                ));
            }
        }
        let mut path_to_file: HashMap<PathBuf, usize> = HashMap::new();
        let mut files: Vec<OpenShardFile> = Vec::new();
        let mut shard_to_file = Vec::with_capacity(shards.len());
        for s in &shards {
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

        const NUM_STRIPES: usize = crate::generated_spec::ENGRAM_SSD_CACHE_STRIPES_SSOT;
        let clamped_cache_mib =
            crate::generated_low_ir::engram_clamp_cache_mib_r2_ir(cache_mib as u64) as usize;
        let cache_budget_bytes =
            clamped_cache_mib.saturating_mul(crate::generated_spec::BYTES_PER_MIB);
        let per_stripe = crate::generated_low_ir::engram_cache_per_stripe_entries_r2_ir(
            clamped_cache_mib as u64,
            row_bytes as u64,
        ) as usize;
        let stripes = (0..NUM_STRIPES)
            .map(|_| Mutex::new(CacheStripe::new(per_stripe, row_bytes)))
            .collect();

        let io = Arc::new(SsdIoContext {
            files,
            shard_to_file,
            shards,
            row_bytes,
        });

        #[cfg(target_os = "linux")]
        let default_verify_cfg = {
            let allow_uring = std::env::var("LEANSONIC_ENGRAM_SSD_IOURING")
                .ok()
                .as_deref()
                != Some("0");
            if allow_uring && !io.files.is_empty() && io.files.iter().all(|f| f.odirect) {
                (
                    SsdVerifyGatherMode::IoUring,
                    DEFAULT_VERIFY_IOURING_QD,
                    DEFAULT_VERIFY_PARALLEL_THRESHOLD,
                )
            } else {
                (
                    SsdVerifyGatherMode::WindowParallel,
                    DEFAULT_VERIFY_PARALLEL_WORKERS,
                    DEFAULT_VERIFY_PARALLEL_THRESHOLD,
                )
            }
        };
        #[cfg(not(target_os = "linux"))]
        let default_verify_cfg = (
            SsdVerifyGatherMode::WindowParallel,
            DEFAULT_VERIFY_PARALLEL_WORKERS,
            DEFAULT_VERIFY_PARALLEL_THRESHOLD,
        );

        Ok(Self {
            io,
            stripes,
            cache_budget_bytes,
            pool: Mutex::new(None),
            anchor_pool: Mutex::new(None),
            anchor_prefetch: Mutex::new(None),
            anchor_prefetch_enabled: AtomicBool::new(true),
            anchor_epoch: AtomicU64::new(0),
            #[cfg(target_os = "linux")]
            uring: Mutex::new(None),
            #[cfg(target_os = "linux")]
            uring_disabled: AtomicBool::new(false),
            verify_scratch: Mutex::new(VerifyGatherScratch::new()),
            verify_mode: Mutex::new(default_verify_cfg),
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
    pub fn all_odirect_active(&self) -> bool {
        !self.io.files.is_empty() && self.io.files.iter().all(|f| f.odirect)
    }

    /// Forces the Linux `io_uring` backend into fallback-disabled state (for `#834` fallback tests).
    #[cfg(target_os = "linux")]
    pub fn set_iouring_disabled_for_test(&self, disabled: bool) {
        self.uring_disabled.store(disabled, Ordering::Relaxed);
        if disabled {
            *self.uring.lock().unwrap() = None;
        }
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

    /// Configures verify gather mode, concurrency (`1..=16` sync `pread` workers or `1..=64`
    /// `io_uring` queue depth), and parallel threshold (for `#800` / `#834` A/B/C evaluation).
    pub fn verify_gather_config(&self) -> (SsdVerifyGatherMode, usize, usize) {
        *self.verify_mode.lock().unwrap()
    }

    pub fn set_verify_gather_config(
        &self,
        mode: SsdVerifyGatherMode,
        workers_or_qd: usize,
        threshold: usize,
    ) {
        let cap = match mode {
            SsdVerifyGatherMode::IoUring => MAX_VERIFY_IOURING_QD,
            _ => MAX_VERIFY_PARALLEL_WORKERS,
        };
        let w = workers_or_qd.clamp(1, cap);
        let mut cfg = self.verify_mode.lock().unwrap();
        let param_changed = cfg.1 != w || cfg.0 != mode;
        *cfg = (mode, w, threshold.max(1));
        drop(cfg);
        if param_changed {
            // Recreate worker pool / io_uring lazily with the requested concurrency.
            *self.pool.lock().unwrap() = None;
            #[cfg(target_os = "linux")]
            {
                *self.uring.lock().unwrap() = None;
            }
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
        if n_refs > 0
            && !crate::generated_low_ir::engram_work_count_in_range_1481_ir(
                n_refs as u64,
                MAX_VERIFY_WINDOW_REFS as u64,
            )
        {
            return Err(format!(
                "gather_verify_window_f32: n_refs={n_refs} > MAX_VERIFY_WINDOW_REFS ({MAX_VERIFY_WINDOW_REFS})"
            ));
        }
        if !crate::generated_low_ir::engram_work_count_in_range_1481_ir(
            (n_refs * crate::generated_spec::Q38_GDN_HEAD_DIM_1481_SSOT) as u64,
            ple_host.len() as u64,
        ) && n_refs > 0
        {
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
                    peak_in_flight: usize::from(misses > 0),
                    used_iouring: false,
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
                    peak_in_flight: workers.min(total_io),
                    used_iouring: false,
                }));
            }
            SsdVerifyGatherMode::WindowParallel | SsdVerifyGatherMode::IoUring => {}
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
            if !crate::generated_low_ir::engram_ring_bounds_valid_1481_ir(
                shard_idx as u64,
                self.io.shards.len() as u64,
                0,
                MAX_VERIFY_IOURING_QD as u64,
            ) {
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
        if !crate::generated_low_ir::engram_work_count_in_range_1481_ir(
            n_misses as u64,
            MAX_VERIFY_WINDOW_REFS as u64,
        ) && n_misses == 0
        {
            self.hits
                .fetch_add(immediate_hits as u64, Ordering::Relaxed);
            return Ok(self.record_verify_stats(VerifyGatherWindowStats {
                logical_refs: n_refs,
                hits: immediate_hits,
                unique_misses: 0,
                io_ops: 0,
                io_bytes: 0,
                gather_ns: t0.elapsed().as_nanos() as u64,
                peak_in_flight: 0,
                used_iouring: false,
            }));
        }

        let need_raw = n_misses * rb;
        if !crate::generated_low_ir::engram_work_count_in_range_1481_ir(
            need_raw as u64,
            sc.raw_buf.len() as u64,
        ) {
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

        #[cfg(target_os = "linux")]
        let uring_enabled = !self.uring_disabled.load(Ordering::Relaxed);
        #[cfg(not(target_os = "linux"))]
        let uring_enabled = false;
        let dispatch_code = crate::generated_low_ir::engram_ssd_dispatch_mode_1296_ir(
            mode == SsdVerifyGatherMode::IoUring,
            n_misses as u64,
            threshold as u64,
            workers as u64,
            self.all_odirect_active(),
            uring_enabled,
        );
        let (io_bytes, peak_in_flight, used_iouring): (u64, usize, bool) =
            if !crate::generated_low_ir::engram_work_count_in_range_1481_ir(dispatch_code, 2) {
                let mut tot = 0u64;
                for (mi, &(shard_idx, row_idx)) in unique_misses.iter().enumerate() {
                    let dst = &mut raw_buf[mi * rb..(mi + 1) * rb];
                    tot += self
                        .io
                        .read_row_into(shard_idx, row_idx, dst, sync_buf.as_mut())?
                        as u64;
                }
                (tot, 1, false)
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

                #[cfg(target_os = "linux")]
                let mut uring_res: Option<Result<(u64, usize), String>> = None;
                #[cfg(target_os = "linux")]
                if crate::generated_low_ir::engram_work_count_in_range_1481_ir(
                    dispatch_code.saturating_sub(1),
                    1,
                ) {
                    let mut ug = self.uring.lock().unwrap();
                    if ug.as_ref().is_none_or(|u| u.qd() != workers) {
                        match linux_iouring::SsdIoUringEngine::new(workers) {
                            Ok(eng) => *ug = Some(eng),
                            Err(_) => {
                                // Fail-closed fallback to persistent sync pread worker pool.
                                self.uring_disabled.store(true, Ordering::Relaxed);
                                *ug = None;
                            }
                        }
                    }
                    if let Some(eng) = ug.as_mut() {
                        let res = eng.execute(
                            &self.io,
                            unique_misses,
                            io_order,
                            &mut raw_buf[..need_raw],
                        );
                        if eng.is_poisoned() {
                            // Issue `#849`: Never reuse a ring whose submission state became
                            // indeterminate after a fatal `io_uring_enter` failure.
                            *ug = None;
                            self.uring_disabled.store(true, Ordering::Relaxed);
                        }
                        uring_res = Some(res);
                    }
                }

                #[cfg(target_os = "linux")]
                if let Some(res) = uring_res {
                    let (bytes, peak_qd) = res?;
                    (bytes, peak_qd, true)
                } else {
                    let pool_w = if mode == SsdVerifyGatherMode::IoUring {
                        DEFAULT_VERIFY_PARALLEL_WORKERS
                    } else {
                        workers.clamp(1, MAX_VERIFY_PARALLEL_WORKERS)
                    };
                    let mut pool_guard = self.pool.lock().unwrap();
                    if pool_guard.as_ref().is_none_or(|p| p.n_workers != pool_w) {
                        *pool_guard = Some(SsdWorkerPool::new(Arc::clone(&self.io), pool_w)?);
                    }
                    let bytes = pool_guard.as_ref().unwrap().execute(
                        unique_misses,
                        io_order,
                        &mut raw_buf[..need_raw],
                    )?;
                    (bytes, pool_w.min(n_misses), false)
                }

                #[cfg(not(target_os = "linux"))]
                {
                    let pool_w = if mode == SsdVerifyGatherMode::IoUring {
                        DEFAULT_VERIFY_PARALLEL_WORKERS
                    } else {
                        workers.clamp(1, MAX_VERIFY_PARALLEL_WORKERS)
                    };
                    let mut pool_guard = self.pool.lock().unwrap();
                    if pool_guard.as_ref().is_none_or(|p| p.n_workers != pool_w) {
                        *pool_guard = Some(SsdWorkerPool::new(Arc::clone(&self.io), pool_w)?);
                    }
                    let bytes = pool_guard.as_ref().unwrap().execute(
                        unique_misses,
                        io_order,
                        &mut raw_buf[..need_raw],
                    )?;
                    (bytes, pool_w.min(n_misses), false)
                }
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
            peak_in_flight,
            used_iouring,
        }))
    }

    /// Enables or disables `#898` async PLE anchor prefetch (default `true`; toggleable for ABBA).
    pub fn set_anchor_prefetch_enabled(&self, enabled: bool) {
        self.anchor_prefetch_enabled
            .store(enabled, Ordering::Relaxed);
        if !enabled {
            self.cancel_anchor_prefetch();
        }
    }

    /// Launches a non-blocking 16-row PLE anchor (`t = 0`) prefetch on `anchor_pool` so NVMe
    /// `O_DIRECT` reads overlap with Solo `DFlash2` GPU drafting (`#898`).
    /// Always drains any stale previous ticket before submitting a new epoch (fail-closed).
    pub fn begin_anchor_prefetch(&self, reqs: &[(usize, usize); 16]) -> Result<u64, String> {
        self.cancel_anchor_prefetch();
        if !self.anchor_prefetch_enabled.load(Ordering::Relaxed) {
            return Ok(0);
        }
        let rb = self.io.row_bytes;
        let epoch = self.anchor_epoch.fetch_add(1, Ordering::Relaxed) + 1;
        let mut buf = Box::new(AnchorPrefetchBuf {
            _epoch: epoch,
            reqs: *reqs,
            unique_misses: Vec::with_capacity(16),
            io_order: Vec::with_capacity(16),
            miss_raw: Vec::new(),
            hit_raw: [[0u8; 256]; 16],
            hit_mask: 0,
            miss_slot: [0u8; 16],
            in_flight: false,
        });

        let mut seen_miss: [(u64, u8); 16] = [(0, 0); 16];
        let mut n_seen = 0usize;
        for (h, &(shard_idx, row_idx)) in reqs.iter().enumerate() {
            if shard_idx >= self.io.shards.len() {
                return Err(format!(
                    "Engram SSD anchor shard_idx {shard_idx} out of bounds"
                ));
            }
            let key = Self::cache_key(shard_idx, row_idx);
            if let Some(&(_, mi)) = seen_miss[..n_seen].iter().find(|&&(k, _)| k == key) {
                buf.miss_slot[h] = mi;
                continue;
            }
            let sidx = Self::stripe_idx(key);
            if self.stripes[sidx]
                .lock()
                .unwrap()
                .get_into(key, &mut buf.hit_raw[h][..rb])
            {
                buf.hit_mask |= 1u16 << h;
            } else {
                let mi = buf.unique_misses.len() as u8;
                buf.unique_misses.push((shard_idx, row_idx));
                buf.miss_slot[h] = mi;
                seen_miss[n_seen] = (key, mi);
                n_seen += 1;
            }
        }

        let n_misses = buf.unique_misses.len();
        if n_misses > 0 {
            buf.miss_raw.resize(n_misses * rb, 0);
            buf.io_order.extend(0..n_misses);
            let io_ref = &self.io;
            let um_ref = &buf.unique_misses;
            buf.io_order.sort_unstable_by_key(|&mi| {
                let (s, r) = um_ref[mi];
                let fidx = io_ref.shard_to_file[s];
                let off = io_ref.shards[s].tensor_file_offset + (r as u64) * (rb as u64);
                (fidx, off)
            });
            let mut ap = self.anchor_pool.lock().unwrap();
            if ap.is_none() {
                *ap = Some(SsdWorkerPool::new(Arc::clone(&self.io), 4)?);
            }
            let pool = ap.as_ref().unwrap();
            // SAFETY: `buf` is heap-boxed and moved into `self.anchor_prefetch`, remaining pinned
            // at its heap address until `finish_async()` drains all workers in
            // `take_and_finish_anchor_prefetch` / `cancel_anchor_prefetch` / `Drop`.
            unsafe {
                pool.start_async(&buf.unique_misses, &buf.io_order, &mut buf.miss_raw);
            }
            buf.in_flight = true;
        }
        *self.anchor_prefetch.lock().unwrap() = Some(buf);
        Ok(epoch)
    }

    /// Drains any pending async anchor prefetch ticket cleanly (called on cancel, reset, or Drop).
    pub fn cancel_anchor_prefetch(&self) {
        let mut slot = self.anchor_prefetch.lock().unwrap();
        if let Some(mut buf) = slot.take() {
            if buf.in_flight {
                let ap = self.anchor_pool.lock().unwrap();
                if let Some(pool) = ap.as_ref() {
                    let _ = pool.finish_async();
                }
                buf.in_flight = false;
            }
        }
    }

    /// Consumes any pending anchor prefetch ticket (always draining workers first) and gathers
    /// all `reqs` into `ple_host` (`#898`), reusing the prefetched 16-row `t = 0` anchor whenever
    /// `reqs[..16]` matches bit-for-bit and running parallel `gather_verify_window_f32` on the tail.
    pub fn gather_verify_window_with_anchor_f32(
        &self,
        reqs: &[(usize, usize)],
        fp8_lut: &[f32; 256],
        ple_host: &mut [f32],
    ) -> Result<VerifyGatherWindowStats, String> {
        let rb = self.io.row_bytes;
        let finished: Option<(Box<AnchorPrefetchBuf>, Result<u64, String>)> = {
            let mut slot = self.anchor_prefetch.lock().unwrap();
            slot.take().map(|mut buf| {
                let res = if buf.in_flight {
                    let ap = self.anchor_pool.lock().unwrap();
                    let r = match ap.as_ref() {
                        Some(pool) => pool.finish_async(),
                        None => Err("anchor_pool missing during finish_async".to_string()),
                    };
                    buf.in_flight = false;
                    r
                } else {
                    Ok(0)
                };
                (buf, res)
            })
        };

        if let Some((buf, Ok(anchor_io_bytes))) = finished {
            // Commit prefetched anchor misses to CLOCK stripes regardless of match so work is preserved.
            let n_misses = buf.unique_misses.len();
            for (mi, &(shard_idx, row_idx)) in buf.unique_misses.iter().enumerate() {
                let key = Self::cache_key(shard_idx, row_idx);
                let sidx = Self::stripe_idx(key);
                let raw_slice = &buf.miss_raw[mi * rb..(mi + 1) * rb];
                self.stripes[sidx].lock().unwrap().insert(key, raw_slice);
            }
            let anchor_hits = buf.hit_mask.count_ones() as usize;
            self.hits.fetch_add(anchor_hits as u64, Ordering::Relaxed);
            self.misses.fetch_add(n_misses as u64, Ordering::Relaxed);

            let key_match = reqs.len() >= crate::generated_spec::ENGRAM_ANCHOR_HEADS_SSOT
                && reqs[..crate::generated_spec::ENGRAM_ANCHOR_HEADS_SSOT] == buf.reqs[..]
                && ple_host.len() >= reqs.len() * 128;
            if crate::generated_low_ir::engram_anchor_reuse_allowed_r2_ir(true, key_match, true) {
                let t0 = std::time::Instant::now();
                for h in 0..16usize {
                    let shard_idx = buf.reqs[h].0;
                    let raw_slice = if (buf.hit_mask & (1u16 << h)) != 0 {
                        &buf.hit_raw[h][..rb]
                    } else {
                        let mi = buf.miss_slot[h] as usize;
                        &buf.miss_raw[mi * rb..(mi + 1) * rb]
                    };
                    self.decode_raw_to_f32(
                        shard_idx,
                        raw_slice,
                        fp8_lut,
                        &mut ple_host[h * 128..(h + 1) * 128],
                    );
                }
                let anchor_ns = t0.elapsed().as_nanos() as u64;
                if reqs.len() == 16 {
                    return Ok(self.record_verify_stats(VerifyGatherWindowStats {
                        logical_refs: 16,
                        hits: anchor_hits,
                        unique_misses: n_misses,
                        io_ops: n_misses,
                        io_bytes: anchor_io_bytes,
                        gather_ns: anchor_ns,
                        peak_in_flight: 4.min(n_misses),
                        used_iouring: false,
                    }));
                }
                let mut tail = self.gather_verify_window_f32(
                    &reqs[16..],
                    fp8_lut,
                    &mut ple_host[16 * 128..reqs.len() * 128],
                )?;
                tail.logical_refs += 16;
                tail.hits += anchor_hits;
                tail.unique_misses += n_misses;
                tail.io_ops += n_misses;
                tail.io_bytes += anchor_io_bytes;
                tail.gather_ns += anchor_ns;
                return Ok(tail);
            }
        }
        self.gather_verify_window_f32(reqs, fp8_lut, ple_host)
    }
}

impl Drop for EngramSsdStore {
    fn drop(&mut self) {
        self.cancel_anchor_prefetch();
    }
}

impl EngramSsdStore {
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
#[path = "engram_ssd_tests.rs"]
mod engram_ssd_tests_host;
