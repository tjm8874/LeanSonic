//! Clean-room Opt-In NVMe Cold Tier + Layer-Ahead `L=1..2` Prefetcher for `BasinKV` (`#1628`).
//!
//! Moves cold historical quantized KV blocks from Host RAM onto 4 KiB-aligned (`O_DIRECT`) NVMe
//! backing files while keeping `SphereIndex`, Sinks, and a strictly bounded `O(1)` hot block cache
//! in Host RAM. A persistent background worker pool asynchronously prefetches layer `l + L`
//! (`L ∈ {1, 2}`) sparse blocks into a disjoint `(L + 1)`-slot staging ring while GPU layers
//! `l .. l + L - 1` execute. Any unprefetched or late block transparently falls back to a
//! synchronous NVMe `pread`, guaranteeing `0-ULP` bit-exact equivalence with synchronous Host RAM
//! `BasinKvHostSlot`.
//!
//! Backed by Lean 4 formal proofs in `spec/LeanSonic/Proofs/BasinKvColdTier1628.lean`:
//! - `basin_cold_default_tier_inert_1628`: default `HostRam` (`0`) leaves default path 100% inert.
//! - `basin_cold_ring_disjoint_1628`: `l1 % (L + 1) ≠ l2 % (L + 1)` for `l1 < l2 ≤ l1 + L`.
//! - `basin_cold_prefetch_or_fallback_sound_1628`: `prefetched ⊇ required ∨ sync_fallback → exact`.
//! - `basin_cold_block_alignment_and_disjoint_1628`: 4 KiB stride & non-overlapping block offsets.
//! - `basin_cold_host_ram_bounded_1628`: `O(1)` resident Host RAM bound independent of context length.
//!
//! Clean-room concept attribution: layer-ahead sparse KV prefetching from NVMe SSD inspired by
//! MiniMax MFlashKV (MIT, Dec 2026); zero external code copied (`CREDITS.md`).

use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::{File, OpenOptions};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Instant;

/// Canonical 4 KiB NVMe `O_DIRECT` sector alignment (`EngramPrefetch.lean` / `BasinKvColdTier1628.lean` SSOT).
pub const BASIN_COLD_O_DIRECT_ALIGN: usize = crate::generated_spec::ENGRAM_O_DIRECT_ALIGN_SSOT;

/// Default bounded Host RAM hot-block cache budget per layer in MiB (`8 MiB/layer` ≈ `126` INT8 blocks, Lean SSOT).
pub const DEFAULT_COLD_RAM_CACHE_MIB: usize =
    crate::generated_spec::BASIN_COLD_DEFAULT_RAM_CACHE_MIB_1633_SSOT;

/// Default layer-ahead prefetch depth `L = 2` when `--basin-kv-tier nvme` is enabled (Lean SSOT).
pub const DEFAULT_COLD_LOOKAHEAD: usize =
    crate::generated_spec::BASIN_COLD_DEFAULT_LOOKAHEAD_1633_SSOT;

/// Default background NVMe prefetch worker threads (`4` for parallel NVMe queue depth, Lean SSOT).
pub const DEFAULT_COLD_IO_THREADS: usize =
    crate::generated_spec::BASIN_COLD_DEFAULT_IO_THREADS_1633_SSOT;

static COLD_FILE_SEQ: AtomicU64 = AtomicU64::new(0);

/// Opt-in storage tier for `BasinKV` historical KV blocks (`#1628`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u64)]
pub enum BasinKvTier {
    /// Default (`0`): keep all historical KV blocks in bounded Host RAM (exact legacy 0-ULP path).
    #[default]
    HostRam = 0,
    /// Opt-in (`1`): persist completed historical KV blocks to 4 KiB-aligned NVMe Cold Tier
    /// with bounded `O(1)` Host RAM cache + `L=1..2` layer-ahead async prefetching.
    NvmeCold = 1,
}

impl BasinKvTier {
    /// Parse CLI / env string into a [`BasinKvTier`].
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "ram" | "host" | "host_ram" | "host-ram" | "off" | "0" => Ok(Self::HostRam),
            "nvme" | "cold" | "ssd" | "nvme_cold" | "nvme-cold" | "1" => Ok(Self::NvmeCold),
            other => Err(format!(
                "invalid --basin-kv-tier `{other}` (expected `ram` or `nvme`)"
            )),
        }
    }

    /// Lean-verified SSOT check: `true` iff opt-in NVMe cold tier is enabled.
    #[inline]
    pub fn is_nvme(self) -> bool {
        crate::generated_low_ir::basin_cold_tier_is_nvme_1628_ir(self as u64)
    }
}

/// RAII 4 KiB-aligned buffer for `O_DIRECT` NVMe block reads and writes (pure `std`, zero leaks).
pub struct AlignedColdBuf {
    ptr: *mut u8,
    layout: Layout,
    len: usize,
}

// SAFETY: `AlignedColdBuf` owns its heap allocation exclusively; no aliased pointers exist.
unsafe impl Send for AlignedColdBuf {}

impl AlignedColdBuf {
    pub fn new(min_bytes: usize) -> Result<Self, String> {
        let len = (crate::generated_low_ir::basin_cold_align_up_4k_1628_ir(min_bytes as u64)
            as usize)
            .max(BASIN_COLD_O_DIRECT_ALIGN);
        let layout = Layout::from_size_align(len, BASIN_COLD_O_DIRECT_ALIGN)
            .map_err(|e| format!("AlignedColdBuf layout error (len={len}): {e}"))?;
        // SAFETY: `len >= 4096 > 0` and `align == 4096` is a valid power of two.
        let ptr = unsafe { alloc_zeroed(layout) };
        if crate::generated_low_ir::basin_cold_nonzero_1633_ir(u64::from(ptr.is_null())) {
            return Err(format!("AlignedColdBuf allocation failed (len={len})"));
        }
        Ok(Self { ptr, layout, len })
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `self.ptr` is valid for `self.len` initialized bytes.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `self.ptr` is exclusively owned and valid for `self.len` bytes.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for AlignedColdBuf {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was allocated by `alloc_zeroed(self.layout)`.
        unsafe { dealloc(self.ptr, self.layout) };
    }
}

/// Fixed per-block byte geometry for 4 KiB-aligned NVMe Cold Tier persistence (`#1628`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColdBlockLayout {
    pub block_size: usize,
    pub n_kv: usize,
    pub head_code_bytes: usize,
    pub k_codes_bytes: usize,
    pub v_codes_bytes: usize,
    pub k_scales_bytes: usize,
    pub v_scales_bytes: usize,
    pub payload_bytes: usize,
    pub record_stride: usize,
}

impl ColdBlockLayout {
    pub fn new(block_size: usize, n_kv: usize, head_code_bytes: usize) -> Self {
        let bs = block_size.max(1);
        let k_codes_bytes = bs * n_kv * head_code_bytes;
        let v_codes_bytes = k_codes_bytes;
        let k_scales_bytes = bs * n_kv * std::mem::size_of::<f32>();
        let v_scales_bytes = k_scales_bytes;
        let payload_bytes = k_codes_bytes + v_codes_bytes + k_scales_bytes + v_scales_bytes;
        let record_stride =
            (crate::generated_low_ir::basin_cold_align_up_4k_1628_ir(payload_bytes as u64)
                as usize)
                .max(BASIN_COLD_O_DIRECT_ALIGN);
        Self {
            block_size: bs,
            n_kv,
            head_code_bytes,
            k_codes_bytes,
            v_codes_bytes,
            k_scales_bytes,
            v_scales_bytes,
            payload_bytes,
            record_stride,
        }
    }

    #[inline]
    pub fn block_file_offset(&self, block_idx: usize) -> u64 {
        crate::generated_low_ir::basin_cold_block_offset_1628_ir(
            block_idx as u64,
            self.record_stride as u64,
        )
    }
}

/// Immutable packed quantized KV block payload (`k_codes || v_codes || k_scales || v_scales`).
#[derive(Clone, Debug)]
pub struct ColdBlockRecord {
    layout: ColdBlockLayout,
    data: Vec<u8>,
}

impl ColdBlockRecord {
    /// Pack raw slice payloads for one complete `block_size`-token block into a compact record.
    pub fn pack(
        layout: ColdBlockLayout,
        k_codes: &[u8],
        v_codes: &[u8],
        k_scales: &[f32],
        v_scales: &[f32],
    ) -> Self {
        debug_assert_eq!(k_codes.len(), layout.k_codes_bytes);
        debug_assert_eq!(v_codes.len(), layout.v_codes_bytes);
        debug_assert_eq!(k_scales.len() * 4, layout.k_scales_bytes);
        debug_assert_eq!(v_scales.len() * 4, layout.v_scales_bytes);
        let mut data = Vec::with_capacity(layout.payload_bytes);
        data.extend_from_slice(k_codes);
        data.extend_from_slice(v_codes);
        for &s in k_scales {
            data.extend_from_slice(&s.to_ne_bytes());
        }
        for &s in v_scales {
            data.extend_from_slice(&s.to_ne_bytes());
        }
        Self { layout, data }
    }

    /// Construct a record from bytes read off NVMe (`bytes.len() >= layout.payload_bytes`).
    #[inline]
    pub fn from_raw_prefix(layout: ColdBlockLayout, bytes: &[u8]) -> Self {
        Self {
            layout,
            data: bytes[..layout.payload_bytes].to_vec(),
        }
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        &self.data
    }

    #[inline]
    pub fn k_code(&self, tok_in_blk: usize, head: usize) -> &[u8] {
        let th = tok_in_blk * self.layout.n_kv + head;
        let off = th * self.layout.head_code_bytes;
        &self.data[off..off + self.layout.head_code_bytes]
    }

    #[inline]
    pub fn v_code(&self, tok_in_blk: usize, head: usize) -> &[u8] {
        let th = tok_in_blk * self.layout.n_kv + head;
        let off = self.layout.k_codes_bytes + th * self.layout.head_code_bytes;
        &self.data[off..off + self.layout.head_code_bytes]
    }

    #[inline]
    pub fn k_scale(&self, tok_in_blk: usize, head: usize) -> f32 {
        let th = tok_in_blk * self.layout.n_kv + head;
        let off = self.layout.k_codes_bytes + self.layout.v_codes_bytes + th * 4;
        f32::from_ne_bytes([
            self.data[off],
            self.data[off + 1],
            self.data[off + 2],
            self.data[off + 3],
        ])
    }

    #[inline]
    pub fn v_scale(&self, tok_in_blk: usize, head: usize) -> f32 {
        let th = tok_in_blk * self.layout.n_kv + head;
        let off = self.layout.k_codes_bytes
            + self.layout.v_codes_bytes
            + self.layout.k_scales_bytes
            + th * 4;
        f32::from_ne_bytes([
            self.data[off],
            self.data[off + 1],
            self.data[off + 2],
            self.data[off + 3],
        ])
    }
}

/// Telemetry counters for `BasinKV` NVMe Cold Tier + Layer-Ahead Prefetcher (`#1628`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BasinKvColdStats {
    pub nvme_blocks_written: u64,
    pub nvme_bytes_written: u64,
    pub prefetch_hits: u64,
    pub ram_cache_hits: u64,
    pub sync_fallbacks: u64,
    pub nvme_read_bytes: u64,
    pub nvme_sync_read_ns: u64,
    pub nvme_prefetch_wait_ns: u64,
    pub direct_io_active: bool,
    pub ram_cache_blocks_resident: usize,
    pub ram_cache_cap_blocks: usize,
}

#[derive(Default)]
struct ColdBackingAtomics {
    nvme_blocks_written: AtomicU64,
    nvme_bytes_written: AtomicU64,
    prefetch_hits: AtomicU64,
    ram_cache_hits: AtomicU64,
    sync_fallbacks: AtomicU64,
    nvme_read_bytes: AtomicU64,
    nvme_sync_read_ns: AtomicU64,
    nvme_prefetch_wait_ns: AtomicU64,
}

/// Open a 4 KiB-aligned NVMe cold-tier backing file (`O_DIRECT` on Linux when supported,
/// graceful buffered fallback on macOS/tmpfs).
fn open_cold_backing_file(path: &Path, want_direct: bool) -> Result<(File, bool), String> {
    #[cfg(target_os = "linux")]
    if want_direct {
        use std::os::unix::fs::OpenOptionsExt;
        #[cfg(target_arch = "aarch64")]
        const O_DIRECT_FLAG: i32 = crate::generated_spec::ENGRAM_O_DIRECT_FLAG_AARCH64_1481_SSOT;
        #[cfg(not(target_arch = "aarch64"))]
        const O_DIRECT_FLAG: i32 = crate::generated_spec::ENGRAM_O_DIRECT_FLAG_X86_64_1481_SSOT;

        if let Ok(file) = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .custom_flags(O_DIRECT_FLAG)
            .open(path)
        {
            // Probe a single 4 KiB aligned write+read to verify filesystem supports O_DIRECT.
            if let Ok(probe) = AlignedColdBuf::new(BASIN_COLD_O_DIRECT_ALIGN) {
                if file.write_all_at(probe.as_slice(), 0).is_ok() {
                    let _ = file.set_len(0);
                    return Ok((file, true));
                }
            }
        }
    }
    let _ = want_direct;
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(path)
        .map_err(|e| format!("open BasinKV NVMe cold file `{}`: {e}", path.display()))?;
    Ok((file, false))
}

/// Resolve the NVMe directory for cold backing files (`explicit > LEANSONIC_BASIN_KV_NVME_DIR > temp_dir`).
pub fn resolve_cold_nvme_dir(explicit: Option<&Path>) -> PathBuf {
    if let Some(p) = explicit {
        return p.to_path_buf();
    }
    if let Ok(env_dir) = std::env::var("LEANSONIC_BASIN_KV_NVME_DIR") {
        let trimmed = env_dir.trim();
        if crate::generated_low_ir::basin_cold_nonzero_1633_ir(trimmed.len() as u64) {
            return PathBuf::from(trimmed);
        }
    }
    std::env::temp_dir()
}

/// Resolve whether Linux `O_DIRECT` should be used (`LEANSONIC_BASIN_KV_DIRECT_IO`, default `true`).
pub fn resolve_cold_direct_io() -> bool {
    std::env::var("LEANSONIC_BASIN_KV_DIRECT_IO")
        .ok()
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true)
}

/// Resolve persistent NVMe prefetch worker count (`LEANSONIC_BASIN_KV_IO_THREADS`, default `4`, clamped `1..=8`).
pub fn resolve_cold_io_threads() -> usize {
    let raw = std::env::var("LEANSONIC_BASIN_KV_IO_THREADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(DEFAULT_COLD_IO_THREADS);
    crate::generated_low_ir::basin_cold_clamp_io_threads_1633_ir(raw as u64) as usize
}

/// Per-layer NVMe Cold Tier backing file + strictly bounded `O(1)` Host RAM hot-block cache (`#1628`).
pub struct BasinKvColdBacking {
    path: PathBuf,
    file: Arc<File>,
    direct_io_active: bool,
    layout: ColdBlockLayout,
    sink_blocks_pinned: usize,
    ram_cache_cap: usize,
    /// Bounded `O(1)` hot-block RAM cache (`len <= ram_cache_cap`).
    ram_cache: HashMap<usize, Arc<ColdBlockRecord>>,
    /// FIFO eviction queue for non-pinned cached blocks.
    evict_order: VecDeque<usize>,
    /// Reusable 4 KiB-aligned scratch buffer for sequential writes & synchronous fallback reads.
    io_buf: Mutex<AlignedColdBuf>,
    stats: Arc<ColdBackingAtomics>,
}

impl BasinKvColdBacking {
    /// Create a new NVMe cold backing store in `nvme_dir` (or `LEANSONIC_BASIN_KV_NVME_DIR` / `temp_dir`).
    pub fn new(
        layout: ColdBlockLayout,
        sink_blocks: usize,
        ram_cache_budget_bytes: usize,
        nvme_dir: Option<&Path>,
    ) -> Result<Self, String> {
        let dir = resolve_cold_nvme_dir(nvme_dir);
        std::fs::create_dir_all(&dir)
            .map_err(|e| format!("create BasinKV NVMe dir `{}`: {e}", dir.display()))?;
        let seq = COLD_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = dir.join(format!(
            "leansonic_basinkv_cold_{}_{}.bin",
            std::process::id(),
            seq
        ));
        let (file, direct_io_active) = open_cold_backing_file(&path, resolve_cold_direct_io())?;
        let ram_cache_cap = crate::generated_low_ir::basin_cold_ram_cache_cap_1628_ir(
            ram_cache_budget_bytes as u64,
            layout.payload_bytes as u64,
        ) as usize;
        let sink_blocks_pinned = sink_blocks.min(ram_cache_cap);
        let io_buf = AlignedColdBuf::new(layout.record_stride)?;
        Ok(Self {
            path,
            file: Arc::new(file),
            direct_io_active,
            layout,
            sink_blocks_pinned,
            ram_cache_cap,
            ram_cache: HashMap::with_capacity(ram_cache_cap.min(256)),
            evict_order: VecDeque::with_capacity(ram_cache_cap.min(256)),
            io_buf: Mutex::new(io_buf),
            stats: Arc::new(ColdBackingAtomics::default()),
        })
    }

    #[inline]
    pub fn layout(&self) -> ColdBlockLayout {
        self.layout
    }

    #[inline]
    pub fn file_handle(&self) -> Arc<File> {
        Arc::clone(&self.file)
    }

    #[inline]
    pub fn direct_io_active(&self) -> bool {
        self.direct_io_active
    }

    #[inline]
    pub fn path(&self) -> &Path {
        &self.path
    }

    #[inline]
    pub fn ram_cache_cap(&self) -> usize {
        self.ram_cache_cap
    }

    #[inline]
    pub fn ram_cache_blocks_resident(&self) -> usize {
        self.ram_cache.len()
    }

    /// Current resident Host RAM bytes used by this layer's bounded hot-block cache (`O(1)`).
    #[inline]
    pub fn ram_cache_bytes(&self) -> usize {
        self.ram_cache.len() * self.layout.payload_bytes
    }

    /// Check whether `block_idx` is currently resident in the bounded Host RAM hot-block cache.
    #[inline]
    pub fn is_cached_in_ram(&self, block_idx: usize) -> bool {
        self.ram_cache.contains_key(&block_idx)
    }

    /// Lookup `block_idx` in the bounded Host RAM cache (recording a `ram_cache_hits` increment on hit).
    #[inline]
    pub fn get_ram_cached(&self, block_idx: usize) -> Option<Arc<ColdBlockRecord>> {
        let rec = self.ram_cache.get(&block_idx).map(Arc::clone);
        if crate::generated_low_ir::basin_cold_nonzero_1633_ir(u64::from(rec.is_some())) {
            self.stats.ram_cache_hits.fetch_add(1, Ordering::Relaxed);
        }
        rec
    }

    /// Record a completed prefetch hit on this layer's telemetry.
    #[inline]
    pub fn record_prefetch_hit(&self) {
        self.stats.prefetch_hits.fetch_add(1, Ordering::Relaxed);
    }

    /// Record prefetch wait nanoseconds on this layer's telemetry.
    #[inline]
    pub fn record_prefetch_wait_ns(&self, ns: u64) {
        self.stats
            .nvme_prefetch_wait_ns
            .fetch_add(ns, Ordering::Relaxed);
    }

    /// Persist a completed block at its exact 4 KiB-aligned NVMe file offset and update the
    /// bounded `O(1)` Host RAM cache (evicting oldest non-sink blocks above `ram_cache_cap`).
    pub fn write_block(&mut self, block_idx: usize, rec: ColdBlockRecord) -> Result<(), String> {
        let off = self.layout.block_file_offset(block_idx);
        {
            let mut buf = self
                .io_buf
                .lock()
                .map_err(|_| "BasinKvColdBacking io_buf lock poisoned".to_string())?;
            let slice = buf.as_mut_slice();
            let raw = rec.as_bytes();
            slice[..raw.len()].copy_from_slice(raw);
            if crate::generated_low_ir::basin_cold_needs_pad_1633_ir(
                raw.len() as u64,
                self.layout.record_stride as u64,
            ) {
                slice[raw.len()..self.layout.record_stride].fill(0);
            }
            self.file
                .write_all_at(&slice[..self.layout.record_stride], off)
                .map_err(|e| {
                    format!(
                        "BasinKV NVMe write_block(block={block_idx}, off={off}, stride={}): {e}",
                        self.layout.record_stride
                    )
                })?;
        }
        self.stats
            .nvme_blocks_written
            .fetch_add(1, Ordering::Relaxed);
        self.stats
            .nvme_bytes_written
            .fetch_add(self.layout.record_stride as u64, Ordering::Relaxed);

        if crate::generated_low_ir::basin_cold_ram_cache_enabled_1633_ir(self.ram_cache_cap as u64)
        {
            let arc_rec = Arc::new(rec);
            if let std::collections::hash_map::Entry::Occupied(mut e) =
                self.ram_cache.entry(block_idx)
            {
                e.insert(arc_rec);
            } else {
                while crate::generated_low_ir::basin_cold_ram_cache_full_1633_ir(
                    self.ram_cache.len() as u64,
                    self.ram_cache_cap as u64,
                ) {
                    if let Some(evict_blk) = self.evict_order.pop_front() {
                        self.ram_cache.remove(&evict_blk);
                    } else {
                        break;
                    }
                }
                if crate::generated_low_ir::basin_cold_ram_cache_has_room_1633_ir(
                    self.ram_cache.len() as u64,
                    self.ram_cache_cap as u64,
                ) {
                    self.ram_cache.insert(block_idx, arc_rec);
                    if crate::generated_low_ir::basin_cold_block_evictable_1633_ir(
                        block_idx as u64,
                        self.sink_blocks_pinned as u64,
                    ) {
                        self.evict_order.push_back(block_idx);
                    }
                }
            }
        }
        Ok(())
    }

    /// Synchronous 4 KiB-aligned NVMe `pread` fallback (`0-ULP` soundness guarantee).
    pub fn read_block_sync(&self, block_idx: usize) -> Result<Arc<ColdBlockRecord>, String> {
        let t0 = Instant::now();
        let off = self.layout.block_file_offset(block_idx);
        let rec = {
            let mut buf = self
                .io_buf
                .lock()
                .map_err(|_| "BasinKvColdBacking io_buf lock poisoned".to_string())?;
            let slice = &mut buf.as_mut_slice()[..self.layout.record_stride];
            self.file.read_exact_at(slice, off).map_err(|e| {
                format!(
                    "BasinKV NVMe sync pread(block={block_idx}, off={off}, stride={}): {e}",
                    self.layout.record_stride
                )
            })?;
            Arc::new(ColdBlockRecord::from_raw_prefix(self.layout, slice))
        };
        let elapsed = t0.elapsed().as_nanos() as u64;
        self.stats.sync_fallbacks.fetch_add(1, Ordering::Relaxed);
        self.stats
            .nvme_read_bytes
            .fetch_add(self.layout.record_stride as u64, Ordering::Relaxed);
        self.stats
            .nvme_sync_read_ns
            .fetch_add(elapsed, Ordering::Relaxed);
        Ok(rec)
    }

    /// Reset all cached blocks and truncate the NVMe backing file back to 0 bytes.
    pub fn reset(&mut self) {
        self.ram_cache.clear();
        self.evict_order.clear();
        let _ = self.file.set_len(0);
    }

    /// Snapshot current cold-tier telemetry.
    pub fn stats(&self) -> BasinKvColdStats {
        BasinKvColdStats {
            nvme_blocks_written: self.stats.nvme_blocks_written.load(Ordering::Relaxed),
            nvme_bytes_written: self.stats.nvme_bytes_written.load(Ordering::Relaxed),
            prefetch_hits: self.stats.prefetch_hits.load(Ordering::Relaxed),
            ram_cache_hits: self.stats.ram_cache_hits.load(Ordering::Relaxed),
            sync_fallbacks: self.stats.sync_fallbacks.load(Ordering::Relaxed),
            nvme_read_bytes: self.stats.nvme_read_bytes.load(Ordering::Relaxed),
            nvme_sync_read_ns: self.stats.nvme_sync_read_ns.load(Ordering::Relaxed),
            nvme_prefetch_wait_ns: self.stats.nvme_prefetch_wait_ns.load(Ordering::Relaxed),
            direct_io_active: self.direct_io_active,
            ram_cache_blocks_resident: self.ram_cache.len(),
            ram_cache_cap_blocks: self.ram_cache_cap,
        }
    }
}

impl Drop for BasinKvColdBacking {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

// ============================================================================
// Persistent Multi-Worker Layer-Ahead Prefetch Coordinator (`L ∈ {0, 1, 2}`)
// ============================================================================

struct RingSlotInner {
    generation: u64,
    layer_idx: usize,
    pending_chunks: usize,
    blocks: HashMap<usize, Arc<ColdBlockRecord>>,
}

struct RingSlotState {
    inner: Mutex<RingSlotInner>,
    ready_cv: Condvar,
}

impl RingSlotState {
    fn new() -> Self {
        Self {
            inner: Mutex::new(RingSlotInner {
                generation: 0,
                layer_idx: usize::MAX,
                pending_chunks: 0,
                blocks: HashMap::new(),
            }),
            ready_cv: Condvar::new(),
        }
    }
}

struct PrefetchChunkJob {
    slot: Arc<RingSlotState>,
    generation: u64,
    file: Arc<File>,
    layout: ColdBlockLayout,
    block_ids: Vec<usize>,
    read_bytes_counter: Arc<AtomicU64>,
}

struct WorkerQueueState {
    jobs: VecDeque<PrefetchChunkJob>,
    shutdown: bool,
}

/// Asynchronous NVMe layer-ahead prefetch pool with a Lean-proven disjoint `(L + 1)`-slot
/// staging ring (`BasinKvColdTier1628.lean`).
pub struct BasinKvPrefetchCoordinator {
    lookahead: usize,
    ring_slots: usize,
    n_workers: usize,
    slots: Vec<Arc<RingSlotState>>,
    queue: Arc<(Mutex<WorkerQueueState>, Condvar)>,
    workers: Vec<JoinHandle<()>>,
    gen_counter: AtomicU64,
    prefetch_issued_layers: AtomicU64,
    prefetch_blocks_requested: AtomicU64,
    prefetch_nvme_read_bytes: Arc<AtomicU64>,
}

impl BasinKvPrefetchCoordinator {
    /// Construct a prefetch coordinator for lookahead depth `L` (clamped into `0..=2`) and
    /// `n_workers` persistent background I/O threads.
    pub fn new(lookahead: usize, n_workers: usize) -> Self {
        let clamped_l =
            crate::generated_low_ir::basin_cold_clamp_lookahead_1628_ir(lookahead as u64) as usize;
        let ring_slots =
            crate::generated_low_ir::basin_cold_ring_slots_1628_ir(clamped_l as u64) as usize;
        let n_workers =
            crate::generated_low_ir::basin_cold_clamp_io_threads_1633_ir(n_workers as u64) as usize;
        let slots = (0..ring_slots)
            .map(|_| Arc::new(RingSlotState::new()))
            .collect();
        let queue = Arc::new((
            Mutex::new(WorkerQueueState {
                jobs: VecDeque::new(),
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let mut workers = Vec::with_capacity(n_workers);
        for _ in 0..n_workers {
            let q = Arc::clone(&queue);
            workers.push(thread::spawn(move || {
                let mut local_buf: Option<AlignedColdBuf> = None;
                loop {
                    let job = {
                        let (lock, cv) = &*q;
                        let mut guard = match lock.lock() {
                            Ok(g) => g,
                            Err(_) => return,
                        };
                        while crate::generated_low_ir::basin_cold_eq_u64_1633_ir(
                            guard.jobs.len() as u64,
                            0,
                        ) && !guard.shutdown
                        {
                            guard = match cv.wait(guard) {
                                Ok(g) => g,
                                Err(_) => return,
                            };
                        }
                        if guard.shutdown
                            && crate::generated_low_ir::basin_cold_eq_u64_1633_ir(
                                guard.jobs.len() as u64,
                                0,
                            )
                        {
                            return;
                        }
                        guard.jobs.pop_front()
                    };
                    let Some(job) = job else {
                        continue;
                    };
                    // Ensure thread-local 4 KiB-aligned buffer covers `job.layout.record_stride`.
                    let cur_buf_len = local_buf.as_ref().map_or(0, |b| b.as_slice().len());
                    if crate::generated_low_ir::basin_cold_buf_too_small_1633_ir(
                        cur_buf_len as u64,
                        job.layout.record_stride as u64,
                    ) {
                        local_buf = AlignedColdBuf::new(job.layout.record_stride).ok();
                    }
                    let mut fetched: Vec<(usize, Arc<ColdBlockRecord>)> =
                        Vec::with_capacity(job.block_ids.len());
                    if let Some(ref mut abuf) = local_buf {
                        let slice = &mut abuf.as_mut_slice()[..job.layout.record_stride];
                        for &blk in &job.block_ids {
                            let off = job.layout.block_file_offset(blk);
                            if job.file.read_exact_at(slice, off).is_ok() {
                                job.read_bytes_counter
                                    .fetch_add(job.layout.record_stride as u64, Ordering::Relaxed);
                                fetched.push((
                                    blk,
                                    Arc::new(ColdBlockRecord::from_raw_prefix(job.layout, slice)),
                                ));
                            }
                        }
                    }
                    if let Ok(mut sg) = job.slot.inner.lock() {
                        if crate::generated_low_ir::basin_cold_eq_u64_1633_ir(
                            sg.generation,
                            job.generation,
                        ) {
                            for (blk, rec) in fetched {
                                sg.blocks.insert(blk, rec);
                            }
                            sg.pending_chunks = sg.pending_chunks.saturating_sub(1);
                            if crate::generated_low_ir::basin_cold_eq_u64_1633_ir(
                                sg.pending_chunks as u64,
                                0,
                            ) {
                                job.slot.ready_cv.notify_all();
                            }
                        }
                    };
                }
            }));
        }
        Self {
            lookahead: clamped_l,
            ring_slots,
            n_workers,
            slots,
            queue,
            workers,
            gen_counter: AtomicU64::new(1),
            prefetch_issued_layers: AtomicU64::new(0),
            prefetch_blocks_requested: AtomicU64::new(0),
            prefetch_nvme_read_bytes: Arc::new(AtomicU64::new(0)),
        }
    }

    #[inline]
    pub fn lookahead(&self) -> usize {
        self.lookahead
    }

    #[inline]
    pub fn ring_slots(&self) -> usize {
        self.ring_slots
    }

    /// Compute the Lean-verified layer-ahead prefetch target (`cur + L` or `None` if out of range).
    #[inline]
    pub fn prefetch_target_layer(&self, cur_layer: usize, total_layers: usize) -> Option<usize> {
        if !crate::generated_low_ir::basin_cold_nonzero_1633_ir(self.lookahead as u64) {
            return None;
        }
        let t = crate::generated_low_ir::basin_cold_prefetch_target_1628_ir(
            cur_layer as u64,
            self.lookahead as u64,
            total_layers as u64,
        ) as usize;
        if crate::generated_low_ir::basin_cold_target_in_bounds_1633_ir(
            t as u64,
            total_layers as u64,
        ) {
            Some(t)
        } else {
            None
        }
    }

    /// Enqueue asynchronous parallel NVMe reads for `block_ids` belonging to `target_layer`
    /// into its disjoint staging ring slot `target_layer % (L + 1)`. Returns immediately.
    pub fn enqueue_layer_prefetch(
        &self,
        target_layer: usize,
        backing: &BasinKvColdBacking,
        block_ids: &[usize],
    ) {
        let mut unique: Vec<usize> = Vec::with_capacity(block_ids.len());
        let mut seen = HashSet::with_capacity(block_ids.len());
        for &b in block_ids {
            if !backing.is_cached_in_ram(b) && seen.insert(b) {
                unique.push(b);
            }
        }
        let slot_idx = crate::generated_low_ir::basin_cold_ring_slot_1628_ir(
            target_layer as u64,
            self.ring_slots as u64,
        ) as usize;
        let slot = Arc::clone(&self.slots[slot_idx]);
        let generation = self.gen_counter.fetch_add(1, Ordering::Relaxed);
        if crate::generated_low_ir::basin_cold_eq_u64_1633_ir(unique.len() as u64, 0) {
            if let Ok(mut sg) = slot.inner.lock() {
                sg.generation = generation;
                sg.layer_idx = target_layer;
                sg.pending_chunks = 0;
                sg.blocks.clear();
                slot.ready_cv.notify_all();
            }
            return;
        }
        // Split across worker pool so NVMe queue depth scales with `n_workers`.
        let n_chunks = self.n_workers.min(unique.len());
        let chunk_sz = unique.len().div_ceil(n_chunks);
        let chunks: Vec<Vec<usize>> = unique.chunks(chunk_sz).map(|c| c.to_vec()).collect();
        let actual_chunks = chunks.len();

        if let Ok(mut sg) = slot.inner.lock() {
            sg.generation = generation;
            sg.layer_idx = target_layer;
            sg.pending_chunks = actual_chunks;
            sg.blocks.clear();
        }
        self.prefetch_issued_layers.fetch_add(1, Ordering::Relaxed);
        self.prefetch_blocks_requested
            .fetch_add(unique.len() as u64, Ordering::Relaxed);

        let file = backing.file_handle();
        let layout = backing.layout();
        let (lock, cv) = &*self.queue;
        if let Ok(mut qg) = lock.lock() {
            for chunk in chunks {
                qg.jobs.push_back(PrefetchChunkJob {
                    slot: Arc::clone(&slot),
                    generation,
                    file: Arc::clone(&file),
                    layout,
                    block_ids: chunk,
                    read_bytes_counter: Arc::clone(&self.prefetch_nvme_read_bytes),
                });
            }
            cv.notify_all();
        }
    }

    /// Consume prefetched blocks for `layer_idx` from its disjoint staging ring slot.
    ///
    /// When `wait_if_in_flight` is `true`, joins any still-running prefetch chunks for `layer_idx`
    /// and returns `(prefetched_map, wait_ns)`. When `false`, takes only already-completed blocks
    /// immediately (caller falls back synchronously for any missing blocks, guaranteeing `0-ULP`).
    pub fn take_layer_prefetch(
        &self,
        layer_idx: usize,
        wait_if_in_flight: bool,
    ) -> (HashMap<usize, Arc<ColdBlockRecord>>, u64) {
        let slot_idx = crate::generated_low_ir::basin_cold_ring_slot_1628_ir(
            layer_idx as u64,
            self.ring_slots as u64,
        ) as usize;
        let slot = &self.slots[slot_idx];
        let t0 = Instant::now();
        let Ok(mut sg) = slot.inner.lock() else {
            return (HashMap::new(), 0);
        };
        if !crate::generated_low_ir::basin_cold_eq_u64_1633_ir(
            sg.layer_idx as u64,
            layer_idx as u64,
        ) {
            return (HashMap::new(), 0);
        }
        let mut wait_ns = 0u64;
        if crate::generated_low_ir::basin_cold_should_wait_1633_ir(
            u64::from(wait_if_in_flight),
            sg.pending_chunks as u64,
        ) {
            let expected_gen = sg.generation;
            while crate::generated_low_ir::basin_cold_eq_u64_1633_ir(sg.generation, expected_gen)
                && crate::generated_low_ir::basin_cold_nonzero_1633_ir(sg.pending_chunks as u64)
            {
                sg = match slot.ready_cv.wait(sg) {
                    Ok(g) => g,
                    Err(_) => return (HashMap::new(), 0),
                };
            }
            wait_ns = t0.elapsed().as_nanos() as u64;
        }
        if !crate::generated_low_ir::basin_cold_eq_u64_1633_ir(
            sg.layer_idx as u64,
            layer_idx as u64,
        ) {
            return (HashMap::new(), wait_ns);
        }
        let blocks = std::mem::take(&mut sg.blocks);
        sg.layer_idx = usize::MAX;
        (blocks, wait_ns)
    }

    /// Invalidate all staging ring slots (e.g. on sequence reset).
    pub fn reset(&self) {
        for slot in &self.slots {
            if let Ok(mut sg) = slot.inner.lock() {
                sg.generation = self.gen_counter.fetch_add(1, Ordering::Relaxed);
                sg.layer_idx = usize::MAX;
                sg.pending_chunks = 0;
                sg.blocks.clear();
                slot.ready_cv.notify_all();
            }
        }
    }

    #[inline]
    pub fn prefetch_issued_layers(&self) -> u64 {
        self.prefetch_issued_layers.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn prefetch_blocks_requested(&self) -> u64 {
        self.prefetch_blocks_requested.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn prefetch_nvme_read_bytes(&self) -> u64 {
        self.prefetch_nvme_read_bytes.load(Ordering::Relaxed)
    }
}

impl Drop for BasinKvPrefetchCoordinator {
    fn drop(&mut self) {
        let (lock, cv) = &*self.queue;
        if let Ok(mut qg) = lock.lock() {
            qg.shutdown = true;
            cv.notify_all();
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}
