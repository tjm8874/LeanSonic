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
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

/// Canonical 4 KiB NVMe / Linux `O_DIRECT` sector alignment.
pub const O_DIRECT_ALIGN: usize = 4096;

/// Default bounded hot-row cache budget in MiB (`--engram-ssd-cache-mib`, default `256 MiB`).
pub const DEFAULT_ENGRAM_SSD_CACHE_MIB: usize = 256;

/// Configuration for `--engram-ssd` / `LEANSONIC_ENGRAM_SSD`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EngramSsdConfig {
    pub enabled: bool,
    pub cache_mib: usize,
    pub io_threads: usize,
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
        Self {
            enabled,
            cache_mib,
            io_threads: 8,
        }
    }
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
    fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.layout.size()) }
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
pub struct EngramSsdStore {
    files: Vec<OpenShardFile>,
    shard_to_file: Vec<usize>,
    shards: Vec<EngramShardSpec>,
    row_bytes: usize,
    stripes: Vec<Mutex<CacheStripe>>,
    cache_budget_bytes: usize,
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

        Ok(Self {
            files,
            shard_to_file,
            shards,
            row_bytes,
            stripes,
            cache_budget_bytes,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        })
    }

    #[inline]
    pub fn any_odirect_active(&self) -> bool {
        self.files.iter().any(|f| f.odirect)
    }

    #[inline]
    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    #[inline]
    pub fn cache_budget_bytes(&self) -> usize {
        self.cache_budget_bytes
    }

    #[inline]
    pub fn is_fp8(&self, shard_idx: usize) -> bool {
        self.shards[shard_idx].is_fp8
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
        let sp = &self.shards[shard_idx];
        let rel_off = (row_idx as u64)
            .checked_mul(self.row_bytes as u64)
            .ok_or("Engram SSD row offset overflow")?;
        if rel_off + (self.row_bytes as u64) > sp.tensor_byte_len {
            return Err(format!(
                "Engram SSD row {row_idx} out of bounds for shard {shard_idx}"
            ));
        }
        let abs_off = sp.tensor_file_offset + rel_off;
        let f = &self.files[self.shard_to_file[shard_idx]];

        if f.odirect {
            let (aligned_off, aligned_len, delta) = align_4k_range(abs_off, self.row_bytes);
            let mut buf =
                AlignedBuf4K::new(aligned_len).map_err(|e| format!("AlignedBuf4K: {e}"))?;
            let n = f
                .file
                .read_at(buf.as_mut_slice(), aligned_off)
                .map_err(|e| {
                    format!("O_DIRECT pread(off={aligned_off}, len={aligned_len}): {e}")
                })?;
            if n < delta + self.row_bytes {
                return Err(format!(
                    "short O_DIRECT pread: got {n}, need {}",
                    delta + self.row_bytes
                ));
            }
            dst.copy_from_slice(&buf.as_slice()[delta..delta + self.row_bytes]);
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
        }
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
        debug_assert_eq!(dst.len(), self.row_bytes);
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
                let fidx = self.shard_to_file[shard_idx];
                let abs_off = self.shards[shard_idx].tensor_file_offset
                    + (row_idx as u64) * (self.row_bytes as u64);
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
                    let mut tmp = vec![0u8; self.row_bytes];
                    for &(_, _, shard_idx, row_idx) in chunk {
                        if err_ref.lock().unwrap().is_some() {
                            return;
                        }
                        match self.read_row_from_disk(shard_idx, row_idx, &mut tmp) {
                            Ok(()) => {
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
}
