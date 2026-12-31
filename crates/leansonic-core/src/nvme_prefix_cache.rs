//! Content-Addressed Block-Hash Chained NVMe Persistent Prefix Cache &
//! Partial / Conversation-Fork Restore (`0-ULP`, Issue #455).
//!
//! # Formal Correspondence (`spec/LeanSonic/Proofs/HadamardKvStickySlot.lean`)
//! - `compute_block_hash_chain`: `H(k) = SHA256(H(k-1) || block_k)` (`block_hash_chain_prefix_necessity`).
//! - `NvmePrefixCache::store` / `gc_to_budget`: reference-counted 1 MiB content-addressed segments
//!   with deterministic LRU manifest eviction (`disk_cache_admit_preserves_budget`, `disk_cache_gc_preserves_budget`).
//! - `NvmePrefixCache::restore_longest_prefix`: full SHA-256 verification of every loaded segment,
//!   returning `Ok(None)` on any missing/corrupted byte (`corrupt_segment_safe_fallback`).
//!
//! Design attribution: Clean-room pure-Rust implementation (zero external crates, reusing
//! `crate::sha256::sha256_hex`), inspired by `Niko1221/Strata` (MIT License, #7648 / #7659 / #7661)
//! and `zellige-ai/basinkv` (Apache-2.0 License, `OKVP1`).

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

#[cfg(any(target_os = "linux", target_os = "macos"))]
use crate::sha256::Sha256Incremental;
use crate::sha256::{
    sha256_ascii_hex_with_backend, sha256_hex, sha256_hex_with_backend, Sha256Backend,
};

/// Default token block granularity (`B = 1024` tokens) for `O(L / B)` block-hash chain indexing.
pub const DEFAULT_BLOCK_TOKENS: usize = crate::generated_spec::NVME_DEFAULT_BLOCK_TOKENS_SSOT;

/// Content-addressed NVMe segment size (`1 MiB`).
pub const SEGMENT_BYTES: usize = crate::generated_spec::NVME_SEGMENT_BYTES_SSOT;

/// Linux `statfs::f_type` magic for `tmpfs` (`TMPFS_MAGIC`; #683).
pub const TMPFS_MAGIC: i64 = crate::generated_spec::NVME_TMPFS_MAGIC_SSOT;

/// Linux `statfs::f_type` magic for `ramfs` (`RAMFS_MAGIC`; #683).
pub const RAMFS_MAGIC: i64 = crate::generated_spec::NVME_RAMFS_MAGIC_SSOT;

/// Private Unix directory mode (`0o700`, owner-only `rwx------`; #1503, `tessera#4481`).
pub const NVME_CACHE_DIR_MODE: u32 = crate::generated_spec::NVME_CACHE_DIR_MODE_SSOT;

/// Private Unix file mode (`0o600`, owner-only `rw-------`; #1503, `tessera#4481`).
pub const NVME_CACHE_FILE_MODE: u32 = crate::generated_spec::NVME_CACHE_FILE_MODE_SSOT;

/// Creates `dir` and any missing parent directories with private Unix mode `0o700`
/// without altering permissions of already-existing ancestor directories (`#1503`).
fn create_dir_all_private_0700(dir: &Path) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        let mut missing = Vec::new();
        let mut cur = dir;
        while !cur.exists() {
            missing.push(cur.to_path_buf());
            let Some(parent) = cur.parent() else {
                break;
            };
            if parent == cur || parent.as_os_str().is_empty() {
                break;
            }
            cur = parent;
        }
        let mut builder = fs::DirBuilder::new();
        builder.mode(NVME_CACHE_DIR_MODE);
        for p in missing.into_iter().rev() {
            match builder.create(&p) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && p.is_dir() => {}
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }
    #[cfg(not(unix))]
    {
        fs::create_dir_all(dir)
    }
}

/// Creates or truncates a file with private Unix mode `0o600` (`#1503`).
fn create_file_private_0600(path: &Path) -> std::io::Result<fs::File> {
    let mut opts = fs::OpenOptions::new();
    opts.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(NVME_CACHE_FILE_MODE);
    }
    opts.open(path)
}

/// Atomically writes `data` into a private `0o600` file (`#1503`).
fn write_file_private_0600(path: &Path, data: impl AsRef<[u8]>) -> std::io::Result<()> {
    let mut f = create_file_private_0600(path)?;
    f.write_all(data.as_ref())
}

/// Returns `true` when `f_type` identifies a volatile RAM-backed filesystem (`tmpfs` / `ramfs`; #683, #1022).
#[inline]
pub const fn is_volatile_ram_fs_type(f_type: i64) -> bool {
    crate::generated_low_ir::nvme_is_volatile_ram_fs_type_1022_ir(f_type as u64)
}

/// Fail-closed validation of a backing filesystem `f_type` for `NvmePrefixCache` (#683, #1022).
/// Rejects `tmpfs` / `ramfs` unless `allow_volatile_fs == true` so container RAM is never
/// silently double-consumed by disk-tier cache writes.
pub fn validate_backing_fs_type(f_type: i64, allow_volatile_fs: bool) -> Result<(), String> {
    if !crate::generated_low_ir::nvme_backing_fs_allowed_1022_ir(f_type as u64, allow_volatile_fs) {
        let kind = if f_type == TMPFS_MAGIC {
            "tmpfs"
        } else {
            "ramfs"
        };
        return Err(format!(
            "NvmePrefixCache refused to open on volatile RAM-backed filesystem ({kind}, f_type=0x{f_type:x}); mount persistent storage or pass allow_volatile_fs=true"
        ));
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn probe_linux_statfs_type(path: &Path) -> Option<i64> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;

    // Walk up to the nearest existing ancestor so we can inspect the mount before `create_dir_all`.
    let mut cur = path;
    while !cur.exists() {
        cur = cur.parent()?;
    }
    let c_path = CString::new(cur.as_os_str().as_bytes()).ok()?;

    unsafe extern "C" {
        fn statfs(path: *const std::ffi::c_char, buf: *mut i64) -> i32;
    }

    // `f_type` is the first `c_long` (`i64` on 64-bit Linux) field of `struct statfs`.
    // Allocate a 256-byte zeroed buffer (>= `sizeof(struct statfs)` on all Linux 64-bit ABIs).
    let mut buf = [0i64; 32];
    let rc = unsafe { statfs(c_path.as_ptr(), buf.as_mut_ptr()) };
    if rc == 0 {
        Some(buf[0])
    } else {
        None
    }
}

#[cfg(not(target_os = "linux"))]
fn probe_linux_statfs_type(_path: &Path) -> Option<i64> {
    None
}

fn check_backing_fs_not_volatile(root: &Path, allow_volatile_fs: bool) -> Result<(), String> {
    if let Some(f_type) = probe_linux_statfs_type(root) {
        validate_backing_fs_type(f_type, allow_volatile_fs)?;
    }
    Ok(())
}

/// Model/runtime provenance bound into the root seed `H(-1)` of every block-hash chain.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixCacheScope {
    pub model_sha: String,
    pub quant_mode: String,
    pub loop_passes: u8,
}

impl PrefixCacheScope {
    pub fn new(
        model_sha: impl Into<String>,
        quant_mode: impl Into<String>,
        loop_passes: u8,
    ) -> Self {
        Self {
            model_sha: model_sha.into(),
            quant_mode: quant_mode.into(),
            loop_passes,
        }
    }

    fn seed_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(self.model_sha.len() + self.quant_mode.len() + 32);
        buf.extend_from_slice(b"LEANSONIC-NVME-PREFIX-V1|");
        buf.extend_from_slice(self.model_sha.as_bytes());
        buf.push(b'|');
        buf.extend_from_slice(self.quant_mode.as_bytes());
        buf.push(b'|');
        buf.push(self.loop_passes);
        buf
    }
}

/// Compute the chained SHA-256 block hashes `H(0), H(1), ..., H(m-1)` where `m = tokens.len() / block_tokens`.
/// `H(k) = SHA256(H(k-1) || block_k_le_bytes)`.
pub fn compute_block_hash_chain(
    scope: &PrefixCacheScope,
    tokens: &[u32],
    block_tokens: usize,
) -> Vec<String> {
    let blk = block_tokens.max(1);
    let n_blocks = tokens.len() / blk;
    let mut chain = Vec::with_capacity(n_blocks);
    let mut prev_hash = sha256_hex(&scope.seed_bytes());
    let mut scratch = Vec::with_capacity(64 + blk * 4);
    for b in 0..n_blocks {
        scratch.clear();
        scratch.extend_from_slice(prev_hash.as_bytes());
        for &tok in &tokens[b * blk..(b + 1) * blk] {
            scratch.extend_from_slice(&tok.to_le_bytes());
        }
        prev_hash = sha256_hex(&scratch);
        chain.push(prev_hash.clone());
    }
    chain
}

/// Segment reference inside a manifest (`<sha256>:<byte_len>`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SegmentRef {
    pub sha256: String,
    pub byte_len: usize,
}

/// Eviction policy for `NvmePrefixCache` and `StreamingDiskParkStore` (`#1131`, `basalt#3040`
/// clean-room design backed by Lean 4 `disk_victim_better_1131_ir`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiskEvictionMode {
    /// Cost-aware, reuse-weighted eviction with anti-starvation stale tier (default, `#1131`).
    Value,
    /// Legacy pure-LRU eviction (preserved for explicit A/B & Red→Green comparisons).
    Lru,
}

/// Exact integer metadata tuple consumed by Lean 4 `disk_victim_better_1131_ir` (`#1131`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DiskEvictCandidate1131 {
    pub reuse_count: u64,
    pub token_len: u64,
    pub total_mib: u64,
    pub last_used_tick: u64,
    pub session_id: u64,
}

/// Deterministic victim index selector backed 1-to-1 by Lean 4 `disk_victim_better_1131_ir` (`#1131`).
pub fn select_disk_evict_victim_idx_1131(
    now_tick: u64,
    max_idle_age: u64,
    candidates: &[DiskEvictCandidate1131],
) -> Option<usize> {
    let mut best_idx = 0usize;
    let first = *candidates.first()?;
    let mut best = first;
    for (idx, &cand) in candidates.iter().enumerate().skip(1) {
        if crate::generated_low_ir::disk_victim_better_1131_ir(
            now_tick,
            max_idle_age,
            cand.reuse_count,
            cand.token_len,
            cand.total_mib,
            cand.last_used_tick,
            cand.session_id,
            best.reuse_count,
            best.token_len,
            best.total_mib,
            best.last_used_tick,
            best.session_id,
        ) {
            best_idx = idx;
            best = cand;
        }
    }
    Some(best_idx)
}

#[inline]
fn bytes_to_mib_floor1(total_bytes: usize) -> u64 {
    ((total_bytes / (1024 * 1024)) as u64).max(1)
}

#[inline]
fn chain_hash_tiebreak_id(chain_hash: &str) -> u64 {
    let hex_prefix = chain_hash.get(..16).unwrap_or(chain_hash);
    u64::from_str_radix(hex_prefix, 16).unwrap_or(0)
}

/// Persisted manifest describing one cached prefix boundary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixManifest {
    pub chain_hash: String,
    pub model_sha: String,
    pub quant_mode: String,
    pub loop_passes: u8,
    pub token_len: usize,
    pub block_tokens: usize,
    pub kv_byte_len: usize,
    pub recurrent_byte_len: usize,
    pub last_access_tick: u64,
    /// Persistent reuse hit counter (`#1131`, defaults to `0` on legacy manifests).
    pub reuse_count: u64,
    pub segments: Vec<SegmentRef>,
}

impl PrefixManifest {
    fn to_text(&self) -> String {
        let mut out = String::with_capacity(256 + self.segments.len() * 76);
        out.push_str("version=1\n");
        out.push_str(&format!("chain_hash={}\n", self.chain_hash));
        out.push_str(&format!("model_sha={}\n", self.model_sha));
        out.push_str(&format!("quant_mode={}\n", self.quant_mode));
        out.push_str(&format!("loop_passes={}\n", self.loop_passes));
        out.push_str(&format!("token_len={}\n", self.token_len));
        out.push_str(&format!("block_tokens={}\n", self.block_tokens));
        out.push_str(&format!("kv_byte_len={}\n", self.kv_byte_len));
        out.push_str(&format!("recurrent_byte_len={}\n", self.recurrent_byte_len));
        out.push_str(&format!("last_access_tick={}\n", self.last_access_tick));
        out.push_str(&format!("reuse_count={}\n", self.reuse_count));
        for seg in &self.segments {
            out.push_str(&format!("seg={}:{}\n", seg.sha256, seg.byte_len));
        }
        out
    }

    fn from_text(text: &str) -> Result<Self, String> {
        let mut chain_hash = None;
        let mut model_sha = None;
        let mut quant_mode = None;
        let mut loop_passes = None;
        let mut token_len = None;
        let mut block_tokens = None;
        let mut kv_byte_len = None;
        let mut recurrent_byte_len = None;
        let mut last_access_tick = None;
        let mut reuse_count = None;
        let mut segments = Vec::new();
        for line in text.lines() {
            let Some((k, v)) = line.split_once('=') else {
                continue;
            };
            match k {
                "chain_hash" => chain_hash = Some(v.to_string()),
                "model_sha" => model_sha = Some(v.to_string()),
                "quant_mode" => quant_mode = Some(v.to_string()),
                "loop_passes" => loop_passes = v.parse::<u8>().ok(),
                "token_len" => token_len = v.parse::<usize>().ok(),
                "block_tokens" => block_tokens = v.parse::<usize>().ok(),
                "kv_byte_len" => kv_byte_len = v.parse::<usize>().ok(),
                "recurrent_byte_len" => recurrent_byte_len = v.parse::<usize>().ok(),
                "last_access_tick" => last_access_tick = v.parse::<u64>().ok(),
                "reuse_count" => reuse_count = v.parse::<u64>().ok(),
                "seg" => {
                    let Some((sha, len_s)) = v.split_once(':') else {
                        return Err("malformed segment entry in manifest".into());
                    };
                    let byte_len = len_s
                        .parse::<usize>()
                        .map_err(|_| "invalid segment length in manifest".to_string())?;
                    segments.push(SegmentRef {
                        sha256: sha.to_string(),
                        byte_len,
                    });
                }
                _ => {}
            }
        }
        Ok(Self {
            chain_hash: chain_hash.ok_or("missing chain_hash")?,
            model_sha: model_sha.ok_or("missing model_sha")?,
            quant_mode: quant_mode.ok_or("missing quant_mode")?,
            loop_passes: loop_passes.ok_or("missing loop_passes")?,
            token_len: token_len.ok_or("missing token_len")?,
            block_tokens: block_tokens.ok_or("missing block_tokens")?,
            kv_byte_len: kv_byte_len.ok_or("missing kv_byte_len")?,
            recurrent_byte_len: recurrent_byte_len.ok_or("missing recurrent_byte_len")?,
            last_access_tick: last_access_tick.unwrap_or(0),
            reuse_count: reuse_count.unwrap_or(0),
            segments,
        })
    }
}

/// Statistics returned by a `store_prefix` operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StoreReceipt {
    pub total_payload_bytes: usize,
    pub bytes_written_new: usize,
    pub bytes_deduplicated: usize,
    pub segments_new: usize,
    pub segments_reused: usize,
}

/// Restored prefix payload verified against every segment's SHA-256 digest (`0-ULP`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RestoredPrefix {
    pub matched_tokens: usize,
    pub chain_hash: String,
    pub kv_bytes: Vec<u8>,
    pub recurrent_bytes: Vec<u8>,
}

/// Future async NVMe writer/reader disk-budget accounting contract (`#830`, clean-room
/// specification inspired by `jesdga95/basalt#2581` & `Niko1221/Strata#9664`, MIT License).
///
/// Enforces the Lean 4 invariant (`HadamardKvStickySlot.lean::async_nvme_budget_and_ram_drain_gate_830`):
/// `total_disk_bytes + queued_write_bytes + open_read_retained_bytes + new_write <= disk_budget_bytes`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AsyncDiskBudgetState {
    pub total_disk_bytes: usize,
    pub queued_write_bytes: usize,
    pub open_read_retained_bytes: usize,
    pub disk_budget_bytes: usize,
}

impl AsyncDiskBudgetState {
    /// Total accounted disk footprint including committed segments, queued async writes,
    /// and unlinked-but-still-open read handles (`basalt#2581`, `#1022`).
    #[inline]
    pub const fn accounted_bytes(&self) -> usize {
        crate::generated_low_ir::nvme_accounted_disk_bytes_1022_ir(
            self.total_disk_bytes as u64,
            self.queued_write_bytes as u64,
            self.open_read_retained_bytes as u64,
        ) as usize
    }

    /// Returns `true` iff admitting a new write of `new_write_bytes` keeps the exact
    /// mathematical sum `total + queued + open_read + new_write <= disk_budget_bytes`
    /// without saturation wrap even when `disk_budget_bytes == usize::MAX` (`basalt#2581`, `#1022`).
    #[inline]
    pub const fn can_admit_new_write(&self, new_write_bytes: usize) -> bool {
        crate::generated_low_ir::nvme_can_admit_new_write_1022_ir(
            self.total_disk_bytes as u64,
            self.queued_write_bytes as u64,
            self.open_read_retained_bytes as u64,
            new_write_bytes as u64,
            self.disk_budget_bytes as u64,
        )
    }
}

/// RAM admission gate helper for future asynchronous SSD eviction (`Strata#9664`, `#830`, `#1022`).
///
/// Before rejecting a snapshot on host RAM pressure, callers with an in-flight async SSD
/// writer must account for (or drain until completion) `pending_writer_release_bytes`
/// scheduled to be freed once queued writes finish.
#[inline]
pub const fn ram_gate_admits_after_writer_drain(
    avail_ram_bytes: usize,
    pending_writer_release_bytes: usize,
    required_bytes: usize,
) -> bool {
    crate::generated_low_ir::nvme_ram_gate_admits_after_writer_drain_1022_ir(
        avail_ram_bytes as u64,
        pending_writer_release_bytes as u64,
        required_bytes as u64,
    )
}

/// Content-addressed NVMe persistent prefix cache with 1 MiB deduplicated segments,
/// `O(L / B)` block-hash chain longest-prefix matching, reference-counted LRU GC,
/// and SHA-256 corruption detection with safe plain-prefill fallback.
pub struct NvmePrefixCache {
    root_dir: PathBuf,
    segments_dir: PathBuf,
    manifests_dir: PathBuf,
    disk_budget_bytes: usize,
    block_tokens: usize,
    segment_bytes: usize,
    manifests: HashMap<String, PrefixManifest>,
    /// Live unique segment byte lengths on disk (`sha256 -> byte_len`).
    live_segments: HashMap<String, usize>,
    /// Reference counts across active manifests (`sha256 -> ref_count`).
    seg_refcounts: HashMap<String, usize>,
    total_disk_bytes: usize,
    tick: u64,
    eviction_mode: DiskEvictionMode,
    max_idle_age: u64,
    pub corrupt_fallbacks: u64,
    pub gc_evictions: u64,
}

impl NvmePrefixCache {
    /// Open or initialize a persistent NVMe prefix cache at `root_dir` with `disk_budget_bytes`.
    pub fn open(
        root_dir: impl AsRef<Path>,
        disk_budget_bytes: usize,
        block_tokens: usize,
    ) -> Result<Self, String> {
        Self::open_with_segment_size(root_dir, disk_budget_bytes, block_tokens, SEGMENT_BYTES)
    }

    /// Open with an explicit segment size (useful for fast unit tests as well as 1 MiB production).
    /// Fail-closed against volatile `tmpfs` / `ramfs` mounts on Linux (#683).
    pub fn open_with_segment_size(
        root_dir: impl AsRef<Path>,
        disk_budget_bytes: usize,
        block_tokens: usize,
        segment_bytes: usize,
    ) -> Result<Self, String> {
        Self::open_with_segment_size_opts(
            root_dir,
            disk_budget_bytes,
            block_tokens,
            segment_bytes,
            false,
        )
    }

    /// Open with explicit segment size and volatile-filesystem opt-in (`allow_volatile_fs`; #683).
    pub fn open_with_segment_size_opts(
        root_dir: impl AsRef<Path>,
        disk_budget_bytes: usize,
        block_tokens: usize,
        segment_bytes: usize,
        allow_volatile_fs: bool,
    ) -> Result<Self, String> {
        let root = root_dir.as_ref().to_path_buf();
        check_backing_fs_not_volatile(&root, allow_volatile_fs)?;
        let segments_dir = root.join("segments");
        let manifests_dir = root.join("manifests");
        create_dir_all_private_0700(&root).map_err(|e| format!("create cache root dir: {e}"))?;
        create_dir_all_private_0700(&segments_dir)
            .map_err(|e| format!("create segments dir: {e}"))?;
        create_dir_all_private_0700(&manifests_dir)
            .map_err(|e| format!("create manifests dir: {e}"))?;

        let mut cache = Self {
            root_dir: root,
            segments_dir,
            manifests_dir,
            disk_budget_bytes,
            block_tokens: block_tokens.max(1),
            segment_bytes: segment_bytes.max(64),
            manifests: HashMap::new(),
            live_segments: HashMap::new(),
            seg_refcounts: HashMap::new(),
            total_disk_bytes: 0,
            tick: 0,
            eviction_mode: DiskEvictionMode::Value,
            max_idle_age: crate::generated_spec::DISK_EVICT_DEFAULT_MAX_IDLE_AGE_SSOT,
            corrupt_fallbacks: 0,
            gc_evictions: 0,
        };
        cache.reload_from_disk()?;
        Ok(cache)
    }

    #[inline]
    pub fn set_eviction_mode(&mut self, mode: DiskEvictionMode) {
        self.eviction_mode = mode;
    }

    #[inline]
    pub fn eviction_mode(&self) -> DiskEvictionMode {
        self.eviction_mode
    }

    #[inline]
    pub fn set_max_idle_age(&mut self, max_idle_age: u64) {
        self.max_idle_age = max_idle_age;
    }

    #[inline]
    pub fn max_idle_age(&self) -> u64 {
        self.max_idle_age
    }

    #[inline]
    pub fn total_disk_bytes(&self) -> usize {
        self.total_disk_bytes
    }

    /// Snapshot current disk usage combined with future async writer/reader reservations (`#830`).
    #[inline]
    pub fn async_budget_state(
        &self,
        queued_write_bytes: usize,
        open_read_retained_bytes: usize,
    ) -> AsyncDiskBudgetState {
        AsyncDiskBudgetState {
            total_disk_bytes: self.total_disk_bytes,
            queued_write_bytes,
            open_read_retained_bytes,
            disk_budget_bytes: self.disk_budget_bytes,
        }
    }

    #[inline]
    pub fn disk_budget_bytes(&self) -> usize {
        self.disk_budget_bytes
    }

    #[inline]
    pub fn manifest_count(&self) -> usize {
        self.manifests.len()
    }

    #[inline]
    pub fn live_segment_count(&self) -> usize {
        self.live_segments.len()
    }

    #[inline]
    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }

    fn segment_path(&self, sha256: &str) -> PathBuf {
        self.segments_dir.join(format!("{sha256}.seg"))
    }

    fn manifest_path(&self, chain_hash: &str) -> PathBuf {
        self.manifests_dir.join(format!("{chain_hash}.manifest"))
    }

    fn reload_from_disk(&mut self) -> Result<(), String> {
        self.manifests.clear();
        self.live_segments.clear();
        self.seg_refcounts.clear();
        self.total_disk_bytes = 0;

        if let Ok(entries) = fs::read_dir(&self.segments_dir) {
            for ent in entries.flatten() {
                let path = ent.path();
                if path.extension().and_then(|s| s.to_str()) == Some("seg") {
                    if let (Some(stem), Ok(meta)) =
                        (path.file_stem().and_then(|s| s.to_str()), ent.metadata())
                    {
                        let len = meta.len() as usize;
                        self.live_segments.insert(stem.to_string(), len);
                        self.total_disk_bytes = self.total_disk_bytes.saturating_add(len);
                    }
                }
            }
        }

        if let Ok(entries) = fs::read_dir(&self.manifests_dir) {
            for ent in entries.flatten() {
                let path = ent.path();
                if path.extension().and_then(|s| s.to_str()) == Some("manifest") {
                    if let Ok(text) = fs::read_to_string(&path) {
                        if let Ok(m) = PrefixManifest::from_text(&text) {
                            self.tick = self.tick.max(m.last_access_tick);
                            for seg in &m.segments {
                                *self.seg_refcounts.entry(seg.sha256.clone()).or_insert(0) += 1;
                            }
                            self.manifests.insert(m.chain_hash.clone(), m);
                        }
                    }
                }
            }
        }

        // Sweep unreferenced orphan segments left by any prior crash.
        let orphans: Vec<String> = self
            .live_segments
            .keys()
            .filter(|sha| self.seg_refcounts.get(*sha).copied().unwrap_or(0) == 0)
            .cloned()
            .collect();
        for sha in orphans {
            if let Some(len) = self.live_segments.remove(&sha) {
                let _ = fs::remove_file(self.segment_path(&sha));
                self.total_disk_bytes = self.total_disk_bytes.saturating_sub(len);
            }
        }
        self.gc_to_budget();
        Ok(())
    }

    /// Persist a prefix snapshot at the last full block boundary `tokens.len() / block_tokens * block_tokens`.
    /// Existing identical segments on NVMe are reference-shared without rewriting (`bytes_deduplicated`).
    pub fn store_prefix(
        &mut self,
        scope: &PrefixCacheScope,
        tokens: &[u32],
        kv_bytes: &[u8],
        recurrent_bytes: &[u8],
    ) -> Result<Option<StoreReceipt>, String> {
        let chain = compute_block_hash_chain(scope, tokens, self.block_tokens);
        let Some(chain_hash) = chain.last().cloned() else {
            return Ok(None);
        };
        let aligned_tokens = chain.len() * self.block_tokens;
        let total_payload = kv_bytes.len().saturating_add(recurrent_bytes.len());
        if total_payload > self.disk_budget_bytes {
            return Ok(None);
        }

        // Split `[kv_bytes || recurrent_bytes]` into content-addressed segments.
        let mut combined = Vec::with_capacity(total_payload);
        combined.extend_from_slice(kv_bytes);
        combined.extend_from_slice(recurrent_bytes);

        let mut seg_refs = Vec::new();
        let mut new_segs: Vec<(String, &[u8])> = Vec::new();
        let mut seen_new: HashSet<String> = HashSet::new();
        let mut bytes_written_new = 0usize;
        let mut bytes_deduplicated = 0usize;
        let mut segments_new = 0usize;
        let mut segments_reused = 0usize;

        for chunk in combined.chunks(self.segment_bytes) {
            let sha = sha256_hex(chunk);
            seg_refs.push(SegmentRef {
                sha256: sha.clone(),
                byte_len: chunk.len(),
            });
            if self.live_segments.contains_key(&sha) || seen_new.contains(&sha) {
                bytes_deduplicated += chunk.len();
                segments_reused += 1;
            } else {
                seen_new.insert(sha.clone());
                new_segs.push((sha, chunk));
                bytes_written_new += chunk.len();
                segments_new += 1;
            }
        }

        let mut new_ref_counts: HashMap<String, usize> = HashMap::new();
        for seg in &seg_refs {
            *new_ref_counts.entry(seg.sha256.clone()).or_insert(0) += 1;
        }

        // Evict oldest manifests before writing new segments so disk budget is never exceeded,
        // pinning `new_ref_counts` via Lean 4 SSOT (`nvme_segment_can_delete_1041`, `#1041`)
        // so reused segments are never unlinked before the new manifest commits.
        while self.total_disk_bytes.saturating_add(bytes_written_new) > self.disk_budget_bytes {
            if !self.evict_oldest_manifest_pinned(&new_ref_counts) {
                self.release_unreferenced_pins(&new_ref_counts);
                return Ok(None);
            }
        }

        // Write brand-new segments atomically (tmp + rename).
        for (sha, chunk) in new_segs {
            let final_path = self.segment_path(&sha);
            let tmp_path = self.segments_dir.join(format!("{sha}.seg.tmp"));
            let write_res = (|| -> Result<(), String> {
                let mut f = create_file_private_0600(&tmp_path)
                    .map_err(|e| format!("create seg tmp: {e}"))?;
                f.write_all(chunk).map_err(|e| format!("write seg: {e}"))?;
                f.sync_all().map_err(|e| format!("sync seg: {e}"))?;
                fs::rename(&tmp_path, &final_path).map_err(|e| format!("rename seg: {e}"))?;
                Ok(())
            })();
            if let Err(e) = write_res {
                let _ = fs::remove_file(&tmp_path);
                self.rollback_aborted_store_1051(&new_ref_counts);
                return Err(e);
            }
            self.live_segments.insert(sha, chunk.len());
            self.total_disk_bytes = self.total_disk_bytes.saturating_add(chunk.len());
        }

        // Persist the new manifest atomically (tmp + rename) BEFORE mutating `self.manifests`
        // or `self.seg_refcounts` (`#1051`). On any manifest write or rename error, roll back
        // via Lean 4 SSOT (`nvme_segment_can_delete_on_store_outcome_1051`) so newly written
        // unshared segments and disk usage return to `0`, while shared segments held by any
        // already-committed manifest stay strictly intact.
        let next_tick = self.tick + 1;
        let prev_reuse = self
            .manifests
            .get(&chain_hash)
            .map_or(0, |old| old.reuse_count);
        let manifest = PrefixManifest {
            chain_hash: chain_hash.clone(),
            model_sha: scope.model_sha.clone(),
            quant_mode: scope.quant_mode.clone(),
            loop_passes: scope.loop_passes,
            token_len: aligned_tokens,
            block_tokens: self.block_tokens,
            kv_byte_len: kv_bytes.len(),
            recurrent_byte_len: recurrent_bytes.len(),
            last_access_tick: next_tick,
            reuse_count: prev_reuse,
            segments: seg_refs,
        };
        let m_path = self.manifest_path(&chain_hash);
        let m_tmp = self
            .manifests_dir
            .join(format!("{chain_hash}.manifest.tmp"));
        let persist_res = (|| -> Result<(), String> {
            write_file_private_0600(&m_tmp, manifest.to_text())
                .map_err(|e| format!("write manifest: {e}"))?;
            fs::rename(&m_tmp, &m_path).map_err(|e| format!("rename manifest: {e}"))?;
            Ok(())
        })();
        if let Err(e) = persist_res {
            let _ = fs::remove_file(&m_tmp);
            self.rollback_aborted_store_1051(&new_ref_counts);
            return Err(e);
        }

        // Commit succeeded: update tick, release any replaced same-key manifest with `#1041` pins,
        // and apply committed segment refcounts via Lean 4 SSOT (`nvme_segment_post_store_refs_1051`).
        self.tick = next_tick;
        if let Some(old) = self.manifests.remove(&chain_hash) {
            self.decrement_manifest_refs_with_pins(&old, &new_ref_counts);
        }
        for (sha, &add) in &new_ref_counts {
            let cur = self.seg_refcounts.get(sha).copied().unwrap_or(0);
            if !crate::generated_low_ir::nvme_segment_can_delete_on_store_outcome_1051(
                cur as u64, add as u64, true,
            ) {
                let post = crate::generated_low_ir::nvme_segment_post_store_refs_1051(
                    cur as u64, add as u64, true,
                ) as usize;
                self.seg_refcounts.insert(sha.clone(), post);
            }
        }
        self.manifests.insert(chain_hash, manifest);
        self.gc_to_budget();

        Ok(Some(StoreReceipt {
            total_payload_bytes: total_payload,
            bytes_written_new,
            bytes_deduplicated,
            segments_new,
            segments_reused,
        }))
    }

    /// Find and restore the **longest matching prefix** (`O(L / B)` block-hash chain lookup),
    /// supporting exact matches, partial restores, and conversation forks (`A -> B1` / `A -> B2`).
    ///
    /// Every segment is SHA-256 verified on read; any missing or corrupted segment triggers a
    /// safe fallback (`Ok(None)` or next-shorter intact checkpoint, zero panics).
    pub fn restore_longest_prefix(
        &mut self,
        scope: &PrefixCacheScope,
        tokens: &[u32],
    ) -> Result<Option<RestoredPrefix>, String> {
        let chain = compute_block_hash_chain(scope, tokens, self.block_tokens);
        // Walk from deepest block boundary downward (`O(L / B)`) to find longest intact match.
        for hash in chain.iter().rev() {
            let Some(manifest) = self.manifests.get(hash).cloned() else {
                continue;
            };
            if manifest.model_sha != scope.model_sha
                || manifest.quant_mode != scope.quant_mode
                || manifest.loop_passes != scope.loop_passes
            {
                continue;
            }
            match self.load_and_verify_manifest(&manifest) {
                Some((kv_bytes, recurrent_bytes)) => {
                    self.tick += 1;
                    let mut updated_text = None;
                    if let Some(m) = self.manifests.get_mut(hash) {
                        m.last_access_tick = self.tick;
                        m.reuse_count = m.reuse_count.saturating_add(1);
                        updated_text = Some(m.to_text());
                    }
                    if let Some(txt) = updated_text {
                        let m_path = self.manifest_path(hash);
                        let m_tmp = self.manifests_dir.join(format!("{hash}.manifest.tmp"));
                        if write_file_private_0600(&m_tmp, txt).is_ok() {
                            let _ = fs::rename(&m_tmp, &m_path);
                        }
                    }
                    return Ok(Some(RestoredPrefix {
                        matched_tokens: manifest.token_len,
                        chain_hash: hash.clone(),
                        kv_bytes,
                        recurrent_bytes,
                    }));
                }
                None => {
                    // Corrupted or missing segment detected -> safe fallback (`corrupt_segment_safe_fallback`)!
                    self.corrupt_fallbacks += 1;
                    continue;
                }
            }
        }
        Ok(None)
    }

    fn load_and_verify_manifest(&self, manifest: &PrefixManifest) -> Option<(Vec<u8>, Vec<u8>)> {
        let expected_total = manifest
            .kv_byte_len
            .saturating_add(manifest.recurrent_byte_len);
        let mut combined = Vec::with_capacity(expected_total);
        for seg in &manifest.segments {
            let path = self.segment_path(&seg.sha256);
            let data = fs::read(&path).ok()?;
            if data.len() != seg.byte_len {
                return None;
            }
            if sha256_hex(&data) != seg.sha256 {
                return None;
            }
            combined.extend_from_slice(&data);
        }
        if combined.len() != expected_total {
            return None;
        }
        let recurrent_bytes = combined.split_off(manifest.kv_byte_len);
        Some((combined, recurrent_bytes))
    }

    fn decrement_manifest_refs_with_pins(
        &mut self,
        manifest: &PrefixManifest,
        pinned_new_refs: &HashMap<String, usize>,
    ) {
        for seg in &manifest.segments {
            let old_refs = self.seg_refcounts.get(&seg.sha256).copied().unwrap_or(0);
            let new_refs = pinned_new_refs.get(&seg.sha256).copied().unwrap_or(0);
            let release = 1usize;
            if old_refs > 0 {
                let rem = old_refs.saturating_sub(release);
                if rem == 0 {
                    self.seg_refcounts.remove(&seg.sha256);
                } else {
                    self.seg_refcounts.insert(seg.sha256.clone(), rem);
                }
            }
            if crate::generated_low_ir::nvme_segment_can_delete_1041(
                old_refs as u64,
                new_refs as u64,
                release as u64,
            ) {
                if let Some(len) = self.live_segments.remove(&seg.sha256) {
                    let _ = fs::remove_file(self.segment_path(&seg.sha256));
                    self.total_disk_bytes = self.total_disk_bytes.saturating_sub(len);
                }
            }
        }
    }

    fn release_unreferenced_pins(&mut self, pinned_new_refs: &HashMap<String, usize>) {
        self.rollback_aborted_store_1051(pinned_new_refs);
    }

    /// Rolls back newly written segments on an aborted `store_prefix` (`#1051`, Lean 4 SSOT):
    /// deletes and frees budget for any segment whose committed refcount is `0`, while strictly
    /// preserving shared segments still held by any committed manifest (`committed_refs > 0`).
    fn rollback_aborted_store_1051(&mut self, pending_new_refs: &HashMap<String, usize>) {
        for (sha, &new_refs) in pending_new_refs {
            let committed_refs = self.seg_refcounts.get(sha).copied().unwrap_or(0);
            if crate::generated_low_ir::nvme_segment_can_delete_on_store_outcome_1051(
                committed_refs as u64,
                new_refs as u64,
                false,
            ) {
                self.seg_refcounts.remove(sha);
                if let Some(len) = self.live_segments.remove(sha) {
                    let _ = fs::remove_file(self.segment_path(sha));
                    self.total_disk_bytes = self.total_disk_bytes.saturating_sub(len);
                }
            }
        }
    }

    fn evict_oldest_manifest_pinned(&mut self, pinned_new_refs: &HashMap<String, usize>) -> bool {
        let victim = match self.eviction_mode {
            DiskEvictionMode::Lru => self
                .manifests
                .values()
                .min_by_key(|m| (m.last_access_tick, m.token_len))
                .map(|m| m.chain_hash.clone()),
            DiskEvictionMode::Value => {
                let items: Vec<(&String, &PrefixManifest)> = self.manifests.iter().collect();
                let cands: Vec<DiskEvictCandidate1131> = items
                    .iter()
                    .map(|(_, m)| DiskEvictCandidate1131 {
                        reuse_count: m.reuse_count,
                        token_len: m.token_len as u64,
                        total_mib: bytes_to_mib_floor1(
                            m.kv_byte_len.saturating_add(m.recurrent_byte_len),
                        ),
                        last_used_tick: m.last_access_tick,
                        session_id: chain_hash_tiebreak_id(&m.chain_hash),
                    })
                    .collect();
                select_disk_evict_victim_idx_1131(self.tick, self.max_idle_age, &cands)
                    .map(|idx| items[idx].0.clone())
            }
        };
        let Some(victim_hash) = victim else {
            return false;
        };
        if let Some(m) = self.manifests.remove(&victim_hash) {
            let _ = fs::remove_file(self.manifest_path(&victim_hash));
            self.decrement_manifest_refs_with_pins(&m, pinned_new_refs);
            self.gc_evictions += 1;
            true
        } else {
            false
        }
    }

    fn evict_oldest_manifest(&mut self) -> bool {
        let empty = HashMap::new();
        self.evict_oldest_manifest_pinned(&empty)
    }

    fn gc_to_budget(&mut self) {
        while self.total_disk_bytes > self.disk_budget_bytes {
            if !self.evict_oldest_manifest() {
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_cache_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "leansonic_nvme_prefix_{tag}_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn process_restart_100pct_restore_and_0ulp_byte_identity() {
        let dir = temp_cache_dir("restart");
        let scope = PrefixCacheScope::new("qwen38_flist_sha", "flist-3.5bpw", 1);
        let tokens: Vec<u32> = (0..4096).map(|i| (i * 17 + 3) as u32).collect();
        let kv_orig: Vec<u8> = (0..16_384).map(|i| ((i ^ (i >> 8)) & 0xFF) as u8).collect();
        let rec_orig: Vec<u8> = (0..2_048).map(|i| ((i * 7) & 0xFF) as u8).collect();

        {
            let mut cache =
                NvmePrefixCache::open_with_segment_size(&dir, 4 * 1024 * 1024, 1024, 4096)
                    .expect("open cache");
            let receipt = cache
                .store_prefix(&scope, &tokens, &kv_orig, &rec_orig)
                .expect("store")
                .expect("receipt");
            assert_eq!(receipt.bytes_written_new, kv_orig.len() + rec_orig.len());
            assert_eq!(receipt.bytes_deduplicated, 0);
        }

        // Simulate full process restart by reopening from disk.
        let mut reopened =
            NvmePrefixCache::open_with_segment_size(&dir, 4 * 1024 * 1024, 1024, 4096)
                .expect("reopen cache");
        assert_eq!(reopened.manifest_count(), 1);
        let restored = reopened
            .restore_longest_prefix(&scope, &tokens)
            .expect("restore")
            .expect("must hit after restart");
        assert_eq!(restored.matched_tokens, 4096);
        assert_eq!(restored.kv_bytes, kv_orig);
        assert_eq!(restored.recurrent_bytes, rec_orig);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn conversation_fork_shares_common_segments_and_deduplicates_writes() {
        let dir = temp_cache_dir("fork");
        let scope = PrefixCacheScope::new("ink2_nvfp4_sha", "nvfp4", 2);
        let prefix_a: Vec<u32> = (0..2048).collect();
        let mut fork_b1 = prefix_a.clone();
        fork_b1.extend(10_000..11_024);
        let mut fork_b2 = prefix_a.clone();
        fork_b2.extend(20_000..21_024);

        // Shared 16 KiB KV prefix + 4 KiB distinct tail per fork (`80%` shared!)
        let shared_kv: Vec<u8> = (0..16_384).map(|i| ((i * 13) & 0xFF) as u8).collect();
        let mut kv_b1 = shared_kv.clone();
        kv_b1.extend((0..4096).map(|i| ((i + 1) & 0xFF) as u8));
        let mut kv_b2 = shared_kv.clone();
        kv_b2.extend((0..4096).map(|i| ((i + 99) & 0xFF) as u8));

        let mut cache = NvmePrefixCache::open_with_segment_size(&dir, 4 * 1024 * 1024, 1024, 4096)
            .expect("open");

        // Store shared prefix A
        cache
            .store_prefix(&scope, &prefix_a, &shared_kv, &[1u8; 64])
            .expect("store A");
        // Store fork A -> B1: 16 KiB shared segments must be deduplicated!
        let r1 = cache
            .store_prefix(&scope, &fork_b1, &kv_b1, &[2u8; 64])
            .expect("store B1")
            .expect("r1");
        assert_eq!(r1.bytes_deduplicated, 16_384);
        assert_eq!(r1.bytes_written_new, 4096 + 64);

        // Store fork A -> B2: same 16 KiB shared segments deduplicated again!
        let r2 = cache
            .store_prefix(&scope, &fork_b2, &kv_b2, &[3u8; 64])
            .expect("store B2")
            .expect("r2");
        assert_eq!(r2.bytes_deduplicated, 16_384);
        assert_eq!(r2.bytes_written_new, 4096 + 64);

        // New request branching off A (`A + unseen_tail`) must partial-restore at 2048 tokens!
        let mut fork_b3 = prefix_a.clone();
        fork_b3.extend(30_000..31_500);
        let restored = cache
            .restore_longest_prefix(&scope, &fork_b3)
            .expect("restore fork")
            .expect("must partial-restore A");
        assert_eq!(restored.matched_tokens, 2048);
        assert_eq!(restored.kv_bytes, shared_kv);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn corrupt_segment_triggers_zero_panic_safe_fallback_and_budget_gc() {
        let dir = temp_cache_dir("corrupt_gc");
        let scope = PrefixCacheScope::new("model_sha", "fp8", 1);
        let tokens: Vec<u32> = (0..2048).collect();
        let kv: Vec<u8> = (0..8192).map(|i| (i & 0xFF) as u8).collect();

        // Tight budget: 16 KiB
        let mut cache =
            NvmePrefixCache::open_with_segment_size(&dir, 16_384, 1024, 4096).expect("open");
        cache
            .store_prefix(&scope, &tokens, &kv, &[0xAB; 128])
            .expect("store");
        assert!(cache.total_disk_bytes() <= cache.disk_budget_bytes());

        // Inject 1-bit corruption into the first segment on disk!
        let first_seg = cache.manifests.values().next().unwrap().segments[0]
            .sha256
            .clone();
        let seg_path = cache.segment_path(&first_seg);
        let mut bytes = fs::read(&seg_path).expect("read seg");
        bytes[0] ^= 0x01;
        fs::write(&seg_path, &bytes).expect("corrupt seg");

        // Restore must detect corruption, increment corrupt_fallbacks, and safely return None!
        let res = cache
            .restore_longest_prefix(&scope, &tokens)
            .expect("must not error or panic");
        assert!(res.is_none());
        assert_eq!(cache.corrupt_fallbacks, 1);

        // Storing more distinct entries must trigger GC and keep total_disk_bytes <= budget!
        for k in 1..=6u32 {
            let t2: Vec<u32> = (0..2048).map(|i| i + k * 100_000).collect();
            let kv2: Vec<u8> = (0..8192)
                .map(|i| ((i as u32 + k * 37) & 0xFF) as u8)
                .collect();
            cache
                .store_prefix(&scope, &t2, &kv2, &[k as u8; 128])
                .expect("store gc");
            assert!(cache.total_disk_bytes() <= cache.disk_budget_bytes());
        }
        assert!(cache.gc_evictions > 0);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn block_hash_chain_matches_forward_foldl_intermediate_hashes() {
        let scope = PrefixCacheScope::new("model_sha_537", "fp8", 1);
        let b0 = [1u32, 2];
        let b1 = [3u32, 4];
        let b2 = [5u32, 6];
        let mut forward = Vec::new();
        forward.extend_from_slice(&b0);
        forward.extend_from_slice(&b1);
        forward.extend_from_slice(&b2);

        let chain = compute_block_hash_chain(&scope, &forward, 2);
        assert_eq!(chain.len(), 3);

        // Verify each intermediate hash equals explicit forward foldl step `mix(H(k-1), b_k)`.
        let mix_step = |prev_hex: &str, blk: &[u32]| -> String {
            let mut buf = Vec::with_capacity(64 + blk.len() * 4);
            buf.extend_from_slice(prev_hex.as_bytes());
            for &tok in blk {
                buf.extend_from_slice(&tok.to_le_bytes());
            }
            sha256_hex(&buf)
        };
        let seed = sha256_hex(&scope.seed_bytes());
        let h0 = mix_step(&seed, &b0);
        let h1 = mix_step(&h0, &b1);
        let h2 = mix_step(&h1, &b2);
        assert_eq!(chain[0], h0);
        assert_eq!(chain[1], h1);
        assert_eq!(chain[2], h2);

        // Prefix property: chaining `[b0, b1]` produces exact prefix `[h0, h1]`.
        let prefix2 = compute_block_hash_chain(&scope, &[1, 2, 3, 4], 2);
        assert_eq!(prefix2, vec![h0, h1]);

        // Reversed block order `[b2, b1, b0]` must not collide with forward chain `[b0, b1, b2]`.
        let reversed = [5u32, 6, 3, 4, 1, 2];
        let rev_chain = compute_block_hash_chain(&scope, &reversed, 2);
        assert_ne!(rev_chain[2], h2);
    }
}

// ============================================================================
// Issue #615: Bounded Streaming Disk-Tier Session Eviction & 100ms Decode Yield
// ============================================================================

/// Default fixed staging buffer size (`16 MiB`, capped at `32 MiB`) for streaming Disk-Tier eviction.
pub const DEFAULT_EVICT_STAGING_BYTES: usize =
    crate::generated_spec::NVME_DEFAULT_EVICT_STAGING_BYTES_SSOT;
/// Maximum allowed staging buffer size (`32 MiB`, proven bounded in Lean 4).
pub const MAX_EVICT_STAGING_BYTES: usize = crate::generated_spec::NVME_MAX_EVICT_STAGING_BYTES_SSOT;
/// Default cooperative foreground-decode yield interval (`100 ms`).
pub const DEFAULT_EVICT_YIELD_MS: u64 = crate::generated_spec::NVME_DEFAULT_EVICT_YIELD_MS_SSOT;

const EVICT_MAGIC: &[u8; 8] = b"LSEVICT1";

/// Non-reentrant lifecycle state for a Disk-Tier streaming session eviction (`#615`, `#1022`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamingEvictState {
    Idle,
    Evicting,
    Committed,
    Aborted,
}

impl StreamingEvictState {
    #[inline]
    pub const fn tag(self) -> u64 {
        match self {
            Self::Idle => 0,
            Self::Evicting => 1,
            Self::Committed => 2,
            Self::Aborted => 3,
        }
    }
}

/// Progress snapshot delivered to the foreground-decode yield callback (`#615`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamingEvictProgress {
    pub session_id: u64,
    pub chunks_written: usize,
    pub bytes_written: usize,
    pub total_bytes: usize,
    pub cells_freed: usize,
    pub total_cells: usize,
}

/// Receipt returned upon atomic completion of a streaming Disk-Tier eviction (`#615`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamingEvictReceipt {
    pub session_id: u64,
    pub total_bytes: usize,
    pub total_cells: usize,
    pub chunks_written: usize,
    pub yield_count: usize,
    pub payload_sha256: String,
}

#[cfg(target_os = "linux")]
fn advise_hugepage_inner_1183(buf: &mut [u8], enabled: bool) -> bool {
    const MADV_HUGEPAGE: core::ffi::c_int = crate::generated_spec::NVME_MADV_HUGEPAGE_1565_SSOT;
    extern "C" {
        fn madvise(
            addr: *mut core::ffi::c_void,
            len: usize,
            advice: core::ffi::c_int,
        ) -> core::ffi::c_int;
    }
    let base = buf.as_mut_ptr() as usize as u64;
    let len = buf.len() as u64;
    let start = crate::generated_low_ir::nvme_thp_inner_start_1183_ir(enabled, base, len);
    let inner_len = crate::generated_low_ir::nvme_thp_inner_len_1183_ir(enabled, base, len);
    if inner_len == 0 {
        return false;
    }
    // Safety: Lean 4 `thp_1183_inner_range_sound` proves `base <= start`,
    // `start + inner_len <= base + len`, and both are 2 MiB-aligned inside `buf`.
    unsafe {
        madvise(
            start as usize as *mut core::ffi::c_void,
            inner_len as usize,
            MADV_HUGEPAGE,
        ) == 0
    }
}

#[cfg(not(target_os = "linux"))]
fn advise_hugepage_inner_1183(_buf: &mut [u8], _enabled: bool) -> bool {
    false
}

#[cfg(target_os = "linux")]
fn evict_fadvise_dontneed(file: &fs::File, offset: u64, len: usize) {
    use std::os::unix::io::AsRawFd;
    const POSIX_FADV_DONTNEED: core::ffi::c_int =
        crate::generated_spec::NVME_POSIX_FADV_DONTNEED_SSOT;
    extern "C" {
        fn posix_fadvise(
            fd: core::ffi::c_int,
            offset: i64,
            len: i64,
            advice: core::ffi::c_int,
        ) -> core::ffi::c_int;
    }
    unsafe {
        let _ = posix_fadvise(
            file.as_raw_fd(),
            offset as i64,
            len as i64,
            POSIX_FADV_DONTNEED,
        );
    }
}

#[cfg(not(target_os = "linux"))]
fn evict_fadvise_dontneed(_file: &fs::File, _offset: u64, _len: usize) {}

/// Kernel-enforced non-blocking inode mutation watcher (`#1168`, `#1174`).
///
/// Proves that ZERO VFS mutations (`write`, `pwrite`, `ftruncate`, `chmod`, `unlink`, `rename`)
/// occurred on the pinned `.evict.bin` inode across the entire `#1163` verify-skip read window,
/// completely independent of coarse filesystem `mtime`/`ctime` clock granularity (e.g. Linux
/// `CLOCK_REALTIME_COARSE` 4 ms ticks). On targets other than Linux/macOS, `#1174` compiles a
/// dedicated fail-closed fallback stub that never commits zero-write reuse.
#[cfg(any(target_os = "linux", target_os = "macos"))]
struct InodeMutationWatcher1168 {
    watch_fd: core::ffi::c_int,
}

#[cfg(target_os = "linux")]
impl InodeMutationWatcher1168 {
    fn arm_before_open(path: &Path) -> Option<Self> {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;
        const IN_NONBLOCK: core::ffi::c_int = crate::generated_spec::NVME_IN_NONBLOCK_1565_SSOT;
        const IN_CLOEXEC: core::ffi::c_int = crate::generated_spec::NVME_IN_CLOEXEC_1565_SSOT;
        // IN_MODIFY (0x2) | IN_ATTRIB (0x4) | IN_CLOSE_WRITE (0x8) | IN_DELETE_SELF (0x400) | IN_MOVE_SELF (0x800)
        const IN_MASK: u32 = crate::generated_spec::NVME_IN_MASK_1565_SSOT;
        extern "C" {
            fn inotify_init1(flags: core::ffi::c_int) -> core::ffi::c_int;
            fn inotify_add_watch(
                fd: core::ffi::c_int,
                pathname: *const core::ffi::c_char,
                mask: u32,
            ) -> core::ffi::c_int;
            fn close(fd: core::ffi::c_int) -> core::ffi::c_int;
        }
        let cpath = CString::new(path.as_os_str().as_bytes()).ok()?;
        let ifd = unsafe { inotify_init1(IN_NONBLOCK | IN_CLOEXEC) };
        if ifd < 0 {
            return None;
        }
        let wd = unsafe { inotify_add_watch(ifd, cpath.as_ptr(), IN_MASK) };
        if wd < 0 {
            unsafe {
                let _ = close(ifd);
            }
            return None;
        }
        Some(Self { watch_fd: ifd })
    }

    fn is_unmodified(&self) -> bool {
        extern "C" {
            fn read(fd: core::ffi::c_int, buf: *mut core::ffi::c_void, count: usize) -> isize;
        }
        let mut buf = [0u8; 256];
        let n = unsafe { read(self.watch_fd, buf.as_mut_ptr().cast(), buf.len()) };
        if n < 0 {
            std::io::Error::last_os_error().kind() == std::io::ErrorKind::WouldBlock
        } else {
            false
        }
    }
}

#[cfg(target_os = "macos")]
impl InodeMutationWatcher1168 {
    fn arm_fd(file: &fs::File) -> Option<Self> {
        use std::os::unix::io::AsRawFd;
        #[repr(C)]
        struct Kevent {
            ident: usize,
            filter: i16,
            flags: u16,
            fflags: u32,
            data: isize,
            udata: *mut core::ffi::c_void,
        }
        #[repr(C)]
        struct Timespec {
            tv_sec: i64,
            tv_nsec: i64,
        }
        const EVFILT_VNODE: i16 = crate::generated_spec::NVME_EVFILT_VNODE_1565_SSOT;
        const EV_ADD: u16 = crate::generated_spec::NVME_EV_ADD_1565_SSOT;
        const EV_CLEAR: u16 = crate::generated_spec::NVME_EV_CLEAR_1565_SSOT;
        const NOTE_DELETE: u32 = crate::generated_spec::NVME_NOTE_DELETE_1565_SSOT;
        const NOTE_WRITE: u32 = crate::generated_spec::NVME_NOTE_WRITE_1565_SSOT;
        const NOTE_EXTEND: u32 = crate::generated_spec::NVME_NOTE_EXTEND_1565_SSOT;
        const NOTE_ATTRIB: u32 = crate::generated_spec::NVME_NOTE_ATTRIB_1565_SSOT;
        const NOTE_RENAME: u32 = crate::generated_spec::NVME_NOTE_RENAME_1565_SSOT;
        const NOTE_REVOKE: u32 = crate::generated_spec::NVME_NOTE_REVOKE_1565_SSOT;
        extern "C" {
            fn kqueue() -> core::ffi::c_int;
            fn kevent(
                kq: core::ffi::c_int,
                changelist: *const Kevent,
                nchanges: core::ffi::c_int,
                eventlist: *mut Kevent,
                nevents: core::ffi::c_int,
                timeout: *const Timespec,
            ) -> core::ffi::c_int;
            fn close(fd: core::ffi::c_int) -> core::ffi::c_int;
        }
        let kq = unsafe { kqueue() };
        if kq < 0 {
            return None;
        }
        let change = Kevent {
            ident: file.as_raw_fd() as usize,
            filter: EVFILT_VNODE,
            flags: EV_ADD | EV_CLEAR,
            fflags: NOTE_DELETE
                | NOTE_WRITE
                | NOTE_EXTEND
                | NOTE_ATTRIB
                | NOTE_RENAME
                | NOTE_REVOKE,
            data: 0,
            udata: core::ptr::null_mut(),
        };
        let zero = Timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        let rc = unsafe { kevent(kq, &change, 1, core::ptr::null_mut(), 0, &zero) };
        if rc < 0 {
            unsafe {
                let _ = close(kq);
            }
            return None;
        }
        Some(Self { watch_fd: kq })
    }

    fn is_unmodified(&self) -> bool {
        #[repr(C)]
        struct Kevent {
            ident: usize,
            filter: i16,
            flags: u16,
            fflags: u32,
            data: isize,
            udata: *mut core::ffi::c_void,
        }
        #[repr(C)]
        struct Timespec {
            tv_sec: i64,
            tv_nsec: i64,
        }
        extern "C" {
            fn kevent(
                kq: core::ffi::c_int,
                changelist: *const Kevent,
                nchanges: core::ffi::c_int,
                eventlist: *mut Kevent,
                nevents: core::ffi::c_int,
                timeout: *const Timespec,
            ) -> core::ffi::c_int;
        }
        let mut out = Kevent {
            ident: 0,
            filter: 0,
            flags: 0,
            fflags: 0,
            data: 0,
            udata: core::ptr::null_mut(),
        };
        let zero = Timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        let rc = unsafe { kevent(self.watch_fd, core::ptr::null(), 0, &mut out, 1, &zero) };
        rc == 0
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
impl Drop for InodeMutationWatcher1168 {
    fn drop(&mut self) {
        extern "C" {
            fn close(fd: core::ffi::c_int) -> core::ffi::c_int;
        }
        unsafe {
            let _ = close(self.watch_fd);
        }
    }
}

/// Fail-closed `#1168`/`#1174` fallback outcome used when kernel inode mutation watching is
/// unavailable (non-Linux/macOS targets or exhausted OS watch resources). Always consults Lean 4
/// SSOT `can_commit_same_key_skip_write_1163_ir(..., content_stable = false)` and routes to `#1151`.
fn verify_skip_no_watcher_fallback_1174(elapsed_ms: f64) -> VerifySkipOutcome1163 {
    let commit_ok = crate::generated_low_ir::can_commit_same_key_skip_write_1163_ir(
        false, false, false, false, false, false, false,
    );
    debug_assert!(!commit_ok);
    VerifySkipOutcome1163::ConcurrentSwap {
        timings: StreamingEvictTimings {
            d2h_read_ms: 0.0,
            write_ms: 0.0,
            sha_ms: 0.0,
            join_wait_ms: 0.0,
            sync_rename_ms: 0.0,
            total_ms: elapsed_ms,
            old_read_ms: elapsed_ms,
            compare_ms: 0.0,
            verify_skip_attempted: true,
            verify_skip_hit: false,
        },
    }
}

/// Per-phase timing breakdown for a completed streaming disk eviction (`#861`, `#919`, `#1163`).
#[derive(Debug, Clone, Copy, Default)]
pub struct StreamingEvictTimings {
    pub d2h_read_ms: f64,
    pub write_ms: f64,
    pub sha_ms: f64,
    pub join_wait_ms: f64,
    pub sync_rename_ms: f64,
    pub total_ms: f64,
    /// Issue `#1163`: Time spent reading existing NVMe file during full-byte verify-skip compare.
    pub old_read_ms: f64,
    /// Issue `#1163`: Time spent performing full byte-for-byte comparison against existing NVMe file.
    pub compare_ms: f64,
    /// Issue `#1163`: `true` if full-byte verify-skip compare was attempted on this park call.
    pub verify_skip_attempted: bool,
    /// Issue `#1163`: `true` if 100% byte-identical match skipped the NVMe rewrite (`write_ms == 0`).
    pub verify_skip_hit: bool,
}

/// Outcome of streaming full-byte verify-skip comparison against a pinned existing `.evict.bin` (`#1163`).
#[allow(dead_code)]
pub(crate) enum VerifySkipOutcome1163 {
    /// 100% full-byte match + header + footer SHA-256 + registered SHA-256 + strict EOF + unchanged inode.
    Matched { receipt: StreamingEvictReceipt },
    /// At least one byte differed between existing NVMe image and incoming GPU image.
    Mismatch {
        #[allow(dead_code)]
        offset: usize,
        timings: StreamingEvictTimings,
    },
    /// Existing NVMe file header/length/footer/SHA/EOF was missing or corrupt.
    Corrupt { timings: StreamingEvictTimings },
    /// Existing NVMe path was concurrently unlinked or swapped to a different inode mid-compare.
    ConcurrentSwap { timings: StreamingEvictTimings },
    /// Cooperative yield cancelled or D2H callback failed; `old_Y` left intact on disk.
    CallbackError {
        err: String,
        timings: StreamingEvictTimings,
    },
}

/// Write/SHA-256 execution strategy for `StreamingDiskEvictor::evict_stream_bytes` (`#919`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiskEvictOverlapMode {
    /// Arm A (baseline): sequential `write_all + fadvise` followed by inline SHA-256 on caller thread.
    SerialInline,
    /// Arm B (`#919`): overlap caller `write_all + fadvise` with 1 scoped SHA-256 worker on the same
    /// immutable `Arc<Vec<u8>>` staging chunk; both join before next `read_chunk` mutates staging.
    OverlapWriteSha,
    /// Arm C (`#919` control): sequential `write_all + fadvise`, then dispatch SHA-256 to the same
    /// scoped worker and wait (isolates thread-handoff cost vs real overlap gain).
    SerialWorkerSha,
}

/// Per-phase timing breakdown for a streaming disk restore (`#861`, `#910`).
#[derive(Debug, Clone, Copy, Default)]
pub struct StreamingRestoreTimings {
    pub read_ms: f64,
    pub sha_ms: f64,
    pub copy_ms: f64,
    pub queue_wait_ms: f64,
    pub total_ms: f64,
}

/// Pipelining strategy for `DirectSplitRead` chunk SHA-256 verification (`#910`, `#1173`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiskRestorePipelineMode {
    /// Arm A (`#878`): read full `kv_bytes` + `rec_bytes` + footer, then verify with up to 4 threads.
    PostRead4T,
    /// Arm C (`#910` control): read in `staging_bytes` (`32 MiB`) chunks first, then verify with up to 4 threads.
    ChunkedPostRead4T,
    /// Arm A in `#1173` (`#910` default): overlap sequential `staging_bytes` chunk reads with 3 scoped
    /// SHA-256 workers (bounded max-6 in-flight queue, 4-way tail drain after footer/EOF, zero extra buffer copies).
    PipelinedRead1Sha3,
    /// Opt-in Arm B (`#1173`): split `pread` + immediate per-chunk SHA-256 across up to 4 existing
    /// threads (caller + `<= 3` `Sha256WorkerPermit`s) using contiguous chunk ranges
    /// `[floor(j*N/W), floor((j+1)*N/W))` and zero-copy `Sha256Incremental` on any KV/rec boundary chunk.
    ParallelPreadContig4T,
    /// Opt-in Arm C (`#1173`): split `pread` + immediate per-chunk SHA-256 across up to 4 existing
    /// threads using interleaved chunk assignment `j, j+W, ...` and zero-copy `Sha256Incremental`.
    ParallelPreadInterleaved4T,
    /// Opt-in Arm B control (`#1173`): identical to `ParallelPreadContig4T`, but copies the at-most-1
    /// straddling boundary chunk into existing `self.staging` before hashing to isolate boundary copy cost.
    ParallelPreadContig4TStagingCopy,
}

impl DiskRestorePipelineMode {
    pub fn from_env_default() -> Self {
        match std::env::var("LEANSONIC_DISK_RESTORE_PIPELINE")
            .ok()
            .as_deref()
            .map(str::trim)
        {
            Some(s) if s.eq_ignore_ascii_case("pread-contig") || s.eq_ignore_ascii_case("b") => {
                Self::ParallelPreadContig4T
            }
            Some(s)
                if s.eq_ignore_ascii_case("pread-interleaved") || s.eq_ignore_ascii_case("c") =>
            {
                Self::ParallelPreadInterleaved4T
            }
            Some(s) if s.eq_ignore_ascii_case("pread-contig-copy") => {
                Self::ParallelPreadContig4TStagingCopy
            }
            Some(s) if s.eq_ignore_ascii_case("post-read") => Self::PostRead4T,
            Some(s) if s.eq_ignore_ascii_case("chunked-post-read") => Self::ChunkedPostRead4T,
            _ => Self::PipelinedRead1Sha3,
        }
    }

    #[inline]
    pub const fn is_parallel_pread_1173(self) -> bool {
        matches!(
            self,
            Self::ParallelPreadContig4T
                | Self::ParallelPreadInterleaved4T
                | Self::ParallelPreadContig4TStagingCopy
        )
    }
}

/// Maximum in-flight unhashed chunks queued between sequential reader and 3 SHA workers (`#910`, `#1022`).
pub const MAX_PIPELINED_SHA256_IN_FLIGHT: usize =
    crate::generated_spec::NVME_MAX_PIPELINED_SHA256_IN_FLIGHT_SSOT;

/// Maximum extra worker threads allowed process-wide for parallel disk-restore SHA-256 (`#878`, `#1022`).
/// Total threads including the caller is at most `1 + MAX_EXTRA_SHA256_VERIFY_WORKERS = 4`.
pub const MAX_EXTRA_SHA256_VERIFY_WORKERS: usize =
    crate::generated_spec::NVME_MAX_EXTRA_SHA256_VERIFY_WORKERS_SSOT;

/// Minimum chunk count to spawn parallel SHA-256 verification workers (`#878`, `#1022`).
pub const MIN_PARALLEL_SHA256_CHUNKS: usize =
    crate::generated_spec::NVME_MIN_PARALLEL_SHA256_CHUNKS_SSOT;

static ACTIVE_SHA256_VERIFY_WORKERS: AtomicUsize = AtomicUsize::new(0);

/// RAII permit guard capping process-wide extra SHA-256 verify threads to `<= 3` (`#878`).
struct Sha256WorkerPermit {
    pool: &'static AtomicUsize,
    reserved: usize,
}

impl Sha256WorkerPermit {
    fn try_acquire_in(pool: &'static AtomicUsize, wanted: usize) -> Self {
        let cap = wanted.min(MAX_EXTRA_SHA256_VERIFY_WORKERS);
        let mut got = 0usize;
        for _ in 0..cap {
            let res = pool.fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                if cur < MAX_EXTRA_SHA256_VERIFY_WORKERS {
                    Some(cur + 1)
                } else {
                    None
                }
            });
            if res.is_ok() {
                got += 1;
            } else {
                break;
            }
        }
        Self {
            pool,
            reserved: got,
        }
    }
    /// Restore-priority permit acquisition (`#919`): acquires 1 worker ONLY when `ACTIVE == 0`,
    /// guaranteeing an eviction worker never starves a concurrent `#910` restore's 3-worker pool.
    fn try_acquire_if_idle_in(pool: &'static AtomicUsize) -> Self {
        let res = pool.compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire);
        Self {
            pool,
            reserved: usize::from(res.is_ok()),
        }
    }
}

impl Drop for Sha256WorkerPermit {
    fn drop(&mut self) {
        if self.reserved > 0 {
            self.pool.fetch_sub(self.reserved, Ordering::Release);
        }
    }
}

/// Static contiguous chunk-range partitioning (`#878`, `#1022`): divides `total_chunks` into
/// `workers` non-empty contiguous `[lo, hi)` ranges covering `0..total_chunks` without overlap or gap.
#[inline]
pub(crate) fn partition_sha256_chunk_ranges_878(
    total_chunks: usize,
    workers: usize,
) -> Vec<(usize, usize)> {
    if total_chunks == 0 {
        return Vec::new();
    }
    let w = workers.clamp(1, total_chunks);
    let mut out = Vec::with_capacity(w);
    let mut cur = 0usize;
    for i in 0..w {
        let len = crate::generated_low_ir::nvme_partition_chunk_len_1022_ir(
            total_chunks as u64,
            w as u64,
            i as u64,
        ) as usize;
        out.push((cur, cur + len));
        cur += len;
    }
    out
}

/// Bounded-buffer streaming Disk-Tier evictor with `100 ms` cooperative decode yielding (`#615`).
///
/// Streams KV pages + `StateTier` GDN states directly to NVMe in fixed `<= 32 MiB` chunks,
/// frees cells incrementally after each flushed chunk, drops OS page-cache pages via
/// `POSIX_FADV_DONTNEED`, and atomically commits via `.tmp -> .evict.bin` rename.
pub struct StreamingDiskEvictor {
    dir: PathBuf,
    staging_bytes: usize,
    yield_interval_ms: u64,
    sha256_backend: Sha256Backend,
    sha256_verify_threads: usize,
    pipeline_mode: DiskRestorePipelineMode,
    evict_overlap_mode: DiskEvictOverlapMode,
    restore_thp_1183: bool,
    states: HashMap<u64, StreamingEvictState>,
    staging: Vec<u8>,
    last_evict_timings: StreamingEvictTimings,
    last_restore_timings: Cell<StreamingRestoreTimings>,
    permit_pool: &'static AtomicUsize,
}

impl StreamingDiskEvictor {
    /// Issue `#1670`: Creates an owned read-only handle pointing to the same eviction directory
    /// and process-wide `Sha256WorkerPermit` pool so a background restore worker can verify and
    /// read `.evict.bin` snapshots without holding `&mut StreamingDiskParkStore`.
    pub fn spawn_reader_handle_1670(&self, session_ids: &[u64]) -> Self {
        let mut states = HashMap::with_capacity(session_ids.len());
        for &sid in session_ids {
            if let Some(st) = self.states.get(&sid).cloned() {
                states.insert(sid, st);
            }
        }
        Self {
            dir: self.dir.clone(),
            staging_bytes: self.staging_bytes,
            yield_interval_ms: self.yield_interval_ms,
            sha256_backend: self.sha256_backend,
            sha256_verify_threads: self.sha256_verify_threads,
            pipeline_mode: self.pipeline_mode,
            evict_overlap_mode: self.evict_overlap_mode,
            restore_thp_1183: self.restore_thp_1183,
            states,
            staging: Vec::new(),
            last_evict_timings: StreamingEvictTimings::default(),
            last_restore_timings: Cell::new(StreamingRestoreTimings::default()),
            permit_pool: self.permit_pool,
        }
    }

    pub fn open(
        dir: impl AsRef<Path>,
        staging_bytes: usize,
        yield_interval_ms: u64,
    ) -> Result<Self, String> {
        Self::open_checked(dir, staging_bytes, yield_interval_ms, true)
    }

    /// Opens a `StreamingDiskEvictor` with `#683` fail-closed Linux `statfs` `TMPFS_MAGIC` /
    /// `RAMFS_MAGIC` validation before creating any directory on disk (`#846`).
    pub fn open_checked(
        dir: impl AsRef<Path>,
        staging_bytes: usize,
        yield_interval_ms: u64,
        allow_volatile_fs: bool,
    ) -> Result<Self, String> {
        let dir = dir.as_ref().to_path_buf();
        check_backing_fs_not_volatile(&dir, allow_volatile_fs)?;
        create_dir_all_private_0700(&dir)
            .map_err(|e| format!("create streaming evict dir {}: {e}", dir.display()))?;
        let cap =
            crate::generated_low_ir::nvme_clamp_evict_staging_bytes_1022_ir(staging_bytes as u64)
                as usize;
        let default_verify_threads = crate::generated_low_ir::nvme_clamp_verify_threads_1022_ir(
            std::env::var("LEANSONIC_DISK_SHA256_THREADS")
                .ok()
                .and_then(|s| s.trim().parse::<u64>().ok())
                .unwrap_or((1 + MAX_EXTRA_SHA256_VERIFY_WORKERS) as u64),
        ) as usize;
        let default_restore_thp_1183 = matches!(
            std::env::var("LEANSONIC_DISK_RESTORE_THP")
                .ok()
                .as_deref()
                .map(|s| s.trim().to_ascii_lowercase())
                .as_deref(),
            Some("1" | "true" | "on" | "hugepage")
        );
        Ok(Self {
            dir,
            staging_bytes: cap,
            yield_interval_ms: yield_interval_ms.max(1),
            sha256_backend: Sha256Backend::Auto,
            sha256_verify_threads: default_verify_threads,
            pipeline_mode: DiskRestorePipelineMode::from_env_default(),
            evict_overlap_mode: DiskEvictOverlapMode::OverlapWriteSha,
            restore_thp_1183: default_restore_thp_1183,
            states: HashMap::new(),
            staging: Vec::with_capacity(cap),
            last_evict_timings: StreamingEvictTimings::default(),
            last_restore_timings: Cell::new(StreamingRestoreTimings::default()),
            permit_pool: &ACTIVE_SHA256_VERIFY_WORKERS,
        })
    }

    #[inline]
    pub fn set_sha256_backend(&mut self, backend: Sha256Backend) {
        self.sha256_backend = backend;
    }

    #[inline]
    pub fn sha256_backend(&self) -> Sha256Backend {
        self.sha256_backend
    }

    #[inline]
    pub fn set_sha256_verify_threads(&mut self, threads: usize) {
        self.sha256_verify_threads =
            crate::generated_low_ir::nvme_clamp_verify_threads_1022_ir(threads as u64) as usize;
    }

    #[inline]
    pub fn sha256_verify_threads(&self) -> usize {
        self.sha256_verify_threads
    }

    #[inline]
    pub fn set_restore_pipeline_mode(&mut self, mode: DiskRestorePipelineMode) {
        self.pipeline_mode = mode;
    }

    #[inline]
    pub fn restore_pipeline_mode(&self) -> DiskRestorePipelineMode {
        self.pipeline_mode
    }

    #[inline]
    pub fn set_evict_overlap_mode(&mut self, mode: DiskEvictOverlapMode) {
        self.evict_overlap_mode = mode;
    }

    #[inline]
    pub fn evict_overlap_mode(&self) -> DiskEvictOverlapMode {
        self.evict_overlap_mode
    }

    #[inline]
    pub fn set_restore_thp_enabled(&mut self, enabled: bool) {
        self.restore_thp_1183 = enabled;
    }

    #[inline]
    pub fn restore_thp_enabled(&self) -> bool {
        self.restore_thp_1183
    }

    #[inline]
    pub fn last_evict_timings(&self) -> StreamingEvictTimings {
        self.last_evict_timings
    }

    #[inline]
    pub fn last_restore_timings(&self) -> StreamingRestoreTimings {
        self.last_restore_timings.get()
    }

    #[inline]
    pub fn state(&self, session_id: u64) -> StreamingEvictState {
        self.states
            .get(&session_id)
            .copied()
            .unwrap_or(StreamingEvictState::Idle)
    }

    #[inline]
    pub fn staging_bytes(&self) -> usize {
        self.staging_bytes
    }

    #[inline]
    pub fn can_restore(&self, session_id: u64) -> bool {
        crate::generated_low_ir::nvme_evict_state_can_restore_1022_ir(self.state(session_id).tag())
    }

    fn final_path(&self, session_id: u64) -> PathBuf {
        self.dir.join(format!("sess_{session_id:016x}.evict.bin"))
    }

    fn tmp_path(&self, session_id: u64) -> PathBuf {
        self.dir.join(format!("sess_{session_id:016x}.evict.tmp"))
    }

    /// Streams `total_cells` cells (each `cell_bytes`) to NVMe using bounded staging RAM,
    /// freeing cells after each chunk and yielding to foreground decode every `<= yield_interval_ms`.
    #[allow(clippy::too_many_arguments)]
    pub fn evict_session_streaming(
        &mut self,
        session_id: u64,
        total_cells: usize,
        cell_bytes: usize,
        mut read_cell: impl FnMut(usize, &mut [u8]) -> Result<(), String>,
        mut on_cell_freed: impl FnMut(usize),
        mut on_yield: impl FnMut(StreamingEvictProgress) -> Result<(), String>,
    ) -> Result<StreamingEvictReceipt, String> {
        if !crate::generated_low_ir::nvme_evict_state_can_start_1022_ir(
            self.state(session_id).tag(),
        ) {
            return Err(format!("session {session_id} is already evicting"));
        }
        if !crate::generated_low_ir::nvme_evict_cell_bytes_valid_1022_ir(
            cell_bytes as u64,
            self.staging_bytes as u64,
        ) {
            return Err(format!(
                "invalid cell_bytes {cell_bytes} for staging_bytes {}",
                self.staging_bytes
            ));
        }
        let total_bytes = total_cells
            .checked_mul(cell_bytes)
            .ok_or("evict session total_bytes overflow")?;

        self.states
            .insert(session_id, StreamingEvictState::Evicting);
        let tmp = self.tmp_path(session_id);
        let fin = self.final_path(session_id);

        let res = (|| -> Result<StreamingEvictReceipt, String> {
            let mut file = create_file_private_0600(&tmp)
                .map_err(|e| format!("create evict tmp {}: {e}", tmp.display()))?;
            let mut hdr = [0u8; 24];
            hdr[0..8].copy_from_slice(EVICT_MAGIC);
            hdr[8..16].copy_from_slice(&session_id.to_le_bytes());
            hdr[16..24].copy_from_slice(&(total_bytes as u64).to_le_bytes());
            file.write_all(&hdr)
                .map_err(|e| format!("write evict header: {e}"))?;

            let cells_per_chunk = (self.staging_bytes / cell_bytes).max(1);
            let total_chunks_est = total_cells.div_ceil(cells_per_chunk);
            let mut file_off: u64 = 24;
            let mut cell_idx = 0usize;
            let mut bytes_written = 0usize;
            let mut chunks_written = 0usize;
            let mut yield_count = 0usize;
            let mut hash_accum = Vec::with_capacity(total_chunks_est.saturating_mul(64));
            let mut last_yield = std::time::Instant::now();
            let t_total = std::time::Instant::now();
            let mut d2h_read_ms = 0.0f64;
            let mut write_ms = 0.0f64;
            let mut sha_ms = 0.0f64;

            while cell_idx < total_cells {
                let take = (total_cells - cell_idx).min(cells_per_chunk);
                let chunk_len = take * cell_bytes;
                self.staging.resize(chunk_len, 0u8);
                let t_r = std::time::Instant::now();
                for k in 0..take {
                    read_cell(
                        cell_idx + k,
                        &mut self.staging[k * cell_bytes..(k + 1) * cell_bytes],
                    )?;
                }
                d2h_read_ms += t_r.elapsed().as_secs_f64() * 1e3;
                let t_w = std::time::Instant::now();
                file.write_all(&self.staging[..chunk_len])
                    .map_err(|e| format!("write evict chunk: {e}"))?;
                evict_fadvise_dontneed(&file, file_off, chunk_len);
                write_ms += t_w.elapsed().as_secs_f64() * 1e3;
                // Chain per-chunk SHA-256 digests so memory stays O(chunks) instead of O(session).
                let t_s = std::time::Instant::now();
                let chunk_hex =
                    sha256_ascii_hex_with_backend(&self.staging[..chunk_len], self.sha256_backend);
                hash_accum.extend_from_slice(&chunk_hex);
                sha_ms += t_s.elapsed().as_secs_f64() * 1e3;
                file_off += chunk_len as u64;
                bytes_written += chunk_len;
                chunks_written += 1;

                // Incrementally release VRAM/RAM ownership for every flushed cell.
                for k in 0..take {
                    on_cell_freed(cell_idx + k);
                }
                cell_idx += take;

                // Cooperative decode yield every `yield_interval_ms` or between multi-chunk writes.
                if cell_idx < total_cells
                    && (last_yield.elapsed().as_millis() as u64 >= self.yield_interval_ms
                        || chunks_written > 0)
                {
                    yield_count += 1;
                    on_yield(StreamingEvictProgress {
                        session_id,
                        chunks_written,
                        bytes_written,
                        total_bytes,
                        cells_freed: cell_idx,
                        total_cells,
                    })?;
                    last_yield = std::time::Instant::now();
                }
            }

            let t_s_fin = std::time::Instant::now();
            let payload_sha256 = sha256_hex_with_backend(&hash_accum, self.sha256_backend);
            sha_ms += t_s_fin.elapsed().as_secs_f64() * 1e3;
            let t_sync = std::time::Instant::now();
            file.write_all(payload_sha256.as_bytes())
                .map_err(|e| format!("write evict sha256 footer: {e}"))?;
            file.sync_data()
                .map_err(|e| format!("sync evict tmp: {e}"))?;
            drop(file);
            fs::rename(&tmp, &fin).map_err(|e| format!("commit evict file: {e}"))?;
            let sync_rename_ms = t_sync.elapsed().as_secs_f64() * 1e3;
            self.last_evict_timings = StreamingEvictTimings {
                d2h_read_ms,
                write_ms,
                sha_ms,
                join_wait_ms: 0.0,
                sync_rename_ms,
                total_ms: t_total.elapsed().as_secs_f64() * 1e3,
                ..Default::default()
            };

            Ok(StreamingEvictReceipt {
                session_id,
                total_bytes,
                total_cells,
                chunks_written,
                yield_count,
                payload_sha256,
            })
        })();

        match res {
            Ok(receipt) => {
                self.states
                    .insert(session_id, StreamingEvictState::Committed);
                Ok(receipt)
            }
            Err(e) => {
                let _ = fs::remove_file(&tmp);
                self.states.insert(session_id, StreamingEvictState::Aborted);
                Err(e)
            }
        }
    }

    /// Restores a committed Disk-Tier session with full SHA-256 integrity verification (`0-ULP`).
    /// Returns `Ok(None)` if the session is still `Evicting`, `Aborted`, missing, or corrupted.
    pub fn restore_session(
        &self,
        session_id: u64,
        cell_bytes: usize,
    ) -> Result<Option<Vec<u8>>, String> {
        if !self.can_restore(session_id) {
            return Ok(None);
        }
        let t_total = std::time::Instant::now();
        let fin = self.final_path(session_id);
        let t_read = std::time::Instant::now();
        let Ok(raw) = fs::read(&fin) else {
            return Ok(None);
        };
        let read_ms = t_read.elapsed().as_secs_f64() * 1e3;
        if raw.len() < 24 + 64 || &raw[0..8] != EVICT_MAGIC {
            return Ok(None);
        }
        let sid = u64::from_le_bytes(raw[8..16].try_into().unwrap());
        let Ok(total_bytes) = usize::try_from(u64::from_le_bytes(raw[16..24].try_into().unwrap()))
        else {
            return Ok(None);
        };
        let Some(payload_end) = 24usize.checked_add(total_bytes) else {
            return Ok(None);
        };
        let Some(expected_len) = payload_end.checked_add(64) else {
            return Ok(None);
        };
        if sid != session_id || raw.len() != expected_len {
            return Ok(None);
        }
        let payload = &raw[24..payload_end];
        let stored_sha = &raw[payload_end..];
        let cells_per_chunk = (self.staging_bytes / cell_bytes.max(1)).max(1);
        let chunk_stride = cells_per_chunk * cell_bytes.max(1);
        let total_chunks_est = payload.len().div_ceil(chunk_stride.max(1));
        let mut hash_accum = Vec::with_capacity(total_chunks_est.saturating_mul(64));
        let t_sha = std::time::Instant::now();
        let mut off = 0usize;
        while off < payload.len() {
            let end = (off + chunk_stride).min(payload.len());
            let chunk_hex = sha256_ascii_hex_with_backend(&payload[off..end], self.sha256_backend);
            hash_accum.extend_from_slice(&chunk_hex);
            off = end;
        }
        let computed = sha256_hex_with_backend(&hash_accum, self.sha256_backend);
        let sha_ms = t_sha.elapsed().as_secs_f64() * 1e3;
        if computed.as_bytes() != stored_sha {
            return Ok(None);
        }
        let t_copy = std::time::Instant::now();
        let out = payload.to_vec();
        let copy_ms = t_copy.elapsed().as_secs_f64() * 1e3;
        self.last_restore_timings.set(StreamingRestoreTimings {
            read_ms,
            sha_ms,
            copy_ms,
            queue_wait_ms: 0.0,
            total_ms: t_total.elapsed().as_secs_f64() * 1e3,
        });
        Ok(Some(out))
    }

    /// Streams an arbitrary-length byte payload (`total_bytes`) directly to NVMe in bounded
    /// `<= staging_bytes` (`<= 32 MiB`) chunks (`#846`), issuing `POSIX_FADV_DONTNEED`,
    /// chained per-chunk SHA-256 integrity footer, cooperative `on_yield` every `<= yield_interval_ms`,
    /// and atomic `.tmp -> .evict.bin` commit (removing `.tmp` and marking `Aborted` on any error).
    pub fn evict_stream_bytes(
        &mut self,
        session_id: u64,
        total_bytes: usize,
        mut read_chunk: impl FnMut(usize, &mut [u8]) -> Result<(), String>,
        mut on_yield: impl FnMut(StreamingEvictProgress) -> Result<(), String>,
    ) -> Result<StreamingEvictReceipt, String> {
        if !crate::generated_low_ir::nvme_evict_state_can_start_1022_ir(
            self.state(session_id).tag(),
        ) {
            return Err(format!("session {session_id} is already evicting"));
        }
        if total_bytes == 0 {
            return Err("streaming disk eviction refuses empty 0-byte payload".to_string());
        }
        self.states
            .insert(session_id, StreamingEvictState::Evicting);
        let tmp = self.tmp_path(session_id);
        let fin = self.final_path(session_id);

        let res = (|| -> Result<StreamingEvictReceipt, String> {
            let mut file = create_file_private_0600(&tmp)
                .map_err(|e| format!("create evict tmp {}: {e}", tmp.display()))?;
            let mut hdr = [0u8; 24];
            hdr[0..8].copy_from_slice(EVICT_MAGIC);
            hdr[8..16].copy_from_slice(&session_id.to_le_bytes());
            hdr[16..24].copy_from_slice(&(total_bytes as u64).to_le_bytes());
            file.write_all(&hdr)
                .map_err(|e| format!("write evict header: {e}"))?;

            let chunk_cap = self.staging_bytes;
            let total_chunks = total_bytes.div_ceil(chunk_cap);
            let mut file_off: u64 = 24;
            let mut off = 0usize;
            let mut chunks_written = 0usize;
            let mut yield_count = 0usize;
            let mut hash_accum = Vec::with_capacity(total_chunks.saturating_mul(64));
            let mut last_yield = std::time::Instant::now();
            let t_total = std::time::Instant::now();
            let mut d2h_read_ms = 0.0f64;
            let mut write_ms = 0.0f64;
            let mut sha_ms = 0.0f64;
            let mut join_wait_ms = 0.0f64;
            let backend = self.sha256_backend;
            let evict_mode = self.evict_overlap_mode;
            let avail_cpus = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1);

            // Issue #919: Overlap `file.write_all` (caller) with 1 scoped SHA-256 worker reading
            // the same `Arc<Vec<u8>>` staging chunk (`Arc::get_mut` guarantees exclusive ownership
            // before every `read_chunk` — zero copies, zero early reuse). Restore has priority:
            // acquire 1 permit ONLY when `ACTIVE_SHA256_VERIFY_WORKERS == 0` and `total_chunks >= 2`.
            let want_worker = evict_mode != DiskEvictOverlapMode::SerialInline
                && avail_cpus >= 2
                && total_chunks >= 2;
            let permit = if want_worker {
                Sha256WorkerPermit::try_acquire_if_idle_in(self.permit_pool)
            } else {
                Sha256WorkerPermit {
                    pool: self.permit_pool,
                    reserved: 0,
                }
            };

            if permit.reserved == 1 {
                use std::sync::{Arc, Condvar, Mutex};

                type EvictJob = (Arc<Vec<u8>>, usize);
                type EvictDone = ([u8; 64], f64);

                let req_slot: (Mutex<(Option<EvictJob>, bool)>, Condvar) =
                    (Mutex::new((None, false)), Condvar::new());
                let resp_slot: (Mutex<Option<EvictDone>>, Condvar) =
                    (Mutex::new(None), Condvar::new());

                let staging_vec = std::mem::take(&mut self.staging);
                let mut staging_arc = Arc::new(staging_vec);
                let mut loop_res: Result<(), String> = Ok(());
                let mut worker_panicked = false;

                std::thread::scope(|scope| {
                    let (req_lock, req_cv) = &req_slot;
                    let (resp_lock, resp_cv) = &resp_slot;
                    let handle_res =
                        std::thread::Builder::new().spawn_scoped(scope, move || loop {
                            let job = {
                                let mut g = req_lock.lock().unwrap();
                                while g.0.is_none() && !g.1 {
                                    g = req_cv.wait(g).unwrap();
                                }
                                g.0.take()
                            };
                            let Some((buf_arc, take)) = job else {
                                break;
                            };
                            let ts = std::time::Instant::now();
                            let hex = sha256_ascii_hex_with_backend(&buf_arc[..take], backend);
                            let dt = ts.elapsed().as_secs_f64() * 1e3;
                            // Release shared `Arc` reference BEFORE signalling completion so caller's
                            // `Arc::get_mut` is guaranteed to observe `strong_count == 1`!
                            drop(buf_arc);
                            let mut rg = resp_lock.lock().unwrap();
                            *rg = Some((hex, dt));
                            resp_cv.notify_one();
                        });

                    match handle_res {
                        Err(e) => {
                            loop_res = Err(format!("evict SHA-256 worker spawn failed: {e}"));
                        }
                        Ok(handle) => {
                            while off < total_bytes {
                                let take = (total_bytes - off).min(chunk_cap);
                                let buf_mut = Arc::get_mut(&mut staging_arc).ok_or_else(|| {
                                    "evict staging Arc not exclusive before read_chunk".to_string()
                                });
                                let buf_mut = match buf_mut {
                                    Ok(b) => b,
                                    Err(e) => {
                                        loop_res = Err(e);
                                        break;
                                    }
                                };
                                buf_mut.resize(take, 0u8);
                                let t_r = std::time::Instant::now();
                                if let Err(e) = read_chunk(off, &mut buf_mut[..take]) {
                                    loop_res = Err(e);
                                    break;
                                }
                                d2h_read_ms += t_r.elapsed().as_secs_f64() * 1e3;

                                if evict_mode == DiskEvictOverlapMode::OverlapWriteSha {
                                    // Arm B: dispatch SHA worker FIRST, then write_all concurrently!
                                    {
                                        let mut g = req_lock.lock().unwrap();
                                        g.0 = Some((Arc::clone(&staging_arc), take));
                                        req_cv.notify_one();
                                    }
                                    let t_w = std::time::Instant::now();
                                    let w_err = file
                                        .write_all(&staging_arc[..take])
                                        .map_err(|e| format!("write evict chunk: {e}"));
                                    if w_err.is_ok() {
                                        evict_fadvise_dontneed(&file, file_off, take);
                                    }
                                    write_ms += t_w.elapsed().as_secs_f64() * 1e3;

                                    // Always wait for worker to finish and release its Arc before handling error/next chunk.
                                    let t_j = std::time::Instant::now();
                                    let (chunk_hex, worker_sha_ms) = {
                                        let mut rg = resp_lock.lock().unwrap();
                                        while rg.is_none() {
                                            rg = resp_cv.wait(rg).unwrap();
                                        }
                                        rg.take().unwrap()
                                    };
                                    join_wait_ms += t_j.elapsed().as_secs_f64() * 1e3;
                                    sha_ms += worker_sha_ms;
                                    if let Err(e) = w_err {
                                        loop_res = Err(e);
                                        break;
                                    }
                                    hash_accum.extend_from_slice(&chunk_hex);
                                } else {
                                    // Arm C (`SerialWorkerSha` control): write FIRST, then worker SHA.
                                    let t_w = std::time::Instant::now();
                                    if let Err(e) = file
                                        .write_all(&staging_arc[..take])
                                        .map_err(|e| format!("write evict chunk: {e}"))
                                    {
                                        loop_res = Err(e);
                                        break;
                                    }
                                    evict_fadvise_dontneed(&file, file_off, take);
                                    write_ms += t_w.elapsed().as_secs_f64() * 1e3;

                                    let t_j = std::time::Instant::now();
                                    {
                                        let mut g = req_lock.lock().unwrap();
                                        g.0 = Some((Arc::clone(&staging_arc), take));
                                        req_cv.notify_one();
                                    }
                                    let (chunk_hex, worker_sha_ms) = {
                                        let mut rg = resp_lock.lock().unwrap();
                                        while rg.is_none() {
                                            rg = resp_cv.wait(rg).unwrap();
                                        }
                                        rg.take().unwrap()
                                    };
                                    join_wait_ms += t_j.elapsed().as_secs_f64() * 1e3;
                                    sha_ms += worker_sha_ms;
                                    hash_accum.extend_from_slice(&chunk_hex);
                                }

                                file_off += take as u64;
                                off += take;
                                chunks_written += 1;

                                if off < total_bytes
                                    && (last_yield.elapsed().as_millis() as u64
                                        >= self.yield_interval_ms
                                        || chunks_written > 0)
                                {
                                    yield_count += 1;
                                    if let Err(e) = on_yield(StreamingEvictProgress {
                                        session_id,
                                        chunks_written,
                                        bytes_written: off,
                                        total_bytes,
                                        cells_freed: chunks_written,
                                        total_cells: total_chunks,
                                    }) {
                                        loop_res = Err(e);
                                        break;
                                    }
                                    last_yield = std::time::Instant::now();
                                }
                            }

                            // Signal clean shutdown & join worker before unwrapping `staging_arc`.
                            {
                                let mut g = req_lock.lock().unwrap();
                                g.1 = true;
                                req_cv.notify_one();
                            }
                            if handle.join().is_err() {
                                worker_panicked = true;
                            }
                        }
                    }
                });
                drop(permit);
                self.staging = match Arc::try_unwrap(staging_arc) {
                    Ok(v) => v,
                    Err(_) => Vec::with_capacity(chunk_cap),
                };
                if worker_panicked {
                    return Err("evict SHA-256 worker panicked".to_string());
                }
                loop_res?;
            } else {
                drop(permit);
                while off < total_bytes {
                    let take = (total_bytes - off).min(chunk_cap);
                    self.staging.resize(take, 0u8);
                    let t_r = std::time::Instant::now();
                    read_chunk(off, &mut self.staging[..take])?;
                    d2h_read_ms += t_r.elapsed().as_secs_f64() * 1e3;
                    let t_w = std::time::Instant::now();
                    file.write_all(&self.staging[..take])
                        .map_err(|e| format!("write evict chunk: {e}"))?;
                    evict_fadvise_dontneed(&file, file_off, take);
                    write_ms += t_w.elapsed().as_secs_f64() * 1e3;
                    let t_s = std::time::Instant::now();
                    let chunk_hex = sha256_ascii_hex_with_backend(&self.staging[..take], backend);
                    hash_accum.extend_from_slice(&chunk_hex);
                    sha_ms += t_s.elapsed().as_secs_f64() * 1e3;
                    file_off += take as u64;
                    off += take;
                    chunks_written += 1;

                    if off < total_bytes
                        && (last_yield.elapsed().as_millis() as u64 >= self.yield_interval_ms
                            || chunks_written > 0)
                    {
                        yield_count += 1;
                        on_yield(StreamingEvictProgress {
                            session_id,
                            chunks_written,
                            bytes_written: off,
                            total_bytes,
                            cells_freed: chunks_written,
                            total_cells: total_chunks,
                        })?;
                        last_yield = std::time::Instant::now();
                    }
                }
            }

            let t_s_fin = std::time::Instant::now();
            let payload_sha256 = sha256_hex_with_backend(&hash_accum, backend);
            sha_ms += t_s_fin.elapsed().as_secs_f64() * 1e3;
            let t_sync = std::time::Instant::now();
            file.write_all(payload_sha256.as_bytes())
                .map_err(|e| format!("write evict sha256 footer: {e}"))?;
            file.sync_data()
                .map_err(|e| format!("sync evict tmp: {e}"))?;
            drop(file);
            fs::rename(&tmp, &fin).map_err(|e| format!("commit evict file: {e}"))?;
            let sync_rename_ms = t_sync.elapsed().as_secs_f64() * 1e3;
            self.last_evict_timings = StreamingEvictTimings {
                d2h_read_ms,
                write_ms,
                sha_ms,
                join_wait_ms,
                sync_rename_ms,
                total_ms: t_total.elapsed().as_secs_f64() * 1e3,
                ..Default::default()
            };

            Ok(StreamingEvictReceipt {
                session_id,
                total_bytes,
                total_cells: total_chunks,
                chunks_written,
                yield_count,
                payload_sha256,
            })
        })();

        match res {
            Ok(receipt) => {
                self.states
                    .insert(session_id, StreamingEvictState::Committed);
                Ok(receipt)
            }
            Err(e) => {
                let _ = fs::remove_file(&tmp);
                self.states.insert(session_id, StreamingEvictState::Aborted);
                Err(e)
            }
        }
    }

    /// Issue `#1163` / `#1168` / `#1174`: Full-byte streaming comparison of an existing committed
    /// `.evict.bin` (`session_id`) against a seekable incoming GPU byte stream (`read_chunk`) using
    /// ONLY the existing `<= 32 MiB` `self.staging` buffer split across `<= 8` lanes.
    ///
    /// Never trusts hash alone: validates file length, 24-byte header, EVERY payload byte,
    /// chunk-chained SHA-256 at exact original `self.staging_bytes` (`32 MiB`) boundaries
    /// against both the 64-byte footer and `expected_payload_sha256`, strict EOF (0 trailing
    /// bytes), unchanged pinned `(dev, ino)` + `nlink > 0`, and kernel-verified inode content
    /// stability before allowing skip-write reuse.
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn verify_existing_session_exact_1163(
        &mut self,
        session_id: u64,
        total_bytes: usize,
        expected_payload_sha256: &str,
        inject_concurrent_swap: bool,
        inject_no_watcher: bool,
        read_chunk: &mut impl FnMut(usize, &mut [u8]) -> Result<(), String>,
        on_yield: &mut impl FnMut(StreamingEvictProgress) -> Result<(), String>,
    ) -> VerifySkipOutcome1163 {
        let t_total = std::time::Instant::now();
        if inject_no_watcher {
            return verify_skip_no_watcher_fallback_1174(t_total.elapsed().as_secs_f64() * 1e3);
        }
        let mut old_read_ms = 0.0f64;
        let mut d2h_read_ms = 0.0f64;
        let mut compare_ms = 0.0f64;
        let mut sha_ms = 0.0f64;
        let make_timings = |old_read_ms: f64,
                            d2h_read_ms: f64,
                            compare_ms: f64,
                            sha_ms: f64,
                            hit: bool|
         -> StreamingEvictTimings {
            StreamingEvictTimings {
                d2h_read_ms,
                write_ms: 0.0,
                sha_ms,
                join_wait_ms: 0.0,
                sync_rename_ms: 0.0,
                total_ms: t_total.elapsed().as_secs_f64() * 1e3,
                old_read_ms,
                compare_ms,
                verify_skip_attempted: true,
                verify_skip_hit: hit,
            }
        };

        let chunk_cap = self.staging_bytes;
        let half_cap = chunk_cap / 2;
        if half_cap == 0 || chunk_cap > MAX_EVICT_STAGING_BYTES {
            return VerifySkipOutcome1163::Corrupt {
                timings: make_timings(old_read_ms, d2h_read_ms, compare_ms, sha_ms, false),
            };
        }
        let Some(expected_file_len) = (total_bytes as u64)
            .checked_add(24)
            .and_then(|v| v.checked_add(64))
        else {
            return VerifySkipOutcome1163::Corrupt {
                timings: make_timings(old_read_ms, d2h_read_ms, compare_ms, sha_ms, false),
            };
        };

        let fin = self.final_path(session_id);
        let t_open = std::time::Instant::now();
        // Issue #1168: Arm kernel-enforced inode mutation watch BEFORE reading byte 0 so any
        // same-inode in-place write during compare is deterministically rejected (fail-closed
        // fallback to `#1151` if no kernel watcher is available).
        #[cfg(target_os = "linux")]
        let Some(inode_watcher) = InodeMutationWatcher1168::arm_before_open(&fin) else {
            old_read_ms += t_open.elapsed().as_secs_f64() * 1e3;
            return VerifySkipOutcome1163::ConcurrentSwap {
                timings: make_timings(old_read_ms, d2h_read_ms, compare_ms, sha_ms, false),
            };
        };
        let Ok(mut file) = fs::File::open(&fin) else {
            old_read_ms += t_open.elapsed().as_secs_f64() * 1e3;
            return VerifySkipOutcome1163::Corrupt {
                timings: make_timings(old_read_ms, d2h_read_ms, compare_ms, sha_ms, false),
            };
        };
        #[cfg(target_os = "macos")]
        let Some(inode_watcher) = InodeMutationWatcher1168::arm_fd(&file) else {
            old_read_ms += t_open.elapsed().as_secs_f64() * 1e3;
            return VerifySkipOutcome1163::ConcurrentSwap {
                timings: make_timings(old_read_ms, d2h_read_ms, compare_ms, sha_ms, false),
            };
        };
        let Ok(pinned_meta) = file.metadata() else {
            old_read_ms += t_open.elapsed().as_secs_f64() * 1e3;
            return VerifySkipOutcome1163::Corrupt {
                timings: make_timings(old_read_ms, d2h_read_ms, compare_ms, sha_ms, false),
            };
        };
        #[cfg(unix)]
        let (pinned_dev_ino, pinned_timestamps) = {
            use std::os::unix::fs::MetadataExt;
            (
                (pinned_meta.dev(), pinned_meta.ino()),
                (
                    pinned_meta.mtime(),
                    pinned_meta.mtime_nsec(),
                    pinned_meta.ctime(),
                    pinned_meta.ctime_nsec(),
                ),
            )
        };
        #[cfg(target_os = "linux")]
        {
            // Verify `inotify` attached to the exact opened inode before reading byte 0.
            use std::os::unix::fs::MetadataExt;
            let bound_ok = fs::metadata(&fin)
                .map(|m| (m.dev(), m.ino()) == pinned_dev_ino)
                .unwrap_or(false)
                && inode_watcher.is_unmodified();
            if !bound_ok {
                old_read_ms += t_open.elapsed().as_secs_f64() * 1e3;
                return VerifySkipOutcome1163::ConcurrentSwap {
                    timings: make_timings(old_read_ms, d2h_read_ms, compare_ms, sha_ms, false),
                };
            }
        }
        if pinned_meta.len() != expected_file_len {
            old_read_ms += t_open.elapsed().as_secs_f64() * 1e3;
            return VerifySkipOutcome1163::Corrupt {
                timings: make_timings(old_read_ms, d2h_read_ms, compare_ms, sha_ms, false),
            };
        }

        let mut hdr = [0u8; 24];
        if file.read_exact(&mut hdr).is_err() {
            old_read_ms += t_open.elapsed().as_secs_f64() * 1e3;
            return VerifySkipOutcome1163::Corrupt {
                timings: make_timings(old_read_ms, d2h_read_ms, compare_ms, sha_ms, false),
            };
        }
        old_read_ms += t_open.elapsed().as_secs_f64() * 1e3;

        let hdr_sid = u64::from_le_bytes(hdr[8..16].try_into().unwrap());
        let hdr_total = u64::from_le_bytes(hdr[16..24].try_into().unwrap());
        let header_valid =
            &hdr[0..8] == EVICT_MAGIC && hdr_sid == session_id && hdr_total == total_bytes as u64;
        if !header_valid {
            return VerifySkipOutcome1163::Corrupt {
                timings: make_timings(old_read_ms, d2h_read_ms, compare_ms, sha_ms, false),
            };
        }

        // Reuse existing `self.staging` (strictly <= 32 MiB, 0 B extra staging allocation).
        // On Unix with >= 2 chunks and sufficient staging, run up to 8 chunk-interleaved compare
        // lanes (`lanes * (stripe_disk + stripe_gpu) <= chunk_cap <= 32 MiB`) so `pread`, full
        // `memcmp`, and `Sha256Incremental` run in parallel across distinct 32 MiB chunk boundaries
        // while the main thread issues offset-based D2H `read_chunk` and `100 ms` cooperative yields.
        let backend = self.sha256_backend;
        let total_chunks = total_bytes.div_ceil(chunk_cap);
        let mut hash_accum = Vec::with_capacity(total_chunks.saturating_mul(64));
        let mut last_yield = std::time::Instant::now();
        let mut yield_count = 0usize;

        #[cfg(unix)]
        let parallel_lanes = if total_chunks >= 2 && chunk_cap >= 16 * 1024 {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .clamp(1, 8)
                .min(total_chunks)
        } else {
            1
        };
        #[cfg(not(unix))]
        let parallel_lanes = 1usize;

        #[cfg(unix)]
        if parallel_lanes >= 2 {
            use std::os::unix::fs::FileExt;
            use std::sync::atomic::AtomicBool;
            use std::sync::{Condvar, Mutex};

            let stripe_cap = chunk_cap / (2 * parallel_lanes);
            let needed_staging = 2 * parallel_lanes * stripe_cap;
            if self.staging.len() < needed_staging {
                self.staging.resize(needed_staging, 0u8);
            }
            let staging_slice = &mut self.staging[..needed_staging];

            struct StripeJob1163 {
                stream_off: usize,
                len: usize,
                start_chunk: bool,
                finish_chunk: bool,
            }
            enum WorkerEvent1163 {
                Ok(Option<[u8; 64]>),
                Mismatch(usize),
                Corrupt,
            }
            struct LaneState1163<'a> {
                gpu_buf: Option<&'a mut [u8]>,
                job: Option<StripeJob1163>,
                event: Option<WorkerEvent1163>,
                shutdown: bool,
                old_read_ms: f64,
                compare_ms: f64,
                sha_ms: f64,
            }

            let mut disk_slices: Vec<&mut [u8]> = Vec::with_capacity(parallel_lanes);
            let mut lane_locks: Vec<(Mutex<LaneState1163<'_>>, Condvar)> =
                Vec::with_capacity(parallel_lanes);
            let mut rem_slice = staging_slice;
            for _ in 0..parallel_lanes {
                let (pair, rest) = rem_slice.split_at_mut(2 * stripe_cap);
                rem_slice = rest;
                let (d_buf, g_buf) = pair.split_at_mut(stripe_cap);
                disk_slices.push(d_buf);
                lane_locks.push((
                    Mutex::new(LaneState1163 {
                        gpu_buf: Some(g_buf),
                        job: None,
                        event: None,
                        shutdown: false,
                        old_read_ms: 0.0,
                        compare_ms: 0.0,
                        sha_ms: 0.0,
                    }),
                    Condvar::new(),
                ));
            }

            let abort_flag = AtomicBool::new(false);
            let file_ref = &file;
            let locks_ref = &lane_locks;
            let abort_ref = &abort_flag;
            let mut early_outcome: Option<VerifySkipOutcome1163> = None;

            std::thread::scope(|s| {
                for (lane_idx, disk_buf) in disk_slices.into_iter().enumerate() {
                    s.spawn(move || {
                        let (mtx, cv) = &locks_ref[lane_idx];
                        let mut hasher = Sha256Incremental::new(backend);
                        loop {
                            let (job, gpu_buf) = {
                                let mut g = mtx.lock().unwrap();
                                while g.job.is_none() && !g.shutdown {
                                    g = cv.wait(g).unwrap();
                                }
                                if g.shutdown {
                                    break;
                                }
                                let job = g.job.take().unwrap();
                                let gpu_buf = g.gpu_buf.take().unwrap();
                                (job, gpu_buf)
                            };

                            let (ev, or_ms, cmp_ms, s_ms) = if abort_ref.load(Ordering::Relaxed) {
                                (WorkerEvent1163::Ok(None), 0.0, 0.0, 0.0)
                            } else {
                                if job.start_chunk {
                                    hasher = Sha256Incremental::new(backend);
                                }
                                let t_or = std::time::Instant::now();
                                let read_ok = file_ref
                                    .read_exact_at(
                                        &mut disk_buf[..job.len],
                                        24u64 + job.stream_off as u64,
                                    )
                                    .is_ok();
                                let or_ms = t_or.elapsed().as_secs_f64() * 1e3;
                                if !read_ok {
                                    abort_ref.store(true, Ordering::Relaxed);
                                    (WorkerEvent1163::Corrupt, or_ms, 0.0, 0.0)
                                } else {
                                    let t_cmp = std::time::Instant::now();
                                    let eq = disk_buf[..job.len] == gpu_buf[..job.len];
                                    let cmp_ms = t_cmp.elapsed().as_secs_f64() * 1e3;
                                    if !eq {
                                        abort_ref.store(true, Ordering::Relaxed);
                                        (
                                            WorkerEvent1163::Mismatch(job.stream_off),
                                            or_ms,
                                            cmp_ms,
                                            0.0,
                                        )
                                    } else {
                                        let t_s = std::time::Instant::now();
                                        hasher.update(&disk_buf[..job.len]);
                                        let hex = if job.finish_chunk {
                                            let finished = std::mem::replace(
                                                &mut hasher,
                                                Sha256Incremental::new(backend),
                                            );
                                            Some(finished.finalize_ascii_hex())
                                        } else {
                                            None
                                        };
                                        let s_ms = t_s.elapsed().as_secs_f64() * 1e3;
                                        (WorkerEvent1163::Ok(hex), or_ms, cmp_ms, s_ms)
                                    }
                                }
                            };

                            let mut g = mtx.lock().unwrap();
                            g.old_read_ms += or_ms;
                            g.compare_ms += cmp_ms;
                            g.sha_ms += s_ms;
                            g.gpu_buf = Some(gpu_buf);
                            g.event = Some(ev);
                            cv.notify_one();
                        }
                    });
                }

                // Drive waves of up to `parallel_lanes` distinct 32 MiB chunks simultaneously.
                let mut wave_chunk = 0usize;
                'waves: while wave_chunk < total_chunks {
                    let active = (total_chunks - wave_chunk).min(parallel_lanes);
                    let mut wave_digests: Vec<Option<[u8; 64]>> = vec![None; active];
                    let max_stripes = chunk_cap.div_ceil(stripe_cap);
                    let mut in_flight = vec![false; active];

                    for stripe_idx in 0..max_stripes {
                        let sub_off = stripe_idx * stripe_cap;
                        for lane in 0..active {
                            let c_idx = wave_chunk + lane;
                            let c_base = c_idx * chunk_cap;
                            let c_len = (total_bytes - c_base).min(chunk_cap);
                            if sub_off >= c_len {
                                continue;
                            }
                            let take = (c_len - sub_off).min(stripe_cap);
                            let (mtx, cv) = &locks_ref[lane];

                            // Reclaim lane buffer from previous stripe (if any) & check worker result.
                            let gpu_buf = {
                                let mut g = mtx.lock().unwrap();
                                while g.gpu_buf.is_none() || (in_flight[lane] && g.event.is_none())
                                {
                                    g = cv.wait(g).unwrap();
                                }
                                if in_flight[lane] {
                                    in_flight[lane] = false;
                                    match g.event.take().unwrap() {
                                        WorkerEvent1163::Ok(Some(hex)) => {
                                            wave_digests[lane] = Some(hex);
                                        }
                                        WorkerEvent1163::Ok(None) => {}
                                        WorkerEvent1163::Mismatch(off) => {
                                            early_outcome = Some(VerifySkipOutcome1163::Mismatch {
                                                offset: off,
                                                timings: StreamingEvictTimings::default(),
                                            });
                                        }
                                        WorkerEvent1163::Corrupt => {
                                            early_outcome = Some(VerifySkipOutcome1163::Corrupt {
                                                timings: StreamingEvictTimings::default(),
                                            });
                                        }
                                    }
                                }
                                g.gpu_buf.take().unwrap()
                            };

                            if early_outcome.is_some() || abort_ref.load(Ordering::Relaxed) {
                                let mut g = mtx.lock().unwrap();
                                g.gpu_buf = Some(gpu_buf);
                                break 'waves;
                            }

                            let t_d2h = std::time::Instant::now();
                            let d2h_res = read_chunk(c_base + sub_off, &mut gpu_buf[..take]);
                            d2h_read_ms += t_d2h.elapsed().as_secs_f64() * 1e3;
                            if let Err(err) = d2h_res {
                                abort_ref.store(true, Ordering::Relaxed);
                                let mut g = mtx.lock().unwrap();
                                g.gpu_buf = Some(gpu_buf);
                                early_outcome = Some(VerifySkipOutcome1163::CallbackError {
                                    err,
                                    timings: StreamingEvictTimings::default(),
                                });
                                break 'waves;
                            }

                            let mut g = mtx.lock().unwrap();
                            g.gpu_buf = Some(gpu_buf);
                            g.job = Some(StripeJob1163 {
                                stream_off: c_base + sub_off,
                                len: take,
                                start_chunk: stripe_idx == 0,
                                finish_chunk: sub_off + take == c_len,
                            });
                            in_flight[lane] = true;
                            cv.notify_one();
                        }

                        if last_yield.elapsed().as_millis() as u64 >= self.yield_interval_ms {
                            yield_count += 1;
                            if let Err(err) = on_yield(StreamingEvictProgress {
                                session_id,
                                chunks_written: 0,
                                bytes_written: 0,
                                total_bytes,
                                cells_freed: 0,
                                total_cells: total_chunks,
                            }) {
                                abort_ref.store(true, Ordering::Relaxed);
                                early_outcome = Some(VerifySkipOutcome1163::CallbackError {
                                    err,
                                    timings: StreamingEvictTimings::default(),
                                });
                                break 'waves;
                            }
                            last_yield = std::time::Instant::now();
                        }
                    }

                    // Drain all lanes in this wave in deterministic chunk order.
                    for lane in 0..active {
                        if !in_flight[lane] {
                            continue;
                        }
                        let (mtx, cv) = &locks_ref[lane];
                        let mut g = mtx.lock().unwrap();
                        while g.event.is_none() {
                            g = cv.wait(g).unwrap();
                        }
                        in_flight[lane] = false;
                        match g.event.take().unwrap() {
                            WorkerEvent1163::Ok(Some(hex)) => {
                                wave_digests[lane] = Some(hex);
                            }
                            WorkerEvent1163::Ok(None) => {}
                            WorkerEvent1163::Mismatch(off) => {
                                if early_outcome.is_none() {
                                    early_outcome = Some(VerifySkipOutcome1163::Mismatch {
                                        offset: off,
                                        timings: StreamingEvictTimings::default(),
                                    });
                                }
                            }
                            WorkerEvent1163::Corrupt => {
                                if early_outcome.is_none() {
                                    early_outcome = Some(VerifySkipOutcome1163::Corrupt {
                                        timings: StreamingEvictTimings::default(),
                                    });
                                }
                            }
                        }
                    }

                    if early_outcome.is_some() {
                        break 'waves;
                    }
                    for digest in wave_digests {
                        let Some(hex) = digest else {
                            early_outcome = Some(VerifySkipOutcome1163::Corrupt {
                                timings: StreamingEvictTimings::default(),
                            });
                            break 'waves;
                        };
                        hash_accum.extend_from_slice(&hex);
                    }
                    wave_chunk += active;
                    if wave_chunk < total_chunks {
                        yield_count += 1;
                        if let Err(err) = on_yield(StreamingEvictProgress {
                            session_id,
                            chunks_written: 0,
                            bytes_written: 0,
                            total_bytes,
                            cells_freed: 0,
                            total_cells: total_chunks,
                        }) {
                            abort_ref.store(true, Ordering::Relaxed);
                            early_outcome = Some(VerifySkipOutcome1163::CallbackError {
                                err,
                                timings: StreamingEvictTimings::default(),
                            });
                            break 'waves;
                        }
                        last_yield = std::time::Instant::now();
                    }
                }

                // Wait for any in-flight workers, collect per-lane timings, and shut down cleanly.
                for (mtx, cv) in locks_ref {
                    let mut g = mtx.lock().unwrap();
                    while g.gpu_buf.is_none() {
                        g = cv.wait(g).unwrap();
                    }
                    if let Some(ev) = g.event.take() {
                        if early_outcome.is_none() {
                            match ev {
                                WorkerEvent1163::Mismatch(off) => {
                                    early_outcome = Some(VerifySkipOutcome1163::Mismatch {
                                        offset: off,
                                        timings: StreamingEvictTimings::default(),
                                    });
                                }
                                WorkerEvent1163::Corrupt => {
                                    early_outcome = Some(VerifySkipOutcome1163::Corrupt {
                                        timings: StreamingEvictTimings::default(),
                                    });
                                }
                                WorkerEvent1163::Ok(_) => {}
                            }
                        }
                    }
                    g.shutdown = true;
                    cv.notify_one();
                }
            });

            // Aggregate per-lane work as parallel-equivalent max across lanes (reflects wall contribution).
            let mut max_or = 0.0f64;
            let mut max_cmp = 0.0f64;
            let mut max_sha = 0.0f64;
            for (mtx, _) in &lane_locks {
                let g = mtx.lock().unwrap();
                max_or = max_or.max(g.old_read_ms);
                max_cmp = max_cmp.max(g.compare_ms);
                max_sha = max_sha.max(g.sha_ms);
            }
            old_read_ms += max_or;
            compare_ms += max_cmp;
            sha_ms += max_sha;

            if let Some(out) = early_outcome {
                let t = make_timings(old_read_ms, d2h_read_ms, compare_ms, sha_ms, false);
                return match out {
                    VerifySkipOutcome1163::Mismatch { offset, .. } => {
                        VerifySkipOutcome1163::Mismatch { offset, timings: t }
                    }
                    VerifySkipOutcome1163::Corrupt { .. } => {
                        VerifySkipOutcome1163::Corrupt { timings: t }
                    }
                    VerifySkipOutcome1163::CallbackError { err, .. } => {
                        VerifySkipOutcome1163::CallbackError { err, timings: t }
                    }
                    other => other,
                };
            }
            // Seek `file` to the exact start of the 64-byte footer (`24 + total_bytes`) for footer + EOF check.
            use std::io::{Seek, SeekFrom};
            if file
                .seek(SeekFrom::Start(24u64 + total_bytes as u64))
                .is_err()
            {
                return VerifySkipOutcome1163::Corrupt {
                    timings: make_timings(old_read_ms, d2h_read_ms, compare_ms, sha_ms, false),
                };
            }
        } else {
            // Single-lane fallback (tiny payloads / single chunk / non-Unix).
            let needed_staging = half_cap * 2;
            if self.staging.len() < needed_staging {
                self.staging.resize(needed_staging, 0u8);
            }
            let mut chunk_off = 0usize;
            while chunk_off < total_bytes {
                let chunk_len = (total_bytes - chunk_off).min(chunk_cap);
                let mut chunk_hasher = Sha256Incremental::new(backend);
                let mut sub_off = 0usize;
                while sub_off < chunk_len {
                    let take = (chunk_len - sub_off).min(half_cap);
                    let (disk_half, gpu_half) =
                        self.staging[..needed_staging].split_at_mut(half_cap);
                    let disk_buf = &mut disk_half[..take];
                    let gpu_buf = &mut gpu_half[..take];

                    let t_or = std::time::Instant::now();
                    let read_ok = file.read_exact(disk_buf).is_ok();
                    old_read_ms += t_or.elapsed().as_secs_f64() * 1e3;
                    if !read_ok {
                        return VerifySkipOutcome1163::Corrupt {
                            timings: make_timings(
                                old_read_ms,
                                d2h_read_ms,
                                compare_ms,
                                sha_ms,
                                false,
                            ),
                        };
                    }

                    let t_d2h = std::time::Instant::now();
                    if let Err(err) = read_chunk(chunk_off + sub_off, gpu_buf) {
                        d2h_read_ms += t_d2h.elapsed().as_secs_f64() * 1e3;
                        return VerifySkipOutcome1163::CallbackError {
                            err,
                            timings: make_timings(
                                old_read_ms,
                                d2h_read_ms,
                                compare_ms,
                                sha_ms,
                                false,
                            ),
                        };
                    }
                    d2h_read_ms += t_d2h.elapsed().as_secs_f64() * 1e3;

                    let t_cmp = std::time::Instant::now();
                    let eq = disk_buf == gpu_buf;
                    compare_ms += t_cmp.elapsed().as_secs_f64() * 1e3;
                    if !eq {
                        return VerifySkipOutcome1163::Mismatch {
                            offset: chunk_off + sub_off,
                            timings: make_timings(
                                old_read_ms,
                                d2h_read_ms,
                                compare_ms,
                                sha_ms,
                                false,
                            ),
                        };
                    }

                    let t_sha = std::time::Instant::now();
                    chunk_hasher.update(disk_buf);
                    sha_ms += t_sha.elapsed().as_secs_f64() * 1e3;

                    sub_off += take;
                    if chunk_off + sub_off < total_bytes
                        && last_yield.elapsed().as_millis() as u64 >= self.yield_interval_ms
                    {
                        yield_count += 1;
                        if let Err(err) = on_yield(StreamingEvictProgress {
                            session_id,
                            chunks_written: 0,
                            bytes_written: 0,
                            total_bytes,
                            cells_freed: 0,
                            total_cells: total_chunks,
                        }) {
                            return VerifySkipOutcome1163::CallbackError {
                                err,
                                timings: make_timings(
                                    old_read_ms,
                                    d2h_read_ms,
                                    compare_ms,
                                    sha_ms,
                                    false,
                                ),
                            };
                        }
                        last_yield = std::time::Instant::now();
                    }
                }

                let t_sha_c = std::time::Instant::now();
                let chunk_hex = chunk_hasher.finalize_ascii_hex();
                hash_accum.extend_from_slice(&chunk_hex);
                sha_ms += t_sha_c.elapsed().as_secs_f64() * 1e3;

                chunk_off += chunk_len;
                if chunk_off < total_bytes {
                    yield_count += 1;
                    if let Err(err) = on_yield(StreamingEvictProgress {
                        session_id,
                        chunks_written: 0,
                        bytes_written: 0,
                        total_bytes,
                        cells_freed: 0,
                        total_cells: total_chunks,
                    }) {
                        return VerifySkipOutcome1163::CallbackError {
                            err,
                            timings: make_timings(
                                old_read_ms,
                                d2h_read_ms,
                                compare_ms,
                                sha_ms,
                                false,
                            ),
                        };
                    }
                    last_yield = std::time::Instant::now();
                }
            }
        }

        let t_foot = std::time::Instant::now();
        let mut footer = [0u8; 64];
        if file.read_exact(&mut footer).is_err() {
            old_read_ms += t_foot.elapsed().as_secs_f64() * 1e3;
            return VerifySkipOutcome1163::Corrupt {
                timings: make_timings(old_read_ms, d2h_read_ms, compare_ms, sha_ms, false),
            };
        }
        let mut trailing = [0u8; 1];
        let strict_eof = matches!(file.read(&mut trailing), Ok(0));
        old_read_ms += t_foot.elapsed().as_secs_f64() * 1e3;

        let t_sha_f = std::time::Instant::now();
        let payload_sha256 = sha256_hex_with_backend(&hash_accum, backend);
        sha_ms += t_sha_f.elapsed().as_secs_f64() * 1e3;

        let footer_sha_matches = footer.as_slice() == payload_sha256.as_bytes();
        let registered_sha_matches = payload_sha256 == expected_payload_sha256;

        let (inode_unchanged, timestamps_unchanged) = if inject_concurrent_swap {
            (false, false)
        } else {
            let (path_ok, path_ts_ok) = match fs::metadata(&fin) {
                Ok(cur_meta) => {
                    #[cfg(unix)]
                    {
                        use std::os::unix::fs::MetadataExt;
                        let id_ok = (cur_meta.dev(), cur_meta.ino()) == pinned_dev_ino
                            && cur_meta.len() == expected_file_len;
                        let ts_ok = (
                            cur_meta.mtime(),
                            cur_meta.mtime_nsec(),
                            cur_meta.ctime(),
                            cur_meta.ctime_nsec(),
                        ) == pinned_timestamps;
                        (id_ok, ts_ok)
                    }
                    #[cfg(not(unix))]
                    {
                        (cur_meta.len() == expected_file_len, false)
                    }
                }
                Err(_) => (false, false),
            };
            let (fd_ok, fd_ts_ok) = match file.metadata() {
                Ok(fd_meta) => {
                    #[cfg(unix)]
                    {
                        use std::os::unix::fs::MetadataExt;
                        let id_ok = fd_meta.nlink() > 0 && fd_meta.len() == expected_file_len;
                        let ts_ok = (
                            fd_meta.mtime(),
                            fd_meta.mtime_nsec(),
                            fd_meta.ctime(),
                            fd_meta.ctime_nsec(),
                        ) == pinned_timestamps;
                        (id_ok, ts_ok)
                    }
                    #[cfg(not(unix))]
                    {
                        (fd_meta.len() == expected_file_len, false)
                    }
                }
                Err(_) => (false, false),
            };
            (path_ok && fd_ok, path_ts_ok && fd_ts_ok)
        };
        let content_stable =
            !inject_concurrent_swap && timestamps_unchanged && inode_watcher.is_unmodified();

        if !crate::generated_low_ir::can_commit_same_key_skip_write_1163_ir(
            header_valid,
            true,
            footer_sha_matches,
            registered_sha_matches,
            strict_eof,
            inode_unchanged,
            content_stable,
        ) {
            if !inode_unchanged || !content_stable {
                return VerifySkipOutcome1163::ConcurrentSwap {
                    timings: make_timings(old_read_ms, d2h_read_ms, compare_ms, sha_ms, false),
                };
            }
            return VerifySkipOutcome1163::Corrupt {
                timings: make_timings(old_read_ms, d2h_read_ms, compare_ms, sha_ms, false),
            };
        }

        let timings = make_timings(old_read_ms, d2h_read_ms, compare_ms, sha_ms, true);
        self.last_evict_timings = timings;
        VerifySkipOutcome1163::Matched {
            receipt: StreamingEvictReceipt {
                session_id,
                total_bytes,
                total_cells: total_chunks,
                chunks_written: 0,
                yield_count,
                payload_sha256,
            },
        }
    }

    /// Issue `#1174`: Non-Linux/macOS fail-closed stub (no kernel inode mutation watcher).
    /// Always declines zero-write skip and routes cleanly to `#1151` normal overwrite without
    /// referencing OS-specific watcher bindings or leaving unreachable code.
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn verify_existing_session_exact_1163(
        &mut self,
        _session_id: u64,
        _total_bytes: usize,
        _expected_payload_sha256: &str,
        _inject_concurrent_swap: bool,
        _inject_no_watcher: bool,
        _read_chunk: &mut impl FnMut(usize, &mut [u8]) -> Result<(), String>,
        _on_yield: &mut impl FnMut(StreamingEvictProgress) -> Result<(), String>,
    ) -> VerifySkipOutcome1163 {
        verify_skip_no_watcher_fallback_1174(0.0)
    }

    /// Restores a byte-streamed committed session with full chunk-chained SHA-256 verification
    /// (`0-ULP`, fail-closed `Ok(None)` on any corruption/truncation/missing file; `#846`).
    pub fn restore_stream_bytes(&self, session_id: u64) -> Result<Option<Vec<u8>>, String> {
        self.restore_session(session_id, self.staging_bytes)
    }

    /// Drops Linux OS page-cache pages for a committed `.evict.bin` file (`POSIX_FADV_DONTNEED`)
    /// so cold-cache NVMe read latency can be measured cleanly without root (`#862`).
    pub fn drop_session_page_cache(&self, session_id: u64) {
        if let Ok(file) = fs::File::open(self.final_path(session_id)) {
            evict_fadvise_dontneed(&file, 0, 0);
        }
    }

    /// Directly reads a committed `.evict.bin` session into its final `(kv_bytes, rec_bytes)`
    /// buffers without allocating full-payload intermediate `Vec` copies (`#862`).
    ///
    /// Invariants (proven in `spec/LeanSonic/Proofs/DiskRestoreSplitEquiv.lean`):
    /// - Validates `EVICT_MAGIC`, `session_id`, `header.total_bytes == expected_kv_len + expected_rec_len`,
    ///   and exact file length `24 + total + 64` using checked arithmetic BEFORE allocating.
    /// - Reads directly via `read_exact` (retries `EINTR`, fails closed on short read / EOF) and
    ///   rejects trailing bytes after the 64-byte footer.
    /// - Verifies chunk-chained SHA-256 over `KV || recurrent` at identical `staging_bytes`
    ///   boundaries, borrowing the existing `<= 32 MiB` `self.staging` buffer for the at-most-one
    ///   chunk that straddles `expected_kv_len`.
    #[allow(clippy::type_complexity)]
    pub fn restore_stream_bytes_into_pair(
        &mut self,
        session_id: u64,
        expected_kv_len: usize,
        expected_rec_len: usize,
    ) -> Result<Option<(Vec<u8>, Vec<u8>)>, String> {
        if !self.can_restore(session_id) {
            return Ok(None);
        }
        let Some(expected_total) = expected_kv_len.checked_add(expected_rec_len) else {
            return Ok(None);
        };
        let Some(expected_file_len) = (expected_total as u64)
            .checked_add(24)
            .and_then(|v| v.checked_add(64))
        else {
            return Ok(None);
        };

        let t_total = std::time::Instant::now();
        let fin = self.final_path(session_id);
        let t_read = std::time::Instant::now();
        let Ok(mut file) = fs::File::open(&fin) else {
            return Ok(None);
        };
        let Ok(meta) = file.metadata() else {
            return Ok(None);
        };
        if meta.len() != expected_file_len {
            return Ok(None);
        }
        let mut hdr = [0u8; 24];
        if file.read_exact(&mut hdr).is_err() {
            return Ok(None);
        }
        if &hdr[0..8] != EVICT_MAGIC {
            return Ok(None);
        }
        let sid = u64::from_le_bytes(hdr[8..16].try_into().unwrap());
        let hdr_total = u64::from_le_bytes(hdr[16..24].try_into().unwrap());
        if sid != session_id || hdr_total != expected_total as u64 {
            return Ok(None);
        }

        // Allocate ONLY the two final destination buffers after full header/length verification.
        let mut kv_bytes = vec![0u8; expected_kv_len];
        let mut rec_bytes = vec![0u8; expected_rec_len];
        // Issue #1183 (default OFF, opt-in `LEANSONIC_DISK_RESTORE_THP=1`): best-effort
        // `MADV_HUGEPAGE` on strictly contained 2 MiB-aligned inner range BEFORE first touch.
        advise_hugepage_inner_1183(&mut kv_bytes, self.restore_thp_1183);
        advise_hugepage_inner_1183(&mut rec_bytes, self.restore_thp_1183);
        let chunk_stride = self.staging_bytes.max(1);
        let total_chunks = expected_total.div_ceil(chunk_stride);
        let mut hash_accum = vec![0u8; total_chunks.saturating_mul(64)];
        let backend = self.sha256_backend;
        let avail_cpus = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);

        // Issue #1173 (Opt-in Arms B & C): distribute `pread` + immediate per-chunk SHA-256 across
        // up to 4 existing threads (caller + <= 3 `Sha256WorkerPermit`s) using strictly disjoint
        // `split_at_mut` slices and positional `read_at` (never advances fd cursor), then verify
        // footer at `24 + expected_total` and strict EOF at `24 + expected_total + 64` after full join.
        #[cfg(unix)]
        {
            let try_parallel_pread =
                crate::generated_low_ir::nvme_should_use_parallel_pread_restore_1173_ir(
                    self.pipeline_mode.is_parallel_pread_1173(),
                    self.sha256_verify_threads as u64,
                    avail_cpus as u64,
                    total_chunks as u64,
                );
            if try_parallel_pread {
                use std::os::unix::fs::FileExt;
                use std::sync::atomic::AtomicBool;

                fn pread_exact_at_1173(
                    file: &fs::File,
                    mut buf: &mut [u8],
                    mut off: u64,
                ) -> Result<(), std::io::Error> {
                    while !buf.is_empty() {
                        match file.read_at(buf, off) {
                            Ok(0) => {
                                return Err(std::io::Error::new(
                                    std::io::ErrorKind::UnexpectedEof,
                                    "short pread on NVMe restore",
                                ));
                            }
                            Ok(n) => {
                                let (_, rest) = buf.split_at_mut(n);
                                buf = rest;
                                off = off.checked_add(n as u64).ok_or_else(|| {
                                    std::io::Error::new(
                                        std::io::ErrorKind::InvalidInput,
                                        "pread offset overflow",
                                    )
                                })?;
                            }
                            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                            Err(e) => return Err(e),
                        }
                    }
                    Ok(())
                }

                fn pread_check_eof_1173(file: &fs::File, off: u64) -> bool {
                    let mut trailing = [0u8; 1];
                    loop {
                        match file.read_at(&mut trailing, off) {
                            Ok(0) => return true,
                            Ok(_) => return false,
                            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                            Err(_) => return false,
                        }
                    }
                }

                let want_total = self
                    .sha256_verify_threads
                    .min(avail_cpus)
                    .min(total_chunks)
                    .min(1 + MAX_EXTRA_SHA256_VERIFY_WORKERS);
                let permit = Sha256WorkerPermit::try_acquire_in(
                    self.permit_pool,
                    want_total.saturating_sub(1),
                );
                let workers = crate::generated_low_ir::nvme_parallel_pread_workers_1173_ir(
                    self.sha256_verify_threads as u64,
                    avail_cpus as u64,
                    total_chunks as u64,
                    permit.reserved as u64,
                ) as usize;

                if workers >= 2 {
                    struct ChunkTask1173<'a> {
                        file_off: u64,
                        kv_slice: &'a mut [u8],
                        rec_slice: &'a mut [u8],
                        hash_slot: &'a mut [u8],
                    }

                    let use_interleaved =
                        self.pipeline_mode == DiskRestorePipelineMode::ParallelPreadInterleaved4T;
                    let use_staging_copy = self.pipeline_mode
                        == DiskRestorePipelineMode::ParallelPreadContig4TStagingCopy;

                    let boundary_take = if use_staging_copy
                        && expected_kv_len > 0
                        && expected_kv_len < expected_total
                    {
                        let idx = expected_kv_len / chunk_stride;
                        let off = idx * chunk_stride;
                        let end = (off + chunk_stride).min(expected_total);
                        if off < expected_kv_len && end > expected_kv_len {
                            end - off
                        } else {
                            0
                        }
                    } else {
                        0
                    };
                    if boundary_take > 0 {
                        self.staging.resize(boundary_take, 0u8);
                    }

                    // Build statically disjoint per-chunk mutable slices using `split_at_mut`.
                    let mut buckets: Vec<Vec<ChunkTask1173<'_>>> =
                        (0..workers).map(|_| Vec::new()).collect();
                    let mut kv_rest: &mut [u8] = &mut kv_bytes;
                    let mut rec_rest: &mut [u8] = &mut rec_bytes;
                    let mut hash_rest: &mut [u8] = &mut hash_accum;
                    let mut offset_overflow = false;
                    let mut boundary_worker: Option<usize> = None;

                    for cidx in 0..total_chunks {
                        let Some(off) = cidx.checked_mul(chunk_stride) else {
                            offset_overflow = true;
                            break;
                        };
                        let Some(file_off) = 24u64.checked_add(off as u64) else {
                            offset_overflow = true;
                            break;
                        };
                        debug_assert_eq!(
                            file_off,
                            crate::generated_low_ir::nvme_chunk_file_offset_1173_ir(
                                cidx as u64,
                                chunk_stride as u64
                            )
                        );
                        let end = off.saturating_add(chunk_stride).min(expected_total);
                        let take = end - off;
                        let (hash_slot, h_tail) = hash_rest.split_at_mut(64);
                        hash_rest = h_tail;

                        let (kv_slice, rec_slice): (&mut [u8], &mut [u8]) =
                            if end <= expected_kv_len {
                                let (k_chunk, k_tail) = kv_rest.split_at_mut(take);
                                kv_rest = k_tail;
                                (k_chunk, &mut [])
                            } else if off < expected_kv_len {
                                let kv_part = expected_kv_len - off;
                                let rec_part = end - expected_kv_len;
                                let (k_chunk, k_tail) = kv_rest.split_at_mut(kv_part);
                                kv_rest = k_tail;
                                let (r_chunk, r_tail) = rec_rest.split_at_mut(rec_part);
                                rec_rest = r_tail;
                                (k_chunk, r_chunk)
                            } else {
                                let (r_chunk, r_tail) = rec_rest.split_at_mut(take);
                                rec_rest = r_tail;
                                (&mut [], r_chunk)
                            };

                        let owner = if use_interleaved {
                            cidx % workers
                        } else {
                            let mut found = workers - 1;
                            for j in 0..workers {
                                let s = crate::generated_low_ir::nvme_contig_chunk_start_1173_ir(
                                    j as u64,
                                    total_chunks as u64,
                                    workers as u64,
                                ) as usize;
                                let e = crate::generated_low_ir::nvme_contig_chunk_end_1173_ir(
                                    j as u64,
                                    total_chunks as u64,
                                    workers as u64,
                                ) as usize;
                                if cidx >= s && cidx < e {
                                    found = j;
                                    break;
                                }
                            }
                            found
                        };
                        if !kv_slice.is_empty() && !rec_slice.is_empty() {
                            boundary_worker = Some(owner);
                        }
                        buckets[owner].push(ChunkTask1173 {
                            file_off,
                            kv_slice,
                            rec_slice,
                            hash_slot,
                        });
                    }

                    if offset_overflow {
                        drop(permit);
                        return Ok(None);
                    }

                    let abort_flag = AtomicBool::new(false);
                    let io_corrupt_flag = AtomicBool::new(false);
                    let file_ref = &file;
                    let abort_ref = &abort_flag;
                    let corrupt_ref = &io_corrupt_flag;
                    let mut boundary_buf_opt: Option<&mut [u8]> = if boundary_take > 0 {
                        Some(&mut self.staging[..boundary_take])
                    } else {
                        None
                    };

                    let run_bucket = |tasks: Vec<ChunkTask1173<'_>>,
                                      mut bbuf: Option<&mut [u8]>|
                     -> (f64, f64) {
                        let mut r_ms = 0.0f64;
                        let mut s_ms = 0.0f64;
                        for task in tasks {
                            if abort_ref.load(Ordering::Acquire) {
                                break;
                            }
                            let tr = std::time::Instant::now();
                            if !task.kv_slice.is_empty()
                                && pread_exact_at_1173(file_ref, task.kv_slice, task.file_off)
                                    .is_err()
                            {
                                corrupt_ref.store(true, Ordering::Release);
                                abort_ref.store(true, Ordering::Release);
                                break;
                            }
                            if !task.rec_slice.is_empty() {
                                let Some(rec_off) =
                                    task.file_off.checked_add(task.kv_slice.len() as u64)
                                else {
                                    corrupt_ref.store(true, Ordering::Release);
                                    abort_ref.store(true, Ordering::Release);
                                    break;
                                };
                                if pread_exact_at_1173(file_ref, task.rec_slice, rec_off).is_err() {
                                    corrupt_ref.store(true, Ordering::Release);
                                    abort_ref.store(true, Ordering::Release);
                                    break;
                                }
                            }
                            r_ms += tr.elapsed().as_secs_f64() * 1e3;

                            let ts = std::time::Instant::now();
                            let hex = if task.rec_slice.is_empty() {
                                sha256_ascii_hex_with_backend(task.kv_slice, backend)
                            } else if task.kv_slice.is_empty() {
                                sha256_ascii_hex_with_backend(task.rec_slice, backend)
                            } else if let Some(ref mut scratch) = bbuf {
                                let kp = task.kv_slice.len();
                                let rp = task.rec_slice.len();
                                scratch[..kp].copy_from_slice(task.kv_slice);
                                scratch[kp..kp + rp].copy_from_slice(task.rec_slice);
                                sha256_ascii_hex_with_backend(&scratch[..kp + rp], backend)
                            } else {
                                let mut inc = Sha256Incremental::new(backend);
                                inc.update(task.kv_slice);
                                inc.update(task.rec_slice);
                                inc.finalize_ascii_hex()
                            };
                            task.hash_slot.copy_from_slice(&hex);
                            s_ms += ts.elapsed().as_secs_f64() * 1e3;
                        }
                        (r_ms, s_ms)
                    };

                    let mut spawn_err: Option<String> = None;
                    let mut join_err = false;
                    let mut max_read_ms = 0.0f64;
                    let mut max_sha_ms = 0.0f64;

                    let mut bucket_iter = buckets.into_iter().enumerate();
                    let (_, caller_tasks) = bucket_iter.next().unwrap();
                    let caller_bbuf = if boundary_worker == Some(0) {
                        boundary_buf_opt.take()
                    } else {
                        None
                    };

                    std::thread::scope(|scope| {
                        let mut handles = Vec::with_capacity(workers.saturating_sub(1));
                        for (w_idx, tasks) in bucket_iter {
                            let w_bbuf = if boundary_worker == Some(w_idx) {
                                boundary_buf_opt.take()
                            } else {
                                None
                            };
                            match std::thread::Builder::new()
                                .spawn_scoped(scope, move || run_bucket(tasks, w_bbuf))
                            {
                                Ok(h) => handles.push(h),
                                Err(e) => {
                                    abort_ref.store(true, Ordering::Release);
                                    spawn_err = Some(format!(
                                        "parallel pread NVMe restore worker spawn failed (not file corruption): {e}"
                                    ));
                                    break;
                                }
                            }
                        }

                        if spawn_err.is_none() {
                            let (cr, cs) = run_bucket(caller_tasks, caller_bbuf);
                            max_read_ms = max_read_ms.max(cr);
                            max_sha_ms = max_sha_ms.max(cs);
                        }

                        for h in handles {
                            match h.join() {
                                Ok((wr, ws)) => {
                                    max_read_ms = max_read_ms.max(wr);
                                    max_sha_ms = max_sha_ms.max(ws);
                                }
                                Err(_) => {
                                    join_err = true;
                                }
                            }
                        }
                    });
                    drop(permit);

                    if let Some(err) = spawn_err {
                        return Err(err);
                    }
                    if join_err {
                        return Err(
                            "parallel pread NVMe restore worker panicked (not file corruption)"
                                .to_string(),
                        );
                    }
                    if io_corrupt_flag.load(Ordering::Acquire) {
                        return Ok(None);
                    }

                    // Positional footer & strict EOF verification at `24 + expected_total` AFTER full join.
                    let Some(footer_off) = 24u64.checked_add(expected_total as u64) else {
                        return Ok(None);
                    };
                    debug_assert_eq!(
                        footer_off,
                        crate::generated_low_ir::nvme_footer_file_offset_1173_ir(
                            expected_total as u64
                        )
                    );
                    let mut stored_sha = [0u8; 64];
                    if pread_exact_at_1173(&file, &mut stored_sha, footer_off).is_err() {
                        return Ok(None);
                    }
                    let Some(eof_off) = footer_off.checked_add(64) else {
                        return Ok(None);
                    };
                    if !pread_check_eof_1173(&file, eof_off) {
                        return Ok(None);
                    }

                    let t_final = std::time::Instant::now();
                    let computed = sha256_hex_with_backend(&hash_accum, backend);
                    let final_sha_ms = t_final.elapsed().as_secs_f64() * 1e3;
                    if computed.as_bytes() != stored_sha {
                        return Ok(None);
                    }
                    self.last_restore_timings.set(StreamingRestoreTimings {
                        read_ms: max_read_ms,
                        sha_ms: max_sha_ms + final_sha_ms,
                        copy_ms: 0.0,
                        queue_wait_ms: 0.0,
                        total_ms: t_total.elapsed().as_secs_f64() * 1e3,
                    });
                    return Ok(Some((kv_bytes, rec_bytes)));
                }
                drop(permit);
            }
        }

        // Issue #910 (Arm B): overlap sequential `chunk_stride` (32 MiB) `read_exact` with 3
        // scoped SHA-256 workers (plus 4-way tail drain after EOF) sharing the process-wide
        // `Sha256WorkerPermit` (3 extra workers). Falls back to post-read path if `< 3` permits
        // are available, `total_chunks < MIN_PARALLEL_SHA256_CHUNKS`, or `< 4` CPUs.
        let try_pipeline = crate::generated_low_ir::nvme_should_use_pipelined_restore_1022_ir(
            self.pipeline_mode == DiskRestorePipelineMode::PipelinedRead1Sha3,
            self.sha256_verify_threads as u64,
            avail_cpus as u64,
            total_chunks as u64,
        );

        if try_pipeline {
            let permit = Sha256WorkerPermit::try_acquire_in(
                self.permit_pool,
                MAX_EXTRA_SHA256_VERIFY_WORKERS,
            );
            if permit.reserved == MAX_EXTRA_SHA256_VERIFY_WORKERS {
                use std::collections::VecDeque;
                use std::sync::{Condvar, Mutex};

                // Pre-size `self.staging` for the at-most-1 boundary chunk straddling
                // `expected_kv_len` BEFORE entering `std::thread::scope`.
                let boundary_take = if expected_kv_len > 0 && expected_kv_len < expected_total {
                    let idx = expected_kv_len / chunk_stride;
                    let off = idx * chunk_stride;
                    let end = (off + chunk_stride).min(expected_total);
                    if off < expected_kv_len && end > expected_kv_len {
                        end - off
                    } else {
                        0
                    }
                } else {
                    0
                };
                if boundary_take > 0 {
                    self.staging.resize(boundary_take, 0u8);
                }

                type HashJob<'a> = (&'a [u8], &'a mut [u8]);
                let queue_pair: (Mutex<(VecDeque<HashJob<'_>>, bool)>, Condvar, Condvar) = (
                    Mutex::new((
                        VecDeque::with_capacity(MAX_PIPELINED_SHA256_IN_FLIGHT),
                        false,
                    )),
                    Condvar::new(), // not_empty
                    Condvar::new(), // not_full
                );

                let mut io_corrupt = false;
                let mut spawn_err: Option<String> = None;
                let mut join_err = false;
                let mut stored_sha = [0u8; 64];
                let mut read_ms = 0.0f64;
                let mut sha_tail_ms = 0.0f64;
                let mut queue_wait_ms = 0.0f64;

                std::thread::scope(|scope| {
                    let (q_lock, cv_nonempty, cv_nonfull) = &queue_pair;
                    let mut handles = Vec::with_capacity(MAX_EXTRA_SHA256_VERIFY_WORKERS);
                    for _ in 0..MAX_EXTRA_SHA256_VERIFY_WORKERS {
                        match std::thread::Builder::new().spawn_scoped(scope, move || loop {
                            let job = {
                                let mut guard = q_lock.lock().unwrap();
                                while guard.0.is_empty() && !guard.1 {
                                    guard = cv_nonempty.wait(guard).unwrap();
                                }
                                let item = guard.0.pop_front();
                                if item.is_some() {
                                    cv_nonfull.notify_one();
                                }
                                item
                            };
                            match job {
                                Some((chunk_ro, out_slot)) => {
                                    let hex = sha256_ascii_hex_with_backend(chunk_ro, backend);
                                    out_slot.copy_from_slice(&hex);
                                }
                                None => break,
                            }
                        }) {
                            Ok(h) => handles.push(h),
                            Err(e) => {
                                spawn_err = Some(format!(
                                    "pipelined disk SHA-256 worker spawn failed (not file corruption): {e}"
                                ));
                                break;
                            }
                        }
                    }

                    if spawn_err.is_none() {
                        let mut kv_rest: &mut [u8] = &mut kv_bytes;
                        let mut rec_rest: &mut [u8] = &mut rec_bytes;
                        let mut hash_rest: &mut [u8] = &mut hash_accum;
                        let mut boundary_opt: Option<&mut [u8]> = if boundary_take > 0 {
                            Some(&mut self.staging[..boundary_take])
                        } else {
                            None
                        };

                        for cidx in 0..total_chunks {
                            let off = cidx * chunk_stride;
                            let end = (off + chunk_stride).min(expected_total);
                            let take = end - off;
                            let (out_slot, h_tail) = hash_rest.split_at_mut(64);
                            hash_rest = h_tail;

                            let chunk_ro: &[u8] = if end <= expected_kv_len {
                                let (chunk_mut, k_tail) = kv_rest.split_at_mut(take);
                                kv_rest = k_tail;
                                if file.read_exact(chunk_mut).is_err() {
                                    io_corrupt = true;
                                    break;
                                }
                                &*chunk_mut
                            } else if off < expected_kv_len {
                                let kv_part = expected_kv_len - off;
                                let rec_part = end - expected_kv_len;
                                let (k_chunk, k_tail) = kv_rest.split_at_mut(kv_part);
                                kv_rest = k_tail;
                                let (r_chunk, r_tail) = rec_rest.split_at_mut(rec_part);
                                rec_rest = r_tail;
                                if file.read_exact(k_chunk).is_err()
                                    || file.read_exact(r_chunk).is_err()
                                {
                                    io_corrupt = true;
                                    break;
                                }
                                let bbuf = boundary_opt.take().expect("at-most-1 boundary chunk");
                                bbuf[..kv_part].copy_from_slice(k_chunk);
                                bbuf[kv_part..take].copy_from_slice(r_chunk);
                                &*bbuf
                            } else {
                                let (chunk_mut, r_tail) = rec_rest.split_at_mut(take);
                                rec_rest = r_tail;
                                if file.read_exact(chunk_mut).is_err() {
                                    io_corrupt = true;
                                    break;
                                }
                                &*chunk_mut
                            };

                            let mut guard = q_lock.lock().unwrap();
                            if guard.0.len() >= MAX_PIPELINED_SHA256_IN_FLIGHT {
                                let tw = std::time::Instant::now();
                                while guard.0.len() >= MAX_PIPELINED_SHA256_IN_FLIGHT {
                                    guard = cv_nonfull.wait(guard).unwrap();
                                }
                                queue_wait_ms += tw.elapsed().as_secs_f64() * 1e3;
                            }
                            guard.0.push_back((chunk_ro, out_slot));
                            cv_nonempty.notify_one();
                        }

                        if !io_corrupt {
                            if file.read_exact(&mut stored_sha).is_err() {
                                io_corrupt = true;
                            } else {
                                let mut trailing = [0u8; 1];
                                match file.read(&mut trailing) {
                                    Ok(0) => {}
                                    _ => io_corrupt = true,
                                }
                            }
                        }
                        read_ms = t_read.elapsed().as_secs_f64() * 1e3;

                        // Close queue cleanly so workers drain remaining chunks and exit.
                        {
                            let mut guard = q_lock.lock().unwrap();
                            if io_corrupt {
                                guard.0.clear();
                            }
                            guard.1 = true;
                            cv_nonempty.notify_all();
                        }

                        // 4-way tail drain: reader thread helps hash any remaining queued chunks!
                        let t_tail = std::time::Instant::now();
                        if !io_corrupt {
                            loop {
                                let job = {
                                    let mut guard = q_lock.lock().unwrap();
                                    guard.0.pop_front()
                                };
                                match job {
                                    Some((chunk_ro, out_slot)) => {
                                        let hex = sha256_ascii_hex_with_backend(chunk_ro, backend);
                                        out_slot.copy_from_slice(&hex);
                                    }
                                    None => break,
                                }
                            }
                        }
                        for h in handles {
                            if h.join().is_err() {
                                join_err = true;
                            }
                        }
                        sha_tail_ms = t_tail.elapsed().as_secs_f64() * 1e3;
                    } else {
                        {
                            let mut guard = q_lock.lock().unwrap();
                            guard.1 = true;
                            cv_nonempty.notify_all();
                        }
                        for h in handles {
                            let _ = h.join();
                        }
                    }
                });
                drop(permit);

                if let Some(err) = spawn_err {
                    return Err(err);
                }
                if join_err {
                    return Err(
                        "pipelined disk SHA-256 worker panicked (not file corruption)".to_string(),
                    );
                }
                if io_corrupt {
                    return Ok(None);
                }
                let t_final = std::time::Instant::now();
                let computed = sha256_hex_with_backend(&hash_accum, backend);
                let sha_ms = sha_tail_ms + t_final.elapsed().as_secs_f64() * 1e3;
                if computed.as_bytes() != stored_sha {
                    return Ok(None);
                }
                self.last_restore_timings.set(StreamingRestoreTimings {
                    read_ms,
                    sha_ms,
                    copy_ms: 0.0,
                    queue_wait_ms,
                    total_ms: t_total.elapsed().as_secs_f64() * 1e3,
                });
                return Ok(Some((kv_bytes, rec_bytes)));
            }
            drop(permit);
        }

        // Post-read path: Arm A (`PostRead4T`) or Arm C (`ChunkedPostRead4T`, identical read granularity).
        if self.pipeline_mode == DiskRestorePipelineMode::ChunkedPostRead4T {
            for chunk in kv_bytes.chunks_mut(chunk_stride) {
                if file.read_exact(chunk).is_err() {
                    return Ok(None);
                }
            }
            for chunk in rec_bytes.chunks_mut(chunk_stride) {
                if file.read_exact(chunk).is_err() {
                    return Ok(None);
                }
            }
        } else {
            if file.read_exact(&mut kv_bytes).is_err() {
                return Ok(None);
            }
            if file.read_exact(&mut rec_bytes).is_err() {
                return Ok(None);
            }
        }
        let mut stored_sha = [0u8; 64];
        if file.read_exact(&mut stored_sha).is_err() {
            return Ok(None);
        }
        // Fail closed on trailing extra bytes beyond the footer.
        let mut trailing = [0u8; 1];
        match file.read(&mut trailing) {
            Ok(0) => {}
            _ => return Ok(None),
        }
        let read_ms = t_read.elapsed().as_secs_f64() * 1e3;

        // Verify independent chunk SHA-256 across `KV || recurrent` at exact `staging_bytes` chunks,
        // parallelizing across up to 4 CPU threads (caller + <= 3 scoped workers, `#878`) with
        // zero input duplication and deterministic index-order footer reconstruction.
        let t_sha = std::time::Instant::now();

        // Pre-assemble the at-most-1 boundary chunk straddling `expected_kv_len` in `self.staging`
        // BEFORE borrowing `&kv_bytes`, `&rec_bytes`, and `&self.staging` read-only across threads.
        let boundary_chunk_idx = if expected_kv_len > 0 && expected_kv_len < expected_total {
            let idx = expected_kv_len / chunk_stride;
            let off = idx * chunk_stride;
            let end = (off + chunk_stride).min(expected_total);
            if off < expected_kv_len && end > expected_kv_len {
                let take = end - off;
                let kv_part = expected_kv_len - off;
                let rec_part = end - expected_kv_len;
                self.staging.resize(take, 0u8);
                self.staging[..kv_part].copy_from_slice(&kv_bytes[off..expected_kv_len]);
                self.staging[kv_part..take].copy_from_slice(&rec_bytes[..rec_part]);
                Some((idx, take))
            } else {
                None
            }
        } else {
            None
        };
        let boundary_slice: &[u8] = match boundary_chunk_idx {
            Some((_, take)) => &self.staging[..take],
            None => &[],
        };
        let boundary_idx_opt = boundary_chunk_idx.map(|(idx, _)| idx);
        let kv_ref: &[u8] = &kv_bytes;
        let rec_ref: &[u8] = &rec_bytes;

        let hash_range = |lo: usize, hi: usize, out_slot: &mut [u8]| {
            for (local_i, cidx) in (lo..hi).enumerate() {
                let off = cidx * chunk_stride;
                let end = (off + chunk_stride).min(expected_total);
                let chunk_slice: &[u8] = if Some(cidx) == boundary_idx_opt {
                    boundary_slice
                } else if end <= expected_kv_len {
                    &kv_ref[off..end]
                } else {
                    &rec_ref[off - expected_kv_len..end - expected_kv_len]
                };
                let hex = sha256_ascii_hex_with_backend(chunk_slice, backend);
                out_slot[local_i * 64..(local_i + 1) * 64].copy_from_slice(&hex);
            }
        };

        let want_total_threads = if self.sha256_verify_threads > 1
            && avail_cpus > 1
            && total_chunks >= MIN_PARALLEL_SHA256_CHUNKS
        {
            self.sha256_verify_threads
                .min(avail_cpus)
                .min(total_chunks / 2)
                .max(1)
        } else {
            1
        };
        let permit = Sha256WorkerPermit::try_acquire_in(
            self.permit_pool,
            want_total_threads.saturating_sub(1),
        );
        let eff_threads = 1 + permit.reserved;

        if eff_threads <= 1 {
            hash_range(0, total_chunks, &mut hash_accum);
        } else {
            let ranges = partition_sha256_chunk_ranges_878(total_chunks, eff_threads);
            let mut slice_pairs: Vec<(usize, usize, &mut [u8])> = Vec::with_capacity(ranges.len());
            let mut rest = hash_accum.as_mut_slice();
            for (lo, hi) in ranges {
                let bytes = (hi - lo) * 64;
                let (head, tail) = rest.split_at_mut(bytes);
                slice_pairs.push((lo, hi, head));
                rest = tail;
            }
            let mut spawn_err: Option<String> = None;
            let mut join_err = false;
            std::thread::scope(|scope| {
                let mut iter = slice_pairs.into_iter();
                let caller_part = iter.next();
                let mut handles = Vec::with_capacity(eff_threads - 1);
                for (lo, hi, out_slice) in iter {
                    match std::thread::Builder::new().spawn_scoped(scope, move || {
                        hash_range(lo, hi, out_slice);
                    }) {
                        Ok(h) => handles.push(h),
                        Err(e) => {
                            spawn_err = Some(format!(
                                "parallel disk SHA-256 worker spawn failed (not file corruption): {e}"
                            ));
                            break;
                        }
                    }
                }
                if spawn_err.is_none() {
                    if let Some((lo, hi, out_slice)) = caller_part {
                        hash_range(lo, hi, out_slice);
                    }
                }
                for h in handles {
                    if h.join().is_err() {
                        join_err = true;
                    }
                }
            });
            if let Some(err) = spawn_err {
                return Err(err);
            }
            if join_err {
                return Err(
                    "parallel disk SHA-256 worker panicked (not file corruption)".to_string(),
                );
            }
        }
        drop(permit);

        let computed = sha256_hex_with_backend(&hash_accum, backend);
        let sha_ms = t_sha.elapsed().as_secs_f64() * 1e3;
        if computed.as_bytes() != stored_sha {
            return Ok(None);
        }

        self.last_restore_timings.set(StreamingRestoreTimings {
            read_ms,
            sha_ms,
            copy_ms: 0.0,
            queue_wait_ms: 0.0,
            total_ms: t_total.elapsed().as_secs_f64() * 1e3,
        });
        Ok(Some((kv_bytes, rec_bytes)))
    }

    /// Removes a committed session's backing `.evict.bin` file and resets its state to `Idle`.
    pub fn remove_session(&mut self, session_id: u64) {
        let _ = fs::remove_file(self.final_path(session_id));
        let _ = fs::remove_file(self.tmp_path(session_id));
        self.states.remove(&session_id);
    }

    /// Issue `#1106`: Classifies unlink of `(final_p, tmp_p)` via Lean 4 SSOT
    /// `nvme_unlink_classify_outcome_1106_ir` into `0 = Completed`, `1 = TmpOnlyRemains`, or
    /// `2 = FinalRemains`. Always attempts both paths so a failing `tmp_p` never hides whether
    /// `final_p` was already deleted.
    pub fn remove_session_classified_1106(&mut self, session_id: u64) -> (u64, Option<String>) {
        let final_p = self.final_path(session_id);
        let final_res = fs::remove_file(&final_p);
        let final_deleted = final_res
            .as_ref()
            .map_or_else(|e| e.kind() == std::io::ErrorKind::NotFound, |()| true);
        let tmp_p = self.tmp_path(session_id);
        let tmp_res = fs::remove_file(&tmp_p);
        let tmp_deleted = tmp_res
            .as_ref()
            .map_or_else(|e| e.kind() == std::io::ErrorKind::NotFound, |()| true);
        let outcome = crate::generated_low_ir::nvme_unlink_classify_outcome_1106_ir(
            final_deleted,
            tmp_deleted,
        );
        if !crate::generated_low_ir::nvme_unlink_needs_retry_1106_ir(outcome) {
            self.states.remove(&session_id);
            return (outcome, None);
        }
        let err = final_res
            .err()
            .filter(|e| e.kind() != std::io::ErrorKind::NotFound)
            .map(|e| {
                format!(
                    "failed to unlink committed NVMe snapshot {}: {e}",
                    final_p.display()
                )
            })
            .or_else(|| {
                tmp_res
                    .err()
                    .filter(|e| e.kind() != std::io::ErrorKind::NotFound)
                    .map(|e| {
                        format!(
                            "failed to unlink temp NVMe snapshot {}: {e}",
                            tmp_p.display()
                        )
                    })
            })
            .unwrap_or_else(|| "NVMe unlink incomplete".to_string());
        (outcome, Some(err))
    }

    /// Issue `#1097` / `#1106`: Checked variant of [`Self::remove_session`] delegating to
    /// [`Self::remove_session_classified_1106`].
    pub fn remove_session_checked(&mut self, session_id: u64) -> Result<(), String> {
        let (outcome, err) = self.remove_session_classified_1106(session_id);
        if crate::generated_low_ir::nvme_unlink_needs_retry_1106_ir(outcome) {
            Err(err.unwrap_or_else(|| "NVMe unlink incomplete".to_string()))
        } else {
            Ok(())
        }
    }
}

/// Issue `#1617`: Metadata describing an incremental delta KV snapshot stored on disk that
/// references an immutable prefix `[0..imm_kv_tokens)` in `base_session_id`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IncrementalDeltaMeta1617 {
    pub base_session_id: u64,
    pub base_tokens: usize,
    pub base_payload_sha256: String,
    pub imm_kv_tokens: usize,
    pub imm_qsa_tokens: usize,
    pub kv_mode: u32,
    pub qsa_layers: usize,
    pub has_scales: bool,
    pub delta_depth: u64,
    pub full_kv_bytes_len: usize,
    pub skipped_d2h_bytes: usize,
}

/// Issue `#1617`: Lean 4-planned incremental re-park decision returned by
/// [`StreamingDiskParkStore::plan_incremental_repark_1617`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IncrementalReparkPlan1617 {
    pub eligible: bool,
    pub base_session_id: u64,
    pub base_tokens: usize,
    pub base_payload_sha256: String,
    pub imm_kv_tokens: usize,
    pub imm_qsa_tokens: usize,
    pub next_delta_depth: u64,
    pub retransfer_recurrent: bool,
}

/// Prefix-indexed metadata record for a session stored on NVMe by `StreamingDiskParkStore` (`#846`).
#[derive(Debug, Clone)]
pub struct StreamedDiskParkEntry {
    pub session_id: u64,
    pub key: crate::sticky_slot::PromptParkKey,
    pub tokens: Vec<u32>,
    pub kv_bytes_len: usize,
    pub rec_bytes_len: usize,
    pub total_bytes: usize,
    pub payload_sha256: String,
    pub last_used_tick: u64,
    /// Reuse hit counter incremented on each restore hit and preserved across overwrites (`#1131`).
    pub reuse_count: u64,
    /// Issue `#1097`: Whether this snapshot was verified at save time to contain pure prefill
    /// state with zero decode tokens mixed in (`!gpu.slot_has_decode_tokens(slot)`).
    pub pure_prefill_verified: bool,
    /// Issue `#1617`: Present iff this entry is an incremental delta snapshot referencing a full
    /// on-disk base session (`None` for self-contained full snapshots).
    pub delta_meta_1617: Option<IncrementalDeltaMeta1617>,
}

/// Issue `#1097`: Outcome of attempting a tight-budget NVMe Pop-Before-Park pre-read of `X`
/// before stream-parking `Y` (`max(x, y) <= D < x + y`).
pub enum DiskTightSwapOutcome1097 {
    /// Condition not met (e.g. generous disk budget `x + y <= D`, `y > D`, mismatch, `#1059`
    /// ineligible, insufficient host RAM, or multi-entry/busy I/O) — fall back to legacy path.
    NotEligible,
    /// `X` was corrupted/missing on disk and cleanly purged; do NOT restore corrupted data.
    CorruptPurged,
    /// `X` was verified in host memory (size + SHA-256 + EOF), its file handle was closed, and
    /// its backing `.evict.bin` was unlinked cleanly (freeing `x_bytes` so `Y` can park without
    /// evicting `X`). Caller MUST stream-park `Y` BEFORE restoring `snapshot` onto GPU!
    Ready {
        expected_len: usize,
        snapshot: crate::sticky_slot::ParkedPromptSnapshot,
        eff_prompt: Option<Vec<u32>>,
        read_ms: f64,
        sha_ms: f64,
        total_ms: f64,
    },
}

/// Host-buffer read strategy for `StreamingDiskParkStore` disk restore (`#862`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiskRestoreStrategy {
    /// Legacy two-copy path (`fs::read` -> `payload.to_vec()` -> `kv.to_vec()` + `rec.to_vec()`).
    LegacyDoubleCopy,
    /// Direct split read directly into final `kv_bytes` and `recurrent_bytes` `Vec`s (`#862`, default).
    DirectSplitRead,
}

/// Non-restorable unlink-retry tombstone tracked by `StreamingDiskParkStore` (`#1106`).
///
/// Created when a corrupt or unlinked snapshot fails filesystem deletion (`FinalRemains` or
/// `TmpOnlyRemains`). Never re-added to restorable `entries`; retried via Lean 4 SSOT
/// `nvme_unlink_reclaimable_bytes_1106_ir` / `nvme_unlink_needs_retry_1106_ir` so disk capacity is
/// recovered cleanly once the file disappears with zero undercounting and zero double-free.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PendingUnlinkTombstone1106 {
    pub session_id: u64,
    pub accounted_bytes: usize,
    pub bytes_reclaimed: bool,
}

/// Serving-layer prefix-indexed NVMe prompt parking store backed by `StreamingDiskEvictor` (`#846`).
///
/// Enforces:
/// - `#683` fail-closed Linux `statfs` `TMPFS_MAGIC` / `RAMFS_MAGIC` rejection.
/// - `#615` bounded `<= 32 MiB` staging RAM + `POSIX_FADV_DONTNEED` + `100 ms` cooperative yield.
/// - `#830` `AsyncDiskBudgetState` (`total_disk_bytes + queued_write_bytes + open_read_retained_bytes <= disk_budget_bytes`).
/// - `0-ULP` chunk-chained SHA-256 verification on restore with fail-closed cold fallback on corruption.
pub struct StreamingDiskParkStore {
    evictor: StreamingDiskEvictor,
    restore_strategy: DiskRestoreStrategy,
    budget: AsyncDiskBudgetState,
    next_session_id: u64,
    tick: u64,
    eviction_mode: DiskEvictionMode,
    max_idle_age: u64,
    entries: Vec<StreamedDiskParkEntry>,
    /// Issue `#1106`: Non-restorable unlink retry tombstones for corrupt/failed deletions.
    pending_unlinks_1106: Vec<PendingUnlinkTombstone1106>,
    pub parks: u64,
    pub restores: u64,
    pub evictions: u64,
    pub aborts: u64,
    pub total_yields: u64,
    /// Number of superseded entries reclaimed before LRU disk eviction (`#966`).
    pub superseded_drops: u64,
    /// Number of selected NVMe restore candidates rejected before file open / SHA-256 (`#1059`).
    pub pre_read_rejects: u64,
    /// Cumulative NVMe payload bytes avoided via pre-read rejection (`#1059`).
    pub pre_read_avoided_bytes: u64,
    /// Issue `#1097`: Number of tight-budget Pop-Before-Park pre-reads completed cleanly.
    pub tight_swap_prereads_1097: u64,
    /// Issue `#1097`: Number of tight-budget swaps aborted because unlinking `X` failed.
    pub tight_swap_unlink_errors_1097: u64,
    /// Test-only fault injector to deterministically verify unlink-failure rollback (`#1097`).
    pub inject_next_unlink_error_1097: bool,
    /// Issue `#1151`: When `true` (default), reclaims an identical-key/tokens/size pure-prefill
    /// entry via `#1119` classified removal BEFORE `evict_lru_for_write` when that alone makes
    /// the incoming overwrite fit without evicting unrelated entries.
    pub enable_same_key_reclaim_1151: bool,
    /// Issue `#1151`: Number of same-key same-size overwrites reclaimed before LRU/Value eviction.
    pub same_key_reclaims_1151: u64,
    /// Issue `#1151`: Number of same-key overwrites aborted fail-closed after physical unlink failure
    /// so unrelated entries were not evicted.
    pub same_key_unlink_aborts_1151: u64,
    /// Test-only fault injector to deterministically verify `#1151` unlink-failure abort.
    pub inject_next_same_key_unlink_error_1151: bool,
    /// Issue `#1163`: When `true` and a seekable offset-based callback overwrites an identical
    /// pure-prefill entry under `#1151` conditions, stream-compare full bytes + chunk SHA-256
    /// + EOF + pinned inode before unlinking `old_Y` and skip the 1.45 GB NVMe rewrite on 100% match.
    pub enable_same_key_verify_skip_1163: bool,
    /// Issue `#1163`: Number of full-byte verify-skip comparisons attempted.
    pub same_key_verify_attempts_1163: u64,
    /// Issue `#1163`: Number of 100% byte-identical verify-skip hits (`0 B` rewritten).
    pub same_key_verify_hits_1163: u64,
    /// Issue `#1163`: Number of verify-skip attempts aborted on byte mismatch (fell back to `#1151`).
    pub same_key_verify_mismatches_1163: u64,
    /// Issue `#1163`: Number of verify-skip attempts rejected due to corrupt/missing old file.
    pub same_key_verify_corrupts_1163: u64,
    /// Issue `#1163`: Number of verify-skip attempts rejected due to concurrent inode swap/unlink.
    pub same_key_verify_swaps_1163: u64,
    /// Issue `#1163`: Number of verify-skip attempts aborted due to cancel / D2H callback error.
    pub same_key_verify_cancels_1163: u64,
    /// Issue `#1163`: Cumulative NVMe file bytes (`24 + payload + 64`) avoided via verified skip-write.
    pub same_key_verify_avoided_write_bytes_1163: u64,
    /// Test-only fault injector simulating concurrent unlink/swap of `old_Y` during `#1163` compare.
    pub inject_next_verify_skip_swap_1163: bool,
    /// Test-only fault injector simulating unavailable kernel inode mutation watcher (`#1174`).
    pub inject_next_verify_skip_no_watcher_1174: bool,
    /// Issue `#1617`: Number of incremental delta re-parks committed without copying `[0..imm_kv)`.
    pub incremental_parks_1617: u64,
    /// Issue `#1617`: Cumulative GPU->Host D2H DMA bytes avoided by incremental re-parks.
    pub incremental_d2h_bytes_saved_1617: u64,
    /// Issue `#1617`: Cumulative CPU SHA-256 input bytes avoided by incremental re-parks.
    pub incremental_sha_bytes_saved_1617: u64,
    /// Issues `#1695` & `#1670`: Reference-counted bag of `session_id`s currently pinned for an
    /// admission-time (`#1695`) or background-worker (`#1670`) NVMe restore.
    pinned_restore_sessions_1695: Vec<u64>,
    /// Issue `#1670`: Number of background NVMe disk-restore tickets dispatched while active slots ran.
    pub async_restore_dispatches_1670: u64,
    /// Issue `#1670`: Number of background NVMe disk-restore tickets finalized with a valid snapshot.
    pub async_restore_completions_1670: u64,
    /// Issue `#1670`: Number of background NVMe disk-restore tickets that failed closed (corrupt/IO).
    pub async_restore_failures_1670: u64,
    /// Test-only artificial delay (ms) injected into `DiskRestoreTicket1670::execute_blocking`.
    pub inject_async_restore_delay_ms_1670: u64,
}

/// Pure-CPU background NVMe restore ticket prepared on the scheduler thread (`< 0.1 ms`) and
/// executed on a dedicated reader thread without CUDA calls or store locks (`#1670`).
pub struct DiskRestoreTicket1670 {
    pub session_id: u64,
    pub base_session_id: Option<u64>,
    pub expected_len: usize,
    pub eff_prompt: Option<Vec<u32>>,
    pub kv_bytes_len: usize,
    pub rec_bytes_len: usize,
    pub retained_disk_bytes: usize,
    pub expected_host_bytes: usize,
    delta_meta_1617: Option<IncrementalDeltaMeta1617>,
    base_kv_rec_lens: Option<(usize, usize)>,
    restore_strategy: DiskRestoreStrategy,
    reader: StreamingDiskEvictor,
    pub test_delay_ms_1670: u64,
}

/// Completed result returned by [`DiskRestoreTicket1670::execute_blocking`] (`#1670`).
pub struct DiskRestorePayload1670 {
    pub session_id: u64,
    pub base_session_id: Option<u64>,
    pub expected_len: usize,
    pub eff_prompt: Option<Vec<u32>>,
    pub retained_disk_bytes: usize,
    pub expected_host_bytes: usize,
    pub outcome: Result<
        Option<(
            crate::sticky_slot::ParkedPromptSnapshot,
            StreamingRestoreTimings,
        )>,
        String,
    >,
}

impl DiskRestoreTicket1670 {
    /// Reads `.evict.bin` (plus `#1617` base if delta) and verifies header, chunked SHA-256, and
    /// strict EOF completely off the GPU scheduler thread (`#1670`).
    pub fn execute_blocking(mut self) -> DiskRestorePayload1670 {
        if self.test_delay_ms_1670 > 0 {
            std::thread::sleep(std::time::Duration::from_millis(self.test_delay_ms_1670));
        }
        let outcome = (|| -> Result<
            Option<(
                crate::sticky_slot::ParkedPromptSnapshot,
                StreamingRestoreTimings,
            )>,
            String,
        > {
            let pair_opt = match self.restore_strategy {
                DiskRestoreStrategy::DirectSplitRead => self.reader.restore_stream_bytes_into_pair(
                    self.session_id,
                    self.kv_bytes_len,
                    self.rec_bytes_len,
                ),
                DiskRestoreStrategy::LegacyDoubleCopy => {
                    match self.reader.restore_stream_bytes(self.session_id) {
                        Ok(Some(raw))
                            if raw.len() == self.kv_bytes_len.saturating_add(self.rec_bytes_len) =>
                        {
                            let t_split = std::time::Instant::now();
                            let kv_bytes = raw[..self.kv_bytes_len].to_vec();
                            let recurrent_bytes = raw[self.kv_bytes_len..].to_vec();
                            let split_ms = t_split.elapsed().as_secs_f64() * 1e3;
                            let mut tm = self.reader.last_restore_timings();
                            tm.copy_ms += split_ms;
                            tm.total_ms += split_ms;
                            self.reader.last_restore_timings.set(tm);
                            Ok(Some((kv_bytes, recurrent_bytes)))
                        }
                        Ok(_) => Ok(None),
                        Err(e) => Err(e),
                    }
                }
            }?;
            let Some((raw_kv_bytes, recurrent_bytes)) = pair_opt else {
                return Ok(None);
            };
            let mut tm = self.reader.last_restore_timings();
            let kv_bytes = if let Some(ref dm) = self.delta_meta_1617 {
                let Some((base_sid, (base_kv_len, base_rec_len))) =
                    self.base_session_id.zip(self.base_kv_rec_lens)
                else {
                    return Ok(None);
                };
                let Some((base_kv, _)) = self.reader.restore_stream_bytes_into_pair(
                    base_sid,
                    base_kv_len,
                    base_rec_len,
                )?
                else {
                    return Ok(None);
                };
                let base_tm = self.reader.last_restore_timings();
                tm.read_ms += base_tm.read_ms;
                tm.sha_ms += base_tm.sha_ms;
                tm.total_ms += base_tm.total_ms;
                let Some(stitched) = StreamingDiskParkStore::stitch_q4kvpk_from_base_and_delta_1617(
                    &base_kv,
                    &raw_kv_bytes,
                    dm,
                ) else {
                    return Ok(None);
                };
                stitched
            } else {
                raw_kv_bytes
            };
            Ok(Some((
                crate::sticky_slot::ParkedPromptSnapshot {
                    kv_bytes,
                    recurrent_bytes,
                },
                tm,
            )))
        })();

        DiskRestorePayload1670 {
            session_id: self.session_id,
            base_session_id: self.base_session_id,
            expected_len: self.expected_len,
            eff_prompt: self.eff_prompt,
            retained_disk_bytes: self.retained_disk_bytes,
            expected_host_bytes: self.expected_host_bytes,
            outcome,
        }
    }
}

impl StreamingDiskParkStore {
    pub fn open_checked(
        dir: impl AsRef<Path>,
        disk_budget_bytes: usize,
        staging_bytes: usize,
        yield_interval_ms: u64,
        allow_volatile_fs: bool,
    ) -> Result<Self, String> {
        let evictor = StreamingDiskEvictor::open_checked(
            dir,
            staging_bytes,
            yield_interval_ms,
            allow_volatile_fs,
        )?;
        Ok(Self {
            evictor,
            restore_strategy: DiskRestoreStrategy::DirectSplitRead,
            budget: AsyncDiskBudgetState {
                total_disk_bytes: 0,
                queued_write_bytes: 0,
                open_read_retained_bytes: 0,
                disk_budget_bytes,
            },
            next_session_id: 1,
            tick: 0,
            eviction_mode: DiskEvictionMode::Value,
            max_idle_age: crate::generated_spec::DISK_EVICT_DEFAULT_MAX_IDLE_AGE_SSOT,
            entries: Vec::new(),
            pending_unlinks_1106: Vec::new(),
            parks: 0,
            restores: 0,
            evictions: 0,
            aborts: 0,
            total_yields: 0,
            superseded_drops: 0,
            pre_read_rejects: 0,
            pre_read_avoided_bytes: 0,
            tight_swap_prereads_1097: 0,
            tight_swap_unlink_errors_1097: 0,
            inject_next_unlink_error_1097: false,
            enable_same_key_reclaim_1151: true,
            same_key_reclaims_1151: 0,
            same_key_unlink_aborts_1151: 0,
            inject_next_same_key_unlink_error_1151: false,
            enable_same_key_verify_skip_1163: true,
            same_key_verify_attempts_1163: 0,
            same_key_verify_hits_1163: 0,
            same_key_verify_mismatches_1163: 0,
            same_key_verify_corrupts_1163: 0,
            same_key_verify_swaps_1163: 0,
            same_key_verify_cancels_1163: 0,
            same_key_verify_avoided_write_bytes_1163: 0,
            inject_next_verify_skip_swap_1163: false,
            inject_next_verify_skip_no_watcher_1174: false,
            incremental_parks_1617: 0,
            incremental_d2h_bytes_saved_1617: 0,
            incremental_sha_bytes_saved_1617: 0,
            pinned_restore_sessions_1695: Vec::new(),
            async_restore_dispatches_1670: 0,
            async_restore_completions_1670: 0,
            async_restore_failures_1670: 0,
            inject_async_restore_delay_ms_1670: 0,
        })
    }

    /// Returns `true` if `sid` is currently pinned for an admission-time (`#1695`) or
    /// background-worker (`#1670`) NVMe restore.
    #[inline]
    pub fn is_session_pinned_for_restore_1695(&self, sid: u64) -> bool {
        self.pinned_restore_sessions_1695.contains(&sid)
    }

    /// Lean 4 SSOT (`nvme_entry_evictable_1695_ir`) eviction/drop eligibility check protecting
    /// both `#1617` delta bases and `#1695`/`#1670` pinned restore targets.
    #[inline]
    pub fn is_entry_evictable_1695(&self, sid: u64) -> bool {
        crate::generated_low_ir::nvme_entry_evictable_1695_ir(
            self.is_session_pinned_as_delta_base_1617(sid),
            self.is_session_pinned_for_restore_1695(sid),
        )
    }

    /// Increments the restore-pin count on `sid` (`#1695`, `#1670`).
    #[inline]
    pub fn pin_session_for_restore_1695(&mut self, sid: u64) {
        self.pinned_restore_sessions_1695.push(sid);
    }

    /// Decrements one restore-pin instance on `sid` (`#1695`, `#1670`).
    #[inline]
    pub fn unpin_session_for_restore_1695(&mut self, sid: u64) {
        if let Some(pos) = self
            .pinned_restore_sessions_1695
            .iter()
            .position(|&s| s == sid)
        {
            self.pinned_restore_sessions_1695.swap_remove(pos);
        }
    }

    /// Number of active restore pins currently held (`#1695`, `#1670`).
    #[inline]
    pub fn pinned_restore_count_1695(&self) -> usize {
        self.pinned_restore_sessions_1695.len()
    }

    /// Returns `true` if any active incremental delta entry references `sid` as its base (`#1617`).
    #[inline]
    pub fn is_session_pinned_as_delta_base_1617(&self, sid: u64) -> bool {
        self.entries.iter().any(|e| {
            e.delta_meta_1617
                .as_ref()
                .is_some_and(|dm| dm.base_session_id == sid)
        })
    }

    /// Issue `#1617`: Consults Lean 4 `plan_incremental_repark_*_1617_ir` to decide whether a
    /// re-park of `current_tokens` can safely skip D2H DMA & SHA-256 over immutable prefix blocks
    /// already verified on disk in `prov.base_session_id`.
    pub fn plan_incremental_repark_1617(
        &self,
        prov: Option<&crate::sticky_slot::ParkedSnapshotProvenance>,
        incoming_key: &crate::sticky_slot::PromptParkKey,
        current_tokens: usize,
        kv_block_tokens: usize,
        cur_kv_mode: u32,
        slot_clean: bool,
    ) -> IncrementalReparkPlan1617 {
        let fallback = IncrementalReparkPlan1617 {
            eligible: false,
            base_session_id: 0,
            base_tokens: 0,
            base_payload_sha256: String::new(),
            imm_kv_tokens: 0,
            imm_qsa_tokens: 0,
            next_delta_depth: 0,
            retransfer_recurrent:
                crate::generated_low_ir::plan_incremental_repark_rec_retransfer_1617_ir(true),
        };
        let Some(p) = prov else {
            return fallback;
        };
        let base_entry = self.entries.iter().find(|e| {
            e.session_id == p.base_session_id
                && e.delta_meta_1617.is_none()
                && e.payload_sha256 == p.base_payload_sha256
                && e.key.model_sha == incoming_key.model_sha
                && e.key.quant_mode == incoming_key.quant_mode
                && e.key.loop_adapter_sha == incoming_key.loop_adapter_sha
                && e.key.loop_passes == incoming_key.loop_passes
        });
        let has_valid_base = base_entry.is_some_and(|e| {
            self.evictor.final_path(e.session_id).exists() && e.tokens.len() == p.verified_tokens
        });
        let salt_matches = crate::generated_low_ir::cache_salt_tag_matches_1616_ir(
            p.base_key.cache_salt_tag,
            incoming_key.cache_salt_tag,
        );
        let kv_mode_matches = p.kv_mode == cur_kv_mode;
        let max_depth = crate::generated_spec::INC_REPARK_MAX_DELTA_DEPTH_1617_SSOT;
        let qsa_block = crate::generated_spec::INC_REPARK_QSA_BLOCK_TOKENS_1617_SSOT;
        let eligible = crate::generated_low_ir::plan_incremental_repark_eligible_1617_ir(
            p.verified_tokens as u64,
            p.dirty_prefix_tokens as u64,
            current_tokens as u64,
            kv_block_tokens as u64,
            p.delta_depth,
            max_depth,
            has_valid_base,
            salt_matches,
            slot_clean && p.is_clean(),
            kv_mode_matches,
        );
        let imm_kv = crate::generated_low_ir::plan_incremental_repark_imm_kv_1617_ir(
            p.verified_tokens as u64,
            p.dirty_prefix_tokens as u64,
            current_tokens as u64,
            kv_block_tokens as u64,
            p.delta_depth,
            max_depth,
            has_valid_base,
            salt_matches,
            slot_clean && p.is_clean(),
            kv_mode_matches,
        ) as usize;
        let imm_qsa = crate::generated_low_ir::plan_incremental_repark_imm_qsa_1617_ir(
            p.verified_tokens as u64,
            p.dirty_prefix_tokens as u64,
            current_tokens as u64,
            kv_block_tokens as u64,
            qsa_block as u64,
            p.delta_depth,
            max_depth,
            has_valid_base,
            salt_matches,
            slot_clean && p.is_clean(),
            kv_mode_matches,
        ) as usize;
        if !eligible || imm_kv == 0 {
            return fallback;
        }
        IncrementalReparkPlan1617 {
            eligible: true,
            base_session_id: p.base_session_id,
            base_tokens: p.verified_tokens,
            base_payload_sha256: p.base_payload_sha256.clone(),
            imm_kv_tokens: imm_kv,
            imm_qsa_tokens: imm_qsa,
            next_delta_depth: p.delta_depth.saturating_add(1),
            retransfer_recurrent:
                crate::generated_low_ir::plan_incremental_repark_rec_retransfer_1617_ir(true),
        }
    }

    #[inline]
    pub fn budget_state(&self) -> AsyncDiskBudgetState {
        self.budget
    }

    #[inline]
    pub fn disk_budget_bytes(&self) -> usize {
        self.budget.disk_budget_bytes
    }

    /// Issue `#1150`: Lean 4 SSOT pre-`#966` total-budget admission gate.
    /// Returns `true` iff `exact_bytes` is `Some(b)` with `0 < b <= disk_budget_bytes`.
    /// Distinguishes total-budget overflow (`y > D` or uncomputable size) from free-space
    /// shortage (`0 < y <= D` with `used + y > D`).
    #[inline]
    pub fn can_fit_in_total_budget_1150(&self, exact_bytes: Option<usize>) -> bool {
        crate::generated_low_ir::can_proceed_disk_park_superseded_1150_ir(
            exact_bytes.is_some(),
            exact_bytes.unwrap_or(0) as u64,
            self.budget.disk_budget_bytes as u64,
        )
    }

    /// Issue `#1150`: Snapshot of the first entry's immutable audit metadata
    /// `(session_id, payload_sha256, last_used_tick, reuse_count, total_bytes)`.
    pub fn first_entry_audit_meta_1150(&self) -> Option<(u64, String, u64, u64, usize)> {
        self.entries.first().map(|e| {
            (
                e.session_id,
                e.payload_sha256.clone(),
                e.last_used_tick,
                e.reuse_count,
                e.total_bytes,
            )
        })
    }

    /// Issue `#1151`: Snapshot of the entry whose first token matches `first_tok`
    /// `(session_id, payload_sha256, last_used_tick, reuse_count, total_bytes, file_path)`.
    pub fn entry_audit_meta_by_first_tok_1151(
        &self,
        first_tok: u32,
    ) -> Option<(u64, String, u64, u64, usize, PathBuf)> {
        self.entries
            .iter()
            .find(|e| e.tokens.first().copied() == Some(first_tok))
            .map(|e| {
                (
                    e.session_id,
                    e.payload_sha256.clone(),
                    e.last_used_tick,
                    e.reuse_count,
                    e.total_bytes,
                    self.evictor.final_path(e.session_id),
                )
            })
    }

    #[inline]
    pub fn staging_bytes(&self) -> usize {
        self.evictor.staging_bytes()
    }

    #[inline]
    pub fn set_sha256_backend(&mut self, backend: Sha256Backend) {
        self.evictor.set_sha256_backend(backend);
    }

    #[inline]
    pub fn sha256_backend(&self) -> Sha256Backend {
        self.evictor.sha256_backend()
    }

    #[inline]
    pub fn set_sha256_verify_threads(&mut self, threads: usize) {
        self.evictor.set_sha256_verify_threads(threads);
    }

    #[inline]
    pub fn sha256_verify_threads(&self) -> usize {
        self.evictor.sha256_verify_threads()
    }

    #[inline]
    pub fn set_restore_pipeline_mode(&mut self, mode: DiskRestorePipelineMode) {
        self.evictor.set_restore_pipeline_mode(mode);
    }

    #[inline]
    pub fn restore_pipeline_mode(&self) -> DiskRestorePipelineMode {
        self.evictor.restore_pipeline_mode()
    }

    #[inline]
    pub fn set_evict_overlap_mode(&mut self, mode: DiskEvictOverlapMode) {
        self.evictor.set_evict_overlap_mode(mode);
    }

    #[inline]
    pub fn evict_overlap_mode(&self) -> DiskEvictOverlapMode {
        self.evictor.evict_overlap_mode()
    }

    #[inline]
    pub fn set_eviction_mode(&mut self, mode: DiskEvictionMode) {
        self.eviction_mode = mode;
    }

    #[inline]
    pub fn eviction_mode(&self) -> DiskEvictionMode {
        self.eviction_mode
    }

    #[inline]
    pub fn set_max_idle_age(&mut self, max_idle_age: u64) {
        self.max_idle_age = max_idle_age;
    }

    #[inline]
    pub fn max_idle_age(&self) -> u64 {
        self.max_idle_age
    }

    #[inline]
    pub fn last_evict_timings(&self) -> StreamingEvictTimings {
        self.evictor.last_evict_timings()
    }

    #[inline]
    pub fn last_restore_timings(&self) -> StreamingRestoreTimings {
        self.evictor.last_restore_timings()
    }

    #[inline]
    pub fn set_restore_strategy(&mut self, strategy: DiskRestoreStrategy) {
        self.restore_strategy = strategy;
    }

    #[inline]
    pub fn restore_strategy(&self) -> DiskRestoreStrategy {
        self.restore_strategy
    }

    #[inline]
    pub fn set_restore_thp_enabled(&mut self, enabled: bool) {
        self.evictor.set_restore_thp_enabled(enabled);
    }

    #[inline]
    pub fn restore_thp_enabled(&self) -> bool {
        self.evictor.restore_thp_enabled()
    }

    /// Drops Linux OS page-cache pages for all currently parked `.evict.bin` entries (`#862`).
    pub fn drop_all_page_caches(&self) {
        for e in &self.entries {
            self.evictor.drop_session_page_cache(e.session_id);
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Issue `#1106`: Number of non-restorable unlink-retry tombstones currently tracked.
    #[inline]
    pub fn pending_unlink_count_1106(&self) -> usize {
        self.pending_unlinks_1106.len()
    }

    /// Issue `#1106`: Retries all pending non-restorable unlink tombstones using Lean 4 SSOT
    /// guards (`nvme_unlink_reclaimable_bytes_1106_ir`, `nvme_unlink_next_reclaimed_1106_ir`,
    /// `nvme_unlink_needs_retry_1106_ir`). Returns total bytes reclaimed in this pass.
    pub fn reclaim_pending_unlinks_1106(&mut self) -> usize {
        let mut reclaimed_total = 0usize;
        let mut remaining = Vec::with_capacity(self.pending_unlinks_1106.len());
        let pending = std::mem::take(&mut self.pending_unlinks_1106);
        for mut tomb in pending {
            let (outcome, _) = self.evictor.remove_session_classified_1106(tomb.session_id);
            let reclaim = crate::generated_low_ir::nvme_unlink_reclaimable_bytes_1106_ir(
                outcome,
                tomb.accounted_bytes as u64,
                tomb.bytes_reclaimed,
            ) as usize;
            self.budget.total_disk_bytes = self.budget.total_disk_bytes.saturating_sub(reclaim);
            reclaimed_total = reclaimed_total.saturating_add(reclaim);
            tomb.bytes_reclaimed = crate::generated_low_ir::nvme_unlink_next_reclaimed_1106_ir(
                outcome,
                tomb.bytes_reclaimed,
            );
            if crate::generated_low_ir::nvme_unlink_needs_retry_1106_ir(outcome) {
                remaining.push(tomb);
            }
        }
        self.pending_unlinks_1106 = remaining;
        reclaimed_total
    }

    /// Issue `#1119`: Unified `#1106`-classified removal of an evicted/superseded/overwritten/
    /// corrupted committed NVMe entry. Subtracts `total_bytes` from `budget.total_disk_bytes`
    /// ONLY when Lean 4 `nvme_unlink_reclaimable_bytes_1106_ir` confirms the main `.evict.bin`
    /// payload is gone (`Completed` / `TmpOnlyRemains`), and queues a retry tombstone whenever
    /// `nvme_unlink_needs_retry_1106_ir` holds so failed unlinks never undercount disk usage.
    fn remove_entry_classified_1119(&mut self, session_id: u64, total_bytes: usize) {
        let (outcome, _) = self.evictor.remove_session_classified_1106(session_id);
        let reclaim = crate::generated_low_ir::nvme_unlink_reclaimable_bytes_1106_ir(
            outcome,
            total_bytes as u64,
            false,
        ) as usize;
        self.budget.total_disk_bytes = self.budget.total_disk_bytes.saturating_sub(reclaim);
        let bytes_reclaimed =
            crate::generated_low_ir::nvme_unlink_next_reclaimed_1106_ir(outcome, false);
        if crate::generated_low_ir::nvme_unlink_needs_retry_1106_ir(outcome) {
            self.pending_unlinks_1106.push(PendingUnlinkTombstone1106 {
                session_id,
                accounted_bytes: total_bytes,
                bytes_reclaimed,
            });
        }
    }

    /// Evicts oldest committed entries until `budget.can_admit_new_write(needed_bytes)` is satisfied.
    fn evict_lru_for_write(&mut self, needed_bytes: usize) -> bool {
        let _ = self.reclaim_pending_unlinks_1106();
        if !crate::generated_low_ir::nvme_lru_write_possible_1022_ir(
            needed_bytes as u64,
            self.budget.disk_budget_bytes as u64,
        ) {
            return false;
        }
        while !self.budget.can_admit_new_write(needed_bytes) {
            let victim_idx = match self.eviction_mode {
                DiskEvictionMode::Lru => self
                    .entries
                    .iter()
                    .enumerate()
                    .filter(|(_, e)| self.is_entry_evictable_1695(e.session_id))
                    .min_by_key(|(_, e)| e.last_used_tick)
                    .map(|(i, _)| i),
                DiskEvictionMode::Value => {
                    let unpinned: Vec<(usize, DiskEvictCandidate1131)> = self
                        .entries
                        .iter()
                        .enumerate()
                        .filter(|(_, e)| self.is_entry_evictable_1695(e.session_id))
                        .map(|(orig_idx, e)| {
                            (
                                orig_idx,
                                DiskEvictCandidate1131 {
                                    reuse_count: e.reuse_count,
                                    token_len: e.tokens.len() as u64,
                                    total_mib: bytes_to_mib_floor1(e.total_bytes),
                                    last_used_tick: e.last_used_tick,
                                    session_id: e.session_id,
                                },
                            )
                        })
                        .collect();
                    let cands: Vec<DiskEvictCandidate1131> =
                        unpinned.iter().map(|(_, c)| *c).collect();
                    select_disk_evict_victim_idx_1131(self.tick, self.max_idle_age, &cands)
                        .map(|rel| unpinned[rel].0)
                }
            };
            let Some(victim_idx) = victim_idx else {
                return false;
            };
            let removed = self.entries.remove(victim_idx);
            self.remove_entry_classified_1119(removed.session_id, removed.total_bytes);
            self.evictions = self.evictions.saturating_add(1);
        }
        self.budget.can_admit_new_write(needed_bytes)
    }

    /// Reclaims existing committed disk snapshots superseded by `(incoming_key, incoming_tokens, incoming_checkpoints)`
    /// via Lean 4 SSOT `is_superseded_tail_snapshot_966_ir` (`#966`), unlinking `.evict.bin` and
    /// updating `budget.total_disk_bytes`. Refuses to delete while `open_read_retained_bytes > 0`
    /// or `queued_write_bytes > 0` (fail-closed active-transfer guard).
    pub fn drop_superseded(
        &mut self,
        incoming_key: &crate::sticky_slot::PromptParkKey,
        incoming_tokens: &[u32],
        incoming_checkpoints: &[usize],
    ) -> usize {
        if !crate::generated_low_ir::nvme_drop_superseded_allowed_1022_ir(
            self.budget.open_read_retained_bytes as u64,
            self.budget.queued_write_bytes as u64,
        ) {
            return 0;
        }
        let mut dropped = 0usize;
        let mut idx = 0usize;
        while idx < self.entries.len() {
            let lcp = crate::sticky_slot::lcp_len(&self.entries[idx].tokens, incoming_tokens);
            let shared_ckpt = incoming_checkpoints
                .iter()
                .copied()
                .filter(|&p| p > 0 && p <= lcp)
                .max()
                .unwrap_or(0);
            let superseded = crate::sticky_slot::is_superseded_tail_snapshot_966(
                &self.entries[idx].key,
                &self.entries[idx].tokens,
                incoming_key,
                incoming_tokens,
                shared_ckpt,
                shared_ckpt > 0,
            );
            if superseded && self.is_entry_evictable_1695(self.entries[idx].session_id) {
                let removed = self.entries.remove(idx);
                self.remove_entry_classified_1119(removed.session_id, removed.total_bytes);
                self.superseded_drops = self.superseded_drops.saturating_add(1);
                dropped += 1;
            } else {
                idx += 1;
            }
        }
        dropped
    }

    /// Streams `(kv_bytes || rec_bytes)` directly to NVMe in `<= 32 MiB` bounded chunks under
    /// `#830` budget accounting and `100 ms` cooperative yielding (`#846`), first reclaiming
    /// any superseded snapshots matching `incoming_checkpoints` (`#966`).
    #[allow(clippy::too_many_arguments)]
    pub fn stream_park_byte_stream_with_checkpoints(
        &mut self,
        key: crate::sticky_slot::PromptParkKey,
        tokens: Vec<u32>,
        kv_bytes_len: usize,
        rec_bytes_len: usize,
        incoming_checkpoints: &[usize],
        read_chunk: impl FnMut(usize, &mut [u8]) -> Result<(), String>,
        on_yield: impl FnMut(StreamingEvictProgress) -> Result<(), String>,
    ) -> Result<StreamingEvictReceipt, String> {
        self.stream_park_byte_stream_with_checkpoints_and_purity(
            key,
            tokens,
            kv_bytes_len,
            rec_bytes_len,
            incoming_checkpoints,
            false,
            read_chunk,
            on_yield,
        )
    }

    /// Streams `(kv_bytes || rec_bytes)` directly to NVMe in `<= 32 MiB` bounded chunks under
    /// `#830` budget accounting, `#966` superseded reclaim, and `#1097` pure-prefill provenance.
    ///
    /// General `FnMut` callbacks are NEVER assumed rewindable (`seekable_callback = false`).
    #[allow(clippy::too_many_arguments)]
    pub fn stream_park_byte_stream_with_checkpoints_and_purity(
        &mut self,
        key: crate::sticky_slot::PromptParkKey,
        tokens: Vec<u32>,
        kv_bytes_len: usize,
        rec_bytes_len: usize,
        incoming_checkpoints: &[usize],
        pure_prefill_verified: bool,
        read_chunk: impl FnMut(usize, &mut [u8]) -> Result<(), String>,
        on_yield: impl FnMut(StreamingEvictProgress) -> Result<(), String>,
    ) -> Result<StreamingEvictReceipt, String> {
        self.stream_park_byte_stream_impl(
            key,
            tokens,
            kv_bytes_len,
            rec_bytes_len,
            incoming_checkpoints,
            pure_prefill_verified,
            false,
            read_chunk,
            on_yield,
        )
    }

    /// Issue `#1163`: Seekable / offset-based variant of [`Self::stream_park_byte_stream_with_checkpoints_and_purity`]
    /// for callers whose `read_chunk(offset, dst)` can be safely re-read from offset `0` (such as
    /// Qwen4 GPU `stream_park_slot_to_disk`). Enables Lean 4–verified full-byte skip-write reuse
    /// when `self.enable_same_key_verify_skip_1163` is active and `#1151` conditions hold.
    #[allow(clippy::too_many_arguments)]
    pub fn stream_park_seekable_byte_stream_with_checkpoints_and_purity(
        &mut self,
        key: crate::sticky_slot::PromptParkKey,
        tokens: Vec<u32>,
        kv_bytes_len: usize,
        rec_bytes_len: usize,
        incoming_checkpoints: &[usize],
        pure_prefill_verified: bool,
        read_chunk: impl FnMut(usize, &mut [u8]) -> Result<(), String>,
        on_yield: impl FnMut(StreamingEvictProgress) -> Result<(), String>,
    ) -> Result<StreamingEvictReceipt, String> {
        self.stream_park_byte_stream_impl(
            key,
            tokens,
            kv_bytes_len,
            rec_bytes_len,
            incoming_checkpoints,
            pure_prefill_verified,
            true,
            read_chunk,
            on_yield,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn stream_park_byte_stream_impl(
        &mut self,
        key: crate::sticky_slot::PromptParkKey,
        tokens: Vec<u32>,
        kv_bytes_len: usize,
        rec_bytes_len: usize,
        incoming_checkpoints: &[usize],
        pure_prefill_verified: bool,
        seekable_callback: bool,
        mut read_chunk: impl FnMut(usize, &mut [u8]) -> Result<(), String>,
        mut on_yield: impl FnMut(StreamingEvictProgress) -> Result<(), String>,
    ) -> Result<StreamingEvictReceipt, String> {
        // Never leak stale `last_evict_timings` from a previous eviction call (`#1163`).
        self.evictor.last_evict_timings = StreamingEvictTimings::default();
        let total_bytes = kv_bytes_len
            .checked_add(rec_bytes_len)
            .ok_or_else(|| "streaming disk park total_bytes overflow".to_string())?;
        if total_bytes == 0 {
            return Err("streaming disk park refuses empty snapshot".to_string());
        }
        // Issue #1150: Fail closed BEFORE `#966` `drop_superseded` when `total_bytes > disk_budget_bytes`
        // so restorable parent history `X` is never destroyed for an incoming snapshot `Y` that
        // cannot fit even in an empty NVMe store.
        if !self.can_fit_in_total_budget_1150(Some(total_bytes)) {
            return Err(format!(
                "streaming disk park oversized (#1150): need {total_bytes} B > budget {} B",
                self.budget.disk_budget_bytes,
            ));
        }
        // Issue #966: Reclaim superseded entries before evicting unrelated sessions.
        let _ = self.drop_superseded(&key, &tokens, incoming_checkpoints);

        // Issue #1151 (+ #1163 verified skip-write reuse BEFORE removing `old_Y`):
        let mut inherited_reuse = 0u64;
        let mut verify_prefix_timings: Option<StreamingEvictTimings> = None;
        if self.enable_same_key_reclaim_1151 {
            let _ = self.reclaim_pending_unlinks_1106();
            if let Some(pos) = self
                .entries
                .iter()
                .position(|e| e.key == key && e.tokens == tokens)
            {
                let old_bytes = self.entries[pos].total_bytes;
                let old_kv_bytes = self.entries[pos].kv_bytes_len;
                let old_rec_bytes = self.entries[pos].rec_bytes_len;
                let old_sid = self.entries[pos].session_id;
                let both_pure = self.entries[pos].pure_prefill_verified && pure_prefill_verified;
                let reclaim_1151_ok = self.is_entry_evictable_1695(old_sid)
                    && crate::generated_low_ir::can_reclaim_same_key_overwrite_1151_ir(
                        self.budget.open_read_retained_bytes as u64,
                        self.budget.queued_write_bytes as u64,
                        self.pending_unlinks_1106.len() as u64,
                        true,
                        old_bytes == total_bytes,
                        both_pure,
                        self.budget.total_disk_bytes as u64,
                        old_bytes as u64,
                        total_bytes as u64,
                        self.budget.disk_budget_bytes as u64,
                    );

                // Issue #1163: Right after `#1151` passes and BEFORE unlinking `old_Y`, attempt
                // full-byte streaming comparison + chunk SHA-256 + EOF + pinned inode check when
                // enabled and the callback is seekable.
                if reclaim_1151_ok
                    && self.enable_same_key_verify_skip_1163
                    && crate::generated_low_ir::can_attempt_same_key_verify_skip_1163_ir(
                        reclaim_1151_ok,
                        seekable_callback,
                        self.evictor.can_restore(old_sid),
                        old_kv_bytes as u64,
                        kv_bytes_len as u64,
                        old_rec_bytes as u64,
                        rec_bytes_len as u64,
                        self.evictor.staging_bytes() as u64,
                    )
                {
                    self.same_key_verify_attempts_1163 =
                        self.same_key_verify_attempts_1163.saturating_add(1);
                    let expected_sha = self.entries[pos].payload_sha256.clone();
                    let inject_swap = self.inject_next_verify_skip_swap_1163;
                    self.inject_next_verify_skip_swap_1163 = false;
                    let inject_no_watcher = self.inject_next_verify_skip_no_watcher_1174;
                    self.inject_next_verify_skip_no_watcher_1174 = false;
                    match self.evictor.verify_existing_session_exact_1163(
                        old_sid,
                        total_bytes,
                        &expected_sha,
                        inject_swap,
                        inject_no_watcher,
                        &mut read_chunk,
                        &mut on_yield,
                    ) {
                        VerifySkipOutcome1163::Matched { receipt } => {
                            // 100% full-byte match: preserve old session_id, inode, reuse_count,
                            // and total_disk_bytes (0 B written, 0 unlinks, 0 double-counting).
                            self.tick = self.tick.saturating_add(1);
                            self.entries[pos].last_used_tick = self.tick;
                            self.parks = self.parks.saturating_add(1);
                            self.total_yields =
                                self.total_yields.saturating_add(receipt.yield_count as u64);
                            self.same_key_verify_hits_1163 =
                                self.same_key_verify_hits_1163.saturating_add(1);
                            let avoided_file_bytes = (total_bytes as u64).saturating_add(24 + 64);
                            self.same_key_verify_avoided_write_bytes_1163 = self
                                .same_key_verify_avoided_write_bytes_1163
                                .saturating_add(avoided_file_bytes);
                            return Ok(receipt);
                        }
                        VerifySkipOutcome1163::Mismatch { timings, .. } => {
                            self.same_key_verify_mismatches_1163 =
                                self.same_key_verify_mismatches_1163.saturating_add(1);
                            verify_prefix_timings = Some(timings);
                        }
                        VerifySkipOutcome1163::Corrupt { timings } => {
                            self.same_key_verify_corrupts_1163 =
                                self.same_key_verify_corrupts_1163.saturating_add(1);
                            verify_prefix_timings = Some(timings);
                        }
                        VerifySkipOutcome1163::ConcurrentSwap { timings } => {
                            self.same_key_verify_swaps_1163 =
                                self.same_key_verify_swaps_1163.saturating_add(1);
                            verify_prefix_timings = Some(timings);
                        }
                        VerifySkipOutcome1163::CallbackError { err, timings } => {
                            self.same_key_verify_cancels_1163 =
                                self.same_key_verify_cancels_1163.saturating_add(1);
                            self.evictor.last_evict_timings = timings;
                            self.aborts = self.aborts.saturating_add(1);
                            return Err(err);
                        }
                    }
                }

                if reclaim_1151_ok {
                    let old = self.entries.remove(pos);
                    inherited_reuse = old.reuse_count;
                    if self.inject_next_same_key_unlink_error_1151 {
                        self.inject_next_same_key_unlink_error_1151 = false;
                        self.pending_unlinks_1106.push(PendingUnlinkTombstone1106 {
                            session_id: old.session_id,
                            accounted_bytes: old.total_bytes,
                            bytes_reclaimed: false,
                        });
                    } else {
                        self.remove_entry_classified_1119(old.session_id, old.total_bytes);
                    }
                    // Verify actual `#1022` capacity AFTER physical unlink confirmation:
                    // if unlink failed and space is still insufficient, abort WITHOUT evicting X.
                    if !self.budget.can_admit_new_write(total_bytes) {
                        if let Some(vt) = verify_prefix_timings {
                            self.evictor.last_evict_timings = vt;
                        }
                        self.same_key_unlink_aborts_1151 =
                            self.same_key_unlink_aborts_1151.saturating_add(1);
                        self.aborts = self.aborts.saturating_add(1);
                        return Err(format!(
                            "streaming disk park same-key reclaim unlink failed (#1151): aborting without evicting unrelated entries (need {total_bytes} B, accounted {} / {} B)",
                            self.budget.accounted_bytes(),
                            self.budget.disk_budget_bytes,
                        ));
                    }
                    self.same_key_reclaims_1151 = self.same_key_reclaims_1151.saturating_add(1);
                }
            }
        }

        if !self.evict_lru_for_write(total_bytes) {
            return Err(format!(
                "streaming disk park budget exhausted: need {total_bytes} B, accounted {} / {} B",
                self.budget.accounted_bytes(),
                self.budget.disk_budget_bytes,
            ));
        }

        // Remove any prior identical key+tokens entry before reserving new write
        // (no-op if `#1151` already reclaimed `old_Y` above, ensuring zero double-reclaim).
        if let Some(pos) = self.entries.iter().position(|e| {
            e.key == key && e.tokens == tokens && self.is_entry_evictable_1695(e.session_id)
        }) {
            let old = self.entries.remove(pos);
            inherited_reuse = old.reuse_count;
            self.remove_entry_classified_1119(old.session_id, old.total_bytes);
        }

        let sid = self.next_session_id;
        self.next_session_id = self.next_session_id.saturating_add(1);
        self.budget.queued_write_bytes = self.budget.queued_write_bytes.saturating_add(total_bytes);

        let res = self
            .evictor
            .evict_stream_bytes(sid, total_bytes, read_chunk, on_yield);

        // Always release queued write reservation regardless of success/abort.
        self.budget.queued_write_bytes = self.budget.queued_write_bytes.saturating_sub(total_bytes);

        // Fold any `#1163` failed compare overhead into `last_evict_timings` so two-read
        // mismatch cost is always visible and never underreported.
        if let Some(vt) = verify_prefix_timings {
            let cur = &mut self.evictor.last_evict_timings;
            cur.old_read_ms += vt.old_read_ms;
            cur.compare_ms += vt.compare_ms;
            cur.d2h_read_ms += vt.d2h_read_ms;
            cur.sha_ms += vt.sha_ms;
            cur.total_ms += vt.total_ms;
            cur.verify_skip_attempted = true;
            cur.verify_skip_hit = false;
        }

        match res {
            Ok(receipt) => {
                self.tick = self.tick.saturating_add(1);
                self.budget.total_disk_bytes =
                    self.budget.total_disk_bytes.saturating_add(total_bytes);
                self.parks = self.parks.saturating_add(1);
                self.total_yields = self.total_yields.saturating_add(receipt.yield_count as u64);
                self.entries.push(StreamedDiskParkEntry {
                    session_id: sid,
                    key,
                    tokens,
                    kv_bytes_len,
                    rec_bytes_len,
                    total_bytes,
                    payload_sha256: receipt.payload_sha256.clone(),
                    last_used_tick: self.tick,
                    reuse_count: inherited_reuse,
                    pure_prefill_verified,
                    delta_meta_1617: None,
                });
                Ok(receipt)
            }
            Err(e) => {
                self.aborts = self.aborts.saturating_add(1);
                Err(e)
            }
        }
    }

    /// Issue `#1617`: Streams an incremental delta KV payload (`Q4KVDT01` covering only
    /// `[imm_kv..pos)` KV/scales + `[imm_qsa>>2..pos>>2)` pooled idx blocks) plus the FULL
    /// mutable recurrent tail (`Q4RECP01`) to NVMe without D2H-copying or SHA-256-hashing
    /// `[0..imm_kv)` bytes already verified in `delta_meta.base_session_id`.
    #[allow(clippy::too_many_arguments)]
    pub fn stream_park_incremental_delta_1617(
        &mut self,
        key: crate::sticky_slot::PromptParkKey,
        tokens: Vec<u32>,
        delta_kv_bytes_len: usize,
        rec_bytes_len: usize,
        delta_meta: IncrementalDeltaMeta1617,
        pure_prefill_verified: bool,
        read_chunk: impl FnMut(usize, &mut [u8]) -> Result<(), String>,
        on_yield: impl FnMut(StreamingEvictProgress) -> Result<(), String>,
    ) -> Result<StreamingEvictReceipt, String> {
        self.evictor.last_evict_timings = StreamingEvictTimings::default();
        let total_bytes = delta_kv_bytes_len
            .checked_add(rec_bytes_len)
            .ok_or_else(|| "incremental disk park total_bytes overflow".to_string())?;
        if total_bytes == 0 {
            return Err("incremental disk park refuses empty snapshot".to_string());
        }
        // Fail closed if the base entry vanished or changed before commit.
        let base_ok = self.entries.iter().any(|e| {
            e.session_id == delta_meta.base_session_id
                && e.delta_meta_1617.is_none()
                && e.payload_sha256 == delta_meta.base_payload_sha256
                && self.evictor.final_path(e.session_id).exists()
        });
        if !base_ok {
            return Err("incremental disk park base session missing or changed".to_string());
        }
        if !self.can_fit_in_total_budget_1150(Some(total_bytes)) {
            return Err(format!(
                "incremental disk park oversized (#1617): need {total_bytes} B > budget {} B",
                self.budget.disk_budget_bytes
            ));
        }
        // Evict only non-base entries if space is needed (never evict `delta_meta.base_session_id`).
        while !self.budget.can_admit_new_write(total_bytes) {
            let victim = self
                .entries
                .iter()
                .enumerate()
                .filter(|(_, e)| {
                    e.session_id != delta_meta.base_session_id
                        && self.is_entry_evictable_1695(e.session_id)
                })
                .min_by_key(|(_, e)| e.last_used_tick)
                .map(|(i, _)| i);
            let Some(vi) = victim else {
                return Err(format!(
                    "incremental disk park budget exhausted while preserving base: need {total_bytes} B, accounted {} / {} B",
                    self.budget.accounted_bytes(),
                    self.budget.disk_budget_bytes
                ));
            };
            let removed = self.entries.remove(vi);
            self.remove_entry_classified_1119(removed.session_id, removed.total_bytes);
            self.evictions = self.evictions.saturating_add(1);
        }

        let sid = self.next_session_id;
        self.next_session_id = self.next_session_id.saturating_add(1);
        self.budget.queued_write_bytes = self.budget.queued_write_bytes.saturating_add(total_bytes);
        let res = self
            .evictor
            .evict_stream_bytes(sid, total_bytes, read_chunk, on_yield);
        self.budget.queued_write_bytes = self.budget.queued_write_bytes.saturating_sub(total_bytes);

        match res {
            Ok(receipt) => {
                self.tick = self.tick.saturating_add(1);
                self.budget.total_disk_bytes =
                    self.budget.total_disk_bytes.saturating_add(total_bytes);
                self.parks = self.parks.saturating_add(1);
                self.incremental_parks_1617 = self.incremental_parks_1617.saturating_add(1);
                let saved = delta_meta.skipped_d2h_bytes as u64;
                self.incremental_d2h_bytes_saved_1617 =
                    self.incremental_d2h_bytes_saved_1617.saturating_add(saved);
                self.incremental_sha_bytes_saved_1617 =
                    self.incremental_sha_bytes_saved_1617.saturating_add(saved);
                self.total_yields = self.total_yields.saturating_add(receipt.yield_count as u64);
                self.entries.push(StreamedDiskParkEntry {
                    session_id: sid,
                    key,
                    tokens,
                    kv_bytes_len: delta_kv_bytes_len,
                    rec_bytes_len,
                    total_bytes,
                    payload_sha256: receipt.payload_sha256.clone(),
                    last_used_tick: self.tick,
                    reuse_count: 0,
                    pure_prefill_verified,
                    delta_meta_1617: Some(delta_meta),
                });
                Ok(receipt)
            }
            Err(e) => {
                self.aborts = self.aborts.saturating_add(1);
                Err(e)
            }
        }
    }

    /// Issue `#1617`: Reconstructs a `0-ULP` byte-exact `Q4KVPK01` buffer by stitching
    /// immutable prefix slices `[0..imm_kv)` / `[0..imm_qsa>>2)` from the verified full base
    /// `Q4KVPK01` payload with the delta slices `[imm_kv..cur_pos)` / `[imm_qsa>>2..cur_pos>>2)`
    /// from the verified `Q4KVDT01` delta payload. Returns `None` on any header/bounds mismatch.
    pub fn stitch_q4kvpk_from_base_and_delta_1617(
        base_kv: &[u8],
        delta_kv: &[u8],
        dm: &IncrementalDeltaMeta1617,
    ) -> Option<Vec<u8>> {
        let hdr_full = crate::generated_spec::MS_Q4_KVPK_HEADER_BYTES_1403_SSOT;
        let hdr_delta = crate::generated_spec::INC_REPARK_DELTA_HEADER_BYTES_1617_SSOT;
        if base_kv.len() < hdr_full || delta_kv.len() < hdr_delta {
            return None;
        }
        if &base_kv[0..8] != b"Q4KVPK01" || &delta_kv[0..8] != b"Q4KVDT01" {
            return None;
        }
        let base_pos = u64::from_le_bytes(base_kv[8..16].try_into().ok()?) as usize;
        let base_kv_mode = u32::from_le_bytes(base_kv[16..20].try_into().ok()?);
        let base_qsa_layers = u32::from_le_bytes(base_kv[20..24].try_into().ok()?) as usize;

        let d_base_pos = u64::from_le_bytes(delta_kv[8..16].try_into().ok()?) as usize;
        let cur_pos = u64::from_le_bytes(delta_kv[16..24].try_into().ok()?) as usize;
        let imm_kv = u64::from_le_bytes(delta_kv[24..32].try_into().ok()?) as usize;
        let imm_qsa = u64::from_le_bytes(delta_kv[32..40].try_into().ok()?) as usize;
        let d_kv_mode = u32::from_le_bytes(delta_kv[40..44].try_into().ok()?);
        let d_qsa_layers = u32::from_le_bytes(delta_kv[44..48].try_into().ok()?) as usize;

        if base_pos != dm.base_tokens
            || d_base_pos != base_pos
            || base_kv_mode != dm.kv_mode
            || d_kv_mode != dm.kv_mode
            || base_qsa_layers != dm.qsa_layers
            || d_qsa_layers != dm.qsa_layers
            || imm_kv != dm.imm_kv_tokens
            || imm_qsa != dm.imm_qsa_tokens
            || imm_kv > base_pos
            || imm_kv > cur_pos
            || imm_qsa > base_pos
            || imm_qsa > cur_pos
        {
            return None;
        }

        let row_bytes =
            crate::generated_low_ir::ms_kv_row_bytes_1115_ir(dm.kv_mode as u64) as usize;
        let sc_row_bytes = if dm.has_scales {
            crate::generated_low_ir::ms_kv_scale_row_bytes_1115_ir(dm.kv_mode as u64) as usize
        } else {
            0
        };
        let idx_blk_bytes = crate::generated_spec::MS_Q4_IDX_BLOCK_BYTES_1403_SSOT;

        let base_kv_slice = base_pos.checked_mul(row_bytes)?;
        let base_sc_slice = base_pos.checked_mul(sc_row_bytes)?;
        let base_blk_slice = (base_pos >> 2).checked_mul(idx_blk_bytes)?;

        let imm_kv_slice = imm_kv.checked_mul(row_bytes)?;
        let imm_sc_slice = imm_kv.checked_mul(sc_row_bytes)?;
        let imm_blk_slice = (imm_qsa >> 2).checked_mul(idx_blk_bytes)?;

        let tail_kv_slice = cur_pos.checked_sub(imm_kv)?.checked_mul(row_bytes)?;
        let tail_sc_slice = cur_pos.checked_sub(imm_kv)?.checked_mul(sc_row_bytes)?;
        let tail_blk_slice = (cur_pos >> 2)
            .checked_sub(imm_qsa >> 2)?
            .checked_mul(idx_blk_bytes)?;

        let mut out = Vec::with_capacity(dm.full_kv_bytes_len);
        out.extend_from_slice(b"Q4KVPK01");
        out.extend_from_slice(&(cur_pos as u64).to_le_bytes());
        out.extend_from_slice(&(dm.kv_mode).to_le_bytes());
        out.extend_from_slice(&(dm.qsa_layers as u32).to_le_bytes());

        let mut b_off = hdr_full;
        let mut d_off = hdr_delta;
        for _ in 0..dm.qsa_layers {
            // k_cache
            if imm_kv_slice > 0 || tail_kv_slice > 0 {
                let b_end = b_off.checked_add(base_kv_slice)?;
                let d_end = d_off.checked_add(tail_kv_slice)?;
                out.extend_from_slice(base_kv.get(b_off..b_off + imm_kv_slice)?);
                out.extend_from_slice(delta_kv.get(d_off..d_end)?);
                b_off = b_end;
                d_off = d_end;
                // v_cache
                let b_end = b_off.checked_add(base_kv_slice)?;
                let d_end = d_off.checked_add(tail_kv_slice)?;
                out.extend_from_slice(base_kv.get(b_off..b_off + imm_kv_slice)?);
                out.extend_from_slice(delta_kv.get(d_off..d_end)?);
                b_off = b_end;
                d_off = d_end;
            }
            // k_scales, v_scales
            if sc_row_bytes > 0 && (imm_sc_slice > 0 || tail_sc_slice > 0) {
                for _ in 0..2 {
                    let b_end = b_off.checked_add(base_sc_slice)?;
                    let d_end = d_off.checked_add(tail_sc_slice)?;
                    out.extend_from_slice(base_kv.get(b_off..b_off + imm_sc_slice)?);
                    out.extend_from_slice(delta_kv.get(d_off..d_end)?);
                    b_off = b_end;
                    d_off = d_end;
                }
            }
            // idx_block_k
            if imm_blk_slice > 0 || tail_blk_slice > 0 {
                let b_end = b_off.checked_add(base_blk_slice)?;
                let d_end = d_off.checked_add(tail_blk_slice)?;
                out.extend_from_slice(base_kv.get(b_off..b_off + imm_blk_slice)?);
                out.extend_from_slice(delta_kv.get(d_off..d_end)?);
                b_off = b_end;
                d_off = d_end;
            }
        }
        if b_off != base_kv.len() || d_off != delta_kv.len() || out.len() != dm.full_kv_bytes_len {
            return None;
        }
        Some(out)
    }

    /// Issue `#1617`: Like [`Self::restore_longest_prefix_with_salt`], additionally returning
    /// verified [`crate::sticky_slot::ParkedSnapshotProvenance`] so the caller can bind it to
    /// the slot for zero-D2H / zero-SHA-256 incremental re-parking on later eviction.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn restore_longest_prefix_with_provenance_1617(
        &mut self,
        model_sha: &str,
        quant_mode: &str,
        cache_salt_tag: u64,
        prompt: &[u32],
        loop_adapter_sha: &str,
        loop_passes: u32,
        dec: Option<&dyn crate::sticky_slot::TokenByteDecoder>,
    ) -> Result<
        Option<(
            usize,
            crate::sticky_slot::ParkedPromptSnapshot,
            Option<Vec<u32>>,
            crate::sticky_slot::ParkedSnapshotProvenance,
        )>,
        String,
    > {
        let Some((reuse_len, snap, eff)) = self.restore_longest_prefix_with_salt(
            model_sha,
            quant_mode,
            cache_salt_tag,
            prompt,
            loop_adapter_sha,
            loop_passes,
            dec,
        )?
        else {
            return Ok(None);
        };
        // Find the restored entry (most recently updated tick matching reuse_len & salt)
        let entry = self
            .entries
            .iter()
            .filter(|e| {
                e.tokens.len() == reuse_len
                    && e.key.model_sha == model_sha
                    && e.key.quant_mode == quant_mode
                    && crate::generated_low_ir::cache_salt_tag_matches_1616_ir(
                        e.key.cache_salt_tag,
                        cache_salt_tag,
                    )
            })
            .max_by_key(|e| e.last_used_tick);
        let Some(e) = entry else {
            return Ok(None);
        };
        let hdr_full = crate::generated_spec::MS_Q4_KVPK_HEADER_BYTES_1403_SSOT;
        let (kv_mode, qsa_layers, has_scales) =
            if snap.kv_bytes.len() >= hdr_full && &snap.kv_bytes[0..8] == b"Q4KVPK01" {
                let km = u32::from_le_bytes(snap.kv_bytes[16..20].try_into().unwrap_or([0; 4]));
                let ql =
                    u32::from_le_bytes(snap.kv_bytes[20..24].try_into().unwrap_or([0; 4])) as usize;
                let hs = crate::generated_low_ir::ms_kv_scale_row_bytes_1115_ir(km as u64) > 0;
                (km, ql, hs)
            } else {
                (0, 0, false)
            };
        let prov = match &e.delta_meta_1617 {
            Some(dm) => crate::sticky_slot::ParkedSnapshotProvenance {
                base_session_id: dm.base_session_id,
                base_key: e.key.clone(),
                verified_tokens: dm.base_tokens,
                dirty_prefix_tokens: dm.base_tokens,
                kv_mode: dm.kv_mode,
                qsa_layers: dm.qsa_layers,
                has_scales: dm.has_scales,
                delta_depth: dm.delta_depth,
                base_payload_sha256: dm.base_payload_sha256.clone(),
            },
            None => crate::sticky_slot::ParkedSnapshotProvenance {
                base_session_id: e.session_id,
                base_key: e.key.clone(),
                verified_tokens: e.tokens.len(),
                dirty_prefix_tokens: e.tokens.len(),
                kv_mode,
                qsa_layers,
                has_scales,
                delta_depth: 0,
                base_payload_sha256: e.payload_sha256.clone(),
            },
        };
        Ok(Some((reuse_len, snap, eff, prov)))
    }

    /// Streams `(kv_bytes || rec_bytes)` directly to NVMe in `<= 32 MiB` bounded chunks under
    /// `#830` budget accounting and `100 ms` cooperative yielding (`#846`).
    pub fn stream_park_byte_stream(
        &mut self,
        key: crate::sticky_slot::PromptParkKey,
        tokens: Vec<u32>,
        kv_bytes_len: usize,
        rec_bytes_len: usize,
        read_chunk: impl FnMut(usize, &mut [u8]) -> Result<(), String>,
        on_yield: impl FnMut(StreamingEvictProgress) -> Result<(), String>,
    ) -> Result<StreamingEvictReceipt, String> {
        self.stream_park_byte_stream_with_checkpoints(
            key,
            tokens,
            kv_bytes_len,
            rec_bytes_len,
            &[],
            read_chunk,
            on_yield,
        )
    }

    /// Issue `#1616`: Tenant-isolated variant of [`Self::peek_longest_prefix_len_filtered`]
    /// enforcing exact `cache_salt_tag` equality via `cache_salt_prefix_match_1616_ir`.
    pub fn peek_longest_prefix_len_with_salt(
        &self,
        model_sha: &str,
        quant_mode: &str,
        cache_salt_tag: u64,
        prompt: &[u32],
        loop_adapter_sha: &str,
        loop_passes: u32,
    ) -> usize {
        self.peek_longest_prefix_len_filtered(
            model_sha,
            quant_mode,
            prompt,
            loop_adapter_sha,
            loop_passes,
            |e| {
                crate::generated_low_ir::cache_salt_tag_matches_1616_ir(
                    e.key.cache_salt_tag,
                    cache_salt_tag,
                )
            },
        )
    }

    /// Issue `#1616`: Tenant-isolated streaming disk-park restore enforcing `cache_salt_tag`.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn restore_longest_prefix_with_salt(
        &mut self,
        model_sha: &str,
        quant_mode: &str,
        cache_salt_tag: u64,
        prompt: &[u32],
        loop_adapter_sha: &str,
        loop_passes: u32,
        dec: Option<&dyn crate::sticky_slot::TokenByteDecoder>,
    ) -> Result<
        Option<(
            usize,
            crate::sticky_slot::ParkedPromptSnapshot,
            Option<Vec<u32>>,
        )>,
        String,
    > {
        self.restore_longest_prefix_respelled_matching_with_post_filter(
            model_sha,
            quant_mode,
            prompt,
            loop_adapter_sha,
            loop_passes,
            dec,
            |e| {
                crate::generated_low_ir::cache_salt_tag_matches_1616_ir(
                    e.key.cache_salt_tag,
                    cache_salt_tag,
                )
            },
            |_, _| true,
        )
    }

    /// Peeks the longest matching prefix length stored in this streaming NVMe park store (`#846`).
    pub fn peek_longest_prefix_len(
        &self,
        model_sha: &str,
        quant_mode: &str,
        prompt: &[u32],
        loop_adapter_sha: &str,
        loop_passes: u32,
    ) -> usize {
        self.peek_longest_prefix_len_filtered(
            model_sha,
            quant_mode,
            prompt,
            loop_adapter_sha,
            loop_passes,
            |_| true,
        )
    }

    /// Issue `#1113`: Read-only filtered variant of [`Self::peek_longest_prefix_len`] allowing
    /// callers to align pre-wait peek provenance (`e.pure_prefill_verified`) with restore-time
    /// eligibility without mutating LRU/budget state or allocating.
    pub fn peek_longest_prefix_len_filtered(
        &self,
        model_sha: &str,
        quant_mode: &str,
        prompt: &[u32],
        loop_adapter_sha: &str,
        loop_passes: u32,
        mut filter: impl FnMut(&StreamedDiskParkEntry) -> bool,
    ) -> usize {
        self.entries
            .iter()
            .filter(|e| {
                e.key.model_sha == model_sha
                    && e.key.quant_mode == quant_mode
                    && e.key.loop_adapter_sha == loop_adapter_sha
                    && e.key.loop_passes == loop_passes
                    && filter(e)
                    && e.tokens.len() < prompt.len()
                    && prompt.starts_with(&e.tokens)
            })
            .map(|e| e.tokens.len())
            .max()
            .unwrap_or(0)
    }

    /// Issue `#1466`: Non-destructive read-only peek that mirrors
    /// [`Self::restore_longest_prefix_respelled_matching_with_post_filter`] 1-to-1 (exact ID
    /// prefix OR BPE-respelled prefix, provenance `filter`, and `#1032`/`#1113` `allow_selected`)
    /// with ZERO file I/O, ZERO LRU/budget mutation, and ZERO RAM eviction.
    #[allow(clippy::too_many_arguments)]
    pub fn peek_longest_prefix_respelled_eligible_len(
        &self,
        model_sha: &str,
        quant_mode: &str,
        prompt: &[u32],
        loop_adapter_sha: &str,
        loop_passes: u32,
        dec: Option<&dyn crate::sticky_slot::TokenByteDecoder>,
        mut filter: impl FnMut(&StreamedDiskParkEntry) -> bool,
        mut allow_selected: impl FnMut(usize, usize) -> bool,
    ) -> usize {
        let mut best: Option<(usize, usize)> = None;
        for e in &self.entries {
            if e.key.model_sha != model_sha
                || e.key.quant_mode != quant_mode
                || e.key.loop_adapter_sha != loop_adapter_sha
                || e.key.loop_passes != loop_passes
                || !filter(e)
            {
                continue;
            }
            if e.tokens.len() < prompt.len() && prompt.starts_with(&e.tokens) {
                let len = e.tokens.len();
                if best.is_none_or(|b| len > b.0) {
                    best = Some((len, prompt.len()));
                }
            } else if let Some(d) = dec {
                let m = crate::sticky_slot::reconcile_respelled_prefix(&e.tokens, prompt, d);
                if m.held_end == e.tokens.len() && m.prompt_end < prompt.len() {
                    let reuse_len = e.tokens.len();
                    let eff_len = reuse_len + (prompt.len() - m.prompt_end);
                    if best.is_none_or(|b| reuse_len > b.0) {
                        best = Some((reuse_len, eff_len));
                    }
                }
            }
        }
        let Some((reuse_len, eff_len)) = best else {
            return 0;
        };
        if allow_selected(reuse_len, eff_len) {
            reuse_len
        } else {
            0
        }
    }

    /// Restores the longest matching prefix snapshot from NVMe with full chunk-chained SHA-256
    /// verification (`0-ULP`). Returns `Ok(None)` on miss or any integrity/IO failure (fail-closed).
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn restore_longest_prefix_respelled_matching(
        &mut self,
        model_sha: &str,
        quant_mode: &str,
        prompt: &[u32],
        loop_adapter_sha: &str,
        loop_passes: u32,
        dec: Option<&dyn crate::sticky_slot::TokenByteDecoder>,
        filter: impl FnMut(&StreamedDiskParkEntry) -> bool,
    ) -> Result<
        Option<(
            usize,
            crate::sticky_slot::ParkedPromptSnapshot,
            Option<Vec<u32>>,
        )>,
        String,
    > {
        self.restore_longest_prefix_respelled_matching_with_post_filter(
            model_sha,
            quant_mode,
            prompt,
            loop_adapter_sha,
            loop_passes,
            dec,
            filter,
            |_, _| true,
        )
    }

    /// Issue `#1059`: Like [`Self::restore_longest_prefix_respelled_matching`], additionally
    /// evaluating `allow_selected(reuse_len, eff_len)` **after** the longest matching candidate
    /// and its post-BPE-respelling effective prompt length (`eff_len`) are determined, and
    /// **before** `open_read_retained_bytes` reservation, file open, payload allocation, NVMe read,
    /// SHA-256 verification, or LRU promotion.
    ///
    /// When `allow_selected` returns `false`, records telemetry (`pre_read_rejects`,
    /// `pre_read_avoided_bytes`) and returns `Ok(None)` without switching to a shorter candidate,
    /// deleting the entry, or mutating LRU/budget state.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn restore_longest_prefix_respelled_matching_with_post_filter(
        &mut self,
        model_sha: &str,
        quant_mode: &str,
        prompt: &[u32],
        loop_adapter_sha: &str,
        loop_passes: u32,
        dec: Option<&dyn crate::sticky_slot::TokenByteDecoder>,
        mut filter: impl FnMut(&StreamedDiskParkEntry) -> bool,
        mut allow_selected: impl FnMut(usize, usize) -> bool,
    ) -> Result<
        Option<(
            usize,
            crate::sticky_slot::ParkedPromptSnapshot,
            Option<Vec<u32>>,
        )>,
        String,
    > {
        let mut best: Option<(usize, usize, Option<Vec<u32>>)> = None;
        for (idx, e) in self.entries.iter().enumerate() {
            if e.key.model_sha != model_sha
                || e.key.quant_mode != quant_mode
                || e.key.loop_adapter_sha != loop_adapter_sha
                || e.key.loop_passes != loop_passes
                || !filter(e)
            {
                continue;
            }
            if e.tokens.len() < prompt.len() && prompt.starts_with(&e.tokens) {
                let len = e.tokens.len();
                if best.as_ref().is_none_or(|b| len > b.1) {
                    best = Some((idx, len, None));
                }
            } else if let Some(d) = dec {
                let m = crate::sticky_slot::reconcile_respelled_prefix(&e.tokens, prompt, d);
                if m.held_end == e.tokens.len() && m.prompt_end < prompt.len() {
                    let mut eff =
                        Vec::with_capacity(e.tokens.len() + (prompt.len() - m.prompt_end));
                    eff.extend_from_slice(&e.tokens);
                    eff.extend_from_slice(&prompt[m.prompt_end..]);
                    let reuse_len = e.tokens.len();
                    if best.as_ref().is_none_or(|b| reuse_len > b.1) {
                        best = Some((idx, reuse_len, Some(eff)));
                    }
                }
            }
        }
        let Some((idx, reuse_len, eff)) = best else {
            return Ok(None);
        };
        let eff_len = eff.as_ref().map_or(prompt.len(), Vec::len);
        if !allow_selected(reuse_len, eff_len) {
            self.pre_read_rejects = self.pre_read_rejects.saturating_add(1);
            self.pre_read_avoided_bytes = self
                .pre_read_avoided_bytes
                .saturating_add(self.entries[idx].total_bytes as u64);
            return Ok(None);
        }
        let sid = self.entries[idx].session_id;
        let kv_len = self.entries[idx].kv_bytes_len;
        let rec_len = self.entries[idx].rec_bytes_len;
        let tot = self.entries[idx].total_bytes;
        let delta_meta_opt = self.entries[idx].delta_meta_1617.clone();

        self.budget.open_read_retained_bytes =
            self.budget.open_read_retained_bytes.saturating_add(tot);
        let pair_opt = match self.restore_strategy {
            DiskRestoreStrategy::DirectSplitRead => self
                .evictor
                .restore_stream_bytes_into_pair(sid, kv_len, rec_len),
            DiskRestoreStrategy::LegacyDoubleCopy => match self.evictor.restore_stream_bytes(sid) {
                Ok(Some(raw)) if raw.len() == kv_len.saturating_add(rec_len) => {
                    let t_split = std::time::Instant::now();
                    let kv_bytes = raw[..kv_len].to_vec();
                    let recurrent_bytes = raw[kv_len..].to_vec();
                    let split_ms = t_split.elapsed().as_secs_f64() * 1e3;
                    let mut tm = self.evictor.last_restore_timings();
                    tm.copy_ms += split_ms;
                    tm.total_ms += split_ms;
                    self.evictor.last_restore_timings.set(tm);
                    Ok(Some((kv_bytes, recurrent_bytes)))
                }
                Ok(_) => Ok(None),
                Err(e) => Err(e),
            },
        };
        self.budget.open_read_retained_bytes =
            self.budget.open_read_retained_bytes.saturating_sub(tot);

        let Some((raw_kv_bytes, recurrent_bytes)) = pair_opt? else {
            // Fail-closed: purge corrupted/missing entry so future requests fall back cleanly.
            let bad = self.entries.remove(idx);
            self.remove_entry_classified_1119(bad.session_id, bad.total_bytes);
            return Ok(None);
        };

        // Issue `#1617`: If this is an incremental delta entry, verify the referenced base file's
        // integrity and stitch a bit-exact (`0-ULP`) `Q4KVPK01` buffer; fail closed on any error.
        let kv_bytes = if let Some(dm) = delta_meta_opt {
            let base_info = self
                .entries
                .iter()
                .find(|e| {
                    e.session_id == dm.base_session_id
                        && e.delta_meta_1617.is_none()
                        && e.payload_sha256 == dm.base_payload_sha256
                })
                .map(|e| (e.session_id, e.kv_bytes_len, e.rec_bytes_len, e.total_bytes));
            let Some((base_sid, base_kv_len, base_rec_len, base_tot)) = base_info else {
                let bad = self.entries.remove(idx);
                self.remove_entry_classified_1119(bad.session_id, bad.total_bytes);
                return Ok(None);
            };
            self.budget.open_read_retained_bytes = self
                .budget
                .open_read_retained_bytes
                .saturating_add(base_tot);
            let base_pair =
                self.evictor
                    .restore_stream_bytes_into_pair(base_sid, base_kv_len, base_rec_len);
            self.budget.open_read_retained_bytes = self
                .budget
                .open_read_retained_bytes
                .saturating_sub(base_tot);
            let Some((base_kv, _)) = base_pair? else {
                let bad = self.entries.remove(idx);
                self.remove_entry_classified_1119(bad.session_id, bad.total_bytes);
                return Ok(None);
            };
            let Some(stitched) =
                Self::stitch_q4kvpk_from_base_and_delta_1617(&base_kv, &raw_kv_bytes, &dm)
            else {
                let bad = self.entries.remove(idx);
                self.remove_entry_classified_1119(bad.session_id, bad.total_bytes);
                return Ok(None);
            };
            stitched
        } else {
            raw_kv_bytes
        };
        self.tick = self.tick.saturating_add(1);
        self.entries[idx].last_used_tick = self.tick;
        self.entries[idx].reuse_count = self.entries[idx].reuse_count.saturating_add(1);
        self.restores = self.restores.saturating_add(1);
        Ok(Some((
            reuse_len,
            crate::sticky_slot::ParkedPromptSnapshot {
                kv_bytes,
                recurrent_bytes,
            },
            eff,
        )))
    }

    /// Issue `#1695` (`TensorFold#12672`): Resolves the longest `#1059`-eligible NVMe restore
    /// candidate matching `prompt` and pins its `session_id` (plus `#1617` base `session_id` if
    /// delta) BEFORE Step 2 `handle_evicted_slot` runs so `evict_lru_for_write` / `drop_superseded`
    /// cannot unlink the pending restore target when `entries.len() >= 2` or `RamImage -> StreamDisk`
    /// fallback executes.
    #[allow(clippy::too_many_arguments)]
    pub fn pin_pending_restore_target_1695(
        &mut self,
        model_sha: &str,
        quant_mode: &str,
        prompt: &[u32],
        loop_adapter_sha: &str,
        loop_passes: u32,
        dec: Option<&dyn crate::sticky_slot::TokenByteDecoder>,
        mut filter: impl FnMut(&StreamedDiskParkEntry) -> bool,
        mut allow_selected: impl FnMut(usize, usize) -> bool,
    ) -> Option<(u64, Option<u64>)> {
        let mut best: Option<(usize, usize, usize)> = None;
        for (idx, e) in self.entries.iter().enumerate() {
            if e.key.model_sha != model_sha
                || e.key.quant_mode != quant_mode
                || e.key.loop_adapter_sha != loop_adapter_sha
                || e.key.loop_passes != loop_passes
                || !filter(e)
            {
                continue;
            }
            if e.tokens.len() < prompt.len() && prompt.starts_with(&e.tokens) {
                let len = e.tokens.len();
                if best.as_ref().is_none_or(|b| len > b.1) {
                    best = Some((idx, len, prompt.len()));
                }
            } else if let Some(d) = dec {
                let m = crate::sticky_slot::reconcile_respelled_prefix(&e.tokens, prompt, d);
                if m.held_end == e.tokens.len() && m.prompt_end < prompt.len() {
                    let eff_len = e.tokens.len() + (prompt.len() - m.prompt_end);
                    let reuse_len = e.tokens.len();
                    if best.as_ref().is_none_or(|b| reuse_len > b.1) {
                        best = Some((idx, reuse_len, eff_len));
                    }
                }
            }
        }
        let (idx, reuse_len, eff_len) = best?;
        if !allow_selected(reuse_len, eff_len) {
            return None;
        }
        let sid = self.entries[idx].session_id;
        let base_sid = self.entries[idx]
            .delta_meta_1617
            .as_ref()
            .map(|dm| dm.base_session_id);
        self.pin_session_for_restore_1695(sid);
        if let Some(bsid) = base_sid {
            self.pin_session_for_restore_1695(bsid);
        }
        Some((sid, base_sid))
    }

    /// Releases a `(session_id, base_session_id)` pin pair acquired by [`Self::pin_pending_restore_target_1695`].
    #[inline]
    pub fn unpin_pending_restore_target_1695(&mut self, token: Option<(u64, Option<u64>)>) {
        if let Some((sid, base_sid)) = token {
            self.unpin_session_for_restore_1695(sid);
            if let Some(bsid) = base_sid {
                self.unpin_session_for_restore_1695(bsid);
            }
        }
    }

    /// Issue `#1670` (`basalt#5410`) Phase A: Fast (`< 0.1 ms`) scheduler-thread metadata lookup
    /// selecting the longest `#1059`-eligible NVMe entry, pinning its `session_id` (and `#1617`
    /// base if delta), reserving `open_read_retained_bytes`, and returning a self-contained
    /// [`DiskRestoreTicket1670`] for off-thread execution with zero blocking file I/O.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_async_restore_ticket_1670(
        &mut self,
        model_sha: &str,
        quant_mode: &str,
        prompt: &[u32],
        loop_adapter_sha: &str,
        loop_passes: u32,
        dec: Option<&dyn crate::sticky_slot::TokenByteDecoder>,
        mut filter: impl FnMut(&StreamedDiskParkEntry) -> bool,
        mut allow_selected: impl FnMut(usize, usize) -> bool,
    ) -> Option<DiskRestoreTicket1670> {
        let mut best: Option<(usize, usize, Option<Vec<u32>>)> = None;
        for (idx, e) in self.entries.iter().enumerate() {
            if e.key.model_sha != model_sha
                || e.key.quant_mode != quant_mode
                || e.key.loop_adapter_sha != loop_adapter_sha
                || e.key.loop_passes != loop_passes
                || !filter(e)
            {
                continue;
            }
            if e.tokens.len() < prompt.len() && prompt.starts_with(&e.tokens) {
                let len = e.tokens.len();
                if best.as_ref().is_none_or(|b| len > b.1) {
                    best = Some((idx, len, None));
                }
            } else if let Some(d) = dec {
                let m = crate::sticky_slot::reconcile_respelled_prefix(&e.tokens, prompt, d);
                if m.held_end == e.tokens.len() && m.prompt_end < prompt.len() {
                    let mut eff =
                        Vec::with_capacity(e.tokens.len() + (prompt.len() - m.prompt_end));
                    eff.extend_from_slice(&e.tokens);
                    eff.extend_from_slice(&prompt[m.prompt_end..]);
                    let reuse_len = e.tokens.len();
                    if best.as_ref().is_none_or(|b| reuse_len > b.1) {
                        best = Some((idx, reuse_len, Some(eff)));
                    }
                }
            }
        }
        let (idx, reuse_len, eff) = best?;
        let eff_len = eff.as_ref().map_or(prompt.len(), Vec::len);
        if !allow_selected(reuse_len, eff_len) {
            self.pre_read_rejects = self.pre_read_rejects.saturating_add(1);
            self.pre_read_avoided_bytes = self
                .pre_read_avoided_bytes
                .saturating_add(self.entries[idx].total_bytes as u64);
            return None;
        }
        let sid = self.entries[idx].session_id;
        let kv_len = self.entries[idx].kv_bytes_len;
        let rec_len = self.entries[idx].rec_bytes_len;
        let mut retained = self.entries[idx].total_bytes;
        let delta_meta_opt = self.entries[idx].delta_meta_1617.clone();

        let (base_session_id, base_kv_rec_lens, expected_host_bytes) =
            if let Some(ref dm) = delta_meta_opt {
                let base_info = self
                    .entries
                    .iter()
                    .find(|e| {
                        e.session_id == dm.base_session_id
                            && e.delta_meta_1617.is_none()
                            && e.payload_sha256 == dm.base_payload_sha256
                    })
                    .map(|e| (e.session_id, e.kv_bytes_len, e.rec_bytes_len, e.total_bytes));
                let Some((bsid, b_kv_len, b_rec_len, b_tot)) = base_info else {
                    let bad = self.entries.remove(idx);
                    self.remove_entry_classified_1119(bad.session_id, bad.total_bytes);
                    self.async_restore_failures_1670 =
                        self.async_restore_failures_1670.saturating_add(1);
                    return None;
                };
                retained = retained.saturating_add(b_tot);
                let stitched_host = b_kv_len.saturating_add(kv_len).saturating_add(rec_len);
                (Some(bsid), Some((b_kv_len, b_rec_len)), stitched_host)
            } else {
                (None, None, kv_len.saturating_add(rec_len))
            };

        self.pin_session_for_restore_1695(sid);
        if let Some(bsid) = base_session_id {
            self.pin_session_for_restore_1695(bsid);
        }
        self.budget.open_read_retained_bytes = self
            .budget
            .open_read_retained_bytes
            .saturating_add(retained);
        self.async_restore_dispatches_1670 = self.async_restore_dispatches_1670.saturating_add(1);

        let reader = match base_session_id {
            Some(bsid) => self.evictor.spawn_reader_handle_1670(&[sid, bsid]),
            None => self.evictor.spawn_reader_handle_1670(&[sid]),
        };

        Some(DiskRestoreTicket1670 {
            session_id: sid,
            base_session_id,
            expected_len: reuse_len,
            eff_prompt: eff,
            kv_bytes_len: kv_len,
            rec_bytes_len: rec_len,
            retained_disk_bytes: retained,
            expected_host_bytes,
            delta_meta_1617: delta_meta_opt,
            base_kv_rec_lens,
            restore_strategy: self.restore_strategy,
            reader,
            test_delay_ms_1670: self.inject_async_restore_delay_ms_1670,
        })
    }

    /// Issue `#1670` Phase C: Unpins `payload.session_id` (and base if delta), releases
    /// `open_read_retained_bytes`, updates LRU/reuse counters on success, and purges corrupt
    /// entries fail-closed on SHA-256 / IO mismatch.
    #[allow(clippy::type_complexity)]
    pub fn finalize_async_restore_1670(
        &mut self,
        payload: DiskRestorePayload1670,
    ) -> Result<
        Option<(
            usize,
            crate::sticky_slot::ParkedPromptSnapshot,
            Option<Vec<u32>>,
        )>,
        String,
    > {
        self.budget.open_read_retained_bytes = self
            .budget
            .open_read_retained_bytes
            .saturating_sub(payload.retained_disk_bytes);
        self.unpin_session_for_restore_1695(payload.session_id);
        if let Some(bsid) = payload.base_session_id {
            self.unpin_session_for_restore_1695(bsid);
        }
        match payload.outcome {
            Ok(Some((snap, tm))) => {
                self.evictor.last_restore_timings.set(tm);
                self.tick = self.tick.saturating_add(1);
                if let Some(entry) = self
                    .entries
                    .iter_mut()
                    .find(|e| e.session_id == payload.session_id)
                {
                    entry.last_used_tick = self.tick;
                    entry.reuse_count = entry.reuse_count.saturating_add(1);
                }
                self.restores = self.restores.saturating_add(1);
                self.async_restore_completions_1670 =
                    self.async_restore_completions_1670.saturating_add(1);
                Ok(Some((payload.expected_len, snap, payload.eff_prompt)))
            }
            Ok(None) => {
                if let Some(pos) = self
                    .entries
                    .iter()
                    .position(|e| e.session_id == payload.session_id)
                {
                    if self.is_entry_evictable_1695(payload.session_id) {
                        let bad = self.entries.remove(pos);
                        self.remove_entry_classified_1119(bad.session_id, bad.total_bytes);
                    }
                }
                self.async_restore_failures_1670 =
                    self.async_restore_failures_1670.saturating_add(1);
                Ok(None)
            }
            Err(e) => {
                self.async_restore_failures_1670 =
                    self.async_restore_failures_1670.saturating_add(1);
                Err(e)
            }
        }
    }

    /// Issue `#1097`: Tight-budget NVMe Pop-Before-Park pre-read of single resident snapshot `X`
    /// BEFORE writing outgoing `Y` (`max(x, y) <= D < x + y`).
    ///
    /// Preserves `#830`/`#1022` capacity conservation via atomic ownership transfer
    /// (`total_disk_bytes -> open_read_retained_bytes`, counted once, never doubled), verifies
    /// size + SHA-256 + EOF directly into the final destination `(kv_bytes, recurrent_bytes)`
    /// via `DirectSplitRead`, closes the file handle, and runs `remove_session_checked`.
    /// On unlink error, rolls back accounting (`open_read = 0`, `total_disk = x_bytes`) and
    /// returns `Err(...)` so caller MUST stop `Y`'s write.
    #[allow(clippy::too_many_arguments)]
    pub fn try_take_for_tight_swap_1097(
        &mut self,
        model_sha: &str,
        quant_mode: &str,
        prompt: &[u32],
        loop_adapter_sha: &str,
        loop_passes: u32,
        dec: Option<&dyn crate::sticky_slot::TokenByteDecoder>,
        y_bytes: usize,
        avail_host_bytes_override: Option<usize>,
        allow_selected: impl Fn(usize, usize) -> bool,
    ) -> Result<DiskTightSwapOutcome1097, String> {
        let Some(entry_ref) = self.entries.first() else {
            return Ok(DiskTightSwapOutcome1097::NotEligible);
        };
        let x_bytes = entry_ref.total_bytes;
        if !crate::generated_low_ir::should_disk_pop_before_park_1097_ir(
            x_bytes as u64,
            y_bytes as u64,
            self.budget.disk_budget_bytes as u64,
            self.entries.len() as u64,
            self.budget.queued_write_bytes as u64,
            self.budget.open_read_retained_bytes as u64,
            false,
            true,
            entry_ref.pure_prefill_verified,
        ) {
            return Ok(DiskTightSwapOutcome1097::NotEligible);
        }
        if !crate::generated_low_ir::nvme_tight_swap_scope_matches_1106_ir(
            entry_ref.key.model_sha == model_sha,
            entry_ref.key.quant_mode == quant_mode,
            entry_ref.key.loop_adapter_sha == loop_adapter_sha,
            entry_ref.key.loop_passes == loop_passes,
        ) {
            return Ok(DiskTightSwapOutcome1097::NotEligible);
        }
        let matched: Option<(usize, Option<Vec<u32>>)> =
            if crate::generated_low_ir::nvme_tight_swap_exact_prefix_1106_ir(
                entry_ref.tokens.len() as u64,
                prompt.len() as u64,
                prompt.starts_with(&entry_ref.tokens),
            ) {
                Some((entry_ref.tokens.len(), None))
            } else {
                dec.and_then(|d| {
                    let m = crate::sticky_slot::reconcile_respelled_prefix(
                        &entry_ref.tokens,
                        prompt,
                        d,
                    );
                    (m.held_end == entry_ref.tokens.len() && m.prompt_end < prompt.len()).then(
                        || {
                            let mut eff = Vec::with_capacity(
                                entry_ref.tokens.len() + (prompt.len() - m.prompt_end),
                            );
                            eff.extend_from_slice(&entry_ref.tokens);
                            eff.extend_from_slice(&prompt[m.prompt_end..]);
                            (entry_ref.tokens.len(), Some(eff))
                        },
                    )
                })
            };
        let Some((reuse_len, eff)) = matched else {
            return Ok(DiskTightSwapOutcome1097::NotEligible);
        };
        let eff_len = eff.as_ref().map_or(prompt.len(), Vec::len);
        if !allow_selected(reuse_len, eff_len) {
            self.pre_read_rejects = self.pre_read_rejects.saturating_add(1);
            self.pre_read_avoided_bytes =
                self.pre_read_avoided_bytes.saturating_add(x_bytes as u64);
            return Ok(DiskTightSwapOutcome1097::NotEligible);
        }
        // Probe host RAM only after all cheap O(1) tight-budget + prefix + #1032 gates pass
        // so generous-budget (`D >= x + y`) paths perform zero `/proc` syscalls.
        let avail_host_bytes =
            avail_host_bytes_override.unwrap_or_else(crate::host_ram::available_host_ram_bytes);
        const HOST_HEADROOM_1097: u64 = crate::generated_spec::NVME_HOST_HEADROOM_1097_1565_SSOT;
        if !crate::generated_low_ir::host_ram_admits_disk_preread_1097_ir(
            avail_host_bytes as u64,
            x_bytes as u64,
            HOST_HEADROOM_1097,
        ) {
            return Ok(DiskTightSwapOutcome1097::NotEligible);
        }

        // Step A (Ownership Transfer): move `x_bytes` from `total_disk_bytes` to
        // `open_read_retained_bytes` atomically — counted ONCE, never doubled or prematurely freed.
        let entry_x = self.entries.remove(0);
        let sid = entry_x.session_id;
        let kv_len = entry_x.kv_bytes_len;
        let rec_len = entry_x.rec_bytes_len;
        self.budget.total_disk_bytes = self.budget.total_disk_bytes.saturating_sub(x_bytes);
        self.budget.open_read_retained_bytes =
            self.budget.open_read_retained_bytes.saturating_add(x_bytes);

        // Step B: DirectSplitRead into final `(kv_bytes, recurrent_bytes)` + SHA-256 + EOF + close.
        let read_res = self
            .evictor
            .restore_stream_bytes_into_pair(sid, kv_len, rec_len);
        let tm = self.evictor.last_restore_timings();

        let (outcome, uerr) = if std::mem::replace(&mut self.inject_next_unlink_error_1097, false) {
            (
                crate::generated_low_ir::nvme_unlink_classify_outcome_1106_ir(false, true),
                Some("injected unlink failure (EACCES) for #1097/#1106 test".to_string()),
            )
        } else {
            self.evictor.remove_session_classified_1106(sid)
        };
        self.budget.open_read_retained_bytes =
            self.budget.open_read_retained_bytes.saturating_sub(x_bytes);
        let reclaim = crate::generated_low_ir::nvme_unlink_reclaimable_bytes_1106_ir(
            outcome,
            x_bytes as u64,
            false,
        ) as usize;
        let still_accounted = x_bytes.saturating_sub(reclaim);
        let needs_retry = crate::generated_low_ir::nvme_unlink_needs_retry_1106_ir(outcome);
        let bytes_reclaimed =
            crate::generated_low_ir::nvme_unlink_next_reclaimed_1106_ir(outcome, false);

        match read_res {
            Ok(Some((kv_bytes, recurrent_bytes))) => {
                if !crate::generated_low_ir::nvme_unlink_needs_retry_1106_ir(outcome) {
                    self.tick = self.tick.saturating_add(1);
                    self.restores = self.restores.saturating_add(1);
                    self.tight_swap_prereads_1097 = self.tight_swap_prereads_1097.saturating_add(1);
                    return Ok(DiskTightSwapOutcome1097::Ready {
                        expected_len: reuse_len,
                        snapshot: crate::sticky_slot::ParkedPromptSnapshot {
                            kv_bytes,
                            recurrent_bytes,
                        },
                        eff_prompt: eff,
                        read_ms: tm.read_ms,
                        sha_ms: tm.sha_ms,
                        total_ms: tm.total_ms,
                    });
                }
                self.budget.total_disk_bytes =
                    self.budget.total_disk_bytes.saturating_add(still_accounted);
                if crate::generated_low_ir::nvme_unlink_next_reclaimed_1106_ir(outcome, false) {
                    self.pending_unlinks_1106.push(PendingUnlinkTombstone1106 {
                        session_id: sid,
                        accounted_bytes: x_bytes,
                        bytes_reclaimed: true,
                    });
                } else {
                    self.entries.push(entry_x);
                }
                self.tight_swap_unlink_errors_1097 =
                    self.tight_swap_unlink_errors_1097.saturating_add(1);
                Err(uerr.unwrap_or_else(|| "NVMe unlink failed".to_string()))
            }
            Ok(None) | Err(_) => {
                // Corrupt or missing X: NEVER restore corrupted bytes (`nvme_corrupt_requeue_restorable_1106_ir == false`).
                self.budget.total_disk_bytes =
                    self.budget.total_disk_bytes.saturating_add(still_accounted);
                if !needs_retry {
                    return Ok(DiskTightSwapOutcome1097::CorruptPurged);
                }
                debug_assert!(
                    !crate::generated_low_ir::nvme_corrupt_requeue_restorable_1106_ir(outcome)
                );
                self.pending_unlinks_1106.push(PendingUnlinkTombstone1106 {
                    session_id: sid,
                    accounted_bytes: x_bytes,
                    bytes_reclaimed,
                });
                self.tight_swap_unlink_errors_1097 =
                    self.tight_swap_unlink_errors_1097.saturating_add(1);
                Err(uerr.unwrap_or_else(|| "NVMe corrupt unlink failed".to_string()))
            }
        }
    }

    /// Returns the filesystem path of the first parked `.tmp` file (for `#1106` tests).
    pub fn first_entry_tmp_path_1106(&self) -> Option<PathBuf> {
        self.entries
            .first()
            .map(|e| self.evictor.tmp_path(e.session_id))
    }

    /// Returns the filesystem path of the first parked `.evict.bin` file (for `#1097` tests).
    pub fn first_entry_file_path(&self) -> Option<PathBuf> {
        self.entries
            .first()
            .map(|e| self.evictor.final_path(e.session_id))
    }

    /// Returns the `total_bytes` of the first parked entry if present (`#1097`).
    #[inline]
    pub fn first_entry_total_bytes(&self) -> Option<usize> {
        self.entries.first().map(|e| e.total_bytes)
    }
}

#[cfg(test)]
mod streaming_evict_tests {
    use super::*;

    #[test]
    fn streaming_disk_evict_0ulp_roundtrip_yields_and_frees_cells_incrementally() {
        let dir = std::env::temp_dir().join(format!(
            "leansonic_streaming_evict_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let cell_bytes = 4096usize;
        let total_cells = 12usize;
        // 16 KiB staging = 4 cells/chunk -> 3 chunks -> 2 decode yields!
        let mut evictor = StreamingDiskEvictor::open(&dir, 16 * 1024, 100).unwrap();
        let src: Vec<u8> = (0..total_cells * cell_bytes)
            .map(|i| ((i * 31 + 7) & 0xFF) as u8)
            .collect();
        let mut freed = Vec::new();
        let mut yields = Vec::new();
        let receipt = evictor
            .evict_session_streaming(
                42,
                total_cells,
                cell_bytes,
                |ci, dst| {
                    dst.copy_from_slice(&src[ci * cell_bytes..(ci + 1) * cell_bytes]);
                    Ok(())
                },
                |ci| freed.push(ci),
                |prog| {
                    yields.push(prog);
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(receipt.chunks_written, 3);
        assert_eq!(receipt.yield_count, 2);
        assert_eq!(freed, (0..total_cells).collect::<Vec<_>>());
        assert_eq!(yields[0].cells_freed, 4);
        assert_eq!(yields[1].cells_freed, 8);
        assert!(evictor.can_restore(42));
        let restored = evictor.restore_session(42, cell_bytes).unwrap().unwrap();
        assert_eq!(
            restored, src,
            "streaming Disk-Tier restore must be 0-ULP exact"
        );
        // Verify non-reentrant guard & fail-closed restore when state == Evicting.
        evictor.states.insert(99, StreamingEvictState::Evicting);
        assert!(!evictor.can_restore(99));
        assert!(evictor.restore_session(99, cell_bytes).unwrap().is_none());
        let err = evictor
            .evict_session_streaming(99, 1, cell_bytes, |_, _| Ok(()), |_| {}, |_| Ok(()))
            .unwrap_err();
        assert!(err.contains("already evicting"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn nvme_prefix_cache_rejects_tmpfs_and_ramfs_683() {
        const EXT4_MAGIC: i64 = crate::generated_spec::NVME_EXT4_MAGIC_1565_SSOT;
        const XFS_MAGIC: i64 = crate::generated_spec::NVME_XFS_MAGIC_1565_SSOT;
        const BTRFS_MAGIC: i64 = crate::generated_spec::NVME_BTRFS_MAGIC_1565_SSOT;

        assert!(is_volatile_ram_fs_type(TMPFS_MAGIC));
        assert!(is_volatile_ram_fs_type(RAMFS_MAGIC));
        assert!(!is_volatile_ram_fs_type(EXT4_MAGIC));
        assert!(!is_volatile_ram_fs_type(XFS_MAGIC));
        assert!(!is_volatile_ram_fs_type(BTRFS_MAGIC));

        let err_tmpfs = validate_backing_fs_type(TMPFS_MAGIC, false).unwrap_err();
        assert!(err_tmpfs.contains("tmpfs"));
        let err_ramfs = validate_backing_fs_type(RAMFS_MAGIC, false).unwrap_err();
        assert!(err_ramfs.contains("ramfs"));

        assert!(validate_backing_fs_type(EXT4_MAGIC, false).is_ok());
        assert!(validate_backing_fs_type(XFS_MAGIC, false).is_ok());
        // Explicit opt-in permits tmpfs/ramfs
        assert!(validate_backing_fs_type(TMPFS_MAGIC, true).is_ok());
        assert!(validate_backing_fs_type(RAMFS_MAGIC, true).is_ok());

        // On Linux hosts where `/dev/shm` is mounted as `tmpfs`, verify fail-closed live rejection
        // without creating any directory on `/dev/shm`.
        #[cfg(target_os = "linux")]
        {
            let shm_probe = Path::new("/dev/shm").join(format!(
                "leansonic_tmpfs_reject_test_{}",
                std::process::id()
            ));
            if probe_linux_statfs_type(Path::new("/dev/shm")) == Some(TMPFS_MAGIC) {
                let err = NvmePrefixCache::open(&shm_probe, 4 * 1024 * 1024, 1024)
                    .err()
                    .expect("NvmePrefixCache::open must fail-closed on /dev/shm tmpfs");
                assert!(err.contains("tmpfs"));
                assert!(
                    !shm_probe.exists(),
                    "fail-closed tmpfs rejection must not create directories"
                );
            }
        }
    }

    #[test]
    fn async_nvme_budget_and_ram_drain_gate_invariants_830() {
        let state = AsyncDiskBudgetState {
            total_disk_bytes: 600,
            queued_write_bytes: 250,
            open_read_retained_bytes: 100,
            disk_budget_bytes: 1000,
        };
        assert_eq!(state.accounted_bytes(), 950);
        // 50 B fits (`600 + 250 + 100 + 50 = 1000 <= 1000`), whereas 51 B is blocked even though
        // `total_disk_bytes + 51 = 651 <= 1000` (prevents `basalt#2581` overshoot).
        assert!(state.can_admit_new_write(50));
        assert!(!state.can_admit_new_write(51));

        // `Strata#9664` RAM drain gate: immediate `avail = 400 < 500`, but draining `150`
        // pending async-writer release bytes raises available RAM to `550 >= 500` (admitted).
        assert!(!ram_gate_admits_after_writer_drain(400, 0, 500));
        assert!(ram_gate_admits_after_writer_drain(400, 150, 500));
        assert!(!ram_gate_admits_after_writer_drain(400, 99, 500));
    }

    #[test]
    fn red_green_1022_disk_budget_overflow_four_boundary_cases() {
        use crate::generated_low_ir::{
            nvme_backing_fs_allowed_1022_ir, nvme_can_admit_new_write_1022_ir,
            nvme_clamp_evict_staging_bytes_1022_ir, nvme_clamp_verify_threads_1022_ir,
            nvme_drop_superseded_allowed_1022_ir, nvme_evict_cell_bytes_valid_1022_ir,
            nvme_evict_state_can_restore_1022_ir, nvme_evict_state_can_start_1022_ir,
            nvme_is_volatile_ram_fs_type_1022_ir, nvme_lru_write_possible_1022_ir,
            nvme_ram_gate_admits_after_writer_drain_1022_ir,
            nvme_should_use_pipelined_restore_1022_ir,
        };

        let m = usize::MAX;
        let cases: [(usize, usize, usize, usize, bool); 4] = [
            (m - 1, 0, 0, 1, true),
            (m, 0, 0, 1, false),
            (m, 1, 0, 0, false),
            (m - 1, 1, 1, 0, false),
        ];
        for (total, queued, open_read, new_write, want) in cases {
            let s = AsyncDiskBudgetState {
                total_disk_bytes: total,
                queued_write_bytes: queued,
                open_read_retained_bytes: open_read,
                disk_budget_bytes: m,
            };
            let oracle_checked = total
                .checked_add(queued)
                .and_then(|v| v.checked_add(open_read))
                .and_then(|v| v.checked_add(new_write))
                .is_some_and(|sum| sum <= m);
            assert_eq!(oracle_checked, want);
            assert_eq!(
                s.can_admit_new_write(new_write),
                want,
                "case ({total}, {queued}, {open_read}, {new_write}) at budget=usize::MAX"
            );
            assert_eq!(
                nvme_can_admit_new_write_1022_ir(
                    total as u64,
                    queued as u64,
                    open_read as u64,
                    new_write as u64,
                    m as u64,
                ),
                want
            );
        }

        // Additional differential boundary checks across all #1022 LowRustIR guards & SSOT constants:
        assert_eq!(DEFAULT_BLOCK_TOKENS, 1024);
        assert_eq!(SEGMENT_BYTES, 1024 * 1024);
        assert_eq!(DEFAULT_EVICT_STAGING_BYTES, 16 * 1024 * 1024);
        assert_eq!(MAX_EVICT_STAGING_BYTES, 32 * 1024 * 1024);
        assert_eq!(DEFAULT_EVICT_YIELD_MS, 100);
        assert_eq!(MAX_PIPELINED_SHA256_IN_FLIGHT, 6);
        assert_eq!(MAX_EXTRA_SHA256_VERIFY_WORKERS, 3);
        assert_eq!(MIN_PARALLEL_SHA256_CHUNKS, 4);

        // Volatile FS fail-closed parity
        assert!(nvme_is_volatile_ram_fs_type_1022_ir(TMPFS_MAGIC as u64));
        assert!(nvme_is_volatile_ram_fs_type_1022_ir(RAMFS_MAGIC as u64));
        assert!(!nvme_backing_fs_allowed_1022_ir(TMPFS_MAGIC as u64, false));
        assert!(!nvme_backing_fs_allowed_1022_ir(RAMFS_MAGIC as u64, false));
        assert!(nvme_backing_fs_allowed_1022_ir(TMPFS_MAGIC as u64, true));
        assert!(nvme_backing_fs_allowed_1022_ir(0xEF53, false));

        // RAM drain gate u64::MAX saturation parity
        assert!(nvme_ram_gate_admits_after_writer_drain_1022_ir(
            u64::MAX,
            1,
            u64::MAX
        ));
        assert!(!nvme_ram_gate_admits_after_writer_drain_1022_ir(
            u64::MAX - 2,
            1,
            u64::MAX
        ));

        // Staging clamp, thread clamp, pipelined restore gate, lifecycle & active-transfer guards
        assert_eq!(nvme_clamp_evict_staging_bytes_1022_ir(0), 4096);
        assert_eq!(
            nvme_clamp_evict_staging_bytes_1022_ir(u64::MAX),
            MAX_EVICT_STAGING_BYTES as u64
        );
        assert_eq!(nvme_clamp_verify_threads_1022_ir(0), 1);
        assert_eq!(nvme_clamp_verify_threads_1022_ir(99), 4);
        assert!(nvme_should_use_pipelined_restore_1022_ir(true, 4, 4, 4));
        assert!(!nvme_should_use_pipelined_restore_1022_ir(false, 4, 4, 4));
        assert!(!nvme_should_use_pipelined_restore_1022_ir(true, 3, 4, 4));
        assert!(!nvme_should_use_pipelined_restore_1022_ir(true, 4, 3, 4));
        assert!(!nvme_should_use_pipelined_restore_1022_ir(true, 4, 4, 3));
        assert!(!nvme_evict_state_can_start_1022_ir(
            StreamingEvictState::Evicting.tag()
        ));
        assert!(nvme_evict_state_can_start_1022_ir(
            StreamingEvictState::Idle.tag()
        ));
        assert!(nvme_evict_state_can_restore_1022_ir(
            StreamingEvictState::Committed.tag()
        ));
        assert!(!nvme_evict_state_can_restore_1022_ir(
            StreamingEvictState::Aborted.tag()
        ));
        assert!(!nvme_evict_cell_bytes_valid_1022_ir(0, 4096));
        assert!(nvme_evict_cell_bytes_valid_1022_ir(4096, 4096));
        assert!(!nvme_evict_cell_bytes_valid_1022_ir(4097, 4096));
        assert!(!nvme_lru_write_possible_1022_ir(1, 0));
        assert!(nvme_lru_write_possible_1022_ir(1024, 1024));
        assert!(!nvme_lru_write_possible_1022_ir(1025, 1024));
        assert!(nvme_drop_superseded_allowed_1022_ir(0, 0));
        assert!(!nvme_drop_superseded_allowed_1022_ir(1, 0));
        assert!(!nvme_drop_superseded_allowed_1022_ir(0, 1));
    }

    #[test]
    fn streaming_disk_park_store_routing_budget_abort_corruption_and_tmpfs_846() {
        use crate::sticky_slot::{
            decide_prompt_park_route, PromptParkFit, PromptParkKey, PromptParkMode, PromptParkPool,
            PromptParkRoute,
        };

        // 1. Typed PromptParkFit separation & routing truth table (mirrors Lean 4 #846)
        let mut pool = PromptParkPool::new(1024);
        assert!(pool.holds_total_budget(1024));
        assert!(!pool.holds_total_budget(1025));
        assert_eq!(pool.classify_fit(512), PromptParkFit::FitsNow);
        assert_eq!(pool.classify_fit(1025), PromptParkFit::ExceedsTotalBudget);
        let zero_pool = PromptParkPool::new(0);
        assert_eq!(zero_pool.classify_fit(1), PromptParkFit::ExceedsTotalBudget);

        // Occupy 700 B so 600 B fits total budget (<=1024) but requires LRU eviction (>324 free)
        let k_fill = PromptParkKey::from_tokens("m", "nvfp4", &[1, 2, 3]);
        assert!(pool.park(
            k_fill,
            vec![1, 2, 3],
            crate::sticky_slot::ParkedPromptSnapshot {
                kv_bytes: vec![0u8; 600],
                recurrent_bytes: vec![0u8; 100],
            }
        ));
        assert_eq!(pool.classify_fit(300), PromptParkFit::FitsNow);
        assert_eq!(pool.classify_fit(600), PromptParkFit::FitsAfterEviction);
        assert_eq!(pool.classify_fit(1200), PromptParkFit::ExceedsTotalBudget);

        assert_eq!(
            decide_prompt_park_route(
                PromptParkMode::Auto,
                PromptParkFit::ExceedsTotalBudget,
                true
            ),
            PromptParkRoute::StreamDisk
        );
        assert_eq!(
            decide_prompt_park_route(
                PromptParkMode::Auto,
                PromptParkFit::ExceedsTotalBudget,
                false
            ),
            PromptParkRoute::Drop
        );
        assert_eq!(
            decide_prompt_park_route(PromptParkMode::Auto, PromptParkFit::FitsAfterEviction, true),
            PromptParkRoute::RamImage
        );
        assert_eq!(
            decide_prompt_park_route(PromptParkMode::Stream, PromptParkFit::FitsNow, true),
            PromptParkRoute::StreamDisk
        );
        assert_eq!(
            decide_prompt_park_route(
                PromptParkMode::Image,
                PromptParkFit::ExceedsTotalBudget,
                true
            ),
            PromptParkRoute::Drop
        );
        assert!(PromptParkMode::parse("auto").is_ok());
        assert!(PromptParkMode::parse("stream").is_ok());
        assert!(PromptParkMode::parse("image").is_ok());
        assert!(PromptParkMode::parse("bogus").is_err());

        // 2. StreamingDiskParkStore: bounded staging, 0-ULP roundtrip, LRU budget, abort, corruption
        let dir = std::env::temp_dir().join(format!(
            "leansonic_streaming_disk_park_846_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let mut store = StreamingDiskParkStore::open_checked(&dir, 40 * 1024, 8 * 1024, 1, true)
            .expect("open store");
        assert_eq!(store.staging_bytes(), 8 * 1024);

        let kv1: Vec<u8> = (0..18 * 1024)
            .map(|i| ((i * 17 + 3) & 0xff) as u8)
            .collect();
        let rec1: Vec<u8> = (0..6 * 1024)
            .map(|i| ((i * 29 + 11) & 0xff) as u8)
            .collect();
        let mut combined1 = kv1.clone();
        combined1.extend_from_slice(&rec1);
        let toks1: Vec<u32> = (100..164).collect();
        let k1 = PromptParkKey::from_tokens_with_loop("qwen4", "nvfp4", &toks1, "", 1);
        let mut yield_hits = 0usize;
        let rcpt = store
            .stream_park_byte_stream(
                k1.clone(),
                toks1.clone(),
                kv1.len(),
                rec1.len(),
                |off, dst| {
                    dst.copy_from_slice(&combined1[off..off + dst.len()]);
                    Ok(())
                },
                |_prog| {
                    yield_hits += 1;
                    Ok(())
                },
            )
            .expect("stream park 1");
        assert!(
            yield_hits >= 2,
            "must yield across 8 KiB chunks of 24 KiB payload"
        );
        assert_eq!(rcpt.total_bytes, 24 * 1024);
        assert_eq!(store.budget_state().total_disk_bytes, 24 * 1024);
        assert_eq!(store.budget_state().queued_write_bytes, 0);

        // 0-ULP prefix restore
        let mut query1 = toks1.clone();
        query1.push(999);
        let (rlen, snap, eff) = store
            .restore_longest_prefix_respelled_matching(
                "qwen4",
                "nvfp4",
                &query1,
                "",
                1,
                None,
                |_| true,
            )
            .expect("restore ok")
            .expect("must hit");
        assert_eq!(rlen, toks1.len());
        assert!(eff.is_none());
        assert_eq!(snap.kv_bytes, kv1);
        assert_eq!(snap.recurrent_bytes, rec1);
        assert_eq!(store.budget_state().open_read_retained_bytes, 0);

        // 3. Client disconnect / mid-eviction abort must clean `.tmp`, release budget, leave `len == 1`
        let toks_abort: Vec<u32> = (500..564).collect();
        let k_abort = PromptParkKey::from_tokens_with_loop("qwen4", "nvfp4", &toks_abort, "", 1);
        let err = store
            .stream_park_byte_stream(
                k_abort,
                toks_abort,
                10 * 1024,
                2 * 1024,
                |_off, dst| {
                    dst.fill(0xAB);
                    Ok(())
                },
                |_prog| Err("client disconnected mid-eviction".to_string()),
            )
            .unwrap_err();
        assert!(err.contains("disconnected"));
        assert_eq!(store.aborts, 1);
        assert_eq!(store.budget_state().queued_write_bytes, 0);
        assert_eq!(store.len(), 1);

        // 4. Disk budget exhaustion fails closed cleanly
        let toks_huge: Vec<u32> = (700..764).collect();
        let k_huge = PromptParkKey::from_tokens_with_loop("qwen4", "nvfp4", &toks_huge, "", 1);
        assert!(store
            .stream_park_byte_stream(
                k_huge,
                toks_huge,
                50 * 1024,
                1024,
                |_, _| Ok(()),
                |_| Ok(()),
            )
            .is_err());

        // 5. Bit-flip corruption on disk must fail closed (Ok(None) + purge)
        let fin_path = dir.join(format!("sess_{:016x}.evict.bin", 1u64));
        let mut corrupt = fs::read(&fin_path).expect("read committed file");
        corrupt[40] ^= 0x01;
        fs::write(&fin_path, &corrupt).expect("write flipped byte");
        let after_corrupt = store
            .restore_longest_prefix_respelled_matching(
                "qwen4",
                "nvfp4",
                &query1,
                "",
                1,
                None,
                |_| true,
            )
            .expect("corrupt restore fails closed to Ok(None)");
        assert!(after_corrupt.is_none(), "1-bit flip must fail closed");
        assert_eq!(store.len(), 0);
        assert_eq!(store.budget_state().total_disk_bytes, 0);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn streaming_evictor_sha256_backends_cross_read_byte_identical_861() {
        let dir =
            std::env::temp_dir().join(format!("leansonic_sha_cross_861_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let payload: Vec<u8> = (0..(130 * 1024 + 55))
            .map(|i| ((i * 73 + 19) % 251) as u8)
            .collect();

        let backends = [
            Sha256Backend::LegacyAllocScalar,
            Sha256Backend::BorrowedScalar,
            Sha256Backend::Auto,
        ];
        let mut raw_files: Vec<Vec<u8>> = Vec::new();
        let mut footers: Vec<String> = Vec::new();

        for (idx, &backend) in backends.iter().enumerate() {
            let mut ev = StreamingDiskEvictor::open(&dir, 32 * 1024, 100).unwrap();
            ev.set_sha256_backend(backend);
            let sid = 1000u64;
            let rcpt = ev
                .evict_stream_bytes(
                    sid,
                    payload.len(),
                    |off, dst| {
                        dst.copy_from_slice(&payload[off..off + dst.len()]);
                        Ok(())
                    },
                    |_| Ok(()),
                )
                .unwrap();
            footers.push(rcpt.payload_sha256.clone());
            let file_bytes = fs::read(dir.join(format!("sess_{sid:016x}.evict.bin"))).unwrap();
            raw_files.push(file_bytes);

            // Cross-read the file written by `backend` using EVERY other backend!
            for &reader_backend in &backends {
                ev.set_sha256_backend(reader_backend);
                let restored = ev
                    .restore_stream_bytes(sid)
                    .unwrap()
                    .expect("cross-backend restore must succeed");
                assert_eq!(
                    restored, payload,
                    "cross-backend payload mismatch writer={backend:?} reader={reader_backend:?} idx={idx}"
                );
            }
        }
        // Files written by A, B, and C must be 100% byte-for-byte identical!
        assert_eq!(footers[0], footers[1]);
        assert_eq!(footers[0], footers[2]);
        assert_eq!(raw_files[0], raw_files[1]);
        assert_eq!(raw_files[0], raw_files[2]);

        // Corruption & truncation fail closed across all backends
        let fin = dir.join(format!("sess_{:016x}.evict.bin", 1000u64));
        let mut bad = raw_files[0].clone();
        bad[24 + 777] ^= 0x01;
        fs::write(&fin, &bad).unwrap();
        let mut ev = StreamingDiskEvictor::open(&dir, 32 * 1024, 100).unwrap();
        ev.states.insert(1000, StreamingEvictState::Committed);
        for &backend in &backends {
            ev.set_sha256_backend(backend);
            assert!(
                ev.restore_stream_bytes(1000).unwrap().is_none(),
                "1-bit corruption must fail closed on {backend:?}"
            );
        }
        // Short-read / truncation
        fs::write(&fin, &raw_files[0][..raw_files[0].len() - 1]).unwrap();
        for &backend in &backends {
            ev.set_sha256_backend(backend);
            assert!(
                ev.restore_stream_bytes(1000).unwrap().is_none(),
                "1-byte truncation must fail closed on {backend:?}"
            );
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn direct_split_disk_restore_boundaries_corruption_eof_and_zero_leak_862() {
        let dir =
            std::env::temp_dir().join(format!("leansonic_direct_split_862_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);

        // Test exact boundary cases around chunk_stride = 32 KiB:
        // - kv_len = 0 (all recurrent), rec_len = 0 (all kv)
        // - kv_len = stride - 1, stride, stride + 1 (exact straddling & non-straddling boundaries)
        // - unaligned odd lengths across multiple chunks
        let stride = 32 * 1024usize;
        let cases: &[(usize, usize)] = &[
            (0, 129),
            (129, 0),
            (stride - 1, 1),
            (stride - 1, 777),
            (stride, 777),
            (stride + 1, 777),
            (2 * stride + 13, 2 * stride + 55),
            (stride - 65, stride + 131),
        ];

        let mut store =
            StreamingDiskParkStore::open_checked(&dir, 64 * 1024 * 1024, stride, 100, true)
                .unwrap();

        for (case_idx, &(kv_len, rec_len)) in cases.iter().enumerate() {
            let kv_ref: Vec<u8> = (0..kv_len)
                .map(|i| ((i * 131 + case_idx * 17 + 3) % 251) as u8)
                .collect();
            let rec_ref: Vec<u8> = (0..rec_len)
                .map(|i| ((i * 73 + case_idx * 29 + 11) % 251) as u8)
                .collect();
            let tokens: Vec<u32> = (0..16).map(|t| (case_idx * 100 + t + 1) as u32).collect();
            let mut prompt = tokens.clone();
            prompt.push(9999);
            let key = crate::sticky_slot::PromptParkKey::from_tokens_with_loop(
                "qwen4", "fp16", &tokens, "", 1,
            );
            let mut full = Vec::with_capacity(kv_len + rec_len);
            full.extend_from_slice(&kv_ref);
            full.extend_from_slice(&rec_ref);
            store
                .stream_park_byte_stream(
                    key,
                    tokens.clone(),
                    kv_len,
                    rec_len,
                    |off, dst| {
                        dst.copy_from_slice(&full[off..off + dst.len()]);
                        Ok(())
                    },
                    |_| Ok(()),
                )
                .unwrap();

            // Compare LegacyDoubleCopy vs DirectSplitRead byte-for-byte
            store.set_restore_strategy(DiskRestoreStrategy::LegacyDoubleCopy);
            let (r_leg, snap_leg, _) = store
                .restore_longest_prefix_respelled_matching(
                    "qwen4",
                    "fp16",
                    &prompt,
                    "",
                    1,
                    None,
                    |_| true,
                )
                .unwrap()
                .expect("legacy restore hit");
            store.set_restore_strategy(DiskRestoreStrategy::DirectSplitRead);
            let (r_dir, snap_dir, _) = store
                .restore_longest_prefix_respelled_matching(
                    "qwen4",
                    "fp16",
                    &prompt,
                    "",
                    1,
                    None,
                    |_| true,
                )
                .unwrap()
                .expect("direct restore hit");

            assert_eq!(r_leg, tokens.len());
            assert_eq!(r_dir, tokens.len());
            assert_eq!(snap_dir.kv_bytes, kv_ref, "kv mismatch case={case_idx}");
            assert_eq!(
                snap_dir.recurrent_bytes, rec_ref,
                "rec mismatch case={case_idx}"
            );
            assert_eq!(snap_dir.kv_bytes, snap_leg.kv_bytes);
            assert_eq!(snap_dir.recurrent_bytes, snap_leg.recurrent_bytes);
            assert_eq!(store.budget_state().open_read_retained_bytes, 0);
        }

        // Fail-closed negative cases: 1-bit flip in KV, 1-bit flip in rec, 1-byte truncation,
        // 1-byte trailing garbage, and header total mismatch — all must fail closed with
        // open_read_retained_bytes == 0 and NO restores increment!
        let fail_modes = [
            "flip_kv",
            "flip_rec",
            "truncate",
            "trailing_byte",
            "bad_hdr",
        ];
        for (idx, &fm) in fail_modes.iter().enumerate() {
            let kv_len = stride + 17;
            let rec_len = stride + 29;
            let full: Vec<u8> = (0..(kv_len + rec_len))
                .map(|i| ((i * 53 + idx) % 251) as u8)
                .collect();
            let tokens: Vec<u32> = (0..16).map(|t| (50_000 + idx * 100 + t) as u32).collect();
            let mut prompt = tokens.clone();
            prompt.push(8888);
            let key = crate::sticky_slot::PromptParkKey::from_tokens_with_loop(
                "qwen4", "fp16", &tokens, "", 1,
            );
            let rcpt = store
                .stream_park_byte_stream(
                    key,
                    tokens.clone(),
                    kv_len,
                    rec_len,
                    |off, dst| {
                        dst.copy_from_slice(&full[off..off + dst.len()]);
                        Ok(())
                    },
                    |_| Ok(()),
                )
                .unwrap();
            let fin = dir.join(format!("sess_{:016x}.evict.bin", rcpt.session_id));
            let mut raw = fs::read(&fin).unwrap();
            match fm {
                "flip_kv" => raw[24 + stride - 1] ^= 0x80,
                "flip_rec" => raw[24 + kv_len + 5] ^= 0x01,
                "truncate" => {
                    raw.pop();
                }
                "trailing_byte" => raw.push(0x42),
                "bad_hdr" => {
                    let fake_len = (kv_len + rec_len + 1) as u64;
                    raw[16..24].copy_from_slice(&fake_len.to_le_bytes());
                }
                _ => unreachable!(),
            }
            fs::write(&fin, &raw).unwrap();

            let restores_before = store.restores;
            let tick_before = store.tick;
            store.set_restore_strategy(DiskRestoreStrategy::DirectSplitRead);
            let res = store
                .restore_longest_prefix_respelled_matching(
                    "qwen4",
                    "fp16",
                    &prompt,
                    "",
                    1,
                    None,
                    |_| true,
                )
                .unwrap();
            assert!(res.is_none(), "mode={fm} must fail closed to Ok(None)");
            assert_eq!(
                store.restores, restores_before,
                "mode={fm} must not increment restores"
            );
            assert_eq!(
                store.tick, tick_before,
                "mode={fm} must not mutate LRU tick"
            );
            assert_eq!(
                store.budget_state().open_read_retained_bytes,
                0,
                "mode={fm} must release open_read_retained_bytes"
            );
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    #[ignore = "Pure-restore LD_PRELOAD peak-live-bytes harness for #862"]
    fn bench_restore_alloc_peak_862() {
        let dir = std::env::var("BENCH_862_ALLOC_DIR")
            .unwrap_or_else(|_| "/tmp/leansonic_alloc_peak_862".to_string());
        let arm = std::env::var("BENCH_862_ALLOC_ARM").unwrap_or_else(|_| "B".to_string());
        let kv_len: usize = 1_384_120_344; // exact 64K FP16 Qwen4 KV size
        let rec_len: usize = 67_031_232; // exact 64K FP16 Qwen4 ExactFp32 GDN size
        let _ = fs::remove_dir_all(&dir);

        let mut store = StreamingDiskParkStore::open_checked(
            &dir,
            4 * 1024 * 1024 * 1024,
            MAX_EVICT_STAGING_BYTES,
            100,
            true,
        )
        .unwrap();
        let tokens: Vec<u32> = (0..64).map(|i| i + 1).collect();
        let mut prompt = tokens.clone();
        prompt.push(9999);
        let key = crate::sticky_slot::PromptParkKey::from_tokens_with_loop(
            "qwen4", "fp16", &tokens, "", 1,
        );
        // Stream synthetic 64K FP16 payload to disk using ONLY <= 32 MiB staging (zero 1.45 GB alloc!)
        store
            .stream_park_byte_stream(
                key,
                tokens,
                kv_len,
                rec_len,
                |off, dst| {
                    for (i, b) in dst.iter_mut().enumerate() {
                        *b = ((off + i) % 251) as u8;
                    }
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();

        let strat = if arm == "A" {
            DiskRestoreStrategy::LegacyDoubleCopy
        } else {
            DiskRestoreStrategy::DirectSplitRead
        };
        store.set_restore_strategy(strat);
        store.set_sha256_backend(Sha256Backend::Auto);

        for _ in 0..5 {
            let (_, snap, _) = store
                .restore_longest_prefix_respelled_matching(
                    "qwen4",
                    "fp16",
                    &prompt,
                    "",
                    1,
                    None,
                    |_| true,
                )
                .unwrap()
                .expect("disk hit");
            assert_eq!(snap.kv_bytes.len(), kv_len);
            assert_eq!(snap.recurrent_bytes.len(), rec_len);
            drop(snap);
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn parallel_sha256_disk_restore_byte_identical_and_fail_closed_878() {
        // 1. Partition invariants across 1..=64 chunks x 1..=4 workers
        for n in 1usize..=64 {
            for w in 1usize..=4 {
                let parts = partition_sha256_chunk_ranges_878(n, w);
                assert_eq!(parts.len(), w.min(n));
                let mut cur = 0usize;
                for (lo, hi) in parts {
                    assert_eq!(lo, cur);
                    assert!(hi > lo);
                    cur = hi;
                }
                assert_eq!(cur, n);
            }
        }

        // 2. Boundary ±1 B, short tail, empty rec/kv across 1 vs 2 vs 4 threads
        let base_dir =
            std::env::temp_dir().join(format!("leansonic_par_sha_878_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base_dir);
        let stride = 4096usize;
        let cases: &[(usize, usize)] = &[
            (stride * 8, stride * 2),
            (stride * 8 - 1, stride * 2 + 1),
            (stride * 8 + 1, stride * 2 - 1),
            (stride * 9 + 17, 33),
            (stride * 11, 0),
            (0, stride * 11),
            (1, stride * 10 + 5),
            (stride * 10 + 5, 1),
        ];
        for (ci, &(kv_len, rec_len)) in cases.iter().enumerate() {
            let dir = base_dir.join(format!("c{ci}"));
            let mut ev = StreamingDiskEvictor::open(&dir, stride, 100).unwrap();
            let kv: Vec<u8> = (0..kv_len).map(|i| ((i * 37 + ci) % 251) as u8).collect();
            let rec: Vec<u8> = (0..rec_len)
                .map(|i| ((i * 53 + ci + 7) % 241) as u8)
                .collect();
            let mut merged = Vec::with_capacity(kv_len + rec_len);
            merged.extend_from_slice(&kv);
            merged.extend_from_slice(&rec);
            ev.evict_stream_bytes(
                1,
                merged.len(),
                |off, dst| {
                    dst.copy_from_slice(&merged[off..off + dst.len()]);
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();

            for &t in &[1usize, 2, 4] {
                ev.set_sha256_verify_threads(t);
                let (rk, rr) = ev
                    .restore_stream_bytes_into_pair(1, kv_len, rec_len)
                    .unwrap()
                    .expect("valid restore must succeed");
                assert_eq!(rk, kv, "kv mismatch case={ci} threads={t}");
                assert_eq!(rr, rec, "rec mismatch case={ci} threads={t}");
            }

            // 3. 1-bit flip must fail closed across all thread counts
            let path = ev.final_path(1);
            let mut raw = fs::read(&path).unwrap();
            let mid = 24 + (kv_len + rec_len) / 2;
            raw[mid] ^= 0x01;
            fs::write(&path, &raw).unwrap();
            for &t in &[1usize, 2, 4] {
                ev.set_sha256_verify_threads(t);
                assert!(
                    ev.restore_stream_bytes_into_pair(1, kv_len, rec_len)
                        .unwrap()
                        .is_none(),
                    "1-bit corruption must return None for threads={t}"
                );
            }
        }
        let _ = fs::remove_dir_all(&base_dir);
    }

    /// Exhaustive CPU correctness test for Issue `#910` (`PipelinedRead1Sha3` & `ChunkedPostRead4T`):
    /// Tests boundary `±1 B`, empty KV, empty rec, terminal short chunk, 1-bit flip corruption,
    /// short read, trailing extra byte, and zero process-wide worker permit leak.
    #[test]
    fn pipelined_disk_restore_910_boundaries_corruption_short_read_and_zero_permit_leak() {
        let base_dir =
            std::env::temp_dir().join(format!("leansonic_pipelined_910_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base_dir);
        let stride = 8192usize;
        static TEST_POOL_910: AtomicUsize = AtomicUsize::new(0);
        let mut ev = StreamingDiskEvictor::open(&base_dir, stride, 50).unwrap();
        ev.permit_pool = &TEST_POOL_910;
        ev.set_sha256_verify_threads(4);
        let cases: &[(usize, usize)] = &[
            (stride * 3 - 1, stride * 2 + 13),
            (stride * 3, stride * 2 + 13),
            (stride * 3 + 1, stride * 2 + 13),
            (0, stride * 5 + 7),
            (stride * 5 + 7, 0),
            (stride * 7 + 3, 1),
        ];
        for (idx, &(kv_len, rec_len)) in cases.iter().enumerate() {
            let sid = (idx + 1) as u64;
            let total = kv_len + rec_len;
            let raw: Vec<u8> = (0..total)
                .map(|i| ((i * 131 + idx * 17) & 0xff) as u8)
                .collect();
            ev.evict_stream_bytes(
                sid,
                total,
                |off, dst| {
                    dst.copy_from_slice(&raw[off..off + dst.len()]);
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();

            for mode in [
                DiskRestorePipelineMode::PostRead4T,
                DiskRestorePipelineMode::ChunkedPostRead4T,
                DiskRestorePipelineMode::PipelinedRead1Sha3,
            ] {
                ev.set_restore_pipeline_mode(mode);
                let (kv_out, rec_out) = ev
                    .restore_stream_bytes_into_pair(sid, kv_len, rec_len)
                    .unwrap()
                    .unwrap_or_else(|| panic!("valid file must restore under mode={mode:?}"));
                assert_eq!(kv_out, &raw[..kv_len]);
                assert_eq!(rec_out, &raw[kv_len..]);
                assert!(
                    ACTIVE_SHA256_VERIFY_WORKERS.load(Ordering::Acquire)
                        <= MAX_EXTRA_SHA256_VERIFY_WORKERS
                );
            }
        }

        // Fault injection on case 0: 1-bit flip, trailing extra byte, and short read (truncated).
        // Repeat 4x each (> MAX_EXTRA_SHA256_VERIFY_WORKERS = 3) so any leaked permit would exhaust
        // the process-wide pool!
        let p = ev.final_path(1);
        let orig = fs::read(&p).unwrap();
        let (kv_len, rec_len) = cases[0];
        ev.set_restore_pipeline_mode(DiskRestorePipelineMode::PipelinedRead1Sha3);

        let mut flipped = orig.clone();
        flipped[24 + stride + 5] ^= 0x01;
        fs::write(&p, &flipped).unwrap();
        for _ in 0..4 {
            assert!(ev
                .restore_stream_bytes_into_pair(1, kv_len, rec_len)
                .unwrap()
                .is_none());
        }

        let mut extra = orig.clone();
        extra.push(0xAA);
        fs::write(&p, &extra).unwrap();
        for _ in 0..4 {
            assert!(ev
                .restore_stream_bytes_into_pair(1, kv_len, rec_len)
                .unwrap()
                .is_none());
        }

        fs::write(&p, &orig[..24 + stride * 2 + 10]).unwrap();
        for _ in 0..4 {
            assert!(ev
                .restore_stream_bytes_into_pair(1, kv_len, rec_len)
                .unwrap()
                .is_none());
        }

        // Verify permits were never leaked using this test's isolated pool (zero cross-test contention, `#1220`).
        let guard =
            Sha256WorkerPermit::try_acquire_in(ev.permit_pool, MAX_EXTRA_SHA256_VERIFY_WORKERS);
        assert_eq!(
            guard.reserved, MAX_EXTRA_SHA256_VERIFY_WORKERS,
            "Sha256WorkerPermit leaked after repeated pipelined fault injections!"
        );
        drop(guard);

        let _ = fs::remove_dir_all(&base_dir);
    }

    /// Exhaustive CPU correctness test for Issue `#919` (`DiskEvictOverlapMode`):
    /// Tests boundary `±1 B`, short terminal chunk, exact byte-for-byte file identity across
    /// Arms A/B/C, `#910` cross-restore parity, restore-priority fallback when restore holds
    /// permits, `on_yield` cancel cleanup (zero `.tmp` residue), and zero permit leaks.
    #[test]
    fn evict_overlap_write_sha_919_parity_boundaries_restore_priority_and_faults() {
        let base_dir = std::env::temp_dir().join(format!(
            "leansonic_evict_overlap_919_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base_dir);
        let stride = 8192usize;
        static TEST_POOL_919: AtomicUsize = AtomicUsize::new(0);
        let mut ev = StreamingDiskEvictor::open(&base_dir, stride, 50).unwrap();
        ev.permit_pool = &TEST_POOL_919;
        ev.set_sha256_verify_threads(4);

        let lengths = [stride * 3 - 1, stride * 3, stride * 3 + 1, stride * 5 + 7];
        for (idx, &total) in lengths.iter().enumerate() {
            let raw: Vec<u8> = (0..total)
                .map(|i| ((i * 197 + idx * 29 + 5) & 0xff) as u8)
                .collect();
            let mut ref_bytes = Vec::new();
            let mut ref_sha = String::new();
            for (mi, mode) in [
                DiskEvictOverlapMode::SerialInline,
                DiskEvictOverlapMode::OverlapWriteSha,
                DiskEvictOverlapMode::SerialWorkerSha,
            ]
            .iter()
            .enumerate()
            {
                let sid = (idx * 10 + mi + 1) as u64;
                ev.set_evict_overlap_mode(*mode);
                let rcpt = ev
                    .evict_stream_bytes(
                        sid,
                        total,
                        |off, dst| {
                            dst.copy_from_slice(&raw[off..off + dst.len()]);
                            Ok(())
                        },
                        |_| Ok(()),
                    )
                    .unwrap();
                let file_bytes = fs::read(ev.final_path(sid)).unwrap();
                if mi == 0 {
                    ref_bytes = file_bytes.clone();
                    ref_sha = rcpt.payload_sha256.clone();
                } else {
                    assert_eq!(rcpt.payload_sha256, ref_sha, "footer mismatch for {mode:?}");
                    // Bytes after 16-byte magic+sid header must be 100% identical
                    assert_eq!(&file_bytes[16..], &ref_bytes[16..]);
                }
                // Cross-verify with `#910` PipelinedRead1Sha3 restore!
                ev.set_restore_pipeline_mode(DiskRestorePipelineMode::PipelinedRead1Sha3);
                let kv_len = total / 2;
                let rec_len = total - kv_len;
                let (kv_out, rec_out) = ev
                    .restore_stream_bytes_into_pair(sid, kv_len, rec_len)
                    .unwrap()
                    .expect("cross-restore with #910 must succeed");
                assert_eq!(kv_out, &raw[..kv_len]);
                assert_eq!(rec_out, &raw[kv_len..]);
            }
        }

        // Restore-priority fallback: holding a restore permit forces eviction to run SerialInline cleanly.
        {
            let _restore_guard = Sha256WorkerPermit::try_acquire_in(ev.permit_pool, 1);
            ev.set_evict_overlap_mode(DiskEvictOverlapMode::OverlapWriteSha);
            let total = stride * 4 + 3;
            let raw: Vec<u8> = (0..total).map(|i| (i & 0xff) as u8).collect();
            let rcpt = ev
                .evict_stream_bytes(
                    900,
                    total,
                    |off, dst| {
                        dst.copy_from_slice(&raw[off..off + dst.len()]);
                        Ok(())
                    },
                    |_| Ok(()),
                )
                .unwrap();
            assert_eq!(rcpt.total_bytes, total);
        }

        // Mid-eviction cancel via `on_yield`: must remove `.tmp`, mark Aborted, and not leak permit.
        ev.set_evict_overlap_mode(DiskEvictOverlapMode::OverlapWriteSha);
        let total = stride * 4;
        let err = ev
            .evict_stream_bytes(
                901,
                total,
                |_off, dst| {
                    dst.fill(0x5A);
                    Ok(())
                },
                |p| {
                    if p.chunks_written >= 2 {
                        Err("injected cancel".to_string())
                    } else {
                        Ok(())
                    }
                },
            )
            .unwrap_err();
        assert!(err.contains("injected cancel"));
        assert!(
            !ev.tmp_path(901).exists(),
            "aborted .tmp must be cleaned up"
        );
        assert!(
            !ev.final_path(901).exists(),
            "aborted evict must not publish final file"
        );
        assert_eq!(ev.state(901), StreamingEvictState::Aborted);

        let _ = fs::remove_dir_all(&base_dir);
    }

    #[test]
    fn streaming_evictor_tmpfs_guard_regression_846() {
        // 6. On Linux, StreamingDiskParkStore::open_checked(..., false) must reject /dev/shm tmpfs
        #[cfg(target_os = "linux")]
        {
            let shm_probe = Path::new("/dev/shm").join(format!(
                "leansonic_stream_park_tmpfs_846_{}",
                std::process::id()
            ));
            if probe_linux_statfs_type(Path::new("/dev/shm")) == Some(TMPFS_MAGIC) {
                let err = StreamingDiskParkStore::open_checked(
                    &shm_probe,
                    1024 * 1024 * 1024,
                    MAX_EVICT_STAGING_BYTES,
                    100,
                    false,
                )
                .err()
                .expect("StreamingDiskParkStore must fail-closed on tmpfs");
                assert!(err.contains("tmpfs"));
                assert!(!shm_probe.exists());
            }
        }
    }

    #[test]
    fn streaming_disk_park_drop_superseded_preserves_unrelated_and_open_reads_966() {
        let base_dir = std::env::temp_dir().join(format!(
            "leansonic_stream_park_superseded_966_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base_dir);
        let snap_bytes = 4096usize;
        // Disk budget fits strictly 2 snapshots (8192 B).
        let mut store =
            StreamingDiskParkStore::open_checked(&base_dir, 2 * snap_bytes, 4096, 100, true)
                .expect("open StreamingDiskParkStore");

        let sys: Vec<u32> = (1..=20).collect();
        let mut turn1_a = sys.clone();
        turn1_a.extend(100..170);
        turn1_a.extend(900..910);
        let key1_a = crate::sticky_slot::PromptParkKey::from_tokens("q4", "int8", &turn1_a);
        store
            .stream_park_byte_stream(
                key1_a,
                turn1_a.clone(),
                snap_bytes,
                0,
                |_off, dst| {
                    dst.fill(0x11);
                    Ok(())
                },
                |_| Ok(()),
            )
            .expect("park turn1_a");

        let mut sess_b = sys.clone();
        sess_b.extend(2000..2080);
        let key_b = crate::sticky_slot::PromptParkKey::from_tokens("q4", "int8", &sess_b);
        store
            .stream_park_byte_stream(
                key_b,
                sess_b.clone(),
                snap_bytes,
                0,
                |_off, dst| {
                    dst.fill(0x22);
                    Ok(())
                },
                |_| Ok(()),
            )
            .expect("park sess_b");

        let mut turn2_a = sys.clone();
        turn2_a.extend(100..170);
        turn2_a.extend(950..980);
        let key2_a = crate::sticky_slot::PromptParkKey::from_tokens("q4", "int8", &turn2_a);

        // Guard: while an open read retains budget, drop_superseded MUST refuse deletion.
        store.budget.open_read_retained_bytes = 128;
        assert_eq!(store.drop_superseded(&key2_a, &turn2_a, &[90]), 0);
        assert_eq!(store.len(), 2);
        store.budget.open_read_retained_bytes = 0;

        // Now park Turn 2 with checkpoint at 90: Turn 1 is reclaimed, Session B stays intact (0 LRU evictions).
        store
            .stream_park_byte_stream_with_checkpoints(
                key2_a,
                turn2_a.clone(),
                snap_bytes,
                0,
                &[90],
                |_off, dst| {
                    dst.fill(0x33);
                    Ok(())
                },
                |_| Ok(()),
            )
            .expect("park turn2_a reclaiming turn1_a");

        assert_eq!(store.superseded_drops, 1);
        assert_eq!(store.evictions, 0);
        assert_eq!(store.len(), 2);
        assert_eq!(store.budget.total_disk_bytes, 2 * snap_bytes);
        let mut query_b = sess_b.clone();
        query_b.push(9999);
        assert_eq!(
            store.peek_longest_prefix_len("q4", "int8", &query_b, "", 1),
            sess_b.len()
        );

        let _ = fs::remove_dir_all(&base_dir);
    }

    #[test]
    fn red_green_1041_reused_segments_survive_replace_and_eviction() {
        use crate::generated_low_ir::nvme_segment_can_delete_1041;

        // 1. Differential parity against Lean's exact `(oldRefs, newRefs, releaseCount)` refcount model
        for old_refs in 0u64..=6 {
            for new_refs in 0u64..=4 {
                for rel in 0u64..=6 {
                    let lean_rem = old_refs.saturating_sub(rel) + new_refs;
                    assert_eq!(
                        nvme_segment_can_delete_1041(old_refs, new_refs, rel),
                        lean_rem == 0,
                        "Lean model mismatch for old={old_refs}, new={new_refs}, rel={rel}"
                    );
                }
            }
        }
        assert!(!nvme_segment_can_delete_1041(u64::MAX, 1, u64::MAX));
        assert!(nvme_segment_can_delete_1041(u64::MAX, 0, u64::MAX));

        // 2. Mutation-killing check: releasing old refs BEFORE securing new_refs (`new_refs = 0`)
        //    erroneously marks a reused segment (`old=1, new=1, rel=1`) as deletable!
        assert!(
            nvme_segment_can_delete_1041(1, 0, 1),
            "unpinned release-before-acquire mutation would delete reused segment"
        );
        assert!(
            !nvme_segment_can_delete_1041(1, 1, 1),
            "Lean SSOT guard must preserve reused segment when new_refs > 0"
        );

        // 3. Exact 3 reproduction cases from Issue #1041:
        let scope = PrefixCacheScope::new("m", "q", 1);
        let seg_a = vec![1u8; 4096];
        let seg_b = vec![2u8; 4096];
        let seg_c = vec![3u8; 4096];
        let mut ab = Vec::with_capacity(8192);
        ab.extend_from_slice(&seg_a);
        ab.extend_from_slice(&seg_b);
        let mut ac = Vec::with_capacity(8192);
        ac.extend_from_slice(&seg_a);
        ac.extend_from_slice(&seg_c);

        struct Case1041<'a> {
            tag: &'a str,
            budget: usize,
            tok2: &'a [u32],
            kv2: &'a [u8],
            want_reused: usize,
            want_disk_after: usize,
        }
        let cases = [
            Case1041 {
                tag: "same_key_replace_8k",
                budget: 8192,
                tok2: &[1],
                kv2: &ab,
                want_reused: 8192,
                want_disk_after: 8192,
            },
            Case1041 {
                tag: "evict_reused_seg_8k",
                budget: 8192,
                tok2: &[2],
                kv2: &ac,
                want_reused: 4096,
                want_disk_after: 8192,
            },
            Case1041 {
                tag: "no_evict_reused_seg_12k",
                budget: 12288,
                tok2: &[2],
                kv2: &ac,
                want_reused: 4096,
                want_disk_after: 12288,
            },
        ];

        for Case1041 {
            tag,
            budget,
            tok2,
            kv2,
            want_reused,
            want_disk_after,
        } in cases
        {
            let dir = std::env::temp_dir().join(format!(
                "leansonic_nvme_prefix_1041_{tag}_{}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&dir);
            {
                let mut cache = NvmePrefixCache::open_with_segment_size(&dir, budget, 1, 4096)
                    .expect("open cache");
                let r1 = cache
                    .store_prefix(&scope, &[1], &ab, &[])
                    .expect("store 1")
                    .expect("receipt 1");
                assert_eq!(r1.bytes_written_new, 8192);
                let got1 = cache
                    .restore_longest_prefix(&scope, &[1])
                    .expect("restore 1")
                    .expect("must restore 1");
                assert_eq!(got1.kv_bytes, ab);

                let r2 = cache
                    .store_prefix(&scope, tok2, kv2, &[])
                    .expect("store 2")
                    .expect("receipt 2");
                assert_eq!(r2.bytes_deduplicated, want_reused, "{tag}: reused bytes");
                assert_eq!(
                    cache.total_disk_bytes(),
                    want_disk_after,
                    "{tag}: total_disk_bytes after store 2"
                );

                let got2 = cache
                    .restore_longest_prefix(&scope, tok2)
                    .expect("restore 2 immediate")
                    .unwrap_or_else(|| {
                        panic!("{tag}: immediate restore_longest_prefix returned None (reused segment deleted!)")
                    });
                assert_eq!(got2.kv_bytes, kv2, "{tag}: immediate restore bytes");
                assert!(got2.recurrent_bytes.is_empty());
            }

            // Reopen from disk and verify exact durability
            {
                let mut reopened = NvmePrefixCache::open_with_segment_size(&dir, budget, 1, 4096)
                    .expect("reopen cache");
                assert_eq!(
                    reopened.total_disk_bytes(),
                    want_disk_after,
                    "{tag}: reopened total_disk_bytes"
                );
                let got_reopen = reopened
                    .restore_longest_prefix(&scope, tok2)
                    .expect("restore 2 reopen")
                    .unwrap_or_else(|| {
                        panic!("{tag}: reopened restore_longest_prefix returned None!")
                    });
                assert_eq!(got_reopen.kv_bytes, kv2, "{tag}: reopened restore bytes");
                assert!(got_reopen.recurrent_bytes.is_empty());
            }
            let _ = fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn red_green_1051_manifest_write_and_rename_abort_rollback_preserves_budget_and_shared_segs() {
        use crate::generated_low_ir::{
            nvme_segment_can_delete_on_store_outcome_1051, nvme_segment_post_store_refs_1051,
        };

        // 1. Lean 4 LowRustIR oracle parity & mutation boundary checks (#1051):
        for committed_refs in 0u64..=4 {
            for pending_new in 0u64..=4 {
                for committed in [false, true] {
                    let want_post = if committed {
                        committed_refs.saturating_add(pending_new)
                    } else {
                        committed_refs
                    };
                    let want_del = want_post == 0;
                    assert_eq!(
                        nvme_segment_post_store_refs_1051(committed_refs, pending_new, committed),
                        want_post
                    );
                    assert_eq!(
                        nvme_segment_can_delete_on_store_outcome_1051(
                            committed_refs,
                            pending_new,
                            committed
                        ),
                        want_del
                    );
                }
            }
        }
        // Mutant witness: unshared abort (0, 1, false) MUST delete; shared abort (1, 1, false) MUST keep!
        assert!(nvme_segment_can_delete_on_store_outcome_1051(0, 1, false));
        assert!(!nvme_segment_can_delete_on_store_outcome_1051(1, 1, false));
        assert!(!nvme_segment_can_delete_on_store_outcome_1051(0, 1, true));

        let scope = PrefixCacheScope::new("m", "q", 1);
        let key1 = compute_block_hash_chain(&scope, &[1], 1)[0].clone();

        // 2. Exact #1051 reproduction Cases A (`.manifest.tmp` write fail) & B (`.manifest` rename fail):
        for (tag, blocker_name) in [
            ("write_tmp_fail", format!("{key1}.manifest.tmp")),
            ("rename_final_fail", format!("{key1}.manifest")),
        ] {
            let dir = std::env::temp_dir().join(format!(
                "leansonic_nvme_prefix_1051_{tag}_{}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&dir);
            let mut cache =
                NvmePrefixCache::open_with_segment_size(&dir, 4096, 1, 4096).expect("open cache");
            let blocker = dir.join("manifests").join(&blocker_name);
            fs::create_dir_all(&blocker).expect("create blocker dir");

            let err = cache
                .store_prefix(&scope, &[1], &[1u8; 4096], &[])
                .unwrap_err();
            assert!(
                err.contains("write manifest") || err.contains("rename manifest"),
                "{tag}: unexpected err {err}"
            );
            assert_eq!(
                cache.manifests.len(),
                0,
                "{tag}: failed store must leave 0 manifests"
            );
            assert_eq!(
                cache.live_segments.len(),
                0,
                "{tag}: unshared aborted segment must be unlinked"
            );
            assert_eq!(
                cache.total_disk_bytes(),
                0,
                "{tag}: disk usage must return to 0 after aborted manifest store"
            );
            assert!(
                !dir.join("manifests")
                    .join(format!("{key1}.manifest.tmp"))
                    .is_file(),
                "{tag}: stale .manifest.tmp file must not remain"
            );

            // Remove injected fault and verify subsequent stores [2] and [3] succeed and restore exact bytes!
            fs::remove_dir(&blocker).expect("remove blocker dir");
            for (tok, val) in [(2u32, 2u8), (3u32, 3u8)] {
                let data = vec![val; 4096];
                let receipt = cache
                    .store_prefix(&scope, &[tok], &data, &[])
                    .unwrap_or_else(|e| panic!("{tag}: store tok={tok} failed: {e}"))
                    .unwrap_or_else(|| {
                        panic!("{tag}: store tok={tok} returned Ok(None) (leaked budget!)")
                    });
                assert_eq!(receipt.bytes_written_new, 4096);
                let restored = cache
                    .restore_longest_prefix(&scope, &[tok])
                    .expect("restore ok")
                    .expect("must restore after recovery");
                assert_eq!(restored.kv_bytes, data);
            }
            let _ = fs::remove_dir_all(&dir);
        }

        // 3. Shared-segment preservation on abort: manifest 1 commits `seg_a`; manifest 2 shares
        //    `seg_a` + adds `seg_b` and aborts at rename -> `seg_b` reclaimed, `seg_a` strictly intact!
        let dir = std::env::temp_dir().join(format!(
            "leansonic_nvme_prefix_1051_shared_abort_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let mut cache =
            NvmePrefixCache::open_with_segment_size(&dir, 8192, 1, 4096).expect("open shared");
        let seg_a = vec![10u8; 4096];
        let seg_b = vec![20u8; 4096];
        let mut ab = Vec::with_capacity(8192);
        ab.extend_from_slice(&seg_a);
        ab.extend_from_slice(&seg_b);

        cache
            .store_prefix(&scope, &[1], &seg_a, &[])
            .expect("commit 1")
            .expect("receipt 1");
        assert_eq!(cache.total_disk_bytes(), 4096);

        let key2 = compute_block_hash_chain(&scope, &[2], 1)[0].clone();
        let blocker2 = dir.join("manifests").join(format!("{key2}.manifest"));
        fs::create_dir_all(&blocker2).expect("create rename blocker for key2");

        assert!(cache.store_prefix(&scope, &[2], &ab, &[]).is_err());
        assert_eq!(cache.manifests.len(), 1);
        assert_eq!(cache.live_segments.len(), 1);
        assert_eq!(cache.total_disk_bytes(), 4096);

        // Existing committed manifest 1 sharing `seg_a` must still restore bit-exact!
        let got1 = cache
            .restore_longest_prefix(&scope, &[1])
            .expect("restore 1")
            .expect("shared seg_a must never be deleted on aborted store 2");
        assert_eq!(got1.kv_bytes, seg_a);

        // Removing blocker lets key2 commit cleanly using deduplicated `seg_a` + fresh `seg_b`.
        fs::remove_dir(&blocker2).expect("remove blocker2");
        let r2 = cache
            .store_prefix(&scope, &[2], &ab, &[])
            .expect("retry key2")
            .expect("receipt key2");
        assert_eq!(r2.bytes_deduplicated, 4096);
        assert_eq!(r2.bytes_written_new, 4096);
        assert_eq!(cache.total_disk_bytes(), 8192);
        let got2 = cache
            .restore_longest_prefix(&scope, &[2])
            .expect("restore 2")
            .expect("must restore key2");
        assert_eq!(got2.kv_bytes, ab);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn red_green_1059_pre_read_filter_avoids_io_preserves_entry_and_matches_post_filter() {
        use crate::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir;
        use crate::sticky_slot::{PromptParkKey, TokenByteDecoder};

        struct ToyRespellDecoder;
        impl TokenByteDecoder for ToyRespellDecoder {
            fn token_bytes(&self, tok: u32) -> &[u8] {
                match tok {
                    1 => b"a",
                    2 => b"b",
                    3 => b"ab",
                    4 => b"c",
                    _ => b"x",
                }
            }
            fn is_special_token(&self, _id: u32) -> bool {
                false
            }
        }

        let dir = std::env::temp_dir().join(format!(
            "leansonic_nvme_pre_read_1059_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);

        let mut store =
            StreamingDiskParkStore::open_checked(&dir, 64 * 1024 * 1024, 1024 * 1024, 100, true)
                .expect("open streaming disk park store");

        let mk_key = |toks: &[u32]| PromptParkKey::from_tokens_with_loop("q4", "fp16", toks, "", 1);
        let payload_kv = vec![0x5Au8; 16_384];
        let payload_rec = vec![0xA5u8; 4_096];
        let payload_total = payload_kv.len() + payload_rec.len();

        let park_entry = |st: &mut StreamingDiskParkStore, toks: Vec<u32>| {
            let mut full = Vec::with_capacity(payload_total);
            full.extend_from_slice(&payload_kv);
            full.extend_from_slice(&payload_rec);
            let k = mk_key(&toks);
            st.stream_park_byte_stream(
                k,
                toks,
                payload_kv.len(),
                payload_rec.len(),
                |off, dst| {
                    dst.copy_from_slice(&full[off..off + dst.len()]);
                    Ok(())
                },
                |_| Ok(()),
            )
            .expect("park entry")
        };

        // 1. Shorter valid 64-aligned entry (32,768) + longer unaligned entry (65,537) sharing prefix
        //    (32,768 < 75% of 65,537 so #966 keeps both), plus a separate valid 65,536 entry.
        let mut p_32768: Vec<u32> = vec![10u32; 32_768];
        p_32768[0] = 1;
        let mut p_65537 = p_32768.clone();
        p_65537.extend(std::iter::repeat_n(11u32, 32_769));
        let mut p_65536: Vec<u32> = vec![20u32; 65_536];
        p_65536[0] = 2;
        park_entry(&mut store, p_65537.clone());
        park_entry(&mut store, p_32768.clone());
        park_entry(&mut store, p_65536.clone());
        assert_eq!(store.len(), 3);

        // Prompt extending 65,537 by +128 tokens: best candidate is 65,537 (unaligned -> rejected by #1032).
        let mut q_unaligned = p_65537.clone();
        q_unaligned.extend(std::iter::repeat_n(4u32, 128));
        let hit_unaligned = store
            .restore_longest_prefix_respelled_matching_with_post_filter(
                "q4",
                "fp16",
                &q_unaligned,
                "",
                1,
                None,
                |_| true,
                |reuse_len, eff_len| {
                    can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                        eff_len as u64,
                        reuse_len as u64,
                        4096,
                        true,
                        false,
                    )
                },
            )
            .expect("pre-read reject must return Ok(None)");
        assert!(
            hit_unaligned.is_none(),
            "#1059: unaligned 65,537 must be rejected without falling back to shorter 32,768"
        );
        assert_eq!(store.pre_read_rejects, 1);
        assert_eq!(store.pre_read_avoided_bytes, payload_total as u64);
        assert_eq!(store.restores, 0);
        assert_eq!(store.budget_state().open_read_retained_bytes, 0);
        assert_eq!(store.last_restore_timings().total_ms, 0.0);
        assert_eq!(store.len(), 3, "rejected entry must NOT be deleted");

        // 2. INT8 resting GDN mode rejects valid 65,536 entry with 0 I/O and preserves entry for later ExactFp32!
        let mut q_aligned = p_65536.clone();
        q_aligned.extend(std::iter::repeat_n(99u32, 128));
        let hit_int8 = store
            .restore_longest_prefix_respelled_matching_with_post_filter(
                "q4",
                "fp16",
                &q_aligned,
                "",
                1,
                None,
                |_| true,
                |reuse_len, eff_len| {
                    can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                        eff_len as u64,
                        reuse_len as u64,
                        4096,
                        false,
                        false,
                    )
                },
            )
            .expect("int8 reject");
        assert!(hit_int8.is_none());
        assert_eq!(store.pre_read_rejects, 2);
        assert_eq!(store.pre_read_avoided_bytes, (2 * payload_total) as u64);
        assert_eq!(store.restores, 0);
        assert_eq!(store.last_restore_timings().total_ms, 0.0);

        // Retrying the SAME 65,536 entry with ExactFp32 MUST still succeed bit-exact!
        let hit_fp32 = store
            .restore_longest_prefix_respelled_matching_with_post_filter(
                "q4",
                "fp16",
                &q_aligned,
                "",
                1,
                None,
                |_| true,
                |reuse_len, eff_len| {
                    can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                        eff_len as u64,
                        reuse_len as u64,
                        4096,
                        true,
                        false,
                    )
                },
            )
            .expect("exact fp32 restore")
            .expect("preserved 65,536 entry must restore when eligible");
        assert_eq!(hit_fp32.0, 65_536);
        assert_eq!(hit_fp32.1.kv_bytes, payload_kv);
        assert_eq!(hit_fp32.1.recurrent_bytes, payload_rec);
        assert_eq!(store.restores, 1);

        // 3. BPE respelling boundary (K = 65,600, raw prompt.len() = 65,632, respelled eff_len = 65,631 -> tail 31 < 32):
        //    Held ends with single token `3` ("ab"); incoming prompt splits it into `1, 2` ("a", "b")
        //    followed by 31 tail tokens (`4`), so raw prompt.len() = 65,632 (+1 token) while eff_len = 65,631!
        let mut p_respell = vec![10u32; 65_599];
        p_respell.push(3); // "ab" at index 65,599 -> len = 65,600
        park_entry(&mut store, p_respell);
        let mut q_respell = vec![10u32; 65_599];
        q_respell.push(1); // "a"
        q_respell.push(2); // "b"
        q_respell.extend(std::iter::repeat_n(4u32, 31));
        assert_eq!(q_respell.len(), 65_632);
        let dec = ToyRespellDecoder;
        let hit_respell = store
            .restore_longest_prefix_respelled_matching_with_post_filter(
                "q4",
                "fp16",
                &q_respell,
                "",
                1,
                Some(&dec),
                |_| true,
                |reuse_len, eff_len| {
                    assert_eq!(reuse_len, 65_600);
                    assert_eq!(
                        eff_len, 65_631,
                        "must pass post-respell eff_len, not raw len"
                    );
                    can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                        eff_len as u64,
                        reuse_len as u64,
                        4096,
                        true,
                        false,
                    )
                },
            )
            .expect("respell boundary reject");
        assert!(hit_respell.is_none());
        assert_eq!(store.pre_read_rejects, 3);
        assert_eq!(store.restores, 1);

        // 4. Accepted candidate with corrupted on-disk payload MUST still fail closed via SHA-256 and purge!
        let mut q_respell_ok = vec![10u32; 65_599];
        q_respell_ok.push(1);
        q_respell_ok.push(2);
        q_respell_ok.extend(std::iter::repeat_n(4u32, 32)); // eff_len = 65,632 (tail 32 -> eligible)
        let bad_sid = store.entries.last().unwrap().session_id;
        let bad_path = dir.join(format!("sess_{bad_sid:016x}.evict.bin"));
        let mut bytes = fs::read(&bad_path).expect("read evict bin");
        let last = bytes.len() - 1;
        bytes[last] ^= 0xFF;
        fs::write(&bad_path, &bytes).expect("corrupt evict bin");
        let hit_corrupt = store
            .restore_longest_prefix_respelled_matching_with_post_filter(
                "q4",
                "fp16",
                &q_respell_ok,
                "",
                1,
                Some(&dec),
                |_| true,
                |reuse_len, eff_len| {
                    can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                        eff_len as u64,
                        reuse_len as u64,
                        4096,
                        true,
                        false,
                    )
                },
            )
            .expect("corrupt accepted entry must fail closed to Ok(None)");
        assert!(hit_corrupt.is_none());
        assert_eq!(store.restores, 1);
        assert_eq!(store.len(), 3, "corrupted accepted entry must be purged");

        let _ = fs::remove_dir_all(&dir);
    }

    /// Issue `#1097`: Exhaustive 49,664-case `max(x, y) <= D < x + y` oracle check + exact
    /// boundary (`D == x + y`, `D == x + y - 1`, `y > D`, decode-mixed, insufficient host RAM),
    /// corruption fail-closed purge, and unlink-failure rollback (0 reservation leak, stops Y).
    #[test]
    fn red_green_1097_disk_pop_before_park_49664_matrix_and_fault_injection() {
        use crate::generated_low_ir::should_disk_pop_before_park_1097_ir;
        use crate::sticky_slot::PromptParkKey;

        // 1. Exhaustive 49,664-case grid (`x, y in 1..=32`, `D in x..=64`): exact 11,440 triggers
        //    matching `max(x, y) <= D && D < x + y`!
        let mut total = 0usize;
        let mut triggered = 0usize;
        for x in 1u64..=32 {
            for y in 1u64..=32 {
                for d in x..=64 {
                    total += 1;
                    let got =
                        should_disk_pop_before_park_1097_ir(x, y, d, 1, 0, 0, false, true, true);
                    let want = x.max(y) <= d && d < x + y;
                    assert_eq!(got, want, "mismatch at x={x} y={y} d={d}");
                    if got {
                        triggered += 1;
                    }
                }
            }
        }
        assert_eq!(total, 49_664);
        assert_eq!(triggered, 11_440);

        // 2. End-to-end file-level tight swap, exact fit, 1-byte short, corrupt X, unlink refusal.
        let dir =
            std::env::temp_dir().join(format!("leansonic_tight_swap_1097_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let x_kv: Vec<u8> = (0..1024 * 1024).map(|i| ((i * 31) & 0xFF) as u8).collect();
        let x_rec: Vec<u8> = (0..384 * 1024).map(|i| ((i * 17) & 0xFF) as u8).collect();
        let x_tot = x_kv.len() + x_rec.len(); // 1,441,792 B
        let y_tot = x_tot;
        let x_toks: Vec<u32> = (1..=65_536u32).collect();
        let mut x_q = x_toks.clone();
        x_q.extend(0..128u32);
        let y_toks: Vec<u32> = (100_001..=165_536u32).collect();

        let seed_x = |budget: usize, pure: bool| -> StreamingDiskParkStore {
            let _ = fs::remove_dir_all(&dir);
            let mut st = StreamingDiskParkStore::open_checked(&dir, budget, 256 * 1024, 100, true)
                .expect("open store");
            let key_x = PromptParkKey::from_tokens_with_loop("q4", "fp16", &x_toks, "", 1);
            let mut full = Vec::with_capacity(x_tot);
            full.extend_from_slice(&x_kv);
            full.extend_from_slice(&x_rec);
            st.stream_park_byte_stream_with_checkpoints_and_purity(
                key_x,
                x_toks.clone(),
                x_kv.len(),
                x_rec.len(),
                &[],
                pure,
                |off, dst| {
                    dst.copy_from_slice(&full[off..off + dst.len()]);
                    Ok(())
                },
                |_| Ok(()),
            )
            .expect("park X");
            st
        };

        // 2a. Exact fit `D == x + y` -> NotEligible (legacy keeps X without evicting).
        let mut st_fit = seed_x(x_tot + y_tot, true);
        let out_fit = st_fit
            .try_take_for_tight_swap_1097(
                "q4",
                "fp16",
                &x_q,
                "",
                1,
                None,
                y_tot,
                Some(1usize << 32),
                |_, _| true,
            )
            .expect("fit");
        assert!(matches!(out_fit, DiskTightSwapOutcome1097::NotEligible));
        assert_eq!(st_fit.budget_state().total_disk_bytes, x_tot);
        assert_eq!(st_fit.budget_state().open_read_retained_bytes, 0);

        // 2b. Decode-mixed X (`pure = false`) -> NotEligible (must not reuse decode-tainted X).
        let mut st_impure = seed_x(x_tot + y_tot - 1, false);
        let out_impure = st_impure
            .try_take_for_tight_swap_1097(
                "q4",
                "fp16",
                &x_q,
                "",
                1,
                None,
                y_tot,
                Some(1usize << 32),
                |_, _| true,
            )
            .expect("impure");
        assert!(matches!(out_impure, DiskTightSwapOutcome1097::NotEligible));

        // 2b'. Insufficient host RAM headroom -> NotEligible (fail-closed, X untouched).
        let mut st_low_ram = seed_x(x_tot + y_tot - 1, true);
        let out_low_ram = st_low_ram
            .try_take_for_tight_swap_1097(
                "q4",
                "fp16",
                &x_q,
                "",
                1,
                None,
                y_tot,
                Some(x_tot),
                |_, _| true,
            )
            .expect("low ram");
        assert!(matches!(out_low_ram, DiskTightSwapOutcome1097::NotEligible));
        assert_eq!(st_low_ram.budget_state().total_disk_bytes, x_tot);

        // 2c. 1-byte short `D == x + y - 1` -> Ready, X bit-exact, budget freed to 0, then Y parks!
        let mut st_tight = seed_x(x_tot + y_tot - 1, true);
        let out_tight = st_tight
            .try_take_for_tight_swap_1097(
                "q4",
                "fp16",
                &x_q,
                "",
                1,
                None,
                y_tot,
                Some(1usize << 32),
                |_, _| true,
            )
            .expect("tight");
        let DiskTightSwapOutcome1097::Ready {
            expected_len,
            snapshot,
            ..
        } = out_tight
        else {
            panic!("expected Ready on 1B-short tight swap");
        };
        assert_eq!(expected_len, 65_536);
        assert_eq!(snapshot.kv_bytes, x_kv);
        assert_eq!(snapshot.recurrent_bytes, x_rec);
        assert_eq!(st_tight.budget_state().total_disk_bytes, 0);
        assert_eq!(st_tight.budget_state().open_read_retained_bytes, 0);
        assert_eq!(st_tight.budget_state().queued_write_bytes, 0);
        // Now Y parks cleanly without evicting anything!
        let key_y = PromptParkKey::from_tokens_with_loop("q4", "fp16", &y_toks, "", 1);
        let y_buf = vec![0x5Au8; y_tot];
        st_tight
            .stream_park_byte_stream_with_checkpoints_and_purity(
                key_y,
                y_toks.clone(),
                x_kv.len(),
                x_rec.len(),
                &[],
                true,
                |off, dst| {
                    dst.copy_from_slice(&y_buf[off..off + dst.len()]);
                    Ok(())
                },
                |_| Ok(()),
            )
            .expect("park Y after pop X");
        assert_eq!(st_tight.evictions, 0);
        assert_eq!(st_tight.budget_state().total_disk_bytes, y_tot);
        assert_eq!(st_tight.len(), 1);

        // 2d. Corrupted X -> CorruptPurged, NEVER restores corrupted data, 0 leaked reservations.
        let mut st_corrupt = seed_x(x_tot + y_tot - 1, true);
        let p_bad = st_corrupt.first_entry_file_path().unwrap();
        let mut raw = fs::read(&p_bad).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 0xFF;
        fs::write(&p_bad, &raw).unwrap();
        let out_corrupt = st_corrupt
            .try_take_for_tight_swap_1097(
                "q4",
                "fp16",
                &x_q,
                "",
                1,
                None,
                y_tot,
                Some(1usize << 32),
                |_, _| true,
            )
            .expect("corrupt handled fail-closed");
        assert!(matches!(
            out_corrupt,
            DiskTightSwapOutcome1097::CorruptPurged
        ));
        assert_eq!(st_corrupt.budget_state().open_read_retained_bytes, 0);
        assert_eq!(st_corrupt.budget_state().total_disk_bytes, 0);
        assert!(st_corrupt.is_empty());

        // 2e. Unlink failure -> returns Err, open_read == 0, total_disk == x_tot, X preserved,
        //     and `can_admit_new_write(y_tot) == false` stops Y write!
        let mut st_unlink_err = seed_x(x_tot + y_tot - 1, true);
        st_unlink_err.inject_next_unlink_error_1097 = true;
        let res_err = st_unlink_err.try_take_for_tight_swap_1097(
            "q4",
            "fp16",
            &x_q,
            "",
            1,
            None,
            y_tot,
            Some(1usize << 32),
            |_, _| true,
        );
        assert!(res_err.is_err(), "unlink failure must propagate Err");
        assert_eq!(st_unlink_err.budget_state().open_read_retained_bytes, 0);
        assert_eq!(st_unlink_err.budget_state().queued_write_bytes, 0);
        assert_eq!(st_unlink_err.budget_state().total_disk_bytes, x_tot);
        assert!(!st_unlink_err.budget_state().can_admit_new_write(y_tot));
        assert_eq!(st_unlink_err.len(), 1);
        assert_eq!(st_unlink_err.tight_swap_unlink_errors_1097, 1);

        // 3. Issue #1106 Gate 3: Corrupt X + unlink failure (FinalRemains & TmpOnlyRemains) ->
        //    non-restorable tombstone retry + Lean == Rust parity + 3 planted-fault mutation kills!
        // 3a. Repro 1 (FinalRemains via injected unlink error): corrupt X -> unlink fails ->
        //     entries=0, open_read=0, total_disk=x_tot (NO undercount!), pending=1;
        //     manual delete of X -> 2 consecutive same-size stores SUCCEED!
        let mut st_1106_final = seed_x(x_tot + y_tot - 1, true);
        let p_final_bad = st_1106_final.first_entry_file_path().unwrap();
        let mut raw_f = fs::read(&p_final_bad).unwrap();
        let last_f = raw_f.len() - 1;
        raw_f[last_f] ^= 0xFF;
        fs::write(&p_final_bad, &raw_f).unwrap();
        st_1106_final.inject_next_unlink_error_1097 = true;
        let err_1106_f = st_1106_final.try_take_for_tight_swap_1097(
            "q4",
            "fp16",
            &x_q,
            "",
            1,
            None,
            y_tot,
            Some(1usize << 32),
            |_, _| true,
        );
        assert!(err_1106_f.is_err());
        assert_eq!(
            st_1106_final.len(),
            0,
            "corrupt entry must NEVER be restorable"
        );
        assert_eq!(st_1106_final.budget_state().open_read_retained_bytes, 0);
        assert_eq!(
            st_1106_final.budget_state().total_disk_bytes,
            x_tot,
            "FinalRemains must NOT undercount while main file still exists"
        );
        assert_eq!(st_1106_final.pending_unlink_count_1106(), 1);
        assert!(!st_1106_final.budget_state().can_admit_new_write(y_tot));
        // Now delete the main file manually and store 2 consecutive same-size snapshots -> BOTH SUCCEED!
        fs::remove_file(&p_final_bad).unwrap();
        for k_idx in 0..2u32 {
            let k_toks: Vec<u32> = (0..65_536u32)
                .map(|i| 400_000 + k_idx * 100_000 + i)
                .collect();
            let k_key = PromptParkKey::from_tokens_with_loop("q4", "fp16", &k_toks, "", 1);
            let buf = vec![(0x30 + k_idx) as u8; y_tot];
            st_1106_final
                .stream_park_byte_stream_with_checkpoints_and_purity(
                    k_key,
                    k_toks,
                    x_kv.len(),
                    x_rec.len(),
                    &[],
                    true,
                    |off, dst| {
                        dst.copy_from_slice(&buf[off..off + dst.len()]);
                        Ok(())
                    },
                    |_| Ok(()),
                )
                .expect("post-unlink store must succeed after #1106 tombstone reclaim");
            assert_eq!(st_1106_final.pending_unlink_count_1106(), 0);
            assert_eq!(st_1106_final.budget_state().total_disk_bytes, y_tot);
        }

        // 3b. Repro 2 (ZERO fault injection — real empty dir at tmp_path -> TmpOnlyRemains -> Completed):
        let mut st_1106_tmp = seed_x(x_tot + y_tot - 1, true);
        let p_tmp_main = st_1106_tmp.first_entry_file_path().unwrap();
        let p_tmp_dir = st_1106_tmp.first_entry_tmp_path_1106().unwrap();
        let mut raw_t = fs::read(&p_tmp_main).unwrap();
        let last_t = raw_t.len() - 1;
        raw_t[last_t] ^= 0xFF;
        fs::write(&p_tmp_main, &raw_t).unwrap();
        fs::create_dir(&p_tmp_dir).unwrap();
        let err_1106_t = st_1106_tmp.try_take_for_tight_swap_1097(
            "q4",
            "fp16",
            &x_q,
            "",
            1,
            None,
            y_tot,
            Some(1usize << 32),
            |_, _| true,
        );
        assert!(err_1106_t.is_err());
        assert!(
            !p_tmp_main.exists(),
            "main file already deleted on TmpOnlyRemains"
        );
        assert_eq!(st_1106_tmp.len(), 0);
        assert_eq!(st_1106_tmp.budget_state().open_read_retained_bytes, 0);
        assert_eq!(
            st_1106_tmp.budget_state().total_disk_bytes,
            0,
            "TmpOnlyRemains reclaims main-file bytes ONCE"
        );
        assert_eq!(st_1106_tmp.pending_unlink_count_1106(), 1);
        // Remove blocking empty directory; store 2 consecutive snapshots -> NO double-free!
        fs::remove_dir(&p_tmp_dir).unwrap();
        for k_idx in 0..2u32 {
            let k_toks: Vec<u32> = (0..65_536u32)
                .map(|i| 700_000 + k_idx * 100_000 + i)
                .collect();
            let k_key = PromptParkKey::from_tokens_with_loop("q4", "fp16", &k_toks, "", 1);
            let buf = vec![(0x70 + k_idx) as u8; y_tot];
            st_1106_tmp
                .stream_park_byte_stream_with_checkpoints_and_purity(
                    k_key,
                    k_toks,
                    x_kv.len(),
                    x_rec.len(),
                    &[],
                    true,
                    |off, dst| {
                        dst.copy_from_slice(&buf[off..off + dst.len()]);
                        Ok(())
                    },
                    |_| Ok(()),
                )
                .expect("store after removing tmp dir must succeed");
            assert_eq!(st_1106_tmp.pending_unlink_count_1106(), 0);
            assert_eq!(st_1106_tmp.budget_state().total_disk_bytes, y_tot);
        }

        // 3c. Exhaustive Lean == Rust differential parity + 3 planted-fault mutation kills (#1106):
        use crate::generated_low_ir::{
            nvme_corrupt_requeue_restorable_1106_ir, nvme_unlink_classify_outcome_1106_ir,
            nvme_unlink_needs_retry_1106_ir, nvme_unlink_next_reclaimed_1106_ir,
            nvme_unlink_reclaimable_bytes_1106_ir,
        };
        for final_del in [false, true] {
            for tmp_del in [false, true] {
                let tag = nvme_unlink_classify_outcome_1106_ir(final_del, tmp_del);
                let expected_tag = if !final_del {
                    2
                } else if !tmp_del {
                    1
                } else {
                    0
                };
                assert_eq!(tag, expected_tag);
                assert_eq!(nvme_unlink_needs_retry_1106_ir(tag), expected_tag != 0);
                assert!(!nvme_corrupt_requeue_restorable_1106_ir(tag));
                for already_rec in [false, true] {
                    let rec = nvme_unlink_reclaimable_bytes_1106_ir(tag, x_tot as u64, already_rec);
                    let expected_rec = if !already_rec && expected_tag <= 1 {
                        x_tot as u64
                    } else {
                        0
                    };
                    assert_eq!(rec, expected_rec);
                    assert_eq!(
                        nvme_unlink_next_reclaimed_1106_ir(tag, already_rec),
                        already_rec || expected_tag <= 1
                    );
                }
            }
        }
        // Mutant 1 (drop retry target on FinalRemains) -> killed:
        assert!(nvme_unlink_needs_retry_1106_ir(2));
        // Mutant 2 (premature release while FinalRemains) -> killed:
        assert_eq!(
            nvme_unlink_reclaimable_bytes_1106_ir(2, x_tot as u64, false),
            0
        );
        // Mutant 3 (double-free on TmpOnlyRemains -> Completed) -> killed:
        assert_eq!(
            nvme_unlink_reclaimable_bytes_1106_ir(0, x_tot as u64, true),
            0
        );
        assert_eq!(
            nvme_unlink_reclaimable_bytes_1106_ir(1, x_tot as u64, true),
            0
        );

        let _ = fs::remove_dir_all(&dir);
    }

    /// Issue `#1119` Real Red->Green test: normal LRU eviction (`evict_lru_for_write`) must apply
    /// `#1106`'s classified unlink accounting so a failed unlink (e.g. directory `0555`) NEVER
    /// prematurely subtracts `X`'s bytes from `total_disk_bytes`, queues a retry tombstone, blocks
    /// over-budget writes while `X` remains on disk, and reclaims `X`'s bytes EXACTLY ONCE after
    /// permissions recover (`0755`) and `X` is actually deleted.
    #[test]
    fn red_green_1119_nvme_lru_unlink_failure_preserves_budget_and_reclaims_once() {
        use crate::sticky_slot::PromptParkKey;
        use std::os::unix::fs::PermissionsExt;

        let dir = std::env::temp_dir().join(format!(
            "leansonic_nvme_1119_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let mk_toks = |base: u32| -> Vec<u32> { (0..64u32).map(|i| base + i).collect() };
        let kv_4k = vec![0xABu8; 4096];
        let park_4k = |store: &mut StreamingDiskParkStore,
                       toks: Vec<u32>|
         -> Result<StreamingEvictReceipt, String> {
            let key = PromptParkKey::from_tokens_with_loop("q4", "fp16", &toks, "", 1);
            store.stream_park_byte_stream(
                key,
                toks,
                kv_4k.len(),
                0,
                |off, dst| {
                    dst.copy_from_slice(&kv_4k[off..off + dst.len()]);
                    Ok(())
                },
                |_| Ok(()),
            )
        };

        // 1. Failing LRU unlink path (`chmod 0555` reproducing #1119 exactly).
        let mut store = StreamingDiskParkStore::open_checked(&dir, 4096, 4096, 100, true).unwrap();
        let rx = park_4k(&mut store, mk_toks(1000)).unwrap();
        assert_eq!(rx.total_bytes, 4096);
        let x_path = store.first_entry_file_path().expect("X file path present");
        assert!(x_path.exists());
        assert_eq!(store.budget_state().total_disk_bytes, 4096);
        assert_eq!(store.pending_unlink_count_1106(), 0);

        // Lock directory to 0555 so unlink of X fails with EACCES/EPERM.
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o555)).unwrap();
        let ry = park_4k(&mut store, mk_toks(2000));
        let x_exists_after_y = x_path.exists();
        let used_after_y = store.budget_state().total_disk_bytes;
        let pending_after_y = store.pending_unlink_count_1106();

        // While still 0555, a second write attempt Z2 must ALSO be rejected (never exceeds budget).
        let rz2 = park_4k(&mut store, mk_toks(2500));
        let used_after_z2 = store.budget_state().total_disk_bytes;
        let pending_after_z2 = store.pending_unlink_count_1106();

        // Always restore permissions before assertions so temp dir can always be cleaned up.
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o755)).unwrap();

        assert!(ry.is_err(), "Y must fail while X cannot be unlinked");
        assert!(x_exists_after_y, "X file must still exist under 0555");
        assert_eq!(
            used_after_y, 4096,
            "#1119: total_disk_bytes must NOT drop to 0 while X still exists on disk"
        );
        assert_eq!(
            pending_after_y, 1,
            "#1119: failed LRU unlink must register retry tombstone"
        );
        assert!(rz2.is_err(), "Z2 must fail while X remains un-unlinked");
        assert_eq!(used_after_z2, 4096);
        assert_eq!(pending_after_z2, 1);

        // Now permissions are 0755 again: storing Z must first delete X (reclaiming 4096 B ONCE),
        // then write Z so ONLY Z remains on disk (total payload 4096 B <= budget, never 8192 B!).
        let rz = park_4k(&mut store, mk_toks(3000)).unwrap();
        assert_eq!(rz.total_bytes, 4096);
        assert!(
            !x_path.exists(),
            "X must be deleted from disk once 0755 is restored"
        );
        assert_eq!(store.budget_state().total_disk_bytes, 4096);
        assert_eq!(store.pending_unlink_count_1106(), 0);
        assert_eq!(
            store.reclaim_pending_unlinks_1106(),
            0,
            "reclaim must be idempotent (zero double-free)"
        );
        assert_eq!(store.budget_state().total_disk_bytes, 4096);

        let live_files: Vec<_> = fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().ends_with(".evict.bin"))
            .collect();
        assert_eq!(
            live_files.len(),
            1,
            "only Z must remain on disk (never both X and Z)"
        );

        // 2. Control without permission failure: always 1 file on disk, budget exact.
        let rw = park_4k(&mut store, mk_toks(4000)).unwrap();
        assert_eq!(rw.total_bytes, 4096);
        assert_eq!(store.budget_state().total_disk_bytes, 4096);
        assert_eq!(store.pending_unlink_count_1106(), 0);
        let live_files_ctrl: Vec<_> = fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().ends_with(".evict.bin"))
            .collect();
        assert_eq!(live_files_ctrl.len(), 1);

        let _ = fs::remove_dir_all(&dir);
    }

    /// Issue `#1131` Gate 3 + Gate 5 (Red→Green):
    /// 1. 3-way differential parity between Lean formula, `LowRustIR` (`disk_victim_better_1131_ir`),
    ///    and Rust `select_disk_evict_victim_idx_1131` (irreflexivity, transitivity, starvation-free
    ///    stale tier, reuse/length monotonicity).
    /// 2. Red→Green on BOTH `NvmePrefixCache` and `StreamingDiskParkStore`: a reused long session
    ///    (`64K` tokens, `reuse=3`) vs a newer short un-reused session (`1K` tokens, `reuse=0`)
    ///    is evicted first under pure `Lru` (Red) but protected under `Value` (Green), and
    ///    still evictable once `idle_ticks > max_idle_age` (anti-starvation).
    /// 3. Backward-compatible manifest parsing (`reuse_count` omitted -> `0`) and restart persistence.
    #[test]
    fn red_green_1131_nvme_value_eviction_protects_reused_long_context_and_prevents_starvation() {
        // 1. Differential parity & anti-starvation / monotonicity unit assertions
        let long_reused = DiskEvictCandidate1131 {
            reuse_count: 3,
            token_len: 65_536,
            total_mib: 64,
            last_used_tick: 10,
            session_id: 1,
        };
        let short_fresh = DiskEvictCandidate1131 {
            reuse_count: 0,
            token_len: 1_024,
            total_mib: 4,
            last_used_tick: 12,
            session_id: 2,
        };
        // Fresh regime (`now=14`, `max_idle_age=16`): idle(long)=4 <= 16, idle(short)=2 <= 16.
        // Value(long) = 4*65536 / (5*64) = 819.2 >> Value(short) = 1*1024 / (3*4) = 85.3 -> evict short!
        assert_eq!(
            select_disk_evict_victim_idx_1131(14, 16, &[long_reused, short_fresh]),
            Some(1),
            "Value mode must evict short un-reused session before reused 64K session"
        );
        assert_eq!(
            select_disk_evict_victim_idx_1131(14, 16, &[short_fresh, long_reused]),
            Some(0),
            "Value victim selection must be independent of slice order"
        );
        // Anti-starvation (`now=30`, `max_idle_age=16`): idle(long)=20 > 16 (stale) vs idle(short)=18 > 16,
        // and at `now=27`: idle(long)=17 > 16 (stale) vs idle(short)=15 <= 16 (fresh) -> evict stale long!
        assert_eq!(
            select_disk_evict_victim_idx_1131(27, 16, &[long_reused, short_fresh]),
            Some(0),
            "stale long session (idle > max_idle_age) must drop to stale tier to prevent starvation"
        );
        // Legacy manifest without `reuse_count=` parses backward-compatibly with `reuse_count == 0`
        let legacy_txt = "version=1\nchain_hash=abcd\nmodel_sha=m\nquant_mode=q\nloop_passes=1\n\
                          token_len=1024\nblock_tokens=64\nkv_byte_len=64\nrecurrent_byte_len=0\n\
                          last_access_tick=5\nseg=deadbeef:64\n";
        let parsed = PrefixManifest::from_text(legacy_txt).unwrap();
        assert_eq!(parsed.reuse_count, 0);

        // 2. Red→Green on `StreamingDiskParkStore` (64K reuse=3 vs 1K reuse=0 under tight budget)
        let make_tmp = |tag: &str| {
            let d =
                std::env::temp_dir().join(format!("leansonic_1131_{tag}_{}", std::process::id()));
            let _ = fs::remove_dir_all(&d);
            fs::create_dir_all(&d).unwrap();
            d
        };
        for mode in [DiskEvictionMode::Lru, DiskEvictionMode::Value] {
            let dir = make_tmp(&format!("val_stream_{mode:?}"));
            let mut store =
                StreamingDiskParkStore::open_checked(&dir, 8192, 4096, 100, true).unwrap();
            store.set_eviction_mode(mode);
            store.set_max_idle_age(16);

            let long_toks: Vec<u32> = (0..8192).map(|i| 100 + i).collect();
            let mut long_query = long_toks.clone();
            long_query.push(999_001);
            let short_toks: Vec<u32> = (0..128).map(|i| 50_000 + i).collect();
            let mut short_query = short_toks.clone();
            short_query.push(999_002);
            let third_toks: Vec<u32> = (0..128).map(|i| 80_000 + i).collect();
            let k_long = crate::sticky_slot::PromptParkKey::from_tokens("q4", "nvfp4", &long_toks);
            let k_short =
                crate::sticky_slot::PromptParkKey::from_tokens("q4", "nvfp4", &short_toks);
            let k_third =
                crate::sticky_slot::PromptParkKey::from_tokens("q4", "nvfp4", &third_toks);

            let park_4k = |s: &mut StreamingDiskParkStore,
                           k: crate::sticky_slot::PromptParkKey,
                           t: Vec<u32>,
                           fill: u8| {
                let buf = vec![fill; 4096];
                s.stream_park_byte_stream(
                    k,
                    t,
                    4096,
                    0,
                    |off, dst| {
                        dst.copy_from_slice(&buf[off..off + dst.len()]);
                        Ok(())
                    },
                    |_| Ok(()),
                )
                .unwrap();
            };

            park_4k(&mut store, k_long.clone(), long_toks.clone(), 0x11);
            // Reuse long session 3 times so `reuse_count == 3`
            for _ in 0..3 {
                let hit = store
                    .restore_longest_prefix_respelled_matching(
                        "q4",
                        "nvfp4",
                        &long_query,
                        "",
                        1,
                        None,
                        |_| true,
                    )
                    .unwrap();
                assert!(hit.is_some());
            }
            // Park newer short un-reused session (fills 8192 B budget, `last_used_tick` > long)
            park_4k(&mut store, k_short.clone(), short_toks.clone(), 0x22);
            // Now park a 3rd 4096 B session -> must evict 1 victim!
            park_4k(&mut store, k_third.clone(), third_toks.clone(), 0x33);

            let long_survived = store
                .restore_longest_prefix_respelled_matching(
                    "q4",
                    "nvfp4",
                    &long_query,
                    "",
                    1,
                    None,
                    |_| true,
                )
                .unwrap()
                .is_some();
            let short_survived = store
                .restore_longest_prefix_respelled_matching(
                    "q4",
                    "nvfp4",
                    &short_query,
                    "",
                    1,
                    None,
                    |_| true,
                )
                .unwrap()
                .is_some();

            match mode {
                DiskEvictionMode::Lru => {
                    assert!(
                        !long_survived && short_survived,
                        "Red baseline (pure LRU): older reused long session is evicted first"
                    );
                }
                DiskEvictionMode::Value => {
                    assert!(
                        long_survived && !short_survived,
                        "Green (#1131 Value): short un-reused session is evicted and reused long session survives"
                    );
                }
            }
            let _ = fs::remove_dir_all(&dir);
        }

        // 3. Red→Green + persistence on `NvmePrefixCache`
        for mode in [DiskEvictionMode::Lru, DiskEvictionMode::Value] {
            let dir = make_tmp(&format!("val_prefix_{mode:?}"));
            let scope = PrefixCacheScope::new("q4_val", "nvfp4", 1);
            let long_toks: Vec<u32> = (0..4096).map(|i| 10 + i).collect();
            let short_toks: Vec<u32> = (0..128).map(|i| 90_000 + i).collect();
            let third_toks: Vec<u32> = (0..128).map(|i| 120_000 + i).collect();
            let kv_a = vec![0xAAu8; 4096];
            let kv_b = vec![0xBBu8; 4096];
            let kv_c = vec![0xCCu8; 4096];

            {
                let mut cache =
                    NvmePrefixCache::open_with_segment_size_opts(&dir, 8192, 64, 4096, true)
                        .unwrap();
                cache.set_eviction_mode(mode);
                cache.set_max_idle_age(16);
                cache.store_prefix(&scope, &long_toks, &kv_a, &[]).unwrap();
                for _ in 0..3 {
                    assert!(cache
                        .restore_longest_prefix(&scope, &long_toks)
                        .unwrap()
                        .is_some());
                }
            }
            // Re-open from disk to prove `reuse_count=3` persisted across restart!
            let mut cache =
                NvmePrefixCache::open_with_segment_size_opts(&dir, 8192, 64, 4096, true).unwrap();
            cache.set_eviction_mode(mode);
            cache.set_max_idle_age(16);
            cache.store_prefix(&scope, &short_toks, &kv_b, &[]).unwrap();
            cache.store_prefix(&scope, &third_toks, &kv_c, &[]).unwrap();

            let long_hit = cache
                .restore_longest_prefix(&scope, &long_toks)
                .unwrap()
                .is_some();
            let short_hit = cache
                .restore_longest_prefix(&scope, &short_toks)
                .unwrap()
                .is_some();
            match mode {
                DiskEvictionMode::Lru => assert!(!long_hit && short_hit),
                DiskEvictionMode::Value => assert!(long_hit && !short_hit),
            }
            let _ = fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn red_green_1150_disk_oversized_parent_protection_and_boundaries() {
        let make_tmp = |tag: &str| {
            let p = std::env::temp_dir().join(format!(
                "leansonic_1150_{tag}_{}_{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            let _ = fs::remove_dir_all(&p);
            fs::create_dir_all(&p).unwrap();
            p
        };

        let x_bytes = 8192usize;
        let x_toks: Vec<u32> = (0..64).map(|i| 1000 + i).collect();
        let mut y_ext_toks = x_toks.clone();
        y_ext_toks.extend(std::iter::repeat_n(60_000u32, 64));
        let mut t_branch_toks = x_toks.clone();
        t_branch_toks.extend(std::iter::repeat_n(60_100u32, 128));
        let unrelated_toks: Vec<u32> = (0..128).map(|i| 90_000 + i).collect();

        // 1. Primary #1150 case: `D == x_bytes < y_bytes` (`y = x + 1`).
        //    Extension `Y` MUST fail BEFORE `#966` `drop_superseded`, preserving `X` verbatim
        //    (file, hash, LRU tick, reuse_count, accounting) with 0 `read_chunk` calls.
        {
            let dir = make_tmp("oversized_ext");
            let mut store =
                StreamingDiskParkStore::open_checked(&dir, x_bytes, 4096, 100, true).unwrap();
            assert!(!store.can_fit_in_total_budget_1150(None));
            assert!(!store.can_fit_in_total_budget_1150(Some(0)));
            assert!(store.can_fit_in_total_budget_1150(Some(x_bytes - 1)));
            assert!(store.can_fit_in_total_budget_1150(Some(x_bytes)));
            assert!(!store.can_fit_in_total_budget_1150(Some(x_bytes + 1)));

            let kx = crate::sticky_slot::PromptParkKey::from_tokens_with_loop(
                "q4", "fp16", &x_toks, "", 1,
            );
            let x_payload = vec![0x5Au8; x_bytes];
            store
                .stream_park_byte_stream_with_checkpoints_and_purity(
                    kx,
                    x_toks.clone(),
                    x_bytes,
                    0,
                    &[],
                    true,
                    |off, dst| {
                        dst.copy_from_slice(&x_payload[off..off + dst.len()]);
                        Ok(())
                    },
                    |_| Ok(()),
                )
                .unwrap();

            let before_meta = store.first_entry_audit_meta_1150().unwrap();
            let before_path = store.first_entry_file_path().unwrap();
            let before_file_len = fs::metadata(&before_path).unwrap().len();
            let before_budget = store.budget_state();

            let ky = crate::sticky_slot::PromptParkKey::from_tokens_with_loop(
                "q4",
                "fp16",
                &y_ext_toks,
                "",
                1,
            );
            let mut chunk_reads = 0usize;
            let err = store
                .stream_park_byte_stream_with_checkpoints_and_purity(
                    ky,
                    y_ext_toks.clone(),
                    x_bytes + 1,
                    0,
                    &[],
                    true,
                    |_, _| {
                        chunk_reads += 1;
                        Ok(())
                    },
                    |_| Ok(()),
                )
                .unwrap_err();
            assert!(err.contains("oversized (#1150)"), "unexpected err: {err}");
            assert_eq!(chunk_reads, 0, "oversized Y must perform 0 D2H/chunk reads");
            assert_eq!(store.superseded_drops, 0, "parent X must NOT be dropped");
            assert_eq!(store.evictions, 0, "parent X must NOT be evicted");
            assert_eq!(store.len(), 1);
            assert_eq!(store.first_entry_audit_meta_1150().unwrap(), before_meta);
            assert_eq!(store.budget_state(), before_budget);
            assert_eq!(fs::metadata(&before_path).unwrap().len(), before_file_len);

            // Branch `T = X + [60100]*128` restores `X` cleanly (1 restore)!
            let hit = store
                .restore_longest_prefix_respelled_matching(
                    "q4",
                    "fp16",
                    &t_branch_toks,
                    "",
                    1,
                    None,
                    |_| true,
                )
                .unwrap();
            assert!(hit.is_some());
            assert_eq!(hit.unwrap().0, x_toks.len());
            assert_eq!(store.restores, 1);
            let _ = fs::remove_dir_all(&dir);
        }

        // 2. Exact boundary `y == D` (`D == y_bytes`) MUST pass `#1150`, drop superseded `X` via `#966`,
        //    and admit `Y` cleanly. Also test `y == D - 1` (`y_bytes < D` with `x + y > D` free shortage).
        for (tag, budget) in [
            ("exact_y_eq_d", 12_288usize),
            ("shortage_y_lt_d", 12_289usize),
        ] {
            let dir = make_tmp(tag);
            let y_bytes = 12_288usize;
            let mut store =
                StreamingDiskParkStore::open_checked(&dir, budget, 4096, 100, true).unwrap();
            let kx = crate::sticky_slot::PromptParkKey::from_tokens_with_loop(
                "q4", "fp16", &x_toks, "", 1,
            );
            let x_payload = vec![0x33u8; x_bytes];
            store
                .stream_park_byte_stream_with_checkpoints_and_purity(
                    kx,
                    x_toks.clone(),
                    x_bytes,
                    0,
                    &[],
                    true,
                    |off, dst| {
                        dst.copy_from_slice(&x_payload[off..off + dst.len()]);
                        Ok(())
                    },
                    |_| Ok(()),
                )
                .unwrap();

            let ky = crate::sticky_slot::PromptParkKey::from_tokens_with_loop(
                "q4",
                "fp16",
                &y_ext_toks,
                "",
                1,
            );
            let y_payload = vec![0x77u8; y_bytes];
            let rcpt = store
                .stream_park_byte_stream_with_checkpoints_and_purity(
                    ky,
                    y_ext_toks.clone(),
                    y_bytes,
                    0,
                    &[],
                    true,
                    |off, dst| {
                        dst.copy_from_slice(&y_payload[off..off + dst.len()]);
                        Ok(())
                    },
                    |_| Ok(()),
                )
                .expect("y <= D must pass #1150 and reclaim superseded X");
            assert_eq!(rcpt.total_bytes, y_bytes);
            assert_eq!(store.superseded_drops, 1);
            assert_eq!(store.evictions, 0);
            assert_eq!(store.len(), 1);
            assert_eq!(store.budget_state().total_disk_bytes, y_bytes);
            let _ = fs::remove_dir_all(&dir);
        }

        // 3. Unrelated `Y` controls: `y > D` preserves `X` (0 evictions), `y <= D` with `x + y > D`
        //    evicts `X` normally via `#1131`.
        {
            let dir = make_tmp("unrelated_ctrl");
            let mut store =
                StreamingDiskParkStore::open_checked(&dir, x_bytes, 4096, 100, true).unwrap();
            let kx = crate::sticky_slot::PromptParkKey::from_tokens_with_loop(
                "q4", "fp16", &x_toks, "", 1,
            );
            let x_payload = vec![0x44u8; x_bytes];
            store
                .stream_park_byte_stream_with_checkpoints_and_purity(
                    kx,
                    x_toks.clone(),
                    x_bytes,
                    0,
                    &[],
                    true,
                    |off, dst| {
                        dst.copy_from_slice(&x_payload[off..off + dst.len()]);
                        Ok(())
                    },
                    |_| Ok(()),
                )
                .unwrap();
            let ku = crate::sticky_slot::PromptParkKey::from_tokens_with_loop(
                "q4",
                "fp16",
                &unrelated_toks,
                "",
                1,
            );
            assert!(store
                .stream_park_byte_stream_with_checkpoints_and_purity(
                    ku.clone(),
                    unrelated_toks.clone(),
                    x_bytes + 1,
                    0,
                    &[],
                    true,
                    |_, _| Ok(()),
                    |_| Ok(()),
                )
                .is_err());
            assert_eq!(store.evictions, 0);
            assert_eq!(store.len(), 1);

            // Now `y == D` unrelated -> evicts `X` via `#1131` and admits `U`.
            let u_payload = vec![0x88u8; x_bytes];
            store
                .stream_park_byte_stream_with_checkpoints_and_purity(
                    ku,
                    unrelated_toks.clone(),
                    x_bytes,
                    0,
                    &[],
                    true,
                    |off, dst| {
                        dst.copy_from_slice(&u_payload[off..off + dst.len()]);
                        Ok(())
                    },
                    |_| Ok(()),
                )
                .unwrap();
            assert_eq!(store.evictions, 1);
            assert_eq!(store.len(), 1);
            let _ = fs::remove_dir_all(&dir);
        }

        // 4. Tail-rewrite with shared checkpoint (`#966`): blocked when `y > D`, drops when `y == D`.
        {
            let dir = make_tmp("tail_rewrite_ckpt");
            let mut store =
                StreamingDiskParkStore::open_checked(&dir, x_bytes, 4096, 100, true).unwrap();
            let mut x_tail = x_toks.clone();
            x_tail[60..64].fill(777);
            let mut y_tail = x_toks.clone();
            y_tail[60..64].fill(888);
            let kx = crate::sticky_slot::PromptParkKey::from_tokens_with_loop(
                "q4", "fp16", &x_tail, "", 1,
            );
            let ky = crate::sticky_slot::PromptParkKey::from_tokens_with_loop(
                "q4", "fp16", &y_tail, "", 1,
            );
            let payload = vec![0x22u8; x_bytes];
            store
                .stream_park_byte_stream_with_checkpoints_and_purity(
                    kx,
                    x_tail,
                    x_bytes,
                    0,
                    &[],
                    true,
                    |off, dst| {
                        dst.copy_from_slice(&payload[off..off + dst.len()]);
                        Ok(())
                    },
                    |_| Ok(()),
                )
                .unwrap();
            // Oversized tail rewrite WITH shared checkpoint at 60: must NOT drop `X`!
            assert!(store
                .stream_park_byte_stream_with_checkpoints_and_purity(
                    ky.clone(),
                    y_tail.clone(),
                    x_bytes + 1,
                    0,
                    &[60],
                    true,
                    |_, _| Ok(()),
                    |_| Ok(()),
                )
                .is_err());
            assert_eq!(store.superseded_drops, 0);
            assert_eq!(store.len(), 1);

            // Fitting (`y == D`) tail rewrite WITHOUT checkpoint: does NOT supersede (falls back to LRU evict).
            // Fitting (`y == D`) tail rewrite WITH checkpoint at 60: supersedes via `#966` (`superseded_drops == 1`)!
            store
                .stream_park_byte_stream_with_checkpoints_and_purity(
                    ky,
                    y_tail,
                    x_bytes,
                    0,
                    &[60],
                    true,
                    |off, dst| {
                        dst.copy_from_slice(&payload[off..off + dst.len()]);
                        Ok(())
                    },
                    |_| Ok(()),
                )
                .unwrap();
            assert_eq!(store.superseded_drops, 1);
            let _ = fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn red_green_1151_same_key_reclaim_and_all_controls() {
        let make_tmp = |tag: &str| {
            let p = std::env::temp_dir().join(format!(
                "leansonic_1151_{tag}_{}_{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            let _ = fs::remove_dir_all(&p);
            fs::create_dir_all(&p).unwrap();
            p
        };

        let s = 8192usize;
        let x_toks: Vec<u32> = (0..64).map(|i| 1000 + i).collect();
        let y_toks: Vec<u32> = (0..64).map(|i| 31_000 + i).collect();
        let kx =
            crate::sticky_slot::PromptParkKey::from_tokens_with_loop("q4", "fp16", &x_toks, "", 1);
        let ky =
            crate::sticky_slot::PromptParkKey::from_tokens_with_loop("q4", "fp16", &y_toks, "", 1);
        let px = vec![0x11u8; s];
        let py1 = vec![0x22u8; s];
        let py2 = vec![0x33u8; s];

        // 1. Red→Green under both Value & LRU modes (`2s <= D < 3s`):
        //    Arm A (`enable_same_key_reclaim_1151 = false`) evicts older unrelated `X` AND drops `old_Y`.
        //    Arm B (`enable_same_key_reclaim_1151 = true`) reclaims `old_Y` first, preserving `X` verbatim!
        for mode in [DiskEvictionMode::Value, DiskEvictionMode::Lru] {
            for arm_b in [false, true] {
                let dir = make_tmp(&format!("primary_{mode:?}_{arm_b}"));
                let mut store =
                    StreamingDiskParkStore::open_checked(&dir, 2 * s + 1024, 4096, 100, true)
                        .unwrap();
                store.set_eviction_mode(mode);
                store.enable_same_key_reclaim_1151 = arm_b;

                store
                    .stream_park_byte_stream_with_checkpoints_and_purity(
                        kx.clone(),
                        x_toks.clone(),
                        s,
                        0,
                        &[],
                        true,
                        |off, dst| {
                            dst.copy_from_slice(&px[off..off + dst.len()]);
                            Ok(())
                        },
                        |_| Ok(()),
                    )
                    .unwrap();
                store
                    .stream_park_byte_stream_with_checkpoints_and_purity(
                        ky.clone(),
                        y_toks.clone(),
                        s,
                        0,
                        &[],
                        true,
                        |off, dst| {
                            dst.copy_from_slice(&py1[off..off + dst.len()]);
                            Ok(())
                        },
                        |_| Ok(()),
                    )
                    .unwrap();
                // Simulate `Y.reuse_count = 3` to verify reuse inheritance!
                store.entries[1].reuse_count = 3;
                let x_before = store.entry_audit_meta_by_first_tok_1151(x_toks[0]).unwrap();

                // Overwrite `Y` with fresh `py2` of identical size `s`
                store
                    .stream_park_byte_stream_with_checkpoints_and_purity(
                        ky.clone(),
                        y_toks.clone(),
                        s,
                        0,
                        &[],
                        true,
                        |off, dst| {
                            dst.copy_from_slice(&py2[off..off + dst.len()]);
                            Ok(())
                        },
                        |_| Ok(()),
                    )
                    .unwrap();

                if arm_b {
                    assert_eq!(store.evictions, 0, "Arm B must NOT evict X");
                    assert_eq!(store.same_key_reclaims_1151, 1);
                    assert_eq!(store.len(), 2);
                    let x_after = store.entry_audit_meta_by_first_tok_1151(x_toks[0]).unwrap();
                    assert_eq!(
                        x_after, x_before,
                        "X file/hash/tick/reuse/size must be unchanged"
                    );
                    let y_after = store.entry_audit_meta_by_first_tok_1151(y_toks[0]).unwrap();
                    assert_eq!(y_after.3, 3, "new_Y must inherit old_Y.reuse_count=3 once");
                    assert_eq!(store.budget_state().total_disk_bytes, 2 * s);
                } else {
                    assert_eq!(store.evictions, 1, "Arm A evicts X unnecessarily");
                    assert_eq!(store.len(), 1);
                    assert!(store
                        .entry_audit_meta_by_first_tok_1151(x_toks[0])
                        .is_none());
                }
                let _ = fs::remove_dir_all(&dir);
            }
        }

        // 2. Boundary budgets: `D == 2s` and `D == 3s - 1` trigger `#1151`; `D == 3s` fits without `#1151`
        for (budget, expect_reclaim) in [(2 * s, 1u64), (3 * s - 1, 1u64), (3 * s, 0u64)] {
            let dir = make_tmp(&format!("bud_{budget}"));
            let mut store =
                StreamingDiskParkStore::open_checked(&dir, budget, 4096, 100, true).unwrap();
            for (k, t, p) in [(&kx, &x_toks, &px), (&ky, &y_toks, &py1)] {
                store
                    .stream_park_byte_stream_with_checkpoints_and_purity(
                        k.clone(),
                        t.clone(),
                        s,
                        0,
                        &[],
                        true,
                        |off, dst| {
                            dst.copy_from_slice(&p[off..off + dst.len()]);
                            Ok(())
                        },
                        |_| Ok(()),
                    )
                    .unwrap();
            }
            store
                .stream_park_byte_stream_with_checkpoints_and_purity(
                    ky.clone(),
                    y_toks.clone(),
                    s,
                    0,
                    &[],
                    true,
                    |off, dst| {
                        dst.copy_from_slice(&py2[off..off + dst.len()]);
                        Ok(())
                    },
                    |_| Ok(()),
                )
                .unwrap();
            assert_eq!(store.same_key_reclaims_1151, expect_reclaim);
            assert_eq!(store.evictions, 0);
            assert_eq!(store.len(), 2);
            assert_eq!(store.budget_state().total_disk_bytes, 2 * s);
            let _ = fs::remove_dir_all(&dir);
        }

        // 3. Controls: same key hash but DIFFERENT tokens, different loop_passes, and `old_Y` oldest
        {
            let dir = make_tmp("mismatch_ctrls");
            let mut store =
                StreamingDiskParkStore::open_checked(&dir, 2 * s + 512, 4096, 100, true).unwrap();
            for (k, t, p) in [(&kx, &x_toks, &px), (&ky, &y_toks, &py1)] {
                store
                    .stream_park_byte_stream_with_checkpoints_and_purity(
                        k.clone(),
                        t.clone(),
                        s,
                        0,
                        &[],
                        true,
                        |off, dst| {
                            dst.copy_from_slice(&p[off..off + dst.len()]);
                            Ok(())
                        },
                        |_| Ok(()),
                    )
                    .unwrap();
            }
            // Different loop_passes=2 -> MUST NOT match `old_Y` for `#1151`
            let ky_loop2 = crate::sticky_slot::PromptParkKey::from_tokens_with_loop(
                "q4", "fp16", &y_toks, "", 2,
            );
            store
                .stream_park_byte_stream_with_checkpoints_and_purity(
                    ky_loop2,
                    y_toks.clone(),
                    s,
                    0,
                    &[],
                    true,
                    |off, dst| {
                        dst.copy_from_slice(&py2[off..off + dst.len()]);
                        Ok(())
                    },
                    |_| Ok(()),
                )
                .unwrap();
            assert_eq!(store.same_key_reclaims_1151, 0);
            assert_eq!(store.evictions, 1);

            // Same key struct (forced hash collision) with DIFFERENT actual token IDs -> MUST NOT match `#1151`
            let mut fake_toks = y_toks.clone();
            fake_toks[63] ^= 1;
            store
                .stream_park_byte_stream_with_checkpoints_and_purity(
                    ky.clone(),
                    fake_toks,
                    s,
                    0,
                    &[],
                    true,
                    |off, dst| {
                        dst.copy_from_slice(&py2[off..off + dst.len()]);
                        Ok(())
                    },
                    |_| Ok(()),
                )
                .unwrap();
            assert_eq!(store.same_key_reclaims_1151, 0);
            let _ = fs::remove_dir_all(&dir);
        }

        // 4. Fault injection: unlink failure aborts WITHOUT evicting `X`, tracks 1 tombstone,
        //    zero double-reclaim; and short write / ENOSPC publishes 0 unverified `new_Y` while keeping `X`!
        {
            let dir = make_tmp("fault_unlink_and_enospc");
            let mut store =
                StreamingDiskParkStore::open_checked(&dir, 2 * s + 512, 4096, 100, true).unwrap();
            for (k, t, p) in [(&kx, &x_toks, &px), (&ky, &y_toks, &py1)] {
                store
                    .stream_park_byte_stream_with_checkpoints_and_purity(
                        k.clone(),
                        t.clone(),
                        s,
                        0,
                        &[],
                        true,
                        |off, dst| {
                            dst.copy_from_slice(&p[off..off + dst.len()]);
                            Ok(())
                        },
                        |_| Ok(()),
                    )
                    .unwrap();
            }
            let x_before = store.entry_audit_meta_by_first_tok_1151(x_toks[0]).unwrap();
            let old_y_path = store
                .entry_audit_meta_by_first_tok_1151(y_toks[0])
                .unwrap()
                .5;
            store.inject_next_same_key_unlink_error_1151 = true;
            let err = store
                .stream_park_byte_stream_with_checkpoints_and_purity(
                    ky.clone(),
                    y_toks.clone(),
                    s,
                    0,
                    &[],
                    true,
                    |off, dst| {
                        dst.copy_from_slice(&py2[off..off + dst.len()]);
                        Ok(())
                    },
                    |_| Ok(()),
                )
                .unwrap_err();
            assert!(err.contains("#1151"), "unexpected err: {err}");
            assert_eq!(store.same_key_unlink_aborts_1151, 1);
            assert_eq!(store.evictions, 0, "unlink fail must NOT evict X");
            assert_eq!(store.pending_unlink_count_1106(), 1);
            assert_eq!(store.budget_state().total_disk_bytes, 2 * s);
            assert_eq!(store.budget_state().queued_write_bytes, 0);
            assert_eq!(
                store.entry_audit_meta_by_first_tok_1151(x_toks[0]).unwrap(),
                x_before
            );

            // Once the lingering file is removed, reclaim_pending_unlinks_1106 reclaims `s` EXACTLY once!
            let _ = fs::remove_file(&old_y_path);
            let reclaimed = store.reclaim_pending_unlinks_1106();
            assert_eq!(reclaimed, s);
            assert_eq!(store.pending_unlink_count_1106(), 0);
            assert_eq!(store.budget_state().total_disk_bytes, s);
            assert_eq!(
                store.reclaim_pending_unlinks_1106(),
                0,
                "zero double-reclaim"
            );

            // Now re-park `old_Y` and simulate ENOSPC during `new_Y` streaming write:
            store
                .stream_park_byte_stream_with_checkpoints_and_purity(
                    ky.clone(),
                    y_toks.clone(),
                    s,
                    0,
                    &[],
                    true,
                    |off, dst| {
                        dst.copy_from_slice(&py1[off..off + dst.len()]);
                        Ok(())
                    },
                    |_| Ok(()),
                )
                .unwrap();
            let err_enospc = store
                .stream_park_byte_stream_with_checkpoints_and_purity(
                    ky.clone(),
                    y_toks.clone(),
                    s,
                    0,
                    &[],
                    true,
                    |_, _| Err("simulated ENOSPC".to_string()),
                    |_| Ok(()),
                )
                .unwrap_err();
            assert!(err_enospc.contains("ENOSPC"));
            assert_eq!(store.len(), 1, "aborted new_Y must NOT be published");
            assert_eq!(store.budget_state().queued_write_bytes, 0);
            assert_eq!(store.budget_state().total_disk_bytes, s);
            assert_eq!(
                store.entry_audit_meta_by_first_tok_1151(x_toks[0]).unwrap(),
                x_before
            );
            let _ = fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn red_green_1163_same_key_verify_skip_exact_boundaries_faults_and_non_seekable_safety() {
        let mk_key = |toks: &[u32]| {
            crate::sticky_slot::PromptParkKey::from_tokens_with_loop(
                "m1163", "nvfp4_b", toks, "", 1,
            )
        };

        // 1. Small boundary lengths (chunk=64 B, lengths 63/64/65/127/128/129/4097 B):
        //    identical payload skips rewrite (same session_id + inode + reuse_count + 0 B written);
        //    1-byte flips at KV tail, rec start, and final byte ALL reject skip & fall back to #1151.
        for &len in &[
            63usize, 64, 65, 127, 128, 129, 4097, 65535, 65536, 65537, 131073,
        ] {
            let kv_len = len / 2;
            let rec_len = len - kv_len;
            let dir = std::env::temp_dir()
                .join(format!("leansonic_1163_len_{len}_{}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            let mut store = StreamingDiskParkStore::open_checked(
                &dir,
                2 * len + (len / 2).max(1),
                64,
                100,
                true,
            )
            .unwrap();
            store.enable_same_key_verify_skip_1163 = true;

            let px: Vec<u8> = (0..len).map(|i| ((i * 7 + 1) & 0xFF) as u8).collect();
            let py: Vec<u8> = (0..len).map(|i| ((i * 13 + 3) & 0xFF) as u8).collect();
            let x_toks = vec![101u32, 102, 103];
            let y_toks = vec![201u32, 202, 203];

            store
                .stream_park_seekable_byte_stream_with_checkpoints_and_purity(
                    mk_key(&x_toks),
                    x_toks.clone(),
                    kv_len,
                    rec_len,
                    &[],
                    true,
                    |off, dst| {
                        dst.copy_from_slice(&px[off..off + dst.len()]);
                        Ok(())
                    },
                    |_| Ok(()),
                )
                .unwrap();
            store
                .stream_park_seekable_byte_stream_with_checkpoints_and_purity(
                    mk_key(&y_toks),
                    y_toks.clone(),
                    kv_len,
                    rec_len,
                    &[],
                    true,
                    |off, dst| {
                        dst.copy_from_slice(&py[off..off + dst.len()]);
                        Ok(())
                    },
                    |_| Ok(()),
                )
                .unwrap();

            let x_before = store.entry_audit_meta_by_first_tok_1151(x_toks[0]).unwrap();
            let y_before = store.entry_audit_meta_by_first_tok_1151(y_toks[0]).unwrap();
            #[cfg(unix)]
            let y_ino_before = {
                use std::os::unix::fs::MetadataExt;
                fs::metadata(&y_before.5).unwrap().ino()
            };

            // Identical seekable overwrite MUST hit verify-skip (`0 B` written, same sid & inode!)
            let mut max_yield_bytes = 0usize;
            let rec_hit = store
                .stream_park_seekable_byte_stream_with_checkpoints_and_purity(
                    mk_key(&y_toks),
                    y_toks.clone(),
                    kv_len,
                    rec_len,
                    &[],
                    true,
                    |off, dst| {
                        dst.copy_from_slice(&py[off..off + dst.len()]);
                        Ok(())
                    },
                    |p| {
                        max_yield_bytes = max_yield_bytes.max(p.bytes_written);
                        Ok(())
                    },
                )
                .unwrap();
            assert_eq!(
                rec_hit.session_id, y_before.0,
                "session_id must stay identical"
            );
            assert_eq!(rec_hit.chunks_written, 0, "0 chunks written on hit");
            assert_eq!(
                max_yield_bytes, 0,
                "compare progress must not report written bytes"
            );
            assert_eq!(store.same_key_verify_hits_1163, 1);
            assert_eq!(store.same_key_reclaims_1151, 0);
            assert_eq!(store.evictions, 0);
            assert!(store.last_evict_timings().verify_skip_hit);
            assert_eq!(store.last_evict_timings().write_ms, 0.0);
            assert_eq!(store.last_evict_timings().sync_rename_ms, 0.0);
            assert_eq!(store.budget_state().total_disk_bytes, 2 * len);
            assert_eq!(store.budget_state().queued_write_bytes, 0);
            assert_eq!(
                store.entry_audit_meta_by_first_tok_1151(x_toks[0]).unwrap(),
                x_before
            );
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt;
                assert_eq!(fs::metadata(&y_before.5).unwrap().ino(), y_ino_before);
            }

            // Flip final 1 B -> MUST reject skip, fall back to #1151, preserve X, store new bytes!
            let mut py_tail = py.clone();
            py_tail[len - 1] ^= 0x01;
            let rec_miss = store
                .stream_park_seekable_byte_stream_with_checkpoints_and_purity(
                    mk_key(&y_toks),
                    y_toks.clone(),
                    kv_len,
                    rec_len,
                    &[],
                    true,
                    |off, dst| {
                        dst.copy_from_slice(&py_tail[off..off + dst.len()]);
                        Ok(())
                    },
                    |_| Ok(()),
                )
                .unwrap();
            assert_ne!(
                rec_miss.session_id, y_before.0,
                "mismatch must write fresh session"
            );
            assert_eq!(store.same_key_verify_mismatches_1163, 1);
            assert_eq!(store.same_key_reclaims_1151, 1);
            assert_eq!(store.evictions, 0);
            assert!(!store.last_evict_timings().verify_skip_hit);
            assert!(store.last_evict_timings().verify_skip_attempted);
            assert_eq!(
                store.entry_audit_meta_by_first_tok_1151(x_toks[0]).unwrap(),
                x_before
            );
            let restored = store
                .evictor
                .restore_stream_bytes(rec_miss.session_id)
                .unwrap()
                .unwrap();
            assert_eq!(restored, py_tail, "stale old_Y must NEVER be adopted");
            let _ = fs::remove_dir_all(&dir);
        }

        // 2. Boundary mismatch (same total_bytes, different kv/rec split), non-seekable guard,
        //    corrupt old file, trailing byte, concurrent swap, mid-compare cancel, and unlink fail.
        {
            // 9 * 64 KiB = 589,824 B (> max 8 parallel lanes) so between-wave yield fires deterministically
            let len = 9 * 65_536usize;
            let dir =
                std::env::temp_dir().join(format!("leansonic_1163_faults_{}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            let mut store =
                StreamingDiskParkStore::open_checked(&dir, 2 * len + 4096, 65_536, 100, true)
                    .unwrap();
            store.enable_same_key_verify_skip_1163 = true;
            let px = vec![0x11u8; len];
            let py = vec![0x22u8; len];
            let x_toks = vec![301u32, 302];
            let y_toks = vec![401u32, 402];

            store
                .stream_park_seekable_byte_stream_with_checkpoints_and_purity(
                    mk_key(&x_toks),
                    x_toks.clone(),
                    262_144,
                    327_680,
                    &[],
                    true,
                    |off, dst| {
                        dst.copy_from_slice(&px[off..off + dst.len()]);
                        Ok(())
                    },
                    |_| Ok(()),
                )
                .unwrap();
            store
                .stream_park_seekable_byte_stream_with_checkpoints_and_purity(
                    mk_key(&y_toks),
                    y_toks.clone(),
                    262_144,
                    327_680,
                    &[],
                    true,
                    |off, dst| {
                        dst.copy_from_slice(&py[off..off + dst.len()]);
                        Ok(())
                    },
                    |_| Ok(()),
                )
                .unwrap();
            let x_before = store.entry_audit_meta_by_first_tok_1151(x_toks[0]).unwrap();

            // 2a. Non-seekable API MUST NOT attempt verify-skip (callback called strictly once per byte)
            let mut non_seek_bytes = 0usize;
            let _ = store
                .stream_park_byte_stream_with_checkpoints_and_purity(
                    mk_key(&y_toks),
                    y_toks.clone(),
                    262_144,
                    327_680,
                    &[],
                    true,
                    |off, dst| {
                        non_seek_bytes += dst.len();
                        dst.copy_from_slice(&py[off..off + dst.len()]);
                        Ok(())
                    },
                    |_| Ok(()),
                )
                .unwrap();
            assert_eq!(
                non_seek_bytes, len,
                "non-seekable callback must never be rewound"
            );
            assert_eq!(store.same_key_verify_attempts_1163, 0);

            // 2b. Same total len (589,824) but different (kv=250,000, rec=339,824) boundary -> Lean SSOT blocks skip
            let _ = store
                .stream_park_seekable_byte_stream_with_checkpoints_and_purity(
                    mk_key(&y_toks),
                    y_toks.clone(),
                    250_000,
                    339_824,
                    &[],
                    true,
                    |off, dst| {
                        dst.copy_from_slice(&py[off..off + dst.len()]);
                        Ok(())
                    },
                    |_| Ok(()),
                )
                .unwrap();
            assert_eq!(store.same_key_verify_attempts_1163, 0);

            // 2c. Corrupt old file (append 1 trailing byte) -> rejected as corrupt, falls back to #1151
            let y_meta = store.entry_audit_meta_by_first_tok_1151(y_toks[0]).unwrap();
            let mut raw = fs::read(&y_meta.5).unwrap();
            raw.push(0xFF);
            fs::write(&y_meta.5, &raw).unwrap();
            let _ = store
                .stream_park_seekable_byte_stream_with_checkpoints_and_purity(
                    mk_key(&y_toks),
                    y_toks.clone(),
                    250_000,
                    339_824,
                    &[],
                    true,
                    |off, dst| {
                        dst.copy_from_slice(&py[off..off + dst.len()]);
                        Ok(())
                    },
                    |_| Ok(()),
                )
                .unwrap();
            assert_eq!(store.same_key_verify_corrupts_1163, 1);
            assert_eq!(store.same_key_verify_hits_1163, 0);

            // 2d. Concurrent inode swap injection -> rejected as swap, NOT a hit!
            store.inject_next_verify_skip_swap_1163 = true;
            let _ = store
                .stream_park_seekable_byte_stream_with_checkpoints_and_purity(
                    mk_key(&y_toks),
                    y_toks.clone(),
                    250_000,
                    339_824,
                    &[],
                    true,
                    |off, dst| {
                        dst.copy_from_slice(&py[off..off + dst.len()]);
                        Ok(())
                    },
                    |_| Ok(()),
                )
                .unwrap();
            assert_eq!(store.same_key_verify_swaps_1163, 1);
            assert_eq!(store.same_key_verify_hits_1163, 0);

            // 2e. Mid-compare cancel via on_yield -> Err, old_Y stays intact, 0 leaked reservations
            let y_before_cancel = store.entry_audit_meta_by_first_tok_1151(y_toks[0]).unwrap();
            let cancel_err = store
                .stream_park_seekable_byte_stream_with_checkpoints_and_purity(
                    mk_key(&y_toks),
                    y_toks.clone(),
                    250_000,
                    339_824,
                    &[],
                    true,
                    |off, dst| {
                        dst.copy_from_slice(&py[off..off + dst.len()]);
                        Ok(())
                    },
                    |_| Err("cancelled mid-compare".to_string()),
                )
                .unwrap_err();
            assert!(cancel_err.contains("cancelled"));
            assert_eq!(store.same_key_verify_cancels_1163, 1);
            assert_eq!(store.budget_state().queued_write_bytes, 0);
            assert_eq!(store.budget_state().total_disk_bytes, 2 * len);
            assert_eq!(
                store.entry_audit_meta_by_first_tok_1151(y_toks[0]).unwrap(),
                y_before_cancel,
                "cancelled compare must leave old_Y untouched"
            );

            // 2f. Mismatch + unlink failure -> #1151 aborts fail-closed without evicting X!
            let mut py_diff = py.clone();
            py_diff[0] ^= 0x80;
            store.inject_next_same_key_unlink_error_1151 = true;
            let ul_err = store
                .stream_park_seekable_byte_stream_with_checkpoints_and_purity(
                    mk_key(&y_toks),
                    y_toks.clone(),
                    250_000,
                    339_824,
                    &[],
                    true,
                    |off, dst| {
                        dst.copy_from_slice(&py_diff[off..off + dst.len()]);
                        Ok(())
                    },
                    |_| Ok(()),
                )
                .unwrap_err();
            assert!(ul_err.contains("#1151"));
            assert_eq!(store.evictions, 0);
            assert_eq!(store.budget_state().queued_write_bytes, 0);
            assert_eq!(
                store.entry_audit_meta_by_first_tok_1151(x_toks[0]).unwrap(),
                x_before
            );
            let _ = fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn red_green_1168_same_inode_in_place_mutation_during_compare_falls_back_and_restores_1163() {
        use std::io::{Seek, SeekFrom};

        // Exact `#1168` Gate 3 reproducer:
        // budget = 327,680 B, staging = 16,384 B, yield = 100 ms;
        // X and Y each have KV = 65,536 B + rec = 65,536 B (total = 131,072 B, all zeros), pure.
        // 3 conditions × 5 trials each:
        //   0: No mutation -> 5/5 verify-skip hit (0 chunks written), 5/5 restore OK
        //   1: Mutate file offset 24 (already-read region) to `1u8` + `sync_data` at `off >= 8,192`
        //      -> 0/5 verify-skip hit, 5/5 fallback write (8 chunks), 5/5 restore OK (clean zeros!)
        //   2: Mutate file offsets 24 and 126,976 to `1u8` + `sync_data` at `off >= 8,192`
        //      -> 0/5 verify-skip hit, 5/5 fallback write (8 chunks), 5/5 restore OK (clean zeros!)
        let kv_len = 65_536usize;
        let rec_len = 65_536usize;
        let total = kv_len + rec_len;
        let zeros = vec![0u8; total];
        let x_toks = vec![1001u32, 1002, 1003, 1004];
        let y_toks = vec![2001u32, 2002, 2003, 2004];
        let mut y_query = y_toks.clone();
        y_query.push(2005);

        let mk_key = |toks: &[u32]| {
            crate::sticky_slot::PromptParkKey::from_tokens_with_loop(
                "m1168", "nvfp4_b", toks, "", 1,
            )
        };

        for (case_name, mut_offsets) in [
            ("unchanged", &[][..]),
            ("mutate_off_24", &[24u64][..]),
            ("mutate_off_24_and_126976", &[24u64, 126_976u64][..]),
        ] {
            let mut hits = 0usize;
            let mut restores_ok = 0usize;
            for trial in 0..5usize {
                let dir = std::env::temp_dir().join(format!(
                    "leansonic_1168_{case_name}_{trial}_{}",
                    std::process::id()
                ));
                let _ = fs::remove_dir_all(&dir);
                let mut store =
                    StreamingDiskParkStore::open_checked(&dir, 327_680, 16_384, 100, true).unwrap();
                store.enable_same_key_verify_skip_1163 = true;

                // 1. Park X, then Y (all zeros, pure)
                store
                    .stream_park_seekable_byte_stream_with_checkpoints_and_purity(
                        mk_key(&x_toks),
                        x_toks.clone(),
                        kv_len,
                        rec_len,
                        &[],
                        true,
                        |off, dst| {
                            dst.copy_from_slice(&zeros[off..off + dst.len()]);
                            Ok(())
                        },
                        |_| Ok(()),
                    )
                    .unwrap();
                store
                    .stream_park_seekable_byte_stream_with_checkpoints_and_purity(
                        mk_key(&y_toks),
                        y_toks.clone(),
                        kv_len,
                        rec_len,
                        &[],
                        true,
                        |off, dst| {
                            dst.copy_from_slice(&zeros[off..off + dst.len()]);
                            Ok(())
                        },
                        |_| Ok(()),
                    )
                    .unwrap();

                let old_y_path = store
                    .entry_audit_meta_by_first_tok_1151(y_toks[0])
                    .unwrap()
                    .5;
                let mut injected = false;
                let receipt = store
                    .stream_park_seekable_byte_stream_with_checkpoints_and_purity(
                        mk_key(&y_toks),
                        y_toks.clone(),
                        kv_len,
                        rec_len,
                        &[],
                        true,
                        |off, dst| {
                            if !mut_offsets.is_empty() && !injected && off >= 8_192 {
                                injected = true;
                                let mut w = fs::OpenOptions::new()
                                    .write(true)
                                    .open(&old_y_path)
                                    .unwrap();
                                for &pos in mut_offsets {
                                    w.seek(SeekFrom::Start(pos)).unwrap();
                                    w.write_all(&[1u8]).unwrap();
                                }
                                w.sync_data().unwrap();
                            }
                            dst.copy_from_slice(&zeros[off..off + dst.len()]);
                            Ok(())
                        },
                        |_| Ok(()),
                    )
                    .unwrap();

                if !mut_offsets.is_empty() {
                    assert!(injected, "{case_name} trial {trial}: mutation must fire");
                }
                if store.same_key_verify_hits_1163 == 1 {
                    hits += 1;
                    assert_eq!(receipt.chunks_written, 0);
                } else {
                    assert_eq!(receipt.chunks_written, 8);
                    assert_eq!(store.same_key_reclaims_1151, 1);
                }

                // 3. Immediately restore Y + 1 token -> MUST succeed and match all-zero fresh Y!
                let restored = store
                    .restore_longest_prefix_respelled_matching(
                        "m1168",
                        "nvfp4_b",
                        &y_query,
                        "",
                        1,
                        None,
                        |_| true,
                    )
                    .unwrap();
                if let Some((reuse, snap, _eff)) = restored {
                    assert_eq!(reuse, y_toks.len());
                    assert_eq!(snap.kv_bytes.len(), kv_len);
                    assert_eq!(snap.recurrent_bytes.len(), rec_len);
                    assert!(
                        snap.kv_bytes.iter().all(|&b| b == 0),
                        "{case_name} trial {trial}: restored KV contained stale corrupted byte"
                    );
                    assert!(
                        snap.recurrent_bytes.iter().all(|&b| b == 0),
                        "{case_name} trial {trial}: restored rec contained stale corrupted byte"
                    );
                    restores_ok += 1;
                }
                let _ = fs::remove_dir_all(&dir);
            }

            if mut_offsets.is_empty() {
                assert_eq!(hits, 5, "{case_name}: unchanged must skip-reuse 5/5");
                assert_eq!(restores_ok, 5, "{case_name}: restore must succeed 5/5");
            } else {
                assert_eq!(
                    hits, 0,
                    "{case_name}: same-inode in-place mutation must NEVER skip-reuse (got {hits}/5)"
                );
                assert_eq!(
                    restores_ok, 5,
                    "{case_name}: fallback rewrite must restore fresh Y 5/5 (got {restores_ok}/5)"
                );
            }
        }
    }

    #[test]
    fn red_green_1174_no_watcher_fallback_writes_without_skip_and_restores_1163() {
        let kv_len = 65_536usize;
        let rec_len = 65_536usize;
        let total = kv_len + rec_len;
        let payload = vec![0x5Au8; total];
        let x_toks = vec![3001u32, 3002, 3003];
        let y_toks = vec![4001u32, 4002, 4003];
        let mut y_query = y_toks.clone();
        y_query.push(4004);
        let mk_key = |toks: &[u32]| {
            crate::sticky_slot::PromptParkKey::from_tokens_with_loop(
                "m1174", "nvfp4_b", toks, "", 1,
            )
        };
        let dir = std::env::temp_dir().join(format!("leansonic_1174_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut store =
            StreamingDiskParkStore::open_checked(&dir, 327_680, 16_384, 100, true).unwrap();
        store.enable_same_key_verify_skip_1163 = true;

        store
            .stream_park_seekable_byte_stream_with_checkpoints_and_purity(
                mk_key(&x_toks),
                x_toks.clone(),
                kv_len,
                rec_len,
                &[],
                true,
                |off, dst| {
                    dst.copy_from_slice(&payload[off..off + dst.len()]);
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();
        store
            .stream_park_seekable_byte_stream_with_checkpoints_and_purity(
                mk_key(&y_toks),
                y_toks.clone(),
                kv_len,
                rec_len,
                &[],
                true,
                |off, dst| {
                    dst.copy_from_slice(&payload[off..off + dst.len()]);
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();

        // Simulate unsupported OS / unavailable watcher -> MUST NOT skip write, MUST rewrite 8 chunks,
        // MUST preserve X, and MUST restore fresh Y cleanly!
        let x_before = store.entry_audit_meta_by_first_tok_1151(x_toks[0]).unwrap();
        store.inject_next_verify_skip_no_watcher_1174 = true;
        let rec = store
            .stream_park_seekable_byte_stream_with_checkpoints_and_purity(
                mk_key(&y_toks),
                y_toks.clone(),
                kv_len,
                rec_len,
                &[],
                true,
                |off, dst| {
                    dst.copy_from_slice(&payload[off..off + dst.len()]);
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();
        assert_eq!(rec.chunks_written, 8);
        assert_eq!(store.same_key_verify_hits_1163, 0);
        assert_eq!(store.same_key_verify_swaps_1163, 1);
        assert_eq!(store.same_key_reclaims_1151, 1);
        assert_eq!(store.evictions, 0);
        assert_eq!(
            store.entry_audit_meta_by_first_tok_1151(x_toks[0]).unwrap(),
            x_before
        );
        let (reuse, snap, _) = store
            .restore_longest_prefix_respelled_matching(
                "m1174",
                "nvfp4_b",
                &y_query,
                "",
                1,
                None,
                |_| true,
            )
            .unwrap()
            .expect("restored Y after no-watcher fallback");
        assert_eq!(reuse, y_toks.len());
        assert_eq!(snap.kv_bytes.len(), kv_len);
        assert_eq!(snap.recurrent_bytes.len(), rec_len);
        assert!(snap.kv_bytes.iter().all(|&b| b == 0x5A));
        assert!(snap.recurrent_bytes.iter().all(|&b| b == 0x5A));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn red_green_1173_parallel_pread_restore_exact_parity_boundaries_and_faults() {
        let dir = std::env::temp_dir().join(format!(
            "leansonic_1173_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&dir);

        // 1. Exhaustive boundary matrix: chunk strides (64, 256, 4096), threads (2, 3, 4),
        //    empty KV, empty rec, boundary -1 / 0 / +1, short tail across all 4 modes.
        let modes = [
            DiskRestorePipelineMode::PipelinedRead1Sha3,
            DiskRestorePipelineMode::ParallelPreadContig4T,
            DiskRestorePipelineMode::ParallelPreadInterleaved4T,
            DiskRestorePipelineMode::ParallelPreadContig4TStagingCopy,
        ];
        for stride in [64usize, 256, 4096] {
            let mut ev = StreamingDiskEvictor::open(&dir, stride, 50).unwrap();
            let cases: &[(usize, usize)] = &[
                (0, stride * 5 + 17),
                (stride * 5 + 17, 0),
                (stride * 3 - 1, stride * 2 + 13),
                (stride * 3, stride * 2 + 13),
                (stride * 3 + 1, stride * 2 + 13),
                (stride * 7 + 3, stride * 4 + 1),
            ];
            for (ci, &(kv_len, rec_len)) in cases.iter().enumerate() {
                let total = kv_len + rec_len;
                let payload: Vec<u8> = (0..total)
                    .map(|i| ((i.wrapping_mul(131) ^ (ci * 17)) & 0xFF) as u8)
                    .collect();
                let sid = (stride as u64) * 100 + ci as u64 + 1;
                ev.evict_stream_bytes(
                    sid,
                    payload.len(),
                    |off, dst| {
                        dst.copy_from_slice(&payload[off..off + dst.len()]);
                        Ok(())
                    },
                    |_| Ok(()),
                )
                .unwrap();

                ev.set_restore_pipeline_mode(DiskRestorePipelineMode::PostRead4T);
                let (ref_kv, ref_rec) = ev
                    .restore_stream_bytes_into_pair(sid, kv_len, rec_len)
                    .unwrap()
                    .expect("PostRead4T baseline restore");
                assert_eq!(ref_kv.as_slice(), &payload[..kv_len]);
                assert_eq!(ref_rec.as_slice(), &payload[kv_len..]);

                for threads in [2usize, 3, 4] {
                    ev.set_sha256_verify_threads(threads);
                    for &mode in &modes {
                        ev.set_restore_pipeline_mode(mode);
                        let (got_kv, got_rec) = ev
                            .restore_stream_bytes_into_pair(sid, kv_len, rec_len)
                            .unwrap()
                            .unwrap_or_else(|| {
                                panic!("restore failed: stride={stride} ci={ci} t={threads} mode={mode:?}")
                            });
                        assert_eq!(got_kv, ref_kv, "KV mismatch {mode:?} t={threads}");
                        assert_eq!(got_rec, ref_rec, "Rec mismatch {mode:?} t={threads}");
                    }
                }
            }
        }

        // 2. Corruption, truncation, trailing byte, and permit exhaustion controls.
        let stride = 256usize;
        let kv_len = stride * 3 + 19;
        let rec_len = stride * 2 + 7;
        let total = kv_len + rec_len;
        let payload: Vec<u8> = (0..total).map(|i| ((i * 7 + 3) & 0xFF) as u8).collect();
        static TEST_POOL_1173: AtomicUsize = AtomicUsize::new(0);
        let mut ev = StreamingDiskEvictor::open(&dir, stride, 50).unwrap();
        ev.permit_pool = &TEST_POOL_1173;
        ev.set_sha256_verify_threads(4);

        for (tag, mode) in [
            (901u64, DiskRestorePipelineMode::ParallelPreadContig4T),
            (902u64, DiskRestorePipelineMode::ParallelPreadInterleaved4T),
            (
                903u64,
                DiskRestorePipelineMode::ParallelPreadContig4TStagingCopy,
            ),
        ] {
            ev.set_restore_pipeline_mode(mode);
            ev.evict_stream_bytes(
                tag,
                payload.len(),
                |off, dst| {
                    dst.copy_from_slice(&payload[off..off + dst.len()]);
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();
            let path = ev.final_path(tag);
            let orig = fs::read(&path).unwrap();

            // 1-bit flip in KV, boundary, rec, and footer
            for flip_off in [24usize, 24 + kv_len - 1, 24 + kv_len, orig.len() - 1] {
                let mut bad = orig.clone();
                bad[flip_off] ^= 0x01;
                fs::write(&path, &bad).unwrap();
                assert!(
                    ev.restore_stream_bytes_into_pair(tag, kv_len, rec_len)
                        .unwrap()
                        .is_none(),
                    "1-bit corruption at {flip_off} MUST fail closed under {mode:?}"
                );
            }
            // Truncation (-1 B)
            fs::write(&path, &orig[..orig.len() - 1]).unwrap();
            assert!(ev
                .restore_stream_bytes_into_pair(tag, kv_len, rec_len)
                .unwrap()
                .is_none());
            // Trailing byte (+1 B)
            let mut ext = orig.clone();
            ext.push(0xAA);
            fs::write(&path, &ext).unwrap();
            assert!(ev
                .restore_stream_bytes_into_pair(tag, kv_len, rec_len)
                .unwrap()
                .is_none());

            // Restore valid file & verify permit exhaustion cleanly falls back without leak (`#1220`: isolated pool, 0ms flaky race!).
            fs::write(&path, &orig).unwrap();
            let held =
                Sha256WorkerPermit::try_acquire_in(ev.permit_pool, MAX_EXTRA_SHA256_VERIFY_WORKERS);
            assert_eq!(
                held.reserved, MAX_EXTRA_SHA256_VERIFY_WORKERS,
                "acquire all Sha256WorkerPermits for exhaustion test"
            );
            let (kv_fb, rec_fb) = ev
                .restore_stream_bytes_into_pair(tag, kv_len, rec_len)
                .unwrap()
                .expect("permit exhaustion fallback must still restore validly");
            assert_eq!(kv_fb.as_slice(), &payload[..kv_len]);
            assert_eq!(rec_fb.as_slice(), &payload[kv_len..]);
            drop(held);
            let check_perm =
                Sha256WorkerPermit::try_acquire_in(ev.permit_pool, MAX_EXTRA_SHA256_VERIFY_WORKERS);
            assert_eq!(
                check_perm.reserved, MAX_EXTRA_SHA256_VERIFY_WORKERS,
                "Sha256WorkerPermit must never leak under {mode:?}"
            );
            drop(check_perm);
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn red_green_1220_restore_session_header_length_overflow_fails_closed() {
        let dir = std::env::temp_dir().join(format!(
            "leansonic_1220_hdr_ovf_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&dir);
        let ev = StreamingDiskEvictor::open(&dir, 4096, 50).unwrap();
        let sid = 42u64;
        // Craft header where `24 + total_bytes + 64` wraps to `87 <= raw.len()` (88) in release!
        let mut crafted = vec![0u8; 88];
        crafted[0..8].copy_from_slice(EVICT_MAGIC);
        crafted[8..16].copy_from_slice(&sid.to_le_bytes());
        crafted[16..24].copy_from_slice(&u64::MAX.to_le_bytes());
        fs::write(ev.final_path(sid), &crafted).unwrap();
        let got = ev
            .restore_session(sid, 128)
            .expect("must not error on corrupt header");
        assert!(
            got.is_none(),
            "crafted overflowing header must return None without panic"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn red_green_1183_disk_restore_thp_inner_range_and_parity() {
        use crate::generated_low_ir::{nvme_thp_inner_len_1183_ir, nvme_thp_inner_start_1183_ir};
        let p2m = 2u64 * 1024 * 1024;
        // Disabled, empty, sub-2MiB, and overflow MUST return 0 (no-op).
        assert_eq!(nvme_thp_inner_len_1183_ir(false, p2m, 4 * p2m), 0);
        assert_eq!(nvme_thp_inner_len_1183_ir(true, p2m, 0), 0);
        assert_eq!(nvme_thp_inner_len_1183_ir(true, p2m + 16, p2m), 0);
        assert_eq!(nvme_thp_inner_len_1183_ir(true, u64::MAX - 10, 20), 0);
        assert_eq!(nvme_thp_inner_len_1183_ir(true, u64::MAX - 100, 10), 0);
        // Exact aligned and unaligned interior containment.
        assert_eq!(nvme_thp_inner_start_1183_ir(true, p2m, 2 * p2m), p2m);
        assert_eq!(nvme_thp_inner_len_1183_ir(true, p2m, 2 * p2m), 2 * p2m);
        assert_eq!(
            nvme_thp_inner_start_1183_ir(true, p2m + 16, 2 * p2m),
            2 * p2m
        );
        assert_eq!(nvme_thp_inner_len_1183_ir(true, p2m + 16, 2 * p2m), p2m);
        // Real DirectSplitRead byte-for-byte parity with THP hint toggled off vs on.
        let dir = std::env::temp_dir().join(format!("leansonic_1183_thp_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut ev = StreamingDiskEvictor::open_checked(&dir, 1024 * 1024, 50, true).expect("open");
        assert!(
            !ev.restore_thp_enabled(),
            "THP hint must default OFF (#1183)"
        );
        let kv_len = 5 * 1024 * 1024 + 17;
        let rec_len = 256 * 1024 + 3;
        let mut payload = vec![0u8; kv_len + rec_len];
        for (i, b) in payload.iter_mut().enumerate() {
            *b = ((i * 131 + 17) & 0xFF) as u8;
        }
        ev.evict_stream_bytes(
            1183,
            payload.len(),
            |off, dst| {
                dst.copy_from_slice(&payload[off..off + dst.len()]);
                Ok(())
            },
            |_| Ok(()),
        )
        .expect("evict");
        let (kv_off, rec_off) = ev
            .restore_stream_bytes_into_pair(1183, kv_len, rec_len)
            .expect("restore off")
            .expect("some off");
        ev.set_restore_thp_enabled(true);
        let (kv_on, rec_on) = ev
            .restore_stream_bytes_into_pair(1183, kv_len, rec_len)
            .expect("restore on")
            .expect("some on");
        assert_eq!(kv_off, &payload[..kv_len]);
        assert_eq!(rec_off, &payload[kv_len..]);
        assert_eq!(kv_off, kv_on);
        assert_eq!(rec_off, rec_on);
        let _ = fs::remove_dir_all(&dir);
    }

    /// Issue `#1426` (`Strata#11200` self-audit): Real Red->Green regression test verifying that
    /// parking an unchanged equal-length snapshot into RAM and calling `disk.drop_superseded(...)`
    /// NEVER unlinks the persistent NVMe `.evict.bin` entry or erases its `#1131` `reuse_count`,
    /// while strict extensions and genuine `<= 25%` tail rewrites (`0 < tail_diff <= e_len / 4`)
    /// continue to be reclaimed as before.
    #[test]
    fn red_green_1426_equal_len_nvme_snapshot_not_superseded() {
        use crate::generated_low_ir::is_superseded_tail_snapshot_966_ir;
        use crate::sticky_slot::PromptParkKey;

        // 1. Direct Lean 4 LowRustIR boundary checks
        assert!(
            !is_superseded_tail_snapshot_966_ir(true, 4096, 4096, 4096, 2048, true),
            "identical equal-length snapshot must NEVER be tail-superseded (#1426 / Strata#11200)"
        );
        // Strict extension still superseded
        assert!(is_superseded_tail_snapshot_966_ir(
            true, 4096, 4200, 4096, 2048, true
        ));
        // Genuine <=25% tail rewrite (`tail_diff = 512 > 0`) still superseded
        assert!(is_superseded_tail_snapshot_966_ir(
            true, 4096, 4096, 3584, 2048, true
        ));
        // >25% divergence still protected
        assert!(!is_superseded_tail_snapshot_966_ir(
            true, 4096, 4096, 2048, 2048, true
        ));

        // 2. End-to-end StreamingDiskParkStore test: park 4,096-token session with ckpt=2,048 on
        //    NVMe, bump reuse_count via restore, then call drop_superseded with identical tokens
        //    (simulating RAM park after NVMe restore) -> NVMe entry & reuse_count MUST survive!
        let dir =
            std::env::temp_dir().join(format!("leansonic_1426_strata11200_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut store =
            StreamingDiskParkStore::open_checked(&dir, 64 * 1024 * 1024, 8 * 1024, 100, true)
                .expect("open disk store");
        let tokens: Vec<u32> = (100u32..4196u32).collect();
        let key = PromptParkKey::from_tokens_with_loop("qwen4-test", "nvfp4", &tokens, "", 1);
        let kv_payload = vec![0xA5u8; 4096];
        let rec_payload = vec![0x5Au8; 1024];
        let mut combined = Vec::with_capacity(kv_payload.len() + rec_payload.len());
        combined.extend_from_slice(&kv_payload);
        combined.extend_from_slice(&rec_payload);
        let rcpt = store
            .stream_park_byte_stream_with_checkpoints(
                key.clone(),
                tokens.clone(),
                kv_payload.len(),
                rec_payload.len(),
                &[2048],
                |off, dst| {
                    dst.copy_from_slice(&combined[off..off + dst.len()]);
                    Ok(())
                },
                |_| Ok(()),
            )
            .expect("park");
        assert_eq!(rcpt.total_bytes, combined.len());
        assert_eq!(store.len(), 1);

        // Simulate RAM-park follow-up `drop_superseded` with identical equal-length tokens + ckpt
        let dropped = store.drop_superseded(&key, &tokens, &[2048]);
        assert_eq!(
            dropped, 0,
            "equal-length identical snapshot must NOT be dropped from NVMe (#1426)"
        );
        assert_eq!(store.len(), 1);

        // Simulate subsequent RAM eviction: full restore from NVMe MUST still succeed 100% intact!
        let mut query = tokens.clone();
        query.push(9999);
        let (rlen, snap, _) = store
            .restore_longest_prefix_respelled_matching(
                "qwen4-test",
                "nvfp4",
                &query,
                "",
                1,
                None,
                |_| true,
            )
            .expect("restore ok")
            .expect("NVMe snapshot must still exist after equal-len drop_superseded");
        assert_eq!(rlen, tokens.len());
        assert_eq!(snap.kv_bytes, kv_payload);
        assert_eq!(snap.recurrent_bytes, rec_payload);

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn red_green_1503_nvme_cache_and_evictor_enforce_private_0700_0600_modes() {
        use std::os::unix::fs::PermissionsExt;

        let base =
            std::env::temp_dir().join(format!("leansonic_1503_perms_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let cache_dir = base.join("nvme_cache");
        let evict_dir = base.join("stream_evict");

        // 1. NvmePrefixCache dirs, segment files, and manifest files must strip group/other (0o077).
        let mut cache = NvmePrefixCache::open_with_segment_size_opts(
            &cache_dir,
            4 * 1024 * 1024,
            64,
            4096,
            true,
        )
        .expect("open cache");
        let scope = PrefixCacheScope::new("m1503", "nvfp4", 1);
        let tokens: Vec<u32> = (0..128).collect();
        let kv = vec![0xABu8; 5000];
        let rec = vec![0xCDu8; 512];
        cache
            .store_prefix(&scope, &tokens, &kv, &rec)
            .expect("store");
        let _ = cache
            .restore_longest_prefix(&scope, &tokens)
            .expect("restore");

        for d in [
            &cache_dir,
            &cache_dir.join("segments"),
            &cache_dir.join("manifests"),
        ] {
            let mode = fs::metadata(d).unwrap().permissions().mode() & 0o777;
            assert_eq!(
                mode & 0o077,
                0,
                "directory {} leaked group/other bits: mode={mode:04o}",
                d.display()
            );
            assert_eq!(
                mode,
                0o700,
                "expected 0700 for {}, got {mode:04o}",
                d.display()
            );
        }
        for sub in [cache_dir.join("segments"), cache_dir.join("manifests")] {
            let entries: Vec<_> = fs::read_dir(&sub)
                .unwrap()
                .map(|e| e.unwrap().path())
                .collect();
            assert!(!entries.is_empty());
            for p in entries {
                let mode = fs::metadata(&p).unwrap().permissions().mode() & 0o777;
                assert_eq!(
                    mode & 0o077,
                    0,
                    "file {} leaked group/other bits: mode={mode:04o}",
                    p.display()
                );
                assert_eq!(
                    mode,
                    0o600,
                    "expected 0600 for {}, got {mode:04o}",
                    p.display()
                );
            }
        }

        // 2. StreamingDiskEvictor dir and `.evict.bin` file must strip group/other (0o077).
        let mut ev = StreamingDiskEvictor::open_checked(&evict_dir, 64 * 1024, 50, true)
            .expect("open evictor");
        let payload = vec![0x42u8; 4096];
        let _ = ev
            .evict_stream_bytes(
                7,
                payload.len(),
                |off, dst| {
                    dst.copy_from_slice(&payload[off..off + dst.len()]);
                    Ok(())
                },
                |_| Ok(()),
            )
            .expect("evict");

        let ev_dir_mode = fs::metadata(&evict_dir).unwrap().permissions().mode() & 0o777;
        assert_eq!(
            ev_dir_mode & 0o077,
            0,
            "evictor dir leaked group/other bits: mode={ev_dir_mode:04o}"
        );
        assert_eq!(ev_dir_mode, 0o700);

        let ev_file = ev.final_path(7);
        let ev_file_mode = fs::metadata(&ev_file).unwrap().permissions().mode() & 0o777;
        assert_eq!(
            ev_file_mode & 0o077,
            0,
            "evict file leaked group/other bits: mode={ev_file_mode:04o}"
        );
        assert_eq!(ev_file_mode, 0o600);

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn red_green_1503_integrated_gpu_auto_park_routing_and_discrete_parity() {
        use crate::sticky_slot::{
            decide_prompt_park_route, decide_prompt_park_route_for_device, PromptParkFit,
            PromptParkMode, PromptParkRoute,
        };

        // 1. Integrated GPU (`sm_121`): `Auto` NEVER selects `RamImage`, routes directly to
        //    `StreamDisk` when NVMe evictor exists and `Drop` otherwise.
        for fit in [
            PromptParkFit::FitsNow,
            PromptParkFit::FitsAfterEviction,
            PromptParkFit::ExceedsTotalBudget,
        ] {
            assert_eq!(
                decide_prompt_park_route_for_device(PromptParkMode::Auto, fit, true, true),
                PromptParkRoute::StreamDisk,
                "integrated Auto+disk must bypass RamImage to StreamDisk for {fit:?}"
            );
            assert_eq!(
                decide_prompt_park_route_for_device(PromptParkMode::Auto, fit, false, true),
                PromptParkRoute::Drop,
                "integrated Auto without disk must Drop instead of same-pool D2H for {fit:?}"
            );
        }

        // 2. Explicit `Image` override remains respected even on integrated GPU.
        assert_eq!(
            decide_prompt_park_route_for_device(
                PromptParkMode::Image,
                PromptParkFit::FitsNow,
                true,
                true
            ),
            PromptParkRoute::RamImage
        );

        // 3. Discrete GPU (`is_integrated_gpu = false`): 100% parity with legacy `decide_prompt_park_route`.
        for mode in [
            PromptParkMode::Auto,
            PromptParkMode::Stream,
            PromptParkMode::Image,
        ] {
            for fit in [
                PromptParkFit::FitsNow,
                PromptParkFit::FitsAfterEviction,
                PromptParkFit::ExceedsTotalBudget,
            ] {
                for has_disk in [false, true] {
                    assert_eq!(
                        decide_prompt_park_route_for_device(mode, fit, has_disk, false),
                        decide_prompt_park_route(mode, fit, has_disk)
                    );
                }
            }
        }
    }
}
