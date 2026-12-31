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

pub mod park_store;
pub use park_store::*;
pub mod streaming_evictor;
pub use streaming_evictor::*;

#[cfg(test)]
mod streaming_evict_tests;
