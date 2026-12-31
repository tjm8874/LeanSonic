use super::*;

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
pub(crate) fn advise_hugepage_inner_1183(buf: &mut [u8], enabled: bool) -> bool {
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
pub(crate) fn advise_hugepage_inner_1183(_buf: &mut [u8], _enabled: bool) -> bool {
    false
}

#[cfg(target_os = "linux")]
pub(crate) fn evict_fadvise_dontneed(file: &fs::File, offset: u64, len: usize) {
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
pub(crate) fn evict_fadvise_dontneed(_file: &fs::File, _offset: u64, _len: usize) {}

/// Kernel-enforced non-blocking inode mutation watcher (`#1168`, `#1174`).
///
/// Proves that ZERO VFS mutations (`write`, `pwrite`, `ftruncate`, `chmod`, `unlink`, `rename`)
/// occurred on the pinned `.evict.bin` inode across the entire `#1163` verify-skip read window,
/// completely independent of coarse filesystem `mtime`/`ctime` clock granularity (e.g. Linux
/// `CLOCK_REALTIME_COARSE` 4 ms ticks). On targets other than Linux/macOS, `#1174` compiles a
/// dedicated fail-closed fallback stub that never commits zero-write reuse.
#[cfg(any(target_os = "linux", target_os = "macos"))]
pub(crate) struct InodeMutationWatcher1168 {
    pub(crate) watch_fd: core::ffi::c_int,
}

#[cfg(target_os = "linux")]
impl InodeMutationWatcher1168 {
    pub(crate) fn arm_before_open(path: &Path) -> Option<Self> {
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

    pub(crate) fn is_unmodified(&self) -> bool {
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
    pub(crate) fn arm_fd(file: &fs::File) -> Option<Self> {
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

    pub(crate) fn is_unmodified(&self) -> bool {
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
pub(crate) fn verify_skip_no_watcher_fallback_1174(elapsed_ms: f64) -> VerifySkipOutcome1163 {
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

/// Process-wide extra SHA-256 verification worker counter (`swa_rewind_and_nvme_worker_sound_1694`).
pub(crate) static ACTIVE_SHA256_VERIFY_WORKERS: AtomicUsize = AtomicUsize::new(0);

/// RAII permit guard capping process-wide extra SHA-256 verify threads to `<= 3` (`#878`).
pub(crate) struct Sha256WorkerPermit {
    pub(crate) pool: &'static AtomicUsize,
    pub(crate) reserved: usize,
}

impl Sha256WorkerPermit {
    pub(crate) fn try_acquire_in(pool: &'static AtomicUsize, wanted: usize) -> Self {
        let cap = wanted.min(MAX_EXTRA_SHA256_VERIFY_WORKERS);
        let mut got = 0usize;
        for _ in 0..cap {
            let res = pool.fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                if crate::generated_low_ir::nvme_verify_worker_can_acquire_1694_ir(
                    cur as u64,
                    MAX_EXTRA_SHA256_VERIFY_WORKERS as u64,
                ) {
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
    pub(crate) fn try_acquire_if_idle_in(pool: &'static AtomicUsize) -> Self {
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
    pub(crate) dir: PathBuf,
    pub(crate) staging_bytes: usize,
    pub(crate) yield_interval_ms: u64,
    pub(crate) sha256_backend: Sha256Backend,
    pub(crate) sha256_verify_threads: usize,
    pub(crate) pipeline_mode: DiskRestorePipelineMode,
    pub(crate) evict_overlap_mode: DiskEvictOverlapMode,
    pub(crate) restore_thp_1183: bool,
    pub(crate) states: HashMap<u64, StreamingEvictState>,
    pub(crate) staging: Vec<u8>,
    pub(crate) last_evict_timings: StreamingEvictTimings,
    pub(crate) last_restore_timings: Cell<StreamingRestoreTimings>,
    pub(crate) permit_pool: &'static AtomicUsize,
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

    pub(crate) fn final_path(&self, session_id: u64) -> PathBuf {
        self.dir.join(format!("sess_{session_id:016x}.evict.bin"))
    }

    pub(crate) fn tmp_path(&self, session_id: u64) -> PathBuf {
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
