//! Tiered GPU VRAM & Host Pinned/Locked RAM storage + GPU-native gather for the Qwen3.8 Engram
//! (Layer-1 PLE 3-gram tables, `320M` rows × `160` dims across `128` shards, ~27.5–29.8 GiB).
//!
//! Priority hierarchy (#298, eliminating SSD page-fault fallback on >= 36–64 GiB RAM hosts):
//! 1. **GPU VRAM (`EngramBytes::Vram`)**: All shard scale/bias dictionaries + metadata permanently
//!    reside in VRAM, plus as many full Engram shards as fit after reserving headroom for KV/MTP.
//! 2. **Host Pinned / Locked RAM (`EngramBytes::Pinned`)**: Remaining shards are copied once in
//!    parallel into CUDA page-locked, device-mapped host memory (`CU_MEMHOSTALLOC_DEVICEMAP`, with
//!    best-effort POSIX `mlock`) so `q38_engram_gather_gpu` fetches compressed ~92.5 B/head rows
//!    directly over PCIe (~1.48 KiB/tok vs 10.24 KiB/tok FP32, `0 B` for VRAM shards) with zero
//!    host CPU decompression and zero `ctx.sync_compute()` stalls during chunked prefill.
//! 3. **Host Resident (`EngramBytes::Owned`) / File Mapping (`EngramBytes::Mapped`)**: Graceful
//!    fallbacks when explicitly requested or on memory-constrained hosts.
//!
//! Side-stream (`ple_stream`) Layer-0 asynchronous fork-join overlap inspired by
//! Basalt (<https://github.com/jesdga95/basalt>, MIT) and
//! Strata (<https://github.com/Niko1221/Strata>, MIT).

use core::ffi::c_void;
use std::ffi::CString;
use std::path::PathBuf;
use std::sync::Arc;

use crate::cuda_ffi::{
    check_cu, compile_cuda_to_ptx_nvrtc, CUdeviceptr, CUevent, CUfunction, CUlaunchAttribute,
    CUlaunchConfig, CUmodule, CUstream, CudaContextHandle, DeviceBuf, PinnedHostBuf,
    CU_EVENT_DISABLE_TIMING, CU_STREAM_NON_BLOCKING,
};
use crate::safetensors::{MappedTensorRange, ShardedSafeTensors};

const CUDA_HEADER_SRC: &str = include_str!("../../../../../kernels/include/leansonic_verified.cuh");

/// Default OS RAM safety floor (`6 GiB`) kept free when choosing `Pinned`/`Resident` under `auto`,
/// preventing SSD `mmap` fallback on 64 GB DDR5 workstations (`LEANSONIC_Q38_ENGRAM_HEADROOM_GIB`).
pub(crate) const AUTO_HEADROOM_DEFAULT: usize =
    crate::generated_spec::ENGRAM_AUTO_HEADROOM_DEFAULT_SSOT;

/// Default GPU VRAM reserve (`3,584 MiB`) preserved for MTP drafter, batch workspaces, and elastic
/// 16K+ QSA KV growth when placing Engram shards into leftover VRAM (`LEANSONIC_Q38_ENGRAM_VRAM_RESERVE_MIB`).
pub(crate) const AUTO_VRAM_RESERVE_DEFAULT: usize =
    crate::generated_spec::ENGRAM_AUTO_VRAM_RESERVE_DEFAULT_SSOT;

/// Number of asynchronous host-to-device batch trigram ring slots (`256 × 64 × 16 B = 256 KiB`,
/// covering `16,384` continuous prefill tokens without a single `ctx.sync_compute()` stall).
pub(crate) const PLE_BATCH_RING_SLOTS: usize =
    crate::generated_spec::ENGRAM_PLE_BATCH_RING_SLOTS_SSOT;

/// 2 MiB Transparent Huge Page size (`2,097,152 B`, Issue #397; matches Lean `thpPageBytes`).
pub const THP_PAGE_BYTES: usize = crate::generated_spec::ENGRAM_THP_PAGE_BYTES_SSOT;

/// Rounds `len` up to a 2 MiB THP boundary (`round_up_2m(n) >= n && round_up_2m(n) % 2MiB == 0`;
/// delegated to Lean 4 `LowRustIR::ple_thp_align_up_1296_ir`).
#[inline]
pub const fn round_up_2m(len: usize) -> usize {
    crate::generated_low_ir::ple_thp_align_up_1296_ir(len as u64) as usize
}

#[cfg(unix)]
unsafe extern "C" {
    fn mlock(addr: *const c_void, len: usize) -> core::ffi::c_int;
    fn munlock(addr: *const c_void, len: usize) -> core::ffi::c_int;
    fn munmap(addr: *mut c_void, len: usize) -> core::ffi::c_int;
}

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn mmap(
        addr: *mut c_void,
        len: usize,
        prot: core::ffi::c_int,
        flags: core::ffi::c_int,
        fd: core::ffi::c_int,
        offset: i64,
    ) -> *mut c_void;
    fn madvise(addr: *mut c_void, len: usize, advice: core::ffi::c_int) -> core::ffi::c_int;
}

#[cfg(target_os = "linux")]
const PROT_READ_WRITE: core::ffi::c_int = crate::generated_spec::POSIX_PROT_READ_WRITE_1615_SSOT;
#[cfg(target_os = "linux")]
const MAP_PRIVATE_ANON: core::ffi::c_int = crate::generated_spec::POSIX_MAP_PRIVATE_ANON_1615_SSOT;
#[cfg(target_os = "linux")]
const MADV_HUGEPAGE: core::ffi::c_int = crate::generated_spec::POSIX_MADV_HUGEPAGE_1615_SSOT;

const CU_MEMHOSTREGISTER_PORTABLE: core::ffi::c_uint =
    crate::generated_spec::CU_MEMHOSTREGISTER_PORTABLE_1615_SSOT;
const CU_MEMHOSTREGISTER_DEVICEMAP: core::ffi::c_uint =
    crate::generated_spec::CU_MEMHOSTREGISTER_DEVICEMAP_1615_SSOT;

#[inline]
fn thp_env_enabled() -> bool {
    !matches!(
        std::env::var("LEANSONIC_Q38_ENGRAM_THP")
            .ok()
            .as_deref()
            .map(str::trim),
        Some("0" | "false" | "off" | "no")
    )
}

#[cfg(unix)]
#[inline]
fn try_mlock(ptr: *const u8, len: usize) -> bool {
    if ptr.is_null() || len == 0 {
        return false;
    }
    (unsafe { mlock(ptr.cast::<c_void>(), len) }) == 0
}

#[cfg(not(unix))]
#[inline]
fn try_mlock(_ptr: *const u8, _len: usize) -> bool {
    false
}

#[cfg(unix)]
#[inline]
fn try_munlock(ptr: *const u8, len: usize) {
    if !ptr.is_null() && len > 0 {
        unsafe {
            let _ = munlock(ptr.cast::<c_void>(), len);
        }
    }
}

#[cfg(not(unix))]
#[inline]
fn try_munlock(_ptr: *const u8, _len: usize) {}

/// 2 MiB-aligned anonymous THP-staged host buffer (Issue #397).
///
/// Enforces the Lean-verified 4-stage lifecycle (`thp_lifecycle_order_valid`):
/// `Alloc (2 MiB aligned anonymous mmap)` -> `AdviseHuge (MADV_HUGEPAGE)` ->
/// `Populate (first-touch copy)` -> `Lock (best-effort mlock + optional CUDA DEVICEMAP)`.
/// Safely falls back to a standard heap `Box<[u8]>` on non-Linux or if `mmap` fails.
pub struct ThpAnonBuf {
    raw_ptr: *mut u8,
    raw_len: usize,
    aligned_ptr: *mut u8,
    aligned_len: usize,
    data_len: usize,
    fallback: Option<Box<[u8]>>,
    thp_advised: bool,
    locked: bool,
    cuda_ctx: Option<Arc<CudaContextHandle>>,
    dev_ptr: Option<CUdeviceptr>,
}

unsafe impl Send for ThpAnonBuf {}
unsafe impl Sync for ThpAnonBuf {}

impl ThpAnonBuf {
    /// Stage 1 + Stage 2: Allocates 2 MiB-aligned anonymous memory and applies `MADV_HUGEPAGE`
    /// BEFORE any page is touched (`thp_lifecycle_order_valid`).
    pub fn alloc_uninit(data_len: usize) -> Self {
        #[cfg(target_os = "linux")]
        {
            if data_len > 0 && thp_env_enabled() {
                let aligned_len = round_up_2m(data_len);
                let raw_len = aligned_len + THP_PAGE_BYTES;
                let raw = unsafe {
                    mmap(
                        core::ptr::null_mut(),
                        raw_len,
                        PROT_READ_WRITE,
                        MAP_PRIVATE_ANON,
                        -1,
                        0,
                    )
                };
                if !raw.is_null() && raw != (!0usize as *mut c_void) {
                    let raw_addr = raw as usize;
                    let aligned_addr = (raw_addr + THP_PAGE_BYTES - 1) & !(THP_PAGE_BYTES - 1);
                    let aligned_ptr = aligned_addr as *mut u8;
                    // Stage 2: MADV_HUGEPAGE strictly BEFORE first-touch copy and mlock!
                    let thp_advised = unsafe {
                        madvise(aligned_ptr.cast::<c_void>(), aligned_len, MADV_HUGEPAGE) == 0
                    };
                    return Self {
                        raw_ptr: raw.cast::<u8>(),
                        raw_len,
                        aligned_ptr,
                        aligned_len,
                        data_len,
                        fallback: None,
                        thp_advised,
                        locked: false,
                        cuda_ctx: None,
                        dev_ptr: None,
                    };
                }
            }
        }
        let mut v = vec![0u8; data_len].into_boxed_slice();
        let ptr = v.as_mut_ptr();
        Self {
            raw_ptr: core::ptr::null_mut(),
            raw_len: 0,
            aligned_ptr: ptr,
            aligned_len: data_len,
            data_len,
            fallback: Some(v),
            thp_advised: false,
            locked: false,
            cuda_ctx: None,
            dev_ptr: None,
        }
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        if let Some(ref b) = self.fallback {
            b
        } else {
            unsafe { core::slice::from_raw_parts(self.aligned_ptr, self.data_len) }
        }
    }

    #[inline]
    pub fn as_mut_ptr(&self) -> *mut u8 {
        self.aligned_ptr
    }

    #[inline]
    pub fn is_thp_advised(&self) -> bool {
        self.thp_advised
    }

    #[inline]
    pub fn dev_ptr(&self) -> Option<CUdeviceptr> {
        self.dev_ptr
    }

    /// Stage 4a: Best-effort `mlock` AFTER first-touch copy (`thp_lifecycle_order_valid`).
    pub fn lock_pages(&mut self) {
        if self.data_len > 0 && !self.locked {
            self.locked = try_mlock(self.aligned_ptr, self.aligned_len.max(self.data_len));
        }
    }

    /// Stage 4b: Registers the already-populated THP anonymous region with CUDA `DEVICEMAP`
    /// so Blackwell kernels read 2 MiB THP host memory directly over PCIe with 512× fewer PTEs.
    pub fn register_cuda_devicemap(&mut self, ctx: &Arc<CudaContextHandle>) -> Result<(), String> {
        if self.data_len == 0 {
            return Err("zero-length THP buffer".into());
        }
        let Some(reg_fn) = ctx.api.cuMemHostRegister_v2 else {
            return Err("cuMemHostRegister_v2 unavailable".into());
        };
        let _ = ctx.bind_current();
        let reg_len = self.aligned_len.max(self.data_len);
        let rc = unsafe {
            reg_fn(
                self.aligned_ptr.cast::<c_void>(),
                reg_len,
                CU_MEMHOSTREGISTER_PORTABLE | CU_MEMHOSTREGISTER_DEVICEMAP,
            )
        };
        if rc != 0 {
            return Err(format!("cuMemHostRegister_v2 failed (rc={rc})"));
        }
        let mut dptr: CUdeviceptr = 0;
        let rc_dp = unsafe {
            (ctx.api.cuMemHostGetDevicePointer_v2)(&mut dptr, self.aligned_ptr.cast::<c_void>(), 0)
        };
        if rc_dp != 0 {
            if let Some(unreg_fn) = ctx.api.cuMemHostUnregister {
                unsafe {
                    let _ = unreg_fn(self.aligned_ptr.cast::<c_void>());
                }
            }
            return Err(format!("cuMemHostGetDevicePointer_v2 failed (rc={rc_dp})"));
        }
        self.cuda_ctx = Some(Arc::clone(ctx));
        self.dev_ptr = Some(dptr);
        Ok(())
    }

    /// Convenience 4-stage builder: `Alloc -> AdviseHuge -> Populate -> Lock`.
    pub fn from_slice(src: &[u8]) -> Self {
        let mut buf = Self::alloc_uninit(src.len());
        if !src.is_empty() {
            unsafe {
                core::ptr::copy_nonoverlapping(src.as_ptr(), buf.aligned_ptr, src.len());
            }
        }
        buf.lock_pages();
        buf
    }
}

impl Drop for ThpAnonBuf {
    fn drop(&mut self) {
        if let (Some(ctx), Some(_)) = (self.cuda_ctx.as_ref(), self.dev_ptr) {
            if let Some(unreg_fn) = ctx.api.cuMemHostUnregister {
                unsafe {
                    let _ = unreg_fn(self.aligned_ptr.cast::<c_void>());
                }
            }
        }
        if self.locked {
            try_munlock(self.aligned_ptr, self.aligned_len.max(self.data_len));
        }
        #[cfg(unix)]
        if !self.raw_ptr.is_null() && self.raw_len > 0 {
            unsafe {
                let _ = munmap(self.raw_ptr.cast::<c_void>(), self.raw_len);
            }
        }
    }
}

/// Owned host byte slice backed by 2 MiB THP anonymous staging + best-effort `mlock`.
pub(crate) struct LockedBox {
    inner: ThpAnonBuf,
}

impl LockedBox {
    fn from_slice(src: &[u8]) -> Self {
        Self {
            inner: ThpAnonBuf::from_slice(src),
        }
    }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        self.inner.as_slice()
    }
}

/// One Engram tensor plane: file-mapped, THP owned/locked RAM, CUDA Pinned `DEVICEMAP` RAM,
/// THP-staged CUDA Pinned `DEVICEMAP` RAM, or GPU VRAM.
pub(crate) enum EngramBytes {
    Mapped(MappedTensorRange),
    Owned(LockedBox),
    Pinned(PinnedHostBuf),
    PinnedThp(ThpAnonBuf),
    Vram {
        dev: DeviceBuf,
        range: MappedTensorRange,
    },
}

impl EngramBytes {
    pub(crate) fn get<'a>(&'a self, st: &'a ShardedSafeTensors) -> &'a [u8] {
        match self {
            Self::Mapped(range) | Self::Vram { range, .. } => st.bytes_at(range),
            Self::Owned(locked) => locked.as_slice(),
            Self::Pinned(buf) => unsafe { core::slice::from_raw_parts(buf.host_ptr, buf.byte_len) },
            Self::PinnedThp(buf) => buf.as_slice(),
        }
    }

    #[inline]
    pub(crate) fn dev_ptr(&self) -> Option<CUdeviceptr> {
        match self {
            Self::Vram { dev, .. } => Some(dev.ptr),
            Self::Pinned(buf) => Some(buf.dev_ptr),
            Self::PinnedThp(buf) => buf.dev_ptr(),
            Self::Mapped(_) | Self::Owned(_) => None,
        }
    }

    #[inline]
    pub(crate) fn is_vram(&self) -> bool {
        matches!(self, Self::Vram { .. })
    }

    #[inline]
    pub(crate) fn is_pinned(&self) -> bool {
        matches!(self, Self::Pinned(_) | Self::PinnedThp(_))
    }

    #[inline]
    pub(crate) fn is_thp_advised(&self) -> bool {
        match self {
            Self::PinnedThp(buf) => buf.is_thp_advised(),
            Self::Owned(locked) => locked.inner.is_thp_advised(),
            _ => false,
        }
    }

    /// Demotes a VRAM-resident Engram plane into CUDA Pinned `DEVICEMAP` host memory so elastic
    /// long-context QSA KV expansion reclaims VRAM before evicting hot `1.4 GiB` MoE layers.
    pub(crate) fn demote_vram_to_pinned(
        &mut self,
        ctx: &Arc<CudaContextHandle>,
        st: &ShardedSafeTensors,
    ) -> Result<bool, String> {
        let Self::Vram { range, .. } = self else {
            return Ok(false);
        };
        let src = st.bytes_at(range);
        let pinned = PinnedHostBuf::from_bytes(ctx, src)?;
        let _ = try_mlock(pinned.host_ptr, pinned.byte_len);
        // Dropping `Self::Vram` releases `DeviceBuf` immediately via `cuMemFree_v2`.
        *self = Self::Pinned(pinned);
        Ok(true)
    }
}

/// Target placement policy (`LEANSONIC_Q38_ENGRAM=auto|vram|pinned|resident|mmap|direct`, default `auto`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EngramPolicy {
    Vram,
    Pinned,
    Resident,
    Mapped,
    /// Bounded Direct-I/O LRU row cache (`256 MiB` default, Issue #390) preventing OS page-cache
    /// thrashing on `<= 32 GiB` low-RAM hosts.
    DirectIo,
}

/// Default bounded Direct-I/O LRU row cache budget (`256 MiB`, Issue #390, Lean 4 SSOT).
pub const DIRECT_IO_CACHE_DEFAULT_BYTES: usize =
    crate::generated_spec::ENGRAM_DIRECT_IO_CACHE_DEFAULT_BYTES_SSOT;

impl EngramPolicy {
    pub(crate) fn parse_headroom_bytes(headroom_gib_env: Option<&str>) -> usize {
        headroom_gib_env
            .and_then(|s| s.trim().parse::<usize>().ok())
            .map(|gib| gib << 30)
            .unwrap_or(AUTO_HEADROOM_DEFAULT)
    }

    pub(crate) fn parse_vram_reserve_bytes(reserve_mib_env: Option<&str>) -> usize {
        reserve_mib_env
            .and_then(|s| s.trim().parse::<usize>().ok())
            .map(|mib| mib << 20)
            .unwrap_or(AUTO_VRAM_RESERVE_DEFAULT)
    }

    /// Tiered placement selector prioritizing Pinned Host RAM (`0/128 VRAM + 128/128 HostPinned`)
    /// so GPU VRAM stays wide open for KV cache, MTP drafter, and wide prefill chunks; falls back
    /// to GPU VRAM if host RAM is smaller than Engram but VRAM can hold it, or `mmap` otherwise.
    /// Explicit `LEANSONIC_Q38_ENGRAM=vram` opts into VRAM placement.
    pub(crate) fn choose_tiered(
        env: Option<&str>,
        headroom_bytes: usize,
        engram_bytes: usize,
        free_vram_bytes: usize,
        vram_reserve_bytes: usize,
        mem_available: usize,
    ) -> Self {
        match env.map(str::trim) {
            Some("vram") => Self::Vram,
            Some("pinned") => Self::Pinned,
            Some("resident") => Self::Resident,
            Some("mmap") => Self::Mapped,
            Some("direct") => Self::DirectIo,
            _ => match crate::generated_low_ir::engram_policy_select_auto_1296_ir(
                mem_available as u64,
                headroom_bytes as u64,
                engram_bytes as u64,
                free_vram_bytes as u64,
                vram_reserve_bytes as u64,
            ) {
                2 => Self::Pinned,
                1 => Self::Vram,
                _ => Self::Mapped,
            },
        }
    }

    /// Host-only shorthand (`free_vram = 0`) using [`AUTO_HEADROOM_DEFAULT`] (`6 GiB`).
    #[cfg(test)]
    pub(crate) fn choose(env: Option<&str>, engram_bytes: usize, mem_available: usize) -> Self {
        Self::choose_tiered(
            env,
            AUTO_HEADROOM_DEFAULT,
            engram_bytes,
            0,
            AUTO_VRAM_RESERVE_DEFAULT,
            mem_available,
        )
    }
}

/// Copies mapped entries into owned + best-effort `mlock` memory across `threads` workers.
pub(crate) fn make_resident(
    st: &ShardedSafeTensors,
    entries: &mut [&mut EngramBytes],
    threads: usize,
) {
    let threads = threads.max(1);
    let mut rest: &mut [&mut EngramBytes] = entries;
    while !rest.is_empty() {
        let n = threads.min(rest.len());
        let (batch, tail) = rest.split_at_mut(n);
        std::thread::scope(|scope| {
            for e in batch.iter_mut() {
                scope.spawn(move || {
                    if let EngramBytes::Mapped(range) = &**e {
                        **e = EngramBytes::Owned(LockedBox::from_slice(st.bytes_at(range)));
                    }
                });
            }
        });
        rest = tail;
    }
}

/// Copies mapped entries into 2 MiB THP-staged CUDA `DEVICEMAP` buffers (Issue #397) in parallel
/// across `threads` workers:
///   1. `Alloc`: 2 MiB-aligned anonymous `mmap` (`MAP_PRIVATE | MAP_ANONYMOUS`)
///   2. `AdviseHuge`: `madvise(MADV_HUGEPAGE)` strictly BEFORE first-touch copy
///   3. `Populate`: parallel copy across `threads` workers (first-touch 2 MiB THP materialization)
///   4. `Lock`: best-effort `mlock` + `cuMemHostRegister_v2(PORTABLE | DEVICEMAP)`
///
/// Gracefully falls back to `PinnedHostBuf::alloc_uninit` or `Owned` if THP / registration fails.
pub(crate) fn make_pinned(
    ctx: &Arc<CudaContextHandle>,
    st: &ShardedSafeTensors,
    entries: &mut [&mut EngramBytes],
    threads: usize,
) {
    let threads = threads.max(1);
    let use_thp =
        cfg!(target_os = "linux") && thp_env_enabled() && ctx.api.cuMemHostRegister_v2.is_some();

    if use_thp {
        let mut thp_jobs: Vec<(usize, usize, MappedTensorRange)> =
            Vec::with_capacity(entries.len());
        let mut reg_fallback_indices: Vec<usize> = Vec::new();

        // Stage 1 + Stage 2: Allocate 2 MiB-aligned anonymous buffers + `MADV_HUGEPAGE`
        for (idx, entry) in entries.iter_mut().enumerate() {
            let EngramBytes::Mapped(range) = &**entry else {
                continue;
            };
            let range_copy = range.clone();
            let byte_len = st.bytes_at(&range_copy).len();
            let buf = ThpAnonBuf::alloc_uninit(byte_len);
            let addr = buf.as_mut_ptr() as usize;
            **entry = EngramBytes::PinnedThp(buf);
            thp_jobs.push((idx, addr, range_copy));
        }

        // Stage 3: Parallel first-touch copy -> materializes 2 MiB `AnonHugePages`
        let mut rest = thp_jobs.as_mut_slice();
        while !rest.is_empty() {
            let n = threads.min(rest.len());
            let (batch, tail) = rest.split_at_mut(n);
            std::thread::scope(|scope| {
                for job in batch.iter_mut() {
                    let dst_addr = job.1;
                    let range_ref = &job.2;
                    scope.spawn(move || {
                        let src = st.bytes_at(range_ref);
                        let dst_ptr = dst_addr as *mut u8;
                        if !src.is_empty() {
                            unsafe {
                                core::ptr::copy_nonoverlapping(src.as_ptr(), dst_ptr, src.len());
                            }
                        }
                    });
                }
            });
            rest = tail;
        }

        // Stage 4: Best-effort `mlock` + CUDA `DEVICEMAP` registration
        for (idx, _, range_copy) in thp_jobs {
            if let EngramBytes::PinnedThp(ref mut buf) = *entries[idx] {
                buf.lock_pages();
                if buf.register_cuda_devicemap(ctx).is_err() {
                    *entries[idx] = EngramBytes::Mapped(range_copy);
                    reg_fallback_indices.push(idx);
                }
            }
        }

        if reg_fallback_indices.is_empty() {
            return;
        }
    }

    let mut jobs: Vec<(usize, MappedTensorRange)> = Vec::with_capacity(entries.len());
    let mut fallback_indices: Vec<usize> = Vec::new();

    for (idx, entry) in entries.iter_mut().enumerate() {
        let EngramBytes::Mapped(range) = &**entry else {
            continue;
        };
        let range_copy = range.clone();
        let byte_len = st.bytes_at(&range_copy).len();
        match PinnedHostBuf::alloc_uninit(ctx, byte_len) {
            Ok(buf) => {
                let addr = buf.host_ptr as usize;
                **entry = EngramBytes::Pinned(buf);
                jobs.push((addr, range_copy));
            }
            Err(_) => {
                fallback_indices.push(idx);
            }
        }
    }

    let mut rest = jobs.as_mut_slice();
    while !rest.is_empty() {
        let n = threads.min(rest.len());
        let (batch, tail) = rest.split_at_mut(n);
        std::thread::scope(|scope| {
            for job in batch.iter_mut() {
                let dst_addr = job.0;
                let range_ref = &job.1;
                scope.spawn(move || {
                    let src = st.bytes_at(range_ref);
                    let dst_ptr = dst_addr as *mut u8;
                    unsafe {
                        core::ptr::copy_nonoverlapping(src.as_ptr(), dst_ptr, src.len());
                    }
                    let _ = try_mlock(dst_ptr, src.len());
                });
            }
        });
        rest = tail;
    }

    if !fallback_indices.is_empty() {
        let mut fb_refs: Vec<&mut EngramBytes> = Vec::with_capacity(fallback_indices.len());
        for (idx, entry) in entries.iter_mut().enumerate() {
            if fallback_indices.binary_search(&idx).is_ok() {
                fb_refs.push(&mut **entry);
            }
        }
        make_resident(st, &mut fb_refs, threads);
    }
}

/// GPU ABI descriptor for one Engram shard (`64` bytes, 16-byte aligned; matches `Q38ShardGpuDesc`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Default)]
pub(crate) struct Q38ShardGpuDesc {
    pub(crate) w_ptr: u64,
    pub(crate) sc_ptr: u64,
    pub(crate) bi_ptr: u64,
    pub(crate) tile_off: u32,
    pub(crate) mode_packed: u32,
    pub(crate) sc_dict_off: u32,
    pub(crate) bi_dict_off: u32,
    pub(crate) sc_dict_len: u32,
    pub(crate) bi_dict_len: u32,
    pub(crate) _pad0: u32,
    pub(crate) _pad1: u32,
}

/// GPU ABI metadata for Layer-1 PLE (`304` bytes, 16-byte aligned; matches `Q38PleMetaGpu`).
#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub(crate) struct Q38PleMetaGpu {
    pub(crate) multipliers: [i64; 4],
    pub(crate) head_sizes: [i64; 16],
    pub(crate) head_offsets: [i64; 16],
    pub(crate) shard_rows: i64,
    pub(crate) num_shards: u32,
    pub(crate) _pad: u32,
}

fn discover_engram_cubin() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("LEANSONIC_QWEN38_ENGRAM_CUBIN_PATH") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for rel in [
                PathBuf::from("qwen38_engram_sm120a.cubin"),
                PathBuf::from("../../build/qwen38_engram_sm120a.cubin"),
                PathBuf::from("../build/qwen38_engram_sm120a.cubin"),
            ] {
                let cand = dir.join(rel);
                if cand.is_file() {
                    return Some(cand);
                }
            }
        }
    }
    let cwd_cand = PathBuf::from("build/qwen38_engram_sm120a.cubin");
    if cwd_cand.is_file() {
        return Some(cwd_cand);
    }
    None
}

pub(crate) const COMPACT16_PLE_BYTES: usize =
    crate::generated_spec::ENGRAM_COMPACT16_PLE_BYTES_SSOT; // 1,792 B/tok (5.71x < 10,240 B FP32)

pub(crate) fn load_engram_cuda_module(
    ctx: &Arc<CudaContextHandle>,
    cuda_engram_src: &str,
) -> Result<(CUmodule, CUfunction, CUfunction), String> {
    let image: Vec<u8> = if let Some(cubin_path) = discover_engram_cubin() {
        let mut raw = std::fs::read(&cubin_path)
            .map_err(|e| format!("read {}: {e}", cubin_path.display()))?;
        raw.push(0);
        raw
    } else {
        let header_nvrtc = CUDA_HEADER_SRC.replace("#include <stdint.h>", "");
        let inlined =
            cuda_engram_src.replace("#include \"include/leansonic_verified.cuh\"", &header_nvrtc);
        compile_cuda_to_ptx_nvrtc(&inlined, "compute_120a")?
    };

    let mut module: CUmodule = core::ptr::null_mut();
    unsafe {
        check_cu(
            (ctx.api.cuModuleLoadData)(&mut module, image.as_ptr().cast()),
            "cuModuleLoadData(qwen38_engram)",
        )?;
    }
    let sym = CString::new("q38_engram_gather_gpu").unwrap();
    let mut func: CUfunction = core::ptr::null_mut();
    let sym_unpack = CString::new("q38_engram_unpack_compact16_gpu").unwrap();
    let mut unpack_fn: CUfunction = core::ptr::null_mut();
    unsafe {
        check_cu(
            (ctx.api.cuModuleGetFunction)(&mut func, module, sym.as_ptr()),
            "cuModuleGetFunction(q38_engram_gather_gpu)",
        )?;
        check_cu(
            (ctx.api.cuModuleGetFunction)(&mut unpack_fn, module, sym_unpack.as_ptr()),
            "cuModuleGetFunction(q38_engram_unpack_compact16_gpu)",
        )?;
    }
    Ok((module, func, unpack_fn))
}

/// GPU-native Engram gather runtime owning the dedicated non-blocking `ple_stream`, fork event,
/// ring-buffered batch trigram inputs, compact single-token staging buffer, and VRAM-resident
/// dictionary pool + shard descriptor table.
pub(crate) struct GpuEngramEngine {
    ctx: Arc<CudaContextHandle>,
    _module: CUmodule,
    pub(crate) gather_fn: CUfunction,
    pub(crate) unpack_compact16_fn: CUfunction,
    pub(crate) ple_stream: CUstream,
    pub(crate) fork_event: CUevent,
    pub(crate) batch_seq: usize,
    pub(crate) batch_trigram_ring: PinnedHostBuf,
    pub(crate) batch_tok_ring: PinnedHostBuf,
    pub(crate) d_b_trigrams: DeviceBuf,
    pub(crate) d_single_compact16: DeviceBuf,
    pub(crate) d_meta: DeviceBuf,
    pub(crate) d_descs: DeviceBuf,
    pub(crate) d_dict_pool: DeviceBuf,
    pub(crate) host_descs: Vec<Q38ShardGpuDesc>,
    pub(crate) vram_shards: usize,
    pub(crate) pinned_shards: usize,
}

unsafe impl Send for GpuEngramEngine {}
unsafe impl Sync for GpuEngramEngine {}

impl Drop for GpuEngramEngine {
    fn drop(&mut self) {
        if !self.fork_event.is_null() {
            unsafe {
                let _ = (self.ctx.api.cuEventDestroy_v2)(self.fork_event);
            }
        }
    }
}

impl GpuEngramEngine {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        ctx: &Arc<CudaContextHandle>,
        max_batch: usize,
        meta: &Q38PleMetaGpu,
        descs: Vec<Q38ShardGpuDesc>,
        dict_words_le: &[u8],
        vram_shards: usize,
        pinned_shards: usize,
        cuda_engram_src: &str,
    ) -> Result<Self, String> {
        let (module, gather_fn, unpack_compact16_fn) =
            load_engram_cuda_module(ctx, cuda_engram_src)?;
        let mut ple_stream: CUstream = core::ptr::null_mut();
        let mut fork_event: CUevent = core::ptr::null_mut();
        unsafe {
            check_cu(
                (ctx.api.cuStreamCreate)(&mut ple_stream, CU_STREAM_NON_BLOCKING),
                "cuStreamCreate(ple_stream)",
            )?;
            check_cu(
                (ctx.api.cuEventCreate)(&mut fork_event, CU_EVENT_DISABLE_TIMING),
                "cuEventCreate(ple_fork)",
            )?;
        }

        let batch_trigram_ring =
            PinnedHostBuf::alloc_zeroed(ctx, PLE_BATCH_RING_SLOTS * max_batch * 16)?;
        let batch_tok_ring =
            PinnedHostBuf::alloc_zeroed(ctx, PLE_BATCH_RING_SLOTS * max_batch * 4)?;
        let d_b_trigrams = DeviceBuf::alloc_zeroed(ctx, max_batch * 16)?;
        let d_single_compact16 = DeviceBuf::alloc_zeroed(ctx, COMPACT16_PLE_BYTES)?;

        let meta_bytes = unsafe {
            core::slice::from_raw_parts(
                (meta as *const Q38PleMetaGpu).cast::<u8>(),
                core::mem::size_of::<Q38PleMetaGpu>(),
            )
        };
        let d_meta = DeviceBuf::from_host_bytes(ctx, meta_bytes)?;

        let desc_bytes = unsafe {
            core::slice::from_raw_parts(
                descs.as_ptr().cast::<u8>(),
                descs.len() * core::mem::size_of::<Q38ShardGpuDesc>(),
            )
        };
        let d_descs = DeviceBuf::from_host_bytes(ctx, desc_bytes)?;

        let dict_payload = if dict_words_le.is_empty() {
            &[0u8; 16][..]
        } else {
            dict_words_le
        };
        let d_dict_pool = DeviceBuf::from_host_bytes(ctx, dict_payload)?;
        // Ensure legacy-stream HtoD uploads complete before non-blocking `ple_stream` reads them.
        unsafe {
            check_cu(
                (ctx.api.cuStreamSynchronize)(core::ptr::null_mut()),
                "cuStreamSynchronize(legacy engram init)",
            )?;
        }

        Ok(Self {
            ctx: Arc::clone(ctx),
            _module: module,
            gather_fn,
            unpack_compact16_fn,
            ple_stream,
            fork_event,
            batch_seq: 0,
            batch_trigram_ring,
            batch_tok_ring,
            d_b_trigrams,
            d_single_compact16,
            d_meta,
            d_descs,
            d_dict_pool,
            host_descs: descs,
            vram_shards,
            pinned_shards,
        })
    }

    pub(crate) fn refresh_descs(&mut self) -> Result<(), String> {
        let desc_bytes = unsafe {
            core::slice::from_raw_parts(
                self.host_descs.as_ptr().cast::<u8>(),
                self.host_descs.len() * core::mem::size_of::<Q38ShardGpuDesc>(),
            )
        };
        self.d_descs.copy_from_host_bytes_fenced(desc_bytes)
    }

    pub(crate) fn launch_gather(
        &self,
        stream: CUstream,
        pdl: bool,
        early_pdl: bool,
        d_trigrams_ptr: CUdeviceptr,
        b_count: usize,
        d_out_ple_ptr: CUdeviceptr,
    ) -> Result<(), String> {
        // Chunk `b_count` by `CUDA_MAX_GRID_YZ` (`65,535`, Issue `#497` / `basalt#1316`) so
        // `> 64K` (`<= 1M`) gather calls never exceed CUDA's 16-bit `gridDim.y` ceiling.
        let max_gy = crate::generated_spec::CUDA_MAX_GRID_YZ as usize;
        let mut off = 0usize;
        while off < b_count {
            let step = (b_count - off).min(max_gy);
            let is_last = off + step == b_count;
            let mut tri_p = d_trigrams_ptr + (off * 16) as u64;
            let mut meta_p = self.d_meta.ptr;
            let mut desc_p = self.d_descs.ptr;
            let mut dict_p = self.d_dict_pool.ptr;
            let mut out_p = d_out_ple_ptr + (off * 2560 * 4) as u64;
            let mut early = i32::from(early_pdl && pdl && is_last);
            let mut params = [
                core::ptr::from_mut(&mut tri_p).cast::<c_void>(),
                core::ptr::from_mut(&mut meta_p).cast::<c_void>(),
                core::ptr::from_mut(&mut desc_p).cast::<c_void>(),
                core::ptr::from_mut(&mut dict_p).cast::<c_void>(),
                core::ptr::from_mut(&mut out_p).cast::<c_void>(),
                core::ptr::from_mut(&mut early).cast::<c_void>(),
            ];
            let launched_ex = if pdl {
                if let Some(launch_ex) = self.ctx.api.cuLaunchKernelEx {
                    let mut attr = CUlaunchAttribute::programmatic_stream_serialization();
                    let cfg = CUlaunchConfig {
                        gridDimX: 2,
                        gridDimY: step as u32,
                        gridDimZ: 1,
                        blockDimX: 256,
                        blockDimY: 1,
                        blockDimZ: 1,
                        sharedMemBytes: 0,
                        _pad0: 0,
                        hStream: stream,
                        attrs: &mut attr,
                        numAttrs: 1,
                        _pad1: 0,
                    };
                    unsafe {
                        check_cu(
                            launch_ex(
                                &cfg,
                                self.gather_fn,
                                params.as_mut_ptr(),
                                core::ptr::null_mut(),
                            ),
                            "q38_engram_gather_gpu",
                        )?;
                    }
                    true
                } else {
                    false
                }
            } else {
                false
            };
            if !launched_ex {
                unsafe {
                    check_cu(
                        (self.ctx.api.cuLaunchKernel)(
                            self.gather_fn,
                            2,
                            step as u32,
                            1,
                            256,
                            1,
                            1,
                            0,
                            stream,
                            params.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "q38_engram_gather_gpu",
                    )?;
                }
            }
            off += step;
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn all_shards_in_vram(&self) -> bool {
        self.vram_shards == self.host_descs.len()
    }

    pub(crate) fn launch_unpack_compact16(
        &self,
        stream: CUstream,
        pdl: bool,
        mut d_compact16_ptr: CUdeviceptr,
        mut d_out_ple_ptr: CUdeviceptr,
    ) -> Result<(), String> {
        let mut params = [
            core::ptr::from_mut(&mut d_compact16_ptr).cast::<c_void>(),
            core::ptr::from_mut(&mut d_out_ple_ptr).cast::<c_void>(),
        ];
        if pdl {
            if let Some(launch_ex) = self.ctx.api.cuLaunchKernelEx {
                let mut attr = CUlaunchAttribute::programmatic_stream_serialization();
                let cfg = CUlaunchConfig {
                    gridDimX: 2,
                    gridDimY: 1,
                    gridDimZ: 1,
                    blockDimX: 256,
                    blockDimY: 1,
                    blockDimZ: 1,
                    sharedMemBytes: 0,
                    _pad0: 0,
                    hStream: stream,
                    attrs: &mut attr,
                    numAttrs: 1,
                    _pad1: 0,
                };
                return unsafe {
                    check_cu(
                        launch_ex(
                            &cfg,
                            self.unpack_compact16_fn,
                            params.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "q38_engram_unpack_compact16_gpu",
                    )
                };
            }
        }
        unsafe {
            check_cu(
                (self.ctx.api.cuLaunchKernel)(
                    self.unpack_compact16_fn,
                    2,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    stream,
                    params.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "q38_engram_unpack_compact16_gpu",
            )
        }
    }

    pub(crate) fn sync_ple_stream(&self) -> Result<(), String> {
        self.ctx.sync_stream(self.ple_stream)
    }
}

// ============================================================================
// Issue #390: Parallel `pread` Gather, Double-Buffered Async Next-Chunk PLE
// Prefetch, Bounded 256 MiB Direct-I/O LRU Cache & Opt-In 2-Bit PLE Pack
// Clean-room design (0 external crates). Attribution: kindlingai/tessera
// (MIT, PR #1467), Niko1221/Strata (MIT, PR #6615), ashhart/TensorFold
// (Apache-2.0, PR #5783). See `CREDITS.md`.
// ============================================================================

/// Parallel lock-free `pread` (`FileExt::read_at`) gather of `row_offsets.len()` fixed-width
/// PLE rows from a file descriptor into `dst` (`row_offsets.len() * row_bytes` bytes).
/// Bit-exact `0-ULP` with sequential `read_at`.
#[cfg(unix)]
pub fn parallel_pread_gather_rows(
    file: &std::fs::File,
    row_offsets: &[u64],
    row_bytes: usize,
    dst: &mut [u8],
    threads: usize,
) -> Result<(), String> {
    use std::os::unix::fs::FileExt;
    let n = row_offsets.len();
    if dst.len() != n.saturating_mul(row_bytes) {
        return Err(format!(
            "parallel_pread_gather_rows: dst len {} != {} * {}",
            dst.len(),
            n,
            row_bytes
        ));
    }
    if n == 0 || row_bytes == 0 {
        return Ok(());
    }
    let workers = threads.max(1).min(n);
    if workers == 1 || n < 32 {
        for (i, &off) in row_offsets.iter().enumerate() {
            file.read_exact_at(&mut dst[i * row_bytes..(i + 1) * row_bytes], off)
                .map_err(|e| format!("pread row {i} at {off}: {e}"))?;
        }
        return Ok(());
    }
    let chunk_rows = n.div_ceil(workers);
    let err_slot: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
    std::thread::scope(|s| {
        for (wi, (off_chunk, dst_chunk)) in row_offsets
            .chunks(chunk_rows)
            .zip(dst.chunks_mut(chunk_rows * row_bytes))
            .enumerate()
        {
            let err_ref = &err_slot;
            s.spawn(move || {
                for (j, &off) in off_chunk.iter().enumerate() {
                    if let Err(e) =
                        file.read_exact_at(&mut dst_chunk[j * row_bytes..(j + 1) * row_bytes], off)
                    {
                        let mut guard = err_ref.lock().unwrap();
                        if guard.is_none() {
                            *guard = Some(format!("pread worker {wi} row {j} at {off}: {e}"));
                        }
                        return;
                    }
                }
            });
        }
    });
    if let Some(e) = err_slot.into_inner().unwrap() {
        return Err(e);
    }
    Ok(())
}

/// Parallel host-slice PLE gather across `std::thread::scope` (`0-ULP` identical to serial).
pub fn parallel_slice_gather_rows(
    src_table: &[u8],
    row_offsets: &[usize],
    row_bytes: usize,
    dst: &mut [u8],
    threads: usize,
) -> Result<(), String> {
    let n = row_offsets.len();
    if dst.len() != n.saturating_mul(row_bytes) {
        return Err(format!(
            "parallel_slice_gather_rows: dst len {} != {} * {}",
            dst.len(),
            n,
            row_bytes
        ));
    }
    if n == 0 || row_bytes == 0 {
        return Ok(());
    }
    let workers = threads.max(1).min(n);
    if workers == 1 || n < 256 {
        for (i, &off) in row_offsets.iter().enumerate() {
            let end = off.checked_add(row_bytes).ok_or("offset overflow")?;
            if end > src_table.len() {
                return Err(format!("row {i} offset {off}..{end} out of bounds"));
            }
            dst[i * row_bytes..(i + 1) * row_bytes].copy_from_slice(&src_table[off..end]);
        }
        return Ok(());
    }
    let chunk_rows = n.div_ceil(workers);
    let err_slot: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
    std::thread::scope(|s| {
        for (off_chunk, dst_chunk) in row_offsets
            .chunks(chunk_rows)
            .zip(dst.chunks_mut(chunk_rows * row_bytes))
        {
            let err_ref = &err_slot;
            s.spawn(move || {
                for (j, &off) in off_chunk.iter().enumerate() {
                    let Some(end) = off.checked_add(row_bytes) else {
                        *err_ref.lock().unwrap() = Some("offset overflow".into());
                        return;
                    };
                    if end > src_table.len() {
                        *err_ref.lock().unwrap() =
                            Some(format!("row offset {off}..{end} out of bounds"));
                        return;
                    }
                    dst_chunk[j * row_bytes..(j + 1) * row_bytes]
                        .copy_from_slice(&src_table[off..end]);
                }
            });
        }
    });
    if let Some(e) = err_slot.into_inner().unwrap() {
        return Err(e);
    }
    Ok(())
}

type PendingPlePrefetch = (usize, u64, std::thread::JoinHandle<Result<Vec<u8>, String>>);

/// Double-buffered asynchronous next-chunk PLE prefetcher with generation/epoch cancellation guard
/// (proved disjoint by `engram_double_buffer_exclusive` & `engram_prefetch_cancel_safe`).
pub struct DoubleBufferedPlePrefetcher {
    gpu_slot: usize,
    active_epoch: u64,
    pending: Option<PendingPlePrefetch>,
}

impl DoubleBufferedPlePrefetcher {
    pub fn new() -> Self {
        Self {
            gpu_slot: 0,
            active_epoch: 1,
            pending: None,
        }
    }

    /// Current slot owned by GPU (`0` or `1`).
    #[inline]
    pub fn gpu_slot(&self) -> usize {
        self.gpu_slot
    }

    /// Staging slot reserved for host background prefetch (`(gpu_slot + 1) % 2 != gpu_slot`, Lean SSOT).
    #[inline]
    pub fn host_prefetch_slot(&self) -> usize {
        crate::generated_low_ir::engram_double_buf_next_slot_1296_ir(self.gpu_slot as u64) as usize
    }

    /// Invalidate any in-flight prefetch on cancellation or context boundary change.
    pub fn invalidate(&mut self) {
        self.active_epoch = self.active_epoch.wrapping_add(1);
        if let Some((_, _, h)) = self.pending.take() {
            let _ = h.join();
        }
    }

    /// Launch asynchronous host gather for next chunk `c + 1` into `host_prefetch_slot()`.
    pub fn launch_next_chunk(
        &mut self,
        src_table: Arc<Vec<u8>>,
        row_offsets: Vec<usize>,
        row_bytes: usize,
        threads: usize,
    ) {
        // Wait/discard any previous unconsumed prefetch before writing the host slot.
        if let Some((_, _, h)) = self.pending.take() {
            let _ = h.join();
        }
        let slot = self.host_prefetch_slot();
        debug_assert_ne!(slot, self.gpu_slot);
        let epoch = self.active_epoch;
        let handle = std::thread::spawn(move || {
            let mut buf = vec![0u8; row_offsets.len().saturating_mul(row_bytes)];
            parallel_slice_gather_rows(&src_table, &row_offsets, row_bytes, &mut buf, threads)?;
            Ok(buf)
        });
        self.pending = Some((slot, epoch, handle));
    }

    /// Consume prefetched next-chunk buffer if its epoch still matches `active_epoch`, swapping
    /// `gpu_slot` to the newly ready slot. Returns `Ok(None)` if invalidated/cancelled.
    pub fn take_ready(&mut self) -> Result<Option<Vec<u8>>, String> {
        let Some((slot, epoch, handle)) = self.pending.take() else {
            return Ok(None);
        };
        let res = handle
            .join()
            .map_err(|_| "PLE prefetch worker panicked".to_string())??;
        if epoch != self.active_epoch {
            return Ok(None);
        }
        self.gpu_slot = slot;
        Ok(Some(res))
    }
}

impl Default for DoubleBufferedPlePrefetcher {
    fn default() -> Self {
        Self::new()
    }
}

/// Bounded Direct-I/O LRU row cache (`256 MiB` default, Issue #390) strictly enforcing
/// `cached_rows * row_bytes <= budget_bytes` (`engram_direct_io_cache_bounded`).
pub struct DirectIoEngramCache {
    row_bytes: usize,
    budget_bytes: usize,
    max_rows: usize,
    tick: u64,
    entries: std::collections::HashMap<u64, (u64, Vec<u8>)>,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl DirectIoEngramCache {
    pub fn new(row_bytes: usize, budget_bytes: usize) -> Self {
        let rb = row_bytes.max(1);
        let max_rows = budget_bytes / rb;
        Self {
            row_bytes: rb,
            budget_bytes,
            max_rows,
            tick: 0,
            entries: std::collections::HashMap::with_capacity(max_rows.min(65536)),
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    #[inline]
    pub fn resident_bytes(&self) -> usize {
        self.entries.len().saturating_mul(self.row_bytes)
    }

    #[inline]
    pub fn budget_bytes(&self) -> usize {
        self.budget_bytes
    }

    #[inline]
    pub fn stats(&self) -> (u64, u64, u64) {
        (self.hits, self.misses, self.evictions)
    }

    /// Fetch row `key`, invoking `loader(key)` on miss and strictly evicting LRU when full.
    pub fn get_or_load<F>(&mut self, key: u64, mut loader: F) -> Result<&[u8], String>
    where
        F: FnMut(u64) -> Result<Vec<u8>, String>,
    {
        self.tick = self.tick.wrapping_add(1);
        let now = self.tick;
        if self.entries.contains_key(&key) {
            self.hits += 1;
            let entry = self.entries.get_mut(&key).unwrap();
            entry.0 = now;
            return Ok(&entry.1);
        }
        self.misses += 1;
        let data = loader(key)?;
        if data.len() != self.row_bytes {
            return Err(format!(
                "DirectIoEngramCache: loaded row len {} != {}",
                data.len(),
                self.row_bytes
            ));
        }
        if self.max_rows == 0 {
            return Err("DirectIoEngramCache budget smaller than single row".into());
        }
        if crate::generated_low_ir::engram_cache_should_evict_1296_ir(
            self.entries.len() as u64,
            self.max_rows as u64,
        ) {
            if let Some((&lru_k, _)) = self.entries.iter().min_by_key(|(_, (t, _))| *t) {
                self.entries.remove(&lru_k);
                self.evictions += 1;
            }
        }
        self.entries.insert(key, (now, data));
        debug_assert!(self.resident_bytes() <= self.budget_bytes);
        Ok(&self.entries.get(&key).unwrap().1)
    }
}

/// Opt-in 2-bit symmetric group-quantized PLE pack (`32` elements -> `8 B` 2-bit codes + `2 B` f16
/// scale = `10 B/group` = `2.5 bpw`, `< 1/2` of standard PLE -> `~13–14 GiB` for Qwen3.8 51B PLE).
pub struct Engram2BitPack;

impl Engram2BitPack {
    pub const GROUP_ELEMS: usize = crate::generated_spec::ENGRAM_2BIT_GROUP_ELEMS_SSOT;
    pub const GROUP_BYTES: usize = crate::generated_spec::ENGRAM_2BIT_GROUP_BYTES_SSOT; // 8 bytes codes + 2 bytes f16 scale

    #[inline]
    pub fn packed_row_bytes(dim: usize) -> usize {
        crate::generated_low_ir::engram_2bit_packed_row_bytes_1296_ir(dim as u64) as usize
    }

    fn f32_to_f16_bits(v: f32) -> u16 {
        let b = v.to_bits();
        let sign = ((b >> 16) & 0x8000) as u16;
        let exp = ((b >> 23) & 0xFF) as i32 - 127 + 15;
        let mant = b & 0x007F_FFFF;
        if exp <= 0 {
            sign
        } else if exp >= 31 {
            sign | 0x7BFF
        } else {
            sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
        }
    }

    fn f16_bits_to_f32(h: u16) -> f32 {
        let sign = ((h & 0x8000) as u32) << 16;
        let exp = ((h >> 10) & 0x1F) as i32;
        let mant = (h & 0x03FF) as u32;
        if exp == 0 {
            f32::from_bits(sign)
        } else {
            let f_exp = ((exp - 15 + 127) as u32) << 23;
            f32::from_bits(sign | f_exp | (mant << 13))
        }
    }

    /// Quantize `row` (f32) into symmetric 2-bit centroids `{-3, -1, +1, +3} * scale` (`10 B / 32`).
    pub fn quantize_row(row: &[f32]) -> Vec<u8> {
        let n_groups = row.len().div_ceil(Self::GROUP_ELEMS);
        let mut out = vec![0u8; n_groups * Self::GROUP_BYTES];
        for g in 0..n_groups {
            let start = g * Self::GROUP_ELEMS;
            let end = (start + Self::GROUP_ELEMS).min(row.len());
            let mut amax = 0.0f32;
            for &v in &row[start..end] {
                amax = amax.max(v.abs());
            }
            let scale = (amax / 3.0).max(1e-8);
            let sc_h = Self::f32_to_f16_bits(scale);
            let sc_eff = Self::f16_bits_to_f32(sc_h).max(1e-8);
            let inv = 1.0 / sc_eff;
            let base = g * Self::GROUP_BYTES;
            out[base..base + 2].copy_from_slice(&sc_h.to_le_bytes());
            for i in 0..(end - start) {
                let q = row[start + i] * inv;
                // 2-bit symmetric levels: 0 -> -3, 1 -> -1, 2 -> +1, 3 -> +3
                let code: u8 = if q < -2.0 {
                    0
                } else if q < 0.0 {
                    1
                } else if q < 2.0 {
                    2
                } else {
                    3
                };
                out[base + 2 + (i >> 2)] |= code << ((i & 3) * 2);
            }
        }
        out
    }

    /// Dequantize packed 2-bit PLE row back to `dim` f32 values.
    pub fn dequantize_row(packed: &[u8], dim: usize) -> Vec<f32> {
        const LEVELS: [f32; 4] = [-3.0, -1.0, 1.0, 3.0];
        let mut out = vec![0.0f32; dim];
        let n_groups = dim.div_ceil(Self::GROUP_ELEMS);
        for g in 0..n_groups {
            let base = g * Self::GROUP_BYTES;
            let sc_h = u16::from_le_bytes([packed[base], packed[base + 1]]);
            let sc = Self::f16_bits_to_f32(sc_h);
            let start = g * Self::GROUP_ELEMS;
            let end = (start + Self::GROUP_ELEMS).min(dim);
            for i in 0..(end - start) {
                let byte = packed[base + 2 + (i >> 2)];
                let code = ((byte >> ((i & 3) * 2)) & 0x3) as usize;
                out[start + i] = LEVELS[code] * sc;
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn struct_abi_sizes_match_cuda_layout() {
        assert_eq!(core::mem::size_of::<Q38ShardGpuDesc>(), 64);
        assert_eq!(core::mem::align_of::<Q38ShardGpuDesc>(), 16);
        assert_eq!(core::mem::size_of::<Q38PleMetaGpu>(), 304);
        assert_eq!(core::mem::align_of::<Q38PleMetaGpu>(), 16);
    }

    #[test]
    fn policy_prioritizes_pinned_host_ram_to_preserve_vram_and_avoids_64gb_ssd_fallback() {
        let g = 1usize << 30;
        let engram = 28 * g; // ~27.5 GiB Q38TILE4

        // 1. Even with 32 GiB free VRAM, when host RAM fits Engram (`64 - 6 >= 28`), `auto`
        // chooses `Pinned` (0/128 VRAM + 128/128 HostPinned) so VRAM stays wide open for KV/MTP.
        assert_eq!(
            EngramPolicy::choose_tiered(
                None,
                AUTO_HEADROOM_DEFAULT,
                engram,
                32 * g,
                AUTO_VRAM_RESERVE_DEFAULT,
                64 * g,
            ),
            EngramPolicy::Pinned
        );

        // 2. 64 GB DDR5 workstation (`MemAvailable = 44 GiB`, `0` usable VRAM) -> `Pinned`!
        assert_eq!(
            EngramPolicy::choose(None, engram, 44 * g),
            EngramPolicy::Pinned
        );

        // 3. Low-RAM host with ample free VRAM (`MemAvailable = 20 GiB`, `32 GiB` free VRAM)
        // -> falls back to `Vram` so it still avoids SSD faults.
        assert_eq!(
            EngramPolicy::choose_tiered(
                Some("auto"),
                AUTO_HEADROOM_DEFAULT,
                engram,
                32 * g,
                AUTO_VRAM_RESERVE_DEFAULT,
                20 * g,
            ),
            EngramPolicy::Vram
        );

        // 4. Low-RAM host (`MemAvailable = 20 GiB`, `0` usable VRAM) -> graceful `Mapped` fallback.
        assert_eq!(
            EngramPolicy::choose(None, engram, 20 * g),
            EngramPolicy::Mapped
        );

        // 5. Explicit overrides (`vram`, `pinned`, `resident`, `mmap`) & custom headroom env.
        assert_eq!(
            EngramPolicy::choose(Some("mmap"), engram, 500 * g),
            EngramPolicy::Mapped
        );
        assert_eq!(
            EngramPolicy::choose(Some("resident"), engram, g),
            EngramPolicy::Resident
        );
        assert_eq!(
            EngramPolicy::choose(Some("pinned"), engram, g),
            EngramPolicy::Pinned
        );
        assert_eq!(
            EngramPolicy::choose(Some("vram"), engram, g),
            EngramPolicy::Vram
        );
        assert_eq!(
            EngramPolicy::choose(Some("direct"), engram, g),
            EngramPolicy::DirectIo
        );
        assert_eq!(EngramPolicy::parse_headroom_bytes(Some("12")), 12 * g);
    }

    #[test]
    fn parallel_pread_and_slice_gather_are_0ulp_identical_to_serial() {
        let row_bytes = 96usize;
        let total_rows = 512usize;
        let mut table = vec![0u8; total_rows * row_bytes];
        for (i, b) in table.iter_mut().enumerate() {
            *b = ((i * 131 + 17) & 0xFF) as u8;
        }
        let offsets: Vec<usize> = (0..384)
            .map(|i| ((i * 73 + 11) % total_rows) * row_bytes)
            .collect();
        let mut serial = vec![0u8; offsets.len() * row_bytes];
        let mut parallel = vec![0u8; offsets.len() * row_bytes];
        parallel_slice_gather_rows(&table, &offsets, row_bytes, &mut serial, 1).unwrap();
        parallel_slice_gather_rows(&table, &offsets, row_bytes, &mut parallel, 8).unwrap();
        assert_eq!(serial, parallel);

        #[cfg(unix)]
        {
            use std::io::Write;
            let path = std::env::temp_dir().join(format!(
                "leansonic_engram_pread_test_{}.bin",
                std::process::id()
            ));
            {
                let mut f = std::fs::File::create(&path).unwrap();
                f.write_all(&table).unwrap();
                f.sync_all().unwrap();
            }
            let f = std::fs::File::open(&path).unwrap();
            let u64_offs: Vec<u64> = offsets.iter().map(|&o| o as u64).collect();
            let mut pread_out = vec![0u8; offsets.len() * row_bytes];
            parallel_pread_gather_rows(&f, &u64_offs, row_bytes, &mut pread_out, 8).unwrap();
            let _ = std::fs::remove_file(&path);
            assert_eq!(serial, pread_out);
        }
    }

    #[test]
    fn double_buffered_prefetch_and_cancel_preserve_0ulp_and_disjoint_slots() {
        let row_bytes = 64usize;
        let table = Arc::new(
            (0..256 * row_bytes)
                .map(|i| (i & 0xFF) as u8)
                .collect::<Vec<u8>>(),
        );
        let offs: Vec<usize> = (0..64).map(|i| ((i * 19) % 256) * row_bytes).collect();
        let mut expected = vec![0u8; offs.len() * row_bytes];
        parallel_slice_gather_rows(&table, &offs, row_bytes, &mut expected, 1).unwrap();

        let mut pf = DoubleBufferedPlePrefetcher::new();
        assert_ne!(pf.gpu_slot(), pf.host_prefetch_slot());
        pf.launch_next_chunk(Arc::clone(&table), offs.clone(), row_bytes, 4);
        let ready = pf.take_ready().unwrap().expect("prefetched chunk ready");
        assert_eq!(ready, expected);
        assert_eq!(pf.gpu_slot(), 1);
        assert_ne!(pf.gpu_slot(), pf.host_prefetch_slot());

        // Cancellation / boundary change safely discards stale prefetch
        pf.launch_next_chunk(Arc::clone(&table), offs, row_bytes, 4);
        pf.invalidate();
        assert!(pf.take_ready().unwrap().is_none());
    }

    #[test]
    fn direct_io_engram_cache_strictly_enforces_budget_under_eviction_stress() {
        let row_bytes = 1024usize;
        let budget = 64 * row_bytes; // 64 KiB cap (models 256 MiB bounded budget)
        let mut cache = DirectIoEngramCache::new(row_bytes, budget);
        for key in 0..512u64 {
            let row = cache
                .get_or_load(key, |k| Ok(vec![(k & 0xFF) as u8; row_bytes]))
                .unwrap();
            assert_eq!(row[0], (key & 0xFF) as u8);
            assert!(cache.resident_bytes() <= cache.budget_bytes());
        }
        let (hits, misses, evictions) = cache.stats();
        assert_eq!(hits, 0);
        assert_eq!(misses, 512);
        assert_eq!(evictions, 512 - 64);
        // Recent keys hit in cache
        let row = cache.get_or_load(511, |_| Err("must hit".into())).unwrap();
        assert_eq!(row[0], (511u64 & 0xFF) as u8);
        assert_eq!(cache.stats().0, 1);
    }

    #[test]
    fn engram_2bit_pack_achieves_compression_and_high_cosine_fidelity() {
        let dim = 160usize; // Qwen3.8 PLE dim
        let row: Vec<f32> = (0..dim)
            .map(|i| (i as f32 * 0.37).sin() * 0.8 + (i as f32 * 0.13).cos() * 0.4)
            .collect();
        let packed = Engram2BitPack::quantize_row(&row);
        assert_eq!(packed.len(), Engram2BitPack::packed_row_bytes(dim));
        // 160 dims = 5 groups × 10 B = 50 B vs 320 B BF16 (6.4× smaller, < 1/2 of 4-bit)
        assert_eq!(packed.len(), 50);
        let rec = Engram2BitPack::dequantize_row(&packed, dim);
        let dot: f64 = row
            .iter()
            .zip(&rec)
            .map(|(&a, &b)| (a as f64) * (b as f64))
            .sum();
        let na: f64 = row
            .iter()
            .map(|&a| (a as f64) * (a as f64))
            .sum::<f64>()
            .sqrt();
        let nb: f64 = rec
            .iter()
            .map(|&b| (b as f64) * (b as f64))
            .sum::<f64>()
            .sqrt();
        let cos = dot / (na * nb);
        assert!(cos > 0.94, "expected 2-bit PLE cosine > 0.94, got {cos:.4}");
    }

    #[test]
    fn thp_round_up_2m_and_alloc_drop_zero_leak() {
        assert_eq!(round_up_2m(0), 0);
        assert_eq!(round_up_2m(1), THP_PAGE_BYTES);
        assert_eq!(round_up_2m(THP_PAGE_BYTES), THP_PAGE_BYTES);
        assert_eq!(round_up_2m(THP_PAGE_BYTES + 1), 2 * THP_PAGE_BYTES);
        for &n in &[1usize, 4096, 123_456, THP_PAGE_BYTES + 777] {
            let r = round_up_2m(n);
            assert!(r >= n && r.is_multiple_of(THP_PAGE_BYTES));
        }

        // Allocate, populate, lock, verify bit-exact contents, and drop repeatedly (0 munmap leak)
        let payload: Vec<u8> = (0..(3 * 1024 * 1024 + 137))
            .map(|i| ((i * 31 + 7) & 0xFF) as u8)
            .collect();
        for _ in 0..4 {
            let buf = ThpAnonBuf::from_slice(&payload);
            assert_eq!(buf.as_slice(), payload.as_slice());
            #[cfg(target_os = "linux")]
            assert_eq!((buf.as_mut_ptr() as usize) % THP_PAGE_BYTES, 0);
            drop(buf);
        }
    }

    #[test]
    fn q38_engram_gather_65537_rows_0ulp_parity() {
        let Ok(ctx) = CudaContextHandle::init(0) else {
            return;
        };
        if discover_engram_cubin().is_none() {
            return;
        }
        const ROWS: usize = 65_537; // Strictly > CUDA_MAX_GRID_YZ (65,535), Issue #497 / basalt#1316
        const SHARD_ROWS: usize = 256;
        // Synthetic 1-shard fmt=1 (`bits=255` raw BF16 scales/biases) table covering 16 heads * 16 rows
        let mut h_w = vec![0u32; SHARD_ROWS * 20];
        for (i, v) in h_w.iter_mut().enumerate() {
            *v = (i as u32).wrapping_mul(0x9E37_79B9).rotate_left(7);
        }
        let mut h_sc = vec![0u16; SHARD_ROWS * 5];
        let mut h_bi = vec![0u16; SHARD_ROWS * 5];
        for (i, (sc_dst, bi_dst)) in h_sc.iter_mut().zip(&mut h_bi).enumerate() {
            let sc_f = 0.05_f32 + ((i % 17) as f32) * 0.01;
            let bi_f = -0.25_f32 + ((i % 13) as f32) * 0.02;
            *sc_dst = (sc_f.to_bits() >> 16) as u16;
            *bi_dst = (bi_f.to_bits() >> 16) as u16;
        }
        let d_w = DeviceBuf::from_host_bytes(&ctx, unsafe {
            core::slice::from_raw_parts(h_w.as_ptr().cast::<u8>(), h_w.len() * 4)
        })
        .expect("d_w");
        let d_sc = DeviceBuf::from_host_bytes(&ctx, unsafe {
            core::slice::from_raw_parts(h_sc.as_ptr().cast::<u8>(), h_sc.len() * 2)
        })
        .expect("d_sc");
        let d_bi = DeviceBuf::from_host_bytes(&ctx, unsafe {
            core::slice::from_raw_parts(h_bi.as_ptr().cast::<u8>(), h_bi.len() * 2)
        })
        .expect("d_bi");

        let head_sizes = [16i64; 16];
        let head_offsets = core::array::from_fn(|h| (h * 16) as i64);
        let meta = Q38PleMetaGpu {
            multipliers: [6364136223846793005, 1442695040888963407, 22695477, 0],
            head_sizes,
            head_offsets,
            shard_rows: SHARD_ROWS as i64,
            num_shards: 1,
            _pad: 0,
        };
        let desc = Q38ShardGpuDesc {
            w_ptr: d_w.ptr,
            sc_ptr: d_sc.ptr,
            bi_ptr: d_bi.ptr,
            tile_off: 0,
            mode_packed: 1u32 | (255u32 << 8) | (255u32 << 16),
            sc_dict_off: 0,
            bi_dict_off: 0,
            sc_dict_len: 0,
            bi_dict_len: 0,
            _pad0: 0,
            _pad1: 0,
        };
        let eng = GpuEngramEngine::new(&ctx, 1024, &meta, vec![desc], &[], 1, 0, "")
            .expect("engram init");

        let mut h_tri = vec![0i32; ROWS * 4];
        for r in 0..ROWS {
            h_tri[r * 4] = r as i32;
            h_tri[r * 4 + 1] = ((r * 31 + 3) % 50_000) as i32;
            h_tri[r * 4 + 2] = ((r * 97 + 11) % 50_000) as i32;
            h_tri[r * 4 + 3] = ((r * 131 + 7) % 50_000) as i32;
        }
        let d_tri = DeviceBuf::from_host_bytes(&ctx, unsafe {
            core::slice::from_raw_parts(h_tri.as_ptr().cast::<u8>(), h_tri.len() * 4)
        })
        .expect("d_tri");
        let d_out_big = DeviceBuf::alloc_zeroed(&ctx, ROWS * 2560 * 4).expect("d_out_big");
        let d_out_ref = DeviceBuf::alloc_zeroed(&ctx, 1024 * 2560 * 4).expect("d_out_ref");

        // 1. Single `launch_gather` across `65,537` rows (`65,535` + `2` internal chunking!)
        eng.launch_gather(
            ctx.compute_stream,
            false,
            false,
            d_tri.ptr,
            ROWS,
            d_out_big.ptr,
        )
        .expect("launch_gather 65537");
        ctx.sync_compute().expect("sync big");

        // 2. Compare all 65,537 rows (`0-ULP`) against 1,024-row reference launches!
        let mut h_big = vec![0u32; 1024 * 2560];
        let mut h_ref = vec![0u32; 1024 * 2560];
        let mut cursor = 0usize;
        while cursor < ROWS {
            let step = (ROWS - cursor).min(1024);
            eng.launch_gather(
                ctx.compute_stream,
                false,
                false,
                d_tri.ptr + (cursor * 16) as u64,
                step,
                d_out_ref.ptr,
            )
            .expect("launch_gather ref1024");
            ctx.sync_compute().expect("sync ref");
            let byte_cnt = step * 2560 * 4;
            unsafe {
                check_cu(
                    (ctx.api.cuMemcpyDtoH_v2)(
                        h_big.as_mut_ptr().cast(),
                        d_out_big.ptr + (cursor * 2560 * 4) as u64,
                        byte_cnt,
                    ),
                    "DtoH(big)",
                )
                .expect("DtoH big");
                check_cu(
                    (ctx.api.cuMemcpyDtoH_v2)(h_ref.as_mut_ptr().cast(), d_out_ref.ptr, byte_cnt),
                    "DtoH(ref)",
                )
                .expect("DtoH ref");
            }
            let n_words = step * 2560;
            assert_eq!(
                &h_big[..n_words],
                &h_ref[..n_words],
                "0-ULP mismatch in q38_engram_gather_gpu at row window {}..{}",
                cursor,
                cursor + step
            );
            cursor += step;
        }
        eprintln!(
            "[PASS] q38_engram_gather_65537_rows_0ulp_parity: 65,537 rows (> 65,535 grid.y limit) 0-ULP bit-identical"
        );
    }

    #[test]
    fn red_green_1296_engram_policy_and_cache_ssot() {
        use crate::generated_low_ir::*;
        // Double-buffer slot exclusivity
        assert_eq!(engram_double_buf_next_slot_1296_ir(0), 1);
        assert_eq!(engram_double_buf_next_slot_1296_ir(1), 0);
        // Direct-IO LRU cache eviction boundary
        assert!(!engram_cache_should_evict_1296_ir(0, 4));
        assert!(!engram_cache_should_evict_1296_ir(3, 4));
        assert!(engram_cache_should_evict_1296_ir(4, 4));
        assert!(engram_cache_should_evict_1296_ir(5, 4));
        // Auto placement policy boundaries
        assert_eq!(engram_policy_select_auto_1296_ir(16, 6, 10, 0, 0), 2);
        assert_eq!(engram_policy_select_auto_1296_ir(15, 6, 10, 14, 4), 1);
        assert_eq!(engram_policy_select_auto_1296_ir(15, 6, 10, 13, 4), 0);
        // 2-bit packed row bytes
        assert_eq!(Engram2BitPack::packed_row_bytes(128), 40);
        assert_eq!(Engram2BitPack::packed_row_bytes(160), 50);
    }
}
