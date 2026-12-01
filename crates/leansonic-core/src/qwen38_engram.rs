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

const CUDA_HEADER_SRC: &str = include_str!("../../../kernels/include/leansonic_verified.cuh");
const CUDA_ENGRAM_SRC: &str = include_str!("../../../kernels/qwen38_engram_sm120.cu");

/// Default OS RAM safety floor (`6 GiB`) kept free when choosing `Pinned`/`Resident` under `auto`,
/// preventing SSD `mmap` fallback on 64 GB DDR5 workstations (`LEANSONIC_Q38_ENGRAM_HEADROOM_GIB`).
pub(crate) const AUTO_HEADROOM_DEFAULT: usize = 6 << 30;

/// Default GPU VRAM reserve (`3,584 MiB`) preserved for MTP drafter, batch workspaces, and elastic
/// 16K+ QSA KV growth when placing Engram shards into leftover VRAM (`LEANSONIC_Q38_ENGRAM_VRAM_RESERVE_MIB`).
pub(crate) const AUTO_VRAM_RESERVE_DEFAULT: usize = 3584 << 20;

/// Number of asynchronous host-to-device batch trigram ring slots (`256 × 64 × 16 B = 256 KiB`,
/// covering `16,384` continuous prefill tokens without a single `ctx.sync_compute()` stall).
pub(crate) const PLE_BATCH_RING_SLOTS: usize = 256;

#[cfg(unix)]
unsafe extern "C" {
    fn mlock(addr: *const c_void, len: usize) -> core::ffi::c_int;
    fn munlock(addr: *const c_void, len: usize) -> core::ffi::c_int;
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

/// Owned host byte slice with best-effort `mlock` unpinning on drop.
pub(crate) struct LockedBox {
    bytes: Box<[u8]>,
    locked: bool,
}

impl LockedBox {
    fn from_slice(src: &[u8]) -> Self {
        let bytes: Box<[u8]> = src.into();
        let locked = try_mlock(bytes.as_ptr(), bytes.len());
        Self { bytes, locked }
    }
}

impl Drop for LockedBox {
    fn drop(&mut self) {
        if self.locked {
            try_munlock(self.bytes.as_ptr(), self.bytes.len());
        }
    }
}

/// One Engram tensor plane: file-mapped, owned/locked RAM, CUDA Pinned `DEVICEMAP` RAM, or GPU VRAM.
pub(crate) enum EngramBytes {
    Mapped(MappedTensorRange),
    Owned(LockedBox),
    Pinned(PinnedHostBuf),
    Vram {
        dev: DeviceBuf,
        range: MappedTensorRange,
    },
}

impl EngramBytes {
    pub(crate) fn get<'a>(&'a self, st: &'a ShardedSafeTensors) -> &'a [u8] {
        match self {
            Self::Mapped(range) | Self::Vram { range, .. } => st.bytes_at(range),
            Self::Owned(locked) => &locked.bytes,
            Self::Pinned(buf) => unsafe { core::slice::from_raw_parts(buf.host_ptr, buf.byte_len) },
        }
    }

    #[inline]
    pub(crate) fn dev_ptr(&self) -> Option<CUdeviceptr> {
        match self {
            Self::Vram { dev, .. } => Some(dev.ptr),
            Self::Pinned(buf) => Some(buf.dev_ptr),
            Self::Mapped(_) | Self::Owned(_) => None,
        }
    }

    #[inline]
    pub(crate) fn is_vram(&self) -> bool {
        matches!(self, Self::Vram { .. })
    }

    #[inline]
    pub(crate) fn is_pinned(&self) -> bool {
        matches!(self, Self::Pinned(_))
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

/// Target placement policy (`LEANSONIC_Q38_ENGRAM=auto|vram|pinned|resident|mmap`, default `auto`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EngramPolicy {
    Vram,
    Pinned,
    Resident,
    Mapped,
}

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
            _ => {
                let usable_ram = mem_available.saturating_sub(headroom_bytes);
                if usable_ram >= engram_bytes {
                    Self::Pinned
                } else {
                    let usable_vram = free_vram_bytes.saturating_sub(vram_reserve_bytes);
                    if usable_vram >= engram_bytes {
                        Self::Vram
                    } else {
                        Self::Mapped
                    }
                }
            }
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

/// Copies mapped entries into pre-allocated CUDA `PinnedHostBuf` (`DEVICEMAP`) buffers in parallel
/// across `threads` workers, applying best-effort `mlock` and gracefully falling back to `Owned`
/// if `cuMemHostAlloc` hits an OS/driver limit.
pub(crate) fn make_pinned(
    ctx: &Arc<CudaContextHandle>,
    st: &ShardedSafeTensors,
    entries: &mut [&mut EngramBytes],
    threads: usize,
) {
    let threads = threads.max(1);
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

pub(crate) const COMPACT16_PLE_BYTES: usize = 16 * 112; // 1,792 B/tok (5.71x < 10,240 B FP32)

pub(crate) fn load_engram_cuda_module(
    ctx: &Arc<CudaContextHandle>,
) -> Result<(CUmodule, CUfunction, CUfunction), String> {
    let image: Vec<u8> = if let Some(cubin_path) = discover_engram_cubin() {
        let mut raw = std::fs::read(&cubin_path)
            .map_err(|e| format!("read {}: {e}", cubin_path.display()))?;
        raw.push(0);
        raw
    } else {
        let header_nvrtc = CUDA_HEADER_SRC.replace("#include <stdint.h>", "");
        let inlined =
            CUDA_ENGRAM_SRC.replace("#include \"include/leansonic_verified.cuh\"", &header_nvrtc);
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
    pub(crate) fn new(
        ctx: &Arc<CudaContextHandle>,
        max_batch: usize,
        meta: &Q38PleMetaGpu,
        descs: Vec<Q38ShardGpuDesc>,
        dict_words_le: &[u8],
        vram_shards: usize,
        pinned_shards: usize,
    ) -> Result<Self, String> {
        let (module, gather_fn, unpack_compact16_fn) = load_engram_cuda_module(ctx)?;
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
        mut d_trigrams_ptr: CUdeviceptr,
        b_count: usize,
        mut d_out_ple_ptr: CUdeviceptr,
    ) -> Result<(), String> {
        let mut meta_p = self.d_meta.ptr;
        let mut desc_p = self.d_descs.ptr;
        let mut dict_p = self.d_dict_pool.ptr;
        let mut early = i32::from(early_pdl && pdl);
        let mut params = [
            core::ptr::from_mut(&mut d_trigrams_ptr).cast::<c_void>(),
            core::ptr::from_mut(&mut meta_p).cast::<c_void>(),
            core::ptr::from_mut(&mut desc_p).cast::<c_void>(),
            core::ptr::from_mut(&mut dict_p).cast::<c_void>(),
            core::ptr::from_mut(&mut d_out_ple_ptr).cast::<c_void>(),
            core::ptr::from_mut(&mut early).cast::<c_void>(),
        ];
        if pdl {
            if let Some(launch_ex) = self.ctx.api.cuLaunchKernelEx {
                let mut attr = CUlaunchAttribute::programmatic_stream_serialization();
                let cfg = CUlaunchConfig {
                    gridDimX: 2,
                    gridDimY: b_count as u32,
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
                            self.gather_fn,
                            params.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "q38_engram_gather_gpu",
                    )
                };
            }
        }
        unsafe {
            check_cu(
                (self.ctx.api.cuLaunchKernel)(
                    self.gather_fn,
                    2,
                    b_count as u32,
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
            )
        }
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
        assert_eq!(EngramPolicy::parse_headroom_bytes(Some("12")), 12 * g);
    }
}
