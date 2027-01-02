//! Zero-Dependency `safetensors` Memory-Mapped Reader (`safetensors.rs`).
//!
//! Maps multi-gigabyte checkpoints (e.g. `19.5 GB` `Inkling-2-Mini` `model-00001-of-00001.safetensors`)
//! directly from OS page cache via POSIX `mmap` with zero third-party Rust crates.

use std::collections::HashMap;
use std::fs::File;
use std::io;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_start: usize,
    pub data_end: usize,
}

pub struct TensorView<'a> {
    pub dtype: &'a str,
    pub shape: &'a [usize],
    pub data: &'a [u8],
}

impl<'a> TensorView<'a> {
    pub fn as_u16_slice(&self) -> &'a [u16] {
        assert_eq!(self.data.len() % 2, 0, "unaligned u16/bf16 byte length");
        let (pre, mid, post) = unsafe { self.data.align_to::<u16>() };
        assert!(
            pre.is_empty() && post.is_empty(),
            "safetensors u16 alignment error"
        );
        mid
    }

    pub fn as_f32_slice(&self) -> &'a [f32] {
        assert_eq!(self.data.len() % 4, 0, "unaligned f32 byte length");
        let (pre, mid, post) = unsafe { self.data.align_to::<f32>() };
        assert!(
            pre.is_empty() && post.is_empty(),
            "safetensors f32 alignment error"
        );
        mid
    }

    /// Alignment-safe `u16` (`BF16`) decode for shards whose JSON header length is `2 mod 4` or odd.
    pub fn to_u16_vec(&self) -> Vec<u16> {
        assert_eq!(self.data.len() % 2, 0, "unaligned u16 byte length");
        let mut out = Vec::with_capacity(self.data.len() / 2);
        let (chunks, _) = self.data.as_chunks::<2>();
        for &c in chunks {
            out.push(u16::from_le_bytes(c));
        }
        out
    }

    /// Alignment-safe `i64` decode (e.g. `Qwen4Exp` `ple_embedding` metadata buffers).
    pub fn to_i64_vec(&self) -> Vec<i64> {
        assert_eq!(self.data.len() % 8, 0, "unaligned i64 byte length");
        let mut out = Vec::with_capacity(self.data.len() / 8);
        let (chunks, _) = self.data.as_chunks::<8>();
        for &c in chunks {
            out.push(i64::from_le_bytes(c));
        }
        out
    }
}

#[cfg(unix)]
mod os_mmap {
    use std::fs::File;
    use std::io;
    use std::os::fd::AsRawFd;

    const PROT_READ: i32 = crate::generated_spec::POSIX_PROT_READ_1597_SSOT;
    const MAP_PRIVATE: i32 = crate::generated_spec::POSIX_MAP_PRIVATE_1597_SSOT;

    unsafe extern "C" {
        fn mmap(
            addr: *mut core::ffi::c_void,
            len: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut core::ffi::c_void;
        fn munmap(addr: *mut core::ffi::c_void, len: usize) -> i32;
    }

    pub struct RawMmap {
        ptr: *mut u8,
        len: usize,
    }

    unsafe impl Send for RawMmap {}
    unsafe impl Sync for RawMmap {}

    impl RawMmap {
        pub fn map_read_only(file: &File) -> io::Result<Self> {
            let len = file.metadata()?.len() as usize;
            if len == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "empty safetensors file",
                ));
            }
            let raw = unsafe {
                mmap(
                    core::ptr::null_mut(),
                    len,
                    PROT_READ,
                    MAP_PRIVATE,
                    file.as_raw_fd(),
                    0,
                )
            };
            if raw as isize == -1 {
                return Err(io::Error::last_os_error());
            }
            Ok(Self {
                ptr: raw.cast::<u8>(),
                len,
            })
        }

        pub fn as_slice(&self) -> &[u8] {
            unsafe { core::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    impl Drop for RawMmap {
        fn drop(&mut self) {
            if !self.ptr.is_null() && self.len > 0 {
                unsafe {
                    let _ = munmap(self.ptr.cast(), self.len);
                }
            }
        }
    }
}

#[cfg(not(unix))]
mod os_mmap {
    use std::fs::File;
    use std::io::{self, Read};

    pub struct RawMmap {
        buf: Vec<u8>,
    }

    impl RawMmap {
        pub fn map_read_only(mut file: &File) -> io::Result<Self> {
            let mut buf = Vec::new();
            file.read_to_end(&mut buf)?;
            Ok(Self { buf })
        }

        pub fn as_slice(&self) -> &[u8] {
            &self.buf
        }
    }
}

pub struct MappedSafeTensors {
    #[cfg(target_os = "linux")]
    file: File,
    mmap: os_mmap::RawMmap,
    data_base: usize,
    tensors: HashMap<String, TensorInfo>,
}

/// Default OS page size (`4096 B`) for inward page-aligned page-cache eviction (#655, Lean #1597 SSOT).
pub const EVICT_PAGE_SIZE: usize = crate::generated_spec::EVICT_PAGE_SIZE_1597_SSOT;

/// Returns `true` unless `LEANSONIC_EVICT_VRAM_PAGE_CACHE=0` disables post-load OS page-cache
/// eviction (`POSIX_FADV_DONTNEED`, #655).
pub fn evict_vram_page_cache_enabled() -> bool {
    !matches!(
        std::env::var("LEANSONIC_EVICT_VRAM_PAGE_CACHE")
            .ok()
            .as_deref(),
        Some("0") | Some("false") | Some("off")
    )
}

/// Inward-align `[start, end)` to `[ceil_page(start), floor_page(end))`.
/// Returns `None` if `aligned_start >= aligned_end`, guaranteeing that any boundary page shared
/// with an adjacent Host-resident / spilled tensor is NEVER evicted (#655).
#[inline]
pub fn inward_page_align(start: usize, end: usize, page_size: usize) -> Option<(usize, usize)> {
    if page_size == 0 || start >= end {
        return None;
    }
    let rem = start % page_size;
    let aligned_start = if rem == 0 {
        start
    } else {
        start.checked_add(page_size - rem)?
    };
    let aligned_end = end - (end % page_size);
    (aligned_start < aligned_end).then_some((aligned_start, aligned_end))
}

/// Sort raw VRAM-resident tensor file ranges `[start, end)`, merge contiguous/overlapping spans
/// first (reclaiming interior boundary pages shared ONLY between VRAM-resident tensors), then
/// inward-align each merged span to `[ceil_page(s), floor_page(e))` so boundary pages shared with
/// excluded Host-resident/spilled tensors are strictly preserved (#655).
pub fn coalesce_and_inward_align(
    raw_ranges: &[(usize, usize)],
    page_size: usize,
) -> Vec<(usize, usize)> {
    if raw_ranges.is_empty() || page_size == 0 {
        return Vec::new();
    }
    let mut sorted: Vec<(usize, usize)> =
        raw_ranges.iter().copied().filter(|&(s, e)| s < e).collect();
    if sorted.is_empty() {
        return Vec::new();
    }
    sorted.sort_unstable_by_key(|&(s, e)| (s, e));
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(sorted.len());
    for (s, e) in sorted {
        if let Some(last) = merged.last_mut() {
            if s <= last.1 {
                if e > last.1 {
                    last.1 = e;
                }
                continue;
            }
        }
        merged.push((s, e));
    }
    merged
        .into_iter()
        .filter_map(|(s, e)| inward_page_align(s, e, page_size))
        .collect()
}

impl MappedSafeTensors {
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let file = File::open(path)?;
        let mmap = os_mmap::RawMmap::map_read_only(&file)?;
        let bytes = mmap.as_slice();
        if bytes.len() < 8 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "safetensors header < 8B",
            ));
        }
        let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        let data_base = 8usize.saturating_add(header_len);
        if data_base > bytes.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "safetensors header exceeds file length",
            ));
        }
        let header_str = std::str::from_utf8(&bytes[8..data_base])
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let tensors = parse_safetensors_header(header_str, bytes.len() - data_base)?;
        Ok(Self {
            #[cfg(target_os = "linux")]
            file,
            mmap,
            data_base,
            tensors,
        })
    }

    /// Evict OS page-cache pages (`POSIX_FADV_DONTNEED` + `MADV_DONTNEED`) for the given raw file
    /// byte ranges `[start, end)` after coalescing and inward page-alignment (#655).
    /// Returns `(evicted_bytes, syscalls_issued)`.
    pub fn evict_file_ranges(&self, raw_ranges: &[(usize, usize)]) -> (usize, usize) {
        if !evict_vram_page_cache_enabled() {
            return (0, 0);
        }
        let aligned = coalesce_and_inward_align(raw_ranges, EVICT_PAGE_SIZE);
        let mut evicted_bytes = 0usize;
        let mut syscalls = 0usize;
        #[cfg(target_os = "linux")]
        {
            use std::ffi::c_void;
            use std::os::fd::AsRawFd;
            let fadv_dontneed = crate::generated_spec::POSIX_FADV_DONTNEED_1597_SSOT;
            let madv_dontneed = crate::generated_spec::POSIX_MADV_DONTNEED_1597_SSOT;
            unsafe extern "C" {
                fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
                fn madvise(addr: *mut c_void, length: usize, advice: i32) -> i32;
            }
            let fd = self.file.as_raw_fd();
            let base = self.mmap.as_slice();
            for (start, end) in aligned {
                let len = end - start;
                if end <= base.len() && len > 0 {
                    // SAFETY: read-only file-backed mapping; `[start, end)` is inward page-aligned
                    // and strictly within `0..base.len()`. Both advisories are non-destructive.
                    unsafe {
                        let _ = madvise(
                            base.as_ptr().add(start).cast_mut().cast(),
                            len,
                            madv_dontneed,
                        );
                        let _ = posix_fadvise(fd, start as i64, len as i64, fadv_dontneed);
                    }
                    evicted_bytes += len;
                    syscalls += 1;
                }
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (&aligned, &mut evicted_bytes, &mut syscalls);
        }
        (evicted_bytes, syscalls)
    }

    /// Evict OS page-cache pages for all tensors in this shard EXCEPT those for which
    /// `keep_host(name)` returns `true` (#655).
    pub fn evict_vram_resident_pages(&self, keep_host: impl Fn(&str) -> bool) -> (usize, usize) {
        let mut ranges = Vec::with_capacity(self.tensors.len());
        for (name, info) in &self.tensors {
            if !keep_host(name) {
                ranges.push((
                    self.data_base + info.data_start,
                    self.data_base + info.data_end,
                ));
            }
        }
        self.evict_file_ranges(&ranges)
    }

    /// Reclaim this process's file-backed pages between completed load phases.
    /// Tensor views remain valid and can fault their bytes back from the file.
    pub(crate) fn discard_resident_pages(&self) {
        #[cfg(target_os = "linux")]
        {
            use std::ffi::c_void;
            unsafe extern "C" {
                fn madvise(addr: *mut c_void, length: usize, advice: i32) -> i32;
            }
            let madv_dontneed = crate::generated_spec::POSIX_MADV_DONTNEED_1597_SSOT;
            let bytes = self.mmap.as_slice();
            // SAFETY: the live, read-only private file mapping starts on a page boundary.
            // The advice is optional. A failure only leaves more mapped pages resident.
            unsafe {
                madvise(bytes.as_ptr().cast_mut().cast(), bytes.len(), madv_dontneed);
            }
        }
    }

    pub fn get(&self, name: &str) -> Option<TensorView<'_>> {
        let info = self.tensors.get(name)?;
        let raw = self.mmap.as_slice();
        Some(TensorView {
            dtype: &info.dtype,
            shape: &info.shape,
            data: &raw[self.data_base + info.data_start..self.data_base + info.data_end],
        })
    }

    pub fn require(
        &self,
        name: &str,
        expected_dtype: &str,
        expected_shape: &[usize],
    ) -> TensorView<'_> {
        let tv = self
            .get(name)
            .unwrap_or_else(|| panic!("missing required tensor `{name}`"));
        assert_eq!(
            tv.dtype, expected_dtype,
            "tensor `{name}` dtype mismatch: expected {expected_dtype}, got {}",
            tv.dtype
        );
        assert_eq!(
            tv.shape, expected_shape,
            "tensor `{name}` shape mismatch: expected {expected_shape:?}, got {:?}",
            tv.shape
        );
        tv
    }

    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }
}

/// Multi-shard zero-dependency `safetensors` directory reader (`model.safetensors.index.json`
/// or single-file `model.safetensors` / `model-00001-of-00001.safetensors`).
pub struct ShardedSafeTensors {
    shards: Vec<MappedSafeTensors>,
    shard_paths: Vec<std::path::PathBuf>,
    weight_map: HashMap<String, usize>,
}

/// Position of a tensor in this model's immutable shard mappings.
#[derive(Clone)]
pub(crate) struct MappedTensorRange {
    shard: usize,
    bytes: std::ops::Range<usize>,
}

/// Validates that a `model.safetensors.index.json` shard filename stays strictly inside `dir`
/// (`#1238`, Lean SSOT `shard_name_is_safe_1238_ir`): rejects empty strings, NUL bytes,
/// backslashes, absolute paths, drive prefixes, `.`, and `..`.
pub(crate) fn validate_relative_shard_name(
    dir: &Path,
    shard_name: &str,
) -> io::Result<std::path::PathBuf> {
    let non_empty = !shard_name.is_empty();
    let no_nul = !shard_name.as_bytes().contains(&0);
    let no_backslash = !shard_name.contains('\\');
    let mut saw_component = false;
    let mut all_normal = true;
    for comp in Path::new(shard_name).components() {
        match comp {
            std::path::Component::Normal(_) => saw_component = true,
            _ => {
                all_normal = false;
                break;
            }
        }
    }
    all_normal &= saw_component;
    if !crate::generated_low_ir::shard_name_is_safe_1238_ir(
        non_empty,
        no_nul,
        no_backslash,
        all_normal,
    ) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unsafe safetensors shard path rejected: {shard_name:?}"),
        ));
    }
    Ok(dir.join(shard_name))
}

impl ShardedSafeTensors {
    pub(crate) fn tensor_range(&self, name: &str) -> Option<MappedTensorRange> {
        let &shard = self.weight_map.get(name)?;
        let file = &self.shards[shard];
        let info = file.tensors.get(name)?;
        Some(MappedTensorRange {
            shard,
            bytes: file.data_base + info.data_start..file.data_base + info.data_end,
        })
    }

    pub(crate) fn bytes_at(&self, range: &MappedTensorRange) -> &[u8] {
        &self.shards[range.shard].mmap.as_slice()[range.bytes.clone()]
    }

    /// Returns `(shard_path, file_byte_offset, byte_len, dtype)` for `name` without faulting
    /// any pages of the mmap into Host RAM (`--engram-ssd`, Issue #563).
    pub fn tensor_file_location(
        &self,
        name: &str,
    ) -> Option<(std::path::PathBuf, u64, u64, String)> {
        let &shard = self.weight_map.get(name)?;
        let file = &self.shards[shard];
        let info = file.tensors.get(name)?;
        let start = (file.data_base + info.data_start) as u64;
        let len = (info.data_end - info.data_start) as u64;
        Some((
            self.shard_paths[shard].clone(),
            start,
            len,
            info.dtype.clone(),
        ))
    }

    pub fn open_dir(dir: impl AsRef<Path>) -> io::Result<Self> {
        let dir = dir.as_ref();
        for idx_name in [
            "model.safetensors.index.json",
            "consolidated.safetensors.index.json",
        ] {
            let idx_path = dir.join(idx_name);
            if idx_path.exists() {
                let text = std::fs::read_to_string(&idx_path)?;
                let raw_map = parse_index_weight_map(&text)?;
                let mut shard_names: Vec<String> = raw_map.values().cloned().collect();
                shard_names.sort();
                shard_names.dedup();

                let mut name_to_idx = HashMap::with_capacity(shard_names.len());
                let mut shards = Vec::with_capacity(shard_names.len());
                let mut shard_paths = Vec::with_capacity(shard_names.len());
                for (idx, sname) in shard_names.into_iter().enumerate() {
                    let spath = validate_relative_shard_name(dir, &sname)?;
                    shards.push(MappedSafeTensors::open(&spath)?);
                    shard_paths.push(spath);
                    name_to_idx.insert(sname, idx);
                }

                let mut weight_map = HashMap::with_capacity(raw_map.len());
                for (tname, sname) in raw_map {
                    if let Some(&sidx) = name_to_idx.get(&sname) {
                        weight_map.insert(tname, sidx);
                    }
                }
                return Ok(Self {
                    shards,
                    shard_paths,
                    weight_map,
                });
            }
        }

        for candidate in [
            "model.safetensors",
            "model-00001-of-00001.safetensors",
            "consolidated.safetensors",
        ] {
            let p = dir.join(candidate);
            if p.exists() {
                let st = MappedSafeTensors::open(&p)?;
                let mut weight_map = HashMap::with_capacity(st.tensors.len());
                for k in st.tensors.keys() {
                    weight_map.insert(k.clone(), 0);
                }
                return Ok(Self {
                    shards: vec![st],
                    shard_paths: vec![p],
                    weight_map,
                });
            }
        }

        Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("no safetensors index or shard found in {}", dir.display()),
        ))
    }
}

/// Read ONLY the 8-byte header length and JSON tensor metadata table from a safetensors file
/// without calling `mmap` (`#838`, zero OS page-cache pollution on external BF16 Engram shards).
fn read_safetensors_header_only(path: &Path) -> io::Result<(usize, HashMap<String, TensorInfo>)> {
    use std::io::Read;
    let mut f = File::open(path)?;
    let file_len = f.metadata()?.len() as usize;
    if file_len < 8 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("safetensors file too small: {}", path.display()),
        ));
    }
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf)?;
    let header_len = u64::from_le_bytes(len_buf) as usize;
    let data_base = 8usize.saturating_add(header_len);
    if data_base > file_len {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("safetensors header exceeds file length: {}", path.display()),
        ));
    }
    let mut header_bytes = vec![0u8; header_len];
    f.read_exact(&mut header_bytes)?;
    let header_str = std::str::from_utf8(&header_bytes)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    let tensors = parse_safetensors_header(header_str, file_len - data_base)?;
    Ok((data_base, tensors))
}

enum SafetensorsDirLayout {
    Indexed(HashMap<String, String>),
    SingleFile(std::path::PathBuf),
}

/// Raw `(dtype, shape, bytes)` returned by [`read_small_tensor_from_dir`] (`#838`).
pub type SmallTensorBytes = (String, Vec<usize>, Vec<u8>);

/// Resolve file paths for a safetensors directory (`model.safetensors.index.json` or single-file
/// fallback) without mapping tensor payloads into host RAM (`#838`).
fn resolve_index_or_single_file(dir: &Path) -> io::Result<SafetensorsDirLayout> {
    let idx_path = dir.join("model.safetensors.index.json");
    if idx_path.exists() {
        let text = std::fs::read_to_string(&idx_path)?;
        let raw_map = parse_index_weight_map(&text)?;
        return Ok(SafetensorsDirLayout::Indexed(raw_map));
    }
    for candidate in ["model.safetensors", "model-00001-of-00001.safetensors"] {
        let p = dir.join(candidate);
        if p.exists() {
            return Ok(SafetensorsDirLayout::SingleFile(p));
        }
    }
    Err(io::Error::new(
        io::ErrorKind::NotFound,
        format!("no safetensors index or shard found in {}", dir.display()),
    ))
}

/// Header-only tensor location metadata returned by [`resolve_tensor_locations_from_dir`] (`#838`).
#[derive(Debug, Clone)]
pub struct TensorFileLocation {
    pub path: std::path::PathBuf,
    pub file_offset: u64,
    pub byte_len: u64,
    pub dtype: String,
    pub shape: Vec<usize>,
}

/// Resolve `(path, file_offset, byte_len, dtype, shape)` for `keys` in `dir` by reading ONLY
/// the safetensors JSON headers of the referenced shard files (zero `mmap`, zero payload page
/// faults — ideal for `--engram-ssd-source <bf16_dir>`, `#838`).
pub fn resolve_tensor_locations_from_dir(
    dir: &Path,
    keys: &[String],
) -> io::Result<Vec<TensorFileLocation>> {
    let layout = resolve_index_or_single_file(dir)?;
    let mut parsed_headers: HashMap<std::path::PathBuf, (usize, HashMap<String, TensorInfo>)> =
        HashMap::new();
    let mut out = Vec::with_capacity(keys.len());

    for k in keys {
        let shard_path = match &layout {
            SafetensorsDirLayout::Indexed(map) => {
                let fname = map.get(k).ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::NotFound,
                        format!("tensor `{k}` missing from index in {}", dir.display()),
                    )
                })?;
                validate_relative_shard_name(dir, fname)?
            }
            SafetensorsDirLayout::SingleFile(p) => p.clone(),
        };
        if !parsed_headers.contains_key(&shard_path) {
            let hdr = read_safetensors_header_only(&shard_path)?;
            parsed_headers.insert(shard_path.clone(), hdr);
        }
        let (data_base, tensors) = parsed_headers.get(&shard_path).unwrap();
        let info = tensors.get(k).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::NotFound,
                format!("tensor `{k}` missing from header {}", shard_path.display()),
            )
        })?;
        out.push(TensorFileLocation {
            path: shard_path,
            file_offset: (*data_base + info.data_start) as u64,
            byte_len: (info.data_end - info.data_start) as u64,
            dtype: info.dtype.clone(),
            shape: info.shape.clone(),
        });
    }
    Ok(out)
}

/// Read a small metadata tensor (e.g. `I64` table bounds or scalar `weight_scale`, `<= 1 MiB`)
/// from a safetensors directory without `mmap`ing any shard (`#838`).
/// Returns `Ok(None)` if `key` is absent from the directory.
pub fn read_small_tensor_from_dir(dir: &Path, key: &str) -> io::Result<Option<SmallTensorBytes>> {
    use std::io::{Read, Seek, SeekFrom};
    let layout = resolve_index_or_single_file(dir)?;
    let shard_path = match &layout {
        SafetensorsDirLayout::Indexed(map) => {
            let Some(fname) = map.get(key) else {
                return Ok(None);
            };
            validate_relative_shard_name(dir, fname)?
        }
        SafetensorsDirLayout::SingleFile(p) => p.clone(),
    };
    let (data_base, tensors) = read_safetensors_header_only(&shard_path)?;
    let Some(info) = tensors.get(key) else {
        return Ok(None);
    };
    let byte_len = info.data_end.saturating_sub(info.data_start);
    if byte_len > 1024 * 1024 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("metadata tensor `{key}` too large ({byte_len} B)"),
        ));
    }
    let mut f = File::open(&shard_path)?;
    f.seek(SeekFrom::Start((data_base + info.data_start) as u64))?;
    let mut data = vec![0u8; byte_len];
    f.read_exact(&mut data)?;
    Ok(Some((info.dtype.clone(), info.shape.clone(), data)))
}

impl ShardedSafeTensors {
    pub fn get(&self, name: &str) -> Option<TensorView<'_>> {
        let &sidx = self.weight_map.get(name)?;
        self.shards[sidx].get(name)
    }

    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.weight_map.keys().map(String::as_str)
    }

    /// Evict OS page-cache pages (`POSIX_FADV_DONTNEED`) across all shards for tensors uploaded
    /// to VRAM, strictly excluding any tensor for which `keep_host(name)` returns `true` (#655).
    /// Returns `(total_evicted_bytes, total_syscalls)`.
    pub fn evict_vram_resident_pages(&self, keep_host: impl Fn(&str) -> bool) -> (usize, usize) {
        if !evict_vram_page_cache_enabled() {
            return (0, 0);
        }
        let mut total_bytes = 0usize;
        let mut total_syscalls = 0usize;
        for shard in &self.shards {
            let (b, s) = shard.evict_vram_resident_pages(&keep_host);
            total_bytes += b;
            total_syscalls += s;
        }
        (total_bytes, total_syscalls)
    }

    pub fn require(
        &self,
        name: &str,
        expected_dtype: &str,
        expected_shape: &[usize],
    ) -> TensorView<'_> {
        let &sidx = self
            .weight_map
            .get(name)
            .unwrap_or_else(|| panic!("missing required sharded tensor `{name}`"));
        self.shards[sidx].require(name, expected_dtype, expected_shape)
    }

    pub fn num_shards(&self) -> usize {
        self.shards.len()
    }

    /// Advises the OS kernel (`MADV_DONTNEED`) to drop clean file-backed `mmap` pages from
    /// process RSS once weights have been uploaded to GPU VRAM and `--engram-ssd` is active
    /// (`Issue #563`), freeing 20–38 GiB of Host RAM for BasinKV & OS headroom.
    pub fn release_mmap_pages(&self) {
        #[cfg(unix)]
        {
            extern "C" {
                fn madvise(
                    addr: *mut std::ffi::c_void,
                    length: usize,
                    advice: std::os::raw::c_int,
                ) -> std::os::raw::c_int;
            }
            let madv_dontneed: std::os::raw::c_int =
                crate::generated_spec::POSIX_MADV_DONTNEED_1597_SSOT;
            for st in &self.shards {
                let s = st.mmap.as_slice();
                if !s.is_empty() {
                    unsafe {
                        let _ =
                            madvise(s.as_ptr() as *mut std::ffi::c_void, s.len(), madv_dontneed);
                    }
                }
            }
        }
    }
}

fn parse_index_weight_map(json_text: &str) -> io::Result<HashMap<String, String>> {
    let b = json_text.as_bytes();
    let mut i = skip_ws(b, 0);
    if b.get(i) != Some(&b'{') {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "index.json must start with '{'",
        ));
    }
    i += 1;
    let mut out = HashMap::new();
    loop {
        i = skip_ws(b, i);
        if b.get(i) == Some(&b'}') {
            break;
        }
        let (top_key, ni) = parse_str(b, i)?;
        i = skip_ws(b, ni);
        if b.get(i) != Some(&b':') {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "expected ':' in index.json",
            ));
        }
        i = skip_ws(b, i + 1);
        if top_key == "weight_map" {
            if b.get(i) != Some(&b'{') {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "weight_map must be '{'",
                ));
            }
            i += 1;
            loop {
                i = skip_ws(b, i);
                if b.get(i) == Some(&b'}') {
                    i += 1;
                    break;
                }
                let (tname, ni2) = parse_str(b, i)?;
                i = skip_ws(b, ni2);
                if b.get(i) != Some(&b':') {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "expected ':' in weight_map",
                    ));
                }
                i = skip_ws(b, i + 1);
                let (sname, ni3) = parse_str(b, i)?;
                out.insert(tname, sname);
                i = skip_ws(b, ni3);
                if b.get(i) == Some(&b',') {
                    i += 1;
                }
            }
        } else {
            i = skip_json_value(b, i)?;
        }
        i = skip_ws(b, i);
        if b.get(i) == Some(&b',') {
            i += 1;
        }
    }
    Ok(out)
}

// Minimal recursive-free scanner for top-level `safetensors` JSON header entries.
fn skip_ws(b: &[u8], mut i: usize) -> usize {
    while i < b.len() && matches!(b[i], b' ' | b'\t' | b'\r' | b'\n') {
        i += 1;
    }
    i
}

fn parse_str(b: &[u8], mut i: usize) -> io::Result<(String, usize)> {
    i = skip_ws(b, i);
    if b.get(i) != Some(&b'"') {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "expected '\"'"));
    }
    i += 1;
    let mut s = Vec::new();
    while i < b.len() {
        match b[i] {
            b'"' => {
                let text = String::from_utf8(s)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                return Ok((text, i + 1));
            }
            b'\\' => {
                i += 1;
                if i < b.len() {
                    s.push(b[i]);
                }
            }
            ch => s.push(ch),
        }
        i += 1;
    }
    Err(io::Error::new(
        io::ErrorKind::InvalidData,
        "unterminated string",
    ))
}

fn skip_json_value(b: &[u8], mut i: usize) -> io::Result<usize> {
    i = skip_ws(b, i);
    match b.get(i) {
        Some(&b'"') => Ok(parse_str(b, i)?.1),
        Some(&b'{') => {
            let mut depth = 1usize;
            i += 1;
            while i < b.len() && depth > 0 {
                match b[i] {
                    b'"' => {
                        i = parse_str(b, i)?.1;
                        continue;
                    }
                    b'{' => depth += 1,
                    b'}' => depth -= 1,
                    _ => {}
                }
                i += 1;
            }
            Ok(i)
        }
        Some(&b'[') => {
            let mut depth = 1usize;
            i += 1;
            while i < b.len() && depth > 0 {
                match b[i] {
                    b'"' => {
                        i = parse_str(b, i)?.1;
                        continue;
                    }
                    b'[' => depth += 1,
                    b']' => depth -= 1,
                    _ => {}
                }
                i += 1;
            }
            Ok(i)
        }
        Some(_) => {
            while i < b.len() && !matches!(b[i], b',' | b'}' | b']' | b' ' | b'\n' | b'\r' | b'\t')
            {
                i += 1;
            }
            Ok(i)
        }
        None => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "unexpected EOF in JSON",
        )),
    }
}

fn parse_usize_list(b: &[u8], mut i: usize) -> io::Result<(Vec<usize>, usize)> {
    i = skip_ws(b, i);
    if b.get(i) != Some(&b'[') {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "expected '['"));
    }
    i += 1;
    let mut vals = Vec::new();
    loop {
        i = skip_ws(b, i);
        if b.get(i) == Some(&b']') {
            return Ok((vals, i + 1));
        }
        let start = i;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
        let num_str = std::str::from_utf8(&b[start..i])
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let val: usize = num_str
            .parse()
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        vals.push(val);
        i = skip_ws(b, i);
        if b.get(i) == Some(&b',') {
            i += 1;
        }
    }
}

fn parse_safetensors_header(
    header: &str,
    payload_len: usize,
) -> io::Result<HashMap<String, TensorInfo>> {
    let b = header.as_bytes();
    let mut i = skip_ws(b, 0);
    if b.get(i) != Some(&b'{') {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "safetensors header must start with '{'",
        ));
    }
    i += 1;
    let mut map = HashMap::new();
    loop {
        i = skip_ws(b, i);
        if b.get(i) == Some(&b'}') {
            break;
        }
        let (key, next_i) = parse_str(b, i)?;
        i = skip_ws(b, next_i);
        if b.get(i) != Some(&b':') {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "expected ':'"));
        }
        i = skip_ws(b, i + 1);

        if key == "__metadata__" {
            i = skip_json_value(b, i)?;
        } else {
            if b.get(i) != Some(&b'{') {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "expected tensor object '{'",
                ));
            }
            i += 1;
            let mut dtype = String::new();
            let mut shape = Vec::new();
            let mut offsets = Vec::new();
            loop {
                i = skip_ws(b, i);
                if b.get(i) == Some(&b'}') {
                    i += 1;
                    break;
                }
                let (field, ni) = parse_str(b, i)?;
                i = skip_ws(b, ni);
                if b.get(i) != Some(&b':') {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "expected ':' in tensor object",
                    ));
                }
                i = skip_ws(b, i + 1);
                match field.as_str() {
                    "dtype" => {
                        let (dt, ni2) = parse_str(b, i)?;
                        dtype = dt;
                        i = ni2;
                    }
                    "shape" => {
                        let (sh, ni2) = parse_usize_list(b, i)?;
                        shape = sh;
                        i = ni2;
                    }
                    "data_offsets" => {
                        let (ofs, ni2) = parse_usize_list(b, i)?;
                        offsets = ofs;
                        i = ni2;
                    }
                    _ => {
                        i = skip_json_value(b, i)?;
                    }
                }
                i = skip_ws(b, i);
                if b.get(i) == Some(&b',') {
                    i += 1;
                }
            }
            if offsets.len() != 2 || offsets[1] > payload_len || offsets[0] > offsets[1] {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("invalid data_offsets for `{key}`"),
                ));
            }
            map.insert(
                key,
                TensorInfo {
                    dtype,
                    shape,
                    data_start: offsets[0],
                    data_end: offsets[1],
                },
            );
        }

        i = skip_ws(b, i);
        if b.get(i) == Some(&b',') {
            i += 1;
        }
    }
    Ok(map)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "linux")]
    #[test]
    fn tensor_view_survives_releasing_resident_pages() {
        use std::io::Write;
        use std::time::{SystemTime, UNIX_EPOCH};

        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("leansonic-mmap-{}-{stamp}", std::process::id()));
        let header = br#"{"weight":{"dtype":"U8","shape":[8192],"data_offsets":[0,8192]}}"#;
        let values: Vec<u8> = (0..8192).map(|i| (i % 251) as u8).collect();
        let mut file = std::fs::File::create_new(&path).unwrap();
        file.write_all(&(header.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(header).unwrap();
        file.write_all(&values).unwrap();
        drop(file);

        let tensors = MappedSafeTensors::open(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        let view = tensors.require("weight", "U8", &[8192]);
        for _ in 0..2 {
            assert_eq!(view.data, values);
            tensors.discard_resident_pages();
        }
        assert_eq!(view.data, values);
    }

    #[test]
    fn parses_safetensors_header_with_metadata() {
        let hdr = r#"{"__metadata__":{"format":"pt"},"w":{"dtype":"BF16","shape":[2,4],"data_offsets":[0,16]}}"#;
        let parsed = parse_safetensors_header(hdr, 16).unwrap();
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed["w"].dtype, "BF16");
        assert_eq!(parsed["w"].shape, vec![2, 4]);
        assert_eq!((parsed["w"].data_start, parsed["w"].data_end), (0, 16));
    }

    #[test]
    fn inward_page_align_and_coalesce_never_evict_host_boundary_pages() {
        // Synthetic contiguous shard:
        //   vram_a: [4096, 6000)
        //   vram_b: [6000, 10000)   (contiguous with vram_a -> merged [4096, 10000))
        //   host_spilled: [10000, 14000) (excluded! shares page [8192, 12288) with vram_b
        //                                 and page [12288, 16384) with vram_c)
        //   vram_c: [14000, 24576)
        let evicted =
            coalesce_and_inward_align(&[(4096, 6000), (6000, 10000), (14000, 24576)], 4096);
        // [4096, 10000) -> inward [4096, 8192) (preserves [8192, 12288) containing host_spilled!)
        // [14000, 24576) -> inward [16384, 24576) (preserves [12288, 16384) containing host_spilled!)
        assert_eq!(evicted, vec![(4096, 8192), (16384, 24576)]);
        for (s, e) in &evicted {
            assert_eq!(s % 4096, 0);
            assert_eq!(e % 4096, 0);
            // Strictly disjoint from every page overlapping host_spilled [10000, 14000) -> [8192, 16384)
            assert!(*e <= 8192 || *s >= 16384);
        }
        // Small sub-page VRAM tensor [4096, 6000) adjacent to host_spilled -> empty (no eviction)
        assert!(coalesce_and_inward_align(&[(4096, 6000)], 4096).is_empty());
    }

    #[test]
    fn red_green_1238_weight_map_rejects_path_traversal() {
        let dir = std::env::temp_dir().join(format!("ls_1238_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        for bad in [
            "../escape.safetensors",
            "/etc/passwd",
            "sub/../up.safetensors",
            "./ok.safetensors",
            "sub\\win.safetensors",
            "",
            "a\0b.safetensors",
            "/",
            "..",
        ] {
            let err = validate_relative_shard_name(&dir, bad).expect_err(bad);
            assert_eq!(err.kind(), io::ErrorKind::InvalidData, "bad={bad:?}");
            let idx = format!(
                r#"{{"weight_map":{{"w":{}}}}}"#,
                format_args!("\"{}\"", bad.replace('\\', "\\\\").replace('\0', "\\u0000"))
            );
            std::fs::write(dir.join("model.safetensors.index.json"), idx).expect("write idx");
            if !bad.contains('\0') {
                let open_err = ShardedSafeTensors::open_dir(&dir)
                    .err()
                    .expect("open_dir reject");
                assert_eq!(
                    open_err.kind(),
                    io::ErrorKind::InvalidData,
                    "open_dir bad={bad:?}"
                );
            }
        }
        assert_eq!(
            validate_relative_shard_name(&dir, "model-00001-of-00005.safetensors").expect("ok"),
            dir.join("model-00001-of-00005.safetensors")
        );
        assert_eq!(
            validate_relative_shard_name(&dir, "sub/shard.safetensors").expect("nested ok"),
            dir.join("sub/shard.safetensors")
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
