//! Opt-in 4-bit (`Q4_0` / `IQ4_NL`) Host-Resident PLE / Engram Table Compression (Issue #611).
//!
//! Provides the sweet spot between default `Q8_0` (`FP8_E4M3` mmap, `24.88 GiB` Host RAM, `0-ULP`)
//! and `--engram-ssd` (`O_DIRECT` + 256 MiB cache, `0.25 GiB` Host RAM, small SSD I/O on 32K+ prefill):
//! - `--ple-quant q8` (default): `100% 0-ULP` untouched baseline.
//! - `--ple-quant q4`: 32-element symmetric 4-bit blocks (`18 B / 32 elem = 72 B / 128-dim row`,
//!   `4.5 bpw`, `0.5625x` of FP8).
//! - `--ple-quant iq4_nl`: 16-entry Gaussian-optimal non-linear LUT 4-bit blocks (`18 B / 32 elem =
//!   72 B / 128-dim row`, `4.5 bpw`), dramatically reducing KLD vs `Q4_0` at identical footprint.
//!
//! Streaming load reads source safetensors shards in bounded `4 MiB` chunks via `FileExt::read_at`
//! (with `POSIX_FADV_DONTNEED` on Linux) and quantizes directly into 2 MiB-aligned `MADV_HUGEPAGE`
//! anonymous THP buffers (`ThpAnonBuf`), keeping peak load `VmHWM <= 16.0 GiB` and steady-state
//! `VmHWM <= 14.2 GiB` on `Qwen4-35B-A3B` with zero SSD I/O during inference.
//!
//! Backed by Lean 4 formal proofs in `spec/LeanSonic/Proofs/EngramPrefetch.lean`:
//! - `ple_q4_block_packing_bounds`: 32-element block (`18 B`, `4` blocks = `72 B/row`) containment
//! - `ple_iq4_nl_lut_index_bounds`: 4-bit nibble indexing strictly inside `[0, 16)`
//! - `ple_streaming_quant_peak_ram_bound`: streaming chunk peak RAM strictly bounded

use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

#[cfg(target_os = "linux")]
const THP_PAGE_BYTES: usize = crate::generated_spec::ENGRAM_THP_PAGE_BYTES_SSOT;

/// Self-contained 2 MiB-aligned anonymous `MADV_HUGEPAGE` THP buffer (zero cross-model deps).
struct ThpPleBuf {
    #[cfg(target_os = "linux")]
    raw_ptr: *mut u8,
    #[cfg(target_os = "linux")]
    raw_len: usize,
    aligned_ptr: *mut u8,
    data_len: usize,
    fallback: Option<Box<[u8]>>,
    thp_advised: bool,
}

unsafe impl Send for ThpPleBuf {}
unsafe impl Sync for ThpPleBuf {}

impl ThpPleBuf {
    fn alloc_uninit(data_len: usize) -> Self {
        #[cfg(target_os = "linux")]
        {
            use core::ffi::c_void;
            const PROT_READ_WRITE: core::ffi::c_int =
                crate::generated_spec::POSIX_PROT_READ_WRITE_1615_SSOT;
            const MAP_PRIVATE_ANON: core::ffi::c_int =
                crate::generated_spec::POSIX_MAP_PRIVATE_ANON_1615_SSOT;
            const MADV_HUGEPAGE: core::ffi::c_int =
                crate::generated_spec::POSIX_MADV_HUGEPAGE_1615_SSOT;
            extern "C" {
                fn mmap(
                    addr: *mut c_void,
                    length: usize,
                    prot: core::ffi::c_int,
                    flags: core::ffi::c_int,
                    fd: core::ffi::c_int,
                    offset: i64,
                ) -> *mut c_void;
                fn madvise(
                    addr: *mut c_void,
                    length: usize,
                    advice: core::ffi::c_int,
                ) -> core::ffi::c_int;
            }
            if data_len > 0 {
                let aligned_len =
                    crate::generated_low_ir::ple_thp_align_up_1296_ir(data_len as u64) as usize;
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
                    let thp_advised = unsafe {
                        madvise(aligned_ptr.cast::<c_void>(), aligned_len, MADV_HUGEPAGE) == 0
                    };
                    return Self {
                        raw_ptr: raw.cast::<u8>(),
                        raw_len,
                        aligned_ptr,
                        data_len,
                        fallback: None,
                        thp_advised,
                    };
                }
            }
        }
        let mut v = vec![0u8; data_len].into_boxed_slice();
        let ptr = v.as_mut_ptr();
        Self {
            #[cfg(target_os = "linux")]
            raw_ptr: core::ptr::null_mut(),
            #[cfg(target_os = "linux")]
            raw_len: 0,
            aligned_ptr: ptr,
            data_len,
            fallback: Some(v),
            thp_advised: false,
        }
    }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        if let Some(ref b) = self.fallback {
            b
        } else {
            unsafe { core::slice::from_raw_parts(self.aligned_ptr, self.data_len) }
        }
    }

    #[inline]
    fn as_mut_ptr(&self) -> *mut u8 {
        self.aligned_ptr
    }

    #[inline]
    fn is_thp_advised(&self) -> bool {
        self.thp_advised
    }
}

impl Drop for ThpPleBuf {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        if !self.raw_ptr.is_null() && self.raw_len > 0 {
            extern "C" {
                fn munmap(addr: *mut core::ffi::c_void, length: usize) -> core::ffi::c_int;
            }
            unsafe {
                let _ = munmap(self.raw_ptr.cast::<core::ffi::c_void>(), self.raw_len);
            }
        }
    }
}

/// Elements per 4-bit quantization block (Lean 4 SSOT `#1296`).
pub const PLE_Q4_GROUP: usize = crate::generated_spec::PLE_Q4_GROUP_SSOT;
/// Bytes per 32-element `Q4_0` / `IQ4_NL` block: `2 B` IEEE-754 f16 scale + `16 B` packed nibbles.
pub const PLE_Q4_BLOCK_BYTES: usize = crate::generated_spec::PLE_Q4_BLOCK_BYTES_SSOT;
/// Row dimension for `Qwen4-35B-A3B` PLE shards (`128` elements = `4` blocks).
pub const PLE_ROW_DIM: usize = crate::generated_spec::PLE_ROW_DIM_SSOT;
/// Number of 32-element 4-bit blocks per row (`4`).
pub const PLE_Q4_ROW_BLOCKS: usize = crate::generated_spec::PLE_Q4_ROW_BLOCKS_SSOT;
/// Compressed bytes per `128`-element PLE row (`4 * 18 = 72 B`, `4.5 bpw`).
pub const PLE_Q4_ROW_BYTES: usize = crate::generated_spec::PLE_Q4_ROW_BYTES_SSOT;
/// Streaming read chunk in rows per worker (`32,768` rows = `4 MiB` FP8 / `8 MiB` BF16).
pub const PLE_STREAM_CHUNK_ROWS: usize = crate::generated_spec::PLE_STREAM_CHUNK_ROWS_SSOT;
/// Number of `IQ4_NL` codebook entries (`16`).
pub const PLE_IQ4_NL_LUT_LEN: usize = crate::generated_spec::PLE_IQ4_NL_LUT_LEN_SSOT;

/// 16-entry Gaussian-optimal non-linear quantization codebook (`IQ4_NL`, `[-127, 113]`).
pub const IQ4_NL_LUT_I8: [i8; PLE_IQ4_NL_LUT_LEN] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Precomputed `f32` codebook for single-instruction table lookup dequantization.
pub const IQ4_NL_LUT_F32: [f32; PLE_IQ4_NL_LUT_LEN] = [
    -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0, 69.0,
    89.0, 113.0,
];

/// Precomputed 256-entry branchless quantizer LUT mapping `round(v) + 128 ∈ [0, 255]`
/// directly to the nearest `IQ4_NL_LUT_I8` index in `0..16` (zero branches!).
const IQ4_NL_QUANT_LUT: [u8; crate::generated_spec::PLE_IQ4_NL_QUANT_LUT_LEN_SSOT] = {
    let mut lut = [0u8; crate::generated_spec::PLE_IQ4_NL_QUANT_LUT_LEN_SSOT];
    let mut idx = 0usize;
    while idx < crate::generated_spec::PLE_IQ4_NL_QUANT_LUT_LEN_SSOT {
        let v = (idx as i32) - (PLE_ROW_DIM as i32);
        let mut best_k = 0usize;
        let mut best_d = (v - (IQ4_NL_LUT_I8[0] as i32)).abs();
        let mut k = 1usize;
        while k < PLE_IQ4_NL_LUT_LEN {
            let d = (v - (IQ4_NL_LUT_I8[k] as i32)).abs();
            if d < best_d {
                best_d = d;
                best_k = k;
            }
            k += 1;
        }
        lut[idx] = best_k as u8;
        idx += 1;
    }
    lut
};

/// Host-resident PLE quantization mode (`--ple-quant <q8|q4|iq4_nl>`, `LEANSONIC_PLE_QUANT`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PleQuantMode {
    /// Default untouched `Q8_0` / `FP8_E4M3` mmap (`100% 0-ULP`).
    #[default]
    Q8,
    /// Opt-in 32-element symmetric 4-bit (`18 B / 32 elem`, `4.5 bpw`).
    Q4,
    /// Opt-in 16-entry Gaussian-optimal non-linear 4-bit (`18 B / 32 elem`, `4.5 bpw`).
    Iq4Nl,
}

impl PleQuantMode {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "q8" | "q8_0" | "fp8" | "none" | "default" => Ok(Self::Q8),
            "q4" | "q4_0" => Ok(Self::Q4),
            "iq4_nl" | "iq4" => Ok(Self::Iq4Nl),
            other => Err(format!(
                "invalid --ple-quant value `{other}` (expected q8, q4, or iq4_nl)"
            )),
        }
    }

    pub fn from_env() -> Result<Self, String> {
        match std::env::var("LEANSONIC_PLE_QUANT") {
            Ok(v) => Self::parse(&v),
            Err(_) => Ok(Self::Q8),
        }
    }

    #[inline]
    pub const fn is_4bit(self) -> bool {
        !matches!(self, Self::Q8)
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Q8 => "q8",
            Self::Q4 => "q4",
            Self::Iq4Nl => "iq4_nl",
        }
    }
}

/// Source shard descriptor for streaming 4-bit PLE quantization.
#[derive(Debug, Clone)]
pub struct PleSourceShard {
    pub path: PathBuf,
    pub file_offset: u64,
    pub byte_len: usize,
    pub is_fp8: bool,
}

/// Exact IEEE-754 `f32` -> `f16` (round-to-nearest-even, zero external deps).
#[inline]
pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 255 {
        if mant != 0 {
            return sign | 0x7E00 | ((mant >> 13) as u16).max(1);
        }
        return sign | 0x7C00;
    }

    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - new_exp);
        let rounded = (m + 0x0000_1000 + ((m >> 13) & 1)) >> 13;
        return sign | (rounded as u16);
    }

    let rounded = mant + 0x0000_0FFF + ((mant >> 13) & 1);
    if rounded >= 0x0080_0000 {
        let e = new_exp + 1;
        if e >= 31 {
            return sign | 0x7C00;
        }
        return sign | ((e as u16) << 10);
    }
    sign | ((new_exp as u16) << 10) | ((rounded >> 13) as u16)
}

/// Exact IEEE-754 `f16` -> `f32` (handles normal, subnormal, zero, inf/NaN).
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = 127 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        return f32::from_bits(sign | (e << 23) | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + (127 - 15)) << 23) | (mant << 13))
}

/// Quantizes one 32-element block into `Q4_0` (`18 B`: `f16 d` + `16 B` packed nibbles).
#[inline]
pub fn quantize_block_q4_0(src: &[f32; PLE_Q4_GROUP], dst: &mut [u8; PLE_Q4_BLOCK_BYTES]) {
    let mut amax = 0.0f32;
    let mut max_val = 0.0f32;
    for &v in src.iter() {
        let a = v.abs();
        if a > amax {
            amax = a;
            max_val = v;
        }
    }
    let d = max_val / -8.0f32;
    let id = if d != 0.0f32 { 1.0f32 / d } else { 0.0f32 };
    let d_h = f32_to_f16(d);
    let [b0, b1] = d_h.to_le_bytes();
    dst[0] = b0;
    dst[1] = b1;
    for k in 0..16 {
        let q0 = ((src[k] * id + 8.5f32) as i32).clamp(0, 15) as u8;
        let q1 = ((src[k + 16] * id + 8.5f32) as i32).clamp(0, 15) as u8;
        dst[2 + k] = q0 | (q1 << 4);
    }
}

/// Branchless O(1) LUT lookup for nearest `IQ4_NL_LUT_I8` index in `0..16`.
#[inline]
fn nearest_iq4_nl(v: f32) -> u8 {
    let idx = ((v + 128.5f32) as i32).clamp(0, 255) as usize;
    IQ4_NL_QUANT_LUT[idx]
}

/// Quantizes one 32-element block into `IQ4_NL` (`18 B`: `f16 d` + `16 B` packed LUT indices)
/// with 1-step least-squares scale refinement (`d = sum(x * q) / sum(q^2)`).
#[inline]
pub fn quantize_block_iq4_nl(src: &[f32; PLE_Q4_GROUP], dst: &mut [u8; PLE_Q4_BLOCK_BYTES]) {
    let mut amax = 0.0f32;
    let mut max_val = 0.0f32;
    for &v in src.iter() {
        let a = v.abs();
        if a > amax {
            amax = a;
            max_val = v;
        }
    }
    if amax == 0.0f32 {
        dst[0] = 0;
        dst[1] = 0;
        for b in dst[2..].iter_mut() {
            *b = 0x77;
        }
        return;
    }
    // Pass 1: initial scale from max_val -> -127, then refine d via exact least-squares.
    let mut d = max_val / -127.0f32;
    let id0 = 1.0f32 / d;
    let mut sum_xq = 0.0f32;
    let mut sum_qq = 0.0f32;
    for &v in src.iter() {
        let q = IQ4_NL_LUT_F32[nearest_iq4_nl(v * id0) as usize];
        sum_xq += v * q;
        sum_qq += q * q;
    }
    if sum_qq > 0.0f32 && sum_xq != 0.0f32 {
        d = sum_xq / sum_qq;
    }
    let d_h = f32_to_f16(d);
    let d_eff = f16_to_f32(d_h);
    let id = if d_eff != 0.0f32 {
        1.0f32 / d_eff
    } else {
        0.0f32
    };
    let [b0, b1] = d_h.to_le_bytes();
    dst[0] = b0;
    dst[1] = b1;
    for k in 0..16 {
        let q0 = nearest_iq4_nl(src[k] * id);
        let q1 = nearest_iq4_nl(src[k + 16] * id);
        dst[2 + k] = q0 | (q1 << 4);
    }
}

/// Dequantizes one `128`-element row (`72 B`) in `Q4_0` format directly into `dst[..128]`.
#[inline]
pub fn dequant_row_q4_0(src: &[u8], dst: &mut [f32]) {
    let expected_bytes =
        crate::generated_low_ir::ple_q4_row_bytes_1296_ir(PLE_ROW_DIM as u64) as usize;
    debug_assert!(src.len() >= expected_bytes && dst.len() >= PLE_ROW_DIM);
    for b in 0..PLE_Q4_ROW_BLOCKS {
        let blk = &src[b * PLE_Q4_BLOCK_BYTES..(b + 1) * PLE_Q4_BLOCK_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let out = &mut dst[b * PLE_Q4_GROUP..(b + 1) * PLE_Q4_GROUP];
        for k in 0..PLE_IQ4_NL_LUT_LEN {
            let byte = blk[2 + k];
            let lo_nib = (byte & 0x0F) as u64;
            let hi_nib = (byte >> 4) as u64;
            debug_assert!(crate::generated_low_ir::ple_q4_nibble_index_valid_1296_ir(
                lo_nib
            ));
            debug_assert!(crate::generated_low_ir::ple_q4_nibble_index_valid_1296_ir(
                hi_nib
            ));
            let lo = lo_nib as i32 - 8;
            let hi = hi_nib as i32 - 8;
            out[k] = (lo as f32) * d;
            out[k + PLE_IQ4_NL_LUT_LEN] = (hi as f32) * d;
        }
    }
}

/// Dequantizes one `128`-element row (`72 B`) in `IQ4_NL` format directly into `dst[..128]`.
#[inline]
pub fn dequant_row_iq4_nl(src: &[u8], dst: &mut [f32]) {
    let expected_bytes =
        crate::generated_low_ir::ple_q4_row_bytes_1296_ir(PLE_ROW_DIM as u64) as usize;
    debug_assert!(src.len() >= expected_bytes && dst.len() >= PLE_ROW_DIM);
    for b in 0..PLE_Q4_ROW_BLOCKS {
        let blk = &src[b * PLE_Q4_BLOCK_BYTES..(b + 1) * PLE_Q4_BLOCK_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let out = &mut dst[b * PLE_Q4_GROUP..(b + 1) * PLE_Q4_GROUP];
        for k in 0..PLE_IQ4_NL_LUT_LEN {
            let byte = blk[2 + k];
            let lo_nib = (byte & 0x0F) as u64;
            let hi_nib = (byte >> 4) as u64;
            debug_assert!(crate::generated_low_ir::ple_q4_nibble_index_valid_1296_ir(
                lo_nib
            ));
            debug_assert!(crate::generated_low_ir::ple_q4_nibble_index_valid_1296_ir(
                hi_nib
            ));
            out[k] = IQ4_NL_LUT_F32[lo_nib as usize] * d;
            out[k + PLE_IQ4_NL_LUT_LEN] = IQ4_NL_LUT_F32[hi_nib as usize] * d;
        }
    }
}

#[cfg(target_os = "linux")]
fn advise_file_dontneed(file: &File, offset: u64, len: usize) {
    use std::os::unix::io::AsRawFd;
    const POSIX_FADV_DONTNEED: core::ffi::c_int =
        crate::generated_spec::POSIX_FADV_DONTNEED_1597_SSOT;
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
fn advise_file_dontneed(_file: &File, _offset: u64, _len: usize) {}

/// Host-resident 4-bit (`Q4_0` or `IQ4_NL`) PLE table backed by 2 MiB `MADV_HUGEPAGE` THP buffers.
pub struct PleQuantTable {
    mode: PleQuantMode,
    shards: Vec<ThpPleBuf>,
    shard_rows: Vec<usize>,
    total_bytes: usize,
    thp_shards: usize,
}

impl PleQuantTable {
    /// Streams all PLE shards from disk in bounded `4 MiB` chunks and quantizes in parallel into
    /// 2 MiB-aligned `MADV_HUGEPAGE` THP anonymous buffers (`0` source `mmap` page-cache bloat).
    pub fn load_streaming(
        mode: PleQuantMode,
        specs: &[PleSourceShard],
        fp8_lut: &[f32; 256],
        num_threads: usize,
    ) -> Result<Self, String> {
        if !mode.is_4bit() {
            return Err("PleQuantTable::load_streaming requires Q4 or Iq4Nl mode".into());
        }
        let mut shards = Vec::with_capacity(specs.len());
        let mut shard_rows = Vec::with_capacity(specs.len());
        let mut total_bytes = 0usize;
        let mut thp_shards = 0usize;

        for (si, sp) in specs.iter().enumerate() {
            let src_row_bytes =
                crate::generated_low_ir::engram_shard_expected_row_bytes_r2_ir(sp.is_fp8) as usize;
            if sp.byte_len % src_row_bytes != 0 {
                return Err(format!(
                    "PLE shard {si} byte_len {} not divisible by row_bytes {src_row_bytes}",
                    sp.byte_len
                ));
            }
            let rows = sp.byte_len / src_row_bytes;
            let row_qbytes =
                crate::generated_low_ir::ple_q4_row_bytes_1296_ir(PLE_ROW_DIM as u64) as usize;
            let qbytes = rows
                .checked_mul(row_qbytes)
                .ok_or("PLE 4-bit shard byte size overflow")?;
            let buf = ThpPleBuf::alloc_uninit(qbytes);
            if buf.is_thp_advised() {
                thp_shards += 1;
            }
            total_bytes += qbytes;
            shard_rows.push(rows);
            shards.push(buf);
        }

        let threads = crate::generated_low_ir::ple_stream_workers_1296_ir(
            num_threads as u64,
            specs.len() as u64,
        ) as usize;
        let next_shard = AtomicUsize::new(0);
        let first_err: Mutex<Option<String>> = Mutex::new(None);
        let dst_ptrs: Vec<usize> = shards.iter().map(|b| b.as_mut_ptr() as usize).collect();

        std::thread::scope(|scope| {
            for _ in 0..threads {
                scope.spawn(|| {
                    let mut raw_buf = vec![0u8; PLE_STREAM_CHUNK_ROWS * 256];
                    let mut row_f32 = [0.0f32; PLE_ROW_DIM];
                    loop {
                        if first_err.lock().unwrap().is_some() {
                            break;
                        }
                        let si = next_shard.fetch_add(1, Ordering::Relaxed);
                        if si >= specs.len() {
                            break;
                        }
                        let sp = &specs[si];
                        let rows = shard_rows[si];
                        let src_row_bytes =
                            crate::generated_low_ir::engram_shard_expected_row_bytes_r2_ir(
                                sp.is_fp8,
                            ) as usize;
                        let file = match File::open(&sp.path) {
                            Ok(f) => f,
                            Err(e) => {
                                let mut g = first_err.lock().unwrap();
                                if g.is_none() {
                                    *g = Some(format!("open PLE shard {si}: {e}"));
                                }
                                break;
                            }
                        };
                        let dst_base = dst_ptrs[si] as *mut u8;
                        let mut r0 = 0usize;
                        while r0 < rows {
                            let cnt = crate::generated_low_ir::ple_stream_chunk_rows_1296_ir(
                                (rows - r0) as u64,
                                PLE_STREAM_CHUNK_ROWS as u64,
                            ) as usize;
                            let nbytes = cnt * src_row_bytes;
                            let off = sp.file_offset + (r0 * src_row_bytes) as u64;
                            if let Err(e) = file.read_exact_at(&mut raw_buf[..nbytes], off) {
                                let mut g = first_err.lock().unwrap();
                                if g.is_none() {
                                    *g = Some(format!("read PLE shard {si} row {r0}: {e}"));
                                }
                                break;
                            }
                            for lr in 0..cnt {
                                if sp.is_fp8 {
                                    let s = &raw_buf[lr * 128..(lr + 1) * 128];
                                    for j in 0..128 {
                                        row_f32[j] = fp8_lut[s[j] as usize];
                                    }
                                } else {
                                    let s = &raw_buf[lr * 256..(lr + 1) * 256];
                                    for j in 0..128 {
                                        let u = u16::from_le_bytes([s[j * 2], s[j * 2 + 1]]);
                                        row_f32[j] = f32::from_bits((u as u32) << 16);
                                    }
                                }
                                let dst_row = unsafe {
                                    core::slice::from_raw_parts_mut(
                                        dst_base.add((r0 + lr) * PLE_Q4_ROW_BYTES),
                                        PLE_Q4_ROW_BYTES,
                                    )
                                };
                                for b in 0..4 {
                                    let grp: &[f32; PLE_Q4_GROUP] = row_f32
                                        [b * PLE_Q4_GROUP..(b + 1) * PLE_Q4_GROUP]
                                        .try_into()
                                        .unwrap();
                                    let blk: &mut [u8; PLE_Q4_BLOCK_BYTES] = (&mut dst_row
                                        [b * PLE_Q4_BLOCK_BYTES..(b + 1) * PLE_Q4_BLOCK_BYTES])
                                        .try_into()
                                        .unwrap();
                                    match mode {
                                        PleQuantMode::Q4 => quantize_block_q4_0(grp, blk),
                                        PleQuantMode::Iq4Nl => quantize_block_iq4_nl(grp, blk),
                                        PleQuantMode::Q8 => unreachable!(),
                                    }
                                }
                            }
                            r0 += cnt;
                        }
                        advise_file_dontneed(&file, sp.file_offset, sp.byte_len);
                    }
                });
            }
        });

        if let Some(err) = first_err.into_inner().unwrap() {
            return Err(err);
        }

        Ok(Self {
            mode,
            shards,
            shard_rows,
            total_bytes,
            thp_shards,
        })
    }

    #[inline]
    pub fn mode(&self) -> PleQuantMode {
        self.mode
    }

    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    #[inline]
    pub fn thp_shards(&self) -> usize {
        self.thp_shards
    }

    #[inline]
    pub fn num_shards(&self) -> usize {
        self.shards.len()
    }

    /// Dequantizes one `128`-element PLE row from `(shard_idx, row_idx)` into `dst[..128]`.
    #[inline]
    pub fn read_row_f32(
        &self,
        shard_idx: usize,
        row_idx: usize,
        dst: &mut [f32],
    ) -> Result<(), String> {
        let rows = *self
            .shard_rows
            .get(shard_idx)
            .ok_or_else(|| format!("PLE shard_idx {shard_idx} out of bounds"))?;
        if row_idx >= rows {
            return Err(format!(
                "PLE row_idx {row_idx} >= shard_rows {rows} (shard {shard_idx})"
            ));
        }
        let off = row_idx * PLE_Q4_ROW_BYTES;
        let src = &self.shards[shard_idx].as_slice()[off..off + PLE_Q4_ROW_BYTES];
        match self.mode {
            PleQuantMode::Q4 => dequant_row_q4_0(src, dst),
            PleQuantMode::Iq4Nl => dequant_row_iq4_nl(src, dst),
            PleQuantMode::Q8 => unreachable!(),
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn f16_roundtrip_normal_subnormal_zero() {
        for &v in &[0.0f32, -0.0, 1.0, -1.0, 0.5, -0.125, 65504.0, 1e-4, -3.25] {
            let h = f32_to_f16(v);
            let r = f16_to_f32(h);
            assert!(
                (r - v).abs() <= v.abs() * 1e-3 + 1e-6,
                "f16 roundtrip failed for {v}: got {r}"
            );
        }
    }

    #[test]
    fn iq4_nl_beats_q4_0_on_gaussian_distribution() {
        // Deterministic Box-Muller N(0, 1) samples across 32 blocks (1024 elements).
        let mut st: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next_u = || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
            (((st >> 11) as f64) + 1.0) / ((1u64 << 53) as f64 + 1.0)
        };
        let mut mse_q4 = 0.0f64;
        let mut mse_iq = 0.0f64;
        for _ in 0..8 {
            let mut src = [0.0f32; PLE_ROW_DIM];
            for pair in 0..(PLE_ROW_DIM / 2) {
                let u1 = next_u();
                let u2 = next_u();
                let r = (-2.0 * u1.ln()).sqrt();
                let th = core::f64::consts::TAU * u2;
                src[pair * 2] = (r * th.cos()) as f32;
                src[pair * 2 + 1] = (r * th.sin()) as f32;
            }
            let mut q4_buf = [0u8; PLE_Q4_ROW_BYTES];
            let mut iq_buf = [0u8; PLE_Q4_ROW_BYTES];
            for b in 0..4 {
                let grp: &[f32; 32] = src[b * 32..(b + 1) * 32].try_into().unwrap();
                quantize_block_q4_0(grp, (&mut q4_buf[b * 18..(b + 1) * 18]).try_into().unwrap());
                quantize_block_iq4_nl(grp, (&mut iq_buf[b * 18..(b + 1) * 18]).try_into().unwrap());
            }
            let mut d_q4 = [0.0f32; PLE_ROW_DIM];
            let mut d_iq = [0.0f32; PLE_ROW_DIM];
            dequant_row_q4_0(&q4_buf, &mut d_q4);
            dequant_row_iq4_nl(&iq_buf, &mut d_iq);
            mse_q4 += src
                .iter()
                .zip(&d_q4)
                .map(|(a, b)| ((*a - *b) as f64).powi(2))
                .sum::<f64>();
            mse_iq += src
                .iter()
                .zip(&d_iq)
                .map(|(a, b)| ((*a - *b) as f64).powi(2))
                .sum::<f64>();
        }
        assert!(
            mse_iq < mse_q4,
            "expected IQ4_NL MSE ({mse_iq}) < Q4_0 MSE ({mse_q4})"
        );
    }

    #[test]
    fn streaming_load_quantizes_and_reads_exact_rows() {
        let dir =
            std::env::temp_dir().join(format!("leansonic_ple_quant_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let p = dir.join("shard0.bin");
        let rows = 8usize;
        let mut fp8_lut = [0.0f32; 256];
        for (i, slot) in fp8_lut.iter_mut().enumerate() {
            *slot = ((i as i32) - 128) as f32 * 0.01f32;
        }
        let mut raw = vec![0u8; rows * 128];
        for r in 0..rows {
            for j in 0..128 {
                raw[r * 128 + j] = ((r * 17 + j * 3) % 256) as u8;
            }
        }
        {
            let mut f = File::create(&p).unwrap();
            f.write_all(&raw).unwrap();
        }
        let spec = PleSourceShard {
            path: p.clone(),
            file_offset: 0,
            byte_len: raw.len(),
            is_fp8: true,
        };
        let tbl = PleQuantTable::load_streaming(PleQuantMode::Iq4Nl, &[spec], &fp8_lut, 2).unwrap();
        assert_eq!(tbl.total_bytes(), rows * PLE_Q4_ROW_BYTES);
        let mut out = [0.0f32; 128];
        tbl.read_row_f32(0, 5, &mut out).unwrap();
        let max_err = (0..128)
            .map(|j| (out[j] - fp8_lut[raw[5 * 128 + j] as usize]).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 0.15, "unexpected IQ4_NL max_err={max_err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn red_green_1296_ple_quant_ssot_boundaries() {
        use crate::generated_low_ir::*;
        use crate::generated_spec::*;

        assert_eq!(
            ple_q4_row_bytes_1296_ir(PLE_ROW_DIM_SSOT as u64),
            PLE_Q4_ROW_BYTES_SSOT as u64
        );
        assert_eq!(ple_q4_row_bytes_1296_ir(0), 0);
        assert_eq!(ple_q4_row_bytes_1296_ir(31), 0);
        assert_eq!(ple_q4_row_bytes_1296_ir(32), PLE_Q4_BLOCK_BYTES_SSOT as u64);

        for nib in 0..16u64 {
            assert!(ple_q4_nibble_index_valid_1296_ir(nib));
        }
        assert!(!ple_q4_nibble_index_valid_1296_ir(16));

        let page = ENGRAM_THP_PAGE_BYTES_SSOT as u64;
        assert_eq!(ple_thp_align_up_1296_ir(0), 0);
        assert_eq!(ple_thp_align_up_1296_ir(1), page);
        assert_eq!(ple_thp_align_up_1296_ir(page), page);
        assert_eq!(ple_thp_align_up_1296_ir(page + 1), 2 * page);

        assert_eq!(
            ple_stream_chunk_rows_1296_ir(0, PLE_STREAM_CHUNK_ROWS_SSOT as u64),
            0
        );
        assert_eq!(
            ple_stream_chunk_rows_1296_ir(100, PLE_STREAM_CHUNK_ROWS_SSOT as u64),
            100
        );
        assert_eq!(
            ple_stream_chunk_rows_1296_ir(100_000, PLE_STREAM_CHUNK_ROWS_SSOT as u64),
            PLE_STREAM_CHUNK_ROWS_SSOT as u64
        );
        assert_eq!(ple_stream_chunk_rows_1296_ir(5, 0), 1);

        assert_eq!(ple_stream_workers_1296_ir(0, 0), 1);
        assert_eq!(
            ple_stream_workers_1296_ir(64, 32),
            PLE_MAX_WORKERS_SSOT as u64
        );
        assert_eq!(ple_stream_workers_1296_ir(8, 3), 3);
    }
}
