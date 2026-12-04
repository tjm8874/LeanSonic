//! Real `Qwen3.8-Flash-Next` / `Qwen4Exp` (`106 GB` 22-Shard `safetensors`) Full-GPU Blackwell Engine.
//!
//! Architecture (`48` layers, `D = 2560`, `hc_count = 4`, `512` experts `Top-10` + Shared Expert):
//! - Group-32 4-bit affine (`uint4` `LDG.E.128` = 32 nibbles + BF16 / lossless `24-bit` Z24 scale/bias)
//!   across projections, Hyper-Connection mixers, `lm_head` (`248,320 × 2,560`), and `512`-expert MoE.
//! - Zero-loss (`0.000000-ULP`) `24-bit` (`lo_u16 + hi_u8`) `(scale, bias)` GPU packing (`1,425 MiB`/layer
//!   vs `1,500 MiB`/layer = `-3.52 GiB` VRAM) + `PinnedHostBuf` `embed_tokens` (`-0.49 GiB` VRAM) +
//!   dynamic QSA KV cache growth (with elastic `Vram -> HostPinned` demotion at ultra-long contexts),
//!   unlocking **`48/48` full GDDR7 VRAM residency (`0` PCIe spill)** on `RTX PRO 5000 72GB`.
//! - Layer 1 (`ple_layer_ids = [2]`) `29.80 GiB` (`320M` rows × `160` dims) 3-Gram Host `Engram`/`PLE`
//!   table mapped zero-copy via POSIX `mmap` with pre-resolved shard slices (`0` HashMap lookups/step),
//!   dequantized (`16` heads = `10 KiB`) into a 256-slot pinned host ring, and streamed via `cuMemcpyHtoDAsync_v2`.
//! - Programmatic Dependent Launch (`PDL`) + 48-Layer `CUDA Graph` capture (`decode_graph` + `prefill_graph`).
//! - Grouped Z24 MoE work-item scheduling, single-PCIe-read spilled MoE, and `2-CTA/SM` XOR-swizzled
//!   K-sliced `0-ULP` grouped MoE (`#314`, inspired by TensorFold `ashhart/TensorFold`, MIT — PR #5602 by `@shantanugoel`).

#[path = "qwen38_dense_plane.rs"]
mod dense_plane;
use dense_plane::Plane;
#[path = "qwen38_expert_weight.rs"]
mod expert_weight;
use expert_weight::ExpertWeight;
#[path = "qwen38_expert_parameter.rs"]
mod expert_parameter;
use expert_parameter::ExpertParameter;

use core::ffi::c_void;
use std::ffi::CString;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use crate::cuda_ffi::{
    check_cu, compile_cuda_to_ptx_nvrtc, CUdeviceptr, CUevent, CUfunction, CUlaunchAttribute,
    CUlaunchConfig, CUmodule, CUstream, CapturedGraphExec, CudaContextHandle, DeviceBuf,
    PinnedHostBuf, CU_EVENT_DISABLE_TIMING,
};
use crate::flist_quant::build_flist_gauss_i8_lut;
use crate::inkling2_flist::{load_flist_kernels, FlistExpertMatrixGpu, FlistModuleFns};
use crate::qwen38_engram::{
    make_pinned, make_resident, EngramBytes, EngramPolicy, GpuEngramEngine, Q38PleMetaGpu,
    Q38ShardGpuDesc, COMPACT16_PLE_BYTES, PLE_BATCH_RING_SLOTS,
};
use crate::safetensors::ShardedSafeTensors;

const CUDA_HEADER_SRC: &str = include_str!("../../../kernels/include/leansonic_verified.cuh");
const CUDA_QWEN38_SRC: &str = include_str!("../../../kernels/qwen38_sm120.cu");

pub const Q38_D: usize = 2560;
pub const Q38_HC: usize = 4;
pub const Q38_HC_D: usize = 10_240;
pub const Q38_HC_LOW: usize = 320;
pub const Q38_LAYERS: usize = 48;
pub const Q38_VOCAB: usize = 248_320;
pub const Q38_EXP: usize = 512;
pub const Q38_TOP_K: usize = 10;
pub const Q38_MOE_FF: usize = 640;
pub const Q38_PLE_SHARDS: usize = 128;
pub const Q38_PLE_SHARD_ROWS: i64 = 2_500_012;
pub const Q38_PLE_EOS_ID: i64 = 248_044;
pub const Q38_MAX_BATCH: usize = 64;
pub const Q38_MAX_VERIFY_BATCH: usize = 16;
const PLE_RING_SLOTS: usize = 256;

// Uncompressed `1,500 MiB` `switch_mlp` layer slab fallback offsets
const SW_W_BYTES: usize = 419_430_400; // 400 MiB
const SW_SB_BYTES: usize = 52_428_800; //  50 MiB
const SW_PROJ_BYTES: usize = SW_W_BYTES + 2 * SW_SB_BYTES; // 500 MiB
const SW_LAYER_BYTES: usize = 3 * SW_PROJ_BYTES; // 1,500 MiB

const OFF_GATE_W: usize = 0;
const OFF_GATE_SC: usize = SW_W_BYTES;
const OFF_GATE_BI: usize = SW_W_BYTES + SW_SB_BYTES;
const OFF_UP_W: usize = SW_PROJ_BYTES;
const OFF_UP_SC: usize = SW_PROJ_BYTES + SW_W_BYTES;
const OFF_UP_BI: usize = SW_PROJ_BYTES + SW_W_BYTES + SW_SB_BYTES;
const OFF_DOWN_W: usize = 2 * SW_PROJ_BYTES;
const OFF_DOWN_SC: usize = 2 * SW_PROJ_BYTES + SW_W_BYTES;
const OFF_DOWN_BI: usize = 2 * SW_PROJ_BYTES + SW_W_BYTES + SW_SB_BYTES;

// `0-ULP` lossless `24-bit` (`Z24`: `50 MiB` `lo_u32` + `25 MiB` `hi_u32`) `1,425 MiB` `switch_mlp` slab
const SW_GROUPS_PER_PROJ: usize = 26_214_400; // `512 * 640 * 80 == 512 * 2560 * 20`
const SW_Z24_LO_BYTES: usize = SW_GROUPS_PER_PROJ * 2; // 50 MiB
const SW_Z24_HI_BYTES: usize = SW_GROUPS_PER_PROJ; // 25 MiB
const SW_Z24_PROJ_BYTES: usize = SW_W_BYTES + SW_Z24_LO_BYTES + SW_Z24_HI_BYTES; // 475 MiB
const SW_Z24_LAYER_BYTES: usize = 3 * SW_Z24_PROJ_BYTES; // 1,425 MiB

const ZOFF_GATE_W: usize = 0;
const ZOFF_GATE_LO: usize = SW_W_BYTES;
const ZOFF_GATE_HI: usize = SW_W_BYTES + SW_Z24_LO_BYTES;
const ZOFF_UP_W: usize = SW_Z24_PROJ_BYTES;
const ZOFF_UP_LO: usize = SW_Z24_PROJ_BYTES + SW_W_BYTES;
const ZOFF_UP_HI: usize = SW_Z24_PROJ_BYTES + SW_W_BYTES + SW_Z24_LO_BYTES;
const ZOFF_DOWN_W: usize = 2 * SW_Z24_PROJ_BYTES;
const ZOFF_DOWN_LO: usize = 2 * SW_Z24_PROJ_BYTES + SW_W_BYTES;
const ZOFF_DOWN_HI: usize = 2 * SW_Z24_PROJ_BYTES + SW_W_BYTES + SW_Z24_LO_BYTES;

// Byte offsets inside the `30,720,000`-byte (`29.30 MiB`) compact `Top-10` staging slab (`MmapCompact`)
const EX_W_BYTES: usize = SW_W_BYTES / Q38_EXP; // 819,200 B
const EX_SB_BYTES: usize = SW_SB_BYTES / Q38_EXP; // 102,400 B
const COMPACT_W_BYTES: usize = Q38_TOP_K * EX_W_BYTES;
const COMPACT_SB_BYTES: usize = Q38_TOP_K * EX_SB_BYTES;
const COMPACT_PROJ_BYTES: usize = COMPACT_W_BYTES + 2 * COMPACT_SB_BYTES;
const COMPACT_TOTAL_BYTES: usize = 3 * COMPACT_PROJ_BYTES;

const COFF_GATE_W: usize = 0;
const COFF_GATE_SC: usize = COMPACT_W_BYTES;
const COFF_GATE_BI: usize = COMPACT_W_BYTES + COMPACT_SB_BYTES;
const COFF_UP_W: usize = COMPACT_PROJ_BYTES;
const COFF_UP_SC: usize = COMPACT_PROJ_BYTES + COMPACT_W_BYTES;
const COFF_UP_BI: usize = COMPACT_PROJ_BYTES + COMPACT_W_BYTES + COMPACT_SB_BYTES;
const COFF_DOWN_W: usize = 2 * COMPACT_PROJ_BYTES;
const COFF_DOWN_SC: usize = 2 * COMPACT_PROJ_BYTES + COMPACT_W_BYTES;
const COFF_DOWN_BI: usize = 2 * COMPACT_PROJ_BYTES + COMPACT_W_BYTES + COMPACT_SB_BYTES;

macro_rules! kargs {
    ($($arg:ident),+ $(,)?) => {
        [ $(core::ptr::from_mut(&mut $arg).cast::<c_void>()),+ ]
    };
}

#[path = "qwen38_gdn_wy.rs"]
pub(crate) mod gdn_wy;
#[path = "qwen38_hybrid_spilled.rs"]
mod hybrid_spilled;
#[path = "qwen38_prefill.rs"]
pub(crate) mod prefill;
#[path = "qwen38_qsa.rs"]
pub(crate) mod qsa;

#[inline]
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Losslessly (`0-ULP`) packs `n_groups` (`n_groups % 4 == 0`) BF16 `(scale, bias)` pairs into
/// `lo_u32_out` (`n_groups / 2` `u32`s) and `hi_u32_out` (`n_groups / 4` `u32`s) whenever all
/// non-zero normal exponents fit in `<= 15` consecutive exponents (`[min_exp .. min_exp + 14]`)
/// with zero subnormals / NaN / Inf. Returns `Some((base_sc_m1, base_bi_m1))` on exact fit.
pub fn pack_z24_sb_slice(
    sc_bytes: &[u8],
    bi_bytes: &[u8],
    lo_u32_out: &mut [u32],
    hi_u32_out: &mut [u32],
) -> Option<(u8, u8)> {
    assert_eq!(sc_bytes.len(), bi_bytes.len());
    assert_eq!(sc_bytes.len() % 8, 0);
    let n_groups = sc_bytes.len() / 2;
    assert_eq!(lo_u32_out.len(), n_groups / 2);
    assert_eq!(hi_u32_out.len(), n_groups / 4);

    let scan_range = |bytes: &[u8]| -> Option<(u8, u8)> {
        let n_threads = if bytes.len() >= (1 << 20) { 8 } else { 1 };
        let chunk_len = ((bytes.len() / 2).div_ceil(n_threads) * 2).max(2);
        let parts: Vec<Option<(u8, u8)>> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_threads);
            for chunk in bytes.chunks(chunk_len) {
                handles.push(s.spawn(move || {
                    let mut mn = 255u8;
                    let mut mx = 0u8;
                    for pair in chunk.as_chunks::<2>().0 {
                        let u = u16::from_le_bytes(*pair);
                        let exp = ((u >> 7) & 0xFF) as u8;
                        let mant = (u & 0x7F) as u8;
                        if exp == 255 {
                            return None;
                        }
                        if exp == 0 {
                            if mant != 0 {
                                return None;
                            }
                        } else {
                            if exp < mn {
                                mn = exp;
                            }
                            if exp > mx {
                                mx = exp;
                            }
                        }
                    }
                    Some((mn, mx))
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        let mut gmin = 255u8;
        let mut gmax = 0u8;
        for p in parts {
            let (mn, mx) = p?;
            if mn < gmin {
                gmin = mn;
            }
            if mx > gmax {
                gmax = mx;
            }
        }
        if gmin > gmax {
            // All elements are `±0.0`; any `base_m1` works since `code4 == 0` decodes to `exp = 0`.
            return Some((1, 1));
        }
        if gmax - gmin > 14 {
            return None;
        }
        Some((gmin, gmax))
    };

    let (min_sc, _) = scan_range(sc_bytes)?;
    let (min_bi, _) = scan_range(bi_bytes)?;
    let base_sc_m1 = min_sc - 1;
    let base_bi_m1 = min_bi - 1;

    let n_quads = n_groups / 4;
    let n_threads = if n_quads >= (1 << 18) { 8 } else { 1 };
    let quads_per_thread = n_quads.div_ceil(n_threads).max(1);

    let lo_addr = lo_u32_out.as_mut_ptr() as usize;
    let hi_addr = hi_u32_out.as_mut_ptr() as usize;

    std::thread::scope(|s| {
        for t in 0..n_threads {
            let q_start = t * quads_per_thread;
            if q_start >= n_quads {
                break;
            }
            let q_end = (q_start + quads_per_thread).min(n_quads);
            let sc_sub = &sc_bytes[q_start * 8..q_end * 8];
            let bi_sub = &bi_bytes[q_start * 8..q_end * 8];
            s.spawn(move || unsafe {
                let lo_ptr = (lo_addr as *mut u32).add(q_start * 2);
                let hi_ptr = (hi_addr as *mut u32).add(q_start);
                for q in 0..(q_end - q_start) {
                    let mut lo_vals = [0u16; 4];
                    let mut hi_vals = [0u8; 4];
                    for sub in 0..4usize {
                        let b_off = q * 8 + sub * 2;
                        let sc_u = u16::from_le_bytes([sc_sub[b_off], sc_sub[b_off + 1]]);
                        let bi_u = u16::from_le_bytes([bi_sub[b_off], bi_sub[b_off + 1]]);

                        let sc_sm = (((sc_u >> 8) & 0x80) | (sc_u & 0x7F)) as u8;
                        let sc_exp = ((sc_u >> 7) & 0xFF) as u8;
                        let sc_c = if sc_exp == 0 { 0 } else { sc_exp - base_sc_m1 };

                        let bi_sm = (((bi_u >> 8) & 0x80) | (bi_u & 0x7F)) as u8;
                        let bi_exp = ((bi_u >> 7) & 0xFF) as u8;
                        let bi_c = if bi_exp == 0 { 0 } else { bi_exp - base_bi_m1 };

                        lo_vals[sub] = ((bi_sm as u16) << 8) | (sc_sm as u16);
                        hi_vals[sub] = (bi_c << 4) | sc_c;
                    }
                    *lo_ptr.add(q * 2) = (lo_vals[0] as u32) | ((lo_vals[1] as u32) << 16);
                    *lo_ptr.add(q * 2 + 1) = (lo_vals[2] as u32) | ((lo_vals[3] as u32) << 16);
                    *hi_ptr.add(q) = u32::from_le_bytes(hi_vals);
                }
            });
        }
    });

    Some((base_sc_m1, base_bi_m1))
}

/// CPU reference mirror of CUDA `load_z24_sb_pair` (`0-ULP` bit-identity verification).
#[inline]
pub fn decode_z24_sb_pair_ref(
    lo_u32: &[u32],
    hi_u32: &[u32],
    idx: usize,
    base_sc_m1: u8,
    base_bi_m1: u8,
) -> (f32, f32) {
    let lo_pair = lo_u32[idx >> 1];
    let lo16 = (lo_pair >> ((idx & 1) * 16)) & 0xFFFF;
    let hi_quad = hi_u32[idx >> 2];
    let hi8 = (hi_quad >> ((idx & 3) * 8)) & 0xFF;

    let sc_sm = lo16 & 0xFF;
    let sc_c = hi8 & 0xF;
    let sc_exp = if sc_c == 0 {
        0
    } else {
        (base_sc_m1 as u32) + sc_c
    };
    let sc = f32::from_bits(((sc_sm & 0x80) << 24) | (sc_exp << 23) | ((sc_sm & 0x7F) << 16));

    let bi_sm = lo16 >> 8;
    let bi_c = hi8 >> 4;
    let bi_exp = if bi_c == 0 {
        0
    } else {
        (base_bi_m1 as u32) + bi_c
    };
    let bi = f32::from_bits(((bi_sm & 0x80) << 24) | (bi_exp << 23) | ((bi_sm & 0x7F) << 16));
    (sc, bi)
}

fn concat_bytes(slices: &[&[u8]]) -> Vec<u8> {
    let total: usize = slices.iter().map(|s| s.len()).sum();
    let mut out = Vec::with_capacity(total);
    for s in slices {
        out.extend_from_slice(s);
    }
    out
}

fn f32_slice_bytes(v: &[f32]) -> &[u8] {
    unsafe { core::slice::from_raw_parts(v.as_ptr().cast::<u8>(), core::mem::size_of_val(v)) }
}

fn u32_slice_bytes(v: &[u32]) -> &[u8] {
    unsafe { core::slice::from_raw_parts(v.as_ptr().cast::<u8>(), core::mem::size_of_val(v)) }
}

fn parallel_copy_into_pinned(dst_base: *mut u8, slices: &[(usize, &[u8])]) {
    let base_addr = dst_base as usize;
    std::thread::scope(|s| {
        for &(off, bytes) in slices {
            let n_chunks = if bytes.len() >= 200_000_000 { 4 } else { 1 };
            let chunk_sz = bytes.len().div_ceil(n_chunks);
            for c in 0..n_chunks {
                let start = c * chunk_sz;
                if start >= bytes.len() {
                    break;
                }
                let end = (start + chunk_sz).min(bytes.len());
                let sub = &bytes[start..end];
                let dst_addr = base_addr + off + start;
                s.spawn(move || unsafe {
                    core::ptr::copy_nonoverlapping(sub.as_ptr(), dst_addr as *mut u8, sub.len());
                });
            }
        }
    });
}

fn available_host_ram_bytes() -> usize {
    if let Ok(txt) = std::fs::read_to_string("/proc/meminfo") {
        for line in txt.lines() {
            if let Some(rest) = line.strip_prefix("MemAvailable:") {
                if let Some(kb_str) = rest.split_whitespace().next() {
                    if let Ok(kb) = kb_str.parse::<usize>() {
                        return kb.saturating_mul(1024);
                    }
                }
            }
        }
    }
    0
}

#[cfg(target_os = "linux")]
fn advise_willneed_slice(bytes: &[u8]) {
    unsafe extern "C" {
        fn madvise(addr: *mut c_void, length: usize, advice: i32) -> i32;
    }
    const MADV_WILLNEED: i32 = 3;
    let page = 4096usize;
    let start = (bytes.as_ptr() as usize) & !(page - 1);
    let end = ((bytes.as_ptr() as usize) + bytes.len() + page - 1) & !(page - 1);
    if end > start {
        unsafe {
            let _ = madvise(start as *mut c_void, end - start, MADV_WILLNEED);
        }
    }
}

#[cfg(not(target_os = "linux"))]
fn advise_willneed_slice(_bytes: &[u8]) {}

struct MappedEmbedding {
    w: PinnedHostBuf,
    sc: PinnedHostBuf,
    bi: Option<PinnedHostBuf>,
}

impl MappedEmbedding {
    fn bias_ptr(&self) -> CUdeviceptr {
        self.bi.as_ref().map_or(0, |bias| bias.dev_ptr)
    }

    fn from_sharded(
        ctx: &Arc<CudaContextHandle>,
        st: &ShardedSafeTensors,
        prefix: &str,
        rows: usize,
        cols: usize,
    ) -> Result<Self, String> {
        let key = format!("{prefix}.weight");
        let tensor = st.get(&key).ok_or_else(|| format!("missing {key}"))?;
        let q8 = tensor.dtype != "U32";
        if !q8 && (tensor.shape != [rows, cols / 8] || tensor.data.len() != rows * cols / 2) {
            return Err(format!("invalid embedding tensor {key}"));
        }
        let pin = |data: &[u8]| -> Result<PinnedHostBuf, String> {
            let buffer = PinnedHostBuf::alloc_uninit(ctx, data.len())?;
            parallel_copy_into_pinned(buffer.host_ptr, &[(0, data)]);
            Ok(buffer)
        };
        let w = if q8 {
            pin(Plane::Codes.read(tensor, rows, cols)?.as_ref())?
        } else {
            pin(tensor.data)?
        };
        let scale_key = format!("{prefix}.scales");
        let scales = st
            .get(&scale_key)
            .ok_or_else(|| format!("missing {scale_key}"))?;
        let sc = pin(Plane::Scales.read(scales, rows, cols / 32)?.as_ref())?;
        let bi = if q8 {
            None
        } else {
            Some(pin(st
                .require(&format!("{prefix}.biases"), "BF16", &[rows, cols / 32])
                .data)?)
        };
        Ok(Self { w, sc, bi })
    }
}

struct Q4LinearGpu {
    w: DeviceBuf,
    sc: DeviceBuf,
    bi: DeviceBuf,
    rows: i32,
    cols: i32,
}

impl Q4LinearGpu {
    fn from_sharded(
        ctx: &Arc<CudaContextHandle>,
        st: &ShardedSafeTensors,
        prefix: &str,
        rows: usize,
        cols: usize,
    ) -> Result<Self, String> {
        let w_tv = st.require(&format!("{prefix}.weight"), "U32", &[rows, cols / 8]);
        let sc_tv = st.require(&format!("{prefix}.scales"), "BF16", &[rows, cols / 32]);
        let bi_tv = st.require(&format!("{prefix}.biases"), "BF16", &[rows, cols / 32]);
        Ok(Self {
            w: DeviceBuf::from_host_bytes(ctx, w_tv.data)?,
            sc: DeviceBuf::from_host_bytes(ctx, sc_tv.data)?,
            bi: DeviceBuf::from_host_bytes(ctx, bi_tv.data)?,
            rows: rows as i32,
            cols: cols as i32,
        })
    }

    fn from_sharded_concat(
        ctx: &Arc<CudaContextHandle>,
        st: &ShardedSafeTensors,
        items: &[(&str, usize)],
        cols: usize,
    ) -> Result<Self, String> {
        let mut w_parts = Vec::with_capacity(items.len());
        let mut sc_parts = Vec::with_capacity(items.len());
        let mut bi_parts = Vec::with_capacity(items.len());
        let mut total_rows = 0usize;
        for &(prefix, r) in items {
            w_parts.push(
                st.require(&format!("{prefix}.weight"), "U32", &[r, cols / 8])
                    .data,
            );
            sc_parts.push(
                st.require(&format!("{prefix}.scales"), "BF16", &[r, cols / 32])
                    .data,
            );
            bi_parts.push(
                st.require(&format!("{prefix}.biases"), "BF16", &[r, cols / 32])
                    .data,
            );
            total_rows += r;
        }
        Ok(Self {
            w: DeviceBuf::from_host_bytes(ctx, &concat_bytes(&w_parts))?,
            sc: DeviceBuf::from_host_bytes(ctx, &concat_bytes(&sc_parts))?,
            bi: DeviceBuf::from_host_bytes(ctx, &concat_bytes(&bi_parts))?,
            rows: total_rows as i32,
            cols: cols as i32,
        })
    }
}

enum DenseProjection {
    Q4(Q4LinearGpu),
    Q8 {
        weights: DeviceBuf,
        scales: DeviceBuf,
        rows: i32,
        cols: i32,
        kernel: CUfunction,
        batch_kernel: Option<CUfunction>,
    },
}

impl DenseProjection {
    fn planes(&self) -> (CUdeviceptr, CUdeviceptr, CUdeviceptr) {
        match self {
            Self::Q4(m) => (m.w.ptr, m.sc.ptr, m.bi.ptr),
            Self::Q8 {
                weights, scales, ..
            } => (weights.ptr, scales.ptr, 0),
        }
    }

    fn load(
        ctx: &Arc<CudaContextHandle>,
        st: &ShardedSafeTensors,
        module: CUmodule,
        items: &[(&str, usize)],
        cols: usize,
    ) -> Result<Self, String> {
        let mut weights = Vec::with_capacity(items.len());
        let mut scales = Vec::with_capacity(items.len());
        for &(prefix, rows) in items {
            let key = format!("{prefix}.weight");
            let w = st.get(&key).ok_or_else(|| format!("missing {key}"))?;
            if w.dtype == "U32" {
                continue;
            }
            let skey = format!("{prefix}.scales");
            let sc = st.get(&skey).ok_or_else(|| format!("missing {skey}"))?;
            if !cols.is_multiple_of(32) {
                return Err(format!("invalid group width for Q8 projection {prefix}"));
            }
            weights.push(Plane::Codes.read(w, rows, cols)?);
            scales.push(Plane::Scales.read(sc, rows, cols / 32)?);
        }
        if weights.is_empty() {
            let linear = if let [(prefix, rows)] = items {
                Q4LinearGpu::from_sharded(ctx, st, prefix, *rows, cols)?
            } else {
                Q4LinearGpu::from_sharded_concat(ctx, st, items, cols)?
            };
            return Ok(Self::Q4(linear));
        }
        if weights.len() != items.len() {
            return Err("mixed Q4/Q8 in one fused projection".into());
        }
        let upload = |planes: &[std::borrow::Cow<'_, [u8]>]| match planes {
            [one] => DeviceBuf::from_host_bytes(ctx, one),
            many => DeviceBuf::from_host_bytes(ctx, &many.concat()),
        };
        // Only `cols == 10240` benefits from `40 KiB` full-input SMEM staging; `cols == 6144`
        // stays faster on `q38_dense_q8_gemv` (`Tile = 640`, `10 KiB` SMEM -> `64 KiB` L1!).
        let long_kernel = if cols == 10240 {
            optional_module_function(ctx, module, "q38_dense_q8_gemv_long")?
        } else {
            None
        };
        Ok(Self::Q8 {
            kernel: match long_kernel {
                Some(kernel) => kernel,
                None => module_function(ctx, module, "q38_dense_q8_gemv")?,
            },
            batch_kernel: optional_module_function(ctx, module, "q38_dense_q8_gemm_b4")?,
            weights: upload(&weights)?,
            scales: upload(&scales)?,
            rows: items.iter().map(|(_, rows)| *rows).sum::<usize>() as i32,
            cols: cols as i32,
        })
    }
}

struct HyperConnGpu {
    hc_norm: DeviceBuf,
    projections: HyperProjections,
}

enum HyperProjections {
    Q4 {
        down: Q4LinearGpu,
        up: Q4LinearGpu,
        inject: Option<Q4LinearGpu>,
    },
    Q8 {
        down_weights: DeviceBuf,
        down_scales: DeviceBuf,
        up_weights: DeviceBuf,
        up_scales: DeviceBuf,
        rows: i32,
        down_kernel: CUfunction,
        up_kernel: CUfunction,
    },
}

enum AttentionBranchGpu {
    Gdn {
        in_all: DenseProjection,
        out_proj: DenseProjection,
        conv_w4: DeviceBuf,
        a_log: DeviceBuf,
        dt_bias: DeviceBuf,
        norm_w: DeviceBuf,
        conv_hist3: DeviceBuf,
        state_f32: DeviceBuf,
    },
    Qsa {
        qkv_idx: DenseProjection,
        o_proj: DenseProjection,
        q_norm_w: DeviceBuf,
        k_norm_w: DeviceBuf,
        idx_q_norm_w: DeviceBuf,
        idx_k_norm_w: DeviceBuf,
        k_cache_fp16: DeviceBuf,
        v_cache_fp16: DeviceBuf,
        k_scales_f16: Option<DeviceBuf>,
        v_scales_f16: Option<DeviceBuf>,
        idx_raw_k_cache: DeviceBuf,
        idx_block_k_cache: DeviceBuf,
    },
}

#[derive(Clone, Copy)]
struct Z24LayerBases {
    up_packed_m1: u32,   // `[gate_sc | (gate_bi<<8) | (up_sc<<16) | (up_bi<<24)]`
    down_packed_m1: u32, // `[down_sc | (down_bi<<8)]`
}

#[path = "qwen38_mixed.rs"]
mod mixed;
use mixed::{LayerExpertPlan, MixedExperts, MixedPlacementPlan};

struct FlistQ38Scratch {
    ctx: Arc<CudaContextHandle>,
    cap_b: usize,
    d_x_q: DeviceBuf,                 // [cap_b, 20 * 32] i32
    d_x_sc: DeviceBuf,                // [cap_b, 20] f32
    d_gu_out: DeviceBuf,              // [cap_b * 10, 1280] f32
    d_act_q: DeviceBuf,               // [cap_b * 10, 5 * 32] i32
    d_act_sc: DeviceBuf,              // [cap_b * 10, 5] f32
    pub(super) d_down_out: DeviceBuf, // [cap_b * 10, 2560] f32
    d_sh_gu_b1: DeviceBuf,            // [9, 1281] f32
    d_sh_act_b1: DeviceBuf,           // [9, 640] f32
    d_w_i8: Option<DeviceBuf>, // [512, 1280, 2560] i8 (`1.5625 GiB` reusable prefill unpack buffer)
    d_sh_i32: Option<DeviceBuf>, // [512, 2560, 20] i32 (`100 MiB` reusable group mult buffer)
    aux_stream: CUstream,
    ev_fork: CUevent,
    ev_join: CUevent,
}

impl FlistQ38Scratch {
    fn alloc(ctx: &Arc<CudaContextHandle>, cap_b: usize) -> Result<Self, String> {
        let b = cap_b.max(Q38_MAX_VERIFY_BATCH);
        let mut aux_stream: CUstream = core::ptr::null_mut();
        let mut ev_fork: CUevent = core::ptr::null_mut();
        let mut ev_join: CUevent = core::ptr::null_mut();
        unsafe {
            // `CU_STREAM_NON_BLOCKING = 1`
            check_cu(
                (ctx.api.cuStreamCreate)(&mut aux_stream, 1),
                "cuStreamCreate(flist_aux)",
            )?;
            check_cu(
                (ctx.api.cuEventCreate)(&mut ev_fork, CU_EVENT_DISABLE_TIMING),
                "cuEventCreate(flist_fork)",
            )?;
            check_cu(
                (ctx.api.cuEventCreate)(&mut ev_join, CU_EVENT_DISABLE_TIMING),
                "cuEventCreate(flist_join)",
            )?;
        }
        let d_x_q = DeviceBuf::alloc_uninit(ctx, b * 20 * 32 * 4)?;
        let d_x_sc = DeviceBuf::alloc_uninit(ctx, b * 20 * 4)?;
        let d_gu_out = DeviceBuf::alloc_uninit(ctx, b * Q38_TOP_K * (2 * Q38_MOE_FF) * 4)?;
        let d_act_q = DeviceBuf::alloc_uninit(ctx, b * Q38_TOP_K * 5 * 32 * 4)?;
        let d_act_sc = DeviceBuf::alloc_uninit(ctx, b * Q38_TOP_K * 5 * 4)?;
        let d_down_out = DeviceBuf::alloc_uninit(ctx, b * Q38_TOP_K * Q38_D * 4)?;
        let d_sh_gu_b1 =
            DeviceBuf::alloc_uninit(ctx, Q38_MAX_VERIFY_BATCH * (2 * Q38_MOE_FF + 1) * 4)?;
        let d_sh_act_b1 = DeviceBuf::alloc_uninit(ctx, Q38_MAX_VERIFY_BATCH * Q38_MOE_FF * 4)?;
        let want_predecode = b >= 512
            && std::env::var("LEANSONIC_FLIST_PREDECODE").map_or(true, |v| v != "0")
            && ctx
                .mem_info()
                .map(|(free, _)| free >= (3 << 30))
                .unwrap_or(false);
        let (d_w_i8, d_sh_i32) = if want_predecode {
            match (
                DeviceBuf::alloc_uninit(ctx, 512 * (2 * Q38_MOE_FF) * Q38_D),
                DeviceBuf::alloc_uninit(ctx, 512 * Q38_D * 20 * 4),
            ) {
                (Ok(w_buf), Ok(sh_buf)) => (Some(w_buf), Some(sh_buf)),
                _ => (None, None),
            }
        } else {
            (None, None)
        };
        Ok(Self {
            ctx: Arc::clone(ctx),
            cap_b: b,
            d_x_q,
            d_x_sc,
            d_gu_out,
            d_act_q,
            d_act_sc,
            d_down_out,
            d_sh_gu_b1,
            d_sh_act_b1,
            d_w_i8,
            d_sh_i32,
            aux_stream,
            ev_fork,
            ev_join,
        })
    }
}

impl Drop for FlistQ38Scratch {
    fn drop(&mut self) {
        unsafe {
            if !self.ev_join.is_null() {
                let _ = (self.ctx.api.cuEventDestroy_v2)(self.ev_join);
            }
            if !self.ev_fork.is_null() {
                let _ = (self.ctx.api.cuEventDestroy_v2)(self.ev_fork);
            }
        }
    }
}

#[allow(clippy::large_enum_variant)]
enum SwitchMlpTier {
    Mixed(MixedExperts),
    Vram {
        buf: DeviceBuf,
        z24: Option<Z24LayerBases>,
    },
    FlistVram {
        w13: FlistExpertMatrixGpu,
        w2: FlistExpertMatrixGpu,
    },
    HostPinned {
        buf: PinnedHostBuf,
        z24: Option<Z24LayerBases>,
    },
    MmapCompact {
        layer_idx: usize,
    },
}

impl SwitchMlpTier {
    #[inline]
    fn spilled_info(&self) -> Option<(u64, u64, u64)> {
        match self {
            Self::Vram { .. } | Self::FlistVram { .. } => None,
            Self::Mixed(m) => {
                let (lo, hi) = m.hot_vram_range();
                Some((m.pointers_ptr(), lo, hi))
            }
            Self::HostPinned { .. } => Some((0, 0, 0)),
            Self::MmapCompact { .. } => None,
        }
    }
}

struct PleParameter {
    bytes: EngramBytes,
    dictionary: bool,
}

impl PleParameter {
    fn open(st: &ShardedSafeTensors, key: &str, warm: bool) -> Result<Self, String> {
        let packed = format!("{key}.q38dict1");
        let rows = Q38_PLE_SHARD_ROWS as usize;
        let (name, t, dictionary) = match (st.get(key), st.get(&packed)) {
            (Some(t), None)
                if t.dtype == "BF16" && t.shape == [rows, 5] && t.data.len() == rows * 10 =>
            {
                (key, t, false)
            }
            (None, Some(t)) if t.dtype == "U8" && t.shape == [t.data.len()] => {
                crate::qwen38_pack::Frame::open(t.data, rows * 5)
                    .map_err(|err| format!("{packed}: {err}"))?;
                (packed.as_str(), t, true)
            }
            _ => {
                return Err(format!(
                    "missing, ambiguous or malformed Engram parameter {key}"
                ))
            }
        };
        if warm {
            advise_willneed_slice(t.data);
        }
        Ok(Self {
            bytes: EngramBytes::Mapped(
                st.tensor_range(name)
                    .ok_or_else(|| format!("missing Engram parameter {name}"))?,
            ),
            dictionary,
        })
    }

    fn row(&self, st: &ShardedSafeTensors, row: usize) -> Result<[u16; 5], String> {
        let data = self.bytes.get(st);
        if self.dictionary {
            return crate::qwen38_pack::Frame::open(data, Q38_PLE_SHARD_ROWS as usize * 5)
                .and_then(|f| f.row5(row))
                .map_err(|err| format!("invalid Engram row {row}: {err}"));
        }
        let bytes = data
            .as_chunks::<10>()
            .0
            .get(row)
            .ok_or_else(|| format!("invalid Engram row {row}"))?;
        Ok(std::array::from_fn(|i| {
            u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]])
        }))
    }
}

#[path = "qwen38_engram_tile.rs"]
mod engram_tile;

enum PleShard {
    Planes {
        weights: EngramBytes,
        scales: PleParameter,
        biases: PleParameter,
    },
    Tiled(engram_tile::TiledShard),
}

impl PleShard {
    fn bytes(&self, st: &ShardedSafeTensors) -> usize {
        match self {
            Self::Planes {
                weights,
                scales,
                biases,
            } => [weights, &scales.bytes, &biases.bytes]
                .iter()
                .map(|r| r.get(st).len())
                .sum(),
            Self::Tiled(shard) => shard.bytes(st).len(),
        }
    }

    fn push_entries<'a>(&'a mut self, out: &mut Vec<&'a mut EngramBytes>) {
        match self {
            Self::Planes {
                weights,
                scales,
                biases,
            } => {
                out.push(weights);
                out.push(&mut scales.bytes);
                out.push(&mut biases.bytes);
            }
            Self::Tiled(shard) => out.push(&mut shard.bytes),
        }
    }

    fn is_vram(&self) -> bool {
        match self {
            Self::Planes {
                weights,
                scales,
                biases,
            } => weights.is_vram() && scales.bytes.is_vram() && biases.bytes.is_vram(),
            Self::Tiled(shard) => shard.bytes.is_vram(),
        }
    }

    fn is_pinned(&self) -> bool {
        match self {
            Self::Planes {
                weights,
                scales,
                biases,
            } => weights.is_pinned() && scales.bytes.is_pinned() && biases.bytes.is_pinned(),
            Self::Tiled(shard) => shard.bytes.is_pinned(),
        }
    }

    fn is_thp_advised(&self) -> bool {
        match self {
            Self::Planes { weights, .. } => weights.is_thp_advised(),
            Self::Tiled(shard) => shard.bytes.is_thp_advised(),
        }
    }

    fn upload_to_vram(
        &mut self,
        ctx: &Arc<CudaContextHandle>,
        st: &ShardedSafeTensors,
    ) -> Result<bool, String> {
        let upload_one = |eb: &mut EngramBytes| -> Result<bool, String> {
            let EngramBytes::Mapped(range) = eb else {
                return Ok(false);
            };
            let range_copy = range.clone();
            let dev = DeviceBuf::from_host_bytes(ctx, st.bytes_at(&range_copy))?;
            *eb = EngramBytes::Vram {
                dev,
                range: range_copy,
            };
            Ok(true)
        };
        match self {
            Self::Tiled(shard) => upload_one(&mut shard.bytes),
            Self::Planes {
                weights,
                scales,
                biases,
            } => {
                let w_ok = upload_one(weights)?;
                let s_ok = upload_one(&mut scales.bytes)?;
                let b_ok = upload_one(&mut biases.bytes)?;
                Ok(w_ok && s_ok && b_ok)
            }
        }
    }

    fn demote_vram_to_pinned(
        &mut self,
        ctx: &Arc<CudaContextHandle>,
        st: &ShardedSafeTensors,
        desc: &mut Q38ShardGpuDesc,
    ) -> Result<bool, String> {
        match self {
            Self::Tiled(shard) => {
                if !shard.bytes.demote_vram_to_pinned(ctx, st)? {
                    return Ok(false);
                }
                desc.w_ptr = shard
                    .bytes
                    .dev_ptr()
                    .ok_or_else(|| "missing pinned ptr after Tiled demotion".to_string())?;
                Ok(true)
            }
            Self::Planes {
                weights,
                scales,
                biases,
            } => {
                let w_dem = weights.demote_vram_to_pinned(ctx, st)?;
                let s_dem = scales.bytes.demote_vram_to_pinned(ctx, st)?;
                let b_dem = biases.bytes.demote_vram_to_pinned(ctx, st)?;
                if !(w_dem || s_dem || b_dem) {
                    return Ok(false);
                }
                desc.w_ptr = weights
                    .dev_ptr()
                    .ok_or_else(|| "missing pinned weight ptr".to_string())?;
                let sc_off = if scales.dictionary {
                    (20 + (desc.sc_dict_len as usize) * 2) as u64
                } else {
                    0
                };
                let bi_off = if biases.dictionary {
                    (20 + (desc.bi_dict_len as usize) * 2) as u64
                } else {
                    0
                };
                desc.sc_ptr = scales
                    .bytes
                    .dev_ptr()
                    .ok_or_else(|| "missing pinned scale ptr".to_string())?
                    + sc_off;
                desc.bi_ptr = biases
                    .bytes
                    .dev_ptr()
                    .ok_or_else(|| "missing pinned bias ptr".to_string())?
                    + bi_off;
                Ok(true)
            }
        }
    }

    fn build_gpu_desc(
        &self,
        st: &ShardedSafeTensors,
        shard_rows: usize,
        dict_pool: &mut Vec<u8>,
    ) -> Result<Option<Q38ShardGpuDesc>, String> {
        match self {
            Self::Tiled(shard) => {
                let Some(w_ptr) = shard.bytes.dev_ptr() else {
                    return Ok(None);
                };
                let (sc_dict, bi_dict, bias_end) = shard.gpu_parts(st);
                let sc_dict_off = (dict_pool.len() / 2) as u32;
                let sc_dict_len = (sc_dict.len() / 2) as u32;
                dict_pool.extend_from_slice(sc_dict);
                let bi_dict_off = (dict_pool.len() / 2) as u32;
                let bi_dict_len = (bi_dict.len() / 2) as u32;
                dict_pool.extend_from_slice(bi_dict);
                Ok(Some(Q38ShardGpuDesc {
                    w_ptr,
                    sc_ptr: 0,
                    bi_ptr: 0,
                    tile_off: bias_end as u32,
                    mode_packed: 0,
                    sc_dict_off,
                    bi_dict_off,
                    sc_dict_len,
                    bi_dict_len,
                    _pad0: 0,
                    _pad1: 0,
                }))
            }
            Self::Planes {
                weights,
                scales,
                biases,
            } => {
                let (Some(w_ptr), Some(sc_base), Some(bi_base)) = (
                    weights.dev_ptr(),
                    scales.bytes.dev_ptr(),
                    biases.bytes.dev_ptr(),
                ) else {
                    return Ok(None);
                };
                let encode_param = |p: &PleParameter,
                                    base: u64,
                                    pool: &mut Vec<u8>|
                 -> Result<(u64, u32, u32, u32), String> {
                    if !p.dictionary {
                        return Ok((base, 255u32, 0, 0));
                    }
                    let frame = crate::qwen38_pack::Frame::open(p.bytes.get(st), shard_rows * 5)
                        .map_err(|e| format!("open Engram q38dict1 frame: {e}"))?;
                    let (dict_bytes, payload_off, bits) = frame.gpu_parts();
                    let dict_off = (pool.len() / 2) as u32;
                    let dict_len = (dict_bytes.len() / 2) as u32;
                    pool.extend_from_slice(dict_bytes);
                    Ok((base + (payload_off as u64), bits as u32, dict_off, dict_len))
                };
                let (sc_ptr, sc_bits, sc_dict_off, sc_dict_len) =
                    encode_param(scales, sc_base, dict_pool)?;
                let (bi_ptr, bi_bits, bi_dict_off, bi_dict_len) =
                    encode_param(biases, bi_base, dict_pool)?;
                let mode_packed = 1u32 | (sc_bits << 8) | (bi_bits << 16);
                Ok(Some(Q38ShardGpuDesc {
                    w_ptr,
                    sc_ptr,
                    bi_ptr,
                    tile_off: 0,
                    mode_packed,
                    sc_dict_off,
                    bi_dict_off,
                    sc_dict_len,
                    bi_dict_len,
                    _pad0: 0,
                    _pad1: 0,
                }))
            }
        }
    }

    fn row<'a>(
        &'a self,
        st: &'a ShardedSafeTensors,
        row: usize,
    ) -> Result<engram_tile::EngramRow<'a>, String> {
        match self {
            Self::Tiled(shard) => shard.row(st, row),
            Self::Planes {
                weights,
                scales,
                biases,
            } => {
                let w = weights
                    .get(st)
                    .as_chunks::<80>()
                    .0
                    .get(row)
                    .ok_or_else(|| format!("invalid Engram weight row {row}"))?;
                Ok((w, scales.row(st, row)?, biases.row(st, row)?))
            }
        }
    }
}

struct PleGpu {
    kv_proj: DenseProjection,
    norm_key: DeviceBuf,
    norm_query: DeviceBuf,
    norm_conv: DeviceBuf,
    conv_w4: DeviceBuf,
    hist9: DeviceBuf,
    multipliers: [i64; 3],
    head_sizes: [i64; 16],
    head_offsets: [i64; 16],
    shards: Vec<PleShard>,
}

struct Qwen38LayerGpu {
    ple: Option<PleGpu>,
    attn_hc: HyperConnGpu,
    attn: AttentionBranchGpu,
    mlp_hc: HyperConnGpu,
    router_bf16: DeviceBuf,
    sh_gu_gate: DenseProjection,
    sh_down: DenseProjection,
    switch_mlp: SwitchMlpTier,
}

struct Qwen38KernelFns {
    _module: CUmodule,
    embed_init_hc4: CUfunction,
    q4_gemv: CUfunction,
    q4_gemv_2560: CUfunction,
    q4_gemv_10k: CUfunction,
    ple_inject: CUfunction,
    hc_norm4: CUfunction,
    hc_inject_and_norm4: Option<CUfunction>,
    hc_down_inj_10k: CUfunction,
    hc_up_mix4: CUfunction,
    hc_inject4_vec: CUfunction,
    gdn_conv_silu: CUfunction,
    gdn_recurrent_step: CUfunction,
    qsa_prep_and_cache: CUfunction,
    qsa_score_blocks: CUfunction,
    qsa_select_top512: CUfunction,
    qsa_attn: CUfunction,
    bf16_router_512: CUfunction,
    softmax_topk10: CUfunction,
    moe_up_swiglu11: CUfunction,
    moe_up_swiglu11_z24: CUfunction,
    moe_down_combine11: CUfunction,
    moe_down_combine11_z24: CUfunction,
    argmax_fast: CUfunction,
    apply_bitset_mask_f32: Option<CUfunction>,
    inc_pos: CUfunction,
    embed_init_hc4_batch: CUfunction,
    q4_gemm_b8: CUfunction,
    q4_gemm_b9_hw: Option<CUfunction>,
    q4_gemm_b8_tc_bf16: Option<CUfunction>,
    ple_inject_seq_b: CUfunction,
    hc_norm4_batch: CUfunction,
    hc_down_inj_10k_b4: CUfunction,
    hc_down_inj_10k_b9: Option<CUfunction>,
    hc_up_mix4_b8: CUfunction,
    hc_up_mix4_b9: Option<CUfunction>,
    hc_inject4_vec_batch: CUfunction,
    hc_inject4_norm4_batch: CUfunction,
    gdn_conv_silu_seq_b: CUfunction,
    gdn_recurrent_step_seq_b: CUfunction,
    qsa_prep_batch: CUfunction,
    qsa_build_blocks_batch: CUfunction,
    qsa_score_blocks_batch: CUfunction,
    qsa_select_top512_batch: CUfunction,
    qsa_attn_batch: CUfunction,
    bf16_router_512_b4: CUfunction,
    bf16_router_512_b9: Option<CUfunction>,
    bf16_router_512_regx: Option<CUfunction>,
    softmax_topk10_batch: CUfunction,
    gr_prefill: Option<prefill::GrKernels>,
    qsa_fast: Option<qsa::QsaFastKernels>,
    gdn_wy: Option<gdn_wy::GdnWyKernels>,
    loop_fns: Option<crate::qwen38_loop_adapter::Qwen38LoopKernels>,
    prefill_gemm: Option<CUfunction>,
    prefill_unpack: Option<CUfunction>,
    prefill_pack: Option<CUfunction>,
    prefill_router: Option<CUfunction>,
    prefill_up: Option<CUfunction>,
    prefill_down: Option<CUfunction>,
    wide_items: Option<CUfunction>,
    prefill_up_items: Option<CUfunction>,
    prefill_down_items: Option<CUfunction>,
    prefill_q4: Option<CUfunction>,
    prefill_q8: Option<CUfunction>,
    wide_plan: Option<CUfunction>,
    wide_conv: Option<CUfunction>,
    moe_build_plan_b64: CUfunction,
    moe_up_grouped_z24: CUfunction,
    moe_down_grouped_z24: CUfunction,
    moe_combine11_batch: CUfunction,
    argmax_fast_batch: CUfunction,
    add_pos: CUfunction,
    q4_gemv_2560_b2: CUfunction,
    q4_gemv_2560_b4: CUfunction,
    moe_up_swiglu11_z24_bn: CUfunction,
    moe_down_combine11_z24_bn: CUfunction,
    ple_inject_ckpt_b8: CUfunction,
    gdn_conv_silu_ckpt_b8: CUfunction,
    gdn_recurrent_step_ckpt_b8: CUfunction,
    q4_gemv_b2: CUfunction,
    hc_down_inj_10k_b2: CUfunction,
    hc_up_mix4_b2: CUfunction,
}

unsafe impl Send for Qwen38KernelFns {}
unsafe impl Sync for Qwen38KernelFns {}

struct Qwen38BatchBuffers {
    mask_stride: usize,
    alias_wide: bool,
    wide_cap_rows: usize,
    wide_sub_cap_rows: usize,
    wide_gdn_sub_cap_rows: usize,
    d_b_tokens: DeviceBuf,
    d_b_token_out: DeviceBuf,
    d_b_ple_emb: DeviceBuf,
    d_b_ple_kv: DeviceBuf,
    d_b_hc: DeviceBuf,
    d_b_hc_normed: DeviceBuf,
    d_b_hc_low: DeviceBuf,
    d_b_hc_inj4: DeviceBuf,
    d_b_mixed: DeviceBuf,
    d_b_branch_out: DeviceBuf,
    d_b_gdn_in: DeviceBuf,
    d_b_qkv_conv: DeviceBuf,
    d_b_gdn_out: DeviceBuf,
    d_b_q_rot: DeviceBuf,
    d_b_q_gate: DeviceBuf,
    d_b_idx_q: DeviceBuf,
    d_b_qsa_scores: DeviceBuf,
    d_b_qsa_mask: DeviceBuf,
    d_b_router_logits: DeviceBuf,
    d_b_sel_ids10: DeviceBuf,
    d_b_sel_wts11: DeviceBuf,
    d_b_exp_offsets: DeviceBuf,
    d_b_exp_pairs: DeviceBuf,
    d_b_moe_act11: DeviceBuf,
    d_b_down_part: DeviceBuf,
    d_b_logits: DeviceBuf,
}

impl Qwen38BatchBuffers {
    fn alloc(ctx: &Arc<CudaContextHandle>, mask_stride: usize, b: usize) -> Result<Self, String> {
        let exp_meta_words = Q38_EXP + 1 + (Q38_MAX_VERIFY_BATCH * Q38_TOP_K + 1);
        Ok(Self {
            mask_stride,
            alias_wide: false,
            wide_cap_rows: 0,
            wide_sub_cap_rows: 0,
            wide_gdn_sub_cap_rows: 0,
            d_b_tokens: DeviceBuf::alloc_zeroed(ctx, b * 4)?,
            d_b_token_out: DeviceBuf::alloc_zeroed(ctx, Q38_MAX_VERIFY_BATCH * 4)?,
            d_b_ple_emb: DeviceBuf::alloc_zeroed(ctx, b * Q38_D * 4)?,
            d_b_ple_kv: DeviceBuf::alloc_zeroed(ctx, b * (Q38_HC_D + Q38_D) * 4)?,
            d_b_hc: DeviceBuf::alloc_zeroed(ctx, b * Q38_HC_D * 4)?,
            d_b_hc_normed: DeviceBuf::alloc_zeroed(ctx, b * Q38_HC_D * 4)?,
            d_b_hc_low: DeviceBuf::alloc_zeroed(ctx, b * Q38_HC_LOW * 4)?,
            d_b_hc_inj4: DeviceBuf::alloc_zeroed(ctx, b * 4 * 4)?,
            d_b_mixed: DeviceBuf::alloc_zeroed(ctx, b * Q38_D * 4)?,
            d_b_branch_out: DeviceBuf::alloc_zeroed(ctx, b * Q38_D * 4)?,
            // `16,480 >= 13,952`, so `d_b_gdn_in` also serves as `d_b_qsa_proj`!
            d_b_gdn_in: DeviceBuf::alloc_zeroed(ctx, b * 16_480 * 4)?,
            d_b_qkv_conv: DeviceBuf::alloc_zeroed(ctx, b * Q38_HC_D * 4)?,
            // `6,144` floats/row serves both `gdn_out` and `qsa_attn_out`!
            d_b_gdn_out: DeviceBuf::alloc_zeroed(ctx, b * 6_144 * 4)?,
            d_b_q_rot: DeviceBuf::alloc_zeroed(ctx, b * 6_144 * 4)?,
            d_b_q_gate: DeviceBuf::alloc_zeroed(ctx, b * 6_144 * 4)?,
            d_b_idx_q: DeviceBuf::alloc_zeroed(ctx, b * 512 * 4)?,
            d_b_qsa_scores: DeviceBuf::alloc_zeroed(ctx, b * mask_stride * 4)?,
            d_b_qsa_mask: DeviceBuf::alloc_zeroed(ctx, b * mask_stride.max(512) * 4)?,
            d_b_router_logits: DeviceBuf::alloc_zeroed(ctx, b * Q38_EXP * 4)?,
            d_b_sel_ids10: DeviceBuf::alloc_zeroed(ctx, b * Q38_TOP_K * 4)?,
            d_b_sel_wts11: DeviceBuf::alloc_zeroed(ctx, b * (Q38_TOP_K + 1) * 4)?,
            d_b_exp_offsets: DeviceBuf::alloc_zeroed(ctx, exp_meta_words * 4)?,
            d_b_exp_pairs: DeviceBuf::alloc_zeroed(ctx, b * Q38_TOP_K * 4)?,
            d_b_moe_act11: DeviceBuf::alloc_zeroed(ctx, b * (Q38_TOP_K + 1) * Q38_MOE_FF * 4)?,
            d_b_down_part: DeviceBuf::alloc_zeroed(ctx, b * (Q38_TOP_K + 1) * Q38_D * 4)?,
            d_b_logits: DeviceBuf::alloc_zeroed(ctx, Q38_MAX_VERIFY_BATCH * Q38_VOCAB * 4)?,
        })
    }

    /// Memory-aliased workspace for wide prompt chunks (`512..=4096` rows), overlaying
    /// temporally disjoint GR/PLE/GDN/QSA/MoE lifetimes inside one unified `d_b_down_part` arena
    /// so `b = 4096` fits in `~387 MiB` total VRAM even at `16K+` context alongside `48/48` VRAM MoE!
    pub(super) fn alloc_wide(
        ctx: &Arc<CudaContextHandle>,
        mask_stride: usize,
        b: usize,
        gdn_sc_req: usize,
        sc_req: usize,
        _host_ple: bool,
        has_spilled: bool,
    ) -> Result<Self, String> {
        let align256 = |n: usize| (n + 255) & !255;
        let weight_tile_reserve = 45 * 1024 * 1024;
        let gr_weight_reserve = 6_815_744; // 6.50 MiB (>= 324 * 10240 * 2 = 6.33 MiB)
        let sc = b.min(sc_req);
        let gdn_sc = b.min(gdn_sc_req);
        let sc_stride = (b + 3) & !3;

        let branch_cap = align256(b * Q38_D * 4);
        let mixed_f32_cap = align256(b * Q38_D * 4);
        let packed_mixed_cap = align256(b * Q38_D * 2);
        let mixed_i8_cap = align256(b * Q38_D) + align256(sc_stride * (Q38_D / 64) * 4);
        let work_off = branch_cap + mixed_f32_cap + packed_mixed_cap + mixed_i8_cap;

        let hc_i8_cap = align256(b * Q38_HC_D) + align256(sc_stride * (Q38_HC_D / 64) * 4);
        let low_fp16_cap = align256(b * Q38_HC_LOW * 2);
        let xp_off = (work_off + low_fp16_cap).max(branch_cap + hc_i8_cap);
        let gr_arena_bytes = xp_off + align256(b * Q38_HC_D * 2) + gr_weight_reserve;

        let ple_sc = sc.min(512);
        let ple_kv_bytes = align256(ple_sc * 12_800 * 4);
        let ple_work = ple_kv_bytes
            + (2 * align256(ple_sc * Q38_HC_D * 4)).max(
                align256(ple_sc * Q38_D * 4) + align256(ple_sc * Q38_D * 2) + weight_tile_reserve,
            );

        let gdn_in_bytes = align256(gdn_sc * 16_480 * 4);
        let qkv_bytes = align256(gdn_sc * Q38_HC_D * 4);
        let wy_chunks = gdn_sc.min(256).div_ceil(64);
        let wy_bytes = wy_chunks * (48 * (4 * 4096 + 2048) * 4 + 256);
        let gdn_work = gdn_in_bytes + (qkv_bytes + wy_bytes).max(weight_tile_reserve);

        let qsa_proj_bytes = align256(sc * 13_952 * 4);
        let qsa_meta_bytes = align256(sc * 6_144 * 4) * 2
            + align256(sc * 512 * 4)
            + align256(sc * mask_stride * 4)
            + align256(sc * mask_stride.max(512) * 4);
        let qsa_work = qsa_proj_bytes + qsa_meta_bytes.max(weight_tile_reserve);

        let force_half_dpart = std::env::var("LEANSONIC_MOE_DOWN_SLICES").is_ok_and(|v| v == "2");
        let dpart_cols = if b >= 2048 && !force_half_dpart {
            Q38_D / 4
        } else {
            Q38_D / 2
        };
        let moe_routed_work = align256(b * Q38_TOP_K * Q38_MOE_FF)
            + align256(b * Q38_TOP_K * (Q38_MOE_FF / 64) * 4)
            + align256(b * Q38_TOP_K * dpart_cols * 2);
        let moe_routed_fp16 =
            align256(b * Q38_TOP_K * Q38_MOE_FF * 2) + align256(b * Q38_TOP_K * dpart_cols * 2);
        let moe_shared_work =
            align256(b * 1_281 * 4) + align256(b * Q38_MOE_FF * 2) + weight_tile_reserve;
        let hybrid_ring_work = if has_spilled && b <= 2048 {
            let ring_k = if b <= 1024 { 4 } else { 2 };
            align256(b * Q38_D)
                + align256(b * (Q38_D / 32) * 4) * 2
                + align256(b * Q38_TOP_K * Q38_MOE_FF)
                + align256(b * Q38_TOP_K * (Q38_MOE_FF / 32) * 4) * 2
                + align256(b * Q38_TOP_K * Q38_D * 2)
                + 2 * ring_k * (3 * crate::qwen38_cpu_moe::Z24_RECORD_BYTES)
        } else {
            0
        };
        let moe_work = moe_routed_work
            .max(moe_routed_fp16)
            .max(moe_shared_work)
            .max(hybrid_ring_work);

        let arena_bytes =
            gr_arena_bytes.max(work_off + ple_work.max(gdn_work).max(qsa_work).max(moe_work));
        let max_wide_tiles = 512 + (Q38_TOP_K * b).div_ceil(16) + b.div_ceil(16);
        let max_spilled_items = 512 + (Q38_TOP_K * b).div_ceil(64);
        let exp_meta_u32 = 516 + 4 * max_wide_tiles + 4 * max_spilled_items + 3072 + 24;
        let fixed_bytes = b * 4
            + b * Q38_HC_D * 4
            + b * 16
            + b * Q38_TOP_K * 4
            + b * (Q38_TOP_K + 1) * 4
            + exp_meta_u32 * 4
            + b * Q38_TOP_K * 4;
        let (free_vram, _) = ctx.mem_info()?;
        if arena_bytes + fixed_bytes + (2 << 20) > free_vram {
            return Err("CUDA error 2 in alloc_wide precheck".into());
        }
        let d_b_down_part = DeviceBuf::alloc_uninit(ctx, arena_bytes)?;
        Ok(Self {
            mask_stride,
            alias_wide: true,
            wide_cap_rows: b,
            wide_sub_cap_rows: sc,
            wide_gdn_sub_cap_rows: gdn_sc,
            d_b_tokens: DeviceBuf::alloc_uninit(ctx, b * 4)?,
            d_b_token_out: DeviceBuf::alloc_zeroed(ctx, 0)?,
            d_b_ple_emb: DeviceBuf::alloc_zeroed(ctx, 0)?,
            d_b_ple_kv: DeviceBuf::alloc_zeroed(ctx, 0)?,
            d_b_hc: DeviceBuf::alloc_uninit(ctx, b * Q38_HC_D * 4)?,
            d_b_hc_normed: DeviceBuf::alloc_zeroed(ctx, 0)?,
            d_b_hc_low: DeviceBuf::alloc_zeroed(ctx, 0)?,
            d_b_hc_inj4: DeviceBuf::alloc_uninit(ctx, b * 4 * 4)?,
            d_b_mixed: DeviceBuf::alloc_zeroed(ctx, 0)?,
            d_b_branch_out: DeviceBuf::alloc_zeroed(ctx, 0)?,
            d_b_gdn_in: DeviceBuf::alloc_zeroed(ctx, 0)?,
            d_b_qkv_conv: DeviceBuf::alloc_zeroed(ctx, 0)?,
            d_b_gdn_out: DeviceBuf::alloc_zeroed(ctx, 0)?,
            d_b_q_rot: DeviceBuf::alloc_zeroed(ctx, 0)?,
            d_b_q_gate: DeviceBuf::alloc_zeroed(ctx, 0)?,
            d_b_idx_q: DeviceBuf::alloc_zeroed(ctx, 0)?,
            d_b_qsa_scores: DeviceBuf::alloc_zeroed(ctx, 0)?,
            d_b_qsa_mask: DeviceBuf::alloc_zeroed(ctx, 0)?,
            d_b_router_logits: DeviceBuf::alloc_zeroed(ctx, 0)?,
            d_b_sel_ids10: DeviceBuf::alloc_uninit(ctx, b * Q38_TOP_K * 4)?,
            d_b_sel_wts11: DeviceBuf::alloc_uninit(ctx, b * (Q38_TOP_K + 1) * 4)?,
            d_b_exp_offsets: DeviceBuf::alloc_uninit(ctx, exp_meta_u32 * 4)?,
            d_b_exp_pairs: DeviceBuf::alloc_uninit(ctx, b * Q38_TOP_K * 4)?,
            d_b_moe_act11: DeviceBuf::alloc_zeroed(ctx, 0)?,
            d_b_down_part,
            d_b_logits: DeviceBuf::alloc_zeroed(ctx, 0)?,
        })
    }

    #[inline]
    pub(super) fn wide_sub_cap(&self) -> usize {
        self.wide_sub_cap_rows
    }

    #[inline]
    pub(super) fn wide_gdn_sub_cap(&self) -> usize {
        self.wide_gdn_sub_cap_rows
    }

    #[inline]
    pub(super) fn wide_i8_sc_stride(&self) -> usize {
        (self.wide_cap_rows + 3) & !3
    }

    #[inline]
    fn wide_mixed_f32_cap(&self) -> usize {
        (self.wide_cap_rows * Q38_D * 4 + 255) & !255
    }

    #[inline]
    fn wide_packed_mixed_cap(&self) -> usize {
        (self.wide_cap_rows * Q38_D * 2 + 255) & !255
    }

    #[inline]
    fn wide_mixed_i8_data_cap(&self) -> usize {
        (self.wide_cap_rows * Q38_D + 255) & !255
    }

    #[inline]
    fn wide_mixed_i8_cap(&self) -> usize {
        self.wide_mixed_i8_data_cap() + ((self.wide_i8_sc_stride() * (Q38_D / 64) * 4 + 255) & !255)
    }

    #[inline]
    fn wide_branch_cap(&self) -> usize {
        (self.wide_cap_rows * Q38_D * 4 + 255) & !255
    }

    #[inline]
    fn wide_work_off(&self) -> usize {
        self.wide_branch_cap()
            + self.wide_mixed_f32_cap()
            + self.wide_packed_mixed_cap()
            + self.wide_mixed_i8_cap()
    }

    #[inline]
    pub(super) fn work_base_ptr(&self) -> CUdeviceptr {
        debug_assert!(self.alias_wide);
        self.d_b_down_part.ptr + self.wide_work_off() as u64
    }

    #[inline]
    pub(super) fn router_logits_ptr(&self) -> CUdeviceptr {
        if self.alias_wide {
            self.work_base_ptr()
        } else {
            self.d_b_router_logits.ptr
        }
    }

    #[inline]
    pub(super) fn has_packed_mixed(&self) -> bool {
        self.alias_wide
    }

    #[inline]
    pub(super) fn mixed_ptr(&self, _b_count: usize) -> CUdeviceptr {
        if self.alias_wide {
            self.d_b_down_part.ptr + self.wide_branch_cap() as u64
        } else {
            self.d_b_mixed.ptr
        }
    }

    #[inline]
    pub(super) fn packed_mixed_ptr(&self, _b_count: usize) -> CUdeviceptr {
        debug_assert!(self.alias_wide);
        self.d_b_down_part.ptr + (self.wide_branch_cap() + self.wide_mixed_f32_cap()) as u64
    }

    #[inline]
    pub(super) fn mixed_i8_base_ptr(&self) -> CUdeviceptr {
        debug_assert!(self.alias_wide);
        self.d_b_down_part.ptr
            + (self.wide_branch_cap() + self.wide_mixed_f32_cap() + self.wide_packed_mixed_cap())
                as u64
    }

    #[inline]
    pub(super) fn mixed_i8_slice_ptrs(&self, s_off: usize) -> (CUdeviceptr, CUdeviceptr, i32) {
        let base = self.mixed_i8_base_ptr();
        let sc_base = base + self.wide_mixed_i8_data_cap() as u64;
        (
            base + (s_off * Q38_D) as u64,
            sc_base + (s_off * 4) as u64,
            self.wide_i8_sc_stride() as i32,
        )
    }

    #[inline]
    pub(super) fn hc_low_ptr(&self) -> CUdeviceptr {
        if self.alias_wide {
            self.d_b_down_part.ptr
        } else {
            self.d_b_hc_low.ptr
        }
    }

    #[inline]
    pub(super) fn branch_out_ptr(&self, _b_count: usize) -> CUdeviceptr {
        if self.alias_wide {
            self.d_b_down_part.ptr
        } else {
            self.d_b_branch_out.ptr
        }
    }

    #[inline]
    fn wide_xp_off(&self) -> usize {
        let hc_i8_cap = ((self.wide_cap_rows * Q38_HC_D + 255) & !255)
            + ((self.wide_i8_sc_stride() * (Q38_HC_D / 64) * 4 + 255) & !255);
        let low_fp16_cap = (self.wide_cap_rows * Q38_HC_LOW * 2 + 255) & !255;
        (self.wide_work_off() + low_fp16_cap).max(self.wide_branch_cap() + hc_i8_cap)
    }

    #[inline]
    pub(super) fn pack_input_dst_ptr(&self, _input: CUdeviceptr) -> CUdeviceptr {
        if self.alias_wide {
            self.d_b_down_part.ptr + self.wide_xp_off() as u64
        } else {
            self.d_b_hc_normed.ptr
        }
    }

    #[inline]
    pub(super) fn gr_low_fp16_ptr(&self, _b_count: usize) -> CUdeviceptr {
        self.work_base_ptr()
    }

    #[inline]
    pub(super) fn gr_hc_i8_base_ptr(&self) -> CUdeviceptr {
        self.d_b_down_part.ptr + self.wide_branch_cap() as u64
    }

    #[inline]
    pub(super) fn gr_hc_i8_ptrs(&self) -> (CUdeviceptr, CUdeviceptr, i32) {
        let base = self.gr_hc_i8_base_ptr();
        let sc = base + ((self.wide_cap_rows * Q38_HC_D + 255) & !255) as u64;
        (base, sc, self.wide_i8_sc_stride() as i32)
    }

    #[inline]
    pub(super) fn gr_weight_tile_region(&self) -> (CUdeviceptr, usize) {
        if self.alias_wide {
            let xp_bytes = (self.wide_cap_rows * Q38_HC_D * 2 + 255) & !255;
            let cap = 6_815_744;
            (
                self.d_b_down_part.ptr + (self.wide_xp_off() + xp_bytes) as u64,
                cap,
            )
        } else {
            (self.d_b_down_part.ptr, self.d_b_down_part.byte_len)
        }
    }

    #[inline]
    pub(super) fn weight_tile_region(&self, _b_count: usize) -> (CUdeviceptr, usize) {
        if self.alias_wide {
            let cap = (45 * 1024 * 1024).min(self.d_b_down_part.byte_len);
            let off = self.d_b_down_part.byte_len - cap;
            (self.d_b_down_part.ptr + off as u64, cap)
        } else {
            (self.d_b_down_part.ptr, self.d_b_down_part.byte_len)
        }
    }

    #[inline]
    pub(super) fn gdn_in_ptr(&self) -> CUdeviceptr {
        if self.alias_wide {
            self.work_base_ptr()
        } else {
            self.d_b_gdn_in.ptr
        }
    }

    #[inline]
    pub(super) fn ple_kv_ptr(&self) -> CUdeviceptr {
        if self.alias_wide {
            self.work_base_ptr()
        } else {
            self.d_b_ple_kv.ptr
        }
    }

    #[inline]
    pub(super) fn wide_ple_sub_cap(&self) -> usize {
        self.wide_sub_cap_rows.min(512)
    }

    #[inline]
    pub(super) fn ple_emb_ptr(&self, _b_count: usize) -> CUdeviceptr {
        if self.alias_wide && self.d_b_ple_emb.byte_len == 0 {
            let ple_kv_bytes = (self.wide_ple_sub_cap() * 12_800 * 4 + 255) & !255;
            self.work_base_ptr() + ple_kv_bytes as u64
        } else {
            self.d_b_ple_emb.ptr
        }
    }

    #[inline]
    pub(super) fn ple_emb_pack_ptr(&self) -> CUdeviceptr {
        let sc = self.wide_ple_sub_cap();
        let ple_kv_bytes = (sc * 12_800 * 4 + 255) & !255;
        let ple_emb_bytes = (sc * Q38_D * 4 + 255) & !255;
        self.work_base_ptr() + (ple_kv_bytes + ple_emb_bytes) as u64
    }

    #[inline]
    pub(super) fn ple_gv_tmp_ptr(&self, _b_count: usize) -> CUdeviceptr {
        let ple_kv_bytes = (self.wide_ple_sub_cap() * 12_800 * 4 + 255) & !255;
        self.work_base_ptr() + ple_kv_bytes as u64
    }

    #[inline]
    pub(super) fn sh_gu_out_ptr(&self, _b_count: usize) -> CUdeviceptr {
        self.work_base_ptr()
    }

    #[inline]
    pub(super) fn sh_act_fp16_ptr(&self) -> CUdeviceptr {
        let sh_gu_bytes = (self.wide_cap_rows * 1_281 * 4 + 255) & !255;
        self.work_base_ptr() + sh_gu_bytes as u64
    }

    #[inline]
    pub(super) fn moe_act11_ptr(&self) -> CUdeviceptr {
        if self.alias_wide {
            self.work_base_ptr()
        } else {
            self.d_b_moe_act11.ptr
        }
    }

    #[inline]
    pub(super) fn down_part10_ptr(&self, _b_count: usize) -> CUdeviceptr {
        let act10_bytes = (self.wide_cap_rows * Q38_TOP_K * Q38_MOE_FF * 2 + 255) & !255;
        self.work_base_ptr() + act10_bytes as u64
    }

    #[inline]
    pub(super) fn moe_routed_i8_ptrs(&self) -> (CUdeviceptr, CUdeviceptr, CUdeviceptr) {
        let act_i8 = self.work_base_ptr();
        let act_i8_bytes = (self.wide_cap_rows * Q38_TOP_K * Q38_MOE_FF + 255) & !255;
        let act_sc = act_i8 + act_i8_bytes as u64;
        let act_sc_bytes = (self.wide_cap_rows * Q38_TOP_K * (Q38_MOE_FF / 64) * 4 + 255) & !255;
        let dpart10 = act_sc + act_sc_bytes as u64;
        (act_i8, act_sc, dpart10)
    }

    #[inline]
    pub(super) fn active_experts_ptr(&self) -> CUdeviceptr {
        self.d_b_exp_offsets.ptr + ((Q38_EXP + 1) * 4) as u64
    }

    #[inline]
    pub(super) fn wide_tiles_ptr(&self) -> CUdeviceptr {
        self.d_b_exp_offsets.ptr + (516 * 4) as u64
    }

    #[inline]
    pub(super) fn wide_items_cap(&self) -> usize {
        512 + (Q38_TOP_K * self.wide_cap_rows).div_ceil(16) + self.wide_cap_rows.div_ceil(16)
    }

    #[inline]
    pub(super) fn wide_spilled_items_cap(&self) -> usize {
        512 + (Q38_TOP_K * self.wide_cap_rows).div_ceil(64)
    }

    #[inline]
    pub(super) fn wide_spilled_items_ptr(&self) -> CUdeviceptr {
        self.wide_tiles_ptr() + (self.wide_items_cap() * 16) as u64
    }

    #[inline]
    pub(super) fn wide_override_ptrs_ptr(&self) -> CUdeviceptr {
        self.wide_spilled_items_ptr() + (self.wide_spilled_items_cap() * 16) as u64
    }

    #[inline]
    pub(super) fn wide_stage_list_ptr(&self) -> CUdeviceptr {
        self.wide_override_ptrs_ptr() + (3 * Q38_EXP * 8) as u64
    }

    #[inline]
    pub(super) fn wide_counts3_ptr(&self) -> CUdeviceptr {
        self.wide_stage_list_ptr() + (16 * 4) as u64
    }

    #[inline]
    pub(super) fn spilled_stage_region(
        &self,
        b_count: usize,
        dpart_cols: usize,
    ) -> (CUdeviceptr, i32) {
        let act10_bytes = (self.wide_cap_rows * Q38_TOP_K * Q38_MOE_FF * 2 + 255) & !255;
        let dpart_bytes = (b_count * Q38_TOP_K * dpart_cols * 2 + 255) & !255;
        let used = act10_bytes + dpart_bytes;
        let avail = self
            .d_b_down_part
            .byte_len
            .saturating_sub(self.wide_work_off());
        let free = avail.saturating_sub(used + 4096);
        let one_exp = 3 * (SW_Z24_PROJ_BYTES / Q38_EXP);
        let max_stage = (free / one_exp).min(15) as i32;
        (self.work_base_ptr() + used as u64, max_stage)
    }

    #[inline]
    pub(super) fn qkv_conv_ptr(&self, _b_count: usize) -> CUdeviceptr {
        if self.alias_wide {
            let gdn_in_bytes = (self.wide_gdn_sub_cap() * 16_480 * 4 + 255) & !255;
            self.work_base_ptr() + gdn_in_bytes as u64
        } else {
            self.d_b_qkv_conv.ptr
        }
    }

    #[inline]
    pub(super) fn wy_base_ptr(&self, b_count: usize) -> CUdeviceptr {
        if self.alias_wide {
            let qkv_bytes = (self.wide_gdn_sub_cap() * Q38_HC_D * 4 + 255) & !255;
            self.qkv_conv_ptr(b_count) + qkv_bytes as u64
        } else {
            self.d_b_down_part.ptr
        }
    }

    #[inline]
    pub(super) fn wy_cap_bytes(&self, b_count: usize) -> usize {
        if self.alias_wide {
            let end = self.d_b_down_part.ptr + self.d_b_down_part.byte_len as u64;
            end.saturating_sub(self.wy_base_ptr(b_count)) as usize
        } else {
            self.d_b_down_part.byte_len
        }
    }

    #[inline]
    pub(super) fn gdn_out_ptr(&self, b_count: usize, _wy_used: bool) -> CUdeviceptr {
        if self.alias_wide {
            self.qkv_conv_ptr(b_count)
        } else {
            self.d_b_gdn_out.ptr
        }
    }

    #[inline]
    pub(super) fn qsa_out_ptr(&self) -> CUdeviceptr {
        if self.alias_wide {
            let pack_o_in_bytes = (self.wide_sub_cap() * 6_144 * 2 + 255) & !255;
            self.work_base_ptr() + pack_o_in_bytes as u64
        } else {
            self.d_b_gdn_out.ptr
        }
    }

    #[inline]
    pub(super) fn qsa_ptrs(
        &self,
        _b_count: usize,
    ) -> (
        CUdeviceptr,
        CUdeviceptr,
        CUdeviceptr,
        CUdeviceptr,
        CUdeviceptr,
    ) {
        if self.alias_wide {
            let sc = self.wide_sub_cap();
            let qsa_proj_bytes = (sc * 13_952 * 4 + 255) & !255;
            let qrot_bytes = (sc * 6_144 * 4 + 255) & !255;
            let qgate_bytes = (sc * 6_144 * 4 + 255) & !255;
            let idxq_bytes = (sc * 512 * 4 + 255) & !255;
            let sc_bytes = (sc * self.mask_stride * 4 + 255) & !255;
            let qrot = self.work_base_ptr() + qsa_proj_bytes as u64;
            let qgate = qrot + qrot_bytes as u64;
            let iq = qgate + qgate_bytes as u64;
            let scores = iq + idxq_bytes as u64;
            let mask = scores + sc_bytes as u64;
            (qrot, qgate, iq, scores, mask)
        } else {
            (
                self.d_b_q_rot.ptr,
                self.d_b_q_gate.ptr,
                self.d_b_idx_q.ptr,
                self.d_b_qsa_scores.ptr,
                self.d_b_qsa_mask.ptr,
            )
        }
    }
}

/// Device-resident recurrent state snapshot (`112.57 MiB` across 36 GDN layers + Layer 1 PLE)
/// enabling `< 0.1 ms` `O(1)` speculative verification rollback!
pub struct Qwen38RecurrentSnapshot {
    ple_hist9: DeviceBuf,
    gdn_conv_hists: Vec<DeviceBuf>,
    gdn_states: Vec<DeviceBuf>,
    pub saved_pos: usize,
    pub saved_prev2: i64,
    pub saved_prev1: i64,
}

enum VerifyCkptSlab {
    Vram(DeviceBuf),
    HostMapped(PinnedHostBuf),
}

impl VerifyCkptSlab {
    fn alloc(ctx: &Arc<CudaContextHandle>, byte_len: usize) -> Result<Self, String> {
        let reserve = 16 * 1024 * 1024;
        if let Ok((free_vram, _)) = ctx.mem_info() {
            if free_vram > byte_len.saturating_add(reserve) {
                if let Ok(buf) = DeviceBuf::alloc_uninit(ctx, byte_len) {
                    return Ok(Self::Vram(buf));
                }
            }
        }
        Ok(Self::HostMapped(PinnedHostBuf::alloc_uninit(
            ctx, byte_len,
        )?))
    }

    #[inline]
    fn dev_ptr(&self) -> CUdeviceptr {
        match self {
            Self::Vram(b) => b.ptr,
            Self::HostMapped(b) => b.dev_ptr,
        }
    }

    unsafe fn copy_from_dev_async(
        &self,
        ctx: &CudaContextHandle,
        src_ptr: CUdeviceptr,
        byte_len: usize,
        stream: CUstream,
        op_name: &str,
    ) -> Result<(), String> {
        check_cu(
            (ctx.api.cuMemcpyDtoDAsync_v2)(self.dev_ptr(), src_ptr, byte_len, stream),
            op_name,
        )
    }

    unsafe fn copy_row_to_dev_async(
        &self,
        ctx: &CudaContextHandle,
        dst_ptr: CUdeviceptr,
        row_idx: usize,
        row_bytes: usize,
        stream: CUstream,
        op_name: &str,
    ) -> Result<(), String> {
        let off = row_idx * row_bytes;
        match self {
            Self::Vram(b) => check_cu(
                (ctx.api.cuMemcpyDtoDAsync_v2)(dst_ptr, b.ptr + (off as u64), row_bytes, stream),
                op_name,
            ),
            Self::HostMapped(b) => check_cu(
                (ctx.api.cuMemcpyHtoDAsync_v2)(
                    dst_ptr,
                    b.host_ptr.add(off).cast(),
                    row_bytes,
                    stream,
                ),
                op_name,
            ),
        }
    }
}

const GDN_VERIFY_REPLAY_FLOATS: usize = 8_288;

struct Qwen38VerifyRowCkpt {
    cap_rows: usize,
    ple_hist9_rows: VerifyCkptSlab,
    gdn_conv_rows: Vec<VerifyCkptSlab>,
    gdn_state_snap: Vec<VerifyCkptSlab>,
    gdn_replay_rows: Vec<VerifyCkptSlab>,
    last_pos0: usize,
    last_b_count: usize,
    ple_tails_after_row: [(i64, i64); Q38_MAX_VERIFY_BATCH],
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BatchLogitMode {
    NoLogits,
    LastLogitOnly,
    AllVerifyLogits,
}

const Q38_QSA_N_KV: usize = 2;
const Q38_QSA_N_Q_HEAD: usize = 24;
const Q38_QSA_HD: usize = 256;
const Q38_QSA_ROPE_DIM: usize = 64;

pub(super) struct Q38BasinKvRuntime {
    pub(super) cfg: crate::basin_kv::BasinKvConfig,
    qsa_slot_of_layer: [Option<usize>; Q38_LAYERS],
    stores: Vec<crate::basin_kv::BasinKvHostSlot>,
    pub(super) global_eff_pos: usize,
    stage_k: Vec<u16>,
    stage_v: Vec<u16>,
    q_stage: Vec<f32>,
    last_q_per_kv_head: Vec<Vec<Vec<f32>>>,
    sel_blocks: Vec<usize>,
}

impl Q38BasinKvRuntime {
    fn new(cfg: crate::basin_kv::BasinKvConfig, layers: &[Qwen38LayerGpu]) -> Self {
        let mut qsa_slot_of_layer = [None; Q38_LAYERS];
        let mut stores = Vec::new();
        for (l_idx, layer) in layers.iter().enumerate() {
            if matches!(layer.attn, AttentionBranchGpu::Qsa { .. }) {
                let idx = stores.len();
                qsa_slot_of_layer[l_idx] = Some(idx);
                stores.push(crate::basin_kv::BasinKvHostSlot::new(
                    cfg,
                    Q38_QSA_N_KV,
                    Q38_QSA_HD,
                    Q38_QSA_ROPE_DIM,
                ));
            }
        }
        let n_qsa = stores.len();
        let max_stage_rows = cfg.working_set.max(2048);
        Self {
            cfg,
            qsa_slot_of_layer,
            stores,
            global_eff_pos: 0,
            stage_k: vec![0u16; max_stage_rows * Q38_QSA_N_KV * Q38_QSA_HD],
            stage_v: vec![0u16; max_stage_rows * Q38_QSA_N_KV * Q38_QSA_HD],
            q_stage: vec![0.0f32; Q38_QSA_N_Q_HEAD * Q38_QSA_HD],
            last_q_per_kv_head: vec![vec![vec![0.0f32; Q38_QSA_HD]; Q38_QSA_N_KV]; n_qsa],
            sel_blocks: Vec::with_capacity(cfg.sparse_blocks()),
        }
    }

    fn reset(&mut self) {
        self.global_eff_pos = 0;
        for st in &mut self.stores {
            st.reset();
        }
    }
}

pub struct Qwen38GpuEngine {
    pub ctx: Arc<CudaContextHandle>,
    fns: Qwen38KernelFns,
    pdl: bool,
    zero_centered: bool,
    all_layers_z24: bool,
    sharded_mmap: ShardedSafeTensors,
    embed: MappedEmbedding,
    final_hc: HyperConnGpu,
    lm_head: DenseProjection,
    inv_freq32: DeviceBuf,
    layers: Vec<Qwen38LayerGpu>,
    pub resident_expert_layers: usize,
    pub pinned_expert_layers: usize,
    pub compact_expert_layers: usize,
    pub mixed_expert_layers: usize,
    pub hot_resident_experts: usize,
    pub max_ctx: usize,
    kv_cap: usize,
    pub enable_cuda_graph: bool,
    use_gdn_sigmoid_gate: i32,
    ple_stage_ring: PinnedHostBuf,
    tok_stage_ring: PinnedHostBuf,
    d_ple_emb: DeviceBuf,
    d_ple_kv: DeviceBuf,
    ple_ready_event: CUevent,
    ple_prev2: i64,
    ple_prev1: i64,
    engram_gpu: Option<GpuEngramEngine>,
    compact_host_stage: Option<PinnedHostBuf>,
    compact_dev_stage: Option<DeviceBuf>,
    d_token_in: DeviceBuf,
    d_token_out: DeviceBuf,
    d_pos: DeviceBuf,
    pub(super) d_global_pos: DeviceBuf,
    pub(super) basin_kv: Option<std::cell::RefCell<Q38BasinKvRuntime>>,
    d_hc: DeviceBuf,
    d_hc_normed: DeviceBuf,
    d_hc_low: DeviceBuf,
    d_hc_inj4: DeviceBuf,
    d_mixed: DeviceBuf,
    d_branch_out: DeviceBuf,
    d_gdn_in: DeviceBuf,
    d_qkv_conv: DeviceBuf,
    d_gdn_out: DeviceBuf,
    d_qsa_proj: DeviceBuf,
    d_q_rot: DeviceBuf,
    d_q_gate: DeviceBuf,
    d_idx_q: DeviceBuf,
    d_qsa_scores: DeviceBuf,
    d_qsa_mask: DeviceBuf,
    qsa_scratch: qsa::QsaDecodeScratch,
    qsa_kv_int8: bool,
    d_attn_out: DeviceBuf,
    d_router_logits: DeviceBuf,
    d_sel_ids10: DeviceBuf,
    d_sel_wts11: DeviceBuf,
    d_moe_act11: DeviceBuf,
    d_logits: DeviceBuf,
    cert_head: Option<crate::certified_head::CertifiedHeadGpu>,
    logits_dirty: std::cell::Cell<bool>,
    wide_prefill: Option<prefill::PrefillWorkspace>,
    hybrid_spilled: std::cell::RefCell<Option<hybrid_spilled::HybridSpilledWorkspace>>,
    hybrid_decode_b1: std::cell::RefCell<Option<hybrid_spilled::HybridDecodeB1Workspace>>,
    batch_bufs: Option<Qwen38BatchBuffers>,
    verify_ckpt: Option<Qwen38VerifyRowCkpt>,
    host_pos: usize,
    decode_graph: Option<CapturedGraphExec>,
    prefill_graph: Option<CapturedGraphExec>,
    verify_graphs: [Option<CapturedGraphExec>; Q38_MAX_VERIFY_BATCH + 1],
    flist_fns: Option<FlistModuleFns>,
    d_flist_lut: Option<DeviceBuf>,
    flist_scratch: std::cell::RefCell<Option<FlistQ38Scratch>>,
    loop_adapter: Option<crate::qwen38_loop_adapter::Qwen38LoopAdapterGpu>,
    /// RecoverSSM / ReplaySSM read-only GDN speculative verify (`#449`, `LEANSONIC_REPLAY_SSM`).
    /// Eliminates `112.5 MiB`/slot `gdn_state_snap` allocation and pre/post snapshot DtoD traffic (`0-ULP`).
    pub replay_ssm: bool,
}

unsafe impl Send for Qwen38GpuEngine {}

fn discover_qwen38_cubin() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("LEANSONIC_QWEN38_CUBIN_PATH") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for rel in [
                PathBuf::from("qwen38_sm120a.cubin"),
                PathBuf::from("../../build/qwen38_sm120a.cubin"),
                PathBuf::from("../build/qwen38_sm120a.cubin"),
            ] {
                let cand = dir.join(rel);
                if cand.is_file() {
                    return Some(cand);
                }
            }
        }
    }
    let cwd_cand = PathBuf::from("build/qwen38_sm120a.cubin");
    if cwd_cand.is_file() {
        return Some(cwd_cand);
    }
    None
}

fn optional_module_function(
    ctx: &CudaContextHandle,
    module: CUmodule,
    name: &str,
) -> Result<Option<CUfunction>, String> {
    const CUDA_ERROR_NOT_FOUND: i32 = 500;
    let symbol = CString::new(name).unwrap();
    let mut function = core::ptr::null_mut();
    let status = unsafe { (ctx.api.cuModuleGetFunction)(&mut function, module, symbol.as_ptr()) };
    if status == CUDA_ERROR_NOT_FOUND {
        return Ok(None);
    }
    check_cu(status, name)?;
    Ok(Some(function))
}

fn module_function(
    ctx: &CudaContextHandle,
    module: CUmodule,
    name: &str,
) -> Result<CUfunction, String> {
    optional_module_function(ctx, module, name)?
        .ok_or_else(|| format!("missing CUDA kernel {name}"))
}

fn load_kernel_fns(ctx: &Arc<CudaContextHandle>) -> Result<Qwen38KernelFns, String> {
    let module_image: Vec<u8> = if let Some(cubin_path) = discover_qwen38_cubin() {
        let mut raw = std::fs::read(&cubin_path)
            .map_err(|e| format!("read {}: {e}", cubin_path.display()))?;
        raw.push(0);
        raw
    } else {
        let header_nvrtc = CUDA_HEADER_SRC.replace("#include <stdint.h>", "");
        let inlined =
            CUDA_QWEN38_SRC.replace("#include \"include/leansonic_verified.cuh\"", &header_nvrtc);
        let inlined = prefill::inline_cuda(&inlined);
        let inlined = crate::certified_head::inline_cuda(&inlined);
        compile_cuda_to_ptx_nvrtc(&inlined, "compute_120a")?
    };

    let mut module: CUmodule = core::ptr::null_mut();
    unsafe {
        check_cu(
            (ctx.api.cuModuleLoadData)(&mut module, module_image.as_ptr().cast()),
            "cuModuleLoadData(qwen38)",
        )?;
    }

    let get_fn = |name| module_function(ctx, module, name);

    Ok(Qwen38KernelFns {
        _module: module,
        embed_init_hc4: get_fn("q38_embed_init_hc4")?,
        q4_gemv: get_fn("q38_q4_gemv")?,
        q4_gemv_2560: get_fn("q38_q4_gemv_2560")?,
        q4_gemv_10k: get_fn("q38_q4_gemv_10k")?,
        ple_inject: get_fn("q38_ple_inject")?,
        hc_norm4: get_fn("q38_hc_norm4")?,
        hc_inject_and_norm4: optional_module_function(ctx, module, "q38_hc_inject_and_norm4")?,
        hc_down_inj_10k: get_fn("q38_hc_down_inj_10k")?,
        hc_up_mix4: get_fn("q38_hc_up_mix4")?,
        hc_inject4_vec: get_fn("q38_hc_inject4_vec")?,
        gdn_conv_silu: get_fn("q38_gdn_conv_silu")?,
        gdn_recurrent_step: get_fn("q38_gdn_recurrent_step")?,
        qsa_prep_and_cache: get_fn("q38_qsa_prep_and_cache")?,
        qsa_score_blocks: get_fn("q38_qsa_score_blocks")?,
        qsa_select_top512: get_fn("q38_qsa_select_top512")?,
        qsa_attn: get_fn("q38_qsa_attn")?,
        bf16_router_512: get_fn("q38_bf16_router_512")?,
        softmax_topk10: get_fn("q38_softmax_topk10")?,
        moe_up_swiglu11: get_fn("q38_moe_up_swiglu11")?,
        moe_up_swiglu11_z24: get_fn("q38_moe_up_swiglu11_z24")?,
        moe_down_combine11: get_fn("q38_moe_down_combine11")?,
        moe_down_combine11_z24: get_fn("q38_moe_down_combine11_z24")?,
        argmax_fast: get_fn("q38_argmax_fast")?,
        apply_bitset_mask_f32: get_fn("q38_apply_bitset_mask_f32").ok(),
        inc_pos: get_fn("q38_inc_pos")?,
        embed_init_hc4_batch: get_fn("q38_embed_init_hc4_batch")?,
        q4_gemm_b8: get_fn("q38_q4_gemm_b8")?,
        q4_gemm_b9_hw: optional_module_function(ctx, module, "q38_q4_gemm_b9_hw")?,
        q4_gemm_b8_tc_bf16: optional_module_function(ctx, module, "q38_q4_gemm_b8_tc_bf16")?,
        ple_inject_seq_b: get_fn("q38_ple_inject_seq_b")?,
        hc_norm4_batch: get_fn("q38_hc_norm4_batch")?,
        hc_down_inj_10k_b4: get_fn("q38_hc_down_inj_10k_b4")?,
        hc_down_inj_10k_b9: optional_module_function(ctx, module, "q38_hc_down_inj_10k_b9")?,
        hc_up_mix4_b8: get_fn("q38_hc_up_mix4_b8")?,
        hc_up_mix4_b9: optional_module_function(ctx, module, "q38_hc_up_mix4_b9")?,
        hc_inject4_vec_batch: get_fn("q38_hc_inject4_vec_batch")?,
        hc_inject4_norm4_batch: get_fn("q38_hc_inject4_norm4_batch")?,
        gdn_conv_silu_seq_b: get_fn("q38_gdn_conv_silu_seq_b")?,
        gdn_recurrent_step_seq_b: get_fn("q38_gdn_recurrent_step_seq_b")?,
        qsa_prep_batch: get_fn("q38_qsa_prep_batch")?,
        qsa_build_blocks_batch: get_fn("q38_qsa_build_blocks_batch")?,
        qsa_score_blocks_batch: get_fn("q38_qsa_score_blocks_batch")?,
        qsa_select_top512_batch: get_fn("q38_qsa_select_top512_batch")?,
        qsa_attn_batch: get_fn("q38_qsa_attn_batch")?,
        bf16_router_512_b4: get_fn("q38_bf16_router_512_b4")?,
        bf16_router_512_b9: optional_module_function(ctx, module, "q38_bf16_router_512_b9")?,
        bf16_router_512_regx: optional_module_function(ctx, module, "q38_bf16_router_512_regx")?,
        softmax_topk10_batch: get_fn("q38_softmax_topk10_batch")?,
        gr_prefill: prefill::GrKernels::load(ctx, module)?,
        qsa_fast: qsa::QsaFastKernels::load(ctx, module)?,
        gdn_wy: gdn_wy::GdnWyKernels::load(ctx, module)?,
        loop_fns: crate::qwen38_loop_adapter::Qwen38LoopKernels::load(ctx, module).ok(),
        prefill_gemm: optional_module_function(ctx, module, "q38_prefill_packed_gemm")?,
        prefill_unpack: optional_module_function(ctx, module, "q38_prefill_unpack_weights")?,
        prefill_pack: optional_module_function(ctx, module, "q38_prefill_pack_fp16")?,
        prefill_router: optional_module_function(ctx, module, "q38_prefill_router_tc")?,
        prefill_up: optional_module_function(ctx, module, "q38_moe_prefill_tc_z24_up")?,
        prefill_down: optional_module_function(ctx, module, "q38_moe_prefill_tc_z24_down")?,
        wide_items: optional_module_function(ctx, module, "q38_moe_build_items_wide")?,
        prefill_up_items: optional_module_function(ctx, module, "q38_moe_prefill_tc_z24_up_items")?,
        prefill_down_items: optional_module_function(
            ctx,
            module,
            "q38_moe_prefill_tc_z24_down_items",
        )?,
        prefill_q4: optional_module_function(ctx, module, "q38_prefill_dense_tc_q4")?,
        prefill_q8: optional_module_function(ctx, module, "q38_prefill_dense_tc_q8")?,
        wide_plan: optional_module_function(ctx, module, "q38_moe_build_plan_wide")?,
        wide_conv: optional_module_function(ctx, module, "q38_gdn_conv_silu_wide")?,
        moe_build_plan_b64: get_fn("q38_moe_build_plan_b64")?,
        moe_up_grouped_z24: get_fn("q38_moe_up_grouped_z24")?,
        moe_down_grouped_z24: get_fn("q38_moe_down_grouped_z24")?,
        moe_combine11_batch: get_fn("q38_moe_combine11_batch")?,
        argmax_fast_batch: get_fn("q38_argmax_fast_batch")?,
        add_pos: get_fn("q38_add_pos")?,
        q4_gemv_2560_b2: get_fn("q38_q4_gemv_2560_b2")?,
        q4_gemv_2560_b4: get_fn("q38_q4_gemv_2560_b4")?,
        moe_up_swiglu11_z24_bn: get_fn("q38_moe_up_swiglu11_z24_bn")?,
        moe_down_combine11_z24_bn: get_fn("q38_moe_down_combine11_z24_bn")?,
        ple_inject_ckpt_b8: get_fn("q38_ple_inject_ckpt_b8")?,
        gdn_conv_silu_ckpt_b8: get_fn("q38_gdn_conv_silu_ckpt_b8")?,
        gdn_recurrent_step_ckpt_b8: get_fn("q38_gdn_recurrent_step_ckpt_b8")?,
        q4_gemv_b2: get_fn("q38_q4_gemv_b2")?,
        hc_down_inj_10k_b2: get_fn("q38_hc_down_inj_10k_b2")?,
        hc_up_mix4_b2: get_fn("q38_hc_up_mix4_b2")?,
    })
}

fn load_bf16_as_f32_buf(
    ctx: &Arc<CudaContextHandle>,
    st: &ShardedSafeTensors,
    name: &str,
    expected_shape: &[usize],
    add_one: bool,
) -> Result<DeviceBuf, String> {
    let tensor = st.require(name, "BF16", expected_shape);
    let offset = crate::qwen38_norm::offset(name, tensor.data, add_one);
    let u16s = tensor.to_u16_vec();
    let f32s: Vec<f32> = u16s.into_iter().map(|u| offset + bf16_to_f32(u)).collect();
    DeviceBuf::from_host_bytes(ctx, f32_slice_bytes(&f32s))
}

fn load_hyper_conn(
    ctx: &Arc<CudaContextHandle>,
    st: &ShardedSafeTensors,
    module: CUmodule,
    prefix: &str,
    zero_centered: bool,
    has_inject: bool,
) -> Result<HyperConnGpu, String> {
    let hc_norm = load_bf16_as_f32_buf(
        ctx,
        st,
        &format!("{prefix}.hc_norm.weight"),
        &[Q38_HC_D],
        zero_centered,
    )?;
    let down_name = format!("{prefix}.input_mix_weight_down");
    let up_name = format!("{prefix}.input_mix_weight_up");
    let inject_name = format!("{prefix}.block_inject_weight");
    if st
        .get(&format!("{down_name}.weight"))
        .is_some_and(|t| matches!(t.dtype, "I8" | "U8"))
    {
        let mut lower = vec![(down_name.as_str(), Q38_HC_LOW)];
        if has_inject {
            lower.push((inject_name.as_str(), Q38_HC));
        }
        let DenseProjection::Q8 {
            weights: down_weights,
            scales: down_scales,
            rows,
            ..
        } = DenseProjection::load(ctx, st, module, &lower, Q38_HC_D)?
        else {
            return Err(format!(
                "expected Q8 down and injection matrices for {prefix}"
            ));
        };
        let DenseProjection::Q8 {
            weights: up_weights,
            scales: up_scales,
            ..
        } = DenseProjection::load(ctx, st, module, &[(&up_name, Q38_HC_D)], Q38_HC_LOW)?
        else {
            return Err(format!("expected Q8 up matrix for {prefix}"));
        };
        return Ok(HyperConnGpu {
            hc_norm,
            projections: HyperProjections::Q8 {
                down_weights,
                down_scales,
                up_weights,
                up_scales,
                rows,
                down_kernel: module_function(ctx, module, "q38_hc_q8_down_inject")?,
                up_kernel: module_function(ctx, module, "q38_hc_q8_up_mix")?,
            },
        });
    }
    let down = Q4LinearGpu::from_sharded(ctx, st, &down_name, Q38_HC_LOW, Q38_HC_D)?;
    let up = Q4LinearGpu::from_sharded(ctx, st, &up_name, Q38_HC_D, Q38_HC_LOW)?;
    let inject = if has_inject {
        Some(Q4LinearGpu::from_sharded(
            ctx,
            st,
            &inject_name,
            Q38_HC,
            Q38_HC_D,
        )?)
    } else {
        None
    };
    Ok(HyperConnGpu {
        hc_norm,
        projections: HyperProjections::Q4 { down, up, inject },
    })
}

impl Qwen38GpuEngine {
    pub fn load_from_dir(dir: impl AsRef<Path>, max_ctx: usize) -> Result<Self, String> {
        Self::load_from_dir_for_spec(dir, max_ctx, true, false)
    }

    pub fn load_from_dir_with_opts(
        dir: impl AsRef<Path>,
        max_ctx: usize,
        enable_cuda_graph: bool,
    ) -> Result<Self, String> {
        Self::load_from_dir_for_spec(dir, max_ctx, enable_cuda_graph, false)
    }

    /// Loads `Qwen3.8-Flash-Next` for speculative decode. Since #306 the target keeps the same
    /// placement as `--spec 0` and the MTP drafter's MoE goes to pinned host memory; with
    /// `LEANSONIC_Q38_MTP_MOE=vram` and `reserve_for_mtp == true` it reserves `2,048 MiB` of VRAM
    /// so the drafter's Z24 MoE slab lives in VRAM instead.
    pub fn load_from_dir_for_spec(
        dir: impl AsRef<Path>,
        max_ctx: usize,
        enable_cuda_graph: bool,
        reserve_for_mtp: bool,
    ) -> Result<Self, String> {
        let dir = dir.as_ref();
        let t0 = Instant::now();
        let ctx = CudaContextHandle::init(0)?;
        ctx.bind_current()?;
        let mut fns = load_kernel_fns(&ctx)?;
        let pdl = ctx.api.cuLaunchKernelEx.is_some()
            && std::env::var("LEANSONIC_NO_PDL")
                .map(|v| v != "1")
                .unwrap_or(true);
        let st = ShardedSafeTensors::open_dir(dir)
            .map_err(|e| format!("open sharded safetensors in {}: {e}", dir.display()))?;

        let cfg_text = std::fs::read_to_string(dir.join("config.json")).unwrap_or_default();
        let use_gdn_sigmoid_gate = if cfg_text.contains("\"output_gate_type\": \"silu\"") {
            0
        } else {
            1
        };

        let probe_norm = st
            .require(
                "language_model.model.layers.0.attn_hyper_connection.hc_norm.weight",
                "BF16",
                &[Q38_HC_D],
            )
            .to_u16_vec();
        let mean_probe: f32 =
            probe_norm.iter().map(|&u| bf16_to_f32(u)).sum::<f32>() / (Q38_HC_D as f32);
        let zero_centered = mean_probe < 0.5;

        // Place `496.6 MiB` `embed_tokens` in GPU-mapped `PinnedHostBuf` (only `1,600 B` read/token!),
        // saving `0.49 GiB` of GDDR7 VRAM so all `48/48` `switch_mlp` slabs fit on `RTX PRO 5000 72GB`!
        let embed = MappedEmbedding::from_sharded(
            &ctx,
            &st,
            "language_model.model.embed_tokens",
            Q38_VOCAB,
            Q38_D,
        )?;
        if embed.bi.is_none() {
            let kernel = module_function(&ctx, fns._module, "q38_embed_q8_hc4")?;
            fns.embed_init_hc4 = kernel;
            fns.embed_init_hc4_batch = kernel;
        }
        let final_hc = load_hyper_conn(
            &ctx,
            &st,
            fns._module,
            "language_model.model.hyper_connection_mixer",
            zero_centered,
            false,
        )?;
        let lm_head = DenseProjection::load(
            &ctx,
            &st,
            fns._module,
            &[("language_model.lm_head", Q38_VOCAB)],
            Q38_D,
        )?;

        let inv_f: Vec<f32> = (0..32)
            .map(|i| 10_000_000.0_f64.powf(-(2.0 * (i as f64)) / 64.0) as f32)
            .collect();
        let inv_freq32 = DeviceBuf::from_host_bytes(&ctx, f32_slice_bytes(&inv_f))?;

        let ple_stage_ring = PinnedHostBuf::alloc_zeroed(&ctx, PLE_RING_SLOTS * Q38_D * 4)?;
        let tok_stage_ring = PinnedHostBuf::alloc_zeroed(&ctx, PLE_RING_SLOTS * 16)?;
        let d_ple_emb = DeviceBuf::alloc_zeroed(&ctx, Q38_D * 4)?;
        let d_ple_kv = DeviceBuf::alloc_zeroed(&ctx, (Q38_HC_D + Q38_D) * 4)?;
        let mut ple_ready_event: CUevent = core::ptr::null_mut();
        unsafe {
            check_cu(
                (ctx.api.cuEventCreate)(&mut ple_ready_event, CU_EVENT_DISABLE_TIMING),
                "cuEventCreate(ple_ready)",
            )?;
        }

        let basin_cfg = crate::basin_kv::BasinKvConfig::from_env_q38();
        let use_basin_kv = basin_cfg.enabled && max_ctx > basin_cfg.working_set;
        // Start QSA KV cache at `max_ctx.min(4096)` (`129 MiB` total across 12 QSA layers) and grow
        // elastically via `ensure_kv_capacity` if a prompt/generation exceeds `4,096` tokens.
        // Under `--sparse-kv` (BasinKV), `kv_cap` stays permanently bounded at `O(1)` (`4,096` tokens).
        let kv_cap = if use_basin_kv {
            (basin_cfg.working_set + 2048).max(4096)
        } else {
            max_ctx.clamp(256, 4096)
        };
        let init_blocks = (kv_cap / 4) + 16;
        let d_token_in = DeviceBuf::alloc_zeroed(&ctx, 16)?;
        let d_token_out = DeviceBuf::alloc_zeroed(&ctx, 16)?;
        let d_pos = DeviceBuf::alloc_zeroed(&ctx, 16)?;
        let d_global_pos = DeviceBuf::alloc_zeroed(&ctx, 16)?;
        let d_hc = DeviceBuf::alloc_zeroed(&ctx, Q38_HC_D * 4)?;
        let d_hc_normed = DeviceBuf::alloc_zeroed(&ctx, Q38_HC_D * 4)?;
        let d_hc_low = DeviceBuf::alloc_zeroed(&ctx, Q38_HC_LOW * 4)?;
        let d_hc_inj4 = DeviceBuf::alloc_zeroed(&ctx, 16)?;
        let d_mixed = DeviceBuf::alloc_zeroed(&ctx, Q38_D * 4)?;
        let d_branch_out = DeviceBuf::alloc_zeroed(&ctx, Q38_D * 4)?;
        let d_gdn_in = DeviceBuf::alloc_zeroed(&ctx, 16_480 * 4)?;
        let d_qkv_conv = DeviceBuf::alloc_zeroed(&ctx, Q38_HC_D * 4)?;
        let d_gdn_out = DeviceBuf::alloc_zeroed(&ctx, 6_144 * 4)?;
        let d_qsa_proj = DeviceBuf::alloc_zeroed(&ctx, 13_952 * 4)?;
        let d_q_rot = DeviceBuf::alloc_zeroed(&ctx, 6_144 * 4)?;
        let d_q_gate = DeviceBuf::alloc_zeroed(&ctx, 6_144 * 4)?;
        let d_idx_q = DeviceBuf::alloc_zeroed(&ctx, 512 * 4)?;
        let d_qsa_scores = DeviceBuf::alloc_zeroed(&ctx, init_blocks * 4)?;
        let d_qsa_mask = DeviceBuf::alloc_zeroed(&ctx, init_blocks * 4)?;
        let qsa_scratch = qsa::QsaDecodeScratch::alloc(&ctx)?;
        let qsa_kv_int8 = !use_basin_kv && fns.qsa_fast.is_some() && qsa::kv_int8_requested();
        let d_attn_out = DeviceBuf::alloc_zeroed(&ctx, 6_144 * 4)?;
        let d_router_logits = DeviceBuf::alloc_zeroed(&ctx, Q38_EXP * 4)?;
        let d_sel_ids10 = DeviceBuf::alloc_zeroed(&ctx, Q38_TOP_K * 4)?;
        let d_sel_wts11 = DeviceBuf::alloc_zeroed(&ctx, (Q38_TOP_K + 1) * 4)?;
        let d_moe_act11 = DeviceBuf::alloc_zeroed(&ctx, (Q38_TOP_K + 1) * Q38_MOE_FF * 4)?;
        let d_logits = DeviceBuf::alloc_zeroed(&ctx, Q38_VOCAB * 4)?;

        struct PartialLayer {
            ple: Option<PleGpu>,
            attn_hc: HyperConnGpu,
            attn: AttentionBranchGpu,
            mlp_hc: HyperConnGpu,
            router_bf16: DeviceBuf,
            sh_gu_gate: DenseProjection,
            sh_down: DenseProjection,
        }
        let mut partials = Vec::with_capacity(Q38_LAYERS);
        let warm_engram = available_host_ram_bytes() > 40 * 1024 * 1024 * 1024;

        for l in 0..Q38_LAYERS {
            let lp = format!("language_model.model.layers.{l}");
            let ple = if l == 1 {
                let pp = format!("{lp}.ple");
                let kv_proj = DenseProjection::load(
                    &ctx,
                    &st,
                    fns._module,
                    &[
                        (&format!("{pp}.key_proj"), Q38_HC_D),
                        (&format!("{pp}.value_proj"), Q38_D),
                    ],
                    Q38_D,
                )?;
                let norm_key = load_bf16_as_f32_buf(
                    &ctx,
                    &st,
                    &format!("{pp}.norm_key.weight"),
                    &[Q38_HC_D],
                    zero_centered,
                )?;
                let norm_query = load_bf16_as_f32_buf(
                    &ctx,
                    &st,
                    &format!("{pp}.norm_query.weight"),
                    &[Q38_HC_D],
                    zero_centered,
                )?;
                let norm_conv = load_bf16_as_f32_buf(
                    &ctx,
                    &st,
                    &format!("{pp}.norm_conv.weight"),
                    &[Q38_HC_D],
                    zero_centered,
                )?;
                let conv_w4 = load_bf16_as_f32_buf(
                    &ctx,
                    &st,
                    &format!("{pp}.conv1d.weight"),
                    &[Q38_HC_D, 4, 1],
                    false,
                )?;
                let hist9 = DeviceBuf::alloc_zeroed(&ctx, 9 * Q38_HC_D * 4)?;
                let mult_v = st
                    .require(
                        &format!("{pp}.ple_embedding.layer_multipliers"),
                        "I64",
                        &[3],
                    )
                    .to_i64_vec();
                let sizes_v = st
                    .require(
                        &format!("{pp}.ple_embedding.ngram_heads_vocab_sizes"),
                        "I64",
                        &[16],
                    )
                    .to_i64_vec();
                let offs_v = st
                    .require(
                        &format!("{pp}.ple_embedding.ngram_heads_offsets"),
                        "I64",
                        &[16],
                    )
                    .to_i64_vec();
                let mut multipliers = [0i64; 3];
                let mut head_sizes = [0i64; 16];
                let mut head_offsets = [0i64; 16];
                multipliers.copy_from_slice(&mult_v);
                head_sizes.copy_from_slice(&sizes_v);
                head_offsets.copy_from_slice(&offs_v);

                let mut shards = Vec::with_capacity(Q38_PLE_SHARDS);
                for s in 0..Q38_PLE_SHARDS {
                    let sp = format!("{pp}.ple_embedding.ngram_embedding.shard_{s}");
                    let tiled = format!("{sp}.q38tile4");
                    if st.get(&tiled).is_some() {
                        for suffix in [
                            "weight",
                            "scales",
                            "biases",
                            "scales.q38dict1",
                            "biases.q38dict1",
                        ] {
                            if st.get(&format!("{sp}.{suffix}")).is_some() {
                                return Err(format!("ambiguous Engram layout: {sp}"));
                            }
                        }
                        let shard = engram_tile::TiledShard::open(
                            &st,
                            &tiled,
                            Q38_PLE_SHARD_ROWS as usize,
                        )?;
                        if warm_engram {
                            advise_willneed_slice(shard.bytes(&st));
                        }
                        shards.push(PleShard::Tiled(shard));
                        continue;
                    }
                    let key = format!("{sp}.weight");
                    let w_tv = st.require(&key, "U32", &[2_500_012, 20]);
                    if warm_engram {
                        advise_willneed_slice(w_tv.data);
                    }
                    shards.push(PleShard::Planes {
                        weights: EngramBytes::Mapped(
                            st.tensor_range(&key)
                                .ok_or_else(|| format!("missing Engram weights {key}"))?,
                        ),
                        scales: PleParameter::open(&st, &format!("{sp}.scales"), warm_engram)?,
                        biases: PleParameter::open(&st, &format!("{sp}.biases"), warm_engram)?,
                    });
                }
                Some(PleGpu {
                    kv_proj,
                    norm_key,
                    norm_query,
                    norm_conv,
                    conv_w4,
                    hist9,
                    multipliers,
                    head_sizes,
                    head_offsets,
                    shards,
                })
            } else {
                None
            };

            let attn_hc = load_hyper_conn(
                &ctx,
                &st,
                fns._module,
                &format!("{lp}.attn_hyper_connection"),
                zero_centered,
                true,
            )?;
            let mlp_hc = load_hyper_conn(
                &ctx,
                &st,
                fns._module,
                &format!("{lp}.mlp_hyper_connection"),
                zero_centered,
                true,
            )?;

            let attn = if (l + 1) % 4 != 0 {
                let ap = format!("{lp}.linear_attn");
                let in_all = DenseProjection::load(
                    &ctx,
                    &st,
                    fns._module,
                    &[
                        (&format!("{ap}.in_proj_qkv"), 10_240),
                        (&format!("{ap}.in_proj_z"), 6_144),
                        (&format!("{ap}.in_proj_b"), 48),
                        (&format!("{ap}.in_proj_a"), 48),
                    ],
                    Q38_D,
                )?;
                let out_proj = DenseProjection::load(
                    &ctx,
                    &st,
                    fns._module,
                    &[(&format!("{ap}.out_proj"), Q38_D)],
                    6_144,
                )?;
                let conv_w4 = load_bf16_as_f32_buf(
                    &ctx,
                    &st,
                    &format!("{ap}.conv1d.weight"),
                    &[Q38_HC_D, 4, 1],
                    false,
                )?;
                let a_log = load_bf16_as_f32_buf(&ctx, &st, &format!("{ap}.A_log"), &[48], false)?;
                let dt_bias =
                    load_bf16_as_f32_buf(&ctx, &st, &format!("{ap}.dt_bias"), &[48], false)?;
                let norm_w =
                    load_bf16_as_f32_buf(&ctx, &st, &format!("{ap}.norm.weight"), &[128], false)?;
                let conv_hist3 = DeviceBuf::alloc_zeroed(&ctx, Q38_HC_D * 3 * 4)?;
                let state_f32 = DeviceBuf::alloc_zeroed(&ctx, 48 * 128 * 128 * 4)?;
                AttentionBranchGpu::Gdn {
                    in_all,
                    out_proj,
                    conv_w4,
                    a_log,
                    dt_bias,
                    norm_w,
                    conv_hist3,
                    state_f32,
                }
            } else {
                let sp = format!("{lp}.self_attn");
                let qkv_idx = DenseProjection::load(
                    &ctx,
                    &st,
                    fns._module,
                    &[
                        (&format!("{sp}.q_proj"), 12_288),
                        (&format!("{sp}.k_proj"), 512),
                        (&format!("{sp}.v_proj"), 512),
                        (&format!("{sp}.indexer.index_qk_proj"), 640),
                    ],
                    Q38_D,
                )?;
                let o_proj = DenseProjection::load(
                    &ctx,
                    &st,
                    fns._module,
                    &[(&format!("{sp}.o_proj"), Q38_D)],
                    6_144,
                )?;
                let q_norm_w = load_bf16_as_f32_buf(
                    &ctx,
                    &st,
                    &format!("{sp}.q_norm.weight"),
                    &[256],
                    zero_centered,
                )?;
                let k_norm_w = load_bf16_as_f32_buf(
                    &ctx,
                    &st,
                    &format!("{sp}.k_norm.weight"),
                    &[256],
                    zero_centered,
                )?;
                let idx_q_norm_w = load_bf16_as_f32_buf(
                    &ctx,
                    &st,
                    &format!("{sp}.indexer.q_layernorm.weight"),
                    &[128],
                    zero_centered,
                )?;
                let idx_k_norm_w = load_bf16_as_f32_buf(
                    &ctx,
                    &st,
                    &format!("{sp}.indexer.k_layernorm.weight"),
                    &[128],
                    zero_centered,
                )?;
                let kv_elem_bytes = if qsa_kv_int8 { 1usize } else { 2usize };
                let k_cache_fp16 = DeviceBuf::alloc_zeroed(&ctx, kv_cap * 512 * kv_elem_bytes)?;
                let v_cache_fp16 = DeviceBuf::alloc_zeroed(&ctx, kv_cap * 512 * kv_elem_bytes)?;
                let k_scales_f16 = if qsa_kv_int8 {
                    Some(DeviceBuf::alloc_zeroed(&ctx, kv_cap * 64)?)
                } else {
                    None
                };
                let v_scales_f16 = if qsa_kv_int8 {
                    Some(DeviceBuf::alloc_zeroed(&ctx, kv_cap * 64)?)
                } else {
                    None
                };
                let idx_raw_k_cache = DeviceBuf::alloc_zeroed(&ctx, kv_cap * 128 * 4)?;
                let idx_block_k_cache = DeviceBuf::alloc_zeroed(&ctx, init_blocks * 128 * 4)?;
                AttentionBranchGpu::Qsa {
                    qkv_idx,
                    o_proj,
                    q_norm_w,
                    k_norm_w,
                    idx_q_norm_w,
                    idx_k_norm_w,
                    k_cache_fp16,
                    v_cache_fp16,
                    k_scales_f16,
                    v_scales_f16,
                    idx_raw_k_cache,
                    idx_block_k_cache,
                }
            };

            let router_tv = st.require(&format!("{lp}.mlp.gate.weight"), "BF16", &[Q38_EXP, Q38_D]);
            let router_bf16 = DeviceBuf::from_host_bytes(&ctx, router_tv.data)?;
            let sh_gu_gate = DenseProjection::load(
                &ctx,
                &st,
                fns._module,
                &[
                    (&format!("{lp}.mlp.shared_expert.gate_proj"), Q38_MOE_FF),
                    (&format!("{lp}.mlp.shared_expert.up_proj"), Q38_MOE_FF),
                    (&format!("{lp}.mlp.shared_expert_gate"), 1),
                ],
                Q38_D,
            )?;
            let sh_down = DenseProjection::load(
                &ctx,
                &st,
                fns._module,
                &[(&format!("{lp}.mlp.shared_expert.down_proj"), Q38_D)],
                Q38_MOE_FF,
            )?;

            if matches!(sh_gu_gate, DenseProjection::Q8 { .. })
                || matches!(sh_down, DenseProjection::Q8 { .. })
            {
                module_function(&ctx, fns._module, "q38_shared_q8_projection")?;
            }
            partials.push(PartialLayer {
                ple,
                attn_hc,
                attn,
                mlp_hc,
                router_bf16,
                sh_gu_gate,
                sh_down,
            });
        }

        // Pass 2: Place `48` `switch_mlp` slabs (`1,425 MiB`/layer lossless Z24):
        //   - `72 GB` (`--spec 0`): `48/48` contiguous `Vram` (`0` PCIe spill).
        //   - `72 GB` (`--spec K`, `LEANSONIC_Q38_MTP_MOE=vram`): calibrated `Mixed` layers leave `2 GiB` VRAM for the MTP MoE.
        //   - `32 GB` / `16 GB`: `48/48` calibrated `Mixed` (`~9,728` hot experts on `PRO 4500 32GB`, `3.15x` Solo Decode!).
        // #306: keep all 48 target layers resident and let the MTP drafter's MoE slab live in
        // pinned host memory (`LEANSONIC_Q38_MTP_MOE=vram` restores the 2 GiB MTP reserve).
        // Every verify reads the target's experts, while the drafter reads only 10 of its 512
        // per step: on RTX PRO 5000 `--spec auto` went `194 -> 221 tok/s` (code edit) and
        // `206 -> 218` (JSON), `180 -> 175` (prose), with `K = 3` instead of `K = 2` verify
        // checkpoints in VRAM.
        let mtp_moe_vram = std::env::var("LEANSONIC_Q38_MTP_MOE").as_deref() == Ok("vram");
        let (init_free_vram, _) = ctx.mem_info()?;
        let vram_reserve_bytes: usize = if reserve_for_mtp && mtp_moe_vram {
            2_048 * 1024 * 1024
        } else if init_free_vram < (68usize << 30) {
            432 * 1024 * 1024
        } else {
            320 * 1024 * 1024
        };
        let host_ram_reserve_bytes: usize = 16 * 1024 * 1024 * 1024;
        let force_compact = std::env::var("LEANSONIC_SPILLED_MODE")
            .map(|v| v == "compact")
            .unwrap_or(false);
        let disable_z24 = std::env::var("LEANSONIC_NO_Z24")
            .map(|v| v == "1")
            .unwrap_or(false);
        let max_vram_layers: usize = std::env::var("LEANSONIC_MAX_RESIDENT_LAYERS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(Q38_LAYERS);

        let has_flist_moe = FlistExpertMatrixGpu::exists_in_sharded(
            &st,
            "language_model.model.layers.0.mlp.switch_mlp.w13_weight",
        );
        let mixed_plan = if has_flist_moe {
            None
        } else {
            MixedPlacementPlan::plan_for_device(
                &ctx,
                vram_reserve_bytes,
                host_ram_reserve_bytes,
                max_vram_layers,
                force_compact,
                disable_z24,
            )?
        };

        let mut flist_fns: Option<FlistModuleFns> = None;
        let mut d_flist_lut: Option<DeviceBuf> = None;
        if has_flist_moe {
            flist_fns = Some(load_flist_kernels(&ctx)?);
            let lut = build_flist_gauss_i8_lut();
            let lut_u8: &[u8] =
                unsafe { core::slice::from_raw_parts(lut.as_ptr().cast::<u8>(), lut.len()) };
            d_flist_lut = Some(DeviceBuf::from_host_bytes(&ctx, lut_u8)?);
        }

        let mut z24_lo_scratch = vec![0u32; SW_GROUPS_PER_PROJ / 2];
        let mut z24_hi_scratch = vec![0u32; SW_GROUPS_PER_PROJ / 4];

        let mut resident_expert_layers = 0usize;
        let mut pinned_expert_layers = 0usize;
        let mut compact_expert_layers = 0usize;
        let mut mixed_expert_layers = 0usize;
        let mut hot_resident_experts = 0usize;
        let mut z24_layers = 0usize;
        let mut layers = Vec::with_capacity(Q38_LAYERS);

        let (free_before_experts, _) = ctx.mem_info()?;
        let expert_vram_reserve = if has_flist_moe {
            vram_reserve_bytes.max(crate::vram_admission::FLIST_Q38_VRAM_RESERVE_BYTES)
        } else {
            vram_reserve_bytes
        };
        let est_layer_bytes = if has_flist_moe {
            let mut sum = 0usize;
            for l in 0..Q38_LAYERS {
                let swp = format!("language_model.model.layers.{l}.mlp.switch_mlp");
                sum = sum.saturating_add(
                    FlistExpertMatrixGpu::sharded_byte_len(&st, &format!("{swp}.w13_weight"))
                        .unwrap_or(0)
                        .saturating_add(
                            FlistExpertMatrixGpu::sharded_byte_len(
                                &st,
                                &format!("{swp}.w2_weight"),
                            )
                            .unwrap_or(0),
                        ),
                );
            }
            (sum / Q38_LAYERS).max(1)
        } else {
            SW_Z24_LAYER_BYTES
        };
        let q38_admission_fp = crate::vram_admission::ModelFootprint {
            fixed_weights_bytes: 0,
            expert_layers: Q38_LAYERS,
            bytes_per_expert_layer: est_layer_bytes,
            unembed_bytes: 0,
            cert_head_proxy_bytes: 0,
            kv_bytes_per_token_fp16: 0,
            kv_bytes_per_token_int8: 0,
            basin_kv_bytes_per_seq: 0,
            peak_scratch_bytes: 0,
            reserve_bytes: expert_vram_reserve,
            is_flist: has_flist_moe,
        };
        let q38_admission_plan = match crate::vram_admission::solve_vram_plan(
            free_before_experts,
            &q38_admission_fp,
            0,
            1,
            crate::vram_admission::KvMode::DenseFp16,
        ) {
            crate::vram_admission::AdmissionResult::Admitted(plan) => plan,
            crate::vram_admission::AdmissionResult::Rejected {
                min_required_bytes,
                free_vram_bytes,
            } => {
                return Err(format!(
                    "VRAM admission rejected for Qwen3.8 experts (#468): free={:.2} GiB < reserve={:.2} GiB; free GPU memory or lower --ctx",
                    free_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                    min_required_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                ));
            }
        };
        let admitted_vram_layers = max_vram_layers.min(q38_admission_plan.resident_layers);
        let mut expert_vram_ledger = crate::vram_admission::VramBudgetLedger::new(
            free_before_experts.saturating_sub(expert_vram_reserve),
        );

        for (l, part) in partials.into_iter().enumerate() {
            let swp = format!("language_model.model.layers.{l}.mlp.switch_mlp");
            if FlistExpertMatrixGpu::exists_in_sharded(&st, &format!("{swp}.w13_weight")) {
                let w13_key = format!("{swp}.w13_weight");
                let w2_key = format!("{swp}.w2_weight");
                let layer_bytes = FlistExpertMatrixGpu::sharded_byte_len(&st, &w13_key)?
                    .saturating_add(FlistExpertMatrixGpu::sharded_byte_len(&st, &w2_key)?);
                let want_vram = resident_expert_layers < admitted_vram_layers
                    && expert_vram_ledger
                        .try_reserve("q38_flist_layer", layer_bytes)
                        .is_ok();
                let host_pinned = !want_vram;
                let w13 = FlistExpertMatrixGpu::load_sharded_with_tier(
                    &ctx,
                    &st,
                    &w13_key,
                    Q38_EXP,
                    2 * Q38_MOE_FF,
                    Q38_D,
                    host_pinned,
                )?;
                let w2 = FlistExpertMatrixGpu::load_sharded_with_tier(
                    &ctx,
                    &st,
                    &w2_key,
                    Q38_EXP,
                    Q38_D,
                    Q38_MOE_FF,
                    host_pinned,
                )?;
                if want_vram {
                    resident_expert_layers += 1;
                    hot_resident_experts += Q38_EXP;
                } else {
                    pinned_expert_layers += 1;
                }
                z24_layers += 1;
                layers.push(Qwen38LayerGpu {
                    ple: part.ple,
                    attn_hc: part.attn_hc,
                    attn: part.attn,
                    mlp_hc: part.mlp_hc,
                    router_bf16: part.router_bf16,
                    sh_gu_gate: part.sh_gu_gate,
                    sh_down: part.sh_down,
                    switch_mlp: SwitchMlpTier::FlistVram { w13, w2 },
                });
                continue;
            }
            let gw = ExpertWeight::open(&st, &format!("{swp}.gate_proj.weight"), &[512, 640, 320])?;
            let gsc =
                ExpertParameter::open(&st, &format!("{swp}.gate_proj.scales"), &[512, 640, 80])?;
            let gbi =
                ExpertParameter::open(&st, &format!("{swp}.gate_proj.biases"), &[512, 640, 80])?;
            let uw = ExpertWeight::open(&st, &format!("{swp}.up_proj.weight"), &[512, 640, 320])?;
            let usc =
                ExpertParameter::open(&st, &format!("{swp}.up_proj.scales"), &[512, 640, 80])?;
            let ubi =
                ExpertParameter::open(&st, &format!("{swp}.up_proj.biases"), &[512, 640, 80])?;
            let dw = ExpertWeight::open(&st, &format!("{swp}.down_proj.weight"), &[512, 2560, 80])?;
            let dsc =
                ExpertParameter::open(&st, &format!("{swp}.down_proj.scales"), &[512, 2560, 20])?;
            let dbi =
                ExpertParameter::open(&st, &format!("{swp}.down_proj.biases"), &[512, 2560, 20])?;

            if let Some(LayerExpertPlan::Mixed(mask)) = mixed_plan.as_ref().map(|mp| &mp.layers[l])
            {
                let hot_in_layer = mask.iter().filter(|&&h| h).count();
                let mixed_tier = MixedExperts::load(
                    &ctx,
                    mask,
                    l,
                    [(gw, gsc, gbi), (uw, usc, ubi), (dw, dsc, dbi)],
                    &mut z24_lo_scratch,
                    &mut z24_hi_scratch,
                )?;
                mixed_expert_layers += 1;
                hot_resident_experts += hot_in_layer;
                z24_layers += 1;
                layers.push(Qwen38LayerGpu {
                    ple: part.ple,
                    attn_hc: part.attn_hc,
                    attn: part.attn,
                    mlp_hc: part.mlp_hc,
                    router_bf16: part.router_bf16,
                    sh_gu_gate: part.sh_gu_gate,
                    sh_down: part.sh_down,
                    switch_mlp: SwitchMlpTier::Mixed(mixed_tier),
                });
                continue;
            }

            let (free_vram, _) = ctx.mem_info()?;
            let want_vram = resident_expert_layers < admitted_vram_layers
                && free_vram > vram_reserve_bytes.saturating_add(SW_Z24_LAYER_BYTES)
                && expert_vram_ledger
                    .try_reserve("q38_z24_layer", SW_Z24_LAYER_BYTES)
                    .is_ok();
            let want_pinned = !want_vram
                && !force_compact
                && available_host_ram_bytes()
                    > host_ram_reserve_bytes.saturating_add(SW_Z24_LAYER_BYTES);

            let switch_mlp = if want_vram || want_pinned {
                let gsc = gsc.bytes(0, SW_GROUPS_PER_PROJ * 2)?;
                let gbi = gbi.bytes(0, SW_GROUPS_PER_PROJ * 2)?;
                let usc = usc.bytes(0, SW_GROUPS_PER_PROJ * 2)?;
                let ubi = ubi.bytes(0, SW_GROUPS_PER_PROJ * 2)?;
                let dsc = dsc.bytes(0, SW_GROUPS_PER_PROJ * 2)?;
                let dbi = dbi.bytes(0, SW_GROUPS_PER_PROJ * 2)?;
                // Attempt `0-ULP` lossless `24-bit` (`Z24`) packing first (`1,425 MiB` vs `1,500 MiB`).
                let z24_gate = if !disable_z24 {
                    pack_z24_sb_slice(&gsc, &gbi, &mut z24_lo_scratch, &mut z24_hi_scratch)
                } else {
                    None
                };

                if let Some((g_sc_m1, g_bi_m1)) = z24_gate {
                    if want_vram {
                        let slab = DeviceBuf::alloc_uninit(&ctx, SW_Z24_LAYER_BYTES)?;
                        slab.copy_from_host_at(ZOFF_GATE_W, &gw.whole()?)?;
                        slab.copy_from_host_at(ZOFF_GATE_LO, u32_slice_bytes(&z24_lo_scratch))?;
                        slab.copy_from_host_at(ZOFF_GATE_HI, u32_slice_bytes(&z24_hi_scratch))?;

                        let (u_sc_m1, u_bi_m1) =
                            pack_z24_sb_slice(&usc, &ubi, &mut z24_lo_scratch, &mut z24_hi_scratch)
                                .ok_or_else(|| {
                                    format!("layer {l} up_proj exceeded Z24 exponent span")
                                })?;
                        slab.copy_from_host_at(ZOFF_UP_W, &uw.whole()?)?;
                        slab.copy_from_host_at(ZOFF_UP_LO, u32_slice_bytes(&z24_lo_scratch))?;
                        slab.copy_from_host_at(ZOFF_UP_HI, u32_slice_bytes(&z24_hi_scratch))?;

                        let (d_sc_m1, d_bi_m1) =
                            pack_z24_sb_slice(&dsc, &dbi, &mut z24_lo_scratch, &mut z24_hi_scratch)
                                .ok_or_else(|| {
                                    format!("layer {l} down_proj exceeded Z24 exponent span")
                                })?;
                        slab.copy_from_host_at(ZOFF_DOWN_W, &dw.whole()?)?;
                        slab.copy_from_host_at(ZOFF_DOWN_LO, u32_slice_bytes(&z24_lo_scratch))?;
                        slab.copy_from_host_at(ZOFF_DOWN_HI, u32_slice_bytes(&z24_hi_scratch))?;

                        resident_expert_layers += 1;
                        hot_resident_experts += Q38_EXP;
                        z24_layers += 1;
                        SwitchMlpTier::Vram {
                            buf: slab,
                            z24: Some(Z24LayerBases {
                                up_packed_m1: (g_sc_m1 as u32)
                                    | ((g_bi_m1 as u32) << 8)
                                    | ((u_sc_m1 as u32) << 16)
                                    | ((u_bi_m1 as u32) << 24),
                                down_packed_m1: (d_sc_m1 as u32) | ((d_bi_m1 as u32) << 8),
                            }),
                        }
                    } else {
                        let slab = PinnedHostBuf::alloc_uninit(&ctx, SW_Z24_LAYER_BYTES)?;
                        parallel_copy_into_pinned(
                            slab.host_ptr,
                            &[
                                (ZOFF_GATE_W, &gw.whole()?),
                                (ZOFF_GATE_LO, u32_slice_bytes(&z24_lo_scratch)),
                                (ZOFF_GATE_HI, u32_slice_bytes(&z24_hi_scratch)),
                            ],
                        );
                        let (u_sc_m1, u_bi_m1) =
                            pack_z24_sb_slice(&usc, &ubi, &mut z24_lo_scratch, &mut z24_hi_scratch)
                                .ok_or_else(|| {
                                    format!("layer {l} up_proj exceeded Z24 exponent span")
                                })?;
                        parallel_copy_into_pinned(
                            slab.host_ptr,
                            &[
                                (ZOFF_UP_W, &uw.whole()?),
                                (ZOFF_UP_LO, u32_slice_bytes(&z24_lo_scratch)),
                                (ZOFF_UP_HI, u32_slice_bytes(&z24_hi_scratch)),
                            ],
                        );
                        let (d_sc_m1, d_bi_m1) =
                            pack_z24_sb_slice(&dsc, &dbi, &mut z24_lo_scratch, &mut z24_hi_scratch)
                                .ok_or_else(|| {
                                    format!("layer {l} down_proj exceeded Z24 exponent span")
                                })?;
                        parallel_copy_into_pinned(
                            slab.host_ptr,
                            &[
                                (ZOFF_DOWN_W, &dw.whole()?),
                                (ZOFF_DOWN_LO, u32_slice_bytes(&z24_lo_scratch)),
                                (ZOFF_DOWN_HI, u32_slice_bytes(&z24_hi_scratch)),
                            ],
                        );

                        pinned_expert_layers += 1;
                        z24_layers += 1;
                        SwitchMlpTier::HostPinned {
                            buf: slab,
                            z24: Some(Z24LayerBases {
                                up_packed_m1: (g_sc_m1 as u32)
                                    | ((g_bi_m1 as u32) << 8)
                                    | ((u_sc_m1 as u32) << 16)
                                    | ((u_bi_m1 as u32) << 24),
                                down_packed_m1: (d_sc_m1 as u32) | ((d_bi_m1 as u32) << 8),
                            }),
                        }
                    }
                } else {
                    let slices: [(usize, &[u8]); 9] = [
                        (OFF_GATE_W, &gw.whole()?),
                        (OFF_GATE_SC, &gsc),
                        (OFF_GATE_BI, &gbi),
                        (OFF_UP_W, &uw.whole()?),
                        (OFF_UP_SC, &usc),
                        (OFF_UP_BI, &ubi),
                        (OFF_DOWN_W, &dw.whole()?),
                        (OFF_DOWN_SC, &dsc),
                        (OFF_DOWN_BI, &dbi),
                    ];
                    if resident_expert_layers < max_vram_layers
                        && free_vram > vram_reserve_bytes.saturating_add(SW_LAYER_BYTES)
                    {
                        let slab = DeviceBuf::alloc_uninit(&ctx, SW_LAYER_BYTES)?;
                        for &(off, bytes) in &slices {
                            slab.copy_from_host_at(off, bytes)?;
                        }
                        resident_expert_layers += 1;
                        SwitchMlpTier::Vram {
                            buf: slab,
                            z24: None,
                        }
                    } else if !force_compact
                        && available_host_ram_bytes()
                            > host_ram_reserve_bytes.saturating_add(SW_LAYER_BYTES)
                    {
                        let slab = PinnedHostBuf::alloc_uninit(&ctx, SW_LAYER_BYTES)?;
                        parallel_copy_into_pinned(slab.host_ptr, &slices);
                        pinned_expert_layers += 1;
                        SwitchMlpTier::HostPinned {
                            buf: slab,
                            z24: None,
                        }
                    } else {
                        compact_expert_layers += 1;
                        SwitchMlpTier::MmapCompact { layer_idx: l }
                    }
                }
            } else {
                compact_expert_layers += 1;
                SwitchMlpTier::MmapCompact { layer_idx: l }
            };

            layers.push(Qwen38LayerGpu {
                ple: part.ple,
                attn_hc: part.attn_hc,
                attn: part.attn,
                mlp_hc: part.mlp_hc,
                router_bf16: part.router_bf16,
                sh_gu_gate: part.sh_gu_gate,
                sh_down: part.sh_down,
                switch_mlp,
            });
        }
        drop(z24_lo_scratch);
        drop(z24_hi_scratch);

        let (compact_host_stage, compact_dev_stage) = if compact_expert_layers > 0 {
            (
                Some(PinnedHostBuf::alloc_uninit(&ctx, COMPACT_TOTAL_BYTES)?),
                Some(DeviceBuf::alloc_zeroed(&ctx, COMPACT_TOTAL_BYTES)?),
            )
        } else {
            (None, None)
        };

        let flist_scratch_init = if has_flist_moe {
            Some(FlistQ38Scratch::alloc(&ctx, Q38_MAX_VERIFY_BATCH)?)
        } else {
            None
        };

        let basin_kv = if use_basin_kv {
            let rt = Q38BasinKvRuntime::new(basin_cfg, &layers);
            let n_qsa = rt.stores.len();
            let sparse_mib = (n_qsa * kv_cap * Q38_QSA_N_KV * Q38_QSA_HD * 4) / (1024 * 1024);
            let dense_mib = (n_qsa * max_ctx * Q38_QSA_N_KV * Q38_QSA_HD * 4) / (1024 * 1024);
            eprintln!(
                "[LeanSonic GPU] BasinKV O(1) Sparse KV (Qwen3.8): W={} (Sinks={} Sparse={} Local={}) | alpha={:.2} | rope_dim={} | host={:?} | QSA KV VRAM: {} MiB (vs {} MiB dense, saved {} MiB)",
                basin_cfg.working_set,
                basin_cfg.sinks,
                basin_cfg.sparse_blocks() * basin_cfg.block_size,
                basin_cfg.local_window,
                basin_cfg.alpha,
                Q38_QSA_ROPE_DIM,
                basin_cfg.host_format,
                sparse_mib,
                dense_mib,
                dense_mib.saturating_sub(sparse_mib),
            );
            Some(std::cell::RefCell::new(rt))
        } else {
            None
        };

        let mut engine = Self {
            ctx,
            fns,
            pdl,
            zero_centered,
            all_layers_z24: z24_layers == Q38_LAYERS,
            sharded_mmap: st,
            embed,
            final_hc,
            lm_head,
            inv_freq32,
            layers,
            resident_expert_layers,
            pinned_expert_layers,
            compact_expert_layers,
            mixed_expert_layers,
            hot_resident_experts,
            max_ctx,
            kv_cap,
            enable_cuda_graph,
            use_gdn_sigmoid_gate,
            ple_stage_ring,
            tok_stage_ring,
            d_ple_emb,
            d_ple_kv,
            ple_ready_event,
            ple_prev2: Q38_PLE_EOS_ID,
            ple_prev1: Q38_PLE_EOS_ID,
            engram_gpu: None,
            compact_host_stage,
            compact_dev_stage,
            d_token_in,
            d_token_out,
            d_pos,
            d_global_pos,
            basin_kv,
            d_hc,
            d_hc_normed,
            d_hc_low,
            d_hc_inj4,
            d_mixed,
            d_branch_out,
            d_gdn_in,
            d_qkv_conv,
            d_gdn_out,
            d_qsa_proj,
            d_q_rot,
            d_q_gate,
            d_idx_q,
            d_qsa_scores,
            d_qsa_mask,
            qsa_scratch,
            qsa_kv_int8,
            d_attn_out,
            d_router_logits,
            d_sel_ids10,
            d_sel_wts11,
            d_moe_act11,
            d_logits,
            cert_head: None,
            logits_dirty: std::cell::Cell::new(false),
            wide_prefill: None,
            hybrid_spilled: std::cell::RefCell::new(None),
            hybrid_decode_b1: std::cell::RefCell::new(None),
            batch_bufs: None,
            verify_ckpt: None,
            host_pos: 0,
            decode_graph: None,
            prefill_graph: None,
            verify_graphs: core::array::from_fn(|_| None),
            flist_fns,
            d_flist_lut,
            flist_scratch: std::cell::RefCell::new(flist_scratch_init),
            loop_adapter: None,
            replay_ssm: std::env::var("LEANSONIC_REPLAY_SSM")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false),
        };

        if let Ok(adapter_path) = std::env::var("LEANSONIC_LOOP_ADAPTER") {
            let trimmed = adapter_path.trim();
            if !trimmed.is_empty() {
                let mode = crate::qwen38_loop_adapter::LoopPassesMode::from_env()?;
                let adapter = crate::qwen38_loop_adapter::Qwen38LoopAdapterGpu::load(
                    &engine.ctx,
                    Path::new(trimmed),
                    mode,
                    engine.kv_cap,
                    engine.qsa_kv_int8,
                )?;
                eprintln!(
                    "[qwen38-gpu] Loaded modular Looped Adapter: {} (sha256={}..., mode={}, active_passes={}, effective_layers={})",
                    adapter.path.display(),
                    &adapter.sha256[..12],
                    adapter.mode.as_str(),
                    adapter.active_passes,
                    if adapter.active_passes >= 2 { 64 } else { 48 },
                );
                engine.loop_adapter = Some(adapter);
            }
        }

        engine.init_cert_head()?;

        let engram_bytes: usize = engine
            .layers
            .iter()
            .filter_map(|layer| layer.ple.as_ref())
            .flat_map(|ple| &ple.shards)
            .map(|s| s.bytes(&engine.sharded_mmap))
            .sum();
        let (free_vram_before_engram, _) = engine.ctx.mem_info()?;
        let headroom_bytes = EngramPolicy::parse_headroom_bytes(
            std::env::var("LEANSONIC_Q38_ENGRAM_HEADROOM_GIB")
                .ok()
                .as_deref(),
        );
        let vram_reserve_bytes = EngramPolicy::parse_vram_reserve_bytes(
            std::env::var("LEANSONIC_Q38_ENGRAM_VRAM_RESERVE_MIB")
                .ok()
                .as_deref(),
        );
        let engram_policy = EngramPolicy::choose_tiered(
            std::env::var("LEANSONIC_Q38_ENGRAM").ok().as_deref(),
            headroom_bytes,
            engram_bytes,
            free_vram_before_engram,
            vram_reserve_bytes,
            available_host_ram_bytes(),
        );
        let engram_kind = engine.init_engram_tiering(engram_policy, vram_reserve_bytes)?;

        // Capture CUDA graphs AFTER `init_engram_tiering` so `decode_graph` and `prefill_graph`
        // natively capture `ple_stream` fork-join + `q38_engram_gather_gpu` behind Layer 0!
        engine.rebuild_graphs_if_enabled()?;

        let engram_gib = engram_bytes as f64 / (1u64 << 30) as f64;
        let load_s = t0.elapsed().as_secs_f64();
        eprintln!(
            "[Qwen38GpuEngine] Loaded {} ({} shards, zero_norm={}, pdl={}, z24={}/48, graph={}) on {} in {:.2}s | Experts: {}/48 VRAM + {}/48 CalibratedMixed ({}/24576 hot VRAM) + {}/48 HostPinned + {}/48 MmapCompact + {engram_gib:.1}GiB {engram_kind} Engram",
            dir.display(),
            engine.sharded_mmap.num_shards(),
            zero_centered,
            engine.pdl,
            z24_layers,
            engine.decode_graph.is_some(),
            engine.ctx.device_name,
            load_s,
            resident_expert_layers,
            mixed_expert_layers,
            hot_resident_experts,
            pinned_expert_layers,
            compact_expert_layers,
        );

        Ok(engine)
    }

    fn init_engram_tiering(
        &mut self,
        policy: EngramPolicy,
        vram_reserve_bytes: usize,
    ) -> Result<String, String> {
        let Some(ple) = self.layers.get_mut(1).and_then(|ly| ly.ple.as_mut()) else {
            return Ok("None".into());
        };
        let threads = std::thread::available_parallelism()
            .map_or(4, usize::from)
            .min(16);

        if matches!(policy, EngramPolicy::Mapped | EngramPolicy::DirectIo) {
            return Ok("Mmap".into());
        }
        if policy == EngramPolicy::Resident {
            let t_copy = Instant::now();
            let mut entries: Vec<&mut EngramBytes> = Vec::new();
            for shard in &mut ple.shards {
                shard.push_entries(&mut entries);
            }
            make_resident(&self.sharded_mmap, &mut entries, threads);
            eprintln!(
                "[Qwen38GpuEngine] Engram locked/resident in host RAM in {:.2}s",
                t_copy.elapsed().as_secs_f64()
            );
            return Ok("Resident".into());
        }

        let t_copy = Instant::now();
        let (free_vram, _) = self.ctx.mem_info()?;
        // Host-pinned Engram (`EngramPolicy::Pinned`) keeps 100% of Engram shards in main
        // memory (`0/128 VRAM + 128/128 HostPinned`) so GPU VRAM stays wide open for KV cache,
        // MTP drafter, and wide prefill chunks. VRAM placement is opt-in via
        // `LEANSONIC_Q38_ENGRAM=vram`.
        let mut rem_vram = if policy == EngramPolicy::Vram {
            free_vram.saturating_sub(vram_reserve_bytes.max(512 << 20))
        } else {
            0
        };

        // Round-robin `1` shard per Engram head (`s = (i % 16) * 8 + (i / 16)`) so leftover VRAM
        // distributes cache hits evenly across all 16 bigram/trigram heads.
        let mut vram_shards = 0usize;
        for i in 0..ple.shards.len() {
            let s = (i % 16) * 8 + (i / 16);
            if s >= ple.shards.len() {
                continue;
            }
            let sz = ple.shards[s].bytes(&self.sharded_mmap);
            if sz <= rem_vram && ple.shards[s].upload_to_vram(&self.ctx, &self.sharded_mmap)? {
                rem_vram = rem_vram.saturating_sub(sz);
                vram_shards += 1;
            }
        }

        let mut remaining_entries: Vec<&mut EngramBytes> = Vec::new();
        for shard in &mut ple.shards {
            if !shard.is_vram() {
                shard.push_entries(&mut remaining_entries);
            }
        }
        if !remaining_entries.is_empty() {
            make_pinned(
                &self.ctx,
                &self.sharded_mmap,
                &mut remaining_entries,
                threads,
            );
        }

        let pinned_shards = ple.shards.iter().filter(|s| s.is_pinned()).count();
        let mut dict_pool: Vec<u8> = Vec::new();
        let mut descs: Vec<Q38ShardGpuDesc> = Vec::with_capacity(ple.shards.len());
        let mut all_mapped_to_gpu = true;
        for shard in &ple.shards {
            if let Some(d) = shard.build_gpu_desc(
                &self.sharded_mmap,
                Q38_PLE_SHARD_ROWS as usize,
                &mut dict_pool,
            )? {
                descs.push(d);
            } else {
                all_mapped_to_gpu = false;
                break;
            }
        }

        if all_mapped_to_gpu {
            let meta = Q38PleMetaGpu {
                multipliers: [
                    ple.multipliers[0],
                    ple.multipliers[1],
                    ple.multipliers[2],
                    0,
                ],
                head_sizes: ple.head_sizes,
                head_offsets: ple.head_offsets,
                shard_rows: Q38_PLE_SHARD_ROWS,
                num_shards: ple.shards.len() as u32,
                _pad: 0,
            };
            let gpu_engram = GpuEngramEngine::new(
                &self.ctx,
                prefill::MAX_PROMPT_ROWS,
                &meta,
                descs,
                &dict_pool,
                vram_shards,
                pinned_shards,
            )?;
            let thp_shards = ple.shards.iter().filter(|sh| sh.is_thp_advised()).count();
            let thp_tag = if thp_shards > 0 {
                "MADV_HUGEPAGE"
            } else {
                "fallback"
            };
            eprintln!(
                "[Qwen38GpuEngine] Engram GPU gather active in {:.2}s ({}/{} VRAM + {}/{} HostPinned, thp={} ({}/{}), dict={:.1}KiB VRAM, 0B SSD)",
                t_copy.elapsed().as_secs_f64(),
                vram_shards,
                ple.shards.len(),
                pinned_shards,
                ple.shards.len(),
                thp_tag,
                thp_shards,
                ple.shards.len(),
                (dict_pool.len() as f64) / 1024.0,
            );
            self.engram_gpu = Some(gpu_engram);
            Ok(format!(
                "GPU({vram_shards}/{}VRAM+{pinned_shards}Pinned)",
                ple.shards.len()
            ))
        } else {
            eprintln!(
                "[Qwen38GpuEngine] Engram partially resident in {:.2}s ({vram_shards} VRAM + {pinned_shards} Pinned; host fallback active)",
                t_copy.elapsed().as_secs_f64()
            );
            Ok("Resident".into())
        }
    }

    fn demote_one_vram_engram_shard(&mut self) -> Result<bool, String> {
        let Some(eg) = self.engram_gpu.as_mut() else {
            return Ok(false);
        };
        if eg.vram_shards == 0 {
            return Ok(false);
        }
        let Some(ple) = self.layers.get_mut(1).and_then(|ly| ly.ple.as_mut()) else {
            return Ok(false);
        };
        let Some(idx) = ple.shards.iter().rposition(|s| s.is_vram()) else {
            return Ok(false);
        };
        if !ple.shards[idx].demote_vram_to_pinned(
            &self.ctx,
            &self.sharded_mmap,
            &mut eg.host_descs[idx],
        )? {
            return Ok(false);
        }
        eg.vram_shards -= 1;
        eg.pinned_shards += 1;
        eg.refresh_descs()?;
        Ok(true)
    }

    fn rebuild_graphs_if_enabled(&mut self) -> Result<(), String> {
        self.decode_graph = None;
        self.prefill_graph = None;
        self.verify_graphs = core::array::from_fn(|_| None);
        if self.enable_cuda_graph
            && self.compact_expert_layers == 0
            && !self.hybrid_decode_b1_enabled()
        {
            self.decode_graph = Some(CapturedGraphExec::capture(&self.ctx, |stream| {
                self.enqueue_all_48_layers(stream, true, false)
            })?);
            self.prefill_graph = Some(CapturedGraphExec::capture(&self.ctx, |stream| {
                self.enqueue_all_48_layers(stream, false, false)
            })?);
            self.reset()?;
        }
        Ok(())
    }

    /// Elastically expands QSA KV caches when sequence length crosses `self.kv_cap`.
    /// Under pressure, move fully resident expert layers and then hot mixed-layer slabs
    /// into mapped host memory to make room for the larger cache.
    fn ensure_kv_capacity(&mut self, needed_tokens: usize) -> Result<(), String> {
        if self.basin_kv.is_some() || needed_tokens <= self.kv_cap {
            return Ok(());
        }
        if needed_tokens > self.max_ctx {
            return Err(format!(
                "sequence length {needed_tokens} exceeds max_ctx {}",
                self.max_ctx
            ));
        }

        self.ctx.bind_current()?;
        self.ctx.sync_compute()?;
        self.ctx.sync_h2d()?;
        if let Some(eg) = &self.engram_gpu {
            eg.sync_ple_stream()?;
        }
        self.decode_graph = None;
        self.prefill_graph = None;
        self.verify_graphs = core::array::from_fn(|_| None);

        // Wide score/mask strides depend on kv_cap. Release the obsolete
        // scratch before deciding whether KV growth must evict any experts.
        self.wide_prefill = None;

        // Release temporary wide-prefill scratch (~450 MiB) before checking `free_vram`
        // so transient prefill workspace never triggers unnecessary MoE layer demotion!
        self.wide_prefill = None;

        let new_cap = if needed_tokens <= 16_384 {
            let mut c = self.kv_cap.max(4096);
            while c < needed_tokens {
                c = (c * 2).min(self.max_ctx);
            }
            c
        } else {
            // Above 16K, grow in 4,096-token increments (+84 MiB) instead of doubling 16K -> 32K
            // (+336 MiB), avoiding unnecessary 1.4 GiB MoE layer eviction during 16K -> 2K decode (#406).
            ((needed_tokens + 2_047).next_multiple_of(4_096)).min(self.max_ctx)
        };
        let delta_tokens = new_cap.saturating_sub(self.kv_cap);
        // 12 QSA layers: Group-32 Affine INT8 (`576 B` K + `576 B` V + `512 B` idx_raw + `128 B` idx_blk
        // = `21,504 B/tok`) vs FP16 (`32,256 B/tok`).
        let qsa_bytes_per_tok = if self.qsa_kv_int8 { 21_504 } else { 32_256 };
        let extra_vram_needed = delta_tokens * qsa_bytes_per_tok + 128 * 1024 * 1024;
        let (mut free_vram, _) = self.ctx.mem_info()?;

        // Reclaim VRAM from cold Engram shards (~1.5 KiB/tok PCIe cost) BEFORE demoting hot
        // 1.4 GiB MoE expert layers (~25 MiB/tok PCIe cost).
        while free_vram < extra_vram_needed && self.demote_one_vram_engram_shard()? {
            (free_vram, _) = self.ctx.mem_info()?;
        }

        // Reclaim optional Certified Proxy LM Head (~352 MiB) BEFORE demoting any
        // 1.4 GiB MoE expert layer when QSA KV expands to long contexts.
        if free_vram < extra_vram_needed
            && self
                .cert_head
                .as_ref()
                .is_some_and(|ch| ch.policy() != crate::certified_head::CertHeadPolicy::ForceAllM)
        {
            self.cert_head = None;
            (free_vram, _) = self.ctx.mem_info()?;
        }

        // Lean 4 Dynamic Dense KV Growth Admission (`VramAdmission.growKvStep`, #464):
        // compute exact required elastic expert demotions (covering both Z24 `Vram` and `FlistVram`)
        // and fail closed deterministically before any CUDA OOM if VRAM budget is exhausted.
        let bytes_per_resident_layer = self
            .layers
            .iter()
            .rev()
            .find_map(|ly| match &ly.switch_mlp {
                SwitchMlpTier::Vram { buf, .. } => Some(buf.byte_len),
                SwitchMlpTier::FlistVram { w13, w2 } => {
                    let b = w13.vram_bytes() + w2.vram_bytes();
                    (b > 0).then_some(b)
                }
                _ => None,
            })
            .unwrap_or(SW_Z24_LAYER_BYTES);
        let reserve_for_growth = 128 * 1024 * 1024;
        let kv_cur_bytes = self.kv_cap.saturating_mul(qsa_bytes_per_tok);
        let resident_bytes = self
            .resident_expert_layers
            .saturating_mul(bytes_per_resident_layer);
        let live_state = crate::vram_admission::VramState {
            resident_layers: self.resident_expert_layers,
            kv_cap_tokens: self.kv_cap,
            base_used_bytes: reserve_for_growth,
            bytes_per_expert_layer: bytes_per_resident_layer,
            kv_bytes_per_token: qsa_bytes_per_tok,
            budget_bytes: free_vram
                .saturating_add(resident_bytes)
                .saturating_add(kv_cur_bytes),
        };
        let (planned_demote, planned_max_safe_ctx) =
            match crate::vram_admission::grow_kv_step(live_state, delta_tokens) {
                crate::vram_admission::GrowResult::Ok { demoted_layers, .. } => {
                    (Some(demoted_layers), None)
                }
                crate::vram_admission::GrowResult::ContextLimitReached { max_safe_ctx } => {
                    (None, Some(max_safe_ctx))
                }
            };

        let mut demoted_so_far = 0usize;
        let max_demote = planned_demote.unwrap_or(self.resident_expert_layers);
        while free_vram < extra_vram_needed
            && self.resident_expert_layers > 0
            && demoted_so_far < max_demote
        {
            if let Some(demote_idx) = self
                .layers
                .iter()
                .rposition(|ly| matches!(ly.switch_mlp, SwitchMlpTier::Vram { .. }))
            {
                self.pin_full_expert_layer(demote_idx)?;
                demoted_so_far += 1;
                (free_vram, _) = self.ctx.mem_info()?;
            } else if let Some(demote_idx) = self.layers.iter().rposition(|ly| {
                matches!(
                    &ly.switch_mlp,
                    SwitchMlpTier::FlistVram { w13, w2 }
                        if w13.vram_bytes() + w2.vram_bytes() > 0
                )
            }) {
                if let SwitchMlpTier::FlistVram { w13, w2 } =
                    &mut self.layers[demote_idx].switch_mlp
                {
                    let _ = w13.demote_to_host_pinned(&self.ctx)?;
                    let _ = w2.demote_to_host_pinned(&self.ctx)?;
                }
                self.resident_expert_layers = self.resident_expert_layers.saturating_sub(1);
                self.pinned_expert_layers += 1;
                demoted_so_far += 1;
                (free_vram, _) = self.ctx.mem_info()?;
            } else {
                break;
            }
        }
        if free_vram < extra_vram_needed {
            for layer in self.layers.iter_mut().rev() {
                if let SwitchMlpTier::Mixed(mixed) = &mut layer.switch_mlp {
                    let moved = mixed.pin_hot_experts(&self.ctx)?;
                    if moved > 0 {
                        self.hot_resident_experts -= moved;
                        (free_vram, _) = self.ctx.mem_info()?;
                        if free_vram >= extra_vram_needed {
                            break;
                        }
                    }
                }
            }
        }
        if free_vram < extra_vram_needed {
            let max_safe_ctx = planned_max_safe_ctx.unwrap_or(self.kv_cap);
            return Err(format!(
                "ContextLimitReached {{ max_safe_ctx: {max_safe_ctx} }}: VRAM admission rejected dynamic KV growth to {new_cap} tokens (#468): free={:.2} GiB < needed={:.2} GiB; enable --sparse-kv (BasinKV) or reduce --ctx",
                free_vram as f64 / (1024.0 * 1024.0 * 1024.0),
                extra_vram_needed as f64 / (1024.0 * 1024.0 * 1024.0),
            ));
        }

        let new_blocks = (new_cap / 4) + 16;
        let valid_toks = self.host_pos.min(self.kv_cap);
        let valid_blocks = valid_toks / 4;

        for layer in &mut self.layers {
            if let AttentionBranchGpu::Qsa {
                k_cache_fp16,
                v_cache_fp16,
                k_scales_f16,
                v_scales_f16,
                idx_raw_k_cache,
                idx_block_k_cache,
                ..
            } = &mut layer.attn
            {
                let grow_buf = |old: &DeviceBuf,
                                new_bytes: usize,
                                copy_bytes: usize|
                 -> Result<DeviceBuf, String> {
                    let nb = DeviceBuf::alloc_zeroed(&self.ctx, new_bytes)?;
                    if copy_bytes > 0 {
                        unsafe {
                            check_cu(
                                (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                    nb.ptr,
                                    old.ptr,
                                    copy_bytes,
                                    self.ctx.compute_stream,
                                ),
                                "DtoD(grow QSA KV)",
                            )?;
                        }
                        self.ctx.sync_compute()?;
                    }
                    Ok(nb)
                };

                let kv_elem_bytes = if self.qsa_kv_int8 { 1usize } else { 2usize };
                let nk = grow_buf(
                    k_cache_fp16,
                    new_cap * 512 * kv_elem_bytes,
                    valid_toks * 512 * kv_elem_bytes,
                )?;
                *k_cache_fp16 = nk;
                let nv = grow_buf(
                    v_cache_fp16,
                    new_cap * 512 * kv_elem_bytes,
                    valid_toks * 512 * kv_elem_bytes,
                )?;
                *v_cache_fp16 = nv;
                if let Some(ks) = k_scales_f16 {
                    *ks = grow_buf(ks, new_cap * 64, valid_toks * 64)?;
                }
                if let Some(vs) = v_scales_f16 {
                    *vs = grow_buf(vs, new_cap * 64, valid_toks * 64)?;
                }
                let nraw = grow_buf(idx_raw_k_cache, new_cap * 128 * 4, valid_toks * 128 * 4)?;
                *idx_raw_k_cache = nraw;
                let nblk = grow_buf(
                    idx_block_k_cache,
                    new_blocks * 128 * 4,
                    valid_blocks * 128 * 4,
                )?;
                *idx_block_k_cache = nblk;
            }
        }

        if let Some(ref mut adapter) = self.loop_adapter {
            adapter.resize_pass1_qsa(
                &self.ctx,
                self.ctx.compute_stream,
                valid_toks,
                new_cap,
                self.qsa_kv_int8,
            )?;
            self.ctx.sync_compute()?;
        }

        self.d_qsa_scores = DeviceBuf::alloc_zeroed(&self.ctx, new_blocks * 4)?;
        self.d_qsa_mask = DeviceBuf::alloc_zeroed(&self.ctx, new_blocks * 4)?;
        if let Some(bb) = &mut self.batch_bufs {
            if bb.mask_stride < new_blocks {
                bb.d_b_qsa_scores =
                    DeviceBuf::alloc_zeroed(&self.ctx, Q38_MAX_BATCH * new_blocks * 4)?;
                bb.d_b_qsa_mask =
                    DeviceBuf::alloc_zeroed(&self.ctx, Q38_MAX_BATCH * new_blocks.max(512) * 4)?;
                bb.mask_stride = new_blocks;
            }
        }
        self.kv_cap = new_cap;

        if self.enable_cuda_graph
            && self.compact_expert_layers == 0
            && !self.hybrid_decode_b1_enabled()
        {
            // Re-capture graphs against the new KV cache pointers WITHOUT resetting live `host_pos`/states!
            let saved_pos = self.host_pos;
            let saved_p1 = self.ple_prev1;
            let saved_p2 = self.ple_prev2;
            self.decode_graph = Some(CapturedGraphExec::capture(&self.ctx, |stream| {
                self.enqueue_all_48_layers(stream, true, false)
            })?);
            self.prefill_graph = Some(CapturedGraphExec::capture(&self.ctx, |stream| {
                self.enqueue_all_48_layers(stream, false, false)
            })?);
            self.host_pos = saved_pos;
            self.ple_prev1 = saved_p1;
            self.ple_prev2 = saved_p2;
        }
        Ok(())
    }

    /// Apply a packed `uint32_t` grammar allow-bitset (`~31 KB`, 32x smaller than `f32[Q38_VOCAB]`)
    /// directly onto `d_logits` on GPU (`0-ULP` for allowed tokens, `-inf` for disallowed, `#454`).
    pub fn apply_grammar_bitset(&self, bitset: &crate::grammar::AllowBitset) -> Result<(), String> {
        let Some(f_mask) = self.fns.apply_bitset_mask_f32 else {
            return Err("q38_apply_bitset_mask_f32 kernel not present in CUDA module".into());
        };
        let words = bitset.as_u32_slice();
        let bytes = unsafe {
            core::slice::from_raw_parts(words.as_ptr().cast::<u8>(), std::mem::size_of_val(words))
        };
        let d_bits = DeviceBuf::from_host_bytes(&self.ctx, bytes)?;
        let mut p_logits = self.d_logits.ptr;
        let mut p_bits = d_bits.ptr;
        let mut v_sz = bitset.n_vocab().min(Q38_VOCAB) as i32;
        let mut args = kargs![p_logits, p_bits, v_sz];
        let gx = (v_sz as u32).div_ceil(256);
        self.launch_kern(
            self.ctx.compute_stream,
            f_mask,
            (gx, 1),
            256,
            &mut args,
            "q38_apply_bitset_mask_f32",
        )?;
        self.ctx.sync_compute()
    }

    pub fn reset(&mut self) -> Result<(), String> {
        self.ctx.bind_current()?;
        self.ctx.sync_compute()?;
        self.ctx.sync_h2d()?;
        if let Some(eg) = &mut self.engram_gpu {
            eg.sync_ple_stream()?;
            eg.batch_seq = 0;
        }
        self.host_pos = 0;
        self.logits_dirty.set(false);
        self.ple_prev2 = Q38_PLE_EOS_ID;
        self.ple_prev1 = Q38_PLE_EOS_ID;
        if let Some(ref bkv) = self.basin_kv {
            bkv.borrow_mut().reset();
        }
        unsafe {
            check_cu(
                (self.ctx.api.cuMemsetD8_v2)(self.d_pos.ptr, 0, self.d_pos.byte_len),
                "zero(d_pos)",
            )?;
            check_cu(
                (self.ctx.api.cuMemsetD8_v2)(self.d_global_pos.ptr, 0, self.d_global_pos.byte_len),
                "zero(d_global_pos)",
            )?;
            for l in &self.layers {
                if let Some(ple) = &l.ple {
                    check_cu(
                        (self.ctx.api.cuMemsetD8_v2)(ple.hist9.ptr, 0, ple.hist9.byte_len),
                        "zero(ple.hist9)",
                    )?;
                }
                if let AttentionBranchGpu::Gdn {
                    conv_hist3,
                    state_f32,
                    ..
                } = &l.attn
                {
                    check_cu(
                        (self.ctx.api.cuMemsetD8_v2)(conv_hist3.ptr, 0, conv_hist3.byte_len),
                        "zero(gdn.conv_hist3)",
                    )?;
                    check_cu(
                        (self.ctx.api.cuMemsetD8_v2)(state_f32.ptr, 0, state_f32.byte_len),
                        "zero(gdn.state_f32)",
                    )?;
                }
            }
        }
        if let Some(ref adapter) = self.loop_adapter {
            adapter.reset_states(&self.ctx)?;
        }
        unsafe {
            check_cu(
                (self.ctx.api.cuStreamSynchronize)(core::ptr::null_mut()),
                "sync(reset memset)",
            )?;
        }
        Ok(())
    }

    #[inline]
    pub fn loop_active(&self) -> bool {
        self.loop_adapter
            .as_ref()
            .is_some_and(|a| a.active_passes >= 2)
    }

    pub fn loop_adapter_info(
        &self,
    ) -> Option<(&str, crate::qwen38_loop_adapter::LoopPassesMode, u32)> {
        self.loop_adapter
            .as_ref()
            .map(|a| (a.sha256.as_str(), a.mode, a.active_passes))
    }

    /// Dynamically switch active loop passes (`1` = 0-ULP bypass, `2` = 64-layer looped).
    /// Re-captures CUDA Graphs if the active pass count changes.
    pub fn set_loop_passes(&mut self, passes: u32) -> Result<(), String> {
        let clamped = if passes >= 2 { 2 } else { 1 };
        let changed = match self.loop_adapter.as_mut() {
            Some(a) => {
                if a.active_passes == clamped {
                    false
                } else {
                    a.active_passes = clamped;
                    true
                }
            }
            None => false,
        };
        if changed {
            self.ctx.bind_current()?;
            self.ctx.sync_compute()?;
            self.decode_graph = None;
            self.prefill_graph = None;
            self.verify_graphs = core::array::from_fn(|_| None);
            if self.enable_cuda_graph && self.basin_kv.is_none() {
                let saved_pos = self.host_pos;
                let saved_p1 = self.ple_prev1;
                let saved_p2 = self.ple_prev2;
                self.decode_graph = Some(CapturedGraphExec::capture(&self.ctx, |stream| {
                    self.enqueue_all_48_layers(stream, true, false)
                })?);
                self.prefill_graph = Some(CapturedGraphExec::capture(&self.ctx, |stream| {
                    self.enqueue_all_48_layers(stream, false, false)
                })?);
                self.host_pos = saved_pos;
                self.ple_prev1 = saved_p1;
                self.ple_prev2 = saved_p2;
            }
        }
        Ok(())
    }

    /// Resolve `--loop-passes 1|2|auto` for the current request's thinking mode.
    pub fn set_loop_passes_for_thinking(&mut self, thinking_enabled: bool) -> Result<(), String> {
        let Some(mode) = self.loop_adapter.as_ref().map(|a| a.mode) else {
            return Ok(());
        };
        let target = mode.resolve(thinking_enabled);
        self.set_loop_passes(target)
    }

    fn ensure_loop_scratch(&mut self, rows: usize) -> Result<(), String> {
        let needs_grow = self
            .loop_adapter
            .as_ref()
            .is_some_and(|a| a.active_passes >= 2 && rows > a.scratch_rows);
        if !needs_grow {
            return Ok(());
        }
        self.ctx.bind_current()?;
        self.ctx.sync_compute()?;
        self.decode_graph = None;
        self.prefill_graph = None;
        self.verify_graphs = core::array::from_fn(|_| None);
        if let Some(ref mut adapter) = self.loop_adapter {
            adapter.ensure_scratch(&self.ctx, rows)?;
        }
        Ok(())
    }

    fn launch_loop_workspace_entry(
        &self,
        stream: CUstream,
        b_count: usize,
        hc_out: CUdeviceptr,
    ) -> Result<(), String> {
        let f = self
            .fns
            .loop_fns
            .ok_or("qwen38 loop adapter kernels not loaded in module")?;
        let adapter = self
            .loop_adapter
            .as_ref()
            .ok_or("loop adapter not loaded")?;
        let b_u32 = b_count as u32;
        let mut anchor = adapter.d_anchor.ptr;
        let mut m_prev = adapter.d_m_prev.ptr;
        let mut norm_s = adapter.entry.norm_s.ptr;
        let mut norm_a = adapter.entry.norm_a.ptr;
        let mut cat = adapter.d_cat.ptr;
        let mut s_hat = adapter.d_s_hat.ptr;
        let mut p_norm = kargs![anchor, m_prev, norm_s, norm_a, cat, s_hat];
        self.launch_kern(
            stream,
            f.grouped_rmsnorm_entry,
            (4, b_u32),
            256,
            &mut p_norm,
            "q38_loop_grouped_rmsnorm_entry_f32",
        )?;

        let mut entry_a = adapter.entry.entry_a.ptr;
        let mut mid = adapter.d_mid128.ptr;
        let mut in_dim: i32 = (Q38_HC_D * 2) as i32;
        let mut in_stride: i32 = (Q38_HC_D * 2) as i32;
        let mut rank: i32 = crate::qwen38_loop_adapter::Q38_LOOP_ENTRY_RANK as i32;
        let mut p_a = kargs![cat, entry_a, mid, in_dim, in_stride, rank];
        self.launch_kern(
            stream,
            f.lowrank_a,
            (rank as u32, b_u32),
            256,
            &mut p_a,
            "q38_loop_entry_a_f32",
        )?;

        let mut entry_b = adapter.entry.entry_b.ptr;
        let mut gs_eff = adapter.entry.gs_eff.ptr;
        let mut gm_eff = adapter.entry.gm_eff.ptr;
        let mut x_out = hc_out;
        let mut p_fin = kargs![anchor, s_hat, mid, entry_b, gs_eff, gm_eff, x_out];
        self.launch_kern(
            stream,
            f.entry_finalize,
            (40, b_u32),
            256,
            &mut p_fin,
            "q38_loop_entry_finalize_f32",
        )
    }

    fn launch_loop_mixer(
        &self,
        stream: CUstream,
        core_idx: usize,
        b_count: usize,
        hc_io: CUdeviceptr,
    ) -> Result<(), String> {
        let f = self
            .fns
            .loop_fns
            .ok_or("qwen38 loop adapter kernels not loaded in module")?;
        let adapter = self
            .loop_adapter
            .as_ref()
            .ok_or("loop adapter not loaded")?;
        let mx = &adapter.mixers[core_idx];
        let b_u32 = b_count as u32;

        let mut m_prev = adapter.d_m_prev.ptr;
        let mut norm_w = mx.norm_w.ptr;
        let mut u_out = adapter.d_u.ptr;
        let mut p_norm = kargs![m_prev, norm_w, u_out];
        self.launch_kern(
            stream,
            f.grouped_rmsnorm,
            (4, b_u32),
            256,
            &mut p_norm,
            "q38_loop_grouped_rmsnorm_f32",
        )?;

        let mut mix_a = mx.mix_a.ptr;
        let mut mid = adapter.d_mid128.ptr;
        let mut in_dim: i32 = Q38_HC_D as i32;
        let mut in_stride: i32 = Q38_HC_D as i32;
        let mut rank: i32 = crate::qwen38_loop_adapter::Q38_LOOP_ENTRY_RANK as i32;
        let mut p_a = kargs![u_out, mix_a, mid, in_dim, in_stride, rank];
        self.launch_kern(
            stream,
            f.lowrank_a,
            (rank as u32, b_u32),
            256,
            &mut p_a,
            "q38_loop_mix_a_f32",
        )?;

        let mut x_io = hc_io;
        let mut mix_b = mx.mix_b.ptr;
        let mut dk_eff = mx.dk_eff.ptr;
        let mut g_eff = mx.g_eff.ptr;
        let mut p_fin = kargs![x_io, mid, mix_b, dk_eff, g_eff];
        self.launch_kern(
            stream,
            f.mixer_finalize,
            (40, b_u32),
            256,
            &mut p_fin,
            "q38_loop_mixer_finalize_f32",
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_loop_lora_add(
        &self,
        stream: CUstream,
        lora: &crate::qwen38_loop_adapter::LoopLoraGpu,
        mut x: CUdeviceptr,
        mut in_stride: i32,
        mut y_io: CUdeviceptr,
        mut out_stride: i32,
        mut out_offset: i32,
        b_count: usize,
        mut row_scale: CUdeviceptr,
        mut row_scale_stride: i32,
        mut row_scale_off: i32,
    ) -> Result<(), String> {
        let f = self
            .fns
            .loop_fns
            .ok_or("qwen38 loop adapter kernels not loaded in module")?;
        let adapter = self
            .loop_adapter
            .as_ref()
            .ok_or("loop adapter not loaded")?;
        let b_u32 = b_count as u32;
        let mut mat_a = lora.lora_a.ptr;
        let mut mid = adapter.d_mid128.ptr;
        let mut in_dim: i32 = lora.in_dim as i32;
        let mut rank: i32 = crate::qwen38_loop_adapter::Q38_LOOP_LORA_RANK as i32;
        let mut p_a = kargs![x, mat_a, mid, in_dim, in_stride, rank];
        self.launch_kern(
            stream,
            f.lowrank_a,
            (rank as u32, b_u32),
            256,
            &mut p_a,
            "q38_loop_lora_a_f32",
        )?;

        let mut scale_r = lora.scale_r.ptr;
        let mut mat_b = lora.lora_b.ptr;
        let mut out_dim: i32 = lora.out_dim as i32;
        let mut p_b = kargs![
            mid,
            scale_r,
            mat_b,
            y_io,
            out_dim,
            out_stride,
            out_offset,
            row_scale,
            row_scale_stride,
            row_scale_off
        ];
        self.launch_kern(
            stream,
            f.lora_b_add,
            ((lora.out_dim as u32).div_ceil(256), b_u32),
            256,
            &mut p_b,
            "q38_loop_lora_b_add_f32",
        )
    }

    fn launch_loop_gdn_in_loras(
        &self,
        stream: CUstream,
        loras: &crate::qwen38_loop_adapter::LoopLayerLorasGpu,
        x_mixed: CUdeviceptr,
        gdn_in: CUdeviceptr,
        b_count: usize,
    ) -> Result<(), String> {
        if let Some(l) = &loras.gdn_in_qkv {
            self.launch_loop_lora_add(
                stream,
                l,
                x_mixed,
                Q38_D as i32,
                gdn_in,
                16_480,
                0,
                b_count,
                0,
                0,
                0,
            )?;
        }
        if let Some(l) = &loras.gdn_in_z {
            self.launch_loop_lora_add(
                stream,
                l,
                x_mixed,
                Q38_D as i32,
                gdn_in,
                16_480,
                10_240,
                b_count,
                0,
                0,
                0,
            )?;
        }
        if let Some(l) = &loras.gdn_in_b {
            self.launch_loop_lora_add(
                stream,
                l,
                x_mixed,
                Q38_D as i32,
                gdn_in,
                16_480,
                16_384,
                b_count,
                0,
                0,
                0,
            )?;
        }
        if let Some(l) = &loras.gdn_in_a {
            self.launch_loop_lora_add(
                stream,
                l,
                x_mixed,
                Q38_D as i32,
                gdn_in,
                16_480,
                16_432,
                b_count,
                0,
                0,
                0,
            )?;
        }
        Ok(())
    }

    fn launch_loop_qsa_in_loras(
        &self,
        stream: CUstream,
        loras: &crate::qwen38_loop_adapter::LoopLayerLorasGpu,
        x_mixed: CUdeviceptr,
        qsa_proj: CUdeviceptr,
        b_count: usize,
    ) -> Result<(), String> {
        if let Some(l) = &loras.qsa_q {
            self.launch_loop_lora_add(
                stream,
                l,
                x_mixed,
                Q38_D as i32,
                qsa_proj,
                13_952,
                0,
                b_count,
                0,
                0,
                0,
            )?;
        }
        if let Some(l) = &loras.qsa_k {
            self.launch_loop_lora_add(
                stream,
                l,
                x_mixed,
                Q38_D as i32,
                qsa_proj,
                13_952,
                12_288,
                b_count,
                0,
                0,
                0,
            )?;
        }
        if let Some(l) = &loras.qsa_v {
            self.launch_loop_lora_add(
                stream,
                l,
                x_mixed,
                Q38_D as i32,
                qsa_proj,
                13_952,
                12_800,
                b_count,
                0,
                0,
                0,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_loop_sh_swiglu(
        &self,
        stream: CUstream,
        mut sh_gu: CUdeviceptr,
        mut sh_act: CUdeviceptr,
        mut swts: CUdeviceptr,
        mut act_stride: i32,
        mut act_off: i32,
        b_count: usize,
    ) -> Result<(), String> {
        let f = self
            .fns
            .loop_fns
            .ok_or("qwen38 loop adapter kernels not loaded in module")?;
        let mut p = kargs![sh_gu, sh_act, swts, act_stride, act_off];
        self.launch_kern(
            stream,
            f.sh_swiglu,
            (3, b_count as u32),
            256,
            &mut p,
            "q38_loop_sh_swiglu_f32",
        )
    }

    /// Benchmark-only helper (`LEANSONIC_BENCH_DECODE_AT=<pos>`): moves decode position to `pos`
    /// after ensuring QSA KV buffers cover `pos + 256`.
    pub fn bench_jump_position(&mut self, pos: usize) -> Result<(), String> {
        let target_cap = (pos + 256).min(self.max_ctx);
        self.ensure_kv_capacity(target_cap)?;
        self.host_pos = pos;
        let pos_i32 = pos as i32;
        self.d_pos
            .copy_from_host_bytes_fenced(&pos_i32.to_le_bytes())
    }

    // ------------------------------------------------------------------------
    // MTP Speculative Drafter Integration Hooks (`Track 3`, `#248`)
    // ------------------------------------------------------------------------

    /// Shared CUDA context handle (`compute_stream`, `h2d_stream`, driver API).
    #[inline]
    pub fn cuda_ctx(&self) -> &Arc<CudaContextHandle> {
        &self.ctx
    }

    /// Loaded `qwen38_sm120a` CUDA module handle so `qwen38_mtp` can resolve shared kernels.
    #[inline]
    pub fn cuda_module(&self) -> CUmodule {
        self.fns._module
    }

    #[inline]
    pub fn pdl_enabled(&self) -> bool {
        self.pdl
    }

    /// Device pointer to `[4, 2560]` FP32 Hyper-Connection state right after Layer 47
    /// (before `final_hc`), ready for `language_model.mtp` fusion!
    #[inline]
    pub fn hc_state_ptr(&self) -> CUdeviceptr {
        self.d_hc.ptr
    }

    /// Device pointer to row `row_idx` (`0 <= row_idx < Q38_MAX_BATCH`) of the batched
    /// `[B, 4, 2560]` HC state produced by `forward_verify_tokens`.
    #[inline]
    pub fn hc_batch_row_ptr(&self, row_idx: usize) -> Option<CUdeviceptr> {
        self.batch_bufs
            .as_ref()
            .map(|b| b.d_b_hc.ptr + ((row_idx * Q38_HC_D * 4) as u64))
    }

    /// Copies row `row_idx` of `d_b_hc` into `self.d_hc` so subsequent `hc_state_ptr()` / decode
    /// steps observe the exact accepted speculative token's `[4, 2560]` HC hidden state.
    pub fn copy_batch_hc_row_to_main(&mut self, row_idx: usize) -> Result<(), String> {
        let Some(src) = self.hc_batch_row_ptr(row_idx) else {
            return Err("batch_bufs not initialized".into());
        };
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                    self.d_hc.ptr,
                    src,
                    Q38_HC_D * 4,
                    self.ctx.compute_stream,
                ),
                "DtoD(copy_batch_hc_row_to_main)",
            )
        }
    }

    /// Embedding planes. A zero bias denotes signed Q8 codes and group-32 BF16 scales.
    #[inline]
    pub fn embed_ptrs(&self) -> (CUdeviceptr, CUdeviceptr, CUdeviceptr) {
        (
            self.embed.w.dev_ptr,
            self.embed.sc.dev_ptr,
            self.embed.bias_ptr(),
        )
    }

    /// Head planes and shape. A zero bias denotes signed Q8 codes and group-32 BF16 scales.
    #[inline]
    pub fn lm_head_ptrs(&self) -> (CUdeviceptr, CUdeviceptr, CUdeviceptr, i32, i32) {
        let (w, sc, bi) = self.lm_head.planes();
        (w, sc, bi, Q38_VOCAB as i32, Q38_D as i32)
    }

    #[inline]
    pub fn current_pos(&self) -> usize {
        self.host_pos
    }

    #[inline]
    pub fn ple_tail_state(&self) -> (i64, i64) {
        (self.ple_prev2, self.ple_prev1)
    }

    fn pin_full_expert_layer(&mut self, index: usize) -> Result<(), String> {
        let tier = &mut self.layers[index].switch_mlp;
        let SwitchMlpTier::Vram { buf, z24 } = tier else {
            return Err(format!("expert layer {index} is not fully resident"));
        };
        let pinned = PinnedHostBuf::alloc_uninit(&self.ctx, buf.byte_len)?;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoH_v2)(pinned.host_ptr.cast(), buf.ptr, buf.byte_len),
                "DtoH(demote full expert layer)",
            )?;
        }
        if z24.is_some() {
            self.hot_resident_experts -= Q38_EXP;
        }
        *tier = SwitchMlpTier::HostPinned {
            buf: pinned,
            z24: *z24,
        };
        self.resident_expert_layers -= 1;
        self.pinned_expert_layers += 1;
        Ok(())
    }

    /// Frees ~`1,425 MiB` of GDDR7 VRAM by demoting one trailing `Vram` expert slab to `HostPinned`,
    /// making room for `language_model.mtp`'s 1-layer MoE slab on `RTX PRO 5000 72GB`.
    pub fn demote_one_expert_layer_for_drafter(&mut self) -> Result<bool, String> {
        self.ctx.bind_current()?;
        self.ctx.sync_compute()?;
        self.ctx.sync_h2d()?;
        let Some(demote_idx) = self
            .layers
            .iter()
            .rposition(|ly| matches!(ly.switch_mlp, SwitchMlpTier::Vram { .. }))
        else {
            return Ok(false);
        };
        let saved_pos = self.host_pos;
        let saved_p1 = self.ple_prev1;
        let saved_p2 = self.ple_prev2;
        self.decode_graph = None;
        self.prefill_graph = None;

        self.pin_full_expert_layer(demote_idx)?;
        if self.enable_cuda_graph
            && self.compact_expert_layers == 0
            && !self.hybrid_decode_b1_enabled()
        {
            self.decode_graph = Some(CapturedGraphExec::capture(&self.ctx, |stream| {
                self.enqueue_all_48_layers(stream, true, false)
            })?);
            self.prefill_graph = Some(CapturedGraphExec::capture(&self.ctx, |stream| {
                self.enqueue_all_48_layers(stream, false, false)
            })?);
            self.host_pos = saved_pos;
            self.ple_prev1 = saved_p1;
            self.ple_prev2 = saved_p2;
        }
        Ok(true)
    }

    pub fn alloc_recurrent_snapshot(&self) -> Result<Qwen38RecurrentSnapshot, String> {
        let ple_hist9 = DeviceBuf::alloc_zeroed(&self.ctx, 9 * Q38_HC_D * 4)?;
        let mut gdn_conv_hists = Vec::with_capacity(36);
        let mut gdn_states = Vec::with_capacity(36);
        for l in &self.layers {
            if let AttentionBranchGpu::Gdn {
                conv_hist3,
                state_f32,
                ..
            } = &l.attn
            {
                gdn_conv_hists.push(DeviceBuf::alloc_zeroed(&self.ctx, conv_hist3.byte_len)?);
                gdn_states.push(DeviceBuf::alloc_zeroed(&self.ctx, state_f32.byte_len)?);
            }
        }
        Ok(Qwen38RecurrentSnapshot {
            ple_hist9,
            gdn_conv_hists,
            gdn_states,
            saved_pos: 0,
            saved_prev2: Q38_PLE_EOS_ID,
            saved_prev1: Q38_PLE_EOS_ID,
        })
    }

    pub fn snapshot_recurrent_state(
        &self,
        snap: &mut Qwen38RecurrentSnapshot,
    ) -> Result<(), String> {
        snap.saved_pos = self.host_pos;
        snap.saved_prev2 = self.ple_prev2;
        snap.saved_prev1 = self.ple_prev1;
        let stream = self.ctx.compute_stream;
        let mut gdn_idx = 0usize;
        unsafe {
            for l in &self.layers {
                if let Some(ple) = &l.ple {
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                            snap.ple_hist9.ptr,
                            ple.hist9.ptr,
                            ple.hist9.byte_len,
                            stream,
                        ),
                        "DtoD(snapshot ple.hist9)",
                    )?;
                }
                if let AttentionBranchGpu::Gdn {
                    conv_hist3,
                    state_f32,
                    ..
                } = &l.attn
                {
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                            snap.gdn_conv_hists[gdn_idx].ptr,
                            conv_hist3.ptr,
                            conv_hist3.byte_len,
                            stream,
                        ),
                        "DtoD(snapshot gdn.conv_hist3)",
                    )?;
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                            snap.gdn_states[gdn_idx].ptr,
                            state_f32.ptr,
                            state_f32.byte_len,
                            stream,
                        ),
                        "DtoD(snapshot gdn.state_f32)",
                    )?;
                    gdn_idx += 1;
                }
            }
        }
        Ok(())
    }

    pub fn restore_recurrent_state(
        &mut self,
        snap: &Qwen38RecurrentSnapshot,
    ) -> Result<(), String> {
        self.host_pos = snap.saved_pos;
        self.ple_prev2 = snap.saved_prev2;
        self.ple_prev1 = snap.saved_prev1;
        let pos_i32 = snap.saved_pos as i32;
        let stream = self.ctx.compute_stream;
        let mut gdn_idx = 0usize;
        unsafe {
            for l in &self.layers {
                if let Some(ple) = &l.ple {
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                            ple.hist9.ptr,
                            snap.ple_hist9.ptr,
                            ple.hist9.byte_len,
                            stream,
                        ),
                        "DtoD(restore ple.hist9)",
                    )?;
                }
                if let AttentionBranchGpu::Gdn {
                    conv_hist3,
                    state_f32,
                    ..
                } = &l.attn
                {
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                            conv_hist3.ptr,
                            snap.gdn_conv_hists[gdn_idx].ptr,
                            conv_hist3.byte_len,
                            stream,
                        ),
                        "DtoD(restore gdn.conv_hist3)",
                    )?;
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                            state_f32.ptr,
                            snap.gdn_states[gdn_idx].ptr,
                            state_f32.byte_len,
                            stream,
                        ),
                        "DtoD(restore gdn.state_f32)",
                    )?;
                    gdn_idx += 1;
                }
            }
        }
        self.d_pos
            .copy_from_host_bytes_fenced(&pos_i32.to_le_bytes())
    }

    fn ensure_batch_buffers(&mut self) -> Result<(), String> {
        if self.batch_bufs.is_none() {
            let mask_stride = (self.kv_cap / 4) + 16;
            self.batch_bufs = Some(Qwen38BatchBuffers::alloc(
                &self.ctx,
                mask_stride,
                Q38_MAX_BATCH,
            )?);
        }
        Ok(())
    }

    fn ensure_verify_row_ckpt(&mut self, needed_rows: usize) -> Result<(), String> {
        if needed_rows == 0 {
            return Ok(());
        }
        let target_rows = if self.replay_ssm {
            needed_rows.max(Q38_MAX_VERIFY_BATCH)
        } else {
            needed_rows.max(Q38_MAX_VERIFY_BATCH - 1)
        };
        let cur_cap = self.verify_ckpt.as_ref().map(|c| c.cap_rows).unwrap_or(0);
        let snap_matches = self
            .verify_ckpt
            .as_ref()
            .is_some_and(|c| c.gdn_state_snap.is_empty() == self.replay_ssm);
        if cur_cap >= target_rows && snap_matches {
            return Ok(());
        }
        self.ctx.sync_compute()?;
        self.verify_ckpt = None;
        self.verify_graphs = core::array::from_fn(|_| None);
        let ple_hist9_rows = VerifyCkptSlab::alloc(&self.ctx, target_rows * 9 * Q38_HC_D * 4)?;
        let mut gdn_conv_rows = Vec::with_capacity(48);
        let mut gdn_state_snap = Vec::with_capacity(if self.replay_ssm { 0 } else { 48 });
        let mut gdn_replay_rows = Vec::with_capacity(48);
        let replay_row_bytes = GDN_VERIFY_REPLAY_FLOATS * 4;
        for l in &self.layers {
            if let AttentionBranchGpu::Gdn {
                conv_hist3,
                state_f32,
                ..
            } = &l.attn
            {
                gdn_conv_rows.push(VerifyCkptSlab::alloc(
                    &self.ctx,
                    target_rows * conv_hist3.byte_len,
                )?);
                if !self.replay_ssm {
                    gdn_state_snap.push(VerifyCkptSlab::alloc(&self.ctx, state_f32.byte_len)?);
                }
                gdn_replay_rows.push(VerifyCkptSlab::alloc(
                    &self.ctx,
                    target_rows * replay_row_bytes,
                )?);
            }
        }
        if let Some(ref adapter) = self.loop_adapter {
            for g in adapter.pass1_gdn.iter().flatten() {
                gdn_conv_rows.push(VerifyCkptSlab::alloc(
                    &self.ctx,
                    target_rows * g.conv_hist3.byte_len,
                )?);
                if !self.replay_ssm {
                    gdn_state_snap.push(VerifyCkptSlab::alloc(&self.ctx, g.state_f32.byte_len)?);
                }
                gdn_replay_rows.push(VerifyCkptSlab::alloc(
                    &self.ctx,
                    target_rows * replay_row_bytes,
                )?);
            }
        }
        self.verify_ckpt = Some(Qwen38VerifyRowCkpt {
            cap_rows: target_rows,
            ple_hist9_rows,
            gdn_conv_rows,
            gdn_state_snap,
            gdn_replay_rows,
            last_pos0: 0,
            last_b_count: 0,
            ple_tails_after_row: [(Q38_PLE_EOS_ID, Q38_PLE_EOS_ID); Q38_MAX_VERIFY_BATCH],
        });
        Ok(())
    }

    /// Commits or rolls back the engine after `forward_verify_tokens(&cand)` (`B = cand.len()`, `0 <= accepted_row < B`):
    /// - Sets `self.d_hc` to `d_b_hc[accepted_row]` (`[4, 2560]` HC state right after `cand[accepted_row]`).
    /// - If `accepted_row + 1 == B` (all draft tokens accepted), recurrent states & `host_pos` are already at `pos0 + B` (`< 5 µs`!).
    /// - If `accepted_row + 1 < B`, restores `ple.hist9`, `36` GDN `conv_hist3`, restores `state_f32` at `pos0` from the
    ///   single `113 MiB` snapshot, and replays `accepted_row + 1` compact `(k_conv, v_conv, b_raw, a_raw)` steps (`0 ULP`!).
    pub fn commit_or_rollback_verify_row(&mut self, accepted_row: usize) -> Result<(), String> {
        self.ctx.bind_current()?;
        self.copy_batch_hc_row_to_main(accepted_row)?;
        let Some(ckpt) = self.verify_ckpt.as_ref() else {
            return Ok(());
        };
        if ckpt.last_b_count == 0 {
            return Err("commit_or_rollback_verify_row called before forward_verify_tokens".into());
        }
        if accepted_row >= ckpt.last_b_count {
            return Err(format!(
                "accepted_row {accepted_row} out of range for verify batch {}",
                ckpt.last_b_count
            ));
        }
        let full_accept = accepted_row + 1 == ckpt.last_b_count;
        if full_accept && !self.replay_ssm {
            return Ok(());
        }

        let new_pos = ckpt.last_pos0 + accepted_row + 1;
        let (p2, p1) = ckpt.ple_tails_after_row[accepted_row];
        let stream = self.ctx.compute_stream;
        let ple_row_bytes = 9 * Q38_HC_D * 4;
        let mut replay_steps = (accepted_row + 1) as i32;
        let gk = self
            .fns
            .gdn_wy
            .ok_or("q38_gdn_replay_state_r32 kernel required for compact verify rollback")?;
        let mut gdn_idx = 0usize;
        for l in &self.layers {
            if !full_accept {
                if let Some(ple) = &l.ple {
                    unsafe {
                        ckpt.ple_hist9_rows.copy_row_to_dev_async(
                            &self.ctx,
                            ple.hist9.ptr,
                            accepted_row,
                            ple_row_bytes,
                            stream,
                            "rollback verify ple.hist9",
                        )?;
                    }
                }
            }
            if let AttentionBranchGpu::Gdn {
                a_log,
                dt_bias,
                conv_hist3,
                state_f32,
                ..
            } = &l.attn
            {
                let c_bytes = conv_hist3.byte_len;
                let s_bytes = state_f32.byte_len;
                unsafe {
                    if !full_accept {
                        ckpt.gdn_conv_rows[gdn_idx].copy_row_to_dev_async(
                            &self.ctx,
                            conv_hist3.ptr,
                            accepted_row,
                            c_bytes,
                            stream,
                            "rollback verify gdn.conv_hist3",
                        )?;
                    }
                    if !self.replay_ssm {
                        ckpt.gdn_state_snap[gdn_idx].copy_row_to_dev_async(
                            &self.ctx,
                            state_f32.ptr,
                            0,
                            s_bytes,
                            stream,
                            "rollback verify gdn.state_snap",
                        )?;
                    }
                }
                let (mut rep_p, mut al_p, mut dt_p, mut st_p) = (
                    ckpt.gdn_replay_rows[gdn_idx].dev_ptr(),
                    a_log.ptr,
                    dt_bias.ptr,
                    state_f32.ptr,
                );
                let mut args = kargs![rep_p, al_p, dt_p, replay_steps, st_p];
                self.launch_kern(
                    stream,
                    gk.replay_state_r32,
                    (48, 1),
                    512,
                    &mut args,
                    "q38_gdn_replay_state_r32",
                )?;
                gdn_idx += 1;
            }
        }
        if self.loop_active() {
            if let Some(ref adapter) = self.loop_adapter {
                for (core_i, opt_g) in adapter.pass1_gdn.iter().enumerate() {
                    let Some(p1g) = opt_g else { continue };
                    let phys = crate::qwen38_loop_adapter::Q38_LOOP_CORE_START + core_i;
                    if let AttentionBranchGpu::Gdn { a_log, dt_bias, .. } = &self.layers[phys].attn
                    {
                        let c_bytes = p1g.conv_hist3.byte_len;
                        let s_bytes = p1g.state_f32.byte_len;
                        unsafe {
                            if !full_accept {
                                ckpt.gdn_conv_rows[gdn_idx].copy_row_to_dev_async(
                                    &self.ctx,
                                    p1g.conv_hist3.ptr,
                                    accepted_row,
                                    c_bytes,
                                    stream,
                                    "rollback verify pass1 gdn.conv_hist3",
                                )?;
                            }
                            if !self.replay_ssm {
                                ckpt.gdn_state_snap[gdn_idx].copy_row_to_dev_async(
                                    &self.ctx,
                                    p1g.state_f32.ptr,
                                    0,
                                    s_bytes,
                                    stream,
                                    "rollback verify pass1 gdn.state_snap",
                                )?;
                            }
                        }
                        let (mut rep_p, mut al_p, mut dt_p, mut st_p) = (
                            ckpt.gdn_replay_rows[gdn_idx].dev_ptr(),
                            a_log.ptr,
                            dt_bias.ptr,
                            p1g.state_f32.ptr,
                        );
                        let mut args = kargs![rep_p, al_p, dt_p, replay_steps, st_p];
                        self.launch_kern(
                            stream,
                            gk.replay_state_r32,
                            (48, 1),
                            512,
                            &mut args,
                            "q38_gdn_replay_state_r32_pass1",
                        )?;
                        gdn_idx += 1;
                    }
                }
            }
        }
        if full_accept {
            return Ok(());
        }
        let rewind_n = self.host_pos.saturating_sub(new_pos);
        self.host_pos = new_pos;
        self.ple_prev2 = p2;
        self.ple_prev1 = p1;
        let pos_i32 = new_pos as i32;
        self.d_pos
            .copy_from_host_bytes_fenced(&pos_i32.to_le_bytes())?;
        if let Some(ref bkv) = self.basin_kv {
            let gpos = {
                let mut b = bkv.borrow_mut();
                b.global_eff_pos = b.global_eff_pos.saturating_sub(rewind_n);
                b.global_eff_pos as i32
            };
            self.d_global_pos
                .copy_from_host_bytes_fenced(&gpos.to_le_bytes())?;
        }
        Ok(())
    }

    #[inline]
    pub fn supports_batched_verify(&self) -> bool {
        self.all_layers_z24 && self.compact_expert_layers == 0
    }

    #[inline]
    pub fn has_verify_graph(&self, b: usize) -> bool {
        if !self.enable_cuda_graph {
            return true;
        }
        if b == 1 {
            self.decode_graph.is_some()
        } else {
            self.verify_graphs.get(b).is_some_and(|slot| slot.is_some())
        }
    }

    #[inline]
    pub fn sharded_safetensors(&self) -> &ShardedSafeTensors {
        &self.sharded_mmap
    }

    #[inline]
    pub fn zero_centered_norms(&self) -> bool {
        self.zero_centered
    }

    /// Prompt chunk width for the speculative prefill of `prompt` tokens (#306): the same
    /// width [`Self::prefill_tokens`] uses (wide Tensor Core chunks of up to `1024` rows, #302),
    /// so `--spec` prompts are processed exactly like `--spec 0` prompts. Reserves the KV cache
    /// for the whole prompt first, as `prefill_tokens` does.
    pub fn mtp_prefill_width(&mut self, prompt: usize) -> Result<usize, String> {
        self.ensure_kv_capacity(self.host_pos + prompt)?;
        self.ctx.bind_current()?;
        self.ensure_batch_buffers()?;
        self.prefill_width(prompt)
    }

    /// Allocates the per-row verify checkpoints for `rows` drafts up front (#306) and reports
    /// whether they all landed in VRAM.
    pub fn reserve_verify_rows(&mut self, rows: usize) -> Result<bool, String> {
        self.ctx.bind_current()?;
        self.ensure_batch_buffers()?;
        self.ensure_verify_row_ckpt(rows.clamp(1, Q38_MAX_VERIFY_BATCH - 1))?;
        Ok(self.verify_rows_in_vram())
    }

    /// Marginal VRAM bytes per verify checkpoint row (PLE history plus every GDN layer's
    /// convolution history and compact replay record, plus amortized single pre-verify snapshot).
    pub fn verify_row_bytes(&self) -> usize {
        let max_rows = (Q38_MAX_VERIFY_BATCH - 1).max(1);
        let gdn: usize = self
            .layers
            .iter()
            .map(|l| match &l.attn {
                AttentionBranchGpu::Gdn {
                    conv_hist3,
                    state_f32,
                    ..
                } => {
                    conv_hist3.byte_len
                        + GDN_VERIFY_REPLAY_FLOATS * 4
                        + state_f32.byte_len.div_ceil(max_rows)
                }
                _ => 0,
            })
            .sum();
        9 * Q38_HC_D * 4 + gdn
    }

    /// Whether the verify checkpoints reserved so far all live in VRAM.
    pub fn verify_rows_in_vram(&self) -> bool {
        self.verify_ckpt.as_ref().is_some_and(|c| {
            let vram = |s: &VerifyCkptSlab| matches!(s, VerifyCkptSlab::Vram(_));
            vram(&c.ple_hist9_rows)
                && c.gdn_conv_rows.iter().all(vram)
                && c.gdn_state_snap.iter().all(vram)
                && c.gdn_replay_rows.iter().all(vram)
        })
    }

    /// Frees the wide prompt workspace (#306): before a speculative prompt when tight VRAM must
    /// go to the verify checkpoints first, and after it because decode only uses the `B <= 8`
    /// verify buffers. The next wide prompt allocates it again.
    pub fn release_prefill_workspace(&mut self) -> Result<(), String> {
        if self.wide_prefill.is_some() {
            self.ctx.sync_compute()?;
            self.wide_prefill = None;
        }
        Ok(())
    }

    /// Rows the reserved verify checkpoints cover (`0` before the first reservation or verify).
    pub fn reserved_verify_rows(&self) -> usize {
        self.verify_ckpt.as_ref().map_or(0, |c| c.cap_rows)
    }

    /// Frees the verify checkpoints so a smaller reservation can take VRAM instead (#306).
    pub fn release_verify_rows(&mut self) -> Result<(), String> {
        if self.verify_ckpt.is_some() {
            self.ctx.sync_compute()?;
            self.verify_ckpt = None;
            self.verify_graphs = core::array::from_fn(|_| None);
        }
        Ok(())
    }

    #[inline]
    pub(super) fn uses_wide_workspace(&self, chunk_len: usize) -> bool {
        let has_spilled = self.mixed_expert_layers > 0 || self.pinned_expert_layers > 0;
        chunk_len >= prefill::wide_min_rows(has_spilled)
            && self
                .wide_prefill
                .as_ref()
                .is_some_and(|w| chunk_len <= w.rows)
    }

    /// Device pointer to row `row_idx` of the post-Layer-47 HC rows left by the last
    /// [`Self::prefill_chunk_for_mtp`] call of `chunk_len` tokens (wide chunks keep their rows in
    /// the wide prompt workspace).
    pub fn mtp_prefill_hc_row_ptr(&self, chunk_len: usize, row_idx: usize) -> Option<CUdeviceptr> {
        if row_idx >= chunk_len {
            return None;
        }
        if self.uses_wide_workspace(chunk_len) {
            self.wide_prefill
                .as_ref()
                .map(|w| w.batch.d_b_hc.ptr + ((row_idx * Q38_HC_D * 4) as u64))
        } else {
            self.hc_batch_row_ptr(row_idx)
        }
    }

    /// Runs one prefill chunk for MTP KV warm-up, leaving all `slice.len()` post-Layer-47 HC
    /// rows where [`Self::mtp_prefill_hc_row_ptr`] finds them (`NoLogits` for earlier chunks,
    /// `LastLogitOnly` for the final chunk). Chunks of up to `Q38_MAX_BATCH` (`64`) tokens use
    /// the batched verify buffers; wider chunks (up to [`Self::mtp_prefill_width`]) use the wide
    /// Tensor Core prompt path (#302, #306).
    pub fn prefill_chunk_for_mtp(
        &mut self,
        slice: &[u32],
        is_last_chunk: bool,
    ) -> Result<Option<u32>, String> {
        let wide_rows = self.wide_prefill.as_ref().map_or(0, |w| w.rows);
        if slice.is_empty() || slice.len() > Q38_MAX_BATCH.max(wide_rows) {
            return Err(format!(
                "prefill_chunk_for_mtp requires 1..={} tokens, got {}",
                Q38_MAX_BATCH.max(wide_rows),
                slice.len()
            ));
        }
        if !self.supports_batched_verify() {
            return Err("prefill_chunk_for_mtp requires Z24 batched verify engine".into());
        }
        self.ensure_kv_capacity(self.host_pos + slice.len())?;
        self.ctx.bind_current()?;
        self.ensure_batch_buffers()?;
        let mode = if is_last_chunk {
            BatchLogitMode::LastLogitOnly
        } else {
            BatchLogitMode::NoLogits
        };
        let out = self.forward_batch_chunk(slice, mode)?;
        if is_last_chunk && self.basin_kv.is_some() {
            self.basin_kv_q38_compact_for_decode()?;
        }
        Ok(if is_last_chunk { Some(out[0]) } else { None })
    }

    /// `0-ULP` multi-row target verification (`1 <= tokens.len() <= Q38_MAX_VERIFY_BATCH`):
    /// Evaluates all `B` tokens in ONE 48-layer weight sweep (recording per-row GDN/PLE checkpoints on the fly)
    /// and returns the `B` greedy argmax IDs! Pair with `commit_or_rollback_verify_row(accepted_row)`.
    pub fn forward_verify_tokens(&mut self, tokens: &[u32]) -> Result<Vec<u32>, String> {
        if tokens.is_empty() || tokens.len() > Q38_MAX_VERIFY_BATCH {
            return Err(format!(
                "forward_verify_tokens requires 1..={Q38_MAX_VERIFY_BATCH} tokens, got {}",
                tokens.len()
            ));
        }
        self.ensure_kv_capacity(self.host_pos + tokens.len())?;
        self.ctx.bind_current()?;
        if !self.supports_batched_verify() {
            if let Some(ckpt) = self.verify_ckpt.as_mut() {
                ckpt.last_b_count = 0;
            }
            let mut out = Vec::with_capacity(tokens.len());
            for &t in tokens {
                out.push(self.forward_token_internal(t, true)?);
            }
            return Ok(out);
        }
        self.ensure_batch_buffers()?;
        if tokens.len() >= 2 {
            // Allocate full `Q38_MAX_VERIFY_BATCH - 1` (`7`) checkpoint rows once so device
            // pointers remain static across `T = 2..8` CUDA Graph captures!
            self.ensure_verify_row_ckpt(Q38_MAX_VERIFY_BATCH - 1)?;
            let b = tokens.len();
            self.ensure_loop_scratch(Q38_MAX_VERIFY_BATCH)?;
            if self.enable_cuda_graph
                && self.compact_expert_layers == 0
                && self.fns.qsa_fast.is_some()
                && self.engram_gpu.is_some()
                && self.verify_graphs[b].is_none()
            {
                self.ctx.sync_compute()?;
                let g = CapturedGraphExec::capture(&self.ctx, |stream| {
                    let bb = self.batch_bufs.as_ref().unwrap();
                    let ckpt_ref = self.verify_ckpt.as_ref();
                    self.enqueue_batch_48_layers(stream, bb, ckpt_ref, b)?;
                    self.enqueue_verify_logits_tail(stream, bb, b)
                })?;
                self.verify_graphs[b] = Some(g);
            }
        }
        self.forward_batch_chunk(tokens, BatchLogitMode::AllVerifyLogits)
    }

    /// Copies the FP32 logits for verify row `row` (`0 <= row < B`) produced by the most recent
    /// `forward_verify_tokens` call into `out` (`out.len() == Q38_VOCAB`).
    pub fn copy_verify_logits_row(&self, row: usize, out: &mut [f32]) -> Result<(), String> {
        if out.len() != Q38_VOCAB {
            return Err(format!(
                "copy_verify_logits_row expects {} floats, got {}",
                Q38_VOCAB,
                out.len()
            ));
        }
        let bb = self.batch_bufs.as_ref().ok_or_else(|| {
            "copy_verify_logits_row called before forward_verify_tokens".to_string()
        })?;
        let byte_off = row
            .checked_mul(Q38_VOCAB * 4)
            .ok_or_else(|| "verify logit row offset overflow".to_string())?;
        let bytes = Q38_VOCAB * 4;
        if byte_off + bytes > bb.d_b_logits.byte_len {
            return Err(format!(
                "copy_verify_logits_row row {row} out of bounds (buf={} B)",
                bb.d_b_logits.byte_len
            ));
        }
        self.ctx.bind_current()?;
        self.ctx.sync_compute()?;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoH_v2)(
                    out.as_mut_ptr().cast(),
                    bb.d_b_logits.ptr + byte_off as u64,
                    bytes,
                ),
                "DtoH(verify_logits_row)",
            )
        }
    }

    #[allow(clippy::manual_is_multiple_of)]
    pub fn prefill_tokens(&mut self, prompt_ids: &[u32]) -> Result<(u32, f64), String> {
        if prompt_ids.is_empty() {
            return Err("prefill_tokens requires at least 1 token".into());
        }
        let needed = self.host_pos + prompt_ids.len();
        self.ensure_kv_capacity(needed)?;
        self.ctx.bind_current()?;

        let force_serial = std::env::var("LEANSONIC_Q38_SERIAL_PREFILL")
            .map(|v| v == "1")
            .unwrap_or(false);

        let use_batched = !force_serial
            && prompt_ids.len() > 1
            && self.all_layers_z24
            && self.compact_expert_layers == 0;
        let width = if use_batched {
            let n = prompt_ids.len();
            let w = self.prefill_width(n)?;
            let tail = n % w;
            if !self.uses_wide_workspace(w) || (tail > 0 && !self.uses_wide_workspace(tail)) {
                self.ensure_batch_buffers()?;
            }
            w
        } else {
            0
        };

        let t0 = Instant::now();
        if use_batched {
            let n = prompt_ids.len();
            let mut cursor = 0usize;
            while cursor < n {
                let end = (cursor + width).min(n);
                let slice = &prompt_ids[cursor..end];
                if end < n {
                    let _ = self.forward_batch_chunk(slice, BatchLogitMode::NoLogits)?;
                } else {
                    let out = self.forward_batch_chunk(slice, BatchLogitMode::LastLogitOnly)?;
                    if self.basin_kv.is_some() {
                        self.basin_kv_q38_compact_for_decode()?;
                    }
                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                    return Ok((out[0], ms));
                }
                cursor = end;
            }
            unreachable!()
        }

        for (idx, &tok) in prompt_ids[..prompt_ids.len() - 1].iter().enumerate() {
            if idx > 0 && idx % PLE_RING_SLOTS == 0 {
                self.ctx.sync_compute()?;
            }
            self.forward_token_internal(tok, false)?;
        }
        if prompt_ids.len() > 1 {
            self.ctx.sync_compute()?;
        }
        let next = self.forward_token_internal(*prompt_ids.last().unwrap(), true)?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok((next, ms))
    }

    pub fn forward_greedy_token(&mut self, tok: u32) -> Result<u32, String> {
        self.ensure_kv_capacity(self.host_pos + 1)?;
        self.ctx.bind_current()?;
        self.forward_token_internal(tok, true)
    }

    pub fn generate_greedy_tokens<F>(
        &mut self,
        first_tok: u32,
        max_new_tokens: usize,
        stop_ids: &[u32],
        mut on_token: F,
    ) -> Result<Vec<u32>, String>
    where
        F: FnMut(u32),
    {
        let mut out = Vec::with_capacity(max_new_tokens);
        if max_new_tokens == 0 {
            return Ok(out);
        }
        let mut cur = first_tok;
        for step in 0..max_new_tokens {
            if stop_ids.contains(&cur) {
                break;
            }
            out.push(cur);
            on_token(cur);
            if step + 1 == max_new_tokens {
                break;
            }
            cur = self.forward_greedy_token(cur)?;
        }
        Ok(out)
    }

    pub fn read_last_logits(&self) -> Result<Vec<f32>, String> {
        if self.logits_dirty.replace(false) {
            self.launch_dense_projection(
                self.ctx.compute_stream,
                &self.lm_head,
                self.d_mixed.ptr,
                self.d_logits.ptr,
                1,
            )?;
        }
        self.ctx.sync_compute()?;
        let mut out = vec![0.0f32; Q38_VOCAB];
        self.d_logits.copy_to_host_f32(&mut out)?;
        Ok(out)
    }

    pub fn cert_head_active(&self) -> bool {
        self.cert_head.is_some()
    }

    pub fn set_cert_head_policy(
        &mut self,
        policy: crate::certified_head::CertHeadPolicy,
    ) -> Result<(), String> {
        if let Some(ref mut ch) = self.cert_head {
            ch.set_policy(policy);
        }
        self.verify_graphs = core::array::from_fn(|_| None);
        self.rebuild_graphs_if_enabled()
    }

    fn init_cert_head(&mut self) -> Result<(), String> {
        let (mode, (w_p, sc_p, bi_p)) = match &self.lm_head {
            DenseProjection::Q4(_) => (
                crate::certified_head::CertHeadMode::Qwen38Q4,
                self.lm_head.planes(),
            ),
            DenseProjection::Q8 { .. } => (
                crate::certified_head::CertHeadMode::Qwen38Q8,
                self.lm_head.planes(),
            ),
        };
        let mut hc_gam = vec![0.0f32; 4 * Q38_D];
        let gamma_hint = if self.final_hc.hc_norm.copy_to_host_f32(&mut hc_gam).is_ok() {
            let mut rms_col = vec![1.0f32; Q38_D];
            for d in 0..Q38_D {
                let mut sq = 0.0f64;
                for s in 0..4 {
                    let v = hc_gam[s * Q38_D + d] as f64;
                    sq += v * v;
                }
                rms_col[d] = (sq * 0.25).sqrt() as f32;
            }
            Some(rms_col)
        } else {
            None
        };
        let spilled = Q38_LAYERS.saturating_sub(self.resident_expert_layers);
        // Reserve `544 MiB` in `auto` mode (`128 MiB` MTP dense/KV + `128 MiB` 45-slot MTP
        // hot-expert cache + `40 MiB` `batch_bufs` + `205 MiB` 36-GDN K=7 verify checkpoints
        // + `43 MiB` CUDA Graph headroom) so `auto` never evicts MTP hot-expert cache slots on
        // tight 72 GB VRAM while activating automatically on >= 80-96 GB GPUs (or when
        // explicitly requested via `LEANSONIC_CERT_HEAD=1`).
        self.cert_head = crate::certified_head::CertifiedHeadGpu::try_new(
            &self.ctx,
            self.fns._module,
            mode,
            w_p,
            sc_p,
            bi_p,
            gamma_hint.as_deref(),
            Q38_VOCAB,
            Q38_D,
            Q38_MAX_VERIFY_BATCH,
            0.0,
            spilled,
            544 << 20,
        )?;
        Ok(())
    }

    fn launch_kern(
        &self,
        stream: CUstream,
        func: CUfunction,
        grid: (u32, u32),
        block: u32,
        params: &mut [*mut c_void],
        op_name: &str,
    ) -> Result<(), String> {
        self.launch_kern_smem(stream, func, grid, block, 0, params, op_name)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_kern_smem(
        &self,
        stream: CUstream,
        func: CUfunction,
        grid: (u32, u32),
        block: u32,
        smem_bytes: u32,
        params: &mut [*mut c_void],
        op_name: &str,
    ) -> Result<(), String> {
        if self.pdl {
            if let Some(launch_ex) = self.ctx.api.cuLaunchKernelEx {
                let mut attr = CUlaunchAttribute::programmatic_stream_serialization();
                let cfg = CUlaunchConfig {
                    gridDimX: grid.0,
                    gridDimY: grid.1,
                    gridDimZ: 1,
                    blockDimX: block,
                    blockDimY: 1,
                    blockDimZ: 1,
                    sharedMemBytes: smem_bytes,
                    _pad0: 0,
                    hStream: stream,
                    attrs: &mut attr,
                    numAttrs: 1,
                    _pad1: 0,
                };
                return unsafe {
                    check_cu(
                        launch_ex(&cfg, func, params.as_mut_ptr(), core::ptr::null_mut()),
                        op_name,
                    )
                };
            }
        }
        unsafe {
            check_cu(
                (self.ctx.api.cuLaunchKernel)(
                    func,
                    grid.0,
                    grid.1,
                    1,
                    block,
                    1,
                    1,
                    smem_bytes,
                    stream,
                    params.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                op_name,
            )
        }
    }

    #[inline]
    fn advance_ple_trigram(&mut self, tok: u32) -> (i64, i64, i64) {
        let s0 = tok as i64;
        let s1 = self.ple_prev1;
        let s2 = self.ple_prev2;
        if s0 == Q38_PLE_EOS_ID {
            self.ple_prev2 = Q38_PLE_EOS_ID;
            self.ple_prev1 = Q38_PLE_EOS_ID;
        } else {
            self.ple_prev2 = self.ple_prev1;
            self.ple_prev1 = s0;
        }
        (s0, s1, s2)
    }

    fn stage_compact16_ple_into_ring_slot(
        &mut self,
        tok: u32,
        ring_slot: usize,
    ) -> Result<*const u8, String> {
        let (s0, s1, s2) = self.advance_ple_trigram(tok);
        let ple = self.layers[1]
            .ple
            .as_ref()
            .expect("layer 1 must carry PLE metadata");
        let m = ple.multipliers;
        let slot_ptr = unsafe {
            self.ple_stage_ring
                .host_ptr
                .add(ring_slot * COMPACT16_PLE_BYTES)
        };

        for h in 0..16usize {
            let mixed = if h < 8 {
                s0.wrapping_mul(m[0]) ^ s1.wrapping_mul(m[1])
            } else {
                s0.wrapping_mul(m[0]) ^ s1.wrapping_mul(m[1]) ^ s2.wrapping_mul(m[2])
            };
            let gid = mixed.rem_euclid(ple.head_sizes[h]) + ple.head_offsets[h];
            let shard_idx = (gid / Q38_PLE_SHARD_ROWS) as usize;
            let row_idx = (gid % Q38_PLE_SHARD_ROWS) as usize;
            let (w_row, scales, biases) = ple.shards[shard_idx].row(&self.sharded_mmap, row_idx)?;
            unsafe {
                let head_dst = slot_ptr.add(h * 112);
                core::ptr::copy_nonoverlapping(w_row.as_ptr(), head_dst, 80);
                for g in 0..5usize {
                    core::ptr::copy_nonoverlapping(
                        scales[g].to_le_bytes().as_ptr(),
                        head_dst.add(80 + 2 * g),
                        2,
                    );
                    core::ptr::copy_nonoverlapping(
                        biases[g].to_le_bytes().as_ptr(),
                        head_dst.add(90 + 2 * g),
                        2,
                    );
                }
            }
        }
        Ok(slot_ptr.cast_const())
    }

    fn decode_ple_into_ring_slot(
        &mut self,
        tok: u32,
        ring_slot: usize,
    ) -> Result<*const u8, String> {
        assert!(ring_slot < PLE_RING_SLOTS);
        let slot_ptr = unsafe { self.ple_stage_ring.host_ptr.add(ring_slot * Q38_D * 4) };
        self.decode_ple_at(tok, slot_ptr)
    }

    fn decode_ple_at(&mut self, tok: u32, slot_ptr: *mut u8) -> Result<*const u8, String> {
        let (s0, s1, s2) = self.advance_ple_trigram(tok);

        let ple = self.layers[1]
            .ple
            .as_ref()
            .expect("layer 1 must carry PLE metadata");
        let m = ple.multipliers;
        let dst_f32 = unsafe { core::slice::from_raw_parts_mut(slot_ptr.cast::<f32>(), Q38_D) };

        for h in 0..16usize {
            let mixed = if h < 8 {
                s0.wrapping_mul(m[0]) ^ s1.wrapping_mul(m[1])
            } else {
                s0.wrapping_mul(m[0]) ^ s1.wrapping_mul(m[1]) ^ s2.wrapping_mul(m[2])
            };
            let gid = mixed.rem_euclid(ple.head_sizes[h]) + ple.head_offsets[h];
            let shard_idx = (gid / Q38_PLE_SHARD_ROWS) as usize;
            let row_idx = (gid % Q38_PLE_SHARD_ROWS) as usize;
            let sp = &ple.shards[shard_idx];
            let (w_row, scales, biases) = sp.row(&self.sharded_mmap, row_idx)?;
            let out_h = &mut dst_f32[h * 160..(h + 1) * 160];

            for g in 0..5usize {
                let sc = bf16_to_f32(scales[g]);
                let bi = bf16_to_f32(biases[g]);
                for wi in 0..4usize {
                    let off = (g * 4 + wi) * 4;
                    let word = u32::from_le_bytes(w_row[off..off + 4].try_into().unwrap());
                    let base = g * 32 + wi * 8;
                    for j in 0..8usize {
                        let nib = ((word >> (4 * j)) & 0xFu32) as f32;
                        out_h[base + j] = nib.mul_add(sc, bi);
                    }
                }
            }
        }
        Ok(slot_ptr.cast_const())
    }

    fn launch_dense_projection(
        &self,
        stream: CUstream,
        matrix: &DenseProjection,
        mut input: CUdeviceptr,
        mut output: CUdeviceptr,
        batch: usize,
    ) -> Result<(), String> {
        if self.uses_wide_workspace(batch)
            && self.launch_prefill_dense(stream, matrix, input, output, batch)?
        {
            return Ok(());
        }
        match matrix {
            DenseProjection::Q4(linear) => {
                self.launch_q4_gemm_b8(stream, linear, input, output, batch, 0)
            }
            DenseProjection::Q8 {
                weights,
                scales,
                rows,
                cols,
                kernel,
                batch_kernel,
            } => {
                let (mut wp, mut sp, mut nr, mut nc) = (weights.ptr, scales.ptr, *rows, *cols);
                // Older Q8 cubins use the single-token kernel across the grid.
                if let (2.., Some(batch_kernel)) = (batch, batch_kernel) {
                    let mut count = batch as i32;
                    let mut args = kargs![wp, sp, input, output, nr, nc, count];
                    return self.launch_kern(
                        stream,
                        *batch_kernel,
                        ((nr as u32).div_ceil(8), (batch as u32).div_ceil(4)),
                        256,
                        &mut args,
                        "q38_dense_q8_gemm_b4",
                    );
                }
                let mut args = kargs![wp, sp, input, output, nr, nc];
                self.launch_kern(
                    stream,
                    *kernel,
                    ((nr as u32).div_ceil(8), batch as u32),
                    256,
                    &mut args,
                    "q38_dense_q8_gemv",
                )
            }
        }
    }

    fn launch_q4_gemv(
        &self,
        stream: CUstream,
        lin: &Q4LinearGpu,
        x_ptr: CUdeviceptr,
        y_ptr: CUdeviceptr,
        post_mode: i32,
    ) -> Result<(), String> {
        let (mut w_p, mut sc_p, mut bi_p, mut x_p, mut y_p) =
            (lin.w.ptr, lin.sc.ptr, lin.bi.ptr, x_ptr, y_ptr);
        let (mut rows, mut cols, mut mode) = (lin.rows, lin.cols, post_mode);
        let grid_x = (rows as u32).div_ceil(8);

        if cols == (Q38_HC_D as i32) {
            let mut p = kargs![w_p, sc_p, bi_p, x_p, y_p, rows, mode];
            self.launch_kern(
                stream,
                self.fns.q4_gemv_10k,
                (grid_x, 1),
                256,
                &mut p,
                "q38_q4_gemv_10k",
            )
        } else if cols == (Q38_D as i32) {
            let mut p = kargs![w_p, sc_p, bi_p, x_p, y_p, rows, mode];
            if let Some(gk) = &self.fns.gdn_wy {
                self.launch_kern(
                    stream,
                    gk.q4_gemv_2560_r2,
                    ((rows as u32).div_ceil(16), 1),
                    256,
                    &mut p,
                    "q38_q4_gemv_2560_r2",
                )
            } else {
                self.launch_kern(
                    stream,
                    self.fns.q4_gemv_2560,
                    (grid_x, 1),
                    256,
                    &mut p,
                    "q38_q4_gemv_2560",
                )
            }
        } else {
            let mut p = kargs![w_p, sc_p, bi_p, x_p, y_p, rows, cols, mode];
            self.launch_kern(
                stream,
                self.fns.q4_gemv,
                (grid_x, 1),
                256,
                &mut p,
                "q38_q4_gemv",
            )
        }
    }

    fn launch_hc_pre(
        &self,
        stream: CUstream,
        hc: &HyperConnGpu,
        inject: bool,
    ) -> Result<(), String> {
        let (mut hc_in, mut gam, mut normed) =
            (self.d_hc.ptr, hc.hc_norm.ptr, self.d_hc_normed.ptr);
        if let Some(fused) = self.fns.hc_inject_and_norm4.filter(|_| inject) {
            let (mut branch, mut weights) = (self.d_branch_out.ptr, self.d_hc_inj4.ptr);
            self.launch_kern(
                stream,
                fused,
                (4, 1),
                256,
                &mut kargs![hc_in, branch, weights, gam, normed],
                "q38_hc_inject_and_norm4",
            )?;
        } else {
            if inject {
                self.launch_hc_post(stream)?;
            }
            self.launch_kern(
                stream,
                self.fns.hc_norm4,
                (4, 1),
                256,
                &mut kargs![hc_in, gam, normed],
                "q38_hc_norm4",
            )?;
        }

        self.launch_hc_projections(
            stream,
            hc,
            normed,
            self.d_hc_low.ptr,
            self.d_hc_inj4.ptr,
            self.d_mixed.ptr,
            1,
        )
    }

    fn launch_hc_post(&self, stream: CUstream) -> Result<(), String> {
        let (mut hc_io, mut br, mut inj4) =
            (self.d_hc.ptr, self.d_branch_out.ptr, self.d_hc_inj4.ptr);
        let mut p = kargs![hc_io, br, inj4];
        self.launch_kern(
            stream,
            self.fns.hc_inject4_vec,
            (3, 1),
            256,
            &mut p,
            "q38_hc_inject4_vec",
        )
    }

    fn stage_compact_top10(&self, layer_idx: usize) -> Result<CUdeviceptr, String> {
        let host_stage = self
            .compact_host_stage
            .as_ref()
            .expect("compact_host_stage allocated");
        let dev_stage = self
            .compact_dev_stage
            .as_ref()
            .expect("compact_dev_stage allocated");

        self.ctx.sync_compute()?;
        let mut sel = [0i32; Q38_TOP_K];
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoH_v2)(
                    sel.as_mut_ptr().cast(),
                    self.d_sel_ids10.ptr,
                    core::mem::size_of_val(&sel),
                ),
                "DtoH(sel_ids10)",
            )?;
        }

        let swp = format!("language_model.model.layers.{layer_idx}.mlp.switch_mlp");
        let gw = ExpertWeight::open(
            &self.sharded_mmap,
            &format!("{swp}.gate_proj.weight"),
            &[512, 640, 320],
        )?;
        let gsc = ExpertParameter::open(
            &self.sharded_mmap,
            &format!("{swp}.gate_proj.scales"),
            &[512, 640, 80],
        )?;
        let gbi = ExpertParameter::open(
            &self.sharded_mmap,
            &format!("{swp}.gate_proj.biases"),
            &[512, 640, 80],
        )?;
        let uw = ExpertWeight::open(
            &self.sharded_mmap,
            &format!("{swp}.up_proj.weight"),
            &[512, 640, 320],
        )?;
        let usc = ExpertParameter::open(
            &self.sharded_mmap,
            &format!("{swp}.up_proj.scales"),
            &[512, 640, 80],
        )?;
        let ubi = ExpertParameter::open(
            &self.sharded_mmap,
            &format!("{swp}.up_proj.biases"),
            &[512, 640, 80],
        )?;
        let dw = ExpertWeight::open(
            &self.sharded_mmap,
            &format!("{swp}.down_proj.weight"),
            &[512, 2560, 80],
        )?;
        let dsc = ExpertParameter::open(
            &self.sharded_mmap,
            &format!("{swp}.down_proj.scales"),
            &[512, 2560, 20],
        )?;
        let dbi = ExpertParameter::open(
            &self.sharded_mmap,
            &format!("{swp}.down_proj.biases"),
            &[512, 2560, 20],
        )?;

        unsafe {
            let dst = host_stage.host_ptr;
            for (k, &ex_i32) in sel.iter().enumerate() {
                let ex = ex_i32 as usize;
                if ex >= Q38_EXP {
                    return Err("router returned an out-of-range compact expert".into());
                }
                gw.copy_record(
                    ex,
                    core::slice::from_raw_parts_mut(
                        dst.add(COFF_GATE_W + k * EX_W_BYTES),
                        EX_W_BYTES,
                    ),
                )?;
                core::ptr::copy_nonoverlapping(
                    gsc.bytes(ex * EX_SB_BYTES, EX_SB_BYTES)?.as_ptr(),
                    dst.add(COFF_GATE_SC + k * EX_SB_BYTES),
                    EX_SB_BYTES,
                );
                core::ptr::copy_nonoverlapping(
                    gbi.bytes(ex * EX_SB_BYTES, EX_SB_BYTES)?.as_ptr(),
                    dst.add(COFF_GATE_BI + k * EX_SB_BYTES),
                    EX_SB_BYTES,
                );
                uw.copy_record(
                    ex,
                    core::slice::from_raw_parts_mut(
                        dst.add(COFF_UP_W + k * EX_W_BYTES),
                        EX_W_BYTES,
                    ),
                )?;
                core::ptr::copy_nonoverlapping(
                    usc.bytes(ex * EX_SB_BYTES, EX_SB_BYTES)?.as_ptr(),
                    dst.add(COFF_UP_SC + k * EX_SB_BYTES),
                    EX_SB_BYTES,
                );
                core::ptr::copy_nonoverlapping(
                    ubi.bytes(ex * EX_SB_BYTES, EX_SB_BYTES)?.as_ptr(),
                    dst.add(COFF_UP_BI + k * EX_SB_BYTES),
                    EX_SB_BYTES,
                );
                dw.copy_record(
                    ex,
                    core::slice::from_raw_parts_mut(
                        dst.add(COFF_DOWN_W + k * EX_W_BYTES),
                        EX_W_BYTES,
                    ),
                )?;
                core::ptr::copy_nonoverlapping(
                    dsc.bytes(ex * EX_SB_BYTES, EX_SB_BYTES)?.as_ptr(),
                    dst.add(COFF_DOWN_SC + k * EX_SB_BYTES),
                    EX_SB_BYTES,
                );
                core::ptr::copy_nonoverlapping(
                    dbi.bytes(ex * EX_SB_BYTES, EX_SB_BYTES)?.as_ptr(),
                    dst.add(COFF_DOWN_BI + k * EX_SB_BYTES),
                    EX_SB_BYTES,
                );
            }
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    dev_stage.ptr,
                    dst.cast(),
                    COMPACT_TOTAL_BYTES,
                    self.ctx.compute_stream,
                ),
                "HtoD(compact_top10)",
            )?;
        }
        Ok(dev_stage.ptr)
    }

    fn enqueue_all_48_layers(
        &self,
        stream: CUstream,
        compute_logits: bool,
        wait_ple_event_at_layer1: bool,
    ) -> Result<(), String> {
        let all_vram_engram = self
            .engram_gpu
            .as_ref()
            .is_some_and(|eg| eg.all_shards_in_vram());
        if all_vram_engram {
            let eg = self.engram_gpu.as_ref().unwrap();
            eg.launch_gather(
                stream,
                self.pdl,
                true,
                self.d_token_in.ptr,
                1,
                self.d_ple_emb.ptr,
            )?;
        }

        {
            let (mut ew, mut esc, mut ebi, mut tin, mut dhc) = (
                self.embed.w.dev_ptr,
                self.embed.sc.dev_ptr,
                self.embed.bias_ptr(),
                self.d_token_in.ptr,
                self.d_hc.ptr,
            );
            let mut p = kargs![ew, esc, ebi, tin, dhc];
            self.launch_kern(
                stream,
                self.fns.embed_init_hc4,
                (10, 1),
                256,
                &mut p,
                "q38_embed_init_hc4",
            )?;
        }

        let loop_on = self.loop_active();
        let schedule = crate::qwen38_loop_adapter::build_loop_schedule(if loop_on { 2 } else { 1 });

        for step in &schedule {
            let l_idx = step.physical_layer;
            let layer = &self.layers[l_idx];
            let mut hc_post_done = false;

            if loop_on {
                let adapter = self.loop_adapter.as_ref().unwrap();
                if step.step_idx == crate::qwen38_loop_adapter::Q38_LOOP_CORE_START {
                    // Save anchor = d_hc right before Layer 16 Pass 0.
                    self.launch_hc_post(stream)?;
                    hc_post_done = true;
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                adapter.d_anchor.ptr,
                                self.d_hc.ptr,
                                Q38_HC_D * 4,
                                stream,
                            ),
                            "save loop anchor (decode)",
                        )?;
                    }
                } else if step.step_idx == crate::qwen38_loop_adapter::Q38_LOOP_CORE_END {
                    // End of Core Pass 0 -> save m_prev = d_hc, run HCWorkspaceEntry -> d_hc.
                    self.launch_hc_post(stream)?;
                    hc_post_done = true;
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                adapter.d_m_prev.ptr,
                                self.d_hc.ptr,
                                Q38_HC_D * 4,
                                stream,
                            ),
                            "save loop m_prev (decode)",
                        )?;
                    }
                    self.launch_loop_workspace_entry(stream, 1, self.d_hc.ptr)?;
                }
                if step.is_core_pass1 {
                    if !hc_post_done {
                        self.launch_hc_post(stream)?;
                        hc_post_done = true;
                    }
                    let core_i = l_idx - crate::qwen38_loop_adapter::Q38_LOOP_CORE_START;
                    self.launch_loop_mixer(stream, core_i, 1, self.d_hc.ptr)?;
                }
            }

            let active_lora = if loop_on {
                let adapter = self.loop_adapter.as_ref().unwrap();
                if step.is_core_pass1 {
                    Some(
                        &adapter.core_loras
                            [l_idx - crate::qwen38_loop_adapter::Q38_LOOP_CORE_START],
                    )
                } else {
                    step.coda_idx.map(|c| &adapter.coda_loras[c])
                }
            } else {
                None
            };

            if !step.is_core_pass1 {
                if let Some(ple) = &layer.ple {
                    // PLE reads and updates HC before the attention normalization.
                    if step.step_idx > 0 && !hc_post_done {
                        self.launch_hc_post(stream)?;
                        hc_post_done = true;
                    }
                    if wait_ple_event_at_layer1 && !all_vram_engram {
                        unsafe {
                            check_cu(
                                (self.ctx.api.cuStreamWaitEvent)(stream, self.ple_ready_event, 0),
                                "cuStreamWaitEvent(ple_ready)",
                            )?;
                        }
                    }
                    self.launch_dense_projection(
                        stream,
                        &ple.kv_proj,
                        self.d_ple_emb.ptr,
                        self.d_ple_kv.ptr,
                        1,
                    )?;
                    let (mut hc_io, mut k_raw, mut v_raw) = (
                        self.d_hc.ptr,
                        self.d_ple_kv.ptr,
                        self.d_ple_kv.ptr + (Q38_HC_D as u64) * 4,
                    );
                    let (mut nk, mut nq, mut nc, mut cw, mut h9, mut pos_p) = (
                        ple.norm_key.ptr,
                        ple.norm_query.ptr,
                        ple.norm_conv.ptr,
                        ple.conv_w4.ptr,
                        ple.hist9.ptr,
                        self.d_pos.ptr,
                    );
                    let mut p_ple = kargs![hc_io, k_raw, v_raw, nk, nq, nc, cw, h9, pos_p];
                    self.launch_kern(
                        stream,
                        self.fns.ple_inject,
                        (4, 1),
                        256,
                        &mut p_ple,
                        "q38_ple_inject",
                    )?;
                }
            }

            self.launch_hc_pre(stream, &layer.attn_hc, step.step_idx > 0 && !hc_post_done)?;

            match &layer.attn {
                AttentionBranchGpu::Gdn {
                    in_all,
                    out_proj,
                    conv_w4,
                    a_log,
                    dt_bias,
                    norm_w,
                    conv_hist3,
                    state_f32,
                } => {
                    let (ch3_buf, st_buf) = if step.is_core_pass1 {
                        let core_i = l_idx - crate::qwen38_loop_adapter::Q38_LOOP_CORE_START;
                        let p1g = self.loop_adapter.as_ref().unwrap().pass1_gdn[core_i]
                            .as_ref()
                            .unwrap();
                        (&p1g.conv_hist3, &p1g.state_f32)
                    } else {
                        (conv_hist3, state_f32)
                    };
                    self.launch_dense_projection(
                        stream,
                        in_all,
                        self.d_mixed.ptr,
                        self.d_gdn_in.ptr,
                        1,
                    )?;
                    if let Some(loras) = active_lora {
                        self.launch_loop_gdn_in_loras(
                            stream,
                            loras,
                            self.d_mixed.ptr,
                            self.d_gdn_in.ptr,
                            1,
                        )?;
                    }
                    let (mut qkv_r, mut cw, mut ch3, mut qkv_c) = (
                        self.d_gdn_in.ptr,
                        conv_w4.ptr,
                        ch3_buf.ptr,
                        self.d_qkv_conv.ptr,
                    );
                    let mut p_conv = kargs![qkv_r, cw, ch3, qkv_c];
                    self.launch_kern(
                        stream,
                        self.fns.gdn_conv_silu,
                        (40, 1),
                        256,
                        &mut p_conv,
                        "q38_gdn_conv_silu",
                    )?;
                    let (mut zba, mut al, mut dtb, mut nw, mut sig_gate, mut st_p, mut gout) = (
                        self.d_gdn_in.ptr + 10_240 * 4,
                        a_log.ptr,
                        dt_bias.ptr,
                        norm_w.ptr,
                        self.use_gdn_sigmoid_gate,
                        st_buf.ptr,
                        self.d_gdn_out.ptr,
                    );
                    let mut p_rec = kargs![qkv_c, zba, al, dtb, nw, sig_gate, st_p, gout];
                    if let Some(gk) = &self.fns.gdn_wy {
                        self.launch_kern(
                            stream,
                            gk.step_r32,
                            (48, 1),
                            512,
                            &mut p_rec,
                            "q38_gdn_recurrent_step_r32",
                        )?;
                    } else {
                        self.launch_kern(
                            stream,
                            self.fns.gdn_recurrent_step,
                            (48, 1),
                            128,
                            &mut p_rec,
                            "q38_gdn_recurrent_step",
                        )?;
                    }
                    self.launch_dense_projection(
                        stream,
                        out_proj,
                        self.d_gdn_out.ptr,
                        self.d_branch_out.ptr,
                        1,
                    )?;
                    if let Some(l) = active_lora.and_then(|al| al.gdn_out_proj.as_ref()) {
                        self.launch_loop_lora_add(
                            stream,
                            l,
                            self.d_gdn_out.ptr,
                            6_144,
                            self.d_branch_out.ptr,
                            Q38_D as i32,
                            0,
                            1,
                            0,
                            0,
                            0,
                        )?;
                    }
                }
                AttentionBranchGpu::Qsa {
                    qkv_idx,
                    o_proj,
                    q_norm_w,
                    k_norm_w,
                    idx_q_norm_w,
                    idx_k_norm_w,
                    k_cache_fp16,
                    v_cache_fp16,
                    k_scales_f16,
                    v_scales_f16,
                    idx_raw_k_cache,
                    idx_block_k_cache,
                } => {
                    let (kc_buf, vc_buf, ks_ref, vs_ref, irk_buf, ibk_buf) = if step.is_core_pass1 {
                        let core_i = l_idx - crate::qwen38_loop_adapter::Q38_LOOP_CORE_START;
                        let p1q = self.loop_adapter.as_ref().unwrap().pass1_qsa[core_i]
                            .as_ref()
                            .unwrap();
                        (
                            &p1q.k_cache_fp16,
                            &p1q.v_cache_fp16,
                            p1q.k_scales_f16.as_ref(),
                            p1q.v_scales_f16.as_ref(),
                            &p1q.idx_raw_k_cache,
                            &p1q.idx_block_k_cache,
                        )
                    } else {
                        (
                            k_cache_fp16,
                            v_cache_fp16,
                            k_scales_f16.as_ref(),
                            v_scales_f16.as_ref(),
                            idx_raw_k_cache,
                            idx_block_k_cache,
                        )
                    };
                    self.launch_dense_projection(
                        stream,
                        qkv_idx,
                        self.d_mixed.ptr,
                        self.d_qsa_proj.ptr,
                        1,
                    )?;
                    if let Some(loras) = active_lora {
                        self.launch_loop_qsa_in_loras(
                            stream,
                            loras,
                            self.d_mixed.ptr,
                            self.d_qsa_proj.ptr,
                            1,
                        )?;
                    }
                    if let Some(qk) = &self.fns.qsa_fast {
                        self.launch_qsa_decode_fast(
                            stream,
                            qk,
                            q_norm_w,
                            k_norm_w,
                            idx_q_norm_w,
                            idx_k_norm_w,
                            kc_buf,
                            vc_buf,
                            ks_ref,
                            vs_ref,
                            irk_buf,
                            ibk_buf,
                        )?;
                    } else {
                        let (mut qp, mut qnw, mut knw, mut iqnw, mut iknw, mut invf, mut pos_p) = (
                            self.d_qsa_proj.ptr,
                            q_norm_w.ptr,
                            k_norm_w.ptr,
                            idx_q_norm_w.ptr,
                            idx_k_norm_w.ptr,
                            self.inv_freq32.ptr,
                            self.qsa_pos_ptr(),
                        );
                        let (mut qrot, mut qgate, mut kc, mut vc, mut iq, mut irk, mut ibk) = (
                            self.d_q_rot.ptr,
                            self.d_q_gate.ptr,
                            kc_buf.ptr,
                            vc_buf.ptr,
                            self.d_idx_q.ptr,
                            irk_buf.ptr,
                            ibk_buf.ptr,
                        );
                        let mut p_prep = kargs![
                            qp, qnw, knw, iqnw, iknw, invf, pos_p, qrot, qgate, kc, vc, iq, irk,
                            ibk
                        ];
                        self.launch_kern(
                            stream,
                            self.fns.qsa_prep_and_cache,
                            (31, 1),
                            256,
                            &mut p_prep,
                            "q38_qsa_prep_and_cache",
                        )?;

                        let seq_len = self
                            .basin_kv
                            .as_ref()
                            .map_or(self.host_pos, |b| b.borrow().global_eff_pos)
                            + 1;
                        let n_blocks = (seq_len / 4) as i32;
                        let mut use_mask: i32 = if n_blocks > 512 { 1 } else { 0 };
                        if use_mask == 1 {
                            let (mut nb, mut sc_buf, mut mask_buf) =
                                (n_blocks, self.d_qsa_scores.ptr, self.d_qsa_mask.ptr);
                            let grid_sb = (n_blocks as u32).div_ceil(8);
                            let mut p_sc = kargs![iq, ibk, nb, sc_buf];
                            let mut p_sel = kargs![sc_buf, nb, mask_buf];
                            self.launch_kern(
                                stream,
                                self.fns.qsa_score_blocks,
                                (grid_sb, 1),
                                256,
                                &mut p_sc,
                                "q38_qsa_score_blocks",
                            )?;
                            self.launch_kern(
                                stream,
                                self.fns.qsa_select_top512,
                                (1, 1),
                                256,
                                &mut p_sel,
                                "q38_qsa_select_top512",
                            )?;
                        }

                        let (mut mask_p, mut aout) = (self.d_qsa_mask.ptr, self.d_attn_out.ptr);
                        let mut p_attn = kargs![qrot, qgate, kc, vc, mask_p, pos_p, use_mask, aout];
                        self.launch_kern(
                            stream,
                            self.fns.qsa_attn,
                            (24, 1),
                            256,
                            &mut p_attn,
                            "q38_qsa_attn",
                        )?;
                    }
                    self.launch_dense_projection(
                        stream,
                        o_proj,
                        self.d_attn_out.ptr,
                        self.d_branch_out.ptr,
                        1,
                    )?;
                    if let Some(l) = active_lora.and_then(|al| al.qsa_o.as_ref()) {
                        self.launch_loop_lora_add(
                            stream,
                            l,
                            self.d_attn_out.ptr,
                            6_144,
                            self.d_branch_out.ptr,
                            Q38_D as i32,
                            0,
                            1,
                            0,
                            0,
                            0,
                        )?;
                    }
                }
            }

            self.launch_hc_pre(stream, &layer.mlp_hc, true)?;

            {
                let (mut rw, mut mx, mut rlog, mut sids, mut swts) = (
                    layer.router_bf16.ptr,
                    self.d_mixed.ptr,
                    self.d_router_logits.ptr,
                    self.d_sel_ids10.ptr,
                    self.d_sel_wts11.ptr,
                );
                let mut p_rt = kargs![rw, mx, rlog];
                let mut p_tk = kargs![rlog, sids, swts];
                if let Some(gk) = &self.fns.gdn_wy {
                    self.launch_kern(
                        stream,
                        gk.router_fast,
                        (128, 1),
                        128,
                        &mut p_rt,
                        "q38_bf16_router_512_fast",
                    )?;
                } else {
                    self.launch_kern(
                        stream,
                        self.fns.bf16_router_512,
                        (64, 1),
                        256,
                        &mut p_rt,
                        "q38_bf16_router_512",
                    )?;
                }
                if let Some(loras) = active_lora {
                    self.launch_loop_lora_add(
                        stream,
                        &loras.mlp_gate,
                        mx,
                        Q38_D as i32,
                        rlog,
                        Q38_EXP as i32,
                        0,
                        1,
                        0,
                        0,
                        0,
                    )?;
                }
                self.launch_kern(
                    stream,
                    self.fns.softmax_topk10,
                    (1, 1),
                    256,
                    &mut p_tk,
                    "q38_softmax_topk10",
                )?;
            }

            let (mut sh_gu_w, mut sh_gu_sc, mut sh_gu_bi) = layer.sh_gu_gate.planes();
            let (mut sh_dw, mut sh_dsc, mut sh_dbi) = layer.sh_down.planes();
            let (mut mx, mut sids, mut swts, mut act11, mut mout) = (
                self.d_mixed.ptr,
                self.d_sel_ids10.ptr,
                self.d_sel_wts11.ptr,
                self.d_moe_act11.ptr,
                self.d_branch_out.ptr,
            );

            if let SwitchMlpTier::FlistVram { w13, w2 } = &layer.switch_mlp {
                self.run_flist_moe_b1(stream, layer, w13, w2, mx, sids, swts, mout, active_lora)?;
            } else if let Some((z24_ptrs, z24_bases)) = layer.switch_mlp.z24_parts() {
                let mut up_bases = z24_bases.up_packed_m1;
                let mut dn_bases = z24_bases.down_packed_m1;

                let hybrid_b1_ran = if active_lora.is_none() {
                    if let (Some(gk), Some(cold_host_ptrs)) =
                        (&self.fns.gdn_wy, layer.switch_mlp.spilled_host_ptrs())
                    {
                        let next_cold_host_ptrs = self
                            .layers
                            .get(l_idx + 1)
                            .and_then(|nl| nl.switch_mlp.spilled_host_ptrs());
                        self.try_run_hybrid_spilled_decode_b1(
                            stream,
                            l_idx,
                            layer,
                            gk,
                            z24_ptrs,
                            up_bases,
                            dn_bases,
                            cold_host_ptrs,
                            next_cold_host_ptrs,
                            mx,
                            sids,
                            swts,
                            mout,
                        )?
                    } else {
                        false
                    }
                } else {
                    false
                };

                if !hybrid_b1_ran {
                    let [mut gw_p, mut glo_p, mut ghi_p, mut uw_p, mut ulo_p, mut uhi_p, mut dw_p, mut dlo_p, mut dhi_p] =
                        z24_ptrs;
                    let mut p_up = kargs![
                        gw_p, glo_p, ghi_p, uw_p, ulo_p, uhi_p, up_bases, sh_gu_w, sh_gu_sc,
                        sh_gu_bi, mx, sids, swts, act11
                    ];
                    let mut p_dn = kargs![
                        dw_p, dlo_p, dhi_p, dn_bases, sh_dw, sh_dsc, sh_dbi, act11, sids, swts,
                        mout
                    ];
                    self.launch_kern(
                        stream,
                        self.fns.moe_up_swiglu11_z24,
                        (80, 11),
                        256,
                        &mut p_up,
                        "q38_moe_up_swiglu11_z24",
                    )?;
                    if let Some(loras) = active_lora {
                        let sh_gu_z24 = self.loop_adapter.as_ref().unwrap().d_sh_gu_z24.ptr;
                        self.launch_dense_projection(stream, &layer.sh_gu_gate, mx, sh_gu_z24, 1)?;
                        self.launch_loop_lora_add(
                            stream,
                            &loras.sh_gate,
                            mx,
                            Q38_D as i32,
                            sh_gu_z24,
                            1281,
                            0,
                            1,
                            0,
                            0,
                            0,
                        )?;
                        self.launch_loop_lora_add(
                            stream,
                            &loras.sh_up,
                            mx,
                            Q38_D as i32,
                            sh_gu_z24,
                            1281,
                            640,
                            1,
                            0,
                            0,
                            0,
                        )?;
                        self.launch_loop_sh_swiglu(
                            stream,
                            sh_gu_z24,
                            act11,
                            swts,
                            (11 * Q38_MOE_FF) as i32,
                            (10 * Q38_MOE_FF) as i32,
                            1,
                        )?;
                    }
                    self.launch_kern(
                        stream,
                        self.fns.moe_down_combine11_z24,
                        (320, 1),
                        128,
                        &mut p_dn,
                        "q38_moe_down_combine11_z24",
                    )?;
                    if let Some(loras) = active_lora {
                        self.launch_loop_lora_add(
                            stream,
                            &loras.sh_down,
                            act11 + (10 * Q38_MOE_FF * 4) as u64,
                            (11 * Q38_MOE_FF) as i32,
                            mout,
                            Q38_D as i32,
                            0,
                            1,
                            swts,
                            11,
                            10,
                        )?;
                    }
                }
            } else {
                let (
                    mut gw_p,
                    mut gsc_p,
                    mut gbi_p,
                    mut uw_p,
                    mut usc_p,
                    mut ubi_p,
                    mut dw_p,
                    mut dsc_p,
                    mut dbi_p,
                    mut is_compact,
                ) = match &layer.switch_mlp {
                    SwitchMlpTier::Mixed(_) | SwitchMlpTier::FlistVram { .. } => {
                        unreachable!("Mixed/FlistVram handled before fallback")
                    }
                    SwitchMlpTier::Vram { buf: b, .. } => (
                        b.ptr + OFF_GATE_W as u64,
                        b.ptr + OFF_GATE_SC as u64,
                        b.ptr + OFF_GATE_BI as u64,
                        b.ptr + OFF_UP_W as u64,
                        b.ptr + OFF_UP_SC as u64,
                        b.ptr + OFF_UP_BI as u64,
                        b.ptr + OFF_DOWN_W as u64,
                        b.ptr + OFF_DOWN_SC as u64,
                        b.ptr + OFF_DOWN_BI as u64,
                        0i32,
                    ),
                    SwitchMlpTier::HostPinned { buf: b, .. } => (
                        b.dev_ptr + OFF_GATE_W as u64,
                        b.dev_ptr + OFF_GATE_SC as u64,
                        b.dev_ptr + OFF_GATE_BI as u64,
                        b.dev_ptr + OFF_UP_W as u64,
                        b.dev_ptr + OFF_UP_SC as u64,
                        b.dev_ptr + OFF_UP_BI as u64,
                        b.dev_ptr + OFF_DOWN_W as u64,
                        b.dev_ptr + OFF_DOWN_SC as u64,
                        b.dev_ptr + OFF_DOWN_BI as u64,
                        0i32,
                    ),
                    SwitchMlpTier::MmapCompact { layer_idx } => {
                        let base = self.stage_compact_top10(*layer_idx)?;
                        (
                            base + COFF_GATE_W as u64,
                            base + COFF_GATE_SC as u64,
                            base + COFF_GATE_BI as u64,
                            base + COFF_UP_W as u64,
                            base + COFF_UP_SC as u64,
                            base + COFF_UP_BI as u64,
                            base + COFF_DOWN_W as u64,
                            base + COFF_DOWN_SC as u64,
                            base + COFF_DOWN_BI as u64,
                            1i32,
                        )
                    }
                };

                let mut p_up = kargs![
                    gw_p, gsc_p, gbi_p, uw_p, usc_p, ubi_p, sh_gu_w, sh_gu_sc, sh_gu_bi, mx, sids,
                    is_compact, swts, act11
                ];
                let mut p_dn = kargs![
                    dw_p, dsc_p, dbi_p, sh_dw, sh_dsc, sh_dbi, act11, sids, is_compact, swts, mout
                ];
                self.launch_kern(
                    stream,
                    self.fns.moe_up_swiglu11,
                    (160, 11),
                    256,
                    &mut p_up,
                    "q38_moe_up_swiglu11",
                )?;
                self.launch_kern(
                    stream,
                    self.fns.moe_down_combine11,
                    (320, 1),
                    256,
                    &mut p_dn,
                    "q38_moe_down_combine11",
                )?;
            }
        }
        if !compute_logits {
            self.launch_hc_post(stream)?;
        }
        if compute_logits {
            self.launch_hc_pre(stream, &self.final_hc, true)?;
            if let Some(ch) = self.cert_head.as_ref().filter(|ch| ch.should_dispatch(1)) {
                let (w_p, sc_p, bi_p) = self.lm_head.planes();
                ch.enqueue_greedy(
                    &self.ctx,
                    stream,
                    self.pdl,
                    w_p,
                    sc_p,
                    bi_p,
                    self.d_mixed.ptr,
                    0,
                    1,
                    self.d_token_out.ptr,
                    self.d_pos.ptr,
                    1,
                )?;
                self.logits_dirty.set(true);
            } else {
                self.launch_dense_projection(
                    stream,
                    &self.lm_head,
                    self.d_mixed.ptr,
                    self.d_logits.ptr,
                    1,
                )?;
                self.logits_dirty.set(false);
                let (mut log_p, mut out_p, mut pos_p) =
                    (self.d_logits.ptr, self.d_token_out.ptr, self.d_pos.ptr);
                let mut p_arg = kargs![log_p, out_p, pos_p];
                self.launch_kern(
                    stream,
                    self.fns.argmax_fast,
                    (1, 1),
                    1024,
                    &mut p_arg,
                    "q38_argmax_fast",
                )?;
            }
        } else {
            let mut pos_p = self.d_pos.ptr;
            let mut p_inc = kargs![pos_p];
            self.launch_kern(
                stream,
                self.fns.inc_pos,
                (1, 1),
                1,
                &mut p_inc,
                "q38_inc_pos",
            )?;
        }
        if self.basin_kv.is_some() {
            let mut gpos_p = self.d_global_pos.ptr;
            let mut p_ginc = kargs![gpos_p];
            self.launch_kern(
                stream,
                self.fns.inc_pos,
                (1, 1),
                1,
                &mut p_ginc,
                "q38_inc_pos",
            )?;
        }
        Ok(())
    }

    fn launch_q4_gemm_b8(
        &self,
        stream: CUstream,
        lin: &Q4LinearGpu,
        x_batch_ptr: CUdeviceptr,
        y_batch_ptr: CUdeviceptr,
        b_count: usize,
        post_mode: i32,
    ) -> Result<(), String> {
        if b_count == 1 {
            return self.launch_q4_gemv(stream, lin, x_batch_ptr, y_batch_ptr, post_mode);
        }
        let (mut w_p, mut sc_p, mut bi_p, mut x_p, mut y_p) =
            (lin.w.ptr, lin.sc.ptr, lin.bi.ptr, x_batch_ptr, y_batch_ptr);
        let (mut rows, mut cols, mut bc, mut mode) =
            (lin.rows, lin.cols, b_count as i32, post_mode);
        if cols == (Q38_D as i32) && b_count == 2 {
            let grid_x = (rows as u32).div_ceil(32);
            let mut p = kargs![w_p, sc_p, bi_p, x_p, y_p, rows, bc, mode];
            return self.launch_kern(
                stream,
                self.fns.q4_gemv_2560_b2,
                (grid_x, 1),
                512,
                &mut p,
                "q38_q4_gemv_2560_b2",
            );
        }
        if b_count == 2 {
            let grid_x = (rows as u32).div_ceil(8);
            let mut p = kargs![w_p, sc_p, bi_p, x_p, y_p, rows, cols, mode];
            return self.launch_kern(
                stream,
                self.fns.q4_gemv_b2,
                (grid_x, 1),
                256,
                &mut p,
                "q38_q4_gemv_b2",
            );
        }
        let tc_min_b: usize = std::env::var("LEANSONIC_Q38_TC_B8_MIN_B")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(3);
        if b_count >= tc_min_b && (cols & 31) == 0 {
            if let Some(f_tc) = self.fns.q4_gemm_b8_tc_bf16 {
                let grid_x = (rows as u32).div_ceil(32);
                let grid_y = (b_count as u32).div_ceil(16);
                let mut p = kargs![w_p, sc_p, bi_p, x_p, y_p, rows, cols, bc, mode];
                return self.launch_kern(
                    stream,
                    f_tc,
                    (grid_x, grid_y),
                    256,
                    &mut p,
                    "q38_q4_gemm_b8_tc_bf16",
                );
            }
        }
        if cols == (Q38_D as i32) && b_count <= 4 {
            let grid_x = (rows as u32).div_ceil(32);
            let mut p = kargs![w_p, sc_p, bi_p, x_p, y_p, rows, bc, mode];
            return self.launch_kern(
                stream,
                self.fns.q4_gemv_2560_b4,
                (grid_x, 1),
                512,
                &mut p,
                "q38_q4_gemv_2560_b4",
            );
        }
        if let Some(f_hw) = self.fns.q4_gemm_b9_hw {
            let grid_x = (rows as u32).div_ceil(16);
            let grid_y = (b_count as u32).div_ceil(9);
            let mut p = kargs![w_p, sc_p, bi_p, x_p, y_p, rows, cols, bc, mode];
            return self.launch_kern(
                stream,
                f_hw,
                (grid_x, grid_y),
                256,
                &mut p,
                "q38_q4_gemm_b9_hw",
            );
        }
        let grid_x = (rows as u32).div_ceil(32);
        let grid_y = (b_count as u32).div_ceil(9);
        let mut p = kargs![w_p, sc_p, bi_p, x_p, y_p, rows, cols, bc, mode];
        self.launch_kern(
            stream,
            self.fns.q4_gemm_b8,
            (grid_x, grid_y),
            512,
            &mut p,
            "q38_q4_gemm_b8",
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_hc_pre_batch(
        &self,
        stream: CUstream,
        hc: &HyperConnGpu,
        bb: &Qwen38BatchBuffers,
        b_count: usize,
        refresh_norm: bool,
        prepacked_hc: bool,
        need_f32: bool,
        need_i8: bool,
    ) -> Result<(), String> {
        if let Some(kernels) = self.fns.gr_prefill.filter(|_| bb.alias_wide) {
            return self.launch_prefill_gr(
                stream,
                hc,
                bb,
                b_count,
                refresh_norm,
                prepacked_hc,
                need_f32,
                need_i8,
                kernels,
            );
        }
        let b_u32 = b_count as u32;
        let (mut hc_in, mut gam, mut normed) =
            (bb.d_b_hc.ptr, hc.hc_norm.ptr, bb.d_b_hc_normed.ptr);
        if !prepacked_hc {
            let mut p_norm = kargs![hc_in, gam, normed];
            self.launch_kern(
                stream,
                self.fns.hc_norm4_batch,
                (4, b_u32),
                256,
                &mut p_norm,
                "q38_hc_norm4_batch",
            )?;
        }

        self.launch_hc_projections(
            stream,
            hc,
            normed,
            bb.hc_low_ptr(),
            bb.d_b_hc_inj4.ptr,
            bb.mixed_ptr(b_count),
            b_count,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_hc_projections(
        &self,
        stream: CUstream,
        hc: &HyperConnGpu,
        mut normed: CUdeviceptr,
        mut low_p: CUdeviceptr,
        mut inj4_p: CUdeviceptr,
        mut mixed: CUdeviceptr,
        b_count: usize,
    ) -> Result<(), String> {
        let b_u32 = b_count as u32;
        let mut bc = b_count as i32;
        let (down, up, inject) = match &hc.projections {
            HyperProjections::Q4 { down, up, inject } => (down, up, inject),
            HyperProjections::Q8 {
                down_weights,
                down_scales,
                up_weights,
                up_scales,
                rows,
                down_kernel,
                up_kernel,
            } => {
                let (mut dw, mut ds, mut nr) = (down_weights.ptr, down_scales.ptr, *rows);
                let mut args = kargs![dw, ds, normed, low_p, inj4_p, nr];
                self.launch_kern(
                    stream,
                    *down_kernel,
                    ((nr as u32).div_ceil(8), b_u32),
                    256,
                    &mut args,
                    "q38_hc_q8_down_inject",
                )?;
                let (mut uw, mut us) = (up_weights.ptr, up_scales.ptr);
                let mut args = kargs![uw, us, low_p, normed, mixed];
                return self.launch_kern(
                    stream,
                    *up_kernel,
                    ((Q38_D as u32).div_ceil(8), b_u32),
                    256,
                    &mut args,
                    "q38_hc_q8_up_mix",
                );
            }
        };
        let (mut dw_p, mut dsc_p, mut dbi_p) = (down.w.ptr, down.sc.ptr, down.bi.ptr);
        let (mut iw_p, mut isc_p, mut ibi_p, mut has_inj) = if let Some(inj) = inject {
            (inj.w.ptr, inj.sc.ptr, inj.bi.ptr, 1i32)
        } else {
            (0u64, 0u64, 0u64, 0i32)
        };
        if b_count == 1 {
            let mut p_di =
                kargs![dw_p, dsc_p, dbi_p, iw_p, isc_p, ibi_p, normed, low_p, inj4_p, has_inj];
            if let Some(gk) = &self.fns.gdn_wy {
                let grid_di = if has_inj == 1 { 162u32 } else { 160u32 };
                self.launch_kern(
                    stream,
                    gk.hc_down_fast,
                    (grid_di, 1),
                    320,
                    &mut p_di,
                    "q38_hc_down_inj_10k_fast",
                )?;
            } else {
                let grid_di = if has_inj == 1 { 81u32 } else { 80u32 };
                self.launch_kern(
                    stream,
                    self.fns.hc_down_inj_10k,
                    (grid_di, 1),
                    256,
                    &mut p_di,
                    "q38_hc_down_inj_10k",
                )?;
            }
            let (mut uw_p, mut usc_p, mut ubi_p) = (up.w.ptr, up.sc.ptr, up.bi.ptr);
            let mut p_um = kargs![uw_p, usc_p, ubi_p, low_p, normed, mixed];
            return self.launch_kern(
                stream,
                self.fns.hc_up_mix4,
                (320, 1),
                256,
                &mut p_um,
                "q38_hc_up_mix4",
            );
        }
        if b_count == 2 {
            let grid_di = if has_inj == 1 { 81u32 } else { 80u32 };
            let mut p_di =
                kargs![dw_p, dsc_p, dbi_p, iw_p, isc_p, ibi_p, normed, low_p, inj4_p, has_inj];
            self.launch_kern(
                stream,
                self.fns.hc_down_inj_10k_b2,
                (grid_di, 1),
                256,
                &mut p_di,
                "q38_hc_down_inj_10k_b2",
            )?;
            let (mut uw_p, mut usc_p, mut ubi_p) = (up.w.ptr, up.sc.ptr, up.bi.ptr);
            let mut p_um = kargs![uw_p, usc_p, ubi_p, low_p, normed, mixed];
            return self.launch_kern(
                stream,
                self.fns.hc_up_mix4_b2,
                (320, 1),
                256,
                &mut p_um,
                "q38_hc_up_mix4_b2",
            );
        }
        if b_count <= 4 {
            // `B = 3, 4`: rows in pairs with the `81`-CTA `b2` kernel (plus one scalar row for
            // `B = 3`) instead of the `41`-CTA `b4` kernel. On RTX PRO 5000 a whole verify drops
            // from 11.66 to 10.75 ms (`B = 3`) and 13.47 to 12.40 ms (`B = 4`). Both kernels
            // match the scalar decode kernel bit for bit.
            let grid_di = if has_inj == 1 { 81u32 } else { 80u32 };
            for r0 in (0..b_count).step_by(2) {
                let (mut nx, mut lo, mut i4) = (
                    normed + (r0 * Q38_HC_D * 4) as u64,
                    low_p + (r0 * 320 * 4) as u64,
                    inj4_p + (r0 * 4 * 4) as u64,
                );
                let mut p_di = kargs![dw_p, dsc_p, dbi_p, iw_p, isc_p, ibi_p, nx, lo, i4, has_inj];
                if r0 + 1 < b_count {
                    self.launch_kern(
                        stream,
                        self.fns.hc_down_inj_10k_b2,
                        (grid_di, 1),
                        256,
                        &mut p_di,
                        "q38_hc_down_inj_10k_b2",
                    )?;
                } else if let Some(gk) = &self.fns.gdn_wy {
                    let grid_fast = if has_inj == 1 { 162u32 } else { 160u32 };
                    self.launch_kern(
                        stream,
                        gk.hc_down_fast,
                        (grid_fast, 1),
                        320,
                        &mut p_di,
                        "q38_hc_down_inj_10k_fast",
                    )?;
                } else {
                    self.launch_kern(
                        stream,
                        self.fns.hc_down_inj_10k,
                        (grid_di, 1),
                        256,
                        &mut p_di,
                        "q38_hc_down_inj_10k",
                    )?;
                }
            }
        } else if let (true, Some(f_b9)) = (b_count >= 5, self.fns.hc_down_inj_10k_b9) {
            let grid_di = if has_inj == 1 { 41u32 } else { 40u32 };
            let grid_b5 = b_u32.div_ceil(5);
            let mut p_di =
                kargs![dw_p, dsc_p, dbi_p, iw_p, isc_p, ibi_p, normed, low_p, inj4_p, bc, has_inj];
            self.launch_kern(
                stream,
                f_b9,
                (grid_di, grid_b5),
                256,
                &mut p_di,
                "q38_hc_down_inj_10k_b9",
            )?;
        } else {
            let grid_di = if has_inj == 1 { 41u32 } else { 40u32 };
            let grid_b4 = b_u32.div_ceil(4);
            let mut p_di =
                kargs![dw_p, dsc_p, dbi_p, iw_p, isc_p, ibi_p, normed, low_p, inj4_p, bc, has_inj];
            self.launch_kern(
                stream,
                self.fns.hc_down_inj_10k_b4,
                (grid_di, grid_b4),
                256,
                &mut p_di,
                "q38_hc_down_inj_10k_b4",
            )?;
        }

        let (mut uw_p, mut usc_p, mut ubi_p) = (up.w.ptr, up.sc.ptr, up.bi.ptr);
        if let Some(f_up9) = self.fns.hc_up_mix4_b9 {
            let grid_b9 = b_u32.div_ceil(9);
            let mut p_um = kargs![uw_p, usc_p, ubi_p, low_p, normed, mixed, bc];
            return self.launch_kern(
                stream,
                f_up9,
                (320, grid_b9),
                256,
                &mut p_um,
                "q38_hc_up_mix4_b9",
            );
        }
        let grid_b8 = b_u32.div_ceil(8);
        let mut p_um = kargs![uw_p, usc_p, ubi_p, low_p, normed, mixed, bc];
        self.launch_kern(
            stream,
            self.fns.hc_up_mix4_b8,
            (320, grid_b8),
            256,
            &mut p_um,
            "q38_hc_up_mix4_b8",
        )
    }

    fn launch_hc_post_batch(
        &self,
        stream: CUstream,
        bb: &Qwen38BatchBuffers,
        b_count: usize,
        next_gamma: Option<CUdeviceptr>,
    ) -> Result<bool, String> {
        let (mut hc_io, mut br, mut inj4) = (
            bb.d_b_hc.ptr,
            bb.branch_out_ptr(b_count),
            bb.d_b_hc_inj4.ptr,
        );
        if let Some(k) = self.fns.gr_prefill.filter(|_| bb.alias_wide) {
            let mut rs = self.wide_prefill.as_ref().unwrap().rs.ptr;
            if let Some(gk) = self.fns.gdn_wy.as_ref() {
                let do_pack = b_count >= prefill::WEIGHT_TILE_MIN_ROWS && next_gamma.is_some();
                let do_i8 = do_pack
                    && b_count >= prefill::I8_TILE_MIN_ROWS
                    && bb.has_packed_mixed()
                    && !std::env::var("LEANSONIC_NO_HC_I8").is_ok_and(|v| v == "1");
                let mut gam = next_gamma.unwrap_or(0);
                let mut pk = if do_pack {
                    bb.pack_input_dst_ptr(hc_io)
                } else {
                    0
                };
                let (mut pi8, mut psc, mut psc_st) =
                    if do_i8 { bb.gr_hc_i8_ptrs() } else { (0, 0, 0) };
                let mut args = kargs![hc_io, br, inj4, rs, gam, pk, pi8, psc, psc_st];
                let grid_x = if b_count >= 1024 { 1 } else { 4 };
                self.launch_kern(
                    stream,
                    gk.gr_write_norm_pack,
                    (grid_x, b_count as u32),
                    320,
                    &mut args,
                    "q38_gr_write_norm_pack_batch",
                )?;
                return Ok(do_pack);
            }
            let mut args = kargs![hc_io, br, inj4, rs];
            self.launch_kern(
                stream,
                k.write,
                (4, b_count as u32),
                256,
                &mut args,
                "q38_gr_write_norm_rs_batch",
            )?;
            return Ok(false);
        }
        if let Some(mut gam) = next_gamma {
            let mut normed = bb.d_b_hc_normed.ptr;
            let mut p = kargs![hc_io, br, inj4, gam, normed];
            self.launch_kern(
                stream,
                self.fns.hc_inject4_norm4_batch,
                (4, b_count as u32),
                256,
                &mut p,
                "q38_hc_inject4_norm4_batch",
            )?;
            return Ok(true);
        }
        let mut p = kargs![hc_io, br, inj4];
        self.launch_kern(
            stream,
            self.fns.hc_inject4_vec_batch,
            (3, b_count as u32),
            256,
            &mut p,
            "q38_hc_inject4_vec_batch",
        )?;
        Ok(false)
    }

    fn enqueue_batch_48_layers(
        &self,
        stream: CUstream,
        bb: &Qwen38BatchBuffers,
        ckpt: Option<&Qwen38VerifyRowCkpt>,
        b_count: usize,
    ) -> Result<(), String> {
        let b_u32 = b_count as u32;
        let mut bc = b_count as i32;
        let is_small_verify = b_count <= Q38_MAX_VERIFY_BATCH;
        let wide_ple_inline = bb.alias_wide && bb.d_b_ple_emb.byte_len == 0;
        if let Some(eg) = self.engram_gpu.as_ref().filter(|_| !wide_ple_inline) {
            unsafe {
                check_cu(
                    (self.ctx.api.cuEventRecord)(eg.fork_event, stream),
                    "cuEventRecord(ple_fork batch)",
                )?;
                check_cu(
                    (self.ctx.api.cuStreamWaitEvent)(eg.ple_stream, eg.fork_event, 0),
                    "cuStreamWaitEvent(ple_fork batch)",
                )?;
            }
            eg.launch_gather(
                eg.ple_stream,
                self.pdl,
                false,
                eg.d_b_trigrams.ptr,
                b_count,
                bb.ple_emb_ptr(b_count),
            )?;
            unsafe {
                check_cu(
                    (self.ctx.api.cuEventRecord)(self.ple_ready_event, eg.ple_stream),
                    "cuEventRecord(ple_ready batch)",
                )?;
            }
        }
        {
            let (mut ew, mut esc, mut ebi, mut tin, mut dhc) = (
                self.embed.w.dev_ptr,
                self.embed.sc.dev_ptr,
                self.embed.bias_ptr(),
                bb.d_b_tokens.ptr,
                bb.d_b_hc.ptr,
            );
            let mut p = kargs![ew, esc, ebi, tin, dhc];
            self.launch_kern(
                stream,
                self.fns.embed_init_hc4_batch,
                (10, b_u32),
                256,
                &mut p,
                "q38_embed_init_hc4_batch",
            )?;
        }

        let mut gdn_p0_idx = 0usize;
        let mut gdn_p1_idx = 36usize;
        let mut hc_prepacked = false;
        let loop_on = self.loop_active();
        let schedule = crate::qwen38_loop_adapter::build_loop_schedule(if loop_on { 2 } else { 1 });

        for (sched_pos, step) in schedule.iter().enumerate() {
            let l_idx = step.physical_layer;
            let layer = &self.layers[l_idx];
            let mut force_refresh_attn = false;

            if loop_on {
                let adapter = self.loop_adapter.as_ref().unwrap();
                if step.step_idx == crate::qwen38_loop_adapter::Q38_LOOP_CORE_START {
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                adapter.d_anchor.ptr,
                                bb.d_b_hc.ptr,
                                b_count * Q38_HC_D * 4,
                                stream,
                            ),
                            "save loop anchor (batch)",
                        )?;
                    }
                    force_refresh_attn = true;
                } else if step.step_idx == crate::qwen38_loop_adapter::Q38_LOOP_CORE_END {
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                adapter.d_m_prev.ptr,
                                bb.d_b_hc.ptr,
                                b_count * Q38_HC_D * 4,
                                stream,
                            ),
                            "save loop m_prev (batch)",
                        )?;
                    }
                    self.launch_loop_workspace_entry(stream, b_count, bb.d_b_hc.ptr)?;
                    force_refresh_attn = true;
                }
                if step.is_core_pass1 {
                    let core_i = l_idx - crate::qwen38_loop_adapter::Q38_LOOP_CORE_START;
                    self.launch_loop_mixer(stream, core_i, b_count, bb.d_b_hc.ptr)?;
                    force_refresh_attn = true;
                }
            }

            let active_lora = if loop_on {
                let adapter = self.loop_adapter.as_ref().unwrap();
                if step.is_core_pass1 {
                    Some(
                        &adapter.core_loras
                            [l_idx - crate::qwen38_loop_adapter::Q38_LOOP_CORE_START],
                    )
                } else {
                    step.coda_idx.map(|c| &adapter.coda_loras[c])
                }
            } else {
                None
            };

            if !step.is_core_pass1 {
                if let Some(ple) = &layer.ple {
                    if bb.alias_wide {
                        if !wide_ple_inline && self.engram_gpu.is_some() {
                            unsafe {
                                check_cu(
                                    (self.ctx.api.cuStreamWaitEvent)(
                                        stream,
                                        self.ple_ready_event,
                                        0,
                                    ),
                                    "cuStreamWaitEvent(ple_ready batch)",
                                )?;
                            }
                        }
                        let sub_cap = bb.wide_ple_sub_cap();
                        let wp = self.wide_prefill.as_ref().unwrap();
                        let mut sub_pos_p = wp.sub_pos.ptr;
                        unsafe {
                            check_cu(
                                (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                    sub_pos_p,
                                    self.d_pos.ptr,
                                    4,
                                    stream,
                                ),
                                "init wide PLE sub_pos",
                            )?;
                        }
                        let (mut nk, mut nq, mut nc, mut cw, mut h9) = (
                            ple.norm_key.ptr,
                            ple.norm_query.ptr,
                            ple.norm_conv.ptr,
                            ple.conv_w4.ptr,
                            ple.hist9.ptr,
                        );
                        let mut next_h9 = wp.ple_history.ptr;
                        let ple_kv_ptr = bb.ple_kv_ptr();
                        for s_off in (0..b_count).step_by(sub_cap) {
                            let s_len = (b_count - s_off).min(sub_cap);
                            let s_u32 = s_len as u32;
                            let mut s_bc = s_len as i32;
                            let ple_emb_sub = if wide_ple_inline {
                                let dst = bb.ple_emb_ptr(s_len);
                                if let Some(eg) = self.engram_gpu.as_ref() {
                                    eg.launch_gather(
                                        stream,
                                        self.pdl,
                                        false,
                                        eg.d_b_trigrams.ptr + (s_off * 16) as u64,
                                        s_len,
                                        dst,
                                    )?;
                                } else if let Some((emb_host, _)) = wp.host_staging.as_ref() {
                                    unsafe {
                                        check_cu(
                                            (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                                dst,
                                                emb_host.host_ptr.add(s_off * Q38_D * 4).cast(),
                                                s_len * Q38_D * 4,
                                                stream,
                                            ),
                                            "HtoD(wide inline ple_emb)",
                                        )?;
                                    }
                                }
                                dst
                            } else {
                                bb.ple_emb_ptr(b_count) + (s_off * Q38_D * 4) as u64
                            };
                            if b_count >= prefill::WEIGHT_TILE_MIN_ROWS {
                                let xp_ple = self.pack_prefill_input_to(
                                    stream,
                                    ple_emb_sub,
                                    bb.ple_emb_pack_ptr(),
                                    s_len * Q38_D,
                                    0,
                                    0,
                                )?;
                                self.project_packed(
                                    stream,
                                    bb,
                                    ple.kv_proj.planes(),
                                    xp_ple,
                                    ple_kv_ptr,
                                    (Q38_HC_D + Q38_D, Q38_D, s_len),
                                    false,
                                )?;
                            } else {
                                self.launch_dense_projection(
                                    stream,
                                    &ple.kv_proj,
                                    ple_emb_sub,
                                    ple_kv_ptr,
                                    s_len,
                                )?;
                            }
                            let mut hc_sub = bb.d_b_hc.ptr + (s_off * Q38_HC_D * 4) as u64;
                            let mut kv_b = ple_kv_ptr;
                            if let Some(gk) = self.fns.gdn_wy.as_ref() {
                                let slab_bytes = ((sub_cap * Q38_HC_D * 4 + 255) & !255) as u64;
                                let mut gv_tmp = bb.ple_gv_tmp_ptr(s_len);
                                let mut gvn_tmp = gv_tmp + slab_bytes;
                                let mut p_prep = kargs![hc_sub, kv_b, nk, nq, nc, gv_tmp, gvn_tmp];
                                self.launch_kern(
                                    stream,
                                    gk.ple_prep_wide,
                                    (4, s_u32),
                                    256,
                                    &mut p_prep,
                                    "q38_ple_prep_wide",
                                )?;
                                let mut p_conv = kargs![
                                    hc_sub, gv_tmp, gvn_tmp, cw, h9, next_h9, sub_pos_p, s_bc
                                ];
                                self.launch_kern(
                                    stream,
                                    gk.ple_conv_wide,
                                    (40, s_u32.div_ceil(8)),
                                    256,
                                    &mut p_conv,
                                    "q38_ple_conv_wide",
                                )?;
                                unsafe {
                                    check_cu(
                                        (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                            h9,
                                            next_h9,
                                            9 * Q38_HC_D * 4,
                                            stream,
                                        ),
                                        "update wide PLE conv history",
                                    )?;
                                }
                            } else {
                                let mut p_ple =
                                    kargs![hc_sub, kv_b, nk, nq, nc, cw, h9, sub_pos_p, s_bc];
                                self.launch_kern(
                                    stream,
                                    self.fns.ple_inject_seq_b,
                                    (4, 1),
                                    256,
                                    &mut p_ple,
                                    "q38_ple_inject_seq_b",
                                )?;
                            }
                            if s_off + s_len < b_count {
                                let mut p_add = kargs![sub_pos_p, s_bc];
                                self.launch_kern(
                                    stream,
                                    self.fns.add_pos,
                                    (1, 1),
                                    1,
                                    &mut p_add,
                                    "q38_add_pos",
                                )?;
                            }
                        }
                    } else {
                        let ple_emb = bb.ple_emb_ptr(b_count);
                        if self.engram_gpu.is_some() {
                            unsafe {
                                check_cu(
                                    (self.ctx.api.cuStreamWaitEvent)(
                                        stream,
                                        self.ple_ready_event,
                                        0,
                                    ),
                                    "cuStreamWaitEvent(ple_ready batch)",
                                )?;
                            }
                        }
                        let ple_kv_ptr = bb.ple_kv_ptr();
                        self.launch_dense_projection(
                            stream,
                            &ple.kv_proj,
                            ple_emb,
                            ple_kv_ptr,
                            b_count,
                        )?;
                        let (mut hc_io, mut kv_b) = (bb.d_b_hc.ptr, ple_kv_ptr);
                        let (mut nk, mut nq, mut nc, mut cw, mut h9, mut pos_p) = (
                            ple.norm_key.ptr,
                            ple.norm_query.ptr,
                            ple.norm_conv.ptr,
                            ple.conv_w4.ptr,
                            ple.hist9.ptr,
                            self.d_pos.ptr,
                        );
                        if is_small_verify {
                            let mut p_ckpt: CUdeviceptr = ckpt
                                .filter(|_| b_count >= 2)
                                .map(|c| c.ple_hist9_rows.dev_ptr())
                                .unwrap_or(0);
                            let mut p_ple =
                                kargs![hc_io, kv_b, nk, nq, nc, cw, h9, p_ckpt, pos_p, bc];
                            self.launch_kern(
                                stream,
                                self.fns.ple_inject_ckpt_b8,
                                (4, 1),
                                256,
                                &mut p_ple,
                                "q38_ple_inject_ckpt_b8",
                            )?;
                        } else {
                            let mut p_ple = kargs![hc_io, kv_b, nk, nq, nc, cw, h9, pos_p, bc];
                            self.launch_kern(
                                stream,
                                self.fns.ple_inject_seq_b,
                                (4, 1),
                                256,
                                &mut p_ple,
                                "q38_ple_inject_seq_b",
                            )?;
                        }
                    }
                }
            }

            let refresh_attn = step.step_idx == 0
                || (!step.is_core_pass1 && layer.ple.is_some())
                || force_refresh_attn;
            self.launch_hc_pre_batch(
                stream,
                &layer.attn_hc,
                bb,
                b_count,
                refresh_attn,
                hc_prepacked && !refresh_attn,
                active_lora.is_some(),
                !Self::use_mxfp8_dense_prefill(),
            )?;

            match &layer.attn {
                AttentionBranchGpu::Gdn {
                    in_all,
                    out_proj,
                    conv_w4,
                    a_log,
                    dt_bias,
                    norm_w,
                    conv_hist3,
                    state_f32,
                } => {
                    let (conv_hist3, state_f32) = if step.is_core_pass1 {
                        let core_i = l_idx - crate::qwen38_loop_adapter::Q38_LOOP_CORE_START;
                        let p1g = self.loop_adapter.as_ref().unwrap().pass1_gdn[core_i]
                            .as_ref()
                            .unwrap();
                        (&p1g.conv_hist3, &p1g.state_f32)
                    } else {
                        (conv_hist3, state_f32)
                    };
                    let gdn_idx = if step.is_core_pass1 {
                        let i = gdn_p1_idx;
                        gdn_p1_idx += 1;
                        i
                    } else {
                        let i = gdn_p0_idx;
                        gdn_p0_idx += 1;
                        i
                    };
                    if bb.alias_wide {
                        let sub_cap = bb.wide_gdn_sub_cap();
                        let gin_ptr = bb.gdn_in_ptr();
                        let qkv_c_base = bb.qkv_conv_ptr(sub_cap);
                        let next_ch3 = self.wide_prefill.as_ref().unwrap().conv_history.ptr;
                        let use_wy_cfg =
                            !std::env::var("LEANSONIC_NO_GDN_WY").is_ok_and(|v| v == "1");
                        for s_off in (0..b_count).step_by(sub_cap) {
                            let s_len = (b_count - s_off).min(sub_cap);
                            let s_u32 = s_len as u32;
                            let mut s_bc = s_len as i32;
                            if b_count >= prefill::I8_TILE_MIN_ROWS && self.fns.gdn_wy.is_some() {
                                // `Q, K, V, Z` (`16,384` rows) in `581.8 TOP/s` Block-32 `INT8`;
                                // `B[48], A[48]` recurrence decay/beta gates (`96` rows) in FP16!
                                let (w, sc, bi) = in_all.planes();
                                let bits: u64 = if bi == 0 { 8 } else { 4 };
                                let elem_off = (16_384 * Q38_D) as u64;
                                let xp_in =
                                    bb.packed_mixed_ptr(b_count) + (s_off * Q38_D * 2) as u64;
                                let x_in_q = if Self::use_mxfp8_dense_prefill() {
                                    self.quant_prefill_i8_to(
                                        stream,
                                        0,
                                        xp_in,
                                        s_len,
                                        Q38_D,
                                        (s_len + 3) & !3,
                                        bb.mixed_i8_base_ptr(),
                                    )?
                                } else {
                                    bb.mixed_i8_slice_ptrs(s_off)
                                };
                                self.project_packed_i8_strided(
                                    stream,
                                    bb,
                                    (w, sc, bi),
                                    x_in_q,
                                    gin_ptr,
                                    (16_384, Q38_D, s_len),
                                    16_480,
                                )?;
                                self.project_packed_strided(
                                    stream,
                                    bb,
                                    (
                                        w + elem_off * bits / 8,
                                        sc + elem_off / 32 * 2,
                                        if bi == 0 { 0 } else { bi + elem_off / 32 * 2 },
                                    ),
                                    xp_in,
                                    gin_ptr + (16_384 * 4) as u64,
                                    (96, Q38_D, s_len),
                                    16_480,
                                    false,
                                )?;
                            } else if b_count >= prefill::WEIGHT_TILE_MIN_ROWS {
                                let xp_in =
                                    bb.packed_mixed_ptr(b_count) + (s_off * Q38_D * 2) as u64;
                                self.project_packed(
                                    stream,
                                    bb,
                                    in_all.planes(),
                                    xp_in,
                                    gin_ptr,
                                    (16_480, Q38_D, s_len),
                                    false,
                                )?;
                            } else {
                                self.launch_dense_projection(
                                    stream,
                                    in_all,
                                    bb.mixed_ptr(b_count) + (s_off * Q38_D * 4) as u64,
                                    gin_ptr,
                                    s_len,
                                )?;
                            }
                            if let Some(loras) = active_lora {
                                self.launch_loop_gdn_in_loras(
                                    stream,
                                    loras,
                                    bb.mixed_ptr(b_count) + (s_off * Q38_D * 4) as u64,
                                    gin_ptr,
                                    s_len,
                                )?;
                            }
                            let (mut gin, mut cw, mut ch3, mut qkv_c, mut next) =
                                (gin_ptr, conv_w4.ptr, conv_hist3.ptr, qkv_c_base, next_ch3);
                            let mut args = kargs![gin, cw, ch3, qkv_c, next, s_bc];
                            self.launch_kern(
                                stream,
                                self.fns.wide_conv.unwrap(),
                                (40, s_u32.div_ceil(8)),
                                256,
                                &mut args,
                                "q38_gdn_conv_silu_wide",
                            )?;
                            unsafe {
                                check_cu(
                                    (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                        ch3,
                                        next,
                                        3 * Q38_HC_D * 4,
                                        stream,
                                    ),
                                    "update wide GDN convolution history",
                                )?;
                            }
                            let use_wy = use_wy_cfg && s_len >= 16;
                            let launched_wy =
                                if let Some(gk) = self.fns.gdn_wy.as_ref().filter(|_| use_wy) {
                                    self.launch_gdn_wy_prefill(
                                        stream, gk, bb, s_len, gin_ptr, qkv_c_base, a_log, dt_bias,
                                        norm_w, state_f32,
                                    )?
                                } else {
                                    false
                                };
                            let mut gout = bb.gdn_out_ptr(s_len, launched_wy);
                            if !launched_wy {
                                let (mut al, mut dtb, mut nw, mut sig_gate, mut st_p) = (
                                    a_log.ptr,
                                    dt_bias.ptr,
                                    norm_w.ptr,
                                    self.use_gdn_sigmoid_gate,
                                    state_f32.ptr,
                                );
                                let mut p_rec =
                                    kargs![qkv_c, gin, al, dtb, nw, sig_gate, s_bc, st_p, gout];
                                self.launch_kern(
                                    stream,
                                    self.fns.gdn_recurrent_step_seq_b,
                                    (48, 1),
                                    128,
                                    &mut p_rec,
                                    "q38_gdn_recurrent_step_seq_b",
                                )?;
                            }
                            let out_dst = bb.branch_out_ptr(b_count) + (s_off * Q38_D * 4) as u64;
                            if b_count >= prefill::I8_TILE_MIN_ROWS
                                && self.fns.gdn_wy.is_some()
                                && !std::env::var("LEANSONIC_NO_GDNOUT_I8").is_ok_and(|v| v == "1")
                            {
                                let gout_i8 = self.quant_prefill_i8_to(
                                    stream,
                                    gout,
                                    0,
                                    s_len,
                                    6_144,
                                    (s_len + 3) & !3,
                                    bb.work_base_ptr(),
                                )?;
                                self.project_packed_i8(
                                    stream,
                                    bb,
                                    out_proj.planes(),
                                    gout_i8,
                                    out_dst,
                                    (Q38_D, 6_144, s_len),
                                )?;
                            } else if b_count >= prefill::WEIGHT_TILE_MIN_ROWS {
                                let xp_out =
                                    self.pack_prefill_input(stream, bb, gout, s_len * 6_144, 0, 0)?;
                                self.project_packed(
                                    stream,
                                    bb,
                                    out_proj.planes(),
                                    xp_out,
                                    out_dst,
                                    (Q38_D, 6_144, s_len),
                                    false,
                                )?;
                            } else {
                                self.launch_dense_projection(
                                    stream, out_proj, gout, out_dst, s_len,
                                )?;
                            }
                            if let Some(l) = active_lora.and_then(|al| al.gdn_out_proj.as_ref()) {
                                self.launch_loop_lora_add(
                                    stream,
                                    l,
                                    gout,
                                    6_144,
                                    out_dst,
                                    Q38_D as i32,
                                    0,
                                    s_len,
                                    0,
                                    0,
                                    0,
                                )?;
                            }
                        }
                    } else {
                        let gin_ptr = bb.gdn_in_ptr();
                        self.launch_dense_projection(
                            stream,
                            in_all,
                            bb.mixed_ptr(b_count),
                            gin_ptr,
                            b_count,
                        )?;
                        if let Some(loras) = active_lora {
                            self.launch_loop_gdn_in_loras(
                                stream,
                                loras,
                                bb.mixed_ptr(b_count),
                                gin_ptr,
                                b_count,
                            )?;
                        }
                        let (mut gin, mut cw, mut ch3, mut qkv_c) = (
                            gin_ptr,
                            conv_w4.ptr,
                            conv_hist3.ptr,
                            bb.qkv_conv_ptr(b_count),
                        );
                        let (mut al, mut dtb, mut nw, mut sig_gate, mut st_p) = (
                            a_log.ptr,
                            dt_bias.ptr,
                            norm_w.ptr,
                            self.use_gdn_sigmoid_gate,
                            state_f32.ptr,
                        );
                        let gdn_out_dev_ptr = if is_small_verify {
                            let mut gout = bb.gdn_out_ptr(b_count, false);
                            let use_replay_ssm = self.replay_ssm && b_count >= 2 && ckpt.is_some();
                            let (mut c_ckpt, mut rep_ckpt) =
                                if let Some(c) = ckpt.filter(|_| b_count >= 2) {
                                    if !self.replay_ssm {
                                        unsafe {
                                            c.gdn_state_snap[gdn_idx].copy_from_dev_async(
                                                &self.ctx,
                                                state_f32.ptr,
                                                state_f32.byte_len,
                                                stream,
                                                "snapshot verify gdn.state_f32",
                                            )?;
                                        }
                                    }
                                    (
                                        c.gdn_conv_rows[gdn_idx].dev_ptr(),
                                        c.gdn_replay_rows[gdn_idx].dev_ptr(),
                                    )
                                } else {
                                    (0, 0)
                                };
                            let mut p_conv = kargs![gin, cw, ch3, c_ckpt, qkv_c, bc];
                            self.launch_kern(
                                stream,
                                self.fns.gdn_conv_silu_ckpt_b8,
                                (40, 1),
                                256,
                                &mut p_conv,
                                "q38_gdn_conv_silu_ckpt_b8",
                            )?;
                            let mut p_rec =
                                kargs![qkv_c, gin, al, dtb, nw, sig_gate, bc, st_p, rep_ckpt, gout];
                            if let Some(gk) = &self.fns.gdn_wy {
                                let (rec_fn, rec_name) = if use_replay_ssm {
                                    (
                                        gk.step_replay_ssm_r32,
                                        "q38_gdn_recurrent_step_replay_ssm_b8_r32",
                                    )
                                } else {
                                    (gk.step_ckpt_r32, "q38_gdn_recurrent_step_ckpt_b8_r32")
                                };
                                self.launch_kern(
                                    stream,
                                    rec_fn,
                                    (48, 1),
                                    512,
                                    &mut p_rec,
                                    rec_name,
                                )?;
                            } else {
                                let mut zero_ckpt = 0u64;
                                let mut p_rec_legacy = kargs![
                                    qkv_c, gin, al, dtb, nw, sig_gate, bc, st_p, zero_ckpt, gout
                                ];
                                self.launch_kern(
                                    stream,
                                    self.fns.gdn_recurrent_step_ckpt_b8,
                                    (48, 1),
                                    128,
                                    &mut p_rec_legacy,
                                    "q38_gdn_recurrent_step_ckpt_b8",
                                )?;
                            }
                            gout
                        } else {
                            let mut p_conv = kargs![gin, cw, ch3, qkv_c, bc];
                            self.launch_kern(
                                stream,
                                self.fns.gdn_conv_silu_seq_b,
                                (40, 1),
                                256,
                                &mut p_conv,
                                "q38_gdn_conv_silu_seq_b",
                            )?;
                            let use_wy = b_count >= 16
                                && !std::env::var("LEANSONIC_NO_GDN_WY").is_ok_and(|v| v == "1");
                            let launched_wy =
                                if let Some(gk) = self.fns.gdn_wy.as_ref().filter(|_| use_wy) {
                                    self.launch_gdn_wy_prefill(
                                        stream, gk, bb, b_count, gin_ptr, qkv_c, a_log, dt_bias,
                                        norm_w, state_f32,
                                    )?
                                } else {
                                    false
                                };
                            let mut gout = bb.gdn_out_ptr(b_count, launched_wy);
                            if !launched_wy {
                                let mut p_rec =
                                    kargs![qkv_c, gin, al, dtb, nw, sig_gate, bc, st_p, gout];
                                self.launch_kern(
                                    stream,
                                    self.fns.gdn_recurrent_step_seq_b,
                                    (48, 1),
                                    128,
                                    &mut p_rec,
                                    "q38_gdn_recurrent_step_seq_b",
                                )?;
                            }
                            gout
                        };
                        self.launch_dense_projection(
                            stream,
                            out_proj,
                            gdn_out_dev_ptr,
                            bb.branch_out_ptr(b_count),
                            b_count,
                        )?;
                        if let Some(l) = active_lora.and_then(|al| al.gdn_out_proj.as_ref()) {
                            self.launch_loop_lora_add(
                                stream,
                                l,
                                gdn_out_dev_ptr,
                                6_144,
                                bb.branch_out_ptr(b_count),
                                Q38_D as i32,
                                0,
                                b_count,
                                0,
                                0,
                                0,
                            )?;
                        }
                    }
                }
                AttentionBranchGpu::Qsa {
                    qkv_idx,
                    o_proj,
                    q_norm_w,
                    k_norm_w,
                    idx_q_norm_w,
                    idx_k_norm_w,
                    k_cache_fp16,
                    v_cache_fp16,
                    k_scales_f16,
                    v_scales_f16,
                    idx_raw_k_cache,
                    idx_block_k_cache,
                } => {
                    let (
                        k_cache_fp16,
                        v_cache_fp16,
                        k_scales_f16,
                        v_scales_f16,
                        idx_raw_k_cache,
                        idx_block_k_cache,
                    ) = if step.is_core_pass1 {
                        let core_i = l_idx - crate::qwen38_loop_adapter::Q38_LOOP_CORE_START;
                        let p1q = self.loop_adapter.as_ref().unwrap().pass1_qsa[core_i]
                            .as_ref()
                            .unwrap();
                        (
                            &p1q.k_cache_fp16,
                            &p1q.v_cache_fp16,
                            &p1q.k_scales_f16,
                            &p1q.v_scales_f16,
                            &p1q.idx_raw_k_cache,
                            &p1q.idx_block_k_cache,
                        )
                    } else {
                        (
                            k_cache_fp16,
                            v_cache_fp16,
                            k_scales_f16,
                            v_scales_f16,
                            idx_raw_k_cache,
                            idx_block_k_cache,
                        )
                    };
                    if bb.alias_wide {
                        let sub_cap = bb.wide_sub_cap();
                        let mut sub_pos_p = self.wide_prefill.as_ref().unwrap().sub_pos.ptr;
                        unsafe {
                            check_cu(
                                (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                    sub_pos_p,
                                    self.d_pos.ptr,
                                    4,
                                    stream,
                                ),
                                "init wide QSA sub_pos",
                            )?;
                        }
                        let qsa_proj_ptr = bb.gdn_in_ptr();
                        for s_off in (0..b_count).step_by(sub_cap) {
                            let s_len = (b_count - s_off).min(sub_cap);
                            let s_u32 = s_len as u32;
                            if b_count >= prefill::I8_TILE_MIN_ROWS
                                && self.fns.gdn_wy.is_some()
                                && !std::env::var("LEANSONIC_NO_QSA_I8").is_ok_and(|v| v == "1")
                            {
                                // `Q + Q_gate + K + V` (`13,312` rows) in Group-64 `INT8`;
                                // `idx_q + idx_k` (`640` rows) in FP16 for exact sparse block selection!
                                let (w, sc, bi) = qkv_idx.planes();
                                let bits: u64 = if bi == 0 { 8 } else { 4 };
                                let elem_off = (13_312 * Q38_D) as u64;
                                let xp_in =
                                    bb.packed_mixed_ptr(b_count) + (s_off * Q38_D * 2) as u64;
                                let x_in_q = if Self::use_mxfp8_dense_prefill() {
                                    self.quant_prefill_i8_to(
                                        stream,
                                        0,
                                        xp_in,
                                        s_len,
                                        Q38_D,
                                        (s_len + 3) & !3,
                                        bb.mixed_i8_base_ptr(),
                                    )?
                                } else {
                                    bb.mixed_i8_slice_ptrs(s_off)
                                };
                                self.project_packed_i8_strided(
                                    stream,
                                    bb,
                                    (w, sc, bi),
                                    x_in_q,
                                    qsa_proj_ptr,
                                    (13_312, Q38_D, s_len),
                                    13_952,
                                )?;
                                self.project_packed_strided(
                                    stream,
                                    bb,
                                    (
                                        w + elem_off * bits / 8,
                                        sc + elem_off / 32 * 2,
                                        if bi == 0 { 0 } else { bi + elem_off / 32 * 2 },
                                    ),
                                    xp_in,
                                    qsa_proj_ptr + (13_312 * 4) as u64,
                                    (640, Q38_D, s_len),
                                    13_952,
                                    false,
                                )?;
                            } else if b_count >= prefill::WEIGHT_TILE_MIN_ROWS {
                                let xp_in =
                                    bb.packed_mixed_ptr(b_count) + (s_off * Q38_D * 2) as u64;
                                self.project_packed(
                                    stream,
                                    bb,
                                    qkv_idx.planes(),
                                    xp_in,
                                    qsa_proj_ptr,
                                    (13_952, Q38_D, s_len),
                                    false,
                                )?;
                            } else {
                                self.launch_dense_projection(
                                    stream,
                                    qkv_idx,
                                    bb.mixed_ptr(b_count) + (s_off * Q38_D * 4) as u64,
                                    qsa_proj_ptr,
                                    s_len,
                                )?;
                            }
                            if let Some(loras) = active_lora {
                                self.launch_loop_qsa_in_loras(
                                    stream,
                                    loras,
                                    bb.mixed_ptr(b_count) + (s_off * Q38_D * 4) as u64,
                                    qsa_proj_ptr,
                                    s_len,
                                )?;
                            }
                            let cur_pos_orig = self.host_pos + s_off;
                            let eff_pos_base = if let Some(ref bkv) = self.basin_kv {
                                let w_target = bkv.borrow().cfg.working_set;
                                let ep = cur_pos_orig.min(w_target);
                                let ep_i32 = ep as i32;
                                unsafe {
                                    check_cu(
                                        (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                            sub_pos_p,
                                            (&ep_i32 as *const i32).cast(),
                                            4,
                                            stream,
                                        ),
                                        "HtoD(wide QSA basin sub_pos)",
                                    )?;
                                }
                                ep
                            } else {
                                cur_pos_orig
                            };
                            if let Some(qk) = &self.fns.qsa_fast {
                                self.launch_qsa_batch_fast(
                                    stream,
                                    qk,
                                    bb,
                                    l_idx,
                                    s_len,
                                    sub_pos_p,
                                    eff_pos_base,
                                    cur_pos_orig,
                                    true,
                                    q_norm_w,
                                    k_norm_w,
                                    idx_q_norm_w,
                                    idx_k_norm_w,
                                    k_cache_fp16,
                                    v_cache_fp16,
                                    k_scales_f16.as_ref(),
                                    v_scales_f16.as_ref(),
                                    idx_raw_k_cache,
                                    idx_block_k_cache,
                                )?;
                            } else {
                                let (mut qp, mut qnw, mut knw, mut iqnw, mut invf, mut pos_p) = (
                                    qsa_proj_ptr,
                                    q_norm_w.ptr,
                                    k_norm_w.ptr,
                                    idx_q_norm_w.ptr,
                                    self.inv_freq32.ptr,
                                    sub_pos_p,
                                );
                                let (mut qrot, mut qgate, mut iq, mut sc_b, mut mask_b) =
                                    bb.qsa_ptrs(s_len);
                                let (mut kc, mut vc, mut irk) =
                                    (k_cache_fp16.ptr, v_cache_fp16.ptr, idx_raw_k_cache.ptr);
                                let mut p_prep = kargs![
                                    qp, qnw, knw, iqnw, invf, pos_p, qrot, qgate, kc, vc, iq, irk
                                ];
                                self.launch_kern(
                                    stream,
                                    self.fns.qsa_prep_batch,
                                    (31, s_u32),
                                    256,
                                    &mut p_prep,
                                    "q38_qsa_prep_batch",
                                )?;
                                let (mut iknw, mut ibk) = (idx_k_norm_w.ptr, idx_block_k_cache.ptr);
                                let mut p_blk = kargs![irk, iknw, invf, pos_p, ibk];
                                self.launch_kern(
                                    stream,
                                    self.fns.qsa_build_blocks_batch,
                                    (s_u32, 1),
                                    128,
                                    &mut p_blk,
                                    "q38_qsa_build_blocks_batch",
                                )?;
                                let max_seq_in_chunk = self.host_pos + s_off + s_len;
                                let max_blocks = (max_seq_in_chunk / 4) as u32;
                                let mut mstride = bb.mask_stride as i32;
                                if max_blocks > 512 {
                                    let grid_sb = max_blocks.div_ceil(8);
                                    let mut p_sc = kargs![iq, ibk, pos_p, mstride, sc_b];
                                    let mut p_sel = kargs![sc_b, pos_p, mstride, mask_b];
                                    self.launch_kern(
                                        stream,
                                        self.fns.qsa_score_blocks_batch,
                                        (grid_sb, s_u32),
                                        256,
                                        &mut p_sc,
                                        "q38_qsa_score_blocks_batch",
                                    )?;
                                    self.launch_kern(
                                        stream,
                                        self.fns.qsa_select_top512_batch,
                                        (1, s_u32),
                                        256,
                                        &mut p_sel,
                                        "q38_qsa_select_top512_batch",
                                    )?;
                                }
                                let mut aout = bb.qsa_out_ptr();
                                let mut p_attn =
                                    kargs![qrot, qgate, kc, vc, mask_b, pos_p, mstride, aout];
                                self.launch_kern(
                                    stream,
                                    self.fns.qsa_attn_batch,
                                    (24, s_u32),
                                    256,
                                    &mut p_attn,
                                    "q38_qsa_attn_batch",
                                )?;
                            }
                            let aout_ptr = bb.qsa_out_ptr();
                            let out_dst = bb.branch_out_ptr(b_count) + (s_off * Q38_D * 4) as u64;
                            if b_count >= prefill::I8_TILE_MIN_ROWS
                                && self.fns.gdn_wy.is_some()
                                && !std::env::var("LEANSONIC_NO_OPROJ_I8").is_ok_and(|v| v == "1")
                            {
                                let aout_i8 = self.quant_prefill_i8_to(
                                    stream,
                                    aout_ptr,
                                    0,
                                    s_len,
                                    6_144,
                                    (s_len + 3) & !3,
                                    bb.work_base_ptr(),
                                )?;
                                self.project_packed_i8(
                                    stream,
                                    bb,
                                    o_proj.planes(),
                                    aout_i8,
                                    out_dst,
                                    (Q38_D, 6_144, s_len),
                                )?;
                            } else if b_count >= prefill::WEIGHT_TILE_MIN_ROWS {
                                let xp_o = self.pack_prefill_input(
                                    stream,
                                    bb,
                                    aout_ptr,
                                    s_len * 6_144,
                                    0,
                                    0,
                                )?;
                                self.project_packed(
                                    stream,
                                    bb,
                                    o_proj.planes(),
                                    xp_o,
                                    out_dst,
                                    (Q38_D, 6_144, s_len),
                                    false,
                                )?;
                            } else {
                                self.launch_dense_projection(
                                    stream, o_proj, aout_ptr, out_dst, s_len,
                                )?;
                            }
                            if let Some(l) = active_lora.and_then(|al| al.qsa_o.as_ref()) {
                                self.launch_loop_lora_add(
                                    stream,
                                    l,
                                    aout_ptr,
                                    6_144,
                                    out_dst,
                                    Q38_D as i32,
                                    0,
                                    s_len,
                                    0,
                                    0,
                                    0,
                                )?;
                            }
                            if s_off + s_len < b_count {
                                let mut s_bc = s_len as i32;
                                let mut p_add = kargs![sub_pos_p, s_bc];
                                self.launch_kern(
                                    stream,
                                    self.fns.add_pos,
                                    (1, 1),
                                    1,
                                    &mut p_add,
                                    "q38_add_pos",
                                )?;
                            }
                        }
                    } else {
                        let qsa_proj_ptr = bb.gdn_in_ptr();
                        self.launch_dense_projection(
                            stream,
                            qkv_idx,
                            bb.mixed_ptr(b_count),
                            qsa_proj_ptr,
                            b_count,
                        )?;
                        if let Some(loras) = active_lora {
                            self.launch_loop_qsa_in_loras(
                                stream,
                                loras,
                                bb.mixed_ptr(b_count),
                                qsa_proj_ptr,
                                b_count,
                            )?;
                        }
                        let is_prefill_tail = ckpt.is_none();
                        let (qsa_pos_dev, eff_pos_base) = if let Some(ref bkv) = self.basin_kv {
                            let ep = if is_prefill_tail {
                                let w_target = bkv.borrow().cfg.working_set;
                                let ep = self.host_pos.min(w_target);
                                let ep_i32 = ep as i32;
                                unsafe {
                                    check_cu(
                                        (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                            self.d_global_pos.ptr,
                                            (&ep_i32 as *const i32).cast(),
                                            4,
                                            stream,
                                        ),
                                        "HtoD(QSA basin tail pos)",
                                    )?;
                                }
                                ep
                            } else {
                                bkv.borrow().global_eff_pos
                            };
                            (self.d_global_pos.ptr, ep)
                        } else {
                            (self.d_pos.ptr, self.host_pos)
                        };
                        if let Some(qk) = &self.fns.qsa_fast {
                            self.launch_qsa_batch_fast(
                                stream,
                                qk,
                                bb,
                                l_idx,
                                b_count,
                                qsa_pos_dev,
                                eff_pos_base,
                                self.host_pos,
                                is_prefill_tail,
                                q_norm_w,
                                k_norm_w,
                                idx_q_norm_w,
                                idx_k_norm_w,
                                k_cache_fp16,
                                v_cache_fp16,
                                k_scales_f16.as_ref(),
                                v_scales_f16.as_ref(),
                                idx_raw_k_cache,
                                idx_block_k_cache,
                            )?;
                        } else {
                            let (mut qp, mut qnw, mut knw, mut iqnw, mut invf, mut pos_p) = (
                                qsa_proj_ptr,
                                q_norm_w.ptr,
                                k_norm_w.ptr,
                                idx_q_norm_w.ptr,
                                self.inv_freq32.ptr,
                                self.d_pos.ptr,
                            );
                            let (mut qrot, mut qgate, mut kc, mut vc, mut iq, mut irk) = (
                                bb.d_b_q_rot.ptr,
                                bb.d_b_q_gate.ptr,
                                k_cache_fp16.ptr,
                                v_cache_fp16.ptr,
                                bb.d_b_idx_q.ptr,
                                idx_raw_k_cache.ptr,
                            );
                            let mut p_prep = kargs![
                                qp, qnw, knw, iqnw, invf, pos_p, qrot, qgate, kc, vc, iq, irk
                            ];
                            self.launch_kern(
                                stream,
                                self.fns.qsa_prep_batch,
                                (31, b_u32),
                                256,
                                &mut p_prep,
                                "q38_qsa_prep_batch",
                            )?;

                            let (mut iknw, mut ibk) = (idx_k_norm_w.ptr, idx_block_k_cache.ptr);
                            let mut p_blk = kargs![irk, iknw, invf, pos_p, ibk];
                            self.launch_kern(
                                stream,
                                self.fns.qsa_build_blocks_batch,
                                (b_u32, 1),
                                128,
                                &mut p_blk,
                                "q38_qsa_build_blocks_batch",
                            )?;

                            let max_seq_in_chunk = self.host_pos + b_count;
                            let max_blocks = (max_seq_in_chunk / 4) as u32;
                            let mut mstride = bb.mask_stride as i32;
                            let (mut sc_b, mut mask_b) =
                                (bb.d_b_qsa_scores.ptr, bb.d_b_qsa_mask.ptr);
                            if max_blocks > 512 {
                                let grid_sb = max_blocks.div_ceil(8);
                                let mut p_sc = kargs![iq, ibk, pos_p, mstride, sc_b];
                                let mut p_sel = kargs![sc_b, pos_p, mstride, mask_b];
                                self.launch_kern(
                                    stream,
                                    self.fns.qsa_score_blocks_batch,
                                    (grid_sb, b_u32),
                                    256,
                                    &mut p_sc,
                                    "q38_qsa_score_blocks_batch",
                                )?;
                                self.launch_kern(
                                    stream,
                                    self.fns.qsa_select_top512_batch,
                                    (1, b_u32),
                                    256,
                                    &mut p_sel,
                                    "q38_qsa_select_top512_batch",
                                )?;
                            }

                            let mut aout = bb.qsa_out_ptr();
                            let mut p_attn =
                                kargs![qrot, qgate, kc, vc, mask_b, pos_p, mstride, aout];
                            self.launch_kern(
                                stream,
                                self.fns.qsa_attn_batch,
                                (24, b_u32),
                                256,
                                &mut p_attn,
                                "q38_qsa_attn_batch",
                            )?;
                        }
                        self.launch_dense_projection(
                            stream,
                            o_proj,
                            bb.qsa_out_ptr(),
                            bb.branch_out_ptr(b_count),
                            b_count,
                        )?;
                        if let Some(l) = active_lora.and_then(|al| al.qsa_o.as_ref()) {
                            self.launch_loop_lora_add(
                                stream,
                                l,
                                bb.qsa_out_ptr(),
                                6_144,
                                bb.branch_out_ptr(b_count),
                                Q38_D as i32,
                                0,
                                b_count,
                                0,
                                0,
                                0,
                            )?;
                        }
                    }
                }
            }

            let mlp_packed =
                self.launch_hc_post_batch(stream, bb, b_count, Some(layer.mlp_hc.hc_norm.ptr))?;
            self.launch_hc_pre_batch(
                stream,
                &layer.mlp_hc,
                bb,
                b_count,
                false,
                mlp_packed,
                self.flist_fns.is_some() || active_lora.is_some(),
                !Self::use_mxfp8_dense_prefill() || self.flist_fns.is_none(),
            )?;

            let (mut rw, mut mx, mut rlog, mut sids, mut swts) = (
                layer.router_bf16.ptr,
                bb.mixed_ptr(b_count),
                bb.router_logits_ptr(),
                bb.d_b_sel_ids10.ptr,
                bb.d_b_sel_wts11.ptr,
            );
            if bb.alias_wide && b_count >= prefill::WEIGHT_TILE_MIN_ROWS {
                let xp = if bb.has_packed_mixed() {
                    bb.packed_mixed_ptr(b_count)
                } else {
                    self.pack_prefill_input(stream, bb, mx, b_count * Q38_D, 0, 0)?
                };
                self.project_packed(
                    stream,
                    bb,
                    (rw, 0, 0),
                    xp,
                    rlog,
                    (Q38_EXP, Q38_D, b_count),
                    false,
                )?;
            } else if let Some(tc) = self.fns.prefill_router.filter(|_| bb.alias_wide) {
                let mut args = kargs![rw, mx, rlog, bc];
                self.launch_kern(
                    stream,
                    tc,
                    (8, b_u32.div_ceil(32)),
                    128,
                    &mut args,
                    "q38_prefill_router_tc",
                )?;
            } else if b_count == 1 {
                let mut p_rt = kargs![rw, mx, rlog];
                self.launch_kern(
                    stream,
                    self.fns.bf16_router_512,
                    (64, 1),
                    256,
                    &mut p_rt,
                    "q38_bf16_router_512",
                )?;
            } else if let Some(f_b9) = self.fns.bf16_router_512_b9.filter(|_| {
                (2..=9).contains(&b_count)
                    && std::env::var("LEANSONIC_ROUTER_B9").map_or(true, |v| v != "0")
            }) {
                let mut p_rt = kargs![rw, mx, rlog, bc];
                self.launch_kern(
                    stream,
                    f_b9,
                    (64, b_u32.div_ceil(9)),
                    256,
                    &mut p_rt,
                    "q38_bf16_router_512_b9",
                )?;
            } else if let Some(f_regx) = self.fns.bf16_router_512_regx.filter(|_| {
                b_u32 >= 4 && std::env::var("LEANSONIC_ROUTER_REGX").map_or(true, |v| v != "0")
            }) {
                let mut p_rt = kargs![rw, mx, rlog, bc];
                self.launch_kern(
                    stream,
                    f_regx,
                    (4, b_u32),
                    256,
                    &mut p_rt,
                    "q38_bf16_router_512_regx",
                )?;
            } else {
                let mut p_rt = kargs![rw, mx, rlog, bc];
                self.launch_kern(
                    stream,
                    self.fns.bf16_router_512_b4,
                    (64, b_u32.div_ceil(4)),
                    256,
                    &mut p_rt,
                    "q38_bf16_router_512_b4",
                )?;
            }
            if let Some(loras) = active_lora {
                self.launch_loop_lora_add(
                    stream,
                    &loras.mlp_gate,
                    mx,
                    Q38_D as i32,
                    rlog,
                    Q38_EXP as i32,
                    0,
                    b_count,
                    0,
                    0,
                    0,
                )?;
            }
            let mut p_tk = kargs![rlog, sids, swts];
            self.launch_kern(
                stream,
                self.fns.softmax_topk10_batch,
                (1, b_u32),
                256,
                &mut p_tk,
                "q38_softmax_topk10_batch",
            )?;

            if let SwitchMlpTier::FlistVram { w13, w2 } = &layer.switch_mlp {
                self.run_flist_moe_batch(
                    stream,
                    bb,
                    layer,
                    w13,
                    w2,
                    mx,
                    sids,
                    swts,
                    bb.branch_out_ptr(b_count),
                    b_count,
                    active_lora,
                )?;
            } else {
                let (
                    [mut gw_p, mut glo_p, mut ghi_p, mut uw_p, mut ulo_p, mut uhi_p, mut dw_p, mut dlo_p, mut dhi_p],
                    z24_bases,
                ) = layer
                    .switch_mlp
                    .z24_parts()
                    .ok_or("batched MoE requires Z24 Vram/Mixed/HostPinned tiers")?;
                let mut up_bases = z24_bases.up_packed_m1;
                let mut dn_bases = z24_bases.down_packed_m1;
                let (mut sh_gu_w, mut sh_gu_sc, mut sh_gu_bi) = layer.sh_gu_gate.planes();
                let (mut sh_dw, mut sh_dsc, mut sh_dbi) = layer.sh_down.planes();
                let (mut act11, mut mout) = (bb.moe_act11_ptr(), bb.branch_out_ptr(b_count));

                if is_small_verify {
                    if let Some(gk) = self.fns.gdn_wy.as_ref().filter(|_| b_count >= 2) {
                        let (mut eoff, mut epairs, mut eact, mut dpart) = (
                            bb.d_b_exp_offsets.ptr,
                            bb.d_b_exp_pairs.ptr,
                            bb.active_experts_ptr(),
                            bb.d_b_down_part.ptr,
                        );
                        let grid_act_y = 10 * b_u32 + 1;
                        let mut p_plan = kargs![sids, bc, eoff, epairs, eact];
                        self.launch_kern(
                            stream,
                            gk.moe_build_active_b8,
                            (1, 1),
                            512,
                            &mut p_plan,
                            "q38_moe_build_active_b8",
                        )?;

                        let mut p_up = kargs![
                            gw_p, glo_p, ghi_p, uw_p, ulo_p, uhi_p, up_bases, sh_gu_w, sh_gu_sc,
                            sh_gu_bi, mx, eoff, epairs, eact, bc, swts, act11
                        ];
                        let up81_smem = (b_count.min(4) * 80 * 9 * 16) as u32;
                        self.launch_kern_smem(
                            stream,
                            gk.moe_verify_up81,
                            (80, grid_act_y),
                            512,
                            up81_smem,
                            &mut p_up,
                            "q38_moe_verify_grouped_z24_up81",
                        )?;

                        let mut p_dn = kargs![
                            dw_p, dlo_p, dhi_p, dn_bases, sh_dw, sh_dsc, sh_dbi, act11, eoff,
                            epairs, eact, swts, bc, dpart
                        ];
                        let down81_smem = (b_count.min(8) * 20 * 9 * 16) as u32;
                        self.launch_kern_smem(
                            stream,
                            gk.moe_verify_down81,
                            (40, grid_act_y),
                            256,
                            down81_smem,
                            &mut p_dn,
                            "q38_moe_verify_grouped_z24_down81",
                        )?;

                        let mut p_cmb = kargs![dpart, mout];
                        self.launch_kern(
                            stream,
                            self.fns.moe_combine11_batch,
                            (10, b_u32),
                            256,
                            &mut p_cmb,
                            "q38_moe_combine11_batch",
                        )?;
                    } else {
                        let mut p_up = kargs![
                            gw_p, glo_p, ghi_p, uw_p, ulo_p, uhi_p, up_bases, sh_gu_w, sh_gu_sc,
                            sh_gu_bi, mx, sids, swts, act11
                        ];
                        self.launch_kern(
                            stream,
                            self.fns.moe_up_swiglu11_z24_bn,
                            (160, 11 * b_u32),
                            256,
                            &mut p_up,
                            "q38_moe_up_swiglu11_z24_bn",
                        )?;

                        let mut p_dn = kargs![
                            dw_p, dlo_p, dhi_p, dn_bases, sh_dw, sh_dsc, sh_dbi, act11, sids, swts,
                            mout
                        ];
                        self.launch_kern(
                            stream,
                            self.fns.moe_down_combine11_z24_bn,
                            (80, b_u32),
                            256,
                            &mut p_dn,
                            "q38_moe_down_combine11_z24_bn",
                        )?;
                    }
                } else {
                    let (mut eoff, mut epairs) = (bb.d_b_exp_offsets.ptr, bb.d_b_exp_pairs.ptr);
                    let mut p_plan = kargs![sids, bc, eoff, epairs];
                    self.launch_kern(
                        stream,
                        if bb.alias_wide || b_count > Q38_MAX_BATCH {
                            self.fns.wide_plan.unwrap()
                        } else {
                            self.fns.moe_build_plan_b64
                        },
                        (1, 1),
                        512,
                        &mut p_plan,
                        "q38_moe_build_plan_b64",
                    )?;

                    if let Some(gk) = self.fns.gdn_wy.as_ref().filter(|_| bb.alias_wide) {
                        let mut xp_mixed =
                            if b_count >= prefill::WEIGHT_TILE_MIN_ROWS && bb.has_packed_mixed() {
                                bb.packed_mixed_ptr(b_count)
                            } else {
                                self.pack_prefill_input_to(
                                    stream,
                                    mx,
                                    bb.packed_mixed_ptr(b_count),
                                    b_count * Q38_D,
                                    0,
                                    0,
                                )?
                            };

                        // 1. Dense shared expert (`sh_gu_gate` + SwiGLU/scalar + `sh_down` -> `mout`)
                        let mut sh_gu_out = bb.sh_gu_out_ptr(b_count);
                        if b_count >= prefill::I8_TILE_MIN_ROWS {
                            let x_sh_q = if Self::use_mxfp8_dense_prefill() {
                                self.quant_prefill_i8_to(
                                    stream,
                                    0,
                                    xp_mixed,
                                    b_count,
                                    Q38_D,
                                    (b_count + 3) & !3,
                                    bb.sh_act_fp16_ptr(),
                                )?
                            } else {
                                bb.mixed_i8_slice_ptrs(0)
                            };
                            self.project_packed_i8(
                                stream,
                                bb,
                                (sh_gu_w, sh_gu_sc, sh_gu_bi),
                                x_sh_q,
                                sh_gu_out,
                                (2 * Q38_MOE_FF + 1, Q38_D, b_count),
                            )?;
                        } else {
                            self.project_packed(
                                stream,
                                bb,
                                (sh_gu_w, sh_gu_sc, sh_gu_bi),
                                xp_mixed,
                                sh_gu_out,
                                (2 * Q38_MOE_FF + 1, Q38_D, b_count),
                                false,
                            )?;
                        }
                        let mut sh_act_fp16 = bb.sh_act_fp16_ptr();
                        let mut p_sh_sw = kargs![sh_gu_out, bc, sh_act_fp16, swts];
                        self.launch_kern(
                            stream,
                            gk.moe_sh_swiglu_pack,
                            ((b_u32 * 320).div_ceil(256), 1),
                            256,
                            &mut p_sh_sw,
                            "q38_moe_sh_swiglu_pack",
                        )?;
                        if b_count >= prefill::I8_TILE_MIN_ROWS {
                            let sh_i8_pair = self.quant_prefill_i8_to(
                                stream,
                                0,
                                sh_act_fp16,
                                b_count,
                                Q38_MOE_FF,
                                (b_count + 3) & !3,
                                bb.work_base_ptr(),
                            )?;
                            self.project_packed_i8(
                                stream,
                                bb,
                                (sh_dw, sh_dsc, sh_dbi),
                                sh_i8_pair,
                                mout,
                                (Q38_D, Q38_MOE_FF, b_count),
                            )?;
                        } else {
                            self.project_packed(
                                stream,
                                bb,
                                (sh_dw, sh_dsc, sh_dbi),
                                sh_act_fp16,
                                mout,
                                (Q38_D, Q38_MOE_FF, b_count),
                                false,
                            )?;
                        }

                        // 2. Routed experts:
                        //    - Spilled (`Mixed` / `HostPinned`, Track 2 #314): split into Resident `tile64` +
                        //      single-PCIe-read `R_spill = 64` `spilled` items + VRAM staging for `cnt > 64` cold experts!
                        //    - Resident (`Vram`): `INT8 x Z24` `tile96` (`b >= 1024`) or `tile64` (`b < 1024`).
                        if let Some((mut src_ptr_table, mut hot_lo, mut hot_hi)) =
                            layer.switch_mlp.spilled_info()
                        {
                            let hybrid_ran = if let Some(cold_host_ptrs) =
                                layer.switch_mlp.spilled_host_ptrs()
                            {
                                self.try_run_hybrid_spilled_moe_i8g32(
                                    stream,
                                    bb,
                                    gk,
                                    cold_host_ptrs,
                                    b_count,
                                    xp_mixed,
                                    eoff,
                                    epairs,
                                    swts,
                                    mout,
                                    src_ptr_table,
                                    up_bases,
                                    dn_bases,
                                )?
                            } else {
                                false
                            };
                            if !hybrid_ran {
                                let n_slices: i32 = std::env::var("LEANSONIC_MOE_DOWN_SLICES")
                                    .ok()
                                    .and_then(|v| v.parse::<i32>().ok())
                                    .filter(|&n| n == 2 || n == 4)
                                    .unwrap_or(if b_count >= 2048 { 4 } else { 2 });
                                let dpart_cols = Q38_D / (n_slices as usize);
                                let (mut stage_vram_base, mut max_stage) =
                                    bb.spilled_stage_region(b_count, dpart_cols);
                                let mut max_res_tiles = (512 + (10 * b_u32).div_ceil(64))
                                    .min(bb.wide_items_cap() as u32)
                                    as i32;
                                let mut max_spilled_items = bb.wide_spilled_items_cap() as i32;
                                let mut res_tiles_ptr = bb.wide_tiles_ptr();
                                let mut spilled_items_ptr = bb.wide_spilled_items_ptr();
                                let mut override_ptrs = bb.wide_override_ptrs_ptr();
                                let mut stage_list_ptr = bb.wide_stage_list_ptr();
                                let mut counts3_ptr = bb.wide_counts3_ptr();

                                let mut p_sp_plan = kargs![
                                    eoff,
                                    src_ptr_table,
                                    hot_lo,
                                    hot_hi,
                                    max_res_tiles,
                                    max_spilled_items,
                                    max_stage,
                                    stage_vram_base,
                                    override_ptrs,
                                    res_tiles_ptr,
                                    spilled_items_ptr,
                                    stage_list_ptr,
                                    counts3_ptr
                                ];
                                self.launch_kern(
                                    stream,
                                    gk.moe_build_spilled_plan_wide,
                                    (1, 1),
                                    512,
                                    &mut p_sp_plan,
                                    "q38_moe_build_spilled_plan_wide",
                                )?;

                                if max_stage > 0 {
                                    let mut p_stg = kargs![
                                        src_ptr_table,
                                        gw_p,
                                        glo_p,
                                        ghi_p,
                                        uw_p,
                                        ulo_p,
                                        uhi_p,
                                        dw_p,
                                        dlo_p,
                                        dhi_p,
                                        stage_list_ptr,
                                        counts3_ptr,
                                        stage_vram_base
                                    ];
                                    self.launch_kern(
                                        stream,
                                        gk.moe_stage_spilled_experts,
                                        (713, max_stage as u32),
                                        256,
                                        &mut p_stg,
                                        "q38_moe_stage_spilled_experts",
                                    )?;
                                }

                                let has_res_or_stage = hot_hi > hot_lo || max_stage > 0;
                                let mut act10_fp16 = bb.moe_act11_ptr();
                                let mut ovr_gate = override_ptrs;
                                let mut ovr_up = override_ptrs + (Q38_EXP * 8) as u64;
                                let mut ovr_down = override_ptrs + (2 * Q38_EXP * 8) as u64;
                                let mut zero_u64 = 0u64;

                                if has_res_or_stage {
                                    let mut p_up_res = kargs![
                                        ovr_gate,
                                        zero_u64,
                                        zero_u64,
                                        ovr_up,
                                        zero_u64,
                                        zero_u64,
                                        up_bases,
                                        xp_mixed,
                                        res_tiles_ptr,
                                        epairs,
                                        act10_fp16
                                    ];
                                    self.launch_kern(
                                        stream,
                                        gk.moe_prefill_up_tile64,
                                        (20, max_res_tiles as u32),
                                        128,
                                        &mut p_up_res,
                                        "q38_moe_prefill_tc_z24_up_tile64",
                                    )?;
                                }

                                let mut p_up_sp = kargs![
                                    gw_p,
                                    glo_p,
                                    ghi_p,
                                    uw_p,
                                    ulo_p,
                                    uhi_p,
                                    up_bases,
                                    xp_mixed,
                                    spilled_items_ptr,
                                    counts3_ptr,
                                    epairs,
                                    act10_fp16
                                ];
                                self.launch_kern(
                                    stream,
                                    gk.moe_prefill_up_spilled,
                                    (20, max_spilled_items as u32),
                                    128,
                                    &mut p_up_sp,
                                    "q38_moe_prefill_tc_z24_up_spilled",
                                )?;

                                let mut dpart10 = bb.down_part10_ptr(b_count);
                                let mut slice_stride = dpart_cols as i32;
                                let mut slice_cols4 = slice_stride / 4;
                                let blk32_per_slice = slice_stride / 32;
                                for sl in 0..n_slices {
                                    let mut col_blk_off = sl * blk32_per_slice;
                                    let mut col4_off = sl * slice_cols4;
                                    if has_res_or_stage {
                                        let mut p_dn_res = kargs![
                                            ovr_down,
                                            zero_u64,
                                            zero_u64,
                                            dn_bases,
                                            act10_fp16,
                                            res_tiles_ptr,
                                            epairs,
                                            swts,
                                            col_blk_off,
                                            slice_stride,
                                            dpart10
                                        ];
                                        self.launch_kern(
                                            stream,
                                            gk.moe_prefill_down_tile64,
                                            (blk32_per_slice as u32, max_res_tiles as u32),
                                            128,
                                            &mut p_dn_res,
                                            "q38_moe_prefill_tc_z24_down_tile64",
                                        )?;
                                    }

                                    let mut p_dn_sp = kargs![
                                        dw_p,
                                        dlo_p,
                                        dhi_p,
                                        dn_bases,
                                        act10_fp16,
                                        spilled_items_ptr,
                                        counts3_ptr,
                                        epairs,
                                        swts,
                                        col_blk_off,
                                        slice_stride,
                                        dpart10
                                    ];
                                    self.launch_kern(
                                        stream,
                                        gk.moe_prefill_down_spilled,
                                        (blk32_per_slice as u32, max_spilled_items as u32),
                                        128,
                                        &mut p_dn_sp,
                                        "q38_moe_prefill_tc_z24_down_spilled",
                                    )?;

                                    let mut p_cmb =
                                        kargs![dpart10, swts, mout, col4_off, slice_cols4];
                                    self.launch_kern(
                                        stream,
                                        gk.moe_combine10_sh,
                                        ((slice_cols4 as u32).div_ceil(256), b_u32),
                                        256,
                                        &mut p_cmb,
                                        "q38_moe_combine10_sh_batch",
                                    )?;
                                }
                            }
                        } else {
                            let moe_i8_min_rows = std::env::var("LEANSONIC_MOE_I8_MIN_ROWS")
                                .ok()
                                .and_then(|v| v.parse::<usize>().ok())
                                .unwrap_or(1024);
                            let use_i8_tile96 = b_count >= moe_i8_min_rows
                                && b_count >= prefill::I8_TILE_MIN_ROWS
                                && !std::env::var("LEANSONIC_NO_MOE_I8").is_ok_and(|v| v == "1");
                            let mut tile_tokens: i32 = if use_i8_tile96 { 112 } else { 64 };
                            let mut tiles_ptr = bb.wide_tiles_ptr();
                            let mut max_tiles =
                                (512 + (10 * b_u32).div_ceil(tile_tokens as u32)) as i32;
                            let mut p_tiles = kargs![eoff, tile_tokens, max_tiles, tiles_ptr];
                            self.launch_kern(
                                stream,
                                gk.moe_build_tiles_wide,
                                (1, 1),
                                512,
                                &mut p_tiles,
                                "q38_moe_build_tiles_wide",
                            )?;

                            if use_i8_tile96 {
                                let (mut x_i8, mut x_sc, mut x_sc_st) = bb.mixed_i8_slice_ptrs(0);
                                let (mut act10_i8, mut act10_sc, mut dpart10) =
                                    bb.moe_routed_i8_ptrs();
                                let mut p_up = kargs![
                                    gw_p, glo_p, ghi_p, uw_p, ulo_p, uhi_p, up_bases, x_i8, x_sc,
                                    x_sc_st, tiles_ptr, epairs, act10_i8, act10_sc
                                ];
                                self.launch_kern_smem(
                                    stream,
                                    gk.moe_prefill_i8_up_tile96,
                                    (5, max_tiles as u32),
                                    512,
                                    50_944,
                                    &mut p_up,
                                    "q38_moe_prefill_i8_z24_up_tile96",
                                )?;

                                // Quarter (`640` cols = `50 MiB` FP16 inside `96 MiB` L2 at `b=4096`) or half (`1,280` cols) slices
                                let n_slices: i32 = std::env::var("LEANSONIC_MOE_DOWN_SLICES")
                                    .ok()
                                    .and_then(|v| v.parse::<i32>().ok())
                                    .filter(|&n| n == 2 || n == 4)
                                    .unwrap_or(if b_count >= 2048 { 4 } else { 2 });
                                let mut slice_stride = (Q38_D as i32) / n_slices;
                                let mut slice_cols4 = slice_stride / 4;
                                let blk128_per_slice = slice_stride / 128;
                                for sl in 0..n_slices {
                                    let mut col_blk128_off = sl * blk128_per_slice;
                                    let mut col4_off = sl * slice_cols4;
                                    let mut p_dn = kargs![
                                        dw_p,
                                        dlo_p,
                                        dhi_p,
                                        dn_bases,
                                        act10_i8,
                                        act10_sc,
                                        tiles_ptr,
                                        epairs,
                                        swts,
                                        col_blk128_off,
                                        slice_stride,
                                        dpart10
                                    ];
                                    self.launch_kern(
                                        stream,
                                        gk.moe_prefill_i8_down_tile96,
                                        (blk128_per_slice as u32, max_tiles as u32),
                                        512,
                                        &mut p_dn,
                                        "q38_moe_prefill_i8_z24_down_tile96",
                                    )?;

                                    let mut p_cmb =
                                        kargs![dpart10, swts, mout, col4_off, slice_cols4];
                                    self.launch_kern(
                                        stream,
                                        gk.moe_combine10_sh,
                                        ((slice_cols4 as u32).div_ceil(256), b_u32),
                                        256,
                                        &mut p_cmb,
                                        "q38_moe_combine10_sh_batch",
                                    )?;
                                }
                            } else {
                                let mut act10_fp16 = bb.moe_act11_ptr();
                                let mut p_up = kargs![
                                    gw_p, glo_p, ghi_p, uw_p, ulo_p, uhi_p, up_bases, xp_mixed,
                                    tiles_ptr, epairs, act10_fp16
                                ];
                                self.launch_kern(
                                    stream,
                                    gk.moe_prefill_up_tile64,
                                    (20, max_tiles as u32),
                                    128,
                                    &mut p_up,
                                    "q38_moe_prefill_tc_z24_up_tile64",
                                )?;

                                let mut dpart10 = bb.down_part10_ptr(b_count);
                                let mut half_stride = (Q38_D / 2) as i32;
                                let mut half_cols4 = (Q38_D / 8) as i32;
                                for half in 0..2i32 {
                                    let mut col_blk_off = half * 40;
                                    let mut col4_off = half * half_cols4;
                                    let mut p_dn = kargs![
                                        dw_p,
                                        dlo_p,
                                        dhi_p,
                                        dn_bases,
                                        act10_fp16,
                                        tiles_ptr,
                                        epairs,
                                        swts,
                                        col_blk_off,
                                        half_stride,
                                        dpart10
                                    ];
                                    self.launch_kern(
                                        stream,
                                        gk.moe_prefill_down_tile64,
                                        (40, max_tiles as u32),
                                        128,
                                        &mut p_dn,
                                        "q38_moe_prefill_tc_z24_down_tile64",
                                    )?;

                                    let mut p_cmb =
                                        kargs![dpart10, swts, mout, col4_off, half_cols4];
                                    self.launch_kern(
                                        stream,
                                        gk.moe_combine10_sh,
                                        (2, b_u32),
                                        256,
                                        &mut p_cmb,
                                        "q38_moe_combine10_sh_batch",
                                    )?;
                                }
                            }
                        }
                    } else {
                        let mut dpart = bb.d_b_down_part.ptr;
                        let mut up_input =
                            self.prefill_moe_input(stream, bb, mx, b_count, Q38_D)?;
                        if let (Some(build_items), Some(tc_up), Some(tc_dn)) = (
                            self.fns.wide_items,
                            self.fns.prefill_up_items,
                            self.fns.prefill_down_items,
                        ) {
                            if bb.alias_wide {
                                let r_tc = if b_count * 10 >= 512 * 32 { 32 } else { 16 };
                                let mut items_ptr = bb.wide_tiles_ptr();
                                let mut item_cnt_ptr = bb.wide_counts3_ptr();
                                let mut max_items =
                                    (512 + (10 * b_count).div_ceil(r_tc) + b_count.div_ceil(r_tc))
                                        .min(bb.wide_items_cap())
                                        as i32;
                                let mut p_it = kargs![eoff, bc, max_items, items_ptr, item_cnt_ptr];
                                self.launch_kern(
                                    stream,
                                    build_items,
                                    (1, 1),
                                    512,
                                    &mut p_it,
                                    "q38_moe_build_items_wide",
                                )?;
                                let mut p_up_it = kargs![
                                    gw_p,
                                    glo_p,
                                    ghi_p,
                                    uw_p,
                                    ulo_p,
                                    uhi_p,
                                    up_bases,
                                    sh_gu_w,
                                    sh_gu_sc,
                                    sh_gu_bi,
                                    up_input,
                                    items_ptr,
                                    item_cnt_ptr,
                                    epairs,
                                    swts,
                                    act11
                                ];
                                self.launch_kern(
                                    stream,
                                    tc_up,
                                    (20, max_items as u32),
                                    128,
                                    &mut p_up_it,
                                    "q38_moe_prefill_tc_z24_up_items",
                                )?;
                                let mut down_input = self.prefill_moe_input(
                                    stream,
                                    bb,
                                    act11,
                                    b_count,
                                    (Q38_TOP_K + 1) * Q38_MOE_FF,
                                )?;
                                let mut p_dn_it = kargs![
                                    dw_p,
                                    dlo_p,
                                    dhi_p,
                                    dn_bases,
                                    sh_dw,
                                    sh_dsc,
                                    sh_dbi,
                                    down_input,
                                    items_ptr,
                                    item_cnt_ptr,
                                    epairs,
                                    swts,
                                    dpart
                                ];
                                self.launch_kern(
                                    stream,
                                    tc_dn,
                                    (80, max_items as u32),
                                    128,
                                    &mut p_dn_it,
                                    "q38_moe_prefill_tc_z24_down_items",
                                )?;
                            } else {
                                let mut p_up = kargs![
                                    gw_p, glo_p, ghi_p, uw_p, ulo_p, uhi_p, up_bases, sh_gu_w,
                                    sh_gu_sc, sh_gu_bi, up_input, eoff, epairs, bc, swts, act11
                                ];
                                self.launch_kern(
                                    stream,
                                    self.fns.moe_up_grouped_z24,
                                    (80, 513),
                                    512,
                                    &mut p_up,
                                    "q38_moe_up_grouped_z24",
                                )?;
                                let mut down_input = self.prefill_moe_input(
                                    stream,
                                    bb,
                                    act11,
                                    b_count,
                                    (Q38_TOP_K + 1) * Q38_MOE_FF,
                                )?;
                                let mut p_dn = kargs![
                                    dw_p, dlo_p, dhi_p, dn_bases, sh_dw, sh_dsc, sh_dbi,
                                    down_input, eoff, epairs, swts, bc, dpart
                                ];
                                self.launch_kern(
                                    stream,
                                    self.fns.moe_down_grouped_z24,
                                    (40, 513),
                                    256,
                                    &mut p_dn,
                                    "q38_moe_down_grouped_z24",
                                )?;
                            }
                        } else {
                            let mut p_up = kargs![
                                gw_p, glo_p, ghi_p, uw_p, ulo_p, uhi_p, up_bases, sh_gu_w,
                                sh_gu_sc, sh_gu_bi, up_input, eoff, epairs, bc, swts, act11
                            ];
                            if let Some(tc) = self.fns.prefill_up.filter(|_| bb.alias_wide) {
                                self.launch_kern(
                                    stream,
                                    tc,
                                    (20, 512 + b_u32.div_ceil(16)),
                                    128,
                                    &mut p_up,
                                    "q38_moe_prefill_tc_z24_up",
                                )?;
                            } else {
                                self.launch_kern(
                                    stream,
                                    self.fns.moe_up_grouped_z24,
                                    (80, 513),
                                    512,
                                    &mut p_up,
                                    "q38_moe_up_grouped_z24",
                                )?;
                            }

                            let mut down_input = self.prefill_moe_input(
                                stream,
                                bb,
                                act11,
                                b_count,
                                (Q38_TOP_K + 1) * Q38_MOE_FF,
                            )?;
                            let mut p_dn = kargs![
                                dw_p, dlo_p, dhi_p, dn_bases, sh_dw, sh_dsc, sh_dbi, down_input,
                                eoff, epairs, swts, bc, dpart
                            ];
                            if let Some(tc) = self.fns.prefill_down.filter(|_| bb.alias_wide) {
                                self.launch_kern(
                                    stream,
                                    tc,
                                    (80, 512 + b_u32.div_ceil(16)),
                                    128,
                                    &mut p_dn,
                                    "q38_moe_prefill_tc_z24_down",
                                )?;
                            } else {
                                self.launch_kern(
                                    stream,
                                    self.fns.moe_down_grouped_z24,
                                    (40, 513),
                                    256,
                                    &mut p_dn,
                                    "q38_moe_down_grouped_z24",
                                )?;
                            }
                        }

                        let mut p_cmb = kargs![dpart, mout];
                        self.launch_kern(
                            stream,
                            self.fns.moe_combine11_batch,
                            (10, b_u32),
                            256,
                            &mut p_cmb,
                            "q38_moe_combine11_batch",
                        )?;
                    }
                }
            }

            let next_attn_gamma = schedule
                .get(sched_pos + 1)
                .filter(|ns| {
                    !(loop_on
                        && (ns.step_idx == crate::qwen38_loop_adapter::Q38_LOOP_CORE_START
                            || ns.step_idx == crate::qwen38_loop_adapter::Q38_LOOP_CORE_END
                            || ns.is_core_pass1))
                })
                .and_then(|ns| self.layers.get(ns.physical_layer))
                .filter(|nl| nl.ple.is_none())
                .map(|nl| nl.attn_hc.hc_norm.ptr);
            hc_prepacked = self.launch_hc_post_batch(stream, bb, b_count, next_attn_gamma)?;
        }
        Ok(())
    }

    fn launch_kern_3d(
        &self,
        stream: CUstream,
        func: CUfunction,
        grid: (u32, u32, u32),
        block_x: u32,
        params: &mut [*mut c_void],
        label: &str,
    ) -> Result<(), String> {
        self.launch_kern_3d_smem(stream, func, grid, block_x, 0, params, label)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_kern_3d_smem(
        &self,
        stream: CUstream,
        func: CUfunction,
        grid: (u32, u32, u32),
        block_x: u32,
        smem_bytes: u32,
        params: &mut [*mut c_void],
        label: &str,
    ) -> Result<(), String> {
        if self.pdl {
            if let Some(launch_ex) = self.ctx.api.cuLaunchKernelEx {
                let mut attr = CUlaunchAttribute::programmatic_stream_serialization();
                let cfg = CUlaunchConfig {
                    gridDimX: grid.0,
                    gridDimY: grid.1,
                    gridDimZ: grid.2,
                    blockDimX: block_x,
                    blockDimY: 1,
                    blockDimZ: 1,
                    sharedMemBytes: smem_bytes,
                    _pad0: 0,
                    hStream: stream,
                    attrs: &mut attr,
                    numAttrs: 1,
                    _pad1: 0,
                };
                return unsafe {
                    check_cu(
                        launch_ex(&cfg, func, params.as_mut_ptr(), core::ptr::null_mut()),
                        label,
                    )
                };
            }
        }
        unsafe {
            check_cu(
                (self.ctx.api.cuLaunchKernel)(
                    func,
                    grid.0,
                    grid.1,
                    grid.2,
                    block_x,
                    1,
                    1,
                    smem_bytes,
                    stream,
                    params.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                label,
            )
        }
    }

    pub(super) fn ensure_flist_scratch_ptrs(&self, b_count: usize) -> Result<[u64; 10], String> {
        let mut cell = self.flist_scratch.borrow_mut();
        let need_alloc = match cell.as_ref() {
            Some(sc) => sc.cap_b < b_count,
            None => true,
        };
        if need_alloc {
            *cell = Some(FlistQ38Scratch::alloc(&self.ctx, b_count)?);
        }
        let sc = cell.as_ref().unwrap();
        Ok([
            sc.d_x_q.ptr,
            sc.d_x_sc.ptr,
            sc.d_gu_out.ptr,
            sc.d_act_q.ptr,
            sc.d_act_sc.ptr,
            sc.d_down_out.ptr,
            sc.d_sh_gu_b1.ptr,
            sc.d_sh_act_b1.ptr,
            sc.d_w_i8.as_ref().map_or(0, |b| b.ptr),
            sc.d_sh_i32.as_ref().map_or(0, |b| b.ptr),
        ])
    }

    fn flist_aux_handles(&self) -> (CUstream, CUevent, CUevent) {
        let cell = self.flist_scratch.borrow();
        let sc = cell.as_ref().expect("flist_scratch initialized");
        (sc.aux_stream, sc.ev_fork, sc.ev_join)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_flist_moe_b1(
        &self,
        stream: CUstream,
        layer: &Qwen38LayerGpu,
        w13: &FlistExpertMatrixGpu,
        w2: &FlistExpertMatrixGpu,
        mut mx: CUdeviceptr,
        mut sids: CUdeviceptr,
        mut swts: CUdeviceptr,
        mut mout: CUdeviceptr,
        active_lora: Option<&crate::qwen38_loop_adapter::LoopLayerLorasGpu>,
    ) -> Result<(), String> {
        let f = self
            .flist_fns
            .ok_or("FLIST kernels not loaded for Qwen3.8")?;
        let mut lut_p = self.d_flist_lut.as_ref().ok_or("FLIST LUT not loaded")?.ptr;
        let [mut x_q, mut x_sc, mut gu_out, mut act_q, mut act_sc, mut down_out, mut sh_gu, mut sh_act, _, _] =
            self.ensure_flist_scratch_ptrs(1)?;
        let (aux_stream, ev_fork, ev_join) = self.flist_aux_handles();

        // 1. Fork Shared Expert (`sh_gu_gate` -> `sh_swiglu` -> `sh_down`) onto `aux_stream`
        //    in parallel with Routed FLIST MoE (`fwht` -> `w13` -> `swiglu_fwht` -> `w2`).
        //    100% 0-ULP bit-exact and CUDA Graph capturable (parallel DAG branch).
        unsafe {
            check_cu(
                (self.ctx.api.cuEventRecord)(ev_fork, stream),
                "cuEventRecord(flist_fork)",
            )?;
            check_cu(
                (self.ctx.api.cuStreamWaitEvent)(aux_stream, ev_fork, 0),
                "cuStreamWaitEvent(flist_fork)",
            )?;
        }
        self.launch_dense_projection(aux_stream, &layer.sh_gu_gate, mx, sh_gu, 1)?;
        if let Some(loras) = active_lora {
            self.launch_loop_lora_add(
                aux_stream,
                &loras.sh_gate,
                mx,
                Q38_D as i32,
                sh_gu,
                1281,
                0,
                1,
                0,
                0,
                0,
            )?;
            self.launch_loop_lora_add(
                aux_stream,
                &loras.sh_up,
                mx,
                Q38_D as i32,
                sh_gu,
                1281,
                640,
                1,
                0,
                0,
                0,
            )?;
        }
        let mut p_sh = kargs![sh_gu, sh_act, swts];
        self.launch_kern(
            aux_stream,
            f.q38_sh_swiglu_f32,
            (3, 1),
            256,
            &mut p_sh,
            "flist_q38_sh_swiglu_f32",
        )?;
        self.launch_dense_projection(aux_stream, &layer.sh_down, sh_act, mout, 1)?;
        if let Some(loras) = active_lora {
            self.launch_loop_lora_add(
                aux_stream,
                &loras.sh_down,
                sh_act,
                Q38_MOE_FF as i32,
                mout,
                Q38_D as i32,
                0,
                1,
                0,
                0,
                0,
            )?;
        }
        unsafe {
            check_cu(
                (self.ctx.api.cuEventRecord)(ev_join, aux_stream),
                "cuEventRecord(flist_join)",
            )?;
        }

        // 2. FWHT-128 + INT8 quant on `mx [1, 2560]` (`n_groups = 20`)
        let mut ng20: i32 = 20;
        let mut p_fw = kargs![mx, ng20, x_q, x_sc];
        self.launch_kern(
            stream,
            f.fwht128_quant_i8,
            (20, 1),
            32,
            &mut p_fw,
            "flist_fwht128_quant_i8",
        )?;

        // 3. Routed w13 (`[512, 1280, 2560]`, `16` rows/CTA, `320` threads)
        let (mut w13_c, mut w13_o, mut w13_h, mut w13_sh, mut w13_sc) = (
            w13.codes.ptr,
            w13.offsets.ptr,
            w13.half_bpw.ptr,
            w13.shifts.ptr,
            w13.scales.ptr,
        );
        let (mut r1280, mut tk10, mut zero_i, mut one_i) = (1280i32, 10i32, 0i32, 1i32);
        let mut ng20_w13: i32 = if w13.u8_group_scales { -20 } else { 20 };
        let mut p_w13 = kargs![
            w13_c, w13_o, w13_h, w13_sh, w13_sc, lut_p, sids, x_q, x_sc, r1280, ng20_w13, tk10,
            zero_i, gu_out
        ];
        self.launch_kern_3d(
            stream,
            f.q38_moe_gemv_i8_dp4a,
            (80, 10, 1),
            320,
            &mut p_w13,
            "flist_q38_moe_gemv_w13",
        )?;

        // 4. Fused split-half SiLU(gate)*up + FWHT-128 + INT8 quant (`n_groups = 5`)
        let mut ng5: i32 = 5;
        let mut p_act = kargs![gu_out, ng5, tk10, act_q, act_sc];
        self.launch_kern_3d(
            stream,
            f.q38_swiglu_fwht128_quant_i8,
            (5, 10, 1),
            32,
            &mut p_act,
            "flist_q38_swiglu_fwht128_quant_i8",
        )?;

        // 5. Routed w2 (`[512, 2560, 640]`, `64` rows/CTA, `320` threads)
        let (mut w2_c, mut w2_o, mut w2_h, mut w2_sh, mut w2_sc) = (
            w2.codes.ptr,
            w2.offsets.ptr,
            w2.half_bpw.ptr,
            w2.shifts.ptr,
            w2.scales.ptr,
        );
        let mut r2560: i32 = 2560;
        let mut ng5_w2: i32 = if w2.u8_group_scales { -5 } else { 5 };
        let mut p_w2 = kargs![
            w2_c, w2_o, w2_h, w2_sh, w2_sc, lut_p, sids, act_q, act_sc, r2560, ng5_w2, tk10, one_i,
            down_out
        ];
        self.launch_kern_3d(
            stream,
            f.q38_moe_gemv_i8_dp4a,
            (40, 10, 1),
            320,
            &mut p_w2,
            "flist_q38_moe_gemv_w2",
        )?;

        // 6. Join Shared Expert branch, then weighted combine:
        //    `mout = mout * swts[10] + sum_{k=0..9} swts[k] * down_out[k]`
        unsafe {
            check_cu(
                (self.ctx.api.cuStreamWaitEvent)(stream, ev_join, 0),
                "cuStreamWaitEvent(flist_join)",
            )?;
        }
        let mut p_cmb = kargs![down_out, swts, r2560, mout];
        self.launch_kern(
            stream,
            f.q38_moe_weighted_add,
            (3, 1),
            256,
            &mut p_cmb,
            "flist_q38_moe_weighted_add",
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_flist_moe_batch(
        &self,
        stream: CUstream,
        bb: &Qwen38BatchBuffers,
        layer: &Qwen38LayerGpu,
        w13: &FlistExpertMatrixGpu,
        w2: &FlistExpertMatrixGpu,
        mut mx: CUdeviceptr,
        mut sids: CUdeviceptr,
        mut swts: CUdeviceptr,
        mut mout: CUdeviceptr,
        b_count: usize,
        active_lora: Option<&crate::qwen38_loop_adapter::LoopLayerLorasGpu>,
    ) -> Result<(), String> {
        let f = self
            .flist_fns
            .ok_or("FLIST kernels not loaded for Qwen3.8")?;
        let mut lut_p = self.d_flist_lut.as_ref().ok_or("FLIST LUT not loaded")?.ptr;
        let [mut x_q, mut x_sc, mut gu_out, mut act_q, mut act_sc, mut down_out, mut sh_gu_b1, mut sh_act_b1, mut w_i8, mut sh_i32] =
            self.ensure_flist_scratch_ptrs(b_count)?;
        let b_u32 = b_count as u32;
        let mut bc = b_count as i32;

        // 1. Shared expert -> unweighted `mout [B, 2560]` + `swts[b, 10]`.
        // For `B <= Q38_MAX_VERIFY_BATCH`, fork onto `sh_stream` so Shared Expert overlaps
        // completely with Routed MoE (`fwht + w13 + swiglu + w2`) inside CUDA Graphs (`0-ULP`).
        let sh_fork_handles = if b_count <= Q38_MAX_VERIFY_BATCH {
            self.flist_scratch
                .borrow()
                .as_ref()
                .map(|sc| (sc.aux_stream, sc.ev_fork, sc.ev_join))
        } else {
            None
        };
        if b_count <= Q38_MAX_VERIFY_BATCH {
            let sh_stream = if let Some((sh_s, fork_ev, _)) = sh_fork_handles {
                unsafe {
                    check_cu(
                        (self.ctx.api.cuEventRecord)(fork_ev, stream),
                        "cuEventRecord(flist_sh_batch_fork)",
                    )?;
                    check_cu(
                        (self.ctx.api.cuStreamWaitEvent)(sh_s, fork_ev, 0),
                        "cuStreamWaitEvent(flist_sh_batch_fork)",
                    )?;
                }
                sh_s
            } else {
                stream
            };
            self.launch_dense_projection(sh_stream, &layer.sh_gu_gate, mx, sh_gu_b1, b_count)?;
            if let Some(loras) = active_lora {
                self.launch_loop_lora_add(
                    sh_stream,
                    &loras.sh_gate,
                    mx,
                    Q38_D as i32,
                    sh_gu_b1,
                    1281,
                    0,
                    b_count,
                    0,
                    0,
                    0,
                )?;
                self.launch_loop_lora_add(
                    sh_stream,
                    &loras.sh_up,
                    mx,
                    Q38_D as i32,
                    sh_gu_b1,
                    1281,
                    640,
                    b_count,
                    0,
                    0,
                    0,
                )?;
            }
            let mut p_sh = kargs![sh_gu_b1, sh_act_b1, swts];
            self.launch_kern(
                sh_stream,
                f.q38_sh_swiglu_f32,
                (3, b_u32),
                256,
                &mut p_sh,
                "flist_q38_sh_swiglu_f32",
            )?;
            self.launch_dense_projection(sh_stream, &layer.sh_down, sh_act_b1, mout, b_count)?;
            if let Some(loras) = active_lora {
                self.launch_loop_lora_add(
                    sh_stream,
                    &loras.sh_down,
                    sh_act_b1,
                    Q38_MOE_FF as i32,
                    mout,
                    Q38_D as i32,
                    0,
                    b_count,
                    0,
                    0,
                    0,
                )?;
            }
            if let Some((sh_s, _, join_ev)) = sh_fork_handles {
                unsafe {
                    check_cu(
                        (self.ctx.api.cuEventRecord)(join_ev, sh_s),
                        "cuEventRecord(flist_sh_batch_join)",
                    )?;
                }
            }
        } else {
            let (sh_gu_w, sh_gu_sc, sh_gu_bi) = layer.sh_gu_gate.planes();
            let (sh_dw, sh_dsc, sh_dbi) = layer.sh_down.planes();
            let gk = self
                .fns
                .gdn_wy
                .as_ref()
                .ok_or("FLIST prefill requires GDN/WY module for shared expert")?;
            let xp_mixed = if b_count >= prefill::WEIGHT_TILE_MIN_ROWS && bb.has_packed_mixed() {
                bb.packed_mixed_ptr(b_count)
            } else {
                self.pack_prefill_input_to(
                    stream,
                    mx,
                    bb.packed_mixed_ptr(b_count),
                    b_count * Q38_D,
                    0,
                    0,
                )?
            };
            let mut sh_gu_out = bb.sh_gu_out_ptr(b_count);
            if b_count >= prefill::I8_TILE_MIN_ROWS {
                let x_sh_q = self.quant_prefill_i8_to(
                    stream,
                    0,
                    xp_mixed,
                    b_count,
                    Q38_D,
                    (b_count + 3) & !3,
                    bb.sh_act_fp16_ptr(),
                )?;
                self.project_packed_i8(
                    stream,
                    bb,
                    (sh_gu_w, sh_gu_sc, sh_gu_bi),
                    x_sh_q,
                    sh_gu_out,
                    (2 * Q38_MOE_FF + 1, Q38_D, b_count),
                )?;
            } else {
                self.project_packed(
                    stream,
                    bb,
                    (sh_gu_w, sh_gu_sc, sh_gu_bi),
                    xp_mixed,
                    sh_gu_out,
                    (2 * Q38_MOE_FF + 1, Q38_D, b_count),
                    false,
                )?;
            }
            if let Some(loras) = active_lora {
                self.launch_loop_lora_add(
                    stream,
                    &loras.sh_gate,
                    mx,
                    Q38_D as i32,
                    sh_gu_out,
                    1281,
                    0,
                    b_count,
                    0,
                    0,
                    0,
                )?;
                self.launch_loop_lora_add(
                    stream,
                    &loras.sh_up,
                    mx,
                    Q38_D as i32,
                    sh_gu_out,
                    1281,
                    640,
                    b_count,
                    0,
                    0,
                    0,
                )?;
            }
            let mut sh_act_fp16 = bb.sh_act_fp16_ptr();
            let mut p_sh_sw = kargs![sh_gu_out, bc, sh_act_fp16, swts];
            self.launch_kern(
                stream,
                gk.moe_sh_swiglu_pack,
                ((b_u32 * 320).div_ceil(256), 1),
                256,
                &mut p_sh_sw,
                "q38_moe_sh_swiglu_pack",
            )?;
            let sh_act_wide_f32 = if active_lora.is_some() {
                let mut dst = self.loop_adapter.as_ref().unwrap().d_sh_gu_z24.ptr;
                let mut p_sh_f32 = kargs![sh_gu_out, dst, swts];
                self.launch_kern(
                    stream,
                    f.q38_sh_swiglu_f32,
                    (3, b_u32),
                    256,
                    &mut p_sh_f32,
                    "flist_q38_sh_swiglu_f32_wide",
                )?;
                dst
            } else {
                0
            };
            if b_count >= prefill::I8_TILE_MIN_ROWS {
                let sh_i8_pair = self.quant_prefill_i8_to(
                    stream,
                    0,
                    sh_act_fp16,
                    b_count,
                    Q38_MOE_FF,
                    (b_count + 3) & !3,
                    bb.work_base_ptr(),
                )?;
                self.project_packed_i8(
                    stream,
                    bb,
                    (sh_dw, sh_dsc, sh_dbi),
                    sh_i8_pair,
                    mout,
                    (Q38_D, Q38_MOE_FF, b_count),
                )?;
            } else {
                self.project_packed(
                    stream,
                    bb,
                    (sh_dw, sh_dsc, sh_dbi),
                    sh_act_fp16,
                    mout,
                    (Q38_D, Q38_MOE_FF, b_count),
                    false,
                )?;
            }
            if let Some(loras) = active_lora {
                self.launch_loop_lora_add(
                    stream,
                    &loras.sh_down,
                    sh_act_wide_f32,
                    Q38_MOE_FF as i32,
                    mout,
                    Q38_D as i32,
                    0,
                    b_count,
                    0,
                    0,
                    0,
                )?;
            }
        }

        // 2. FWHT-128 + INT8 quant on `mx [B, 2560]` (`n_groups = 20`)
        let mut ng20: i32 = 20;
        let mut p_fw = kargs![mx, ng20, x_q, x_sc];
        self.launch_kern(
            stream,
            f.fwht128_quant_i8,
            (20, b_u32),
            32,
            &mut p_fw,
            "flist_fwht128_quant_i8",
        )?;

        // 3. Routed experts via Blackwell `INT8` Tensor Cores:
        //    - `B <= Q38_MAX_VERIFY_BATCH` (`Spec = 8`, `B <= 9`): `M16 × N128 × K128` Verify TC
        //    - `B >  Q38_MAX_VERIFY_BATCH` (`16K` Prefill):        `M64 × N128 × K128` Grouped TC
        let (mut w13_c, mut w13_o, mut w13_h, mut w13_sh, mut w13_sc) = (
            w13.codes.ptr,
            w13.offsets.ptr,
            w13.half_bpw.ptr,
            w13.shifts.ptr,
            w13.scales.ptr,
        );
        let (mut w2_c, mut w2_o, mut w2_h, mut w2_sh, mut w2_sc) = (
            w2.codes.ptr,
            w2.offsets.ptr,
            w2.half_bpw.ptr,
            w2.shifts.ptr,
            w2.scales.ptr,
        );
        let (mut r1280, mut r2560, mut ng5, mut tk10, mut zero_i, mut one_i) =
            (1280i32, 2560i32, 5i32, 10i32, 0i32, 1i32);
        let mut ng20_w13: i32 = if w13.u8_group_scales { -20 } else { 20 };
        let mut ng5_w2: i32 = if w2.u8_group_scales { -5 } else { 5 };
        let (mut eoff, mut epairs) = (bb.d_b_exp_offsets.ptr, bb.d_b_exp_pairs.ptr);

        let gemv_max_b: usize = std::env::var("LEANSONIC_FLIST_GEMV_MAX_B")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(2);
        if b_count <= gemv_max_b {
            let mut p_w13 = kargs![
                w13_c, w13_o, w13_h, w13_sh, w13_sc, lut_p, sids, x_q, x_sc, r1280, ng20_w13, tk10,
                zero_i, gu_out
            ];
            self.launch_kern_3d(
                stream,
                f.q38_moe_gemv_i8_dp4a,
                (80, 10, b_u32),
                320,
                &mut p_w13,
                "flist_q38_moe_gemv_w13",
            )?;

            let mut p_act = kargs![gu_out, ng5, tk10, act_q, act_sc];
            self.launch_kern_3d(
                stream,
                f.q38_swiglu_fwht128_quant_i8,
                (5, 10, b_u32),
                32,
                &mut p_act,
                "flist_q38_swiglu_fwht128_quant_i8",
            )?;

            let mut p_w2 = kargs![
                w2_c, w2_o, w2_h, w2_sh, w2_sc, lut_p, sids, act_q, act_sc, r2560, ng5_w2, tk10,
                one_i, down_out
            ];
            self.launch_kern_3d(
                stream,
                f.q38_moe_gemv_i8_dp4a,
                (40, 10, b_u32),
                320,
                &mut p_w2,
                "flist_q38_moe_gemv_w2",
            )?;
        } else if b_count <= Q38_MAX_VERIFY_BATCH {
            let gk = self
                .fns
                .gdn_wy
                .as_ref()
                .ok_or("FLIST verify requires GDN/WY module for active expert plan")?;
            let mut eact = bb.active_experts_ptr();
            let mut p_plan = kargs![sids, bc, eoff, epairs, eact];
            self.launch_kern(
                stream,
                gk.moe_build_active_b8,
                (1, 1),
                512,
                &mut p_plan,
                "q38_moe_build_active_b8",
            )?;
            let grid_act_y = 10 * b_u32 + 1;
            let mut p_w13 = kargs![
                w13_c, w13_o, w13_h, w13_sh, w13_sc, lut_p, x_q, x_sc, eoff, epairs, eact, zero_i,
                r1280, ng20_w13, gu_out
            ];
            self.launch_kern(
                stream,
                f.q38_moe_verify_dp4a_csr,
                (80, grid_act_y),
                320,
                &mut p_w13,
                "flist_q38_moe_verify_dp4a_csr_w13",
            )?;

            let mut p_act = kargs![gu_out, ng5, tk10, act_q, act_sc];
            self.launch_kern_3d(
                stream,
                f.q38_swiglu_fwht128_quant_i8,
                (5, 10, b_u32),
                32,
                &mut p_act,
                "flist_q38_swiglu_fwht128_quant_i8",
            )?;

            let mut p_w2 = kargs![
                w2_c, w2_o, w2_h, w2_sh, w2_sc, lut_p, act_q, act_sc, eoff, epairs, eact, one_i,
                r2560, ng5_w2, down_out
            ];
            self.launch_kern(
                stream,
                f.q38_moe_verify_dp4a_csr,
                (40, grid_act_y),
                320,
                &mut p_w2,
                "flist_q38_moe_verify_dp4a_csr_w2",
            )?;
        } else {
            let mut p_plan = kargs![sids, bc, eoff, epairs];
            self.launch_kern(
                stream,
                if bb.alias_wide || b_count > Q38_MAX_BATCH {
                    self.fns.wide_plan.unwrap()
                } else {
                    self.fns.moe_build_plan_b64
                },
                (1, 1),
                512,
                &mut p_plan,
                "q38_moe_build_plan",
            )?;
            // Below 768 tokens (~15 routed tokens/expert < 1 M-tile), on-the-fly
            // `flist_q38_moe_grouped_tc_i8` avoids unpacking all 512 experts to DRAM (#462).
            const FLIST_PREDECODE_MIN_B: usize = 768;
            if w_i8 != 0 && sh_i32 != 0 && b_count >= FLIST_PREDECODE_MIN_B {
                let m_splits = std::env::var("LEANSONIC_Q38_FLIST_MSPLITS")
                    .ok()
                    .and_then(|v| v.parse::<u32>().ok())
                    .filter(|&v| (1..=32).contains(&v))
                    .unwrap_or(3);
                let n_pairs = b_count * Q38_TOP_K;
                let mut np_i32 = n_pairs as i32;

                // Alias `sorted_x_q` (`[n_pairs, 2560]` B) + `sorted_x_sc` (`[n_pairs, 20]` f32)
                // inside dead `d_down_out` (`[n_pairs, 10240]` B, `0 B` extra VRAM)!
                let mut sx13_q = down_out;
                let mut sx13_sc = down_out + (((n_pairs * Q38_D) + 127) & !127) as u64;
                let mut p_g13 =
                    kargs![x_q, x_sc, epairs, np_i32, zero_i, ng20_w13, sx13_q, sx13_sc];
                self.launch_kern_3d(
                    stream,
                    f.q38_gather_sorted_x_i8,
                    (n_pairs.div_ceil(4) as u32, 1, 1),
                    128,
                    &mut p_g13,
                    "flist_q38_gather_sorted_x_w13",
                )?;
                let mut p_u13 =
                    kargs![w13_c, w13_o, w13_h, w13_sh, lut_p, eoff, r1280, ng20_w13, w_i8, sh_i32];
                self.launch_kern_3d(
                    stream,
                    f.q38_unpack_active_i8,
                    (200, 512, 1),
                    128,
                    &mut p_u13,
                    "flist_q38_unpack_active_w13",
                )?;
                let mut p_tc13 = kargs![
                    w_i8, sh_i32, w13_sc, sx13_q, sx13_sc, eoff, epairs, r1280, ng20_w13, gu_out
                ];
                self.launch_kern_3d_smem(
                    stream,
                    f.q38_predecoded_grouped_tc_i8,
                    (10 * m_splits, 512, 1),
                    512,
                    76_288,
                    &mut p_tc13,
                    "flist_q38_predecoded_grouped_tc_w13",
                )?;

                let mut p_act = kargs![gu_out, ng5, tk10, act_q, act_sc];
                self.launch_kern_3d(
                    stream,
                    f.q38_swiglu_fwht128_quant_i8,
                    (5, 10, b_u32),
                    32,
                    &mut p_act,
                    "flist_q38_swiglu_fwht128_quant_i8",
                )?;

                // Alias `sorted_act_q` (`[n_pairs, 640]` B) + `sorted_act_sc` (`[n_pairs, 5]` f32)
                // inside dead `d_gu_out` (`[n_pairs, 5120]` B, `0 B` extra VRAM)!
                let mut sx2_q = gu_out;
                let mut sx2_sc = gu_out + (((n_pairs * Q38_MOE_FF) + 127) & !127) as u64;
                let mut p_g2 = kargs![act_q, act_sc, epairs, np_i32, one_i, ng5_w2, sx2_q, sx2_sc];
                self.launch_kern_3d(
                    stream,
                    f.q38_gather_sorted_x_i8,
                    (n_pairs.div_ceil(4) as u32, 1, 1),
                    128,
                    &mut p_g2,
                    "flist_q38_gather_sorted_x_w2",
                )?;
                let mut p_u2 =
                    kargs![w2_c, w2_o, w2_h, w2_sh, lut_p, eoff, r2560, ng5_w2, w_i8, sh_i32];
                self.launch_kern_3d(
                    stream,
                    f.q38_unpack_active_i8,
                    (100, 512, 1),
                    128,
                    &mut p_u2,
                    "flist_q38_unpack_active_w2",
                )?;
                let mut p_tc2 = kargs![
                    w_i8, sh_i32, w2_sc, sx2_q, sx2_sc, eoff, epairs, r2560, ng5_w2, down_out
                ];
                self.launch_kern_3d_smem(
                    stream,
                    f.q38_predecoded_grouped_tc_i8,
                    (20 * m_splits, 512, 1),
                    512,
                    76_288,
                    &mut p_tc2,
                    "flist_q38_predecoded_grouped_tc_w2",
                )?;
            } else {
                let m_splits = b_u32.div_ceil(1024).clamp(1, 8);
                let mut p_w13 = kargs![
                    w13_c, w13_o, w13_h, w13_sh, w13_sc, lut_p, x_q, x_sc, eoff, epairs, zero_i,
                    r1280, ng20_w13, gu_out
                ];
                self.launch_kern_3d(
                    stream,
                    f.q38_moe_grouped_tc_i8,
                    (20, 512, m_splits),
                    256,
                    &mut p_w13,
                    "flist_q38_moe_grouped_tc_w13",
                )?;

                let mut p_act = kargs![gu_out, ng5, tk10, act_q, act_sc];
                self.launch_kern_3d(
                    stream,
                    f.q38_swiglu_fwht128_quant_i8,
                    (5, 10, b_u32),
                    32,
                    &mut p_act,
                    "flist_q38_swiglu_fwht128_quant_i8",
                )?;

                let mut p_w2 = kargs![
                    w2_c, w2_o, w2_h, w2_sh, w2_sc, lut_p, act_q, act_sc, eoff, epairs, one_i,
                    r2560, ng5_w2, down_out
                ];
                self.launch_kern_3d(
                    stream,
                    f.q38_moe_grouped_tc_i8,
                    (40, 512, m_splits),
                    256,
                    &mut p_w2,
                    "flist_q38_moe_grouped_tc_w2",
                )?;
            }
        }

        // Join parallel Shared Expert stream before `flist_q38_moe_weighted_add` reads `mout` & `swts[b, 10]`.
        if let Some((_, _, join_ev)) = sh_fork_handles {
            unsafe {
                check_cu(
                    (self.ctx.api.cuStreamWaitEvent)(stream, join_ev, 0),
                    "cuStreamWaitEvent(flist_sh_batch_join)",
                )?;
            }
        }

        // 4. Weighted combine: `mout = mout * swts[b, 10] + sum_{k=0..9} swts[b, k] * down_out[b, k]`
        let mut p_cmb = kargs![down_out, swts, r2560, mout];
        self.launch_kern(
            stream,
            f.q38_moe_weighted_add,
            (3, b_u32),
            256,
            &mut p_cmb,
            "flist_q38_moe_weighted_add",
        )
    }

    fn forward_batch_chunk(
        &mut self,
        tokens: &[u32],
        mode: BatchLogitMode,
    ) -> Result<Vec<u32>, String> {
        let b_count = tokens.len();
        let wide = mode != BatchLogitMode::AllVerifyLogits && self.uses_wide_workspace(b_count);
        if b_count > Q38_MAX_BATCH && (!wide || mode == BatchLogitMode::AllVerifyLogits) {
            return Err("invalid wide prompt extent".into());
        }
        assert!(b_count > 0);
        let pos0 = self.host_pos;
        let stream = self.ctx.compute_stream;
        let mut tails = [(Q38_PLE_EOS_ID, Q38_PLE_EOS_ID); Q38_MAX_VERIFY_BATCH];

        if self.engram_gpu.is_some() {
            let seq = self.engram_gpu.as_ref().unwrap().batch_seq;
            if seq > 0 && seq.is_multiple_of(PLE_BATCH_RING_SLOTS) {
                self.ctx.sync_compute()?;
            }
            let slot = seq % PLE_BATCH_RING_SLOTS;
            let tri_host_base = unsafe {
                self.engram_gpu
                    .as_ref()
                    .unwrap()
                    .batch_trigram_ring
                    .host_ptr
                    .add(slot * prefill::MAX_PROMPT_ROWS * 16)
            };
            let tok_host_base = unsafe {
                self.engram_gpu
                    .as_ref()
                    .unwrap()
                    .batch_tok_ring
                    .host_ptr
                    .add(slot * prefill::MAX_PROMPT_ROWS * 4)
            };
            for (idx, &tok) in tokens.iter().enumerate() {
                let (s0, s1, s2) = self.advance_ple_trigram(tok);
                if idx < Q38_MAX_VERIFY_BATCH {
                    tails[idx] = (self.ple_prev2, self.ple_prev1);
                }
                let tri_i32 = [tok as i32, s0 as i32, s1 as i32, s2 as i32];
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        tri_i32.as_ptr().cast::<u8>(),
                        tri_host_base.add(idx * 16),
                        16,
                    );
                    core::ptr::copy_nonoverlapping(
                        (tok as i32).to_le_bytes().as_ptr(),
                        tok_host_base.add(idx * 4),
                        4,
                    );
                }
            }
            let d_b_tri_ptr = self.engram_gpu.as_ref().unwrap().d_b_trigrams.ptr;
            self.engram_gpu.as_mut().unwrap().batch_seq = seq + 1;
            self.ensure_loop_scratch(b_count)?;
            let bb = self.prefill_batch_buffers(wide);
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                        d_b_tri_ptr,
                        tri_host_base.cast(),
                        b_count * 16,
                        stream,
                    ),
                    "HtoD(d_b_trigrams)",
                )?;
                check_cu(
                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                        bb.d_b_tokens.ptr,
                        tok_host_base.cast(),
                        b_count * 4,
                        stream,
                    ),
                    "HtoD(d_b_tokens)",
                )?;
            }
        } else {
            // Mapped/resident fallback stages decoded rows in pinned host memory.
            self.ctx.sync_compute()?;
            let (embedding_host, token_host, token_stride) = if wide {
                let (emb, tok) = self
                    .wide_prefill
                    .as_ref()
                    .unwrap()
                    .host_staging
                    .as_ref()
                    .expect("host Engram staging");
                (emb.host_ptr, tok.host_ptr, 4)
            } else {
                (
                    self.ple_stage_ring.host_ptr,
                    self.tok_stage_ring.host_ptr,
                    16,
                )
            };
            for (idx, &tok) in tokens.iter().enumerate() {
                let _ = self.decode_ple_at(tok, unsafe { embedding_host.add(idx * Q38_D * 4) })?;
                if idx < Q38_MAX_VERIFY_BATCH {
                    tails[idx] = (self.ple_prev2, self.ple_prev1);
                }
                let tok_ptr = unsafe { token_host.add(idx * token_stride) };
                unsafe {
                    core::ptr::copy_nonoverlapping((tok as i32).to_le_bytes().as_ptr(), tok_ptr, 4);
                }
            }
            self.ensure_loop_scratch(b_count)?;
            let bb = self.prefill_batch_buffers(wide);
            unsafe {
                if bb.d_b_ple_emb.byte_len > 0 {
                    check_cu(
                        (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                            bb.d_b_ple_emb.ptr,
                            embedding_host.cast(),
                            b_count * Q38_D * 4,
                            stream,
                        ),
                        "HtoD(d_b_ple_emb)",
                    )?;
                }
                if wide {
                    check_cu(
                        (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                            bb.d_b_tokens.ptr,
                            token_host.cast(),
                            b_count * 4,
                            stream,
                        ),
                        "HtoD(wide tokens)",
                    )?;
                } else {
                    for idx in 0..b_count {
                        check_cu(
                            (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                bb.d_b_tokens.ptr + (idx * 4) as u64,
                                token_host.add(idx * token_stride).cast(),
                                4,
                                stream,
                            ),
                            "HtoD(d_b_tokens fallback)",
                        )?;
                    }
                }
            }
        }

        if mode == BatchLogitMode::AllVerifyLogits {
            if let Some(ckpt) = self.verify_ckpt.as_mut() {
                ckpt.last_pos0 = pos0;
                ckpt.last_b_count = b_count;
                ckpt.ple_tails_after_row = tails;
            }
            if b_count <= Q38_MAX_VERIFY_BATCH {
                if let Some(g) = &self.verify_graphs[b_count] {
                    g.replay()?;
                    self.ctx.sync_compute()?;
                    let bb = self.batch_bufs.as_ref().unwrap();
                    let mut raw_ids = vec![0i32; b_count];
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuMemcpyDtoH_v2)(
                                raw_ids.as_mut_ptr().cast(),
                                bb.d_b_token_out.ptr,
                                b_count * 4,
                            ),
                            "DtoH(d_b_token_out)",
                        )?;
                    }
                    self.host_pos += b_count;
                    if let Some(ref bkv) = self.basin_kv {
                        bkv.borrow_mut().global_eff_pos += b_count;
                    }
                    return Ok(raw_ids.into_iter().map(|v| v as u32).collect());
                }
            }
        }

        self.ensure_loop_scratch(b_count)?;
        let bb = self.prefill_batch_buffers(wide);

        let ckpt_ref = if mode == BatchLogitMode::AllVerifyLogits {
            self.verify_ckpt.as_ref()
        } else {
            None
        };
        self.enqueue_batch_48_layers(stream, bb, ckpt_ref, b_count)?;

        let mut out_ids = Vec::new();
        match mode {
            BatchLogitMode::NoLogits => {
                let (mut pos_p, mut delta) = (self.d_pos.ptr, b_count as i32);
                let mut p_add = kargs![pos_p, delta];
                self.launch_kern(
                    stream,
                    self.fns.add_pos,
                    (1, 1),
                    1,
                    &mut p_add,
                    "q38_add_pos",
                )?;
            }
            BatchLogitMode::LastLogitOnly => {
                let last_hc_src = bb.d_b_hc.ptr + (((b_count - 1) * Q38_HC_D * 4) as u64);
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                            self.d_hc.ptr,
                            last_hc_src,
                            Q38_HC_D * 4,
                            stream,
                        ),
                        "DtoD(last prefill d_hc)",
                    )?;
                }
                if b_count > 1 {
                    let (mut pos_p, mut delta) = (self.d_pos.ptr, (b_count - 1) as i32);
                    let mut p_add = kargs![pos_p, delta];
                    self.launch_kern(
                        stream,
                        self.fns.add_pos,
                        (1, 1),
                        1,
                        &mut p_add,
                        "q38_add_pos(last-1)",
                    )?;
                }
                self.launch_hc_pre(stream, &self.final_hc, false)?;
                if let Some(ch) = self.cert_head.as_ref().filter(|ch| ch.should_dispatch(1)) {
                    let (w_p, sc_p, bi_p) = self.lm_head.planes();
                    ch.enqueue_greedy(
                        &self.ctx,
                        stream,
                        self.pdl,
                        w_p,
                        sc_p,
                        bi_p,
                        self.d_mixed.ptr,
                        0,
                        1,
                        self.d_token_out.ptr,
                        self.d_pos.ptr,
                        1,
                    )?;
                    self.logits_dirty.set(true);
                } else {
                    self.launch_dense_projection(
                        stream,
                        &self.lm_head,
                        self.d_mixed.ptr,
                        self.d_logits.ptr,
                        1,
                    )?;
                    self.logits_dirty.set(false);
                    let (mut log_p, mut out_p, mut pos_p) =
                        (self.d_logits.ptr, self.d_token_out.ptr, self.d_pos.ptr);
                    let mut p_arg = kargs![log_p, out_p, pos_p];
                    self.launch_kern(
                        stream,
                        self.fns.argmax_fast,
                        (1, 1),
                        1024,
                        &mut p_arg,
                        "q38_argmax_fast",
                    )?;
                }
                self.ctx.sync_compute()?;
                let mut out_i32 = 0i32;
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoH_v2)(
                            (&mut out_i32 as *mut i32).cast(),
                            self.d_token_out.ptr,
                            4,
                        ),
                        "DtoH(token_out)",
                    )?;
                }
                out_ids.push(out_i32 as u32);
            }
            BatchLogitMode::AllVerifyLogits => {
                self.enqueue_verify_logits_tail(stream, bb, b_count)?;
                self.ctx.sync_compute()?;
                let mut raw_ids = vec![0i32; b_count];
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoH_v2)(
                            raw_ids.as_mut_ptr().cast(),
                            bb.d_b_token_out.ptr,
                            b_count * 4,
                        ),
                        "DtoH(d_b_token_out)",
                    )?;
                }
                out_ids = raw_ids.into_iter().map(|v| v as u32).collect();
            }
        }

        self.host_pos += b_count;
        if mode == BatchLogitMode::AllVerifyLogits {
            if let Some(ref bkv) = self.basin_kv {
                bkv.borrow_mut().global_eff_pos += b_count;
            }
        }
        Ok(out_ids)
    }

    fn enqueue_verify_logits_tail(
        &self,
        stream: CUstream,
        bb: &Qwen38BatchBuffers,
        b_count: usize,
    ) -> Result<(), String> {
        self.launch_hc_pre_batch(
            stream,
            &self.final_hc,
            bb,
            b_count,
            true,
            false,
            true,
            false,
        )?;
        if let Some(ch) = self
            .cert_head
            .as_ref()
            .filter(|ch| ch.should_dispatch(b_count))
        {
            let (w_p, sc_p, bi_p) = self.lm_head.planes();
            return ch.enqueue_greedy(
                &self.ctx,
                stream,
                self.pdl,
                w_p,
                sc_p,
                bi_p,
                bb.mixed_ptr(b_count),
                0,
                b_count,
                bb.d_b_token_out.ptr,
                self.d_pos.ptr,
                b_count as i32,
            );
        }
        self.launch_dense_projection(
            stream,
            &self.lm_head,
            bb.mixed_ptr(b_count),
            bb.d_b_logits.ptr,
            b_count,
        )?;
        let (mut log_p, mut out_p, mut pos_p, mut bc) = (
            bb.d_b_logits.ptr,
            bb.d_b_token_out.ptr,
            self.d_pos.ptr,
            b_count as i32,
        );
        let mut p_arg = kargs![log_p, out_p, pos_p, bc];
        self.launch_kern(
            stream,
            self.fns.argmax_fast_batch,
            (b_count as u32, 1),
            1024,
            &mut p_arg,
            "q38_argmax_fast_batch",
        )?;
        if self.basin_kv.is_some() {
            let (mut gpos_p, mut delta) = (self.d_global_pos.ptr, b_count as i32);
            let mut p_gadd = kargs![gpos_p, delta];
            self.launch_kern(
                stream,
                self.fns.add_pos,
                (1, 1),
                1,
                &mut p_gadd,
                "q38_add_pos",
            )?;
        }
        Ok(())
    }

    #[inline]
    pub(super) fn qsa_pos_ptr(&self) -> CUdeviceptr {
        if self.basin_kv.is_some() {
            self.d_global_pos.ptr
        } else {
            self.d_pos.ptr
        }
    }

    /// After `q38_qsa_prep_batch` during prefill:
    /// 1) Appends `[eff_pos .. eff_pos + s_len)` from GPU FP16 KV cache to Host RAM (`INT8`/`WHT-INT4`,
    ///    `rope_dim = 64`, `alpha = 0.25` Partial-RoPE `SphereIndex`).
    /// 2) Captures trailing `min(s_len, 32)` queries from `q_rot` (`[s_len, 24, 256]`).
    /// 3) Once `cur_pos_orig > W`, selects `Top-K` sparse blocks + `b + 1` 1-Hop and materializes
    ///    `[0 .. W)` (`Sinks + Sparse + Local`) into `k_cache` / `v_cache`, right before the
    ///    newly-written current chunk at `[W .. W + s_len)`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn basin_kv_q38_after_prep(
        &self,
        stream: CUstream,
        layer_idx: usize,
        k_cache: &DeviceBuf,
        v_cache: &DeviceBuf,
        q_rot_ptr: CUdeviceptr,
        s_len: usize,
        cur_pos_orig: usize,
        eff_pos: usize,
    ) -> Result<(), String> {
        let Some(ref bkv) = self.basin_kv else {
            return Ok(());
        };
        let mut b = bkv.borrow_mut();
        let Some(qsa_idx) = b.qsa_slot_of_layer[layer_idx] else {
            return Ok(());
        };
        self.ctx.sync_compute()?;
        let row_elems = Q38_QSA_N_KV * Q38_QSA_HD;
        let row_bytes = row_elems * size_of::<u16>();
        let off_bytes = (eff_pos * row_bytes) as u64;
        let copy_bytes = s_len * row_bytes;
        let n_elems = s_len * row_elems;
        let b_ref = &mut *b;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoH_v2)(
                    b_ref.stage_k.as_mut_ptr().cast(),
                    k_cache.ptr + off_bytes,
                    copy_bytes,
                ),
                "DtoH(q38_basin_kv_append_k)",
            )?;
            check_cu(
                (self.ctx.api.cuMemcpyDtoH_v2)(
                    b_ref.stage_v.as_mut_ptr().cast(),
                    v_cache.ptr + off_bytes,
                    copy_bytes,
                ),
                "DtoH(q38_basin_kv_append_v)",
            )?;
        }
        let hist_before = b_ref.stores[qsa_idx].total_tokens;
        b_ref.stores[qsa_idx].append_f16_rows(
            &b_ref.stage_k[..n_elems],
            &b_ref.stage_v[..n_elems],
            s_len,
        )?;

        // Capture trailing `min(s_len, 32)` queries from `q_rot` (`[s_len, 24, 256]`)
        let q_rows = s_len.min(32);
        let q_start_row = s_len - q_rows;
        let gqa = Q38_QSA_N_Q_HEAD / Q38_QSA_N_KV; // 12 Q heads per KV head
        let inv_norm = 1.0f32 / ((q_rows * gqa) as f32);
        for q_head in b_ref.last_q_per_kv_head[qsa_idx]
            .iter_mut()
            .take(Q38_QSA_N_KV)
        {
            q_head.fill(0.0);
        }
        let q_row_bytes = Q38_QSA_N_Q_HEAD * Q38_QSA_HD * size_of::<f32>();
        for r in 0..q_rows {
            let q_dev = q_rot_ptr + ((q_start_row + r) * q_row_bytes) as u64;
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyDtoH_v2)(
                        b_ref.q_stage.as_mut_ptr().cast(),
                        q_dev,
                        q_row_bytes,
                    ),
                    "DtoH(q38_basin_kv_q)",
                )?;
            }
            for h in 0..Q38_QSA_N_KV {
                for g in 0..gqa {
                    let src =
                        &b_ref.q_stage[(h * gqa + g) * Q38_QSA_HD..(h * gqa + g + 1) * Q38_QSA_HD];
                    for (dst, &v) in b_ref.last_q_per_kv_head[qsa_idx][h]
                        .iter_mut()
                        .zip(src.iter())
                    {
                        *dst += v * inv_norm;
                    }
                }
            }
        }

        if cur_pos_orig <= b_ref.cfg.working_set {
            return Ok(());
        }
        // Materialize `[0 .. W)` from history `[0 .. hist_before)` right before `[W .. W + s_len)`.
        b_ref.stores[qsa_idx].select_top_k_blocks(
            &b_ref.last_q_per_kv_head[qsa_idx],
            hist_before,
            &mut b_ref.sel_blocks,
        );
        let eff_len = b_ref.stores[qsa_idx].materialize_working_set_f16(
            &b_ref.sel_blocks,
            hist_before,
            &mut b_ref.stage_k,
            &mut b_ref.stage_v,
        );
        let mat_bytes = eff_len * row_bytes;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    k_cache.ptr,
                    b_ref.stage_k.as_ptr().cast(),
                    mat_bytes,
                    stream,
                ),
                "HtoD(q38_basin_kv_k)",
            )?;
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    v_cache.ptr,
                    b_ref.stage_v.as_ptr().cast(),
                    mat_bytes,
                    stream,
                ),
                "HtoD(q38_basin_kv_v)",
            )?;
        }
        Ok(())
    }

    /// After prefill completes, compacts all 12 QSA layers into `[0 .. min(host_pos, W))`
    /// (`W = 1,536`, leaving `512` exact dense decode slots before `n_blocks = 512`) and
    /// synchronizes `d_global_pos` for full-speed CUDA Graph decode & MTP verify.
    pub fn basin_kv_q38_compact_for_decode(&self) -> Result<(), String> {
        let Some(ref bkv) = self.basin_kv else {
            return Ok(());
        };
        let mut b = bkv.borrow_mut();
        let w = b.cfg.working_set;
        if self.host_pos <= w {
            b.global_eff_pos = self.host_pos;
            let gp = self.host_pos as i32;
            drop(b);
            return self
                .d_global_pos
                .copy_from_host_bytes_fenced(&gp.to_le_bytes());
        }
        let row_bytes = Q38_QSA_N_KV * Q38_QSA_HD * size_of::<u16>();
        let b_ref = &mut *b;
        let mut final_eff = w;
        for (l_idx, layer) in self.layers.iter().enumerate() {
            let Some(qsa_idx) = b_ref.qsa_slot_of_layer[l_idx] else {
                continue;
            };
            let AttentionBranchGpu::Qsa {
                k_cache_fp16,
                v_cache_fp16,
                ..
            } = &layer.attn
            else {
                continue;
            };
            let total_toks = b_ref.stores[qsa_idx].total_tokens;
            b_ref.stores[qsa_idx].select_top_k_blocks(
                &b_ref.last_q_per_kv_head[qsa_idx],
                total_toks,
                &mut b_ref.sel_blocks,
            );
            let eff_len = b_ref.stores[qsa_idx].materialize_working_set_f16(
                &b_ref.sel_blocks,
                total_toks,
                &mut b_ref.stage_k,
                &mut b_ref.stage_v,
            );
            final_eff = eff_len;
            let bytes = eff_len * row_bytes;
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                        k_cache_fp16.ptr,
                        b_ref.stage_k.as_ptr().cast(),
                        bytes,
                        self.ctx.compute_stream,
                    ),
                    "HtoD(q38_basin_kv_compact_k)",
                )?;
                check_cu(
                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                        v_cache_fp16.ptr,
                        b_ref.stage_v.as_ptr().cast(),
                        bytes,
                        self.ctx.compute_stream,
                    ),
                    "HtoD(q38_basin_kv_compact_v)",
                )?;
            }
        }
        b_ref.global_eff_pos = final_eff;
        drop(b);
        let gp = final_eff as i32;
        self.d_global_pos
            .copy_from_host_bytes_fenced(&gp.to_le_bytes())?;
        self.ctx.sync_compute()
    }

    fn forward_token_internal(&mut self, tok: u32, compute_logits: bool) -> Result<u32, String> {
        let ring_slot = self.host_pos % PLE_RING_SLOTS;
        let tok_slot_ptr = unsafe { self.tok_stage_ring.host_ptr.add(ring_slot * 16) };
        let stream = self.ctx.compute_stream;
        let can_use_graph = self.enable_cuda_graph
            && self.compact_expert_layers == 0
            && (self.fns.qsa_fast.is_some() || (self.host_pos + 1) <= 2051)
            && self.decode_graph.is_some();

        let all_vram_engram = self
            .engram_gpu
            .as_ref()
            .is_some_and(|eg| eg.all_shards_in_vram());

        if all_vram_engram {
            let (s0, s1, s2) = self.advance_ple_trigram(tok);
            let tri_i32 = [tok as i32, s0 as i32, s1 as i32, s2 as i32];
            unsafe {
                core::ptr::copy_nonoverlapping(tri_i32.as_ptr().cast::<u8>(), tok_slot_ptr, 16);
                check_cu(
                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                        self.d_token_in.ptr,
                        tok_slot_ptr.cast(),
                        16,
                        stream,
                    ),
                    "HtoD(token_and_trigram_in)",
                )?;
            }
            if can_use_graph {
                if compute_logits {
                    self.decode_graph.as_ref().unwrap().replay()?;
                    self.logits_dirty.set(
                        self.cert_head
                            .as_ref()
                            .is_some_and(|ch| ch.should_dispatch(1)),
                    );
                } else {
                    self.prefill_graph.as_ref().unwrap().replay()?;
                }
            } else {
                self.enqueue_all_48_layers(stream, compute_logits, false)?;
            }
        } else if self.engram_gpu.is_some() {
            // Host Pinned / Hybrid (`B = 1`): stage `1.75 KiB` (`5.71x` < `10.24 KiB`) raw Q4+BF16
            // rows on CPU (0 FP32 ops, 0 `27.6 GiB` GPU IOMMU walks!) and unpack in VRAM on `ple_stream`.
            let compact_src = self.stage_compact16_ple_into_ring_slot(tok, ring_slot)?;
            let eg = self.engram_gpu.as_ref().unwrap();
            let d_compact_ptr = eg.d_single_compact16.ptr;
            let ple_stream = eg.ple_stream;
            unsafe {
                core::ptr::copy_nonoverlapping(
                    (tok as i32).to_le_bytes().as_ptr(),
                    tok_slot_ptr,
                    4,
                );
            }
            if can_use_graph {
                if compute_logits {
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                d_compact_ptr,
                                compact_src.cast(),
                                COMPACT16_PLE_BYTES,
                                ple_stream,
                            ),
                            "HtoD(compact16 ple_stream)",
                        )?;
                    }
                    eg.launch_unpack_compact16(
                        ple_stream,
                        self.pdl,
                        d_compact_ptr,
                        self.d_ple_emb.ptr,
                    )?;
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuEventRecord)(self.ple_ready_event, ple_stream),
                            "cuEventRecord(ple_ready compact16)",
                        )?;
                        check_cu(
                            (self.ctx.api.cuStreamWaitEvent)(stream, self.ple_ready_event, 0),
                            "cuStreamWaitEvent(ple_ready compact16)",
                        )?;
                        check_cu(
                            (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                self.d_token_in.ptr,
                                tok_slot_ptr.cast(),
                                4,
                                stream,
                            ),
                            "HtoD(token_in)",
                        )?;
                    }
                    self.decode_graph.as_ref().unwrap().replay()?;
                    self.logits_dirty.set(
                        self.cert_head
                            .as_ref()
                            .is_some_and(|ch| ch.should_dispatch(1)),
                    );
                } else {
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                d_compact_ptr,
                                compact_src.cast(),
                                COMPACT16_PLE_BYTES,
                                stream,
                            ),
                            "HtoD(compact16 prefill)",
                        )?;
                    }
                    eg.launch_unpack_compact16(
                        stream,
                        self.pdl,
                        d_compact_ptr,
                        self.d_ple_emb.ptr,
                    )?;
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                self.d_token_in.ptr,
                                tok_slot_ptr.cast(),
                                4,
                                stream,
                            ),
                            "HtoD(token_in)",
                        )?;
                    }
                    self.prefill_graph.as_ref().unwrap().replay()?;
                }
            } else if compute_logits {
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                            d_compact_ptr,
                            compact_src.cast(),
                            COMPACT16_PLE_BYTES,
                            ple_stream,
                        ),
                        "HtoD(compact16 non-graph)",
                    )?;
                }
                eg.launch_unpack_compact16(
                    ple_stream,
                    self.pdl,
                    d_compact_ptr,
                    self.d_ple_emb.ptr,
                )?;
                unsafe {
                    check_cu(
                        (self.ctx.api.cuEventRecord)(self.ple_ready_event, ple_stream),
                        "cuEventRecord(ple_ready non-graph)",
                    )?;
                    check_cu(
                        (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                            self.d_token_in.ptr,
                            tok_slot_ptr.cast(),
                            4,
                            stream,
                        ),
                        "HtoD(token_in)",
                    )?;
                }
                self.enqueue_all_48_layers(stream, true, true)?;
            } else {
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                            d_compact_ptr,
                            compact_src.cast(),
                            COMPACT16_PLE_BYTES,
                            stream,
                        ),
                        "HtoD(compact16 fifo)",
                    )?;
                }
                eg.launch_unpack_compact16(stream, self.pdl, d_compact_ptr, self.d_ple_emb.ptr)?;
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                            self.d_token_in.ptr,
                            tok_slot_ptr.cast(),
                            4,
                            stream,
                        ),
                        "HtoD(token_in)",
                    )?;
                }
                self.enqueue_all_48_layers(stream, false, false)?;
            }
        } else {
            let ple_src = self.decode_ple_into_ring_slot(tok, ring_slot)?;
            unsafe {
                core::ptr::copy_nonoverlapping(
                    (tok as i32).to_le_bytes().as_ptr(),
                    tok_slot_ptr,
                    4,
                );
            }
            if can_use_graph {
                if compute_logits {
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                self.d_ple_emb.ptr,
                                ple_src.cast(),
                                Q38_D * 4,
                                self.ctx.h2d_stream,
                            ),
                            "HtoD(ple_emb h2d)",
                        )?;
                        check_cu(
                            (self.ctx.api.cuEventRecord)(self.ple_ready_event, self.ctx.h2d_stream),
                            "cuEventRecord(ple_ready)",
                        )?;
                        check_cu(
                            (self.ctx.api.cuStreamWaitEvent)(stream, self.ple_ready_event, 0),
                            "cuStreamWaitEvent(ple_ready)",
                        )?;
                        check_cu(
                            (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                self.d_token_in.ptr,
                                tok_slot_ptr.cast(),
                                4,
                                stream,
                            ),
                            "HtoD(token_in)",
                        )?;
                    }
                    self.decode_graph.as_ref().unwrap().replay()?;
                } else {
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                self.d_ple_emb.ptr,
                                ple_src.cast(),
                                Q38_D * 4,
                                stream,
                            ),
                            "HtoD(ple_emb prefill)",
                        )?;
                        check_cu(
                            (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                self.d_token_in.ptr,
                                tok_slot_ptr.cast(),
                                4,
                                stream,
                            ),
                            "HtoD(token_in)",
                        )?;
                    }
                    self.prefill_graph.as_ref().unwrap().replay()?;
                }
            } else if compute_logits {
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                            self.d_ple_emb.ptr,
                            ple_src.cast(),
                            Q38_D * 4,
                            self.ctx.h2d_stream,
                        ),
                        "HtoD(ple_emb)",
                    )?;
                    check_cu(
                        (self.ctx.api.cuEventRecord)(self.ple_ready_event, self.ctx.h2d_stream),
                        "cuEventRecord(ple_ready)",
                    )?;
                    check_cu(
                        (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                            self.d_token_in.ptr,
                            tok_slot_ptr.cast(),
                            4,
                            stream,
                        ),
                        "HtoD(token_in)",
                    )?;
                }
                self.enqueue_all_48_layers(stream, true, true)?;
            } else {
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                            self.d_ple_emb.ptr,
                            ple_src.cast(),
                            Q38_D * 4,
                            stream,
                        ),
                        "HtoD(ple_emb fifo)",
                    )?;
                    check_cu(
                        (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                            self.d_token_in.ptr,
                            tok_slot_ptr.cast(),
                            4,
                            stream,
                        ),
                        "HtoD(token_in)",
                    )?;
                }
                self.enqueue_all_48_layers(stream, false, false)?;
            }
        }

        let mut next_tok = 0u32;
        if compute_logits {
            self.ctx.sync_compute()?;
            let mut out_i32 = 0i32;
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyDtoH_v2)(
                        (&mut out_i32 as *mut i32).cast(),
                        self.d_token_out.ptr,
                        4,
                    ),
                    "DtoH(token_out)",
                )?;
            }
            next_tok = out_i32 as u32;
        }

        self.host_pos += 1;
        if let Some(ref bkv) = self.basin_kv {
            bkv.borrow_mut().global_eff_pos += 1;
        }
        Ok(next_tok)
    }
}

impl Qwen38GpuEngine {
    /// Handles the MTP drafter (`qwen38_mtp`) borrows: the CUDA context, the `[4, 2560]` HC state
    /// after the last layer (`d_hc`, valid after each forward), the embedding table (host-mapped),
    /// the LM head and the mapped shards.
    pub fn mtp_view(
        &self,
    ) -> (
        Arc<CudaContextHandle>,
        CUdeviceptr,
        crate::qwen38_mtp::Q4Ref,
        crate::qwen38_mtp::Q4Ref,
        &ShardedSafeTensors,
    ) {
        let (embed, lm_head) = crate::qwen38_mtp::Qwen38MtpDrafter::target_q4_refs(self);
        (
            Arc::clone(&self.ctx),
            self.d_hc.ptr,
            embed,
            lm_head,
            &self.sharded_mmap,
        )
    }
}

#[cfg(test)]
mod tests {
    #[test]
    #[ignore = "requires a mixed-placement CUDA device and LEANSONIC_Q38_MODEL"]
    fn mixed_kv_growth_preserves_live_logits() -> Result<(), String> {
        use super::*;
        let model = std::env::var("LEANSONIC_Q38_MODEL").map_err(|e| e.to_string())?;
        let mut target = Qwen38GpuEngine::load_from_dir_with_opts(model, 16_384, true)?;
        assert_eq!(target.resident_expert_layers, 0);
        assert_eq!(target.mixed_expert_layers, Q38_LAYERS);
        let prompt: Vec<_> = (0..33).map(|i| 100 + 7 * i).collect();
        let suffix = [1206, 803, 314, 411, 1654, 30, 271, 198];
        let mut reference = Vec::new();
        for grow in [false, true] {
            target.reset()?;
            target.prefill_tokens(&prompt)?;
            if grow {
                let before = (target.current_pos(), target.ple_tail_state());
                let hot = target.hot_resident_experts;
                let (free, _) = target.ctx.mem_info()?;
                let guard = DeviceBuf::alloc_uninit(&target.ctx, free.saturating_sub(128 << 20))?;
                target.ensure_kv_capacity(16_384)?;
                assert_eq!(before, (target.current_pos(), target.ple_tail_state()));
                assert!(target.hot_resident_experts < hot);
                let after = target.hot_resident_experts;
                target.ensure_kv_capacity(16_384)?;
                assert_eq!(after, target.hot_resident_experts);
                eprintln!("hot experts {hot} -> {after}, live position {}", before.0);
                drop(guard);
            }
            for (step, token) in suffix.iter().enumerate() {
                let top = target.forward_greedy_token(*token)?;
                let values = target.read_last_logits()?;
                assert!(values.iter().all(|v| v.is_finite()));
                let bits: Vec<_> = values.iter().map(|v| v.to_bits()).collect();
                if grow {
                    let (old_top, old_bits) = &reference[step];
                    assert_eq!(*old_top, top, "top token at step {step}");
                    assert!(*old_bits == bits, "full logits at step {step}");
                } else {
                    reference.push((top, bits));
                }
            }
        }
        Ok(())
    }

    /// Exact-size `compute-sanitizer --tool memcheck --padding 65536` harness for every
    /// `kernels/qwen38_sm120.cu` kernel (#179, #248, #249): each launch gets buffers of exactly
    /// the documented shape, with indices at the last row / expert / position, so any over-read or
    /// over-write lands in the sanitizer's padding. `short = true` drops the last row of each
    /// case's key buffer (the planted fault); `LEANSONIC_EXACT_ONLY=<kernel>` runs one kernel.
    mod exact_size {
        use super::super::*;

        struct Lcg(u64);
        impl Lcg {
            fn next(&mut self) -> u32 {
                self.0 = self
                    .0
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (self.0 >> 33) as u32
            }
        }

        fn only() -> Option<String> {
            std::env::var("LEANSONIC_EXACT_ONLY").ok()
        }

        fn module(ctx: &Arc<CudaContextHandle>) -> Result<CUmodule, String> {
            let image: Vec<u8> = if let Some(cubin_path) = discover_qwen38_cubin() {
                let mut raw = std::fs::read(&cubin_path)
                    .map_err(|e| format!("read {}: {e}", cubin_path.display()))?;
                raw.push(0);
                raw
            } else {
                let header_nvrtc = CUDA_HEADER_SRC.replace("#include <stdint.h>", "");
                let inlined = prefill::inline_cuda(CUDA_QWEN38_SRC)
                    .replace("#include \"include/leansonic_verified.cuh\"", &header_nvrtc);
                let inlined = crate::certified_head::inline_cuda(&inlined);
                compile_cuda_to_ptx_nvrtc(&inlined, "compute_120a")?
            };
            let mut m: CUmodule = core::ptr::null_mut();
            unsafe {
                check_cu(
                    (ctx.api.cuModuleLoadData)(&mut m, image.as_ptr().cast()),
                    "load qwen38",
                )?
            };
            Ok(m)
        }

        fn run(
            ctx: &Arc<CudaContextHandle>,
            m: CUmodule,
            name: &str,
            grid: (u32, u32),
            block: u32,
            args: &mut [*mut c_void],
        ) -> Result<(), String> {
            run_smem(ctx, m, name, grid, block, 0, args)
        }

        fn run_smem(
            ctx: &Arc<CudaContextHandle>,
            m: CUmodule,
            name: &str,
            grid: (u32, u32),
            block: u32,
            smem: u32,
            args: &mut [*mut c_void],
        ) -> Result<(), String> {
            if only().is_some_and(|k| k != name) {
                return Ok(());
            }
            let c = CString::new(name).unwrap();
            let mut f: CUfunction = core::ptr::null_mut();
            unsafe {
                check_cu((ctx.api.cuModuleGetFunction)(&mut f, m, c.as_ptr()), name)?;
                if smem > 0 {
                    check_cu(
                        (ctx.api.cuFuncSetAttribute)(f, 8, smem as core::ffi::c_int),
                        name,
                    )?;
                }
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        f,
                        grid.0,
                        grid.1,
                        1,
                        block,
                        1,
                        1,
                        smem,
                        ctx.compute_stream,
                        args.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    name,
                )?;
            }
            ctx.sync_compute().map_err(|e| format!("{name}: {e}"))?;
            if matches!(
                name,
                "q38_moe_up_swiglu11_z24"
                    | "q38_moe_down_combine11_z24"
                    | "q38_moe_up_grouped_z24"
                    | "q38_moe_down_grouped_z24"
                    | "q38_moe_up_swiglu11_z24_bn"
                    | "q38_moe_down_combine11_z24_bn"
            ) {
                let rec_bytes = SW_Z24_PROJ_BYTES / Q38_EXP;
                let gpu_rec = DeviceBuf::alloc_zeroed(ctx, rec_bytes)?;
                let cpu_rec = PinnedHostBuf::alloc_zeroed(ctx, rec_bytes)?;
                let mut zero_ptr: u64 = 0;
                for addr in [gpu_rec.ptr, cpu_rec.dev_ptr] {
                    let tbl = DeviceBuf::from_host_bytes(ctx, &addr.to_ne_bytes().repeat(Q38_EXP))?;
                    let mut tbl_ptr = tbl.ptr;
                    let mut mixed_args = args.to_vec();
                    mixed_args[0] = (&mut tbl_ptr as *mut u64).cast();
                    mixed_args[1] = (&mut zero_ptr as *mut u64).cast();
                    mixed_args[2] = (&mut zero_ptr as *mut u64).cast();
                    if name.starts_with("q38_moe_up_") {
                        mixed_args[3] = (&mut tbl_ptr as *mut u64).cast();
                        mixed_args[4] = (&mut zero_ptr as *mut u64).cast();
                        mixed_args[5] = (&mut zero_ptr as *mut u64).cast();
                    }
                    unsafe {
                        check_cu(
                            (ctx.api.cuLaunchKernel)(
                                f,
                                grid.0,
                                grid.1,
                                1,
                                block,
                                1,
                                1,
                                0,
                                ctx.compute_stream,
                                mixed_args.as_mut_ptr(),
                                core::ptr::null_mut(),
                            ),
                            name,
                        )?;
                    }
                    ctx.sync_compute()
                        .map_err(|e| format!("{name} (mixed): {e}"))?;
                }
            }
            Ok(())
        }

        fn noise(
            ctx: &Arc<CudaContextHandle>,
            rng: &mut Lcg,
            n: usize,
        ) -> Result<DeviceBuf, String> {
            let bytes: Vec<u8> = (0..n).map(|_| rng.next() as u8).collect();
            DeviceBuf::from_host_bytes(ctx, &bytes)
        }

        fn floats(
            ctx: &Arc<CudaContextHandle>,
            rng: &mut Lcg,
            n: usize,
        ) -> Result<DeviceBuf, String> {
            let bytes: Vec<u8> = (0..n)
                .flat_map(|_| ((rng.next() % 10_000) as f32 / 10_000.0 - 0.5).to_le_bytes())
                .collect();
            DeviceBuf::from_host_bytes(ctx, &bytes)
        }

        fn ints(ctx: &Arc<CudaContextHandle>, v: &[i32]) -> Result<DeviceBuf, String> {
            DeviceBuf::from_host_bytes(
                ctx,
                &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>(),
            )
        }

        fn zeros(ctx: &Arc<CudaContextHandle>, n: usize) -> Result<DeviceBuf, String> {
            DeviceBuf::alloc_zeroed(ctx, n)
        }

        #[allow(clippy::too_many_arguments)]
        fn q4_case(
            ctx: &Arc<CudaContextHandle>,
            m: CUmodule,
            rng: &mut Lcg,
            rows: usize,
            cols: usize,
            mode: i32,
            short: usize,
        ) -> Result<(), String> {
            let w = noise(ctx, rng, (rows - short) * (cols / 32) * 16)?;
            let sc = noise(ctx, rng, rows * (cols / 64) * 4)?;
            let bi = noise(ctx, rng, rows * (cols / 64) * 4)?;
            let x = floats(ctx, rng, cols)?;
            let y = zeros(ctx, rows * 4)?;
            let (mut pw, mut ps, mut pb, mut px, mut py) = (w.ptr, sc.ptr, bi.ptr, x.ptr, y.ptr);
            let (mut r, mut c, mut md) = (rows as i32, cols as i32, mode);
            let grid = ((rows as u32).div_ceil(8), 1);
            if cols == Q38_HC_D {
                run(
                    ctx,
                    m,
                    "q38_q4_gemv_10k",
                    grid,
                    256,
                    &mut kargs![pw, ps, pb, px, py, r, md],
                )?;
            } else {
                run(
                    ctx,
                    m,
                    "q38_q4_gemv",
                    grid,
                    256,
                    &mut kargs![pw, ps, pb, px, py, r, c, md],
                )?;
                if cols == Q38_D {
                    run(
                        ctx,
                        m,
                        "q38_q4_gemv_2560",
                        grid,
                        256,
                        &mut kargs![pw, ps, pb, px, py, r, md],
                    )?;
                }
            }
            Ok(())
        }

        include!("qwen38_prefill_exact.rs");
        include!("qwen38_qsa_exact.rs");
        include!("qwen38_gdn_wy_exact.rs");

        fn cases(short: bool) -> Result<(), String> {
            let ctx = CudaContextHandle::init(0)?;
            let ctx = &ctx;
            let m = module(ctx)?;
            wide_cases(ctx, m, short)?;
            if only().is_some_and(|k| WIDE_KERNELS.contains(&k.as_str())) {
                return Ok(());
            }
            qsa_fast_cases(ctx, m, short)?;
            if only().is_some_and(|k| QSA_FAST_KERNELS.contains(&k.as_str())) {
                return Ok(());
            }
            gdn_wy_cases(ctx, m, short)?;
            if only().is_some_and(|k| GDN_WY_KERNELS.contains(&k.as_str())) {
                return Ok(());
            }
            let mut rng = Lcg(41);
            let rng = &mut rng;
            let s = usize::from(short);
            let (d, hcd) = (Q38_D, Q38_HC_D);

            // Embedding: `[vocab, 80]` u128 codes + `[vocab, 40]` scale / bias words, last token.
            {
                let w = noise(ctx, rng, (Q38_VOCAB - s) * 80 * 16)?;
                let sc = noise(ctx, rng, Q38_VOCAB * 40 * 4)?;
                let bi = noise(ctx, rng, Q38_VOCAB * 40 * 4)?;
                let tok = ints(ctx, &[Q38_VOCAB as i32 - 1])?;
                let out = zeros(ctx, hcd * 4)?;
                let (mut pw, mut ps, mut pb, mut pt, mut po) =
                    (w.ptr, sc.ptr, bi.ptr, tok.ptr, out.ptr);
                run(
                    ctx,
                    m,
                    "q38_embed_init_hc4",
                    (10, 1),
                    256,
                    &mut kargs![pw, ps, pb, pt, po],
                )?;
            }

            // Q4 GEMVs (`q38_q4_gemv`, `q38_q4_gemv_2560`, `q38_q4_gemv_10k`) across all shapes + 17-row tail.
            for (rows, cols, mode) in [
                (320, hcd, 1),
                (4, hcd, 0),
                (hcd, 320, 2),
                (16_480, d, 0),
                (d, 6144, 0),
                (13_952, d, 0),
                (5 * d, d, 0),
                (17, 6144, 1),
                (19, d, 2),
                (Q38_VOCAB, d, 0),
            ] {
                q4_case(ctx, m, rng, rows, cols, mode, s)?;
            }

            // HC pre / post (both original + fused/vectorized) and PLE inject.
            {
                let hc = floats(ctx, rng, 4 * d - s * 4)?;
                let gamma = floats(ctx, rng, 4 * d)?;
                let normed = zeros(ctx, 4 * d * 4)?;
                let (mut ph, mut pg, mut pn) = (hc.ptr, gamma.ptr, normed.ptr);
                run(ctx, m, "q38_hc_norm4", (4, 1), 256, &mut kargs![ph, pg, pn])?;

                // Fused `q38_hc_down_inj_10k` (both `has_inject = 1` and `0`)
                {
                    let dw = noise(ctx, rng, (320 - s) * 320 * 16)?;
                    let dsc = noise(ctx, rng, 320 * 160 * 4)?;
                    let dbi = noise(ctx, rng, 320 * 160 * 4)?;
                    let iw = noise(ctx, rng, (4 - s) * 320 * 16)?;
                    let isc = noise(ctx, rng, 4 * 160 * 4)?;
                    let ibi = noise(ctx, rng, 4 * 160 * 4)?;
                    let hc_norm_in = floats(ctx, rng, hcd)?;
                    let low_out = zeros(ctx, 320 * 4)?;
                    let inj4_out = zeros(ctx, 4 * 4)?;
                    let (mut pdw, mut pds, mut pdb) = (dw.ptr, dsc.ptr, dbi.ptr);
                    let (mut piw, mut pis, mut pib) = (iw.ptr, isc.ptr, ibi.ptr);
                    let (mut pni, mut plo, mut pio4) = (hc_norm_in.ptr, low_out.ptr, inj4_out.ptr);
                    let mut hi1 = 1i32;
                    run(
                        ctx,
                        m,
                        "q38_hc_down_inj_10k",
                        (81, 1),
                        256,
                        &mut kargs![pdw, pds, pdb, piw, pis, pib, pni, plo, pio4, hi1],
                    )?;
                    let mut hi0 = 0i32;
                    let mut null_p = 0u64;
                    run(
                        ctx,
                        m,
                        "q38_hc_down_inj_10k",
                        (80, 1),
                        256,
                        &mut kargs![pdw, pds, pdb, null_p, null_p, null_p, pni, plo, pio4, hi0],
                    )?;

                    // Fused `q38_hc_up_mix4`
                    let uw = noise(ctx, rng, (hcd - s) * 10 * 16)?;
                    let usc = noise(ctx, rng, hcd * 5 * 4)?;
                    let ubi = noise(ctx, rng, hcd * 5 * 4)?;
                    let mixed_f = zeros(ctx, d * 4)?;
                    let (mut puw, mut pus, mut pub_, mut pmf) =
                        (uw.ptr, usc.ptr, ubi.ptr, mixed_f.ptr);
                    run(
                        ctx,
                        m,
                        "q38_hc_up_mix4",
                        (320, 1),
                        256,
                        &mut kargs![puw, pus, pub_, plo, pni, pmf],
                    )?;
                }

                let up = floats(ctx, rng, 4 * d - s)?;
                let mixed = zeros(ctx, d * 4)?;
                let (mut pu, mut pm) = (up.ptr, mixed.ptr);
                run(ctx, m, "q38_hc_mix4", (10, 1), 256, &mut kargs![pn, pu, pm])?;
                let branch = floats(ctx, rng, d - s * 4)?;
                let inj = floats(ctx, rng, 4)?;
                let (mut pbr, mut pi) = (branch.ptr, inj.ptr);
                run(
                    ctx,
                    m,
                    "q38_hc_inject4",
                    (40, 1),
                    256,
                    &mut kargs![ph, pbr, pi],
                )?;
                run(
                    ctx,
                    m,
                    "q38_hc_inject4_vec",
                    (3, 1),
                    256,
                    &mut kargs![ph, pbr, pi],
                )?;

                run(
                    ctx,
                    m,
                    "q38_hc_inject_and_norm4",
                    (4, 1),
                    256,
                    &mut kargs![ph, pbr, pi, pg, pn],
                )?;

                let kv = floats(ctx, rng, 5 * d)?;
                let (nk, nq, nc) = (
                    floats(ctx, rng, 4 * d)?,
                    floats(ctx, rng, 4 * d)?,
                    floats(ctx, rng, 4 * d)?,
                );
                let cw = floats(ctx, rng, 4 * 4 * d)?;
                let hist = floats(ctx, rng, 9 * hcd - s)?;
                let pos = ints(ctx, &[1_000_003])?;
                let (mut pk, mut pv) = (kv.ptr, kv.ptr + (4 * d * 4) as u64);
                let (mut pnk, mut pnq, mut pnc, mut pcw, mut phi, mut pp) =
                    (nk.ptr, nq.ptr, nc.ptr, cw.ptr, hist.ptr, pos.ptr);
                run(
                    ctx,
                    m,
                    "q38_ple_inject",
                    (4, 1),
                    256,
                    &mut kargs![ph, pk, pv, pnk, pnq, pnc, pcw, phi, pp],
                )?;
            }

            // GDN: conv over `[10240]` channels, recurrent step over 48 V-heads.
            {
                let raw = floats(ctx, rng, hcd)?;
                let cw = floats(ctx, rng, 4 * hcd)?;
                let hist = floats(ctx, rng, 3 * hcd - s)?;
                let conv = zeros(ctx, hcd * 4)?;
                let (mut pr, mut pc, mut ph, mut po) = (raw.ptr, cw.ptr, hist.ptr, conv.ptr);
                run(
                    ctx,
                    m,
                    "q38_gdn_conv_silu",
                    (40, 1),
                    256,
                    &mut kargs![pr, pc, ph, po],
                )?;
                let zba = floats(ctx, rng, 6240)?;
                let (al, dt, nw) = (
                    floats(ctx, rng, 48)?,
                    floats(ctx, rng, 48)?,
                    floats(ctx, rng, 128)?,
                );
                let state = floats(ctx, rng, 48 * 128 * 128 - s)?;
                let out = zeros(ctx, 6144 * 4)?;
                let (mut pz, mut pa, mut pd, mut pn, mut ps, mut pout) =
                    (zba.ptr, al.ptr, dt.ptr, nw.ptr, state.ptr, out.ptr);
                for mut gate in [0i32, 1] {
                    run(
                        ctx,
                        m,
                        "q38_gdn_recurrent_step",
                        (48, 1),
                        128,
                        &mut kargs![po, pz, pa, pd, pn, gate, ps, pout],
                    )?;
                }
            }

            // QSA at the last cache row: `max_ctx = 4100` (1025 key blocks > 512).
            {
                let max_ctx = 4100usize;
                let n_blocks = max_ctx / 4;
                let proj = floats(ctx, rng, 13_952)?;
                let (qn, kn) = (floats(ctx, rng, 256)?, floats(ctx, rng, 256)?);
                let (iqn, ikn) = (floats(ctx, rng, 128)?, floats(ctx, rng, 128)?);
                let invf = floats(ctx, rng, 32)?;
                let pos = ints(ctx, &[max_ctx as i32 - 1])?;
                let (qrot, qgate) = (zeros(ctx, 24 * 256 * 4)?, zeros(ctx, 24 * 256 * 4)?);
                let kc = noise(ctx, rng, (max_ctx - s) * 512 * 2)?;
                let vc = noise(ctx, rng, max_ctx * 512 * 2)?;
                let iq = zeros(ctx, 4 * 128 * 4)?;
                let irk = zeros(ctx, max_ctx * 128 * 4)?;
                let ibk = floats(ctx, rng, n_blocks * 128)?;
                let (mut pp, mut pqn, mut pkn, mut piq, mut pik, mut pif, mut ppos) = (
                    proj.ptr, qn.ptr, kn.ptr, iqn.ptr, ikn.ptr, invf.ptr, pos.ptr,
                );
                let (mut pqr, mut pqg, mut pkc, mut pvc, mut pio, mut pirk, mut pibk) = (
                    qrot.ptr, qgate.ptr, kc.ptr, vc.ptr, iq.ptr, irk.ptr, ibk.ptr,
                );
                run(
                    ctx,
                    m,
                    "q38_qsa_prep_and_cache",
                    (31, 1),
                    256,
                    &mut kargs![
                        pp, pqn, pkn, piq, pik, pif, ppos, pqr, pqg, pkc, pvc, pio, pirk, pibk
                    ],
                )?;
                let scores = zeros(ctx, (n_blocks - s) * 4)?;
                let mask = zeros(ctx, n_blocks * 4)?;
                let (mut psc, mut pmask, mut nb) = (scores.ptr, mask.ptr, n_blocks as i32);
                run(
                    ctx,
                    m,
                    "q38_qsa_score_blocks",
                    ((n_blocks as u32).div_ceil(8), 1),
                    256,
                    &mut kargs![pio, pibk, nb, psc],
                )?;
                run(
                    ctx,
                    m,
                    "q38_qsa_select_top512",
                    (1, 1),
                    256,
                    &mut kargs![psc, nb, pmask],
                )?;
                let out = zeros(ctx, 24 * 256 * 4)?;
                let mut pout = out.ptr;
                for mut use_mask in [0i32, 1] {
                    run(
                        ctx,
                        m,
                        "q38_qsa_attn",
                        (24, 1),
                        256,
                        &mut kargs![pqr, pqg, pkc, pvc, pmask, ppos, use_mask, pout],
                    )?;
                }
            }

            // Router + Top-10 + MoE (both raw BF16 and Z24 24-bit lossless): expert 511 selected.
            {
                let rw = noise(ctx, rng, (Q38_EXP - s) * 320 * 16)?;
                let x = floats(ctx, rng, d)?;
                let logits = zeros(ctx, Q38_EXP * 4)?;
                let (mut prw, mut px, mut pl) = (rw.ptr, x.ptr, logits.ptr);
                run(
                    ctx,
                    m,
                    "q38_bf16_router_512",
                    (64, 1),
                    256,
                    &mut kargs![prw, px, pl],
                )?;
                let lg = floats(ctx, rng, Q38_EXP - s)?;
                let ids_out = zeros(ctx, 10 * 4)?;
                let wts = floats(ctx, rng, 11)?;
                let (mut plg, mut pid, mut pwt) = (lg.ptr, ids_out.ptr, wts.ptr);
                run(
                    ctx,
                    m,
                    "q38_softmax_topk10",
                    (1, 1),
                    256,
                    &mut kargs![plg, pid, pwt],
                )?;

                // The winning lists span several warps. Underflowed zeros must
                // still win ties in expert-ID order once the four peaks are gone.
                if !short && only().is_none_or(|k| k == "q38_softmax_topk10") {
                    let mut tied = [-200.0f32; Q38_EXP];
                    for id in [63, 64, 128, 511] {
                        tied[id] = 0.0;
                    }
                    let input = DeviceBuf::from_host_bytes(ctx, f32_slice_bytes(&tied))?;
                    let mut ptr = input.ptr;
                    run(
                        ctx,
                        m,
                        "q38_softmax_topk10",
                        (1, 1),
                        256,
                        &mut kargs![ptr, pid, pwt],
                    )?;
                    let mut ids = [0f32; 10];
                    ids_out.copy_to_host_f32(&mut ids)?;
                    assert_eq!(ids.map(f32::to_bits), [63, 64, 128, 511, 0, 1, 2, 3, 4, 5]);
                    let mut weights = [0f32; 11];
                    wts.copy_to_host_f32(&mut weights)?;
                    assert_eq!(&weights[..4], &[0.25; 4]);
                    assert_eq!(&weights[4..10], &[0.0; 6]);
                }

                let sel = ints(ctx, &[511, 0, 7, 300, 511, 64, 2, 499, 128, 510])?;
                let sh_gu = noise(ctx, rng, 1281 * 80 * 16)?;
                let (sh_sc, sh_bi) = (
                    noise(ctx, rng, 1281 * 40 * 4)?,
                    noise(ctx, rng, 1281 * 40 * 4)?,
                );
                let sh_d = noise(ctx, rng, d * 20 * 16)?;
                let (sh_dsc, sh_dbi) = (noise(ctx, rng, d * 10 * 4)?, noise(ctx, rng, d * 10 * 4)?);
                let act = zeros(ctx, 11 * Q38_MOE_FF * 4)?;
                let out = zeros(ctx, d * 4)?;
                for (experts, compact) in [(Q38_EXP, 0i32), (Q38_TOP_K, 1)] {
                    let gw = noise(ctx, rng, (experts * 640 - s) * 80 * 16)?;
                    let uw = noise(ctx, rng, experts * 640 * 80 * 16)?;
                    let gsc = noise(ctx, rng, experts * 640 * 40 * 4)?;
                    let gbi = noise(ctx, rng, experts * 640 * 40 * 4)?;
                    let usc = noise(ctx, rng, experts * 640 * 40 * 4)?;
                    let ubi = noise(ctx, rng, experts * 640 * 40 * 4)?;
                    let (mut pgw, mut pgs, mut pgb, mut puw, mut pus, mut pub_) =
                        (gw.ptr, gsc.ptr, gbi.ptr, uw.ptr, usc.ptr, ubi.ptr);
                    let (mut psw, mut pss, mut psb, mut px2, mut psel, mut pw2, mut pa) = (
                        sh_gu.ptr, sh_sc.ptr, sh_bi.ptr, x.ptr, sel.ptr, wts.ptr, act.ptr,
                    );
                    let mut cmp = compact;
                    run(
                        ctx,
                        m,
                        "q38_moe_up_swiglu11",
                        (160, 11),
                        256,
                        &mut kargs![
                            pgw, pgs, pgb, puw, pus, pub_, psw, pss, psb, px2, psel, cmp, pw2, pa
                        ],
                    )?;
                    if compact == 0 {
                        let glo = noise(ctx, rng, experts * 640 * 40 * 4)?;
                        let ghi = noise(ctx, rng, experts * 640 * 20 * 4)?;
                        let ulo = noise(ctx, rng, experts * 640 * 40 * 4)?;
                        let uhi = noise(ctx, rng, experts * 640 * 20 * 4)?;
                        let (mut pglo, mut pghi, mut pulo, mut puhi) =
                            (glo.ptr, ghi.ptr, ulo.ptr, uhi.ptr);
                        let mut up_bases = 0x76727672u32;
                        run(
                            ctx,
                            m,
                            "q38_moe_up_swiglu11_z24",
                            (80, 11),
                            256,
                            &mut kargs![
                                pgw, pglo, pghi, puw, pulo, puhi, up_bases, psw, pss, psb, px2,
                                psel, pw2, pa
                            ],
                        )?;
                    }
                    drop((gw, uw, gsc, gbi, usc, ubi));
                    let dw = noise(ctx, rng, (experts * d - s) * 20 * 16)?;
                    let dsc = noise(ctx, rng, experts * d * 10 * 4)?;
                    let dbi = noise(ctx, rng, experts * d * 10 * 4)?;
                    let (mut pdw, mut pds, mut pdb, mut phw, mut phs, mut phb, mut po) = (
                        dw.ptr, dsc.ptr, dbi.ptr, sh_d.ptr, sh_dsc.ptr, sh_dbi.ptr, out.ptr,
                    );
                    run(
                        ctx,
                        m,
                        "q38_moe_down_combine11",
                        (320, 1),
                        256,
                        &mut kargs![pdw, pds, pdb, phw, phs, phb, pa, psel, cmp, pw2, po],
                    )?;
                    if compact == 0 {
                        let dlo = noise(ctx, rng, experts * d * 10 * 4)?;
                        let dhi = noise(ctx, rng, experts * d * 5 * 4)?;
                        let (mut pdlo, mut pdhi) = (dlo.ptr, dhi.ptr);
                        let mut dn_bases = 0x7672u32;
                        run(
                            ctx,
                            m,
                            "q38_moe_down_combine11_z24",
                            (320, 1),
                            128,
                            &mut kargs![
                                pdw, pdlo, pdhi, dn_bases, phw, phs, phb, pa, psel, pw2, po
                            ],
                        )?;
                    }
                }
            }

            // Greedy head: `[vocab]` logits (`q38_argmax_and_inc_pos` and `q38_argmax_fast`).
            {
                let logits = floats(ctx, rng, Q38_VOCAB - s * 4)?;
                let tok = zeros(ctx, 4)?;
                let pos = ints(ctx, &[7])?;
                let (mut pl, mut pt, mut pp) = (logits.ptr, tok.ptr, pos.ptr);
                run(
                    ctx,
                    m,
                    "q38_argmax_and_inc_pos",
                    (1, 1),
                    256,
                    &mut kargs![pl, pt, pp],
                )?;
                run(
                    ctx,
                    m,
                    "q38_argmax_fast",
                    (1, 1),
                    1024,
                    &mut kargs![pl, pt, pp],
                )?;
                run(ctx, m, "q38_inc_pos", (1, 1), 1, &mut kargs![pp])?;
                let mut pp_add = pos.ptr + (s * 16) as u64;
                let mut delta = 5i32;
                run(ctx, m, "q38_add_pos", (1, 1), 1, &mut kargs![pp_add, delta])?;
            }

            // Batched Prefill & Verify Kernels (`B = 5` ragged non-power-of-two batch!)
            {
                let b_cnt = 5usize;
                let mut bc = b_cnt as i32;
                let toks = ints(ctx, &[0, 7, 42, 1024, Q38_VOCAB as i32 - 1])?;
                let ew = noise(ctx, rng, (Q38_VOCAB - s) * 80 * 16)?;
                let esc = noise(ctx, rng, Q38_VOCAB * 40 * 4)?;
                let ebi = noise(ctx, rng, Q38_VOCAB * 40 * 4)?;
                let hc_b = zeros(ctx, b_cnt * hcd * 4)?;
                let (mut pew, mut pesc, mut pebi, mut ptoks, mut phcb) =
                    (ew.ptr, esc.ptr, ebi.ptr, toks.ptr, hc_b.ptr);
                run(
                    ctx,
                    m,
                    "q38_embed_init_hc4_batch",
                    (10, b_cnt as u32),
                    256,
                    &mut kargs![pew, pesc, pebi, ptoks, phcb],
                )?;
                drop((ew, esc, ebi));

                // `q38_q4_gemm_b8` (`19` rows × `2560` cols × `5` tokens)
                {
                    let rows = 19usize;
                    let w = noise(ctx, rng, (rows - s) * 80 * 16)?;
                    let sc = noise(ctx, rng, rows * 40 * 4)?;
                    let bi = noise(ctx, rng, rows * 40 * 4)?;
                    let xb = floats(ctx, rng, b_cnt * d)?;
                    let yb = zeros(ctx, b_cnt * rows * 4)?;
                    let (mut pw, mut psc, mut pbi, mut pxb, mut pyb) =
                        (w.ptr, sc.ptr, bi.ptr, xb.ptr, yb.ptr);
                    let (mut r_i, mut c_i, mut md) = (rows as i32, d as i32, 0i32);
                    run(
                        ctx,
                        m,
                        "q38_q4_gemm_b8",
                        (1, 1),
                        512,
                        &mut kargs![pw, psc, pbi, pxb, pyb, r_i, c_i, bc, md],
                    )?;
                }

                // Batched HC + PLE
                {
                    let hcb_in = floats(ctx, rng, b_cnt * hcd - s * 4)?;
                    let gam = floats(ctx, rng, hcd)?;
                    let norm_b = zeros(ctx, b_cnt * hcd * 4)?;
                    let (mut phin, mut pgam, mut pnb) = (hcb_in.ptr, gam.ptr, norm_b.ptr);
                    run(
                        ctx,
                        m,
                        "q38_hc_norm4_batch",
                        (4, b_cnt as u32),
                        256,
                        &mut kargs![phin, pgam, pnb],
                    )?;

                    let dw = noise(ctx, rng, (320 - s) * 320 * 16)?;
                    let dsc = noise(ctx, rng, 320 * 160 * 4)?;
                    let dbi = noise(ctx, rng, 320 * 160 * 4)?;
                    let iw = noise(ctx, rng, (4 - s) * 320 * 16)?;
                    let isc = noise(ctx, rng, 4 * 160 * 4)?;
                    let ibi = noise(ctx, rng, 4 * 160 * 4)?;
                    let low_b = zeros(ctx, b_cnt * 320 * 4)?;
                    let inj_b = zeros(ctx, b_cnt * 4 * 4)?;
                    let (mut pdw, mut pds, mut pdb) = (dw.ptr, dsc.ptr, dbi.ptr);
                    let (mut piw, mut pis, mut pib) = (iw.ptr, isc.ptr, ibi.ptr);
                    let (mut plb, mut pinjb) = (low_b.ptr, inj_b.ptr);
                    let mut hi1 = 1i32;
                    run(
                        ctx,
                        m,
                        "q38_hc_down_inj_10k_b4",
                        (41, 2),
                        256,
                        &mut kargs![pdw, pds, pdb, piw, pis, pib, pnb, plb, pinjb, bc, hi1],
                    )?;

                    let uw = noise(ctx, rng, (hcd - s) * 10 * 16)?;
                    let usc = noise(ctx, rng, hcd * 5 * 4)?;
                    let ubi = noise(ctx, rng, hcd * 5 * 4)?;
                    let mix_b = zeros(ctx, b_cnt * d * 4)?;
                    let (mut puw, mut pus, mut pub_, mut pmxb) =
                        (uw.ptr, usc.ptr, ubi.ptr, mix_b.ptr);
                    run(
                        ctx,
                        m,
                        "q38_hc_down_inj_10k_b9",
                        (41, 2),
                        256,
                        &mut kargs![pdw, pds, pdb, piw, pis, pib, pnb, plb, pinjb, bc, hi1],
                    )?;
                    run(
                        ctx,
                        m,
                        "q38_hc_up_mix4_b8",
                        (320, 1),
                        256,
                        &mut kargs![puw, pus, pub_, plb, pnb, pmxb, bc],
                    )?;
                    run(
                        ctx,
                        m,
                        "q38_hc_up_mix4_b9",
                        (320, 1),
                        256,
                        &mut kargs![puw, pus, pub_, plb, pnb, pmxb, bc],
                    )?;

                    let br_b = floats(ctx, rng, b_cnt * d - s * 4)?;
                    let mut pbrb = br_b.ptr;
                    run(
                        ctx,
                        m,
                        "q38_hc_inject4_vec_batch",
                        (3, b_cnt as u32),
                        256,
                        &mut kargs![phin, pbrb, pinjb],
                    )?;

                    let kv_b = floats(ctx, rng, b_cnt * 5 * d)?;
                    let (nk, nq, nc) = (
                        floats(ctx, rng, hcd)?,
                        floats(ctx, rng, hcd)?,
                        floats(ctx, rng, hcd)?,
                    );
                    let cw = floats(ctx, rng, 4 * hcd)?;
                    let hist = floats(ctx, rng, 9 * hcd - s)?;
                    let pos0 = ints(ctx, &[100])?;
                    let (mut pkvb, mut pnk, mut pnq, mut pnc, mut pcw, mut phist, mut ppos0) =
                        (kv_b.ptr, nk.ptr, nq.ptr, nc.ptr, cw.ptr, hist.ptr, pos0.ptr);
                    run(
                        ctx,
                        m,
                        "q38_ple_inject_seq_b",
                        (4, 1),
                        256,
                        &mut kargs![phcb, pkvb, pnk, pnq, pnc, pcw, phist, ppos0, bc],
                    )?;
                }

                // Batched GDN
                {
                    let gin_b = floats(ctx, rng, b_cnt * 16_480)?;
                    let cw = floats(ctx, rng, 4 * hcd)?;
                    let hist3 = floats(ctx, rng, 3 * hcd - s)?;
                    let qkv_c = zeros(ctx, b_cnt * hcd * 4)?;
                    let (mut pgin, mut pcw, mut ph3, mut pqkvc) =
                        (gin_b.ptr, cw.ptr, hist3.ptr, qkv_c.ptr);
                    run(
                        ctx,
                        m,
                        "q38_gdn_conv_silu_seq_b",
                        (40, 1),
                        256,
                        &mut kargs![pgin, pcw, ph3, pqkvc, bc],
                    )?;

                    let (al, dt, nw) = (
                        floats(ctx, rng, 48)?,
                        floats(ctx, rng, 48)?,
                        floats(ctx, rng, 128)?,
                    );
                    let st = floats(ctx, rng, 48 * 128 * 128 - s)?;
                    let gout = zeros(ctx, b_cnt * 6144 * 4)?;
                    let (mut pal, mut pdt, mut pnw, mut pst, mut pgout) =
                        (al.ptr, dt.ptr, nw.ptr, st.ptr, gout.ptr);
                    let mut sig = 1i32;
                    run(
                        ctx,
                        m,
                        "q38_gdn_recurrent_step_seq_b",
                        (48, 1),
                        128,
                        &mut kargs![pqkvc, pgin, pal, pdt, pnw, sig, bc, pst, pgout],
                    )?;
                }

                // Batched QSA at long context (`pos0 = 4095 .. 4099`, crossing 4-token block boundary!)
                {
                    let max_ctx = 4100usize;
                    let mstride = max_ctx / 4;
                    let qp_b = floats(ctx, rng, b_cnt * 13_952)?;
                    let (qn, kn, iqn, ikn, invf) = (
                        floats(ctx, rng, 256)?,
                        floats(ctx, rng, 256)?,
                        floats(ctx, rng, 128)?,
                        floats(ctx, rng, 128)?,
                        floats(ctx, rng, 32)?,
                    );
                    let pos0 = ints(ctx, &[(max_ctx - b_cnt) as i32])?;
                    let (qrot, qgate) =
                        (zeros(ctx, b_cnt * 6144 * 4)?, zeros(ctx, b_cnt * 6144 * 4)?);
                    let kc = noise(ctx, rng, (max_ctx - s) * 512 * 2)?;
                    let vc = noise(ctx, rng, max_ctx * 512 * 2)?;
                    let iqb = zeros(ctx, b_cnt * 512 * 4)?;
                    let irk = floats(ctx, rng, max_ctx * 128)?;
                    let ibk = floats(ctx, rng, (mstride - s) * 128)?;
                    let (mut pqp, mut pqn, mut pkn, mut piqn, mut pikn, mut pinvf, mut ppos0) = (
                        qp_b.ptr, qn.ptr, kn.ptr, iqn.ptr, ikn.ptr, invf.ptr, pos0.ptr,
                    );
                    let (mut pqr, mut pqg, mut pkc, mut pvc, mut piqb, mut pirk, mut pibk) = (
                        qrot.ptr, qgate.ptr, kc.ptr, vc.ptr, iqb.ptr, irk.ptr, ibk.ptr,
                    );
                    run(
                        ctx,
                        m,
                        "q38_qsa_prep_batch",
                        (31, b_cnt as u32),
                        256,
                        &mut kargs![
                            pqp, pqn, pkn, piqn, pinvf, ppos0, pqr, pqg, pkc, pvc, piqb, pirk
                        ],
                    )?;
                    run(
                        ctx,
                        m,
                        "q38_qsa_build_blocks_batch",
                        (b_cnt as u32, 1),
                        128,
                        &mut kargs![pirk, pikn, pinvf, ppos0, pibk],
                    )?;
                    let sc_b = zeros(ctx, (b_cnt * mstride - s) * 4)?;
                    let msk_b = ints(ctx, &vec![1i32; b_cnt * mstride])?;
                    let aout_b = zeros(ctx, b_cnt * 6144 * 4)?;
                    let (mut pscb, mut pmskb, mut paoutb, mut mst_i) =
                        (sc_b.ptr, msk_b.ptr, aout_b.ptr, mstride as i32);
                    run(
                        ctx,
                        m,
                        "q38_qsa_score_blocks_batch",
                        ((mstride as u32).div_ceil(8), b_cnt as u32),
                        256,
                        &mut kargs![piqb, pibk, ppos0, mst_i, pscb],
                    )?;
                    run(
                        ctx,
                        m,
                        "q38_qsa_select_top512_batch",
                        (1, b_cnt as u32),
                        256,
                        &mut kargs![pscb, ppos0, mst_i, pmskb],
                    )?;
                    run(
                        ctx,
                        m,
                        "q38_qsa_attn_batch",
                        (24, b_cnt as u32),
                        256,
                        &mut kargs![pqr, pqg, pkc, pvc, pmskb, ppos0, mst_i, paoutb],
                    )?;
                }

                // Batched Router + Grouped Active-Expert Z24 MoE + Batched ArgMax
                {
                    let rw = noise(ctx, rng, (Q38_EXP - s) * 320 * 16)?;
                    let xb = floats(ctx, rng, b_cnt * d)?;
                    let rlog_b = floats(ctx, rng, b_cnt * Q38_EXP - s)?;
                    let (mut prw, mut pxb, mut prlb) = (rw.ptr, xb.ptr, rlog_b.ptr);
                    run(
                        ctx,
                        m,
                        "q38_bf16_router_512_b4",
                        (64, 2),
                        256,
                        &mut kargs![prw, pxb, prlb, bc],
                    )?;
                    run(
                        ctx,
                        m,
                        "q38_bf16_router_512_b9",
                        (64, 1),
                        256,
                        &mut kargs![prw, pxb, prlb, bc],
                    )?;

                    let mut ids_vec = Vec::with_capacity(b_cnt * 10);
                    for t in 0..b_cnt {
                        ids_vec.extend_from_slice(&[
                            511,
                            0,
                            (t * 3 + 1) as i32,
                            300,
                            511,
                            64,
                            2,
                            499,
                            128,
                            510,
                        ]);
                    }
                    let sids_b = ints(ctx, &ids_vec)?;
                    let swts_b = floats(ctx, rng, b_cnt * 11)?;
                    let (mut psids, mut pswts) = (sids_b.ptr, swts_b.ptr);
                    run(
                        ctx,
                        m,
                        "q38_softmax_topk10_batch",
                        (1, b_cnt as u32),
                        256,
                        &mut kargs![prlb, psids, pswts],
                    )?;
                    // Re-seed `sids_b` so expert 511 is guaranteed active for exact-size boundary check!
                    let sids_511 = ints(ctx, &ids_vec)?;
                    let mut ps511 = sids_511.ptr;
                    let eoff = zeros(ctx, 513 * 4)?;
                    let epairs = zeros(ctx, (b_cnt * 10 - s) * 4)?;
                    let (mut peoff, mut pepairs) = (eoff.ptr, epairs.ptr);
                    run(
                        ctx,
                        m,
                        "q38_moe_build_plan_b64",
                        (1, 1),
                        512,
                        &mut kargs![ps511, bc, peoff, pepairs],
                    )?;

                    // Deterministic host-built active-expert plan (`expert 511` active!) for grouped MoE kernels
                    let mut counts = vec![0i32; 512];
                    for &e in &ids_vec {
                        counts[e as usize] += 1;
                    }
                    let mut offsets_vec = vec![0i32; 513];
                    for e in 0..512 {
                        offsets_vec[e + 1] = offsets_vec[e] + counts[e];
                    }
                    let mut cur = offsets_vec[..512].to_vec();
                    let mut pairs_vec = vec![0i32; b_cnt * 10];
                    for (idx, &e) in ids_vec.iter().enumerate() {
                        let b_i = (idx / 10) as i32;
                        let k_i = (idx % 10) as i32;
                        let slot = cur[e as usize] as usize;
                        cur[e as usize] += 1;
                        pairs_vec[slot] = (b_i << 8) | k_i;
                    }
                    let eoff_ok = ints(ctx, &offsets_vec)?;
                    let epairs_ok = ints(ctx, &pairs_vec)?;
                    let (mut peoff_ok, mut pep_ok) = (eoff_ok.ptr, epairs_ok.ptr);

                    let sh_gu = noise(ctx, rng, 1281 * 80 * 16)?;
                    let (sh_sc, sh_bi) = (
                        noise(ctx, rng, 1281 * 40 * 4)?,
                        noise(ctx, rng, 1281 * 40 * 4)?,
                    );
                    let act_b = zeros(ctx, b_cnt * 11 * Q38_MOE_FF * 4)?;
                    {
                        let gw = noise(ctx, rng, (Q38_EXP * 640 - s) * 80 * 16)?;
                        let uw = noise(ctx, rng, Q38_EXP * 640 * 80 * 16)?;
                        let glo = noise(ctx, rng, Q38_EXP * 640 * 40 * 4)?;
                        let ghi = noise(ctx, rng, Q38_EXP * 640 * 20 * 4)?;
                        let ulo = noise(ctx, rng, Q38_EXP * 640 * 40 * 4)?;
                        let uhi = noise(ctx, rng, Q38_EXP * 640 * 20 * 4)?;
                        let (mut pgw, mut pglo, mut pghi, mut puw, mut pulo, mut puhi) =
                            (gw.ptr, glo.ptr, ghi.ptr, uw.ptr, ulo.ptr, uhi.ptr);
                        let (mut psw, mut pss, mut psb, mut pactb) =
                            (sh_gu.ptr, sh_sc.ptr, sh_bi.ptr, act_b.ptr);
                        let mut up_bases = 0x76727672u32;
                        run(
                            ctx,
                            m,
                            "q38_moe_up_grouped_z24",
                            (80, 513),
                            512,
                            &mut kargs![
                                pgw, pglo, pghi, puw, pulo, puhi, up_bases, psw, pss, psb, pxb,
                                peoff_ok, pep_ok, bc, pswts, pactb
                            ],
                        )?;
                    }
                    {
                        let dw = noise(ctx, rng, (Q38_EXP * d - s) * 20 * 16)?;
                        let dlo = noise(ctx, rng, Q38_EXP * d * 10 * 4)?;
                        let dhi = noise(ctx, rng, Q38_EXP * d * 5 * 4)?;
                        let sh_d = noise(ctx, rng, d * 20 * 16)?;
                        let (sh_dsc, sh_dbi) =
                            (noise(ctx, rng, d * 10 * 4)?, noise(ctx, rng, d * 10 * 4)?);
                        let dpart = zeros(ctx, b_cnt * 11 * d * 4)?;
                        let mout_b = zeros(ctx, (b_cnt * d - s) * 4)?;
                        let (mut pdw, mut pdlo, mut pdhi, mut phd, mut phds, mut phdb) =
                            (dw.ptr, dlo.ptr, dhi.ptr, sh_d.ptr, sh_dsc.ptr, sh_dbi.ptr);
                        let (mut pactb, mut pdpart, mut pmout) = (act_b.ptr, dpart.ptr, mout_b.ptr);
                        let mut dn_bases = 0x7672u32;
                        run(
                            ctx,
                            m,
                            "q38_moe_down_grouped_z24",
                            (40, 513),
                            256,
                            &mut kargs![
                                pdw, pdlo, pdhi, dn_bases, phd, phds, phdb, pactb, peoff_ok,
                                pep_ok, pswts, bc, pdpart
                            ],
                        )?;
                        run(
                            ctx,
                            m,
                            "q38_moe_combine11_batch",
                            (10, b_cnt as u32),
                            256,
                            &mut kargs![pdpart, pmout],
                        )?;
                    }

                    let log_b = floats(ctx, rng, b_cnt * Q38_VOCAB - s * 4)?;
                    let out_t = zeros(ctx, b_cnt * 4)?;
                    let pos_b = ints(ctx, &[12])?;
                    let (mut plogb, mut poutt, mut pposb) = (log_b.ptr, out_t.ptr, pos_b.ptr);
                    run(
                        ctx,
                        m,
                        "q38_argmax_fast_batch",
                        (b_cnt as u32, 1),
                        1024,
                        &mut kargs![plogb, poutt, pposb, bc],
                    )?;

                    // Fast Multi-Row Speculative Verify & `O(1)` Per-Row Checkpoint Kernels (`B <= 8`)
                    {
                        let rows = 19usize;
                        let w = noise(ctx, rng, (rows - s) * 80 * 16)?;
                        let sc = noise(ctx, rng, rows * 40 * 4)?;
                        let bi = noise(ctx, rng, rows * 40 * 4)?;
                        let xb2 = floats(ctx, rng, 2 * d)?;
                        let yb2 = zeros(ctx, 2 * rows * 4)?;
                        let xb4 = floats(ctx, rng, 4 * d)?;
                        let yb4 = zeros(ctx, 4 * rows * 4)?;
                        let (mut pw, mut psc, mut pbi) = (w.ptr, sc.ptr, bi.ptr);
                        let (mut px2, mut py2, mut px4, mut py4) =
                            (xb2.ptr, yb2.ptr, xb4.ptr, yb4.ptr);
                        let (mut r_i, mut b2_i, mut b4_i, mut md) = (rows as i32, 2i32, 4i32, 0i32);
                        run(
                            ctx,
                            m,
                            "q38_q4_gemv_2560_b2",
                            (1, 1),
                            512,
                            &mut kargs![pw, psc, pbi, px2, py2, r_i, b2_i, md],
                        )?;
                        run(
                            ctx,
                            m,
                            "q38_q4_gemv_2560_b4",
                            (1, 1),
                            512,
                            &mut kargs![pw, psc, pbi, px4, py4, r_i, b4_i, md],
                        )?;
                        let cols_6k = 6144usize;
                        let w6 = noise(ctx, rng, (rows - s) * 192 * 16)?;
                        let sc6 = noise(ctx, rng, rows * 96 * 4)?;
                        let bi6 = noise(ctx, rng, rows * 96 * 4)?;
                        let x6_b2 = floats(ctx, rng, 2 * cols_6k)?;
                        let y6_b2 = zeros(ctx, 2 * rows * 4)?;
                        let (mut pw6, mut psc6, mut pbi6, mut px6, mut py6) =
                            (w6.ptr, sc6.ptr, bi6.ptr, x6_b2.ptr, y6_b2.ptr);
                        let mut c6_i = cols_6k as i32;
                        run(
                            ctx,
                            m,
                            "q38_q4_gemv_b2",
                            (3, 1),
                            256,
                            &mut kargs![pw6, psc6, pbi6, px6, py6, r_i, c6_i, md],
                        )?;

                        let dw = noise(ctx, rng, 320 * 320 * 16)?;
                        let dsc = noise(ctx, rng, 320 * 160 * 4)?;
                        let dbi = noise(ctx, rng, 320 * 160 * 4)?;
                        let iw = noise(ctx, rng, (4 - s) * 320 * 16)?;
                        let isc = noise(ctx, rng, 4 * 160 * 4)?;
                        let ibi = noise(ctx, rng, 4 * 160 * 4)?;
                        let n_b2 = floats(ctx, rng, 2 * hcd)?;
                        let low_b2 = zeros(ctx, 2 * 320 * 4)?;
                        let inj_b2 = zeros(ctx, 2 * 4 * 4)?;
                        let (mut pdw, mut pds, mut pdb) = (dw.ptr, dsc.ptr, dbi.ptr);
                        let (mut piw, mut pis, mut pib) = (iw.ptr, isc.ptr, ibi.ptr);
                        let (mut pnb2, mut plb2, mut pib2) = (n_b2.ptr, low_b2.ptr, inj_b2.ptr);
                        let mut hi1 = 1i32;
                        run(
                            ctx,
                            m,
                            "q38_hc_down_inj_10k_b2",
                            (81, 1),
                            256,
                            &mut kargs![pdw, pds, pdb, piw, pis, pib, pnb2, plb2, pib2, hi1],
                        )?;

                        let uw = noise(ctx, rng, (hcd - s) * 10 * 16)?;
                        let usc = noise(ctx, rng, hcd * 5 * 4)?;
                        let ubi = noise(ctx, rng, hcd * 5 * 4)?;
                        let mix_b2 = zeros(ctx, 2 * d * 4)?;
                        let (mut puw, mut pus, mut pub_, mut pmxb2) =
                            (uw.ptr, usc.ptr, ubi.ptr, mix_b2.ptr);
                        run(
                            ctx,
                            m,
                            "q38_hc_up_mix4_b2",
                            (320, 1),
                            256,
                            &mut kargs![puw, pus, pub_, plb2, pnb2, pmxb2],
                        )?;
                    }
                    {
                        let gw = noise(ctx, rng, (Q38_EXP * 640 - s) * 80 * 16)?;
                        let uw = noise(ctx, rng, Q38_EXP * 640 * 80 * 16)?;
                        let glo = noise(ctx, rng, Q38_EXP * 640 * 40 * 4)?;
                        let ghi = noise(ctx, rng, Q38_EXP * 640 * 20 * 4)?;
                        let ulo = noise(ctx, rng, Q38_EXP * 640 * 40 * 4)?;
                        let uhi = noise(ctx, rng, Q38_EXP * 640 * 20 * 4)?;
                        let (mut pgw, mut pglo, mut pghi, mut puw, mut pulo, mut puhi) =
                            (gw.ptr, glo.ptr, ghi.ptr, uw.ptr, ulo.ptr, uhi.ptr);
                        let (mut psw, mut pss, mut psb, mut pactb) =
                            (sh_gu.ptr, sh_sc.ptr, sh_bi.ptr, act_b.ptr);
                        let mut up_bases = 0x76727672u32;
                        run(
                            ctx,
                            m,
                            "q38_moe_up_swiglu11_z24_bn",
                            (160, (11 * b_cnt) as u32),
                            256,
                            &mut kargs![
                                pgw, pglo, pghi, puw, pulo, puhi, up_bases, psw, pss, psb, pxb,
                                ps511, pswts, pactb
                            ],
                        )?;
                    }
                    {
                        let dw = noise(ctx, rng, (Q38_EXP * d - s) * 20 * 16)?;
                        let dlo = noise(ctx, rng, Q38_EXP * d * 10 * 4)?;
                        let dhi = noise(ctx, rng, Q38_EXP * d * 5 * 4)?;
                        let sh_d = noise(ctx, rng, d * 20 * 16)?;
                        let (sh_dsc, sh_dbi) =
                            (noise(ctx, rng, d * 10 * 4)?, noise(ctx, rng, d * 10 * 4)?);
                        let mout_b = zeros(ctx, (b_cnt * d - s) * 4)?;
                        let (mut pdw, mut pdlo, mut pdhi, mut phd, mut phds, mut phdb) =
                            (dw.ptr, dlo.ptr, dhi.ptr, sh_d.ptr, sh_dsc.ptr, sh_dbi.ptr);
                        let (mut pactb, mut pmout) = (act_b.ptr, mout_b.ptr);
                        let mut dn_bases = 0x7672u32;
                        run(
                            ctx,
                            m,
                            "q38_moe_down_combine11_z24_bn",
                            (80, b_cnt as u32),
                            256,
                            &mut kargs![
                                pdw, pdlo, pdhi, dn_bases, phd, phds, phdb, pactb, ps511, pswts,
                                pmout
                            ],
                        )?;
                    }
                    {
                        let hc_ple = floats(ctx, rng, 3 * hcd)?;
                        let kv_ple = floats(ctx, rng, 3 * (hcd + d))?;
                        let (nk, nq, nc) = (
                            floats(ctx, rng, hcd)?,
                            floats(ctx, rng, hcd)?,
                            floats(ctx, rng, hcd)?,
                        );
                        let cw4 = floats(ctx, rng, hcd * 4)?;
                        let h9 = floats(ctx, rng, 9 * hcd)?;
                        let ckpt_ple = zeros(ctx, (2 * 9 * hcd - s) * 4)?;
                        let pos_p = ints(ctx, &[5])?;
                        let mut b3 = 3i32;
                        let (mut phc, mut pkv, mut pnk, mut pnq, mut pnc, mut pcw, mut ph9) = (
                            hc_ple.ptr, kv_ple.ptr, nk.ptr, nq.ptr, nc.ptr, cw4.ptr, h9.ptr,
                        );
                        let (mut pck, mut ppos) = (ckpt_ple.ptr, pos_p.ptr);
                        run(
                            ctx,
                            m,
                            "q38_ple_inject_ckpt_b8",
                            (4, 1),
                            256,
                            &mut kargs![phc, pkv, pnk, pnq, pnc, pcw, ph9, pck, ppos, b3],
                        )?;
                    }
                    {
                        let gin = floats(ctx, rng, 3 * 16_480)?;
                        let cw4 = floats(ctx, rng, hcd * 4)?;
                        let ch3 = floats(ctx, rng, hcd * 3)?;
                        let c_ckpt = zeros(ctx, (2 * hcd * 3 - s) * 4)?;
                        let qkvc = zeros(ctx, 3 * hcd * 4)?;
                        let (al, dtb, nw) = (
                            floats(ctx, rng, 48)?,
                            floats(ctx, rng, 48)?,
                            floats(ctx, rng, 128)?,
                        );
                        let st = floats(ctx, rng, 48 * 128 * 128)?;
                        let s_ckpt = zeros(ctx, (2 * 48 * 128 * 128 - s) * 4)?;
                        let gout = zeros(ctx, 3 * 6144 * 4)?;
                        let (mut b3, mut sig) = (3i32, 0i32);
                        let (mut pgin, mut pcw, mut pch3, mut pcck, mut pqkvc) =
                            (gin.ptr, cw4.ptr, ch3.ptr, c_ckpt.ptr, qkvc.ptr);
                        let (mut pal, mut pdt, mut pnw, mut pst, mut psck, mut pgout) =
                            (al.ptr, dtb.ptr, nw.ptr, st.ptr, s_ckpt.ptr, gout.ptr);
                        run(
                            ctx,
                            m,
                            "q38_gdn_conv_silu_ckpt_b8",
                            (40, 1),
                            256,
                            &mut kargs![pgin, pcw, pch3, pcck, pqkvc, b3],
                        )?;
                        run(
                            ctx,
                            m,
                            "q38_gdn_recurrent_step_ckpt_b8",
                            (48, 1),
                            128,
                            &mut kargs![pqkvc, pgin, pal, pdt, pnw, sig, b3, pst, psck, pgout],
                        )?;
                    }
                }
            }
            Ok(())
        }

        #[test]
        #[ignore = "requires a CUDA device; run under compute-sanitizer --tool memcheck --padding 65536"]
        fn exact_size_qwen38_kernels() -> Result<(), String> {
            cases(false)
        }

        #[test]
        #[ignore = "planted fault: memcheck --padding 65536 must report an out-of-bounds access"]
        fn exact_size_qwen38_red_control() -> Result<(), String> {
            let _ = cases(true);
            Ok(())
        }
    }

    #[test]
    #[ignore = "requires Qwen3.8 checkpoint (`LEANSONIC_Q38_MODEL`) and CUDA device"]
    fn verify_batch_cost_and_ckpt_0ulp() -> Result<(), String> {
        use super::*;
        let dir = std::env::var("LEANSONIC_Q38_MODEL")
            .map_err(|_| "set LEANSONIC_Q38_MODEL".to_string())?;
        let prompt: Vec<u32> = (0..32).map(|i| ((i * 7 + 100) % 50_000) as u32).collect();
        let mut eng = Qwen38GpuEngine::load_from_dir_with_opts(&dir, 2048, true)?;

        // 1. Greedy ground truth (24 tokens)
        eng.reset()?;
        let (first, _) = eng.prefill_tokens(&prompt)?;
        let mut ref_ids = vec![first];
        let mut cur = first;
        for _ in 1..24 {
            cur = eng.forward_greedy_token(cur)?;
            ref_ids.push(cur);
        }

        // 2. Simulated speculative verify (`B = 4` with alternating deliberate mismatches at `acc = 0, 1, 2, 3`)
        eng.reset()?;
        let (first2, _) = eng.prefill_tokens(&prompt)?;
        assert_eq!(first2, first);
        let mut sim_ids = vec![first2];
        let mut step = 0usize;
        let mut cur2 = first2;
        while sim_ids.len() < 24 {
            let target_acc = step % 4; // 0, 1, 2, 3 accepted drafts!
            let mut cand = vec![cur2];
            for k in 0..3usize {
                let true_tok = if sim_ids.len() + k < ref_ids.len() {
                    ref_ids[sim_ids.len() + k]
                } else {
                    1
                };
                cand.push(if k < target_acc {
                    true_tok
                } else {
                    true_tok ^ 12345
                });
            }
            let v_out = eng.forward_verify_tokens(&cand)?;
            let mut acc = 0usize;
            while acc < 3 && v_out[acc] == cand[acc + 1] {
                acc += 1;
            }
            for &d in &cand[1..=acc] {
                if sim_ids.len() < 24 {
                    sim_ids.push(d);
                }
            }
            let bonus = v_out[acc];
            if sim_ids.len() < 24 {
                sim_ids.push(bonus);
            }
            eng.commit_or_rollback_verify_row(acc)?;
            cur2 = bonus;
            step += 1;
        }
        assert_eq!(
            sim_ids, ref_ids,
            "O(1) verify row checkpoint diverged from solo greedy!"
        );
        eprintln!("[PASS] 0-ULP O(1) commit_or_rollback_verify_row matched 24/24 greedy tokens across acc=0,1,2,3!");

        // 3. Measure steady-state `forward_verify_tokens` latency for `B = 1, 2, 3, 4, 8`
        for &b in &[1usize, 2, 3, 4, 8] {
            eng.reset()?;
            let _ = eng.prefill_tokens(&prompt)?;
            let dummy: Vec<u32> = (0..b).map(|i| (1000 + i * 13) as u32).collect();
            for _ in 0..3 {
                let _ = eng.forward_verify_tokens(&dummy)?;
            }
            let iters = 16usize;
            let t0 = Instant::now();
            for _ in 0..iters {
                let _ = eng.forward_verify_tokens(&dummy)?;
            }
            let avg_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
            eprintln!("forward_verify_tokens B={b}: {avg_ms:.2} ms");
        }
        Ok(())
    }
}

#[cfg(test)]
mod direct_engram_tests {
    use super::*;
    use std::io::{Seek, SeekFrom, Write};

    #[test]
    fn mapped_raw_and_dictionary_parameters_use_the_same_row_api() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("leansonic-engram-{}-{stamp}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let rows = Q38_PLE_SHARD_ROWS as usize;
        let bytes = rows * 10;
        // A constant dictionary has no index bits. Encode the represented length in its header.
        let mut frame = crate::qwen38_pack::encode(&0x8081u16.to_le_bytes()).unwrap();
        frame[8..16].copy_from_slice(&((rows * 5) as u64).to_le_bytes());
        let n = frame.len();
        let end = bytes + n;
        let header = format!(
            r#"{{"raw":{{"dtype":"BF16","shape":[{rows},5],"data_offsets":[0,{bytes}]}},"encoded.q38dict1":{{"dtype":"U8","shape":[{n}],"data_offsets":[{bytes},{end}]}}}}"#
        );
        let mut f = std::fs::File::create(dir.join("model.safetensors")).unwrap();
        f.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
        f.write_all(header.as_bytes()).unwrap();
        f.seek(SeekFrom::Current(bytes as i64 - 10)).unwrap();
        for word in [1, 2, 3, 4, 5u16] {
            f.write_all(&word.to_le_bytes()).unwrap();
        }
        f.write_all(&frame).unwrap();
        drop(f);
        let st = ShardedSafeTensors::open_dir(&dir).unwrap();
        let raw = PleParameter::open(&st, "raw", false).unwrap();
        let packed = PleParameter::open(&st, "encoded", false).unwrap();
        assert_eq!(raw.row(&st, rows - 1).unwrap(), [1, 2, 3, 4, 5]);
        assert_eq!(packed.row(&st, rows - 1).unwrap(), [0x8081; 5]);
        assert!(raw.row(&st, rows).is_err());
        assert!(packed.row(&st, rows).is_err());
        assert!(PleParameter::open(&st, "missing", false).is_err());
        drop(st);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    fn build_q38tile4_blob(rows: usize, sc_dict: &[u16], bi_dict: &[u16], seed: u64) -> Vec<u8> {
        assert!(rows > 0 && rows.is_multiple_of(4));
        let mut out = Vec::from(*b"Q38TILE4");
        out.extend_from_slice(&(rows as u32).to_le_bytes());
        out.extend_from_slice(&(sc_dict.len() as u16).to_le_bytes());
        out.extend_from_slice(&(bi_dict.len() as u16).to_le_bytes());
        for &w in sc_dict {
            out.extend_from_slice(&w.to_le_bytes());
        }
        for &w in bi_dict {
            out.extend_from_slice(&w.to_le_bytes());
        }
        let mut state = seed ^ 0x9e37_79b9_7f4a_7c15;
        let mut next_u32 = || -> u32 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state as u32
        };
        for _tile in 0..(rows / 4) {
            for _ in 0..320 {
                out.push((next_u32() & 0xff) as u8);
            }
            let pack_codes = |codes: &[usize; 20]| -> [u8; 25] {
                let mut plane = [0u8; 25];
                for (i, &c) in codes.iter().enumerate() {
                    let bit = i * 10;
                    let off = bit / 8;
                    let sh = bit % 8;
                    let cur = u32::from_le_bytes([
                        plane[off],
                        plane[off + 1],
                        *plane.get(off + 2).unwrap_or(&0),
                        0,
                    ]) | (((c as u32) & 0x3ff) << sh);
                    let bytes = cur.to_le_bytes();
                    plane[off] = bytes[0];
                    plane[off + 1] = bytes[1];
                    if off + 2 < 25 {
                        plane[off + 2] = bytes[2];
                    }
                }
                plane
            };
            let sc_codes: [usize; 20] =
                std::array::from_fn(|_| (next_u32() as usize) % sc_dict.len());
            let bi_codes: [usize; 20] =
                std::array::from_fn(|_| (next_u32() as usize) % bi_dict.len());
            out.extend_from_slice(&pack_codes(&sc_codes));
            out.extend_from_slice(&pack_codes(&bi_codes));
        }
        out
    }

    #[cfg(unix)]
    fn run_engram_gpu_0ulp_and_exact_size(fault: bool) -> Result<(), String> {
        let ctx = CudaContextHandle::init(0)?;
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "leansonic-engram-gpu-{}-{stamp}",
            std::process::id()
        ));
        std::fs::create_dir(&dir).map_err(|e| e.to_string())?;

        let rows = 8usize; // 2 tiles -> covers both even and odd 370B tile alignments
        let n_shards = 16usize;
        // Include normal, negative, zero, and subnormal BF16 words to verify non-FTZ `fma.rn.f32`!
        let odd_sc_dict = [0x3c00u16, 0xbc00, 0x0001]; // 3 entries -> scale_end % 4 != 0
        let even_sc_dict = [0x3f80u16, 0xbf80, 0x007f, 0x8001]; // 4 entries -> bias_end % 4 == 0
        let bi_dict = [0x0000u16, 0x3800, 0xb800, 0x0002, 0x8002];

        let mut raw_blobs: Vec<(String, String, Vec<usize>, Vec<u8>)> = Vec::new();
        for s in 0..n_shards {
            match s % 4 {
                0 | 1 => {
                    let sc = if s % 2 == 0 {
                        &odd_sc_dict[..]
                    } else {
                        &even_sc_dict[..]
                    };
                    let blob = build_q38tile4_blob(rows, sc, &bi_dict, (s as u64) + 1);
                    let len = blob.len();
                    raw_blobs.push((format!("s{s}.q38tile4"), "U8".into(), vec![len], blob));
                }
                2 => {
                    // Raw BF16 `Planes`
                    let w: Vec<u8> = (0..rows * 80)
                        .map(|i| ((i * 37 + s * 13) & 0xff) as u8)
                        .collect();
                    let mut sc = Vec::with_capacity(rows * 10);
                    let mut bi = Vec::with_capacity(rows * 10);
                    for i in 0..(rows * 5) {
                        sc.extend_from_slice(
                            &even_sc_dict[(i + s) % even_sc_dict.len()].to_le_bytes(),
                        );
                        bi.extend_from_slice(&bi_dict[(i * 3 + s) % bi_dict.len()].to_le_bytes());
                    }
                    raw_blobs.push((format!("s{s}.weight"), "U32".into(), vec![rows, 20], w));
                    raw_blobs.push((format!("s{s}.scales"), "BF16".into(), vec![rows, 5], sc));
                    raw_blobs.push((format!("s{s}.biases"), "BF16".into(), vec![rows, 5], bi));
                }
                _ => {
                    // `Q38DICT1` `Planes` (both multi-entry `bits > 0` and 1-entry `bits == 0`)
                    let w: Vec<u8> = (0..rows * 80)
                        .map(|i| ((i * 53 + s * 7) & 0xff) as u8)
                        .collect();
                    let mut raw_sc = Vec::with_capacity(rows * 10);
                    for i in 0..(rows * 5) {
                        raw_sc.extend_from_slice(&odd_sc_dict[i % odd_sc_dict.len()].to_le_bytes());
                    }
                    let raw_bi: Vec<u8> = [0x3c00u16; 40]
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect();
                    let sc_frame = crate::qwen38_pack::encode(&raw_sc).unwrap();
                    let bi_frame = crate::qwen38_pack::encode(&raw_bi).unwrap();
                    raw_blobs.push((format!("s{s}.weight"), "U32".into(), vec![rows, 20], w));
                    raw_blobs.push((
                        format!("s{s}.scales.q38dict1"),
                        "U8".into(),
                        vec![sc_frame.len()],
                        sc_frame,
                    ));
                    raw_blobs.push((
                        format!("s{s}.biases.q38dict1"),
                        "U8".into(),
                        vec![bi_frame.len()],
                        bi_frame,
                    ));
                }
            }
        }

        let mut cur_off = 0usize;
        let mut header_entries = Vec::new();
        for (name, dtype, shape, data) in &raw_blobs {
            let next_off = cur_off + data.len();
            let shape_str: Vec<String> = shape.iter().map(usize::to_string).collect();
            header_entries.push(format!(
                "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{cur_off},{next_off}]}}",
                shape_str.join(",")
            ));
            cur_off = next_off;
        }
        let header = format!("{{{}}}", header_entries.join(","));
        let mut f =
            std::fs::File::create(dir.join("model.safetensors")).map_err(|e| e.to_string())?;
        f.write_all(&(header.len() as u64).to_le_bytes())
            .map_err(|e| e.to_string())?;
        f.write_all(header.as_bytes()).map_err(|e| e.to_string())?;
        for (_, _, _, data) in &raw_blobs {
            f.write_all(data).map_err(|e| e.to_string())?;
        }
        drop(f);

        let st = ShardedSafeTensors::open_dir(&dir).map_err(|e| e.to_string())?;
        let mut shards: Vec<PleShard> = Vec::with_capacity(n_shards);
        for s in 0..n_shards {
            match s % 4 {
                0 | 1 => {
                    shards.push(PleShard::Tiled(engram_tile::TiledShard::open(
                        &st,
                        &format!("s{s}.q38tile4"),
                        rows,
                    )?));
                }
                2 => {
                    shards.push(PleShard::Planes {
                        weights: EngramBytes::Mapped(
                            st.tensor_range(&format!("s{s}.weight")).unwrap(),
                        ),
                        scales: PleParameter {
                            bytes: EngramBytes::Mapped(
                                st.tensor_range(&format!("s{s}.scales")).unwrap(),
                            ),
                            dictionary: false,
                        },
                        biases: PleParameter {
                            bytes: EngramBytes::Mapped(
                                st.tensor_range(&format!("s{s}.biases")).unwrap(),
                            ),
                            dictionary: false,
                        },
                    });
                }
                _ => {
                    shards.push(PleShard::Planes {
                        weights: EngramBytes::Mapped(
                            st.tensor_range(&format!("s{s}.weight")).unwrap(),
                        ),
                        scales: PleParameter {
                            bytes: EngramBytes::Mapped(
                                st.tensor_range(&format!("s{s}.scales.q38dict1")).unwrap(),
                            ),
                            dictionary: true,
                        },
                        biases: PleParameter {
                            bytes: EngramBytes::Mapped(
                                st.tensor_range(&format!("s{s}.biases.q38dict1")).unwrap(),
                            ),
                            dictionary: true,
                        },
                    });
                }
            }
        }

        // Place even shards in VRAM and odd shards in CUDA Pinned Host RAM (`DEVICEMAP`).
        for (s, shard) in shards.iter_mut().enumerate() {
            if s % 2 == 0 {
                assert!(shard.upload_to_vram(&ctx, &st)?);
            }
        }
        let mut rem_entries: Vec<&mut EngramBytes> = Vec::new();
        for shard in &mut shards {
            if !shard.is_vram() {
                shard.push_entries(&mut rem_entries);
            }
        }
        make_pinned(&ctx, &st, &mut rem_entries, 4);

        let mut dict_pool = Vec::new();
        let mut descs = Vec::with_capacity(n_shards);
        for shard in &shards {
            descs.push(shard.build_gpu_desc(&st, rows, &mut dict_pool)?.unwrap());
        }

        // Planted-Fault Red Control: shrink shard 0's exact-size VRAM buffer by 80 bytes and query its last row!
        let mut undersized_guard: Option<DeviceBuf> = None;
        if fault {
            let full_bytes = shards[0].bytes(&st);
            let short = DeviceBuf::from_host_bytes(
                &ctx,
                &st.get("s0.q38tile4").unwrap().data[..full_bytes - 80],
            )?;
            descs[0].w_ptr = short.ptr;
            undersized_guard = Some(short);
        }

        let multipliers = [
            -6_364_136_223_846_793_005i64,
            1_442_695_040_888_963_407,
            -2_266_404_186_210_603_139,
        ];
        let head_sizes: [i64; 16] = std::array::from_fn(|_| rows as i64);
        let head_offsets: [i64; 16] = std::array::from_fn(|h| (h * rows) as i64);
        let meta = Q38PleMetaGpu {
            multipliers: [
                if fault { 0 } else { multipliers[0] },
                if fault { 0 } else { multipliers[1] },
                if fault { 0 } else { multipliers[2] },
                0,
            ],
            head_sizes,
            head_offsets: if fault {
                let mut offs = head_offsets;
                offs[0] = (rows - 1) as i64; // Deterministically hits the missing 80B tail of shard 0!
                offs
            } else {
                head_offsets
            },
            shard_rows: rows as i64,
            num_shards: n_shards as u32,
            _pad: 0,
        };

        let tokens: [u32; 8] = [
            17,
            999,
            Q38_PLE_EOS_ID as u32,
            42,
            0,
            Q38_PLE_EOS_ID as u32,
            Q38_PLE_EOS_ID as u32,
            123_456,
        ];
        let b_count = tokens.len();
        let mut eg = GpuEngramEngine::new(&ctx, b_count, &meta, descs, &dict_pool, 8, 8)?;

        let mut p2 = Q38_PLE_EOS_ID;
        let mut p1 = Q38_PLE_EOS_ID;
        let mut host_tri_bytes = Vec::with_capacity(b_count * 16);
        let mut cpu_ref = vec![0.0f32; b_count * Q38_D];

        for (b, &tok) in tokens.iter().enumerate() {
            let s0 = tok as i64;
            let s1 = p1;
            let s2 = p2;
            if s0 == Q38_PLE_EOS_ID {
                p2 = Q38_PLE_EOS_ID;
                p1 = Q38_PLE_EOS_ID;
            } else {
                p2 = p1;
                p1 = s0;
            }
            for v in [tok as i32, s0 as i32, s1 as i32, s2 as i32] {
                host_tri_bytes.extend_from_slice(&v.to_le_bytes());
            }
            if !fault {
                for h in 0..16usize {
                    let mixed = if h < 8 {
                        s0.wrapping_mul(multipliers[0]) ^ s1.wrapping_mul(multipliers[1])
                    } else {
                        s0.wrapping_mul(multipliers[0])
                            ^ s1.wrapping_mul(multipliers[1])
                            ^ s2.wrapping_mul(multipliers[2])
                    };
                    let gid = mixed.rem_euclid(head_sizes[h]) + head_offsets[h];
                    let s_idx = (gid / (rows as i64)) as usize;
                    let r_idx = (gid % (rows as i64)) as usize;
                    let (w_row, scales, biases) = match &shards[s_idx] {
                        PleShard::Tiled(ts) => ts.row(&st, r_idx)?,
                        PleShard::Planes {
                            weights,
                            scales,
                            biases,
                        } => {
                            let w = weights.get(&st).as_chunks::<80>().0.get(r_idx).unwrap();
                            let decode_p = |p: &PleParameter| -> [u16; 5] {
                                let d = p.bytes.get(&st);
                                if p.dictionary {
                                    let f = crate::qwen38_pack::Frame::open(d, rows * 5).unwrap();
                                    std::array::from_fn(|g| f.word(r_idx * 5 + g).unwrap())
                                } else {
                                    let c = d.as_chunks::<10>().0.get(r_idx).unwrap();
                                    std::array::from_fn(|g| {
                                        u16::from_le_bytes([c[2 * g], c[2 * g + 1]])
                                    })
                                }
                            };
                            (w, decode_p(scales), decode_p(biases))
                        }
                    };
                    let out_h = &mut cpu_ref[b * Q38_D + h * 160..b * Q38_D + (h + 1) * 160];
                    for g in 0..5usize {
                        let sc = bf16_to_f32(scales[g]);
                        let bi = bf16_to_f32(biases[g]);
                        for wi in 0..4usize {
                            let off = (g * 4 + wi) * 4;
                            let word = u32::from_le_bytes(w_row[off..off + 4].try_into().unwrap());
                            let base = g * 32 + wi * 8;
                            for j in 0..8usize {
                                let nib = ((word >> (4 * j)) & 0xf) as f32;
                                out_h[base + j] = nib.mul_add(sc, bi);
                            }
                        }
                    }
                }
            }
        }

        let d_tri = DeviceBuf::from_host_bytes(&ctx, &host_tri_bytes)?;
        let d_out = DeviceBuf::alloc_zeroed(&ctx, b_count * Q38_D * 4)?;
        unsafe {
            check_cu(
                (ctx.api.cuStreamSynchronize)(core::ptr::null_mut()),
                "sync before engram gather test",
            )?;
        }
        eg.launch_gather(eg.ple_stream, false, false, d_tri.ptr, b_count, d_out.ptr)?;
        eg.sync_ple_stream()?;

        if !fault {
            let mut gpu_out = vec![0.0f32; b_count * Q38_D];
            d_out.copy_to_host_f32(&mut gpu_out)?;
            for (idx, (&g, &r)) in gpu_out.iter().zip(&cpu_ref).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    r.to_bits(),
                    "0-ULP mismatch at idx={idx} (tok={}, h={}, ch={}): gpu={g} ({:#010x}) vs cpu={r} ({:#010x})",
                    idx / Q38_D,
                    (idx % Q38_D) / 160,
                    idx % 160,
                    g.to_bits(),
                    r.to_bits(),
                );
            }

            // Also verify live VRAM -> Pinned demotion preserves 0-ULP bitwise identity!
            for (s, shard) in shards.iter_mut().enumerate() {
                if shard.is_vram() {
                    assert!(shard.demote_vram_to_pinned(&ctx, &st, &mut eg.host_descs[s])?);
                }
            }
            eg.refresh_descs()?;
            let d_out2 = DeviceBuf::alloc_zeroed(&ctx, b_count * Q38_D * 4)?;
            eg.launch_gather(eg.ple_stream, true, false, d_tri.ptr, b_count, d_out2.ptr)?;
            eg.sync_ple_stream()?;
            let mut gpu_out2 = vec![0.0f32; b_count * Q38_D];
            d_out2.copy_to_host_f32(&mut gpu_out2)?;
            for (idx, (&g, &r)) in gpu_out2.iter().zip(&cpu_ref).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    r.to_bits(),
                    "post-demotion 0-ULP mismatch at idx={idx}"
                );
            }
        }

        drop(undersized_guard);
        drop(eg);
        drop(shards);
        drop(st);
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    #[ignore = "requires an sm_120 CUDA device; run under compute-sanitizer --tool memcheck --padding 65536"]
    fn exact_size_qwen38_engram_gather_0ulp() -> Result<(), String> {
        run_engram_gpu_0ulp_and_exact_size(false)?;
        run_engram_unpack_compact16_0ulp_and_exact_size(false)
    }

    #[cfg(unix)]
    #[test]
    #[ignore = "planted fault: memcheck --padding 65536 must report an out-of-bounds access"]
    fn exact_size_qwen38_engram_red_control() -> Result<(), String> {
        let _ = run_engram_gpu_0ulp_and_exact_size(true);
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    #[ignore = "planted fault: memcheck --padding 65536 must report an out-of-bounds access"]
    fn exact_size_qwen38_engram_unpack_red_control() -> Result<(), String> {
        let _ = run_engram_unpack_compact16_0ulp_and_exact_size(true);
        Ok(())
    }

    #[cfg(unix)]
    fn run_engram_unpack_compact16_0ulp_and_exact_size(fault: bool) -> Result<(), String> {
        let ctx = CudaContextHandle::init(0)?;
        let meta = Q38PleMetaGpu {
            multipliers: [1, 1, 1, 0],
            head_sizes: [4; 16],
            head_offsets: [0; 16],
            shard_rows: 4,
            num_shards: 1,
            _pad: 0,
        };
        let eg = GpuEngramEngine::new(
            &ctx,
            1,
            &meta,
            vec![Q38ShardGpuDesc::default()],
            &[0u8; 16],
            0,
            1,
        )?;
        let mut compact = vec![0u8; COMPACT16_PLE_BYTES];
        let mut cpu_ref = vec![0.0f32; Q38_D];
        let sample_bf16 = [0x3c00u16, 0xbc00, 0x0001, 0x8002, 0x3f80];
        for h in 0..16usize {
            let base = h * 112;
            for i in 0..80usize {
                compact[base + i] = ((h * 31 + i * 17) & 0xff) as u8;
            }
            let mut sc = [0u16; 5];
            let mut bi = [0u16; 5];
            for g in 0..5usize {
                sc[g] = sample_bf16[(h + g) % 5];
                bi[g] = sample_bf16[(h * 2 + g + 1) % 5];
                compact[base + 80 + 2 * g..base + 82 + 2 * g].copy_from_slice(&sc[g].to_le_bytes());
                compact[base + 90 + 2 * g..base + 92 + 2 * g].copy_from_slice(&bi[g].to_le_bytes());
                let sc_f = bf16_to_f32(sc[g]);
                let bi_f = bf16_to_f32(bi[g]);
                for wi in 0..4usize {
                    let off = base + (g * 4 + wi) * 4;
                    let word = u32::from_le_bytes(compact[off..off + 4].try_into().unwrap());
                    for j in 0..8usize {
                        let nib = ((word >> (4 * j)) & 0xf) as f32;
                        cpu_ref[h * 160 + g * 32 + wi * 8 + j] = nib.mul_add(sc_f, bi_f);
                    }
                }
            }
        }
        let in_len = if fault {
            COMPACT16_PLE_BYTES - 32
        } else {
            COMPACT16_PLE_BYTES
        };
        let d_in = DeviceBuf::from_host_bytes(&ctx, &compact[..in_len])?;
        let d_out = DeviceBuf::alloc_zeroed(&ctx, Q38_D * 4)?;
        unsafe {
            check_cu(
                (ctx.api.cuStreamSynchronize)(core::ptr::null_mut()),
                "sync before unpack_compact16",
            )?;
        }
        eg.launch_unpack_compact16(eg.ple_stream, true, d_in.ptr, d_out.ptr)?;
        eg.sync_ple_stream()?;
        if !fault {
            let mut gpu_out = vec![0.0f32; Q38_D];
            d_out.copy_to_host_f32(&mut gpu_out)?;
            for (idx, (&g, &r)) in gpu_out.iter().zip(&cpu_ref).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    r.to_bits(),
                    "unpack_compact16 0-ULP mismatch at {idx}"
                );
            }
        }
        Ok(())
    }
}
