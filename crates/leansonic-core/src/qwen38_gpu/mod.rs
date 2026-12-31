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

#[path = "../qwen38_dense_plane.rs"]
mod dense_plane;
use dense_plane::Plane;
#[path = "../qwen38_expert_weight.rs"]
mod expert_weight;
use expert_weight::ExpertWeight;
#[path = "../qwen38_expert_parameter.rs"]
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

const CUDA_HEADER_SRC: &str = include_str!("../../../../kernels/include/leansonic_verified.cuh");
const CUDA_QWEN38_SRC: &str = include_str!("../../../../kernels/qwen38_sm120.cu");

pub const Q38_D: usize = crate::generated_spec::Q38_D_SSOT;
pub const Q38_HC: usize = crate::generated_spec::Q38_HC_SSOT;
pub const Q38_HC_D: usize = crate::generated_spec::Q38_HC_D_SSOT;
pub const Q38_HC_LOW: usize = crate::generated_spec::Q38_HC_LOW_SSOT;
pub const Q38_LAYERS: usize = crate::generated_spec::Q38_LAYERS_SSOT;
pub const Q38_VOCAB: usize = crate::generated_spec::Q38_VOCAB_SSOT;
pub const Q38_EXP: usize = crate::generated_spec::Q38_EXP_SSOT;
pub const Q38_TOP_K: usize = crate::generated_spec::Q38_TOP_K_SSOT;
pub const Q38_MOE_FF: usize = crate::generated_spec::Q38_MOE_FF_SSOT;
pub const Q38_PLE_SHARDS: usize = crate::generated_spec::Q38_PLE_SHARDS_SSOT;
pub const Q38_PLE_SHARD_ROWS: i64 = crate::generated_spec::Q38_PLE_SHARD_ROWS_SSOT;
pub const Q38_PLE_EOS_ID: i64 = crate::generated_spec::Q38_PLE_EOS_ID_SSOT;
pub const Q38_MAX_BATCH: usize = crate::generated_spec::Q38_MAX_BATCH_SSOT;
pub const Q38_MAX_VERIFY_BATCH: usize = crate::generated_spec::Q38_MAX_VERIFY_BATCH_SSOT;
const PLE_RING_SLOTS: usize = crate::generated_spec::Q38_PLE_RING_SLOTS_SSOT;

// Uncompressed `1,500 MiB` `switch_mlp` layer slab fallback offsets
const SW_W_BYTES: usize = crate::generated_spec::Q38_SW_W_BYTES_SSOT; // 400 MiB
const SW_SB_BYTES: usize = crate::generated_spec::Q38_SW_SB_BYTES_SSOT; //  50 MiB
const SW_PROJ_BYTES: usize = crate::generated_spec::Q38_SW_PROJ_BYTES_SSOT; // 500 MiB
const SW_LAYER_BYTES: usize = crate::generated_spec::Q38_SW_LAYER_BYTES_SSOT; // 1,500 MiB

const OFF_GATE_W: usize = crate::generated_spec::Q38_OFF_GATE_W_SSOT;
const OFF_GATE_SC: usize = crate::generated_spec::Q38_OFF_GATE_SC_SSOT;
const OFF_GATE_BI: usize = crate::generated_spec::Q38_OFF_GATE_BI_SSOT;
const OFF_UP_W: usize = crate::generated_spec::Q38_OFF_UP_W_SSOT;
const OFF_UP_SC: usize = crate::generated_spec::Q38_OFF_UP_SC_SSOT;
const OFF_UP_BI: usize = crate::generated_spec::Q38_OFF_UP_BI_SSOT;
const OFF_DOWN_W: usize = crate::generated_spec::Q38_OFF_DOWN_W_SSOT;
const OFF_DOWN_SC: usize = crate::generated_spec::Q38_OFF_DOWN_SC_SSOT;
const OFF_DOWN_BI: usize = crate::generated_spec::Q38_OFF_DOWN_BI_SSOT;

// `0-ULP` lossless `24-bit` (`Z24`: `50 MiB` `lo_u32` + `25 MiB` `hi_u32`) `1,425 MiB` `switch_mlp` slab
const SW_GROUPS_PER_PROJ: usize = crate::generated_spec::Q38_SW_GROUPS_PER_PROJ_SSOT; // `512 * 640 * 80 == 512 * 2560 * 20`
const SW_Z24_LO_BYTES: usize = crate::generated_spec::Q38_SW_Z24_LO_BYTES_SSOT; // 50 MiB
const SW_Z24_HI_BYTES: usize = crate::generated_spec::Q38_SW_Z24_HI_BYTES_SSOT; // 25 MiB
const SW_Z24_PROJ_BYTES: usize = crate::generated_spec::Q38_SW_Z24_PROJ_BYTES_SSOT; // 475 MiB
const SW_Z24_LAYER_BYTES: usize = crate::generated_spec::Q38_SW_Z24_LAYER_BYTES_SSOT; // 1,425 MiB

const ZOFF_GATE_W: usize = crate::generated_spec::Q38_ZOFF_GATE_W_SSOT;
const ZOFF_GATE_LO: usize = crate::generated_spec::Q38_ZOFF_GATE_LO_SSOT;
const ZOFF_GATE_HI: usize = crate::generated_spec::Q38_ZOFF_GATE_HI_SSOT;
const ZOFF_UP_W: usize = crate::generated_spec::Q38_ZOFF_UP_W_SSOT;
const ZOFF_UP_LO: usize = crate::generated_spec::Q38_ZOFF_UP_LO_SSOT;
const ZOFF_UP_HI: usize = crate::generated_spec::Q38_ZOFF_UP_HI_SSOT;
const ZOFF_DOWN_W: usize = crate::generated_spec::Q38_ZOFF_DOWN_W_SSOT;
const ZOFF_DOWN_LO: usize = crate::generated_spec::Q38_ZOFF_DOWN_LO_SSOT;
const ZOFF_DOWN_HI: usize = crate::generated_spec::Q38_ZOFF_DOWN_HI_SSOT;

// Byte offsets inside the `30,720,000`-byte (`29.30 MiB`) compact `Top-10` staging slab (`MmapCompact`)
const EX_W_BYTES: usize = crate::generated_spec::Q38_EX_W_BYTES_SSOT; // 819,200 B
const EX_SB_BYTES: usize = crate::generated_spec::Q38_EX_SB_BYTES_SSOT; // 102,400 B
const COMPACT_W_BYTES: usize = crate::generated_spec::Q38_COMPACT_W_BYTES_SSOT;
const COMPACT_SB_BYTES: usize = crate::generated_spec::Q38_COMPACT_SB_BYTES_SSOT;
const COMPACT_PROJ_BYTES: usize = crate::generated_spec::Q38_COMPACT_PROJ_BYTES_SSOT;
const COMPACT_TOTAL_BYTES: usize = crate::generated_spec::Q38_COMPACT_TOTAL_BYTES_SSOT;

const COFF_GATE_W: usize = crate::generated_spec::Q38_COFF_GATE_W_SSOT;
const COFF_GATE_SC: usize = crate::generated_spec::Q38_COFF_GATE_SC_SSOT;
const COFF_GATE_BI: usize = crate::generated_spec::Q38_COFF_GATE_BI_SSOT;
const COFF_UP_W: usize = crate::generated_spec::Q38_COFF_UP_W_SSOT;
const COFF_UP_SC: usize = crate::generated_spec::Q38_COFF_UP_SC_SSOT;
const COFF_UP_BI: usize = crate::generated_spec::Q38_COFF_UP_BI_SSOT;
const COFF_DOWN_W: usize = crate::generated_spec::Q38_COFF_DOWN_W_SSOT;
const COFF_DOWN_SC: usize = crate::generated_spec::Q38_COFF_DOWN_SC_SSOT;
const COFF_DOWN_BI: usize = crate::generated_spec::Q38_COFF_DOWN_BI_SSOT;
const _: () = {
    assert!(SW_PROJ_BYTES == SW_W_BYTES + 2 * SW_SB_BYTES);
    assert!(COMPACT_PROJ_BYTES == COMPACT_W_BYTES + 2 * COMPACT_SB_BYTES);
};

macro_rules! kargs {
    ($($arg:ident),+ $(,)?) => {
        [ $(core::ptr::from_mut(&mut $arg).cast::<c_void>()),+ ]
    };
}

#[path = "../qwen38_gdn_wy.rs"]
pub(crate) mod gdn_wy;
#[path = "../qwen38_hybrid_spilled.rs"]
mod hybrid_spilled;
#[path = "../qwen38_prefill.rs"]
pub(crate) mod prefill;
#[path = "../qwen38_qsa.rs"]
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

pub(crate) use crate::host_ram::available_host_ram_bytes;
#[cfg(test)]
pub(crate) use crate::host_ram::{
    effective_host_ram_bytes, parse_cgroup_v1_available, parse_cgroup_v2_available,
    read_cgroup_available_bytes_from_root,
};

#[cfg(target_os = "linux")]
fn advise_willneed_slice(bytes: &[u8]) {
    unsafe extern "C" {
        fn madvise(addr: *mut c_void, length: usize, advice: i32) -> i32;
    }
    const MADV_WILLNEED: i32 = crate::generated_spec::Q38_MADV_WILLNEED_SSOT;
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

#[path = "../qwen38_mixed.rs"]
mod mixed;
use mixed::{LayerExpertPlan, MixedExperts, MixedPlacementPlan};

struct FlistQ38WideScratch {
    cap_b: usize,
    d_x_q: DeviceBuf,            // [cap_b, 20 * 32] i32
    d_x_sc: DeviceBuf,           // [cap_b, 20] f32
    d_gu_out: DeviceBuf,         // [cap_b * 10, 1280] f32
    d_act_q: DeviceBuf,          // [cap_b * 10, 5 * 32] i32
    d_act_sc: DeviceBuf,         // [cap_b * 10, 5] f32
    d_down_out: DeviceBuf,       // [cap_b * 10, 2560] f32
    d_w_i8: Option<DeviceBuf>, // [512, 1280, 2560] i8 (`1.5625 GiB` reusable prefill unpack buffer)
    d_sh_i32: Option<DeviceBuf>, // [512, 2560, 20] i32 (`100 MiB` reusable group mult buffer)
}

impl FlistQ38WideScratch {
    fn alloc(ctx: &Arc<CudaContextHandle>, cap_b: usize) -> Result<Self, String> {
        let b = cap_b.max(Q38_MAX_BATCH);
        let d_x_q = DeviceBuf::alloc_uninit(ctx, b * 20 * 32 * 4)?;
        let d_x_sc = DeviceBuf::alloc_uninit(ctx, b * 20 * 4)?;
        let d_gu_out = DeviceBuf::alloc_uninit(ctx, b * Q38_TOP_K * (2 * Q38_MOE_FF) * 4)?;
        let d_act_q = DeviceBuf::alloc_uninit(ctx, b * Q38_TOP_K * 5 * 32 * 4)?;
        let d_act_sc = DeviceBuf::alloc_uninit(ctx, b * Q38_TOP_K * 5 * 4)?;
        let d_down_out = DeviceBuf::alloc_uninit(ctx, b * Q38_TOP_K * Q38_D * 4)?;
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
            cap_b: b,
            d_x_q,
            d_x_sc,
            d_gu_out,
            d_act_q,
            d_act_sc,
            d_down_out,
            d_w_i8,
            d_sh_i32,
        })
    }
}

struct FlistQ38Scratch {
    ctx: Arc<CudaContextHandle>,
    // Immutable `b <= Q38_MAX_VERIFY_BATCH` (`9`) slab + stream/events so captured
    // `decode_graph`, `prefill_graph`, and `verify_graphs` never dangle when prefill grows `wide`.
    d_x_q: DeviceBuf,       // [9, 20 * 32] i32
    d_x_sc: DeviceBuf,      // [9, 20] f32
    d_gu_out: DeviceBuf,    // [9 * 10, 1280] f32
    d_act_q: DeviceBuf,     // [9 * 10, 5 * 32] i32
    d_act_sc: DeviceBuf,    // [9 * 10, 5] f32
    d_down_out: DeviceBuf,  // [9 * 10, 2560] f32
    d_sh_gu_b1: DeviceBuf,  // [9, 1281] f32
    d_sh_act_b1: DeviceBuf, // [9, 640] f32
    wide: Option<FlistQ38WideScratch>,
    aux_stream: CUstream,
    ev_fork: CUevent,
    ev_join: CUevent,
}

impl FlistQ38Scratch {
    fn alloc(ctx: &Arc<CudaContextHandle>, cap_b: usize) -> Result<Self, String> {
        let b = Q38_MAX_VERIFY_BATCH;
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
        let wide = if cap_b > Q38_MAX_VERIFY_BATCH {
            Some(FlistQ38WideScratch::alloc(ctx, cap_b)?)
        } else {
            None
        };
        Ok(Self {
            ctx: Arc::clone(ctx),
            d_x_q,
            d_x_sc,
            d_gu_out,
            d_act_q,
            d_act_sc,
            d_down_out,
            d_sh_gu_b1,
            d_sh_act_b1,
            wide,
            aux_stream,
            ev_fork,
            ev_join,
        })
    }

    fn ensure_wide(&mut self, b_count: usize) -> Result<(), String> {
        if b_count <= Q38_MAX_VERIFY_BATCH {
            return Ok(());
        }
        let need_wide = self.wide.as_ref().is_none_or(|w| w.cap_b < b_count);
        if need_wide {
            self.ctx.sync_compute()?;
            self.wide = None;
            self.wide = Some(FlistQ38WideScratch::alloc(&self.ctx, b_count)?);
        }
        Ok(())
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

#[path = "../qwen38_engram_tile.rs"]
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
    qsa_attn_u4: Option<CUfunction>,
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
    qsa_attn_batch_u4: Option<CUfunction>,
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

/// Issue `#1353`: Host-RAM (`+0 B` VRAM) snapshot of Qwen3.8 PLE + 36-layer GDN recurrent state
/// for `0-ULP` multi-turn `C=1` prefix reuse on conversation branching or shared system prompts.
pub struct Qwen38HostRecurrentSnapshot {
    pub tokens: Vec<u32>,
    ple_hist9: Option<Vec<u8>>,
    gdn_conv_hists: Vec<Vec<u8>>,
    gdn_states: Vec<Vec<u8>>,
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

const GDN_VERIFY_REPLAY_FLOATS: usize = crate::generated_spec::Q38_GDN_VERIFY_REPLAY_FLOATS_SSOT;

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
    /// Issue `#1348`: non-final `prefill_tokens` chunk (no MTP consumer of final `d_b_hc`),
    /// permitting Lean-verified early stop right after L47 QSA attention/KV write (`0-ULP`).
    NoLogitsEarlyStop,
    LastLogitOnly,
    AllVerifyLogits,
}

const Q38_QSA_N_KV: usize = crate::generated_spec::Q38_QSA_N_KV_SSOT;
const Q38_QSA_N_Q_HEAD: usize = crate::generated_spec::Q38_QSA_N_Q_HEAD_SSOT;
const Q38_QSA_HD: usize = crate::generated_spec::Q38_QSA_HD_SSOT;
const Q38_QSA_ROPE_DIM: usize = crate::generated_spec::Q38_QSA_ROPE_DIM_SSOT;

const Q38_BASIN_SLOTS_CAP: usize = crate::generated_spec::Q38_BASIN_SLOTS_CAP_1650_SSOT;

pub(super) struct Q38BasinKvRuntime {
    pub(super) cfg: crate::basin_kv::BasinKvConfig,
    qsa_slot_of_layer: [Option<usize>; Q38_BASIN_SLOTS_CAP],
    stores: Vec<crate::basin_kv::BasinKvHostSlot>,
    pub(super) global_eff_pos: usize,
    stage_k: Vec<u16>,
    stage_v: Vec<u16>,
    q_stage: Vec<f32>,
    last_q_per_kv_head: Vec<Vec<Vec<f32>>>,
    sel_blocks: Vec<usize>,
    prefetch_sel_blocks: Vec<usize>,
    prefetcher: Option<crate::basin_kv::BasinKvPrefetchCoordinator>,
}

impl Q38BasinKvRuntime {
    fn new(cfg: crate::basin_kv::BasinKvConfig, layers: &[Qwen38LayerGpu]) -> Result<Self, String> {
        let mut qsa_slot_of_layer = [None; Q38_BASIN_SLOTS_CAP];
        let mut stores = Vec::new();
        for (l_idx, layer) in layers.iter().enumerate() {
            if matches!(layer.attn, AttentionBranchGpu::Qsa { .. }) {
                let idx = stores.len();
                qsa_slot_of_layer[l_idx] = Some(idx);
                stores.push(crate::basin_kv::BasinKvHostSlot::try_new(
                    cfg,
                    Q38_QSA_N_KV,
                    Q38_QSA_HD,
                    Q38_QSA_ROPE_DIM,
                )?);
            }
        }
        // Disjoint Pass-1 QSA BasinKV slots (`48..64`) for Looped `T=2` core layers `16..32` (`#498`).
        for core_i in 0..crate::qwen38_loop_adapter::Q38_LOOP_CORE_LEN {
            let phys = crate::qwen38_loop_adapter::Q38_LOOP_CORE_START + core_i;
            if matches!(layers[phys].attn, AttentionBranchGpu::Qsa { .. }) {
                let idx = stores.len();
                qsa_slot_of_layer[Q38_LAYERS + core_i] = Some(idx);
                stores.push(crate::basin_kv::BasinKvHostSlot::try_new(
                    cfg,
                    Q38_QSA_N_KV,
                    Q38_QSA_HD,
                    Q38_QSA_ROPE_DIM,
                )?);
            }
        }
        let n_qsa = stores.len();
        let max_stage_rows = cfg.working_set.max(2048);
        let prefetcher = if cfg.tier.is_nvme() {
            Some(crate::basin_kv::BasinKvPrefetchCoordinator::new(
                cfg.cold_lookahead,
                crate::basin_kv_nvme::resolve_cold_io_threads(),
            ))
        } else {
            None
        };
        Ok(Self {
            cfg,
            qsa_slot_of_layer,
            stores,
            global_eff_pos: 0,
            stage_k: vec![0u16; max_stage_rows * Q38_QSA_N_KV * Q38_QSA_HD],
            stage_v: vec![0u16; max_stage_rows * Q38_QSA_N_KV * Q38_QSA_HD],
            q_stage: vec![0.0f32; Q38_QSA_N_Q_HEAD * Q38_QSA_HD],
            last_q_per_kv_head: vec![vec![vec![0.0f32; Q38_QSA_HD]; Q38_QSA_N_KV]; n_qsa],
            sel_blocks: Vec::with_capacity(cfg.sparse_blocks()),
            prefetch_sel_blocks: Vec::with_capacity(cfg.sparse_blocks()),
            prefetcher,
        })
    }

    pub(super) fn set_authority_spans(&mut self, spans: &[crate::basin_kv::RoleSpan]) {
        for st in &mut self.stores {
            st.set_authority_role_spans(spans);
        }
    }

    fn reset(&mut self) {
        self.global_eff_pos = 0;
        if let Some(ref pf) = self.prefetcher {
            pf.reset();
        }
        for st in &mut self.stores {
            st.reset();
        }
    }
}

pub struct Qwen38GpuEngine {
    pub ctx: Arc<CudaContextHandle>,
    fns: Qwen38KernelFns,
    pub pdl: bool,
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
    verify_graphs_p1: [Option<CapturedGraphExec>; Q38_MAX_VERIFY_BATCH + 1],
    verify_graph_capture_gen: u64,
    ssm_parity: usize,
    flist_fns: Option<FlistModuleFns>,
    d_flist_lut: Option<DeviceBuf>,
    flist_scratch: std::cell::RefCell<Option<FlistQ38Scratch>>,
    loop_adapter: Option<crate::qwen38_loop_adapter::Qwen38LoopAdapterGpu>,
    /// RecoverSSM / ReplaySSM read-only GDN speculative verify (`#449`, `LEANSONIC_REPLAY_SSM`).
    /// Eliminates `112.5 MiB`/slot `gdn_state_snap` allocation and pre/post snapshot DtoD traffic (`0-ULP`).
    pub replay_ssm: bool,
    /// DualSlotReplaySSM (`#1270`, `LEANSONIC_Q38_DUALSLOT_SSM`): eliminates `112.5 MiB` pre-verify snapshot
    /// AND partial-reject restore copies via `state_alt` write + `O(1)` full-accept pointer swap (`0-ULP`).
    pub dualslot_ssm: bool,
    /// Optional DMTP block-diffusion target layer tap hook (`#845`, `None` when DMTP disabled -> 0-ULP).
    pub(super) dmtp_taps: Option<Q38DmtpTapHook>,
    /// Issue `#1350`: load-time cached hot-path env toggles (zero `getenv` in prefill/decode loops).
    pub(super) hot_env: Q38HotEnvCache,
}

#[derive(Debug, Clone)]
pub(crate) struct Q38HotEnvCache {
    pub tc_b8_min_b: usize,
    pub no_hc_i8: bool,
    pub no_gdn_wy: bool,
    pub no_gdnout_i8: bool,
    pub no_qsa_i8: bool,
    pub no_oproj_i8: bool,
    pub router_b9: bool,
    pub router_regx: bool,
    pub moe_down_slices: Option<i32>,
    pub moe_i8_min_rows: usize,
    pub no_moe_i8: bool,
    pub flist_gemv_max_b: usize,
    pub flist_msplits: u32,
    pub serial_prefill: bool,
    pub hybrid_spilled_disabled: bool,
    pub hybrid_decode_disabled: bool,
    pub prefill_chunk_raw: Option<String>,
    pub prefill_early_stop: bool,
    pub qsa_prefetch_u4: bool,
    pub moe_resident_first: bool,
}

impl Q38HotEnvCache {
    pub fn from_env() -> Self {
        Self {
            tc_b8_min_b: std::env::var("LEANSONIC_Q38_TC_B8_MIN_B")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(3),
            no_hc_i8: std::env::var("LEANSONIC_NO_HC_I8").is_ok_and(|v| v == "1"),
            no_gdn_wy: std::env::var("LEANSONIC_NO_GDN_WY").is_ok_and(|v| v == "1"),
            no_gdnout_i8: std::env::var("LEANSONIC_NO_GDNOUT_I8").is_ok_and(|v| v == "1"),
            no_qsa_i8: std::env::var("LEANSONIC_NO_QSA_I8").is_ok_and(|v| v == "1"),
            no_oproj_i8: std::env::var("LEANSONIC_NO_OPROJ_I8").is_ok_and(|v| v == "1"),
            router_b9: std::env::var("LEANSONIC_ROUTER_B9").map_or(true, |v| v != "0"),
            router_regx: std::env::var("LEANSONIC_ROUTER_REGX").map_or(true, |v| v != "0"),
            moe_down_slices: std::env::var("LEANSONIC_MOE_DOWN_SLICES")
                .ok()
                .and_then(|v| v.parse::<i32>().ok())
                .filter(|&n| n == 2 || n == 4),
            moe_i8_min_rows: std::env::var("LEANSONIC_MOE_I8_MIN_ROWS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(1024),
            no_moe_i8: std::env::var("LEANSONIC_NO_MOE_I8").is_ok_and(|v| v == "1"),
            flist_gemv_max_b: std::env::var("LEANSONIC_FLIST_GEMV_MAX_B")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(2),
            flist_msplits: std::env::var("LEANSONIC_Q38_FLIST_MSPLITS")
                .ok()
                .and_then(|v| v.parse::<u32>().ok())
                .filter(|&v| (1..=32).contains(&v))
                .unwrap_or(3),
            serial_prefill: std::env::var("LEANSONIC_Q38_SERIAL_PREFILL")
                .map(|v| v == "1")
                .unwrap_or(false),
            hybrid_spilled_disabled: std::env::var("LEANSONIC_HYBRID_SPILLED")
                .is_ok_and(|v| v == "0"),
            hybrid_decode_disabled: std::env::var("LEANSONIC_HYBRID_DECODE")
                .is_ok_and(|v| v == "0"),
            prefill_chunk_raw: std::env::var("Q38_PREFILL_CHUNK").ok(),
            prefill_early_stop: std::env::var("LEANSONIC_PREFILL_EARLY_STOP")
                .ok()
                .as_deref()
                != Some("0"),
            qsa_prefetch_u4: std::env::var("LEANSONIC_Q38_QSA_PREFETCH_U4")
                .ok()
                .as_deref()
                != Some("0"),
            moe_resident_first: std::env::var("LEANSONIC_Q38_MOE_RESIDENT_FIRST")
                .ok()
                .as_deref()
                != Some("0"),
        }
    }
}

pub(super) struct Q38DmtpTapHook {
    pub fn_tap: CUfunction,
    pub d_taps: DeviceBuf,
    pub cap_rows: usize,
    pub enabled: bool,
    pub prefill_skip: usize,
    pub prefill_take: Option<usize>,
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
    if crate::cuda_ffi::registered_module_has_symbol(module, name) == Some(false) {
        return Ok(None);
    }
    const CUDA_ERROR_NOT_FOUND: i32 = crate::generated_spec::Q38_CUDA_ERROR_NOT_FOUND_SSOT;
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
    crate::cuda_ffi::register_module_symbols(module, &module_image);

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
        qsa_attn_u4: optional_module_function(ctx, module, "q38_qsa_attn_u4")?,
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
        qsa_attn_batch_u4: optional_module_function(ctx, module, "q38_qsa_attn_batch_u4")?,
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

mod decode;
mod load;
mod moe_verify;
mod prefill_impl;

#[cfg(test)]
mod tests;

#[cfg(test)]
mod direct_engram_tests;

#[cfg(test)]
mod cgroup_tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn cgroup_v2_and_v1_parsers_and_mock_root_clamp_host_ram() {
        // Pure parser checks: cgroup v2 `"max"` -> None, finite -> limit - current
        assert_eq!(parse_cgroup_v2_available("max\n", "1024\n"), None);
        assert_eq!(
            parse_cgroup_v2_available("34359738368\n", "2147483648\n"),
            Some(32_212_254_720)
        );
        assert_eq!(parse_cgroup_v2_available("1024", "4096"), Some(0));

        // cgroup v1 unlimited sentinel (>= 1 EiB) -> None, finite -> limit - usage
        assert_eq!(
            parse_cgroup_v1_available("9223372036854771712\n", "4096\n"),
            None
        );
        assert_eq!(
            parse_cgroup_v1_available("17179869184\n", "1073741824\n"),
            Some(16_106_127_360)
        );

        // min(MemAvailable, cgroup_avail) invariant (#664)
        let host_256g = 256usize << 30;
        let container_30g = 30usize << 30;
        assert_eq!(
            effective_host_ram_bytes(host_256g, Some(container_30g)),
            container_30g
        );
        assert_eq!(
            effective_host_ram_bytes(16usize << 30, Some(container_30g)),
            16usize << 30
        );
        assert_eq!(effective_host_ram_bytes(host_256g, None), host_256g);

        // Mock cgroup v2 directory test
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir_v2 =
            std::env::temp_dir().join(format!("leansonic-cgv2-{}-{stamp}", std::process::id()));
        std::fs::create_dir_all(&dir_v2).unwrap();
        std::fs::write(dir_v2.join("memory.max"), "34359738368\n").unwrap();
        std::fs::write(dir_v2.join("memory.current"), "4294967296\n").unwrap();
        assert_eq!(
            read_cgroup_available_bytes_from_root(&dir_v2),
            Some(30_064_771_072)
        );
        let _ = std::fs::remove_dir_all(&dir_v2);

        // Mock cgroup v1 directory fallback test
        let dir_v1 =
            std::env::temp_dir().join(format!("leansonic-cgv1-{}-{stamp}", std::process::id()));
        std::fs::create_dir_all(dir_v1.join("memory")).unwrap();
        std::fs::write(dir_v1.join("memory/memory.limit_in_bytes"), "17179869184\n").unwrap();
        std::fs::write(dir_v1.join("memory/memory.usage_in_bytes"), "1073741824\n").unwrap();
        assert_eq!(
            read_cgroup_available_bytes_from_root(&dir_v1),
            Some(16_106_127_360)
        );
        let _ = std::fs::remove_dir_all(&dir_v1);
    }

    /// Issue #1350: Verify `Q38HotEnvCache::from_env()` defaults and enforce zero hot-path
    /// `std::env::var` regressions across Qwen3.8 / Mistral-5 / Muse-Glimmer / Qwen4 hot modules.
    #[test]
    fn red_green_1350_zero_hot_path_env_var() {
        let cfg = Q38HotEnvCache::from_env();
        assert!(cfg.tc_b8_min_b >= 1);
        assert!((1..=32).contains(&cfg.flist_msplits));

        // 1. Qwen3.8 per-layer/per-step hot modules must contain ZERO `std::env::var` calls.
        let src_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        for rel in [
            "qwen38_gpu/prefill_impl.rs",
            "qwen38_gpu/moe_verify.rs",
            "qwen38_gpu/decode.rs",
            "blocks/gdn_qsa_moe/mtp.rs",
        ] {
            let body = std::fs::read_to_string(src_dir.join(rel)).expect(rel);
            let prod = body.split("#[cfg(test)]").next().unwrap_or(&body);
            assert!(
                !prod.contains("env::var("),
                "Issue #1350 regression: hot-path file `{rel}` must not call env::var in production code"
            );
        }

        // 2. NemoChonk macro-prefill hot loop must not query `LEANSONIC_NC_GDP_WY` per subchunk.
        let nc_pf = std::fs::read_to_string(src_dir.join("blocks/gdp_dsa_moe/prefill_macro.rs"))
            .expect("prefill_macro.rs");
        assert!(
            !nc_pf.contains("LEANSONIC_NC_GDP_WY"),
            "Issue #1350 regression: prefill_macro.rs must read cached `self.use_wy_gdp`"
        );

        // 3. NemoChonk decode_mtp_streaming hot loop must not query MTP depth/tau via env::var.
        let nc_mod = std::fs::read_to_string(src_dir.join("blocks/gdp_dsa_moe/mod.rs"))
            .expect("gdp_dsa_moe mod");
        let nc_prod = nc_mod.split("#[cfg(test)]").next().unwrap_or(&nc_mod);
        assert_eq!(
            nc_prod.matches("LEANSONIC_NC_MTP_DEPTH").count(),
            1,
            "LEANSONIC_NC_MTP_DEPTH must only be read once at load time"
        );
        assert_eq!(
            nc_prod.matches("LEANSONIC_NC_MTP_ADAPTIVE_TAU").count(),
            1,
            "LEANSONIC_NC_MTP_ADAPTIVE_TAU must only be read once at load time"
        );
        assert_eq!(
            nc_prod.matches("LEANSONIC_NC_PATTERN_MAX_B").count(),
            1,
            "LEANSONIC_NC_PATTERN_MAX_B must only be read once at load time"
        );

        // 4. Qwen4 multiseq_verify must not read suffix burst env vars per verify step.
        let q4_ms = std::fs::read_to_string(src_dir.join("blocks/gdn_qsa_moe/multiseq_verify.rs"))
            .expect("multiseq_verify.rs");
        let q4_ms_prod = q4_ms.split("#[cfg(test)]").next().unwrap_or(&q4_ms);
        assert!(!q4_ms_prod.contains("LEANSONIC_SUFFIX_BURST"));
        assert!(!q4_ms_prod.contains("LEANSONIC_SUFFIX_BATCH_MAX_C"));

        // 5. Muse-Glimmer `mg_fused_scale_argmax_enabled` must cache via `OnceLock`.
        let mg_mod = std::fs::read_to_string(src_dir.join("blocks/swa_gqa_dense_nvfp4/mod.rs"))
            .expect("swa_gqa_dense_nvfp4 mod");
        let idx = mg_mod
            .find("fn mg_fused_scale_argmax_enabled()")
            .expect("mg_fused_scale_argmax_enabled");
        assert!(
            mg_mod[idx..idx + 220].contains("OnceLock"),
            "mg_fused_scale_argmax_enabled must cache via OnceLock"
        );
    }

    /// Issue `#1348` (`#1262` cross-model rollout): verify Lean 4 LowRustIR early-stop guards for
    /// Qwen4 (L39), Qwen3.8 (L47), and Mistral-5-Nano (Block 39) fail closed on final chunks and
    /// whenever MTP / DFlash2 / DMTP / loop / snap / ragged / calib / stager consume final states.
    #[test]
    fn red_green_1348_nonfinal_prefill_early_stop_ssot() {
        use crate::generated_low_ir::{
            nc_prefill_skip_final_dense_1348_ir, q38_prefill_skip_final_mlp_1348_ir,
            q4_prefill_skip_final_mlp_1348_ir,
        };

        // Qwen4 L39
        assert!(q4_prefill_skip_final_mlp_1348_ir(
            39, false, false, false, false, false, false, false, false
        ));
        assert!(!q4_prefill_skip_final_mlp_1348_ir(
            38, false, false, false, false, false, false, false, false
        ));
        assert!(!q4_prefill_skip_final_mlp_1348_ir(
            39, true, false, false, false, false, false, false, false
        ));
        assert!(!q4_prefill_skip_final_mlp_1348_ir(
            39, false, true, false, false, false, false, false, false
        ));
        assert!(!q4_prefill_skip_final_mlp_1348_ir(
            39, false, false, true, false, false, false, false, false
        ));
        assert!(!q4_prefill_skip_final_mlp_1348_ir(
            39, false, false, false, true, false, false, false, false
        ));
        assert!(!q4_prefill_skip_final_mlp_1348_ir(
            39, false, false, false, false, true, false, false, false
        ));
        assert!(!q4_prefill_skip_final_mlp_1348_ir(
            39, false, false, false, false, false, true, false, false
        ));
        assert!(!q4_prefill_skip_final_mlp_1348_ir(
            39, false, false, false, false, false, false, true, false
        ));
        assert!(!q4_prefill_skip_final_mlp_1348_ir(
            39, false, false, false, false, false, false, false, true
        ));

        // Qwen3.8 L47
        assert!(q38_prefill_skip_final_mlp_1348_ir(47, true, false, false));
        assert!(!q38_prefill_skip_final_mlp_1348_ir(46, true, false, false));
        assert!(!q38_prefill_skip_final_mlp_1348_ir(47, false, false, false));
        assert!(!q38_prefill_skip_final_mlp_1348_ir(47, true, true, false));
        assert!(!q38_prefill_skip_final_mlp_1348_ir(47, true, false, true));

        // Mistral-5-Nano Block 39
        assert!(nc_prefill_skip_final_dense_1348_ir(39, false, false));
        assert!(!nc_prefill_skip_final_dense_1348_ir(38, false, false));
        assert!(!nc_prefill_skip_final_dense_1348_ir(39, true, false));
        assert!(!nc_prefill_skip_final_dense_1348_ir(39, false, true));
    }

    /// Physical Blackwell (`sm_120a`) `0-ULP` & `N=6` ABBA verification for `#1348`
    /// (`#1262` non-final prefill early-stop on Qwen3.8 L47).
    #[test]
    #[ignore = "requires physical Blackwell GPU and canonical Qwen3.8 weights"]
    fn gpu_1348_qwen38_prefill_early_stop_0ulp_abba() {
        let rounds: usize = std::env::var("BENCH_1348_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let median_f64 = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|a, b| a.total_cmp(b));
            v[v.len() / 2]
        };
        let dir = std::env::var("Q38_MODEL_DIR")
            .unwrap_or_else(|_| "/models/canonical/qwen38-flist-3.5bpw".to_string());
        let mut eng = Qwen38GpuEngine::load_from_dir(std::path::Path::new(&dir), 32768)
            .expect("load Qwen38GpuEngine");
        let prompt: Vec<u32> = (0usize..16384)
            .map(|i| 100 + ((i.wrapping_mul(131) + 17) % 30_000) as u32)
            .collect();
        let run = |eng: &mut Qwen38GpuEngine, on: bool| -> (f64, Vec<u32>) {
            eng.hot_env.prefill_early_stop = on;
            eng.reset().unwrap();
            let (first, ms) = eng.prefill_tokens(&prompt).unwrap();
            let tps = (prompt.len() as f64) / (ms * 1e-3);
            let mut out = vec![first];
            let mut cur = first;
            for _ in 0..8 {
                cur = eng.forward_greedy_token(cur).unwrap();
                out.push(cur);
            }
            (tps, out)
        };
        let (_, seq_a) = run(&mut eng, false);
        let (_, seq_b) = run(&mut eng, true);
        assert_eq!(seq_a, seq_b, "Qwen3.8 #1348 0-ULP mismatch!");
        let (mut ta, mut tb, mut wins) = (Vec::new(), Vec::new(), 0usize);
        for _ in 0..rounds {
            let (a1, s1) = run(&mut eng, false);
            let (b1, s2) = run(&mut eng, true);
            let (b2, s3) = run(&mut eng, true);
            let (a2, s4) = run(&mut eng, false);
            assert_eq!(s1, seq_a);
            assert_eq!(s2, seq_a);
            assert_eq!(s3, seq_a);
            assert_eq!(s4, seq_a);
            if (b1 + b2) > (a1 + a2) {
                wins += 1;
            }
            ta.extend_from_slice(&[a1, a2]);
            tb.extend_from_slice(&[b1, b2]);
        }
        let (ma, mb) = (median_f64(&mut ta), median_f64(&mut tb));
        println!(
            "[1348-ABBA] Qwen3.8 16K prefill : A={ma:8.1} -> B={mb:8.1} tok/s ({:+.2}%, wins={wins}/{rounds}) 0-ULP=EXACT",
            (mb - ma) / ma * 100.0
        );
    }

    /// Issue `#1347` Lean 4 SSOT unit test: verify LowRustIR guards for Qwen4 (`0x200` flag),
    /// Qwen3.8 QSA (`u4` prefetch), and Inkling-2 INT8 Split-KV (`u2` prefetch).
    #[test]
    fn red_green_1347_kv_prefetch_unroll_ssot() {
        use crate::generated_low_ir::{
            ink2_split_i8_prefetch_u2_1347_ir, q38_qsa_prefetch_u4_1347_ir,
            q4_qsa_prefetch_u4_flag_1347_ir,
        };
        assert_eq!(q4_qsa_prefetch_u4_flag_1347_ir(false), 0);
        assert_eq!(q4_qsa_prefetch_u4_flag_1347_ir(true), 0x200);
        assert!(q38_qsa_prefetch_u4_1347_ir(true, true));
        assert!(!q38_qsa_prefetch_u4_1347_ir(false, true));
        assert!(!q38_qsa_prefetch_u4_1347_ir(true, false));
        assert!(ink2_split_i8_prefetch_u2_1347_ir(true, true, true));
        assert!(!ink2_split_i8_prefetch_u2_1347_ir(false, true, true));
        assert!(!ink2_split_i8_prefetch_u2_1347_ir(true, false, true));
        assert!(!ink2_split_i8_prefetch_u2_1347_ir(true, true, false));
    }

    /// Physical Blackwell (`sm_120a`) `0-ULP` & `N=6` ABBA verification for `#1347`:
    /// Qwen3.8 QSA 4-step block-K prefetch (`q38_qsa_score_blocks_graph_u4`) at long context.
    #[test]
    #[ignore = "requires physical Blackwell GPU and canonical Qwen3.8 weights"]
    fn gpu_1347_qwen38_qsa_prefetch_u4_0ulp_abba() {
        let rounds: usize = std::env::var("BENCH_1347_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let ctx_len: usize = std::env::var("BENCH_1347_CTX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(16384);
        let gen_steps: usize = std::env::var("BENCH_1347_GEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(64);
        let median_f64 = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|a, b| a.total_cmp(b));
            v[v.len() / 2]
        };
        let dir = std::env::var("Q38_MODEL_DIR")
            .unwrap_or_else(|_| "/models/canonical/qwen38-flist-3.5bpw".to_string());
        let mut eng = Qwen38GpuEngine::load_from_dir(std::path::Path::new(&dir), ctx_len + 4096)
            .expect("load Qwen38GpuEngine");
        let prompt: Vec<u32> = (0usize..ctx_len)
            .map(|i| 100 + ((i.wrapping_mul(131) + 17) % 30_000) as u32)
            .collect();
        let set_u4 = |eng: &mut Qwen38GpuEngine, on: bool| {
            if eng.hot_env.qsa_prefetch_u4 != on {
                eng.hot_env.qsa_prefetch_u4 = on;
                eng.decode_graph = None;
            }
        };
        let parity_run = |eng: &mut Qwen38GpuEngine, on: bool| -> Vec<u32> {
            set_u4(eng, on);
            eng.reset().unwrap();
            let (first, _) = eng.prefill_tokens(&prompt).unwrap();
            let mut out = vec![first];
            let mut cur = first;
            for _ in 0..16 {
                cur = eng.forward_greedy_token(cur).unwrap();
                out.push(cur);
            }
            out
        };
        let seq_a = parity_run(&mut eng, false);
        let seq_b = parity_run(&mut eng, true);
        assert_eq!(seq_a, seq_b, "Qwen3.8 #1347 0-ULP mismatch!");

        let mut cur_tok = *seq_b.last().unwrap();
        let mut measure_arm = |eng: &mut Qwen38GpuEngine, on: bool| -> f64 {
            set_u4(eng, on);
            for _ in 0..2 {
                cur_tok = eng.forward_greedy_token(cur_tok).unwrap();
            }
            let t0 = std::time::Instant::now();
            for _ in 0..gen_steps {
                cur_tok = eng.forward_greedy_token(cur_tok).unwrap();
            }
            (gen_steps as f64) / t0.elapsed().as_secs_f64()
        };
        let (mut ta, mut tb, mut wins) = (Vec::new(), Vec::new(), 0usize);
        for _ in 0..rounds {
            let a1 = measure_arm(&mut eng, false);
            let b1 = measure_arm(&mut eng, true);
            let b2 = measure_arm(&mut eng, true);
            let a2 = measure_arm(&mut eng, false);
            if (b1 + b2) > (a1 + a2) {
                wins += 1;
            }
            ta.extend_from_slice(&[a1, a2]);
            tb.extend_from_slice(&[b1, b2]);
        }
        let (ma, mb) = (median_f64(&mut ta), median_f64(&mut tb));
        println!(
            "[1347-ABBA] Qwen3.8 ctx={ctx_len} decode : A={ma:7.2} -> B={mb:7.2} tok/s ({:+.2}%, wins={wins}/{rounds}) 0-ULP=EXACT",
            (mb - ma) / ma * 100.0
        );
    }

    /// Issue `#1351`: Verify Lean 4 LowRustIR guards for Qwen4 DFlash-2 empty-split pruning,
    /// Qwen4 Resident-First MoE, Qwen3.8 Resident-First MoE, and `0-ULP` parity of the
    /// persistent `CpuMoePool::run_prefill_experts_0ulp` vs `run_cpu_experts_parallel_0ulp`.
    #[test]
    fn red_green_1351_resident_first_and_df2_prune_ssot() {
        use crate::generated_low_ir::{
            q38_decode_resident_first_1351_ir, q4_df2_prune_empty_splits_1351_ir,
            q4_moe_resident_first_1351_ir,
        };
        assert_eq!(q4_df2_prune_empty_splits_1351_ir(false), 0);
        assert_eq!(q4_df2_prune_empty_splits_1351_ir(true), 1);

        assert!(q4_moe_resident_first_1351_ir(true, true, 1, true));
        assert!(!q4_moe_resident_first_1351_ir(false, true, 4, true));
        assert!(!q4_moe_resident_first_1351_ir(true, false, 4, true));
        assert!(!q4_moe_resident_first_1351_ir(true, true, 0, true));
        assert!(!q4_moe_resident_first_1351_ir(true, true, 4, false));

        assert!(q38_decode_resident_first_1351_ir(true, 3, 2));
        assert!(!q38_decode_resident_first_1351_ir(false, 3, 2));
        assert!(!q38_decode_resident_first_1351_ir(true, 0, 2));
        assert!(!q38_decode_resident_first_1351_ir(true, 3, 0));

        // 0-ULP parity: CpuMoePool::run_prefill_experts_0ulp == run_cpu_experts_parallel_0ulp
        use crate::qwen38_cpu_moe::{
            quantize_row_g32_i8_f32, run_cpu_experts_parallel_0ulp, CpuExpertJob, CpuIsaTier,
            CpuMoePool, Z24_RECORD_BYTES,
        };
        let mut rec = vec![0u8; Z24_RECORD_BYTES];
        let mut rng = 0xCAFE_BABE_1351_0001_u64;
        for b in &mut rec {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            *b = (rng >> 56) as u8;
        }
        let b_count = 4usize;
        let mut x_i8 = vec![0i8; b_count * Q38_D];
        let mut x_sc = vec![0.0_f32; b_count * (Q38_D / 32)];
        let mut x_sum = vec![0i32; b_count * (Q38_D / 32)];
        for t in 0..b_count {
            let mut x_f32 = vec![0.0_f32; Q38_D];
            for (i, v) in x_f32.iter_mut().enumerate() {
                *v = (((t * 97 + i * 17) % 251) as f32 - 125.0) * 0.01;
            }
            quantize_row_g32_i8_f32(
                &x_f32,
                &mut x_i8[t * Q38_D..(t + 1) * Q38_D],
                &mut x_sc[t * (Q38_D / 32)..(t + 1) * (Q38_D / 32)],
                &mut x_sum[t * (Q38_D / 32)..(t + 1) * (Q38_D / 32)],
            );
        }
        let exp_pairs: Vec<i32> = (0..b_count as i32).map(|t| (t << 8) | 2).collect();
        let sel_wts11 = vec![0.25_f32; b_count * 11];
        let jobs = vec![
            CpuExpertJob {
                gate_ptr: rec.as_ptr(),
                up_ptr: rec.as_ptr(),
                down_ptr: rec.as_ptr(),
                start: 0,
                end: 2,
                compact_off: 0,
            },
            CpuExpertJob {
                gate_ptr: rec.as_ptr(),
                up_ptr: rec.as_ptr(),
                down_ptr: rec.as_ptr(),
                start: 2,
                end: 4,
                compact_off: 2,
            },
        ];
        let up_bases: u32 = 0x7676_7676;
        let dn_bases: u32 = 0x0000_7676;
        let tier = CpuIsaTier::detect();
        let mut out_ref = vec![0u16; b_count * Q38_D];
        let mut slot_ref = vec![0i32; b_count];
        run_cpu_experts_parallel_0ulp(
            tier,
            &jobs,
            up_bases,
            dn_bases,
            &exp_pairs,
            &x_i8,
            &x_sc,
            &x_sum,
            &sel_wts11,
            out_ref.as_mut_ptr() as usize,
            slot_ref.as_mut_ptr() as usize,
            2,
        );
        let mut out_pool = vec![0u16; b_count * Q38_D];
        let mut slot_pool = vec![0i32; b_count];
        let mut pool = CpuMoePool::new(2);
        pool.run_prefill_experts_0ulp(
            tier,
            &jobs,
            up_bases,
            dn_bases,
            &exp_pairs,
            &x_i8,
            &x_sc,
            &x_sum,
            &sel_wts11,
            out_pool.as_mut_ptr() as usize,
            slot_pool.as_mut_ptr() as usize,
        );
        assert_eq!(slot_ref, slot_pool, "CpuMoePool prefill slot10 mismatch");
        assert_eq!(
            out_ref, out_pool,
            "CpuMoePool prefill 0-ULP output mismatch"
        );
    }

    /// Physical Blackwell (`sm_120a`) `0-ULP` & `N=6` ABBA verification for `#1351` Part A2:
    /// Qwen3.8 `CalibratedMixed` offload Resident-First MoE B=1 decode (`#1319` rollout)
    /// and persistent lock-free prefill CPU MoE pool.
    #[test]
    #[ignore = "requires physical Blackwell GPU (32GB offload) and canonical Qwen3.8 weights"]
    fn gpu_1351_qwen38_hybrid_resident_first_0ulp_abba() {
        let rounds: usize = std::env::var("BENCH_1351_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let gen_steps: usize = std::env::var("BENCH_1351_GEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(48);
        let median_f64 = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|a, b| a.total_cmp(b));
            v[v.len() / 2]
        };
        let dir = std::env::var("Q38_MODEL_DIR")
            .unwrap_or_else(|_| "/models/canonical/qwen38-flist-3.5bpw".to_string());
        let mut eng = Qwen38GpuEngine::load_from_dir(std::path::Path::new(&dir), 4096)
            .expect("load Qwen38GpuEngine");
        let prompt: Vec<u32> = (0usize..512)
            .map(|i| 100 + ((i.wrapping_mul(131) + 17) % 30_000) as u32)
            .collect();
        let run_arm = |eng: &mut Qwen38GpuEngine, rf: bool, n_toks: usize| -> (f64, Vec<u32>) {
            eng.hot_env.moe_resident_first = rf;
            eng.reset().unwrap();
            let (first, _) = eng.prefill_tokens(&prompt).unwrap();
            let mut out = vec![first];
            let mut cur = first;
            let t0 = std::time::Instant::now();
            for _ in 0..n_toks {
                cur = eng.forward_greedy_token(cur).unwrap();
                out.push(cur);
            }
            let tps = (n_toks as f64) / t0.elapsed().as_secs_f64();
            (tps, out)
        };
        let (_, seq_a) = run_arm(&mut eng, false, 16);
        let (_, seq_b) = run_arm(&mut eng, true, 16);
        assert_eq!(seq_a, seq_b, "Qwen3.8 #1351 Resident-First 0-ULP mismatch!");

        let (mut ta, mut tb, mut wins) = (Vec::new(), Vec::new(), 0usize);
        for _ in 0..rounds {
            let (a1, s1) = run_arm(&mut eng, false, gen_steps);
            let (b1, s2) = run_arm(&mut eng, true, gen_steps);
            let (b2, s3) = run_arm(&mut eng, true, gen_steps);
            let (a2, s4) = run_arm(&mut eng, false, gen_steps);
            assert_eq!(s1, s2);
            assert_eq!(s2, s3);
            assert_eq!(s3, s4);
            if (b1 + b2) > (a1 + a2) {
                wins += 1;
            }
            ta.extend_from_slice(&[a1, a2]);
            tb.extend_from_slice(&[b1, b2]);
        }
        let (ma, mb) = (median_f64(&mut ta), median_f64(&mut tb));
        println!(
            "[1351-Q38-RF-ABBA] Qwen3.8 mixed decode ({gen_steps} tok): A={ma:7.2} -> B={mb:7.2} tok/s ({:+.2}%, wins={wins}/{rounds}) 0-ULP=EXACT",
            (mb - ma) / ma * 100.0
        );
    }

    /// Physical Blackwell (`sm_120a`) `0-ULP` & `N=6` ABBA verification for `#1353`:
    /// Qwen3.8 `C=1` host PLE+GDN recurrent snapshot restore (`+0 B` VRAM) on branching turns.
    #[test]
    #[ignore = "requires physical Blackwell GPU and canonical Qwen3.8 weights"]
    fn gpu_1353_qwen38_host_snap_prefix_reuse_0ulp_abba() {
        let dir = std::env::var("Q38_MODEL_DIR")
            .unwrap_or_else(|_| "/models/canonical/qwen38-flist-3.5bpw".to_string());
        let prefix_len: usize = std::env::var("BENCH_1353_PREFIX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(4096);
        let delta_len: usize = std::env::var("BENCH_1353_DELTA")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(64);
        let rounds: usize = std::env::var("BENCH_1353_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let median_f64 = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|a, b| a.total_cmp(b));
            v[v.len() / 2]
        };
        let mut eng = Qwen38GpuEngine::load_from_dir(Path::new(&dir), prefix_len + delta_len + 256)
            .expect("load Qwen38GpuEngine");
        let prefix: Vec<u32> = (0..prefix_len)
            .map(|i| 100 + ((i.wrapping_mul(131) + 17) % 30_000) as u32)
            .collect();
        let delta: Vec<u32> = (0..delta_len)
            .map(|i| 200 + ((i.wrapping_mul(97) + 31) % 30_000) as u32)
            .collect();
        let mut full_prompt = prefix.clone();
        full_prompt.extend_from_slice(&delta);

        // 1. Cold full prefill baseline
        eng.reset().unwrap();
        let (f_cold, _) = eng.prefill_tokens(&full_prompt).unwrap();
        let mut seq_cold = vec![f_cold];
        let mut cur = f_cold;
        for _ in 0..16 {
            cur = eng.forward_greedy_token(cur).unwrap();
            seq_cold.push(cur);
        }

        // 2. Prefix prefill -> host snapshot (+0 B VRAM) -> diverge -> restore -> delta prefill
        eng.reset().unwrap();
        let _ = eng.prefill_tokens(&prefix).unwrap();
        let snap = eng.snapshot_recurrent_state_host(&prefix).unwrap();
        let diverge: Vec<u32> = (0..32).map(|i| 5000 + i as u32).collect();
        let _ = eng.prefill_tokens(&diverge).unwrap();

        eng.restore_recurrent_state_host(&snap).unwrap();
        let (f_reuse, _) = eng.prefill_tokens(&delta).unwrap();
        let mut seq_reuse = vec![f_reuse];
        let mut cur_r = f_reuse;
        for _ in 0..16 {
            cur_r = eng.forward_greedy_token(cur_r).unwrap();
            seq_reuse.push(cur_r);
        }
        assert_eq!(
            seq_cold, seq_reuse,
            "Qwen3.8 #1353 host snapshot 0-ULP mismatch!"
        );

        // 3. N=6 ABBA TTFT (ms)
        let run_cold = |eng: &mut Qwen38GpuEngine| -> f64 {
            let t0 = std::time::Instant::now();
            eng.reset().unwrap();
            let (f, _) = eng.prefill_tokens(&full_prompt).unwrap();
            assert_eq!(f, f_cold);
            t0.elapsed().as_secs_f64() * 1e3
        };
        let run_reuse = |eng: &mut Qwen38GpuEngine| -> f64 {
            let t0 = std::time::Instant::now();
            eng.restore_recurrent_state_host(&snap).unwrap();
            let (f, _) = eng.prefill_tokens(&delta).unwrap();
            assert_eq!(f, f_cold);
            t0.elapsed().as_secs_f64() * 1e3
        };
        let (mut ta, mut tb, mut wins) = (Vec::new(), Vec::new(), 0usize);
        for _ in 0..rounds {
            let a1 = run_cold(&mut eng);
            let b1 = run_reuse(&mut eng);
            let b2 = run_reuse(&mut eng);
            let a2 = run_cold(&mut eng);
            if (b1 + b2) < (a1 + a2) {
                wins += 1;
            }
            ta.extend_from_slice(&[a1, a2]);
            tb.extend_from_slice(&[b1, b2]);
        }
        let (ma, mb) = (median_f64(&mut ta), median_f64(&mut tb));
        println!(
            "[1353-Q38-REUSE-ABBA] prefix={prefix_len} delta={delta_len}: Cold={ma:7.2}ms -> Reuse={mb:6.2}ms ({:.2}x speedup, wins={wins}/{rounds}) 0-ULP=EXACT",
            ma / mb
        );
    }
}
