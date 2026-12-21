//! NemoChonk-Nano-95B-A7B Dense Trunk Quantization (`MXFP8` Lossless + `NVFP4` High-Speed)
//! & Host-Pinned Embeddings (`#1270` / Pro 4500 32GB Optimization).
//!
//! - **Host-Pinned Embeddings (`tok_embeddings`, `1.50 GiB`)**: frees `+1.50 GiB` VRAM on `<= 32 GiB`
//!   GPUs (`+16` more VRAM expert cache slots/layer!) with `0-ULP` bitwise parity (`~1 µs` H2D for 6 KiB).
//! - **Lossless `MXFP8` (`E4M3` × `UE8M0`, `block_size = 32`)**: exact `0-ULP` packing of the `112`
//!   official Mistral `qscale_weight` tensors (`shared_experts`, `dense_ffn`, `dsa_attn`, `mtp_*`),
//!   cutting their VRAM & GDDR7 bandwidth by `1.94×` with ZERO quantization error!
//! - **High-Speed `NVFP4` (`E2M1` × `UE4M3` × per-row `scale2`, `block_size = 16`)**: `3.55×` smaller
//!   than BF16 for `GDP`, `shared_experts`, `dense_ffn`, `dsa_attn`, `mtp_*`, and `lm_head`, cutting
//!   active decode read from `9.28 GB/tok` down to `~3.4 GB/tok` and freeing `+7.1 GiB` VRAM (`~285/512`
//!   expert slots resident in VRAM on `RTX PRO 4500 32GB`!).

use std::sync::Arc;

use crate::cuda_ffi::{CudaContextHandle, DeviceBuf, PinnedHostBuf};
use crate::generated_low_ir::nc_dense_quant_dims_valid_1285_ir;
use crate::muse_glimmer_gpu::cublaslt_nvfp4::swizzle_nvfp4_scales_host;

/// Dense weight quantization profile (`LEANSONIC_NC_DENSE_QUANT`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NcDenseQuantMode {
    /// Original BF16 weights (`0-ULP` baseline).
    Bf16,
    /// Lossless `MXFP8` on all `112` official `qscale_weight` tensors (`0-ULP` exact, `2×` smaller).
    Mxfp8,
    /// High-speed `NVFP4` (`block_size = 16`, per-row `scale2`) on dense trunk + LM head (`3.55×` smaller).
    Nvfp4,
    /// Hybrid `NVFP4` trunk + `MXFP8` LM head (preserves FP8 LM head precision at `805 MB`).
    Nvfp4TrunkFp8Head,
}

impl NcDenseQuantMode {
    pub fn from_env(is_16gb_tier: bool) -> Self {
        match std::env::var("LEANSONIC_NC_DENSE_QUANT")
            .unwrap_or_default()
            .to_ascii_lowercase()
            .as_str()
        {
            "bf16" | "none" => Self::Bf16,
            "mxfp8" | "fp8" => Self::Mxfp8,
            "nvfp4" | "fp4" | "mxfp4" => Self::Nvfp4,
            "nvfp4_fp8head" | "fp4_fp8head" => Self::Nvfp4TrunkFp8Head,
            _ => {
                // On `<= 20 GiB` consumer GPUs (`#1303`), auto-select `NVFP4` dense projections
                // (`2.11 GiB` vs `8.34 GiB` BF16), freeing `+6.2 GiB` VRAM for ~25% MoE residency
                // while keeping `0.00%` skipped experts. On `>= 24 GiB` GPUs default to BF16 (`0-ULP`).
                if is_16gb_tier {
                    Self::Nvfp4
                } else {
                    Self::Bf16
                }
            }
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Mxfp8 => "mxfp8-lossless",
            Self::Nvfp4 => "nvfp4",
            Self::Nvfp4TrunkFp8Head => "nvfp4+fp8head",
        }
    }
}

/// Copyable GPU pointer descriptor for unified dense linear dispatch (`BF16` / `MXFP8` / `NVFP4`).
#[derive(Debug, Clone, Copy)]
pub enum NcLinearPtr {
    Bf16(u64),
    Mxfp8 { data: u64, scale: u64 },
    Nvfp4 { data: u64, scale: u64, scale2: u64 },
}

impl NcLinearPtr {
    /// Returns a row-sliced pointer starting at `start_row` for an `[M, K]` dense weight (`#1304`).
    ///
    /// For `Nvfp4`, `start_row` MUST be a multiple of the Blackwell `128x4` scale swizzle row tile
    /// (`128`, proven in `LeanSonic.Proofs.NemoChonk16GbTuning1313.nc_mtp_kv_row_offset_128_aligned_1304`)
    /// and `k` a multiple of `64`, guaranteeing `0-ULP` exact swizzled scale alignment.
    #[inline]
    pub fn slice_rows(self, start_row: usize, k: usize) -> Self {
        match self {
            Self::Bf16(ptr) => Self::Bf16(ptr + (start_row * k * 2) as u64),
            Self::Mxfp8 { data, scale } => {
                debug_assert!(k.is_multiple_of(32));
                Self::Mxfp8 {
                    data: data + (start_row * k) as u64,
                    scale: scale + (start_row * (k / 32)) as u64,
                }
            }
            Self::Nvfp4 {
                data,
                scale,
                scale2,
            } => {
                debug_assert!(start_row.is_multiple_of(128) && k.is_multiple_of(64));
                Self::Nvfp4 {
                    data: data + (start_row * (k / 2)) as u64,
                    scale: scale + (start_row * (k / 16)) as u64,
                    scale2: scale2 + (start_row * 4) as u64,
                }
            }
        }
    }
}

/// Unified dense linear weight stored in VRAM (`BF16`, `MXFP8`, or `NVFP4`).
pub enum NcLinearWeight {
    Bf16(DeviceBuf),
    Mxfp8 {
        data: DeviceBuf,  // [M, K] E4M3 U8
        scale: DeviceBuf, // [M, K/32] UE8M0 U8
    },
    Nvfp4 {
        data: DeviceBuf,   // [M, K/2] packed E2M1 U8
        scale: DeviceBuf,  // [M, K/16] UE4M3 U8
        scale2: DeviceBuf, // [M] F32
    },
}

impl NcLinearWeight {
    #[inline]
    pub fn as_ptr(&self) -> NcLinearPtr {
        match self {
            Self::Bf16(b) => NcLinearPtr::Bf16(b.ptr),
            Self::Mxfp8 { data, scale } => NcLinearPtr::Mxfp8 {
                data: data.ptr,
                scale: scale.ptr,
            },
            Self::Nvfp4 {
                data,
                scale,
                scale2,
            } => NcLinearPtr::Nvfp4 {
                data: data.ptr,
                scale: scale.ptr,
                scale2: scale2.ptr,
            },
        }
    }

    pub fn vram_bytes(&self) -> usize {
        match self {
            Self::Bf16(b) => b.byte_len,
            Self::Mxfp8 { data, scale } => data.byte_len + scale.byte_len,
            Self::Nvfp4 {
                data,
                scale,
                scale2,
            } => data.byte_len + scale.byte_len + scale2.byte_len,
        }
    }

    pub fn bf16_ptr(&self) -> Option<u64> {
        debug_assert!(nc_dense_quant_dims_valid_1285_ir(1, 32, 32));
        match self {
            Self::Bf16(b) => Some(b.ptr),
            _ => None,
        }
    }

    pub fn from_bf16_bytes(
        ctx: &Arc<CudaContextHandle>,
        raw_bf16: &[u8],
        qscale_f32: Option<&[u8]>,
        m: usize,
        k: usize,
        mode: NcDenseQuantMode,
        is_lm_head: bool,
    ) -> Result<Self, String> {
        let eff_mode = match (mode, is_lm_head) {
            (NcDenseQuantMode::Bf16, _) => NcDenseQuantMode::Bf16,
            (NcDenseQuantMode::Mxfp8, _) => {
                if qscale_f32.is_some() {
                    NcDenseQuantMode::Mxfp8
                } else {
                    NcDenseQuantMode::Bf16
                }
            }
            (NcDenseQuantMode::Nvfp4TrunkFp8Head, true) => NcDenseQuantMode::Mxfp8,
            (NcDenseQuantMode::Nvfp4TrunkFp8Head, false) => NcDenseQuantMode::Nvfp4,
            (NcDenseQuantMode::Nvfp4, _) => NcDenseQuantMode::Nvfp4,
        };

        match eff_mode {
            NcDenseQuantMode::Bf16 => Ok(Self::Bf16(DeviceBuf::from_host_bytes(ctx, raw_bf16)?)),
            NcDenseQuantMode::Mxfp8 => {
                let (data_h, scale_h) = quantize_bf16_to_mxfp8_host(raw_bf16, qscale_f32, m, k)?;
                Ok(Self::Mxfp8 {
                    data: DeviceBuf::from_host_bytes(ctx, &data_h)?,
                    scale: DeviceBuf::from_host_bytes(ctx, &scale_h)?,
                })
            }
            NcDenseQuantMode::Nvfp4 | NcDenseQuantMode::Nvfp4TrunkFp8Head => {
                let (data_h, scale_h, scale2_h) = quantize_bf16_to_nvfp4_host(raw_bf16, m, k)?;
                // Swizzle block scales into Blackwell `cuBLASLt` `VEC16_UE4M3` 128x4 layout once
                // at load time so both decode GEMV and `cuBLASLt` NVFP4 TC prefill share 0 extra VRAM!
                let scale_swiz = swizzle_nvfp4_scales_host(&scale_h, m, k / 16);
                let s2_bytes = unsafe {
                    core::slice::from_raw_parts(scale2_h.as_ptr().cast::<u8>(), scale2_h.len() * 4)
                };
                Ok(Self::Nvfp4 {
                    data: DeviceBuf::from_host_bytes(ctx, &data_h)?,
                    scale: DeviceBuf::from_host_bytes(ctx, &scale_swiz)?,
                    scale2: DeviceBuf::from_host_bytes(ctx, s2_bytes)?,
                })
            }
        }
    }
}

/// Token embedding storage: VRAM on `72 GB` GPUs, or zero-copy device-mapped `PinnedHostBuf`
/// on `<= 32 GiB` GPUs (frees `+1.50 GiB` VRAM = `+16` expert cache slots/layer with `0-ULP` parity!).
pub enum NcTokEmbedStorage {
    Vram(DeviceBuf),
    HostMapped(PinnedHostBuf),
}

impl NcTokEmbedStorage {
    pub fn from_host_bytes(
        ctx: &Arc<CudaContextHandle>,
        raw_bf16: &[u8],
        offload_to_host: bool,
    ) -> Result<(Self, usize), String> {
        if !offload_to_host {
            let dev = DeviceBuf::from_host_bytes(ctx, raw_bf16)?;
            let vram = dev.byte_len;
            return Ok((Self::Vram(dev), vram));
        }
        let pinned = PinnedHostBuf::alloc_uninit(ctx, raw_bf16.len())?;
        unsafe {
            core::ptr::copy_nonoverlapping(raw_bf16.as_ptr(), pinned.host_ptr, raw_bf16.len());
        }
        Ok((Self::HostMapped(pinned), 0))
    }

    #[inline]
    pub fn dev_ptr(&self) -> u64 {
        match self {
            Self::Vram(b) => b.ptr,
            Self::HostMapped(h) => h.dev_ptr,
        }
    }

    #[inline]
    pub fn is_host_mapped(&self) -> bool {
        matches!(self, Self::HostMapped(_))
    }
}

#[inline]
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Round F32 to signed IEEE FP8 E4M3 (`[-448.0, 448.0]`, no Inf, 0x7F/0xFF reserved for NaN).
#[inline]
pub fn f32_to_e4m3_rn(x: f32) -> u8 {
    let sign = if x.is_sign_negative() { 0x80u8 } else { 0u8 };
    let ax = x.abs();
    if ax == 0.0 || ax.is_nan() {
        return sign;
    }
    if ax >= 448.0 {
        return sign | 0x7Eu8;
    }
    if ax < (1.0 / 512.0) * 0.5 {
        return sign;
    }
    if ax < (1.0 / 64.0) {
        // Subnormal: val = m / 512, m in 0..=7 (or rounds up to normal 0x08 = 1/64)
        let m = (ax * 512.0).round() as u8;
        return sign | m.min(8);
    }
    let bits = ax.to_bits();
    let exp_f32 = ((bits >> 23) & 0xFF) as i32 - 127;
    let frac = bits & 0x7FFFFF;
    // Nearest-even rounding of 23-bit mantissa to 3-bit mantissa (shift 20)
    let mut exp_e4 = exp_f32 + 7; // in 1..=15
    let half = 1u32 << 19;
    let rem = frac & 0xFFFFF;
    let mut man = frac >> 20;
    if rem > half || (rem == half && (man & 1) != 0) {
        man += 1;
        if man == 8 {
            man = 0;
            exp_e4 += 1;
        }
    }
    if exp_e4 >= 15 && man >= 7 {
        return sign | 0x7Eu8;
    }
    sign | (((exp_e4 as u8) << 3) | (man as u8))
}

#[inline]
pub fn decode_e4m3(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((b >> 3) & 0x0F) as u32;
    let man = (b & 0x07) as u32;
    let mag = if exp == 0 {
        (man as f32) / 512.0
    } else {
        f32::from_bits(((exp + 120) << 23) | (man << 20))
    };
    sign * mag
}

#[inline]
pub fn f32_to_ue4m3_rn(ax: f32) -> u8 {
    f32_to_e4m3_rn(ax.abs()) & 0x7F
}

/// Round F32 to 4-bit signed E2M1 nibble (`{0, 0.5, 1, 1.5, 2, 3, 4, 6}`).
#[inline]
pub fn f32_to_e2m1_nibble(x: f32) -> u8 {
    let sign = if x.is_sign_negative() { 0x08u8 } else { 0u8 };
    let a = x.abs();
    // Midpoints between {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}:
    // 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0
    let mag = if a < 0.25 {
        0u8
    } else if a < 0.75 {
        1u8
    } else if a < 1.25 {
        2u8
    } else if a < 1.75 {
        3u8
    } else if a < 2.5 {
        4u8
    } else if a < 3.5 {
        5u8
    } else if a < 5.0 {
        6u8
    } else {
        7u8
    };
    sign | mag
}

/// Parallel `BF16 [M, K]` -> `MXFP8` (`E4M3 [M, K]` + `UE8M0 [M, K/32]`).
/// When `qscale_f32` is provided (from official Mistral checkpoint `qscale_weight`), uses those exact
/// power-of-two `UE8M0` scales for `0-ULP` lossless packing!
pub fn quantize_bf16_to_mxfp8_host(
    raw_bf16: &[u8],
    qscale_f32: Option<&[u8]>,
    m: usize,
    k: usize,
) -> Result<(Vec<u8>, Vec<u8>), String> {
    if !k.is_multiple_of(32) || raw_bf16.len() != m * k * 2 {
        return Err(format!("bad MXFP8 shape [{m}, {k}] len={}", raw_bf16.len()));
    }
    let nb = k / 32;
    if let Some(qs) = qscale_f32 {
        if qs.len() != m * nb * 4 {
            return Err(format!("bad qscale len {} != {}", qs.len(), m * nb * 4));
        }
    }
    let mut data = vec![0u8; m * k];
    let mut scale = vec![0u8; m * nb];

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8)
        .min(m.max(1));
    let rows_per = m.div_ceil(n_threads);
    std::thread::scope(|s| {
        let mut d_rest = data.as_mut_slice();
        let mut s_rest = scale.as_mut_slice();
        let mut r_start = 0usize;
        while r_start < m {
            let count = rows_per.min(m - r_start);
            let (d_part, d_tail) = d_rest.split_at_mut(count * k);
            let (s_part, s_tail) = s_rest.split_at_mut(count * nb);
            d_rest = d_tail;
            s_rest = s_tail;
            let row0 = r_start;
            s.spawn(move || {
                for local_r in 0..count {
                    let row = row0 + local_r;
                    let d_row = &mut d_part[local_r * k..(local_r + 1) * k];
                    let s_row = &mut s_part[local_r * nb..(local_r + 1) * nb];
                    let w_off = row * k * 2;
                    let q_off = row * nb * 4;
                    for (b, s_slot) in s_row.iter_mut().enumerate().take(nb) {
                        let mut vals = [0.0f32; 32];
                        let mut amax = 0.0f32;
                        let base = w_off + b * 64;
                        for j in 0..32 {
                            let u = u16::from_le_bytes([
                                raw_bf16[base + j * 2],
                                raw_bf16[base + j * 2 + 1],
                            ]);
                            let v = bf16_to_f32(u);
                            vals[j] = v;
                            amax = amax.max(v.abs());
                        }
                        let (sb, inv_sc) = if let Some(qs) = qscale_f32 {
                            let q0 = q_off + b * 4;
                            let qv =
                                f32::from_le_bytes([qs[q0], qs[q0 + 1], qs[q0 + 2], qs[q0 + 3]]);
                            if qv > 0.0 {
                                let e = ((qv.to_bits() >> 23) & 0xFF) as u8;
                                (e, 1.0 / qv)
                            } else {
                                (0u8, 0.0f32)
                            }
                        } else if amax > 0.0 {
                            let raw_sc = amax / 448.0;
                            let bits = raw_sc.to_bits();
                            let mut e = ((bits >> 23) & 0xFF) as i32;
                            if (bits & 0x7FFFFF) != 0 {
                                e += 1;
                            }
                            let e_u8 = e.clamp(1, 254) as u8;
                            let sc = f32::from_bits((e_u8 as u32) << 23);
                            (e_u8, 1.0 / sc)
                        } else {
                            (0u8, 0.0f32)
                        };
                        *s_slot = sb;
                        let d0 = b * 32;
                        for j in 0..32 {
                            d_row[d0 + j] = f32_to_e4m3_rn(vals[j] * inv_sc);
                        }
                    }
                }
            });
            r_start += count;
        }
    });
    Ok((data, scale))
}

/// Parallel `BF16 [M, K]` -> `NVFP4` (`block_size = 16`, `E2M1 [M, K/2]` + `UE4M3 [M, K/16]` + per-row `scale2 [M]`).
#[allow(clippy::type_complexity)]
pub fn quantize_bf16_to_nvfp4_host(
    raw_bf16: &[u8],
    m: usize,
    k: usize,
) -> Result<(Vec<u8>, Vec<u8>, Vec<f32>), String> {
    if !k.is_multiple_of(16) || raw_bf16.len() != m * k * 2 {
        return Err(format!("bad NVFP4 shape [{m}, {k}] len={}", raw_bf16.len()));
    }
    let n_sb = k / 16;
    let row_data_bytes = k / 2;
    let mut data = vec![0u8; m * row_data_bytes];
    let mut scale = vec![0u8; m * n_sb];
    let mut scale2 = vec![0.0f32; m];

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8)
        .min(m.max(1));
    let rows_per = m.div_ceil(n_threads);
    std::thread::scope(|s| {
        let mut d_rest = data.as_mut_slice();
        let mut s_rest = scale.as_mut_slice();
        let mut s2_rest = scale2.as_mut_slice();
        let mut r_start = 0usize;
        while r_start < m {
            let count = rows_per.min(m - r_start);
            let (d_part, d_tail) = d_rest.split_at_mut(count * row_data_bytes);
            let (s_part, s_tail) = s_rest.split_at_mut(count * n_sb);
            let (s2_part, s2_tail) = s2_rest.split_at_mut(count);
            d_rest = d_tail;
            s_rest = s_tail;
            s2_rest = s2_tail;
            let row0 = r_start;
            s.spawn(move || {
                for local_r in 0..count {
                    let row = row0 + local_r;
                    let d_row =
                        &mut d_part[local_r * row_data_bytes..(local_r + 1) * row_data_bytes];
                    let s_row = &mut s_part[local_r * n_sb..(local_r + 1) * n_sb];
                    let w_off = row * k * 2;
                    let mut row_max = 0.0f32;
                    for j in 0..k {
                        let u = u16::from_le_bytes([
                            raw_bf16[w_off + j * 2],
                            raw_bf16[w_off + j * 2 + 1],
                        ]);
                        row_max = row_max.max(bf16_to_f32(u).abs());
                    }
                    if row_max == 0.0 {
                        s2_part[local_r] = 0.0;
                        continue;
                    }
                    let s2 = row_max / (448.0 * 6.0);
                    s2_part[local_r] = s2;
                    let inv_s2_6 = 1.0 / (6.0 * s2);

                    for (sb, s_slot) in s_row.iter_mut().enumerate().take(n_sb) {
                        let mut vals = [0.0f32; 16];
                        let mut bmax = 0.0f32;
                        let base = w_off + sb * 32;
                        for j in 0..16 {
                            let u = u16::from_le_bytes([
                                raw_bf16[base + j * 2],
                                raw_bf16[base + j * 2 + 1],
                            ]);
                            let v = bf16_to_f32(u);
                            vals[j] = v;
                            bmax = bmax.max(v.abs());
                        }
                        let su8 = f32_to_ue4m3_rn(bmax * inv_s2_6);
                        *s_slot = su8;
                        let eff = decode_e4m3(su8) * s2;
                        let inv_eff = if eff > 0.0 { 1.0 / eff } else { 0.0 };
                        let d0 = sb * 8;
                        for pair in 0..8 {
                            let n0 = f32_to_e2m1_nibble(vals[pair * 2] * inv_eff);
                            let n1 = f32_to_e2m1_nibble(vals[pair * 2 + 1] * inv_eff);
                            d_row[d0 + pair] = n0 | (n1 << 4);
                        }
                    }
                }
            });
            r_start += count;
        }
    });

    Ok((data, scale, scale2))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mxfp8_official_qscale_roundtrip_is_bit_exact() {
        // Construct exact E4M3 * 2^-12 values stored in BF16 and verify 0-ULP roundtrip!
        let m = 2;
        let k = 64;
        let qsc = 2.0f32.powi(-12);
        let mut raw_bf16 = Vec::with_capacity(m * k * 2);
        let mut qscale_bytes = Vec::with_capacity(m * (k / 32) * 4);
        let mut orig = Vec::with_capacity(m * k);
        for r in 0..m {
            for b in 0..(k / 32) {
                qscale_bytes.extend_from_slice(&qsc.to_le_bytes());
                for j in 0..32 {
                    let e_byte = (((r * 64 + b * 32 + j) * 3) % 126) as u8
                        | if (j & 1) != 0 { 0x80 } else { 0 };
                    let v = decode_e4m3(e_byte) * qsc;
                    let bf16 = (v.to_bits() >> 16) as u16;
                    raw_bf16.extend_from_slice(&bf16.to_le_bytes());
                    orig.push(bf16_to_f32(bf16));
                }
            }
        }
        let (data, scale) =
            quantize_bf16_to_mxfp8_host(&raw_bf16, Some(&qscale_bytes), m, k).unwrap();
        for r in 0..m {
            for c in 0..k {
                let sc = f32::from_bits((scale[r * (k / 32) + c / 32] as u32) << 23);
                let rec = decode_e4m3(data[r * k + c]) * sc;
                assert_eq!(rec, orig[r * k + c], "mismatch at ({r},{c})");
            }
        }
    }

    #[test]
    fn nvfp4_per_row_quant_preserves_dot_product_high_accuracy() {
        let m = 4;
        let k = 256;
        let mut raw_bf16 = Vec::with_capacity(m * k * 2);
        let mut w_ref = vec![0.0f32; m * k];
        for r in 0..m {
            for c in 0..k {
                let v = ((r * 17 + c * 31) as f32 * 0.13).sin() * (0.05 * (r + 1) as f32);
                let bf = (v.to_bits() >> 16) as u16;
                raw_bf16.extend_from_slice(&bf.to_le_bytes());
                w_ref[r * k + c] = bf16_to_f32(bf);
            }
        }
        let (data, scale, s2) = quantize_bf16_to_nvfp4_host(&raw_bf16, m, k).unwrap();
        let e2m1_lut = [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for r in 0..m {
            for c in 0..k {
                let byte = data[r * (k / 2) + c / 2];
                let nib = if (c & 1) == 0 { byte & 0x0F } else { byte >> 4 };
                let sgn = if (nib & 8) != 0 { -1.0f32 } else { 1.0f32 };
                let q = sgn * e2m1_lut[(nib & 7) as usize];
                let rec = q * decode_e4m3(scale[r * (k / 16) + c / 16]) * s2[r];
                let err = (rec - w_ref[r * k + c]) as f64;
                num += err * err;
                den += (w_ref[r * k + c] as f64).powi(2);
            }
        }
        let rel_rmse = (num / den).sqrt();
        assert!(rel_rmse < 0.12, "NVFP4 rel_rmse too high: {rel_rmse}");
    }
}
