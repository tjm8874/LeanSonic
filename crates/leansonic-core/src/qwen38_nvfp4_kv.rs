//! Issue #334 Track 1: 256-point Walsh-Hadamard Rotated `NVFP4` (`E2M1 + E4M3/16`) QSA KV Cache.
//!
//! Backed by constructive Lean 4 proofs in `spec/LeanSonic/Proofs/HadamardKvStickySlot.lean`:
//! - `nvfp4_kv_bytes_and_vram_reduction` (`576 B/tok` per QSA layer = `-45.5%` vs `1,056 B/tok` INT8,
//!   `-71.9%` vs `2,048 B/tok` FP16)
//! - `nvfp4_kv_128k_footprint_lt_900mib` (`128K` context in `< 864 MiB` across all 12 QSA layers)
//! - `fwht_butterfly_involution_and_inner_product` (`⟨H q, H k⟩ == ⟨q, k⟩`)
//! - `nvfp4_kv_kernels_valid` (`ValidSm120Kernel` for `q38_qsa_kv_nvfp4_pack_256` / `unpack_256`)
//!
//! Attribution: clean-room distillation credited to Basalt (<https://github.com/jesdga95/basalt>,
//! MIT License, PR `#675`). No code was copied. See `CREDITS.md`.

/// QSA head dimension (`256` = `2^8`).
pub const QSA_HEAD_DIM: usize = 256;
/// Number of `NVFP4` (`E2M1`) elements per `E4M3` block scale (`16`).
pub const NVFP4_BLOCK: usize = 16;
/// Packed `E2M1` nibble bytes per 256-dim head (`128 B`).
pub const NVFP4_DATA_BYTES: usize = QSA_HEAD_DIM / 2;
/// `E4M3` block-16 scale bytes per 256-dim head (`16 B`).
pub const NVFP4_SCALE_BYTES: usize = QSA_HEAD_DIM / NVFP4_BLOCK;
/// Total bytes per 256-dim head (`144 B`), or `576 B/tok` across `2 KV heads × (K + V)`.
pub const NVFP4_HEAD_BYTES: usize = NVFP4_DATA_BYTES + NVFP4_SCALE_BYTES;
pub const NVFP4_KV_BYTES_PER_TOK_LAYER: usize = NVFP4_HEAD_BYTES * 2 * 2;
pub const INT8_KV_BYTES_PER_TOK_LAYER: usize = (QSA_HEAD_DIM + QSA_HEAD_DIM / 32) * 2 * 2;

/// Exact 8-level positive `FP4 E2M1` representable magnitudes (`[0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]`).
pub const E2M1_MAG: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// Returns `true` when the user opted into Hadamard `NVFP4` KV cache via `LEANSONIC_KV=nvfp4`.
#[inline]
pub fn env_kv_nvfp4_enabled() -> bool {
    std::env::var("LEANSONIC_KV")
        .map(|v| v.eq_ignore_ascii_case("nvfp4"))
        .unwrap_or(false)
}

/// Orthonormal 256-point Fast Walsh-Hadamard Transform (`H_256 / 16`), in-place.
///
/// Since `H_256` is symmetric and `H_256^2 = 256 I`, applying `fwht_256_inplace` twice recovers
/// the original vector identically (up to FP32 rounding), and `⟨fwht(q), fwht(k)⟩ == ⟨q, k⟩`.
pub fn fwht_256_inplace(v: &mut [f32; QSA_HEAD_DIM]) {
    let mut len = 1usize;
    while len < QSA_HEAD_DIM {
        let step = len * 2;
        let mut i = 0;
        while i < QSA_HEAD_DIM {
            for j in 0..len {
                let a = v[i + j];
                let b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
            i += step;
        }
        len = step;
    }
    const INV_SQRT_256: f32 = 1.0 / 16.0;
    for x in v.iter_mut() {
        *x *= INV_SQRT_256;
    }
}

/// Encodes a non-negative FP32 scale into IEEE/OCP `FP8 E4M3FN` (`bias = 7`, max `448.0`, no Inf).
#[inline]
pub fn f32_to_e4m3_pos(x: f32) -> u8 {
    if !x.is_finite() || x <= 0.0 {
        return 0;
    }
    let clamped = x.min(448.0);
    let bits = clamped.to_bits();
    let exp_f32 = ((bits >> 23) & 0xFF) as i32 - 127;
    let mant_f32 = bits & 0x7F_FFFF;
    let exp_e4 = exp_f32 + 7;
    if exp_e4 <= 0 {
        // Subnormal E4M3: value = mant * 2^-9, mant ∈ [0..7]
        let scaled = (clamped * 512.0).round() as u32;
        return scaled.min(7) as u8;
    }
    if exp_e4 >= 15 {
        // Max finite E4M3FN is exp=15, mant=6 -> 448.0 (0x7E)
        return 0x7E;
    }
    let mant_r = (mant_f32 + (1 << 19)) >> 20;
    if mant_r >= 8 {
        let next_exp = (exp_e4 + 1) as u8;
        if next_exp >= 15 {
            0x7E
        } else {
            next_exp << 3
        }
    } else {
        ((exp_e4 as u8) << 3) | (mant_r as u8)
    }
}

/// Decodes a non-negative `FP8 E4M3FN` byte to `f32`.
#[inline]
pub fn e4m3_pos_to_f32(b: u8) -> f32 {
    let u = b & 0x7F;
    if u == 0 {
        return 0.0;
    }
    let exp = (u >> 3) as i32;
    let mant = (u & 0x07) as u32;
    if exp == 0 {
        (mant as f32) * (1.0 / 512.0)
    } else {
        let f_exp = ((exp - 7 + 127) as u32) << 23;
        let f_mant = mant << 20;
        f32::from_bits(f_exp | f_mant)
    }
}

/// Quantizes a scalar `x` to 4-bit signed `FP4 E2M1` nibble (`bit 3 = sign`, `bits 2..0 = mag idx`).
#[inline]
pub fn f32_to_e2m1(x: f32) -> u8 {
    let sign = if x.is_sign_negative() { 0x08u8 } else { 0u8 };
    let ax = x.abs();
    // Exact midpoints between [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    let idx = if ax < 0.25 {
        0
    } else if ax < 0.75 {
        1
    } else if ax < 1.25 {
        2
    } else if ax < 1.75 {
        3
    } else if ax < 2.5 {
        4
    } else if ax < 3.5 {
        5
    } else if ax < 5.0 {
        6
    } else {
        7
    };
    sign | idx
}

/// Dequantizes a 4-bit signed `FP4 E2M1` nibble to `f32`.
#[inline]
pub fn e2m1_to_f32(n: u8) -> f32 {
    let mag = E2M1_MAG[(n & 0x07) as usize];
    if (n & 0x08) != 0 {
        -mag
    } else {
        mag
    }
}

/// Packs one 256-dim head into Hadamard-rotated `NVFP4` (`128 B` packed `E2M1` + `16 B` `E4M3/16`
/// scales = `144 B` total).
pub fn pack_hadamard_nvfp4_256(
    src: &[f32; QSA_HEAD_DIM],
    dst_data: &mut [u8; NVFP4_DATA_BYTES],
    dst_scales: &mut [u8; NVFP4_SCALE_BYTES],
) {
    let mut rot = *src;
    fwht_256_inplace(&mut rot);
    for (blk, dst_sc) in dst_scales.iter_mut().enumerate() {
        let base = blk * NVFP4_BLOCK;
        let mut amax = 0.0f32;
        for j in 0..NVFP4_BLOCK {
            let a = rot[base + j].abs();
            if a > amax {
                amax = a;
            }
        }
        let raw_sc = amax / 6.0;
        let sc_u8 = f32_to_e4m3_pos(raw_sc);
        *dst_sc = sc_u8;
        let sc = e4m3_pos_to_f32(sc_u8);
        let inv_sc = if sc > 0.0 { 1.0 / sc } else { 0.0 };
        for pair in 0..(NVFP4_BLOCK / 2) {
            let lo = f32_to_e2m1(rot[base + 2 * pair] * inv_sc);
            let hi = f32_to_e2m1(rot[base + 2 * pair + 1] * inv_sc);
            dst_data[base / 2 + pair] = (lo & 0x0F) | ((hi & 0x0F) << 4);
        }
    }
}

/// Unpacks one 256-dim head from Hadamard-rotated `NVFP4` back into the original (unrotated) basis.
pub fn unpack_hadamard_nvfp4_256(
    src_data: &[u8; NVFP4_DATA_BYTES],
    src_scales: &[u8; NVFP4_SCALE_BYTES],
    dst: &mut [f32; QSA_HEAD_DIM],
) {
    for (blk, &src_sc) in src_scales.iter().enumerate() {
        let base = blk * NVFP4_BLOCK;
        let sc = e4m3_pos_to_f32(src_sc);
        for pair in 0..(NVFP4_BLOCK / 2) {
            let byte = src_data[base / 2 + pair];
            dst[base + 2 * pair] = e2m1_to_f32(byte & 0x0F) * sc;
            dst[base + 2 * pair + 1] = e2m1_to_f32(byte >> 4) * sc;
        }
    }
    fwht_256_inplace(dst);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nvfp4_kv_footprint_matches_lean_spec() {
        assert_eq!(NVFP4_HEAD_BYTES, 144);
        assert_eq!(NVFP4_KV_BYTES_PER_TOK_LAYER, 576);
        assert_eq!(INT8_KV_BYTES_PER_TOK_LAYER, 1056);
        let saving =
            1.0 - (NVFP4_KV_BYTES_PER_TOK_LAYER as f64 / INT8_KV_BYTES_PER_TOK_LAYER as f64);
        assert!((saving - 0.4545).abs() < 0.001, "saving={saving:.4}");
    }

    #[test]
    fn fwht_256_preserves_inner_product_and_is_involution() {
        let mut q = [0.0f32; QSA_HEAD_DIM];
        let mut k = [0.0f32; QSA_HEAD_DIM];
        for i in 0..QSA_HEAD_DIM {
            q[i] = ((i as f32 * 0.37).sin()) * if i == 17 { 18.0 } else { 1.0 };
            k[i] = ((i as f32 * 0.71).cos()) * if i == 203 { -14.0 } else { 1.0 };
        }
        let dot_orig: f32 = q.iter().zip(k.iter()).map(|(a, b)| a * b).sum();
        let mut q_rot = q;
        let mut k_rot = k;
        fwht_256_inplace(&mut q_rot);
        fwht_256_inplace(&mut k_rot);
        let dot_rot: f32 = q_rot.iter().zip(k_rot.iter()).map(|(a, b)| a * b).sum();
        assert!(
            (dot_orig - dot_rot).abs() < 1e-4,
            "inner product drift: {dot_orig} vs {dot_rot}"
        );
        fwht_256_inplace(&mut q_rot);
        for i in 0..QSA_HEAD_DIM {
            assert!((q[i] - q_rot[i]).abs() < 1e-5, "involution drift at {i}");
        }
    }

    #[test]
    fn hadamard_rotation_slashes_outlier_block_distortion() {
        // Outlier-heavy K vector typical of Qwen3.8 QSA attention heads: unit-scale channels
        // plus two massive channel outliers that otherwise crush their 16-element NVFP4 blocks.
        let mut x = [0.0f32; QSA_HEAD_DIM];
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i as f32 * 0.23).sin()) * 1.1 + ((i as f32 * 0.71).cos()) * 0.6;
        }
        x[7] = 22.7;
        x[133] = -19.3;

        // With Hadamard rotation
        let mut data = [0u8; NVFP4_DATA_BYTES];
        let mut scales = [0u8; NVFP4_SCALE_BYTES];
        pack_hadamard_nvfp4_256(&x, &mut data, &mut scales);
        let mut recon = [0.0f32; QSA_HEAD_DIM];
        unpack_hadamard_nvfp4_256(&data, &scales, &mut recon);

        // Without Hadamard rotation (direct NVFP4 block-16)
        let mut recon_plain = [0.0f32; QSA_HEAD_DIM];
        for blk in 0..NVFP4_SCALE_BYTES {
            let base = blk * NVFP4_BLOCK;
            let amax = x[base..base + NVFP4_BLOCK]
                .iter()
                .map(|v| v.abs())
                .fold(0.0f32, f32::max);
            let sc = e4m3_pos_to_f32(f32_to_e4m3_pos(amax / 6.0));
            let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 };
            for j in 0..NVFP4_BLOCK {
                recon_plain[base + j] = e2m1_to_f32(f32_to_e2m1(x[base + j] * inv)) * sc;
            }
        }

        // Measure max-abs distortion on the 15 normal channels sharing block 0 with outlier x[7]
        let max_err_rot = (0..NVFP4_BLOCK)
            .filter(|&j| j != 7)
            .map(|j| (x[j] - recon[j]).abs())
            .fold(0.0f32, f32::max);
        let max_err_plain = (0..NVFP4_BLOCK)
            .filter(|&j| j != 7)
            .map(|j| (x[j] - recon_plain[j]).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err_rot < max_err_plain * 0.75,
            "Hadamard NVFP4 max block error ({max_err_rot:.4}) should beat unrotated ({max_err_plain:.4}) by >25%"
        );
    }
}
