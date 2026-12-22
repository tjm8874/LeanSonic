//! Zero-external-crate 4-Way `0-ULP` (`AVX-512 == AVX2 == Scalar == Blackwell`)
//! CPU `Z24` Group-32 `u4 × i8 → i32` MoE engine for hybrid Spilled Prefill (Issue #338).
//!
//! Formal invariants proved in `spec/LeanSonic/Proofs/CpuAvxMoe.lean`:
//! - `vnni_group32_and_row2560_no_i32_overflow` & `avx2_maddubs_no_i16_overflow`
//! - `vnni_affine_dequant_identity`
//! - `four_way_dot_0ulp_eq` (`Avx512Vnni == Avx2Vnni == Avx2Fma == Scalar == BlackwellMmaS8`)
//! - `z24_nibble_unpack_bijective`, `avx_z24_load_in_bounds`, `avx512_z24_pair_load_in_bounds`
//! - `selected_tier_supported_by_host` (zero `SIGILL` across AMD AVX-512 and Intel AVX2)
//! - `hybrid_split_invariant_0ulp` (any `cpu_share ∈ [0, 1]` matches `100% GPU` bit-for-bit!)

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

pub const Z24_RECORD_BYTES: usize = crate::generated_spec::Q38_Z24_RECORD_BYTES_SSOT;
pub const Z24_NIBBLE_BYTES: usize = crate::generated_spec::Q38_Z24_NIBBLE_BYTES_SSOT;
pub const Z24_LO16_BYTES: usize = crate::generated_spec::Q38_Z24_LO16_BYTES_SSOT;
pub const Q38_D: usize = crate::generated_spec::Q38_D_SSOT;
pub const Q38_MOE_FF: usize = crate::generated_spec::Q38_MOE_FF_SSOT;
pub const Q38_TOP_K: usize = crate::generated_spec::Q38_TOP_K_SSOT;
pub const Q38_GROUPS32_UP: usize = crate::generated_spec::Q38_GROUPS32_UP_SSOT; // 80
pub const Q38_GROUPS32_DN: usize = crate::generated_spec::Q38_GROUPS32_DN_SSOT; // 20

/// Runtime-detected x86-64 ISA tier matching `CpuIsaTier` in `CpuAvxMoe.lean`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuIsaTier {
    Scalar,
    Avx2Fma,
    Avx2Vnni,
    Avx512Vnni,
}

impl CpuIsaTier {
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn select_from_caps(
        has_avx512f: bool,
        has_avx512bw: bool,
        has_avx512vl: bool,
        has_avx512vnni: bool,
        has_avx2: bool,
        has_fma: bool,
        has_f16c: bool,
        has_avxvnni: bool,
    ) -> Self {
        match crate::generated_low_ir::q38_select_cpu_isa_tier_ir(
            has_avx512f,
            has_avx512bw,
            has_avx512vl,
            has_avx512vnni,
            has_avx2,
            has_fma,
            has_f16c,
            has_avxvnni,
        ) {
            3 => Self::Avx512Vnni,
            2 => Self::Avx2Vnni,
            1 => Self::Avx2Fma,
            _ => Self::Scalar,
        }
    }

    #[inline]
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            Self::select_from_caps(
                std::arch::is_x86_feature_detected!("avx512f"),
                std::arch::is_x86_feature_detected!("avx512bw"),
                std::arch::is_x86_feature_detected!("avx512vl"),
                std::arch::is_x86_feature_detected!("avx512vnni"),
                std::arch::is_x86_feature_detected!("avx2"),
                std::arch::is_x86_feature_detected!("fma"),
                std::arch::is_x86_feature_detected!("f16c"),
                std::arch::is_x86_feature_detected!("avxvnni"),
            )
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            Self::Scalar
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Avx512Vnni => "AVX-512 VNNI",
            Self::Avx2Vnni => "AVX-VNNI",
            Self::Avx2Fma => "AVX2+FMA",
            Self::Scalar => "Scalar",
        }
    }
}

/// Exact IEEE-754 binary16 -> binary32 conversion (matching Blackwell `__half2float`).
#[inline]
pub fn f16_to_f32_0ulp(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = 127i32 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        return f32::from_bits(sign | ((e as u32) << 23) | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
}

/// Exact IEEE-754 binary32 -> binary16 round-to-nearest-even conversion
/// (bit-for-bit identical to Blackwell `__float2half_rn` and x86 `F16C`).
#[inline]
pub fn f32_to_f16_0ulp(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let abs_bits = bits & 0x7FFF_FFFF;
    if abs_bits >= 0x4780_0000 {
        if abs_bits > 0x7F80_0000 {
            let payload = ((abs_bits >> 13) & 0x03FF) as u16;
            return sign | 0x7E00 | payload;
        }
        return sign | 0x7C00;
    }
    if abs_bits < 0x3880_0000 {
        if abs_bits < 0x3300_0000 {
            return sign;
        }
        let exp = (abs_bits >> 23) as i32;
        let shift = (113 - exp) as u32;
        let mant = (abs_bits & 0x007F_FFFF) | 0x0080_0000;
        let round_bit = 1u32 << (shift + 12);
        let sticky = (mant & (round_bit - 1)) != 0;
        let mut h = mant >> (shift + 13);
        if (mant & round_bit) != 0 && (sticky || (h & 1) != 0) {
            h += 1;
        }
        return sign | (h as u16);
    }
    let exp = ((abs_bits >> 23) - 112) << 10;
    let mant = (abs_bits & 0x007F_FFFF) >> 13;
    let rem = abs_bits & 0x1FFF;
    let mut h = (exp | mant) as u16;
    if rem > 0x1000 || (rem == 0x1000 && (h & 1) != 0) {
        h += 1;
    }
    sign | h
}

/// Pure IEEE-754 bitwise-seed + 3-step `fmaf` Newton-Raphson reciprocal (`1.0 / d` for `d > 0`).
/// Achieves full FP32 precision with ZERO `div.rn` / `MUFU.RCP` hardware divergence —
/// `0-ULP` bit-for-bit identical across `AVX-512`, `AVX2`, `Scalar`, and `Blackwell sm_120a`.
#[inline]
pub fn rcp_0ulp(d: f32) -> f32 {
    let mut y = f32::from_bits(0x7EF3_11C3_u32.wrapping_sub(d.to_bits()));
    y = y.mul_add((-d).mul_add(y, 1.0_f32), y);
    y = y.mul_add((-d).mul_add(y, 1.0_f32), y);
    y = y.mul_add((-d).mul_add(y, 1.0_f32), y);
    y
}

/// Pure IEEE-754 `mul_add` (`fmaf`) SiLU (`0-ULP` identical across x86-64, Scalar, and Blackwell).
#[inline]
pub fn silu_0ulp(x: f32) -> f32 {
    let neg_x = (-x).clamp(-88.0, 88.0);
    let t = neg_x * core::f32::consts::LOG2_E;
    let n = t.floor();
    let f = t - n;
    let p = 0.001_877_576_7_f32
        .mul_add(f, 0.008_989_34_f32)
        .mul_add(f, 0.055_826_318_f32)
        .mul_add(f, 0.240_153_62_f32)
        .mul_add(f, 0.693_153_1_f32)
        .mul_add(f, 1.0_f32);
    let ni = n as i32;
    let exp_neg = if ni >= -126 {
        f32::from_bits(((ni + 127) as u32) << 23) * p
    } else {
        0.0_f32
    };
    x * rcp_0ulp(1.0_f32 + exp_neg)
}

/// Exact Z24 Group-32 `(scale, bias)` decode matching Blackwell `store_z24_group128_both_fx16_smem`.
#[inline]
pub fn z24_decode_sc_bi(lo16: u16, hi8: u8, sc_b: u32, bi_b: u32) -> (f32, f32) {
    let lo = lo16 as u32;
    let hi = hi8 as u32;
    let sc_sm = lo & 0xFF;
    let sc_c = hi & 0x0F;
    let sc_exp = if sc_c == 0 { 0 } else { sc_b + sc_c };
    let sc = f32::from_bits(((sc_sm & 0x80) << 24) | (sc_exp << 23) | ((sc_sm & 0x7F) << 16));

    let bi_sm = lo >> 8;
    let bi_c = hi >> 4;
    let bi_exp = if bi_c == 0 { 0 } else { bi_b + bi_c };
    let bi = f32::from_bits(((bi_sm & 0x80) << 24) | (bi_exp << 23) | ((bi_sm & 0x7F) << 16));
    (sc, bi)
}

/// Exact Group-32 symmetric `INT8` quantization matching Blackwell `q38_quantize_x_g32_i8`.
pub fn quantize_row_g32_i8_f32(
    src_f32: &[f32],
    out_i8: &mut [i8],
    out_sc: &mut [f32],
    out_sum: &mut [i32],
) {
    let groups = src_f32.len() / 32;
    for g in 0..groups {
        let base = g * 32;
        let mut amax = 0.0_f32;
        for j in 0..32 {
            let a = src_f32[base + j].abs();
            if a > amax {
                amax = a;
            }
        }
        let sa = amax * (1.0_f32 / 127.0_f32);
        let inv = if amax > 0.0_f32 {
            127.0_f32 * rcp_0ulp(amax)
        } else {
            0.0_f32
        };
        let mut sum_a = 0i32;
        for j in 0..32 {
            let q = (src_f32[base + j] * inv)
                .round_ties_even()
                .clamp(-127.0_f32, 127.0_f32) as i32;
            out_i8[base + j] = q as i8;
            sum_a += q;
        }
        out_sc[g] = sa;
        out_sum[g] = sum_a;
    }
}

/// Scalar `0-ULP` reference Group-32 `u4 × i8 → i32` dot product.
#[inline]
pub fn dot_g32_scalar(w16: &[u8], a32: &[i8]) -> i32 {
    let mut acc = 0i32;
    for k in 0..16 {
        let b = w16[k];
        let lo = (b & 0x0F) as i32;
        let hi = (b >> 4) as i32;
        acc += lo * (a32[k * 2] as i32);
        acc += hi * (a32[k * 2 + 1] as i32);
    }
    acc
}

/// AVX2+FMA `0-ULP` Group-32 `u4 × i8 → i32` dot product
/// (zero `i16` overflow proved in `CpuAvxMoe.lean::avx2_maddubs_no_i16_overflow`).
///
/// # Safety
/// Caller must ensure `avx2` is supported on the current CPU, `w16` is valid for reading 16 bytes,
/// and `a32` is valid for reading 32 `i8` elements.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub unsafe fn dot_g32_avx2(w16: *const u8, a32: *const i8) -> i32 {
    use std::arch::x86_64::*;
    let v = _mm_loadu_si128(w16 as *const __m128i);
    let mask = _mm_set1_epi8(0x0F);
    let lo = _mm_and_si128(v, mask);
    let hi = _mm_and_si128(_mm_srli_epi16(v, 4), mask);
    let u8_lo = _mm_unpacklo_epi8(lo, hi);
    let u8_hi = _mm_unpackhi_epi8(lo, hi);
    let w_u8 = _mm256_inserti128_si256(_mm256_castsi128_si256(u8_lo), u8_hi, 1);
    let a_i8 = _mm256_loadu_si256(a32 as *const __m256i);
    let prod16 = _mm256_maddubs_epi16(w_u8, a_i8);
    let ones = _mm256_set1_epi16(1);
    let prod32 = _mm256_madd_epi16(prod16, ones);
    let hi128 = _mm256_extracti128_si256(prod32, 1);
    let sum128 = _mm_add_epi32(_mm256_castsi256_si128(prod32), hi128);
    let shuf = _mm_shuffle_epi32(sum128, 0x4E);
    let sum2 = _mm_add_epi32(sum128, shuf);
    let shuf2 = _mm_shuffle_epi32(sum2, 0xB1);
    _mm_cvtsi128_si32(_mm_add_epi32(sum2, shuf2))
}

/// AVX-512 VNNI `0-ULP` dual Group-32 (`64`-element) `u4 × i8 → (i32, i32)` dot product
/// via single `_mm512_dpbusd_epi32` (exact equivalence proved in `CpuAvxMoe.lean::four_way_dot_0ulp_eq`).
///
/// # Safety
/// Caller must ensure `avx512f`, `avx512bw`, `avx512vl`, and `avx512vnni` are supported on the
/// current CPU, `w32` is valid for reading 32 bytes, and `a64` is valid for reading 64 `i8` elements.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
pub unsafe fn dot_g64_pair_avx512_vnni(w32: *const u8, a64: *const i8) -> (i32, i32) {
    use std::arch::x86_64::*;
    let v = _mm256_loadu_si256(w32 as *const __m256i);
    let mask = _mm256_set1_epi8(0x0F);
    let lo = _mm256_and_si256(v, mask);
    let hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask);
    let unp_lo = _mm256_unpacklo_epi8(lo, hi);
    let unp_hi = _mm256_unpackhi_epi8(lo, hi);
    let g0 = _mm256_permute2x128_si256(unp_lo, unp_hi, 0x20);
    let g1 = _mm256_permute2x128_si256(unp_lo, unp_hi, 0x31);
    let w_u8 = _mm512_inserti64x4(_mm512_castsi256_si512(g0), g1, 1);
    let a_i8 = _mm512_loadu_si512(a64 as *const __m512i);
    let acc512 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w_u8, a_i8);
    let low256 = _mm512_castsi512_si256(acc512);
    let high256 = _mm512_extracti64x4_epi64(acc512, 1);
    let hsum256 = |x: __m256i| -> i32 {
        let h = _mm256_extracti128_si256(x, 1);
        let s = _mm_add_epi32(_mm256_castsi256_si128(x), h);
        let s2 = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
        _mm_cvtsi128_si32(_mm_add_epi32(s2, _mm_shuffle_epi32(s2, 0xB1)))
    };
    (hsum256(low256), hsum256(high256))
}

/// Evaluate a contiguous row slice `[row_start .. row_start + rows)` of a Z24 projection
/// (`out[r][0..rows]`) using exact Group-32 `fmaf` order (`5-Way 0-ULP`).
#[allow(clippy::too_many_arguments)]
pub fn z24_proj_row_range_0ulp(
    tier: CpuIsaTier,
    rec: &[u8],
    sc_b: u32,
    bi_b: u32,
    row_start: usize,
    rows: usize,
    groups32: usize,
    x_i8_rows: &[&[i8]],
    x_sc_rows: &[&[f32]],
    x_sum_rows: &[&[i32]],
    out_rows: &mut [&mut [f32]],
) {
    debug_assert!(rec.len() >= Z24_RECORD_BYTES);
    let r_cnt = x_i8_rows.len();
    let g_start = row_start * groups32;
    debug_assert!(crate::generated_low_ir::q38_z24_block_offsets_ir(
        g_start as u64,
        (rows * groups32) as u64,
    ));
    let nib_base = unsafe { rec.as_ptr().add(g_start * 16) };
    let lo16_base = unsafe { (rec.as_ptr().add(Z24_NIBBLE_BYTES) as *const u16).add(g_start) };
    let hi8_base = unsafe {
        rec.as_ptr()
            .add(Z24_NIBBLE_BYTES + Z24_LO16_BYTES + g_start)
    };

    match tier {
        #[cfg(target_arch = "x86_64")]
        CpuIsaTier::Avx512Vnni => unsafe {
            z24_proj_rows_avx512(
                nib_base, lo16_base, hi8_base, sc_b, bi_b, rows, groups32, x_i8_rows, x_sc_rows,
                x_sum_rows, out_rows,
            );
        },
        #[cfg(target_arch = "x86_64")]
        CpuIsaTier::Avx2Vnni => unsafe {
            z24_proj_rows_avx2_vnni(
                nib_base, lo16_base, hi8_base, sc_b, bi_b, rows, groups32, x_i8_rows, x_sc_rows,
                x_sum_rows, out_rows,
            );
        },
        #[cfg(target_arch = "x86_64")]
        CpuIsaTier::Avx2Fma => unsafe {
            z24_proj_rows_avx2(
                nib_base, lo16_base, hi8_base, sc_b, bi_b, rows, groups32, x_i8_rows, x_sc_rows,
                x_sum_rows, out_rows,
            );
        },
        _ =>
        {
            #[allow(clippy::needless_range_loop)]
            for row in 0..rows {
                let g_off = row * groups32;
                let mut acc = [0.0_f32; 8];
                let mut r0 = 0;
                while r0 < r_cnt {
                    let blk = (r_cnt - r0).min(8);
                    for v in acc.iter_mut().take(blk) {
                        *v = 0.0_f32;
                    }
                    for g in 0..groups32 {
                        let gi = g_off + g;
                        let w16 = unsafe { std::slice::from_raw_parts(nib_base.add(gi * 16), 16) };
                        let lo16 = unsafe { *lo16_base.add(gi) };
                        let hi8 = unsafe { *hi8_base.add(gi) };
                        let (sw, bw) = z24_decode_sc_bi(lo16, hi8, sc_b, bi_b);
                        for (b, acc_b) in acc.iter_mut().enumerate().take(blk) {
                            let ri = r0 + b;
                            let d = dot_g32_scalar(w16, &x_i8_rows[ri][g * 32..g * 32 + 32]);
                            let sa = x_sc_rows[ri][g];
                            let sum_a = x_sum_rows[ri][g];
                            let a0 = (d as f32).mul_add(sw * sa, *acc_b);
                            *acc_b = (sum_a as f32).mul_add(bw * sa, a0);
                        }
                    }
                    for (b, &acc_b) in acc.iter().enumerate().take(blk) {
                        out_rows[r0 + b][row] = acc_b;
                    }
                    r0 += blk;
                }
            }
        }
    }
}

/// Evaluate one full Z24 matrix-vector projection (`rows × (groups32 * 32)`) across `r_cnt` rows
/// (`out[r * rows + row]`) using exact Group-32 `fmaf` order (`AVX-512 == AVX2 == Scalar == Blackwell`).
#[allow(clippy::too_many_arguments)]
pub fn z24_proj_rows_0ulp(
    tier: CpuIsaTier,
    rec: &[u8],
    sc_b: u32,
    bi_b: u32,
    rows: usize,
    groups32: usize,
    x_i8_rows: &[&[i8]],
    x_sc_rows: &[&[f32]],
    x_sum_rows: &[&[i32]],
    out_rows: &mut [&mut [f32]],
) {
    z24_proj_row_range_0ulp(
        tier, rec, sc_b, bi_b, 0, rows, groups32, x_i8_rows, x_sc_rows, x_sum_rows, out_rows,
    );
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
unsafe fn z24_proj_rows_avx2(
    nib_base: *const u8,
    lo16_base: *const u16,
    hi8_base: *const u8,
    sc_b: u32,
    bi_b: u32,
    rows: usize,
    groups32: usize,
    x_i8_rows: &[&[i8]],
    x_sc_rows: &[&[f32]],
    x_sum_rows: &[&[i32]],
    out_rows: &mut [&mut [f32]],
) {
    use std::arch::x86_64::*;
    let r_cnt = x_i8_rows.len();
    let mask = _mm_set1_epi8(0x0F);
    let ones = _mm256_set1_epi16(1);
    let unpack_g32 = |gi: usize| -> __m256i {
        let v = _mm_loadu_si128(nib_base.add(gi * 16) as *const __m128i);
        let lo = _mm_and_si128(v, mask);
        let hi = _mm_and_si128(_mm_srli_epi16(v, 4), mask);
        _mm256_inserti128_si256(
            _mm256_castsi128_si256(_mm_unpacklo_epi8(lo, hi)),
            _mm_unpackhi_epi8(lo, hi),
            1,
        )
    };
    let hsum256 = |prod32: __m256i| -> i32 {
        let sum128 = _mm_add_epi32(
            _mm256_castsi256_si128(prod32),
            _mm256_extracti128_si256(prod32, 1),
        );
        let sum2 = _mm_add_epi32(sum128, _mm_shuffle_epi32(sum128, 0x4E));
        _mm_cvtsi128_si32(_mm_add_epi32(sum2, _mm_shuffle_epi32(sum2, 0xB1)))
    };

    // 4-Row register-blocked main loop (Issue #345: 4x activation reuse, 0-ULP exact!)
    let mut row = 0;
    while row + 4 <= rows {
        let g_off0 = row * groups32;
        let g_off1 = g_off0 + groups32;
        let g_off2 = g_off1 + groups32;
        let g_off3 = g_off2 + groups32;
        let mut r0 = 0;
        while r0 < r_cnt {
            let blk = (r_cnt - r0).min(8);
            let mut acc0 = [0.0_f32; 8];
            let mut acc1 = [0.0_f32; 8];
            let mut acc2 = [0.0_f32; 8];
            let mut acc3 = [0.0_f32; 8];
            for g in 0..groups32 {
                let gi0 = g_off0 + g;
                let gi1 = g_off1 + g;
                let gi2 = g_off2 + g;
                let gi3 = g_off3 + g;
                let w0 = unpack_g32(gi0);
                let w1 = unpack_g32(gi1);
                let w2 = unpack_g32(gi2);
                let w3 = unpack_g32(gi3);
                let (sw0, bw0) =
                    z24_decode_sc_bi(*lo16_base.add(gi0), *hi8_base.add(gi0), sc_b, bi_b);
                let (sw1, bw1) =
                    z24_decode_sc_bi(*lo16_base.add(gi1), *hi8_base.add(gi1), sc_b, bi_b);
                let (sw2, bw2) =
                    z24_decode_sc_bi(*lo16_base.add(gi2), *hi8_base.add(gi2), sc_b, bi_b);
                let (sw3, bw3) =
                    z24_decode_sc_bi(*lo16_base.add(gi3), *hi8_base.add(gi3), sc_b, bi_b);
                for b in 0..blk {
                    let ri = r0 + b;
                    let a_i8 =
                        _mm256_loadu_si256(x_i8_rows[ri].as_ptr().add(g * 32) as *const __m256i);
                    let sa = *x_sc_rows[ri].get_unchecked(g);
                    let sum_a = *x_sum_rows[ri].get_unchecked(g) as f32;
                    let d0 = hsum256(_mm256_madd_epi16(_mm256_maddubs_epi16(w0, a_i8), ones));
                    let d1 = hsum256(_mm256_madd_epi16(_mm256_maddubs_epi16(w1, a_i8), ones));
                    let d2 = hsum256(_mm256_madd_epi16(_mm256_maddubs_epi16(w2, a_i8), ones));
                    let d3 = hsum256(_mm256_madd_epi16(_mm256_maddubs_epi16(w3, a_i8), ones));
                    acc0[b] = sum_a.mul_add(bw0 * sa, (d0 as f32).mul_add(sw0 * sa, acc0[b]));
                    acc1[b] = sum_a.mul_add(bw1 * sa, (d1 as f32).mul_add(sw1 * sa, acc1[b]));
                    acc2[b] = sum_a.mul_add(bw2 * sa, (d2 as f32).mul_add(sw2 * sa, acc2[b]));
                    acc3[b] = sum_a.mul_add(bw3 * sa, (d3 as f32).mul_add(sw3 * sa, acc3[b]));
                }
            }
            for b in 0..blk {
                let dst = out_rows[r0 + b].as_mut_ptr();
                *dst.add(row) = acc0[b];
                *dst.add(row + 1) = acc1[b];
                *dst.add(row + 2) = acc2[b];
                *dst.add(row + 3) = acc3[b];
            }
            r0 += blk;
        }
        row += 4;
    }
    while row < rows {
        let g_off = row * groups32;
        let mut r0 = 0;
        while r0 < r_cnt {
            let blk = (r_cnt - r0).min(8);
            let mut acc = [0.0_f32; 8];
            for g in 0..groups32 {
                let gi = g_off + g;
                let w_u8 = unpack_g32(gi);
                let (sw, bw) = z24_decode_sc_bi(*lo16_base.add(gi), *hi8_base.add(gi), sc_b, bi_b);
                for b in 0..blk {
                    let ri = r0 + b;
                    let a_i8 =
                        _mm256_loadu_si256(x_i8_rows[ri].as_ptr().add(g * 32) as *const __m256i);
                    let d = hsum256(_mm256_madd_epi16(_mm256_maddubs_epi16(w_u8, a_i8), ones));
                    let sa = *x_sc_rows[ri].get_unchecked(g);
                    let sum_a = *x_sum_rows[ri].get_unchecked(g) as f32;
                    acc[b] = sum_a.mul_add(bw * sa, (d as f32).mul_add(sw * sa, acc[b]));
                }
            }
            for b in 0..blk {
                *out_rows[r0 + b].get_unchecked_mut(row) = acc[b];
            }
            r0 += blk;
        }
        row += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni,fma")]
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
unsafe fn z24_proj_rows_avx2_vnni(
    nib_base: *const u8,
    lo16_base: *const u16,
    hi8_base: *const u8,
    sc_b: u32,
    bi_b: u32,
    rows: usize,
    groups32: usize,
    x_i8_rows: &[&[i8]],
    x_sc_rows: &[&[f32]],
    x_sum_rows: &[&[i32]],
    out_rows: &mut [&mut [f32]],
) {
    use std::arch::x86_64::*;
    let r_cnt = x_i8_rows.len();
    let mask = _mm_set1_epi8(0x0F);
    let zero256 = _mm256_setzero_si256();
    let unpack_g32 = |gi: usize| -> __m256i {
        let v = _mm_loadu_si128(nib_base.add(gi * 16) as *const __m128i);
        let lo = _mm_and_si128(v, mask);
        let hi = _mm_and_si128(_mm_srli_epi16(v, 4), mask);
        _mm256_inserti128_si256(
            _mm256_castsi128_si256(_mm_unpacklo_epi8(lo, hi)),
            _mm_unpackhi_epi8(lo, hi),
            1,
        )
    };
    let hsum256 = |prod32: __m256i| -> i32 {
        let sum128 = _mm_add_epi32(
            _mm256_castsi256_si128(prod32),
            _mm256_extracti128_si256(prod32, 1),
        );
        let sum2 = _mm_add_epi32(sum128, _mm_shuffle_epi32(sum128, 0x4E));
        _mm_cvtsi128_si32(_mm_add_epi32(sum2, _mm_shuffle_epi32(sum2, 0xB1)))
    };

    // 4-Row register-blocked 256-bit `vpdpbusd` loop (Issue #345: Intel AVX-VNNI 0-ULP exact!)
    let mut row = 0;
    while row + 4 <= rows {
        let g_off0 = row * groups32;
        let g_off1 = g_off0 + groups32;
        let g_off2 = g_off1 + groups32;
        let g_off3 = g_off2 + groups32;
        let mut r0 = 0;
        while r0 < r_cnt {
            let blk = (r_cnt - r0).min(8);
            let mut acc0 = [0.0_f32; 8];
            let mut acc1 = [0.0_f32; 8];
            let mut acc2 = [0.0_f32; 8];
            let mut acc3 = [0.0_f32; 8];
            for g in 0..groups32 {
                let gi0 = g_off0 + g;
                let gi1 = g_off1 + g;
                let gi2 = g_off2 + g;
                let gi3 = g_off3 + g;
                let w0 = unpack_g32(gi0);
                let w1 = unpack_g32(gi1);
                let w2 = unpack_g32(gi2);
                let w3 = unpack_g32(gi3);
                let (sw0, bw0) =
                    z24_decode_sc_bi(*lo16_base.add(gi0), *hi8_base.add(gi0), sc_b, bi_b);
                let (sw1, bw1) =
                    z24_decode_sc_bi(*lo16_base.add(gi1), *hi8_base.add(gi1), sc_b, bi_b);
                let (sw2, bw2) =
                    z24_decode_sc_bi(*lo16_base.add(gi2), *hi8_base.add(gi2), sc_b, bi_b);
                let (sw3, bw3) =
                    z24_decode_sc_bi(*lo16_base.add(gi3), *hi8_base.add(gi3), sc_b, bi_b);
                for b in 0..blk {
                    let ri = r0 + b;
                    let a_i8 =
                        _mm256_loadu_si256(x_i8_rows[ri].as_ptr().add(g * 32) as *const __m256i);
                    let sa = *x_sc_rows[ri].get_unchecked(g);
                    let sum_a = *x_sum_rows[ri].get_unchecked(g) as f32;
                    let d0 = hsum256(_mm256_dpbusd_avx_epi32(zero256, w0, a_i8));
                    let d1 = hsum256(_mm256_dpbusd_avx_epi32(zero256, w1, a_i8));
                    let d2 = hsum256(_mm256_dpbusd_avx_epi32(zero256, w2, a_i8));
                    let d3 = hsum256(_mm256_dpbusd_avx_epi32(zero256, w3, a_i8));
                    acc0[b] = sum_a.mul_add(bw0 * sa, (d0 as f32).mul_add(sw0 * sa, acc0[b]));
                    acc1[b] = sum_a.mul_add(bw1 * sa, (d1 as f32).mul_add(sw1 * sa, acc1[b]));
                    acc2[b] = sum_a.mul_add(bw2 * sa, (d2 as f32).mul_add(sw2 * sa, acc2[b]));
                    acc3[b] = sum_a.mul_add(bw3 * sa, (d3 as f32).mul_add(sw3 * sa, acc3[b]));
                }
            }
            for b in 0..blk {
                let dst = out_rows[r0 + b].as_mut_ptr();
                *dst.add(row) = acc0[b];
                *dst.add(row + 1) = acc1[b];
                *dst.add(row + 2) = acc2[b];
                *dst.add(row + 3) = acc3[b];
            }
            r0 += blk;
        }
        row += 4;
    }
    while row < rows {
        let g_off = row * groups32;
        let mut r0 = 0;
        while r0 < r_cnt {
            let blk = (r_cnt - r0).min(8);
            let mut acc = [0.0_f32; 8];
            for g in 0..groups32 {
                let gi = g_off + g;
                let w_u8 = unpack_g32(gi);
                let (sw, bw) = z24_decode_sc_bi(*lo16_base.add(gi), *hi8_base.add(gi), sc_b, bi_b);
                for b in 0..blk {
                    let ri = r0 + b;
                    let a_i8 =
                        _mm256_loadu_si256(x_i8_rows[ri].as_ptr().add(g * 32) as *const __m256i);
                    let d = hsum256(_mm256_dpbusd_avx_epi32(zero256, w_u8, a_i8));
                    let sa = *x_sc_rows[ri].get_unchecked(g);
                    let sum_a = *x_sum_rows[ri].get_unchecked(g) as f32;
                    acc[b] = sum_a.mul_add(bw * sa, (d as f32).mul_add(sw * sa, acc[b]));
                }
            }
            for b in 0..blk {
                *out_rows[r0 + b].get_unchecked_mut(row) = acc[b];
            }
            r0 += blk;
        }
        row += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma")]
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
unsafe fn z24_proj_rows_avx512(
    nib_base: *const u8,
    lo16_base: *const u16,
    hi8_base: *const u8,
    sc_b: u32,
    bi_b: u32,
    rows: usize,
    groups32: usize,
    x_i8_rows: &[&[i8]],
    x_sc_rows: &[&[f32]],
    x_sum_rows: &[&[i32]],
    out_rows: &mut [&mut [f32]],
) {
    use std::arch::x86_64::*;
    let r_cnt = x_i8_rows.len();
    let mask = _mm256_set1_epi8(0x0F);
    let zero512 = _mm512_setzero_si512();
    let unpack_g64 = |gi0: usize| -> __m512i {
        let v = _mm256_loadu_si256(nib_base.add(gi0 * 16) as *const __m256i);
        let lo = _mm256_and_si256(v, mask);
        let hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask);
        let unp_lo = _mm256_unpacklo_epi8(lo, hi);
        let unp_hi = _mm256_unpackhi_epi8(lo, hi);
        let g0 = _mm256_permute2x128_si256(unp_lo, unp_hi, 0x20);
        let g1 = _mm256_permute2x128_si256(unp_lo, unp_hi, 0x31);
        _mm512_inserti64x4(_mm512_castsi256_si512(g0), g1, 1)
    };
    let hsum256 = |x: __m256i| -> i32 {
        let s = _mm_add_epi32(_mm256_castsi256_si128(x), _mm256_extracti128_si256(x, 1));
        let s2 = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
        _mm_cvtsi128_si32(_mm_add_epi32(s2, _mm_shuffle_epi32(s2, 0xB1)))
    };

    // 4-Row register-blocked AVX-512 VNNI loop (Issue #345: 4x activation reuse, 0-ULP exact!)
    let mut row = 0;
    while row + 4 <= rows {
        let g_off0 = row * groups32;
        let g_off1 = g_off0 + groups32;
        let g_off2 = g_off1 + groups32;
        let g_off3 = g_off2 + groups32;
        let mut r0 = 0;
        while r0 < r_cnt {
            let blk = (r_cnt - r0).min(8);
            let mut acc0 = [0.0_f32; 8];
            let mut acc1 = [0.0_f32; 8];
            let mut acc2 = [0.0_f32; 8];
            let mut acc3 = [0.0_f32; 8];
            let mut g = 0;
            while g + 1 < groups32 {
                let gi0 = g_off0 + g;
                let gi1 = g_off1 + g;
                let gi2 = g_off2 + g;
                let gi3 = g_off3 + g;
                let w0 = unpack_g64(gi0);
                let w1 = unpack_g64(gi1);
                let w2 = unpack_g64(gi2);
                let w3 = unpack_g64(gi3);
                let (sw00, bw00) =
                    z24_decode_sc_bi(*lo16_base.add(gi0), *hi8_base.add(gi0), sc_b, bi_b);
                let (sw01, bw01) =
                    z24_decode_sc_bi(*lo16_base.add(gi0 + 1), *hi8_base.add(gi0 + 1), sc_b, bi_b);
                let (sw10, bw10) =
                    z24_decode_sc_bi(*lo16_base.add(gi1), *hi8_base.add(gi1), sc_b, bi_b);
                let (sw11, bw11) =
                    z24_decode_sc_bi(*lo16_base.add(gi1 + 1), *hi8_base.add(gi1 + 1), sc_b, bi_b);
                let (sw20, bw20) =
                    z24_decode_sc_bi(*lo16_base.add(gi2), *hi8_base.add(gi2), sc_b, bi_b);
                let (sw21, bw21) =
                    z24_decode_sc_bi(*lo16_base.add(gi2 + 1), *hi8_base.add(gi2 + 1), sc_b, bi_b);
                let (sw30, bw30) =
                    z24_decode_sc_bi(*lo16_base.add(gi3), *hi8_base.add(gi3), sc_b, bi_b);
                let (sw31, bw31) =
                    z24_decode_sc_bi(*lo16_base.add(gi3 + 1), *hi8_base.add(gi3 + 1), sc_b, bi_b);
                for b in 0..blk {
                    let ri = r0 + b;
                    let a_i8 =
                        _mm512_loadu_si512(x_i8_rows[ri].as_ptr().add(g * 32) as *const __m512i);
                    let sa0 = *x_sc_rows[ri].get_unchecked(g);
                    let sum0 = *x_sum_rows[ri].get_unchecked(g) as f32;
                    let sa1 = *x_sc_rows[ri].get_unchecked(g + 1);
                    let sum1 = *x_sum_rows[ri].get_unchecked(g + 1) as f32;

                    let p0 = _mm512_dpbusd_epi32(zero512, w0, a_i8);
                    let p1 = _mm512_dpbusd_epi32(zero512, w1, a_i8);
                    let p2 = _mm512_dpbusd_epi32(zero512, w2, a_i8);
                    let p3 = _mm512_dpbusd_epi32(zero512, w3, a_i8);

                    let d00 = hsum256(_mm512_castsi512_si256(p0)) as f32;
                    let d01 = hsum256(_mm512_extracti64x4_epi64(p0, 1)) as f32;
                    let t0 = sum0.mul_add(bw00 * sa0, d00.mul_add(sw00 * sa0, acc0[b]));
                    acc0[b] = sum1.mul_add(bw01 * sa1, d01.mul_add(sw01 * sa1, t0));

                    let d10 = hsum256(_mm512_castsi512_si256(p1)) as f32;
                    let d11 = hsum256(_mm512_extracti64x4_epi64(p1, 1)) as f32;
                    let t1 = sum0.mul_add(bw10 * sa0, d10.mul_add(sw10 * sa0, acc1[b]));
                    acc1[b] = sum1.mul_add(bw11 * sa1, d11.mul_add(sw11 * sa1, t1));

                    let d20 = hsum256(_mm512_castsi512_si256(p2)) as f32;
                    let d21 = hsum256(_mm512_extracti64x4_epi64(p2, 1)) as f32;
                    let t2 = sum0.mul_add(bw20 * sa0, d20.mul_add(sw20 * sa0, acc2[b]));
                    acc2[b] = sum1.mul_add(bw21 * sa1, d21.mul_add(sw21 * sa1, t2));

                    let d30 = hsum256(_mm512_castsi512_si256(p3)) as f32;
                    let d31 = hsum256(_mm512_extracti64x4_epi64(p3, 1)) as f32;
                    let t3 = sum0.mul_add(bw30 * sa0, d30.mul_add(sw30 * sa0, acc3[b]));
                    acc3[b] = sum1.mul_add(bw31 * sa1, d31.mul_add(sw31 * sa1, t3));
                }
                g += 2;
            }
            for b in 0..blk {
                let dst = out_rows[r0 + b].as_mut_ptr();
                *dst.add(row) = acc0[b];
                *dst.add(row + 1) = acc1[b];
                *dst.add(row + 2) = acc2[b];
                *dst.add(row + 3) = acc3[b];
            }
            r0 += blk;
        }
        row += 4;
    }
    while row < rows {
        let g_off = row * groups32;
        let mut r0 = 0;
        while r0 < r_cnt {
            let blk = (r_cnt - r0).min(8);
            let mut acc = [0.0_f32; 8];
            let mut g = 0;
            while g + 1 < groups32 {
                let gi0 = g_off + g;
                let w_u8 = unpack_g64(gi0);
                let (sw0, bw0) =
                    z24_decode_sc_bi(*lo16_base.add(gi0), *hi8_base.add(gi0), sc_b, bi_b);
                let (sw1, bw1) =
                    z24_decode_sc_bi(*lo16_base.add(gi0 + 1), *hi8_base.add(gi0 + 1), sc_b, bi_b);
                for b in 0..blk {
                    let ri = r0 + b;
                    let a_i8 =
                        _mm512_loadu_si512(x_i8_rows[ri].as_ptr().add(g * 32) as *const __m512i);
                    let acc512 = _mm512_dpbusd_epi32(zero512, w_u8, a_i8);
                    let d0 = hsum256(_mm512_castsi512_si256(acc512)) as f32;
                    let d1 = hsum256(_mm512_extracti64x4_epi64(acc512, 1)) as f32;
                    let sa0 = *x_sc_rows[ri].get_unchecked(g);
                    let sum0 = *x_sum_rows[ri].get_unchecked(g) as f32;
                    let sa1 = *x_sc_rows[ri].get_unchecked(g + 1);
                    let sum1 = *x_sum_rows[ri].get_unchecked(g + 1) as f32;
                    let t = sum0.mul_add(bw0 * sa0, d0.mul_add(sw0 * sa0, acc[b]));
                    acc[b] = sum1.mul_add(bw1 * sa1, d1.mul_add(sw1 * sa1, t));
                }
                g += 2;
            }
            for b in 0..blk {
                *out_rows[r0 + b].get_unchecked_mut(row) = acc[b];
            }
            r0 += blk;
        }
        row += 1;
    }
}

/// One cold expert's host-memory pointers (`gate`, `up`, `down`, each `972,800 B` Z24 record),
/// its routed token-slot slice `[start..end]` inside `exp_pairs`, and compact output offset `compact_off`.
#[derive(Clone, Copy)]
pub struct CpuExpertJob {
    pub gate_ptr: *const u8,
    pub up_ptr: *const u8,
    pub down_ptr: *const u8,
    pub start: usize,
    pub end: usize,
    pub compact_off: usize,
}

unsafe impl Send for CpuExpertJob {}
unsafe impl Sync for CpuExpertJob {}

/// Execute a batch of cold experts in parallel across host CPU threads using `std::thread::scope`.
/// If `compact_slot10_ptr == 0`, writes directly to `out_f16_ptr[slot10 * 2560]`;
/// otherwise writes compactly to `out_f16_ptr[(compact_off + local_row) * 2560]` and records
/// `slot10` in `compact_slot10_ptr[compact_off + local_row]` for minimal PCIe scatter upload!
#[allow(clippy::too_many_arguments)]
pub fn run_cpu_experts_parallel_0ulp(
    tier: CpuIsaTier,
    jobs: &[CpuExpertJob],
    up_bases: u32,
    dn_bases: u32,
    exp_pairs: &[i32],
    x_i8_all: &[i8],           // [b_count, 2560]
    x_sc_all: &[f32],          // [b_count, 80]
    x_sum_all: &[i32],         // [b_count, 80]
    sel_wts11: &[f32],         // [b_count, 11]
    out_f16_ptr: usize,        // *mut u16
    compact_slot10_ptr: usize, // 0 = direct slot10 index, non-zero = *mut i32 compact scatter
    num_threads: usize,
) {
    if jobs.is_empty() {
        return;
    }
    let g_sc_b = up_bases & 0xFF;
    let g_bi_b = (up_bases >> 8) & 0xFF;
    let u_sc_b = (up_bases >> 16) & 0xFF;
    let u_bi_b = (up_bases >> 24) & 0xFF;
    let d_sc_b = dn_bases & 0xFF;
    let d_bi_b = (dn_bases >> 8) & 0xFF;

    let n_workers = num_threads.max(1).min(jobs.len());
    let next_idx = AtomicUsize::new(0);

    std::thread::scope(|scope| {
        for _ in 0..n_workers {
            scope.spawn(|| {
                let mut gate_buf = vec![0.0_f32; 8 * Q38_MOE_FF];
                let mut up_buf = vec![0.0_f32; 8 * Q38_MOE_FF];
                let mut act_f32 = vec![0.0_f32; Q38_MOE_FF];
                let mut act_i8 = vec![0i8; 8 * Q38_MOE_FF];
                let mut act_sc = vec![0.0_f32; 8 * Q38_GROUPS32_DN];
                let mut act_sum = vec![0i32; 8 * Q38_GROUPS32_DN];
                let mut dn_buf = vec![0.0_f32; 8 * Q38_D];

                loop {
                    let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                    if idx >= jobs.len() {
                        break;
                    }
                    let job = jobs[idx];
                    let gate_rec =
                        unsafe { std::slice::from_raw_parts(job.gate_ptr, Z24_RECORD_BYTES) };
                    let up_rec =
                        unsafe { std::slice::from_raw_parts(job.up_ptr, Z24_RECORD_BYTES) };
                    let down_rec =
                        unsafe { std::slice::from_raw_parts(job.down_ptr, Z24_RECORD_BYTES) };
                    let dpart_base = out_f16_ptr as *mut u16;
                    let slot_base = compact_slot10_ptr as *mut i32;

                    let mut pos = job.start;
                    while pos < job.end {
                        let blk = (job.end - pos).min(8);
                        let mut x_i8_ptrs: [&[i8]; 8] = [&[]; 8];
                        let mut x_sc_ptrs: [&[f32]; 8] = [&[]; 8];
                        let mut x_sum_ptrs: [&[i32]; 8] = [&[]; 8];
                        let mut toks = [0usize; 8];
                        let mut ks = [0usize; 8];

                        for b in 0..blk {
                            let pair = exp_pairs[pos + b];
                            let tok = (pair >> 8) as usize;
                            let k = (pair & 255) as usize;
                            toks[b] = tok;
                            ks[b] = k;
                            x_i8_ptrs[b] = &x_i8_all[tok * Q38_D..(tok + 1) * Q38_D];
                            x_sc_ptrs[b] =
                                &x_sc_all[tok * Q38_GROUPS32_UP..(tok + 1) * Q38_GROUPS32_UP];
                            x_sum_ptrs[b] =
                                &x_sum_all[tok * Q38_GROUPS32_UP..(tok + 1) * Q38_GROUPS32_UP];
                        }

                        {
                            let mut g_slices: Vec<&mut [f32]> = gate_buf[..blk * Q38_MOE_FF]
                                .as_chunks_mut::<Q38_MOE_FF>()
                                .0
                                .iter_mut()
                                .map(|c| c.as_mut_slice())
                                .collect();
                            z24_proj_rows_0ulp(
                                tier,
                                gate_rec,
                                g_sc_b,
                                g_bi_b,
                                Q38_MOE_FF,
                                Q38_GROUPS32_UP,
                                &x_i8_ptrs[..blk],
                                &x_sc_ptrs[..blk],
                                &x_sum_ptrs[..blk],
                                &mut g_slices,
                            );
                        }
                        {
                            let mut u_slices: Vec<&mut [f32]> = up_buf[..blk * Q38_MOE_FF]
                                .as_chunks_mut::<Q38_MOE_FF>()
                                .0
                                .iter_mut()
                                .map(|c| c.as_mut_slice())
                                .collect();
                            z24_proj_rows_0ulp(
                                tier,
                                up_rec,
                                u_sc_b,
                                u_bi_b,
                                Q38_MOE_FF,
                                Q38_GROUPS32_UP,
                                &x_i8_ptrs[..blk],
                                &x_sc_ptrs[..blk],
                                &x_sum_ptrs[..blk],
                                &mut u_slices,
                            );
                        }

                        for b in 0..blk {
                            let goff = b * Q38_MOE_FF;
                            for c in 0..Q38_MOE_FF {
                                act_f32[c] = silu_0ulp(gate_buf[goff + c]) * up_buf[goff + c];
                            }
                            quantize_row_g32_i8_f32(
                                &act_f32,
                                &mut act_i8[b * Q38_MOE_FF..(b + 1) * Q38_MOE_FF],
                                &mut act_sc[b * Q38_GROUPS32_DN..(b + 1) * Q38_GROUPS32_DN],
                                &mut act_sum[b * Q38_GROUPS32_DN..(b + 1) * Q38_GROUPS32_DN],
                            );
                        }

                        let mut a_i8_ptrs: [&[i8]; 8] = [&[]; 8];
                        let mut a_sc_ptrs: [&[f32]; 8] = [&[]; 8];
                        let mut a_sum_ptrs: [&[i32]; 8] = [&[]; 8];
                        for b in 0..blk {
                            a_i8_ptrs[b] = &act_i8[b * Q38_MOE_FF..(b + 1) * Q38_MOE_FF];
                            a_sc_ptrs[b] = &act_sc[b * Q38_GROUPS32_DN..(b + 1) * Q38_GROUPS32_DN];
                            a_sum_ptrs[b] =
                                &act_sum[b * Q38_GROUPS32_DN..(b + 1) * Q38_GROUPS32_DN];
                        }

                        {
                            let mut d_slices: Vec<&mut [f32]> = dn_buf[..blk * Q38_D]
                                .as_chunks_mut::<Q38_D>()
                                .0
                                .iter_mut()
                                .map(|c| c.as_mut_slice())
                                .collect();
                            z24_proj_rows_0ulp(
                                tier,
                                down_rec,
                                d_sc_b,
                                d_bi_b,
                                Q38_D,
                                Q38_GROUPS32_DN,
                                &a_i8_ptrs[..blk],
                                &a_sc_ptrs[..blk],
                                &a_sum_ptrs[..blk],
                                &mut d_slices,
                            );
                        }

                        for b in 0..blk {
                            let w_rt = sel_wts11[toks[b] * 11 + ks[b]];
                            let slot10 = toks[b] * Q38_TOP_K + ks[b];
                            let dst_row = if compact_slot10_ptr != 0 {
                                let ci = job.compact_off + (pos - job.start) + b;
                                unsafe {
                                    *slot_base.add(ci) = slot10 as i32;
                                }
                                ci
                            } else {
                                slot10
                            };
                            let dst = unsafe { dpart_base.add(dst_row * Q38_D) };
                            let src = &dn_buf[b * Q38_D..(b + 1) * Q38_D];
                            for (c, &val) in src.iter().enumerate().take(Q38_D) {
                                unsafe {
                                    *dst.add(c) = f32_to_f16_0ulp(val * w_rt);
                                }
                            }
                        }

                        pos += blk;
                    }
                }
            });
        }
    });
}

/// One cold expert job for `B = 1` Hybrid CPU+GPU Decode (`Issue #344`).
#[derive(Clone, Copy)]
pub struct CpuDecodeExpertJob {
    pub gate_ptr: *const u8,
    pub up_ptr: *const u8,
    pub down_ptr: *const u8,
    pub slot10: usize,
    pub w_rt: f32,
}

unsafe impl Send for CpuDecodeExpertJob {}
unsafe impl Sync for CpuDecodeExpertJob {}

struct DecodeB1Batch {
    tier: CpuIsaTier,
    n_cpu: usize,
    jobs: [CpuDecodeExpertJob; Q38_TOP_K],
    g_sc_b: u32,
    g_bi_b: u32,
    u_sc_b: u32,
    u_bi_b: u32,
    d_sc_b: u32,
    d_bi_b: u32,
    x_i8: *const i8,
    x_sc: *const f32,
    x_sum: *const i32,
    out_f16: *mut u16,
    out_slot10: *mut i32,
    act_i8: [i8; Q38_TOP_K * Q38_MOE_FF],
    act_sc: [f32; Q38_TOP_K * Q38_GROUPS32_DN],
    act_sum: [i32; Q38_TOP_K * Q38_GROUPS32_DN],
}

impl Default for DecodeB1Batch {
    fn default() -> Self {
        Self {
            tier: CpuIsaTier::Scalar,
            n_cpu: 0,
            jobs: [CpuDecodeExpertJob {
                gate_ptr: core::ptr::null(),
                up_ptr: core::ptr::null(),
                down_ptr: core::ptr::null(),
                slot10: 0,
                w_rt: 0.0,
            }; Q38_TOP_K],
            g_sc_b: 0,
            g_bi_b: 0,
            u_sc_b: 0,
            u_bi_b: 0,
            d_sc_b: 0,
            d_bi_b: 0,
            x_i8: core::ptr::null(),
            x_sc: core::ptr::null(),
            x_sum: core::ptr::null(),
            out_f16: core::ptr::null_mut(),
            out_slot10: core::ptr::null_mut(),
            act_i8: [0; Q38_TOP_K * Q38_MOE_FF],
            act_sc: [0.0; Q38_TOP_K * Q38_GROUPS32_DN],
            act_sum: [0; Q38_TOP_K * Q38_GROUPS32_DN],
        }
    }
}

/// Maximum number of next-layer predicted cold experts warmed into CPU L2/L3 cache (`Issue #354`).
pub const MAX_POOL_WARM: usize = crate::generated_spec::Q38_CPU_MAX_POOL_WARM_SSOT;

/// Read-only host-memory pointers for one predicted next-layer cold expert (`Issue #354`).
#[derive(Clone, Copy)]
pub struct CpuPrefetchExpert {
    pub gate_ptr: usize,
    pub up_ptr: usize,
    pub down_ptr: usize,
}

#[inline]
unsafe fn prefetch_range_4k_doorbell(
    base: usize,
    len: usize,
    doorbell: &AtomicUsize,
    seen_epoch: usize,
) -> bool {
    if base == 0 || len == 0 {
        return false;
    }
    let ptr = base as *const u8;
    let mut off = 0usize;
    while off < len {
        if doorbell.load(Ordering::Acquire) != seen_epoch {
            return true; // Immediate Doorbell abort!
        }
        let end = (off + 4096).min(len);
        let mut p = off;
        while p < end {
            #[cfg(target_arch = "x86_64")]
            {
                use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T2};
                _mm_prefetch(ptr.add(p) as *const i8, _MM_HINT_T2);
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                let _ = core::ptr::read_volatile(ptr.add(p));
            }
            p += 64;
        }
        off = end;
    }
    false
}

struct PrefillBatch {
    tier: CpuIsaTier,
    jobs_ptr: *const CpuExpertJob,
    n_jobs: usize,
    g_sc_b: u32,
    g_bi_b: u32,
    u_sc_b: u32,
    u_bi_b: u32,
    d_sc_b: u32,
    d_bi_b: u32,
    exp_pairs_ptr: *const i32,
    exp_pairs_len: usize,
    x_i8_ptr: *const i8,
    x_i8_len: usize,
    x_sc_ptr: *const f32,
    x_sc_len: usize,
    x_sum_ptr: *const i32,
    x_sum_len: usize,
    sel_wts11_ptr: *const f32,
    sel_wts11_len: usize,
    out_f16_ptr: usize,
    compact_slot10_ptr: usize,
}

impl Default for PrefillBatch {
    fn default() -> Self {
        Self {
            tier: CpuIsaTier::Scalar,
            jobs_ptr: core::ptr::null(),
            n_jobs: 0,
            g_sc_b: 0,
            g_bi_b: 0,
            u_sc_b: 0,
            u_bi_b: 0,
            d_sc_b: 0,
            d_bi_b: 0,
            exp_pairs_ptr: core::ptr::null(),
            exp_pairs_len: 0,
            x_i8_ptr: core::ptr::null(),
            x_i8_len: 0,
            x_sc_ptr: core::ptr::null(),
            x_sc_len: 0,
            x_sum_ptr: core::ptr::null(),
            x_sum_len: 0,
            sel_wts11_ptr: core::ptr::null(),
            sel_wts11_len: 0,
            out_f16_ptr: 0,
            compact_slot10_ptr: 0,
        }
    }
}

struct PrefillWorkerScratch {
    gate_buf: Vec<f32>,
    up_buf: Vec<f32>,
    act_f32: Vec<f32>,
    act_i8: Vec<i8>,
    act_sc: Vec<f32>,
    act_sum: Vec<i32>,
    dn_buf: Vec<f32>,
}

impl PrefillWorkerScratch {
    fn new() -> Self {
        Self {
            gate_buf: vec![0.0_f32; 8 * Q38_MOE_FF],
            up_buf: vec![0.0_f32; 8 * Q38_MOE_FF],
            act_f32: vec![0.0_f32; Q38_MOE_FF],
            act_i8: vec![0i8; 8 * Q38_MOE_FF],
            act_sc: vec![0.0_f32; 8 * Q38_GROUPS32_DN],
            act_sum: vec![0i32; 8 * Q38_GROUPS32_DN],
            dn_buf: vec![0.0_f32; 8 * Q38_D],
        }
    }
}

struct PoolShared {
    n_workers: usize,
    active_workers: Arc<AtomicUsize>,
    cur_active: AtomicUsize,
    mode: AtomicUsize, // 0 = DecodeB1, 1 = Prefill (#1351)
    epoch: AtomicUsize,
    shutdown: AtomicBool,
    parked_count: AtomicUsize,
    park_mu: Mutex<usize>,
    park_cv: Condvar,
    next_up: AtomicUsize,
    up_done: AtomicUsize,
    phase2_ready: AtomicBool,
    next_dn: AtomicUsize,
    next_prefill_job: AtomicUsize,
    workers_finished: AtomicUsize,
    pf_epoch: AtomicUsize,
    pf_count: AtomicUsize,
    pf_ptrs: [[AtomicUsize; 3]; MAX_POOL_WARM],
    batch: UnsafeCell<DecodeB1Batch>,
    prefill_batch: UnsafeCell<PrefillBatch>,
}

unsafe impl Sync for PoolShared {}
unsafe impl Send for PoolShared {}

impl PoolShared {
    /// Read-only L2/L3 cache prefetch of this worker's deterministic row slices across the
    /// predicted next-layer cold experts, aborting every `4 KiB` on Doorbell (`epoch`) arrival.
    #[inline]
    fn prefetch_worker(&self, worker_id: usize, seen_epoch: usize) {
        let count = self.pf_count.load(Ordering::Acquire).min(MAX_POOL_WARM);
        if count == 0 {
            return;
        }
        let nw = self.n_workers;
        for ti in 0..count {
            let gp = self.pf_ptrs[ti][0].load(Ordering::Relaxed);
            let up = self.pf_ptrs[ti][1].load(Ordering::Relaxed);
            let dp = self.pf_ptrs[ti][2].load(Ordering::Relaxed);
            // Phase-1 slices: 32 rows × 80 groups × 16 B = 40,960 B nibbles + 5,120 B lo16 + 2,560 B hi8
            let mut g = worker_id;
            while g < Q38_GROUPS32_DN {
                let g_start = g * 32 * Q38_GROUPS32_UP;
                let nib_off = g_start * 16;
                let nib_len = 32 * Q38_GROUPS32_UP * 16;
                unsafe {
                    if prefetch_range_4k_doorbell(gp + nib_off, nib_len, &self.epoch, seen_epoch)
                        || prefetch_range_4k_doorbell(
                            up + nib_off,
                            nib_len,
                            &self.epoch,
                            seen_epoch,
                        )
                    {
                        return;
                    }
                }
                g += nw;
            }
            // Phase-2 slices: 64 rows × 20 groups × 16 B = 20,480 B nibbles
            let mut blk = worker_id;
            while blk < (Q38_D / 64) {
                let g_start = blk * 64 * Q38_GROUPS32_DN;
                let nib_off = g_start * 16;
                let nib_len = 64 * Q38_GROUPS32_DN * 16;
                unsafe {
                    if prefetch_range_4k_doorbell(dp + nib_off, nib_len, &self.epoch, seen_epoch) {
                        return;
                    }
                }
                blk += nw;
            }
        }
    }

    #[inline]
    fn execute_prefill_worker(&self, scratch: &mut Option<PrefillWorkerScratch>) {
        let sc = scratch.get_or_insert_with(PrefillWorkerScratch::new);
        let b = unsafe { &*self.prefill_batch.get() };
        let jobs = unsafe { std::slice::from_raw_parts(b.jobs_ptr, b.n_jobs) };
        let exp_pairs = unsafe { std::slice::from_raw_parts(b.exp_pairs_ptr, b.exp_pairs_len) };
        let x_i8_all = unsafe { std::slice::from_raw_parts(b.x_i8_ptr, b.x_i8_len) };
        let x_sc_all = unsafe { std::slice::from_raw_parts(b.x_sc_ptr, b.x_sc_len) };
        let x_sum_all = unsafe { std::slice::from_raw_parts(b.x_sum_ptr, b.x_sum_len) };
        let sel_wts11 = unsafe { std::slice::from_raw_parts(b.sel_wts11_ptr, b.sel_wts11_len) };
        let dpart_base = b.out_f16_ptr as *mut u16;
        let slot_base = b.compact_slot10_ptr as *mut i32;

        loop {
            let idx = self.next_prefill_job.fetch_add(1, Ordering::Relaxed);
            if idx >= jobs.len() {
                break;
            }
            let job = jobs[idx];
            let gate_rec = unsafe { std::slice::from_raw_parts(job.gate_ptr, Z24_RECORD_BYTES) };
            let up_rec = unsafe { std::slice::from_raw_parts(job.up_ptr, Z24_RECORD_BYTES) };
            let down_rec = unsafe { std::slice::from_raw_parts(job.down_ptr, Z24_RECORD_BYTES) };

            let mut pos = job.start;
            while pos < job.end {
                let blk = (job.end - pos).min(8);
                let mut x_i8_ptrs: [&[i8]; 8] = [&[]; 8];
                let mut x_sc_ptrs: [&[f32]; 8] = [&[]; 8];
                let mut x_sum_ptrs: [&[i32]; 8] = [&[]; 8];
                let mut toks = [0usize; 8];
                let mut ks = [0usize; 8];

                for bi in 0..blk {
                    let pair = exp_pairs[pos + bi];
                    let tok = (pair >> 8) as usize;
                    let k = (pair & 255) as usize;
                    toks[bi] = tok;
                    ks[bi] = k;
                    x_i8_ptrs[bi] = &x_i8_all[tok * Q38_D..(tok + 1) * Q38_D];
                    x_sc_ptrs[bi] = &x_sc_all[tok * Q38_GROUPS32_UP..(tok + 1) * Q38_GROUPS32_UP];
                    x_sum_ptrs[bi] = &x_sum_all[tok * Q38_GROUPS32_UP..(tok + 1) * Q38_GROUPS32_UP];
                }

                {
                    let mut g_slices: Vec<&mut [f32]> = sc.gate_buf[..blk * Q38_MOE_FF]
                        .as_chunks_mut::<Q38_MOE_FF>()
                        .0
                        .iter_mut()
                        .map(|c| c.as_mut_slice())
                        .collect();
                    z24_proj_rows_0ulp(
                        b.tier,
                        gate_rec,
                        b.g_sc_b,
                        b.g_bi_b,
                        Q38_MOE_FF,
                        Q38_GROUPS32_UP,
                        &x_i8_ptrs[..blk],
                        &x_sc_ptrs[..blk],
                        &x_sum_ptrs[..blk],
                        &mut g_slices,
                    );
                }
                {
                    let mut u_slices: Vec<&mut [f32]> = sc.up_buf[..blk * Q38_MOE_FF]
                        .as_chunks_mut::<Q38_MOE_FF>()
                        .0
                        .iter_mut()
                        .map(|c| c.as_mut_slice())
                        .collect();
                    z24_proj_rows_0ulp(
                        b.tier,
                        up_rec,
                        b.u_sc_b,
                        b.u_bi_b,
                        Q38_MOE_FF,
                        Q38_GROUPS32_UP,
                        &x_i8_ptrs[..blk],
                        &x_sc_ptrs[..blk],
                        &x_sum_ptrs[..blk],
                        &mut u_slices,
                    );
                }

                for bi in 0..blk {
                    let goff = bi * Q38_MOE_FF;
                    for c in 0..Q38_MOE_FF {
                        sc.act_f32[c] = silu_0ulp(sc.gate_buf[goff + c]) * sc.up_buf[goff + c];
                    }
                    quantize_row_g32_i8_f32(
                        &sc.act_f32,
                        &mut sc.act_i8[bi * Q38_MOE_FF..(bi + 1) * Q38_MOE_FF],
                        &mut sc.act_sc[bi * Q38_GROUPS32_DN..(bi + 1) * Q38_GROUPS32_DN],
                        &mut sc.act_sum[bi * Q38_GROUPS32_DN..(bi + 1) * Q38_GROUPS32_DN],
                    );
                }

                let mut a_i8_ptrs: [&[i8]; 8] = [&[]; 8];
                let mut a_sc_ptrs: [&[f32]; 8] = [&[]; 8];
                let mut a_sum_ptrs: [&[i32]; 8] = [&[]; 8];
                for bi in 0..blk {
                    a_i8_ptrs[bi] = &sc.act_i8[bi * Q38_MOE_FF..(bi + 1) * Q38_MOE_FF];
                    a_sc_ptrs[bi] = &sc.act_sc[bi * Q38_GROUPS32_DN..(bi + 1) * Q38_GROUPS32_DN];
                    a_sum_ptrs[bi] = &sc.act_sum[bi * Q38_GROUPS32_DN..(bi + 1) * Q38_GROUPS32_DN];
                }

                {
                    let mut d_slices: Vec<&mut [f32]> = sc.dn_buf[..blk * Q38_D]
                        .as_chunks_mut::<Q38_D>()
                        .0
                        .iter_mut()
                        .map(|c| c.as_mut_slice())
                        .collect();
                    z24_proj_rows_0ulp(
                        b.tier,
                        down_rec,
                        b.d_sc_b,
                        b.d_bi_b,
                        Q38_D,
                        Q38_GROUPS32_DN,
                        &a_i8_ptrs[..blk],
                        &a_sc_ptrs[..blk],
                        &a_sum_ptrs[..blk],
                        &mut d_slices,
                    );
                }

                for bi in 0..blk {
                    let w_rt = sel_wts11[toks[bi] * 11 + ks[bi]];
                    let slot10 = toks[bi] * Q38_TOP_K + ks[bi];
                    let dst_row = if b.compact_slot10_ptr != 0 {
                        let ci = job.compact_off + (pos - job.start) + bi;
                        unsafe {
                            *slot_base.add(ci) = slot10 as i32;
                        }
                        ci
                    } else {
                        slot10
                    };
                    let dst = unsafe { dpart_base.add(dst_row * Q38_D) };
                    let src = &sc.dn_buf[bi * Q38_D..(bi + 1) * Q38_D];
                    for (c, &val) in src.iter().enumerate().take(Q38_D) {
                        unsafe {
                            *dst.add(c) = f32_to_f16_0ulp(val * w_rt);
                        }
                    }
                }
                pos += blk;
            }
        }
    }

    #[inline]
    fn execute_worker(&self) {
        let b = unsafe { &*self.batch.get() };
        let n_cpu = b.n_cpu;
        let total_up = n_cpu * Q38_GROUPS32_DN; // 20 chunks of 32 rows per expert
        let total_dn = n_cpu * (Q38_D / 64); // 40 chunks of 64 rows per expert
        let x_i8 = unsafe { std::slice::from_raw_parts(b.x_i8, Q38_D) };
        let x_sc = unsafe { std::slice::from_raw_parts(b.x_sc, Q38_GROUPS32_UP) };
        let x_sum = unsafe { std::slice::from_raw_parts(b.x_sum, Q38_GROUPS32_UP) };
        let act_i8_ptr = unsafe { (*self.batch.get()).act_i8.as_mut_ptr() };
        let act_sc_ptr = unsafe { (*self.batch.get()).act_sc.as_mut_ptr() };
        let act_sum_ptr = unsafe { (*self.batch.get()).act_sum.as_mut_ptr() };

        // Phase 1: 32-row Gate + Up + SiLU + Group-32 INT8 quantize (flat work stealing!)
        let mut g_buf = [0.0_f32; 32];
        let mut u_buf = [0.0_f32; 32];
        let mut act_f32 = [0.0_f32; 32];
        loop {
            let chunk = self.next_up.fetch_add(1, Ordering::Relaxed);
            if chunk >= total_up {
                break;
            }
            let ei = chunk / Q38_GROUPS32_DN;
            let g = chunk % Q38_GROUPS32_DN;
            let row_start = g * 32;
            let job = b.jobs[ei];
            let gate_rec = unsafe { std::slice::from_raw_parts(job.gate_ptr, Z24_RECORD_BYTES) };
            let up_rec = unsafe { std::slice::from_raw_parts(job.up_ptr, Z24_RECORD_BYTES) };
            z24_proj_row_range_0ulp(
                b.tier,
                gate_rec,
                b.g_sc_b,
                b.g_bi_b,
                row_start,
                32,
                Q38_GROUPS32_UP,
                &[x_i8],
                &[x_sc],
                &[x_sum],
                &mut [&mut g_buf[..]],
            );
            z24_proj_row_range_0ulp(
                b.tier,
                up_rec,
                b.u_sc_b,
                b.u_bi_b,
                row_start,
                32,
                Q38_GROUPS32_UP,
                &[x_i8],
                &[x_sc],
                &[x_sum],
                &mut [&mut u_buf[..]],
            );
            for c in 0..32 {
                act_f32[c] = silu_0ulp(g_buf[c]) * u_buf[c];
            }
            let dst_i8 = unsafe {
                std::slice::from_raw_parts_mut(act_i8_ptr.add(ei * Q38_MOE_FF + row_start), 32)
            };
            let dst_sc = unsafe {
                std::slice::from_raw_parts_mut(act_sc_ptr.add(ei * Q38_GROUPS32_DN + g), 1)
            };
            let dst_sum = unsafe {
                std::slice::from_raw_parts_mut(act_sum_ptr.add(ei * Q38_GROUPS32_DN + g), 1)
            };
            quantize_row_g32_i8_f32(&act_f32, dst_i8, dst_sc, dst_sum);
            if self.up_done.fetch_add(1, Ordering::AcqRel) + 1 == total_up {
                self.phase2_ready.store(true, Ordering::Release);
            }
        }

        while !self.phase2_ready.load(Ordering::Acquire) {
            std::hint::spin_loop();
        }

        // Phase 2: 64-row Down + route_weight + 0-ULP FP16 pack (flat work stealing!)
        let mut d_buf = [0.0_f32; 64];
        loop {
            let chunk = self.next_dn.fetch_add(1, Ordering::Relaxed);
            if chunk >= total_dn {
                break;
            }
            let ei = chunk / (Q38_D / 64);
            let blk = chunk % (Q38_D / 64);
            let row_start = blk * 64;
            let job = b.jobs[ei];
            let down_rec = unsafe { std::slice::from_raw_parts(job.down_ptr, Z24_RECORD_BYTES) };
            let a_i8 =
                unsafe { std::slice::from_raw_parts(act_i8_ptr.add(ei * Q38_MOE_FF), Q38_MOE_FF) };
            let a_sc = unsafe {
                std::slice::from_raw_parts(act_sc_ptr.add(ei * Q38_GROUPS32_DN), Q38_GROUPS32_DN)
            };
            let a_sum = unsafe {
                std::slice::from_raw_parts(act_sum_ptr.add(ei * Q38_GROUPS32_DN), Q38_GROUPS32_DN)
            };
            z24_proj_row_range_0ulp(
                b.tier,
                down_rec,
                b.d_sc_b,
                b.d_bi_b,
                row_start,
                64,
                Q38_GROUPS32_DN,
                &[a_i8],
                &[a_sc],
                &[a_sum],
                &mut [&mut d_buf[..]],
            );
            let dst = unsafe { b.out_f16.add(ei * Q38_D + row_start) };
            for (c, &val) in d_buf.iter().enumerate() {
                unsafe {
                    *dst.add(c) = f32_to_f16_0ulp(val * job.w_rt);
                }
            }
            if blk == 0 {
                unsafe {
                    *b.out_slot10.add(ei) = job.slot10 as i32;
                }
            }
        }
    }
}

/// Zero-crate persistent spin-then-park worker pool for `B = 1` Hybrid Spilled MoE Decode
/// (`Issue #344`, `Issue #354`). Uses deterministic worker-affinity row slices (`g % n_workers`)
/// so inter-layer `pool-warm` L2/L3 cache prefetching warms the exact core that computes each hit.
pub struct CpuMoePool {
    shared: Arc<PoolShared>,
    handles: Vec<JoinHandle<()>>,
    _governor: crate::cpu_governor::CpuGovernor,
    cur_epoch: usize,
    cur_pf_epoch: usize,
}

impl CpuMoePool {
    pub fn new(num_threads: usize) -> Self {
        let n_workers = num_threads.max(1);
        let n_bg = n_workers - 1;
        let active_workers = Arc::new(AtomicUsize::new(n_workers));
        let gov_cfg = crate::cpu_governor::CpuGovernorConfig::from_env(n_workers);
        let governor =
            crate::cpu_governor::CpuGovernor::start(gov_cfg, Arc::clone(&active_workers));
        let shared = Arc::new(PoolShared {
            n_workers,
            active_workers,
            cur_active: AtomicUsize::new(n_workers),
            mode: AtomicUsize::new(0),
            epoch: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            parked_count: AtomicUsize::new(0),
            park_mu: Mutex::new(0),
            park_cv: Condvar::new(),
            next_up: AtomicUsize::new(0),
            up_done: AtomicUsize::new(0),
            phase2_ready: AtomicBool::new(false),
            next_dn: AtomicUsize::new(0),
            next_prefill_job: AtomicUsize::new(0),
            workers_finished: AtomicUsize::new(0),
            pf_epoch: AtomicUsize::new(0),
            pf_count: AtomicUsize::new(0),
            pf_ptrs: core::array::from_fn(|_| {
                [
                    AtomicUsize::new(0),
                    AtomicUsize::new(0),
                    AtomicUsize::new(0),
                ]
            }),
            batch: UnsafeCell::new(DecodeB1Batch::default()),
            prefill_batch: UnsafeCell::new(PrefillBatch::default()),
        });
        let mut handles = Vec::with_capacity(n_bg);
        for bg_idx in 0..n_bg {
            let worker_id = bg_idx + 1;
            let s = Arc::clone(&shared);
            handles.push(std::thread::spawn(move || {
                let mut seen_epoch = 0usize;
                let mut seen_pf_epoch = 0usize;
                let mut prefill_scratch: Option<PrefillWorkerScratch> = None;
                loop {
                    let mut woke = false;
                    for _ in 0..16_384 {
                        if s.epoch.load(Ordering::Acquire) != seen_epoch {
                            woke = true;
                            break;
                        }
                        let cur_pf = s.pf_epoch.load(Ordering::Acquire);
                        if cur_pf != seen_pf_epoch {
                            seen_pf_epoch = cur_pf;
                            s.prefetch_worker(worker_id, seen_epoch);
                            if s.epoch.load(Ordering::Acquire) != seen_epoch {
                                woke = true;
                                break;
                            }
                        }
                        if s.shutdown.load(Ordering::Relaxed) {
                            return;
                        }
                        std::hint::spin_loop();
                    }
                    if !woke {
                        let mut guard = s.park_mu.lock().unwrap();
                        s.parked_count.fetch_add(1, Ordering::SeqCst);
                        while s.epoch.load(Ordering::SeqCst) == seen_epoch
                            && !s.shutdown.load(Ordering::SeqCst)
                        {
                            guard = s.park_cv.wait(guard).unwrap();
                        }
                        s.parked_count.fetch_sub(1, Ordering::SeqCst);
                        if s.shutdown.load(Ordering::Acquire) {
                            return;
                        }
                    }
                    seen_epoch = s.epoch.load(Ordering::Acquire);
                    if worker_id < s.cur_active.load(Ordering::Acquire) {
                        if s.mode.load(Ordering::Acquire) == 1 {
                            s.execute_prefill_worker(&mut prefill_scratch);
                        } else {
                            s.execute_worker();
                        }
                    }
                    s.workers_finished.fetch_add(1, Ordering::Release);
                }
            }));
        }
        Self {
            shared,
            handles,
            _governor: governor,
            cur_epoch: 0,
            cur_pf_epoch: 0,
        }
    }

    /// Dynamically updates the active worker count (`1..=n_workers`, lock-free, takes effect
    /// at the start of the next layer while preserving `5-Way 0-ULP` bit-exactness).
    pub fn set_active_workers(&self, n: usize) {
        let clamped = n.clamp(1, self.shared.n_workers);
        self.shared.active_workers.store(clamped, Ordering::Release);
    }

    /// Returns the currently targeted active worker count (`1..=n_workers`).
    pub fn active_workers(&self) -> usize {
        self.shared
            .active_workers
            .load(Ordering::Acquire)
            .clamp(1, self.shared.n_workers)
    }

    /// Arm read-only next-layer CPU L2/L3 cache prefetching (`Issue #354`) for `targets`
    /// (`0..=MAX_POOL_WARM`). Idle background workers warm their own affine row slices and
    /// abort immediately every `4 KiB` when the real router Doorbell (`epoch`) arrives.
    pub fn arm_prefetch(&mut self, targets: &[CpuPrefetchExpert]) {
        let count = targets.len().min(MAX_POOL_WARM);
        if count == 0 || self.handles.is_empty() {
            return;
        }
        for (i, t) in targets.iter().take(count).enumerate() {
            self.shared.pf_ptrs[i][0].store(t.gate_ptr, Ordering::Relaxed);
            self.shared.pf_ptrs[i][1].store(t.up_ptr, Ordering::Relaxed);
            self.shared.pf_ptrs[i][2].store(t.down_ptr, Ordering::Relaxed);
        }
        self.shared.pf_count.store(count, Ordering::Release);
        self.cur_pf_epoch += 1;
        self.shared
            .pf_epoch
            .store(self.cur_pf_epoch, Ordering::Release);
    }

    /// Execute `1..=10` cold experts for `B = 1` decode in parallel across all pool threads,
    /// writing compact FP16 outputs `[n_cpu, 2560]` to `out_f16` and slot indices to `out_slot10`.
    ///
    /// # Safety
    /// Caller must ensure `out_f16` has room for `jobs.len() * 2560` `u16` elements, `out_slot10`
    /// has room for `jobs.len()` `i32` elements, and all expert pointers in `jobs` remain valid
    /// for the duration of the call.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run_decode_b1_experts_0ulp(
        &mut self,
        tier: CpuIsaTier,
        jobs: &[CpuDecodeExpertJob],
        up_bases: u32,
        dn_bases: u32,
        x_i8: &[i8],
        x_sc: &[f32],
        x_sum: &[i32],
        out_f16: *mut u16,
        out_slot10: *mut i32,
    ) {
        let n_cpu = jobs.len();
        if n_cpu == 0 {
            return;
        }
        debug_assert!(n_cpu <= Q38_TOP_K);
        debug_assert_eq!(x_i8.len(), Q38_D);
        debug_assert_eq!(x_sc.len(), Q38_GROUPS32_UP);
        debug_assert_eq!(x_sum.len(), Q38_GROUPS32_UP);

        {
            let b = &mut *self.shared.batch.get();
            b.tier = tier;
            b.n_cpu = n_cpu;
            b.jobs[..n_cpu].copy_from_slice(jobs);
            b.g_sc_b = up_bases & 0xFF;
            b.g_bi_b = (up_bases >> 8) & 0xFF;
            b.u_sc_b = (up_bases >> 16) & 0xFF;
            b.u_bi_b = (up_bases >> 24) & 0xFF;
            b.d_sc_b = dn_bases & 0xFF;
            b.d_bi_b = (dn_bases >> 8) & 0xFF;
            b.x_i8 = x_i8.as_ptr();
            b.x_sc = x_sc.as_ptr();
            b.x_sum = x_sum.as_ptr();
            b.out_f16 = out_f16;
            b.out_slot10 = out_slot10;
        }

        let aw = self
            .shared
            .active_workers
            .load(Ordering::Acquire)
            .clamp(1, self.shared.n_workers);
        self.shared.cur_active.store(aw, Ordering::Release);
        self.shared.mode.store(0, Ordering::Release);
        self.shared.next_up.store(0, Ordering::Relaxed);
        self.shared.up_done.store(0, Ordering::Relaxed);
        self.shared.phase2_ready.store(false, Ordering::Relaxed);
        self.shared.next_dn.store(0, Ordering::Relaxed);
        self.shared.workers_finished.store(0, Ordering::Relaxed);

        self.cur_epoch += 1;
        self.shared.epoch.store(self.cur_epoch, Ordering::SeqCst);
        if self.shared.parked_count.load(Ordering::SeqCst) > 0 {
            let mut guard = self.shared.park_mu.lock().unwrap();
            *guard = self.cur_epoch;
            self.shared.park_cv.notify_all();
        }

        self.shared.execute_worker();

        let n_bg = self.handles.len();
        while self.shared.workers_finished.load(Ordering::Acquire) < n_bg {
            std::hint::spin_loop();
        }
    }

    /// Issue #1351: Execute cold prefill MoE experts on the persistent lock-free worker pool with
    /// reusable per-worker scratch buffers (eliminates per-layer `std::thread::scope` + heap `vec!`
    /// churn while preserving `0-ULP` bit-exactness with `run_cpu_experts_parallel_0ulp`).
    #[allow(clippy::too_many_arguments)]
    pub fn run_prefill_experts_0ulp(
        &mut self,
        tier: CpuIsaTier,
        jobs: &[CpuExpertJob],
        up_bases: u32,
        dn_bases: u32,
        exp_pairs: &[i32],
        x_i8_all: &[i8],
        x_sc_all: &[f32],
        x_sum_all: &[i32],
        sel_wts11: &[f32],
        out_f16_ptr: usize,
        compact_slot10_ptr: usize,
    ) {
        if jobs.is_empty() {
            return;
        }
        unsafe {
            let b = &mut *self.shared.prefill_batch.get();
            b.tier = tier;
            b.jobs_ptr = jobs.as_ptr();
            b.n_jobs = jobs.len();
            b.g_sc_b = up_bases & 0xFF;
            b.g_bi_b = (up_bases >> 8) & 0xFF;
            b.u_sc_b = (up_bases >> 16) & 0xFF;
            b.u_bi_b = (up_bases >> 24) & 0xFF;
            b.d_sc_b = dn_bases & 0xFF;
            b.d_bi_b = (dn_bases >> 8) & 0xFF;
            b.exp_pairs_ptr = exp_pairs.as_ptr();
            b.exp_pairs_len = exp_pairs.len();
            b.x_i8_ptr = x_i8_all.as_ptr();
            b.x_i8_len = x_i8_all.len();
            b.x_sc_ptr = x_sc_all.as_ptr();
            b.x_sc_len = x_sc_all.len();
            b.x_sum_ptr = x_sum_all.as_ptr();
            b.x_sum_len = x_sum_all.len();
            b.sel_wts11_ptr = sel_wts11.as_ptr();
            b.sel_wts11_len = sel_wts11.len();
            b.out_f16_ptr = out_f16_ptr;
            b.compact_slot10_ptr = compact_slot10_ptr;
        }
        let aw = self
            .shared
            .active_workers
            .load(Ordering::Acquire)
            .clamp(1, self.shared.n_workers)
            .min(jobs.len());
        self.shared.cur_active.store(aw, Ordering::Release);
        self.shared.mode.store(1, Ordering::Release);
        self.shared.next_prefill_job.store(0, Ordering::Relaxed);
        self.shared.workers_finished.store(0, Ordering::Relaxed);

        self.cur_epoch += 1;
        self.shared.epoch.store(self.cur_epoch, Ordering::SeqCst);
        if self.shared.parked_count.load(Ordering::SeqCst) > 0 {
            let mut guard = self.shared.park_mu.lock().unwrap();
            *guard = self.cur_epoch;
            self.shared.park_cv.notify_all();
        }

        let mut main_scratch: Option<PrefillWorkerScratch> = None;
        self.shared.execute_prefill_worker(&mut main_scratch);

        let n_bg = self.handles.len();
        while self.shared.workers_finished.load(Ordering::Acquire) < n_bg {
            std::hint::spin_loop();
        }
    }
}

impl Drop for CpuMoePool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::SeqCst);
        {
            let _guard = self.shared.park_mu.lock().unwrap();
            self.shared.park_cv.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_tiers_0ulp_parity_and_primitives() {
        // Test f16 round-trip & silu_0ulp finite/monotonic
        for &x in &[-10.0_f32, -1.5, -0.01, 0.0, 0.01, 1.5, 10.0] {
            let s = silu_0ulp(x);
            let exact = x / (1.0_f32 + (-x).exp());
            assert!((s - exact).abs() < 1e-5, "silu_0ulp({x})={s} vs {exact}");
            let h = f32_to_f16_0ulp(x);
            let back = f16_to_f32_0ulp(h);
            assert!((back - x).abs() <= 0.01);
        }

        // Build deterministic Z24 record & Group-32 INT8 inputs
        let mut rec = vec![0u8; Z24_RECORD_BYTES];
        let mut rng = 0x1234_5678_9ABC_DEF0_u64;
        let mut next_u8 = || -> u8 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            (rng >> 56) as u8
        };
        for b in rec.iter_mut() {
            *b = next_u8();
        }
        let mut x_f32 = vec![0.0_f32; Q38_D];
        for (i, v) in x_f32.iter_mut().enumerate() {
            *v = ((i as f32 * 0.37).sin()) * 2.5;
        }
        let mut x_i8 = vec![0i8; Q38_D];
        let mut x_sc = vec![0.0_f32; Q38_GROUPS32_UP];
        let mut x_sum = vec![0i32; Q38_GROUPS32_UP];
        quantize_row_g32_i8_f32(&x_f32, &mut x_i8, &mut x_sc, &mut x_sum);

        let mut out_scalar = vec![0.0_f32; 32];
        z24_proj_rows_0ulp(
            CpuIsaTier::Scalar,
            &rec,
            115,
            115,
            32,
            Q38_GROUPS32_UP,
            &[&x_i8],
            &[&x_sc],
            &[&x_sum],
            &mut [&mut out_scalar],
        );

        let detected = CpuIsaTier::detect();
        let mut out_det = vec![0.0_f32; 32];
        z24_proj_rows_0ulp(
            detected,
            &rec,
            115,
            115,
            32,
            Q38_GROUPS32_UP,
            &[&x_i8],
            &[&x_sc],
            &[&x_sum],
            &mut [&mut out_det],
        );
        for c in 0..32 {
            assert_eq!(
                out_scalar[c].to_bits(),
                out_det[c].to_bits(),
                "0-ULP mismatch at col {c} between Scalar and {detected:?}"
            );
        }

        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            let mut out_avx2 = vec![0.0_f32; 32];
            z24_proj_rows_0ulp(
                CpuIsaTier::Avx2Fma,
                &rec,
                115,
                115,
                32,
                Q38_GROUPS32_UP,
                &[&x_i8],
                &[&x_sc],
                &[&x_sum],
                &mut [&mut out_avx2],
            );
            for c in 0..32 {
                assert_eq!(
                    out_scalar[c].to_bits(),
                    out_avx2[c].to_bits(),
                    "0-ULP mismatch at col {c} between Scalar and AVX2"
                );
            }
        }
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("avxvnni")
            && std::arch::is_x86_feature_detected!("fma")
        {
            let mut out_vnni = vec![0.0_f32; 32];
            z24_proj_rows_0ulp(
                CpuIsaTier::Avx2Vnni,
                &rec,
                115,
                115,
                32,
                Q38_GROUPS32_UP,
                &[&x_i8],
                &[&x_sc],
                &[&x_sum],
                &mut [&mut out_vnni],
            );
            for c in 0..32 {
                assert_eq!(
                    out_scalar[c].to_bits(),
                    out_vnni[c].to_bits(),
                    "0-ULP mismatch at col {c} between Scalar and AVX-VNNI"
                );
            }
        }

        // Verify persistent CpuMoePool B=1 row-sliced execution matches run_cpu_experts_parallel_0ulp 0-ULP!
        let mut pool = CpuMoePool::new(4);
        let jobs_batch = [
            CpuExpertJob {
                gate_ptr: rec.as_ptr(),
                up_ptr: rec.as_ptr(),
                down_ptr: rec.as_ptr(),
                start: 0,
                end: 1,
                compact_off: 0,
            },
            CpuExpertJob {
                gate_ptr: rec.as_ptr(),
                up_ptr: rec.as_ptr(),
                down_ptr: rec.as_ptr(),
                start: 1,
                end: 2,
                compact_off: 1,
            },
        ];
        let exp_pairs = [2i32, 7i32]; // tok=0, slot=2 and tok=0, slot=7
        let mut sel_wts11 = [0.1_f32; 11];
        sel_wts11[2] = 0.27;
        sel_wts11[7] = 0.43;
        let mut ref_out = vec![0u16; 2 * Q38_D];
        let mut ref_slots = vec![0i32; 2];
        run_cpu_experts_parallel_0ulp(
            detected,
            &jobs_batch,
            115 | (115 << 8) | (115 << 16) | (115 << 24),
            115 | (115 << 8),
            &exp_pairs,
            &x_i8,
            &x_sc,
            &x_sum,
            &sel_wts11,
            ref_out.as_mut_ptr() as usize,
            ref_slots.as_mut_ptr() as usize,
            2,
        );

        let dec_jobs = [
            CpuDecodeExpertJob {
                gate_ptr: rec.as_ptr(),
                up_ptr: rec.as_ptr(),
                down_ptr: rec.as_ptr(),
                slot10: 2,
                w_rt: 0.27,
            },
            CpuDecodeExpertJob {
                gate_ptr: rec.as_ptr(),
                up_ptr: rec.as_ptr(),
                down_ptr: rec.as_ptr(),
                slot10: 7,
                w_rt: 0.43,
            },
        ];
        let mut pool_out = vec![0u16; 2 * Q38_D];
        let mut pool_slots = vec![0i32; 2];
        // Issue #367: verify 5-Way 0-ULP invariance while dynamically changing active_workers (4->1->3->2->4)
        for (iter, &target_workers) in [4usize, 1, 3, 2, 4].iter().enumerate() {
            pool.set_active_workers(target_workers);
            assert_eq!(pool.active_workers(), target_workers.min(4));
            if iter > 0 {
                let pf = [CpuPrefetchExpert {
                    gate_ptr: rec.as_ptr() as usize,
                    up_ptr: rec.as_ptr() as usize,
                    down_ptr: rec.as_ptr() as usize,
                }];
                pool.arm_prefetch(&pf);
            }
            unsafe {
                pool.run_decode_b1_experts_0ulp(
                    detected,
                    &dec_jobs,
                    115 | (115 << 8) | (115 << 16) | (115 << 24),
                    115 | (115 << 8),
                    &x_i8,
                    &x_sc,
                    &x_sum,
                    pool_out.as_mut_ptr(),
                    pool_slots.as_mut_ptr(),
                );
            }
            assert_eq!(pool_slots, ref_slots);
            assert_eq!(
                pool_out, ref_out,
                "CpuMoePool B=1 must be 0-ULP identical for active_workers={target_workers}!"
            );
        }
    }
}
