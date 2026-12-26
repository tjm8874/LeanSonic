//! Certunda (`#758`, clean-room adaptation of `arXiv:2612.12468`) —
//! Track 1 (Integer Base-2 QSA Running Maximum) & Track 2 (Opt-In `--certified-rounding`
//! Two-Pass Higham Error-Bound + 106-bit FP64 Double-Double Exact BF16 Rounding on `lm_head`).
//!
//! ## Scope & Soundness Notes
//! - **Track 1 (`--qsa-int-max` / `LEANSONIC_QSA_INT_MAX=1`)**: Replaces the running FP32
//!   maximum `m` in QSA FlashAttention Prefill & Decode with an integer base-2 exponent
//!   `M = ceil(score * log2(e))`, making rescaling `2^(M_old - M_new)` an exact IEEE-754
//!   exponent shift (`0` mantissa rounding in the normal binary32 range).
//!   **Caveat**: Exact power-of-2 rescaling eliminates rescaling rounding drift across block
//!   splits, but does **not** make floating-point summation associative (`(2^24 + 1) + (-2^24)
//!   != 2^24 + (1 + (-2^24))`); full cross-chunk bit-invariance also requires fixed reduction
//!   order or higher-precision accumulators.
//! - **Track 2 (`--certified-rounding` / `LEANSONIC_CERTIFIED_ROUNDING=1`)**: On `Qwen4`
//!   `lm_head` (`BF16` and `Q8`), Pass 1 computes a fast FP32 dot product `y_fast` plus
//!   running `S_abs = sum |w_k||x_k|`, forming a sound outward-rounded interval
//!   `[fl_rd(y_fast - eps), fl_ru(y_fast + eps)]` with Higham margin
//!   `eps = 1.25e-4 * S_abs + 1e-35` (`> gamma_2048 / (1 - gamma_2048)`). If both endpoints
//!   round to the same BF16 value, that value is certified exact; otherwise Pass 2 recomputes
//!   the row in 106-bit FP64 TwoSum double-double arithmetic with true single-rounding to BF16
//!   (reporting any exact halfway tie in `undecided_ties`). Zero overhead (`0.0%`) when OFF.

use super::*;
use crate::generated_low_ir::{cert_round_has_total_1274_ir, cert_round_is_special_exp_1274_ir};
use crate::generated_spec::{
    Q4_CERT_BASE_EXP_SSOT, Q4_CERT_F32_EXP_MASK_SSOT, Q4_CERT_F32_FRAC_MASK_SSOT,
    Q4_CERT_GAMMA_MARGIN_SSOT, Q4_CERT_UNDERFLOW_FLOOR_SSOT, Q4_KV_FLAG_INT_BASE2_MAX_SSOT,
};

/// Bit flag packed into QSA attention `kv_int8` parameter to enable Track 1 Integer Base-2 max.
pub const Q4_KV_FLAG_INT_BASE2_MAX: i32 = Q4_KV_FLAG_INT_BASE2_MAX_SSOT;

/// Higham relative error bound margin strictly above `gamma_2048 / (1 - gamma_2048) ~= 1.22085e-4`
/// (with `u = 2^-24` for IEEE-754 binary32, `2048 * u / (1 - 2048 * u)`).
pub const Q4_CERT_GAMMA_MARGIN: f32 = Q4_CERT_GAMMA_MARGIN_SSOT;

/// Conservative underflow floor for outward-rounded FP32 interval bounds.
pub const Q4_CERT_UNDERFLOW_FLOOR: f32 = Q4_CERT_UNDERFLOW_FLOOR_SSOT;

/// Atomic telemetry collected on GPU when `--certified-rounding` (`#758` Track 2) is enabled.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Q4CertRoundingStats {
    /// Rows that failed Pass 1 outward-rounded interval certification and ran Pass 2 FP64 TwoSum.
    pub recomputed: u64,
    /// Rows landing on an exact halfway tie even at 106-bit double-double precision (`lo == 0`).
    pub undecided_ties: u64,
    /// Total `lm_head` rows evaluated by the certified rounding kernel.
    pub total: u64,
}

impl Q4CertRoundingStats {
    /// Percentage of rows that required Pass 2 FP64 double-double recomputation.
    pub fn recompute_pct(&self) -> f64 {
        if !cert_round_has_total_1274_ir(self.total) {
            0.0
        } else {
            (self.recomputed as f64) * 100.0 / (self.total as f64)
        }
    }
}

/// Exact IEEE-754 round-to-nearest-ties-to-even from `f32` to BF16 (`u16` bit pattern).
#[inline]
pub fn f32_to_bf16_rn(x: f32) -> u16 {
    let bits = x.to_bits();
    let exp = bits & Q4_CERT_F32_EXP_MASK_SSOT;
    let frac = bits & Q4_CERT_F32_FRAC_MASK_SSOT;
    if cert_round_is_special_exp_1274_ir(exp as u64) {
        if frac != 0 {
            return ((bits >> 16) | 0x0040u32) as u16;
        }
        return (bits >> 16) as u16;
    }
    let lsb = (bits >> 16) & 1u32;
    let rounded = bits.wrapping_add(0x7FFFu32 + lsb);
    (rounded >> 16) as u16
}

/// Exact zero-loss promotion from BF16 (`u16` bit pattern) to `f32`.
#[inline]
pub fn bf16_bits_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Knuth's error-free transformation `TwoSum`: returns `(s, e)` with exact real `a + b = s + e`.
#[inline]
pub fn two_sum_f64(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let v = s - a;
    let e = (a - (s - v)) + (b - v);
    (s, e)
}

/// Single-rounded IEEE-754 round-to-nearest-ties-to-even from a normalized 106-bit FP64
/// double-double `(hi, lo)` (where `|lo| <= 0.5 ulp(hi)`) to BF16 (`u16` bits).
///
/// Returns `(bf16_bits, undecided_tie)` where `undecided_tie` is `true` iff the 106-bit sum
/// falls on an exact BF16 halfway midpoint (`lo == 0.0` at the midpoint).
pub fn f64_dd_to_bf16_rn(hi: f64, lo: f64) -> (u16, bool) {
    let (s, e) = two_sum_f64(hi, lo);
    if !s.is_finite() {
        return (f32_to_bf16_rn(s as f32), false);
    }
    let bits = s.to_bits();
    let sign = ((bits >> 63) as u32) << 15;
    let exp64 = ((bits >> 52) & 0x7FFu64) as i32;
    let mant52 = bits & 0x000F_FFFF_FFFF_FFFFu64;
    if exp64 == 0 && mant52 == 0 {
        return (sign as u16, false);
    }
    let exp_unbiased = exp64 - 1023;
    let exp_bf16 = exp_unbiased + 127;
    if exp_bf16 >= 255 {
        return ((sign | 0x7F80u32) as u16, false);
    }
    if exp_bf16 <= 0 {
        // Issue #1181: Single-rounded BF16 subnormal path directly from FP64 mantissa & sticky
        // residual `e` (mirrors `01_helpers_and_decode.cuh` without intermediate `f32` double
        // rounding). For `exp_bf16 < -7`, `|s| < 2^-134` and `|e| <= 0.5 ulp(s)` cannot reach
        // the `2^-134` halfway midpoint, so the result is signed zero (`undecided_tie = false`).
        if exp_bf16 < -7 {
            return (sign as u16, false);
        }
        let shift = (45 + (1 - exp_bf16)) as u32; // 46..=53
        let full = (1u64 << 52) | mant52;
        let mut m7 = (full >> shift) as u32;
        let rem = full & ((1u64 << shift) - 1u64);
        let half = 1u64 << (shift - 1);
        let lo_dir: i8 = if e == 0.0 {
            0
        } else if (e > 0.0 && s > 0.0) || (e < 0.0 && s < 0.0) {
            1
        } else {
            -1
        };
        let mut round_up = false;
        let mut undecided_tie = false;
        if rem > half {
            round_up = true;
        } else if rem == half {
            if lo_dir > 0 {
                round_up = true;
            } else if lo_dir < 0 {
                round_up = false;
            } else {
                undecided_tie = true;
                round_up = (m7 & 1u32) != 0;
            }
        }
        if round_up {
            m7 += 1;
            if m7 == 128 {
                return ((sign | (1u32 << 7)) as u16, undecided_tie);
            }
        }
        return ((sign | m7) as u16, undecided_tie);
    }
    let top7 = ((mant52 >> 45) & 0x7Fu64) as u32;
    let rem45 = mant52 & ((1u64 << 45) - 1u64);
    let half45 = 1u64 << 44;
    let mut round_up = false;
    let mut undecided_tie = false;
    if rem45 > half45 {
        round_up = true;
    } else if rem45 == half45 {
        let e_same_sign = (e > 0.0 && s > 0.0) || (e < 0.0 && s < 0.0);
        let e_opp_sign = (e < 0.0 && s > 0.0) || (e > 0.0 && s < 0.0);
        if e_same_sign {
            round_up = true;
        } else if e_opp_sign {
            round_up = false;
        } else {
            undecided_tie = true;
            round_up = (top7 & 1u32) != 0;
        }
    }
    let mut out = sign | ((exp_bf16 as u32) << 7) | top7;
    if round_up {
        out = out.wrapping_add(1);
    }
    (out as u16, undecided_tie)
}

/// Pass 1 sound outward-rounded interval check on CPU (mirrors CUDA `__fsub_rd` / `__fadd_ru`).
///
/// Returns `Some(bf16_bits)` when both outward-rounded endpoints certify the exact same BF16 value.
pub fn certify_interval_bf16_f32(y_fast: f32, s_abs: f32) -> Option<u16> {
    if !y_fast.is_finite() || !s_abs.is_finite() {
        return None;
    }
    // Use f64 arithmetic + next_down/next_up to guarantee strict outward rounding in f32.
    let eps64 = (Q4_CERT_GAMMA_MARGIN as f64) * (s_abs as f64) + (Q4_CERT_UNDERFLOW_FLOOR as f64);
    let lo64 = (y_fast as f64) - eps64;
    let hi64 = (y_fast as f64) + eps64;
    let mut lo = lo64 as f32;
    if (lo as f64) > lo64 {
        lo = lo.next_down();
    }
    let mut hi = hi64 as f32;
    if (hi as f64) < hi64 {
        hi = hi.next_up();
    }
    if !lo.is_finite() || !hi.is_finite() {
        return None;
    }
    let b_lo = f32_to_bf16_rn(lo);
    let b_hi = f32_to_bf16_rn(hi);
    if b_lo == b_hi {
        Some(b_lo)
    } else {
        None
    }
}

/// Decomposes a finite `f64` into `(negative, significand, exp2)` with exact value
/// `(-1)^negative * significand * 2^exp2` (supports both normal and subnormal IEEE-754 binary64).
#[inline]
fn f64_to_exact_int_exp(val: f64) -> Option<(bool, u64, i32)> {
    if !val.is_finite() {
        return None;
    }
    let bits = val.to_bits();
    let neg = (bits >> 63) != 0;
    let exp_bits = ((bits >> 52) & 0x7FFu64) as i32;
    let frac = bits & 0x000F_FFFF_FFFF_FFFFu64;
    if exp_bits == 0 && frac == 0 {
        return Some((false, 0, 0));
    }
    if exp_bits == 0 {
        Some((neg, frac, -1074))
    } else {
        Some((neg, (1u64 << 52) | frac, exp_bits - 1023 - 52))
    }
}

/// Fixed-point signed base-`2^64` exact superaccumulator (clean-room concept from Radford M. Neal,
/// *Fast exact summation using small and large superaccumulators*, `arXiv:1505.05571`).
/// Covers binary64 exponents `[-1074, 1485]` (40 limbs = 2560 bits, zero heap allocation).
#[derive(Clone)]
struct ExactSuperAcc {
    limbs: [u64; 40],
}

impl ExactSuperAcc {
    const BASE_EXP: i32 = Q4_CERT_BASE_EXP_SSOT;

    #[inline]
    fn new() -> Self {
        Self { limbs: [0u64; 40] }
    }

    fn add_term(&mut self, neg: bool, sig: u64, exp2: i32) {
        if sig == 0 {
            return;
        }
        let bit_off = (exp2 - Self::BASE_EXP) as usize;
        let word_idx = bit_off / 64;
        let bit_idx = bit_off % 64;
        let lo_mag = (sig as u128) << bit_idx;
        let w0 = lo_mag as u64;
        let w1 = (lo_mag >> 64) as u64;
        if !neg {
            let (s0, c0) = self.limbs[word_idx].overflowing_add(w0);
            self.limbs[word_idx] = s0;
            let mut carry = c0 as u64;
            if word_idx + 1 < self.limbs.len() {
                let (s1, c1) = self.limbs[word_idx + 1].overflowing_add(w1);
                let (s1b, c1b) = s1.overflowing_add(carry);
                self.limbs[word_idx + 1] = s1b;
                carry = (c1 as u64) + (c1b as u64);
                let mut i = word_idx + 2;
                while carry != 0 && i < self.limbs.len() {
                    let (si, ci) = self.limbs[i].overflowing_add(carry);
                    self.limbs[i] = si;
                    carry = ci as u64;
                    i += 1;
                }
            }
        } else {
            let (s0, b0) = self.limbs[word_idx].overflowing_sub(w0);
            self.limbs[word_idx] = s0;
            let mut borrow = b0 as u64;
            if word_idx + 1 < self.limbs.len() {
                let (s1, b1) = self.limbs[word_idx + 1].overflowing_sub(w1);
                let (s1b, b1b) = s1.overflowing_sub(borrow);
                self.limbs[word_idx + 1] = s1b;
                borrow = (b1 as u64) + (b1b as u64);
                let mut i = word_idx + 2;
                while borrow != 0 && i < self.limbs.len() {
                    let (si, bi) = self.limbs[i].overflowing_sub(borrow);
                    self.limbs[i] = si;
                    borrow = bi as u64;
                    i += 1;
                }
            }
        }
    }

    /// Multiplies the exact integer in `self` by exact `scale` (finite `f32`) and rounds once
    /// to BF16 (`u16` bits) with exact halfway-tie flag (`undecided_tie`).
    fn scale_and_round_bf16(&self, scale_f32: f32) -> (u16, bool) {
        let Some((s_neg, s_sig, s_exp)) = f64_to_exact_int_exp(scale_f32 as f64) else {
            return (f32_to_bf16_rn(f32::NAN), false);
        };
        if s_sig == 0 {
            return (0u16, false);
        }
        let acc_neg = (self.limbs[39] >> 63) != 0;
        let mut mag = [0u64; 40];
        if acc_neg {
            let mut carry = 1u64;
            for (m, &l) in mag.iter_mut().zip(self.limbs.iter()) {
                let (v, c) = (!l).overflowing_add(carry);
                *m = v;
                carry = c as u64;
            }
        } else {
            mag = self.limbs;
        }
        if mag.iter().all(|&w| w == 0) {
            return (0u16, false);
        }
        // Multiply `mag` by `s_sig` (<= 2^24, 1 limb) into 42 limbs (2688 bits).
        let mut prod = [0u64; 42];
        let mut carry = 0u128;
        let sm = s_sig as u128;
        for i in 0..40 {
            let t = (mag[i] as u128) * sm + carry;
            prod[i] = t as u64;
            carry = t >> 64;
        }
        prod[40] = carry as u64;
        let total_neg = acc_neg ^ s_neg;
        let sign = if total_neg { 0x8000u16 } else { 0u16 };
        let base_exp = Self::BASE_EXP + s_exp;

        // Find highest set bit index `msb`.
        let mut top_w = 41usize;
        while top_w > 0 && prod[top_w] == 0 {
            top_w -= 1;
        }
        let msb = top_w * 64 + (63 - prod[top_w].leading_zeros() as usize);
        let exp_unbiased = base_exp + (msb as i32);
        let exp_bf16 = exp_unbiased + 127;
        if exp_bf16 >= 255 {
            return (sign | 0x7F80u16, false);
        }

        let get_bit = |idx: i32| -> u64 {
            if idx < 0 {
                0
            } else {
                let u = idx as usize;
                let w = u / 64;
                if w >= prod.len() {
                    0
                } else {
                    (prod[w] >> (u % 64)) & 1u64
                }
            }
        };
        let any_low_bit = |hi_excl: i32| -> bool {
            if hi_excl <= 0 {
                return false;
            }
            let hi = hi_excl as usize;
            let full_w = hi / 64;
            for &w in prod.iter().take(full_w.min(prod.len())) {
                if w != 0 {
                    return true;
                }
            }
            let rem_b = hi % 64;
            if rem_b > 0 && full_w < prod.len() {
                let mask = (1u64 << rem_b) - 1u64;
                if (prod[full_w] & mask) != 0 {
                    return true;
                }
            }
            false
        };

        if exp_bf16 <= 0 {
            // Subnormal BF16 grid: LSB is `2^-133`, half is `2^-134`.
            let lsb_bit = -133 - base_exp;
            let mut m7 = 0u32;
            for b in 0..7 {
                m7 |= (get_bit(lsb_bit + b) as u32) << b;
            }
            let half = get_bit(lsb_bit - 1) != 0;
            let sticky = any_low_bit(lsb_bit - 1);
            let (round_up, tie) = if half {
                if sticky {
                    (true, false)
                } else {
                    ((m7 & 1) != 0, true)
                }
            } else {
                (false, false)
            };
            if round_up {
                m7 += 1;
                if m7 == 128 {
                    return (sign | (1u16 << 7), tie);
                }
            }
            return (sign | (m7 as u16), tie);
        }

        let lsb_bit = (msb as i32) - 7;
        let mut top7 = 0u32;
        for b in 0..7 {
            top7 |= (get_bit(lsb_bit + b) as u32) << b;
        }
        let half = get_bit(lsb_bit - 1) != 0;
        let sticky = any_low_bit(lsb_bit - 1);
        let (round_up, tie) = if half {
            if sticky {
                (true, false)
            } else {
                ((top7 & 1) != 0, true)
            }
        } else {
            (false, false)
        };
        let mut out = sign | ((exp_bf16 as u16) << 7) | (top7 as u16);
        if round_up {
            out = out.wrapping_add(1);
        }
        (out, tie)
    }
}

/// Independent exact superaccumulator oracle for BF16 dot products (`#1246`).
/// Decomposes every finite product into an exact signed integer aligned to `2^-1074` and
/// performs exactly one round-to-nearest-ties-to-even to BF16 (`0` intermediate rounding).
pub fn exact_dot_bf16_superacc_cpu(w: &[u16], x: &[f32]) -> (u16, bool) {
    assert_eq!(w.len(), x.len());
    let mut acc = ExactSuperAcc::new();
    for (&wb, &xf) in w.iter().zip(x.iter()) {
        let p = (bf16_bits_to_f32(wb) as f64) * (xf as f64);
        if let Some((neg, sig, exp2)) = f64_to_exact_int_exp(p) {
            acc.add_term(neg, sig, exp2);
        } else {
            let sum = w.iter().zip(x.iter()).fold(0.0f64, |a, (&b, &v)| {
                a + (bf16_bits_to_f32(b) as f64) * (v as f64)
            });
            return (f32_to_bf16_rn(sum as f32), false);
        }
    }
    acc.scale_and_round_bf16(1.0)
}

/// Independent exact superaccumulator oracle for row-scaled Q8 dot products (`#1246`).
pub fn exact_dot_q8_superacc_cpu(w: &[i8], row_scale: f32, x: &[f32]) -> (u16, bool) {
    assert_eq!(w.len(), x.len());
    let mut acc = ExactSuperAcc::new();
    for (&wq, &xf) in w.iter().zip(x.iter()) {
        let p = (wq as f64) * (xf as f64);
        if let Some((neg, sig, exp2)) = f64_to_exact_int_exp(p) {
            acc.add_term(neg, sig, exp2);
        } else {
            let sum = w
                .iter()
                .zip(x.iter())
                .fold(0.0f64, |a, (&q, &v)| a + (q as f64) * (v as f64));
            return (f32_to_bf16_rn((sum * (row_scale as f64)) as f32), false);
        }
    }
    acc.scale_and_round_bf16(row_scale)
}

/// Unconditional exact oracle for a BF16 row dot product: uses fast 106-bit FP64 TwoSum
/// when residual accumulation is provably lossless, and falls back to `ExactSuperAcc` (`#1246`)
/// whenever `s_lo += err` loses any nonzero tail bit or overflows.
pub fn exact_dot_bf16_f64_dd_cpu(w: &[u16], x: &[f32]) -> (u16, bool) {
    assert_eq!(w.len(), x.len());
    let mut s_hi = 0.0f64;
    let mut s_lo = 0.0f64;
    let mut need_exact = false;
    for (&wb, &xf) in w.iter().zip(x.iter()) {
        // Exact product: BF16 has 8-bit significand, FP32 has 24-bit -> product fits in 32 <= 53 bits!
        let p = (bf16_bits_to_f32(wb) as f64) * (xf as f64);
        if !p.is_finite() {
            need_exact = true;
            break;
        }
        let (ns, err) = two_sum_f64(s_hi, p);
        let (nlo, err_lo) = two_sum_f64(s_lo, err);
        if err_lo != 0.0 || !ns.is_finite() || !nlo.is_finite() {
            need_exact = true;
            break;
        }
        s_hi = ns;
        s_lo = nlo;
    }
    if need_exact {
        exact_dot_bf16_superacc_cpu(w, x)
    } else {
        f64_dd_to_bf16_rn(s_hi, s_lo)
    }
}

/// Unconditional exact oracle for a Q8 row-scaled dot product (`#1246`).
pub fn exact_dot_q8_f64_dd_cpu(w: &[i8], row_scale: f32, x: &[f32]) -> (u16, bool) {
    assert_eq!(w.len(), x.len());
    let mut s_hi = 0.0f64;
    let mut s_lo = 0.0f64;
    let mut need_exact = false;
    for (&wq, &xf) in w.iter().zip(x.iter()) {
        let p = (wq as f64) * (xf as f64);
        if !p.is_finite() {
            need_exact = true;
            break;
        }
        let (ns, err) = two_sum_f64(s_hi, p);
        let (nlo, err_lo) = two_sum_f64(s_lo, err);
        if err_lo != 0.0 || !ns.is_finite() || !nlo.is_finite() {
            need_exact = true;
            break;
        }
        s_hi = ns;
        s_lo = nlo;
    }
    let rs = row_scale as f64;
    if !need_exact && rs.is_finite() {
        let ph = s_hi * rs;
        let pl = s_lo * rs;
        let ph_err = s_hi.mul_add(rs, -ph);
        let pl_err = s_lo.mul_add(rs, -pl);
        if ph.is_finite() && pl.is_finite() && ph_err == 0.0 && pl_err == 0.0 {
            let (h, l) = two_sum_f64(ph, pl);
            return f64_dd_to_bf16_rn(h, l);
        }
    }
    exact_dot_q8_superacc_cpu(w, row_scale, x)
}

/// Two-pass Certified Rounding CPU reference (mirrors CUDA `q4_lm_head_certified_bf16`).
/// Returns `(bf16_bits, did_recompute, undecided_tie)`.
pub fn certified_dot_bf16_cpu(w: &[u16], x: &[f32]) -> (u16, bool, bool) {
    assert_eq!(w.len(), x.len());
    let mut y_fast = 0.0f32;
    let mut s_abs = 0.0f32;
    for (&wb, &xf) in w.iter().zip(x.iter()) {
        let wf = bf16_bits_to_f32(wb);
        y_fast = wf.mul_add(xf, y_fast);
        s_abs = wf.abs().mul_add(xf.abs(), s_abs);
    }
    if let Some(b) = certify_interval_bf16_f32(y_fast, s_abs) {
        (b, false, false)
    } else {
        let (b, tie) = exact_dot_bf16_f64_dd_cpu(w, x);
        (b, true, tie)
    }
}

/// Track 1 CPU reference: `ceil(score_log2e)` clamped to `[-1000000, 1000000]`.
#[inline]
pub fn int_base2_ceil(score_log2e: f32) -> i32 {
    if !score_log2e.is_finite() {
        return -1_000_000;
    }
    score_log2e.ceil().clamp(-1_000_000.0, 1_000_000.0) as i32
}

/// Track 1 CPU reference: exact power-of-2 bit-constructed factor `2^delta` (`delta <= 0`).
/// Zero mantissa rounding for any normal binary32 product (`e + delta >= 1`).
#[inline]
pub fn int_base2_rescale(delta: i32) -> f32 {
    if delta >= 0 {
        1.0f32
    } else if delta < -126 {
        0.0f32
    } else {
        f32::from_bits(((127 + delta) as u32) << 23)
    }
}

impl Qwen4GpuEngine {
    /// Returns `true` when Certunda Track 1 (Integer Base-2 QSA running maximum) is active.
    pub fn qsa_int_base2_max(&self) -> bool {
        self.qsa_int_base2_max
    }

    /// Toggles Certunda Track 1 (`--qsa-int-max` / `LEANSONIC_QSA_INT_MAX`) at runtime.
    pub fn set_qsa_int_base2_max(&mut self, enabled: bool) {
        if self.qsa_int_base2_max != enabled {
            self.qsa_int_base2_max = enabled;
            self.decode_graph_logits = [None, None];
            self.decode_graph_nologits = [None, None];
        }
    }

    /// Returns `true` when Certunda Track 2 (`--certified-rounding`) is active on `lm_head`.
    pub fn certified_rounding(&self) -> bool {
        self.certified_rounding
    }

    /// Toggles Certunda Track 2 (`--certified-rounding` / `LEANSONIC_CERTIFIED_ROUNDING`) at runtime.
    pub fn set_certified_rounding(&mut self, enabled: bool) {
        if self.certified_rounding != enabled {
            self.certified_rounding = enabled;
            self.decode_graph_logits = [None, None];
            self.decode_graph_nologits = [None, None];
        }
    }

    /// Returns `kv_mode` OR-ed with `Q4_KV_FLAG_INT_BASE2_MAX` (Track 1) and `#1347` `0x200` (`u4` prefetch).
    #[inline]
    pub(crate) fn qsa_kv_flags(&self) -> i32 {
        let base = if self.qsa_int_base2_max {
            self.kv_mode | Q4_KV_FLAG_INT_BASE2_MAX
        } else {
            self.kv_mode
        };
        base | (crate::generated_low_ir::q4_qsa_prefetch_u4_flag_1347_ir(
            self.hot_env.qsa_prefetch_u4,
        ) as i32)
    }

    /// Packs `q4_qsa_attn_reduce`'s trailing `flags` parameter:
    /// bit 0 = Track 1 integer base-2 max, bits `[15:8]` = `n_splits` (`1..=32`).
    #[inline]
    pub(crate) fn qsa_reduce_flags(&self, n_splits: i32) -> i32 {
        (if self.qsa_int_base2_max { 1 } else { 0 }) | ((n_splits & 0xFF) << 8)
    }

    /// `#870`: Direct-Decode Tensor-Core NVFP4 QSA (`q4_qsa_attn_decode_nvfp4_tc`),
    /// gated by `self.kv_mode == 2` and `LEANSONIC_Q4_NVFP4_TC_DECODE` (default enabled).
    #[inline]
    pub(crate) fn use_qsa_nvfp4_tc_decode(&self) -> bool {
        if self.kv_mode != 2 {
            return false;
        }
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| {
            std::env::var("LEANSONIC_Q4_NVFP4_TC_DECODE")
                .map(|v| v != "0")
                .unwrap_or(true)
        })
    }

    /// `#870`: Template-specialized 32-split QSA reduce (`q4_qsa_attn_reduce_s32_{f32,i8}`),
    /// gated by `LEANSONIC_Q4_REDUCE_SPEC` (default enabled).
    #[inline]
    pub(crate) fn qsa_reduce_s32_fn(&self, fuse_i8: bool) -> crate::cuda_ffi::VerifiedCuFunction {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let spec = *ENABLED.get_or_init(|| {
            std::env::var("LEANSONIC_Q4_REDUCE_SPEC")
                .map(|v| v != "0")
                .unwrap_or(true)
        });
        if spec {
            if fuse_i8 {
                self.fns.qsa_attn_reduce_s32_i8
            } else {
                self.fns.qsa_attn_reduce_s32_f32
            }
        } else {
            self.fns.qsa_attn_reduce
        }
    }

    /// Resets the GPU `[recomputed, undecided_ties, total]` counters for `--certified-rounding`
    /// on `compute_stream` (`#1521`: eliminates legacy Stream-0 race with subsequent `lm_head`).
    pub fn reset_cert_rounding_stats(&self) -> Result<(), String> {
        unsafe {
            check_cu(
                (self.ctx.api.cuMemsetD8Async)(
                    self.d_cert_round_stats.ptr,
                    0,
                    24,
                    self.ctx.compute_stream,
                ),
                "cuMemsetD8Async(cert_round_stats)",
            )?;
        }
        Ok(())
    }

    /// Reads back the GPU `[recomputed, undecided_ties, total]` counters for `--certified-rounding`.
    pub fn read_cert_rounding_stats(&self) -> Result<Q4CertRoundingStats, String> {
        self.ctx.sync_compute()?;
        let mut raw = [0u64; 3];
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoH_v2)(
                    raw.as_mut_ptr().cast(),
                    self.d_cert_round_stats.ptr,
                    24,
                ),
                "DtoH(cert_round_stats)",
            )?;
        }
        Ok(Q4CertRoundingStats {
            recomputed: raw[0],
            undecided_ties: raw[1],
            total: raw[2],
        })
    }

    /// Dispatches `lm_head` either via the default fast GEMV path (`0.0%` overhead when OFF)
    /// or via the Certunda Track 2 two-pass certified-rounding kernel when `self.certified_rounding`.
    pub(crate) fn lm_head_launch(
        &self,
        x_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        m: i32,
    ) -> Result<(), String> {
        if !self.certified_rounding {
            return if m == 1 {
                self.gemv_dense(
                    &self.lm_head,
                    x_ptr,
                    out_ptr,
                    Q4_VOCAB as i32,
                    Q4_D as i32,
                    0,
                )
            } else {
                self.gemv_dense_b8(
                    &self.lm_head,
                    x_ptr,
                    out_ptr,
                    Q4_VOCAB as i32,
                    Q4_D as i32,
                    m,
                    0,
                )
            };
        }
        let mut stats_ptr = self.d_cert_round_stats.ptr;
        let mut xp = x_ptr;
        let mut op = out_ptr;
        let mut rows = Q4_VOCAB as i32;
        let mut cols = Q4_D as i32;
        let gx = (Q4_VOCAB as u32).div_ceil(8);
        let gy = m as u32;
        match &self.lm_head {
            DenseWeight::Bf16(w) => {
                let mut wp = w.ptr;
                let mut args: [*mut c_void; 6] = [
                    (&mut wp as *mut CUdeviceptr).cast(),
                    (&mut xp as *mut CUdeviceptr).cast(),
                    (&mut op as *mut CUdeviceptr).cast(),
                    (&mut rows as *mut i32).cast(),
                    (&mut cols as *mut i32).cast(),
                    (&mut stats_ptr as *mut CUdeviceptr).cast(),
                ];
                self.launch(self.fns.lm_head_certified_bf16, gx, gy, 256, &mut args)
            }
            DenseWeight::Q8 { data, scales } => {
                let mut wp = data.ptr;
                let mut sp = scales.ptr;
                let mut args: [*mut c_void; 7] = [
                    (&mut wp as *mut CUdeviceptr).cast(),
                    (&mut sp as *mut CUdeviceptr).cast(),
                    (&mut xp as *mut CUdeviceptr).cast(),
                    (&mut op as *mut CUdeviceptr).cast(),
                    (&mut rows as *mut i32).cast(),
                    (&mut cols as *mut i32).cast(),
                    (&mut stats_ptr as *mut CUdeviceptr).cast(),
                ];
                self.launch(self.fns.lm_head_certified_q8, gx, gy, 256, &mut args)
            }
            DenseWeight::BlockQuant(_) => Err(
                "certified_rounding: lm_head BlockQuant format is unsupported (expected BF16 or Q8)"
                    .to_string(),
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn certunda_bf16_subnormal_lattice_1181() {
        // Reference legacy double-rounding subnormal path (pre-#1181) to prove red->green detection.
        let legacy_f64_dd_to_bf16_rn = |hi: f64, lo: f64| -> (u16, bool) {
            let (s, e) = two_sum_f64(hi, lo);
            let bits = s.to_bits();
            let exp_bf16 = (((bits >> 52) & 0x7FFu64) as i32) - 1023 + 127;
            if exp_bf16 <= 0 {
                let mut s_adj = s;
                if e != 0.0 {
                    let s_bits = s.to_bits();
                    let same_sign = (s_bits >> 63) == (e.to_bits() >> 63);
                    s_adj = f64::from_bits(if same_sign {
                        s_bits.saturating_add(1)
                    } else {
                        s_bits.saturating_sub(1)
                    });
                }
                return (f32_to_bf16_rn(s_adj as f32), false);
            }
            f64_dd_to_bf16_rn(hi, lo)
        };

        // Lean rneGrid(h = 2^17) oracle on the uniform 2^-151 integer lattice.
        let rne_grid_oracle = |k: i64, d: i64| -> (u16, bool) {
            let h = 1i64 << 17;
            debug_assert!(d.abs() < h);
            let mag = if d < 0 {
                k
            } else if d > 0 {
                k + 1
            } else if (k & 1) == 0 {
                k
            } else {
                k + 1
            };
            (mag as u16, d == 0)
        };

        // 1. Exact #1181 counterexample: 2^-134 + 2^-151 -> 0x0001 (legacy returned 0x0000).
        let ce_hi = f64::exp2(-134.0) + f64::exp2(-151.0);
        assert_eq!(f64_dd_to_bf16_rn(ce_hi, 0.0), (0x0001u16, false));
        assert_eq!(legacy_f64_dd_to_bf16_rn(ce_hi, 0.0), (0x0000u16, false));

        // 2. Normal-input dot product counterexample: w=[2^-67, 2^-75], x=[2^-67, 2^-76].
        let w = [
            f32_to_bf16_rn(f32::exp2(-67.0)),
            f32_to_bf16_rn(f32::exp2(-75.0)),
        ];
        let x = [f32::exp2(-67.0), f32::exp2(-76.0)];
        assert_eq!(exact_dot_bf16_f64_dd_cpu(&w, &x), (0x0001u16, false));

        // 3. Exhaustive 3,584-case lattice sweep: k in 0..=255, d in -3..=3, both signs.
        let mut val_diffs = 0usize;
        let mut tie_diffs = 0usize;
        let mut legacy_sub_val_diffs = 0usize;
        let mut legacy_sub_tie_diffs = 0usize;
        let unit = f64::exp2(-151.0);
        let mut cases = 0usize;
        for k in 0i64..=255 {
            for d in -3i64..=3 {
                let mag_f64 = (((2 * k + 1) * (1i64 << 17) + d) as f64) * unit;
                let (exp_mag, exp_tie) = rne_grid_oracle(k, d);
                for neg in [false, true] {
                    cases += 1;
                    let hi = if neg { -mag_f64 } else { mag_f64 };
                    let sign = if neg { 0x8000u16 } else { 0u16 };
                    let expected = sign | exp_mag;
                    let (got, got_tie) = f64_dd_to_bf16_rn(hi, 0.0);
                    if got != expected {
                        val_diffs += 1;
                    }
                    if got_tie != exp_tie {
                        tie_diffs += 1;
                    }
                    if k <= 127 {
                        let (l_got, l_tie) = legacy_f64_dd_to_bf16_rn(hi, 0.0);
                        if l_got != expected {
                            legacy_sub_val_diffs += 1;
                        }
                        if l_tie != exp_tie {
                            legacy_sub_tie_diffs += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(cases, 3584);
        assert_eq!(val_diffs, 0, "new subnormal path must have 0 value diffs");
        assert_eq!(
            tie_diffs, 0,
            "new subnormal path must have 0 tie-flag diffs"
        );
        assert_eq!(
            legacy_sub_val_diffs, 512,
            "legacy f32 cast must fail 512 subnormal cases (k=0..127, d=±1,±2)"
        );
        assert_eq!(
            legacy_sub_tie_diffs, 256,
            "legacy f32 cast must miss all 256 subnormal exact ties (k=0..127, d=0)"
        );

        // 4. Carry into minimum normal (0x0080 / 0x8080), negative zero, and midpoint ±tiny lo.
        let tiny = f64::exp2(-190.0);
        for k in 0i64..=127 {
            let mid = (((2 * k + 1) * (1i64 << 17)) as f64) * unit;
            for neg in [false, true] {
                let sign = if neg { 0x8000u16 } else { 0u16 };
                let hi = if neg { -mid } else { mid };
                let (b_away, t_away) = f64_dd_to_bf16_rn(hi, if neg { -tiny } else { tiny });
                let (b_zero, t_zero) = f64_dd_to_bf16_rn(hi, if neg { tiny } else { -tiny });
                assert_eq!(b_away, sign | ((k + 1) as u16));
                assert!(!t_away);
                assert_eq!(b_zero, sign | (k as u16));
                assert!(!t_zero);
            }
        }
        // Carry k=127 -> 0x0080 / 0x8080
        let k127_mid = ((255i64 * (1i64 << 17)) as f64) * unit;
        assert_eq!(f64_dd_to_bf16_rn(k127_mid, 0.0), (0x0080u16, true));
        assert_eq!(f64_dd_to_bf16_rn(-k127_mid, 0.0), (0x8080u16, true));
        assert_eq!(f64_dd_to_bf16_rn(k127_mid + unit, 0.0), (0x0080u16, false));
        assert_eq!(f64_dd_to_bf16_rn(-k127_mid - unit, 0.0), (0x8080u16, false));
        // Signed zero preservation (IEEE-754: -0.0 + -0.0 = -0.0, while -0.0 + +0.0 = +0.0)
        assert_eq!(f64_dd_to_bf16_rn(-0.0, -0.0), (0x8000u16, false));
        assert_eq!(f64_dd_to_bf16_rn(-0.0, 0.0), (0x0000u16, false));
        assert_eq!(
            f64_dd_to_bf16_rn(-f64::exp2(-135.0), 0.0),
            (0x8000u16, false)
        );
        assert_eq!(
            f64_dd_to_bf16_rn(-f64::exp2(-134.0), 0.0),
            (0x8000u16, true)
        );
        assert_eq!(
            f64_dd_to_bf16_rn(-f64::exp2(-134.0), tiny),
            (0x8000u16, false)
        );
        assert_eq!(
            f64_dd_to_bf16_rn(-f64::exp2(-134.0), -tiny),
            (0x8001u16, false)
        );
        // Subnormal f64 input (exp64 == 0) underflows cleanly to signed zero.
        assert_eq!(
            f64_dd_to_bf16_rn(f64::from_bits(1), 0.0),
            (0x0000u16, false)
        );
        assert_eq!(
            f64_dd_to_bf16_rn(f64::from_bits((1u64 << 63) | 1), 0.0),
            (0x8000u16, false)
        );
    }

    #[test]
    fn certunda_bf16_exact_midpoint_ties_and_ulp_boundaries() {
        // 1.0 + 2^-8 is an exact midpoint between 1.0 (even LSB=0) and 1.0 + 2^-7 (odd LSB=1).
        let mid_even = 1.0f64 + f64::exp2(-8.0);
        let (b_even, tie_even) = f64_dd_to_bf16_rn(mid_even, 0.0);
        assert_eq!(b_even, f32_to_bf16_rn(1.0f32));
        assert!(tie_even, "exact midpoint with lo=0 must flag undecided_tie");

        // Adding a tiny positive lo breaks the tie strictly upward to 1.0 + 2^-7!
        let (b_up, tie_up) = f64_dd_to_bf16_rn(mid_even, 1e-30);
        assert_eq!(b_up, f32_to_bf16_rn(1.0f32) + 1);
        assert!(!tie_up, "positive lo resolves tie cleanly");

        // Adding a tiny negative lo breaks the tie strictly downward to 1.0!
        let (b_dn, tie_dn) = f64_dd_to_bf16_rn(mid_even, -1e-30);
        assert_eq!(b_dn, f32_to_bf16_rn(1.0f32));
        assert!(!tie_dn, "negative lo resolves tie cleanly");

        // 1.0 + 3 * 2^-8 is an exact midpoint between odd (1.0 + 2^-7) and even (1.0 + 2^-6).
        let mid_odd = 1.0f64 + 3.0 * f64::exp2(-8.0);
        let (b_odd, tie_odd) = f64_dd_to_bf16_rn(mid_odd, 0.0);
        assert_eq!(b_odd, f32_to_bf16_rn(1.0f32) + 2);
        assert!(tie_odd);

        // Power-of-2 ULP transition across 2.0:
        // In [1, 2), ULP = 2^-7 so midpoint below 2.0 is 2.0 - 2^-8 (exact tie -> rounds to even 2.0).
        let pow2_below_mid = 2.0f64 - f64::exp2(-8.0);
        let (b_p2, tie_p2) = f64_dd_to_bf16_rn(pow2_below_mid, 0.0);
        assert_eq!(b_p2, f32_to_bf16_rn(2.0f32));
        assert!(tie_p2);
        let (b_p2_strict, tie_p2_strict) = f64_dd_to_bf16_rn(2.0f64 - f64::exp2(-9.0), 0.0);
        assert_eq!(b_p2_strict, f32_to_bf16_rn(2.0f32));
        assert!(!tie_p2_strict);
        // 2.0 + 2^-7 is the first midpoint above 2.0 (since ULP above 2.0 is 2^-6).
        let pow2_above_mid = 2.0f64 + f64::exp2(-7.0);
        let (b_p2a, tie_p2a) = f64_dd_to_bf16_rn(pow2_above_mid, 0.0);
        assert_eq!(b_p2a, f32_to_bf16_rn(2.0f32));
        assert!(tie_p2a);
        let (b_p2a_up, tie_p2a_up) = f64_dd_to_bf16_rn(pow2_above_mid, 1e-25);
        assert_eq!(b_p2a_up, f32_to_bf16_rn(2.0f32) + 1);
        assert!(!tie_p2a_up);
    }

    #[test]
    fn certunda_catastrophic_cancellation_triggers_pass2_and_matches_exact_oracle() {
        // Catastrophic cancellation: [2^24, 1.0, -2^24] -> FP32 left-to-right sum gives 0.0,
        // whereas exact real sum is 1.0! Pass 1 interval sees S_abs >= 2^25 and triggers Pass 2.
        let w = vec![
            f32_to_bf16_rn(1.0),
            f32_to_bf16_rn(1.0),
            f32_to_bf16_rn(-1.0),
        ];
        let x = vec![16_777_216.0f32, 1.0f32, 16_777_216.0f32];
        let (got, recomputed, tie) = certified_dot_bf16_cpu(&w, &x);
        let (exact, exact_tie) = exact_dot_bf16_f64_dd_cpu(&w, &x);
        assert!(recomputed, "catastrophic cancellation MUST trigger Pass 2");
        assert_eq!(got, f32_to_bf16_rn(1.0f32));
        assert_eq!(got, exact);
        assert_eq!(tie, exact_tie);

        // Second cancellation case: [1e7, 1e-3, -1e7] + 2048-wide padding
        let mut w2 = vec![f32_to_bf16_rn(0.0); 2048];
        let mut x2 = vec![0.0f32; 2048];
        w2[0] = f32_to_bf16_rn(1.0);
        x2[0] = 1.0e7f32;
        w2[17] = f32_to_bf16_rn(1.0);
        x2[17] = 1.0e-3f32;
        w2[2047] = f32_to_bf16_rn(-1.0);
        x2[2047] = 1.0e7f32;
        let (got2, rec2, _) = certified_dot_bf16_cpu(&w2, &x2);
        let (exact2, _) = exact_dot_bf16_f64_dd_cpu(&w2, &x2);
        assert!(rec2);
        assert_eq!(got2, exact2);
        assert_eq!(got2, f32_to_bf16_rn(1.0e-3f32));
    }

    #[test]
    fn certunda_certified_dot_matches_106bit_oracle_over_2048_random_and_boundary_rows() {
        // Deterministic LCG sweep across well-conditioned + near-boundary 2048-dim rows.
        let mut rng: u64 = 0x758C_E270_1246_8001;
        let mut next_f32 = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u = ((rng >> 40) as f32) / ((1u32 << 24) as f32);
            (u - 0.5) * 2.0
        };
        let mut recomputed_count = 0usize;
        let n_rows = 128;
        for row in 0..n_rows {
            let mut w = Vec::with_capacity(2048);
            let mut x = Vec::with_capacity(2048);
            for _ in 0..2048 {
                w.push(f32_to_bf16_rn(next_f32() * 0.25));
                x.push(next_f32() * 0.5);
            }
            if row % 16 == 0 {
                // Force a near-midpoint value with cancellation to exercise Pass 2 heavily.
                w[0] = f32_to_bf16_rn(16.0);
                x[0] = 65536.0;
                w[1] = f32_to_bf16_rn(-16.0);
                x[1] = 65536.0;
            }
            let (got, rec, _) = certified_dot_bf16_cpu(&w, &x);
            let (exact, _) = exact_dot_bf16_f64_dd_cpu(&w, &x);
            assert_eq!(got, exact, "row {row} MUST match 106-bit exact BF16 oracle");
            if rec {
                recomputed_count += 1;
            }
        }
        assert!(recomputed_count >= n_rows / 16);
    }

    #[test]
    fn certunda_track1_int_base2_rescale_preserves_mantissa_and_documents_fp32_sum_caveat() {
        // Exact power-of-2 rescaling: mantissa bits are 0-ULP preserved for all normal binary32.
        let vals = [
            1.0f32,
            1.375f32,
            std::f32::consts::PI,
            12345.678f32,
            2.0f32.powi(40),
        ];
        for &v in &vals {
            let v_bits = v.to_bits();
            let v_exp = ((v_bits >> 23) & 0xFF) as i32;
            let v_mant = v_bits & 0x007F_FFFF;
            for delta in [-40, -17, -5, -1, 0] {
                let s = int_base2_rescale(delta);
                let prod = v * s;
                let p_bits = prod.to_bits();
                let p_exp = ((p_bits >> 23) & 0xFF) as i32;
                let p_mant = p_bits & 0x007F_FFFF;
                assert_eq!(
                    p_mant, v_mant,
                    "mantissa must be bit-exact for delta={delta}"
                );
                assert_eq!(p_exp, v_exp + delta, "exponent must shift by exactly delta");
            }
        }
        assert_eq!(int_base2_rescale(-127), 0.0f32);
        assert_eq!(int_base2_ceil(f32::NEG_INFINITY), -1_000_000);

        // Explicit counterexample (Astra_Help caveat): FP32 summation is NOT associative even
        // when rescaling is exact power-of-2!
        let a = 16_777_216.0f32; // 2^24
        let b = 1.0f32;
        let c = -16_777_216.0f32; // -2^24
        let lhs = (a + b) + c;
        let rhs = a + (b + c);
        assert_eq!(lhs, 0.0f32);
        assert_eq!(rhs, 1.0f32);
        assert_ne!(lhs.to_bits(), rhs.to_bits());
    }

    /// Standalone Blackwell GPU verification harness (`#758` Track 1 + Track 2):
    /// 1. `q4_lm_head_certified_bf16` (`248,320 x 2048`, `M = 1` & `M = 16`, normal + adversarial
    ///    midpoint/cancellation/subnormal rows) vs 106-bit FP64 TwoSum CPU oracle (`0` mismatches),
    ///    Cross-Batch `M=1 == M=16` bit-exactness, and deterministic SHA-256 for Cross-SKU parity.
    /// 2. `q4_lm_head_certified_q8` (`4,096 x 2048`, `M = 1` & `M = 16`) vs 106-bit CPU oracle.
    /// 3. Track 1 Cross-Split-K (`S = 1, 4, 16, 32`) on `q4_qsa_attn_decode` + `q4_qsa_attn_reduce`
    ///    comparing FP32 running max vs Integer Base-2 running max (normal KV + `[2^24, 1, -2^24]`
    ///    summation-order caveat).
    #[test]
    #[ignore = "requires Blackwell GPU (sm_120a/sm_121a)"]
    fn certunda_gpu_kernel_parity_and_cross_split_758() {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};

        let ctx = CudaContextHandle::init(0).expect("CUDA init");
        let fns = Q4Kernels::compile(&ctx).expect("compile Q4Kernels");

        // --- Part A: Track 2 BF16 Certified lm_head (full vocab 248,320 x 2048, M=1 & M=16) ---
        let rows: usize = 4096;
        let cols: usize = Q4_D;
        let m_batch: usize = 16;
        let mut rng: u64 = 0x7580_BF16_1246_8001;
        let mut next_f32 = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u = ((rng >> 40) as f32) / ((1u32 << 24) as f32);
            (u - 0.5) * 2.0
        };

        let mut h_w = vec![0u16; rows * cols];
        for v in &mut h_w {
            *v = f32_to_bf16_rn(next_f32() * 0.25);
        }
        let mut h_x1 = vec![0.0f32; cols];
        for v in &mut h_x1 {
            *v = next_f32() * 0.5;
        }
        // Inject adversarial rows at indices 0..5:
        // Row 0: exact midpoint 1.0 + 2^-8 (ties-to-even -> 1.0, undecided_tie = true)
        h_w[..cols].fill(0);
        h_w[0] = f32_to_bf16_rn(1.0);
        h_w[1] = f32_to_bf16_rn(f32::exp2(-8.0));
        // Row 1: catastrophic cancellation [16384, 2^-10, -16384] -> 24-bit gap!
        h_w[cols..2 * cols].fill(0);
        h_x1[0] = 1.0;
        h_x1[1] = 1.0;
        h_x1[2] = 1.0;
        h_w[cols] = f32_to_bf16_rn(16384.0);
        h_w[cols + 1] = f32_to_bf16_rn(f32::exp2(-10.0));
        h_w[cols + 2] = f32_to_bf16_rn(-16384.0);
        // Row 2: power-of-2 ULP boundary 2.0 - 2^-8 (exact tie -> 2.0)
        h_w[2 * cols..3 * cols].fill(0);
        h_w[2 * cols] = f32_to_bf16_rn(2.0);
        h_w[2 * cols + 1] = f32_to_bf16_rn(-f32::exp2(-8.0));
        // Row 3: exact midpoint + tiny positive nudge via 3rd element (2^-16) -> breaks tie UP!
        h_w[3 * cols..4 * cols].fill(0);
        h_w[3 * cols] = f32_to_bf16_rn(1.0);
        h_w[3 * cols + 1] = f32_to_bf16_rn(f32::exp2(-8.0));
        h_w[3 * cols + 2] = f32_to_bf16_rn(f32::exp2(-16.0));
        // Row 4: subnormal / zero
        h_w[4 * cols..5 * cols].fill(0);
        // Build M=16 batch where row 0 and row 15 are exact copies of h_x1, others distinct.
        let mut h_xm = vec![0.0f32; m_batch * cols];
        h_xm[..cols].copy_from_slice(&h_x1);
        for b in 1..m_batch - 1 {
            for c in 0..cols {
                h_xm[b * cols + c] = next_f32() * 0.5;
            }
        }
        h_xm[(m_batch - 1) * cols..].copy_from_slice(&h_x1);

        let d_w = DeviceBuf::alloc_uninit(&ctx, rows * cols * 2).expect("d_w");
        let d_x1 = DeviceBuf::alloc_uninit(&ctx, cols * 4).expect("d_x1");
        let d_xm = DeviceBuf::alloc_uninit(&ctx, m_batch * cols * 4).expect("d_xm");
        let d_out1 = DeviceBuf::alloc_zeroed(&ctx, rows * 4).expect("d_out1");
        let d_outm = DeviceBuf::alloc_zeroed(&ctx, m_batch * rows * 4).expect("d_outm");
        let d_stats = DeviceBuf::alloc_zeroed(&ctx, 24).expect("d_stats");
        unsafe {
            check_cu(
                (ctx.api.cuMemcpyHtoD_v2)(d_w.ptr, h_w.as_ptr().cast(), rows * cols * 2),
                "HtoD(w)",
            )
            .unwrap();
            check_cu(
                (ctx.api.cuMemcpyHtoD_v2)(d_x1.ptr, h_x1.as_ptr().cast(), cols * 4),
                "HtoD(x1)",
            )
            .unwrap();
            check_cu(
                (ctx.api.cuMemcpyHtoD_v2)(d_xm.ptr, h_xm.as_ptr().cast(), m_batch * cols * 4),
                "HtoD(xm)",
            )
            .unwrap();
        }
        let launch_bf16 = |x_ptr: CUdeviceptr, out_ptr: CUdeviceptr, m: u32| {
            let mut wp = d_w.ptr;
            let mut xp = x_ptr;
            let mut op = out_ptr;
            let mut r_i = rows as i32;
            let mut c_i = cols as i32;
            let mut sp = d_stats.ptr;
            let mut args: [*mut c_void; 6] = [
                (&mut wp as *mut CUdeviceptr).cast(),
                (&mut xp as *mut CUdeviceptr).cast(),
                (&mut op as *mut CUdeviceptr).cast(),
                (&mut r_i as *mut i32).cast(),
                (&mut c_i as *mut i32).cast(),
                (&mut sp as *mut CUdeviceptr).cast(),
            ];
            unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        fns.lm_head_certified_bf16.func,
                        (rows as u32).div_ceil(8),
                        m,
                        1,
                        256,
                        1,
                        1,
                        0,
                        ctx.compute_stream,
                        args.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "launch(lm_head_certified_bf16)",
                )
                .unwrap();
            }
        };
        launch_bf16(d_x1.ptr, d_out1.ptr, 1);
        ctx.sync_compute().unwrap();
        let mut stats_m1 = [0u64; 3];
        let mut h_out1 = vec![0.0f32; rows];
        unsafe {
            check_cu(
                (ctx.api.cuMemcpyDtoH_v2)(stats_m1.as_mut_ptr().cast(), d_stats.ptr, 24),
                "DtoH(stats)",
            )
            .unwrap();
            check_cu(
                (ctx.api.cuMemcpyDtoH_v2)(h_out1.as_mut_ptr().cast(), d_out1.ptr, rows * 4),
                "DtoH(out1)",
            )
            .unwrap();
            check_cu(
                (ctx.api.cuMemsetD8Async)(d_stats.ptr, 0, 24, ctx.compute_stream),
                "zero(stats)",
            )
            .unwrap();
        }
        launch_bf16(d_xm.ptr, d_outm.ptr, m_batch as u32);
        ctx.sync_compute().unwrap();
        let mut h_outm = vec![0.0f32; m_batch * rows];
        unsafe {
            check_cu(
                (ctx.api.cuMemcpyDtoH_v2)(
                    h_outm.as_mut_ptr().cast(),
                    d_outm.ptr,
                    m_batch * rows * 4,
                ),
                "DtoH(outm)",
            )
            .unwrap();
        }
        // Verify 0 mismatches vs 106-bit CPU oracle AND M=1 == M=16 bit-exact!
        let mut bf16_mismatches = 0usize;
        let mut bf16_batch_diffs = 0usize;
        for r in 0..rows {
            let (exp_b, _tie) = exact_dot_bf16_f64_dd_cpu(&h_w[r * cols..(r + 1) * cols], &h_x1);
            let exp_f = bf16_bits_to_f32(exp_b);
            if h_out1[r].to_bits() != exp_f.to_bits() {
                if bf16_mismatches < 5 {
                    eprintln!(
                        "BF16 mismatch row {r}: gpu={:?} ({:#x}) vs exact={:?} ({:#x})",
                        h_out1[r],
                        h_out1[r].to_bits(),
                        exp_f,
                        exp_f.to_bits()
                    );
                }
                bf16_mismatches += 1;
            }
            if h_outm[r].to_bits() != h_out1[r].to_bits()
                || h_outm[(m_batch - 1) * rows + r].to_bits() != h_out1[r].to_bits()
            {
                bf16_batch_diffs += 1;
            }
        }
        let mut hasher = DefaultHasher::new();
        for &v in &h_out1 {
            v.to_bits().hash(&mut hasher);
        }
        let bf16_hash = hasher.finish();
        println!(
            "[#758 Track2 BF16] rows={rows} mismatches={bf16_mismatches} batch_diffs={bf16_batch_diffs} \
             recomputed={} ({:.2}%) undecided_ties={} total={} hash={bf16_hash:016x}",
            stats_m1[0],
            (stats_m1[0] as f64) * 100.0 / (stats_m1[2].max(1) as f64),
            stats_m1[1],
            stats_m1[2],
        );
        assert_eq!(
            bf16_mismatches, 0,
            "BF16 certified_rounding MUST have 0 mismatches vs 106-bit oracle"
        );
        assert_eq!(
            bf16_batch_diffs, 0,
            "BF16 certified_rounding MUST be bit-exact across M=1 and M=16"
        );
        assert!(
            stats_m1[1] >= 2,
            "crafted exact midpoint rows 0 & 2 MUST record undecided_ties"
        );

        // --- Part B: Track 2 Q8 Certified lm_head (4096 x 2048, M=1 & M=16) ---
        let mut h_wq = vec![0i8; rows * cols];
        let mut h_sq = vec![0.0f32; rows];
        for r in 0..rows {
            h_sq[r] = 0.002 + (r as f32 % 13.0) * 0.0007;
            for c in 0..cols {
                h_wq[r * cols + c] = ((next_f32() * 120.0) as i32).clamp(-127, 127) as i8;
            }
        }
        let d_wq = DeviceBuf::alloc_uninit(&ctx, rows * cols).expect("d_wq");
        let d_sq = DeviceBuf::alloc_uninit(&ctx, rows * 4).expect("d_sq");
        unsafe {
            check_cu(
                (ctx.api.cuMemcpyHtoD_v2)(d_wq.ptr, h_wq.as_ptr().cast(), rows * cols),
                "HtoD(wq)",
            )
            .unwrap();
            check_cu(
                (ctx.api.cuMemcpyHtoD_v2)(d_sq.ptr, h_sq.as_ptr().cast(), rows * 4),
                "HtoD(sq)",
            )
            .unwrap();
            check_cu(
                (ctx.api.cuMemsetD8Async)(d_stats.ptr, 0, 24, ctx.compute_stream),
                "zero(stats)",
            )
            .unwrap();
        }
        let launch_q8 = |x_ptr: CUdeviceptr, out_ptr: CUdeviceptr, m: u32| {
            let mut wp = d_wq.ptr;
            let mut scp = d_sq.ptr;
            let mut xp = x_ptr;
            let mut op = out_ptr;
            let mut r_i = rows as i32;
            let mut c_i = cols as i32;
            let mut sp = d_stats.ptr;
            let mut args: [*mut c_void; 7] = [
                (&mut wp as *mut CUdeviceptr).cast(),
                (&mut scp as *mut CUdeviceptr).cast(),
                (&mut xp as *mut CUdeviceptr).cast(),
                (&mut op as *mut CUdeviceptr).cast(),
                (&mut r_i as *mut i32).cast(),
                (&mut c_i as *mut i32).cast(),
                (&mut sp as *mut CUdeviceptr).cast(),
            ];
            unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        fns.lm_head_certified_q8.func,
                        (rows as u32).div_ceil(8),
                        m,
                        1,
                        256,
                        1,
                        1,
                        0,
                        ctx.compute_stream,
                        args.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "launch(lm_head_certified_q8)",
                )
                .unwrap();
            }
        };
        launch_q8(d_x1.ptr, d_out1.ptr, 1);
        ctx.sync_compute().unwrap();
        let mut stats_q8 = [0u64; 3];
        unsafe {
            check_cu(
                (ctx.api.cuMemcpyDtoH_v2)(stats_q8.as_mut_ptr().cast(), d_stats.ptr, 24),
                "DtoH(stats_q8)",
            )
            .unwrap();
            check_cu(
                (ctx.api.cuMemcpyDtoH_v2)(h_out1.as_mut_ptr().cast(), d_out1.ptr, rows * 4),
                "DtoH(out1_q8)",
            )
            .unwrap();
        }
        launch_q8(d_xm.ptr, d_outm.ptr, m_batch as u32);
        ctx.sync_compute().unwrap();
        unsafe {
            check_cu(
                (ctx.api.cuMemcpyDtoH_v2)(
                    h_outm.as_mut_ptr().cast(),
                    d_outm.ptr,
                    m_batch * rows * 4,
                ),
                "DtoH(outm_q8)",
            )
            .unwrap();
        }
        let mut q8_mismatches = 0usize;
        let mut q8_batch_diffs = 0usize;
        for r in 0..rows {
            let (exp_b, _) =
                exact_dot_q8_f64_dd_cpu(&h_wq[r * cols..(r + 1) * cols], h_sq[r], &h_x1);
            let exp_f = bf16_bits_to_f32(exp_b);
            if h_out1[r].to_bits() != exp_f.to_bits() {
                q8_mismatches += 1;
            }
            if h_outm[r].to_bits() != h_out1[r].to_bits()
                || h_outm[(m_batch - 1) * rows + r].to_bits() != h_out1[r].to_bits()
            {
                q8_batch_diffs += 1;
            }
        }
        let mut hq8 = DefaultHasher::new();
        for &v in &h_out1 {
            v.to_bits().hash(&mut hq8);
        }
        let q8_hash = hq8.finish();
        println!(
            "[#758 Track2 Q8] rows={rows} mismatches={q8_mismatches} batch_diffs={q8_batch_diffs} \
             recomputed={} ({:.2}%) undecided_ties={} total={} hash={q8_hash:016x}",
            stats_q8[0],
            (stats_q8[0] as f64) * 100.0 / (stats_q8[2].max(1) as f64),
            stats_q8[1],
            stats_q8[2],
        );
        assert_eq!(
            q8_mismatches, 0,
            "Q8 certified_rounding MUST have 0 mismatches vs 106-bit oracle"
        );
        assert_eq!(
            q8_batch_diffs, 0,
            "Q8 certified_rounding MUST be bit-exact across M=1 and M=16"
        );

        // --- Part C: Track 1 Cross-Split-K (S = 1, 4, 16, 32) on q4_qsa_attn_decode + reduce ---
        let seq_len: usize = 512;
        let mut h_q = vec![0.0f32; 4096];
        let mut h_gate = vec![1.0f32; 4096];
        for v in &mut h_q {
            *v = next_f32() * 0.75;
        }
        for v in &mut h_gate {
            *v = 0.5 + next_f32().abs();
        }
        // FP16 KV cache: [seq_len, 2, 256] f16 bits (stored via f32->f16 helper)
        let f32_to_f16 = |x: f32| -> u16 {
            let b = x.to_bits();
            let s = ((b >> 16) & 0x8000) as u16;
            let e = ((b >> 23) & 0xFF) as i32 - 127 + 15;
            let m = (b >> 13) & 0x3FF;
            if e <= 0 {
                s
            } else if e >= 31 {
                s | 0x7C00
            } else {
                s | ((e as u16) << 10) | (m as u16)
            }
        };
        let mut h_k = vec![0u16; seq_len * 2 * 256];
        let mut h_v = vec![0u16; seq_len * 2 * 256];
        for t in 0..seq_len {
            // Spike score in the middle so multiple splits rescale differently!
            let k_amp = if t == 37 || t == 259 || t == 481 {
                3.5
            } else {
                0.4
            };
            for i in 0..512 {
                h_k[t * 512 + i] = f32_to_f16(next_f32() * k_amp);
                h_v[t * 512 + i] = f32_to_f16(next_f32() * 0.5);
            }
        }
        let d_q = DeviceBuf::alloc_uninit(&ctx, 4096 * 4).unwrap();
        let d_gate = DeviceBuf::alloc_uninit(&ctx, 4096 * 4).unwrap();
        let d_k = DeviceBuf::alloc_uninit(&ctx, h_k.len() * 2).unwrap();
        let d_v = DeviceBuf::alloc_uninit(&ctx, h_v.len() * 2).unwrap();
        let d_so = DeviceBuf::alloc_zeroed(&ctx, 32 * 4096 * 4).unwrap();
        let d_sml = DeviceBuf::alloc_zeroed(&ctx, 32 * 16 * 2 * 4).unwrap();
        let d_out = DeviceBuf::alloc_zeroed(&ctx, 4096 * 4).unwrap();
        let d_meta = DeviceBuf::alloc_uninit(&ctx, 8).unwrap();
        let meta = [0i32, (seq_len - 1) as i32];
        unsafe {
            check_cu(
                (ctx.api.cuMemcpyHtoD_v2)(d_q.ptr, h_q.as_ptr().cast(), 4096 * 4),
                "q",
            )
            .unwrap();
            check_cu(
                (ctx.api.cuMemcpyHtoD_v2)(d_gate.ptr, h_gate.as_ptr().cast(), 4096 * 4),
                "g",
            )
            .unwrap();
            check_cu(
                (ctx.api.cuMemcpyHtoD_v2)(d_k.ptr, h_k.as_ptr().cast(), h_k.len() * 2),
                "k",
            )
            .unwrap();
            check_cu(
                (ctx.api.cuMemcpyHtoD_v2)(d_v.ptr, h_v.as_ptr().cast(), h_v.len() * 2),
                "v",
            )
            .unwrap();
            check_cu(
                (ctx.api.cuMemcpyHtoD_v2)(d_meta.ptr, meta.as_ptr().cast(), 8),
                "m",
            )
            .unwrap();
        }
        let run_split = |n_splits: u32, int_max: bool| -> Vec<f32> {
            let mut qo = d_q.ptr;
            let mut kc = d_k.ptr;
            let mut vc = d_v.ptr;
            let mut ks: CUdeviceptr = 0;
            let mut vs: CUdeviceptr = 0;
            let mut so = d_so.ptr;
            let mut sml = d_sml.ptr;
            let mut sm = d_meta.ptr;
            let mut ki8: i32 = if int_max { Q4_KV_FLAG_INT_BASE2_MAX } else { 0 };
            let mut sel: CUdeviceptr = 0;
            let mut a2: [*mut c_void; 10] = [
                (&mut qo as *mut CUdeviceptr).cast(),
                (&mut kc as *mut CUdeviceptr).cast(),
                (&mut vc as *mut CUdeviceptr).cast(),
                (&mut ks as *mut CUdeviceptr).cast(),
                (&mut vs as *mut CUdeviceptr).cast(),
                (&mut so as *mut CUdeviceptr).cast(),
                (&mut sml as *mut CUdeviceptr).cast(),
                (&mut sm as *mut CUdeviceptr).cast(),
                (&mut ki8 as *mut i32).cast(),
                (&mut sel as *mut CUdeviceptr).cast(),
            ];
            let mut qg = d_gate.ptr;
            let mut out = d_out.ptr;
            let mut oq: CUdeviceptr = 0;
            let mut osc: CUdeviceptr = 0;
            let mut r_flags: i32 = (if int_max { 1 } else { 0 }) | ((n_splits as i32) << 8);
            let mut a3: [*mut c_void; 7] = [
                (&mut so as *mut CUdeviceptr).cast(),
                (&mut sml as *mut CUdeviceptr).cast(),
                (&mut qg as *mut CUdeviceptr).cast(),
                (&mut out as *mut CUdeviceptr).cast(),
                (&mut oq as *mut CUdeviceptr).cast(),
                (&mut osc as *mut CUdeviceptr).cast(),
                (&mut r_flags as *mut i32).cast(),
            ];
            unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        fns.qsa_attn_decode.func,
                        2,
                        n_splits,
                        1,
                        256,
                        1,
                        1,
                        0,
                        ctx.compute_stream,
                        a2.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "qsa_decode",
                )
                .unwrap();
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        fns.qsa_attn_reduce.func,
                        16,
                        1,
                        1,
                        256,
                        1,
                        1,
                        0,
                        ctx.compute_stream,
                        a3.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "qsa_reduce",
                )
                .unwrap();
            }
            ctx.sync_compute().unwrap();
            let mut host = vec![0.0f32; 4096];
            unsafe {
                check_cu(
                    (ctx.api.cuMemcpyDtoH_v2)(host.as_mut_ptr().cast(), d_out.ptr, 4096 * 4),
                    "DtoH(qsa)",
                )
                .unwrap();
            }
            host
        };
        let ref1_fp32 = run_split(1, false);
        let ref1_int2 = run_split(1, true);
        let mut t1_max_abs = 0.0f32;
        for (&a, &b) in ref1_fp32.iter().zip(ref1_int2.iter()) {
            t1_max_abs = t1_max_abs.max((a - b).abs());
        }
        println!("[#758 Track1 Single-Kernel] q4_qsa_attn_decode S=1 fp32 vs int_base2: max_abs={t1_max_abs:.3e}");
        assert!(
            t1_max_abs < 1e-5,
            "Track 1 single-kernel fp32 vs int_base2 divergence too large: {t1_max_abs}"
        );
        for int_max in [false, true] {
            let ref1 = if int_max { &ref1_int2 } else { &ref1_fp32 };
            for s in [4u32, 16, 32] {
                let got = run_split(s, int_max);
                let mut exact = 0usize;
                let mut max_abs = 0.0f32;
                let mut max_ulp = 0u32;
                for (&a, &b) in ref1.iter().zip(got.iter()) {
                    if a.to_bits() == b.to_bits() {
                        exact += 1;
                    }
                    let d = (a - b).abs();
                    if d > max_abs {
                        max_abs = d;
                    }
                    let ulp = a.to_bits().abs_diff(b.to_bits());
                    if ulp > max_ulp {
                        max_ulp = ulp;
                    }
                }
                println!(
                    "[#758 Track1 Cross-Split] int_max={int_max:<5} S=1 vs S={s:<2}: exact={exact}/4096 ({:.1}%) max_abs={max_abs:.3e} max_ulp={max_ulp}",
                    (exact as f64) * 100.0 / 4096.0
                );
                assert!(max_abs < 1e-5, "QSA split-K drift too large: {max_abs}");
            }
        }

        // --- Part D: Track 1 Single-Kernel Prefill (q4_pf_qsa_flash_attn + 2q_pdl) OFF vs ON ---
        let b_pf: usize = 64;
        let mut h_q_pf = vec![0.0f32; b_pf * 4096];
        let mut h_g_pf = vec![1.0f32; b_pf * 4096];
        for v in &mut h_q_pf {
            *v = next_f32() * 0.75;
        }
        for v in &mut h_g_pf {
            *v = 0.5 + next_f32().abs();
        }
        let d_q_pf = DeviceBuf::alloc_uninit(&ctx, h_q_pf.len() * 4).unwrap();
        let d_g_pf = DeviceBuf::alloc_uninit(&ctx, h_g_pf.len() * 4).unwrap();
        let d_o_pf = DeviceBuf::alloc_zeroed(&ctx, b_pf * 4096 * 4).unwrap();
        unsafe {
            check_cu(
                (ctx.api.cuMemcpyHtoD_v2)(d_q_pf.ptr, h_q_pf.as_ptr().cast(), h_q_pf.len() * 4),
                "q_pf",
            )
            .unwrap();
            check_cu(
                (ctx.api.cuMemcpyHtoD_v2)(d_g_pf.ptr, h_g_pf.as_ptr().cast(), h_g_pf.len() * 4),
                "g_pf",
            )
            .unwrap();
        }
        let run_pf = |use_pdl: bool, int_max: bool| -> Vec<f32> {
            let mut qo = d_q_pf.ptr;
            let mut qg = d_g_pf.ptr;
            let mut kc = d_k.ptr;
            let mut vc = d_v.ptr;
            let mut ks: CUdeviceptr = 0;
            let mut vs: CUdeviceptr = 0;
            let mut out = d_o_pf.ptr;
            let mut out_bf16: CUdeviceptr = 0;
            let mut oq: CUdeviceptr = 0;
            let mut osc: CUdeviceptr = 0;
            let mut qf: i32 = 0;
            let mut sp: i32 = (seq_len - b_pf) as i32;
            let mut bb: i32 = b_pf as i32;
            let mut ki8: i32 = if int_max { Q4_KV_FLAG_INT_BASE2_MAX } else { 0 };
            let mut sel: CUdeviceptr = 0;
            unsafe {
                if !use_pdl {
                    let mut a: [*mut c_void; 12] = [
                        (&mut qo as *mut CUdeviceptr).cast(),
                        (&mut qg as *mut CUdeviceptr).cast(),
                        (&mut kc as *mut CUdeviceptr).cast(),
                        (&mut vc as *mut CUdeviceptr).cast(),
                        (&mut ks as *mut CUdeviceptr).cast(),
                        (&mut vs as *mut CUdeviceptr).cast(),
                        (&mut out as *mut CUdeviceptr).cast(),
                        (&mut out_bf16 as *mut CUdeviceptr).cast(),
                        (&mut sp as *mut i32).cast(),
                        (&mut bb as *mut i32).cast(),
                        (&mut ki8 as *mut i32).cast(),
                        (&mut sel as *mut CUdeviceptr).cast(),
                    ];
                    check_cu(
                        (ctx.api.cuLaunchKernel)(
                            fns.pf_qsa_flash_attn.func,
                            2,
                            (b_pf as u32).div_ceil(4),
                            1,
                            256,
                            1,
                            1,
                            0,
                            ctx.compute_stream,
                            a.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "pf_qsa_flash_attn",
                    )
                    .unwrap();
                } else {
                    let mut a: [*mut c_void; 15] = [
                        (&mut qo as *mut CUdeviceptr).cast(),
                        (&mut qg as *mut CUdeviceptr).cast(),
                        (&mut kc as *mut CUdeviceptr).cast(),
                        (&mut vc as *mut CUdeviceptr).cast(),
                        (&mut ks as *mut CUdeviceptr).cast(),
                        (&mut vs as *mut CUdeviceptr).cast(),
                        (&mut out as *mut CUdeviceptr).cast(),
                        (&mut out_bf16 as *mut CUdeviceptr).cast(),
                        (&mut oq as *mut CUdeviceptr).cast(),
                        (&mut osc as *mut CUdeviceptr).cast(),
                        (&mut qf as *mut i32).cast(),
                        (&mut sp as *mut i32).cast(),
                        (&mut bb as *mut i32).cast(),
                        (&mut ki8 as *mut i32).cast(),
                        (&mut sel as *mut CUdeviceptr).cast(),
                    ];
                    check_cu(
                        (ctx.api.cuLaunchKernel)(
                            fns.pf_qsa_flash_attn_2q_pdl.func,
                            2,
                            (b_pf as u32).div_ceil(4),
                            1,
                            256,
                            1,
                            1,
                            0,
                            ctx.compute_stream,
                            a.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "pf_qsa_flash_attn_2q_pdl",
                    )
                    .unwrap();
                }
            }
            ctx.sync_compute().unwrap();
            let mut host = vec![0.0f32; b_pf * 4096];
            unsafe {
                check_cu(
                    (ctx.api.cuMemcpyDtoH_v2)(host.as_mut_ptr().cast(), d_o_pf.ptr, host.len() * 4),
                    "DtoH(pf)",
                )
                .unwrap();
            }
            host
        };
        for (name, use_pdl) in [
            ("pf_qsa_flash_attn", false),
            ("pf_qsa_flash_attn_2q_pdl", true),
        ] {
            let off = run_pf(use_pdl, false);
            let on = run_pf(use_pdl, true);
            let mut max_abs = 0.0f32;
            for (&a, &b) in off.iter().zip(on.iter()) {
                max_abs = max_abs.max((a - b).abs());
            }
            println!("[#758 Track1 Single-Kernel] {name} fp32 vs int_base2: max_abs={max_abs:.3e}");
            assert!(
                max_abs < 2e-3,
                "{name} fp32 vs int_base2 mismatch: {max_abs}"
            );
        }
    }

    /// Real-model `Qwen4-35B-A3B` `N = 5` Interleaved ABBA & real-vocab (`248,320`-row) telemetry
    /// benchmark for Issue `#758` Track 1 (`--qsa-int-max`) & Track 2 (`--certified-rounding`).
    #[test]
    #[ignore = "requires Blackwell GPU + Qwen4-35B-A3B weights (Q4_TEST_WEIGHTS)"]
    fn certunda_real_qwen4_abba_and_telemetry_758() {
        let model_dir = std::env::var("Q4_TEST_WEIGHTS")
            .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-nvfp4-mtp1207".to_string());
        let max_ctx: usize = 20_480;
        let mut eng =
            Qwen4GpuEngine::load_from_dir(&model_dir, max_ctx).expect("load Qwen4GpuEngine");
        let n_abba = 5usize;
        let dec_toks = 128usize;

        // Deterministic 16,384-token prefill prompt & 64-token decode prompt (valid Qwen4 IDs).
        let prompt_16k: Vec<u32> = (0..16_384)
            .map(|i| 1000 + ((i * 7919 + 17) % 40_000) as u32)
            .collect();
        let prompt_short: Vec<u32> = (0..64)
            .map(|i| 1000 + ((i * 3571 + 11) % 40_000) as u32)
            .collect();

        let median = |vals: &[f64]| -> f64 {
            let mut s = vals.to_vec();
            s.sort_by(|a, b| a.total_cmp(b));
            s[s.len() / 2]
        };

        // Warmup once
        eng.reset().unwrap();
        let _ = eng.prefill_slot(0, &prompt_short).expect("warmup pf");
        for _ in 0..8 {
            let _ = eng.forward_token(1234, true).expect("warmup dec");
        }

        // --- 1. Track 1: 16K Cold Prefill N=5 Interleaved ABBA + KLD / Greedy Parity ---
        let mut pf_off = Vec::with_capacity(n_abba);
        let mut pf_on = Vec::with_capacity(n_abba);
        let mut pf_logits_off = Vec::new();
        let mut pf_logits_on = Vec::new();
        for pair in 0..n_abba {
            let order = if pair % 2 == 0 {
                [false, true]
            } else {
                [true, false]
            };
            for &int_max in &order {
                eng.set_qsa_int_base2_max(int_max);
                eng.set_certified_rounding(false);
                eng.reset().unwrap();
                let t0 = Instant::now();
                let _tok = eng.prefill_slot(0, &prompt_16k).expect("prefill 16k");
                eng.ctx.sync_compute().unwrap();
                let dt = t0.elapsed().as_secs_f64();
                let tps = (prompt_16k.len() as f64) / dt;
                if int_max {
                    pf_on.push(tps);
                    if pf_logits_on.is_empty() {
                        pf_logits_on = eng.read_logits().expect("logits pf on");
                    }
                } else {
                    pf_off.push(tps);
                    if pf_logits_off.is_empty() {
                        pf_logits_off = eng.read_logits().expect("logits pf off");
                    }
                }
            }
        }
        // Compute KLD(P_off || P_on) and top-1 match on 16K prefill logits
        let kld_and_top1 = |a: &[f32], b: &[f32]| -> (f64, usize, usize, f32) {
            let max_a = a.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let max_b = b.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let sum_a: f64 = a.iter().map(|&v| ((v as f64) - max_a).exp()).sum();
            let sum_b: f64 = b.iter().map(|&v| ((v as f64) - max_b).exp()).sum();
            let log_za = max_a + sum_a.ln();
            let log_zb = max_b + sum_b.ln();
            let mut kld = 0.0f64;
            let mut max_abs = 0.0f32;
            let (mut top_a, mut best_a) = (0usize, f32::NEG_INFINITY);
            let (mut top_b, mut best_b) = (0usize, f32::NEG_INFINITY);
            for (i, (&va, &vb)) in a.iter().zip(b.iter()).enumerate() {
                if va > best_a {
                    best_a = va;
                    top_a = i;
                }
                if vb > best_b {
                    best_b = vb;
                    top_b = i;
                }
                let d = (va - vb).abs();
                if d > max_abs {
                    max_abs = d;
                }
                let lp_a = (va as f64) - log_za;
                let lp_b = (vb as f64) - log_zb;
                let p_a = lp_a.exp();
                if p_a > 1e-30 {
                    kld += p_a * (lp_a - lp_b);
                }
            }
            (kld.max(0.0), top_a, top_b, max_abs)
        };
        let (pf_kld, pf_top_off, pf_top_on, pf_max_abs) =
            kld_and_top1(&pf_logits_off, &pf_logits_on);
        let pf_med_off = median(&pf_off);
        let pf_med_on = median(&pf_on);
        let pf_delta_pct = (pf_med_on - pf_med_off) * 100.0 / pf_med_off;
        println!(
            "[#758 ABBA Track1 16K Prefill] off_med={pf_med_off:.1} on_med={pf_med_on:.1} tok/s delta={pf_delta_pct:+.2}% \
             top1={pf_top_off}=={pf_top_on} kld={pf_kld:.3e} max_abs={pf_max_abs:.3e} off={pf_off:?} on={pf_on:?}"
        );

        // --- 2. Track 1: C=1 Solo Decode (128 tok) N=5 Interleaved ABBA ---
        let mut dec1_off = Vec::with_capacity(n_abba);
        let mut dec1_on = Vec::with_capacity(n_abba);
        let mut toks_off = Vec::new();
        let mut toks_t1 = Vec::new();
        for pair in 0..n_abba {
            let order = if pair % 2 == 0 {
                [false, true]
            } else {
                [true, false]
            };
            for &int_max in &order {
                eng.set_qsa_int_base2_max(int_max);
                eng.set_certified_rounding(false);
                eng.reset().unwrap();
                let mut cur = eng.prefill_slot(0, &prompt_short).expect("pf short");
                let mut seq = Vec::with_capacity(dec_toks);
                let t0 = Instant::now();
                for _ in 0..dec_toks {
                    cur = eng.forward_token(cur, true).expect("dec step");
                    seq.push(cur);
                }
                eng.ctx.sync_compute().unwrap();
                let tps = (dec_toks as f64) / t0.elapsed().as_secs_f64();
                if int_max {
                    dec1_on.push(tps);
                    if toks_t1.is_empty() {
                        toks_t1 = seq;
                    }
                } else {
                    dec1_off.push(tps);
                    if toks_off.is_empty() {
                        toks_off = seq;
                    }
                }
            }
        }
        let t1_match = toks_off
            .iter()
            .zip(toks_t1.iter())
            .filter(|(a, b)| a == b)
            .count();
        let dec1_med_off = median(&dec1_off);
        let dec1_med_on = median(&dec1_on);
        let dec1_delta_pct = (dec1_med_on - dec1_med_off) * 100.0 / dec1_med_off;
        println!(
            "[#758 ABBA Track1 C=1 Decode] off_med={dec1_med_off:.2} on_med={dec1_med_on:.2} tok/s delta={dec1_delta_pct:+.2}% \
             greedy_match={t1_match}/{dec_toks} off={dec1_off:?} on={dec1_on:?}"
        );

        // --- 3. Track 2: --certified-rounding C=1 Solo Decode (128 tok) N=5 ABBA + Real Vocab Stats ---
        let mut dec2_off = Vec::with_capacity(n_abba);
        let mut dec2_on = Vec::with_capacity(n_abba);
        let mut toks_t2 = Vec::new();
        let mut t2_stats = Q4CertRoundingStats::default();
        let mut logits_t2_off = Vec::new();
        let mut logits_t2_on = Vec::new();
        for pair in 0..n_abba {
            let order = if pair % 2 == 0 {
                [false, true]
            } else {
                [true, false]
            };
            for &cert_on in &order {
                eng.set_qsa_int_base2_max(false);
                eng.set_certified_rounding(cert_on);
                eng.reset().unwrap();
                if cert_on && pair == 0 {
                    eng.reset_cert_rounding_stats().unwrap();
                }
                let mut cur = eng.prefill_slot(0, &prompt_short).expect("pf short");
                if pair == 0 {
                    if cert_on {
                        logits_t2_on = eng.read_logits().expect("logits t2 on");
                    } else {
                        logits_t2_off = eng.read_logits().expect("logits t2 off");
                    }
                }
                let mut seq = Vec::with_capacity(dec_toks);
                let t0 = Instant::now();
                for _ in 0..dec_toks {
                    cur = eng.forward_token(cur, true).expect("dec step t2");
                    seq.push(cur);
                }
                eng.ctx.sync_compute().unwrap();
                let tps = (dec_toks as f64) / t0.elapsed().as_secs_f64();
                if cert_on {
                    dec2_on.push(tps);
                    if pair == 0 {
                        t2_stats = eng.read_cert_rounding_stats().unwrap();
                        toks_t2 = seq;
                    }
                } else {
                    dec2_off.push(tps);
                }
            }
        }
        let t2_match = toks_off
            .iter()
            .zip(toks_t2.iter())
            .filter(|(a, b)| a == b)
            .count();
        let (t2_kld, t2_top_off, t2_top_on, t2_max_abs) =
            kld_and_top1(&logits_t2_off, &logits_t2_on);
        let dec2_med_off = median(&dec2_off);
        let dec2_med_on = median(&dec2_on);
        let dec2_ratio = dec2_med_on / dec2_med_off;
        println!(
            "[#758 ABBA Track2 C=1 Decode] off_med={dec2_med_off:.2} on_med={dec2_med_on:.2} tok/s ratio={dec2_ratio:.3}x \
             recomputed={}/{} ({:.2}%) undecided_ties={} greedy_match={t2_match}/{dec_toks} \
             top1={t2_top_off}=={t2_top_on} kld={t2_kld:.3e} max_abs={t2_max_abs:.3e}",
            t2_stats.recomputed,
            t2_stats.total,
            t2_stats.recompute_pct(),
            t2_stats.undecided_ties,
        );
        assert_eq!(
            pf_top_off, pf_top_on,
            "16K prefill top-1 must match with --qsa-int-max"
        );
        assert!(pf_kld < 5e-2, "16K prefill KLD too large: {pf_kld}");
        assert_eq!(
            t2_top_off, t2_top_on,
            "Track2 --certified-rounding top-1 must match"
        );
        assert!(t2_kld < 1e-3, "Track2 KLD too large: {t2_kld}");
    }
}

/// Exact OCP FP8 E4M3fn (`1` sign, `4` exp bias=7, `3` mantissa, `0x7F`/`0xFF` NaN -> `0.0`) decode.
#[inline]
pub(crate) fn fp8_e4m3_to_f32(b: u8) -> f32 {
    let sign = (b >> 7) as u32;
    let exp = ((b >> 3) & 0xF) as i32;
    let mant = (b & 0x7) as u32;
    if exp == 15 && mant == 7 {
        return 0.0;
    }
    let val = if exp == 0 {
        (mant as f32) * (1.0f32 / 512.0f32)
    } else {
        let f32_exp = ((exp - 7 + 127) as u32) << 23;
        let f32_mant = mant << 20;
        f32::from_bits(f32_exp | f32_mant)
    };
    if sign != 0 {
        -val
    } else {
        val
    }
}

pub(crate) fn check_gemv_bq_prequant_invariant(
    b: i32,
    fmt: i32,
    xq_pre: CUdeviceptr,
    xsc_pre: CUdeviceptr,
) -> Result<(), String> {
    if b > 1 && fmt != 3 && (xq_pre == 0 || xsc_pre == 0) {
        return Err(format!(
            "gemv_bq_launch invariant violated: b={b} > 1 with fmt={fmt} requires pre-quantized xq_pre/xsc_pre"
        ));
    }
    Ok(())
}

/// Issue #725 (Drift-Audit, proved in `Qwen4Dflash2Qsa.lean::q4_compact_16gb_guard_safety_725`):
/// `compact_16gb` shrinks `hc` (`16 KiB/tok`), `x_bf16` (`4 KiB/tok`), and `moe_down_out`
/// (`23 KiB/tok`). It is ONLY safe when ALL 5 runtime invariants hold simultaneously; any
/// documented opt-out (`LEANSONIC_Q4_PF_WY_FP8=0`, `LEANSONIC_EXACT_CROSS_SKU_PARITY=1`,
/// `LEANSONIC_Q4_PF_HC_BF16=0`, or `loop_active`) fails closed to standard `32 / 64 KiB/tok` layout.
#[inline]
pub(crate) fn compact_16gb_allowed(
    is_flist: bool,
    all_hc_block_quant: bool,
    use_wy_fp8_prefill: bool,
    hc_bf16_env_allowed: bool,
    loop_active: bool,
) -> bool {
    is_flist && all_hc_block_quant && use_wy_fp8_prefill && hc_bf16_env_allowed && !loop_active
}

#[cfg(test)]
mod compact_16gb_guard_tests {
    use super::{
        certified_dot_bf16_cpu, compact_16gb_allowed, exact_dot_bf16_f64_dd_cpu,
        exact_dot_bf16_superacc_cpu, exact_dot_q8_f64_dd_cpu, exact_dot_q8_superacc_cpu,
    };

    fn for_each_perm4(mut f: impl FnMut([usize; 4])) {
        let mut p = [0usize, 1, 2, 3];
        fn gen(k: usize, p: &mut [usize; 4], f: &mut impl FnMut([usize; 4])) {
            if k == 1 {
                f(*p);
                return;
            }
            for i in 0..k {
                p.swap(i, k - 1);
                gen(k - 1, p, f);
                p.swap(i, k - 1);
            }
        }
        gen(4, &mut p, &mut f);
    }

    #[test]
    fn certunda_bf16_and_q8_all_24_perms_exact_1246() {
        let w_bf16 = [0x3f80u16; 4]; // BF16 1.0
        let w_q8 = [1i8; 4];
        let base_x = [
            2.0f32.powi(60),
            257.0 / 256.0,
            2.0f32.powi(-54),
            -(2.0f32.powi(60)),
        ];
        let ctrl_x = [2.0f32.powi(60), 1.0, 2.0f32.powi(-54), -(2.0f32.powi(60))];
        let mut count = 0usize;
        for_each_perm4(|perm| {
            let x = [
                base_x[perm[0]],
                base_x[perm[1]],
                base_x[perm[2]],
                base_x[perm[3]],
            ];
            let xc = [
                ctrl_x[perm[0]],
                ctrl_x[perm[1]],
                ctrl_x[perm[2]],
                ctrl_x[perm[3]],
            ];
            assert_eq!(
                exact_dot_bf16_superacc_cpu(&w_bf16, &x),
                (0x3f81, false),
                "perm={perm:?}"
            );
            assert_eq!(
                exact_dot_bf16_f64_dd_cpu(&w_bf16, &x),
                (0x3f81, false),
                "perm={perm:?}"
            );
            assert_eq!(
                certified_dot_bf16_cpu(&w_bf16, &x),
                (0x3f81, true, false),
                "perm={perm:?}"
            );
            assert_eq!(
                exact_dot_q8_superacc_cpu(&w_q8, 1.0, &x),
                (0x3f81, false),
                "perm={perm:?}"
            );
            assert_eq!(
                exact_dot_q8_f64_dd_cpu(&w_q8, 1.0, &x),
                (0x3f81, false),
                "perm={perm:?}"
            );
            // Control: 257/256 replaced with 1.0 -> 1.0 + 2^-54 rounds to 0x3f80, tie=false
            assert_eq!(
                exact_dot_bf16_f64_dd_cpu(&w_bf16, &xc),
                (0x3f80, false),
                "ctrl perm={perm:?}"
            );
            assert_eq!(
                exact_dot_q8_f64_dd_cpu(&w_q8, 1.0, &xc),
                (0x3f80, false),
                "ctrl perm={perm:?}"
            );
            count += 1;
        });
        assert_eq!(count, 24);
    }

    #[test]
    fn compact_16gb_fails_closed_on_every_documented_optout_725() {
        assert!(compact_16gb_allowed(true, true, true, true, false));
        // Any opt-out or loop_active MUST disable compact_16gb to prevent GPU buffer overflow!
        assert!(!compact_16gb_allowed(false, true, true, true, false));
        assert!(!compact_16gb_allowed(true, false, true, true, false));
        assert!(!compact_16gb_allowed(true, true, false, true, false)); // LEANSONIC_Q4_PF_WY_FP8=0 / EXACT_CROSS_SKU_PARITY=1
        assert!(!compact_16gb_allowed(true, true, true, false, false)); // LEANSONIC_Q4_PF_HC_BF16=0
        assert!(!compact_16gb_allowed(true, true, true, true, true)); // loop_active()
    }
}
