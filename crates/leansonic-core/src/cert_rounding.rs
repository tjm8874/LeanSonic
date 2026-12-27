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
}
