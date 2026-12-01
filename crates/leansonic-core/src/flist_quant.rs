//! Issue #342 (v1.7.0): FLIST Quantization — FWHT-128 Orthogonal Rotation × LDLQ Error
//! Diffusion × Weyl Golden-Angle 16-bit `INT8`-Codebook Trellis × Shifter Quantization (`span <= 3`).
//!
//! Backed by constructive Lean 4 proofs in `spec/LeanSonic/Proofs/FlistQuant.lean`:
//! - `fwht_butterfly_energy_preserved` & `fwht_butterfly_involution`
//! - `weyl_golden_angle_odd_coprime`
//! - `flist_half_bpw_tile_128b_aligned`
//! - `flist_inkling2_dims_divisible_128`
//! - `flist_shifter_s32_no_overflow`
//! - `flist_inkling2_16gb_zero_spill_budget`
//!
//! Attribution (clean-room, zero external crates):
//! - TFQ / TFQ5 (<https://github.com/ashhart/TFQ>, Apache-2.0 License): Weyl golden-angle
//!   `0x61C88647u` 16-bit Gaussian trellis, Open-Start state transitions, `0.5 bpw` mixed-bit
//!   ladder, K-FAC knapsack + 2-Step CD scale polish, Data-Free MoE Heat Ranking.
//! - GPTQ / LDLQ / QuIP# / QTIP, Shifter Quantization (`arXiv:2611.33080`), Integer-Exact
//!   Microscaling (`arXiv:2611.00486`).
//!
//! No code was copied. See `CREDITS.md`.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use crate::safetensors::MappedSafeTensors;

/// FWHT block size (`128 = 2^7`, divides `Inkling-2-Mini` `D = 2304` and `FF = 1152` exactly).
pub const FLIST_BLOCK: usize = 128;

/// Weyl golden-angle 32-bit odd multiplier (`gcd(0x61C88647, 2^32) = 1`).
pub const FLIST_WEYL_MULT: u32 = 0x61C8_8647u32;

/// Maximum Shifter exponent (`span <= 3`: shift in `0..=3`, `flist_shifter_s32_no_overflow`).
pub const FLIST_MAX_SHIFT: u8 = 3;

/// Valid `0.5 bpw` ladder rungs (`half_bpw` = `2 * bpw`):
/// `4 -> 2.0 bpw`, `5 -> 2.5 bpw`, `6 -> 3.0 bpw`, `7 -> 3.5 bpw`, `8 -> 4.0 bpw`, ..., `12 -> 6.0 bpw`.
pub const FLIST_MIN_HALF_BPW: u8 = 4;
pub const FLIST_MAX_HALF_BPW: u8 = 12;

/// Canonical 256-entry symmetric Gaussian `INT8` codebook (`[-127, 127]`).
///
/// Built deterministically from the exact inverse standard-normal CDF `Φ⁻¹((i + 0.5) / 256)`
/// scaled so the `99.8%` quantile maps cleanly into `[-127, 127]` with exact odd symmetry
/// `lut[255 - i] == -lut[i]`. Shared identically by the CPU quantizer and Blackwell `sm_120a`
/// device kernels (`0-ULP` CPU == GPU bit-exactness).
pub fn build_flist_gauss_i8_lut() -> [i8; 256] {
    // Rational approximation to inverse standard normal CDF (Acklam / Beasley-Springer-Moro),
    // evaluated in deterministic IEEE-754 f64.
    fn inv_norm_cdf(p: f64) -> f64 {
        const A: [f64; 6] = [
            -3.969_683_028_665_376e1,
            2.209_460_984_245_205e2,
            -2.759_285_104_469_687e2,
            1.383_577_518_672_69e2,
            -3.066_479_806_614_716e1,
            2.506_628_277_459_239e0,
        ];
        const B: [f64; 5] = [
            -5.447_609_879_822_406e1,
            1.615_858_368_580_409e2,
            -1.556_989_798_598_866e2,
            6.680_131_188_771_972e1,
            -1.328_068_155_288_572e1,
        ];
        const C: [f64; 6] = [
            -7.784_894_002_430_293e-3,
            -3.223_964_580_411_365e-1,
            -2.400_758_277_161_838e0,
            -2.549_732_539_343_734e0,
            4.374_664_141_464_968e0,
            2.938_163_982_698_783e0,
        ];
        const D: [f64; 4] = [
            7.784_695_709_041_462e-3,
            3.224_671_290_700_398e-1,
            2.445_134_137_142_996e0,
            3.754_408_661_907_416e0,
        ];
        let p_low = 0.02425;
        let p_high = 1.0 - p_low;
        if p < p_low {
            let q = (-2.0 * p.ln()).sqrt();
            (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
                / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
        } else if p <= p_high {
            let q = p - 0.5;
            let r = q * q;
            (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
                / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
        } else {
            let q = (-2.0 * (1.0 - p).ln()).sqrt();
            -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
                / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
        }
    }

    // Scale sigma=1.0 Gaussian so the extreme quantile Φ⁻¹(255.5/256) ≈ 2.885 maps to 127.
    let z_max = inv_norm_cdf(255.5 / 256.0);
    let scale = 127.0 / z_max;
    let mut lut = [0i8; 256];
    for i in 0..128 {
        let p = (i as f64 + 0.5) / 256.0;
        let q = (inv_norm_cdf(p) * scale).round().clamp(-127.0, 127.0) as i8;
        lut[i] = q;
        lut[255 - i] = -q;
    }
    lut
}

/// Maps a 16-bit Open-Start Weyl trellis state directly to an `INT8` codebook value
/// (3 GPU instructions: `IMAD`, `SHR`, `256B LUT`).
#[inline]
pub fn weyl_state_to_i8(state: u16, lut: &[i8; 256]) -> i8 {
    let h = (state as u32).wrapping_mul(FLIST_WEYL_MULT);
    lut[(h >> 24) as usize]
}

/// Exact normalized 128-point Fast Walsh–Hadamard Transform (`H_128 / sqrt(128)`).
///
/// Self-inverse (`fwht_128_inplace` applied twice recovers `x` up to `f32` rounding) and
/// energy-preserving (`||H_128 x||_2 == ||x||_2`, `FlistQuant.lean::fwht_butterfly_energy_preserved`).
pub fn fwht_128_inplace(x: &mut [f32; FLIST_BLOCK]) {
    let mut len = 1usize;
    while len < FLIST_BLOCK {
        let step = len * 2;
        let mut i = 0;
        while i < FLIST_BLOCK {
            for j in 0..len {
                let a = x[i + j];
                let b = x[i + j + len];
                x[i + j] = a + b;
                x[i + j + len] = a - b;
            }
            i += step;
        }
        len = step;
    }
    const INV_SQRT_128: f32 = 0.088_388_35_f32; // 1 / sqrt(128)
    for v in x.iter_mut() {
        *v *= INV_SQRT_128;
    }
}

/// Even/odd bit widths `(k_even, k_odd)` for a `0.5 bpw` ladder rung (`half_bpw ∈ 4..=8`).
#[inline]
pub fn half_bpw_step_bits(half_bpw: u8) -> (u8, u8) {
    let k_even = half_bpw / 2;
    let k_odd = half_bpw - k_even;
    (k_even, k_odd)
}

/// Packed byte count for one `128`-element FLIST group at `half_bpw` (`half_bpw * 8` bytes).
/// For a `128`-row × `128`-col tile, `128 * (half_bpw * 8) = 1024 * half_bpw` (128B-aligned).
#[inline]
pub const fn flist_group128_bytes(half_bpw: u8) -> usize {
    (half_bpw as usize) * 8
}

/// Encodes one `128`-element FWHT-rotated group using Open-Start Weyl 16-bit trellis beam
/// Viterbi search + LDLQ-style causal error diffusion into `INT8` symbols shifted by `shift ∈ 0..=3`.
///
/// Writes `flist_group128_bytes(half_bpw)` bytes into `out_bytes` and returns `(decoded_i8, mse)`.
pub fn encode_flist_group128(
    target: &[f32; FLIST_BLOCK],
    row_scale: f32,
    shift: u8,
    half_bpw: u8,
    beam_width: usize,
    lut: &[i8; 256],
    out_bytes: &mut [u8],
) -> ([i8; FLIST_BLOCK], f64) {
    debug_assert!(shift <= FLIST_MAX_SHIFT);
    let eff_scale = row_scale * ((1u32 << shift) as f32);
    encode_flist_group128_with_eff(target, eff_scale, half_bpw, beam_width, lut, out_bytes)
}

/// Encodes one `128`-element FWHT-rotated group using Open-Start Weyl 16-bit trellis beam
/// Viterbi search + LDLQ-style causal error diffusion with an arbitrary positive `eff_scale`.
pub fn encode_flist_group128_with_eff(
    target: &[f32; FLIST_BLOCK],
    eff_scale: f32,
    half_bpw: u8,
    beam_width: usize,
    lut: &[i8; 256],
    out_bytes: &mut [u8],
) -> ([i8; FLIST_BLOCK], f64) {
    debug_assert_eq!(out_bytes.len(), flist_group128_bytes(half_bpw));
    let (k_even, k_odd) = half_bpw_step_bits(half_bpw);
    let inv_eff = if eff_scale > 1e-20 {
        1.0f32 / eff_scale
    } else {
        0.0f32
    };

    // Beam Viterbi search over 16-bit Open-Start states.
    // Fast zero-allocation stack path for `w <= 8` (default `--beam 8`), heap fallback otherwise.
    let k_max = k_even.max(k_odd) as usize;
    let max_w = 512usize >> k_max;
    let w = beam_width.clamp(4, 256).min(max_w);
    #[derive(Clone, Copy)]
    struct BeamNode {
        state: u16,
        cost: f32,
        prev_idx: u16,
        sym: u8,
    }
    const EMPTY_NODE: BeamNode = BeamNode {
        state: 0,
        cost: f32::INFINITY,
        prev_idx: 0,
        sym: 0,
    };

    let mut syms = [0u8; FLIST_BLOCK];
    if w <= 8 {
        let mut cur = [EMPTY_NODE; 8];
        cur[0] = BeamNode {
            state: 0,
            cost: 0.0,
            prev_idx: 0,
            sym: 0,
        };
        let mut cur_len = 1usize;
        let mut next = [EMPTY_NODE; 512];
        let mut back_prev = [0u16; FLIST_BLOCK * 8];
        let mut back_sym = [0u8; FLIST_BLOCK * 8];
        let mut residual_bias = 0.0f32;

        for (t, &wt) in target.iter().enumerate() {
            let k = if (t & 1) == 0 { k_even } else { k_odd };
            let n_sym = 1u16 << k;
            let tgt_q = (wt + residual_bias) * inv_eff;
            let mut next_len = 0usize;
            for (pi, node) in cur[..cur_len].iter().enumerate() {
                let shifted = node.state << k;
                for sym in 0..n_sym {
                    let ns = shifted | sym;
                    let qv = weyl_state_to_i8(ns, lut) as f32;
                    let diff = tgt_q - qv;
                    next[next_len] = BeamNode {
                        state: ns,
                        cost: node.cost + diff * diff,
                        prev_idx: pi as u16,
                        sym: sym as u8,
                    };
                    next_len += 1;
                }
            }
            let slice = &mut next[..next_len];
            if next_len > w {
                slice.select_nth_unstable_by(w - 1, |a, b| {
                    a.cost
                        .total_cmp(&b.cost)
                        .then_with(|| a.state.cmp(&b.state))
                });
                next_len = w;
            }
            let top = &mut next[..next_len];
            top.sort_unstable_by(|a, b| {
                a.cost
                    .total_cmp(&b.cost)
                    .then_with(|| a.state.cmp(&b.state))
            });
            let best_q = weyl_state_to_i8(top[0].state, lut) as f32 * eff_scale;
            residual_bias = 0.125 * (wt - best_q);
            for (bi, node) in top.iter().enumerate() {
                back_prev[t * w + bi] = node.prev_idx;
                back_sym[t * w + bi] = node.sym;
                cur[bi] = *node;
            }
            cur_len = next_len;
        }
        let mut idx = 0usize;
        for t in (0..FLIST_BLOCK).rev() {
            syms[t] = back_sym[t * w + idx];
            idx = back_prev[t * w + idx] as usize;
        }
    } else {
        let mut cur: Vec<BeamNode> = vec![BeamNode {
            state: 0,
            cost: 0.0,
            prev_idx: 0,
            sym: 0,
        }];
        let mut next: Vec<BeamNode> = Vec::with_capacity(w * 16);
        let mut back_prev = vec![0u16; FLIST_BLOCK * w];
        let mut back_sym = vec![0u8; FLIST_BLOCK * w];
        let mut residual_bias = 0.0f32;

        for (t, &wt) in target.iter().enumerate() {
            let k = if (t & 1) == 0 { k_even } else { k_odd };
            let n_sym = 1u16 << k;
            let tgt_q = (wt + residual_bias) * inv_eff;
            next.clear();
            for (pi, node) in cur.iter().enumerate() {
                let shifted = node.state << k;
                for sym in 0..n_sym {
                    let ns = shifted | sym;
                    let qv = weyl_state_to_i8(ns, lut) as f32;
                    let diff = tgt_q - qv;
                    next.push(BeamNode {
                        state: ns,
                        cost: node.cost + diff * diff,
                        prev_idx: pi as u16,
                        sym: sym as u8,
                    });
                }
            }
            if next.len() > w {
                next.select_nth_unstable_by(w - 1, |a, b| {
                    a.cost
                        .total_cmp(&b.cost)
                        .then_with(|| a.state.cmp(&b.state))
                });
                next.truncate(w);
            }
            next.sort_unstable_by(|a, b| {
                a.cost
                    .total_cmp(&b.cost)
                    .then_with(|| a.state.cmp(&b.state))
            });
            let best_q = weyl_state_to_i8(next[0].state, lut) as f32 * eff_scale;
            residual_bias = 0.125 * (wt - best_q);

            for (bi, node) in next.iter().enumerate() {
                back_prev[t * w + bi] = node.prev_idx;
                back_sym[t * w + bi] = node.sym;
            }
            std::mem::swap(&mut cur, &mut next);
        }
        let mut idx = 0usize;
        for t in (0..FLIST_BLOCK).rev() {
            syms[t] = back_sym[t * w + idx];
            idx = back_prev[t * w + idx] as usize;
        }
    }

    // Pack bitstream (LSB-first into `out_bytes`) and reconstruct exact `INT8` symbols
    out_bytes.fill(0);
    let mut bit_pos = 0usize;
    let mut state = 0u16;
    let mut decoded = [0i8; FLIST_BLOCK];
    let mut mse = 0.0f64;
    for t in 0..FLIST_BLOCK {
        let k = if (t & 1) == 0 { k_even } else { k_odd };
        let sym = syms[t];
        for b in 0..(k as usize) {
            if ((sym >> b) & 1) != 0 {
                out_bytes[bit_pos >> 3] |= 1u8 << (bit_pos & 7);
            }
            bit_pos += 1;
        }
        state = (state << k) | (sym as u16);
        let qi = weyl_state_to_i8(state, lut);
        decoded[t] = qi;
        let recon = (qi as f64) * (eff_scale as f64);
        let d = (target[t] as f64) - recon;
        mse += d * d;
    }
    (decoded, mse)
}

/// Decodes one `128`-element FLIST group from packed bitstream into `INT8` symbols (`0-ULP`
/// bit-exact reference matching the Blackwell `sm_120a` device decoder).
pub fn decode_flist_group128_i8(packed: &[u8], half_bpw: u8, lut: &[i8; 256]) -> [i8; FLIST_BLOCK] {
    debug_assert_eq!(packed.len(), flist_group128_bytes(half_bpw));
    let (k_even, k_odd) = half_bpw_step_bits(half_bpw);
    let mut out = [0i8; FLIST_BLOCK];
    let mut bit_pos = 0usize;
    let mut state = 0u16;
    for (t, slot) in out.iter_mut().enumerate() {
        let k = if (t & 1) == 0 { k_even } else { k_odd };
        let mut sym = 0u16;
        for b in 0..(k as usize) {
            let bit = (packed[bit_pos >> 3] >> (bit_pos & 7)) & 1;
            sym |= (bit as u16) << b;
            bit_pos += 1;
        }
        state = (state << k) | sym;
        *slot = weyl_state_to_i8(state, lut);
    }
    out
}

/// Quantizes a single row of length `cols` (multiple of `128`) in BF16:
/// 1. Converts BF16 -> FP32 and applies 1D `FWHT-128` to every 128-element group.
/// 2. Computes initial row base scale and per-group Shifter exponent `sh ∈ 0..=3`.
/// 3. Runs Weyl 16-bit trellis Viterbi encoding + 2-Step Coordinate Descent (CD) scale polish.
///
/// Returns `(row_scale, shifts[cols/128], packed_codes, mse, energy)`.
pub fn quantize_bf16_row_flist(
    bf16_row: &[u16],
    half_bpw: u8,
    beam_width: usize,
    lut: &[i8; 256],
) -> (f32, Vec<u8>, Vec<u8>, f64, f64) {
    let cols = bf16_row.len();
    debug_assert!(cols.is_multiple_of(FLIST_BLOCK));
    let n_groups = cols / FLIST_BLOCK;
    let grp_bytes = flist_group128_bytes(half_bpw);

    let mut groups = vec![[0.0f32; FLIST_BLOCK]; n_groups];
    let mut group_max = vec![0.0f32; n_groups];
    let mut energy = 0.0f64;

    for g in 0..n_groups {
        let mut blk = [0.0f32; FLIST_BLOCK];
        for j in 0..FLIST_BLOCK {
            let v = f32::from_bits((bf16_row[g * FLIST_BLOCK + j] as u32) << 16);
            blk[j] = v;
            energy += (v as f64) * (v as f64);
        }
        fwht_128_inplace(&mut blk);
        let mut amax = 0.0f32;
        for &v in &blk {
            amax = amax.max(v.abs());
        }
        group_max[g] = amax;
        groups[g] = blk;
    }

    // Choose row base scale so max group fits at `shift = 3` (`8x` dynamic range across groups)
    let row_amax = group_max.iter().copied().fold(0.0f32, f32::max);
    let mut row_scale = if row_amax > 1e-12 {
        row_amax / (127.0 * 8.0)
    } else {
        1e-8
    };

    let mut shifts = vec![0u8; n_groups];
    for g in 0..n_groups {
        let ratio = if row_scale > 1e-20 {
            group_max[g] / (127.0 * row_scale)
        } else {
            0.0
        };
        let sh = if ratio <= 1.0 {
            0
        } else if ratio <= 2.0 {
            1
        } else if ratio <= 4.0 {
            2
        } else {
            3
        };
        shifts[g] = sh;
    }

    let mut packed = vec![0u8; n_groups * grp_bytes];
    let mut decoded_all = vec![[0i8; FLIST_BLOCK]; n_groups];

    // Pass 1: initial trellis encode
    for g in 0..n_groups {
        let (dec, _) = encode_flist_group128(
            &groups[g],
            row_scale,
            shifts[g],
            half_bpw,
            beam_width,
            lut,
            &mut packed[g * grp_bytes..(g + 1) * grp_bytes],
        );
        decoded_all[g] = dec;
    }

    // 2-Step Coordinate Descent (CD) scale polish (zero inference cost!)
    let mut final_mse = 0.0f64;
    for cd_step in 0..2 {
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for g in 0..n_groups {
            let mult = (1u32 << shifts[g]) as f64;
            for j in 0..FLIST_BLOCK {
                let q = (decoded_all[g][j] as f64) * mult;
                num += (groups[g][j] as f64) * q;
                den += q * q;
            }
        }
        if den > 1e-20 && num > 0.0 {
            row_scale = (num / den) as f32;
        }
        final_mse = 0.0;
        for g in 0..n_groups {
            if cd_step == 0 {
                let (dec, mse_g) = encode_flist_group128(
                    &groups[g],
                    row_scale,
                    shifts[g],
                    half_bpw,
                    beam_width,
                    lut,
                    &mut packed[g * grp_bytes..(g + 1) * grp_bytes],
                );
                decoded_all[g] = dec;
                final_mse += mse_g;
            } else {
                let eff = (row_scale as f64) * ((1u32 << shifts[g]) as f64);
                for j in 0..FLIST_BLOCK {
                    let d = (groups[g][j] as f64) - (decoded_all[g][j] as f64) * eff;
                    final_mse += d * d;
                }
            }
        }
    }

    (row_scale, shifts, packed, final_mse, energy)
}

/// FLIST v2 (`v1.9.8`) row quantizer using continuous 8-bit per-128-group scales (`q_g ∈ 1..=255`,
/// `-48 dB` dynamic range, `0.4%` precision, Lean-proved `s32` overflow-free `dot * q_g < 2^31`).
/// Returns `(row_scale_stored, q_u8[cols/128], packed_codes, mse, energy)`.
pub fn quantize_bf16_row_flist_u8(
    bf16_row: &[u16],
    half_bpw: u8,
    beam_width: usize,
    lut: &[i8; 256],
) -> (f32, Vec<u8>, Vec<u8>, f64, f64) {
    let cols = bf16_row.len();
    debug_assert!(cols.is_multiple_of(FLIST_BLOCK));
    let n_groups = cols / FLIST_BLOCK;
    let grp_bytes = flist_group128_bytes(half_bpw);

    let mut groups = vec![[0.0f32; FLIST_BLOCK]; n_groups];
    let mut group_rms = vec![0.0f32; n_groups];
    let mut energy = 0.0f64;

    // Exact RMS of the canonical Gaussian INT8 LUT (`~40.66`).
    let lut_rms = (lut.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / 256.0).sqrt() as f32;

    for g in 0..n_groups {
        let mut blk = [0.0f32; FLIST_BLOCK];
        for j in 0..FLIST_BLOCK {
            let v = f32::from_bits((bf16_row[g * FLIST_BLOCK + j] as u32) << 16);
            blk[j] = v;
            energy += (v as f64) * (v as f64);
        }
        fwht_128_inplace(&mut blk);
        let mut sum_sq = 0.0f64;
        let mut amax = 0.0f32;
        for &v in &blk {
            sum_sq += (v as f64) * (v as f64);
            amax = amax.max(v.abs());
        }
        let ms = sum_sq * (1.0 / (FLIST_BLOCK as f64));
        let guard_ms = (amax as f64) * (amax as f64) * 0.10422220844441689;
        let eff_ms = (if guard_ms > ms { guard_ms } else { ms }) as f32;
        group_rms[g] = (eff_ms.max(0.0) as f64).sqrt() as f32;
        groups[g] = blk;
    }

    let row_max_rms = group_rms.iter().copied().fold(0.0f32, f32::max);
    let mut row_scale = if row_max_rms > 1e-12 {
        row_max_rms / (lut_rms * 255.0)
    } else {
        1e-10
    };

    let mut q_scales = vec![1u8; n_groups];
    for g in 0..n_groups {
        let ratio = if row_max_rms > 1e-20 {
            255.0 * (group_rms[g] / row_max_rms)
        } else {
            1.0
        };
        q_scales[g] = (ratio.round() as i32).clamp(1, 255) as u8;
    }

    let mut packed = vec![0u8; n_groups * grp_bytes];
    let mut decoded_all = vec![[0i8; FLIST_BLOCK]; n_groups];

    for g in 0..n_groups {
        let eff = row_scale * (q_scales[g] as f32);
        let (dec, _) = encode_flist_group128_with_eff(
            &groups[g],
            eff,
            half_bpw,
            beam_width,
            lut,
            &mut packed[g * grp_bytes..(g + 1) * grp_bytes],
        );
        decoded_all[g] = dec;
    }

    let mut final_mse = 0.0f64;
    let mut eff_opt = vec![0.0f64; n_groups];
    for cd_step in 0..2 {
        let mut max_eff = 0.0f64;
        for g in 0..n_groups {
            let mut num = 0.0f64;
            let mut den = 0.0f64;
            for j in 0..FLIST_BLOCK {
                let q = decoded_all[g][j] as f64;
                num += (groups[g][j] as f64) * q;
                den += q * q;
            }
            let e_g = if den > 1e-20 && num > 0.0 {
                num / den
            } else {
                (row_scale as f64) * (q_scales[g] as f64)
            };
            eff_opt[g] = e_g;
            if e_g > max_eff {
                max_eff = e_g;
            }
        }
        if max_eff > 1e-20 {
            let rsc = (max_eff / 255.0) as f32;
            row_scale = rsc;
            let rsc_d = rsc as f64;
            for g in 0..n_groups {
                q_scales[g] = ((eff_opt[g] / rsc_d).round() as i32).clamp(1, 255) as u8;
            }
        }
        final_mse = 0.0;
        for g in 0..n_groups {
            let eff = row_scale * (q_scales[g] as f32);
            if cd_step == 0 {
                let (dec, mse_g) = encode_flist_group128_with_eff(
                    &groups[g],
                    eff,
                    half_bpw,
                    beam_width,
                    lut,
                    &mut packed[g * grp_bytes..(g + 1) * grp_bytes],
                );
                decoded_all[g] = dec;
                final_mse += mse_g;
            } else {
                let eff_d = eff as f64;
                for j in 0..FLIST_BLOCK {
                    let d = (groups[g][j] as f64) - (decoded_all[g][j] as f64) * eff_d;
                    final_mse += d * d;
                }
            }
        }
    }

    (row_scale, q_scales, packed, final_mse, energy)
}

/// Data-Free MoE Heat Ranking + Pair-Coupled `(w13, w2)` `0.5 bpw` Mixed-Bit Allocation (#342).
///
/// Ranks all `n_layers * n_exp` experts by `heat = ||router_row||_2 * expert_energy` and assigns
/// `half_bpw ∈ {min_rung..=max_rung}` so the global average equals `target_half_bpw` while
/// protecting top-heat experts at higher precision and enforcing `(w13, w2)` pair coupling.
pub fn allocate_moe_half_bpw(
    heats: &[f64],
    target_half_bpw: f64,
    min_rung: u8,
    max_rung: u8,
) -> Vec<u8> {
    let n = heats.len();
    if n == 0 {
        return Vec::new();
    }
    let lo = min_rung.clamp(FLIST_MIN_HALF_BPW, FLIST_MAX_HALF_BPW);
    let hi = max_rung.clamp(lo, FLIST_MAX_HALF_BPW);
    let clamped = target_half_bpw.clamp(lo as f64, hi as f64);
    let base = clamped.floor() as u8;
    let mut alloc = vec![base; n];
    if base >= hi {
        return alloc;
    }

    // Sort expert indices descending by heat (tie-break by ascending index for 100% determinism).
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| heats[b].total_cmp(&heats[a]).then_with(|| a.cmp(&b)));

    let target_sum = (clamped * (n as f64)).round() as usize;
    let mut cur_sum = (base as usize) * n;

    // Upgrade top-heat experts by +0.5 bpw until exact budget is met; also spread ±0.5 bpw
    // between top-20% hottest and bottom-20% coldest when `lo < base < hi`.
    for &idx in &order {
        if cur_sum >= target_sum {
            break;
        }
        if alloc[idx] < hi {
            alloc[idx] += 1;
            cur_sum += 1;
        }
    }
    if base > lo && base < hi {
        let swap_cnt = n / 6;
        for k in 0..swap_cnt {
            let hot = order[k];
            let cold = order[n - 1 - k];
            if hot != cold && alloc[hot] < hi && alloc[cold] > lo {
                alloc[hot] += 1;
                alloc[cold] -= 1;
            }
        }
    }
    alloc
}

/// Pure-Rust FIPS-180-4 SHA-256 (`0` external crates) for deterministic pack manifests (#342).
pub struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Sha256 {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    pub fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for (i, &wi) in w.iter().enumerate() {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(Self::K[i])
                .wrapping_add(wi);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_len += data.len() as u64;
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let blk = self.buf;
                Self::compress(&mut self.state, &blk);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let blk: &[u8; 64] = data[..64].try_into().unwrap();
            Self::compress(&mut self.state, blk);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finalize_hex(mut self) -> String {
        let bit_len = self.total_len * 8;
        self.update(&[0x80]);
        if self.buf_len > 56 {
            let zeros = [0u8; 64];
            self.update(&zeros[..64 - self.buf_len]);
        }
        let zeros = [0u8; 56];
        self.update(&zeros[..56 - self.buf_len]);
        self.update(&bit_len.to_be_bytes());
        let mut s = String::with_capacity(64);
        for w in self.state {
            use core::fmt::Write as _;
            let _ = write!(&mut s, "{w:08x}");
        }
        s
    }
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

/// Packs per-group 2-bit Shifter exponents (`sh ∈ 0..=3`) LSB-first into bytes (`4` groups/byte).
pub fn pack_shifts_2bit(shifts: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; shifts.len().div_ceil(4)];
    for (g, &sv) in shifts.iter().enumerate() {
        out[g >> 2] |= (sv & 0x3) << ((g & 3) * 2);
    }
    out
}

/// Execution device for `leansonic quantize-flist` (Issue #381).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FlistQuantDevice {
    /// Automatically use CUDA GPU when available (and `beam <= 32`), falling back to CPU.
    #[default]
    Auto,
    /// Require CUDA GPU (returns an error if unavailable).
    Cuda,
    /// Force multi-threaded CPU execution.
    Cpu,
}

/// Configuration for `quantize_inkling2_bf16_to_flist` / `quantize_qwen38_bf16_to_flist`.
#[derive(Debug, Clone)]
pub struct FlistQuantConfig {
    /// Target average bits per weight across Routed MoE (`2.5`, `3.0`, `3.5`, or `4.0`).
    pub target_bpw: f64,
    /// Beam width for Weyl 16-bit trellis Viterbi search (default `8`; higher = slower, better SNR).
    pub beam_width: usize,
    /// Optional limit on layers to quantize (for fast smoke tests; `None` = all layers).
    pub max_layers: Option<usize>,
    /// Number of CPU worker threads (`0` = auto).
    pub threads: usize,
    /// Compute backend (`auto`, `cuda`, or `cpu`).
    pub device: FlistQuantDevice,
    /// Use FLIST v2 continuous 8-bit per-128-group scales (`q_g ∈ 1..=255`, default `true`)
    /// instead of legacy 2-bit power-of-2 shifts (`{1, 2, 4, 8}`).
    pub u8_group_scales: bool,
}

impl Default for FlistQuantConfig {
    fn default() -> Self {
        Self {
            target_bpw: 3.0,
            beam_width: 8,
            max_layers: None,
            threads: 0,
            device: FlistQuantDevice::Auto,
            u8_group_scales: true,
        }
    }
}

fn init_flist_gpu_quantizer(
    device: FlistQuantDevice,
    beam_width: usize,
    lut: &[i8; 256],
) -> Result<Option<crate::flist_quant_gpu::FlistGpuQuantizer>, String> {
    match device {
        FlistQuantDevice::Cpu => Ok(None),
        FlistQuantDevice::Cuda => {
            if beam_width > 32 {
                return Err(format!(
                    "CUDA FLIST quantizer supports --beam <= 32 (got {beam_width}); use --device cpu"
                ));
            }
            let gpu = crate::flist_quant_gpu::FlistGpuQuantizer::try_new(lut)?;
            eprintln!(
                "[quantize-flist] Using CUDA GPU backend on {} (bit-exact CPU==GPU)",
                gpu.device_name()
            );
            Ok(Some(gpu))
        }
        FlistQuantDevice::Auto => {
            if beam_width > 32 {
                return Ok(None);
            }
            match crate::flist_quant_gpu::FlistGpuQuantizer::try_new(lut) {
                Ok(gpu) => {
                    eprintln!(
                        "[quantize-flist] Auto-selected CUDA GPU backend on {} (bit-exact CPU==GPU)",
                        gpu.device_name()
                    );
                    Ok(Some(gpu))
                }
                Err(_) => Ok(None),
            }
        }
    }
}

/// Summary report returned by `quantize_inkling2_bf16_to_flist`.
#[derive(Debug, Clone)]
pub struct FlistQuantReport {
    pub layers_quantized: usize,
    pub avg_bpw: f64,
    pub total_moe_bytes: usize,
    pub snr_db: f64,
    pub output_sha256: String,
    pub elapsed_secs: f64,
}

/// Converts a BF16 `Inkling-2-Mini` Safetensors directory (e.g., `53.49 GB` sharded BF16) into
/// a self-contained, 128B-aligned Planar SoA FLIST Safetensors pack with SHA-256 manifest.
///
/// Non-MoE tensors (Attention, Router, Control, Norms, Embedding, Unembed, Vision) are preserved
/// byte-for-byte in original BF16/F32. Routed MoE (`w13_weight`, `w2_weight`) are quantized with
/// FWHT-128 + Weyl Golden-Angle 16-bit `INT8` Trellis + Shifter (`span <= 3`) + 2-Step CD polish.
pub fn quantize_inkling2_bf16_to_flist(
    input_dir: &Path,
    output_dir: &Path,
    cfg: &FlistQuantConfig,
) -> Result<FlistQuantReport, String> {
    let t0 = Instant::now();
    fs::create_dir_all(output_dir).map_err(|e| format!("mkdir {}: {e}", output_dir.display()))?;

    // Open all input safetensors shards deterministically
    let mut shard_paths = Vec::new();
    for entry in fs::read_dir(input_dir).map_err(|e| format!("read_dir: {e}"))? {
        let p = entry.map_err(|e| e.to_string())?.path();
        if p.extension().and_then(|s| s.to_str()) == Some("safetensors")
            && p.file_name().and_then(|s| s.to_str()) != Some("mtp.safetensors")
        {
            shard_paths.push(p);
        }
    }
    shard_paths.sort();
    if shard_paths.is_empty() {
        return Err(format!(
            "no .safetensors shards found in {}",
            input_dir.display()
        ));
    }
    let shards: Vec<MappedSafeTensors> = shard_paths
        .iter()
        .map(|p| MappedSafeTensors::open(p).map_err(|e| format!("open {}: {e}", p.display())))
        .collect::<Result<Vec<_>, _>>()?;

    // Copy non-safetensors metadata files (config.json, tokenizer*, tiktoken/, mtp.safetensors)
    for entry in fs::read_dir(input_dir).map_err(|e| e.to_string())? {
        let src = entry.map_err(|e| e.to_string())?.path();
        let name = src.file_name().unwrap().to_string_lossy().into_owned();
        if name.ends_with(".safetensors") && name != "mtp.safetensors" {
            continue;
        }
        if name == "model.safetensors.index.json" {
            continue;
        }
        let dst = output_dir.join(&name);
        if src.is_dir() {
            fs::create_dir_all(&dst).map_err(|e| e.to_string())?;
            for sub in fs::read_dir(&src).map_err(|e| e.to_string())? {
                let sp = sub.map_err(|e| e.to_string())?.path();
                if sp.is_file() {
                    let _ = fs::copy(&sp, dst.join(sp.file_name().unwrap()));
                }
            }
        } else if src.is_file() {
            let _ = fs::copy(&src, &dst);
        }
    }

    let lut = build_flist_gauss_i8_lut();
    let gpu_quant = init_flist_gpu_quantizer(cfg.device, cfg.beam_width, &lut)?;
    let n_layers = cfg.max_layers.unwrap_or(24).min(24);
    let n_exp = 128usize;

    // Helper to locate a tensor across shards
    let find_tensor =
        |name: &str| -> Option<(&MappedSafeTensors, crate::safetensors::TensorView<'_>)> {
            for s in &shards {
                if let Some(v) = s.get(name) {
                    return Some((s, v));
                }
            }
            None
        };

    // 1. Data-Free Loop-Aware MoE Heat Ranking across all `n_layers * n_exp` experts.
    // Inkling-2-Mini has 24 physical layers executed as 48 logical layers:
    //   - `L0..7`   (1× entry pass; `L0` directly shapes input representations)
    //   - `L8..15`  (4× looped middle cycle — quantization error compounds 4× per token!)
    //   - `L16..23` (1× exit pass; `L23` directly shapes final logits)
    // Per-layer mean-normalize router L2 norms so no layer is starved by raw norm scale, then
    // apply a loop-aware sensitivity prior that concentrates higher-bit rungs (`3.5–4.0 bpw`) on
    // the 4× looped `L8..15` core and boundary layers `L0`/`L23`, while keeping single-pass
    // `L1..7`/`L16..22` compact (`2.5–3.0 bpw`) so the full model stays 100% resident in 16 GB.
    let mut heats = vec![1.0f64; n_layers * n_exp];
    for il in 0..n_layers {
        let gate_name = format!("model.llm.layers.{il}.mlp.gate.weight");
        if let Some((_, gv)) = find_tensor(&gate_name) {
            if gv.dtype == "F32" && gv.shape == [n_exp, 2304] {
                let gf = gv.as_f32_slice();
                for e in 0..n_exp {
                    let row = &gf[e * 2304..(e + 1) * 2304];
                    let norm2: f64 = row.iter().map(|&v| (v as f64) * (v as f64)).sum();
                    heats[il * n_exp + e] = norm2.sqrt().max(1e-6);
                }
            }
        }
        let layer_slice = &mut heats[il * n_exp..(il + 1) * n_exp];
        let mean_h = (layer_slice.iter().sum::<f64>() / (n_exp as f64)).max(1e-6);
        let layer_boost = if (8..16).contains(&il) {
            1.60 // 4× looped middle cycle
        } else if il == 0 || il + 1 == n_layers {
            1.25 // entry / exit boundary layers
        } else {
            1.00 // 1× pass outer layers
        };
        for h in layer_slice.iter_mut() {
            *h = (*h / mean_h) * layer_boost;
        }
    }
    let target_half_bpw =
        (cfg.target_bpw * 2.0).clamp(FLIST_MIN_HALF_BPW as f64, FLIST_MAX_HALF_BPW as f64);
    // Avoid `2.0 bpw` SNR cliffs whenever targeting `>= 2.75 bpw`, avoid `2.5 bpw` outliers
    // whenever targeting `>= 3.45 bpw` (16 GB loop-aware), and support `4.0..=6.0 bpw`
    // near-lossless 32 GB profiles (`target_bpw = 6.0` => 100% uniform `half_bpw = 12`).
    let (min_rung, max_rung) = if target_half_bpw >= 11.8 {
        (12u8, 12u8)
    } else if target_half_bpw >= 8.1 {
        (8u8, FLIST_MAX_HALF_BPW)
    } else if target_half_bpw >= 6.9 {
        (6u8, 8u8)
    } else if target_half_bpw >= 5.5 {
        (5u8, 8u8)
    } else {
        (FLIST_MIN_HALF_BPW, 8u8)
    };
    let alloc = allocate_moe_half_bpw(&heats, target_half_bpw, min_rung, max_rung);
    let avg_bpw = alloc.iter().map(|&h| h as f64 * 0.5).sum::<f64>() / (alloc.len().max(1) as f64);

    // 2. Quantize MoE experts in parallel (`std::thread::scope`, 0 external crates!)
    let n_threads = if cfg.threads == 0 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(8)
    } else {
        cfg.threads
    };

    struct QuantizedTensor {
        name: String,
        dtype: String,
        shape: Vec<usize>,
        data: Vec<u8>,
    }

    let mut out_tensors: Vec<QuantizedTensor> = Vec::new();
    let mut total_moe_bytes = 0usize;
    let mut total_mse = 0.0f64;
    let mut total_energy = 0.0f64;

    for il in 0..n_layers {
        for (w_name, rows, cols) in [
            ("w13_weight", 2304usize, 2304usize),
            ("w2_weight", 2304usize, 1152usize),
        ] {
            let full_name = format!("model.llm.layers.{il}.mlp.experts.{w_name}");
            let Some((_, tv)) = find_tensor(&full_name) else {
                continue;
            };
            if tv.dtype != "BF16" || tv.shape != [n_exp, rows, cols] {
                return Err(format!(
                    "expected BF16 [{n_exp}, {rows}, {cols}] for {full_name}, got {} {:?}",
                    tv.dtype, tv.shape
                ));
            }
            let bf16_all = tv.as_u16_slice();
            let n_groups = cols / FLIST_BLOCK;
            let shift_bytes_per_row = if cfg.u8_group_scales {
                n_groups // FLIST v2: 1 byte continuous u8 group scale per 128-group
            } else {
                n_groups.div_ceil(4) // FLIST v1: 2 bits power-of-2 shift per group
            };

            // Per-expert output containers
            let mut exp_codes: Vec<Vec<u8>> = vec![Vec::new(); n_exp];
            let mut exp_shifts: Vec<Vec<u8>> = vec![Vec::new(); n_exp];
            let mut exp_scales: Vec<Vec<f32>> = vec![Vec::new(); n_exp];
            let mut exp_mse = vec![0.0f64; n_exp];
            let mut exp_energy = vec![0.0f64; n_exp];

            if let Some(gpu) = gpu_quant.as_ref() {
                for e in 0..n_exp {
                    let half_bpw = alloc[il * n_exp + e];
                    let exp_slice = &bf16_all[e * rows * cols..(e + 1) * rows * cols];
                    let out = gpu.quantize_bf16_matrix_with_scale_mode(
                        exp_slice,
                        rows,
                        cols,
                        half_bpw,
                        cfg.beam_width,
                        cfg.u8_group_scales,
                    )?;
                    exp_codes[e] = out.codes;
                    exp_shifts[e] = out.shifts_packed;
                    exp_scales[e] = out.row_scales;
                    exp_mse[e] = out.mse;
                    exp_energy[e] = out.energy;
                }
            } else {
                let next_exp = AtomicUsize::new(0);
                let u8_scales = cfg.u8_group_scales;
                std::thread::scope(|s| {
                    let ec_ptr = exp_codes.as_mut_ptr() as usize;
                    let esh_ptr = exp_shifts.as_mut_ptr() as usize;
                    let esc_ptr = exp_scales.as_mut_ptr() as usize;
                    let em_ptr = exp_mse.as_mut_ptr() as usize;
                    let ee_ptr = exp_energy.as_mut_ptr() as usize;
                    let next_ref = &next_exp;
                    let alloc_ref = &alloc;
                    for _ in 0..n_threads {
                        s.spawn(move || loop {
                            let e = next_ref.fetch_add(1, Ordering::Relaxed);
                            if e >= n_exp {
                                break;
                            }
                            let half_bpw = alloc_ref[il * n_exp + e];
                            let grp_bytes = flist_group128_bytes(half_bpw);
                            let mut codes = Vec::with_capacity(rows * n_groups * grp_bytes);
                            let mut shifts_packed = vec![0u8; rows * shift_bytes_per_row];
                            let mut scales = Vec::with_capacity(rows);
                            let mut mse_e = 0.0f64;
                            let mut eng_e = 0.0f64;
                            let exp_slice = &bf16_all[e * rows * cols..(e + 1) * rows * cols];
                            for r in 0..rows {
                                let row_bf16 = &exp_slice[r * cols..(r + 1) * cols];
                                let (sc, sh, pk, mse_r, eng_r) = if u8_scales {
                                    quantize_bf16_row_flist_u8(
                                        row_bf16,
                                        half_bpw,
                                        cfg.beam_width,
                                        &lut,
                                    )
                                } else {
                                    quantize_bf16_row_flist(
                                        row_bf16,
                                        half_bpw,
                                        cfg.beam_width,
                                        &lut,
                                    )
                                };
                                scales.push(sc);
                                codes.extend_from_slice(&pk);
                                if u8_scales {
                                    shifts_packed
                                        [r * shift_bytes_per_row..(r + 1) * shift_bytes_per_row]
                                        .copy_from_slice(&sh);
                                } else {
                                    for (g, &sv) in sh.iter().enumerate() {
                                        shifts_packed[r * shift_bytes_per_row + (g >> 2)] |=
                                            (sv & 0x3) << ((g & 3) * 2);
                                    }
                                }
                                mse_e += mse_r;
                                eng_e += eng_r;
                            }
                            unsafe {
                                *(ec_ptr as *mut Vec<u8>).add(e) = codes;
                                *(esh_ptr as *mut Vec<u8>).add(e) = shifts_packed;
                                *(esc_ptr as *mut Vec<f32>).add(e) = scales;
                                *(em_ptr as *mut f64).add(e) = mse_e;
                                *(ee_ptr as *mut f64).add(e) = eng_e;
                            }
                        });
                    }
                });
            }

            // Pack into 128B-aligned Planar SoA buffers
            let mut offsets = Vec::with_capacity(n_exp + 1);
            let mut flat_codes = Vec::new();
            let mut flat_shifts = Vec::new();
            let mut flat_scales = Vec::with_capacity(n_exp * rows * 4);
            let mut half_bpws = Vec::with_capacity(n_exp);

            for e in 0..n_exp {
                // 128-byte alignment per expert
                while flat_codes.len() % 128 != 0 {
                    flat_codes.push(0);
                }
                offsets.push(flat_codes.len() as u64);
                flat_codes.extend_from_slice(&exp_codes[e]);
                flat_shifts.extend_from_slice(&exp_shifts[e]);
                for &sc in &exp_scales[e] {
                    flat_scales.extend_from_slice(&sc.to_le_bytes());
                }
                half_bpws.push(alloc[il * n_exp + e]);
                total_mse += exp_mse[e];
                total_energy += exp_energy[e];
            }
            while flat_codes.len() % 128 != 0 {
                flat_codes.push(0);
            }
            offsets.push(flat_codes.len() as u64);
            let offsets_bytes: Vec<u8> = offsets.iter().flat_map(|v| v.to_le_bytes()).collect();

            total_moe_bytes += flat_codes.len()
                + flat_shifts.len()
                + flat_scales.len()
                + half_bpws.len()
                + offsets_bytes.len();

            out_tensors.push(QuantizedTensor {
                name: format!("{full_name}.flist_v1.codes"),
                dtype: "U8".into(),
                shape: vec![flat_codes.len()],
                data: flat_codes,
            });
            out_tensors.push(QuantizedTensor {
                name: format!("{full_name}.flist_v1.shifts"),
                dtype: "U8".into(),
                shape: vec![n_exp, rows, shift_bytes_per_row],
                data: flat_shifts,
            });
            out_tensors.push(QuantizedTensor {
                name: format!("{full_name}.flist_v1.scales"),
                dtype: "F32".into(),
                shape: vec![n_exp, rows],
                data: flat_scales,
            });
            out_tensors.push(QuantizedTensor {
                name: format!("{full_name}.flist_v1.half_bpw"),
                dtype: "U8".into(),
                shape: vec![n_exp],
                data: half_bpws,
            });
            out_tensors.push(QuantizedTensor {
                name: format!("{full_name}.flist_v1.offsets"),
                dtype: "U64".into(),
                shape: vec![n_exp + 1],
                data: offsets_bytes,
            });
        }
        eprintln!(
            "[flist-quant] layer {}/{} done ({:.1}s, MoE packed {:.2} GiB)",
            il + 1,
            n_layers,
            t0.elapsed().as_secs_f64(),
            total_moe_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
        );
    }

    // 3. Emit deterministic Safetensors pack (`model-00001-of-00001.safetensors`) + SHA-256
    // Collect non-MoE tensors in sorted key order so output is 100% byte-identical across runs.
    let mut passthrough_keys: Vec<(String, usize)> = Vec::new();
    for (si, s) in shards.iter().enumerate() {
        for k in s.tensor_names() {
            let is_quantized_moe = (0..n_layers).any(|il| {
                k == format!("model.llm.layers.{il}.mlp.experts.w13_weight")
                    || k == format!("model.llm.layers.{il}.mlp.experts.w2_weight")
            });
            if !is_quantized_moe {
                passthrough_keys.push((k.to_string(), si));
            }
        }
    }
    passthrough_keys.sort_by(|a, b| a.0.cmp(&b.0));

    // Build Safetensors JSON header
    let mut header_entries = Vec::new();
    let mut cursor = 0usize;
    let align128 = |x: usize| (x + 127) & !127;

    enum WriteSource {
        Quantized(usize),
        Passthrough(usize, String),
    }
    let mut write_plan: Vec<(usize, WriteSource)> = Vec::new();
    for (qi, qt) in out_tensors.iter().enumerate() {
        let start = align128(cursor);
        let end = start + qt.data.len();
        cursor = end;
        let shape_s = qt
            .shape
            .iter()
            .map(|v| v.to_string())
            .collect::<Vec<_>>()
            .join(",");
        header_entries.push(format!(
            "\"{}\":{{\"dtype\":\"{}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
            qt.name, qt.dtype, shape_s, start, end
        ));
        write_plan.push((start, WriteSource::Quantized(qi)));
    }
    for (k, si) in &passthrough_keys {
        let tv = shards[*si].get(k).unwrap();
        let start = align128(cursor);
        let end = start + tv.data.len();
        cursor = end;
        let shape_s = tv
            .shape
            .iter()
            .map(|v| v.to_string())
            .collect::<Vec<_>>()
            .join(",");
        header_entries.push(format!(
            "\"{}\":{{\"dtype\":\"{}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
            k, tv.dtype, shape_s, start, end
        ));
        write_plan.push((start, WriteSource::Passthrough(*si, k.clone())));
    }

    let header_json = format!(
        "{{\"__metadata__\":{{\"format\":\"flist_v1\",\"avg_bpw\":\"{:.3}\"}},{}}}",
        avg_bpw,
        header_entries.join(",")
    );
    let mut header_bytes = header_json.into_bytes();
    while (8 + header_bytes.len()) % 128 != 0 {
        header_bytes.push(b' ');
    }

    let out_st_path = output_dir.join("model-00001-of-00001.safetensors");
    let mut writer = BufWriter::with_capacity(
        4 * 1024 * 1024,
        File::create(&out_st_path).map_err(|e| format!("create {}: {e}", out_st_path.display()))?,
    );
    let mut hasher = Sha256::new();

    let hdr_len_le = (header_bytes.len() as u64).to_le_bytes();
    writer.write_all(&hdr_len_le).map_err(|e| e.to_string())?;
    hasher.update(&hdr_len_le);
    writer.write_all(&header_bytes).map_err(|e| e.to_string())?;
    hasher.update(&header_bytes);

    let zeros128 = [0u8; 128];
    let mut written = 0usize;
    for (start, src) in write_plan {
        if start > written {
            let pad = start - written;
            writer
                .write_all(&zeros128[..pad])
                .map_err(|e| e.to_string())?;
            hasher.update(&zeros128[..pad]);
            written += pad;
        }
        let slice: &[u8] = match src {
            WriteSource::Quantized(qi) => &out_tensors[qi].data,
            WriteSource::Passthrough(si, ref key) => shards[si].get(key).unwrap().data,
        };
        writer.write_all(slice).map_err(|e| e.to_string())?;
        hasher.update(slice);
        written += slice.len();
    }
    writer.flush().map_err(|e| e.to_string())?;

    let output_sha256 = hasher.finalize_hex();
    let snr_db = if total_mse > 1e-20 && total_energy > 0.0 {
        10.0 * (total_energy / total_mse).log10()
    } else {
        99.0
    };
    let elapsed_secs = t0.elapsed().as_secs_f64();

    let fmt_tag = if cfg.u8_group_scales {
        "flist_v2"
    } else {
        "flist_v1"
    };
    let manifest = format!(
        "{{\n  \"format\": \"{}\",\n  \"layers_quantized\": {},\n  \"avg_bpw\": {:.4},\n  \"beam_width\": {},\n  \"total_moe_bytes\": {},\n  \"snr_db\": {:.3},\n  \"sha256\": \"{}\"\n}}\n",
        fmt_tag, n_layers, avg_bpw, cfg.beam_width, total_moe_bytes, snr_db, output_sha256
    );
    fs::write(output_dir.join("flist_manifest.json"), manifest)
        .map_err(|e| format!("write manifest: {e}"))?;

    Ok(FlistQuantReport {
        layers_quantized: n_layers,
        avg_bpw,
        total_moe_bytes,
        snr_db,
        output_sha256,
        elapsed_secs,
    })
}

/// Write a single 128B-aligned Safetensors file from `(name, dtype, shape, data)` entries.
fn write_safetensors_128b(
    path: &Path,
    meta_json: &str,
    entries: &[(&str, &str, &[usize], &[u8])],
) -> Result<String, String> {
    let mut header_entries = Vec::with_capacity(entries.len());
    let mut offsets = Vec::with_capacity(entries.len());
    let mut cursor = 0usize;
    let align128 = |x: usize| (x + 127) & !127;

    for &(name, dtype, shape, data) in entries {
        let start = align128(cursor);
        let end = start + data.len();
        cursor = end;
        let shape_s = shape
            .iter()
            .map(|v| v.to_string())
            .collect::<Vec<_>>()
            .join(",");
        header_entries.push(format!(
            "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{shape_s}],\"data_offsets\":[{start},{end}]}}"
        ));
        offsets.push(start);
    }

    let header_json = if meta_json.is_empty() {
        format!("{{{}}}", header_entries.join(","))
    } else if header_entries.is_empty() {
        format!("{{\"__metadata__\":{{{meta_json}}}}}")
    } else {
        format!(
            "{{\"__metadata__\":{{{meta_json}}},{}}}",
            header_entries.join(",")
        )
    };
    let mut header_bytes = header_json.into_bytes();
    while (8 + header_bytes.len()) % 128 != 0 {
        header_bytes.push(b' ');
    }

    let tmp_path = path.with_extension("safetensors.tmp");
    let mut writer = BufWriter::with_capacity(
        4 * 1024 * 1024,
        File::create(&tmp_path).map_err(|e| format!("create {}: {e}", tmp_path.display()))?,
    );
    let mut hasher = Sha256::new();
    let hdr_len_le = (header_bytes.len() as u64).to_le_bytes();
    writer.write_all(&hdr_len_le).map_err(|e| e.to_string())?;
    hasher.update(&hdr_len_le);
    writer.write_all(&header_bytes).map_err(|e| e.to_string())?;
    hasher.update(&header_bytes);

    let zeros128 = [0u8; 128];
    let mut written = 0usize;
    for (i, &(_, _, _, data)) in entries.iter().enumerate() {
        let start = offsets[i];
        if start > written {
            let pad = start - written;
            writer
                .write_all(&zeros128[..pad])
                .map_err(|e| e.to_string())?;
            hasher.update(&zeros128[..pad]);
            written += pad;
        }
        writer.write_all(data).map_err(|e| e.to_string())?;
        hasher.update(data);
        written += data.len();
    }
    writer.flush().map_err(|e| e.to_string())?;
    drop(writer);
    fs::rename(&tmp_path, path).map_err(|e| format!("rename {}: {e}", path.display()))?;
    Ok(hasher.finalize_hex())
}

/// Minimal parser for `model.safetensors.index.json` `weight_map` (zero external crates).
fn parse_weight_map_json(json: &str) -> std::collections::BTreeMap<String, String> {
    let mut map = std::collections::BTreeMap::new();
    let Some(pos) = json.find("\"weight_map\"") else {
        return map;
    };
    let rest = &json[pos..];
    let Some(open) = rest.find('{') else {
        return map;
    };
    let body = &rest[open + 1..];
    let Some(close) = body.find('}') else {
        return map;
    };
    let inner = &body[..close];
    let bytes = inner.as_bytes();
    let mut i = 0usize;
    let parse_str = |idx: &mut usize| -> Option<String> {
        while *idx < bytes.len() && bytes[*idx] != b'"' {
            *idx += 1;
        }
        if *idx >= bytes.len() {
            return None;
        }
        *idx += 1;
        let start = *idx;
        while *idx < bytes.len() && bytes[*idx] != b'"' {
            *idx += 1;
        }
        if *idx >= bytes.len() {
            return None;
        }
        let s = String::from_utf8_lossy(&bytes[start..*idx]).into_owned();
        *idx += 1;
        Some(s)
    };
    while i < bytes.len() {
        let Some(k) = parse_str(&mut i) else {
            break;
        };
        let Some(v) = parse_str(&mut i) else {
            break;
        };
        map.insert(k, v);
    }
    map
}

/// Quantize `Qwen3.8-Flash-Next` Official BF16 MoE weights (`48` layers × `512` experts)
/// into a self-contained `FLIST v1` (`3.0 bpw`) pack, combining non-MoE dense/Engram/MTP
/// tensors from `base_q38_dir` with per-layer FLIST MoE shards (`q38-flist-moe-L{00..47}.safetensors`).
pub fn quantize_qwen38_bf16_to_flist(
    bf16_dir: &Path,
    base_q38_dir: &Path,
    output_dir: &Path,
    cfg: &FlistQuantConfig,
) -> Result<FlistQuantReport, String> {
    let t0 = Instant::now();
    fs::create_dir_all(output_dir).map_err(|e| format!("mkdir {}: {e}", output_dir.display()))?;

    let bf16_index_path = bf16_dir.join("model.safetensors.index.json");
    let bf16_index_str = fs::read_to_string(&bf16_index_path)
        .map_err(|e| format!("read {}: {e}", bf16_index_path.display()))?;
    let bf16_map = parse_weight_map_json(&bf16_index_str);
    if bf16_map.is_empty() {
        return Err(format!("empty weight_map in {}", bf16_index_path.display()));
    }

    let n_layers = cfg.max_layers.unwrap_or(48).min(48);
    let n_exp = 512usize;
    let hidden = 2560usize;
    let lut = build_flist_gauss_i8_lut();

    // 1. Data-Free MoE Heat Ranking across all `n_layers * 512` experts from BF16 router weights
    let mut heats = vec![1.0f64; n_layers * n_exp];
    {
        let mut shard_cache: std::collections::HashMap<String, MappedSafeTensors> =
            std::collections::HashMap::new();
        for il in 0..n_layers {
            let gate_key = format!("model.language_model.layers.{il}.mlp.gate.weight");
            let Some(fname) = bf16_map.get(&gate_key) else {
                continue;
            };
            if !shard_cache.contains_key(fname) {
                let st = MappedSafeTensors::open(bf16_dir.join(fname))
                    .map_err(|e| format!("open {fname}: {e}"))?;
                shard_cache.insert(fname.clone(), st);
            }
            if let Some(gv) = shard_cache.get(fname).and_then(|s| s.get(&gate_key)) {
                if gv.shape == [n_exp, hidden] {
                    if gv.dtype == "F32" {
                        let gf = gv.as_f32_slice();
                        for e in 0..n_exp {
                            let row = &gf[e * hidden..(e + 1) * hidden];
                            let norm2: f64 = row.iter().map(|&v| (v as f64) * (v as f64)).sum();
                            heats[il * n_exp + e] = norm2.sqrt().max(1e-6);
                        }
                    } else if gv.dtype == "BF16" {
                        let gb = gv.as_u16_slice();
                        for e in 0..n_exp {
                            let row = &gb[e * hidden..(e + 1) * hidden];
                            let norm2: f64 = row
                                .iter()
                                .map(|&u| {
                                    let v = f32::from_bits((u as u32) << 16) as f64;
                                    v * v
                                })
                                .sum();
                            heats[il * n_exp + e] = norm2.sqrt().max(1e-6);
                        }
                    }
                }
            }
            // Per-layer mean-normalize router L2 norms so late layers (which naturally have
            // smaller raw router norms than mid layers) are never starved, then apply a U-shape
            // sensitivity prior protecting `L0..3` and `L42..47` (directly governing embeddings
            // and final logits).
            let layer_slice = &mut heats[il * n_exp..(il + 1) * n_exp];
            let mean_h = (layer_slice.iter().sum::<f64>() / (n_exp as f64)).max(1e-6);
            let layer_boost = if il < 4 {
                1.25
            } else if il >= n_layers.saturating_sub(6) {
                1.30
            } else {
                1.0
            };
            for h in layer_slice.iter_mut() {
                *h = (*h / mean_h) * layer_boost;
            }
            // Keep cache small
            if shard_cache.len() > 8 {
                shard_cache.clear();
            }
        }
    }

    let target_half_bpw =
        (cfg.target_bpw * 2.0).clamp(FLIST_MIN_HALF_BPW as f64, FLIST_MAX_HALF_BPW as f64);
    // Clamp Qwen3.8 mixed-bit rungs to `[2.5, 3.5]` bpw when targeting `3.0 bpw` and to
    // `[3.0, 4.0]` bpw when targeting `3.5 bpw` (eliminating `2.0/2.5 bpw` SNR cliffs while
    // keeping 100% of experts on the fast unrolled sm_120a decoders).
    let (min_rung, max_rung) = if (target_half_bpw - 6.0).abs() <= 0.51 {
        (5u8, 7u8)
    } else if (target_half_bpw - 7.0).abs() <= 0.51 {
        (6u8, 8u8)
    } else {
        (FLIST_MIN_HALF_BPW, FLIST_MAX_HALF_BPW)
    };
    let alloc = allocate_moe_half_bpw(&heats, target_half_bpw, min_rung, max_rung);
    let avg_bpw = alloc.iter().map(|&h| h as f64 * 0.5).sum::<f64>() / (alloc.len().max(1) as f64);

    let n_threads = if cfg.threads == 0 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(8)
    } else {
        cfg.threads
    };

    let gpu_quant = init_flist_gpu_quantizer(cfg.device, cfg.beam_width, &lut)?;

    // 2. Quantize each layer's 512 experts and stream directly to `q38-flist-moe-L{il:02}.safetensors`
    let mut index_entries: Vec<(String, String)> = Vec::new();
    let mut total_moe_bytes = 0usize;
    let mut total_mse = 0.0f64;
    let mut total_energy = 0.0f64;
    let mut manifest_hasher = Sha256::new();

    for il in 0..n_layers {
        let shard_name = format!("q38-flist-moe-L{il:02}.safetensors");
        let shard_path = output_dir.join(&shard_name);

        let mut layer_tensors: Vec<(String, String, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut layer_mse = 0.0f64;
        let mut layer_eng = 0.0f64;

        for (src_w, dst_w, rows, cols) in [
            ("gate_up_proj", "w13_weight", 1280usize, 2560usize),
            ("down_proj", "w2_weight", 2560usize, 640usize),
        ] {
            let src_key = format!("model.language_model.layers.{il}.mlp.experts.{src_w}");
            let fname = bf16_map
                .get(&src_key)
                .ok_or_else(|| format!("missing {src_key} in BF16 index"))?;
            let st = MappedSafeTensors::open(bf16_dir.join(fname))
                .map_err(|e| format!("open {fname}: {e}"))?;
            let tv = st
                .get(&src_key)
                .ok_or_else(|| format!("missing {src_key} in {fname}"))?;
            if tv.dtype != "BF16" || tv.shape != [n_exp, rows, cols] {
                return Err(format!(
                    "expected BF16 [{n_exp}, {rows}, {cols}] for {src_key}, got {} {:?}",
                    tv.dtype, tv.shape
                ));
            }
            let bf16_all = tv.as_u16_slice();
            let n_groups = cols / FLIST_BLOCK;
            let shift_bytes_per_row = if cfg.u8_group_scales {
                n_groups
            } else {
                n_groups.div_ceil(4)
            };

            let mut exp_codes: Vec<Vec<u8>> = vec![Vec::new(); n_exp];
            let mut exp_shifts: Vec<Vec<u8>> = vec![Vec::new(); n_exp];
            let mut exp_scales: Vec<Vec<f32>> = vec![Vec::new(); n_exp];
            let mut exp_mse = vec![0.0f64; n_exp];
            let mut exp_energy = vec![0.0f64; n_exp];

            if let Some(gpu) = gpu_quant.as_ref() {
                for e in 0..n_exp {
                    let half_bpw = alloc[il * n_exp + e];
                    let exp_slice = &bf16_all[e * rows * cols..(e + 1) * rows * cols];
                    let out = gpu.quantize_bf16_matrix_with_scale_mode(
                        exp_slice,
                        rows,
                        cols,
                        half_bpw,
                        cfg.beam_width,
                        cfg.u8_group_scales,
                    )?;
                    exp_codes[e] = out.codes;
                    exp_shifts[e] = out.shifts_packed;
                    exp_scales[e] = out.row_scales;
                    exp_mse[e] = out.mse;
                    exp_energy[e] = out.energy;
                }
            } else {
                let next_exp = AtomicUsize::new(0);
                let u8_scales = cfg.u8_group_scales;
                std::thread::scope(|s| {
                    let ec_ptr = exp_codes.as_mut_ptr() as usize;
                    let esh_ptr = exp_shifts.as_mut_ptr() as usize;
                    let esc_ptr = exp_scales.as_mut_ptr() as usize;
                    let em_ptr = exp_mse.as_mut_ptr() as usize;
                    let ee_ptr = exp_energy.as_mut_ptr() as usize;
                    let next_ref = &next_exp;
                    let alloc_ref = &alloc;
                    for _ in 0..n_threads {
                        s.spawn(move || loop {
                            let e = next_ref.fetch_add(1, Ordering::Relaxed);
                            if e >= n_exp {
                                break;
                            }
                            let half_bpw = alloc_ref[il * n_exp + e];
                            let grp_bytes = flist_group128_bytes(half_bpw);
                            let mut codes = Vec::with_capacity(rows * n_groups * grp_bytes);
                            let mut shifts_packed = vec![0u8; rows * shift_bytes_per_row];
                            let mut scales = Vec::with_capacity(rows);
                            let mut mse_e = 0.0f64;
                            let mut eng_e = 0.0f64;
                            let exp_slice = &bf16_all[e * rows * cols..(e + 1) * rows * cols];
                            for r in 0..rows {
                                let row_bf16 = &exp_slice[r * cols..(r + 1) * cols];
                                let (sc, sh, pk, mse_r, eng_r) = if u8_scales {
                                    quantize_bf16_row_flist_u8(
                                        row_bf16,
                                        half_bpw,
                                        cfg.beam_width,
                                        &lut,
                                    )
                                } else {
                                    quantize_bf16_row_flist(
                                        row_bf16,
                                        half_bpw,
                                        cfg.beam_width,
                                        &lut,
                                    )
                                };
                                scales.push(sc);
                                codes.extend_from_slice(&pk);
                                if u8_scales {
                                    shifts_packed
                                        [r * shift_bytes_per_row..(r + 1) * shift_bytes_per_row]
                                        .copy_from_slice(&sh);
                                } else {
                                    for (g, &sv) in sh.iter().enumerate() {
                                        shifts_packed[r * shift_bytes_per_row + (g >> 2)] |=
                                            (sv & 0x3) << ((g & 3) * 2);
                                    }
                                }
                                mse_e += mse_r;
                                eng_e += eng_r;
                            }
                            unsafe {
                                *(ec_ptr as *mut Vec<u8>).add(e) = codes;
                                *(esh_ptr as *mut Vec<u8>).add(e) = shifts_packed;
                                *(esc_ptr as *mut Vec<f32>).add(e) = scales;
                                *(em_ptr as *mut f64).add(e) = mse_e;
                                *(ee_ptr as *mut f64).add(e) = eng_e;
                            }
                        });
                    }
                });
            }

            let mut offsets = Vec::with_capacity(n_exp + 1);
            let mut flat_codes = Vec::new();
            let mut flat_shifts = Vec::new();
            let mut flat_scales = Vec::with_capacity(n_exp * rows * 4);
            let mut half_bpws = Vec::with_capacity(n_exp);

            for e in 0..n_exp {
                while flat_codes.len() % 128 != 0 {
                    flat_codes.push(0);
                }
                offsets.push(flat_codes.len() as u64);
                flat_codes.extend_from_slice(&exp_codes[e]);
                flat_shifts.extend_from_slice(&exp_shifts[e]);
                for &sc in &exp_scales[e] {
                    flat_scales.extend_from_slice(&sc.to_le_bytes());
                }
                half_bpws.push(alloc[il * n_exp + e]);
                layer_mse += exp_mse[e];
                layer_eng += exp_energy[e];
            }
            while flat_codes.len() % 128 != 0 {
                flat_codes.push(0);
            }
            offsets.push(flat_codes.len() as u64);
            let offsets_bytes: Vec<u8> = offsets.iter().flat_map(|v| v.to_le_bytes()).collect();

            total_moe_bytes += flat_codes.len()
                + flat_shifts.len()
                + flat_scales.len()
                + half_bpws.len()
                + offsets_bytes.len();

            let dst_base = format!("language_model.model.layers.{il}.mlp.switch_mlp.{dst_w}");
            for (suffix, dtype, shape, data) in [
                ("codes", "U8", vec![flat_codes.len()], flat_codes),
                (
                    "shifts",
                    "U8",
                    vec![n_exp, rows, shift_bytes_per_row],
                    flat_shifts,
                ),
                ("scales", "F32", vec![n_exp, rows], flat_scales),
                ("half_bpw", "U8", vec![n_exp], half_bpws),
                ("offsets", "U64", vec![n_exp + 1], offsets_bytes),
            ] {
                let k = format!("{dst_base}.flist_v1.{suffix}");
                index_entries.push((k.clone(), shard_name.clone()));
                layer_tensors.push((k, dtype.to_string(), shape, data));
            }
        }

        let entry_refs: Vec<(&str, &str, &[usize], &[u8])> = layer_tensors
            .iter()
            .map(|(k, dt, sh, d)| (k.as_str(), dt.as_str(), sh.as_slice(), d.as_slice()))
            .collect();
        let meta =
            format!("\"format\":\"q38_flist_v1\",\"layer\":\"{il}\",\"avg_bpw\":\"{avg_bpw:.3}\"");
        let layer_sha = write_safetensors_128b(&shard_path, &meta, &entry_refs)?;
        manifest_hasher.update(layer_sha.as_bytes());

        total_mse += layer_mse;
        total_energy += layer_eng;
        let layer_snr = if layer_mse > 1e-20 && layer_eng > 0.0 {
            10.0 * (layer_eng / layer_mse).log10()
        } else {
            99.0
        };
        eprintln!(
            "[q38-flist-quant] layer {}/{} done ({:.1}s, layer SNR {:.2} dB, MoE {:.2} GiB)",
            il + 1,
            n_layers,
            t0.elapsed().as_secs_f64(),
            layer_snr,
            total_moe_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
        );
    }

    // 3. Copy metadata + non-`switch_mlp` dense/Engram/MTP shards from `base_q38_dir`
    for entry in fs::read_dir(base_q38_dir).map_err(|e| format!("read_dir base: {e}"))? {
        let src = entry.map_err(|e| e.to_string())?.path();
        let name = src.file_name().unwrap().to_string_lossy().into_owned();
        if !src.is_file() {
            continue;
        }
        if name == "model.safetensors.index.json"
            || (name.starts_with("model-") && name.ends_with(".safetensors"))
            || name.ends_with(".safetensors.q38")
            || name == "q38-pack-v1.json"
        {
            continue;
        }
        let _ = fs::copy(&src, output_dir.join(&name));
    }

    let mut base_shards = Vec::new();
    for entry in fs::read_dir(base_q38_dir).map_err(|e| format!("read_dir base: {e}"))? {
        let p = entry.map_err(|e| e.to_string())?.path();
        let name = p.file_name().unwrap().to_string_lossy().into_owned();
        if name.starts_with("model-") && name.ends_with(".safetensors") {
            base_shards.push(p);
        }
    }
    base_shards.sort();
    for (si, sp) in base_shards.iter().enumerate() {
        let st = MappedSafeTensors::open(sp).map_err(|e| format!("open {}: {e}", sp.display()))?;
        let mut keep_keys: Vec<String> = st
            .tensor_names()
            .filter(|k| {
                // Strip only routed layer switch_mlp (0..n_layers); KEEP mtp.layers.0.mlp.switch_mlp!
                let is_routed_sw =
                    k.starts_with("language_model.model.layers.") && k.contains(".mlp.switch_mlp.");
                if !is_routed_sw {
                    return true;
                }
                // If max_layers < 48, keep unquantized layers so partial packs remain valid
                if let Some(rest) = k.strip_prefix("language_model.model.layers.") {
                    if let Some(dot) = rest.find('.') {
                        if let Ok(il) = rest[..dot].parse::<usize>() {
                            return il >= n_layers;
                        }
                    }
                }
                false
            })
            .map(|s| s.to_string())
            .collect();
        keep_keys.sort();
        if keep_keys.is_empty() {
            continue;
        }
        let out_name = format!("q38-base-{si:02}.safetensors");
        let mut kept_entries: Vec<(&str, &str, &[usize], &[u8])> =
            Vec::with_capacity(keep_keys.len());
        for k in &keep_keys {
            let tv = st.get(k).unwrap();
            kept_entries.push((k.as_str(), tv.dtype, tv.shape, tv.data));
            index_entries.push((k.clone(), out_name.clone()));
        }
        write_safetensors_128b(
            &output_dir.join(&out_name),
            "\"format\":\"q38_base_passthrough\"",
            &kept_entries,
        )?;
    }

    // 4. Write deterministic `model.safetensors.index.json` + `flist_manifest.json`
    index_entries.sort_by(|a, b| a.0.cmp(&b.0));
    let map_body = index_entries
        .iter()
        .map(|(k, f)| format!("    \"{k}\": \"{f}\""))
        .collect::<Vec<_>>()
        .join(",\n");
    let index_json = format!(
        "{{\n  \"metadata\": {{\"format\": \"q38_flist_v1\", \"avg_bpw\": \"{avg_bpw:.4}\"}},\n  \"weight_map\": {{\n{map_body}\n  }}\n}}\n"
    );
    fs::write(output_dir.join("model.safetensors.index.json"), index_json)
        .map_err(|e| format!("write index.json: {e}"))?;

    let output_sha256 = manifest_hasher.finalize_hex();
    let snr_db = if total_mse > 1e-20 && total_energy > 0.0 {
        10.0 * (total_energy / total_mse).log10()
    } else {
        99.0
    };
    let elapsed_secs = t0.elapsed().as_secs_f64();

    let fmt_tag = if cfg.u8_group_scales {
        "q38_flist_v2"
    } else {
        "q38_flist_v1"
    };
    let manifest = format!(
        "{{\n  \"format\": \"{}\",\n  \"layers_quantized\": {},\n  \"avg_bpw\": {:.4},\n  \"beam_width\": {},\n  \"total_moe_bytes\": {},\n  \"snr_db\": {:.3},\n  \"sha256\": \"{}\"\n}}\n",
        fmt_tag, n_layers, avg_bpw, cfg.beam_width, total_moe_bytes, snr_db, output_sha256
    );
    fs::write(output_dir.join("flist_manifest.json"), manifest)
        .map_err(|e| format!("write manifest: {e}"))?;

    Ok(FlistQuantReport {
        layers_quantized: n_layers,
        avg_bpw,
        total_moe_bytes,
        snr_db,
        output_sha256,
        elapsed_secs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fwht128_is_self_inverse_and_energy_preserving() {
        let mut x = [0.0f32; FLIST_BLOCK];
        for (i, slot) in x.iter_mut().enumerate() {
            *slot = ((i as f32) * 0.37).sin() + if i == 17 { 12.5 } else { 0.0 };
        }
        let orig = x;
        let e0: f64 = orig.iter().map(|&v| (v as f64) * (v as f64)).sum();
        fwht_128_inplace(&mut x);
        let e1: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum();
        assert!((e0 - e1).abs() / e0 < 1e-5, "energy mismatch: {e0} vs {e1}");
        // Pure impulse 12.5 spreads evenly to 12.5 / sqrt(128) ≈ 1.105 (incoherence!)
        let mut spike = [0.0f32; FLIST_BLOCK];
        spike[17] = 12.5;
        fwht_128_inplace(&mut spike);
        let max_spike = spike.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        assert!(
            max_spike < 1.15,
            "FWHT failed to spread impulse outlier: max={max_spike}"
        );
        fwht_128_inplace(&mut x);
        for (a, b) in orig.iter().zip(&x) {
            assert!((a - b).abs() < 1e-4, "involution mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn flist_encode_decode_roundtrip_and_snr_across_ladder() {
        let lut = build_flist_gauss_i8_lut();
        // Odd symmetry check
        for i in 0..128 {
            assert_eq!(lut[i], -lut[255 - i]);
        }
        // Synthetic BF16 row with realistic Gaussian + outlier weights
        let mut bf16_row = [0u16; 256];
        let mut state = 0x1234_5678_9ABC_DEF0u64;
        for slot in bf16_row.iter_mut() {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u1 = ((state >> 32) as u32 as f32) * (1.0 / 4294967296.0) - 0.5;
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u2 = ((state >> 32) as u32 as f32) * (1.0 / 4294967296.0) - 0.5;
            let f = (u1 + u2) * 0.15;
            *slot = (f.to_bits() >> 16) as u16;
        }
        let mut prev_snr = 0.0f64;
        for half_bpw in [4u8, 5, 6, 7, 8] {
            let (scale, shifts, packed, mse, energy) =
                quantize_bf16_row_flist(&bf16_row, half_bpw, 16, &lut);
            assert!(scale > 0.0 && scale.is_finite());
            assert_eq!(shifts.len(), 2);
            let grp_bytes = flist_group128_bytes(half_bpw);
            assert_eq!(packed.len(), 2 * grp_bytes);
            // Bit-exact decode verification
            let dec0 = decode_flist_group128_i8(&packed[..grp_bytes], half_bpw, &lut);
            assert_eq!(dec0.len(), FLIST_BLOCK);
            let snr = 10.0 * (energy / mse).log10();
            assert!(
                snr > prev_snr + 1.0,
                "expected strictly rising SNR along 0.5 bpw ladder: half_bpw={half_bpw} snr={snr:.2} dB vs prev={prev_snr:.2} dB"
            );
            prev_snr = snr;
        }
        // At 4.0 bpw (half_bpw=8), SNR should exceed 18 dB
        assert!(prev_snr > 18.0, "4.0 bpw SNR too low: {prev_snr:.2} dB");
    }

    #[test]
    fn flist_v2_u8_group_scales_beat_shift2_snr() {
        let lut = build_flist_gauss_i8_lut();
        // 4 groups (512 weights) with non-power-of-two group magnitude ratios (1.0, 0.62, 0.37, 0.14)
        // where 2-bit power-of-2 shifts waste dynamic range and u8 scales excel.
        let mut bf16_row = [0u16; 512];
        let mut state = 0xCAFE_BABE_1234_5678u64;
        let group_gains = [1.0f32, 0.62f32, 0.37f32, 0.14f32];
        for (i, slot) in bf16_row.iter_mut().enumerate() {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u1 = ((state >> 32) as u32 as f32) * (1.0 / 4294967296.0) - 0.5;
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u2 = ((state >> 32) as u32 as f32) * (1.0 / 4294967296.0) - 0.5;
            let f = (u1 + u2) * 0.25 * group_gains[i / 128];
            *slot = (f.to_bits() >> 16) as u16;
        }
        let (_, _, _, mse_v1, energy_v1) = quantize_bf16_row_flist(&bf16_row, 7, 8, &lut);
        let (sc_v2, q_u8, packed_v2, mse_v2, energy_v2) =
            quantize_bf16_row_flist_u8(&bf16_row, 7, 8, &lut);
        assert!(sc_v2 > 0.0 && sc_v2.is_finite());
        assert_eq!(q_u8.len(), 4);
        assert!(q_u8.iter().all(|&q| q >= 1));
        assert_eq!(packed_v2.len(), 4 * flist_group128_bytes(7));
        let snr_v1 = 10.0 * (energy_v1 / mse_v1).log10();
        let snr_v2 = 10.0 * (energy_v2 / mse_v2).log10();
        assert!(
            snr_v2 > snr_v1 + 0.3,
            "expected flist_v2 u8 scales ({snr_v2:.2} dB) to beat flist_v1 shift2 ({snr_v1:.2} dB)"
        );
        // Verify 6.0 bpw (`half_bpw = 12`) near-lossless rung reaches > 26 dB SNR
        let (sc_6, q_6, pk_6, mse_6, eng_6) = quantize_bf16_row_flist_u8(&bf16_row, 12, 8, &lut);
        assert!(sc_6 > 0.0 && sc_6.is_finite());
        assert_eq!(q_6.len(), 4);
        assert_eq!(pk_6.len(), 4 * flist_group128_bytes(12));
        let snr_6 = 10.0 * (eng_6 / mse_6).log10();
        assert!(
            snr_6 > 26.0,
            "expected 6.0 bpw flist_v2 SNR > 26 dB, got {snr_6:.2} dB"
        );
    }

    #[test]
    fn allocate_moe_half_bpw_hits_target_and_is_deterministic() {
        let heats: Vec<f64> = (0..128).map(|i| (i as f64 + 1.0) * 0.1).collect();
        let a1 = allocate_moe_half_bpw(&heats, 6.0, 4, 8);
        let a2 = allocate_moe_half_bpw(&heats, 6.0, 4, 8);
        assert_eq!(a1, a2);
        let avg: f64 = a1.iter().map(|&v| v as f64).sum::<f64>() / 128.0;
        assert!((avg - 6.0).abs() < 1e-9, "avg half_bpw={avg} != 6.0");
        // Hottest expert (127) must get strictly higher or equal bits than coldest (0)
        assert!(a1[127] > a1[0]);
    }

    #[test]
    fn sha256_matches_nist_vector() {
        let mut h = Sha256::new();
        h.update(b"abc");
        assert_eq!(
            h.finalize_hex(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}
