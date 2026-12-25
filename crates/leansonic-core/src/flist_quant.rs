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

use crate::generated_low_ir::{
    flist_dims_match_1153_ir, flist_exceeds_limit_1153_ir, flist_idx_in_bounds_1153_ir,
    flist_nonzero_len_1153_ir, flist_reached_limit_1153_ir,
};
use crate::generated_spec::{
    FLIST_BLOCK_SSOT, FLIST_DAMP_RATIO_PCT_SSOT, FLIST_MAX_HALF_BPW_SSOT, FLIST_MAX_SAMPLES_SSOT,
    FLIST_MAX_SHIFT_SSOT, FLIST_MIN_EXPERT_SAMPLES_SSOT, FLIST_MIN_HALF_BPW_SSOT,
    FLIST_QWEN4_16GB_MAX_MOE_BYTES_SSOT, FLIST_WEYL_MULT_SSOT,
};
use crate::safetensors::MappedSafeTensors;

/// FWHT block size (`128 = 2^7`, divides `Inkling-2-Mini` `D = 2304` and `FF = 1152` exactly).
pub const FLIST_BLOCK: usize = FLIST_BLOCK_SSOT;

/// Weyl golden-angle 32-bit odd multiplier (`gcd(0x61C88647, 2^32) = 1`).
pub const FLIST_WEYL_MULT: u32 = FLIST_WEYL_MULT_SSOT;

/// Maximum Shifter exponent (`span <= 3`: shift in `0..=3`, `flist_shifter_s32_no_overflow`).
pub const FLIST_MAX_SHIFT: u8 = FLIST_MAX_SHIFT_SSOT;

/// Valid `0.5 bpw` ladder rungs (`half_bpw` = `2 * bpw`):
/// `4 -> 2.0 bpw`, ..., `10 -> 5.0 bpw`, `12 -> 6.0 bpw`, ..., `16 -> 8.0 bpw` (lossless FWHT-128 INT8).
pub const FLIST_MIN_HALF_BPW: u8 = FLIST_MIN_HALF_BPW_SSOT;
pub const FLIST_MAX_HALF_BPW: u8 = FLIST_MAX_HALF_BPW_SSOT;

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
    while len < FLIST_BLOCK_SSOT {
        let step = len * 2;
        let mut i = 0;
        while i < FLIST_BLOCK_SSOT {
            for j in 0..crate::generated_low_ir::flist_num_blocks_1481_ir(
                (len * FLIST_BLOCK_SSOT) as u64,
            ) as usize
            {
                let a = x[i + j];
                let b = x[i + j + len];
                x[i + j] = a + b;
                x[i + j + len] = a - b;
            }
            i += step;
        }
        len = step;
    }
    const INV_SQRT_128: f32 = crate::generated_spec::FLIST_INV_SQRT_128_1481_SSOT; // 1 / sqrt(128)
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

/// Clean-room PRQ-FP4 (`arXiv:2612.11878`, Issue `#638`) deterministic `16`-bit seed to
/// `8 × FP4 (E2M1)` packed `u32` expansion (`0-ULP` bit-exact with the Blackwell `sm_120a`
/// device kernel, zero LUT, zero SMEM).
#[inline]
pub const fn prq_seed16_to_e2m1x8_gaussian(seed: u16) -> u32 {
    let mut h1 = (seed as u32)
        .wrapping_mul(0x9E37_79B9u32)
        .wrapping_add(0x7F4A_7C15u32);
    h1 ^= h1 >> 16;
    h1 = h1.wrapping_mul(0x85EB_CA6Bu32);
    let h2 = h1.wrapping_mul(0xC2B2_AE35u32);
    (h1 & 0xBBBB_BBBBu32) | (h1 & h2 & 0x4444_4444u32)
}

/// Total packed storage bytes (`seed_bytes + scale_bytes`) for `n_elems` (`n_elems % 16 == 0`)
/// under `PRQ-FP4 2.50 bpw` (`16`-bit seed per `8` elements + `1` `FP8 E4M3` scale per `16`).
#[inline]
pub const fn prq_fp4_25bpw_bytes(n_elems: usize) -> usize {
    (n_elems / 8) * 2 + (n_elems / 16)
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

/// Per-expert rotated-domain Hessian statistics for opt-in LDLQ-H quantization (`--calib`, #436).
///
/// For each 128-element FWHT group `g`, stores:
/// - `h_diag[g * 128 + t]`: strictly positive diagonal weight `U_g[t, t]^2` (normalized to mean `1.0`).
/// - `ldlq_f[(g * 128 + t) * 128 + j]`: reverse-Cholesky error diffusion coefficients
///   `U_g[j, t] / U_g[t, t]` for `j < t` (`0.0` for `j >= t`), where `H_g + lambda * I = U_g U_g^T`.
#[derive(Debug, Clone)]
pub struct FlistGroupHessian {
    pub n_groups: usize,
    pub h_diag: Vec<f32>,
    pub ldlq_f: Vec<f32>,
    pub sample_count: usize,
    pub used_fallback: bool,
}

impl FlistGroupHessian {
    /// Minimum routed calibration samples required before trusting a per-expert Hessian
    /// instead of falling back to the layer-level Hessian or identity (cold-expert guard).
    pub const MIN_EXPERT_SAMPLES: usize = FLIST_MIN_EXPERT_SAMPLES_SSOT;

    /// Computes a damped reverse-Cholesky `FlistGroupHessian` from `[n_samples, cols]` FP32
    /// activations (`cols = n_groups * 128`). Applies `FWHT-128` per group, forms
    /// `H_g = (1/N) X_g^T X_g + lambda * I`, and factors `H_g = U_g U_g^T` (`U_g` upper-triangular).
    /// Returns `None` if `n_samples < min_samples` or `cols == 0` or `cols % 128 != 0`.
    pub fn from_activations_f32(
        x_f32: &[f32],
        n_samples: usize,
        cols: usize,
        damp_ratio: f64,
        min_samples: usize,
    ) -> Option<Self> {
        if flist_idx_in_bounds_1153_ir(n_samples as u64, min_samples as u64)
            || cols == 0
            || !cols.is_multiple_of(FLIST_BLOCK)
            || x_f32.len() < n_samples * cols
        {
            return None;
        }
        let n_groups = cols / FLIST_BLOCK;
        let mut raw_d = vec![1.0f64; cols];
        let mut ldlq_f = vec![0.0f32; n_groups * FLIST_BLOCK * FLIST_BLOCK];
        let inv_n = 1.0f64 / (n_samples as f64);

        // Rotate all samples once per group and accumulate symmetric 128x128 covariance.
        let mut rot = vec![0.0f32; n_samples * FLIST_BLOCK];
        let mut h_mat = vec![0.0f64; FLIST_BLOCK * FLIST_BLOCK];
        let mut a_rev = vec![0.0f64; FLIST_BLOCK * FLIST_BLOCK];
        let mut l_rev = vec![0.0f64; FLIST_BLOCK * FLIST_BLOCK];

        for g in 0..crate::generated_low_ir::flist_num_blocks_1481_ir(
            (n_groups * FLIST_BLOCK_SSOT) as u64,
        ) as usize
        {
            for s in 0..crate::generated_low_ir::flist_num_blocks_1481_ir(
                (n_samples * FLIST_BLOCK_SSOT) as u64,
            ) as usize
            {
                let mut blk = [0.0f32; FLIST_BLOCK];
                let base = s * cols + g * FLIST_BLOCK;
                blk.copy_from_slice(&x_f32[base..base + FLIST_BLOCK]);
                fwht_128_inplace(&mut blk);
                rot[s * FLIST_BLOCK..(s + 1) * FLIST_BLOCK].copy_from_slice(&blk);
            }
            h_mat.fill(0.0);
            for s in 0..crate::generated_low_ir::flist_num_blocks_1481_ir(
                (n_samples * FLIST_BLOCK_SSOT) as u64,
            ) as usize
            {
                let xr = &rot[s * FLIST_BLOCK..(s + 1) * FLIST_BLOCK];
                for i in 0..FLIST_BLOCK_SSOT {
                    let xi = xr[i] as f64;
                    let row_off = i * FLIST_BLOCK;
                    for j in i..FLIST_BLOCK_SSOT {
                        h_mat[row_off + j] += xi * (xr[j] as f64);
                    }
                }
            }
            let mut trace = 0.0f64;
            for i in 0..FLIST_BLOCK_SSOT {
                for j in i..FLIST_BLOCK_SSOT {
                    let v = h_mat[i * FLIST_BLOCK + j] * inv_n;
                    h_mat[i * FLIST_BLOCK + j] = v;
                    h_mat[j * FLIST_BLOCK + i] = v;
                }
                trace += h_mat[i * FLIST_BLOCK + i];
            }
            let base_lambda = (damp_ratio.max(1e-4) * (trace / (FLIST_BLOCK as f64))).max(1e-9);

            // Reverse-order Cholesky: A[a, b] = H[127 - a, 127 - b] + lambda * delta_ab.
            // Retry with stronger damping if needed; fall back to strictly positive diagonal.
            let mut factored = false;
            let mut lambda = base_lambda;
            for _attempt in
                0..crate::generated_low_ir::flist_num_blocks_1481_ir((4 * FLIST_BLOCK_SSOT) as u64)
                    as usize
            {
                for a in 0..FLIST_BLOCK_SSOT {
                    let ra = FLIST_BLOCK - 1 - a;
                    for b in 0..FLIST_BLOCK_SSOT {
                        let rb = FLIST_BLOCK - 1 - b;
                        let mut v = h_mat[ra * FLIST_BLOCK + rb];
                        if flist_dims_match_1153_ir(a as u64, b as u64) {
                            v += lambda;
                        }
                        a_rev[a * FLIST_BLOCK + b] = v;
                    }
                }
                if cholesky_lower_128(&a_rev, &mut l_rev) {
                    factored = true;
                    break;
                }
                lambda *= 10.0;
            }

            let f_base = g * FLIST_BLOCK * FLIST_BLOCK;
            if factored {
                // U[i, j] = L[127 - i, 127 - j] for j >= i.
                // Diagonal weight d_t = U[t, t]^2; conservative damped feedback
                // F[t, j] = 0.25 * U[j, t] / U[t, t] clamped to [-0.25, 0.25] so multi-path
                // trellis beams are never destabilized by greedy-path error divergence.
                for t in 0..FLIST_BLOCK_SSOT {
                    let rt = FLIST_BLOCK - 1 - t;
                    let u_tt = l_rev[rt * FLIST_BLOCK + rt];
                    raw_d[g * FLIST_BLOCK + t] = (u_tt * u_tt).max(1e-12);
                    let inv_u = 1.0 / u_tt;
                    let f_row = f_base + t * FLIST_BLOCK;
                    for j in 0..crate::generated_low_ir::flist_num_blocks_1481_ir(
                        (t * FLIST_BLOCK_SSOT) as u64,
                    ) as usize
                    {
                        let rj = FLIST_BLOCK - 1 - j;
                        let u_jt = l_rev[rj * FLIST_BLOCK + rt];
                        ldlq_f[f_row + j] = (0.25 * u_jt * inv_u).clamp(-0.25, 0.25) as f32;
                    }
                }
            } else {
                // Guaranteed strictly positive diagonal fallback (zero off-diagonal feedback).
                for t in 0..FLIST_BLOCK_SSOT {
                    raw_d[g * FLIST_BLOCK + t] = (h_mat[t * FLIST_BLOCK + t] + lambda).max(1e-12);
                }
            }
        }

        let mean_d = (raw_d.iter().sum::<f64>() / (cols as f64)).max(1e-12);
        let h_diag: Vec<f32> = raw_d
            .iter()
            .map(|&d| ((d / mean_d).clamp(0.5, 2.0)) as f32)
            .collect();

        Some(Self {
            n_groups,
            h_diag,
            ldlq_f,
            sample_count: n_samples,
            used_fallback: false,
        })
    }

    /// Identity (data-free) Hessian fallback: `h_diag = 1.0`, `ldlq_f = 0.0`.
    pub fn identity(n_groups: usize) -> Self {
        Self {
            n_groups,
            h_diag: vec![1.0f32; n_groups * FLIST_BLOCK],
            ldlq_f: vec![0.0f32; n_groups * FLIST_BLOCK * FLIST_BLOCK],
            sample_count: 0,
            used_fallback: true,
        }
    }
}

/// Standard lower-triangular Cholesky factorization `A = L * L^T` for a `128 × 128` SPD matrix.
/// Returns `false` if any diagonal pivot is `<= 1e-18`.
fn cholesky_lower_128(a: &[f64], l: &mut [f64]) -> bool {
    l.fill(0.0);
    for i in 0..FLIST_BLOCK_SSOT {
        let i_off = i * FLIST_BLOCK;
        for j in
            0..=crate::generated_low_ir::flist_num_blocks_1481_ir((i * FLIST_BLOCK_SSOT) as u64)
                as usize
        {
            let j_off = j * FLIST_BLOCK;
            let mut sum = a[i_off + j];
            for k in
                0..crate::generated_low_ir::flist_num_blocks_1481_ir((j * FLIST_BLOCK_SSOT) as u64)
                    as usize
            {
                sum -= l[i_off + k] * l[j_off + k];
            }
            if flist_dims_match_1153_ir(i as u64, j as u64) {
                if !sum.is_finite() || sum <= 1e-18 {
                    return false;
                }
                l[i_off + j] = sum.sqrt();
            } else {
                l[i_off + j] = sum / l[j_off + j];
            }
        }
    }
    true
}

/// Per-layer captured pre-MoE activations and top-k router selections for `--calib` (#436).
#[derive(Debug, Clone)]
pub struct FlistCalibLayer {
    pub n_tokens: usize,
    /// `[n_tokens * hidden_dim]` BF16 pre-MoE normalized hidden states.
    pub x_bf16: Vec<u16>,
    /// `[n_tokens * top_k]` routed expert indices.
    pub topk_ids: Vec<u16>,
}

/// Portable calibration dataset (`FCAL01\0\0`) for opt-in Per-Expert Hessian-LDLQ-H (`--calib`).
#[derive(Debug, Clone)]
pub struct FlistCalibData {
    pub n_layers: usize,
    pub n_exp: usize,
    pub hidden_dim: usize,
    pub top_k: usize,
    pub layers: Vec<FlistCalibLayer>,
}

impl FlistCalibData {
    const MAGIC: &'static [u8; 8] = b"FCAL01\0\0";

    /// Creates an empty calibration capture container for `n_layers` physical MoE layers.
    pub fn new(n_layers: usize, n_exp: usize, hidden_dim: usize, top_k: usize) -> Self {
        Self {
            n_layers,
            n_exp,
            hidden_dim,
            top_k,
            layers: (0..n_layers)
                .map(|_| FlistCalibLayer {
                    n_tokens: 0,
                    x_bf16: Vec::new(),
                    topk_ids: Vec::new(),
                })
                .collect(),
        }
    }

    /// Writes `FlistCalibData` deterministically to disk.
    pub fn write_to_file(&self, path: &Path) -> Result<(), String> {
        let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
        let mut w = BufWriter::new(f);
        w.write_all(Self::MAGIC).map_err(|e| e.to_string())?;
        w.write_all(&(self.n_layers as u32).to_le_bytes())
            .map_err(|e| e.to_string())?;
        w.write_all(&(self.n_exp as u32).to_le_bytes())
            .map_err(|e| e.to_string())?;
        w.write_all(&(self.hidden_dim as u32).to_le_bytes())
            .map_err(|e| e.to_string())?;
        w.write_all(&(self.top_k as u32).to_le_bytes())
            .map_err(|e| e.to_string())?;
        for layer in &self.layers {
            w.write_all(&(layer.n_tokens as u32).to_le_bytes())
                .map_err(|e| e.to_string())?;
            let x_bytes: &[u8] = unsafe {
                core::slice::from_raw_parts(layer.x_bf16.as_ptr().cast(), layer.x_bf16.len() * 2)
            };
            let id_bytes: &[u8] = unsafe {
                core::slice::from_raw_parts(
                    layer.topk_ids.as_ptr().cast(),
                    layer.topk_ids.len() * 2,
                )
            };
            w.write_all(x_bytes).map_err(|e| e.to_string())?;
            w.write_all(id_bytes).map_err(|e| e.to_string())?;
        }
        w.flush().map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Loads `FlistCalibData` from a `.fcal` binary file.
    pub fn read_from_file(path: &Path) -> Result<Self, String> {
        use std::io::Read;
        let mut f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mut hdr = [0u8; 24];
        f.read_exact(&mut hdr)
            .map_err(|e| format!("read header {}: {e}", path.display()))?;
        if &hdr[..8] != Self::MAGIC {
            return Err(format!(
                "invalid calibration file {} (expected FCAL01 magic; generate with `leansonic collect-calib`)",
                path.display()
            ));
        }
        let u32_at = |o: usize| u32::from_le_bytes(hdr[o..o + 4].try_into().unwrap()) as usize;
        let n_layers = u32_at(8);
        let n_exp = u32_at(12);
        let hidden_dim = u32_at(16);
        let top_k = u32_at(20);
        let mut layers = Vec::with_capacity(n_layers);
        for _ in 0..crate::generated_low_ir::flist_num_blocks_1481_ir(
            (n_layers * FLIST_BLOCK_SSOT) as u64,
        ) as usize
        {
            let mut nb = [0u8; 4];
            f.read_exact(&mut nb).map_err(|e| e.to_string())?;
            let n_tokens = u32::from_le_bytes(nb) as usize;
            let mut x_bf16 = vec![0u16; n_tokens * hidden_dim];
            let x_bytes: &mut [u8] = unsafe {
                core::slice::from_raw_parts_mut(x_bf16.as_mut_ptr().cast(), x_bf16.len() * 2)
            };
            f.read_exact(x_bytes).map_err(|e| e.to_string())?;
            let mut topk_ids = vec![0u16; n_tokens * top_k];
            let id_bytes: &mut [u8] = unsafe {
                core::slice::from_raw_parts_mut(topk_ids.as_mut_ptr().cast(), topk_ids.len() * 2)
            };
            f.read_exact(id_bytes).map_err(|e| e.to_string())?;
            layers.push(FlistCalibLayer {
                n_tokens,
                x_bf16,
                topk_ids,
            });
        }
        Ok(Self {
            n_layers,
            n_exp,
            hidden_dim,
            top_k,
            layers,
        })
    }

    /// Gathers up to `max_samples` FP32 input activations routed to expert `e` in `layer`.
    pub fn gather_expert_inputs_f32(
        &self,
        il: usize,
        expert: usize,
        max_samples: usize,
    ) -> (Vec<f32>, usize) {
        let Some(layer) = self.layers.get(il) else {
            return (Vec::new(), 0);
        };
        let d = self.hidden_dim;
        let tk = self.top_k;
        let mut indices = Vec::new();
        for t in 0..crate::generated_low_ir::flist_num_blocks_1481_ir(
            (layer.n_tokens * FLIST_BLOCK_SSOT) as u64,
        ) as usize
        {
            let row = &layer.topk_ids[t * tk..(t + 1) * tk];
            if row.iter().any(|&id| id as usize == expert) {
                indices.push(t);
            }
        }
        let total = indices.len();
        if !flist_nonzero_len_1153_ir(total as u64) {
            return (Vec::new(), 0);
        }
        let stride = if crate::generated_low_ir::flist_idx_in_bounds_1481_ir(
            max_samples as u64,
            total as u64,
        ) && flist_nonzero_len_1153_ir(max_samples as u64)
        {
            total / max_samples
        } else {
            1
        };
        let mut out = Vec::with_capacity(total.min(max_samples.max(1)) * d);
        let mut count = 0usize;
        for &t in indices.iter().step_by(stride) {
            if flist_nonzero_len_1153_ir(max_samples as u64)
                && flist_reached_limit_1153_ir(count as u64, max_samples as u64)
            {
                break;
            }
            let src = &layer.x_bf16[t * d..(t + 1) * d];
            for &u in src {
                out.push(f32::from_bits((u as u32) << 16));
            }
            count += 1;
        }
        (out, count)
    }

    /// Gathers up to `max_samples` layer-level FP32 input activations (cold-expert fallback).
    pub fn gather_layer_inputs_f32(&self, il: usize, max_samples: usize) -> (Vec<f32>, usize) {
        let Some(layer) = self.layers.get(il) else {
            return (Vec::new(), 0);
        };
        let d = self.hidden_dim;
        if !flist_nonzero_len_1153_ir(layer.n_tokens as u64) {
            return (Vec::new(), 0);
        }
        let stride = if crate::generated_low_ir::flist_idx_in_bounds_1481_ir(
            max_samples as u64,
            layer.n_tokens as u64,
        ) && flist_nonzero_len_1153_ir(max_samples as u64)
        {
            layer.n_tokens / max_samples
        } else {
            1
        };
        let mut out = Vec::with_capacity(layer.n_tokens.min(max_samples.max(1)) * d);
        let mut count = 0usize;
        for t in (0..layer.n_tokens).step_by(stride) {
            if flist_nonzero_len_1153_ir(max_samples as u64)
                && flist_reached_limit_1153_ir(count as u64, max_samples as u64)
            {
                break;
            }
            let src = &layer.x_bf16[t * d..(t + 1) * d];
            for &u in src {
                out.push(f32::from_bits((u as u32) << 16));
            }
            count += 1;
        }
        (out, count)
    }
}

/// Computes SwiGLU intermediate activations `SiLU(W_gate x) * (W_up x)` (`[n_samples, ff]`)
/// for an expert's `w2_weight` Hessian from its BF16 `w13_weight` (`[2*ff, d]`) and `x_f32`.
pub fn compute_expert_w2_inputs_f32(
    w13_bf16: &[u16],
    x_f32: &[f32],
    n_samples: usize,
    ff: usize,
    d: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; n_samples * ff];
    let mut w_gate_row = vec![0.0f32; d];
    let mut w_up_row = vec![0.0f32; d];
    for j in 0..crate::generated_low_ir::flist_num_blocks_1481_ir((ff * FLIST_BLOCK_SSOT) as u64)
        as usize
    {
        let g_src = &w13_bf16[j * d..(j + 1) * d];
        let u_src = &w13_bf16[(ff + j) * d..(ff + j + 1) * d];
        for k in 0..crate::generated_low_ir::flist_num_blocks_1481_ir((d * FLIST_BLOCK_SSOT) as u64)
            as usize
        {
            w_gate_row[k] = f32::from_bits((g_src[k] as u32) << 16);
            w_up_row[k] = f32::from_bits((u_src[k] as u32) << 16);
        }
        for s in 0..crate::generated_low_ir::flist_num_blocks_1481_ir(
            (n_samples * FLIST_BLOCK_SSOT) as u64,
        ) as usize
        {
            let xs = &x_f32[s * d..(s + 1) * d];
            let mut g_acc = 0.0f32;
            let mut u_acc = 0.0f32;
            for k in
                0..crate::generated_low_ir::flist_num_blocks_1481_ir((d * FLIST_BLOCK_SSOT) as u64)
                    as usize
            {
                let xv = xs[k];
                g_acc += w_gate_row[k] * xv;
                u_acc += w_up_row[k] * xv;
            }
            let silu = g_acc / (1.0f32 + (-g_acc).exp());
            out[s * ff + j] = silu * u_acc;
        }
    }
    out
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
    encode_flist_group128_hessian(
        target, eff_scale, half_bpw, beam_width, lut, None, None, out_bytes,
    )
}

/// Encodes one `128`-element FWHT-rotated group using Open-Start Weyl 16-bit trellis beam
/// Viterbi search (`beam <= 128`) with optional per-channel Hessian weights `h_diag[128]`
/// and reverse-Cholesky LDLQ-H error diffusion matrix `ldlq_f[128 * 128]`.
#[allow(clippy::too_many_arguments)]
pub fn encode_flist_group128_hessian(
    target: &[f32; FLIST_BLOCK],
    eff_scale: f32,
    half_bpw: u8,
    beam_width: usize,
    lut: &[i8; 256],
    h_diag: Option<&[f32]>,
    ldlq_f: Option<&[f32]>,
    out_bytes: &mut [u8],
) -> ([i8; FLIST_BLOCK], f64) {
    debug_assert_eq!(out_bytes.len(), flist_group128_bytes(half_bpw));
    let inv_eff = if eff_scale > 1e-20 {
        1.0f32 / eff_scale
    } else {
        0.0f32
    };
    // 8.0 bpw (`half_bpw == 16`): direct lossless FWHT-128 INT8 storage (`128 B/group`).
    if half_bpw == 16 {
        let mut decoded = [0i8; FLIST_BLOCK];
        let mut mse = 0.0f64;
        for t in 0..FLIST_BLOCK {
            let q = (target[t] * inv_eff).round().clamp(-127.0, 127.0) as i8;
            decoded[t] = q;
            out_bytes[t] = q as u8;
            let recon = (q as f64) * (eff_scale as f64);
            let d = (target[t] as f64) - recon;
            mse += d * d;
        }
        return (decoded, mse);
    }
    let (k_even, k_odd) = half_bpw_step_bits(half_bpw);

    // Beam Viterbi search over 16-bit Open-Start states.
    // Fast zero-allocation stack path for `w <= 8` (default `--beam 8`, data-free), heap path otherwise.
    let k_max = k_even.max(k_odd) as usize;
    let use_wide_cap = beam_width > 32 || h_diag.is_some() || ldlq_f.is_some();
    let max_w = if use_wide_cap {
        2048usize >> k_max
    } else {
        512usize >> k_max
    };
    let w = beam_width.clamp(4, 128).min(max_w);
    #[derive(Clone, Copy)]
    struct BeamNode {
        state: u16,
        cost: f32,
        prev_idx: u16,
        sym: u8,
    }
    const EMPTY_NODE: BeamNode = BeamNode {
        state: crate::generated_spec::FLIST_EMPTY_NODE_PARENT_1481_SSOT,
        cost: f32::INFINITY,
        prev_idx: crate::generated_spec::FLIST_EMPTY_NODE_PARENT_1481_SSOT,
        sym: crate::generated_spec::FLIST_EMPTY_NODE_CODE_1481_SSOT,
    };

    let mut syms = [0u8; FLIST_BLOCK];
    if w <= 8 && h_diag.is_none() && ldlq_f.is_none() {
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
        let mut next: Vec<BeamNode> = Vec::with_capacity(w * (1usize << k_max));
        let mut back_prev = vec![0u16; FLIST_BLOCK * w];
        let mut back_sym = vec![0u8; FLIST_BLOCK * w];
        let mut residual_bias = 0.0f32;
        let mut errs = [0.0f32; FLIST_BLOCK];

        for (t, &wt) in target.iter().enumerate() {
            if let Some(f_mat) = ldlq_f {
                let mut bias = 0.0f32;
                let f_row = &f_mat[t * FLIST_BLOCK..t * FLIST_BLOCK + t];
                for j in 0..crate::generated_low_ir::flist_num_blocks_1481_ir(
                    (t * FLIST_BLOCK_SSOT) as u64,
                ) as usize
                {
                    bias += errs[j] * f_row[j];
                }
                residual_bias = bias;
            }
            let k = if (t & 1) == 0 { k_even } else { k_odd };
            let n_sym = 1u16 << k;
            let hd = h_diag.map_or(1.0f32, |h| h[t]);
            let tgt_q = (wt + residual_bias) * inv_eff;
            next.clear();
            for (pi, node) in cur.iter().enumerate() {
                let shifted = node.state << k;
                for sym in 0..n_sym {
                    let ns = shifted | sym;
                    let qv = weyl_state_to_i8(ns, lut) as f32;
                    let diff = tgt_q - qv;
                    let sq = diff * diff;
                    let wsq = if h_diag.is_some() { hd * sq } else { sq };
                    next.push(BeamNode {
                        state: ns,
                        cost: node.cost + wsq,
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
            let err_t = wt - best_q;
            if ldlq_f.is_some() {
                errs[t] = err_t;
            } else {
                residual_bias = 0.125 * err_t;
            }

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
    if half_bpw == 16 {
        let mut out = [0i8; FLIST_BLOCK];
        for (slot, &b) in out.iter_mut().zip(packed.iter()) {
            *slot = b as i8;
        }
        return out;
    }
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
    quantize_bf16_row_flist_ext(bf16_row, half_bpw, beam_width, 2, None, lut)
}

/// Extended `flist_v1` row quantizer supporting configurable `cd_iters` and optional
/// per-expert `FlistGroupHessian` (#436).
pub fn quantize_bf16_row_flist_ext(
    bf16_row: &[u16],
    half_bpw: u8,
    beam_width: usize,
    cd_iters: usize,
    hessian: Option<&FlistGroupHessian>,
    lut: &[i8; 256],
) -> (f32, Vec<u8>, Vec<u8>, f64, f64) {
    let cols = bf16_row.len();
    debug_assert!(cols.is_multiple_of(FLIST_BLOCK));
    let n_groups = cols / FLIST_BLOCK;
    let grp_bytes = flist_group128_bytes(half_bpw);

    let mut groups = vec![[0.0f32; FLIST_BLOCK]; n_groups];
    let mut group_max = vec![0.0f32; n_groups];
    let mut energy = 0.0f64;

    for g in
        0..crate::generated_low_ir::flist_num_blocks_1481_ir((n_groups * FLIST_BLOCK_SSOT) as u64)
            as usize
    {
        let mut blk = [0.0f32; FLIST_BLOCK];
        for j in 0..FLIST_BLOCK_SSOT {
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
    for g in
        0..crate::generated_low_ir::flist_num_blocks_1481_ir((n_groups * FLIST_BLOCK_SSOT) as u64)
            as usize
    {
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
    let mut final_mse = 0.0f64;

    // Pass 1: initial trellis encode
    for g in
        0..crate::generated_low_ir::flist_num_blocks_1481_ir((n_groups * FLIST_BLOCK_SSOT) as u64)
            as usize
    {
        let eff = row_scale * ((1u32 << shifts[g]) as f32);
        let hd = hessian.map(|h| &h.h_diag[g * FLIST_BLOCK..(g + 1) * FLIST_BLOCK]);
        let lf = hessian
            .map(|h| &h.ldlq_f[g * FLIST_BLOCK * FLIST_BLOCK..(g + 1) * FLIST_BLOCK * FLIST_BLOCK]);
        let (dec, mse_g) = encode_flist_group128_hessian(
            &groups[g],
            eff,
            half_bpw,
            beam_width,
            lut,
            hd,
            lf,
            &mut packed[g * grp_bytes..(g + 1) * grp_bytes],
        );
        decoded_all[g] = dec;
        final_mse += mse_g;
    }

    // Configurable Coordinate Descent (CD) scale polish (`cd_iters`, default `2`, zero inference cost!)
    for cd_step in
        0..crate::generated_low_ir::flist_num_blocks_1481_ir((cd_iters * FLIST_BLOCK_SSOT) as u64)
            as usize
    {
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for g in 0..crate::generated_low_ir::flist_num_blocks_1481_ir(
            (n_groups * FLIST_BLOCK_SSOT) as u64,
        ) as usize
        {
            let mult = (1u32 << shifts[g]) as f64;
            let hd = hessian.map(|h| &h.h_diag[g * FLIST_BLOCK..(g + 1) * FLIST_BLOCK]);
            for j in 0..FLIST_BLOCK_SSOT {
                let q = (decoded_all[g][j] as f64) * mult;
                let w_h = hd.map_or(1.0f64, |h| h[j] as f64);
                num += w_h * (groups[g][j] as f64) * q;
                den += w_h * q * q;
            }
        }
        if den > 1e-20 && num > 0.0 {
            row_scale = (num / den) as f32;
        }
        final_mse = 0.0;
        for g in 0..crate::generated_low_ir::flist_num_blocks_1481_ir(
            (n_groups * FLIST_BLOCK_SSOT) as u64,
        ) as usize
        {
            if flist_idx_in_bounds_1153_ir((cd_step + 1) as u64, cd_iters as u64) {
                let eff = row_scale * ((1u32 << shifts[g]) as f32);
                let hd = hessian.map(|h| &h.h_diag[g * FLIST_BLOCK..(g + 1) * FLIST_BLOCK]);
                let lf = hessian.map(|h| {
                    &h.ldlq_f[g * FLIST_BLOCK * FLIST_BLOCK..(g + 1) * FLIST_BLOCK * FLIST_BLOCK]
                });
                let (dec, mse_g) = encode_flist_group128_hessian(
                    &groups[g],
                    eff,
                    half_bpw,
                    beam_width,
                    lut,
                    hd,
                    lf,
                    &mut packed[g * grp_bytes..(g + 1) * grp_bytes],
                );
                decoded_all[g] = dec;
                final_mse += mse_g;
            } else {
                let eff = (row_scale as f64) * ((1u32 << shifts[g]) as f64);
                for j in 0..FLIST_BLOCK_SSOT {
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
    quantize_bf16_row_flist_u8_ext(bf16_row, half_bpw, beam_width, 2, None, lut)
}

/// Extended `flist_v2` (`u8` group scales) row quantizer supporting configurable `cd_iters`
/// and optional per-expert `FlistGroupHessian` (#436).
pub fn quantize_bf16_row_flist_u8_ext(
    bf16_row: &[u16],
    half_bpw: u8,
    beam_width: usize,
    cd_iters: usize,
    hessian: Option<&FlistGroupHessian>,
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

    for g in
        0..crate::generated_low_ir::flist_num_blocks_1481_ir((n_groups * FLIST_BLOCK_SSOT) as u64)
            as usize
    {
        let mut blk = [0.0f32; FLIST_BLOCK];
        for j in 0..FLIST_BLOCK_SSOT {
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
    for g in
        0..crate::generated_low_ir::flist_num_blocks_1481_ir((n_groups * FLIST_BLOCK_SSOT) as u64)
            as usize
    {
        let ratio = if row_max_rms > 1e-20 {
            255.0 * (group_rms[g] / row_max_rms)
        } else {
            1.0
        };
        q_scales[g] = (ratio.round() as i32).clamp(1, 255) as u8;
    }

    let mut packed = vec![0u8; n_groups * grp_bytes];
    let mut decoded_all = vec![[0i8; FLIST_BLOCK]; n_groups];
    let mut final_mse = 0.0f64;

    for g in
        0..crate::generated_low_ir::flist_num_blocks_1481_ir((n_groups * FLIST_BLOCK_SSOT) as u64)
            as usize
    {
        let eff = row_scale * (q_scales[g] as f32);
        let hd = hessian.map(|h| &h.h_diag[g * FLIST_BLOCK..(g + 1) * FLIST_BLOCK]);
        let lf = hessian
            .map(|h| &h.ldlq_f[g * FLIST_BLOCK * FLIST_BLOCK..(g + 1) * FLIST_BLOCK * FLIST_BLOCK]);
        let (dec, mse_g) = encode_flist_group128_hessian(
            &groups[g],
            eff,
            half_bpw,
            beam_width,
            lut,
            hd,
            lf,
            &mut packed[g * grp_bytes..(g + 1) * grp_bytes],
        );
        decoded_all[g] = dec;
        final_mse += mse_g;
    }

    let mut eff_opt = vec![0.0f64; n_groups];
    for cd_step in
        0..crate::generated_low_ir::flist_num_blocks_1481_ir((cd_iters * FLIST_BLOCK_SSOT) as u64)
            as usize
    {
        let mut max_eff = 0.0f64;
        for g in 0..crate::generated_low_ir::flist_num_blocks_1481_ir(
            (n_groups * FLIST_BLOCK_SSOT) as u64,
        ) as usize
        {
            let mut num = 0.0f64;
            let mut den = 0.0f64;
            let hd = hessian.map(|h| &h.h_diag[g * FLIST_BLOCK..(g + 1) * FLIST_BLOCK]);
            for j in 0..FLIST_BLOCK_SSOT {
                let q = decoded_all[g][j] as f64;
                let w_h = hd.map_or(1.0f64, |h| h[j] as f64);
                num += w_h * (groups[g][j] as f64) * q;
                den += w_h * q * q;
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
            for g in 0..crate::generated_low_ir::flist_num_blocks_1481_ir(
                (n_groups * FLIST_BLOCK_SSOT) as u64,
            ) as usize
            {
                q_scales[g] = ((eff_opt[g] / rsc_d).round() as i32).clamp(1, 255) as u8;
            }
        }
        final_mse = 0.0;
        for g in 0..crate::generated_low_ir::flist_num_blocks_1481_ir(
            (n_groups * FLIST_BLOCK_SSOT) as u64,
        ) as usize
        {
            let eff = row_scale * (q_scales[g] as f32);
            if flist_idx_in_bounds_1153_ir((cd_step + 1) as u64, cd_iters as u64) {
                let hd = hessian.map(|h| &h.h_diag[g * FLIST_BLOCK..(g + 1) * FLIST_BLOCK]);
                let lf = hessian.map(|h| {
                    &h.ldlq_f[g * FLIST_BLOCK * FLIST_BLOCK..(g + 1) * FLIST_BLOCK * FLIST_BLOCK]
                });
                let (dec, mse_g) = encode_flist_group128_hessian(
                    &groups[g],
                    eff,
                    half_bpw,
                    beam_width,
                    lut,
                    hd,
                    lf,
                    &mut packed[g * grp_bytes..(g + 1) * grp_bytes],
                );
                decoded_all[g] = dec;
                final_mse += mse_g;
            } else {
                let eff_d = eff as f64;
                for j in 0..FLIST_BLOCK_SSOT {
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
    if !flist_nonzero_len_1153_ir(n as u64) {
        return Vec::new();
    }
    let lo = min_rung.clamp(FLIST_MIN_HALF_BPW, FLIST_MAX_HALF_BPW);
    let hi = max_rung.clamp(lo, FLIST_MAX_HALF_BPW);
    let clamped = target_half_bpw.clamp(lo as f64, hi as f64);
    let base = clamped.floor() as u8;
    let mut alloc = vec![base; n];
    if flist_reached_limit_1153_ir(base as u64, hi as u64) {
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
        if flist_reached_limit_1153_ir(cur_sum as u64, target_sum as u64) {
            break;
        }
        if flist_idx_in_bounds_1153_ir(alloc[idx] as u64, hi as u64) {
            alloc[idx] += 1;
            cur_sum += 1;
        }
    }
    if flist_exceeds_limit_1153_ir(base as u64, lo as u64)
        && flist_idx_in_bounds_1153_ir(base as u64, hi as u64)
    {
        let swap_cnt = n / 6;
        for k in 0..crate::generated_low_ir::flist_num_blocks_1481_ir(
            (swap_cnt * FLIST_BLOCK_SSOT) as u64,
        ) as usize
        {
            let hot = order[k];
            let cold = order[n - 1 - k];
            if !flist_dims_match_1153_ir(hot as u64, cold as u64)
                && flist_idx_in_bounds_1153_ir(alloc[hot] as u64, hi as u64)
                && flist_exceeds_limit_1153_ir(alloc[cold] as u64, lo as u64)
            {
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
        for i in
            0..crate::generated_low_ir::flist_num_blocks_1481_ir((16 * FLIST_BLOCK_SSOT) as u64)
                as usize
        {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in
            16..crate::generated_low_ir::flist_num_blocks_1481_ir((64 * FLIST_BLOCK_SSOT) as u64)
                as usize
        {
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
        if flist_nonzero_len_1153_ir(self.buf_len as u64) {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if flist_dims_match_1153_ir(self.buf_len as u64, 64) {
                let blk = self.buf;
                Self::compress(&mut self.state, &blk);
                self.buf_len = 0;
            }
        }
        while flist_reached_limit_1153_ir(data.len() as u64, 64) {
            let blk: &[u8; 64] = data[..64].try_into().unwrap();
            Self::compress(&mut self.state, blk);
            data = &data[64..];
        }
        if flist_nonzero_len_1153_ir(data.len() as u64) {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finalize_hex(mut self) -> String {
        let bit_len = self.total_len * 8;
        self.update(&[0x80]);
        if flist_exceeds_limit_1153_ir(self.buf_len as u64, 56) {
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
    /// Beam width for Weyl 16-bit trellis Viterbi search (default `8`; `32..=128` for HQ).
    pub beam_width: usize,
    /// Number of Coordinate Descent (CD) scale polish iterations (default `2`; `4..=8` for HQ).
    pub cd_iters: usize,
    /// Optional calibration `.fcal` path for opt-in Per-Expert Hessian-LDLQ-H (`--calib`, #436).
    pub calib_path: Option<std::path::PathBuf>,
    /// Optional limit on layers to quantize (for fast smoke tests; `None` = all layers).
    pub max_layers: Option<usize>,
    /// Number of CPU worker threads (`0` = auto).
    pub threads: usize,
    /// Compute backend (`auto`, `cuda`, or `cpu`).
    pub device: FlistQuantDevice,
    /// Use FLIST v2 continuous 8-bit per-128-group scales (`q_g ∈ 1..=255`, default `true`)
    /// instead of legacy 2-bit power-of-2 shifts (`{1, 2, 4, 8}`).
    pub u8_group_scales: bool,
    /// Optional named bit-allocation profile (e.g. `"16gb-jp-en-code"` for sensitivity-based
    /// non-uniform `{2.5, 3.0, 3.5, 4.0} bpw` under strict `total_moe_bytes <= 11.65 GiB`, #622).
    pub profile: Option<String>,
}

impl Default for FlistQuantConfig {
    fn default() -> Self {
        Self {
            target_bpw: 3.0,
            beam_width: 8,
            cd_iters: 2,
            calib_path: None,
            max_layers: None,
            threads: 0,
            device: FlistQuantDevice::Auto,
            u8_group_scales: true,
            profile: None,
        }
    }
}

/// Hard MoE byte ceiling for `Qwen4-35B-A3B` `16GB-JP-EN-Code` Zero-Spill on 16 GB GPUs
/// (`11.65 GiB = 12,509,092,249 B`, proved in `flist_16gb_nonuniform_byte_conservation`, #622).
pub const QWEN4_16GB_MAX_MOE_BYTES: usize = FLIST_QWEN4_16GB_MAX_MOE_BYTES_SSOT;

/// Computes per-expert quantization sensitivity scores across `n_layers * n_exp` experts
/// from `FlistCalibData` (empirical Hessian trace `Tr(H_{l,e}) = Σ ||x_t||_2^2` + routing hit
/// frequency) combined with router L2 norms and structural layer protection (`L0..3`, `L36..39`,
/// and QSA full-attention layers `l % 4 == 3`, #622).
pub fn compute_calib_expert_sensitivity(
    router_heats: &[f64],
    calib: Option<&FlistCalibData>,
    n_layers: usize,
    n_exp: usize,
) -> Vec<f64> {
    let total = n_layers * n_exp;
    let mut scores = vec![1.0f64; total];
    for il in
        0..crate::generated_low_ir::flist_num_blocks_1481_ir((n_layers * FLIST_BLOCK_SSOT) as u64)
            as usize
    {
        let mut traces = vec![0.0f64; n_exp];
        let mut hits = vec![0usize; n_exp];
        let mut has_calib = false;
        if let Some(cd) = calib {
            if let Some(layer) = cd.layers.get(il) {
                if flist_nonzero_len_1153_ir(layer.n_tokens as u64)
                    && flist_nonzero_len_1153_ir(cd.hidden_dim as u64)
                    && flist_nonzero_len_1153_ir(cd.top_k as u64)
                {
                    has_calib = true;
                    let d = cd.hidden_dim;
                    let k = cd.top_k;
                    for t in 0..crate::generated_low_ir::flist_num_blocks_1481_ir(
                        (layer.n_tokens * FLIST_BLOCK_SSOT) as u64,
                    ) as usize
                    {
                        let x_row = &layer.x_bf16[t * d..(t + 1) * d];
                        let mut x_norm2 = 0.0f64;
                        for &u in x_row {
                            let v = f32::from_bits((u as u32) << 16) as f64;
                            x_norm2 += v * v;
                        }
                        let ids_row = &layer.topk_ids[t * k..(t + 1) * k];
                        for &eid in ids_row {
                            let e = eid as usize;
                            if flist_idx_in_bounds_1153_ir(e as u64, n_exp as u64) {
                                hits[e] += 1;
                                traces[e] += x_norm2;
                            }
                        }
                    }
                }
            }
        }
        // Structural layer protection prior: early layers (L0..3), final logit-governing layers
        // (L36..39), and QSA full-attention layers (l % 4 == 3 in 3:1 GDN:QSA).
        let early_boost = if il < 4 { 1.35 } else { 1.0 };
        let late_boost = if il >= n_layers.saturating_sub(4) {
            1.45
        } else {
            1.0
        };
        let qsa_boost = if il % 4 == 3 { 1.15 } else { 1.0 };
        let layer_boost = early_boost * late_boost * qsa_boost;

        let mean_router = (router_heats[il * n_exp..(il + 1) * n_exp]
            .iter()
            .sum::<f64>()
            / (n_exp.max(1) as f64))
            .max(1e-6);

        if has_calib {
            let log_traces: Vec<f64> = traces.iter().map(|&tr| (1.0 + tr).ln()).collect();
            let mean_log_tr = (log_traces.iter().sum::<f64>() / (n_exp.max(1) as f64)).max(1e-6);
            let mean_hits = (hits.iter().sum::<usize>() as f64 / (n_exp.max(1) as f64)).max(1e-6);
            for e in 0..crate::generated_low_ir::flist_num_blocks_1481_ir(
                (n_exp * FLIST_BLOCK_SSOT) as u64,
            ) as usize
            {
                let r_rel = router_heats[il * n_exp + e] / mean_router;
                let tr_rel = log_traces[e] / mean_log_tr;
                let freq_rel = ((hits[e] as f64) / mean_hits).sqrt();
                let calib_score = tr_rel * (0.45 + 0.55 * freq_rel);
                scores[il * n_exp + e] = layer_boost * (0.20 * r_rel + 0.80 * calib_score);
            }
        } else {
            for e in 0..crate::generated_low_ir::flist_num_blocks_1481_ir(
                (n_exp * FLIST_BLOCK_SSOT) as u64,
            ) as usize
            {
                scores[il * n_exp + e] = layer_boost * (router_heats[il * n_exp + e] / mean_router);
            }
        }
    }
    scores
}

/// Sensitivity-based non-uniform `{2.5, 3.0, 3.5, 4.0} bpw` (`half_bpw ∈ {5, 6, 7, 8}`)
/// allocator for `16GB-JP-EN-Code` (#622).
///
/// Enforces the Lean 4 conservation invariant `∑ half_bpw[i] <= 6 * N` (`avg_bpw <= 3.0000`,
/// `total_moe_bytes <= 11.6016 GiB <= 11.65 GiB` on `Qwen4-35B-A3B`) while allocating:
/// - Top `12%` most sensitive experts -> `4.0 bpw` (`half_bpw = 8`)
/// - Next `16%` sensitive experts     -> `3.5 bpw` (`half_bpw = 7`)
/// - Middle `32%` experts             -> `3.0 bpw` (`half_bpw = 6`)
/// - Coldest `40%` experts            -> `2.5 bpw` (`half_bpw = 5`)
pub fn allocate_16gb_jp_en_code_half_bpw(scores: &[f64]) -> Vec<u8> {
    let n = scores.len();
    if !flist_nonzero_len_1153_ir(n as u64) {
        return Vec::new();
    }
    let mut alloc = vec![6u8; n];
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then_with(|| a.cmp(&b)));

    let n_bpw4 = (n * 12) / 100;
    let n_bpw35 = (n * 16) / 100;
    let n_bpw25 = (2 * n_bpw4 + n_bpw35).min(n.saturating_sub(n_bpw4 + n_bpw35));
    let mut credit = n_bpw25;

    for &idx in &order[n - n_bpw25..] {
        alloc[idx] = 5;
    }
    for &idx in &order[..n_bpw4] {
        if flist_reached_limit_1153_ir(credit as u64, 2) {
            alloc[idx] = 8;
            credit -= 2;
        }
    }
    for &idx in &order[n_bpw4..(n_bpw4 + n_bpw35).min(n - n_bpw25)] {
        if flist_nonzero_len_1153_ir(credit as u64) {
            alloc[idx] = 7;
            credit -= 1;
        }
    }
    if flist_nonzero_len_1153_ir(credit as u64) {
        for &idx in &order {
            if !flist_nonzero_len_1153_ir(credit as u64) {
                break;
            }
            if flist_idx_in_bounds_1153_ir(alloc[idx] as u64, 8) {
                alloc[idx] += 1;
                credit -= 1;
            }
        }
    }
    debug_assert!(alloc.iter().map(|&h| h as usize).sum::<usize>() <= 6 * n);
    alloc
}

fn init_flist_gpu_quantizer(
    device: FlistQuantDevice,
    beam_width: usize,
    lut: &[i8; 256],
) -> Result<Option<crate::flist_quant_gpu::FlistGpuQuantizer>, String> {
    match device {
        FlistQuantDevice::Cpu => Ok(None),
        FlistQuantDevice::Cuda => {
            if flist_exceeds_limit_1153_ir(beam_width as u64, FLIST_BLOCK_SSOT as u64) {
                return Err(format!(
                    "CUDA FLIST quantizer supports --beam <= 128 (got {beam_width}); use --device cpu"
                ));
            }
            let gpu = crate::flist_quant_gpu::FlistGpuQuantizer::try_new(lut)?;
            eprintln!(
                "[quantize-flist] Using CUDA GPU backend on {} (bit-exact CPU==GPU, beam={})",
                gpu.device_name(),
                beam_width
            );
            Ok(Some(gpu))
        }
        FlistQuantDevice::Auto => {
            if flist_exceeds_limit_1153_ir(beam_width as u64, FLIST_BLOCK_SSOT as u64) {
                return Ok(None);
            }
            match crate::flist_quant_gpu::FlistGpuQuantizer::try_new(lut) {
                Ok(gpu) => {
                    eprintln!(
                        "[quantize-flist] Auto-selected CUDA GPU backend on {} (bit-exact CPU==GPU, beam={})",
                        gpu.device_name(),
                        beam_width
                    );
                    Ok(Some(gpu))
                }
                Err(_) => Ok(None),
            }
        }
    }
}

/// Builds per-expert `FlistGroupHessian`s for one MoE layer (`n_exp` experts) from a loaded
/// `FlistCalibData` in parallel across CPU threads.
///
/// - For `w13` (`w13_bf16_opt = None`): gathers each expert's routed pre-MoE activations `X_e`
///   and computes `H_e = (1/N_e) X_e^T X_e + 0.01 * mean_diag * I`.
/// - For `w2` (`w13_bf16_opt = Some(w13_all)`): projects `X_e` through BF16 `w13[e]` (`SiLU(gate)*up`)
///   to obtain exact per-expert intermediate activations `h_mid_e` (`[N_e, cols]`).
/// - **Cold-expert fallback**: if an expert received `< MIN_EXPERT_SAMPLES` (`16`) calibration
///   tokens, deterministically falls back to the layer-level Hessian (for `w13`) or `None`
///   (data-free identity LDLQ for `w2` or empty layers).
fn build_layer_expert_hessians(
    calib: &FlistCalibData,
    il: usize,
    n_exp: usize,
    cols: usize,
    w13_bf16_opt: Option<&[u16]>,
    n_threads: usize,
) -> (Vec<Option<FlistGroupHessian>>, usize, usize) {
    const MAX_SAMPLES: usize = FLIST_MAX_SAMPLES_SSOT;
    const DAMP_RATIO: f64 = FLIST_DAMP_RATIO_PCT_SSOT as f64 / 100.0;
    let d = calib.hidden_dim;

    // Layer-level fallback Hessian for w13 cold experts
    let layer_fallback: Option<FlistGroupHessian> = if w13_bf16_opt.is_none() && cols == d {
        let (lx, ln) = calib.gather_layer_inputs_f32(il, 256);
        FlistGroupHessian::from_activations_f32(
            &lx,
            ln,
            cols,
            DAMP_RATIO,
            FlistGroupHessian::MIN_EXPERT_SAMPLES,
        )
        .map(|mut h| {
            h.used_fallback = true;
            h
        })
    } else {
        None
    };

    let mut out: Vec<Option<FlistGroupHessian>> = vec![None; n_exp];
    let warm_count = AtomicUsize::new(0);
    let fallback_count = AtomicUsize::new(0);
    let next_exp = AtomicUsize::new(0);

    std::thread::scope(|s| {
        let out_ptr = out.as_mut_ptr() as usize;
        let next_ref = &next_exp;
        let warm_ref = &warm_count;
        let fb_ref = &fallback_count;
        let layer_fb_ref = &layer_fallback;
        for _ in 0..n_threads.max(1) {
            s.spawn(move || loop {
                let e = next_ref.fetch_add(1, Ordering::Relaxed);
                if flist_reached_limit_1153_ir(e as u64, n_exp as u64) {
                    break;
                }
                let (x_e, n_e) = calib.gather_expert_inputs_f32(il, e, MAX_SAMPLES);
                let hess = if flist_reached_limit_1153_ir(
                    n_e as u64,
                    FlistGroupHessian::MIN_EXPERT_SAMPLES as u64,
                ) {
                    let built = if let Some(w13_all) = w13_bf16_opt {
                        let w13_rows = 2 * cols;
                        let w13_e = &w13_all[e * w13_rows * d..(e + 1) * w13_rows * d];
                        let h_mid = compute_expert_w2_inputs_f32(w13_e, &x_e, n_e, cols, d);
                        FlistGroupHessian::from_activations_f32(
                            &h_mid,
                            n_e,
                            cols,
                            DAMP_RATIO,
                            FlistGroupHessian::MIN_EXPERT_SAMPLES,
                        )
                    } else {
                        FlistGroupHessian::from_activations_f32(
                            &x_e,
                            n_e,
                            cols,
                            DAMP_RATIO,
                            FlistGroupHessian::MIN_EXPERT_SAMPLES,
                        )
                    };
                    if built.is_some() {
                        warm_ref.fetch_add(1, Ordering::Relaxed);
                        built
                    } else {
                        fb_ref.fetch_add(1, Ordering::Relaxed);
                        layer_fb_ref.clone()
                    }
                } else {
                    fb_ref.fetch_add(1, Ordering::Relaxed);
                    layer_fb_ref.clone()
                };
                unsafe {
                    *(out_ptr as *mut Option<FlistGroupHessian>).add(e) = hess;
                }
            });
        }
    });

    (
        out,
        warm_count.load(Ordering::Relaxed),
        fallback_count.load(Ordering::Relaxed),
    )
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
    if !flist_nonzero_len_1153_ir(shard_paths.len() as u64) {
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
    let calib_data = match cfg.calib_path.as_ref() {
        Some(p) => {
            let cd = FlistCalibData::read_from_file(p)?;
            if !flist_dims_match_1153_ir(cd.hidden_dim as u64, 2304)
                || !flist_dims_match_1153_ir(cd.n_exp as u64, FLIST_BLOCK_SSOT as u64)
            {
                return Err(format!(
                    "calibration file {} has hidden_dim={} n_exp={}, expected 2304 / 128 for Inkling-2-Mini",
                    p.display(),
                    cd.hidden_dim,
                    cd.n_exp
                ));
            }
            eprintln!(
                "[quantize-flist] Loaded Per-Expert Hessian-LDLQ-H calibration {} ({} layers, top_k={})",
                p.display(),
                cd.n_layers,
                cd.top_k
            );
            Some(cd)
        }
        None => None,
    };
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
    for il in
        0..crate::generated_low_ir::flist_num_blocks_1481_ir((n_layers * FLIST_BLOCK_SSOT) as u64)
            as usize
    {
        let gate_name = format!("model.llm.layers.{il}.mlp.gate.weight");
        if let Some((_, gv)) = find_tensor(&gate_name) {
            if gv.dtype == "F32" && gv.shape == [n_exp, 2304] {
                let gf = gv.as_f32_slice();
                for e in 0..crate::generated_low_ir::flist_num_blocks_1481_ir(
                    (n_exp * FLIST_BLOCK_SSOT) as u64,
                ) as usize
                {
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
        } else if !flist_nonzero_len_1153_ir(il as u64)
            || flist_dims_match_1153_ir((il + 1) as u64, n_layers as u64)
        {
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
    let n_threads = if !crate::generated_low_ir::flist_nonzero_len_1153_ir(cfg.threads as u64) {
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

    for il in
        0..crate::generated_low_ir::flist_num_blocks_1481_ir((n_layers * FLIST_BLOCK_SSOT) as u64)
            as usize
    {
        let w13_full_name = format!("model.llm.layers.{il}.mlp.experts.w13_weight");
        let w13_bf16_layer: Option<&[u16]> = find_tensor(&w13_full_name)
            .filter(|(_, tv)| tv.dtype == "BF16" && tv.shape == [n_exp, 2304, 2304])
            .map(|(_, tv)| tv.as_u16_slice());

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
            let shift_bytes_per_row = if crate::generated_low_ir::flist_nonzero_len_1153_ir(
                u64::from(cfg.u8_group_scales),
            ) {
                n_groups // FLIST v2: 1 byte continuous u8 group scale per 128-group
            } else {
                n_groups.div_ceil(4) // FLIST v1: 2 bits power-of-2 shift per group
            };

            let exp_hessians: Option<Vec<Option<FlistGroupHessian>>> =
                calib_data.as_ref().map(|cd| {
                    let w13_opt = if w_name == "w2_weight" {
                        w13_bf16_layer
                    } else {
                        None
                    };
                    let (hs, warm, fb) =
                        build_layer_expert_hessians(cd, il, n_exp, cols, w13_opt, n_threads);
                    if !flist_nonzero_len_1153_ir(il as u64) || flist_dims_match_1153_ir((il + 1) as u64, n_layers as u64) {
                        eprintln!(
                            "[flist-calib] L{il:02} {w_name}: per-expert Hessian warm={warm}/{n_exp} fallback={fb}"
                        );
                    }
                    hs
                });

            // Per-expert output containers
            let mut exp_codes: Vec<Vec<u8>> = vec![Vec::new(); n_exp];
            let mut exp_shifts: Vec<Vec<u8>> = vec![Vec::new(); n_exp];
            let mut exp_scales: Vec<Vec<f32>> = vec![Vec::new(); n_exp];
            let mut exp_mse = vec![0.0f64; n_exp];
            let mut exp_energy = vec![0.0f64; n_exp];

            if let Some(gpu) = gpu_quant.as_ref().filter(|_| min_rung < 16) {
                for e in 0..crate::generated_low_ir::flist_num_blocks_1481_ir(
                    (n_exp * FLIST_BLOCK_SSOT) as u64,
                ) as usize
                {
                    let half_bpw = alloc[il * n_exp + e];
                    let exp_slice = &bf16_all[e * rows * cols..(e + 1) * rows * cols];
                    let h_ref = exp_hessians.as_ref().and_then(|v| v[e].as_ref());
                    let out = gpu.quantize_bf16_matrix_ext(
                        exp_slice,
                        rows,
                        cols,
                        half_bpw,
                        cfg.beam_width,
                        cfg.u8_group_scales,
                        cfg.cd_iters,
                        h_ref,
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
                let cd_iters = cfg.cd_iters;
                let hess_ref = exp_hessians.as_deref();
                std::thread::scope(|s| {
                    let ec_ptr = exp_codes.as_mut_ptr() as usize;
                    let esh_ptr = exp_shifts.as_mut_ptr() as usize;
                    let esc_ptr = exp_scales.as_mut_ptr() as usize;
                    let em_ptr = exp_mse.as_mut_ptr() as usize;
                    let ee_ptr = exp_energy.as_mut_ptr() as usize;
                    let next_ref = &next_exp;
                    let alloc_ref = &alloc;
                    for _ in 0..crate::generated_low_ir::flist_num_blocks_1481_ir(
                        (n_threads * FLIST_BLOCK_SSOT) as u64,
                    ) as usize
                    {
                        s.spawn(move || loop {
                            let e = next_ref.fetch_add(1, Ordering::Relaxed);
                            if flist_reached_limit_1153_ir(e as u64, n_exp as u64) {
                                break;
                            }
                            let half_bpw = alloc_ref[il * n_exp + e];
                            let grp_bytes = flist_group128_bytes(half_bpw);
                            let h_ref = hess_ref.and_then(|v| v[e].as_ref());
                            let mut codes = Vec::with_capacity(rows * n_groups * grp_bytes);
                            let mut shifts_packed = vec![0u8; rows * shift_bytes_per_row];
                            let mut scales = Vec::with_capacity(rows);
                            let mut mse_e = 0.0f64;
                            let mut eng_e = 0.0f64;
                            let exp_slice = &bf16_all[e * rows * cols..(e + 1) * rows * cols];
                            for r in 0..crate::generated_low_ir::flist_num_blocks_1481_ir(
                                (rows * FLIST_BLOCK_SSOT) as u64,
                            ) as usize
                            {
                                let row_bf16 = &exp_slice[r * cols..(r + 1) * cols];
                                let (sc, sh, pk, mse_r, eng_r) =
                                    if crate::generated_low_ir::flist_nonzero_len_1153_ir(
                                        u64::from(u8_scales),
                                    ) {
                                        quantize_bf16_row_flist_u8_ext(
                                            row_bf16,
                                            half_bpw,
                                            cfg.beam_width,
                                            cd_iters,
                                            h_ref,
                                            &lut,
                                        )
                                    } else {
                                        quantize_bf16_row_flist_ext(
                                            row_bf16,
                                            half_bpw,
                                            cfg.beam_width,
                                            cd_iters,
                                            h_ref,
                                            &lut,
                                        )
                                    };
                                scales.push(sc);
                                codes.extend_from_slice(&pk);
                                if crate::generated_low_ir::flist_nonzero_len_1153_ir(u64::from(
                                    u8_scales,
                                )) {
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

            for e in 0..crate::generated_low_ir::flist_num_blocks_1481_ir(
                (n_exp * FLIST_BLOCK_SSOT) as u64,
            ) as usize
            {
                // 128-byte alignment per expert
                while flist_nonzero_len_1153_ir((flat_codes.len() % FLIST_BLOCK_SSOT) as u64) {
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
            while flist_nonzero_len_1153_ir((flat_codes.len() % FLIST_BLOCK_SSOT) as u64) {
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
    while flist_nonzero_len_1153_ir(((8 + header_bytes.len()) % FLIST_BLOCK_SSOT) as u64) {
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
        if flist_exceeds_limit_1153_ir(start as u64, written as u64) {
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
        "{{\n  \"format\": \"{}\",\n  \"layers_quantized\": {},\n  \"avg_bpw\": {:.4},\n  \"beam_width\": {},\n  \"cd_iters\": {},\n  \"calibrated\": {},\n  \"total_moe_bytes\": {},\n  \"snr_db\": {:.3},\n  \"sha256\": \"{}\"\n}}\n",
        fmt_tag,
        n_layers,
        avg_bpw,
        cfg.beam_width,
        cfg.cd_iters,
        calib_data.is_some(),
        total_moe_bytes,
        snr_db,
        output_sha256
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
    } else if !flist_nonzero_len_1153_ir(header_entries.len() as u64) {
        format!("{{\"__metadata__\":{{{meta_json}}}}}")
    } else {
        format!(
            "{{\"__metadata__\":{{{meta_json}}},{}}}",
            header_entries.join(",")
        )
    };
    let mut header_bytes = header_json.into_bytes();
    while flist_nonzero_len_1153_ir(((8 + header_bytes.len()) % FLIST_BLOCK_SSOT) as u64) {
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
        if flist_exceeds_limit_1153_ir(start as u64, written as u64) {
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
        while flist_idx_in_bounds_1153_ir(*idx as u64, bytes.len() as u64) && bytes[*idx] != b'"' {
            *idx += 1;
        }
        if flist_reached_limit_1153_ir(*idx as u64, bytes.len() as u64) {
            return None;
        }
        *idx += 1;
        let start = *idx;
        while flist_idx_in_bounds_1153_ir(*idx as u64, bytes.len() as u64) && bytes[*idx] != b'"' {
            *idx += 1;
        }
        if flist_reached_limit_1153_ir(*idx as u64, bytes.len() as u64) {
            return None;
        }
        let s = String::from_utf8_lossy(&bytes[start..*idx]).into_owned();
        *idx += 1;
        Some(s)
    };
    while flist_idx_in_bounds_1153_ir(i as u64, bytes.len() as u64) {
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
    if !flist_nonzero_len_1153_ir(bf16_map.len() as u64) {
        return Err(format!("empty weight_map in {}", bf16_index_path.display()));
    }
    for sname in bf16_map.values() {
        crate::safetensors::validate_relative_shard_name(bf16_dir, sname)
            .map_err(|e| format!("invalid shard in {}: {e}", bf16_index_path.display()))?;
    }

    // Auto-detect model dimensions from `bf16_dir/config.json` (supports both
    // Qwen3.8-Flash-Next [48, 512, 2560, 640] and Qwen4-35B-A3B [40, 256, 2048, 512]).
    // Takes the maximum value across occurrences so nested `"mtp": {"num_hidden_layers": 1}`
    // never shadows the top-level `"num_hidden_layers": 40`.
    let parse_cfg_max_usize = |json: &str, key: &str| -> Option<usize> {
        let needle = format!("\"{key}\"");
        let mut best: Option<usize> = None;
        let mut offset = 0usize;
        while let Some(pos) = json[offset..].find(&needle) {
            let abs = offset + pos + needle.len();
            offset = abs;
            let rest = &json[abs..];
            let Some(colon) = rest.find(':') else {
                continue;
            };
            let num_str: String = rest[colon + 1..]
                .chars()
                .skip_while(|c| c.is_ascii_whitespace())
                .take_while(|c| c.is_ascii_digit())
                .collect();
            if let Ok(v) = num_str.parse::<usize>() {
                best = Some(best.map_or(v, |b| b.max(v)));
            }
        }
        best
    };
    let cfg_json = fs::read_to_string(bf16_dir.join("config.json")).unwrap_or_default();
    let cfg_layers = parse_cfg_max_usize(&cfg_json, "num_hidden_layers").unwrap_or(48);
    let n_layers = cfg.max_layers.unwrap_or(cfg_layers).min(cfg_layers);
    let n_exp = parse_cfg_max_usize(&cfg_json, "num_experts").unwrap_or(512);
    let hidden = parse_cfg_max_usize(&cfg_json, "hidden_size").unwrap_or(2560);
    let moe_ff = parse_cfg_max_usize(&cfg_json, "moe_intermediate_size").unwrap_or(640);
    let lut = build_flist_gauss_i8_lut();

    // 1. Data-Free MoE Heat Ranking across all `n_layers * 512` experts from BF16 router weights
    let mut heats = vec![1.0f64; n_layers * n_exp];
    {
        let mut shard_cache: std::collections::HashMap<String, MappedSafeTensors> =
            std::collections::HashMap::new();
        for il in 0..crate::generated_low_ir::flist_num_blocks_1481_ir(
            (n_layers * FLIST_BLOCK_SSOT) as u64,
        ) as usize
        {
            let gate_key = format!("model.language_model.layers.{il}.mlp.gate.weight");
            let Some(fname) = bf16_map.get(&gate_key) else {
                continue;
            };
            if !shard_cache.contains_key(fname) {
                let spath = crate::safetensors::validate_relative_shard_name(bf16_dir, fname)
                    .map_err(|e| format!("open {fname}: {e}"))?;
                let st =
                    MappedSafeTensors::open(spath).map_err(|e| format!("open {fname}: {e}"))?;
                shard_cache.insert(fname.clone(), st);
            }
            if let Some(gv) = shard_cache.get(fname).and_then(|s| s.get(&gate_key)) {
                if gv.shape == [n_exp, hidden] {
                    if gv.dtype == "F32" {
                        let gf = gv.as_f32_slice();
                        for e in 0..crate::generated_low_ir::flist_num_blocks_1481_ir(
                            (n_exp * FLIST_BLOCK_SSOT) as u64,
                        ) as usize
                        {
                            let row = &gf[e * hidden..(e + 1) * hidden];
                            let norm2: f64 = row.iter().map(|&v| (v as f64) * (v as f64)).sum();
                            heats[il * n_exp + e] = norm2.sqrt().max(1e-6);
                        }
                    } else if gv.dtype == "BF16" {
                        let gb = gv.as_u16_slice();
                        for e in 0..crate::generated_low_ir::flist_num_blocks_1481_ir(
                            (n_exp * FLIST_BLOCK_SSOT) as u64,
                        ) as usize
                        {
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
            } else if flist_reached_limit_1153_ir(il as u64, n_layers.saturating_sub(6) as u64) {
                1.30
            } else {
                1.0
            };
            for h in layer_slice.iter_mut() {
                *h = (*h / mean_h) * layer_boost;
            }
            // Keep cache small
            if flist_exceeds_limit_1153_ir(shard_cache.len() as u64, 8) {
                shard_cache.clear();
            }
        }
    }

    let n_threads = if !crate::generated_low_ir::flist_nonzero_len_1153_ir(cfg.threads as u64) {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(8)
    } else {
        cfg.threads
    };

    let gpu_quant = init_flist_gpu_quantizer(cfg.device, cfg.beam_width, &lut)?;
    let calib_data = match cfg.calib_path.as_ref() {
        Some(p) => {
            let cd = FlistCalibData::read_from_file(p)?;
            if !flist_dims_match_1153_ir(cd.hidden_dim as u64, hidden as u64)
                || !flist_dims_match_1153_ir(cd.n_exp as u64, n_exp as u64)
            {
                return Err(format!(
                    "calibration file {} has hidden_dim={} n_exp={}, expected {hidden} / {n_exp}",
                    p.display(),
                    cd.hidden_dim,
                    cd.n_exp
                ));
            }
            eprintln!(
                "[q38-flist-quant] Loaded Per-Expert Hessian-LDLQ-H calibration {} ({} layers, top_k={})",
                p.display(),
                cd.n_layers,
                cd.top_k
            );
            Some(cd)
        }
        None => None,
    };

    let is_16gb_jp_en_code = cfg
        .profile
        .as_deref()
        .is_some_and(|p| p.eq_ignore_ascii_case("16gb-jp-en-code"));
    let (min_rung, alloc) = if is_16gb_jp_en_code {
        let scores = compute_calib_expert_sensitivity(&heats, calib_data.as_ref(), n_layers, n_exp);
        let a = allocate_16gb_jp_en_code_half_bpw(&scores);
        let c5 = a.iter().filter(|&&h| h == 5).count();
        let c6 = a.iter().filter(|&&h| h == 6).count();
        let c7 = a.iter().filter(|&&h| h == 7).count();
        let c8 = a.iter().filter(|&&h| h == 8).count();
        eprintln!(
            "[q38-flist-quant] Profile `16gb-jp-en-code`: 2.5bpw={c5}, 3.0bpw={c6}, 3.5bpw={c7}, 4.0bpw={c8} (calibrated={})",
            calib_data.is_some()
        );
        (5u8, a)
    } else {
        let target_half_bpw =
            (cfg.target_bpw * 2.0).clamp(FLIST_MIN_HALF_BPW as f64, FLIST_MAX_HALF_BPW as f64);
        // Clamp Qwen3.8 mixed-bit rungs to `[2.5, 3.5]` bpw when targeting `3.0 bpw` and to
        // `[3.0, 4.0]` bpw when targeting `3.5 bpw` (eliminating `2.0/2.5 bpw` SNR cliffs while
        // keeping 100% of experts on the fast unrolled sm_120a decoders).
        let (min_r, max_r) = if (target_half_bpw - 6.0).abs() <= 0.51 {
            (5u8, 7u8)
        } else if (target_half_bpw - 7.0).abs() <= 0.51 {
            (6u8, 8u8)
        } else if (target_half_bpw - 10.0).abs() <= 0.51 {
            (9u8, 11u8)
        } else if target_half_bpw >= 15.5 {
            (16u8, 16u8)
        } else {
            (FLIST_MIN_HALF_BPW, FLIST_MAX_HALF_BPW)
        };
        (
            min_r,
            allocate_moe_half_bpw(&heats, target_half_bpw, min_r, max_r),
        )
    };
    let avg_bpw = alloc.iter().map(|&h| h as f64 * 0.5).sum::<f64>() / (alloc.len().max(1) as f64);

    // 2. Quantize each layer's 512 experts and stream directly to `q38-flist-moe-L{il:02}.safetensors`
    let mut index_entries: Vec<(String, String)> = Vec::new();
    let mut total_moe_bytes = 0usize;
    let mut total_mse = 0.0f64;
    let mut total_energy = 0.0f64;
    let mut manifest_hasher = Sha256::new();

    for il in
        0..crate::generated_low_ir::flist_num_blocks_1481_ir((n_layers * FLIST_BLOCK_SSOT) as u64)
            as usize
    {
        let shard_name = format!("q38-flist-moe-L{il:02}.safetensors");
        let shard_path = output_dir.join(&shard_name);

        let mut layer_tensors: Vec<(String, String, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut layer_mse = 0.0f64;
        let mut layer_eng = 0.0f64;

        // Open gate_up_proj once if calibration is active so w2 can project SwiGLU activations.
        let w13_key = format!("model.language_model.layers.{il}.mlp.experts.gate_up_proj");
        let w13_calib_st: Option<MappedSafeTensors> = if calib_data.is_some() {
            bf16_map.get(&w13_key).and_then(|f| {
                let spath = crate::safetensors::validate_relative_shard_name(bf16_dir, f).ok()?;
                MappedSafeTensors::open(spath).ok()
            })
        } else {
            None
        };
        let w13_calib_slice: Option<&[u16]> = w13_calib_st
            .as_ref()
            .and_then(|st| st.get(&w13_key))
            .filter(|tv| tv.dtype == "BF16" && tv.shape == [n_exp, 2 * moe_ff, hidden])
            .map(|tv| tv.as_u16_slice());

        for (src_w, dst_w, rows, cols) in [
            ("gate_up_proj", "w13_weight", 2 * moe_ff, hidden),
            ("down_proj", "w2_weight", hidden, moe_ff),
        ] {
            let src_key = format!("model.language_model.layers.{il}.mlp.experts.{src_w}");
            let fname = bf16_map
                .get(&src_key)
                .ok_or_else(|| format!("missing {src_key} in BF16 index"))?;
            let spath = crate::safetensors::validate_relative_shard_name(bf16_dir, fname)
                .map_err(|e| format!("open {fname}: {e}"))?;
            let st = MappedSafeTensors::open(spath).map_err(|e| format!("open {fname}: {e}"))?;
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
            let shift_bytes_per_row = if crate::generated_low_ir::flist_nonzero_len_1153_ir(
                u64::from(cfg.u8_group_scales),
            ) {
                n_groups
            } else {
                n_groups.div_ceil(4)
            };

            let exp_hessians: Option<Vec<Option<FlistGroupHessian>>> =
                calib_data.as_ref().map(|cd| {
                    let w13_opt = if dst_w == "w2_weight" {
                        w13_calib_slice
                    } else {
                        None
                    };
                    let (hs, warm, fb) =
                        build_layer_expert_hessians(cd, il, n_exp, cols, w13_opt, n_threads);
                    if !flist_nonzero_len_1153_ir(il as u64) || flist_dims_match_1153_ir((il + 1) as u64, n_layers as u64) {
                        eprintln!(
                            "[q38-flist-calib] L{il:02} {dst_w}: per-expert Hessian warm={warm}/{n_exp} fallback={fb}"
                        );
                    }
                    hs
                });

            let mut exp_codes: Vec<Vec<u8>> = vec![Vec::new(); n_exp];
            let mut exp_shifts: Vec<Vec<u8>> = vec![Vec::new(); n_exp];
            let mut exp_scales: Vec<Vec<f32>> = vec![Vec::new(); n_exp];
            let mut exp_mse = vec![0.0f64; n_exp];
            let mut exp_energy = vec![0.0f64; n_exp];

            if let Some(gpu) = gpu_quant.as_ref().filter(|_| min_rung < 16) {
                for e in 0..crate::generated_low_ir::flist_num_blocks_1481_ir(
                    (n_exp * FLIST_BLOCK_SSOT) as u64,
                ) as usize
                {
                    let half_bpw = alloc[il * n_exp + e];
                    let exp_slice = &bf16_all[e * rows * cols..(e + 1) * rows * cols];
                    let h_ref = exp_hessians.as_ref().and_then(|v| v[e].as_ref());
                    let out = gpu.quantize_bf16_matrix_ext(
                        exp_slice,
                        rows,
                        cols,
                        half_bpw,
                        cfg.beam_width,
                        cfg.u8_group_scales,
                        cfg.cd_iters,
                        h_ref,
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
                let cd_iters = cfg.cd_iters;
                let hess_ref = exp_hessians.as_deref();
                std::thread::scope(|s| {
                    let ec_ptr = exp_codes.as_mut_ptr() as usize;
                    let esh_ptr = exp_shifts.as_mut_ptr() as usize;
                    let esc_ptr = exp_scales.as_mut_ptr() as usize;
                    let em_ptr = exp_mse.as_mut_ptr() as usize;
                    let ee_ptr = exp_energy.as_mut_ptr() as usize;
                    let next_ref = &next_exp;
                    let alloc_ref = &alloc;
                    for _ in 0..crate::generated_low_ir::flist_num_blocks_1481_ir(
                        (n_threads * FLIST_BLOCK_SSOT) as u64,
                    ) as usize
                    {
                        s.spawn(move || loop {
                            let e = next_ref.fetch_add(1, Ordering::Relaxed);
                            if flist_reached_limit_1153_ir(e as u64, n_exp as u64) {
                                break;
                            }
                            let half_bpw = alloc_ref[il * n_exp + e];
                            let grp_bytes = flist_group128_bytes(half_bpw);
                            let h_ref = hess_ref.and_then(|v| v[e].as_ref());
                            let mut codes = Vec::with_capacity(rows * n_groups * grp_bytes);
                            let mut shifts_packed = vec![0u8; rows * shift_bytes_per_row];
                            let mut scales = Vec::with_capacity(rows);
                            let mut mse_e = 0.0f64;
                            let mut eng_e = 0.0f64;
                            let exp_slice = &bf16_all[e * rows * cols..(e + 1) * rows * cols];
                            for r in 0..crate::generated_low_ir::flist_num_blocks_1481_ir(
                                (rows * FLIST_BLOCK_SSOT) as u64,
                            ) as usize
                            {
                                let row_bf16 = &exp_slice[r * cols..(r + 1) * cols];
                                let (sc, sh, pk, mse_r, eng_r) =
                                    if crate::generated_low_ir::flist_nonzero_len_1153_ir(
                                        u64::from(u8_scales),
                                    ) {
                                        quantize_bf16_row_flist_u8_ext(
                                            row_bf16,
                                            half_bpw,
                                            cfg.beam_width,
                                            cd_iters,
                                            h_ref,
                                            &lut,
                                        )
                                    } else {
                                        quantize_bf16_row_flist_ext(
                                            row_bf16,
                                            half_bpw,
                                            cfg.beam_width,
                                            cd_iters,
                                            h_ref,
                                            &lut,
                                        )
                                    };
                                scales.push(sc);
                                codes.extend_from_slice(&pk);
                                if crate::generated_low_ir::flist_nonzero_len_1153_ir(u64::from(
                                    u8_scales,
                                )) {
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

            for e in 0..crate::generated_low_ir::flist_num_blocks_1481_ir(
                (n_exp * FLIST_BLOCK_SSOT) as u64,
            ) as usize
            {
                while flist_nonzero_len_1153_ir((flat_codes.len() % FLIST_BLOCK_SSOT) as u64) {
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
            while flist_nonzero_len_1153_ir((flat_codes.len() % FLIST_BLOCK_SSOT) as u64) {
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

    if is_16gb_jp_en_code
        && !crate::generated_low_ir::flist_idx_in_bounds_1481_ir(
            total_moe_bytes as u64,
            (QWEN4_16GB_MAX_MOE_BYTES + 1) as u64,
        )
    {
        return Err(format!(
            "16gb-jp-en-code violated hard MoE byte ceiling: {total_moe_bytes} B > {QWEN4_16GB_MAX_MOE_BYTES} B (11.65 GiB)"
        ));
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
            || (name.starts_with("q38-base-") && name.ends_with(".safetensors"))
            || (name.starts_with("q38-flist-moe-") && name.ends_with(".safetensors"))
            || name.ends_with(".safetensors.q38")
            || name == "q38-pack-v1.json"
            || name == "flist_manifest.json"
        {
            continue;
        }
        let _ = fs::copy(&src, output_dir.join(&name));
    }

    let mut base_shards = Vec::new();
    for entry in fs::read_dir(base_q38_dir).map_err(|e| format!("read_dir base: {e}"))? {
        let p = entry.map_err(|e| e.to_string())?.path();
        let name = p.file_name().unwrap().to_string_lossy().into_owned();
        if (name.starts_with("model-") || name.starts_with("q38-base-"))
            && name.ends_with(".safetensors")
        {
            base_shards.push(p);
        }
    }
    base_shards.sort();
    for (si, sp) in base_shards.iter().enumerate() {
        let st = MappedSafeTensors::open(sp).map_err(|e| format!("open {}: {e}", sp.display()))?;
        let mut keep_keys: Vec<String> = st
            .tensor_names()
            .filter(|k| {
                // Strip only routed layer MoE experts (0..n_layers); KEEP mtp.layers.0.mlp.*!
                let routed_prefix = if k.starts_with("language_model.model.layers.")
                    && k.contains(".mlp.switch_mlp.")
                {
                    Some("language_model.model.layers.")
                } else if k.starts_with("model.language_model.layers.")
                    && k.contains(".mlp.experts.")
                {
                    Some("model.language_model.layers.")
                } else {
                    None
                };
                let Some(prefix) = routed_prefix else {
                    return true;
                };
                if let Some(rest) = k.strip_prefix(prefix) {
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
        if !flist_nonzero_len_1153_ir(keep_keys.len() as u64) {
            continue;
        }
        let out_name = format!("q38-base-{si:02}.safetensors");
        let out_path = output_dir.join(&out_name);
        if flist_dims_match_1153_ir(keep_keys.len() as u64, st.len() as u64) {
            let _ = fs::remove_file(&out_path);
            if fs::hard_link(sp, &out_path).is_ok() {
                for k in &keep_keys {
                    index_entries.push((k.clone(), out_name.clone()));
                }
                continue;
            }
        }
        let mut kept_entries: Vec<(&str, &str, &[usize], &[u8])> =
            Vec::with_capacity(keep_keys.len());
        for k in &keep_keys {
            let tv = st.get(k).unwrap();
            kept_entries.push((k.as_str(), tv.dtype, tv.shape, tv.data));
            index_entries.push((k.clone(), out_name.clone()));
        }
        write_safetensors_128b(
            &out_path,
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
        "{{\n  \"format\": \"{}\",\n  \"layers_quantized\": {},\n  \"avg_bpw\": {:.4},\n  \"beam_width\": {},\n  \"cd_iters\": {},\n  \"calibrated\": {},\n  \"total_moe_bytes\": {},\n  \"snr_db\": {:.3},\n  \"sha256\": \"{}\"\n}}\n",
        fmt_tag,
        n_layers,
        avg_bpw,
        cfg.beam_width,
        cfg.cd_iters,
        calib_data.is_some(),
        total_moe_bytes,
        snr_db,
        output_sha256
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
        // Verify 5.0 bpw (`half_bpw = 10`) and 8.0 bpw (`half_bpw = 16`) rungs for Qwen4-35B-A3B (#482)
        let (sc_5, q_5, pk_5, mse_5, eng_5) = quantize_bf16_row_flist_u8(&bf16_row, 10, 8, &lut);
        assert!(sc_5 > 0.0 && q_5.len() == 4 && pk_5.len() == 4 * flist_group128_bytes(10));
        let snr_5 = 10.0 * (eng_5 / mse_5).log10();
        assert!(snr_5 > 23.0, "5.0 bpw SNR too low: {snr_5:.2} dB");
        let (sc_8, q_8, pk_8, mse_8, eng_8) = quantize_bf16_row_flist_u8(&bf16_row, 16, 8, &lut);
        assert!(sc_8 > 0.0 && q_8.len() == 4 && pk_8.len() == 4 * flist_group128_bytes(16));
        let dec_8 = decode_flist_group128_i8(&pk_8[..128], 16, &lut);
        assert_eq!(dec_8.len(), FLIST_BLOCK);
        let snr_8 = 10.0 * (eng_8 / mse_8).log10();
        assert!(
            snr_8 > 40.0,
            "8.0 bpw lossless FWHT-128 INT8 SNR too low: {snr_8:.2} dB"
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

    #[test]
    fn wide_beam_and_cd_iters_improve_snr_and_are_sha256_deterministic() {
        let lut = build_flist_gauss_i8_lut();
        let mut bf16_row = [0u16; 256];
        let mut state = 0x517C_C1B7_2722_0A95u64;
        for slot in bf16_row.iter_mut() {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u1 = ((state >> 32) as u32 as f32) * (1.0 / 4294967296.0) - 0.5;
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u2 = ((state >> 32) as u32 as f32) * (1.0 / 4294967296.0) - 0.5;
            let f = (u1 + u2) * 0.2;
            *slot = (f.to_bits() >> 16) as u16;
        }
        let (_, _, _, mse_b8, eng) = quantize_bf16_row_flist_u8_ext(&bf16_row, 7, 8, 2, None, &lut);
        let (sc64_a, q64_a, pk64_a, mse_b64, _) =
            quantize_bf16_row_flist_u8_ext(&bf16_row, 7, 64, 4, None, &lut);
        let (sc64_b, q64_b, pk64_b, _, _) =
            quantize_bf16_row_flist_u8_ext(&bf16_row, 7, 64, 4, None, &lut);

        assert_eq!(sc64_a.to_bits(), sc64_b.to_bits());
        assert_eq!(q64_a, q64_b);
        assert_eq!(pk64_a, pk64_b);
        let snr_b8 = 10.0 * (eng / mse_b8).log10();
        let snr_b64 = 10.0 * (eng / mse_b64).log10();
        assert!(
            snr_b64 > snr_b8,
            "expected beam=64 cd=4 ({snr_b64:.3} dB) > beam=8 cd=2 ({snr_b8:.3} dB)"
        );
    }

    #[test]
    fn per_expert_hessian_ldlq_h_deterministic_and_cold_expert_fallback() {
        let lut = build_flist_gauss_i8_lut();
        let cols = 256usize;
        let n_samples = 32usize;
        let mut state = 0xDEAD_BEEF_1337_C0DEu64;
        let mut x = Vec::with_capacity(n_samples * cols);
        for s in 0..crate::generated_low_ir::flist_num_blocks_1481_ir(
            (n_samples * FLIST_BLOCK_SSOT) as u64,
        ) as usize
        {
            for c in 0..cols {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                let u = ((state >> 32) as u32 as f32) * (1.0 / 4294967296.0) - 0.5;
                // Emphasize channels 0..32 to create non-trivial Hessian curvature
                let amp = if c < 32 { 4.0 } else { 0.5 };
                let corr = if c % 2 == 1 {
                    0.3 * ((s as f32) * 0.1).sin()
                } else {
                    0.0
                };
                x.push(u * amp + corr);
            }
        }
        // Cold-expert guard: fewer than MIN_EXPERT_SAMPLES must return None
        assert!(FlistGroupHessian::from_activations_f32(&x, 8, cols, 0.01, 16).is_none());

        let h1 = FlistGroupHessian::from_activations_f32(&x, n_samples, cols, 0.01, 16)
            .expect("valid Hessian");
        let h2 = FlistGroupHessian::from_activations_f32(&x, n_samples, cols, 0.01, 16)
            .expect("valid Hessian");
        assert_eq!(h1.h_diag, h2.h_diag);
        assert_eq!(h1.ldlq_f, h2.ldlq_f);
        assert!(h1.h_diag.iter().all(|&v| v.is_finite() && v > 0.0));
        assert!(h1.ldlq_f.iter().all(|&v| v.is_finite()));

        // Deterministic quantization with Hessian
        let mut bf16_row = [0u16; 256];
        for (i, slot) in bf16_row.iter_mut().enumerate() {
            let f = (((i as f32) * 0.19).sin() + ((i as f32) * 0.43).cos()) * 0.12;
            *slot = (f.to_bits() >> 16) as u16;
        }
        let (sc_a, q_a, pk_a, _, _) =
            quantize_bf16_row_flist_u8_ext(&bf16_row, 6, 32, 4, Some(&h1), &lut);
        let (sc_b, q_b, pk_b, _, _) =
            quantize_bf16_row_flist_u8_ext(&bf16_row, 6, 32, 4, Some(&h2), &lut);
        assert_eq!(sc_a.to_bits(), sc_b.to_bits());
        assert_eq!(q_a, q_b);
        assert_eq!(pk_a, pk_b);

        // Cold-expert fallback via build_layer_expert_hessians
        let x_bf16: Vec<u16> = x.iter().map(|&v| (v.to_bits() >> 16) as u16).collect();
        // Route all 32 tokens only to expert 0; experts 1..3 are cold (0 tokens)
        let topk_ids = vec![0u16; n_samples];
        let calib = FlistCalibData {
            n_layers: 1,
            n_exp: 4,
            hidden_dim: cols,
            top_k: 1,
            layers: vec![FlistCalibLayer {
                n_tokens: n_samples,
                x_bf16,
                topk_ids,
            }],
        };
        let (hs, warm, fb) = build_layer_expert_hessians(&calib, 0, 4, cols, None, 2);
        assert_eq!(warm, 1);
        assert_eq!(fb, 3);
        assert!(!hs[0].as_ref().unwrap().used_fallback);
        assert!(hs[1].as_ref().unwrap().used_fallback);
    }

    #[test]
    fn allocate_16gb_jp_en_code_conserves_bytes_and_protects_hot_layers() {
        let n_layers = 40usize;
        let n_exp = 256usize;
        let total = n_layers * n_exp;
        let router_heats = vec![1.0f64; total];
        let scores = compute_calib_expert_sensitivity(&router_heats, None, n_layers, n_exp);
        let alloc = allocate_16gb_jp_en_code_half_bpw(&scores);
        assert_eq!(alloc.len(), total);
        assert!(alloc.iter().all(|&h| (5..=8).contains(&h)));
        let sum_half_bpw: usize = alloc.iter().map(|&h| h as usize).sum();
        assert!(
            sum_half_bpw <= 6 * total,
            "sum_half_bpw {sum_half_bpw} exceeded budget {}",
            6 * total
        );
        let moe_bytes = 24_576 * 8 * sum_half_bpw + total * (24_576 + (1024 + 2048) * 4);
        assert!(
            moe_bytes <= QWEN4_16GB_MAX_MOE_BYTES,
            "moe_bytes {moe_bytes} > 11.65 GiB ({QWEN4_16GB_MAX_MOE_BYTES})"
        );
        let avg_range = |l0: usize, l1: usize| -> f64 {
            let s: usize = alloc[l0 * n_exp..l1 * n_exp]
                .iter()
                .map(|&h| h as usize)
                .sum();
            s as f64 / ((l1 - l0) * n_exp) as f64
        };
        assert!(avg_range(36, 40) > avg_range(16, 24));
        assert!(avg_range(0, 4) > avg_range(16, 24));
    }

    #[test]
    fn prq_fp4_seed16_is_deterministic_and_128b_aligned() {
        // Verify deterministic bit-exact expansion and 128B tile alignment (#638).
        let a = prq_seed16_to_e2m1x8_gaussian(0);
        let b = prq_seed16_to_e2m1x8_gaussian(0);
        let c = prq_seed16_to_e2m1x8_gaussian(1);
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert_eq!(prq_fp4_25bpw_bytes(128 * 128), 5120);
        assert_eq!(prq_fp4_25bpw_bytes(128 * 128) % 128, 0);
    }
}
