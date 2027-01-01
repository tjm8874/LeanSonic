//! FITQ 2.0 Format Specification (`CC BY 4.0`), CPU Exact Reference Decoder,
//! Block-128 `A8` Ties-to-Even Quantizer, and Streaming Sharded `safetensors` Reader.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use crate::json::{parse_json, JsonVal};

/// Lean theorem: `fitq2_code_words_even_vec4_1738`
pub const FITQ2_TILE_DIM: usize = 16;
/// Lean theorem: `fitq2_code_words_even_vec4_1738`
pub const FITQ2_TILE_VALS: usize = 256;
/// Lean theorem: `fitq2_code_words_even_vec4_1738`
pub const FITQ2_A8_BLOCK_SIZE: usize = 128;
/// Lean theorem: `fitq2_code_words_even_vec4_1738`
pub const FITQ2_ALIGN_BYTES: usize = 256;
/// Lean theorem: `fitq2_code_words_even_vec4_1738`
pub const FITQ2_SHARD_ALIGN_BYTES: usize = 16_384;

pub const FITQ2_K0: [u32; 4] = [0xA4B0_A0D3, 0x56A3_8BFB, 0x67BC_822D, 0xED74_4423];
pub const FITQ2_K1: [u32; 4] = [0xCA26_0199, 0xE0A3_BAE7, 0x3054_1CA5, 0x6764_AA37];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Fitq2CodeFamily {
    Q2 = 1,
    Q3 = 2,
    Q4 = 3,
    U4V8 = 16,
    V16Tern = 17,
    V16Lin = 19,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fitq2Code {
    pub id: u8,
    pub name: &'static str,
    pub rate_bpw_x4: u8,
    pub family: Fitq2CodeFamily,
    pub v: usize,
    pub l_bits: usize,
    pub ks_c: usize,
    pub f_bits: usize,
    pub sc: u32,
    pub delta: u32,
    pub w_words: usize,
    pub q_max: u8,
    pub centre: f32,
    pub default_unit_bits: u32,
}

impl Fitq2Code {
    /// True when `q_max > 127` (`fq5`, `fq5p5`, `fq6`), requiring `q ^ 0x80` signed-`i8` bias.
    #[inline]
    pub const fn needs_xor80_i8(self) -> bool {
        self.q_max > 127
    }

    /// `(W_c, W_f)` word counts for a ring of `n_steps` steps.
    #[inline]
    pub const fn ring_word_counts(self, n_steps: usize) -> (usize, usize) {
        let wc = (n_steps * self.ks_c).div_ceil(32);
        let wf = match self.f_bits {
            0 => 0,
            1 => n_steps.div_ceil(8),
            2 => n_steps / 4,
            3 => (3 * n_steps).div_ceil(8),
            4 => n_steps / 2,
            _ => 0,
        };
        (wc, wf)
    }
}

pub const FITQ2_CODES: [Fitq2Code; 15] = [
    Fitq2Code {
        id: 0,
        name: "fq0p5",
        rate_bpw_x4: 2,
        family: Fitq2CodeFamily::V16Lin,
        v: 16,
        l_bits: 32,
        ks_c: 8,
        f_bits: 0,
        sc: 1,
        delta: 0,
        w_words: 4,
        q_max: 3,
        centre: 1.5,
        default_unit_bits: 0x3F40_BFF2,
    },
    Fitq2Code {
        id: 1,
        name: "fq0p75",
        rate_bpw_x4: 3,
        family: Fitq2CodeFamily::V16Tern,
        v: 16,
        l_bits: 32,
        ks_c: 12,
        f_bits: 0,
        sc: 1,
        delta: 0,
        w_words: 6,
        q_max: 2,
        centre: 1.0,
        default_unit_bits: 0x3FA4_3882,
    },
    Fitq2Code {
        id: 2,
        name: "fq1",
        rate_bpw_x4: 4,
        family: Fitq2CodeFamily::U4V8,
        v: 8,
        l_bits: 32,
        ks_c: 8,
        f_bits: 0,
        sc: 1,
        delta: 0,
        w_words: 8,
        q_max: 15,
        centre: 7.5,
        default_unit_bits: 0x3E56_958A,
    },
    Fitq2Code {
        id: 3,
        name: "fq1p25",
        rate_bpw_x4: 5,
        family: Fitq2CodeFamily::Q2,
        v: 8,
        l_bits: 32,
        ks_c: 10,
        f_bits: 0,
        sc: 1,
        delta: 0,
        w_words: 10,
        q_max: 30,
        centre: 15.0,
        default_unit_bits: 0x3E18_AD25,
    },
    Fitq2Code {
        id: 4,
        name: "fq1p5",
        rate_bpw_x4: 6,
        family: Fitq2CodeFamily::Q2,
        v: 8,
        l_bits: 32,
        ks_c: 12,
        f_bits: 0,
        sc: 1,
        delta: 0,
        w_words: 12,
        q_max: 30,
        centre: 15.0,
        default_unit_bits: 0x3E19_EED5,
    },
    Fitq2Code {
        id: 5,
        name: "fq1p75",
        rate_bpw_x4: 7,
        family: Fitq2CodeFamily::Q2,
        v: 4,
        l_bits: 32,
        ks_c: 7,
        f_bits: 0,
        sc: 1,
        delta: 0,
        w_words: 14,
        q_max: 30,
        centre: 15.0,
        default_unit_bits: 0x3E24_ED9B,
    },
    Fitq2Code {
        id: 6,
        name: "fq2",
        rate_bpw_x4: 8,
        family: Fitq2CodeFamily::Q3,
        v: 4,
        l_bits: 32,
        ks_c: 8,
        f_bits: 0,
        sc: 1,
        delta: 0,
        w_words: 16,
        q_max: 45,
        centre: 22.5,
        default_unit_bits: 0x3E00_4030,
    },
    Fitq2Code {
        id: 7,
        name: "fq2p5",
        rate_bpw_x4: 10,
        family: Fitq2CodeFamily::Q3,
        v: 4,
        l_bits: 32,
        ks_c: 10,
        f_bits: 0,
        sc: 1,
        delta: 0,
        w_words: 20,
        q_max: 45,
        centre: 22.5,
        default_unit_bits: 0x3E05_617A,
    },
    Fitq2Code {
        id: 8,
        name: "fq3",
        rate_bpw_x4: 12,
        family: Fitq2CodeFamily::Q2,
        v: 4,
        l_bits: 32,
        ks_c: 8,
        f_bits: 1,
        sc: 1,
        delta: 8,
        w_words: 24,
        q_max: 38,
        centre: 19.0,
        default_unit_bits: 0x3E18_A01C,
    },
    Fitq2Code {
        id: 9,
        name: "fq3p5",
        rate_bpw_x4: 14,
        family: Fitq2CodeFamily::Q2,
        v: 4,
        l_bits: 24,
        ks_c: 6,
        f_bits: 2,
        sc: 1,
        delta: 4,
        w_words: 28,
        q_max: 42,
        centre: 21.0,
        default_unit_bits: 0x3E14_F4B8,
    },
    Fitq2Code {
        id: 10,
        name: "fq4",
        rate_bpw_x4: 16,
        family: Fitq2CodeFamily::Q3,
        v: 4,
        l_bits: 32,
        ks_c: 8,
        f_bits: 2,
        sc: 1,
        delta: 4,
        w_words: 32,
        q_max: 57,
        centre: 28.5,
        default_unit_bits: 0x3DF6_2ACF,
    },
    Fitq2Code {
        id: 11,
        name: "fq4p5",
        rate_bpw_x4: 18,
        family: Fitq2CodeFamily::Q3,
        v: 4,
        l_bits: 32,
        ks_c: 10,
        f_bits: 2,
        sc: 1,
        delta: 4,
        w_words: 36,
        q_max: 57,
        centre: 28.5,
        default_unit_bits: 0x3DFC_E181,
    },
    Fitq2Code {
        id: 12,
        name: "fq5",
        rate_bpw_x4: 20,
        family: Fitq2CodeFamily::Q3,
        v: 4,
        l_bits: 32,
        ks_c: 8,
        f_bits: 3,
        sc: 4,
        delta: 7,
        w_words: 40,
        q_max: 229,
        centre: 114.5,
        default_unit_bits: 0x3D07_3D59,
    },
    Fitq2Code {
        id: 13,
        name: "fq5p5",
        rate_bpw_x4: 22,
        family: Fitq2CodeFamily::Q3,
        v: 4,
        l_bits: 24,
        ks_c: 6,
        f_bits: 4,
        sc: 3,
        delta: 4,
        w_words: 44,
        q_max: 195,
        centre: 97.5,
        default_unit_bits: 0x3D1D_DC2B,
    },
    Fitq2Code {
        id: 14,
        name: "fq6",
        rate_bpw_x4: 24,
        family: Fitq2CodeFamily::Q4,
        v: 4,
        l_bits: 32,
        ks_c: 8,
        f_bits: 4,
        sc: 3,
        delta: 4,
        w_words: 48,
        q_max: 240,
        centre: 120.0,
        default_unit_bits: 0x3D11_6618,
    },
];

pub fn fitq2_code_by_name(name: &str) -> Option<Fitq2Code> {
    FITQ2_CODES.iter().copied().find(|c| c.name == name)
}

pub fn fitq2_code_by_id(id: u8) -> Option<Fitq2Code> {
    FITQ2_CODES.get(id as usize).copied()
}

#[inline]
fn get_bit_msb(words: &[u32], bit_pos: usize) -> u32 {
    let w = words[bit_pos >> 5];
    let shift = 31 - (bit_pos & 31);
    (w >> shift) & 1
}

/// Normative pad-bit & ring geometry validator (`FORMAT.md` §3 / `reader2/fitq_codec.py`).
pub fn check_ring_pad_bits(words: &[u32], n_vals: usize, code: Fitq2Code) -> bool {
    if n_vals == 0 || n_vals > FITQ2_TILE_VALS || (n_vals & 31) != 0 {
        return false;
    }
    if code.v == 16 && (n_vals & 63) != 0 {
        return false;
    }
    let ns = n_vals / code.v;
    if ns * code.ks_c < code.l_bits || (ns & 3) != 0 {
        return false;
    }
    let (wc, wf) = code.ring_word_counts(ns);
    if words.len() != wc + wf {
        return false;
    }
    let cpad = 32 * wc - ns * code.ks_c;
    if cpad > 0 && (words[wc - 1] & ((1u32 << cpad) - 1)) != 0 {
        return false;
    }
    if code.f_bits == 1 && (ns % 8) == 4 {
        if (words[wc + wf - 1] & 0xF0F0_F0F0) != 0 {
            return false;
        }
    } else if code.f_bits == 3
        && (ns % 8) == 4
        && ((words[wc + wf - 2] | words[wc + wf - 1]) & 0xC0C0_C0C0) != 0
    {
        return false;
    }
    true
}

/// Decodes one FITQ 2.0 circular / split-trellis ring of `n_vals` (`<= 256`) into `out_q[..n_vals]`.
pub fn decode_ring_q(
    words: &[u32],
    n_vals: usize,
    code: Fitq2Code,
    out_q: &mut [u8],
) -> Result<(), String> {
    if !check_ring_pad_bits(words, n_vals, code) {
        return Err(format!(
            "invalid FITQ 2.0 ring or non-zero pad bits (code={}, n_vals={}, words={})",
            code.name,
            n_vals,
            words.len()
        ));
    }
    if out_q.len() < n_vals {
        return Err("out_q buffer too small".into());
    }
    let ns = n_vals / code.v;
    let (wc, _) = code.ring_word_counts(ns);
    let b_bits = ns * code.ks_c;

    let mut fw = [0u32; 64];
    if code.f_bits > 0 {
        let pw = &words[wc..];
        match code.f_bits {
            1 => {
                for (t, slot) in fw.iter_mut().enumerate().take(ns) {
                    *slot = (pw[t >> 3] >> (t & 7)) & 0x0101_0101;
                }
            }
            2 => {
                for (t, slot) in fw.iter_mut().enumerate().take(ns) {
                    *slot = (pw[t >> 2] >> (2 * (t & 3))) & 0x0303_0303;
                }
            }
            3 => {
                for (t, slot) in fw.iter_mut().enumerate().take(ns) {
                    let g = t >> 3;
                    let s = t & 7;
                    let u0 = pw[3 * g];
                    let u1 = pw[3 * g + 1];
                    *slot = match s {
                        0 => u0 & 0x0707_0707,
                        1 => (u0 >> 3) & 0x0707_0707,
                        2 => u1 & 0x0707_0707,
                        3 => (u1 >> 3) & 0x0707_0707,
                        4 => pw[3 * g + 2] & 0x0707_0707,
                        5 => (pw[3 * g + 2] >> 3) & 0x0707_0707,
                        6 => ((u0 >> 6) & 0x0303_0303) | ((u1 >> 4) & 0x0404_0404),
                        _ => ((u1 >> 7) & 0x0101_0101) | ((pw[3 * g + 2] >> 5) & 0x0606_0606),
                    };
                }
            }
            4 => {
                for (t, slot) in fw.iter_mut().enumerate().take(ns) {
                    *slot = (pw[t >> 1] >> (4 * (t & 1))) & 0x0F0F_0F0F;
                }
            }
            _ => unreachable!(),
        }
    }

    for (t, &fw_t) in fw.iter().enumerate().take(ns) {
        let end_bit = ((t + 1) * code.ks_c) as isize;
        let mut st = 0u32;
        for i in 0..code.l_bits {
            let mut pos = (end_bit - (code.l_bits as isize) + (i as isize)) % (b_bits as isize);
            if pos < 0 {
                pos += b_bits as isize;
            }
            st = (st << 1) | get_bit_msb(words, pos as usize);
        }
        let ph = t & 3;
        let a = st.wrapping_mul(FITQ2_K0[ph]);
        let b = st.wrapping_mul(FITQ2_K1[ph]);
        let nq = code.v / 4;
        for q in 0..nq {
            let cw = match code.family {
                Fitq2CodeFamily::Q2 => {
                    let x = if q == 0 { a } else { b };
                    x.wrapping_sub(15u32.wrapping_mul((x >> 4) & 0x0F0F_0F0F))
                }
                Fitq2CodeFamily::Q3 => a
                    .wrapping_sub(15u32.wrapping_mul((a >> 4) & 0x0F0F_0F0F))
                    .wrapping_add(b & 0x0F0F_0F0F),
                Fitq2CodeFamily::Q4 => a
                    .wrapping_sub(15u32.wrapping_mul((a >> 4) & 0x0F0F_0F0F))
                    .wrapping_add(b.wrapping_sub(15u32.wrapping_mul((b >> 4) & 0x0F0F_0F0F))),
                Fitq2CodeFamily::U4V8 => {
                    if q == 0 {
                        a & 0x0F0F_0F0F
                    } else {
                        (a >> 4) & 0x0F0F_0F0F
                    }
                }
                Fitq2CodeFamily::V16Tern => {
                    let s = a.wrapping_sub((a >> 1) & 0x5555_5555);
                    (s >> (2 * q)) & 0x0303_0303
                }
                Fitq2CodeFamily::V16Lin => (a >> (2 * q)) & 0x0303_0303,
            };
            for e in 0..4 {
                let v = 4 * q + e;
                let cv = (cw >> (8 * e)) & 0xFF;
                let fv = if code.f_bits > 0 && v < 4 {
                    (fw_t >> (8 * v)) & 0xFF
                } else {
                    0
                };
                out_q[t * code.v + v] = (code.sc * cv + code.delta * fv) as u8;
            }
        }
    }
    Ok(())
}

/// Decodes a full `16 × 16` (`256`-value) tile into row-major `[16, 16]` unsigned `q` values.
pub fn decode_tile_q(
    words: &[u32],
    code: Fitq2Code,
    out_q256: &mut [u8; 256],
) -> Result<(), String> {
    decode_ring_q(words, FITQ2_TILE_VALS, code, out_q256)
}

/// Transposes canonical disk `input_major` `[K/16, N/16, W]` `u32` stream words into
/// GPU-coalesced `row_tile_major` `[N/16, K/16, W]` `u32` words (`0` bit changes inside tiles).
pub fn transpose_tiles_input_to_row_major(
    src_bytes: &[u8],
    n_rows: usize,
    k_cols: usize,
    w_words: usize,
) -> Result<Vec<u8>, String> {
    if !n_rows.is_multiple_of(16) || !k_cols.is_multiple_of(16) {
        return Err(format!("non-16-multiple matrix shape [{n_rows}, {k_cols}]"));
    }
    let nt = n_rows / 16;
    let kt = k_cols / 16;
    let tile_bytes = w_words * 4;
    let expected = nt * kt * tile_bytes;
    if src_bytes.len() != expected {
        return Err(format!(
            "stream byte length mismatch: got {}, expected {expected}",
            src_bytes.len()
        ));
    }
    let mut dst = vec![0u8; expected];
    for ki in 0..kt {
        for ni in 0..nt {
            let s_off = (ki * nt + ni) * tile_bytes;
            let d_off = (ni * kt + ki) * tile_bytes;
            dst[d_off..d_off + tile_bytes].copy_from_slice(&src_bytes[s_off..s_off + tile_bytes]);
        }
    }
    Ok(dst)
}

/// Round-to-nearest-even (`FE_TONEAREST` IEEE-754 ties-to-even) `f32 -> i32` clamped to `[-127, 127]`.
#[inline]
pub fn round_ties_to_even_i8(x: f32) -> i8 {
    let clamped = x.clamp(-127.0, 127.0);
    let floor_v = clamped.floor();
    let diff = clamped - floor_v;
    let rounded = if diff > 0.5 {
        floor_v + 1.0
    } else if diff < 0.5 {
        floor_v
    } else {
        let fl_i = floor_v as i32;
        if (fl_i & 1) == 0 {
            floor_v
        } else {
            floor_v + 1.0
        }
    };
    (rounded as i32).clamp(-127, 127) as i8
}

/// Normative Block-128 Dynamic `A8` activation quantizer (`FORMAT.md` §4).
pub fn quantize_a8_block128_ties_even(
    x_rot: &[f32],
    a_out: &mut [i8],
    scale_out: &mut [f32],
    sum_out: &mut [i32],
) -> Result<(), String> {
    if !x_rot.len().is_multiple_of(FITQ2_A8_BLOCK_SIZE) {
        return Err(format!("x_rot len {} not a multiple of 128", x_rot.len()));
    }
    let nb = x_rot.len() / FITQ2_A8_BLOCK_SIZE;
    if a_out.len() < x_rot.len() || scale_out.len() < nb || sum_out.len() < nb {
        return Err("A8 output slice too small".into());
    }
    for b in 0..nb {
        let base = b * FITQ2_A8_BLOCK_SIZE;
        let mut amax = 0.0f32;
        for &v in &x_rot[base..base + FITQ2_A8_BLOCK_SIZE] {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        if amax < 1e-8f32 {
            amax = 1e-8f32;
        }
        let s_inv = 127.0f32 / amax;
        scale_out[b] = amax / 127.0f32;
        let mut s_i32 = 0i32;
        for i in 0..FITQ2_A8_BLOCK_SIZE {
            let q = round_ties_to_even_i8(x_rot[base + i] * s_inv);
            a_out[base + i] = q;
            s_i32 += q as i32;
        }
        sum_out[b] = s_i32;
    }
    Ok(())
}

/// Normalized Sylvester Fast Walsh-Hadamard Transform (`H_b / sqrt(b)`) in `f64` over blocks of `b`.
pub fn fwht_inplace_f64(x: &mut [f64], b: usize) -> Result<(), String> {
    if b == 0 || !b.is_power_of_two() || !x.len().is_multiple_of(b) {
        return Err(format!("invalid FWHT block size {b} for len {}", x.len()));
    }
    if b == 1 {
        return Ok(());
    }
    let inv_sqrt = 1.0 / (b as f64).sqrt();
    for chunk in x.chunks_exact_mut(b) {
        let mut h = 1usize;
        while h < b {
            for base in (0..b).step_by(2 * h) {
                for j in 0..h {
                    let u = chunk[base + j];
                    let v = chunk[base + h + j];
                    chunk[base + j] = u + v;
                    chunk[base + h + j] = u - v;
                }
            }
            h <<= 1;
        }
        for val in chunk.iter_mut() {
            *val *= inv_sqrt;
        }
    }
    Ok(())
}

#[inline]
pub fn sign_bit_neg(sign_words: &[u32], idx: usize) -> bool {
    ((sign_words[idx >> 5] >> (idx & 31)) & 1) != 0
}

/// Applies FITQ 2.0 input rotation `x_rot = blockdiag(H_{rot_in} / sqrt(rot_in)) diag(s_in) x` in FP32
/// (matching the GPU `fitq2_rht_quant_a8_block128` butterfly tree bit-for-bit!).
pub fn rotate_input_f32(
    x: &[f32],
    sign_in_words: &[u32],
    rot_in: usize,
) -> Result<Vec<f32>, String> {
    if rot_in <= 1 {
        return Ok(x.to_vec());
    }
    if !rot_in.is_power_of_two() || !x.len().is_multiple_of(rot_in) {
        return Err(format!("invalid rot_in={rot_in} for len={}", x.len()));
    }
    let mut y: Vec<f32> = x
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            if sign_bit_neg(sign_in_words, i) {
                -v
            } else {
                v
            }
        })
        .collect();
    let inv_sqrt = 1.0f32 / (rot_in as f32).sqrt();
    for blk in y.chunks_exact_mut(rot_in) {
        let mut h = 1usize;
        while h < rot_in {
            for base in (0..rot_in).step_by(2 * h) {
                for j in 0..h {
                    let u = blk[base + j];
                    let v = blk[base + h + j];
                    blk[base + j] = u + v;
                    blk[base + h + j] = u - v;
                }
            }
            h <<= 1;
        }
        for val in blk.iter_mut() {
            *val *= inv_sqrt;
        }
    }
    Ok(y)
}

/// Applies FITQ 2.0 output unrotation `y = diag(s_out) blockdiag(H_{rot_out} / sqrt(rot_out)) y_tilde` in FP32.
pub fn unrotate_output_f32(
    y_tilde: &mut [f32],
    out_sign_words: &[u32],
    rot_out: usize,
) -> Result<(), String> {
    if rot_out <= 1 {
        return Ok(());
    }
    if !rot_out.is_power_of_two() || !y_tilde.len().is_multiple_of(rot_out) {
        return Err(format!(
            "invalid rot_out={rot_out} for len={}",
            y_tilde.len()
        ));
    }
    let inv_sqrt = 1.0f32 / (rot_out as f32).sqrt();
    for (bi, blk) in y_tilde.chunks_exact_mut(rot_out).enumerate() {
        let mut h = 1usize;
        while h < rot_out {
            for base in (0..rot_out).step_by(2 * h) {
                for j in 0..h {
                    let u = blk[base + j];
                    let v = blk[base + h + j];
                    blk[base + j] = u + v;
                    blk[base + h + j] = u - v;
                }
            }
            h <<= 1;
        }
        let row0 = bi * rot_out;
        for (j, val) in blk.iter_mut().enumerate() {
            let scaled = *val * inv_sqrt;
            *val = if sign_bit_neg(out_sign_words, row0 + j) {
                -scaled
            } else {
                scaled
            };
        }
    }
    Ok(())
}

/// Normative FP64 weight-matrix unrotation (`FORMAT.md` §1.3: `W = diag(s_out) H_out W~ H_in diag(s_in)`).
pub fn unrotate_matrix_f32(
    w_tilde: &[f32],
    rows: usize,
    cols: usize,
    sign_in: Option<&[u32]>,
    rot_in: usize,
    sign_out: Option<&[u32]>,
    rot_out: usize,
) -> Result<Vec<f32>, String> {
    if w_tilde.len() != rows * cols {
        return Err("w_tilde size mismatch".into());
    }
    let mut x: Vec<f64> = w_tilde.iter().map(|&v| v as f64).collect();
    if rot_in > 1 {
        let si = sign_in.ok_or("missing sign_in for rot_in > 1")?;
        for r in 0..rows {
            fwht_inplace_f64(&mut x[r * cols..(r + 1) * cols], rot_in)?;
            for c in 0..cols {
                if sign_bit_neg(si, c) {
                    x[r * cols + c] = -x[r * cols + c];
                }
            }
        }
    }
    if rot_out > 1 {
        let so = sign_out.ok_or("missing sign_out for rot_out > 1")?;
        let mut col_buf = vec![0.0f64; rows];
        for c in 0..cols {
            for (r, slot) in col_buf.iter_mut().enumerate().take(rows) {
                *slot = x[r * cols + c];
            }
            fwht_inplace_f64(&mut col_buf, rot_out)?;
            for (r, &cb) in col_buf.iter().enumerate().take(rows) {
                let v = if sign_bit_neg(so, r) { -cb } else { cb };
                x[r * cols + c] = v;
            }
        }
    }
    Ok(x.into_iter().map(|v| v as f32).collect())
}

// -----------------------------------------------------------------------------
// FITQ 2.0 Manifest & Streaming Sharded `safetensors` Reader (`< 2.2 GiB` Host RAM)
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub enum Fitq2TensorKind {
    Packed {
        code: Fitq2Code,
        unit: f32,
        rot_in: usize,
        rot_out: usize,
        sign_in: Option<String>,
    },
    Plain8 {
        rot_in: usize,
        rot_out: usize,
        sign_in: Option<String>,
    },
    Int8Row,
    PackedRow {
        code: Fitq2Code,
        unit: f32,
    },
    Exact {
        dtype: String,
    },
    Signs {
        n: usize,
        block: usize,
    },
}

#[derive(Debug, Clone)]
pub struct Fitq2TensorRecord {
    pub name: String,
    pub kind: Fitq2TensorKind,
    pub layer: i32,
    pub role: String,
    pub shape: Vec<usize>,
    pub shard: usize,
    pub parts: BTreeMap<String, String>,
}

#[derive(Debug, Clone)]
pub struct Fitq2ShardEntry {
    pub path: PathBuf,
    pub bytes: u64,
    pub data_offset: u64,
    pub tensors: BTreeMap<String, (String, Vec<usize>, u64, u64)>,
}

#[derive(Debug, Clone)]
pub struct Fitq2Checkpoint {
    pub folder: PathBuf,
    pub a8_block_size: usize,
    pub shards: Vec<Fitq2ShardEntry>,
    pub records: BTreeMap<String, Fitq2TensorRecord>,
}

impl Fitq2Checkpoint {
    /// Returns true if `dir/fitq_manifest.json` exists.
    pub fn is_fitq2_dir(dir: &Path) -> bool {
        dir.join("fitq_manifest.json").is_file()
    }

    /// Parses `fitq_manifest.json` and every shard's 256-byte-aligned `safetensors` header
    /// without reading or mapping weight payloads into RAM (`< 4 MiB` peak Host RAM!).
    pub fn open(dir: &Path) -> Result<Self, String> {
        let man_path = if dir.is_file() {
            dir.to_path_buf()
        } else {
            dir.join("fitq_manifest.json")
        };
        let folder = man_path
            .parent()
            .ok_or("invalid fitq_manifest.json path")?
            .to_path_buf();
        let text = std::fs::read_to_string(&man_path)
            .map_err(|e| format!("failed to read {}: {e}", man_path.display()))?;
        let root_val = parse_json(&text)?;
        let root = root_val.as_obj().ok_or("manifest root must be object")?;

        if root.get("format").and_then(JsonVal::as_str) != Some("FITQ") {
            return Err("fitq_manifest.json: format != 'FITQ'".into());
        }
        if root.get("version").and_then(JsonVal::as_i64) != Some(2) {
            return Err("fitq_manifest.json: unsupported container version (expected 2)".into());
        }
        if root.get("tile_order").and_then(JsonVal::as_str) != Some("input_major") {
            return Err("fitq_manifest.json: tile_order != 'input_major'".into());
        }

        let meta = root
            .get("meta")
            .and_then(JsonVal::as_obj)
            .ok_or("fitq_manifest.json: missing meta object")?;
        let a8_block_size = match meta.get("a8_block_size") {
            Some(JsonVal::Int(v)) if *v >= 16 && (*v as usize).is_power_of_two() => *v as usize,
            _ => FITQ2_A8_BLOCK_SIZE,
        };

        let shards_arr = meta
            .get("shards")
            .and_then(JsonVal::as_arr)
            .ok_or("fitq_manifest.json: missing meta.shards")?;
        let mut shards = Vec::with_capacity(shards_arr.len());
        for (si, sv) in shards_arr.iter().enumerate() {
            let so = sv.as_obj().ok_or("shard entry must be object")?;
            let fname = so
                .get("file")
                .and_then(JsonVal::as_str)
                .ok_or("shard missing file")?;
            let decl_bytes = so
                .get("bytes")
                .and_then(JsonVal::as_u64)
                .ok_or("shard missing bytes")?;
            let decl_off = so
                .get("data_offset")
                .and_then(JsonVal::as_u64)
                .ok_or("shard missing data_offset")?;
            if !(decl_off as usize).is_multiple_of(FITQ2_ALIGN_BYTES) {
                return Err(format!(
                    "shard {si} ({fname}): data_offset {decl_off} not 256B-aligned"
                ));
            }
            if !(decl_bytes as usize).is_multiple_of(FITQ2_SHARD_ALIGN_BYTES) {
                return Err(format!(
                    "shard {si} ({fname}): size {decl_bytes} not 16KiB-aligned"
                ));
            }
            let spath = folder.join(fname);
            if !spath.is_file() {
                // Allow optional unreferenced shards (e.g. omitted VLM vision shard) to be absent
                // on disk; `read_part_bytes` fails closed if any requested tensor lives here.
                shards.push(Fitq2ShardEntry {
                    path: spath,
                    bytes: decl_bytes,
                    data_offset: decl_off,
                    tensors: BTreeMap::new(),
                });
                continue;
            }
            let mut f = File::open(&spath)
                .map_err(|e| format!("failed to open shard {}: {e}", spath.display()))?;
            let actual_len = f.metadata().map_err(|e| e.to_string())?.len();
            if actual_len != decl_bytes {
                return Err(format!(
                    "shard {fname}: file size {actual_len} != declared {decl_bytes}"
                ));
            }
            let mut hdr_len_b = [0u8; 8];
            f.read_exact(&mut hdr_len_b).map_err(|e| e.to_string())?;
            let hdr_len = u64::from_le_bytes(hdr_len_b);
            if 8 + hdr_len != decl_off {
                return Err(format!(
                    "shard {fname}: safetensors data_offset {} != declared {decl_off}",
                    8 + hdr_len
                ));
            }
            let mut hdr_bytes = vec![0u8; hdr_len as usize];
            f.read_exact(&mut hdr_bytes).map_err(|e| e.to_string())?;
            let hdr_str = core::str::from_utf8(&hdr_bytes).map_err(|e| e.to_string())?;
            let hdr_json = parse_json(hdr_str)?;
            let hdr_obj = hdr_json.as_obj().ok_or("safetensors header not object")?;
            let mut st_map = BTreeMap::new();
            for (tk, tv) in hdr_obj {
                if tk == "__metadata__" {
                    continue;
                }
                let to = tv.as_obj().ok_or("safetensors entry not object")?;
                let dtype = to
                    .get("dtype")
                    .and_then(JsonVal::as_str)
                    .ok_or("missing dtype")?
                    .to_string();
                let shape: Vec<usize> = to
                    .get("shape")
                    .and_then(JsonVal::as_arr)
                    .ok_or("missing shape")?
                    .iter()
                    .map(|x| {
                        x.as_u64()
                            .map(|u| u as usize)
                            .ok_or_else(|| "bad shape dim".to_string())
                    })
                    .collect::<Result<_, _>>()?;
                let offs = to
                    .get("data_offsets")
                    .and_then(JsonVal::as_arr)
                    .ok_or("missing data_offsets")?;
                if offs.len() != 2 {
                    return Err("invalid data_offsets".into());
                }
                let b0 = offs[0].as_u64().ok_or("bad offset[0]")?;
                let b1 = offs[1].as_u64().ok_or("bad offset[1]")?;
                st_map.insert(tk.clone(), (dtype, shape, decl_off + b0, b1 - b0));
            }
            shards.push(Fitq2ShardEntry {
                path: spath,
                bytes: decl_bytes,
                data_offset: decl_off,
                tensors: st_map,
            });
        }

        let tensors_obj = root
            .get("tensors")
            .and_then(JsonVal::as_obj)
            .ok_or("fitq_manifest.json: missing tensors")?;
        let mut records = BTreeMap::new();
        for (name, rv) in tensors_obj {
            let ro = rv.as_obj().ok_or("tensor record must be object")?;
            let kind_s = ro
                .get("kind")
                .and_then(JsonVal::as_str)
                .ok_or("record missing kind")?;
            let layer = ro.get("layer").and_then(JsonVal::as_i64).unwrap_or(-1) as i32;
            let role = ro
                .get("role")
                .and_then(JsonVal::as_str)
                .unwrap_or("")
                .to_string();
            let shard = ro.get("shard").and_then(JsonVal::as_u64).unwrap_or(0) as usize;
            let shape: Vec<usize> = ro
                .get("shape")
                .and_then(JsonVal::as_arr)
                .ok_or("record missing shape")?
                .iter()
                .map(|x| {
                    x.as_u64()
                        .map(|u| u as usize)
                        .ok_or_else(|| "bad shape".to_string())
                })
                .collect::<Result<_, _>>()?;
            let parts_obj = ro
                .get("parts")
                .and_then(JsonVal::as_obj)
                .ok_or("record missing parts")?;
            let mut parts = BTreeMap::new();
            for (pk, pv) in parts_obj {
                let st_name = pv.as_str().ok_or("part name not str")?.to_string();
                parts.insert(pk.clone(), st_name);
            }
            let kind = match kind_s {
                "packed" => {
                    let cname = ro
                        .get("code")
                        .and_then(JsonVal::as_str)
                        .ok_or("packed missing code")?;
                    let code = fitq2_code_by_name(cname)
                        .ok_or_else(|| format!("unknown or refused FITQ 2.0 code '{cname}'"))?;
                    let unit = ro
                        .get("unit")
                        .and_then(JsonVal::as_f64)
                        .ok_or("packed missing unit")? as f32;
                    if !unit.is_finite() || unit <= 0.0 {
                        return Err(format!("{name}: invalid unit {unit}"));
                    }
                    let rot_in = ro.get("rot_in").and_then(JsonVal::as_u64).unwrap_or(1) as usize;
                    let rot_out = ro.get("rot_out").and_then(JsonVal::as_u64).unwrap_or(1) as usize;
                    let sign_in = ro
                        .get("sign_in")
                        .and_then(JsonVal::as_str)
                        .map(str::to_string);
                    Fitq2TensorKind::Packed {
                        code,
                        unit,
                        rot_in,
                        rot_out,
                        sign_in,
                    }
                }
                "plain8" => {
                    let rot_in = ro.get("rot_in").and_then(JsonVal::as_u64).unwrap_or(1) as usize;
                    let rot_out = ro.get("rot_out").and_then(JsonVal::as_u64).unwrap_or(1) as usize;
                    let sign_in = ro
                        .get("sign_in")
                        .and_then(JsonVal::as_str)
                        .map(str::to_string);
                    Fitq2TensorKind::Plain8 {
                        rot_in,
                        rot_out,
                        sign_in,
                    }
                }
                "int8row" => Fitq2TensorKind::Int8Row,
                "packedrow" => {
                    let cname = ro
                        .get("code")
                        .and_then(JsonVal::as_str)
                        .ok_or("packedrow missing code")?;
                    let code = fitq2_code_by_name(cname)
                        .ok_or_else(|| format!("unknown FITQ 2.0 code '{cname}'"))?;
                    let unit = ro
                        .get("unit")
                        .and_then(JsonVal::as_f64)
                        .ok_or("packedrow missing unit")? as f32;
                    Fitq2TensorKind::PackedRow { code, unit }
                }
                "exact" => {
                    let dtype = ro
                        .get("dtype")
                        .and_then(JsonVal::as_str)
                        .ok_or("exact missing dtype")?
                        .to_string();
                    Fitq2TensorKind::Exact { dtype }
                }
                "signs" => {
                    let n = ro
                        .get("n")
                        .and_then(JsonVal::as_u64)
                        .ok_or("signs missing n")? as usize;
                    let block = ro
                        .get("block")
                        .and_then(JsonVal::as_u64)
                        .ok_or("signs missing block")? as usize;
                    Fitq2TensorKind::Signs { n, block }
                }
                other => return Err(format!("{name}: unsupported record kind '{other}'")),
            };
            records.insert(
                name.clone(),
                Fitq2TensorRecord {
                    name: name.clone(),
                    kind,
                    layer,
                    role,
                    shape,
                    shard,
                    parts,
                },
            );
        }

        Ok(Self {
            folder,
            a8_block_size,
            shards,
            records,
        })
    }

    /// Reads a single part tensor's exact byte slice on demand via `File::seek` (`0` persistent page-cache mmap bloat!).
    pub fn read_part_bytes(
        &self,
        record_name: &str,
        part: &str,
    ) -> Result<(String, Vec<usize>, Vec<u8>), String> {
        let rec = self
            .records
            .get(record_name)
            .ok_or_else(|| format!("missing FITQ 2.0 record '{record_name}'"))?;
        let st_name = rec
            .parts
            .get(part)
            .ok_or_else(|| format!("record '{record_name}' missing part '{part}'"))?;
        let shard = self
            .shards
            .get(rec.shard)
            .ok_or_else(|| format!("record '{record_name}' bad shard {}", rec.shard))?;
        let (dtype, shape, abs_off, byte_len) = shard.tensors.get(st_name).ok_or_else(|| {
            format!(
                "shard {} missing safetensors entry '{st_name}'",
                shard.path.display()
            )
        })?;
        if matches!(part, "streams" | "u8" | "q" | "s_row" | "scale" | "scales")
            && !(*abs_off as usize).is_multiple_of(FITQ2_ALIGN_BYTES)
        {
            return Err(format!(
                "part '{st_name}' offset {abs_off} violates 256-byte FITQ 2.0 alignment"
            ));
        }
        let mut f = File::open(&shard.path).map_err(|e| e.to_string())?;
        f.seek(SeekFrom::Start(*abs_off))
            .map_err(|e| e.to_string())?;
        let mut buf = vec![0u8; *byte_len as usize];
        f.read_exact(&mut buf).map_err(|e| e.to_string())?;
        Ok((dtype.clone(), shape.clone(), buf))
    }

    /// Reads a `signs` record (`bits` part) or `out_signs` part as little-endian `Vec<u32>`.
    pub fn read_u32_part(&self, record_name: &str, part: &str) -> Result<Vec<u32>, String> {
        let (_, _, bytes) = self.read_part_bytes(record_name, part)?;
        if !bytes.len().is_multiple_of(4) {
            return Err(format!(
                "{record_name}.{part} byte len {} not multiple of 4",
                bytes.len()
            ));
        }
        Ok(bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }
}
