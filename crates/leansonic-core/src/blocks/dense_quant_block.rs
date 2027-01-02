//! `Qwen4-35B-A3B` Layer-Selective Self-Quantization (`FP8 / Q8 / Q6 / Q4`) &
//! Hash-Verified Disk Cache (`LSQ4DQC1`, `Issue #510`).
//!
//! Compresses the `3.617 GB/tok` of uncompressed `BF16` Dense (`GDN` + `QSA`),
//! `Shared Expert`, and `Hyper-Connection` (`HC`) weights across 5 independent
//! sensitivity subgroups (`gdn_in`, `gdn_out`, `qsa`, `shared`, `hc`) while
//! preserving `Solo == MTP == DFlash2` `0-ULP` bit-exactness within every preset.

use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use crate::cuda_ffi::{CudaContextHandle, DeviceBuf};
use crate::safetensors::ShardedSafeTensors;
use crate::sha256::sha256_hex;

static CLI_DENSE_QUANT_OVERRIDE: Mutex<Option<String>> = Mutex::new(None);

/// Sets or clears a process-wide CLI `--q4-dense-quant <spec>` override (`CLI > env > default`).
pub fn set_cli_dense_quant_override(spec: Option<String>) {
    if let Ok(mut guard) = CLI_DENSE_QUANT_OVERRIDE.lock() {
        *guard = spec;
    }
}

/// Resolves the active `Q4DenseQuantProfile` (`CLI --q4-dense-quant > LEANSONIC_Q4_DENSE_QUANT > default_auto`).
pub fn resolve_dense_quant_profile(
    default_auto: Q4DenseQuantProfile,
) -> Result<Q4DenseQuantProfile, String> {
    let raw_opt = CLI_DENSE_QUANT_OVERRIDE
        .lock()
        .ok()
        .and_then(|g| g.clone())
        .or_else(|| std::env::var("LEANSONIC_Q4_DENSE_QUANT").ok());
    match raw_opt {
        None => Ok(default_auto),
        Some(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
                Ok(default_auto)
            } else {
                Q4DenseQuantProfile::parse_spec(trimmed)
            }
        }
    }
}

/// Planar Block-128 quantization format (`fmt` matches `q4_bq::kFmt*` in `06_dense_hc_quant.cuh`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Q4DenseFmt {
    Bf16,
    Q8,
    Q6,
    Q4,
    Fp8,
}

impl Q4DenseFmt {
    #[inline]
    pub const fn to_ssot_id(self) -> u64 {
        match self {
            Self::Bf16 => crate::generated_spec::Q4_DENSE_FMT_BF16_ID_1336_SSOT,
            Self::Q8 => crate::generated_spec::Q4_DENSE_FMT_Q8_ID_1336_SSOT,
            Self::Q6 => crate::generated_spec::Q4_DENSE_FMT_Q6_ID_1336_SSOT,
            Self::Q4 => crate::generated_spec::Q4_DENSE_FMT_Q4_ID_1336_SSOT,
            Self::Fp8 => crate::generated_spec::Q4_DENSE_FMT_FP8_ID_1336_SSOT,
        }
    }

    pub fn as_kernel_fmt(self) -> Option<i32> {
        let kid = crate::generated_low_ir::q4_dense_kernel_fmt_by_id_1336_ir(self.to_ssot_id());
        if kid == crate::generated_spec::Q4_DENSE_KERNEL_FMT_NONE_1336_SSOT {
            None
        } else {
            Some(kid as i32)
        }
    }

    pub fn tag(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Q8 => "q8",
            Self::Q6 => "q6",
            Self::Q4 => "q4",
            Self::Fp8 => "fp8",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "bf16" | "f16" | "none" | "off" => Ok(Self::Bf16),
            "q8" | "q8_0" | "q8_128" | "int8" => Ok(Self::Q8),
            "q6" | "q6_k" | "q6_128" | "int6" => Ok(Self::Q6),
            "q4" | "q4_0" | "q4_128" | "int4" => Ok(Self::Q4),
            "fp8" | "e4m3" | "fp8_e4m3" | "mxfp8" => Ok(Self::Fp8),
            other => Err(format!(
                "unknown Qwen4 dense quant format `{other}` (expected bf16|fp8|q8|q6|q4)"
            )),
        }
    }
}

/// Layer-selective quantization profile across Qwen4's 5 non-MoE subgroups (`#510`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q4DenseQuantProfile {
    pub gdn_in: Q4DenseFmt,
    pub gdn_out: Q4DenseFmt,
    pub qsa: Q4DenseFmt,
    pub shared: Q4DenseFmt,
    pub hc: Q4DenseFmt,
}

impl Q4DenseQuantProfile {
    pub const fn bf16() -> Self {
        Self {
            gdn_in: Q4DenseFmt::Bf16,
            gdn_out: Q4DenseFmt::Bf16,
            qsa: Q4DenseFmt::Bf16,
            shared: Q4DenseFmt::Bf16,
            hc: Q4DenseFmt::Bf16,
        }
    }

    /// Preset A (`Q8_128` Dense + Shared, `FP8_128` HC: `3.62 -> 1.84 GB/tok`, `-49.2%`, `Mean KLD < BF16`!).
    pub const fn preset_a_q8() -> Self {
        Self {
            gdn_in: Q4DenseFmt::Q8,
            gdn_out: Q4DenseFmt::Q8,
            qsa: Q4DenseFmt::Q8,
            shared: Q4DenseFmt::Q8,
            hc: Q4DenseFmt::Fp8,
        }
    }

    /// Preset A-FP8 (`FP8_128` Dense + Shared + HC: `3.62 -> 1.84 GB/tok`, `mxf8f6f4` TC Prefill).
    pub const fn preset_a_fp8() -> Self {
        Self {
            gdn_in: Q4DenseFmt::Fp8,
            gdn_out: Q4DenseFmt::Fp8,
            qsa: Q4DenseFmt::Fp8,
            shared: Q4DenseFmt::Fp8,
            hc: Q4DenseFmt::Fp8,
        }
    }

    /// Preset B (`Q6` GDN + QSA, `Q8` Shared, `FP8` HC: `3.62 -> 1.51 GB/tok`, `-58.1%`, identical `83.07%` Top-1 to BF16!).
    pub const fn preset_b() -> Self {
        Self {
            gdn_in: Q4DenseFmt::Q6,
            gdn_out: Q4DenseFmt::Q6,
            qsa: Q4DenseFmt::Q6,
            shared: Q4DenseFmt::Q8,
            hc: Q4DenseFmt::Fp8,
        }
    }

    /// Preset B-Q8 (`Q6` GDN + QSA, `Q8` Shared + `Q8` HC: identical `1.563 GB/tok` to Preset B, 7-bit mantissa HC + INT8 Tensor Core Verify/Prefill!).
    pub const fn preset_b_q8() -> Self {
        Self {
            gdn_in: Q4DenseFmt::Q6,
            gdn_out: Q4DenseFmt::Q6,
            qsa: Q4DenseFmt::Q6,
            shared: Q4DenseFmt::Q8,
            hc: Q4DenseFmt::Q8,
        }
    }

    /// Preset C (`Q6` GDN, `Q4` QSA + Shared, `FP8` HC: `3.62 -> 1.38 GB/tok`, `-61.9%`, aggressive bandwidth Pareto).
    pub const fn preset_c() -> Self {
        Self {
            gdn_in: Q4DenseFmt::Q6,
            gdn_out: Q4DenseFmt::Q6,
            qsa: Q4DenseFmt::Q4,
            shared: Q4DenseFmt::Q4,
            hc: Q4DenseFmt::Fp8,
        }
    }

    /// Preset C-Max (`Q4` GDN-in + QSA + Shared, `Q6` GDN-out, `FP8` HC: `3.62 -> 1.19 GB/tok`, `-67.1%`).
    pub const fn preset_c_max() -> Self {
        Self {
            gdn_in: Q4DenseFmt::Q4,
            gdn_out: Q4DenseFmt::Q6,
            qsa: Q4DenseFmt::Q4,
            shared: Q4DenseFmt::Q4,
            hc: Q4DenseFmt::Fp8,
        }
    }

    pub fn is_all_bf16(self) -> bool {
        self == Self::bf16()
    }

    pub fn canonical_key(self) -> String {
        format!(
            "gdn_in={},gdn_out={},qsa={},shared={},hc={}",
            self.gdn_in.tag(),
            self.gdn_out.tag(),
            self.qsa.tag(),
            self.shared.tag(),
            self.hc.tag()
        )
    }

    pub fn short_name(self) -> String {
        if self == Self::bf16() {
            "BF16".to_string()
        } else if self == Self::preset_a_q8() {
            "PresetA-Q8FP8".to_string()
        } else if self == Self::preset_a_fp8() {
            "PresetA-FP8".to_string()
        } else if self == Self::preset_b() {
            "PresetB-Q6Q8FP8".to_string()
        } else if self == Self::preset_b_q8() {
            "PresetB-Q6Q8".to_string()
        } else if self == Self::preset_c() {
            "PresetC-Q6Q4FP8".to_string()
        } else if self == Self::preset_c_max() {
            "PresetCMax-Q4Q6FP8".to_string()
        } else {
            format!("Custom({})", self.canonical_key())
        }
    }

    /// Exact theoretical per-token weight footprint (`GB/tok`, decimal `10^9 B`) of the
    /// `3.617 GB` (`3,616,964,608 B`) Dense + Shared Expert + HC parameter groups under `self`.
    pub fn dense_shared_hc_gb_per_tok(self) -> f64 {
        fn mat_bytes(rows: usize, cols: usize, fmt: Q4DenseFmt) -> usize {
            crate::generated_low_ir::q4_dense_mat_bytes_1336_ir(
                rows as u64,
                cols as u64,
                fmt.to_ssot_id(),
            ) as usize
        }
        let gdn_in_b =
            30 * (mat_bytes(8192, 2048, self.gdn_in) + mat_bytes(4096, 2048, self.gdn_in));
        let gdn_out_b = 30 * mat_bytes(2048, 4096, self.gdn_out);
        let gdn_tiny_bf16 = 30 * (2 * 32 * 2048 * 2 + 8192 * 4 * 2);
        let qsa_b = 10
            * (mat_bytes(8192, 2048, self.qsa)
                + 2 * mat_bytes(512, 2048, self.qsa)
                + mat_bytes(2048, 4096, self.qsa)
                + mat_bytes(640, 2048, self.qsa));
        let shared_b = 40
            * (2 * mat_bytes(512, 2048, self.shared)
                + mat_bytes(2048, 512, self.shared)
                + 2048 * 2);
        let hc_b = 81 * (mat_bytes(256, 8192, self.hc) + mat_bytes(8192, 256, self.hc) + 8192 * 2)
            + 80 * (4 * 8192 * 2);
        let router_ple_bf16 = 40 * (256 * 2048 * 2)
            + (8192 * 2048 * 2 + 2048 * 2048 * 2 + 3 * 8192 * 2 + 8192 * 4 * 2);
        (gdn_in_b + gdn_out_b + gdn_tiny_bf16 + qsa_b + shared_b + hc_b + router_ple_bf16) as f64
            / 1e9
    }

    pub fn parse_spec(spec: &str) -> Result<Self, String> {
        let trimmed = spec.trim();
        let lower = trimmed.to_ascii_lowercase();
        match lower.as_str() {
            "" | "bf16" | "off" | "none" => return Ok(Self::bf16()),
            "a" | "preset-a" | "preset_a" | "q8" => return Ok(Self::preset_a_q8()),
            "a-fp8" | "preset-a-fp8" | "preset_a_fp8" | "fp8" => return Ok(Self::preset_a_fp8()),
            "b" | "preset-b" | "preset_b" | "q6" => return Ok(Self::preset_b()),
            "b-q8" | "preset-b-q8" | "preset_b_q8" => return Ok(Self::preset_b_q8()),
            "c" | "preset-c" | "preset_c" | "q4" => return Ok(Self::preset_c()),
            "c-max" | "preset-c-max" | "preset_c_max" => return Ok(Self::preset_c_max()),
            "c-q8gdn" | "preset-c-q8gdn" => {
                return Ok(Self {
                    gdn_in: Q4DenseFmt::Q8,
                    gdn_out: Q4DenseFmt::Q8,
                    qsa: Q4DenseFmt::Q4,
                    shared: Q4DenseFmt::Q4,
                    hc: Q4DenseFmt::Fp8,
                });
            }
            _ => {}
        }
        if !lower.contains('=') {
            let f = Q4DenseFmt::parse(&lower)?;
            return Ok(Self {
                gdn_in: f,
                gdn_out: f,
                qsa: f,
                shared: f,
                hc: if f == Q4DenseFmt::Q4 {
                    Q4DenseFmt::Q8
                } else {
                    f
                },
            });
        }
        let mut p = Self::bf16();
        for part in lower.split(',') {
            let part = part.trim();
            if part.is_empty() {
                continue;
            }
            let (k, v) = part
                .split_once('=')
                .ok_or_else(|| format!("expected key=fmt in `{part}`"))?;
            let fmt = Q4DenseFmt::parse(v)?;
            match k.trim() {
                "gdn" => {
                    p.gdn_in = fmt;
                    p.gdn_out = fmt;
                }
                "gdn_in" => p.gdn_in = fmt,
                "gdn_out" => p.gdn_out = fmt,
                "qsa" | "attn" => p.qsa = fmt,
                "shared" | "sh" => p.shared = fmt,
                "hc" => p.hc = fmt,
                other => {
                    return Err(format!(
                        "unknown Qwen4 dense subgroup `{other}` (expected gdn|gdn_in|gdn_out|qsa|shared|hc)"
                    ))
                }
            }
        }
        Ok(p)
    }

    pub fn fmt_for_tensor(self, name: &str) -> Q4DenseFmt {
        if name.contains("hyper_connection") {
            if name.ends_with("input_mix_weight_down.weight")
                || name.ends_with("input_mix_weight_up.weight")
            {
                return self.hc;
            }
            return Q4DenseFmt::Bf16;
        }
        if name.contains(".linear_attn.") {
            if name.ends_with(".in_proj_qkv.weight") || name.ends_with(".in_proj_z.weight") {
                return self.gdn_in;
            }
            if name.ends_with(".out_proj.weight") {
                return self.gdn_out;
            }
            return Q4DenseFmt::Bf16;
        }
        if name.contains(".self_attn.") {
            if name.ends_with(".q_proj.weight")
                || name.ends_with(".k_proj.weight")
                || name.ends_with(".v_proj.weight")
                || name.ends_with(".o_proj.weight")
                || name.ends_with(".index_qk_proj.weight")
            {
                return self.qsa;
            }
            return Q4DenseFmt::Bf16;
        }
        if name.contains(".shared_expert.") {
            return self.shared;
        }
        Q4DenseFmt::Bf16
    }
}

/// CPU-quantized Planar Block-128 tensor ready for disk cache serialization & GPU upload.
#[derive(Clone)]
pub struct QuantizedPlaneHost {
    pub fmt: Q4DenseFmt,
    pub rows: usize,
    pub cols: usize,
    pub main: Vec<u8>,
    pub aux: Vec<u8>,
    pub scales_f16: Vec<u16>,
}

/// GPU-resident Planar Block-128 quantized matrix.
pub struct BlockQuantGpu {
    /// MMA-ordered 8x128 tiles and trailing scales in one allocation. No planar aux.
    pub(crate) shared_q6: bool,
    pub fmt: Q4DenseFmt,
    pub main: DeviceBuf,
    pub aux: Option<DeviceBuf>,
    pub scales_f16: DeviceBuf,
}

impl BlockQuantGpu {
    pub fn alias_readonly_shared(&mut self) -> Result<Self, String> {
        let main = self.main.alias_readonly_shared()?;
        let aux = match self.aux.as_mut() {
            Some(b) => Some(b.alias_readonly_shared()?),
            None => None,
        };
        let scales_f16 = self.scales_f16.alias_readonly_shared()?;
        Ok(Self {
            shared_q6: self.shared_q6,
            fmt: self.fmt,
            main,
            aux,
            scales_f16,
        })
    }

    pub fn from_host(ctx: &Arc<CudaContextHandle>, h: &QuantizedPlaneHost) -> Result<Self, String> {
        let main = DeviceBuf::from_host_bytes(ctx, &h.main)?;
        let aux = if h.aux.is_empty() {
            None
        } else {
            Some(DeviceBuf::from_host_bytes(ctx, &h.aux)?)
        };
        let sc_bytes = unsafe {
            core::slice::from_raw_parts(h.scales_f16.as_ptr().cast::<u8>(), h.scales_f16.len() * 2)
        };
        let scales_f16 = DeviceBuf::from_host_bytes(ctx, sc_bytes)?;
        Ok(Self {
            shared_q6: false,
            fmt: h.fmt,
            main,
            aux,
            scales_f16,
        })
    }

    pub fn from_host_in_pool(
        pool: &mut crate::cuda_ffi::DeviceArenaPool,
        h: &QuantizedPlaneHost,
    ) -> Result<Self, String> {
        let main = pool.from_host_bytes(&h.main)?;
        let aux = if h.aux.is_empty() {
            None
        } else {
            Some(pool.from_host_bytes(&h.aux)?)
        };
        let sc_bytes = unsafe {
            core::slice::from_raw_parts(h.scales_f16.as_ptr().cast::<u8>(), h.scales_f16.len() * 2)
        };
        let scales_f16 = pool.from_host_bytes(sc_bytes)?;
        Ok(Self {
            shared_q6: false,
            fmt: h.fmt,
            main,
            aux,
            scales_f16,
        })
    }

    #[inline]
    pub fn byte_len(&self) -> usize {
        self.main.byte_len + self.aux.as_ref().map_or(0, |b| b.byte_len) + self.scales_f16.byte_len
    }
}

#[inline]
pub fn f32_to_f16_bits(v: f32) -> u16 {
    let x = v.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp = ((x >> 23) & 0xFF) as i32;
    let mant = x & 0x007F_FFFF;
    if exp == 255 {
        return if mant != 0 {
            sign | 0x7E00
        } else {
            sign | 0x7C00
        };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7BFF; // clamp to max finite FP16 (`65504.0`)
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = 14 - new_exp;
        let half_m = m >> shift;
        let rem = m & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        let round = if rem > halfway || (rem == halfway && (half_m & 1) != 0) {
            1u16
        } else {
            0u16
        };
        return sign | ((half_m as u16) + round);
    }
    let half_m = (mant >> 13) as u16;
    let rem = mant & 0x1FFF;
    let round = if rem > 0x1000 || (rem == 0x1000 && (half_m & 1) != 0) {
        1u16
    } else {
        0u16
    };
    let res = sign | ((new_exp as u16) << 10) | half_m;
    res.wrapping_add(round)
}

#[inline]
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let val = (mant as f32) * (1.0 / 16_777_216.0);
        return if sign != 0 { -val } else { val };
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
}

#[inline]
pub fn f32_to_fp8_e4m3_byte(v: f32) -> u8 {
    if !v.is_finite() {
        return 0;
    }
    let sign = if v.is_sign_negative() { 0x80u8 } else { 0x00u8 };
    let av = v.abs();
    if av >= 448.0 {
        return sign | 0x7E;
    }
    if av < (1.0 / 1024.0) {
        return sign;
    }
    if av < (1.0 / 64.0) {
        let m = (av * 512.0).round_ties_even() as u8;
        return sign | (m & 0x7F);
    }
    let bits = av.to_bits();
    let mut exp = ((bits >> 23) & 0xFF) as i32 - 120;
    let mant_f32 = bits & 0x007F_FFFF;
    let mut mant = ((mant_f32 >> 19) + 1) >> 1;
    if mant >= 8 {
        mant = 0;
        exp += 1;
    }
    if exp >= 15 && mant == 7 {
        mant = 6;
    }
    if exp > 15 {
        exp = 15;
        mant = 6;
    }
    if exp <= 0 {
        return sign;
    }
    sign | ((exp as u8) << 3) | ((mant as u8) & 7)
}

/// Quantize a `[rows, cols]` `BF16` matrix (`cols % 128 == 0`) into Planar Block-128 `fmt`.
pub fn quantize_bf16_matrix(
    bf16_u16: &[u16],
    rows: usize,
    cols: usize,
    fmt: Q4DenseFmt,
) -> Result<QuantizedPlaneHost, String> {
    if cols == 0 || (cols & 127) != 0 {
        return Err(format!(
            "quantize_bf16_matrix requires cols % 128 == 0, got {cols}"
        ));
    }
    if bf16_u16.len() != rows * cols {
        return Err(format!(
            "quantize_bf16_matrix len {} != {rows}*{cols}",
            bf16_u16.len()
        ));
    }
    let n_cb = cols / 128;
    let main_row_bytes = match fmt {
        Q4DenseFmt::Q8 | Q4DenseFmt::Fp8 => cols,
        Q4DenseFmt::Q6 | Q4DenseFmt::Q4 => cols / 2,
        Q4DenseFmt::Bf16 => return Err("quantize_bf16_matrix called with Bf16".to_string()),
    };
    let aux_row_bytes = if fmt == Q4DenseFmt::Q6 { cols / 4 } else { 0 };

    let mut main = vec![0u8; rows * main_row_bytes];
    let mut aux = vec![0u8; rows * aux_row_bytes];
    let mut scales_f16 = vec![0u16; rows * n_cb];

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8)
        .clamp(1, 32)
        .min(rows.max(1));
    let rows_per_chunk = rows.div_ceil(n_threads);

    std::thread::scope(|s| {
        let mut main_rem = main.as_mut_slice();
        let mut aux_rem = aux.as_mut_slice();
        let mut sc_rem = scales_f16.as_mut_slice();
        let mut r0 = 0usize;
        while r0 < rows {
            let cnt = (rows - r0).min(rows_per_chunk);
            let src_chunk = &bf16_u16[r0 * cols..(r0 + cnt) * cols];
            let (m_ch, m_next) = main_rem.split_at_mut(cnt * main_row_bytes);
            main_rem = m_next;
            let (a_ch, a_next) = aux_rem.split_at_mut(cnt * aux_row_bytes);
            aux_rem = a_next;
            let (sc_ch, sc_next) = sc_rem.split_at_mut(cnt * n_cb);
            sc_rem = sc_next;

            s.spawn(move || {
                let mut vals = [0.0f32; 128];
                let mut w_u32 = [0u32; 32];
                for rl in 0..cnt {
                    let row_u16 = &src_chunk[rl * cols..(rl + 1) * cols];
                    for cb in 0..n_cb {
                        let blk_u16 = &row_u16[cb * 128..(cb + 1) * 128];
                        let mut amax = 0.0f32;
                        for (j, &u) in blk_u16.iter().enumerate() {
                            let v = f32::from_bits((u as u32) << 16);
                            vals[j] = v;
                            let av = v.abs();
                            if av > amax {
                                amax = av;
                            }
                        }

                        match fmt {
                            Q4DenseFmt::Q8 => {
                                let sc_h =
                                    f32_to_f16_bits(if amax > 1e-12 { amax / 127.0 } else { 1.0 });
                                let sc_eff = f16_bits_to_f32(sc_h);
                                let inv = if amax > 1e-12 && sc_eff > 0.0 {
                                    1.0 / sc_eff
                                } else {
                                    0.0
                                };
                                sc_ch[rl * n_cb + cb] = sc_h;
                                let dst = &mut m_ch[rl * main_row_bytes + cb * 128
                                    ..rl * main_row_bytes + (cb + 1) * 128];
                                for j in 0..128 {
                                    let q = (vals[j] * inv).round_ties_even().clamp(-127.0, 127.0)
                                        as i8;
                                    dst[j] = q as u8;
                                }
                            }
                            Q4DenseFmt::Fp8 => {
                                let sc_h =
                                    f32_to_f16_bits(if amax > 1e-12 { amax / 448.0 } else { 1.0 });
                                let sc_eff = f16_bits_to_f32(sc_h);
                                let inv = if amax > 1e-12 && sc_eff > 0.0 {
                                    1.0 / sc_eff
                                } else {
                                    0.0
                                };
                                sc_ch[rl * n_cb + cb] = sc_h;
                                let dst = &mut m_ch[rl * main_row_bytes + cb * 128
                                    ..rl * main_row_bytes + (cb + 1) * 128];
                                for j in 0..128 {
                                    dst[j] = f32_to_fp8_e4m3_byte(vals[j] * inv);
                                }
                            }
                            Q4DenseFmt::Q6 => {
                                // `int8_t(q << 2)` in `[-128..124]` (`q` in `[-32..31]`), 4-point MSE clip search
                                let mut best_h = f32_to_f16_bits(1.0);
                                if amax > 1e-12 {
                                    let mut best_err = f32::INFINITY;
                                    for alpha in [1.0f32, 0.96, 0.92, 0.88] {
                                        let cand_h = f32_to_f16_bits((amax * alpha) / 124.0);
                                        let sc_q = f16_bits_to_f32(cand_h) * 4.0;
                                        if sc_q <= 0.0 {
                                            continue;
                                        }
                                        let inv_q = 1.0 / sc_q;
                                        let mut err = 0.0f32;
                                        for &v in &vals {
                                            let q =
                                                (v * inv_q).round_ties_even().clamp(-32.0, 31.0);
                                            let d = v - q * sc_q;
                                            err += d * d;
                                        }
                                        if err < best_err {
                                            best_err = err;
                                            best_h = cand_h;
                                        }
                                    }
                                }
                                sc_ch[rl * n_cb + cb] = best_h;
                                let sc_q = f16_bits_to_f32(best_h) * 4.0;
                                let inv_q = if amax > 1e-12 && sc_q > 0.0 {
                                    1.0 / sc_q
                                } else {
                                    0.0
                                };
                                for lane in 0..32 {
                                    let mut w4 = 0u32;
                                    for u in 0..4 {
                                        let q = (vals[lane * 4 + u] * inv_q)
                                            .round_ties_even()
                                            .clamp(-32.0, 31.0)
                                            as i8;
                                        let b = (q << 2) as u8 as u32;
                                        w4 |= b << (u * 8);
                                    }
                                    w_u32[lane] = w4;
                                }
                                let hi_dst = &mut m_ch[rl * main_row_bytes + cb * 64
                                    ..rl * main_row_bytes + (cb + 1) * 64];
                                for m in 0..16 {
                                    let pk = (w_u32[2 * m] & 0xF0F0_F0F0)
                                        | ((w_u32[2 * m + 1] >> 4) & 0x0F0F_0F0F);
                                    hi_dst[m * 4..(m + 1) * 4].copy_from_slice(&pk.to_le_bytes());
                                }
                                let lo_dst = &mut a_ch[rl * aux_row_bytes + cb * 32
                                    ..rl * aux_row_bytes + (cb + 1) * 32];
                                for p in 0..8 {
                                    let pk = ((w_u32[4 * p] >> 2) & 0x0303_0303)
                                        | (w_u32[4 * p + 1] & 0x0C0C_0C0C)
                                        | ((w_u32[4 * p + 2] << 2) & 0x3030_3030)
                                        | ((w_u32[4 * p + 3] << 4) & 0xC0C0_C0C0);
                                    lo_dst[p * 4..(p + 1) * 4].copy_from_slice(&pk.to_le_bytes());
                                }
                            }
                            Q4DenseFmt::Q4 => {
                                // `int8_t(q << 4)` in `[-128..112]` (`q` in `[-8..7]`), 6-point MSE clip search
                                let mut best_h = f32_to_f16_bits(1.0);
                                if amax > 1e-12 {
                                    let mut best_err = f32::INFINITY;
                                    for alpha in [1.0f32, 0.95, 0.90, 0.85, 0.80, 0.75] {
                                        let cand_h = f32_to_f16_bits((amax * alpha) / 116.0);
                                        let sc_q = f16_bits_to_f32(cand_h) * 16.0;
                                        if sc_q <= 0.0 {
                                            continue;
                                        }
                                        let inv_q = 1.0 / sc_q;
                                        let mut err = 0.0f32;
                                        for &v in &vals {
                                            let q = (v * inv_q).round_ties_even().clamp(-8.0, 7.0);
                                            let d = v - q * sc_q;
                                            err += d * d;
                                        }
                                        if err < best_err {
                                            best_err = err;
                                            best_h = cand_h;
                                        }
                                    }
                                }
                                sc_ch[rl * n_cb + cb] = best_h;
                                let sc_q = f16_bits_to_f32(best_h) * 16.0;
                                let inv_q = if amax > 1e-12 && sc_q > 0.0 {
                                    1.0 / sc_q
                                } else {
                                    0.0
                                };
                                for lane in 0..32 {
                                    let mut w4 = 0u32;
                                    for u in 0..4 {
                                        let q = (vals[lane * 4 + u] * inv_q)
                                            .round_ties_even()
                                            .clamp(-8.0, 7.0)
                                            as i8;
                                        let b = (q << 4) as u8 as u32;
                                        w4 |= b << (u * 8);
                                    }
                                    w_u32[lane] = w4;
                                }
                                let nib_dst = &mut m_ch[rl * main_row_bytes + cb * 64
                                    ..rl * main_row_bytes + (cb + 1) * 64];
                                for m in 0..16 {
                                    let pk = (w_u32[2 * m] & 0xF0F0_F0F0)
                                        | ((w_u32[2 * m + 1] >> 4) & 0x0F0F_0F0F);
                                    nib_dst[m * 4..(m + 1) * 4].copy_from_slice(&pk.to_le_bytes());
                                }
                            }
                            Q4DenseFmt::Bf16 => unreachable!(),
                        }
                    }
                }
            });
            r0 += cnt;
        }
    });

    Ok(QuantizedPlaneHost {
        fmt,
        rows,
        cols,
        main,
        aux,
        scales_f16,
    })
}

fn fp4_e2m1_nibble_to_f32(n: u8) -> f32 {
    let mag = match n & 0x7 {
        0 => 0.0f32,
        1 => 0.5,
        2 => 1.0,
        3 => 1.5,
        4 => 2.0,
        5 => 3.0,
        6 => 4.0,
        _ => 6.0,
    };
    if (n & 0x8) != 0 {
        -mag
    } else {
        mag
    }
}

#[inline]
fn fp8_e4m3_byte_to_f32(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((b >> 3) & 0x0F) as i32;
    let mant = (b & 0x07) as f32;
    if exp == 0 {
        sign * (mant / 8.0) * 2.0f32.powi(-6)
    } else if exp == 15 && (b & 0x07) == 7 {
        0.0
    } else {
        sign * (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7)
    }
}

#[inline]
fn f32_to_bf16_rne(v: f32) -> u16 {
    let bits = v.to_bits();
    let round_bias = 0x7FFFu32 + ((bits >> 16) & 1);
    ((bits.wrapping_add(round_bias)) >> 16) as u16
}

/// Dequantize a `compressed-tensors` `NVFP4` (`group_size = 16`, `U8` E2M1x2 + `F8_E4M3` block scale
/// + `F32` `weight_global_scale` reciprocal) matrix into exact BF16 (`Vec<u16>`).
pub fn dequant_compressed_nvfp4_to_bf16(
    rows: usize,
    cols: usize,
    packed: &[u8],
    scales_e4m3: &[u8],
    weight_global_scale: f32,
) -> Result<Vec<u16>, String> {
    if !crate::generated_low_ir::compressed_nvfp4_dims_valid_ir(
        rows as u64,
        cols as u64,
        packed.len() as u64,
        scales_e4m3.len() as u64,
    ) {
        return Err(format!(
            "compressed-tensors NVFP4 invalid dims: rows={rows}, cols={cols}, packed={}, scales={}",
            packed.len(),
            scales_e4m3.len()
        ));
    }
    let scale_2 = if weight_global_scale.is_finite() && weight_global_scale != 0.0 {
        1.0f32 / weight_global_scale
    } else {
        return Err(format!(
            "compressed-tensors NVFP4 invalid weight_global_scale={weight_global_scale}"
        ));
    };
    let mut e4m3_lut = [0.0f32; 256];
    for (b, slot) in e4m3_lut.iter_mut().enumerate() {
        *slot = fp8_e4m3_byte_to_f32(b as u8) * scale_2;
    }
    let mut fp4_lut = [0.0f32; 16];
    for (n, slot) in fp4_lut.iter_mut().enumerate() {
        *slot = fp4_e2m1_nibble_to_f32(n as u8);
    }
    let packed_row = cols / 2;
    let scale_row = cols / 16;
    let mut out = vec![0u16; rows * cols];
    for r in 0..rows {
        let p_row = &packed[r * packed_row..(r + 1) * packed_row];
        let s_row = &scales_e4m3[r * scale_row..(r + 1) * scale_row];
        let d_row = &mut out[r * cols..(r + 1) * cols];
        for (g, &sb) in s_row.iter().enumerate() {
            let eff_scale = e4m3_lut[sb as usize];
            let p_base = g * 8;
            let d_base = g * 16;
            for j in 0..8 {
                let byte = p_row[p_base + j];
                let v0 = fp4_lut[(byte & 0x0F) as usize] * eff_scale;
                let v1 = fp4_lut[(byte >> 4) as usize] * eff_scale;
                d_row[d_base + 2 * j] = f32_to_bf16_rne(v0);
                d_row[d_base + 2 * j + 1] = f32_to_bf16_rne(v1);
            }
        }
    }
    Ok(out)
}

/// If `weight_name` (`*.weight`) is missing from `st`, checks for `compressed-tensors` NVFP4 trio
/// (`*.weight_packed`, `*.weight_scale`, `*.weight_global_scale`) and dequantizes to BF16.
pub fn try_read_compressed_nvfp4_as_bf16(
    st: &ShardedSafeTensors,
    weight_name: &str,
) -> Result<Option<(usize, usize, Vec<u16>)>, String> {
    let Some(base) = weight_name.strip_suffix(".weight") else {
        return Ok(None);
    };
    let packed_name = format!("{base}.weight_packed");
    let Some(pk) = st.get(&packed_name) else {
        return Ok(None);
    };
    let sc = st
        .get(&format!("{base}.weight_scale"))
        .ok_or_else(|| format!("missing {base}.weight_scale for {packed_name}"))?;
    let gs = st
        .get(&format!("{base}.weight_global_scale"))
        .ok_or_else(|| format!("missing {base}.weight_global_scale for {packed_name}"))?;
    if pk.shape.len() != 2 {
        return Err(format!(
            "compressed NVFP4 {packed_name} expected 2D shape, got {:?}",
            pk.shape
        ));
    }
    let rows = pk.shape[0];
    let cols = pk.shape[1] * 2;
    let gscale = gs.as_f32_slice()[0];
    let bf16 = dequant_compressed_nvfp4_to_bf16(rows, cols, pk.data, sc.data, gscale)?;
    Ok(Some((rows, cols, bf16)))
}

const CACHE_MAGIC: &[u8; 8] = crate::generated_spec::Q4_DENSE_QUANT_CACHE_MAGIC_1717_SSOT;

fn compute_checkpoint_quant_fingerprint(
    model_dir: &Path,
    st: &ShardedSafeTensors,
    profile: Q4DenseQuantProfile,
    tensor_names: &[String],
) -> String {
    let mut meta = Vec::with_capacity(65536);
    meta.extend_from_slice(CACHE_MAGIC);
    meta.extend_from_slice(profile.canonical_key().as_bytes());
    meta.push(b'|');
    meta.extend_from_slice(model_dir.to_string_lossy().as_bytes());
    for name in tensor_names {
        let fmt = profile.fmt_for_tensor(name);
        if fmt == Q4DenseFmt::Bf16 {
            continue;
        }
        let tv_opt = st.get(name).or_else(|| {
            name.strip_suffix(".weight")
                .and_then(|base| st.get(&format!("{base}.weight_packed")))
        });
        if let Some(tv) = tv_opt {
            meta.push(b';');
            meta.extend_from_slice(name.as_bytes());
            meta.push(b':');
            meta.extend_from_slice(fmt.tag().as_bytes());
            meta.extend_from_slice(&(tv.shape[0] as u64).to_le_bytes());
            meta.extend_from_slice(&(tv.shape[1] as u64).to_le_bytes());
            meta.extend_from_slice(&(tv.data.len() as u64).to_le_bytes());
            let head = tv.data.len().min(256);
            meta.extend_from_slice(&tv.data[..head]);
            if tv.data.len() > 256 {
                meta.extend_from_slice(&tv.data[tv.data.len() - 256..]);
            }
        }
    }
    sha256_hex(&meta)
}

fn candidate_cache_paths(model_dir: &Path, fp_hex: &str) -> [PathBuf; 2] {
    let file_name = format!("{fp_hex}.lsq4d");
    let local = model_dir.join(".leansonic_q4_dense_cache").join(&file_name);
    let tmp = std::env::temp_dir()
        .join("leansonic_q4_dense_cache")
        .join(&file_name);
    [local, tmp]
}

pub fn serialize_quant_cache(map: &BTreeMap<String, QuantizedPlaneHost>) -> Vec<u8> {
    let mut payload = Vec::new();
    payload.extend_from_slice(&(map.len() as u32).to_le_bytes());
    for (name, q) in map {
        let nb = name.as_bytes();
        payload.extend_from_slice(&(nb.len() as u32).to_le_bytes());
        payload.extend_from_slice(nb);
        let fmt_u8 = q.fmt.as_kernel_fmt().unwrap_or(0) as u8;
        payload.push(fmt_u8);
        payload.extend_from_slice(&(q.rows as u32).to_le_bytes());
        payload.extend_from_slice(&(q.cols as u32).to_le_bytes());
        payload.extend_from_slice(&(q.main.len() as u64).to_le_bytes());
        payload.extend_from_slice(&(q.aux.len() as u64).to_le_bytes());
        payload.extend_from_slice(&(q.scales_f16.len() as u64).to_le_bytes());
        payload.extend_from_slice(&q.main);
        payload.extend_from_slice(&q.aux);
        let sc_bytes = unsafe {
            core::slice::from_raw_parts(q.scales_f16.as_ptr().cast::<u8>(), q.scales_f16.len() * 2)
        };
        payload.extend_from_slice(sc_bytes);
    }
    let digest_hex = sha256_hex(&payload);
    let mut out = Vec::with_capacity(80 + payload.len());
    out.extend_from_slice(CACHE_MAGIC);
    out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    out.extend_from_slice(digest_hex.as_bytes()); // 64 ASCII hex bytes
    out.extend_from_slice(&payload);
    out
}

pub fn deserialize_quant_cache(
    blob: &[u8],
) -> Result<BTreeMap<String, QuantizedPlaneHost>, String> {
    if blob.len() < 80 || &blob[..8] != CACHE_MAGIC {
        return Err("invalid LSQ4DQC1 cache header".to_string());
    }
    let payload_len = u64::from_le_bytes(blob[8..16].try_into().unwrap()) as usize;
    if blob.len() != 80 + payload_len {
        return Err("truncated LSQ4DQC1 cache file".to_string());
    }
    let expected_hex = std::str::from_utf8(&blob[16..80]).map_err(|_| "invalid digest utf8")?;
    let payload = &blob[80..];
    let actual_hex = sha256_hex(payload);
    if actual_hex != expected_hex {
        return Err(format!(
            "LSQ4DQC1 cache SHA-256 mismatch (expected {expected_hex}, got {actual_hex})"
        ));
    }
    if payload.len() < 4 {
        return Err("corrupt LSQ4DQC1 count".to_string());
    }
    let count = u32::from_le_bytes(payload[..4].try_into().unwrap()) as usize;
    let mut off = 4usize;
    let mut out = BTreeMap::new();
    for _ in 0..count {
        if off + 4 > payload.len() {
            return Err("corrupt LSQ4DQC1 entry".to_string());
        }
        let nlen = u32::from_le_bytes(payload[off..off + 4].try_into().unwrap()) as usize;
        off += 4;
        if off + nlen + 1 + 8 + 24 > payload.len() {
            return Err("corrupt LSQ4DQC1 metadata".to_string());
        }
        let name = std::str::from_utf8(&payload[off..off + nlen])
            .map_err(|_| "corrupt tensor name")?
            .to_string();
        off += nlen;
        let fmt = match payload[off] {
            0 => Q4DenseFmt::Q8,
            1 => Q4DenseFmt::Q6,
            2 => Q4DenseFmt::Q4,
            3 => Q4DenseFmt::Fp8,
            other => return Err(format!("unknown cached fmt {other}")),
        };
        off += 1;
        let rows = u32::from_le_bytes(payload[off..off + 4].try_into().unwrap()) as usize;
        let cols = u32::from_le_bytes(payload[off + 4..off + 8].try_into().unwrap()) as usize;
        off += 8;
        let mlen = u64::from_le_bytes(payload[off..off + 8].try_into().unwrap()) as usize;
        let alen = u64::from_le_bytes(payload[off + 8..off + 16].try_into().unwrap()) as usize;
        let slen = u64::from_le_bytes(payload[off + 16..off + 24].try_into().unwrap()) as usize;
        off += 24;
        let sc_bytes_len = slen * 2;
        if off + mlen + alen + sc_bytes_len > payload.len() {
            return Err("corrupt LSQ4DQC1 tensor payload".to_string());
        }
        let main = payload[off..off + mlen].to_vec();
        off += mlen;
        let aux = payload[off..off + alen].to_vec();
        off += alen;
        let mut scales_f16 = vec![0u16; slen];
        for i in 0..slen {
            scales_f16[i] = u16::from_le_bytes([payload[off + i * 2], payload[off + i * 2 + 1]]);
        }
        off += sc_bytes_len;
        out.insert(
            name,
            QuantizedPlaneHost {
                fmt,
                rows,
                cols,
                main,
                aux,
                scales_f16,
            },
        );
    }
    Ok(out)
}

/// Load from verified disk cache or quantize on the fly & persist atomically.
pub fn load_or_build_quant_cache(
    model_dir: &Path,
    st: &ShardedSafeTensors,
    profile: Q4DenseQuantProfile,
    layers: usize,
) -> Result<(BTreeMap<String, QuantizedPlaneHost>, bool), String> {
    if profile.is_all_bf16() {
        return Ok((BTreeMap::new(), false));
    }
    let mut names = Vec::with_capacity(layers * 10 + 4);
    names.push("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight".into());
    names.push("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight".into());
    for l in 0..layers {
        let lp = format!("model.language_model.layers.{l}");
        names.push(format!(
            "{lp}.attn_hyper_connection.input_mix_weight_down.weight"
        ));
        names.push(format!(
            "{lp}.attn_hyper_connection.input_mix_weight_up.weight"
        ));
        names.push(format!(
            "{lp}.mlp_hyper_connection.input_mix_weight_down.weight"
        ));
        names.push(format!(
            "{lp}.mlp_hyper_connection.input_mix_weight_up.weight"
        ));
        if l % 4 != 3 {
            let ap = format!("{lp}.linear_attn");
            names.push(format!("{ap}.in_proj_qkv.weight"));
            names.push(format!("{ap}.in_proj_z.weight"));
            names.push(format!("{ap}.out_proj.weight"));
        } else {
            let sp = format!("{lp}.self_attn");
            names.push(format!("{sp}.q_proj.weight"));
            names.push(format!("{sp}.k_proj.weight"));
            names.push(format!("{sp}.v_proj.weight"));
            names.push(format!("{sp}.o_proj.weight"));
            let idx_name = format!("{sp}.indexer.index_qk_proj.weight");
            if st.get(&idx_name).is_some() {
                names.push(idx_name);
            }
        }
        names.push(format!("{lp}.mlp.shared_expert.gate_proj.weight"));
        names.push(format!("{lp}.mlp.shared_expert.up_proj.weight"));
        names.push(format!("{lp}.mlp.shared_expert.down_proj.weight"));
    }

    let fp = compute_checkpoint_quant_fingerprint(model_dir, st, profile, &names);
    let paths = candidate_cache_paths(model_dir, &fp);
    for p in &paths {
        if p.exists() {
            if let Ok(mut f) = fs::File::open(p) {
                let mut buf = Vec::new();
                if f.read_to_end(&mut buf).is_ok() {
                    if let Ok(map) = deserialize_quant_cache(&buf) {
                        return Ok((map, true));
                    }
                }
            }
        }
    }

    let mut built = BTreeMap::new();
    for name in &names {
        let fmt = profile.fmt_for_tensor(name);
        if fmt == Q4DenseFmt::Bf16 {
            continue;
        }
        if let Some(tv) = st.get(name) {
            if tv.dtype != "BF16" || tv.shape.len() != 2 {
                continue;
            }
            let q = quantize_bf16_matrix(tv.as_u16_slice(), tv.shape[0], tv.shape[1], fmt)?;
            built.insert(name.clone(), q);
        } else if let Some((rows, cols, bf16)) = try_read_compressed_nvfp4_as_bf16(st, name)? {
            let q = quantize_bf16_matrix(&bf16, rows, cols, fmt)?;
            built.insert(name.clone(), q);
        }
    }

    let serialized = serialize_quant_cache(&built);
    for p in &paths {
        if let Some(parent) = p.parent() {
            if fs::create_dir_all(parent).is_ok() {
                let tmp_p = parent.join(format!(
                    ".tmp.{}.{}",
                    std::process::id(),
                    p.file_name().unwrap().to_string_lossy()
                ));
                if let Ok(mut f) = fs::File::create(&tmp_p) {
                    if f.write_all(&serialized).is_ok()
                        && f.sync_all().is_ok()
                        && fs::rename(&tmp_p, p).is_ok()
                    {
                        break;
                    }
                    let _ = fs::remove_file(&tmp_p);
                }
            }
        }
    }

    Ok((built, false))
}

// Exact bit permutation. Every 8x128 tile contains 32 lanes x (16+8) bytes.
// Output row pairs for the accumulator are consecutive in the scale array.
pub(crate) fn reorder_q6(h: &QuantizedPlaneHost) -> Vec<u8> {
    assert_eq!(h.rows % 8, 0);
    assert_eq!(h.cols % 128, 0);
    let nc = h.cols / 128;
    let tiles = h.rows / 8 * nc;
    assert_eq!(h.main.len(), tiles * 512);
    assert_eq!(h.aux.len(), tiles * 256);
    assert_eq!(h.scales_f16.len(), tiles * 8);
    let mut dst = vec![0u8; tiles * 784];
    let load =
        |bytes: &[u8], off: usize| u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
    for tile in 0..tiles {
        let first = (tile / nc) * 8 * nc + tile % nc;
        for row in 0..8 {
            let bi = first + row * nc;
            let sc = tiles * 768 + 16 * tile + 2 * row;
            dst[sc..sc + 2].copy_from_slice(&h.scales_f16[bi].to_le_bytes());
            for sub in 0..4 {
                let lane = row * 4 + sub;
                let hi = tile * 768 + lane * 16;
                let lo = tile * 768 + 512 + lane * 8;
                for pair in 0..2 {
                    let mut z = 0u32;
                    for half in 0..2 {
                        let kk = pair * 2 + half;
                        let high_at = bi * 64 + kk * 16 + (sub / 2) * 4;
                        let g0 = load(&h.main, high_at);
                        let g1 = load(&h.main, high_at + 8);
                        let shift = if sub % 2 == 0 { 4 } else { 0 };
                        let packed =
                            (((g0 >> shift) & 0x0f0f0f0f) << 4) | ((g1 >> shift) & 0x0f0f0f0f);
                        dst[hi + kk * 4..hi + kk * 4 + 4].copy_from_slice(&packed.to_le_bytes());
                        let low_at = bi * 32 + kk * 8;
                        for part in 0..2 {
                            let src = load(&h.aux, low_at + part * 4);
                            z |= ((src >> (2 * sub)) & 0x03030303) << (4 * half + 2 * part);
                        }
                    }
                    dst[lo + pair * 4..lo + pair * 4 + 4].copy_from_slice(&z.to_le_bytes());
                }
            }
        }
    }
    dst
}

#[test]
fn shared_q6_preserves_payload_and_tile_scales() {
    let h = QuantizedPlaneHost {
        fmt: Q4DenseFmt::Q6,
        rows: 16,
        cols: 256,
        main: (0..2048).map(|i| (i * 73 + i / 256) as u8).collect(),
        aux: (0..1024).map(|i| (i * 13 + i / 256) as u8).collect(),
        scales_f16: (0..32).map(|i| i * 101).collect(),
    };
    let packed = reorder_q6(&h);
    assert_eq!(
        packed.len(),
        h.main.len() + h.aux.len() + 2 * h.scales_f16.len()
    );
    for block in 0..32 {
        let tile = block / 16 * 2 + block % 2;
        let row = block / 2 % 8;
        let sc = 4 * 768 + tile * 16 + row * 2;
        assert_eq!(&packed[sc..sc + 2], &h.scales_f16[block].to_le_bytes());
        for k in 0..128 {
            let lane = row * 4 + k / 4 % 4;
            let j = k / 32;
            let hi = h.main[64 * block + 16 * j + k % 4 + 4 * (k / 8 % 2) + 8 * (k / 16 % 2)];
            let lo = h.aux[32 * block + 8 * j + k % 4 + 4 * (k / 16 % 2)];
            let x = packed[768 * tile + lane * 16 + j * 4 + k % 4];
            let y = packed[768 * tile + 512 + lane * 8 + j / 2 * 4 + k % 4];
            assert_eq!(
                (x >> (4 - 4 * (k / 16 % 2))) & 15,
                (hi >> (4 - 4 * (k / 4 % 2))) & 15
            );
            assert_eq!((y >> (2 * (k / 16 % 4))) & 3, (lo >> (2 * (k / 4 % 4))) & 3);
        }
    }
}
