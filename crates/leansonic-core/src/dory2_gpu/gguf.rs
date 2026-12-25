//! Zero-dependency GGUF v3 reader for `NVIDIA-Nemotron-Labs-Dory2.0-4B` (`Q8_K_XL` & `BF16`, `#1423`).
//!
//! Clean-room parser reading GGUF v3 header, metadata KV (including embedded GPT-2 BPE vocab/merges),
//! and tensor descriptors, plus SoA repacking of `Q8_0` blocks (`34 B / 32 elems` -> 16-byte aligned
//! `w_i8[N, K]` + `w_scale_f16[N, K/32]`) for full-rate Blackwell `sm_120a` W8A8 INT8 Tensor Core
//! and vectorized `int4` DP4A GEMV execution.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use crate::generated_low_ir::{
    dory2_gguf_quick_kv_cap_1465_ir, dory2_gguf_scalar_bytes_1465_ir,
    dory2_gguf_tensor_bytes_1465_ir, dory2_gguf_tensor_valid_1465_ir,
    dory2_gguf_version_ok_1465_ir,
};
use crate::generated_spec::{
    DORY2_GGML_TYPE_BF16_1465_SSOT, DORY2_GGML_TYPE_F32_1465_SSOT, DORY2_GGML_TYPE_Q8_0_1465_SSOT,
    DORY2_GGUF_DEFAULT_ALIGN_1465_SSOT,
};

pub const GGML_TYPE_F32: u32 = DORY2_GGML_TYPE_F32_1465_SSOT;
pub const GGML_TYPE_Q8_0: u32 = DORY2_GGML_TYPE_Q8_0_1465_SSOT;
pub const GGML_TYPE_BF16: u32 = DORY2_GGML_TYPE_BF16_1465_SSOT;

#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    pub offset: u64,
}

impl GgufTensorInfo {
    pub fn n_elements(&self) -> usize {
        self.dims.iter().fold(1usize, |acc, &d| acc * (d as usize))
    }

    pub fn byte_len(&self) -> Result<usize, String> {
        let n = self.n_elements();
        if !dory2_gguf_tensor_valid_1465_ir(self.ggml_type as u64, n as u64) {
            if self.ggml_type == GGML_TYPE_Q8_0 {
                return Err(format!(
                    "Q8_0 tensor {} len {n} not multiple of 32",
                    self.name
                ));
            }
            return Err(format!(
                "unsupported GGUF tensor type {} for {}",
                self.ggml_type, self.name
            ));
        }
        Ok(dory2_gguf_tensor_bytes_1465_ir(self.ggml_type as u64, n as u64) as usize)
    }
}

#[derive(Debug, Clone)]
pub struct Dory2GgufHeader {
    pub arch: String,
    pub layer_pattern: String,
    pub block_count: usize,
    pub hidden_size: usize,
    pub ffn_size: usize,
    pub default_num_loops: usize,
    pub default_last_loop: bool,
    pub rms_eps: f32,
    pub vocab_tokens: Vec<String>,
    pub vocab_merges: Vec<String>,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub data_offset: u64,
    pub tensors: HashMap<String, GgufTensorInfo>,
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u32::from_le_bytes(b))
}
fn read_u64<R: Read>(r: &mut R) -> Result<u64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u64::from_le_bytes(b))
}
fn read_f32<R: Read>(r: &mut R) -> Result<f32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(f32::from_le_bytes(b))
}
fn read_str<R: Read>(r: &mut R) -> Result<String, String> {
    let len = read_u64(r)? as usize;
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf).map_err(|e| e.to_string())?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn skip_scalar_bytes(t: u32) -> Result<u64, String> {
    let sz = dory2_gguf_scalar_bytes_1465_ir(t as u64);
    if sz == 0 {
        Err(format!("invalid scalar gguf value type {t}"))
    } else {
        Ok(sz)
    }
}

fn skip_val<R: Read + Seek>(r: &mut R, t: u32) -> Result<(), String> {
    if t == 8 {
        let n = read_u64(r)? as i64;
        r.seek(SeekFrom::Current(n)).map_err(|e| e.to_string())?;
        return Ok(());
    }
    if t == 9 {
        let et = read_u32(r)?;
        let cnt = read_u64(r)?;
        if et == 8 {
            for _ in 0..cnt {
                let n = read_u64(r)? as i64;
                r.seek(SeekFrom::Current(n)).map_err(|e| e.to_string())?;
            }
        } else {
            let sz = skip_scalar_bytes(et)?;
            r.seek(SeekFrom::Current((cnt * sz) as i64))
                .map_err(|e| e.to_string())?;
        }
        return Ok(());
    }
    let sz = skip_scalar_bytes(t)? as i64;
    r.seek(SeekFrom::Current(sz)).map_err(|e| e.to_string())?;
    Ok(())
}

/// Quick check whether a `.gguf` file declares `general.architecture == "dory2"`.
pub fn is_dory2_gguf(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    let Ok(f) = File::open(path) else {
        return false;
    };
    let mut r = BufReader::new(f);
    let mut magic = [0u8; 4];
    if r.read_exact(&mut magic).is_err() || &magic != b"GGUF" {
        return false;
    }
    let Ok(ver) = read_u32(&mut r) else {
        return false;
    };
    if !dory2_gguf_version_ok_1465_ir(ver as u64) {
        return false;
    }
    let Ok(_nt) = read_u64(&mut r) else {
        return false;
    };
    let Ok(n_kv) = read_u64(&mut r) else {
        return false;
    };
    for _ in 0..dory2_gguf_quick_kv_cap_1465_ir(n_kv) {
        let Ok(k) = read_str(&mut r) else {
            return false;
        };
        let Ok(vt) = read_u32(&mut r) else {
            return false;
        };
        if k == "general.architecture" && vt == 8 {
            return read_str(&mut r).map(|s| s == "dory2").unwrap_or(false);
        }
        if skip_val(&mut r, vt).is_err() {
            return false;
        }
    }
    false
}

pub fn read_dory2_gguf_header(path: &Path) -> Result<Dory2GgufHeader, String> {
    let f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut r = BufReader::with_capacity(256 * 1024, f);
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic).map_err(|e| e.to_string())?;
    if &magic != b"GGUF" {
        return Err(format!("{}: not a GGUF file", path.display()));
    }
    let ver = read_u32(&mut r)?;
    if !dory2_gguf_version_ok_1465_ir(ver as u64) {
        return Err(format!("unsupported GGUF version {ver}"));
    }
    let n_tensors = read_u64(&mut r)?;
    let n_kv = read_u64(&mut r)?;

    let mut arch = String::new();
    let mut layer_pattern = String::new();
    let mut block_count = 52usize;
    let mut hidden_size = 3072usize;
    let mut ffn_size = 12288usize;
    let mut default_num_loops = 4usize;
    let mut default_last_loop = false;
    let mut rms_eps = 1e-5_f32;
    let mut alignment = DORY2_GGUF_DEFAULT_ALIGN_1465_SSOT;
    let mut vocab_tokens = Vec::new();
    let mut vocab_merges = Vec::new();
    let mut bos_token_id = 1u32;
    let mut eos_token_id = 11u32;

    for _ in 0..n_kv {
        let k = read_str(&mut r)?;
        let vt = read_u32(&mut r)?;
        match (k.as_str(), vt) {
            ("general.architecture", 8) => arch = read_str(&mut r)?,
            ("general.alignment", 4) => alignment = read_u32(&mut r)? as u64,
            ("dory2.layer_pattern", 8) => layer_pattern = read_str(&mut r)?,
            ("dory2.block_count", 4) => block_count = read_u32(&mut r)? as usize,
            ("dory2.embedding_length", 4) => hidden_size = read_u32(&mut r)? as usize,
            ("dory2.feed_forward_length", 4) => ffn_size = read_u32(&mut r)? as usize,
            ("dory2.num_loops", 4) => default_num_loops = read_u32(&mut r)? as usize,
            ("dory2.recurrent_kv_cache_mode", 8) => {
                default_last_loop = read_str(&mut r)? == "last_loop";
            }
            ("dory2.attention.layer_norm_rms_epsilon", 6) => rms_eps = read_f32(&mut r)?,
            ("tokenizer.ggml.bos_token_id", 4) => bos_token_id = read_u32(&mut r)?,
            ("tokenizer.ggml.eos_token_id", 4) => eos_token_id = read_u32(&mut r)?,
            ("tokenizer.ggml.tokens", 9) => {
                let et = read_u32(&mut r)?;
                let cnt = read_u64(&mut r)? as usize;
                if et != 8 {
                    return Err("tokenizer.ggml.tokens not string array".into());
                }
                vocab_tokens = Vec::with_capacity(cnt);
                for _ in 0..cnt {
                    vocab_tokens.push(read_str(&mut r)?);
                }
            }
            ("tokenizer.ggml.merges", 9) => {
                let et = read_u32(&mut r)?;
                let cnt = read_u64(&mut r)? as usize;
                if et != 8 {
                    return Err("tokenizer.ggml.merges not string array".into());
                }
                vocab_merges = Vec::with_capacity(cnt);
                for _ in 0..cnt {
                    vocab_merges.push(read_str(&mut r)?);
                }
            }
            _ => {
                skip_val(&mut r, vt)?;
            }
        }
    }

    if arch != "dory2" {
        return Err(format!("expected general.architecture=dory2, got `{arch}`"));
    }

    let mut tensors = HashMap::with_capacity(n_tensors as usize);
    for _ in 0..n_tensors {
        let name = read_str(&mut r)?;
        let nd = read_u32(&mut r)? as usize;
        let mut dims = Vec::with_capacity(nd);
        for _ in 0..nd {
            dims.push(read_u64(&mut r)?);
        }
        let ggml_type = read_u32(&mut r)?;
        let offset = read_u64(&mut r)?;
        tensors.insert(
            name.clone(),
            GgufTensorInfo {
                name,
                dims,
                ggml_type,
                offset,
            },
        );
    }

    let pos = r.stream_position().map_err(|e| e.to_string())?;
    let data_offset = pos.div_ceil(alignment) * alignment;

    Ok(Dory2GgufHeader {
        arch,
        layer_pattern,
        block_count,
        hidden_size,
        ffn_size,
        default_num_loops,
        default_last_loop,
        rms_eps,
        vocab_tokens,
        vocab_merges,
        bos_token_id,
        eos_token_id,
        data_offset,
        tensors,
    })
}

/// Read raw bytes of a tensor from an already-opened GGUF file.
pub fn read_tensor_bytes(
    file: &mut File,
    data_offset: u64,
    info: &GgufTensorInfo,
) -> Result<Vec<u8>, String> {
    let nbytes = info.byte_len()?;
    file.seek(SeekFrom::Start(data_offset + info.offset))
        .map_err(|e| format!("seek {}: {e}", info.name))?;
    let mut buf = vec![0u8; nbytes];
    file.read_exact(&mut buf)
        .map_err(|e| format!("read {}: {e}", info.name))?;
    Ok(buf)
}

/// Convert IEEE-754 binary16 bits (`u16`) to `f32` (exact, zero external crates).
#[inline]
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1F) as u32;
    let frac = (h & 0x03FF) as u32;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let v = (frac as f32) * (1.0f32 / ((1u32 << 24) as f32));
        return if sign != 0 { -v } else { v };
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (frac << 13));
    }
    let e = exp + (127 - 15);
    f32::from_bits(sign | (e << 23) | (frac << 13))
}

#[inline]
pub fn bf16_bits_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Repack raw `Q8_0` AoS bytes (`34 B` = `[f16 scale][32 × i8]`) into 16-byte aligned SoA
/// `(w_i8[n_elems], w_scale_f16[n_elems/32])`.
pub fn repack_q8_0_to_soa(raw: &[u8]) -> Result<(Vec<i8>, Vec<u16>), String> {
    if !raw.len().is_multiple_of(34) {
        return Err(format!(
            "Q8_0 raw byte len {} not multiple of 34",
            raw.len()
        ));
    }
    let n_blks = raw.len() / 34;
    let mut w_i8 = vec![0i8; n_blks * 32];
    let mut w_scale = vec![0u16; n_blks];
    for blk in 0..n_blks {
        let src = &raw[blk * 34..(blk + 1) * 34];
        w_scale[blk] = u16::from_le_bytes([src[0], src[1]]);
        let dst = &mut w_i8[blk * 32..(blk + 1) * 32];
        for i in 0..32 {
            dst[i] = src[2 + i] as i8;
        }
    }
    Ok((w_i8, w_scale))
}

/// Dequantize any supported GGUF tensor (`F32`, `BF16`, or `Q8_0`) to host `Vec<f32>`
/// (used at load time to precompute the `14` exact loop-conditioning modulation vectors).
pub fn dequant_tensor_to_f32(raw: &[u8], ggml_type: u32) -> Result<Vec<f32>, String> {
    match ggml_type {
        GGML_TYPE_F32 => {
            if !raw.len().is_multiple_of(4) {
                return Err("F32 byte len not multiple of 4".into());
            }
            let mut out = Vec::with_capacity(raw.len() / 4);
            for ch in raw.chunks_exact(4) {
                out.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
            }
            Ok(out)
        }
        GGML_TYPE_BF16 => {
            if !raw.len().is_multiple_of(2) {
                return Err("BF16 byte len not multiple of 2".into());
            }
            let mut out = Vec::with_capacity(raw.len() / 2);
            for ch in raw.chunks_exact(2) {
                out.push(bf16_bits_to_f32(u16::from_le_bytes([ch[0], ch[1]])));
            }
            Ok(out)
        }
        GGML_TYPE_Q8_0 => {
            if !raw.len().is_multiple_of(34) {
                return Err("Q8_0 byte len not multiple of 34".into());
            }
            let n_blks = raw.len() / 34;
            let mut out = Vec::with_capacity(n_blks * 32);
            for blk in 0..n_blks {
                let src = &raw[blk * 34..(blk + 1) * 34];
                let d = f16_bits_to_f32(u16::from_le_bytes([src[0], src[1]]));
                for &b in &src[2..34] {
                    out.push((b as i8) as f32 * d);
                }
            }
            Ok(out)
        }
        other => Err(format!("unsupported ggml_type {other}")),
    }
}
